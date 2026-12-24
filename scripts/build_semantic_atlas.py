#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.compression.render_rd import (
    ProjectedSemanticModel,
    apply_render_importance_to_weights,
    cache_cameras,
    load_render_rd_cache,
    render_context_report,
    render_feature_map_loss,
    render_rd_context_from_cache,
    weighted_projected_group_distortion,
)
from src.io.gaussian import GaussianCloud
from src.io.source_features import load_source_feature_payload
from src.models.mlp_latent_semantic_layer import MlpLatentSemanticLayerModel
from src.models.object_semantic_atlas import ObjectSemanticAtlasModel
from src.rendering.rasterizer_semantic import render_semantic_features_rasterizer_differentiable
from src.rendering.semantic_renderer import SemanticRenderConfig
from src.supergaussian.clustering import load_units
from src.supergaussian.object_graph import load_object_graph
from src.models.checkpoint import load_semantic_layer_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit a source-bound object-conditioned semantic atlas from a dense latent semantic layer."
    )
    parser.add_argument("--model", required=True, help="Source-bound MLP latent semantic layer checkpoint.")
    parser.add_argument("--object-graph", required=True, help="object_graph.pt with source_to_object.")
    parser.add_argument("--units", default=None, help="Optional units.pt. Required for units and adaptive-rd partition modes.")
    parser.add_argument(
        "--partition-mode",
        choices=["adaptive-rd", "units", "objects"],
        default="adaptive-rd",
        help="Atlas block partition. adaptive-rd starts from objects and splits high-RD-benefit units under a scene-wide budget.",
    )
    parser.add_argument("--source-features", required=True, help="Source Gaussian feature payload for atlas fitting and open-vocabulary RD weights.")
    parser.add_argument("--gaussians", default=None, help="Optional source Gaussian PLY for Morton-coded atlas assignments.")
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--rd-lambda", type=float, default=0.01)
    parser.add_argument(
        "--distortion-mode",
        choices=["open-vocab-rd", "latent-mse"],
        default="open-vocab-rd",
        help="RD distortion proxy. open-vocab-rd adds decoded feature direction and semantic saliency terms.",
    )
    parser.add_argument("--open-vocab-feature-weight", type=float, default=0.35)
    parser.add_argument("--semantic-rarity-weight", type=float, default=0.60)
    parser.add_argument("--semantic-boundary-weight", type=float, default=0.25)
    parser.add_argument("--semantic-low-visibility-weight", type=float, default=0.15)
    parser.add_argument("--object-balance-power", type=float, default=0.50)
    parser.add_argument("--root-coalesce-rd-slack", type=float, default=1.0)
    parser.add_argument("--render-rd-cache", default=None, help="Optional render-space RD cache built from the input source feature field.")
    parser.add_argument("--render-distortion-weight", type=float, default=1.0)
    parser.add_argument("--render-calibration-iters", type=int, default=100)
    parser.add_argument("--render-calibration-lr", type=float, default=1e-2)
    parser.add_argument("--render-calibration-view-batch", type=int, default=2)
    parser.add_argument("--render-calibration-gaussian-batch-size", type=int, default=4096)
    parser.add_argument("--no-normalize-source-features", action="store_true")
    parser.add_argument("--no-normalize-outputs", action="store_true")
    parser.add_argument("--num-residual-layers", type=int, default=1)
    parser.add_argument("--residual-tokens-per-object", type=int, default=16)
    parser.add_argument("--object-min-units", type=int, default=16)
    parser.add_argument("--kmeans-iters", type=int, default=16)
    parser.add_argument("--atlas-block-budget-scale", type=float, default=3.6)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    base_model = load_semantic_layer_model(args.model).eval()
    if not isinstance(base_model, MlpLatentSemanticLayerModel):
        raise TypeError("Object atlas fitting expects the MLP latent semantic layer produced by scripts/train_latent.py.")
    graph = load_object_graph(args.object_graph)
    partition_mode = args.partition_mode
    units = None
    source_to_unit = None
    if partition_mode in {"adaptive-rd", "units"}:
        if not args.units:
            raise ValueError(f"--partition-mode {partition_mode} requires --units.")
        units = load_units(args.units)
        source_to_unit = units["assignment"].detach().cpu().long()

    source_to_object = graph["source_to_object"].detach().cpu().long()
    num_sources = int(source_to_object.numel())
    if num_sources != int(base_model.assignment.numel()):
        raise ValueError("Object graph and latent model refer to different source Gaussian counts.")
    if source_to_unit is not None and int(source_to_unit.numel()) != num_sources:
        raise ValueError("Units and latent model refer to different source Gaussian counts.")

    normalize_source_features = not bool(args.no_normalize_source_features)
    normalize_outputs = not bool(args.no_normalize_outputs)
    feature_payload = load_gaussian_feature_payload(args.source_features, expected=num_sources, normalize=normalize_source_features)
    visibility_weights = source_weights_from_payload(feature_payload, expected=num_sources)
    source_features = source_features_from_payload(feature_payload, expected=num_sources)
    render_cache = load_render_rd_cache(
        args.render_rd_cache,
        expected_sources=num_sources,
        expected_feature_dim=int(source_features.shape[1]),
    )
    render_context = render_rd_context_from_cache(
        render_cache,
        source_features=source_features,
        distortion_weight=float(args.render_distortion_weight),
    )
    device = torch.device(args.device if str(args.device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)
    target_latents_cpu = encode_source_latents(
        base_model,
        num_sources=num_sources,
        device=device,
        chunk_size=int(args.chunk_size),
    )
    fit_weights, saliency_report = build_semantic_saliency_weights(
        visibility_weights,
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        graph=graph,
        units=units,
        source_features=source_features,
        mode=args.distortion_mode,
        rarity_weight=float(args.semantic_rarity_weight),
        boundary_weight=float(args.semantic_boundary_weight),
        low_visibility_weight=float(args.semantic_low_visibility_weight),
        object_balance_power=float(args.object_balance_power),
    )
    fit_weights = apply_render_importance_to_weights(
        fit_weights,
        render_context,
        strength=float(args.render_distortion_weight),
    )
    source_to_block, partition_report = build_atlas_partition(
        partition_mode=partition_mode,
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        graph=graph,
        units=units,
        target_latents=target_latents_cpu,
        weights=fit_weights,
        latent_dim=int(base_model.latent_dim),
        rd_lambda=float(args.rd_lambda),
        num_residual_layers=int(args.num_residual_layers),
        residual_tokens_per_object=int(args.residual_tokens_per_object),
        block_budget_scale=float(args.atlas_block_budget_scale),
        partition_kmeans_iters=int(args.kmeans_iters),
        distortion_mode=args.distortion_mode,
        source_features=source_features,
        decoder_model=base_model,
        distortion_feature_weight=float(args.open_vocab_feature_weight),
        render_context=render_context,
        root_coalesce_rd_slack=float(args.root_coalesce_rd_slack),
        decode_device=device,
        decode_chunk_size=int(args.chunk_size),
    )
    num_blocks = int(partition_report["num_blocks"])

    object_latents = weighted_object_mean(
        target_latents_cpu,
        source_to_block,
        fit_weights,
        num_objects=num_blocks,
    )
    fit_on_device = str(device).startswith("cuda")
    target_latents = target_latents_cpu.to(device) if fit_on_device else target_latents_cpu
    current = object_latents[source_to_block].to(device if fit_on_device else object_latents.device).clone()
    residual_fit_weights = fit_weights.to(device) if fit_on_device else fit_weights
    fit_source_to_block = source_to_block.to(device) if fit_on_device else source_to_block
    residual_layers = []
    reports = []
    for layer_id in range(max(0, int(args.num_residual_layers))):
        residual = target_latents - current
        layer, layer_report = fit_residual_layer(
            residual,
            fit_source_to_block,
            residual_fit_weights,
            num_objects=num_blocks,
            max_tokens_per_object=int(args.residual_tokens_per_object),
            rd_lambda=float(args.rd_lambda),
            object_min_units=int(args.object_min_units),
            kmeans_iters=int(args.kmeans_iters),
        )
        residual_layers.append(layer)
        current = current + residual_values_from_layer(layer, source_to_block).to(current.device)
        reports.append({"layer": layer_id, **layer_report})

    model = ObjectSemanticAtlasModel(
        source_to_block,
        object_latents,
        {key: value.detach().cpu() for key, value in base_model.decoder.state_dict().items()},
        feature_dim=int(base_model.feature_dim),
        hidden_dims=list(base_model.hidden_dims),
        residual_layers=residual_layers,
        normalize_outputs=normalize_outputs,
    )
    cloud = None
    source_xyz = None
    if args.gaussians:
        cloud = GaussianCloud.load_ply(Path(args.gaussians).expanduser().resolve())
        if int(cloud.num_points) != num_sources:
            raise ValueError("--gaussians point count does not match the latent model.")
        source_xyz = cloud.xyz.detach().cpu().float()
    calibration_report: dict[str, float | int | str] = {
        "initial_render_distortion": 0.0,
        "final_render_distortion": 0.0,
        "render_calibration_seconds": 0.0,
        "render_calibration_iters": 0,
    }
    if render_context is not None and render_cache is not None and int(args.render_calibration_iters) > 0:
        if cloud is None:
            raise ValueError("--render-calibration-iters > 0 requires --gaussians.")
        calibration_report = calibrate_atlas_render_symbols(
            model,
            cloud=cloud,
            render_cache=render_cache,
            source_features=source_features,
            device=device,
            iterations=int(args.render_calibration_iters),
            lr=float(args.render_calibration_lr),
            view_batch=int(args.render_calibration_view_batch),
            chunk_size=int(args.chunk_size),
            gaussian_batch_size=int(args.render_calibration_gaussian_batch_size),
        )
    output_model = Path(args.output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().checkpoint(source_xyz=source_xyz), output_model)

    current_cpu = encode_atlas_latents(model, num_sources=num_sources, device=device, chunk_size=int(args.chunk_size))
    initial_error = weighted_latent_mse(target_latents_cpu, object_latents[source_to_block], visibility_weights)
    final_error = weighted_latent_mse(target_latents_cpu, current_cpu, visibility_weights)
    initial_fit_error = weighted_latent_mse(target_latents_cpu, object_latents[source_to_block], fit_weights)
    final_fit_error = weighted_latent_mse(target_latents_cpu, current_cpu, fit_weights)
    report = {
        "format": "osg_rdgs_object_semantic_atlas_report_v1",
        "codec_mode": "atlas-rd",
        "input_model": str(Path(args.model).expanduser().resolve()),
        "object_graph": str(Path(args.object_graph).expanduser().resolve()),
        "units": None if args.units is None else str(Path(args.units).expanduser().resolve()),
        "output_model": str(output_model.expanduser().resolve()),
        "num_sources": num_sources,
        "assignment_codec": "morton-rle-zlib" if source_xyz is not None else "zlib",
        "partition_mode": partition_mode,
        "block_source": partition_mode,
        "num_objects": int(graph["num_objects"]),
        "num_blocks": num_blocks,
        "latent_dim": int(base_model.latent_dim),
        "rd_lambda": float(args.rd_lambda),
        "distortion_mode": args.distortion_mode,
        "open_vocab_feature_weight": float(args.open_vocab_feature_weight),
        "semantic_rarity_weight": float(args.semantic_rarity_weight),
        "semantic_boundary_weight": float(args.semantic_boundary_weight),
        "semantic_low_visibility_weight": float(args.semantic_low_visibility_weight),
        "object_balance_power": float(args.object_balance_power),
        "root_coalesce_rd_slack": float(args.root_coalesce_rd_slack),
        "num_residual_layers": int(args.num_residual_layers),
        "residual_tokens_per_object": int(args.residual_tokens_per_object),
        "object_min_units": int(args.object_min_units),
        "atlas_block_budget_scale": float(args.atlas_block_budget_scale),
        **saliency_report,
        **render_context_report(render_context),
        **partition_report,
        **calibration_report,
        "object_base_latents": int(object_latents.shape[0]),
        "residual_tokens": int(sum(int(layer["tokens"].shape[0]) for layer in residual_layers)),
        "residual_active_blocks": int(sum(int(layer_report.get("active_blocks", 0)) for layer_report in reports)),
        "zero_residual_blocks": int(sum(int(layer_report.get("zero_residual_blocks", 0)) for layer_report in reports)),
        "initial_weighted_latent_mse": float(initial_error),
        "final_weighted_latent_mse": float(final_error),
        "relative_distortion": float(final_error / max(initial_error, 1e-12)),
        "initial_fit_weighted_latent_mse": float(initial_fit_error),
        "final_fit_weighted_latent_mse": float(final_fit_error),
        "relative_fit_distortion": float(final_fit_error / max(initial_fit_error, 1e-12)),
        "layers": reports,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "layers"}, indent=2, ensure_ascii=False))


def safe_torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_gaussian_feature_payload(
    path: str | Path,
    *,
    expected: int | None = None,
    normalize: bool = True,
) -> dict[str, Any]:
    return load_source_feature_payload(Path(path).expanduser().resolve(), expected=expected, normalize=normalize)


def source_weights_from_payload(payload: dict[str, Any], *, expected: int) -> torch.Tensor:
    weights = payload.get("weight_sum", payload.get("visibility_mass"))
    if weights is None:
        weights = torch.ones((expected,), dtype=torch.float32)
    weights = weights.detach().cpu().float().reshape(-1)
    if weights.numel() != expected:
        raise ValueError(f"Weight vector has {weights.numel()} entries; expected {expected}.")
    valid = payload.get("valid")
    if isinstance(valid, torch.Tensor) and valid.numel() == expected:
        weights = torch.where(valid.detach().cpu().bool(), weights, torch.zeros_like(weights))
    return weights.clamp_min(0.0) + 1e-6


def source_features_from_payload(payload: dict[str, Any], *, expected: int) -> torch.Tensor:
    features = payload.get("features")
    if not isinstance(features, torch.Tensor):
        raise ValueError("Source feature payload does not contain a tensor under key 'features'.")
    features = features.detach().cpu().float()
    if features.ndim != 2 or int(features.shape[0]) != int(expected):
        raise ValueError(f"Source feature tensor has shape {tuple(features.shape)}; expected [{expected}, D].")
    valid = payload.get("valid")
    if isinstance(valid, torch.Tensor) and valid.numel() == expected:
        features = torch.where(valid.detach().cpu().bool().reshape(-1, 1), features, torch.zeros_like(features))
    return features.float()


def build_semantic_saliency_weights(
    visibility_weights: torch.Tensor,
    *,
    source_to_object: torch.Tensor,
    source_to_unit: torch.Tensor | None,
    graph: dict[str, Any] | None,
    units: dict[str, Any] | None,
    source_features: torch.Tensor,
    mode: str,
    rarity_weight: float,
    boundary_weight: float,
    low_visibility_weight: float,
    object_balance_power: float,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    base = visibility_weights.detach().cpu().float().clamp_min(1e-8)
    if mode == "latent-mse":
        return base, {
            "semantic_saliency_enabled": 0,
            "semantic_saliency_mean": 1.0,
            "semantic_saliency_max": 1.0,
            "semantic_saliency_object_balance_power": 0.0,
            "semantic_saliency_source": "visibility-only",
        }
    if mode != "open-vocab-rd":
        raise ValueError(f"Unsupported distortion mode: {mode}")

    object_ids = source_to_object.detach().cpu().long()
    num_objects = int(object_ids.max().item() + 1) if object_ids.numel() else 0
    rarity = semantic_rarity_proxy(
        source_to_object=object_ids,
        source_to_unit=source_to_unit,
        graph=graph,
        source_features=source_features,
        weights=base,
        num_objects=num_objects,
    )
    boundary = boundary_proxy(units, expected=int(base.numel()))
    low_visibility = low_visibility_proxy(base, object_ids, num_objects=num_objects)
    multiplier = (
        1.0
        + max(0.0, float(rarity_weight)) * rarity
        + max(0.0, float(boundary_weight)) * boundary
        + max(0.0, float(low_visibility_weight)) * low_visibility
    ).clamp_min(1e-3)
    multiplier = object_normalized_multiplier(multiplier, object_ids, base, num_objects=num_objects)
    saliency = base * multiplier
    saliency = object_balance_weights(
        saliency,
        object_ids,
        num_objects=num_objects,
        power=max(0.0, float(object_balance_power)),
    )
    saliency = renormalize_total_mass(saliency, target_sum=float(base.sum()))
    ratio = saliency / base.clamp_min(1e-8)
    return saliency.clamp_min(1e-8), {
        "semantic_saliency_enabled": 1,
        "semantic_saliency_mean": float(ratio.mean()) if ratio.numel() else 1.0,
        "semantic_saliency_max": float(ratio.max()) if ratio.numel() else 1.0,
        "semantic_rarity_mean": float(rarity.mean()) if rarity.numel() else 0.0,
        "semantic_boundary_mean": float(boundary.mean()) if boundary.numel() else 0.0,
        "semantic_low_visibility_mean": float(low_visibility.mean()) if low_visibility.numel() else 0.0,
        "semantic_saliency_object_balance_power": float(object_balance_power),
        "semantic_saliency_source": "source-features",
    }


def semantic_rarity_proxy(
    *,
    source_to_object: torch.Tensor,
    source_to_unit: torch.Tensor | None,
    graph: dict[str, Any] | None,
    source_features: torch.Tensor,
    weights: torch.Tensor,
    num_objects: int,
) -> torch.Tensor:
    features = F.normalize(source_features.detach().cpu().float(), dim=1, eps=1e-6)
    object_features = weighted_feature_mean(features, source_to_object, weights, num_groups=num_objects)
    source_rarity = (1.0 - (features * object_features[source_to_object]).sum(dim=1)).clamp_min(0.0)
    unit_rarity = unit_contrast_proxy(
        values=features,
        source_to_unit=source_to_unit,
        graph=graph,
        object_values=object_features,
        weights=weights,
        cosine=True,
    )
    if unit_rarity is not None:
        source_rarity = torch.maximum(source_rarity, unit_rarity)
    return normalize_proxy(source_rarity)


def unit_contrast_proxy(
    *,
    values: torch.Tensor,
    source_to_unit: torch.Tensor | None,
    graph: dict[str, Any] | None,
    object_values: torch.Tensor,
    weights: torch.Tensor,
    cosine: bool,
) -> torch.Tensor | None:
    if source_to_unit is None or graph is None:
        return None
    unit_to_object = graph.get("unit_to_object")
    if not isinstance(unit_to_object, torch.Tensor):
        return None
    source_to_unit = source_to_unit.detach().cpu().long()
    unit_to_object = unit_to_object.detach().cpu().long()
    if unit_to_object.numel() == 0:
        return None
    num_units = int(unit_to_object.numel())
    if cosine:
        unit_values = weighted_feature_mean(values, source_to_unit, weights, num_groups=num_units)
        contrast = (1.0 - (unit_values * object_values[unit_to_object.clamp(0, object_values.shape[0] - 1)]).sum(dim=1)).clamp_min(0.0)
    else:
        unit_values = weighted_object_mean(values, source_to_unit, weights, num_objects=num_units)
        contrast = (
            unit_values - object_values[unit_to_object.clamp(0, object_values.shape[0] - 1)]
        ).square().sum(dim=1).sqrt()
    return contrast[source_to_unit]


def boundary_proxy(units: dict[str, Any] | None, *, expected: int) -> torch.Tensor:
    if units is None:
        return torch.zeros((expected,), dtype=torch.float32)
    boundary = units.get("boundary_probability")
    if not isinstance(boundary, torch.Tensor) or boundary.numel() != expected:
        return torch.zeros((expected,), dtype=torch.float32)
    return boundary.detach().cpu().float().reshape(-1).clamp(0.0, 1.0)


def low_visibility_proxy(weights: torch.Tensor, source_to_object: torch.Tensor, *, num_objects: int) -> torch.Tensor:
    if weights.numel() == 0 or num_objects <= 0:
        return torch.zeros_like(weights)
    object_sum = torch.zeros((num_objects,), dtype=torch.float32)
    object_count = torch.zeros((num_objects,), dtype=torch.float32)
    object_sum.index_add_(0, source_to_object, weights.float())
    object_count.index_add_(0, source_to_object, torch.ones_like(weights.float()))
    object_mean = object_sum / object_count.clamp_min(1.0)
    ratio = weights.float() / object_mean[source_to_object].clamp_min(1e-8)
    return (1.0 - ratio.clamp(max=1.0)).clamp(0.0, 1.0)


def object_normalized_multiplier(
    multiplier: torch.Tensor,
    source_to_object: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_objects: int,
) -> torch.Tensor:
    if multiplier.numel() == 0 or num_objects <= 0:
        return multiplier
    weighted_sum = torch.zeros((num_objects,), dtype=torch.float32)
    denom = torch.zeros((num_objects,), dtype=torch.float32)
    weighted_sum.index_add_(0, source_to_object, multiplier.float() * weights.float())
    denom.index_add_(0, source_to_object, weights.float())
    object_mean = weighted_sum / denom.clamp_min(1e-8)
    return multiplier.float() / object_mean[source_to_object].clamp_min(1e-6)


def object_balance_weights(
    weights: torch.Tensor,
    source_to_object: torch.Tensor,
    *,
    num_objects: int,
    power: float,
) -> torch.Tensor:
    if weights.numel() == 0 or num_objects <= 0 or power <= 0:
        return weights
    object_mass = torch.zeros((num_objects,), dtype=torch.float32)
    object_mass.index_add_(0, source_to_object, weights.float())
    active = object_mass > 1e-8
    if not active.any():
        return weights
    mean_mass = object_mass[active].mean()
    scale = torch.ones_like(object_mass)
    scale[active] = (mean_mass / object_mass[active].clamp_min(1e-8)).clamp(0.05, 20.0).pow(float(power))
    return weights.float() * scale[source_to_object]


def renormalize_total_mass(weights: torch.Tensor, *, target_sum: float) -> torch.Tensor:
    total = float(weights.sum())
    if total <= 1e-12 or target_sum <= 0:
        return weights
    return weights * (float(target_sum) / total)


def normalize_proxy(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().cpu().float().clamp_min(0.0)
    if values.numel() == 0:
        return values
    positive = values[values > 0]
    if positive.numel() == 0:
        return torch.zeros_like(values)
    scale = torch.quantile(positive, 0.95).clamp_min(1e-8)
    return (values / scale).clamp(0.0, 1.0)


def weighted_feature_mean(
    values: torch.Tensor,
    group_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_groups: int,
) -> torch.Tensor:
    values = F.normalize(values.detach().cpu().float(), dim=1, eps=1e-6)
    group_ids = group_ids.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    total = torch.zeros((num_groups, values.shape[1]), dtype=torch.float32)
    denom = torch.zeros((num_groups,), dtype=torch.float32)
    total.index_add_(0, group_ids, values * weights[:, None])
    denom.index_add_(0, group_ids, weights)
    mean = total / denom.clamp_min(1e-8)[:, None]
    missing = denom <= 1e-8
    if missing.any() and (~missing).any():
        mean[missing] = mean[~missing].mean(dim=0)
    return F.normalize(mean, dim=1, eps=1e-6)


def build_atlas_partition(
    *,
    partition_mode: str,
    source_to_object: torch.Tensor,
    source_to_unit: torch.Tensor | None,
    graph: dict[str, Any],
    units: dict[str, Any] | None,
    target_latents: torch.Tensor,
    weights: torch.Tensor,
    latent_dim: int,
    rd_lambda: float,
    num_residual_layers: int,
    residual_tokens_per_object: int,
    block_budget_scale: float,
    partition_kmeans_iters: int = 16,
    distortion_mode: str = "open-vocab-rd",
    source_features: torch.Tensor,
    decoder_model: MlpLatentSemanticLayerModel | None = None,
    distortion_feature_weight: float = 0.35,
    render_context: dict[str, Any] | None = None,
    root_coalesce_rd_slack: float = 1.0,
    decode_device: torch.device | None = None,
    decode_chunk_size: int = 65536,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    source_to_object = source_to_object.detach().cpu().long()
    num_sources = int(source_to_object.numel())
    num_objects = int(graph["num_objects"])
    if partition_mode == "objects":
        return source_to_object, {
            "partition_mode": "objects",
            "num_blocks": num_objects,
            "block_budget": num_objects,
            "num_candidate_units": 0,
            "num_split_objects": 0,
            "num_blocks_from_objects": num_objects,
            "num_blocks_from_units": 0,
            "partition_rate_proxy": 0.0,
            "partition_distortion_drop": 0.0,
        }
    if source_to_unit is None or units is None:
        raise ValueError(f"--partition-mode {partition_mode} requires units.")
    source_to_unit = source_to_unit.detach().cpu().long()
    num_units = int(units["num_units"])
    unit_sizes = torch.bincount(source_to_unit, minlength=num_units).long()
    active_units = torch.nonzero(unit_sizes > 0, as_tuple=False).flatten()
    if partition_mode == "units":
        return source_to_unit, {
            "partition_mode": "units",
            "num_blocks": num_units,
            "block_budget": num_units,
            "num_candidate_units": int(active_units.numel()),
            "num_split_objects": num_objects,
            "num_blocks_from_objects": 0,
            "num_blocks_from_units": num_units,
            "partition_rate_proxy": 0.0,
            "partition_distortion_drop": 0.0,
        }
    if partition_mode != "adaptive-rd":
        raise ValueError(f"Unsupported partition mode: {partition_mode}")

    unit_to_object = graph.get("unit_to_object")
    if not isinstance(unit_to_object, torch.Tensor):
        raise ValueError("adaptive-rd partition requires unit_to_object in object graph.")
    unit_to_object = unit_to_object.detach().cpu().long()
    if int(unit_to_object.numel()) != num_units:
        raise ValueError("unit_to_object and units assignment have different unit counts.")

    original_num_objects = int(num_objects)
    block_budget = adaptive_block_budget(
        num_candidate_units=int(active_units.numel()),
        block_budget_scale=float(block_budget_scale),
    )
    root_budget = adaptive_root_budget(num_objects=int(num_objects), block_budget=int(block_budget))
    root_coalesced_objects = 0
    coalesce_report: dict[str, float | int | str] = {
        "rd_protected_roots": 0,
        "rd_coalesce_candidate_roots": int(num_objects),
        "rd_coalesce_distortion_increase": 0.0,
        "rd_coalesce_saved_rate_proxy": 0.0,
    }
    if num_objects > root_budget:
        if distortion_mode == "open-vocab-rd":
            source_to_object, unit_to_object, num_objects, root_coalesced_objects, coalesce_report = coalesce_object_roots_rd_aware(
                source_to_object=source_to_object,
                unit_to_object=unit_to_object,
                target_latents=target_latents,
                weights=weights,
                num_objects=num_objects,
                target_roots=root_budget,
                iters=max(1, int(partition_kmeans_iters)),
                latent_dim=int(latent_dim),
                rd_lambda=float(rd_lambda),
                num_residual_layers=int(num_residual_layers),
                residual_tokens_per_object=int(residual_tokens_per_object),
                source_features=source_features,
                decoder_model=decoder_model,
                distortion_feature_weight=float(distortion_feature_weight),
                render_context=render_context,
                rd_slack=float(root_coalesce_rd_slack),
                decode_device=decode_device,
                decode_chunk_size=int(decode_chunk_size),
            )
        else:
            source_to_object, unit_to_object, num_objects, root_coalesced_objects = coalesce_object_roots(
                source_to_object=source_to_object,
                unit_to_object=unit_to_object,
                target_latents=target_latents,
                weights=weights,
                num_objects=num_objects,
                target_roots=root_budget,
                iters=max(1, int(partition_kmeans_iters)),
            )
    object_unit_counts = torch.zeros((num_objects,), dtype=torch.long)
    object_unit_counts.index_add_(0, unit_to_object[active_units], torch.ones_like(active_units, dtype=torch.long))
    extra_budget = max(0, int(block_budget) - num_objects)

    split_units = torch.zeros((num_units,), dtype=torch.bool)
    selected_drop = 0.0
    selected_rate = 0.0
    selected_full_objects = 0
    selected_partial_units = 0
    if extra_budget > 0:
        object_means = weighted_object_mean(target_latents, source_to_object, weights, num_objects=num_objects)
        object_sse = weighted_group_distortion(
            target_latents,
            source_to_object,
            weights,
            means=object_means,
            mode=distortion_mode,
            source_features=source_features,
            decoder_model=decoder_model,
            feature_weight=distortion_feature_weight,
            render_context=render_context,
            decode_device=decode_device,
            decode_chunk_size=decode_chunk_size,
        )
        unit_means = weighted_object_mean(target_latents, source_to_unit, weights, num_objects=num_units)
        unit_sse = weighted_group_distortion(
            target_latents,
            source_to_unit,
            weights,
            means=unit_means,
            mode=distortion_mode,
            source_features=source_features,
            decoder_model=decoder_model,
            feature_weight=distortion_feature_weight,
            render_context=render_context,
            decode_device=decode_device,
            decode_chunk_size=decode_chunk_size,
        )
        unit_object_means = object_means[unit_to_object.clamp(0, num_objects - 1)]
        unit_object_sse = weighted_group_distortion(
            target_latents,
            source_to_unit,
            weights,
            means=unit_object_means,
            mode=distortion_mode,
            source_features=source_features,
            decoder_model=decoder_model,
            feature_weight=distortion_feature_weight,
            render_context=render_context,
            decode_device=decode_device,
            decode_chunk_size=decode_chunk_size,
        )
        unit_drop = (unit_object_sse - unit_sse).clamp_min(0.0)
        split_sse = torch.zeros((num_objects,), dtype=torch.float32)
        split_sse.index_add_(0, unit_to_object[active_units], unit_sse[active_units])
        split_drop = (object_sse - split_sse).clamp_min(0.0)

        object_sizes = torch.bincount(source_to_object, minlength=num_objects).float()
        unit_weight = torch.zeros((num_units,), dtype=torch.float32)
        unit_weight.index_add_(0, source_to_unit, weights.float())
        object_weight = torch.zeros((num_objects,), dtype=torch.float32)
        object_weight.index_add_(0, source_to_object, weights.float())
        p = unit_weight[active_units] / object_weight[unit_to_object[active_units]].clamp_min(1e-8)
        entropy_terms = -(p.clamp_min(1e-12) * torch.log2(p.clamp_min(1e-12)))
        object_entropy = torch.zeros((num_objects,), dtype=torch.float32)
        object_entropy.index_add_(0, unit_to_object[active_units], entropy_terms)

        inc_blocks = (object_unit_counts - 1).clamp_min(0).float()
        assignment_rate = object_sizes * object_entropy / 64.0
        base_rate = inc_blocks * float(latent_dim)
        residual_rate = inc_blocks * float(max(1, int(num_residual_layers))) * float(max(1, int(residual_tokens_per_object))) * float(latent_dim) * 0.25
        rate = (base_rate + assignment_rate + residual_rate).clamp_min(1e-8)
        score = split_drop / rate
        order = torch.argsort(score, descending=True)
        used_extra = 0
        for object_id in order.tolist():
            inc = int(object_unit_counts[object_id] - 1)
            if inc <= 0:
                continue
            drop = float(split_drop[object_id])
            cost = float(rate[object_id])
            if drop <= float(rd_lambda) * cost:
                continue
            if used_extra + inc > extra_budget:
                remaining = int(extra_budget) - int(used_extra)
                if remaining <= 0:
                    break
                local_units = active_units[unit_to_object[active_units] == int(object_id)]
                unit_rate = partial_unit_split_rate_proxy(
                    latent_dim=int(latent_dim),
                    num_residual_layers=int(num_residual_layers),
                    residual_tokens_per_object=int(residual_tokens_per_object),
                )
                local_score = unit_drop[local_units] / max(float(unit_rate), 1e-8)
                local_order = local_units[torch.argsort(local_score, descending=True)]
                for unit_id in local_order.tolist():
                    unit_gain = float(unit_drop[int(unit_id)])
                    if unit_gain <= float(rd_lambda) * float(unit_rate):
                        continue
                    split_units[int(unit_id)] = True
                    used_extra += 1
                    selected_drop += unit_gain
                    selected_rate += float(unit_rate)
                    selected_partial_units += 1
                    if used_extra >= int(extra_budget):
                        break
                if used_extra >= int(extra_budget):
                    break
                continue
            local_units = active_units[unit_to_object[active_units] == int(object_id)]
            split_units[local_units] = True
            used_extra += inc
            selected_drop += drop
            selected_rate += cost
            selected_full_objects += 1
            if used_extra >= extra_budget:
                break

    source_to_block, blocks_from_objects, blocks_from_units = materialize_adaptive_blocks(
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        unit_to_object=unit_to_object,
        active_units=active_units,
        split_units=split_units,
        num_objects=num_objects,
    )
    split_object_ids = torch.unique(unit_to_object[active_units[split_units[active_units]]])
    return source_to_block, {
        "partition_mode": "adaptive-rd",
        "num_blocks": int(source_to_block.max().item() + 1) if source_to_block.numel() else 0,
        "block_budget": int(block_budget),
        "num_candidate_units": int(active_units.numel()),
        "num_graph_objects": int(original_num_objects),
        "root_block_budget": int(root_budget),
        "num_coalesced_objects": int(root_coalesced_objects),
        "num_split_objects": int(split_object_ids.numel()),
        "num_fully_split_objects": int(selected_full_objects),
        "num_partially_split_units": int(selected_partial_units),
        "num_blocks_from_objects": int(blocks_from_objects),
        "num_blocks_from_units": int(blocks_from_units),
        "partition_rate_proxy": float(selected_rate),
        "partition_distortion_drop": float(selected_drop),
        **coalesce_report,
    }


def adaptive_block_budget(*, num_candidate_units: int, block_budget_scale: float) -> int:
    if num_candidate_units <= 0:
        return 0
    sqrt_budget = max(64, int(round(float(block_budget_scale) * (float(num_candidate_units) ** 0.5))))
    linear_budget = int(round(0.15 * float(num_candidate_units))) if int(num_candidate_units) >= 512 else 0
    return min(
        int(num_candidate_units),
        max(sqrt_budget, linear_budget),
    )


def adaptive_root_budget(*, num_objects: int, block_budget: int) -> int:
    if int(num_objects) <= int(block_budget):
        return int(num_objects)
    if int(block_budget) <= 1:
        return 1
    reserve_fraction = 0.25 if int(block_budget) >= 96 else 0.15
    split_reserve = max(1, int(round(float(block_budget) * reserve_fraction)))
    return max(1, min(int(num_objects), int(block_budget) - split_reserve))


def assign_object_roots_by_kmeans(
    *,
    source_to_object: torch.Tensor,
    target_latents: torch.Tensor,
    weights: torch.Tensor,
    num_objects: int,
    target_roots: int,
    iters: int,
) -> tuple[torch.Tensor, int]:
    target_roots = max(1, min(int(target_roots), int(num_objects)))
    object_means = weighted_object_mean(target_latents, source_to_object, weights, num_objects=num_objects)
    object_weights = torch.zeros((num_objects,), dtype=torch.float32)
    object_weights.index_add_(0, source_to_object.long(), weights.float().clamp_min(1e-8))
    object_to_root, _ = weighted_kmeans(object_means, object_weights.clamp_min(1e-8), k=target_roots, iters=iters)
    used = torch.unique(object_to_root, sorted=True)
    remap = torch.full((target_roots,), fill_value=-1, dtype=torch.long)
    remap[used] = torch.arange(int(used.numel()), dtype=torch.long)
    object_to_root = remap[object_to_root].long()
    return object_to_root, int(used.numel())


def coalesce_object_roots(
    *,
    source_to_object: torch.Tensor,
    unit_to_object: torch.Tensor,
    target_latents: torch.Tensor,
    weights: torch.Tensor,
    num_objects: int,
    target_roots: int,
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    object_to_root, num_roots = assign_object_roots_by_kmeans(
        source_to_object=source_to_object,
        target_latents=target_latents,
        weights=weights,
        num_objects=num_objects,
        target_roots=target_roots,
        iters=iters,
    )
    source_to_root = object_to_root[source_to_object.long()].long()
    unit_to_root = object_to_root[unit_to_object.long()].long()
    return source_to_root, unit_to_root, num_roots, int(num_objects) - num_roots


def coalesce_object_roots_rd_aware(
    *,
    source_to_object: torch.Tensor,
    unit_to_object: torch.Tensor,
    target_latents: torch.Tensor,
    weights: torch.Tensor,
    num_objects: int,
    target_roots: int,
    iters: int,
    latent_dim: int,
    rd_lambda: float,
    num_residual_layers: int,
    residual_tokens_per_object: int,
    source_features: torch.Tensor,
    decoder_model: MlpLatentSemanticLayerModel | None,
    distortion_feature_weight: float,
    render_context: dict[str, Any] | None,
    rd_slack: float,
    decode_device: torch.device | None = None,
    decode_chunk_size: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor, int, int, dict[str, float | int | str]]:
    object_to_candidate, candidate_roots = assign_object_roots_by_kmeans(
        source_to_object=source_to_object,
        target_latents=target_latents,
        weights=weights,
        num_objects=num_objects,
        target_roots=target_roots,
        iters=iters,
    )
    candidate_source_to_root = object_to_candidate[source_to_object.long()]
    object_means = weighted_object_mean(target_latents, source_to_object, weights, num_objects=num_objects)
    root_means = weighted_object_mean(target_latents, candidate_source_to_root, weights, num_objects=candidate_roots)
    object_base_dist = weighted_group_distortion(
        target_latents,
        source_to_object,
        weights,
        means=object_means,
        mode="open-vocab-rd",
        source_features=source_features,
        decoder_model=decoder_model,
        feature_weight=distortion_feature_weight,
        render_context=render_context,
        decode_device=decode_device,
        decode_chunk_size=decode_chunk_size,
    )
    object_as_root_means = root_means[object_to_candidate.clamp(0, candidate_roots - 1)]
    root_dist_by_object = weighted_group_distortion(
        target_latents,
        source_to_object,
        weights,
        means=object_as_root_means,
        mode="open-vocab-rd",
        source_features=source_features,
        decoder_model=decoder_model,
        feature_weight=distortion_feature_weight,
        render_context=render_context,
        decode_device=decode_device,
        decode_chunk_size=decode_chunk_size,
    )
    merge_cost = (root_dist_by_object - object_base_dist).clamp_min(0.0)
    saved_roots = max(0, int(num_objects) - int(candidate_roots))
    root_rate = root_rate_proxy(
        latent_dim=int(latent_dim),
        num_residual_layers=int(num_residual_layers),
        residual_tokens_per_object=int(residual_tokens_per_object),
    )
    threshold = float(rd_lambda) * float(root_rate) * max(0.0, float(rd_slack))
    protected = merge_cost > threshold
    protected = enforce_rd_coalesce_budget(
        protected,
        object_to_candidate=object_to_candidate,
        merge_cost=merge_cost,
        num_objects=int(num_objects),
        rd_lambda=float(rd_lambda),
        root_rate=float(root_rate),
        rd_slack=float(rd_slack),
    )
    if int(protected.sum()) == 0:
        source_to_root = object_to_candidate[source_to_object.long()].long()
        unit_to_root = object_to_candidate[unit_to_object.long()].long()
        return (
            source_to_root,
            unit_to_root,
            int(candidate_roots),
            int(num_objects) - int(candidate_roots),
            {
                "rd_protected_roots": 0,
                "rd_coalesce_candidate_roots": int(candidate_roots),
                "rd_coalesce_distortion_increase": float(merge_cost.sum()),
                "rd_coalesce_saved_rate_proxy": float(saved_roots * root_rate),
            },
        )

    object_to_root = torch.full((num_objects,), fill_value=-1, dtype=torch.long)
    root_id = 0
    for object_id in torch.nonzero(protected, as_tuple=False).flatten().tolist():
        object_to_root[int(object_id)] = root_id
        root_id += 1
    unprotected = ~protected
    for candidate_id in torch.unique(object_to_candidate[unprotected], sorted=True).tolist():
        members = unprotected & (object_to_candidate == int(candidate_id))
        if members.any():
            object_to_root[members] = root_id
            root_id += 1
    if (object_to_root < 0).any():
        missing = object_to_root < 0
        object_to_root[missing] = torch.arange(root_id, root_id + int(missing.sum()), dtype=torch.long)
        root_id += int(missing.sum())
    source_to_root = object_to_root[source_to_object.long()].long()
    unit_to_root = object_to_root[unit_to_object.long()].long()
    num_roots = int(root_id)
    return (
        source_to_root,
        unit_to_root,
        num_roots,
        int(num_objects) - num_roots,
        {
            "rd_protected_roots": int(protected.sum()),
            "rd_coalesce_candidate_roots": int(candidate_roots),
            "rd_coalesce_distortion_increase": float(merge_cost[~protected].sum()),
            "rd_coalesce_protected_distortion": float(merge_cost[protected].sum()),
            "rd_coalesce_saved_rate_proxy": float(max(0, int(num_objects) - num_roots) * root_rate),
        },
    )


def enforce_rd_coalesce_budget(
    protected: torch.Tensor,
    *,
    object_to_candidate: torch.Tensor,
    merge_cost: torch.Tensor,
    num_objects: int,
    rd_lambda: float,
    root_rate: float,
    rd_slack: float,
) -> torch.Tensor:
    protected = protected.detach().cpu().bool().clone()
    if int(num_objects) <= 1 or protected.numel() == 0:
        return protected
    unprotected = torch.nonzero(~protected, as_tuple=False).flatten()
    if unprotected.numel() == 0:
        return protected
    order = unprotected[torch.argsort(merge_cost[unprotected], descending=True)]
    for object_id in order.tolist():
        roots = coalesced_root_count(object_to_candidate, protected)
        saved_roots = max(0, int(num_objects) - int(roots))
        allowed_cost = float(rd_lambda) * float(root_rate) * float(saved_roots) * max(0.0, float(rd_slack))
        current_cost = float(merge_cost[~protected].sum())
        if current_cost <= allowed_cost or saved_roots <= 0:
            break
        protected[int(object_id)] = True
    return protected


def coalesced_root_count(object_to_candidate: torch.Tensor, protected: torch.Tensor) -> int:
    protected_count = int(protected.sum())
    unprotected = ~protected
    if not unprotected.any():
        return protected_count
    candidate_count = int(torch.unique(object_to_candidate[unprotected]).numel())
    return protected_count + candidate_count


def materialize_adaptive_blocks(
    *,
    source_to_object: torch.Tensor,
    source_to_unit: torch.Tensor,
    unit_to_object: torch.Tensor,
    active_units: torch.Tensor,
    split_units: torch.Tensor,
    num_objects: int,
) -> tuple[torch.Tensor, int, int]:
    object_block = torch.full((num_objects,), fill_value=-1, dtype=torch.long)
    unit_block = torch.full((int(unit_to_object.numel()),), fill_value=-1, dtype=torch.long)
    block_id = 0
    blocks_from_objects = 0
    blocks_from_units = 0
    for object_id in range(num_objects):
        local_units = active_units[unit_to_object[active_units] == int(object_id)]
        local_split_units = local_units[split_units[local_units]]
        if int(local_split_units.numel()) == int(local_units.numel()) and int(local_units.numel()) > 0:
            for unit_id in local_split_units.tolist():
                unit_block[int(unit_id)] = block_id
                block_id += 1
                blocks_from_units += 1
        elif int(local_split_units.numel()) > 0:
            object_block[object_id] = block_id
            block_id += 1
            blocks_from_objects += 1
            for unit_id in local_split_units.tolist():
                unit_block[int(unit_id)] = block_id
                block_id += 1
                blocks_from_units += 1
        else:
            object_block[object_id] = block_id
            block_id += 1
            blocks_from_objects += 1
    unit_source_block = unit_block[source_to_unit]
    object_source_block = object_block[source_to_object]
    source_to_block = torch.where(unit_source_block >= 0, unit_source_block, object_source_block)
    if (source_to_block < 0).any():
        raise RuntimeError("Adaptive atlas partition left some source Gaussians without a block.")
    return source_to_block.long(), blocks_from_objects, blocks_from_units


def partial_unit_split_rate_proxy(
    *,
    latent_dim: int,
    num_residual_layers: int,
    residual_tokens_per_object: int,
) -> float:
    base_rate = float(latent_dim)
    residual_rate = (
        float(max(1, int(num_residual_layers)))
        * float(max(1, int(residual_tokens_per_object)))
        * float(latent_dim)
        * 0.25
    )
    return base_rate + residual_rate


def root_rate_proxy(
    *,
    latent_dim: int,
    num_residual_layers: int,
    residual_tokens_per_object: int,
) -> float:
    return partial_unit_split_rate_proxy(
        latent_dim=int(latent_dim),
        num_residual_layers=int(num_residual_layers),
        residual_tokens_per_object=int(residual_tokens_per_object),
    )


def encode_source_latents(
    model: MlpLatentSemanticLayerModel,
    *,
    num_sources: int,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    model = model.to(device).eval()
    latents = torch.empty((num_sources, int(model.latent_dim)), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, num_sources, max(1, int(chunk_size))):
            end = min(start + max(1, int(chunk_size)), num_sources)
            ids = torch.arange(start, end, dtype=torch.long, device=device)
            latents[start:end] = model.latent_for(ids).detach().cpu().float()
    return latents


def weighted_object_mean(
    values: torch.Tensor,
    source_to_object: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_objects: int,
) -> torch.Tensor:
    values = values.detach().cpu().float()
    ids = source_to_object.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    total = torch.zeros((num_objects, values.shape[1]), dtype=torch.float32)
    denom = torch.zeros((num_objects,), dtype=torch.float32)
    total.index_add_(0, ids, values * weights[:, None])
    denom.index_add_(0, ids, weights)
    mean = total / denom.clamp_min(1e-8)[:, None]
    missing = denom <= 1e-8
    if missing.any() and (~missing).any():
        mean[missing] = mean[~missing].mean(dim=0)
    return mean


def weighted_group_sse(
    values: torch.Tensor,
    group_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    means: torch.Tensor,
) -> torch.Tensor:
    values = values.detach().cpu().float()
    group_ids = group_ids.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    means = means.detach().cpu().float()
    err = (values - means[group_ids]).square().sum(dim=1) * weights
    total = torch.zeros((means.shape[0],), dtype=torch.float32)
    total.index_add_(0, group_ids, err.float())
    return total


def weighted_group_distortion(
    values: torch.Tensor,
    group_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    means: torch.Tensor,
    mode: str,
    source_features: torch.Tensor,
    decoder_model: MlpLatentSemanticLayerModel | None,
    feature_weight: float,
    render_context: dict[str, Any] | None = None,
    decode_device: torch.device | None = None,
    decode_chunk_size: int = 65536,
) -> torch.Tensor:
    latent_dist = weighted_group_sse(values, group_ids, weights, means=means)
    if decoder_model is None:
        return latent_dist
    if mode not in {"latent-mse", "open-vocab-rd"}:
        raise ValueError(f"Unsupported distortion mode: {mode}")
    total = latent_dist
    if mode == "open-vocab-rd" and float(feature_weight) > 0:
        feature_dist = weighted_decoded_feature_distortion(
            source_features,
            group_ids,
            weights,
            means=means,
            decoder_model=decoder_model,
            decode_device=decode_device,
            decode_chunk_size=decode_chunk_size,
        )
        total = total + float(feature_weight) * float(max(1, values.shape[1])) * feature_dist
    if render_context is not None and float(render_context.get("distortion_weight", 0.0)) > 0:
        render_dist = weighted_projected_group_distortion(
            decoder_model=decoder_model,
            decoder=decode_latent_rows,
            means=means,
            group_ids=group_ids,
            weights=weights,
            render_context=render_context,
            decode_device=decode_device,
            decode_chunk_size=decode_chunk_size,
        )
        total = total + float(render_context["distortion_weight"]) * float(max(1, values.shape[1])) * render_dist
    return total


def weighted_decoded_feature_distortion(
    source_features: torch.Tensor,
    group_ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    means: torch.Tensor,
    decoder_model: MlpLatentSemanticLayerModel,
    decode_device: torch.device | None,
    decode_chunk_size: int,
) -> torch.Tensor:
    group_ids = group_ids.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    normalize = bool(getattr(decoder_model, "normalize_outputs", True))
    target = source_features.detach().cpu().float()
    if normalize:
        target = F.normalize(target, dim=1, eps=1e-6)
    decoded = decode_latent_rows(
        decoder_model,
        means.detach().cpu().float(),
        device=decode_device,
        chunk_size=int(decode_chunk_size),
    )
    if normalize:
        cos = (target * decoded[group_ids]).sum(dim=1).clamp(-1.0, 1.0)
        err = (1.0 - cos).clamp_min(0.0) * weights
    else:
        err = (target - decoded[group_ids]).square().sum(dim=1) * weights
    total = torch.zeros((means.shape[0],), dtype=torch.float32)
    total.index_add_(0, group_ids, err.float())
    return total


def decode_latent_rows(
    model: MlpLatentSemanticLayerModel,
    latents: torch.Tensor,
    *,
    device: torch.device | None,
    chunk_size: int,
) -> torch.Tensor:
    if latents.numel() == 0:
        return torch.empty((latents.shape[0], int(model.feature_dim)), dtype=torch.float32)
    target_device = device or next(model.decoder.parameters()).device
    model = model.to(target_device).eval()
    decoded = torch.empty((latents.shape[0], int(model.feature_dim)), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, latents.shape[0], max(1, int(chunk_size))):
            end = min(start + max(1, int(chunk_size)), latents.shape[0])
            features = model.decode_latents(
                latents[start:end].to(target_device),
                normalize=bool(getattr(model, "normalize_outputs", True)),
            )
            decoded[start:end] = features.detach().cpu().float()
    return decoded


def encode_atlas_latents(
    model: ObjectSemanticAtlasModel,
    *,
    num_sources: int,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    target = device if str(device).startswith("cuda") and torch.cuda.is_available() else torch.device("cpu")
    model = model.to(target).eval()
    latents = torch.empty((int(num_sources), int(model.latent_dim)), dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, int(num_sources), max(1, int(chunk_size))):
            end = min(start + max(1, int(chunk_size)), int(num_sources))
            ids = torch.arange(start, end, dtype=torch.long, device=target)
            latents[start:end] = model.latent_for(ids).detach().cpu().float()
    return latents


def calibrate_atlas_render_symbols(
    model: ObjectSemanticAtlasModel,
    *,
    cloud: GaussianCloud,
    render_cache: dict[str, Any],
    source_features: torch.Tensor,
    device: torch.device,
    iterations: int,
    lr: float,
    view_batch: int,
    chunk_size: int,
    gaussian_batch_size: int,
) -> dict[str, float | int | str]:
    if int(iterations) <= 0:
        return {
            "initial_render_distortion": 0.0,
            "final_render_distortion": 0.0,
            "render_calibration_seconds": 0.0,
            "render_calibration_iters": 0,
        }
    if not str(device).startswith("cuda"):
        raise RuntimeError("Render calibration requires a CUDA rasterizer device.")

    cameras = cache_cameras(render_cache)
    views = list(render_cache.get("views", []))
    if not cameras or not views:
        return {
            "initial_render_distortion": 0.0,
            "final_render_distortion": 0.0,
            "render_calibration_seconds": 0.0,
            "render_calibration_iters": 0,
        }
    target_device = device
    model = model.to(target_device)
    for param in model.decoder.parameters():
        param.requires_grad_(False)
    params = [model.object_latents]
    params.extend(layer.tokens for layer in model.residual_layers if layer.tokens.numel() > 0)
    anchors = [param.detach().clone() for param in params]
    optimizer = torch.optim.Adam(params, lr=float(lr))
    projection = render_cache["projection"].detach().float().to(target_device)
    projected_model = ProjectedSemanticModel(model, projection).to(target_device)
    render_cfg = SemanticRenderConfig(
        backend="rasterizer",
        rasterizer_device=str(target_device),
        rasterizer_chunk_size=min(256, int(projection.shape[0])),
        rasterizer_gaussian_batch_size=max(1, int(gaussian_batch_size)),
        rasterizer_return_cpu=False,
        rasterizer_cache_tensors=True,
        rasterizer_cache_source_latents=False,
        normalize_features=True,
    )
    source_features = source_features.detach().cpu().float()
    if bool(getattr(model, "normalize_outputs", True)):
        source_features = F.normalize(source_features, dim=1, eps=1e-6)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(23)
    initial_render = evaluate_render_cache_distortion(
        projected_model,
        cloud=cloud,
        cameras=cameras,
        views=views,
        config=render_cfg,
        max_views=min(len(views), max(1, int(view_batch))),
    )
    start_time = time.perf_counter()
    for _ in range(int(iterations)):
        order = torch.randperm(len(views), generator=generator)[: max(1, min(int(view_batch), len(views)))]
        optimizer.zero_grad(set_to_none=True)
        render_loss_value = torch.zeros((), dtype=torch.float32, device=target_device)
        render_scale = 1.0 / float(max(1, int(order.numel())))
        for view_id in order.tolist():
            rendered = render_semantic_features_rasterizer_differentiable(
                cloud,
                cameras[int(view_id)],
                projected_model,
                config=render_cfg,
            )
            view_loss = render_feature_map_loss(
                rendered["feature"],
                views[int(view_id)]["target_feature"],
                views[int(view_id)]["target_alpha"],
            )
            render_loss_value = render_loss_value + view_loss.detach() * render_scale
            (view_loss * render_scale).backward()
        source_loss = sampled_source_cosine_loss(
            model,
            source_features,
            device=target_device,
            chunk_size=min(max(1, int(chunk_size)), 65536),
            generator=generator,
        )
        anchor_loss = torch.zeros((), dtype=torch.float32, device=target_device)
        for param, anchor in zip(params, anchors):
            anchor_loss = anchor_loss + (param.float() - anchor.float()).square().mean()
        loss = 0.2 * source_loss + 0.05 * anchor_loss
        loss.backward()
        optimizer.step()
    if str(target_device).startswith("cuda"):
        torch.cuda.synchronize(target_device)
    seconds = time.perf_counter() - start_time
    final_render = evaluate_render_cache_distortion(
        projected_model,
        cloud=cloud,
        cameras=cameras,
        views=views,
        config=render_cfg,
        max_views=min(len(views), max(1, int(view_batch))),
    )
    return {
        "initial_render_distortion": float(initial_render),
        "final_render_distortion": float(final_render),
        "render_calibration_seconds": float(seconds),
        "render_calibration_iters": int(iterations),
        "render_calibration_gaussian_batch_size": int(gaussian_batch_size),
    }


def evaluate_render_cache_distortion(
    projected_model: ProjectedSemanticModel,
    *,
    cloud: GaussianCloud,
    cameras,
    views,
    config: SemanticRenderConfig,
    max_views: int,
) -> float:
    total = 0.0
    count = 0
    with torch.no_grad():
        for view_id in range(min(len(views), int(max_views))):
            rendered = render_semantic_features_rasterizer_differentiable(
                cloud,
                cameras[view_id],
                projected_model,
                config=config,
            )
            loss = render_feature_map_loss(
                rendered["feature"],
                views[view_id]["target_feature"],
                views[view_id]["target_alpha"],
            )
            total += float(loss.detach().cpu())
            count += 1
    return total / float(max(1, count))


def sampled_source_cosine_loss(
    model: ObjectSemanticAtlasModel,
    source_features: torch.Tensor,
    *,
    device: torch.device,
    chunk_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    count = int(source_features.shape[0])
    sample = min(max(1, int(chunk_size)), count)
    ids = torch.randperm(count, generator=generator)[:sample].to(device)
    target = source_features[ids.detach().cpu()].to(device)
    pred = model.semantic_for(ids)
    if bool(getattr(model, "normalize_outputs", True)):
        return (1.0 - F.cosine_similarity(pred.float(), target.float(), dim=1).clamp(-1.0, 1.0)).mean()
    return (pred.float() - target.float()).square().mean()


def fit_residual_layer(
    residual: torch.Tensor,
    source_to_object: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_objects: int,
    max_tokens_per_object: int,
    rd_lambda: float,
    object_min_units: int,
    kmeans_iters: int,
) -> tuple[dict[str, torch.Tensor], dict[str, float | int]]:
    assignments = torch.full((source_to_object.numel(),), fill_value=-1, dtype=torch.long)
    offsets = torch.zeros((num_objects + 1,), dtype=torch.long)
    token_blocks = []
    token_counts = []
    energy_values = []
    active_blocks = 0
    zero_residual_blocks = 0
    max_tokens_per_object = max(1, int(max_tokens_per_object))
    fit_device = residual.device
    for object_id in range(num_objects):
        ids = torch.nonzero(source_to_object == int(object_id), as_tuple=False).flatten()
        ids_cpu = ids.detach().cpu().long()
        offsets[object_id] = sum(token_counts)
        if ids.numel() == 0:
            token_counts.append(0)
            energy_values.append(0.0)
            zero_residual_blocks += 1
            continue
        ids_device = ids.to(fit_device)
        local_residual = residual[ids_device].float()
        local_weights = weights[ids].to(fit_device).float().clamp_min(1e-8)
        energy = float((local_residual.square().sum(dim=1) * local_weights).sum() / local_weights.sum())
        token_count = choose_token_count(
            source_count=int(ids.numel()),
            energy=energy,
            weight_mass=float(local_weights.sum()),
            max_tokens=max_tokens_per_object,
            rd_lambda=rd_lambda,
            object_min_units=object_min_units,
        )
        local_assignment, tokens = weighted_kmeans(local_residual, local_weights, k=token_count, iters=kmeans_iters)
        before_sse = float((local_residual.square().sum(dim=1) * local_weights).sum())
        after = local_residual - tokens[local_assignment]
        after_sse = float((after.square().sum(dim=1) * local_weights).sum())
        drop = max(0.0, before_sse - after_sse)
        token_rate = residual_token_rate_proxy(
            source_count=int(ids.numel()),
            token_count=int(tokens.shape[0]),
            latent_dim=int(residual.shape[1]),
        )
        if drop > float(rd_lambda) * token_rate:
            assignments[ids_cpu] = local_assignment.detach().cpu().long()
            token_blocks.append(tokens.detach().cpu().float())
            token_counts.append(int(tokens.shape[0]))
            active_blocks += 1
        else:
            token_counts.append(0)
            zero_residual_blocks += 1
        energy_values.append(energy)
    offsets[num_objects] = sum(token_counts)
    if token_blocks:
        tokens = torch.cat(token_blocks, dim=0).contiguous()
    else:
        tokens = torch.empty((0, residual.shape[1]), dtype=torch.float32)
    return (
        {
            "assignment": assignments.long(),
            "object_offsets": offsets.long(),
            "tokens": tokens.float(),
            "latent_dim": int(residual.shape[1]),
        },
        {
            "total_tokens": int(tokens.shape[0]),
            "mean_tokens_per_object": float(sum(token_counts) / max(1, num_objects)),
            "max_tokens_per_object": int(max(token_counts) if token_counts else 0),
            "active_blocks": int(active_blocks),
            "zero_residual_blocks": int(zero_residual_blocks),
            "mean_object_residual_energy": float(sum(energy_values) / max(1, len(energy_values))),
        },
    )


def residual_token_rate_proxy(*, source_count: int, token_count: int, latent_dim: int) -> float:
    if token_count <= 0:
        return 0.0
    assignment_rate = 0.0 if token_count <= 1 else float(source_count) * float(torch.log2(torch.tensor(float(token_count))).item()) / 64.0
    token_rate = float(token_count) * float(latent_dim)
    return token_rate + assignment_rate


def residual_values_from_layer(layer: dict[str, torch.Tensor], source_to_object: torch.Tensor) -> torch.Tensor:
    assignment = layer["assignment"].detach().cpu().long()
    offsets = layer["object_offsets"].detach().cpu().long()
    tokens = layer["tokens"].detach().cpu().float()
    latent_dim = int(layer.get("latent_dim", tokens.shape[1] if tokens.ndim == 2 else 0))
    residual = torch.zeros((assignment.numel(), latent_dim), dtype=torch.float32)
    active = assignment >= 0
    if active.any():
        rows = offsets[source_to_object[active].long()] + assignment[active]
        residual[active] = tokens[rows]
    return residual


def choose_token_count(
    *,
    source_count: int,
    energy: float,
    weight_mass: float,
    max_tokens: int,
    rd_lambda: float,
    object_min_units: int,
) -> int:
    if source_count <= 1:
        return 1
    if source_count < max(1, int(object_min_units)):
        return 1
    pressure = max(0.0, float(energy) * max(float(weight_mass), 1.0) / max(float(rd_lambda), 1e-8))
    return min(max(1, int(round(1.0 + torch.log2(torch.tensor(1.0 + pressure)).item()))), int(max_tokens), source_count)


def weighted_kmeans(values: torch.Tensor, weights: torch.Tensor, *, k: int, iters: int) -> tuple[torch.Tensor, torch.Tensor]:
    values = values.detach().float()
    weights = weights.detach().float().clamp_min(1e-8)
    rows = int(values.shape[0])
    k = min(max(1, int(k)), rows)
    if rows == 1 or k == 1:
        centroid = (values * weights[:, None]).sum(dim=0, keepdim=True) / weights.sum().clamp_min(1e-8)
        return torch.zeros((rows,), dtype=torch.long, device=values.device), centroid.contiguous()
    norms = values.square().sum(dim=1)
    order = torch.argsort(norms)
    init_rows = torch.linspace(0, rows - 1, steps=k, device=values.device).round().long()
    centroids = values[order[init_rows]].clone()
    assignment = torch.zeros((rows,), dtype=torch.long, device=values.device)
    for _ in range(max(1, int(iters))):
        distances = torch.cdist(values, centroids).square()
        assignment = distances.argmin(dim=1)
        new_centroids = centroids.clone()
        for cluster_id in range(k):
            mask = assignment == cluster_id
            if mask.any():
                w = weights[mask]
                new_centroids[cluster_id] = (values[mask] * w[:, None]).sum(dim=0) / w.sum().clamp_min(1e-8)
        if torch.allclose(new_centroids, centroids, atol=1e-6, rtol=1e-5):
            centroids = new_centroids
            break
        centroids = new_centroids
    return assignment.long(), centroids.contiguous()


def weighted_latent_mse(target: torch.Tensor, pred: torch.Tensor, weights: torch.Tensor) -> float:
    err = (target.float() - pred.float()).square().sum(dim=1)
    w = weights.float().clamp_min(1e-8)
    return float((err * w).sum() / w.sum().clamp_min(1e-8))


if __name__ == "__main__":
    main()

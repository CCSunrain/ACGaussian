#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.association.rasterizer_alpha import (
    RasterizerAlphaConfig,
    RasterizerAlphaUnavailable,
    _cloud_tensors,
    _import_rasterizer,
    _render_mask_contribution,
)
from src.compression.render_rd import (
    RENDER_RD_FORMAT,
    camera_to_payload,
    make_random_projection,
    project_features,
)
from src.geometry.projection import project_points
from src.io.cameras import load_scene_cameras
from src.io.gaussian import GaussianCloud
from src.io.source_features import load_source_feature_payload
from src.models.source_feature_field import SourceFeatureModel
from src.rendering.semantic_renderer import SemanticRenderConfig, render_semantic_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build label-free render-space RD supervision from a source-bound feature field.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gaussians", required=True)
    parser.add_argument("--source-features", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--fcgs-root", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--render-backend", choices=["rasterizer", "cpu"], default="rasterizer")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--projection-seed", type=int, default=17)
    parser.add_argument("--max-views", type=int, default=32)
    parser.add_argument("--target-stride", type=int, default=4)
    parser.add_argument("--no-normalize-source-features", action="store_true")
    parser.add_argument("--rasterizer-chunk-size", type=int, default=256)
    parser.add_argument("--rasterizer-gaussian-batch-size", type=int, default=8192)
    parser.add_argument("--rasterizer-scale-modifier", type=float, default=1.0)
    parser.add_argument("--rasterizer-znear", type=float, default=0.01)
    parser.add_argument("--rasterizer-zfar", type=float, default=100.0)
    args = parser.parse_args()

    scene = Path(args.scene).expanduser().resolve()
    gaussians = Path(args.gaussians).expanduser().resolve()
    source_features_path = Path(args.source_features).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    cloud = GaussianCloud.load_ply(gaussians)
    payload = load_source_feature_payload(
        source_features_path,
        expected=int(cloud.num_points),
        normalize=not bool(args.no_normalize_source_features),
    )
    source_features = payload["features"].detach().cpu().float()
    projection = make_random_projection(
        int(source_features.shape[1]),
        int(args.projection_dim),
        seed=int(args.projection_seed),
    )
    projected = project_features(source_features, projection, normalize=True)
    cameras = load_scene_cameras(scene, images=args.images, fcgs_root=args.fcgs_root)
    if int(args.max_views) > 0:
        cameras = cameras[: int(args.max_views)]
    if not cameras:
        raise RuntimeError(f"No cameras found in {scene}.")

    model = SourceFeatureModel(projected.half(), device=args.device).eval()
    render_cfg = SemanticRenderConfig(
        backend=args.render_backend,
        fcgs_root=args.fcgs_root,
        rasterizer_device=args.device,
        rasterizer_chunk_size=args.rasterizer_chunk_size,
        rasterizer_gaussian_batch_size=args.rasterizer_gaussian_batch_size,
        rasterizer_scale_modifier=args.rasterizer_scale_modifier,
        rasterizer_znear=args.rasterizer_znear,
        rasterizer_zfar=args.rasterizer_zfar,
        rasterizer_return_cpu=True,
        rasterizer_cache_tensors=True,
        normalize_features=not bool(args.no_normalize_source_features),
    )

    views: list[dict[str, Any]] = []
    render_importance = torch.zeros((cloud.num_points,), dtype=torch.float32)
    for camera in tqdm(cameras, desc="Building render RD cache"):
        rendered = render_semantic_features(cloud, camera, model, config=render_cfg)
        feature = rendered["feature"].detach().cpu().float()
        alpha = rendered["alpha"].detach().cpu().float().clamp(0.0, 1.0)
        feature, alpha = downsample_target(feature, alpha, stride=int(args.target_stride))
        views.append(
            {
                "camera": camera_to_payload(camera),
                "target_feature": feature.half(),
                "target_alpha": alpha.half(),
            }
        )
        render_importance += view_render_importance(
            cloud,
            camera,
            device=args.device,
            fcgs_root=args.fcgs_root,
            backend=args.render_backend,
            scale_modifier=float(args.rasterizer_scale_modifier),
            znear=float(args.rasterizer_znear),
            zfar=float(args.rasterizer_zfar),
        )

    result = {
        "format": RENDER_RD_FORMAT,
        "scene": str(scene),
        "images": str(args.images),
        "gaussians": str(gaussians),
        "source_features": str(source_features_path),
        "num_gaussians": int(cloud.num_points),
        "source_feature_dim": int(source_features.shape[1]),
        "projection_dim": int(projection.shape[0]),
        "projection_seed": int(args.projection_seed),
        "projection": projection.float(),
        "source_projected_features": projected.half(),
        "render_importance": render_importance.float(),
        "target_stride": int(args.target_stride),
        "render_backend": str(args.render_backend),
        "views": views,
    }
    torch.save(result, output)
    summary = {
        "format": RENDER_RD_FORMAT,
        "output": str(output),
        "num_gaussians": int(cloud.num_points),
        "source_feature_dim": int(source_features.shape[1]),
        "projection_dim": int(projection.shape[0]),
        "views": int(len(views)),
        "target_stride": int(args.target_stride),
        "render_importance_mean": float(render_importance.mean()),
        "render_importance_max": float(render_importance.max()),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def downsample_target(feature: torch.Tensor, alpha: torch.Tensor, *, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    stride = max(1, int(stride))
    if stride <= 1:
        return F.normalize(feature.float(), dim=0, eps=1e-6), alpha.float()
    height = max(1, int(feature.shape[-2]) // stride)
    width = max(1, int(feature.shape[-1]) // stride)
    feature = F.interpolate(feature[None].float(), size=(height, width), mode="bilinear", align_corners=False)[0]
    alpha = F.interpolate(alpha[None, None].float(), size=(height, width), mode="area")[0, 0]
    return F.normalize(feature, dim=0, eps=1e-6), alpha.clamp(0.0, 1.0)


def view_render_importance(
    cloud: GaussianCloud,
    camera,
    *,
    device: str,
    fcgs_root: str | Path | None,
    backend: str,
    scale_modifier: float,
    znear: float,
    zfar: float,
) -> torch.Tensor:
    if backend == "rasterizer" and torch.cuda.is_available() and str(device).startswith("cuda"):
        try:
            raster_module = _import_rasterizer(fcgs_root)
            tensors = _cloud_tensors(cloud, device)
            config = RasterizerAlphaConfig(
                chunk_size=256,
                mask_chunk_size=1,
                device=device,
                scale_modifier=float(scale_modifier),
                znear=float(znear),
                zfar=float(zfar),
            )
            mask = torch.ones((1, int(camera.height), int(camera.width)), dtype=torch.float32, device=device)
            boundary = torch.zeros_like(mask)
            _, visibility_mass, _ = _render_mask_contribution(raster_module, camera, tensors, mask, boundary, config)
            return visibility_mass.detach().cpu().float().clamp_min(0.0)
        except Exception:
            pass
    return projected_visibility_importance(cloud, camera)


def projected_visibility_importance(cloud: GaussianCloud, camera) -> torch.Tensor:
    weights = torch.zeros((cloud.num_points,), dtype=torch.float32)
    _, _, _, valid = project_points(camera, cloud.xyz)
    ids = torch.from_numpy(valid.nonzero()[0]).long()
    if ids.numel() > 0:
        weights[ids] = cloud.point_weights().detach().cpu().float()[ids].clamp_min(0.0)
    return weights


if __name__ == "__main__":
    main()

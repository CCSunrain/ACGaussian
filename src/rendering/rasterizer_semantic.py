from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from src.association.rasterizer_alpha import (
    CUDA_SEMANTIC_CHANNELS,
    RasterizerAlphaConfig,
    RasterizerAlphaUnavailable,
    _camera_settings,
    _cloud_tensors,
    _import_rasterizer,
)
from src.io.cameras import Camera
from src.io.gaussian import GaussianCloud


def render_semantic_features_rasterizer(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    *,
    config,
) -> Dict[str, torch.Tensor]:
    raster_module, raster_config = _prepare_rasterizer(config)
    tensors = _render_cloud_tensors(cloud, raster_config.device, cache=bool(getattr(config, "rasterizer_cache_tensors", True)))
    device = tensors["means3D"].device
    model = model.to(device).eval()

    if hasattr(model, "latent_for") and hasattr(model, "decode_feature_map"):
        if int(model.latent_dim) <= 3 and bool(getattr(config, "rasterizer_latent_color", True)):
            return _render_latent_color_semantic_features_rasterizer(
                raster_module,
                raster_config,
                tensors,
                cloud,
                camera,
                model,
                config,
            )
        return _render_latent_semantic_features_rasterizer(
            raster_module,
            raster_config,
            tensors,
            cloud,
            camera,
            model,
            config,
        )

    height, width = int(camera.height), int(camera.width)
    return_cpu = bool(getattr(config, "rasterizer_return_cpu", True))
    alpha = _maybe_return(_render_alpha_map(raster_module, camera, tensors, raster_config), return_cpu=return_cpu)
    transmittance = (1.0 - alpha).clamp(0.0, 1.0)
    dominant_unit = torch.full(
        (height, width),
        fill_value=-1,
        dtype=torch.long,
        device=alpha.device,
    )

    feature_dim = model.feature_dim
    feature = torch.empty((feature_dim, height, width), dtype=torch.float32, device=alpha.device)
    batch_size = max(1, int(getattr(config, "rasterizer_gaussian_batch_size", 65536)))
    gaussian_ids = torch.arange(cloud.num_points, dtype=torch.long, device=device)

    with torch.no_grad():
        for start_dim in range(0, feature_dim, CUDA_SEMANTIC_CHANNELS):
            end_dim = min(feature_dim, start_dim + CUDA_SEMANTIC_CHANNELS)
            channels = end_dim - start_dim
            semantic = torch.zeros(
                (cloud.num_points, CUDA_SEMANTIC_CHANNELS),
                dtype=torch.float32,
                device=device,
            )
            for start_id in range(0, cloud.num_points, batch_size):
                ids = gaussian_ids[start_id : start_id + batch_size]
                semantic_values = model.semantic_for(ids)[:, start_dim:end_dim].float()
                semantic[ids, :channels] = semantic_values
            feature_chunk = _render_semantic_chunk(raster_module, camera, tensors, semantic, raster_config)
            feature[start_dim:end_dim] = _maybe_return(feature_chunk[:channels], return_cpu=return_cpu)

    feature = feature / alpha.clamp_min(1e-6)[None, :, :]
    if bool(getattr(config, "normalize_features", True)):
        feature = F.normalize(feature, dim=0, eps=1e-6)
    return {
        "feature": feature.detach().float(),
        "alpha": alpha.clamp(0.0, 1.0).float(),
        "transmittance": transmittance.float(),
        "dominant_unit": dominant_unit,
        "backend": "rasterizer",
    }


def render_langsplat_relevancy_rasterizer(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    positive_features: torch.Tensor,
    negative_features: torch.Tensor,
    *,
    config,
    temperature: float,
) -> Dict[str, torch.Tensor]:
    """Render LangSplat-style relevancy without materializing a full CxHxW feature map."""

    if hasattr(model, "latent_for") and hasattr(model, "decode_feature_map"):
        raise ValueError("Direct relevancy rendering is only valid for explicit source feature models.")

    raster_module, raster_config = _prepare_rasterizer(config)
    tensors = _render_cloud_tensors(cloud, raster_config.device, cache=bool(getattr(config, "rasterizer_cache_tensors", True)))
    device = tensors["means3D"].device
    model = model.to(device).eval()

    height, width = int(camera.height), int(camera.width)
    return_cpu = bool(getattr(config, "rasterizer_return_cpu", True))
    feature_dim = int(model.feature_dim)
    batch_size = max(1, int(getattr(config, "rasterizer_gaussian_batch_size", 65536)))
    # The semantic rasterizer kernel is compiled for the fixed semantic channel
    # width.  Direct relevancy can stream feature dimensions and text queries,
    # but each rasterizer call must still provide the full channel table.
    channel_chunk = CUDA_SEMANTIC_CHANNELS
    gaussian_ids = torch.arange(cloud.num_points, dtype=torch.long, device=device)

    pos = F.normalize(positive_features.float(), dim=1, eps=1e-6).to(device)
    neg = F.normalize(negative_features.float(), dim=1, eps=1e-6).to(device)
    if pos.shape[1] != feature_dim or neg.shape[1] != feature_dim:
        raise ValueError(f"Text dim {pos.shape[1]}/{neg.shape[1]} does not match feature dim {feature_dim}.")

    with torch.no_grad():
        alpha = None
        norm_sq = torch.zeros((height, width), dtype=torch.float32, device=device)
        start_dim = 0
        while start_dim < feature_dim:
            include_alpha = alpha is None
            feature_capacity = channel_chunk - 1 if include_alpha else channel_chunk
            end_dim = min(feature_dim, start_dim + feature_capacity)
            channels = end_dim - start_dim
            semantic = torch.zeros(
                (cloud.num_points, channel_chunk),
                dtype=torch.float32,
                device=device,
            )
            offset = 1 if include_alpha else 0
            if include_alpha:
                semantic[:, 0] = 1.0
            for start_id in range(0, cloud.num_points, batch_size):
                ids = gaussian_ids[start_id : start_id + batch_size]
                semantic_values = model.semantic_for(ids)[:, start_dim:end_dim].float()
                semantic[ids, offset : offset + channels] = semantic_values
            rendered = _render_semantic_chunk(raster_module, camera, tensors, semantic, raster_config)
            if include_alpha:
                alpha = rendered[0].clone().clamp(0.0, 1.0)
            feature_chunk = rendered[offset : offset + channels]
            feature_chunk.square_()
            norm_sq.add_(feature_chunk.sum(dim=0))
            del rendered, semantic, feature_chunk
            start_dim = end_dim
        if alpha is None:
            alpha = torch.zeros((height, width), dtype=torch.float32, device=device)
        feature_norm = norm_sq.sqrt().clamp_min(1e-6)

        queries = torch.cat((pos, neg), dim=0)
        logits = torch.empty((queries.shape[0], height, width), dtype=torch.float32, device=device)
        for start_query in range(0, queries.shape[0], channel_chunk):
            end_query = min(queries.shape[0], start_query + channel_chunk)
            channels = end_query - start_query
            query_chunk = queries[start_query:end_query].T.contiguous()
            semantic = torch.zeros(
                (cloud.num_points, channel_chunk),
                dtype=torch.float32,
                device=device,
            )
            for start_id in range(0, cloud.num_points, batch_size):
                ids = gaussian_ids[start_id : start_id + batch_size]
                semantic_values = model.semantic_for(ids).float() @ query_chunk
                semantic[ids, :channels] = semantic_values
            rendered_logits = _render_semantic_chunk(raster_module, camera, tensors, semantic, raster_config)[:channels]
            rendered_logits.div_(feature_norm[None, :, :])
            logits[start_query:end_query] = rendered_logits

        pos_logits = logits[: pos.shape[0]]
        neg_logits = logits[pos.shape[0] :]
        relevancy = torch.sigmoid(float(temperature) * (pos_logits[:, None] - neg_logits[None])).min(dim=1).values

    return {
        "relevancy": _maybe_return(relevancy[None].contiguous(), return_cpu=return_cpu).float(),
        "alpha": _maybe_return(alpha, return_cpu=return_cpu).float(),
        "backend": "rasterizer-direct-relevancy",
    }


def _render_latent_color_semantic_features_rasterizer(
    raster_module,
    raster_config: RasterizerAlphaConfig,
    tensors: Dict[str, torch.Tensor],
    cloud: GaussianCloud,
    camera: Camera,
    model,
    config,
) -> Dict[str, torch.Tensor]:
    latent_dim = int(model.latent_dim)
    if latent_dim > 3:
        raise ValueError(f"RGB latent renderer supports latent_dim <= 3, got {latent_dim}.")

    height, width = int(camera.height), int(camera.width)
    device = tensors["means3D"].device
    return_cpu = bool(getattr(config, "rasterizer_return_cpu", True))
    batch_size = max(1, int(getattr(config, "rasterizer_gaussian_batch_size", 65536)))

    with torch.no_grad():
        colors = _render_latent_color_table(
            model,
            cloud,
            device=device,
            latent_dim=latent_dim,
            batch_size=batch_size,
            cache=bool(getattr(config, "rasterizer_cache_source_latents", True)),
        )
        latent_color, alpha_feature = _render_color_with_alpha_chunk(
            raster_module,
            camera,
            tensors,
            colors,
            raster_config,
        )
        alpha = alpha_feature.clamp(0.0, 1.0)
        latent_map = latent_color[:latent_dim] / alpha.clamp_min(1e-6)[None, :, :]
        feature = model.decode_feature_map(
            latent_map,
            normalize=bool(getattr(config, "normalize_features", True)),
        )
    return {
        "feature": _maybe_return(feature, return_cpu=return_cpu).float(),
        "latent": _maybe_return(latent_map, return_cpu=return_cpu).float(),
        "alpha": _maybe_return(alpha, return_cpu=return_cpu).float(),
        "transmittance": _maybe_return((1.0 - alpha).clamp(0.0, 1.0), return_cpu=return_cpu).float(),
        "dominant_unit": torch.full(
            (height, width),
            fill_value=-1,
            dtype=torch.long,
            device=torch.device("cpu") if return_cpu else device,
        ),
        "backend": "rasterizer_latent_color",
    }


def _render_latent_semantic_features_rasterizer(
    raster_module,
    raster_config: RasterizerAlphaConfig,
    tensors: Dict[str, torch.Tensor],
    cloud: GaussianCloud,
    camera: Camera,
    model,
    config,
) -> Dict[str, torch.Tensor]:
    latent_dim = int(model.latent_dim)
    if latent_dim + 1 > CUDA_SEMANTIC_CHANNELS:
        raise ValueError(f"Latent renderer supports latent_dim <= {CUDA_SEMANTIC_CHANNELS - 1}, got {latent_dim}.")

    height, width = int(camera.height), int(camera.width)
    return_cpu = bool(getattr(config, "rasterizer_return_cpu", True))
    batch_size = max(1, int(getattr(config, "rasterizer_gaussian_batch_size", 65536)))
    with torch.no_grad():
        semantic = _render_latent_semantic_table(
            model,
            cloud,
            device=tensors["means3D"].device,
            latent_dim=latent_dim,
            batch_size=batch_size,
            cache=bool(getattr(config, "rasterizer_cache_source_latents", True)),
        )
        packed = _render_semantic_chunk(raster_module, camera, tensors, semantic, raster_config)
        alpha = packed[0].clamp(0.0, 1.0)
        latent_map = packed[1 : latent_dim + 1] / alpha.clamp_min(1e-6)[None, :, :]
        feature = model.decode_feature_map(
            latent_map,
            normalize=bool(getattr(config, "normalize_features", True)),
        )
    return {
        "feature": _maybe_return(feature, return_cpu=return_cpu).float(),
        "latent": _maybe_return(latent_map, return_cpu=return_cpu).float(),
        "alpha": _maybe_return(alpha, return_cpu=return_cpu).float(),
        "transmittance": _maybe_return((1.0 - alpha).clamp(0.0, 1.0), return_cpu=return_cpu).float(),
        "dominant_unit": torch.full(
            (height, width),
            fill_value=-1,
            dtype=torch.long,
            device=torch.device("cpu") if return_cpu else tensors["means3D"].device,
        ),
        "backend": "rasterizer_latent",
    }


def render_semantic_features_rasterizer_differentiable(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    *,
    config,
) -> Dict[str, torch.Tensor]:
    raster_module, raster_config = _prepare_rasterizer(config)
    tensors = _render_cloud_tensors(cloud, raster_config.device, cache=bool(getattr(config, "rasterizer_cache_tensors", True)))
    device = tensors["means3D"].device
    model = model.to(device)

    if hasattr(model, "latent_for") and hasattr(model, "decode_feature_map"):
        return _render_latent_semantic_features_rasterizer_differentiable(
            raster_module,
            raster_config,
            tensors,
            cloud,
            camera,
            model,
            config,
        )

    with torch.no_grad():
        alpha = _render_alpha_map(raster_module, camera, tensors, raster_config)
    feature_dim = model.feature_dim
    gaussian_ids = torch.arange(cloud.num_points, dtype=torch.long, device=device)
    batch_size = max(1, int(getattr(config, "rasterizer_gaussian_batch_size", 65536)))
    chunks = []
    for start_dim in range(0, feature_dim, CUDA_SEMANTIC_CHANNELS):
        end_dim = min(feature_dim, start_dim + CUDA_SEMANTIC_CHANNELS)
        channels = end_dim - start_dim
        semantic = torch.zeros(
            (cloud.num_points, channels),
            dtype=torch.float32,
            device=device,
        )
        for start_id in range(0, cloud.num_points, batch_size):
            ids = gaussian_ids[start_id : start_id + batch_size]
            semantic_values = model.semantic_for(ids)[:, start_dim:end_dim].float()
            semantic[ids] = semantic_values
        if channels < CUDA_SEMANTIC_CHANNELS:
            semantic = F.pad(semantic, (0, CUDA_SEMANTIC_CHANNELS - channels))
        feature_chunk = _render_semantic_chunk(
            raster_module,
            camera,
            tensors,
            semantic[:, None, :].contiguous(),
            raster_config,
            enable_grad=True,
        )
        chunks.append(feature_chunk[:channels])
    feature = torch.cat(chunks, dim=0) / alpha.clamp_min(1e-6)[None, :, :]
    if bool(getattr(config, "normalize_features", True)):
        feature = F.normalize(feature, dim=0, eps=1e-6)
    return {
        "feature": feature,
        "alpha": alpha.clamp(0.0, 1.0),
        "transmittance": (1.0 - alpha).clamp(0.0, 1.0),
        "backend": "rasterizer",
    }


def _render_latent_semantic_features_rasterizer_differentiable(
    raster_module,
    raster_config: RasterizerAlphaConfig,
    tensors: Dict[str, torch.Tensor],
    cloud: GaussianCloud,
    camera: Camera,
    model,
    config,
) -> Dict[str, torch.Tensor]:
    latent_dim = int(model.latent_dim)
    if latent_dim + 1 > CUDA_SEMANTIC_CHANNELS:
        raise ValueError(f"Latent renderer supports latent_dim <= {CUDA_SEMANTIC_CHANNELS - 1}, got {latent_dim}.")
    gaussian_ids = torch.arange(cloud.num_points, dtype=torch.long, device=tensors["means3D"].device)
    batch_size = max(1, int(getattr(config, "rasterizer_gaussian_batch_size", 65536)))
    semantic = torch.zeros(
        (cloud.num_points, CUDA_SEMANTIC_CHANNELS),
        dtype=torch.float32,
        device=tensors["means3D"].device,
    )
    semantic[:, 0] = 1.0
    for start_id in range(0, cloud.num_points, batch_size):
        ids = gaussian_ids[start_id : start_id + batch_size]
        semantic[ids, 1 : latent_dim + 1] = model.latent_for(ids)
    packed = _render_semantic_chunk(
        raster_module,
        camera,
        tensors,
        semantic[:, None, :].contiguous(),
        raster_config,
        enable_grad=True,
    )
    alpha = packed[0].clamp(0.0, 1.0).detach()
    latent_map = packed[1 : latent_dim + 1] / alpha.clamp_min(1e-6)[None, :, :]
    feature = model.decode_feature_map(
        latent_map,
        normalize=bool(getattr(config, "normalize_features", True)),
    )
    return {
        "feature": feature,
        "latent": latent_map,
        "alpha": alpha,
        "transmittance": (1.0 - alpha).clamp(0.0, 1.0),
        "backend": "rasterizer_latent",
    }


def render_object_masks_rasterizer(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    *,
    unit_ids: Optional[torch.Tensor] = None,
    config,
) -> Dict[str, torch.Tensor]:
    raster_module, raster_config = _prepare_rasterizer(config)
    tensors = _render_cloud_tensors(cloud, raster_config.device, cache=bool(getattr(config, "rasterizer_cache_tensors", True)))
    device = tensors["means3D"].device
    model = model.to(device).eval()

    hard_assignment = model.hard_assignment().detach().long()
    if unit_ids is None:
        unit_ids = torch.unique(hard_assignment.detach().cpu())
    unit_ids_cpu = unit_ids.detach().long().cpu()
    height, width = int(camera.height), int(camera.width)
    masks = torch.zeros((unit_ids_cpu.numel(), height, width), dtype=torch.float32)
    if unit_ids_cpu.numel() == 0:
        return {
            "unit_ids": unit_ids_cpu,
            "masks": masks,
            "alpha": torch.zeros((height, width), dtype=torch.float32),
            "backend": "rasterizer",
        }

    use_soft = bool(getattr(config, "rasterizer_soft_assignment", True)) and model.has_soft_assignment
    chunk_size = int(raster_config.chunk_size)

    with torch.no_grad():
        for start in range(0, unit_ids_cpu.numel(), chunk_size):
            chunk_units = unit_ids_cpu[start : start + chunk_size].to(device)
            semantic = torch.zeros(
                (cloud.num_points, CUDA_SEMANTIC_CHANNELS),
                dtype=torch.float32,
                device=device,
            )
            if use_soft:
                _fill_soft_assignment_channels(semantic, model, chunk_units)
            else:
                _fill_hard_assignment_channels(semantic, hard_assignment.to(device), chunk_units)
            feature_map = _render_semantic_chunk(raster_module, camera, tensors, semantic, raster_config)
            masks[start : start + chunk_units.numel()] = feature_map[: chunk_units.numel()].detach().cpu()

    alpha = _render_alpha_map(raster_module, camera, tensors, raster_config).detach().cpu()
    return {
        "unit_ids": unit_ids_cpu,
        "masks": masks.clamp(0.0, 1.0),
        "alpha": alpha.clamp(0.0, 1.0).float(),
        "backend": "rasterizer",
    }


def render_object_masks_rasterizer_differentiable(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    *,
    unit_ids: torch.Tensor,
    config,
) -> Dict[str, torch.Tensor]:
    if not model.has_soft_assignment:
        raise ValueError("Differentiable object-mask rendering requires soft assignment candidates.")
    raster_module, raster_config = _prepare_rasterizer(config)
    tensors = _render_cloud_tensors(cloud, raster_config.device, cache=bool(getattr(config, "rasterizer_cache_tensors", True)))
    device = tensors["means3D"].device
    model = model.to(device)
    unit_ids = unit_ids.detach().long().cpu()
    if unit_ids.numel() == 0:
        height, width = int(camera.height), int(camera.width)
        return {
            "unit_ids": unit_ids,
            "masks": tensors["means3D"].new_zeros((0, height, width)),
            "alpha": tensors["means3D"].new_zeros((height, width)),
            "backend": "rasterizer",
        }
    chunk_size = int(raster_config.chunk_size)
    masks = []
    for start in range(0, unit_ids.numel(), chunk_size):
        chunk_units = unit_ids[start : start + chunk_size].to(device)
        semantic = _soft_assignment_channel_matrix(model, chunk_units)
        channels = int(chunk_units.numel())
        if channels < CUDA_SEMANTIC_CHANNELS:
            semantic = F.pad(semantic, (0, CUDA_SEMANTIC_CHANNELS - channels))
        feature_map = _render_semantic_chunk(
            raster_module,
            camera,
            tensors,
            semantic[:, None, :].contiguous(),
            raster_config,
            enable_grad=True,
        )
        masks.append(feature_map[:channels])
    with torch.no_grad():
        alpha = _render_alpha_map(raster_module, camera, tensors, raster_config)
    return {
        "unit_ids": unit_ids,
        "masks": torch.cat(masks, dim=0).clamp(0.0, 1.0),
        "alpha": alpha.clamp(0.0, 1.0),
        "backend": "rasterizer",
    }


def _prepare_rasterizer(config):
    requested_device = str(getattr(config, "rasterizer_device", "cuda"))
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RasterizerAlphaUnavailable("CUDA semantic renderer requested, but torch.cuda.is_available() is false.")
    if requested_device.startswith("cuda"):
        device = torch.device(requested_device)
        if device.index is not None:
            torch.cuda.set_device(device)
    raster_module = _import_rasterizer(getattr(config, "fcgs_root", None))
    chunk_size = max(1, min(int(getattr(config, "rasterizer_chunk_size", CUDA_SEMANTIC_CHANNELS)), CUDA_SEMANTIC_CHANNELS))
    raster_config = RasterizerAlphaConfig(
        chunk_size=chunk_size,
        device=requested_device,
        scale_modifier=float(getattr(config, "rasterizer_scale_modifier", 1.0)),
        znear=float(getattr(config, "rasterizer_znear", 0.01)),
        zfar=float(getattr(config, "rasterizer_zfar", 100.0)),
        debug=bool(getattr(config, "rasterizer_debug", False)),
    )
    return raster_module, raster_config


def _render_cloud_tensors(cloud: GaussianCloud, device: str, *, cache: bool) -> Dict[str, torch.Tensor]:
    if not cache:
        return _cloud_tensors(cloud, device)
    key = str(torch.device(device if str(device).startswith("cuda") else "cpu"))
    cached = getattr(cloud, "_acgaussian_rasterizer_tensor_cache", None)
    if not isinstance(cached, dict):
        cached = {}
        setattr(cloud, "_acgaussian_rasterizer_tensor_cache", cached)
    tensors = cached.get(key)
    if tensors is None or int(tensors["means3D"].shape[0]) != int(cloud.num_points):
        tensors = _cloud_tensors(cloud, device)
        cached[key] = tensors
    return tensors


def _render_latent_semantic_table(
    model,
    cloud: GaussianCloud,
    *,
    device: torch.device,
    latent_dim: int,
    batch_size: int,
    cache: bool,
) -> torch.Tensor:
    def build() -> torch.Tensor:
        semantic = torch.zeros(
            (cloud.num_points, CUDA_SEMANTIC_CHANNELS),
            dtype=torch.float32,
            device=device,
        )
        semantic[:, 0] = 1.0
        _fill_source_latents(model, semantic[:, 1 : latent_dim + 1], cloud.num_points, device=device, batch_size=batch_size)
        return semantic

    return _cached_render_table(
        model,
        key=f"semantic:{str(device)}:{CUDA_SEMANTIC_CHANNELS}",
        expected_shape=(int(cloud.num_points), int(CUDA_SEMANTIC_CHANNELS)),
        latent_dim=latent_dim,
        cache=cache,
        build=build,
    )


def _render_latent_color_table(
    model,
    cloud: GaussianCloud,
    *,
    device: torch.device,
    latent_dim: int,
    batch_size: int,
    cache: bool,
) -> torch.Tensor:
    def build() -> torch.Tensor:
        colors = torch.zeros((cloud.num_points, 3), dtype=torch.float32, device=device)
        _fill_source_latents(model, colors[:, :latent_dim], cloud.num_points, device=device, batch_size=batch_size)
        return colors

    return _cached_render_table(
        model,
        key=f"color:{str(device)}:3",
        expected_shape=(int(cloud.num_points), 3),
        latent_dim=latent_dim,
        cache=cache,
        build=build,
    )


def _cached_render_table(
    model,
    *,
    key: str,
    expected_shape: tuple[int, int],
    latent_dim: int,
    cache: bool,
    build,
) -> torch.Tensor:
    if not cache:
        return build()
    version = _render_state_version(model)
    cached = getattr(model, "_acgaussian_render_table_cache", None)
    if not isinstance(cached, dict):
        cached = {}
        setattr(model, "_acgaussian_render_table_cache", cached)
    entry = cached.get(key)
    if (
        isinstance(entry, dict)
        and tuple(entry.get("shape", ())) == tuple(expected_shape)
        and int(entry.get("latent_dim", -1)) == int(latent_dim)
        and entry.get("version") == version
        and isinstance(entry.get("table"), torch.Tensor)
    ):
        return entry["table"]
    table = build()
    cached[key] = {
        "table": table.detach(),
        "shape": tuple(expected_shape),
        "latent_dim": int(latent_dim),
        "version": version,
    }
    return cached[key]["table"]


def _fill_source_latents(
    model,
    output: torch.Tensor,
    num_points: int,
    *,
    device: torch.device,
    batch_size: int,
) -> None:
    for start_id in range(0, num_points, batch_size):
        end_id = min(start_id + batch_size, num_points)
        ids = torch.arange(start_id, end_id, dtype=torch.long, device=device)
        output[start_id:end_id] = model.latent_for(ids)


def _render_state_version(model) -> tuple[int, ...]:
    versions: list[int] = []
    for tensor in list(model.parameters(recurse=True)) + list(model.buffers(recurse=True)):
        versions.append(int(getattr(tensor, "_version", 0)))
    return tuple(versions)


def _render_alpha_map(raster_module, camera: Camera, tensors: Dict[str, torch.Tensor], config: RasterizerAlphaConfig) -> torch.Tensor:
    semantic = torch.zeros(
        (tensors["means3D"].shape[0], CUDA_SEMANTIC_CHANNELS),
        dtype=torch.float32,
        device=tensors["means3D"].device,
    )
    semantic[:, 0] = 1.0
    feature_map = _render_semantic_chunk(raster_module, camera, tensors, semantic, config)
    alpha = feature_map[0].clone()
    del feature_map, semantic
    if alpha.is_cuda:
        torch.cuda.empty_cache()
    return alpha


def _render_semantic_chunk(
    raster_module,
    camera: Camera,
    tensors: Dict[str, torch.Tensor],
    semantic: torch.Tensor,
    config: RasterizerAlphaConfig,
    *,
    enable_grad: bool = False,
) -> torch.Tensor:
    _, GaussianRasterizer = raster_module
    settings = _camera_settings(camera, config, tensors["means3D"].device)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    if enable_grad:
        _, feature_map, _, _ = rasterizer(
            means3D=tensors["means3D"],
            means2D=tensors["means2D"],
            shs=None,
            colors_precomp=tensors["colors_precomp"],
            semantic_feature=semantic,
            opacities=tensors["opacities"],
            scales=tensors["scales"],
            rotations=tensors["rotations"],
            cov3D_precomp=None,
        )
        return feature_map.float()
    with torch.no_grad():
        _, feature_map, _, _ = rasterizer(
            means3D=tensors["means3D"],
            means2D=tensors["means2D"],
            shs=None,
            colors_precomp=tensors["colors_precomp"],
            semantic_feature=semantic,
            opacities=tensors["opacities"],
            scales=tensors["scales"],
            rotations=tensors["rotations"],
            cov3D_precomp=None,
        )
    return feature_map.float()


def _render_color_with_alpha_chunk(
    raster_module,
    camera: Camera,
    tensors: Dict[str, torch.Tensor],
    colors: torch.Tensor,
    config: RasterizerAlphaConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, GaussianRasterizer = raster_module
    settings = _camera_settings(camera, config, tensors["means3D"].device)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    semantic = torch.zeros(
        (tensors["means3D"].shape[0], CUDA_SEMANTIC_CHANNELS),
        dtype=torch.float32,
        device=tensors["means3D"].device,
    )
    semantic[:, 0] = 1.0
    with torch.no_grad():
        color, feature_map, _, _ = rasterizer(
            means3D=tensors["means3D"],
            means2D=tensors["means2D"],
            shs=None,
            colors_precomp=colors,
            semantic_feature=semantic,
            opacities=tensors["opacities"],
            scales=tensors["scales"],
            rotations=tensors["rotations"],
            cov3D_precomp=None,
        )
    return color.float(), feature_map[0].float()


def _maybe_return(tensor: torch.Tensor, *, return_cpu: bool) -> torch.Tensor:
    tensor = tensor.detach()
    return tensor.cpu() if return_cpu else tensor


def _fill_hard_assignment_channels(semantic: torch.Tensor, assignment: torch.Tensor, unit_ids: torch.Tensor) -> None:
    for local_channel, unit_id in enumerate(unit_ids.tolist()):
        gaussian_ids = torch.nonzero(assignment == int(unit_id), as_tuple=False).flatten()
        if gaussian_ids.numel() > 0:
            semantic[gaussian_ids, local_channel] = 1.0


def _fill_soft_assignment_channels(semantic: torch.Tensor, model: Any, unit_ids: torch.Tensor) -> None:
    candidates = model.candidate_units.to(semantic.device)
    probabilities = model.assignment_probabilities()
    for local_channel, unit_id in enumerate(unit_ids.tolist()):
        rows, cols = torch.nonzero(candidates == int(unit_id), as_tuple=True)
        if rows.numel() > 0:
            semantic[rows, local_channel] = probabilities[rows, cols]


def _soft_assignment_channel_matrix(model: Any, unit_ids: torch.Tensor) -> torch.Tensor:
    candidates = model.candidate_units.to(unit_ids.device)
    probabilities = model.assignment_probabilities()
    matches = candidates[:, :, None] == unit_ids[None, None, :]
    return (matches.to(probabilities.dtype) * probabilities[:, :, None]).sum(dim=1)

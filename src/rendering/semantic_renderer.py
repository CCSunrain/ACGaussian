from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.geometry.projection import project_points
from src.io.cameras import Camera
from src.io.gaussian import GaussianCloud
from src.io.teacher_cache import TeacherView


@dataclass
class SemanticRenderConfig:
    backend: str = "cpu"
    min_radius_px: float = 1.0
    max_radius_px: float = 32.0
    radius_scale: float = 1.0
    support_sigma: float = 3.0
    alpha_scale: float = 1.0
    alpha_clip: float = 0.95
    sample_stride: int = 1
    normalize_features: bool = True
    fcgs_root: Optional[str | Path] = None
    rasterizer_device: str = "cuda"
    rasterizer_chunk_size: int = 256
    rasterizer_gaussian_batch_size: int = 65536
    rasterizer_scale_modifier: float = 1.0
    rasterizer_znear: float = 0.01
    rasterizer_zfar: float = 100.0
    rasterizer_debug: bool = False
    rasterizer_soft_assignment: bool = True
    rasterizer_latent_color: bool = True
    rasterizer_return_cpu: bool = True
    rasterizer_cache_tensors: bool = True
    rasterizer_cache_source_latents: bool = True


def render_semantic_features(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    *,
    config: SemanticRenderConfig | None = None,
) -> Dict[str, torch.Tensor]:
    cfg = config or SemanticRenderConfig()
    if cfg.backend == "rasterizer":
        from src.rendering.rasterizer_semantic import render_semantic_features_rasterizer

        return render_semantic_features_rasterizer(cloud, camera, model, config=cfg)
    if cfg.backend != "cpu":
        raise ValueError(f"Unknown semantic render backend: {cfg.backend}")
    if cfg.sample_stride < 1:
        raise ValueError("sample_stride must be >= 1")

    model = model.cpu().eval()
    feature_dim = model.feature_dim
    hard_assignment = model.hard_assignment()
    height, width = int(camera.height), int(camera.width)
    accum_feature = torch.zeros((feature_dim, height, width), dtype=torch.float32)
    accum_alpha = torch.zeros((height, width), dtype=torch.float32)
    transmittance = torch.ones((height, width), dtype=torch.float32)
    dominant_unit = torch.full((height, width), fill_value=-1, dtype=torch.long)
    dominant_contribution = torch.zeros((height, width), dtype=torch.float32)

    x_pix, y_pix, depth, valid = project_points(camera, cloud.xyz)
    valid_indices = np.nonzero(valid)[0]
    if valid_indices.size == 0:
        return _render_payload(accum_feature, accum_alpha, transmittance, dominant_unit, cfg.normalize_features)

    weights = cloud.point_weights().cpu().numpy()
    world_radius = cloud.world_radius().cpu().numpy()
    focal = max(float(camera.fx), float(camera.fy))
    sigma_px = world_radius[valid_indices] * focal / np.maximum(depth[valid_indices], 1e-6)
    sigma_px = np.clip(sigma_px * cfg.radius_scale, cfg.min_radius_px, cfg.max_radius_px)
    support_px = np.ceil(sigma_px * cfg.support_sigma).astype(np.int64)

    order = valid_indices[np.argsort(depth[valid_indices])]
    sigma_by_point = {int(point_id): float(sigma_px[idx]) for idx, point_id in enumerate(valid_indices.tolist())}
    support_by_point = {int(point_id): int(support_px[idx]) for idx, point_id in enumerate(valid_indices.tolist())}

    with torch.no_grad():
        for point_id in order.tolist():
            cx = int(x_pix[point_id])
            cy = int(y_pix[point_id])
            sigma = sigma_by_point[point_id]
            support = support_by_point[point_id]
            x0 = max(0, cx - support)
            x1 = min(width - 1, cx + support)
            y0 = max(0, cy - support)
            y1 = min(height - 1, cy + support)
            if x1 < x0 or y1 < y0:
                continue

            yy_np, xx_np = np.mgrid[y0 : y1 + 1 : cfg.sample_stride, x0 : x1 + 1 : cfg.sample_stride]
            if yy_np.size == 0:
                continue
            dist2 = ((xx_np.astype(np.float32) - cx) ** 2 + (yy_np.astype(np.float32) - cy) ** 2) / max(
                sigma * sigma,
                1e-6,
            )
            alpha_np = np.exp(-0.5 * dist2).astype(np.float32) * float(weights[point_id]) * cfg.alpha_scale
            alpha_np = np.clip(alpha_np, 0.0, cfg.alpha_clip)
            if float(alpha_np.max()) <= 1e-8:
                continue

            yy = torch.from_numpy(yy_np.reshape(-1)).long()
            xx = torch.from_numpy(xx_np.reshape(-1)).long()
            alpha = torch.from_numpy(alpha_np.reshape(-1)).float()
            contribution = transmittance[yy, xx] * alpha
            transmittance[yy, xx] = transmittance[yy, xx] * (1.0 - alpha)
            active = contribution > 1e-8
            if not active.any():
                continue
            yy = yy[active]
            xx = xx[active]
            contribution = contribution[active]
            semantic = model.semantic_for(torch.tensor([point_id], dtype=torch.long)).squeeze(0)
            accum_feature[:, yy, xx] += semantic[:, None] * contribution[None, :]
            accum_alpha[yy, xx] += contribution

            update_dominant = contribution > dominant_contribution[yy, xx]
            if update_dominant.any():
                unit_id = int(hard_assignment[point_id])
                dominant_contribution[yy[update_dominant], xx[update_dominant]] = contribution[update_dominant]
                dominant_unit[yy[update_dominant], xx[update_dominant]] = unit_id

    return _render_payload(accum_feature, accum_alpha, transmittance, dominant_unit, cfg.normalize_features)


def render_object_masks(
    cloud: GaussianCloud,
    camera: Camera,
    model: Any,
    *,
    unit_ids: Optional[torch.Tensor] = None,
    config: SemanticRenderConfig | None = None,
) -> Dict[str, torch.Tensor]:
    cfg = config or SemanticRenderConfig()
    if cfg.backend == "rasterizer":
        from src.rendering.rasterizer_semantic import render_object_masks_rasterizer

        return render_object_masks_rasterizer(cloud, camera, model, unit_ids=unit_ids, config=cfg)
    if cfg.backend != "cpu":
        raise ValueError(f"Unknown semantic render backend: {cfg.backend}")
    if cfg.sample_stride < 1:
        raise ValueError("sample_stride must be >= 1")

    model = model.cpu().eval()
    hard_assignment = model.hard_assignment().cpu()
    if unit_ids is None:
        unit_ids = torch.unique(hard_assignment)
    unit_ids = unit_ids.long().cpu()
    unit_to_row = {int(unit_id): row for row, unit_id in enumerate(unit_ids.tolist())}

    height, width = int(camera.height), int(camera.width)
    mask_accum = torch.zeros((unit_ids.numel(), height, width), dtype=torch.float32)
    alpha_accum = torch.zeros((height, width), dtype=torch.float32)
    transmittance = torch.ones((height, width), dtype=torch.float32)

    x_pix, y_pix, depth, valid = project_points(camera, cloud.xyz)
    valid_indices = np.nonzero(valid)[0]
    if valid_indices.size == 0 or unit_ids.numel() == 0:
        return {"unit_ids": unit_ids, "masks": mask_accum, "alpha": alpha_accum}

    weights = cloud.point_weights().cpu().numpy()
    world_radius = cloud.world_radius().cpu().numpy()
    focal = max(float(camera.fx), float(camera.fy))
    sigma_px = world_radius[valid_indices] * focal / np.maximum(depth[valid_indices], 1e-6)
    sigma_px = np.clip(sigma_px * cfg.radius_scale, cfg.min_radius_px, cfg.max_radius_px)
    support_px = np.ceil(sigma_px * cfg.support_sigma).astype(np.int64)
    sigma_by_point = {int(point_id): float(sigma_px[idx]) for idx, point_id in enumerate(valid_indices.tolist())}
    support_by_point = {int(point_id): int(support_px[idx]) for idx, point_id in enumerate(valid_indices.tolist())}

    with torch.no_grad():
        for point_id in valid_indices[np.argsort(depth[valid_indices])].tolist():
            unit_id = int(hard_assignment[point_id])
            row = unit_to_row.get(unit_id)
            if row is None:
                continue

            cx = int(x_pix[point_id])
            cy = int(y_pix[point_id])
            sigma = sigma_by_point[point_id]
            support = support_by_point[point_id]
            x0 = max(0, cx - support)
            x1 = min(width - 1, cx + support)
            y0 = max(0, cy - support)
            y1 = min(height - 1, cy + support)
            if x1 < x0 or y1 < y0:
                continue

            yy_np, xx_np = np.mgrid[y0 : y1 + 1 : cfg.sample_stride, x0 : x1 + 1 : cfg.sample_stride]
            if yy_np.size == 0:
                continue
            dist2 = ((xx_np.astype(np.float32) - cx) ** 2 + (yy_np.astype(np.float32) - cy) ** 2) / max(
                sigma * sigma,
                1e-6,
            )
            alpha_np = np.exp(-0.5 * dist2).astype(np.float32) * float(weights[point_id]) * cfg.alpha_scale
            alpha_np = np.clip(alpha_np, 0.0, cfg.alpha_clip)
            yy = torch.from_numpy(yy_np.reshape(-1)).long()
            xx = torch.from_numpy(xx_np.reshape(-1)).long()
            alpha = torch.from_numpy(alpha_np.reshape(-1)).float()
            contribution = transmittance[yy, xx] * alpha
            transmittance[yy, xx] = transmittance[yy, xx] * (1.0 - alpha)
            active = contribution > 1e-8
            if not active.any():
                continue
            yy = yy[active]
            xx = xx[active]
            contribution = contribution[active]
            mask_accum[row, yy, xx] += contribution
            alpha_accum[yy, xx] += contribution

    return {"unit_ids": unit_ids, "masks": mask_accum.clamp(0.0, 1.0), "alpha": alpha_accum.clamp(0.0, 1.0)}


def teacher_feature_map(teacher: TeacherView, *, normalize_features: bool = True) -> Dict[str, torch.Tensor]:
    if teacher.features is None:
        raise ValueError(f"Teacher view {teacher.name} has no per-mask features.")
    masks = torch.from_numpy(teacher.masks.astype(np.float32))
    features = torch.from_numpy(teacher.features.astype(np.float32))
    scores = torch.from_numpy(teacher.scores.astype(np.float32)).view(-1, 1, 1)
    weighted_masks = masks * scores
    coverage_weight = weighted_masks.sum(dim=0)
    feature = torch.einsum("mhw,md->dhw", weighted_masks, features)
    feature = feature / coverage_weight.clamp_min(1e-6)[None, :, :]
    if normalize_features:
        feature = F.normalize(feature, dim=0, eps=1e-6)
    return {
        "feature": feature.float(),
        "coverage": coverage_weight > 1e-6,
        "coverage_weight": coverage_weight.float(),
    }


def render_open_vocab_logits(
    feature_map: torch.Tensor,
    text_features: torch.Tensor,
    *,
    normalize: bool = True,
    logit_scale: float = 1.0,
) -> torch.Tensor:
    if feature_map.ndim != 3:
        raise ValueError(f"Expected feature_map with shape [D,H,W], got {tuple(feature_map.shape)}")
    if text_features.ndim != 2:
        raise ValueError(f"Expected text_features with shape [C,D], got {tuple(text_features.shape)}")
    features = feature_map.float()
    texts = text_features.float()
    if normalize:
        features = F.normalize(features, dim=0, eps=1e-6)
        texts = F.normalize(texts, dim=1, eps=1e-6)
    return torch.einsum("cd,dhw->chw", texts, features) * float(logit_scale)


def _render_payload(
    accum_feature: torch.Tensor,
    accum_alpha: torch.Tensor,
    transmittance: torch.Tensor,
    dominant_unit: torch.Tensor,
    normalize_features: bool,
) -> Dict[str, torch.Tensor]:
    feature = accum_feature / accum_alpha.clamp_min(1e-6)[None, :, :]
    if normalize_features:
        feature = F.normalize(feature, dim=0, eps=1e-6)
    return {
        "feature": feature.float(),
        "alpha": accum_alpha.clamp(0.0, 1.0).float(),
        "transmittance": transmittance.clamp(0.0, 1.0).float(),
        "dominant_unit": dominant_unit,
    }

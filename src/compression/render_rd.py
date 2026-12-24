from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.io.cameras import Camera


RENDER_RD_FORMAT = "acgaussian_render_rd_cache_v1"


def make_random_projection(feature_dim: int, projection_dim: int, *, seed: int = 17) -> torch.Tensor:
    """Return a deterministic row-orthonormal projection [K,D]."""

    feature_dim = int(feature_dim)
    projection_dim = min(max(1, int(projection_dim)), feature_dim)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    matrix = torch.randn((feature_dim, projection_dim), generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q.t().contiguous()


def project_features(features: torch.Tensor, projection: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
    projected = features.float() @ projection.float().t()
    if normalize:
        projected = F.normalize(projected, dim=-1, eps=1e-6)
    return projected


def camera_to_payload(camera: Camera) -> dict[str, Any]:
    return {
        "name": camera.name,
        "width": int(camera.width),
        "height": int(camera.height),
        "fx": float(camera.fx),
        "fy": float(camera.fy),
        "cx": float(camera.cx),
        "cy": float(camera.cy),
        "R": torch.from_numpy(np.asarray(camera.R, dtype=np.float32)),
        "T": torch.from_numpy(np.asarray(camera.T, dtype=np.float32)),
    }


def camera_from_payload(payload: dict[str, Any]) -> Camera:
    return Camera(
        name=str(payload["name"]),
        width=int(payload["width"]),
        height=int(payload["height"]),
        fx=float(payload["fx"]),
        fy=float(payload["fy"]),
        cx=float(payload.get("cx", float(payload["width"]) * 0.5)),
        cy=float(payload.get("cy", float(payload["height"]) * 0.5)),
        R=_as_numpy_float32(payload["R"]).reshape(3, 3),
        T=_as_numpy_float32(payload["T"]).reshape(3),
    )


def _as_numpy_float32(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(np.float32, copy=False)
    return np.asarray(value, dtype=np.float32)


def load_render_rd_cache(path: str | Path | None, *, expected_sources: int | None = None, expected_feature_dim: int | None = None) -> dict[str, Any] | None:
    if path is None:
        return None
    cache_path = Path(path).expanduser().resolve()
    payload = torch.load(cache_path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != RENDER_RD_FORMAT:
        raise ValueError(f"{cache_path} is not an ACGaussian render RD cache.")
    if expected_sources is not None and int(payload.get("num_gaussians", -1)) != int(expected_sources):
        raise ValueError(
            f"Render RD cache has {payload.get('num_gaussians')} sources, expected {int(expected_sources)}."
        )
    if expected_feature_dim is not None and int(payload.get("source_feature_dim", -1)) != int(expected_feature_dim):
        raise ValueError(
            f"Render RD cache has source feature dim {payload.get('source_feature_dim')}, "
            f"expected {int(expected_feature_dim)}."
        )
    payload["path"] = str(cache_path)
    return payload


def render_rd_context_from_cache(
    cache: dict[str, Any] | None,
    *,
    source_features: torch.Tensor,
    distortion_weight: float,
) -> dict[str, Any] | None:
    if cache is None or float(distortion_weight) <= 0:
        return None
    projection = cache["projection"].detach().cpu().float()
    projected = cache.get("source_projected_features")
    if isinstance(projected, torch.Tensor) and tuple(projected.shape) == (source_features.shape[0], projection.shape[0]):
        source_projected = F.normalize(projected.detach().cpu().float(), dim=1, eps=1e-6)
    else:
        source_projected = project_features(source_features.detach().cpu().float(), projection, normalize=True)
    importance = cache.get("render_importance")
    if not isinstance(importance, torch.Tensor):
        importance = torch.ones((source_features.shape[0],), dtype=torch.float32)
    importance = importance.detach().cpu().float().reshape(-1)
    if int(importance.numel()) != int(source_features.shape[0]):
        raise ValueError(f"Render importance has {importance.numel()} rows; expected {source_features.shape[0]}.")
    return {
        "projection": projection,
        "source_projected_features": source_projected,
        "render_importance": importance,
        "distortion_weight": float(distortion_weight),
        "projection_dim": int(projection.shape[0]),
        "num_views": int(len(cache.get("views", []))),
        "target_stride": int(cache.get("target_stride", 1)),
        "cache": cache,
    }


def normalized_render_importance(importance: torch.Tensor) -> torch.Tensor:
    values = importance.detach().cpu().float().clamp_min(0.0)
    if values.numel() == 0:
        return values
    positive = values[values > 0]
    if positive.numel() == 0:
        return torch.zeros_like(values)
    scale = torch.quantile(positive, 0.95).clamp_min(1e-8)
    return (values / scale).clamp(0.0, 1.0)


def apply_render_importance_to_weights(
    weights: torch.Tensor,
    render_context: dict[str, Any] | None,
    *,
    strength: float,
) -> torch.Tensor:
    if render_context is None or float(strength) <= 0:
        return weights
    base = weights.detach().cpu().float().clamp_min(1e-8)
    importance = normalized_render_importance(render_context["render_importance"])
    adjusted = base * (1.0 + float(strength) * importance)
    total = float(base.sum())
    new_total = float(adjusted.sum())
    if total > 0 and new_total > 0:
        adjusted = adjusted * (total / new_total)
    return adjusted.clamp_min(1e-8)


def render_context_report(render_context: dict[str, Any] | None) -> dict[str, float | int | str]:
    if render_context is None:
        return {
            "render_rd_enabled": 0,
            "render_projection_dim": 0,
            "render_rd_views": 0,
            "render_importance_mean": 0.0,
            "render_importance_max": 0.0,
        }
    importance = render_context["render_importance"].float()
    return {
        "render_rd_enabled": 1,
        "render_projection_dim": int(render_context["projection_dim"]),
        "render_rd_views": int(render_context["num_views"]),
        "render_target_stride": int(render_context.get("target_stride", 1)),
        "render_distortion_weight": float(render_context["distortion_weight"]),
        "render_importance_mean": float(importance.mean()) if importance.numel() else 0.0,
        "render_importance_max": float(importance.max()) if importance.numel() else 0.0,
        "render_rd_cache": str(render_context.get("cache", {}).get("path", "")),
    }


def weighted_projected_group_distortion(
    *,
    decoder_model,
    decoder,
    means: torch.Tensor,
    group_ids: torch.Tensor,
    weights: torch.Tensor,
    render_context: dict[str, Any],
    decode_device: torch.device | None,
    decode_chunk_size: int,
) -> torch.Tensor:
    decoded = decoder(decoder_model, means.detach().cpu().float(), device=decode_device, chunk_size=int(decode_chunk_size))
    projected_means = project_features(decoded, render_context["projection"], normalize=True)
    source_projected = render_context["source_projected_features"]
    ids = group_ids.detach().cpu().long()
    source_weights = weights.detach().cpu().float().clamp_min(1e-8)
    render_weights = source_weights * normalized_render_importance(render_context["render_importance"]).clamp_min(1e-4)
    cos = (source_projected * projected_means[ids]).sum(dim=1).clamp(-1.0, 1.0)
    err = (1.0 - cos).clamp_min(0.0) * render_weights
    total = torch.zeros((means.shape[0],), dtype=torch.float32)
    total.index_add_(0, ids, err.float())
    return total


class ProjectedSemanticModel(nn.Module):
    """Expose projected decoded features while keeping atlas symbols trainable."""

    def __init__(self, base_model: nn.Module, projection: torch.Tensor):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("projection", projection.float())

    @property
    def feature_dim(self) -> int:
        return int(self.projection.shape[0])

    @property
    def has_soft_assignment(self) -> bool:
        return False

    def hard_assignment(self) -> torch.Tensor:
        if hasattr(self.base_model, "hard_assignment"):
            return self.base_model.hard_assignment()
        return torch.empty((0,), dtype=torch.long)

    def semantic_for(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        features = self.base_model.semantic_for(gaussian_ids)
        return project_features(features, self.projection.to(features.device), normalize=True)


def render_feature_map_loss(predicted: torch.Tensor, target: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    if predicted.shape[-2:] != target.shape[-2:]:
        predicted = F.interpolate(predicted[None].float(), size=target.shape[-2:], mode="bilinear", align_corners=False)[0]
    predicted = F.normalize(predicted.float(), dim=0, eps=1e-6)
    target = F.normalize(target.float().to(predicted.device), dim=0, eps=1e-6)
    weight = alpha.float().to(predicted.device).clamp_min(0.0)
    cos = (predicted * target).sum(dim=0).clamp(-1.0, 1.0)
    return ((1.0 - cos).clamp_min(0.0) * weight).sum() / weight.sum().clamp_min(1e-6)


def _stride_camera(camera: Camera, stride: int) -> Camera:
    stride = max(1, int(stride))
    if stride <= 1:
        return camera
    return Camera(
        name=camera.name,
        width=max(1, int(camera.width) // stride),
        height=max(1, int(camera.height) // stride),
        fx=float(camera.fx) / float(stride),
        fy=float(camera.fy) / float(stride),
        cx=float(camera.cx) / float(stride),
        cy=float(camera.cy) / float(stride),
        R=camera.R,
        T=camera.T,
    )


def cache_cameras(cache: dict[str, Any]) -> list[Camera]:
    views = cache.get("views", [])
    return [camera_from_payload(item["camera"]) for item in views]

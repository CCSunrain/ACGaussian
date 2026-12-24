from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from src.io.gaussian import GaussianCloud
from src.models.checkpoint import load_semantic_layer_model


class SourceFeatureModel(nn.Module):
    """A source-bound semantic model backed by decoded per-Gaussian features."""

    def __init__(self, source_features: torch.Tensor, *, device: str | torch.device = "cpu"):
        super().__init__()
        target = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
        if source_features.ndim != 2:
            raise ValueError(f"source_features must have shape [N,D], got {tuple(source_features.shape)}")
        self.register_buffer("source_features", source_features.detach().to(target))

    @property
    def feature_dim(self) -> int:
        return int(self.source_features.shape[1])

    @property
    def has_soft_assignment(self) -> bool:
        return False

    @property
    def num_source_gaussians(self) -> int:
        return int(self.source_features.shape[0])

    def hard_assignment(self) -> torch.Tensor:
        return torch.arange(self.num_source_gaussians, device=self.source_features.device, dtype=torch.long)

    def semantic_for(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        return self.source_features[gaussian_ids.long().to(self.source_features.device)]


class L2NormalizedFeatureModel(nn.Module):
    """Wrap a source-bound model and normalize per-Gaussian features before rendering."""

    def __init__(self, model: nn.Module, *, eps: float = 1e-6):
        super().__init__()
        self.model = model
        self.eps = float(eps)

    @property
    def feature_dim(self) -> int:
        return int(self.model.feature_dim)

    @property
    def has_soft_assignment(self) -> bool:
        return bool(getattr(self.model, "has_soft_assignment", False))

    @property
    def num_source_gaussians(self) -> int:
        return int(getattr(self.model, "num_source_gaussians"))

    def hard_assignment(self) -> torch.Tensor:
        return self.model.hard_assignment()

    def semantic_for(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model.semantic_for(gaussian_ids).float(), dim=1, eps=self.eps)


@dataclass
class DecodedSourceFeatures:
    features: torch.Tensor
    report: dict[str, Any]


def decode_model_to_source_features(
    model: nn.Module,
    *,
    num_sources: int,
    device: str | torch.device = "cuda",
    chunk_size: int = 262144,
    dtype: torch.dtype = torch.float16,
) -> DecodedSourceFeatures:
    """Materialize a source-bound semantic checkpoint into [N,D] features once."""

    target = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = model.to(target).eval()
    chunk_size = max(1, int(chunk_size))
    num_sources = int(num_sources)
    ids = torch.arange(num_sources, dtype=torch.long, device=target)
    chunks: list[torch.Tensor] = []

    _sync(target)
    start = time.perf_counter()
    with torch.no_grad():
        for offset in range(0, num_sources, chunk_size):
            decoded = model.semantic_for(ids[offset : offset + chunk_size])
            chunks.append(decoded.to(dtype=dtype))
        features = torch.cat(chunks, dim=0) if chunks else torch.empty((0, int(model.feature_dim)), dtype=dtype, device=target)
    _sync(target)
    seconds = time.perf_counter() - start

    return DecodedSourceFeatures(
        features=features,
        report={
            "feature_decode_seconds": float(seconds),
            "num_source_gaussians": num_sources,
            "feature_dim": int(features.shape[1]) if features.ndim == 2 else int(getattr(model, "feature_dim", 0)),
            "dtype": str(features.dtype).replace("torch.", ""),
            "device": str(target),
            "feature_memory_bytes": int(features.numel() * features.element_size()),
            "feature_memory_mb": float(features.numel() * features.element_size() / (1024 * 1024)),
            "chunk_size": int(chunk_size),
        },
    )


def load_and_decode_atlas_to_source_features(
    *,
    model_path: str | Path,
    gaussians: GaussianCloud,
    device: str | torch.device = "cuda",
    chunk_size: int = 262144,
    dtype: torch.dtype = torch.float16,
) -> tuple[nn.Module, DecodedSourceFeatures, dict[str, Any]]:
    """Load an atlas checkpoint and one-shot decode it to source features."""

    model_path = Path(model_path).expanduser().resolve()
    load_start = time.perf_counter()
    model = load_semantic_layer_model(model_path, source_xyz=gaussians.xyz).eval()
    load_seconds = time.perf_counter() - load_start
    if hasattr(model, "num_source_gaussians") and int(model.num_source_gaussians) != int(gaussians.num_points):
        raise ValueError(
            f"Source PLY has {gaussians.num_points} Gaussians, but model has {int(model.num_source_gaussians)} sources."
        )

    decoded = decode_model_to_source_features(
        model,
        num_sources=int(gaussians.num_points),
        device=device,
        chunk_size=chunk_size,
        dtype=dtype,
    )
    total_seconds = float(load_seconds + decoded.report["feature_decode_seconds"])
    report = {
        "decode_before_render": True,
        "model": str(model_path),
        "model_load_seconds": float(load_seconds),
        "feature_decode_seconds": float(decoded.report["feature_decode_seconds"]),
        "decode_seconds": total_seconds,
        "decoded_feature_memory_bytes": int(decoded.report["feature_memory_bytes"]),
        "decoded_feature_memory_mb": float(decoded.report["feature_memory_mb"]),
        "num_source_gaussians": int(gaussians.num_points),
        "feature_dim": int(decoded.report["feature_dim"]),
        "dtype": decoded.report["dtype"],
        "device": decoded.report["device"],
        "chunk_size": int(chunk_size),
    }
    return model, decoded, report


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)

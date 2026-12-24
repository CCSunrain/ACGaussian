from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData


SOURCE_FEATURE_FORMAT = "acgaussian_source_gaussian_features_v1"
LEGACY_DENSE_FEATURE_FORMAT = "osg_rdgs_dense_gaussian_features_v1"
FEATURE_KEYS = ("features", "feature", "source_features", "semantic", "fmap")
WEIGHT_KEYS = ("weight_sum", "visibility_mass", "weights", "visibility")
VALID_KEYS = ("valid", "mask")


def safe_torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_source_feature_payload(
    path: str | Path,
    *,
    expected: int | None = None,
    normalize: bool = True,
) -> dict[str, Any]:
    """Load a source-bound per-Gaussian feature payload.

    The loader accepts the current ACGaussian payload, the legacy dense
    Gaussian feature payload, a bare [N,D] tensor, and simple npz/pt dicts with
    common feature keys. It returns a normalized dictionary so downstream code
    does not need to know where the feature field came from.
    """
    path = Path(path).expanduser().resolve()
    raw = _load_raw(path)
    raw_dict = raw if isinstance(raw, dict) else {}
    features = _extract_features(raw)
    features = _as_tensor(features, name="features").detach().cpu().float()
    if features.ndim != 2:
        raise ValueError(f"Source features must have shape [N,D], got {tuple(features.shape)} from {path}")
    if expected is not None and int(features.shape[0]) != int(expected):
        if int(features.shape[1]) == int(expected):
            raise ValueError(
                f"Source features from {path} look transposed: got {tuple(features.shape)}, expected [{expected},D]. "
                "Run scripts/prepare_source_features.py with --transpose."
            )
        raise ValueError(f"Source features from {path} have {features.shape[0]} rows; expected {expected}.")
    num_gaussians = int(features.shape[0])

    features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if normalize:
        features = F.normalize(features, dim=1, eps=1e-6)

    weights = _extract_optional_tensor(raw_dict, WEIGHT_KEYS)
    if weights is None:
        weights = torch.ones((num_gaussians,), dtype=torch.float32)
    weights = _vector(weights, "weight_sum", num_gaussians).clamp_min(0.0)

    valid = _extract_optional_tensor(raw_dict, VALID_KEYS)
    if valid is None:
        valid = weights > 0
    valid = _vector(valid, "valid", num_gaussians).bool()
    features = torch.where(valid[:, None], features, torch.zeros_like(features))
    weights = torch.where(valid, weights, torch.zeros_like(weights))

    source = raw_dict.get("source", {}) if isinstance(raw_dict.get("source", {}), dict) else {}
    source = {
        **source,
        "path": str(path),
        "input_format": str(raw_dict.get("format", "tensor" if isinstance(raw, torch.Tensor) else "unknown")),
    }
    return {
        "format": SOURCE_FEATURE_FORMAT,
        "features": features.float(),
        "weight_sum": weights.float(),
        "valid": valid.bool(),
        "feature_dim": int(features.shape[1]),
        "num_gaussians": num_gaussians,
        "source": source,
    }


def save_source_feature_payload(
    path: str | Path,
    *,
    features: torch.Tensor,
    weight_sum: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    source: dict[str, Any] | None = None,
    normalize: bool = True,
    save_float32: bool = False,
) -> dict[str, Any]:
    features = features.detach().cpu().float()
    if features.ndim != 2:
        raise ValueError(f"features must have shape [N,D], got {tuple(features.shape)}")
    if normalize:
        features = F.normalize(torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0), dim=1, eps=1e-6)
    num_gaussians = int(features.shape[0])
    if weight_sum is None:
        weight_sum = torch.ones((num_gaussians,), dtype=torch.float32)
    weight_sum = _vector(weight_sum, "weight_sum", num_gaussians).float().clamp_min(0.0)
    if valid is None:
        valid = weight_sum > 0
    valid = _vector(valid, "valid", num_gaussians).bool()
    features = torch.where(valid[:, None], features, torch.zeros_like(features))
    weight_sum = torch.where(valid, weight_sum, torch.zeros_like(weight_sum))
    payload = {
        "format": SOURCE_FEATURE_FORMAT,
        "features": features.float() if save_float32 else features.half(),
        "weight_sum": weight_sum.float(),
        "valid": valid.bool(),
        "feature_dim": int(features.shape[1]),
        "num_gaussians": num_gaussians,
        "source": dict(source or {}),
    }
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return payload


def _load_raw(path: Path) -> Any:
    if path.suffix.lower() == ".ply":
        return _load_feature3dgs_semantic_ply(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}
    return safe_torch_load(path)


def _load_feature3dgs_semantic_ply(path: Path) -> dict[str, Any]:
    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    names = vertex.data.dtype.names or ()
    semantic_names = _sorted_numbered_prefixed(names, "semantic_")
    if not semantic_names:
        raise KeyError(f"PLY file has no semantic_* fields: {path}")
    features = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in semantic_names], axis=1)
    return {
        "format": "feature3dgs_semantic_ply_v1",
        "features": features,
        "source": {
            "kind": "feature3dgs_semantic_ply",
            "input": str(path),
            "semantic_fields": int(len(semantic_names)),
            "semantic_storage_bytes": int(features.size * features.dtype.itemsize),
            "feature_storage_dtype": str(features.dtype),
        },
    }


def _extract_features(raw: Any) -> Any:
    if isinstance(raw, torch.Tensor):
        return raw
    if isinstance(raw, np.ndarray):
        return raw
    if isinstance(raw, dict):
        for key in FEATURE_KEYS:
            if key in raw:
                return raw[key]
    raise KeyError(f"Could not find source feature tensor. Tried keys: {', '.join(FEATURE_KEYS)}")


def _extract_optional_tensor(raw: dict[str, Any], keys: tuple[str, ...]) -> Any | None:
    for key in keys:
        if key in raw:
            return raw[key]
    return None


def _as_tensor(value: Any, *, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    try:
        return torch.as_tensor(value)
    except Exception as exc:
        raise TypeError(f"{name} cannot be converted to a tensor.") from exc


def _vector(value: Any, name: str, expected: int) -> torch.Tensor:
    tensor = _as_tensor(value, name=name).detach().cpu().reshape(-1)
    if int(tensor.numel()) != int(expected):
        raise ValueError(f"{name} has {tensor.numel()} entries; expected {expected}.")
    return tensor


def _sorted_numbered_prefixed(names, prefix: str) -> list[str]:
    selected = [name for name in names if name.startswith(prefix)]
    return sorted(selected, key=lambda item: int(item.split("_")[-1]))

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


@dataclass
class TeacherView:
    name: str
    masks: np.ndarray
    features: Optional[np.ndarray]
    scores: np.ndarray
    labels: Optional[List[str]]

    @property
    def num_masks(self) -> int:
        return int(self.masks.shape[0])


def load_teacher_view(cache_root: str | Path, image_name: str) -> Optional[TeacherView]:
    path = resolve_mask_path(cache_root, image_name)
    if path is None:
        return None
    data = np.load(path, allow_pickle=True)
    if "masks" not in data:
        raise KeyError(f"{path} does not contain a 'masks' array.")
    masks = _normalize_masks(data["masks"])
    features = data["features"].astype(np.float32) if "features" in data else None
    if features is not None and features.shape[0] != masks.shape[0]:
        raise ValueError(f"features and masks have different counts in {path}")
    scores = data["scores"].astype(np.float32) if "scores" in data else np.ones((masks.shape[0],), dtype=np.float32)
    labels = None
    if "labels" in data:
        labels = [str(item) for item in data["labels"].tolist()]
    return TeacherView(name=image_name, masks=masks, features=features, scores=scores, labels=labels)


def resolve_mask_path(cache_root: str | Path, image_name: str) -> Optional[Path]:
    root = Path(cache_root)
    if (root / "masks").is_dir():
        root = root / "masks"
    stem = Path(image_name).stem
    candidates = [
        root / f"{stem}.npz",
        root / f"{stem}_masks.npz",
        root / f"{image_name}.npz",
        root / f"{image_name}_masks.npz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _normalize_masks(masks: np.ndarray) -> np.ndarray:
    masks = np.asarray(masks)
    if masks.ndim != 3:
        raise ValueError(f"Expected masks with shape [M,H,W] or [H,W,M], got {masks.shape}")
    # Heuristic for [H, W, M].
    if masks.shape[0] > 32 and masks.shape[-1] <= 512:
        masks = np.moveaxis(masks, -1, 0)
    return masks.astype(bool, copy=False)


def load_dense_feature(path: str | Path) -> torch.Tensor:
    data = torch.load(path, map_location="cpu")
    if isinstance(data, dict):
        for key in ("feature", "features", "semantic", "fmap"):
            if key in data:
                data = data[key]
                break
    if not isinstance(data, torch.Tensor):
        data = torch.as_tensor(data)
    if data.ndim != 3:
        raise ValueError(f"Expected dense feature map [C,H,W], got {tuple(data.shape)} from {path}")
    return data.float()


def resolve_feature_path(feature_root: str | Path, image_name: str) -> Optional[Path]:
    root = Path(feature_root)
    stem = Path(image_name).stem
    candidates = [
        root / f"{stem}_fmap_CxHxW.pt",
        root / f"{stem}.pt",
        root / f"{image_name}_fmap_CxHxW.pt",
        root / f"{image_name}.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


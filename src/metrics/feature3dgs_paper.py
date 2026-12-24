from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


FEATURE3DGS_REPLICA_RESIZE = (119, 159)
FEATURE3DGS_TOP_CLASSES = 7

# Feature-3DGS evaluates ADE20K predictions after make_pred(), which makes labels
# one-based. These remaps mirror encoders/lseg_encoder/segmentation_metric.py.
FEATURE3DGS_ONE_BASED_LABEL_REMAP = {
    90: 15,  # television -> door
    29: 4,  # rug -> floor
    58: 40,  # pillow -> cushion
}


def numerical_sort_key(path: str | Path) -> List[int | str]:
    name = Path(path).name
    numbers = re.findall(r"\d+", name)
    return [int(item) for item in numbers] if numbers else [name]


def dense_feature_files(feature_dir: str | Path) -> List[Path]:
    root = Path(feature_dir)
    return sorted(root.glob("*fmap_CxHxW.pt"), key=numerical_sort_key)


def feature_image_name(path: str | Path) -> str:
    name = Path(path).name
    return name.replace("_fmap_CxHxW.pt", "")


def replica_paper_feature_files(
    feature_dir: str | Path,
    *,
    split: str = "test",
    scene_name: str | None = None,
) -> List[Path]:
    files = dense_feature_files(feature_dir)
    if split == "test":
        files = files[2::8]
        if scene_name == "room1":
            files = files[:-2]
    elif split != "train":
        raise ValueError(f"Unsupported Feature-3DGS Replica split: {split}")
    return files


def replica_paper_image_names(
    feature_dir: str | Path,
    *,
    split: str = "test",
    scene_name: str | None = None,
) -> List[str]:
    return [feature_image_name(path) for path in replica_paper_feature_files(feature_dir, split=split, scene_name=scene_name)]


def postprocess_feature3dgs_labels(
    labels: torch.Tensor,
    *,
    input_zero_based: bool = True,
    resize: Sequence[int] = FEATURE3DGS_REPLICA_RESIZE,
) -> torch.Tensor:
    if labels.ndim != 2:
        raise ValueError(f"Expected [H,W] label map, got {tuple(labels.shape)}")
    output = labels.long().clone()
    if input_zero_based:
        output = output + 1
    for source, target in FEATURE3DGS_ONE_BASED_LABEL_REMAP.items():
        output = torch.where(output == source, torch.as_tensor(target, device=output.device), output)
    if tuple(output.shape) != tuple(resize):
        output = (
            F.interpolate(output[None, None].float(), size=tuple(resize), mode="nearest")
            .squeeze(0)
            .squeeze(0)
            .long()
        )
    return output


def calculate_topk_iou(
    teacher: torch.Tensor,
    student: torch.Tensor,
    num_classes: int = FEATURE3DGS_TOP_CLASSES,
) -> tuple[float, dict[int, dict[str, float]]]:
    if teacher.shape != student.shape:
        raise ValueError(f"Label shape mismatch: {tuple(teacher.shape)} vs {tuple(student.shape)}")
    teacher_np = teacher.reshape(-1).cpu().numpy()
    student_np = student.reshape(-1).cpu().numpy()
    combined = np.concatenate((teacher_np, student_np))
    unique_labels, counts = np.unique(combined, return_counts=True)
    sorted_labels = unique_labels[np.argsort(-counts)]

    ious: list[float] = []
    per_class: dict[int, dict[str, float]] = {}
    for label in sorted_labels[: int(num_classes)]:
        gt_mask = teacher_np == label
        pred_mask = student_np == label
        intersection = np.logical_and(gt_mask, pred_mask).sum()
        union = np.logical_or(gt_mask, pred_mask).sum()
        iou = float(intersection / union) if union > 0 else 0.0
        ious.append(iou)
        per_class[int(label)] = {
            "iou": iou,
            "gt_pixels": int(gt_mask.sum()),
            "pred_pixels": int(pred_mask.sum()),
            "intersection": int(intersection),
            "union": int(union),
        }
    return float(np.nanmean(ious)) if ious else 0.0, per_class


def calculate_accuracy(teacher: torch.Tensor, student: torch.Tensor) -> float:
    if teacher.shape != student.shape:
        raise ValueError(f"Label shape mismatch: {tuple(teacher.shape)} vs {tuple(student.shape)}")
    return float((teacher == student).float().mean())


def summarize_values(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }

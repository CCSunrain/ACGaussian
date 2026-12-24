from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.io.teacher_cache import load_dense_feature


ADE20K_LABELS = (
    "wall,building,sky,floor,tree,ceiling,road,bed,windowpane,grass,"
    "cabinet,sidewalk,person,earth,door,table,mountain,plant,curtain,chair,"
    "car,water,painting,sofa,shelf,house,sea,mirror,rug,field,"
    "armchair,seat,fence,desk,rock,wardrobe,lamp,bathtub,railing,cushion,"
    "base,box,column,signboard,chest of drawers,counter,sand,sink,skyscraper,fireplace,"
    "refrigerator,grandstand,path,stairs,runway,case,pool table,pillow,screen door,stairway,"
    "river,bridge,bookcase,blind,coffee table,toilet,flower,book,hill,bench,"
    "countertop,stove,palm,kitchen island,computer,swivel chair,boat,bar,arcade machine,hovel,"
    "bus,towel,light,truck,tower,chandelier,awning,streetlight,booth,television,"
    "airplane,dirt track,apparel,pole,land,bannister,escalator,ottoman,bottle,buffet,"
    "poster,stage,van,ship,fountain,conveyer belt,canopy,washer,plaything,swimming pool,"
    "stool,barrel,basket,waterfall,tent,bag,minibike,cradle,oven,ball,"
    "food,step,tank,trade name,microwave,pot,animal,bicycle,lake,dishwasher,"
    "screen,blanket,sculpture,hood,sconce,vase,traffic light,tray,ashcan,fan,"
    "pier,crt screen,plate,monitor,bulletin board,shower,radiator,glass,clock,flag"
)


def parse_labels(labels: str | Sequence[str]) -> List[str]:
    if isinstance(labels, str):
        if "," not in labels and "\n" not in labels:
            labels_path = Path(labels)
            if labels_path.exists() and labels_path.is_file():
                return [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [item.strip() for item in labels.split(",") if item.strip()]
    return [str(item).strip() for item in labels if str(item).strip()]


def resolve_dense_feature(feature_root: str | Path, image_name: str) -> Optional[Path]:
    root = Path(feature_root)
    stem = Path(image_name).stem
    candidates = [
        root / f"{stem}_fmap_CxHxW.pt",
        root / f"{stem}.pt",
        root / f"{image_name}_fmap_CxHxW.pt",
        root / f"{image_name}.pt",
    ]
    if stem.isdigit():
        value = int(stem)
        candidates.extend(
            [
                root / f"rgb_{value:03d}_fmap_CxHxW.pt",
                root / f"rgb_{value:04d}_fmap_CxHxW.pt",
                root / f"rgb_{value:05d}_fmap_CxHxW.pt",
                root / f"rgb_{stem}_fmap_CxHxW.pt",
                root / f"rgb_{value:03d}.pt",
                root / f"rgb_{value:04d}.pt",
                root / f"rgb_{value:05d}.pt",
                root / f"rgb_{stem}.pt",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(root.glob(f"*{stem}*_fmap_CxHxW.pt"))
    if matches:
        return matches[0]
    matches = sorted(root.glob(f"*{stem}*.pt"))
    if matches:
        return matches[0]
    return None


def find_default_gt_feature_dir(scene: str | Path, teacher_cache: str | Path | None = None) -> Optional[Path]:
    scene = Path(scene)
    candidates = [
        scene / "lseg_features",
        scene / "rgb_feature_langseg",
        scene / "teacher_cache" / "_work" / "lseg_features",
    ]
    if teacher_cache is not None:
        root = Path(teacher_cache)
        candidates.extend([root / "_work" / "lseg_features", root.parent / "_work" / "lseg_features"])
    for candidate in candidates:
        if candidate.is_dir() and (any(candidate.glob("*_fmap_CxHxW.pt")) or any(candidate.glob("*.pt"))):
            return candidate
    return None


def load_feature_map(path: str | Path) -> torch.Tensor:
    return load_dense_feature(path).float()


def resize_render_to_gt(render_feature: torch.Tensor, gt_feature: torch.Tensor) -> torch.Tensor:
    if render_feature.shape[1:] == gt_feature.shape[1:]:
        return render_feature
    return F.interpolate(
        render_feature.unsqueeze(0).float(),
        size=tuple(gt_feature.shape[1:]),
        mode="bilinear",
        align_corners=True,
    ).squeeze(0)


def segment_features(
    features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    device: str = "cuda",
    chunk_pixels: int = 262144,
) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected feature map [C,H,W], got {tuple(features.shape)}")
    if text_features.ndim != 2:
        raise ValueError(f"Expected text features [K,C], got {tuple(text_features.shape)}")
    if features.shape[0] != text_features.shape[1]:
        raise ValueError(
            f"Feature dim mismatch: map has {features.shape[0]} channels, text has {text_features.shape[1]}."
        )
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    target_device = torch.device(device)
    c, h, w = features.shape
    flat = features.permute(1, 2, 0).reshape(-1, c).float()
    text = text_features.float()
    preds = []
    text = F.normalize(text.to(target_device), dim=1, eps=1e-6)
    chunk_pixels = max(1, int(chunk_pixels))
    with torch.no_grad():
        for start in range(0, flat.shape[0], chunk_pixels):
            chunk = F.normalize(flat[start : start + chunk_pixels].to(target_device), dim=1, eps=1e-6)
            preds.append((chunk @ text.T).argmax(dim=1).cpu())
    return torch.cat(preds, dim=0).reshape(h, w)


def calculate_accuracy(gt_pred: torch.Tensor, student_pred: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> float:
    gt_flat, student_flat = _valid_flatten(gt_pred, student_pred, valid_mask)
    if gt_flat.numel() == 0:
        return 0.0
    return float((gt_flat == student_flat).float().mean())


def calculate_miou(
    gt_pred: torch.Tensor,
    student_pred: torch.Tensor,
    num_classes: int,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, Dict[int, Dict[str, float]]]:
    gt_flat, student_flat = _valid_flatten(gt_pred, student_pred, valid_mask)
    if gt_flat.numel() == 0:
        return 0.0, {}
    combined = torch.cat([gt_flat, student_flat]).cpu().numpy()
    unique_labels, counts = np.unique(combined, return_counts=True)
    sorted_labels = unique_labels[np.argsort(-counts)]
    ious = []
    per_class: Dict[int, Dict[str, float]] = {}
    gt_np = gt_flat.cpu().numpy()
    student_np = student_flat.cpu().numpy()
    for label in sorted_labels[: int(num_classes)]:
        gt_mask = gt_np == label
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
    return float(np.mean(ious)) if ious else 0.0, per_class


def calculate_cosine_similarity(
    feat1: torch.Tensor,
    feat2: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    if feat1.shape != feat2.shape:
        raise ValueError(f"Feature shapes differ: {tuple(feat1.shape)} vs {tuple(feat2.shape)}")
    c = feat1.shape[0]
    f1 = feat1.reshape(c, -1).float()
    f2 = feat2.reshape(c, -1).float()
    if valid_mask is not None:
        valid = valid_mask.reshape(-1).bool().to(f1.device)
        f1 = f1[:, valid]
        f2 = f2[:, valid]
    if f1.numel() == 0:
        return 0.0, 0.0
    f1 = F.normalize(f1, dim=0, eps=1e-6)
    f2 = F.normalize(f2, dim=0, eps=1e-6)
    cos = (f1 * f2).sum(dim=0)
    return float(cos.mean()), float(cos.std()) if cos.numel() > 1 else 0.0


def summarize(values: Iterable[float]) -> Dict[str, float]:
    values = list(values)
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _valid_flatten(
    gt_pred: torch.Tensor,
    student_pred: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if gt_pred.shape != student_pred.shape:
        raise ValueError(f"Prediction shapes differ: {tuple(gt_pred.shape)} vs {tuple(student_pred.shape)}")
    gt_flat = gt_pred.reshape(-1).long()
    student_flat = student_pred.reshape(-1).long()
    if valid_mask is None:
        return gt_flat, student_flat
    valid = valid_mask.reshape(-1).bool().to(gt_flat.device)
    return gt_flat[valid], student_flat[valid]

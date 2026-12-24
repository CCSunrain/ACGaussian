#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


MODES = ("default", "s", "m", "l")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate LangSplat language_features incrementally. This follows "
            "LangSplat preprocess.py: SAM ViT-H multi-level masks + OpenCLIP "
            "ViT-B-16/laion2b_s34b_b88k mask-crop features."
        )
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--output", default=None, help="Defaults to <scene>/language_features.")
    parser.add_argument("--langsplat-root", default="../LangSplat")
    parser.add_argument("--sam-checkpoint", default="encoders/sam_encoder/checkpoints/sam_vit_h_4b8939.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    scene = Path(args.scene).expanduser().resolve()
    if not scene.is_dir():
        raise FileNotFoundError(f"Missing scene directory: {scene}")
    image_dir = resolve_image_dir(scene, args.images)
    output = Path(args.output).expanduser().resolve() if args.output else scene / "language_features"
    output.mkdir(parents=True, exist_ok=True)
    langsplat_root = Path(args.langsplat_root).expanduser().resolve()
    sam_checkpoint = resolve_repo_path(args.sam_checkpoint)

    if args.device.startswith("cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device.split(":", 1)[1] if ":" in args.device else "0"
    sys.path.insert(0, str(langsplat_root / "submodules" / "segment-anything-langsplat"))
    sys.path.insert(0, str(langsplat_root))

    import cv2  # type: ignore
    import torch
    import torch.nn.functional as F
    import preprocess as langsplat_preprocess  # type: ignore
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # type: ignore
    from tqdm import tqdm

    if not sam_checkpoint.exists():
        raise FileNotFoundError(f"Missing SAM checkpoint: {sam_checkpoint}")
    langsplat_preprocess.seed_everything(42)
    torch.set_default_dtype(torch.float32)
    langsplat_preprocess.mask_nms = vectorized_mask_nms

    langsplat_preprocess.model = langsplat_preprocess.OpenCLIPNetwork(langsplat_preprocess.OpenCLIPNetworkConfig)
    sam = sam_model_registry["vit_h"](checkpoint=str(sam_checkpoint)).to("cuda")
    langsplat_preprocess.mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.7,
        box_nms_thresh=0.7,
        stability_score_thresh=0.85,
        crop_n_layers=1,
        crop_n_points_downscale_factor=1,
        min_mask_region_area=100,
    )
    langsplat_preprocess.mask_generator.predictor.model.to("cuda")

    image_paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if args.end is not None:
        image_paths = image_paths[: args.end]
    image_paths = image_paths[max(0, int(args.start)) :]
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    try:
        for image_path in tqdm(image_paths, desc=f"LangSplat language_features: {scene.name}"):
            stem = image_path.stem
            out_s = output / f"{stem}_s.npy"
            out_f = output / f"{stem}_f.npy"
            if out_s.exists() and out_f.exists() and not args.force:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")
            image = resize_like_langsplat(image, args.resolution)
            tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()

            with torch.no_grad():
                try:
                    img_embed, seg_map = langsplat_preprocess._embed_clip_sam_tiles(
                        tensor.unsqueeze(0),
                        langsplat_preprocess.sam_encoder,
                    )
                    features, seg_layers = pack_langsplat_levels(img_embed, seg_map, image.shape[:2], F)
                except ValueError as exc:
                    if "need at least one array to stack" not in str(exc):
                        raise
                    print(f"Warning: SAM produced no masks for {image_path}; writing an empty language feature view.")
                    features, seg_layers = empty_langsplat_levels(image.shape[:2])
            np.save(out_s, seg_layers.numpy())
            np.save(out_f, features.numpy())
    finally:
        langsplat_preprocess.mask_generator.predictor.model.to("cpu")


def resolve_repo_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    root = Path(__file__).resolve().parents[1]
    return (root / candidate).resolve()


def resolve_image_dir(scene: Path, images: str) -> Path:
    image_dir = Path(images).expanduser()
    if not image_dir.is_absolute():
        image_dir = scene / image_dir
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")
    return image_dir


def resize_like_langsplat(image: np.ndarray, resolution: int) -> np.ndarray:
    import cv2  # type: ignore

    orig_w, orig_h = image.shape[1], image.shape[0]
    if resolution == -1:
        global_down = orig_h / 1080 if orig_h > 1080 else 1
    else:
        global_down = orig_w / resolution
    scale = float(global_down)
    return cv2.resize(image, (int(orig_w / scale), int(orig_h / scale)))


def pack_langsplat_levels(img_embed: dict, seg_map: dict, image_hw: tuple[int, int], F):
    import torch

    h, w = image_hw
    feature_chunks = []
    seg_layers = []
    offset = 0
    for mode in MODES:
        local_seg = seg_map.get(mode)
        local_features = img_embed.get(mode)
        if local_seg is None or local_features is None or len(local_features) == 0:
            seg_layers.append(torch.full((h, w), -1, dtype=torch.int32))
            continue
        local_seg = np.asarray(local_seg).astype(np.int64, copy=True)
        local_seg[local_seg != -1] += offset
        seg_layers.append(torch.from_numpy(local_seg.astype(np.int32, copy=False)))
        local_features = F.normalize(local_features.float(), dim=1, eps=1e-6).cpu().half()
        feature_chunks.append(local_features)
        offset += int(local_features.shape[0])
    if feature_chunks:
        features = torch.cat(feature_chunks, dim=0)
    else:
        features = torch.empty((0, 512), dtype=torch.float16)
    return features, torch.stack(seg_layers, dim=0)


def empty_langsplat_levels(image_hw: tuple[int, int]):
    import torch

    h, w = image_hw
    features = torch.empty((0, 512), dtype=torch.float16)
    seg_layers = torch.full((len(MODES), h, w), -1, dtype=torch.int32)
    return features, seg_layers


def vectorized_mask_nms(
    masks,
    scores,
    iou_thr: float = 0.7,
    score_thr: float = 0.1,
    inner_thr: float = 0.2,
    **_: Any,
):
    import torch

    scores, idx = scores.sort(0, descending=True)
    if scores.ndim > 1:
        scores_flat = scores.reshape(-1)
    else:
        scores_flat = scores
    num_masks = int(idx.shape[0])
    if num_masks == 0:
        return idx
    masks_ord = masks[idx.view(-1)].reshape(num_masks, -1).bool()
    masks_float = masks_ord.float()
    masks_area = masks_float.sum(dim=1).clamp_min(1.0)
    inter = masks_float @ masks_float.t()
    union = (masks_area[:, None] + masks_area[None, :] - inter).clamp_min(1.0)
    iou_matrix = inter / union

    inter_over_i = inter / masks_area[:, None]
    inter_over_j = inter / masks_area[None, :]
    inner_iou_matrix = torch.zeros_like(iou_matrix)
    case_a = (inter_over_i < 0.5) & (inter_over_j >= 0.85)
    case_b = (inter_over_i >= 0.85) & (inter_over_j < 0.5)
    inner_value = 1.0 - inter_over_j * inter_over_i
    inner_iou_matrix = torch.where(case_a | case_b, inner_value, inner_iou_matrix)

    upper = torch.triu(torch.ones_like(iou_matrix, dtype=torch.bool), diagonal=1)
    lower = torch.tril(torch.ones_like(iou_matrix, dtype=torch.bool), diagonal=1)
    iou_max = torch.where(upper, iou_matrix, torch.zeros_like(iou_matrix)).max(dim=0).values
    inner_iou_max_u = torch.where(upper, inner_iou_matrix, torch.zeros_like(inner_iou_matrix)).max(dim=0).values
    inner_iou_max_l = torch.where(lower, inner_iou_matrix, torch.zeros_like(inner_iou_matrix)).max(dim=0).values

    keep = iou_max <= iou_thr
    keep_conf = scores_flat > score_thr
    keep_inner_u = inner_iou_max_u <= 1 - inner_thr
    keep_inner_l = inner_iou_max_l <= 1 - inner_thr
    if keep_conf.sum() == 0:
        keep_conf[scores_flat.topk(min(3, num_masks)).indices] = True
    if keep_inner_u.sum() == 0:
        keep_inner_u[scores_flat.topk(min(3, num_masks)).indices] = True
    if keep_inner_l.sum() == 0:
        keep_inner_l[scores_flat.topk(min(3, num_masks)).indices] = True
    return idx[keep & keep_conf & keep_inner_u & keep_inner_l]


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.io.teacher_cache import load_dense_feature, resolve_feature_path


def main():
    parser = argparse.ArgumentParser(description="Build per-mask teacher cache from SAM masks and dense feature maps.")
    parser.add_argument("--masks-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--normalize", action="store_true", default=True)
    args = parser.parse_args()

    masks_dir = Path(args.masks_dir)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    mask_files = sorted(masks_dir.glob("*.npz"))
    if not mask_files:
        raise FileNotFoundError(f"No .npz mask files found in {masks_dir}")

    for mask_path in tqdm(mask_files, desc="Building teacher cache"):
        data = np.load(mask_path, allow_pickle=True)
        masks = data["masks"].astype(bool)
        if masks.ndim == 3 and masks.shape[0] > 32 and masks.shape[-1] <= 512:
            masks = np.moveaxis(masks, -1, 0)
        feature_path = resolve_feature_path(args.feature_dir, mask_path.stem.replace("_masks", ""))
        if feature_path is None:
            raise FileNotFoundError(f"Missing dense feature for {mask_path.stem} in {args.feature_dir}")
        fmap = load_dense_feature(feature_path)
        if tuple(fmap.shape[-2:]) != tuple(masks.shape[-2:]):
            fmap = F.interpolate(fmap[None], size=masks.shape[-2:], mode="bilinear", align_corners=False)[0]
        flat = fmap.reshape(fmap.shape[0], -1).t()
        features = []
        for mask in masks:
            mask_flat = torch.from_numpy(mask.reshape(-1))
            if mask_flat.any():
                feat = flat[mask_flat].mean(dim=0)
            else:
                feat = torch.zeros((fmap.shape[0],), dtype=torch.float32)
            if args.normalize:
                feat = F.normalize(feat[None], dim=1, eps=1e-6)[0]
            features.append(feat)
        scores = data["scores"] if "scores" in data else np.ones((masks.shape[0],), dtype=np.float32)
        np.savez_compressed(output / f"{mask_path.stem.replace('_masks', '')}.npz", masks=masks, features=torch.stack(features).numpy(), scores=scores)


if __name__ == "__main__":
    main()


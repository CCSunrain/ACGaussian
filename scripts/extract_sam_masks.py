#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Extract SAM masks into ACGaussian cache format.")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-type", default="vit_h")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--points-per-side", type=int, default=32)
    args = parser.parse_args()

    try:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    except ImportError as exc:
        raise ImportError("Install segment-anything to use this script.") from exc

    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    sam.to(device=args.device)
    generator = SamAutomaticMaskGenerator(sam, points_per_side=args.points_per_side)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        path for path in Path(args.images_dir).iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    for path in tqdm(image_paths, desc="Extracting SAM masks"):
        image = np.asarray(Image.open(path).convert("RGB"))
        masks_info = generator.generate(image)
        masks = np.stack([item["segmentation"] for item in masks_info], axis=0).astype(bool) if masks_info else np.zeros((0, image.shape[0], image.shape[1]), dtype=bool)
        scores = np.asarray([item.get("predicted_iou", 1.0) * item.get("stability_score", 1.0) for item in masks_info], dtype=np.float32)
        boxes = np.asarray([item.get("bbox", [0, 0, 0, 0]) for item in masks_info], dtype=np.float32)
        np.savez_compressed(output / f"{path.stem}.npz", masks=masks, scores=scores, boxes=boxes)


if __name__ == "__main__":
    main()

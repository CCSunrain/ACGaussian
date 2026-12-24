#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_SCENES = ("office_desk", "room", "snacks", "sofa")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
MASK_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert 3D-OVS raster masks in segmentations/<view>/<class>.png into the JSON label format "
            "used by scripts/experiments/lerf_ovs/eval_langsplat.py."
        )
    )
    parser.add_argument("--data-root", default="datasets/3D Open-vocabulary Segmentation datasets")
    parser.add_argument("--scenes", default=",".join(DEFAULT_SCENES))
    parser.add_argument("--output-root", default="output/3d_ovs/labels")
    parser.add_argument("--summary", default="output/3d_ovs/label_conversion_report.json")
    parser.add_argument("--copy-masks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    data_root = resolve(repo_root, args.data_root)
    output_root = resolve(repo_root, args.output_root)
    summary_path = resolve(repo_root, args.summary)
    scenes = [scene.strip() for scene in args.scenes.split(",") if scene.strip()]
    reports = [convert_scene(data_root / scene, output_root / scene, copy_masks=args.copy_masks, force=args.force) for scene in scenes]
    payload = {
        "format": "ovs3d_lerf_label_conversion_v1",
        "data_root": str(data_root),
        "output_root": str(output_root),
        "scenes": reports,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": str(summary_path), "converted_views": sum(item["converted_views"] for item in reports)}, indent=2))


def convert_scene(scene: Path, output_dir: Path, *, copy_masks: bool, force: bool) -> dict[str, Any]:
    segmentation_dir = scene / "segmentations"
    image_dir = scene / "images"
    class_labels = read_classes(segmentation_dir / "classes.txt")
    class_keys = {label.casefold(): label for label in class_labels}
    mask_files = sorted(
        path
        for path in segmentation_dir.rglob("*")
        if path.is_file() and path.name != "classes.txt" and path.suffix.casefold() in MASK_SUFFIXES
    )
    by_view: dict[str, list[Path]] = {}
    for mask in mask_files:
        by_view.setdefault(mask.parent.name, []).append(mask)

    output_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    skipped = []
    unknown_categories = set()
    for view_name, masks in sorted(by_view.items()):
        image = find_image(image_dir, view_name)
        if image is None:
            skipped.append({"view": view_name, "reason": "missing_rgb_image"})
            continue
        label_path = output_dir / f"{Path(image).stem}.json"
        if label_path.exists() and not force:
            converted += 1
            continue
        width, height = Image.open(image).size
        objects = []
        for mask in masks:
            category = mask.stem.strip()
            canonical = class_keys.get(category.casefold(), category)
            if category.casefold() not in class_keys:
                unknown_categories.add(category)
            binary = load_binary_mask(mask)
            if not binary.any():
                skipped.append({"view": view_name, "mask": str(mask), "reason": "empty_mask"})
                continue
            bbox = mask_bbox(binary)
            mask_path = mask
            if copy_masks:
                mask_output = output_dir / "masks" / view_name / mask.name
                mask_output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(mask, mask_output)
                mask_path = mask_output.relative_to(output_dir)
            objects.append(
                {
                    "category": canonical,
                    "bbox": bbox,
                    "mask_path": str(mask_path),
                    "source_mask": str(mask),
                }
            )
        payload = {
            "info": {"name": image.name, "width": int(width), "height": int(height)},
            "objects": objects,
            "source": {"dataset": "3D-OVS", "scene": scene.name, "view": view_name},
        }
        label_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        converted += 1

    return {
        "scene": scene.name,
        "class_count": len(class_labels),
        "mask_count": len(mask_files),
        "mask_views": sorted(by_view),
        "converted_views": converted,
        "output_dir": str(output_dir),
        "unknown_categories": sorted(unknown_categories),
        "skipped": skipped,
    }


def read_classes(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_image(image_dir: Path, view_name: str) -> Path | None:
    for suffix in IMAGE_SUFFIXES:
        candidate = image_dir / f"{view_name}{suffix}"
        if candidate.exists():
            return candidate
    view_key = view_name.casefold()
    for image in sorted(image_dir.iterdir()) if image_dir.is_dir() else []:
        if image.is_file() and image.suffix in IMAGE_SUFFIXES and image.stem.casefold() == view_key:
            return image
    return None


def load_binary_mask(path: Path) -> np.ndarray:
    image = Image.open(path)
    if image.mode == "RGBA":
        mask = image.getchannel("A")
    else:
        mask = image.convert("L")
    return np.asarray(mask, dtype=np.uint8) > 0


def mask_bbox(mask: np.ndarray) -> list[float]:
    yy, xx = np.nonzero(mask)
    return [float(xx.min()), float(yy.min()), float(xx.max()), float(yy.max())]


def resolve(repo_root: Path, path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (repo_root / candidate).resolve()


if __name__ == "__main__":
    main()

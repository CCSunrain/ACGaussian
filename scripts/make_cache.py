#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def run(command, *, cwd: Path | None = None, env: dict[str, str] | None = None, dry_run: bool = False) -> None:
    printable = " ".join(str(part) for part in command)
    prefix = f"(cd {cwd} &&) " if cwd else ""
    print(f"Running: {prefix}{printable}")
    if not dry_run:
        subprocess.run([str(part) for part in command], cwd=str(cwd) if cwd else None, env=env, check=True)


def has_images(path: Path) -> bool:
    return path.is_dir() and any(item.suffix in IMAGE_SUFFIXES for item in path.iterdir() if item.is_file())


def has_npz(path: Path) -> bool:
    return path.is_dir() and any(path.glob("*.npz"))


def has_lseg_features(path: Path) -> bool:
    return path.is_dir() and (any(path.glob("*_fmap_CxHxW.pt")) or any(path.glob("*.pt")))


def teacher_cache_ready(path: Path, require_features: bool) -> bool:
    if not has_npz(path):
        return False
    if not require_features:
        return True
    for npz_path in sorted(path.glob("*.npz"))[:8]:
        with np.load(npz_path, allow_pickle=True) as data:
            if "masks" in data and "features" in data:
                return True
    return False


def copy_masks_only(mask_dir: Path, output_dir: Path, *, force: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for path in output_dir.glob("*.npz"):
            path.unlink()
    for path in sorted(mask_dir.glob("*.npz")):
        shutil.copy2(path, output_dir / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build scene-local teacher_cache from encoders.")
    parser.add_argument("--scene", required=True, help="Scene root. Defaults read images from scene/images and write scene/teacher_cache.")
    parser.add_argument("--images", default="images", help="Image folder relative to --scene, or an absolute image folder.")
    parser.add_argument("--output", default=None, help="Teacher cache root. Default: <scene>/teacher_cache.")
    parser.add_argument("--work-dir", default=None, help="Intermediate directory. Default: <teacher_cache>/_work.")
    parser.add_argument("--python", default=sys.executable, help="Python executable used for subprocesses.")
    parser.add_argument("--force", action="store_true", help="Regenerate existing masks/features/final cache.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")

    parser.add_argument("--masks-dir", default=None, help="Use an existing SAM mask directory instead of extracting masks.")
    parser.add_argument("--masks-only", action="store_true", help="Only create teacher_cache/masks with masks and scores, without LSeg features.")
    parser.add_argument("--sam-checkpoint", default=None, help="SAM checkpoint path. Required when --masks-dir is not provided.")
    parser.add_argument("--sam-model-type", default="vit_h", help="SAM model type: vit_h, vit_l, or vit_b.")
    parser.add_argument("--sam-points-per-side", type=int, default=32)
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--feature-dir", default=None, help="Use an existing dense feature directory instead of running LSeg.")
    parser.add_argument("--lseg-checkpoint", default=None, help="LSeg checkpoint. Default: encoders/lseg_encoder/demo_e200.ckpt.")
    parser.add_argument("--lseg-workers", type=int, default=8)
    parser.add_argument("--lseg-resize-max", type=float, default=1.25)
    parser.add_argument("--lseg-no-cuda", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scene = Path(args.scene).expanduser().resolve()
    images = Path(args.images).expanduser()
    images_dir = images if images.is_absolute() else scene / images
    if not has_images(images_dir):
        raise FileNotFoundError(f"No images found in {images_dir}")

    output = Path(args.output).expanduser().resolve() if args.output else scene / "teacher_cache"
    if output.name == "masks":
        teacher_root = output.parent
        teacher_masks = output
    else:
        teacher_root = output
        teacher_masks = teacher_root / "masks"
    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else teacher_root / "_work"
    sam_masks = Path(args.masks_dir).expanduser().resolve() if args.masks_dir else work_dir / "sam_masks"
    lseg_features = Path(args.feature_dir).expanduser().resolve() if args.feature_dir else work_dir / "lseg_features"
    lseg_checkpoint = Path(args.lseg_checkpoint).expanduser().resolve() if args.lseg_checkpoint else root / "encoders" / "lseg_encoder" / "demo_e200.ckpt"

    teacher_root.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    if teacher_cache_ready(teacher_masks, require_features=not args.masks_only) and not args.force:
        print(f"Teacher cache already exists: {teacher_masks}")
        return

    if args.masks_dir:
        if not has_npz(sam_masks):
            raise FileNotFoundError(f"No .npz masks found in {sam_masks}")
        print(f"Using existing masks: {sam_masks}")
    elif has_npz(sam_masks) and not args.force:
        print(f"Reusing existing SAM masks: {sam_masks}")
    else:
        if not args.sam_checkpoint:
            raise ValueError("--sam-checkpoint is required when --masks-dir is not provided.")
        env = os.environ.copy()
        sam_python_path = str(root / "encoders" / "sam_encoder")
        env["PYTHONPATH"] = sam_python_path + os.pathsep + env.get("PYTHONPATH", "")
        run(
            [
                args.python,
                root / "scripts" / "extract_sam_masks.py",
                "--images-dir",
                images_dir,
                "--output",
                sam_masks,
                "--checkpoint",
                Path(args.sam_checkpoint).expanduser().resolve(),
                "--model-type",
                args.sam_model_type,
                "--device",
                args.device,
                "--points-per-side",
                args.sam_points_per_side,
            ],
            env=env,
            dry_run=args.dry_run,
        )

    if args.masks_only:
        print(f"Writing mask-only teacher cache: {teacher_masks}")
        if not args.dry_run:
            copy_masks_only(sam_masks, teacher_masks, force=args.force)
        return

    if args.feature_dir:
        if not has_lseg_features(lseg_features):
            raise FileNotFoundError(f"No LSeg feature .pt files found in {lseg_features}")
        print(f"Using existing dense features: {lseg_features}")
    elif has_lseg_features(lseg_features) and not args.force:
        print(f"Reusing existing LSeg features: {lseg_features}")
    else:
        if not lseg_checkpoint.exists():
            raise FileNotFoundError(f"Missing LSeg checkpoint: {lseg_checkpoint}")
        lseg_command = [
            args.python,
            "encode_images.py",
            "--weights",
            lseg_checkpoint,
            "--test-rgb-dir",
            images_dir,
            "--outdir",
            lseg_features,
            "--workers",
            args.lseg_workers,
            "--resize-max",
            args.lseg_resize_max,
        ]
        if args.lseg_no_cuda:
            lseg_command.append("--no-cuda")
        run(lseg_command, cwd=root / "encoders" / "lseg_encoder", dry_run=args.dry_run)

    run(
        [
            args.python,
            root / "scripts" / "build_teacher_cache.py",
            "--masks-dir",
            sam_masks,
            "--feature-dir",
            lseg_features,
            "--output",
            teacher_masks,
        ],
        dry_run=args.dry_run,
    )

    print(f"Teacher cache written to: {teacher_root}")
    print(f"Final mask-feature files: {teacher_masks}")


if __name__ == "__main__":
    main()

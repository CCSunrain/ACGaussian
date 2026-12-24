#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare strict LangSplat/CF3 SAM+CLIP dense features. The input is "
            "LangSplat language_features/*_s.npy and *_f.npy; the output is a "
            "C×H×W dense feature directory plus a matching per-mask teacher cache."
        )
    )
    parser.add_argument("--scene", required=True, help="LERF scene root.")
    parser.add_argument("--language-features", default=None, help="Defaults to <scene>/language_features.")
    parser.add_argument("--output-feature-dir", default=None, help="Defaults to <scene>/langsplat_features.")
    parser.add_argument("--teacher-cache-output", default=None, help="Defaults to <scene>/teacher_cache.")
    parser.add_argument("--sam-level", type=int, default=3, choices=[0, 1, 2, 3])
    parser.add_argument("--generate-missing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--langsplat-root", default="../LangSplat")
    parser.add_argument("--sam-checkpoint", default="encoders/sam_encoder/checkpoints/sam_vit_h_4b8939.pth")
    parser.add_argument("--device", default="cuda:0", help="Used through CUDA_VISIBLE_DEVICES for LangSplat preprocess.")
    parser.add_argument(
        "--official-preprocess",
        action="store_true",
        help="Call LangSplat preprocess.py directly. By default ACGaussian uses an equivalent incremental generator.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    scene = Path(args.scene).expanduser().resolve()
    if not scene.is_dir():
        raise FileNotFoundError(f"Missing scene directory: {scene}")
    language_features = Path(args.language_features).expanduser().resolve() if args.language_features else scene / "language_features"
    output_feature_dir = (
        Path(args.output_feature_dir).expanduser().resolve() if args.output_feature_dir else scene / "langsplat_features"
    )
    teacher_cache = (
        Path(args.teacher_cache_output).expanduser().resolve()
        if args.teacher_cache_output
        else scene / "teacher_cache"
    )
    sam_checkpoint = resolve_path(args.sam_checkpoint)
    langsplat_root = Path(args.langsplat_root).expanduser().resolve()

    if not language_features_ready(language_features, scene):
        if not args.generate_missing:
            raise FileNotFoundError(
                f"Missing LangSplat language_features in {language_features}. "
                "Run LangSplat preprocess.py first or pass --generate-missing."
            )
        run_langsplat_preprocess(
            repo_root=Path(__file__).resolve().parents[1],
            scene=scene,
            language_features=language_features,
            langsplat_root=langsplat_root,
            sam_checkpoint=sam_checkpoint,
            device=args.device,
            official=bool(args.official_preprocess),
        )
    if not language_features_ready(language_features, scene):
        raise RuntimeError(f"LangSplat preprocess did not produce *_s.npy/*_f.npy files in {language_features}")

    converted = convert_language_features(
        language_features=language_features,
        output_feature_dir=output_feature_dir,
        teacher_cache=teacher_cache,
        sam_level=int(args.sam_level),
        force=bool(args.force),
    )
    metadata = {
        "format": "acgaussian_langsplat_dense_features_v1",
        "scene": str(scene),
        "language_features": str(language_features),
        "output_feature_dir": str(output_feature_dir),
        "teacher_cache": str(teacher_cache),
        "sam_level": int(args.sam_level),
        "feature_dim": converted["feature_dim"],
        "views": converted["views"],
        "total_masks": converted["total_masks"],
        "source": {
            "kind": "langsplat_language_features",
            "langsplat_root": str(langsplat_root),
            "sam_checkpoint": str(sam_checkpoint),
        },
    }
    output_feature_dir.mkdir(parents=True, exist_ok=True)
    (output_feature_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    teacher_cache.mkdir(parents=True, exist_ok=True)
    (teacher_cache / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def resolve_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    root = Path(__file__).resolve().parents[1]
    return (root / candidate).resolve()


def language_features_ready(path: Path, scene: Path | None = None) -> bool:
    if not path.is_dir() or not any(path.glob("*_s.npy")) or not any(path.glob("*_f.npy")):
        return False
    if scene is None:
        return True
    image_dir = scene / "images"
    if not image_dir.is_dir():
        return True
    image_stems = {
        image.stem
        for image in image_dir.iterdir()
        if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    if not image_stems:
        return True
    return all((path / f"{stem}_s.npy").exists() and (path / f"{stem}_f.npy").exists() for stem in image_stems)


def run_langsplat_preprocess(
    *,
    repo_root: Path,
    scene: Path,
    language_features: Path,
    langsplat_root: Path,
    sam_checkpoint: Path,
    device: str,
    official: bool,
) -> None:
    preprocess = langsplat_root / "preprocess.py" if official else repo_root / "scripts/generate_langsplat_language_features.py"
    segment_anything = langsplat_root / "submodules" / "segment-anything-langsplat"
    if not preprocess.exists():
        raise FileNotFoundError(f"Missing language feature generator: {preprocess}")
    if not segment_anything.is_dir():
        raise FileNotFoundError(
            f"Missing LangSplat segment-anything-langsplat submodule: {segment_anything}. "
            "Run `git submodule update --init --recursive` in the LangSplat repo."
        )
    if not sam_checkpoint.exists():
        raise FileNotFoundError(f"Missing SAM checkpoint: {sam_checkpoint}")

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{segment_anything}:{langsplat_root}:{env.get('PYTHONPATH', '')}"
    visible_device = cuda_visible_device(device)
    if visible_device is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible_device
    command: list[Any] = [
        sys.executable,
        str(preprocess),
    ]
    if official:
        command.extend(["--dataset_path", str(scene), "--sam_ckpt_path", str(sam_checkpoint)])
    else:
        command.extend(
            [
                "--scene",
                str(scene),
                "--output",
                str(language_features),
                "--langsplat-root",
                str(langsplat_root),
                "--sam-checkpoint",
                str(sam_checkpoint),
                "--device",
                device,
            ]
        )
    print("Running LangSplat preprocess:")
    print(" ".join(str(item) for item in command))
    subprocess.run(command, cwd=str(langsplat_root), env=env, check=True)
    if language_features != scene / "language_features":
        raise ValueError("LangSplat preprocess writes to <scene>/language_features; use that path for strict features.")


def cuda_visible_device(device: str) -> str | None:
    if not device.startswith("cuda"):
        return None
    if ":" not in device:
        return "0"
    return device.split(":", 1)[1]


def convert_language_features(
    *,
    language_features: Path,
    output_feature_dir: Path,
    teacher_cache: Path,
    sam_level: int,
    force: bool,
) -> dict[str, int]:
    output_feature_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = teacher_cache / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    s_files = sorted(language_features.glob("*_s.npy"))
    if not s_files:
        raise FileNotFoundError(f"No *_s.npy files found in {language_features}")

    feature_dim: int | None = None
    total_masks = 0
    converted_views = 0
    for s_file in tqdm(s_files, desc="Converting LangSplat SAM level"):
        f_file = s_file.with_name(s_file.name.replace("_s.npy", "_f.npy"))
        if not f_file.exists():
            raise FileNotFoundError(f"Missing matching feature table for {s_file}: {f_file}")
        stem = s_file.name[: -len("_s.npy")]
        out_feature = output_feature_dir / f"{stem}_fmap_CxHxW.pt"
        out_mask = mask_dir / f"{stem}.npz"
        feature_table = np.load(f_file)
        if feature_table.ndim != 2:
            raise ValueError(f"Expected feature table [M,D], got {feature_table.shape} from {f_file}")
        if feature_dim is None:
            feature_dim = int(feature_table.shape[1])
        elif int(feature_table.shape[1]) != feature_dim:
            raise ValueError(f"Feature dim changed from {feature_dim} to {feature_table.shape[1]} at {f_file}")
        if out_feature.exists() and out_mask.exists() and not force:
            with np.load(out_mask) as data:
                total_masks += int(data["masks"].shape[0])
            converted_views += 1
            continue

        seg_map = np.load(s_file)
        if seg_map.ndim != 3 or seg_map.shape[0] <= sam_level:
            raise ValueError(f"Expected segmentation map [4,H,W], got {seg_map.shape} from {s_file}")

        level_seg = np.asarray(seg_map[sam_level]).astype(np.int64, copy=False)
        dense = dense_from_level(level_seg, feature_table)
        torch.save(dense.half().cpu(), out_feature)

        present = np.unique(level_seg[level_seg >= 0])
        if feature_table.shape[0] == 0:
            present = np.asarray([], dtype=np.int64)
        masks = np.stack([(level_seg == int(mask_id)) for mask_id in present], axis=0) if present.size else np.zeros((0, *level_seg.shape), dtype=bool)
        proposal_features = torch.from_numpy(feature_table[present]).float() if present.size else torch.empty((0, feature_table.shape[1]), dtype=torch.float32)
        proposal_features = F.normalize(proposal_features, dim=1, eps=1e-6)
        np.savez_compressed(
            out_mask,
            masks=masks.astype(bool),
            features=proposal_features.numpy().astype("float32"),
            scores=np.ones((masks.shape[0],), dtype=np.float32),
            lang_splat_ids=present.astype(np.int64),
            sam_level=np.asarray(sam_level, dtype=np.int64),
        )
        total_masks += int(masks.shape[0])
        converted_views += 1

    return {"feature_dim": int(feature_dim or 0), "views": converted_views, "total_masks": total_masks}


def dense_from_level(level_seg: np.ndarray, feature_table: np.ndarray) -> torch.Tensor:
    if feature_table.shape[0] == 0:
        return torch.zeros((int(feature_table.shape[1]), *level_seg.shape), dtype=torch.float32)
    safe_seg = level_seg.copy()
    safe_seg[safe_seg < 0] = 0
    dense_hwc = feature_table[safe_seg]
    valid = level_seg >= 0
    dense_hwc[~valid] = 0.0
    dense = torch.from_numpy(dense_hwc).permute(2, 0, 1).contiguous().float()
    dense = F.normalize(dense, dim=0, eps=1e-6)
    dense[:, ~torch.from_numpy(valid)] = 0.0
    return dense


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.association.rasterizer_alpha import (
    RasterizerAlphaConfig,
    _cloud_tensors,
    _import_rasterizer,
    _render_mask_contribution,
)
from src.io.cameras import load_scene_cameras
from src.io.gaussian import GaussianCloud
from src.io.source_features import save_source_feature_payload
from src.metrics.feature_eval import find_default_gt_feature_dir, load_feature_map, resolve_dense_feature


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lift dense 2D teacher feature maps to per-Gaussian features with true alpha-contribution weights."
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gaussians", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--teacher-cache", default=None)
    parser.add_argument("--images", default="images")
    parser.add_argument("--fcgs-root", default=None)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--feature-chunk-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scale-modifier", type=float, default=1.0)
    parser.add_argument("--znear", type=float, default=0.01)
    parser.add_argument("--zfar", type=float, default=100.0)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--save-float32", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)

    scene = Path(args.scene)
    teacher_cache = Path(args.teacher_cache) if args.teacher_cache else scene / "teacher_cache"
    feature_dir = Path(args.feature_dir) if args.feature_dir else find_default_gt_feature_dir(scene, teacher_cache)
    if feature_dir is None:
        raise FileNotFoundError("No dense feature directory found. Pass --feature-dir explicitly.")

    cloud = GaussianCloud.load_ply(args.gaussians)
    cameras = load_scene_cameras(scene, images=args.images, fcgs_root=args.fcgs_root)
    if args.max_views is not None:
        cameras = cameras[: args.max_views]
    if not cameras:
        raise ValueError("No cameras were loaded.")

    raster_module = _import_rasterizer(args.fcgs_root)
    raster_config = RasterizerAlphaConfig(
        device=str(device),
        scale_modifier=float(args.scale_modifier),
        znear=float(args.znear),
        zfar=float(args.zfar),
        debug=bool(args.debug),
    )
    tensors = _cloud_tensors(cloud, str(device))

    feature_dim = None
    feature_sum = None
    weight_sum = torch.zeros((cloud.num_points,), dtype=torch.float32, device=device)
    used_views = []
    skipped_views = []
    feature_chunk_size = max(1, int(args.feature_chunk_size))

    for camera in tqdm(cameras, desc="Lifting dense features"):
        feature_path = resolve_dense_feature(feature_dir, camera.name)
        if feature_path is None:
            skipped_views.append(camera.name)
            continue
        fmap = load_feature_map(feature_path).float()
        if fmap.shape[-2:] != (camera.height, camera.width):
            fmap = F.interpolate(
                fmap[None],
                size=(camera.height, camera.width),
                mode="bilinear",
                align_corners=True,
            )[0]
        fmap_norm = fmap.square().sum(dim=0, keepdim=True).clamp_min(1e-12).sqrt()
        if feature_dim is None:
            feature_dim = int(fmap.shape[0])
            feature_sum = torch.zeros((cloud.num_points, feature_dim), dtype=torch.float32, device=device)
        elif int(fmap.shape[0]) != feature_dim:
            raise ValueError(f"Feature dim changed from {feature_dim} to {fmap.shape[0]} at {feature_path}")

        view_visibility = None
        for start in range(0, feature_dim, feature_chunk_size):
            end = min(feature_dim, start + feature_chunk_size)
            chunk = (fmap[start:end] / fmap_norm).to(device).contiguous()
            boundary = torch.zeros_like(chunk)
            mass, visibility_mass, _ = _render_mask_contribution(
                raster_module,
                camera,
                tensors,
                chunk,
                boundary,
                raster_config,
            )
            feature_sum[:, start:end] += mass
            if view_visibility is None:
                view_visibility = visibility_mass
        if view_visibility is not None:
            weight_sum += view_visibility
            used_views.append(camera.name)

    if feature_sum is None or feature_dim is None:
        raise RuntimeError(f"No dense feature maps were lifted from {feature_dir}")

    features = feature_sum / weight_sum.clamp_min(1e-8)[:, None]
    features = F.normalize(features, dim=1, eps=1e-6)
    valid = weight_sum > 1e-8
    features[~valid] = 0.0

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_source_feature_payload(
        output,
        features=features.detach().cpu().float(),
        weight_sum=weight_sum.detach().cpu().float(),
        valid=valid.detach().cpu(),
        source={
            "kind": "alpha_lifted_dense_teacher",
            "scene": str(scene.expanduser().resolve()),
            "gaussians": str(Path(args.gaussians).expanduser().resolve()),
            "feature_dir": str(feature_dir.expanduser().resolve()),
            "used_views": used_views,
            "skipped_views": skipped_views,
        },
        normalize=False,
        save_float32=bool(args.save_float32),
    )
    meta = {
        "output": str(output.expanduser().resolve()),
        "num_gaussians": int(cloud.num_points),
        "feature_dim": int(feature_dim),
        "used_views": len(used_views),
        "skipped_views": len(skipped_views),
        "valid_gaussians": int(valid.sum().item()),
        "mean_weight": float(weight_sum[valid].mean().item()) if valid.any() else 0.0,
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved dense Gaussian features to {output}")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse

from src.association.evidence import build_evidence, save_evidence
from src.io.cameras import load_scene_cameras
from src.io.gaussian import GaussianCloud


def main():
    parser = argparse.ArgumentParser(description="Build Gaussian-mask evidence from a pretrained 3DGS geometry initialization.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gaussians", required=True)
    parser.add_argument("--teacher-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--fcgs-root", default=None)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--mask-dilate", type=int, default=1)
    parser.add_argument("--min-evidence", type=float, default=0.0)
    parser.add_argument("--backend", choices=["auto", "center", "rasterizer"], default="auto")
    parser.add_argument("--min-radius-px", type=float, default=1.0)
    parser.add_argument("--max-radius-px", type=float, default=32.0)
    parser.add_argument("--radius-scale", type=float, default=1.0)
    parser.add_argument("--support-sigma", type=float, default=3.0)
    parser.add_argument("--sample-stride", type=int, default=1)
    parser.add_argument("--alpha-scale", type=float, default=1.0)
    parser.add_argument("--alpha-clip", type=float, default=0.95)
    parser.add_argument("--rasterizer-chunk-size", type=int, default=256)
    parser.add_argument("--rasterizer-mask-chunk-size", type=int, default=0)
    parser.add_argument("--rasterizer-device", default="cuda")
    args = parser.parse_args()

    cloud = GaussianCloud.load_ply(args.gaussians)
    cameras = load_scene_cameras(args.scene, images=args.images, fcgs_root=args.fcgs_root)
    evidence = build_evidence(
        cloud,
        cameras,
        args.teacher_cache,
        backend=args.backend,
        chunk_size=args.chunk_size,
        mask_dilate=args.mask_dilate,
        min_evidence=args.min_evidence,
        min_radius_px=args.min_radius_px,
        max_radius_px=args.max_radius_px,
        radius_scale=args.radius_scale,
        support_sigma=args.support_sigma,
        sample_stride=args.sample_stride,
        alpha_scale=args.alpha_scale,
        alpha_clip=args.alpha_clip,
        rasterizer_chunk_size=args.rasterizer_chunk_size,
        rasterizer_mask_chunk_size=args.rasterizer_mask_chunk_size,
        rasterizer_device=args.rasterizer_device,
        fcgs_root=args.fcgs_root,
    )
    save_evidence(evidence, args.output)
    print(f"Saved evidence with {evidence['rows'].numel()} edges to {args.output}")


if __name__ == "__main__":
    main()

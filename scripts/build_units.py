#!/usr/bin/env python3
from __future__ import annotations

import argparse

from src.association.evidence import load_evidence
from src.io.gaussian import GaussianCloud
from src.supergaussian.clustering import build_units, save_units


def main():
    parser = argparse.ArgumentParser(description="Build object/Super-Gaussian units from evidence.")
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature-cosine-threshold", type=float, default=0.94)
    parser.add_argument("--support-iou-threshold", type=float, default=0.02)
    parser.add_argument("--min-unit-size", type=int, default=20)
    parser.add_argument("--max-feature-pairs", type=int, default=4000)
    parser.add_argument("--feature-knn", type=int, default=48)
    parser.add_argument("--feature-block-size", type=int, default=512)
    parser.add_argument("--merge-same-view", action="store_true")
    parser.add_argument("--centroid-distance-scale", type=float, default=0.60)
    parser.add_argument("--centroid-distance-bias", type=float, default=0.03)
    parser.add_argument("--min-radius-ratio", type=float, default=0.10)
    parser.add_argument("--max-unit-proposals", type=int, default=128)
    parser.add_argument("--gaussians", default=None)
    parser.add_argument("--neighbor-k", type=int, default=0)
    parser.add_argument("--neighbor-window", type=int, default=32)
    parser.add_argument("--neighbor-max-points", type=int, default=0)
    parser.add_argument("--neighbor-device", default="auto")
    parser.add_argument("--neighbor-block-size", type=int, default=65536)
    args = parser.parse_args()

    evidence = load_evidence(args.evidence)
    xyz = GaussianCloud.load_ply(args.gaussians).xyz if args.gaussians else None
    units = build_units(
        evidence,
        feature_cosine_threshold=args.feature_cosine_threshold,
        support_iou_threshold=args.support_iou_threshold,
        min_unit_size=args.min_unit_size,
        max_feature_pairs=args.max_feature_pairs,
        feature_knn=args.feature_knn,
        feature_block_size=args.feature_block_size,
        merge_same_view=args.merge_same_view,
        centroid_distance_scale=args.centroid_distance_scale,
        centroid_distance_bias=args.centroid_distance_bias,
        min_radius_ratio=args.min_radius_ratio,
        max_unit_proposals=args.max_unit_proposals,
        xyz=xyz,
        neighbor_k=args.neighbor_k,
        neighbor_window=args.neighbor_window,
        neighbor_max_points=args.neighbor_max_points,
        neighbor_device=args.neighbor_device,
        neighbor_block_size=args.neighbor_block_size,
    )
    save_units(units, args.output)
    print(f"Saved {units['num_units']} units to {args.output}")


if __name__ == "__main__":
    main()

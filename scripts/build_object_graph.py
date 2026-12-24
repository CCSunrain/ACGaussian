#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.supergaussian.object_graph import ObjectGraphConfig, build_object_graph, save_object_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a generic 3D object/part identity graph for ACGaussian.")
    parser.add_argument("--gaussians", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--units", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--feature-cosine-threshold", type=float, default=0.90)
    parser.add_argument("--boundary-penalty", type=float, default=0.30)
    parser.add_argument("--min-edge-count", type=int, default=2)
    parser.add_argument("--min-merge-score", type=float, default=0.88)
    parser.add_argument("--max-neighbor-edges", type=int, default=0)
    parser.add_argument(
        "--reliability-mode",
        choices=["off", "light", "full"],
        default="full",
        help="Object reliability fields to attach. Use light/off for atlas-only runs; full preserves object-token metadata.",
    )
    args = parser.parse_args()

    try:
        units = torch.load(args.units, map_location="cpu", weights_only=True)
    except TypeError:
        units = torch.load(args.units, map_location="cpu")
    if not isinstance(units, dict) or units.get("format") != "osg_rdgs_units_v1":
        raise ValueError(f"Unsupported units file: {args.units}")
    graph = build_object_graph(
        gaussians=args.gaussians,
        evidence=args.evidence,
        units=units,
        cfg=ObjectGraphConfig(
            feature_cosine_threshold=float(args.feature_cosine_threshold),
            boundary_penalty=float(args.boundary_penalty),
            min_edge_count=int(args.min_edge_count),
            min_merge_score=float(args.min_merge_score),
            max_neighbor_edges=int(args.max_neighbor_edges),
            reliability_mode=str(args.reliability_mode),
        ),
    )
    save_object_graph(graph, args.output)
    summary = {
        "format": graph["format"],
        "num_gaussians": int(graph["num_gaussians"]),
        "num_units": int(graph["num_units"]),
        "num_objects": int(graph["num_objects"]),
        "accepted_edges": int(graph["accepted_edges"]),
        "candidate_edges": int(graph["candidate_edges"]),
        "mean_object_size": float(graph["object_sizes"].float().mean()),
        "median_object_size": float(graph["object_sizes"].float().median()),
        "max_object_size": int(graph["object_sizes"].max()),
        "mean_units_per_object": float(graph["object_unit_counts"].float().mean()),
        "mean_object_teacher_reliability": float(graph["object_teacher_reliability"].float().mean())
        if "object_teacher_reliability" in graph
        else None,
        "mean_object_feature_consistency": float(graph["object_teacher_feature_consistency"].float().mean())
        if "object_teacher_feature_consistency" in graph
        else None,
        "mean_object_view_feature_consistency": float(graph["object_view_feature_consistency"].float().mean())
        if "object_view_feature_consistency" in graph
        else None,
        "mean_object_mask_disagreement": float(graph["object_mask_disagreement"].float().mean())
        if "object_mask_disagreement" in graph
        else None,
        "mean_object_teacher_uncertainty": float(graph["object_teacher_uncertainty"].float().mean())
        if "object_teacher_uncertainty" in graph
        else None,
        "mean_object_view_support": float(graph["object_view_support"].float().mean())
        if "object_view_support" in graph
        else None,
        "feature_source": graph.get("config", {}).get("feature_source"),
        "config": graph["config"],
    }
    summary["reliability_mode"] = str(graph.get("teacher_reliability_config", {}).get("mode", args.reliability_mode))
    summary_output = Path(args.summary_output) if args.summary_output else Path(args.output).with_suffix(".json")
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved object graph to {args.output}")
    print(f"Saved object graph summary to {summary_output}")


if __name__ == "__main__":
    main()

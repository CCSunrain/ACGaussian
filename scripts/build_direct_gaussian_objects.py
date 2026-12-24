#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.association.evidence import load_evidence
from src.association.reliability import attach_object_teacher_reliability, compute_source_teacher_reliability
from src.geometry.knn import morton_neighbor_edges
from src.io.gaussian import GaussianCloud
from src.io.source_features import load_source_feature_payload


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(int(n)))
        self.rank = [0 for _ in range(int(n))]
        self.size = [1 for _ in range(int(n))]

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            parent = self.find(parent)
            self.parent[item] = parent
        return parent

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(int(left))
        right_root = self.find(int(right))
        if left_root == right_root:
            return False
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1
        return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a no-unit ablation structure by directly merging nearby source Gaussians "
            "whose source features are similar."
        )
    )
    parser.add_argument("--gaussians", required=True)
    parser.add_argument("--source-features", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output-units", required=True)
    parser.add_argument("--output-object-graph", required=True)
    parser.add_argument("--summary-output", default=None)
    parser.add_argument("--feature-cosine-threshold", type=float, default=0.90)
    parser.add_argument("--tiny-absorb-cosine-threshold", type=float, default=None)
    parser.add_argument("--neighbor-k", type=int, default=8)
    parser.add_argument("--neighbor-window", type=int, default=32)
    parser.add_argument("--neighbor-device", default="auto")
    parser.add_argument("--neighbor-block-size", type=int, default=65536)
    parser.add_argument("--similarity-chunk-size", type=int, default=131072)
    parser.add_argument("--min-object-size", type=int, default=20)
    parser.add_argument("--reliability-mode", choices=["off", "light", "full"], default="light")
    parser.add_argument("--no-normalize-source-features", action="store_true")
    args = parser.parse_args()

    cloud = GaussianCloud.load_ply(args.gaussians)
    payload = load_source_feature_payload(
        args.source_features,
        expected=int(cloud.num_points),
        normalize=not bool(args.no_normalize_source_features),
    )
    features = payload["features"].float()
    valid = payload["valid"].bool()
    weights = payload["weight_sum"].float().clamp_min(0.0)
    evidence = load_evidence(args.evidence)
    visibility_mass = evidence.get("visibility_mass", evidence.get("visibility"))
    if visibility_mass is None:
        visibility_mass = torch.ones((cloud.num_points,), dtype=torch.float32)
    visibility_mass = visibility_mass.detach().cpu().float().clamp_min(0.0)
    source_weights = torch.where(valid, torch.maximum(weights, visibility_mass).clamp_min(1e-4), torch.zeros_like(weights))

    edges, distances = morton_neighbor_edges(
        cloud.xyz.float(),
        k=int(args.neighbor_k),
        window=int(args.neighbor_window),
        device=str(args.neighbor_device),
        block_size=int(args.neighbor_block_size),
    )
    uf = UnionFind(int(cloud.num_points))
    accepted = _merge_similar_edges(
        uf,
        edges,
        features,
        valid,
        cosine_threshold=float(args.feature_cosine_threshold),
        chunk_size=int(args.similarity_chunk_size),
    )
    absorbed = 0
    if int(args.min_object_size) > 1 and int(edges.numel()) > 0:
        absorb_threshold = (
            float(args.tiny_absorb_cosine_threshold)
            if args.tiny_absorb_cosine_threshold is not None
            else max(0.0, float(args.feature_cosine_threshold) - 0.05)
        )
        absorbed = _absorb_tiny_components(
            uf,
            edges,
            features,
            valid,
            min_object_size=int(args.min_object_size),
            cosine_threshold=float(absorb_threshold),
            chunk_size=int(args.similarity_chunk_size),
        )

    source_to_object, root_to_object = _compact_assignment(uf, int(cloud.num_points), valid)
    num_objects = int(source_to_object.max().item() + 1) if source_to_object.numel() else 0
    object_sizes = torch.bincount(source_to_object, minlength=num_objects).long()
    object_features = _weighted_feature_mean(features, source_to_object, source_weights, num_objects)
    object_centroid = _weighted_xyz_mean(cloud.xyz.float(), source_to_object, source_weights, num_objects)
    object_visibility = torch.zeros((num_objects,), dtype=torch.float32)
    object_visibility.index_add_(0, source_to_object, visibility_mass.float())
    boundary_probability = torch.zeros((cloud.num_points,), dtype=torch.float32)
    object_boundary = torch.zeros((num_objects,), dtype=torch.float32)

    units = {
        "format": "osg_rdgs_units_v1",
        "num_gaussians": int(cloud.num_points),
        "num_units": int(num_objects),
        "assignment": source_to_object.long(),
        "assignment_score": torch.ones((cloud.num_points,), dtype=torch.float32),
        "second_assignment_score": torch.zeros((cloud.num_points,), dtype=torch.float32),
        "boundary_probability": boundary_probability.float(),
        "unit_prototypes": object_features.float(),
        "unit_sizes": object_sizes.long(),
        "proposal_to_unit": torch.empty((0,), dtype=torch.long),
        "unit_builder": {
            "mode": "direct-gaussian",
            "feature_source": "source-features",
            "feature_cosine_threshold": float(args.feature_cosine_threshold),
            "tiny_absorb_cosine_threshold": float(
                args.tiny_absorb_cosine_threshold
                if args.tiny_absorb_cosine_threshold is not None
                else max(0.0, float(args.feature_cosine_threshold) - 0.05)
            ),
            "neighbor_k": int(args.neighbor_k),
            "neighbor_window": int(args.neighbor_window),
            "min_object_size": int(args.min_object_size),
        },
    }

    unit_to_object = torch.arange(num_objects, dtype=torch.long)
    graph = {
        "format": "osg_rdgs_object_graph_v1",
        "num_gaussians": int(cloud.num_points),
        "num_units": int(num_objects),
        "num_objects": int(num_objects),
        "unit_to_object": unit_to_object,
        "source_to_object": source_to_object.long(),
        "object_sizes": object_sizes.long(),
        "object_unit_counts": torch.ones((num_objects,), dtype=torch.long),
        "object_visibility_mass": object_visibility.float(),
        "object_boundary_probability": object_boundary.float(),
        "object_centroid": object_centroid.float(),
        "object_features": object_features.float(),
        "unit_merge_confidence": torch.zeros((num_objects,), dtype=torch.float32),
        "accepted_edges": int(accepted),
        "absorbed_tiny_edges": int(absorbed),
        "candidate_edges": int(edges.shape[0]),
        "config": {
            "mode": "direct-gaussian",
            "feature_source": "source-features",
            "feature_cosine_threshold": float(args.feature_cosine_threshold),
            "tiny_absorb_cosine_threshold": float(
                args.tiny_absorb_cosine_threshold
                if args.tiny_absorb_cosine_threshold is not None
                else max(0.0, float(args.feature_cosine_threshold) - 0.05)
            ),
            "neighbor_k": int(args.neighbor_k),
            "neighbor_window": int(args.neighbor_window),
            "min_object_size": int(args.min_object_size),
            "boundary_penalty": 0.0,
            "min_edge_count": 1,
            "min_merge_score": 0.0,
            "max_neighbor_edges": 0,
        },
    }
    if str(args.reliability_mode) != "off":
        source_reliability, reliability_stats = compute_source_teacher_reliability(
            evidence,
            units,
            boundary_probability,
            evidence.get("visibility", torch.ones((cloud.num_points,), dtype=torch.float32)).float(),
            visibility_mass,
            num_points=int(cloud.num_points),
            mode="basic",
        )
        graph = attach_object_teacher_reliability(
            graph,
            evidence,
            units,
            source_reliability=source_reliability,
            boundary_probability=boundary_probability,
            visibility_mass=visibility_mass,
            mode=str(args.reliability_mode),
        )
        graph["source_reliability_stats"] = reliability_stats
    else:
        graph = attach_object_teacher_reliability(
            graph,
            evidence,
            units,
            boundary_probability=boundary_probability,
            visibility_mass=visibility_mass,
            mode="off",
        )

    units_path = Path(args.output_units)
    graph_path = Path(args.output_object_graph)
    units_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(units, units_path)
    torch.save(graph, graph_path)

    summary = {
        "format": "acgaussian_direct_gaussian_object_summary_v1",
        "num_gaussians": int(cloud.num_points),
        "num_objects": int(num_objects),
        "candidate_edges": int(edges.shape[0]),
        "accepted_edges": int(accepted),
        "absorbed_tiny_edges": int(absorbed),
        "mean_object_size": float(object_sizes.float().mean()) if object_sizes.numel() else 0.0,
        "median_object_size": float(object_sizes.float().median()) if object_sizes.numel() else 0.0,
        "max_object_size": int(object_sizes.max()) if object_sizes.numel() else 0,
        "config": graph["config"],
        "outputs": {
            "units": str(units_path),
            "object_graph": str(graph_path),
        },
    }
    summary_path = Path(args.summary_output) if args.summary_output else graph_path.with_suffix(".json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved direct Gaussian units to {units_path}")
    print(f"Saved direct Gaussian object graph to {graph_path}")
    print(f"Saved summary to {summary_path}")


def _merge_similar_edges(
    uf: UnionFind,
    edges: torch.Tensor,
    features: torch.Tensor,
    valid: torch.Tensor,
    *,
    cosine_threshold: float,
    chunk_size: int,
) -> int:
    accepted = 0
    if edges.numel() == 0:
        return accepted
    for start in range(0, int(edges.shape[0]), max(1, int(chunk_size))):
        chunk = edges[start : start + max(1, int(chunk_size))]
        left = chunk[:, 0].long()
        right = chunk[:, 1].long()
        keep = valid[left] & valid[right]
        if not bool(keep.any()):
            continue
        left = left[keep]
        right = right[keep]
        sim = (features[left] * features[right]).sum(dim=1)
        chosen = torch.nonzero(sim >= float(cosine_threshold), as_tuple=False).flatten()
        for a, b in zip(left[chosen].tolist(), right[chosen].tolist()):
            accepted += int(uf.union(a, b))
    return accepted


def _absorb_tiny_components(
    uf: UnionFind,
    edges: torch.Tensor,
    features: torch.Tensor,
    valid: torch.Tensor,
    *,
    min_object_size: int,
    cosine_threshold: float,
    chunk_size: int,
) -> int:
    roots = torch.tensor([uf.find(idx) for idx in range(len(uf.parent))], dtype=torch.long)
    root_sizes = torch.bincount(roots, minlength=len(uf.parent)).long()
    absorbed = 0
    for start in range(0, int(edges.shape[0]), max(1, int(chunk_size))):
        chunk = edges[start : start + max(1, int(chunk_size))]
        left = chunk[:, 0].long()
        right = chunk[:, 1].long()
        keep = valid[left] & valid[right]
        if not bool(keep.any()):
            continue
        left = left[keep]
        right = right[keep]
        left_root = roots[left]
        right_root = roots[right]
        different = left_root != right_root
        if not bool(different.any()):
            continue
        left = left[different]
        right = right[different]
        left_root = left_root[different]
        right_root = right_root[different]
        left_tiny = root_sizes[left_root] < int(min_object_size)
        right_tiny = root_sizes[right_root] < int(min_object_size)
        one_tiny = left_tiny ^ right_tiny
        if not bool(one_tiny.any()):
            continue
        left = left[one_tiny]
        right = right[one_tiny]
        sim = (features[left] * features[right]).sum(dim=1)
        chosen = torch.nonzero(sim >= float(cosine_threshold), as_tuple=False).flatten()
        for a, b in zip(left[chosen].tolist(), right[chosen].tolist()):
            absorbed += int(uf.union(a, b))
    return absorbed


def _compact_assignment(uf: UnionFind, count: int, valid: torch.Tensor) -> tuple[torch.Tensor, dict[int, int]]:
    roots = [uf.find(idx) if bool(valid[idx]) else -1 for idx in range(int(count))]
    valid_roots = sorted({root for root in roots if root >= 0})
    root_to_object = {root: offset for offset, root in enumerate(valid_roots)}
    if not root_to_object:
        return torch.zeros((count,), dtype=torch.long), {}
    assignment = torch.empty((count,), dtype=torch.long)
    fallback = 0
    for idx, root in enumerate(roots):
        assignment[idx] = root_to_object.get(root, fallback)
    return assignment, root_to_object


def _weighted_feature_mean(features: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, count: int) -> torch.Tensor:
    total = torch.zeros((int(count), int(features.shape[1])), dtype=torch.float32)
    denom = torch.zeros((int(count),), dtype=torch.float32)
    w = weights.float().clamp_min(1e-8)
    total.index_add_(0, ids.long(), features.float() * w[:, None])
    denom.index_add_(0, ids.long(), w)
    return F.normalize(total / denom.clamp_min(1e-8)[:, None], dim=1, eps=1e-6)


def _weighted_xyz_mean(xyz: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, count: int) -> torch.Tensor:
    total = torch.zeros((int(count), 3), dtype=torch.float32)
    denom = torch.zeros((int(count),), dtype=torch.float32)
    w = weights.float().clamp_min(1e-8)
    total.index_add_(0, ids.long(), xyz.float() * w[:, None])
    denom.index_add_(0, ids.long(), w)
    return total / denom.clamp_min(1e-8)[:, None]


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from src.association.evidence import load_evidence
from src.association.reliability import (
    attach_object_teacher_reliability,
    compute_source_teacher_reliability,
)
from src.io.gaussian import GaussianCloud


@dataclass(frozen=True)
class ObjectGraphConfig:
    feature_cosine_threshold: float = 0.90
    boundary_penalty: float = 0.30
    min_edge_count: int = 2
    min_merge_score: float = 0.88
    max_neighbor_edges: int = 0
    reliability_mode: str = "full"


class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(int(size)))
        self.rank = [0 for _ in range(int(size))]

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            parent = self.find(parent)
            self.parent[item] = parent
        return parent

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def build_object_graph(
    *,
    gaussians: str | Path,
    evidence: str | Path,
    units: Dict,
    cfg: ObjectGraphConfig,
) -> Dict:
    """Build a scene-level object/part identity graph over Super-Gaussian units.

    The graph intentionally uses only generic signals already available in the
    ACGaussian pipeline: 3D adjacency, mask-derived unit prototypes, boundary
    probability, visibility and geometry. It is therefore not tied to Replica,
    LERF, LSeg, CLIP, or any specific label set.
    """
    cloud = GaussianCloud.load_ply(gaussians)
    evidence_payload = load_evidence(evidence)
    assignment = units["assignment"].detach().cpu().long()
    num_points = int(assignment.numel())
    num_units = int(units["num_units"])
    if cloud.num_points != num_points:
        raise ValueError("Gaussian point cloud and unit assignment have different sizes.")

    unit_sizes = torch.bincount(assignment, minlength=num_units).long()
    boundary_probability = units.get("boundary_probability", torch.zeros((num_points,), dtype=torch.float32)).float()
    visibility_mass = evidence_payload.get("visibility_mass", evidence_payload.get("visibility"))
    if visibility_mass is None:
        visibility_mass = torch.ones((num_points,), dtype=torch.float32)
    visibility_mass = visibility_mass.detach().cpu().float().clamp_min(0.0)
    weights = visibility_mass + 1e-4
    unit_feature_payload = units.get("unit_prototypes")
    feature_source = str(units.get("unit_builder", {}).get("feature_source", "proposal-features"))
    if feature_source != "proposal-features":
        raise ValueError(
            f"Object graph requires proposal-derived unit prototypes, got feature_source={feature_source!r}. "
            "Rebuild units from an evidence file with proposal_features."
        )
    if not isinstance(unit_feature_payload, torch.Tensor) or unit_feature_payload.numel() == 0:
        raise ValueError("Units have no proposal-derived unit_prototypes. Rebuild units from evidence with proposal_features.")
    if unit_feature_payload.ndim != 2 or int(unit_feature_payload.shape[1]) == 0:
        raise ValueError(f"unit_prototypes must have shape [U,D] with D>0, got {tuple(unit_feature_payload.shape)}.")
    unit_prototypes = F.normalize(unit_feature_payload.detach().cpu().float(), dim=1, eps=1e-6)

    unit_boundary = _scatter_mean(boundary_probability, assignment, weights, num_units)
    unit_visibility = torch.zeros((num_units,), dtype=torch.float32)
    unit_visibility.index_add_(0, assignment, visibility_mass)
    unit_centroid = _scatter_xyz_mean(cloud.xyz.detach().cpu().float(), assignment, weights, num_units)
    unit_radius = _unit_radius(cloud.xyz.detach().cpu().float(), assignment, unit_centroid)

    pair_count, pair_distance = _unit_neighbor_pairs(units, assignment, cfg)
    uf = _UnionFind(num_units)
    merge_score_sum = torch.zeros((num_units,), dtype=torch.float32)
    merge_degree = torch.zeros((num_units,), dtype=torch.float32)
    accepted_edges = 0
    for (left, right), count in pair_count.items():
        if count < int(cfg.min_edge_count):
            continue
        feature_sim = float((unit_prototypes[left] * unit_prototypes[right]).sum().clamp(-1.0, 1.0))
        boundary = 0.5 * (float(unit_boundary[left]) + float(unit_boundary[right]))
        distance = pair_distance[(left, right)] / float(max(count, 1))
        scale = float(unit_radius[left] + unit_radius[right] + 1e-6)
        spatial_bonus = max(0.0, 1.0 - distance / max(scale * 2.5, 1e-6))
        merge_score = feature_sim + 0.10 * spatial_bonus - float(cfg.boundary_penalty) * boundary
        if feature_sim >= float(cfg.feature_cosine_threshold) and merge_score >= float(cfg.min_merge_score):
            uf.union(left, right)
            accepted_edges += 1
            merge_score_sum[left] += float(merge_score)
            merge_score_sum[right] += float(merge_score)
            merge_degree[left] += 1.0
            merge_degree[right] += 1.0

    roots = [uf.find(idx) for idx in range(num_units)]
    root_to_object: dict[int, int] = {}
    unit_to_object = torch.empty((num_units,), dtype=torch.long)
    for unit_id, root in enumerate(roots):
        object_id = root_to_object.setdefault(root, len(root_to_object))
        unit_to_object[unit_id] = int(object_id)
    source_to_object_raw = unit_to_object[assignment]
    used_objects = torch.unique(source_to_object_raw)
    remap = torch.full((int(unit_to_object.max().item()) + 1,), fill_value=-1, dtype=torch.long)
    remap[used_objects] = torch.arange(int(used_objects.numel()), dtype=torch.long)
    unit_to_object = remap[unit_to_object].clamp_min(0)
    source_to_object = unit_to_object[assignment]
    num_objects = int(used_objects.numel())

    object_sizes = torch.bincount(source_to_object, minlength=num_objects).long()
    active_units = torch.nonzero(unit_sizes > 0, as_tuple=False).flatten()
    object_unit_counts = torch.bincount(unit_to_object[active_units], minlength=num_objects).long()
    object_visibility = torch.zeros((num_objects,), dtype=torch.float32)
    object_visibility.index_add_(0, source_to_object, visibility_mass)
    object_boundary = _scatter_mean(boundary_probability, source_to_object, weights, num_objects)
    object_centroid = _scatter_xyz_mean(cloud.xyz.detach().cpu().float(), source_to_object, weights, num_objects)
    object_features = torch.zeros((num_objects, unit_prototypes.shape[1]), dtype=torch.float32)
    object_features.index_add_(
        0,
        unit_to_object[active_units],
        unit_prototypes[active_units] * unit_sizes[active_units].float().clamp_min(1.0)[:, None],
    )
    object_features = F.normalize(object_features, dim=1, eps=1e-6)
    unit_confidence = torch.where(
        merge_degree > 0,
        (merge_score_sum / merge_degree.clamp_min(1.0)).clamp(0.0, 1.0),
        torch.zeros_like(merge_degree),
    )

    graph = {
        "format": "osg_rdgs_object_graph_v1",
        "num_gaussians": num_points,
        "num_units": num_units,
        "num_objects": num_objects,
        "unit_to_object": unit_to_object,
        "source_to_object": source_to_object,
        "object_sizes": object_sizes,
        "object_unit_counts": object_unit_counts,
        "object_visibility_mass": object_visibility,
        "object_boundary_probability": object_boundary,
        "object_centroid": object_centroid,
        "object_features": object_features,
        "unit_merge_confidence": unit_confidence,
        "accepted_edges": int(accepted_edges),
        "candidate_edges": int(len(pair_count)),
        "config": {
            "feature_cosine_threshold": float(cfg.feature_cosine_threshold),
            "boundary_penalty": float(cfg.boundary_penalty),
            "min_edge_count": int(cfg.min_edge_count),
            "min_merge_score": float(cfg.min_merge_score),
            "max_neighbor_edges": int(cfg.max_neighbor_edges),
            "feature_source": feature_source,
        },
    }
    if cfg.reliability_mode == "off":
        return attach_object_teacher_reliability(
            graph,
            evidence_payload,
            units,
            boundary_probability=boundary_probability,
            visibility_mass=visibility_mass,
            mode=cfg.reliability_mode,
        )

    source_reliability, _ = compute_source_teacher_reliability(
        evidence_payload,
        units,
        boundary_probability,
        evidence_payload.get("visibility", torch.ones((num_points,), dtype=torch.float32)).float(),
        visibility_mass,
        num_points=num_points,
        mode="basic",
    )
    return attach_object_teacher_reliability(
        graph,
        evidence_payload,
        units,
        source_reliability=source_reliability,
        boundary_probability=boundary_probability,
        visibility_mass=visibility_mass,
        mode=cfg.reliability_mode,
    )


def save_object_graph(graph: Dict, output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graph, output)


def load_object_graph(path: str | Path) -> Dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("format") != "osg_rdgs_object_graph_v1":
        raise ValueError(f"Unsupported ACGaussian object graph: {path}")
    return payload


def _scatter_mean(values: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, count: int) -> torch.Tensor:
    values = values.detach().cpu().float()
    ids = ids.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    total = torch.zeros((count,), dtype=torch.float32)
    denom = torch.zeros((count,), dtype=torch.float32)
    total.index_add_(0, ids, values * weights)
    denom.index_add_(0, ids, weights)
    return total / denom.clamp_min(1e-8)


def _scatter_xyz_mean(xyz: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, count: int) -> torch.Tensor:
    xyz = xyz.detach().cpu().float()
    ids = ids.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    total = torch.zeros((count, 3), dtype=torch.float32)
    denom = torch.zeros((count,), dtype=torch.float32)
    total.index_add_(0, ids, xyz * weights[:, None])
    denom.index_add_(0, ids, weights)
    return total / denom.clamp_min(1e-8)[:, None]


def _unit_radius(xyz: torch.Tensor, assignment: torch.Tensor, centroid: torch.Tensor) -> torch.Tensor:
    delta = torch.linalg.norm(xyz - centroid[assignment], dim=1)
    radius = torch.zeros((centroid.shape[0],), dtype=torch.float32)
    radius.scatter_reduce_(0, assignment, delta.float(), reduce="amax", include_self=True)
    return radius.clamp_min(1e-6)


def _unit_neighbor_pairs(
    units: Dict,
    assignment: torch.Tensor,
    cfg: ObjectGraphConfig,
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], float]]:
    edges = units.get("neighbor_edges")
    distances = units.get("neighbor_distances")
    if edges is None or distances is None:
        return {}, {}
    edges = edges.detach().cpu().long()
    distances = distances.detach().cpu().float()
    if int(cfg.max_neighbor_edges) > 0 and edges.shape[0] > int(cfg.max_neighbor_edges):
        stride = max(1, int(edges.shape[0] // int(cfg.max_neighbor_edges)))
        edges = edges[::stride][: int(cfg.max_neighbor_edges)]
        distances = distances[::stride][: int(cfg.max_neighbor_edges)]
    left_units = assignment[edges[:, 0]]
    right_units = assignment[edges[:, 1]]
    keep = left_units != right_units
    left_units = left_units[keep]
    right_units = right_units[keep]
    distances = distances[keep]

    left = torch.minimum(left_units, right_units)
    right = torch.maximum(left_units, right_units)
    pairs = torch.stack([left, right], dim=1)
    unique_pairs, inverse, counts = torch.unique(pairs, dim=0, return_inverse=True, return_counts=True)
    distance_sum = torch.zeros((unique_pairs.shape[0],), dtype=torch.float32)
    distance_sum.index_add_(0, inverse, distances.float())
    pair_count = {
        (int(pair[0]), int(pair[1])): int(count)
        for pair, count in zip(unique_pairs.tolist(), counts.tolist())
    }
    pair_distance = {
        (int(pair[0]), int(pair[1])): float(distance)
        for pair, distance in zip(unique_pairs.tolist(), distance_sum.tolist())
    }
    return pair_count, pair_distance

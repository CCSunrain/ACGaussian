from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int, *, max_size: int = 0) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if int(max_size) > 0 and self.size[ra] + self.size[rb] > int(max_size):
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def build_units(
    evidence: Dict,
    *,
    feature_cosine_threshold: float = 0.94,
    support_iou_threshold: float = 0.02,
    min_unit_size: int = 20,
    max_feature_pairs: int = 4000,
    feature_knn: int = 48,
    feature_block_size: int = 512,
    merge_same_view: bool = False,
    centroid_distance_scale: float = 0.60,
    centroid_distance_bias: float = 0.03,
    min_radius_ratio: float = 0.10,
    max_unit_proposals: int = 128,
    xyz: torch.Tensor | None = None,
    neighbor_k: int = 0,
    neighbor_window: int = 32,
    neighbor_max_points: int = 0,
    neighbor_device: str = "auto",
    neighbor_block_size: int = 65536,
) -> Dict:
    rows = evidence["rows"].long()
    cols = evidence["cols"].long()
    vals = evidence["vals"].float()
    num_gaussians = int(evidence["num_gaussians"])
    evidence_features = evidence.get("proposal_features")
    if not isinstance(evidence_features, torch.Tensor) or evidence_features.numel() == 0:
        raise ValueError(
            "Evidence has no proposal_features. Build the teacher cache with a dense feature directory "
            "before running build_units.py."
        )
    if evidence_features.ndim != 2 or int(evidence_features.shape[1]) == 0:
        raise ValueError(f"proposal_features must have shape [P,D] with D>0, got {tuple(evidence_features.shape)}.")
    features = evidence_features.float()
    feature_source = "proposal-features"
    num_props = int(features.shape[0])
    if cols.numel() and int(cols.max().item()) >= num_props:
        raise ValueError(f"Evidence proposal index {int(cols.max().item())} exceeds proposal_features rows {num_props}.")
    if int(features.shape[0]) != int(num_props):
        raise ValueError(f"Proposal feature count {features.shape[0]} does not match evidence proposal count {num_props}.")

    uf = UnionFind(num_props)
    proposal_centers = None
    proposal_radii = None
    if xyz is not None:
        proposal_centers, proposal_radii = _proposal_geometry_stats(rows, cols, vals, xyz.float(), num_props)
    proposal_views = _proposal_views(evidence.get("proposal_meta", []), num_props)
    if features.numel() > 0 and num_props <= max_feature_pairs:
        supports = _proposal_supports(rows, cols, num_props)
        norm_features = F.normalize(features, dim=1, eps=1e-6)
        sim = norm_features @ norm_features.t()
        pairs = torch.nonzero(torch.triu(sim >= feature_cosine_threshold, diagonal=1), as_tuple=False)
        for a, b in pairs.tolist():
            if not merge_same_view and proposal_views[a] and proposal_views[a] == proposal_views[b]:
                continue
            if proposal_centers is not None and not _passes_geometry_gate(
                proposal_centers,
                proposal_radii,
                a,
                b,
                distance_scale=centroid_distance_scale,
                distance_bias=centroid_distance_bias,
                min_radius_ratio=min_radius_ratio,
            ):
                continue
            if _support_iou(supports[a], supports[b]) >= support_iou_threshold:
                uf.union(a, b, max_size=max_unit_proposals)
    elif features.numel() > 0 and feature_knn > 0:
        pairs = _feature_knn_pairs(
            features,
            cosine_threshold=feature_cosine_threshold,
            k=feature_knn,
            block_size=feature_block_size,
        )
        for a, b in pairs.tolist():
            if not merge_same_view and proposal_views[a] and proposal_views[a] == proposal_views[b]:
                continue
            if proposal_centers is not None and not _passes_geometry_gate(
                proposal_centers,
                proposal_radii,
                a,
                b,
                distance_scale=centroid_distance_scale,
                distance_bias=centroid_distance_bias,
                min_radius_ratio=min_radius_ratio,
            ):
                continue
            uf.union(a, b, max_size=max_unit_proposals)

    root_to_unit = {}
    prop_to_unit = torch.empty((num_props,), dtype=torch.long)
    for prop in range(num_props):
        root = uf.find(prop)
        if root not in root_to_unit:
            root_to_unit[root] = len(root_to_unit) + 1  # 0 is background.
        prop_to_unit[prop] = root_to_unit[root]
    num_units = len(root_to_unit) + 1

    pair_units = prop_to_unit[cols]
    assignment, top_score, second_score = _assign_gaussians(rows, pair_units, vals, num_gaussians, num_units)

    unit_sizes = torch.bincount(assignment, minlength=num_units)
    tiny_units = torch.nonzero((unit_sizes < int(min_unit_size)) & (torch.arange(num_units) > 0), as_tuple=False).flatten()
    if tiny_units.numel() > 0:
        tiny_mask = torch.isin(assignment, tiny_units)
        assignment[tiny_mask] = 0
        unit_sizes = torch.bincount(assignment, minlength=num_units)

    boundary_probability = _boundary_probability(evidence, top_score, second_score)
    unit_prototypes = _unit_prototypes(features, prop_to_unit, num_units)

    payload = {
        "format": "osg_rdgs_units_v1",
        "num_gaussians": num_gaussians,
        "num_units": int(num_units),
        "assignment": assignment.long(),
        "assignment_score": top_score.float(),
        "second_assignment_score": second_score.float(),
        "boundary_probability": boundary_probability.float(),
        "unit_prototypes": unit_prototypes.float(),
        "unit_sizes": unit_sizes.long(),
        "proposal_to_unit": prop_to_unit.long(),
        "unit_builder": {
            "feature_source": feature_source,
            "feature_cosine_threshold": float(feature_cosine_threshold),
            "support_iou_threshold": float(support_iou_threshold),
            "min_unit_size": int(min_unit_size),
            "max_feature_pairs": int(max_feature_pairs),
            "feature_knn": int(feature_knn),
            "merge_same_view": bool(merge_same_view),
            "centroid_distance_scale": float(centroid_distance_scale),
            "centroid_distance_bias": float(centroid_distance_bias),
            "min_radius_ratio": float(min_radius_ratio),
            "max_unit_proposals": int(max_unit_proposals),
        },
    }
    if xyz is not None and neighbor_k > 0:
        from src.geometry.knn import morton_neighbor_edges

        edges, distances = morton_neighbor_edges(
            xyz,
            k=neighbor_k,
            window=neighbor_window,
            max_points=neighbor_max_points,
            device=neighbor_device,
            block_size=neighbor_block_size,
        )
        payload["neighbor_edges"] = edges.long()
        payload["neighbor_distances"] = distances.float()
    return payload


def _proposal_supports(rows: torch.Tensor, cols: torch.Tensor, num_props: int) -> List[set]:
    supports = [set() for _ in range(num_props)]
    for row, col in zip(rows.tolist(), cols.tolist()):
        supports[col].add(row)
    return supports


def _support_iou(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


def _proposal_views(proposal_meta: List[Dict], num_props: int) -> List[str]:
    views = [""] * num_props
    for idx, item in enumerate(proposal_meta[:num_props]):
        views[idx] = str(item.get("view", ""))
    return views


def _feature_knn_pairs(
    features: torch.Tensor,
    *,
    cosine_threshold: float,
    k: int,
    block_size: int,
) -> torch.Tensor:
    num_props = int(features.shape[0])
    if num_props <= 1:
        return torch.empty((0, 2), dtype=torch.long)
    k = min(max(int(k), 1), num_props - 1)
    block_size = max(int(block_size), 1)
    norm_features = F.normalize(features.float(), dim=1, eps=1e-6)
    pair_blocks = []
    all_indices = torch.arange(num_props)
    for start in range(0, num_props, block_size):
        end = min(start + block_size, num_props)
        sim = norm_features[start:end] @ norm_features.t()
        local = torch.arange(start, end)
        sim[torch.arange(end - start), local] = -1.0
        values, indices = torch.topk(sim, k=k, dim=1)
        keep = values >= float(cosine_threshold)
        if not keep.any():
            continue
        left = all_indices[start:end, None].expand_as(indices)[keep]
        right = indices[keep]
        pair = torch.stack((torch.minimum(left, right), torch.maximum(left, right)), dim=1)
        pair_blocks.append(pair)
    if not pair_blocks:
        return torch.empty((0, 2), dtype=torch.long)
    return torch.unique(torch.cat(pair_blocks, dim=0), dim=0)


def _proposal_geometry_stats(
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    xyz: torch.Tensor,
    num_props: int,
    *,
    chunk_size: int = 2_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    mass = torch.zeros((num_props,), dtype=torch.float32)
    center_sum = torch.zeros((num_props, 3), dtype=torch.float32)
    for start in range(0, rows.numel(), chunk_size):
        end = min(start + chunk_size, rows.numel())
        r = rows[start:end].long()
        c = cols[start:end].long()
        w = vals[start:end].float()
        mass.index_add_(0, c, w)
        center_sum.index_add_(0, c, xyz[r] * w[:, None])
    centers = center_sum / mass.clamp_min(1e-8)[:, None]

    radius_sum = torch.zeros((num_props,), dtype=torch.float32)
    for start in range(0, rows.numel(), chunk_size):
        end = min(start + chunk_size, rows.numel())
        r = rows[start:end].long()
        c = cols[start:end].long()
        w = vals[start:end].float()
        diff = xyz[r] - centers[c]
        radius_sum.index_add_(0, c, diff.square().sum(dim=1) * w)
    radii = torch.sqrt(radius_sum / mass.clamp_min(1e-8)).clamp_min(1e-4)
    invalid = mass <= 0
    if invalid.any():
        centers[invalid] = 0
        radii[invalid] = 0
    return centers, radii


def _passes_geometry_gate(
    centers: torch.Tensor,
    radii: torch.Tensor,
    a: int,
    b: int,
    *,
    distance_scale: float,
    distance_bias: float,
    min_radius_ratio: float,
) -> bool:
    ra = float(radii[a])
    rb = float(radii[b])
    if ra <= 0.0 or rb <= 0.0:
        return False
    radius_ratio = min(ra, rb) / max(ra, rb)
    if radius_ratio < float(min_radius_ratio):
        return False
    distance = float(torch.linalg.vector_norm(centers[a] - centers[b]))
    radius = (ra * rb) ** 0.5
    threshold = float(distance_bias) + float(distance_scale) * radius
    return distance <= threshold


def _assign_gaussians(rows, units, vals, num_gaussians: int, num_units: int):
    keys = rows * num_units + units
    unique_keys, inverse = torch.unique(keys, return_inverse=True)
    sums = torch.zeros((unique_keys.shape[0],), dtype=torch.float32)
    sums.index_add_(0, inverse, vals)
    unique_rows = torch.div(unique_keys, num_units, rounding_mode="floor")
    unique_units = unique_keys % num_units

    top_score = torch.zeros((num_gaussians,), dtype=torch.float32)
    second_score = torch.zeros((num_gaussians,), dtype=torch.float32)
    assignment = torch.zeros((num_gaussians,), dtype=torch.long)
    for row, unit, score in zip(unique_rows.tolist(), unique_units.tolist(), sums.tolist()):
        if score > float(top_score[row]):
            second_score[row] = top_score[row]
            top_score[row] = score
            assignment[row] = unit
        elif score > float(second_score[row]):
            second_score[row] = score
    return assignment, top_score, second_score


def _boundary_probability(evidence, top_score, second_score):
    visibility = evidence["visibility"].float().clamp_min(1.0)
    boundary_hits = evidence["boundary_hits"].float() / visibility
    margin = (top_score - second_score) / top_score.clamp_min(1e-6)
    entropy_proxy = (1.0 - margin).clamp(0.0, 1.0)
    return torch.maximum(boundary_hits.clamp(0.0, 1.0), entropy_proxy)


def _unit_prototypes(features: torch.Tensor, prop_to_unit: torch.Tensor, num_units: int):
    if features.numel() == 0:
        return torch.empty((num_units, 0), dtype=torch.float32)
    dim = features.shape[1]
    protos = torch.zeros((num_units, dim), dtype=torch.float32)
    counts = torch.zeros((num_units,), dtype=torch.float32)
    protos.index_add_(0, prop_to_unit, features)
    counts.index_add_(0, prop_to_unit, torch.ones_like(prop_to_unit, dtype=torch.float32))
    protos = protos / counts.clamp_min(1.0)[:, None]
    return F.normalize(protos, dim=1, eps=1e-6)


def save_units(units: Dict, output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(units, output)


def load_units(path: str | Path) -> Dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

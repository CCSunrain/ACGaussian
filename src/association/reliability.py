from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn.functional as F


def compute_source_teacher_reliability(
    evidence: Dict[str, Any],
    units: Dict[str, Any] | None,
    boundary_prob: torch.Tensor,
    visibility: torch.Tensor,
    visibility_mass: torch.Tensor,
    *,
    num_points: int,
    mode: str,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Estimate teacher reliability from generic evidence statistics.

    The estimate deliberately uses signals available for LSeg, MaskCLIP,
    SAM+CLIP and future dense teachers: evidence mass, proposal confidence,
    assignment margin, support diversity, visibility and boundary uncertainty.
    """
    if str(mode) == "off":
        zeros = torch.zeros((num_points,), dtype=torch.float32)
        return zeros, {"mode": "off", "mean": 0.0, "active_ratio": 0.0}

    rows = evidence.get("rows")
    vals = evidence.get("vals")
    if rows is None or vals is None or int(torch.as_tensor(rows).numel()) == 0:
        zeros = torch.zeros((num_points,), dtype=torch.float32)
        return zeros, {"mode": "basic", "mean": 0.0, "active_ratio": 0.0, "missing_evidence": True}

    rows = rows.detach().cpu().long()
    vals = vals.detach().cpu().float().clamp_min(0.0)
    sum_vals = torch.zeros((num_points,), dtype=torch.float32)
    sum_sq = torch.zeros((num_points,), dtype=torch.float32)
    max_vals = torch.zeros((num_points,), dtype=torch.float32)
    sum_vals.index_add_(0, rows, vals)
    sum_sq.index_add_(0, rows, vals * vals)
    max_vals.scatter_reduce_(0, rows, vals, reduce="amax", include_self=True)

    cols = evidence.get("cols")
    proposal_scores = evidence.get("proposal_scores")
    if cols is not None and proposal_scores is not None and int(torch.as_tensor(proposal_scores).numel()) > 0:
        cols = cols.detach().cpu().long()
        proposal_scores = proposal_scores.detach().cpu().float().clamp(0.0, 1.0)
        score_values = proposal_scores[cols.clamp(0, proposal_scores.numel() - 1)]
        score_sum = torch.zeros((num_points,), dtype=torch.float32)
        score_sum.index_add_(0, rows, vals * score_values)
        proposal_score = score_sum / sum_vals.clamp_min(1e-8)
    else:
        proposal_score = (sum_vals > 0).float()

    effective_support = sum_vals.pow(2) / sum_sq.clamp_min(1e-8)
    diversity_score = normalize_score(torch.log1p(effective_support))
    evidence_score = normalize_score(torch.log1p(sum_vals))
    visibility_score = normalize_score(torch.log1p(visibility.detach().cpu().float().clamp_min(0.0)))
    mass_score = normalize_score(torch.log1p(visibility_mass.detach().cpu().float().clamp_min(0.0)))

    margin_score = evidence_score
    if units is not None and "assignment_score" in units and "second_assignment_score" in units:
        top = units["assignment_score"].detach().cpu().float()
        second = units["second_assignment_score"].detach().cpu().float()
        if int(top.numel()) == num_points and int(second.numel()) == num_points:
            margin = ((top - second) / top.clamp_min(1e-6)).clamp(0.0, 1.0)
            margin_score = normalize_score(margin)

    boundary_uncertainty = boundary_prob.detach().cpu().float().clamp(0.0, 1.0)
    reliability = (
        0.30 * margin_score
        + 0.25 * proposal_score.clamp(0.0, 1.0)
        + 0.20 * diversity_score
        + 0.15 * mass_score
        + 0.10 * visibility_score
    )
    reliability = reliability * (1.0 - 0.35 * boundary_uncertainty)
    reliability = reliability.clamp(0.0, 1.0)
    reliability = torch.where(sum_vals > 0, reliability, torch.zeros_like(reliability))

    active = reliability > 0
    stats = {
        "mode": "basic",
        "mean": float(reliability.mean()),
        "active_mean": float(reliability[active].mean()) if active.any() else 0.0,
        "active_ratio": float(active.float().mean()),
        "mean_assignment_margin": float(margin_score.mean()),
        "mean_proposal_score": float(proposal_score.clamp(0.0, 1.0).mean()),
        "mean_effective_support": float(effective_support.clamp_max(1e6).mean()),
        "mean_boundary_uncertainty": float(boundary_uncertainty.mean()),
        "max_evidence": float(max_vals.max()) if max_vals.numel() else 0.0,
    }
    return reliability.float(), stats


def attach_object_teacher_reliability(
    graph: Dict[str, Any],
    evidence: Dict[str, Any],
    units: Dict[str, Any],
    *,
    source_reliability: torch.Tensor | None = None,
    boundary_probability: torch.Tensor | None = None,
    visibility_mass: torch.Tensor | None = None,
    mode: str = "full",
    chunk_size: int = 65536,
) -> Dict[str, Any]:
    mode = str(mode).lower()
    if mode not in {"off", "light", "full"}:
        raise ValueError(f"Unsupported object reliability mode: {mode}")
    if mode == "off":
        result = dict(graph)
        result["teacher_reliability_config"] = {"mode": "off"}
        return result

    source_to_object = graph["source_to_object"].detach().cpu().long()
    num_points = int(source_to_object.numel())
    num_objects = int(graph["num_objects"])
    assignment = units["assignment"].detach().cpu().long()
    num_units = int(units["num_units"])

    if visibility_mass is None:
        visibility_mass = evidence.get("visibility_mass", evidence.get("visibility"))
    if visibility_mass is None:
        visibility_mass = torch.ones((num_points,), dtype=torch.float32)
    visibility_mass = visibility_mass.detach().cpu().float().clamp_min(0.0)

    if boundary_probability is None:
        boundary_probability = units.get("boundary_probability", torch.zeros((num_points,), dtype=torch.float32))
    boundary_probability = boundary_probability.detach().cpu().float().clamp(0.0, 1.0)

    if source_reliability is None:
        visibility = evidence.get("visibility", torch.ones((num_points,), dtype=torch.float32))
        source_reliability, _ = compute_source_teacher_reliability(
            evidence,
            units,
            boundary_probability,
            visibility,
            visibility_mass,
            num_points=num_points,
            mode="basic",
        )
    source_reliability = source_reliability.detach().cpu().float().clamp(0.0, 1.0)
    weights = visibility_mass.float().clamp_min(1e-4)

    object_source_reliability = scatter_mean_1d(source_reliability, source_to_object, weights, num_objects)
    unit_teacher_reliability = scatter_mean_1d(source_reliability, assignment, weights, num_units)
    object_boundary = graph.get("object_boundary_probability")
    if object_boundary is None:
        object_boundary = scatter_mean_1d(boundary_probability, source_to_object, weights, num_objects)
    object_boundary = object_boundary.detach().cpu().float().clamp(0.0, 1.0)
    object_sizes = graph.get("object_sizes", torch.bincount(source_to_object, minlength=num_objects))
    size_score = normalize_score(torch.log1p(object_sizes.detach().cpu().float().clamp_min(1.0)))

    if mode == "light":
        support_score = normalize_score(torch.log1p(visibility_mass.float().clamp_min(0.0)))
        object_support_score = scatter_mean_1d(support_score, source_to_object, weights, num_objects)
        reliability = (
            0.55 * object_source_reliability
            + 0.20 * object_support_score
            + 0.15 * (1.0 - object_boundary)
            + 0.10 * size_score
        ).clamp(0.0, 1.0)
        result = dict(graph)
        result["source_teacher_reliability"] = source_reliability.float()
        result["unit_teacher_reliability"] = unit_teacher_reliability.float()
        result["object_teacher_reliability"] = reliability.float()
        result["object_teacher_source_reliability"] = object_source_reliability.float()
        result["teacher_reliability_config"] = {
            "mode": "object_light_v1",
            "source_weight": 0.55,
            "visibility_support_weight": 0.20,
            "boundary_confidence_weight": 0.15,
            "size_weight": 0.10,
        }
        return result

    feature_consistency = _object_feature_consistency(
        evidence,
        source_to_object,
        num_objects=num_objects,
        chunk_size=int(chunk_size),
    )
    view_support, view_entropy = _object_view_statistics(
        evidence,
        source_to_object,
        num_objects=num_objects,
        chunk_size=int(chunk_size),
    )
    mask_disagreement = _object_mask_disagreement(
        evidence,
        source_to_object,
        num_objects=num_objects,
    )
    view_feature_consistency = _object_view_feature_consistency(
        evidence,
        source_to_object,
        num_objects=num_objects,
        chunk_size=int(chunk_size),
    )

    support_score = normalize_score(torch.log1p(view_support.float()))
    consistency_score = feature_consistency.clone()
    if float(consistency_score.max()) <= 0.0:
        consistency_score = object_source_reliability
    view_consistency_score = view_feature_consistency.clone()
    if float(view_consistency_score.max()) <= 0.0:
        view_consistency_score = consistency_score
    mask_agreement = (1.0 - mask_disagreement).clamp(0.0, 1.0)
    reliability = (
        0.35 * object_source_reliability
        + 0.18 * consistency_score
        + 0.16 * view_consistency_score
        + 0.12 * support_score
        + 0.08 * view_entropy
        + 0.06 * (1.0 - object_boundary)
        + 0.05 * mask_agreement
    )
    reliability = (0.90 * reliability + 0.10 * size_score).clamp(0.0, 1.0)
    uncertainty = (
        0.50 * mask_disagreement
        + 0.30 * (1.0 - view_consistency_score)
        + 0.20 * object_boundary
    ).clamp(0.0, 1.0)

    result = dict(graph)
    result["source_teacher_reliability"] = source_reliability.float()
    result["unit_teacher_reliability"] = unit_teacher_reliability.float()
    result["object_teacher_reliability"] = reliability.float()
    result["object_teacher_source_reliability"] = object_source_reliability.float()
    result["object_teacher_feature_consistency"] = feature_consistency.float()
    result["object_view_feature_consistency"] = view_feature_consistency.float()
    result["object_mask_disagreement"] = mask_disagreement.float()
    result["object_teacher_uncertainty"] = uncertainty.float()
    result["object_view_support"] = view_support.long()
    result["object_view_entropy"] = view_entropy.float()
    result["teacher_reliability_config"] = {
        "mode": "object_v2",
        "source_weight": 0.35,
        "feature_consistency_weight": 0.18,
        "view_feature_consistency_weight": 0.16,
        "view_support_weight": 0.12,
        "view_entropy_weight": 0.08,
        "boundary_confidence_weight": 0.06,
        "mask_agreement_weight": 0.05,
        "size_blend": 0.10,
    }
    return result


def scatter_mean_1d(values: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, count: int) -> torch.Tensor:
    values = values.detach().cpu().float()
    ids = ids.detach().cpu().long()
    weights = weights.detach().cpu().float().clamp_min(1e-8)
    total = torch.zeros((int(count),), dtype=torch.float32)
    denom = torch.zeros((int(count),), dtype=torch.float32)
    total.index_add_(0, ids, values * weights)
    denom.index_add_(0, ids, weights)
    return total / denom.clamp_min(1e-8)


def normalize_score(score: torch.Tensor) -> torch.Tensor:
    score = score.detach().cpu().float()
    finite = torch.isfinite(score)
    if not bool(finite.any()):
        return torch.zeros_like(score)
    valid = score[finite]
    lo = torch.quantile(valid, 0.05)
    hi = torch.quantile(valid, 0.95)
    if float(hi - lo) < 1e-8:
        return torch.zeros_like(score)
    return ((score - lo) / (hi - lo)).clamp(0.0, 1.0)


def _object_feature_consistency(
    evidence: Dict[str, Any],
    source_to_object: torch.Tensor,
    *,
    num_objects: int,
    chunk_size: int,
) -> torch.Tensor:
    rows = evidence.get("rows")
    cols = evidence.get("cols")
    vals = evidence.get("vals")
    features = evidence.get("proposal_features")
    if rows is None or cols is None or vals is None or not isinstance(features, torch.Tensor) or features.numel() == 0:
        return torch.zeros((num_objects,), dtype=torch.float32)

    rows = rows.detach().cpu().long()
    cols = cols.detach().cpu().long()
    vals = vals.detach().cpu().float().clamp_min(0.0)
    features = F.normalize(features.detach().cpu().float(), dim=1, eps=1e-6)
    dim = int(features.shape[1])
    feature_sum = torch.zeros((num_objects, dim), dtype=torch.float32)
    mass = torch.zeros((num_objects,), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, int(rows.numel()), step):
        end = min(start + step, int(rows.numel()))
        object_ids = source_to_object[rows[start:end]].long()
        weight = vals[start:end]
        feature_sum.index_add_(0, object_ids, features[cols[start:end]] * weight[:, None])
        mass.index_add_(0, object_ids, weight)
    mean_feature = feature_sum / mass.clamp_min(1e-8)[:, None]
    consistency = torch.linalg.norm(mean_feature, dim=1).clamp(0.0, 1.0)
    return torch.where(mass > 0, consistency, torch.zeros_like(consistency))


def _object_view_statistics(
    evidence: Dict[str, Any],
    source_to_object: torch.Tensor,
    *,
    num_objects: int,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = evidence.get("rows")
    cols = evidence.get("cols")
    vals = evidence.get("vals")
    if rows is None or cols is None or vals is None:
        zeros = torch.zeros((num_objects,), dtype=torch.float32)
        return zeros.long(), zeros

    view_ids, num_views = _proposal_view_ids(evidence)
    if num_views <= 0:
        zeros = torch.zeros((num_objects,), dtype=torch.float32)
        return zeros.long(), zeros

    rows = rows.detach().cpu().long()
    cols = cols.detach().cpu().long()
    vals = vals.detach().cpu().float().clamp_min(0.0)
    view_mass = torch.zeros((num_objects, num_views), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, int(rows.numel()), step):
        end = min(start + step, int(rows.numel()))
        local_views = view_ids[cols[start:end]]
        keep = local_views >= 0
        if not bool(keep.any()):
            continue
        object_ids = source_to_object[rows[start:end]][keep].long()
        local_views = local_views[keep].long()
        flat = object_ids * num_views + local_views
        view_mass.view(-1).index_add_(0, flat, vals[start:end][keep])

    active = view_mass > 1e-8
    support = active.sum(dim=1).long()
    probs = view_mass / view_mass.sum(dim=1, keepdim=True).clamp_min(1e-8)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1)
    denom = torch.log(support.float().clamp_min(2.0))
    entropy = torch.where(support > 1, (entropy / denom).clamp(0.0, 1.0), torch.zeros_like(entropy))
    return support, entropy.float()


def _object_mask_disagreement(
    evidence: Dict[str, Any],
    source_to_object: torch.Tensor,
    *,
    num_objects: int,
) -> torch.Tensor:
    rows = evidence.get("rows")
    cols = evidence.get("cols")
    vals = evidence.get("vals")
    if rows is None or cols is None or vals is None:
        return torch.zeros((num_objects,), dtype=torch.float32)

    view_ids, num_views = _proposal_view_ids(evidence)
    if num_views <= 0:
        return torch.zeros((num_objects,), dtype=torch.float32)

    rows = rows.detach().cpu().long()
    cols = cols.detach().cpu().long()
    vals = vals.detach().cpu().float().clamp_min(0.0)
    local_views = view_ids[cols.clamp(0, view_ids.numel() - 1)]
    keep = local_views >= 0
    if not bool(keep.any()):
        return torch.zeros((num_objects,), dtype=torch.float32)

    rows = rows[keep]
    vals = vals[keep]
    local_views = local_views[keep].long()
    source_view_key = rows * int(num_views) + local_views
    unique_key, inverse = torch.unique(source_view_key, sorted=False, return_inverse=True)
    sum_mass = torch.zeros((int(unique_key.numel()),), dtype=torch.float32)
    max_mass = torch.zeros((int(unique_key.numel()),), dtype=torch.float32)
    sum_mass.index_add_(0, inverse, vals)
    max_mass.scatter_reduce_(0, inverse, vals, reduce="amax", include_self=True)

    source_rows = (unique_key // int(num_views)).long()
    object_ids = source_to_object[source_rows].long()
    disagreement = (1.0 - max_mass / sum_mass.clamp_min(1e-8)).clamp(0.0, 1.0)
    return scatter_mean_1d(disagreement, object_ids, sum_mass, num_objects)


def _object_view_feature_consistency(
    evidence: Dict[str, Any],
    source_to_object: torch.Tensor,
    *,
    num_objects: int,
    chunk_size: int,
) -> torch.Tensor:
    rows = evidence.get("rows")
    cols = evidence.get("cols")
    vals = evidence.get("vals")
    features = evidence.get("proposal_features")
    if rows is None or cols is None or vals is None or not isinstance(features, torch.Tensor) or features.numel() == 0:
        return torch.zeros((num_objects,), dtype=torch.float32)

    view_ids, num_views = _proposal_view_ids(evidence)
    if num_views <= 0:
        return torch.zeros((num_objects,), dtype=torch.float32)

    rows = rows.detach().cpu().long()
    cols = cols.detach().cpu().long()
    vals = vals.detach().cpu().float().clamp_min(0.0)
    local_views = view_ids[cols.clamp(0, view_ids.numel() - 1)]
    keep = local_views >= 0
    if not bool(keep.any()):
        return torch.zeros((num_objects,), dtype=torch.float32)

    rows = rows[keep]
    cols = cols[keep]
    vals = vals[keep]
    object_ids = source_to_object[rows].long()
    local_views = local_views[keep].long()
    object_view_key = object_ids * int(num_views) + local_views
    unique_key, inverse = torch.unique(object_view_key, sorted=False, return_inverse=True)
    group_count = int(unique_key.numel())
    features = F.normalize(features.detach().cpu().float(), dim=1, eps=1e-6)
    dim = int(features.shape[1])
    group_sum = torch.zeros((group_count, dim), dtype=torch.float32)
    group_mass = torch.zeros((group_count,), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, int(vals.numel()), step):
        end = min(start + step, int(vals.numel()))
        ids = inverse[start:end]
        weight = vals[start:end]
        group_sum.index_add_(0, ids, features[cols[start:end]] * weight[:, None])
        group_mass.index_add_(0, ids, weight)

    group_proto = F.normalize(group_sum / group_mass.clamp_min(1e-8)[:, None], dim=1, eps=1e-6)
    group_objects = (unique_key // int(num_views)).long()
    object_sum = torch.zeros((num_objects, dim), dtype=torch.float32)
    object_mass = torch.zeros((num_objects,), dtype=torch.float32)
    object_sum.index_add_(0, group_objects, group_sum)
    object_mass.index_add_(0, group_objects, group_mass)
    object_proto = F.normalize(object_sum / object_mass.clamp_min(1e-8)[:, None], dim=1, eps=1e-6)
    similarity = (group_proto * object_proto[group_objects]).sum(dim=1).clamp(0.0, 1.0)
    return scatter_mean_1d(similarity, group_objects, group_mass, num_objects)


def _proposal_view_ids(evidence: Dict[str, Any]) -> tuple[torch.Tensor, int]:
    proposal_scores = evidence.get("proposal_scores")
    num_props = int(torch.as_tensor(proposal_scores).numel()) if proposal_scores is not None else 0
    cols = evidence.get("cols")
    if num_props <= 0 and cols is not None and int(torch.as_tensor(cols).numel()) > 0:
        num_props = int(torch.as_tensor(cols).max().item()) + 1
    view_ids = torch.full((num_props,), fill_value=-1, dtype=torch.long)
    view_to_id: dict[str, int] = {}
    for idx, item in enumerate(evidence.get("proposal_meta", [])[:num_props]):
        view = str(item.get("view", ""))
        if not view:
            continue
        view_id = view_to_id.setdefault(view, len(view_to_id))
        view_ids[idx] = int(view_id)
    return view_ids, len(view_to_id)

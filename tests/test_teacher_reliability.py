from __future__ import annotations

import torch

from src.association.reliability import (
    attach_object_teacher_reliability,
    compute_source_teacher_reliability,
)


def test_object_teacher_reliability_uses_view_and_feature_consistency():
    evidence = {
        "format": "osg_rdgs_evidence_v1",
        "num_gaussians": 6,
        "rows": torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 3]),
        "cols": torch.tensor([0, 0, 1, 2, 3, 3, 1, 1, 0]),
        "vals": torch.tensor([4.0, 3.5, 3.0, 1.0, 0.8, 0.7, 2.0, 1.5, 0.4]),
        "proposal_features": torch.nn.functional.normalize(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.9, 0.1, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ),
            dim=1,
        ),
        "proposal_scores": torch.tensor([0.95, 0.90, 0.30, 0.25]),
        "proposal_meta": [
            {"view": "v0"},
            {"view": "v1"},
            {"view": "v0"},
            {"view": "v1"},
        ],
        "visibility": torch.tensor([2.0, 2.0, 1.0, 1.0, 1.0, 1.0]),
        "visibility_mass": torch.tensor([6.0, 5.0, 3.0, 1.0, 0.8, 0.7]),
        "boundary_hits": torch.zeros(6),
    }
    units = {
        "num_units": 3,
        "assignment": torch.tensor([1, 1, 1, 2, 2, 2]),
        "assignment_score": torch.tensor([6.0, 5.0, 3.0, 1.0, 0.8, 0.7]),
        "second_assignment_score": torch.tensor([0.5, 0.5, 0.2, 0.9, 0.7, 0.6]),
        "boundary_probability": torch.tensor([0.05, 0.05, 0.10, 0.60, 0.70, 0.70]),
    }
    graph = {
        "format": "osg_rdgs_object_graph_v1",
        "num_gaussians": 6,
        "num_units": 3,
        "num_objects": 2,
        "source_to_object": torch.tensor([0, 0, 0, 1, 1, 1]),
        "unit_to_object": torch.tensor([0, 0, 1]),
        "object_sizes": torch.tensor([3, 3]),
        "object_boundary_probability": torch.tensor([0.05, 0.70]),
    }

    source_rel, stats = compute_source_teacher_reliability(
        evidence,
        units,
        units["boundary_probability"],
        evidence["visibility"],
        evidence["visibility_mass"],
        num_points=6,
        mode="basic",
    )
    upgraded = attach_object_teacher_reliability(graph, evidence, units, source_reliability=source_rel)

    assert stats["active_ratio"] > 0
    assert "object_teacher_reliability" in upgraded
    assert "object_teacher_feature_consistency" in upgraded
    assert "object_view_feature_consistency" in upgraded
    assert "object_mask_disagreement" in upgraded
    assert upgraded["object_view_support"].tolist() == [2, 2]
    assert upgraded["object_mask_disagreement"][1] > upgraded["object_mask_disagreement"][0]
    assert upgraded["object_view_feature_consistency"][0] > upgraded["object_view_feature_consistency"][1]
    assert upgraded["object_teacher_reliability"][0] > upgraded["object_teacher_reliability"][1]


def test_object_teacher_reliability_light_skips_heavy_view_fields():
    evidence = {
        "format": "osg_rdgs_evidence_v1",
        "num_gaussians": 4,
        "rows": torch.tensor([0, 1, 2, 3]),
        "cols": torch.tensor([0, 0, 1, 1]),
        "vals": torch.tensor([1.0, 1.0, 1.0, 1.0]),
        "proposal_scores": torch.tensor([1.0, 0.5]),
        "visibility": torch.ones(4),
        "visibility_mass": torch.ones(4),
    }
    units = {
        "num_units": 2,
        "assignment": torch.tensor([0, 0, 1, 1]),
        "assignment_score": torch.ones(4),
        "second_assignment_score": torch.zeros(4),
        "boundary_probability": torch.zeros(4),
    }
    graph = {
        "format": "osg_rdgs_object_graph_v1",
        "num_gaussians": 4,
        "num_units": 2,
        "num_objects": 2,
        "source_to_object": torch.tensor([0, 0, 1, 1]),
        "unit_to_object": torch.tensor([0, 1]),
        "object_sizes": torch.tensor([2, 2]),
        "object_boundary_probability": torch.zeros(2),
    }

    upgraded = attach_object_teacher_reliability(graph, evidence, units, mode="light")

    assert upgraded["teacher_reliability_config"]["mode"] == "object_light_v1"
    assert "object_teacher_reliability" in upgraded
    assert "object_view_feature_consistency" not in upgraded
    assert "object_mask_disagreement" not in upgraded
    assert "object_view_support" not in upgraded

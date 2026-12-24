from __future__ import annotations

import pytest
import torch
import numpy as np
from plyfile import PlyData, PlyElement

from src.io.gaussian import GaussianCloud
from src.io.source_features import load_source_feature_payload, save_source_feature_payload
from src.models.source_feature_field import L2NormalizedFeatureModel, SourceFeatureModel
from src.supergaussian.clustering import build_units
from src.supergaussian.object_graph import ObjectGraphConfig, build_object_graph


def test_source_feature_loader_supports_new_legacy_and_tensor_payloads(tmp_path):
    features = torch.tensor([[3.0, 4.0], [1.0, 0.0]], dtype=torch.float32)
    new_path = tmp_path / "source.pt"
    save_source_feature_payload(
        new_path,
        features=features,
        weight_sum=torch.tensor([2.0, 1.0]),
        valid=torch.tensor([True, False]),
        source={"kind": "unit-test"},
        save_float32=True,
    )
    loaded = load_source_feature_payload(new_path, expected=2)
    assert loaded["format"] == "acgaussian_source_gaussian_features_v1"
    torch.testing.assert_close(loaded["features"][0], torch.tensor([0.6, 0.8]))
    torch.testing.assert_close(loaded["features"][1], torch.zeros(2))
    assert loaded["valid"].tolist() == [True, False]

    legacy_path = tmp_path / "legacy_dense.pt"
    torch.save(
        {
            "format": "osg_rdgs_dense_gaussian_features_v1",
            "features": features.half(),
            "weight_sum": torch.tensor([1.0, 0.0]),
            "valid": torch.tensor([True, False]),
        },
        legacy_path,
    )
    legacy = load_source_feature_payload(legacy_path, expected=2)
    torch.testing.assert_close(legacy["features"][0], torch.tensor([0.6, 0.8]))
    assert legacy["valid"].tolist() == [True, False]

    tensor_path = tmp_path / "tensor.pt"
    torch.save(features, tensor_path)
    tensor = load_source_feature_payload(tensor_path, expected=2)
    assert tensor["features"].shape == (2, 2)
    assert tensor["valid"].tolist() == [True, True]


def test_source_feature_loader_rejects_invalid_shapes_and_allows_zero_valid(tmp_path):
    bad_path = tmp_path / "bad.pt"
    torch.save(torch.zeros((2, 2, 2)), bad_path)
    with pytest.raises(ValueError, match="shape"):
        load_source_feature_payload(bad_path)

    zero_path = tmp_path / "zero.pt"
    save_source_feature_payload(
        zero_path,
        features=torch.ones((3, 2)),
        weight_sum=torch.zeros(3),
        valid=torch.zeros(3, dtype=torch.bool),
    )
    payload = load_source_feature_payload(zero_path, expected=3)
    assert int(payload["valid"].sum()) == 0
    torch.testing.assert_close(payload["features"], torch.zeros((3, 2)))


def test_source_feature_loader_supports_feature3dgs_semantic_ply(tmp_path):
    path = tmp_path / "feature3dgs.ply"
    vertex = np.empty(
        2,
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("opacity", "f4"),
            ("semantic_0", "f4"),
            ("semantic_1", "f4"),
            ("semantic_2", "f4"),
        ],
    )
    vertex["x"] = [0.0, 1.0]
    vertex["y"] = [0.0, 1.0]
    vertex["z"] = [0.0, 1.0]
    vertex["opacity"] = [0.5, 0.5]
    vertex["semantic_0"] = [3.0, 0.0]
    vertex["semantic_1"] = [4.0, 0.0]
    vertex["semantic_2"] = [0.0, 2.0]
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(path)

    payload = load_source_feature_payload(path, expected=2)
    assert payload["feature_dim"] == 3
    assert payload["source"]["input_format"] == "feature3dgs_semantic_ply_v1"
    assert payload["source"]["semantic_storage_bytes"] == 2 * 3 * 4
    torch.testing.assert_close(payload["features"], torch.tensor([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]]))


def test_l2_normalized_feature_model_normalizes_per_gaussian_features():
    source = SourceFeatureModel(torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]))
    model = L2NormalizedFeatureModel(source)

    features = model.semantic_for(torch.tensor([0, 1]))

    torch.testing.assert_close(features[0], torch.tensor([0.6, 0.8, 0.0]))
    torch.testing.assert_close(features[1], torch.zeros(3))


def test_build_units_requires_dense_proposal_features():
    evidence = {
        "format": "osg_rdgs_evidence_v1",
        "num_gaussians": 4,
        "rows": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        "cols": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "vals": torch.ones(4),
        "proposal_scores": torch.ones(2),
        "proposal_meta": [{"view": "v0"}, {"view": "v1"}],
        "visibility": torch.ones(4),
        "boundary_hits": torch.zeros(4),
    }
    with pytest.raises(ValueError, match="proposal_features"):
        build_units(
            evidence,
            min_unit_size=1,
            feature_cosine_threshold=1.01,
            max_feature_pairs=8,
        )


def test_build_units_uses_dense_proposal_features():
    evidence = {
        "format": "osg_rdgs_evidence_v1",
        "num_gaussians": 4,
        "rows": torch.tensor([0, 1, 2, 3], dtype=torch.long),
        "cols": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "vals": torch.ones(4),
        "proposal_features": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "proposal_scores": torch.ones(2),
        "proposal_meta": [{"view": "v0"}, {"view": "v1"}],
        "visibility": torch.ones(4),
        "boundary_hits": torch.zeros(4),
    }
    units = build_units(
        evidence,
        min_unit_size=1,
        feature_cosine_threshold=1.01,
        max_feature_pairs=8,
    )
    assert units["unit_builder"]["feature_source"] == "proposal-features"
    torch.testing.assert_close(units["unit_prototypes"][1], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(units["unit_prototypes"][2], torch.tensor([0.0, 1.0]))


def test_object_graph_requires_proposal_feature_units(tmp_path):
    gaussians = GaussianCloud(
        xyz=torch.tensor(
            [
                [0.00, 0.0, 0.0],
                [0.01, 0.0, 0.0],
                [0.02, 0.0, 0.0],
                [0.03, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
    )
    ply_path = tmp_path / "cloud.ply"
    gaussians.save_ply(ply_path)
    evidence_path = tmp_path / "evidence.pt"
    torch.save(
        {
            "format": "osg_rdgs_evidence_v1",
            "num_gaussians": 4,
            "rows": torch.arange(4),
            "cols": torch.arange(4),
            "vals": torch.ones(4),
            "visibility": torch.ones(4),
            "visibility_mass": torch.ones(4),
            "boundary_hits": torch.zeros(4),
            "proposal_scores": torch.ones(4),
        },
        evidence_path,
    )
    units = {
        "format": "osg_rdgs_units_v1",
        "num_gaussians": 4,
        "num_units": 2,
        "assignment": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "boundary_probability": torch.zeros(4),
        "unit_prototypes": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "unit_sizes": torch.tensor([2, 2]),
        "neighbor_edges": torch.tensor([[1, 2]], dtype=torch.long),
        "neighbor_distances": torch.tensor([0.01], dtype=torch.float32),
        "unit_builder": {"feature_source": "proposal-features"},
    }
    cfg = ObjectGraphConfig(feature_cosine_threshold=0.9, min_edge_count=1, min_merge_score=0.8, reliability_mode="off")

    graph = build_object_graph(gaussians=ply_path, evidence=evidence_path, units=units, cfg=cfg)
    assert graph["num_objects"] == 2
    assert graph["config"]["feature_source"] == "proposal-features"

    units_without_prototypes = dict(units)
    units_without_prototypes["unit_prototypes"] = torch.empty((2, 0))
    with pytest.raises(ValueError, match="unit_prototypes"):
        build_object_graph(gaussians=ply_path, evidence=evidence_path, units=units_without_prototypes, cfg=cfg)

    units_from_source = dict(units)
    units_from_source["unit_builder"] = {"feature_source": "source-features"}
    with pytest.raises(ValueError, match="proposal-derived"):
        build_object_graph(gaussians=ply_path, evidence=evidence_path, units=units_from_source, cfg=cfg)

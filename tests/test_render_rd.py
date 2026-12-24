from __future__ import annotations

import torch
import torch.nn.functional as F

from src.compression.render_rd import (
    apply_render_importance_to_weights,
    make_random_projection,
    render_feature_map_loss,
    render_rd_context_from_cache,
    weighted_projected_group_distortion,
)


def test_random_projection_is_deterministic_and_orthonormal():
    first = make_random_projection(8, 4, seed=7)
    second = make_random_projection(8, 4, seed=7)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first @ first.t(), torch.eye(4), atol=1e-5, rtol=1e-5)


def test_projected_group_distortion_is_zero_for_matching_groups():
    features = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), dim=1)
    projection = torch.eye(2)
    cache = {
        "format": "acgaussian_render_rd_cache_v1",
        "num_gaussians": 3,
        "source_feature_dim": 2,
        "projection": projection,
        "source_projected_features": features,
        "render_importance": torch.ones(3),
        "views": [],
    }
    context = render_rd_context_from_cache(cache, source_features=features, distortion_weight=1.0)
    group_ids = torch.arange(3)
    means = features.clone()

    def decoder(_model, rows, *, device, chunk_size):
        return F.normalize(rows, dim=1)

    dist = weighted_projected_group_distortion(
        decoder_model=object(),
        decoder=decoder,
        means=means,
        group_ids=group_ids,
        weights=torch.ones(3),
        render_context=context,
        decode_device=torch.device("cpu"),
        decode_chunk_size=8,
    )
    torch.testing.assert_close(dist, torch.zeros(3), atol=1e-6, rtol=1e-6)


def test_projected_group_distortion_increases_for_wrong_groups():
    features = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=1)
    cache = {
        "format": "acgaussian_render_rd_cache_v1",
        "num_gaussians": 2,
        "source_feature_dim": 2,
        "projection": torch.eye(2),
        "source_projected_features": features,
        "render_importance": torch.ones(2),
        "views": [],
    }
    context = render_rd_context_from_cache(cache, source_features=features, distortion_weight=1.0)

    def decoder(_model, rows, *, device, chunk_size):
        return F.normalize(rows, dim=1)

    dist = weighted_projected_group_distortion(
        decoder_model=object(),
        decoder=decoder,
        means=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        group_ids=torch.arange(2),
        weights=torch.ones(2),
        render_context=context,
        decode_device=torch.device("cpu"),
        decode_chunk_size=8,
    )
    assert float(dist.sum()) > 1.5


def test_render_importance_reweights_without_changing_total_mass():
    weights = torch.ones(4)
    context = {
        "render_importance": torch.tensor([0.0, 1.0, 3.0, 9.0]),
        "distortion_weight": 1.0,
    }
    adjusted = apply_render_importance_to_weights(weights, context, strength=2.0)
    torch.testing.assert_close(adjusted.sum(), weights.sum())
    assert adjusted[-1] > adjusted[0]


def test_render_feature_map_loss_detects_map_changes():
    target = F.normalize(torch.randn(3, 4, 4), dim=0)
    alpha = torch.ones(4, 4)
    same = render_feature_map_loss(target, target, alpha)
    changed = render_feature_map_loss(-target, target, alpha)
    assert float(same) < 1e-6
    assert float(changed) > 1.0

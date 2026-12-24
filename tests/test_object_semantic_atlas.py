from __future__ import annotations

import torch

from scripts.compact import _quantize_residual_latents
from src.models.object_semantic_atlas import encode_index_tensor_zlib
from src.models.object_semantic_atlas import ObjectSemanticAtlasModel
from src.models.checkpoint import load_semantic_layer_model
from scripts.build_semantic_atlas import build_atlas_partition
from scripts.build_semantic_atlas import build_semantic_saliency_weights
from scripts.build_semantic_atlas import materialize_adaptive_blocks
from scripts.build_semantic_atlas import fit_residual_layer
from scripts.build_semantic_atlas import residual_values_from_layer


def test_object_semantic_atlas_decodes_source_bound_residual_layers(tmp_path):
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    object_latents = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    decoder_state = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2)}
    residual_layers = [
        {
            "object_offsets": torch.tensor([0, 2, 4], dtype=torch.long),
            "assignment": torch.tensor([0, 1, 0, 1], dtype=torch.long),
            "tokens": torch.tensor(
                [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 0.0],
                    [0.0, 1.0],
                ],
                dtype=torch.float32,
            ),
        }
    ]
    model = ObjectSemanticAtlasModel(
        source_to_object,
        object_latents,
        decoder_state,
        feature_dim=2,
        hidden_dims=[],
        residual_layers=residual_layers,
    )

    latents = model.latent_for(torch.arange(4))
    torch.testing.assert_close(latents, torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 2.0]]))
    assert model.num_source_gaussians == 4
    assert model.prototypes.shape == (2, 2)

    checkpoint = tmp_path / "atlas.pt"
    payload = model.checkpoint()
    assert "source_to_object_codec" in payload
    assert "assignment_codec" in payload["residual_layers"][0]
    torch.save(payload, checkpoint)
    loaded = load_semantic_layer_model(checkpoint)
    torch.testing.assert_close(loaded.latent_for(torch.arange(4)), latents)


def test_object_semantic_atlas_supports_zero_residual_blocks(tmp_path):
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    object_latents = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    decoder_state = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2)}
    model = ObjectSemanticAtlasModel(
        source_to_object,
        object_latents,
        decoder_state,
        feature_dim=2,
        hidden_dims=[],
        residual_layers=[
            {
                "object_offsets": torch.tensor([0, 0, 0], dtype=torch.long),
                "assignment": torch.tensor([-1, -1, -1, -1], dtype=torch.long),
                "tokens": torch.empty((0, 2), dtype=torch.float32),
            }
        ],
    )
    torch.testing.assert_close(model.latent_for(torch.arange(4)), object_latents[source_to_object])

    checkpoint = tmp_path / "atlas_zero.pt"
    torch.save(model.checkpoint(), checkpoint)
    loaded = load_semantic_layer_model(checkpoint)
    torch.testing.assert_close(loaded.latent_for(torch.arange(4)), object_latents[source_to_object])


def test_residual_fitter_gates_low_energy_blocks():
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    residual = torch.zeros((4, 3), dtype=torch.float32)
    weights = torch.ones((4,), dtype=torch.float32)
    layer, report = fit_residual_layer(
        residual,
        source_to_object,
        weights,
        num_objects=2,
        max_tokens_per_object=4,
        rd_lambda=0.01,
        object_min_units=1,
        kmeans_iters=2,
    )
    assert int(report["total_tokens"]) == 0
    assert int(report["active_blocks"]) == 0
    assert int(report["zero_residual_blocks"]) == 2
    torch.testing.assert_close(residual_values_from_layer(layer, source_to_object), residual)


def test_object_semantic_atlas_loads_v1_checkpoint(tmp_path):
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    object_latents = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    decoder_state = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2)}
    payload = {
        "format": "osg_rdgs_object_semantic_atlas_v1",
        "source_to_object_codec": encode_index_tensor_zlib(source_to_object),
        "num_source_gaussians": 4,
        "num_objects": 2,
        "object_latents": object_latents,
        "decoder_state": decoder_state,
        "feature_dim": 2,
        "hidden_dims": [],
        "residual_layers": [
            {
                "assignment_codec": encode_index_tensor_zlib(torch.tensor([0, 1, 0, 1], dtype=torch.long)),
                "object_offsets": torch.tensor([0, 2, 4], dtype=torch.long),
                "tokens": torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]),
            }
        ],
    }
    checkpoint = tmp_path / "atlas_v1.pt"
    torch.save(payload, checkpoint)
    loaded = load_semantic_layer_model(checkpoint)
    torch.testing.assert_close(
        loaded.latent_for(torch.arange(4)),
        torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [0.0, 2.0]]),
    )


def test_object_semantic_atlas_morton_assignment_roundtrip(tmp_path):
    source_to_object = torch.arange(32, dtype=torch.long) % 4
    object_latents = torch.randn(4, 2)
    decoder_state = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2)}
    source_xyz = torch.stack(
        [
            torch.arange(32, dtype=torch.float32),
            torch.arange(32, dtype=torch.float32) % 5,
            torch.zeros((32,), dtype=torch.float32),
        ],
        dim=1,
    )
    model = ObjectSemanticAtlasModel(
        source_to_object,
        object_latents,
        decoder_state,
        feature_dim=2,
        hidden_dims=[],
    )
    checkpoint = tmp_path / "atlas_morton.pt"
    payload = model.checkpoint(source_xyz=source_xyz)
    assert payload["source_to_object_codec"]["codec"] == "morton-rle-zlib-index-v1"
    torch.save(payload, checkpoint)
    loaded = load_semantic_layer_model(checkpoint, source_xyz=source_xyz)
    torch.testing.assert_close(loaded.latent_for(torch.arange(32)), object_latents[source_to_object])


def test_object_semantic_atlas_compact_quantizes_residual_tokens(tmp_path):
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    object_latents = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    decoder_state = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2)}
    model = ObjectSemanticAtlasModel(
        source_to_object,
        object_latents,
        decoder_state,
        feature_dim=2,
        hidden_dims=[],
        residual_layers=[
            {
                "object_offsets": torch.tensor([0, 2, 4], dtype=torch.long),
                "assignment": torch.tensor([0, 1, 0, 1], dtype=torch.long),
                "tokens": torch.tensor([[0.0, 0.0], [0.25, 0.0], [0.0, 0.0], [0.0, 0.25]]),
            }
        ],
    )
    compact = _quantize_residual_latents(model.checkpoint(), bits=8)
    layer = compact["residual_layers"][0]
    assert "tokens" not in layer
    assert layer["tokens_quantized"].dtype == torch.uint8
    checkpoint = tmp_path / "atlas_quantized.pt"
    torch.save(compact, checkpoint)
    loaded = load_semantic_layer_model(checkpoint)
    torch.testing.assert_close(
        loaded.latent_for(torch.arange(4)),
        model.latent_for(torch.arange(4)),
        atol=2e-3,
        rtol=2e-3,
    )


def test_materialize_adaptive_blocks_supports_partial_unit_splits():
    source_to_unit = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    source_to_object = torch.zeros((6,), dtype=torch.long)
    unit_to_object = torch.zeros((3,), dtype=torch.long)
    active_units = torch.tensor([0, 1, 2], dtype=torch.long)
    split_units = torch.tensor([False, True, False])

    source_to_block, blocks_from_objects, blocks_from_units = materialize_adaptive_blocks(
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        unit_to_object=unit_to_object,
        active_units=active_units,
        split_units=split_units,
        num_objects=1,
    )

    assert blocks_from_objects == 1
    assert blocks_from_units == 1
    assert source_to_block.tolist() == [0, 0, 1, 1, 0, 0]


def test_adaptive_rd_partition_selects_fewer_than_all_units_under_budget():
    num_units = 200
    source_to_unit = torch.arange(num_units, dtype=torch.long).repeat_interleave(3)
    unit_to_object = (torch.arange(num_units, dtype=torch.long) // 10).long()
    source_to_object = unit_to_object[source_to_unit]
    centers = torch.stack(
        [
            torch.arange(num_units, dtype=torch.float32),
            (torch.arange(num_units, dtype=torch.float32) % 7.0) * 3.0,
        ],
        dim=1,
    )
    target_latents = centers[source_to_unit]
    weights = torch.ones((source_to_unit.numel(),), dtype=torch.float32)
    source_to_block, report = build_atlas_partition(
        partition_mode="adaptive-rd",
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        graph={"num_objects": 20, "unit_to_object": unit_to_object},
        units={"num_units": num_units},
        target_latents=target_latents,
        weights=weights,
        latent_dim=2,
        rd_lambda=0.01,
        num_residual_layers=1,
        residual_tokens_per_object=4,
        block_budget_scale=0.8,
        partition_kmeans_iters=2,
        source_features=torch.nn.functional.normalize(target_latents, dim=1),
    )
    assert int(report["num_blocks"]) <= int(report["block_budget"])
    assert int(report["num_blocks"]) < num_units
    assert int(report["num_blocks"]) > 20
    assert int(source_to_block.numel()) == int(source_to_unit.numel())


def test_adaptive_rd_partition_coalesces_overfragmented_object_roots():
    num_units = 180
    source_to_unit = torch.arange(num_units, dtype=torch.long).repeat_interleave(2)
    unit_to_object = torch.arange(num_units, dtype=torch.long)
    source_to_object = unit_to_object[source_to_unit]
    target_latents = torch.stack(
        [
            torch.sin(torch.arange(num_units, dtype=torch.float32) / 9.0),
            torch.cos(torch.arange(num_units, dtype=torch.float32) / 11.0),
        ],
        dim=1,
    )[source_to_unit]
    source_to_block, report = build_atlas_partition(
        partition_mode="adaptive-rd",
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        graph={"num_objects": num_units, "unit_to_object": unit_to_object},
        units={"num_units": num_units},
        target_latents=target_latents,
        weights=torch.ones((source_to_unit.numel(),), dtype=torch.float32),
        latent_dim=2,
        rd_lambda=0.01,
        num_residual_layers=1,
        residual_tokens_per_object=4,
        block_budget_scale=1.5,
        partition_kmeans_iters=2,
        distortion_mode="latent-mse",
        source_features=torch.nn.functional.normalize(target_latents, dim=1),
    )
    assert int(report["num_graph_objects"]) == num_units
    assert int(report["root_block_budget"]) < int(report["block_budget"])
    assert int(report["num_coalesced_objects"]) > 0
    assert int(report["num_blocks"]) <= 64
    assert int(source_to_block.numel()) == int(source_to_unit.numel())


def test_open_vocab_saliency_handles_zero_visibility_and_balances_objects():
    visibility = torch.tensor([100.0, 100.0, 1.0, 0.0], dtype=torch.float32)
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    latents = torch.tensor([[1.0, 0.0], [1.1, 0.0], [0.0, 1.0], [0.0, 1.4]], dtype=torch.float32)
    source_features = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.2, 0.8]], dtype=torch.float32),
        dim=1,
    )
    weights, report = build_semantic_saliency_weights(
        visibility,
        source_to_object=source_to_object,
        source_to_unit=None,
        graph=None,
        units={"boundary_probability": torch.tensor([0.0, 0.2, 0.8, 1.0])},
        source_features=source_features,
        mode="open-vocab-rd",
        rarity_weight=0.6,
        boundary_weight=0.25,
        low_visibility_weight=0.15,
        object_balance_power=0.5,
    )

    assert int(report["semantic_saliency_enabled"]) == 1
    assert torch.isfinite(weights).all()
    assert (weights > 0).all()
    original_mass = torch.zeros(2).index_add_(0, source_to_object, visibility.clamp_min(1e-8))
    balanced_mass = torch.zeros(2).index_add_(0, source_to_object, weights)
    assert float(balanced_mass[0] / balanced_mass[1]) < float(original_mass[0] / original_mass[1])
    torch.testing.assert_close(weights.sum(), visibility.clamp_min(1e-8).sum(), rtol=1e-5, atol=1e-5)


def test_open_vocab_rd_coalescing_protects_high_distortion_roots():
    num_units = 120
    source_to_unit = torch.arange(num_units, dtype=torch.long).repeat_interleave(2)
    unit_to_object = torch.arange(num_units, dtype=torch.long)
    source_to_object = unit_to_object[source_to_unit]
    centers = torch.stack([torch.arange(num_units, dtype=torch.float32), torch.zeros(num_units)], dim=1)
    target_latents = centers[source_to_unit] * 10.0
    source_to_block, report = build_atlas_partition(
        partition_mode="adaptive-rd",
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        graph={"num_objects": num_units, "unit_to_object": unit_to_object},
        units={"num_units": num_units},
        target_latents=target_latents,
        weights=torch.ones((source_to_unit.numel(),), dtype=torch.float32),
        latent_dim=2,
        rd_lambda=0.01,
        num_residual_layers=1,
        residual_tokens_per_object=4,
        block_budget_scale=1.0,
        partition_kmeans_iters=2,
        distortion_mode="open-vocab-rd",
        source_features=torch.nn.functional.normalize(target_latents, dim=1),
    )

    forced_coalesced = int(report["num_graph_objects"]) - int(report["root_block_budget"])
    assert int(report["rd_protected_roots"]) > 0
    assert int(report["num_coalesced_objects"]) < forced_coalesced
    assert int(source_to_block.numel()) == int(source_to_unit.numel())


def test_open_vocab_rd_coalescing_still_merges_low_distortion_roots():
    num_units = 120
    source_to_unit = torch.arange(num_units, dtype=torch.long).repeat_interleave(2)
    unit_to_object = torch.arange(num_units, dtype=torch.long)
    source_to_object = unit_to_object[source_to_unit]
    target_latents = torch.zeros((source_to_unit.numel(), 2), dtype=torch.float32)
    _, report = build_atlas_partition(
        partition_mode="adaptive-rd",
        source_to_object=source_to_object,
        source_to_unit=source_to_unit,
        graph={"num_objects": num_units, "unit_to_object": unit_to_object},
        units={"num_units": num_units},
        target_latents=target_latents,
        weights=torch.ones((source_to_unit.numel(),), dtype=torch.float32),
        latent_dim=2,
        rd_lambda=0.01,
        num_residual_layers=1,
        residual_tokens_per_object=4,
        block_budget_scale=1.0,
        partition_kmeans_iters=2,
        distortion_mode="open-vocab-rd",
        source_features=torch.ones_like(target_latents),
    )

    assert int(report["rd_protected_roots"]) == 0
    assert int(report["num_coalesced_objects"]) > 0
    assert int(report["num_blocks"]) <= int(report["block_budget"])

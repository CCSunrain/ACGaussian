from __future__ import annotations

import torch

from src.io.gaussian import GaussianCloud
from src.io.source_features import load_source_feature_payload, save_source_feature_payload
from src.models.object_semantic_atlas import ObjectSemanticAtlasModel
from src.models.source_feature_field import SourceFeatureModel, decode_model_to_source_features
from src.models.source_feature_field import load_and_decode_atlas_to_source_features


def _tiny_atlas() -> tuple[ObjectSemanticAtlasModel, torch.Tensor]:
    source_to_object = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    object_latents = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    decoder_state = {"0.weight": torch.eye(2), "0.bias": torch.zeros(2)}
    source_xyz = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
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
        ],
    )
    return model, source_xyz


def test_decode_model_to_source_features_matches_semantic_for():
    model, _ = _tiny_atlas()
    decoded = decode_model_to_source_features(model, num_sources=4, device="cpu", chunk_size=2, dtype=torch.float32)
    expected = model.semantic_for(torch.arange(4))
    torch.testing.assert_close(decoded.features, expected)
    assert decoded.report["num_source_gaussians"] == 4
    assert decoded.report["feature_dim"] == 2
    assert decoded.report["feature_memory_bytes"] == decoded.features.numel() * decoded.features.element_size()


def test_load_and_decode_supports_morton_checkpoint_and_fp16_payload(tmp_path):
    model, source_xyz = _tiny_atlas()
    checkpoint = tmp_path / "semantic_atlas_compact_fp16.pt"
    torch.save(model.checkpoint(source_xyz=source_xyz), checkpoint)
    cloud = GaussianCloud(xyz=source_xyz)

    loaded, decoded, report = load_and_decode_atlas_to_source_features(
        model_path=checkpoint,
        gaussians=cloud,
        device="cpu",
        chunk_size=3,
        dtype=torch.float16,
    )
    assert decoded.features.dtype == torch.float16
    torch.testing.assert_close(decoded.features.float(), loaded.semantic_for(torch.arange(4)), atol=1e-3, rtol=1e-3)
    assert report["decode_before_render"] is True
    assert report["decode_seconds"] >= report["feature_decode_seconds"] >= 0.0

    output = tmp_path / "decoded_source_features.pt"
    save_source_feature_payload(
        output,
        features=decoded.features.cpu(),
        weight_sum=torch.ones(4),
        valid=torch.ones(4, dtype=torch.bool),
        source={"type": "decoded_acgaussian_atlas", "decode_seconds": report["decode_seconds"]},
        normalize=False,
    )
    payload = load_source_feature_payload(output, expected=4)
    assert payload["format"] == "acgaussian_source_gaussian_features_v1"
    assert payload["source"]["type"] == "decoded_acgaussian_atlas"


def test_source_feature_model_is_source_bound():
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16)
    model = SourceFeatureModel(features, device="cpu")
    assert model.num_source_gaussians == 2
    assert model.feature_dim == 2
    torch.testing.assert_close(model.semantic_for(torch.tensor([1, 0])), features[[1, 0]])

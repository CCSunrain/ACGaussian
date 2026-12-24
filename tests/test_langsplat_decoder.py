from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.langsplat_decoder import decode_langsplat_feature_map, load_langsplat_decoder


def test_langsplat_decoder_loads_official_autoencoder_checkpoint(tmp_path) -> None:
    path = tmp_path / "best_ckpt.pth"
    first_weight = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 12.0
    first_bias = torch.arange(4, dtype=torch.float32) / 10.0
    second_weight = torch.arange(24, dtype=torch.float32).reshape(6, 4) / 24.0
    second_bias = torch.arange(6, dtype=torch.float32) / 10.0
    torch.save(
        {
            "encoder.0.weight": torch.ones((3, 6)),
            "decoder.0.weight": first_weight,
            "decoder.0.bias": first_bias,
            "decoder.2.weight": second_weight,
            "decoder.2.bias": second_bias,
        },
        path,
    )

    decoder = load_langsplat_decoder(path, device="cpu")
    feature_map = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2) / 12.0
    actual = decode_langsplat_feature_map(feature_map, decoder, chunk_pixels=2)

    flat = feature_map.permute(1, 2, 0).reshape(-1, 3)
    expected = F.normalize(F.linear(F.relu(F.linear(flat, first_weight, first_bias)), second_weight, second_bias), dim=-1)
    expected = expected.reshape(2, 2, 6).permute(2, 0, 1)
    torch.testing.assert_close(actual, expected)

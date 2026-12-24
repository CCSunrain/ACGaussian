from __future__ import annotations

import torch

from src.models.feature3dgs_decoder import decode_feature3dgs_feature_map, load_feature3dgs_decoder


def test_feature3dgs_decoder_loads_speedup_checkpoint(tmp_path) -> None:
    path = tmp_path / "decoder_chkpnt30000.pth"
    weight = torch.arange(24, dtype=torch.float32).reshape(6, 4, 1, 1) / 24.0
    bias = torch.arange(6, dtype=torch.float32) / 10.0
    torch.save({"conv.weight": weight, "conv.bias": bias}, path)

    decoder = load_feature3dgs_decoder(path, device="cpu")
    feature_map = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2) / 16.0

    actual = decode_feature3dgs_feature_map(feature_map, decoder)
    expected = torch.nn.functional.conv2d(feature_map.unsqueeze(0), weight, bias).squeeze(0)
    torch.testing.assert_close(actual, expected)

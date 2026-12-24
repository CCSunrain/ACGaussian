from __future__ import annotations

import torch

from scripts.prepare_langsplat_source_features import parse_langsplat_checkpoint


def test_parse_langsplat_checkpoint_extracts_language_latents() -> None:
    model_args = [None] * 13
    model_args[7] = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    parsed, iteration = parse_langsplat_checkpoint((tuple(model_args), 30000))

    assert iteration == 30000
    torch.testing.assert_close(parsed[7], model_args[7])

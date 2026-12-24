from __future__ import annotations

import torch

from scripts.experiments.lerf_ovs.eval_langsplat import source_semantic_storage_size
from src.io.source_features import save_source_feature_payload


def test_lerf_semantic_source_storage_uses_original_field_bytes(tmp_path) -> None:
    output = tmp_path / "source_features.pt"
    save_source_feature_payload(
        output,
        features=torch.randn(5, 3),
        source={"semantic_storage_bytes": 5 * 3 * 4},
        normalize=False,
    )

    assert source_semantic_storage_size(output) == 60

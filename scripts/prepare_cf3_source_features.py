#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

from src.io.source_features import save_source_feature_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a CF3 feature_field.ply into an ACGaussian source feature payload.")
    parser.add_argument("--feature-field", required=True, help="CF3 point_cloud/iteration_x/feature_field.ply")
    parser.add_argument("--output", required=True)
    parser.add_argument("--save-float32", action="store_true")
    args = parser.parse_args()

    feature_field = Path(args.feature_field).expanduser().resolve()
    features = load_cf3_latents(feature_field)
    payload = save_source_feature_payload(
        args.output,
        features=features,
        weight_sum=torch.ones((features.shape[0],), dtype=torch.float32),
        valid=torch.ones((features.shape[0],), dtype=torch.bool),
        source={
            "kind": "cf3_feature_field",
            "input": str(feature_field),
            "semantic_storage_bytes": int(feature_field.stat().st_size),
            "feature_storage_dtype": str(features.dtype).replace("torch.", ""),
            "storage_note": "Count the on-disk CF3 feature_field.ply as the uncompressed feature-field storage.",
            "note": "Raw CF3 f_dc_0..2 latent features; not L2-normalized.",
        },
        normalize=False,
        save_float32=bool(args.save_float32),
    )
    meta = {
        "output": str(Path(args.output).expanduser().resolve()),
        "feature_field": str(feature_field),
        "num_gaussians": int(payload["num_gaussians"]),
        "feature_dim": int(payload["feature_dim"]),
        "format": payload["format"],
    }
    Path(args.output).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def load_cf3_latents(path: Path) -> torch.Tensor:
    ply = PlyData.read(str(path))
    vertex = ply["vertex"]
    names = vertex.data.dtype.names or ()
    fields = [f"f_dc_{idx}" for idx in range(3)]
    missing = [name for name in fields if name not in names]
    if missing:
        raise KeyError(f"CF3 feature field is missing fields {missing}: {path}")
    features = np.stack([np.asarray(vertex[name], dtype=np.float32) for name in fields], axis=1)
    return torch.from_numpy(features).float()


if __name__ == "__main__":
    main()

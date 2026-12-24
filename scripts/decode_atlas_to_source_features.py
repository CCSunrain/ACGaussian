#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.io.gaussian import GaussianCloud
from src.io.source_features import save_source_feature_payload
from src.models.source_feature_field import load_and_decode_atlas_to_source_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode an ACGaussian atlas bitstream into source Gaussian features.")
    parser.add_argument("--gaussians", required=True, help="Source 3DGS PLY used to load Morton-coded assignments.")
    parser.add_argument("--model", required=True, help="semantic_atlas_compact_fp16.pt checkpoint.")
    parser.add_argument("--output", required=True, help="Output source_gaussian_features.pt payload.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=262144)
    parser.add_argument("--save-float32", action="store_true", help="Save decoded features as fp32 instead of fp16.")
    args = parser.parse_args()

    gaussians_path = Path(args.gaussians).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    cloud = GaussianCloud.load_ply(gaussians_path)
    _, decoded, report = load_and_decode_atlas_to_source_features(
        model_path=model_path,
        gaussians=cloud,
        device=args.device,
        chunk_size=args.chunk_size,
        dtype=torch.float32 if args.save_float32 else torch.float16,
    )
    features = decoded.features.detach().cpu()
    valid = torch.ones((features.shape[0],), dtype=torch.bool)
    weight_sum = torch.ones((features.shape[0],), dtype=torch.float32)
    source = {
        "type": "decoded_acgaussian_atlas",
        "model": str(model_path),
        "gaussians": str(gaussians_path),
        "decode_seconds": float(report["decode_seconds"]),
        "model_load_seconds": float(report["model_load_seconds"]),
        "feature_decode_seconds": float(report["feature_decode_seconds"]),
        "decoded_feature_memory_mb": float(report["decoded_feature_memory_mb"]),
    }
    save_source_feature_payload(
        output,
        features=features,
        weight_sum=weight_sum,
        valid=valid,
        source=source,
        normalize=False,
        save_float32=bool(args.save_float32),
    )
    payload = {
        "output": str(output),
        "format": "acgaussian_source_gaussian_features_v1",
        **report,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

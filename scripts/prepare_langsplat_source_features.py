#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import torch

from src.io.source_features import save_source_feature_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract raw per-Gaussian 3D latents from an official LangSplat checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="LangSplat <scene>_3/chkpnt30000.pth")
    parser.add_argument("--output", required=True, help="ACGaussian source_gaussian_features.pt payload")
    parser.add_argument("--storage-output", default=None, help="Optional bare float32 semantic-field tensor counted for baseline storage.")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    raw = safe_torch_load(checkpoint)
    model_args, iteration = parse_langsplat_checkpoint(raw)
    features = model_args[7].detach().cpu().float()
    if features.ndim != 2 or int(features.shape[1]) != 3:
        raise ValueError(f"LangSplat language feature must have shape [N,3], got {tuple(features.shape)}")

    storage_output = Path(args.storage_output).expanduser().resolve() if args.storage_output else None
    if storage_output is not None:
        storage_output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(features, storage_output)

    payload = save_source_feature_payload(
        args.output,
        features=features,
        weight_sum=torch.ones((features.shape[0],), dtype=torch.float32),
        valid=torch.ones((features.shape[0],), dtype=torch.bool),
        source={
            "kind": "langsplat_language_field",
            "input": str(checkpoint),
            "checkpoint_iteration": int(iteration),
            "semantic_storage_bytes": int(features.numel() * features.element_size()),
            "storage_artifact": str(storage_output) if storage_output is not None else None,
            "storage_note": "Count raw float32 LangSplat per-Gaussian latents plus the scene autoencoder checkpoint.",
            "note": "Raw official LangSplat 3D language latents; not L2-normalized.",
        },
        normalize=False,
        save_float32=True,
    )
    meta = {
        "output": str(Path(args.output).expanduser().resolve()),
        "checkpoint": str(checkpoint),
        "storage_output": str(storage_output) if storage_output is not None else None,
        "num_gaussians": int(payload["num_gaussians"]),
        "feature_dim": int(payload["feature_dim"]),
        "checkpoint_iteration": int(iteration),
    }
    Path(args.output).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError, pickle.UnpicklingError):
        return torch.load(path, map_location="cpu")


def parse_langsplat_checkpoint(raw: Any) -> tuple[tuple[Any, ...], int]:
    if not isinstance(raw, (tuple, list)) or len(raw) != 2:
        raise TypeError("Expected official LangSplat checkpoint tuple: (model_args, iteration).")
    model_args, iteration = raw
    if not isinstance(model_args, (tuple, list)) or len(model_args) != 13:
        raise ValueError("Expected a 13-field LangSplat language checkpoint.")
    return tuple(model_args), int(iteration)


if __name__ == "__main__":
    main()

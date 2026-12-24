#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.io.source_features import FEATURE_KEYS, load_source_feature_payload, save_source_feature_payload, safe_torch_load


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert an external [num_gaussians, feature_dim] tensor into the ACGaussian source feature payload."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--feature-key", default=None, help=f"Feature key for dict/npz inputs. Auto tries: {', '.join(FEATURE_KEYS)}.")
    parser.add_argument("--weight-key", default=None)
    parser.add_argument("--valid-key", default=None)
    parser.add_argument("--expected-gaussians", type=int, default=None)
    parser.add_argument("--transpose", action="store_true", help="Use when the input tensor is [D,N] instead of [N,D].")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--save-float32", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if input_path.suffix.lower() == ".ply":
        payload = load_source_feature_payload(input_path, expected=args.expected_gaussians, normalize=not args.no_normalize)
        payload = save_source_feature_payload(
            args.output,
            features=payload["features"],
            weight_sum=payload["weight_sum"],
            valid=payload["valid"],
            source={
                **dict(payload.get("source", {})),
                "kind": "prepared_feature3dgs_semantic_ply",
                "input": str(input_path),
            },
            normalize=False,
            save_float32=bool(args.save_float32),
        )
        meta = {
            "output": str(Path(args.output).expanduser().resolve()),
            "num_gaussians": int(payload["num_gaussians"]),
            "feature_dim": int(payload["feature_dim"]),
            "valid_gaussians": int(payload["valid"].sum().item()),
            "format": payload["format"],
        }
        Path(args.output).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    raw = load_raw(input_path)
    features = extract_value(raw, args.feature_key, FEATURE_KEYS, required=True)
    features = to_tensor(features, name="features").float()
    if args.transpose:
        if features.ndim != 2:
            raise ValueError(f"--transpose expects a 2D tensor, got {tuple(features.shape)}")
        features = features.t().contiguous()
    if features.ndim != 2:
        raise ValueError(f"Source features must have shape [N,D], got {tuple(features.shape)}")
    if args.expected_gaussians is not None and int(features.shape[0]) != int(args.expected_gaussians):
        raise ValueError(f"Source features have {features.shape[0]} rows; expected {args.expected_gaussians}.")

    weights = extract_value(raw, args.weight_key, ("weight_sum", "visibility_mass", "weights", "visibility"), required=False)
    valid = extract_value(raw, args.valid_key, ("valid", "mask"), required=False)
    payload = save_source_feature_payload(
        args.output,
        features=features,
        weight_sum=None if weights is None else to_tensor(weights, name="weight_sum"),
        valid=None if valid is None else to_tensor(valid, name="valid"),
        source={
            "kind": "external_feature_field",
            "input": str(input_path),
            "feature_key": args.feature_key,
            "weight_key": args.weight_key,
            "valid_key": args.valid_key,
            "transposed": bool(args.transpose),
        },
        normalize=not args.no_normalize,
        save_float32=bool(args.save_float32),
    )
    meta = {
        "output": str(Path(args.output).expanduser().resolve()),
        "num_gaussians": int(payload["num_gaussians"]),
        "feature_dim": int(payload["feature_dim"]),
        "valid_gaussians": int(payload["valid"].sum().item()),
        "format": payload["format"],
    }
    Path(args.output).with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def load_raw(path: Path) -> Any:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as data:
            return {key: data[key] for key in data.files}
    return safe_torch_load(path)


def extract_value(raw: Any, explicit_key: str | None, keys: tuple[str, ...], *, required: bool) -> Any | None:
    if isinstance(raw, (torch.Tensor, np.ndarray)):
        if explicit_key:
            raise ValueError("--feature-key/--weight-key/--valid-key require dict or npz input.")
        return raw if required else None
    if not isinstance(raw, dict):
        if required:
            raise TypeError(f"Unsupported input type: {type(raw).__name__}")
        return None
    if explicit_key:
        if explicit_key not in raw:
            raise KeyError(f"Missing key {explicit_key!r}. Available keys: {sorted(raw.keys())}")
        return raw[explicit_key]
    for key in keys:
        if key in raw:
            return raw[key]
    if required:
        raise KeyError(f"Could not find feature tensor. Tried keys: {', '.join(keys)}")
    return None


def to_tensor(value: Any, *, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value)
    try:
        return torch.as_tensor(value)
    except Exception as exc:
        raise TypeError(f"{name} cannot be converted to a tensor.") from exc


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a smaller, directly loadable latent semantic checkpoint by narrowing tensor dtypes."
    )
    parser.add_argument("--input", required=True, help="Latent semantic layer checkpoint.")
    parser.add_argument("--output", required=True, help="Compact checkpoint path.")
    parser.add_argument("--float-dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--index-dtype", choices=["auto", "int16", "int32", "int64"], default="auto")
    parser.add_argument(
        "--keep-decoder-float32",
        action="store_true",
        help="Only compact latent tensors. Useful if decoder quantization hurts accuracy.",
    )
    parser.add_argument(
        "--prune-unused-units",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove unit/prototype latents that are not referenced by assignment before dtype compaction.",
    )
    parser.add_argument(
        "--residual-latent-bits",
        type=int,
        choices=[0, 8],
        default=0,
        help="Store residual_latents with per-channel uint8 min/max quantization. 0 keeps the selected float dtype.",
    )
    args = parser.parse_args()

    payload = _torch_load(args.input)
    if not isinstance(payload, dict) or payload.get("format") not in {
        "osg_rdgs_mlp_latent_semantic_layer_v1",
        "osg_rdgs_object_semantic_atlas_v1",
        "osg_rdgs_object_semantic_atlas_v2",
    }:
        raise ValueError("Expected an ACGaussian-compatible latent semantic layer checkpoint.")

    float_dtype = _float_dtype(args.float_dtype)
    if args.prune_unused_units:
        payload = _prune_unused_units(payload)
    compact = _compact_payload(
        payload,
        float_dtype=float_dtype,
        index_dtype=args.index_dtype,
        keep_decoder_float32=bool(args.keep_decoder_float32),
    )
    if int(args.residual_latent_bits) == 8:
        compact = _quantize_residual_latents(compact, bits=8)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(compact, output)
    before = Path(args.input).stat().st_size
    after = output.stat().st_size
    print(f"Saved compact checkpoint to {output}")
    print(f"semantic checkpoint bytes: {before} -> {after} ({after / max(before, 1):.3f}x)")


def _torch_load(path: str | Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _float_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported float dtype: {name}")


def _compact_payload(
    value: Any,
    *,
    float_dtype: torch.dtype,
    index_dtype: str,
    keep_decoder_float32: bool,
    key_path: str = "",
) -> Any:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            if keep_decoder_float32 and _is_decoder_key(key_path):
                return value.float()
            return value.to(dtype=float_dtype)
        if value.dtype in {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}:
            return value.to(dtype=_index_dtype(value, index_dtype))
        return value
    if isinstance(value, dict):
        return {
            key: _compact_payload(
                item,
                float_dtype=float_dtype,
                index_dtype=index_dtype,
                keep_decoder_float32=keep_decoder_float32,
                key_path=f"{key_path}.{key}" if key_path else str(key),
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _compact_payload(
                item,
                float_dtype=float_dtype,
                index_dtype=index_dtype,
                keep_decoder_float32=keep_decoder_float32,
                key_path=key_path,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _compact_payload(
                item,
                float_dtype=float_dtype,
                index_dtype=index_dtype,
                keep_decoder_float32=keep_decoder_float32,
                key_path=key_path,
            )
            for item in value
        )
    return value


def _prune_unused_units(payload: dict[str, Any]) -> dict[str, Any]:
    if "assignment" not in payload:
        return payload
    table_key = "unit_latents" if "unit_latents" in payload else "prototypes" if "prototypes" in payload else None
    if table_key is None:
        return payload
    assignment = payload["assignment"].detach().cpu().long()
    table = payload[table_key].detach().cpu()
    if assignment.numel() == 0 or table.shape[0] == 0:
        return payload
    if int(assignment.min()) < 0 or int(assignment.max()) >= int(table.shape[0]):
        raise ValueError(f"assignment references ids outside {table_key}.")
    used = torch.unique(assignment, sorted=True)
    remap = torch.full((int(table.shape[0]),), fill_value=-1, dtype=torch.long)
    remap[used] = torch.arange(int(used.numel()), dtype=torch.long)

    pruned = dict(payload)
    pruned["assignment"] = remap[assignment]
    pruned[table_key] = table[used]
    pruned[f"{table_key}_source_ids"] = used
    pruned["pruned_unused_units"] = True
    pruned["original_num_units"] = int(table.shape[0])
    pruned["num_used_units"] = int(used.numel())
    return pruned


def _quantize_residual_latents(payload: dict[str, Any], *, bits: int) -> dict[str, Any]:
    if payload.get("format") in {"osg_rdgs_object_semantic_atlas_v1", "osg_rdgs_object_semantic_atlas_v2"}:
        return _quantize_atlas_residual_tokens(payload, bits=bits)
    residual = payload.get("residual_latents")
    if not isinstance(residual, torch.Tensor) or not residual.is_floating_point() or residual.numel() == 0:
        return payload
    if residual.ndim != 2:
        raise ValueError("residual_latents must have shape [R,L] for quantized compact storage.")
    values = residual.float()
    lo = values.min(dim=0).values
    hi = values.max(dim=0).values
    scale = (hi - lo).clamp_min(1e-8) / float((1 << int(bits)) - 1)
    quantized = torch.round((values - lo) / scale).clamp(0, (1 << int(bits)) - 1).to(torch.uint8)
    result = dict(payload)
    result.pop("residual_latents")
    result["residual_latents_quantized"] = quantized
    result["residual_latents_quantization"] = {
        "bits": int(bits),
        "axis": "channel",
        "min": lo.half(),
        "scale": scale.half(),
        "shape": list(values.shape),
    }
    return result


def _quantize_atlas_residual_tokens(payload: dict[str, Any], *, bits: int) -> dict[str, Any]:
    residual_layers = payload.get("residual_layers")
    if not isinstance(residual_layers, list):
        return payload
    result = dict(payload)
    compact_layers = []
    changed = False
    for layer in residual_layers:
        if not isinstance(layer, dict):
            compact_layers.append(layer)
            continue
        tokens = layer.get("tokens")
        if not isinstance(tokens, torch.Tensor) or not tokens.is_floating_point() or tokens.numel() == 0:
            compact_layers.append(layer)
            continue
        if tokens.ndim != 2:
            raise ValueError("atlas residual layer tokens must have shape [T,L] for quantized compact storage.")
        values = tokens.float()
        lo = values.min(dim=0).values
        hi = values.max(dim=0).values
        scale = (hi - lo).clamp_min(1e-8) / float((1 << int(bits)) - 1)
        quantized = torch.round((values - lo) / scale).clamp(0, (1 << int(bits)) - 1).to(torch.uint8)
        item = dict(layer)
        item.pop("tokens")
        item["tokens_quantized"] = quantized
        item["tokens_quantization"] = {
            "bits": int(bits),
            "axis": "channel",
            "min": lo.half(),
            "scale": scale.half(),
            "shape": list(values.shape),
        }
        compact_layers.append(item)
        changed = True
    if changed:
        result["residual_layers"] = compact_layers
    return result


def _is_decoder_key(key_path: str) -> bool:
    return key_path == "decoder_weight" or key_path == "decoder_bias" or key_path.startswith("decoder_state.")


def _index_dtype(tensor: torch.Tensor, mode: str) -> torch.dtype:
    if mode != "auto":
        return getattr(torch, mode)
    if tensor.numel() == 0:
        return torch.int16
    min_value = int(tensor.min())
    max_value = int(tensor.max())
    if min_value >= -32768 and max_value <= 32767:
        return torch.int16
    if min_value >= -2147483648 and max_value <= 2147483647:
        return torch.int32
    return torch.int64


if __name__ == "__main__":
    main()

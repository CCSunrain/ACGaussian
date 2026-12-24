from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def load_semantic_layer_model(path: str | Path, *, source_xyz: torch.Tensor | None = None) -> Any:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        payload = _decode_quantized_compact_tensors(payload)
    if isinstance(payload, dict) and payload.get("format") == "osg_rdgs_mlp_latent_semantic_layer_v1":
        from src.models.mlp_latent_semantic_layer import MlpLatentSemanticLayerModel

        return MlpLatentSemanticLayerModel.from_checkpoint(payload)
    if isinstance(payload, dict) and payload.get("format") in {
        "osg_rdgs_object_semantic_atlas_v1",
        "osg_rdgs_object_semantic_atlas_v2",
    }:
        from src.models.object_semantic_atlas import ObjectSemanticAtlasModel

        return ObjectSemanticAtlasModel.from_checkpoint(payload, source_xyz=source_xyz)
    fmt = payload.get("format") if isinstance(payload, dict) else type(payload).__name__
    raise ValueError(f"Unsupported ACGaussian semantic checkpoint format: {fmt}")


def _decode_quantized_compact_tensors(payload: dict) -> dict:
    if payload.get("format") in {"osg_rdgs_object_semantic_atlas_v1", "osg_rdgs_object_semantic_atlas_v2"}:
        return payload
    if "residual_latents" in payload or "residual_latents_quantized" not in payload:
        return payload
    meta = payload.get("residual_latents_quantization")
    if not isinstance(meta, dict):
        raise ValueError("Quantized residual_latents are missing quantization metadata.")
    bits = int(meta.get("bits", 0))
    if bits != 8:
        raise ValueError(f"Unsupported residual_latents quantization bits: {bits}")
    quantized = payload["residual_latents_quantized"].float()
    scale = meta["scale"].float()
    minimum = meta["min"].float()
    residual = quantized * scale.view(1, -1) + minimum.view(1, -1)
    decoded = dict(payload)
    decoded["residual_latents"] = residual
    return decoded

from __future__ import annotations

from typing import Dict, Sequence
import zlib

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.compression.index_codec import decode_index_assignment
from src.compression.index_codec import encode_index_assignment
from src.models.mlp_latent_semantic_layer import _make_decoder


class AtlasResidualLayer(nn.Module):
    def __init__(
        self,
        *,
        assignment: torch.Tensor,
        object_offsets: torch.Tensor,
        tokens: torch.Tensor,
    ):
        super().__init__()
        if assignment.ndim != 1:
            raise ValueError("Atlas residual assignment must have shape [N].")
        if object_offsets.ndim != 1:
            raise ValueError("Atlas object_offsets must have shape [O+1].")
        if tokens.ndim != 2:
            raise ValueError("Atlas residual tokens must have shape [T,L].")
        if int(object_offsets.numel()) < 2:
            raise ValueError("Atlas residual layer needs at least one object.")
        if int(object_offsets[-1]) != int(tokens.shape[0]):
            raise ValueError("Atlas object_offsets do not match residual token table size.")
        self.register_buffer("assignment", assignment.long())
        self.register_buffer("object_offsets", object_offsets.long())
        self.tokens = nn.Parameter(tokens.float())

    def token_rows(self, source_ids: torch.Tensor, object_ids: torch.Tensor) -> torch.Tensor:
        local = self.assignment[source_ids.long().to(self.assignment.device)]
        if (local < 0).any():
            raise ValueError("Sparse-zero atlas residual assignments do not have token rows for every source.")
        return self.object_offsets[object_ids.long().to(self.object_offsets.device)] + local

    def residual_for(self, source_ids: torch.Tensor, object_ids: torch.Tensor) -> torch.Tensor:
        source_ids = source_ids.long().to(self.assignment.device)
        object_ids = object_ids.long().to(self.object_offsets.device)
        local = self.assignment[source_ids]
        residual = torch.zeros((int(source_ids.numel()), int(self.tokens.shape[1])), dtype=self.tokens.dtype, device=self.tokens.device)
        active = local >= 0
        if active.any():
            rows = self.object_offsets[object_ids[active]] + local[active]
            residual[active] = self.tokens[rows.to(self.tokens.device)]
        return residual

    def checkpoint(self, *, source_xyz: torch.Tensor | None = None) -> Dict:
        return {
            "format": "osg_rdgs_atlas_residual_layer_v2" if (self.assignment < 0).any() else "osg_rdgs_atlas_residual_layer_v1",
            "assignment_codec": encode_index_tensor(self.assignment.detach().cpu(), source_xyz=source_xyz),
            "object_offsets": self.object_offsets.detach().cpu(),
            "tokens": self.tokens.detach().cpu(),
            "latent_dim": int(self.tokens.shape[1]),
        }


class ObjectSemanticAtlasModel(nn.Module):
    """Source-bound object-conditioned semantic atlas.

    The model stores one base latent per object block plus additive residual
    token layers. Each source Gaussian keeps only its object id and one local
    residual symbol per layer, so rendering remains source-bound to the
    original 3DGS geometry while the semantic storage is object-indexed.
    """

    def __init__(
        self,
        source_to_object: torch.Tensor,
        object_latents: torch.Tensor,
        decoder_state: Dict[str, torch.Tensor],
        *,
        feature_dim: int,
        hidden_dims: Sequence[int],
        residual_layers: Sequence[Dict[str, torch.Tensor]] | None = None,
        decode_chunk_size: int = 262144,
        normalize_outputs: bool = True,
    ):
        super().__init__()
        if source_to_object.ndim != 1:
            raise ValueError("source_to_object must have shape [N].")
        if object_latents.ndim != 2:
            raise ValueError("object_latents must have shape [O,L].")
        if source_to_object.numel() > 0:
            if int(source_to_object.min()) < 0 or int(source_to_object.max()) >= int(object_latents.shape[0]):
                raise ValueError("source_to_object references ids outside object_latents.")
        self.register_buffer("source_to_object", source_to_object.long())
        self.object_latents = nn.Parameter(object_latents.float())
        self.hidden_dims = [int(dim) for dim in hidden_dims]
        self._feature_dim = int(feature_dim)
        self.decode_chunk_size = max(1, int(decode_chunk_size))
        self.normalize_outputs = bool(normalize_outputs)
        self.decoder = _make_decoder(int(object_latents.shape[1]), self.hidden_dims, self._feature_dim)
        self.decoder.load_state_dict({key: value.float() for key, value in decoder_state.items()})

        layers = []
        for layer in residual_layers or []:
            layers.append(
                AtlasResidualLayer(
                    assignment=layer["assignment"],
                    object_offsets=layer["object_offsets"],
                    tokens=layer["tokens"],
                )
            )
        self.residual_layers = nn.ModuleList(layers)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def latent_dim(self) -> int:
        return int(self.object_latents.shape[1])

    @property
    def num_source_gaussians(self) -> int:
        return int(self.source_to_object.numel())

    @property
    def has_soft_assignment(self) -> bool:
        return False

    @property
    def prototypes(self) -> torch.Tensor:
        return self.decode_latents(self.object_latents, normalize=True)

    def hard_assignment(self) -> torch.Tensor:
        return self.source_to_object

    def latent_for(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        source_ids = gaussian_ids.long().to(self.source_to_object.device)
        object_ids = self.source_to_object[source_ids]
        latents = self.object_latents[object_ids]
        for layer in self.residual_layers:
            latents = latents + layer.residual_for(source_ids, object_ids)
        return latents

    def decode_latents(self, latents: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
        features = self.decoder(latents.float())
        if normalize:
            features = F.normalize(features, dim=-1, eps=1e-6)
        return features

    def semantic_for(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        return self.decode_latents(self.latent_for(gaussian_ids), normalize=self.normalize_outputs)

    def decode_feature_map(self, latent_map: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
        if latent_map.ndim != 3:
            raise ValueError(f"Expected latent feature map [L,H,W], got {tuple(latent_map.shape)}")
        latent_dim, height, width = latent_map.shape
        if latent_dim != self.latent_dim:
            raise ValueError(f"Latent map has {latent_dim} channels but model expects {self.latent_dim}.")
        flat = latent_map.permute(1, 2, 0).reshape(-1, latent_dim)
        decoded_flat = torch.empty((flat.shape[0], self.feature_dim), dtype=torch.float32, device=flat.device)
        for start in range(0, flat.shape[0], self.decode_chunk_size):
            end = min(start + self.decode_chunk_size, flat.shape[0])
            decoded_flat[start:end] = self.decoder(flat[start:end].float())
        decoded = decoded_flat.reshape(height, width, self.feature_dim).permute(2, 0, 1)
        if normalize:
            decoded = F.normalize(decoded, dim=0, eps=1e-6)
        return decoded

    def checkpoint(self, *, source_xyz: torch.Tensor | None = None) -> Dict:
        return {
            "format": "osg_rdgs_object_semantic_atlas_v2",
            "source_to_object_codec": encode_index_tensor(self.source_to_object.detach().cpu(), source_xyz=source_xyz),
            "num_source_gaussians": int(self.source_to_object.numel()),
            "num_objects": int(self.object_latents.shape[0]),
            "object_latents": self.object_latents.detach().cpu(),
            "decoder_state": {key: value.detach().cpu() for key, value in self.decoder.state_dict().items()},
            "feature_dim": int(self.feature_dim),
            "hidden_dims": list(self.hidden_dims),
            "residual_layers": [layer.checkpoint(source_xyz=source_xyz) for layer in self.residual_layers],
            "normalize_outputs": bool(self.normalize_outputs),
        }

    @classmethod
    def from_checkpoint(cls, payload: Dict, *, source_xyz: torch.Tensor | None = None) -> "ObjectSemanticAtlasModel":
        source_to_object = payload.get("source_to_object")
        if source_to_object is None:
            source_to_object = decode_index_tensor(payload["source_to_object_codec"], source_xyz=source_xyz)
        residual_layers = []
        for layer in payload.get("residual_layers", []):
            item = dict(layer)
            if "assignment" not in item:
                item["assignment"] = decode_index_tensor(item["assignment_codec"], source_xyz=source_xyz)
            if "tokens" not in item and "tokens_quantized" in item:
                item["tokens"] = decode_quantized_tokens(item)
            residual_layers.append(item)
        return cls(
            source_to_object.long(),
            payload["object_latents"].float(),
            payload["decoder_state"],
            feature_dim=int(payload["feature_dim"]),
            hidden_dims=payload.get("hidden_dims", [128, 64]),
            residual_layers=residual_layers,
            normalize_outputs=bool(payload.get("normalize_outputs", True)),
        )


def encode_index_tensor(tensor: torch.Tensor, *, source_xyz: torch.Tensor | None = None) -> Dict:
    values = tensor.detach().cpu().long().reshape(-1)
    if source_xyz is not None and int(source_xyz.shape[0]) == int(values.numel()):
        shift = 0
        encoded_values = values
        if values.numel() > 0 and int(values.min()) < 0:
            shift = int(values.min())
            encoded_values = values - shift
        try:
            return {
                "codec": "morton-rle-zlib-index-v1",
                "value_shift": int(shift),
                "payload": encode_index_assignment(
                    encoded_values,
                    source_xyz.detach().cpu().float(),
                    codec_name="morton-rle-zlib",
                ),
            }
        except Exception:
            pass
    return encode_index_tensor_zlib(values)


def decode_index_tensor(codec: Dict, *, source_xyz: torch.Tensor | None = None) -> torch.Tensor:
    if codec.get("codec") == "morton-rle-zlib-index-v1":
        if source_xyz is None:
            raise ValueError("This atlas checkpoint uses Morton assignment coding and requires source_xyz to load.")
        payload = codec["payload"]
        expected = int((payload.get("shape") or [int(source_xyz.shape[0])])[0])
        values = decode_index_assignment(payload, source_xyz.detach().cpu().float(), expected=expected)
        return (values.long() + int(codec.get("value_shift", 0))).long()
    return decode_index_tensor_zlib(codec)


def encode_index_tensor_zlib(tensor: torch.Tensor) -> Dict:
    values = tensor.detach().cpu().long().reshape(-1)
    if values.numel() == 0:
        array = np.empty((0,), dtype=np.int16)
    else:
        min_value = int(values.min())
        max_value = int(values.max())
        if min_value >= 0 and max_value <= np.iinfo(np.uint8).max:
            array = values.numpy().astype(np.uint8, copy=False)
        elif min_value >= np.iinfo(np.int16).min and max_value <= np.iinfo(np.int16).max:
            array = values.numpy().astype(np.int16, copy=False)
        elif min_value >= np.iinfo(np.int32).min and max_value <= np.iinfo(np.int32).max:
            array = values.numpy().astype(np.int32, copy=False)
        else:
            array = values.numpy().astype(np.int64, copy=False)
    raw = np.ascontiguousarray(array).tobytes()
    return {
        "codec": "zlib-int-array-v1",
        "dtype": str(array.dtype),
        "shape": [int(values.numel())],
        "data": zlib.compress(raw, level=9),
        "uncompressed_bytes": int(len(raw)),
    }


def decode_index_tensor_zlib(codec: Dict) -> torch.Tensor:
    if codec.get("codec") != "zlib-int-array-v1":
        raise ValueError(f"Unsupported atlas index codec: {codec.get('codec')}")
    dtype = np.dtype(codec["dtype"])
    shape = tuple(int(v) for v in codec.get("shape", []))
    raw = zlib.decompress(codec["data"])
    array = np.frombuffer(raw, dtype=dtype).copy().reshape(shape)
    return torch.from_numpy(array.astype(np.int64, copy=False)).long()


def decode_quantized_tokens(layer: Dict) -> torch.Tensor:
    meta = layer.get("tokens_quantization")
    if not isinstance(meta, dict):
        raise ValueError("Quantized atlas residual tokens are missing quantization metadata.")
    bits = int(meta.get("bits", 0))
    if bits != 8:
        raise ValueError(f"Unsupported atlas residual token quantization bits: {bits}")
    quantized = layer["tokens_quantized"].float()
    scale = meta["scale"].float()
    minimum = meta["min"].float()
    shape = tuple(int(dim) for dim in meta.get("shape", tuple(quantized.shape)))
    tokens = quantized * scale.view(1, -1) + minimum.view(1, -1)
    return tokens.reshape(shape).float()

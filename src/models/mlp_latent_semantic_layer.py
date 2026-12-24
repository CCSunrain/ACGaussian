from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class MlpLatentSemanticLayerModel(nn.Module):
    def __init__(
        self,
        assignment: torch.Tensor,
        unit_latents: torch.Tensor,
        decoder_state: Dict[str, torch.Tensor],
        *,
        feature_dim: int,
        hidden_dims: Sequence[int],
        residual_indices: Optional[torch.Tensor] = None,
        residual_latents: Optional[torch.Tensor] = None,
        global_assignment: Optional[torch.Tensor] = None,
        global_token_latents: Optional[torch.Tensor] = None,
        normalize_outputs: bool = True,
    ):
        super().__init__()
        if unit_latents.ndim != 2:
            raise ValueError(f"unit_latents must have shape [K,L], got {tuple(unit_latents.shape)}")
        self.register_buffer("assignment", assignment.long())
        self.unit_latents = nn.Parameter(unit_latents.float())
        if global_assignment is not None or global_token_latents is not None:
            if global_assignment is None or global_token_latents is None:
                raise ValueError("global_assignment and global_token_latents must be provided together.")
            if int(global_assignment.numel()) != int(assignment.numel()):
                raise ValueError("global_assignment and assignment must have the same length.")
            if global_token_latents.ndim != 2 or global_token_latents.shape[1] != unit_latents.shape[1]:
                raise ValueError("global_token_latents must have shape [G,L].")
            self.register_buffer("global_assignment", global_assignment.long())
            self.global_token_latents = nn.Parameter(global_token_latents.float())
        else:
            self.global_assignment = None
            self.global_token_latents = None
        self.hidden_dims = [int(dim) for dim in hidden_dims]
        self._feature_dim = int(feature_dim)
        self.normalize_outputs = bool(normalize_outputs)
        self.decoder = _make_decoder(int(unit_latents.shape[1]), self.hidden_dims, self._feature_dim)
        self.decoder.load_state_dict({key: value.float() for key, value in decoder_state.items()})

        if residual_indices is None or residual_latents is None or residual_indices.numel() == 0:
            residual_indices = torch.empty((0,), dtype=torch.long)
            residual_latents = torch.empty((0, self.latent_dim), dtype=torch.float32)
        if residual_latents.ndim != 2 or residual_latents.shape[1] != self.latent_dim:
            raise ValueError("residual_latents must have shape [R,L].")
        self.register_buffer("residual_indices", residual_indices.long())
        lookup = torch.full_like(assignment.long(), fill_value=-1)
        if residual_indices.numel() > 0:
            lookup[residual_indices.long()] = torch.arange(residual_indices.numel(), dtype=torch.long)
        self.register_buffer("residual_lookup", lookup)
        self.residual_latents = nn.Parameter(residual_latents.float())

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def latent_dim(self) -> int:
        return int(self.unit_latents.shape[1])

    @property
    def has_soft_assignment(self) -> bool:
        return False

    @property
    def has_hierarchical_tokens(self) -> bool:
        return self.global_assignment is not None and self.global_token_latents is not None

    @property
    def prototypes(self) -> torch.Tensor:
        return self.decode_latents(self.unit_latents)

    def hard_assignment(self) -> torch.Tensor:
        return self.assignment

    def latent_for(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        gaussian_ids = gaussian_ids.long().to(self.assignment.device)
        latents = self.unit_latents[self.assignment[gaussian_ids]]
        if self.has_hierarchical_tokens:
            latents = latents + self.global_token_latents[self.global_assignment[gaussian_ids]]
        residual_rows = self.residual_lookup[gaussian_ids]
        active = residual_rows >= 0
        if active.any():
            latents = latents.clone()
            latents[active] = latents[active] + self.residual_latents[residual_rows[active]]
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
        decoded = self.decoder(flat.float()).reshape(height, width, self.feature_dim).permute(2, 0, 1)
        if normalize:
            decoded = F.normalize(decoded, dim=0, eps=1e-6)
        return decoded

    def checkpoint(self) -> Dict:
        payload = {
            "format": "osg_rdgs_mlp_latent_semantic_layer_v1",
            "assignment": self.assignment.detach().cpu(),
            "unit_latents": self.unit_latents.detach().cpu(),
            "decoder_state": {key: value.detach().cpu() for key, value in self.decoder.state_dict().items()},
            "feature_dim": int(self.feature_dim),
            "hidden_dims": list(self.hidden_dims),
            "residual_indices": self.residual_indices.detach().cpu(),
            "residual_latents": self.residual_latents.detach().cpu(),
            "normalize_outputs": bool(self.normalize_outputs),
        }
        if self.has_hierarchical_tokens:
            payload["token_factorization"] = "hierarchical-residual"
            payload["global_assignment"] = self.global_assignment.detach().cpu()
            payload["global_token_latents"] = self.global_token_latents.detach().cpu()
        return payload

    @classmethod
    def from_checkpoint(cls, payload: Dict) -> "MlpLatentSemanticLayerModel":
        return cls(
            payload["assignment"].long(),
            payload["unit_latents"].float(),
            payload["decoder_state"],
            feature_dim=int(payload["feature_dim"]),
            hidden_dims=payload.get("hidden_dims", [128, 64]),
            residual_indices=payload.get("residual_indices"),
            residual_latents=payload.get("residual_latents"),
            global_assignment=payload.get("global_assignment"),
            global_token_latents=payload.get("global_token_latents"),
            normalize_outputs=bool(payload.get("normalize_outputs", True)),
        )


def _make_decoder(latent_dim: int, hidden_dims: Sequence[int], feature_dim: int) -> nn.Sequential:
    dims = [int(latent_dim), *[int(dim) for dim in hidden_dims], int(feature_dim)]
    layers = []
    for index in range(len(dims) - 1):
        layers.append(nn.Linear(dims[index], dims[index + 1]))
        if index < len(dims) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)

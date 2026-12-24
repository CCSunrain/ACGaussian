from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


class Feature3DGSDecoder(nn.Module):
    """Feature-3DGS speed-up decoder: a learned per-pixel 1x1 convolution."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.conv = nn.Conv2d(self.input_dim, self.output_dim, kernel_size=1)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        if feature_map.ndim != 3:
            raise ValueError(f"Expected feature map [D,H,W], got {tuple(feature_map.shape)}")
        if int(feature_map.shape[0]) != self.input_dim:
            raise ValueError(f"Feature-3DGS decoder expects {self.input_dim} channels, got {feature_map.shape[0]}.")
        return self.conv(feature_map)


def load_feature3dgs_decoder(
    path: str | Path,
    *,
    device: str | torch.device = "cuda",
) -> Feature3DGSDecoder:
    target = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    state = _load_state(Path(path).expanduser().resolve(), target)
    weight = state.get("conv.weight")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 4 or tuple(weight.shape[-2:]) != (1, 1):
        raise ValueError("Feature-3DGS decoder checkpoint is missing conv.weight with shape [D_out,D_in,1,1].")
    model = Feature3DGSDecoder(int(weight.shape[1]), int(weight.shape[0])).to(target)
    model.load_state_dict(state)
    return model.eval()


def decode_feature3dgs_feature_map(
    feature_map: torch.Tensor,
    decoder: Feature3DGSDecoder,
) -> torch.Tensor:
    device = next(decoder.parameters()).device
    with torch.no_grad():
        return decoder(feature_map.float().to(device))


def _load_state(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    try:
        raw: Any = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location=device)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported Feature-3DGS decoder checkpoint type: {type(raw).__name__}")
    return {str(key): value for key, value in raw.items() if isinstance(value, torch.Tensor)}

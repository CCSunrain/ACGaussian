from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class LangSplatDecoder(nn.Module):
    """Official LangSplat scene-wise MLP decoder for rendered 3D latent maps."""

    def __init__(self, input_dim: int, decoder_dims: list[int]):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(decoder_dims[-1])
        layers: list[nn.Module] = []
        current = self.input_dim
        for index, output in enumerate(decoder_dims):
            if index:
                layers.append(nn.ReLU())
            layers.append(nn.Linear(current, int(output)))
            current = int(output)
        self.decoder = nn.ModuleList(layers)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        output = latent
        for layer in self.decoder:
            output = layer(output)
        return F.normalize(output, dim=-1, eps=1e-6)


def load_langsplat_decoder(
    path: str | Path,
    *,
    device: str | torch.device = "cuda",
) -> LangSplatDecoder:
    target = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    state = _load_state(Path(path).expanduser().resolve(), target)
    weights = sorted(
        (
            (int(key.split(".")[1]), value)
            for key, value in state.items()
            if key.startswith("decoder.") and key.endswith(".weight") and isinstance(value, torch.Tensor)
        ),
        key=lambda item: item[0],
    )
    if not weights:
        raise ValueError("LangSplat autoencoder checkpoint has no decoder.*.weight tensors.")
    input_dim = int(weights[0][1].shape[1])
    decoder_dims = [int(weight.shape[0]) for _, weight in weights]
    model = LangSplatDecoder(input_dim, decoder_dims).to(target)
    decoder_state = {key: value for key, value in state.items() if key.startswith("decoder.")}
    model.load_state_dict(decoder_state)
    return model.eval()


def decode_langsplat_feature_map(
    feature_map: torch.Tensor,
    decoder: LangSplatDecoder,
    *,
    chunk_pixels: int = 262144,
) -> torch.Tensor:
    if feature_map.ndim != 3:
        raise ValueError(f"Expected feature map [D,H,W], got {tuple(feature_map.shape)}")
    if int(feature_map.shape[0]) != int(decoder.input_dim):
        raise ValueError(f"LangSplat decoder expects {decoder.input_dim} channels, got {feature_map.shape[0]}.")
    device = next(decoder.parameters()).device
    channels, height, width = feature_map.shape
    flat = feature_map.permute(1, 2, 0).reshape(-1, channels).float().to(device)
    output = torch.empty((flat.shape[0], decoder.output_dim), dtype=torch.float32, device=device)
    chunk_pixels = max(1, int(chunk_pixels))
    with torch.no_grad():
        for start in range(0, flat.shape[0], chunk_pixels):
            end = min(start + chunk_pixels, flat.shape[0])
            output[start:end] = decoder.decode(flat[start:end])
    return output.reshape(height, width, decoder.output_dim).permute(2, 0, 1)


def _load_state(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    try:
        raw: Any = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location=device)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported LangSplat autoencoder checkpoint type: {type(raw).__name__}")
    return {str(key): value for key, value in raw.items() if isinstance(value, torch.Tensor)}

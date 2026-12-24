from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class CF3Autoencoder(nn.Module):
    """CF3 3D latent to LSeg feature decoder."""

    def __init__(self, input_size: int = 512, latent_size: list[int] | None = None):
        super().__init__()
        latent_size = latent_size or [128, 64, 32, 16]
        enc: list[nn.Module] = []
        dim = int(input_size)
        for hidden in latent_size:
            enc.append(nn.Linear(dim, int(hidden), bias=False))
            enc.append(nn.ReLU())
            dim = int(hidden)
        enc.append(nn.Linear(dim, 3, bias=False))
        self.encoder = nn.Sequential(*enc)

        dec: list[nn.Module] = []
        dim = 3
        for hidden in reversed(latent_size):
            dec.append(nn.Linear(dim, int(hidden), bias=False))
            dec.append(nn.ReLU())
            dim = int(hidden)
        dec.append(nn.Linear(dim, int(input_size), bias=False))
        self.decoder = nn.Sequential(*dec)
        self.feature_dim = int(input_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encoder(x)
        return self.decoder(latent), latent

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent.float())


def load_cf3_autoencoder(
    path: str | Path,
    *,
    feature_dim: int = 512,
    device: str | torch.device = "cuda",
) -> CF3Autoencoder:
    target = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = CF3Autoencoder(input_size=int(feature_dim)).to(target)
    try:
        state = torch.load(Path(path).expanduser().resolve(), map_location=target, weights_only=True)
    except TypeError:
        state = torch.load(Path(path).expanduser().resolve(), map_location=target)
    model.load_state_dict(state)
    return model.eval()


def decode_cf3_feature_map(
    feature_map: torch.Tensor,
    autoencoder: CF3Autoencoder,
    *,
    chunk_pixels: int = 262144,
    normalize: bool = True,
) -> torch.Tensor:
    if feature_map.ndim != 3:
        raise ValueError(f"Expected feature map [3,H,W], got {tuple(feature_map.shape)}")
    if int(feature_map.shape[0]) != 3:
        raise ValueError(f"CF3 decoder expects a 3-channel latent map, got {feature_map.shape[0]} channels.")
    device = next(autoencoder.parameters()).device
    channels, height, width = feature_map.shape
    flat = feature_map.permute(1, 2, 0).reshape(-1, channels).to(device)
    output = torch.empty((flat.shape[0], int(autoencoder.feature_dim)), dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, flat.shape[0], max(1, int(chunk_pixels))):
            end = min(start + max(1, int(chunk_pixels)), flat.shape[0])
            output[start:end] = autoencoder.decode(flat[start:end])
    decoded = output.reshape(height, width, int(autoencoder.feature_dim)).permute(2, 0, 1)
    if normalize:
        decoded = F.normalize(decoded, dim=0, eps=1e-6)
    return decoded

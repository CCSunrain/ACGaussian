#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm

from src.io.source_features import load_source_feature_payload
from src.models.mlp_latent_semantic_layer import MlpLatentSemanticLayerModel
from src.supergaussian.clustering import load_units


class FeatureAutoencoder(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, hidden_dims: Sequence[int]):
        super().__init__()
        hidden_dims = [int(dim) for dim in hidden_dims]
        encoder_dims = [int(feature_dim), *hidden_dims, int(latent_dim)]
        encoder = []
        for index in range(len(encoder_dims) - 1):
            encoder.append(nn.Linear(encoder_dims[index], encoder_dims[index + 1]))
            if index < len(encoder_dims) - 2:
                encoder.append(nn.ReLU(inplace=True))
        decoder_dims = [int(latent_dim), *reversed(hidden_dims), int(feature_dim)]
        decoder = []
        for index in range(len(decoder_dims) - 1):
            decoder.append(nn.Linear(decoder_dims[index], decoder_dims[index + 1]))
            if index < len(decoder_dims) - 2:
                decoder.append(nn.ReLU(inplace=True))
        self.encoder = nn.Sequential(*encoder)
        self.decoder = nn.Sequential(*decoder)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.encoder(features)
        decoded = self.decoder(latents)
        return decoded, latents


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a nonlinear low-dimensional latent semantic layer from source-bound per-Gaussian features."
    )
    parser.add_argument("--units", required=True, help="units.pt containing source-to-unit assignment and unit prototypes.")
    parser.add_argument("--source-features", required=True, help="ACGaussian source_gaussian_features.pt payload.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--latent-dim", type=int, default=3)
    parser.add_argument("--hidden-dims", default="256,128,64")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-mse", type=float, default=0.05)
    parser.add_argument("--lambda-latent-l2", type=float, default=1e-4)
    parser.add_argument("--residual-source", choices=["all", "unit-boundary"], default="all")
    parser.add_argument("--boundary-threshold", type=float, default=0.995)
    parser.add_argument("--residual-max-points", type=int, default=500000)
    parser.add_argument("--encode-chunk-size", type=int, default=65536)
    parser.add_argument("--no-normalize-source-features", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)

    units = load_units(args.units)
    assignment = units["assignment"].detach().cpu().long()
    normalize_features = not bool(args.no_normalize_source_features)
    payload = load_source_feature_payload(args.source_features, expected=int(assignment.numel()), normalize=normalize_features)
    features = payload["features"].float()
    weights = payload["weight_sum"].float()
    valid = payload["valid"].bool()
    if assignment.numel() != features.shape[0]:
        raise ValueError("Unit assignment and source feature file have different Gaussian counts.")
    num_units = _num_units(units, assignment)

    hidden_dims = _parse_dims(args.hidden_dims)
    autoencoder = FeatureAutoencoder(features.shape[1], int(args.latent_dim), hidden_dims).to(device)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=float(args.lr))
    train_ids = torch.nonzero(valid, as_tuple=False).flatten().to(device)
    if train_ids.numel() == 0:
        raise ValueError("No valid source Gaussian features were found.")
    train_features = features.to(device)
    train_weights = weights.to(device)

    progress = tqdm(range(args.iterations), desc="Training MLP latent autoencoder")
    for step in progress:
        choice = torch.randint(0, train_ids.numel(), (min(args.batch_size, train_ids.numel()),), device=device)
        ids = train_ids[choice]
        target = train_features[ids]
        weight = train_weights[ids]
        decoded, latent = autoencoder(target)
        decoded_norm = F.normalize(decoded, dim=1, eps=1e-6)
        target_norm = F.normalize(target, dim=1, eps=1e-6)
        cosine = ((1.0 - (decoded_norm * target_norm).sum(dim=1)) * weight).sum() / weight.sum().clamp_min(1e-6)
        loss = cosine
        if args.lambda_mse > 0:
            reconstruction = decoded_norm if normalize_features else decoded
            mse = (reconstruction - target).pow(2).mean(dim=1)
            loss = loss + float(args.lambda_mse) * ((mse * weight).sum() / weight.sum().clamp_min(1e-6))
        if args.lambda_latent_l2 > 0:
            loss = loss + float(args.lambda_latent_l2) * latent.pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            progress.set_postfix({"loss": f"{float(loss.detach().cpu()):.5f}"})

    latents = _encode_all(autoencoder, features, valid, device=device, chunk_size=int(args.encode_chunk_size))
    unit_latents = _unit_latents(assignment, latents, weights, valid, num_units=num_units)
    residual_indices = _residual_indices(
        units,
        valid,
        max_points=int(args.residual_max_points),
        source=args.residual_source,
        boundary_threshold=float(args.boundary_threshold),
    )
    residual_latents = latents[residual_indices] - unit_latents[assignment[residual_indices]]
    model = MlpLatentSemanticLayerModel(
        assignment,
        unit_latents,
        autoencoder.decoder.state_dict(),
        feature_dim=int(features.shape[1]),
        hidden_dims=list(reversed(hidden_dims)),
        residual_indices=residual_indices,
        residual_latents=residual_latents,
        normalize_outputs=normalize_features,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().checkpoint(), output)
    print(f"Saved MLP latent semantic model to {output}")


def _parse_dims(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def _num_units(units: dict, assignment: torch.Tensor) -> int:
    if "unit_prototypes" in units:
        return int(units["unit_prototypes"].shape[0])
    if "num_units" in units:
        return int(units["num_units"])
    return int(assignment.max().item() + 1) if assignment.numel() > 0 else 0


def _encode_all(
    autoencoder: FeatureAutoencoder,
    features: torch.Tensor,
    valid: torch.Tensor,
    *,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    latents = torch.zeros((features.shape[0], autoencoder.encoder[-1].out_features), dtype=torch.float32)
    ids = torch.nonzero(valid, as_tuple=False).flatten()
    autoencoder.eval()
    with torch.no_grad():
        for start in tqdm(range(0, ids.numel(), max(1, int(chunk_size))), desc="Encoding Gaussian features"):
            chunk_ids = ids[start : start + max(1, int(chunk_size))]
            latents[chunk_ids] = autoencoder.encoder(features[chunk_ids].to(device)).detach().cpu()
    return latents


def _unit_latents(
    assignment: torch.Tensor,
    latents: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
    *,
    num_units: int,
) -> torch.Tensor:
    sum_latent = torch.zeros((num_units, latents.shape[1]), dtype=torch.float32)
    sum_w = torch.zeros((num_units,), dtype=torch.float32)
    ids = torch.nonzero(valid, as_tuple=False).flatten()
    unit_ids = assignment[ids].clamp(0, num_units - 1)
    weight = weights[ids].clamp_min(1e-6)
    sum_latent.index_add_(0, unit_ids, latents[ids] * weight[:, None])
    sum_w.index_add_(0, unit_ids, weight)
    unit_latents = sum_latent / sum_w.clamp_min(1e-8)[:, None]
    missing = sum_w <= 1e-8
    if missing.any() and (~missing).any():
        unit_latents[missing] = unit_latents[~missing].mean(dim=0)
    return unit_latents


def _residual_indices(
    units: dict,
    valid: torch.Tensor,
    *,
    max_points: int,
    source: str,
    boundary_threshold: float,
) -> torch.Tensor:
    if source == "all":
        candidates = torch.nonzero(valid, as_tuple=False).flatten()
    else:
        boundary = units.get("boundary_probability")
        if boundary is None:
            candidates = torch.nonzero(valid, as_tuple=False).flatten()
        else:
            boundary = boundary.detach().cpu().float()
            if boundary.numel() != valid.numel():
                raise ValueError("Unit boundary_probability and source Gaussian features have different Gaussian counts.")
            candidates = torch.nonzero(valid & (boundary >= float(boundary_threshold)), as_tuple=False).flatten()
            if candidates.numel() == 0:
                candidates = torch.nonzero(valid, as_tuple=False).flatten()
    if candidates.numel() > int(max_points):
        candidates = candidates[: int(max_points)]
    return candidates.long()


if __name__ == "__main__":
    main()

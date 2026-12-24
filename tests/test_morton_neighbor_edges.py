from __future__ import annotations

import torch

from src.geometry.knn import morton_neighbor_edges


def _edge_set(edges: torch.Tensor, distances: torch.Tensor) -> set[tuple[int, int, float]]:
    return {
        (int(left), int(right), round(float(dist), 6))
        for (left, right), dist in zip(edges.tolist(), distances.tolist())
    }


def test_morton_neighbor_edges_vectorized_matches_reference_path():
    xyz = torch.stack(
        [
            torch.linspace(0.0, 1.0, 64),
            torch.sin(torch.linspace(0.0, 4.0, 64)),
            torch.cos(torch.linspace(0.0, 2.0, 64)),
        ],
        dim=1,
    )

    ref_edges, ref_dist = morton_neighbor_edges(xyz, k=4, window=8, device="cpu")
    vec_edges, vec_dist = morton_neighbor_edges(xyz, k=4, window=8, device="cpu", block_size=13, vectorized=True)

    assert _edge_set(vec_edges, vec_dist) == _edge_set(ref_edges, ref_dist)

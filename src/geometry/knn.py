from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


def morton_order(xyz: Optional[np.ndarray], *, bits: int = 10) -> np.ndarray:
    if xyz is None:
        return np.empty((0,), dtype=np.int64)
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.size == 0:
        return np.empty((0,), dtype=np.int64)
    mins = xyz.min(axis=0)
    spans = np.maximum(xyz.max(axis=0) - mins, 1e-8)
    qmax = (1 << bits) - 1
    q = np.clip(np.round((xyz - mins) / spans * qmax), 0, qmax).astype(np.uint64)
    codes = _part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << np.uint64(1)) | (_part1by2(q[:, 2]) << np.uint64(2))
    return np.argsort(codes, kind="stable").astype(np.int64)


def _part1by2(values: np.ndarray) -> np.ndarray:
    x = values.astype(np.uint64) & np.uint64(0x1FFFFF)
    x = (x | (x << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x100F00F00F00F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x10C30C30C30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x1249249249249249)
    return x


def morton_neighbor_edges(
    xyz: torch.Tensor,
    *,
    k: int = 8,
    window: int = 32,
    max_points: int = 0,
    device: str = "auto",
    block_size: int = 65536,
    vectorized: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if k <= 0 or xyz.numel() == 0:
        return torch.empty((0, 2), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    points = xyz.detach().cpu().float()
    if max_points > 0 and points.shape[0] > max_points:
        indices = torch.linspace(0, points.shape[0] - 1, steps=max_points).long()
        points = points[indices]
        source_ids = indices
    else:
        source_ids = torch.arange(points.shape[0], dtype=torch.long)

    order_np = morton_order(points.numpy())
    order = torch.from_numpy(order_np).long()
    ordered_points = points[order]
    ordered_ids = source_ids[order]
    radius = max(int(window), int(k) + 1)
    if device == "auto":
        compute_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        compute_device = torch.device(device if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    if bool(vectorized) or compute_device.type == "cuda" or int(points.shape[0]) >= 200_000:
        return _morton_neighbor_edges_vectorized(
            ordered_points,
            ordered_ids,
            k=int(k),
            radius=int(radius),
            device=compute_device,
            block_size=int(block_size),
        )

    rows = []
    cols = []
    dists = []
    n = ordered_points.shape[0]
    for pos in range(n):
        lo = max(0, pos - radius)
        hi = min(n, pos + radius + 1)
        candidates = torch.arange(lo, hi, dtype=torch.long)
        candidates = candidates[candidates != pos]
        if candidates.numel() == 0:
            continue
        diff = ordered_points[candidates] - ordered_points[pos]
        dist2 = diff.pow(2).sum(dim=1)
        take = min(int(k), int(candidates.numel()))
        values, local_order = torch.topk(dist2, k=take, largest=False)
        neighbor_pos = candidates[local_order]
        rows.append(ordered_ids[pos].repeat(take))
        cols.append(ordered_ids[neighbor_pos])
        dists.append(values.sqrt())
    if not rows:
        return torch.empty((0, 2), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    edge_index = torch.stack([torch.cat(rows), torch.cat(cols)], dim=1).long()
    return edge_index, torch.cat(dists).float()


def _morton_neighbor_edges_vectorized(
    ordered_points: torch.Tensor,
    ordered_ids: torch.Tensor,
    *,
    k: int,
    radius: int,
    device: torch.device,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = int(ordered_points.shape[0])
    if n <= 1:
        return torch.empty((0, 2), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    take = min(int(k), n - 1)
    offsets = torch.cat(
        [
            torch.arange(-int(radius), 0, dtype=torch.long, device=device),
            torch.arange(1, int(radius) + 1, dtype=torch.long, device=device),
        ]
    )
    points_device = ordered_points.to(device, non_blocking=True)
    ids_device = ordered_ids.to(device, non_blocking=True)
    rows = []
    cols = []
    dists = []
    step = max(1, int(block_size))
    inf = torch.tensor(float("inf"), dtype=torch.float32, device=device)
    for start in range(0, n, step):
        end = min(start + step, n)
        pos = torch.arange(start, end, dtype=torch.long, device=device)
        neighbor_pos = pos[:, None] + offsets[None, :]
        valid = (neighbor_pos >= 0) & (neighbor_pos < n)
        neighbor_pos = neighbor_pos.clamp(0, n - 1)
        diff = points_device[neighbor_pos] - points_device[pos][:, None, :]
        dist2 = diff.square().sum(dim=2)
        dist2 = torch.where(valid, dist2, inf)
        values, local_order = torch.topk(dist2, k=take, dim=1, largest=False)
        keep = torch.isfinite(values)
        if not bool(keep.any()):
            continue
        neighbor_take = neighbor_pos.gather(1, local_order)
        src = ids_device[pos][:, None].expand_as(neighbor_take)[keep]
        dst = ids_device[neighbor_take][keep]
        rows.append(src.detach().cpu())
        cols.append(dst.detach().cpu())
        dists.append(values[keep].sqrt().detach().cpu())
    if not rows:
        return torch.empty((0, 2), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    edge_index = torch.stack([torch.cat(rows), torch.cat(cols)], dim=1).long()
    return edge_index, torch.cat(dists).float()

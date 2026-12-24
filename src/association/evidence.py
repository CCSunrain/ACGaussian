from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.geometry.projection import project_points
from src.io.cameras import Camera
from src.io.gaussian import GaussianCloud
from src.io.teacher_cache import TeacherView, load_teacher_view


def build_evidence(
    cloud: GaussianCloud,
    cameras: List[Camera],
    teacher_cache: str | Path,
    *,
    backend: str = "auto",
    chunk_size: int = 65536,
    mask_dilate: int = 1,
    min_evidence: float = 0.0,
    min_radius_px: float = 1.0,
    max_radius_px: float = 32.0,
    radius_scale: float = 1.0,
    support_sigma: float = 3.0,
    sample_stride: int = 1,
    alpha_scale: float = 1.0,
    alpha_clip: float = 0.95,
    rasterizer_chunk_size: int = 256,
    rasterizer_mask_chunk_size: int = 0,
    rasterizer_device: str = "cuda",
    fcgs_root: Optional[str | Path] = None,
) -> Dict:
    if backend == "auto":
        from src.association.rasterizer_alpha import is_rasterizer_available

        if not is_rasterizer_available(fcgs_root):
            raise RuntimeError(
                "The bundled diff_gaussian_rasterization CUDA extension is required for alpha-compositing "
                "evidence construction. Build ./third_party/diff-gaussian-rasterization first, or pass --backend center."
            )
        backend = "rasterizer"
    if backend == "rasterizer":
        from src.association.rasterizer_alpha import build_rasterizer_alpha_evidence

        return build_rasterizer_alpha_evidence(
            cloud,
            cameras,
            teacher_cache,
            fcgs_root=fcgs_root,
            mask_dilate=mask_dilate,
            min_evidence=max(float(min_evidence), 1e-8),
            rasterizer_chunk_size=rasterizer_chunk_size,
            rasterizer_mask_chunk_size=rasterizer_mask_chunk_size,
            device=rasterizer_device,
        )
    if backend != "center":
        raise ValueError(f"Unsupported evidence backend: {backend}")

    rows: List[torch.Tensor] = []
    cols: List[torch.Tensor] = []
    vals: List[torch.Tensor] = []
    proposal_features: List[torch.Tensor] = []
    proposal_scores: List[torch.Tensor] = []
    proposal_meta: List[Dict] = []
    visibility = torch.zeros((cloud.num_points,), dtype=torch.float32)
    boundary_hits = torch.zeros((cloud.num_points,), dtype=torch.float32)
    weights = cloud.point_weights().cpu()

    proposal_offset = 0
    for camera in tqdm(cameras, desc="Building evidence"):
        teacher = load_teacher_view(teacher_cache, camera.name)
        if teacher is None or teacher.num_masks == 0:
            continue
        if teacher.features is not None:
            proposal_features.append(torch.from_numpy(teacher.features).float())
        proposal_scores.append(torch.from_numpy(teacher.scores).float())
        proposal_meta.extend(
            {
                "view": camera.name,
                "local_mask": int(local_idx),
                "score": float(teacher.scores[local_idx]),
            }
            for local_idx in range(teacher.num_masks)
        )

        x_pix, y_pix, _, valid = project_points(camera, cloud.xyz)
        valid_indices = np.nonzero(valid)[0]
        if valid_indices.size == 0:
            proposal_offset += teacher.num_masks
            continue

        visibility[torch.from_numpy(valid_indices).long()] += 1.0
        boundary = compute_boundary_stack(teacher.masks, dilate=mask_dilate)
        masks = teacher.masks

        for start in range(0, valid_indices.size, chunk_size):
            point_ids_np = valid_indices[start : start + chunk_size]
            ys = y_pix[point_ids_np]
            xs = x_pix[point_ids_np]
            hit = masks[:, ys, xs]
            if hit.size == 0:
                continue
            mask_ids, local_cols = np.nonzero(hit.T)
            if mask_ids.size == 0:
                continue
            point_ids = torch.from_numpy(point_ids_np[mask_ids]).long()
            proposal_ids = torch.from_numpy(local_cols.astype(np.int64)).long() + proposal_offset
            evidence = weights[point_ids] * torch.from_numpy(teacher.scores[local_cols]).float()
            if min_evidence > 0:
                keep = evidence >= min_evidence
                point_ids = point_ids[keep]
                proposal_ids = proposal_ids[keep]
                evidence = evidence[keep]
            if point_ids.numel() > 0:
                rows.append(point_ids)
                cols.append(proposal_ids)
                vals.append(evidence)

            boundary_hit = boundary[:, ys, xs]
            boundary_any = torch.from_numpy(boundary_hit.any(axis=0))
            if boundary_any.any():
                boundary_hits[torch.from_numpy(point_ids_np).long()[boundary_any]] += 1.0

        proposal_offset += teacher.num_masks

    if not rows:
        raise RuntimeError("No Gaussian-mask evidence was collected. Check cameras, masks, and coordinate conventions.")

    if proposal_features:
        features = torch.cat(proposal_features, dim=0)
    else:
        features = torch.empty((proposal_offset, 0), dtype=torch.float32)

    return {
        "format": "osg_rdgs_evidence_v1",
        "backend": "center",
        "num_gaussians": cloud.num_points,
        "rows": torch.cat(rows, dim=0),
        "cols": torch.cat(cols, dim=0),
        "vals": torch.cat(vals, dim=0).float(),
        "proposal_features": features,
        "proposal_scores": torch.cat(proposal_scores, dim=0) if proposal_scores else torch.ones((proposal_offset,)),
        "proposal_meta": proposal_meta,
        "visibility": visibility,
        "boundary_hits": boundary_hits,
    }


def compute_boundary_stack(masks: np.ndarray, *, dilate: int = 1) -> np.ndarray:
    if dilate <= 0:
        return np.zeros_like(masks, dtype=bool)
    tensor = torch.from_numpy(masks.astype(np.float32))[:, None]
    kernel = 2 * dilate + 1
    dilated = F.max_pool2d(tensor, kernel_size=kernel, stride=1, padding=dilate)
    eroded = 1.0 - F.max_pool2d(1.0 - tensor, kernel_size=kernel, stride=1, padding=dilate)
    boundary = (dilated - eroded).squeeze(1) > 0.5
    return boundary.numpy()


def save_evidence(evidence: Dict, output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(evidence, output)


def load_evidence(path: str | Path) -> Dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")

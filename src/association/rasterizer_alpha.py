from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.association.evidence import compute_boundary_stack
from src.io.cameras import Camera
from src.io.gaussian import GaussianCloud
from src.io.teacher_cache import load_teacher_view


CUDA_SEMANTIC_CHANNELS = 256


class RasterizerAlphaUnavailable(RuntimeError):
    pass


@dataclass
class RasterizerAlphaConfig:
    chunk_size: int = CUDA_SEMANTIC_CHANNELS
    mask_chunk_size: int = 0
    device: str = "cuda"
    scale_modifier: float = 1.0
    znear: float = 0.01
    zfar: float = 100.0
    debug: bool = False


def is_rasterizer_available(fcgs_root: Optional[str | Path] = None) -> bool:
    try:
        _import_rasterizer(fcgs_root)
        return torch.cuda.is_available()
    except Exception:
        return False


def build_rasterizer_alpha_evidence(
    cloud: GaussianCloud,
    cameras: List[Camera],
    teacher_cache: str | Path,
    *,
    fcgs_root: Optional[str | Path] = None,
    mask_dilate: int = 1,
    min_evidence: float = 1e-4,
    rasterizer_chunk_size: int = CUDA_SEMANTIC_CHANNELS,
    rasterizer_mask_chunk_size: int = 0,
    device: str = "cuda",
    scale_modifier: float = 1.0,
    znear: float = 0.01,
    zfar: float = 100.0,
    debug: bool = False,
) -> Dict:
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RasterizerAlphaUnavailable("CUDA rasterizer evidence requested, but torch.cuda.is_available() is false.")
    if device.startswith("cuda") and torch.cuda.is_available():
        device = _canonical_cuda_device(device)
        torch.cuda.set_device(torch.device(device))

    raster_module = _import_rasterizer(fcgs_root)
    config = RasterizerAlphaConfig(
        chunk_size=min(int(rasterizer_chunk_size), CUDA_SEMANTIC_CHANNELS),
        mask_chunk_size=int(rasterizer_mask_chunk_size),
        device=device,
        scale_modifier=scale_modifier,
        znear=znear,
        zfar=zfar,
        debug=debug,
    )
    if config.chunk_size < 1:
        raise ValueError("rasterizer_chunk_size must be >= 1")

    if _mask_contrib_kernel_available(fcgs_root):
        return _build_rasterizer_mask_contrib_evidence(
            cloud,
            cameras,
            teacher_cache,
            raster_module,
            config,
            mask_dilate=mask_dilate,
            min_evidence=min_evidence,
        )

    rows: List[torch.Tensor] = []
    cols: List[torch.Tensor] = []
    vals: List[torch.Tensor] = []
    proposal_features: List[torch.Tensor] = []
    proposal_scores: List[torch.Tensor] = []
    proposal_meta: List[Dict] = []

    visibility = torch.zeros((cloud.num_points,), dtype=torch.float32)
    boundary_hits = torch.zeros((cloud.num_points,), dtype=torch.float32)
    visibility_mass = torch.zeros((cloud.num_points,), dtype=torch.float32)

    tensors = _cloud_tensors(cloud, config.device)
    all_ids = torch.arange(cloud.num_points, dtype=torch.long, device=config.device)

    proposal_offset = 0
    for camera in tqdm(cameras, desc="Building rasterizer alpha evidence"):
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

        masks = _teacher_tensor(teacher.masks, camera, config.device)
        boundary = _teacher_tensor(compute_boundary_stack(teacher.masks, dilate=mask_dilate), camera, config.device)
        scores = torch.from_numpy(teacher.scores.astype(np.float32)).to(config.device)

        for start in range(0, cloud.num_points, config.chunk_size):
            chunk_ids = all_ids[start : start + config.chunk_size]
            contribution = _render_contribution_chunk(
                raster_module,
                camera,
                tensors,
                chunk_ids,
                config,
            )
            channels = int(chunk_ids.numel())
            contribution = contribution[:channels]
            mass = torch.einsum("chw,mhw->cm", contribution, masks)
            scored = mass * scores[None, :]
            active = torch.nonzero(scored >= float(min_evidence), as_tuple=False)
            if active.numel() > 0:
                rows.append(chunk_ids[active[:, 0]].detach().cpu().long())
                cols.append((active[:, 1].detach().cpu().long() + proposal_offset))
                vals.append(scored[active[:, 0], active[:, 1]].detach().cpu().float())

            total = contribution.flatten(1).sum(dim=1)
            visible = total > 1e-8
            if visible.any():
                visible_ids = chunk_ids[visible].detach().cpu().long()
                visibility[visible_ids] += 1.0
                visibility_mass[visible_ids] += total[visible].detach().cpu().float()
                boundary_mass = torch.einsum("chw,mhw->c", contribution, boundary)
                boundary_hits[visible_ids] += (
                    boundary_mass[visible] / total[visible].clamp_min(1e-8)
                ).detach().cpu().float()

        proposal_offset += teacher.num_masks

    if not rows:
        raise RuntimeError("No rasterizer alpha evidence was collected. Check cameras, masks, and rasterizer setup.")

    if proposal_features:
        features = torch.cat(proposal_features, dim=0)
    else:
        features = torch.empty((proposal_offset, 0), dtype=torch.float32)

    return {
        "format": "osg_rdgs_evidence_v1",
        "backend": "rasterizer",
        "num_gaussians": cloud.num_points,
        "rows": torch.cat(rows, dim=0),
        "cols": torch.cat(cols, dim=0),
        "vals": torch.cat(vals, dim=0).float(),
        "proposal_features": features,
        "proposal_scores": torch.cat(proposal_scores, dim=0) if proposal_scores else torch.ones((proposal_offset,)),
        "proposal_meta": proposal_meta,
        "visibility": visibility,
        "boundary_hits": boundary_hits,
        "visibility_mass": visibility_mass,
        "rasterizer": {
            "semantic_channels": CUDA_SEMANTIC_CHANNELS,
            "chunk_size": int(config.chunk_size),
            "scale_modifier": float(config.scale_modifier),
            "znear": float(config.znear),
            "zfar": float(config.zfar),
            "min_evidence": float(min_evidence),
            "mask_dilate": int(mask_dilate),
        },
    }


def _canonical_cuda_device(device: str) -> str:
    parsed = torch.device(device)
    if parsed.type != "cuda" or parsed.index is not None:
        return str(parsed)
    return f"cuda:{torch.cuda.current_device()}"


def _build_rasterizer_mask_contrib_evidence(
    cloud: GaussianCloud,
    cameras: List[Camera],
    teacher_cache: str | Path,
    raster_module,
    config: RasterizerAlphaConfig,
    *,
    mask_dilate: int,
    min_evidence: float,
) -> Dict:
    rows: List[torch.Tensor] = []
    cols: List[torch.Tensor] = []
    vals: List[torch.Tensor] = []
    proposal_features: List[torch.Tensor] = []
    proposal_scores: List[torch.Tensor] = []
    proposal_meta: List[Dict] = []

    visibility = torch.zeros((cloud.num_points,), dtype=torch.float32)
    boundary_hits = torch.zeros((cloud.num_points,), dtype=torch.float32)
    visibility_mass = torch.zeros((cloud.num_points,), dtype=torch.float32)
    tensors = _cloud_tensors(cloud, config.device)

    proposal_offset = 0
    for camera in tqdm(cameras, desc="Building direct rasterizer alpha evidence"):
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

        masks = _teacher_tensor(teacher.masks, camera, config.device)
        boundary = _teacher_tensor(compute_boundary_stack(teacher.masks, dilate=mask_dilate), camera, config.device)
        scores = torch.from_numpy(teacher.scores.astype(np.float32)).to(config.device)
        mask_chunk_size = int(config.mask_chunk_size) if int(config.mask_chunk_size) > 0 else teacher.num_masks
        view_visibility_mass = None
        boundary_mass_total = tensors["means3D"].new_zeros((cloud.num_points,))
        for mask_start in range(0, teacher.num_masks, mask_chunk_size):
            mask_end = min(teacher.num_masks, mask_start + mask_chunk_size)
            mass, chunk_visibility_mass, boundary_mass = _render_mask_contribution(
                raster_module,
                camera,
                tensors,
                masks[mask_start:mask_end],
                boundary[mask_start:mask_end],
                config,
            )
            if view_visibility_mass is None:
                view_visibility_mass = chunk_visibility_mass
            boundary_mass_total = boundary_mass_total + boundary_mass
            scored = mass * scores[mask_start:mask_end][None, :]
            active = torch.nonzero(scored >= float(min_evidence), as_tuple=False)
            if active.numel() > 0:
                rows.append(active[:, 0].detach().cpu().long())
                cols.append((active[:, 1].detach().cpu().long() + proposal_offset + mask_start))
                vals.append(scored[active[:, 0], active[:, 1]].detach().cpu().float())

        if view_visibility_mass is None:
            proposal_offset += teacher.num_masks
            continue

        visible = view_visibility_mass > 1e-8
        if visible.any():
            visible_ids = torch.nonzero(visible, as_tuple=False).flatten().detach().cpu().long()
            visibility[visible_ids] += 1.0
            visibility_mass[visible_ids] += view_visibility_mass[visible].detach().cpu().float()
            boundary_hits[visible_ids] += (
                boundary_mass_total[visible] / view_visibility_mass[visible].clamp_min(1e-8)
            ).detach().cpu().float()

        proposal_offset += teacher.num_masks

    if not rows:
        raise RuntimeError("No direct rasterizer alpha evidence was collected. Check cameras, masks, and rasterizer setup.")

    if proposal_features:
        features = torch.cat(proposal_features, dim=0)
    else:
        features = torch.empty((proposal_offset, 0), dtype=torch.float32)

    return {
        "format": "osg_rdgs_evidence_v1",
        "backend": "rasterizer_direct",
        "num_gaussians": cloud.num_points,
        "rows": torch.cat(rows, dim=0),
        "cols": torch.cat(cols, dim=0),
        "vals": torch.cat(vals, dim=0).float(),
        "proposal_features": features,
        "proposal_scores": torch.cat(proposal_scores, dim=0) if proposal_scores else torch.ones((proposal_offset,)),
        "proposal_meta": proposal_meta,
        "visibility": visibility,
        "boundary_hits": boundary_hits,
        "visibility_mass": visibility_mass,
        "rasterizer": {
            "semantic_channels": CUDA_SEMANTIC_CHANNELS,
            "backend": "direct_mask_contrib",
            "mask_chunk_size": int(config.mask_chunk_size),
            "scale_modifier": float(config.scale_modifier),
            "znear": float(config.znear),
            "zfar": float(config.zfar),
            "min_evidence": float(min_evidence),
            "mask_dilate": int(mask_dilate),
        },
    }


def _import_rasterizer(fcgs_root: Optional[str | Path]):
    candidates = []
    if fcgs_root is not None:
        root = Path(fcgs_root)
        candidates.extend([
            root,
            root / "submodules" / "diff-gaussian-rasterization",
        ])
    candidates.append(Path(__file__).resolve().parents[2] / "submodules" / "diff-gaussian-rasterization")
    for candidate in candidates:
        if (candidate / "diff_gaussian_rasterization").exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    try:
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    except Exception as exc:
        raise RasterizerAlphaUnavailable(
            "Could not import diff_gaussian_rasterization. Build/install third_party/diff-gaussian-rasterization first."
        ) from exc
    return GaussianRasterizationSettings, GaussianRasterizer


def _mask_contrib_kernel_available(fcgs_root: Optional[str | Path]) -> bool:
    try:
        _import_rasterizer(fcgs_root)
        import diff_gaussian_rasterization as rasterizer_package

        return hasattr(getattr(rasterizer_package, "_C", None), "rasterize_gaussian_mask_contrib")
    except Exception:
        return False


def _cloud_tensors(cloud: GaussianCloud, device: str) -> Dict[str, torch.Tensor]:
    means3d = cloud.xyz.float().to(device)
    return {
        "means3D": means3d,
        "means2D": torch.zeros_like(means3d, device=device),
        "opacities": cloud.activated_opacity().float().to(device),
        "scales": cloud.activated_scale().float().to(device),
        "rotations": cloud.activated_rotation().float().to(device),
        "colors_precomp": torch.zeros((cloud.num_points, 3), dtype=torch.float32, device=device),
        "cov3D_precomp": torch.empty((0,), dtype=torch.float32, device=device),
        "shs": torch.empty((0,), dtype=torch.float32, device=device),
    }


def _render_contribution_chunk(
    raster_module,
    camera: Camera,
    tensors: Dict[str, torch.Tensor],
    chunk_ids: torch.Tensor,
    config: RasterizerAlphaConfig,
) -> torch.Tensor:
    GaussianRasterizationSettings, GaussianRasterizer = raster_module
    settings = _camera_settings(camera, config, tensors["means3D"].device)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    semantic = torch.zeros(
        (tensors["means3D"].shape[0], CUDA_SEMANTIC_CHANNELS),
        dtype=torch.float32,
        device=tensors["means3D"].device,
    )
    semantic[chunk_ids, torch.arange(chunk_ids.numel(), device=chunk_ids.device)] = 1.0
    with torch.no_grad():
        _, feature_map, _, _ = rasterizer(
            means3D=tensors["means3D"],
            means2D=tensors["means2D"],
            shs=None,
            colors_precomp=tensors["colors_precomp"],
            semantic_feature=semantic,
            opacities=tensors["opacities"],
            scales=tensors["scales"],
            rotations=tensors["rotations"],
            cov3D_precomp=None,
        )
    return feature_map.float()


def _render_mask_contribution(
    raster_module,
    camera: Camera,
    tensors: Dict[str, torch.Tensor],
    masks: torch.Tensor,
    boundary: torch.Tensor,
    config: RasterizerAlphaConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, GaussianRasterizer = raster_module
    settings = _camera_settings(camera, config, tensors["means3D"].device)
    rasterizer = GaussianRasterizer(raster_settings=settings)
    with torch.no_grad():
        _, evidence, visibility_mass, boundary_mass, _, _, _, _ = rasterizer.aggregateMasks(
            means3D=tensors["means3D"],
            masks=masks.contiguous(),
            boundary_masks=boundary.contiguous(),
            opacities=tensors["opacities"],
            scales=tensors["scales"],
            rotations=tensors["rotations"],
            cov3D_precomp=None,
            shs=None,
        )
    return evidence.float(), visibility_mass.float(), boundary_mass.float()


def _camera_settings(camera: Camera, config: RasterizerAlphaConfig, device: torch.device):
    GaussianRasterizationSettings, _ = _import_rasterizer(None)
    tanfovx = float(camera.width) / max(2.0 * float(camera.fx), 1e-6)
    tanfovy = float(camera.height) / max(2.0 * float(camera.fy), 1e-6)
    world_view = _world_view_matrix(camera, device)
    projection = _projection_matrix(tanfovx, tanfovy, config.znear, config.zfar, device)
    full_proj = world_view.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
    camera_center = torch.linalg.inv(world_view)[3, :3]
    return GaussianRasterizationSettings(
        image_height=int(camera.height),
        image_width=int(camera.width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=torch.zeros((3,), dtype=torch.float32, device=device),
        scale_modifier=float(config.scale_modifier),
        viewmatrix=world_view,
        projmatrix=full_proj,
        sh_degree=0,
        campos=camera_center,
        prefiltered=False,
        debug=bool(config.debug),
    )


def _world_view_matrix(camera: Camera, device: torch.device) -> torch.Tensor:
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = camera.R.astype(np.float32)
    matrix[:3, 3] = camera.T.astype(np.float32)
    return torch.from_numpy(matrix).to(device).transpose(0, 1).contiguous()


def _projection_matrix(tanfovx: float, tanfovy: float, znear: float, zfar: float, device: torch.device) -> torch.Tensor:
    top = tanfovy * znear
    bottom = -top
    right = tanfovx * znear
    left = -right
    matrix = torch.zeros((4, 4), dtype=torch.float32, device=device)
    matrix[0, 0] = 2.0 * znear / (right - left)
    matrix[1, 1] = 2.0 * znear / (top - bottom)
    matrix[0, 2] = (right + left) / (right - left)
    matrix[1, 2] = (top + bottom) / (top - bottom)
    matrix[3, 2] = 1.0
    matrix[2, 2] = zfar / (zfar - znear)
    matrix[2, 3] = -(zfar * znear) / (zfar - znear)
    return matrix.transpose(0, 1).contiguous()


def _teacher_tensor(masks: np.ndarray, camera: Camera, device: str) -> torch.Tensor:
    tensor = torch.from_numpy(masks.astype(np.float32))
    if tensor.shape[1] != camera.height or tensor.shape[2] != camera.width:
        tensor = F.interpolate(
            tensor[:, None],
            size=(camera.height, camera.width),
            mode="nearest",
        )[:, 0]
    return tensor.to(device)

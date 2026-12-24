from __future__ import annotations

import numpy as np
import torch

from src.io.cameras import Camera


def project_points(camera: Camera, xyz: torch.Tensor):
    xyz_np = xyz.detach().cpu().numpy().astype(np.float32, copy=False)
    cam = camera.world_to_camera(xyz_np)
    z = cam[:, 2]
    valid_z = z > 1e-6
    u = camera.fx * (cam[:, 0] / np.maximum(z, 1e-6)) + camera.cx
    v = camera.fy * (cam[:, 1] / np.maximum(z, 1e-6)) + camera.cy
    x_pix = np.rint(u).astype(np.int64)
    y_pix = np.rint(v).astype(np.int64)
    valid = (
        valid_z
        & (x_pix >= 0)
        & (x_pix < camera.width)
        & (y_pix >= 0)
        & (y_pix < camera.height)
    )
    return x_pix, y_pix, z, valid


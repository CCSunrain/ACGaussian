from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from plyfile import PlyData, PlyElement


@dataclass
class GaussianCloud:
    xyz: torch.Tensor
    opacity: Optional[torch.Tensor] = None
    scale: Optional[torch.Tensor] = None
    rotation: Optional[torch.Tensor] = None

    @property
    def num_points(self) -> int:
        return int(self.xyz.shape[0])

    @classmethod
    def load_ply(cls, path: str | Path) -> "GaussianCloud":
        ply = PlyData.read(str(path))
        vertex = ply["vertex"]
        xyz = np.stack([np.asarray(vertex[name]) for name in ("x", "y", "z")], axis=1).astype(np.float32)

        names = vertex.data.dtype.names or ()
        opacity = None
        if "opacity" in names:
            opacity = np.asarray(vertex["opacity"], dtype=np.float32)[:, None]

        scale_names = _sorted_prefixed(names, "scale_")
        scale = None
        if scale_names:
            scale = np.stack([np.asarray(vertex[name]) for name in scale_names], axis=1).astype(np.float32)

        rot_names = _sorted_prefixed(names, "rot_")
        rotation = None
        if rot_names:
            rotation = np.stack([np.asarray(vertex[name]) for name in rot_names], axis=1).astype(np.float32)

        return cls(
            xyz=torch.from_numpy(xyz),
            opacity=None if opacity is None else torch.from_numpy(opacity),
            scale=None if scale is None else torch.from_numpy(scale),
            rotation=None if rotation is None else torch.from_numpy(rotation),
        )

    def point_weights(self) -> torch.Tensor:
        if self.opacity is None:
            return torch.ones((self.num_points,), dtype=torch.float32)
        opacity = self.opacity.squeeze(-1).float()
        # Some checkpoints store opacity logits. If values are outside [0, 1],
        # interpret them as logits from the original 3DGS parameterization.
        if float(opacity.min()) < 0.0 or float(opacity.max()) > 1.0:
            opacity = torch.sigmoid(opacity)
        return opacity.clamp_min(1e-6)

    def activated_opacity(self) -> torch.Tensor:
        return self.point_weights()[:, None]

    def activated_scale(self, *, default_scale: float = 0.01) -> torch.Tensor:
        if self.scale is None:
            return torch.full((self.num_points, 3), float(default_scale), dtype=torch.float32)
        scale = self.scale.float()
        if float(scale.min()) <= 0.0:
            scale = torch.exp(scale)
        if scale.shape[1] == 1:
            scale = scale.repeat(1, 3)
        return scale.clamp_min(float(default_scale))

    def activated_rotation(self) -> torch.Tensor:
        if self.rotation is None:
            rotation = torch.zeros((self.num_points, 4), dtype=torch.float32)
            rotation[:, 0] = 1.0
            return rotation
        rotation = self.rotation.float()
        if rotation.shape[1] != 4:
            raise ValueError(f"Expected quaternion rotation with shape [N,4], got {tuple(rotation.shape)}")
        return torch.nn.functional.normalize(rotation, dim=1, eps=1e-6)

    def world_radius(self, *, default_radius: float = 0.01) -> torch.Tensor:
        if self.scale is None:
            return torch.full((self.num_points,), float(default_radius), dtype=torch.float32)
        return self.activated_scale(default_scale=default_radius).max(dim=1).values

    def save_ply(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fields = [
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
        ]
        arrays = [self.xyz.detach().cpu().float().numpy()]

        opacity = self.opacity
        if opacity is not None:
            fields.append(("opacity", "f4"))
            arrays.append(opacity.detach().cpu().float().reshape(-1, 1).numpy())

        scale = self.scale
        if scale is not None:
            scale_cpu = scale.detach().cpu().float()
            if scale_cpu.ndim != 2:
                raise ValueError(f"scale must have shape [N,C], got {tuple(scale_cpu.shape)}")
            for channel in range(scale_cpu.shape[1]):
                fields.append((f"scale_{channel}", "f4"))
            arrays.append(scale_cpu.numpy())

        rotation = self.rotation
        if rotation is not None:
            rotation_cpu = rotation.detach().cpu().float()
            if rotation_cpu.ndim != 2:
                raise ValueError(f"rotation must have shape [N,C], got {tuple(rotation_cpu.shape)}")
            for channel in range(rotation_cpu.shape[1]):
                fields.append((f"rot_{channel}", "f4"))
            arrays.append(rotation_cpu.numpy())

        merged = np.concatenate(arrays, axis=1)
        vertex = np.empty(self.num_points, dtype=fields)
        for column, (name, _) in enumerate(fields):
            vertex[name] = merged[:, column]
        PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(str(path))


def _sorted_prefixed(names, prefix: str):
    selected = [name for name in names if name.startswith(prefix)]
    return sorted(selected, key=lambda item: int(item.split("_")[-1]))

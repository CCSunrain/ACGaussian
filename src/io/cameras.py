from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


@dataclass
class Camera:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray
    T: np.ndarray

    def world_to_camera(self, xyz: np.ndarray) -> np.ndarray:
        return xyz @ self.R.T + self.T[None, :]


def load_scene_cameras(
    scene_root: str | Path,
    *,
    images: str = "images",
    fcgs_root: Optional[str | Path] = None,
) -> List[Camera]:
    scene_root = Path(scene_root)
    if (scene_root / "transforms_train.json").exists() or (scene_root / "transforms_test.json").exists():
        return load_blender_cameras(scene_root)

    sparse = scene_root / "sparse" / "0"
    if sparse.exists():
        return load_colmap_cameras(scene_root, images=images, fcgs_root=fcgs_root)

    raise FileNotFoundError(f"Could not find Blender or COLMAP cameras in {scene_root}")


def load_blender_cameras(scene_root: Path) -> List[Camera]:
    cameras: List[Camera] = []
    for file_name in ("transforms_train.json", "transforms_test.json"):
        path = scene_root / file_name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        camera_angle_x = float(data["camera_angle_x"])
        for frame in data.get("frames", []):
            image_path = Path(frame["file_path"])
            name = image_path.stem
            width = int(frame.get("w", data.get("w", 800)))
            height = int(frame.get("h", data.get("h", 800)))
            fx = 0.5 * width / np.tan(0.5 * camera_angle_x)
            fy = fx
            cx = width * 0.5
            cy = height * 0.5
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float32)
            c2w[:3, 1:3] *= -1.0
            w2c = np.linalg.inv(c2w)
            cameras.append(
                Camera(
                    name=name,
                    width=width,
                    height=height,
                    fx=float(fx),
                    fy=float(fy),
                    cx=float(cx),
                    cy=float(cy),
                    R=w2c[:3, :3].astype(np.float32),
                    T=w2c[:3, 3].astype(np.float32),
                )
            )
    return cameras


def load_colmap_cameras(
    scene_root: Path,
    *,
    images: str = "images",
    fcgs_root: Optional[str | Path] = None,
) -> List[Camera]:
    sparse = scene_root / "sparse" / "0"
    cameras_txt = sparse / "cameras.txt"
    images_txt = sparse / "images.txt"
    if cameras_txt.exists() and images_txt.exists():
        intrinsics = _read_colmap_cameras_text(cameras_txt)
        extrinsics = _read_colmap_images_text(images_txt)
        return _colmap_to_cameras(intrinsics, extrinsics)

    loader = _load_colmap_loader(fcgs_root)
    if loader is None:
        raise FileNotFoundError(
            f"COLMAP text files were not found in {sparse}. "
            "ACGaussian includes a local COLMAP binary loader; if it is unavailable, "
            "convert COLMAP binary files to text or pass --fcgs-root explicitly to use a compatible external loader."
        )

    if (sparse / "cameras.bin").exists() and (sparse / "images.bin").exists():
        intrinsics = loader.read_intrinsics_binary(str(sparse / "cameras.bin"))
        extrinsics = loader.read_extrinsics_binary(str(sparse / "images.bin"))
    else:
        intrinsics = loader.read_intrinsics_text(str(sparse / "cameras.txt"))
        extrinsics = loader.read_extrinsics_text(str(sparse / "images.txt"))

    converted_intrinsics = {}
    for cam_id, cam in intrinsics.items():
        converted_intrinsics[cam_id] = {
            "model": cam.model,
            "width": int(cam.width),
            "height": int(cam.height),
            "params": np.asarray(cam.params, dtype=np.float32),
        }
    converted_extrinsics = []
    for _, im in extrinsics.items():
        converted_extrinsics.append(
            {
                "name": Path(im.name).stem,
                "camera_id": im.camera_id,
                "qvec": np.asarray(im.qvec, dtype=np.float32),
                "tvec": np.asarray(im.tvec, dtype=np.float32),
            }
        )
    return _colmap_to_cameras(converted_intrinsics, converted_extrinsics)


def _load_colmap_loader(fcgs_root: Optional[str | Path]):
    candidates = []
    candidates.append(Path(__file__).resolve().parent / "colmap_loader.py")
    if fcgs_root is not None:
        candidates.append(Path(fcgs_root) / "scene" / "colmap_loader.py")
    for path in candidates:
        if not path.exists():
            continue
        spec = importlib.util.spec_from_file_location("fcgs_colmap_loader", str(path))
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return None


def _read_colmap_cameras_text(path: Path) -> Dict[int, Dict]:
    cameras = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = np.asarray([float(value) for value in parts[4:]], dtype=np.float32)
        cameras[cam_id] = {"model": model, "width": width, "height": height, "params": params}
    return cameras


def _read_colmap_images_text(path: Path) -> List[Dict]:
    images = []
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        qvec = np.asarray([float(value) for value in parts[1:5]], dtype=np.float32)
        tvec = np.asarray([float(value) for value in parts[5:8]], dtype=np.float32)
        camera_id = int(parts[8])
        name = Path(parts[9]).stem
        images.append({"name": name, "camera_id": camera_id, "qvec": qvec, "tvec": tvec})
        idx += 1  # skip 2D point line
    return images


def _colmap_to_cameras(intrinsics: Dict[int, Dict], extrinsics: Iterable[Dict]) -> List[Camera]:
    result = []
    for image in extrinsics:
        intr = intrinsics[int(image["camera_id"])]
        fx, fy, cx, cy = _intrinsics_to_pinhole(intr["model"], intr["params"], intr["width"], intr["height"])
        result.append(
            Camera(
                name=image["name"],
                width=int(intr["width"]),
                height=int(intr["height"]),
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                R=qvec2rotmat(image["qvec"]).astype(np.float32),
                T=np.asarray(image["tvec"], dtype=np.float32),
            )
        )
    return sorted(result, key=lambda cam: cam.name)


def _intrinsics_to_pinhole(model: str, params: np.ndarray, width: int, height: int):
    if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
        fx = fy = float(params[0])
        cx = float(params[1]) if len(params) > 1 else width * 0.5
        cy = float(params[2]) if len(params) > 2 else height * 0.5
    elif model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE"}:
        fx = float(params[0])
        fy = float(params[1])
        cx = float(params[2])
        cy = float(params[3])
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {model}")
    return fx, fy, cx, cy


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    q0, q1, q2, q3 = qvec
    return np.array(
        [
            [1 - 2 * q2 * q2 - 2 * q3 * q3, 2 * q1 * q2 - 2 * q0 * q3, 2 * q3 * q1 + 2 * q0 * q2],
            [2 * q1 * q2 + 2 * q0 * q3, 1 - 2 * q1 * q1 - 2 * q3 * q3, 2 * q2 * q3 - 2 * q0 * q1],
            [2 * q3 * q1 - 2 * q0 * q2, 2 * q2 * q3 + 2 * q0 * q1, 1 - 2 * q1 * q1 - 2 * q2 * q2],
        ],
        dtype=np.float32,
    )

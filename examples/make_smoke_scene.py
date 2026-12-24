"""Create a small prepared scene for an end-to-end codec installation check."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

from src.io.gaussian import GaussianCloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory to create.")
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for subdir in ("images", "dense", "teacher_cache/masks"):
        (root / subdir).mkdir(parents=True)

    rng = np.random.default_rng(42)
    count, dim, size = 512, 32, 64
    xyz = rng.uniform(-0.6, 0.6, size=(count, 3)).astype("float32")
    xyz[:, 2] -= 2
    cloud = GaussianCloud(torch.from_numpy(xyz), scale=torch.full((count, 3), 0.035))
    cloud.save_ply(root / "cloud.ply")
    prototypes = rng.normal(size=(2, dim)).astype("float32")
    features = prototypes[(xyz[:, 0] >= 0).astype(int)]
    torch.save(torch.from_numpy(features), root / "source.pt")

    right = np.indices((size, size))[1] >= size // 2
    masks = np.stack([~right, right])
    dense = torch.from_numpy(prototypes[right.astype(int)].transpose(2, 0, 1).copy())
    frames = []
    for index in range(3):
        name = f"view_{index}"
        pose = np.eye(4)
        pose[0, 3] = (index - 1) * 0.03
        frames.append({"file_path": f"images/{name}", "transform_matrix": pose.tolist()})
        Image.fromarray((right * 255).astype("uint8")).convert("RGB").save(root / "images" / f"{name}.png")
        torch.save(dense, root / "dense" / f"{name}.pt")
        np.savez_compressed(root / "teacher_cache/masks" / f"{name}.npz", masks=masks, features=prototypes)

    cameras = {"camera_angle_x": 0.8, "w": size, "h": size, "frames": frames}
    (root / "transforms_train.json").write_text(json.dumps(cameras))
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    config["data"].update(scene=".", gaussians="cloud.ply", source_features="source.pt",
                          proposal_feature_dir="dense", teacher_cache="teacher_cache")
    config["sam"]["checkpoint"] = None
    config["method"].update(latent_iterations=5, render_calibration_iters=2)
    config["output"].update(work_dir="work", decoded_features="decoded.pt")
    (root / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Created {root / 'config.yaml'}")


if __name__ == "__main__":
    main()

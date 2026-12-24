from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F


def load_text_features(path: str | Path, *, normalize: bool = True) -> Dict:
    path = Path(path)
    labels: Optional[List[str]] = None
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        features = data["features"]
        if "labels" in data:
            labels = [str(item) for item in data["labels"].tolist()]
    elif path.suffix == ".npy":
        features = np.load(path)
    elif path.suffix in {".pt", ".pth"}:
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, dict):
            features = payload.get("features", payload.get("text_features"))
            labels = payload.get("labels")
        else:
            features = payload
    elif path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        labels = [str(item["label"]) for item in payload]
        features = np.asarray([item["feature"] for item in payload], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported text feature file: {path}")

    features = torch.as_tensor(features, dtype=torch.float32)
    if features.ndim != 2:
        raise ValueError(f"Text features must have shape [C,D], got {tuple(features.shape)}")
    if normalize:
        features = F.normalize(features, dim=1, eps=1e-6)
    if labels is None:
        labels = [f"class_{idx}" for idx in range(features.shape[0])]
    if len(labels) != features.shape[0]:
        raise ValueError("Number of labels does not match text feature rows.")
    return {"features": features, "labels": labels}

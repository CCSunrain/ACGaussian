#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", action="append", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--text-labels", required=True)
    parser.add_argument("--text-output", required=True)
    parser.add_argument("--featup-root", required=True, help="Path to the FeatUp checkout.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    sys.path.insert(0, args.featup_root)
    from featup.featurizers.MaskCLIP import MaskCLIPFeaturizer
    from featup.featurizers.maskclip import clip
    from featup.util import norm

    def crop_to_divisor(tensor: torch.Tensor, divisor: int) -> torch.Tensor:
        height = tensor.shape[-2] - tensor.shape[-2] % divisor
        width = tensor.shape[-1] - tensor.shape[-1] % divisor
        return tensor[..., :height, :width]

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = MaskCLIPFeaturizer().to(device).eval()
    transform = T.Compose([T.ToTensor(), lambda x: crop_to_divisor(x, 16), norm])

    for scene_arg in args.scene:
        scene = Path(scene_arg).expanduser().resolve()
        image_dir = scene / "images"
        out_dir = Path(args.output_root).expanduser().resolve() / scene.name / "maskclip_features"
        out_dir.mkdir(parents=True, exist_ok=True)
        image_paths = sorted(
            [p for p in image_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        for image_path in tqdm(image_paths, desc=f"MaskCLIP {scene.name}"):
            output_path = out_dir / f"{image_path.stem}_fmap_CxHxW.pt"
            if output_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                features = model(tensor).squeeze(0).detach().cpu().to(torch.float16)
            torch.save(features, output_path)

    labels_payload = np.load(Path(args.text_labels).expanduser().resolve(), allow_pickle=True)
    labels = [str(label) for label in labels_payload["labels"]]
    tokens = clip.tokenize(labels).to(device)
    with torch.no_grad():
        text_features = model.model.encode_text(tokens).float()
        text_features = torch.nn.functional.normalize(text_features, dim=-1).cpu().numpy().astype("float32")
    Path(args.text_output).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        Path(args.text_output).expanduser().resolve(),
        features=text_features,
        labels=np.asarray(labels),
        protocol=np.asarray("maskclip_vit_b16_ade_labels"),
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ADE20K LSeg text features exactly as Feature-3DGS segmentation_metric.py.")
    parser.add_argument("--feature3dgs-root", default="../feature-3dgs")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default="output/feature3dgs_lseg_text_features.npz")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--prompt-templates",
        default=None,
        help="可选 prompt ensemble，逗号分隔；模板中用 {label} 放置类别名。默认严格复刻 Feature-3DGS，只编码原始 label。",
    )
    parser.add_argument("--prompt-batch-size", type=int, default=256)
    args = parser.parse_args()

    root = Path(args.feature3dgs_root).expanduser().resolve()
    lseg_root = root / "encoders" / "lseg_encoder"
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else lseg_root / "demo_e200.ckpt"
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    previous_cwd = Path.cwd()
    sys.path.insert(0, str(lseg_root))
    os.chdir(lseg_root)
    try:
        import clip  # type: ignore
        from modules.lseg_module import LSegModule  # type: ignore
        from segmentation_metric import make_encoder  # type: ignore

        module = LSegModule.load_from_checkpoint(
            checkpoint_path=str(checkpoint),
            data_path=None,
            dataset="ignore",
            backbone="clip_vitl16_384",
            aux=False,
            num_features=256,
            aux_weight=0,
            se_loss=False,
            se_weight=0,
            base_lr=0,
            batch_size=1,
            max_epochs=0,
            ignore_index=-1,
            dropout=0.0,
            scale_inv=False,
            augment=False,
            no_batchnorm=False,
            widehead=True,
            widehead_hr=False,
            map_locatin="cpu",
            arch_option=0,
            strict=True,
            block_depth=0,
            activation="lrelu",
        )
        labels = module.get_labels("ade20k")

        hooks = {
            "clip_vitl16_384": [5, 11, 17, 23],
            "clipRN50x16_vitl16_384": [5, 11, 17, 23],
            "clip_vitb32_384": [2, 5, 8, 11],
        }
        clip_pretrained, _ = make_encoder(
            "clip_vitl16_384",
            features=256,
            groups=1,
            expand=False,
            exportable=False,
            hooks=hooks["clip_vitl16_384"],
            use_readout="project",
        )
        device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
        clip_pretrained = clip_pretrained.to(device).eval()
        prompt_templates = _parse_prompt_templates(args.prompt_templates)
        prompts = _build_prompts(labels, prompt_templates)
        with torch.no_grad():
            prompt_features = []
            for start in range(0, len(prompts), max(1, int(args.prompt_batch_size))):
                tokens = clip.tokenize(prompts[start : start + max(1, int(args.prompt_batch_size))]).to(device)
                encoded = clip_pretrained.encode_text(tokens).float()
                encoded = encoded / encoded.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                prompt_features.append(encoded.cpu())
            stacked = torch.cat(prompt_features, dim=0).reshape(len(labels), len(prompt_templates), -1)
            features = stacked.mean(dim=1)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    finally:
        os.chdir(previous_cwd)

    np.savez_compressed(
        output,
        features=features.cpu().numpy().astype("float32"),
        labels=np.asarray(labels),
        protocol=np.asarray("feature3dgs_lseg_clip_vitl16_384_ade20k"),
        prompt_templates=np.asarray(prompt_templates),
    )
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "output": str(output),
                "feature3dgs_root": str(root),
                "checkpoint": str(checkpoint),
                "num_labels": len(labels),
                "feature_dim": int(features.shape[1]),
                "protocol": (
                    "Feature-3DGS LSeg ADE20K text projection"
                    if args.prompt_templates is None
                    else "ACGaussian LSeg ADE20K prompt ensemble text projection"
                ),
                "prompt_templates": prompt_templates,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved Feature-3DGS LSeg text features to {output}")


def _parse_prompt_templates(value: str | None) -> list[str]:
    if value is None:
        return ["{label}"]
    templates = [item.strip() for item in str(value).split(",") if item.strip()]
    if not templates:
        raise ValueError("--prompt-templates did not contain any non-empty templates.")
    return templates


def _build_prompts(labels: list[str], templates: list[str]) -> list[str]:
    prompts = []
    for label in labels:
        for template in templates:
            if "{label}" in template:
                prompts.append(template.format(label=label))
            else:
                prompts.append(f"{template} {label}".strip())
    return prompts


if __name__ == "__main__":
    main()

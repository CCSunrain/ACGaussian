#!/usr/bin/env python3
"""Configuration-only entry point for ACGaussian."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent


PATH_FIELDS = {
    ("data", "scene"),
    ("data", "gaussians"),
    ("data", "source_features"),
    ("data", "proposal_feature_dir"),
    ("data", "teacher_cache"),
    ("sam", "checkpoint"),
    ("method", "object_graph"),
    ("method", "render_rd_cache"),
    ("output", "work_dir"),
    ("output", "atlas_checkpoint"),
    ("output", "decoded_features"),
}

OPTION_MAP = {
    ("data", "scene"): "--scene",
    ("data", "images"): "--images",
    ("data", "gaussians"): "--gaussians",
    ("data", "source_features"): "--source-features",
    ("data", "proposal_feature_dir"): "--proposal-feature-dir",
    ("data", "teacher_cache"): "--teacher-cache",
    ("sam", "checkpoint"): "--sam-checkpoint",
    ("sam", "model_type"): "--sam-model-type",
    ("sam", "points_per_side"): "--sam-points-per-side",
    ("method", "latent_iterations"): "--latent-iterations",
    ("method", "latent_dim"): "--latent-dim",
    ("method", "residual_latent_bits"): "--residual-latent-bits",
    ("method", "rd_lambda"): "--rd-lambda",
    ("method", "distortion_mode"): "--distortion-mode",
    ("method", "render_rd_mode"): "--render-rd-mode",
    ("method", "render_rd_cache"): "--render-rd-cache",
    ("method", "render_rd_projection_dim"): "--render-rd-projection-dim",
    ("method", "render_rd_max_views"): "--render-rd-max-views",
    ("method", "render_rd_target_stride"): "--render-rd-target-stride",
    ("method", "render_distortion_weight"): "--render-distortion-weight",
    ("method", "render_calibration_iters"): "--render-calibration-iters",
    ("method", "render_calibration_lr"): "--render-calibration-lr",
    ("method", "render_calibration_view_batch"): "--render-calibration-view-batch",
    ("method", "render_calibration_gaussian_batch_size"): "--render-calibration-gaussian-batch-size",
    ("method", "num_residual_layers"): "--num-residual-layers",
    ("method", "residual_tokens_per_object"): "--residual-tokens-per-object",
    ("method", "object_min_units"): "--object-min-units",
    ("method", "atlas_kmeans_iters"): "--atlas-kmeans-iters",
    ("method", "partition_mode"): "--partition-mode",
    ("method", "atlas_block_budget_scale"): "--atlas-block-budget-scale",
    ("method", "object_graph"): "--object-graph",
    ("method", "object_graph_mode"): "--object-graph-mode",
    ("method", "object_graph_feature_cosine_threshold"): "--object-graph-feature-cosine-threshold",
    ("method", "object_graph_boundary_penalty"): "--object-graph-boundary-penalty",
    ("method", "object_graph_min_edge_count"): "--object-graph-min-edge-count",
    ("method", "object_graph_min_merge_score"): "--object-graph-min-merge-score",
    ("method", "object_graph_max_neighbor_edges"): "--object-graph-max-neighbor-edges",
    ("method", "object_graph_reliability_mode"): "--object-graph-reliability-mode",
    ("method", "max_unit_proposals"): "--max-unit-proposals",
    ("method", "max_views"): "--max-views",
    ("method", "rasterizer_mask_chunk_size"): "--rasterizer-mask-chunk-size",
    ("runtime", "device"): "--device",
    ("output", "work_dir"): "--work-dir",
}


def load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    for section in ("data", "sam", "method", "output", "runtime"):
        value = raw.get(section, {})
        if not isinstance(value, dict):
            raise ValueError(f"Configuration section '{section}' must be a mapping.")
        raw.setdefault(section, value)
    return raw


def resolve_value(config_path: Path, section: str, key: str, value: Any) -> Any:
    if value is None or (section, key) not in PATH_FIELDS:
        return value
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = (config_path.parent / path).resolve()
    return path


def require(config: dict[str, Any], section: str, key: str) -> Any:
    value = config[section].get(key)
    if value in (None, ""):
        raise ValueError(f"Missing required configuration value: {section}.{key}")
    return value


def command_from_config(config_path: Path, config: dict[str, Any]) -> list[str]:
    for section, key in (
        ("data", "scene"),
        ("data", "source_features"),
        ("data", "proposal_feature_dir"),
        ("output", "work_dir"),
    ):
        require(config, section, key)

    command = [sys.executable, str(ROOT / "scripts" / "run_scene.py")]
    for (section, key), option in OPTION_MAP.items():
        value = config[section].get(key)
        if value is None:
            continue
        value = resolve_value(config_path, section, key, value)
        command.extend([option, str(value)])

    if not bool(config["method"].get("normalize_source_features", True)):
        command.append("--no-normalize-source-features")
    command.append("--skip-existing" if bool(config["runtime"].get("skip_existing", True)) else "--no-skip-existing")
    if bool(config["runtime"].get("force_compression", False)):
        command.append("--force-compression")
    if bool(config["runtime"].get("dry_run", False)):
        command.append("--dry-run")
    return command


def run(command: list[str]) -> None:
    print("Running:", " ".join(command), flush=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) if not env.get("PYTHONPATH") else f"{ROOT}{os.pathsep}{env['PYTHONPATH']}"
    env["MKL_THREADING_LAYER"] = "GNU"
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def find_atlas(config_path: Path, config: dict[str, Any]) -> Path:
    explicit = config["output"].get("atlas_checkpoint")
    if explicit:
        checkpoint = Path(resolve_value(config_path, "output", "atlas_checkpoint", explicit))
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Configured atlas checkpoint does not exist: {checkpoint}")
        return checkpoint

    work_dir = Path(resolve_value(config_path, "output", "work_dir", require(config, "output", "work_dir")))
    candidates = sorted(work_dir.glob("**/semantic_atlas_compact_fp16.pt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No compact atlas checkpoint found below {work_dir}")
    if len(candidates) > 1:
        print(f"Found {len(candidates)} checkpoints; decoding the newest one: {candidates[-1]}")
    return candidates[-1]


def decode_if_requested(config_path: Path, config: dict[str, Any]) -> None:
    if not bool(config["output"].get("decode_features", True)):
        return
    if bool(config["runtime"].get("dry_run", False)):
        print("Dry run: skipping post-compression decoding.")
        return

    scene = Path(resolve_value(config_path, "data", "scene", require(config, "data", "scene")))
    gaussian_value = config["data"].get("gaussians")
    gaussians = (
        Path(resolve_value(config_path, "data", "gaussians", gaussian_value))
        if gaussian_value
        else scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    )
    decoded_value = require(config, "output", "decoded_features")
    decoded = Path(resolve_value(config_path, "output", "decoded_features", decoded_value))
    decoded.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = find_atlas(config_path, config)
    device = str(config["runtime"].get("device", "cuda:0"))
    run(
        [
            sys.executable,
            str(ROOT / "scripts" / "decode_atlas_to_source_features.py"),
            "--gaussians",
            str(gaussians),
            "--model",
            str(checkpoint),
            "--output",
            str(decoded),
            "--device",
            device,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ACGaussian from one YAML configuration.")
    parser.add_argument(
        "config",
        nargs="?",
        default="config.yaml",
        help="Configuration file (default: config.yaml).",
    )
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    run(command_from_config(config_path, config))
    decode_if_requested(config_path, config)


if __name__ == "__main__":
    main()

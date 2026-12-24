#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ACGaussian atlas-rd semantic atlas pipeline for one scene.")
    parser.add_argument("--scene", required=True, help="Scene root with images, cameras, point_cloud, source features, and dense proposal features.")
    parser.add_argument("--work-dir", default=None, help="Output directory. Defaults to output/scenes/<scene-name>.")
    parser.add_argument("--images", default="images")
    parser.add_argument("--gaussians", default=None, help="Gaussian PLY. Defaults to <scene>/point_cloud/iteration_30000/point_cloud.ply.")
    parser.add_argument(
        "--proposal-feature-dir",
        required=True,
        help="Dense feature maps used to pool SAM proposal_features for evidence/units.",
    )
    parser.add_argument("--source-features", required=True, help="source_gaussian_features.pt payload to compress.")
    parser.add_argument("--no-normalize-source-features", action="store_true")
    parser.add_argument("--teacher-cache", default=None, help="Teacher cache root. Defaults to <scene>/teacher_cache.")
    parser.add_argument("--fcgs-root", default=None, help="Optional external FCGS/3DGS loader root for compatible cameras.")
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--sam-checkpoint", default="encoders/sam_encoder/checkpoints/sam_vit_h_4b8939.pth")
    parser.add_argument("--sam-model-type", default="vit_h")
    parser.add_argument("--sam-points-per-side", type=int, default=32)

    parser.add_argument("--latent-iterations", type=int, default=2500)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--residual-latent-bits", type=int, choices=[0, 8], default=8)
    parser.add_argument("--rd-lambda", type=float, default=0.01)
    parser.add_argument("--distortion-mode", choices=["open-vocab-rd", "latent-mse"], default="open-vocab-rd")
    parser.add_argument("--render-rd-mode", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--render-rd-cache", default=None)
    parser.add_argument("--render-rd-projection-dim", type=int, default=128)
    parser.add_argument("--render-rd-max-views", type=int, default=32)
    parser.add_argument("--render-rd-target-stride", type=int, default=4)
    parser.add_argument("--render-distortion-weight", type=float, default=1.0)
    parser.add_argument("--render-calibration-iters", type=int, default=100)
    parser.add_argument("--render-calibration-lr", type=float, default=1e-2)
    parser.add_argument("--render-calibration-view-batch", type=int, default=2)
    parser.add_argument("--render-calibration-gaussian-batch-size", type=int, default=4096)
    parser.add_argument("--num-residual-layers", type=int, default=1)
    parser.add_argument("--residual-tokens-per-object", type=int, default=16)
    parser.add_argument("--object-min-units", type=int, default=16)
    parser.add_argument("--atlas-kmeans-iters", type=int, default=16)
    parser.add_argument("--partition-mode", choices=["adaptive-rd", "units", "objects"], default="adaptive-rd")
    parser.add_argument("--atlas-block-budget-scale", type=float, default=3.6)

    parser.add_argument("--object-graph", default=None, help="Optional precomputed object_graph.pt.")
    parser.add_argument(
        "--object-graph-mode",
        choices=["unit-graph", "direct-gaussian"],
        default="unit-graph",
        help="unit-graph uses proposal units first; direct-gaussian is the w/o-unit ablation.",
    )
    parser.add_argument("--object-graph-feature-cosine-threshold", type=float, default=0.90)
    parser.add_argument("--object-graph-boundary-penalty", type=float, default=0.30)
    parser.add_argument("--object-graph-min-edge-count", type=int, default=2)
    parser.add_argument("--object-graph-min-merge-score", type=float, default=0.88)
    parser.add_argument("--object-graph-max-neighbor-edges", type=int, default=0)
    parser.add_argument("--direct-gaussian-neighbor-k", type=int, default=8)
    parser.add_argument("--direct-gaussian-neighbor-window", type=int, default=32)
    parser.add_argument("--direct-gaussian-min-object-size", type=int, default=20)
    parser.add_argument("--direct-gaussian-similarity-chunk-size", type=int, default=131072)
    parser.add_argument(
        "--object-graph-reliability-mode",
        choices=["auto", "off", "light", "full"],
        default="auto",
        help="Reliability fields stored in object_graph.pt. auto resolves to light for the atlas-rd mainline.",
    )
    parser.add_argument("--max-unit-proposals", type=int, default=128)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--rasterizer-mask-chunk-size", type=int, default=16)

    parser.add_argument("--eval", action="store_true", help="After compacting, run feature-map agreement / paper protocol evaluation.")
    parser.add_argument("--text-features", default=None, help="Text feature .npz in the same space as --feature-dir.")
    parser.add_argument(
        "--metric-protocol",
        choices=["debug-agreement", "feature3dgs-paper"],
        default="debug-agreement",
        help="Generic scenes use debug-agreement; feature3dgs-paper is for Replica protocol runs.",
    )
    parser.add_argument("--feature3dgs-split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--num-classes", type=int, default=7)
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--feature3dgs-decoder", default=None, help="Optional Feature-3DGS speed-up decoder_chkpnt*.pth.")
    parser.add_argument("--extra-semantic-storage", action="append", default=[])

    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--force-compression",
        action="store_true",
        help="Rebuild compression stages while reusing prepared source/dense inputs so compression_timing is complete.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    scene = Path(args.scene).expanduser().resolve()
    if not scene.is_dir():
        raise FileNotFoundError(f"Missing scene directory: {scene}")

    work_dir = Path(args.work_dir).expanduser().resolve() if args.work_dir else root / "output" / "scenes" / scene.name
    work_dir.mkdir(parents=True, exist_ok=True)

    gaussians = _resolve_scene_or_root(args.gaussians, scene, root) if args.gaussians else scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    source_features = _resolve_scene_or_root(args.source_features, scene, root)
    proposal_feature_dir = _resolve_scene_or_root(args.proposal_feature_dir, scene, root)
    eval_feature_dir = proposal_feature_dir
    teacher_cache = _resolve_scene_or_root(args.teacher_cache, scene, root) if args.teacher_cache else scene / "teacher_cache"
    feature3dgs_decoder = _resolve_scene_or_root(args.feature3dgs_decoder, scene, root) if args.feature3dgs_decoder else None
    extra_semantic_storage = [_resolve_scene_or_root(path, scene, root) for path in args.extra_semantic_storage]

    if not gaussians.exists():
        raise FileNotFoundError(f"Missing Gaussian point cloud: {gaussians}")
    if not source_features.exists():
        raise FileNotFoundError(f"Missing source feature payload: {source_features}")
    if feature3dgs_decoder is not None and not feature3dgs_decoder.exists():
        raise FileNotFoundError(f"Missing Feature-3DGS decoder: {feature3dgs_decoder}")
    for path in extra_semantic_storage:
        if not path.exists():
            raise FileNotFoundError(f"Missing extra semantic storage: {path}")
    if not has_feature_maps(proposal_feature_dir):
        raise FileNotFoundError(f"Missing proposal dense feature directory: {proposal_feature_dir}")
    if args.eval and not has_feature_maps(eval_feature_dir):
        raise FileNotFoundError(f"--eval requires dense GT feature maps: {eval_feature_dir}")

    ensure_teacher_cache(
        root,
        scene,
        proposal_feature_dir,
        teacher_cache,
        args,
    )

    structure_work = work_dir / structure_dir_name(args)
    evidence = structure_work / "evidence.pt"
    units = structure_work / "units.pt"
    latent_model_name = (
        f"mlp_latent_l{args.latent_dim}_u{args.max_unit_proposals}_allres_{args.latent_iterations}.pt"
        if args.object_graph_mode == "unit-graph"
        else f"mlp_latent_l{args.latent_dim}_{structure_work.name}_allres_{args.latent_iterations}.pt"
    )
    latent_model = work_dir / latent_model_name
    object_graph = (
        _resolve_root(args.object_graph, root)
        if args.object_graph
        else work_dir
        / (f"object_graph_u{args.max_unit_proposals}.pt" if args.object_graph_mode == "unit-graph" else f"object_graph_{structure_work.name}.pt")
    )
    atlas_dir = work_dir / atlas_dir_name(args)
    atlas_model = atlas_dir / "semantic_atlas.pt"
    atlas_compact_model = atlas_dir / "semantic_atlas_compact_fp16.pt"
    atlas_report = atlas_dir / "report.json"
    atlas_metrics = atlas_dir / "metrics.json"
    atlas_table = atlas_dir / "table.csv"
    timing_path = atlas_dir / "compression_timing.json"
    render_rd_cache = resolve_render_rd_cache(work_dir, root, args)
    timing = new_timing_payload(scene.name, args)

    if args.force_compression or not _skip(evidence, args):
        timing["steps"]["evidence_seconds"] = timed(
            lambda: run_evidence_builder(root, scene, gaussians, teacher_cache, evidence, args)
        )
    else:
        timing["skipped"].append("evidence")
    if args.object_graph_mode == "direct-gaussian":
        if args.force_compression or not direct_gaussian_current(units, object_graph, source_features, gaussians, evidence, args):
            timing["steps"]["units_seconds"] = 0.0
            timing["steps"]["object_graph_seconds"] = timed(
                lambda: run_direct_gaussian_object_builder(root, gaussians, source_features, evidence, units, object_graph, args)
            )
        else:
            timing["skipped"].extend(["units", "object_graph"])
    elif args.force_compression or not units_current(units, evidence, args):
        timing["steps"]["units_seconds"] = timed(lambda: run_unit_builder(root, gaussians, evidence, units, args))
    else:
        timing["skipped"].append("units")

    if args.force_compression or not current_checkpoint(latent_model, units, source_features, args=args):
        command = [
                sys.executable,
                root / "scripts" / "train_latent.py",
                "--units",
                units,
                "--source-features",
                source_features,
                "--output",
                latent_model,
                "--latent-dim",
                args.latent_dim,
                "--hidden-dims",
                "256,128,64",
                "--iterations",
                args.latent_iterations,
                "--batch-size",
                32768,
                "--lr",
                "1e-3",
                "--lambda-mse",
                0.05,
                "--lambda-latent-l2",
                "1e-4",
                "--residual-source",
                "all",
                "--residual-max-points",
                500000,
                "--device",
                args.device,
        ]
        if args.no_normalize_source_features:
            command.append("--no-normalize-source-features")
        timing["steps"]["latent_fit_seconds"] = timed(lambda: run(command, dry_run=args.dry_run))
    else:
        timing["skipped"].append("latent_fit")

    if args.object_graph_mode != "direct-gaussian" and (
        args.force_compression or not (object_graph_matches(object_graph, args) and _is_current(object_graph, evidence, units))
    ):
        timing["steps"]["object_graph_seconds"] = timed(
            lambda: run(
                [
                    sys.executable,
                    root / "scripts" / "build_object_graph.py",
                    "--gaussians",
                    gaussians,
                    "--evidence",
                    evidence,
                    "--units",
                    units,
                    "--output",
                    object_graph,
                    "--feature-cosine-threshold",
                    args.object_graph_feature_cosine_threshold,
                    "--boundary-penalty",
                    args.object_graph_boundary_penalty,
                    "--min-edge-count",
                    args.object_graph_min_edge_count,
                    "--min-merge-score",
                    args.object_graph_min_merge_score,
                    "--max-neighbor-edges",
                    args.object_graph_max_neighbor_edges,
                    "--reliability-mode",
                    resolved_object_graph_reliability_mode(args),
                ],
                dry_run=args.dry_run,
            )
        )
    elif args.object_graph_mode != "direct-gaussian":
        timing["skipped"].append("object_graph")

    if render_rd_enabled(args) and render_rd_cache is not None:
        if args.force_compression or not (args.skip_existing and _is_current(render_rd_cache, source_features, gaussians)):
            timing["steps"]["render_rd_cache_seconds"] = timed(
                lambda: run_render_rd_cache_builder(root, scene, gaussians, source_features, render_rd_cache, args)
            )
        else:
            print(f"Reusing render RD cache: {render_rd_cache}")
            timing["skipped"].append("render_rd_cache")

    atlas_inputs = [latent_model, object_graph, source_features]
    if render_rd_enabled(args) and render_rd_cache is not None:
        atlas_inputs.append(render_rd_cache)
    if args.force_compression or not (
        args.skip_existing
        and atlas_report.exists()
        and _is_current(atlas_compact_model, *atlas_inputs)
    ):
        command: list[Any] = [
                sys.executable,
                root / "scripts" / "build_semantic_atlas.py",
                "--model",
                latent_model,
                "--object-graph",
                object_graph,
                "--units",
                units,
                "--partition-mode",
                args.partition_mode,
                "--atlas-block-budget-scale",
                args.atlas_block_budget_scale,
                "--source-features",
                source_features,
                "--gaussians",
                gaussians,
                "--output-model",
                atlas_model,
                "--output-json",
                atlas_report,
                "--rd-lambda",
                args.rd_lambda,
                "--distortion-mode",
                args.distortion_mode,
                "--render-distortion-weight",
                args.render_distortion_weight,
                "--render-calibration-iters",
                args.render_calibration_iters if render_rd_enabled(args) else 0,
                "--render-calibration-lr",
                args.render_calibration_lr,
                "--render-calibration-view-batch",
                args.render_calibration_view_batch,
                "--render-calibration-gaussian-batch-size",
                args.render_calibration_gaussian_batch_size,
                "--num-residual-layers",
                args.num_residual_layers,
                "--residual-tokens-per-object",
                args.residual_tokens_per_object,
                "--object-min-units",
                args.object_min_units,
                "--kmeans-iters",
                args.atlas_kmeans_iters,
                "--device",
                args.device,
        ]
        if render_rd_enabled(args) and render_rd_cache is not None:
            command.extend(["--render-rd-cache", render_rd_cache])
        if args.no_normalize_source_features:
            command.extend(["--no-normalize-source-features", "--no-normalize-outputs"])
        timing["steps"]["atlas_fit_seconds"] = timed(lambda: run(command, dry_run=args.dry_run))
        timing["steps"]["compact_seconds"] = timed(
            lambda: run(
                [
                    sys.executable,
                    root / "scripts" / "compact.py",
                    "--input",
                    atlas_model,
                    "--output",
                    atlas_compact_model,
                    "--float-dtype",
                    "float16",
                    "--index-dtype",
                    "auto",
                    "--residual-latent-bits",
                    args.residual_latent_bits,
                ],
                dry_run=args.dry_run,
            )
        )
        if not args.dry_run and atlas_model.exists():
            atlas_model.unlink()
            print(f"Removed intermediate atlas checkpoint: {atlas_model}")
    else:
        print(f"Reusing existing object semantic atlas: {atlas_compact_model}")
        timing["skipped"].extend(["atlas_fit", "compact"])

    finalized_timing = finalize_timing(timing, timing_path, args)
    attach_timing_to_report(atlas_report, finalized_timing)

    if args.eval:
        if not args.text_features:
            raise ValueError("--eval requires --text-features.")
        eval_scene(
            root,
            scene,
            eval_feature_dir,
            teacher_cache,
            gaussians,
            atlas_compact_model,
            atlas_metrics,
            atlas_table,
            feature3dgs_decoder,
            extra_semantic_storage,
            args,
        )
        attach_timing_to_metrics(atlas_metrics, finalized_timing)

    print(f"Done. Main output: {atlas_dir}")


def ensure_teacher_cache(
    root: Path,
    scene: Path,
    feature_dir: Path,
    teacher_cache: Path,
    args: argparse.Namespace,
) -> None:
    mask_dir = teacher_cache / "masks"
    if teacher_cache_ready(mask_dir, require_features=True) and args.skip_existing:
        print(f"Teacher cache ready: {mask_dir}")
        return
    has_existing_masks = mask_dir.is_dir() and any(mask_dir.glob("*.npz"))
    sam_checkpoint = _resolve_root(args.sam_checkpoint, root)
    if not has_existing_masks and not sam_checkpoint.exists():
        raise FileNotFoundError(
            f"Teacher cache is missing and SAM checkpoint was not found: {sam_checkpoint}. "
            "Pass --teacher-cache or --sam-checkpoint."
        )
    command: list[Any] = [
        sys.executable,
        root / "scripts" / "make_cache.py",
        "--scene",
        scene,
        "--images",
        args.images,
        "--output",
        teacher_cache,
        "--sam-model-type",
        args.sam_model_type,
        "--sam-points-per-side",
        args.sam_points_per_side,
        "--device",
        args.device,
    ]
    if has_existing_masks:
        command.extend(["--masks-dir", mask_dir])
    else:
        command.extend(["--sam-checkpoint", sam_checkpoint])
    command.extend(["--feature-dir", feature_dir])
    run(command, dry_run=args.dry_run)


def run_evidence_builder(root: Path, scene: Path, gaussians: Path, teacher_cache: Path, output: Path, args: argparse.Namespace) -> None:
    run(
        [
            sys.executable,
            root / "scripts" / "build_evidence.py",
            "--scene",
            scene,
            "--gaussians",
            gaussians,
            "--teacher-cache",
            teacher_cache,
            "--output",
            output,
            "--images",
            args.images,
            "--backend",
            "auto",
            "--mask-dilate",
            1,
            "--min-evidence",
            "1e-4",
            "--min-radius-px",
            1.0,
            "--max-radius-px",
            32.0,
            "--radius-scale",
            1.0,
            "--support-sigma",
            3.0,
            "--sample-stride",
            1,
            "--alpha-scale",
            1.0,
            "--alpha-clip",
            0.95,
            "--rasterizer-chunk-size",
            256,
            "--rasterizer-device",
            args.device,
            "--rasterizer-mask-chunk-size",
            args.rasterizer_mask_chunk_size,
        ],
        dry_run=args.dry_run,
    )


def run_unit_builder(root: Path, gaussians: Path, evidence: Path, output: Path, args: argparse.Namespace) -> None:
    run(
        [
            sys.executable,
            root / "scripts" / "build_units.py",
            "--evidence",
            evidence,
            "--output",
            output,
            "--gaussians",
            gaussians,
            "--feature-cosine-threshold",
            0.94,
            "--support-iou-threshold",
            0.02,
            "--min-unit-size",
            20,
            "--max-feature-pairs",
            4000,
            "--feature-knn",
            48,
            "--feature-block-size",
            512,
            "--centroid-distance-scale",
            0.60,
            "--centroid-distance-bias",
            0.03,
            "--min-radius-ratio",
            0.10,
            "--max-unit-proposals",
            args.max_unit_proposals,
            "--neighbor-k",
            8,
            "--neighbor-window",
            32,
            "--neighbor-max-points",
            0,
            "--neighbor-device",
            args.device,
        ],
        dry_run=args.dry_run,
    )


def run_direct_gaussian_object_builder(
    root: Path,
    gaussians: Path,
    source_features: Path,
    evidence: Path,
    units: Path,
    object_graph: Path,
    args: argparse.Namespace,
) -> None:
    command: list[Any] = [
        sys.executable,
        root / "scripts" / "build_direct_gaussian_objects.py",
        "--gaussians",
        gaussians,
        "--source-features",
        source_features,
        "--evidence",
        evidence,
        "--output-units",
        units,
        "--output-object-graph",
        object_graph,
        "--feature-cosine-threshold",
        args.object_graph_feature_cosine_threshold,
        "--neighbor-k",
        args.direct_gaussian_neighbor_k,
        "--neighbor-window",
        args.direct_gaussian_neighbor_window,
        "--neighbor-device",
        args.device,
        "--min-object-size",
        args.direct_gaussian_min_object_size,
        "--similarity-chunk-size",
        args.direct_gaussian_similarity_chunk_size,
        "--reliability-mode",
        resolved_object_graph_reliability_mode(args),
    ]
    if args.no_normalize_source_features:
        command.append("--no-normalize-source-features")
    run(command, dry_run=args.dry_run)


def eval_scene(
    root: Path,
    scene: Path,
    feature_dir: Path,
    teacher_cache: Path,
    source_gaussians: Path,
    compact_model: Path,
    metrics: Path,
    table: Path,
    feature3dgs_decoder: Path | None,
    extra_semantic_storage: list[Path],
    args: argparse.Namespace,
) -> None:
    command: list[Any] = [
        sys.executable,
        root / "scripts" / "eval_scene.py",
        "--scene",
        scene,
        "--gaussians",
        source_gaussians,
        "--model",
        compact_model,
        "--storage-gaussians",
        source_gaussians,
        "--teacher-cache",
        teacher_cache,
        "--gt-feature-dir",
        feature_dir,
        "--text-features",
        _resolve_root(args.text_features, root),
        "--num-classes",
        args.num_classes,
        "--metric-protocol",
        args.metric_protocol,
        "--feature3dgs-split",
        args.feature3dgs_split,
        "--render-backend",
        "rasterizer",
        "--rasterizer-device",
        args.device,
        "--seg-device",
        args.device,
        "--rasterizer-gaussian-batch-size",
        8192,
        "--storage-for-table",
        "semantic",
        "--keep-render-on-device",
        "--method-name",
        args.method_name or default_method_name(args),
        "--output",
        metrics,
        "--csv-output",
        table,
    ]
    if args.max_views is not None:
        command.extend(["--max-views", args.max_views])
    if args.no_normalize_source_features:
        command.append("--no-normalize-source-features")
    if feature3dgs_decoder is not None:
        command.extend(["--feature3dgs-decoder", feature3dgs_decoder])
    for path in extra_semantic_storage:
        command.extend(["--extra-semantic-storage", path])
    run(command, dry_run=args.dry_run)


def run_render_rd_cache_builder(root: Path, scene: Path, gaussians: Path, source_features: Path, output: Path, args: argparse.Namespace) -> None:
    command: list[Any] = [
            sys.executable,
            root / "scripts" / "build_render_rd_cache.py",
            "--scene",
            scene,
            "--gaussians",
            gaussians,
            "--source-features",
            source_features,
            "--output",
            output,
            "--images",
            args.images,
            "--device",
            args.device,
            "--projection-dim",
            args.render_rd_projection_dim,
            "--max-views",
            args.render_rd_max_views,
            "--target-stride",
            args.render_rd_target_stride,
    ]
    if args.no_normalize_source_features:
        command.append("--no-normalize-source-features")
    run(command, dry_run=args.dry_run)


def timed(fn) -> float:
    start = time.perf_counter()
    fn()
    return float(time.perf_counter() - start)


def new_timing_payload(scene_name: str, args: argparse.Namespace) -> dict[str, Any]:
    required_steps = [
        "evidence",
        "units",
        "latent_fit",
        "object_graph",
        "atlas_fit",
        "compact",
    ]
    if render_rd_enabled(args):
        required_steps.append("render_rd_cache")
    return {
        "format": "acgaussian_compression_timing_v1",
        "scene": scene_name,
        "scope": "prepared source features + prepared dense proposal features/SAM cache to semantic_atlas_compact_fp16.pt",
        "includes": [
            "evidence projection",
            "unit construction",
            "latent fitting",
            "object graph construction",
            "render RD cache construction when enabled",
            "atlas/residual fitting",
            "compact serialization",
        ],
        "excludes": [
            "external source feature field training",
            "external 2D dense feature extraction",
            "dense feature lift into source features",
            "SAM mask extraction / teacher cache preparation",
            "evaluation rendering",
        ],
        "required_steps": required_steps,
        "steps": {
            "evidence_seconds": None,
            "units_seconds": None,
            "latent_fit_seconds": None,
            "object_graph_seconds": None,
            "render_rd_cache_seconds": None,
            "atlas_fit_seconds": None,
            "compact_seconds": None,
        },
        "skipped": [],
        "compression_seconds": None,
        "structure_seconds": None,
        "complete": False,
    }


def finalize_timing(payload: dict[str, Any], path: Path, args: argparse.Namespace) -> dict[str, Any]:
    steps = payload.get("steps", {})
    required = list(payload.get("required_steps", []))
    missing = [step for step in required if steps.get(f"{step}_seconds") is None]
    payload["complete"] = not missing
    payload["missing_steps"] = missing
    measured_values = [float(value) for value in steps.values() if value is not None]
    payload["measured_seconds"] = float(sum(measured_values)) if measured_values else None
    structure_names = ("units_seconds", "latent_fit_seconds", "object_graph_seconds", "render_rd_cache_seconds")
    structure_values = [float(steps[name]) for name in structure_names if steps.get(name) is not None]
    payload["structure_seconds"] = float(sum(structure_values)) if structure_values else None
    payload["compression_seconds"] = float(sum(measured_values)) if payload["complete"] else None
    if args.dry_run:
        return payload
    if not getattr(args, "force_compression", False) and not payload["complete"] and path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and existing.get("complete") and existing.get("format") == payload.get("format"):
            print(f"Keeping existing complete compression timing: {path}")
            return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved compression timing: {path}")
    return payload


def timing_table_fields(timing: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(timing, dict):
        return {}
    steps = timing.get("steps", {}) if isinstance(timing.get("steps"), dict) else {}
    return {
        "CompressionSeconds": _float_or_none(timing.get("compression_seconds")),
        "CompressionMeasuredSeconds": _float_or_none(timing.get("measured_seconds")),
        "CompressionTimingComplete": bool(timing.get("complete", False)),
        "EvidenceSeconds": _float_or_none(steps.get("evidence_seconds")),
        "StructureSeconds": _float_or_none(timing.get("structure_seconds")),
        "LatentFitSeconds": _float_or_none(steps.get("latent_fit_seconds")),
        "ObjectGraphSeconds": _float_or_none(steps.get("object_graph_seconds")),
        "RenderRDCacheSeconds": _float_or_none(steps.get("render_rd_cache_seconds")),
        "AtlasFitSeconds": _float_or_none(steps.get("atlas_fit_seconds")),
        "CompactSeconds": _float_or_none(steps.get("compact_seconds")),
    }


def attach_timing_to_report(report_path: Path, timing: dict[str, Any]) -> None:
    if not report_path.exists():
        return
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    payload["compression_timing"] = timing
    payload.update(timing_table_fields(timing))
    report_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def attach_timing_to_metrics(metrics_path: Path, timing: dict[str, Any]) -> None:
    if not metrics_path.exists():
        return
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    fields = timing_table_fields(timing)
    if isinstance(payload.get("table"), dict):
        payload["table"].update(fields)
    else:
        payload.update(fields)
    payload["compression_timing"] = timing
    metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def default_method_name(args: argparse.Namespace) -> str:
    return (
        f"ACGaussian-atlas-rd-{distortion_tag(args)}{render_tag(args)}{object_graph_mode_tag(args)}-l{args.latent_dim}"
        f"-r{args.num_residual_layers}x{args.residual_tokens_per_object}"
        f"-lambda{_float_tag(float(args.rd_lambda))}"
    )


def atlas_dir_name(args: argparse.Namespace) -> str:
    partition = {
        "adaptive-rd": "adaptive",
        "units": "unitblocks",
        "objects": "objectblocks",
    }.get(getattr(args, "partition_mode", "adaptive-rd"), "adaptive")
    return (
        f"atlas_rd_{distortion_tag(args)}{render_tag(args)}{object_graph_mode_tag(args)}_l{args.latent_dim}_u{args.max_unit_proposals}"
        f"_{partition}_r{args.num_residual_layers}x{args.residual_tokens_per_object}"
        f"_objmin{args.object_min_units}_lambda{_float_tag(float(args.rd_lambda))}"
    )


def structure_dir_name(args: argparse.Namespace) -> str:
    if getattr(args, "object_graph_mode", "unit-graph") == "direct-gaussian":
        return (
            f"structure_directg_k{int(args.direct_gaussian_neighbor_k)}"
            f"_w{int(args.direct_gaussian_neighbor_window)}"
            f"_thr{_float_tag(float(args.object_graph_feature_cosine_threshold))}"
        )
    return f"structure_u{args.max_unit_proposals}"


def object_graph_mode_tag(args: argparse.Namespace) -> str:
    return "_directg" if getattr(args, "object_graph_mode", "unit-graph") == "direct-gaussian" else ""


def distortion_tag(args: argparse.Namespace) -> str:
    return "ovrd" if getattr(args, "distortion_mode", "open-vocab-rd") == "open-vocab-rd" else "mse"


def render_tag(args: argparse.Namespace) -> str:
    return "_rrd" if render_rd_enabled(args) else ""


def render_rd_enabled(args: argparse.Namespace) -> bool:
    return str(getattr(args, "render_rd_mode", "auto")) != "off" and float(getattr(args, "render_distortion_weight", 0.0)) > 0


def resolve_render_rd_cache(work_dir: Path, root: Path, args: argparse.Namespace) -> Path | None:
    if not render_rd_enabled(args):
        return None
    if args.render_rd_cache:
        return _resolve_root(args.render_rd_cache, root)
    return work_dir / "render_rd_cache.pt"


def _float_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def has_feature_maps(path: Path) -> bool:
    return path.is_dir() and (any(path.glob("*_fmap_CxHxW.pt")) or any(path.glob("*.pt")))


def teacher_cache_ready(mask_dir: Path, *, require_features: bool = True) -> bool:
    if not mask_dir.is_dir():
        return False
    samples = sorted(mask_dir.glob("*.npz"))[:8]
    if not samples:
        return False
    for path in samples:
        with np.load(path, allow_pickle=True) as data:
            if "masks" in data and (not require_features or "features" in data):
                return True
    return False


def object_graph_matches(path: Path, args: argparse.Namespace) -> bool:
    if not args.skip_existing or not path.exists():
        return False
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"Cannot read object graph metadata, will rebuild: {path} ({exc})")
        return False
    if not isinstance(payload, dict) or payload.get("format") != "osg_rdgs_object_graph_v1":
        return False
    actual_mode = str(payload.get("config", {}).get("mode", "unit-graph"))
    if actual_mode != str(getattr(args, "object_graph_mode", "unit-graph")):
        print(f"Rebuilding object graph because mode changed: {path}")
        return False
    reliability_mode = resolved_object_graph_reliability_mode(args)
    if reliability_mode in {"light", "full"} and "object_teacher_reliability" not in payload:
        print(f"Rebuilding object graph because object teacher reliability is missing: {path}")
        return False
    required_reliability_fields = (
        "object_view_feature_consistency",
        "object_mask_disagreement",
        "object_teacher_uncertainty",
    )
    if reliability_mode == "full" and any(field not in payload for field in required_reliability_fields):
        print(f"Rebuilding object graph because full reliability fields are missing: {path}")
        return False
    expected = {
        "feature_cosine_threshold": float(args.object_graph_feature_cosine_threshold),
        "boundary_penalty": float(args.object_graph_boundary_penalty),
        "min_edge_count": int(args.object_graph_min_edge_count),
        "min_merge_score": float(args.object_graph_min_merge_score),
        "max_neighbor_edges": int(args.object_graph_max_neighbor_edges),
    }
    if not _dict_values_match(payload.get("config"), expected):
        print(f"Rebuilding object graph because config changed: {path}")
        return False
    print(f"Reusing existing: {path}")
    return True


def units_current(path: Path, evidence: Path, args: argparse.Namespace) -> bool:
    if not args.skip_existing or not path.exists():
        return False
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"Cannot read units metadata, will rebuild: {path} ({exc})")
        return False
    if not isinstance(payload, dict) or payload.get("format") != "osg_rdgs_units_v1":
        return False
    feature_source = str(payload.get("unit_builder", {}).get("feature_source", ""))
    if feature_source != "proposal-features":
        print(f"Rebuilding units because they were not built from dense proposal_features: {path}")
        return False
    if not _is_current(path, evidence):
        print(f"Rebuilding units because evidence changed: {path}")
        return False
    print(f"Reusing existing: {path}")
    return True


def direct_gaussian_current(
    units: Path,
    object_graph: Path,
    source_features: Path,
    gaussians: Path,
    evidence: Path,
    args: argparse.Namespace,
) -> bool:
    if not args.skip_existing:
        return False
    if not (_is_current(units, source_features, gaussians, evidence) and _is_current(object_graph, units, source_features, gaussians, evidence)):
        return False
    try:
        try:
            units_payload = torch.load(units, map_location="cpu", weights_only=True)
            graph_payload = torch.load(object_graph, map_location="cpu", weights_only=True)
        except TypeError:
            units_payload = torch.load(units, map_location="cpu")
            graph_payload = torch.load(object_graph, map_location="cpu")
    except Exception as exc:
        print(f"Cannot read direct Gaussian structure, will rebuild: {exc}")
        return False
    if not isinstance(units_payload, dict) or units_payload.get("format") != "osg_rdgs_units_v1":
        return False
    if not isinstance(graph_payload, dict) or graph_payload.get("format") != "osg_rdgs_object_graph_v1":
        return False
    expected = {
        "mode": "direct-gaussian",
        "feature_cosine_threshold": float(args.object_graph_feature_cosine_threshold),
        "neighbor_k": int(args.direct_gaussian_neighbor_k),
        "neighbor_window": int(args.direct_gaussian_neighbor_window),
        "min_object_size": int(args.direct_gaussian_min_object_size),
    }
    if not (
        _dict_values_match(units_payload.get("unit_builder"), expected)
        and _dict_values_match(graph_payload.get("config"), expected)
    ):
        print(f"Rebuilding direct Gaussian structure because config changed: {units}")
        return False
    reliability_mode = resolved_object_graph_reliability_mode(args)
    if reliability_mode in {"light", "full"} and "object_teacher_reliability" not in graph_payload:
        print(f"Rebuilding direct Gaussian structure because reliability is missing: {object_graph}")
        return False
    print(f"Reusing direct Gaussian structure: {units} / {object_graph}")
    return True


def current_checkpoint(path: Path, *inputs: Path, args: argparse.Namespace) -> bool:
    if args.skip_existing and _is_current(path, *inputs):
        print(f"Reusing existing: {path}")
        return True
    return False


def resolved_object_graph_reliability_mode(args: argparse.Namespace) -> str:
    mode = str(getattr(args, "object_graph_reliability_mode", "auto"))
    return "light" if mode == "auto" else mode


def _dict_values_match(actual: object, expected: dict[str, Any]) -> bool:
    if not isinstance(actual, dict):
        return False
    for key, expected_value in expected.items():
        if key not in actual:
            return False
        actual_value = actual[key]
        if isinstance(expected_value, float):
            try:
                if abs(float(actual_value) - expected_value) > 1e-8:
                    return False
            except (TypeError, ValueError):
                return False
        elif actual_value != expected_value:
            return False
    return True


def run(command: list[Any], *, dry_run: bool) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"Running: {printable}")
    if dry_run:
        return
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) if not env.get("PYTHONPATH") else f"{root}{os.pathsep}{env['PYTHONPATH']}"
    env["MKL_THREADING_LAYER"] = "GNU"
    subprocess.run([str(part) for part in command], check=True, env=env)


def _skip(path: Path, args: argparse.Namespace) -> bool:
    if args.skip_existing and path.exists():
        print(f"Reusing existing: {path}")
        return True
    return False


def _is_current(output: Path, *inputs: Path) -> bool:
    if not output.exists():
        return False
    output_mtime = output.stat().st_mtime
    return all(path.exists() and path.stat().st_mtime <= output_mtime for path in inputs)


def _resolve_root(path: str | Path, root: Path) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else root / value


def _resolve_scene_or_root(path: str | Path, scene: Path, root: Path) -> Path:
    value = Path(path).expanduser()
    if value.is_absolute():
        return value
    scene_value = scene / value
    if scene_value.exists():
        return scene_value
    return root / value


def _float_or_none(value: object) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    main()

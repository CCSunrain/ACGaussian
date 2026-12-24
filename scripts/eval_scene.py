#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.io.cameras import load_scene_cameras
from src.io.gaussian import GaussianCloud
from src.io.teacher_cache import load_teacher_view
from src.io.text_features import load_text_features
from src.metrics.feature_eval import (
    ADE20K_LABELS,
    calculate_accuracy,
    calculate_cosine_similarity,
    calculate_miou,
    find_default_gt_feature_dir,
    load_feature_map,
    parse_labels,
    resize_render_to_gt,
    resolve_dense_feature,
    segment_features,
    summarize,
)
from src.metrics.feature3dgs_paper import (
    calculate_accuracy as calculate_feature3dgs_accuracy,
    calculate_topk_iou as calculate_feature3dgs_miou,
    postprocess_feature3dgs_labels,
    replica_paper_image_names,
)
from src.io.source_features import load_source_feature_payload
from src.models.cf3_autoencoder import decode_cf3_feature_map, load_cf3_autoencoder
from src.models.feature3dgs_decoder import decode_feature3dgs_feature_map, load_feature3dgs_decoder
from src.models.source_feature_field import SourceFeatureModel, decode_model_to_source_features
from src.rendering.semantic_renderer import SemanticRenderConfig, render_semantic_features, teacher_feature_map
from src.models.checkpoint import load_semantic_layer_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a source-bound atlas-rd semantic checkpoint.")
    parser.add_argument("--scene", required=True)
    parser.add_argument("--gaussians", required=True, help="Original source 3DGS PLY used for rendering.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--model", default=None, help="semantic_atlas_compact_fp16.pt or compatible source-bound semantic checkpoint.")
    input_group.add_argument("--source-features", default=None, help="Uncompressed source Gaussian feature payload or Feature-3DGS semantic PLY.")
    parser.add_argument("--storage-gaussians", default=None, help="PLY counted as geometry storage. Defaults to --gaussians.")
    parser.add_argument("--teacher-cache", default=None)
    parser.add_argument("--gt-feature-dir", default=None, help="Dense teacher feature directory. Auto-detected when omitted.")
    parser.add_argument("--units", default=None, help="Optional units.pt, used only for reporting.")
    parser.add_argument("--output", default=None)
    parser.add_argument("--csv-output", default=None)
    parser.add_argument("--method-name", default="ACGaussian-atlas-rd")
    parser.add_argument("--images", default="images")
    parser.add_argument("--fcgs-root", default=None)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--num-classes", type=int, default=7, help="Top-k classes for mIoU, matching Feature-3DGS Replica evaluation.")
    parser.add_argument("--labels", default=ADE20K_LABELS, help="Comma-separated labels or a text file. Stored in output metadata.")
    parser.add_argument("--text-features", required=True, help="Text features in the same feature space as teacher features.")
    parser.add_argument(
        "--metric-protocol",
        choices=["feature3dgs-paper", "debug-agreement"],
        default="feature3dgs-paper",
        help="feature3dgs-paper uses Replica test views, one-based remaps, and 119x159 top-7 mIoU.",
    )
    parser.add_argument("--feature3dgs-split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--seg-device", default="cuda")
    parser.add_argument("--segment-chunk-pixels", type=int, default=262144)
    parser.add_argument(
        "--mask-mode",
        choices=["all", "teacher-coverage", "render-alpha", "intersection"],
        default="all",
        help="The paper protocol uses all pixels. Other modes are useful for debugging sparse teacher caches.",
    )
    parser.add_argument("--min-alpha", type=float, default=0.01)
    parser.add_argument("--require-dense-gt", action="store_true")
    parser.add_argument("--storage-for-table", choices=["semantic", "total"], default="semantic")

    parser.add_argument("--render-backend", choices=["cpu", "rasterizer"], default="rasterizer")
    parser.add_argument("--render-min-radius-px", type=float, default=1.0)
    parser.add_argument("--render-max-radius-px", type=float, default=32.0)
    parser.add_argument("--render-radius-scale", type=float, default=1.0)
    parser.add_argument("--render-support-sigma", type=float, default=3.0)
    parser.add_argument("--render-alpha-scale", type=float, default=1.0)
    parser.add_argument("--render-sample-stride", type=int, default=1)
    parser.add_argument("--rasterizer-device", default="cuda")
    parser.add_argument("--rasterizer-chunk-size", type=int, default=256)
    parser.add_argument("--rasterizer-gaussian-batch-size", type=int, default=8192)
    parser.add_argument("--rasterizer-scale-modifier", type=float, default=1.0)
    parser.add_argument("--rasterizer-znear", type=float, default=0.01)
    parser.add_argument("--rasterizer-zfar", type=float, default=100.0)
    parser.add_argument("--rasterizer-debug", action="store_true")
    parser.add_argument("--rasterizer-hard-assignment", action="store_true")
    parser.add_argument(
        "--disable-rasterizer-latent-color",
        action="store_true",
        help="Route latent_dim<=3 checkpoints through the semantic feature rasterizer instead of the RGB color fast path.",
    )
    parser.add_argument("--keep-render-on-device", action="store_true")
    parser.add_argument("--fps-warmup-views", type=int, default=0)
    parser.add_argument(
        "--decode-before-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decode the semantic atlas once to per-source features before timing rendering.",
    )
    parser.add_argument("--decode-device", default=None, help="Device for one-time atlas decoding. Defaults to rasterizer device.")
    parser.add_argument("--decode-chunk-size", type=int, default=262144)
    parser.add_argument("--decoded-feature-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--no-normalize-source-features", action="store_true")
    parser.add_argument("--cf3-autoencoder", default=None, help="Optional CF3 autoencoder.pth for decoding rendered 3D latent maps.")
    parser.add_argument("--cf3-feature-dim", type=int, default=512)
    parser.add_argument("--cf3-latent-source", default=None, help="CF3 feature_field.ply or source payload used to recover latent min/max.")
    parser.add_argument("--cf3-decode-chunk-pixels", type=int, default=262144)
    parser.add_argument("--feature3dgs-decoder", default=None, help="Optional Feature-3DGS speed-up decoder_chkpnt*.pth.")
    parser.add_argument("--extra-semantic-storage", action="append", default=[])
    args = parser.parse_args()

    if args.rasterizer_device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(torch.device(args.rasterizer_device))

    scene = Path(args.scene).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve() if args.model else None
    source_features_path = Path(args.source_features).expanduser().resolve() if args.source_features else None
    gaussians_path = Path(args.gaussians).expanduser().resolve()
    storage_gaussians_path = Path(args.storage_gaussians or gaussians_path).expanduser().resolve()
    teacher_cache = Path(args.teacher_cache).expanduser().resolve() if args.teacher_cache else scene / "teacher_cache"
    gt_feature_dir = Path(args.gt_feature_dir).expanduser().resolve() if args.gt_feature_dir else find_default_gt_feature_dir(scene, teacher_cache)
    if gt_feature_dir is not None and not gt_feature_dir.exists():
        raise FileNotFoundError(f"Dense teacher feature dir does not exist: {gt_feature_dir}")
    if args.require_dense_gt and gt_feature_dir is None:
        raise FileNotFoundError("No dense teacher feature directory was found. Pass --gt-feature-dir or disable --require-dense-gt.")

    labels = parse_labels(args.labels)
    text_payload = load_text_features(args.text_features)
    text_features = text_payload["features"]
    if labels and len(labels) != text_features.shape[0]:
        labels = text_payload.get("labels", labels)
    cloud = GaussianCloud.load_ply(gaussians_path)
    cf3_autoencoder = None
    if args.cf3_autoencoder:
        cf3_autoencoder = load_cf3_autoencoder(args.cf3_autoencoder, feature_dim=int(args.cf3_feature_dim), device=args.seg_device)
    feature3dgs_decoder = None
    if args.feature3dgs_decoder:
        feature3dgs_decoder = load_feature3dgs_decoder(args.feature3dgs_decoder, device=args.seg_device)
    if model_path is not None:
        model_load_start = time.perf_counter()
        codec_model = load_semantic_layer_model(model_path, source_xyz=cloud.xyz).eval()
        model_load_seconds = time.perf_counter() - model_load_start
        render_model = codec_model
        codec_feature_dim = int(codec_model.feature_dim)
    else:
        model_load_seconds = 0.0
        source_payload = load_source_feature_payload(
            source_features_path,
            expected=cloud.num_points,
            normalize=not bool(args.no_normalize_source_features),
        )
        render_model = SourceFeatureModel(source_payload["features"], device=args.decode_device or args.rasterizer_device).eval()
        codec_model = render_model
        codec_feature_dim = int(source_payload["feature_dim"])
    if cf3_autoencoder is not None and feature3dgs_decoder is not None:
        raise ValueError("--cf3-autoencoder and --feature3dgs-decoder cannot be used together.")
    if cf3_autoencoder is not None:
        eval_feature_dim = int(cf3_autoencoder.feature_dim)
    elif feature3dgs_decoder is not None:
        if int(codec_feature_dim) != int(feature3dgs_decoder.input_dim):
            raise ValueError(
                f"Feature-3DGS decoder expects {feature3dgs_decoder.input_dim} input channels, "
                f"but the source field has {codec_feature_dim}."
            )
        eval_feature_dim = int(feature3dgs_decoder.output_dim)
    else:
        eval_feature_dim = int(codec_feature_dim)
    if text_features.shape[1] != eval_feature_dim:
        raise ValueError(
            f"Text feature dim {text_features.shape[1]} does not match evaluation feature dim {eval_feature_dim}. "
            "Generate text features in the same space as the teacher cache."
        )
    if hasattr(codec_model, "num_source_gaussians") and cloud.num_points != int(codec_model.num_source_gaussians):
        raise ValueError(f"Rendering PLY has {cloud.num_points} Gaussians, but model has {int(codec_model.num_source_gaussians)} sources.")

    decode_report = {
        "decode_before_render": False,
        "model": str(model_path) if model_path is not None else None,
        "source_features": str(source_features_path) if source_features_path is not None else None,
        "model_load_seconds": float(model_load_seconds),
        "feature_decode_seconds": 0.0,
        "decode_seconds": 0.0,
        "decoded_feature_memory_bytes": 0,
        "decoded_feature_memory_mb": 0.0,
        "num_source_gaussians": int(cloud.num_points),
        "feature_dim": codec_feature_dim,
    }
    if args.decode_before_render and model_path is not None:
        decode_device = args.decode_device or (args.rasterizer_device if args.render_backend == "rasterizer" else "cpu")
        decoded_dtype = torch.float32 if args.decoded_feature_dtype == "float32" else torch.float16
        decoded = decode_model_to_source_features(
            codec_model,
            num_sources=int(cloud.num_points),
            device=decode_device,
            chunk_size=args.decode_chunk_size,
            dtype=decoded_dtype,
        )
        decode_report = {
            "decode_before_render": True,
            "model": str(model_path),
            "model_load_seconds": float(model_load_seconds),
            "feature_decode_seconds": float(decoded.report["feature_decode_seconds"]),
            "decode_seconds": float(model_load_seconds + decoded.report["feature_decode_seconds"]),
            "decoded_feature_memory_bytes": int(decoded.report["feature_memory_bytes"]),
            "decoded_feature_memory_mb": float(decoded.report["feature_memory_mb"]),
            "num_source_gaussians": int(cloud.num_points),
            "feature_dim": int(decoded.report["feature_dim"]),
            "dtype": decoded.report["dtype"],
            "device": decoded.report["device"],
            "chunk_size": int(args.decode_chunk_size),
        }
        render_model = SourceFeatureModel(decoded.features, device=decode_report["device"]).eval()
        codec_model = codec_model.to("cpu")

    cameras = load_scene_cameras(scene, images=args.images, fcgs_root=args.fcgs_root)
    protocol_view_names = None
    if args.metric_protocol == "feature3dgs-paper":
        if gt_feature_dir is None:
            raise FileNotFoundError("Feature-3DGS paper protocol requires a dense teacher feature directory.")
        protocol_view_names = replica_paper_image_names(gt_feature_dir, split=args.feature3dgs_split, scene_name=scene.name)
        camera_by_name = {camera.name: camera for camera in cameras}
        missing = [name for name in protocol_view_names if name not in camera_by_name]
        if missing:
            raise FileNotFoundError(f"Feature-3DGS protocol views are missing cameras: {missing[:5]}")
        cameras = [camera_by_name[name] for name in protocol_view_names]
    if args.max_views is not None:
        cameras = cameras[: args.max_views]
    if not cameras:
        raise ValueError("No cameras were loaded.")

    render_cfg = SemanticRenderConfig(
        backend=args.render_backend,
        min_radius_px=args.render_min_radius_px,
        max_radius_px=args.render_max_radius_px,
        radius_scale=args.render_radius_scale,
        support_sigma=args.render_support_sigma,
        alpha_scale=args.render_alpha_scale,
        sample_stride=args.render_sample_stride,
        fcgs_root=args.fcgs_root,
        rasterizer_device=args.rasterizer_device,
        rasterizer_chunk_size=args.rasterizer_chunk_size,
        rasterizer_gaussian_batch_size=args.rasterizer_gaussian_batch_size,
        rasterizer_scale_modifier=args.rasterizer_scale_modifier,
        rasterizer_znear=args.rasterizer_znear,
        rasterizer_zfar=args.rasterizer_zfar,
        rasterizer_debug=args.rasterizer_debug,
        rasterizer_soft_assignment=not args.rasterizer_hard_assignment,
        rasterizer_latent_color=not args.disable_rasterizer_latent_color,
        rasterizer_return_cpu=not args.keep_render_on_device,
        normalize_features=cf3_autoencoder is None and feature3dgs_decoder is None,
    )

    per_frame = []
    accuracies = []
    mious = []
    cosines = []
    fps_times = []
    dense_gt_views = 0
    cache_gt_views = 0
    skipped_views = []

    for view_index, camera in enumerate(tqdm(cameras, desc="Scene evaluation")):
        target = _load_target_feature(camera.name, gt_feature_dir, teacher_cache, require_dense=args.require_dense_gt)
        if target is None:
            skipped_views.append(camera.name)
            continue

        _cuda_sync(args.rasterizer_device)
        start = time.perf_counter()
        rendered = render_semantic_features(cloud, camera, render_model, config=render_cfg)
        _cuda_sync(args.rasterizer_device)
        elapsed = time.perf_counter() - start
        if view_index >= int(args.fps_warmup_views):
            fps_times.append(elapsed)

        target_feature = target["feature"]
        if args.keep_render_on_device:
            target_feature = target_feature.to(rendered["feature"].device, non_blocking=True)
        render_feature = resize_render_to_gt(
            rendered["feature"],
            target_feature if cf3_autoencoder is None else target_feature[:1],
        )
        if cf3_autoencoder is not None:
            render_feature = decode_cf3_feature_map(
                render_feature,
                cf3_autoencoder,
                chunk_pixels=int(args.cf3_decode_chunk_pixels),
                normalize=True,
            )
            if args.keep_render_on_device:
                render_feature = render_feature.to(target_feature.device, non_blocking=True)
        elif feature3dgs_decoder is not None:
            render_feature = decode_feature3dgs_feature_map(render_feature, feature3dgs_decoder)
            if args.keep_render_on_device:
                render_feature = render_feature.to(target_feature.device, non_blocking=True)
        render_alpha = _resize_alpha(rendered["alpha"], target_feature.shape[-2:])
        valid_mask = _valid_mask(args.mask_mode, target.get("coverage"), render_alpha, args.min_alpha)

        with torch.no_grad():
            gt_pred = segment_features(target_feature, text_features, device=args.seg_device, chunk_pixels=args.segment_chunk_pixels)
            render_pred = segment_features(render_feature, text_features, device=args.seg_device, chunk_pixels=args.segment_chunk_pixels)

        if args.metric_protocol == "feature3dgs-paper":
            gt_eval = postprocess_feature3dgs_labels(gt_pred, input_zero_based=True)
            render_eval = postprocess_feature3dgs_labels(render_pred, input_zero_based=True)
            accuracy = calculate_feature3dgs_accuracy(gt_eval, render_eval)
            miou, per_class_iou = calculate_feature3dgs_miou(gt_eval, render_eval, args.num_classes)
            cos_mean, cos_std = calculate_cosine_similarity(render_feature, target_feature, None)
            valid_pixels = int(gt_eval.numel())
        else:
            accuracy = calculate_accuracy(gt_pred, render_pred, valid_mask)
            miou, per_class_iou = calculate_miou(gt_pred, render_pred, args.num_classes, valid_mask)
            cos_mean, cos_std = calculate_cosine_similarity(render_feature, target_feature, valid_mask)
            valid_pixels = int(valid_mask.sum()) if valid_mask is not None else int(gt_pred.numel())

        accuracies.append(accuracy)
        mious.append(miou)
        cosines.append(cos_mean)
        dense_gt_views += int(target["source_type"] == "dense")
        cache_gt_views += int(target["source_type"] == "teacher_cache")
        per_frame.append(
            {
                "view": camera.name,
                "gt_source": target["source_type"],
                "gt_path": str(target.get("path", "")),
                "accuracy": float(accuracy),
                "miou": float(miou),
                "cosine": float(cos_mean),
                "cosine_std": float(cos_std),
                "valid_pixels": valid_pixels,
                "render_seconds": float(elapsed),
                "per_class_iou": per_class_iou,
            }
        )

    mean_render_seconds = float(sum(fps_times) / len(fps_times)) if fps_times else 0.0
    extra_semantic_paths = [Path(path).expanduser().resolve() for path in args.extra_semantic_storage]
    if model_path is not None:
        storage = _storage_report(storage_gaussians_path, model_path, extra_semantic_paths=extra_semantic_paths)
    else:
        storage = _source_feature_storage_report(storage_gaussians_path, source_features_path, source_payload, extra_semantic_paths=extra_semantic_paths)
    num_units = int(codec_model.prototypes.shape[0]) if hasattr(codec_model, "prototypes") else int(torch.unique(codec_model.hard_assignment()).numel())
    active_units = int(torch.unique(codec_model.hard_assignment()).numel())
    semantic_gaussians = int(getattr(codec_model, "num_source_gaussians", cloud.num_points))
    storage_for_table_bytes = storage["semantic_bytes"] if args.storage_for_table == "semantic" else storage["total_bytes"]

    summary = {
        "Storage": _mb(storage_for_table_bytes),
        "Storage_MB": _mb(storage_for_table_bytes),
        "Storage_sem_MB": _mb(storage["semantic_bytes"]),
        "Storage_total_MB": _mb(storage["total_bytes"]),
        "DecodeSeconds": float(decode_report["decode_seconds"]),
        "DecodeLoadSeconds": float(decode_report["model_load_seconds"]),
        "DecodeFeatureSeconds": float(decode_report["feature_decode_seconds"]),
        "DecodedFeatureMemory_MB": float(decode_report["decoded_feature_memory_mb"]),
        "mIoU": summarize(mious)["mean"],
        "Acc": summarize(accuracies)["mean"],
        "#G": semantic_gaussians,
        "#RenderG": int(cloud.num_points),
        "#Units": num_units,
        "#ActiveUnits": active_units,
        "CosSim": summarize(cosines)["mean"],
        "views": len(per_frame),
    }
    result = {
        "method": args.method_name,
        "table": summary,
        "storage": storage,
        "render_timing": {
            "timed_views": len(fps_times),
            "warmup_views": int(args.fps_warmup_views),
            "mean_render_seconds": mean_render_seconds,
        },
        "decode": decode_report,
        "semantic": {
            "accuracy": summarize(accuracies),
            "mIoU": summarize(mious),
            "cosine": summarize(cosines),
            "num_classes": int(args.num_classes),
            "mask_mode": args.mask_mode,
            "metric_protocol": args.metric_protocol,
        },
        "protocol": {
            "name": "Feature-3DGS Replica paper protocol" if args.metric_protocol == "feature3dgs-paper" else "Dense-feature teacher agreement debug metric",
            "labels": labels,
            "num_labels": len(labels),
            "gt_feature_dir": str(gt_feature_dir) if gt_feature_dir else None,
            "teacher_cache": str(teacher_cache),
            "text_features": str(Path(args.text_features).expanduser().resolve()),
            "dense_gt_views": dense_gt_views,
            "teacher_cache_gt_views": cache_gt_views,
            "storage_for_table": args.storage_for_table,
            "render_backend": args.render_backend,
            "metric_protocol": args.metric_protocol,
            "render_gaussians": str(gaussians_path),
            "storage_gaussians": str(storage_gaussians_path),
            "cf3_autoencoder": str(Path(args.cf3_autoencoder).expanduser().resolve()) if args.cf3_autoencoder else None,
            "cf3_latent_source": str(Path(args.cf3_latent_source).expanduser().resolve()) if args.cf3_latent_source else None,
            "feature3dgs_decoder": str(Path(args.feature3dgs_decoder).expanduser().resolve()) if args.feature3dgs_decoder else None,
            "extra_semantic_storage": [str(path) for path in extra_semantic_paths],
            "feature3dgs_split": args.feature3dgs_split,
            "feature3dgs_view_names": protocol_view_names,
        },
        "skipped_views": skipped_views,
        "per_frame": per_frame,
    }

    print(_format_table(args.method_name, summary))
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved metrics JSON to {output}")
    if args.csv_output:
        write_csv(Path(args.csv_output).expanduser().resolve(), args.method_name, summary)
        print(f"Saved metrics CSV to {args.csv_output}")


def _storage_report(
    storage_gaussians: Path,
    model_path: Path,
    *,
    extra_semantic_paths: list[Path] | None = None,
) -> dict:
    geometry_bytes = path_size(storage_gaussians)
    model_bytes = path_size(model_path)
    extra_semantic_paths = extra_semantic_paths or []
    extra_semantic_bytes = sum(path_size(path) for path in extra_semantic_paths)
    semantic_bytes = model_bytes + int(extra_semantic_bytes)
    total_bytes = geometry_bytes + semantic_bytes
    return {
        "geometry_path": str(storage_gaussians),
        "geometry_bytes": geometry_bytes,
        "model_path": str(model_path),
        "model_bytes": model_bytes,
        "extra_semantic_paths": [str(path) for path in extra_semantic_paths],
        "extra_semantic_bytes": int(extra_semantic_bytes),
        "semantic_bytes": semantic_bytes,
        "total_bytes": total_bytes,
    }


def _source_feature_storage_report(
    storage_gaussians: Path,
    source_features: Path,
    payload: dict,
    *,
    extra_semantic_paths: list[Path] | None = None,
) -> dict:
    source_meta = payload.get("source", {}) if isinstance(payload.get("source", {}), dict) else {}
    semantic_bytes = source_meta.get("semantic_storage_bytes")
    if semantic_bytes is None:
        semantic_bytes = path_size(source_features)
    base_semantic_bytes = int(semantic_bytes)
    extra_semantic_paths = extra_semantic_paths or []
    extra_semantic_bytes = sum(path_size(path) for path in extra_semantic_paths)
    semantic_bytes = base_semantic_bytes + int(extra_semantic_bytes)
    source_bytes = path_size(source_features)
    if source_features.resolve() == storage_gaussians.resolve() and source_features.suffix.lower() == ".ply":
        geometry_bytes = max(0, source_bytes - base_semantic_bytes)
    else:
        geometry_bytes = path_size(storage_gaussians)
    total_bytes = geometry_bytes + semantic_bytes
    return {
        "geometry_path": str(storage_gaussians),
        "geometry_bytes": int(geometry_bytes),
        "model_path": None,
        "model_bytes": 0,
        "source_features_path": str(source_features),
        "source_features_bytes": int(source_bytes),
        "source_feature_format": str(source_meta.get("input_format", "")),
        "extra_semantic_paths": [str(path) for path in extra_semantic_paths],
        "extra_semantic_bytes": int(extra_semantic_bytes),
        "semantic_bytes": int(semantic_bytes),
        "total_bytes": int(total_bytes),
        "bitstream_path": None,
        "bitstream_bytes": 0,
        "bitstream": None,
    }


def _load_target_feature(view_name: str, gt_feature_dir: Path | None, teacher_cache: Path, *, require_dense: bool) -> dict | None:
    if gt_feature_dir is not None:
        dense_path = resolve_dense_feature(gt_feature_dir, view_name)
        if dense_path is not None:
            feature = load_feature_map(dense_path).float()
            return {"feature": feature, "coverage": None, "source_type": "dense", "path": dense_path}
    if require_dense:
        return None
    cache_path = teacher_cache / "masks" / f"{view_name}.npz"
    if cache_path.exists():
        try:
            target = teacher_feature_map(load_teacher_view(cache_path))
        except ValueError:
            return None
        target["source_type"] = "teacher_cache"
        target["path"] = cache_path
        return target
    return None


def _resize_alpha(alpha: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if alpha.ndim == 3:
        alpha = alpha.squeeze(0)
    if tuple(alpha.shape[-2:]) == tuple(size):
        return alpha
    return torch.nn.functional.interpolate(alpha[None, None].float(), size=size, mode="bilinear", align_corners=False).squeeze(0).squeeze(0)


def _valid_mask(mask_mode: str, coverage: torch.Tensor | None, render_alpha: torch.Tensor, min_alpha: float) -> torch.Tensor | None:
    if mask_mode == "all":
        return None
    alpha_mask = render_alpha >= float(min_alpha)
    if coverage is None:
        return alpha_mask if mask_mode in {"render-alpha", "intersection"} else None
    coverage_mask = coverage.bool()
    if tuple(coverage_mask.shape) != tuple(alpha_mask.shape):
        coverage_mask = torch.nn.functional.interpolate(
            coverage_mask[None, None].float(), size=alpha_mask.shape, mode="nearest"
        ).squeeze(0).squeeze(0).bool()
    if mask_mode == "teacher-coverage":
        return coverage_mask
    if mask_mode == "render-alpha":
        return alpha_mask
    if mask_mode == "intersection":
        return coverage_mask & alpha_mask
    raise ValueError(f"Unsupported mask_mode: {mask_mode}")


def _cuda_sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def path_size(path: str | Path | None) -> int:
    if path is None:
        return 0
    value = Path(path)
    if not value.exists():
        return 0
    if value.is_file():
        return int(value.stat().st_size)
    return int(sum(item.stat().st_size for item in value.rglob("*") if item.is_file()))


def _mb(value: int | float) -> float:
    return float(value) / (1024.0 * 1024.0)


def _format_table(method: str, summary: dict) -> str:
    return (
        f"{method}: Storage={summary['Storage_MB']:.3f} MB, Decode={summary['DecodeSeconds']:.4f}s, "
        f"mIoU={summary['mIoU']:.4f}, Acc={summary['Acc']:.4f}, "
        f"#G={summary['#G']}, #Units={summary['#Units']}"
    )


def write_csv(path: Path, method: str, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "Storage_MB", "DecodeSeconds", "DecodedFeatureMemory_MB", "mIoU", "Acc", "#G", "#RenderG", "#Units", "#ActiveUnits", "views"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"method": method, **{key: summary.get(key) for key in fields if key != "method"}})


if __name__ == "__main__":
    main()

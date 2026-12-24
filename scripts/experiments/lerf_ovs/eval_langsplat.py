#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.io.cameras import load_scene_cameras
from src.io.gaussian import GaussianCloud
from src.io.source_features import load_source_feature_payload
from src.io.text_features import load_text_features
from src.models.cf3_autoencoder import decode_cf3_feature_map, load_cf3_autoencoder
from src.models.feature3dgs_decoder import decode_feature3dgs_feature_map, load_feature3dgs_decoder
from src.models.langsplat_decoder import decode_langsplat_feature_map, load_langsplat_decoder
from src.models.source_feature_field import L2NormalizedFeatureModel, SourceFeatureModel, decode_model_to_source_features
from src.rendering.rasterizer_semantic import render_langsplat_relevancy_rasterizer
from src.rendering.semantic_renderer import SemanticRenderConfig, render_semantic_features
from src.models.checkpoint import load_semantic_layer_model


NEGATIVE_PROMPTS = ("object", "things", "stuff", "texture")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate LERF-OVS with a LangSplat-style protocol: OpenCLIP positive-vs-negative relevancy, "
            "30x30-smoothed point localization, and fixed heatmap threshold IoU."
        )
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--label-root", default="datasets/lerf_ovs/label")
    parser.add_argument("--images", default="images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv-output", default=None)

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--feature-dir", action="append", default=None, help="Rendered feature map directory. Repeat for multi-level LangSplat features.")
    input_group.add_argument("--source-features", default=None, help="Source Gaussian feature payload for direct rendering.")
    input_group.add_argument("--model", default=None, help="Render a source-bound semantic model directly on --source-gaussians.")
    parser.add_argument("--feature-pattern", default="{frame}_fmap_CxHxW.pt")
    parser.add_argument("--source-gaussians", default=None)
    parser.add_argument("--storage-path", action="append", default=[], help="Files or directories counted as method storage. Repeat as needed.")
    parser.add_argument(
        "--semantic-source-storage",
        action="append",
        default=[],
        help="Source feature payload whose semantic_storage_bytes metadata is counted without RGB/SH geometry.",
    )

    parser.add_argument("--text-features", default=None, help="Positive text features with labels. If omitted with --encode-text-openclip, labels come from annotations.")
    parser.add_argument("--negative-text-features", default=None)
    parser.add_argument("--encode-text-openclip", action="store_true", help="Encode annotation/text labels and LangSplat negative prompts with OpenCLIP ViT-B-16/laion2b_s34b_b88k.")
    parser.add_argument("--openclip-model", default="ViT-B-16")
    parser.add_argument("--openclip-pretrained", default="laion2b_s34b_b88k")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-chunk-size", type=int, default=131072)
    parser.add_argument(
        "--direct-relevancy-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For source/model rasterizer inputs without a decoder, render LangSplat relevancy directly "
            "instead of materializing a full CxHxW feature map."
        ),
    )

    parser.add_argument("--heatmap-threshold", type=float, default=0.4)
    parser.add_argument("--softmax-temperature", type=float, default=10.0)
    parser.add_argument("--smooth-kernel-size", type=int, default=30)
    parser.add_argument("--localization-target", choices=["bbox", "polygon"], default="bbox")
    parser.add_argument("--level-selection", choices=["max-response", "best-iou"], default="max-response")
    parser.add_argument("--valid-norm-eps", type=float, default=1e-6)
    parser.add_argument("--min-alpha", type=float, default=0.02)
    parser.add_argument("--render-backend", choices=["cpu", "rasterizer"], default="rasterizer")
    parser.add_argument("--fcgs-root", default=None)
    parser.add_argument("--rasterizer-device", default="cuda")
    parser.add_argument("--rasterizer-chunk-size", type=int, default=256)
    parser.add_argument("--rasterizer-gaussian-batch-size", type=int, default=8192)
    parser.add_argument("--rasterizer-scale-modifier", type=float, default=1.0)
    parser.add_argument("--rasterizer-znear", type=float, default=0.01)
    parser.add_argument("--rasterizer-zfar", type=float, default=100.0)
    parser.add_argument(
        "--disable-rasterizer-latent-color",
        action="store_true",
        help="Route latent_dim<=3 checkpoints through the semantic feature rasterizer instead of the RGB color fast path.",
    )
    parser.add_argument(
        "--decode-before-render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Decode an atlas checkpoint once to source features before rendering.",
    )
    parser.add_argument("--decode-device", default=None, help="Device for one-time atlas decoding. Defaults to rasterizer device.")
    parser.add_argument("--decode-chunk-size", type=int, default=262144)
    parser.add_argument("--decoded-feature-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--no-normalize-source-features", action="store_true")
    parser.add_argument("--langsplat-decoder", default=None, help="Optional official LangSplat scene autoencoder best_ckpt.pth.")
    parser.add_argument("--langsplat-decode-chunk-pixels", type=int, default=262144)
    parser.add_argument("--feature3dgs-decoder", default=None, help="Optional Feature-3DGS speed-up decoder_chkpnt*.pth.")
    parser.add_argument("--cf3-autoencoder", default=None, help="Optional CF3 autoencoder.pth for decoding rendered 3D latent maps.")
    parser.add_argument("--cf3-feature-dim", type=int, default=512)
    parser.add_argument("--cf3-decode-chunk-pixels", type=int, default=262144)
    parser.add_argument(
        "--eval-downscale",
        type=int,
        default=1,
        help="Render/evaluate source-model inputs at 1/N camera resolution. Feature-map directory inputs keep their stored resolution.",
    )
    args = parser.parse_args()

    scene = Path(args.scene).expanduser().resolve()
    label_dir = Path(args.label_root).expanduser().resolve() / scene.name
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Missing LERF label directory: {label_dir}")

    labels = labels_from_text_or_annotations(args.text_features, label_dir)
    label_to_index = {label.casefold(): idx for idx, label in enumerate(labels)}
    device = torch.device(args.device if str(args.device).startswith("cuda") and torch.cuda.is_available() else "cpu")
    positive_features, negative_features, text_source = load_langsplat_text_features(args, labels, device=device)
    langsplat_decoder = load_langsplat_decoder(args.langsplat_decoder, device=device) if args.langsplat_decoder else None
    feature3dgs_decoder = load_feature3dgs_decoder(args.feature3dgs_decoder, device=device) if args.feature3dgs_decoder else None
    cf3_autoencoder = load_cf3_autoencoder(args.cf3_autoencoder, feature_dim=args.cf3_feature_dim, device=device) if args.cf3_autoencoder else None
    if sum(decoder is not None for decoder in (langsplat_decoder, feature3dgs_decoder, cf3_autoencoder)) > 1:
        raise ValueError("--langsplat-decoder, --feature3dgs-decoder and --cf3-autoencoder are mutually exclusive.")

    feature_dirs = [Path(path).expanduser().resolve() for path in args.feature_dir or []]
    renderer = None
    direct_relevancy_renderer = None
    render_times: list[float] = []
    decode_report = {
        "decode_before_render": False,
        "model_load_seconds": 0.0,
        "feature_decode_seconds": 0.0,
        "decode_seconds": 0.0,
        "decoded_feature_memory_bytes": 0,
        "decoded_feature_memory_mb": 0.0,
    }
    storage_paths: list[str] = [str(Path(path).expanduser().resolve()) for path in args.storage_path]
    semantic_source_storage_paths: list[str] = [
        str(Path(path).expanduser().resolve()) for path in args.semantic_source_storage
    ]
    if args.source_features:
        if not args.source_gaussians:
            raise ValueError("--source-features requires --source-gaussians.")
        source_gaussians = Path(args.source_gaussians).expanduser().resolve()
        cloud = GaussianCloud.load_ply(source_gaussians)
        payload = load_source_feature_payload(
            args.source_features,
            expected=cloud.num_points,
            normalize=not bool(args.no_normalize_source_features or langsplat_decoder is not None or feature3dgs_decoder is not None or cf3_autoencoder is not None),
        )
        source_features = payload["features"]
        validate_render_decoder_dim(langsplat_decoder, feature3dgs_decoder, cf3_autoencoder, int(source_features.shape[1]))
        render_model = SourceFeatureModel(source_features.float(), device=args.device)
        renderer = make_renderer(
            args,
            scene,
            source_gaussians,
            maybe_wrap_langsplat_latents(render_model, langsplat_decoder=langsplat_decoder),
            render_times=render_times,
            langsplat_decoder=langsplat_decoder,
            feature3dgs_decoder=feature3dgs_decoder,
            cf3_autoencoder=cf3_autoencoder,
        )
        if can_direct_render_relevancy(args, langsplat_decoder, feature3dgs_decoder, cf3_autoencoder):
            direct_relevancy_renderer = make_direct_relevancy_renderer(
                args,
                scene,
                source_gaussians,
                render_model,
                positive_features=positive_features,
                negative_features=negative_features,
                render_times=render_times,
            )
        if not storage_paths and not semantic_source_storage_paths:
            storage_paths = [str(Path(args.source_features).expanduser().resolve())]
    elif args.model:
        if not args.source_gaussians:
            raise ValueError("--model requires --source-gaussians.")
        source_gaussians = Path(args.source_gaussians).expanduser().resolve()
        cloud = GaussianCloud.load_ply(source_gaussians)
        model_path = Path(args.model).expanduser().resolve()
        model_load_start = time.perf_counter()
        codec_model = load_semantic_layer_model(model_path, source_xyz=cloud.xyz).eval()
        model_load_seconds = time.perf_counter() - model_load_start
        if hasattr(codec_model, "num_source_gaussians") and int(codec_model.num_source_gaussians) != int(cloud.num_points):
            raise ValueError(f"Source PLY has {cloud.num_points} Gaussians, model expects {int(codec_model.num_source_gaussians)}.")
        render_model = codec_model
        validate_render_decoder_dim(langsplat_decoder, feature3dgs_decoder, cf3_autoencoder, int(codec_model.feature_dim))
        decode_report = {
            "decode_before_render": False,
            "model": str(model_path),
            "model_load_seconds": float(model_load_seconds),
            "feature_decode_seconds": 0.0,
            "decode_seconds": 0.0,
            "decoded_feature_memory_bytes": 0,
            "decoded_feature_memory_mb": 0.0,
            "num_source_gaussians": int(cloud.num_points),
            "feature_dim": int(codec_model.feature_dim),
        }
        if args.decode_before_render:
            decode_device = args.decode_device or args.rasterizer_device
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
        render_model = maybe_wrap_langsplat_latents(render_model, langsplat_decoder=langsplat_decoder)
        renderer = make_renderer(
            args,
            scene,
            source_gaussians,
            render_model,
            render_times=render_times,
            langsplat_decoder=langsplat_decoder,
            feature3dgs_decoder=feature3dgs_decoder,
            cf3_autoencoder=cf3_autoencoder,
        )
        if can_direct_render_relevancy(args, langsplat_decoder, feature3dgs_decoder, cf3_autoencoder):
            direct_relevancy_renderer = make_direct_relevancy_renderer(
                args,
                scene,
                source_gaussians,
                render_model,
                positive_features=positive_features,
                negative_features=negative_features,
                render_times=render_times,
            )
        if not storage_paths:
            storage_paths = [str(model_path)]

    rows = []
    skipped = []
    for label_path in tqdm(sorted(label_dir.glob("*.json")), desc="LangSplat-style LERF evaluation"):
        payload = json.loads(label_path.read_text(encoding="utf-8"))
        image_name = payload.get("info", {}).get("name", label_path.with_suffix(".jpg").name)
        view_name = Path(image_name).stem
        groups = annotation_groups(payload, label_to_index, size_hint=None, annotation_dir=label_path.parent)
        if not groups:
            skipped.append({"view": view_name, "reason": "no_text_label_match"})
            continue

        try:
            if direct_relevancy_renderer is not None and not feature_dirs:
                relevancy, valid = direct_relevancy_renderer(view_name)
                relevancy = relevancy.to(device)
                valid = valid.to(device)
            else:
                feature_levels, valid = load_or_render_feature_levels(
                    view_name,
                    feature_dirs=feature_dirs,
                    renderer=renderer,
                    pattern=args.feature_pattern,
                    device=device,
                    valid_norm_eps=args.valid_norm_eps,
                    min_alpha=args.min_alpha,
                )
                relevancy = langsplat_relevancy(
                    feature_levels,
                    positive_features,
                    negative_features,
                    temperature=args.softmax_temperature,
                    chunk_size=args.score_chunk_size,
                )
        except FileNotFoundError as exc:
            skipped.append({"view": view_name, "reason": "missing_feature", "detail": str(exc)})
            continue
        _, _, height, width = relevancy.shape
        groups = annotation_groups(payload, label_to_index, size_hint=(width, height), annotation_dir=label_path.parent)
        for obj_index, group in enumerate(groups):
            category = group["category"]
            text_index = int(group["text_index"])
            gt = group["mask"]
            if not gt.any():
                skipped.append({"view": view_name, "object_index": obj_index, "reason": "empty_polygon"})
                continue
            heat_levels = relevancy[:, text_index]
            valid_levels = valid[None].expand_as(heat_levels)
            heat_levels = torch.where(valid_levels, heat_levels, torch.zeros_like(heat_levels))

            blended_levels = langsplat_blended_heatmaps(heat_levels, args.smooth_kernel_size)
            seg_response_level = int(blended_levels.reshape(blended_levels.shape[0], -1).max(dim=1).values.argmax().item())
            loc_level, max_y, max_x, max_score = max_response_point(heat_levels, args.smooth_kernel_size)
            loc_hit = localization_hit(gt, max_x, max_y, target=args.localization_target, bboxes=group["bboxes"])
            ious, pred_pixels, intersections, unions, thresholds = [], [], [], [], []
            gt_t = torch.from_numpy(gt).to(device)
            for level in range(blended_levels.shape[0]):
                norm_heat = normalize_heatmap(blended_levels[level])
                pred_mask = (norm_heat > float(args.heatmap_threshold)) & valid
                pred_mask = smooth_binary_mask(pred_mask)
                inter = torch.logical_and(pred_mask, gt_t).sum().item()
                union = torch.logical_or(pred_mask, gt_t).sum().item()
                ious.append(float(inter / union) if union > 0 else 0.0)
                pred_pixels.append(int(pred_mask.sum().item()))
                intersections.append(int(inter))
                unions.append(int(union))
                thresholds.append(float(args.heatmap_threshold))
            if args.level_selection == "best-iou":
                chosen_level = int(np.argmax(ious))
            else:
                chosen_level = int(seg_response_level)
            rows.append(
                {
                    "view": view_name,
                    "object_index": obj_index,
                    "category": category,
                    "text_index": text_index,
                    "level": chosen_level,
                    "iou": ious[chosen_level],
                    "localization_hit": float(loc_hit),
                    "max_x": int(max_x),
                    "max_y": int(max_y),
                    "max_score": float(max_score),
                    "localization_level": int(loc_level),
                    "threshold": thresholds[chosen_level],
                    "gt_pixels": int(gt.sum()),
                    "pred_pixels": pred_pixels[chosen_level],
                    "pred_gt_ratio": float(pred_pixels[chosen_level] / max(int(gt.sum()), 1)),
                    "intersection": intersections[chosen_level],
                    "union": unions[chosen_level],
                }
            )

    semantic_source_storage_bytes = sum(source_semantic_storage_size(path) for path in semantic_source_storage_paths)
    storage_bytes = sum(path_size(path) for path in storage_paths) + semantic_source_storage_bytes
    diagnostics = lerf_diagnostics(rows)
    result = {
        "method": "LangSplat-style LERF-OVS evaluation",
        "scene": str(scene),
        "label_dir": str(label_dir),
        "text_source": text_source,
        "feature_dirs": [str(path) for path in feature_dirs],
        "model": str(Path(args.model).expanduser().resolve()) if args.model else None,
        "source_features": str(Path(args.source_features).expanduser().resolve()) if args.source_features else None,
        "langsplat_decoder": str(Path(args.langsplat_decoder).expanduser().resolve()) if args.langsplat_decoder else None,
        "feature3dgs_decoder": str(Path(args.feature3dgs_decoder).expanduser().resolve()) if args.feature3dgs_decoder else None,
        "cf3_autoencoder": str(Path(args.cf3_autoencoder).expanduser().resolve()) if args.cf3_autoencoder else None,
        "mIoU": float(np.mean([row["iou"] for row in rows])) if rows else 0.0,
        "Acc": float(np.mean([row["localization_hit"] for row in rows])) if rows else 0.0,
        "LocalizationAcc": float(np.mean([row["localization_hit"] for row in rows])) if rows else 0.0,
        "render_timing": {
            "mean_render_seconds": float(sum(render_times) / len(render_times)) if render_times else None,
            "rendered_views": int(len(render_times)),
        },
        "DecodeSeconds": float(decode_report["decode_seconds"]),
        "DecodeLoadSeconds": float(decode_report["model_load_seconds"]),
        "DecodeFeatureSeconds": float(decode_report["feature_decode_seconds"]),
        "DecodedFeatureMemory_MB": float(decode_report["decoded_feature_memory_mb"]),
        "objects": len(rows),
        "Storage_MB": float(storage_bytes / (1024 * 1024)) if storage_bytes else None,
        "storage_bytes": int(storage_bytes),
        "storage_path": storage_paths,
        "semantic_source_storage_path": semantic_source_storage_paths,
        "semantic_source_storage_bytes": int(semantic_source_storage_bytes),
        "decode": decode_report,
        "source_feature_render_normalization": (
            "per-gaussian-l2-before-rasterization" if langsplat_decoder is not None else "default"
        ),
        "heatmap_threshold": float(args.heatmap_threshold),
        "softmax_temperature": float(args.softmax_temperature),
        "smooth_kernel_size": int(args.smooth_kernel_size),
        "localization_target": args.localization_target,
        "level_selection": args.level_selection,
        **diagnostics,
        "skipped": skipped,
        "per_object": rows,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(Path(args.csv_output).expanduser().resolve() if args.csv_output else output.with_suffix(".csv"), rows)
    print(json.dumps({k: result[k] for k in ("mIoU", "Acc", "DecodeSeconds", "objects", "Storage_MB")}, indent=2))


def labels_from_text_or_annotations(text_features: str | None, label_dir: Path) -> list[str]:
    if text_features:
        return [str(label) for label in load_text_features(text_features, normalize=False)["labels"]]
    labels = []
    seen = set()
    for path in sorted(label_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for obj in payload.get("objects", []):
            label = str(obj.get("category", "")).strip()
            key = label.casefold()
            if label and key not in seen:
                labels.append(label)
                seen.add(key)
    return labels


def source_semantic_storage_size(path: str | Path) -> int:
    path = Path(path).expanduser().resolve()
    payload = load_source_feature_payload(path, normalize=False)
    source = payload.get("source", {}) if isinstance(payload.get("source", {}), dict) else {}
    semantic_bytes = source.get("semantic_storage_bytes")
    if semantic_bytes is not None:
        return int(semantic_bytes)
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location="cpu")
    except Exception:
        raw = None
    if isinstance(raw, dict):
        for key in ("features", "feature", "source_features", "semantic", "fmap"):
            value = raw.get(key)
            if isinstance(value, torch.Tensor):
                return int(value.numel() * value.element_size())
            if isinstance(value, np.ndarray):
                return int(value.size * value.dtype.itemsize)
    features = payload["features"]
    return int(features.numel() * features.element_size())


def load_langsplat_text_features(args: argparse.Namespace, labels: list[str], *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, str]:
    if args.encode_text_openclip:
        pos = encode_openclip_text(labels, args.openclip_model, args.openclip_pretrained, device)
        neg = encode_openclip_text(list(NEGATIVE_PROMPTS), args.openclip_model, args.openclip_pretrained, device)
        return pos, neg, f"open_clip:{args.openclip_model}/{args.openclip_pretrained}"
    if not args.text_features:
        raise ValueError("Use --text-features, or pass --encode-text-openclip to encode labels from annotations.")
    pos = load_text_features(args.text_features, normalize=True)["features"].to(device)
    if args.negative_text_features:
        neg = load_text_features(args.negative_text_features, normalize=True)["features"].to(device)
    else:
        neg = encode_openclip_text(list(NEGATIVE_PROMPTS), args.openclip_model, args.openclip_pretrained, device)
    return pos, neg, str(Path(args.text_features).expanduser().resolve())


def encode_openclip_text(labels: list[str], model_name: str, pretrained: str, device: torch.device) -> torch.Tensor:
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError("LangSplat-style relevancy needs open_clip unless --negative-text-features is provided.") from exc
    model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, precision="fp16")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    with torch.no_grad():
        tokens = tokenizer(labels).to(device)
        features = model.encode_text(tokens)
    return F.normalize(features.float(), dim=1, eps=1e-6)


def make_renderer(
    args: argparse.Namespace,
    scene: Path,
    source_gaussians: Path,
    model: torch.nn.Module,
    *,
    render_times: list[float],
    langsplat_decoder=None,
    feature3dgs_decoder=None,
    cf3_autoencoder=None,
):
    cloud = GaussianCloud.load_ply(source_gaussians)
    expected_points = getattr(model, "num_source_gaussians", None)
    if expected_points is None and hasattr(model, "source_features"):
        expected_points = int(model.source_features.shape[0])
    if expected_points is not None and cloud.num_points != int(expected_points):
        raise ValueError(f"Source PLY has {cloud.num_points} Gaussians, model has {int(expected_points)} source features.")
    camera_by_name = {
        camera.name: downscale_camera(camera, int(args.eval_downscale))
        for camera in load_scene_cameras(scene, images=args.images, fcgs_root=args.fcgs_root)
    }
    render_cfg = SemanticRenderConfig(
        backend=args.render_backend,
        normalize_features=langsplat_decoder is None and feature3dgs_decoder is None and cf3_autoencoder is None,
        fcgs_root=args.fcgs_root,
        rasterizer_device=args.rasterizer_device,
        rasterizer_chunk_size=args.rasterizer_chunk_size,
        rasterizer_gaussian_batch_size=args.rasterizer_gaussian_batch_size,
        rasterizer_scale_modifier=args.rasterizer_scale_modifier,
        rasterizer_znear=args.rasterizer_znear,
        rasterizer_zfar=args.rasterizer_zfar,
        rasterizer_latent_color=not args.disable_rasterizer_latent_color,
        rasterizer_return_cpu=False,
    )

    def render(view_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        camera = camera_by_name.get(view_name)
        if camera is None:
            raise FileNotFoundError(f"Missing camera for {view_name}")
        _cuda_sync(args.rasterizer_device)
        start = time.perf_counter()
        rendered = render_semantic_features(cloud, camera, model, config=render_cfg)
        feature_map = rendered["feature"]
        if langsplat_decoder is not None:
            feature_map = decode_langsplat_feature_map(
                feature_map,
                langsplat_decoder,
                chunk_pixels=int(args.langsplat_decode_chunk_pixels),
            )
        elif feature3dgs_decoder is not None:
            feature_map = decode_feature3dgs_feature_map(feature_map, feature3dgs_decoder)
        elif cf3_autoencoder is not None:
            feature_map = decode_cf3_feature_map(
                feature_map,
                cf3_autoencoder,
                chunk_pixels=int(args.cf3_decode_chunk_pixels),
                normalize=True,
            )
        _cuda_sync(args.rasterizer_device)
        render_times.append(time.perf_counter() - start)
        return feature_map, rendered["alpha"] >= float(args.min_alpha)

    return render


def can_direct_render_relevancy(args: argparse.Namespace, langsplat_decoder, feature3dgs_decoder, cf3_autoencoder) -> bool:
    return bool(
        args.direct_relevancy_render
        and args.render_backend == "rasterizer"
        and langsplat_decoder is None
        and feature3dgs_decoder is None
        and cf3_autoencoder is None
    )


def make_direct_relevancy_renderer(
    args: argparse.Namespace,
    scene: Path,
    source_gaussians: Path,
    model: torch.nn.Module,
    *,
    positive_features: torch.Tensor,
    negative_features: torch.Tensor,
    render_times: list[float],
):
    cloud = GaussianCloud.load_ply(source_gaussians)
    expected_points = getattr(model, "num_source_gaussians", None)
    if expected_points is None and hasattr(model, "source_features"):
        expected_points = int(model.source_features.shape[0])
    if expected_points is not None and cloud.num_points != int(expected_points):
        raise ValueError(f"Source PLY has {cloud.num_points} Gaussians, model has {int(expected_points)} source features.")
    camera_by_name = {
        camera.name: downscale_camera(camera, int(args.eval_downscale))
        for camera in load_scene_cameras(scene, images=args.images, fcgs_root=args.fcgs_root)
    }
    render_cfg = SemanticRenderConfig(
        backend=args.render_backend,
        normalize_features=True,
        fcgs_root=args.fcgs_root,
        rasterizer_device=args.rasterizer_device,
        rasterizer_chunk_size=args.rasterizer_chunk_size,
        rasterizer_gaussian_batch_size=args.rasterizer_gaussian_batch_size,
        rasterizer_scale_modifier=args.rasterizer_scale_modifier,
        rasterizer_znear=args.rasterizer_znear,
        rasterizer_zfar=args.rasterizer_zfar,
        rasterizer_latent_color=False,
        rasterizer_return_cpu=False,
    )

    def render(view_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        camera = camera_by_name.get(view_name)
        if camera is None:
            raise FileNotFoundError(f"Missing camera for {view_name}")
        _cuda_sync(args.rasterizer_device)
        start = time.perf_counter()
        rendered = render_langsplat_relevancy_rasterizer(
            cloud,
            camera,
            model,
            positive_features,
            negative_features,
            config=render_cfg,
            temperature=float(args.softmax_temperature),
        )
        _cuda_sync(args.rasterizer_device)
        render_times.append(time.perf_counter() - start)
        return rendered["relevancy"], rendered["alpha"] >= float(args.min_alpha)

    return render


def validate_render_decoder_dim(langsplat_decoder, feature3dgs_decoder, cf3_autoencoder, feature_dim: int) -> None:
    decoder = langsplat_decoder if langsplat_decoder is not None else feature3dgs_decoder
    if decoder is not None and int(decoder.input_dim) != int(feature_dim):
        name = "LangSplat" if langsplat_decoder is not None else "Feature-3DGS"
        raise ValueError(f"{name} decoder expects {decoder.input_dim} channels, but source field has {feature_dim}.")
    if cf3_autoencoder is not None and int(feature_dim) != 3:
        raise ValueError(f"CF3 decoder expects 3 channels, but source field has {feature_dim}.")


def downscale_camera(camera, factor: int):
    factor = int(factor)
    if factor <= 1:
        return camera
    from src.io.cameras import Camera

    return Camera(
        name=camera.name,
        width=max(1, int(round(camera.width / factor))),
        height=max(1, int(round(camera.height / factor))),
        fx=float(camera.fx / factor),
        fy=float(camera.fy / factor),
        cx=float(camera.cx / factor),
        cy=float(camera.cy / factor),
        R=camera.R,
        T=camera.T,
    )


def maybe_wrap_langsplat_latents(model, *, langsplat_decoder):
    if langsplat_decoder is None:
        return model
    return L2NormalizedFeatureModel(model)


def _cuda_sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def load_or_render_feature_levels(
    view_name: str,
    *,
    feature_dirs: list[Path],
    renderer,
    pattern: str,
    device: torch.device,
    valid_norm_eps: float,
    min_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    levels = []
    if feature_dirs:
        for directory in feature_dirs:
            path = directory / pattern.format(frame=view_name)
            if not path.exists():
                raise FileNotFoundError(path)
            fmap = safe_torch_load(path)
            if isinstance(fmap, dict):
                fmap = fmap.get("features", fmap.get("feature"))
            if fmap.ndim != 3:
                raise ValueError(f"{path} must have shape [C,H,W], got {tuple(fmap.shape)}")
            levels.append(F.normalize(torch.nan_to_num(fmap.float(), nan=0.0, posinf=0.0, neginf=0.0), dim=0, eps=1e-6).to(device))
        base_h, base_w = levels[0].shape[-2:]
        for idx, fmap in enumerate(levels):
            if fmap.shape[-2:] != (base_h, base_w):
                levels[idx] = F.interpolate(fmap[None], size=(base_h, base_w), mode="bilinear", align_corners=False).squeeze(0)
        stack = torch.stack([fmap.permute(1, 2, 0) for fmap in levels], dim=0)
        valid = torch.stack([(fmap.norm(dim=0) > float(valid_norm_eps)) for fmap in levels], dim=0).any(dim=0).to(device)
        return stack, valid
    if renderer is None:
        raise ValueError("No feature source was provided.")
    fmap, valid = renderer(view_name)
    fmap = F.normalize(torch.nan_to_num(fmap.float(), nan=0.0, posinf=0.0, neginf=0.0), dim=0, eps=1e-6).to(device)
    return fmap.permute(1, 2, 0)[None], valid.to(device)


def langsplat_relevancy(
    feature_levels: torch.Tensor,
    positive_features: torch.Tensor,
    negative_features: torch.Tensor,
    *,
    temperature: float,
    chunk_size: int,
) -> torch.Tensor:
    if feature_levels.ndim != 4:
        raise ValueError(f"Expected [L,H,W,C], got {tuple(feature_levels.shape)}")
    levels, height, width, channels = feature_levels.shape
    pos = F.normalize(positive_features.float(), dim=1, eps=1e-6).to(feature_levels.device)
    neg = F.normalize(negative_features.float(), dim=1, eps=1e-6).to(feature_levels.device)
    if pos.shape[1] != channels or neg.shape[1] != channels:
        raise ValueError(f"Text dim {pos.shape[1]}/{neg.shape[1]} does not match feature dim {channels}.")
    flat = feature_levels.reshape(levels * height * width, channels)
    out = torch.empty((flat.shape[0], pos.shape[0]), dtype=torch.float32, device=feature_levels.device)
    for start in range(0, flat.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), flat.shape[0])
        feat = F.normalize(flat[start:end].float(), dim=1, eps=1e-6)
        pos_logits = feat @ pos.T
        neg_logits = feat @ neg.T
        sims = torch.stack(
            (
                pos_logits[:, :, None].expand(-1, -1, neg.shape[0]),
                neg_logits[:, None, :].expand(-1, pos.shape[0], -1),
            ),
            dim=-1,
        )
        probs = torch.softmax(float(temperature) * sims, dim=-1)[..., 0]
        out[start:end] = probs.min(dim=-1).values
    return out.reshape(levels, height, width, pos.shape[0]).permute(0, 3, 1, 2).contiguous()


def max_response_point(heat_levels: torch.Tensor, kernel_size: int) -> tuple[int, int, int, float]:
    heat = average_smooth_levels(heat_levels.float(), kernel_size)
    flat_id = int(heat.reshape(-1).argmax().item())
    height, width = int(heat.shape[-2]), int(heat.shape[-1])
    level_size = height * width
    level = flat_id // level_size
    rem = flat_id % level_size
    y, x = divmod(rem, width)
    return int(level), int(y), int(x), float(heat[level, y, x].item())


def average_smooth_levels(heat_levels: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        return heat_levels.float()
    kernel = int(kernel_size)
    left = kernel // 2
    right = kernel - 1 - left
    padded = F.pad(heat_levels.float()[:, None], (left, right, left, right), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=kernel, stride=1).squeeze(1)


def langsplat_blended_heatmaps(heat_levels: torch.Tensor, kernel_size: int) -> torch.Tensor:
    return 0.5 * (average_smooth_levels(heat_levels, kernel_size) + heat_levels.float())


def normalize_heatmap(heat: torch.Tensor) -> torch.Tensor:
    h = heat.float()
    h = h - h.min()
    denom = h.max().clamp_min(1e-6)
    h = h / denom
    return (h * 2.0 - 1.0).clamp(0.0, 1.0)


def smooth_binary_mask(mask: torch.Tensor, scale: int = 3) -> torch.Tensor:
    if scale <= 0:
        return mask
    x = mask.float()[None, None]
    kernel = 2 * int(scale) + 1
    weights = torch.ones((1, 1, kernel, kernel), dtype=x.dtype, device=x.device)
    votes = F.conv2d(F.pad(x, (scale, scale, scale, scale), mode="constant", value=0.0), weights).squeeze()
    counts = F.conv2d(F.pad(torch.ones_like(x), (scale, scale, scale, scale), mode="constant", value=0.0), weights).squeeze()
    return votes > (counts * 0.5)


def localization_hit(mask: np.ndarray, x: int, y: int, *, target: str, bboxes: list[tuple[float, float, float, float]] | None = None) -> bool:
    if target == "polygon":
        if y < 0 or x < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
            return False
        return bool(mask[y, x])
    if bboxes:
        return any(float(x0) <= float(x) <= float(x1) and float(y0) <= float(y) <= float(y1) for x0, y0, x1, y1 in bboxes)
    yy, xx = np.nonzero(mask)
    if yy.size == 0:
        return False
    return int(xx.min()) <= int(x) <= int(xx.max()) and int(yy.min()) <= int(y) <= int(yy.max())


def annotation_groups(
    payload: dict,
    label_to_index: dict[str, int],
    *,
    size_hint: tuple[int, int] | None,
    annotation_dir: Path | None = None,
) -> list[dict]:
    width, height = size_hint or (int(payload.get("info", {}).get("width", 0) or 0), int(payload.get("info", {}).get("height", 0) or 0))
    grouped: dict[str, dict] = {}
    for obj in payload.get("objects", []):
        category = str(obj.get("category", "")).strip()
        key = category.casefold()
        if not category or key not in label_to_index:
            continue
        group = grouped.setdefault(
            key,
            {
                "category": category,
                "text_index": int(label_to_index[key]),
                "segmentations": [],
                "mask_paths": [],
                "bboxes": [],
            },
        )
        group["segmentations"].append(obj.get("segmentation", []))
        mask_path = obj.get("mask_path")
        if mask_path:
            group["mask_paths"].append(str(mask_path))
        if size_hint is not None:
            bbox = scaled_bbox(obj.get("bbox"), payload.get("info", {}), size=(width, height))
            if bbox is not None:
                group["bboxes"].append(bbox)
    if size_hint is None:
        return list(grouped.values())
    out = []
    for group in grouped.values():
        masks = [polygon_mask(points, payload.get("info", {}), size=(width, height)) for points in group["segmentations"]]
        masks.extend(
            raster_mask(path, annotation_dir=annotation_dir, size=(width, height))
            for path in group.get("mask_paths", [])
        )
        mask = np.logical_or.reduce(masks) if masks else np.zeros((height, width), dtype=bool)
        if not group["bboxes"] and mask.any():
            yy, xx = np.nonzero(mask)
            group["bboxes"] = [(float(xx.min()), float(yy.min()), float(xx.max()), float(yy.max()))]
        out.append({**group, "mask": mask})
    return out


def scaled_bbox(bbox, info: dict, *, size: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if not bbox or len(bbox) < 4:
        return None
    width, height = size
    src_w = int(info.get("width", width) or width)
    src_h = int(info.get("height", height) or height)
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    return (
        x0 * width / max(src_w, 1),
        y0 * height / max(src_h, 1),
        x1 * width / max(src_w, 1),
        y1 * height / max(src_h, 1),
    )


def polygon_mask(points, info: dict, *, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    src_w = int(info.get("width", width) or width)
    src_h = int(info.get("height", height) or height)
    scaled = []
    for point in points:
        if len(point) < 2:
            continue
        scaled.append((float(point[0]) * width / max(src_w, 1), float(point[1]) * height / max(src_h, 1)))
    image = Image.new("L", (width, height), 0)
    if len(scaled) >= 3:
        ImageDraw.Draw(image).polygon(scaled, outline=1, fill=1)
    return np.asarray(image, dtype=bool)


def raster_mask(path: str, *, annotation_dir: Path | None, size: tuple[int, int]) -> np.ndarray:
    mask_path = Path(path).expanduser()
    if not mask_path.is_absolute():
        if annotation_dir is None:
            raise ValueError(f"Relative mask path needs annotation_dir: {path}")
        mask_path = annotation_dir / mask_path
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing raster annotation mask: {mask_path}")
    image = Image.open(mask_path)
    if image.mode == "RGBA":
        mask = image.getchannel("A")
    else:
        mask = image.convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.Resampling.NEAREST)
    return np.asarray(mask, dtype=np.uint8) > 0


def path_size(path: str | Path) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(x.stat().st_size for x in p.rglob("*") if x.is_file())


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def lerf_diagnostics(rows: list[dict]) -> dict:
    if not rows:
        return {
            "mean_pred_gt_ratio": 0.0,
            "overexpanded_objects": 0,
            "category_metrics": {},
            "localization_misses": [],
        }
    ratios = [float(row.get("pred_gt_ratio", 0.0)) for row in rows]
    overexpanded = [
        row
        for row in rows
        if float(row.get("pred_gt_ratio", 0.0)) >= 4.0 and float(row.get("iou", 0.0)) < 0.25
    ]
    categories = {}
    for row in rows:
        category = str(row.get("category", ""))
        bucket = categories.setdefault(category, {"count": 0, "mIoU": 0.0, "Acc": 0.0, "mean_pred_gt_ratio": 0.0})
        bucket["count"] += 1
        bucket["mIoU"] += float(row.get("iou", 0.0))
        bucket["Acc"] += float(row.get("localization_hit", 0.0))
        bucket["mean_pred_gt_ratio"] += float(row.get("pred_gt_ratio", 0.0))
    for bucket in categories.values():
        count = max(1, int(bucket["count"]))
        bucket["mIoU"] = float(bucket["mIoU"] / count)
        bucket["Acc"] = float(bucket["Acc"] / count)
        bucket["mean_pred_gt_ratio"] = float(bucket["mean_pred_gt_ratio"] / count)
    misses = [
        {
            "view": row.get("view"),
            "category": row.get("category"),
            "iou": float(row.get("iou", 0.0)),
            "gt_pixels": int(row.get("gt_pixels", 0)),
            "pred_pixels": int(row.get("pred_pixels", 0)),
            "pred_gt_ratio": float(row.get("pred_gt_ratio", 0.0)),
        }
        for row in rows
        if float(row.get("localization_hit", 0.0)) <= 0.0
    ]
    misses.sort(key=lambda item: (item["iou"], -item["pred_gt_ratio"]))
    return {
        "mean_pred_gt_ratio": float(np.mean(ratios)),
        "overexpanded_objects": int(len(overexpanded)),
        "category_metrics": categories,
        "localization_misses": misses[:32],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "view",
        "object_index",
        "category",
        "text_index",
        "level",
        "iou",
        "localization_hit",
        "max_x",
        "max_y",
        "max_score",
        "localization_level",
        "threshold",
        "gt_pixels",
        "pred_pixels",
        "pred_gt_ratio",
        "intersection",
        "union",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

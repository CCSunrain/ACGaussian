# Reproducing a scene

## Scene preparation

The encoder reads the cameras supplied in the scene. Build its scene manifest and image directory from the training views for your protocol. Keep the evaluation camera set and ground truth separately. Use the same Gaussian PLY for encoding and evaluation, including its original vertex order.

| Configuration field | Expected input |
| --- | --- |
| `data.scene`, `data.images` | Scene root and image folder. COLMAP cameras in `sparse/0` and Blender-style transforms files are supported. |
| `data.gaussians` | Trained Gaussian geometry in PLY format. |
| `data.source_features` | A PyTorch tensor of shape `[N,D]`, or a dictionary with a `features` tensor. Row `i` belongs to vertex `i` in the PLY. |
| `data.proposal_feature_dir` | Dense training-view maps, e.g. `<image_stem>_fmap_CxHxW.pt` or `<image_stem>.pt`, in channel-first `[C,H,W]` format. |
| `data.teacher_cache` | Root containing `masks/<image_stem>.npz`. Each file in a prepared cache contains proposal `masks` and their pooled `features`. See the [synthetic example](../examples/make_smoke_scene.py) for a complete input. |
| `sam.checkpoint` | Set this to the SAM ViT-H checkpoint when building masks. With a prepared teacher cache the checkpoint can be null. |

To create a cache with SAM, install its Python package in the codec environment and obtain the matching checkpoint from the [Segment Anything repository](https://github.com/facebookresearch/segment-anything). Set `data.teacher_cache: null` and supply the dense maps. The runner writes the cache under the training scene.

```bash
python -m pip install 'git+https://github.com/facebookresearch/segment-anything.git'
```

For a normalized semantic feature field stored in a Feature-3DGS semantic PLY, extract its feature matrix as follows. For raw latent carriers that depend on a downstream decoder, preserve the native scale during conversion with `--no-normalize`, set `method.normalize_source_features: false`, and use the same convention for source evaluation.

```bash
python scripts/prepare_source_features.py \
  --input /path/to/semantic/point_cloud.ply \
  --output /path/to/source_gaussian_features.pt
```

For a lifted 3DGS carrier, project dense training-view features onto the original Gaussians.

```bash
python scripts/lift_features.py \
  --scene /path/to/train_scene --gaussians /path/to/point_cloud.ply \
  --feature-dir /path/to/training_maps --output /path/to/source_gaussian_features.pt
```

| Feature source | Preparation |
| --- | --- |
| Replica with LSeg | Generate dense maps using the LSeg image encoder in [Feature-3DGS](https://github.com/ShijieZhou-UCLA/feature-3dgs). Supply the upstream checkout and its LSeg environment to [make_text.py](../scripts/make_text.py) to generate the corresponding ADE20K label embeddings. |
| Replica with MaskCLIP | [make_maskclip_features.py](../scripts/experiments/replica/make_maskclip_features.py) generates dense maps and text embeddings using matching labels. Supply a [FeatUp checkout](https://github.com/mhamilton723/FeatUp) with its dependencies via `--featup-root`. |
| LERF or 3D-OVS with SAM+CLIP | [prepare_langsplat_dense_features.py](../scripts/prepare_langsplat_dense_features.py) converts LangSplat image features into proposal maps and a teacher cache. Use `--no-generate-missing` with prepared files. To generate missing features, supply the [LangSplat](https://github.com/minghanqin/LangSplat) checkout, its dependencies and a SAM checkpoint. |
| Trained native latent carriers | Use [prepare_langsplat_source_features.py](../scripts/prepare_langsplat_source_features.py) or [prepare_cf3_source_features.py](../scripts/prepare_cf3_source_features.py) with the trained carrier. Keep its scene-specific decoder for evaluation and deployment. |

## Evaluation

Install the optional benchmark dependencies in the codec environment. Obtain the relevant dataset and upstream weights separately.

```bash
python -m pip install -e '.[benchmarks]'
```

**Replica.** Supply the original evaluation scene, text embeddings and full directory of dense reference maps. The Feature-3DGS protocol selects its test indices from the sorted reference files, so preserve their original names and the scene directory name. This example evaluates a lifted field with LSeg embeddings and reports mIoU and pixel accuracy.

```bash
python scripts/eval_scene.py \
  --scene /path/to/replica/office3 --gaussians /path/to/point_cloud.ply \
  --model /path/to/semantic_atlas_compact_fp16.pt \
  --text-features /path/to/lseg_text_features.npz --gt-feature-dir /path/to/reference_maps \
  --metric-protocol feature3dgs-paper --feature3dgs-split test --output outputs/replica.json
```

**LERF and 3D-OVS.** For a lifted CLIP field, point the evaluator at the scene and the parent of its LangSplat-format annotation directory. It reads the scene's queries, renders relevancy, and reports mask mIoU and localization accuracy. For 3D-OVS binary masks, use the [annotation converter](../scripts/experiments/ovs3d/convert_masks_to_lerf_labels.py) first.

```bash
python scripts/experiments/lerf_ovs/eval_langsplat.py \
  --scene /path/to/lerf/teatime --label-root /path/to/labels \
  --source-gaussians /path/to/point_cloud.ply --model /path/to/semantic_atlas_compact_fp16.pt \
  --encode-text-openclip --output outputs/lerf.json
```

For a source-field comparison, replace `--model` with `--source-features` and keep the same cameras, rendering options, feature normalization and text embeddings. Native carriers also require the matching decoder flags. Report the combined size of the atlas and each scene-specific deployed semantic component. For Replica, use `--extra-semantic-storage` for additional files. For LERF/3D-OVS, explicitly list the atlas and any additional files with repeated `--storage-path` arguments. Encoder caches and the dense reconstructed tensor are working storage. Encoding time starts from prepared source and proposal features.

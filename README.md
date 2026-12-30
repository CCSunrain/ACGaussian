# ACGaussian: Atlas-Compressed Object Semantics for 3D Gaussian Splatting

**AAAI 2027** · Official implementation · [arXiv:2612.41929](https://arxiv.org/abs/2612.41929)

Xu Wang, Haojie Chen, Lingzhuo Liu, Qiudan Zhang (corresponding author), Yun Zhang

[Installation](#installation) · [Quick start](#quick-start) · [Scene preparation](docs/reproduction.md#scene-preparation) · [Evaluation](docs/reproduction.md#evaluation) · [Citation](#citation)

ACGaussian compresses the semantic features of a trained 3D Gaussian scene while keeping its geometry and rendering interface unchanged. On four 3D-OVS scenes, it reduces average semantic storage from **625.9 to 0.8 MB** with a **0.5-point drop in mIoU**.

![A vector codec compresses individual feature vectors. ACGaussian groups Gaussians by 3D region, shares a base vector within each region and encodes local differences as residuals.](assets/teaser.png)

<details>
<summary><strong>How it works</strong> · View the full pipeline</summary>

![ACGaussian pipeline from training views and a pretrained feature field through regional sharing, latent projection and rate–distortion optimization to an atlas dictionary.](assets/overview.png)

1. **Group Gaussians.** Training-view masks and alpha contributions identify Gaussians that belong to the same 3D region.
2. **Project features.** A pointwise autoencoder maps each Gaussian’s semantic vector into a 16-dimensional latent space.
3. **Build the atlas.** Rate–distortion optimization selects which regions share a base vector and how many residual codewords to allocate. The decoder restores one feature vector per Gaussian in the original order.

</details>

## 3D-OVS results

| Semantic representation | Storage (MB) ↓ | mIoU (%) ↑ | Localization accuracy (%) ↑ |
| --- | ---: | ---: | ---: |
| Original lifted 3DGS field | 625.9 | 86.7 | 98.3 |
| **ACGaussian** | **0.8** | 86.2 | **100.0** |

Table 3 of the paper reports averages over `office_desk`, `room`, `snacks` and `sofa` with CLIP and SAM. Storage covers the semantic layer only. The evaluation scripts use 1 MB = 1,048,576 bytes.

## Installation

The tested configuration uses Linux, Python 3.10, PyTorch 2.5.1, a CUDA 12.1 development toolkit with `nvcc`, and an RTX 4090. Run these commands from the repository root. If CUDA is installed outside its default location, set `CUDA_HOME` to the toolkit directory before building the rasterizer.

```bash
conda env create -f environment.yml
conda activate acgaussian
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e '.[test]'
python -m pip install --no-build-isolation ./third_party/diff-gaussian-rasterization
python -c "import torch, diff_gaussian_rasterization; print(torch.cuda.get_device_name(0))"
```

Build the rasterizer supplied here. The encoder uses its per-mask Gaussian contribution kernel.

## Quick start

The example generates 512 Gaussians, 32-dimensional features, three cameras and a small mask cache. It uses a shortened training schedule and requires no dataset or pretrained weights. Choose a new directory for the generator.

```bash
python examples/make_smoke_scene.py outputs/smoke
python run.py outputs/smoke/config.yaml
python -m pytest -q tests
```

The compact atlas is under `outputs/smoke/work/`. The decoded feature matrix is in `outputs/smoke/decoded.pt`, under the `features` key, with shape `[512, 32]`. The example exercises the full codec. Use a benchmark scene and the paper configuration to measure task accuracy.

## Compress a prepared scene

1. Prepare the Gaussian PLY, its source-ordered semantic matrix, training cameras, and dense image features. Supply an existing mask cache or a Segment Anything checkpoint. The [reproduction guide](docs/reproduction.md) gives the file formats and dataset-specific tools.
2. Copy `config.yaml` to `config.local.yaml`. Set the input paths, a fresh `output.work_dir`, and `output.decoded_features`. Relative paths are resolved against the YAML's directory. The image folder in `data.images` is relative to the scene.
3. Run `python run.py config.local.yaml`. Deploy `semantic_atlas_compact_fp16.pt` alongside the original geometry and any semantic decoder required by the source field. Keep separate work directories for different inputs or configurations because the default runner reuses existing intermediates.

| Method stage | Entry point |
| --- | --- |
| Collect proposal contributions and build regional sharing groups | [build_evidence.py](scripts/build_evidence.py), [build_units.py](scripts/build_units.py), [build_object_graph.py](scripts/build_object_graph.py) |
| Learn the feature projection | [train_latent.py](scripts/train_latent.py) |
| Cache training-view rendering information and optimize the atlas | [build_render_rd_cache.py](scripts/build_render_rd_cache.py), [build_semantic_atlas.py](scripts/build_semantic_atlas.py) |
| Pack and decode the semantic payload | [compact.py](scripts/compact.py), [decode_atlas_to_source_features.py](scripts/decode_atlas_to_source_features.py) |
| Evaluate on Replica, LERF and 3D-OVS | [Benchmark instructions](docs/reproduction.md#evaluation) |

## Citation

```bibtex
@inproceedings{acgaussian2027,
  title     = {{ACGaussian}: Atlas-Compressed Object Semantics for {3D} Gaussian Splatting},
  author    = {Wang, Xu and Chen, Haojie and Liu, Lingzhuo and Zhang, Qiudan and Zhang, Yun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The contributors release the original code they have the right to license under the [MIT License](LICENSE). The bundled rasterizer and COLMAP reader carry the Gaussian-Splatting License, which restricts them to non-commercial research and evaluation. See the [third-party notices](THIRD_PARTY.md) for component-level terms.

The figures in `assets/` are Figures 1 and 2 from the ACGaussian paper and are excluded from the MIT license.

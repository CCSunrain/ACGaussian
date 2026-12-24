# License scope

The [MIT license](LICENSE) applies to original ACGaussian code and documentation
that the contributors have the right to license. The following components
retain their upstream terms.

| Component | Source and terms |
| --- | --- |
| CUDA rasterizer with mask-contribution support | Derived from the Inria/GraphDeco Gaussian rasterizer. Its [Gaussian-Splatting License](third_party/diff-gaussian-rasterization/LICENSE.md) restricts use to non-commercial research and evaluation. |
| COLMAP reader in `src/io/colmap_loader.py` | Carries the GraphDeco copyright notice and uses the same [Gaussian-Splatting License](third_party/diff-gaussian-rasterization/LICENSE.md). |
| GLM headers within the rasterizer | See [GLM's license notice](third_party/diff-gaussian-rasterization/third_party/glm/copying.txt). |

Segment Anything, Feature-3DGS, LangSplat, CF3, QINCo2 and OpenCLIP are external
projects. Install them as needed for the chosen protocol. Datasets, pretrained
weights and external semantic carriers are obtained from their respective
providers under their own terms.

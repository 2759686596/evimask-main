# Third-party notices

The bundled DINOv2 runtime derives from Meta DINOv2. The HQ-SAM 2 runtime
derives from Meta SAM 2.1 and SysCV HQ-SAM 2. Their original copyright and
source notices are retained. See [Apache License 2.0](Apache-2.0.txt).

EviMask uses a subset of the upstream implementations for image inference.
Changes include limiting backbone exports to ViT-L/14, selecting the HQ base
class for the image predictor and removing unused training, video, automatic
mask generation and model download interfaces. The model configuration,
checkpoint keys and image inference operations are preserved.

Environmental memory follows EASE (Du et al., CVPR 2025).

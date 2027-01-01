# EviMask: Evidence-Conditioned Mask Generation for Training-Free Camouflaged Object Detection

**Qin Fang, Kuan Wang, Yanjun Qin, Mengjie Li, Zihao Zhu, Liejun Wang, and Xiaoming Tao**

![EviMask overview](assets/fig2-overview.png)

## Installation

Linux x86-64 · NVIDIA GPU · Python 3.12 · [PyTorch 2.9.1 + CUDA 12.8](https://pytorch.org/get-started/previous-versions/) · [GPU FAISS 1.10.0](https://pypi.org/project/faiss-gpu-cu12/1.10.0/)

Run from the repository root in Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

## Resources

| Resource | Location |
| --- | --- |
| [DINOv2 ViT-L/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) | `resources/checkpoints/dinov2_vitl14_pretrain.pth` |
| [HQ-SAM 2 Hiera Large](https://huggingface.co/lkeab/hq-sam/resolve/main/sam2.1_hq_hiera_large.pt?download=true) | `resources/checkpoints/sam2.1_hq_hiera_large.pt` |
| [TestDataset.zip](https://drive.google.com/file/d/1C9bT5yky5Kev2ppjEk4uqAgvYXP-t5jL/view?usp=drive_web) | `TestDataset/<dataset>/Imgs/` and `TestDataset/<dataset>/GT/` |
| Environmental memory · [Reference images](https://github.com/xiaohainku/EASE#prepare-datasets) · [Extraction script](https://github.com/xiaohainku/EASE/blob/main/gen-envir-proto.py) | `resources/prototype/global/` and `resources/prototype/local/` |

The checkpoints, test sets and environmental memory are stored separately. To reproduce Table I, use the same 4,000 references in the same order. The EASE extraction script may produce a different order. Check the index and feature arrays against [memory.json](memory.json) and [prototype.sha256](prototype.sha256). No public download of the exact memory has been verified.

## Inference and evaluation

```bash
(
  set -e
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  (cd resources/prototype && sha256sum --quiet -c -) < prototype.sha256
  python check.py --resources resources
  run=$(mktemp -d ./run-XXXXXXXX)
  echo "$run"
  for ds in CHAMELEON CAMO COD10K NC4K; do
    python infer.py --resources resources --images "TestDataset/$ds/Imgs" --output "$run/$ds"
    python evaluate.py --pred-dir "$run/$ds" --gt-dir "TestDataset/$ds/GT" --output "$run/$ds.json"
  done
)
```

## Results (Table I)

| Test set | Images | $S_\alpha$ ↑ | $E_\phi$ ↑ | $F_\beta^\omega$ ↑ | $M$ ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CHAMELEON | 76 | 0.897 | 0.943 | 0.866 | 0.021 |
| CAMO | 250 | 0.844 | 0.896 | 0.815 | 0.060 |
| COD10K | 2,026 | 0.878 | 0.930 | 0.828 | 0.020 |
| NC4K | 4,121 | 0.881 | 0.929 | 0.853 | 0.033 |

<details>
<summary>Reference scores and evaluation conditions</summary>

The reference run used an NVIDIA TITAN RTX, Python 3.12.16, PyTorch 2.9.1+cu128 and GPU FAISS 1.10.0. It predates the current dependency list.

| Test set | Images | S | E | Fw | MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| CHAMELEON | 76 | 0.896902 | 0.943273 | 0.865729 | 0.021381 |
| CAMO | 250 | 0.843980 | 0.895866 | 0.815389 | 0.059812 |
| COD10K | 2,026 | 0.877525 | 0.930174 | 0.828071 | 0.020044 |
| NC4K | 4,121 | 0.881360 | 0.928560 | 0.853055 | 0.033059 |

Of 6,473 masks, 6,471 matched the archived predictions pixel for pixel. One CAMO mask and one COD10K mask differed from the originals. Both were identical across two runs.

</details>

[Qualitative results](assets/fig3-comparison.png) · [Intermediate results](assets/fig6-intermediate-results.png)

## Citation

```bibtex
@unpublished{fang_evimask,
  title  = {{EviMask}: Evidence-Conditioned Mask Generation for Training-Free Camouflaged Object Detection},
  author = {Fang, Qin and Wang, Kuan and Qin, Yanjun and Li, Mengjie and Zhu, Zihao and Wang, Liejun and Tao, Xiaoming},
  note   = {Manuscript},
  url    = {https://github.com/2759686596/evimask-main}
}
```

[Third-party notices](NOTICE.md) · [Apache 2.0](Apache-2.0.txt)

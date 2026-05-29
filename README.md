# I-JEPA + FCOS Object Detection

> Testing a lightweight anchor-free object detector for aerial drone imagery, built end-to-end —
> from self-supervised backbone pre-training to an ONNX inference window — and structured
> as a controlled ablation of what self-supervised pre-training actually buys you.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20cu126-orange)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![ONNX](https://img.shields.io/badge/Export-ONNX-lightgrey)
![OpenCV](https://img.shields.io/badge/Inference-OpenCV-green)
![Status](https://img.shields.io/badge/Status-Research-yellow)

---

## Overview

This project pairs a **Vision Transformer (ViT)** backbone with a **Fully Convolutional
One-Stage (FCOS)** detection head to detect objects in [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)
aerial imagery. Rather than relying on an ImageNet-pretrained backbone, the ViT is first
pre-trained *on the target domain itself* using **I-JEPA** (Image-based Joint-Embedding
Predictive Architecture) — a self-supervised method that learns representations by
predicting the embeddings of masked image regions in latent space.

The repository is deliberately structured as a **three-way ablation** so the contribution
of self-supervised pre-training can be measured directly, mirroring the evaluation tables
in the original I-JEPA paper.

The pipeline spans four stages:

```
VisDrone images  →  HDF5 dataset builders  →  ┌─ pretrain.h5  (image tiles, no labels)
                                              └─ train.h5 / val.h5   (images + FCOS targets)
                                                         │
                          ┌──────────────────────────────┴───────────────────┐
                          │                                                  │
                  I-JEPA pre-training                                  FCOS training
                 (ViT context + EMA target                       (ViT backbone + FCOS head,
                  encoder + predictor)                            3 backbone-handling modes)
                          │                                                  │
                          └─────────────►  backbone.pth  ────────────────────►│
                                                                              │
                                                                       ONNX export
                                                                              │
                                                                   OpenCV inference window
```

---

## Model Architecture

The detector (`IJEPAFCOS`) reuses the ViT context encoder produced by I-JEPA pre-training
as a frozen-or-fine-tuned backbone, reshapes its patch tokens back into a 2D feature grid,
and upsamples them into a small feature pyramid for the FCOS head.

```
Input image (B, 3, 224, 224)
         │
   ViT context encoder           ← HuggingFace ViT-B/16, pre-trained with I-JEPA
   (16×16 patches → 14×14 grid)
         │
   drop CLS token → patch tokens (B, 196, 768)
         │
      ViTNeck                     ← reshape to (B, 768, 14, 14), then ×2 deconv upsampling
         │
   ┌─────┴─────┬───────────┐
 stride 8    stride 4   stride 2  ← one pyramid level after each ConvTranspose2d
 (28×28)     (56×56)   (112×112)
   │           │           │
   └─────┬─────┴─────┬─────┘
         │           │
      FCOSHead  (shared weights across levels)
         │
   ┌─────┼─────────────┐
   │     │             │
  cls   reg (l,t,r,b)  centerness
(per spatial location, anchor-free)
```

### I-JEPA Pre-training

```
        ┌─────────────────┐         ┌──────────────────────┐
images ─┤ Context encoder ├─tokens─►│ Transformer predictor│──► predicted target embeddings
        │ (ViT, trainable)│         └──────────┬───────────┘            │
        └─────────────────┘                    │                        │  Smooth-L1
        ┌─────────────────┐         target patch positions              │  loss
images ─┤ Target encoder  ├─tokens──────────────┘                       │
        │ (EMA copy, frozen,                                            ▼
        │  stop-gradient) ├────────────────────────► target embeddings ─┘
        └─────────────────┘
                  ▲
                  └── EMA update: target ← m·target + (1−m)·context   (m: 0.996 → 1.000)
```

The context encoder sees the image and a set of *context* patch indices; the predictor is
tasked to reconstruct the embeddings of separate *target* blocks. The target encoder is an
exponential-moving-average copy of the context encoder and never receives gradients —
this prevents representation collapse without needing negative pairs.

### Key Components

| Component | Description | Reference |
|-----------|-------------|-----------|
| **I-JEPA** | Self-supervised pre-training: predict masked-region embeddings in latent space, not pixel space | [Assran et al., 2023](https://arxiv.org/abs/2301.08243) |
| **ViT backbone** | HuggingFace `ViTModel` (ViT-B/16), 16×16 patches, 768-dim tokens — shared contract between pre-training and fine-tuning | [Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929) |
| **EMA target encoder** | Frozen, momentum-updated copy of the context encoder; provides stable prediction targets | [Grill et al. (BYOL), 2020](https://arxiv.org/abs/2006.07733) |
| **FCOS head** | Anchor-free, per-location prediction of class, bounding box `(l, t, r, b)`, and a centerness score | [Tian et al., 2019](https://arxiv.org/abs/1904.01355) |
| **ViTNeck** | Reshapes 1D patch tokens to a 2D grid and ×2-upsamples them into a fine-resolution feature pyramid | this repo |

### Hyperparameters

**I-JEPA pre-training** (`config.toml` invariants + `model/pretrain.py` run knobs)

| Hyperparameter | Value |
|----------------|-------|
| Backbone | `google/vit-base-patch16-224-in21k` |
| Image / patch size | 224 px / 16 px (14×14 = 196 patch tokens) |
| Predictor dim / depth / heads | 384 / 6 / 6 |
| Target blocks (count, scale, aspect) | 4, `[0.15, 0.20]`, `[0.75, 1.50]` |
| Context block (scale, aspect) | `[0.85, 1.00]`, `[0.75, 1.50]` |
| EMA momentum schedule | 0.996 → 1.000 |
| Loss | Smooth-L1 between predicted and target patch embeddings |

**FCOS detector** (`config.toml` + `model/train.py` run knobs)

| Hyperparameter | Value |
|----------------|-------|
| Pyramid levels (strides) | 3 levels — strides 8 / 4 / 2 |
| Output classes | 10 (VisDrone categories, see below) |
| Losses | Focal (cls) + IoU (reg) + BCE (centerness) |
| Optimizer | AdamW, cosine decay with linear warmup |
| Backbone LR scale | 0.1× the head LR when fine-tuning end-to-end |

---

## Dataset

The model is trained on the [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset)
benchmark — drone-captured images annotated with bounding boxes in the format
`left, top, w, h, score, category, truncation, occlusion`.

VisDrone's 12 raw categories are reduced to **10 FCOS classes**: category `0` (*ignored
regions*) and `11` (*others*) are dropped, and categories `1..10` are re-indexed to
`0..9`:

| FCOS class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|------------|---|---|---|---|---|---|---|---|---|---|
| Label | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor |

Two HDF5 artifacts are built:

- **`pretrain.h5`** — 224×224 image tiles, NHWC RGB `uint8`, *no annotations*. Used by I-JEPA.
- **`train.h5` / `val.h5`** — images plus per-stride FCOS targets (classification, regression,
  centerness) baked at dataset-build time.

---

## Pipeline Stages

### 1. Build the datasets

```bash
# Image-only HDF5 for I-JEPA pre-training
python dataset/convert_to_hdf5.py --images_folder <visdrone_train_images> --output data/pretrain.h5

# FCOS detection HDF5 (images + baked targets) from a VisDrone split
python dataset/ijepafcos_dataset.py --mode hdf5 \
    --images_folder <visdrone_images> --anno_folder <visdrone_annotations> \
    --output data/train.h5 --drop-empty
```

**Key files:**
- [dataset/convert_to_hdf5.py](dataset/convert_to_hdf5.py) — tiles VisDrone images into 224×224 patches for pre-training
- [dataset/pretrain_dataset.py](dataset/pretrain_dataset.py) — `PretrainPatchDataset` + `MaskGenerator` (context / target block masking)
- [dataset/ijepafcos_dataset.py](dataset/ijepafcos_dataset.py) — parses VisDrone annotations and bakes per-stride FCOS targets

### 2. I-JEPA pre-training

Pre-trains the ViT backbone on `pretrain.h5` and writes `backbone.pth` to a timestamped
run directory.

```bash
python model/pretrain.py --h5 data/pretrain.h5 --epochs 100 --batch-size 64
```

**Key files:**
- [model/layers.py](model/layers.py) — `TransformerPredictor`, `TargetEncoder` building blocks
- [model/models.py](model/models.py) — `IJEPAModel` (context encoder + EMA target encoder + predictor)
- [model/pretrain.py](model/pretrain.py) — pre-training loop, EMA schedule, checkpointing

### 3. FCOS training — three backbone modes

The detector is trained three times to isolate the contribution of self-supervised
pre-training. **The comparison is the showcase** — see [Results](#results).

```bash
# 1. Baseline — random-init ViT, trained fully supervised end-to-end
python model/train.py --train-h5 data/train.h5 --val-h5 data/val.h5 --no-pretrained

# 2. Linear probe — I-JEPA backbone frozen, only the FCOS head learns
python model/train.py --train-h5 data/train.h5 --val-h5 data/val.h5 \
    --backbone-pth runs/pretrain/<run>/best_model.pth --freeze-backbone-epochs 55

# 3. Fine-tune — I-JEPA backbone, full model fine-tuned end-to-end
python model/train.py --train-h5 data/train.h5 --val-h5 data/val.h5 \
    --backbone-pth runs/pretrain/<run>/best_model.pth
```

**Key files:**
- [model/models.py](model/models.py) — `IJEPAFCOS` (ViT backbone + `ViTNeck` + `FCOSHead`, with freeze control)
- [model/train.py](model/train.py) — FCOS training loop: focal / IoU / centerness losses, LR schedule, checkpointing
- [model/logger.py](model/logger.py) — per-epoch loss / metric history logger

### 4. ONNX export

```bash
python model/convert.py --checkpoint runs/<run>/best_model.pth --dynamic-batch
```

Exports the combined ViT + FCOS model to `onnx_model/<run>.onnx`.

### 5. Inference

Runs the exported model over a video or image with score thresholding and NMS, drawing
detections in an OpenCV window.

```bash
python run/inference.py --model onnx_model/<run>.onnx --input <video_or_image>
```

**Key files:**
- [model/convert.py](model/convert.py) — PyTorch `.pth` → ONNX exporter
- [run/inference.py](run/inference.py) — OpenCV inference window (decode → score thresh → NMS → draw)

---

## Results

All three FCOS variants were trained for **55 epochs** on the same VisDrone split. The
ViT backbone was pre-trained with I-JEPA for **110 epochs** beforehand (Smooth-L1 loss
`0.162 → 0.042`).

### I-JEPA pre-training loss

![Pre-training loss](charts/pretrain_loss.png)

### FCOS three-way comparison

![FCOS total loss](charts/total_loss.png)

| Variant | Backbone | Training | Best val loss (@ epoch) | Final val loss | Final train loss | Overfit gap |
|---------|----------|----------|-------------------------|----------------|------------------|-------------|
| **Baseline** | ViT, random init | supervised end-to-end | **1.295** (15) | 2.081 | 0.592 | 1.49 |
| **Linear probe** | I-JEPA, frozen | FCOS head only | 1.655 (15) | 2.044 | 1.030 | 1.01 |
| **Fine-tune** | I-JEPA, fine-tuned | end-to-end | 1.355 (15) | 1.924 | 0.698 | 1.23 |

The three runs tell a more nuanced story than a clean win for I-JEPA. The **random-init
baseline** reaches the lowest validation loss minimum, but only by ~4% over the I-JEPA
fine-tune (1.295 vs 1.355) — within the noise expected from a single seed, and both
variants peak at the same epoch. The **linear probe** trails both, consistent with the
I-JEPA paper's own observation that linear-probe numbers lag fine-tuned numbers.

More interesting is what happens *after* the minimum: all three runs overfit hard past
epoch ~18, but the overfit gap (final train vs final val) is **smaller for the I-JEPA
variants** — 1.01 frozen and 1.23 fine-tuned, versus 1.49 for the random-init baseline.
I-JEPA pre-training does seem to act as a regulariser; it just isn't enough to beat
end-to-end supervised training at the absolute minimum on a dataset this size.

The honest takeaway: **on ~7k VisDrone images, self-supervised pre-training on the same
images doesn't beat from-scratch supervised training**. This says nothing about whether
a much larger pre-training corpus would change the picture, and a fourth run with an
ImageNet-pretrained ViT (no I-JEPA stage) would be needed to isolate the contribution of
generic vs. domain-specific pre-training — that comparison is listed in
[Future Work](#future-work).

### Detection performance (COCO mAP)

Evaluated on the full **VisDrone-DET test split** (1,610 images) via [run/evaluate.py](run/evaluate.py),
which runs the exported ONNX model with tiled 224×224 inference and scores predictions
with `pycocotools.COCOeval`. Run with a uniform score floor of 0.05 (COCO mAP rewards
keeping low-score detections so the PR curve extends to high recall).

| Metric | Value |
|--------|------:|
| **AP @[ IoU=0.50:0.95 ]** (primary) | **0.016** |
| AP @ IoU=0.50 | 0.048 |
| AP @ IoU=0.75 | 0.007 |
| AP small / medium / large | 0.011 / 0.022 / 0.023 |
| AR @ maxDets=100 | 0.051 |
| Avg inference time | ~700 ms / image (tiled, RTX-class GPU) |

**Per-class AP @[ IoU=0.50:0.95 ]:**

| car | bus | pedestrian | van | tricycle | people | truck | motor | bicycle | awning-tricycle |
|-----|-----|------------|-----|----------|--------|-------|-------|---------|-----------------|
| 0.083 | 0.027 | 0.014 | 0.009 | 0.006 | 0.006 | 0.005 | 0.004 | 0.002 | 0.000 |

**These numbers are not competitive with [VisDrone state-of-the-art](https://aiskyeye.com/leaderboard/) (~0.30 mAP).** 
This is a single-scale 224×224 ViT-B/16 with a simple deconv upsampling
neck, fine-tuned on ~7k images for 55 epochs — explicitly built as a teaching pipeline
to showcase I-JEPA pre-training + FCOS end-to-end, not a benchmark-chasing detector.
The model picks up the larger, more common classes (cars, buses) and collapses on the
rare sub-20-pixel classes that dominate VisDrone (bicycles, awning-tricycles). The
single-scale 224 input — fixed by the ViT's positional embeddings — is the dominant
limitation; see [Future Work](#future-work) for what would actually move these numbers.

#### Qualitative examples

Three busy traffic scenes from the test split, picked by F1 × log(scene size) after
applying the tuned per-class thresholds from `run/inference_thresholds.toml`. Thin grey
rectangles are ground truth, coloured boxes are predictions.

![Showcase 1 — 150 GT objects, 95 detected at IoU≥0.5](charts/showcase/top01_0000321_00000_d_0000015.jpg)

![Showcase 2 — 119 GT objects, 55 detected at IoU≥0.5](charts/showcase/top02_0000063_08000_d_0000009.jpg)

![Showcase 3 — 62 GT objects, 36 detected at IoU≥0.5](charts/showcase/top03_9999938_00000_d_0000174.jpg)

---

## Hardware & Runtimes

### Test Machine

| Component | Specification |
|-----------|--------------|
| **CPU** | AMD Ryzen 5 5600X |
| **RAM** | 32 GB (2× Corsair CMK16GX 8 GB + 2× Patriot Viper Steel 3600 8 GB) |
| **GPU** | NVIDIA RTX 4000 Ada Generation |

### Inference Runtimes (per tick, UI live loop)

| Stage | Time |
|-------|------|
| End-to-end model prediction | ~0.766 s |

---

## Quick Start

**1. Create the virtual environment and install dependencies:**

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

> The `requirements.txt` pins CUDA 12.6 builds of PyTorch (`torch==2.11.0+cu126`).
> For a CPU-only machine, install the standard `torch` / `torchvision` wheels instead.

**2. Stage the VisDrone data:**

Download the [VisDrone-DET](https://github.com/VisDrone/VisDrone-Dataset) train and test
splits. The raw images and annotations are not redistributed in this repository.

**3. Run each stage in order:**

```bash
python dataset/convert_to_hdf5.py   ...   # Build pretrain.h5
python dataset/ijepafcos_dataset.py ...   # Build train.h5 / val.h5
python model/pretrain.py            ...   # I-JEPA backbone pre-training
python model/train.py               ...   # FCOS training (×3 modes)
python model/convert.py             ...   # Export to ONNX
python run/inference.py             ...   # OpenCV inference window
```

Every CLI entry point supports `--help`. All training runs write a timestamped
`run_<YYYYMMDD_HHMMSS>/` directory containing `best_model.pth`, periodic checkpoints,
`config.json`, and `history.json`.

---

## Repository Layout

```
obj_det_fcos/
├── dataset/          # HDF5 dataset builders (I-JEPA pre-training + FCOS targets)
├── model/            # Model definitions, pre-training / training loops, ONNX export
├── run/              # OpenCV inference window for the exported ONNX model
├── utils/            # Standalone helper scripts (e.g. training-curve plots)
├── charts/           # Result plots used in this README
├── data/            # Generated HDF5 datasets                   (gitignored)
├── runs/            # Training run artifacts + TensorBoard logs (gitignored)
├── onnx_model/      # Exported ONNX artifacts                   (gitignored)
├── config.py        # Re-exposes config.toml values as Python constants
├── config.toml      # Project-wide constants (image size, masking, classes, ViT name)
└── requirements.txt # Pinned dependencies
```

---

## Tech Stack

| Component | Library / Version |
|-----------|-------------------|
| Deep learning framework | PyTorch 2.11 (CUDA 12.6) |
| ViT backbone | HuggingFace `transformers` 5.6 |
| Model export | ONNX (opset 14) |
| Inference | OpenCV 4.13 |
| Data processing | NumPy 2.4, h5py / HDF5 |
| Visualization | matplotlib, scikit-image |

---

## References

- Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N.
  *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA).*
  (2023). [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
- Tian, Z., Shen, C., Chen, H., & He, T. *FCOS: Fully Convolutional One-Stage Object Detection.*
  (2019). [arXiv:1904.01355](https://arxiv.org/abs/1904.01355)
- Dosovitskiy, A., et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT).*
  (2020). [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Grill, J.-B., et al. *Bootstrap Your Own Latent (BYOL): A New Approach to Self-Supervised Learning.*
  (2020). [arXiv:2006.07733](https://arxiv.org/abs/2006.07733)
- Du, D., et al. *VisDrone-DET: Vision Meets Drones — A Challenge.*
  [VisDrone Dataset](https://github.com/VisDrone/VisDrone-Dataset)

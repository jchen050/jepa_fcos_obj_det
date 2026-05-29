# Model

Model architecture, training loops, and ONNX export for the I-JEPA + FCOS pipeline.

Two trainings live in this folder:

1. **I-JEPA pre-training** — self-supervised ViT backbone training that predicts the embeddings of masked image regions in latent space.
2. **FCOS fine-tuning** — assembles the pre-trained ViT into a detection model (ViT + neck + FCOS head) and trains it on baked VisDrone detection targets.

## Files

| File | Purpose |
|------|---------|
| `layers.py` | Building blocks only: `ViTNeck`, `FCOSHead`, plus I-JEPA pieces `TransformerPredictor`, `TargetEncoder`. No assembled models. |
| `models.py` | Assembled, training-ready models: `IJEPAModel` (context encoder + EMA target encoder + predictor), `IJEPAFCOS` (ViT backbone + `ViTNeck` + `FCOSHead`, with freeze control). |
| `pretrain.py` | I-JEPA pre-training loop — drives `IJEPAModel`, EMA momentum schedule, Smooth-L1 loss on predicted vs. target patch embeddings. |
| `train.py` | FCOS training loop — HDF5 loading, focal/IoU/centerness losses, optional warmup-then-fine-tune scheduling, checkpointing. |
| `convert.py` | Export trained `.pth` → ONNX (writes to top-level `onnx_model/`). |
| `thresh_tuning.py` | Per-class score-threshold tuning via Bayesian optimisation (skopt `gp_minimize`); rewrites `run/inference_thresholds.toml`. |
| `logger.py` | Training-metrics / loss-history JSON logger. |
| `test_vit_predictor.py` | Smoke test for `IJEPAModel` (predictor shape checks + EMA correctness). |

## Architecture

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
```

Pyramid strides, number of FCOS neck levels, and the ViT backbone name are pulled from [`config.toml`](../config.toml) — keep them in sync with the strides used when building `data/train.h5` (see [`dataset/`](../dataset/)).

## Usage

All commands run from the **repo root**.

### 1. I-JEPA pre-training

```bash
python model/pretrain.py --h5 data/pretrain.h5 --epochs 100 --batch-size 64
```

Writes a timestamped run directory under the top-level `runs/pretrain/`:

- `best_model.pth` — full `IJEPAModel` checkpoint with lowest train loss
- `final_model.pth` — end-of-training full checkpoint
- `backbone.pth` — **only** `context_encoder.state_dict()`; this is what `train.py` consumes downstream
- `config.json` / `history.json` — run config and per-epoch loss history

Key flags: `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--warmup-epochs`, `--pretrained-vit` (start from HF ImageNet ViT-B/16 instead of random init), `--num-workers`, `--device`. Run `python model/pretrain.py --help` for the full list.

### 2. FCOS training — three backbone modes

The detector is trained three times to isolate the contribution of self-supervised pre-training:

```bash
# 1. Baseline — random-init ViT, fully supervised end-to-end
python model/train.py --train-h5 data/train.h5 --val-h5 data/val.h5 --no-pretrained

# 2. Linear probe — I-JEPA backbone frozen, only the FCOS head learns
python model/train.py --train-h5 data/train.h5 --val-h5 data/val.h5 \
    --backbone-pth runs/pretrain/<run>/backbone.pth --freeze-backbone-epochs 55

# 3. Fine-tune — I-JEPA backbone, full model fine-tuned end-to-end
python model/train.py --train-h5 data/train.h5 --val-h5 data/val.h5 \
    --backbone-pth runs/pretrain/<run>/backbone.pth
```

Outputs go under `runs/<output-dir>/<run_id>/`:

- `best_model.pth` — full `IJEPAFCOS` checkpoint at lowest val loss
- `final_model.pth` — end-of-training full checkpoint
- `config.json` / `history.json` — run config and loss history

Key flags:

| Flag | Default | Meaning |
|------|---------|---------|
| `--train-h5` | *(required)* | Training HDF5 (per-stride FCOS targets baked) |
| `--val-h5` | none | Optional validation HDF5; if omitted, no val loss is computed |
| `--backbone-pth` | none | Path to `backbone.pth` from `pretrain.py`. Omit for random-init |
| `--no-pretrained` | off | Force a random-init ViT (no HF ImageNet weights either) |
| `--freeze-backbone-epochs` | none | Freeze ViT for the first N epochs; if N ≥ total epochs, this is a pure linear probe |
| `--backbone-lr-scale` | `0.1` | LR multiplier applied to backbone params (vs. head LR) when unfrozen |
| `--epochs` | `100` | Training epochs |
| `--batch-size` | `16` | Mini-batch size |
| `--lr` / `--weight-decay` | `1e-4` / `0.05` | AdamW knobs |
| `--warmup-epochs` | `2` | Linear LR warmup epochs before cosine decay |
| `--grad-clip` | `1.0` | Max grad norm |
| `--output-dir` | `model` | Subdirectory under `runs/` to write the run into |

Run `python model/train.py --help` for the full list.

### 3. Per-class threshold tuning (optional, after training)

After exporting to ONNX, search for the score threshold per class that maximises F1 on the val split:

```bash
python model/thresh_tuning.py \
    --model onnx_model/<run>.onnx \
    --test-dir ~/github_repos/fcos/VisDrone2019-DET-val \
    --n-trials 50
```

Rewrites [`run/inference_thresholds.toml`](../run/inference_thresholds.toml), which is then consumed by [`run/inference.py`](../run/inference.py).

### 4. ONNX export

```bash
python model/convert.py --checkpoint runs/<run>/best_model.pth --dynamic-batch
```

Key flags:

| Flag | Default | Meaning |
|------|---------|---------|
| `--checkpoint` | *(required)* | Path to a `.pth` written by `train.py` |
| `--output` | next to checkpoint | Output `.onnx` path. Use `onnx_model/<run>.onnx` for the project convention. |
| `--dynamic-batch` | off | Mark the batch axis as dynamic — required for batched tiled inference in [`run/inference.py`](../run/inference.py). |
| `--opset` | `17` | ONNX opset version |
| `--height` / `--width` | `224` / `224` | Dummy input spatial size (must match `IMG_SIZE` in `config.toml`) |
| `--no-verify` | off | Skip `onnx.checker.check_model` after export |

Run `python model/convert.py --help` for the full list.

## Notes for contributors

- PEP-8, 99-char line cap (autopep8 without `--aggressive`).
- All scripts must be runnable from the **repo root** (`python model/<file>.py …`).
- Don't modify files under `runs/.../run_<timestamp>/` — those are immutable training artifacts.
- Pull shared constants (image size, ViT model name, predictor dim, etc.) from [`config.toml`](../config.toml) — don't redefine them here.
- Don't change `layers.py` output shapes without re-verifying that `train.py` and `convert.py` still work end-to-end.
- Don't import from `dataset/` inside `convert.py` — ONNX export must be runnable without h5py dependencies.

## Related

- Inputs come from the top-level `data/` folder (`pretrain.h5` for I-JEPA, `train.h5` / `val.h5` for FCOS). See [`dataset/README.md`](../dataset/README.md).
- ONNX outputs are consumed by [`run/inference.py`](../run/inference.py).
- Tuned thresholds live in [`run/inference_thresholds.toml`](../run/inference_thresholds.toml).

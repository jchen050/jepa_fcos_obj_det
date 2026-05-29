#!/usr/bin/env python3
"""
I-JEPA pre-training loop.

Wires `IJEPAModel` (model/models.py) to the `PretrainPatchDataset` +
`MaskGenerator` collator (dataset/pretrain_dataset.py) and trains the
context encoder + predictor against a stop-grad EMA target encoder.

Run from repo root:
  python model/pretrain.py \
    --h5 data/pretrain.h5 \
    --output-dir model \
    --epochs 100 --batch-size 64 --lr 1e-4

Outputs (under `<output-dir>/run_<timestamp>/`):
  - `config.json`       : run hyperparameters
  - `history.json`      : per-epoch loss + LR + EMA momentum
  - `best_model.pth`    : full IJEPAModel checkpoint with lowest train loss
  - `checkpoint_epochN.pth` every 10 epochs
  - `final_model.pth`   : end-of-training full checkpoint
  - `backbone.pth`      : *just* `context_encoder.state_dict()` —
                          the artefact FCOS fine-tuning consumes
"""

from dataset.pretrain_dataset import MaskGenerator, PretrainPatchDataset
from config import (
    IJEPA_MOMENTUM_BASE,
    IJEPA_MOMENTUM_END,
    IJEPA_PREDICTOR_DEPTH,
    IJEPA_PREDICTOR_DIM,
    IJEPA_PREDICTOR_HEADS,
    IJEPA_VIT_MODEL_NAME,
)
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader

# Allow `python model/pretrain.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


try:
    from .logger import setup_logger
    from .models import IJEPAModel
except ImportError:
    from logger import setup_logger
    from models import IJEPAModel


# Hugging Face ViT (`google/vit-base-patch16-*`) was trained with the
# `[0.5] * 3` normalisation; PretrainPatchDataset returns tensors in
# [0, 1], so we normalise to [-1, 1] on-device per batch.
VIT_MEAN = (0.5, 0.5, 0.5)
VIT_STD = (0.5, 0.5, 0.5)


def normalize_for_vit(images: torch.Tensor,
                      mean: torch.Tensor,
                      std:  torch.Tensor) -> torch.Tensor:
    return (images - mean) / std


class _ContiguousMaskCollator:
    """Wraps `MaskGenerator` so the broadcasted index tensors become
    contiguous before the DataLoader's `pin_memory` step. The extra
    allocation is tiny — `(B * N_ctx)` longs — and this is the simplest
    way to keep `pin_memory=True` for `images` (the big tensor that
    actually benefits from pinning)."""

    def __init__(self):
        self._inner = MaskGenerator()

    def __call__(self, batch):
        images, ctx_idx, tgt_idx = self._inner(batch)
        return images, ctx_idx.contiguous(), tgt_idx.contiguous()


def build_scheduler(optimizer: torch.optim.Optimizer,
                    warmup_steps: int,
                    total_steps:  int,
                    warmup_start_factor: float = 1e-3):
    """Linear warmup → cosine annealing to 0.

    Args:
      warmup_steps : number of optimizer steps in the linear phase. The LR
                     ramps from `warmup_start_factor * initial_lr` up to
                     `initial_lr`.
      total_steps  : total optimizer steps across the whole run; the cosine
                     phase runs for `total_steps - warmup_steps` steps.
      warmup_start_factor: floor LR multiplier at step 0. Must be > 0 to
                     avoid a dead first step.

    When `warmup_steps <= 0`, returns plain `CosineAnnealingLR` (no warmup).
    """
    if warmup_steps <= 0:
        return CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))

    cosine_steps = max(total_steps - warmup_steps, 1)
    warmup = LinearLR(
        optimizer,
        start_factor=warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(optimizer, T_max=cosine_steps)
    return SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )


def momentum_at_step(step: int, total_steps: int,
                     base: float, end: float) -> float:
    """Linear EMA momentum schedule from `base` -> `end` over training."""
    if total_steps <= 1:
        return end
    t = min(step, total_steps) / total_steps
    return base + (end - base) * t


def ijepa_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Smooth-L1 between predicted and target patch embeddings.

    Args:
      predictions, targets: (M, B, N_tgt, D)
    Returns:
      scalar loss — mean over (M, B, N_tgt, D).
    """
    return F.smooth_l1_loss(predictions, targets)


def train_one_epoch(
    model: IJEPAModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    mean: torch.Tensor,
    std:  torch.Tensor,
    *,
    step_start: int,
    total_steps: int,
    momentum_base: float,
    momentum_end:  float,
    log_interval: int,
    logger,
):
    model.train()
    losses_sum = 0.0
    num_batches = 0
    step = step_start

    for batch_idx, (images, ctx_idx, tgt_idx) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        ctx_idx = ctx_idx.to(device, non_blocking=True)
        tgt_idx = tgt_idx.to(device, non_blocking=True)
        images_n = normalize_for_vit(images, mean, std)

        with torch.autocast(device_type=device.type, dtype=torch.float16):
            predictions, targets = model(images_n, ctx_idx, tgt_idx)
            loss = ijepa_loss(predictions, targets)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        momentum = momentum_at_step(step, total_steps, momentum_base, momentum_end)
        model.update_target(momentum)

        step += 1
        losses_sum += float(loss.detach())
        num_batches += 1

        if log_interval > 0 and (batch_idx % log_interval == 0):
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"  step {step:>6d}/{total_steps}  "
                f"batch {batch_idx:>4d}/{len(loader)}  "
                f"loss {float(loss.detach()):.4f}  "
                f"lr {lr:.2e}  "
                f"momentum {momentum:.4f}"
            )

    return losses_sum / max(num_batches, 1), step


def pretrain(
    h5_path: str,
    output_dir: str,
    *,
    vit_model_name: str = IJEPA_VIT_MODEL_NAME,
    pretrained_vit:  bool = False,
    predictor_dim:   int = IJEPA_PREDICTOR_DIM,
    predictor_depth: int = IJEPA_PREDICTOR_DEPTH,
    predictor_heads: int = IJEPA_PREDICTOR_HEADS,
    batch_size:    int = 64,
    num_epochs:    int = 100,
    learning_rate: float = 1e-4,
    weight_decay:  float = 0.05,
    warmup_epochs: int = 0,         # 0 = pure cosine; >0 enables linear warmup
    num_workers:   int = 4,
    momentum_base: float = IJEPA_MOMENTUM_BASE,
    momentum_end:  float = IJEPA_MOMENTUM_END,
    log_interval:  int = 50,
    device:        Optional[str] = None,
    seed:          int = 0,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    logger = setup_logger("ijepa_pretrain", log_dir=run_dir)
    logger.info(f"Run dir : {run_dir}")
    logger.info(f"Device  : {device}")
    logger.info(f"H5 file : {h5_path}")

    # Dataset + collator
    dataset = PretrainPatchDataset(h5_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=_ContiguousMaskCollator(),
        drop_last=True,
    )
    logger.info(f"Dataset size: {len(dataset)} patches  -> "
                f"{len(loader)} batches/epoch (batch={batch_size})")

    # Model
    model = IJEPAModel(
        vit_model_name=vit_model_name,
        pretrained=pretrained_vit,
        predictor_dim=predictor_dim,
        predictor_depth=predictor_depth,
        predictor_heads=predictor_heads,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model params: total={total:,}  trainable={trainable:,}")

    # # Optimiser: only the trainable parameters (context encoder + predictor;
    # # target encoder is frozen via requires_grad=False so AdamW skips it).
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.95),
    )
    # optimizer = SGD(
    #   [p for p in model.parameters() if p.requires_grad],
    #   lr=learning_rate, weight_decay=weight_decay,
    # )

    total_steps = len(loader) * num_epochs
    warmup_steps = warmup_epochs * len(loader)
    scheduler = build_scheduler(optimizer, warmup_steps, total_steps)

    # Single GradScaler for the whole run — its adaptive scale state must
    # persist across epochs, so it cannot be created inside train_one_epoch.
    scaler = torch.amp.GradScaler(device.type)

    # Pre-build normalisation tensors on device (avoid per-batch re-allocation)
    mean = torch.tensor(VIT_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(VIT_STD,  device=device).view(1, 3, 1, 1)

    config = {
        "vit_model_name": vit_model_name,
        "pretrained_vit": pretrained_vit,
        "predictor_dim": predictor_dim,
        "predictor_depth": predictor_depth,
        "predictor_heads": predictor_heads,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "warmup_epochs": warmup_epochs,
        "momentum_base": momentum_base,
        "momentum_end": momentum_end,
        "total_steps": total_steps,
        "h5_path": h5_path,
        "device": str(device),
        "seed": seed,
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    history = {
        "epoch_loss": [],
        "lr": [],
        "momentum": [],
        "epoch_time": [],
    }

    best_loss = math.inf
    step = 0

    logger.info(f"Starting I-JEPA pre-training: epochs={num_epochs}  "
                f"steps={total_steps}")
    logger.info("=" * 70)

    for epoch in range(num_epochs):
        epoch_start = time.time()
        avg_loss, step = train_one_epoch(
            model, loader, optimizer, scheduler, scaler, device, mean, std,
            step_start=step, total_steps=total_steps,
            momentum_base=momentum_base, momentum_end=momentum_end,
            log_interval=log_interval, logger=logger,
        )
        epoch_time = time.time() - epoch_start

        lr = scheduler.get_last_lr()[0]
        momentum_now = momentum_at_step(step, total_steps, momentum_base, momentum_end)

        history["epoch_loss"].append(avg_loss)
        history["lr"].append(lr)
        history["momentum"].append(momentum_now)
        history["epoch_time"].append(epoch_time)

        logger.info(
            f"Epoch {epoch+1:3d}/{num_epochs}  "
            f"loss {avg_loss:.4f}  "
            f"lr {lr:.2e}  "
            f"momentum {momentum_now:.4f}  "
            f"time {epoch_time:.1f}s"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_loss,
                "config": config,
            }, os.path.join(run_dir, "best_model.pth"))
            logger.info(f"  -> saved best_model.pth (loss {best_loss:.4f})")

        if (epoch + 1) % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
                "config": config,
            }, os.path.join(run_dir, f"checkpoint_epoch{epoch+1}.pth"))

    logger.info("=" * 70)
    logger.info(f"Training complete. Best loss: {best_loss:.4f}")

    # Final full checkpoint
    torch.save({
        "epoch": num_epochs - 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": avg_loss,
        "config": config,
    }, os.path.join(run_dir, "final_model.pth"))

    # Backbone-only checkpoint — FCOS fine-tuning consumes this.
    torch.save({
        "context_encoder": model.context_encoder.state_dict(),
        "vit_model_name": vit_model_name,
        "embed_dim": model.embed_dim,
        "epoch": num_epochs - 1,
        "loss": avg_loss,
    }, os.path.join(run_dir, "backbone.pth"))
    logger.info("  -> saved backbone.pth (context_encoder weights only)")

    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Results saved to: {run_dir}")
    return model, history, run_dir


def main():
    parser = argparse.ArgumentParser(description="I-JEPA pre-training")
    parser.add_argument("--h5", type=str,
                        default="data/pretrain.h5",
                        help="Path to image HDF5 produced by dataset/convert_to_hdf5.py")
    parser.add_argument("--output-dir", type=str, default="model",
                        help="Parent directory for run_<timestamp>/ folder")
    parser.add_argument("--pretrained-vit", action="store_true",
                        help="Initialise context encoder from HuggingFace weights")
    parser.add_argument("--batch-size",    type=int,   default=64)
    parser.add_argument("--epochs",        type=int,   default=100)
    parser.add_argument("--warmup-epochs", type=int,   default=0,
                        help="Linear-warmup epochs before cosine annealing. "
                             "0 = pure cosine from step 0.")
    parser.add_argument("--lr",            type=float, default=1e-4)
    parser.add_argument("--weight-decay",  type=float, default=0.05)
    parser.add_argument("--num-workers",   type=int,   default=4)
    parser.add_argument("--log-interval",  type=int,   default=50)
    parser.add_argument("--device",        type=str,   default=None)
    parser.add_argument("--seed",          type=int,   default=0)
    args = parser.parse_args()

    # vit_model_name, momentum_*, and predictor_* come from config.toml via
    # config.py — single source of truth, no CLI override.
    pretrain(
        h5_path=args.h5,
        output_dir=args.output_dir,
        pretrained_vit=args.pretrained_vit,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

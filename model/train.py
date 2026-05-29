#!/usr/bin/env python3
"""
FCOS detection training loop for `IJEPAFCOS`.

Wires `IJEPAFCOSTrainDataset` (dataset/ijepafcos_dataset.py — pre-baked
per-cell cls/reg/centerness targets, one-hot cls (C, H, W) and
channel-first ctr (1, H, W)) to the `IJEPAFCOS` detector
(model/models.py) with the `FCOSLoss` defined here (focal + GIoU + BCE).

Run from repo root:
  python model/train.py \
    --train-h5 data/train.h5 \
    --val-h5   data/val.h5 \
    --backbone-pth model/run_<ts>/backbone.pth \
    --epochs 100 --batch-size 16 --lr 1e-4

Outputs (under `<output-dir>/run_<timestamp>/`):
  - `config.json`           : run hyperparameters
  - `history.json`          : per-epoch train + val losses + LR
  - `best_model.pth`        : full IJEPAFCOS checkpoint at lowest val loss
  - `checkpoint_epochN.pth` : every 10 epochs
  - `final_model.pth`       : end-of-training full checkpoint
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

# Allow `python model/train.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import (
    IJEPAFCOS_CONTEXT_OUTPUT_LAYERS,
    IJEPAFCOS_NECK_LAYERS,
    IJEPAFCOS_NUM_CLASSES,
)
from dataset.ijepafcos_dataset import IJEPAFCOSTrainDataset, fcos_collate_fn
try:
    from .logger import setup_logger
    from .models import IJEPAFCOS
    from .pretrain import VIT_MEAN, VIT_STD, build_scheduler, normalize_for_vit
except ImportError:
    from logger import setup_logger
    from models import IJEPAFCOS
    from pretrain import VIT_MEAN, VIT_STD, build_scheduler, normalize_for_vit


# =============================================================================
# Pretrained-weights loader (FCOS checkpoint resume, not I-JEPA backbone)
# =============================================================================

def load_pretrained_weights(model: nn.Module,
                            checkpoint_path: str,
                            device: torch.device) -> None:
    """Best-effort partial weight load from a previous FCOS checkpoint —
    copies any name+shape match. The I-JEPA backbone path goes through
    `IJEPAFCOS(backbone_pth_path=...)` instead."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = ckpt.get('model_state_dict', ckpt)
    loaded = 0
    for name, param in model.named_parameters():
        if name in state_dict and param.shape == state_dict[name].shape:
            param.data.copy_(state_dict[name])
            loaded += 1
    print(f"  Loaded {loaded} parameter tensors from {checkpoint_path}")


# =============================================================================
# Loss components
# =============================================================================

class FocalLoss(nn.Module):
    """Per-pixel focal loss for the multi-label classification head.

    FL(p) = -alpha * (1-p)^gamma * log(p)        for positive cells
    FL(p) = -(1-alpha) * p^gamma * log(1-p)      for negative cells
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
          pred  : (B, C, H, W) logits (pre-sigmoid).
          target: (B, C, H, W) one-hot targets in {0, 1}.

        Returns the *summed* focal loss over every cell. The caller
        (``FCOSLoss``) divides by the number of positive locations — the
        standard FCOS normalisation. Reducing with ``.mean()`` here instead
        would divide by the total cell count (~99.9% of which are easy
        background), shrinking the classification gradient by ~1000x and
        effectively freezing the classification head.
        """
        pred_sigmoid = torch.sigmoid(pred)
        pt = torch.where(target == 1, pred_sigmoid, 1.0 - pred_sigmoid)
        focal_weight = (1.0 - pt) ** self.gamma
        alpha_weight = torch.where(target == 1, self.alpha, 1.0 - self.alpha)
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        return (alpha_weight * focal_weight * bce).sum()


class IoULoss(nn.Module):
    """IoU / GIoU loss for the FCOS regression head, masked to positives."""

    def __init__(self, loss_type: str = 'giou'):
        super().__init__()
        if loss_type not in ('iou', 'giou'):
            raise ValueError(f'unknown loss_type {loss_type!r}')
        self.loss_type = loss_type

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
          pred  : (B, 4, H, W) predicted (l, t, r, b) distances (raw, not log).
          target: (B, 4, H, W) target distances.
          mask  : (B, 1, H, W) bool — True at positive cells.
        """
        mask = mask.squeeze(1).bool()                         # (B, H, W)
        if not mask.any():
            # Zero-loss but keeps the graph alive so backward() doesn't error.
            return pred.sum() * 0.0

        pl = pred[:, 0][mask]
        pt_ = pred[:, 1][mask]
        pr = pred[:, 2][mask]
        pb = pred[:, 3][mask]
        tl = target[:, 0][mask]
        tt = target[:, 1][mask]
        tr = target[:, 2][mask]
        tb = target[:, 3][mask]

        pred_area = (pl + pr) * (pt_ + pb)
        target_area = (tl + tr) * (tt + tb)

        # Intersection: distances meet at the per-side min
        il = torch.min(pl, tl)
        it_ = torch.min(pt_, tt)
        ir = torch.min(pr, tr)
        ib = torch.min(pb,  tb)
        inter_area = (il + ir).clamp(min=0) * (it_ + ib).clamp(min=0)

        union_area = pred_area + target_area - inter_area
        iou = inter_area / (union_area + 1e-6)

        if self.loss_type == 'iou':
            return (1.0 - iou).mean()

        # GIoU: enclosing box uses per-side max
        el = torch.max(pl, tl)
        et_ = torch.max(pt_, tt)
        er = torch.max(pr, tr)
        eb = torch.max(pb,  tb)
        enc_area = (el + er) * (et_ + eb)
        giou = iou - (enc_area - union_area) / (enc_area + 1e-6)
        return (1.0 - giou).mean()


class FCOSLoss(nn.Module):
    """Combined FCOS loss: focal (cls) + GIoU (reg) + BCE (centerness),
    reduced over FPN levels.
    """

    def __init__(self,
                 cls_weight: float = 1.0,
                 reg_weight: float = 1.0,
                 ctr_weight: float = 1.0,
                 focal_alpha: float = 0.25,
                 focal_gamma: float = 2.0):
        super().__init__()
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.ctr_weight = ctr_weight
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.iou_loss = IoULoss(loss_type='giou')

    def forward(self,
                cls_preds:  List[torch.Tensor],
                reg_preds:  List[torch.Tensor],
                ctr_preds:  List[torch.Tensor],
                cls_targets: List[torch.Tensor],
                reg_targets: List[torch.Tensor],
                ctr_targets: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        n_levels = len(cls_preds)
        total_cls = total_reg = total_ctr = 0.0
        num_pos = 0

        for i in range(n_levels):
            total_cls = total_cls + self.focal_loss(cls_preds[i], cls_targets[i])

            # Positive cells: any one-hot target channel is on.
            pos_mask = (cls_targets[i].sum(dim=1, keepdim=True) > 0.5)  # (B, 1, H, W)
            num_pos += int(pos_mask.sum())
            total_reg = total_reg + self.iou_loss(
                reg_preds[i],          # was: torch.exp(reg_preds[i])
                reg_targets[i],
                pos_mask,
            )

            if pos_mask.any():
                m = pos_mask.expand_as(ctr_preds[i])
                total_ctr = total_ctr + F.binary_cross_entropy_with_logits(
                    ctr_preds[i][m], ctr_targets[i][m]
                )
            else:
                # No positives at this level -> contribute a zero-grad zero-loss
                # *tensor* (not a Python 0.0), otherwise `total_ctr` can stay as
                # a float across all levels for batches where every tile is
                # empty, and `losses['ctr'].detach()` later crashes.
                total_ctr = total_ctr + ctr_preds[i].sum() * 0.0

        # Standard FCOS normalisation: classification loss is the summed
        # focal loss over all levels divided by the number of positive
        # locations (clamped to >= 1 so empty batches don't divide by zero).
        # Regression and centerness are already per-positive means, so they
        # are simply averaged across levels.
        total_cls = total_cls / max(num_pos, 1)
        total_reg = total_reg / n_levels
        total_ctr = total_ctr / n_levels
        total = (self.cls_weight * total_cls
                 + self.reg_weight * total_reg
                 + self.ctr_weight * total_ctr)
        return {'total': total, 'cls': total_cls, 'reg': total_reg, 'ctr': total_ctr}


# =============================================================================
# Per-epoch loops
# =============================================================================

def _move_targets(targets: List[torch.Tensor],
                  device: torch.device) -> List[torch.Tensor]:
    return [t.to(device, non_blocking=True) for t in targets]


def train_one_epoch(model:     nn.Module,
                    loader:    DataLoader,
                    criterion: FCOSLoss,
                    optimizer: torch.optim.Optimizer,
                    scheduler,
                    scaler:    torch.amp.GradScaler,
                    device:    torch.device,
                    mean:      torch.Tensor,
                    std:       torch.Tensor,
                    *,
                    log_interval: int,
                    logger,
                    grad_clip:    Optional[float],
                    step_start:   int,
                    total_steps:  int):
    model.train()
    sums = {k: 0.0 for k in ('total', 'cls', 'reg', 'ctr')}
    n = 0
    step = step_start

    for batch_idx, (images, _boxes, _labels, cls_t, reg_t, ctr_t) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        cls_t = _move_targets(cls_t, device)
        reg_t = _move_targets(reg_t, device)
        ctr_t = _move_targets(ctr_t, device)
        images_n = normalize_for_vit(images, mean, std)

        with torch.autocast(device_type=device.type, dtype=torch.float16):
            cls_p, reg_p, ctr_p = model(images_n)
            losses = criterion(cls_p, reg_p, ctr_p, cls_t, reg_t, ctr_t)
        loss = losses['total']

        # Skip the step on a non-finite loss. AMP fp16 + random-init backbones
        # can occasionally produce inf/NaN; without this guard, NaN gradients
        # propagate through scaler/scheduler and corrupt the run.
        if not torch.isfinite(loss):
            logger.warning(
                f"  step {step:>6d}  non-finite loss = {float(loss.detach()):.4f} "
                f"(cls={float(losses['cls'].detach()):.4f} "
                f"reg={float(losses['reg'].detach()):.4f} "
                f"ctr={float(losses['ctr'].detach()):.4f})  -> skipping batch"
            )
            step += 1
            continue

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip
            )
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        step += 1
        n += 1
        for k in sums:
            sums[k] += float(losses[k].detach())

        if log_interval > 0 and (batch_idx % log_interval == 0):
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"  step {step:>6d}/{total_steps}  "
                f"batch {batch_idx:>4d}/{len(loader)}  "
                f"loss {float(loss.detach()):.4f}  "
                f"cls {float(losses['cls'].detach()):.4f} "
                f"reg {float(losses['reg'].detach()):.4f} "
                f"ctr {float(losses['ctr'].detach()):.4f}  "
                f"lr {lr:.2e}"
            )

    return {k: sums[k] / max(n, 1) for k in sums}, step


@torch.no_grad()
def validate(model:     nn.Module,
             loader:    DataLoader,
             criterion: FCOSLoss,
             device:    torch.device,
             mean:      torch.Tensor,
             std:       torch.Tensor) -> Dict[str, float]:
    model.eval()
    sums = {k: 0.0 for k in ('total', 'cls', 'reg', 'ctr')}
    n = 0

    for images, _boxes, _labels, cls_t, reg_t, ctr_t in loader:
        images = images.to(device, non_blocking=True)
        cls_t = _move_targets(cls_t, device)
        reg_t = _move_targets(reg_t, device)
        ctr_t = _move_targets(ctr_t, device)
        images_n = normalize_for_vit(images, mean, std)

        with torch.autocast(device_type=device.type, dtype=torch.float16):
            cls_p, reg_p, ctr_p = model(images_n)
            losses = criterion(cls_p, reg_p, ctr_p, cls_t, reg_t, ctr_t)

        n += 1
        for k in sums:
            sums[k] += float(losses[k].detach())

    return {k: sums[k] / max(n, 1) for k in sums}


# =============================================================================
# Top-level training function
# =============================================================================

def train(
    train_h5_path:        str,
    output_dir:           str,
    *,
    val_h5_path:          Optional[str] = None,
    backbone_pth_path:    Optional[str] = None,
    pretrained:           bool = True,
    context_output_layers: int = IJEPAFCOS_CONTEXT_OUTPUT_LAYERS,
    fcos_neck_layers:      int = IJEPAFCOS_NECK_LAYERS,
    num_classes:           int = IJEPAFCOS_NUM_CLASSES,
    batch_size:            int = 16,
    num_epochs:            int = 100,
    warmup_epochs:         int = 2,
    learning_rate:         float = 1e-4,
    weight_decay:          float = 0.05,
    grad_clip:             Optional[float] = 1.0,
    freeze_backbone_epochs: Optional[int] = None,
    backbone_lr_scale:     float = 0.1,
    num_workers:           int = 4,
    log_interval:          int = 50,
    device:                Optional[str] = None,
    seed:                  int = 0,
):
    """Train an `IJEPAFCOS` detector against pre-baked FCOS targets.

    Two-phase backbone schedule:
      - Epochs `0 .. freeze_backbone_epochs - 1` : ViT context encoder is
        frozen (no grad, eval mode); only the FCOS neck + head are trained.
      - Epoch `freeze_backbone_epochs` and onwards: backbone is unfrozen
        and added to the optimizer with `learning_rate * backbone_lr_scale`
        (kept lower than the head's LR — standard fine-tune recipe).

    Set `freeze_backbone_epochs >= num_epochs` (or pass `None`, which
    resolves to `num_epochs`) to keep the backbone frozen for the entire
    training run.

    Backbone initialisation:
      - `pretrained=True` (default): load I-JEPA weights from
        `backbone_pth_path` (REQUIRED in this mode — no silent fallback).
      - `pretrained=False`: random-init the ViT. `backbone_pth_path` must
        be None.
    """
    # Validate backbone-init args before any expensive setup.
    if pretrained and backbone_pth_path is None:
        raise ValueError(
            "train(pretrained=True) requires backbone_pth_path. "
            "Pass pretrained=False (CLI: --no-pretrained) for random init."
        )
    if (not pretrained) and backbone_pth_path is not None:
        raise ValueError(
            "train(pretrained=False) does not load weights; "
            f"backbone_pth_path={backbone_pth_path!r} would be ignored."
        )

    # Default: backbone stays frozen for the whole run.
    if freeze_backbone_epochs is None:
        freeze_backbone_epochs = num_epochs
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

    logger = setup_logger("ijepafcos_train", log_dir=run_dir)
    logger.info(f"Run dir         : {run_dir}")
    logger.info(f"Device          : {device}")
    logger.info(f"Train H5        : {train_h5_path}")
    logger.info(f"Val H5          : {val_h5_path}")
    if pretrained:
        logger.info(f"Backbone path   : {backbone_pth_path}  (I-JEPA weights)")
    else:
        logger.info(f"Backbone path   : (random init, --no-pretrained)")

    # ── Datasets + loaders ──
    train_ds = IJEPAFCOSTrainDataset(train_h5_path)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
        collate_fn=fcos_collate_fn, drop_last=True,
    )

    val_loader = None
    val_ds = None
    if val_h5_path:
        val_ds = IJEPAFCOSTrainDataset(val_h5_path)
        if val_ds.strides != train_ds.strides:
            raise ValueError(
                f"train/val strides mismatch: {train_ds.strides} vs {val_ds.strides}"
            )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=(device.type == "cuda"),
            collate_fn=fcos_collate_fn, drop_last=False,
        )

    logger.info(f"Train tiles     : {len(train_ds)}  -> "
                f"{len(train_loader)} batches/epoch (batch={batch_size})")
    if val_loader is not None:
        logger.info(f"Val tiles       : {len(val_ds)}  -> "
                    f"{len(val_loader)} batches")
    logger.info(f"Strides         : {train_ds.strides}")
    logger.info(f"Size ranges     : {train_ds.size_ranges}")
    logger.info(f"Num classes     : {train_ds.num_classes}")

    # ── Model ──
    # Always start with the backbone frozen; if the schedule says unfreeze
    # at epoch N (with N < num_epochs), we'll flip it and add the backbone
    # params to the optimizer at that boundary.
    model = IJEPAFCOS(
        backbone_pth_path=backbone_pth_path,
        pretrained=pretrained,
        context_output_layers=context_output_layers,
        fcos_neck_layers=fcos_neck_layers,
        num_classes=num_classes,
        freeze_backbone=True,
    ).to(device)

    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model params    : total={total_p:,}  trainable={trainable_p:,}  "
                f"(backbone frozen)")
    if freeze_backbone_epochs >= num_epochs:
        logger.info(f"Backbone schedule: frozen for all {num_epochs} epochs")
    else:
        logger.info(f"Backbone schedule: frozen for first {freeze_backbone_epochs} "
                    f"epoch(s), then unfrozen at LR {learning_rate * backbone_lr_scale:.2e}")

    # ── Optimiser, scheduler, AMP ──
    # Build TWO param groups upfront (head/neck + backbone) so the scheduler
    # sees a consistent param-group count for the whole run. While the
    # backbone is frozen, `requires_grad=False` zeroes its gradients and
    # AdamW skips updating them — the scheduler still scales the group's LR,
    # but with no gradients flowing, that's harmless. At unfreeze time we
    # only flip `requires_grad` back on; we never call `add_param_group`
    # mid-training (which would desync the scheduler's `base_lrs`).
    backbone_lr_init = learning_rate * backbone_lr_scale
    non_bb_params = [p for n, p in model.named_parameters()
                     if not n.startswith('context_encoder.')]
    bb_params = list(model.context_encoder.parameters())
    optimizer = AdamW(
        [
            {'params': non_bb_params, 'lr': learning_rate,    'weight_decay': weight_decay},
            {'params': bb_params,     'lr': backbone_lr_init, 'weight_decay': weight_decay},
        ],
        betas=(0.9, 0.999),
    )
    total_steps = len(train_loader) * num_epochs
    warmup_steps = warmup_epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler(device.type)

    # Pre-build normalisation tensors on device
    mean = torch.tensor(VIT_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(VIT_STD,  device=device).view(1, 3, 1, 1)

    criterion = FCOSLoss().to(device)

    # ── Persist run config ──
    config = {
        "train_h5_path": train_h5_path,
        "val_h5_path": val_h5_path,
        "backbone_pth_path": backbone_pth_path,
        "pretrained": pretrained,
        "context_output_layers": context_output_layers,
        "fcos_neck_layers": fcos_neck_layers,
        "num_classes": num_classes,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "warmup_epochs": warmup_epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "freeze_backbone_epochs": freeze_backbone_epochs,
        "backbone_lr_scale": backbone_lr_scale,
        "strides": train_ds.strides,
        "size_ranges": train_ds.size_ranges,
        "device": str(device),
        "seed": seed,
        "total_steps": total_steps,
    }
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    history = {
        "train_total": [], "train_cls": [], "train_reg": [], "train_ctr": [],
        "val_total":   [], "val_cls":   [], "val_reg":   [], "val_ctr":   [],
        "lr": [],          "epoch_time": [],
    }

    best_loss = math.inf
    step = 0

    logger.info(f"Starting FCOS training: epochs={num_epochs}  steps={total_steps}")
    logger.info("=" * 70)

    for epoch in range(num_epochs):
        epoch_start = time.time()

        # Two-phase backbone schedule: at epoch == freeze_backbone_epochs we
        # unfreeze the ViT by flipping requires_grad back on. The backbone
        # param group was built into the optimizer upfront, so the scheduler
        # has been scaling its LR (proportionally to `backbone_lr_init`) all
        # along — from this epoch onward, gradients actually flow into it
        # and updates take effect.
        if epoch == freeze_backbone_epochs and freeze_backbone_epochs < num_epochs:
            current_bb_lr = optimizer.param_groups[1]['lr']
            logger.info(f"  -> unfreezing ViT backbone at epoch {epoch+1}; "
                        f"backbone group current LR = {current_bb_lr:.2e}")
            model.set_backbone_frozen(False)
            new_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"     trainable params now: {new_trainable:,}")

        train_losses, step = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, mean, std,
            log_interval=log_interval, logger=logger, grad_clip=grad_clip,
            step_start=step, total_steps=total_steps,
        )

        val_losses = None
        if val_loader is not None:
            val_losses = validate(model, val_loader, criterion, device, mean, std)

        epoch_time = time.time() - epoch_start
        lr = scheduler.get_last_lr()[0]

        history["train_total"].append(train_losses['total'])
        history["train_cls"].append(train_losses['cls'])
        history["train_reg"].append(train_losses['reg'])
        history["train_ctr"].append(train_losses['ctr'])
        if val_losses is not None:
            history["val_total"].append(val_losses['total'])
            history["val_cls"].append(val_losses['cls'])
            history["val_reg"].append(val_losses['reg'])
            history["val_ctr"].append(val_losses['ctr'])
        history["lr"].append(lr)
        history["epoch_time"].append(epoch_time)

        if val_losses is not None:
            msg = (f"Epoch {epoch+1:3d}/{num_epochs}  "
                   f"train {train_losses['total']:.4f} "
                   f"(cls {train_losses['cls']:.4f} reg {train_losses['reg']:.4f} "
                   f"ctr {train_losses['ctr']:.4f})  "
                   f"val {val_losses['total']:.4f} "
                   f"(cls {val_losses['cls']:.4f} reg {val_losses['reg']:.4f} "
                   f"ctr {val_losses['ctr']:.4f})  "
                   f"lr {lr:.2e}  time {epoch_time:.1f}s")
        else:
            msg = (f"Epoch {epoch+1:3d}/{num_epochs}  "
                   f"train {train_losses['total']:.4f} "
                   f"(cls {train_losses['cls']:.4f} reg {train_losses['reg']:.4f} "
                   f"ctr {train_losses['ctr']:.4f})  "
                   f"lr {lr:.2e}  time {epoch_time:.1f}s")
        logger.info(msg)

        # "best" prefers val loss; falls back to train loss when no val split.
        cmp_loss = val_losses['total'] if val_losses is not None else train_losses['total']
        if cmp_loss < best_loss:
            best_loss = cmp_loss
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
                "loss": cmp_loss,
                "config": config,
            }, os.path.join(run_dir, f"checkpoint_epoch{epoch+1}.pth"))

    logger.info("=" * 70)
    logger.info(f"Training complete. Best loss: {best_loss:.4f}")

    torch.save({
        "epoch": num_epochs - 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": cmp_loss,
        "config": config,
    }, os.path.join(run_dir, "final_model.pth"))

    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"Results saved to: {run_dir}")
    return model, history, run_dir


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="FCOS training (IJEPAFCOS)")
    parser.add_argument("--train-h5",      type=str, required=True,
                        help="Path to training HDF5 from "
                             "dataset/ijepafcos_dataset.py --mode hdf5")
    parser.add_argument("--val-h5",        type=str, default=None,
                        help="Optional validation HDF5; if omitted, val is skipped")
    parser.add_argument("--output-dir",    type=str, default="model",
                        help="Parent directory for run_<timestamp>/ folder")
    parser.add_argument("--backbone-pth",  type=str, default=None,
                        help="Path to a backbone.pth from model/pretrain.py. "
                             "Required unless --no-pretrained is set.")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="Random-init the ViT instead of loading I-JEPA "
                             "weights. Mutually exclusive with --backbone-pth. "
                             "Use this for a from-scratch baseline.")
    parser.add_argument("--batch-size",    type=int,   default=16)
    parser.add_argument("--epochs",        type=int,   default=100)
    parser.add_argument("--warmup-epochs", type=int,   default=2)
    parser.add_argument("--lr",            type=float, default=1e-4)
    parser.add_argument("--weight-decay",  type=float, default=0.05)
    parser.add_argument("--grad-clip",     type=float, default=1.0,
                        help="Max grad norm for clipping; pass <=0 to disable")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=None,
                        help="Keep the ViT backbone frozen for the first N "
                             "epochs (head-only warmup), then unfreeze. "
                             "Default = total epochs (frozen for the entire "
                             "run). Set to 0 to fine-tune end-to-end from "
                             "step 1.")
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1,
                        help="When the backbone unfreezes, its LR is "
                             "<scale> * --lr. Default 0.1 (10x lower than the "
                             "head). Ignored if backbone stays frozen.")
    parser.add_argument("--num-workers",   type=int,   default=3)
    parser.add_argument("--log-interval",  type=int,   default=50)
    parser.add_argument("--device",        type=str,   default=None)
    parser.add_argument("--seed",          type=int,   default=0)
    args = parser.parse_args()

    grad_clip = args.grad_clip if args.grad_clip > 0 else None

    # context_output_layers / fcos_neck_layers / num_classes come from
    # config.toml [ijepafcos] via config.py — single source of truth.
    train(
        train_h5_path=args.train_h5,
        output_dir=args.output_dir,
        val_h5_path=args.val_h5,
        backbone_pth_path=args.backbone_pth,
        pretrained=not args.no_pretrained,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=grad_clip,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        backbone_lr_scale=args.backbone_lr_scale,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

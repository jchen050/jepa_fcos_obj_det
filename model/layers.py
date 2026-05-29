"""
Building blocks for the FCOS detector and the I-JEPA pre-training pipeline.

Conventions:
  * This file holds *components only* — no assembled, training-ready models.
  * Assembled models (`IJEPAModel`) live in `model/models.py`.
"""

import copy
import math
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FCOSHead(nn.Module):
    """
    FCOS prediction head applied to each FPN level.
    Contains three parallel branches: classification, regression, and centerness.
    """

    def __init__(self, in_channels: int, num_classes: int, num_convs: int = 4):
        super().__init__()
        self.num_classes = num_classes

        # Shared convolutions for classification branch
        cls_convs = []
        for _ in range(num_convs):
            cls_convs.append(nn.Conv2d(in_channels, in_channels, 1))
            cls_convs.append(nn.GroupNorm(32, in_channels))
            cls_convs.append(nn.ReLU(inplace=True))
        self.cls_tower = nn.Sequential(*cls_convs)

        # Shared convolutions for regression branch
        reg_convs = []
        for _ in range(num_convs):
            reg_convs.append(nn.Conv2d(in_channels, in_channels, 1))
            reg_convs.append(nn.GroupNorm(32, in_channels))
            reg_convs.append(nn.ReLU(inplace=True))
        self.reg_tower = nn.Sequential(*reg_convs)

        # === THE THREE PREDICTION HEADS ===

        # 1. Classification head: predicts class probabilities per location
        self.cls_head = nn.Conv2d(in_channels, num_classes, 1)

        # Focal-loss prior bias: initialise the classifier so each location's
        # foreground probability starts at ~0.01. The dense FCOS grid is
        # ~99.9% background; without this prior the background term of the
        # focal loss is enormous at init and swamps the few positive cells.
        prior_prob = 0.01
        nn.init.constant_(self.cls_head.bias,
                          -math.log((1.0 - prior_prob) / prior_prob))

        # 2. Regression head: predicts (left, top, right, bottom) distances.
        # The output activation must (a) guarantee non-negative distances and
        # (b) keep gradient flowing for negative pre-activations, otherwise
        # the head gets stuck predicting all-zero degenerate boxes (GIoU ≈ 0,
        # loss ≡ 1.0 per positive cell, which we hit empirically with plain
        # `ReLU`). `softplus` is the AMP-fp16-safe choice: smooth gradient
        # everywhere AND bounded growth so it can't overflow fp16.
        # (FCOS paper uses `exp` instead — equivalent in spirit but can
        # overflow under autocast for conv outputs > ~11.)
        self.reg_head = nn.Conv2d(in_channels, 4, 1)

        # 3. Centerness head: predicts how close location is to object center
        self.centerness_head = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x: torch.Tensor):
        """
        Args:
          x: Feature map from one FPN level, shape (B, C, H, W)
        Returns:
          cls_logits: (B, num_classes, H, W) - class predictions per location
          reg_preds: (B, 4, H, W) - box regression (l, t, r, b) per location
          centerness: (B, 1, H, W) - centerness score per location
        """
        # Pass through respective towers
        cls_features = self.cls_tower(x)
        reg_features = self.reg_tower(x)

        # Apply the three heads
        cls_logits = self.cls_head(cls_features)                         # (B, num_classes, H, W)
        # (B, 4, H, W) — always >= 0
        reg_preds = F.softplus(self.reg_head(reg_features))
        centerness = self.centerness_head(reg_features)                  # (B, 1, H, W)

        return cls_logits, reg_preds, centerness


class ViTNeck(nn.Module):
    """Reshape ViT patch tokens to a 2D grid, then apply serial 2× deconv
    upsampling, returning the feature map after each upsample as a separate
    pyramid level.

    Caveat: this produces a fine-resolution-only pyramid (e.g. 14→28→56),
    good for small objects but not for large ones. See note at the end of
    the review for the multi-scale alternative.
    """

    def __init__(self, in_channels: int, num_layers: int, out_channels: int = 384):
        super().__init__()
        self._out_channels = out_channels

        layers = []
        for _ in range(num_layers):
            # kernel=2, stride=2 doubles spatial size each layer
            layers.append(nn.ConvTranspose2d(in_channels, out_channels,
                                             kernel_size=2, stride=2))
            layers.append(nn.Conv2d(out_channels, out_channels,
                                             kernel_size=3, stride=1, padding=1))
            layers.append(nn.GroupNorm(32, out_channels))
            layers.append(nn.ReLU())
            in_channels = out_channels
        self.up_proj_layers = nn.ModuleList(layers)

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x: torch.Tensor):
        """
        Args:
          x: (B, N, D) patch tokens (CLS already dropped). N must be a
             perfect square.
        Returns:
          List of (B, out_channels, H_i, W_i) feature maps, one per
          ConvTranspose2d layer (each ×2 finer than the previous).
        """
        B, N, D = x.shape
        h = int(math.sqrt(N))
        assert h * h == N, f"N={N} is not a perfect square"
        x = x.transpose(1, 2).reshape(B, D, h, h)   # (B, D, h, h)

        outputs = []
        for layer in self.up_proj_layers:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                outputs.append(x)
        return outputs


# =============================================================================
# I-JEPA building blocks
# =============================================================================


class LinearPredictor(nn.Module):
    """Per-token linear projection back to `embed_dim`. Ablation baseline only.

    A linear head can't move information across tokens, so it cannot solve
    I-JEPA's "predict embeddings at *different* spatial positions" task. Use
    `TransformerPredictor` for real pre-training; this class exists so you
    can verify the rest of the pipeline produces a trivially-degenerate
    encoder when the predictor is too weak.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.head = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(tokens)


class TransformerPredictor(nn.Module):
    """I-JEPA predictor: shallow transformer that maps context-token
    embeddings (at known patch positions) to target-token embeddings (at
    *other* patch positions).

    At each forward call:
      1. Project context tokens into the predictor's narrower hidden dim,
         add a learned positional embedding looked up by patch index.
      2. For each of the M target blocks, build a slot of mask tokens at
         the target patch positions, also with positional embeddings.
      3. Run the small transformer over [context | target_block] and read
         out only the target slots.
      4. Project back to the encoder's `embed_dim`.

    The per-block loop is intentional — each target block is predicted
    *independently from the same context*, mirroring the original I-JEPA
    implementation. Vectorising across `M` is a later optimisation.
    """

    def __init__(self,
                 embed_dim: int,
                 num_patches: int,
                 predictor_dim: int = 384,
                 depth: int = 4,
                 num_heads: int = 6,
                 mlp_ratio: float = 4.0):
        super().__init__()
        self.predictor_dim = predictor_dim

        self.in_proj = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, predictor_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed,  std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=predictor_dim,
            nhead=num_heads,
            dim_feedforward=int(predictor_dim * mlp_ratio),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(predictor_dim)
        self.out_proj = nn.Linear(predictor_dim, embed_dim)

    def _pos_at(self, indices: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Look up positional embeddings at integer patch indices.

        Args:
          indices: (B, K) long, values in [0, num_patches).
        Returns:
          (B, K, predictor_dim).
        """
        P = self.predictor_dim
        pos = self.pos_embed.expand(batch_size, -1, -1)             # (B, N, P)
        return pos.gather(1, indices.unsqueeze(-1).expand(-1, -1, P))

    def forward(self,
                context_tokens: torch.Tensor,
                context_indices: torch.Tensor,
                target_indices: torch.Tensor) -> torch.Tensor:
        """
        Args:
          context_tokens : (B, N_ctx, embed_dim) patch embeddings from the
                           context encoder, gathered at `context_indices`.
          context_indices: (B, N_ctx)            long, patch-grid indices.
          target_indices : (M, B, N_tgt)         long, patch-grid indices to predict.
        Returns:
          (M, B, N_tgt, embed_dim) predicted patch embeddings.
        """
        B, N_ctx, _ = context_tokens.shape
        M, _, N_tgt = target_indices.shape
        P = self.predictor_dim

        # 1. Project + position-embed context
        ctx = self.in_proj(context_tokens) + self._pos_at(context_indices, B)

        # 2. Predict each target block independently
        outputs = []
        for m in range(M):
            tgt = self.mask_token.expand(B, N_tgt, P) \
                + self._pos_at(target_indices[m], B)

            # 3. Run transformer over [ctx | tgt] and read out target slots
            x = torch.cat([ctx, tgt], dim=1)                # (B, N_ctx + N_tgt, P)
            x = self.norm(self.blocks(x))
            tgt_out = x[:, N_ctx:, :]                       # (B, N_tgt, P)

            # 4. Project back to encoder embed dim
            outputs.append(self.out_proj(tgt_out))          # (B, N_tgt, embed_dim)

        return torch.stack(outputs, dim=0)                # (M, B, N_tgt, embed_dim)


class TargetEncoder(nn.Module):
    """EMA copy of a source encoder for I-JEPA pre-training.

    Wraps a deep copy of the source encoder, freezes its gradients, and
    exposes an `update(source_encoder, momentum)` method that performs
    the EMA step on parameters and floating-point buffers.

    The wrapped encoder is permanently in eval mode — `IJEPAModel.train()`
    must not flip dropout back on inside the EMA copy, otherwise the
    stop-grad targets would be noisy.
    """

    def __init__(self, source_encoder: nn.Module):
        super().__init__()
        self.encoder = copy.deepcopy(source_encoder)
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    @torch.no_grad()
    def update(self, source_encoder: nn.Module, momentum: float) -> None:
        for tgt_p, src_p in zip(self.encoder.parameters(),
                                source_encoder.parameters()):
            tgt_p.data.mul_(momentum).add_(src_p.data, alpha=1.0 - momentum)
        for tgt_b, src_b in zip(self.encoder.buffers(),
                                source_encoder.buffers()):
            if tgt_b.dtype.is_floating_point:
                tgt_b.data.mul_(momentum).add_(src_b.data, alpha=1.0 - momentum)
            else:
                tgt_b.data.copy_(src_b.data)

    def train(self, mode: bool = True):
        # Lock to eval regardless of parent .train() calls.
        return super().train(False)

    def forward(self, *args, **kwargs):
        with torch.no_grad():
            return self.encoder(*args, **kwargs)



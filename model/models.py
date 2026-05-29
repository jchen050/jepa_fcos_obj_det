"""
Assembled, training-ready models.

  * `IJEPAModel`— I-JEPA pre-training assembly: HuggingFace ViT context
                  encoder, EMA `TargetEncoder`, transformer predictor.

Building blocks live in `model/layers.py`. Don't put `nn.Module`
sub-components here; this file is for the things `train.py`,
`convert.py`, and the eventual `pretrain.py` import.
"""

from config import IJEPA_VIT_MODEL_NAME, NUM_PATCHES
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import ViTConfig, ViTModel

# Allow `python model/models.py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


try:
    from .layers import (FCOSHead, ViTNeck,
                         TargetEncoder, TransformerPredictor)
except ImportError:
    from layers import (FCOSHead, ViTNeck,
                        TargetEncoder, TransformerPredictor)


# =============================================================================
# I-JEPA pre-training assembly
# =============================================================================


class IJEPAModel(nn.Module):
    """I-JEPA pre-training model.

    Composes:
      - `context_encoder`: a HuggingFace `ViTModel` (the trainable backbone
         that survives into FCOS fine-tuning).
      - `target_encoder` : a frozen, EMA-updated `TargetEncoder` wrapping
         a deep copy of the context encoder.
      - `predictor`      : a `TransformerPredictor` that maps context-token
         embeddings to target-token embeddings at separately-supplied
         target patch positions.

    Forward returns `(predictions, targets)` aligned shape-wise so an L2
    loss can be applied directly.

    V1 simplification: the context encoder runs over the full image and
    the model gathers context tokens after the fact. The original I-JEPA
    paper masks attention so the context encoder only sees visible
    patches. The current path is leak-free (the predictor only ever sees
    `ctx_tokens` at `context_indices`) but wastes compute proportional to
    `(N - N_ctx) / N`. Optimising this is left for a future commit.
    """

    def __init__(self,
                 vit_model_name: str = "google/vit-base-patch16-224-in21k",
                 pretrained: bool = True,
                 predictor_dim: int = 384,
                 predictor_depth: int = 4,
                 predictor_heads: int = 6,
                 predictor_mlp_ratio: float = 4.0):
        super().__init__()

        if pretrained:
            self.context_encoder = ViTModel.from_pretrained(
                vit_model_name, add_pooling_layer=False
            )
        else:
            cfg = ViTConfig.from_pretrained(vit_model_name)
            self.context_encoder = ViTModel(cfg, add_pooling_layer=False)

        self.embed_dim = self.context_encoder.config.hidden_size
        self.num_patches = NUM_PATCHES * NUM_PATCHES

        self.target_encoder = TargetEncoder(self.context_encoder)

        self.predictor = TransformerPredictor(
            embed_dim=self.embed_dim,
            num_patches=self.num_patches,
            predictor_dim=predictor_dim,
            depth=predictor_depth,
            num_heads=predictor_heads,
            mlp_ratio=predictor_mlp_ratio,
        )

    def _encode_patches(self, encoder: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """Run a ViT, drop the CLS token, return (B, N, D) patch tokens."""
        out = encoder(pixel_values=images).last_hidden_state    # (B, 1+N, D)
        return out[:, 1:, :]

    def _gather(self, tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Gather along the patch dimension. tokens: (B, N, D); indices: (B, K)."""
        D = tokens.shape[-1]
        return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, D))

    def forward(self,
                images: torch.Tensor,
                context_indices: torch.Tensor,
                target_indices: torch.Tensor):
        """
        Args:
          images          : (B, 3, H, W) input images.
          context_indices : (B, N_ctx)         long, patch indices to keep for context.
          target_indices  : (M, B, N_tgt)      long, patch indices to predict.
        Returns:
          predictions : (M, B, N_tgt, embed_dim)
          targets     : (M, B, N_tgt, embed_dim) — `requires_grad == False`.
        """
        B = images.shape[0]
        M = target_indices.shape[0]
        D = self.embed_dim

        # Context branch (gradient flows here)
        ctx_full = self._encode_patches(self.context_encoder, images)   # (B, N, D)
        ctx_tokens = self._gather(ctx_full, context_indices)            # (B, N_ctx, D)

        predictions = self.predictor(
            context_tokens=ctx_tokens,
            context_indices=context_indices,
            target_indices=target_indices,
        )                                                               # (M, B, N_tgt, D)

        # Target branch (stop-grad)
        with torch.no_grad():
            tgt_full = self._encode_patches(self.target_encoder.encoder, images)  # (B, N, D)
            # Per-block gather: (M, B, N_tgt) -> (M, B, N_tgt, D)
            targets = torch.stack(
                [self._gather(tgt_full, target_indices[m]) for m in range(M)], dim=0
            )

        return predictions, targets

    def update_target(self, momentum: float) -> None:
        """EMA update: target = m * target + (1 - m) * context."""
        self.target_encoder.update(self.context_encoder, momentum)


class IJEPAFCOS(nn.Module):
    """FCOS detector built on a ViT context encoder.

    Two construction modes:

    - `pretrained=True` (default): load I-JEPA-pretrained weights from
      `backbone_pth_path` (a `.pth` produced by `model/pretrain.py`,
      *not* a HuggingFace directory — `from_pretrained` does not
      understand the torch checkpoint format). `backbone_pth_path` is
      REQUIRED in this mode. The receiver builds `ViTModel` with
      `add_pooling_layer=False` to match what pretrain.py saved against;
      the strict load asserts the keys line up.

    - `pretrained=False`: random-init the ViT from the architecture
      described by `IJEPA_VIT_MODEL_NAME`. No weights are loaded from
      anywhere. `backbone_pth_path` must be None in this mode —
      requesting both is a user-error and raises.
    """

    def __init__(self,
                 context_output_layers: int,
                 fcos_neck_layers: int,
                 num_classes: int,
                 backbone_pth_path: Optional[str] = None,
                 pretrained: bool = True,
                 freeze_backbone: bool = True,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)

        if pretrained:
            if backbone_pth_path is None:
                raise ValueError(
                    "IJEPAFCOS(pretrained=True) requires backbone_pth_path. "
                    "Pass pretrained=False if you want random initialisation."
                )
            ckpt = torch.load(backbone_pth_path,
                              map_location="cpu", weights_only=False)
            cfg = ViTConfig.from_pretrained(ckpt['config']["vit_model_name"])
            self.context_encoder = ViTModel(cfg, add_pooling_layer=False)
            # strict=True — the pretrain side and this side both build the
            # ViT with `add_pooling_layer=False`, so keys must match exactly.
            # If they don't, that's a real bug worth surfacing immediately.
            filtered_dict = {k.replace('context_encoder.', ''): v for k,
                             v in ckpt['model_state_dict'].items() if 'context_encoder' in k}
            self.context_encoder.load_state_dict(
                filtered_dict, strict=True
            )
        else:
            if backbone_pth_path is not None:
                raise ValueError(
                    "IJEPAFCOS(pretrained=False) does not load weights; "
                    f"backbone_pth_path={backbone_pth_path!r} would be ignored. "
                    "Pass pretrained=True to load it, or drop the path."
                )
            cfg = ViTConfig.from_pretrained(IJEPA_VIT_MODEL_NAME)
            self.context_encoder = ViTModel(cfg, add_pooling_layer=False)

        self.embed_dim = cfg.hidden_size

        self.fcos_neck = ViTNeck(context_output_layers, fcos_neck_layers)
        self.fcos_head = FCOSHead(self.fcos_neck.out_channels, num_classes)

        # Backbone freeze state. Default is frozen; the training loop can
        # call `set_backbone_frozen(False)` to unfreeze for end-to-end
        # fine-tuning (typically after a head-only warmup phase).
        self._backbone_frozen = False
        self.set_backbone_frozen(freeze_backbone)

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Toggle backbone trainability.

        When `frozen=True`:
          - every `context_encoder` parameter has `requires_grad=False` (so
            the optimizer's `if p.requires_grad` filter excludes them and
            backward doesn't accumulate gradients into them);
          - the encoder is locked into eval mode so dropout / training-only
            layer behaviour stays off across `model.train()` calls.

        When `frozen=False`:
          - parameters' `requires_grad` flips back to True;
          - the encoder's train/eval mode follows the outer module's mode.
        """
        self._backbone_frozen = frozen
        for p in self.context_encoder.parameters():
            p.requires_grad_(not frozen)
        if frozen:
            self.context_encoder.eval()
        else:
            # Match the outer module's current mode (was `self.training`).
            self.context_encoder.train(self.training)

    def train(self, mode: bool = True):
        """Override so a frozen backbone stays in eval mode regardless of
        `model.train()` calls from the training loop."""
        super().train(mode)
        if self._backbone_frozen:
            self.context_encoder.eval()
        return self

    def forward(self, images: torch.Tensor):
        """
        Args:
          images: (B, 3, H, W) input images, already ImageNet-normalised
                  (the pretrain loop uses [0.5]·3 mean/std — match that).
        Returns:
          all_cls : list of (B, num_classes, Hi, Wi) per pyramid level
          all_reg : list of (B, 4, Hi, Wi)           per pyramid level
          all_ctr : list of (B, 1, Hi, Wi)           per pyramid level

        The three-list contract is what `FCOSLoss` (model/train.py) and
        the ONNX wrapper (model/convert.py) consume.
        """
        out = self.context_encoder(pixel_values=images).last_hidden_state  # (B, 1+N, D)
        tokens = out[:, 1:, :]                                              # drop CLS → (B, N, D)
        levels = self.fcos_neck(tokens)                                     # list[(B, C, Hi, Wi)]

        all_cls, all_reg, all_ctr = [], [], []
        for feat in levels:
            cls, reg, ctr = self.fcos_head(feat)
            all_cls.append(cls)
            all_reg.append(reg)
            all_ctr.append(ctr)
        return all_cls, all_reg, all_ctr


# =============================================================================
# Smoke test for the FCOS model
# =============================================================================


def test_ijepafcos(device):
    model = IJEPAFCOS(
        backbone_pth_path=REPO_ROOT / r'runs/pretrain/run_20260426_210740/best_model.pth',
        context_output_layers=768,   # ViT-B hidden size
        fcos_neck_layers=3,
        num_classes=10).to(device)   # VisDrone-DET benchmark
    x = torch.randn(2, 3, 224, 224).to(device)
    all_cls, all_reg, all_ctr = model(x)
    print("levels:", len(all_cls))
    for i, (c, r, ct) in enumerate(zip(all_cls, all_reg, all_ctr)):
        print(f"  L{i}: cls {tuple(c.shape)}  reg {tuple(r.shape)}  ctr {tuple(ct.shape)}")


def main():
    device = 'cuda'
    test_ijepafcos(device)


if __name__ == "__main__":
    main()

"""
Smoke test for the I-JEPA pre-training assembly.

Run from repo root:
  python model/test_vit_predictor.py

Exercises:
  - `IJEPAModel(pretrained=False)` end-to-end with synthetic context /
    target index tensors that mimic the layout produced by the
    `MaskGenerator` collator in `dataset/pretrain_dataset.py`.
  - Standalone shape checks for `LinearPredictor` and the I-JEPA
    `TransformerPredictor`.
  - EMA correctness for `TargetEncoder.update`.
"""

from model.models import IJEPAModel
from model.layers import LinearPredictor, TransformerPredictor, TargetEncoder
from config import IMG_SIZE, NUM_PATCHES, NUM_TARGET_BLOCKS
import sys
from pathlib import Path

import torch

# Allow running as `python model/test_vit_predictor.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def _fmt(n: int) -> str:
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= scale:
            return f"{n / scale:.2f}{unit}"
    return str(n)


def _sample_disjoint_indices(batch_size: int,
                             total_patches: int,
                             n_ctx: int,
                             n_tgt: int,
                             num_target_blocks: int):
    """Replicate the MaskGenerator output layout: shared indices across the
    batch, context disjoint from the union of target blocks."""
    perm = torch.randperm(total_patches)
    ctx_flat = perm[:n_ctx]
    tgt_flat = perm[n_ctx:n_ctx + num_target_blocks * n_tgt]

    context_indices = ctx_flat.unsqueeze(0).expand(batch_size, -1).contiguous()
    target_indices = tgt_flat.view(num_target_blocks, n_tgt) \
        .unsqueeze(1).expand(-1, batch_size, -1) \
        .contiguous()
    return context_indices, target_indices


def predictor_shape_tests(device: str) -> None:
    print("=" * 70)
    print("Predictor standalone shape tests")
    print("=" * 70)

    embed_dim = 64
    num_patches = NUM_PATCHES * NUM_PATCHES
    B, N_ctx, N_tgt = 2, 32, 8
    M = NUM_TARGET_BLOCKS

    context_tokens = torch.randn(B, N_ctx, embed_dim, device=device)
    context_indices, target_indices = _sample_disjoint_indices(
        B, num_patches, N_ctx, N_tgt, M
    )
    context_indices = context_indices.to(device)
    target_indices = target_indices.to(device)

    lin = LinearPredictor(embed_dim).to(device)
    lin_out = lin(context_tokens)
    assert lin_out.shape == (B, N_ctx, embed_dim), \
        f"LinearPredictor output {tuple(lin_out.shape)}"
    print(f"  LinearPredictor(embed={embed_dim}): "
          f"in {tuple(context_tokens.shape)} -> out {tuple(lin_out.shape)}")

    trf = TransformerPredictor(
        embed_dim=embed_dim, num_patches=num_patches,
        predictor_dim=128, depth=2, num_heads=4,
    ).to(device)
    trf_out = trf(context_tokens, context_indices, target_indices)
    assert trf_out.shape == (M, B, N_tgt, embed_dim), \
        f"TransformerPredictor output {tuple(trf_out.shape)}"
    print(f"  TransformerPredictor: -> out {tuple(trf_out.shape)} "
          f"(M={M}, N_tgt={N_tgt})")
    print()


def ijepa_smoke_test(device: str) -> None:
    print("=" * 70)
    print("IJEPAModel smoke test (pretrained=False)")
    print("=" * 70)

    model = IJEPAModel(pretrained=False).to(device)

    # Every parameter in the EMA target encoder must be frozen.
    assert all(not p.requires_grad for p in model.target_encoder.parameters()), \
        "TargetEncoder parameters must not require grad"

    h, w = IMG_SIZE
    B, N_ctx, N_tgt = 2, 50, 12
    total_patches = NUM_PATCHES * NUM_PATCHES
    M = NUM_TARGET_BLOCKS

    images = torch.randn(B, 3, h, w, device=device)
    context_indices, target_indices = _sample_disjoint_indices(
        B, total_patches, N_ctx, N_tgt, M
    )
    context_indices = context_indices.to(device)
    target_indices = target_indices.to(device)

    model.train()
    preds, targets = model(images, context_indices, target_indices)

    assert preds.shape == (M, B, N_tgt, model.embed_dim), \
        f"predictions shape {tuple(preds.shape)}"
    assert targets.shape == preds.shape, \
        f"targets shape {tuple(targets.shape)}"
    assert targets.requires_grad is False, "targets must be stop-grad"

    # EMA correctness: snapshot a target weight, perturb the matching
    # context-encoder weight by a known delta, run update, check the
    # target moved by ~(1 - momentum) * delta.
    src_param = next(model.context_encoder.parameters())
    tgt_param = next(model.target_encoder.encoder.parameters())
    with torch.no_grad():
        tgt_before = tgt_param.detach().clone()
        delta = torch.ones_like(src_param)
        src_param.add_(delta)

    momentum = 0.99
    model.update_target(momentum)

    with torch.no_grad():
        tgt_after = tgt_param.detach()
        expected = momentum * tgt_before + (1.0 - momentum) * (tgt_before + delta)
        assert torch.allclose(tgt_after, expected, atol=1e-6), \
            "EMA update did not move target by (1 - momentum) * delta"

    total = _count_params(model)
    ctx = _count_params(model.context_encoder)
    tgt = _count_params(model.target_encoder)
    pred = _count_params(model.predictor)

    print(f"  Image input        : {tuple(images.shape)}")
    print(f"  Context indices    : {tuple(context_indices.shape)}")
    print(f"  Target indices     : {tuple(target_indices.shape)}")
    print(f"  Predictions        : {tuple(preds.shape)}")
    print(f"  Targets            : {tuple(targets.shape)}  "
          f"(requires_grad={targets.requires_grad})")
    print(f"  Context encoder    : {ctx:>12,} ({_fmt(ctx)})")
    print(f"  Target encoder EMA : {tgt:>12,} ({_fmt(tgt)})  [frozen]")
    print(f"  Predictor          : {pred:>12,} ({_fmt(pred)})")
    print(f"  Total              : {total:>12,} ({_fmt(total)})")
    print(f"  EMA update         : OK (momentum={momentum})")
    print()


def view_architecture():
    model = IJEPAModel(pretrained=False)

    print("=" * 80)
    print("IJEPAModel architecture")
    print("=" * 80)
    print(model)

    print("\n" + "=" * 80)
    print(f"{'Parameter':<60}{'Shape':<25}{'#':>12}")
    print("=" * 80)
    total = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        print(f"{name:<60}{str(tuple(p.shape)):<25}{n:>12,}")
    print("-" * 80)
    print(f"{'Total':<85}{total:>12,}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    view_architecture()
    # print(f"Device: {device}\n")
    # predictor_shape_tests(device)
    # ijepa_smoke_test(device)


if __name__ == "__main__":
    main()

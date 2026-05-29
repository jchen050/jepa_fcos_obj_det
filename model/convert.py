#!/usr/bin/env python3
"""
Export the `IJEPAFCOS` detector (model/models.py) to ONNX.

`IJEPAFCOS` = HuggingFace ViT context encoder + `ViTNeck` + `FCOSHead`.
Checkpoints from `model/train.py` carry 'model_state_dict' and a 'config'
dict (with `context_output_layers`, `fcos_neck_layers`, `num_classes`,
`strides`). The forward pass returns three lists of tensors; this script
wraps the model so ONNX sees a flat tuple of outputs (one tensor per
pyramid level per branch).

The ViT context encoder has fixed 224x224 positional embeddings, so the
trace input is locked to 3-channel 224x224 RGB and only the batch dim may
be made dynamic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

try:
    import onnx
except ImportError:
    onnx = None  # optional verification

# Allow `python model/convert.py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from .models import IJEPAFCOS
except ImportError:
    from models import IJEPAFCOS

from config import (
    IJEPAFCOS_CONTEXT_OUTPUT_LAYERS,
    IJEPAFCOS_NECK_LAYERS,
    IJEPAFCOS_NUM_CLASSES,
)

# Fallback feature-map strides relative to the 224 px tile, matching
# `IJEPAFCOS` with `fcos_neck_layers=3` (14x14 ViT grid -> 28 -> 56 -> 112,
# image-space strides 8 / 4 / 2). Only used when the checkpoint config
# carries no `strides` entry.
DEFAULT_STRIDES: List[int] = [8, 4, 2]


class FCOSOnnxWrapper(nn.Module):
    """Flatten list outputs into a tuple so torch.onnx.export can trace the graph."""

    def __init__(self, inner: IJEPAFCOS):
        super().__init__()
        self.inner = inner
        # Strides aren't a model attribute on IJEPAFCOS; build_model_from_checkpoint
        # resolves them from the checkpoint config and sets this.
        self.strides: List[int] = list(DEFAULT_STRIDES)

    def forward(self, images: torch.Tensor):
        cls_list, reg_list, ctr_list = self.inner(images)
        return tuple(cls_list) + tuple(reg_list) + tuple(ctr_list)


def _default_model_kwargs() -> Dict:
    """IJEPAFCOS constructor knobs, defaulted from config.toml via config.py."""
    return {
        'context_output_layers': IJEPAFCOS_CONTEXT_OUTPUT_LAYERS,
        'fcos_neck_layers': IJEPAFCOS_NECK_LAYERS,
        'num_classes': IJEPAFCOS_NUM_CLASSES,
    }


def _output_names(strides: Sequence[int]) -> List[str]:
    names: List[str] = []
    for s in strides:
        names.append(f'cls_s{s}')
    for s in strides:
        names.append(f'reg_s{s}')
    for s in strides:
        names.append(f'ctr_s{s}')
    return names


def build_model_from_checkpoint(
    checkpoint_path: str,
    model_kwargs_override: Dict | None,
    device: str = 'cpu',
) -> FCOSOnnxWrapper:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = ckpt.get('model_state_dict', ckpt)
    config = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}

    kwargs = _default_model_kwargs()
    for k in kwargs:
        if k in config:
            kwargs[k] = config[k]
    if model_kwargs_override:
        kwargs.update(model_kwargs_override)

    # pretrained=False random-inits the ViT (no I-JEPA backbone.pth needed);
    # the load_state_dict below overwrites every weight from the full FCOS
    # checkpoint. freeze_backbone is irrelevant for export (model runs eval).
    model = IJEPAFCOS(
        backbone_pth_path=None,
        pretrained=False,
        freeze_backbone=False,
        **kwargs,
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(
            f'  load_state_dict missing keys ({len(missing)}): '
            f'{missing[:5]}{"..." if len(missing) > 5 else ""}')
    if unexpected:
        print(
            f'  load_state_dict unexpected keys ({len(unexpected)}): '
            f'{unexpected[:5]}{"..." if len(unexpected) > 5 else ""}')

    wrapper = FCOSOnnxWrapper(model)
    wrapper.strides = [int(s) for s in config.get('strides', DEFAULT_STRIDES)]
    return wrapper


def export_to_onnx(
    wrapped: FCOSOnnxWrapper,
    output_path: str,
    input_shape: Tuple[int, int, int],
    opset_version: int,
    dynamic_batch: bool,
    verify: bool,
    device: str = 'cpu',
) -> None:
    channels, height, width = input_shape
    dummy = torch.randn(1, channels, height, width, device=device)

    strides = wrapped.strides
    out_names = _output_names(strides)

    dynamic_axes = {}
    if dynamic_batch:
        dynamic_axes['images'] = {0: 'batch_size'}

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapped,
        dummy,
        output_path,
        input_names=['images'],
        output_names=out_names,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes if dynamic_axes else None,
    )

    print(f'Wrote ONNX: {output_path}')
    print(f'  Inputs:  images  (N, {channels}, {height}, {width})')
    print(f'  Outputs ({len(out_names)}): {", ".join(out_names)}')

    if verify and onnx is not None:
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print('  onnx.checker: OK')
    elif verify and onnx is None:
        print('  (install onnx package to run verification)')


def main():
    parser = argparse.ArgumentParser(description='Export PyTorch IJEPAFCOS model to ONNX')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to .pth checkpoint')
    parser.add_argument('--output', type=str, default=None,
                        help='Output .onnx path. Default: next to checkpoint. '
                             'Convention: write to the top-level onnx_model/ '
                             'folder, e.g. --output onnx_model/<run>.onnx')
    parser.add_argument('--channels', type=int, default=3,
                        help='Input image channels (ViT expects 3-channel RGB)')
    parser.add_argument('--height', type=int, default=224,
                        help='Input height (ViT is fixed at 224x224)')
    parser.add_argument('--width', type=int, default=224,
                        help='Input width (ViT is fixed at 224x224)')
    parser.add_argument('--opset', type=int, default=17,
                        help='ONNX opset version (>=17: the ViT uses '
                             'LayerNormalization, an opset-17 op)')
    parser.add_argument('--dynamic-batch', action='store_true',
                        help='Export with dynamic batch dim')
    parser.add_argument('--no-verify', action='store_true', help='Skip onnx.checker')
    parser.add_argument(
        '--model-kwargs-json',
        type=str,
        default=None,
        help='Optional JSON object overriding IJEPAFCOS kwargs '
             '(context_output_layers, fcos_neck_layers, num_classes) '
             'if the checkpoint has no config',
    )
    parser.add_argument('--device', type=str, default='cpu', help='Device to use')
    args = parser.parse_args()

    input_shape = (args.channels, args.height, args.width)
    override = None
    if args.model_kwargs_json:
        with open(args.model_kwargs_json, 'r') as f:
            override = json.load(f)

    print(f'Loading checkpoint: {args.checkpoint}')
    wrapped = build_model_from_checkpoint(args.checkpoint, override, device=args.device)
    wrapped.to(args.device)
    wrapped.eval()

    out_path = args.output
    if out_path is None:
        out_path = str(Path(args.checkpoint).with_suffix('.onnx'))

    export_to_onnx(
        wrapped,
        out_path,
        input_shape,
        opset_version=args.opset,
        dynamic_batch=args.dynamic_batch,
        verify=not args.no_verify,
        device=args.device,
    )


if __name__ == '__main__':
    main()

"""
results.py — plot training curves from a run's `history.json`.

Each training run (FCOS or I-JEPA pre-training) writes a `history.json` into
its `runs/.../run_<timestamp>/` directory. This script reads that file,
auto-detects which kind of run it is, and renders the per-epoch curves to
PNG files.

Usage
-----
  # Plot one run; PNGs land in <run_dir>/plots/
  python utils/results.py runs/fcos_non_jepa/run_20260514_113405

  # Send the plots somewhere else
  python utils/results.py runs/pretrain/run_20260426_210740 --out figures/

  # Point straight at a history.json instead of its directory
  python utils/results.py runs/fcos_full_train/run_20260503_232853/history.json

The run kind is detected from the keys present in `history.json`:
  - FCOS training : train_total / train_cls / train_reg / train_ctr (+ val_*)
  - I-JEPA pretrain: epoch_loss / momentum
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Union

import matplotlib
matplotlib.use('Agg')          # headless: no display needed to save PNGs


def load_history(path: str) -> Dict[str, List]:
    """Return the parsed `history.json`, accepting a file or its directory.

      Parameters
      ----------
      path : str
        Either a `history.json` file or a run directory that contains one.
    """

    if os.path.isdir(path):
        path = os.path.join(path, 'history.json')
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No history.json found at: {path}")

    with open(path, 'r') as f:
        return json.load(f)


def detect_kind(history: Dict[str, List]) -> str:
    """Return 'fcos' or 'pretrain' based on the keys in `history`."""

    if 'train_total' in history:
        return 'fcos'
    if 'epoch_loss' in history:
        return 'pretrain'
    raise ValueError(
        "Unrecognised history.json — expected FCOS keys (train_total, ...) "
        "or pre-training keys (epoch_loss, ...).")


def _save(fig: plt.Figure, out_dir: str, name: str, dpi: int) -> str:
    """Write `fig` to `out_dir/name.png` and return the path."""

    out_path = os.path.join(out_dir, f'{name}.png')
    fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_fcos(runs_dicts: Dict[str, Dict[str, Union[str, List[float]]]],
              out_dir: str, dpi: int = 150) -> List[str]:
    """Render FCOS training curves; return the list of written PNG paths."""

    written = []
    fig, ax = plt.subplots(figsize=(12, 7.5))
    for run_name, run_info in runs_dicts.items():
        history = run_info['history']
        epochs = range(1, len(history['train_total']) + 1)
        has_val = bool(history.get('val_total'))

        # 1) Total loss — train vs. val.
        ax.plot(epochs, history['train_total'],
                label=f'{run_name}_train', color=run_info['train_colour'])
        if has_val:
            ax.plot(epochs, history['val_total'],
                    label=f'{run_name}_val', color=run_info['val_colour'])

    ax.set(xlabel='Epoch', ylabel='Total loss', title='FCOS total loss')
    ax.grid(True, alpha=0.3)
    ax.legend()
    written.append(_save(fig, out_dir, 'total_loss', dpi))

    # 2) Loss components — cls / reg / ctr, each train vs. val.
    components = [('cls', 'Classification'),
                  ('reg', 'Regression (IoU)'),
                  ('ctr', 'Centerness')]
    fig, axes = plt.subplots(1, 3, figsize=(32, 9))
    for run_name, run_info in runs_dicts.items():
        history = run_info['history']
        for ax, (key, title) in zip(axes, components):
            ax.plot(epochs, history[f'train_{key}'],
                    label=f'{run_name}_train', color=run_info['train_colour'])
            if history.get(f'val_{key}'):
                ax.plot(epochs, history[f'val_{key}'],
                        label=f'{run_name}_val', color=run_info['val_colour'])

    ax.set(xlabel='Epoch', ylabel='Loss', title=title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.suptitle('FCOS loss components', fontsize=13)
    written.append(_save(fig, out_dir, 'fcos_loss_components', dpi))

    # 3) Learning rate schedule.
    fig, ax = plt.subplots(figsize=(8, 5))
    for run_name, run_info in runs_dicts.items():
        history = run_info['history']
        if history.get('lr'):
            ax.plot(epochs, history['lr'], color='tab:green')
        break
    ax.set(xlabel='Epoch', ylabel='Learning rate',
           title='Learning rate schedule')
    ax.grid(True, alpha=0.3)
    written.append(_save(fig, out_dir, 'fcos_learning_rate', dpi))

    # # 4) Per-epoch wall-clock time.
    # if history.get('epoch_time'):
    #   fig, ax = plt.subplots(figsize=(8, 5))
    #   ax.plot(epochs, history['epoch_time'], color='tab:red')
    #   ax.set(xlabel='Epoch', ylabel='Seconds', title='Epoch wall-clock time')
    #   ax.grid(True, alpha=0.3)
    #   written.append(_save(fig, out_dir, 'fcos_epoch_time', dpi))

    return written


def plot_pretrain(history: Dict[str, List], out_dir: str,
                  dpi: int = 150) -> List[str]:
    """Render I-JEPA pre-training curves; return written PNG paths."""

    epochs = range(1, len(history['epoch_loss']) + 1)
    written = []

    # 1) Pre-training loss (L2 between predicted and target embeddings).
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history['epoch_loss'], color='blue')
    ax.set(xlabel='Epoch', ylabel='L2 loss', title='I-JEPA pre-training loss')
    ax.grid(True, alpha=0.3)
    written.append(_save(fig, out_dir, 'pretrain_loss', dpi))

    # 2) Learning rate schedule.
    if history.get('lr'):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history['lr'], color='green')
        ax.set(xlabel='Epoch', ylabel='Learning rate',
               title='Learning rate schedule')
        ax.grid(True, alpha=0.3)
        written.append(_save(fig, out_dir, 'pretrain_learning_rate', dpi))

    # 3) EMA momentum schedule for the target encoder.
    if history.get('momentum'):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history['momentum'], color='purple')
        ax.set(xlabel='Epoch', ylabel='Momentum',
               title='EMA target-encoder momentum')
        ax.grid(True, alpha=0.3)
        written.append(_save(fig, out_dir, 'pretrain_momentum', dpi))

    # 4) Per-epoch wall-clock time.
    if history.get('epoch_time'):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, history['epoch_time'], color='red')
        ax.set(xlabel='Epoch', ylabel='Seconds', title='Epoch wall-clock time')
        ax.grid(True, alpha=0.3)
        written.append(_save(fig, out_dir, 'pretrain_epoch_time', dpi))

    return written


def main() -> None:
    root_folder = Path(__file__).resolve().parent.parent
    output_folder = os.path.join(str(root_folder), 'charts')
    fcos_full_train = os.path.join(root_folder, 'runs', 'fcos_full_train', 'run_20260518_175548')
    fcos_backbone_freeze = os.path.join(
        root_folder, 'runs', 'fcos_backbone_full_freeze', 'run_20260521_215030')
    fcos_non_jepa = os.path.join(root_folder, 'runs', 'fcos_non_jepa', 'run_20260524_133014')

    runs_dicts = {
        'fcos_full_train': {
            'path': fcos_full_train,
            'train_colour': 'bisque', 'val_colour': 'darkorange'},
        'fcos_backbone_freeze': {
            'path': fcos_backbone_freeze,
            'train_colour': 'royalblue', 'val_colour': 'blue'},
        'fcos_non_jepa': {
            'path': fcos_non_jepa,
            'train_colour': 'springgreen', 'val_colour': 'green'},
    }

    for run_name, run_info in runs_dicts.items():
        run_path = run_info['path']
        runs_dicts[run_name]['history'] = load_history(run_path)

    written = plot_fcos(runs_dicts, output_folder)

    jepa_pretrain = os.path.join(root_folder, 'runs', 'pretrain', 'run_20260426_210740')
    jepa_pretrain_history = load_history(jepa_pretrain)
    written.extend(plot_pretrain(jepa_pretrain_history, output_folder))

    for fp in written:
        print(f'Wrote {fp} graph')


if __name__ == '__main__':
    main()

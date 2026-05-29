"""
FCOS detection dataset for the I-JEPA-pretrained ViT.

Build (once, per VisDrone split):
  python dataset/ijepafcos_dataset.py --mode hdf5 \
    --images_folder /path/to/VisDrone2019-DET-train/images \
    --anno_folder   /path/to/VisDrone2019-DET-train/annotations \
    --output        data/train.h5 \
    --strides 8 4

Smoke-test the reader/collator on a synthetic fixture:
  python dataset/ijepafcos_dataset.py --mode test

Pipeline:
  1. For each VisDrone (image, annotation) pair, tile the image into
     224×224 non-overlapping crops (matching the I-JEPA pretrain
     distribution).
  2. For each tile, take the original boxes, drop ignore-class /
     score-0 entries, clip survivors to the tile, drop boxes whose
     remaining area falls below `--drop-thr`, re-index 1..10 → 0..9
     (cat 0 "ignored" and cat 11 "others" are dropped — VisDrone-DET
     benchmark convention).
  3. Compute per-cell FCOS targets (cls / reg `l,t,r,b` / centerness)
     at every stride in `--strides`. Pre-baking moves the per-step
     target-generation cost out of the training loop. The dataset is
     therefore coupled to the stride configuration — rebuild the HDF5
     if you change `IJEPAFCOS`'s `fcos_neck_layers`.
  4. Persist `[patches, boxes, labels, n_boxes, cls_s{s}, reg_s{s},
     ctr_s{s} for s in strides]` to HDF5.
  5. `IJEPAFCOSPatchDataset` reads the HDF5 lazily (h5py handles aren't
     picklable, so we open in the worker, not in `__init__`). Items are
     `(image, boxes, labels, cls_list, reg_list, ctr_list)` where
     each `*_list` has one entry per stride.
  6. `fcos_collate_fn` stacks images and per-stride targets across the
     batch, keeps boxes/labels as variable-length lists.
"""

from dataset.pretrain_dataset import extract_images
from config import ANNO_CLASSES, IMG_SIZE
import argparse
import os
import sys
from glob import glob
from pathlib import Path
from typing import List, Tuple

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Class re-indexing: VisDrone cat 1..10 → FCOS class 0..9.
# Cat 0 ("ignored") and cat 11 ("others") are dropped at build time —
# this matches the official VisDrone-DET benchmark, which evaluates on
# the 10 named classes only. "others" is a heterogeneous catch-all that
# adds noise to the loss without contributing usable signal.
RETAINED_CLASS_NAMES: List[str] = [
    ANNO_CLASSES[i] for i in range(1, len(ANNO_CLASSES) - 1)
]

# Default feature-map strides relative to the 224 px tile. Matches
# `IJEPAFCOS` with `fcos_neck_layers=3` (a 14×14 ViT grid → 28×28 → 56×56
# → 112×112, image-space strides 8 / 4 / 2). Override per build via
# `--strides`.
DEFAULT_STRIDES: List[int] = [8, 4, 2]

# Default per-level box-size ranges (max(box_w, box_h) bounds, in tile-px).
# A box is assigned to a level iff `lo < max_side <= hi`. Coverage is
# `[0, +inf)` so no boxes are dropped at any size:
#   stride 8  -> large objects (cars, trucks, buses, large motors)
#   stride 4  -> medium (small cars, motors, tricycles, larger pedestrians)
#   stride 2  -> small (pedestrians, people, distant tiny objects)
DEFAULT_SIZE_RANGES: List[Tuple[float, float]] = [
    (32.0, float('inf')),   # L0 stride 8
    (16.0, 32.0),           # L1 stride 4
    (0.0,  16.0),           # L2 stride 2
]


# =============================================================================
# Annotation parsing
# =============================================================================


def parse_visdrone_annotation(path: str) -> List[Tuple[int, int, int, int, int]]:
    """Parse one VisDrone .txt annotation file.

    VisDrone schema (per line, comma-separated):
      left, top, w, h, score, cat, trunc, occ

    Returns:
      List of (x1, y1, x2, y2, fcos_class_id) where fcos_class_id is the
      re-indexed 0..9 label (VisDrone cat 1..10 minus 1). Skipped:
        - `score == 0` (annotation-noise / "don't care" regions),
        - `cat == 0`  ("ignored" class — same role),
        - `cat == 11` ("others" catch-all — VisDrone-DET convention),
        - non-positive width or height (degenerate).
    """
    boxes: List[Tuple[int, int, int, int, int]] = []
    with open(path, 'r') as f:
        for raw in f:
            line = raw.strip().rstrip(',')
            if not line:
                continue
            parts = line.split(',')
            if len(parts) < 8:
                continue
            left, top, w, h, score, cat = (int(p) for p in parts[:6])
            # Drop ignore-region (score=0), "ignored" class (cat=0), and
            # "others" catch-all (cat=11). VisDrone-DET benchmark convention.
            if score == 0 or cat == 0 or cat == len(ANNO_CLASSES) - 1:
                continue
            if w <= 0 or h <= 0:
                continue
            boxes.append((left, top, left + w, top + h, cat - 1))
    return boxes


# =============================================================================
# Per-tile box transformation
# =============================================================================


def boxes_for_tile(boxes: List[Tuple[int, int, int, int, int]],
                   tile_y: int, tile_x: int,
                   tile_size: int,
                   drop_thr: float
                   ) -> List[Tuple[float, float, float, float, int]]:
    """Clip boxes to a single tile and discard those with too little area
    remaining. Returned coords are tile-local (origin at tile top-left).

    Args:
      boxes     : list of `(x1, y1, x2, y2, class_id)` in image coords.
      tile_y    : top edge of the tile in image coords.
      tile_x    : left edge of the tile in image coords.
      tile_size : tile side length in pixels (square tiles).
      drop_thr  : minimum (clipped_area / original_area) to keep a box.

    Returns:
      List of `(x1, y1, x2, y2, class_id)` in tile-local pixel coords.
    """
    ty1, tx1 = tile_y, tile_x
    ty2, tx2 = tile_y + tile_size, tile_x + tile_size
    out = []
    for x1, y1, x2, y2, cls in boxes:
        cx1 = max(x1, tx1)
        cy1 = max(y1, ty1)
        cx2 = min(x2, tx2)
        cy2 = min(y2, ty2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        orig_area = (x2 - x1) * (y2 - y1)
        new_area = (cx2 - cx1) * (cy2 - cy1)
        if orig_area <= 0 or (new_area / orig_area) < drop_thr:
            continue
        out.append((float(cx1 - tx1), float(cy1 - ty1),
                    float(cx2 - tx1), float(cy2 - ty1),
                    int(cls)))
    return out


# =============================================================================
# FCOS per-cell target generator
# =============================================================================


def compute_fcos_targets(boxes: np.ndarray,
                         labels: np.ndarray,
                         tile_size: int,
                         strides: List[int],
                         size_ranges: List[Tuple[float, float]] = None
                         ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compute per-cell FCOS targets at each stride level.

    Assignment rules:
      - **Box → level** (FCOS paper §3.2). For each level, only boxes whose
        `max(box_w, box_h)` falls in that level's `(lo, hi]` range are
        assigned to it. A box assigned to one level produces no positive
        cells at any other level. If `size_ranges is None`, every level
        claims every box (legacy behaviour, no filter).
      - **Cell → box** (FCOS paper §3.1). Within a single level: cells
        whose center lies inside no surviving GT box are NEGATIVE
        (`cls = -1`, `reg = 0`, `ctr = 0`); cells inside one are POSITIVE
        for that box; cells inside multiple are assigned to the
        smallest-area one.

    Args:
      boxes       : (n, 4) float — `(x1, y1, x2, y2)` tile-local px.
      labels      : (n,)   int   — class id per box.
      tile_size   : square tile side length in pixels.
      strides     : list of feature-map strides relative to the tile.
      size_ranges : optional list of `(lo, hi)` per stride, same order as
                    `strides`. A box is kept on a level iff
                    `lo < max(box_w, box_h) <= hi`. Default: `(0, +inf)`
                    per level (no filter).

    Returns:
      List with one `(cls, reg, ctr)` per stride:
        cls : (H_s, W_s)        int16   — class id, `-1` = negative.
        reg : (4, H_s, W_s)     float16 — `(l, t, r, b)`; zero on negatives.
        ctr : (H_s, W_s)        float16 — centerness in [0, 1]; zero on neg.
      where `H_s = W_s = tile_size // s`.
    """
    if size_ranges is None:
        size_ranges = [(0.0, float('inf'))] * len(strides)
    if len(size_ranges) != len(strides):
        raise ValueError(
            f'size_ranges length {len(size_ranges)} != strides length {len(strides)}'
        )

    n = int(boxes.shape[0])

    # Pre-compute per-box max-side and area once for all levels.
    if n > 0:
        box_w = boxes[:, 2] - boxes[:, 0]
        box_h = boxes[:, 3] - boxes[:, 1]
        max_sides = np.maximum(box_w, box_h)
        areas = box_w * box_h
    else:
        max_sides = np.empty(0)
        areas = np.empty(0)

    out: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for s, (lo, hi) in zip(strides, size_ranges):
        H = W = tile_size // s
        cls = np.full((H, W), -1, dtype=np.int16)
        reg = np.zeros((4, H, W), dtype=np.float16)
        ctr = np.zeros((H,    W), dtype=np.float16)

        # Filter boxes for this level by max-side range.
        if n > 0:
            keep = (max_sides > lo) & (max_sides <= hi)
            level_idx = np.where(keep)[0]
        else:
            level_idx = np.empty(0, dtype=np.int64)

        if level_idx.size == 0:
            out.append((cls, reg, ctr))
            continue

        # Smaller-area boxes win for ambiguous cells: process small first so
        # the don't-overwrite rule below preserves their assignment.
        level_order = level_idx[np.argsort(areas[level_idx], kind='stable')]

        # Cell centers in image (i.e. tile-local) coords.
        coords = (np.arange(H, dtype=np.float32) + 0.5) * s    # (H,)
        yy, xx = np.meshgrid(coords, coords, indexing='ij')    # (H, W) each

        for idx in level_order:
            x1, y1, x2, y2 = boxes[idx]
            cls_id = int(labels[idx])

            # Cells whose center lies inside this box (closed interval).
            inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            # Smaller-area boxes were processed earlier; don't overwrite them.
            mask = inside & (cls == -1)
            if not mask.any():
                continue

            left = xx - x1
            t = yy - y1
            r = x2 - xx
            b = y2 - yy

            cls[mask] = cls_id
            reg[0][mask] = left[mask]
            reg[1][mask] = t[mask]
            reg[2][mask] = r[mask]
            reg[3][mask] = b[mask]

            # Centerness = sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b)).
            # The product is computed over the whole (H, W) grid but only used
            # at `mask` cells; cells outside the box have negative l/t/r/b and
            # would push the product negative, so clip before sqrt to avoid a
            # spurious "invalid value in sqrt" warning.
            lr_min = np.minimum(left, r)
            lr_max = np.maximum(np.maximum(left, r), 1e-6)
            tb_min = np.minimum(t, b)
            tb_max = np.maximum(np.maximum(t, b), 1e-6)
            product = np.maximum((lr_min / lr_max) * (tb_min / tb_max), 0.0)
            ctr[mask] = np.sqrt(product)[mask]

        out.append((cls, reg, ctr))
    return out


# =============================================================================
# HDF5 builder
# =============================================================================


def generate_fcos_hdf5(images_folder: str,
                       anno_folder: str,
                       output_path: str,
                       max_boxes_per_tile: int = 200,
                       drop_thr: float = 0.3,
                       drop_empty: bool = False,
                       strides: List[int] = None,
                       size_ranges: List[Tuple[float, float]] = None) -> None:
    """Build the FCOS-detection HDF5 from a VisDrone split.

    Walks every .jpg in `images_folder`, finds the matching .txt under
    `anno_folder`, tiles the image into 224×224 non-overlapping crops via
    `extract_images`, transforms boxes per tile via `boxes_for_tile`,
    computes per-cell FCOS targets at each stride via
    `compute_fcos_targets` (with per-level box-size filter from
    `size_ranges`), and appends `(tile, boxes, labels, n_boxes,
    cls_s{s}, reg_s{s}, ctr_s{s} for s in strides)` rows to `output_path`.
    """
    if strides is None:
        strides = list(DEFAULT_STRIDES)
    strides = [int(s) for s in strides]

    if size_ranges is None:
        size_ranges = list(DEFAULT_SIZE_RANGES)
    size_ranges = [(float(lo), float(hi)) for lo, hi in size_ranges]
    if len(size_ranges) != len(strides):
        raise ValueError(
            f'size_ranges length {len(size_ranges)} != strides length {len(strides)}'
        )

    img_paths = sorted(glob(os.path.join(images_folder, '*.jpg')))
    if not img_paths:
        raise FileNotFoundError(f'No .jpg images found in {images_folder}')
    print(f'Found {len(img_paths)} source images in {images_folder}')

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ts = IMG_SIZE[0]
    K = max_boxes_per_tile
    num_classes = len(RETAINED_CLASS_NAMES)

    for s in strides:
        if ts % s != 0:
            raise ValueError(f'tile_size={ts} is not divisible by stride {s}')

    with h5py.File(output_path, 'w') as h5:
        patches_dset = h5.create_dataset(
            'patches',
            shape=(0, ts, ts, 3),
            maxshape=(None, ts, ts, 3),
            dtype=np.uint8,
            chunks=(1, ts, ts, 3),
        )
        boxes_dset = h5.create_dataset(
            'boxes',
            shape=(0, K, 4),
            maxshape=(None, K, 4),
            dtype=np.float32,
            chunks=(1, K, 4),
        )
        labels_dset = h5.create_dataset(
            'labels',
            shape=(0, K),
            maxshape=(None, K),
            dtype=np.int32,
            chunks=(1, K),
        )
        n_boxes_dset = h5.create_dataset(
            'n_boxes',
            shape=(0,),
            maxshape=(None,),
            dtype=np.int32,
        )

        # Per-stride target datasets (cls / reg / ctr).
        cls_dsets = {}
        reg_dsets = {}
        ctr_dsets = {}
        for s in strides:
            H = W = ts // s
            cls_dsets[s] = h5.create_dataset(
                f'cls_s{s}',
                shape=(0, H, W),
                maxshape=(None, H, W),
                dtype=np.int16,
                chunks=(1, H, W),
            )
            reg_dsets[s] = h5.create_dataset(
                f'reg_s{s}',
                shape=(0, 4, H, W),
                maxshape=(None, 4, H, W),
                dtype=np.float16,
                chunks=(1, 4, H, W),
            )
            ctr_dsets[s] = h5.create_dataset(
                f'ctr_s{s}',
                shape=(0, H, W),
                maxshape=(None, H, W),
                dtype=np.float16,
                chunks=(1, H, W),
            )

        # Provenance / interpretation metadata so a reader can recover the
        # build-time decisions without consulting external code.
        patches_dset.attrs['layout'] = 'NHWC_RGB_uint8'
        boxes_dset.attrs['format'] = 'x1y1x2y2_pixel_coords_in_tile'
        labels_dset.attrs['classes'] = RETAINED_CLASS_NAMES
        labels_dset.attrs['unused_value'] = -1
        h5.attrs['drop_thr'] = drop_thr
        h5.attrs['drop_empty'] = drop_empty
        h5.attrs['tile_size'] = ts
        h5.attrs['max_boxes_per_tile'] = K
        h5.attrs['strides'] = strides
        h5.attrs['num_classes'] = num_classes
        # `size_ranges` flat for HDF5 storage (h5py prefers a regular ndarray
        # over a list of tuples). Reshape to (N, 2) on read.
        h5.attrs['size_ranges'] = np.asarray(size_ranges, dtype=np.float32)

        total = 0
        n_skipped_empty = 0
        n_no_annotation = 0
        n_truncated_boxes = 0
        n_unreadable_images = 0

        for i, img_path in enumerate(img_paths):
            img = cv2.imread(img_path)
            if img is None:
                n_unreadable_images += 1
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Find matching annotation file
            anno_name = os.path.splitext(os.path.basename(img_path))[0] + '.txt'
            anno_path = os.path.join(anno_folder, anno_name)
            if not os.path.exists(anno_path):
                n_no_annotation += 1
                continue
            image_boxes = parse_visdrone_annotation(anno_path)

            # Non-overlapping tiles + their (y, x) origins (reuses pretrain pipeline)
            tiles, coords = extract_images(img_rgb, patch_size=IMG_SIZE)

            for tile, (ty, tx) in zip(tiles, coords):
                tile_boxes = boxes_for_tile(image_boxes, ty, tx, ts, drop_thr)

                if drop_empty and len(tile_boxes) == 0:
                    n_skipped_empty += 1
                    continue

                # Truncate if a tile somehow exceeds the per-tile cap
                if len(tile_boxes) > K:
                    n_truncated_boxes += len(tile_boxes) - K
                    tile_boxes = tile_boxes[:K]

                # Pad to fixed K (so HDF5 chunks have static shape)
                n = len(tile_boxes)
                padded_boxes = np.zeros((K, 4), dtype=np.float32)
                padded_labels = np.full(K, -1, dtype=np.int32)
                if n:
                    arr = np.asarray(tile_boxes, dtype=np.float32)  # (n, 5)
                    padded_boxes[:n] = arr[:, :4]
                    padded_labels[:n] = arr[:, 4].astype(np.int32)
                    tile_targets = compute_fcos_targets(
                        arr[:, :4], arr[:, 4].astype(np.int64),
                        ts, strides, size_ranges,
                    )
                else:
                    tile_targets = compute_fcos_targets(
                        np.zeros((0, 4), dtype=np.float32),
                        np.zeros((0,),    dtype=np.int64),
                        ts, strides, size_ranges,
                    )

                new_total = total + 1
                patches_dset.resize(new_total, axis=0)
                boxes_dset.resize(new_total, axis=0)
                labels_dset.resize(new_total, axis=0)
                n_boxes_dset.resize(new_total, axis=0)
                for s in strides:
                    cls_dsets[s].resize(new_total, axis=0)
                    reg_dsets[s].resize(new_total, axis=0)
                    ctr_dsets[s].resize(new_total, axis=0)

                patches_dset[total] = tile
                boxes_dset[total] = padded_boxes
                labels_dset[total] = padded_labels
                n_boxes_dset[total] = n
                for s, (cls_t, reg_t, ctr_t) in zip(strides, tile_targets):
                    cls_dsets[s][total] = cls_t
                    reg_dsets[s][total] = reg_t
                    ctr_dsets[s][total] = ctr_t

                total = new_total

            if (i + 1) % 50 == 0:
                print(f'  [{i + 1:>5}/{len(img_paths)}]  '
                      f'tiles written so far: {total}')

        h5.attrs['total_tiles'] = total
        h5.attrs['skipped_empty'] = n_skipped_empty
        h5.attrs['images_no_annotation'] = n_no_annotation
        h5.attrs['truncated_boxes'] = n_truncated_boxes
        h5.attrs['unreadable_images'] = n_unreadable_images

    print(f'\nDone. Wrote {total} tiles of {ts}x{ts} to {output_path}')
    if n_skipped_empty:
        print(f'  Skipped {n_skipped_empty} empty tiles (--drop-empty was set)')
    if n_no_annotation:
        print(f'  Skipped {n_no_annotation} images with no matching annotation file')
    if n_truncated_boxes:
        print(f'  Truncated {n_truncated_boxes} boxes (per-tile cap = {K})')
    if n_unreadable_images:
        print(f'  Skipped {n_unreadable_images} unreadable images')


# =============================================================================
# Dataset + collator
# =============================================================================


class IJEPAFCOSPatchDataset(Dataset):
    """Lazy h5py reader for the FCOS detection HDF5.

    Items are returned as `(image, boxes, labels, cls_list, reg_list, ctr_list)`:

      image     : float32 (3, 224, 224) in [0, 1]    — apply ViT normalisation
                                                       in the training loop.
      boxes     : float32 (n, 4)                      — `(x1, y1, x2, y2)` in
                                                       tile-local pixel coords.
                                                       Kept for visualisation /
                                                       debugging; the loss reads
                                                       the pre-baked targets.
      labels    : int64   (n,)                        — class id 0..9.
      cls_list  : list of int64 tensors, one per stride: (H_s, W_s);
                  `-1` = negative cell.
      reg_list  : list of float32 tensors, one per stride: (4, H_s, W_s);
                  `(l, t, r, b)` distances; zero on negatives.
      ctr_list  : list of float32 tensors, one per stride: (H_s, W_s);
                  centerness in [0, 1]; zero on negatives.

    `n` is variable per item, so a custom collate (`fcos_collate_fn`) is
    required when wrapping with `DataLoader`. Per-stride targets have
    fixed shapes within a build, so the collate stacks them into batched
    tensors.

    The HDF5 file is opened lazily on the first `__getitem__` call so each
    worker process gets its own h5py handle. Opening in `__init__` would
    silently break `num_workers > 0` (h5py handles aren't picklable).
    """

    def __init__(self,
                 h5_path: str,
                 patches_key: str = 'patches',
                 boxes_key:   str = 'boxes',
                 labels_key:  str = 'labels',
                 n_boxes_key: str = 'n_boxes'):
        self.h5_path = h5_path
        self.patches_key = patches_key
        self.boxes_key = boxes_key
        self.labels_key = labels_key
        self.n_boxes_key = n_boxes_key

        self._h5 = None
        self._patches = None
        self._boxes = None
        self._labels = None
        self._n_boxes = None
        self._cls_dsets: List = []
        self._reg_dsets: List = []
        self._ctr_dsets: List = []

        # Read length + class / stride metadata once without retaining the handle.
        with h5py.File(h5_path, 'r') as f:
            self._length = f[patches_key].shape[0]
            classes_attr = f[labels_key].attrs.get('classes', None)
            if classes_attr is None:
                self.classes = list(RETAINED_CLASS_NAMES)
            else:
                self.classes = [
                    c.decode('utf-8') if isinstance(c, bytes) else str(c)
                    for c in classes_attr
                ]
            strides_attr = f.attrs.get('strides', None)
            if strides_attr is None:
                raise KeyError(
                    f'{h5_path} has no `strides` attr; rebuild with the current '
                    f'ijepafcos_dataset.py to bake per-stride FCOS targets.'
                )
            self.strides = [int(s) for s in strides_attr]
            self.num_classes = int(f.attrs.get('num_classes', len(self.classes)))

            size_ranges_attr = f.attrs.get('size_ranges', None)
            if size_ranges_attr is None:
                # Pre-`size_ranges` HDF5 — every level claimed every box.
                self.size_ranges = [(0.0, float('inf'))] * len(self.strides)
            else:
                arr = np.asarray(size_ranges_attr).reshape(-1, 2)
                if arr.shape[0] != len(self.strides):
                    raise ValueError(
                        f'{h5_path} has size_ranges of length {arr.shape[0]} '
                        f'but {len(self.strides)} strides — corrupt HDF5'
                    )
                self.size_ranges = [(float(lo), float(hi)) for lo, hi in arr]

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, 'r')
            self._patches = self._h5[self.patches_key]
            self._boxes = self._h5[self.boxes_key]
            self._labels = self._h5[self.labels_key]
            self._n_boxes = self._h5[self.n_boxes_key]
            self._cls_dsets = [self._h5[f'cls_s{s}'] for s in self.strides]
            self._reg_dsets = [self._h5[f'reg_s{s}'] for s in self.strides]
            self._ctr_dsets = [self._h5[f'ctr_s{s}'] for s in self.strides]

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        self._ensure_open()
        patch = self._patches[idx]                                  # (224,224,3) uint8
        image = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0

        n = int(self._n_boxes[idx])
        if n > 0:
            boxes = torch.from_numpy(np.asarray(self._boxes[idx, :n], dtype=np.float32))
            labels = torch.from_numpy(np.asarray(self._labels[idx, :n], dtype=np.int64))
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,),    dtype=torch.int64)

        # Per-stride targets — promote int16 → int64, float16 → float32 for losses.
        cls_list = [
            torch.from_numpy(np.asarray(d[idx], dtype=np.int64))
            for d in self._cls_dsets
        ]
        reg_list = [
            torch.from_numpy(np.asarray(d[idx], dtype=np.float32))
            for d in self._reg_dsets
        ]
        ctr_list = [
            torch.from_numpy(np.asarray(d[idx], dtype=np.float32))
            for d in self._ctr_dsets
        ]

        return image, boxes, labels, cls_list, reg_list, ctr_list


class IJEPAFCOSTrainDataset(IJEPAFCOSPatchDataset):
    """Training-ready variant of `IJEPAFCOSPatchDataset`.

    Returns the same `(image, boxes, labels, cls_list, reg_list, ctr_list)`
    tuple as the parent, but with per-stride targets reshaped to match the
    FCOS-loss contract directly:

      cls_list[i]  : (num_classes, H_s, W_s) float32 — per-cell one-hot.
                     All-zeros at negative cells (parent had `cls == -1`).
      reg_list[i]  : (4, H_s, W_s)           float32 — unchanged.
      ctr_list[i]  : (1, H_s, W_s)           float32 — channel dim added.

    After `fcos_collate_fn` stacks across the batch the shapes become:
      cls_targets[i] : (B, num_classes, H_s, W_s)
      reg_targets[i] : (B, 4,           H_s, W_s)
      ctr_targets[i] : (B, 1,           H_s, W_s)

    which matches what `model/train.py`'s `FCOSLoss` expects directly,
    so no further conversion is needed at the train-step boundary.

    Use the *parent* `IJEPAFCOSPatchDataset` for visualisation / debugging
    where the int class id and `(H, W)` ctr layouts are easier to read.
    """

    def __getitem__(self, idx):
        image, boxes, labels, cls_list, reg_list, ctr_list = super().__getitem__(idx)

        cls_onehot_list = []
        for cls in cls_list:
            H, W = cls.shape
            pos_mask = cls >= 0
            if pos_mask.any():
                # F.one_hot rejects negative indices, so clamp first then mask
                # cells that were originally negative back to all-zeros.
                clamped = cls.clamp(min=0)
                oh = F.one_hot(clamped, num_classes=self.num_classes)   # (H, W, C)
                oh = oh.permute(2, 0, 1).float()                         # (C, H, W)
                oh = oh * pos_mask.float().unsqueeze(0)
            else:
                oh = torch.zeros(self.num_classes, H, W, dtype=torch.float32)
            cls_onehot_list.append(oh)

        ctr_chw_list = [c.unsqueeze(0) for c in ctr_list]   # (H, W) -> (1, H, W)

        return image, boxes, labels, cls_onehot_list, reg_list, ctr_chw_list


def fcos_collate_fn(batch):
    """Stack images and per-stride targets; keep boxes/labels variable-length.

    Returns:
      images      : (B, 3, 224, 224) float32
      boxes_list  : list of (n_i, 4) float32 tensors
      labels_list : list of (n_i,)   int64   tensors
      cls_targets : list (one per stride) of (B, H_s, W_s)    int64 tensors
      reg_targets : list (one per stride) of (B, 4, H_s, W_s) float32 tensors
      ctr_targets : list (one per stride) of (B, H_s, W_s)    float32 tensors
    """
    images = torch.stack([b[0] for b in batch])
    boxes_list = [b[1] for b in batch]
    labels_list = [b[2] for b in batch]

    n_strides = len(batch[0][3])
    cls_targets = [torch.stack([b[3][i] for b in batch]) for i in range(n_strides)]
    reg_targets = [torch.stack([b[4][i] for b in batch]) for i in range(n_strides)]
    ctr_targets = [torch.stack([b[5][i] for b in batch]) for i in range(n_strides)]

    return images, boxes_list, labels_list, cls_targets, reg_targets, ctr_targets


# =============================================================================
# Self-test
# =============================================================================


def test_loader():
    """Build a synthetic fixture and exercise the full path:
    parse → tile → write HDF5 → read via Dataset → collate via DataLoader.

    The fixture has a deterministic 'planted' box that we know straddles
    tile boundaries so we can verify the clip-and-keep logic concretely.
    """
    import shutil
    import tempfile

    ts = IMG_SIZE[0]
    IMG = ts * 2          # 448 — exactly 2x2 = 4 tiles
    N_FIX = 3

    # Deterministic random fixture so the negative-cell corner assertions
    # below don't flake when a randomly-placed box happens to land at a
    # tile corner.
    np.random.seed(0)

    tmp = tempfile.mkdtemp()
    try:
        imgs_dir = os.path.join(tmp, 'imgs')
        anno_dir = os.path.join(tmp, 'annos')
        os.makedirs(imgs_dir)
        os.makedirs(anno_dir)

        for i in range(N_FIX):
            cv2.imwrite(
                os.path.join(imgs_dir, f'fake_{i}.jpg'),
                np.random.randint(0, 256, (IMG, IMG, 3), dtype=np.uint8),
            )
            with open(os.path.join(anno_dir, f'fake_{i}.txt'), 'w') as f:
                # Random small boxes inside the image
                for _ in range(8):
                    x = int(np.random.randint(0, IMG - 60))
                    y = int(np.random.randint(0, IMG - 60))
                    w = int(np.random.randint(20, 60))
                    h = int(np.random.randint(20, 60))
                    # Generate cats in the retained set (1..10); cat 0 and cat 11
                    # would be dropped at parse time and we don't want to test
                    # against silently-filtered boxes here.
                    cat = int(np.random.randint(1, len(ANNO_CLASSES) - 1))
                    f.write(f'{x},{y},{w},{h},1,{cat},0,0\n')
                # One ignore-region (score=0) — should be dropped
                f.write(f'10,10,30,30,0,4,0,0\n')
                # One cat=0 (ignored class) — should also be dropped
                f.write(f'40,40,30,30,1,0,0,0\n')
                # One cat=11 ("others") — should also be dropped (VisDrone-DET
                # benchmark convention)
                f.write(f'70,70,30,30,1,11,0,0\n')
                # One straddler box that spans tile (0,0) and (0,1):
                # (x=200, y=100) -> (x2=260, y2=160), 60×60.  max_side=60 → L0 (stride 8).
                # In tile (y=0, x=0):     (200,100)-(224,160) = 24×60 = 1440  / 3600 = 40%   keep
                # In tile (y=0, x=224):   (224,100)-(260,160) = 36×60 = 2160  / 3600 = 60%   keep
                f.write(f'200,100,60,60,1,3,0,0\n')

        # ── Plant size-tier boxes ONLY in image 0 to exercise size-range
        # assignment to L0/L1/L2 deterministically.
        with open(os.path.join(anno_dir, 'fake_0.txt'), 'a') as f:
            # Tiny: 5×5 at (10,10) -> max_side=5  → L2 (stride 2). cat 1 → label 0.
            f.write('10,10,5,5,1,1,0,0\n')
            # Medium: 25×25 at (40,40) -> max_side=25  → L1 (stride 4). cat 5 → label 4.
            f.write('40,40,25,25,1,5,0,0\n')
            # Large: 80×80 at (100,5)  -> max_side=80  → L0 (stride 8). cat 7 → label 6.
            # Sits clear of the straddler at (200,100)-(260,160).
            f.write('100,5,80,80,1,7,0,0\n')

        # ── 1. Build the HDF5 ──
        h5_path = os.path.join(tmp, 'tiny.h5')
        test_strides = [8, 4, 2]
        test_size_ranges = [(32.0, float('inf')), (16.0, 32.0), (0.0, 16.0)]
        generate_fcos_hdf5(imgs_dir, anno_dir, h5_path,
                           max_boxes_per_tile=50,
                           strides=test_strides,
                           size_ranges=test_size_ranges)
        print()

        # ── 2. Inspect attrs + per-stride dataset shapes ──
        with h5py.File(h5_path, 'r') as f:
            stored_classes = list(f['labels'].attrs['classes'])
            print(f'PASS  HDF5 classes attr: {stored_classes}')
            assert len(stored_classes) == len(RETAINED_CLASS_NAMES)
            assert int(f.attrs['total_tiles']) == int(f['patches'].shape[0])
            assert list(f.attrs['strides']) == test_strides
            assert int(f.attrs['num_classes']) == len(RETAINED_CLASS_NAMES)
            stored_ranges = np.asarray(f.attrs['size_ranges']).reshape(-1, 2)
            assert stored_ranges.shape == (len(test_strides), 2)
            for (lo_e, hi_e), (lo_g, hi_g) in zip(test_size_ranges, stored_ranges):
                assert lo_e == float(lo_g)
                # `inf` round-trips through float32; both sides will be inf or close.
                assert (hi_e == float('inf') and np.isinf(hi_g)) or hi_e == float(hi_g)
            for s in test_strides:
                H = W = ts // s
                assert f[f'cls_s{s}'].shape[1:] == (H, W)
                assert f[f'reg_s{s}'].shape[1:] == (4, H, W)
                assert f[f'ctr_s{s}'].shape[1:] == (H, W)
            print(f'PASS  per-stride dataset shapes: {test_strides} '
                  f'+ size_ranges round-trip')

        # ── 3. Dataset basics ──
        ds = IJEPAFCOSPatchDataset(h5_path)
        assert len(ds) == N_FIX * 4, f'expected {N_FIX * 4} tiles, got {len(ds)}'
        assert ds._h5 is None, 'h5 handle must be lazy'
        assert ds.strides == test_strides
        assert ds.size_ranges == test_size_ranges
        assert ds.num_classes == len(RETAINED_CLASS_NAMES)

        image, boxes, labels, cls_list, reg_list, ctr_list = ds[0]
        assert image.shape == (3, ts, ts) and image.dtype == torch.float32
        assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0
        assert boxes.dtype == torch.float32 and boxes.shape[1] == 4
        assert labels.dtype == torch.int64
        if labels.numel():
            assert int(labels.min()) >= 0 and int(labels.max()) < len(stored_classes)
        assert ds._h5 is not None, 'h5 handle should open on first __getitem__'
        # Per-stride target shapes / dtypes
        assert len(cls_list) == len(reg_list) == len(ctr_list) == len(test_strides)
        for s, c, r, ct in zip(test_strides, cls_list, reg_list, ctr_list):
            H = W = ts // s
            assert c.shape == (H, W) and c.dtype == torch.int64
            assert r.shape == (4, H, W) and r.dtype == torch.float32
            assert ct.shape == (H, W) and ct.dtype == torch.float32
        print(f'PASS  IJEPAFCOSPatchDataset.__getitem__: '
              f'image={tuple(image.shape)} boxes={tuple(boxes.shape)} '
              f'cls/reg/ctr per stride OK')

        # ── 4. Verify the planted straddler box appears in BOTH expected tiles ──
        # Order from extract_images is row-major (y, x); for image 0 the four
        # tiles correspond to rows 0..3 in the dataset.
        found_top_left = False
        found_top_right = False
        for row in range(4):
            _, b, l, _, _, _ = ds[row]
            for j in range(b.shape[0]):
                x1, y1, x2, y2 = b[j].tolist()
                if int(l[j]) == 2:  # cat 3 -> re-indexed 2
                    # The planted box has size 60x60 at (200,100)-(260,160). It
                    # only spans the x boundary, so y1=100 / y2=160 are unchanged
                    # in both tiles; x is clipped at 224.
                    if row == 0 and abs(x1 - 200) < 1 and abs(y1 - 100) < 1 \
                            and abs(x2 - 224) < 1 and abs(y2 - 160) < 1:
                        found_top_left = True
                    if row == 1 and abs(x1 - 0) < 1 and abs(y1 - 100) < 1 \
                            and abs(x2 - 36) < 1 and abs(y2 - 160) < 1:
                        found_top_right = True
        assert found_top_left and found_top_right, \
            'straddler box did not appear in both expected tiles'
        print('PASS  straddler box clipped + kept in both expected tiles')

        # ── 5. Verify ignore-region / cat=0 / cat=11 lines were dropped ──
        # All three planted "should be dropped" boxes sit inside tile 0
        # (top-left). Inspect every label in tile 0 and confirm:
        #   - no negative class ids (no leaked cat=0 placeholders)
        #   - no labels in the "others" slot (the highest valid index would
        #     be len(RETAINED_CLASS_NAMES) - 1; cat=11 mapped naively would
        #     have produced label 10 which is now out-of-range)
        _, b0, l0, _, _, _ = ds[0]
        max_valid_label = len(RETAINED_CLASS_NAMES) - 1   # 9 for option-1
        for j in range(b0.shape[0]):
            lab = int(l0[j])
            assert 0 <= lab <= max_valid_label, \
                f'tile 0 has out-of-range label {lab}; cat=11 should be dropped'
        print('PASS  score=0 / cat=0 / cat=11 entries dropped')

        # ── 6. Verify the FCOS targets for the straddler box ──
        # The 60×60 straddler has max_side=60, so under size_ranges
        # [(32, inf), (16, 32], (0, 16]] it lives at L0 (stride 8) only.
        # In tile 1 (top-right) it has tile-local coords (0, 100, 36, 160)
        # and class 2.
        _, b1, l1, cls1, reg1, ctr1 = ds[1]
        target_idx = next((j for j in range(b1.shape[0]) if int(l1[j]) == 2), None)
        assert target_idx is not None, 'class-2 box missing in tile 1'
        bx1, by1, bx2, by2 = b1[target_idx].tolist()
        box_w, box_h = bx2 - bx1, by2 - by1

        s_idx = test_strides.index(8)            # straddler now lives at stride 8
        s = 8
        cls_t, reg_t, ctr_t = cls1[s_idx], reg1[s_idx], ctr1[s_idx]
        pos_yx = (cls_t == 2).nonzero(as_tuple=False)
        assert pos_yx.numel() > 0, 'no positive cells for the planted box at stride 8'
        cy, cx = pos_yx[0].tolist()
        cx_px, cy_px = (cx + 0.5) * s, (cy + 0.5) * s
        l, t, r, b = reg_t[:, cy, cx].tolist()
        assert abs((l + r) - box_w) < 0.5, \
            f'l+r={l+r} != box width {box_w}  (cell @ {cx_px:.1f},{cy_px:.1f})'
        assert abs((t + b) - box_h) < 0.5, \
            f't+b={t+b} != box height {box_h}'
        assert 0.0 <= float(ctr_t[cy, cx]) <= 1.0
        print(f'PASS  straddler positive at stride 8: cls=2, l+r={l+r:.1f}, '
              f't+b={t+b:.1f}, centerness={float(ctr_t[cy, cx]):.3f}')

        # The straddler must NOT produce class-2 positives at L1 (stride 4)
        # or L2 (stride 2) — that's the size-range filter at work.
        for off_s in (4, 2):
            off_idx = test_strides.index(off_s)
            assert int((cls1[off_idx] == 2).sum()) == 0, \
                f'straddler leaked class-2 positives onto stride {off_s}'
        print('PASS  straddler stays at L0 only (no leak to L1/L2)')

        # Cells at extreme corners of the tile should be negatives (no
        # planted box reaches them at any level).
        for off_idx in range(len(test_strides)):
            assert int(cls1[off_idx][0, 0]) == -1
            assert float(reg1[off_idx][:, 0, 0].abs().sum()) == 0.0
            assert float(ctr1[off_idx][0, 0]) == 0.0
        print('PASS  far-from-box cells are negatives at every level')

        # ── 6b. Verify the per-tier planted boxes land on the correct level only ──
        # All three planted boxes sit inside tile 0 of image 0 (row 0).
        _, _, _, cls0, _, _ = ds[0]
        tier_targets = [
            # (tag, label, expected stride, tier_max_side)
            ('tiny',    0, 2, 5),    # cat 1 → label 0, max_side 5
            ('medium',  4, 4, 25),   # cat 5 → label 4, max_side 25
            ('large',   6, 8, 80),   # cat 7 → label 6, max_side 80
        ]
        for tag, label, target_s, max_side in tier_targets:
            for s in test_strides:
                idx = test_strides.index(s)
                n_pos = int((cls0[idx] == label).sum())
                if s == target_s:
                    assert n_pos > 0, \
                        f'{tag} box (max_side={max_side}, label={label}) produced no '\
                        f'positives at stride {s} (its target level)'
                else:
                    assert n_pos == 0, \
                        f'{tag} box (max_side={max_side}, label={label}) leaked '\
                        f'{n_pos} positives onto stride {s} (target was stride {target_s})'
        print(f'PASS  size-range filter: tiny→s2, medium→s4, large→s8 '
              f'(no cross-level leaks)')

        # ── 7. DataLoader + collate, single process ──
        loader = DataLoader(ds, batch_size=4, num_workers=0,
                            collate_fn=fcos_collate_fn)
        (images, boxes_list, labels_list,
         cls_targets, reg_targets, ctr_targets) = next(iter(loader))
        assert images.shape == (4, 3, ts, ts)
        assert all(b.shape[1] == 4 for b in boxes_list)
        assert all(b.shape[0] == l.shape[0] for b, l in zip(boxes_list, labels_list))
        for s, c, r, ct in zip(test_strides, cls_targets, reg_targets, ctr_targets):
            H = W = ts // s
            assert c.shape == (4, H, W) and c.dtype == torch.int64
            assert r.shape == (4, 4, H, W) and r.dtype == torch.float32
            assert ct.shape == (4, H, W) and ct.dtype == torch.float32
        print(f'PASS  DataLoader (workers=0): images={tuple(images.shape)} '
              f'boxes_per_item={[b.shape[0] for b in boxes_list]} '
              f'cls/reg/ctr stacked per stride OK')

        # ── 8. DataLoader multi-worker (lazy h5 handle survives pickling) ──
        ds2 = IJEPAFCOSPatchDataset(h5_path)
        loader = DataLoader(ds2, batch_size=4, num_workers=2,
                            collate_fn=fcos_collate_fn)
        images, *_ = next(iter(loader))
        assert images.shape == (4, 3, ts, ts)
        print('PASS  DataLoader (workers=2): h5 handle survives pickling')

        # ── 9. IJEPAFCOSTrainDataset returns FCOSLoss-ready shapes ──
        # Per item: cls (C, H, W) one-hot, reg (4, H, W), ctr (1, H, W).
        # After collate: (B, C, H, W), (B, 4, H, W), (B, 1, H, W) per stride.
        train_ds = IJEPAFCOSTrainDataset(h5_path)
        assert train_ds.num_classes == len(RETAINED_CLASS_NAMES)

        img_t, _, _, cls_oh_list, reg_t_list, ctr_t_list = train_ds[0]
        C = train_ds.num_classes
        for s, c, r, ct in zip(test_strides, cls_oh_list, reg_t_list, ctr_t_list):
            H = W = ts // s
            assert c.shape == (C, H, W) and c.dtype == torch.float32
            assert r.shape == (4, H, W) and r.dtype == torch.float32
            assert ct.shape == (1, H, W) and ct.dtype == torch.float32
            # one-hot invariant: every cell sums to 0 (negative) or 1 (positive)
            sums = c.sum(dim=0)
            assert torch.all((sums == 0.0) | (sums == 1.0)), \
                f'stride {s} cls one-hot has invalid per-cell sum'
        print(f'PASS  IJEPAFCOSTrainDataset.__getitem__: '
              f'cls one-hot ({C} channels), ctr (1, H, W) per stride')

        # Collate-batched shapes match the FCOSLoss contract directly.
        train_loader = DataLoader(train_ds, batch_size=4, num_workers=0,
                                  collate_fn=fcos_collate_fn)
        (b_imgs, _, _, b_cls, b_reg, b_ctr) = next(iter(train_loader))
        assert b_imgs.shape == (4, 3, ts, ts)
        for s, c, r, ct in zip(test_strides, b_cls, b_reg, b_ctr):
            H = W = ts // s
            assert c.shape == (4, C, H, W) and c.dtype == torch.float32
            assert r.shape == (4, 4, H, W) and r.dtype == torch.float32
            assert ct.shape == (4, 1, H, W) and ct.dtype == torch.float32
        print('PASS  IJEPAFCOSTrainDataset + fcos_collate_fn: '
              f'(B, C, H, W) cls / (B, 4, H, W) reg / (B, 1, H, W) ctr per stride')

        # Tier check: the planted size-tiered boxes from earlier still go to
        # the right level — exactly one channel of cls one-hot has a nonzero
        # entry at the expected stride for each tier.
        _, _, _, cls_oh0, _, _ = train_ds[0]
        for tag, label, target_s, _max in tier_targets:
            for s in test_strides:
                idx = test_strides.index(s)
                n_pos = int((cls_oh0[idx][label] > 0.5).sum())
                if s == target_s:
                    assert n_pos > 0, f'{tag}: missing positives at stride {s} channel {label}'
                else:
                    assert n_pos == 0, f'{tag}: leaked into stride {s} channel {label}'
        print('PASS  IJEPAFCOSTrainDataset: size-range routing preserved')

        print('\nAll IJEPAFCOSPatchDataset tests passed.')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =============================================================================
# Visual sanity-check on a real VisDrone image
# =============================================================================


def visualise_image_with_targets(image_folder_path: str,
                                 anno_folder_path: str,
                                 output_path: str = None,
                                 drop_thr: float = 0.3,
                                 seed: int = None,
                                 strides: List[int] = None,
                                 size_ranges: List[Tuple[float, float]] = None
                                 ) -> None:
    """Pick a random `(image, annotation)` pair from a VisDrone folder and
    render the full target-generation pipeline visually:

      1. The full image with all *retained* annotations drawn (boxes the
         dataset's `parse_visdrone_annotation` would actually emit, after
         `score == 0`, `cat == 0`, `cat == 11` are dropped). A cyan tile
         grid is overlaid so you can see how the image splits.
      2. A grid of subplots, one per tile, each showing the tile image
         with its tile-local clipped boxes (output of `boxes_for_tile`).
      3. For each stride in `strides`, three figures showing the FCOS
         targets baked by `compute_fcos_targets` per tile:
           - `cls`  — per-cell class assignment as a colour overlay
                      (one colour per class, transparent on negatives).
           - `ctr`  — per-cell centerness as a viridis heatmap.
           - `reg`  — boxes decoded back from `(l, t, r, b)` at every
                      positive cell. Many cells decode to the same GT
                      box, so each is drawn with low alpha; bright =
                      high cell-density assignment.

    Use this to eyeball every stage of the pipeline (parse → tile → clip
    → per-cell target assignment) on real data before kicking off a full
    HDF5 build.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib import colormaps

    if seed is not None:
        np.random.seed(seed)

    if strides is None:
        strides = list(DEFAULT_STRIDES)
    strides = [int(s) for s in strides]
    if size_ranges is None:
        size_ranges = list(DEFAULT_SIZE_RANGES)
    size_ranges = [(float(lo), float(hi)) for lo, hi in size_ranges]
    if len(size_ranges) != len(strides):
        raise ValueError(
            f'size_ranges length {len(size_ranges)} != strides length {len(strides)}'
        )

    img_paths = sorted(glob(os.path.join(image_folder_path, '*.jpg')))
    if not img_paths:
        raise FileNotFoundError(f'No .jpg images found in {image_folder_path}')

    # Random pick that has a matching annotation; if the first roll has no
    # .txt, retry up to 10× rather than silently visualising the wrong file.
    for _ in range(10):
        img_path = str(np.random.choice(img_paths))
        anno_name = os.path.splitext(os.path.basename(img_path))[0] + '.txt'
        anno_path = os.path.join(anno_folder_path, anno_name)
        if os.path.exists(anno_path):
            break
    else:
        raise FileNotFoundError(
            f'No annotation found in {anno_folder_path} for any random pick'
        )

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f'Cannot read image {img_path}')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]

    # Retained boxes (already 0..9 indexed)
    image_boxes = parse_visdrone_annotation(anno_path)

    # Tile coords (matches what the builder uses)
    ts = IMG_SIZE[0]
    tiles, coords = extract_images(img_rgb, patch_size=IMG_SIZE)
    n_rows = H // ts
    n_cols = W // ts

    # Stable per-class colour: tab10 has exactly 10 distinct colours, which
    # happens to match the VisDrone-DET retained class count.
    cmap = colormaps.get_cmap('tab10').resampled(len(RETAINED_CLASS_NAMES))
    class_colors = [cmap(i) for i in range(len(RETAINED_CLASS_NAMES))]

    def _draw_box(ax, x1, y1, x2, y2, cls_id, lw=1.0, label=False):
        color = class_colors[cls_id]
        ax.add_patch(mpatches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, edgecolor=color, linewidth=lw,
        ))
        if label:
            ax.text(x1, y1 - 2, RETAINED_CLASS_NAMES[cls_id],
                    fontsize=6, color=color,
                    bbox=dict(facecolor='white', alpha=0.7, pad=0.5,
                              edgecolor='none'))

    # ── Plot 1: the whole image with retained boxes + tile grid ──
    fig1, ax1 = plt.subplots(figsize=(14, 14 * H / W))
    ax1.imshow(img_rgb)
    ax1.set_title(
        f'{os.path.basename(img_path)}  '
        f'({W}×{H},  {len(image_boxes)} retained boxes,  '
        f'tiles {n_rows}×{n_cols})'
    )
    for x1, y1, x2, y2, cls_id in image_boxes:
        _draw_box(ax1, x1, y1, x2, y2, cls_id, lw=0.8, label=False)

    # Tile grid overlay
    for r in range(n_rows + 1):
        ax1.axhline(r * ts, color='cyan', linewidth=0.4, alpha=0.6)
    for c in range(n_cols + 1):
        ax1.axvline(c * ts, color='cyan', linewidth=0.4, alpha=0.6)

    legend_handles = [
        mpatches.Patch(color=class_colors[i], label=RETAINED_CLASS_NAMES[i])
        for i in range(len(RETAINED_CLASS_NAMES))
    ]
    ax1.legend(handles=legend_handles, loc='lower right',
               fontsize=8, ncol=2, framealpha=0.85)
    ax1.set_xlim(0, W)
    ax1.set_ylim(H, 0)
    ax1.axis('off')

    # ── Pre-compute per-tile boxes + per-stride FCOS targets ──
    # `targets[s_idx]` for a given tile is `(cls (H,W) int16,
    # reg (4,H,W) float16, ctr (H,W) float16)` matching the strides list.
    tile_data = []  # (row, col, tile_img, tile_boxes, targets_per_stride)
    for tile, (ty, tx) in zip(tiles, coords):
        r = ty // ts
        c = tx // ts
        tile_boxes = boxes_for_tile(image_boxes, ty, tx, ts, drop_thr)
        if tile_boxes:
            arr = np.asarray(tile_boxes, dtype=np.float32)
            targets = compute_fcos_targets(
                arr[:, :4], arr[:, 4].astype(np.int64),
                ts, strides, size_ranges,
            )
        else:
            targets = compute_fcos_targets(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,),    dtype=np.int64),
                ts, strides, size_ranges,
            )
        tile_data.append((r, c, tile, tile_boxes, targets))

    # ── Plot 2: per-tile subplot grid with tile-local clipped boxes ──
    fig2, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.2 * n_cols, 2.2 * n_rows),
        squeeze=False,
    )
    for r, c, tile, tile_boxes, _ in tile_data:
        ax = axes[r, c]
        ax.imshow(tile)
        for x1, y1, x2, y2, cls_id in tile_boxes:
            _draw_box(ax, x1, y1, x2, y2, cls_id, lw=0.8, label=False)
        ax.set_title(f'tile ({r},{c}): {len(tile_boxes)} boxes', fontsize=8)
        ax.axis('off')

    fig2.suptitle(
        f'Tile-local clipped boxes (drop_thr={drop_thr})',
        fontsize=11, y=1.0,
    )
    fig2.tight_layout()

    # ── Plots 3+: per-stride cls / ctr / reg target visualisations ──
    per_stride_figs = []   # [(stride, kind, fig), ...] for save / close

    def _cls_overlay(cls_arr, stride):
        """Build an (ts, ts, 4) RGBA array: per-cell class colour, alpha=0
        on negatives. Vectorised: one pass over unique classes."""
        H, W = cls_arr.shape
        rgba = np.zeros((H, W, 4), dtype=np.float32)
        pos = cls_arr >= 0
        if pos.any():
            for cls_id in np.unique(cls_arr[pos]):
                m = (cls_arr == cls_id)
                col = class_colors[int(cls_id)]
                rgba[m] = (col[0], col[1], col[2], 0.40)
        # Nearest-neighbour upsample to tile resolution.
        return np.repeat(np.repeat(rgba, stride, axis=0), stride, axis=1)

    def _ctr_upsampled(ctr_arr, stride):
        up = np.repeat(np.repeat(np.asarray(ctr_arr, dtype=np.float32),
                                 stride, axis=0),
                       stride, axis=1)
        # Mask negatives so the tile shows through where ctr == 0.
        return np.ma.masked_less_equal(up, 1e-6)

    def _draw_decoded_boxes(ax, cls_arr, reg_arr, stride):
        """Draw a low-alpha rectangle per positive cell decoded from
        `(l, t, r, b)`. Many cells decode to the same GT box; the resulting
        overlap density gives a visual signal of cell-coverage."""
        pos_y, pos_x = np.where(cls_arr >= 0)
        reg_f = np.asarray(reg_arr, dtype=np.float32)
        for cy, cx in zip(pos_y, pos_x):
            cell_cx = (cx + 0.5) * stride
            cell_cy = (cy + 0.5) * stride
            l, t, r, b = reg_f[:, cy, cx]
            x1 = cell_cx - l
            y1 = cell_cy - t
            x2 = cell_cx + r
            y2 = cell_cy + b
            cls_id = int(cls_arr[cy, cx])
            ax.add_patch(mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                edgecolor=class_colors[cls_id],
                fill=False, alpha=0.06, linewidth=0.5,
            ))

    for s_idx, s in enumerate(strides):
        H_s = ts // s

        # 3a: cls overlay
        fig_cls, axes_cls = plt.subplots(
            n_rows, n_cols,
            figsize=(2.2 * n_cols, 2.2 * n_rows),
            squeeze=False,
        )
        for r, c, tile, _, targets in tile_data:
            ax = axes_cls[r, c]
            cls_arr, _, _ = targets[s_idx]
            ax.imshow(tile)
            ax.imshow(_cls_overlay(cls_arr, s))
            n_pos = int((cls_arr >= 0).sum())
            ax.set_title(f'tile ({r},{c}): {n_pos}/{H_s*H_s} pos', fontsize=8)
            ax.axis('off')
        fig_cls.suptitle(
            f'cls targets — stride {s}  (grid {H_s}×{H_s})',
            fontsize=11, y=1.0,
        )
        fig_cls.tight_layout()
        per_stride_figs.append((s, 'cls', fig_cls))

        # 3b: ctr heatmap
        fig_ctr, axes_ctr = plt.subplots(
            n_rows, n_cols,
            figsize=(2.2 * n_cols, 2.2 * n_rows),
            squeeze=False,
        )
        for r, c, tile, _, targets in tile_data:
            ax = axes_ctr[r, c]
            _, _, ctr_arr = targets[s_idx]
            ax.imshow(tile)
            ax.imshow(_ctr_upsampled(ctr_arr, s),
                      cmap='viridis', alpha=0.7, vmin=0.0, vmax=1.0)
            ax.set_title(f'tile ({r},{c})', fontsize=8)
            ax.axis('off')
        fig_ctr.suptitle(
            f'centerness targets — stride {s}  (grid {H_s}×{H_s})',
            fontsize=11, y=1.0,
        )
        fig_ctr.tight_layout()
        per_stride_figs.append((s, 'ctr', fig_ctr))

        # 3c: regression-decoded boxes
        fig_reg, axes_reg = plt.subplots(
            n_rows, n_cols,
            figsize=(2.2 * n_cols, 2.2 * n_rows),
            squeeze=False,
        )
        for r, c, tile, _, targets in tile_data:
            ax = axes_reg[r, c]
            cls_arr, reg_arr, _ = targets[s_idx]
            ax.imshow(tile)
            _draw_decoded_boxes(ax, cls_arr, reg_arr, s)
            ax.set_title(f'tile ({r},{c})', fontsize=8)
            ax.axis('off')
        fig_reg.suptitle(
            f'reg decoded boxes — stride {s}  (grid {H_s}×{H_s})',
            fontsize=11, y=1.0,
        )
        fig_reg.tight_layout()
        per_stride_figs.append((s, 'reg', fig_reg))

    if output_path:
        base, ext = os.path.splitext(output_path)
        if not ext:
            ext = '.png'
        fig1.savefig(f'{base}_original{ext}', dpi=120, bbox_inches='tight')
        fig2.savefig(f'{base}_tiles{ext}',    dpi=120, bbox_inches='tight')
        print(f'Saved {base}_original{ext}  and  {base}_tiles{ext}')
        for s, kind, fig in per_stride_figs:
            path = f'{base}_s{s}_{kind}{ext}'
            fig.savefig(path, dpi=120, bbox_inches='tight')
            print(f'Saved {path}')

    plt.show()
    print(f'Visualised: {img_path}')
    print(f'  retained boxes : {len(image_boxes)}')
    print(f'  tiles          : {n_rows}×{n_cols} = {n_rows * n_cols}')


# =============================================================================
# CLI
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description='Build the FCOS detection HDF5 from a VisDrone split, or '
        'self-test the reader/collator on a synthetic fixture.'
    )
    parser.add_argument('--mode', type=str, default='hdf5',
                        choices=('hdf5', 'test', 'visualise'),
                        help='hdf5 = build dataset; test = self-test the '
                             'reader on a synthetic fixture; visualise = pick '
                             'a random VisDrone image and plot it + its tiles '
                             'with retained / clipped boxes drawn on.')
    parser.add_argument('--images_folder', type=str,
                        help='Path to a VisDrone images folder (.jpg)')
    parser.add_argument('--anno_folder', type=str,
                        help='Path to the matching VisDrone annotations folder (.txt)')
    parser.add_argument('--output', type=str,
                        default='data/train.h5',
                        help='Output HDF5 path under data/')
    parser.add_argument('--max-boxes', type=int, default=300,
                        help='Per-tile box-count cap (padded; excess truncated)')
    parser.add_argument('--drop-thr', type=float, default=0.3,
                        help='Min (clipped_area / orig_area) to keep a clipped box')
    parser.add_argument('--drop-empty', action='store_true',
                        help='Drop tiles that have no boxes after filtering. '
                             'Default keeps them (FCOS uses negatives).')
    parser.add_argument('--strides', type=int, nargs='+', default=DEFAULT_STRIDES,
                        help='Feature-map strides (relative to the 224 px tile) '
                             'to bake FCOS targets at. Must match the strides '
                             'the model produces. Default: 8 4 2.')
    parser.add_argument('--size-ranges', type=float, nargs='+', default=None,
                        help='Per-stride box-size ranges as a flat list of '
                             '`lo hi` pairs (so 2N floats for N strides). '
                             'A box is assigned to a level iff '
                             '`lo < max(box_w, box_h) <= hi`. Use `inf` for '
                             'an unbounded upper edge. Defaults to '
                             '`32 inf  16 32  0 16` for the 3-level pyramid.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (only consumed by --mode visualise '
                             'right now, for repeatable image picks).')
    args = parser.parse_args()

    if args.mode == 'test':
        test_loader()
    elif args.mode == 'visualise':
        if not args.images_folder or not args.anno_folder:
            parser.error('--images_folder and --anno_folder are required in '
                         '--mode visualise')
        visualise_image_with_targets(
            image_folder_path=args.images_folder,
            anno_folder_path=args.anno_folder,
            output_path=args.output if args.output != 'data/train.h5' else None,
            drop_thr=args.drop_thr,
            seed=args.seed,
        )
    else:
        if not args.images_folder or not args.anno_folder:
            parser.error('--images_folder and --anno_folder are required in --mode hdf5')

        # Parse `--size-ranges` flat list into list of (lo, hi).
        if args.size_ranges is None:
            size_ranges = None
        else:
            flat = args.size_ranges
            if len(flat) % 2 != 0:
                parser.error('--size-ranges needs an even number of floats (lo hi pairs)')
            size_ranges = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]

        generate_fcos_hdf5(
            images_folder=args.images_folder,
            anno_folder=args.anno_folder,
            output_path=args.output,
            max_boxes_per_tile=args.max_boxes,
            drop_thr=args.drop_thr,
            drop_empty=args.drop_empty,
            strides=args.strides,
            size_ranges=size_ranges,
        )


if __name__ == '__main__':
    main()

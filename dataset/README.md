# Dataset

Builds the two HDF5 datasets that drive the project:

1. **`data/pretrain.h5`** — image-only tiles for self-supervised I-JEPA pre-training of the ViT backbone.
2. **`data/train.h5` / `data/val.h5`** — image tiles + ground-truth boxes **+ pre-baked per-cell FCOS targets** for detector training.

Both datasets use the same 224×224 non-overlapping tiling so the FCOS detector sees inputs in the exact distribution the ViT was pretrained on. Source data is [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset).

## Files

| File | Purpose |
|------|---------|
| `convert_to_hdf5.py` | I-JEPA entry point — tiles VisDrone images into 224×224 crops, writes `data/pretrain.h5` |
| `pretrain_dataset.py` | I-JEPA dataset module — `PretrainPatchDataset` (lazy h5py reader), `MaskGenerator` collator (shared context + M target blocks per batch), HDF5 builder, mask visualiser |
| `ijepafcos_dataset.py` | FCOS detection module — VisDrone annotation parser, tile-and-transform-boxes HDF5 builder, `IJEPAFCOSPatchDataset` (lazy h5py reader), `fcos_collate_fn` for variable-length boxes per batch |

## Expected source layout

Defaults assume VisDrone lives **next to** the repo, not inside it (so multiple sibling projects can share the dataset):

```
fcos/
├── obj_det_fcos/                       <-- this repo
│   └── data/
│       ├── pretrain.h5                 (generated)
│       ├── train.h5                    (generated)
│       └── val.h5                      (generated)
├── VisDrone2019-DET-train/
│   ├── images/                         *.jpg
│   └── annotations/                    *.txt
├── VisDrone2019-DET-val/
│   ├── images/
│   └── annotations/
└── VisDrone2019-DET-test/              (used by run/evaluate.py, not here)
```

Override with `--images_folder` / `--anno_folder` / `--output` if your layout differs.

## Usage

All commands are run from the **repo root**.

### 1. Build the I-JEPA pre-training HDF5

```bash
python dataset/pretrain_dataset.py --mode hdf5 \
    --images_folder ../VisDrone2019-DET-train/images \
    --output        data/pretrain.h5
```

Or via the lighter `convert_to_hdf5.py` (same output format, fewer options):

```bash
python dataset/convert_to_hdf5.py \
    --images_folder ../VisDrone2019-DET-train/images \
    --output        data/pretrain.h5
```

Visualise the masking strategy on a single image:

```bash
python dataset/pretrain_dataset.py --mode test \
    --images_folder ../VisDrone2019-DET-train/images
```

### 2. Build the FCOS training / validation HDF5

```bash
# train split
python dataset/ijepafcos_dataset.py --mode hdf5 \
    --images_folder ../VisDrone2019-DET-train/images \
    --anno_folder   ../VisDrone2019-DET-train/annotations \
    --output        data/train.h5

# val split
python dataset/ijepafcos_dataset.py --mode hdf5 \
    --images_folder ../VisDrone2019-DET-val/images \
    --anno_folder   ../VisDrone2019-DET-val/annotations \
    --output        data/val.h5
```

Smoke-test the reader + collator on a synthetic fixture (no real data needed):

```bash
python dataset/ijepafcos_dataset.py --mode test
```

Visualise tiling + retained / clipped boxes on a random VisDrone image:

```bash
python dataset/ijepafcos_dataset.py --mode visualise \
    --images_folder ../VisDrone2019-DET-train/images \
    --anno_folder   ../VisDrone2019-DET-train/annotations
```

### Key flags for `ijepafcos_dataset.py`

| Flag | Default | Meaning |
|------|---------|---------|
| `--strides` | `8 4 2` | Feature-map strides (relative to the 224 px tile) to bake FCOS targets at. **Must match the strides the model produces** — rebuild the HDF5 if you change `IJEPAFCOS`'s `fcos_neck_layers`. |
| `--size-ranges` | `32 inf 16 32 0 16` | Per-stride `lo hi` pairs. A box is assigned to a level iff `lo < max(box_w, box_h) <= hi`. Coverage must span `[0, +inf)`. |
| `--drop-thr` | `0.3` | Minimum `clipped_area / orig_area` to keep a box that was clipped at a tile boundary. |
| `--drop-empty` | off | Skip tiles with no boxes after filtering. Default keeps them — FCOS treats every cell with no overlap as a negative. |
| `--max-boxes` | `300` | Per-tile cap; excess boxes truncated, unused slots padded. |

## Output formats

### `data/pretrain.h5`

Single dataset, no annotations. Masks are re-sampled every epoch by `MaskGenerator` (never pre-baked).

| Dataset | Shape | Dtype | Notes |
|---------|-------|-------|-------|
| `patches` | `[N, 224, 224, 3]` | uint8 | NHWC RGB tile images |

Attrs: `patch_size`, `layout = 'NHWC_RGB_uint8'`.

### `data/train.h5` / `data/val.h5`

| Dataset | Shape | Dtype | Notes |
|---------|-------|-------|-------|
| `patches`  | `[N, 224, 224, 3]`     | uint8   | NHWC RGB tile images |
| `boxes`    | `[N, K_max, 4]`        | float32 | `(x1, y1, x2, y2)` in tile-local pixel coords; padded slots zero — kept for debugging only |
| `labels`   | `[N, K_max]`           | int32   | 0-indexed class id (0..9); `-1` in unused slots |
| `n_boxes`  | `[N]`                  | int32   | Number of valid boxes per tile |
| `cls_s{s}` | `[N, H_s, W_s]`        | int16   | Per-cell class id, `-1` = negative |
| `reg_s{s}` | `[N, 4, H_s, W_s]`     | float16 | Per-cell `(l, t, r, b)` distances; zero on negatives |
| `ctr_s{s}` | `[N, H_s, W_s]`        | float16 | Per-cell centerness in `[0, 1]`; zero on negatives |

Per-stride datasets exist for every stride in the build's `--strides` flag (`H_s = W_s = 224 // s`). `int16`/`float16` halves storage vs default dtypes with ample precision for class ids and pixel distances.

Top-level attrs record `strides`, `size_ranges`, `num_classes`, the class-name list, the area-drop threshold, and build statistics for traceability.

## VisDrone class handling

VisDrone has 12 raw categories (0..11). The build pipeline:

- Drops cat **0 ("ignored")** and any annotation with `score == 0` — "don't care" regions, not real instances.
- Drops cat **11 ("others")** — matches the official VisDrone-DET benchmark, which evaluates on the 10 named classes only.
- Re-indexes cat **1..10 → FCOS class 0..9** in this order: `pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor`.

The full class-name list lives in [`config.toml`](../config.toml) (`dataset.visdrone.classes`) and is mirrored into each HDF5's attrs.

## FCOS target generation

Implements the assignment rules from [FCOS §3.1–3.2](https://arxiv.org/abs/1904.01355):

**Box → level assignment (§3.2):** each box goes to **exactly one** pyramid level based on `max(box_w, box_h)`, gated by `--size-ranges`. Default ranges for the 3-level `[8, 4, 2]` pyramid:

| Level | Stride | Spatial | `max_side` range | Typical content |
|---|---|---|---|---|
| L0 | 8 | 28×28   | `(32, +inf)` | cars, vans, trucks, buses, large motors |
| L1 | 4 | 56×56   | `(16, 32]`   | small cars, motors, tricycles, bicycles, larger pedestrians |
| L2 | 2 | 112×112 | `[0, 16]`    | pedestrians, people, distant small objects |

**Cell → box assignment (§3.1):** for each cell at center `((cx + 0.5) * s, (cy + 0.5) * s)`, considering only that level's surviving boxes:

- No box's interior contains the cell center → **negative** (`cls = -1`, `reg = 0`, `ctr = 0`).
- Otherwise → assign to the **smallest-area** box containing the center. For that box: `cls = box_class_id`, `reg = (l, t, r, b)` distances to box edges, `ctr = sqrt(min(l,r)/max(l,r) * min(t,b)/max(t,b))`.

## Configuration

All tunables (`IMG_SIZE`, `PATCH_SIZE`, `NUM_PATCHES`, masking scale/aspect, `ANNO_CLASSES`) live in [`config.toml`](../config.toml) and are re-exposed as Python constants by [`config.py`](../config.py). Edit the TOML, not the modules.

## Notes for contributors

- All scripts must be runnable from the **repo root** (`python dataset/<file>.py …`), not from inside this folder.
- Don't open HDF5 handles in `Dataset.__init__` — h5py handles aren't picklable and will silently break `num_workers > 0`. Follow the lazy-open pattern in `PretrainPatchDataset` / `IJEPAFCOSPatchDataset`.
- Don't pre-bake masks into `data/pretrain.h5` — masks must be re-sampled every epoch.
- Pre-baked FCOS targets are tied to the stored tile orientation. Don't add per-step random crops / flips without either computing targets on-the-fly per epoch or baking an offline augmentation pass into the builder.
- HDF5 files are written to the top-level `data/` folder, never inside `dataset/`.

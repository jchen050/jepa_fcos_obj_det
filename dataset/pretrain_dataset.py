from config import (
    ANNO_CLASSES,
    IMG_SIZE, PATCH_SIZE, NUM_PATCHES,
    NUM_TARGET_BLOCKS,
    TARGET_SCALE_MIN, TARGET_SCALE_MAX,
    TARGET_ASPECT_MIN, TARGET_ASPECT_MAX,
    CONTEXT_SCALE_MIN, CONTEXT_SCALE_MAX,
    CONTEXT_ASPECT_MIN, CONTEXT_ASPECT_MAX,
)
import argparse
from glob import glob
import os
import random
import sys
from pathlib import Path

import cv2
import h5py
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sample_block(grid_size, scale_min, scale_max, aspect_min, aspect_max):
    """
    Samples a random rectangular block in patch grid coordinates.

    Returns:
        (row_start, col_start, row_end, col_end)
    """
    total_patches = grid_size * grid_size

    # Sample a target area (as fraction of total patches)
    scale = np.random.uniform(scale_min, scale_max)
    area = int(scale * total_patches)

    # Sample aspect ratio → derive height and width in patches
    aspect = np.random.uniform(aspect_min, aspect_max)
    h = int(round(np.sqrt(area / aspect)))
    w = int(round(np.sqrt(area * aspect)))

    # Clamp to grid bounds
    h = max(1, min(h, grid_size))
    w = max(1, min(w, grid_size))

    # Sample random top-left corner
    row_start = np.random.randint(0, grid_size - h + 1)
    col_start = np.random.randint(0, grid_size - w + 1)

    return row_start, col_start, row_start + h, col_start + w


def block_to_patches(row_start, col_start, row_end, col_end, grid_size):
    """
    Converts a rectangular block into a set of flat patch indices.

    Example: patch at (row=2, col=3) → index = 2 * grid_size + 3
    """
    patches = set()
    for r in range(row_start, row_end):
        for c in range(col_start, col_end):
            patches.add(r * grid_size + c)
    return patches


def create_target_masks(grid_size=NUM_PATCHES, num_blocks=NUM_TARGET_BLOCKS):
    """
    Samples NUM_TARGET_BLOCKS random rectangular blocks.
    Returns:
        target_patches : set of patch indices to predict
        block_coords   : list of (r0, c0, r1, c1) for visualisation
    """
    target_patches = set()
    block_coords = []

    for _ in range(num_blocks):
        r0, c0, r1, c1 = sample_block(
            grid_size,
            TARGET_SCALE_MIN, TARGET_SCALE_MAX,
            TARGET_ASPECT_MIN, TARGET_ASPECT_MAX
        )
        block_coords.append((r0, c0, r1, c1))
        target_patches |= block_to_patches(r0, c0, r1, c1, grid_size)

    return target_patches, block_coords


def create_context_mask(target_patches, grid_size=NUM_PATCHES):
    """
    Samples a large context block, then removes patches that overlap
    with any target block — the context must not reveal the targets.

    Returns:
        context_patches : set of patch indices visible to context encoder
        block_coords    : (r0, c0, r1, c1) for visualisation
    """
    r0, c0, r1, c1 = sample_block(
        grid_size,
        CONTEXT_SCALE_MIN, CONTEXT_SCALE_MAX,
        CONTEXT_ASPECT_MIN, CONTEXT_ASPECT_MAX,
    )

    # All patches in the context block
    context_candidates = block_to_patches(r0, c0, r1, c1, grid_size)

    # Remove any patch that's also a target
    context_patches = context_candidates - target_patches

    return context_patches, (r0, c0, r1, c1)


def build_mask_tensors(target_patches, context_patches, total_patches=NUM_PATCHES**2):
    """
    Converts patch index sets into boolean tensors.

    Returns:
        target_mask  : [total_patches] bool — True = must be predicted
        context_mask : [total_patches] bool — True = visible to encoder
    """
    target_mask = torch.zeros(total_patches, dtype=torch.bool)
    context_mask = torch.zeros(total_patches, dtype=torch.bool)

    for idx in target_patches:
        target_mask[idx] = True
    for idx in context_patches:
        context_mask[idx] = True

    return target_mask, context_mask


def apply_mask_to_image(img_tensor, mask, patch_size=PATCH_SIZE, fill_value=0.5):
    """
    Applies a patch-level mask to an image tensor by filling masked
    patches with a constant value.

    Args:
        img_tensor  : [3, H, W] float tensor
        mask        : [N] bool tensor (True = masked)
        fill_value  : pixel value to fill masked patches with

    Returns:
        masked_img  : [3, H, W] float tensor
    """
    grid = IMG_SIZE[0] // patch_size
    masked_img = img_tensor.clone()

    for idx in range(len(mask)):
        if mask[idx]:
            row = idx // grid
            col = idx % grid
            r0 = row * patch_size
            c0 = col * patch_size
            masked_img[:, r0:r0+patch_size, c0:c0+patch_size] = fill_value

    return masked_img


def visualise_masks(img_tensor, target_patches, context_patches,
                    target_coords, context_coord, grid_size=NUM_PATCHES):
    """
    Plots 4 panels:
        1. Original image
        2. Context view  (what the context encoder sees)
        3. Target view   (what the predictor must predict)
        4. Patch grid    (colour-coded patch map)
    """
    total = grid_size * grid_size

    # Build masks
    target_mask = torch.zeros(total, dtype=torch.bool)
    context_mask = torch.zeros(total, dtype=torch.bool)
    for i in target_patches:
        target_mask[i] = True
    for i in context_patches:
        context_mask[i] = True

    # Masked images
    context_view = apply_mask_to_image(img_tensor, ~context_mask, fill_value=0.0)
    target_view = apply_mask_to_image(img_tensor, ~target_mask,  fill_value=0.0)

    # Patch grid colour map
    grid_map = np.zeros((grid_size, grid_size, 3))
    for idx in range(total):
        r, c = idx // grid_size, idx % grid_size
        if idx in target_patches and idx in context_patches:
            grid_map[r, c] = [1.0, 0.5, 0.0]   # orange  = overlap (rare)
        elif idx in target_patches:
            grid_map[r, c] = [1.0, 0.2, 0.2]   # red     = target only
        elif idx in context_patches:
            grid_map[r, c] = [0.2, 0.6, 1.0]   # blue    = context only
        else:
            grid_map[r, c] = [0.85, 0.85, 0.85]  # grey   = unused

    # Convert tensor → numpy for plotting
    def to_np(t): return t.permute(1, 2, 0).numpy().clip(0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle("I-JEPA Masking Strategy", fontsize=14, fontweight='bold')

    axes[0].imshow(to_np(img_tensor))
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    axes[1].imshow(to_np(context_view))
    axes[1].set_title(f"Context View\n({len(context_patches)} patches visible)")
    axes[1].axis('off')

    axes[2].imshow(to_np(target_view))
    axes[2].set_title(f"Target View\n({len(target_patches)} patches to predict)")
    axes[2].axis('off')

    axes[3].imshow(grid_map)
    axes[3].set_title("Patch Map")
    axes[3].axis('off')

    # Legend
    legend = [
        mpatches.Patch(color=[0.2, 0.6, 1.0], label='Context (visible)'),
        mpatches.Patch(color=[1.0, 0.2, 0.2], label='Target (predict)'),
        mpatches.Patch(color=[0.85, 0.85, 0.85], label='Unused'),
    ]
    axes[3].legend(handles=legend, loc='lower center',
                   bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9)

    plt.tight_layout()
    plt.savefig("ijepa_mask.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved to ijepa_mask.png")


def generate_mask(image):
    # Resize to 224×224 and convert to tensor [3, 224, 224]
    img_tensor = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0

    # ── Generate masks ──
    target_patches, target_coords = create_target_masks()
    context_patches, context_coord = create_context_mask(target_patches)
    target_mask, context_mask = build_mask_tensors(target_patches, context_patches)

    # ── Print summary ──
    total = NUM_PATCHES ** 2
    print(f"Grid size        : {NUM_PATCHES}×{NUM_PATCHES} = {total} patches")
    print(f"Target patches   : {len(target_patches)} / {total} "
          f"({100*len(target_patches)/total:.1f}%)")
    print(f"Context patches  : {len(context_patches)} / {total} "
          f"({100*len(context_patches)/total:.1f}%)")
    print(f"Target mask      : {target_mask.shape}  dtype={target_mask.dtype}")
    print(f"Context mask     : {context_mask.shape}  dtype={context_mask.dtype}")

    # ── Visualise ──
    visualise_masks(img_tensor, target_patches, context_patches,
                    target_coords, context_coord)


def generate_anno_img_pair(image_folder_path, anno_folder_path):
    anno_img_pairs = []
    non_matching_annos = []
    non_matching_imgs = []

    for anno_path in glob(os.path.join(anno_folder_path, '*.txt')):
        anno_name = os.path.splitext(os.path.basename(anno_path))[0]
        img_path = os.path.join(image_folder_path, anno_name + '.jpg')
        if os.path.exists(img_path):
            anno_img_pairs.append((anno_path, img_path))
        else:
            non_matching_annos.append(anno_path)

    for img_path in glob(os.path.join(image_folder_path, '*.jpg')):
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        anno_path = os.path.join(anno_folder_path, img_name + '.txt')
        if not os.path.exists(anno_path):
            non_matching_imgs.append(anno_path)

    print(f'Found {len(anno_img_pairs)} annotation and image pairs')
    print(f'Following annotations have no matching images: {non_matching_annos}')
    print(f'Following images have no matching annotations: {non_matching_imgs}')

    return anno_img_pairs


class PretrainPatchDataset(Dataset):
    """
    Reads 224x224 image patches from the HDF5 produced by
    `dataset/convert_to_hdf5.py` and yields them as float CHW tensors
    in the [0, 1] range. Apply normalisation / mask sampling in the
    training loop, not here — masks must be re-sampled every epoch.

    The HDF5 file is opened lazily on the first `__getitem__` call so
    that each DataLoader worker gets its own h5py handle. h5py file
    handles are not picklable, so opening in `__init__` would break
    multi-worker loading.
    """

    def __init__(self, h5_path, dataset_key='patches'):
        self.h5_path = h5_path
        self.dataset_key = dataset_key
        self._h5 = None
        self._dset = None

        # Read length once without keeping the file open.
        with h5py.File(h5_path, 'r') as f:
            self._length = f[dataset_key].shape[0]

    def _ensure_open(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, 'r')
            self._dset = self._h5[self.dataset_key]

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        self._ensure_open()
        patch = self._dset[idx]                           # [H, W, 3] uint8 RGB
        tensor = torch.from_numpy(patch).permute(2, 0, 1)  # [3, H, W] uint8
        return tensor.float() / 255.0                      # [3, H, W] float in [0, 1]


class MaskGenerator:
    """
    Custom DataLoader `collate_fn` for I-JEPA pre-training.

    For each batch:
      1. Stacks per-sample image tensors into `[B, 3, H, W]`.
      2. Samples ONE set of (context block, M target blocks) and SHARES
         it across every sample in the batch — matches the original
         I-JEPA implementation. Sharing lets the predictor work on a
         uniform `[M, B, N_target]` index tensor without per-sample loops.
      3. Returns the stacked images plus index tensors the encoder /
         predictor will use to gather context patches and predict target
         patch embeddings.

    Block scale and aspect ratios are taken from the module-level
    TARGET_SCALE_*, TARGET_ASPECT_*, CONTEXT_SCALE_* constants (via
    `create_target_masks` / `create_context_mask`). Edit those to tune.
    """

    def __init__(
        self,
        grid_size=NUM_PATCHES,
        num_targets=NUM_TARGET_BLOCKS,
        max_resample=20,
    ):
        self.grid_size = grid_size
        self.num_targets = num_targets
        self.max_resample = max_resample

    def _sample_target_blocks(self):
        """
        Samples M target blocks and returns their per-block index sets.

        The predictor expects a uniform `[M, N_target]` tensor, so all M
        blocks must contribute the same number of patches. Retry sampling
        until sizes match; on retry exhaustion, truncate each block to the
        smallest size by random subsampling (paper behaviour — never blocks
        training).
        """
        per_block = []
        for _ in range(self.max_resample):
            _, block_coords = create_target_masks(self.grid_size, self.num_targets)
            per_block = [
                block_to_patches(r0, c0, r1, c1, self.grid_size)
                for (r0, c0, r1, c1) in block_coords
            ]
            if len({len(s) for s in per_block}) == 1:
                return per_block

        # Retry budget exhausted — truncate each block to the min size.
        min_size = min(len(s) for s in per_block)
        return [set(random.sample(sorted(s), min_size)) for s in per_block]

    def __call__(self, batch):
        images = torch.stack(batch, dim=0)                  # [B, 3, H, W]
        B = images.shape[0]

        per_block_targets = self._sample_target_blocks()
        target_union = set().union(*per_block_targets)

        context_patches, _ = create_context_mask(target_union, self.grid_size)

        # Sets → long tensors
        context_idx = torch.tensor(sorted(context_patches), dtype=torch.long)
        target_idx = torch.stack([
            torch.tensor(sorted(s), dtype=torch.long)
            for s in per_block_targets
        ], dim=0)                                           # [M, N_target]

        # Add the explicit batch dim by broadcasting (no extra memory)
        context_indices = context_idx.unsqueeze(0).expand(B, -1)        # [B, N_context]
        target_indices = target_idx.unsqueeze(1).expand(-1, B, -1)     # [M, B, N_target]

        return images, context_indices, target_indices


def extract_images(img, patch_size):
    """
    Tiles an image into non-overlapping square images.

    Trailing pixels that don't fill a full patch are dropped. For VisDrone
    images (~2000×1500) this yields roughly 8×6 = 48 images per image.

    Args:
        img         : [H, W, 3] numpy array (BGR or RGB)
        patch_size  : (height, width)

    Returns:
        images : [N, patch_size, patch_size, 3] numpy array
        coords  : list of (y0, x0) top-left corners in the source image
    """
    h, w = img.shape[:2]
    n_rows = h // patch_size[0]
    n_cols = w // patch_size[1]

    images = []
    coords = []
    for r in range(n_rows):
        for c in range(n_cols):
            y0 = r * patch_size[0]
            x0 = c * patch_size[1]
            images.append(img[y0:y0 + patch_size[0], x0:x0 + patch_size[1]])
            coords.append((y0, x0))

    return np.stack(images, axis=0), coords


def generate_show_single_img(image_folder_path, anno_folder_path):
    anno_img_pairs = generate_anno_img_pair(image_folder_path, anno_folder_path)
    anno_path, img_path = random.choice(anno_img_pairs)

    # with open(anno_path, 'r') as f:
    #   img_annoes = f.read().splitlines()

    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    images, coords = extract_images(img_rgb, patch_size=IMG_SIZE)
    print(f'Source image shape : {img_rgb.shape}')
    print(f'Extracted images  : {images.shape}  ({len(coords)} crops)')

    generate_mask(images[0, ...])


def generate_hdf5_imgs(image_folder_path, output_path):
    """
    Walks every .jpg in `image_folder_path`, tiles each image into
    non-overlapping IMG_SIZE crops via `extract_images`, and appends them
    to a single uint8 dataset `patches` of shape [N, H, W, 3] (RGB) in
    the output HDF5.
    """
    img_paths = sorted(glob(os.path.join(image_folder_path, '*.jpg')))
    if not img_paths:
        raise FileNotFoundError(f'No .jpg images found in {image_folder_path}')
    print(f'Found {len(img_paths)} source images in {image_folder_path}')

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with h5py.File(output_path, 'w') as h5:
        dset = h5.create_dataset(
            'patches',
            shape=(0, IMG_SIZE[0], IMG_SIZE[1], 3),
            maxshape=(None, IMG_SIZE[0], IMG_SIZE[1], 3),
            dtype=np.uint8,
            chunks=(1, IMG_SIZE[0], IMG_SIZE[1], 3),
        )
        dset.attrs['patch_size'] = IMG_SIZE[0]
        dset.attrs['layout'] = 'NHWC_RGB_uint8'

        total = 0
        for i, img_path in enumerate(img_paths):
            img = cv2.imread(img_path)
            if img is None:
                print(f'  ! skip unreadable image: {img_path}')
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            patches, _ = extract_images(img, patch_size=IMG_SIZE)
            if len(patches) == 0:
                continue

            n = len(patches)
            dset.resize(total + n, axis=0)
            dset[total:total + n] = patches
            total += n

            if (i + 1) % 50 == 0:
                print(f'  [{i + 1:>5}/{len(img_paths)}]  '
                      f'{total} patches written so far')

    print(f'Done. Wrote {total} patches of {IMG_SIZE[0]}x{IMG_SIZE[1]} '
          f'to {output_path}')


def test_pretrain_loader():
    """
    End-to-end test of PretrainPatchDataset + MaskGenerator. Self-contained:
    builds a synthetic HDF5 fixture in a temp folder via generate_hdf5_imgs,
    exercises the reader and the collator under both single- and multi-worker
    DataLoader settings, then tears the fixture down.

    The multi-worker run is the only test that catches regressions in the
    lazy h5 handle pattern — h5py.File handles are not picklable, so opening
    in __init__ would silently break num_workers > 0 here.
    """
    import shutil
    import tempfile

    N_FIXTURE = 8                              # 224x224 source images → 1 patch each
    BATCH = 4

    tmp = tempfile.mkdtemp()
    try:
        # ── 1. Build a synthetic HDF5 fixture ──
        imgs_dir = os.path.join(tmp, 'imgs')
        os.makedirs(imgs_dir)
        for i in range(N_FIXTURE):
            cv2.imwrite(
                os.path.join(imgs_dir, f'fake_{i}.jpg'),
                np.random.randint(0, 256, (IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.uint8),
            )
        h5_path = os.path.join(tmp, 'pretrain.h5')
        generate_hdf5_imgs(imgs_dir, h5_path)
        print()

        # ── 2. PretrainPatchDataset basics ──
        ds = PretrainPatchDataset(h5_path)
        assert len(ds) == N_FIXTURE, f'expected {N_FIXTURE} patches, got {len(ds)}'
        assert ds._h5 is None, 'h5 handle should be lazy (not opened in __init__)'

        sample = ds[0]
        assert sample.shape == (3, IMG_SIZE[0], IMG_SIZE[1])
        assert sample.dtype == torch.float32
        assert 0.0 <= float(sample.min()) <= float(sample.max()) <= 1.0
        assert ds._h5 is not None, 'h5 handle should open on first __getitem__'
        print(f'PASS  PretrainPatchDataset: len={len(ds)}, '
              f'sample.shape={tuple(sample.shape)}, '
              f'range=[{float(sample.min()):.3f}, {float(sample.max()):.3f}]')

        # ── 3. DataLoader with default collate (no masks, sanity check) ──
        loader = DataLoader(ds, batch_size=BATCH, num_workers=0)
        imgs = next(iter(loader))
        assert imgs.shape == (BATCH, 3, IMG_SIZE[0], IMG_SIZE[1])
        print(f'PASS  DataLoader (default collate): {tuple(imgs.shape)}')

        # ── 4. DataLoader + MaskGenerator, single-process ──
        loader = DataLoader(ds, batch_size=BATCH, num_workers=0,
                            collate_fn=MaskGenerator())
        imgs, ctx, tgt = next(iter(loader))

        assert imgs.shape == (BATCH, 3, IMG_SIZE[0], IMG_SIZE[1])
        assert imgs.dtype == torch.float32
        assert ctx.shape[0] == BATCH and ctx.dtype == torch.long
        assert tgt.shape[:2] == (NUM_TARGET_BLOCKS, BATCH) and tgt.dtype == torch.long
        assert tgt.shape[2] > 0, 'equal-size enforcement gave empty target blocks'

        total = NUM_PATCHES ** 2
        assert int(ctx.min()) >= 0 and int(ctx.max()) < total
        assert int(tgt.min()) >= 0 and int(tgt.max()) < total

        ctx0 = set(ctx[0].tolist())
        tgt0 = set(tgt[:, 0, :].flatten().tolist())
        assert ctx0.isdisjoint(tgt0), 'collator leaked target patches into context'

        assert torch.equal(ctx[0], ctx[-1]), 'context not shared across batch'
        assert torch.equal(tgt[:, 0, :], tgt[:, -1, :]), 'targets not shared across batch'

        print(f'PASS  MaskGenerator (workers=0): '
              f'imgs={tuple(imgs.shape)}, ctx={tuple(ctx.shape)}, tgt={tuple(tgt.shape)}')

        # ── 4b. Visualise: convert patch indices back to pixel-level masks ──
        #
        # MaskGenerator returns long index tensors over the patch grid (one entry
        # per patch token). To see the masks on the actual image we project them
        # back to a [NUM_PATCHES**2] bool tensor via build_mask_tensors, then use
        # apply_mask_to_image to fill (or KEEP) the corresponding 16x16 pixel
        # blocks.
        sample_img = imgs[0]                                            # [3, H, W]
        ctx_set = set(ctx[0].tolist())
        tgt_set = set(tgt[:, 0, :].flatten().tolist())
        tgt_bool, ctx_bool = build_mask_tensors(tgt_set, ctx_set)

        # apply_mask_to_image fills patches WHERE the mask is True. To SHOW the
        # context (or target) patches we invert the bool mask so non-selected
        # patches are blacked out instead.
        context_view = apply_mask_to_image(sample_img, ~ctx_bool, fill_value=0.0)
        target_view = apply_mask_to_image(sample_img, ~tgt_bool, fill_value=0.0)

        # to_np = lambda t: t.permute(1, 2, 0).numpy().clip(0, 1)
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        fig.suptitle('Sample batch[0] — context + target masks projected to pixels',
                     fontweight='bold')
        axes[0].imshow(sample_img.permute(1, 2, 0).numpy().clip(0, 1))
        axes[0].set_title('Original')
        axes[0].axis('off')
        axes[1].imshow(context_view.permute(1, 2, 0).numpy().clip(0, 1))
        axes[1].set_title(f'Context ({len(ctx_set)} patches)')
        axes[1].axis('off')
        axes[2].imshow(target_view.permute(1, 2, 0).numpy().clip(0, 1))
        axes[2].set_title(f'Target ({len(tgt_set)} patches)')
        axes[2].axis('off')
        plt.tight_layout()
        plt.savefig('test_loader_masks.png', dpi=120, bbox_inches='tight')
        print('PASS  Visualisation saved to test_loader_masks.png')
        plt.show()

        # ── 5. DataLoader + MaskGenerator, multi-process (lazy h5 handle survives pickling) ──
        ds2 = PretrainPatchDataset(h5_path)
        loader = DataLoader(ds2, batch_size=BATCH, num_workers=2,
                            collate_fn=MaskGenerator())
        imgs, ctx, tgt = next(iter(loader))
        assert imgs.shape == (BATCH, 3, IMG_SIZE[0], IMG_SIZE[1])
        print('PASS  MaskGenerator (workers=2): h5 handle survives pickling')

        print('\nAll PretrainPatchDataset + MaskGenerator tests passed.')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description='Generate pre-train dataset')
    parser.add_argument(
        '--images_folder', type=str,  # required=True,
        default=REPO_ROOT.parent / 'VisDrone2019-DET-train/images',
        help='Path to folder containing dataset images')
    parser.add_argument(
        '--anno_folder', type=str,  # required=True,
        default=REPO_ROOT.parent / 'VisDrone2019-DET-train/annotations',
        help='Path to folder containing dataset annotations')
    parser.add_argument(
        '--output', type=str,
        default=REPO_ROOT / 'data/pretrain.h5',
        help='Path to output HDF5 file (used in --mode hdf5)')
    parser.add_argument(
        '--mode', type=str, default='hdf5',
        help='Sets the mode to either test or generate, to test the '
             'pretrain masking or generate dataset')
    parser.add_argument(
        '--device', type=str, default=None,
        help='Device to use (cuda/cpu)')
    args = parser.parse_args()

    if args.mode == 'test':
        generate_show_single_img(args.images_folder, args.anno_folder)
    elif args.mode == 'hdf5':
        generate_hdf5_imgs(args.images_folder, args.output)
    elif args.mode == 'test_loader':
        test_pretrain_loader()


if __name__ == "__main__":
    main()

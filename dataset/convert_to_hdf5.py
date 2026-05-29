"""
Build the I-JEPA pre-training HDF5.

Tiles every VisDrone image in `--images_folder` into non-overlapping
square patches (default 224x224) and writes them to a single uint8
dataset `patches` of shape [N, H, W, 3] (RGB) in the output HDF5.

Run from the repo root:
    python dataset/convert_to_hdf5.py \
        --images_folder /path/to/VisDrone2019-DET-train/images \
        --output pretrain.h5
"""

from config import IMG_SIZE
import argparse
from glob import glob
import os
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


PATCH_SIZE = IMG_SIZE[0]   # crop side (image size, not ViT patch size)


def extract_patches(img, patch_size=PATCH_SIZE):
    """
    Tiles an image into non-overlapping square patches.

    Trailing pixels that don't fill a full patch are dropped.

    Args:
        img         : [H, W, 3] uint8 numpy array
        patch_size  : side length of each patch in pixels

    Returns:
        [N, patch_size, patch_size, 3] uint8 numpy array (empty if the
        image is smaller than one patch in either dimension)
    """
    h, w = img.shape[:2]
    n_rows, n_cols = h // patch_size, w // patch_size
    if n_rows == 0 or n_cols == 0:
        return np.empty((0, patch_size, patch_size, 3), dtype=np.uint8)

    patches = []
    for r in range(n_rows):
        for c in range(n_cols):
            y0, x0 = r * patch_size, c * patch_size
            patches.append(img[y0:y0 + patch_size, x0:x0 + patch_size])
    return np.stack(patches, axis=0)


def build_pretrain_h5(images_folder, output_path, patch_size=PATCH_SIZE):
    img_paths = sorted(glob(os.path.join(images_folder, '*.jpg')))
    if not img_paths:
        raise FileNotFoundError(f'No .jpg images found in {images_folder}')
    print(f'Found {len(img_paths)} source images in {images_folder}')

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with h5py.File(output_path, 'w') as h5:
        dset = h5.create_dataset(
            'patches',
            shape=(0, patch_size, patch_size, 3),
            maxshape=(None, patch_size, patch_size, 3),
            dtype=np.uint8,
            chunks=(1, patch_size, patch_size, 3),
        )
        dset.attrs['patch_size'] = patch_size
        dset.attrs['layout'] = 'NHWC_RGB_uint8'

        total = 0
        for i, img_path in enumerate(img_paths):
            img = cv2.imread(img_path)
            if img is None:
                print(f'  ! skip unreadable image: {img_path}')
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            patches = extract_patches(img, patch_size=patch_size)
            if len(patches) == 0:
                continue

            n = len(patches)
            dset.resize(total + n, axis=0)
            dset[total:total + n] = patches
            total += n

            if (i + 1) % 50 == 0:
                print(f'  [{i + 1:>5}/{len(img_paths)}]  '
                      f'{total} patches written so far')

    print(f'Done. Wrote {total} patches of {patch_size}x{patch_size} '
          f'to {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Tile VisDrone images into patches and save to HDF5')
    parser.add_argument('--images_folder', type=str,
                        default=REPO_ROOT.parent / 'VisDrone2019-DET-train/images',
                        help='Folder of source .jpg images')
    parser.add_argument('--output', type=str, default='pretrain.h5',
                        help='Path to output HDF5 file')
    parser.add_argument('--patch_size', type=int, default=PATCH_SIZE,
                        help='Square patch side length in pixels')
    args = parser.parse_args()

    build_pretrain_h5(args.images_folder, args.output, args.patch_size)


if __name__ == '__main__':
    main()

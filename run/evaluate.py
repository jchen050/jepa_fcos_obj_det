#!/usr/bin/env python3
"""
COCO-style mAP evaluation for the I-JEPA + FCOS detector (ONNX Runtime).

Runs tiled ONNX inference on every image in a VisDrone-format test set
(an `images/` folder of .jpg frames alongside an `annotations/` folder of
matching .txt files in the VisDrone-DET schema) and reports the standard
COCO detection metrics via `pycocotools`:

  AP @[ IoU=0.50:0.95 ]   (primary metric — averaged across IoU thresholds)
  AP @[ IoU=0.50 ]        (PASCAL VOC style)
  AP @[ IoU=0.75 ]
  AP small / medium / large
  AR @ max-detections 1 / 10 / 100
  Per-class AP @[ IoU=0.50:0.95 ]

VisDrone's `cat 0` ("ignored") and `cat 11` ("others") are dropped from
both ground truth and predictions, and `cat 1..10` is re-indexed to
`0..9` — matching the training-time remap in
`dataset/ijepafcos_dataset.py` so the model's class ids line up with the
ground truth.

Run from the repo root, e.g.:

  python run/evaluate.py \
      --model onnx_model/fcos_full_train/run_20260518_175548.onnx \
      --test-dir ~/github_repos/fcos/VisDrone2019-DET-test
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# Allow `python run/evaluate.py` from the repo root to import siblings.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import ANNO_CLASSES
from run.inference import DEFAULT_CLASS_NAMES, OnnxFCOSDetector

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# =============================================================================
# VisDrone -> COCO ground truth
# =============================================================================

def _parse_visdrone_line(line: str):
    """Parse one VisDrone annotation line.

    Schema: `left, top, w, h, score, cat, trunc, occ`.

    Returns `(x, y, w, h, fcos_class_id)` with VisDrone cat 1..10 re-indexed
    to 0..9, or `None` if the row is an ignore-region / dropped class /
    degenerate box. This must match `parse_visdrone_annotation` in
    `dataset/ijepafcos_dataset.py` so GT and predictions live in the same
    label space.
    """
    line = line.strip().rstrip(',')
    if not line:
        return None
    parts = line.split(',')
    if len(parts) < 8:
        return None
    try:
        left, top, w, h, score, cat = (int(p) for p in parts[:6])
    except ValueError:
        return None
    if score == 0 or cat == 0 or cat == len(ANNO_CLASSES) - 1:
        return None
    if w <= 0 or h <= 0:
        return None
    return left, top, w, h, cat - 1


def build_coco_gt(
    images_dir: Path,
    annotations_dir: Path,
    class_names: List[str],
) -> Tuple[Dict, List[Tuple[int, Path]]]:
    """Build a COCO-format ground-truth dict from VisDrone-DET files.

    Returns:
      coco_gt: dict with `images`, `annotations`, `categories` (COCO schema).
      image_index: list of `(image_id, image_path)` in the same order as
        `coco_gt['images']` — caller iterates this for inference.
    """
    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
    )
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    images: List[Dict] = []
    annotations: List[Dict] = []
    image_index: List[Tuple[int, Path]] = []
    ann_id = 1

    for image_id, img_path in enumerate(image_paths, start=1):
        # Use OpenCV (not PIL) for consistency with the inference path.
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"  Warning: could not read {img_path.name}, skipping")
            continue
        height, width = frame.shape[:2]

        images.append({
            'id': image_id,
            'file_name': img_path.name,
            'width': width,
            'height': height,
        })
        image_index.append((image_id, img_path))

        anno_path = annotations_dir / (img_path.stem + '.txt')
        if not anno_path.exists():
            continue

        with open(anno_path, 'r') as f:
            for raw in f:
                parsed = _parse_visdrone_line(raw)
                if parsed is None:
                    continue
                x, y, w, h, cls = parsed
                annotations.append({
                    'id': ann_id,
                    'image_id': image_id,
                    'category_id': cls,
                    'bbox': [float(x), float(y), float(w), float(h)],
                    'area': float(w * h),
                    'iscrowd': 0,
                })
                ann_id += 1

    categories = [
        {'id': i, 'name': name} for i, name in enumerate(class_names)
    ]

    coco_gt = {
        'images': images,
        'annotations': annotations,
        'categories': categories,
    }
    return coco_gt, image_index


# =============================================================================
# Predictions
# =============================================================================

def detections_to_coco(
    image_id: int,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
) -> List[Dict]:
    """Convert one image's detections to COCO results entries.

    COCO expects `bbox = [x, y, w, h]` (top-left + size, not corners).
    """
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    out = []
    for i in range(len(boxes)):
        out.append({
            'image_id': int(image_id),
            'category_id': int(labels[i]),
            'bbox': [float(x1[i]), float(y1[i]), float(w[i]), float(h[i])],
            'score': float(scores[i]),
        })
    return out


# =============================================================================
# Reporting
# =============================================================================

def print_per_class_ap(
    coco_eval: COCOeval, class_names: List[str]
) -> None:
    """Print per-class AP @[ IoU=0.50:0.95 ] from a finished COCOeval run.

    `coco_eval.eval['precision']` has shape (T, R, K, A, M):
      T=10 IoU thresholds, R=101 recall thresholds, K=#categories,
      A=4 area ranges (all/small/medium/large), M=3 max-dets (1/10/100).
    Averaging over T, R for `area=all (A=0)`, `max_dets=100 (M=2)` gives
    the standard per-class AP.
    """
    precision = coco_eval.eval.get('precision')
    if precision is None:
        return

    print("\nPer-class AP @[ IoU=0.50:0.95 | area=all | maxDets=100 ]:")
    print("-" * 50)
    for k, name in enumerate(class_names):
        p = precision[:, :, k, 0, 2]
        valid = p[p > -1]
        ap = float(valid.mean()) if valid.size else float('nan')
        print(f"  {name:<18s} {ap:>7.4f}")
    print("-" * 50)


# =============================================================================
# Main
# =============================================================================

def evaluate(
    model_path: str,
    test_dir: Path,
    output_dir: Path,
    score_thresh: float,
    nms_thresh: float,
    tile_overlap: float,
    batch_size: int,
    device: str,
    max_images: int,
) -> Dict[str, float]:
    """Run inference on the test set and report COCO metrics."""
    images_dir = test_dir / 'images'
    annotations_dir = test_dir / 'annotations'
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images dir: {images_dir}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Missing annotations dir: {annotations_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Use the same VisDrone class names the training pipeline keeps —
    # cat 1..10, after dropping "ignored" and "others".
    class_names = DEFAULT_CLASS_NAMES

    print(f"\nBuilding COCO ground truth from:")
    print(f"  Images:      {images_dir}")
    print(f"  Annotations: {annotations_dir}")
    coco_gt_dict, image_index = build_coco_gt(
        images_dir, annotations_dir, class_names
    )

    if max_images > 0 and max_images < len(image_index):
        keep_ids = {iid for iid, _ in image_index[:max_images]}
        coco_gt_dict['images'] = [
            im for im in coco_gt_dict['images'] if im['id'] in keep_ids
        ]
        coco_gt_dict['annotations'] = [
            a for a in coco_gt_dict['annotations']
            if a['image_id'] in keep_ids
        ]
        image_index = image_index[:max_images]
        print(f"  Limiting evaluation to first {max_images} images")

    print(f"  Images:      {len(coco_gt_dict['images'])}")
    print(f"  Annotations: {len(coco_gt_dict['annotations'])}")

    gt_path = output_dir / 'gt.json'
    with open(gt_path, 'w') as f:
        json.dump(coco_gt_dict, f)
    print(f"  GT saved:    {gt_path}")

    # COCO mAP integrates the PR curve, so we want a uniformly low floor
    # across every class — the tuned per-class thresholds in
    # `inference_thresholds.toml` are for visualisation, not evaluation.
    # OnnxFCOSDetector now expects a per-class array.
    per_class_thresh = np.full(
        len(class_names), score_thresh, dtype=np.float32
    )

    detector = OnnxFCOSDetector(
        model_path=model_path,
        device=device,
        score_thresh=per_class_thresh,
        nms_thresh=nms_thresh,
        tile_overlap=tile_overlap,
        batch_size=batch_size,
    )

    print(f"\nRunning inference on {len(image_index)} images...")
    results: List[Dict] = []
    total_time = 0.0
    for image_id, img_path in tqdm(image_index, ncols=80):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        t0 = time.perf_counter()
        boxes, scores, labels = detector.predict(frame)
        total_time += time.perf_counter() - t0
        results.extend(
            detections_to_coco(image_id, boxes, scores, labels)
        )

    avg_ms = (total_time / max(1, len(image_index))) * 1000
    print(f"\nInference complete:")
    print(f"  Detections:  {len(results)}")
    print(f"  Avg time:    {avg_ms:.1f} ms/image")
    if avg_ms > 0:
        print(f"  Throughput:  {1000 / avg_ms:.2f} FPS")

    results_path = output_dir / 'detections.json'
    with open(results_path, 'w') as f:
        json.dump(results, f)
    print(f"  Saved:       {results_path}")

    if not results:
        print("\nNo detections produced — skipping COCO evaluation.")
        return {}

    # pycocotools is chatty by default — silence its load output.
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        coco_dt = coco_gt.loadRes(str(results_path))

    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    print("\nCOCO evaluation:")
    coco_eval.summarize()

    print_per_class_ap(coco_eval, class_names)

    # Names mirror the order COCOeval prints in `summarize()`.
    metric_names = [
        'AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
        'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl',
    ]
    summary = {n: float(v) for n, v in zip(metric_names, coco_eval.stats)}

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description='COCO-mAP evaluation for the ONNX FCOS detector on a '
                    'VisDrone-format test set'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the exported ONNX model (.onnx)')
    parser.add_argument(
        '--test-dir', type=str,
        default=str(Path.home() / 'github_repos/fcos/VisDrone2019-DET-test'),
        help='VisDrone-format test dir (must contain images/ and '
             'annotations/ subfolders)'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Where to write gt.json / detections.json / summary.json '
             '(default: runs/eval/run_<timestamp>/)'
    )
    parser.add_argument('--score-thresh', type=float, default=0.05,
                        help='Detection score floor (default 0.05 — COCO '
                             'mAP rewards keeping low-score detections so '
                             'the PR curve can extend to high recall)')
    parser.add_argument('--nms-thresh', type=float, default=0.5,
                        help='NMS IoU threshold')
    parser.add_argument('--tile-overlap', type=float, default=0.2,
                        help='Fractional overlap between adjacent 224x224 '
                             'tiles, in [0, 1)')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Tiles per ONNX call (requires a model '
                             'exported with --dynamic-batch)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--max-images', type=int, default=0,
                        help='Evaluate only the first N images (0 = all) — '
                             'useful for quick smoke tests')
    args = parser.parse_args()

    if args.output_dir is None:
        ts = time.strftime('%Y%m%d_%H%M%S')
        output_dir = REPO_ROOT / 'runs' / 'eval' / f'run_{ts}'
    else:
        output_dir = Path(args.output_dir)

    evaluate(
        model_path=args.model,
        test_dir=Path(os.path.expanduser(args.test_dir)),
        output_dir=output_dir,
        score_thresh=args.score_thresh,
        nms_thresh=args.nms_thresh,
        tile_overlap=args.tile_overlap,
        batch_size=args.batch_size,
        device=args.device,
        max_images=args.max_images,
    )


if __name__ == '__main__':
    main()

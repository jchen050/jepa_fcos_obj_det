#!/usr/bin/env python3
"""
Tune per-class score thresholds with skopt.gp_minimize.

The detector exposes 10 per-class score thresholds (one per VisDrone
FCOS class), loaded by `run/inference.py` from
`run/inference_thresholds.toml`. This script searches that 10-D space
with Bayesian optimisation to maximise COCO AP @[ IoU 0.50:0.95 ] on a
held-out VisDrone test set, then writes the winning thresholds back to
the TOML so subsequent inference runs pick them up automatically.

The expensive part — running tiled ONNX inference on every test image —
is done ONCE, with a near-zero score floor, and the per-image detections
are cached in memory. Each gp_minimize trial then just re-filters the
cache by its candidate per-class thresholds and re-runs the (cheap)
COCO eval. This works because per-class NMS is monotone in the input
set: raising the per-class floor after NMS yields the same surviving
boxes as raising it before NMS.

Run from the repo root, e.g.:

  python model/thresh_tuning.py \\
      --model onnx_model/fcos_full_train/run_20260518_175548.onnx \\
      --test-dir ~/github_repos/fcos/VisDrone2019-DET-test \\
      --n-calls 60 --max-images 200
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from skopt import gp_minimize
from skopt.space import Real
from tqdm import tqdm

# Allow `python model/thresh_tuning.py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run.evaluate import build_coco_gt, detections_to_coco
from run.inference import (
    DEFAULT_CLASS_NAMES,
    DEFAULT_THRESHOLDS_PATH,
    OnnxFCOSDetector,
)

CachedDetections = List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]


# =============================================================================
# Precompute
# =============================================================================

def precompute_detections(
    detector: OnnxFCOSDetector,
    image_index: List[Tuple[int, Path]],
) -> CachedDetections:
    """Run the detector once per image and cache (boxes, scores, labels).

    Detector must already be configured at the precompute floor — every
    trial threshold must be >= that floor for the cache to remain a
    superset of the trial's surviving detections.
    """
    cache: CachedDetections = []
    for image_id, img_path in tqdm(image_index, desc='precompute', ncols=80):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        boxes, scores, labels = detector.predict(frame)
        cache.append((image_id, boxes, scores, labels))
    return cache


# =============================================================================
# Per-trial evaluation
# =============================================================================

def evaluate_thresholds(
    score_thresh: np.ndarray,
    cache: CachedDetections,
    coco_gt: COCO,
    tmp_results_path: Path,
) -> float:
    """Score a candidate threshold vector. Returns AP @ IoU 0.50:0.95."""
    results: List[dict] = []
    for image_id, boxes, scores, labels in cache:
        if len(boxes) == 0:
            continue
        keep = scores > score_thresh[labels]
        if not keep.any():
            continue
        results.extend(detections_to_coco(
            image_id, boxes[keep], scores[keep], labels[keep]
        ))

    if not results:
        return 0.0

    with open(tmp_results_path, 'w') as f:
        json.dump(results, f)

    # pycocotools prints a banner from loadRes / evaluate / accumulate /
    # summarize — silence all of them.
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(str(tmp_results_path))
        coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    # When every surviving box is a false positive, pycocotools fills the
    # precision array with -1 and stats[0] becomes NaN. gp_minimize's GP
    # surrogate cannot fit a NaN — coerce to the worst valid score so the
    # optimiser learns to avoid this region.
    ap = float(coco_eval.stats[0])
    return ap if np.isfinite(ap) else 0.0


# =============================================================================
# Output
# =============================================================================

def write_thresholds(path: Path, thresholds: np.ndarray) -> None:
    """Overwrite the per-class thresholds TOML with the tuned values.

    Matches the schema `run/inference.py:load_thresholds()` expects:
    a top-level `[score_thresh]` table keyed by FCOS class name.
    """
    width = max(
        len(f'"{n}"' if '-' in n else n) for n in DEFAULT_CLASS_NAMES
    )
    lines = [
        "# Per-class minimum confidence — written by "
        "model/thresh_tuning.py.",
        "# Re-running the tuner will overwrite this file.",
        "",
        "[score_thresh]",
    ]
    for name, thresh in zip(DEFAULT_CLASS_NAMES, thresholds):
        # awning-tricycle has a hyphen → must be quoted in TOML.
        key = f'"{name}"' if '-' in name else name
        lines.append(f"{key:<{width}s} = {thresh:.4f}")
    path.write_text("\n".join(lines) + "\n")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Bayesian per-class threshold tuner '
                    '(skopt.gp_minimize) for the ONNX FCOS detector'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the exported ONNX model (.onnx)')
    parser.add_argument(
        '--test-dir', type=str,
        default=str(Path.home() / 'github_repos/fcos/VisDrone2019-DET-test'),
        help='VisDrone-format test dir (images/ + annotations/)'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Where to write the trial log and gt.json '
             '(default: runs/thresh_tuning/run_<timestamp>/)'
    )
    parser.add_argument(
        '--thresholds-out', type=str,
        default=str(DEFAULT_THRESHOLDS_PATH),
        help='Where to write the tuned thresholds TOML — defaults to '
             'the file inference.py loads from'
    )
    parser.add_argument('--n-calls', type=int, default=50,
                        help='Total gp_minimize budget (incl. initial)')
    parser.add_argument('--n-initial-points', type=int, default=10,
                        help='Random samples before the GP surrogate '
                             'takes over')
    parser.add_argument(
        '--precompute-floor', type=float, default=0.01,
        help='Score floor for the single precompute inference pass; '
             'no trial may probe a threshold below this'
    )
    parser.add_argument(
        '--threshold-min', type=float, default=0.05,
        help='Lower bound for each per-class threshold (must be >= '
             '--precompute-floor)'
    )
    parser.add_argument(
        '--threshold-max', type=float, default=0.90,
        help='Upper bound for each per-class threshold'
    )
    parser.add_argument(
        '--anchor-x0', type=float, default=0.30,
        help='Seed gp_minimize with one explicit point at this uniform '
             'value to anchor the search near the current default'
    )
    parser.add_argument('--nms-thresh', type=float, default=0.5)
    parser.add_argument('--tile-overlap', type=float, default=0.2)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument(
        '--max-images', type=int, default=0,
        help='Cap the precompute set (0 = use every image)'
    )
    parser.add_argument(
        '--seed', type=int, default=0,
        help='RNG seed for gp_minimize'
    )
    args = parser.parse_args()

    if args.threshold_min < args.precompute_floor:
        raise SystemExit(
            f"--threshold-min ({args.threshold_min}) must be >= "
            f"--precompute-floor ({args.precompute_floor}) — otherwise "
            f"the cache is not a valid superset for the trial filter."
        )

    if args.output_dir is None:
        ts = time.strftime('%Y%m%d_%H%M%S')
        output_dir = REPO_ROOT / 'runs' / 'thresh_tuning' / f'run_{ts}'
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_dir = Path(os.path.expanduser(args.test_dir))
    images_dir = test_dir / 'images'
    annotations_dir = test_dir / 'annotations'
    if not images_dir.is_dir():
        raise SystemExit(f"Missing images dir: {images_dir}")
    if not annotations_dir.is_dir():
        raise SystemExit(f"Missing annotations dir: {annotations_dir}")

    # ----- Ground truth -----
    print("\nBuilding COCO ground truth...")
    coco_gt_dict, image_index = build_coco_gt(
        images_dir, annotations_dir, DEFAULT_CLASS_NAMES
    )

    if args.max_images > 0 and args.max_images < len(image_index):
        keep_ids = {iid for iid, _ in image_index[:args.max_images]}
        coco_gt_dict['images'] = [
            im for im in coco_gt_dict['images'] if im['id'] in keep_ids
        ]
        coco_gt_dict['annotations'] = [
            a for a in coco_gt_dict['annotations']
            if a['image_id'] in keep_ids
        ]
        image_index = image_index[:args.max_images]
        print(f"  Capped to {args.max_images} images")

    print(f"  Images:      {len(coco_gt_dict['images'])}")
    print(f"  Annotations: {len(coco_gt_dict['annotations'])}")

    gt_path = output_dir / 'gt.json'
    with open(gt_path, 'w') as f:
        json.dump(coco_gt_dict, f)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))

    # ----- Precompute -----
    print(f"\nPrecomputing detections at floor={args.precompute_floor}...")
    floor = np.full(
        len(DEFAULT_CLASS_NAMES), args.precompute_floor, dtype=np.float32
    )
    detector = OnnxFCOSDetector(
        model_path=args.model,
        device=args.device,
        score_thresh=floor,
        nms_thresh=args.nms_thresh,
        tile_overlap=args.tile_overlap,
        batch_size=args.batch_size,
    )
    cache = precompute_detections(detector, image_index)
    total_det = sum(len(b) for _, b, _, _ in cache)
    print(f"  Cached {total_det} detections across {len(cache)} images")

    # ----- GP minimisation -----
    tmp_results_path = output_dir / '_trial_results.json'
    trial_log: List[dict] = []

    def objective(params: List[float]) -> float:
        score_thresh = np.asarray(params, dtype=np.float32)
        ap = evaluate_thresholds(
            score_thresh, cache, coco_gt, tmp_results_path
        )
        trial_log.append({
            'thresholds': [float(p) for p in params],
            'ap': ap,
        })
        print(f"  trial {len(trial_log):>3d}: AP={ap:.4f}")
        return -ap

    space = [
        Real(args.threshold_min, args.threshold_max, name=name)
        for name in DEFAULT_CLASS_NAMES
    ]

    x0 = None
    if args.anchor_x0 is not None:
        anchor = max(args.threshold_min,
                     min(args.threshold_max, args.anchor_x0))
        x0 = [[anchor] * len(DEFAULT_CLASS_NAMES)]

    print(f"\nRunning gp_minimize "
          f"(n_calls={args.n_calls}, n_initial={args.n_initial_points})...")
    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=args.n_calls,
        n_initial_points=args.n_initial_points,
        x0=x0,
        random_state=args.seed,
        acq_func='EI',
    )

    best = np.asarray(result.x, dtype=np.float32)
    best_ap = -float(result.fun)

    print(f"\nBest AP @[ IoU=0.50:0.95 ]: {best_ap:.4f}")
    print("Best per-class thresholds:")
    for name, thresh in zip(DEFAULT_CLASS_NAMES, best):
        print(f"  {name:<18s} {thresh:.4f}")

    # ----- Persist -----
    trials_path = output_dir / 'trials.json'
    with open(trials_path, 'w') as f:
        json.dump({
            'model': args.model,
            'test_dir': str(test_dir),
            'best_ap': best_ap,
            'best_thresholds': {
                name: float(t)
                for name, t in zip(DEFAULT_CLASS_NAMES, best)
            },
            'config': {
                'n_calls': args.n_calls,
                'n_initial_points': args.n_initial_points,
                'threshold_min': args.threshold_min,
                'threshold_max': args.threshold_max,
                'precompute_floor': args.precompute_floor,
                'nms_thresh': args.nms_thresh,
                'tile_overlap': args.tile_overlap,
                'max_images': args.max_images,
                'seed': args.seed,
            },
            'trials': trial_log,
        }, f, indent=2)
    print(f"\nTrial log saved: {trials_path}")

    thresholds_out = Path(args.thresholds_out)
    thresholds_out.parent.mkdir(parents=True, exist_ok=True)
    write_thresholds(thresholds_out, best)
    print(f"Tuned thresholds written: {thresholds_out}")

    if tmp_results_path.exists():
        tmp_results_path.unlink()


if __name__ == '__main__':
    main()

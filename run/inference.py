#!/usr/bin/env python3
"""
Inference script for the I-JEPA + FCOS detector (ONNX Runtime).

This script loads an exported ONNX model (see `model/convert.py`) and runs
detection on an image, a video file, or a webcam stream.

The ViT backbone has fixed 224x224 positional embeddings, so the network
can only ever see a single 224x224 tile. To detect objects in a larger
frame without down-scaling small objects out of existence, the frame is
split into a grid of 224x224 tiles (the same crop distribution the model
was trained on). Each tile is run through the model, the per-tile
detections are mapped back into full-frame coordinates, and a single
non-maximum-suppression pass over the pooled detections removes the
duplicates produced by overlapping tiles.

Run from the repo root, e.g.:

  python run/inference.py --model onnx_model/run_<ts>.onnx --input frame.jpg
"""

import argparse
import os
import sys
import tomllib
from time import perf_counter
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import onnxruntime as ort

# Allow `python run/inference.py` from the repo root to import `config`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import ANNO_CLASSES, IMG_SIZE

# VisDrone FCOS classes: cat 1..10 are re-indexed to 0..9, while cat 0
# ("ignored") and cat 11 ("others") are dropped — see
# `dataset/ijepafcos_dataset.py`.
DEFAULT_CLASS_NAMES: List[str] = [
    ANNO_CLASSES[i] for i in range(1, len(ANNO_CLASSES) - 1)
]

DEFAULT_THRESHOLDS_PATH = REPO_ROOT / 'run' / 'inference_thresholds.toml'

# The ViT input is locked to 224x224 RGB, so every tile is this size.
TILE_SIZE = IMG_SIZE[0]

# ViT normalisation used during training (model/pretrain.py). The exported
# ONNX graph does NOT include normalisation, so it is applied here.
VIT_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
VIT_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


# =============================================================================
# Thresholds
# =============================================================================

def load_thresholds(
    path: Union[str, Path] = DEFAULT_THRESHOLDS_PATH,
    class_names: Sequence[str] = tuple(DEFAULT_CLASS_NAMES),
) -> np.ndarray:
    """
    Load per-class score thresholds from a TOML file.

    The TOML must contain a `[score_thresh]` table whose keys cover every
    name in `class_names`; the returned array is ordered to match
    `class_names`, i.e. FCOS class indices 0..9.
    """
    with open(path, 'rb') as f:
        cfg = tomllib.load(f)

    table = cfg['score_thresh']
    missing = [n for n in class_names if n not in table]
    if missing:
        raise KeyError(
            f"{path}: [score_thresh] missing entries for: {missing}"
        )
    return np.asarray(
        [float(table[n]) for n in class_names], dtype=np.float32
    )


# =============================================================================
# Prediction Decoding
# =============================================================================

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def decode_level(
    cls_logits: np.ndarray,
    reg_preds: np.ndarray,
    centerness: np.ndarray,
    stride: int,
    score_thresh: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode the raw FCOS outputs of a single pyramid level for one tile.

    Args:
      cls_logits: (C, H, W) classification logits
      reg_preds: (4, H, W) regression predictions (l, t, r, b pixel distances)
      centerness: (1, H, W) centerness logits
      stride: feature-map stride relative to the 224 px tile
      score_thresh: (C,) per-class minimum scores — a location is kept only
        if its winning class beats its own threshold

    Returns:
      boxes: (N, 4) boxes [x1, y1, x2, y2] in tile pixel coordinates
      scores: (N,) confidence scores
      labels: (N,) class indices
    """
    num_classes, height, width = cls_logits.shape

    # Class probability gated by centerness — the standard FCOS score.
    cls_probs = _sigmoid(cls_logits)             # (C, H, W)
    ctr_probs = _sigmoid(centerness)             # (1, H, W)
    scores = cls_probs * ctr_probs               # (C, H, W)

    # Grid cell centres, in tile pixels.
    xs = (np.arange(width, dtype=np.float32) + 0.5) * stride
    ys = (np.arange(height, dtype=np.float32) + 0.5) * stride
    grid_x, grid_y = np.meshgrid(xs, ys)         # (H, W) each

    # Regression is predicted directly as left/top/right/bottom pixel
    # distances from each grid centre — the head applies softplus, so the
    # raw outputs are already positive distances (the training loss
    # consumes them as-is, with no exp). A decoded box cannot extend past
    # the tile, so each distance is capped at the grid centre's distance
    # to the corresponding edge.
    edge_dist = np.stack([
        grid_x,                  # left distance  -> x=0
        grid_y,                  # top distance   -> y=0
        TILE_SIZE - grid_x,      # right distance -> x=TILE
        TILE_SIZE - grid_y,      # bottom distance-> y=TILE
    ])                                            # (4, H, W)
    reg = np.minimum(reg_preds, edge_dist)

    x1 = grid_x - reg[0]
    y1 = grid_y - reg[1]
    x2 = grid_x + reg[2]
    y2 = grid_y + reg[3]

    boxes = np.stack([x1, y1, x2, y2], axis=-1).reshape(-1, 4)

    # Best class per location.
    flat_scores = scores.reshape(num_classes, -1)
    labels = flat_scores.argmax(axis=0)
    max_scores = flat_scores.max(axis=0)

    # Each location is gated by the threshold of its own winning class.
    keep = max_scores > score_thresh[labels]
    return boxes[keep], max_scores[keep], labels[keep].astype(np.int64)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> List[int]:
    """Greedy non-maximum suppression. Returns kept indices into `boxes`."""
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.clip(xx2 - xx1, 0, None)
        inter_h = np.clip(yy2 - yy1, 0, None)
        inter = inter_w * inter_h

        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0, inter / union, 0.0)

        order = order[1:][iou <= iou_thresh]

    return keep


def apply_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply class-agnostic non-maximum suppression.

    VisDrone's vehicle classes are mutually exclusive, so overlapping boxes
    of different classes (e.g. ``car`` vs. ``van`` on the same vehicle)
    must compete with each other — the highest-scoring class wins. This
    also handles the duplicates produced where neighbouring tiles overlap.
    """
    if len(boxes) == 0:
        return boxes, scores, labels

    keep = np.asarray(_nms(boxes, scores, iou_threshold), dtype=np.int64)
    return boxes[keep], scores[keep], labels[keep]

    # keep_idx: List[int] = []
    # for label in np.unique(labels):
    #     idx = np.where(labels == label)[0]
    #     kept = _nms(boxes[idx], scores[idx], iou_threshold)
    #     keep_idx.extend(idx[kept].tolist())

    # keep_idx = np.asarray(keep_idx, dtype=np.int64)
    # return boxes[keep_idx], scores[keep_idx], labels[keep_idx]


# =============================================================================
# Tiling
# =============================================================================

def tile_origins(length: int, tile: int, step: int) -> List[int]:
    """
    Compute tile start offsets along one axis.

    The last tile is clamped flush against the far edge so every tile is a
    full `tile` pixels wide (the ViT cannot accept a smaller crop). This
    can make the final tile overlap its neighbour, which the global NMS
    pass then cleans up.
    """
    if length <= tile:
        return [0]

    origins = list(range(0, length - tile + 1, step))
    if origins[-1] != length - tile:
        origins.append(length - tile)
    return origins


# =============================================================================
# Image Processing
# =============================================================================

def preprocess_tile(tile_rgb: np.ndarray) -> np.ndarray:
    """
    Normalise a 224x224 RGB tile into the (3, H, W) tensor the ViT expects.

    Args:
      tile_rgb: (224, 224, 3) uint8 RGB image

    Returns:
      (3, 224, 224) float32 array, ViT-normalised
    """
    x = tile_rgb.astype(np.float32) / 255.0
    x = (x - VIT_MEAN) / VIT_STD
    return np.transpose(x, (2, 0, 1))


# =============================================================================
# Visualization
# =============================================================================

def draw_detections(
    frame: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: Optional[List[str]] = None,
    colors: Optional[List[Tuple[int, int, int]]] = None,
    thickness: int = 2,
    font_scale: float = 0.5
) -> np.ndarray:
    """
    Draw bounding boxes and labels on a frame.

    Args:
      frame: BGR image
      boxes: (N, 4) boxes [x1, y1, x2, y2]
      scores: (N,) confidence scores
      labels: (N,) class indices
      class_names: optional list of class names
      colors: optional list of BGR colors per class
      thickness: box line thickness
      font_scale: font scale for labels

    Returns:
      Frame with drawn detections
    """
    frame = frame.copy()

    # Default colors (BGR) — one distinct color per VisDrone class.
    if colors is None:
        colors = [
            (0, 255, 0),     # green
            (255, 0, 0),     # blue
            (0, 0, 255),     # red
            (255, 255, 0),   # cyan
            (255, 0, 255),   # magenta
            (0, 255, 255),   # yellow
            (255, 128, 0),   # azure
            (128, 0, 255),   # pink
            (0, 128, 255),   # orange
            (128, 255, 0),   # lime
        ]

    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = box.astype(int)
        color = colors[int(label) % len(colors)]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        if class_names and int(label) < len(class_names):
            label_text = f"{class_names[int(label)]}: {score:.2f}"
        else:
            label_text = f"Class {int(label)}: {score:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        cv2.rectangle(
            frame,
            (x1, y1 - text_h - baseline - 5),
            (x1 + text_w, y1),
            color,
            -1
        )
        cv2.putText(
            frame,
            label_text,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1
        )

    return frame


# =============================================================================
# Inference
# =============================================================================

class OnnxFCOSDetector:
    """Tiled ONNX inference wrapper for the I-JEPA + FCOS detector."""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        score_thresh: Union[
            None, str, Path, Sequence[float], np.ndarray
        ] = None,
        nms_thresh: float = 0.5,
        tile_overlap: float = 0.2,
        batch_size: int = 8
    ):
        """
        Initialize the ONNX detector.

        Args:
          model_path: path to the exported .onnx model
          device: 'cuda' / 'cpu' (None auto-selects CUDA when available)
          score_thresh: per-class score thresholds. Accepts one of:
            None — load `inference_thresholds.toml` at the repo root;
            str / Path — load a different thresholds TOML (skopt trial);
            sequence / ndarray — 10-element array passed directly (skopt
            objective function avoiding disk IO).
          nms_thresh: NMS IoU threshold
          tile_overlap: fractional overlap between adjacent tiles, in [0, 1)
          batch_size: tiles per ONNX call (only used if the model exported
            with a dynamic batch dimension)
        """
        if not 0.0 <= tile_overlap < 1.0:
            raise ValueError("tile_overlap must be in [0, 1)")

        if score_thresh is None:
            self.score_thresh = load_thresholds()
        elif isinstance(score_thresh, (str, Path)):
            self.score_thresh = load_thresholds(score_thresh)
        else:
            arr = np.asarray(score_thresh, dtype=np.float32)
            if arr.shape != (len(DEFAULT_CLASS_NAMES),):
                raise ValueError(
                    f"score_thresh array must have shape "
                    f"({len(DEFAULT_CLASS_NAMES)},), got {arr.shape}"
                )
            self.score_thresh = arr

        self.nms_thresh = nms_thresh
        self.tile_overlap = tile_overlap
        self.batch_size = max(1, batch_size)

        # Pick execution providers.
        available = ort.get_available_providers()
        if device == 'cpu':
            providers = ['CPUExecutionProvider']
        elif device == 'cuda' or device is None:
            providers = ['CPUExecutionProvider']
            if 'CUDAExecutionProvider' in available:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']

        print(f"Loading ONNX model: {model_path}")
        self.session = ort.InferenceSession(model_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        # Outputs are named cls_s<stride>, reg_s<stride>, ctr_s<stride>
        # (see model/convert.py). Recover the stride list from the names.
        self.cls_names = [n for n in self.output_names if n.startswith('cls_s')]
        self.reg_names = [n for n in self.output_names if n.startswith('reg_s')]
        self.ctr_names = [n for n in self.output_names if n.startswith('ctr_s')]
        self.strides = [int(n.split('_s')[1]) for n in self.cls_names]

        # Only batch tiles together if the export left the batch dim dynamic.
        batch_dim = self.session.get_inputs()[0].shape[0]
        self.dynamic_batch = not isinstance(batch_dim, int) or batch_dim != 1

        print("Model loaded successfully")
        print(f"  Providers:       {self.session.get_providers()}")
        print(f"  Tile size:       {TILE_SIZE}x{TILE_SIZE}")
        print(f"  Strides:         {self.strides}")
        print(f"  Dynamic batch:   {self.dynamic_batch}")
        print(f"  NMS threshold:   {self.nms_thresh}")
        print(f"  Tile overlap:    {self.tile_overlap}")
        print(f"  Score thresholds (per class):")
        for name, thresh in zip(DEFAULT_CLASS_NAMES, self.score_thresh):
            print(f"    {name:17s} {thresh:.3f}")

    def _run(self, batch: np.ndarray) -> List[np.ndarray]:
        """Run the ONNX session on a (B, 3, 224, 224) batch of tiles."""
        return self.session.run(None, {self.input_name: batch})

    def predict(
        self,
        frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run tiled inference on a single frame.

        The frame is split into 224x224 tiles, each tile is detected
        independently, the detections are pooled into full-frame
        coordinates, and a single NMS pass deduplicates them.

        Args:
          frame: BGR image from OpenCV

        Returns:
          boxes: (N, 4) boxes [x1, y1, x2, y2] in frame coordinates
          scores: (N,) confidence scores
          labels: (N,) class indices
        """
        orig_h, orig_w = frame.shape[:2]

        # Pad up so the frame is at least one tile in each dimension. The
        # padding sits on the bottom/right, so tile origins still map
        # directly back to the original coordinate system.
        pad_b = max(0, TILE_SIZE - orig_h)
        pad_r = max(0, TILE_SIZE - orig_w)
        if pad_b or pad_r:
            frame = cv2.copyMakeBorder(
                frame, 0, pad_b, 0, pad_r,
                cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )

        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        step = max(1, int(round(TILE_SIZE * (1.0 - self.tile_overlap))))
        xs = tile_origins(width, TILE_SIZE, step)
        ys = tile_origins(height, TILE_SIZE, step)
        origins = [(x, y) for y in ys for x in xs]

        # Build the full stack of normalised tiles.
        tiles = np.stack([
            preprocess_tile(rgb[y:y + TILE_SIZE, x:x + TILE_SIZE])
            for (x, y) in origins
        ]).astype(np.float32)

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []

        eff_batch = self.batch_size if self.dynamic_batch else 1
        for start in range(0, len(tiles), eff_batch):
            batch = tiles[start:start + eff_batch]
            outputs = self._run(batch)
            out_map = dict(zip(self.output_names, outputs))

            for b in range(batch.shape[0]):
                origin_x, origin_y = origins[start + b]

                for level, stride in enumerate(self.strides):
                    cls = out_map[self.cls_names[level]][b]
                    reg = out_map[self.reg_names[level]][b]
                    ctr = out_map[self.ctr_names[level]][b]

                    boxes, scores, labels = decode_level(
                        cls, reg, ctr, stride, self.score_thresh
                    )
                    if len(boxes) == 0:
                        continue

                    # Tile -> full-frame coordinates.
                    boxes[:, [0, 2]] += origin_x
                    boxes[:, [1, 3]] += origin_y

                    all_boxes.append(boxes)
                    all_scores.append(scores)
                    all_labels.append(labels)

        if not all_boxes:
            return (
                np.zeros((0, 4), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0,), np.int64),
            )

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        labels = np.concatenate(all_labels, axis=0)

        # Single NMS pass over the pooled, multi-tile detections.
        boxes, scores, labels = apply_nms(
            boxes, scores, labels, self.nms_thresh
        )

        # Clip back to the original (unpadded) frame.
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

        return boxes, scores, labels


def run_video_inference(
    model_path: str,
    video_path,
    output_path: Optional[str] = None,
    score_thresh: Union[
        None, str, Path, Sequence[float], np.ndarray
    ] = None,
    nms_thresh: float = 0.5,
    tile_overlap: float = 0.2,
    batch_size: int = 8,
    class_names: Optional[List[str]] = None,
    show_display: bool = True,
    device: Optional[str] = None
):
    """Run tiled ONNX inference on a video file or webcam stream."""
    detector = OnnxFCOSDetector(
        model_path=model_path,
        device=device,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        tile_overlap=tile_overlap,
        batch_size=batch_size
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video source: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nVideo source: {video_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    if total_frames > 0:
        print(f"  Total frames: {total_frames}")

    writer = None
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"  Output: {output_path}")

    frame_idx = 0
    total_time = 0.0
    print("\nProcessing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = perf_counter()
        boxes, scores, labels = detector.predict(frame)
        inference_time = perf_counter() - start_time
        total_time += inference_time

        frame_with_detections = draw_detections(
            frame, boxes, scores, labels, class_names=class_names
        )

        info_text = (
            f"Frame: {frame_idx} | Detections: {len(boxes)} | "
            f"Time: {inference_time * 1000:.1f}ms"
        )
        cv2.putText(
            frame_with_detections, info_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
        )

        if writer:
            writer.write(frame_with_detections)

        if show_display:
            cv2.imshow('FCOS Detection (ONNX)', frame_with_detections)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nStopped by user")
                break
            elif key == ord(' '):
                cv2.waitKey(0)

        frame_idx += 1
        if frame_idx % 100 == 0:
            avg_time = total_time / frame_idx
            print(f"  Processed {frame_idx} frames "
                  f"(avg: {avg_time * 1000:.1f}ms/frame, "
                  f"{1 / avg_time:.1f} FPS)")

    cap.release()
    if writer:
        writer.release()
    if show_display:
        cv2.destroyAllWindows()

    avg_time = total_time / frame_idx if frame_idx > 0 else 0
    print("\nProcessing complete!")
    print(f"  Total frames: {frame_idx}")
    print(f"  Average time: {avg_time * 1000:.1f}ms/frame")
    if avg_time > 0:
        print(f"  Average FPS: {1 / avg_time:.1f}")
    if output_path:
        print(f"  Output saved: {output_path}")


def run_image_inference(
    model_path: str,
    image_path: str,
    output_path: Optional[str] = None,
    score_thresh: Union[
        None, str, Path, Sequence[float], np.ndarray
    ] = None,
    nms_thresh: float = 0.5,
    tile_overlap: float = 0.2,
    batch_size: int = 8,
    class_names: Optional[List[str]] = None,
    show_display: bool = True,
    device: Optional[str] = None
):
    """Run tiled ONNX inference on a single image."""
    detector = OnnxFCOSDetector(
        model_path=model_path,
        device=device,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        tile_overlap=tile_overlap,
        batch_size=batch_size
    )

    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Could not load image: {image_path}")

    print(f"\nImage: {image_path}")
    print(f"  Resolution: {frame.shape[1]}x{frame.shape[0]}")

    # Run once to load all graph onto GPU so that subsequent run timings do not include graph load times
    detector.predict(frame)
    
    start_time = perf_counter()
    boxes, scores, labels = detector.predict(frame)
    inference_time = perf_counter() - start_time

    print(f"  Inference time: {inference_time * 1000:.1f}ms")
    print(f"  Detections: {len(boxes)}")

    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        if class_names and int(label) < len(class_names):
            label_name = class_names[int(label)]
        else:
            label_name = f"Class {int(label)}"
        print(f"    [{i}] {label_name}: {score:.3f} @ "
              f"[{box[0]:.1f}, {box[1]:.1f}, {box[2]:.1f}, {box[3]:.1f}]")

    frame_with_detections = draw_detections(
        frame, boxes, scores, labels, class_names=class_names
    )

    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        cv2.imwrite(output_path, frame_with_detections)
        print(f"  Output saved: {output_path}")

    if show_display:
        cv2.imshow('FCOS Detection (ONNX)', frame_with_detections)
        print("\nPress any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Run tiled ONNX FCOS inference on a video/image'
    )
    parser.add_argument('--model', type=str, required=True,
                        help='Path to the exported ONNX model (.onnx)')
    parser.add_argument('--input', type=str, required=True,
                        help='Path to input video/image, or a webcam index')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save annotated output (optional)')
    parser.add_argument('--thresholds', type=str,
                        default=str(DEFAULT_THRESHOLDS_PATH),
                        help='Path to per-class score-threshold TOML '
                             '(default: inference_thresholds.toml at repo '
                             'root). The file is rewritten by the skopt '
                             'tuner, so it lives outside config.toml.')
    parser.add_argument('--nms-thresh', type=float, default=0.5,
                        help='NMS IoU threshold')
    parser.add_argument('--tile-overlap', type=float, default=0.2,
                        help='Fractional overlap between adjacent 224x224 '
                             'tiles, in [0, 1)')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Tiles per ONNX call (requires a model '
                             'exported with --dynamic-batch)')
    parser.add_argument('--class-names', type=str, nargs='+', default=None,
                        help='Class names (defaults to the VisDrone classes)')
    parser.add_argument('--no-display', action='store_true',
                        help='Disable live display')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu)')
    args = parser.parse_args()

    class_names = args.class_names or DEFAULT_CLASS_NAMES

    kwargs = dict(
        model_path=args.model,
        output_path=args.output,
        score_thresh=args.thresholds,
        nms_thresh=args.nms_thresh,
        tile_overlap=args.tile_overlap,
        batch_size=args.batch_size,
        class_names=class_names,
        show_display=not args.no_display,
        device=args.device,
    )

    # A bare integer means a webcam index.
    if args.input.isdigit():
        run_video_inference(video_path=int(args.input), **kwargs)
        return

    ext = Path(args.input).suffix.lower()
    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

    if ext in video_exts:
        run_video_inference(video_path=args.input, **kwargs)
    elif ext in image_exts:
        run_image_inference(image_path=args.input, **kwargs)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


if __name__ == '__main__':
    main()

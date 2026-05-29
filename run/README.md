# Run

Inference and evaluation of the exported ONNX model. This folder consumes `.onnx` files only — never PyTorch checkpoints.

## Files

| File | Purpose |
|------|---------|
| `inference.py` | OpenCV live inference window: loads the ONNX model and runs tiled detection on an image, video file, or webcam feed |
| `evaluate.py` | COCO-mAP evaluation of the exported ONNX model on a VisDrone-format split (uses `pycocotools.COCOeval`) |
| `show_best.py` | Picks the top-K val images by `F1 × log(scene_size)`, renders ground truth + predictions side by side; used to generate the showcase images in the root README |
| `inference_thresholds.toml` | Per-class score thresholds consumed by `inference.py`; rewritten by [`model/thresh_tuning.py`](../model/thresh_tuning.py) (skopt Bayesian search) |

## Tiled detection

The ViT backbone has fixed 224×224 positional embeddings, so the model can only ever see a single 224×224 tile. To detect objects in a larger frame without down-scaling small objects away, each frame is split into a grid of 224×224 tiles, every tile is run through the model, the per-tile detections are mapped back into full-frame coordinates, and a single non-maximum suppression pass over the pooled detections removes the duplicates produced by overlapping tiles.

## Usage

All commands run from the **repo root**.

### Live inference window

```bash
python run/inference.py --model onnx_model/<model>.onnx --input <path>
```

`--input` accepts an image, a video file, or a webcam index (e.g. `0`).

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | *(required)* | Path to the ONNX model |
| `--input` | *(required)* | Image, video file, or webcam index |
| `--output` | none | Optional path to save the annotated image / video |
| `--thresholds` | `run/inference_thresholds.toml` | Per-class score thresholds (TOML written by `thresh_tuning.py`); if missing, falls back to a uniform default per class |
| `--nms-thresh` | `0.5` | NMS IoU threshold |
| `--tile-overlap` | `0.2` | Fractional overlap between adjacent tiles, in `[0, 1)` |
| `--batch-size` | `8` | Tiles per ONNX call; needs a model exported with `--dynamic-batch` |
| `--class-names` | VisDrone 10 | Override the class-name list |
| `--device` | auto | `cuda` or `cpu` (auto-selects CUDA when available) |
| `--no-display` | off | Disable the live OpenCV window (useful when only `--output` matters) |

### COCO mAP evaluation

Evaluates the ONNX model on a full VisDrone-format split (images + annotations) using `pycocotools.COCOeval` with tiled 224×224 inference:

```bash
python run/evaluate.py \
    --model onnx_model/<model>.onnx \
    --test-dir ~/github_repos/fcos/VisDrone2019-DET-test
```

Key flags: `--score-thresh` (default `0.05` — low for COCO mAP, which rewards keeping low-confidence detections to extend recall), `--nms-thresh`, `--tile-overlap`, `--batch-size`, `--max-images` (subsample for a quick smoke test). Writes a JSON results file under `runs/eval/run_<timestamp>/`.

### Showcase renders

Picks the top-K val images that score best on `F1 × log(scene_size)` after applying the tuned per-class thresholds, and renders ground-truth + prediction overlays:

```bash
python run/show_best.py \
    --run-dir runs/eval/run_<timestamp> \
    --images-dir ~/github_repos/fcos/VisDrone2019-DET-test/images
```

Key flags: `--top-k` (default `3`), `--min-gt` (skip near-empty frames), `--iou-thresh` (default `0.5`), `--output-dir`.

## Notes for contributors

- PEP-8, 99-char line cap.
- Use `argparse` — never hardcode model / video paths.
- Don't import from [`model/`](../model/) directly — this folder consumes ONNX only, never PyTorch checkpoints.
- Don't add training code here — runtime / evaluation only.
- Don't write recorded video or screenshots into this folder.
- `inference_thresholds.toml` is the contract between [`model/thresh_tuning.py`](../model/thresh_tuning.py) (which writes it) and `inference.py` (which reads it). Keep that contract — don't move per-class thresholds into `config.toml`, since they're tuned per-run, not per-project.

## Related

- Consumes `.onnx` files from the top-level [`onnx_model/`](../onnx_model/) folder.
- Inverse of [`model/convert.py`](../model/convert.py).
- Per-class thresholds are produced by [`model/thresh_tuning.py`](../model/thresh_tuning.py).

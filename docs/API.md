# Python API

Install from the repository with `python -m pip install -e .`, or install a built wheel. No `scripts/` directory or `sys.path` modification is required by the core package.

## Data and preparation

```python
from mfwd import data, mask, classification

source = data.MFWDSource(root="/path/to/MFWD", species=("ARTVU", "VIOAR"))
report = source.audit_files()
bbox = data.prepare(source, "outputs/bbox_v2")
clean = mask.prepare(bbox, "outputs/clean_v2", seed=67, minimum=3)
prepared = classification.prepare(clean, "outputs/classes_v2", source)
```

- `MFWDSource(root, species=None)` selects all annotated species. Explicit species retain their order after documented variety normalization; duplicate aliases are rejected.
- `MFWDSource.from_config(path)` loads the JSON format in `configs/`. Relative root paths resolve against the config file. `MFWD_ROOT` overrides that root.
- `audit_files()` returns a JSON-serializable report with all missing mask paths, absent annotated RGB frame names, annotation errors, counts and two completeness flags. Missing RGB names are logical annotation paths, not a claim about a particular archive extraction layout.
- `validate_files()` raises when selected local image/mask pairs are incomplete; it accepts a local subset of annotated frames.
- `data.prepare(config_or_source, output, min_purity=0.8, min_coverage=0.9)` creates bbox data and `verification.json`. Pixel mismatches fail validation.
- `mask.prepare(source, output, seed=67, minimum=3)` creates clean crops, masks, period labels and track splits.
- `classification.prepare(source, output, config_or_source)` freezes classes and hashes; every selected class must occur in each split.

Preparation returns an absolute `Path`. Use new output directories; existing frozen artifacts must not be overwritten with different content. A downloaded image may still fail geometry, matching or long-track eligibility checks.

## Training

```python
seg = mask.train(mask.TrainConfig(
    data="outputs/clean_v2", output="outputs/unet_v2",
    epochs=40, patience=8, size=320, batch=4, base=16, lr=0.001,
))
cls = classification.train(classification.TrainConfig(
    data="outputs/classes_v2", output="outputs/resnet_v2",
    batch_size=8, head_epochs=5, finetune_max_epochs=20,
))
```

Both return `TrainingResult(output: Path, checkpoint: Path, metrics: dict)`. Metrics come from `results.json`; smoke runs may return an empty dictionary. CUDA is required. Classification requires `DATA/weights/resnet18-f37072fd.pth`.

| Configuration | Main options |
| --- | --- |
| `mask.TrainConfig` | `data`, `output`, `epochs`, `patience`, `size`, `batch`, `base`, `lr`, `seed`, `architecture`, `period`, `sampling`, `color_mode`, `smoke`, `resume`, `cpu_threads`, `batch_pause` |
| `classification.TrainConfig` | `data`, optional `output`, `batch_size`, `seed`, `head_epochs`, `finetune_max_epochs`, `finetune_patience`, `cpu_threads`, `batch_pause_seconds`, `cache_limit`, `smoke`, `validation_only` |

See the dataclasses in `mfwd/mask/api.py` and `mfwd/classification/api.py` for every option. Mask architectures are `unet`, `fcn` and `deeplabv3plus`. Classification currently uses ResNet18. `None` classification options inherit frozen protocol values. Actual overrides are saved to run config.json, not written back to the source protocol.

`smoke=True` runs at most one epoch per call and skips test evaluation. Mask `resume=True` restores optimizer/scaler/RNG state from `last.pt`; keep the original configuration, including total epochs. Classification does not yet expose resume. `validation_only=True` never evaluates test images.

## Images and inference

```python
from mfwd import rgb, mask, classification

plant = rgb.prepare("tray.jpeg", bbox=(10, 20, 210, 320))
segmenter = mask.Predictor("unet/best.pt", device="cpu", threshold=0.5)
classifier = classification.Predictor("resnet/best.pt", device="cpu")
segmentation = segmenter.predict(plant)
species = classifier.predict(plant)
```

Input may be a filesystem path, a PIL image or a **uint8 RGB H×W×3** NumPy array. Arrays must not be OpenCV BGR or floating-point tensors. Optional `bbox` is integer `(xmin, ymin, xmax, ymax)`, with exclusive upper bounds; it must remain inside the image.

| Interface | Output |
| --- | --- |
| `rgb.prepare(image, bbox=None)` | Owned RGB PIL image |
| `mask.Predictor.predict(image, bbox=None)` | `mask`: H×W uint8 0/1; `probabilities`: H×W float array; `threshold`: float |
| `classification.Predictor.predict(image, bbox=None)` | `predicted_species`, `probability`, ordered `class_probabilities`, `checkpoint_epoch` |

Mask shape matches the input image, or the bbox crop when specified. Predictor instances load once and can be reused. One-shot helpers `mask.predict(image, checkpoint, ...)` and `classification.predict(image, checkpoint, ...)` load for each call.

The segmentation predictor reads architecture, size and color mode from its checkpoint. The classifier uses its checkpoint class order and the training-time 224px RGB letterbox/normalization. Do not relabel an existing checkpoint. Only load trusted checkpoints; PyTorch checkpoint loading uses pickle-compatible metadata.

## Errors and composition

Invalid inputs raise `ValueError`/`TypeError`; missing files raise filesystem errors. CUDA unavailability raises `RuntimeError` for training. Callers should surface these errors instead of silently dropping samples.

The four modules share package utilities; install the package rather than copying individual files. RGB classification and segmentation are separate branches. If you mask backgrounds before classification, train and evaluate the classifier with that same preprocessing first.

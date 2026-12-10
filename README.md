# MFWD Weed Recognition

**A modular Python toolkit for MFWD data preparation, plant segmentation, and species classification.**

[Quick start](#quick-start) · [Python API](docs/API.md) · [Model weights](docs/MODEL_CARD.md) · [Contributing](CONTRIBUTING.md) · [Testing](docs/TESTING.md)

| Module | Responsibility | Public API |
| --- | --- | --- |
| `mfwd.data` | MFWD annotations, species selection, file audit, verified crops | `MFWDSource`, `prepare` |
| `mfwd.rgb` | RGB conversion and optional bounding-box crop | `prepare` |
| `mfwd.mask` | Clean masks, track splits, segmentation training and inference | `prepare`, `TrainConfig`, `train`, `Predictor` |
| `mfwd.classification` | Species data preparation, training and prediction | `prepare`, `TrainConfig`, `train`, `Predictor` |

The public package can be installed in another Python project. Training and preparation logic live inside `mfwd/`; scripts are command-line adapters and reporting tools.

## Quick start

Use **Python 3.13** to reproduce the recorded environment. Python 3.10+ is declared compatible, but the pinned numerical dependencies require 3.11+; untested versions are not certified.

```bash
python -m venv .venv
# Linux:
source .venv/bin/activate
# Windows PowerShell instead:
# .\.venv\Scripts\Activate.ps1

python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-tested.txt -e .
python examples/quickstart.py
```

The example runs on CPU, without MFWD files or model downloads. It uses a redistributable **synthetic image and untrained demo weights**, writes `outputs/quickstart/mask.png` and `prediction.json`, and verifies the calling interfaces. Its outputs are **not plant-recognition results**.

For real predictions, supply trained checkpoints and a real single-plant image:

```bash
python examples/quickstart.py --image path/to/plant.png --mask-checkpoint path/to/segmentation/best.pt --classification-checkpoint path/to/classifier/best.pt
```

Trained MFWD checkpoints are **not bundled or hosted yet**. See [model weights and export](docs/MODEL_CARD.md). CPU is supported for inference; training requires CUDA. See [environment setup](docs/ENVIRONMENT.md) for the tested GPU combination.

## Use from Python

```python
from mfwd import rgb, mask, classification

plant = rgb.prepare("plant.png")  # Also accepts a PIL image or uint8 RGB array.
segmenter = mask.Predictor("segmentation/best.pt", device="cpu")
classifier = classification.Predictor("classifier/best.pt", device="cpu")

mask_result = segmenter.predict(plant)  # Native-size 0/1 mask and probabilities.
species_result = classifier.predict(plant)  # Label and probabilities in checkpoint order.
```

Load each predictor once and reuse it for multiple images. This is **single-plant recognition**, not whole-image plant detection. The default classifier receives the RGB crop; a segmentation mask is not automatically applied. See [API contracts](docs/API.md).

## Prepare MFWD data

Obtain data through the [original MFWD project](https://github.com/grimmlab/MFWD) and follow its data terms. See [local layout](data/README.md).

1. Copy `configs/mfwd.example.json` to `configs/mfwd.local.json`.
2. Set `root` to your MFWD directory. Relative paths resolve from the JSON directory; the optional `MFWD_ROOT` environment variable overrides `root`.
3. Set `species` to a list of MFWD codes, or `"all"` for all annotated species.
4. Inspect the full file audit before preparation:

```bash
python scripts/inspect_mfwd.py --config configs/mfwd.local.json --check-files --output outputs/data_audit.json
```

The audit reports **all missing local masks** and **all annotated RGB frames absent from the local subset**. A downloaded subset is allowed by default; add `--require-all-annotated` to require full CSV coverage. Exit code 1 means the requested completeness condition failed. Existence checks do not replace pixel/geometry validation.

```python
from mfwd import data, mask, classification

source = data.MFWDSource.from_config("configs/mfwd.local.json")
bbox = data.prepare(source, "outputs/bbox_v1")
clean = mask.prepare(bbox, "outputs/clean_v1")
classes = classification.prepare(clean, "outputs/classes_v1", source)
```

Preparation validates crops, preserves raw annotations and freezes track-level splits. Long-track eligibility requires a recorded span **greater than 20 days**, with at least three usable observations in each relative-time third. Each selected classification species must appear in train, validation and test. New runs should use new output directories.

## Train

Install CUDA-enabled PyTorch first. Download the ImageNet initialization for the classifier:

```bash
python scripts/download_weights.py --output outputs/classes_v1/weights
```

```python
from mfwd import mask, classification

seg = mask.train(mask.TrainConfig(
    data="outputs/clean_v1", output="outputs/unet_v1", epochs=40,
))
cls = classification.train(classification.TrainConfig(
    data="outputs/classes_v1", output="outputs/resnet_v1",
    batch_size=8, head_epochs=5, finetune_max_epochs=20,
))
print(seg.checkpoint, cls.checkpoint)
```

Set `smoke=True` for a one-epoch integration check without test-set evaluation. Validation selects checkpoints; test evaluation follows selection in full runs. To add species, change the source configuration, prepare new data and retrain. Editing a class list cannot add species to an existing trained checkpoint.

CLI equivalents remain available, for example:

```bash
python scripts/train_baseline.py --data outputs/clean_v1 --output outputs/unet_smoke --epochs 1 --smoke
python scripts/train_classification.py --data outputs/classes_v1 --output outputs/classifier_smoke --smoke
python scripts/predict_species.py --image path/to/plant.png --checkpoint outputs/resnet_v1/best.pt
```

## Repository map

```text
mfwd/               Core installable package: data, rgb, mask, classification
configs/            Portable source configuration examples
examples/           Offline demonstration and MIT-licensed synthetic fixture
scripts/            CLI adapters, reports, weight export and release checks
tests/              Synthetic unit and integration tests
docs/               API, architecture, environment, model card and testing
data/               Layout instructions; actual datasets are ignored
.github/workflows/  CPU tests and packaging checks on push/pull request
```

See [architecture and extension points](docs/ARCHITECTURE.md) to modify the pipeline and [CONTRIBUTING.md](CONTRIBUTING.md) before changing data splits or preprocessing.

## Validation and limitations

```bash
python -m unittest discover -s tests -v
python scripts/check_release.py
```

Previous real-GPU validation exercised training, resume and inference. Replaying the original classifier on 204 validation images gave **74.51% accuracy**, with the same predicted labels as the original run. A sample of 30 segmentation validation images had mean Dice **0.9707**. These are historical validation results, not an independent benchmark or a guarantee for new species. Details and current checks: [testing report](docs/TESTING.md).

Track-disjoint splits may still share tray backgrounds. Relative-time thirds are not BBCH stages. Some local MFWD images lack masks; audit and obtain the relevant source files before training. The package is a research toolkit, not a Docker/HTTP deployment service.

## License and attribution

Project code, documentation and the synthetic fixture are available under the [MIT license](LICENSE). Dataset files, third-party code and pretrained weights keep their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md). Cite the original MFWD publication when using its data. GitHub upload instructions are in [the release guide](docs/GITHUB.md).


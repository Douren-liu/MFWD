# Contributing

## Development setup

Follow [environment setup](docs/ENVIRONMENT.md), then install with `python -m pip install -e .`. Run tests with `python -m unittest discover -s tests -v`. No real dataset or internet download is needed for automated tests.

## Where to make changes

- Source configuration and completeness: `mfwd/data/source.py`, `mfwd/data/audit.py`.
- Image input contract: `mfwd/rgb/api.py`.
- Segmentation: `mfwd/mask/api.py`, `training.py`, `inference.py`.
- Species classification: `mfwd/classification/api.py`, `preparation.py`, `training.py`, `inference.py`.
- CLI options: `scripts/`, delegating reusable logic to the package.

Keep public function signatures stable where possible. Add concise English comments for reasoning, geometry, leakage prevention and checkpoint compatibility; avoid comments that only restate an assignment.

## Research correctness

Do not tune preprocessing, classes or thresholds on test outcomes. Keep plant tracks disjoint across splits and preserve raw labels. A new preprocessing choice must be applied consistently at training and inference. Store new experiments in new output directories and document changed protocols.

## Before a pull request

1. Add a focused regression test for changed behavior, preferably with a small synthetic fixture.
2. Run the test suite, offline example and `python scripts/check_release.py`.
3. Update the English README/API documentation if inputs, outputs or defaults changed.
4. Describe the change, validation performed and any remaining limitations.

Do not commit raw MFWD data, trained weights, local paths, notebooks containing private outputs, or credentials. Report bugs with the command, Python/torch versions, traceback and a minimal synthetic reproduction where possible.

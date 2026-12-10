# Environment and reproducibility

## Recorded local environment

| Component | Tested value |
| --- | --- |
| OS | Windows x64 |
| Python | 3.13.5 |
| PyTorch / torchvision | 2.7.1+cu118 / 0.22.1+cu118 |
| NumPy / Pillow / Matplotlib | 2.4.4 / 12.2.0 / 3.10.9 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |

`constraints-tested.txt` pins direct dependency versions. It is not a complete lock of transitive packages, drivers or system libraries. Package metadata allows Python 3.10+, but these exact NumPy pins require Python 3.11+. Use Python 3.13 for the documented reproduction path.

## Install

Create and activate a virtual environment first. For CPU tests and inference:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-tested.txt -e .
python -m pip check
python examples/quickstart.py
```

For the recorded CUDA 11.8 build:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -c constraints-tested.txt -e .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Use a driver supported by your selected PyTorch build. The official [PyTorch version installation guide](https://pytorch.org/get-started/previous-versions/) lists version-specific commands. CPU training is intentionally rejected by this project to avoid accidental long runs.

## Common issues

- **CUDA unavailable:** check the installed torch build and GPU driver. CPU inference still works.
- **torchvision operator import errors:** use a matching torch/torchvision version and CPU/CUDA build family.
- **Missing checkpoint:** the Git repository does not include trained MFWD weights. Train or obtain a documented release bundle; see the model card.
- **Missing masks:** run `inspect_mfwd.py --check-files --output outputs/audit.json`; no mask is fabricated automatically.
- **Output already exists:** choose a new run directory, or use the documented segmentation resume flow.
- **Out of GPU memory:** reduce batch size; for classification use `cache_limit` to limit CPU image cache memory separately.

## CI versus local checks

The workflow targets Linux and Windows with Python 3.13 and CPU PyTorch. It runs synthetic tests, the offline demo, a wheel build and an installed-package smoke check. GPU checks are opt-in and require local assets. A workflow file is not evidence of a successful hosted run: inspect GitHub Actions after the first push.

# Testing and release validation

## Release preparation checks

The release workflow runs synthetic unit/integration tests, the offline inference example, a wheel installation check and a Git-visible file audit. Run locally:

Latest local outcome: **54 automated tests passed**. See [release validation](RELEASE_VALIDATION.md) for the complete checklist.

```bash
python -m unittest discover -s tests -v
python scripts/verify_installation.py
python scripts/check_release.py
```

The installed-wheel check builds and installs into a temporary directory, changes the working directory away from the repository, and runs the complete data -> mask -> classification preparation fixture plus the offline demo. It verifies that the library does not depend on repository scripts being importable.

New regression coverage includes all-missing-file collection, local-subset versus full-annotation coverage, audit CLI failure reports, portable checkpoint prediction parity, ignored versus force-tracked weights, and broken documentation links. Current test counts are recorded in the accompanying local release validation report. GitHub Actions is configured for Windows and Linux; a hosted run still requires a push.

## Historical real-GPU validation (2026-12-07)

Environment: Python 3.13.5, torch 2.7.1+cu118, NVIDIA GeForce RTX 3060 Laptop GPU. Existing prepared MFWD crops and checkpoints were used. Original datasets and experiment outputs were not overwritten.

| Check | Observed result |
| --- | --- |
| Segmentation smoke | One epoch at 64px, base=4, batch=8; checkpoint saved |
| Segmentation resume | Restored epoch 1 and completed epoch 2 |
| Classification smoke | Real crops and ImageNet initialization; training/validation/checkpoint completed |
| Classification phase switch | One head epoch followed by one fine-tune epoch, validation-only |
| Frozen classifier replay | 204 validation images, 5 plant tracks; 100% label agreement with original predictions |
| Frozen segmenter replay | First 30 validation crops; finite native-size outputs; mean Dice 0.970657 |

Frozen-classifier validation accuracy was 0.745098, macro-F1 0.724755 and track-weighted macro-F1 0.744450. These are historical validation results, not independent test-set claims or scores for the short smoke models. The 30-image segmentation sample is not a full benchmark.

Two issues found during integration testing were fixed: data.prepare now writes the verified artifact needed by mask.prepare, and segmentation smoke runs are bounded to one epoch per call, including resume.

## Local source audit (2026-12-09)

The complete five-species existence audit found:

| Species | Local RGB images |
| --- | ---: |
| ARTVU | 569 |
| POROL | 860 |
| PULDY | 468 |
| SOLNI | 530 |
| VIOAR | 382 |

There are **5,068 missing local mask files** across semantic and panoptic paths, and **8,432 annotated RGB frames absent from the local subset**. Some MFWD downloads contain RGB without corresponding segmentation assets; the audit does not assume every absent mask is available upstream. Obtain or select appropriately annotated source data before using the segmentation preparation workflow.

The local full report is written to `outputs/full_mfwd_audit_20261209.json` and is intentionally excluded from Git. Missing annotated RGB frames describe incomplete local coverage and do not themselves invalidate a deliberate subset; missing masks for included RGB files do block the current preparation pipeline.

## Opt-in real-asset validation

```bash
python scripts/validate_runtime.py --data-root /path/to/MFWD --assets /path/to/original/outputs --output outputs/runtime_validation_new
```

This requires the original prepared datasets, pretrained initialization, historical trained models and CUDA. It performs short training runs, writes only to a new output directory, and records JSON results. The status `passed_with_data_limitation` must not be interpreted as complete raw-data validation.

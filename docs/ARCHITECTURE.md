# Architecture and extension points

```text
MFWDSource -> verified bbox crops -> clean RGB/mask crops + track split
                                     |                    |
                                     v                    v
                             segmentation train    classification prepare/train
                                     |                    |
                                     v                    v
                              native-size mask       species probabilities
```

The classifier does not automatically consume predicted masks. Both branches operate on localized plants.

| Location | Responsibility | Typical modification |
| --- | --- | --- |
| `mfwd/data/source.py`, `audit.py` | Source config, documented aliases, completeness reports | Add source validation while retaining raw labels |
| `mfwd/data/annotations.py`, `prepare.py`, `validation.py` | Parse observations, match instances, preserve pixels, verify outputs | Extend annotation diagnostics |
| `mfwd/rgb/api.py` | Common RGB/bbox input contract | Add supported input types with geometry tests |
| `mfwd/mask/preparation.py` | Clean crop selection and track-level splits | Change eligibility in a new protocol, never silently in old runs |
| `mfwd/mask/api.py`, `training.py`, `inference.py` | Public configuration, optimization and native-resolution prediction | Add a model with matching train/inference constructors |
| `mfwd/classification/preparation.py`, `dataset.py` | Frozen class IDs, manifest hashes, letterbox and normalization | Keep preprocessing identical in training and prediction |
| `mfwd/classification/training.py`, `metrics.py` | Head/fine-tuning phases, validation selection, track-weighted metrics | Add validated training options and independent metric fixtures |
| `scripts/` | CLI parameter parsing, reports and operational checks | Delegate reusable work to the package |

## Add another MFWD species

Update the source configuration, obtain the matching RGB and masks, audit files, and prepare a new output directory. Class IDs follow the configured order (`all` uses sorted codes). Training builds a classification head of the corresponding size. Each class needs eligible tracks in train, validation and test.

## Add a new model

For segmentation, extend the constructor registry and configuration validation, then test inference restoration and native-size outputs. For classification, the training and inference implementations currently both construct ResNet18; change them together and record the architecture in the checkpoint. A different architecture is not currently a config-only change.

## Preserve research invariants

- Split by plant identity `(tray_id, track_id)`, not random frames.
- Fit thresholds or class weights on training data only.
- Select checkpoints on validation; evaluate test data after selection.
- Preserve raw MFWD labels; normalize documented varieties only for class interpretation.
- Keep aspect ratio through letterboxing and remove padding before mask evaluation.
- Persist class order, manifest hashes, preprocessing and training settings.

Historical prepared manifests contain absolute local image paths. Rebuild them when moving data to another computer. Inference bundles can be exported without those paths. `docs/reference/` preserves older Chinese experiment notes; it is historical context, not the current setup guide. `migration.json` records the initial source migration.

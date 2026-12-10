# Model card and weight distribution

## Availability

There is **no public trained MFWD checkpoint URL yet**. Git stores source and configuration only. Do not confuse the official ImageNet initialization or untrained quickstart models with a trained weed classifier.

| Asset | How to obtain it | Purpose |
| --- | --- | --- |
| ResNet18 ImageNet initialization | `python scripts/download_weights.py --output outputs/classes_v1/weights` | Start classification training; not MFWD species prediction |
| Trained classifier | Run `classification.train(...)`, or obtain a maintainer-supplied inference bundle | Predict the exact species saved in the checkpoint |
| Trained segmentation model | Run `mask.train(...)`, or obtain a maintainer-supplied inference bundle | Binary foreground mask for a localized plant |
| Demo checkpoint | Generated temporarily by `examples/quickstart.py` | Offline API demonstration only; untrained |

The initialization script uses [torchvision ResNet18 IMAGENET1K_V1](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet18.html) and checks its published filename hash prefix. Its ImageNet classes are replaced by a new MFWD classification head during training.

## Export a portable inference bundle

```bash
python scripts/export_checkpoint.py --task classification --checkpoint outputs/resnet_v1/best.pt --output dist/models/classifier
python scripts/export_checkpoint.py --task mask --checkpoint outputs/unet_v1/best.pt --output dist/models/segmenter
```

Each new directory contains `best.pt` and `metadata.json` (SHA-256, architecture, epoch, input settings and class mapping). Export strips optimizer state and local training paths. The result is compatible with `Predictor`; keep a separate training checkpoint for resume. Only export/load trusted checkpoint files.

For a future GitHub Release, attach these bundles and this model card as release assets instead of committing large `.pt` files. Record the actual release download URL and checksum in the release notes. No placeholder URL is presented as an available download.

## Input/output contracts

- Classifier: already-localized RGB plant crop; 224px aspect-preserving letterbox with black padding; ImageNet mean/std; ResNet18 softmax. Probabilities are not calibrated.
- Segmenter: RGB (or checkpoint-configured grayscale) plant crop; checkpoint-sized letterbox; RGB/255; native-size foreground probabilities and thresholded uint8 0/1 mask.
- Historical classifier class order: `ARTVU`, `POROL`, `PULDY`, `SOLNI`, `VIOAR`. New models may differ: always read checkpoint metadata.
- Segmentation classes are background/foreground, not species.

## Evidence and limitations

Historical validation replay: 204 images, 5 plant tracks, classification accuracy 0.745098 and macro-F1 0.724755; labels matched the original run. Segmentation mean Dice was 0.970657 on the first 30 validation crops. These figures describe the existing historical weights, **not any newly trained model**, the demo, or an unseen-tray benchmark.

Track holdout can share tray backgrounds and source frames. Long-track/clean-crop selection introduces bias. Relative periods are not biological ages. No whole-tray localization or unknown-species rejection is implemented. Re-evaluate on a suitable independent dataset before relying on predictions in a new setting.

Project code is MIT-licensed. MFWD data and ImageNet-derived weights retain applicable third-party terms; exporting a checkpoint does not override those terms. See [notices](../THIRD_PARTY_NOTICES.md).

"""Opt-in validation with existing local MFWD assets; writes only to --output."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from mfwd import data, mask, classification
from mfwd.classification.metrics import classification_metrics


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='MFWD root containing data/')
    parser.add_argument('--assets', type=Path, required=True, help='Original project outputs directory')
    parser.add_argument('--output', type=Path, required=True, help='New validation directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.perf_counter()
    summary = {'torch': torch.__version__, 'cuda': torch.cuda.is_available()}
    def save():
        (args.output/'validation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    save()
    if not torch.cuda.is_available():
        raise RuntimeError('Runtime training validation requires CUDA')
    clean = args.assets/'clean_baseline_v1'
    classes = args.assets/'classification_local_v1'
    protocol = json.loads((classes/'protocol.json').read_text(encoding='utf-8'))
    print('Checking actual MFWD species and files...', flush=True)
    source = data.MFWDSource(args.data_root, tuple(protocol['classes']))
    try:
        summary['local_rgb_counts'] = source.validate_files()
    except FileNotFoundError as error:
        summary['local_raw_data_limitation'] = str(error)
        print(f'Raw data incomplete: {error}; continuing with existing prepared assets.', flush=True)
    save()
    print('Running segmentation smoke training and resume...', flush=True)
    config = mask.TrainConfig(clean, args.output/'mask_smoke', epochs=2,
                              size=64, base=4, batch=8, smoke=True, batch_pause=0, cpu_threads=2)
    first = mask.train(config)
    state = torch.load(first.checkpoint, map_location='cpu', weights_only=False)
    assert state['epoch'] == 1, 'smoke must stop after one epoch'
    from dataclasses import replace
    resumed = mask.train(replace(config, resume=True))
    last = torch.load(resumed.output/'last.pt', map_location='cpu', weights_only=False)
    assert last['epoch'] == 2
    summary['mask_smoke_and_resume'] = {'passed': True, 'epochs': last['epoch']}
    save()
    print('Running classification smoke and short head/fine-tune validation...', flush=True)
    first = classification.train(classification.TrainConfig(
        classes, args.output/'classification_smoke', smoke=True,
        cache_limit=8, batch_pause_seconds=0, cpu_threads=2))
    assert first.checkpoint.is_file()
    full = classification.train(classification.TrainConfig(
        classes, args.output/'classification_short', validation_only=True,
        head_epochs=1, finetune_max_epochs=1, cache_limit=8,
        batch_pause_seconds=0, cpu_threads=2))
    assert full.metrics['epochs_completed'] == 2
    assert full.metrics['test_evaluated'] is False
    assert (full.output/'code_snapshot/mfwd/classification/training.py').is_file()
    summary['classification_training'] = {'smoke_passed': True, 'head_and_finetune_passed': True}
    save()
    print('Replaying validation images with the existing frozen classifier...', flush=True)
    predictor = classification.Predictor(classes/'resnet18_All/best.pt', device='cuda')
    rows = [row for row in read_rows(classes/'manifest.csv') if row['split']=='val']
    records = []
    prior = {r['sample_id']: r for r in json.loads((classes/'resnet18_All/val_predictions.json').read_text())}
    matches = 0
    for row in rows:
        result = predictor.predict(row['image_path'])
        predicted = list(predictor.classes).index(result['predicted_species'])
        records.append(dict(row, true_class=int(row['class_id']), pred_class=predicted))
        matches += predicted == prior[row['sample_id']]['pred_class']
    summary['frozen_classifier_validation'] = classification_metrics(records, len(predictor.classes))
    summary['frozen_classifier_validation']['original_prediction_agreement'] = matches/len(rows)
    assert matches/len(rows) >= .99, 'Unexpected drift from frozen original classifier'
    save()
    print('Checking original segmentation checkpoint on 30 validation crops...', flush=True)
    segmenter = mask.Predictor(args.assets/'unet_baseline_v1/best.pt', device='cuda')
    rows = [row for row in read_rows(clean/'manifest.csv') if row['split']=='val'][:30]
    dices = []
    for row in rows:
        result = segmenter.predict(clean/row['clean_rgb'])
        with Image.open(clean/row['clean_mask']) as image:
            target = np.asarray(image) > 0
        pred = result['mask'].astype(bool)
        assert pred.shape == target.shape
        assert np.isfinite(result['probabilities']).all()
        total = int(pred.sum())+int(target.sum())
        dices.append(2*int((pred & target).sum())/total if total else 1.)
    summary['frozen_mask_validation_sample'] = {'images': len(rows), 'mean_dice': float(np.mean(dices)),
                                              'scope': 'First 30 validation crops; not a full or independent benchmark.'}
    summary['elapsed_seconds'] = time.perf_counter()-started
    summary['status'] = 'passed_with_data_limitation' if 'local_raw_data_limitation' in summary else 'passed'
    save()
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

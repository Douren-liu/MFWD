"""Offline integration demo. Demo weights are untrained, not species models."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
from torch import nn
from torchvision.models import resnet18
from PIL import Image
from mfwd import rgb, mask, classification
from mfwd.mask.unet import UNet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=Path(__file__).parent/'assets/synthetic_plant.png')
    parser.add_argument('--mask-checkpoint', type=Path)
    parser.add_argument('--classification-checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/quickstart'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(67)
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        # Generate temporary untrained checkpoints to test the API offline.
        seg_path = args.mask_checkpoint
        if seg_path is None:
            seg_path = temp/'mask.pt'
            torch.save({'model': UNet(4).state_dict(),
                        'config': {'architecture': 'unet', 'base': 4, 'size': 64}}, seg_path)
        cls_path = args.classification_checkpoint
        if cls_path is None:
            cls_path = temp/'classifier.pt'
            model = resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 2)
            torch.save({'model': model.state_dict(), 'epoch': 0,
                        'config': {'classes': ['DEMO_A', 'DEMO_B']}}, cls_path)
        image = rgb.prepare(args.image)
        segmenter = mask.Predictor(seg_path)
        classifier = classification.Predictor(cls_path)
        segmentation = segmenter.predict(image)
        result = classifier.predict(image)
        result['untrained_mask_demo'] = args.mask_checkpoint is None
        result['untrained_classifier_demo'] = args.classification_checkpoint is None
        result['note'] = 'Synthetic image and untrained demo outputs are not accuracy evidence.'
        Image.fromarray(segmentation['mask']*255).save(args.output/'mask.png')
        (args.output/'prediction.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

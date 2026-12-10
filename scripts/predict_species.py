"""Predict species for an already localized single-plant RGB crop."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mfwd.classification.dataset import rgb_letterbox


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True,help='Single-plant RGB crop, or original RGB with --bbox')
    parser.add_argument('--bbox',type=int,nargs=4,metavar=('XMIN','YMIN','XMAX','YMAX'))
    parser.add_argument('--checkpoint',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/classification_local_v1/resnet18_All/best.pt')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    from mfwd.classification import predict
    result=predict(args.image, args.checkpoint, device=args.device, bbox=args.bbox)
    result.update(input=str(args.image.resolve()), bbox=args.bbox,
                  scope='Closed-set MFWD classifier; probabilities are not calibrated.',
                  input_requirement='Single-plant crop; no whole-tray detection.')
    text=json.dumps(result,ensure_ascii=False,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+'\n',encoding='utf-8')


if __name__=='__main__':
    main()

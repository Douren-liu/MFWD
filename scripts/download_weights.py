"""Download the ResNet18 weights expected by the classification trainer."""
import argparse
import hashlib
from pathlib import Path
from torch.hub import download_url_to_file
from torchvision.models import ResNet18_Weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'resnet18-f37072fd.pth'
    if not target.exists():
        download_url_to_file(ResNet18_Weights.IMAGENET1K_V1.url, str(target), hash_prefix='f37072fd')
    if not hashlib.sha256(target.read_bytes()).hexdigest().startswith('f37072fd'):
        raise ValueError(f'Weight hash mismatch: {target}')
    print(target)


if __name__ == '__main__':
    main()

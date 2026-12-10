"""Export a trusted training checkpoint as a small, portable inference bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import torch


def export(checkpoint, output, task):
    checkpoint, output = Path(checkpoint), Path(output)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = saved['config']
    # Keep inference settings only: omit optimizer state and local data paths.
    if task == 'classification':
        public_config = {'classes': list(config['classes'])}
        model_name = 'resnet18'
        input_description = 'Single-plant RGB; 224px letterbox; ImageNet mean/std.'
    elif task == 'mask':
        public_config = {key: config[key] for key in ('size', 'base', 'architecture', 'color_mode') if key in config}
        if 'size' not in public_config:
            raise ValueError('Segmentation checkpoint lacks input size')
        model_name = config.get('architecture', 'unet')
        input_description = 'Single-plant RGB; letterbox; values divided by 255; native-resolution binary mask.'
    else:
        raise ValueError('task must be classification or mask')
    output.mkdir(parents=True, exist_ok=False)
    target = output/'best.pt'
    torch.save({'model': saved['model'], 'config': public_config, 'epoch': saved.get('epoch')}, target)
    metadata = {'format_version': 1, 'task': task, 'architecture': model_name,
                'checkpoint': 'best.pt', 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                'epoch': saved.get('epoch'), 'config': public_config, 'input': input_description,
                'torch': torch.__version__, 'scope': 'Closed-set research model; review the model card before use.'}
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=('classification', 'mask'), required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.checkpoint, args.output, args.task), indent=2))


if __name__ == '__main__':
    main()

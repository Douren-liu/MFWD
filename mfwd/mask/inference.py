"""Reusable native-resolution foreground segmentation."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from mfwd.rgb import prepare
from .baseline_dataset import letterbox
from .unet import UNet


class Predictor:
    def __init__(self, checkpoint, *, device='cpu', threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError('threshold must be in [0, 1]')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        config = saved['config']
        self.size = config['size']
        self.color_mode = config.get('color_mode', 'rgb')
        self.threshold = threshold
        self.device = torch.device(device)
        architecture = config.get('architecture', 'unet')
        if architecture == 'unet':
            self.model = UNet(config.get('base', 16))
        else:
            from .comparison import build_model
            self.model, _ = build_model(architecture)
        self.model.load_state_dict(saved['model'])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image, *, bbox=None):
        rgb = prepare(image, bbox)
        if self.color_mode == 'gray':
            rgb = rgb.convert('L').convert('RGB')
        array, _, _, geometry = letterbox(rgb, Image.new('L', rgb.size), self.size)
        x = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float() / 255
        probabilities = self.model(x.unsqueeze(0).to(self.device)).float().sigmoid()
        left, top, width, height, original_width, original_height = geometry
        # Remove letterbox padding before restoring the original image geometry.
        unpadded = probabilities[:, :, top:top+height, left:left+width]
        native = F.interpolate(unpadded, size=(original_height, original_width),
                               mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        return {'mask': (native >= self.threshold).astype(np.uint8),
                'probabilities': native, 'threshold': self.threshold}


def predict(image, checkpoint, *, device='cpu', threshold=0.5, bbox=None):
    return Predictor(checkpoint, device=device, threshold=threshold).predict(image, bbox=bbox)

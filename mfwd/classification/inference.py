"""Reusable single-plant species classifier."""
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from mfwd.rgb import prepare
from .dataset import rgb_letterbox


class Predictor:
    def __init__(self, checkpoint, *, device='cpu'):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        # Never infer label order from a new source configuration at inference.
        self.classes = tuple(saved['config']['classes'])
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError('Checkpoint classes must be nonempty and unique')
        self.epoch = saved.get('epoch')
        self.device = torch.device(device)
        self.model = resnet18(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self.classes))
        self.model.load_state_dict(saved['model'])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image, *, bbox=None):
        rgb = prepare(image, bbox)
        array = rgb_letterbox(rgb, 224)
        x = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float() / 255
        x = (x - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]
        probabilities = self.model(x.unsqueeze(0).to(self.device)).float().softmax(1)[0].cpu().tolist()
        best = max(range(len(probabilities)), key=probabilities.__getitem__)
        return dict(predicted_species=self.classes[best], probability=probabilities[best],
                    class_probabilities=dict(zip(self.classes, probabilities)),
                    checkpoint_epoch=self.epoch)


def predict(image, checkpoint, *, device='cpu', bbox=None):
    """One-shot prediction; use Predictor for multiple images."""
    return Predictor(checkpoint, device=device).predict(image, bbox=bbox)

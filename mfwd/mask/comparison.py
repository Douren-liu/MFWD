"""Explicit comparison architectures; all initialized without pretrained weights.

FCN: torchvision 0.22 fcn_resnet50 (dilated output stride 8).
DeepLabV3+: ResNet50 OS16 + ASPP(6,12,18) + OS4 low-level decoder.
The latter is our ResNet50 implementation of the V3+ topology, not torchvision
DeepLabV3 mislabeled as V3+, and not an exact Xception paper reproduction.
References: arxiv.org/abs/1411.4038; arxiv.org/abs/1802.02611.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation import fcn_resnet50
from torchvision.models.segmentation.deeplabv3 import ASPP


class FCNOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = fcn_resnet50(weights=None, weights_backbone=None, num_classes=1, aux_loss=False)

    def forward(self, x):
        return self.network(x)["out"]


def conv_bn_relu(inputs, outputs, kernel=3):
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, padding=kernel//2, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


class DeepLabV3Plus(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet50(weights=None, replace_stride_with_dilation=[False, False, True])
        self.backbone = IntermediateLayerGetter(backbone, return_layers={"layer1": "low", "layer4": "high"})
        self.aspp = ASPP(2048, [6, 12, 18], out_channels=256)
        self.low = conv_bn_relu(256, 48, 1)
        self.decoder = nn.Sequential(conv_bn_relu(304, 256), conv_bn_relu(256, 256), nn.Conv2d(256, 1, 1))

    def forward(self, x):
        features = self.backbone(x)
        low = self.low(features["low"])
        high = F.interpolate(self.aspp(features["high"]), size=low.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.decoder(torch.cat((low, high), dim=1))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_model(name):
    if name == "fcn":
        return FCNOutput(), "torchvision 0.22 FCN-ResNet50, OS8, BatchNorm, aux off; no pretrained weights"
    if name == "deeplabv3plus":
        return DeepLabV3Plus(), "DeepLabV3+-ResNet50, OS16, ASPP 6/12/18, 48-channel low projection, two 256-channel decoder convolutions, BatchNorm; no pretrained weights"
    raise ValueError(name)

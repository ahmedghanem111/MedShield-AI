"""The model: tumor yes/no, real or fake, and a mask of the tumor."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .preprocess import INPUT_CHANNELS


class MedForgeMultiTask(nn.Module):
    """ResNet-50 with two classifiers and one mask output."""

    def __init__(self, pretrained: bool = False, in_channels: int = INPUT_CHANNELS):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)

        # first layer. 4 channels: color image + one extra edge image
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        if pretrained and in_channels == 3:
            self.conv1.weight.data = resnet.conv1.weight.data.clone()
        elif pretrained and in_channels > 3:
            with torch.no_grad():
                self.conv1.weight[:, :3] = resnet.conv1.weight.data
                extra = resnet.conv1.weight.data.mean(dim=1, keepdim=True)
                self.conv1.weight[:, 3:] = extra.repeat(1, in_channels - 3, 1, 1)
        else:
            nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")

        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.tumor_head = self._classification_head()
        self.fake_head = self._classification_head()
        self.seg_head = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        if not pretrained:
            self._init_heads()

    @staticmethod
    def _classification_head() -> nn.Sequential:
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )

    def _init_heads(self) -> None:
        modules = list(self.tumor_head.modules()) + list(self.fake_head.modules()) + list(
            self.seg_head.modules()
        )
        for m in modules:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        h, w = x.shape[2], x.shape[3]
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.layer4(x)

        tumor_logit = self.tumor_head(feat)
        fake_logit = self.fake_head(feat)
        seg_logit = self.seg_head(feat)
        seg_logit = F.interpolate(seg_logit, size=(h, w), mode="bilinear", align_corners=False)
        return tumor_logit, fake_logit, seg_logit

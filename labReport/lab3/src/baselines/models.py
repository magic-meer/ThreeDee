"""Baseline model definitions for Lab Assignment 3.

Provides 4 distinct baseline architectures:
  1. SimpleCNN — lightweight custom CNN
  2. ResNet18 — torchvision pretrained ResNet-18 (fine-tuned)
  3. MobileNetV2 — torchvision pretrained MobileNetV2 (fine-tuned)
  4. EfficientNet-B0 — torchvision pretrained EfficientNet-B0 (fine-tuned)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class SimpleCNN(nn.Module):
    """Lightweight custom CNN baseline."""

    def __init__(self, num_classes: int, input_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def _build_finetuned_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """Build a torchvision pretrained model with a replaced classifier head."""
    if name == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif name == "mobilenetv2":
        weights = tv_models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = tv_models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unknown baseline model: {name}")
    return model


def build_model(
    *,
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
) -> nn.Module:
    """Factory function for baseline models."""
    if model_name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    return _build_finetuned_model(model_name, num_classes, pretrained=pretrained)


AVAILABLE_BASELINES = ["simple_cnn", "resnet18", "mobilenetv2", "efficientnet_b0"]

"""Module 4 — Proposed custom deep learning architecture.

Architecture: Dual-Branch Attention-Enhanced CNN (DBA-CNN)

Structural enhancements justified by Lab 3 Gap Analysis:
  1. Dual-branch fusion: shallow branch (fine details) + deep branch (semantic context)
  2. CBAM attention block: channel + spatial attention recalibration
  3. Residual skip paths between branches
  4. Label smoothing regularization

This addresses Lab 3 failure modes: minority-class collapse, poor temporal/context
context, and overfitting on small datasets.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """Convolutional Block Attention Module — channel + spatial attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        ca = self.channel_attention(x)
        x = x * ca
        # Spatial attention
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        spatial_input = torch.cat([max_pool, avg_pool], dim=1)
        sa = self.spatial_attention(spatial_input)
        x = x * sa
        return x


class ShallowBranch(nn.Module):
    """Shallow branch capturing fine-grained local details."""

    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        return x


class DeepBranch(nn.Module):
    """Deep branch capturing high-level semantic context."""

    def __init__(self, in_channels: int = 64, out_channels: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.cbam1 = CBAM(64)
        self.conv2 = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.cbam2 = CBAM(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.cbam1(x)
        x = self.relu(self.conv2(x))
        x = self.cbam2(x)
        x = self.pool(x)
        return x


class DBACNN(nn.Module):
    """Dual-Branch Attention-Enhanced CNN.

    Combines shallow fine-detail branch with deep semantic branch via
    residual skip paths and CBAM attention. Final classification head
    uses label smoothing during training.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.shallow = ShallowBranch(in_channels=3, out_channels=64)
        self.deep = DeepBranch(in_channels=64, out_channels=128)
        self.skip_conv = nn.Conv2d(64, 128, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shallow_feat = self.shallow(x)
        deep_feat = self.deep(shallow_feat)
        # Residual skip: align shallow features to deep dimension
        skip = self.skip_conv(shallow_feat)
        # Resize skip to match deep spatial dimensions
        if skip.shape[2:] != deep_feat.shape[2:]:
            skip = F.interpolate(skip, size=deep_feat.shape[2:], mode="bilinear", align_corners=False)
        fused = deep_feat + skip
        x = self.global_pool(fused)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

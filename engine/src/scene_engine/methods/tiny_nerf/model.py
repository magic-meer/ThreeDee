"""Compact NeRF multilayer perceptron."""

from __future__ import annotations

import torch
from torch import nn


class TinyNeRFMLP(nn.Module):
    """Predict per-sample density and color from encoded positions and directions."""

    def __init__(self, pos_dim: int, dir_dim: int | None = None, hidden_dim: int = 128, num_layers: int = 4):
        super().__init__()
        if pos_dim < 1:
            raise ValueError("pos_dim must be positive")
        if dir_dim is not None and dir_dim < 1:
            raise ValueError("dir_dim must be positive when provided")
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if num_layers < 1:
            raise ValueError("num_layers must be positive")

        self.pos_dim = pos_dim
        self.dir_dim = dir_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        layers: list[nn.Module] = []
        in_dim = pos_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.sigma_head = nn.Linear(hidden_dim, 1)
        if dir_dim is None:
            self.rgb_head: nn.Module = nn.Linear(hidden_dim, 3)
        else:
            self.rgb_head = nn.Sequential(
                nn.Linear(hidden_dim + dir_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 3),
            )

    def forward(self, pos_enc: torch.Tensor, dir_enc: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(pos_enc)
        raw_sigma = self.sigma_head(hidden).squeeze(-1)
        if self.dir_dim is None:
            rgb_input = hidden
        else:
            if dir_enc is None:
                raise ValueError("dir_enc is required when dir_dim is set")
            rgb_input = torch.cat([hidden, dir_enc], dim=-1)
        rgb = torch.sigmoid(self.rgb_head(rgb_input))
        return rgb, raw_sigma

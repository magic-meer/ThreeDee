"""Fourier positional encoding for Tiny NeRF."""

from __future__ import annotations

import math

import torch


class PositionalEncoder:
    """Sinusoidal positional encoder compatible with NeRF-style inputs."""

    def __init__(self, num_freqs: int, include_input: bool = True, enabled: bool = True):
        if num_freqs < 0:
            raise ValueError("num_freqs must be non-negative")
        self.num_freqs = num_freqs
        self.include_input = include_input
        self.enabled = enabled
        self._input_dim: int | None = None

    @property
    def output_dim(self) -> int:
        input_dim = self._input_dim if self._input_dim is not None else 3
        if not self.enabled:
            return input_dim
        extra_dims = input_dim * 2 * self.num_freqs
        return input_dim + extra_dims if self.include_input else extra_dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1:
            raise ValueError("x must have at least one dimension")
        self._input_dim = int(x.shape[-1])
        if not self.enabled:
            return x
        if self.num_freqs == 0:
            if self.include_input:
                return x
            return x[..., :0]

        freqs = 2.0 ** torch.arange(self.num_freqs, device=x.device, dtype=x.dtype)
        angles = x.unsqueeze(-1) * freqs * math.pi
        sin_enc = torch.sin(angles).flatten(start_dim=-2)
        cos_enc = torch.cos(angles).flatten(start_dim=-2)
        parts: list[torch.Tensor] = []
        if self.include_input:
            parts.append(x)
        parts.extend([sin_enc, cos_enc])
        return torch.cat(parts, dim=-1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

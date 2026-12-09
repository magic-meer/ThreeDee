"""Camera ray generation for NeRF-style OpenGL camera-to-world poses."""

from __future__ import annotations

import math

import torch


def get_rays(height: int, width: int, focal: float, c2w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-pixel ray origins and directions for a pinhole camera."""
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive")
    if not math.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal must be a positive finite value")
    if c2w.shape not in {(4, 4), (3, 4)}:
        raise ValueError("c2w must have shape (4, 4) or (3, 4)")

    pose = c2w
    dtype = pose.dtype if pose.is_floating_point() else torch.float32
    device = pose.device
    pose = pose.to(dtype=dtype, device=device)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    dirs = torch.stack(
        [
            (xs + 0.5 - width / 2.0) / focal,
            -(ys + 0.5 - height / 2.0) / focal,
            -torch.ones_like(xs),
        ],
        dim=-1,
    )
    rays_d = dirs @ pose[:3, :3].T
    rays_o = pose[:3, 3].view(1, 1, 3).expand(height, width, 3).clone()
    return rays_o, rays_d

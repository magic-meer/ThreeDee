"""Ray sampling strategies for Tiny NeRF."""

from __future__ import annotations

import math

import torch


def sample_stratified(
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    near: float,
    far: float,
    num_samples: int,
    perturb: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample points and depths stratified uniformly along each ray."""
    if rays_o.ndim != 2 or rays_o.shape[-1] != 3:
        raise ValueError("rays_o must have shape (N, 3)")
    if rays_d.shape != rays_o.shape:
        raise ValueError("rays_d must match rays_o shape")
    if rays_o.shape[0] < 1:
        raise ValueError("at least one ray is required")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if not (math.isfinite(near) and math.isfinite(far)) or near < 0.0 or far <= near:
        raise ValueError("require 0 <= near < far")

    device = rays_o.device
    dtype = rays_o.dtype if rays_o.is_floating_point() else torch.float32
    n_rays = rays_o.shape[0]
    rays_o = rays_o.to(dtype=dtype)
    rays_d = rays_d.to(dtype=dtype, device=device)

    if perturb:
        edges = torch.linspace(0.0, 1.0, num_samples + 1, device=device, dtype=dtype)
        lower = edges[:-1].unsqueeze(0)
        upper = edges[1:].unsqueeze(0)
        random = torch.rand((n_rays, num_samples), device=device, dtype=dtype)
        t_vals = lower + random * (upper - lower)
    else:
        t_vals = torch.linspace(0.0, 1.0, num_samples, device=device, dtype=dtype).unsqueeze(0).expand(n_rays, -1)

    z_vals = near + (far - near) * t_vals
    pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
    return pts, z_vals

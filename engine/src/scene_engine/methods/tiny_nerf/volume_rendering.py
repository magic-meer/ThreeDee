"""Classical NeRF volume rendering."""

from __future__ import annotations

import torch


def volume_render(
    raw_rgb: torch.Tensor,
    raw_sigma: torch.Tensor,
    z_vals: torch.Tensor,
    rays_d: torch.Tensor,
    white_bkgd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render RGB, depth, and sample weights from density and color samples."""
    if raw_rgb.ndim != 3 or raw_rgb.shape[-1] != 3:
        raise ValueError("raw_rgb must have shape (N, num_samples, 3)")
    n_rays, num_samples, _ = raw_rgb.shape
    if raw_sigma.shape != (n_rays, num_samples):
        raise ValueError("raw_sigma must have shape (N, num_samples)")
    if z_vals.shape != (n_rays, num_samples):
        raise ValueError("z_vals must have shape (N, num_samples)")
    if rays_d.shape != (n_rays, 3):
        raise ValueError("rays_d must have shape (N, 3)")

    sigma = torch.relu(raw_sigma)
    if num_samples > 1:
        dists = torch.cat([z_vals[:, 1:] - z_vals[:, :-1], torch.zeros_like(z_vals[:, :1])], dim=-1)
    else:
        dists = torch.zeros_like(z_vals)
    ray_scale = torch.norm(rays_d, dim=-1, keepdim=True).to(dtype=z_vals.dtype, device=z_vals.device)
    dists = dists * ray_scale

    alpha = 1.0 - torch.exp(-sigma * dists)
    alpha = torch.clamp(alpha, min=0.0, max=1.0)
    transmittance = torch.cumprod(
        torch.cat(
            [
                torch.ones_like(alpha[:, :1]),
                (1.0 - alpha).clamp(min=0.0),
            ],
            dim=-1,
        ),
        dim=-1,
    )[:, :-1]

    weights = alpha * transmittance
    acc = weights.sum(dim=-1)
    rgb_map = (weights[..., None] * raw_rgb).sum(dim=1)
    depth_map = (weights * z_vals).sum(dim=-1)
    if white_bkgd:
        rgb_map = rgb_map + (1.0 - acc[:, None])
    return rgb_map, depth_map, weights

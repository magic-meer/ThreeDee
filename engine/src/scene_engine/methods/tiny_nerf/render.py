"""Ray rendering and PNG output for Tiny NeRF."""

from __future__ import annotations

from pathlib import Path

import torch

from scene_engine.methods.tiny_nerf.model import TinyNeRFMLP
from scene_engine.methods.tiny_nerf.positional_encoding import PositionalEncoder
from scene_engine.methods.tiny_nerf.rays import get_rays
from scene_engine.methods.tiny_nerf.sampling import sample_stratified
from scene_engine.methods.tiny_nerf.volume_rendering import volume_render


def render_rays(
    model: TinyNeRFMLP,
    pos_encoder: PositionalEncoder,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    *,
    near: float,
    far: float,
    num_samples: int,
    dir_encoder: PositionalEncoder | None = None,
    white_bkgd: bool = True,
    perturb: bool = False,
) -> torch.Tensor:
    """Render one RGB color per input ray."""
    n_rays = rays_o.shape[0]
    pts, z_vals = sample_stratified(rays_o, rays_d, near, far, num_samples, perturb=perturb)
    pos_enc = pos_encoder(pts).reshape(n_rays * num_samples, -1)

    dir_enc: torch.Tensor | None = None
    if model.dir_dim is not None:
        if dir_encoder is None:
            raise ValueError("dir_encoder is required when model.dir_dim is set")
        ray_dirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True).clamp(min=1e-8)
        per_ray_dir = dir_encoder(ray_dirs)
        dir_enc = per_ray_dir[:, None, :].expand(-1, num_samples, -1).reshape(n_rays * num_samples, -1)

    rgb_flat, sigma_flat = model(pos_enc, dir_enc)
    raw_rgb = rgb_flat.reshape(n_rays, num_samples, 3)
    raw_sigma = sigma_flat.reshape(n_rays, num_samples)
    rendered, _, _ = volume_render(raw_rgb, raw_sigma, z_vals, rays_d, white_bkgd=white_bkgd)
    return rendered


def render_image(
    model: TinyNeRFMLP,
    pos_encoder: PositionalEncoder,
    *,
    pose: torch.Tensor,
    height: int,
    width: int,
    focal: float,
    near: float,
    far: float,
    num_samples: int,
    dir_encoder: PositionalEncoder | None = None,
    white_bkgd: bool = True,
    chunk: int = 1024,
) -> torch.Tensor:
    """Render an HxWx3 image for one camera-to-world pose."""
    if chunk < 1:
        raise ValueError("chunk must be positive")
    device = next(model.parameters()).device
    pose = pose.to(device=device, dtype=torch.float32)
    rays_o, rays_d = get_rays(height, width, focal, pose)
    rays_o = rays_o.reshape(-1, 3).to(device)
    rays_d = rays_d.reshape(-1, 3).to(device)

    rendered_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, rays_o.shape[0], chunk):
            rendered_chunks.append(
                render_rays(
                    model,
                    pos_encoder,
                    rays_o[start : start + chunk],
                    rays_d[start : start + chunk],
                    near=near,
                    far=far,
                    num_samples=num_samples,
                    dir_encoder=dir_encoder,
                    white_bkgd=white_bkgd,
                    perturb=False,
                ).cpu()
            )
    image = torch.cat(rendered_chunks, dim=0).reshape(height, width, 3)
    return image.clamp(0.0, 1.0)


def save_png(image: torch.Tensor, path: Path) -> None:
    """Save an HxWx3 float image in [0, 1] as PNG."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    array = (image.detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype("uint8")
    from PIL import Image

    Image.fromarray(array).save(target, format="PNG")


__all__ = ["render_image", "render_rays", "save_png"]

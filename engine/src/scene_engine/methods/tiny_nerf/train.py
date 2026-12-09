"""Training and held-out evaluation for a compact PyTorch NeRF."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from scene_engine.contracts import atomic_write_json
from scene_engine.methods.tiny_nerf.model import TinyNeRFMLP
from scene_engine.methods.tiny_nerf.positional_encoding import PositionalEncoder
from scene_engine.methods.tiny_nerf.rays import get_rays
from scene_engine.methods.tiny_nerf.render import render_image, render_rays, save_png

ProgressCallback = Callable[[int, int, float], None]
LogCallback = Callable[[str], None]

PSNR_EPSILON = 1e-12


@dataclass(frozen=True)
class TinyNeRFRunOutput:
    """Measured outputs from a completed Tiny NeRF run."""

    checkpoint_path: Path
    loss_history_path: Path
    eval_render_paths: list[Path]
    loss_history: list[float]
    eval_psnr: float
    num_iters: int


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _prepare_images(images: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(images, torch.Tensor):
        images = torch.as_tensor(images)
    tensor = images.detach().cpu().to(dtype=torch.float32)
    if tensor.ndim != 4 or tensor.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (N, H, W, 3)")
    if tensor.shape[0] < 1 or tensor.shape[1] < 1 or tensor.shape[2] < 1:
        raise ValueError(f"{name} must contain at least one image and pixel")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    if (tensor < 0.0).any() or (tensor > 1.0).any():
        raise ValueError(f"{name} values must be in [0, 1]")
    return tensor.clone()


def _prepare_poses(poses: torch.Tensor, name: str, expected_count: int) -> torch.Tensor:
    if not isinstance(poses, torch.Tensor):
        poses = torch.as_tensor(poses)
    tensor = poses.detach().cpu().to(dtype=torch.float32)
    if tensor.ndim != 3 or tensor.shape[1:] != (4, 4):
        raise ValueError(f"{name} must have shape (N, 4, 4)")
    if tensor.shape[0] != expected_count:
        raise ValueError(f"{name} count must match image count")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor.clone()


def _atomic_torch_save(payload: dict[str, object], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _psnr_from_mse(mse: float) -> float:
    if not math.isfinite(mse) or mse < 0.0:
        raise ValueError("MSE must be finite and non-negative")
    return -10.0 * math.log10(max(mse, PSNR_EPSILON))


def train_tiny_nerf(
    *,
    train_images: torch.Tensor,
    train_poses: torch.Tensor,
    eval_images: torch.Tensor,
    eval_poses: torch.Tensor,
    focal: float,
    output_dir: Path,
    num_iters: int = 1000,
    num_samples: int = 32,
    batch_rays: int = 1024,
    near: float = 2.0,
    far: float = 6.0,
    learning_rate: float = 5e-4,
    hidden_dim: int = 128,
    num_layers: int = 4,
    num_freqs_pos: int = 10,
    num_freqs_dir: int = 4,
    view_dirs: bool = False,
    white_bkgd: bool = True,
    perturb: bool = True,
    seed: int = 0,
    progress_callback: ProgressCallback | None = None,
    log_callback: LogCallback | None = None,
) -> TinyNeRFRunOutput:
    """Train Tiny NeRF and measure held-out PSNR plus render artifacts."""
    num_iters = _positive_int(num_iters, "num_iters")
    num_samples = _positive_int(num_samples, "num_samples")
    batch_rays = _positive_int(batch_rays, "batch_rays")
    hidden_dim = _positive_int(hidden_dim, "hidden_dim")
    num_layers = _positive_int(num_layers, "num_layers")
    num_freqs_pos = _positive_int(num_freqs_pos, "num_freqs_pos")
    num_freqs_dir = _positive_int(num_freqs_dir, "num_freqs_dir")
    if not math.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal must be a positive finite value")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be a positive finite value")
    if not (math.isfinite(near) and math.isfinite(far)) or near < 0.0 or far <= near:
        raise ValueError("require 0 <= near < far")

    train_images_tensor = _prepare_images(train_images, "train_images")
    eval_images_tensor = _prepare_images(eval_images, "eval_images")
    train_poses_tensor = _prepare_poses(train_poses, "train_poses", train_images_tensor.shape[0])
    eval_poses_tensor = _prepare_poses(eval_poses, "eval_poses", eval_images_tensor.shape[0])

    n_train, height, width, _ = train_images_tensor.shape
    eval_n, eval_height, eval_width, _ = eval_images_tensor.shape
    if (eval_height, eval_width) != (height, width):
        raise ValueError("eval_images dimensions must match train_images")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    render_dir = output_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    loss_history_path = output_dir / "loss_history.json"

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pos_encoder = PositionalEncoder(num_freqs=num_freqs_pos, include_input=True, enabled=True)
    dir_encoder = PositionalEncoder(num_freqs=num_freqs_dir, include_input=True, enabled=True) if view_dirs else None
    model = TinyNeRFMLP(
        pos_dim=pos_encoder.output_dim,
        dir_dim=dir_encoder.output_dim if dir_encoder is not None else None,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).to(device)

    rays_o_parts: list[torch.Tensor] = []
    rays_d_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    for image, pose in zip(train_images_tensor, train_poses_tensor, strict=True):
        rays_o, rays_d = get_rays(height, width, float(focal), pose)
        rays_o_parts.append(rays_o.reshape(-1, 3))
        rays_d_parts.append(rays_d.reshape(-1, 3))
        target_parts.append(image.reshape(-1, 3))

    all_rays_o = torch.cat(rays_o_parts, dim=0).to(device)
    all_rays_d = torch.cat(rays_d_parts, dim=0).to(device)
    all_targets = torch.cat(target_parts, dim=0).to(device)
    n_pool = all_rays_o.shape[0]

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_history: list[float] = []
    log = log_callback or (lambda _line: None)
    progress = progress_callback or (lambda _step, _total, _loss: None)

    log(f"tiny_nerf: training {n_train} image(s), {n_pool} rays, {num_iters} iterations on {device}")
    for step in range(1, num_iters + 1):
        indices = torch.randint(0, n_pool, (batch_rays,), device=device)
        rays_o = all_rays_o[indices]
        rays_d = all_rays_d[indices]
        target = all_targets[indices]

        optimizer.zero_grad(set_to_none=True)
        rendered = render_rays(
            model,
            pos_encoder,
            rays_o,
            rays_d,
            near=near,
            far=far,
            num_samples=num_samples,
            dir_encoder=dir_encoder,
            white_bkgd=white_bkgd,
            perturb=perturb,
        )
        loss = torch.mean((rendered - target) ** 2)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.detach().cpu().item())
        if not math.isfinite(loss_value):
            raise RuntimeError(f"non-finite training loss at iteration {step}")
        loss_history.append(loss_value)
        progress(step, num_iters, loss_value)
        log(f"tiny_nerf: iter {step}/{num_iters} loss={loss_value:.6f}")

    atomic_write_json(loss_history_path, loss_history)

    model.eval()
    psnr_values: list[float] = []
    eval_render_paths: list[Path] = []
    for eval_idx in range(eval_n):
        rendered = render_image(
            model,
            pos_encoder,
            pose=eval_poses_tensor[eval_idx],
            height=eval_height,
            width=eval_width,
            focal=float(focal),
            near=near,
            far=far,
            num_samples=num_samples,
            dir_encoder=dir_encoder,
            white_bkgd=white_bkgd,
        )
        target_image = eval_images_tensor[eval_idx].cpu()
        mse = float(torch.mean((rendered - target_image) ** 2).item())
        psnr_values.append(_psnr_from_mse(mse))
        render_path = render_dir / f"eval_{eval_idx:03d}.png"
        save_png(rendered, render_path)
        eval_render_paths.append(render_path)

    eval_psnr = sum(psnr_values) / len(psnr_values)
    if not math.isfinite(eval_psnr):
        raise RuntimeError("eval PSNR is not finite")

    checkpoint: dict[str, object] = {
        "model_state_dict": _cpu_state_dict(model),
        "model_config": {
            "pos_dim": pos_encoder.output_dim,
            "dir_dim": dir_encoder.output_dim if dir_encoder is not None else None,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
        },
        "pos_encoder_config": {
            "num_freqs": num_freqs_pos,
            "include_input": True,
            "enabled": True,
        },
        "dir_encoder_config": (
            {"num_freqs": num_freqs_dir, "include_input": True, "enabled": True} if dir_encoder is not None else None
        ),
        "num_samples": num_samples,
        "near": near,
        "far": far,
        "focal": float(focal),
        "white_bkgd": white_bkgd,
        "iteration": num_iters,
        "loss_history_path": loss_history_path.name,
        "eval_psnr": eval_psnr,
    }
    _atomic_torch_save(checkpoint, checkpoint_path)
    log(f"tiny_nerf: eval PSNR={eval_psnr:.4f} dB on {eval_n} held-out image(s); checkpoint={checkpoint_path}")

    return TinyNeRFRunOutput(
        checkpoint_path=checkpoint_path,
        loss_history_path=loss_history_path,
        eval_render_paths=eval_render_paths,
        loss_history=loss_history,
        eval_psnr=eval_psnr,
        num_iters=num_iters,
    )

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scene_engine.contracts import JobSpec
from scene_engine.methods.base import get_method, run_job
from scene_engine.methods.tiny_nerf.positional_encoding import PositionalEncoder
from scene_engine.methods.tiny_nerf.rays import get_rays
from scene_engine.methods.tiny_nerf.sampling import sample_stratified
from scene_engine.methods.tiny_nerf.train import train_tiny_nerf
from scene_engine.methods.tiny_nerf.volume_rendering import volume_render
from scene_engine.methods.tiny_nerf_adapter import TinyNeRFMethod, load_rgb_float


def test_positional_encoder_shapes_and_disabled_mode():
    x = torch.zeros((5, 3))
    enc = PositionalEncoder(num_freqs=6, include_input=True, enabled=True)
    assert enc(x).shape == (5, 3 + 3 * 2 * 6)
    disabled = PositionalEncoder(num_freqs=6, include_input=True, enabled=False)
    assert disabled.output_dim == 3
    assert torch.equal(disabled(x), x)


def test_get_rays_center_pixel_points_along_negative_z_in_opengl():
    c2w = torch.eye(4)
    rays_o, rays_d = get_rays(height=3, width=3, focal=10.0, c2w=c2w)
    assert rays_o.shape == (3, 3, 3)
    assert torch.allclose(rays_o, torch.zeros_like(rays_o))
    assert torch.allclose(rays_d[1, 1], torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)


def test_stratified_sampling_bounds():
    rays_o = torch.zeros((4, 3))
    rays_d = torch.tensor([[0.0, 0.0, -1.0]] * 4)
    pts, z_vals = sample_stratified(rays_o, rays_d, near=2.0, far=6.0, num_samples=16, perturb=False)
    assert pts.shape == (4, 16, 3)
    assert (z_vals >= 2.0).all() and (z_vals <= 6.0).all()


def test_volume_render_opaque_constant_color():
    raw_rgb = torch.ones((2, 8, 3)) * torch.tensor([0.8, 0.2, 0.4])
    raw_sigma = torch.ones((2, 8)) * 100.0
    z_vals = torch.linspace(2.0, 6.0, 8).unsqueeze(0).expand(2, 8)
    rays_d = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    rgb_map, _, weights = volume_render(raw_rgb, raw_sigma, z_vals, rays_d, white_bkgd=True)
    assert torch.allclose(rgb_map[0], torch.tensor([0.8, 0.2, 0.4]), atol=1e-3)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-3)


def test_tiny_nerf_synthetic_run_produces_checkpoint_loss_render_and_finite_psnr(tmp_path: Path):
    images = torch.full((2, 8, 8, 3), 0.5)
    poses = torch.eye(4).unsqueeze(0).expand(2, 4, 4).clone()
    out_dir = tmp_path / "tiny_run"
    result = train_tiny_nerf(
        train_images=images[:1],
        train_poses=poses[:1],
        eval_images=images[1:],
        eval_poses=poses[1:],
        focal=10.0,
        output_dir=out_dir,
        num_iters=3,
        num_samples=4,
        batch_rays=16,
    )
    assert (out_dir / "checkpoint.pt").exists()
    assert (out_dir / "loss_history.json").exists()
    assert (out_dir / "renders" / "eval_000.png").exists()
    assert len(result.loss_history) == 3
    assert result.eval_psnr == result.eval_psnr
    assert math.isfinite(result.eval_psnr)


def _write_rgba_png(path: Path, size: int = 8) -> None:
    from PIL import Image

    img = Image.new("RGBA", (size, size), (200, 30, 30, 255))
    px = img.load()
    px[0, 0] = (10, 20, 30, 0)
    px[1, 0] = (0, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _identity() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _frame(file_path: str) -> dict[str, object]:
    return {"file_path": file_path, "transform_matrix": _identity()}


def _make_transforms_dataset(root: Path, *, rgba: bool = True) -> Path:
    ds = root / "synthetic_ds"
    _write_rgba_png(ds / "train" / "r_0.png")
    _write_rgba_png(ds / "test" / "r_0.png")
    train_meta = {"camera_angle_x": 0.7, "frames": [_frame("train/r_0")]}
    test_meta = {"camera_angle_x": 0.7, "frames": [_frame("test/r_0")]}
    (ds / "transforms_train.json").write_text(json.dumps(train_meta), encoding="utf-8")
    (ds / "transforms_test.json").write_text(json.dumps(test_meta), encoding="utf-8")
    return ds


class _RecordingCallbacks:
    def __init__(self) -> None:
        self.progress: list[object] = []
        self.logs: list[str] = []

    def on_progress(self, event: object) -> None:
        self.progress.append(event)

    def on_log(self, line: str) -> None:
        self.logs.append(line)


def _make_job(ds: Path, out: Path, num_iters: int = 2) -> JobSpec:
    return JobSpec(
        job_id="j-tiny-nerf",
        project_id="p1",
        dataset_id="d1",
        method="tiny_nerf",
        dataset_path=str(ds),
        output_dir=str(out),
        device_policy="cpu_development",
        config={
            "num_iters": num_iters,
            "num_samples": 4,
            "batch_rays": 16,
            "hidden_dim": 32,
            "num_layers": 2,
        },
    )


def test_tiny_nerf_method_run_job_transforms_train_test_rgba_white_bg(tmp_path: Path):
    ds = _make_transforms_dataset(tmp_path, rgba=True)
    out = tmp_path / "run_tiny_nerf"
    callbacks = _RecordingCallbacks()

    result = run_job(_make_job(ds, out), callbacks)

    assert result.status == "completed", result.failure
    assert result.method == "tiny_nerf"
    assert result.is_mock is False
    assert result.metrics["psnr"].value is not None
    assert math.isfinite(result.metrics["psnr"].value)
    assert result.metrics["psnr"].split == "eval"

    artifact_paths = {a.relative_path for a in result.artifacts}
    assert "checkpoint.pt" in artifact_paths
    assert "loss_history.json" in artifact_paths
    assert "renders/eval_000.png" in artifact_paths
    kinds = {a.kind for a in result.artifacts}
    assert "checkpoint" in kinds
    assert "render" in kinds
    for artifact in result.artifacts:
        assert (out / artifact.relative_path).exists(), artifact.relative_path

    loss_history = json.loads((out / "loss_history.json").read_text(encoding="utf-8"))
    assert len(loss_history) == 2
    assert (out / "checkpoint.pt").stat().st_size > 0

    assert callbacks.logs
    train_progress = [e for e in callbacks.progress if getattr(e, "stage", None) == "train"]
    assert train_progress
    assert any(getattr(e, "step", None) == 2 for e in train_progress)
    assert all(getattr(e, "indeterminate", True) is False for e in train_progress)

    transparent_pixels = load_rgb_float(ds / "train" / "r_0.png")
    assert transparent_pixels[0, 0].tolist() == [1.0, 1.0, 1.0]
    assert transparent_pixels[0, 1].tolist() == [1.0, 1.0, 1.0]


def test_tiny_nerf_method_supports_transforms_json(tmp_path: Path):
    ds = tmp_path / "single_transforms"
    _write_rgba_png(ds / "r_0.png")
    meta = {"camera_angle_x": 0.7, "frames": [_frame("r_0")]}
    (ds / "transforms.json").write_text(json.dumps(meta), encoding="utf-8")
    out = tmp_path / "run_transforms_json"

    result = run_job(_make_job(ds, out, num_iters=1), _RecordingCallbacks())

    assert result.status == "completed", result.failure
    assert result.metrics["psnr"].value is not None
    assert (out / "checkpoint.pt").exists()
    assert (out / "renders" / "eval_000.png").exists()


def test_tiny_nerf_registered_with_dash_alias():
    method = get_method("tiny-nerf")
    assert isinstance(method, TinyNeRFMethod)
    assert method.name == "tiny_nerf"
    assert method.is_mock is False

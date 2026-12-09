"""ReconstructionMethod adapter for custom Tiny NeRF."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from scene_engine.contracts import (
    Artifact,
    EvaluationReport,
    JobSpec,
    MetricRecord,
    ResultManifest,
    ValidationReport,
)
from scene_engine.contracts.result import TrainingSummary
from scene_engine.hardware import DoctorReport
from scene_engine.methods.base import MethodCallbacks, ProgressEvent, register_method

if TYPE_CHECKING:
    import torch


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _progress(
    callbacks: MethodCallbacks,
    *,
    stage: str,
    message: str,
    step: int | None = None,
    total_steps: int | None = None,
    indeterminate: bool = True,
) -> None:
    callbacks.on_progress(
        ProgressEvent(
            stage=stage,
            message=message,
            step=step,
            total_steps=total_steps,
            indeterminate=indeterminate,
            timestamp=_now(),
        )
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload


def _frames(meta: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{source.name} must contain a non-empty frames list")
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError(f"{source.name} frames must be JSON objects")
    return frames


def _positive_float(value: object, name: str) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return parsed


def _int_config(config: dict[str, Any], key: str, default: int, *, minimum: int = 1) -> int:
    value = config.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if parsed != value or parsed < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return parsed


def _float_config(config: dict[str, Any], key: str, default: float) -> float:
    value = config.get(key, default)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{key} must be a finite number")
    return parsed


def _bool_config(config: dict[str, Any], key: str, default: bool) -> bool:
    value = config.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _resolve_frame_path(root: Path, file_path: object) -> Path:
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("frame file_path must be a non-empty string")
    raw_path = file_path.strip()
    if "\x00" in raw_path:
        raise ValueError("frame file_path must not contain null bytes")
    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if ".." in parts:
        raise ValueError(f"frame file_path must not contain '..': {file_path!r}")
    if normalized.startswith("/") or normalized.startswith("\\"):
        raise ValueError(f"frame file_path must be relative: {file_path!r}")
    if len(normalized) >= 2 and normalized[1] == ":":
        raise ValueError(f"frame file_path must be relative: {file_path!r}")
    if Path(raw_path).is_absolute():
        raise ValueError(f"frame file_path must be relative: {file_path!r}")

    root_resolved = root.resolve()
    base = root_resolved / raw_path

    def checked(candidate: Path) -> Path | None:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(f"frame file_path escapes dataset root: {file_path!r}")
        if resolved.is_file():
            return resolved
        return None

    candidates = [base]
    if base.suffix == "":
        candidates.extend(
            [
                base.parent / f"{base.name}.png",
                base.parent / f"{base.name}.jpg",
                base.parent / f"{base.name}.jpeg",
            ]
        )
    for candidate in candidates:
        found = checked(candidate)
        if found is not None:
            return found
    raise FileNotFoundError(f"frame image not found for file_path={file_path!r}")


def load_rgb_float(path: Path) -> torch.Tensor:
    """Load an image as float RGB in [0, 1], compositing transparency onto white."""
    import numpy as np
    import torch

    with Image.open(path) as source:
        rgba = source.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composed = Image.alpha_composite(background, rgba).convert("RGB")
        array = np.asarray(composed, dtype=np.float32) / 255.0
    return torch.from_numpy(array.copy())


def _pose_from_frame(frame: dict[str, Any]) -> list[list[float]]:
    matrix = frame.get("transform_matrix")
    if matrix is None:
        raise ValueError("frame is missing transform_matrix")
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise ValueError("transform_matrix must be a 4x4 array")
    pose: list[list[float]] = []
    for row in matrix:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("transform_matrix must be a 4x4 array")
        converted_row: list[float] = []
        for value in row:
            if isinstance(value, bool):
                raise ValueError("transform_matrix values must be finite numbers")
            try:
                converted = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("transform_matrix values must be finite numbers") from exc
            if not math.isfinite(converted):
                raise ValueError("transform_matrix values must be finite numbers")
            converted_row.append(converted)
        pose.append(converted_row)
    return pose


def _stack_images(root: Path, frames: list[dict[str, Any]], name: str) -> torch.Tensor:
    import torch

    if not frames:
        raise ValueError(f"{name} requires at least one frame")
    images = [load_rgb_float(_resolve_frame_path(root, frame.get("file_path"))) for frame in frames]
    first_shape = images[0].shape
    for image in images[1:]:
        if image.shape != first_shape:
            raise ValueError(f"{name} image dimensions must be uniform")
    return torch.stack(images, dim=0)


def _poses_for_frames(frames: list[dict[str, Any]], name: str) -> torch.Tensor:
    import torch

    if not frames:
        raise ValueError(f"{name} requires at least one pose")
    return torch.tensor([_pose_from_frame(frame) for frame in frames], dtype=torch.float32)


def _focal_px(meta: dict[str, Any], width: int, height: int, config: dict[str, Any]) -> float:
    if config.get("focal") is not None:
        return _positive_float(config["focal"], "focal")
    if meta.get("fl_x") is not None:
        return _positive_float(meta["fl_x"], "fl_x")
    if meta.get("fl_y") is not None:
        return _positive_float(meta["fl_y"], "fl_y")
    if meta.get("camera_angle_x") is not None:
        angle_x = _positive_float(meta["camera_angle_x"], "camera_angle_x")
        focal = 0.5 * width / math.tan(0.5 * angle_x)
        return _positive_float(focal, "camera_angle_x")
    if meta.get("camera_angle_y") is not None:
        angle_y = _positive_float(meta["camera_angle_y"], "camera_angle_y")
        focal = 0.5 * height / math.tan(0.5 * angle_y)
        return _positive_float(focal, "camera_angle_y")
    raise ValueError("dataset must provide fl_x, fl_y, camera_angle_x, camera_angle_y, or config.focal")


def _dataset_file(root: Path, name: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / name).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"{name} escapes dataset root")
    return candidate


def _load_tiny_nerf_dataset(root: Path, config: dict[str, Any]) -> dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"dataset directory not found: {root}")

    train_transforms = _dataset_file(root, "transforms_train.json")
    test_transforms = _dataset_file(root, "transforms_test.json")
    single_transforms = _dataset_file(root, "transforms.json")
    warnings: list[str] = []

    if train_transforms.exists() or test_transforms.exists():
        if not (train_transforms.is_file() and test_transforms.is_file()):
            raise ValueError("transforms_train.json and transforms_test.json must both exist")
        train_meta = _read_json_object(train_transforms)
        eval_meta = _read_json_object(test_transforms)
        train_frames = _frames(train_meta, train_transforms)
        eval_frames = _frames(eval_meta, test_transforms)
        focal_meta = train_meta
    elif single_transforms.is_file():
        meta = _read_json_object(single_transforms)
        all_frames = _frames(meta, single_transforms)
        focal_meta = meta
        if len(all_frames) == 1:
            train_frames = list(all_frames)
            eval_frames = list(all_frames)
            warnings.append("transforms.json has one frame; eval PSNR is measured on the training frame, not held-out")
        else:
            eval_indices = set(range(0, len(all_frames), 8))
            eval_frames = [frame for idx, frame in enumerate(all_frames) if idx in eval_indices]
            train_frames = [frame for idx, frame in enumerate(all_frames) if idx not in eval_indices]
            if not train_frames:
                train_frames = list(all_frames)
            if not eval_frames:
                eval_frames = list(all_frames)
    else:
        raise ValueError("dataset must contain transforms_train.json + transforms_test.json or transforms.json")

    train_images = _stack_images(root, train_frames, "train")
    eval_images = _stack_images(root, eval_frames, "eval")
    train_poses = _poses_for_frames(train_frames, "train")
    eval_poses = _poses_for_frames(eval_frames, "eval")

    train_shape = train_images.shape
    eval_shape = eval_images.shape
    if train_shape[1:3] != eval_shape[1:3]:
        raise ValueError("train and eval image dimensions must match")
    height = int(train_shape[1])
    width = int(train_shape[2])
    focal = _focal_px(focal_meta, width, height, config)
    return {
        "train_images": train_images,
        "train_poses": train_poses,
        "eval_images": eval_images,
        "eval_poses": eval_poses,
        "focal": focal,
        "width": width,
        "height": height,
        "warnings": warnings,
    }


def _artifact(
    kind: str,
    relative_path: str,
    output_dir: Path,
    *,
    mime_type: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Artifact:
    path = output_dir / relative_path
    return Artifact(
        kind=kind,  # type: ignore[arg-type]
        relative_path=relative_path,
        mime_type=mime_type,
        size_bytes=path.stat().st_size if path.is_file() else None,
        metadata=metadata or {},
    )


def _render_artifacts(output_dir: Path) -> list[Artifact]:
    render_dir = output_dir / "renders"
    if not render_dir.is_dir():
        return []
    artifacts: list[Artifact] = []
    for render_path in sorted(render_dir.glob("eval_*.png")):
        relative_path = render_path.relative_to(output_dir).as_posix()
        artifacts.append(_artifact("render", relative_path, output_dir, mime_type="image/png"))
    return artifacts


class TinyNeRFMethod:
    """Custom PyTorch Tiny NeRF reconstruction method."""

    name = "tiny_nerf"
    is_mock = False

    def validate(self, job: JobSpec, env: DoctorReport) -> ValidationReport:
        root = Path(job.dataset_path).expanduser().resolve()
        errors: list[str] = []
        warnings: list[str] = []
        image_count = 0
        uniform_width: int | None = None
        uniform_height: int | None = None
        has_poses = False
        try:
            dataset = _load_tiny_nerf_dataset(root, job.config)
            image_count = int(dataset["train_images"].shape[0]) + int(dataset["eval_images"].shape[0])
            uniform_height = int(dataset["height"])
            uniform_width = int(dataset["width"])
            has_poses = True
            warnings.extend(dataset["warnings"])
        except Exception as exc:
            errors.append(str(exc) or type(exc).__name__)
        return ValidationReport(
            valid=not errors,
            dataset_path=str(root),
            source_type="prepared_dataset",
            image_count=image_count,
            uniform_width=uniform_width,
            uniform_height=uniform_height,
            has_poses=has_poses,
            errors=errors,
            warnings=warnings,
            details={"format": "nerf_synthetic", "white_background_rgba": True},
        )

    def train(self, job: JobSpec, callbacks: MethodCallbacks) -> ResultManifest:
        from scene_engine.methods.tiny_nerf.train import train_tiny_nerf

        started_at = _now()
        output_dir = Path(job.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        config = dict(job.config or {})

        _progress(callbacks, stage="load", message="Loading Tiny NeRF dataset", indeterminate=True)
        callbacks.on_log(f"tiny_nerf: loading dataset from {Path(job.dataset_path).expanduser().resolve()}")
        dataset = _load_tiny_nerf_dataset(Path(job.dataset_path).expanduser().resolve(), config)
        for warning in dataset["warnings"]:
            callbacks.on_log(f"tiny_nerf: warning: {warning}")

        num_iters = _int_config(config, "num_iters", 1000)
        num_samples = _int_config(config, "num_samples", 32)
        batch_rays = _int_config(config, "batch_rays", 1024)
        hidden_dim = _int_config(config, "hidden_dim", 128)
        num_layers = _int_config(config, "num_layers", 4)
        num_freqs_pos = _int_config(config, "num_freqs_pos", 10)
        num_freqs_dir = _int_config(config, "num_freqs_dir", 4)
        seed = _int_config(config, "seed", 0, minimum=0)
        learning_rate = _float_config(config, "learning_rate", 5e-4)
        near = _float_config(config, "near", 2.0)
        far = _float_config(config, "far", 6.0)
        white_bkgd = _bool_config(config, "white_bkgd", True)
        perturb = _bool_config(config, "perturb", True)
        view_dirs = _bool_config(config, "view_dirs", False)

        def on_progress(step: int, total_steps: int, loss: float) -> None:
            _progress(
                callbacks,
                stage="train",
                message=f"iteration {step}/{total_steps} loss={loss:.6f}",
                step=step,
                total_steps=total_steps,
                indeterminate=False,
            )

        run_output = train_tiny_nerf(
            train_images=dataset["train_images"],
            train_poses=dataset["train_poses"],
            eval_images=dataset["eval_images"],
            eval_poses=dataset["eval_poses"],
            focal=float(dataset["focal"]),
            output_dir=output_dir,
            num_iters=num_iters,
            num_samples=num_samples,
            batch_rays=batch_rays,
            near=near,
            far=far,
            learning_rate=learning_rate,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_freqs_pos=num_freqs_pos,
            num_freqs_dir=num_freqs_dir,
            view_dirs=view_dirs,
            white_bkgd=white_bkgd,
            perturb=perturb,
            seed=seed,
            progress_callback=on_progress,
            log_callback=callbacks.on_log,
        )

        eval_psnr = float(run_output.eval_psnr)
        if not math.isfinite(eval_psnr):
            raise RuntimeError("Tiny NeRF eval PSNR was not measured or is not finite")

        checkpoint_artifact = _artifact(
            "checkpoint",
            "checkpoint.pt",
            output_dir,
            mime_type="application/octet-stream",
            metadata={"format": "pytorch_state", "is_mock": False},
        )
        loss_artifact = _artifact(
            "log",
            "loss_history.json",
            output_dir,
            mime_type="application/json",
            metadata={"name": "loss_history", "iterations": num_iters},
        )
        _progress(
            callbacks,
            stage="eval",
            message=f"held-out PSNR={eval_psnr:.4f} dB",
            step=num_iters,
            total_steps=num_iters,
            indeterminate=False,
        )
        callbacks.on_log(f"tiny_nerf: measured eval PSNR={eval_psnr:.4f} dB")

        finished_at = _now()
        duration_seconds = (finished_at - started_at).total_seconds()
        return ResultManifest(
            job_id=job.job_id,
            method="tiny_nerf",
            status="completed",
            is_mock=False,
            started_at=started_at,
            finished_at=finished_at,
            metrics={
                "psnr": MetricRecord(
                    name="psnr",
                    value=eval_psnr,
                    unit="dB",
                    split="eval",
                    metadata={"measured": True, "source": "tiny_nerf_eval_renders"},
                )
            },
            artifacts=[checkpoint_artifact, loss_artifact],
            training_summary=TrainingSummary(
                started_at=started_at,
                finished_at=finished_at,
                duration_seconds=duration_seconds,
                total_steps=num_iters,
                completed_steps=num_iters,
                final_loss=run_output.loss_history[-1],
                checkpoint_path="checkpoint.pt",
                extra={
                    "eval_psnr": eval_psnr,
                    "num_samples": num_samples,
                    "batch_rays": batch_rays,
                    "eval_render_count": len(run_output.eval_render_paths),
                    "num_train_images": int(dataset["train_images"].shape[0]),
                    "num_eval_images": int(dataset["eval_images"].shape[0]),
                },
            ),
            warnings=list(dataset["warnings"]),
        )

    def evaluate(self, job: JobSpec, result: ResultManifest) -> EvaluationReport:
        existing = result.metrics.get("psnr")
        measured_value: float | None = None
        if existing is not None and existing.value is not None and math.isfinite(existing.value):
            measured_value = float(existing.value)
        metrics = {
            "psnr": MetricRecord(
                name="psnr",
                value=measured_value,
                unit="dB",
                split="eval",
                metadata={"measured": measured_value is not None, "source": "tiny_nerf_eval_renders"},
            )
        }
        warnings = [] if measured_value is not None else ["eval PSNR was not measured"]
        return EvaluationReport(
            job_id=job.job_id,
            method="tiny_nerf",
            metrics=metrics,
            renders=_render_artifacts(Path(job.output_dir).expanduser().resolve()),
            warnings=warnings,
        )

    def export(self, job: JobSpec, result: ResultManifest, output_dir: Path) -> list[Artifact]:
        target_dir = Path(output_dir).expanduser().resolve()
        return _render_artifacts(target_dir)


register_method("tiny_nerf", TinyNeRFMethod)

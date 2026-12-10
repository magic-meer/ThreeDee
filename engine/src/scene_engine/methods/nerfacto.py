"""Nerfstudio Nerfacto reconstruction adapter."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scene_engine.contracts import Artifact, EvaluationReport, JobSpec, MetricRecord, ResultManifest, ValidationReport
from scene_engine.contracts.result import TrainingSummary
from scene_engine.evaluation.gpu_monitor import GpuMemorySampler
from scene_engine.hardware import DoctorReport, inspect_environment
from scene_engine.methods.base import (
    PENDING_GPU_VALIDATION,
    MethodCallbacks,
    ProgressEvent,
    register_method,
)
from scene_engine.methods.tiny_nerf_adapter import _progress

PERCENT_RE = re.compile(r"(?P<percent>\d+(?:\.\d+)?)\s*%")
STEP_RE = re.compile(r"\b(?P<step>\d+)\s*/\s*(?P<total>\d+)\b")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _message(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def parse_progress(line: str, *, stage: str = "train", timestamp: datetime | None = None) -> ProgressEvent:
    """Convert a Nerfstudio output line to progress; indeterminate when no percentage/step count exists."""
    percent_match = PERCENT_RE.search(line)
    step_match = STEP_RE.search(line)
    step: int | None = None
    total_steps: int | None = None
    indeterminate = True
    if percent_match:
        percent = float(percent_match.group("percent"))
        step = max(0, min(100, round(percent)))
        total_steps = 100
        indeterminate = False
    elif step_match:
        step = int(step_match.group("step"))
        total_steps = int(step_match.group("total"))
        indeterminate = total_steps <= 0
    return ProgressEvent(
        stage=stage,
        message=line.strip() or "Nerfstudio output",
        step=step,
        total_steps=total_steps,
        indeterminate=indeterminate,
        timestamp=timestamp or _now(),
    )


def has_local_cuda_gpu(env: DoctorReport) -> bool:
    """Return true only when NVIDIA + CUDA + hardware readiness were actually detected."""
    return (
        bool(env.gpus)
        and bool(env.torch_cuda.get("cuda_available"))
        and env.recommended_profile == "local_gpu"
        and env.gpu_validation_status == "ready"
    )


def _external_config(job: JobSpec):
    from scene_engine.runtime.external import external_engine_config_from_env, external_engine_config_from_job

    if job.device_policy != "external_engine":
        return None
    return external_engine_config_from_env() or external_engine_config_from_job(job)


def _missing_tools(env: DoctorReport, names: list[str]) -> list[str]:
    return [name for name in names if not env.tools.get(name, None) or not env.tools[name].available]


def _pending_validation(job: JobSpec, message: str, details: dict[str, object] | None = None) -> ValidationReport:
    return ValidationReport(
        valid=False,
        dataset_path=str(Path(job.dataset_path).expanduser()),
        source_type="prepared_dataset",
        errors=[f"{PENDING_GPU_VALIDATION}: {message}"],
        warnings=[PENDING_GPU_VALIDATION],
        details={"gpu_validation_status": PENDING_GPU_VALIDATION, **(details or {})},
    )


def _failed_result(job: JobSpec, started_at: datetime, message: str, *, code: str = "TRAINING_FAILED", pending: bool = False) -> ResultManifest:
    return ResultManifest(
        job_id=job.job_id,
        method=job.method,
        status=PENDING_GPU_VALIDATION if pending else "failed",
        is_mock=False,
        started_at=started_at,
        finished_at=_now(),
        failure={
            "code": code,
            "message": message or code,
            "details": {"error_type": code},
        },
    )


def _artifact(kind: str, relative_path: str, output_dir: Path, *, mime_type: str | None = None, metadata: dict[str, Any] | None = None) -> Artifact:
    path = output_dir / relative_path
    return Artifact(
        kind=kind,  # type: ignore[arg-type]
        relative_path=relative_path,
        mime_type=mime_type,
        size_bytes=path.stat().st_size if path.is_file() else None,
        metadata=metadata or {},
    )


def _relative(path: Path, output_dir: Path) -> str:
    return path.resolve().relative_to(output_dir.resolve()).as_posix()


def _find_one(output_dir: Path, pattern: str) -> Path | None:
    matches = sorted(output_dir.rglob(pattern), key=lambda item: str(item))
    return matches[0] if matches else None


def _find_config(output_dir: Path) -> Path | None:
    return _find_one(output_dir, "config.yml") or _find_one(output_dir, "config.yaml")


def _find_checkpoint(output_dir: Path) -> Path | None:
    return _find_one(output_dir, "*.ckpt") or _find_one(output_dir, "*.pt") or _find_one(output_dir, "*.pth")


def _metric_records(metrics: dict[str, float]) -> dict[str, MetricRecord]:
    return {
        name: MetricRecord(name=name, value=value, unit="score" if name != "psnr" else "dB", split="eval", metadata={"measured": True})
        for name, value in metrics.items()
        if math.isfinite(value)
    }


def _extract_metrics(payload: object) -> dict[str, float]:
    wanted = {"psnr", "ssim", "lpips", "average_psnr", "average_ssim", "average_lpips"}
    found: dict[str, float] = {}

    def visit(value: object, key: str | None = None) -> None:
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                visit(child_value, str(child_key))
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif key and key.lower() in wanted and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
            normalized = key.lower().removeprefix("average_")
            found[normalized] = float(value)

    visit(payload)
    return found


def _load_eval_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    try:
        return _extract_metrics(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _cuda_device(job: JobSpec, env: DoctorReport) -> int | None:
    config = dict(job.config or {})
    value = config.get("cuda_device")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"cuda_device must be an integer physical GPU index >= 0; got {value!r}")
    if value < 0:
        raise ValueError(f"cuda_device must be >= 0; got {value!r}")
    detected_count = len(env.gpus)
    if value >= detected_count:
        raise ValueError(
            f"cuda_device={value} out of range; detected count={detected_count}; valid physical GPU indices="
            + (f"0..{detected_count - 1}" if detected_count else "none")
        )
    return value


def _cuda_device_env(job: JobSpec) -> dict[str, str] | None:
    value = dict(job.config or {}).get("cuda_device")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"cuda_device must be an integer physical GPU index >= 0; got {value!r}")
    if value < 0:
        raise ValueError(f"cuda_device must be >= 0; got {value!r}")
    return {"CUDA_VISIBLE_DEVICES": str(value)}


def _run_process(
    command: list[str],
    callbacks: MethodCallbacks,
    *,
    stage: str,
    timeout: int = 3600,
    env: dict[str, str] | None = None,
) -> tuple[bool, str]:
    if shutil.which(command[0]) is None:
        return False, f"Required external tool {command[0]!r} was not found on PATH. Install it or configure external_engine."
    callbacks.on_log("$ " + " ".join(command))
    try:
        result = subprocess.run(
            command,
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, **(env or {})},
        )
    except FileNotFoundError:
        return False, f"Required external tool {command[0]!r} was not found on PATH. Install it or configure external_engine."
    except subprocess.TimeoutExpired:
        return False, f"{command[0]} timed out after {timeout} seconds."
    except OSError as exc:
        return False, f"Failed to execute {command[0]!r}: {_message(exc)}"

    output = "\n".join(part for part in (result.stdout or "", result.stderr or "") if part)
    for line in output.splitlines():
        callbacks.on_log(line)
        callbacks.on_progress(parse_progress(line, stage=stage))
    if result.returncode != 0:
        return False, output.strip() or f"{command[0]} exited with code {result.returncode}"
    return True, output


class NerfactoMethod:
    """Strictly GPU-gated Nerfstudio Nerfacto adapter; never falls back to CPU."""

    name = "nerfacto"
    train_method = "nerfacto"
    is_mock = False
    requires_export_tool = False

    def validate(self, job: JobSpec, env: DoctorReport) -> ValidationReport:
        dataset_path = Path(job.dataset_path).expanduser().resolve()
        if not dataset_path.is_dir():
            return ValidationReport(valid=False, dataset_path=str(dataset_path), source_type="prepared_dataset", errors=[f"Dataset directory not found: {dataset_path}"])

        external = _external_config(job)
        local_gpu = has_local_cuda_gpu(env)
        if job.device_policy == "external_engine":
            if external is None:
                return _pending_validation(job, "external_engine was selected but no external target is configured.")
        elif not local_gpu:
            if external is None:
                return _pending_validation(
                    job,
                    "no local NVIDIA CUDA GPU or configured external_engine; full training requires GPU. "
                    f"device_policy={job.device_policy}; recommended_profile={env.recommended_profile}; "
                    f"gpu_validation_status={env.gpu_validation_status}; cuda_available={env.torch_cuda.get('cuda_available')}. "
                    "Use a local_gpu host or external_engine target; no silent CPU fallback.",
                )
        if external is not None:
            return ValidationReport(valid=True, dataset_path=str(dataset_path), source_type="prepared_dataset", has_poses=True)

        missing = _missing_tools(env, ["ns-train", "ns-eval"])
        if self.requires_export_tool:
            missing.extend(_missing_tools(env, ["ns-export"]))
        if missing:
            return _pending_validation(job, f"required Nerfstudio CLI tools are missing: {', '.join(sorted(set(missing)))}. Install Nerfstudio.", {"missing_tools": sorted(set(missing))})
        return ValidationReport(valid=True, dataset_path=str(dataset_path), source_type="prepared_dataset", has_poses=True)

    def build_train_command(self, job: JobSpec) -> list[str]:
        """Build a Nerfstudio argv list for subprocess(shell=False); no shell string is produced."""
        output_dir = Path(job.output_dir).expanduser().resolve()
        dataset_path = Path(job.dataset_path).expanduser().resolve()
        command = [
            "ns-train",
            self.train_method,
            "--data",
            str(dataset_path),
            "--output-dir",
            str(output_dir),
        ]
        config = dict(job.config or {})
        max_iterations = config.get("max_num_iterations", config.get("num_iters", config.get("num_iterations")))
        if max_iterations is not None:
            command.extend(["--max-num-iterations", str(int(max_iterations))])
        extra_args = config.get("extra_args", [])
        if isinstance(extra_args, list) and all(isinstance(arg, str) for arg in extra_args):
            command.extend(extra_args)
        return command

    def train(self, job: JobSpec, callbacks: MethodCallbacks) -> ResultManifest:
        started_at = _now()
        output_dir = Path(job.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        if _external_config(job) is not None:
            from scene_engine.runtime.external import run_external_job

            _progress(callbacks, stage="train", message=f"Dispatching {self.name} to configured external_engine", indeterminate=True)
            return run_external_job(job, _external_config(job))

        env = inspect_environment()
        cuda_device = _cuda_device(job, env)
        if not has_local_cuda_gpu(env):
            message = f"{PENDING_GPU_VALIDATION}: no local NVIDIA CUDA GPU or configured external_engine; refusing {self.name} CPU fallback."
            callbacks.on_log(message)
            return _failed_result(job, started_at, message, code=PENDING_GPU_VALIDATION, pending=True)

        process_env = _cuda_device_env(job)

        _progress(callbacks, stage="train", message=f"Starting {self.name}", indeterminate=True)
        command = self.build_train_command(job)
        sampler: GpuMemorySampler | None = None
        try:
            sampler = GpuMemorySampler()
            sampler.start()
        except Exception:
            sampler = None
        try:
            ok, output = _run_process(command, callbacks, stage="train", env=process_env)
        finally:
            peaks: dict[int, int] = {}
            if sampler is not None:
                try:
                    sampled = sampler.stop()
                    if isinstance(sampled, dict):
                        peaks = sampled
                except Exception:
                    peaks = {}

        peak_gpu_memory_bytes: int | None = None
        if peaks:
            if cuda_device is not None and cuda_device in peaks:
                peak_gpu_memory_bytes = peaks[cuda_device]
            else:
                peak_gpu_memory_bytes = max(peaks.values())

        if not ok:
            message = output or f"{self.name} training failed"
            pending = PENDING_GPU_VALIDATION in message
            return _failed_result(job, started_at, message, code=PENDING_GPU_VALIDATION if pending else "TRAINING_FAILED", pending=pending)

        finished_at = _now()
        config_path = _find_config(output_dir)
        checkpoint_path = _find_checkpoint(output_dir)
        artifacts: list[Artifact] = []
        if checkpoint_path is not None:
            artifacts.append(_artifact("checkpoint", _relative(checkpoint_path, output_dir), output_dir, mime_type="application/octet-stream"))
        if config_path is not None:
            artifacts.append(_artifact("config", _relative(config_path, output_dir), output_dir, mime_type="text/yaml"))
        checkpoint_relative = _relative(checkpoint_path, output_dir) if checkpoint_path is not None else None
        return ResultManifest(
            job_id=job.job_id,
            method=job.method,
            status="completed",
            is_mock=False,
            started_at=started_at,
            finished_at=finished_at,
            artifacts=artifacts,
            training_summary=TrainingSummary(
                started_at=started_at,
                finished_at=finished_at,
                duration_seconds=(finished_at - started_at).total_seconds(),
                checkpoint_path=checkpoint_relative,
                extra={
                    "trainer": "nerfstudio",
                    "method": self.train_method,
                    "shell": False,
                    "physical_gpu_index": cuda_device,
                    "visible_device_index": 0 if cuda_device is not None else None,
                    "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
                    "peak_gpu_memory_bytes_note": "Per-GPU aggregate memory (may include other processes); sampled max can miss short spikes.",
                },
            ),
            warnings=[] if checkpoint_path is not None else ["No checkpoint artifact was found after successful Nerfstudio exit; checkpoint_path remains unmeasured."],
        )

    def evaluate(self, job: JobSpec, result: ResultManifest) -> EvaluationReport:
        if result.evaluation_report is not None:
            return result.evaluation_report
        if result.metrics:
            metrics = {
                name: MetricRecord(name=name, value=record.value, unit=record.unit, split="eval", metadata=record.metadata)
                for name, record in result.metrics.items()
            }
            warnings = [] if any(record.value is not None for record in metrics.values()) else ["No measured eval metrics were produced."]
            return EvaluationReport(job_id=job.job_id, method=job.method, metrics=metrics, warnings=warnings)
        return self._evaluate_local(job, result, _NoopCallbacks())

    def _evaluate_local(self, job: JobSpec, result: ResultManifest, callbacks: MethodCallbacks | None = None) -> EvaluationReport:
        output_dir = Path(job.output_dir).expanduser().resolve()
        metrics: dict[str, MetricRecord] = {}
        warnings: list[str] = []
        config_path = _find_config(output_dir)
        if config_path is None:
            warnings.append("No Nerfstudio config.yml found; ns-eval was not run; metrics remain unmeasured.")
        else:
            eval_output = output_dir / "eval" / "eval_metrics.json"
            eval_output.parent.mkdir(parents=True, exist_ok=True)
            command = ["ns-eval", "--load-config", str(config_path), "--output-path", str(eval_output)]
            if callbacks is None:
                callbacks = _NoopCallbacks()
            ok, output = _run_process(command, callbacks, stage="eval", env=_cuda_device_env(job))
            if not ok:
                warnings.append(f"ns-eval failed; metrics remain unmeasured: {output.strip()}")
            else:
                measured = _load_eval_metrics(eval_output)
                metrics = _metric_records(measured)
                if not metrics:
                    warnings.append("ns-eval produced no finite measured PSNR/SSIM/LPIPS metrics.")
        metric_map = dict(metrics)
        if "psnr" not in metric_map:
            metric_map["psnr"] = MetricRecord(name="psnr", value=None, unit="dB", split="eval", metadata={"measured": False})
        return EvaluationReport(job_id=job.job_id, method=job.method, metrics=metric_map, warnings=warnings)

    def export(self, job: JobSpec, result: ResultManifest, output_dir: Path) -> list[Artifact]:
        return []


class _NoopCallbacks:
    def on_progress(self, event: ProgressEvent) -> None:
        return None

    def on_log(self, line: str) -> None:
        return None


def has_local_cuda_gpu_from_env() -> bool:
    from scene_engine.hardware import inspect_environment

    return has_local_cuda_gpu(inspect_environment())


def _register() -> None:
    register_method("nerfacto", NerfactoMethod)


_register()

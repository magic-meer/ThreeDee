"""Reconstruction method contract, registry, and job orchestration."""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from scene_engine.contracts import (
    Artifact,
    EvaluationReport,
    FailureInfo,
    JobSpec,
    ResultManifest,
    ValidationReport,
    atomic_write_json,
)
from scene_engine.hardware import DoctorReport
from scene_engine.hardware import inspect_environment

PENDING_GPU_VALIDATION = "PENDING_GPU_VALIDATION"


@dataclass(frozen=True)
class ProgressEvent:
    """Progress update emitted by a reconstruction method."""

    stage: str
    message: str
    step: int | None
    total_steps: int | None
    indeterminate: bool
    timestamp: datetime


class MethodCallbacks(Protocol):
    """Callbacks a reconstruction method may emit progress and logs through."""

    def on_progress(self, event: ProgressEvent) -> None: ...

    def on_log(self, line: str) -> None: ...


class ReconstructionMethod(Protocol):
    """Common adapter interface implemented by every reconstruction method."""

    name: str

    def validate(self, job: JobSpec, env: DoctorReport) -> ValidationReport: ...

    def train(self, job: JobSpec, callbacks: MethodCallbacks) -> ResultManifest: ...

    def evaluate(self, job: JobSpec, result: ResultManifest) -> EvaluationReport: ...

    def export(self, job: JobSpec, result: ResultManifest, output_dir: Path) -> list[Artifact]: ...


_METHOD_REGISTRY: dict[str, type[ReconstructionMethod]] = {}


def register_method(name: str, cls: type[ReconstructionMethod]) -> None:
    """Register a reconstruction method class under a normalized name."""
    _METHOD_REGISTRY[name.replace("-", "_")] = cls


def get_method(name: str) -> ReconstructionMethod:
    """Instantiate a registered reconstruction method by name."""
    key = name.replace("-", "_")
    if key == "tiny_nerf" and key not in _METHOD_REGISTRY:
        from scene_engine.methods.tiny_nerf_adapter import TinyNeRFMethod

        register_method("tiny_nerf", TinyNeRFMethod)
    if key == "nerfacto" and key not in _METHOD_REGISTRY:
        from scene_engine.methods.nerfacto import NerfactoMethod

        register_method("nerfacto", NerfactoMethod)
    if key == "splatfacto" and key not in _METHOD_REGISTRY:
        from scene_engine.methods.splatfacto import SplatfactoMethod

        register_method("splatfacto", SplatfactoMethod)
    try:
        method_cls = _METHOD_REGISTRY[key]
    except KeyError:
        raise ValueError(f"Unknown reconstruction method: {name!r}") from None
    return method_cls()


class _NoopCallbacks:
    def on_progress(self, event: ProgressEvent) -> None:
        return None

    def on_log(self, line: str) -> None:
        return None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _indicates_pending_gpu_validation(value: object) -> bool:
    if isinstance(value, str):
        return PENDING_GPU_VALIDATION in value
    if isinstance(value, dict):
        return any(
            _indicates_pending_gpu_validation(key) or _indicates_pending_gpu_validation(val)
            for key, val in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_indicates_pending_gpu_validation(item) for item in value)
    return False


def _failed_result(
    job: JobSpec,
    started_at: datetime,
    *,
    code: str,
    message: str,
    details: dict[str, object] | None = None,
    pending_gpu_validation: bool = False,
    traceback_text: str | None = None,
    warnings: list[str] | None = None,
) -> ResultManifest:
    return ResultManifest(
        job_id=job.job_id,
        method=job.method,
        status=PENDING_GPU_VALIDATION if pending_gpu_validation else "failed",
        is_mock=job.method == "mock",
        started_at=started_at,
        finished_at=_now(),
        warnings=list(warnings or []),
        failure=FailureInfo(
            code=PENDING_GPU_VALIDATION if pending_gpu_validation else code,
            message=message or code,
            details=dict(details or {}),
            traceback=traceback_text,
        ),
    )


def run_job(job: JobSpec, callbacks: MethodCallbacks | None = None) -> ResultManifest:
    """Run a reconstruction job, always persisting job and result manifests atomically."""
    output_dir = Path(job.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    job_path = output_dir / "job.json"
    result_path = output_dir / "result_manifest.json"
    started_at = _now()

    try:
        atomic_write_json(job_path, job)
        method = get_method(job.method)
        env = inspect_environment()
        validation = method.validate(job, env)

        if not validation.valid:
            pending = _indicates_pending_gpu_validation(validation.errors) or _indicates_pending_gpu_validation(
                validation.details
            )
            message = "; ".join(validation.errors) or "Validation failed"
            if not message.strip():
                message = "Validation failed"
            result = _failed_result(
                job,
                started_at,
                code="VALIDATION_FAILED",
                message=message,
                details={"errors": list(validation.errors), "details": validation.details},
                pending_gpu_validation=pending,
                warnings=list(validation.warnings),
            )
        else:
            validation_warnings = list(validation.warnings)
            result = method.train(job, callbacks or _NoopCallbacks())
            if result.status == "completed":
                evaluation = method.evaluate(job, result)
                exported_artifacts = method.export(job, result, output_dir)

                result.artifacts = [*result.artifacts, *exported_artifacts]
                result.evaluation_report = evaluation
                result.metrics = {**result.metrics, **evaluation.metrics}
                result.warnings = list(dict.fromkeys([*validation_warnings, *result.warnings, *evaluation.warnings]))
            else:
                result.warnings = list(dict.fromkeys([*validation_warnings, *result.warnings]))
            if result.is_mock is False and job.method == "mock":
                result.is_mock = True
            if result.started_at is None:
                result.started_at = started_at
            if result.finished_at is None:
                result.finished_at = _now()
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        exception_details = getattr(exc, "details", None)
        pending = _indicates_pending_gpu_validation(message) or _indicates_pending_gpu_validation(exception_details)
        failure_details: dict[str, object] = {"error_type": type(exc).__name__}
        if exception_details is not None:
            failure_details["exception_details"] = exception_details
        result = _failed_result(
            job,
            started_at,
            code=type(exc).__name__,
            message=message,
            details=failure_details,
            pending_gpu_validation=pending,
            traceback_text=traceback.format_exc(),
        )

    atomic_write_json(result_path, result)
    return result

"""Versioned reconstruction result, evaluation, and failure contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from scene_engine.contracts.io import validate_safe_path
from scene_engine.contracts.job import SCHEMA_VERSION, MethodName
from scene_engine.hardware import DoctorReport, GpuInfo

ResultStatus = Literal["completed", "failed", "cancelled", "PENDING_GPU_VALIDATION"]
ArtifactKind = Literal[
    "checkpoint",
    "render",
    "point_cloud",
    "gaussian_ply",
    "config",
    "report",
    "log",
    "mesh",
    "other",
]


class Artifact(BaseModel):
    """Output file produced by a reconstruction or evaluation run."""

    kind: ArtifactKind
    relative_path: str = Field(min_length=1)
    mime_type: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("relative_path")
    @classmethod
    def _reject_path_traversal(cls, value: str) -> str:
        return validate_safe_path(value, allow_absolute=False)


class MetricRecord(BaseModel):
    """Measured quantitative metric; unmeasured metrics must remain None."""

    name: str = Field(min_length=1)
    value: float | None = Field(default=None, allow_inf_nan=False)
    unit: str | None = None
    split: str = "eval"
    metadata: dict[str, Any] = Field(default_factory=dict)


class FailureInfo(BaseModel):
    """Structured error information recorded when a run fails or is blocked."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    details: dict[str, Any] = Field(default_factory=dict)
    traceback: str | None = None
    retryable: bool = False


class HardwareInfo(BaseModel):
    """Runtime hardware snapshot captured alongside a reconstruction run."""

    os: str | None = None
    arch: str | None = None
    python_version: str | None = None
    cpu_cores: int | None = Field(default=None, ge=1)
    ram_bytes: int | None = Field(default=None, ge=0)
    gpus: list[GpuInfo] = Field(default_factory=list)
    device: str | None = None
    recommended_profile: Literal["local_gpu", "cpu_development"] | None = None
    gpu_validation_status: Literal["ready", "PENDING_GPU_VALIDATION"] | None = None

    @classmethod
    def from_doctor_report(
        cls,
        report: DoctorReport,
        device: str | None = None,
    ) -> HardwareInfo:
        """Build a HardwareInfo record from a preflight DoctorReport."""
        return cls(
            os=report.os,
            arch=report.arch,
            python_version=report.python_version,
            cpu_cores=report.cpu_cores,
            ram_bytes=report.ram_bytes,
            gpus=list(report.gpus),
            device=device,
            recommended_profile=report.recommended_profile,
            gpu_validation_status=report.gpu_validation_status,
        )


class TrainingSummary(BaseModel):
    """Execution summary for the training stage of a run."""

    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_seconds: float | None = Field(default=None, ge=0.0)
    total_steps: int | None = Field(default=None, ge=0)
    completed_steps: int | None = Field(default=None, ge=0)
    final_loss: float | None = Field(default=None, allow_inf_nan=False)
    checkpoint_path: str | None = None
    peak_gpu_memory_bytes: int | None = Field(default=None, ge=0)
    peak_ram_bytes: int | None = Field(default=None, ge=0)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("checkpoint_path")
    @classmethod
    def _reject_path_traversal(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_path(value)


class EvaluationReport(BaseModel):
    """Standalone evaluation output for a completed reconstruction run."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    job_id: str = Field(min_length=1)
    method: MethodName
    split: str = "eval"
    duration_seconds: float | None = Field(default=None, ge=0.0)
    metrics: dict[str, MetricRecord] = Field(default_factory=dict)
    renders: list[Artifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ResultManifest(BaseModel):
    """Versioned engine output manifest written even when a run fails."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    job_id: str = Field(min_length=1)
    method: MethodName
    status: ResultStatus
    is_mock: bool = False
    started_at: datetime | None = None
    finished_at: datetime | None = None
    input_manifest: str | None = None
    software_versions: dict[str, str | None] = Field(default_factory=dict)
    hardware_info: HardwareInfo | None = None
    training_summary: TrainingSummary | None = None
    evaluation_report: EvaluationReport | None = None
    metrics: dict[str, MetricRecord] = Field(default_factory=dict)
    artifacts: list[Artifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    failure: FailureInfo | None = None

    @field_validator("input_manifest")
    @classmethod
    def _reject_input_manifest_traversal(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_path(value)

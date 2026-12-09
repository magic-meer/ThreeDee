"""Versioned engine JSON contracts, atomic I/O, and JSON Schema export."""

from __future__ import annotations

from pathlib import Path

from scene_engine.contracts.dataset import (
    ColmapSummary,
    DatasetManifest,
    FrameSelectionStats,
    ImageEntry,
    ValidationReport,
)
from scene_engine.contracts.io import atomic_write_json, validate_safe_path
from scene_engine.contracts.job import SCHEMA_VERSION, DevicePolicy, JobSpec, MethodName
from scene_engine.contracts.result import (
    Artifact,
    ArtifactKind,
    EvaluationReport,
    FailureInfo,
    HardwareInfo,
    MetricRecord,
    ResultManifest,
    ResultStatus,
    TrainingSummary,
)

_SCHEMA_EXPORTS: tuple[tuple[str, type[JobSpec | DatasetManifest | ResultManifest]], ...] = (
    ("job.schema.json", JobSpec),
    ("dataset_manifest.schema.json", DatasetManifest),
    ("result_manifest.schema.json", ResultManifest),
)


def export_json_schemas(output_dir: Path) -> list[Path]:
    """Export Pydantic v2 JSON schemas for core engine contracts into output_dir."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, model_cls in _SCHEMA_EXPORTS:
        schema_path = target_dir / filename
        atomic_write_json(schema_path, model_cls.model_json_schema())
        written.append(schema_path)
    return written


__all__ = [
    "Artifact",
    "ArtifactKind",
    "ColmapSummary",
    "DatasetManifest",
    "DevicePolicy",
    "EvaluationReport",
    "FailureInfo",
    "FrameSelectionStats",
    "HardwareInfo",
    "ImageEntry",
    "JobSpec",
    "MethodName",
    "MetricRecord",
    "ResultManifest",
    "ResultStatus",
    "SCHEMA_VERSION",
    "TrainingSummary",
    "ValidationReport",
    "atomic_write_json",
    "export_json_schemas",
    "validate_safe_path",
]

"""Experiment summaries with null-preserving metrics and explicit mock status."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from scene_engine.contracts import Artifact, EvaluationReport, MetricRecord, ResultManifest, atomic_write_json

METRIC_NAMES = ("psnr", "ssim", "lpips")

SUMMARY_COLUMNS = [
    "job_id",
    "method",
    "status",
    "is_mock",
    "psnr",
    "ssim",
    "lpips",
    "duration_seconds",
    "training_duration_seconds",
    "evaluation_duration_seconds",
    "peak_gpu_memory_bytes",
    "peak_ram_bytes",
    "artifact_disk_bytes",
    "artifact_size_bytes",
    "num_artifacts",
    "num_renders",
    "checkpoint_path",
    "final_loss",
    "warnings",
    "failure_code",
    "failure_message",
    "started_at",
    "finished_at",
    "evaluated_at",
]


def _metric_value(manifest: ResultManifest, name: str) -> float | None:
    record = manifest.metrics.get(name)
    if record is None and manifest.evaluation_report is not None:
        record = manifest.evaluation_report.metrics.get(name)
    if record is None or record.value is None:
        return None
    return float(record.value)


def _json_time(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _artifact_disk_bytes(artifacts: list[Artifact]) -> int | None:
    sizes = [artifact.size_bytes for artifact in artifacts if artifact.size_bytes is not None]
    return sum(sizes) if sizes else None


def _summary_row(manifest: ResultManifest) -> dict[str, Any]:
    training = manifest.training_summary
    evaluation = manifest.evaluation_report
    render_count = sum(1 for artifact in manifest.artifacts if artifact.kind == "render")
    if evaluation is not None:
        render_count = max(render_count, len(evaluation.renders))
    return {
        "job_id": manifest.job_id,
        "method": manifest.method,
        "status": manifest.status,
        "is_mock": bool(manifest.is_mock),
        "psnr": _metric_value(manifest, "psnr"),
        "ssim": _metric_value(manifest, "ssim"),
        "lpips": _metric_value(manifest, "lpips"),
        "duration_seconds": evaluation.duration_seconds if evaluation and evaluation.duration_seconds is not None else None,
        "training_duration_seconds": training.duration_seconds if training else None,
        "evaluation_duration_seconds": evaluation.duration_seconds if evaluation else None,
        "peak_gpu_memory_bytes": training.peak_gpu_memory_bytes if training else None,
        "peak_ram_bytes": training.peak_ram_bytes if training else None,
        "artifact_disk_bytes": _artifact_disk_bytes(manifest.artifacts),
        "artifact_size_bytes": _artifact_disk_bytes(manifest.artifacts),
        "num_artifacts": len(manifest.artifacts),
        "num_renders": render_count,
        "checkpoint_path": training.checkpoint_path if training else None,
        "final_loss": training.final_loss if training else None,
        "warnings": json.dumps(list(dict.fromkeys([*manifest.warnings, *(evaluation.warnings if evaluation else [])])), allow_nan=False),
        "failure_code": manifest.failure.code if manifest.failure else None,
        "failure_message": manifest.failure.message if manifest.failure else None,
        "started_at": _json_time(manifest.started_at),
        "finished_at": _json_time(manifest.finished_at),
        "evaluated_at": _json_time(evaluation.evaluated_at if evaluation else None),
    }


def _atomic_write_csv(target: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def summarize_experiment_manifests(manifests: list[ResultManifest], json_out: Path, csv_out: Path) -> None:
    """Write JSON + CSV experiment summary preserving unmeasured nulls and is_mock."""
    rows = [_summary_row(manifest) for manifest in manifests]
    atomic_write_json(Path(json_out), rows)
    _atomic_write_csv(Path(csv_out), rows, SUMMARY_COLUMNS)


def _unmeasured_metric(name: str, unit: str | None = None) -> MetricRecord:
    return MetricRecord(name=name, value=None, unit=unit, split="eval", metadata={"measured": False})


def evaluation_report_from_result(result: ResultManifest) -> EvaluationReport:
    """Return an evaluation report without inventing unmeasured metrics."""
    if result.evaluation_report is not None:
        return result.evaluation_report
    metrics: dict[str, MetricRecord] = {}
    psnr_record = result.metrics.get("psnr")
    metrics["psnr"] = psnr_record if psnr_record is not None else _unmeasured_metric("psnr", "dB")
    metrics["ssim"] = result.metrics.get("ssim") or _unmeasured_metric("ssim")
    metrics["lpips"] = result.metrics.get("lpips") or _unmeasured_metric("lpips")
    renders = [artifact for artifact in result.artifacts if artifact.kind == "render"]
    warnings = list(result.warnings)
    for name, record in metrics.items():
        if record.value is None:
            warnings.append(f"{name} was not measured; value remains null.")
    if result.status != "completed":
        warnings.append(f"Run status={result.status}; evaluation output contains only measured fields, no fabricated results.")
    return EvaluationReport(
        job_id=result.job_id,
        method=result.method,
        metrics=metrics,
        renders=renders,
        warnings=list(dict.fromkeys(warnings)),
    )

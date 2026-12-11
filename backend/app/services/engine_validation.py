"""Invoke the isolated scene-engine dataset validator over its JSON CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.engine import EngineNotFoundError, resolve_engine_command
from backend.app.core.logging import get_logger
from backend.app.services.datasets import DatasetError

logger = get_logger(__name__)

_VALIDATION_TIMEOUT_SECONDS = 300
_REPORT_FIELDS = (
    "valid",
    "source_type",
    "image_count",
    "uniform_width",
    "uniform_height",
    "has_poses",
    "errors",
    "warnings",
)


def _engine_error(message: str, *, details: list[Any] | None = None) -> DatasetError:
    return DatasetError(
        message,
        status_code=503,
        code="engine_unavailable",
        details=details,
    )


def _parse_report(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


def _redact_dataset_path(value: str, dataset_dir: Path) -> str:
    prefix = str(dataset_dir)
    for separator in ("\\", "/"):
        value = value.replace(prefix + separator, "")
    return value.replace(prefix, ".")


def _sanitize_report(payload: dict[str, Any], dataset_dir: Path) -> dict[str, Any]:
    if "valid" not in payload:
        raise _engine_error("Engine validation returned an incomplete report.")
    report = {field: payload.get(field) for field in _REPORT_FIELDS if field in payload}
    report["valid"] = bool(payload["valid"])
    report.setdefault("source_type", "unknown")
    report.setdefault("image_count", 0)
    report.setdefault("has_poses", False)
    report.setdefault("errors", [])
    report.setdefault("warnings", [])
    for field in ("errors", "warnings"):
        report[field] = [
            _redact_dataset_path(item, dataset_dir) if isinstance(item, str) else item
            for item in report[field]
        ]
    return report


def validate_dataset_with_engine(
    dataset_dir: Path, settings: Settings
) -> dict[str, Any]:
    """Run `scene-engine validate-dataset --json` and return a sanitized report."""
    try:
        command = resolve_engine_command(settings)
    except EngineNotFoundError as exc:
        raise _engine_error(str(exc)) from exc

    argv = command.with_arguments(
        "validate-dataset", "--data", str(dataset_dir), "--json"
    )
    logger.info("Validating dataset with engine source=%s", command.source)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=_VALIDATION_TIMEOUT_SECONDS,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise _engine_error(
            "Engine dataset validation timed out.",
            details=[{"timeout_seconds": _VALIDATION_TIMEOUT_SECONDS}],
        ) from exc
    except OSError as exc:
        raise _engine_error(
            "Engine dataset validation could not be started.",
            details=[{"reason": str(exc)}],
        ) from exc

    report = _parse_report(completed.stdout)
    if report is None:
        stderr = completed.stderr.strip()[-2000:]
        raise _engine_error(
            "Engine dataset validation failed.",
            details=[
                {
                    "exit_code": completed.returncode,
                    "stderr": stderr or None,
                }
            ],
        )
    return _sanitize_report(report, dataset_dir)

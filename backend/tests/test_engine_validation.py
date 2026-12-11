"""Tests for the engine CLI validation adapter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.core.engine import EngineCommand
from backend.app.services.datasets import DatasetError
from backend.app.services.engine_validation import validate_dataset_with_engine


def test_validation_invokes_engine_without_shell_and_hides_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen["argv"] = argv
        seen.update(kwargs)
        return subprocess.CompletedProcess(
            argv,
            1,
            stdout=json.dumps(
                {
                    "valid": False,
                    "source_type": "images",
                    "dataset_path": "C:\\private\\dataset",
                    "image_count": 3,
                    "errors": [f"Invalid or corrupted image: {tmp_path / 'bad.png'}"],
                    "warnings": [],
                    "has_poses": False,
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(
        "backend.app.services.engine_validation.resolve_engine_command",
        lambda settings: EngineCommand(("scene-engine",), "test"),
    )
    monkeypatch.setattr("backend.app.services.engine_validation.subprocess.run", fake_run)

    report = validate_dataset_with_engine(tmp_path, Settings(storage_root=tmp_path / "storage"))

    assert report["valid"] is False
    assert report["image_count"] == 3
    assert "dataset_path" not in report
    assert report["errors"] == ["Invalid or corrupted image: bad.png"]
    assert seen["argv"] == [
        "scene-engine",
        "validate-dataset",
        "--data",
        str(tmp_path),
        "--json",
    ]
    assert seen["shell"] is False
    assert seen["check"] is False


def test_validation_rejects_missing_engine_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "backend.app.services.engine_validation.resolve_engine_command",
        lambda settings: EngineCommand(("scene-engine",), "test"),
    )
    monkeypatch.setattr(
        "backend.app.services.engine_validation.subprocess.run",
        lambda argv, **kwargs: subprocess.CompletedProcess(
            argv, 2, stdout="", stderr="engine crashed"
        ),
    )

    with pytest.raises(DatasetError) as exc_info:
        validate_dataset_with_engine(tmp_path, Settings(storage_root=tmp_path / "storage"))

    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "engine_unavailable"
    assert exc_info.value.details == [{"exit_code": 2, "stderr": "engine crashed"}]

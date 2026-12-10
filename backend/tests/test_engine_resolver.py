"""Tests for cross-platform engine command resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.core.engine import EngineNotFoundError, resolve_engine_command


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "storage_root": tmp_path / "storage",
        "datasets_root": tmp_path / "datasets",
        "engine_dir": tmp_path / "engine",
        "allow_uv_engine_fallback": False,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_resolves_windows_style_venv_executable(tmp_path: Path) -> None:
    executable = tmp_path / "engine" / ".venv" / "Scripts" / "scene-engine.exe"
    executable.parent.mkdir(parents=True)
    executable.write_text("stub", encoding="utf-8")

    command = resolve_engine_command(make_settings(tmp_path))

    assert command.source == "engine-venv"
    assert Path(command.argv[0]) == executable
    assert command.with_arguments("doctor", "--json")[-2:] == ["doctor", "--json"]


def test_resolves_posix_style_venv_executable(tmp_path: Path) -> None:
    executable = tmp_path / "engine" / ".venv" / "bin" / "scene-engine"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n", encoding="utf-8")

    command = resolve_engine_command(make_settings(tmp_path))

    assert command.source == "engine-venv"
    assert Path(command.argv[0]) == executable


def test_configured_executable_takes_precedence(tmp_path: Path) -> None:
    venv_executable = tmp_path / "engine" / ".venv" / "Scripts" / "scene-engine.exe"
    venv_executable.parent.mkdir(parents=True)
    venv_executable.write_text("stub", encoding="utf-8")
    configured = tmp_path / "custom" / "scene-engine.exe"
    configured.parent.mkdir(parents=True)
    configured.write_text("stub", encoding="utf-8")

    command = resolve_engine_command(
        make_settings(tmp_path, engine_executable=str(configured))
    )

    assert command.source == "configured-executable"
    assert Path(command.argv[0]) == configured.resolve()


def test_missing_configured_executable_raises_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(EngineNotFoundError, match="does not exist"):
        resolve_engine_command(
            make_settings(tmp_path, engine_executable=str(tmp_path / "missing"))
        )


def test_missing_engine_reports_every_tried_path(tmp_path: Path) -> None:
    with pytest.raises(EngineNotFoundError, match="Could not locate"):
        resolve_engine_command(make_settings(tmp_path))


def test_uv_fallback_uses_argument_list_and_optional_python_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "backend.app.core.engine.shutil.which", lambda name: r"C:\tools\uv.exe"
    )

    command = resolve_engine_command(
        make_settings(
            tmp_path,
            allow_uv_engine_fallback=True,
            engine_python="3.11.15",
        )
    )

    assert command.source == "uv-fallback"
    assert command.argv == (
        r"C:\tools\uv.exe",
        "run",
        "--project",
        str((tmp_path / "engine").resolve()),
        "--python",
        "3.11.15",
        "scene-engine",
    )

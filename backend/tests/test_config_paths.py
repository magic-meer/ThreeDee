"""Tests for settings path anchoring and storage traversal protection."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.core.config import Settings, repo_root
from backend.app.core.paths import UnsafePathError, ensure_layout, resolve_storage_path


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "storage_root": tmp_path / "storage",
        "datasets_root": tmp_path / "datasets",
        "engine_dir": tmp_path / "engine",
        "allow_uv_engine_fallback": False,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_relative_defaults_anchor_to_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORAGE_ROOT", "./storage")
    settings = Settings(_env_file=None, engine_dir=Path("./engine"))
    assert settings.storage_root == (repo_root() / "storage").resolve()
    assert settings.engine_dir == (repo_root() / "engine").resolve()


def test_environment_variable_overrides_are_resolved_against_repo_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STORAGE_ROOT", "custom-storage")
    settings = Settings(_env_file=None)
    assert settings.storage_root == (repo_root() / "custom-storage").resolve()


def test_absolute_engine_executable_is_preserved(tmp_path: Path) -> None:
    executable = tmp_path / "bin" / "scene-engine"
    executable.parent.mkdir(parents=True)
    executable.write_text("stub", encoding="utf-8")
    settings = make_settings(tmp_path, engine_executable=str(executable))
    assert Path(settings.engine_executable or "") == executable.resolve()


def test_resolve_storage_path_allows_nested_relative_paths(tmp_path: Path) -> None:
    root = tmp_path / "storage"
    resolved = resolve_storage_path(root, "runs/run-1/renders/0001.png")
    assert resolved == (root / "runs" / "run-1" / "renders" / "0001.png").resolve()


@pytest.mark.parametrize(
    "unsafe",
    [
        "",
        "   ",
        "../escape.txt",
        "..\\escape.txt",
        "a/../../escape.txt",
        "/etc/passwd",
        "\\windows\\system32",
        "C:\\windows\\system32",
        "C:relative-drive",
        "\\\\server\\share\\file.png",
        "nested/ok/../../../escape",
        "bad\x00name",
    ],
)
def test_resolve_storage_path_rejects_unsafe_paths(tmp_path: Path, unsafe: str) -> None:
    with pytest.raises(UnsafePathError):
        resolve_storage_path(tmp_path / "storage", unsafe)


def test_ensure_layout_creates_storage_and_dataset_directories(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    layout = ensure_layout(settings)

    assert set(layout) == {"uploads", "datasets", "runs", "exports", "logs"}
    for path in layout.values():
        assert path.is_dir()
        assert path == settings.storage_root / path.name
    assert settings.datasets_root.is_dir()

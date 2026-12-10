"""Locate and invoke the isolated `scene-engine` CLI across platforms."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from .config import Settings, get_settings


class EngineNotFoundError(RuntimeError):
    """Raised when no usable `scene-engine` executable can be located."""


@dataclass(frozen=True)
class EngineCommand:
    """Resolved command prefix used to invoke the reconstruction engine."""

    argv: tuple[str, ...]
    source: str

    def with_arguments(self, *arguments: str) -> list[str]:
        return [*self.argv, *arguments]


def _venv_executables(engine_dir: Path) -> list[Path]:
    venv = Path(engine_dir) / ".venv"
    return [
        venv / "Scripts" / "scene-engine.exe",
        venv / "Scripts" / "scene-engine",
        venv / "bin" / "scene-engine",
    ]


def resolve_engine_command(settings: Settings | None = None) -> EngineCommand:
    """Resolve how to run the engine without hardcoding machine paths."""
    resolved = settings or get_settings()

    if resolved.engine_executable:
        executable = Path(resolved.engine_executable)
        if not executable.is_file():
            raise EngineNotFoundError(
                f"Configured ENGINE_EXECUTABLE does not exist: {executable}"
            )
        return EngineCommand((str(executable),), "configured-executable")

    tried: list[str] = []
    for candidate in _venv_executables(resolved.engine_dir):
        tried.append(str(candidate))
        if candidate.is_file():
            return EngineCommand((str(candidate),), "engine-venv")

    if resolved.allow_uv_engine_fallback:
        uv = shutil.which("uv")
        if uv:
            argv = [uv, "run", "--project", str(resolved.engine_dir)]
            if resolved.engine_python:
                argv.extend(["--python", resolved.engine_python])
            argv.append("scene-engine")
            return EngineCommand(tuple(argv), "uv-fallback")

    tried_text = "; ".join(tried)
    raise EngineNotFoundError(
        "Could not locate `scene-engine`. Tried: "
        f"{tried_text}. Set ENGINE_EXECUTABLE, or create the engine environment "
        "with `uv sync --project engine --extra dev`, or install `uv` for the fallback."
    )

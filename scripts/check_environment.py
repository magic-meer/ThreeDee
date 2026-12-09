#!/usr/bin/env python3
"""Stdlib-only environment check for host tools and isolated Python 3.11 engine."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HOST_TOOLS: tuple[str, ...] = ("uv", "ffmpeg", "colmap", "nvidia-smi", "ns-train")


def _find_engine_venv_python(repo_root: Path) -> Path | None:
    """Return the engine virtual environment Python path if it exists."""
    candidates = (
        repo_root / "engine" / ".venv" / "bin" / "python",
        repo_root / "engine" / ".venv" / "Scripts" / "python.exe",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _probe_python_version(python_exe: Path) -> str | None:
    """Query an interpreter's X.Y.Z version using shell=False."""
    try:
        completed = subprocess.run(
            [
                str(python_exe),
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')",
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _is_python_3_11(version_str: str | None) -> bool:
    """Return True when version_str represents Python 3.11.x."""
    if not version_str:
        return False
    parts = version_str.split(".")
    if len(parts) < 2:
        return False
    return parts[0] == "3" and parts[1] == "11"


def collect_report(repo_root: Path) -> dict[str, Any]:
    """Collect host Python, engine venv Python 3.11 status, and external CLI tools."""
    pin_file = repo_root / "engine" / ".python-version"
    pinned_version = pin_file.read_text(encoding="utf-8").strip() if pin_file.exists() else None

    venv_python = _find_engine_venv_python(repo_root)
    venv_version = _probe_python_version(venv_python) if venv_python else None

    tools = {
        name: {
            "available": (resolved := shutil.which(name)) is not None,
            "path": resolved,
        }
        for name in HOST_TOOLS
    }

    has_nvidia_smi = tools["nvidia-smi"]["available"]
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_cores": os.cpu_count() or 1,
        "host_python": {
            "executable": sys.executable,
            "version": platform.python_version(),
        },
        "engine_env": {
            "pinned_version": pinned_version,
            "venv_python": str(venv_python) if venv_python else None,
            "venv_version": venv_version,
            "is_python_3_11": _is_python_3_11(venv_version),
        },
        "tools": tools,
        "mode": "gpu_capable_host" if has_nvidia_smi else "cpu_only_development",
        "gpu_validation_status": "PENDING_GPU_CHECK" if has_nvidia_smi else "PENDING_GPU_VALIDATION",
    }


def _print_human_report(report: dict[str, Any]) -> None:
    """Render a concise, readable summary to stdout."""
    host_py = report["host_python"]
    eng = report["engine_env"]
    print(f"OS / Arch        : {report['os']} ({report['arch']}), {report['cpu_cores']} logical cores")
    print(f"Host Python      : {host_py['version']} ({host_py['executable']})")
    print(f"Engine Pin       : {eng['pinned_version'] or 'missing'}")
    if eng["venv_python"]:
        status = "OK (3.11)" if eng["is_python_3_11"] else "MISMATCH (expected 3.11.x)"
        print(f"Engine .venv     : {eng['venv_version']} [{status}] ({eng['venv_python']})")
    else:
        print("Engine .venv     : NOT CREATED (run: uv sync --project engine --extra dev)")

    print("External Tools   :")
    for name, info in report["tools"].items():
        if info["available"]:
            print(f"  - {name:<12}: available ({info['path']})")
        else:
            print(f"  - {name:<12}: missing")

    if report["mode"] == "cpu_only_development":
        print(
            "GPU Status       : CPU-only development host detected (no nvidia-smi). "
            "Profile=cpu_development, status=PENDING_GPU_VALIDATION."
        )
    else:
        print("GPU Status       : nvidia-smi detected; run `scene-engine doctor` to verify PyTorch CUDA.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check host and engine Python 3.11 environment.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON output.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    report = collect_report(repo_root)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

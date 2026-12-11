"""Process runner: stream engine subprocess logs and handle cancellation."""

from __future__ import annotations

import subprocess
from typing import Any


class ProcessRunner:
    """Run a process and stream its output line by line."""

    def run(self, command: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
        """Run a command, capturing stdout/stderr."""
        result = subprocess.run(
            command,
            shell=False,
            capture_output=True,
            text=True,
            env=env,
        )
        return {
            "returncode": result.returncode,
            "stdout": result.stdout or "",
            "stderr": result.stderr or "",
        }

"""Job executor: launch engine subprocess with controlled environment."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any


class JobExecutor:
    """Launch the scene-engine CLI as a subprocess with shell=False."""

    def run_engine(self, job: dict[str, Any], engine_cmd: list[str]) -> int:
        """Run the engine command for a job."""
        env = {**os.environ}
        result = subprocess.run(
            engine_cmd,
            shell=False,
            capture_output=True,
            text=True,
            env=env,
        )
        return result.returncode

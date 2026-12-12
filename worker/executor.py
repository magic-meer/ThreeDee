"""Job executor: launch engine subprocess with controlled environment."""

from __future__ import annotations

import os
from typing import Any, Callable

from worker.process_runner import ProcessRunner


class JobExecutor:
    """Launch the scene-engine CLI as a subprocess with ``shell=False``."""

    def __init__(self) -> None:
        self.runner = ProcessRunner()

    def run_engine(
        self,
        engine_cmd: list[str],
        env: dict[str, str] | None = None,
        log_path: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run the engine command for a job, streaming output to ``log_path``.

        ``env`` is layered on top of the current environment. Always ``shell=False``.
        """
        resolved_env = {**os.environ, **(env or {})}
        return self.runner.run(
            engine_cmd,
            env=resolved_env,
            log_path=log_path,
            cancel_check=cancel_check,
        )

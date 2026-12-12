"""Process runner: stream engine subprocess logs and handle cancellation."""

from __future__ import annotations

import os
import queue as _queue
import signal
import subprocess
import threading
import time
import traceback
from typing import Any, Callable


def _append_text(path: str | None, text: str) -> None:
    """Append ``text`` to ``path``, creating parent directories as needed."""
    if not path:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def _signal_process(proc: subprocess.Popen, sig: int) -> None:
    """Signal the engine and any children it spawned (own process group)."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, sig)
            return
        except ProcessLookupError:
            return
    if sig == signal.SIGKILL:
        proc.kill()
    else:
        proc.terminate()


class ProcessRunner:
    """Run a command and stream its merged stdout/stderr to a log file.

    Always uses ``shell=False`` (argument list only). ``cancel_check``, when
    provided, is polled while the process runs; if it returns truthy the process
    is terminated gracefully and killed after a short grace period.
    """

    def run(
        self,
        command: list[str],
        env: dict[str, str] | None = None,
        log_path: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
        poll_interval: float = 0.5,
    ) -> dict[str, Any]:
        """Run a command, streaming merged stdout/stderr to ``log_path``.

        Returns a dict with ``returncode``, ``stdout``, ``stderr`` (always ``""``
        since stderr is merged into stdout) and ``cancelled``.
        """
        resolved_env = {**os.environ, **(env or {})}
        proc = subprocess.Popen(
            command,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=resolved_env,
            bufsize=1,
            # Own process group so cancellation also reaches engine children.
            start_new_session=(os.name == "posix"),
        )

        out_queue: "_queue.Queue[str | None]" = _queue.Queue()

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                out_queue.put(line)
            out_queue.put(None)

        thread = threading.Thread(target=_reader, daemon=True)
        thread.start()

        lines: list[str] = []
        cancelled = False
        completed = False
        last_cancel_check = 0.0
        try:
            while True:
                # Check on a time budget, not only when output goes idle: a
                # chatty engine must not be able to starve cancellation.
                if cancel_check is not None:
                    now = time.monotonic()
                    if now - last_cancel_check >= poll_interval:
                        last_cancel_check = now
                        try:
                            should_cancel = bool(cancel_check())
                        except Exception:
                            # A broken cancel check must neither kill the engine
                            # nor block the worker: log and keep the engine alive.
                            traceback.print_exc()
                            should_cancel = False
                        if should_cancel:
                            _signal_process(proc, signal.SIGTERM)
                            try:
                                proc.wait(timeout=5.0)
                            except subprocess.TimeoutExpired:
                                pass
                            # Reap any child the engine left behind.
                            _signal_process(proc, signal.SIGKILL)
                            cancelled = True
                            break
                try:
                    line = out_queue.get(timeout=poll_interval)
                except _queue.Empty:
                    # Only stop once the reader has finished (it always emits a
                    # sentinel at EOF); an exited process with an empty queue can
                    # still have buffered lines in flight.
                    if proc.poll() is not None and not thread.is_alive() and out_queue.empty():
                        break
                    continue
                if line is None:
                    completed = True
                    break
                lines.append(line)
                if log_path:
                    _append_text(log_path, line)
        finally:
            # Always reap the engine, even when the loop above raised.
            if not completed and proc.poll() is None:
                _signal_process(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    _signal_process(proc, signal.SIGKILL)
            proc.wait()
            # Join the reader before closing the pipe: closing it while the
            # reader is blocked in read() can deadlock on the buffer lock.
            thread.join(timeout=5.0)
            if proc.stdout is not None and not thread.is_alive():
                proc.stdout.close()

        return {
            "returncode": proc.returncode,
            "stdout": "".join(lines),
            "stderr": "",
            "cancelled": cancelled,
        }

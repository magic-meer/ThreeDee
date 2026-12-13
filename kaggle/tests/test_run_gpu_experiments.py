"""Tests for the streaming subprocess helper in kaggle/run_gpu_experiments.py."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "run_gpu_experiments.py"


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_gpu_experiments", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_gpu_experiments = _load_module()


def _fake_command(body: str) -> list[str]:
    return [sys.executable, "-u", "-c", body]


def _wait_for(path: Path, needle: str, deadline_seconds: float = 10.0) -> str:
    deadline = time.monotonic() + deadline_seconds
    while time.monotonic() < deadline:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if needle in text:
            return text
        time.sleep(0.02)
    raise AssertionError(f"{needle!r} never appeared in {path}")


def test_run_command_streams_to_files_while_process_runs(tmp_path: Path) -> None:
    stdout_path = tmp_path / "logs" / "stdout.log"
    stderr_path = tmp_path / "logs" / "stderr.log"
    body = (
        "import sys, time\n"
        "for i in range(3):\n"
        "    print(f'line-{i}', flush=True)\n"
        "    print(f'err-{i}', file=sys.stderr, flush=True)\n"
        "    time.sleep(0.8)\n"
    )
    held: dict[str, subprocess.CompletedProcess] = {}
    worker = threading.Thread(
        target=lambda: held.update(
            result=run_gpu_experiments._run_command(
                _fake_command(body), {}, stdout_path, stderr_path, timeout=30
            )
        )
    )
    worker.start()
    try:
        _wait_for(stdout_path, "line-0")
        assert worker.is_alive(), "first line was only written after the process exited"
    finally:
        worker.join(timeout=30)
    assert not worker.is_alive()
    result = held["result"]
    assert result.returncode == 0
    assert "line-0" in result.stdout and "line-2" in result.stdout
    assert "err-0" in result.stderr and "err-2" in result.stderr
    assert stdout_path.read_text(encoding="utf-8").count("line-") == 3
    assert stderr_path.read_text(encoding="utf-8").count("err-") == 3


def test_run_command_timeout_kills_process_and_keeps_tail(tmp_path: Path) -> None:
    stdout_path = tmp_path / "stdout.log"
    stderr_path = tmp_path / "stderr.log"
    body = (
        "import sys, time\n"
        "for i in range(3):\n"
        "    print(f'line-{i}', flush=True)\n"
        "    print(f'err-{i}', file=sys.stderr, flush=True)\n"
        "time.sleep(60)\n"
    )
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as excinfo:
        run_gpu_experiments._run_command(_fake_command(body), {}, stdout_path, stderr_path, timeout=1)
    elapsed = time.monotonic() - started
    assert elapsed < 15, f"timeout did not kill the process group (took {elapsed:.1f}s)"
    assert "line-2" in (excinfo.value.stdout or "")
    assert "err-2" in (excinfo.value.stderr or "")
    assert "line-2" in stdout_path.read_text(encoding="utf-8")
    assert "err-2" in stderr_path.read_text(encoding="utf-8")


BUILD_ENV_VARS = ("MAX_JOBS", "TORCH_CUDA_ARCH_LIST", "CMAKE_BUILD_PARALLEL_LEVEL", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")


def _clear_build_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in BUILD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_subprocess_env_defaults_cap_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_build_env(monkeypatch)
    env = run_gpu_experiments._subprocess_env(1)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["MAX_JOBS"] == "2"
    assert env["TORCH_CUDA_ARCH_LIST"] == "7.5"
    assert env["CMAKE_BUILD_PARALLEL_LEVEL"] == "2"
    assert env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "1"


def test_subprocess_env_keeps_preset_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_JOBS", "8")
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "7.5 8.0")
    monkeypatch.setenv("CMAKE_BUILD_PARALLEL_LEVEL", "3")
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "0")
    env = run_gpu_experiments._subprocess_env(0)
    assert env["MAX_JOBS"] == "8"
    assert env["TORCH_CUDA_ARCH_LIST"] == "7.5 8.0"
    assert env["CMAKE_BUILD_PARALLEL_LEVEL"] == "3"
    assert env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] == "0"


def test_subprocess_env_cmake_follows_preset_max_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_build_env(monkeypatch)
    monkeypatch.setenv("MAX_JOBS", "5")
    env = run_gpu_experiments._subprocess_env(0)
    assert env["MAX_JOBS"] == "5"
    assert env["CMAKE_BUILD_PARALLEL_LEVEL"] == "5"


def test_run_training_passes_build_caps_to_child(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_build_env(monkeypatch)
    captured: dict[str, dict[str, str]] = {}

    def fake_run_command(command, env, stdout_path, stderr_path, timeout):
        captured["env"] = env
        return subprocess.CompletedProcess(command, 0, "", "")

    class FakeSampler:
        def __init__(self, interval_seconds: float) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> dict[int, int]:
            return {}

    monkeypatch.setattr(run_gpu_experiments, "_run_command", fake_run_command)
    monkeypatch.setattr(run_gpu_experiments, "GpuMemorySampler", FakeSampler)
    report = run_gpu_experiments.run_training(
        "splatfacto", tmp_path, tmp_path / "out", 1, 1, [], timeout=10
    )
    assert report["ok"] is True
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert captured["env"]["MAX_JOBS"] == "2"
    assert captured["env"]["TORCH_CUDA_ARCH_LIST"] == "7.5"
    assert captured["env"]["CMAKE_BUILD_PARALLEL_LEVEL"] == "2"


@pytest.mark.parametrize("method", ["splatfacto", "nerfacto"])
def test_run_training_does_not_disable_3d_point_loading(
    method: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run_command(command, env, stdout_path, stderr_path, timeout):
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, "", "")

    class FakeSampler:
        def __init__(self, interval_seconds: float) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> dict[int, int]:
            return {}

    monkeypatch.setattr(run_gpu_experiments, "_run_command", fake_run_command)
    monkeypatch.setattr(run_gpu_experiments, "GpuMemorySampler", FakeSampler)
    run_gpu_experiments.run_training(method, tmp_path, tmp_path / "out", 1, 0, [], timeout=10)
    assert "--pipeline.datamanager.dataparser.load-3d-points" not in captured["command"]


def test_point_cloud_init_with_ply_file_path(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "transforms.json").write_text(
        json.dumps({"frames": [], "ply_file_path": "sparse_pc.ply"}), encoding="utf-8"
    )
    assert run_gpu_experiments._point_cloud_init(dataset) == "colmap_sparse_points"


def test_point_cloud_init_without_ply_file_path(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "transforms.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    assert run_gpu_experiments._point_cloud_init(dataset) == "random_point_cloud"
    assert run_gpu_experiments._point_cloud_init(tmp_path / "missing") == "random_point_cloud"

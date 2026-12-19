"""Tests for the streaming subprocess helper in kaggle/run_gpu_experiments.py."""

from __future__ import annotations

import importlib.util
import io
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


class _FakeProcess:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0) -> None:
        self.pid = 4242
        self.returncode = returncode
        self.stdout = io.StringIO(stdout)
        self.stderr = io.StringIO(stderr)

    def wait(self, timeout=None) -> int:
        return self.returncode


def test_run_render_builds_ns_render_argv_with_env_caps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_build_env(monkeypatch)
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        output = Path(command[command.index("--output-path") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake-mp4")
        return _FakeProcess(stdout="render done\n")

    monkeypatch.setattr(run_gpu_experiments.subprocess, "Popen", fake_popen)
    report = run_gpu_experiments.run_render(config, tmp_path / "run", 1, timeout=30)

    command = captured["command"]
    assert isinstance(command, list)
    assert command[:2] == ["ns-render", "interpolate"]
    assert command[command.index("--load-config") + 1] == str(config)
    assert command[command.index("--downscale-factor") + 1] == "2"
    assert command[command.index("--frame-rate") + 1] == "30"
    kwargs = captured["kwargs"]
    assert kwargs["shell"] is False
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert kwargs["env"]["MAX_JOBS"] == "2"
    assert kwargs["env"]["TORCH_CUDA_ARCH_LIST"] == "7.5"
    assert kwargs["env"]["CMAKE_BUILD_PARALLEL_LEVEL"] == "2"
    assert report["error"] is None
    assert report["size_bytes"] == len(b"fake-mp4")


def test_run_render_records_failure_without_raising(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        run_gpu_experiments,
        "_run_command",
        lambda command, env, stdout_path, stderr_path, timeout: subprocess.CompletedProcess(
            command, 1, "", "render boom"
        ),
    )
    report = run_gpu_experiments.run_render(tmp_path / "config.yml", tmp_path / "run", 0, timeout=5)
    assert report["error"] == "render boom"
    assert report["size_bytes"] is None
    assert report["duration_seconds"] >= 0


def test_run_render_flags_missing_video(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        run_gpu_experiments,
        "_run_command",
        lambda command, env, stdout_path, stderr_path, timeout: subprocess.CompletedProcess(
            command, 0, "", ""
        ),
    )
    report = run_gpu_experiments.run_render(tmp_path / "config.yml", tmp_path / "run", 0, timeout=5)
    assert report["error"] == "ns-render exited successfully but produced no trajectory.mp4"


def _write_transforms(dataset: Path, frame_count: int) -> None:
    dataset.mkdir(parents=True, exist_ok=True)
    frames = [{"file_path": f"images/{index:04d}.jpg"} for index in range(frame_count)]
    (dataset / "transforms.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")


def test_pose_split_counts_uses_dataparser_default_split(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    _write_transforms(dataset, 10)
    # ceil(10 * 0.9) = 9 train poses, the remaining 1 is eval (the measured failure case).
    assert run_gpu_experiments._pose_split_counts(dataset) == (9, 1)
    assert run_gpu_experiments._pose_split_counts(tmp_path / "missing") is None
    assert run_gpu_experiments._pose_split_counts(None) is None


def test_run_render_skips_when_dataset_cannot_provide_two_poses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = tmp_path / "dataset"
    _write_transforms(dataset, 1)

    def fail_run_command(*args, **kwargs):
        raise AssertionError("ns-render must not run when fewer than 2 poses can be interpolated")

    monkeypatch.setattr(run_gpu_experiments, "_run_command", fail_run_command)
    report = run_gpu_experiments.run_render(
        tmp_path / "config.yml", tmp_path / "run", 0, timeout=5, dataset_dir=dataset
    )
    assert report["error"] == "skipped: fewer than 2 interpolation poses (train=1, eval=0)"
    assert report["path"] is None
    assert report["size_bytes"] is None
    assert report["duration_seconds"] == 0.0


@pytest.mark.parametrize(
    ("frame_count", "expected_pose_source"),
    [(10, "train"), (40, "eval")],
)
def test_run_render_picks_a_split_with_at_least_two_poses(
    frame_count: int,
    expected_pose_source: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    _write_transforms(dataset, frame_count)
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")
    captured: dict[str, list[str]] = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        output = Path(command[command.index("--output-path") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake-mp4")
        return _FakeProcess()

    monkeypatch.setattr(run_gpu_experiments.subprocess, "Popen", fake_popen)
    report = run_gpu_experiments.run_render(config, tmp_path / "run", 0, timeout=30, dataset_dir=dataset)

    command = captured["command"]
    assert command[command.index("--pose-source") + 1] == expected_pose_source
    assert report["error"] is None
    assert report["size_bytes"] == len(b"fake-mp4")


def _fake_training_report(config_path: Path) -> dict:
    return {
        "method": "nerfacto",
        "ok": True,
        "error": None,
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:00:01+00:00",
        "duration_seconds": 1.0,
        "returncode": 0,
        "peak_gpu_memory_bytes": {},
        "config_path": str(config_path),
        "checkpoint_path": None,
        "stdout_path": None,
        "stderr_path": None,
        "command": ["ns-train", "nerfacto"],
        "cuda_visible_devices": "0",
    }


def _run_experiment_kwargs(tmp_path: Path) -> dict:
    return {
        "method": "nerfacto",
        "scene": "mipnerf360_room",
        "subset_tag": "full",
        "dataset_dir": tmp_path / "dataset",
        "iterations": 5,
        "physical_gpu": 0,
        "extra_args": [],
        "runs_dir": tmp_path / "runs",
        "ledger_path": tmp_path / "ledger.json",
        "ledger": {},
        "software_versions": {},
        "hardware_info": {},
        "tinycudann_available": False,
        "timeout": 10,
    }


def _fake_eval_report() -> dict:
    return {
        "metrics": {"psnr": 20.0, "ssim": 0.5, "lpips": 0.1},
        "duration_seconds": 0.2,
        "error": None,
        "eval_output_path": None,
    }


def test_run_experiment_adds_render_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")

    def fake_run_render(config_path, output_dir, physical_gpu, timeout, dataset_dir=None):
        video = Path(output_dir) / "renders" / "trajectory.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"mp4")
        return {
            "path": str(video),
            "size_bytes": 3,
            "duration_seconds": 0.5,
            "error": None,
            "cuda_visible_devices": str(physical_gpu),
        }

    monkeypatch.setattr(run_gpu_experiments, "run_training", lambda *a, **k: _fake_training_report(config))
    monkeypatch.setattr(run_gpu_experiments, "run_eval", lambda *a, **k: _fake_eval_report())
    monkeypatch.setattr(run_gpu_experiments, "run_render", fake_run_render)
    entry = run_gpu_experiments.run_experiment(**_run_experiment_kwargs(tmp_path))

    assert entry["status"] == "completed"
    assert entry["failure"] is None
    assert entry["render"]["error"] is None
    assert entry["render"]["size_bytes"] == 3
    render_artifact = next(
        artifact for artifact in entry["artifacts"] if artifact["kind"] == "render"
    )
    assert render_artifact["relative_path"] == "renders/trajectory.mp4"
    assert render_artifact["size_bytes"] == 3
    # The registered path must resolve against the run dir (what the backend serves).
    assert (tmp_path / "runs" / entry["run_id"] / render_artifact["relative_path"]).is_file()


def test_run_experiment_render_failure_is_non_fatal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")

    def fake_run_render(config_path, output_dir, physical_gpu, timeout, dataset_dir=None):
        return {
            "path": str(tmp_path / "renders" / "trajectory.mp4"),
            "size_bytes": None,
            "duration_seconds": 0.5,
            "error": "ns-render exited with code 1",
            "cuda_visible_devices": str(physical_gpu),
        }

    monkeypatch.setattr(run_gpu_experiments, "run_training", lambda *a, **k: _fake_training_report(config))
    monkeypatch.setattr(run_gpu_experiments, "run_eval", lambda *a, **k: _fake_eval_report())
    monkeypatch.setattr(run_gpu_experiments, "run_render", fake_run_render)
    entry = run_gpu_experiments.run_experiment(**_run_experiment_kwargs(tmp_path))

    assert entry["status"] == "completed"
    assert entry["failure"] is None
    assert entry["render"]["error"] == "ns-render exited with code 1"
    assert "render failed: ns-render exited with code 1" in entry["warnings"]
    assert not any(artifact["kind"] == "render" for artifact in entry["artifacts"])


def test_run_experiment_records_render_skip_without_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")

    def fake_run_render(config_path, output_dir, physical_gpu, timeout, dataset_dir=None):
        return {
            "path": None,
            "size_bytes": None,
            "duration_seconds": 0.0,
            "error": "skipped: fewer than 2 interpolation poses (train=1, eval=0)",
            "cuda_visible_devices": str(physical_gpu),
        }

    monkeypatch.setattr(run_gpu_experiments, "run_training", lambda *a, **k: _fake_training_report(config))
    monkeypatch.setattr(run_gpu_experiments, "run_eval", lambda *a, **k: _fake_eval_report())
    monkeypatch.setattr(run_gpu_experiments, "run_render", fake_run_render)
    entry = run_gpu_experiments.run_experiment(**_run_experiment_kwargs(tmp_path))

    assert entry["status"] == "completed"
    assert entry["render"] == {
        "path": None,
        "size_bytes": None,
        "duration_seconds": 0.0,
        "error": "skipped: fewer than 2 interpolation poses (train=1, eval=0)",
        "cuda_visible_devices": "0",
    }
    assert not any(artifact["kind"] == "render" for artifact in entry["artifacts"])


def test_run_mesh_export_builds_ns_export_tsdf_argv_with_env_caps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_build_env(monkeypatch)
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")
    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        export_dir = Path(command[command.index("--output-dir") + 1])
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "tsdf_mesh.ply").write_bytes(b"fake-mesh")
        return _FakeProcess(stdout="mesh done\n")

    monkeypatch.setattr(run_gpu_experiments.subprocess, "Popen", fake_popen)
    report = run_gpu_experiments.run_mesh_export(config, tmp_path / "run", 1, timeout=30)

    command = captured["command"]
    assert isinstance(command, list)
    assert command[:2] == ["ns-export", "tsdf"]
    assert command[command.index("--load-config") + 1] == str(config)
    assert command[command.index("--downscale-factor") + 1] == "2"
    assert command[command.index("--batch-size") + 1] == "4"
    assert command[command.index("--use-bounding-box") + 1] == "True"
    assert command[command.index("--texture-method") + 1] == "tsdf"
    kwargs = captured["kwargs"]
    assert kwargs["shell"] is False
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert kwargs["env"]["MAX_JOBS"] == "2"
    assert kwargs["env"]["TORCH_CUDA_ARCH_LIST"] == "7.5"
    assert kwargs["env"]["CMAKE_BUILD_PARALLEL_LEVEL"] == "2"
    assert report["error"] is None
    assert report["size_bytes"] == len(b"fake-mesh")
    assert report["path"] == str(tmp_path / "run" / "export" / "mesh" / "tsdf_mesh.ply")
    logs = tmp_path / "run" / "logs"
    assert "mesh done" in (logs / "ns-export-tsdf.stdout.log").read_text(encoding="utf-8")
    assert (logs / "ns-export-tsdf.stderr.log").is_file()


def test_run_mesh_export_records_failure_without_raising(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        run_gpu_experiments,
        "_run_command",
        lambda command, env, stdout_path, stderr_path, timeout: subprocess.CompletedProcess(
            command, 1, "", "mesh boom"
        ),
    )
    report = run_gpu_experiments.run_mesh_export(tmp_path / "config.yml", tmp_path / "run", 0, timeout=5)
    assert report["error"] == "mesh boom"
    assert report["size_bytes"] is None
    assert report["duration_seconds"] >= 0


def _fake_render_skip(physical_gpu: int) -> dict:
    return {
        "path": None,
        "size_bytes": None,
        "duration_seconds": 0.0,
        "error": "skipped for test",
        "cuda_visible_devices": str(physical_gpu),
    }


def test_run_experiment_adds_mesh_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")

    def fake_run_mesh_export(config_path, output_dir, physical_gpu, timeout):
        mesh = Path(output_dir) / "export" / "mesh" / "tsdf_mesh.ply"
        mesh.parent.mkdir(parents=True, exist_ok=True)
        mesh.write_bytes(b"ply")
        return {
            "path": str(mesh),
            "size_bytes": 3,
            "duration_seconds": 0.5,
            "error": None,
            "cuda_visible_devices": str(physical_gpu),
        }

    monkeypatch.setattr(run_gpu_experiments, "run_training", lambda *a, **k: _fake_training_report(config))
    monkeypatch.setattr(run_gpu_experiments, "run_eval", lambda *a, **k: _fake_eval_report())
    monkeypatch.setattr(run_gpu_experiments, "run_render", lambda *a, **k: _fake_render_skip(a[2]))
    monkeypatch.setattr(run_gpu_experiments, "run_mesh_export", fake_run_mesh_export)
    entry = run_gpu_experiments.run_experiment(**_run_experiment_kwargs(tmp_path))

    assert entry["status"] == "completed"
    assert entry["mesh_export"]["error"] is None
    assert entry["mesh_export"]["size_bytes"] == 3
    mesh_artifact = next(artifact for artifact in entry["artifacts"] if artifact["kind"] == "mesh")
    assert mesh_artifact["relative_path"] == "export/mesh/tsdf_mesh.ply"
    assert mesh_artifact["size_bytes"] == 3
    # The registered path must resolve against the run dir (what the backend serves).
    assert (tmp_path / "runs" / entry["run_id"] / mesh_artifact["relative_path"]).is_file()


def test_run_experiment_mesh_failure_is_non_fatal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")

    def fake_run_mesh_export(config_path, output_dir, physical_gpu, timeout):
        return {
            "path": str(Path(output_dir) / "export" / "mesh" / "tsdf_mesh.ply"),
            "size_bytes": None,
            "duration_seconds": 0.5,
            "error": "ns-export tsdf exited with code 1",
            "cuda_visible_devices": str(physical_gpu),
        }

    monkeypatch.setattr(run_gpu_experiments, "run_training", lambda *a, **k: _fake_training_report(config))
    monkeypatch.setattr(run_gpu_experiments, "run_eval", lambda *a, **k: _fake_eval_report())
    monkeypatch.setattr(run_gpu_experiments, "run_render", lambda *a, **k: _fake_render_skip(a[2]))
    monkeypatch.setattr(run_gpu_experiments, "run_mesh_export", fake_run_mesh_export)
    entry = run_gpu_experiments.run_experiment(**_run_experiment_kwargs(tmp_path))

    assert entry["status"] == "completed"
    assert entry["failure"] is None
    assert entry["mesh_export"]["error"] == "ns-export tsdf exited with code 1"
    assert "mesh export failed: ns-export tsdf exited with code 1" in entry["warnings"]
    assert not any(artifact["kind"] == "mesh" for artifact in entry["artifacts"])


def test_run_experiment_splatfacto_does_not_run_mesh_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yml"
    config.write_text("x", encoding="utf-8")

    def fail_run_mesh_export(*args, **kwargs):
        raise AssertionError("mesh export must only run for nerfacto")

    monkeypatch.setattr(run_gpu_experiments, "run_training", lambda *a, **k: _fake_training_report(config))
    monkeypatch.setattr(run_gpu_experiments, "run_eval", lambda *a, **k: _fake_eval_report())
    monkeypatch.setattr(run_gpu_experiments, "run_render", lambda *a, **k: _fake_render_skip(a[2]))
    monkeypatch.setattr(run_gpu_experiments, "run_mesh_export", fail_run_mesh_export)
    monkeypatch.setattr(
        run_gpu_experiments,
        "export_gaussian_ply",
        lambda *a, **k: {"ply_path": None, "error": None, "duration_seconds": 0.0, "cuda_visible_devices": "0"},
    )
    kwargs = _run_experiment_kwargs(tmp_path)
    kwargs["method"] = "splatfacto"
    entry = run_gpu_experiments.run_experiment(**kwargs)

    assert entry["mesh_export"] is None
    assert not any(artifact["kind"] == "mesh" for artifact in entry["artifacts"])

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from scene_engine.evaluation.gpu_monitor import GpuMemorySampler, parse_nvidia_smi_memory
from scene_engine.hardware import DoctorReport, GpuInfo, ToolStatus
from scene_engine.methods.nerfacto import NerfactoMethod, _run_process
from scene_engine.contracts import JobSpec, ResultManifest


def test_parse_nvidia_smi_memory_converts_mib_and_drops_invalid_lines_individually():
    output = """
0, 1234
1, 5678

garbage
2, nope
3, -4
4,
5, 1.5
bad, 100
-1, 100
7, 999, extra
8, 000
not-index, 100
9, 100
"""
    assert parse_nvidia_smi_memory(output) == {0: 1234 * 1024**2, 1: 5678 * 1024**2, 8: 0, 9: 100 * 1024**2}
    assert parse_nvidia_smi_memory("0, 1234\n1, 5678\n") == {0: 1234 * 1024**2, 1: 5678 * 1024**2}
    assert parse_nvidia_smi_memory("") == {}
    assert parse_nvidia_smi_memory("invalid\n\n") == {}


def test_gpu_memory_sampler_returns_empty_and_none_when_unavailable(monkeypatch):
    monkeypatch.setattr("scene_engine.evaluation.gpu_monitor.shutil.which", lambda name: None)
    sampler = GpuMemorySampler(interval_seconds=0.01)
    sampler.start()
    assert sampler.stop() == {}
    assert sampler.peak_bytes(0) is None


def test_gpu_memory_sampler_swallows_errors_and_unparseable_output(monkeypatch):
    monkeypatch.setattr("scene_engine.evaluation.gpu_monitor.shutil.which", lambda name: "/usr/bin/nvidia-smi")

    def failing_run(*args, **kwargs):
        assert kwargs.get("shell") is False
        raise OSError("nvidia-smi exploded")

    monkeypatch.setattr("scene_engine.evaluation.gpu_monitor.subprocess.run", failing_run)
    sampler = GpuMemorySampler(interval_seconds=0.01)
    sampler.start()
    assert sampler.stop() == {}
    assert sampler.peak_bytes(0) is None

    monkeypatch.setattr(
        "scene_engine.evaluation.gpu_monitor.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=args[0], returncode=1, stdout="", stderr="no"),
    )
    sampler = GpuMemorySampler(interval_seconds=0.01)
    sampler.start()
    assert sampler.stop() == {}

    monkeypatch.setattr(
        "scene_engine.evaluation.gpu_monitor.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=args[0], returncode=0, stdout="garbage\n", stderr=""),
    )
    sampler = GpuMemorySampler(interval_seconds=0.01)
    sampler.start()
    assert sampler.stop() == {}


def test_gpu_memory_sampler_tracks_per_gpu_peaks(monkeypatch):
    samples = [{0: 1000, 1: 4000}, {0: 3000, 1: 2000}, {0: 2000, 1: 5000}]
    sampler = GpuMemorySampler(interval_seconds=0.01)

    def fake_sample():
        return samples.pop(0) if samples else {}

    monkeypatch.setattr(sampler, "_sample_once", fake_sample)
    sampler.start()
    sampler._record(samples.pop(0) if samples else {}) if samples else None
    sampler._record({0: 3000, 1: 2000})
    sampler._record({0: 2000, 1: 5000})
    peaks = sampler.stop()
    assert peaks[0] >= 3000
    assert peaks[1] >= 5000
    assert sampler.peak_bytes(0) == peaks[0]
    assert sampler.peak_bytes(1) == peaks[1]
    assert sampler.peak_bytes(999) is None


def test_gpu_memory_sampler_query_and_shell_false(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="0, 1\n", stderr="")

    monkeypatch.setattr("scene_engine.evaluation.gpu_monitor.shutil.which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("scene_engine.evaluation.gpu_monitor.subprocess.run", fake_run)
    assert parse_nvidia_smi_memory("0, 1\n") == {0: 1024**2}
    sampler = GpuMemorySampler(interval_seconds=60)
    sampler.start()
    sampler.stop()
    assert calls
    for command, kwargs in calls:
        assert isinstance(command, list)
        assert command[:1] == ["/usr/bin/nvidia-smi"] or command[0] == "/usr/bin/nvidia-smi"
        assert "--query-gpu=index,memory.used" in command
        assert "--format=csv,noheader,nounits" in command
        assert kwargs.get("shell") is False


class _Callbacks:
    def __init__(self):
        self.logs = []
        self.progress = []

    def on_log(self, line):
        self.logs.append(line)

    def on_progress(self, event):
        self.progress.append(event)


def test_run_process_accepts_env_merged_over_os_environ_and_command_unchanged(monkeypatch):
    monkeypatch.setenv("SCENE_ENGINE_EXISTING_ENV", "present")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = list(command)
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(args=command, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("scene_engine.methods.nerfacto.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("scene_engine.methods.nerfacto.subprocess.run", fake_run)
    command = ["ns-train", "nerfacto", "--data", "dataset with spaces;touch bad"]
    original = list(command)
    ok, _ = _run_process(command, _Callbacks(), stage="train", env={"CUDA_VISIBLE_DEVICES": "1"}, timeout=123)
    assert ok is True
    assert command == original
    assert captured["command"] == original
    assert captured["kwargs"]["shell"] is False
    assert captured["kwargs"]["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert captured["kwargs"]["env"]["SCENE_ENGINE_EXISTING_ENV"] == os.environ["SCENE_ENGINE_EXISTING_ENV"]
    assert captured["kwargs"]["timeout"] == 123


def _gpu_env(gpu_count: int = 2) -> DoctorReport:
    return DoctorReport(
        os="Linux",
        arch="x86_64",
        python_version="3.11.16",
        cpu_cores=8,
        ram_bytes=16 * 1024**3,
        disk_free_bytes=50 * 1024**3,
        gpus=[GpuInfo(index=idx, name=f"NVIDIA T4 {idx}", memory_total="15360 MiB") for idx in range(gpu_count)],
        torch_cuda={"installed": True, "cuda_available": True, "version": "2.4", "cuda_version": "12.1"},
        tools={name: ToolStatus(available=True, path=f"/usr/bin/{name}") for name in ("ns-train", "ns-eval", "ns-export")},
        recommended_profile="local_gpu",
        gpu_validation_status="ready",
    )


def _job(tmp_path: Path, config: dict[str, object] | None = None) -> JobSpec:
    return JobSpec(
        job_id="j-gpu-monitor",
        project_id="p",
        dataset_id="d",
        method="nerfacto",
        dataset_path=str(tmp_path / "ds"),
        output_dir=str(tmp_path / "out"),
        device_policy="local_gpu",
        config=config or {},
    )


@pytest.mark.parametrize("bad", [True, False, -1, 1.5, "1", 2, 3, 100])
def test_cuda_device_rejects_bool_negative_non_integral_and_out_of_range(tmp_path: Path, monkeypatch, bad):
    monkeypatch.setattr("scene_engine.methods.nerfacto.inspect_environment", lambda: _gpu_env(2))
    with pytest.raises(ValueError, match="cuda_device"):
        NerfactoMethod().train(_job(tmp_path, {"cuda_device": bad}), _Callbacks())


def test_cuda_device_rejects_when_no_gpus_detected(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.nerfacto.inspect_environment", lambda: _gpu_env(0))
    with pytest.raises(ValueError, match="cuda_device.*detected count=0"):
        NerfactoMethod().train(_job(tmp_path, {"cuda_device": 0}), _Callbacks())


def test_adapter_passes_cuda_visible_devices_and_records_physical_visible_and_peak(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.nerfacto.inspect_environment", lambda: _gpu_env(2))
    captured = {}
    original_command = []

    class FakeSampler:
        def __init__(self, interval_seconds: float = 1.0):
            self.interval_seconds = interval_seconds
            captured["sampler_constructed"] = True

        def start(self):
            captured["sampler_started"] = True

        def stop(self):
            captured["sampler_stopped"] = True
            return {0: 111, 1: 222}

        def peak_bytes(self, physical_index: int):
            return {0: 111, 1: 222}.get(physical_index)

    def fake_run_process(command, callbacks, *, stage, timeout=3600, env=None):
        original_command.extend(command)
        captured["command"] = list(command)
        captured["command_before"] = list(command)
        captured["env"] = env
        captured["stage"] = stage
        captured["shell"] = False
        return True, ""

    monkeypatch.setattr("scene_engine.methods.nerfacto.GpuMemorySampler", FakeSampler)
    monkeypatch.setattr("scene_engine.methods.nerfacto._run_process", fake_run_process)
    result = NerfactoMethod().train(_job(tmp_path, {"cuda_device": 1}), _Callbacks())

    assert result.status == "completed", result.failure
    assert result.training_summary is not None
    extra = result.training_summary.extra
    assert extra["physical_gpu_index"] == 1
    assert extra["visible_device_index"] == 0
    assert extra["physical_gpu_index"] != extra["visible_device_index"]
    assert extra["peak_gpu_memory_bytes"] == 222
    assert captured["env"] == {"CUDA_VISIBLE_DEVICES": "1"}
    assert captured["command"] == captured["command_before"]
    assert captured["sampler_started"] is True
    assert captured["sampler_stopped"] is True


def test_adapter_cuda_device_unset_records_nulls_and_no_env(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.nerfacto.inspect_environment", lambda: _gpu_env(2))
    captured = {}

    class FakeSampler:
        def start(self):
            pass

        def stop(self):
            return {}

    def fake_run_process(command, callbacks, *, stage, timeout=3600, env=None):
        captured["env"] = env
        return True, ""

    monkeypatch.setattr("scene_engine.methods.nerfacto.GpuMemorySampler", FakeSampler)
    monkeypatch.setattr("scene_engine.methods.nerfacto._run_process", fake_run_process)
    result = NerfactoMethod().train(_job(tmp_path), _Callbacks())
    assert result.training_summary is not None
    extra = result.training_summary.extra
    assert extra["physical_gpu_index"] is None
    assert extra["visible_device_index"] is None
    assert extra["peak_gpu_memory_bytes"] is None
    assert captured["env"] is None


def test_adapter_sampling_failures_do_not_crash_training(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.nerfacto.inspect_environment", lambda: _gpu_env(1))

    class BrokenSampler:
        def start(self):
            raise RuntimeError("sampler start failed")

        def stop(self):
            raise RuntimeError("sampler stop failed")

    monkeypatch.setattr("scene_engine.methods.nerfacto.GpuMemorySampler", BrokenSampler)
    monkeypatch.setattr("scene_engine.methods.nerfacto._run_process", lambda *args, **kwargs: (True, ""))
    result = NerfactoMethod().train(_job(tmp_path, {"cuda_device": 0}), _Callbacks())
    assert result.status == "completed"
    assert result.training_summary is not None
    assert result.training_summary.extra["peak_gpu_memory_bytes"] is None


def test_cuda_device_env_propagates_to_eval_and_export(tmp_path: Path, monkeypatch):
    job = _job(tmp_path, {"cuda_device": 1})
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "config.yml").write_text("x", encoding="utf-8")

    eval_captured = {}

    def fake_eval_run(command, callbacks, *, stage, timeout=3600, env=None):
        eval_captured["command"] = list(command)
        eval_captured["command_before"] = list(command)
        eval_captured["env"] = env
        eval_captured["shell"] = False
        return True, ""

    monkeypatch.setattr("scene_engine.methods.nerfacto._run_process", fake_eval_run)
    result = ResultManifest(job_id=job.job_id, method=job.method, status="completed")
    NerfactoMethod()._evaluate_local(job, result, _Callbacks())
    assert eval_captured["env"] == {"CUDA_VISIBLE_DEVICES": "1"}
    assert eval_captured["command"] == eval_captured["command_before"]
    assert eval_captured["command"][0] == "ns-eval"

    from scene_engine.methods.splatfacto import SplatfactoMethod

    export_captured = {}

    def fake_export_run(command, callbacks, *, stage, timeout=3600, env=None):
        export_captured["command"] = list(command)
        export_captured["command_before"] = list(command)
        export_captured["env"] = env
        export_captured["shell"] = False
        ply = output_dir / "export" / "splat.ply"
        ply.parent.mkdir(parents=True, exist_ok=True)
        ply.write_bytes(b"ply")
        return True, ""

    monkeypatch.setattr("scene_engine.methods.splatfacto._run_process", fake_export_run)
    exported = SplatfactoMethod().export(job, result, output_dir)
    assert export_captured["env"] == {"CUDA_VISIBLE_DEVICES": "1"}
    assert export_captured["command"] == export_captured["command_before"]
    assert export_captured["command"][:2] == ["ns-export", "gaussian-splat"]
    assert any(artifact.kind == "gaussian_ply" for artifact in exported)


def test_double_start_is_noop_and_does_not_leak_thread(monkeypatch):
    sampler = GpuMemorySampler(interval_seconds=60)
    monkeypatch.setattr(sampler, "_sample_once", lambda: {})
    sampler.start()
    first_thread = sampler._thread
    assert first_thread is not None
    sampler.start()
    assert sampler._thread is first_thread
    sampler.stop()
    assert sampler._thread is None
    assert not first_thread.is_alive()
    sampler.start(); sampler.stop()


def test_peak_memory_manifest_note_documents_aggregate_and_sampled_scope(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.nerfacto.inspect_environment", lambda: _gpu_env(1))
    monkeypatch.setattr("scene_engine.methods.nerfacto.GpuMemorySampler", lambda: type("S", (), {"start": lambda self: None, "stop": lambda self: {}})())
    monkeypatch.setattr("scene_engine.methods.nerfacto._run_process", lambda *args, **kwargs: (True, ""))
    result = NerfactoMethod().train(_job(tmp_path), _Callbacks())
    assert result.training_summary is not None
    note = result.training_summary.extra["peak_gpu_memory_bytes_note"]
    assert isinstance(note, str) and "aggregate" in note and "other processes" in note and "short spikes" in note

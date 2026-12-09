import ast
import sys
from pathlib import Path
from scene_engine import hardware


def test_engine_python_version_is_pinned_below_3_12():
    assert (3, 11) <= sys.version_info[:2] < (3, 12)


def test_engine_does_not_import_app_layers():
    engine_src = Path(__file__).resolve().parents[1] / "src" / "scene_engine"
    forbidden = {"backend", "worker", "apps", "fastapi", "sqlalchemy", "sqlite3"}
    for py_file in engine_src.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                names = set()
            assert not (names & forbidden), f"{py_file} imports forbidden module(s): {names & forbidden}"


def test_hardware_reports_cpu_development_and_pending_gpu_when_no_nvidia(monkeypatch):
    monkeypatch.setattr(hardware, "detect_nvidia_gpus", lambda: [])
    monkeypatch.setattr(
        hardware,
        "detect_torch_cuda",
        lambda: {"installed": False, "cuda_available": False, "version": None},
    )
    monkeypatch.setattr(hardware, "which_tool", lambda name: None)

    report = hardware.inspect_environment()
    assert report.recommended_profile == "cpu_development"
    assert report.gpu_validation_status == "PENDING_GPU_VALIDATION"
    assert report.tools["ffmpeg"].available is False
    assert report.tools["colmap"].available is False
    assert report.tools["ns-train"].available is False
    assert report.tools["ns-process-data"].available is False
    assert report.tools["ns-eval"].available is False
    assert report.tools["ns-export"].available is False
    assert report.cpu_cores >= 1
    assert report.ram_bytes > 0
    assert report.disk_free_bytes > 0


def test_hardware_reports_local_gpu_ready_when_nvidia_and_cuda_available(monkeypatch):
    monkeypatch.setattr(
        hardware,
        "detect_nvidia_gpus",
        lambda: [hardware.GpuInfo(name="NVIDIA RTX 4090", memory_total="24564 MiB", driver_version="550.54")],
    )
    monkeypatch.setattr(
        hardware,
        "detect_torch_cuda",
        lambda: {"installed": True, "cuda_available": True, "version": "2.4.1+cu121"},
    )
    monkeypatch.setattr(hardware, "which_tool", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(hardware, "_probe_tool_version", lambda name, path: f"{name} 1.0")

    report = hardware.inspect_environment()
    assert report.recommended_profile == "local_gpu"
    assert report.gpu_validation_status == "ready"
    assert len(report.gpus) == 1
    assert report.tools["ffmpeg"].available is True
    assert report.tools["ffmpeg"].path == "/usr/bin/ffmpeg"
    assert report.tools["colmap"].available is True


def test_hardware_stays_cpu_development_when_gpu_exists_without_torch_cuda(monkeypatch):
    monkeypatch.setattr(
        hardware,
        "detect_nvidia_gpus",
        lambda: [hardware.GpuInfo(name="NVIDIA RTX 4090", memory_total="24564 MiB", driver_version="550.54")],
    )
    monkeypatch.setattr(
        hardware,
        "detect_torch_cuda",
        lambda: {"installed": True, "cuda_available": False, "version": "2.4.1+cpu"},
    )
    monkeypatch.setattr(hardware, "which_tool", lambda name: None)

    report = hardware.inspect_environment()
    assert report.recommended_profile == "cpu_development"
    assert report.gpu_validation_status == "PENDING_GPU_VALIDATION"


def test_detect_nvidia_gpus_ignores_nonzero_exit_and_parses_csv(monkeypatch):
    import subprocess

    monkeypatch.setattr(hardware, "which_tool", lambda name: "/usr/bin/nvidia-smi")

    def fake_fail(*args, **kwargs):
        assert kwargs.get("shell") is False
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=9,
            stdout="",
            stderr="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.",
        )

    monkeypatch.setattr(hardware.subprocess, "run", fake_fail)
    assert hardware.detect_nvidia_gpus() == []

    def fake_ok(*args, **kwargs):
        assert kwargs.get("shell") is False
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="NVIDIA GeForce RTX 3060, 12288 MiB, 550.54.15\n",
            stderr="",
        )

    monkeypatch.setattr(hardware.subprocess, "run", fake_ok)
    gpus = hardware.detect_nvidia_gpus()
    assert gpus == [
        hardware.GpuInfo(
            name="NVIDIA GeForce RTX 3060",
            memory_total="12288 MiB",
            driver_version="550.54.15",
        )
    ]

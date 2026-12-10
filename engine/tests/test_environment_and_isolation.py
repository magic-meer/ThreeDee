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


def test_gpu_info_memory_total_bytes_parses_units_and_preserves_equality():
    assert hardware.GpuInfo(name="x", memory_total="15360 MiB").memory_total_bytes == 15360 * 1024**2
    assert hardware.GpuInfo(name="x", memory_total="24564 MiB").memory_total_bytes == 24564 * 1024**2
    assert hardware.GpuInfo(name="x", memory_total="8 GiB").memory_total_bytes == 8 * 1024**3
    assert hardware.GpuInfo(name="x", memory_total="2 GiB").memory_total_bytes == 2 * 1024**3
    assert hardware.GpuInfo(name="x", memory_total="512 MB").memory_total_bytes == 512 * 1000**2
    assert hardware.GpuInfo(name="x", memory_total="12345").memory_total_bytes == 12345
    assert hardware.GpuInfo(name="x", memory_total="12345 B").memory_total_bytes == 12345
    assert hardware.GpuInfo(name="x", memory_total="1 KiB").memory_total_bytes == 1024
    assert hardware.GpuInfo(name="x", memory_total="1 kb").memory_total_bytes == 1000
    assert hardware.GpuInfo(name="x", memory_total="n/a").memory_total_bytes is None
    assert hardware.GpuInfo(name="x", memory_total="").memory_total_bytes is None
    assert hardware.GpuInfo(name="x").memory_total_bytes is None
    assert hardware.GpuInfo(name="x", memory_total="15360 MiB") == hardware.GpuInfo(name="x", memory_total="15360 MiB")


def test_detect_nvidia_gpus_accepts_indexed_and_legacy_csv_shapes(monkeypatch):
    import subprocess

    monkeypatch.setattr(hardware, "which_tool", lambda name: "/usr/bin/nvidia-smi")
    outputs = [
        "0, NVIDIA T4, 15360 MiB, 550.54.15\n1, NVIDIA T4, 15360 MiB, 550.54.15\n",
        "NVIDIA GeForce RTX 3060, 12288 MiB, 550.54.15\n",
    ]

    def fake_ok(*args, **kwargs):
        assert kwargs.get("shell") is False
        query = next(arg for arg in args[0] if arg.startswith("--query-gpu="))
        assert query == "--query-gpu=index,name,memory.total,driver_version"
        return subprocess.CompletedProcess(args=args[0], returncode=0, stdout=outputs.pop(0), stderr="")

    monkeypatch.setattr(hardware.subprocess, "run", fake_ok)
    indexed = hardware.detect_nvidia_gpus()
    assert indexed == [
        hardware.GpuInfo(index=0, name="NVIDIA T4", memory_total="15360 MiB", driver_version="550.54.15"),
        hardware.GpuInfo(index=1, name="NVIDIA T4", memory_total="15360 MiB", driver_version="550.54.15"),
    ]

    monkeypatch.setattr(hardware.subprocess, "run", fake_ok)
    legacy = hardware.detect_nvidia_gpus()
    assert legacy == [hardware.GpuInfo(index=None, name="NVIDIA GeForce RTX 3060", memory_total="12288 MiB", driver_version="550.54.15")]


def test_detect_nvidia_gpus_preserves_blank_fields_as_none(monkeypatch):
    import subprocess

    monkeypatch.setattr(hardware, "which_tool", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        hardware.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=args[0], returncode=0, stdout="0,NVIDIA T4,,\n", stderr=""),
    )
    assert hardware.detect_nvidia_gpus() == [hardware.GpuInfo(index=0, name="NVIDIA T4", memory_total=None, driver_version=None)]


def _doctor_report(
    *,
    gpus=None,
    cuda_available=False,
    recommended_profile="cpu_development",
    gpu_validation_status="PENDING_GPU_VALIDATION",
):
    return hardware.DoctorReport(
        os="Linux",
        arch="x86_64",
        python_version="3.11.16",
        cpu_cores=8,
        ram_bytes=16 * 1024**3,
        disk_free_bytes=50 * 1024**3,
        gpus=gpus or [],
        torch_cuda={"installed": True, "cuda_available": cuda_available, "version": "2.4", "cuda_version": "12.1"},
        tools={},
        recommended_profile=recommended_profile,
        gpu_validation_status=gpu_validation_status,
    )


def test_doctor_report_gpu_readiness_tiers():
    assert _doctor_report().gpu_readiness == "cpu_only"
    assert _doctor_report(cuda_available=True).gpu_readiness == "cpu_only"
    assert _doctor_report(gpus=[hardware.GpuInfo(name="NVIDIA T4")], cuda_available=True).gpu_readiness == "cuda_available_deps_missing"
    assert _doctor_report(gpus=[hardware.GpuInfo(name="NVIDIA T4")], cuda_available=False).gpu_readiness == "cpu_only"
    assert _doctor_report(
        gpus=[hardware.GpuInfo(name="NVIDIA T4")],
        cuda_available=True,
        recommended_profile="local_gpu",
        gpu_validation_status="ready",
    ).gpu_readiness == "gpu_ready"


def test_inspect_environment_gpu_ready_requires_ns_train_and_ns_eval(monkeypatch):
    monkeypatch.setattr(hardware, "detect_nvidia_gpus", lambda: [hardware.GpuInfo(index=0, name="NVIDIA T4", memory_total="15360 MiB")])
    monkeypatch.setattr(hardware, "detect_torch_cuda", lambda: {"installed": True, "cuda_available": True, "version": "2.4.1+cu121", "cuda_version": "12.1"})
    monkeypatch.setattr(hardware, "_probe_tool_version", lambda name, path: f"{name} 1.0")
    monkeypatch.setattr(hardware, "detect_package_version", lambda name: None)

    def tools_with(available_names):
        def fake_which(name):
            return f"/usr/bin/{name}" if name in available_names else None

        monkeypatch.setattr(hardware, "which_tool", fake_which)
        return hardware.inspect_environment()

    report = tools_with({"ns-train"})
    assert report.recommended_profile == "cpu_development"
    assert report.gpu_validation_status == "PENDING_GPU_VALIDATION"
    assert report.gpu_readiness == "cuda_available_deps_missing"

    report = tools_with({"ns-train", "ns-eval"})
    assert report.recommended_profile == "local_gpu"
    assert report.gpu_validation_status == "ready"
    assert report.gpu_readiness == "gpu_ready"


def test_inspect_environment_populates_versions_without_fabricating_missing_values(monkeypatch):
    monkeypatch.setattr(hardware, "detect_nvidia_gpus", lambda: [])
    monkeypatch.setattr(
        hardware,
        "detect_torch_cuda",
        lambda: {"installed": True, "cuda_available": False, "version": "2.4.1+cpu", "cuda_version": None},
    )
    monkeypatch.setattr(hardware, "which_tool", lambda name: None)
    packages = {"nerfstudio": "1.1.5", "gsplat": None}
    monkeypatch.setattr(hardware, "detect_package_version", lambda name: packages.get(name))

    report = hardware.inspect_environment()
    assert report.torch_version == "2.4.1+cpu"
    assert report.cuda_runtime_version is None
    assert report.nerfstudio_version == "1.1.5"
    assert report.gsplat_version is None


def test_detect_package_version_returns_none_when_missing_and_real_version_when_installed():
    assert hardware.detect_package_version("definitely-not-a-package") is None
    version = hardware.detect_package_version("pydantic")
    assert isinstance(version, str) and version


def test_doctor_json_includes_new_fields_and_human_output_prints_readiness(monkeypatch):
    from typer.testing import CliRunner
    from scene_engine.cli.main import app

    monkeypatch.setattr("scene_engine.cli.main.inspect_environment", lambda storage_path=".": _doctor_report())
    runner = CliRunner()
    json_result = runner.invoke(app, ["doctor", "--json"])
    assert json_result.exit_code == 0
    payload = __import__("json").loads(json_result.stdout)
    assert payload["torch_version"] is None
    assert payload["cuda_runtime_version"] is None
    assert payload["nerfstudio_version"] is None
    assert payload["gsplat_version"] is None
    assert "gpu_readiness" not in payload or payload["gpu_readiness"] == "cpu_only"

    human_result = runner.invoke(app, ["doctor"])
    assert human_result.exit_code == 0
    assert "gpu_readiness" in human_result.output.lower() or "GPU Readiness" in human_result.output

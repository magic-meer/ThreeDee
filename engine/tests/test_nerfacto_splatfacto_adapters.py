import json
from pathlib import Path

import pytest
from scene_engine.contracts.job import JobSpec
from scene_engine.contracts.result import ResultManifest
from scene_engine.hardware import DoctorReport, GpuInfo, ToolStatus
from scene_engine.methods.base import run_job
from scene_engine.methods.nerfacto import NerfactoMethod
from scene_engine.methods.splatfacto import SplatfactoMethod


def _cpu_report() -> DoctorReport:
    return DoctorReport(
        os="Linux", arch="x86_64", python_version="3.11.16",
        cpu_cores=8, ram_bytes=16 * 1024**3, disk_free_bytes=50 * 1024**3,
        gpus=[], torch_cuda={"installed": True, "cuda_available": False, "version": "2.4"},
        tools={"ns-train": ToolStatus(available=False), "ns-eval": ToolStatus(available=False), "ns-export": ToolStatus(available=False)},
        recommended_profile="cpu_development",
        gpu_validation_status="PENDING_GPU_VALIDATION",
    )


def test_nerfacto_and_splatfacto_refuse_cpu_host_and_write_pending_gpu_manifest(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.base.inspect_environment", _cpu_report)
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset_manifest.json").write_text('{"schema_version":"1.0","dataset_id":"d1","source_type":"images","coordinate_convention":"opengl","camera_model":"OPENCV","total_input_frames":2,"retained_frames":2,"rejected_frames":0,"images":[],"train_split":["a.png"],"eval_split":["b.png"]}')
    for method in ("nerfacto", "splatfacto"):
        out = tmp_path / f"run_{method}"
        job = JobSpec(
            job_id=f"j-{method}", project_id="p1", dataset_id="d1",
            method=method, dataset_path=str(ds), output_dir=str(out),
            device_policy="cpu_development",
        )
        res = run_job(job)
        assert res.status == "PENDING_GPU_VALIDATION"
        assert res.is_mock is False
        assert (out / "result_manifest.json").exists()


def test_nerfacto_and_splatfacto_build_arg_lists_without_shell(tmp_path: Path):
    for cls, name in [(NerfactoMethod, "nerfacto"), (SplatfactoMethod, "splatfacto")]:
        job = JobSpec(
            job_id="j1", project_id="p1", dataset_id="d1", method=name,
            dataset_path=str(tmp_path / "ds"), output_dir=str(tmp_path / "out"),
            device_policy="local_gpu",
        )
        cmd = cls().build_train_command(job)
        assert isinstance(cmd, list)
        assert cmd[0] == "ns-train"
        assert name in cmd


def _gpu_report() -> DoctorReport:
    return DoctorReport(
        os="Linux", arch="x86_64", python_version="3.11.16",
        cpu_cores=8, ram_bytes=16 * 1024**3, disk_free_bytes=50 * 1024**3,
        gpus=[GpuInfo(name="NVIDIA RTX 4090", memory_total="24 GiB", driver_version="550.0")],
        torch_cuda={"installed": True, "cuda_available": True, "version": "2.4", "cuda_version": "12.1"},
        tools={
            "ns-train": ToolStatus(available=True, path="/usr/bin/ns-train"),
            "ns-eval": ToolStatus(available=True, path="/usr/bin/ns-eval"),
            "ns-export": ToolStatus(available=True, path="/usr/bin/ns-export"),
        },
        recommended_profile="local_gpu",
        gpu_validation_status="ready",
    )


def test_local_gpu_validate_and_build_train_command_for_both_adapters(tmp_path: Path):
    ds = tmp_path / "ds"
    ds.mkdir()
    for cls, name in [(NerfactoMethod, "nerfacto"), (SplatfactoMethod, "splatfacto")]:
        job = JobSpec(
            job_id="j-gpu", project_id="p1", dataset_id="d1", method=name,
            dataset_path=str(ds), output_dir=str(tmp_path / f"out_{name}"),
            device_policy="local_gpu",
        )
        method = cls()
        validation = method.validate(job, _gpu_report())
        assert validation.valid is True, validation.errors
        command = method.build_train_command(job)
        assert isinstance(command, list)
        assert command[0] == "ns-train"
        assert name in command
        assert command[command.index("--data") + 1] == str(ds.resolve())
        assert command[command.index("--output-dir") + 1] == str((tmp_path / f"out_{name}").resolve())


def test_cpu_guard_failure_code_is_pending_gpu_validation(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.base.inspect_environment", _cpu_report)
    ds = tmp_path / "ds"; ds.mkdir()
    job = JobSpec(job_id="j-cpu", project_id="p", dataset_id="d", method="nerfacto", dataset_path=str(ds), output_dir=str(tmp_path / "out"), device_policy="cpu_development")
    result = run_job(job)
    assert result.status == "PENDING_GPU_VALIDATION"
    assert result.failure is not None
    assert result.failure.code == "PENDING_GPU_VALIDATION"
    persisted = json.loads((tmp_path / "out" / "result_manifest.json").read_text())
    assert persisted["failure"]["code"] == "PENDING_GPU_VALIDATION"


def test_failed_docker_run_does_not_return_stale_result_manifest(tmp_path: Path, monkeypatch):
    from scene_engine.runtime.external import ExternalEngineConfig, run_external_job
    import scene_engine.runtime.external as external

    ds = tmp_path / "ds"; ds.mkdir(); out = tmp_path / "out"; out.mkdir()
    job = JobSpec(job_id="j-docker", project_id="p", dataset_id="d", method="nerfacto", dataset_path=str(ds), output_dir=str(out), device_policy="external_engine")
    stale = ResultManifest(job_id=job.job_id, method=job.method, status="completed", is_mock=False)
    (out / "result_manifest.json").write_text(stale.model_dump_json(), encoding="utf-8")

    monkeypatch.setattr(external.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(external, "_run", lambda command, timeout: type("Proc", (), {"returncode": 1, "stdout": "", "stderr": "docker failed"})())
    result = run_external_job(job, ExternalEngineConfig(mode="docker", image="scene-engine-gpu"))
    assert result.status == "failed"
    assert result.failure is not None
    assert "docker failed" in result.failure.message
    assert result.job_id == job.job_id


def test_malformed_external_env_port_and_timeout_are_clear_errors(monkeypatch):
    from scene_engine.runtime.external import external_engine_config_from_env

    with pytest.raises(ValueError, match="SCENE_ENGINE_SSH_PORT"):
        external_engine_config_from_env({"SCENE_ENGINE_SSH_HOST": "gpu", "SCENE_ENGINE_SSH_PORT": "abc"})
    with pytest.raises(ValueError, match="SCENE_ENGINE_EXTERNAL_TIMEOUT"):
        external_engine_config_from_env({"SCENE_ENGINE_SSH_HOST": "gpu", "SCENE_ENGINE_EXTERNAL_TIMEOUT": "not-a-number"})
    with pytest.raises(ValueError, match="SCENE_ENGINE_SSH_PORT"):
        external_engine_config_from_env({"SCENE_ENGINE_SSH_HOST": "gpu", "SCENE_ENGINE_SSH_PORT": "0"})


def test_ssh_host_and_user_reject_leading_option_injection(tmp_path: Path, monkeypatch):
    from scene_engine.runtime.external import ExternalEngineConfig, run_external_job
    import scene_engine.runtime.external as external

    ds = tmp_path / "ds"; ds.mkdir(); out = tmp_path / "out"; out.mkdir()
    job = JobSpec(job_id="j-ssh", project_id="p", dataset_id="d", method="nerfacto", dataset_path=str(ds), output_dir=str(out), device_policy="external_engine")
    monkeypatch.setattr(external, "_executable", lambda name, display: "/usr/bin/ssh")
    called = False

    def fake_run(command, timeout):
        nonlocal called
        called = True
        return type("Proc", (), {"returncode": 1, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(external, "_run", fake_run)
    with pytest.raises(ValueError, match="host"):
        run_external_job(job, ExternalEngineConfig(mode="ssh", host="-oProxyCommand=touch /tmp/pwned"))
    with pytest.raises(ValueError, match="user"):
        run_external_job(job, ExternalEngineConfig(mode="ssh", host="gpu", user="-F"))
    assert called is False


def test_malformed_external_job_config_has_clear_configuration_errors(tmp_path: Path):
    from scene_engine.runtime.external import external_engine_config_from_job

    def make(extra: dict[str, object]) -> JobSpec:
        return JobSpec(job_id="j", project_id="p", dataset_id="d", method="nerfacto", dataset_path=str(tmp_path), output_dir=str(tmp_path / "out"), device_policy="external_engine", config={"external_engine": {"mode": "docker", "image": "img", **extra}})

    with pytest.raises(ValueError, match="timeout"):
        external_engine_config_from_job(make({"timeout": "not-a-number"}))
    with pytest.raises(ValueError, match="timeout"):
        external_engine_config_from_job(make({"timeout": 1.5}))
    ssh_job = JobSpec(job_id="j", project_id="p", dataset_id="d", method="nerfacto", dataset_path=str(tmp_path), output_dir=str(tmp_path / "out"), device_policy="external_engine", config={"external_engine": {"mode": "ssh", "host": "gpu", "port": "abc"}})
    with pytest.raises(ValueError, match="port"):
        external_engine_config_from_job(ssh_job)

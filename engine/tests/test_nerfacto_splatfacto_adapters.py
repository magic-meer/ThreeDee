import json
from pathlib import Path
from scene_engine.contracts.job import JobSpec
from scene_engine.hardware import DoctorReport, ToolStatus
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

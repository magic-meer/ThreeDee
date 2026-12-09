"""Tests for engine contracts, atomic JSON I/O, schema export, and scene-engine CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from scene_engine.cli.main import app
from scene_engine.contracts import (
    Artifact,
    ColmapSummary,
    DatasetManifest,
    EvaluationReport,
    FailureInfo,
    FrameSelectionStats,
    HardwareInfo,
    ImageEntry,
    JobSpec,
    MetricRecord,
    ResultManifest,
    TrainingSummary,
    ValidationReport,
    atomic_write_json,
    export_json_schemas,
)
from scene_engine.hardware import DoctorReport, GpuInfo, ToolStatus


def test_job_spec_round_trip_and_traversal_rejection():
    job = JobSpec(
        job_id="job-1",
        project_id="proj-1",
        dataset_id="ds-1",
        method="tiny_nerf",
        dataset_path="storage/datasets/ds-1",
        output_dir="storage/runs/job-1",
        device_policy="cpu_development",
    )
    loaded = JobSpec.model_validate_json(job.model_dump_json())
    assert loaded.schema_version == "1.0"
    assert loaded.method == "tiny_nerf"

    with pytest.raises(ValidationError):
        JobSpec(
            job_id="job-1",
            project_id="proj-1",
            dataset_id="ds-1",
            method="tiny_nerf",
            dataset_path="../escape",
            output_dir="storage/runs/job-1",
            device_policy="cpu_development",
        )

    with pytest.raises(ValidationError):
        JobSpec(
            job_id="job-1",
            project_id="proj-1",
            dataset_id="ds-1",
            method="tiny_nerf",
            dataset_path="storage/datasets/ds-1",
            output_dir="storage\\..\\escape",
            device_policy="cpu_development",
        )


def test_result_manifest_preserves_none_metrics_and_is_mock_flag():
    res = ResultManifest(
        job_id="job-1",
        method="nerfacto",
        status="failed",
        is_mock=False,
        metrics={"psnr": MetricRecord(name="psnr", value=None, unit="dB", split="eval")},
        failure=FailureInfo(code="NO_GPU", message="CUDA GPU unavailable"),
    )
    data = json.loads(res.model_dump_json())
    assert data["metrics"]["psnr"]["value"] is None
    assert data["is_mock"] is False

    default_res = ResultManifest(job_id="job-2", method="mock", status="completed")
    assert default_res.is_mock is False

    with pytest.raises(ValidationError):
        MetricRecord(name="psnr", value=math.nan, unit="dB", split="eval")


def test_atomic_write_json_leaves_no_temp_files(tmp_path: Path):
    target = tmp_path / "manifest.json"
    atomic_write_json(target, {"status": "ok", "count": 1})
    atomic_write_json(target, {"status": "ok", "count": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "ok", "count": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_dataset_and_hardware_contracts_round_trip():
    manifest = DatasetManifest(
        dataset_id="ds-1",
        project_id="proj-1",
        source_type="prepared_dataset",
        dataset_path="storage/datasets/ds-1",
        transforms_path="storage/datasets/ds-1/transforms.json",
        ready=True,
        image_count=1,
        uniform_width=800,
        uniform_height=600,
        images=[ImageEntry(relative_path="images/frame_0001.png", width=800, height=600, split="train")],
        frame_selection=FrameSelectionStats(extracted_count=2, rejected_count=1, retained_count=1),
        colmap=ColmapSummary(executed=True, succeeded=True, registered_images=1, total_images=1),
        validation=ValidationReport(valid=True, source_type="prepared_dataset", image_count=1, has_poses=True),
    )
    loaded = DatasetManifest.model_validate_json(manifest.model_dump_json())
    assert loaded.ready is True
    assert loaded.images[0].relative_path == "images/frame_0001.png"

    doctor_report = DoctorReport(
        os="Linux",
        arch="x86_64",
        python_version="3.11.16",
        cpu_cores=12,
        ram_bytes=8_000_000_000,
        disk_free_bytes=50_000_000_000,
        gpus=[GpuInfo(name="Mock GPU", memory_total="8192 MiB", driver_version="550.0")],
        torch_cuda={"installed": False, "cuda_available": False, "version": None, "cuda_version": None},
        tools={"ffmpeg": ToolStatus(available=False)},
        recommended_profile="cpu_development",
        gpu_validation_status="PENDING_GPU_VALIDATION",
    )
    hw_info = HardwareInfo.from_doctor_report(doctor_report, device="cpu")
    assert hw_info.recommended_profile == "cpu_development"
    assert hw_info.gpu_validation_status == "PENDING_GPU_VALIDATION"
    assert hw_info.device == "cpu"

    eval_report = EvaluationReport(
        job_id="job-1",
        method="tiny_nerf",
        metrics={"psnr": MetricRecord(name="psnr", value=24.5, unit="dB", split="eval")},
        renders=[Artifact(kind="render", relative_path="renders/eval_000.png")],
    )
    summary = TrainingSummary(total_steps=100, completed_steps=100, final_loss=0.02)
    assert eval_report.metrics["psnr"].value == 24.5
    assert summary.completed_steps == 100


def test_export_json_schemas_writes_all_contracts(tmp_path: Path):
    exported = export_json_schemas(tmp_path)
    names = [p.name for p in exported]
    assert names == [
        "job.schema.json",
        "dataset_manifest.schema.json",
        "result_manifest.schema.json",
    ]
    for path in exported:
        schema = json.loads(path.read_text(encoding="utf-8"))
        assert schema["type"] == "object"
        assert "properties" in schema


def test_cli_doctor_outputs_valid_json():
    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["recommended_profile"] in {"local_gpu", "cpu_development"}
    assert "gpu_validation_status" in payload


def test_cli_evaluate_writes_null_preserving_report(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    result = ResultManifest(
        job_id="job-1",
        method="tiny_nerf",
        status="completed",
        is_mock=False,
        metrics={"psnr": MetricRecord(name="psnr", value=22.5, unit="dB", split="eval")},
    )
    (run_dir / "result_manifest.json").write_text(result.model_dump_json(), encoding="utf-8")

    runner = CliRunner()
    cli_result = runner.invoke(app, ["evaluate", "--run", str(run_dir), "--json"])
    assert cli_result.exit_code == 0
    payload = json.loads(cli_result.stdout)
    assert payload["metrics"]["psnr"]["value"] == 22.5
    assert payload["metrics"]["ssim"]["value"] is None
    assert payload["metrics"]["lpips"]["value"] is None
    report_path = run_dir / "evaluation_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["metrics"]["lpips"]["value"] is None


def test_relative_path_fields_reject_rooted_and_traversal_paths(tmp_path: Path):
    from scene_engine.contracts.dataset import ImageEntry
    from scene_engine.contracts.result import Artifact

    for bad in ("/etc/passwd", "C:\\Windows\\system32", "../escape.png"):
        with pytest.raises(ValidationError):
            ImageEntry(relative_path=bad, width=10, height=10)
        with pytest.raises(ValidationError):
            Artifact(kind="render", relative_path=bad)

    with pytest.raises(ValueError):
        atomic_write_json(tmp_path / "nan.json", {"bad": float("nan")})

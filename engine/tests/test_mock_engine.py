"""Acceptance tests for the method contract and deterministic mock engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scene_engine.cli.main import app
from scene_engine.contracts.dataset import ValidationReport
from scene_engine.contracts.job import JobSpec
from scene_engine.contracts.result import FailureInfo, ResultManifest
from scene_engine.methods.base import get_method, register_method, run_job
from scene_engine.methods.mock import MockMethod
from scene_engine.methods import base as methods_base

SYNTHETIC_MOCK_WARNING = "Synthetic mock engine output; not a real reconstruction."

_DATASET_MANIFEST = {
    "schema_version": "1.0",
    "dataset_id": "d1",
    "source_type": "images",
    "coordinate_convention": "opengl",
    "camera_model": "OPENCV",
    "total_input_frames": 2,
    "retained_frames": 2,
    "rejected_frames": 0,
    "images": [],
    "train_split": ["a.png"],
    "eval_split": ["b.png"],
}


def _make_dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset_manifest.json").write_text(json.dumps(_DATASET_MANIFEST))
    return ds


def _make_job(ds: Path, out: Path, job_id: str = "j-mock") -> JobSpec:
    return JobSpec(
        job_id=job_id,
        project_id="p1",
        dataset_id="d1",
        method="mock",
        dataset_path=str(ds),
        output_dir=str(out),
        device_policy="cpu_development",
    )


def _restore_mock_method():
    register_method("mock", MockMethod)


def test_mock_method_writes_is_mock_manifest_and_artifacts(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_mock"
    job = _make_job(ds, out)
    result = run_job(job)
    assert result.status == "completed"
    assert result.is_mock is True
    assert (out / "result_manifest.json").exists()
    assert len(result.artifacts) >= 1


def test_cli_run_mock_and_inspect(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_cli"
    runner = CliRunner()
    res = runner.invoke(app, ["run", "--method", "mock", "--data", str(ds), "--output", str(out)])
    assert res.exit_code == 0
    insp = runner.invoke(app, ["inspect", "--run", str(out), "--json"])
    assert insp.exit_code == 0
    data = json.loads(insp.stdout)
    assert data["is_mock"] is True
    assert data["status"] == "completed"


def test_mock_method_tags_artifacts_and_warnings_as_synthetic_mock_ci_only(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_tagged"
    result = run_job(_make_job(ds, out))

    assert result.is_mock is True
    assert SYNTHETIC_MOCK_WARNING in result.warnings
    assert any("CI only" in warning for warning in result.warnings)
    assert result.artifacts, "mock run must produce at least one artifact"
    for artifact in result.artifacts:
        assert artifact.metadata.get("synthetic_mock") is True
        assert artifact.metadata.get("ci_only") is True
        artifact_path = out / artifact.relative_path
        assert artifact_path.exists(), f"artifact not written: {artifact.relative_path}"


def test_mock_render_is_a_deterministic_png(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    run_job(_make_job(ds, out_a, job_id="j-a"))
    run_job(_make_job(ds, out_b, job_id="j-b"))

    pngs_a = sorted(out_a.rglob("*.png"))
    pngs_b = sorted(out_b.rglob("*.png"))
    assert pngs_a, "no synthetic PNG render written"
    rel_a = [p.relative_to(out_a) for p in pngs_a]
    rel_b = [p.relative_to(out_b) for p in pngs_b]
    assert rel_a == rel_b
    for rel in rel_a:
        assert (out_a / rel).read_bytes() == (out_b / rel).read_bytes()
        assert (out_a / rel).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_run_job_writes_job_and_result_manifest_atomically_on_failure(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_failed"

    class FailingMethod:
        name = "mock"

        def validate(self, job, env):
            raise RuntimeError("boom")

        def train(self, job, callbacks):
            raise AssertionError("unreachable")

        def evaluate(self, job, result):
            raise AssertionError("unreachable")

        def export(self, job, result, output_dir):
            raise AssertionError("unreachable")

    register_method("mock", FailingMethod)
    try:
        result = run_job(_make_job(ds, out, job_id="j-fail"))
    finally:
        _restore_mock_method()

    assert result.status == "failed"
    assert result.failure is not None
    assert result.failure.message
    assert result.is_mock is True

    job_path = out / "job.json"
    result_path = out / "result_manifest.json"
    assert job_path.exists()
    assert result_path.exists()
    persisted_job = JobSpec.model_validate_json(job_path.read_text(encoding="utf-8"))
    persisted_result = ResultManifest.model_validate_json(result_path.read_text(encoding="utf-8"))
    assert persisted_job.job_id == "j-fail"
    assert persisted_result.status == "failed"
    assert persisted_result.job_id == "j-fail"
    leftovers = [p for p in out.iterdir() if p.suffix == ".tmp"]
    assert not leftovers


def _pending_gpu_method(validation: ValidationReport):
    class PendingGpuMethod:
        name = "mock"

        def validate(self, job, env):
            return validation

        def train(self, job, callbacks):
            raise AssertionError("train must not run when validation fails")

        def evaluate(self, job, result):
            raise AssertionError("unreachable")

        def export(self, job, result, output_dir):
            raise AssertionError("unreachable")

    return PendingGpuMethod


@pytest.mark.parametrize(
    "validation",
    [
        ValidationReport(valid=False, errors=["PENDING_GPU_VALIDATION: no CUDA GPU detected"]),
        ValidationReport(
            valid=False,
            errors=["no CUDA GPU detected"],
            details={"gpu_validation_status": "PENDING_GPU_VALIDATION"},
        ),
    ],
)
def test_run_job_marks_pending_gpu_validation_from_validation_errors_and_details(
    tmp_path: Path, validation: ValidationReport
):
    ds = _make_dataset(tmp_path)
    register_method("mock", _pending_gpu_method(validation))
    try:
        out = tmp_path / "run_pending"
        result = run_job(_make_job(ds, out, job_id="j-pending"))
    finally:
        _restore_mock_method()

    assert result.status == "PENDING_GPU_VALIDATION"
    assert (out / "job.json").exists()
    assert (out / "result_manifest.json").exists()
    persisted = ResultManifest.model_validate_json((out / "result_manifest.json").read_text(encoding="utf-8"))
    assert persisted.status == "PENDING_GPU_VALIDATION"


def test_run_job_validation_failure_without_pending_marker_is_failed(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    validation = ValidationReport(valid=False, errors=["dataset has no images"])
    register_method("mock", _pending_gpu_method(validation))
    try:
        out = tmp_path / "run_invalid"
        result = run_job(_make_job(ds, out, job_id="j-invalid"))
    finally:
        _restore_mock_method()

    assert result.status == "failed"
    assert result.failure is not None
    assert "dataset has no images" in result.failure.message
    assert (out / "result_manifest.json").exists()


def _failed_train_method(failure: FailureInfo, calls: list[str] | None = None):
    class FailedTrainMethod:
        name = "mock"

        def validate(self, job, env):
            if calls is not None:
                calls.append("validate")
            return ValidationReport(valid=True)

        def train(self, job, callbacks):
            if calls is not None:
                calls.append("train")
            return ResultManifest(
                job_id=job.job_id,
                method="mock",
                status="failed",
                is_mock=True,
                failure=failure,
            )

        def evaluate(self, job, result):
            if calls is not None:
                calls.append("evaluate")
            raise AssertionError("evaluate must not run when train did not complete")

        def export(self, job, result, output_dir):
            if calls is not None:
                calls.append("export")
            raise AssertionError("export must not run when train did not complete")

    return FailedTrainMethod


def test_run_job_skips_evaluate_and_export_when_train_returns_failed(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_train_failed"
    calls: list[str] = []
    failure = FailureInfo(code="TRAINING_FAILED", message="training failed", details={"step": 3})
    register_method("mock", _failed_train_method(failure, calls))
    try:
        result = run_job(_make_job(ds, out, job_id="j-train-failed"))
    finally:
        _restore_mock_method()

    assert result.status == "failed"
    assert result.failure is not None
    assert result.failure.code == "TRAINING_FAILED"
    assert calls == ["validate", "train"]
    persisted = ResultManifest.model_validate_json((out / "result_manifest.json").read_text(encoding="utf-8"))
    assert persisted.status == "failed"
    assert persisted.failure is not None
    assert persisted.failure.code == "TRAINING_FAILED"


def test_cli_run_failed_exits_1_and_prints_failure_details(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_cli_failed"
    failure = FailureInfo(code="NO_GPU", message="CUDA GPU unavailable", details={"reason": "no_cuda"})
    register_method("mock", _failed_train_method(failure))
    try:
        runner = CliRunner()
        res = runner.invoke(app, ["run", "--method", "mock", "--data", str(ds), "--output", str(out)])
    finally:
        _restore_mock_method()

    assert res.exit_code == 1
    assert "NO_GPU" in res.output
    assert "CUDA GPU unavailable" in res.output
    assert "no_cuda" in res.output


def test_method_callbacks_receive_indeterminate_progress_and_logs(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_callbacks"

    class RecordingCallbacks:
        def __init__(self):
            self.progress = []
            self.logs = []

        def on_progress(self, event):
            self.progress.append(event)

        def on_log(self, line):
            self.logs.append(line)

    _restore_mock_method()
    callbacks = RecordingCallbacks()
    result = run_job(_make_job(ds, out, job_id="j-callbacks"), callbacks)

    assert result.status == "completed"
    assert callbacks.logs
    assert callbacks.progress
    assert callbacks.progress[0].indeterminate is True


def test_run_job_includes_structured_exception_details(tmp_path: Path):
    ds = _make_dataset(tmp_path)
    out = tmp_path / "run_exception_details"
    exception_details = {"reason": "cuda_error", "step": 3, "device": "cpu"}

    class DetailedError(RuntimeError):
        def __init__(self, message: str, details: dict[str, object]):
            super().__init__(message)
            self.details = details

    class FailingMethod:
        name = "mock"

        def validate(self, job, env):
            return ValidationReport(valid=True)

        def train(self, job, callbacks):
            raise DetailedError("training failed", exception_details)

        def evaluate(self, job, result):
            raise AssertionError("unreachable")

        def export(self, job, result, output_dir):
            raise AssertionError("unreachable")

    register_method("mock", FailingMethod)
    try:
        result = run_job(_make_job(ds, out, job_id="j-exception-details"))
    finally:
        _restore_mock_method()

    assert result.status == "failed"
    assert result.failure is not None
    assert result.failure.details["exception_details"] == exception_details


def test_get_method_normalizes_dashes_to_underscores(monkeypatch):
    class AliasMethod(MockMethod):
        name = "alias_method"

    monkeypatch.setitem(methods_base._METHOD_REGISTRY, "alias_method", AliasMethod)
    resolved = get_method("alias-method")
    assert isinstance(resolved, AliasMethod)
    assert get_method("alias_method").name == "alias_method"

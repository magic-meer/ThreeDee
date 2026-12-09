"""Deterministic synthetic reconstruction method for CI only."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from scene_engine.contracts import Artifact, EvaluationReport, JobSpec, ResultManifest, ValidationReport
from scene_engine.contracts.result import TrainingSummary
from scene_engine.hardware import DoctorReport
from scene_engine.methods.base import MethodCallbacks, ProgressEvent, register_method

SYNTHETIC_MOCK_WARNING = "Synthetic mock engine output; not a real reconstruction."
SYNTHETIC_MOCK_CI_WARNING = "Synthetic mock outputs are for CI only."
MOCK_WARNINGS = [SYNTHETIC_MOCK_WARNING, SYNTHETIC_MOCK_CI_WARNING]

_RENDER_RELATIVE_PATH = "renders/mock_render.png"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class MockMethod:
    """Deterministic mock reconstruction method that never claims real output."""

    name = "mock"
    is_mock = True

    def validate(self, job: JobSpec, env: DoctorReport) -> ValidationReport:
        return ValidationReport(
            valid=True,
            dataset_path=job.dataset_path,
            source_type="prepared_dataset",
            warnings=list(MOCK_WARNINGS),
        )

    def train(self, job: JobSpec, callbacks: MethodCallbacks) -> ResultManifest:
        started_at = _now()
        callbacks.on_log(SYNTHETIC_MOCK_WARNING)
        callbacks.on_log(SYNTHETIC_MOCK_CI_WARNING)
        callbacks.on_progress(
            ProgressEvent(
                stage="train",
                message=SYNTHETIC_MOCK_WARNING,
                step=None,
                total_steps=None,
                indeterminate=True,
                timestamp=_now(),
            )
        )
        finished_at = _now()
        return ResultManifest(
            job_id=job.job_id,
            method="mock",
            status="completed",
            is_mock=True,
            started_at=started_at,
            finished_at=finished_at,
            training_summary=TrainingSummary(
                started_at=started_at,
                finished_at=finished_at,
                duration_seconds=0.0,
                extra={"synthetic_mock": True, "ci_only": True},
            ),
            warnings=list(MOCK_WARNINGS),
        )

    def evaluate(self, job: JobSpec, result: ResultManifest) -> EvaluationReport:
        return EvaluationReport(
            job_id=job.job_id,
            method="mock",
            metrics={},
            renders=[],
            warnings=list(MOCK_WARNINGS),
        )

    def export(self, job: JobSpec, result: ResultManifest, output_dir: Path) -> list[Artifact]:
        render_path = Path(output_dir) / _RENDER_RELATIVE_PATH
        render_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (4, 4), (32, 64, 96))
        image.save(render_path, format="PNG")
        return [
            Artifact(
                kind="render",
                relative_path=_RENDER_RELATIVE_PATH,
                mime_type="image/png",
                size_bytes=render_path.stat().st_size,
                metadata={
                    "synthetic_mock": True,
                    "ci_only": True,
                    "warning": SYNTHETIC_MOCK_WARNING,
                    "tag": SYNTHETIC_MOCK_CI_WARNING,
                },
            )
        ]


register_method("mock", MockMethod)

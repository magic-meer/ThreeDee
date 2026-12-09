import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from scene_engine.contracts.result import MetricRecord, ResultManifest
from scene_engine.evaluation.image_metrics import compute_psnr, compute_ssim, evaluate_image_pairs
from scene_engine.evaluation.report import summarize_experiment_manifests


def test_psnr_ssim_and_unmeasured_lpips_stays_none(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.evaluation.image_metrics.compute_lpips", lambda *a, **kw: None)
    arr = np.full((32, 32, 3), 128, dtype=np.uint8)
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)
    assert compute_ssim(arr / 255.0, arr / 255.0) == pytest.approx(1.0, abs=1e-5)

    noisy = arr.copy()
    noisy[0, 0, 0] = 200
    assert 20.0 < compute_psnr(noisy / 255.0, arr / 255.0) < 60.0

    report = evaluate_image_pairs([(p1, p2)])
    assert report.metrics["ssim"].value == pytest.approx(1.0, abs=1e-5)
    assert report.metrics["lpips"].value is None


def test_evaluate_rejects_resolution_mismatch(tmp_path: Path):
    p1, p2 = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (32, 32)).save(p1)
    Image.new("RGB", (64, 64)).save(p2)
    with pytest.raises(ValueError, match="Resolution mismatch"):
        evaluate_image_pairs([(p1, p2)])


def test_summarize_experiment_manifests_keeps_null_and_is_mock_column(tmp_path: Path):
    m = ResultManifest(
        job_id="j1", method="tiny_nerf", status="completed", is_mock=False,
        metrics={"psnr": MetricRecord(name="psnr", value=22.5, unit="dB", split="eval")},
    )
    j_out = tmp_path / "summary.json"
    c_out = tmp_path / "summary.csv"
    summarize_experiment_manifests([m], j_out, c_out)
    rows = json.loads(j_out.read_text())
    assert rows[0]["is_mock"] is False
    assert rows[0]["ssim"] is None
    assert "is_mock" in c_out.read_text()

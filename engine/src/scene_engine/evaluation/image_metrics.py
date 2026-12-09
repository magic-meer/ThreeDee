"""Image fidelity metrics; unmeasured metrics remain None."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from scene_engine.contracts import EvaluationReport, MetricRecord

PSNR_EPSILON = 1e-12


def _array(value: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be a numpy array")
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _check_pair(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred_array = _array(pred, "pred")
    target_array = _array(target, "target")
    if pred_array.shape != target_array.shape:
        raise ValueError(f"Resolution mismatch: pred.shape={pred_array.shape}, target.shape={target_array.shape}")
    return pred_array, target_array


def compute_psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute PSNR for images in [0, 1], with finite epsilon for a perfect match."""
    pred_array, target_array = _check_pair(pred, target)
    mse = float(np.mean((pred_array - target_array) ** 2))
    if mse < 0.0 or not math.isfinite(mse):
        raise ValueError("MSE must be finite and non-negative")
    return -10.0 * math.log10(max(mse, PSNR_EPSILON))


def compute_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute SSIM for single-channel or channel-last images in [0, 1]."""
    pred_array, target_array = _check_pair(pred, target)
    if pred_array.ndim == 2:
        value = structural_similarity(pred_array, target_array, data_range=1.0)
    elif pred_array.ndim == 3:
        value = structural_similarity(pred_array, target_array, data_range=1.0, channel_axis=-1)
    else:
        raise ValueError(f"Expected a 2D or 3D image, got shape={pred_array.shape}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("SSIM output is not finite")
    return value


def _load_rgb_float(path: Path) -> np.ndarray:
    image_path = Path(path)
    if not image_path.is_file():
        raise ValueError(f"Image file not found: {image_path}")
    try:
        with Image.open(image_path) as source:
            rgb = source.convert("RGB")
            array = np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image: {image_path} ({exc})") from exc
    return np.asarray(array, dtype=np.float64)


def compute_lpips(pred_path: Path, target_path: Path, net: str = "alex") -> float | None:
    """Compute LPIPS if package/model is available; otherwise return None, never 0.0."""
    if net not in {"alex", "vgg", "squeeze"}:
        raise ValueError("net must be one of 'alex', 'vgg', 'squeeze'")
    pred_image = _load_rgb_float(pred_path)
    target_image = _load_rgb_float(target_path)
    if pred_image.shape != target_image.shape:
        raise ValueError(f"Resolution mismatch: pred.shape={pred_image.shape}, target.shape={target_image.shape}")

    try:
        import torch  # type: ignore[import-not-found]
        import lpips  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        pred_tensor = torch.from_numpy(pred_image.transpose(2, 0, 1)).unsqueeze(0).float() * 2.0 - 1.0
        target_tensor = torch.from_numpy(target_image.transpose(2, 0, 1)).unsqueeze(0).float() * 2.0 - 1.0
        loss_fn = lpips.LPIPS(net=net)
        with torch.no_grad():
            value = loss_fn(pred_tensor, target_tensor).item()
    except (OSError, RuntimeError, ValueError):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def evaluate_image_pairs(pairs: list[tuple[Path, Path]]) -> EvaluationReport:
    """Evaluate predicted/target image pairs with PSNR, SSIM, and optional LPIPS."""
    metrics: dict[str, MetricRecord] = {
        "psnr": MetricRecord(name="psnr", value=None, unit="dB", split="eval"),
        "ssim": MetricRecord(name="ssim", value=None, split="eval"),
        "lpips": MetricRecord(name="lpips", value=None, split="eval", metadata={"measured": False}),
    }
    warnings: list[str] = []
    if not pairs:
        warnings.append("No image pairs supplied; metrics remain unmeasured.")
        return EvaluationReport(job_id="image-pairs", method="tiny_nerf", metrics=metrics, warnings=warnings)

    psnr_values: list[float] = []
    ssim_values: list[float] = []
    lpips_values: list[float] = []
    for pred_path, target_path in pairs:
        pred = _load_rgb_float(pred_path)
        target = _load_rgb_float(target_path)
        if pred.shape != target.shape:
            raise ValueError(f"Resolution mismatch: pred={pred_path} target={target_path} shapes={pred.shape} vs {target.shape}")
        psnr_values.append(compute_psnr(pred, target))
        ssim_values.append(compute_ssim(pred, target))
        lpips_value = compute_lpips(pred_path, target_path)
        if lpips_value is not None:
            lpips_values.append(lpips_value)

    metrics["psnr"] = MetricRecord(name="psnr", value=float(np.mean(psnr_values)), unit="dB", split="eval", metadata={"measured": True, "num_pairs": len(pairs)})
    metrics["ssim"] = MetricRecord(name="ssim", value=float(np.mean(ssim_values)), split="eval", metadata={"measured": True, "num_pairs": len(pairs)})
    if lpips_values:
        metrics["lpips"] = MetricRecord(
            name="lpips",
            value=float(np.mean(lpips_values)),
            split="eval",
            metadata={"measured": True, "num_measured_pairs": len(lpips_values), "num_pairs": len(pairs)},
        )
        if len(lpips_values) < len(pairs):
            warnings.append("LPIPS unavailable for some pairs; only measured pairs contributed; no 0.0 placeholders.")
    else:
        metrics["lpips"] = MetricRecord(name="lpips", value=None, split="eval", metadata={"measured": False, "num_pairs": len(pairs)})
        warnings.append("LPIPS unavailable; value remains None.")
    return EvaluationReport(job_id="image-pairs", method="tiny_nerf", metrics=metrics, warnings=warnings)

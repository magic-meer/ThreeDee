"""Standalone Typer CLI for the isolated 3D scene reconstruction engine."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import typer

from scene_engine.contracts import DatasetManifest, JobSpec, ResultManifest, ValidationReport, atomic_write_json
from scene_engine.hardware import DoctorReport, inspect_environment
from scene_engine.methods.base import run_job
from scene_engine.preprocessing.dataset_adapter import load_nerf_synthetic_dataset, validate_dataset_dir
from scene_engine.preprocessing.image_validation import find_image_files, safe_extract_archive, validate_image_file

app = typer.Typer(
    name="scene-engine",
    help="Isolated 3D scene reconstruction engine CLI.",
    no_args_is_help=True,
)


def _print_doctor_human(report: DoctorReport) -> None:
    """Render a readable environment summary for interactive terminal use."""
    typer.echo(f"OS / Arch        : {report.os} ({report.arch})")
    typer.echo(f"Python           : {report.python_version}")
    typer.echo(f"CPU Cores        : {report.cpu_cores}")
    typer.echo(f"System RAM       : {report.ram_bytes} bytes")
    typer.echo(f"Disk Free        : {report.disk_free_bytes} bytes")
    if report.gpus:
        for gpu in report.gpus:
            typer.echo(
                f"GPU              : {gpu.name} "
                f"(VRAM={gpu.memory_total or 'unknown'}, driver={gpu.driver_version or 'unknown'})"
            )
    else:
        typer.echo("GPU              : none detected")
    typer.echo(
        f"PyTorch CUDA     : installed={report.torch_cuda.get('installed')}, "
        f"cuda_available={report.torch_cuda.get('cuda_available')}"
    )
    typer.echo("Tools            :")
    for name, status in report.tools.items():
        if status.available:
            typer.echo(f"  - {name:<15}: available ({status.path})")
        else:
            typer.echo(f"  - {name:<15}: missing")
    typer.echo(f"Profile          : {report.recommended_profile}")
    typer.echo(f"GPU Validation   : {report.gpu_validation_status}")
    typer.echo(f"gpu_readiness    : {report.gpu_readiness}")


def _print_validation_human(report: ValidationReport) -> None:
    """Render a readable dataset validation report."""
    typer.echo(f"valid       : {report.valid}")
    typer.echo(f"source_type : {report.source_type}")
    typer.echo(f"images      : {report.image_count}")
    typer.echo(f"has_poses   : {report.has_poses}")
    if report.uniform_width is not None and report.uniform_height is not None:
        typer.echo(f"dimensions  : {report.uniform_width}x{report.uniform_height}")
    for warning in report.warnings:
        typer.echo(f"warning     : {warning}")
    for error in report.errors:
        typer.echo(f"error       : {error}", err=True)


def _print_result_human(result: ResultManifest) -> None:
    """Render a reconstruction result manifest for interactive terminal use."""
    typer.echo(f"status    : {result.status}")
    typer.echo(f"method    : {result.method}")
    typer.echo(f"is_mock   : {result.is_mock}")
    typer.echo(f"job_id    : {result.job_id}")
    typer.echo(f"metrics   : {len(result.metrics)}")
    typer.echo(f"artifacts : {len(result.artifacts)}")
    for warning in result.warnings:
        typer.echo(f"warning   : {warning}")
    if result.failure is not None:
        typer.echo(f"failure   : {result.failure.code}: {result.failure.message}")
        if result.failure.details:
            typer.echo("details   : " + json.dumps(result.failure.details, indent=2))


@app.command("doctor")
def doctor(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable DoctorReport JSON.",
    ),
    storage_path: Path = typer.Option(
        Path("."),
        "--storage-path",
        help="Path checked for available disk space.",
    ),
) -> None:
    """Inspect OS, CPU, RAM, disk, NVIDIA GPU, PyTorch CUDA, and external CLI tools."""
    report = inspect_environment(storage_path=storage_path)
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _print_doctor_human(report)


@app.command("validate-dataset")
def validate_dataset(
    data: Path = typer.Option(
        ...,
        "--data",
        help="Path to an input dataset directory or image file.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Validate an input image, image folder, or prepared dataset."""
    try:
        if data.expanduser().is_file():
            width, height = validate_image_file(data.expanduser())
            report = ValidationReport(
                valid=True,
                dataset_path=str(data.expanduser().resolve()),
                source_type="images",
                image_count=1,
                uniform_width=width,
                uniform_height=height,
                has_poses=False,
            )
        else:
            report = validate_dataset_dir(data)
    except Exception as exc:
        report = ValidationReport(valid=False, errors=[str(exc)])
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _print_validation_human(report)
    if not report.valid:
        raise typer.Exit(code=1)


def _is_prepared_scene(source: Path) -> bool:
    if not source.is_dir():
        return False
    return any(
        (source / name).is_file()
        for name in ("transforms_train.json", "transforms_test.json", "transforms.json")
    )


def _is_zip_archive(source: Path) -> bool:
    if source.is_symlink() or not source.is_file():
        return False
    with source.open("rb") as handle:
        header = handle.read(4)
    return header.startswith(b"PK")


def _is_video(source: Path) -> bool:
    video_extensions = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts"}
    return source.is_file() and source.suffix.lower() in video_extensions


def _remove_created_directory_contents(path: Path, created_directory: bool) -> None:
    if not path.is_dir():
        return
    if created_directory:
        shutil.rmtree(path)
        return
    for child in path.iterdir():
        if child.is_symlink() or child.is_file():
            child.unlink(missing_ok=True)
        elif child.is_dir():
            shutil.rmtree(child)


def _prepare_unposed_frames(
    raw_frames: list[Path],
    output_dir: Path,
    *,
    source_type: str,
    source_label: str,
    max_frames: int | None,
) -> DatasetManifest:
    from scene_engine.camera.colmap import export_colmap_transforms, run_colmap_sfm
    from scene_engine.preprocessing.dataset_adapter import load_nerf_synthetic_dataset
    from scene_engine.preprocessing.frame_selection import select_frames

    if not raw_frames:
        raise ValueError("No validated input images found to prepare.")
    images_dir = output_dir / "images"
    images_dir_preexisted = images_dir.exists()
    if images_dir_preexisted:
        if images_dir.is_symlink():
            raise ValueError(f"Output images directory must not be a symlink: {images_dir}")
        if any(images_dir.iterdir()):
            raise ValueError(f"Output images directory is not empty: {images_dir}")

    transforms_path = output_dir / "transforms.json"
    transforms_preexisted = transforms_path.exists() or transforms_path.is_symlink()
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_preexisted = manifest_path.exists() or manifest_path.is_symlink()
    colmap_output_dir = output_dir / "colmap"
    try:
        retained, stats = select_frames(raw_frames, images_dir, max_frames=max_frames)
        if not retained:
            raise ValueError("No frames retained after validation/filtering; cannot run COLMAP.")
        colmap = run_colmap_sfm(images_dir, colmap_output_dir)
        export_colmap_transforms(colmap_output_dir, images_dir, output_dir)

        manifest = load_nerf_synthetic_dataset(output_dir, output_dir)
        manifest.source_type = source_type  # type: ignore[assignment]
        manifest.dataset_id = source_label or output_dir.name or "prepared"
        manifest.total_input_frames = stats.extracted_count
        manifest.retained_frames = len(retained)
        manifest.rejected_frames = stats.rejected_count
        manifest.frame_selection = stats
        manifest.colmap = colmap
        manifest.ready = manifest.ready and colmap.succeeded
        manifest.metadata.update({"retained_frames": len(retained)})
        atomic_write_json(manifest_path, manifest)
    except BaseException:
        _remove_created_directory_contents(images_dir, not images_dir_preexisted)
        if not transforms_preexisted:
            transforms_path.unlink(missing_ok=True)
        if not manifest_preexisted:
            manifest_path.unlink(missing_ok=True)
        raise
    return manifest


@app.command("prepare")
def prepare(
    input_path: Path = typer.Option(
        ...,
        "--input",
        help="Path to a prepared scene, image directory, image, ZIP archive, or video file.",
    ),
    output_path: Path = typer.Option(
        ...,
        "--output",
        help="Destination directory for the prepared dataset.",
    ),
    max_frames: int | None = typer.Option(
        None,
        "--max-frames",
        min=1,
        help="Optional target maximum number of retained frames.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Prepare raw video/images into a normalized dataset with camera metadata."""
    try:
        source_input = input_path.expanduser()
        if source_input.is_symlink():
            raise ValueError(f"Input symlinks are not accepted: {source_input}")
        source = source_input.resolve()
        if not source.exists():
            raise ValueError(f"Input path not found: {source}")

        destination_input = output_path.expanduser()
        if destination_input.is_symlink():
            raise ValueError(f"Output directory must not be a symlink: {destination_input}")
        output_dir = destination_input.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        if _is_prepared_scene(source):
            manifest = load_nerf_synthetic_dataset(source, output_dir, max_frames=max_frames)
        elif source.is_dir():
            raw_frames = find_image_files(source)
            for frame in raw_frames:
                validate_image_file(frame)
            manifest = _prepare_unposed_frames(
                raw_frames,
                output_dir,
                source_type="images",
                source_label=source.name or "images",
                max_frames=max_frames,
            )
        elif _is_zip_archive(source):
            extracted_root = output_dir / "extracted"
            extracted_root_preexisted = extracted_root.exists() or extracted_root.is_symlink()
            try:
                safe_extract_archive(source, extracted_root)
                raw_frames = find_image_files(extracted_root)
                for frame in raw_frames:
                    validate_image_file(frame)
                manifest = _prepare_unposed_frames(
                    raw_frames,
                    output_dir,
                    source_type="images",
                    source_label=source.stem or "archive",
                    max_frames=max_frames,
                )
            except BaseException:
                if not extracted_root_preexisted and extracted_root.is_dir() and not extracted_root.is_symlink():
                    shutil.rmtree(extracted_root)
                elif not extracted_root_preexisted and extracted_root.is_symlink():
                    extracted_root.unlink(missing_ok=True)
                raise
        elif _is_video(source):
            from scene_engine.preprocessing.video import DEFAULT_MAX_VIDEO_FRAMES, extract_video_frames

            raw_root = output_dir / "raw_frames"
            raw_root_preexisted = raw_root.exists() or raw_root.is_symlink()
            try:
                raw_frames = extract_video_frames(
                    source,
                    raw_root,
                    max_frames=max_frames if max_frames is not None else DEFAULT_MAX_VIDEO_FRAMES,
                )
                manifest = _prepare_unposed_frames(
                    raw_frames,
                    output_dir,
                    source_type="video",
                    source_label=source.stem or "video",
                    max_frames=max_frames,
                )
            except BaseException:
                if not raw_root_preexisted and raw_root.is_dir() and not raw_root.is_symlink():
                    shutil.rmtree(raw_root)
                elif not raw_root_preexisted and raw_root.is_symlink():
                    raw_root.unlink(missing_ok=True)
                raise
        elif source.is_file():
            validate_image_file(source)
            manifest = _prepare_unposed_frames(
                [source],
                output_dir,
                source_type="images",
                source_label=source.stem or "image",
                max_frames=max_frames,
            )
        else:
            raise ValueError(f"Unsupported input path: {source}")
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if json_output:
            typer.echo(json.dumps({"status": "failed", "error": message, "error_type": type(exc).__name__}, indent=2))
        else:
            typer.echo(f"prepare failed: {message}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(manifest.model_dump_json(indent=2))
    else:
        typer.echo(f"status    : {manifest.ready}")
        typer.echo(f"source    : {manifest.source_type}")
        typer.echo(f"images    : {manifest.image_count}")
        typer.echo(f"manifest  : {output_dir / 'dataset_manifest.json'}")
        if manifest.colmap is not None:
            typer.echo(f"registered: {manifest.colmap.registered_images}/{manifest.colmap.total_images}")
            typer.echo(f"sparse    : {manifest.colmap.sparse_points}")


@app.command("run")
def run(
    job_file: Path | None = typer.Option(
        None,
        "--job",
        help="Path to a versioned job.json specification.",
    ),
    method: str | None = typer.Option(
        None,
        "--method",
        help="Reconstruction method (nerfacto, splatfacto, tiny_nerf, or mock).",
    ),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Path to a prepared dataset directory.",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Output directory for run artifacts and result_manifest.json.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Execute a reconstruction job using the specified method or job.json."""
    if job_file is not None:
        job = JobSpec.model_validate_json(job_file.read_text(encoding="utf-8"))
    else:
        if method is None:
            raise typer.BadParameter("--method is required unless --job is provided.")
        if data is None:
            raise typer.BadParameter("--data is required unless --job is provided.")
        if output is None:
            raise typer.BadParameter("--output is required unless --job is provided.")
        method_name = method.replace("-", "_")
        job = JobSpec.model_validate(
            {
                "job_id": f"cli-{method_name}-{output.name or 'run'}",
                "project_id": "cli",
                "dataset_id": data.name or "dataset",
                "method": method_name,
                "dataset_path": str(data),
                "output_dir": str(output),
                "device_policy": "cpu_development",
            }
        )

    result = run_job(job)
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        _print_result_human(result)
    if result.status == "failed":
        raise typer.Exit(code=1)


@app.command("evaluate")
def evaluate(
    run_dir: Path = typer.Option(
        ...,
        "--run",
        help="Path to a completed reconstruction run directory.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Evaluate a reconstruction run and write EvaluationReport JSON without inventing metrics."""
    from scene_engine.evaluation.report import evaluation_report_from_result

    target_dir = run_dir.expanduser().resolve()
    result_path = target_dir / "result_manifest.json"
    if not result_path.is_file():
        message = f"result manifest not found: {result_path}"
        if json_output:
            typer.echo(json.dumps({"status": "failed", "error": message}, indent=2))
        else:
            typer.echo(message, err=True)
        raise typer.Exit(code=1)

    try:
        result = ResultManifest.model_validate_json(result_path.read_text(encoding="utf-8"))
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if json_output:
            typer.echo(json.dumps({"status": "failed", "error": message, "error_type": type(exc).__name__}, indent=2))
        else:
            typer.echo(f"evaluate failed: {message}", err=True)
        raise typer.Exit(code=1) from exc

    report = evaluation_report_from_result(result)
    report_path = target_dir / "evaluation_report.json"
    atomic_write_json(report_path, report)
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(f"status    : evaluated")
        typer.echo(f"method    : {report.method}")
        typer.echo(f"job_id    : {report.job_id}")
        for name in ("psnr", "ssim", "lpips"):
            record = report.metrics.get(name)
            value = record.value if record is not None and record.value is not None else "null"
            typer.echo(f"{name:<9}: {value}")
        for warning in report.warnings:
            typer.echo(f"warning   : {warning}")
        typer.echo(f"report    : {report_path}")


@app.command("inspect")
def inspect(
    run_dir: Path = typer.Option(
        ...,
        "--run",
        help="Path to a reconstruction run directory to inspect.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Inspect a reconstruction run's manifest, metrics, and artifacts."""
    result_path = run_dir / "result_manifest.json"
    if not result_path.is_file():
        typer.echo(f"result manifest not found: {result_path}", err=True)
        raise typer.Exit(code=1)
    result = ResultManifest.model_validate_json(result_path.read_text(encoding="utf-8"))
    if json_output:
        typer.echo(result.model_dump_json(indent=2))
    else:
        _print_result_human(result)

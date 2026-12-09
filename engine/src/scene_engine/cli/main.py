"""Standalone Typer CLI for the isolated 3D scene reconstruction engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer

from scene_engine.hardware import DoctorReport, inspect_environment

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


def _emit_stub_notice(command: str, options: dict[str, Any], json_output: bool) -> None:
    """Emit a clear placeholder notice for subcommands wired in later tasks."""
    payload = {
        "status": "not_implemented",
        "command": command,
        "message": f"'{command}' is a typed CLI stub and will be wired in upcoming engine tasks.",
        "options": options,
    }
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo(payload["message"])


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
        help="Path to an input dataset directory or media file.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON output.",
    ),
) -> None:
    """Validate an input video, image folder, or prepared dataset."""
    _emit_stub_notice("validate-dataset", {"data": str(data)}, json_output)


@app.command("prepare")
def prepare(
    input_path: Path = typer.Option(
        ...,
        "--input",
        help="Path to an input video file or image directory.",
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
    _emit_stub_notice(
        "prepare",
        {
            "input": str(input_path),
            "output": str(output_path),
            "max_frames": max_frames,
        },
        json_output,
    )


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
    _emit_stub_notice(
        "run",
        {
            "job": str(job_file) if job_file is not None else None,
            "method": method,
            "data": str(data) if data is not None else None,
            "output": str(output) if output is not None else None,
        },
        json_output,
    )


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
    """Evaluate a completed reconstruction run and write EvaluationReport JSON."""
    _emit_stub_notice("evaluate", {"run": str(run_dir)}, json_output)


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
    _emit_stub_notice("inspect", {"run": str(run_dir)}, json_output)

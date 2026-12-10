"""Nerfstudio Splatfacto reconstruction adapter."""

from __future__ import annotations

from pathlib import Path

from scene_engine.contracts import Artifact, JobSpec, ResultManifest
from scene_engine.methods.base import register_method
from scene_engine.methods.nerfacto import NerfactoMethod, _NoopCallbacks, _artifact, _cuda_device_env, _find_config, _relative, _run_process


class SplatfactoMethod(NerfactoMethod):
    """Nerfstudio Splatfacto adapter with Gaussian PLY export."""

    name = "splatfacto"
    train_method = "splatfacto"
    is_mock = False
    requires_export_tool = True

    def export(self, job: JobSpec, result: ResultManifest, output_dir: Path) -> list[Artifact]:
        if any(artifact.kind == "gaussian_ply" for artifact in result.artifacts):
            return []
        target_dir = Path(output_dir).expanduser().resolve()
        existing_plys = sorted(target_dir.rglob("*.ply"), key=lambda item: str(item))
        if existing_plys:
            return [
                _artifact("gaussian_ply", _relative(existing_plys[0], target_dir), target_dir, mime_type="model/ply", metadata={"format": "gaussian_splat"})
            ]

        config_path = _find_config(target_dir)
        if config_path is None:
            raise RuntimeError("No Nerfstudio config.yml found; cannot run ns-export gaussian-splat.")
        export_dir = target_dir / "export"
        export_dir.mkdir(parents=True, exist_ok=True)
        command = ["ns-export", "gaussian-splat", "--load-config", str(config_path), "--output-dir", str(export_dir)]

        ok, output = _run_process(command, _NoopCallbacks(), stage="export", env=_cuda_device_env(job))
        if not ok:
            raise RuntimeError(f"ns-export gaussian-splat failed; no PLY artifact registered: {output.strip()}")
        plys = sorted(target_dir.rglob("*.ply"), key=lambda item: str(item))
        if not plys:
            raise RuntimeError("ns-export gaussian-splat exited successfully but produced no .ply output; no artifact registered.")
        return [
            _artifact("gaussian_ply", _relative(plys[0], target_dir), target_dir, mime_type="model/ply", metadata={"format": "gaussian_splat"})
        ]


register_method("splatfacto", SplatfactoMethod)

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = REPO_ROOT / ".venv-gpu"
PROBE_OUTPUT = Path(os.environ.get("SCENE_ENGINE_GPU_PROBE_OUTPUT", REPO_ROOT / "kaggle" / "gpu_probe_manifest.json"))

PASSED = "PASSED"
FAILED = "FAILED"
UNAVAILABLE = "UNAVAILABLE"
REQUIRED = "required"
OPTIONAL = "optional"
PHYSICAL_VS_VISIBLE_DOC = (
    "CUDA_VISIBLE_DEVICES=1 exposes physical GPU 1 as process-visible cuda:0; "
    "cuda:0 is process-VISIBLE index 0, not necessarily physical GPU 0. "
    "Physical GPU indices come independently from nvidia-smi query-gpu=index; they are not renumbered by this probe."
)


class UnavailableError(Exception):
    pass


def _exact_error(exc: BaseException) -> str:
    return str(exc) or type(exc).__name__


def _item(status: str, *, error: str | None = None, required: bool = True, **details: Any) -> dict[str, Any]:
    return {"status": status, "error": error if status != PASSED else None, "required": required, **details}


def _failed_item(exc: BaseException, *, required: bool = True, unavailable_if_missing: bool = False, **details: Any) -> dict[str, Any]:
    status = UNAVAILABLE if unavailable_if_missing or isinstance(exc, UnavailableError) else FAILED
    return _item(status, error=_exact_error(exc), required=required, **details)


def _int_or_none(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        return int(value.strip())
    except ValueError:
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return int(number) if number.is_integer() else None


def _blank_to_none(value: str | None) -> str | None:
    return value.strip() if value and value.strip() else None


def _query_nvidia_smi() -> tuple[list[dict[str, Any]], list[int]]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        raise UnavailableError("nvidia-smi was not found on PATH; install NVIDIA drivers + nvidia-smi on a GPU host.")
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"nvidia-smi query failed: {_exact_error(exc)}") from exc
    if result.returncode != 0:
        raise RuntimeError(
            f"nvidia-smi exited {result.returncode}: {(result.stderr or result.stdout or '').strip() or 'no diagnostic output'}"
        )
    output = (result.stdout or "").strip()
    if not output:
        raise RuntimeError("nvidia-smi returned no GPU rows; no CUDA GPU is visible to nvidia-smi.")
    gpus: list[dict[str, Any]] = []
    for raw_line in output.splitlines():
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) < 4:
            raise RuntimeError(f"unparseable nvidia-smi row: {raw_line!r}")
        index = _int_or_none(parts[0])
        memory_total_mib = _int_or_none(parts[2])
        gpus.append(
            {
                "index": index,
                "name": _blank_to_none(parts[1]),
                "memory_total_mib": memory_total_mib,
                "memory_total_bytes": memory_total_mib * 1024**2 if memory_total_mib is not None else None,
                "driver_version": _blank_to_none(parts[3]),
            }
        )
    physical_indices = [gpu["index"] for gpu in gpus if isinstance(gpu["index"], int)]
    return gpus, physical_indices


def _nvidia_smi_item() -> tuple[dict[str, Any], list[int] | None]:
    try:
        gpus, physical_indices = _query_nvidia_smi()
    except Exception as exc:
        return _failed_item(exc, gpus=[], physical_gpu_indices=None), None
    return _item(PASSED, gpus=gpus, physical_gpu_indices=physical_indices), physical_indices


def _python_version_item() -> dict[str, Any]:
    version = platform.python_version()
    version_info = sys.version_info
    ok = version_info.major == 3 and version_info.minor == 11
    if ok:
        return _item(PASSED, version=version, requires=">=3.11,<3.12")
    return _item(FAILED, error=f"Python {version} does not satisfy >=3.11,<3.12", version=version, requires=">=3.11,<3.12")


def _package_version(name: str) -> str | None:
    try:
        value = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    return value or None


def _torch_cuda_item() -> dict[str, Any]:
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        return _failed_item(exc, unavailable_if_missing=True, version=None, cuda_runtime=None)
    except Exception as exc:
        return _failed_item(exc, version=None, cuda_runtime=None)

    version = getattr(torch, "__version__", None) or None
    version_mod = getattr(torch, "version", None)
    cuda_runtime = getattr(version_mod, "cuda", None) or None
    if not version or not cuda_runtime:
        return _item(FAILED, error="PyTorch is installed but not a CUDA-enabled wheel (`torch.version.cuda` is empty).", version=version, cuda_runtime=cuda_runtime)
    return _item(PASSED, version=version, cuda_runtime=cuda_runtime)


def _cuda_available_item() -> dict[str, Any]:
    try:
        torch = importlib.import_module("torch")
        available = bool(torch.cuda.is_available())
    except ModuleNotFoundError as exc:
        return _failed_item(exc, unavailable_if_missing=True, cuda_available=False)
    except Exception as exc:
        return _failed_item(exc, cuda_available=None)
    if not available:
        return _item(FAILED, error="torch.cuda.is_available() returned False; select a Kaggle GPU accelerator and verify driver + CUDA torch.", cuda_available=False)
    return _item(PASSED, cuda_available=True)


def _device_enumeration_item() -> tuple[dict[str, Any], int | None]:
    try:
        torch = importlib.import_module("torch")
        cuda = torch.cuda
        device_count = int(cuda.device_count())
        devices: list[dict[str, Any]] = []
        cuda_available = bool(cuda.is_available())
        if cuda_available:
            for visible_index in range(device_count):
                properties = cuda.get_device_properties(visible_index)
                name = cuda.get_device_name(visible_index)
                total_memory = getattr(properties, "total_memory", None)
                devices.append(
                    {
                        "visible_index": visible_index,
                        "name": name if isinstance(name, str) and name else None,
                        "memory_total_bytes": int(total_memory) if total_memory is not None else None,
                        "memory_total_mib": int(total_memory) // 1024**2 if total_memory is not None else None,
                    }
                )
    except ModuleNotFoundError as exc:
        return _failed_item(exc, unavailable_if_missing=True, device_count=None, devices=[], process_visible_gpu_indices=None), None
    except Exception as exc:
        return _failed_item(exc, device_count=None, devices=[], process_visible_gpu_indices=None), None

    process_visible_gpu_indices = list(range(device_count)) if cuda_available else []
    item = _item(
        PASSED if device_count >= 1 and cuda_available else FAILED,
        error=None if device_count >= 1 and cuda_available else "No process-visible CUDA devices enumerated.",
        device_count=device_count,
        devices=devices,
        process_visible_gpu_indices=process_visible_gpu_indices,
    )
    return item, device_count


def _real_cuda_tensor_operation_item() -> dict[str, Any]:
    try:
        import torch

        a_cpu = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 10.0
        b_cpu = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 20.0
        expected = a_cpu @ b_cpu
        actual = (a_cpu.to("cuda:0") @ b_cpu.to("cuda:0")).cpu()
        max_abs_error = float((actual - expected).abs().max().item())
        ok = bool(torch.allclose(actual, expected, rtol=1e-4, atol=1e-5))
    except ModuleNotFoundError as exc:
        return _failed_item(exc, unavailable_if_missing=True, device="cuda:0", max_abs_error=None)
    except Exception as exc:
        return _failed_item(exc, device="cuda:0", max_abs_error=None)
    if not ok:
        return _item(FAILED, error="CUDA matmul result did not match CPU result.", device="cuda:0", max_abs_error=max_abs_error)
    return _item(PASSED, device="cuda:0", max_abs_error=max_abs_error)


def _imported_package_item(module_name: str, distribution_name: str, *, required: bool = True) -> dict[str, Any]:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        return _failed_item(exc, required=required, unavailable_if_missing=True, version=None, module=module_name)
    except Exception as exc:
        return _failed_item(exc, required=required, version=None, module=module_name)
    version = _package_version(distribution_name) or getattr(module, "__version__", None) or None
    if not version:
        return _item(FAILED, error=f"Module {module_name!r} imported but version metadata could not be determined.", required=required, version=None, module=module_name)
    return _item(PASSED, required=required, version=version, module=module_name)


def _version_numbers(version: str) -> list[int]:
    core = version.strip().split("+", 1)[0].split("-", 1)[0]
    return [int(value) for value in re.findall(r"\d+", core)]


def _version_key(version: str) -> tuple[int, int, int]:
    nums = _version_numbers(version)[:3]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _check_compatible_release(version: str, wanted: str) -> bool | None:
    actual_key = _version_key(version)
    lower_bound = _version_key(wanted)
    if actual_key < lower_bound:
        return False
    wanted_nums = _version_numbers(wanted)
    if len(wanted_nums) < 2:
        return None
    upper_nums = wanted_nums[:-1]
    upper_nums[-1] += 1
    upper_padded = [*upper_nums, 0, 0, 0][:3]
    upper_bound = (upper_padded[0], upper_padded[1], upper_padded[2])
    return actual_key < upper_bound


def _check_specifier(version: str, specifier: str) -> bool | None:
    match = re.match(r"^(>=|<=|==|>|<|~=)\s*([0-9][A-Za-z0-9_.+-]*)", specifier.strip())
    if not match:
        return None
    operator, wanted = match.groups()
    actual_key = _version_key(version)
    wanted_key = _version_key(wanted)
    if operator == ">=":
        return actual_key >= wanted_key
    if operator == ">":
        return actual_key > wanted_key
    if operator == "<=":
        return actual_key <= wanted_key
    if operator == "<":
        return actual_key < wanted_key
    if operator == "==":
        return actual_key == wanted_key
    if operator == "~=":
        return _check_compatible_release(version, wanted)
    return None


def _check_torch_requirements(requirements: list[str], torch_version: str) -> list[bool | None]:
    checks: list[bool | None] = []
    for requirement in requirements:
        requirement = requirement.split(";", 1)[0].strip()
        match = re.match(r"(?i)^torch(?:\[.*\])?\s*(.*)$", requirement)
        if not match:
            continue
        specifier = match.group(1).strip()
        if not specifier:
            checks.append(True)
            continue
        for clause in specifier.split(","):
            checks.append(_check_specifier(torch_version, clause))
    return checks


def _gsplat_item() -> dict[str, Any]:
    try:
        module = importlib.import_module("gsplat")
    except ModuleNotFoundError as exc:
        return _failed_item(exc, unavailable_if_missing=True, version=None, checks={}, torch_version=None)
    except Exception as exc:
        return _failed_item(exc, version=None, checks={}, torch_version=None)

    try:
        distribution_version = _package_version("gsplat")
    except Exception as exc:
        return _failed_item(exc, version=None, checks={}, torch_version=None)
    version = distribution_version or getattr(module, "__version__", None) or None
    if not version:
        return _item(FAILED, error="gsplat imported but version metadata could not be determined.", version=None, checks={})

    torch_version: str | None = None
    try:
        import torch

        torch_version = getattr(torch, "__version__", None) or None
    except Exception:
        torch_version = None
    try:
        requirements = importlib.metadata.requires("gsplat") or []
    except Exception as exc:
        return _failed_item(
            exc,
            version=version,
            checks={"module_version_attr": getattr(module, "__version__", None)},
            torch_version=None,
        )
    torch_requirements = [req for req in requirements if re.match(r"(?i)^torch(?:\[.*\])?\b", req.split(";", 1)[0].strip())]
    specifier_checks = _check_torch_requirements(torch_requirements, torch_version or "")
    checks = {
        "torch_version": torch_version,
        "package_torch_requirements": torch_requirements,
        "package_requirement_checks": specifier_checks,
        "module_version_attr": getattr(module, "__version__", None),
        "has_rasterization": hasattr(module, "rasterization"),
        "has_rasterization_2d": hasattr(module, "rasterization_2d"),
        "min_torch_version_attr": getattr(module, "MIN_TORCH_VERSION", None) or getattr(module, "__min_torch_version__", None),
        "requires_torch_attr": getattr(module, "REQUIRES_TORCH", None) or getattr(module, "__requires_torch__", None),
        "real_rasterization_check": "not run here; required real CUDA operation coverage is separate; no rendering fabricated",
    }
    if not torch_version:
        return _item(FAILED, error="gsplat imported but torch version could not be determined.", version=version, checks=checks)
    explicit_false = [check for check in specifier_checks if check is False]
    if explicit_false:
        return _item(FAILED, error=f"gsplat package torch requirements are not satisfied by torch {torch_version}: {torch_requirements}", version=version, checks=checks)
    return _item(PASSED, version=version, checks=checks)


def _external_tool_item(tool: str, args: list[str], *, required: bool, display: str) -> dict[str, Any]:
    path = shutil.which(tool)
    if not path:
        return _item(UNAVAILABLE, error=f"{display} executable {tool!r} was not found on PATH.", required=required, version=None, path=None)
    try:
        result = subprocess.run([path, *args], shell=False, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return _failed_item(exc, required=required, version=None, path=path)
    output = "\n".join(part for part in (result.stdout or "", result.stderr or "") if part).strip()
    if result.returncode != 0:
        return _item(FAILED, error=f"{display} {tool!r} exited {result.returncode}: {output or 'no diagnostic output'}", required=required, version=None, path=path)
    first_line = next((line.strip() for line in output.splitlines() if line.strip()), None)
    if first_line is None:
        return _item(FAILED, error=f"{display} {tool!r} returned no version/output.", required=required, version=None, path=path)
    return _item(PASSED, required=required, version=first_line, path=path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _interpreter_hint() -> str | None:
    try:
        venv_root = VENV_DIR.expanduser().resolve()
        executable = Path(sys.executable).expanduser()
        executable_invocation = executable.absolute()
        executable_resolved = executable.resolve()
    except OSError:
        return None
    if not venv_root.is_dir():
        return None
    if executable_invocation.is_relative_to(venv_root) or executable_resolved.is_relative_to(venv_root):
        return None
    try:
        sys_prefix = Path(sys.prefix).expanduser().resolve()
    except OSError:
        sys_prefix = None
    if sys_prefix is not None and sys_prefix.is_relative_to(venv_root):
        return None
    return (
        "`.venv-gpu` exists; rerun `.venv-gpu/bin/python kaggle/probe_gpu.py` from repo root "
        "(Windows: `.venv-gpu\\Scripts\\python.exe kaggle/probe_gpu.py`); "
        f"current interpreter is {executable_resolved}."
    )


def run_probe() -> dict[str, Any]:
    nvidia_item, physical_indices = _nvidia_smi_item()
    device_item, process_visible_count = _device_enumeration_item()
    process_visible_indices = device_item.get("process_visible_gpu_indices")

    items = {
        "nvidia-smi": nvidia_item,
        "python_version": _python_version_item(),
        "torch_version": _torch_cuda_item(),
        "torch_cuda_available": _cuda_available_item(),
        "device_enumeration": device_item,
        "real_cuda_tensor_operation": _real_cuda_tensor_operation_item(),
        "nerfstudio": _imported_package_item("nerfstudio", "nerfstudio"),
        "gsplat": _gsplat_item(),
        "colmap": _external_tool_item("colmap", ["-h"], required=True, display="COLMAP"),
        "ffmpeg": _external_tool_item("ffmpeg", ["-version"], required=False, display="FFmpeg"),
    }

    items["torch_version"] = _torch_cuda_item()
    if items["torch_version"].get("status") == PASSED and not items["torch_version"].get("cuda_runtime"):
        items["torch_version"] = _item(
            FAILED,
            error="torch_version reported PASSED but CUDA runtime version is unknown; refusing inconsistent report.",
            version=items["torch_version"].get("version"),
            cuda_runtime=None,
        )

    failed_required = [name for name, item in items.items() if item.get("required") and item.get("status") != PASSED]
    overall_status = PASSED if not failed_required else FAILED
    report: dict[str, Any] = {
        "status": overall_status,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "failed_required_items": failed_required,
        "items": items,
        "physical_gpu_indices": physical_indices,
        "process_visible_gpu_indices": process_visible_indices,
        "process_visible_device_count": process_visible_count,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "documentation": PHYSICAL_VS_VISIBLE_DOC,
        "no_fabricated_values": "Unknown values are null; statuses FAILED/UNAVAILABLE include exact errors; no fake CUDA or rasterization output.",
    }
    interpreter_hint = _interpreter_hint()
    if interpreter_hint:
        report["interpreter_hint"] = interpreter_hint
    return report


def main() -> int:
    try:
        report = run_probe()
    except Exception as exc:
        report = {
            "status": FAILED,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "failed_required_items": ["probe"],
            "items": {"probe": _failed_item(exc)},
            "physical_gpu_indices": None,
            "process_visible_gpu_indices": None,
            "documentation": PHYSICAL_VS_VISIBLE_DOC,
            "error": _exact_error(exc),
        }
        interpreter_hint = _interpreter_hint()
        if interpreter_hint:
            report["interpreter_hint"] = interpreter_hint
    rendered = json.dumps(report, indent=2, allow_nan=False)
    print(rendered)
    if report.get("interpreter_hint"):
        print(str(report["interpreter_hint"]), file=sys.stderr)
    try:
        _atomic_write_json(PROBE_OUTPUT, report)
        print(f"probe_manifest_json: {PROBE_OUTPUT}", file=sys.stderr)
    except Exception as exc:
        print(f"FAILED probe_manifest_json: {_exact_error(exc)}", file=sys.stderr)
        return 1
    return 0 if report.get("status") == PASSED else 1


if __name__ == "__main__":
    raise SystemExit(main())

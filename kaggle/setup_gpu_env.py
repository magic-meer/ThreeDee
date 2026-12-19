from __future__ import annotations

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
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = REPO_ROOT / ".venv-gpu"
REQUIREMENTS_PATH = Path(__file__).with_name("requirements-gpu.txt")
OUTPUT_PATH = REPO_ROOT / "kaggle_environment.json"

TORCH_CONSTRAINT = "torch"
NERFSTUDIO_CONSTRAINT = "nerfstudio"
GSPLAT_CONSTRAINT = "gsplat"
TINYCUDANN_GIT_REQUIREMENT = "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
TINYCUDANN_CONSTRAINT = TINYCUDANN_GIT_REQUIREMENT
T4_TARGET = "Tesla T4 (sm75); verify torch+CUDA runtime + Nerfstudio + gsplat on Kaggle before pinning"
REEXEC_ENV = "SCENE_ENGINE_KAGGLE_REEXEC"
DEFAULT_PYTHON = os.environ.get("SCENE_ENGINE_GPU_PYTHON", "python3.11")  # probe-validated Python 3.11 unless overridden

def _nvcc_cuda_version() -> str | None:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    try:
        r = subprocess.run([nvcc, "--version"], shell=False, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"release\s+(\d+)\.(\d+)", out)
    return f"{m.group(1)}.{m.group(2)}" if m else None

def _pytorch_index_for_nvcc() -> str:
    forced = os.environ.get("PYTORCH_CUDA_INDEX_URL")
    ver = _nvcc_cuda_version()
    if ver:
        major, minor = ver.split(".")
        tag = f"cu{major}{minor}"  # e.g. 13.0 -> cu130, 12.1 -> cu121
        derived = f"https://download.pytorch.org/whl/{tag}"
        if forced:
            # Honor the override only when it matches the nvcc-detected CUDA.
            # A contradicting override makes tiny-cuda-nn fail with a CUDA
            # version mismatch against the torch wheel, so ignore it.
            if forced.rstrip("/") == derived:
                return forced
            print(
                f"WARNING: PYTORCH_CUDA_INDEX_URL={forced!r} contradicts "
                f"detected nvcc CUDA {ver}; ignoring it and using {derived}"
            )
            return derived
        return derived
    # No nvcc visible; honor explicit override if given, else fall back to cu121
    # (common) but do not lie.
    if forced:
        return forced
    return "https://download.pytorch.org/whl/cu121"

PYTORCH_CUDA_INDEX_URL = _pytorch_index_for_nvcc()

Failure = tuple[str, str]


def python_is_311(version_info: tuple[int, int, int] | object | None = None) -> bool:
    # Kept for backward compat with old manifests; no longer enforced.
    info = sys.version_info if version_info is None else version_info
    try:
        major = int(info[0])  # type: ignore[index]
        minor = int(info[1])  # type: ignore[index]
    except (TypeError, ValueError, IndexError):
        return False
    return major == 3 and minor == 11


def _exact_error(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        output = "\n".join(part for part in (exc.stdout or "", exc.stderr or "") if part)
        detail = output.strip() or str(exc)
        return f"{exc}; output={detail}" if output.strip() else str(exc) or type(exc).__name__
    return str(exc) or type(exc).__name__


def _print_failed(component: str, exc: BaseException | str) -> str:
    error = exc if isinstance(exc, str) else _exact_error(exc)
    print(f"FAILED {component}: {error}")
    return error


def _run(command: list[str], *, timeout: int = 3600, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        shell=False,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, **(env or {})},
    )
    if result.returncode != 0:
        output = "\n".join(part for part in (result.stdout or "", result.stderr or "") if part)
        raise RuntimeError(
            f"command failed with exit code {result.returncode}: {' '.join(command)}"
            + (f"; output={output.strip()}" if output.strip() else "")
        )
    return result


def _package_version(name: str) -> str | None:
    try:
        value = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    return value or None


def _torch_cuda_wheel_installed() -> bool:
    try:
        import torch
    except ImportError:
        return False
    version = getattr(torch, "version", None)
    return bool(getattr(version, "cuda", None)) and bool(getattr(torch, "__version__", None))


def _pinned_torch_version(requirement: str) -> str | None:
    match = re.match(r"(?i)^torch(?:\[[^\]]+\])?\s*==\s*([^\s;,]+)", requirement.strip())
    return match.group(1) if match else None


def _installed(check: Callable[[], bool]) -> bool:
    try:
        return bool(check())
    except Exception:
        return False


def _requirements_lines(path: Path = REQUIREMENTS_PATH) -> list[str]:
    if not path.is_file():
        return []
    lines: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def _requirement_name(requirement: str) -> str:
    value = requirement.strip()
    value = value.split(";", 1)[0].strip()
    match = re.match(r"^([A-Za-z0-9_.-]+)", value)
    if not match:
        return value.lower()
    return match.group(1).lower().replace("_", "-")


def _requirement_for(requirements: list[str], names: set[str], default: str) -> str:
    for requirement in requirements:
        if _requirement_name(requirement) in names:
            return requirement
    return default


def _pip_install(
    requirements: list[str],
    *,
    index_url: str | None = None,
    extra_index_url: str | None = None,
    timeout: int = 3600,
    env: dict[str, str] | None = None,
    constraints: list[str] | None = None,
    no_build_isolation: bool = False,
) -> None:
    if not requirements:
        return
    uv = shutil.which("uv")
    if uv:
        command = [uv, "pip", "install", "--python", sys.executable, *requirements]
    else:
        command = [sys.executable, "-m", "pip", "install", *requirements]
    if index_url:
        command.extend(["--index-url", index_url])
    if extra_index_url:
        command.extend(["--extra-index-url", extra_index_url])
    if no_build_isolation:
        command.append("--no-build-isolation")

    constraints_path: Path | None = None
    try:
        if constraints:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="scene-engine-constraints-", suffix=".txt", delete=False) as handle:
                constraints_path = Path(handle.name)
                handle.write("\n".join(constraints) + "\n")
            command.extend(["--constraint", str(constraints_path)])
        _run(command, timeout=timeout, env=env)
    finally:
        if constraints_path is not None:
            constraints_path.unlink(missing_ok=True)


def _detect_cuda_home() -> str | None:
    configured = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if configured:
        return configured
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    nvcc_path = Path(nvcc).expanduser().resolve()
    return str(nvcc_path.parent.parent)


def _install_tinycudann(requirements: list[str], torch_constraints: list[str] | None = None) -> None:
    pinned = list(torch_constraints or [])
    _pip_install(["ninja", "setuptools<81", "wheel"], timeout=300, constraints=pinned, extra_index_url=PYTORCH_CUDA_INDEX_URL)
    requirement = _requirement_for(requirements, {"tiny-cuda-nn", "tinycudann"}, TINYCUDANN_GIT_REQUIREMENT)
    if _requirement_name(requirement) == "tinycudann":
        requirement = TINYCUDANN_GIT_REQUIREMENT
    build_env = {"TORCH_CUDA_ARCH_LIST": "7.5"}
    cuda_home = _detect_cuda_home()
    if cuda_home:
        build_env["CUDA_HOME"] = cuda_home
    _pip_install(
        [requirement],
        timeout=1200,
        env=build_env,
        constraints=pinned,
        extra_index_url=PYTORCH_CUDA_INDEX_URL,
        no_build_isolation=True,
    )


def _attempt(component: str, check: Callable[[], bool], install: Callable[[], None], failures: list[Failure]) -> None:
    try:
        if _installed(check):
            print(f"{component}: already installed")
            return
        install()
        if not _installed(check):
            raise RuntimeError("installer returned successfully but component check still reports not installed")
        print(f"{component}: installed")
    except Exception as exc:
        error = _print_failed(component, exc)
        failures.append((component, error))


def _ensure_uv() -> str:
    uv = shutil.which("uv")
    if uv:
        return uv
    _run([sys.executable, "-m", "pip", "install", "uv"], timeout=300)
    uv = shutil.which("uv")
    if not uv:
        candidates = [
            Path.home() / ".local" / "bin" / "uv",
            Path.home() / ".cargo" / "bin" / "uv",
            Path(sys.prefix) / "bin" / "uv",
        ]
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    if not uv:
        raise RuntimeError("uv could not be installed or located on PATH")
    return uv


def _in_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV_DIR.resolve()
    except OSError:
        return False


def _reexec_into_venv_if_needed() -> list[Failure]:
    if _in_venv():
        return []
    if os.environ.get(REEXEC_ENV):
        return [("python-venv", f"re-exec requested but interpreter is {sys.executable} ({platform.python_version()})")]
    try:
        uv = _ensure_uv()
        venv_python = VENV_DIR / "Scripts" / "python.exe" if os.name == "nt" else VENV_DIR / "bin" / "python"
        if not venv_python.is_file():
            py = os.environ.get("SCENE_ENGINE_GPU_PYTHON") or DEFAULT_PYTHON
            cmd = [uv, "venv", "--python", py, str(VENV_DIR)]
            _run(cmd, timeout=300)
        if not venv_python.is_file():
            raise RuntimeError(f"venv python not found at {venv_python}")
        print(f"python-venv: using {VENV_DIR} (python {platform.python_version()}); re-executing inside venv")
        os.environ[REEXEC_ENV] = "1"
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    except Exception as exc:
        error = _print_failed("python-venv", exc)
        return [("python-venv", error)]
    return []


def _apt_get_install(package: str, required_tool: str) -> None:
    apt_get = shutil.which("apt-get")
    if apt_get is None:
        raise RuntimeError(f"apt-get is required to install {package}; install {required_tool} manually")
    prefix: list[str] = []
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if sudo is None:
            raise RuntimeError(f"root or sudo is required to apt-get install {package}")
        prefix = [sudo]
    _run([*prefix, apt_get, "update"], timeout=600)
    _run([*prefix, apt_get, "install", "-y", package], timeout=1200)


def _system_tool_version(tool: str, args: list[str]) -> str | None:
    path = shutil.which(tool)
    if not path:
        return None
    try:
        result = subprocess.run([path, *args], shell=False, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    output = (result.stdout or result.stderr or "").strip()
    if not output:
        return None
    for line in output.splitlines():
        if line.strip():
            return line.strip()
    return None


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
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


def collect_versions() -> dict[str, object]:
    torch_version: str | None = None
    cuda_runtime: str | None = None
    try:
        import torch

        torch_version = getattr(torch, "__version__", None) or None
        version_mod = getattr(torch, "version", None)
        cuda_runtime = getattr(version_mod, "cuda", None) or None
    except ImportError:
        pass
    tinycudann = _package_version("tinycudann") or _package_version("tiny-cuda-nn")
    return {
        "python": platform.python_version(),
        "torch": torch_version,
        "cuda_runtime": cuda_runtime,
        "nvcc_version": _nvcc_cuda_version(),
        "pytorch_index": PYTORCH_CUDA_INDEX_URL,
        "nerfstudio": _package_version("nerfstudio"),
        "gsplat": _package_version("gsplat"),
        "tinycudann": tinycudann,
        "colmap": _system_tool_version("colmap", ["-h"]),
        "ffmpeg": _system_tool_version("ffmpeg", ["-version"]),
    }


def _torch_req_matches_index(torch_requirement: str, index_url: str) -> bool:
    # If requirement pins a local CUDA tag like +cu121, only keep it when the index matches.
    m = re.search(r"\+cu(\d+)", torch_requirement)
    if not m:
        return True
    wanted = m.group(1)
    idx = re.search(r"/cu(\d+)", index_url)
    if not idx:
        return True
    return wanted == idx.group(1)


def _installed_torch_matches_index(index_url: str) -> bool:
    v = _package_version("torch")
    if not v:
        return False
    m = re.search(r"\+cu(\d+)", v)
    idx = re.search(r"/cu(\d+)", index_url)
    if not m or not idx:
        return True  # can't prove mismatch
    return m.group(1) == idx.group(1)


def main() -> int:
    failures: list[Failure] = []
    early_failures = _reexec_into_venv_if_needed()
    failures.extend(early_failures)
    print(f"torch index: {PYTORCH_CUDA_INDEX_URL} (nvcc={_nvcc_cuda_version()!r}, python={platform.python_version()})")

    requirements = _requirements_lines()
    torch_requirement = _requirement_for(requirements, {"torch"}, TORCH_CONSTRAINT)
    if not _torch_req_matches_index(torch_requirement, PYTORCH_CUDA_INDEX_URL):
        print(f"torch-cuda: dropping pinned requirement {torch_requirement!r} because it does not match index {PYTORCH_CUDA_INDEX_URL}")
        torch_requirement = TORCH_CONSTRAINT
    required_torch_version = _pinned_torch_version(torch_requirement)

    def torch_cuda_matches_requirements() -> bool:
        if not _torch_cuda_wheel_installed():
            return False
        if required_torch_version and _package_version("torch") != required_torch_version:
            return False
        # When no exact pin, at least require the CUDA wheel tag to match the selected index.
        if not required_torch_version and not _installed_torch_matches_index(PYTORCH_CUDA_INDEX_URL):
            return False
        return True

    _attempt("torch-cuda", torch_cuda_matches_requirements, lambda: _pip_install([torch_requirement], index_url=PYTORCH_CUDA_INDEX_URL), failures)
    captured_torch_version = required_torch_version or _package_version("torch")
    torch_constraints = [f"torch=={captured_torch_version}"] if captured_torch_version else []
    # nerfstudio's fpsample dependency builds from source and needs CMake on PATH;
    # the Kaggle image does not always provide it.
    _attempt("cmake", lambda: shutil.which("cmake") is not None, lambda: _apt_get_install("cmake", "cmake"), failures)
    nerfstudio_requirement = _requirement_for(requirements, {"nerfstudio"}, NERFSTUDIO_CONSTRAINT)
    gsplat_requirement = _requirement_for(requirements, {"gsplat"}, GSPLAT_CONSTRAINT)
    _attempt("nerfstudio", lambda: _package_version("nerfstudio") is not None, lambda: _pip_install([nerfstudio_requirement], constraints=torch_constraints, extra_index_url=PYTORCH_CUDA_INDEX_URL), failures)
    _attempt("gsplat", lambda: _package_version("gsplat") is not None, lambda: _pip_install([gsplat_requirement], constraints=torch_constraints, extra_index_url=PYTORCH_CUDA_INDEX_URL), failures)
    _attempt("tinycudann", lambda: _package_version("tinycudann") is not None or _package_version("tiny-cuda-nn") is not None, lambda: _install_tinycudann(requirements, torch_constraints), failures)
    _attempt("ffmpeg", lambda: shutil.which("ffmpeg") is not None, lambda: _apt_get_install("ffmpeg", "ffmpeg"), failures)
    _attempt("colmap", lambda: shutil.which("colmap") is not None, lambda: _apt_get_install("colmap", "colmap"), failures)

    try:
        cuda_enabled = _torch_cuda_wheel_installed()
        final_torch_version = _package_version("torch")
    except Exception as exc:
        cuda_enabled = False
        final_torch_version = None
        final_torch_error = _print_failed("torch-cuda", exc)
        torch_cuda_rechecked = False
    else:
        version_matches = final_torch_version == captured_torch_version
        torch_cuda_rechecked = version_matches and cuda_enabled
        if torch_cuda_rechecked:
            print("torch-cuda: re-verified after all installs; version unchanged + CUDA enabled")
        elif not version_matches:
            final_torch_error = (
                f"torch version mismatch after all installs: captured={captured_torch_version!r}; "
                f"installed={final_torch_version!r}; cuda_enabled={cuda_enabled}; version_matches={version_matches}."
            )
            _print_failed("torch-cuda", final_torch_error)
        else:
            final_torch_error = (
                f"final re-verification found no CUDA-enabled torch runtime: captured={captured_torch_version!r}; "
                f"installed={final_torch_version!r}; cuda_enabled={cuda_enabled}."
            )
            _print_failed("torch-cuda", final_torch_error)
    if not torch_cuda_rechecked and not any(component == "torch-cuda" for component, _ in failures):
        failures.append(("torch-cuda", final_torch_error))

    report = collect_versions()
    report.update(
        {
            "status": "FAILED" if failures else "PASSED",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "target": T4_TARGET,
            "venv": str(VENV_DIR),
            "failures": [{"component": component, "error": error} for component, error in failures],
        }
    )
    try:
        _atomic_write_json(OUTPUT_PATH, report)
        print(f"kaggle_environment_json: {OUTPUT_PATH}")
    except Exception as exc:
        _print_failed("kaggle_environment.json", exc)
        failures.append(("kaggle_environment.json", _exact_error(exc)))

    if failures:
        print(f"FAILED components: {', '.join(component for component, _ in failures)}")
        return 1
    print("PASSED all requested GPU environment components are installed; run probe_gpu.py for real validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

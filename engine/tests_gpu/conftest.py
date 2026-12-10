from __future__ import annotations

import pytest

CUDA_HELP = (
    "CUDA GPU required for Phase 1.5 GPU integration tests. On Kaggle, select a GPU accelerator, "
    "run kaggle/setup_gpu_env.sh or kaggle/setup_gpu_env.py from the Phase 1.5 setup, install a "
    "CUDA-enabled PyTorch build plus required Nerfstudio/gsplat tools, verify `torch.cuda.is_available()`, "
    "then rerun `uv run --project engine pytest engine/tests_gpu/ -v`. "
    "See kaggle/README.md and docs/phase1.5-gpu-validation.md."
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        item.add_marker(pytest.mark.gpu)


@pytest.fixture(scope="session")
def cuda():
    try:
        import torch
    except Exception as exc:
        pytest.fail(f"{CUDA_HELP} PyTorch could not be imported: {exc}")

    if not torch.cuda.is_available():
        pytest.fail(f"{CUDA_HELP} `torch.cuda.is_available()` returned False.")
    return torch.cuda

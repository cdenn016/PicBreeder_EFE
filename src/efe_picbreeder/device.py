"""One place to choose the compute device for a re-run and to make CUDA deterministic.

The experiment scripts keep their own ``--device`` flags. This module serves the run-everything path
(``scripts/run_all_reruns.py``, ``scripts/check_determinism.py``, ``scripts/launch_deterministic.py``):

* :func:`resolve_device_choice` turns a CLI value or the ``EFE_DEVICE`` environment variable into
  ``"cpu"`` or ``"cuda"``. The default is ``"cpu"``, so nothing changes for local runs.
* :func:`configure_cuda_determinism` applies the settings that make CUDA kernels repeat bit for bit
  (``torch.use_deterministic_algorithms(True)``, ``CUBLAS_WORKSPACE_CONFIG=:4096:8``, cuDNN
  benchmarking off). It must run in the process that does the computation, before any CUDA work.
* :func:`cuda_has_native_bf16` tells GPUs that compute in BF16 from those that only emulate it.
* :func:`describe_runtime` records what the run executed on (torch version, CPU model, GPU name, native BF16
  support) for the state file.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Mapping

DEVICE_ENV_VAR = "EFE_DEVICE"
DEVICE_CHOICES: tuple[str, ...] = ("cpu", "cuda", "auto")
DEFAULT_DEVICE = "cpu"
CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def resolve_device_choice(
    requested: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cuda_available: bool | None = None,
) -> str:
    """Return ``"cpu"`` or ``"cuda"`` for a run.

    Precedence: ``requested`` (a CLI value), then ``$EFE_DEVICE``, then ``"cpu"``. ``"auto"`` picks
    CUDA when it is available. Asking for ``"cuda"`` without CUDA raises instead of falling back,
    so a run never lands on a device other than the one that was asked for.

    Args:
        requested: ``"cpu"``, ``"cuda"``, ``"auto"`` or ``None``.
        env: Environment mapping (defaults to ``os.environ``).
        cuda_available: Override for tests; by default ``torch.cuda.is_available()`` is queried only
            when the answer matters (``"auto"`` or ``"cuda"``).
    """
    env_map = os.environ if env is None else env
    choice = requested if requested not in (None, "") else env_map.get(DEVICE_ENV_VAR) or DEFAULT_DEVICE
    choice = str(choice).strip().lower()
    if choice.startswith("cuda:"):
        choice = "cuda"
    if choice not in DEVICE_CHOICES:
        raise ValueError(f"Unknown device {choice!r}; expected one of {DEVICE_CHOICES}")
    if choice == "cpu":
        return "cpu"
    if cuda_available is None:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    if choice == "auto":
        return "cuda" if cuda_available else "cpu"
    if not cuda_available:
        raise RuntimeError("Device 'cuda' was requested but torch.cuda.is_available() is False.")
    return "cuda"


def configure_cuda_determinism(*, warn_only: bool = False) -> dict[str, Any]:
    """Make CUDA computation in this process repeatable and return the applied settings.

    Sets ``CUBLAS_WORKSPACE_CONFIG`` when it is unset (cuBLAS reads it when its handle is created,
    so the call must precede any CUDA matmul; the orchestrator also sets it in the child
    environment), turns on ``torch.use_deterministic_algorithms`` and disables cuDNN autotuning.
    With ``warn_only=True`` an operation without a deterministic kernel warns instead of raising.
    """
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    torch.use_deterministic_algorithms(True, warn_only=bool(warn_only))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "use_deterministic_algorithms": True,
        "deterministic_warn_only": bool(warn_only),
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }


def cuda_has_native_bf16() -> bool:
    """Whether the current GPU computes in BF16 itself.

    ``torch.cuda.is_bf16_supported()`` is also true for a GPU that only emulates BF16, such as a T4, unless
    ``including_emulation=False`` is passed. PyTorch builds whose function has no such parameter are asked without it.
    """
    import torch

    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _cpu_flags() -> list[str]:
    wanted = ("avx2", "avx512f", "avx512_bf16", "avx512_vnni", "amx_bf16")
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    return [f for f in wanted if f in flags]
    except OSError:
        pass
    return []


def describe_runtime(device: str = "cpu") -> dict[str, Any]:
    """Facts about the machine and PyTorch build that a result depends on."""
    import torch

    info: dict[str, Any] = {
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_flags": _cpu_flags(),
        "logical_cpus": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_memory_gb": round(props.total_memory / 1024**3, 1),
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "cuda_bf16_supported": cuda_has_native_bf16(),
            }
        )
    return info


def accelerator_name(runtime: Mapping[str, Any]) -> str:
    """Name of the processor that does the arithmetic (GPU name on CUDA, CPU model otherwise)."""
    if runtime.get("device") == "cuda":
        return str(runtime.get("gpu_name") or "unknown GPU")
    return str(runtime.get("cpu_model") or "unknown CPU")

"""Device discovery without assuming that an NVIDIA driver implies usable PyTorch CUDA."""

from __future__ import annotations

import shutil
import subprocess
import warnings
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class DeviceInfo:
    requested: str
    resolved: str
    torch_available: bool
    cuda_available: bool
    torch_version: str | None
    cuda_runtime_version: str | None
    gpu_name: str | None
    gpu_memory_total_mib: int | None
    driver_visible: bool
    diagnostic: str
    compute_capability: tuple[int, int] | None = None
    compiled_cuda_arches: tuple[str, ...] = ()
    cuda_arch_compatible: bool | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _driver_probe() -> tuple[bool, str | None, int | None]:
    if shutil.which("nvidia-smi") is None:
        return False, None, None
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        name, memory = [part.strip() for part in result.stdout.splitlines()[0].split(",", 1)]
        return True, name, int(memory)
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        return True, None, None


def cuda_architecture_compatible(
    capability: tuple[int, int], compiled_arches: tuple[str, ...]
) -> bool | None:
    """Check declared SASS/PTX compatibility; this does not execute a CUDA kernel."""
    if not compiled_arches:
        return None
    major, minor = capability
    for arch in compiled_arches:
        prefix, _, code = arch.partition("_")
        if not code.isdigit():
            continue
        number = int(code)
        if prefix == "sm" and number // 10 == major and number % 10 <= minor:
            return True
        if prefix == "compute" and number <= major * 10 + minor:
            return True
    return False


def inspect_device(requested: str = "auto") -> DeviceInfo:
    driver_visible, driver_name, driver_memory = _driver_probe()
    try:
        import torch
    except ImportError:
        resolved = "cpu" if requested == "auto" else requested
        return DeviceInfo(
            requested=requested,
            resolved=resolved,
            torch_available=False,
            cuda_available=False,
            torch_version=None,
            cuda_runtime_version=None,
            gpu_name=driver_name,
            gpu_memory_total_mib=driver_memory,
            driver_visible=driver_visible,
            diagnostic=(
                "PyTorch is not installed; NVIDIA driver visibility is not CUDA runtime proof"
            ),
        )

    cuda_available = bool(torch.cuda.is_available())
    capability = None
    arches: tuple[str, ...] = ()
    compatible = None
    gpu_name = driver_name
    diagnostic = "PyTorch cannot currently use CUDA"
    if cuda_available:
        try:
            index = int(requested.split(":", 1)[1]) if requested.startswith("cuda:") else 0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                capability = torch.cuda.get_device_capability(index)
                gpu_name = torch.cuda.get_device_name(index)
                arches = tuple(torch.cuda.get_arch_list())
            compatible = cuda_architecture_compatible(capability, arches)
            diagnostic = (
                f"GPU sm_{capability[0]}{capability[1]} is unsupported by this PyTorch build; "
                "use a compatible environment such as .venv-1080ti"
                if compatible is False
                else "CUDA detected; compiled architecture check passed; no kernel was executed"
                if compatible is True
                else "CUDA detected; this build does not declare its compiled architectures"
            )
        except (RuntimeError, ValueError, AssertionError, IndexError) as exc:
            cuda_available = False
            diagnostic = f"CUDA device inspection failed: {exc}"
    resolved = (
        "cuda"
        if requested == "auto" and cuda_available and compatible is not False
        else ("cpu" if requested == "auto" else requested)
    )
    return DeviceInfo(
        requested=requested,
        resolved=resolved,
        torch_available=True,
        cuda_available=cuda_available,
        torch_version=str(torch.__version__),
        cuda_runtime_version=str(torch.version.cuda) if torch.version.cuda else None,
        gpu_name=gpu_name,
        gpu_memory_total_mib=driver_memory,
        driver_visible=driver_visible,
        diagnostic=diagnostic,
        compute_capability=capability,
        compiled_cuda_arches=arches,
        cuda_arch_compatible=compatible,
    )

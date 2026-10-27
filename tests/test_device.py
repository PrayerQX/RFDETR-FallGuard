from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from fallguard.device import cuda_architecture_compatible, inspect_device


@pytest.mark.unit
@pytest.mark.parametrize(
    ("capability", "arches", "expected"),
    [
        ((6, 1), ("sm_75", "sm_80", "sm_120"), False),
        ((6, 1), ("sm_50", "sm_60", "sm_61"), True),
        ((8, 6), ("sm_80",), True),
        ((8, 6), ("sm_89",), False),
        ((9, 0), ("compute_80",), True),
        ((6, 1), (), None),
    ],
)
def test_declared_cuda_architecture_compatibility(capability, arches, expected) -> None:
    assert cuda_architecture_compatible(capability, arches) is expected


@pytest.mark.unit
def test_auto_device_does_not_select_an_unsupported_cuda_architecture(monkeypatch) -> None:
    import fallguard.device as module

    fake_torch = SimpleNamespace(
        __version__="test-build",
        version=SimpleNamespace(cuda="test-cuda"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda _: (6, 1),
            get_device_name=lambda _: "test Pascal GPU",
            get_arch_list=lambda: ["sm_75", "sm_80"],
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(module, "_driver_probe", lambda: (True, "test Pascal GPU", 11264))

    result = inspect_device()

    assert result.cuda_available is True
    assert result.cuda_arch_compatible is False
    assert result.resolved == "cpu"
    assert "unsupported" in result.diagnostic

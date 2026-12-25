"""Tests of the determinism checks and of the BF16 probe that decides which GPUs a campaign accepts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from efe_picbreeder import device as device_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_check() -> Any:
    spec = importlib.util.spec_from_file_location("_check_determinism", REPO_ROOT / "scripts" / "check_determinism.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cell(monkeypatch: pytest.MonkeyPatch, outputs: list[list[float]]) -> dict[str, Any]:
    """``run_cell`` on a stand-in for the stack that returns ``outputs`` one pass after another."""
    check = _load_check()
    passes = iter(outputs)
    monkeypatch.setattr(check, "forward", lambda stack, dtype: torch.tensor(next(passes)))
    return check.run_cell({}, "fp32", len(outputs), 60.0)


def test_a_nan_in_the_first_pass_counts_as_a_difference(monkeypatch: pytest.MonkeyPatch) -> None:
    nan = float("nan")
    cell = _cell(monkeypatch, [[1.0, nan], [1.0, 2.0], [1.0, 2.0]])
    assert cell["repeat_passes"] == 2 and cell["n_nonzero"] == 2 and cell["ref_finite"] is False
    assert _cell(monkeypatch, [[1.0, 2.0], [1.0, nan], [1.0, 2.0]])["n_nonzero"] == 1
    clean = _cell(monkeypatch, [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    assert clean["n_nonzero"] == 0 and clean["max_diff"] == 0.0 and clean["ref_finite"] is True


@pytest.mark.parametrize("bad_pass, differing", [(0, 2), (1, 1), (None, 0)])
def test_the_command_line_check_counts_a_nan_in_any_pass(
    bad_pass: int | None, differing: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The script itself with a tiny stack: one normalization of the chosen pass returns NaN."""
    source = (REPO_ROOT / "scripts" / "check_cpu_determinism.py").read_text(encoding="utf-8")
    for old, new in (("d, L, B, S, H = 1152, 12, 16, 48, 4", "d, L, B, S, H = 8, 2, 2, 5, 2"), ("torch.randn(32000, d)", "torch.randn(6, d)")):
        assert source.count(old) == 1
        source = source.replace(old, new)
    rsqrt, calls, threads = torch.rsqrt, iter(range(1000)), torch.get_num_threads()

    def _rsqrt(x: torch.Tensor) -> torch.Tensor:
        out = rsqrt(x)
        return out * float("nan") if next(calls) // 2 == bad_pass else out  # two layers, one call each

    monkeypatch.setattr(torch, "rsqrt", _rsqrt)
    monkeypatch.setattr(sys, "argv", ["check_cpu_determinism.py", "1", "3"])
    try:
        exec(compile(source, "check_cpu_determinism.py", "exec"), {"__name__": "__main__"})
    finally:
        torch.set_num_threads(threads)
    out = json.loads(capsys.readouterr().out)
    assert out["fp32"]["n_nonzero"] == differing and out["bf16"]["n_nonzero"] == 0


def test_a_gpu_that_only_emulates_bf16_is_reported_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: bool(including_emulation))
    assert torch.cuda.is_bf16_supported() is True and device_mod.cuda_has_native_bf16() is False
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert device_mod.cuda_has_native_bf16() is True
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)  # a PyTorch without the parameter
    assert device_mod.cuda_has_native_bf16() is True


def test_the_runtime_record_uses_the_native_bf16_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    class Props:
        total_memory = 16 * 1024**3

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: Props())
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Test GPU")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: bool(including_emulation))
    assert device_mod.describe_runtime("cuda")["cuda_bf16_supported"] is False

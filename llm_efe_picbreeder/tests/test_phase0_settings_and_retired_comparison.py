"""The settings file of Paper 3 Phase 0 holds only keys that its script reads; the before-and-after comparison is retired."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]


def _load(stem: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_settings_{stem}", PKG_ROOT / "scripts" / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_phase0_settings_are_read_and_unknown_keys_are_refused(tmp_path: Path) -> None:
    load_settings = _load("run_p3_phase0_sanity").load_settings
    assert load_settings(PKG_ROOT / "configs" / "p3_phase0_sanity.yaml") == {"seed": 42, "num_threads": 6}
    cfg = tmp_path / "other.yaml"
    cfg.write_text("experiment:\n  seed: 7\n  output_dir: x\ngraft:\n  rho: 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\['graft', 'experiment.output_dir'\]"):
        load_settings(cfg)
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "missing.yaml")


def test_the_comparison_with_replaced_results_says_why_it_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)  # the script sets six threads on import
    with pytest.raises(SystemExit, match="replaced by later runs"):
        _load("run_wave_c_p2_p3_reverify").main()

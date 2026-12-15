"""Tests for the Paper 3 replot helpers and the data-derived figure limits."""

from __future__ import annotations

import math
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import replot_paper3_figures as rp  # noqa: E402
import run_p3_suite_b_gemma2 as g2  # noqa: E402


def test_nan_for_none_restores_non_finite_values_recursively() -> None:
    out = rp.nan_for_none({"a": None, "b": [1.0, None, {"c": None}], "d": "x"})
    assert math.isnan(out["a"]) and math.isnan(out["b"][1]) and math.isnan(out["b"][2]["c"])
    assert out["b"][0] == 1.0 and out["d"] == "x"


def test_log_ylim_contains_every_positive_value() -> None:
    lo, hi = g2._log_ylim_from_data([4.4e-6, 2e-4, 0.12, float("nan"), 0.0], headroom_decades=2.0)
    assert lo < 4.4e-6 and hi > 0.12 * 99
    assert g2._log_ylim_from_data([]) == (1e-6, 1.0)

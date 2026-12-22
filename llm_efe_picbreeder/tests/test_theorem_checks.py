"""Run the numerical theorem checks of Paper 2 and of the merged draft and test the stated inequalities.

Both scripts use synthetic data only (numpy, no model) and take about ten seconds each.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("theorems")
    running = {name: subprocess.Popen([sys.executable, str(SCRIPTS / f"check_theorems_{name}.py"), str(folder / f"{name}.json")], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for name in ("paper2", "merged_draft")}
    out = {}
    for name, process in running.items():
        _, err = process.communicate(timeout=110)
        assert process.returncode == 0, err.decode(errors="replace")[-800:]
        out[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return out


def test_paper2_bounds_hold_under_their_hypotheses(results: dict[str, dict[str, Any]]) -> None:
    r = results["paper2"]
    for row in r["T1_1"]:
        assert row["lam1_over_n"] >= row["lower"] and row["erank"] <= row["upper"]
    assert r["T1_2_max_ratio_to_bound"] <= 1.0
    assert r["T2A"]["min_eig"] > -1e-12 and r["T2A"]["max_change_I"] <= 1e-12
    assert r["T2B_i_kernel"]["violations"] == r["T2B_ii_two_winners"]["violations"] == r["T2B_i_features"]["condition_mismatches"] == 0
    assert r["T4_1"]["violations"] == 0 and r["P3"]["violations"] == [0, 0, 0]
    assert r["P2"]["kernel_max_ratio_to_bound"] <= 1.0


def test_paper2_statements_that_need_their_hypotheses(results: dict[str, dict[str, Any]]) -> None:
    """The cases that the appendix marks as failures when a hypothesis is dropped do fail."""
    r = results["paper2"]
    assert r["T2B_i_features"]["drops"] > 0 and r["T2B_i_features"]["drops_when_norm_not_smaller"] == 0
    assert r["P2"]["features_max_ratio_to_bound"] > 1.0
    assert r["P3"]["example_cos"] > 0.9995 and r["P3"]["example_len"] == 2


def test_first_two_steps_of_adam(results: dict[str, dict[str, Any]]) -> None:
    r = results["paper2"]["P4"]
    assert r["adam"]["step1_min"] == pytest.approx(1.0, abs=1e-4)
    assert r["predicted_step2"] == pytest.approx(1.999**0.5 / 1.9)
    assert r["adam"]["step2_max"] == pytest.approx(r["predicted_step2"], abs=1e-3)
    assert r["sgd_step2_scaling"] == pytest.approx(100.0, rel=0.01)  # second order in the step size


def test_merged_draft_bounds(results: dict[str, dict[str, Any]]) -> None:
    r = results["merged_draft"]
    assert r["F1_containment"]["max_leak"] < 1e-12
    assert r["F6_tail_kl"]["max_kl_over_bound"] <= 1.0
    assert r["F7_isolation_closed_adam"]["untouched_kl"] == 0.0 < r["F7_isolation_open_adam"]["untouched_kl"]
    assert r["A5_random"]["exact_violations"] == r["A5_random"]["corollary_violations"] == 0.0 < r["A5_random"]["unconditioned_bound_violations"]
    assert r["A12_block_disjoint"]["kl_on_other_task"] == 0.0 < r["A12_block_slot_leak"]["kl_on_other_task"]

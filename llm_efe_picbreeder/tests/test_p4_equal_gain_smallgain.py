"""Experiment E2 (``docs/reading-rules_2026-12-28_e2.md``): confined and unconfined edits at small gains.

Synthetic curves and config checks only; no model is loaded and no outcome is computed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from test_p4_equal_gain import _load_script, run

PKG_ROOT = Path(__file__).resolve().parents[1]
sg = _load_script("analyze_p4_equal_gain_smallgain")


def test_read_pair_takes_the_first_snapshot_that_reaches_the_level() -> None:
    a = {"step": [1, 2, 3], "lift": [0.05, 0.6, 1.0], "kl": [1e-3, 2e-2, 8e-2], "test": [0.0, 0.5, 0.9], "norm": [1, 1, 1]}
    b = {"step": [1, 2, 3], "lift": [0.1, 0.2, 0.4], "kl": [1e-4, 4e-4, 1.6e-3], "test": [0.1, 0.2, 0.4], "norm": [1, 1, 1]}
    out = sg.read_pair(a, b)
    assert out["l_star"] == 0.4 and out["entered"]
    # level 0.1: a at its second snapshot (0.6), b at its first (0.1)
    assert out["d"][0.25] == pytest.approx(math.log(2e-2 / 1e-4))
    assert out["over_a"][0.25] == pytest.approx(6.0) and out["over_b"][0.25] == pytest.approx(1.0)
    assert out["test"][0.25] == pytest.approx(0.5 - 0.1)
    # level 0.4: a at 0.6, b at its third snapshot
    assert out["d"][1.0] == pytest.approx(math.log(2e-2 / 1.6e-3))
    assert not sg.read_pair({**a, "lift": [0.0, 0.0, 0.05]}, b)["entered"]


def _curves(factor: float, *, step_a: float = 0.02, step_b: float = 0.02, n_c2: int = 16) -> dict[str, dict[Any, Any]]:
    """``a`` changes ``factor`` times as much as ``b`` at equal gain; the gains are resolved in steps of the given size."""
    out: dict[str, dict[Any, Any]] = {"free_r4": {}, "span64_attr": {}}
    for m in sg.MODELS:
        keys = [(m, 42, "c1", s) for s in range(1, 7)] + [(m, 42, "c2", s) for s in range(1, n_c2 + 1)]
        for i, k in enumerate(keys):
            wobble = 1.0 + 0.01 * (i % 3)
            for arm, scale, step in (("free_r4", factor * wobble, step_a), ("span64_attr", 1.0, step_b)):
                lift = [step * t for t in range(1, int(round(0.8 / step)) + 1)]
                out[arm][k] = {"step": list(range(len(lift))), "lift": lift, "kl": [scale * x * x for x in lift], "test": lift, "norm": lift}
    return out


def test_primary_cases_and_the_direction_of_an_overshoot() -> None:
    for factor, want in ((1.0, "refuted"), (6.0, "supported")):
        res = sg.reading(_curves(factor), *sg.PRIMARY, sg.SMALL)
        assert res["n_clusters"] == 18 and sg.verdict(res) == (want, [])
    # the unconfined edit in one large step: its ratio is too high, so support is not read and refutation is
    coarse_a = sg.reading(_curves(6.0, step_a=0.8), *sg.PRIMARY, sg.SMALL)
    assert coarse_a["overshoot_a"] > sg.MAX_OVERSHOOT
    case, barred = sg.verdict(coarse_a)
    assert case == "supported" and barred
    coarse_b = sg.reading(_curves(1.0, step_b=0.8), *sg.PRIMARY, sg.SMALL)
    assert coarse_b["overshoot_b"] > sg.MAX_OVERSHOOT
    case, barred = sg.verdict(coarse_b)
    assert case == "refuted" and barred
    assert sg.verdict(sg.reading(_curves(1.0), *sg.PRIMARY, sg.SMALL), ["units missing"]) == ("refuted", ["units missing"])
    few = _curves(1.0)
    for arm in few:
        few[arm] = {k: v for k, v in few[arm].items() if k[2] == "c1"}
    assert sg.verdict(sg.reading(few, *sg.PRIMARY, sg.SMALL)) == ("undecided", [])


@pytest.mark.parametrize("model", ["gemma3_1b", "gemma2_2b"])
def test_configs_differ_from_experiment_3_in_rate_steps_and_snapshots(model: str) -> None:
    """Both models get 140 and 112 steps; the suites of Gemma-2-2B were shorter in experiment 3."""
    new = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_smallgain_{model}.yaml")
    old = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{model}.yaml")
    run.check_config(new)
    assert sg.model_of(new) == model
    assert new["experiment"]["arms"] == list(("free_r4", "span64", "span64_attr")) and new["experiment"]["seeds"] == [42]
    for block in ("model", "routing", "controls"):
        assert new[block] == old[block]
    for suite, steps in (("suite_c1", 140), ("suite_c2", 112)):
        assert new[suite]["steps_per_task"] == steps >= 4 * old[suite]["steps_per_task"]
        assert new[suite]["lr_modular"] == pytest.approx(old[suite]["lr_modular"] / 10)
        assert {k: v for k, v in new[suite].items() if k not in ("steps_per_task", "lr_modular")} == {
            k: v for k, v in old[suite].items() if k not in ("steps_per_task", "lr_modular")
        }
    assert {k: v for k, v in new["equal_gain"].items() if k != "snapshot_steps"} == {
        k: v for k, v in old["equal_gain"].items() if k != "snapshot_steps"
    }
    assert run.snapshot_steps(new, "c1")[-1] == 140 and run.snapshot_steps(new, "c2")[-1] == 112
    units = run.plan_units(new["experiment"]["arms"], [42], 42)
    assert len([u for u in units if u.kind == "train"]) == 66
    unit = run.Unit("train", "c1", 1, 42, "span64")
    assert run.unit_header(new, unit) != run.unit_header(old, unit)

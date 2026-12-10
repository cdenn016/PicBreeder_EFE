"""Pure-function tests of the registered H4 gate scorer (``llm_efe_picbreeder.diagnostics.h4_gates``).

Synthetic per-seed statistics only: no model, SAE or evolution run.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from llm_efe_picbreeder.diagnostics.h4_gates import (
    combine_h4_verdicts,
    required_wins,
    score_h4_gates,
)

SEEDS = [42, 137, 256, 512, 1024]


def _const(v: float, n: int = 5) -> list[float]:
    return [float(v) + 0.001 * i for i in range(n)]


def _all_confirm() -> dict[str, dict[str, list[float]]]:
    """Every confirmation passes and no refutation fires."""
    pca_ref = [0.10, 0.12, 0.11, 0.09, 0.13]
    return {
        # Twins 4x the EFE fraction; Fixed-Goal 3x (does not match: ratio > 1.3).
        "novel_map_fraction": {
            "cascading_efe": _const(0.1), "cascading_efe:sgd_twin": _const(0.4), "cascading_efe:relu_twin": _const(0.4),
            "fixed_goal": _const(0.3),
        },
        # EFE lower than both twins and Fixed-Goal on every seed: p two-sided = 0.0625 < 0.25.
        "pca_active_sym_energy": {
            "cascading_efe": pca_ref, "cascading_efe:sgd_twin": [x + 0.2 for x in pca_ref],
            "cascading_efe:relu_twin": [x + 0.3 for x in pca_ref], "fixed_goal": [x + 0.1 for x in pca_ref],
        },
        "active_mid_sweep_jitter": {
            "cascading_efe": _const(0.01), "cascading_efe:sgd_twin": _const(0.05), "cascading_efe:relu_twin": _const(0.06),
        },
        "active_fact_r": {
            "cascading_efe": _const(0.8), "cascading_efe:sgd_twin": _const(0.3), "cascading_efe:relu_twin": _const(0.2),
        },
        "forgetting_compat_concept_adam": {"cascading_efe": _const(0.001), "cascading_efe:sgd_twin": _const(0.01)},
        "forgetting_compat_concept_adam_dense_ufr_x": {"cascading_efe": _const(0.005)},
        # Advantage 10x on compatible, 1x on incompatible: rho_compat > 1.25 rho_incompat.
        "forgetting_incompat_xor_adam": {"cascading_efe": _const(0.01), "cascading_efe:sgd_twin": _const(0.01)},
        "adapt_ratio_compat_concept_adam": {"cascading_efe": _const(0.2)},
        "adapt_ratio_incompat_xor_adam": {"cascading_efe": _const(0.25), "cascading_efe:sgd_twin": _const(0.3)},
    }


def _status(res: dict[str, Any], cid: str) -> str:
    return next(c["status"] for c in res["clauses"] if c["id"] == cid)


def test_required_wins_matches_registered_four_of_five() -> None:
    assert required_wins(5) == 4 and required_wins(10) == 8 and required_wins(4) == 4 and required_wins(1) == 1


def test_all_confirmations_pass_gives_go() -> None:
    res = score_h4_gates(_all_confirm(), SEEDS, max_layerize_diff=3e-7)
    assert res["verdict"] == "GO", res
    assert not res["fired_refutations"] and not res["failed_confirmations"] and not res["undetermined"]
    assert {c["id"] for c in res["clauses"]} >= {
        "C1_lossless", "C2_novel_maps_vs_sgd", "C2_novel_maps_vs_relu", "C3_pca_vs_sgd", "C3_pca_vs_relu",
        "C4_jitter_vs_sgd", "C4_jitter_vs_relu", "C4_fact_r_vs_sgd", "C4_fact_r_vs_relu", "C5_adam_forgetting",
        "C5_incompatible_dissociation", "R1_sgd_twin_matches", "R2_forgetting_fails", "R3_dissociation_fails",
        "R4_fixed_goal_matches",
    }
    assert all("inputs" in c for c in res["clauses"])


def test_fixed_goal_match_clause_fires_no_go() -> None:
    mv = _all_confirm()
    # Fixed-Goal novel maps 1.2x the EFE value and PCA indistinguishable (alternating signs, p = 1).
    mv["novel_map_fraction"]["fixed_goal"] = _const(0.12)
    ref = mv["pca_active_sym_energy"]["cascading_efe"]
    mv["pca_active_sym_energy"]["fixed_goal"] = [x + d for x, d in zip(ref, (0.01, -0.01, 0.01, -0.01, 0.0))]
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    assert _status(res, "R4_fixed_goal_matches") == "fires"
    assert res["verdict"] == "NO-GO" and res["fired_refutations"] == ["R4_fixed_goal_matches"]
    r4 = next(c for c in res["clauses"] if c["id"] == "R4_fixed_goal_matches")
    assert r4["inputs"]["novel_map"]["ratio_ctrl_over_efe"] == pytest.approx(0.122 / 0.102, rel=1e-6)
    assert r4["inputs"]["pca"]["p_two_sided"] > 0.25


def test_mixed_outcome_is_partial() -> None:
    mv = _all_confirm()
    # Novel maps only 2x fewer than the ReLU twin (confirmation fails) but not a match (2x > 1.3x): no refutation.
    mv["novel_map_fraction"]["cascading_efe:relu_twin"] = _const(0.2)
    # Fact(r) lower than the SGD twin.
    mv["active_fact_r"]["cascading_efe:sgd_twin"] = _const(0.9)
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    assert res["verdict"] == "PARTIAL"
    assert set(res["failed_confirmations"]) == {"C2_novel_maps_vs_relu", "C4_fact_r_vs_sgd"}
    assert not res["fired_refutations"]


def test_forgetting_failure_fires_its_registered_refutation() -> None:
    mv = _all_confirm()
    mv["forgetting_compat_concept_adam_dense_ufr_x"]["cascading_efe"] = _const(0.0001)  # UFR+X forgets less
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    assert _status(res, "C5_adam_forgetting") == "fail" and _status(res, "R2_forgetting_fails") == "fires"
    assert res["verdict"] == "NO-GO"


def test_nan_and_missing_inputs_are_undetermined_never_go() -> None:
    mv = _all_confirm()
    del mv["active_mid_sweep_jitter"]  # missing metric
    nan = float("nan")
    mv["novel_map_fraction"]["fixed_goal"] = [nan] * 5  # every seed parity-excluded
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=None)
    assert res["verdict"] == "PARTIAL"
    assert {"C1_lossless", "C4_jitter_vs_sgd", "C4_jitter_vs_relu"} <= set(res["undetermined"])
    # Fixed-Goal novel ratio is undefined; PCA alone (p = 0.0625) already rules out a match, so R4 is clear.
    assert _status(res, "R4_fixed_goal_matches") == "clear"
    # Undetermined novel ratio with an indistinguishable PCA keeps R4 undetermined rather than firing.
    ref = mv["pca_active_sym_energy"]["cascading_efe"]
    mv["pca_active_sym_energy"]["fixed_goal"] = [x + d for x, d in zip(ref, (0.01, -0.01, 0.01, -0.01, 0.0))]
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    assert _status(res, "R4_fixed_goal_matches") == "undetermined" and res["verdict"] == "PARTIAL"


def test_parity_dropped_seeds_are_excluded_from_both_sides() -> None:
    mv = _all_confirm()
    nan = float("nan")
    # Seed 137 has no parity port for the EFE arm: the forgetting comparison runs on four seeds, needing 4 wins.
    mv["forgetting_compat_concept_adam"]["cascading_efe"][1] = nan
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    c5 = next(c for c in res["clauses"] if c["id"] == "C5_adam_forgetting")
    cmp = c5["inputs"]["vs_dense_sgd_twin"]
    assert cmp["n"] == 4 and cmp["required_wins"] == 4 and cmp["comparison"]["seeds_dropped"] == [137]
    assert res["verdict"] == "GO"


def test_sgd_twin_match_fires_r1_and_combined_verdicts() -> None:
    mv = _all_confirm()
    mv["novel_map_fraction"]["cascading_efe:sgd_twin"] = _const(0.11)
    ref = mv["pca_active_sym_energy"]["cascading_efe"]
    mv["pca_active_sym_energy"]["cascading_efe:sgd_twin"] = [x + d for x, d in zip(ref, (0.01, -0.01, 0.01, -0.01, 0.0))]
    res = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    assert "R1_sgd_twin_matches" in res["fired_refutations"] and res["verdict"] == "NO-GO"
    assert combine_h4_verdicts({"a": "GO", "b": "NO-GO"}) == "NO-GO"
    assert combine_h4_verdicts({"a": "GO", "b": "GO"}) == "GO"
    assert combine_h4_verdicts({"a": "GO", "b": "PARTIAL"}) == "PARTIAL"
    assert combine_h4_verdicts({}) == "PARTIAL"
    assert math.isfinite(next(c for c in res["clauses"] if c["id"] == "R1_sgd_twin_matches")["inputs"]["pca"]["p_two_sided"])


def _fake_teacher_result(reg: dict[str, Any], *, legacy_pass: bool) -> dict[str, Any]:
    stat = {"ratio_b_over_a": 3.0, "a_wins": 5}
    return {
        "seeds": SEEDS,
        "max_layerize_diff_all_ports": 1e-7,
        "twin_parity_summary": {"sgd_r2_mean": 0.995, "sgd_psnr_mean": 40.0},
        "gates": {"lossless_ports_le_1e5": True, "dense_sgd_twin_parity": True, "novel_maps_ge_2_5x_and_4of5": True,
                  "pca_lg_beats_sgd_4of5": True, "adam_ufrx_forgetting_beats_both_4of5": True,
                  "incompatible_control_dissociation": True, "all_core_h4_gates_pass": legacy_pass},
        "paired_stats": {k: stat for k in ("casc_efe_vs_sgd_novel_frac", "casc_efe_vs_sgd_pca_sym",
                                           "compat_adam_sparse_vs_sgdtwin", "compat_adam_sparse_vs_ufrx")},
        "double_dissociation_summary": {"compat_adam_sgdtwin_over_sparse_ratio": 4.0, "incompat_adam_sgdtwin_over_sparse_ratio": 1.0,
                                        "compat_adam_sparse_adapt_ratio_mean": 0.2, "incompat_adam_sparse_adapt_ratio_mean": 0.25},
        "h4_registered_gates": reg,
    }


def test_script_verdict_never_says_go_when_a_registered_refutation_fires() -> None:
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_phase1_track1_ufr.py"
    spec = importlib.util.spec_from_file_location("_h4_run_phase1_track1_ufr", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    mv = _all_confirm()
    mv["novel_map_fraction"]["fixed_goal"] = _const(0.12)
    ref = mv["pca_active_sym_energy"]["cascading_efe"]
    mv["pca_active_sym_energy"]["fixed_goal"] = [x + d for x, d in zip(ref, (0.01, -0.01, 0.01, -0.01, 0.0))]
    no_go = score_h4_gates(mv, SEEDS, max_layerize_diff=3e-7)
    go = score_h4_gates(_all_confirm(), SEEDS, max_layerize_diff=3e-7)
    # Legacy gates all pass on both LLM teachers, the algorithmic companion fails: the old code said CONDITIONAL GO.
    results = {
        "gemma3_1b": _fake_teacher_result(no_go, legacy_pass=True),
        "gemma2_2b": _fake_teacher_result(go, legacy_pass=True),
        "algo_mod_p17": _fake_teacher_result(go, legacy_pass=False),
    }
    v = mod._build_h4_verdict(results)
    assert v["status"].startswith("NO-GO") and "CONDITIONAL" not in v["status"]
    assert v["registered_verdict"] == "NO-GO" and v["registered_by_teacher"]["gemma3_1b"] == "NO-GO"
    results["gemma3_1b"] = _fake_teacher_result(go, legacy_pass=True)
    assert mod._build_h4_verdict(results)["status"].startswith("GO")

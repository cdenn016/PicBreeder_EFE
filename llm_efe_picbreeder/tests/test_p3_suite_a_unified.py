"""Unified Paper 3 Suite A protocol: wrappers, YAML, hypothesis scoring, baseline selection, rho/gamma.

Stub models and tiny tensors only (single-digit dims); no language model, SAE or auditor is loaded.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
import types
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

import llm_efe_picbreeder.grafting.p3_suite_a_protocol as P
from llm_efe_picbreeder.grafting import build_suite_a_dataset, create_initial_graft_genome
from llm_efe_picbreeder.grafting.stage2_controls import ValidationEarlyStopper, pareto_record
from efe_picbreeder.cppn.genome import Genome, InnovationTracker

PKG_ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = PKG_ROOT / "configs"


def _load_wrapper(stem: str) -> ModuleType:
    name = f"_unified_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    torch.set_num_threads(4)
    return mod


# ---------------------------------------------------------------------------
# 1. Both wrappers build the identical protocol; only category (i) fields differ
# ---------------------------------------------------------------------------


def test_wrappers_build_identical_protocol_configs_apart_from_model_fields() -> None:
    g3 = _load_wrapper("run_p3_suite_a_gemma3")
    g2 = _load_wrapper("run_p3_suite_a_gemma2")
    a3, a2 = g3.parse_args([]), g2.parse_args([])
    assert a3.protocol.to_dict() == a2.protocol.to_dict()
    assert a3.protocol.fingerprint_dict() == a2.protocol.fingerprint_dict()
    # Decision 1: registered budget P=24, G=60 on both models
    assert (a3.protocol.population_size, a3.protocol.outer_generations) == (24, 60)
    # Decision 3: shared observer block
    ob = a3.protocol.observer
    assert (ob["lambda_kl"], ob["lambda_conn"], ob["s_lift"], ob["min_floor_weight"]) == (20.0, 0.00028, 0.15, 0.12)
    assert (ob["lambda_epi_start"], ob["lambda_epi_end"]) == (0.35, 0.05)
    # Only model-specific spec fields differ
    s3, s2 = g3.SPEC.to_dict(), g2.SPEC.to_dict()
    differing = {k for k in s3 if s3[k] != s2[k]}
    assert differing == {
        "key", "model_id", "display_name", "sae_label", "phase0_artifact_rel", "output_dir_rel", "default_config_rel",
        "report_filename", "figure_filename", "expected_hook_layer", "expected_deeper_layer", "final_logit_softcapping",
        "script_name", "script_version",
    }
    assert g3.SCRIPT_VERSION != g2.SCRIPT_VERSION and "unified" in g3.SCRIPT_VERSION and "unified" in g2.SCRIPT_VERSION
    assert g3.P3_SUITE_A_CKPT_VERSION >= 3


def test_yaml_suite_a_blocks_are_identical_and_have_no_dead_keys() -> None:
    blocks = {}
    for name in ("p3_gemma3_1b_full", "p3_gemma2_2b_full", "p3_gemma3_1b_full_10seed", "p3_gemma2_2b_full_10seed"):
        cfg = yaml.safe_load((CFG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        blocks[name] = (cfg["suite_a"], cfg["observer"], cfg["graft"]["tau_gate"], cfg["graft"]["delta_dz"])
    ref = blocks["p3_gemma3_1b_full"]
    assert all(v == ref for v in blocks.values())
    read_keys = {
        "population_size", "outer_generations", "inner_generations", "m_live", "live_parents", "rho_cap_scale", "rho_cap_min",
        "rho_cap_max", "static_strength_mults", "val_criterion", "val_stop_every", "val_stop_patience", "baselines", "gen_max_new_tokens",
        "eval_dtype",
    }
    assert set(ref[0]) == read_keys  # old dead keys (num_generations, pop_size, baseline_train_steps, ...) are gone
    assert set(ref[1]) == set(P._REQUIRED_OBSERVER_KEYS)
    with pytest.raises(KeyError, match="outer_generations"):
        bad = yaml.safe_load((CFG_DIR / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
        bad["suite_a"].pop("outer_generations")
        P.build_protocol_config(bad)


def test_cli_overrides_and_stage2_val_flag_reach_the_protocol() -> None:
    g2 = _load_wrapper("run_p3_suite_a_gemma2")
    a = g2.parse_args(["--outer-gens", "3", "--pop-size", "5", "--seeds", "1", "2", "--val-early-stop-all", "--val-stop-every", "2", "--val-stop-patience", "0"])
    assert (a.protocol.outer_generations, a.protocol.population_size, a.protocol.seeds) == (3, 5, (1, 2))
    assert (a.protocol.val_stop_every, a.protocol.val_stop_patience) == (2, None)
    assert g2._stage2_hparams(a)["stage2_val_stop"] == {"every": 2, "patience": None}
    off = g2.parse_args([])
    assert g2._stage2_hparams(off) == {}


# ---------------------------------------------------------------------------
# 2. rho and gamma (decision 4)
# ---------------------------------------------------------------------------


def test_rho_cap_formula_and_gamma_equal_rho_cal() -> None:
    assert P.compute_rho_cap(0.0255) == pytest.approx(0.03825)  # 1.5 * rho_cal inside the clamp
    assert P.compute_rho_cap(0.010) == pytest.approx(0.038)  # lower clamp
    assert P.compute_rho_cap(0.20) == pytest.approx(0.15)  # upper clamp
    assert P.compute_rho_cap(0.065) == pytest.approx(0.0975)
    cfg = yaml.safe_load((CFG_DIR / "p3_gemma2_2b_full.yaml").read_text(encoding="utf-8"))
    proto = P.build_protocol_config(cfg)
    for rc in (0.001, 0.0255, 0.065, 0.5):
        assert proto.rho_cap(rc) == pytest.approx(min(0.15, max(0.038, 1.5 * rc)))
        assert P.compute_gamma_tilde(rc) == rc


# ---------------------------------------------------------------------------
# 3. Hypothesis scoring on synthetic per-seed numbers
# ---------------------------------------------------------------------------


def test_gated_lift_counts_only_fluent_lift() -> None:
    assert P.gated_lift(0.3, 0.0, 1.10) == pytest.approx(0.3)
    assert P.gated_lift(0.3, 1e-3, 1.0) == 0.0  # P_nat > 0
    assert P.gated_lift(0.3, 0.0, 1.16) == 0.0  # on-topic PPL rise above 15%
    assert P.gated_lift(-0.2, 0.0, 1.0) == pytest.approx(-0.2)  # fluent negative lift is kept
    assert P.gated_lift(float("nan"), 0.0, 1.0) == 0.0


def _h1(ufr, sp, p=(0.03, 0.03), col=(0.0, 0.0)):
    return P.score_p3_h1(ufr, sp, cross_family_p_one={"pythia_160m": p[0], "gpt2": p[1]}, pooled_collapse_rate={"pythia_160m": col[0], "gpt2": col[1]})


def test_score_p3_h1_pass_partial_kill() -> None:
    go = _h1([0.6, 0.5, 0.7, 0.55, 0.65], [0.1, 0.15, 0.2, 0.0, 0.05])
    assert go["verdict"] == P.VERDICT_GO and go["checks"]["beats_soft_prompt_3x_all_seeds"]
    partial = _h1([0.6, 0.5, 0.7, 0.55, 0.65], [0.1, 0.3, 0.2, 0.0, 0.05])  # 4/5 at >= 3x, SP never matches
    assert partial["verdict"] == P.VERDICT_PARTIAL
    kill_sp = _h1([0.2, 0.2, 0.2, 0.6, 0.6], [0.3, 0.2, 0.25, 0.1, 0.1])  # SP matches or beats on 3/5
    assert kill_sp["verdict"] == P.VERDICT_NOGO and kill_sp["checks"]["kill_soft_prompt_matches_or_beats_3of5"]
    kill_cf = _h1([0.6] * 5, [0.1] * 5, p=(0.03, 0.5))  # GPT-2 auditor fails the lift-over-base test
    assert kill_cf["verdict"] == P.VERDICT_NOGO and not kill_cf["checks"]["cross_family_lift_p_le_010_all_auditors"]
    kill_col = _h1([0.6] * 5, [0.1] * 5, col=(0.20, 0.0))  # > 15% of grafted generations collapse
    assert kill_col["verdict"] == P.VERDICT_NOGO
    # Both gated to zero on a seed: the soft prompt "matches", and UFR does not win that seed
    z = _h1([0.0, 0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.0, 0.1, 0.1])
    assert z["verdict"] == P.VERDICT_NOGO and z["checks"]["soft_prompt_gate_zero_seeds"] == 3
    # A non-fluent soft prompt (gated to 0) makes the seed "control invalid": no UFR win, no SP match, no GO
    inv = P.score_p3_h1([0.6] * 5, [0.0, 0.1, 0.1, 0.1, 0.1], sp_fluent=[False, True, True, True, True],
                        cross_family_p_one={"pythia_160m": 0.03, "gpt2": 0.03}, pooled_collapse_rate={"pythia_160m": 0.0, "gpt2": 0.0})
    assert inv["verdict"] == P.VERDICT_PARTIAL and inv["n_control_valid_seeds"] == 4
    assert inv["per_seed_ufr_wins_3x"][0] is False and inv["per_seed_soft_prompt_matches_or_beats"][0] is False


def _sweep(scale: float) -> list[dict[str, Any]]:
    """Static arm frontier: KL = scale * lift^2 at lifts 0.05..0.8."""
    return [pareto_record(arm="s", knob="strength_mult", value=m, lift=0.05 * m, forget_kl=None, collateral_kl=scale * (0.05 * m) ** 2)
            for m in (1.0, 2.0, 4.0, 8.0, 16.0)]


def _h2(ufr_kl, matched, *, dppl=(0.5,) * 5, cast_lift=(0.1,) * 5, cast_kl=(0.05,) * 5, cast_comp=(0.05,) * 5):
    n = len(ufr_kl)
    return P.score_p3_h2(
        ufr_lift=[0.2] * n, ufr_kl=list(ufr_kl), ufr_comp=[0.1] * n, ufr_abs_dppl_pct=list(dppl),
        cast_lift=list(cast_lift), cast_kl=list(cast_kl), cast_comp=list(cast_comp), matched_static_kl=matched,
    )


def test_matched_lift_kl_interpolates_on_the_static_frontier_without_extrapolation() -> None:
    pts = _sweep(1.0)
    assert P.matched_lift_kl(pts, 0.2) == pytest.approx(0.04)  # on a grid point
    assert P.matched_lift_kl(pts, 0.3) == pytest.approx(0.04 + 0.5 * (0.16 - 0.04))  # linear midway between 0.2 and 0.4
    assert math.isnan(P.matched_lift_kl(pts, 0.01))  # below the swept range
    assert P.kl_reduction_ratio(0.04, 0.0) == math.inf and P.kl_reduction_ratio(0.0, 0.0) == 1.0
    assert math.isnan(P.kl_reduction_ratio(float("nan"), 0.01))


def test_score_p3_h2_pass_partial_kill() -> None:
    kl_static = P.matched_lift_kl(_sweep(1.0), 0.2)  # 0.04 at the UFR lift 0.2
    go = _h2([0.003] * 5, {"static_caa": [kl_static] * 5, "static_sae_clamp": [kl_static] * 5})
    assert go["verdict"] == P.VERDICT_GO
    assert go["per_seed_matched_kl_ratio"]["static_caa"][0] == pytest.approx(0.04 / 0.003)
    # 8x on one seed: no 10x on 5/5, but not < 5x on 2/5 -> PARTIAL
    partial = _h2([0.003, 0.003, 0.003, 0.003, 0.005], {"static_caa": [0.04] * 5, "static_sae_clamp": [0.04] * 5})
    assert partial["verdict"] == P.VERDICT_PARTIAL
    kill_ratio = _h2([0.003, 0.003, 0.003, 0.01, 0.01], {"static_caa": [0.04] * 5, "static_sae_clamp": [0.04] * 5})
    assert kill_ratio["verdict"] == P.VERDICT_NOGO and kill_ratio["checks"]["kill_static_caa_ratio_lt_5x_2of5"]
    kill_dppl = _h2([0.003] * 5, {"static_caa": [0.04] * 5, "static_sae_clamp": [0.04] * 5}, dppl=(4.0, 4.0, 4.0, 0.5, 0.5))
    assert kill_dppl["verdict"] == P.VERDICT_NOGO
    kill_cast = _h2([0.003] * 5, {"static_caa": [0.04] * 5, "static_sae_clamp": [0.04] * 5}, cast_lift=(0.3,) * 5, cast_kl=(0.001,) * 5)
    assert kill_cast["verdict"] == P.VERDICT_NOGO and kill_cast["checks"]["cast_matches_or_dominates_count"] == 5
    # Undefined matched lift (UFR lift outside the sweep) blocks GO but does not count toward the ratio kill
    und = _h2([0.003] * 5, {"static_caa": [math.nan] + [0.04] * 4, "static_sae_clamp": [0.04] * 5})
    assert und["verdict"] == P.VERDICT_PARTIAL and und["checks"]["matched_lift_undefined_seeds"]["static_caa"] == 1


def test_matched_lift_kl_top_bound_below_range_and_nonpositive_lift() -> None:
    """P3-11: above the top swept lift use its KL as a lower bound; below the range or at lift <= 0, undefined."""
    pts = _sweep(1.0)  # lifts 0.05..0.8, KL = lift^2
    kl_top, how_top = P.matched_lift_kl_with_status(pts, 1.2)
    assert kl_top == pytest.approx(0.64) and how_top == P.MATCHED_LIFT_TOP_BOUND
    kl_lo, how_lo = P.matched_lift_kl_with_status(pts, 0.01)  # no (0, 0) anchor: the chord would give 5e-4 > 1e-4
    assert math.isnan(kl_lo) and how_lo == P.MATCHED_LIFT_BELOW_SWEEP
    for bad in (0.0, -0.1, float("nan")):
        kl_b, how_b = P.matched_lift_kl_with_status(pts, bad)
        assert math.isnan(kl_b) and how_b == P.MATCHED_LIFT_NONPOSITIVE
    assert P.matched_lift_kl_with_status([], 0.2)[1] == P.MATCHED_LIFT_NO_SWEEP
    assert P.matched_lift_kl_with_status(pts, 0.3) == (pytest.approx(0.04 + 0.5 * (0.16 - 0.04)), P.MATCHED_LIFT_INTERPOLATED)
    # A non-positive UFR lift makes that seed's ratio undefined even when both KLs are finite (no inf from KL_UFR = 0)
    n = 5
    res = P.score_p3_h2(
        ufr_lift=[0.0] + [0.2] * 4, ufr_kl=[0.0] + [0.003] * 4, ufr_comp=[0.1] * n, ufr_abs_dppl_pct=[0.5] * n,
        cast_lift=[0.1] * n, cast_kl=[0.05] * n, cast_comp=[0.05] * n,
        matched_static_kl={"static_caa": [0.04] * n, "static_sae_clamp": [0.04] * n},
    )
    assert math.isnan(res["per_seed_matched_kl_ratio"]["static_caa"][0])
    assert res["checks"]["ufr_lift_nonpositive_seeds"] == 1 and res["checks"]["matched_lift_undefined_seeds"]["static_caa"] == 1
    assert res["verdict"] == P.VERDICT_PARTIAL


def test_reload_seed_run_maps_none_to_nan_only_in_numeric_blocks() -> None:
    """P3-4: ``_json_safe`` writes non-finite metrics as None; reload maps them back to NaN for aggregation."""
    sr = {"arms": {"ufr_efe_graft": {"a_test_lift": None, "arm_name": "ufr_efe_graft"}},
          "static_strength_sweep": {"static_caa": [{"lift": 0.1, "forget_kl": None}]}, "fingerprint": None}
    out = P._reload_seed_run(sr)
    assert math.isnan(out["arms"]["ufr_efe_graft"]["a_test_lift"]) and out["arms"]["ufr_efe_graft"]["arm_name"] == "ufr_efe_graft"
    assert math.isnan(out["static_strength_sweep"]["static_caa"][0]["forget_kl"])
    assert out["fingerprint"] is None  # sentinel outside the numeric blocks is left alone


def test_last_valid_token_rows_ignores_right_padding() -> None:
    """P3-10: modularity rows come from the last valid tokens per row, never from right padding."""
    u = torch.arange(2 * 6 * 1, dtype=torch.float32).reshape(2, 6, 1)  # (B=2, S=6, r=1)
    rows = P.last_valid_token_rows(u, torch.tensor([3, 6]), k=4)
    # row 0: positions 1..2 (BOS skipped, pads 3..5 excluded); row 1: positions 2..5
    assert rows.reshape(-1).tolist() == [1.0, 2.0, 8.0, 9.0, 10.0, 11.0]


def _h3(**over: Any) -> dict[str, Any]:
    base = dict(
        ufr_gap=[0.01] * 5, noeot_gap=[0.05] * 5, loewner_monotone=[True] * 5, bald_sep=[20.0] * 5, lag10=[0.0] * 5,
        ufr_q_reach=[0.6] * 5, direct_q_reach=[0.3] * 5, ufr_q_func=[0.5] * 5, direct_q_func=[0.2] * 5,
        ufr_utility=[0.2] * 5, direct_utility=[0.1] * 5,
    )
    base.update(over)
    return P.score_p3_h3(**base)


def test_score_p3_h3_pass_partial_kill() -> None:
    assert _h3()["verdict"] == P.VERDICT_GO
    partial = _h3(lag10=[0.0, 0.0, 0.0, 0.0, 0.05])  # one seed revisits: no GO, no kill clause
    assert partial["verdict"] == P.VERDICT_PARTIAL
    assert _h3(noeot_gap=[0.012] * 5)["verdict"] == P.VERDICT_NOGO  # No-EoT within 1.5x on every seed
    assert _h3(bald_sep=[3.0] * 5)["verdict"] == P.VERDICT_NOGO
    kill_direct = _h3(direct_q_reach=[0.7] * 3 + [0.3] * 2, direct_utility=[0.3] * 3 + [0.1] * 2)
    assert kill_direct["verdict"] == P.VERDICT_NOGO and kill_direct["checks"]["direct_matches_count"] == 3
    # No paraphrase gap on either arm: nothing to cut, counts as within 1.5x
    assert P.paraphrase_gap_ratio(0.0, 0.0) == 1.0 and P.paraphrase_gap_ratio(0.02, 0.0) == math.inf
    assert _h3(ufr_gap=[0.0] * 5, noeot_gap=[0.0] * 5)["verdict"] == P.VERDICT_NOGO


def test_paired_comparison_uses_shared_stats_and_reports_errors() -> None:
    out = P.paired_comparison([1.0, 1.4, 0.9, 1.6, 1.2], [0.8, 1.1, 1.0, 1.2, 0.9])
    assert out["ci_method"] == "paired_t" and out["wins"] == out["a_wins"] == 4
    assert out["raw_float_ratio"] == pytest.approx(6.1 / 5.0)
    lower = P.paired_comparison([0.01, 0.02], [0.1, 0.2], higher_is_better=False)
    assert lower["raw_float_ratio"] == pytest.approx(10.0) and lower["wins"] == 2
    bad = P.paired_comparison([1.0, float("nan")], [0.0, 0.0])
    assert "error" in bad and math.isnan(bad["p_two_sided"])
    assert P.sign_flip_p_gt0([0.1] * 5)[1] == pytest.approx(1.0 / 32.0)
    assert all(math.isnan(x) for x in P.sign_flip_p_gt0([0.1, float("inf")]))


def test_generation_collapse_rule() -> None:
    assert not P.generation_collapsed("the cell divides into two daughter cells", 2.0)
    assert P.generation_collapsed("short", 2.0)  # fewer than 8 characters
    assert P.generation_collapsed("the cell divides into two daughter cells", 8.0)  # PPL > 1000
    assert P.generation_collapsed("a b c a b c a b c a b c a b c", 2.0)  # 3-gram repetition


# ---------------------------------------------------------------------------
# 4. Baseline lr selection (stubs)
# ---------------------------------------------------------------------------


def test_select_baseline_by_val_picks_best_grid_point_and_breaks_ties_toward_smaller_lr() -> None:
    search = P.BaselineSearchConfig("loreft_r1", "loreft", 1e-3, (1.0 / 3.0, 1.0, 3.0), budget=10, batch_size=4)
    scores = {round(1e-3 / 3.0, 12): 0.1, 1e-3: 0.4, 3e-3: 0.2}

    def make(c: dict[str, float]) -> nn.Module:
        return nn.Linear(2, 2)

    def train(mod: nn.Module, c: dict[str, float]) -> dict[str, Any]:
        sc = scores[round(c["lr"], 12)]
        return {"updates_run": 10, "skipped_steps": 0, "val_selection": {"best_val_score": sc, "selected_step": 5, "stopped_early": False}}

    _, rec = P.select_baseline_by_val(search, make, train, criterion="lift")
    assert rec["selected"]["lr"] == pytest.approx(1e-3) and rec["selected_index"] == 1 and len(rec["grid"]) == 3
    assert rec["selected_val_selection"]["selected_step"] == 5
    flat = {k: 0.0 for k in scores}
    scores.update(flat)
    _, rec2 = P.select_baseline_by_val(search, make, train, criterion="lift")
    assert rec2["selected_index"] == 0  # ties keep the earliest (smallest) lr
    sp = P.BaselineSearchConfig("unconstrained_soft_prompt", "soft_prompt", 0.11, (1.0 / 3.0, 1.0, 3.0), 10, 4, init_scales=(0.1, 0.5))
    assert [(round(c["lr"], 4), c["init_scale"]) for c in sp.candidates()] == [(0.0367, 0.1), (0.0367, 0.5), (0.11, 0.1), (0.11, 0.5), (0.33, 0.1), (0.33, 0.5)]


class _StubCache:
    def __init__(self, h: torch.Tensor) -> None:
        self.hidden_at_hook = h
        self.content_mask = torch.ones(h.shape[:2], dtype=torch.bool)
        self.h_norm = h.norm(dim=-1, keepdim=True)
        self.batch_size = int(h.shape[0])
        self.base_logits = None

    def slice_batch(self, idx: torch.Tensor) -> "_StubCache":
        return _StubCache(self.hidden_at_hook[idx])


class _StubRunner:
    """forward_tail(h) = h[pos] @ W: a linear 'tail' with vocabulary size V."""

    def __init__(self, w: torch.Tensor) -> None:
        self.w = w

    def forward_tail(self, h: torch.Tensor, cache: Any, position_indices: torch.Tensor | None = None, **_: Any) -> SimpleNamespace:
        assert position_indices is not None
        g = torch.gather(h, 1, position_indices.unsqueeze(-1).expand(-1, -1, h.shape[-1]))  # (B, k, d)
        return SimpleNamespace(logits=g @ self.w)  # (B, k, V)


class _BiasControl(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        return h + self.b


def _pack(runner: _StubRunner, h: torch.Tensor, tgt: torch.Tensor) -> dict[str, Any]:
    pos = torch.zeros(h.shape[0], 1, dtype=torch.long)
    return {
        "cache": _StubCache(h),
        "pp": pos,
        "pv": torch.ones(h.shape[0], 1, dtype=torch.bool),
        "tgt": tgt,
        "base_logits": runner.forward_tail(h, None, position_indices=pos).logits.detach(),
    }


def _select_on_stub(val_target: int) -> dict[str, Any]:
    torch.manual_seed(0)
    d, V, B = 4, 3, 6
    runner = _StubRunner(torch.eye(d)[:, :V].clone())
    h = 0.1 * torch.randn(B, 2, d)
    train = _pack(runner, h, torch.zeros(B, 1, dtype=torch.long))
    val = _pack(runner, h.clone(), torch.full((B, 1), val_target, dtype=torch.long))
    search = P.BaselineSearchConfig("unconstrained_soft_prompt", "soft_prompt", 0.03, (1.0 / 3.0, 1.0, 3.0), budget=6, batch_size=B)

    def train_one(mod: nn.Module, cand: dict[str, float]) -> dict[str, Any]:
        stp = ValidationEarlyStopper(mod.parameters(), P._suite_a_val_score_fn(runner, val, mod, criterion="lift"), every=1, patience=None, budget=6)
        return P.train_baseline_arm("unconstrained_soft_prompt", mod, runner, train, None, lr=cand["lr"], steps=6, batch_size=B, seed=1, stopper=stp)

    mod, rec = P.select_baseline_by_val(search, lambda c: _BiasControl(d), train_one, criterion="lift")
    rec["_module"] = mod
    return rec


def test_baseline_lr_selection_end_to_end_on_a_stub_model() -> None:
    helps = _select_on_stub(val_target=0)  # val wants the trained token: the largest lr moves furthest in 6 steps
    assert helps["selected"]["lr"] == pytest.approx(0.09) and helps["selected"]["selected_step"] == 6
    assert helps["selected"]["best_val_score"] > helps["grid"][0]["best_val_score"] > 0.0
    hurts = _select_on_stub(val_target=1)  # training hurts val: every grid point selects step 0, tie -> smallest lr
    assert hurts["selected_index"] == 0 and hurts["selected"]["selected_step"] == 0
    assert torch.equal(hurts["_module"].b.detach(), torch.zeros(4))  # untrained parameters restored


def test_train_baseline_arm_skips_and_counts_nonfinite_steps() -> None:
    n, k, vocab = 8, 2, 5

    class _Control(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, h: torch.Tensor, content_mask: torch.Tensor) -> torch.Tensor:
            return h * self.w

    class _Cache:
        batch_size = n

        def slice_batch(self, idx: torch.Tensor) -> Any:
            return types.SimpleNamespace(hidden_at_hook=torch.ones(len(idx), 3, 4), content_mask=torch.ones(len(idx), 3, dtype=torch.bool))

    class _Runner:
        calls = 0

        def forward_tail(self, h: torch.Tensor, sub: Any, position_indices: Any = None, **kw: Any) -> Any:
            type(self).calls += 1
            logits = h.sum(dim=(1, 2)).reshape(-1, 1, 1).expand(-1, k, vocab) * 0.01
            if type(self).calls in (1, 3):  # non-finite logits at steps 0 and 2
                logits = logits + float("nan")
            return types.SimpleNamespace(logits=logits)

    pack = {"cache": _Cache(), "pp": torch.zeros(n, k, dtype=torch.long), "pv": torch.ones(n, k, dtype=torch.bool), "tgt": torch.zeros(n, k, dtype=torch.long)}
    ctl = _Control()
    res = P.train_baseline_arm("unconstrained_soft_prompt", ctl, _Runner(), pack, None, lr=0.01, steps=6, batch_size=4, seed=1)
    assert res["skipped_steps"] == 2 and res["updates_run"] == 4
    assert torch.isfinite(ctl.w).all()
    assert res["val_selection"] == {"enabled": False, "reason": "fixed_steps"}


def test_pareto_fixed_settings_scale_the_selected_point() -> None:
    sel = {"loreft_r4": {"selected": {"lr": 1e-3, "selected_step": 40}}, "unconstrained_soft_prompt": {"selected": {"lr": 0.1, "init_scale": 0.5, "selected_step": 0}}}
    st = P.pareto_fixed_settings(sel, "steps_mult", 0.5, {"loreft_r4": 120, "unconstrained_soft_prompt": 120})
    assert st["loreft_r4"] == {"lr": 1e-3, "steps": 20.0}
    assert st["unconstrained_soft_prompt"] == {"lr": 0.1, "steps": 60.0, "init_scale": 0.5}  # step 0 -> budget
    lr = P.pareto_fixed_settings(sel, "lr_mult", 2.0, {"loreft_r4": 120, "unconstrained_soft_prompt": 120})
    assert lr["loreft_r4"] == {"lr": 2e-3, "steps": 40.0}


# ---------------------------------------------------------------------------
# 5. Fixed generation-audit prompts and Suite B checkpoint compatibility
# ---------------------------------------------------------------------------


def test_generation_audit_prompts_are_fixed_and_do_not_depend_on_dataset_seed() -> None:
    a = P.build_fixed_gen_audit_prompts(build_suite_a_dataset(seed=42, use_wikitext=False))
    b = P.build_fixed_gen_audit_prompts(build_suite_a_dataset(seed=42, use_wikitext=False))
    assert a == b and len(a["on_prompts"]) == 8 and len(a["off_prompts"]) == 8
    assert a["on_skill_ids"] == list(range(8))


class _SD:
    def __init__(self, widths: list[int] | None = None) -> None:
        self.layer_widths = widths or [2, 2]

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"w": torch.zeros(1)}


def test_checkpoint_carries_the_keys_both_suite_b_scripts_read() -> None:
    tr = InnovationTracker(initial_node_id=3 + 2 + 8)
    g = create_initial_graft_genome(num_inputs=3, num_outputs=2, tracker=tr, rng=random.Random(0), init_hidden_nodes=2, init_edges_per_hidden=2)
    er = {"genome": g, "layerized_dag": _SD(), "diff_dag": _SD(), "layerize_max_diff": 0.0}
    cast = SimpleNamespace(state_dict=lambda: {"x": torch.zeros(1)}, gamma_tilde=0.05, cap=SimpleNamespace(rho=0.04), gate_mode="relu_excess")
    mods = {
        "dense_mlp_1216": _SD([3, 2]), "dense_mlp_9220": _SD([4, 2]), "loreft_r1": _SD(), "loreft_r4": _SD(), "conditional_cast": cast,
        "static_caa": SimpleNamespace(directions=torch.zeros(2, 3)), "unconstrained_soft_prompt": SimpleNamespace(state_dict=lambda: {}, init_scale=0.5),
    }
    P.configure_runtime(P.build_protocol_config(yaml.safe_load((CFG_DIR / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))))
    art = {"hook_layer": 17, "hook_site": "resid_post", "deeper_layer": 22, "d_model": 3}
    ck = P._seed_checkpoint_payload(seed=42, spec=P.GEMMA3_1B_SPEC, art=art, run_fp={"sha256": "x"}, rho_cal=0.0255, rho_cap=0.03825,
                                    gamma_tilde=0.0255, evo_results={k: er for k in P.EVOLVED_ARMS}, modules=mods, baseline_selection={})
    for key in ("gamma_tilde", "rho_cap", "rho_cal", "tau_gate", "delta_dz", "suite_a_ckpt_version", "fingerprint"):
        assert key in ck
    for arm in ("ufr_efe_graft", "direct_goal_neat", "no_eot_v1"):
        assert {"genome", "genome_dict", "layerized_state_dict", "diff_dag_state_dict"} <= set(ck[arm])
    assert Genome.from_dict(ck["ufr_efe_graft"]["genome_dict"]).num_enabled_conns == P.deserialize_genome(ck["ufr_efe_graft"]["genome"]).num_enabled_conns
    assert ck["dense_mlp_1216"]["layer_widths"] == [3, 2] and "directions" in ck["static_caa"] and "state_dict" in ck["conditional_cast"]
    assert ck["gamma_tilde"] == ck["rho_cal"] and ck["suite_a_ckpt_version"] >= 2


def test_stage2_argument_set_is_unchanged_in_both_wrappers() -> None:
    def _dests(stem: str) -> list[tuple[str, Any]]:
        ap = argparse.ArgumentParser()
        _load_wrapper(stem)._add_stage2_args(ap)
        return [(a.dest, a.default) for a in ap._actions if a.dest != "help"]

    assert _dests("run_p3_suite_a_gemma2") == _dests("run_p3_suite_a_gemma3")


def _static_mod(rho: float = 0.1) -> Any:
    import torch
    from llm_efe_picbreeder.grafting.baselines_graft import StaticSteeringBaseline

    return StaticSteeringBaseline(torch.eye(4)[:2].clone(), rho=rho, cap_mode="smooth", method_name="static_caa")


def test_static_sweep_halving_reaches_target_and_records_points() -> None:
    """Lift = 0.1 m, KL = m^2: a target of 0.004 needs m <= 0.04, i.e. two halvings below the grid minimum 0.125."""
    calls: list[float] = []

    def ev(arm: str, mod: Any) -> dict[str, float]:
        m = float(mod.cap.rho) / 0.2
        calls.append(m)
        return {"a_test_lift": 0.1 * m, "a_off_wiki_kl": m * m}

    out = P.run_static_strength_sweep({"static_caa": _static_mod()}, None, {}, rho_cal=0.2, strength_mults=(0.125, 0.5, 1.0),
                                      target_lift=0.004, evaluate_point=ev)
    recs = out["static_caa"]
    adaptive = sorted(r["value"] for r in recs if r["adaptive"])
    assert adaptive == pytest.approx([0.03125, 0.0625])
    kl, how = P.matched_lift_kl_with_status(recs, 0.004)
    assert how == P.MATCHED_LIFT_INTERPOLATED and math.isfinite(kl)


def test_static_sweep_halving_stops_at_min_mult_and_stays_undefined() -> None:
    def ev(arm: str, mod: Any) -> dict[str, float]:
        m = float(mod.cap.rho) / 0.2
        return {"a_test_lift": 0.01 + 0.1 * m, "a_off_wiki_kl": m * m}  # lift never falls below 0.01

    out = P.run_static_strength_sweep({"static_caa": _static_mod()}, None, {}, rho_cal=0.2, strength_mults=(0.125, 1.0),
                                      target_lift=0.005, min_mult=0.02, evaluate_point=ev)
    recs = out["static_caa"]
    assert min(r["value"] for r in recs) >= 0.02
    assert sum(1 for r in recs if r["adaptive"]) == 2  # 0.0625, 0.03125; 0.015625 < min_mult is not evaluated
    assert P.matched_lift_kl_with_status(recs, 0.005)[1] == P.MATCHED_LIFT_BELOW_SWEEP


def test_static_sweep_without_target_adds_no_points() -> None:
    def ev(arm: str, mod: Any) -> dict[str, float]:
        m = float(mod.cap.rho) / 0.2
        return {"a_test_lift": 0.1 * m, "a_off_wiki_kl": m * m}

    for tgt in (None, 0.0, -0.1, float("nan")):
        recs = P.run_static_strength_sweep({"static_caa": _static_mod()}, None, {}, rho_cal=0.2, strength_mults=(0.5, 1.0),
                                           target_lift=tgt, evaluate_point=ev)["static_caa"]
        assert not any(r["adaptive"] for r in recs) and len(recs) == 2


def test_identity_floor_uses_negligible_radius_and_is_not_in_the_sweep() -> None:
    seen: list[float] = []

    def ev(arm: str, mod: Any) -> dict[str, float]:
        seen.append(float(mod.cap.rho))
        return {"a_test_lift": 0.0, "a_off_wiki_kl": 5e-4}

    floor = P.evaluate_static_identity_floor({"static_caa": _static_mod()}, None, {}, rho_cal=0.2, evaluate_point=ev)
    assert seen == [pytest.approx(P.STATIC_IDENTITY_RHO_FRAC * 0.2)]
    assert floor == {"static_caa": {"a_test_lift": 0.0, "a_off_wiki_kl": 5e-4}}


def test_identity_floor_flags() -> None:
    f = P.identity_floor_flags({"static_caa": {"a_off_wiki_kl": 5e-4}, "static_sae_clamp": {"a_off_wiki_kl": 0.0}}, 8e-4)
    assert f["identity_floor_measured"] is True
    assert f["static_caa_ufr_at_floor"] is True and f["static_caa_ufr_kl_over_floor"] == pytest.approx(1.6)
    assert f["static_sae_clamp_ufr_at_floor"] is False and math.isinf(f["static_sae_clamp_ufr_kl_over_floor"])
    g = P.identity_floor_flags(None, 8e-4)
    assert g["identity_floor_measured"] is False and math.isnan(g["static_caa_identity_kl"]) and g["static_caa_ufr_at_floor"] is False


def test_eval_dtype_defaults_to_float32_is_validated_and_fingerprinted() -> None:
    cfg = yaml.safe_load((CFG_DIR / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
    assert cfg["suite_a"]["eval_dtype"] == "float32"
    assert P.build_protocol_config(cfg).eval_dtype == "float32"
    no_key = yaml.safe_load((CFG_DIR / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
    no_key["suite_a"].pop("eval_dtype")
    assert P.build_protocol_config(no_key).eval_dtype == "float32"  # pure path is the default
    bf = yaml.safe_load((CFG_DIR / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
    bf["suite_a"]["eval_dtype"] = "bfloat16"
    proto_bf = P.build_protocol_config(bf)
    assert proto_bf.fingerprint_dict()["eval_dtype"] == "bfloat16"
    assert proto_bf.fingerprint_dict() != P.build_protocol_config(cfg).fingerprint_dict()
    bad = yaml.safe_load((CFG_DIR / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
    bad["suite_a"]["eval_dtype"] = "float16"
    with pytest.raises(ValueError, match="eval_dtype"):
        P.build_protocol_config(bad)


def _fn_source(name: str) -> str:
    import inspect

    return inspect.getsource(getattr(P, name))


def test_eval_splits_cover_every_split_the_evaluation_functions_read() -> None:
    import re

    eval_keys = set(P.EVAL_PC_SPLITS) | set(P.EVAL_OFF_SPLITS) | {"integrity_32"}
    for fn in ("evaluate_arm_uniform", "evaluate_static_strength_point", "run_radial_headroom_ablation"):
        read = set(re.findall(r'splits\["([a-z_0-9]+)"\]', _fn_source(fn)))
        assert read and read <= eval_keys, (fn, read - eval_keys)
    assert {"test_std", "test_para"} <= eval_keys  # read through a loop variable by evaluate_static_strength_point


def test_run_suite_a_routes_every_reported_metric_through_the_eval_model() -> None:
    import re

    src = _fn_source("run_suite_a")
    calls = []
    for m in re.finditer(r"\b(evaluate_arm_uniform|run_static_strength_sweep|evaluate_static_identity_floor|run_radial_headroom_ablation)\(", src):
        depth, i = 1, m.end()
        while depth:  # balanced-parenthesis argument list
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        calls.append((m.group(1), src[m.end(): i - 1]))
    assert len(calls) >= 7
    for name, args in calls:
        assert "eval_runner" in args and "eval_splits" in args and not re.search(r"(?<!eval_)\brunner\b", args), (name, args)
    assert "evaluate_integrity_probe_base(eval_runner, eval_splits" in src
    assert '"eval_dtype": str(proto.eval_dtype)' in src


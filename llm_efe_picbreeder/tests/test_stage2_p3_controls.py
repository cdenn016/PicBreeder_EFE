"""Stage 2 Paper 3 controls: library helpers and their wiring into the four P3 Suite A / Suite B scripts.

Tiny synthetic tensors and stub runners only; no model is loaded.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from llm_efe_picbreeder.grafting import build_suite_a_dataset, build_suite_b1_dataset, build_suite_b2_stream
from llm_efe_picbreeder.grafting.stage2_controls import (
    NO_ADAPTER_ARM,
    FrozenBaseAdapter,
    ValidationEarlyStopper,
    audit_leakage_beyond_hashes,
    audit_suite_leakage_beyond_hashes,
    build_pareto_grid,
    compare_at_matched_lift,
    interpolate_at_lift,
    lift_above_base_block,
    matched_lift_targets,
    pareto_frontier,
    pareto_record,
    resolve_suite_a_dataset_seed,
)

SCRIPTS = ("run_p3_suite_a_gemma2", "run_p3_suite_a_gemma3", "run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3")


def _load_script(name: str) -> ModuleType:
    here = Path(__file__).resolve()
    path = here.parents[1] / "scripts" / f"{name}.py"
    mod_name = f"_stage2_p3_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    torch.set_num_threads(4)  # some scripts pin 6 threads at import; keep the test process at 4
    return mod


# ---------------------------------------------------------------------------
# 1. No-adapter row and lift above base
# ---------------------------------------------------------------------------


def test_frozen_base_adapter_is_exact_identity_with_no_parameters() -> None:
    torch.manual_seed(0)
    h = torch.randn(2, 3, 5)
    cm = torch.ones(2, 3, dtype=torch.bool)
    mod = FrozenBaseAdapter()
    assert torch.equal(mod(h, cm), h)
    assert torch.equal(mod(h, cm, u_coords=torch.zeros(2, 3, 4), h_norm=h.norm(dim=-1, keepdim=True)), h)
    assert mod.num_trainable_parameters() == 0 and mod.num_active_parameters() == 0
    assert list(mod.parameters()) == []


def test_lift_above_base_block_reports_zero_for_base_and_flags_untestable_arms() -> None:
    base = [0.25, 0.22, 0.24, 0.23, 0.26]
    out = lift_above_base_block(
        {NO_ADAPTER_ARM: base, "ufr": [0.25, 0.22, 0.24, 0.23, 0.26], "lora": [0.45, 0.42, 0.44, 0.43, 0.46], "bad": [0.3, float("nan"), 0.3, 0.3, 0.3]},
        base,
        metric="top1",
    )
    assert out[NO_ADAPTER_ARM]["mean_lift"] == pytest.approx(0.0) and out[NO_ADAPTER_ARM]["seeds_above_base"] == 0
    assert out["ufr"]["mean_lift"] == pytest.approx(0.0)  # an arm sitting on the base floor shows zero lift
    assert out["lora"]["mean_lift"] == pytest.approx(0.2) and out["lora"]["seeds_above_base"] == 5
    assert out["lora"]["p_two_sided"] == pytest.approx(0.0625)  # exact sign-flip floor at n = 5
    assert "error" in out["bad"]


# ---------------------------------------------------------------------------
# 2. Matched-lift Pareto helpers
# ---------------------------------------------------------------------------


def test_build_pareto_grid_skips_main_point_and_rejects_bad_values() -> None:
    grid = build_pareto_grid(rho_mults=[0.5, 1.0, 2.0], step_mults=[2.0], lr_mults=[])
    assert [(p.knob, p.value) for p in grid] == [("rho_mult", 0.5), ("rho_mult", 2.0), ("steps_mult", 2.0)]
    with pytest.raises(ValueError):
        build_pareto_grid(lr_mults=[-1.0])


def test_pareto_frontier_drops_dominated_points_and_interpolates_without_extrapolating() -> None:
    pts = [
        pareto_record(arm="a", knob="k", value=1.0, lift=0.0, forget_kl=0.0, collateral_kl=0.0),
        pareto_record(arm="a", knob="k", value=2.0, lift=1.0, forget_kl=1.0, collateral_kl=0.0),
        pareto_record(arm="a", knob="k", value=3.0, lift=0.5, forget_kl=2.0, collateral_kl=0.0),  # dominated
        pareto_record(arm="a", knob="k", value=4.0, lift=2.0, forget_kl=3.0, collateral_kl=0.0),
    ]
    assert pareto_frontier(pts, metric="forget_kl") == [(0.0, 0.0), (1.0, 1.0), (2.0, 3.0)]
    assert interpolate_at_lift(pts, 0.5, metric="forget_kl") == pytest.approx(0.5)
    assert interpolate_at_lift(pts, 1.5, metric="forget_kl") == pytest.approx(2.0)
    assert math.isnan(interpolate_at_lift(pts, 2.5, metric="forget_kl"))
    assert math.isnan(interpolate_at_lift(pts, -0.1, metric="forget_kl"))


def test_pareto_frontier_keeps_flat_and_zero_sweeps_as_lower_envelope() -> None:
    """P3-7: equal-metric points at lower lift stay on m*(t) = min_{l >= t} m(l)."""
    def _rec(lift: float, kl: float) -> dict[str, Any]:
        return pareto_record(arm="a", knob="k", value=lift, lift=lift, forget_kl=kl, collateral_kl=0.0)

    flat = [_rec(0.1, 0.0), _rec(0.3, 0.0)]
    assert pareto_frontier(flat, metric="forget_kl") == [(0.1, 0.0), (0.3, 0.0)]
    assert interpolate_at_lift(flat, 0.2, metric="forget_kl") == pytest.approx(0.0)
    assert matched_lift_targets({0: flat}, {0: flat}, metric="forget_kl", n_targets=3) == pytest.approx([0.1, 0.2, 0.3])
    # Plateau then rise; a higher-metric point below the plateau is dominated; duplicate lift keeps the smaller metric
    mixed = [_rec(0.1, 0.5), _rec(0.2, 0.2), _rec(0.3, 0.2), _rec(0.3, 0.4), _rec(0.5, 0.6)]
    assert pareto_frontier(mixed, metric="forget_kl") == [(0.2, 0.2), (0.3, 0.2), (0.5, 0.6)]
    assert interpolate_at_lift(mixed, 0.25, metric="forget_kl") == pytest.approx(0.2)


def test_compare_at_matched_lift_pairs_seeds_on_the_common_lift_range() -> None:
    def _curve(slope: float, max_lift: float) -> list[dict[str, Any]]:
        return [
            pareto_record(arm="x", knob="k", value=v, lift=max_lift * v, forget_kl=slope * max_lift * v, collateral_kl=0.0)
            for v in (0.0, 0.25, 0.5, 1.0)
        ]

    a = {s: _curve(1.0, 2.0) for s in range(5)}  # forget KL = 1.0 x lift, lift range [0, 2]
    b = {s: _curve(3.0, 1.0) for s in range(5)}  # forget KL = 3.0 x lift, lift range [0, 1]
    targets = matched_lift_targets(a, b, metric="forget_kl", n_targets=3)
    assert targets == pytest.approx([0.0, 0.5, 1.0])
    res = compare_at_matched_lift(a, b, metric="forget_kl", target_lifts=[0.5, 1.5])
    row_in, row_out = res["targets"]
    assert row_in["per_seed_a"] == pytest.approx([0.5] * 5) and row_in["per_seed_b"] == pytest.approx([1.5] * 5)
    assert row_in["paired"]["a_wins"] == 5 and row_in["paired"]["mean_diff"] == pytest.approx(-1.0)
    assert row_out["n_dropped"] == 5 and "paired" not in row_out  # B never reached lift 1.5: no extrapolation


# ---------------------------------------------------------------------------
# 3. Validation-based selection
# ---------------------------------------------------------------------------


def test_validation_early_stopper_selects_best_step_and_restores_parameters() -> None:
    p = nn.Parameter(torch.zeros(1))

    def val_fn() -> float:
        x = float(p.item())
        return x if x <= 2.0 else 4.0 - x  # peak at x = 2

    st = ValidationEarlyStopper([p], val_fn, every=1, patience=2, budget=10)
    st.start()
    n = 0
    for n in range(1, 11):
        with torch.no_grad():
            p += 1.0
        if st.after_update(n):
            break
    info = st.finish(n)
    assert info["enabled"] and info["selected_step"] == 2 and info["stopped_early"] and info["budget"] == 10
    assert float(p.item()) == pytest.approx(2.0)


def test_validation_early_stopper_without_patience_trains_full_budget_on_cadence() -> None:
    p = nn.Parameter(torch.zeros(1))
    calls: list[float] = []

    def val_fn() -> float:
        calls.append(float(p.item()))
        return -abs(float(p.item()) - 3.0)

    st = ValidationEarlyStopper([p], val_fn, every=2, patience=None, budget=7)
    st.start()
    for n in range(1, 8):
        with torch.no_grad():
            p += 1.0
        assert not st.after_update(n)
    info = st.finish(7)
    assert [s for s, _ in info["val_evals"]] == [0, 2, 4, 6, 7] and info["updates_run"] == 7
    assert info["selected_step"] in (2, 4) and not info["stopped_early"]
    assert ValidationEarlyStopper.disabled_record("flag_off") == {"enabled": False, "reason": "flag_off"}


def test_library_stopper_matches_suite_b_gemma2_g4_stopper_on_the_same_sequence() -> None:
    mod = _load_script("run_p3_suite_b_gemma2")
    seq = [0.0, 0.1, 0.3, 0.2, 0.25, 0.1, 0.05]
    pa, pb = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    V = 3
    pack = {"base_logits": torch.zeros(1, 1, V), "target_ids": torch.zeros(1, 1, dtype=torch.long), "pred_valid": torch.ones(1, 1, dtype=torch.bool)}

    def logits_fn() -> torch.Tensor:
        r"""Target log-prob lift $x - \log(e^x + 2) + \log 3 = L$ for $e^x = 2e^L / (3 - e^L)$."""
        lg = torch.zeros(1, 1, V, dtype=torch.float64)
        lift = seq[int(round(float(pb.item())))]
        lg[0, 0, 0] = math.log(2.0 * math.exp(lift) / (3.0 - math.exp(lift)))
        return lg

    lib = ValidationEarlyStopper([pa], lambda: seq[int(round(float(pa.item())))], every=1, patience=2)
    old = mod.ValEarlyStopper([pb], logits_fn, pack, every=1, patience=2)
    lib.start()
    old.check(0)
    stop_lib = stop_old = None
    for n in range(1, len(seq)):
        with torch.no_grad():
            if stop_lib is None:
                pa += 1.0
            if stop_old is None:
                pb += 1.0
        if stop_lib is None and lib.after_update(n):
            stop_lib = n
        if stop_old is None and old.check(n):
            stop_old = n
    assert stop_lib == stop_old == 4
    assert lib.finish(stop_lib)["selected_step"] == old.finish(stop_old)["chosen_step"] == 2


class _StubCache:
    def __init__(self, h: torch.Tensor) -> None:
        self.hidden_at_hook = h
        self.content_mask = torch.ones(h.shape[:2], dtype=torch.bool)
        self.h_norm = h.norm(dim=-1, keepdim=True)
        self.batch_size = int(h.shape[0])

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
        "pred_pos": pos,
        "pred_valid": torch.ones(h.shape[0], 1, dtype=torch.bool),
        "target_ids": tgt,
        "u_coords": torch.zeros(h.shape[0], h.shape[1], 2),
        "base_logits": runner.forward_tail(h, None, position_indices=pos).logits.detach(),
    }


def test_suite_a_trained_arm_records_selected_step_and_restores_when_training_hurts_val() -> None:
    # Unified Suite A protocol (both models): every trained arm runs under the library stopper by default.
    from llm_efe_picbreeder.grafting import p3_suite_a_protocol as proto_mod

    torch.manual_seed(0)
    d, V, B = 4, 3, 6
    runner = _StubRunner(torch.eye(d)[:, :V].clone())
    h = 0.1 * torch.randn(B, 2, d, dtype=torch.float32)

    def _pk(hh: torch.Tensor, tgt: torch.Tensor) -> dict[str, Any]:
        p = _pack(runner, hh, tgt)
        return {"cache": p["cache"], "pp": p["pred_pos"], "pv": p["pred_valid"], "tgt": p["target_ids"], "base_logits": p["base_logits"]}

    train_pack = _pk(h, torch.zeros(B, 1, dtype=torch.long))  # train pushes token 0 up
    val_pack = _pk(h.clone(), torch.ones(B, 1, dtype=torch.long))  # val wants token 1: training hurts val
    ctl = _BiasControl(d)
    stopper = ValidationEarlyStopper(ctl.parameters(), proto_mod._suite_a_val_score_fn(runner, val_pack, ctl, criterion="lift"), every=1, patience=2, budget=8)
    out = proto_mod.train_baseline_arm("unconstrained_soft_prompt", ctl, runner, train_pack, None, lr=0.5, steps=8, batch_size=B, seed=1, stopper=stopper)
    sel = out["val_selection"]
    assert sel["enabled"] and sel["selected_step"] == 0 and sel["stopped_early"] and sel["budget"] == 8
    assert torch.equal(ctl.b.detach(), torch.zeros(d))  # update 0 ("do not train") restored
    off = proto_mod.train_baseline_arm("unconstrained_soft_prompt", _BiasControl(d), runner, train_pack, None, lr=0.5, steps=3, batch_size=B, seed=1)
    assert off["val_selection"] == {"enabled": False, "reason": "fixed_steps"}


# ---------------------------------------------------------------------------
# 4. Leakage audit beyond hashes
# ---------------------------------------------------------------------------


def test_leakage_audit_counts_shared_leading_words_entities_and_effective_n() -> None:
    it = lambda p, c: SimpleNamespace(prompt=p, continuation=c)  # noqa: E731
    train = [it("The Kepler-Vexis light curve shows", "a cold planet"), it("Plain prompt", "an ocean world")]
    test = [
        it("The Kepler-Vexis phase curve shows", "a cold star"),  # first 2 words shared, entity reused
        it("Orion-Kael remnant", "a hot shell"),  # first word shared only, new entity
        it("Nothing coined here", "an Ocean  world"),  # duplicate of a train continuation up to case/space
        it("Nothing coined here", "an ocean world"),
    ]
    r = audit_leakage_beyond_hashes(train, test)
    assert r["n_test"] == 4
    assert r["test_cont_first1_shared_frac"] == pytest.approx(1.0)
    assert r["test_cont_first2_shared_frac"] == pytest.approx(0.75)
    assert r["test_prompt_coined_entity_reuse_frac"] == pytest.approx(0.25)
    assert r["shared_coined_entities"] == ["Kepler-Vexis"]
    assert r["unique_test_continuations"] == 3


def test_suite_leakage_audit_reproduces_audit_g14_entity_reuse_on_b2_t2() -> None:
    ds = build_suite_a_dataset(seed=42, use_wikitext=False)
    rep = audit_suite_leakage_beyond_hashes(ds, build_suite_b1_dataset(ds), build_suite_b2_stream(ds))
    assert set(rep) >= {"suite_a", "suite_b1", "suite_b2", "note"}
    b2 = rep["suite_b2"]
    t2 = next(v for k, v in b2.items() if k.startswith("T2"))
    assert t2["test_prompt_coined_entity_reuse_frac"] == pytest.approx(1.0)
    assert t2["unique_test_continuations"] == 16 and t2["n_test"] == 32  # 16 unique continuations x 2 framings
    for v in b2.values():
        for key in ("test_cont_first1_shared_frac", "test_cont_first2_shared_frac", "test_prompt_coined_entity_reuse_frac", "effective_n_frac"):
            assert 0.0 <= v[key] <= 1.0


# ---------------------------------------------------------------------------
# 5. Dataset seed
# ---------------------------------------------------------------------------


def test_dataset_seed_helper_and_seed_only_moves_off_topic_pools() -> None:
    assert resolve_suite_a_dataset_seed(137, follow_run_seed=False) == 42
    assert resolve_suite_a_dataset_seed(137, follow_run_seed=True) == 137
    a, b = build_suite_a_dataset(seed=42, use_wikitext=False), build_suite_a_dataset(seed=137, use_wikitext=False)
    for sn in a.skill_names:  # the scripts assert this before re-caching only the off-topic splits
        assert [x.prompt for x in a.test_std[sn]] == [x.prompt for x in b.test_std[sn]]
        assert [x.continuation for x in a.evo_v0[sn]] == [x.continuation for x in b.evo_v0[sn]]
    sb_a, sb_b = build_suite_b2_stream(a), build_suite_b2_stream(b)
    assert [x.prompt for x in sb_a.tasks[0].test] == [x.prompt for x in sb_b.tasks[0].test]


def test_ten_seed_presets_differ_from_the_five_seed_configs_only_in_seeds_name_folders_and_corrected_settings() -> None:
    import yaml

    from llm_efe_picbreeder.grafting.p3_suite_b_protocol import CORRECTED_SETTINGS

    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    for m in ("gemma3_1b", "gemma2_2b"):
        base = yaml.safe_load((cfg_dir / f"p3_{m}_full.yaml").read_text(encoding="utf-8"))
        ten = yaml.safe_load((cfg_dir / f"p3_{m}_full_10seed.yaml").read_text(encoding="utf-8"))
        assert ten["experiment"]["seeds"][:5] == base["experiment"]["seeds"] and len(set(ten["experiment"]["seeds"])) == 10
        # no file of the five-seed runs is replaced, and Suite B starts from the ten-seed checkpoints
        folders = [ten["experiment"].pop(k) for k in ("suite_a_output_dir", "suite_b_output_dir", "suite_a_checkpoints_dir")]
        assert all(f.split("/")[3].endswith("_10seed") for f in folders) and folders[2] == folders[0] + "/checkpoints"
        for blk in (ten, base):
            blk["experiment"].pop("seeds")
            blk["experiment"].pop("name")
        # the five-seed config names the settings of the stored runs, the ten-seed one those with which P3-H4 can be scored
        named = [[blk["suite_b1"].pop(k) for k in ("eval_dtype", "curve_every", "random_sparse_match")] + [blk["suite_b2"].pop("t0_lora_selection")] for blk in (base, ten)]
        assert named == [["bfloat16" if m == "gemma3_1b" else "float32", 0, "edges", "fixed_budget"], list(CORRECTED_SETTINGS.values())]
        assert ten == base


# ---------------------------------------------------------------------------
# Wiring into the four scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", SCRIPTS)
def test_stage2_flags_default_off_and_leave_fingerprint_inputs_unchanged(name: str) -> None:
    mod = _load_script(name)
    ap = argparse.ArgumentParser()
    mod._add_stage2_args(ap)
    args = ap.parse_args([])
    assert not args.val_early_stop_all and not args.pareto_sweep and not args.dataset_seed_follows_run_seed
    assert mod._stage2_hparams(args) == {}
    assert mod._stage2_val_stop_cfg(args) is None and mod._stage2_pareto_grid(args) is None
    on = ap.parse_args(["--val-early-stop-all", "--val-stop-patience", "0", "--pareto-sweep", "--pareto-rho-mults", "0.5", "2",
                        "--dataset-seed-follows-run-seed"])
    assert mod._stage2_val_stop_cfg(on) == {"every": 5, "patience": None}
    assert [(p.knob, p.value) for p in mod._stage2_pareto_grid(on)][:2] == [("rho_mult", 0.5), ("rho_mult", 2.0)]
    hp = mod._stage2_hparams(on)
    assert set(hp) == {"stage2_val_stop", "stage2_pareto", "stage2_dataset_seed_follows_run_seed"}


def test_stage2_argument_sets_are_identical_across_the_four_scripts() -> None:
    def _dests(name: str) -> list[tuple[str, Any]]:
        ap = argparse.ArgumentParser()
        _load_script(name)._add_stage2_args(ap)
        return [(a.dest, a.default) for a in ap._actions if a.dest != "help"]

    ref = _dests(SCRIPTS[0])
    for name in SCRIPTS[1:]:
        assert _dests(name) == ref


@pytest.mark.parametrize("name", ("run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3"))
def test_suite_b_scripts_run_the_no_adapter_arm_and_aggregate_tolerates_old_payloads(name: str) -> None:
    mod = _load_script(name)
    assert NO_ADAPTER_ARM in mod.B2_ALL_ARMS and NO_ADAPTER_ARM not in mod.B2_GRADIENT_ARMS
    new = {"seed": 1, "suite_b2": {"arms": {a: {} for a in mod.B2_ALL_ARMS}}}
    old = {"seed": 2, "suite_b2": {"arms": {a: {} for a in mod.B2_ALL_ARMS if a != NO_ADAPTER_ARM}}}
    assert NO_ADAPTER_ARM in mod._present_b2_arms([new])
    assert NO_ADAPTER_ARM not in mod._present_b2_arms([new, old])


@pytest.mark.parametrize("name", ("run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3"))
def test_suite_b_stage2_aggregate_reports_lift_above_base_and_matched_lift(name: str) -> None:
    mod = _load_script(name)
    lift_k, fkl_k, col_k = mod.B2_SWEEP_KEYS["lift"], mod.B2_SWEEP_KEYS["forget_kl"], mod.B2_SWEEP_KEYS["collateral_kl"]
    top1_k = lift_k.replace("lift", "top1")
    runs = []
    for s in range(5):
        arms = {
            NO_ADAPTER_ARM: {"summary": {top1_k: 0.25, lift_k: 0.0, fkl_k: 0.0, col_k: 0.0}},
            "ufr_efe_graft_adam": {"summary": {top1_k: 0.25, lift_k: 0.002, fkl_k: 0.001, col_k: 0.0001}},
            "loreft_r4": {"summary": {top1_k: 0.40 + 0.01 * s, lift_k: 1.0, fkl_k: 1.0, col_k: 0.1}},
        }
        sweep = mod._b2_pareto_records({"arms": arms}, "main", 1.0)
        sweep += [
            pareto_record(arm="ufr_efe_graft_adam", knob="rho_mult", value=4.0, lift=0.5, forget_kl=0.2, collateral_kl=0.01),
            pareto_record(arm="loreft_r4", knob="steps_mult", value=0.25, lift=0.25, forget_kl=0.5, collateral_kl=0.05),
        ]
        runs.append({"seed": s, "suite_b2": {"arms": arms}, "pareto_sweep": sweep})
    orig = mod._present_b2_arms
    try:
        mod._present_b2_arms = lambda sr: (NO_ADAPTER_ARM, "ufr_efe_graft_adam", "loreft_r4")
        out = mod._b2_stage2_aggregate(runs)
    finally:
        mod._present_b2_arms = orig
    assert out["top1_above_base"]["ufr_efe_graft_adam"]["mean_lift"] == pytest.approx(0.0)
    assert out["top1_above_base"]["loreft_r4"]["seeds_above_base"] == 5
    cmp = out["matched_lift_forget_kl"]["ufr_efe_graft_adam_vs_loreft_r4"]
    row = cmp["targets"][len(cmp["targets"]) // 2]
    assert row["paired"]["n"] == 5  # both curves span lift [0.25, 0.5]
    assert all(t["target_lift"] >= 0.25 - 1e-12 and t["target_lift"] <= 0.5 + 1e-12 for t in cmp["targets"])

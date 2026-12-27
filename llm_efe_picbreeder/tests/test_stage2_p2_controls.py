"""Tests for the stage 2 Paper 2 controls (peer review 2026-12-09, section 3 and 5c).

Tiny synthetic inputs only; no LLM, SAE or tokenizer is loaded. Script modules are imported for
their pure helpers.
"""

from __future__ import annotations

import csv
import importlib.util
import itertools
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import InnovationTracker
from llm_efe_picbreeder.diagnostics import stage2_controls as s2
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    _finetune_single_condition,
    make_track1_edit_masks_and_targets,
    run_track1_adaptation_sweep,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    Track1FieldScorer,
    create_initial_track1_genome,
    make_synthetic_teacher_dataset,
    mutate_track1_genome,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import (
    SharedDenseMLPTwin,
    create_initial_shared_router_genome,
    make_synthetic_bridge_dataset,
    run_shared_bridge_adaptation_sweep,
    run_shared_bridge_forgetting_suite,
)

PKG_ROOT = Path(__file__).resolve().parents[1]
_MODULES: dict[str, ModuleType] = {}


def _load_script(stem: str) -> ModuleType:
    if stem in _MODULES:
        return _MODULES[stem]
    name = f"_stage2_{stem}"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _MODULES[stem] = mod
    return mod


# ---------------------------------------------------------------------------
# Control 1: twin parity and comparisons against every control arm
# ---------------------------------------------------------------------------


def test_twin_parity_requires_both_thresholds() -> None:
    assert s2.twin_meets_parity(0.995, 40.0)
    assert not s2.twin_meets_parity(0.995, 37.9)  # R^2 alone is not enough
    assert not s2.twin_meets_parity(0.98, 45.0)  # PSNR alone is not enough
    assert not s2.twin_meets_parity(float("nan"), 45.0)
    rec = s2.port_parity_record({"sgd": {"r2": 0.999, "psnr": 41.0}, "relu": {"r2": 0.9, "psnr": 30.0}})
    assert rec["twins"]["sgd"]["meets_parity"] and not rec["twins"]["relu"]["meets_parity"]
    assert rec["port_ok"] is False
    rec_sgd_only = s2.port_parity_record(
        {"sgd": {"r2": 0.999, "psnr": 41.0}, "relu": {"r2": 0.9, "psnr": 30.0}}, required_twins=["sgd"]
    )
    assert rec_sgd_only["port_ok"] is True
    summ = s2.summarize_port_parity([rec, rec_sgd_only])
    assert (summ["num_ports"], summ["num_ports_included"], summ["num_ports_excluded"]) == (2, 1, 1)
    assert summ["per_twin"]["relu"]["n_missing_parity"] == 2
    assert summ["per_twin"]["sgd"]["r2_min"] == pytest.approx(0.999)


def test_paired_vs_control_drops_nonfinite_seeds_and_holm() -> None:
    ref = [1.0, 2.0, float("nan"), 4.0, 5.0]
    ctrl = [2.0, 3.0, 1.0, 5.0, 7.0]
    cmp = s2.paired_vs_control(ref, ctrl, higher_is_better=False, seeds=[1, 2, 3, 4, 5])
    assert cmp["status"] == "ok" and cmp["n"] == 4
    assert cmp["seeds_dropped"] == [3] and cmp["seeds_used"] == [1, 2, 4, 5]
    assert cmp["a_wins"] == 4 and cmp["p_two_sided"] == pytest.approx(0.125)
    assert s2.paired_vs_control([float("nan")], [1.0], higher_is_better=True)["status"] == "no_valid_pairs"

    block = s2.build_control_comparison_block(
        {"m1": {"ref": [1.0, 2.0, 3.0], "c1": [0.0, 1.0, 2.5], "c2": [5.0, 6.0, 7.0]}, "m2": {"ref": [1.0, 1.0, 1.0], "c1": [2.0, 2.0, 2.0]}},
        {"m1": True, "m2": False},
        reference="ref",
        controls=["c1", "c2", "missing"],
        seeds=[7, 8, 9],
        parity_filtered={"m1": True},
    )
    assert block["holm_family_size"] == 3
    assert set(block["metrics"]["m1"]["vs"]) == {"c1", "c2"}
    assert block["metrics"]["m1"]["parity_filtered"] and not block["metrics"]["m2"]["parity_filtered"]
    for m in block["metrics"].values():
        for c in m["vs"].values():
            assert c["p_two_sided_holm"] >= c["p_two_sided"]
    md = "\n".join(s2.render_control_comparison_markdown(block, title="t"))
    assert "`c2`" in md and "parity-filtered" in md


# ---------------------------------------------------------------------------
# Control 2: matched-adaptation interference
# ---------------------------------------------------------------------------


def test_interference_at_adaptation_interpolates_on_frontier() -> None:
    pts = [(0.2, 0.02), (0.5, 0.05), (0.5, 0.20), (0.8, 0.30), (0.6, 0.40)]
    fr = s2.pareto_lower_frontier(pts)
    assert fr == [(0.0, 0.0), (0.2, 0.02), (0.5, 0.05), (0.8, 0.30)]
    assert s2.interference_at_adaptation(pts, 0.1) == pytest.approx(0.01)
    assert s2.interference_at_adaptation(pts, 0.65) == pytest.approx(0.05 + 0.25 * 0.5)
    assert s2.interference_at_adaptation(pts, 0.8) == pytest.approx(0.30)
    assert math.isnan(s2.interference_at_adaptation(pts, 0.9))  # never reached: no extrapolation
    assert math.isnan(s2.interference_at_adaptation(pts, 0.1, include_origin=False))
    assert s2.adaptation_fraction(2.0, 0.5) == pytest.approx(0.75)


def test_matched_adaptation_comparison_pairs_seeds() -> None:
    # Arm "low" interferes half as much as "high" at every adaptation; "short" never exceeds 0.3.
    curves = {
        "low": {s: [[(a, 0.5 * a * (1 + 0.1 * s)) for a in (0.2, 0.4, 0.8)]] for s in range(5)},
        "high": {s: [[(a, a * (1 + 0.1 * s)) for a in (0.2, 0.4, 0.8)]] for s in range(5)},
        "short": {s: [[(0.3, 0.01)]] for s in range(5)},
    }
    assert s2.common_adaptation_level(curves, fraction=1.0) == pytest.approx(0.3)
    res = s2.matched_adaptation_comparison(curves, reference="low", controls=["high", "short"], levels=[0.6], seeds=list(range(5)))
    lv = res["levels"]["0.6"]
    c_hi = lv["vs"]["high"]
    assert c_hi["a_wins"] == 5 and c_hi["p_two_sided"] == pytest.approx(1.0 / 16.0)
    assert lv["interference_per_seed"]["low"][0] == pytest.approx(0.3)
    assert lv["vs"]["short"]["status"] == "no_valid_pairs"
    assert lv["vs"]["short"]["seeds_dropped"] == list(range(5))
    assert "Adaptation level" in "\n".join(s2.render_matched_adaptation_markdown(res, title="x"))


def _tiny_track1_genome(seed: int = 3) -> Any:
    rng = random.Random(seed)
    tracker = InnovationTracker(initial_node_id=7)
    cfg = NEATConfig(add_node_rate=0.4, add_conn_rate=0.4, max_nodes=10, max_conns=20)
    g = create_initial_track1_genome(6, 1, tracker, rng, init_hidden_nodes=2, init_sparse_inputs=3)
    for _ in range(4):
        mutate_track1_genome(g, cfg, tracker, rng)
    validate_dag_invariants(g)
    return g


def test_track1_adaptation_sweep_matches_fixed_lr_suite() -> None:
    torch.manual_seed(0)
    ds = make_synthetic_teacher_dataset(n_points=64, m_concepts=6, d_epi=8, seed=5)
    g = _tiny_track1_genome()
    lay = LayerizedDAG(g, num_inputs=6, num_outputs=1)
    twin = lay.clone_model()
    twin.reinitialize_lecun(seed=1)
    sweep = run_track1_adaptation_sweep(
        g, lay, twin, twin, ds, target_concept_idx=0, lrs_adam=[1e-3, 5e-3], lrs_sgd=[8e-2], step_grid=[1, 2, 4]
    )
    pts = sweep["points"]
    assert len(pts) == 1 * (2 + 1) * 4 * 3  # edit x lrs x models x recorded steps
    assert all(math.isfinite(p["adaptation"]) and p["interference"] >= 0.0 for p in pts)
    # Recording along one trajectory equals a separate fixed-lr run of that length.
    with torch.no_grad():
        base = lay(ds.coords)[:, 0].detach().cpu()
    mask, tgt = make_track1_edit_masks_and_targets(ds.coords, base, ds.concept_fields[:, 0])["compat_concept"]
    ref = _finetune_single_condition(
        lay.clone_model(), ds.coords, base, mask, tgt, dataset=ds, scorer=Track1FieldScorer(ds),
        target_concept_idx=0, model_kind="dense_ufr_x", optimizer_kind="adam", edit_kind="compat_concept", steps=4, lr=5e-3,
    )
    p4 = [p for p in pts if p["model_kind"] == "dense_ufr_x" and p["optimizer"] == "adam" and p["lr"] == 5e-3 and p["steps"] == 4]
    assert len(p4) == 1
    assert p4[0]["interference"] == pytest.approx(ref.held_out_mse, rel=1e-5, abs=1e-12)
    assert 1.0 - p4[0]["adaptation"] == pytest.approx(ref.in_mask_adaptation_ratio, rel=1e-5, abs=1e-12)


def test_track3_adaptation_sweep_matches_forgetting_suite() -> None:
    torch.manual_seed(0)
    ds = make_synthetic_bridge_dataset(n_train=48, n_val=16, num_concepts=8, seed=3)
    rng = random.Random(2)
    g_efe = create_initial_shared_router_genome(8, 8, InnovationTracker(initial_node_id=16), rng, init_hidden_nodes=3)
    g_dir = create_initial_shared_router_genome(8, 8, InnovationTracker(initial_node_id=16), rng, init_hidden_nodes=3)
    lay = LayerizedDAG(g_efe, num_inputs=8, num_outputs=8, output_mode="sigmoid")
    sgd_twin = lay.clone_model()
    sgd_twin.reinitialize_lecun(seed=4)
    lora_twin = SharedDenseMLPTwin([8, 16, 8], seed=5)
    sweep = run_shared_bridge_adaptation_sweep(
        g_efe, g_dir, lay, sgd_twin, lora_twin, ds, lrs_adam=[5e-3], lrs_sgd=[8e-2, 0.16], step_grid=[1, 3], seed=9
    )
    pts = sweep["points"]
    assert len(pts) == (1 + 2) * 5 * 2
    assert {p["model_kind"] for p in pts} == {"efe_sparse_dag", "dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin", "direct_neat_sparse"}
    fg = run_shared_bridge_forgetting_suite(
        g_efe, g_dir, lay, sgd_twin, lora_twin, ds, steps_single=3, steps_seq3=1, lr_adam=5e-3, lr_sgd=8e-2, seed=9
    )
    for m_kind in ("efe_sparse_dag", "dense_sgd_twin", "direct_neat_sparse"):
        ref = fg["results"][f"compat_single_adam_{m_kind}"]
        p = [q for q in pts if q["model_kind"] == m_kind and q["optimizer"] == "adam" and q["steps"] == 3][0]
        assert p["interference"] == pytest.approx(ref["other_channels_forgetting_mse"], rel=1e-5, abs=1e-12)
        assert p["interference_val"] == pytest.approx(ref["other_channels_val_forgetting_mse"], rel=1e-5, abs=1e-12)
        assert 1.0 - p["adaptation"] == pytest.approx(ref["target_adapt_ratio"], rel=1e-5, abs=1e-12)
    assert sweep["single_edit_slot"] == fg["single_edit_slot"]


# ---------------------------------------------------------------------------
# Control 1 and 2 wiring in the Phase 1 and Phase 7 aggregators
# ---------------------------------------------------------------------------


def _fake_track1_elite(rng: np.random.Generator, *, twin_ok: bool) -> dict[str, Any]:
    def maps() -> dict[str, float]:
        return {"novel_map_fraction": float(rng.uniform(0, 1)), "pca_active_sym_energy": float(rng.uniform(0, 1))}

    def sweeps() -> dict[str, float]:
        return {"active_fact_r": float(rng.uniform(0, 1)), "valid_fact_fraction": float(rng.uniform(0, 1))}

    results = {
        f"{e}_{o}_{m}": {"held_out_mse": float(rng.uniform(0, 0.01)), "in_mask_adaptation_ratio": float(rng.uniform(0, 1))}
        for e in ("compat_concept", "incompat_xor")
        for o in ("adam", "sgd")
        for m in ("sparse_dag", "dense_ufr_x", "dense_sgd_twin", "dense_relu_twin")
    }
    return {
        "maps_efe": maps(), "maps_sgd": maps(), "maps_relu": maps(),
        "sweeps_efe": sweeps(), "sweeps_sgd": sweeps(), "sweeps_relu": sweeps(),
        "forgetting": {"results": results},
        "port_parity": s2.port_parity_record(
            {"sgd": {"r2": 0.999 if twin_ok else 0.5, "psnr": 40.0}, "relu": {"r2": 0.999, "psnr": 40.0}}
        ),
        "adaptation_sweep": {
            "points": [
                {"edit": "compat_concept", "optimizer": "adam", "model_kind": mk, "adaptation": a, "interference": a * k}
                for mk, k in (("sparse_dag", 0.1), ("dense_ufr_x", 0.2), ("dense_sgd_twin", 0.3), ("dense_relu_twin", 0.4))
                for a in (0.3, 0.6, 0.9)
            ]
        },
    }


def test_phase1_stage2_block_excludes_ports_and_compares_every_arm() -> None:
    mod = _load_script("run_phase1_track1_ufr")
    rng = np.random.default_rng(0)
    seeds = [1, 2, 3, 4]
    per_seed = {
        arm: [{"seed": s, "elites": [_fake_track1_elite(rng, twin_ok=True), _fake_track1_elite(rng, twin_ok=(s != 2 or arm != "cascading_efe"))]} for s in seeds]
        for arm in ("cascading_efe", "flat_efe", "fixed_goal")
    }
    audit_cfg = {"matched_adaptation": {"enabled": True, "levels": [0.5], "common_level_fraction": 0.9}}
    out = mod._build_stage2_track1(per_seed, seeds, audit_cfg)
    assert out["port_parity_summary"]["num_ports_excluded"] == 1
    # Parity-filtered seed mean of seed 2 for cascading uses only the first elite.
    e0 = per_seed["cascading_efe"][1]["elites"][0]
    assert out["seed_metric_values"]["novel_map_fraction"]["cascading_efe"][1] == pytest.approx(e0["maps_efe"]["novel_map_fraction"])
    # PCA symmetry is not filtered: both elites enter.
    e1 = per_seed["cascading_efe"][1]["elites"][1]
    pca_mean = 0.5 * (e0["maps_efe"]["pca_active_sym_energy"] + e1["maps_efe"]["pca_active_sym_energy"])
    assert out["seed_metric_values"]["pca_active_sym_energy"]["cascading_efe"][1] == pytest.approx(pca_mean)
    vs = out["efe_vs_controls"]["metrics"]["forgetting_compat_concept_adam"]["vs"]
    assert set(vs) == {"flat_efe", "fixed_goal", "cascading_efe:sgd_twin", "cascading_efe:relu_twin"}
    assert "flat_efe:sgd_twin" in out["arm_vs_own_twins"]["flat_efe"]["metrics"]["novel_map_fraction"]["vs"]
    # dense_ufr_x forgetting exists only for evolved arms, so twins are not compared on it.
    assert set(out["efe_vs_controls"]["metrics"]["forgetting_compat_concept_adam_dense_ufr_x"]["vs"]) == {"flat_efe", "fixed_goal"}
    ma = out["matched_adaptation"]["conditions"]["compat_concept_adam"]
    c = ma["comparison"]["levels"]["0.5"]["vs"]["cascading_efe/dense_sgd_twin"]
    assert c["status"] == "ok" and c["a_wins"] == 4
    md_lines: list[str] = []
    summary = {"teachers": {"t": {"stage2_controls": out}}}
    for t_key, td in summary["teachers"].items():
        md_lines.extend(s2.render_control_comparison_markdown(td["stage2_controls"]["efe_vs_controls"], title=t_key))
    assert any("fixed_goal" in ln for ln in md_lines)


def _fake_track3_run(seed: int, rng: np.random.Generator, *, lora_ok: bool) -> dict[str, Any]:
    arms4 = ("efe_modular_router", "direct_multitask_neat", "dense_sgd_twin", "dense_lora_twin")
    arms5 = (*arms4, "dense_ufr_plus_x")
    models = ("efe_sparse_dag", "dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin", "direct_neat_sparse")
    fields = ("other_channels_forgetting_mse", "other_channels_val_forgetting_mse", "target_adapt_ratio", "cumulative_untouched5_mse", "prev_edited_forgetting_mse")
    return {
        "seed": seed,
        "ports_and_parity": {
            "sgd_twin_parity": {"mean_concept_r2": 0.995, "per_concept_r2": [0.995] * 8, "psnr": 40.0},
            # The twin that misses parity does so on channel 7 alone, which the router has not learned.
            "lora_twin_parity": {"mean_concept_r2": 0.995 if lora_ok else 0.96, "per_concept_r2": [0.995] * 7 + [0.995 if lora_ok else 0.715], "psnr": 40.0},
        },
        "evolution": {"efe_modular_router": {"train_r2_per_concept": [0.5] * 7 + [0.0]}},
        "modularity_and_maps": {
            a: {k: float(rng.uniform(0, 1)) for k in ("novel_map_fraction", "q_reach", "q_func", "specialized_1_2_frac", "func_concept_specificity")}
            for a in arms4
        },
        "real_generalization": {a: {"val_r2_mean": float(rng.uniform(0, 1))} for a in arms5},
        "forgetting": {
            "results": {
                f"{p}_{o}_{m}": {f: float(rng.uniform(0, 0.01)) for f in fields}
                for p in ("compat_single", "compat_seq3", "incompat_entangled")
                for o in ("adam", "sgd")
                for m in models
            }
        },
        "adaptation_sweep": {
            "points": [
                {"edit": "compat_single", "optimizer": "sgd", "model_kind": m, "adaptation": a, "interference": a * (i + 1), "interference_val": a}
                for i, m in enumerate(models)
                for a in (0.2, 0.5, 0.9)
            ]
        },
    }


def test_phase7_stage2_block_and_legacy_checkpoint() -> None:
    mod = _load_script("run_phase7_shared_bridge")
    rng = np.random.default_rng(1)
    runs = [_fake_track3_run(s, rng, lora_ok=(s != 3)) for s in (1, 2, 3, 4, 5)]
    out = mod.build_stage2_track3(runs, {"matched_adaptation": {"levels": [0.4]}})
    assert out["port_parity_summary"]["num_ports_excluded"] == 1
    # Over the learned channels every twin passes; this second reading does not change which seeds enter.
    assert [p["port_ok"] for p in out["port_parity"]] == [True, True, False, True, True]
    assert all(p["learned_channels"]["port_ok"] for p in out["port_parity"])
    second = out["efe_vs_controls_parity_over_learned_channels"]["metrics"]
    assert second["compat_single_adam_other_channels_forgetting_mse"]["vs"]["direct_multitask_neat"]["n"] == 5 and "q_reach" not in second
    fg = out["efe_vs_controls"]["metrics"]["compat_single_adam_other_channels_forgetting_mse"]
    assert set(fg["vs"]) == set(mod.TRACK3_CONTROLS)
    assert fg["vs"]["direct_multitask_neat"]["seeds_dropped"] == [3] and fg["vs"]["direct_multitask_neat"]["n"] == 4
    assert out["efe_vs_controls"]["metrics"]["q_reach"]["vs"]["direct_multitask_neat"]["n"] == 5  # not parity-filtered
    assert "dense_ufr_plus_x" not in out["efe_vs_controls"]["metrics"]["novel_map_fraction"]["vs"]
    lv = out["matched_adaptation"]["conditions"]["compat_single_sgd:interference"]["comparison"]["levels"]["0.4"]
    assert lv["vs"]["dense_lora_twin"]["a_wins"] == 4  # EFE interferes least by construction
    md = "\n".join(mod.render_stage2_track3_markdown(out))
    assert "Direct Multi-Task NEAT" in md


# ---------------------------------------------------------------------------
# Control 3 and 6: factorial arm names, effects, No-EoT arm
# ---------------------------------------------------------------------------


def test_factorial_names_roundtrip_and_effects() -> None:
    names = s2.all_factorial_arm_names()
    assert len(names) == 8 + 4 and len(set(names)) == 12
    for n in names:
        lv = s2.parse_factorial_arm_name(n)
        assert lv is not None
        assert s2.factorial_arm_name(lv["gen"], lv["band"], lv["bank"], lv.get("lex")) == n
    assert s2.factorial_arm_name("madlibs", "loose", "clean", "raw") == "fx_madlibs_band-loose_bank-clean_lex-raw"
    assert s2.parse_factorial_arm_name("llm_mut_cascading_efe") is None
    assert s2.parse_factorial_arm_name("fx_llm_band-tight_bank-clean_lex-raw") is None
    with pytest.raises(ValueError):
        s2.factorial_arm_name("llm", "tight", "clean", "raw")

    # y = 3 + 2*a + 1*c + 4*a*c + seed noise; effects are level-1 minus level-0 contrasts.
    seeds = [0, 1, 2, 3, 4]
    noise = [0.0, 0.1, -0.1, 0.2, -0.2]
    cells = {c: [3 + 2 * c[0] + 1 * c[2] + 4 * c[0] * c[2] + n for n in noise] for c in itertools.product((0, 1), repeat=3)}
    res = s2.factorial_effects(cells, ["a", "b", "c"], seeds=seeds)
    e = res["effects"]
    assert e["a"]["mean"] == pytest.approx(2 + 4 * 0.5)
    assert e["c"]["mean"] == pytest.approx(1 + 4 * 0.5)
    assert e["b"]["mean"] == pytest.approx(0.0)
    assert e["axc"]["mean"] == pytest.approx(4 / 2)
    assert e["axbxc"]["mean"] == pytest.approx(0.0)
    assert e["a"]["p_two_sided"] == pytest.approx(1.0 / 16.0)
    cells[(0, 0, 0)][2] = float("nan")
    assert s2.factorial_effects(cells, ["a", "b", "c"], seeds=seeds)["seeds_dropped"] == [2]
    with pytest.raises(ValueError):
        s2.factorial_effects({(0,): [1.0]}, ["a"])


def test_phase3b_arm_specs_and_factorial_analysis() -> None:
    mod = _load_script("run_phase3b_deepity_cure")
    casc = mod.arm_run_spec("llm_mut_cascading_efe")
    no_eot = mod.arm_run_spec(mod.NO_EOT_ARM)
    assert no_eot["eot_views"] == 1 and casc["eot_views"] == 2
    assert {k: v for k, v in no_eot.items() if k != "eot_views"} == {k: v for k, v in casc.items() if k != "eot_views"}
    for fx in mod.FACTORIAL_ARMS:
        spec = mod.arm_run_spec(fx)
        lv = s2.parse_factorial_arm_name(fx)
        assert spec["band"] == lv["band"] and spec["bank"] == lv["bank"] and spec.get("lex") == lv.get("lex")
        assert spec["cascading"] is False and spec["eot_views"] == 2
    for fx, alias in mod.FACTORIAL_ALIASES.items():
        a, b = mod.arm_run_spec(fx), mod.arm_run_spec(alias)
        assert a == b, (fx, alias)
    with pytest.raises(ValueError):
        mod.arm_run_spec("not_an_arm")

    seeds = [1, 2, 3]
    runs: dict[str, dict[int, dict[str, Any]]] = {}
    for fx in mod.FACTORIAL_ARMS:
        lv = s2.parse_factorial_arm_name(fx)
        key = mod.FACTORIAL_ALIASES.get(fx, fx)  # three cells only under their existing names
        val = 10.0 + 5.0 * (lv["band"] == "loose") + (2.0 if lv["gen"] == "llm" else 0.0)
        runs[key] = {s: {"metrics": {m: val + 0.1 * s for m in mod.FACTORIAL_METRICS}} for s in seeds}
    fact = mod.compute_factorial_analysis(runs, seeds, extra_values={"blind_pass_rate": {"madlibs_tight_nll": {1: 0.5}}})
    for d_name in ("madlibs_band_bank_lex", "llm_band_bank", "generator_band_bank"):
        assert fact[d_name]["missing_arms"] == []
    eff = fact["generator_band_bank"]["metrics"]["valid_niches_v5_tight42"]["effects"]
    assert eff["band"]["mean"] == pytest.approx(5.0) and eff["gen"]["mean"] == pytest.approx(2.0)
    assert eff["bank"]["mean"] == pytest.approx(0.0)
    assert fact["madlibs_band_bank_lex"]["metrics"]["blind_pass_rate"]["effects"]["band"]["status"] == "no_complete_seeds"
    del runs["madlibs_loose_ref"]
    assert mod.compute_factorial_analysis(runs, seeds)["madlibs_band_bank_lex"]["missing_arms"] == [
        s2.factorial_arm_name("madlibs", "loose", "raw", "raw")
    ]
    assert "Design" in "\n".join(mod.render_factorial_markdown(fact))


def test_phase3b_cache_single_view_is_view0_of_two_view() -> None:
    from llm_efe_picbreeder.teacher.discrete_eot import NaturalnessConfig

    mod = _load_script("run_phase3b_deepity_cure")
    cache = mod.SharedBankTeacherCache.__new__(mod.SharedBankTeacherCache)
    from collections import OrderedDict

    cache._enc_cache = OrderedDict()
    cache._nll_cache = OrderedDict()
    cache.cache_hits = cache.cache_misses = 0
    cache.max_entries = 100
    cache.concept_labels = ("c0", "c1", "c2")
    g = torch.Generator().manual_seed(0)
    texts = ["the river carries seeds downstream", "a small bird crossed the valley"]
    for t in texts:
        cache._enc_cache[t] = {
            "raw_residuals": torch.randn(2, 5, generator=g),
            "z_white": torch.randn(2, 4, generator=g),
            "s_pos": torch.randn(2, 3, generator=g),
            "s_neg": torch.randn(2, 2, generator=g),
            "u_broad": torch.randn(2, generator=g),
            "margin": torch.randn(2, generator=g),
            "u_detail": torch.randn(2, 3, generator=g),
            "dark_matter": 0.1,
            "content_length": 12,
        }
    nat = NaturalnessConfig()
    v2 = cache.evaluate_batch(texts, nat_cfg=nat, eot_views=2)
    v1 = cache.evaluate_batch(texts, nat_cfg=nat, eot_views=1)
    assert v2.num_views == 2 and v1.num_views == 1
    for name in ("raw_residuals", "z_white", "s_pos", "s_neg", "u_broad_views", "margin_views", "u_detail_views"):
        a, b = getattr(v1, name), getattr(v2, name)
        assert a.shape[1] == 1 and torch.equal(a[:, 0], b[:, 0]), name
    assert torch.equal(v1.best_concept_idx, v1.s_pos[:, 0].argmax(dim=-1))
    with pytest.raises(ValueError):
        cache.evaluate_batch(texts, nat_cfg=nat, eot_views=3)


# ---------------------------------------------------------------------------
# Control 4: blinded export, importer, Cohen's kappa
# ---------------------------------------------------------------------------


def test_cohens_kappa_known_values() -> None:
    assert s2.cohens_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert s2.cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert s2.cohens_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert math.isnan(s2.cohens_kappa([1, 1], [1, 1]))
    assert math.isnan(s2.cohens_kappa([], []))


def _elites(arm: str, seed: int, n: int) -> list[dict[str, Any]]:
    return [{"rank": i + 1, "realized_text": f"text {arm} {seed} {i}", "concept_label": f"c{i:03d}_label"} for i in range(n)]


def test_blinded_export_hides_labels_and_importer_scores(tmp_path: Path) -> None:
    elites = {"arm_a": {1: _elites("arm_a", 1, 20), 2: _elites("arm_a", 2, 3)}, "arm_b": {1: _elites("arm_b", 1, 16)}}
    info = s2.export_blinded_audit(elites, tmp_path, shuffle_seed=7, top_k=16)
    assert int(info["num_items"]) == 16 + 3 + 16
    with open(info["items_csv"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["item_id", "text"]
    key = json.loads(Path(info["key_json"]).read_text(encoding="utf-8"))
    assert set(key["items"]) == {r["item_id"] for r in rows}
    # The shuffled order does not follow arm and seed.
    order_arms = [key["items"][r["item_id"]]["arm"] for r in rows]
    assert order_arms != sorted(order_arms)
    with open(info["rubric_csv"], encoding="utf-8", newline="") as f:
        rub = list(csv.DictReader(f))
    assert list(rub[0]) == list(s2.RUBRIC_COLUMNS) and all(r["fluency"] == "" and r["concept_match"] == "" for r in rub)
    with open(info["concept_sheet_csv"], encoding="utf-8", newline="") as f:
        sheet = list(csv.DictReader(f))
    assert [r["item_id"] for r in sheet] != [r["item_id"] for r in rows]
    # Same seed, same files.
    info2 = s2.export_blinded_audit(elites, tmp_path / "again", shuffle_seed=7, top_k=16)
    assert Path(info2["items_csv"]).read_text(encoding="utf-8") == Path(info["items_csv"]).read_text(encoding="utf-8")

    # Two synthetic raters (test fixtures): rater 1 passes every arm_a item, rater 2 agrees except on one.
    def _write(path: Path, rule: Any, skip: set[str] | None = None) -> None:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(s2.RUBRIC_COLUMNS))
            for r in rub:
                if skip and r["item_id"] in skip:
                    w.writerow([r["item_id"], r["text"], "", "", ""])
                    continue
                flu, cm = rule(key["items"][r["item_id"]], r["item_id"])
                w.writerow([r["item_id"], r["text"], flu, cm, ""])

    ids_a = sorted(i for i, m in key["items"].items() if m["arm"] == "arm_a")
    flip = ids_a[0]
    unrated = sorted(i for i, m in key["items"].items() if m["arm"] == "arm_b")[0]
    _write(tmp_path / "r1.csv", lambda m, i: (1, 1 if m["arm"] == "arm_a" else 0))
    _write(tmp_path / "r2.csv", lambda m, i: (1, 0 if (m["arm"] == "arm_b" or i == flip) else 1), skip={unrated})
    res = s2.import_blinded_ratings(info["key_json"], {"r1": tmp_path / "r1.csv", "r2": tmp_path / "r2.csv"})
    assert res["per_rater"]["r1"]["per_arm"]["arm_a"]["pass_rate"] == pytest.approx(1.0)
    assert res["per_rater"]["r1"]["per_arm"]["arm_b"]["concept_match_rate"] == pytest.approx(0.0)
    assert res["per_rater"]["r2"]["num_unrated"] == 1
    assert res["per_rater"]["r2"]["per_arm"]["arm_a"]["pass_rate"] == pytest.approx(18 / 19)
    assert res["per_rater"]["r1"]["per_arm_seed"]["arm_a"]["2"]["n"] == 3
    pair = res["inter_rater"]["r1__vs__r2"]
    assert pair["n_common"] == 34
    a = [1 if key["items"][i]["arm"] == "arm_a" else 0 for i in key["items"] if i != unrated]
    b = [0 if (key["items"][i]["arm"] == "arm_b" or i == flip) else 1 for i in key["items"] if i != unrated]
    assert pair["kappa_concept_match"] == pytest.approx(s2.cohens_kappa(a, b))
    assert math.isnan(pair["kappa_fluency"])  # both raters wrote 1 everywhere
    assert res["rater_mean_per_arm"]["arm_b"]["n_items_all_raters"] == 15

    bad = tmp_path / "bad.csv"
    bad.write_text("item_id,text,fluency,concept_match,notes\n" + f"{ids_a[0]},x,2,1,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        s2.import_blinded_ratings(info["key_json"], {"bad": bad})
    alien = tmp_path / "alien.csv"
    alien.write_text("item_id,text,fluency,concept_match,notes\nnotanid,x,1,1,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        s2.import_blinded_ratings(info["key_json"], {"alien": alien})


# ---------------------------------------------------------------------------
# Control 7: seeds and presets; control 5: dedup counts wired into phases 3 and 5b
# ---------------------------------------------------------------------------


PRESETS = (
    "tier1_gemma3_1b_track1",
    "phase2_observer_ablation",
    "phase3_sae_eot_ablation",
    "phase3b_deepity_cure",
    "phase5b_tier2_and_horizon",
    "phase6_track2b_dsl",
    "phase7_shared_bridge",
)


# Keys of the 10-seed presets that carry corrections of the audit of 2026-12-25; the runs were never made.
CORRECTED_KEYS = {
    "phase2_observer_ablation": ("substrate.legacy_operators", "evolution.rescore_frontier_from_mean",
                                 "observers.llm_judge_project_last_position"),
    "phase3_sae_eot_ablation": ("substrate.legacy_operators", "evolution.rescore_frontier_from_mean", "audit.words_from_text",
                                "audit.common_archive", "audit.null_match_active_nodes"),
    "phase3b_deepity_cure": ("dag_substrate.legacy_operators", "evolution.rebase_unimproved_bursts",
                             "evolution.register_burst_feedback", "evolution.rescore_frontier_from_mean",
                             "phase5_validation.continual_edit_cold_start", "phase5_validation.cross_family_null_n",
                             "phase5_validation.cross_family_zscore_null"),
    "phase5b_tier2_and_horizon": ("mutator.retry_own_request", "mutator.unified_sentence_stop", "audit.cross_family_null_n",
                                  "audit.cross_family_zscore_null") + tuple(
        f"{exp}.evolution.{key}" for exp in ("exp_a_horizon", "exp_b_tier2")
        for key in ("rebase_unimproved_bursts", "register_burst_feedback", "rescore_frontier_from_mean")),
    "phase6_track2b_dsl": ("teacher.length_before_truncation", "teacher.max_length", "substrate.crossover_keeps_fitter_inputs",
                           "substrate.guard_operands", "exec_validity", "evolution.rebase_unimproved_bursts",
                           "evolution.register_burst_feedback", "evolution.rescore_frontier_from_mean",
                           "evolution.burst_elite_once", "audits.sweep_fixed_view_names", "audits.cross_family_zscore_null"),
    "phase7_shared_bridge": ("audit.edit_learned_r2_min", "audit.xor_edit_on_learned_channels", "audit.count_all_twin_units",
                             "audit.count_output_nodes_as_hidden", "audit.gate_rules"),
}


def _drop(cfg: dict, path: str) -> None:
    *head, leaf = path.split(".")
    for part in head:
        cfg = cfg[part]
    cfg.pop(leaf, None)


@pytest.mark.parametrize("stem", PRESETS)
def test_ten_seed_presets_differ_only_in_seeds_and_outputs(stem: str) -> None:
    import yaml

    base = yaml.safe_load((PKG_ROOT / "configs" / f"{stem}.yaml").read_text(encoding="utf-8"))
    ten = yaml.safe_load((PKG_ROOT / "configs" / f"{stem}_10seed.yaml").read_text(encoding="utf-8"))
    assert base["experiment"]["seeds"] == [42, 137, 256, 512, 1024]
    assert len(ten["experiment"]["seeds"]) == 10 and len(set(ten["experiment"]["seeds"])) == 10
    assert ten["experiment"]["seeds"][:5] == base["experiment"]["seeds"]
    assert ten["experiment"]["output_dir"] == base["experiment"]["output_dir"] + "_10seed"
    b2, t2 = json.loads(json.dumps(base)), json.loads(json.dumps(ten))
    for path in CORRECTED_KEYS.get(stem, ()):
        _drop(b2, path)
        _drop(t2, path)
    if "fixed_single_concept_target_sae_ids" in t2:
        # Phase 3: the 10-seed preset adds drawn targets for the five new seeds (draw_phase3_targets.py).
        tt = t2["fixed_single_concept_target_sae_ids"]
        added = {int(k): int(v) for k, v in tt.items() if int(k) not in base["experiment"]["seeds"]}
        assert sorted(added) == sorted(set(ten["experiment"]["seeds"]) - set(base["experiment"]["seeds"]))
        assert len(set(added.values())) == len(added)
        assert not set(added.values()) & {int(v) for v in b2["fixed_single_concept_target_sae_ids"].values()}
        t2["fixed_single_concept_target_sae_ids"] = {k: v for k, v in tt.items() if int(k) in base["experiment"]["seeds"]}
    if "moments_cache" in ten.get("naive_zscore_corpus", {}):
        # A cache file the run writes lives in that run's own output folder (audit S7).
        assert ten["naive_zscore_corpus"]["moments_cache"].startswith(ten["experiment"]["output_dir"] + "/")
    for d in (b2, t2):
        d["experiment"].pop("seeds")
        d["experiment"].pop("output_dir")
        d.get("naive_zscore_corpus", {}).pop("moments_cache", None)
        d.get("teacher", {}).pop("phase3b_runs_dir", None)
    assert b2 == t2


def test_defaults_unchanged_and_new_metrics_wired() -> None:
    import yaml

    t1 = yaml.safe_load((PKG_ROOT / "configs" / "tier1_gemma3_1b_track1.yaml").read_text(encoding="utf-8"))
    assert t1["audit"]["matched_adaptation"]["enabled"] is False
    p3b = yaml.safe_load((PKG_ROOT / "configs" / "phase3b_deepity_cure.yaml").read_text(encoding="utf-8"))
    assert p3b["stage2"] == {"factorial": False, "no_eot_retest": False}
    assert p3b["arms"] == ["llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_tight_nll", "madlibs_loose_ref"]
    src3 = (PKG_ROOT / "scripts" / "run_phase3_sae_eot_ablation.py").read_text(encoding="utf-8")
    assert '("valid_text_clusters_v5", True)' in src3 and "count_distinct_text_clusters(" in src3
    src5 = (PKG_ROOT / "scripts" / "run_phase5b_tier2_and_horizon.py").read_text(encoding="utf-8")
    assert '("valid_text_clusters_v5_tight", True)' in src5 and "count_distinct_text_clusters(" in src5
    src3b = (PKG_ROOT / "scripts" / "run_phase3b_deepity_cure.py").read_text(encoding="utf-8")
    assert '("valid_text_clusters_v5_tight42", True)' in src3b

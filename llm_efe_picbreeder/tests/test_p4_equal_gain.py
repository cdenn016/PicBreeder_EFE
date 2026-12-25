"""Experiment 3 (``docs/hypotheses_2026-12-21_protocols.md``): span against unconfined edit at equal gain.

Tiny random-init models and synthetic curves only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

os.environ.setdefault("USE_TF", "0")

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.benchmark_suites import SKILL_NAMES, build_suite_a_dataset
from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
from llm_efe_picbreeder.plasticity import HeldOpenSlotGate
from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import build_suite_c1_stream, build_suite_c2_stream, verify_p4_zero_leakage

torch.set_num_threads(4)
PKG_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [PKG_ROOT / "configs" / f"p4_equal_gain_{m}.yaml" for m in ("gemma3_1b", "gemma2_2b")]
ARM_NAMES = ["span64", "free_r4", "free_r4_slow", "routed_lora_r4", "routed_loreft_r4"]


def _load_script(name: str) -> ModuleType:
    sys.path.insert(0, str(PKG_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run = _load_script("run_p4_equal_gain")
ana = _load_script("analyze_p4_equal_gain")


def _tiny_cfg() -> dict[str, Any]:
    cfg = run.load_config(CONFIGS[0])
    cfg["model"].update({"hook_layer": 1, "model_id": "tiny"})
    cfg["routing"]["key_atoms_per_task"] = 8
    cfg["suite_c1"].update({"batch_size": 3, "steps_per_task": 4, "max_length": 24})
    cfg["suite_c2"].update({"batch_size": 3, "steps_per_task": 3, "max_length": 24})
    cfg["equal_gain"]["snapshot_steps"] = [1, 2]
    return cfg


def _trim(streams: Any) -> Any:
    c1, c2 = copy.deepcopy(streams.c1), copy.deepcopy(streams.c2)
    for t in c1.tasks:
        t.train, t.val, t.test = t.train[:4], t.val[:2], t.test[:2]
    for t in c2.tasks + c2.probe_tasks_t13_t16:
        t.train, t.test, t.paraphrase_test = t.train[:4], t.test[:2], t.paraphrase_test[:2]
    return dataclasses.replace(streams, c1=c1, c2=c2)


@pytest.fixture(scope="module")
def suite_a() -> Any:
    ds = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    ds.off_dormancy_train = ds.off_dormancy_train[:6]
    ds.off_test_wikitext = ds.off_test_wikitext[:4]
    ds.integrity_probe_32 = ds.integrity_probe_32[:4]
    return ds


@pytest.fixture(scope="module")
def bench(suite_a: Any) -> Any:
    return run.Bench(_tiny_cfg(), _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 256, seed=19), suite_a)


# ---------------------------------------------------------------------------
# Gate, seeds, plan
# ---------------------------------------------------------------------------


def test_held_open_gate_returns_one_for_one_slot_on_every_token() -> None:
    gate = HeldOpenSlotGate(d_model=8, task_slot=2, num_tasks=4)
    out = gate.route(torch.randn(3, 5, 8))
    assert out.gate_weights.shape == (3, 5, 4) and torch.equal(out.gate_weights.sum(-1), torch.ones(3, 5))
    assert bool(out.active_mask.all()) and torch.equal(out.best_task_idx, torch.full((3, 5), 2))
    assert torch.equal(out.best_task_gate, torch.ones(3, 5, 1)) and gate.num_tasks == 4
    with pytest.raises(ValueError):
        HeldOpenSlotGate(d_model=8, task_slot=4, num_tasks=4)


def test_module_seeds_are_the_registered_ones_and_shared_at_the_second_seed() -> None:
    cfg = run.load_config(CONFIGS[0])
    seed_of = lambda arm, suite, seed, step: run.module_seed(cfg, run.ARMS[arm], suite, seed, step)  # noqa: E731
    assert seed_of("span64", "c1", 42, 3) == 4200 + 93 + 64 and seed_of("free_r4", "c1", 42, 3) == 4200 + 129 + 4
    assert seed_of("span64", "c2", 42, 13) == 4200 + 13 * 31 and seed_of("free_r4", "c2", 42, 13) == 4200 + 13 * 43
    assert seed_of("free_r4_slow", "c1", 42, 3) == seed_of("free_r4", "c1", 42, 3)
    assert seed_of("routed_lora_r4", "c2", 42, 2) == 4200 + 106 + 4 and seed_of("routed_loreft_r4", "c1", 42, 2) == 4200 + 94 + 4
    for suite in ("c1", "c2"):
        assert seed_of("free_r4", suite, 137, 5) == seed_of("span64", suite, 137, 5)


def test_equal_seeds_give_equal_read_matrices(bench: Any) -> None:
    router = bench.new_router()
    span = bench.new_graft(run.ARMS["span64"], "c1", router).add_task_module(torch.eye(8), seed=9)
    free = bench.new_graft(run.ARMS["free_r4"], "c1", router).add_task_module(seed=9)
    assert span.V.shape == (4, 8) and torch.equal(span.V, free.V)


def test_plan_has_138_training_units_and_five_routed_evaluations() -> None:
    units = run.plan_units(ARM_NAMES, [42, 137], 42)
    train = [u for u in units if u.kind == "train"]
    count = lambda arm: sum(u.arm == arm for u in train)  # noqa: E731
    assert [count(a) for a in ARM_NAMES] == [44, 44, 22, 22, 6] and len(train) == 138
    routed = [u for u in units if u.kind == "routed"]
    assert len(routed) == 5 and {(u.suite, u.seed) for u in routed} == {("c1", 42)}
    assert len({u.stem for u in units}) == len(units)


@pytest.mark.parametrize("path", CONFIGS)
def test_configs_hold_the_registered_settings(path: Path) -> None:
    cfg = run.load_config(path)
    assert run.differences_from_registered(cfg) == []
    run.check_config(cfg)
    bad = copy.deepcopy(cfg)
    bad["suite_c1"]["lr_modular"] = 0.02
    assert run.differences_from_registered(bad) == ["suite_c1.lr_modular"]
    last = {s: run.snapshot_steps(cfg, s)[-1] for s in ("c1", "c2")}
    assert last == ({"c1": 35, "c2": 28} if "gemma3" in path.name else {"c1": 24, "c2": 20})
    assert len(run.snapshot_steps(cfg, "c1")) == 8


@pytest.mark.parametrize(
    "path, stored",
    zip(
        CONFIGS,
        (
            "b60e3aa19d6fb5044c00e7fc75f5dfc8119b5df858bc30a672d66088d448e5e9",
            "773b6375b53471ff9f243fca38c8ed48d2273b7b86eef935d9b06f8ec171309a",
        ),
    ),
)
def test_the_guard_of_the_stored_units_is_kept_and_another_one_is_a_setting(path: Path, stored: str) -> None:
    """``stored`` is the fingerprint in ``units/seed_137/c1_t01_free_r4.json`` of the campaign."""
    cfg, unit = run.load_config(path), run.Unit("train", "c1", 1, 137, "free_r4")
    assert run.unit_header(cfg, unit)["fingerprint"] == stored
    cfg["evaluation"] = {"keep_reproduced_outliers": True}
    assert run.unit_header(cfg, unit)["fingerprint"] != stored


def test_the_bench_takes_its_guard_from_the_config(suite_a: Any, bench: Any) -> None:
    assert not bench.safe_eval.keep_reproduced_outliers and not bench._float32[1].keep_reproduced_outliers
    cfg = {**_tiny_cfg(), "evaluation": {"keep_reproduced_outliers": True}}
    other = run.Bench(cfg, _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 256, seed=19), suite_a)
    assert other.safe_eval.keep_reproduced_outliers and other._float32[1].keep_reproduced_outliers


def test_slowed_rate_is_the_protocol_value() -> None:
    assert 0.01 * run.slow_factor(64, 1152) == pytest.approx(0.0024, abs=5e-5)
    assert 0.01 * run.slow_factor(64, 2304) == pytest.approx(0.0017, abs=5e-5)


# ---------------------------------------------------------------------------
# Permutation of the cases
# ---------------------------------------------------------------------------


def _cases(task: Any) -> dict[str, set[str]]:
    third = task.val if hasattr(task, "val") else task.paraphrase_test
    return {k: {it.continuation for it in v} for k, v in (("train", task.train), ("test", task.test), ("match", third))}


def test_registered_seed_keeps_and_second_seed_permutes_the_case_lists(suite_a: Any) -> None:
    c1, c2 = build_suite_c1_stream(suite_a), build_suite_c2_stream(suite_a)
    same, perm = run.build_streams(suite_a, 42, 42), run.build_streams(suite_a, 137, 42)
    assert same.c1.tasks == c1.tasks and same.c2.tasks == c2.tasks and same.moved == {}
    old = list(c1.tasks) + list(c2.tasks) + list(c2.probe_tasks_t13_t16)
    new = list(perm.c1.tasks) + list(perm.c2.tasks) + list(perm.c2.probe_tasks_t13_t16)
    assert len(old) == len(new) == len(perm.moved) == 22
    for a, b, moved in zip(old, new, perm.moved.values()):
        ca, cb = _cases(a), _cases(b)
        assert set.union(*ca.values()) == set.union(*cb.values())
        assert {k: len(v) for k, v in ca.items()} == {k: len(v) for k, v in cb.items()}
        assert not (cb["train"] & cb["test"]) and not (cb["train"] & cb["match"]) and not (cb["test"] & cb["match"])
        assert moved == sum(len(cb[k] - ca[k]) for k in ca) > 0
    assert verify_p4_zero_leakage(suite_a, suite_c1=perm.c1, suite_c2=perm.c2, strict=True)["zero_leakage_pass"]
    # The builders are restored, and the permutation is a function of the seed.
    assert build_suite_c1_stream(suite_a).tasks == c1.tasks and build_suite_c2_stream(suite_a).tasks == c2.tasks
    assert run.build_streams(suite_a, 137, 42).c2.tasks == perm.c2.tasks


# ---------------------------------------------------------------------------
# Training and evaluation on the tiny model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["span64", "free_r4", "routed_lora_r4", "routed_loreft_r4"])
def test_training_with_snapshots_is_bitwise_the_registered_loop(bench: Any, suite_a: Any, arm: str) -> None:
    task = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[0]
    train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
    match = bench.prompt_pack(task.val, "c1", base_tail=True, tag="v")
    spec, finals = run.ARMS[arm], []
    for registered in (True, False):
        router = bench.new_router()
        router.register_task(core._gather_pred_h(train, 1), bench.bg)
        graft = bench.new_graft(spec, "c1", router)
        with run.attached(graft):
            mod = bench.add_module(spec, graft, bench.write_basis(spec, "c1", train), 77)
            kw = {"steps": 5, "batch_size": 3, "lr": 0.01, "seed": 5}
            if registered:
                info = core.train_modular_single_task(bench.runner, graft, 0, train, **kw)
            else:
                seen: list[int] = []

                def _snap(step: int, _losses: list[float]) -> None:
                    seen.append(step)
                    bench.evaluate(graft, 0, match, match)

                losses = run.train_with_snapshots(bench.runner, graft, 0, train, snapshot_steps=(1, 3, 5), on_snapshot=_snap, **kw)
                assert seen == [1, 3, 5] and losses[0] == info["train_ce_start"] and losses[-1] == info["train_ce_end"]
        finals.append({n: p.detach().clone() for n, p in mod.named_parameters()})
    assert all(torch.equal(finals[0][n], finals[1][n]) for n in finals[0])


def test_slowed_arm_changes_the_rate_of_the_write_matrix_only(bench: Any, suite_a: Any) -> None:
    task = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[0]
    train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
    out = {}
    for factor in (1.0, 0.25):
        router = bench.new_router()
        router.register_task(core._gather_pred_h(train, 1), bench.bg)
        graft = bench.new_graft(run.ARMS["free_r4_slow"], "c1", router)
        mod = graft.add_task_module(seed=3)
        v0 = mod.V.detach().clone()
        run.train_with_snapshots(
            bench.runner, graft, 0, train, steps=1, batch_size=3, lr=0.01, seed=5, snapshot_steps=(1,),
            on_snapshot=lambda _s, _l: None, slow_param=mod.W_val, slow_factor=factor,
        )  # fmt: skip
        assert torch.equal(mod.V, v0)  # the read has no gradient while the write is zero
        out[factor] = mod.W_val.detach().clone()
    assert float(out[1.0].abs().max()) > 0 and torch.allclose(out[0.25], 0.25 * out[1.0], rtol=1e-4)


def _set_edit(bench: Any, arm: str, scale: float) -> Any:
    """Graft with one module that writes a fixed random edit of the given scale."""
    router = bench.new_router()
    spec = run.ARMS[arm]
    graft = bench.new_graft(spec, "c1", router)
    gen = torch.Generator().manual_seed(4)
    with run.attached(graft):
        mod = bench.add_module(spec, graft, torch.eye(8), 1)
    with torch.no_grad():
        for p in [mod.W_val] if arm == "free_r4" else list(mod.B):
            p.copy_(scale * torch.randn(p.shape, generator=gen))
    return graft


def test_gate_is_held_at_one_through_the_modules_own_forward(bench: Any) -> None:
    graft = _set_edit(bench, "free_r4", 1.0)
    pack = bench.t0_snapshot
    h, cm = pack["cache"].hidden_at_hook, pack["cache"].content_mask
    with run.held_open(graft, 0) as held:
        dh = held.forward_delta(h, cm).detach()
    mod = graft.modules_list[0]
    x = h.float() / (h.float().norm(dim=-1, keepdim=True) + 1e-8) - bench.bg.mu_off
    want = (graft.cap.apply_radial_cap(mod.compute_v_tilde(x), h.float().norm(dim=-1, keepdim=True)) * cm.unsqueeze(-1)).detach()
    assert torch.allclose(dh, want, atol=1e-6) and bool((dh[~cm] == 0).all()) and float(dh[cm].abs().min(dim=-1).values.max()) > 0
    lora = _set_edit(bench, "routed_lora_r4", 1.0)
    before = lora.router
    with run.held_open(lora, 0) as held:
        assert held is lora and lora.router is not before
    assert lora.router is before


def test_t0_snapshot_prompts_are_four_standard_and_four_paraphrased_per_skill(bench: Any, suite_a: Any) -> None:
    want = [it.prompt for s in SKILL_NAMES for it in suite_a.test_std[s][:4] + suite_a.test_para[s][:4]]
    assert [it.prompt for it in bench.t0_snapshot["items"]] == want and len(want) == 64


@pytest.mark.parametrize(("arm", "scale"), [("free_r4", 0.1), ("routed_lora_r4", 0.001)])
def test_small_changes_are_read_in_float32(suite_a: Any, arm: str, scale: float) -> None:
    tiny = _tiny_runner(d_model=8, num_layers=4, hook_layer=1)
    bf16 = CachedTailRunner(tiny.model, tiny.tokenizer, hook_layer=1, hook_site="resid_post", dtype=torch.bfloat16)
    b = run.Bench(_tiny_cfg(), bf16, _tiny_sae(8, 256, seed=19), suite_a)
    match = b.prompt_pack(suite_a.val[SKILL_NAMES[0]][:2], "c1", base_tail=True, tag="v")
    rows = []
    for size in (scale, scale / 2):
        graft = _set_edit(b, arm, size)
        with run.attached(graft):
            rows.append(b.evaluate(graft, 0, match, match))
    assert all(r["kl_in_float32"] and 0 < r["kl_t0"] < 0.002 for r in rows)
    assert rows[0]["kl_t0"] / rows[1]["kl_t0"] == pytest.approx(4.0, rel=0.05)  # quadratic in the edit
    assert rows[0]["relative_edit_norm"] / rows[1]["relative_edit_norm"] == pytest.approx(2.0, rel=0.05)
    assert all(type(m).__name__ != "_RoutedLoRALinear" for blk in bf16.tail_layers for m in blk.modules())


def _registered_c1(bench: Any, suite_a: Any, c1: Any) -> dict[str, Any]:
    """The four compared arms as ``run_suite_c1_seed`` itself computes them on the tiny model."""
    from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
    from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=4).fit(torch.randn(64, 8, generator=torch.Generator().manual_seed(11)))
    atoms = F.normalize(bench.sae.W_dec[:8].clone(), dim=-1)
    bank = CuratedAtomBank(
        skill_names=list(SKILL_NAMES), sae_feature_ids=torch.arange(8), decoder_atoms=atoms, causal_lifts=torch.ones(8),
        on_ppl_ratios=torch.ones(8), off_topic_kls=torch.zeros(8), off_topic_ppl_ratios=torch.ones(8),
        top_logit_lens_tokens=[["tok"]] * 8, mutual_coherence=0.1, gershgorin_bound=1.1, gram_matrix=atoms @ atoms.T, rho_cal=0.05,
    )  # fmt: skip
    evo = [it for s in SKILL_NAMES for it in suite_a.evo_v0[s] + suite_a.evo_v1[s]]
    test = [it for s in SKILL_NAMES for it in suite_a.test_std[s] + suite_a.test_para[s]]
    cps, rn, se = core.cache_prompt_continuation_split, bench.runner, bench.safe_eval
    splits: dict[str, Any] = {
        "t0_evo": cps(rn, se, evo, w_hook=w_hook, max_length=32, compute_base_tail=False),
        "t0_test": cps(rn, se, test, w_hook=w_hook, max_length=44),
        "off_dorm": core.cache_off_topic_split(rn, se, c1.dormancy_train_texts, w_hook=w_hook, max_length=32),
        "off_test_wiki": core.cache_off_topic_split(rn, se, c1.off_test_texts, w_hook=w_hook, max_length=48),
        "integrity_32": core.cache_integrity_probe(rn, se, c1.integrity_probe_32, w_hook=w_hook),
    }
    cfg = copy.deepcopy(bench.cfg)
    for i, t in enumerate(c1.tasks, start=1):
        splits[f"t{i}_train"] = cps(rn, se, t.train, w_hook=w_hook, max_length=24, compute_base_tail=False)
        splits[f"t{i}_test"] = cps(rn, se, t.test, w_hook=w_hook, max_length=24)
    bg = core.fit_layer_background_stats(1, splits["off_dorm"]["h_layers"][1], splits["off_dorm"]["cache"].content_mask, sae=bench.sae)
    m0, lg0 = core.eval_continuation_split(se, splits["t0_test"], return_logits=True)
    base0 = {"t0_metrics": m0, "t0_logits": lg0, "wiki": core.eval_off_topic_kl(se, splits["off_test_wiki"], single_mod=None, force_consensus=True)}
    atoms_by_task = [
        core.recruit_nested_sae_atoms(bg, bench.sae, core._gather_pred_h(splits[f"t{i}_train"], 1), m_values=(8, 16, 64, 256))[1]
        for i in range(1, 7)
    ]
    cfg["routing"].update({"grace_tight_quantile": 0.15, "grace_loose_std_margin": 0.6})
    cfg["token_decay"] = {"mode": "exponential", "s0": 3, "decay_lambda": 0.5, "min_alpha_cutoff": 0.0}
    cfg["controls"]["router_gated_peft"] = True
    cfg["suite_c1"].update({
        "m_grid": [64, 256], "kv_ranks": [4], "lr_grace": 0.01, "lr_wise": 0.01, "wise_d_side": 4, "wise_shard_density": 0.5,
        "wise_merge_mode": "ties", "gen_max_new_tokens": 5, "lora_rank": 2, "lora_alpha": 4.0,
    })  # fmt: skip
    res = core.run_suite_c1_seed(
        42, cfg, rn, se, {1: bench.sae}, {}, bank, w_hook, c1, splits, {1: bg}, {}, {1: atoms_by_task}, {},
        core.evaluate_integrity_probe_base(splits["integrity_32"]), base0, p3_a_ckpt_dir=None,
    )  # fmt: skip
    return res["arms"]


def test_campaign_reproduces_the_registered_suite_c1_and_resumes(bench: Any, suite_a: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    streams = {42: _trim(run.build_streams(suite_a, 42, 42))}
    units = [u for u in run.plan_units(ARM_NAMES, [42], 42) if u.suite == "c1"]
    run.run_campaign(bench, streams, units, tmp_path)
    load = lambda u: json.loads((tmp_path / f"{u.stem}.json").read_text(encoding="utf-8"))  # noqa: E731
    arms = _registered_c1(bench, suite_a, streams[42].c1)
    stored = {"span64": "dyn_sae_m64", "free_r4": "kv_free_r4_l1", "routed_lora_r4": "routed_lora_r4", "routed_loreft_r4": "routed_loreft_r4"}
    for u in units:
        if u.kind == "routed" and u.arm in stored:
            got, want = load(u)["routed"], arms[stored[u.arm]]
            assert got["kl_matrix"] == want["kl_matrix"] and got["lift_matrix"] == want["lift_matrix"]
            assert want["kl_matrix"][6][0] > 0
    row = load(units[0])
    assert [s["step"] for s in row["snapshots"]] == [1, 2, 4] and len(row["losses"]) == 4
    assert row["snapshots"][-1]["loss_last3"] == pytest.approx(sum(row["losses"][-3:]) / 3)
    saved = torch.load(tmp_path / f"{units[0].stem}.pt", weights_only=True)
    assert set(saved["snapshots"]) == {1, 2, 4} and saved["write_basis"].shape == (64, 8)

    # Resume: finished units are kept, a missing one and a stale one are computed again with the same result.
    lost, stale, kept = units[7], units[12], units[3]
    assert lost.kind == stale.kind == "train"
    want_lost, want_stale = load(lost), load(stale)
    (tmp_path / f"{lost.stem}.json").unlink()
    core.atomic_write_json(tmp_path / f"{stale.stem}.json", {**want_stale, "fingerprint": "other"})
    kept_time = (tmp_path / f"{kept.stem}.json").stat().st_mtime_ns
    with pytest.raises(SystemExit):
        run.check_no_overwrite(bench.cfg, units, tmp_path, resume=False)
    run.run_campaign(bench, streams, units, tmp_path)
    assert (tmp_path / f"{kept.stem}.json").stat().st_mtime_ns == kept_time
    assert load(lost)["snapshots"] == want_lost["snapshots"] and load(stale)["snapshots"] == want_stale["snapshots"]
    monkeypatch.setattr(bench, "new_router", lambda: pytest.fail("a finished campaign must not compute anything"))
    run.run_campaign(bench, streams, units, tmp_path)


def test_second_seed_and_suite_c2_run_with_a_shared_read_matrix(bench: Any, suite_a: Any, tmp_path: Path) -> None:
    streams = {137: _trim(run.build_streams(suite_a, 137, 42))}
    units = [u for u in run.plan_units(["span64", "free_r4"], [137], 42) if u.suite == "c2"]
    assert len(units) == 32
    run.run_campaign(bench, streams, units, tmp_path)
    rows = {(u.step, u.arm): json.loads((tmp_path / f"{u.stem}.json").read_text(encoding="utf-8")) for u in units}
    for step in range(1, 17):
        assert rows[step, "span64"]["read_init_sha256"] == rows[step, "free_r4"]["read_init_sha256"]
        assert all(math.isfinite(s["kl_t0"]) and s["kl_t0"] > 0 for a in ("span64", "free_r4") for s in rows[step, a]["snapshots"])


def test_router_state_depends_on_the_data_only(bench: Any, suite_a: Any) -> None:
    tasks = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[:2]
    packs = [bench.prompt_pack(t.train, "c1", base_tail=False, tag="t") for t in tasks]
    shared, alone = bench.new_router(), bench.new_router()
    graft = bench.new_graft(run.ARMS["free_r4"], "c1", shared)
    for i, p in enumerate(packs):
        shared.register_task(core._gather_pred_h(p, 1), bench.bg)
        graft.add_task_module(seed=i)
        core.train_modular_single_task(bench.runner, graft, i, p, steps=2, batch_size=3)
        alone.register_task(core._gather_pred_h(p, 1), bench.bg)
    a, b = dict(shared.named_buffers()), dict(alone.named_buffers())
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_output_folder_guard(tmp_path: Path) -> None:
    cfg = run.load_config(CONFIGS[0])
    run.check_output_dir(cfg, tmp_path / "new")
    (tmp_path / "foreign" / "runs").mkdir(parents=True)
    with pytest.raises(SystemExit):
        run.check_output_dir(cfg, tmp_path / "foreign")
    with pytest.raises(SystemExit):
        run.check_output_dir(cfg, run.REPO_ROOT / cfg["experiment"]["registered_run"])
    with pytest.raises(SystemExit):
        run.check_output_dir(cfg, run.REPO_ROOT / cfg["experiment"]["registered_run"] / "sub")
    own = tmp_path / "own"
    run.write_provenance(own, run.campaign_record(cfg, ARM_NAMES, [42, 137]))
    run.check_output_dir(cfg, own)
    with pytest.raises(SystemExit):
        run.check_output_dir(run.load_config(CONFIGS[1]), own)


def test_a_training_gate_that_the_runner_does_not_use_is_refused() -> None:
    cfg = run.load_config(CONFIGS[0])
    run.check_config(cfg)
    cfg["routing"]["train_gate"] = "deployed"
    with pytest.raises(SystemExit, match="train_gate"):
        run.check_config(cfg)


def test_more_than_eight_threads_are_refused() -> None:
    with pytest.raises(SystemExit):
        run.main(["--config", str(CONFIGS[0]), "--num-threads", "9", "--dry-run"])


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def test_reading_interpolates_and_extrapolates_as_specified() -> None:
    lift, kl, test = [0.4, 0.8, 0.2, 0.9], [0.1, 0.4, 0.5, 0.6], [0.2, 0.6, 0.1, 0.7]
    r = ana.read_at(0.6, lift, kl, test)
    assert r.ln_kl == pytest.approx(0.5 * (math.log(0.1) + math.log(0.4))) and r.test_lift == pytest.approx(0.4)
    assert not r.before_first
    r = ana.read_at(0.1, lift, kl, test)  # ln K = ln K1 + 2 ln(l / l1)
    assert r.before_first and r.ln_kl == pytest.approx(math.log(0.1 / 16)) and r.test_lift == pytest.approx(0.05)
    assert ana.read_at(0.8, lift, kl, test).ln_kl == pytest.approx(math.log(0.4))  # first crossing, not the later one
    with pytest.raises(ValueError):
        ana.read_at(0.95, lift, kl, test)
    with pytest.raises(ValueError):
        ana.read_at(0.6, lift, [0.0, 0.4, 0.5, 0.6], test)


def _snapshots(law: Callable[[float], float], lifts: Sequence[float]) -> dict[str, list[float]]:
    return {
        "step": [float(i) for i in range(1, len(lifts) + 1)], "lift": list(lifts), "test": list(lifts),
        "kl": [law(x) for x in lifts], "norm": [0.1 * x for x in lifts],
    }  # fmt: skip


def test_the_second_reading_follows_one_law_from_two_step_sizes() -> None:
    """Two edits with the same change at the same gain, one with small steps and one that makes its gain in one step."""
    law = lambda x: 0.04 * x * x  # noqa: E731
    fast, slow = _snapshots(law, (0.01, 1.2, 1.1)), _snapshots(law, (0.05, 0.2, 0.4, 0.7, 1.0))
    assert ana.compare_pair(fast, slow)["ln_ratio"] < math.log(0.4)  # ln K linear in the gain, across four decades
    pair = ana.second_reading_of_pair(fast, slow)
    assert pair["by_level"] == pytest.approx([0.0] * 4) and pair["norm"] == pytest.approx([0.0] * 4)
    assert pair["square_law"] == [4, 0]
    assert pair["whole"][3] == pytest.approx(2 * math.log(1.2)) and pair["whole_a"] == pytest.approx([2 * math.log(1.2 / x) for x in (0.25, 0.5, 0.75, 1.0)])
    assert pair["at_best"] == pytest.approx(2 * math.log(1.2)) and pair["at_last"] == pytest.approx(2 * math.log(1.1))
    # A cubic law between two measured gains is found from the two points; below them the square law is assumed.
    value, assumed = ana.read_power(0.3, (0.1, 0.8), (0.1**3, 0.8**3), 2.0)
    assert value == pytest.approx(3 * math.log(0.3)) and not assumed
    value, assumed = ana.read_power(0.3, (0.04, 0.8), (0.04**3, 0.8**3), 2.0)
    assert value == pytest.approx(3 * math.log(0.8) + 2 * math.log(0.3 / 0.8)) and assumed


def test_pair_uses_the_lower_best_lift_and_the_entry_limit() -> None:
    a = {"lift": [0.2, 0.4], "kl": [0.04, 0.16], "test": [0.2, 0.4]}
    b = {"lift": [0.2, 0.8], "kl": [0.01, 0.16], "test": [0.1, 0.7]}
    pair = ana.compare_pair(a, b)
    assert pair["l_star"] == pytest.approx(0.4) and pair["entered"]
    lb = math.log(0.01) + (0.1 / 0.6) * math.log(16), math.log(0.01) + (0.2 / 0.6) * math.log(16)
    want = [math.log(4), math.log(4), math.log(0.04) + 0.5 * math.log(4) - lb[0], math.log(0.16) - lb[1]]
    assert pair["ln_ratio"] == pytest.approx(np.mean(want))
    assert pair["early_readings"] == [1, 1] and pair["ln_ratio_without_early"] == pytest.approx(np.mean(want[1:]))
    low = {"lift": [0.05, 0.09], "kl": [0.04, 0.16], "test": [0.2, 0.4]}
    assert not ana.compare_pair(low, b)["entered"]


def test_clusters_match_the_conflicting_pairs(suite_a: Any) -> None:
    names = {ana.cluster_of("c1", s) for s in range(1, 7)} | {ana.cluster_of("c2", s) for s in range(1, 17)}
    assert len(names) == 18 == len(ana.CLUSTERS) and names == set(ana.CLUSTERS)
    for i, j in build_suite_c2_stream(suite_a).conflicting_pairs:
        assert ana.cluster_of("c2", i + 1) == ana.cluster_of("c2", j + 1)


def test_inference_by_hand_and_decision_rule() -> None:
    res = ana.infer([math.log(2) + 0.1 * (i + 1) for i in range(5)], null_ratio=2.0)
    assert res["p_two_sided"] == pytest.approx(2 / 32) and res["ratio"] == pytest.approx(2 * math.exp(0.3))
    half = 2.7764451 * np.std([0.1, 0.2, 0.3, 0.4, 0.5], ddof=1) / math.sqrt(5)
    assert res["ci95"] == pytest.approx([2 * math.exp(0.3 - half), 2 * math.exp(0.3 + half)])
    assert ana.decide([0.5, 1.9], 2.0) == "refuted" and ana.decide([2.1, 5.0], 2.0) == "supported"
    assert ana.decide([1.5, 2.5], 2.0) == "undecided" and ana.decide(None, 2.0) == "undecided"


def test_rule_has_the_power_stated_in_the_protocol() -> None:
    """Refuted with 0.02, 0.93, 0.58, 0.20 at ratios 2, 1, 1.3, 1.6 and supported with 0.53, 0.97 at 3 and 4.3."""
    rng = np.random.default_rng(0)
    for ratio, verdict, want in ((2, "refuted", 0.02), (1, "refuted", 0.93), (1.3, "refuted", 0.58), (1.6, "refuted", 0.20), (3, "supported", 0.53), (4.3, "supported", 0.97)):
        draws = rng.normal(math.log(ratio), 0.8, size=(1500, 18))
        hits = np.mean([ana.decide(ana.t_interval(d), 2.0) == verdict for d in draws])
        assert hits == pytest.approx(want, abs=0.04)


def _fake_campaign(root: Path, *, ratio: float, routed_factor: float = 1.0, slow_loss: float = 2.0) -> list[Path]:
    """Unit files of both models with known curves: K = c l^2, where c is ``ratio`` times larger without the span."""
    paths = []
    rng = np.random.default_rng(1)
    for path in CONFIGS:
        cfg = run.load_config(path)
        cfg["experiment"].update(output_root=str(root / path.stem), registered_run=str(root / f"registered_{path.stem}"))
        names = ("dyn_sae_m64", f"kv_free_r4_l{cfg['model']['hook_layer']}")
        arms = {name: {"summary": {"t0_final_forget_kl": kl}} for name, kl in zip(names, (0.15, 0.8))}
        core.atomic_write_json(root / f"registered_{path.stem}" / "runs" / "c1_seed_42.json", {"arms": arms})
        new = root / f"{path.stem}.yaml"
        root.mkdir(parents=True, exist_ok=True)
        new.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        paths.append(new)
        out = root / path.stem
        run.write_provenance(out, run.campaign_record(cfg, ARM_NAMES, [42, 137]))
        reference = ana.stored_routed_kl(cfg)
        for u in run.plan_units(ARM_NAMES, [42, 137], 42):
            head = run.unit_header(cfg, u)
            if u.kind == "routed":
                kl = reference.get(u.arm, 0.3) * routed_factor
                summ = {"final_forget_kl_t0": kl, "final_forget_kl_t0_t5": kl, "t6_wiki_kl": 0.0, "t0_final_top1": 0.1, "t0_top1": 0.1}
                core.atomic_write_json(out / f"{u.stem}.json", {**head, "routed": {"summary": summ}})
                continue
            c = {"span64": 1.0, "routed_lora_r4": 1.2, "routed_loreft_r4": 1.0}.get(u.arm, ratio)
            c *= math.exp(0.3 * rng.normal()) if u.arm == "free_r4" else 1.0
            top = 0.3 if u.arm == "free_r4_slow" else 0.05 if (u.suite, u.step) == ("c1", 2) else 1.0
            lifts = [top * f for f in (0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8)]
            snaps = [
                {"step": s, "lift_matching": x, "lift_test": 0.9 * x, "kl_t0": c * x * x, "kl_t0_bf16": c * x * x, "kl_in_float32": False,
                 "relative_edit_norm": 0.1, "loss_last3": slow_loss if u.arm == "free_r4_slow" else 0.5, "t0_top1": 0.1}
                for s, x in zip(run.snapshot_steps(cfg, u.suite), lifts)
            ]  # fmt: skip
            core.atomic_write_json(out / f"{u.stem}.json", {**head, "read_init_sha256": "x", "n_parameters": 1, "snapshots": snaps})
    return paths


def _analyze(paths: list[Path], out: Path) -> dict[str, Any]:
    ana.main(["--configs", *map(str, paths), "--out", str(out)])
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def test_analysis_recovers_a_known_ratio_and_prints_the_checks_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = _analyze(_fake_campaign(tmp_path / "u", ratio=4.0), tmp_path / "a")
    text = capsys.readouterr().out
    assert text.index("Check 1") < text.index("Check 2") < text.index("Check 3") < text.index("Check 4") < text.index("PRIMARY")
    prim = res["primary"]
    assert prim["verdict"] == "supported" and prim["ratio"] == pytest.approx(4.0, rel=0.25) and prim["n_clusters"] == 17
    assert prim["empty_clusters"] == ["C1 T2"] and res["failed_checks"] == []
    assert len(res["fallen_out"]["free_r4/span64"]) == 4  # one task, two models, two seeds
    assert res["early_readings"]["free_r4"] > 0 and res["primary_without_early_readings"]["ratio"] == pytest.approx(4.0, rel=0.25)
    assert set(res["second_family"]) == {"free_r4/span64 on gemma3_1b", "free_r4/span64 on gemma2_2b", "free_r4/free_r4_slow", "routed_lora_r4/span64"}
    assert res["second_family"]["routed_lora_r4/span64"]["ratio"] == pytest.approx(1.2)
    assert not res["no_advantage_sentence_allowed"]
    for name in ("P4_EQUAL_GAIN_REPORT.md", "equal_gain_curves.png", "equal_gain_curves.pdf", "c1_equal_gain.png"):
        assert (tmp_path / "a" / name).stat().st_size > 0
    # The second reading stands after the registered outcome; here both agree, since every curve has many small steps.
    assert text.index("PRIMARY") < text.index("## Second reading")
    again = res["second_reading"]["free_r4/span64"]
    assert again["equal_gain"]["ratio"] == pytest.approx(4.0, rel=0.25) and (again["pairs"], again["pairs_entered"]) == (88, 84)
    assert again["at_best_gain"]["ratio"] == pytest.approx(again["equal_gain"]["ratio"])
    assert res["second_reading"]["free_r4/span64 without the fixed-format tasks"]["equal_gain"]["n_clusters"] == 13
    with pytest.raises(SystemExit, match="already holds an analysis"):
        _analyze([tmp_path / "u" / f"{p.stem}.yaml" for p in CONFIGS], tmp_path / "a")


def test_verdict_line_names_a_failed_reproduction_and_an_incomplete_campaign(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _fake_campaign(tmp_path / "u", ratio=1.0, routed_factor=1.2, slow_loss=0.5)
    next((tmp_path / "u" / CONFIGS[0].stem).rglob("c2_t16_routed_lora_r4.json")).unlink()
    res = _analyze(paths, tmp_path / "a")
    lines = capsys.readouterr().out.splitlines()
    verdict = next(x for x in lines if x.startswith("PRIMARY"))
    assert "refuted" in verdict and "FAILED" in verdict and "reproduction" in verdict and "complete" in verdict
    slowed = next(x for x in lines if x.strip().startswith("free_r4/free_r4_slow"))
    assert "FAILED" in slowed
    assert res["primary"]["verdict"] == "refuted"
    # A unit made under other settings is not read.
    unit = next((tmp_path / "u" / CONFIGS[1].stem).rglob("c1_t01_span64.json"))
    unit.write_text(unit.read_text(encoding="utf-8").replace('"fingerprint": "', '"fingerprint": "0'), encoding="utf-8")
    rows, absent = ana.load_units(run.load_config(paths[1]), tmp_path / "u" / CONFIGS[1].stem)
    assert len(rows) == 142 and len(absent) == 1 and "other settings" in absent[0]


def test_slowed_edit_is_compared_in_the_direction_of_the_primary_test(tmp_path: Path) -> None:
    """Unconfined over slowed: 1 if both follow one curve, well above 1.5 if slowing alone protects."""
    same = _analyze(_fake_campaign(tmp_path / "u", ratio=1.0), tmp_path / "a")["second_family"]["free_r4/free_r4_slow"]
    assert same["ratio"] == pytest.approx(1.0, rel=0.25) and same["same_curve"]
    curves = {arm: {("gemma3_1b", 42, "c1", 1): {"lift": [1.0], "kl": [k], "test": [1.0]}} for arm, k in (("free_r4", 4.0), ("free_r4_slow", 1.0))}
    pair = next(iter(ana.compare_arms(curves, "free_r4", "free_r4_slow").values()))
    assert math.exp(pair["ln_ratio"]) == pytest.approx(4.0)


def test_a_reduced_design_is_marked_in_the_verdict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _fake_campaign(tmp_path / "u", ratio=1.0)
    _analyze(paths[:1], tmp_path / "one_model")
    verdict = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("PRIMARY"))
    assert "FAILED" in verdict and "both models" in verdict
    for path in paths:  # a shorter plan in the configuration does not shorten the analysis
        cfg = run.load_config(path)
        cfg["experiment"].update(seeds=[42], arms=["span64", "free_r4"])
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        for unit in (tmp_path / "u" / path.stem / "units").rglob("*.json"):
            if "seed_137" in unit.as_posix():
                unit.unlink()
    res = _analyze(paths, tmp_path / "one_seed")
    lines = capsys.readouterr().out.splitlines()
    verdict = next(x for x in lines if x.startswith("PRIMARY"))
    assert "campaign not complete" in verdict and "read matrices" in verdict and not res["checks"]["shared_read"]["ok"]
    assert "FAILED" in next(x for x in lines if "without the readings before the first snapshot" in x)


def test_analysis_refuses_a_folder_with_other_subfolders(tmp_path: Path) -> None:
    paths = _fake_campaign(tmp_path / "u", ratio=1.0)
    (tmp_path / "other" / "runs").mkdir(parents=True)
    with pytest.raises(SystemExit, match="runs"):
        ana.main(["--configs", *map(str, paths), "--out", str(tmp_path / "other")])

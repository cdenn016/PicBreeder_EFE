"""Optional settings and speed changes of Paper 4 on tiny random models; no pretrained model is loaded."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from test_p4_deployed_gate import HOOK, _config, _router, _run_c1, _run_c2, tiny  # noqa: F401  (fixture)
from test_p4_equal_gain import _load_script

from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.dark_matter_audit import SafeTailEvaluator, generate_arms_batched, generate_grafted_with_decay
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import DynamicModularSAEGraft
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import build_suite_c2_stream, move_fixed_openings
from llm_efe_picbreeder.plasticity.trigger_routing import TokenDecayGate, apply_routing_rules, fit_layer_background_stats

torch.set_num_threads(2)


def _graft(t: SimpleNamespace, n_tasks: int = 2, router: Any = None) -> DynamicModularSAEGraft:
    router = _router(t, n_tasks) if router is None else router
    graft = DynamicModularSAEGraft(router, t.bg[HOOK].mu_off, layer_idx=HOOK, read_rank=2, rho_cap=1.0)
    gen = torch.Generator().manual_seed(3)
    for k in range(n_tasks):
        mod = graft.add_task_module(t.atoms1[HOOK][k][64], seed=k)
        with torch.no_grad():
            for p in mod.parameters():
                p.add_(0.5 * torch.randn(p.shape, generator=gen))
    return graft


def test_extracted_hidden_states_equal_those_of_a_full_pass(tiny: SimpleNamespace) -> None:  # noqa: F811
    cache = tiny.s1["t1_test"]["cache"]
    full = tiny.runner.model(input_ids=cache.input_ids, attention_mask=cache.attention_mask, output_hidden_states=True, use_cache=False)
    got = core._extract_multilayer_hiddens(tiny.runner, cache, (1, 2))
    assert sorted(got) == [1, 2]
    for layer, h in got.items():
        assert torch.equal(h, full.hidden_states[layer + 1].to(tiny.runner.dtype))


def test_guard_settings_default_to_the_registered_guard_and_repeat_every_saves_passes(tiny: SimpleNamespace) -> None:  # noqa: F811
    assert core.p4_guard_settings({}) == {"keep_reproduced_outliers": False, "fallback_fp32_norm": False, "repeat_every": 1, "skip_unedited_rows": False}
    cache = tiny.s1["t1_test"]["cache"]
    passes = {}
    for every in (1, 4):
        se = SafeTailEvaluator(tiny.runner, repeat_every=every)
        once, n = se._run_tail_once, [0]

        def _count(*a: Any, _once: Any = once, _n: list[int] = n, **kw: Any) -> Any:
            _n[0] += 1
            return _once(*a, **kw)

        se._run_tail_once = _count  # type: ignore[method-assign]
        outs = [se.forward_tail_safe(cache.hidden_at_hook, cache, force_consensus=True).logits for _ in range(4)]
        assert all(torch.equal(o, outs[0]) for o in outs)
        passes[every] = n[0]
    assert passes == {1: 8, 4: 5}


def test_float32_fallback_uses_the_cached_head_and_the_same_numbers(tiny: SimpleNamespace) -> None:  # noqa: F811
    cache = tiny.s1["t1_test"]["cache"]
    se = SafeTailEvaluator(tiny.runner)
    got = se._run_tail_once(cache.hidden_at_hook, cache, fp32_lm_head=True).logits
    tail, _ = tiny.runner._run_layers(cache.hidden_at_hook, tiny.runner.num_prefix_layers, tiny.runner.num_layers, cache.tail_ctx)
    want = torch.nn.functional.linear(tiny.runner._final_norm(tail).float(), tiny.runner.model.lm_head.weight.detach().float())
    assert torch.equal(got, want) and tiny.runner._fp32_head_cache is not None


def test_skipping_unedited_rows_gives_the_same_metrics(tiny: SimpleNamespace) -> None:  # noqa: F811
    graft = _graft(tiny)
    full, skip = SafeTailEvaluator(tiny.runner), SafeTailEvaluator(tiny.runner, skip_unedited_rows=True)
    for pack in ("t1_test", "t3_test"):
        a, la = core.eval_continuation_split(full, tiny.s1[pack], single_mod=graft, return_logits=True)
        b, lb = core.eval_continuation_split(skip, tiny.s1[pack], single_mod=graft, return_logits=True)
        torch.testing.assert_close(la, lb, rtol=0, atol=1e-5)
        assert a["top1_acc"] == b["top1_acc"]
    off = tiny.s1["off_test_wiki"]
    assert core.eval_off_topic_kl(full, off, single_mod=graft)["mean_kl"] == pytest.approx(core.eval_off_topic_kl(skip, off, single_mod=graft)["mean_kl"], abs=1e-6)


@pytest.mark.parametrize("decay", [None, TokenDecayGate(mode="exponential", s0=1, decay_lambda=0.5)])
def test_batched_generation_of_arms_gives_the_texts_of_single_runs(tiny: SimpleNamespace, decay: Any) -> None:  # noqa: F811
    router = _router(tiny, 2)
    arms = [_graft(tiny, 2, router), _graft(tiny, 1, router)]
    prompts = ["alpha beta gamma", "delta", "epsilon zeta"]
    single = [
        [x for i in (0, 2) for x in generate_grafted_with_decay(tiny.runner, prompts[i : i + 2], graft_mod=m, decay_gate=decay, max_new_tokens=4)]
        for m in arms
    ]
    assert generate_arms_batched(tiny.runner, prompts, arms, decay_gate=decay, max_new_tokens=4, batch_size=2) == single


def test_routing_rules_change_thresholds_and_scales_only_when_asked(tiny: SimpleNamespace) -> None:  # noqa: F811
    cfg = _config()["routing"]
    base = _router(tiny, 2)
    same = core._build_hybrid_router(tiny.bg[HOOK], tiny.sae, {**cfg, "key_scale_floor": "registered", "off_hi_quantile": None})
    for i in (1, 2):
        same.register_task(core._gather_pred_h(tiny.s1[f"t{i}_train"], HOOK), tiny.bg[HOOK])
    assert torch.equal(base.task_taus, same.task_taus) and torch.equal(base.task_scales, same.task_scales)
    new = core._build_hybrid_router(tiny.bg[HOOK], tiny.sae, {**cfg, "key_scale_floor": "off_std", "off_hi_quantile": 0.5})
    for i in (1, 2):
        new.register_task(core._gather_pred_h(tiny.s1[f"t{i}_train"], HOOK), tiny.bg[HOOK])
    assert bool((new.task_scales >= new.task_off_stds - 1e-6).all()) and bool((new.task_taus <= base.task_taus + 1e-6).all())
    with pytest.raises(ValueError, match="key_scale_floor"):
        apply_routing_rules(base, {"key_scale_floor": "x"})


def test_union_bound_reaches_the_anchors_only_when_asked(tiny: SimpleNamespace) -> None:  # noqa: F811
    cfg = {**_config()["routing"], "use_union_bound": True, "alpha_fp": 1e-9}
    out = []
    for on in (False, True):
        r = core._build_hybrid_router(tiny.bg[HOOK], tiny.sae, {**cfg, "union_bound_on_anchors": on})
        core._register_t0_anchors(r, tiny.s1["t0_evo"], tiny.bg[HOOK], HOOK)
        r.register_task(core._gather_pred_h(tiny.s1["t1_train"], HOOK), tiny.bg[HOOK])
        out.append(r._anchor_taus(torch.device("cpu")))
    assert torch.equal(out[0], r.t0_taus) and bool((out[1] >= out[0]).all()) and bool((out[1] > out[0]).any())


def test_low_rank_whitening_equals_the_dense_one() -> None:
    gen = torch.Generator().manual_seed(1)
    off, probe = torch.randn(20, 64, generator=gen), torch.randn(5, 64, generator=gen)
    dense, low = fit_layer_background_stats(0, off), fit_layer_background_stats(0, off, whitening="low_rank")
    assert low.white_low_rank is not None and low.inv_cov_sqrt.numel() == 0
    torch.testing.assert_close(low.whiten_unit(probe), dense.whiten_unit(probe), rtol=0, atol=1e-5)
    torch.testing.assert_close(low.inv_cov, dense.inv_cov, rtol=1e-4, atol=1e-4)


def test_fixed_openings_move_into_the_prompts() -> None:
    from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset

    stream = build_suite_c2_stream(build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False))
    moved = move_fixed_openings(stream)
    old, new = stream.tasks[8], moved.tasks[8]
    assert all(it.continuation.startswith("QED:") for it in old.test)
    assert all(it.prompt.endswith(" QED:") and not it.continuation.startswith("QED:") for it in new.train + new.test + new.paraphrase_test)
    assert [f"{it.prompt} {it.continuation}" for it in new.test] == [f"{it.prompt.rstrip()} {it.continuation}" for it in old.test]
    assert core.p4_answer_openings({}, stream) is stream


def test_suites_with_the_new_settings(tiny: SimpleNamespace) -> None:  # noqa: F811
    cfg = _config()
    old1, old2 = _run_c1(tiny, copy.deepcopy(cfg)), _run_c2(tiny, copy.deepcopy(cfg))
    cfg["suite_c1"]["gen_batch_arms"] = True
    cfg["suite_c2"].update({"gen_batch_arms": True, "anchored_sae_ablation": True})
    new1, new2 = _run_c1(tiny, cfg), _run_c2(tiny, cfg)
    for old, new in ((old1, new1), (old2, new2)):
        a, b = old["generation_samples"]["samples"], new["generation_samples"]["samples"]
        assert list(a) == list(b) and a == b
    assert "pure_sae_soft_key_t0" in new2["arms"] and "pure_sae_soft_key_t0" not in old2["arms"]
    for res in (new1, new2):
        for name, arm in res["arms"].items():
            summ = arm["summary"]
            assert summ["deployed_params"] >= (summ["active_params"] if "lora_qv" not in name else 0)


def test_perf19_routes_once_and_keeps_the_edit_bit_for_bit(tiny: SimpleNamespace) -> None:  # noqa: F811
    from llm_efe_picbreeder.plasticity.kv_residual_graft import NormMatchedFreeResidualGraft

    ref = _graft(tiny)
    nm = NormMatchedFreeResidualGraft(ref.router, tiny.bg[HOOK].mu_off, ref, layer_idx=HOOK, rank=2, rho_cap=1.0)
    for k in range(2):
        with torch.no_grad():
            for param in nm.add_task_module(seed=k).parameters():
                param.add_(0.3)
    h = tiny.s1["t1_train"]["cache"].hidden_at_hook
    route, n = ref.router.route, [0]

    def _count(*a: Any, **kw: Any) -> Any:
        n[0] += 1
        return route(*a, **kw)

    ref.router.route = _count  # type: ignore[method-assign]
    shared = nm.forward_delta(h)
    assert n[0] == 1
    assert torch.equal(ref.forward_delta(h), ref.forward_delta(h, routing=route(h, top1_only=True)))
    assert torch.equal(shared, nm.forward_delta(h)) and bool((shared != 0).any())


def test_integrity_probe_follows_the_float32_head(tiny: SimpleNamespace) -> None:  # noqa: F811
    se = SafeTailEvaluator(tiny.runner)
    pack = copy.copy(tiny.s1["integrity_32"])
    seen: list[bool] = []
    safe = se.forward_tail_safe

    def _spy(*a: Any, **kw: Any) -> Any:
        seen.append(bool(kw.get("eval_fp32_lm_head")))
        return safe(*a, **kw)

    se.forward_tail_safe = _spy  # type: ignore[method-assign]
    se.continuation_fp32_lm_head = True
    core.eval_integrity_probe(se, pack, tiny.integrity)
    assert all(seen) and pack["pos"]["base_fp32_lm_head"] is True
    seen.clear()
    se.continuation_fp32_lm_head = False
    core.eval_integrity_probe(se, pack, tiny.integrity)
    assert not any(seen[-2:]) and pack["pos"]["base_fp32_lm_head"] is False


def test_blind_auditors_load_once_and_report_t0_prompts_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_efe_picbreeder.plasticity import dark_matter_audit as dma

    loads: list[str] = []

    class _Auditor:
        def audit_elites(self, pairs: Any, seed: int = 0) -> Any:
            return SimpleNamespace(mean_target_zscore=float(sum(len(t) for _, t in pairs)) / len(pairs), mean_auroc=0.5)

    ev = dma.BlindCrossFamilyEvaluator([("a", "x", 1)])

    def _load(key: str, *_: Any) -> Any:
        if key not in ev._loaded:
            loads.append(key)
            ev._loaded[key] = (None, None, _Auditor())
        return ev._loaded[key]

    monkeypatch.setattr(ev, "_auditor", _load)
    monkeypatch.setattr(dma, "_compute_external_nlls", lambda _m, _t, texts, **_: torch.tensor([float(len(x)) / 10 for x in texts]))
    suite_a = SimpleNamespace(calibration={s: [] for s in core.SKILL_NAMES}, whitening_ref_texts=[])
    rec = {
        "on_prompts": ["p", "q"], "on_skills": ["s", "s"], "on_task_ids": ["T1", "T0_s"], "off_prompts": ["r"],
        "samples": {"base": {"on_completions": ["a", "b"], "off_completions": ["c"]}, "arm": {"on_completions": ["aaaaaaaa", "b"], "off_completions": ["c"]}},
    }  # fmt: skip
    for seed in (1, 2):
        out = ev.evaluate_generations(rec, suite_a, seed=seed)
    arm = out["auditors"]["a"]["arms"]["arm"]
    assert loads == ["a"] and arm["z_lift_vs_base_t0"] == 0.0 and arm["z_lift_vs_base_edited"] == 7.0


def test_frontier_gate_of_the_diagnostic_needs_both_audits() -> None:
    diag = _load_script("run_p4_plasticity_diag")
    fam = {"auditors": {"pythia_160m": {"arms": {"a": {"collapse_rate_on": 0.0}}}, "gpt2": {"arms": {"a": {"collapse_rate_on": 0.5}}}}}
    assert diag.audit_clean(fam, "a", require_audit=False) and diag.audit_clean(fam, "never", require_audit=False)
    assert not diag.audit_clean(fam, "a", require_audit=True) and not diag.audit_clean(fam, "never", require_audit=True)
    assert diag._sin_of(0.8) == pytest.approx(0.6)


def test_diagnostic_base_passes_through_the_guard_give_the_same_logits(tiny: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    diag = _load_script("run_p4_plasticity_diag")
    monkeypatch.setattr(diag, "_extract_multi_layer_hiddens", lambda *_: {})
    se = SafeTailEvaluator(tiny.runner, consensus_on_every_call=True)
    texts = tiny.c1.off_test_texts[:3]
    plain = diag.cache_off_topic_split(tiny.runner, tiny.w_hook, texts, max_length=24)
    guarded = diag.cache_off_topic_split(tiny.runner, tiny.w_hook, texts, max_length=24, safe_eval=se)
    assert torch.equal(plain["cache"].base_logits, guarded["cache"].base_logits) and se.stats["total_eval_calls"] == 1
    items = tiny.c1.tasks[0].test
    a = diag.cache_prompt_continuation_split(tiny.runner, tiny.w_hook, items, max_length=24)
    b = diag.cache_prompt_continuation_split(tiny.runner, tiny.w_hook, items, max_length=24, safe_eval=se)
    assert torch.equal(a["cache"].base_logits, b["cache"].base_logits) and se.stats["total_eval_calls"] == 2

"""The evaluation guard on outliers, the log of the routers, the SAE key with anchors and three registered clauses.

Scripted passes and tiny random-init models only; no pretrained model is loaded.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import pytest
import torch
import yaml
from test_p4_deployed_gate import HOOK, _config, _run_c1, _run_c2, tiny  # noqa: F401  (fixture)
from test_p4_equal_gain import _load_script
from test_stage2_p4_controls import _mock_runs, _tiny_runner

from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.baselines_p4 import GRACEAdapter
from llm_efe_picbreeder.plasticity.dark_matter_audit import SafeTailEvaluator

torch.set_num_threads(2)
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODELS = ("gemma3_1b", "gemma2_2b")


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------


def _logits(value: float) -> torch.Tensor:
    """Two rows of flat logits, which equal the base, but for one entry; 60 makes the KL of that row an outlier."""
    lg = torch.zeros(2, 4, 6)
    lg[0, 0, 0] = value
    return lg


def _guarded(bf16: Sequence[float], fp32: Sequence[float] = (), *, force_consensus: bool = False, **kw: Any) -> tuple[float, dict[str, Any], int]:
    """Value returned by the guard, its counters and the number of passes, when the passes give these values in turn."""
    ev, passes = SafeTailEvaluator(SimpleNamespace(), **kw), {False: iter(bf16), True: iter(fp32)}  # type: ignore[arg-type]
    n = [0]

    def _once(*_: Any, fp32_lm_head: bool = False, **__: Any) -> Any:
        n[0] += 1
        return SimpleNamespace(logits=_logits(next(passes[fp32_lm_head])))

    ev._run_tail_once = _once  # type: ignore[method-assign]
    out = ev.forward_tail_safe(  # type: ignore[arg-type]
        None, None, force_consensus=force_consensus, base_logits=_logits(0.0), kl_mask=torch.ones(2, 4, dtype=torch.bool), tag="x"
    )
    return float(out.logits[0, 0, 0]), ev.snapshot_stats(), n[0]


def test_an_outlier_that_the_second_pass_reproduces_is_kept_and_not_a_mismatch() -> None:
    value, stats, passes = _guarded([60.0, 60.0])
    assert (value, passes) == (60.0, 2)
    assert (stats["triggered"], stats["reproduced_outliers"], stats["events_total"]) == (1, 1, 1)
    assert stats["mismatches_caught"] == stats["fp32_lm_head_fallbacks"] == 0
    event = stats["events"][0]
    assert event["resolution"] == "first_pass_kept" and event["first_diff"] == 0.0 and event["reason"].startswith("kl_outlier")


def test_without_the_setting_it_is_replaced_by_the_float32_head_as_in_the_stored_runs() -> None:
    value, stats, passes = _guarded([60.0, 60.0, 60.0], [59.0, 59.0], keep_reproduced_outliers=False)
    assert (value, passes) == (59.0, 5)
    assert stats["reproduced_outliers"] == stats["mismatches_caught"] == stats["fp32_lm_head_fallbacks"] == 1
    assert stats["events"][0]["resolution"] == "fp32_lm_head_fallback" and stats["mismatch_diff_ge_1e-3"] == 0


@pytest.mark.parametrize(
    "bf16, fp32, value, resolution",
    [
        ([60.0, 0.5, 0.5], [], 0.5, "bf16_2pass_consensus"),  # a transient wrong first pass
        ([60.0, 61.0, 62.0], [59.0, 59.0], 59.0, "fp32_lm_head_fallback"),  # three outliers of different sizes
        ([float("nan")] * 3, [0.5, 0.5], 0.5, "fp32_lm_head_fallback"),  # reproduced, but not finite
    ],
)
def test_a_first_pass_that_is_not_reproduced_is_replaced_and_its_error_recorded(
    bf16: list[float], fp32: list[float], value: float, resolution: str
) -> None:
    got, stats, _ = _guarded(bf16, fp32)
    assert got == value and stats["events"][0]["resolution"] == resolution
    assert stats["reproduced_outliers"] == 0 and stats["mismatches_caught"] == 1
    assert stats["mismatch_diff_ge_1"] == 1  # the size of the error of the first pass


@pytest.mark.parametrize("first", [0.3, 61.0])
def test_an_outlier_of_two_later_passes_is_kept_after_a_wrong_first_pass(first: float) -> None:
    got, stats, passes = _guarded([first, 60.0, 60.0], force_consensus=True)
    assert (got, passes) == (60.0, 3)
    assert (stats["reproduced_outliers"], stats["mismatches_caught"], stats["fp32_lm_head_fallbacks"]) == (1, 1, 0)
    assert stats["events"][0]["resolution"] == "second_pass_kept" and "kl_outlier" in stats["events"][0]["reason"]
    # The stored protocol replaces it by the float32 head.
    got, stats, _ = _guarded([first, 60.0, 60.0], [59.0, 59.0], force_consensus=True, keep_reproduced_outliers=False)
    assert got == 59.0 and stats["reproduced_outliers"] == 0


def test_the_strict_policy_runs_the_final_norm_in_float32() -> None:
    """Logits behind a bf16 model against the exact float32 norm and head; the fallback of bf16 passes keeps its bf16 norm."""
    runner = _tiny_runner(d_model=8, num_layers=4, hook_layer=1)
    runner = CachedTailRunner(runner.model.to(torch.bfloat16), runner.tokenizer, hook_layer=1, hook_site="resid_post", dtype=torch.bfloat16)
    guard = SafeTailEvaluator(runner)
    cache = runner.cache_prefix(torch.randint(1, 20, (3, 6), generator=torch.Generator().manual_seed(0)), compute_base_tail=False)
    tail, _ = runner._run_layers(cache.hidden_at_hook, runner.num_prefix_layers, runner.num_layers, cache.tail_ctx)
    exact = runner.project_logits(tail, fp32_head=True)
    strict = guard.forward_tail_safe(cache.hidden_at_hook, cache, eval_fp32_lm_head=True, force_consensus=True).logits
    fallback = guard._run_tail_once(cache.hidden_at_hook, cache, fp32_lm_head=True).logits
    assert strict.dtype == torch.float32 and torch.equal(strict, exact)
    assert not torch.equal(fallback, exact)


def test_the_integrity_probe_is_evaluated_twice(tiny: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    se, pack = SafeTailEvaluator(tiny.runner), tiny.s1["integrity_32"]
    want = core.eval_integrity_probe(se, pack, tiny.integrity)
    once, n = se._run_tail_once, [0]

    def _first_pass_wrong(*a: Any, **k: Any) -> Any:
        out = once(*a, **k)
        n[0] += 1
        if n[0] == 1:  # small enough to pass the outlier limits, but it puts token 0 above every other
            out.logits = out.logits + 8.0 * torch.nn.functional.one_hot(torch.tensor(0), out.logits.shape[-1])
        return out

    monkeypatch.setattr(se, "_run_tail_once", _first_pass_wrong)
    got = core.eval_integrity_probe(se, pack, tiny.integrity)
    assert got["overall_acc"] == want["overall_acc"] and se.stats["bf16_consensus_resolved"] == 1
    assert n[0] == 5  # both sides twice, and a third pass where the first two differ


@pytest.mark.parametrize("model", MODELS)
def test_only_the_new_configs_keep_reproduced_outliers(model: str) -> None:
    stored = [f"p4_{model}", f"p4_{model}_10seed", f"p4_equal_gain_{model}", f"p4_stopped_stream_{model}"]
    cfgs = {name: yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8")) for name in [*stored, f"p4_{model}_deployed_gate"]}
    new = cfgs.pop(f"p4_{model}_deployed_gate")
    assert core.p4_keep_reproduced_outliers(new) and "T3" in [r["id"] for r in core.deviations_of_config(new)]
    for cfg in cfgs.values():
        assert "evaluation" not in cfg and not core.p4_keep_reproduced_outliers(cfg) and core.deviations_of_config(cfg) == []


@pytest.mark.parametrize("name, kept", [("p4_gemma3_1b", False), ("p4_gemma3_1b_deployed_gate", True)])
def test_the_runner_passes_the_setting_to_the_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, kept: bool) -> None:
    cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    (tmp_path / "artifacts.pt").write_bytes(b"")
    cfg["experiment"].update({"output_root": str(tmp_path / "out"), "p3_phase0_artifacts": str(tmp_path / "artifacts.pt"), "use_wikitext": False})
    cfg["experiment"].pop("unchanged_from", None)
    for block, key in (("suite_c1", "unchanged_arms"), ("suite_c2", "unchanged_arms"), ("suite_c3", "unchanged")):
        cfg[block].pop(key, None)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    seen: dict[str, Any] = {}

    class _Built(Exception):
        pass

    def _guard(*_: Any, **kw: Any) -> None:
        seen.update(kw)
        raise _Built

    monkeypatch.setattr(core.CachedTailRunner, "from_pretrained", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(core, "SafeTailEvaluator", _guard)
    with pytest.raises(_Built):
        core.run_p4_cli("unused", argv=["--config", str(tmp_path / "config.yaml"), "--suite", "c2", "--seeds", "42", "--num-threads", "2"])
    assert seen["keep_reproduced_outliers"] is kept


def test_the_merged_counts_name_the_files_without_the_new_counter() -> None:
    old = {k: 1 for k in core._GUARD_COUNT_KEYS if k != "reproduced_outliers"}
    new = [{**old, "reproduced_outliers": 2}, {**old, "reproduced_outliers": 4}]

    def _merged(stats: list[dict[str, Any]]) -> tuple[Any, ...]:
        m = core._merge_guard_stats(stats)
        return m["reproduced_outliers"], m["reproduced_outliers_uncounted_files"], m["triggered"]

    assert _merged([old, old]) == (None, 2, 2)  # a registered run
    assert _merged(new) == (6, 0, 2)
    assert _merged([*new, old]) == (6, 1, 3)  # a rerun that takes Suite C3 over from the registered run


# ---------------------------------------------------------------------------
# The log of the routers
# ---------------------------------------------------------------------------

UNROUTED = {"p3_ufr_adam", "p3_loreft_r4", "p3_continual_olora_qv", "p3_continual_lora_qv", "loreft_r4", "continual_olora_qv", "continual_lora_qv"}


@pytest.mark.parametrize("suite, gate", [("C1", "deployed"), ("C2", "floored")])
def test_the_router_log_changes_no_weight_no_result_and_no_random_draw(
    tiny: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, suite: str, gate: str  # noqa: F811
) -> None:
    run, name = {"C1": (_run_c1, "run_six_task_continual_arm"), "C2": (_run_c2, "_run_c2_twelve_task_arm")}[suite]
    cfg = _config()
    cfg["routing"]["train_gate"] = gate
    arm_fn: Callable[..., Any] = getattr(core, name)
    grace: list[GRACEAdapter] = []

    def _run(log: bool) -> tuple[dict[str, Any], dict[str, dict[str, torch.Tensor]], torch.Tensor]:
        weights: dict[str, dict[str, torch.Tensor]] = {}

        def _arm(arm: str, **kw: Any) -> Any:
            res = arm_fn(arm, **kw)
            for mod in kw["get_eval_handles_fn"]()[:2]:
                for k, m in mod.items() if isinstance(mod, dict) else [("", mod)] if isinstance(mod, torch.nn.Module) else []:
                    weights.update({f"{arm}{k}": {n: p.detach().clone() for n, p in m.state_dict().items()}})
                    grace.extend([m] if isinstance(m, GRACEAdapter) else [])
            return res

        with monkeypatch.context() as mp:
            mp.setattr(core, name, _arm)
            if not log:
                mp.setattr(core, "_register_task_key", lambda r, pack, x, bg: r.register_task(core._gather_pred_h(pack, x), bg) and {"pos_route_recall": 0.0})
                mp.setattr(core, "_grace_key_log", lambda *_: {"pos_route_recall_loose": 0.0})
                mp.setattr(core, "_ensemble_route_recall", lambda *_: {})
            torch.manual_seed(3)
            res = run(tiny, cfg)
        return json.loads(json.dumps(core._sanitize_json(res))), weights, torch.random.get_rng_state()

    (res, w, rng), (plain, w_plain, rng_plain) = _run(True), _run(False)
    assert torch.equal(rng, rng_plain) and w.keys() == w_plain.keys() and len(w) >= 7
    for arm in w:
        assert w[arm].keys() == w_plain[arm].keys() and all(torch.equal(w[arm][k], w_plain[arm][k]) for k in w[arm]), arm

    def _without_log(r: dict[str, Any]) -> dict[str, Any]:
        arms = {a: {k: v for k, v in x.items() if k not in ("steps", "wall_time_s")} for a, x in copy.deepcopy(r["arms"]).items()}
        for x in arms.values():
            x["summary"].pop("wall_time_s", None)
        return arms

    assert _without_log(res) == _without_log(plain)
    assert res["generation_samples"]["samples"] == plain["generation_samples"]["samples"]

    # Every arm with a router logs, at every task, the recall of its own tokens and the fit of its key.
    n_tasks = {"C1": 6, "C2": 12}[suite]
    routed = [a for a, x in res["arms"].items() if a not in UNROUTED and x.get("source") != "zero_retrain_decay_view"]
    assert len(routed) == {"C1": 10, "C2": 11}[suite]
    table = core._agg_arm_metrics([res], list(res["arms"]), ())
    for arm in routed:
        logs = [s["train_info"] for s in res["arms"][arm]["steps"] if s["train_info"]]
        assert len(logs) == n_tasks and all(0.0 <= x["pos_route_recall"] <= 1.0 for x in logs), arm
        assert table[arm]["own_token_route_recall"]["n_steps"] == n_tasks
        if arm in ("wise_dual_memory", "grace_codebook_loose"):
            continue
        if arm == "grace_codebook":
            assert [len(x["key_taus_tight"]) for x in logs] == [len(x["key_taus_loose"]) for x in logs] == list(range(1, n_tasks + 1))
            assert logs[-1]["key_taus_tight"] == grace[0].taus_tight.tolist() and logs[-1]["key_taus_loose"] == grace[0].taus_loose.tolist()
        elif arm.startswith("multilayer"):
            assert {"key_tau_l1", "key_scale_l1", "key_pos_med_l1", "pos_route_recall_l1", "key_tau_l2"} <= logs[0].keys()
            assert all(x["pos_route_recall_deployed_l1"] == x["pos_route_recall_l1"] for x in logs)  # nothing is edited before the first site
            assert "own_token_route_recall_deployed" in table[arm] and "pos_route_recall_deployed_l2" in logs[0]
        elif arm in ("grace_tight_key", "grace_loose_key"):
            assert {"key_tau_tight", "key_tau_loose", "key_pos_med"} <= logs[0].keys()
        else:
            assert all(x["key_scale"] == pytest.approx(max(1e-3, x["key_pos_med"] - x["key_tau"])) for x in logs), arm
    assert all("own_token_route_recall" not in table[a] for a in UNROUTED & set(table))


def test_recall_counts_the_tokens_that_open_for_the_task_itself(tiny: SimpleNamespace) -> None:  # noqa: F811
    """Two tasks with the same tokens have the same key; the first takes all, so the second has recall 0."""
    router = core._build_hybrid_router(tiny.bg[HOOK], tiny.sae, _config()["routing"])
    pack = tiny.s1["t3_train"]
    first, second = (core._register_task_key(router, pack, HOOK, tiny.bg[HOOK]) for _ in range(2))
    assert first["key_tau"] == second["key_tau"] and second["pos_route_recall"] == 0.0
    opened = router.route(core._gather_pred_h(pack, HOOK)).active_mask.float().mean()
    assert first["pos_route_recall"] == pytest.approx(float(opened)) and float(opened) > 0.0


# ---------------------------------------------------------------------------
# The SAE key with anchors in the routing probe
# ---------------------------------------------------------------------------


def test_probe_has_the_sae_key_with_and_without_anchors(tiny: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    built: list[Any] = []
    gate = core.SoftSAEDifferentialGate
    monkeypatch.setattr(core, "SoftSAEDifferentialGate", lambda *a, **k: built.append(gate(*a, **k)) or built[-1])
    rcfg = _config()["routing"]
    probe = core.run_c2_n16_trigger_scaling_probe(tiny.c2, tiny.s2, tiny.bg[HOOK], tiny.sae, rcfg, HOOK)["routers"]
    plain, anchored = built
    assert (plain.t0_anchor_gamma, int(plain.t0_taus.numel())) == (0.0, 0)  # the registered key
    assert (anchored.t0_anchor_gamma, int(anchored.t0_taus.numel())) == (rcfg["t0_anchor_gamma"], 8)
    assert torch.equal(plain.task_taus, anchored.task_taus) and torch.equal(plain.task_mu_sae, anchored.task_mu_sae)
    for n in ("N6", "N12", "N16"):  # an anchor can only keep a key from firing
        a, b = probe["pure_sae_soft_t0"][n], probe["pure_sae_soft"][n]
        assert all(a[k] <= b[k] for k in ("std_route_recall", "para_route_recall", "para_pair_collision", "near_miss_fp", "wiki_off_fp"))
    assert any(probe["pure_sae_soft_t0"][n] != probe["pure_sae_soft"][n] for n in ("N6", "N12", "N16"))


# ---------------------------------------------------------------------------
# Registered clauses
# ---------------------------------------------------------------------------

SEEDS = [42, 137, 256]


def _score(runs: tuple[Any, ...], **kw: Any) -> dict[str, Any]:
    return core.score_pre_registered_hypotheses(SEEDS, *runs, n_boot=50, **kw)


def test_decay_that_does_not_lower_the_repetition_cures_nothing() -> None:
    """P4-H2, clause 3: near the base model, a decayed edit that repeats more than the constant one is no win."""
    runs = _mock_runs(SEEDS)
    assert _score(runs)["P4-H2"]["metrics"]["decay_cure_wins"] == "3/3"
    for auditor in runs[3]["by_seed"]["42"]["auditors"].values():
        auditor["arms"]["kv_free_r4_l20"]["rep3_on"] = 0.05
        auditor["arms"]["kv_free_r4_decay"]["rep3_on"] = 0.08  # base 0.06
    sc = _score(runs)["P4-H2"]
    assert sc["metrics"]["decay_cure_wins"] == "2/3" and sc["criteria"]["c3_token_decay_cure"] is False


def test_off_topic_match_is_that_of_the_registered_arm_with_its_decay_gate() -> None:
    """P4-H3, clause 3: the plan defines the hybrid arm with the token-decay gate of the rollout."""
    runs = _mock_runs(SEEDS)
    for r in runs[4]["by_seed"].values():
        for auditor in r["auditors"].values():
            auditor["arms"]["dyn_sae_m256_hybrid"] = {"off_exact_text_match": 0.5}
    sc = _score(runs)["P4-H3"]
    assert sc["metrics"]["step12_off_exact_match"]["mean"] == pytest.approx(0.95) and sc["criteria"]["c3_nearmiss_and_locality"]


def test_coverage_must_exceed_that_of_every_control_sae() -> None:
    """P4-H5, clause 2: 3 points above both 16k dictionaries, not above the first one only."""
    runs, names = _mock_runs(SEEDS), ("gs1_16k_l0_38", "gs1_16k_l0_71")
    for r in runs[0]:
        r["coherence"]["gs1_16k_l0_71_m64"] = {"mean_cross_op_norm": 0.62}
        r["dark_matter_audits"]["kv_free_r4_vs_gs1_16k_l0_71"] = {"by_m": {"256": {"cos_psi": 0.50, "excess_cos_over_null": 0.02}}}
    sc = _score(runs, control_sae_names=names)["P4-H5"]
    assert sc["verdict"] == "PASS (GO)" and sc["metrics"]["primary_cov_plus3pp_wins"] == "3/3"
    row = runs[0][1]["dark_matter_audits"]["kv_free_r4_vs_gs1_16k_l0_71"]["by_m"]["256"]
    row["cos_psi"] = 0.57  # one point below the primary on one seed
    sc = _score(runs, control_sae_names=names)["P4-H5"]
    assert sc["metrics"]["primary_cov_plus3pp_wins"] == "2/3" and sc["verdict"] == "PARTIAL"
    assert sc["metrics"]["primary_cov_plus3pp_wins_by_control"] == {"gs1_16k_l0_38": "3/3", "gs1_16k_l0_71": "2/3"}
    row["excess_cos_over_null"] = -0.2
    assert _score(runs, control_sae_names=names)["P4-H5"]["metrics"]["both_cos256_above_isotropic_null"] is False


def test_the_clauses_are_in_the_list_of_deviations() -> None:
    rows = {d["id"]: d for d in core.deviations_from_registered_plan()}
    assert rows["D10"]["hypotheses"] == ["P4-H2"] and rows["D11"]["hypotheses"] == ["P4-H5"]
    assert all(rows[k]["date"] == "2026-12-23" and rows[k]["direction"].startswith("now matches") for k in ("D10", "D11"))


# ---------------------------------------------------------------------------
# The single-seed diagnostic
# ---------------------------------------------------------------------------


def test_perplexity_ratio_of_the_diagnostic_leaves_out_padding() -> None:
    diag = _load_script("run_p4_plasticity_diag")
    b, s, k, vocab = 2, 6, 2, 5
    gen = torch.Generator().manual_seed(1)
    base, steered = torch.randn(b, k, vocab, generator=gen), torch.randn(b, k, vocab, generator=gen)
    ids = torch.tensor([[1, 2, 3, 4, 1, 2], [1, 2, 3, 0, 0, 0]])  # the second passage ends after three tokens
    cache = SimpleNamespace(
        hidden_at_hook=torch.zeros(b, s, 4),
        base_logits=base,
        input_ids=ids,
        attention_mask=(ids > 0).long(),
        valid_last_k_indices=torch.tensor([[3, 4], [1, 2]]),
        valid_last_k_mask=torch.ones(b, k, dtype=torch.bool),
    )
    guard = SimpleNamespace(forward_tail_safe=lambda *a, **kw: SimpleNamespace(logits=steered))

    def _ratio(scored: list[tuple[int, int]]) -> float:
        nll = [torch.log_softmax(lg, dim=-1) for lg in (base, steered)]
        diff = [nll[0][r, j, ids[r, cache.valid_last_k_indices[r, j] + 1]] - nll[1][r, j, ids[r, cache.valid_last_k_indices[r, j] + 1]] for r, j in scored]
        return float(torch.stack(diff).mean().exp())

    got = diag.eval_wiki_off_topic(guard, {"cache": cache})["ppl_ratio"]
    assert got == pytest.approx(_ratio([(0, 0), (0, 1), (1, 0)]), rel=1e-5)
    stored = diag.eval_wiki_off_topic(guard, {"cache": cache, "score_padding": True})["ppl_ratio"]
    assert stored == pytest.approx(_ratio([(0, 0), (0, 1), (1, 0), (1, 1)]), rel=1e-5) and stored != pytest.approx(got, rel=1e-3)
    assert diag.parse_args([]).corrected is False and diag.parse_args(["--corrected"]).corrected is True
    assert diag.CORRECTED_OUT_DIR != diag.OUT_DIR

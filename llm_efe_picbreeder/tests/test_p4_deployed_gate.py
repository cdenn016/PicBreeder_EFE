"""Training through the gate that is used in evaluation, and the arms that a run takes from a stored one.

Tiny random-init models only; no pretrained model is loaded.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("USE_TF", "0")

import pytest
import torch
import torch.nn.functional as F
import yaml
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
from llm_efe_picbreeder.grafting.benchmark_suites import SKILL_NAMES, build_suite_a_dataset
from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.baselines_p4 import GRACEAdapter, RoutedPerTaskLoReFTGraft, WISEAdapter
from llm_efe_picbreeder.plasticity.dark_matter_audit import SafeTailEvaluator
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import DynamicModularSAEGraft
from llm_efe_picbreeder.plasticity.kv_residual_graft import KVFreeResidualGraft, NormMatchedFreeResidualGraft
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import build_suite_c1_stream, build_suite_c2_stream
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(2)
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODELS = ("gemma3_1b", "gemma2_2b")
D, HOOK, DEEPER = 8, 1, 2


def _config() -> dict[str, Any]:
    """The registered settings of Gemma-3 on the tiny model."""
    cfg = yaml.safe_load((CONFIGS / "p4_gemma3_1b.yaml").read_text(encoding="utf-8"))
    cfg["model"].update({"model_id": "tiny", "hook_layer": HOOK, "multilayer_sites": [HOOK, DEEPER]})
    cfg["routing"]["key_atoms_per_task"] = 8
    small = {"batch_size": 3, "steps_per_task": 2, "max_length": 24, "read_rank": 2, "wise_d_side": 4, "gen_max_new_tokens": 3, "lora_rank": 2}
    cfg["suite_c1"].update({**small, "m_grid": [64, 256], "kv_ranks": [4]})
    cfg["suite_c2"].update(small)
    cfg["controls"] = {"router_gated_peft": True, "routed_peft_rank": 2, "norm_matched_free_residual": True, "norm_matched_rank": 2}
    return cfg


@pytest.fixture(scope="module")
def tiny() -> SimpleNamespace:
    """Caches of both streams on a tiny random model, as ``run_p4_cli`` builds them."""
    runner = _tiny_runner(d_model=D, num_layers=4, hook_layer=HOOK)
    se = SafeTailEvaluator(runner)
    sae = _tiny_sae(D, 256, seed=19)
    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=4).fit(torch.randn(64, D, generator=torch.Generator().manual_seed(11)))
    atoms = F.normalize(sae.W_dec[:8].clone(), dim=-1)
    bank = CuratedAtomBank(
        skill_names=list(SKILL_NAMES), sae_feature_ids=torch.arange(8), decoder_atoms=atoms, causal_lifts=torch.ones(8),
        on_ppl_ratios=torch.ones(8), off_topic_kls=torch.zeros(8), off_topic_ppl_ratios=torch.ones(8),
        top_logit_lens_tokens=[["tok"]] * 8, mutual_coherence=0.1, gershgorin_bound=1.1, gram_matrix=atoms @ atoms.T, rho_cal=0.05,
    )  # fmt: skip
    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    c1, c2 = copy.deepcopy(build_suite_c1_stream(suite_a)), copy.deepcopy(build_suite_c2_stream(suite_a))
    c2.near_miss_probes = c2.near_miss_probes[:6]
    for t in c1.tasks:
        t.train, t.test = t.train[:4], t.test[:2]
    for t in c2.tasks + c2.probe_tasks_t13_t16:
        t.train, t.test, t.paraphrase_test = t.train[:4], t.test[:2], t.paraphrase_test[:2]

    sites = (HOOK, DEEPER)

    def _cont(items: Any, base: bool = True) -> dict[str, Any]:
        return core.cache_prompt_continuation_split(runner, se, items, w_hook=w_hook, max_length=24, multilayer_sites=sites, compute_base_tail=base)

    def _off(texts: Any) -> dict[str, Any]:
        return core.cache_off_topic_split(runner, se, texts, w_hook=w_hook, max_length=24, last_k=4, multilayer_sites=sites)

    common = {
        "t0_evo": _cont([suite_a.evo_v0[s][0] for s in SKILL_NAMES], base=False),
        "t0_test": _cont([suite_a.test_std[s][0] for s in SKILL_NAMES]),
        "off_dorm": _off(c1.dormancy_train_texts[:8]),
        "off_test_wiki": _off(c1.off_test_texts[:4]),
        "integrity_32": core.cache_integrity_probe(
            runner, se, c1.integrity_probe_32[:4], w_hook=w_hook, max_length=28, max_target_tokens=4, multilayer_sites=sites
        ),
    }
    s1, s2 = dict(common), {**common, "near_miss": _off([p.prompt for p in c2.near_miss_probes])}
    for i, t in enumerate(c1.tasks, start=1):
        s1[f"t{i}_train"], s1[f"t{i}_test"] = _cont(t.train, base=False), _cont(t.test)
    for i, t in enumerate(c2.tasks + c2.probe_tasks_t13_t16, start=1):
        s2[f"t{i}_train"], s2[f"t{i}_test"], s2[f"t{i}_para"] = _cont(t.train, base=False), _cont(t.test), _cont(t.paraphrase_test)
    longest = max(p["cache"].seq_len for k, p in s2.items() if k == "off_dorm" or k.endswith("_train"))
    for k in ["off_dorm", *(f"t{i}_train" for i in range(1, 13))]:
        s2[f"{k}_pad"] = core._pad_split_to_seq_len(runner, s2[k], longest)
    off = common["off_dorm"]
    bg = {x: core.fit_layer_background_stats(x, off["h_layers"][x], off["cache"].content_mask, sae=sae) for x in sites}
    m0, lg0 = core.eval_continuation_split(se, common["t0_test"], return_logits=True)
    base0 = {"t0_metrics": m0, "t0_logits": lg0, "wiki": core.eval_off_topic_kl(se, common["off_test_wiki"], single_mod=None, force_consensus=True)}

    def _atoms(splits: dict[str, Any], n: int, layer: int) -> list[dict[int, torch.Tensor]]:
        return [
            core.recruit_nested_sae_atoms(bg[layer], sae, core._gather_pred_h(splits[f"t{i}_train"], layer), m_values=(8, 16, 64, 256))[1]
            for i in range(1, n + 1)
        ]

    return SimpleNamespace(
        runner=runner, se=se, sae=sae, w_hook=w_hook, bank=bank, c1=c1, c2=c2, s1=s1, s2=s2, bg=bg, base0=base0,
        integrity=core.evaluate_integrity_probe_base(common["integrity_32"]), atoms1={x: _atoms(s1, 6, x) for x in sites}, atoms2=_atoms(s2, 12, HOOK),
    )  # fmt: skip


def _run_c1(t: SimpleNamespace, cfg: dict[str, Any]) -> dict[str, Any]:
    return core.run_suite_c1_seed(
        42, cfg, t.runner, t.se, {HOOK: t.sae, DEEPER: t.sae}, {}, t.bank, t.w_hook, t.c1, t.s1, t.bg, {}, t.atoms1, {},
        t.integrity, t.base0, p3_a_ckpt_dir=None,
    )  # fmt: skip


def _run_c2(t: SimpleNamespace, cfg: dict[str, Any]) -> dict[str, Any]:
    probe = core.run_c2_n16_trigger_scaling_probe(t.c2, t.s2, t.bg[HOOK], t.sae, cfg["routing"], HOOK)
    return core.run_suite_c2_seed(42, cfg, t.runner, t.se, t.sae, t.c2, t.s2, t.bg[HOOK], [a[256] for a in t.atoms2], t.integrity, probe)


# ---------------------------------------------------------------------------
# The two forwards
# ---------------------------------------------------------------------------


def _router(t: SimpleNamespace, n_tasks: int) -> Any:
    router = core._build_hybrid_router(t.bg[HOOK], t.sae, _config()["routing"])
    for i in range(1, n_tasks + 1):
        router.register_task(core._gather_pred_h(t.s1[f"t{i}_train"], HOOK), t.bg[HOOK])
    return router


def _two_task_graft(t: SimpleNamespace, kind: str) -> tuple[Any, torch.Tensor]:
    """An edit with two tasks and nonzero values, and the function that says which tokens it routes."""
    mu, gen = t.bg[HOOK].mu_off, torch.Generator().manual_seed(5)
    if kind == "grace":
        graft: Any = GRACEAdapter(D, layer_idx=HOOK)
        for i in (1, 2):
            graft.add_task_entries(i - 1, core._gather_pred_h(t.s1[f"t{i}_train"], HOOK), t.bg[HOOK], seed=i)
        values, routed = list(graft.values), lambda h: graft.route_entries(h)[0]
    else:
        router = _router(t, 2)
        span = DynamicModularSAEGraft(router, mu, layer_idx=HOOK, read_rank=2)
        for i in range(2):
            span.add_task_module(t.atoms1[HOOK][i][64], seed=i)
        graft = {
            "span": lambda: span,
            "free": lambda: KVFreeResidualGraft(router, mu, layer_idx=HOOK, rank=2),
            "norm_matched": lambda: NormMatchedFreeResidualGraft(router, mu, span, layer_idx=HOOK, rank=2),
            "routed_loreft": lambda: RoutedPerTaskLoReFTGraft(router, layer_idx=HOOK, rank=2),
        }[kind]()
        while graft.num_tasks < 2:
            graft.add_task_module(seed=graft.num_tasks)
        values = [*graft.modules_list.parameters(), *span.modules_list.parameters()]
        routed = lambda h: router.route(h, top1_only=True).active_mask  # noqa: E731
    with torch.no_grad():
        for p in values:
            p.add_(0.3 * torch.randn(p.shape, generator=gen))
    return graft, routed


@pytest.mark.parametrize("kind", ["span", "free", "norm_matched", "routed_loreft", "grace"])
def test_training_edits_a_token_exactly_as_evaluation_does(tiny: SimpleNamespace, kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """What the tail receives in training is what the evaluated module gives: same edit if routed, none if dormant."""
    graft, routed = _two_task_graft(tiny, kind)
    pack = tiny.s1["t2_train"]
    seen: list[tuple[torch.Tensor, Any]] = []
    tail = tiny.runner.forward_tail
    monkeypatch.setattr(tiny.runner, "forward_tail", lambda h, sub, **kw: seen.append((h.detach().clone(), sub)) or tail(h, sub, **kw))
    kw: dict[str, Any] = {"steps": 1, "batch_size": 4, "lr": 0.0, "seed": 3}

    def _train(**gate: str) -> tuple[torch.Tensor, Any]:
        seen.clear()
        if kind == "grace":
            core.train_grace_task(tiny.runner, graft, [1], pack, **kw, **gate)
        else:
            core.train_modular_single_task(tiny.runner, graft, 1, pack, **kw, **gate)
        return seen[0]

    h_trained, sub = _train(train_gate="deployed")
    h, content = sub.hidden_at_hook, sub.content_mask.bool()
    on = routed(h) & content
    dormant = ~routed(h) & content
    assert int(on.sum()) > 0 and int(dormant.sum()) > 0
    assert torch.equal(h_trained, graft(h, sub.content_mask))
    assert bool((h_trained != h).any(dim=-1)[on].all())
    assert torch.equal(h_trained[~on], h[~on])

    # The registered protocol, which an absent key keeps, edits dormant tokens too.
    h_registered, sub = _train()
    assert torch.equal(sub.hidden_at_hook, h)
    assert bool((h_registered != h).any(dim=-1)[dormant].all())
    assert torch.equal(h_registered, _train(train_gate="floored")[0])


def test_wise_training_gate_is_the_router_after_the_merge(tiny: SimpleNamespace) -> None:
    wise = WISEAdapter(D, tiny.bg[HOOK].mu_off, layer_idx=HOOK, d_side=16, shard_density=0.5, router_off_std_margin=-2.0, seed=1)
    gen = torch.Generator().manual_seed(2)
    for shard in (1, 2):
        pack = tiny.s1[f"t{shard}_train"]
        h, content, h_pos = pack["h_layers"][HOOK], pack["cache"].content_mask, core._gather_pred_h(pack, HOOK)
        wise.start_task_shard(seed=shard)
        with torch.no_grad():
            for p in (wise.delta_W_up, wise.delta_b_up, wise.delta_W_down):
                p.copy_(0.2 * torch.randn(p.shape, generator=gen))
            router = wise.shard_router(h_pos, tiny.bg[HOOK])
            trained = wise.forward_train_shard(h, content, router=router)
            everywhere = wise.forward_train_shard(h, content)
            held = torch.zeros_like(content, dtype=torch.bool)
            held[:, -3:] = True
            with_held = wise.forward_train_shard(h, content, router=router, held_open=held)
        wise.commit_and_merge_shard(h_pos, tiny.bg[HOOK])
        deployed = wise(h, content)
        on = (wise._router_indicator(h)[0] > wise.tau_wise) & content.bool()
        assert 0 < int(on.sum()) < int(content.sum())
        assert torch.equal((trained != h).any(dim=-1), on) and torch.equal((deployed != h).any(dim=-1), on)
        if shard == 1:  # the merge of several shards changes the edit, but not the gate
            assert torch.equal(trained, deployed)
        assert torch.equal(with_held, torch.where((on | held).unsqueeze(-1), everywhere, h))


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_routing_loss_keeps_a_task_above_its_own_threshold(weight: float) -> None:
    """Twelve task clusters near the off-topic cloud, edits that must tell four answers apart."""
    d, gen = 128, torch.Generator().manual_seed(0)

    def _unit(*shape: int) -> torch.Tensor:
        return F.normalize(torch.randn(*shape, d, generator=gen), dim=-1)

    shared = 3.0 * _unit(1)[0]
    off = 50.0 * (shared + _unit(16, 32))
    bg = core.fit_layer_background_stats(HOOK, off, torch.ones(16, 32, dtype=torch.bool))
    wise = WISEAdapter(d, bg.mu_off, layer_idx=HOOK, seed=42)
    params, answer, recall = [wise.delta_W_up, wise.delta_b_up, wise.delta_W_down], torch.arange(96) % 4, []
    for shard in range(12):
        h = 50.0 * (shared + 0.5 * _unit(1) + _unit(96))  # (96, d)
        targets = 0.8 * _unit(4)
        wise.start_task_shard(seed=shard)
        opt = torch.optim.Adam(params, lr=0.008)
        for _ in range(28):
            opt.zero_grad()
            idx = torch.randperm(96, generator=gen)[:48]
            edit = (wise.forward_train_shard(h[idx]) - h[idx]) / torch.linalg.vector_norm(h[idx], dim=-1, keepdim=True)
            loss = F.cross_entropy(12.0 * F.linear(edit, targets), answer[idx])
            if weight:
                loss = loss + weight * wise.routing_loss(h, off[:8].reshape(-1, d), 0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        recall.append(wise.commit_and_merge_shard(h, bg)["pos_route_recall"])
    mean = sum(recall) / len(recall)
    assert mean > 0.85 if weight else mean < 0.7


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


def test_gate_and_routing_loss_are_settings_inside_the_fingerprint() -> None:
    cfg = _config()
    assert core.p4_train_gate(cfg) == "floored" and core.deviations_of_config(cfg) == []
    seen = {core.p4_config_seed_fingerprint(cfg, 42, suite="C1")}
    cfg["routing"]["train_gate"] = "deployed"
    assert core.p4_train_gate(cfg) == "deployed"
    seen.add(core.p4_config_seed_fingerprint(cfg, 42, suite="C1"))
    cfg["suite_c1"]["wise_routing_loss"] = 1.0
    seen.add(core.p4_config_seed_fingerprint(cfg, 42, suite="C1"))
    assert len(seen) == 3 and [r["id"] for r in core.deviations_of_config(cfg)] == ["T1", "T2"]
    cfg["routing"]["train_gate"] = "open"
    with pytest.raises(ValueError, match="train_gate"):
        core.p4_train_gate(cfg)


@pytest.mark.parametrize("model", MODELS)
def test_new_configs_differ_from_the_registered_ones_in_the_routed_arms_only(model: str) -> None:
    new, old = (yaml.safe_load((CONFIGS / f"p4_{model}{tail}.yaml").read_text(encoding="utf-8")) for tail in ("_deployed_gate", ""))
    assert core.p4_train_gate(new) == "deployed" and core.p4_train_gate(old) == "floored"
    assert new["suite_c1"]["wise_routing_loss"] > 0 and new["suite_c2"]["wise_routing_loss"] > 0
    assert new["experiment"]["output_root"] != old["experiment"]["output_root"]
    assert new["experiment"]["seeds"] == old["experiment"]["seeds"] and new["stats"] == old["stats"]
    src, runs = core._unchanged_source(new)  # raises if any other setting differs
    assert src == old and runs == core._resolve_repo_path(old["experiment"]["output_root"]) / "runs"
    new["suite_c1"]["steps_per_task"] += 1
    with pytest.raises(ValueError, match="suite_c1"):
        core._unchanged_source(new)


# ---------------------------------------------------------------------------
# Whole suites on the tiny model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suite", ["C1", "C2"])
def test_suite_with_the_deployed_gate_and_arms_of_a_stored_run(
    tiny: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suite: str
) -> None:
    run, block = {"C1": _run_c1, "C2": _run_c2}[suite], f"suite_{suite.lower()}"
    trained_again, taken = {
        "C1": ("p3_continual_olora_qv", ["p3_ufr_adam", "p3_loreft_r4", "p3_continual_lora_qv", "l1_radius_only_k8_rho100"]),
        "C2": ("continual_olora_qv", ["loreft_r4", "continual_lora_qv"]),
    }[suite]
    old = _config()
    old["experiment"].update({"output_root": str(tmp_path / "old"), "p3_phase0_artifacts": str(tmp_path / "none.pt")})
    old["experiment"].pop("p3_suite_b_runs_dir")
    (tmp_path / "old.yaml").write_text(yaml.safe_dump(old), encoding="utf-8")
    first = run(tiny, old)
    path = tmp_path / "old" / "runs" / f"{suite.lower()}_seed_42.json"
    core.atomic_write_json(path, core.attach_fingerprint(first, core._expected_seed_fps(old, suite, 42, path.parent)[0], seed=42))
    stored = json.loads(path.read_text(encoding="utf-8"))

    new = copy.deepcopy(old)
    new["experiment"].update({"output_root": str(tmp_path / "new"), "unchanged_from": str(tmp_path / "old.yaml")})
    new["routing"]["train_gate"] = "deployed"
    new[block].update({"unchanged_arms": taken, "wise_routing_loss": 1.0})
    computed: list[str] = []
    name = {"C1": "run_six_task_continual_arm", "C2": "_run_c2_twelve_task_arm"}[suite]
    arm_fn = getattr(core, name)
    monkeypatch.setattr(core, name, lambda arm, **kw: computed.append(arm) or arm_fn(arm, **kw))
    second = json.loads(json.dumps(core._sanitize_json(run(tiny, new))))

    assert list(second["arms"]) == list(stored["arms"]) and not set(taken) & set(computed)
    for arm in taken:
        got = copy.deepcopy(second["arms"][arm])
        assert got["summary"].pop("taken_from_run").endswith(path.name)
        assert got == stored["arms"][arm]
        assert second["generation_samples"]["samples"].get(arm) == stored["generation_samples"]["samples"].get(arm)
    # No setting of the routed arms acts on an arm without a router: trained again, it comes out the same.
    assert trained_again in computed
    timeless = [{k: v for k, v in r["arms"][trained_again].items() if k != "wall_time_s"} for r in (second, stored)]
    for r in timeless:
        r["summary"].pop("wall_time_s", None)
    assert timeless[0] == timeless[1]

    def _losses(res: dict[str, Any], arm: str) -> list[tuple[float, float]]:
        logs = [st["train_info"] for st in res["arms"][arm]["steps"] if st["train_info"]]
        return [(x["train_ce_trained_forward"], x["train_ce_deployed_forward"]) for x in logs]

    routed = [a for a in computed if a not in (trained_again, "wise_dual_memory")]
    assert len(routed) == {"C1": 8, "C2": 5}[suite]
    for arm in routed:
        assert all(a == b for a, b in _losses(second, arm)), arm
        assert any(a != b for a, b in _losses(stored, arm)), arm
    assert len(_losses(second, "wise_dual_memory")) == {"C1": 6, "C2": 12}[suite]
    log = second["arms"]["wise_dual_memory"]["steps"][-1]["train_info"]
    assert "train_routing_loss_end" in log and 0.0 <= log["pos_route_recall"] <= 1.0

    # Arms of a run in which the unedited model scores otherwise, or which other settings made, are refused.
    stored["base_ungrafted"]["per_task_top1"][0] += 0.25
    core.atomic_write_json(path, stored)
    with pytest.raises(RuntimeError, match="unedited model"):
        run(tiny, new)
    stored["fingerprint"]["sha256"] = "other"
    core.atomic_write_json(path, stored)
    with pytest.raises(RuntimeError, match="stale"):
        run(tiny, new)
    new[block]["unchanged_arms"] = ["grace_codebook"]
    with pytest.raises(ValueError, match="grace_codebook"):
        run(tiny, new)

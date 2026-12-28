"""Experiment E1 (``docs/reading-rules_2026-12-28_e1.md``): atoms chosen by gradient attribution.

Tiny random-init models and synthetic curves only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from test_p4_equal_gain import CONFIGS, _load_script, _tiny_cfg, _trim, run
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset
from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import recruit_attributed_sae_atoms
from llm_efe_picbreeder.plasticity.trigger_routing import fit_layer_background_stats

PKG_ROOT = Path(__file__).resolve().parents[1]
att = _load_script("analyze_p4_equal_gain_attribution")


def _bg(sae: Any) -> Any:
    gen = torch.Generator().manual_seed(3)
    h = torch.randn(2, 30, sae.d_model, generator=gen)
    return fit_layer_background_stats(1, h, torch.ones(2, 30, dtype=torch.bool), sae=sae)


def test_attributed_atoms_follow_the_gradient_over_the_background_spread() -> None:
    sae = _tiny_sae(8, 32, seed=5)
    bg = _bg(sae)
    decoder = F.normalize(sae.W_dec, dim=-1)
    grad = -3.0 * decoder[7].unsqueeze(0).repeat(4, 1)  # the sign does not matter
    idx, atoms, stats = recruit_attributed_sae_atoms(bg, sae, grad, top_m=4)
    want = (grad @ decoder.T).abs().mean(0) / (bg.off_sae_std + 1.0)
    assert idx.tolist() == torch.topk(want, 4).indices.tolist() and atoms.shape == (4, 8)
    assert torch.allclose(atoms.norm(dim=-1), torch.ones(4)) and torch.equal(atoms, decoder[idx])
    assert stats["m"] == 4 and stats["sigma_max"] >= stats["sigma_min"]
    # Of two equally aligned atoms the one with the larger background spread ranks lower.
    bg2 = copy.deepcopy(bg)
    bg2.off_sae_std = bg2.off_sae_std.clone()
    bg2.off_sae_std[int(idx[0])] += 100.0
    assert int(recruit_attributed_sae_atoms(bg2, sae, grad, top_m=4)[0][0]) != int(idx[0])
    assert recruit_attributed_sae_atoms(bg, sae, grad, top_m=1000)[0].numel() == 32
    with pytest.raises(ValueError):
        recruit_attributed_sae_atoms(bg, sae, torch.zeros(0, 8), top_m=2)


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


def test_task_loss_gradient_matches_finite_differences(bench: Any, suite_a: Any) -> None:
    task = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[0]
    train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
    grad = run.task_loss_gradient(bench.runner, train, batch_size=2)
    cache = train["cache"]
    assert grad.shape == (int(cache.content_mask.sum()), 8) and torch.isfinite(grad).all()
    assert torch.allclose(grad, run.task_loss_gradient(bench.runner, train, batch_size=64), atol=1e-6)

    def loss(h: torch.Tensor) -> float:
        lg = bench.runner.forward_tail(h.to(cache.hidden_at_hook.dtype), cache, position_indices=train["pp"]).logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), train["tgt"].reshape(-1), reduction="none").reshape_as(train["tgt"])
        return float((ce * train["pv"].float()).sum() / train["pv"].float().sum())

    direction = torch.randn_like(cache.hidden_at_hook.float())
    direction = direction * cache.content_mask.unsqueeze(-1)
    direction = direction / direction.norm()
    base_h, eps = cache.hidden_at_hook.float(), 1e-2 * float(cache.hidden_at_hook.float().norm(dim=-1).mean())
    with torch.no_grad():
        numeric = (loss(base_h + eps * direction) - loss(base_h - eps * direction)) / (2 * eps)
    analytic = float((grad * direction[cache.content_mask.bool()]).sum())
    assert numeric == pytest.approx(analytic, rel=0.05, abs=1e-5)


def test_the_attributed_arm_runs_with_the_read_matrix_of_the_span_arm(bench: Any, suite_a: Any, tmp_path: Path) -> None:
    streams = {137: _trim(run.build_streams(suite_a, 137, 42))}
    units = [u for u in run.plan_units(["span64", "span64_attr"], [137], 42, ["c1"]) if u.step <= 2]
    assert [u.suite for u in units] == ["c1"] * 4
    run.run_campaign(bench, streams, units, tmp_path)
    rows = {(u.step, u.arm): json.loads((tmp_path / f"{u.stem}.json").read_text(encoding="utf-8")) for u in units}
    for step in (1, 2):
        assert rows[step, "span64"]["read_init_sha256"] == rows[step, "span64_attr"]["read_init_sha256"]
        assert all(math.isfinite(s["kl_t0"]) and s["kl_t0"] > 0 for s in rows[step, "span64_attr"]["snapshots"])
    basis = lambda arm: torch.load(tmp_path / f"units/seed_137/c1_t01_{arm}.pt", weights_only=True)["write_basis"]  # noqa: E731
    assert basis("span64_attr").shape == (64, 8)
    assert att.atom_overlap(basis("span64"), basis("span64")) == 64
    assert att.rows_agree(rows[1, "span64"], rows[1, "span64"]) == 0.0
    assert att.rows_agree(rows[1, "span64"], rows[1, "span64_attr"]) > 1e-6


def test_the_suite_filter_and_the_added_arm_leave_experiment_3_as_it_was() -> None:
    assert [u.suite for u in run.plan_units(["span64"], [42], 42, ["c2"])] == ["c2"] * 16
    assert att.base.PROTOCOL_ARMS == ("span64", "free_r4", "free_r4_slow", "routed_lora_r4", "routed_loreft_r4")
    assert len([u for u in run.plan_units(att.base.PROTOCOL_ARMS, [42, 137], 42) if u.kind == "train"]) == 138
    assert len([u for u in run.plan_units(["span64_attr"], [42, 137], 42) if u.kind == "train"]) == 44


@pytest.mark.parametrize("model", ["gemma3_1b", "gemma2_2b"])
def test_configs_differ_from_experiment_3_in_the_arm_only(model: str) -> None:
    new = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_attribution_{model}.yaml")
    old = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{model}.yaml")
    att.check_same_settings(new, old)
    run.check_config(new)
    assert new["experiment"]["arms"] == ["span64_attr"] and att.model_of(new) == model == att.model_of(old)
    assert new["experiment"]["output_root"] != old["experiment"]["output_root"]
    # a unit of an old arm has the same identity under both configs, so that stored units can be compared
    unit = run.Unit("train", "c1", 1, 42, "span64")
    assert run.unit_header(new, unit) == run.unit_header(old, unit)
    with pytest.raises(SystemExit):
        att.check_same_settings({**new, "routing": {**new["routing"], "lambda_bg": 0.0}}, old)


def test_primary_ratio_and_its_cases() -> None:
    assert CONFIGS  # the protocol configs that the tiny configuration starts from
    steps = [1, 2, 3]

    def curves(factor: float, n_tasks: int = 16) -> dict[str, dict[Any, Any]]:
        out: dict[str, dict[Any, Any]] = {"free_r4": {}, "span64_attr": {}}
        for m in att.MODELS:
            keys = [(m, 42, "c1", s) for s in range(1, 7)] + [(m, 42, "c2", s) for s in range(1, n_tasks + 1)]
            for i, k in enumerate(keys):
                wobble = 1.0 + 0.01 * (i % 3)
                for arm, scale in (("free_r4", factor * wobble), ("span64_attr", 1.0)):
                    lift = [0.2, 0.4, 0.8]
                    out[arm][k] = {"step": steps, "lift": lift, "kl": [scale * x * x for x in lift], "test": lift, "norm": lift}
        return out

    assert att.primary_ratio(curves(1.0), att.MODELS)["verdict"] == "refuted"
    assert att.primary_ratio(curves(5.0), att.MODELS)["verdict"] == "supported"
    assert att.primary_ratio(curves(2.0), att.MODELS)["verdict"] in {"refuted", "undecided", "supported"}
    few = curves(1.0)
    for arm in few:
        few[arm] = {k: v for k, v in few[arm].items() if k[2] == "c1"}
    out = att.primary_ratio(few, att.MODELS)
    assert out["n_clusters"] == 6 and out["verdict"] == "undecided" and out["too_few_groups"]

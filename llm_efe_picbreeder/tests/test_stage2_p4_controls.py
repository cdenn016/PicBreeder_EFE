"""Stage-2 peer-review controls for Paper 4 (``docs/peer-review_2026-12-09.md`` section 4).

Tiny dimensions, stub/random-init models only (no pretrained model loads, no experiments). Covers:
random-subspace basis, norm-matched free-residual graft, router-gated per-task LoReFT and tail LoRA,
separate forgetting columns, ungrafted base row and lift over base, validation-based selection, edit
persistence windows and the fluency rule, the C3 lr sweep, the empirical dark-matter null, the
deviations record, H3 kill 4, the 10-seed presets, and an end-to-end C1/C3 smoke run with every control on.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import zlib
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
from llm_efe_picbreeder.plasticity import baselines_p4
from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.baselines_p4 import RoutedPerTaskLoReFTGraft, RoutedPerTaskTailLoRA
from llm_efe_picbreeder.plasticity.dark_matter_audit import (
    BLIND_FLUENCY_PASS_RULE,
    SafeTailEvaluator,
    analytic_isotropic_null,
    compute_dark_matter_audit_with_empirical_null,
    same_norm_random_directions,
    split_completion_windows,
)
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import DynamicModularSAEGraft, random_orthonormal_atom_basis
from llm_efe_picbreeder.plasticity.kv_residual_graft import NormMatchedFreeResidualGraft, match_edit_norm
from llm_efe_picbreeder.plasticity.trigger_routing import ShrinkageLDAGate, TokenDecayGate, fit_layer_background_stats
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE

torch.set_num_threads(4)
PKG_ROOT = Path(__file__).resolve().parents[1]
D = 8  # tiny residual width for the unit tests


class _DetTokenizer:
    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [int((zlib.crc32(w.lower().encode("utf-8")) % (self.vocab_size - 4)) + 3) for w in str(text).split()]
        if add_special_tokens:
            return [self.bos_token_id] + toks
        return toks or [3]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(f" w{int(t)}" for t in ids if not (skip_special_tokens and int(t) in (0, 1, 2)))


def _tiny_runner(d_model: int = 8, num_layers: int = 4, hook_layer: int = 1, vocab: int = 64) -> CachedTailRunner:
    torch.manual_seed(7)
    cfg = Gemma3TextConfig(
        vocab_size=vocab,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=d_model // 2,
        max_position_embeddings=64,
        layer_types=["sliding_attention", "full_attention"] * (num_layers // 2),
        sliding_window=16,
    )
    model = Gemma3ForCausalLM(cfg).eval()
    with torch.no_grad():
        model.model.embed_tokens.weight.mul_(15.0)
    return CachedTailRunner(model, _DetTokenizer(vocab), hook_layer=hook_layer, hook_site="resid_post")


def _tiny_sae(d_model: int, d_sae: int, seed: int = 13) -> PureTorchSAE:
    gen = torch.Generator().manual_seed(seed)
    return PureTorchSAE(
        W_enc=torch.randn(d_model, d_sae, generator=gen) * 0.2,
        b_enc=torch.zeros(d_sae),
        W_dec=F.normalize(torch.randn(d_sae, d_model, generator=gen), dim=-1),
        b_dec=torch.zeros(d_model),
        apply_b_dec_to_input=False,
        kind="relu",
    )


def _lda_router(seed: int = 3, scale: float = 1.0) -> tuple[ShrinkageLDAGate, Any, list[torch.Tensor]]:
    """Fitted LDA router on synthetic residuals with two well-separated task clusters."""
    gen = torch.Generator().manual_seed(seed)
    off = scale * torch.randn(1, 40, D, generator=gen)
    bg = fit_layer_background_stats(1, off, torch.ones(1, 40, dtype=torch.bool))
    centers = [torch.zeros(D), torch.zeros(D)]
    centers[0][0], centers[1][1] = 6.0, 6.0
    task_h = [scale * (c + 0.1 * torch.randn(12, D, generator=gen)) for c in centers]
    rtr = ShrinkageLDAGate(bg)
    return rtr, bg, task_h


# ---------------------------------------------------------------------------
# Control 1: random subspace and norm matching
# ---------------------------------------------------------------------------


def test_random_orthonormal_basis_is_orthonormal_and_seed_fixed() -> None:
    q = random_orthonormal_atom_basis(3, D, seed=5)
    assert q.shape == (3, D)
    assert torch.allclose(q @ q.T, torch.eye(3), atol=1e-6)
    assert torch.equal(q, random_orthonormal_atom_basis(3, D, seed=5))
    assert not torch.allclose(q, random_orthonormal_atom_basis(3, D, seed=6))
    with pytest.raises(ValueError):
        random_orthonormal_atom_basis(D + 1, D, seed=0)


def test_match_edit_norm_copies_reference_norm_and_keeps_direction() -> None:
    free = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    ref = torch.tensor([[0.0, 0.0, 10.0], [1.0, 0.0, 0.0]])
    out = match_edit_norm(free, ref, eps=1e-9)
    assert torch.allclose(torch.linalg.vector_norm(out[0]), torch.tensor(10.0), atol=1e-5)
    assert torch.allclose(F.normalize(out[0], dim=0), F.normalize(free[0], dim=0), atol=1e-6)
    assert torch.equal(out[1], torch.zeros(3))  # zero free edit stays zero


def test_norm_matched_graft_matches_sae_arm_norm_and_trains_free_direction_only() -> None:
    rtr_ref, bg, task_h = _lda_router()
    rtr_nm, _, _ = _lda_router()
    atoms = [F.normalize(torch.randn(3, D, generator=torch.Generator().manual_seed(t)), dim=-1) for t in range(2)]
    ref = DynamicModularSAEGraft(rtr_ref, bg.mu_off, layer_idx=1, read_rank=2, rho_cap=1.0)
    nm = NormMatchedFreeResidualGraft(rtr_nm, bg.mu_off, ref, layer_idx=1, rank=2, rho_cap=1.0)
    for t in range(2):
        rtr_ref.register_task(task_h[t], bg)
        ref.add_task_module(atoms[t], seed=t)
        with torch.no_grad():
            ref.modules_list[t].U.normal_(0.0, 1.0)
        rtr_nm.register_task(task_h[t], bg)
        nm.add_task_module(seed=10 + t)
        with torch.no_grad():
            nm.modules_list[t].W_val.normal_(0.0, 1.0)

    h = torch.cat([task_h[0][:3], task_h[1][:3], torch.zeros(2, D)], dim=0).unsqueeze(0)  # (1, 8, D)
    dh_ref = ref.forward_delta(h)
    dh_nm = nm.forward_delta(h)
    n_ref = torch.linalg.vector_norm(dh_ref, dim=-1)
    n_nm = torch.linalg.vector_norm(dh_nm, dim=-1)
    assert bool((n_ref > 0).any())
    assert torch.allclose(n_nm, n_ref, rtol=1e-4, atol=1e-5)
    # Direction differs from the SAE span edit wherever both are active.
    act = n_ref > 0
    cos = (F.normalize(dh_nm[act], dim=-1) * F.normalize(dh_ref[act], dim=-1)).sum(-1).abs()
    assert bool((cos < 0.999).all())
    # Decay view keeps the class and the shared weights.
    dec = nm.with_token_decay(TokenDecayGate(mode="exponential", s0=0, decay_lambda=0.5))
    assert isinstance(dec, NormMatchedFreeResidualGraft) and dec.modules_list is nm.modules_list

    # Training forward: gradient reaches only the active free module; reference stays untouched.
    ref_before = [p.detach().clone() for p in ref.parameters()]
    out = nm.forward_active_task_train(h, None, 1)
    out.float().pow(2).sum().backward()
    assert nm.modules_list[1].W_val.grad is not None and float(nm.modules_list[1].W_val.grad.abs().sum()) > 0.0
    assert all(p.grad is None for p in ref.parameters())
    assert all(torch.equal(a, b.detach()) for a, b in zip(ref_before, ref.parameters()))
    assert all(not p.requires_grad for p in nm.modules_list[0].parameters())


# ---------------------------------------------------------------------------
# Control 2: router-gated per-task PEFT
# ---------------------------------------------------------------------------


def test_routed_loreft_is_dormant_off_trigger_and_freezes_prior_tasks() -> None:
    rtr, bg, task_h = _lda_router()
    g = RoutedPerTaskLoReFTGraft(rtr, layer_idx=1, rank=2, rho_cap=1.0)
    for t in range(2):
        rtr.register_task(task_h[t], bg)
        mod = g.add_task_module(seed=t)
        with torch.no_grad():
            mod.W.add_(0.5 * torch.randn(mod.W.shape, generator=torch.Generator().manual_seed(t)))
    assert all(not p.requires_grad for p in g.modules_list[0].parameters())
    assert all(p.requires_grad for p in g.modules_list[1].parameters())
    h = torch.cat([task_h[0][:2], task_h[1][:2], torch.zeros(2, D)], dim=0).unsqueeze(0)
    dh = g.forward_delta(h)
    idx = rtr.route(h, top1_only=True)
    active = idx.active_mask[0]
    assert bool(active[:4].any())
    assert torch.equal(dh[0][~active], torch.zeros_like(dh[0][~active]))  # bitwise dormant
    hn = torch.linalg.vector_norm(h, dim=-1)
    assert bool((torch.linalg.vector_norm(dh, dim=-1) <= hn * 1.0 + 1e-5).all())  # same radial cap as SAE graft


@pytest.mark.parametrize("scale", [1.0, 5_000.0])
def test_routed_loreft_edit_is_measured_against_the_residual_norm(scale: float) -> None:
    r"""An edit of 2% of $\|h\|$ passes the cap at 2%, whatever the size of the residual, in training and in use."""
    rtr, bg, task_h = _lda_router(scale=scale)
    g = RoutedPerTaskLoReFTGraft(rtr, layer_idx=1, rank=2, rho_cap=1.0)
    rtr.register_task(task_h[0], bg)
    mod = g.add_task_module(seed=0)
    h = task_h[0][:4].unsqueeze(0)
    raw = lambda: baselines_p4._loreft_delta(mod, h.float())  # noqa: E731
    with torch.no_grad():
        mod.W.add_(torch.randn(mod.W.shape, generator=torch.Generator().manual_seed(3)))
        hn = torch.linalg.vector_norm(h, dim=-1, keepdim=True)
        size = float((torch.linalg.vector_norm(raw(), dim=-1, keepdim=True) / hn).max())
        mod.W.copy_(mod.get_orthonormal_R() + (mod.W - mod.get_orthonormal_R()) * (0.02 / size))  # largest edit 2% of the norm
        relative = torch.linalg.vector_norm(raw(), dim=-1) / hn.squeeze(-1)
        trained = torch.linalg.vector_norm(g.forward_active_task_train(h, None, 0, min_train_gate=1.0) - h, dim=-1) / hn.squeeze(-1)
        used = torch.linalg.vector_norm(g.forward_delta(h), dim=-1) / hn.squeeze(-1)
    assert float(relative.max()) == pytest.approx(0.02, rel=1e-3)
    assert torch.allclose(trained, relative, rtol=0.02, atol=1e-5)
    assert float(used.max()) <= 0.021


def test_random_subspace_is_a_new_draw_for_every_task_and_training_seed() -> None:
    ctl = core.p4_controls({})
    draw = lambda c, s, t: random_orthonormal_atom_basis(3, D, seed=core.random_subspace_draw_seed(c, training_seed=s, task_index=t))  # noqa: E731
    assert torch.equal(draw(ctl, 42, 0), draw(ctl, 42, 0))
    assert not torch.allclose(draw(ctl, 42, 0), draw(ctl, 137, 0))
    assert not torch.allclose(draw(ctl, 42, 0), draw(ctl, 42, 1))
    fixed = core.p4_controls({"controls": {"random_subspace_redraw_per_seed": False}})
    assert torch.equal(draw(fixed, 42, 0), draw(fixed, 137, 0))


def test_routed_tail_lora_gates_per_token_trains_active_task_and_restores_weights() -> None:
    runner = _tiny_runner()
    w_before = [p.detach().clone() for p in runner.model.parameters()]
    rtr, bg, task_h = _lda_router()
    with RoutedPerTaskTailLoRA(rtr, runner, layer_idx=1, rank=2, alpha=4.0) as rl:
        assert rl._attached and len(rl._shapes) > 0
        for t in range(2):
            rtr.register_task(task_h[t], bg)
            rl.add_task_module(seed=t)
        assert all(not p.requires_grad for p in rl.modules_list[0].parameters())
        with torch.no_grad():
            for b in rl.modules_list[1].B:
                b.normal_(0.0, 0.5)
        blk = runner.tail_layers[0]
        q = blk.self_attn.q_proj
        x = torch.randn(1, 4, int(q.in_features))
        base = q.base_layer(x)
        # Dormant context: no task routed -> base output exactly.
        rl._ctx = (torch.full((1, 4), -1, dtype=torch.long), torch.zeros(1, 4))
        assert torch.equal(q(x), base)
        # Task 1 routed on token 2 only: only that token changes.
        idx = torch.full((1, 4), -1, dtype=torch.long)
        idx[0, 2] = 1
        gate = torch.zeros(1, 4)
        gate[0, 2] = 1.0
        rl._ctx = (idx, gate)
        y = q(x)
        diff = (y - base).detach().abs().sum(-1)[0]
        assert float(diff[2]) > 0.0 and float(diff[[0, 1, 3]].sum()) == 0.0
        # Context shape mismatch fails loudly rather than applying a stale gate.
        with pytest.raises(RuntimeError):
            q(torch.randn(1, 5, int(q.in_features)))
        # Hook-layer call stores the routed context and returns h unchanged.
        h = task_h[1][:3].unsqueeze(0)
        assert torch.equal(rl(h, torch.ones(1, 3, dtype=torch.bool)), h)
        assert rl._ctx is not None and bool((rl._ctx[0] == 1).any())
        # Training path: gradient only into the active task's factors.
        rl.forward_active_task_train(h, None, 1)
        q(torch.randn(1, 3, int(q.in_features))).pow(2).sum().backward()
        assert any(a.grad is not None and float(a.grad.abs().sum()) > 0 for a in rl.modules_list[1].A)
        assert all(a.grad is None for a in rl.modules_list[0].A)
    for p_now, p_ref in zip(runner.model.parameters(), w_before):
        assert torch.equal(p_now.detach(), p_ref)
    assert not isinstance(runner.tail_layers[0].self_attn.q_proj, type(q))


# ---------------------------------------------------------------------------
# Controls 6 and 8: persistence windows, fluency rule, empirical null
# ---------------------------------------------------------------------------


def test_split_completion_windows_and_fluency_rule_is_defined() -> None:
    ids = list(range(10))
    assert split_completion_windows(ids, [0, 4, 8, 12]) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    with pytest.raises(ValueError):
        split_completion_windows(ids, [0, 4, 4])
    assert BLIND_FLUENCY_PASS_RULE["nll_range"] == [1.0, 6.5]
    assert BLIND_FLUENCY_PASS_RULE["rep3_max"] == 0.15
    json.dumps(BLIND_FLUENCY_PASS_RULE)


def test_empirical_dark_matter_null_matches_analytic_null_and_keeps_norms() -> None:
    gen = torch.Generator().manual_seed(1)
    dh = torch.randn(64, D, generator=gen) * torch.linspace(0.1, 3.0, 64).unsqueeze(-1)
    rnd = same_norm_random_directions(dh, seed=3)
    assert torch.allclose(torch.linalg.vector_norm(rnd, dim=-1), torch.linalg.vector_norm(dh, dim=-1), rtol=1e-5)
    sae = _tiny_sae(D, 16)
    atoms = [{2: F.normalize(sae.W_dec[:2].clone(), dim=-1)}]
    # Observed edit lies inside the 2-atom span -> large excess over the empirical null.
    dh_in = (torch.randn(64, 2, generator=gen) @ atoms[0][2])
    h = torch.randn(64, D, generator=gen) * 3.0
    out = compute_dark_matter_audit_with_empirical_null(sae, atoms, [h], [dh_in], m_values=(2,), null_seed=4)
    nul = out["empirical_random_direction_null"]["by_m"]["2"]
    null_cos, null_sin2 = analytic_isotropic_null(2, D)
    assert abs(nul["sin2_psi"] - null_sin2) < 0.1
    assert out["by_m"]["2"]["sin2_psi"] < 1e-6
    assert out["excess_over_empirical_null"]["by_m"]["2"]["sin2_psi"] < -0.5
    assert "engels_dm_ratio_factor" in out["excess_over_empirical_null"]


# ---------------------------------------------------------------------------
# Controls 3, 4, 5, 7, 9: aggregation, scoring and records
# ---------------------------------------------------------------------------


def _summ(**kw: float) -> dict[str, Any]:
    return {"summary": dict(kw)}


def test_validation_selection_uses_validation_not_test_and_reports_registered_arm() -> None:
    runs = []
    for val64, test64 in ((0.50, 0.10), (0.48, 0.10)):
        runs.append(
            {
                "arms": {
                    "dyn_sae_m16": _summ(val_final_avg_top1_t1_t6=0.30, final_avg_top1_t1_t6=0.90),
                    "dyn_sae_m64": _summ(val_final_avg_top1_t1_t6=val64, final_avg_top1_t1_t6=test64),
                    "dyn_sae_m256": _summ(val_final_avg_top1_t1_t6=0.40, final_avg_top1_t1_t6=0.80),
                }
            }
        )
    sel = core.validation_select(runs, ["dyn_sae_m16", "dyn_sae_m64", "dyn_sae_m256"], report_keys=("final_avg_top1_t1_t6",))
    assert sel["available"] and sel["selected_per_seed"] == ["dyn_sae_m64", "dyn_sae_m64"]
    assert sel["selected_test_metrics"]["final_avg_top1_t1_t6"]["mean"] == pytest.approx(0.10)
    del runs[0]["arms"]["dyn_sae_m64"]["summary"]["val_final_avg_top1_t1_t6"]
    assert core.validation_select(runs, ["dyn_sae_m16", "dyn_sae_m64"], report_keys=())["available"] is False


def test_base_row_lift_and_separate_forgetting_columns_in_report(tmp_path: Path) -> None:
    runs = [
        {
            "base_ungrafted": {"avg_top1": 0.20},
            "arms": {
                "armA": _summ(final_avg_top1_t1_t6=0.30 + 0.01 * i, final_forget_kl_t0_t5=0.02, t0_final_forget_kl=0.10, final_forget_kl_t1_t5=0.001),
            },
        }
        for i in range(3)
    ]
    agg = core._agg_arm_metrics(runs, ["armA"], ("final_avg_top1_t1_t6", "final_forget_kl_t0", "final_forget_kl_t1_t5", "final_forget_kl_t0_t5"))
    assert agg["armA"]["final_forget_kl_t0"]["mean"] == pytest.approx(0.10)  # legacy alias
    base, lifts = core._suite_base_and_lift(runs, ["armA"], ("final_avg_top1_t1_t6",))
    assert base is not None and lifts["armA"]["final_avg_top1_t1_t6"]["mean_lift"] == pytest.approx(0.11)
    assert lifts["armA"]["final_avg_top1_t1_t6"]["seeds_above_base"] == 3
    summary = {
        "model_id": "tiny",
        "timestamp_utc": "2026-12-09T00:00:00Z",
        "seeds": [1, 2, 3],
        "zero_leakage": {"total_overlap": 0},
        "hypotheses": {},
        "deviations_from_registered_plan": core.deviations_from_registered_plan(),
        "suite_c1": {"arms": agg, "base_ungrafted": base, "lift_over_base": lifts},
    }
    md = tmp_path / "r.md"
    core._write_markdown_report(summary, md)
    txt = md.read_text(encoding="utf-8")
    assert "| base_ungrafted |" in txt and "FgtKL T0 |" in txt and "FgtKL T1-T5" in txt and "(combined)" in txt
    assert "+0.1100 (3/3)" in txt and "Deviations from the registered plan" in txt
    assert "—" not in txt


def test_deviations_record_lists_every_reviewed_item() -> None:
    devs = core.deviations_from_registered_plan()
    items = " ".join(d["item"] for d in devs)
    for needle in ("backward-transfer", "c1 CurT1 tolerance", "c1 null clause", "4-token parity", "W2 gradient overlap", "kill scope", "kill 4"):
        assert needle in items
    assert all({"id", "hypotheses", "registered", "scorer", "direction", "post_hoc"} <= set(d) for d in devs)
    json.dumps(devs)


def _mock_runs(seeds: list[int]) -> tuple[Any, ...]:
    path = PKG_ROOT / "tests" / "test_audit_p3_p4_regressions.py"
    spec = importlib.util.spec_from_file_location("_p4_reg_mocks", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._make_mock_p4_runs(seeds)


def test_h3_kill4_fires_only_when_sae_soft_matches_hybrid_at_equal_recall() -> None:
    seeds = [42, 137, 256]
    c1_r, c2_r, c3_r, c1_b, c2_b = _mock_runs(seeds)
    sc = core.score_pre_registered_hypotheses(seeds, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=50)
    assert sc["P4-H3"]["metrics"]["kill4"]["evaluable"] is False and sc["P4-H3"]["verdict"] == "PASS (GO)"
    # SAE-soft has 2x collision of hybrid at equal recall -> kill 4 does not fire.
    for r in c2_r:
        r["arms"]["pure_sae_soft_key"]["summary"]["para_route_recall"] = 0.88
    sc = core.score_pre_registered_hypotheses(seeds, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=50)
    assert sc["P4-H3"]["criteria"]["kill4_sae_soft_matches_hybrid_on_pairs"] is False
    # Collision within 2 pp at equal recall -> kill 4 fires and H3 fails.
    for r in c2_r:
        r["arms"]["pure_sae_soft_key"]["summary"]["para_pair_collision"] = 0.05
    sc = core.score_pre_registered_hypotheses(seeds, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=50)
    assert sc["P4-H3"]["criteria"]["kill4_sae_soft_matches_hybrid_on_pairs"] is True
    assert sc["P4-H3"]["verdict"] == "FAIL (NO-GO)"
    # Same collision but much lower SAE-soft recall -> not "equal recall", no kill.
    for r in c2_r:
        r["arms"]["pure_sae_soft_key"]["summary"]["para_route_recall"] = 0.50
    sc = core.score_pre_registered_hypotheses(seeds, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=50)
    assert sc["P4-H3"]["criteria"]["kill4_sae_soft_matches_hybrid_on_pairs"] is False
    # Every dark-matter cos/sin2 in H2 has its analytic null beside it.
    m = sc["P4-H2"]["metrics"]
    assert m["kv_cos_null_256_analytic"] is None or "mean" in m["kv_cos_null_256_analytic"]
    json.dumps(sc, allow_nan=False)


def test_c3_lr_sweep_summary_pairs_matched_plasticity() -> None:
    def arm(topo: str, opt: str, lr: float, cur: float, fkl: float) -> dict[str, Any]:
        return _summ(
            topology=topo,
            optimizer=opt,
            lr=lr,
            bridge_frac=0.0,
            avg_current_top1_t1_t6=cur,
            final_forget_kl_t0_t5=fkl,
            final_forget_kl_t0=fkl,
            final_forget_kl_t1_t5=fkl / 2,
        )

    runs = []
    for s in range(3):
        e = 0.001 * s
        runs.append(
            {
                "arms": {
                    "shared_ufr_adam": arm("ufr", "adam", 0.015, 0.40 + e, 0.30),
                    "shared_ufr_adam_lr0p005": arm("ufr", "adam", 0.005, 0.30 + e, 0.10),
                    "shared_ufr_momsgd": arm("ufr", "sgd", 0.08, 0.31 + e, 0.05 + e),
                }
            }
        )
    out = core.summarize_c3_lr_sweep(runs)
    assert [p["lr"] for p in out["points"]["ufr"]["adam"]] == [0.005, 0.015]
    mp = out["matched_plasticity_adam_vs_sgd"]["ufr"]
    assert mp["adam_arm"] == "shared_ufr_adam_lr0p005" and mp["sgd_arm"] == "shared_ufr_momsgd"
    assert mp["forgetting_sgd_vs_adam"]["final_forget_kl_t0_t5"]["a_wins"] == 3
    assert core._lr_tag(0.015) == "lr0p015"


def test_controls_off_by_default_cli_flag_and_ten_seed_presets() -> None:
    assert core.p4_controls({})["router_gated_peft"] is False
    assert core.p4_controls({})["random_subspace_m"] == []
    on = core.enable_all_controls({"controls": {"random_subspace_m": [64]}})
    assert on["controls"]["random_subspace_m"] == [64] and on["controls"]["router_gated_peft"] is True
    ap = core.build_p4_arg_parser("x.yaml", "d")
    assert ap.parse_args(["--controls"]).controls is True and ap.parse_args([]).controls is False
    for m in ("gemma3_1b", "gemma2_2b"):
        with open(PKG_ROOT / "configs" / f"p4_{m}.yaml", encoding="utf-8") as f:
            base = yaml.safe_load(f)
        with open(PKG_ROOT / "configs" / f"p4_{m}_10seed.yaml", encoding="utf-8") as f:
            ten = yaml.safe_load(f)
        assert len(ten["experiment"]["seeds"]) == 10 and len(set(ten["experiment"]["seeds"])) == 10
        assert ten["experiment"]["seeds"][:5] == base["experiment"]["seeds"]
        assert ten["experiment"]["output_root"] != base["experiment"]["output_root"]
        five, more = base["experiment"]["p3_suite_b_runs_dir"], ten["experiment"]["p3_suite_b_runs_dir"]
        assert more == five.replace("/runs", "_10seed/runs") != five
        b2, t2 = copy.deepcopy(base), copy.deepcopy(ten)
        for c in (b2, t2):
            for k in ("name", "seeds", "output_root", "p3_suite_b_runs_dir"):
                c["experiment"].pop(k)
        assert b2 == t2 and "controls" not in ten


# ---------------------------------------------------------------------------
# End-to-end smoke: C1 and C3 with every control on (tiny Gemma-3, steps=1)
# ---------------------------------------------------------------------------


def test_c1_c3_end_to_end_with_all_controls(tmp_path: Path) -> None:
    from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
    from llm_efe_picbreeder.grafting.benchmark_suites import SKILL_NAMES, build_suite_a_dataset
    from llm_efe_picbreeder.plasticity.dynamic_sae_graft import recruit_nested_sae_atoms
    from llm_efe_picbreeder.plasticity.stress_tasks_p4 import build_suite_c1_stream, build_suite_c3_stream
    from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

    runner = _tiny_runner(d_model=8, num_layers=4, hook_layer=1)
    safe_eval = SafeTailEvaluator(runner)
    sae = _tiny_sae(8, 256, seed=19)
    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=4).fit(torch.randn(64, 8, generator=torch.Generator().manual_seed(11)))
    atoms_8 = F.normalize(sae.W_dec[:8].clone(), p=2, dim=-1)
    atom_bank = CuratedAtomBank(
        skill_names=list(SKILL_NAMES),
        sae_feature_ids=torch.arange(8, dtype=torch.long),
        decoder_atoms=atoms_8,
        causal_lifts=torch.ones(8),
        on_ppl_ratios=torch.ones(8),
        off_topic_kls=torch.zeros(8),
        off_topic_ppl_ratios=torch.ones(8),
        top_logit_lens_tokens=[["tok"]] * 8,
        mutual_coherence=0.1,
        gershgorin_bound=1.1,
        gram_matrix=atoms_8 @ atoms_8.T,
        rho_cal=0.05,
    )
    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=64, use_wikitext=False)
    c1 = copy.deepcopy(build_suite_c1_stream(suite_a))
    for t in c1.tasks:
        t.train, t.test, t.val = t.train[:3], t.test[:3], t.val[:2]
    c1.dormancy_train_texts = c1.dormancy_train_texts[:6]
    c1.off_test_texts = c1.off_test_texts[:4]
    c1.integrity_probe_32 = c1.integrity_probe_32[:4]
    c3 = copy.deepcopy(build_suite_c3_stream(suite_a))
    c3.tasks, c3.dormancy_train_texts, c3.off_test_texts = c1.tasks, c1.dormancy_train_texts, c1.off_test_texts
    c3.integrity_probe_32 = c1.integrity_probe_32

    t0_evo = [suite_a.evo_v0[s][0] for s in SKILL_NAMES]
    t0_test = [suite_a.test_std[s][0] for s in SKILL_NAMES]
    cps = core.cache_prompt_continuation_split
    splits: dict[str, Any] = {
        "t0_evo": cps(runner, safe_eval, t0_evo, w_hook=w_hook, max_length=24, compute_base_tail=False, tag="t0e"),
        "t0_test": cps(runner, safe_eval, t0_test, w_hook=w_hook, max_length=24, compute_base_tail=True, tag="t0t"),
        "off_dorm": core.cache_off_topic_split(runner, safe_eval, c1.dormancy_train_texts, w_hook=w_hook, max_length=24, last_k=4, tag="od"),
        "off_test_wiki": core.cache_off_topic_split(runner, safe_eval, c1.off_test_texts, w_hook=w_hook, max_length=24, last_k=4, tag="ow"),
        "integrity_32": core.cache_integrity_probe(runner, safe_eval, c1.integrity_probe_32, w_hook=w_hook, max_length=28, max_target_tokens=4),
    }
    for i_t, task in enumerate(c1.tasks, start=1):
        splits[f"t{i_t}_train"] = cps(runner, safe_eval, task.train, w_hook=w_hook, max_length=24, compute_base_tail=False, tag=f"tr{i_t}")
        splits[f"t{i_t}_test"] = cps(runner, safe_eval, task.test, w_hook=w_hook, max_length=24, compute_base_tail=True, tag=f"te{i_t}")
        splits[f"t{i_t}_val"] = cps(runner, safe_eval, task.val, w_hook=w_hook, max_length=24, compute_base_tail=True, tag=f"va{i_t}")

    bg1 = fit_layer_background_stats(1, splits["off_dorm"]["h_layers"][1], splits["off_dorm"]["cache"].content_mask, sae=sae)
    base_integrity = core.evaluate_integrity_probe_base(splits["integrity_32"])
    m0, lg0 = core.eval_continuation_split(safe_eval, splits["t0_test"], single_mod=None, tag="b0", return_logits=True)
    wk0 = core.eval_off_topic_kl(safe_eval, splits["off_test_wiki"], single_mod=None, tag="bw")
    assert lg0 is not None
    base_step0 = {"t0_metrics": m0, "t0_logits": lg0.detach().clone(), "wiki": wk0}
    recruited = []
    for i_t in range(1, 7):
        _, atoms_by_m, _ = recruit_nested_sae_atoms(bg1, sae, core._gather_pred_h(splits[f"t{i_t}_train"], 1), m_values=(8, 16, 64, 256))
        recruited.append(atoms_by_m)

    rcfg = {
        "shrinkage": 1.0, "sae_weight": 0.35, "key_atoms_per_task": 8, "lambda_bg": 2.0, "std_margin": 0.60,
        "pos_blend": 0.25, "beta_soft": 2.0, "t0_anchor_gamma": 0.85, "use_union_bound": False, "alpha_fp": 0.01,
        "grace_tight_quantile": 0.15, "grace_loose_std_margin": 0.60,
    }  # fmt: skip
    cfg: dict[str, Any] = {
        "model": {"hook_layer": 1, "multilayer_sites": [1]},
        "routing": rcfg,
        "token_decay": {"mode": "exponential", "s0": 3, "decay_lambda": 0.5, "min_alpha_cutoff": 0.0},
        "suite_c1": {
            "batch_size": 3, "steps_per_task": 1, "max_length": 24, "rho_cap": 1.0, "read_rank": 2,
            "m_grid": [16, 64, 256], "kv_ranks": [4], "lr_modular": 0.01, "lr_grace": 0.01, "lr_wise": 0.01,
            "wise_d_side": 4, "wise_shard_density": 0.5, "wise_merge_mode": "ties", "gen_max_new_tokens": 6,
            "gen_batch_size": 8, "lora_rank": 2, "lora_alpha": 4.0, "lr_loreft": 0.005, "lr_lora": 0.005,
            "lambda_off_kl": 1.0, "lambda_olora_orth": 0.5,
        },
        "suite_c3": {
            "batch_size": 3, "steps_per_task": 1, "n_tasks": 6, "in_per_task": 2, "hid_per_task": 2,
            "atoms_per_task": 64, "rho_cap": 1.0, "tau_gate": 0.15, "delta_dz": 0.05, "tau_margin": 0.10,
            "leaky_ste_eps": 0.05, "input_scale": 4.0, "bridge_frac_ablation": 0.05, "lr_adam": 0.01,
            "lr_sgd": 0.05, "sgd_momentum": 0.9, "lambda_dorm": 1.0,
        },
        "controls": {
            "random_subspace_m": [4], "norm_matched_free_residual": True, "norm_matched_rank": 2,
            "router_gated_peft": True, "routed_peft_rank": 2, "routed_lora_alpha": 4.0,
            "validation_selection": True, "token_decay_persistence": True,
            "c3_lr_sweep": {"adam": [0.01, 0.02]}, "dark_matter_empirical_null": True,
        },
    }  # fmt: skip
    w_before = [p.detach().clone() for p in runner.model.parameters()]
    res_c1 = core.run_suite_c1_seed(
        42, cfg, runner, safe_eval, {1: sae}, {}, atom_bank, w_hook, c1, splits, {1: bg1}, {}, {1: recruited}, {},
        base_integrity, base_step0, p3_a_ckpt_dir=None,
    )  # fmt: skip
    for p_now, p_ref in zip(runner.model.parameters(), w_before):
        assert torch.equal(p_now.detach(), p_ref)

    arms = res_c1["arms"]
    for new_arm in ("dyn_randsub_m4", "kv_free_r2_normmatched_m256", "routed_loreft_r2", "routed_lora_r2"):
        assert new_arm in arms and len(arms[new_arm]["steps"]) == 7
        assert new_arm in res_c1["generation_samples"]["samples"]
    for a in ("dyn_sae_m256", "dyn_randsub_m4", "routed_lora_r2", "p3_continual_lora_qv"):
        s = arms[a]["summary"]
        assert {"final_forget_kl_t0", "final_forget_kl_t1_t5", "final_forget_kl_t0_t5"} <= set(s)
        assert s["final_forget_kl_t0"] == pytest.approx(arms[a]["kl_matrix"][6][0])
        assert math.isfinite(s["val_final_avg_top1_t1_t6"])
    # Existing arms still present and unchanged in name.
    for a in ("dyn_sae_m16", "dyn_sae_m64", "dyn_sae_m256", "kv_free_r4_l1", "dyn_sae_m256_decay", "grace_codebook"):
        assert a in arms
    assert "empirical_random_direction_null" in res_c1["dark_matter_audits"]["kv_free_r4_l1"]
    assert "dyn_randsub_m4" in res_c1["dark_matter_audits"]
    base_row = res_c1["base_ungrafted"]
    assert len(base_row["per_task_top1"]) == 6 and 0.0 <= base_row["avg_top1"] <= 1.0
    pw = res_c1["generation_samples"]["persistence_windows"]
    assert pw["edges"][0] == 0 and pw["edges"][1] == 4 and pw["edges"][-1] == 6
    assert set(pw["arms"]) == set(res_c1["generation_samples"]["samples"])
    assert len(pw["arms"]["kv_free_r4_decay"][0]) == len(pw["edges"]) - 1

    sel = core.validation_select([res_c1], ["dyn_sae_m16", "dyn_sae_m64", "dyn_sae_m256"], report_keys=("final_avg_top1_t1_t6",))
    assert sel["available"] and sel["selected_per_seed"][0] in ("dyn_sae_m16", "dyn_sae_m64", "dyn_sae_m256")
    dm = core.summarize_dark_matter_with_nulls([res_c1])
    row = dm["kv_free_r4_l1"]["by_m"]["256"]
    assert {"cos_psi", "null_cos", "excess_cos_over_null", "empirical_null_sin2_psi", "excess_sin2_psi_over_empirical_null"} <= set(row)
    core.atomic_write_json(tmp_path / "c1_seed_42.json", res_c1)

    res_c3 = core.run_suite_c3_seed(42, cfg, runner, safe_eval, c3, splits, bg1, recruited, base_integrity, base_step0, c1_runs_dir=tmp_path)
    for topo in ("ufr", "randsparse", "dense"):
        a = f"shared_{topo}_adam_lr0p02"
        assert a in res_c3["arms"] and res_c3["arms"][a]["summary"]["lr"] == pytest.approx(0.02)
    assert "shared_ufr_adam_lr0p01" not in res_c3["arms"]  # registered lr is the registered arm
    sweep = core.summarize_c3_lr_sweep([res_c3])
    assert [p["lr"] for p in sweep["points"]["ufr"]["adam"]] == [pytest.approx(0.01), pytest.approx(0.02)]
    assert "ufr" in sweep["matched_plasticity_adam_vs_sgd"]
    assert "base_ungrafted" in res_c3

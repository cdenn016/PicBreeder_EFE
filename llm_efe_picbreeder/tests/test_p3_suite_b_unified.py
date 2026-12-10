"""Tests for the shared Paper 3 Suite B protocol (stage 2 decisions 9 to 12) on stub models and tiny tensors."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from llm_efe_picbreeder.grafting import SAESpanResidualGraft
from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str) -> ModuleType:
    mod_name = f"_p3b_unified_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    torch.set_num_threads(4)
    return mod


# ---------------------------------------------------------------------------
# Toy graft, cache and runner
# ---------------------------------------------------------------------------

D_MODEL, R_IN, K, VOCAB = 6, 4, 3, 5


def _toy_graft(scale: float = 0.01, seed: int = 0) -> SAESpanResidualGraft:
    g = torch.Generator().manual_seed(seed)
    router = nn.Linear(R_IN, K)
    with torch.no_grad():
        router.weight.copy_(torch.randn(K, R_IN, generator=g) * scale)
        router.bias.zero_()
    atoms = torch.randn(K, D_MODEL, generator=g)
    return SAESpanResidualGraft(
        router,
        atoms,
        mu_ref=torch.zeros(D_MODEL),
        w_white=torch.randn(R_IN, D_MODEL, generator=g),
        gamma_tilde=0.15,
        tau_gate=0.15,
        delta_dz=0.05,
        rho=0.15,
    )


class _Cache:
    def __init__(self, b: int = 6, s: int = 4, seed: int = 1) -> None:
        g = torch.Generator().manual_seed(seed)
        self.hidden_at_hook = torch.randn(b, s, D_MODEL, generator=g)
        self.content_mask = torch.ones(b, s, dtype=torch.bool)
        self.content_mask[:, 0] = False
        self.h_norm = self.hidden_at_hook.norm(dim=-1, keepdim=True)
        self.batch_size = b

    def slice_batch(self, idx: Any) -> "_Cache":
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        c = _Cache.__new__(_Cache)
        c.hidden_at_hook = self.hidden_at_hook.index_select(0, idx_t)
        c.content_mask = self.content_mask.index_select(0, idx_t)
        c.h_norm = self.h_norm.index_select(0, idx_t)
        c.batch_size = int(idx_t.numel())
        return c


class _Runner:
    def __init__(self, softcap: float | None = None) -> None:
        g = torch.Generator().manual_seed(3)
        self.w = torch.randn(VOCAB, D_MODEL, generator=g)
        self.final_logit_softcapping = softcap

    def forward_tail(self, h: torch.Tensor, sub: Any, *, position_indices: torch.Tensor | None = None, **_: Any) -> Any:
        idx = position_indices.unsqueeze(-1).expand(-1, -1, h.shape[-1])
        hh = torch.gather(h.float(), 1, idx)  # (B, k, d)
        return SimpleNamespace(logits=hh @ self.w.T)


def _pack(cache: _Cache, *, g2_keys: bool) -> dict[str, Any]:
    b, s = cache.batch_size, cache.hidden_at_hook.shape[1]
    pp = torch.tensor([[s - 2, s - 1]] * b)
    tgt = torch.arange(b * 2).reshape(b, 2) % VOCAB
    pv = torch.ones(b, 2, dtype=torch.bool)
    if g2_keys:
        return {"cache": cache, "pred_pos": pp, "pred_valid": pv, "target_ids": tgt, "u_coords": None}
    return {"cache": cache, "pp": pp, "pv": pv, "tgt": tgt, "u": None}


# ---------------------------------------------------------------------------
# Dormancy margins
# ---------------------------------------------------------------------------


def test_per_channel_margin_has_zero_loss_and_gradient_at_init() -> None:
    graft = _toy_graft(scale=0.01)
    off = _Cache(seed=5)
    f0 = graft.compute_router_outputs(off.hidden_at_hook).detach()
    assert float(f0.abs().max()) < 0.13  # room below tau_gate - 0.01
    m = P.compute_dormancy_margin(f0, off.content_mask, mode=P.MARGIN_PER_CHANNEL, tau_margin=0.0, tau_gate=0.15)
    assert m.n_c1_violations == 0 and m.n_hinge_active_at_init == 0
    loss = P.dormancy_hinge_loss(graft.compute_router_outputs(off.hidden_at_hook), off.content_mask, m)
    loss.backward()
    assert float(loss) == 0.0
    assert all(float(p.grad.abs().max()) == 0.0 for p in graft.router.parameters())


def test_fixed_margin_goes_through_compute_dormancy_hinge_and_is_active_above_margin() -> None:
    graft = _toy_graft(scale=0.3)
    off = _Cache(seed=5)
    f0 = graft.compute_router_outputs(off.hidden_at_hook)
    m = P.compute_dormancy_margin(f0, off.content_mask, mode=P.MARGIN_FIXED, tau_margin=0.10, tau_gate=0.15)
    assert torch.allclose(m.tau_margin_vec, torch.full((K,), 0.10))
    from llm_efe_picbreeder.grafting import compute_dormancy_hinge

    f = graft.compute_router_outputs(off.hidden_at_hook)
    l_shared = P.dormancy_hinge_loss(f, off.content_mask, m)
    assert float(l_shared) == pytest.approx(float(compute_dormancy_hinge(f, off.content_mask, tau_margin=0.10)))
    assert m.n_hinge_active_at_init > 0 and float(l_shared) > 0.0
    l_shared.backward()
    assert float(graft.router.weight.grad.abs().max()) > 0.0


def test_per_channel_margin_is_capped_below_tau_gate_and_counts_c1_violations() -> None:
    f0 = torch.zeros(1, 2, 3)
    f0[0, 1] = torch.tensor([0.02, 0.135, 0.30])  # channel 1: 0.145 > 0.14; channel 2 far above the gate
    cm = torch.ones(1, 2, dtype=torch.bool)
    m = P.compute_dormancy_margin(f0, cm, mode=P.MARGIN_PER_CHANNEL, tau_margin=0.10, tau_gate=0.15)
    assert m.tau_margin_vec.tolist() == pytest.approx([0.10, 0.14, 0.14])
    assert m.n_c1_violations == 2 and m.c1_violation_channels == [1, 2]
    assert float(m.tau_margin_vec.max()) < 0.15


# ---------------------------------------------------------------------------
# Cold-start STE
# ---------------------------------------------------------------------------


def _ste_grads(mode: str, cold: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    graft = _toy_graft(scale=0.01)
    c = _Cache(seed=7)
    mask = P.ste_channel_mask(mode, K, cold)
    h = P.forward_graft_with_ste(graft, c.hidden_at_hook, c.content_mask, u_coords=None, h_norm=c.h_norm, ste_mask=mask, eps=0.05)
    with torch.no_grad():
        h_plain = graft(c.hidden_at_hook, c.content_mask, h_norm=c.h_norm)
    (h * torch.linspace(-1, 1, D_MODEL)).sum().backward()
    return graft.router.weight.grad.detach().clone(), h.detach(), h_plain


def test_selective_ste_gradient_only_on_selected_channels_and_forward_is_exact() -> None:
    grad, h, h_plain = _ste_grads(P.STE_SELECTIVE, [1])
    assert torch.equal(h, h_plain)  # forward bitwise unchanged (all channels in the deadzone)
    row_norms = grad.abs().sum(dim=1)
    assert float(row_norms[1]) > 0.0 and float(row_norms[0]) == 0.0 and float(row_norms[2]) == 0.0


def test_global_ste_gradient_on_every_channel() -> None:
    grad, h, h_plain = _ste_grads(P.STE_GLOBAL, [])
    assert torch.equal(h, h_plain)
    assert all(float(v) > 0.0 for v in grad.abs().sum(dim=1))


def test_selective_ste_with_no_dormant_primary_channel_has_no_gradient() -> None:
    grad, _, _ = _ste_grads(P.STE_SELECTIVE, [])
    assert float(grad.abs().max()) == 0.0


def test_coldstart_detection_uses_tau_gate() -> None:
    f = torch.zeros(1, 2, 3)
    f[0, 1, 0] = 0.5
    assert P.detect_coldstart_channels(f, torch.ones(1, 2, dtype=torch.bool), (0, 1, 2), 0.15) == [1, 2]


# ---------------------------------------------------------------------------
# Shared training loop (both pack key families, every cell)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cell", P.B1_DORMANCY_CELLS, ids=lambda c: c.name)
@pytest.mark.parametrize("g2_keys", [True, False])
def test_shared_training_loop_runs_every_cell_on_both_pack_layouts(cell: P.DormancyCell, g2_keys: bool) -> None:
    graft = _toy_graft(scale=0.01)
    opt = torch.optim.Adam(graft.parameters(), lr=0.01)
    out = P.train_sae_span_graft(
        graft, _Runner(), opt, _pack(_Cache(seed=2), g2_keys=g2_keys), _pack(_Cache(seed=4), g2_keys=g2_keys),
        cell=cell, primary_skills=(0,), steps=3, batch_size=4, seed=0,
    )
    assert out["dormancy_cell"] == cell.name and out["n_updates"] == 3 and out["skipped_steps"] == 0
    assert out["dormancy_margin"]["mode"] == cell.margin and "n_c1_violations" in out["dormancy_margin"]
    assert out["ste_channels"] == ([0, 1, 2] if cell.ste == P.STE_GLOBAL else [0])
    assert math.isfinite(out["probe_ce_drop"]) and graft.cap.leaky_ste_eps == 0.0


def test_shared_training_loop_skips_softcap_violations_and_counts_them() -> None:
    graft = _toy_graft(scale=0.01)
    opt = torch.optim.SGD(graft.parameters(), lr=0.01)
    out = P.train_sae_span_graft(
        graft, _Runner(softcap=1e-3), opt, _pack(_Cache(), g2_keys=True), _pack(_Cache(seed=4), g2_keys=True),
        cell=P.B1_DORMANCY_CELLS[0], primary_skills=(0,), steps=4, batch_size=2,
    )
    assert out["skipped_steps"] == 4 and out["skipped_reasons"] == {"softcap_exceeded": 4} and out["n_updates"] == 0


def test_clip_schedule_skips_steps_0_and_1_only_when_tracking_awakening() -> None:
    assert P.clip_max_norm_for_step(0, 2.0, tracking_awakening=True) == math.inf
    assert P.clip_max_norm_for_step(1, 2.0, tracking_awakening=True) == math.inf
    assert P.clip_max_norm_for_step(2, 2.0, tracking_awakening=True) == 2.0
    assert P.clip_max_norm_for_step(0, 2.0, tracking_awakening=False) == 2.0


def test_guarded_step_counts_nonfinite_gradient_norm() -> None:
    p = nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=0.1)
    sk = P.SkipCounter()
    loss = p.sum()
    loss.register_hook(lambda g: g * float("inf"))  # finite loss, infinite gradient
    assert P.guarded_optimizer_step(loss, [p], opt, sk, step=5, grad_clip=2.0) is False
    assert sk.reasons == {"nonfinite_grad_norm": 1} and torch.equal(p.detach(), torch.ones(2))
    assert P.guarded_optimizer_step(torch.tensor(float("nan")) + p.sum(), [p], opt, sk, step=6, grad_clip=2.0) is False
    assert sk.reasons == {"nonfinite_grad_norm": 1, "nonfinite_loss": 1}


# ---------------------------------------------------------------------------
# Learning-rate grid
# ---------------------------------------------------------------------------


def test_lr_grid_restarts_every_candidate_from_the_same_point_and_keeps_the_best() -> None:
    p = nn.Parameter(torch.zeros(1))
    seen_starts: list[float] = []

    def train_fn(lr: float) -> tuple[dict[str, Any], float]:
        seen_starts.append(float(p.item()))
        with torch.no_grad():
            p.add_(lr)
        return {"lr_used": lr}, -abs(float(p.item()) - 0.03)

    info = P.run_lr_grid([p], 0.01, train_fn)
    assert seen_starts == [0.0, 0.0, 0.0]
    assert info["lr_grid"]["selected_mult"] == pytest.approx(3.0) and float(p.item()) == pytest.approx(0.03)
    assert info["lr_used"] == pytest.approx(0.03) and [c["mult"] for c in info["lr_grid"]["candidates"]] == pytest.approx([1 / 3, 1.0, 3.0])


def test_lr_grid_ties_prefer_the_base_rate() -> None:
    p = nn.Parameter(torch.zeros(1))
    info = P.run_lr_grid([p], 0.01, lambda lr: ({}, 1.0))
    assert info["lr_grid"]["selected_mult"] == 1.0


# ---------------------------------------------------------------------------
# Headline cell handling
# ---------------------------------------------------------------------------


def test_headline_cell_validation() -> None:
    assert P.resolve_headline_cell(None) == "margin_per_channel__ste_selective" == P.HEADLINE_DORMANCY_CELL_DEFAULT
    assert P.resolve_headline_cell("margin_fixed__ste_global") == "margin_fixed__ste_global"
    with pytest.raises(ValueError):
        P.resolve_headline_cell("margin_fixed")
    with pytest.raises(P.HeadlineUndecidedError):
        P.require_headline_cell("undecided", purpose="Suite B2")
    cfg = P.read_protocol_config({})
    assert cfg["b1_steps"] == 60 and cfg["b2_steps_per_task"] == 50
    assert cfg["headline_dormancy_cell"] == P.HEADLINE_DORMANCY_CELL_DEFAULT and len(cfg["b1_dormancy_cells"]) == 4
    assert P.read_protocol_config({"suite_b1": {"headline_dormancy_cell": "undecided"}})["headline_dormancy_cell"] == P.HEADLINE_UNDECIDED
    with pytest.raises(ValueError):
        P.read_protocol_config({"suite_b1": {"headline_dormancy_cell": "per_channel"}})
    assert len(set(P.B1_DORMANCY_CELL_NAMES)) == 4


# ---------------------------------------------------------------------------
# P3-H4 scoring on synthetic per-seed numbers
# ---------------------------------------------------------------------------


def _h4_cells(sp: float, du: float, dm: float, rs: float, du_sgd: float, sp_inc: float, aw: float) -> dict[str, dict[str, Any]]:
    k = P.b1_cell_key
    vals = {
        k("compatible", "adam", "sparse_dag_ufr"): sp,
        k("compatible", "adam", "dense_ufr_x"): du,
        k("compatible", "adam", "dense_mlp_1216"): dm,
        k("compatible", "adam", "random_sparse_mask"): rs,
        k("compatible", "sgd", "dense_ufr_x"): du_sgd,
        k("incompatible", "adam", "sparse_dag_ufr"): sp_inc,
    }
    cells = {key: {"untouched_forgetting_kl": v, "probe_ce_drop": 0.5} for key, v in vals.items()}
    cells[k("compatible", "adam", "dense_ufr_x")]["step1_awakening"] = {"row_j_off_awaken_frac": aw, "all_rows_off_awaken_frac": aw}
    return cells


def _h4_seeds(**kw: float) -> list[dict[str, Any]]:
    return [P.h4_seed_inputs(_h4_cells(**kw), port_max_diff=1e-7) for _ in range(5)]


GO_KW = dict(sp=0.001, du=0.01, dm=0.008, rs=0.003, du_sgd=0.002, sp_inc=0.005, aw=0.95)


def test_h4_go_partial_kill_and_refused() -> None:
    head = P.B1_DORMANCY_CELL_NAMES[1]
    go = P.score_p3_h4({head: _h4_seeds(**GO_KW)}, headline_cell=head)
    assert go["verdict"] == P.VERDICT_GO and go["cells"][head]["counts"]["ratio_vs_dense_ufr_ge_5"] == 5
    partial = P.score_p3_h4({head: _h4_seeds(**{**GO_KW, "du": 0.003})}, headline_cell=head)  # 3x: >= 2x, < 5x
    assert partial["verdict"] == P.VERDICT_PARTIAL and not partial["kills"]["sparse_fails_2x_vs_dense_ufr_adam"]
    kill = P.score_p3_h4({head: _h4_seeds(**{**GO_KW, "du": 0.0015})}, headline_cell=head)
    assert kill["verdict"] == P.VERDICT_NOGO and kill["kills"]["sparse_fails_2x_vs_dense_ufr_adam"]
    kill_inc = P.score_p3_h4({head: _h4_seeds(**{**GO_KW, "sp_inc": 0.0015})}, headline_cell=head)
    assert kill_inc["verdict"] == P.VERDICT_NOGO and kill_inc["kills"]["sparse_stays_low_on_incompat"]
    refused = P.score_p3_h4({c: _h4_seeds(**GO_KW) for c in P.B1_DORMANCY_CELL_NAMES}, headline_cell="undecided")
    assert refused["verdict"] == P.VERDICT_REFUSED and refused["verdict_refused"] and "checks" not in refused
    assert set(refused["cells"]) == set(P.B1_DORMANCY_CELL_NAMES)
    assert all("verdict" not in c for c in refused["cells"].values())


def test_h4_counts_per_seed_not_ratio_of_means() -> None:
    head = P.B1_DORMANCY_CELL_NAMES[0]
    seeds = _h4_seeds(**GO_KW)
    for s in seeds[:2]:  # two seeds at 1x: the mean ratio is still > 5x but only 3/5 seeds pass
        s["fkl"][P.b1_cell_key("compatible", "adam", "dense_ufr_x")] = 0.001
    for s in seeds[2:]:
        s["fkl"][P.b1_cell_key("compatible", "adam", "dense_ufr_x")] = 0.05
    out = P.score_p3_h4({head: seeds}, headline_cell=head)
    assert out["cells"][head]["counts"]["ratio_vs_dense_ufr_ge_5"] == 3
    assert out["verdict"] == P.VERDICT_NOGO  # 3/5 seeds at >= 2x: kill
    tests = out["cells"][head]["paired_log_ratio_tests"]["dense_ufr_over_sparse_adam"]
    assert tests["n"] == 5 and tests["a_wins"] == 3
    assert out["cells"][head]["matched_ce_drop"]["dense_ufr_over_sparse_adam"]["possible"] is False


# ---------------------------------------------------------------------------
# P3-H5 scoring on synthetic per-seed numbers
# ---------------------------------------------------------------------------


def _b2(top1: float, bwt: float, kl: float, ppl: float, integ: float = 0.0, lift: float = 0.5) -> dict[str, Any]:
    return P.canonical_b2_arm_summary(
        cur_top1_t1_t6=top1, cur_lift_t1_t6=lift, bwt_top1_incl_t0=bwt, bwt_lift_incl_t0=bwt, forget_kl_incl_t0=0.01,
        wiki_kl_per_step=[0.0] * 6 + [kl], wiki_ppl_per_step=[1.0] + [ppl] * 6, integrity_delta_per_step=[0.0] + [integ] * 6,
        orth_leak_bf16_realized_t6=None, orth_leak_fp32_design_t6=None,
    )


def _h5_arms(sp: dict[str, Any], others: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    arms = {P.H5_PRIMARY_ARM: [sp] * 5, "ufr_efe_graft_sgd": [sp] * 5}
    for a in P.H5_COMPARATORS:
        arms[a] = [others] * 5
    return arms


def test_h5_go_partial_kill_and_refused() -> None:
    cell = P.B1_DORMANCY_CELL_NAMES[0]
    base_cmp = _b2(top1=0.50, bwt=-0.05, kl=0.02, ppl=1.04)
    go = P.score_p3_h5(_h5_arms(_b2(0.48, -0.01, 0.001, 1.01), base_cmp), me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=cell)
    assert go["verdict"] == P.VERDICT_GO and all(go["checks"].values())
    assert go["descriptive_arms"]["ufr_efe_graft_sgd"]["verdict"].startswith("DESCRIPTIVE")
    # integrity drop on one step: not GO, no kill
    part = P.score_p3_h5(_h5_arms(_b2(0.48, -0.01, 0.001, 1.01, integ=-0.03), base_cmp), me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=cell)
    assert part["verdict"] == P.VERDICT_PARTIAL and not part["checks"]["zero_integrity_drop_all_steps"]
    # LoReFT and O-LoRA match on both BWT and KL: dominance kill
    kill = P.score_p3_h5(_h5_arms(_b2(0.48, -0.05, 0.02, 1.01), base_cmp), me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=cell)
    assert kill["verdict"] == P.VERDICT_NOGO and kill["kills"]["loreft_or_olora_dominates_ge_kill_bar"]
    assert kill["dominance"]["loreft_r4"]["mode"] == "trained_point"
    # accuracy below 80%
    kill_acc = P.score_p3_h5(_h5_arms(_b2(0.30, -0.01, 0.001, 1.01), base_cmp), me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=cell)
    assert kill_acc["kills"]["acc_below_80pct_of_loreft_or_olora"] and kill_acc["verdict"] == P.VERDICT_NOGO
    refused = P.score_p3_h5(_h5_arms(_b2(0.48, -0.01, 0.001, 1.01), base_cmp), me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell="undecided")
    assert refused["verdict"] == P.VERDICT_REFUSED


def test_h5_matched_lift_dominance_uses_sweep_points() -> None:
    cell = P.B1_DORMANCY_CELL_NAMES[0]
    base_cmp = _b2(top1=0.50, bwt=-0.05, kl=0.02, ppl=1.04, lift=1.0)
    arms = _h5_arms(_b2(0.48, -0.01, 0.001, 1.01, lift=0.5), base_cmp)
    # at Sparse-DAG's lift 0.5 the LoReFT-r4 frontier gives BWT -0.004 and KL 0.0005: dominates on every seed
    pts = [{"lift": 0.2, "neg_bwt_top1": 0.0, "collateral_kl": 0.0004}, {"lift": 1.0, "neg_bwt_top1": 0.01, "collateral_kl": 0.0006}]
    out = P.score_p3_h5(arms, me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=cell, pareto_points_by_arm={"loreft_r4": [pts] * 5})
    d = out["dominance"]["loreft_r4"]
    assert d["mode"] == "matched_current_task_lift" and d["n_dominated"] == 5 and d["n_trained_point_fallback"] == 0
    assert out["verdict"] == P.VERDICT_NOGO


# ---------------------------------------------------------------------------
# Guard thresholds and protocol identity across the two wrappers
# ---------------------------------------------------------------------------


def test_guard_rules() -> None:
    assert P.outer_pair_reason(0.06, 0.0).startswith("outer_pair_anomaly")
    assert P.outer_pair_reason(0.01, 0.2) == ""
    assert P.outer_wiki_reason(0.01, 1.2).startswith("outer_wiki_anomaly") and P.outer_wiki_reason(0.01, 1.0) == ""
    lg = torch.zeros(2, 2, VOCAB)
    assert P.guard_row_reason(lg, softcap=None) == ""
    assert P.guard_row_reason(lg + 31.0, softcap=30.0).startswith("softcap_exceeded")
    assert P.guard_row_reason(lg + 31.0, softcap=None) == ""  # no softcap check on models without one
    assert P.train_logits_skip_reason(lg.fill_(float("nan")), softcap=None) == "nonfinite_logits"


@pytest.mark.parametrize("name", ["run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3"])
def test_wrappers_use_the_shared_guard_thresholds_and_protocol(name: str) -> None:
    mod = _load_script(name)
    assert mod.GUARD_THRESHOLDS is P.GUARD_THRESHOLDS
    assert mod.B1_STEPS_DEFAULT == 60 and mod.B2_STEPS_PER_TASK_DEFAULT == 50
    assert "2026-12-09-unified" in mod.SCRIPT_VERSION


def test_both_wrappers_parse_the_same_protocol_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "empty.yaml"
    cfg.write_text("{}\n", encoding="utf-8")
    recs = []
    for name in ("run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3"):
        mod = _load_script(name)
        monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg)])
        args = mod.parse_args()
        recs.append(args.protocol_b)
        assert args.b1_steps == 60 and int(getattr(args, "b2_steps", getattr(args, "b2_steps_per_task", 0))) == 50
    assert recs[0] == recs[1]
    assert recs[0]["headline_dormancy_cell"] == P.HEADLINE_DORMANCY_CELL_DEFAULT


def test_both_wrappers_flag_the_same_row_kl_with_the_shared_thresholds() -> None:
    g2, g3 = _load_script("run_p3_suite_b_gemma2"), _load_script("run_p3_suite_b_gemma3")
    base = torch.zeros(1, 2, VOCAB)
    for bump, flagged in ((1.0, False), (3.0, True)):  # per-row KL about 0.09 (clean) and 0.97 (above 0.35)
        lg = base.clone()
        lg[0, :, 0] = bump
        mask = torch.ones(1, 2, dtype=torch.bool)
        r2 = g2._guard_reason(lg, SimpleNamespace(final_logit_softcapping=None), ref_logits=base, target_ids=None, pred_valid=None, valid_mask=mask, force_consensus=False)
        r3 = g3.guard_anomaly_reason(lg, base_logits=base, target_ids=None, valid_mask=None, kl_mask=mask)
        assert bool(r2) is flagged and (r3 is not None) is flagged


def test_h4_from_payloads_and_report_lines() -> None:
    cells = {name: {"cells": _h4_cells(**GO_KW), "n_c1_violations_total": 1} for name in P.B1_DORMANCY_CELL_NAMES}
    payloads = [{"dormancy_cells": cells, "port_max_diff": 1e-7} for _ in range(5)]
    h4 = P.score_h4_from_payloads(payloads, headline_cell=None)
    assert h4["verdict"] == P.VERDICT_GO and h4["headline_dormancy_cell"] == P.HEADLINE_DORMANCY_CELL_DEFAULT
    assert h4["n_c1_violations_by_cell"][P.HEADLINE_DORMANCY_CELL_DEFAULT] == [1] * 5
    old = P.score_h4_from_payloads([{"cells": {}}], headline_cell=None)
    assert old["verdict_refused"]
    lines = P.protocol_report_lines(h4, {"verdict": "GO"}, {"row_triggers": 2, "reasons": {"outlier_kl": 2}})
    assert any(P.HEADLINE_DORMANCY_CELL_DEFAULT in ln for ln in lines) and any("row_triggers=2" in ln for ln in lines)

"""Tests for the shared Paper 3 Suite B protocol (stage 2 decisions 9 to 12) on stub models and tiny tensors."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import statistics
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


@pytest.mark.parametrize(("every", "steps_logged"), [(1, [0, 1, 2, 3]), (2, [0, 2, 3])])
def test_training_loop_logs_curves_without_changing_the_run(every: int, steps_logged: list[int]) -> None:
    cell = P.parse_dormancy_cell(P.HEADLINE_DORMANCY_CELL_DEFAULT)

    def run(log: bool) -> tuple[dict[str, Any], torch.Tensor]:
        graft = _toy_graft(scale=0.3)
        w0 = graft.router.weight.detach().clone()

        def point() -> tuple[float, float]:
            """Stand-ins for the KL against T0 and the NLL of the held-out target prompts."""
            moved = float((graft.router.weight.detach() - w0).pow(2).sum())
            return moved, 2.0 - moved, 0.3 - moved, [2.0 - moved, 2.0]

        out = P.train_sae_span_graft(
            graft, _Runner(), torch.optim.Adam(graft.parameters(), lr=0.05), _pack(_Cache(seed=2), g2_keys=True),
            _pack(_Cache(seed=4), g2_keys=True), cell=cell, primary_skills=(0,), steps=3, batch_size=4, seed=0,
            **({"curve_fn": point, "curve_every": every} if log else {}),
        )
        return out, graft.router.weight.detach().clone()

    (logged, w_logged), (plain, w_plain) = run(True), run(False)
    assert torch.equal(w_logged, w_plain) and "forget_kl_curve" not in plain
    assert logged["curve_steps"] == steps_logged and logged["ce_drop_curve"][0] == logged["forget_kl_curve"][0] == 0.0
    assert [p[0] for p in logged["target_nll_per_prompt_curve"]] == pytest.approx([2.0 - v for v in logged["forget_kl_curve"]])
    assert logged["untouched_lift_curve"] == pytest.approx([0.3 - v for v in logged["forget_kl_curve"]])
    assert logged["ce_drop_curve"] == pytest.approx(logged["forget_kl_curve"]) and logged["probe_ce_drop"] == plain["probe_ce_drop"]
    assert all(b > a for a, b in zip(logged["forget_kl_curve"], logged["forget_kl_curve"][1:]))


def test_every_run_that_a_ratio_of_h4_divides_logs_curves() -> None:
    needed = {(r, o, a) for r in ("compatible", "incompatible") for o in ("adam", "sgd") for a in P.H4_ARCHS if P.h4_needs_curve(r, o, a)}
    assert needed == {("compatible", "adam", a) for a in P.H4_ARCHS} | {("compatible", "sgd", "dense_ufr_x"), ("incompatible", "adam", "sparse_dag_ufr")}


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


def test_val_selection_score_ranks_zero_above_negative_and_only_a_missing_score_last() -> None:
    scores = {1 / 3: 0.0, 1.0: -0.02, 3.0: None}  # an adapter that stays at the frozen base scores exactly 0.0
    p = nn.Parameter(torch.zeros(1))
    info = P.run_lr_grid([p], 1.0, lambda lr: ({}, P.val_selection_score({"best_val_score": scores[lr]})), mults=tuple(scores))
    assert info["lr_grid"]["selected_mult"] == pytest.approx(1 / 3)
    assert P.val_selection_score({}) == -math.inf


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


def _curve(drop: float, kl: float, n: int = 12) -> dict[str, list[float]]:
    """A run whose drop rises evenly to ``drop`` while its KL grows with the square of it."""
    return {"ce_drop": [drop * i / n for i in range(n + 1)], "forget_kl": [kl * (i / n) ** 2 for i in range(n + 1)]}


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
    # every run ends at the same target CE drop, so the matched ratios equal the final ones
    cells = {
        key: {"untouched_forgetting_kl": v, "probe_ce_drop": 0.5, **{f"{name}_curve": c for name, c in _curve(0.5, v).items()}}
        for key, v in vals.items()
    }
    cells[k("compatible", "adam", "dense_ufr_x")]["step1_awakening"] = {"row_j_off_awaken_frac": aw, "all_rows_off_awaken_frac": aw}
    return cells


def _h4_seeds(**kw: float) -> list[dict[str, Any]]:
    return [P.h4_seed_inputs(_h4_cells(**kw), port_max_diff=1e-7) for _ in range(5)]


def _set_end(seed: dict[str, Any], key: str, *, drop: float, kl: float) -> None:
    """Let one run end at this target CE drop and forgetting KL, with a curve that leads there."""
    seed["ce_drop"][key], seed["fkl"][key] = drop, kl
    seed["curves"][key] = _curve(drop, kl)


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
        _set_end(s, P.b1_cell_key("compatible", "adam", "dense_ufr_x"), drop=0.5, kl=0.001)
    for s in seeds[2:]:
        _set_end(s, P.b1_cell_key("compatible", "adam", "dense_ufr_x"), drop=0.5, kl=0.05)
    out = P.score_p3_h4({head: seeds}, headline_cell=head)
    assert out["cells"][head]["counts"]["ratio_vs_dense_ufr_ge_5"] == 3
    assert out["verdict"] == P.VERDICT_NOGO  # 3/5 seeds at >= 2x: kill
    tests = out["cells"][head]["paired_log_ratio_tests"]["dense_ufr_over_sparse_adam"]
    assert tests["n"] == 5 and tests["a_wins"] == 3
    matched = out["cells"][head]["matched_ce_drop"]["dense_ufr_over_sparse_adam"]["ratio_at_matched_ce_drop_per_seed"]
    assert matched == pytest.approx([1.0, 1.0, 50.0, 50.0, 50.0])


@pytest.mark.parametrize("sparse_drops", ([0.0] * 5, [-0.01] * 5, [0.5, 0.5, 0.5, 0.0, -0.01]))
def test_h4_gives_no_verdict_when_the_sparse_graft_learned_nothing(sparse_drops: list[float]) -> None:
    """An edit that does not move its target forgets little; before protocol v2 these seeds scored GO."""
    head, key = P.B1_DORMANCY_CELL_NAMES[0], P.b1_cell_key("compatible", "adam", "sparse_dag_ufr")
    seeds = _h4_seeds(**GO_KW)
    for s, d in zip(seeds, sparse_drops):
        _set_end(s, key, drop=d, kl=0.001)
    out = P.score_p3_h4({head: seeds}, headline_cell=head)
    cell = out["cells"][head]
    assert cell["counts"]["ratio_vs_dense_ufr_ge_5"] == 5  # the ends of training alone look like a clear win
    assert out["verdict"] == P.VERDICT_NOT_MATCHED and out["verdict_refused"] and "no measurable target CE drop" in out["reason"]
    n_flat = sum(d <= 0.0 for d in sparse_drops)
    assert cell["unmatched_seeds"] == {name: 0 if name == "adam_over_sgd" else n_flat for name in P.H4_MATCHED_PAIRS}
    assert cell["checks"]["sparse_5x_below_dense_ufr_adam"] is None and not cell["all_go"]


def test_h4_one_seed_without_a_positive_drop_leaves_the_four_of_five_bar_reachable() -> None:
    head, key = P.B1_DORMANCY_CELL_NAMES[0], P.b1_cell_key("compatible", "adam", "sparse_dag_ufr")
    seeds = _h4_seeds(**GO_KW)
    _set_end(seeds[0], key, drop=-0.01, kl=0.001)
    assert P.score_p3_h4({head: seeds}, headline_cell=head)["verdict"] == P.VERDICT_GO
    for s in seeds:  # the four matched seeds all miss 2x: the unmatched one cannot rescue the bar
        _set_end(s, P.b1_cell_key("compatible", "adam", "dense_ufr_x"), drop=0.5, kl=0.001)
    assert P.score_p3_h4({head: seeds}, headline_cell=head)["kills"]["sparse_fails_2x_vs_dense_ufr_adam"] is True


def test_h4_without_curves_has_no_verdict_and_reports_the_ends_of_training() -> None:
    head = P.B1_DORMANCY_CELL_NAMES[0]
    seeds = _h4_seeds(**{**GO_KW, "sp_inc": 0.001})
    for s in seeds:
        s["curves"] = {}
    out = P.score_p3_h4({head: seeds}, headline_cell=head)
    assert out["verdict"] == P.VERDICT_NOT_MATCHED and set(out["kills"].values()) == {None}
    assert out["cells"][head]["kills_at_end_of_training"]["sparse_stays_low_on_incompat"] is True
    assert out["not_matched"] == list(P.H4_MATCHED_KILLS)
    lines = P.protocol_report_lines({**out, "random_sparse_control": []}, {"verdict": "GO"}, None)
    assert any("these kill rules would fire: sparse_stays_low_on_incompat" in ln for ln in lines) and any("(5 unmatched)" in ln for ln in lines)


@pytest.mark.parametrize("key,kill", [(("incompatible", "adam", "sparse_dag_ufr"), "sparse_stays_low_on_incompat"),
                                      (("compatible", "sgd", "dense_ufr_x"), "adam_fails_1_5x_sgd_dense_ufr")])
def test_h4_draws_nothing_from_an_edit_that_was_not_learned(key: tuple[str, str, str], kill: str) -> None:
    """Such a run forgets as little (or as much) as the other one because it learned nothing, not because skills are isolated."""
    head = P.B1_DORMANCY_CELL_NAMES[0]
    seeds = _h4_seeds(**{**GO_KW, "sp_inc": 0.001, "du_sgd": 0.01})
    learned = P.score_p3_h4({head: seeds}, headline_cell=head)
    assert learned["kills"][kill] is True and learned["verdict"] == P.VERDICT_NOGO
    for s in seeds:
        _set_end(s, P.b1_cell_key(*key), drop=-0.01, kl=s["fkl"][P.b1_cell_key(*key)])
    assert P.score_p3_h4({head: seeds}, headline_cell=head)["kills"][kill] is None


def test_h4_reads_the_comparator_at_the_sparse_grafts_target_ce_drop() -> None:
    r"""The dense twin follows $\mathrm{KL} = 0.04 d^2$ in the CE drop $d$ and trains ten times further than the sparse graft."""
    head = P.B1_DORMANCY_CELL_NAMES[0]
    seeds = _h4_seeds(**GO_KW)
    sp, du = (P.b1_cell_key("compatible", "adam", a) for a in ("sparse_dag_ufr", "dense_ufr_x"))
    for s in seeds:
        s["ce_drop"][sp], s["fkl"][sp] = 0.05, 0.0001
        s["curves"][sp] = _curve(0.05, 0.0001)
        s["ce_drop"][du], s["fkl"][du] = 0.5, 0.01
        s["curves"][du] = _curve(0.5, 0.04 * 0.5**2)
    cell = P.score_p3_h4({head: seeds}, headline_cell=head)["cells"][head]
    assert cell["per_seed"]["ratio_dense_ufr_over_sparse_adam"] == pytest.approx([100.0] * 5)  # at the end of training
    m = cell["matched_ce_drop"]["dense_ufr_over_sparse_adam"]
    assert m["matched_ce_drop_per_seed"] == pytest.approx([0.75 * 0.05] * 5)
    assert m["ratio_at_matched_ce_drop_per_seed"] == pytest.approx([1.0] * 5)  # same forgetting for the same edit
    assert cell["kills"]["sparse_fails_2x_vs_dense_ufr_adam"] is True


def test_h4_matches_at_the_comparators_drop_when_it_learned_less() -> None:
    head = P.B1_DORMANCY_CELL_NAMES[0]
    seeds = _h4_seeds(**GO_KW)
    sp, dm = (P.b1_cell_key("compatible", "adam", a) for a in ("sparse_dag_ufr", "dense_mlp_1216"))
    for s in seeds:
        _set_end(s, dm, drop=0.25, kl=0.008)
    m = P.score_h4_cell(seeds)["matched_ce_drop"]["dense_mlp_1216_over_sparse_adam"]
    assert m["matched_ce_drop_per_seed"] == pytest.approx([0.75 * 0.25] * 5) and m["fitted_ce_drops_per_seed"] == [[0.25, 0.5]] * 5
    # both KLs grow with the square of the drop, so their ratio is the same at every drop
    assert m["ratio_at_matched_ce_drop_per_seed"] == pytest.approx([0.008 / (0.001 / 4)] * 5)


def _noisy_run(reach: float, cost: float, noise: float, rng: random.Random) -> dict[str, list[float]]:
    r"""A run of 60 updates whose drop $d$ rises to ``reach`` and is read with noise, with $\mathrm{KL} = \mathrm{cost} \cdot d^2$."""
    gains = [reach * (1.0 - math.exp(-t / 12.0)) for t in range(61)]
    return {"ce_drop": [0.0] + [g + rng.gauss(0.0, noise) for g in gains[1:]], "forget_kl": [cost * g * g for g in gains],
            "untouched_lift": [0.04 - g for g in gains]}


@pytest.mark.parametrize("true_ratio", (1.0, 5.0))
def test_the_matched_ratio_is_right_when_one_run_learns_far_less(true_ratio: float) -> None:
    """The weaker run reaches a fifth of the other's drop. Read at its luckiest logged step, the median ratio would be 1.4 times too high."""
    rng = random.Random(0)
    seeds = [{"curves": {"a": _noisy_run(0.06, 0.5 * true_ratio, 0.001, rng), "b": _noisy_run(0.012, 0.5, 0.001, rng)}} for _ in range(60)]
    out = P._matched_ce(seeds, "a", "b")
    ratios = [r for r in out["ratio_at_matched_ce_drop_per_seed"] if r is not None]
    assert len(ratios) >= 55 and statistics.median(ratios) == pytest.approx(true_ratio, rel=0.1)
    kept_a, kept_b = out["untouched_lift_kept_per_seed"][0]
    assert kept_a == pytest.approx(kept_b, abs=0.12) and 0.6 < kept_b < 0.95  # 0.009 of 0.04 is lost at the matched drop


def test_a_run_that_learned_nothing_measurable_has_no_matched_ratio() -> None:
    rng = random.Random(1)
    seeds = [{"curves": {"a": _noisy_run(0.06, 0.5, 0.003, rng), "b": _noisy_run(reach, 0.5, 0.003, rng)}} for reach in (0.0, 0.004) for _ in range(30)]
    assert sum(r is not None for r in P._matched_ce(seeds, "a", "b")["ratio_at_matched_ce_drop_per_seed"]) <= 2


def test_what_a_run_does_far_above_the_matched_drop_does_not_enter() -> None:
    """The stronger run overshoots: its drop rises to 0.5 and falls back to 0.25, long after it passed the matched drop."""
    rise, weak = _curve(0.5, 0.125, 20), _curve(0.02, 0.0002, 30)
    strong = {"ce_drop": rise["ce_drop"] + [0.5 - 0.025 * i for i in range(1, 11)], "forget_kl": rise["forget_kl"] + [0.125] * 10}
    out = P._matched_ce([{"curves": {"a": strong, "b": weak}}], "a", "b")
    assert out["ratio_at_matched_ce_drop_per_seed"] == pytest.approx([1.0]) and out["scatter_per_seed"] == [0.0]


def test_a_few_logged_points_are_not_enough() -> None:
    runs = {"a": _curve(0.5, 0.01, 9), "b": _curve(0.5, 0.01, 9)}
    assert P._matched_ce([{"curves": runs}], "a", "b")["ratio_at_matched_ce_drop_per_seed"] == [None]


def test_the_final_drop_is_reported_with_its_error_over_the_prompts() -> None:
    per_prompt = [[2.0, 3.0, 4.0]] + [[2.0, 3.0, 4.0]] * 11 + [[1.9, 2.8, 3.7]]
    seed = {"curves": {k: {**_curve(0.2, 0.01), "target_nll_per_prompt": per_prompt} for k in ("a", "b")}}
    (mean, se), _ = P._matched_ce([seed], "a", "b")["final_drop_and_se_over_prompts_per_seed"][0]
    assert mean == pytest.approx(0.2) and se == pytest.approx(0.1 / math.sqrt(3))
    logits = torch.log(torch.tensor([[[0.5, 0.5], [0.25, 0.75]], [[0.1, 0.9], [0.5, 0.5]]]))
    got = P.per_prompt_nll(logits, torch.tensor([[0, 1], [1, 0]]), torch.tensor([[True, True], [True, False]]))
    assert got == pytest.approx([-(math.log(0.5) + math.log(0.75)) / 2, -math.log(0.9)])


def test_isotonic_fit_is_the_least_squares_nondecreasing_fit() -> None:
    assert P._isotonic([0.0, 3.0, 1.0, 2.0, 5.0]) == [0.0, 2.0, 2.0, 2.0, 5.0]
    assert P._isotonic([3.0, 2.0, 1.0]) == [2.0] * 3 and P._isotonic([]) == []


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
    for p in payloads:  # what the current scripts store besides
        for c in p["dormancy_cells"].values():
            for rec in c["cells"].values():
                n = len(rec["ce_drop_curve"])
                rec |= {"untouched_t0_kl_to_base": 2e-3, "untouched_lift_curve": [0.04] * n,
                        "target_nll_per_prompt_curve": [[2.0 - d, 3.0 - d] for d in rec["ce_drop_curve"]]}
        p["random_sparse_distill"] = {"live_params": 90, "nominal_params": 120, "match": "trainable", "distill_r2": 0.84}
    h4 = P.score_h4_from_payloads(json.loads(json.dumps(payloads)), headline_cell=None)
    json.dumps(h4, allow_nan=False)
    full = "\n".join(P.protocol_report_lines(h4, {"verdict": "GO"}, None))
    assert "+0.5000±0.0000/+0.5000±0.0000" in full and "100%/100%" in full and "`0.84`, `0.84`" in full
    assert "switching itself off" in full and "`sparse_dag_ufr` 2.00e-03" in full
    lines = P.protocol_report_lines(h4, {"verdict": "GO"}, {"row_triggers": 2, "reasons": {"outlier_kl": 2}})
    assert any(P.HEADLINE_DORMANCY_CELL_DEFAULT in ln for ln in lines) and any("row_triggers=2" in ln for ln in lines)


def test_h4_reads_two_equal_runs_as_equal_whichever_ends_with_the_larger_drop() -> None:
    drops = [0.02 * min(1.0, i / 5) for i in range(1, 61)]  # the target gain stops after five steps, forgetting goes on
    kls = [1e-3 * i / 60 for i in range(1, 61)]
    for shift in (-1e-9, 0.0, 1e-9):
        seed = {"ce_drop": {"a": drops[-1] + shift, "b": drops[-1]}, "fkl": {"a": kls[-1], "b": kls[-1]},
                "curves": {k: {"ce_drop": drops, "forget_kl": kls} for k in ("a", "b")}}
        assert P._matched_ce([seed], "a", "b")["ratio_at_matched_ce_drop_per_seed"] == pytest.approx([1.0], rel=1e-3)


def test_stored_seed_files_are_not_replaced_without_the_flag(tmp_path: Path) -> None:
    held, absent = tmp_path / "seed_42.json", tmp_path / "seed_137.json"
    held.write_text("{}", encoding="utf-8")
    P.refuse_to_replace([absent], overwrite=False)
    P.refuse_to_replace([held], overwrite=True)
    with pytest.raises(SystemExit, match="seed_42.json"):
        P.refuse_to_replace([held, absent], overwrite=False)

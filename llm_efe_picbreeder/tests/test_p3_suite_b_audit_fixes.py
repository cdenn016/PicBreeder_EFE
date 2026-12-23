"""Regression tests for the 2026-12-15 audit fixes to Paper 3 Suite B (P3-1, P3-8, P3-14, P3-15). No model loads."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn as nn

from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str) -> ModuleType:
    mod_name = f"_p3b_audit_fix_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    torch.set_num_threads(2)
    return mod


# ---------------------------------------------------------------------------
# P3-1: Gemma-2 seeds come from the YAML; the fingerprint ignores run metadata
# ---------------------------------------------------------------------------


def test_p3_1_resolve_seeds_order() -> None:
    g2 = _load_script("run_p3_suite_b_gemma2")
    assert g2.resolve_seeds([7, 8], {"seeds": [1, 2]}) == [7, 8]
    assert g2.resolve_seeds(None, {"seeds": [1, 2, 3]}) == [1, 2, 3]
    assert g2.resolve_seeds(None, {}) == list(g2.DEFAULT_SEEDS)
    assert g2.resolve_seeds(None, None) == list(g2.DEFAULT_SEEDS)


def _parse(g2: ModuleType, monkeypatch: pytest.MonkeyPatch, cfg_path: Path, *extra: str) -> Any:
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg_path), *extra])
    return g2.parse_args()


def test_p3_1_yaml_seeds_and_fingerprint_invariance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g2 = _load_script("run_p3_suite_b_gemma2")
    body = "suite_b2:\n  steps_per_task: 40\n"
    five = tmp_path / "five.yaml"
    ten = tmp_path / "ten.yaml"
    five.write_text("experiment:\n  name: five\n  seeds: [42, 137, 256, 512, 1024]\n" + body, encoding="utf-8")
    ten.write_text(
        "experiment:\n  name: ten\n  seeds: [42, 137, 256, 512, 1024, 2048, 3141, 4096, 5555, 8192]\n" + body, encoding="utf-8"
    )
    a5, a10 = _parse(g2, monkeypatch, five), _parse(g2, monkeypatch, ten)
    assert a10.seeds == [42, 137, 256, 512, 1024, 2048, 3141, 4096, 5555, 8192]
    assert a5.seeds == [42, 137, 256, 512, 1024]
    assert _parse(g2, monkeypatch, ten, "--seeds", "1", "2").seeds == [1, 2]

    ck = tmp_path / "seed_42.pt"
    ck.write_bytes(b"ckpt")
    fp5 = g2.compute_run_fingerprint("b2", 42, a5, ck)
    fp10 = g2.compute_run_fingerprint("b2", 42, a10, ck)
    assert fp5["sha256"] == fp10["sha256"], g2.fingerprint_matches(fp5, fp10)
    assert "git" in fp5["components"]  # the commit stays in the hash

    # a hyperparameter that the YAML does change still changes the fingerprint
    other = tmp_path / "other.yaml"
    other.write_text("experiment:\n  name: five\n  seeds: [42]\nsuite_b2:\n  steps_per_task: 41\n", encoding="utf-8")
    ok, why = g2.fingerprint_matches(fp5, g2.compute_run_fingerprint("b2", 42, _parse(g2, monkeypatch, other), ck))
    assert not ok and "hyperparams" in why


# ---------------------------------------------------------------------------
# P3-8: joint dominance at one achieved operating point
# ---------------------------------------------------------------------------


def _sp_cols(n: int = 1) -> dict[str, list[float]]:
    return {"bwt_top1_incl_t0": [-0.01] * n, "wiki_kl_t6": [0.001] * n}


def test_p3_8_two_one_dimensional_winners_do_not_combine() -> None:
    # Point A has the better BWT, point B the better KL; neither beats Sparse-DAG on both at once.
    pts = [
        {"knob": "steps_mult", "value": 2.0, "lift": 0.6, "neg_bwt_top1": 0.0, "collateral_kl": 0.01},
        {"knob": "lr_mult", "value": 2.0, "lift": 0.6, "neg_bwt_top1": 0.05, "collateral_kl": 0.0001},
    ]
    cmp_trained = {"bwt_top1_incl_t0": [-0.05], "wiki_kl_t6": [0.02]}
    d = P._matched_dominance(_sp_cols(), cmp_trained, sp_lifts=[0.5], cmp_points_by_seed=[pts])
    assert d["dominated_seeds"] == [False] and d["n_trained_point_fallback"] == 0


def test_p3_8_joint_point_dominates_only_at_or_above_the_sparse_lift() -> None:
    good = {"knob": "main", "value": 1.0, "lift": 0.6, "neg_bwt_top1": 0.0, "collateral_kl": 0.0005}
    low_lift = {**good, "lift": 0.4}
    cmp_trained = {"bwt_top1_incl_t0": [-0.05], "wiki_kl_t6": [0.02]}
    d = P._matched_dominance(_sp_cols(), cmp_trained, sp_lifts=[0.5], cmp_points_by_seed=[[good]])
    assert d["dominated_seeds"] == [True] and d["dominating_points"][0][0]["knob"] == "main"
    d_low = P._matched_dominance(_sp_cols(), cmp_trained, sp_lifts=[0.5], cmp_points_by_seed=[[low_lift]])
    assert d_low["dominated_seeds"] == [False]
    # no finite sweep point: trained-point fallback, counted
    nan_pt = {**good, "collateral_kl": float("nan")}
    trained = {"cur_lift_t1_t6": [0.5], "bwt_top1_incl_t0": [0.0], "wiki_kl_t6": [0.0]}
    d_nan = P._matched_dominance(_sp_cols(), trained, sp_lifts=[0.5], cmp_points_by_seed=[[nan_pt]])
    assert d_nan["dominated_seeds"] == [True] and d_nan["n_trained_point_fallback"] == 1


def _b2(top1: float, bwt: float, kl: float, ppl: float, lift: float = 0.5) -> dict[str, Any]:
    return P.canonical_b2_arm_summary(
        cur_top1_t1_t6=top1, cur_lift_t1_t6=lift, bwt_top1_incl_t0=bwt, bwt_lift_incl_t0=bwt, forget_kl_incl_t0=0.01,
        wiki_kl_per_step=[0.0] * 6 + [kl], wiki_ppl_per_step=[1.0] + [ppl] * 6, integrity_delta_per_step=[0.0] * 7,
        orth_leak_bf16_realized_t6=None, orth_leak_fp32_design_t6=None,
    )


def test_p3_8_loreft_r1_is_a_trained_point_dominator_even_with_sweep_points() -> None:
    assert "loreft_r1" in P.H5_KILL_DOMINATORS and "loreft_r1" not in P.H5_SWEPT_DOMINATORS
    sp = _b2(0.48, -0.01, 0.001, 1.01)
    cmp = _b2(0.50, -0.05, 0.02, 1.04, lift=1.0)
    arms = {P.H5_PRIMARY_ARM: [sp] * 5, "ufr_efe_graft_sgd": [sp] * 5, **{a: [cmp] * 5 for a in P.H5_COMPARATORS}}
    pts = [{"knob": "main", "value": 1.0, "lift": 1.0, "neg_bwt_top1": 0.0, "collateral_kl": 0.0001}]
    out = P.score_p3_h5(
        arms, me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=P.B1_DORMANCY_CELL_NAMES[0],
        pareto_points_by_arm={"loreft_r1": [pts] * 5, "loreft_r4": [pts] * 5},
    )
    assert out["dominance"]["loreft_r1"]["mode"] == "trained_point" and out["dominance"]["loreft_r1"]["n_dominated"] == 0
    assert out["dominance"]["loreft_r4"]["mode"] == "matched_current_task_lift" and out["dominance"]["loreft_r4"]["n_dominated"] == 5


# ---------------------------------------------------------------------------
# P3-15: stratified T0 distillation data
# ---------------------------------------------------------------------------


def _toy_on_off() -> tuple[torch.Tensor, torch.Tensor, list[int], torch.Tensor, torch.Tensor]:
    # 3 skills, skill-major rows; skill k has 2 rows of length 4, row r of skill k has (k + 2) content tokens.
    rows, masks, skills = [], [], []
    for k in range(3):
        for r in range(2):
            u = torch.full((4, 2), float(10 * k + r))
            m = torch.zeros(4, dtype=torch.bool)
            m[: min(4, k + 2)] = True
            rows.append(u)
            masks.append(m)
            skills.append(k)
    u_off = torch.arange(5 * 4 * 2, dtype=torch.float32).reshape(5, 4, 2) + 1000.0
    m_off = torch.ones(5, 4, dtype=torch.bool)
    return torch.stack(rows), torch.stack(masks), skills, u_off, m_off


def test_p3_15_every_skill_and_off_dorm_get_their_budget() -> None:
    u_on, m_on, sk, u_off, m_off = _toy_on_off()
    u_d, info = P.stratified_t0_distill_coords(u_on, m_on, sk, u_off, m_off, seed=42, num_skills=3, tokens_per_skill=5, off_tokens=6)
    # available per skill: 2*2=4, 2*3=6, 2*4=8 content tokens
    assert info["per_skill_available"] == {"0": 4, "1": 6, "2": 8}
    assert info["per_skill_tokens"] == {"0": 4, "1": 5, "2": 5}
    assert info["off_dorm_tokens"] == 6 and info["off_dorm_available"] == 20
    assert u_d.shape == (4 + 5 + 5 + 6, 2) and info["n_tokens"] == 20
    first = u_d[:, 0]
    assert int(((first >= 0) & (first < 10)).sum()) == 4  # skill 0
    assert int(((first >= 10) & (first < 20)).sum()) == 5  # skill 1
    assert int(((first >= 20) & (first < 30)).sum()) == 5  # skill 2
    assert int((first >= 1000).sum()) == 6  # off_dorm is never crowded out
    assert "S3=5/8" in P.distill_info_log_line(info)


def test_p3_15_seeded_and_per_seed() -> None:
    u_on, m_on, sk, u_off, m_off = _toy_on_off()
    a, _ = P.stratified_t0_distill_coords(u_on, m_on, sk, u_off, m_off, seed=1, num_skills=3, tokens_per_skill=5, off_tokens=6)
    b, _ = P.stratified_t0_distill_coords(u_on, m_on, sk, u_off, m_off, seed=1, num_skills=3, tokens_per_skill=5, off_tokens=6)
    c, _ = P.stratified_t0_distill_coords(u_on, m_on, sk, u_off, m_off, seed=2, num_skills=3, tokens_per_skill=5, off_tokens=6)
    assert torch.equal(a, b)
    assert not torch.equal(a[-6:], c[-6:])  # the off_dorm slice changes with the seed
    with pytest.raises(ValueError):
        P.stratified_t0_distill_coords(u_on, m_on, sk[:-1], u_off, m_off, seed=1, num_skills=3)


# ---------------------------------------------------------------------------
# P3-14: the off-topic training forward is checked like the on-topic one
# ---------------------------------------------------------------------------


def test_p3_14_nonfinite_off_topic_logits_skip_the_step() -> None:
    g2 = _load_script("run_p3_suite_b_gemma2")
    from llm_efe_picbreeder.grafting import TailForwardOutput

    class _Cache:
        batch_size = 4
        hidden_at_hook = torch.zeros(4, 3, 8)
        content_mask = torch.ones(4, 3, dtype=torch.bool)
        base_log_probs = torch.zeros(4, 2, 5)
        valid_last_k_mask = torch.ones(4, 2, dtype=torch.bool)

        def slice_batch(self, idx: Any) -> "_Cache":
            return self

    class _Runner:
        final_logit_softcapping = 30.0

        def forward_tail(self, h: torch.Tensor, c: Any, **kw: Any) -> Any:
            n = h.shape[0]
            fill = float("nan") if kw.get("last_k") is not None else 0.0  # only the off-topic forward is bad
            lg = torch.full((n, 2, 5), fill) + 0.0 * h.sum()
            return TailForwardOutput(logits=lg, deeper_hidden=None, final_hidden=None, sliced_positions=None, sliced_mask=None)

    class _Ad(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
            return h + self.w

    pack = {
        "cache": _Cache(),
        "pred_pos": torch.zeros(4, 2, dtype=torch.long),
        "pred_valid": torch.ones(4, 2, dtype=torch.bool),
        "target_ids": torch.zeros(4, 2, dtype=torch.long),
    }
    out = g2.train_loreft_task(_Ad(), _Runner(), pack, {"cache": _Cache()}, steps=3, batch_size=4)
    assert out["skipped_steps"] == 3 and sum(out["skipped_reasons"].values()) == 3

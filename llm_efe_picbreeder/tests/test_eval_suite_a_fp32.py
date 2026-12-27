"""Suite A: the static arms that are not told the skill, their reading at the graft's lift, and the checks.

No pretrained model is loaded.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from llm_efe_picbreeder.grafting.baselines_graft import StaticSteeringBaseline

PKG_ROOT = Path(__file__).resolve().parents[1]
D = 6


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    name = "_eval_suite_a_fp32"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / "eval_suite_a_fp32.py")
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _pack(skills: list[int]) -> dict[str, Any]:
    h = torch.ones((len(skills), 3, D))
    cache = SimpleNamespace(hidden_at_hook=h, content_mask=torch.ones((len(skills), 3), dtype=torch.bool),
                            h_norm=h.norm(dim=-1, keepdim=True), batch_size=len(skills))
    return {"cache": cache, "skills": torch.tensor(skills), "sec_skills": torch.full((len(skills),), -1), "is_decoy": torch.zeros(len(skills), dtype=torch.bool)}


def _steer() -> StaticSteeringBaseline:
    return StaticSteeringBaseline(torch.eye(D)[:3], rho=0.1)


def test_a_labeled_arm_uses_the_skill_of_each_prompt_and_a_label_free_one_does_not(mod: ModuleType) -> None:
    pack = _pack([0, 2])
    base = pack["cache"].hidden_at_hook
    step = 0.1 * math.sqrt(D)  # rho times the norm of a row of ones
    labeled = mod.static_apply(_steer(), "caa_labeled", pack) - base
    assert labeled[0, 0].tolist() == pytest.approx([step, 0, 0, 0, 0, 0]) and labeled[1, 0].tolist() == pytest.approx([0, 0, step, 0, 0, 0])
    blend = mod.static_apply(_steer(), "caa_blend", pack) - base
    assert torch.allclose(blend[0], blend[1]) and blend[0, 0].tolist() == pytest.approx([step / math.sqrt(3)] * 3 + [0, 0, 0])
    assert torch.allclose(mod.static_apply(_steer(), "clamp_blend", pack) - base, blend)
    best = mod.static_apply(_steer(), "caa_best", pack, vector=1) - base
    assert best[0, 0].tolist() == pytest.approx([0, step, 0, 0, 0, 0]) and torch.allclose(best[0], best[1])
    with pytest.raises(ValueError, match="needs the index"):
        mod.static_apply(_steer(), "caa_best", pack)


def _records(mod: ModuleType, scale: float, lifts: list[float]) -> list[dict[str, Any]]:
    """KL = scale * lift^2 at each lift, for strengths 1, 2, ..."""
    return [mod.proto_mod.pareto_record(arm="a", knob="strength_mult", value=float(i + 1), lift=v, forget_kl=None, collateral_kl=scale * v * v)
            for i, v in enumerate(lifts)]


def test_the_kl_is_read_between_points_as_a_power_of_the_lift(mod: ModuleType) -> None:
    recs = _records(mod, 2.0, [0.01, 0.02, 0.08])
    assert mod.kl_at_lift(recs, 0.04)[0] == pytest.approx(2.0 * 0.04**2)
    assert math.isnan(mod.kl_at_lift(recs, 0.005)[0])
    kl, status = mod.kl_at_lift(recs, 0.2)
    assert kl == pytest.approx(2.0 * 0.08**2) and status == mod.proto_mod.MATCHED_LIFT_TOP_BOUND


def _results(mod: ModuleType, factor: float, *, check_kl: float = 1.0, leak: float = 1e-7) -> dict[str, Any]:
    """Graft KL = lift^2; every static arm has ``factor`` times that at equal lift, within +-10%."""
    out = {}
    for model in ("gemma3_1b", "gemma2_2b"):
        grafts = {str(s): {"lift": 0.02 + 0.001 * i, "kl": (0.02 + 0.001 * i) ** 2 * (0.9 + 0.05 * i), "leak": leak} for i, s in enumerate((42, 137, 256, 512, 1024))}
        sweeps = {a: _records(mod, factor, [0.001, 0.01, 0.05]) for a in mod.ARMS}
        for p in sweeps["caa_labeled"]:
            p["value"] = {1.0: 0.25, 2.0: 1.0, 3.0: 2.0}[p["value"]]
        for p in sweeps["caa_labeled"]:
            if model == "gemma2_2b" and p["value"] in mod.CHECK_KL:
                p["collateral_kl"] = mod.CHECK_KL[p["value"]] * check_kl
        out[model] = {"sweeps": sweeps, "grafts": grafts, "controls": {c: {} for c in mod.CONTROLS}, "best_vector": {"index": 0, "val_lifts": [0.1]}}
    return out


@pytest.mark.parametrize(("factor", "decision"), [(2.0, "supported"), (20.0, "refuted"), (5.0, "undecided")])
def test_the_primary_reading_follows_the_interval_against_five(mod: ModuleType, factor: float, decision: str) -> None:
    results = _results(mod, factor)
    out = mod.analyze(results)
    assert out["all_checks_hold"]
    pooled = out["full_lift"][mod.PRIMARY_ARM]["pooled"]
    assert pooled["n"] == 10 and pooled["decision"] == decision and pooled["ratio"] == pytest.approx(factor, rel=0.1)
    # at half the lift the static arm is read lower on its curve (KL as lift squared), the graft stays where it is
    assert out["half_lift"][mod.PRIMARY_ARM]["pooled"]["ratio"] == pytest.approx(factor / 4.0, rel=0.1)
    assert set(out["holm_of_the_other_label_free_arms"]) == {"caa_best", "clamp_blend"}
    assert "Checks" in mod.report(out, results)


def test_a_failed_check_withholds_the_result(mod: ModuleType) -> None:
    for bad in (_results(mod, 2.0, check_kl=1.1), _results(mod, 2.0, leak=1e-5)):
        out = mod.analyze(bad)
        assert not out["all_checks_hold"] and "full_lift" not in out
        assert "no result is read" in mod.report(out, bad)


def test_a_bound_from_above_the_curve_cannot_support(mod: ModuleType) -> None:
    assert mod.decide([0.5, 2.0], bounded_above=False) == "supported"
    assert mod.decide([0.5, 2.0], bounded_above=True) == "undecided"
    assert mod.decide([6.0, 9.0], bounded_above=True) == "refuted"
    assert mod.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}


def test_the_strengths_and_settings(mod: ModuleType) -> None:
    assert mod.MULTS[0] == 2.0**-8 and mod.MULTS[-1] == 4.0 and len(mod.MULTS) == 11
    for model in mod.MODELS:
        p = mod.load_protocol(model)
        assert p.eval_dtype == "float32"
    with pytest.raises(SystemExit):
        mod.main(["--num-threads", "24"])


def test_the_lift_of_an_atom_is_averaged_over_all_prompts_and_by_skill(mod: ModuleType) -> None:
    spec = importlib.util.spec_from_file_location("_atom_breakdown", PKG_ROOT / "scripts" / "run_suite_a_atom_breakdown.py")
    assert spec is not None and spec.loader is not None
    breakdown = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(breakdown)
    out = breakdown.per_skill(torch.tensor([1.0, 3.0, -1.0, 1.0]), torch.tensor([0, 0, 1, 1]), 2)
    assert out == {"all": 1.0, "by_skill": [2.0, 0.0]}
    with pytest.raises(SystemExit):
        breakdown.main(["--num-threads", "24"])

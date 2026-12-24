"""Rescoring of stored Track 2B sweeps: rebuilt programs, checks before results, and the clause under both readings."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from test_track2b_protocol import _CharTokenizer, _evaluator, _if_program

from llm_efe_picbreeder.substrates.track2b_dsl import ExecValidityConfig, ProgramInnovationTracker, render_program_phenotype

PKG_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rescore() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_rescore_sweeps", PKG_ROOT / "scripts" / "rescore_track2b_constant_sweeps.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cfg() -> dict[str, Any]:
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "phase6_track2b_dsl_full_input.yaml").read_text(encoding="utf-8"))
    cfg["audits"].update(sweep_steps=5, sweep_top_k_elites_per_seed=1, sweep_max_params_per_elite=2)
    cfg["experiment"]["seeds"] = [1, 2, 3]
    return cfg


def _runs(rescore: ModuleType, cfg: dict[str, Any]) -> tuple[dict[str, Any], Any]:
    """Stored runs of two arms made with the function of the runner; the text of Cascading is too long, that of the null is not."""
    ast = _if_program(ProgramInnovationTracker())
    n = len(_CharTokenizer().encode(render_program_phenotype(ast)[0]))
    runs: dict[str, Any] = {}
    for arm, limit in (("cascading_ast_stitch", n - 40), ("random_ast_null", 10_000)):
        ev = _evaluator(exec_validity_config=ExecValidityConfig(len_max=limit), length_before_truncation=True)
        rep = rescore.phase6.run_theta_const_sweeps([ast], ev, max_params_per_elite=2, num_steps=5, delta_radius=cfg["audits"]["sweep_delta_radius"], fixed_view_names=True)
        run = {"arm": arm, "macro_library": {"macros": []}, "top1_elites": [{"ast_dict": ast.to_dict()}], "theta_sweeps": {"per_sweep_fact_r": rep["per_sweep_fact_r"]}}
        runs[arm] = ({s: run for s in cfg["experiment"]["seeds"]}, ev)
    return runs, ast


def test_stored_sweeps_are_returned_and_the_clause_is_read_both_ways(rescore: ModuleType) -> None:
    cfg = _cfg()
    made, _ = _runs(rescore, cfg)
    runs = {arm: r for arm, (r, _) in made.items()}
    runs["cascading_ast_stitch"] = {s: {**r, "arm": "flat"} for s, r in runs["cascading_ast_stitch"].items()}  # no macro library to rebuild
    units = {arm: {s: rescore.rescore_run(r, made[arm][1], cfg) for s, r in by_seed.items()} for arm, by_seed in runs.items()}
    result = json.loads(json.dumps(rescore.analyze(units, runs, cfg)))
    assert result["all_checks_hold"], result["checks"]
    casc = result["arms"]["cascading_ast_stitch"]
    assert casc["zero_because"]["length"] == 6 and casc["registered"] == [0.0] * 3
    clause = result["clause"]["random_ast_null"]
    assert clause["registered"]["mean_is_higher"] is False
    assert clause["by_execution"]["a_mean"] == pytest.approx(clause["by_execution"]["b_mean"])  # the same program in both arms
    assert clause["by_execution"]["lead_shown"] is False
    text = rescore.report(result)
    assert "as registered" in text and "by execution" in text

    # A stored value that is not returned withholds the result.
    wrong = copy.deepcopy(runs)
    wrong["random_ast_null"][2]["theta_sweeps"]["per_sweep_fact_r"][0] += 0.05
    result = rescore.analyze(units, wrong, cfg)
    assert not result["all_checks_hold"] and "clause" not in result and "no result is read" in rescore.report(result)


def test_an_arm_whose_swept_programs_were_not_stored_gets_no_mean(rescore: ModuleType) -> None:
    cfg = _cfg()
    cfg["audits"]["sweep_top_k_elites_per_seed"] = 3
    made, ast = _runs(rescore, cfg)
    run = {**made["random_ast_null"][0][1], "arm": "direct_goal_ast"}
    run["theta_sweeps"] = {"per_sweep_fact_r": run["theta_sweeps"]["per_sweep_fact_r"] + [0.3, 0.4]}  # of programs that are gone
    expected = rescore.expected_sweeps(run, cfg)
    assert (expected["programs"], expected["complete"], expected["active"], expected["count_agrees"]) == (1, False, 2, True)
    # Runs written since the programs are recorded need no guess.
    run["swept_programs_json"] = [json.dumps(ast.to_dict())] * 2
    assert rescore.expected_sweeps(run, cfg)["complete"] is True


def test_a_lead_needs_every_seed_and_an_interval_above_zero(rescore: ModuleType) -> None:
    assert rescore.comparison([0.6, 0.7, 0.65], [0.5, 0.6, 0.55])["lead_shown"] is True
    assert rescore.comparison([0.9, 0.7, 0.4], [0.5, 0.6, 0.55])["lead_shown"] is False

"""Track 2B: sweeps judged by execution, readings beside the gates, operands kept by the search, and burst reproduction.

A stub encoder with a character tokenizer replaces the language model, so no model is loaded.
"""

from __future__ import annotations

import dataclasses
import json
import random
from typing import Any

import pytest
import torch
from test_track2b_protocol import _config, _CharTokenizer, _evaluator, _if_program, phase6  # noqa: F401

from llm_efe_picbreeder.diagnostics.h4_gates import null_pass_rate
from llm_efe_picbreeder.engine.branching_archive import SymmetricConceptArchive
from llm_efe_picbreeder.substrates.track2b_dsl import (
    ExecValidityConfig,
    OUTPUT_NODE_ID,
    ProgramAST,
    ProgramASTConfig,
    ProgramEdge,
    ProgramInnovationTracker,
    ProgramNode,
    ProgramOp,
    ProgramSpeciator,
    create_initial_program_ast,
    crossover_program_ast,
    render_program_phenotype,
    reproduce_program_population,
)
from llm_efe_picbreeder.substrates.track2b_dsl.program_ast import OP_ARITY, mutate_op, mutate_toggle_or_prune


def _two_input_program(op: ProgramOp, *, second_input: bool = True) -> ProgramAST:
    """``z = op(x, y)``; without ``second_input`` the edge from ``y`` is switched off."""
    nodes = {1: ProgramNode(1, ProgramOp.INPUT_X), 2: ProgramNode(2, ProgramOp.INPUT_Y), 3: ProgramNode(3, op)}
    nodes[OUTPUT_NODE_ID] = ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT)
    edges = {1: ProgramEdge(1, 3, "arg0", 1), 2: ProgramEdge(2, 3, "arg1", 2), 3: ProgramEdge(3, OUTPUT_NODE_ID, "out", 3)}
    edges[2].enabled = second_input
    return ProgramAST(1, nodes, edges)


# --- Sweeps -----------------------------------------------------------------------------------------------------------


def test_a_sweep_that_is_too_long_only_is_read_by_execution(phase6: Any) -> None:  # noqa: F811
    ast = _if_program(ProgramInnovationTracker())
    n_full = len(_CharTokenizer().encode(render_program_phenotype(ast)[0]))

    def sweep(len_max: int) -> dict[str, Any]:
        ev = _evaluator(exec_validity_config=ExecValidityConfig(len_max=len_max), length_before_truncation=True)
        return phase6.run_theta_const_sweeps([ast], ev, max_params_per_elite=2, num_steps=5, fixed_view_names=True)

    free, limited = sweep(10_000), sweep(n_full - 40)
    assert free["sweeps_zero_for_length"] == 0 and limited["sweeps_zero_for_length"] == 2
    assert limited["per_sweep_fact_r"] == [0.0, 0.0]  # the registered reading keeps its zeros
    assert [r["zero_because"] for r in limited["per_sweep"]] == ["length", "length"]
    # Without the length term nothing depends on the limit.
    assert limited["mean_fact_r_by_execution"] == pytest.approx(free["mean_fact_r"]) and free["mean_fact_r"] > 0.0
    assert [r["fact_r_by_execution"] for r in free["per_sweep"]] == free["per_sweep_fact_r"]


# --- Audit of one run --------------------------------------------------------------------------------------------------


def test_the_audit_reads_the_concept_of_the_niche_and_all_five_shifts(phase6: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    tracker = ProgramInnovationTracker()
    ast = _if_program(tracker)
    ev = _evaluator()
    full = ev.audit_multiview_v5([ast, ast], render_mode="ast_and_trace", concept_idx=[0, 1])
    of_niche, best = full["v5_u_detail_of_concept"], int(full["best_concept_idx"][0])
    assert of_niche[best] == pytest.approx(float(full["v5_u_detail"][0]), abs=1e-6)
    assert of_niche[1 - best] < of_niche[best]
    with pytest.raises(ValueError, match="1 concepts for 2 programs"):
        ev.audit_multiview_v5([ast, ast], render_mode="ast_and_trace", concept_idx=[0])

    # A program that is constant at the fourth shift only: the archive would refuse it, the gate does not see it.
    real = phase6.execute_program_ast
    monkeypatch.setattr(phase6, "execute_program_ast", lambda a, **kw: dataclasses.replace(real(a, **kw), is_degenerate=kw["delta_s"] == 3))
    archive = SymmetricConceptArchive(slots_per_niche=1)
    archive.insert(
        ast, concept_idx=1 - best, concept_label="niche", u_detail_eot=0.5, margin_eot=0.5, u_eot_sd=0.5, bald_score=0.0, generation=0,
        z_white=torch.tensor([1.0, 0.0, 0.0]), text=render_program_phenotype(ast)[0], r_nat=0.0, sae_scores=torch.tensor([0.5, 0.4]),
    )
    cfg = _config("phase6_track2b_dsl_full_input.yaml")
    cfg["audits"].update(sweep_steps=3, sweep_top_k_elites_per_seed=1, sweep_max_params_per_elite=1)
    population = [ast, create_initial_program_ast(tracker, random.Random(1))]
    rec = phase6.audit_single_run(
        arm="random_ast_null", seed=42, archive=archive, final_population=population, winner_history_z=[], evaluator=ev,
        macro_library=None, cfg=cfg, extra_meta={},
    )
    assert rec["metrics"]["final_pop_degenerate_rate"] == 0.0 and rec["metrics"]["final_pop_degenerate_rate_five_shifts"] == 1.0
    elite = rec["top1_elites"][0]
    assert elite["v5_audited_concept_idx"] == best != elite["concept_idx"]
    assert elite["v5_u_detail_niche_concept"] == pytest.approx(of_niche[1 - best], abs=1e-6)
    assert rec["metrics"]["valid_niches_on_niche_concept"] == float(of_niche[1 - best] > 0.0)
    # What is needed to score again without a new search.
    assert [json.loads(p) for p in rec["final_population_json"]] == [a.to_dict() for a in population]
    assert [json.loads(p) for p in rec["swept_programs_json"]] == [ast.to_dict()]


# --- Summary and report -------------------------------------------------------------------------------------------------


def test_the_report_names_the_failed_clause_and_the_budget_of_the_null(phase6: Any) -> None:  # noqa: F811
    class Metrics(dict[str, Any]):
        def __missing__(self, key: str) -> float:
            return 0.5

    def run(arm: str, seed: int, **extra: Any) -> dict[str, Any]:
        best, null = arm == "cascading_ast_stitch", arm == "random_ast_null"
        m = Metrics(
            valid_occupied_niches_v5=5.0 if null else 9.0, v5_top8_u_detail_eot=0.8 if best else 0.6, archive_degenerate_rate=0.0, final_pop_degenerate_rate=0.0,
            theta_sweep_fact_r=0.9 if null else 0.25 if best else 0.125, zero_english_and_literals_pass=True, **extra,
        )
        evals = 384 if null else 2176
        return {"seed": seed, "metrics": m, "num_bursts": 0, "total_evals": evals, "total_view_forward_passes": evals,
                "cascades": {"burst_top1_retention": {"burst_top1_retention": 1.0}, "outer_cross_concept_cascades": {"num_final_top1_niches": 1, "num_all_time_niches": 1, "total_events": 1},
                             "in_burst_concept_shifts": {"num_events": 0}, "burst_to_burst_chains": {"num_chains": 0}},
                "top1_elites": [{}] * 4, "mdl_live": {"raw_total_nodes": 40 if null else 100}}

    cfg = _config("phase6_track2b_dsl_full_input.yaml")
    bank = {"raw_pos_concepts": 2, "filtered_pos_concepts": 2, "dropped_count": 0}

    def lines(**extra: Any) -> tuple[dict[str, Any], str]:
        runs = {arm: [run(arm, s, **extra) for s in (1, 2, 3, 4, 5)] for arm in phase6.ALL_ARMS}
        summary = phase6.aggregate_benchmark(runs, {"models": {}}, bank, cfg, 1.0)
        return summary, "\n".join(phase6.descriptive_gate_lines(summary))

    summary, text = lines()
    go = summary["go_nogo"]
    assert go["verdict"] == "CONDITIONAL_GO" and go["failed_gates"] == ["fact_r_strictly_exceeds_random_ast"]  # the verdict itself is unchanged
    assert go["all_registered_clauses_met"] is False and go["random_null_has_equal_budget"] is False
    assert "`fact_r_strictly_exceeds_random_ast`" in text and "`384`" in text and "`2176`" in text and "19% of comparisons" in text
    assert "judged by execution" not in text  # runs stored without that reading
    casc, null = summary["arms"]["cascading_ast_stitch"]["metrics"], summary["arms"]["random_ast_null"]["metrics"]
    assert (casc["programs_in_top8_mean"]["mean"], null["programs_in_top8_mean"]["mean"]) == (8.0, 5.0)
    assert (casc["mean_expanded_nodes"]["mean"], null["mean_expanded_nodes"]["mean"]) == (25.0, 10.0)
    assert "judged by execution" in lines(theta_sweep_fact_r_by_execution=0.5, theta_sweeps_zero_for_length=1.0)[1]


def test_null_pass_rate_of_a_count_of_wins() -> None:
    assert null_pass_rate(5) == pytest.approx(6 / 32) and null_pass_rate(10) == pytest.approx(56 / 1024)


# --- Subtractions and moduli keep both inputs -----------------------------------------------------------------------------


@pytest.mark.parametrize("op", [ProgramOp.ADD, ProgramOp.MUL])
def test_an_operation_with_one_input_does_not_become_a_subtraction(op: ProgramOp) -> None:
    def ops(second_input: bool, **kwargs: Any) -> set[ProgramOp]:
        seen = set()
        for seed in range(80):
            ast = _two_input_program(op, second_input=second_input)
            mutate_op(ast, random.Random(seed), **kwargs)
            seen.add(ast.nodes[3].op)
        return seen

    both = {ProgramOp.SUB, ProgramOp.MOD_SAFE}
    assert ops(False) & both  # registered behavior
    assert not ops(False, guard_operands=True) & both
    assert ops(True, guard_operands=True) & both  # with both inputs the change stays allowed


def test_an_edge_is_not_switched_on_behind_an_incomplete_operation() -> None:
    def program() -> ProgramAST:
        """``z = x + y`` with the edge from ``y`` off; ``y`` is replaced by ``x - (nothing)``."""
        ast = _two_input_program(ProgramOp.ADD, second_input=False)
        ast.nodes[4] = ProgramNode(4, ProgramOp.SUB)
        ast.edges[2] = ProgramEdge(4, 3, "arg1", 2, enabled=False)
        ast.edges[4] = ProgramEdge(1, 4, "arg0", 4)
        return ast

    def enabled(**kwargs: Any) -> bool:
        out = False
        for seed in range(60):
            ast = program()
            mutate_toggle_or_prune(ast, random.Random(seed), **kwargs)
            out |= 2 in ast.edges and ast.edges[2].enabled
        return out

    assert enabled() and not enabled(guard_operands=True)


def test_crossover_does_not_give_a_one_input_addition_the_operation_of_the_other_parent() -> None:
    fit, other = _two_input_program(ProgramOp.ADD, second_input=False), _two_input_program(ProgramOp.SUB)

    def ops(**kwargs: Any) -> set[ProgramOp]:
        children = [crossover_program_ast(fit, other, random.Random(s), ProgramInnovationTracker(), score_a=1.0, score_b=0.0, **kwargs) for s in range(40)]
        assert all([e.role for e in c.incoming_edges(3)] == ["arg0"] for c in children)  # the inputs are those of the fitter parent
        return {c.nodes[3].op for c in children}

    assert ops() == {ProgramOp.ADD, ProgramOp.SUB}  # registered behavior
    assert ops(guard_operands=True) == {ProgramOp.ADD}


def test_a_gene_switched_on_by_crossover_does_not_join_an_incomplete_part() -> None:
    fit = _two_input_program(ProgramOp.ADD, second_input=False)
    fit.nodes[4] = ProgramNode(4, ProgramOp.SUB)  # ``x - (nothing)`` behind the edge that is off
    fit.edges[2] = ProgramEdge(4, 3, "arg1", 2, enabled=False)
    fit.edges[4] = ProgramEdge(1, 4, "arg0", 4)

    def switched_on(**kwargs: Any) -> bool:
        children = [crossover_program_ast(fit, fit.clone(), random.Random(s), ProgramInnovationTracker(), score_a=1.0, score_b=0.0, **kwargs) for s in range(40)]
        return any(c.edges[2].enabled for c in children)

    assert switched_on() and not switched_on(guard_operands=True)


@pytest.mark.parametrize("guard", [False, True])
def test_a_search_with_the_guard_leaves_only_sums_and_products_with_one_input(guard: bool) -> None:
    cfg = ProgramASTConfig(max_nodes=16, insert_macro_rate=0.0, toggle_or_prune_rate=0.5, guard_operands=guard)
    incomplete: set[ProgramOp] = set()
    for seed in range(2):
        rng, tracker, species = random.Random(seed), ProgramInnovationTracker(), ProgramSpeciator(cfg)
        pop = [create_initial_program_ast(tracker, rng, generation=0, max_nodes=16, max_depth=6) for _ in range(16)]
        for generation in range(1, 21):
            species.speciate(pop, rng)
            pop = reproduce_program_population(pop, [rng.random() for _ in pop], list(range(16)), 16, tracker, rng, config=cfg, generation=generation)
            incomplete |= {a.nodes[n].op for a in pop for n in a.active_node_ids() if len(a.incoming_edges(n)) < OP_ARITY[a.nodes[n].op]}
    both = {ProgramOp.ADD, ProgramOp.MUL}
    assert incomplete == both if guard else incomplete > both


# --- Reproduction inside a burst --------------------------------------------------------------------------------------------


def test_bursts_reproduce_with_their_own_rates_and_hold_each_elite_once(phase6: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    cfg = ProgramASTConfig(max_nodes=14, max_depth=6, weight_mutate_rate=0.08, weight_sigma=0.20, const_mutate_rate=0.4)
    seen: list[ProgramASTConfig] = []
    real = phase6.reproduce_program_population
    monkeypatch.setattr(phase6, "reproduce_program_population", lambda *a, config, **kw: seen.append(config) or real(*a, config=config, **kw))
    rng = random.Random(0)

    def burst_generation(**kwargs: Any) -> tuple[Any, list[ProgramAST], list[ProgramAST]]:
        seen.clear()
        hooks, _, _ = phase6.build_program_ast_hooks(_evaluator(), cfg, enable_stitch=False, **kwargs)
        pop = hooks.init_population(8, rng)
        pop = hooks.mutate_burst(pop[0], 8, rng)
        reproduce = hooks.reproduce_burst or hooks.reproduce  # as the engine chooses
        elites = [p.clone() for p in pop[:2]]
        return hooks, elites, reproduce(pop, [1.0 - 0.1 * i for i in range(8)], 8, rng, elitism=2, injected_genomes=elites)

    hooks, _, _ = burst_generation()
    assert hooks.reproduce_burst is None  # registered: the outer reproduction serves the burst as well
    assert seen[0].const_mutate_rate == 0.4 and seen[0].elitism == 2  # on top of the two injected copies

    hooks, elites, nxt = burst_generation(configured_burst_operators=True)
    assert seen[0].const_mutate_rate == 0.75 and seen[0].weight_mutate_rate == 0.08 and seen[0].elitism == 0
    assert len(nxt) == 8 and nxt[0].to_dict()["nodes"] == elites[0].to_dict()["nodes"]

    for kwargs, weights in (({}, (0.30, 0.25)), ({"configured_burst_operators": True}, (0.08, 0.20))):
        hooks, elites, _ = burst_generation(**kwargs)
        seen.clear()
        hooks.make_burst_feedback(elites[0], elites, rng, n_children=1, n_crossovers=2)
        assert (seen[0].weight_mutate_rate, seen[0].weight_sigma) == weights


def test_stored_configurations_do_not_set_the_new_keys() -> None:
    for name in ("phase6_track2b_dsl", "phase6_track2b_dsl_10seed", "phase6_track2b_dsl_l8", "phase6_track2b_dsl_full_input", "phase6_track2b_dsl_random_full_budget"):
        cfg = _config(f"{name}.yaml")
        assert "guard_operands" not in cfg["substrate"] and "configured_burst_operators" not in cfg["evolution"]

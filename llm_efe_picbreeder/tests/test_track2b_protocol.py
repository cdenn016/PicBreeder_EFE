"""Track 2B protocol: input length, crossover inputs and fixed names along a constant sweep.

A stub encoder with a character tokenizer replaces the language model, so no model is loaded.
"""

from __future__ import annotations

import importlib.util
import random
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Sequence

import pytest
import torch
import yaml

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
    Track2BAlphaEoTEvaluator,
    create_initial_program_ast,
    crossover_program_ast,
    execute_program_ast,
    mutate_split_edge,
    render_program_phenotype,
    reproduce_program_population,
    validate_program_ast,
)
from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

PKG_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def phase6() -> ModuleType:
    name = "_track2b_protocol_phase6"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / "run_phase6_track2b_dsl.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _config(name: str) -> dict[str, Any]:
    return yaml.safe_load((PKG_ROOT / "configs" / name).read_text(encoding="utf-8"))


class _CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text if ch != " "]


class _StubEncoder:
    """Encodes the first ``max_length`` characters, as the real encoder cuts the token list."""

    device, dtype, sae = "cpu", torch.float32, None

    def __init__(self) -> None:
        self.tokenizer = _CharTokenizer()
        self.calls: list[list[str]] = []

    def precompute_prefix_kv(self, prefix_text: str) -> str:
        return prefix_text

    def encode_batch(self, texts: Sequence[str], *, max_length: int, **_: Any) -> SimpleNamespace:
        self.calls.append(list(texts))
        ids = [self.tokenizer.encode(t)[:max_length] for t in texts]
        res = torch.stack([torch.bincount(torch.tensor(i) % 6, minlength=6).float() for i in ids])  # (B, 6)
        return SimpleNamespace(
            pooled_residual=res,
            sae_pooled=res[:, :3] / 10.0,
            content_lengths=torch.tensor([len(i) for i in ids]),
            dark_matter=None,
            hidden_at_hook=None,
            content_mask=None,
        )


def _evaluator(**kwargs: Any) -> Track2BAlphaEoTEvaluator:
    bank = CuratedConceptBank(
        pos_sae_indices=torch.tensor([0, 1]),
        pos_scales=torch.ones(2),
        pos_frequencies=torch.full((2,), 0.1),
        pos_top_tokens=[["a"], ["b"]],
        neg_sae_indices=torch.tensor([2]),
        neg_scales=torch.ones(1),
    )
    ref = torch.randn((24, 6), generator=torch.Generator().manual_seed(0))
    white = FrozenWhiteningProjection(r_rogue=1, d_out=3).fit(ref)
    return Track2BAlphaEoTEvaluator(_StubEncoder(), bank, white, **kwargs)  # type: ignore[arg-type]


def _if_program(tracker: ProgramInnovationTracker) -> ProgramAST:
    """``z = (t > 0 ? sin(x) : 0.7*y) + 1.3`` as a program graph."""
    ids = {k: tracker.next_node_id() for k in ("t", "x", "y", "c", "k", "sin", "mul", "if", "add")}
    ops = {
        "t": ProgramOp.INPUT_T, "x": ProgramOp.INPUT_X, "y": ProgramOp.INPUT_Y, "c": ProgramOp.CONST, "k": ProgramOp.CONST,
        "sin": ProgramOp.SIN, "mul": ProgramOp.MUL, "if": ProgramOp.IF_GT, "add": ProgramOp.ADD,
    }
    const = {"c": 0.7, "k": 1.3}
    nodes = {ids[k]: ProgramNode(ids[k], op, const.get(k, 1.0)) for k, op in ops.items()}
    nodes[OUTPUT_NODE_ID] = ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT)
    wires = [
        ("x", "sin", "arg0"), ("c", "mul", "arg0"), ("y", "mul", "arg1"), ("t", "if", "cond"), ("sin", "if", "then"),
        ("mul", "if", "else"), ("if", "add", "arg0"), ("k", "add", "arg1"),
    ]
    edges: dict[int, ProgramEdge] = {}
    for src, dst, role in [(ids[a], ids[b], r) for a, b, r in wires] + [(ids["add"], OUTPUT_NODE_ID, "out")]:
        innov = tracker.get_edge_innovation(src, dst, role)
        edges[innov] = ProgramEdge(src, dst, role, innov)
    ast = ProgramAST(tracker.next_genome_id(), nodes, edges)
    validate_program_ast(ast)
    return ast


# --- Input length -----------------------------------------------------------------------------------


def test_length_penalty_sees_the_tokens_before_the_cut() -> None:
    ast = _if_program(ProgramInnovationTracker())
    text, _ = render_program_phenotype(ast)
    n_full = len(_CharTokenizer().encode(text))
    limits = ExecValidityConfig(len_max=n_full - 10)
    cut = n_full - 20  # the limit lies above the cut, as len_max 160 lay above max_length 128

    fixed = _evaluator(max_length=cut, exec_validity_config=limits).evaluate_asts([ast])
    assert fixed["input_truncated"] == [True]
    assert int(fixed["content_lengths"][0]) > limits.len_max
    assert float(fixed["r_nat_pre_nll"][0]) < 0.0

    registered = _evaluator(max_length=cut, exec_validity_config=limits, length_before_truncation=False)
    out = registered.evaluate_asts([ast])
    assert int(out["content_lengths"][0]) == cut and float(out["r_nat_pre_nll"][0]) == 0.0
    assert out["input_truncated"] == [True]  # recorded in either case


def test_input_statistics_are_recorded_and_reset() -> None:
    ast = _if_program(ProgramInnovationTracker())
    ev = _evaluator()
    out = ev.evaluate_asts([ast])
    assert out["input_truncated"] == [False]
    assert ev.input_stats == {"programs_encoded": 1, "programs_truncated": 0, "max_tokens": out["input_tokens"][0]}
    ev.clear_caches()
    assert ev.input_stats["programs_encoded"] == 0


def test_configurations_select_the_protocol(phase6: ModuleType) -> None:
    new = _config("phase6_track2b_dsl_full_input.yaml")
    limits = ExecValidityConfig(**new["exec_validity"])
    assert new["teacher"]["length_before_truncation"] is True
    assert new["teacher"]["max_length"] > 2 * limits.len_max
    assert new["substrate"]["crossover_keeps_fitter_inputs"] is True
    assert new["audits"]["sweep_fixed_view_names"] is True
    for name in ("phase6_track2b_dsl.yaml", "phase6_track2b_dsl_l8.yaml", "phase6_track2b_dsl_10seed.yaml"):
        old = _config(name)
        assert old["teacher"]["max_length"] == 128 and "length_before_truncation" not in old["teacher"]
        assert "exec_validity" not in old and "crossover_keeps_fitter_inputs" not in old["substrate"]
        assert "sweep_fixed_view_names" not in old["audits"]
        assert old["experiment"]["output_dir"] != new["experiment"]["output_dir"]
    # Apart from these keys the design is the registered one.
    base = _config("phase6_track2b_dsl.yaml")
    del new["exec_validity"], new["teacher"]["length_before_truncation"]
    del new["substrate"]["crossover_keeps_fitter_inputs"], new["audits"]["sweep_fixed_view_names"]
    for key in ("rebase_unimproved_bursts", "rescore_frontier_from_mean"):
        assert new["evolution"].pop(key) is False and key not in base["evolution"]
    assert new["evolution"].pop("register_burst_feedback") is True and "register_burst_feedback" not in base["evolution"]
    new["teacher"]["max_length"] = 128
    new["experiment"].update({k: base["experiment"][k] for k in ("name", "output_dir")})
    assert new == base


def test_run_record_and_report_carry_the_truncation(phase6: ModuleType) -> None:
    tracker = ProgramInnovationTracker()
    asts = [_if_program(tracker), create_initial_program_ast(tracker, random.Random(1))]
    ev = _evaluator(max_length=60)
    archive = SymmetricConceptArchive(slots_per_niche=1)
    for c, ast in enumerate(asts):
        text, _ = render_program_phenotype(ast)
        archive.insert(
            ast, concept_idx=c, concept_label=f"c{c}", u_detail_eot=0.5, margin_eot=0.5, u_eot_sd=0.5, bald_score=0.0,
            generation=0, z_white=torch.nn.functional.one_hot(torch.tensor(c), 3).float(), text=text, r_nat=0.0,
            sae_scores=torch.tensor([0.5, 0.4]),
        )
    cfg = _config("phase6_track2b_dsl_full_input.yaml")
    cfg["audits"].update(sweep_steps=3, sweep_top_k_elites_per_seed=1, sweep_max_params_per_elite=1)
    rec = phase6.audit_single_run(
        arm="random_ast_null", seed=42, archive=archive, final_population=asts, winner_history_z=[], evaluator=ev,
        macro_library=None, cfg=cfg, extra_meta={},
    )
    assert len(rec["top1_elites"]) == 2
    cut = [e["input_truncated"] for e in rec["top1_elites"]]
    assert cut == [e["input_tokens"] > 60 for e in rec["top1_elites"]] and any(cut)
    assert rec["input_lengths"]["elites_truncated"] == sum(cut)
    assert rec["input_lengths"]["programs_truncated"] >= sum(cut)
    summary = {"arms": {a: {"input_lengths_per_seed": [None]} for a in phase6.ALL_ARMS}}
    assert phase6.input_length_report_lines(summary) == []  # runs written before the record existed
    summary["arms"]["random_ast_null"]["input_lengths_per_seed"] = [rec["input_lengths"]]
    assert any("programs cut" in line for line in phase6.input_length_report_lines(summary))


# --- Crossover --------------------------------------------------------------------------------------


def _filled_slots(ast: ProgramAST) -> set[tuple[int, str]]:
    active = ast.active_node_ids()
    return {(e.out_id, e.role) for e in ast.edges.values() if e.enabled and e.out_id in active and e.in_id in active}


def _split_clone(ast: ProgramAST, tracker: ProgramInnovationTracker, role: str) -> ProgramAST:
    """Clone of ``ast`` in which the edge that feeds argument ``role`` has been split."""
    for seed in range(200):
        clone = ast.clone(new_genome_id=tracker.next_genome_id())
        mutate_split_edge(clone, random.Random(seed), tracker)
        if any(e.role == role and not e.enabled for e in clone.edges.values()):
            return clone
    raise AssertionError(f"no split of an edge with role {role}")


@pytest.mark.parametrize("role", ["cond", "then", "else"])
def test_child_computes_what_the_fitter_parent_computes(role: str) -> None:
    tracker = ProgramInnovationTracker()
    fit = _if_program(tracker)
    other = _split_clone(fit, tracker, role)
    want = execute_program_ast(fit).seq_16
    assert (execute_program_ast(other).seq_16 == want).all()  # a split does not change the program

    def children(keep: bool) -> list[ProgramAST]:
        return [
            crossover_program_ast(fit, other, random.Random(s), tracker, score_a=1.0, score_b=0.0, keep_fitter_inputs=keep)
            for s in range(20)
        ]

    for child in children(True):
        validate_program_ast(child)
        assert (execute_program_ast(child).seq_16 == want).all()
        assert _filled_slots(child) == _filled_slots(fit)
    # The registered operator drops the input in every child.
    assert all(_filled_slots(child) < _filled_slots(fit) for child in children(False))


def test_swapped_branches_of_the_other_parent_do_not_cost_an_input() -> None:
    tracker = ProgramInnovationTracker()
    fit = _if_program(tracker)
    other = fit.clone(new_genome_id=tracker.next_genome_id())
    for e in other.edges.values():
        e.role = {"then": "else", "else": "then"}.get(e.role, e.role)
    for seed in range(20):
        child = crossover_program_ast(fit, other, random.Random(seed), tracker, score_a=1.0, score_b=0.0)
        assert _filled_slots(child) == _filled_slots(fit)


@pytest.mark.parametrize("tie", [False, True])
def test_no_input_of_the_first_parent_is_lost_in_evolved_populations(tie: bool) -> None:
    rng, tracker = random.Random(5), ProgramInnovationTracker()
    cfg = ProgramASTConfig(max_nodes=14, max_depth=6, insert_macro_rate=0.0)
    speciator = ProgramSpeciator(cfg)
    pop = [create_initial_program_ast(tracker, rng, max_nodes=14) for _ in range(12)]
    speciator.speciate(pop, rng)
    for _ in range(15):
        for _ in range(6):
            a, b = rng.sample(pop, 2)
            child = crossover_program_ast(a, b, rng, tracker, score_a=1.0, score_b=1.0 if tie else 0.0, max_nodes=14)
            validate_program_ast(child, max_nodes=14)
            have = {(e.out_id, e.role) for e in child.edges.values() if e.enabled}
            for node_id, role in _filled_slots(a):
                same_op = node_id in child.nodes and child.nodes[node_id].op == a.nodes[node_id].op
                assert not same_op or (node_id, role) in have
        scores = [rng.random() for _ in pop]
        pop = reproduce_program_population(pop, scores, list(range(6)), 12, tracker, rng, config=cfg)
        speciator.speciate(pop, rng)


# --- Constant sweep ---------------------------------------------------------------------------------


def _sources_without_numbers(encoder: _StubEncoder) -> list[set[str]]:
    """Per encoded view, the distinct source parts of the texts after removal of the numbers."""
    number = re.compile(r"\(-[0-9.]+\)|(?<![a-z0-9])[0-9.]+")
    return [{number.sub("#", t.split(" => ")[0]) for t in call} for call in encoder.calls]


def test_a_sweep_changes_only_the_constant_and_the_trace(phase6: ModuleType) -> None:
    ast = _if_program(ProgramInnovationTracker())
    for fixed in (True, False):
        ev = _evaluator()
        rep = phase6.run_theta_const_sweeps([ast], ev, max_params_per_elite=2, num_steps=5, fixed_view_names=fixed)
        assert rep["active_sweeps"] == 2
        distinct = [len(s) for s in _sources_without_numbers(ev.encoder)]  # type: ignore[arg-type]
        assert len(distinct) == 4  # two sweeps of two views each
        assert all(n == 1 for n in distinct) if fixed else all(n > 1 for n in distinct)


def test_fixed_names_are_refused_with_the_cache() -> None:
    ast = _if_program(ProgramInnovationTracker())
    with pytest.raises(ValueError, match="use_cache"):
        _evaluator().evaluate_asts([ast], view_seed=3)

"""Corrections to the search of Paper 2: program crossover, the novelty pool, copies of burst elites, the mutator and reports.

Program graphs, scripted text generators and synthetic scores only. No language model, SAE or stored run is read.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import sys
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Sequence

import pytest
import torch
import yaml

from llm_efe_picbreeder.engine.branching_archive import SymmetricConceptArchive
from llm_efe_picbreeder.engine.cascading_exaptation import (
    Track2BatchEval,
    Track2CascadeLineageTracker,
    Track2CascadingConfig,
    Track2CascadingRunner,
)
from llm_efe_picbreeder.observer.baselines import (
    LlmAsJudgeObserver,
    OnlineWhitenedRffObserver,
    RawUnwhitenedRffObserver,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track1_circuit import concept_routing_dag as track1
from llm_efe_picbreeder.substrates.track2_concept_dag import (
    AtomicLexicon,
    ConceptDAGConfig,
    ConceptInnovationTracker,
    create_initial_dag,
    reproduce_population,
)
from llm_efe_picbreeder.substrates.track2_llm_mutator import build_llm_mutator_hooks
from llm_efe_picbreeder.substrates.track2_llm_mutator.llm_mutator import (
    BaseLLMMutator,
    LLMMutatorConfig,
    PropositionGenome,
    PropositionIDTracker,
)
from llm_efe_picbreeder.substrates.track2b_dsl import program_ast as past
from llm_efe_picbreeder.substrates.track2b_dsl.program_ast import (
    ASTMacroLibrary,
    ProgramAST,
    ProgramASTConfig,
    ProgramInnovationTracker,
    ProgramOp,
    ProgramSpeciator,
    create_initial_program_ast,
    crossover_program_ast,
    extract_ast_macros,
    rebase_ast_to_tracker,
    reproduce_program_population,
    rewrite_ast_with_macros,
    validate_program_ast,
)
from llm_efe_picbreeder.teacher.discrete_eot import NaturalnessConfig
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(2)
PKG_ROOT = Path(__file__).resolve().parents[1]
CORRECTED = ("_corrected", "_full_input", "_reserved_null", "native_archives", "random_full_budget", "judge_whole_prompt", "null_active_nodes")


def _script(stem: str) -> ModuleType:
    name = f"_search_corrections_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{stem}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _source(stem: str) -> str:
    return (PKG_ROOT / "scripts" / f"{stem}.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Crossover of programs
# ---------------------------------------------------------------------------


def _lacks_input(ast: ProgramAST, library: ASTMacroLibrary) -> bool:
    """An active operation has an empty argument slot, or an active macro call lacks an argument."""
    for nid in ast.active_node_ids():
        node = ast.nodes[nid]
        if node.op == ProgramOp.OUTPUT:
            continue
        macro = library.get(node.macro_id) if node.macro_id is not None else None
        slots = len(macro.arg_slots) if macro is not None else past.OP_ARITY[node.op]
        if len({e.role for e in ast.incoming_edges(nid)}) < slots:
            return True
    return False


def _complete_pairs(macros: bool, seeds: int = 3, gens: int = 24, per_gen: int = 10) -> Any:
    """Pairs of complete programs of evolved populations, with the innovation tracker and the macros of their run."""
    for seed in range(seeds):
        rng, tracker, library = random.Random(seed), ProgramInnovationTracker(), ASTMacroLibrary()
        cfg = ProgramASTConfig(insert_macro_rate=0.30 if macros else 0.0)
        speciator = ProgramSpeciator(cfg)
        pop = [create_initial_program_ast(tracker, rng) for _ in range(24)]
        speciator.speciate(pop, rng)
        for gen in range(gens):
            if macros and gen in (4, 12):
                extract_ast_macros(pop[:8], macro_library=library, max_new_macros=3)
                pop[:8] = [rewrite_ast_with_macros(a, library, tracker=tracker) for a in pop[:8]]
            complete = [a for a in pop if not _lacks_input(a, library)]
            for _ in range(per_gen if len(complete) > 1 else 0):
                a, b = rng.sample(complete, 2)
                yield a, b, tracker, library, rng.randrange(2**31)
            scores = [rng.random() for _ in pop]
            pop = reproduce_program_population(pop, scores, list(range(8)), 24, tracker, rng, macro_library=library, config=cfg)
            speciator.speciate(pop, rng)


@pytest.mark.parametrize("macros", [False, True])
@pytest.mark.parametrize("score_b", [0.0, 1.0], ids=["fitter_parent", "equal_scores"])
def test_a_child_of_two_complete_programs_is_complete(macros: bool, score_b: float) -> None:
    lost, registered, n = 0, 0, 0
    for a, b, tracker, library, seed in _complete_pairs(macros):
        child = crossover_program_ast(a, b, random.Random(seed), tracker, score_a=1.0, score_b=score_b)
        validate_program_ast(child)
        lost += _lacks_input(child, library)
        old = crossover_program_ast(a, b, random.Random(seed), tracker, score_a=1.0, score_b=score_b, keep_fitter_inputs=False)
        registered += _lacks_input(old, library)
        n += 1
    assert n > 500 and lost == 0
    assert registered > 0.1 * n  # the registered operator loses inputs often


@pytest.mark.parametrize("macros", [False, True])
def test_a_burst_elite_mates_at_equal_scores_without_losing_an_input(macros: bool) -> None:
    """The two share no gene but the output, so that the limit on the nodes cuts the part of the second parent."""
    joined, n = 0, 0
    for a, b, tracker, library, seed in _complete_pairs(macros, seeds=2):
        elite = rebase_ast_to_tracker(a, tracker)
        for first, second in ((elite, b), (b, elite)):
            child = crossover_program_ast(first, second, random.Random(seed), tracker, score_a=1.0, score_b=1.0)
            validate_program_ast(child)
            assert not _lacks_input(child, library)
            joined += not child.active_node_ids() <= first.active_node_ids()
            n += 1
    assert joined > 0.05 * n  # whole parts of the second parent are still inherited


def test_a_node_keeps_the_operation_that_fits_the_kept_inputs() -> None:
    """One parent has made a binary operation of the inserted identity node; the fitter parent has not."""
    changed = 0
    for seed in range(60):
        rng, tracker = random.Random(seed), ProgramInnovationTracker()
        fit = create_initial_program_ast(tracker, rng)
        assert past.mutate_split_edge(fit, rng, tracker)
        other = fit.clone(new_genome_id=tracker.next_genome_id())
        node = next(n for n in other.nodes.values() if n.op == ProgramOp.IDENTITY)
        constant = tracker.next_node_id()
        other.nodes[constant] = past.ProgramNode(constant, ProgramOp.CONST, 0.5)
        node.op = ProgramOp.ADD
        past._add_edge(other, constant, node.node_id, "arg1", tracker)
        child = crossover_program_ast(fit, other, random.Random(seed), tracker, score_a=1.0, score_b=0.0)
        assert child.nodes[node.node_id].op == ProgramOp.IDENTITY
        # The fitter binary operation keeps both of its inputs.
        child = crossover_program_ast(other, fit, random.Random(seed), tracker, score_a=1.0, score_b=0.0)
        assert child.nodes[node.node_id].op == ProgramOp.ADD and len(child.incoming_edges(node.node_id)) == 2
        changed += 1
    assert changed == 60


def test_the_registered_crossover_and_its_random_draws_are_unchanged() -> None:
    digest = hashlib.sha256()
    for seed in range(2):
        rng, tracker, library = random.Random(seed), ProgramInnovationTracker(), ASTMacroLibrary()
        cfg = ProgramASTConfig(crossover_keeps_fitter_inputs=False)
        speciator = ProgramSpeciator(cfg)
        pop = [create_initial_program_ast(tracker, rng) for _ in range(12)]
        speciator.speciate(pop, rng)
        for gen in range(10):
            if gen == 4:
                extract_ast_macros(pop[:8], macro_library=library)
                pop[:4] = [rewrite_ast_with_macros(a, library, tracker=tracker) for a in pop[:4]]
            scores = [rng.choice((0.2, 0.7)) for _ in pop]
            pop = reproduce_program_population(pop, scores, list(range(6)), 12, tracker, rng, macro_library=library, config=cfg)
            speciator.speciate(pop, rng)
            digest.update(json.dumps([a.to_dict() for a in pop], sort_keys=True).encode())
        digest.update(repr(rng.random()).encode())
    assert digest.hexdigest()[:16] == "1023f94fa71541e6"  # computed before the correction


# ---------------------------------------------------------------------------
# Scores of the novelty pool
# ---------------------------------------------------------------------------

DIM, NUM_CONCEPTS = 16, 6
WHITENING = FrozenWhiteningProjection(r_rogue=2, d_out=8, eta_shrinkage=0.10).fit(
    torch.randn((80, DIM), generator=torch.Generator().manual_seed(19), dtype=torch.float64)
)
WORDS = (
    "amber birch cedar delta ember fjord grove heron inlet juniper kestrel lagoon meadow nectar orchard pebble quarry river"
).split()


def _evaluate(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
    """Scores that depend on the text alone, through a hash; the two views differ by an amount of their own."""
    b, v = len(texts), int(eot_views)
    raw = torch.zeros((b, v, DIM))  # (B, V, d)
    s_pos, s_neg = torch.full((b, v, NUM_CONCEPTS), 0.05), torch.full((b, v, 2), 0.30)
    nll = torch.zeros(b)
    for i, text in enumerate(texts):
        g = torch.Generator().manual_seed(zlib.crc32(text.encode()))
        u = torch.rand(4, generator=g)
        raw[i] = torch.randn(DIM, generator=g) + u[3] * torch.randn((v, DIM), generator=g)
        s_pos[i, :, int(u[0] * NUM_CONCEPTS)] = 0.2 + 0.7 * u[1]
        nll[i] = 3.0 + 1.8 * u[2]  # a third lies above the cap of 4.2
    margin = s_pos.max(dim=-1).values - s_neg.max(dim=-1).values
    return Track2BatchEval(
        texts=list(texts), raw_residuals=raw, z_white=WHITENING.transform(raw, dtype=torch.float32), s_pos=s_pos, s_neg=s_neg,
        u_broad_views=margin, margin_views=margin, u_detail_views=s_pos - 0.30, best_concept_idx=s_pos.mean(dim=1).argmax(dim=-1),
        concept_labels=tuple(f"c{i}" for i in range(NUM_CONCEPTS)), r_nat_pre_nll=torch.zeros(b), num_views=v,
        tail_nll_fn=lambda idx: nll[torch.tensor(list(idx), dtype=torch.long)], naturalness_config=NaturalnessConfig(nu_lo=1.6, nu_hi=4.2),
    )


def _sentences(op_name: str, suffixes: Sequence[str], rng: random.Random) -> list[str]:
    return [f"The {' '.join(rng.sample(WORDS, rng.randint(11, 16)))}." for _ in suffixes]


def _runner(observer: Any, **overrides: Any) -> Track2CascadingRunner:
    settings: dict[str, Any] = dict(
        seed=5, outer_gens=14, outer_pop=10, outer_parents=4, branch_interval=4, tail_nll_top_k=5, max_frontier_size=40, max_bursts=2,
        min_burst_gen=2, burst_cooldown=4, burst_gens=3, burst_pop=6, burst_parents=3, burst_trigger_threshold=0.02)
    settings.update(overrides)
    mutator = BaseLLMMutator(config=LLMMutatorConfig(use_prefix_kv_cache=False), generate_fn=_sentences)
    hooks, _ = build_llm_mutator_hooks(mutator)
    return Track2CascadingRunner(Track2CascadingConfig(**settings), hooks, _evaluate, observer, clade_observer_factory=lambda s: _observer("frozen", s))


def _observer(kind: str, seed: int = 1) -> Any:
    if kind == "raw":
        return RawUnwhitenedRffObserver(embed_dim=DIM, num_features=48, seed=seed)
    if kind == "online":
        return OnlineWhitenedRffObserver(initial_whitening=WHITENING, refit_every=5, num_features=48, seed=seed)
    return WhitenedBatchRffBlrObserver(whitening=WHITENING, num_features=48, seed=seed)


def _errors_of_the_pool(kind: str, monkeypatch: pytest.MonkeyPatch, **settings: Any) -> list[float]:
    """Pool score minus the score that the observer gives the same text now; the observer does not learn."""
    observer = _observer(kind)
    monkeypatch.setattr(observer, "update", lambda *args, **kwargs: {})
    runner = _runner(observer, **settings)
    runner.run()
    runner._rescore_frontier()  # the last generation, and burst elites, which enter with a score of zero
    out = []
    for entry in runner.archive.frontier_pool:
        batch = _evaluate([entry.text])
        now = observer.score(batch.raw_residuals, r_nat=torch.tensor([entry.r_nat]), alpha_nat=runner.cfg.alpha_nat)
        out.append(entry.bald_score - float(now.score[0]))
    assert len(out) >= 30 and any(e.r_nat < 0.0 for e in runner.archive.frontier_pool) == (runner.cfg.min_r_nat < -1.0)
    return out


@pytest.mark.parametrize("kind", ["frozen", "raw", "online"])
@pytest.mark.parametrize("min_r_nat", [-1e-6, -5.0])
def test_a_pool_entry_keeps_its_score_while_the_observer_does_not_learn(kind: str, min_r_nat: float, monkeypatch: pytest.MonkeyPatch) -> None:
    errors = _errors_of_the_pool(kind, monkeypatch, min_r_nat=min_r_nat)
    assert max(abs(e) for e in errors) < 1e-5


def test_the_stored_rescoring_raises_older_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    errors = _errors_of_the_pool("frozen", monkeypatch, rescore_frontier_from_mean=True)
    assert min(errors) > -1e-5 and sum(errors) / len(errors) > 0.1


def test_a_judge_of_texts_does_not_rescore_the_pool() -> None:
    judge = object.__new__(LlmAsJudgeObserver)
    archive = SymmetricConceptArchive()
    genome = PropositionGenome(genome_id=1, text="A text.")
    archive.insert(genome, concept_idx=0, concept_label="c0", u_detail_eot=0.1, margin_eot=-1.0, u_eot_sd=0.0, bald_score=0.7, generation=0,
                   raw_views=torch.ones(2, DIM), text="A text.")
    runner = SimpleNamespace(cfg=Track2CascadingConfig(), observer=judge, archive=archive)
    Track2CascadingRunner._rescore_frontier(runner)  # type: ignore[arg-type]  # a call of the judge would fail here
    assert archive.frontier_pool[0].bald_score == 0.7
    proxy = _script("run_phase2_observer_ablation")._ObserverTelemetryProxy
    for inner, expected in ((judge, False), (_observer("raw"), True)):
        assert proxy(inner, regime="x", whitening=WHITENING, run_state={}).scores_embeddings is expected


def test_configurations_name_the_corrected_settings() -> None:
    count = {"run_phase2_observer_ablation": 1, "run_phase3_sae_eot_ablation": 1, "run_phase3b_deepity_cure": 1, "run_phase5b_tier2_and_horizon": 1,
             "run_phase6_track2b_dsl": 3}
    for stem, n in count.items():  # without the key a run repeats a stored one
        assert _source(stem).count('.get("rescore_frontier_from_mean", True)') == n
    for stem in ("run_phase3b_deepity_cure", "run_phase5b_tier2_and_horizon", "run_phase6_track2b_dsl"):  # the phases with bursts
        assert _source(stem).count('.get("register_burst_feedback", False)') == 1
    assert _source("run_phase5b_tier2_and_horizon").count('.get("retry_own_request", False)') == 2
    names = [p for phase in ("2", "3", "3b", "5b", "6") for p in (PKG_ROOT / "configs").glob(f"phase{phase}_*.yaml")]
    assert sum(p.stem.endswith(CORRECTED) for p in names) == 9
    for path in names:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        new = path.stem.endswith(CORRECTED + ("_10seed",))  # the unrun 10-seed presets carry the corrections too
        evolutions = [cfg["evolution"]] if "evolution" in cfg else [cfg[k]["evolution"] for k in ("exp_a_horizon", "exp_b_tier2")]
        assert all(e.get("rescore_frontier_from_mean") is (False if new else None) for e in evolutions), path.name
        bursts = path.stem.startswith(("phase3b", "phase5b", "phase6"))
        assert all(e.get("register_burst_feedback") is (True if new and bursts else None) for e in evolutions), path.name
        assert cfg.get("mutator", {}).get("retry_own_request") is (True if new and "5b" in path.stem else None), path.name


def _flat(node: Any, prefix: str = "") -> dict[str, Any]:
    return {k2: v2 for k, v in node.items() for k2, v2 in _flat(v, f"{prefix}{k}.").items()} if isinstance(node, dict) else {prefix[:-1]: node}


@pytest.mark.parametrize("name,parent,changed", [
    ("phase3_sae_eot_ablation_native_archives", "phase3_sae_eot_ablation_corrected",
     {"audit.common_archive": False, "regimes": ["full_curated_sae_eot", "no_eot_single_view"]}),
    ("phase6_track2b_dsl_random_full_budget", "phase6_track2b_dsl_full_input", {"evolution.random_null_samples_per_seed": 2176}),
    ("phase2_observer_ablation_judge_whole_prompt", "phase2_observer_ablation_corrected",
     {"experiment.regimes": ["full_frozen_batchbald", "llm_as_judge"], "observers.llm_judge_whole_history_items": True}),
])
def test_the_supplementary_runs_differ_from_their_parent_only_as_stated(name: str, parent: str, changed: dict[str, Any]) -> None:
    new, old = (_flat(yaml.safe_load((PKG_ROOT / "configs" / f"{n}.yaml").read_text(encoding="utf-8"))) for n in (name, parent))
    folders = {"experiment.output_dir", "naive_zscore_corpus.moments_cache"}
    differ = {k: new.get(k) for k in new.keys() | old.keys() if new.get(k) != old.get(k)}
    assert {k: v for k, v in differ.items() if k not in folders} == changed and "experiment.output_dir" in differ
    assert all(name.split("_ablation_")[-1].split("_dsl_")[-1] in str(new[k]) for k in folders & differ.keys())


# ---------------------------------------------------------------------------
# Unmutated copies of a burst elite
# ---------------------------------------------------------------------------


def _is_copy(genome: Any) -> bool:
    return bool(getattr(genome, "_is_elitism_clone", False))


def test_a_copy_of_a_burst_elite_is_not_an_outer_cascade() -> None:
    lineage = Track2CascadeLineageTracker()
    source = PropositionGenome(genome_id=1, text="a")
    elite = PropositionGenome(genome_id=2, text="b", parents=(1,))
    copy, copy_of_copy = (PropositionGenome(genome_id=g, text="b", parents=(g - 1,)) for g in (3, 4))
    for g in (copy, copy_of_copy):
        setattr(g, "_is_elitism_clone", True)
    child = PropositionGenome(genome_id=5, text="c", parents=(4,))
    lineage.register_initial([source])
    lineage.register_burst_elite(elite, source_genome_id=1, target_concept="c0", burst_id=7, generation=1)
    for generation, genome in enumerate((copy, copy_of_copy, child), start=2):
        lineage.register_offspring([genome], generation)

    def admit(genome: PropositionGenome) -> dict[str, list[tuple[str, str]]]:
        return lineage.record_niche_admission(genome, concept_label="c1", u_detail_eot=0.5, margin_eot=0.5, generation=5)

    for genome in (copy, copy_of_copy):
        record = lineage.get(genome.genome_id)
        assert record is not None and (record.is_burst_refined, record.burst_id, record.cascade_source_concept) == (True, 7, "c0")
        assert admit(genome) == {"outer_cascades": [], "in_burst_shifts": [("c0", "c1")]}
    assert not lineage.outer_cross_edges
    # A changed descendant of the copy still counts, and a copy of a genome without a burst is an ordinary offspring.
    assert not lineage.is_burst_refined(5) and admit(child)["outer_cascades"] == [("c0", "c1")]
    plain = PropositionGenome(genome_id=6, text="a", parents=(1,))
    setattr(plain, "_is_elitism_clone", True)
    lineage.register_offspring([plain], 6)
    assert not lineage.is_burst_refined(6) and lineage.get_burst_tags(6) == frozenset()


def test_every_substrate_marks_its_unmutated_copies() -> None:
    rng, lexicon, dag_tracker = random.Random(0), AtomicLexicon.default(), ConceptInnovationTracker()
    dags = [create_initial_dag(lexicon, dag_tracker, rng) for _ in range(4)]
    new_dags = reproduce_population(dags, [4.0, 3.0, 2.0, 1.0], [0, 1, 2, 3], 8, dag_tracker, lexicon, rng, config=ConceptDAGConfig(elitism=2))
    assert [_is_copy(g) for g in new_dags] == [True] * 2 + [False] * 6
    assert not _is_copy(new_dags[0].clone())  # a mutated clone of a copy is no copy

    ast_tracker = ProgramInnovationTracker()
    asts = [create_initial_program_ast(ast_tracker, rng) for _ in range(4)]
    new_asts = reproduce_program_population(asts, [4.0, 3.0, 2.0, 1.0], [0, 1, 2, 3], 8, ast_tracker, rng, config=ProgramASTConfig(elitism=2))
    assert [_is_copy(g) for g in new_asts] == [True] * 2 + [False] * 6

    mutator = BaseLLMMutator(config=LLMMutatorConfig(use_prefix_kv_cache=False), generate_fn=lambda op, suffixes, r: ["broken"] * len(suffixes))
    hooks, _ = build_llm_mutator_hooks(mutator)
    texts = hooks.init_population(4, rng)
    new_texts = hooks.reproduce(texts, [4.0, 3.0, 2.0, 1.0], 6, rng, elitism=2)
    assert all(_is_copy(g) for g in new_texts)  # two elites, and four children whose text failed twice
    assert {g.text for g in new_texts} <= {g.text for g in texts}

    data = track1.make_synthetic_teacher_dataset(n_points=32, m_concepts=4, d_epi=8)
    neat, tracker = track1.Track1EvolutionConfig().to_neat_config(), track1.InnovationTracker(initial_node_id=data.num_inputs + 1)
    circuits = [track1.create_initial_track1_genome(data.num_inputs, 1, tracker, rng) for _ in range(4)]
    new = track1.reproduce_track1_population(circuits, [4.0, 3.0, 2.0, 1.0], [0, 1, 2, 3], 8, neat, tracker, rng)
    assert [_is_copy(g) for g in new] == [True] * 2 + [False] * 6


def test_the_injected_copy_of_a_program_elite_keeps_its_burst() -> None:
    evaluator = SimpleNamespace(register_and_realize_batch=lambda pop, macro_library=None: [])
    hooks, _, _ = _script("run_phase6_track2b_dsl").build_program_ast_hooks(evaluator, ProgramASTConfig(), enable_stitch=False)
    rng, lineage = random.Random(0), Track2CascadeLineageTracker()
    pop = hooks.init_population(8, rng)
    lineage.register_initial(pop)
    elite = hooks.rebase_burst_elite(pop[0].clone(), pop[0], generation=1, burst_id=0)
    lineage.register_burst_elite(elite, source_genome_id=pop[0].genome_id, target_concept="c0", burst_id=0, generation=1)
    new = hooks.reproduce(pop[1:5], [1.0, 2.0, 3.0, 4.0], 8, rng, generation=2, injected_genomes=[elite.clone()])
    lineage.register_offspring(new, 2)
    assert new[0].genome_id != elite.genome_id and new[0].structural_hash() == elite.structural_hash()
    assert lineage.is_burst_refined(new[0].genome_id) and not any(lineage.is_burst_refined(g.genome_id) for g in new[1:])


# ---------------------------------------------------------------------------
# Descendants of the genomes that a burst adds to the next generation
# ---------------------------------------------------------------------------


def _describe(ast: ProgramAST) -> str:
    """Concept from the operations of a program and strength from its constants, so that a child inherits most of its score."""
    nodes = [ast.nodes[i] for i in sorted(ast.active_node_ids())]
    operations = "".join(sorted(str(n.op) for n in nodes))
    return f"{zlib.crc32(operations.encode()) % NUM_CONCEPTS}|{sum(n.const_val or 0.0 for n in nodes):.4f}|{len(nodes)}"


def _evaluate_programs(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
    batch = _evaluate(texts, eot_views=eot_views)
    batch.s_pos[:] = 0.05
    for i, (concept, constants, size) in enumerate(t.split("|") for t in texts):
        batch.s_pos[i, :, int(concept)] = 0.6 + 0.3 * math.tanh(float(constants) / 12.0) + 0.002 * int(size)
    margin = batch.s_pos.max(dim=-1).values - batch.s_neg.max(dim=-1).values
    batch.u_broad_views = batch.margin_views = margin
    batch.u_detail_views, batch.best_concept_idx = batch.s_pos - 0.30, batch.s_pos.mean(dim=1).argmax(dim=-1)
    return batch


def _program_search(register: bool) -> tuple[Track2CascadingRunner, Any, dict[int, tuple[int, ...]], list[Any]]:
    """A search with bursts and the hooks of phase 6: runner, result, parents of every genome, and the populations."""
    evaluator = SimpleNamespace(register_and_realize_batch=lambda pop, macro_library=None: [_describe(a) for a in pop])
    hooks, _, _ = _script("run_phase6_track2b_dsl").build_program_ast_hooks(evaluator, ProgramASTConfig(), enable_stitch=False)
    parents: dict[int, tuple[int, ...]] = {}
    populations: list[Any] = []
    realize, feedback = hooks.realize_batch, hooks.make_burst_feedback

    def record(genomes: list[ProgramAST]) -> list[ProgramAST]:
        parents.update({g.genome_id: tuple(g.parents) for g in genomes})
        return genomes

    def realize_and_record(genomes: list[ProgramAST]) -> list[str]:
        populations.append([(g.genome_id, g.structural_hash()) for g in genomes])
        return realize(record(genomes))

    hooks.realize_batch = realize_and_record
    hooks.make_burst_feedback = lambda *args, **kwargs: record(feedback(*args, **kwargs))
    cfg = Track2CascadingConfig(
        seed=0, outer_gens=24, outer_pop=24, outer_parents=8, branch_interval=5, tail_nll_gate_enabled=False, max_bursts=4, min_burst_gen=3,
        burst_cooldown=4, burst_gens=4, burst_pop=16, burst_parents=4, burst_trigger_threshold=0.02, burst_inject_children=4,
        burst_inject_crossovers=2, register_burst_feedback=register)
    runner = Track2CascadingRunner(cfg, hooks, _evaluate_programs, _observer("frozen"), clade_observer_factory=lambda s: _observer("frozen", s))
    return runner, runner.run(), parents, populations


def test_descendants_of_burst_feedback_carry_the_tag_of_the_burst() -> None:
    runner, result, parents, populations = _program_search(True)
    elites = {b.refined_genome_id: b.target_concept for b in result.burst_records if b.refined_genome_id != b.source_genome_id}
    assert len(elites) >= 2

    def tags(genome_id: int) -> set[str]:
        seen: set[int] = set()
        stack = [genome_id]
        while stack:
            gid = stack.pop()
            if gid not in seen:
                seen.add(gid)
                stack.extend(parents.get(gid, ()))
        return {concept for gid, concept in elites.items() if gid in seen}

    assert all(record.ancestry_burst_tags == tags(gid) for gid, record in result.lineage.records.items())
    # The stored runs made the same search and missed a part of the descendants.
    stored_runner, stored, _, stored_populations = _program_search(False)
    assert stored_populations == populations and stored_runner.rng.getstate() == runner.rng.getstate()
    assert {c: [(e.genome_id, e.u_detail_eot) for e in b] for c, b in stored.archive.niches.items()} == {
        c: [(e.genome_id, e.u_detail_eot) for e in b] for c, b in result.archive.niches.items()}
    missed = [gid for gid, record in stored.lineage.records.items() if record.ancestry_burst_tags != tags(gid)]
    assert len(missed) > 20 and all(stored.lineage.records[gid].ancestry_burst_tags < tags(gid) for gid in missed)
    events = [r.cascade_summary["outer_cross_concept_cascades"]["total_events"] for r in (stored, result)]
    assert events[0] < events[1]


def test_a_hybrid_names_a_burst_elite_only_as_a_real_parent() -> None:
    evaluator = SimpleNamespace(register_and_realize_batch=lambda pop, macro_library=None: [])
    hooks, _, _ = _script("run_phase6_track2b_dsl").build_program_ast_hooks(evaluator, ProgramASTConfig(), enable_stitch=False)
    rng = random.Random(0)
    pop = hooks.init_population(9, rng)
    elite = hooks.rebase_burst_elite(pop[0].clone(), pop[0], generation=1, burst_id=0)  # its nodes have new ids
    hybrids = hooks.make_burst_feedback(elite, pop[1:], rng, n_children=0, n_crossovers=60, include_exact=False, generation=2)
    own = set(elite.nodes) - {elite.output_id}
    named = [elite.genome_id in h.parents for h in hybrids]
    assert 0 < sum(named) < 40 and all(name for name, h in zip(named, hybrids) if own & set(h.nodes))
    assert all(set(h.parents) <= {elite.genome_id} | {g.genome_id for g in pop[1:]} for h in hybrids)


@pytest.mark.parametrize("seed", [2, 3])
def test_the_setting_does_not_change_the_cascades_of_the_text_mutator(seed: int) -> None:
    """Its hooks keep the ids of the feedback genomes, so that phases 3B and 5B lost no descendant."""

    def generate(op: str, suffixes: Sequence[str], rng: random.Random) -> list[str]:
        return [text if rng.random() > 0.45 else "broken" for text in _sentences(op, suffixes, rng)]

    def search(register: bool) -> dict[str, Any]:
        hooks, _ = build_llm_mutator_hooks(BaseLLMMutator(config=LLMMutatorConfig(use_prefix_kv_cache=False), generate_fn=generate))
        cfg = Track2CascadingConfig(
            seed=seed, outer_gens=24, outer_pop=16, outer_parents=5, branch_interval=4, tail_nll_top_k=8, max_bursts=4, min_burst_gen=2, burst_cooldown=4,
            burst_gens=5, burst_pop=12, burst_parents=4, burst_trigger_threshold=0.02, register_burst_feedback=register)
        return Track2CascadingRunner(cfg, hooks, _evaluate, _observer("frozen", seed), clade_observer_factory=lambda s: _observer("frozen", s)).run().cascade_summary

    summary = search(True)
    assert summary == search(False) and summary["outer_cross_concept_cascades"]["total_events"] > 0


# ---------------------------------------------------------------------------
# Failed slots of the batched mutator of phase 5B, and its shared file
# ---------------------------------------------------------------------------

OPS = ("elaborate_detail", "domain_pivot", "local_refine", "conceptual_bridge", "elaborate_detail")
PARENTS = [PropositionGenome(genome_id=100 + i, text=f"The {w} parent sentence number {w} has enough plain words for this short test.") for i, w in enumerate(WORDS[:6])]


def _mutate(own: bool, first: Sequence[str], second: Sequence[str], n: int = 5, seed: int = 0) -> tuple[Any, list[PropositionGenome], list[tuple[list[str], list[str]]]]:
    """``n`` requests to the mutator whose first batch returns ``first`` (and new text for spares), the second ``second``."""
    mutator = _script("run_phase5b_tier2_and_horizon").UnifiedBatchLLMMutator(config=LLMMutatorConfig(retry_own_request=own))
    mutator._unified_pfx_kv = object()
    batches: list[tuple[list[str], list[str]]] = []

    def generate(ops: Sequence[str], suffixes: Sequence[str], **_: Any) -> list[str]:
        given = second if batches else first
        batches.append((list(ops), list(suffixes)))
        return [given[i] if i < len(given) else _good(50 + i) for i in range(len(ops))]

    mutator._generate_unified_batch = generate
    requests = [(op, PARENTS[i], PARENTS[i + 1] if op == "conceptual_bridge" else None) for i, op in enumerate(OPS[:n])]
    return mutator, mutator.apply_batch_mutations(requests, PropositionIDTracker(), random.Random(seed), generation=4), batches


def _good(i: int) -> str:
    return f"The new sentence {WORDS[i % 18]} and {WORDS[(i // 18) % 18]} has enough plain words to pass the filter of the test."


def test_a_failed_slot_is_retried_with_its_own_request() -> None:
    first = [_good(0), "broken", _good(2), PARENTS[4].text, _good(4)]  # the bridge returns its second parent
    mutator, out, batches = _mutate(True, first, [_good(11), _good(13)])
    assert [len(ops) for ops, _ in batches] == [5, 2] and batches[1][0] == ["domain_pivot", "conceptual_bridge"]
    assert batches[1][1] == [batches[0][1][1], batches[0][1][3]]
    assert [g.operator for g in out] == list(OPS) and [g.parents[0] for g in out] == [100, 101, 102, 103, 104]
    assert [out[1].text, out[3].text] == [_good(11), _good(13)]
    stats = mutator.stats_dict()
    assert (stats["total_generated"], stats["total_clean_first_try"], stats["total_retries"], stats["total_fallbacks"]) == (5, 3, 2, 0)
    assert stats["total_spares_used"] == 0 and stats["emitted_op_counts"] == {k: v for k, v in stats["op_counts"].items() if v}


def test_a_retry_that_copies_a_parent_fails() -> None:
    first, second = ["broken", _good(1), "broken"], [PARENTS[0].text, "broken"]
    mutator, out, _ = _mutate(True, first, second, n=3)
    assert [g.operator for g in out] == ["fallback_copy", "domain_pivot", "fallback_copy"]
    assert (out[0].text, out[0].parents) == (PARENTS[0].text, (100,)) and _is_copy(out[0]) and not _is_copy(out[1])
    assert mutator.stats_dict()["total_fallbacks"] == 2 and mutator.stats_dict()["emitted_op_counts"]["fallback_copy"] == 2
    # The stored runs took the copy for a new text.
    mutator, out, _ = _mutate(False, first, second, n=3)
    assert out[0].text == PARENTS[0].text and out[0].operator == "elaborate_detail" and mutator.stats_dict()["total_fallbacks"] == 1


def test_the_stored_mutator_fills_failed_slots_with_spares() -> None:
    first = ["broken", "broken", _good(2), _good(3), _good(4)]
    mutator, out, batches = _mutate(False, first, [])
    assert len(batches) == 1 and len(batches[0][0]) == 7  # two spares of requests drawn at random
    assert {g.text for g in out[:2]} == {_good(55), _good(56)} and sorted(g.operator for g in out[:2]) == sorted(batches[0][0][5:])
    stats = mutator.stats_dict()
    assert stats["total_spares_used"] == 2 and stats["total_clean_first_try"] == 5
    assert {k: stats["emitted_op_counts"].get(k, 0) for k in stats["op_counts"]} != stats["op_counts"]


def test_the_shared_file_is_replaced_only_when_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    phase5b = _script("run_phase5b_tier2_and_horizon")
    path = tmp_path / "shared.pt"
    phase5b.atomic_torch_save(path, {"a": 1})

    def interrupted(payload: Any, target: Path) -> None:
        Path(target).write_bytes(b"part")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupted)
        with pytest.raises(KeyboardInterrupt):
            phase5b.atomic_torch_save(path, {"a": 2})
    assert torch.load(path, weights_only=True) == {"a": 1}
    phase5b.atomic_torch_save(path, {"a": 3})
    assert torch.load(path, weights_only=True) == {"a": 3}
    source = _source("run_phase5b_tier2_and_horizon")
    assert "atomic_torch_save(prep_pt, saved)" in source and source.count("torch.save(") == 1


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def test_the_report_of_phase_6_reads_the_keys_of_the_summary(tmp_path: Path) -> None:
    phase6 = _script("run_phase6_track2b_dsl")

    class Metrics(dict[str, Any]):
        def __missing__(self, key: str) -> float:
            return 0.5

    seeds = (42, 137, 256, 512, 1024, 2048, 3141)
    cascades = {
        "burst_top1_retention": {"burst_top1_retention": 1.0},
        "outer_cross_concept_cascades": {"num_final_top1_niches": 1, "num_all_time_niches": 2, "total_events": 3},
        "in_burst_concept_shifts": {"num_events": 0},
        "burst_to_burst_chains": {"num_chains": 0},
    }

    def run(arm: str, seed: int) -> dict[str, Any]:
        best = arm == "cascading_ast_stitch"
        metrics = Metrics(
            valid_occupied_niches_v5=(9.0 if best else 4.0) + seed % 2, v5_top8_u_detail_eot=0.8 if best else 0.6, archive_degenerate_rate=0.0,
            final_pop_degenerate_rate=0.0, theta_sweep_fact_r={"random_ast_null": 0.9}.get(arm, 0.25 if best else 0.125), zero_english_and_literals_pass=True)
        evals = 100 if seed != 3141 or arm != "flat_ast_branching" else 90
        return {"seed": seed, "metrics": metrics, "cascades": cascades, "num_bursts": 1, "total_evals": evals, "total_view_forward_passes": 2 * evals}

    runs = {arm: [run(arm, s) for s in seeds] for arm in phase6.ALL_ARMS}
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "phase6_track2b_dsl_full_input.yaml").read_text(encoding="utf-8"))
    bank = {"raw_pos_concepts": 2, "filtered_pos_concepts": 2, "dropped_count": 0}
    summary = phase6.aggregate_benchmark(runs, {"models": {}}, bank, cfg, 1.0)
    phase6.write_phase6_report(summary, runs, tmp_path / "report.md", tmp_path / "figure.png")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    diagnosis = text.split("## 6. Scientific Diagnosis")[1]
    assert summary["go_nogo"]["verdict"] == "CONDITIONAL_GO" and "`CONDITIONAL_GO` (`4/6` gates passed)" in diagnosis
    assert "UNKNOWN" not in diagnosis and "N/A" not in diagnosis
    assert "`cascading_ast_stitch` = `9.29 ± 0.49`" in diagnosis and "`random_ast_null` = `0.9000 ± 0.0000`" in diagnosis
    # The intervals are paired-t intervals, and the labels state the number of seeds that was run.
    assert "ootstrap" not in text and "Paired-t 95% CI" in text
    assert "5-Seed" not in text and "7-Seed" in text and "$2^{7}$" in text and "`6/7` seeds exact match" in text


def test_reports_do_not_name_the_random_token_swaps_after_gcg() -> None:
    source = _source("run_phase3b_deepity_cure")
    assert "Discrete GCG" not in source and "GCG Swap" not in source
    assert '("gcg_discrete_swap", "Random Token Swaps")' in source  # the stored key stays


@pytest.mark.parametrize("stem", ["run_phase2_observer_ablation", "run_phase3_sae_eot_ablation", "run_phase3b_deepity_cure",
                                  "run_phase5b_tier2_and_horizon", "run_phase6_track2b_dsl"])
def test_no_report_label_has_a_fixed_number_of_seeds_or_a_bootstrap(stem: str) -> None:
    lines = [line for line in _source(stem).splitlines() if '"' in line and not line.lstrip().startswith("#")]
    for label in ("5-Seed", "5 Seeds", "2^5", "k/5", "ootstrap CI", "ootstrap 95%", "percentile-bootstrap"):
        assert not [line for line in lines if label in line], label

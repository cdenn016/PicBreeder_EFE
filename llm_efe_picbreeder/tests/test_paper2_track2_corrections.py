"""Tests of the corrections of 22 December 2026 to the engine and the concept-graph track of Paper 2.

Covered are bursts without gain, the inputs that mutation and crossover must keep, the words that ``Delta_comp``
subtracts, the common archive of phase 3, the win counts of the phase 2 report, the loss on earlier edits, and the
rescoring of stored runs. No language model is loaded.
"""

from __future__ import annotations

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

from llm_efe_picbreeder.diagnostics.compositional_ufr import ContinualEditStepResult, _aggregate_method_summary
from llm_efe_picbreeder.engine.branching_archive import SymmetricConceptArchive
from llm_efe_picbreeder.engine.cascading_exaptation import (
    Track2BatchEval,
    Track2CascadeLineageTracker,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2RunResult,
    Track2SubstrateHooks,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_concept_dag import concept_dag
from llm_efe_picbreeder.substrates.track2_concept_dag import (
    AtomicLexicon,
    ConceptDAG,
    ConceptDAGConfig,
    ConceptEdge,
    ConceptInnovationTracker,
    ConceptNode,
    ConceptNodeKind,
    ConceptSpeciator,
    DeterministicRealizer,
    create_initial_dag,
    crossover,
    extract_content_words,
    mutate_split_edge,
    mutate_toggle_or_prune,
    reproduce_population,
    validate_dag_invariants,
)
from llm_efe_picbreeder.teacher.discrete_eot import NaturalnessConfig
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(2)
PKG_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = PKG_ROOT / "configs"
SEEDS = (42, 137, 256, 512, 1024)
LEXICON = AtomicLexicon.default()
REALIZER = DeterministicRealizer(LEXICON)


def _script(stem: str) -> ModuleType:
    name = f"_corrections_{stem}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{stem}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _config(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Stand-in for the teacher: scores that depend on the text alone, through a hash
# ---------------------------------------------------------------------------

NUM_CONCEPTS = 6


def _whitening() -> FrozenWhiteningProjection:
    ref = torch.randn((60, 9), generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    return FrozenWhiteningProjection(r_rogue=1, d_out=6, eta_shrinkage=0.10).fit(ref)


WHITENING = _whitening()


class _TextCache:
    """Stand-in for the teacher cache of phase 3."""

    concept_labels = tuple(f"c{i:03d}" for i in range(NUM_CONCEPTS))

    def evaluate_curated(self, texts: Sequence[str], *, num_views: int = 2, need_tail_nll: bool = True, compute_dark_matter: bool = True) -> dict[str, Any]:
        b = len(texts)
        raw = torch.zeros((b, num_views, 9))  # (B, V, d)
        s_pos, s_neg = torch.full((b, num_views, NUM_CONCEPTS), 0.05), torch.full((b, num_views, 2), 0.35)
        nll = torch.zeros(b)
        for i, text in enumerate(texts):
            g = torch.Generator().manual_seed(zlib.crc32(text.encode()))
            u = torch.rand(3, generator=g)
            c = int(u[0] * NUM_CONCEPTS)
            for v in range(num_views):
                raw[i, v] = torch.randn(9, generator=g)
                s_pos[i, v, c] = 0.2 + 0.7 * u[1] - 0.01 * v
            nll[i] = 3.0 + 5.0 * u[2]  # some lie above the cap of 6.5
        margin = s_pos.max(dim=-1).values - s_neg.max(dim=-1).values
        return {
            "texts": list(texts), "raw_residuals": raw, "z_white": WHITENING.transform(raw, dtype=torch.float32), "s_pos": s_pos, "s_neg": s_neg,
            "u_broad_views": margin, "margin_views": margin, "u_detail_views": s_pos - s_neg.max(dim=-1, keepdim=True).values,
            "best_concept_idx": s_pos.mean(dim=1).argmax(dim=-1), "concept_labels": self.concept_labels, "r_nat_pre_nll": torch.zeros(b),
            "num_views": num_views, "content_lengths": torch.full((b,), 12), "dark_matter": torch.zeros(b),
            "tail_nll_fn": (lambda idx: nll[torch.tensor(list(idx), dtype=torch.long)]) if need_tail_nll else None,
            "naturalness_config": NaturalnessConfig(),
        }


# ---------------------------------------------------------------------------
# Bursts without gain
# ---------------------------------------------------------------------------


class _Genome:
    """A genome whose text states its concept and its strength."""

    def __init__(self, genome_id: int, concept: int, strength: float, parents: tuple[int, ...] = ()) -> None:
        self.genome_id, self.concept, self.strength, self.parents = genome_id, concept, strength, parents

    def clone(self) -> _Genome:
        return _Genome(self.genome_id, self.concept, self.strength, self.parents)


def _run_with_bursts(burst_step: float, *, legacy: bool = False) -> Track2RunResult:
    """Two bursts whose texts lie ``burst_step`` above their source; everything else that is written is weaker."""
    counter = iter(range(1, 10_000))

    def child(g: _Genome, step: float) -> _Genome:
        return _Genome(next(counter), g.concept, g.strength + step, (g.genome_id,))

    def rebase(best: _Genome, source: _Genome, *, generation: int, burst_id: int) -> _Genome:
        return _Genome(next(counter), best.concept, best.strength, (source.genome_id,))

    def evaluate(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
        s_pos = torch.full((len(texts), eot_views, 3), 0.05)
        raw = torch.zeros((len(texts), eot_views, 9))
        for i, text in enumerate(texts):
            gid, concept, strength = text.split("|")
            s_pos[i, :, int(concept)] = float(strength)
            raw[i, :] = torch.randn(9, generator=torch.Generator().manual_seed(int(gid)))
        s_neg = torch.full((len(texts), eot_views, 1), 0.04)
        margin = s_pos.max(dim=-1).values - 0.04
        return Track2BatchEval(
            texts=list(texts), raw_residuals=raw, z_white=WHITENING.transform(raw, dtype=torch.float32), s_pos=s_pos, s_neg=s_neg,
            u_broad_views=margin, margin_views=margin, u_detail_views=s_pos - 0.04, best_concept_idx=s_pos.mean(dim=1).argmax(dim=-1),
            concept_labels=("a", "b", "c"), r_nat_pre_nll=torch.zeros(len(texts)), num_views=eot_views)

    hooks = Track2SubstrateHooks(
        init_population=lambda n, rng: [_Genome(next(counter), i % 3, 0.8 - 0.01 * i) for i in range(n)],
        reproduce=lambda parents, scores, n, rng, **_: [child(parents[i % len(parents)], -0.05) for i in range(n)],
        realize_batch=lambda genomes: [f"{g.genome_id}|{g.concept}|{g.strength:.6f}" for g in genomes],
        mutate_burst=lambda source, n, rng, **_: [child(source, burst_step) for _ in range(n)],
        rebase_burst_elite=rebase,
        make_burst_feedback=lambda elite, winners, rng, **_: [child(elite, -0.02)],
    )
    cfg = Track2CascadingConfig(outer_gens=8, outer_pop=6, outer_parents=3, max_bursts=2, min_burst_gen=1, burst_cooldown=2, burst_gens=1,
                                burst_pop=4, burst_parents=2, branch_interval=0, rebase_unimproved_bursts=legacy)
    observer = WhitenedBatchRffBlrObserver(whitening=WHITENING, num_features=16, seed=1, device="cpu")
    return Track2CascadingRunner(cfg, hooks, evaluate, observer).run()


def test_a_burst_without_gain_keeps_its_source_and_is_not_lost() -> None:
    result = _run_with_bursts(-0.03)
    assert [r.u_detail_eot_gain for r in result.burst_records] == [0.0, 0.0]
    assert all(r.refined_genome_id == r.source_genome_id for r in result.burst_records)
    assert not any(rec.is_burst_refined or rec.ancestry_burst_tags for rec in result.lineage.records.values())
    assert result.cascade_summary["burst_top1_retention"]["burst_top1_retention"] == 1.0
    # The stored runs gave the source a new id and counted the same bursts as lost.
    stored = _run_with_bursts(-0.03, legacy=True)
    assert all(r.refined_genome_id != r.source_genome_id for r in stored.burst_records)
    assert stored.cascade_summary["burst_top1_retention"]["burst_top1_retention"] == 0.0


def test_a_burst_with_gain_is_rebased_and_registered_as_before() -> None:
    for legacy in (False, True):
        result = _run_with_bursts(0.05, legacy=legacy)
        assert all(r.u_detail_eot_gain == pytest.approx(0.05, abs=1e-5) for r in result.burst_records)
        assert all(result.lineage.is_burst_refined(r.refined_genome_id) for r in result.burst_records)
        assert result.cascade_summary["burst_top1_retention"]["num_exact_top1"] == 2


@pytest.mark.parametrize("leader, retained", [(3, True), (4, False)])
def test_a_better_descendant_of_an_unimproved_source_counts_as_retained(leader: int, retained: bool) -> None:
    lineage = Track2CascadeLineageTracker()
    family = [_Genome(1, 0, 0.5), _Genome(2, 0, 0.6, (1,)), _Genome(3, 0, 0.7, (2,)), _Genome(4, 0, 0.7)]
    for generation, genome in enumerate(family):
        lineage.register_offspring([genome], generation)
    archive = SymmetricConceptArchive()
    archive.insert(family[leader - 1], concept_idx=0, concept_label="a", u_detail_eot=0.7, margin_eot=0.7, u_eot_sd=0.7, bald_score=0.0, generation=3)
    burst = {"burst_id": 0, "target_concept": "a", "refined_genome_id": 1, "after_u_detail_eot": 0.5}
    assert archive.audit_burst_top1_retention([burst], lineage_tracker=lineage)["num_retained"] == int(retained)


# ---------------------------------------------------------------------------
# Inputs that the graph operators must keep
# ---------------------------------------------------------------------------


def _headless(dag: ConceptDAG) -> bool:
    """An active operator lacks its head noun or subject."""
    optional = {ConceptNodeKind.MOD_OP: "modifier", ConceptNodeKind.REL_OP: "object"}
    return any(
        all(e.role == optional[dag.nodes[nid].kind] for e in dag.incoming_edges(nid, enabled_only=True))
        for nid in dag.active_node_ids()
        if dag.nodes[nid].kind in optional
    )


def _toggled(seed: int, legacy: bool) -> ConceptDAG:
    rng, tracker = random.Random(seed), ConceptInnovationTracker()
    dag = create_initial_dag(LEXICON, tracker, rng)
    for _ in range(3):
        mutate_split_edge(dag, rng, tracker, LEXICON)
    for _ in range(12):
        mutate_toggle_or_prune(dag, rng, legacy_operators=legacy)
    return dag


def test_toggling_and_pruning_keep_heads_and_subjects() -> None:
    assert not any(_headless(_toggled(seed, legacy=False)) for seed in range(60))
    assert any(_headless(_toggled(seed, legacy=True)) for seed in range(60))


def test_toggling_still_removes_optional_inputs() -> None:
    def enabled_modifiers(dag: ConceptDAG) -> int:
        return sum(e.enabled and e.role == "modifier" for e in dag.edges.values())

    changed = 0
    for seed in range(30):
        rng, tracker = random.Random(seed), ConceptInnovationTracker()
        dag = create_initial_dag(LEXICON, tracker, rng)
        before = enabled_modifiers(dag)
        mutate_toggle_or_prune(dag, rng)
        changed += enabled_modifiers(dag) < before
    assert changed > 0


@pytest.mark.parametrize("scores", [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
@pytest.mark.parametrize("splits", [1, 3])
def test_crossing_a_genome_with_its_own_neutral_split_keeps_the_text(scores: tuple[float, float], splits: int) -> None:
    for seed in range(25):
        rng, tracker = random.Random(seed), ConceptInnovationTracker()
        genome = create_initial_dag(LEXICON, tracker, rng)
        split = genome.clone(new_genome_id=tracker.next_genome_id())
        for _ in range(splits):
            mutate_split_edge(split, rng, tracker, LEXICON)
        assert REALIZER.realize(split) == REALIZER.realize(genome)
        child = crossover(genome, split, rng, tracker, score_a=scores[0], score_b=scores[1])
        assert REALIZER.realize(child) == REALIZER.realize(genome)
        validate_dag_invariants(child)


def test_the_stored_crossover_dropped_content_of_the_fitter_parent() -> None:
    changed = 0
    for seed in range(25):
        rng, tracker = random.Random(seed), ConceptInnovationTracker()
        genome = create_initial_dag(LEXICON, tracker, rng)
        split = genome.clone(new_genome_id=tracker.next_genome_id())
        mutate_split_edge(split, rng, tracker, LEXICON)
        child = crossover(genome, split, rng, tracker, score_a=1.0, score_b=0.0, legacy_operators=True)
        changed += REALIZER.realize(child) != REALIZER.realize(genome)
    assert changed > 20


@pytest.mark.parametrize("ties", [False, True])
def test_evolved_genomes_keep_heads_and_subjects(ties: bool) -> None:
    def evolve(legacy: bool) -> list[ConceptDAG]:
        out: list[ConceptDAG] = []
        cfg = ConceptDAGConfig(legacy_operators=legacy)
        for seed in range(3):
            rng, tracker, speciator = random.Random(seed), ConceptInnovationTracker(), ConceptSpeciator(cfg)
            pop = [create_initial_dag(LEXICON, tracker, rng) for _ in range(12)]
            for gen in range(15):
                speciator.speciate(pop, rng)
                scores = [rng.choice((0.2, 0.7)) if ties else rng.random() for _ in pop]
                pop = reproduce_population(pop, scores, list(range(0, 12, 2)), 12, tracker, LEXICON, rng, config=cfg, generation=gen + 1)
                out += pop
        return out

    for dag in evolve(legacy=False):
        validate_dag_invariants(dag)
    assert any(_headless(dag) for dag in evolve(legacy=True))


def test_no_operator_loses_its_head_even_while_it_is_inactive() -> None:
    """A size limit can keep the replacement of a head edge out of a child whose operator is inactive; a later mutation
    could activate that operator."""
    for seed in range(30):
        rng, tracker = random.Random(seed), ConceptInnovationTracker()
        genome = create_initial_dag(LEXICON, tracker, rng)
        split = genome.clone(new_genome_id=tracker.next_genome_id())
        for _ in range(3):
            mutate_split_edge(split, rng, tracker, LEXICON)
        for _ in range(2):
            mutate_toggle_or_prune(split, rng)
        for cut in (1, 2, 3):
            child = crossover(split, genome, rng, tracker, score_a=1.0, score_b=0.0, max_nodes=len(split.nodes) - cut)
            assert [n for n in child.nodes if concept_dag._head_edges(child, n) == []] == []


def test_a_mutation_that_takes_a_head_is_taken_back(monkeypatch: pytest.MonkeyPatch) -> None:
    rng, tracker = random.Random(0), ConceptInnovationTracker()
    dag = next(d for d in (create_initial_dag(LEXICON, tracker, rng) for _ in range(50)) if any(concept_dag._head_edges(d, n) for n in d.nodes))
    text, edges = REALIZER.realize(dag), {i: e.enabled for i, e in dag.edges.items()}

    def _switch_off_heads(genome: ConceptDAG, *_: object, **__: object) -> bool:
        for node in genome.nodes:
            for edge in concept_dag._head_edges(genome, node) or []:
                edge.enabled = False
        return True

    monkeypatch.setattr(concept_dag, "mutate_toggle_or_prune", _switch_off_heads)
    monkeypatch.setattr(concept_dag, "mutate_swap_primitive", lambda *a, **k: False)
    rates = dict(swap_primitive_rate=0.0, salience_mutate_rate=0.0, split_edge_rate=0.0, add_branch_rate=0.0, insert_macro_rate=0.0, toggle_or_prune_rate=1.0)
    concept_dag.mutate_dag(dag, rng, tracker, LEXICON, config=ConceptDAGConfig(**rates))
    assert {i: e.enabled for i, e in dag.edges.items()} == edges and REALIZER.realize(dag) == text


@pytest.mark.parametrize("stem, sections", [("run_phase5b_tier2_and_horizon", 1), ("run_phase6_track2b_dsl", 1)])
def test_longer_and_program_runs_read_the_burst_setting(stem: str, sections: int) -> None:
    text = (PKG_ROOT / "scripts" / f"{stem}.py").read_text(encoding="utf-8")
    assert text.count('.get("rebase_unimproved_bursts", True)') == sections  # without the key a run repeats a stored one


@pytest.mark.parametrize("name, sections", [("phase6_track2b_dsl_full_input", 1), ("phase5b_tier2_and_horizon_reserved_null", 2)])
def test_new_configurations_use_the_corrected_bursts(name: str, sections: int) -> None:
    text = (CONFIGS / f"{name}.yaml").read_text(encoding="utf-8")
    assert text.count("rebase_unimproved_bursts: false") == sections


def _headless_dag() -> ConceptDAG:
    """``<supplied noun> stabilizes a current``: the modifier node has an adjective but no noun."""
    kinds = {1: (ConceptNodeKind.LEAF_PROP, "prop:porous"), 2: (ConceptNodeKind.MOD_OP, None), 3: (ConceptNodeKind.LEAF_ENTITY, "ent:current"),
             4: (ConceptNodeKind.REL_OP, "proc:stabilize")}
    nodes = {0: ConceptNode(0, ConceptNodeKind.ROOT)} | {i: ConceptNode(i, kind, symbol, None, 0.9) for i, (kind, symbol) in kinds.items()}
    edges = [(1, 2, "modifier"), (2, 4, "subject"), (3, 4, "object"), (4, 0, "primary")]
    return ConceptDAG(genome_id=1, nodes=nodes, edges={i: ConceptEdge(a, b, role, i) for i, (a, b, role) in enumerate(edges)})


def test_validation_names_a_missing_head() -> None:
    dag = _headless_dag()
    with pytest.raises(AssertionError, match="no enabled head noun or subject"):
        validate_dag_invariants(dag)
    validate_dag_invariants(dag, require_heads=False)


@pytest.mark.parametrize("stem", ["run_phase3_sae_eot_ablation", "run_phase3b_deepity_cure"])
def test_the_hooks_of_phase_3_pass_the_operator_setting_on(stem: str) -> None:
    module = _script(stem)

    def evolve(legacy: bool) -> list[ConceptDAG]:
        hooks = module.build_concept_dag_hooks(LEXICON, REALIZER, ConceptDAGConfig(legacy_operators=legacy))
        rng, out = random.Random(5), []
        pop = hooks.init_population(12, rng)
        for gen in range(20):
            pop = hooks.reproduce(pop[:6], [rng.random() for _ in range(6)], 12, rng, generation=gen + 1, branch_parents=pop[6:8])
            out += pop
        return out

    assert not any(_headless(d) for d in evolve(False)) and any(_headless(d) for d in evolve(True))


def test_only_the_new_configurations_use_the_corrected_protocol() -> None:
    changes = {
        ("phase2_observer_ablation_l8", "phase2_observer_ablation_corrected"): {
            "substrate.legacy_operators": False, "evolution.rescore_frontier_from_mean": False},
        ("phase3_sae_eot_ablation", "phase3_sae_eot_ablation_corrected"): {
            "substrate.legacy_operators": False, "audit.words_from_text": True, "audit.common_archive": True,
            "evolution.rescore_frontier_from_mean": False,
            "naive_zscore_corpus.moments_cache": "llm_efe_picbreeder/outputs/paper2/phase3_sae_eot_corrected/naive_zscore_moments.pt"},
        ("phase3b_deepity_cure_l8", "phase3b_templates_corrected"): {
            "dag_substrate.legacy_operators": False, "evolution.rebase_unimproved_bursts": False,
            "evolution.rescore_frontier_from_mean": False, "evolution.register_burst_feedback": True,
            "arms": ["madlibs_tight_nll", "madlibs_loose_ref"]},
    }

    def flat(cfg: dict[str, Any]) -> dict[str, Any]:
        return {f"{k}.{j}" if j else k: x for k, v in cfg.items() for j, x in (v.items() if isinstance(v, dict) else [("", v)])}

    for (stored, corrected), expected in changes.items():
        old, new = flat(_config(stored)), flat(_config(corrected))
        assert old.pop("experiment.output_dir") != new.pop("experiment.output_dir")
        assert {k: v for k, v in new.items() if k not in old or old[k] != v} == expected and set(old) <= set(new)


# ---------------------------------------------------------------------------
# Words that Delta_comp subtracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("words_from_text, expected", [(True, 0.0), (False, 1.0)])
def test_delta_comp_counts_a_noun_that_only_the_realizer_supplied(words_from_text: bool, expected: float) -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    dag = _headless_dag()
    text = REALIZER.realize(dag)
    words, leaves = extract_content_words(text), REALIZER.extract_leaf_texts(dag)
    supplied = next(w for w in words if f"ent:{w}" in LEXICON and w not in leaves)
    assert {"stabilizes", "porous", "current"} <= set(words) and set(leaves) == {"porous", "current"}

    auditor = object.__new__(p3.UniformPhase3Auditor)
    auditor.words_from_text, auditor.realizer, auditor.whitening = words_from_text, REALIZER, WHITENING
    auditor.bank = SimpleNamespace(pos_sae_indices=torch.tensor([7]), pos_top_tokens=[["x"]])
    auditor.concept_labels, auditor.delta_comp_threshold = ("c000_x",), 0.15
    auditor.revisit_lag, auditor.revisit_cos_threshold, auditor.semantic_cos_threshold = 10, 0.95, 0.8
    auditor._leaf_cache_v2, auditor._leaf_cache_v5, auditor._leaf_cache_det5 = {}, {}, {}

    def cache(missing: Sequence[str]) -> None:
        for store in (auditor._leaf_cache_v2, auditor._leaf_cache_v5, auditor._leaf_cache_det5):
            store.update({w: torch.tensor([float(w == supplied)]) for w in missing})

    def score(texts: Sequence[str], **_: Any) -> dict[str, torch.Tensor]:
        ones = {k: torch.ones(len(texts)) for k in ("s_pos_best_v2", "s_pos_best_v5", "u_detail_v1_raw", "u_detail_v1", "u_detail_v2", "u_detail_ho3",
                                                    "u_detail_v5", "u_eot_sd_v2", "nll", "dark_matter")}
        z = torch.nn.functional.normalize(torch.randn((len(texts), 6), generator=torch.Generator().manual_seed(0)), dim=-1)
        return {**ones, "best_concept_idx": torch.zeros(len(texts), dtype=torch.long), "r_nat": torch.zeros(len(texts)), "z_white": z}

    auditor._ensure_leaves_cached, auditor.score_texts_full_audit = cache, score
    record = auditor.audit_regime_run(regime="full_curated_sae_eot", seed=1, archive_dags=[dag, dag], archive_texts=[text, text], archive_gens=[0, 0], winner_history_z=[])
    assert record["metrics"]["delta_comp_v2_mean"] == pytest.approx(expected)
    assert (supplied in record["top_elites"][0]["leaves"]) is words_from_text


# ---------------------------------------------------------------------------
# Common archive of phase 3
# ---------------------------------------------------------------------------


class _RecordingAuditor:
    """Keeps what the runs hand to the auditor."""

    def audit_regime_run(self, **kw: Any) -> dict[str, Any]:
        n = max(1, len(kw["archive_dags"]))
        mean = {"mean_nodes": sum(d.num_nodes for d in kw["archive_dags"]) / n, "mean_depth": sum(d.max_depth for d in kw["archive_dags"]) / n, "mean_words": 12.0}
        return {"regime": kw["regime"], "metrics": mean, "texts": list(kw["archive_texts"]), "extra_meta": kw["extra_meta"]}

    def read_archive(self, texts: Sequence[str], seed: int) -> dict[str, float]:
        return {"num_archive_elites": len(texts), "valid_niches_v5": len(texts), "positive_yield_archive_v5_pct": 100.0, "fp_rate_v5_vs_v1_raw_pct": 0.0,
                "fp_rate_ho3_vs_v1_raw_pct": 0.0}


def _phase3_cfg(common: bool) -> dict[str, Any]:
    cfg = _config("phase3_sae_eot_ablation_corrected" if common else "phase3_sae_eot_ablation")
    cfg["evolution"] |= {"outer_pop": 16, "outer_parents": 6, "rff_dim": 32, "max_frontier_size": 4}
    return cfg


def _phase3_run(regime: str, cfg: dict[str, Any]) -> dict[str, Any]:
    p3 = _script("run_phase3_sae_eot_ablation")
    record, _, _ = p3.run_single_evolved_regime_seed(
        regime=regime, seed=42, cfg_yaml=cfg, shared_cache=_TextCache(), eot_v2=SimpleNamespace(encoder=SimpleNamespace(sae=None)),
        bank=SimpleNamespace(pos_sae_indices=torch.arange(NUM_CONCEPTS), pos_top_tokens=[], pos_diffmean_probes=None), whitening=WHITENING,
        screened_lex=LEXICON, realizer=REALIZER, auditor=_RecordingAuditor(), naive_zscore_scorer=None, outer_gens_override=8)
    return record


def test_the_common_archive_repeats_the_archive_of_the_full_regime() -> None:
    cfg = _phase3_cfg(True)
    cfg["substrate"]["legacy_operators"] = True  # the same search as in the stored configuration
    native, common = _phase3_run("full_curated_sae_eot", _phase3_cfg(False)), _phase3_run("full_curated_sae_eot", cfg)
    assert sorted(common["texts"]) == sorted(native["texts"]) and len(common["texts"]) > 6
    assert (native["extra_meta"]["audited_archive"], common["extra_meta"]["audited_archive"]) == ("native", "common")


def test_the_common_archive_is_not_capped_by_the_frontier_pool() -> None:
    native, common = (_phase3_run("pure_epistemic", _phase3_cfg(common)) for common in (False, True))
    assert len(native["texts"]) == 4  # the pool, whatever the texts score
    assert len(common["texts"]) > 4
    ev = _TextCache().evaluate_curated(common["texts"])
    assert bool((ev["margin_views"].min(dim=1).values > 0).all()) and bool((ev["tail_nll_fn"](range(len(common["texts"]))) <= 6.5).all())
    slots = torch.bincount(ev["best_concept_idx"], minlength=NUM_CONCEPTS)
    assert int(slots.max()) <= 3


def test_the_null_files_as_many_texts_as_a_search_evaluates() -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    full = {"archive_dag_specs": [{"num_nodes": 11, "max_depth": 4, "num_words": 18}, {"num_nodes": 9, "max_depth": 3, "num_words": 14}],
            "traj_sample_count": 3, "extra_meta": {"total_evals": 40}, "metrics": {"mean_nodes": 10.0, "mean_depth": 3.5, "mean_words": 16.0}}
    kept = {}
    for common in (False, True):
        kept[common] = p3.run_random_madlibs_null_seed(seed=42, full_checkpoint=full, cfg_yaml=_phase3_cfg(common), screened_lex=LEXICON, realizer=REALIZER,
                                                       auditor=_RecordingAuditor(), shared_cache=_TextCache())
    assert (kept[False]["extra_meta"]["total_evals"], kept[True]["extra_meta"]["total_evals"]) == (2, 40)
    assert len(kept[False]["texts"]) == 2 < len(kept[True]["texts"]) <= 3 * NUM_CONCEPTS


# ---------------------------------------------------------------------------
# Phase 2 report
# ---------------------------------------------------------------------------


def _phase2_summary(tmp_path: Path) -> dict[str, Any]:
    """Synthetic runs in which the full observer is better on every metric and every seed, by a factor of two."""
    p2 = _script("run_phase2_observer_ablation")
    specs = p2.METRIC_SPECS + p2.COMPANION_METRIC_SPECS

    def run(regime: str, seed: int) -> dict[str, Any]:
        full = regime == "full_frozen_batchbald"
        metrics = {key: (2.0 if full == higher else 1.0) + 1e-4 * (seed % 7) for key, _, higher, _ in specs}
        return {"metrics": metrics, "trajectory": [], "total_evals": 10, "tail_nll_total_evaluated": 1, "tail_nll_total_blocked": 0, "regime_diagnostics": {},
                "top_elites": [], "outer_gens": 5}

    cfg = _config("phase2_observer_ablation")
    cfg["diagnostics"]["bootstrap_resamples"] = 10
    runs = {r: {s: run(r, s) for s in SEEDS} for r in p2.REGIME_ORDER}
    artifact = {"model_id": "m", "hook_layer": 1, "hook_site": "resid_post", "sae_kind": "jumprelu", "apply_b_dec_to_input": False, "num_pos_sae": 6,
                "total_neg_controls": 2, "d_white": 6, "r_rogue": 1, "eta_shrinkage": 0.1, "chordal_quantiles": [1.0]}
    lexicon = {"num_target_triggers": 1, "total_retained": 1, "total_original": 1, "total_removed": 0, "removed_reason_counts": {"exact": 0, "stem": 0, "prefix": 0},
               "removed_symbol_ids": [], "retained_by_slot": {}}
    return p2.aggregate_phase2_results(runs, seeds=SEEDS, regimes=p2.REGIME_ORDER, cfg=cfg, artifact_meta=artifact, lexicon_summary=lexicon, out_dir=tmp_path)


def _diagnosis(summary: dict[str, Any], path: Path) -> str:
    _script("run_phase2_observer_ablation").write_phase2_report(summary, path)
    return path.read_text(encoding="utf-8").split("### Candid Mechanistic Diagnosis")[1].split("## 4.")[0]


def test_the_diagnosis_of_phase_2_prints_the_counted_wins(tmp_path: Path) -> None:
    summary = _phase2_summary(tmp_path)
    section = _diagnosis(summary, tmp_path / "report.md")
    assert "`5/5`" in section and "0/5" not in section
    assert "`2.00x` lower, `5/5`" in section and "higher" not in section

    entry = summary["paired_comparisons"]["full_frozen_batchbald_vs_raw_unwhitened_rff"]["lag10_revisit_rate"]
    entry["ratio_a_over_b"], entry["ratio_b_over_a"], entry["a_wins"] = 4.0, 0.25, 1
    assert "`4.00x` higher, `1/5`" in _diagnosis(summary, tmp_path / "report.md")

    del entry["a_wins"]
    with pytest.raises(KeyError, match="a_wins"):
        _diagnosis(summary, tmp_path / "report.md")


def test_the_report_of_phase_2_names_the_interval_and_the_number_of_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "SEEDS", SEEDS[:3])
    _diagnosis(_phase2_summary(tmp_path), tmp_path / "report.md")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Paired-t 95% CI" in text and "ootstrap" not in text and "5-Seed" not in text
    assert "3-Seed" in text and "`k/3`" in text and "`2^3 = 8`" in text


# ---------------------------------------------------------------------------
# Loss on earlier edits, and rescoring of stored runs
# ---------------------------------------------------------------------------


def _edit(step: int, concept: int, loss: float) -> ContinualEditStepResult:
    return ContinualEditStepResult(step=step, target_concept_idx=concept, target_concept_label="c", delta_target=0.5, delta_unrel_mean=0.1, delta_unrel_max=0.1,
                                   prev_edited_forgetting_mean=loss, held_out_nll_before=1.0, held_out_nll_after=1.0, held_out_nll_drift=0.0, wall_time_s=0.0)


def test_the_first_edit_has_no_earlier_edits() -> None:
    rescore = _script("rescore_paper2_stored_runs")
    steps = [_edit(0, 3, 0.0), _edit(1, 4, 0.2), _edit(2, 5, 0.4)]
    assert _aggregate_method_summary("m", steps).mean_prev_edited_forgetting == pytest.approx(0.3)
    assert rescore.earlier_edit_loss([s.to_dict() for s in steps]) == pytest.approx(0.3)
    assert math.isnan(_aggregate_method_summary("m", steps[:1]).mean_prev_edited_forgetting)
    assert math.isnan(rescore.earlier_edit_loss([steps[0].to_dict()]))


def _stored_bursts(bursts_key: str, cascades_key: str) -> dict[str, Any]:
    """Four bursts: exact, no gain with the source in front, no gain with another text in front, gain and lost."""
    rows = [(0.1, 11, True), (0.0, 2, False), (0.0, 99, False), (0.2, 98, False)]
    records = [{"burst_id": i, "u_detail_eot_gain": gain, "source_genome_id": i + 1} for i, (gain, _, _) in enumerate(rows)]
    per_burst = [{"burst_id": i, "final_top1_genome_id": top, "retained": kept} for i, (_, top, kept) in enumerate(rows)]
    return {"arm": "x", bursts_key: records, cascades_key: {"burst_top1_retention": {"per_burst": per_burst}}}


@pytest.mark.parametrize("keys", [("burst_records", "cascade_summary"), ("bursts", "cascades")])
def test_retention_is_recounted_from_stored_records(keys: tuple[str, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rescore = _script("rescore_paper2_stored_runs")
    run = _stored_bursts(*keys)
    assert rescore.recount_retention(run) == (4, 1, 2)
    path = tmp_path / "folder" / "runs" / "x_seed42.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(run), encoding="utf-8")
    rescore.main(["--root", str(tmp_path), "retention"])
    assert "folder, x: 1/4 -> 2/4" in capsys.readouterr().out


def test_a_text_without_content_words_enters_no_mean_of_the_gain() -> None:
    rescore = _script("rescore_paper2_stored_runs")
    elite = {"rank": 0, "sae_feature_id": 5, "realized_text": "What is here is near.", "leaves": [],
             **{f"{k}_{v}": x for v in ("v2", "v5") for k, x in (("composed_s_pos", 0.8), ("delta_comp", 0.8), ("max_leaf_s_pos", 0.0))}}
    other = {**elite, "realized_text": "A porous magnet."}
    rows = rescore.rescore_elites([elite, other], extract_content_words, lambda word, fid: (0.5, 0.5))
    assert rows[0]["words"] == [] and rows[0]["top_word_v2"] is None and rows[0]["delta_comp_v2"] is None
    assert rows[0]["delta_comp_v2_stored"] == 0.8 and rows[0]["leaf_check_v5"] == 0.0
    assert rescore.mean_of_defined(rows, "delta_comp_v2") == pytest.approx(0.3)
    assert rescore.mean_of_defined(rows, "delta_comp_v2_stored") == pytest.approx(0.8)
    assert math.isnan(rescore.mean_of_defined(rows[:1], "delta_comp_v2"))


def test_the_gain_from_composition_is_rescored_into_a_new_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    rescore = _script("rescore_paper2_stored_runs")
    elite = {"rank": 1, "sae_feature_id": 9, "realized_text": "A porous magnet stabilizes a current.", "leaves": ["porous", "current"],
             "composed_s_pos_v2": 1.0, "max_leaf_s_pos_v2": 0.25, "delta_comp_v2": 0.75, "composed_s_pos_v5": 0.9, "max_leaf_s_pos_v5": 0.25, "delta_comp_v5": 0.65}
    runs = tmp_path / "phase3_sae_eot" / "runs"
    runs.mkdir(parents=True)
    for arm in (rescore.FULL, rescore.NULL):
        for seed in SEEDS:
            text = elite["realized_text"] if arm == rescore.FULL else "A porous current."
            (runs / f"{arm}_seed{seed}.json").write_text(json.dumps({"regime": arm, "seed": seed, "top_elites": [{**elite, "realized_text": text}]}), encoding="utf-8")
    stored = {p: p.read_bytes() for p in runs.iterdir()}

    class Auditor:
        _leaf_cache_v2: dict[str, torch.Tensor] = {}
        _leaf_cache_v5: dict[str, torch.Tensor] = {}

        def _ensure_leaves_cached(self, words: Sequence[str]) -> None:
            for w in words:
                self._leaf_cache_v2[w] = self._leaf_cache_v5[w] = torch.tensor([0.0, 0.75 if w == "magnet" else 0.25])  # the feature is in column 1

    monkeypatch.setattr(rescore, "load_auditor", lambda cfg, threads: (Auditor(), [5, 9]))
    rescore.main(["--root", str(tmp_path), "composition", "--dry-run"])
    out = tmp_path / "phase3_delta_comp_printed_words" / "delta_comp.json"
    assert not out.exists() and "10 texts of 10 runs, 4 distinct words" in capsys.readouterr().out
    rescore.main(["--root", str(tmp_path), "composition"])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["texts_without_content_words"] == [] and result["provenance"]["git_commit"]
    assert result["summary"][rescore.FULL]["delta_comp_v2"]["mean"] == pytest.approx(0.25)
    assert result["summary"][rescore.FULL]["delta_comp_v2_stored"]["mean"] == pytest.approx(0.75)
    assert result["summary"][rescore.NULL]["delta_comp_v2"]["mean"] == pytest.approx(0.75)
    row = result["rows"][rescore.FULL]["42"][0]
    assert row["top_word_v2"] == "magnet" and set(row["words_not_in_leaves"]) == {"magnet", "stabilizes"}
    assert result["largest_leaf_check"] == pytest.approx(0.0) and result["full_vs_null"]["delta_comp_v2"]["a_wins"] == 0
    with pytest.raises(SystemExit, match="exists"):
        rescore.main(["--root", str(tmp_path), "composition"])
    assert {p: p.read_bytes() for p in runs.iterdir()} == stored

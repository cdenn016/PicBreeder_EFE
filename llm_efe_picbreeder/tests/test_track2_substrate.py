"""Comprehensive pytest suite for the Track-2 Compositional Concept-DAG substrate.

Verifies all structural invariants, Anti-Mad-Libs guards, realizer speed/grammar,
Stitch macro lossless round-trips, surgical continual edits, and JSON serialization.
"""

from __future__ import annotations

import json
import random
import time

import pytest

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
    IDENTITY_SYMBOL_ID,
    LexiconSlot,
    MacroLibrary,
    ROOT_NODE_ID,
    RandomMadLibsNullGenerator,
    Speciator,
    check_lemma_uniqueness,
    collect_trigger_tokens_from_bank,
    compute_mdl_reuse_stats,
    compute_super_additive_emergence,
    count_words,
    create_initial_dag,
    crossover,
    extract_leaf_texts,
    extract_stitch_macros,
    indefinite_article,
    localized_subdag_edit,
    mutate_add_branch,
    mutate_dag,
    mutate_insert_macro,
    mutate_salience,
    mutate_split_edge,
    mutate_swap_primitive,
    mutate_toggle_or_prune,
    rebase_dag_to_tracker,
    reproduce_population,
    rewrite_dag_with_macros,
    screen_lexicon_against_targets,
    stem_word,
    structural_distance,
    validate_dag_invariants,
)


# ---------------------------------------------------------------------------
# 1. Domain-Neutral Atomic Lexicon & Disjointness Screening
# ---------------------------------------------------------------------------


def test_default_lexicon_size_slots_and_cross_slot_disjointness() -> None:
    lex = AtomicLexicon.default()
    assert 320 <= len(lex) <= 400
    counts = lex.slot_counts()
    for slot in LexiconSlot:
        assert counts[slot.value] >= 40

    # Zero stem overlap across the four open content slots (ENTITIES, PROPERTIES, PROCESSES, CONTEXTS)
    seen_stems: dict[str, str] = {}
    for slot in (
        LexiconSlot.ENTITIES,
        LexiconSlot.PROPERTIES,
        LexiconSlot.PROCESSES,
        LexiconSlot.CONTEXTS,
    ):
        for entry in lex.slot_entries(slot):
            for st in entry.content_stems:
                assert st not in seen_stems, (
                    f"Cross-slot stem collision {st!r}: {seen_stems[st]} vs {entry.symbol_id}"
                )
                seen_stems[st] = entry.symbol_id


def test_lexicon_disjointness_screening_exact_stem_and_prefix() -> None:
    lex = AtomicLexicon.default()
    target_triggers = {
        "▁membrane",         # exact entity match (with SentencePiece marker)
        "Ġporous",           # exact property match (with GPT-2 BPE marker)
        "stabilization",     # derivational stem -> proc:stabilize
        "oscillating",       # inflectional stem -> proc:oscillate
        "fractures",         # plural/verb stem -> proc:fracture
        "magnetism",         # derivational/prefix -> ent:magnet
        "crystalline",       # derivational/prefix -> ent:crystal, proc:crystallize
        "estuaries",         # irregular/ies plural -> ctx:estuary
        "art",               # short 3-char word: must NOT falsely delete ent:artery
    }

    screened = screen_lexicon_against_targets(lex, target_triggers)
    summary = screened.screening_summary()

    assert summary["total_original"] == len(lex)
    assert summary["total_removed"] >= 8
    assert summary["total_retained"] + summary["total_removed"] == summary["total_original"]
    assert screened.verify_disjoint(target_triggers) is True

    # Confirm exact/stem/prefix targets were removed
    for blocked_id in (
        "ent:membrane",
        "prop:porous",
        "proc:stabilize",
        "proc:oscillate",
        "proc:fracture",
        "ent:magnet",
        "ent:crystal",
        "proc:crystallize",
        "ctx:estuary",
    ):
        assert blocked_id not in screened
        assert blocked_id in screened.removed_reasons

    # Short 3-char trigger "art" must NOT collateral-delete "ent:artery"
    assert "ent:artery" in screened

    # Deterministic seeded lookup preserved after screening
    s1 = [screened.sample(LexiconSlot.ENTITIES, random.Random(7)).symbol_id for _ in range(5)]
    s2 = [screened.sample(LexiconSlot.ENTITIES, random.Random(7)).symbol_id for _ in range(5)]
    assert s1 == s2


def test_collect_trigger_tokens_from_bank_and_stemmer() -> None:
    tokens = collect_trigger_tokens_from_bank(
        [["▁Water", "Ġflowing", "the", ".", "123"], ["▁oscillation", "running"]]
    )
    assert "water" in tokens
    assert "flowing" in tokens
    assert "oscillation" in tokens
    assert "the" not in tokens
    assert stem_word("cell") == "cell"
    assert stem_word("stabilization") == stem_word("stabilize")
    assert stem_word("running") == "run"


# ---------------------------------------------------------------------------
# 2. ConceptDAG Invariants Across 250+ Random Mutations & 100 Crossovers
# ---------------------------------------------------------------------------


def test_dag_invariants_across_250_mutations_and_100_crossovers() -> None:
    lex = AtomicLexicon.default()
    rng = random.Random(42)
    tracker = ConceptInnovationTracker()
    cfg = ConceptDAGConfig(max_nodes=24, max_depth=6)

    pop = [create_initial_dag(lex, tracker, rng, generation=0) for _ in range(24)]
    for g in pop:
        validate_dag_invariants(g, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)

    # Extract a small macro library to also stress-test mutate_insert_macro inside the loop
    # Clone one genome twice so extract_stitch_macros finds guaranteed support >= 2
    seed_corpus = [pop[0].clone(), pop[0].clone(), pop[1].clone(), pop[1].clone()]
    lib, added = extract_stitch_macros(seed_corpus, max_new_macros=4, min_support=2, min_nodes=2)
    assert len(added) >= 1

    # 250 individual + composite mutations
    for step in range(250):
        parent = pop[step % len(pop)]
        child = parent.clone(
            new_genome_id=tracker.next_genome_id(),
            parents=(parent.genome_id,),
            generation=parent.generation + 1,
        )
        op = step % 7
        if op == 0:
            mutate_split_edge(child, rng, tracker, lex, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)
        elif op == 1:
            mutate_add_branch(child, rng, tracker, lex, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)
        elif op == 2:
            mutate_swap_primitive(child, rng, lex)
        elif op == 3:
            mutate_salience(child, rng)
        elif op == 4:
            mutate_insert_macro(child, rng, tracker, lib, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)
        elif op == 5:
            mutate_toggle_or_prune(child, rng)
        else:
            mutate_dag(child, rng, tracker, lex, macro_library=lib, config=cfg)

        validate_dag_invariants(child, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)
        pop[step % len(pop)] = child

    # 100 crossovers across evolved population
    for i in range(100):
        pa = rng.choice(pop)
        pb = rng.choice(pop)
        child = crossover(
            pa,
            pb,
            rng,
            tracker,
            score_a=rng.random(),
            score_b=rng.random(),
            max_nodes=cfg.max_nodes,
            max_depth=cfg.max_depth,
        )
        validate_dag_invariants(child, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)
        assert child.is_burst_refined is False


def test_mutate_split_edge_preserves_phenotype_on_insertion() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    rng = random.Random(137)
    tracker = ConceptInnovationTracker()

    preserved_count = 0
    for _ in range(30):
        dag = create_initial_dag(lex, tracker, rng)
        before_txt = realizer.realize(dag)
        before_nodes = dag.num_nodes
        did_split = mutate_split_edge(
            dag,
            rng,
            tracker,
            lex,
            preserve_phenotype=True,
            neutral_weight=0.05,
        )
        assert did_split is True
        assert dag.num_nodes == before_nodes + 1
        validate_dag_invariants(dag)
        after_txt = realizer.realize(dag)
        assert after_txt == before_txt
        preserved_count += 1

    assert preserved_count == 30


def test_structural_distance_speciator_reproduce_and_rebase() -> None:
    lex = AtomicLexicon.default()
    rng = random.Random(256)
    tracker = ConceptInnovationTracker()
    cfg = ConceptDAGConfig(target_species=4)

    pop = [create_initial_dag(lex, tracker, rng) for _ in range(16)]
    assert structural_distance(pop[0], pop[0]) == pytest.approx(0.0, abs=1e-12)
    d01 = structural_distance(pop[0], pop[1])
    d10 = structural_distance(pop[1], pop[0])
    assert d01 == pytest.approx(d10, abs=1e-12)
    assert d01 > 0.0

    speciator = Speciator(cfg)
    assert isinstance(speciator, ConceptSpeciator)
    species = speciator.speciate(pop, rng)
    assert len(species) >= 1
    assert sum(len(sp.member_indices) for sp in species) == len(pop)

    # State dict round-trip
    state = speciator.state_dict()
    restored = ConceptSpeciator(cfg)
    restored.load_state_dict(state)
    assert restored.threshold == pytest.approx(speciator.threshold)
    assert len(restored.species) == len(speciator.species)

    # Reproduce population
    scores = [rng.random() for _ in pop]
    next_pop = reproduce_population(
        pop,
        scores,
        parent_indices=list(range(8)),
        pop_size=16,
        tracker=tracker,
        lexicon=lex,
        rng=rng,
        config=cfg,
    )
    assert len(next_pop) == 16
    for g in next_pop:
        validate_dag_invariants(g)

    # Rebase burst genome to outer tracker preserves exact realization
    realizer = DeterministicRealizer(lex)
    outer_tracker = ConceptInnovationTracker()
    burst_g = next_pop[0]
    burst_g.is_burst_refined = True
    burst_g.ancestry_tags.add("niche_7")
    rebased = rebase_dag_to_tracker(burst_g, outer_tracker)
    validate_dag_invariants(rebased)
    assert rebased.is_burst_refined is True
    assert "niche_7" in rebased.ancestry_tags
    assert realizer.realize(rebased) == realizer.realize(burst_g)


# ---------------------------------------------------------------------------
# 3. DeterministicRealizer: Grammar, Articles, Lemma-Uniqueness, Speed, Leaves
# ---------------------------------------------------------------------------


def test_indefinite_article_accuracy() -> None:
    assert indefinite_article("aperture") == "an"
    assert indefinite_article("estuary") == "an"
    assert indefinite_article("hour") == "an"
    assert indefinite_article("prism") == "a"
    assert indefinite_article("membrane") == "a"
    assert indefinite_article("uniform grid") == "a"
    assert indefinite_article("unique pattern") == "a"


def test_realizer_determinism_grammar_word_bounds_and_lemma_uniqueness() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex, max_words=44)
    rng = random.Random(512)
    tracker = ConceptInnovationTracker()

    junk_markers = ("ent:", "prop:", "proc:", "rel:", "ctx:", "op:", "_", "  ", " ,", " ;")

    for i in range(60):
        dag = create_initial_dag(lex, tracker, rng)
        for _ in range(i % 5):
            mutate_dag(dag, rng, tracker, lex)
        validate_dag_invariants(dag)

        t1 = realizer.realize(dag)
        t2 = realizer.realize(dag)
        assert t1 == t2  # 100% deterministic
        assert t1[0].isupper()
        assert t1.endswith(".")
        for junk in junk_markers:
            assert junk not in t1, f"Junk {junk!r} leaked into realized text: {t1!r}"

        n_words = count_words(t1)
        assert 12 <= n_words <= 44, f"Word count {n_words} out of 12-44 range for: {t1!r}"

        is_unique, dups = check_lemma_uniqueness(t1)
        assert is_unique, f"Duplicate lemmas {dups} in constrained realization: {t1!r}"


def test_realizer_lemma_uniqueness_vs_unconstrained_ablation() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)

    # Deliberately construct a DAG repeating the EXACT SAME entity ("ent:membrane")
    # and adjective ("prop:porous") across two clauses.
    dag = ConceptDAG(
        genome_id=1,
        nodes={
            0: ConceptNode(0, ConceptNodeKind.ROOT),
            1: ConceptNode(1, ConceptNodeKind.LEAF_ENTITY, "ent:membrane"),
            2: ConceptNode(2, ConceptNodeKind.LEAF_PROP, "prop:porous"),
            3: ConceptNode(3, ConceptNodeKind.MOD_OP, None, None, 0.9),
            4: ConceptNode(4, ConceptNodeKind.LEAF_ENTITY, "ent:membrane"),
            5: ConceptNode(5, ConceptNodeKind.REL_OP, "proc:stabilize", None, 0.9),
            6: ConceptNode(6, ConceptNodeKind.LEAF_ENTITY, "ent:membrane"),
            7: ConceptNode(7, ConceptNodeKind.LEAF_PROP, "prop:porous"),
            8: ConceptNode(8, ConceptNodeKind.MOD_OP, None, None, 0.9),
            9: ConceptNode(9, ConceptNodeKind.LEAF_ENTITY, "ent:current"),
            10: ConceptNode(10, ConceptNodeKind.REL_OP, "proc:stabilize", None, 0.9),
            11: ConceptNode(11, ConceptNodeKind.CLAUSE_JOIN, "rel:while", None, 0.9),
        },
        edges={
            0: ConceptEdge(1, 3, "primary", 0, True),
            1: ConceptEdge(2, 3, "modifier", 1, True),
            2: ConceptEdge(3, 5, "subject", 2, True),
            3: ConceptEdge(4, 5, "object", 3, True),
            4: ConceptEdge(6, 8, "primary", 4, True),
            5: ConceptEdge(7, 8, "modifier", 5, True),
            6: ConceptEdge(8, 10, "subject", 6, True),
            7: ConceptEdge(9, 10, "object", 7, True),
            8: ConceptEdge(5, 11, "left", 8, True),
            9: ConceptEdge(10, 11, "right", 9, True),
            10: ConceptEdge(11, 0, "clause", 10, True),
        },
    )
    validate_dag_invariants(dag)

    constrained = realizer.realize(dag)
    unconstrained = realizer.realize_unconstrained(dag)

    c_unique, c_dups = check_lemma_uniqueness(constrained)
    u_unique, u_dups = check_lemma_uniqueness(unconstrained)
    assert c_unique is True and not c_dups
    assert u_unique is False and "membran" in u_dups


def test_realizer_latency_under_0_5ms_per_genome_and_batch48_under_15ms() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    rng = random.Random(1024)
    tracker = ConceptInnovationTracker()

    batch = [create_initial_dag(lex, tracker, rng) for _ in range(48)]
    for g in batch:
        for _ in range(4):
            mutate_dag(g, rng, tracker, lex)

    # Warmup
    _ = realizer.realize_batch(batch)

    n_trials = 10
    t0 = time.perf_counter()
    for _ in range(n_trials):
        texts = realizer.realize_batch(batch)
        assert len(texts) == 48
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    batch_ms = elapsed_ms / n_trials
    per_genome_ms = batch_ms / 48.0

    assert per_genome_ms < 0.5, f"Realizer too slow: {per_genome_ms:.4f} ms/genome (limit 0.5 ms)"
    assert batch_ms < 15.0, f"Batch=48 too slow: {batch_ms:.3f} ms (limit 15.0 ms)"


def test_extract_leaf_texts_and_super_additive_emergence() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    dag = ConceptDAG(
        genome_id=10,
        nodes={
            0: ConceptNode(0, ConceptNodeKind.ROOT),
            1: ConceptNode(1, ConceptNodeKind.LEAF_ENTITY, "ent:membrane"),
            2: ConceptNode(2, ConceptNodeKind.LEAF_PROP, "prop:porous"),
            3: ConceptNode(3, ConceptNodeKind.MOD_OP, None, None, 0.9),
            4: ConceptNode(4, ConceptNodeKind.LEAF_ENTITY, "ent:current"),
            5: ConceptNode(5, ConceptNodeKind.REL_OP, "proc:stabilize", None, 0.9),
            6: ConceptNode(6, ConceptNodeKind.LEAF_ENTITY, "ent:anchor"),  # disabled/unreachable!
        },
        edges={
            0: ConceptEdge(1, 3, "primary", 0, True),
            1: ConceptEdge(2, 3, "modifier", 1, True),
            2: ConceptEdge(3, 5, "subject", 2, True),
            3: ConceptEdge(4, 5, "object", 3, True),
            4: ConceptEdge(5, 0, "primary", 4, True),
            5: ConceptEdge(6, 0, "secondary", 5, False),
        },
    )
    leaves = realizer.extract_leaf_texts(dag)
    assert set(leaves) == {"membrane", "porous", "current"}
    assert "anchor" not in leaves
    assert extract_leaf_texts(dag, lex) == leaves

    leaves_with_ops = realizer.extract_leaf_texts(dag, include_operators=True)
    assert "stabilize" in leaves_with_ops

    delta = compute_super_additive_emergence(0.72, [0.18, 0.31, 0.24])
    assert delta == pytest.approx(0.41, abs=1e-9)


def test_random_madlibs_null_generator_matches_depth_nodes_length_and_disjointness() -> None:
    raw_lex = AtomicLexicon.default()
    triggers = {"membrane", "porous", "stabilize", "oscillate", "crystal", "magnet", "estuary"}
    screened = screen_lexicon_against_targets(raw_lex, triggers)
    realizer = DeterministicRealizer(screened)
    rng = random.Random(99)
    tracker = ConceptInnovationTracker()

    # Create a varied batch of evolved reference DAGs
    refs = []
    for _ in range(16):
        g = create_initial_dag(screened, tracker, rng)
        for _ in range(rng.randint(1, 5)):
            mutate_dag(g, rng, tracker, screened)
        refs.append(g)

    null_gen = RandomMadLibsNullGenerator(screened, realizer)
    null_pairs = null_gen.sample_matched_batch(refs, random.Random(101))
    assert len(null_pairs) == len(refs)

    ref_nodes = [g.num_nodes for g in refs]
    ref_depths = [g.max_depth for g in refs]
    ref_words = [count_words(realizer.realize(g)) for g in refs]

    null_nodes = [g.num_nodes for g, _ in null_pairs]
    null_depths = [g.max_depth for g, _ in null_pairs]
    null_words = [count_words(txt) for _, txt in null_pairs]

    for g, txt in null_pairs:
        validate_dag_invariants(g)
        assert check_lemma_uniqueness(txt)[0] is True
        low = txt.lower()
        for trig in triggers:
            assert trig not in low, f"Screened trigger {trig!r} leaked into null text: {txt!r}"

    # Verify matched distributions (tight mean alignment)
    assert abs(sum(null_depths) / len(refs) - sum(ref_depths) / len(refs)) <= 0.6
    assert abs(sum(null_nodes) / len(refs) - sum(ref_nodes) / len(refs)) <= 2.0
    assert abs(sum(null_words) / len(refs) - sum(ref_words) / len(refs)) <= 3.5


# ---------------------------------------------------------------------------
# 4. Stitch Macro Extraction, Exact Lossless Rewrite & MDL Reuse Stats
# ---------------------------------------------------------------------------


def _make_shared_motif_dag(
    gid: int,
    node_offset: int,
    innov_offset: int,
    *,
    e3_sym: str,
    e4_sym: str,
    r2_sym: str,
    cj_sym: str = "rel:while",
) -> ConceptDAG:
    """Helper constructing a DAG containing a recurring closed motif + varying clause 2."""
    o = node_offset
    k = innov_offset
    return ConceptDAG(
        genome_id=gid,
        nodes={
            0: ConceptNode(0, ConceptNodeKind.ROOT),
            o + 1: ConceptNode(o + 1, ConceptNodeKind.LEAF_ENTITY, "ent:membrane"),
            o + 2: ConceptNode(o + 2, ConceptNodeKind.LEAF_PROP, "prop:porous"),
            o + 3: ConceptNode(o + 3, ConceptNodeKind.MOD_OP, None, None, 0.85),
            o + 4: ConceptNode(o + 4, ConceptNodeKind.LEAF_ENTITY, "ent:current"),
            o + 5: ConceptNode(o + 5, ConceptNodeKind.REL_OP, "proc:stabilize", None, 0.90),
            o + 6: ConceptNode(o + 6, ConceptNodeKind.LEAF_ENTITY, e3_sym),
            o + 7: ConceptNode(o + 7, ConceptNodeKind.LEAF_ENTITY, e4_sym),
            o + 8: ConceptNode(o + 8, ConceptNodeKind.REL_OP, r2_sym, None, 0.90),
            o + 9: ConceptNode(o + 9, ConceptNodeKind.CLAUSE_JOIN, cj_sym, None, 0.90),
        },
        edges={
            k + 0: ConceptEdge(o + 1, o + 3, "primary", k + 0, True),
            k + 1: ConceptEdge(o + 2, o + 3, "modifier", k + 1, True),
            k + 2: ConceptEdge(o + 3, o + 5, "subject", k + 2, True),
            k + 3: ConceptEdge(o + 4, o + 5, "object", k + 3, True),
            k + 4: ConceptEdge(o + 6, o + 8, "subject", k + 4, True),
            k + 5: ConceptEdge(o + 7, o + 8, "object", k + 5, True),
            k + 6: ConceptEdge(o + 5, o + 9, "left", k + 6, True),
            k + 7: ConceptEdge(o + 8, o + 9, "right", k + 7, True),
            k + 8: ConceptEdge(o + 9, 0, "clause", k + 8, True),
        },
    )


def test_stitch_macro_extraction_exact_lossless_rewrite_and_mdl_stats() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)

    # 5 DAGs with disjoint node_ids, disjoint innovations, and distinct clause joiners
    # sharing the exact same 5-node closed Clause-1 sub-DAG
    corpus = [
        _make_shared_motif_dag(0, 10, 100, e3_sym="ent:prism", e4_sym="ent:lattice", r2_sym="rel:transforms_into", cj_sym="rel:while"),
        _make_shared_motif_dag(1, 30, 200, e3_sym="ent:beacon", e4_sym="ent:coil", r2_sym="proc:amplify", cj_sym="rel:whereas"),
        _make_shared_motif_dag(2, 50, 300, e3_sym="ent:helix", e4_sym="ent:mirror", r2_sym="proc:deflect", cj_sym="rel:although"),
        _make_shared_motif_dag(3, 70, 400, e3_sym="ent:piston", e4_sym="ent:drum", r2_sym="proc:compress", cj_sym="rel:until"),
        _make_shared_motif_dag(4, 90, 500, e3_sym="ent:pendulum", e4_sym="ent:arc", r2_sym="proc:guide", cj_sym="rel:because"),
    ]

    lib, added = extract_stitch_macros(corpus, max_new_macros=4, min_support=2, min_nodes=2)
    assert len(added) >= 1
    top_macro = added[0]
    assert top_macro.size == 5  # Clause 1 = (membrane, porous, MOD_OP, current, stabilize)
    assert len(top_macro.arg_slots) == 0
    assert top_macro.support == 5
    assert top_macro.delta_mdl > 0.0

    # When all 5 DAGs ALSO share the same CLAUSE_JOIN ("rel:while"), Stitch discovers
    # the higher-MDL 6-node 1-arg parameterized macro!
    shared_cj_corpus = [
        _make_shared_motif_dag(0, 10, 100, e3_sym="ent:prism", e4_sym="ent:lattice", r2_sym="rel:transforms_into", cj_sym="rel:while"),
        _make_shared_motif_dag(1, 30, 200, e3_sym="ent:beacon", e4_sym="ent:coil", r2_sym="proc:amplify", cj_sym="rel:while"),
        _make_shared_motif_dag(2, 50, 300, e3_sym="ent:helix", e4_sym="ent:mirror", r2_sym="proc:deflect", cj_sym="rel:while"),
    ]
    lib_cj, added_cj = extract_stitch_macros(shared_cj_corpus, max_new_macros=2, min_support=2, min_nodes=2)
    assert added_cj[0].size == 6 and len(added_cj[0].arg_slots) == 1
    for dag in shared_cj_corpus:
        rw_cj = rewrite_dag_with_macros(dag, lib_cj, realizer=realizer, verify_lossless=True)
        assert realizer.realize(rw_cj, macro_library=lib_cj) == realizer.realize(dag)

    rewritten_corpus = []
    for dag in corpus:
        orig_txt = realizer.realize(dag)
        orig_leaves = realizer.extract_leaf_texts(dag)

        rw = rewrite_dag_with_macros(dag, lib, realizer=realizer, verify_lossless=True)
        validate_dag_invariants(rw)
        assert rw.num_nodes < dag.num_nodes  # Strictly compressed!
        assert realizer.realize(rw, macro_library=lib) == orig_txt  # Exact lossless!
        assert realizer.extract_leaf_texts(rw, macro_library=lib) == orig_leaves
        rewritten_corpus.append(rw)

    stats = compute_mdl_reuse_stats(rewritten_corpus, lib, num_occupied_niches=5)
    assert stats["mean_macro_calls"] >= 1.0
    assert stats["unique_macros_used"] >= 1.0
    assert stats["compression_ratio"] > 1.3
    assert stats["mdl_bits_per_niche"] > 0.0
    assert stats["mdl_savings_bits"] > 0.0

    # MacroLibrary JSON round-trip preserves lossless realization
    lib_json = json.dumps(lib.to_dict())
    lib_restored = MacroLibrary.from_dict(json.loads(lib_json))
    for orig_dag, rw_dag in zip(corpus, rewritten_corpus):
        assert realizer.realize(rw_dag, macro_library=lib_restored) == realizer.realize(orig_dag)


def test_stitch_parameterized_1arg_macro_lossless_rewrite() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)

    # 3 DAGs sharing parameterized pattern: REL_OP("proc:stabilize", subject=ARG_0, object=ent:current)
    # where ARG_0 differs across all 3 DAGs!
    dags = []
    subjects = ["ent:membrane", "ent:prism", "ent:helix"]
    for idx, subj in enumerate(subjects):
        o = 10 + 20 * idx
        k = 100 * (idx + 1)
        g = ConceptDAG(
            genome_id=idx,
            nodes={
                0: ConceptNode(0, ConceptNodeKind.ROOT),
                o + 1: ConceptNode(o + 1, ConceptNodeKind.LEAF_ENTITY, subj),
                o + 2: ConceptNode(o + 2, ConceptNodeKind.LEAF_ENTITY, "ent:current"),
                o + 3: ConceptNode(o + 3, ConceptNodeKind.REL_OP, "proc:stabilize", None, 0.9),
                o + 4: ConceptNode(o + 4, ConceptNodeKind.LEAF_ENTITY, "ent:beacon"),
                o + 5: ConceptNode(o + 5, ConceptNodeKind.LEAF_ENTITY, "ent:coil"),
                o + 6: ConceptNode(o + 6, ConceptNodeKind.REL_OP, "proc:compress", None, 0.9),
                o + 7: ConceptNode(o + 7, ConceptNodeKind.CLAUSE_JOIN, "rel:whereas", None, 0.9),
            },
            edges={
                k + 0: ConceptEdge(o + 1, o + 3, "subject", k + 0, True),
                k + 1: ConceptEdge(o + 2, o + 3, "object", k + 1, True),
                k + 2: ConceptEdge(o + 4, o + 6, "subject", k + 2, True),
                k + 3: ConceptEdge(o + 5, o + 6, "object", k + 3, True),
                k + 4: ConceptEdge(o + 3, o + 7, "left", k + 4, True),
                k + 5: ConceptEdge(o + 6, o + 7, "right", k + 5, True),
                k + 6: ConceptEdge(o + 7, 0, "clause", k + 6, True),
            },
        )
        validate_dag_invariants(g)
        dags.append(g)

    lib, added = extract_stitch_macros(dags, max_new_macros=4, min_support=2, min_nodes=2, max_args=2)
    assert len(added) >= 2
    assert any(len(m.arg_slots) >= 1 for m in added)

    for dag in dags:
        rw = rewrite_dag_with_macros(dag, lib, realizer=realizer, verify_lossless=True)
        validate_dag_invariants(rw)
        assert realizer.realize(rw, macro_library=lib) == realizer.realize(dag)


def test_stitch_lossless_roundtrip_on_random_evolved_dags() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    rng = random.Random(777)
    tracker = ConceptInnovationTracker()

    # Build a burst-like clade of 16 related descendants sharing evolved sub-DAGs
    founder = create_initial_dag(lex, tracker, rng)
    clade = [founder.clone(new_genome_id=tracker.next_genome_id()) for _ in range(16)]
    for i in range(1, len(clade)):
        mutate_dag(clade[i], rng, tracker, lex)
        if i % 2 == 0:
            mutate_dag(clade[i], rng, tracker, lex)
        validate_dag_invariants(clade[i])

    lib, added = extract_stitch_macros(clade, max_new_macros=4, min_support=2, min_nodes=2)
    assert len(added) >= 1

    # Verify 100% lossless rewrite on EVERY member of the clade
    for g in clade:
        rw = rewrite_dag_with_macros(g, lib, realizer=realizer, verify_lossless=True)
        validate_dag_invariants(rw)
        assert realizer.realize(rw, macro_library=lib) == realizer.realize(g)


# ---------------------------------------------------------------------------
# 5. Localized Sub-DAG Surgical Edit (Phase 5) & JSON Serialization Round-Trip
# ---------------------------------------------------------------------------


def test_localized_subdag_edit_surgical_isolation() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    dag = _make_shared_motif_dag(
        1, 10, 100, e3_sym="ent:prism", e4_sym="ent:lattice", r2_sym="rel:transforms_into"
    )
    orig_snapshot = json.dumps(dag.to_dict(), sort_keys=True)
    orig_txt = realizer.realize(dag)

    # Surgically edit ONLY node 11 (ent:membrane -> ent:gyroscope) in Clause 1
    edited = localized_subdag_edit(dag, target_node_id=11, new_symbol_id="ent:gyroscope")
    validate_dag_invariants(edited)

    # Original DAG untouched
    assert json.dumps(dag.to_dict(), sort_keys=True) == orig_snapshot

    # Every other node & edge identical
    assert set(edited.nodes.keys()) == set(dag.nodes.keys())
    assert set(edited.edges.keys()) == set(dag.edges.keys())
    for nid in dag.nodes:
        if nid == 11:
            assert edited.nodes[nid].symbol_id == "ent:gyroscope"
        else:
            assert edited.nodes[nid].to_dict() == dag.nodes[nid].to_dict()
    for eid in dag.edges:
        assert edited.edges[eid].to_dict() == dag.edges[eid].to_dict()

    # Clause 1 updated; Clause 2 completely invariant!
    edited_txt = realizer.realize(edited)
    assert "membrane" in orig_txt and "gyroscope" not in orig_txt
    assert "gyroscope" in edited_txt and "membrane" not in edited_txt
    clause2_tail = ", while a prism transforms into a lattice."
    assert orig_txt.endswith(clause2_tail)
    assert edited_txt.endswith(clause2_tail)


def test_concept_dag_json_roundtrip_serialization() -> None:
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    rng = random.Random(2026)
    tracker = ConceptInnovationTracker()

    dag = create_initial_dag(lex, tracker, rng, generation=7)
    for _ in range(5):
        mutate_dag(dag, rng, tracker, lex)
    dag.ancestry_tags.update({"concept_12", "concept_41"})
    dag.is_burst_refined = True
    dag.species_id = 3
    validate_dag_invariants(dag)

    payload = json.dumps(dag.to_dict())
    restored = ConceptDAG.from_dict(json.loads(payload))
    validate_dag_invariants(restored)

    assert restored.to_dict() == dag.to_dict()
    assert restored.ancestry_tags == {"concept_12", "concept_41"}
    assert restored.is_burst_refined is True
    assert restored.species_id == 3
    assert realizer.realize(restored) == realizer.realize(dag)

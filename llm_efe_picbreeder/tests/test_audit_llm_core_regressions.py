"""Non-tautological regression tests for Round-2 Audit Remediation (Sections A, E, I, B8)."""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    ConceptEditSpec,
    ContinualEditRetentionBenchmark,
    _compute_concept_drifts,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    ColumnSweepReport,
    compute_fact_r,
    run_active_column_sweeps,
)
from llm_efe_picbreeder.engine.branching_archive import SymmetricConceptArchive
from llm_efe_picbreeder.observer.baselines import (
    OnlineWhitenedRffObserver,
    RawUnwhitenedRffObserver,
    WhitenedAsalKnnObserver,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_concept_dag.concept_dag import (
    ConceptDAG,
    ConceptDAGConfig,
    ConceptEdge,
    ConceptInnovationTracker,
    ConceptNode,
    ConceptNodeKind,
    create_initial_dag,
    crossover,
    mutate_dag,
    mutate_toggle_or_prune,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track2_concept_dag.lexicon import AtomicLexicon
from llm_efe_picbreeder.substrates.track2_concept_dag.realizer import DeterministicRealizer
from llm_efe_picbreeder.substrates.track2_concept_dag.stitch_macros import (
    MacroLibrary,
    extract_stitch_macros,
)
from llm_efe_picbreeder.substrates.track2_llm_mutator.llm_mutator import (
    BaseLLMMutator,
    LLMMutatorConfig,
    PropositionGenome,
    PropositionIDTracker,
    clean_generated_proposition,
)
from llm_efe_picbreeder.substrates.track2b_dsl.executor import (
    execute_program_ast,
    render_ast_expression,
)
from llm_efe_picbreeder.substrates.track2b_dsl.program_ast import (
    OUTPUT_NODE_ID,
    ProgramAST,
    ProgramEdge,
    ProgramNode,
    ProgramOp,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# I1: Concept-DAG MACRO_CALL arg protection, validation & unbound fallback
# ---------------------------------------------------------------------------


def test_i1_macro_fuzz_zero_keyerror_and_invariants() -> None:
    """Fuzz 2,000 macro-enabled ConceptDAG children -> 0 KeyError and 100% invariant pass."""
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    cfg = ConceptDAGConfig(
        insert_macro_rate=0.45,
        toggle_or_prune_rate=0.40,
        crossover_rate=0.50,
    )
    total_children = 0
    for seed in range(5):
        rng = random.Random(1000 + seed)
        tracker = ConceptInnovationTracker()
        lib = MacroLibrary()
        pop = [create_initial_dag(lex, tracker, rng) for _ in range(16)]
        for gen in range(25):
            tracker.reset_generation()
            if gen > 0 and gen % 5 == 0:
                extract_stitch_macros(pop, macro_library=lib, max_new_macros=2)
            next_pop: list[ConceptDAG] = []
            for _ in range(16):
                pa = rng.choice(pop)
                pb = rng.choice(pop)
                if rng.random() < cfg.crossover_rate:
                    child = crossover(pa, pb, rng, tracker, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth)
                else:
                    child = pa.clone(new_genome_id=tracker.next_genome_id(), generation=gen + 1)
                mutate_dag(child, rng, tracker, lex, macro_library=lib, config=cfg)
                validate_dag_invariants(child, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth, macro_library=lib)
                out = realizer.realize(child, macro_library=lib)
                assert isinstance(out, str) and len(out.strip()) > 0
                next_pop.append(child)
                total_children += 1
            pop = next_pop
    assert total_children == 2000


def test_i1_corrupted_unbound_macro_placeholder_fallback_and_validator() -> None:
    """Even a manually corrupted MACRO_CALL with disabled arg_0 is caught by validator and never KeyErrors in realizer."""
    lex = AtomicLexicon.default()
    realizer = DeterministicRealizer(lex)
    rng = random.Random(42)
    tracker = ConceptInnovationTracker()
    lib = MacroLibrary()
    pop = [create_initial_dag(lex, tracker, rng) for _ in range(12)]
    extract_stitch_macros(pop, macro_library=lib, max_new_macros=3)
    assert len(lib) > 0

    # Find a macro with >= 1 arg slot and build a DAG containing it
    macro = next((m for m in lib.macros.values() if len(m.arg_slots) >= 1), None)
    assert macro is not None
    dag = create_initial_dag(lex, tracker, rng)
    mac_id = tracker.next_node_id()
    dag.nodes[mac_id] = ConceptNode(node_id=mac_id, kind=ConceptNodeKind.MACRO_CALL, macro_id=macro.macro_id)
    ent_id = next(nid for nid, n in dag.nodes.items() if n.kind == ConceptNodeKind.LEAF_ENTITY)
    e_arg = ConceptEdge(in_id=ent_id, out_id=mac_id, role="arg_0", innovation=tracker.get_edge_innovation(ent_id, mac_id, "arg_0"), enabled=False)
    e_out = ConceptEdge(in_id=mac_id, out_id=dag.root_id, role="secondary", innovation=tracker.get_edge_innovation(mac_id, dag.root_id, "secondary"), enabled=True)
    dag.edges[e_arg.innovation] = e_arg
    dag.edges[e_out.innovation] = e_out

    with pytest.raises(AssertionError, match="disabled required arg roles|missing required arg roles"):
        validate_dag_invariants(dag, macro_library=lib)

    # Realizer must still produce a valid string without KeyError: -1
    txt = realizer.realize(dag, macro_library=lib)
    assert isinstance(txt, str) and len(txt.strip()) > 0


# ---------------------------------------------------------------------------
# I2 & I7: Compositional UFR drift probing & missing archive concept guard
# ---------------------------------------------------------------------------


def test_i2_concept_drifts_no_zero_padding_dilution() -> None:
    """Probed non-target concept mask eliminates 16x zero-padding dilution on LoRA."""
    m = 128
    probed = [0, 5, 10, 15, 20, 25, 30, 35, 40]  # K=9
    before = torch.zeros(m)
    after = torch.zeros(m)
    # Target 0 gains +1.0; every other probed concept drops by 0.5
    before[probed] = 1.0
    after[0] = 2.0
    for idx in probed[1:]:
        after[idx] = 0.5

    d_tgt, d_unrel_mean, d_unrel_max, _ = _compute_concept_drifts(
        before, after, target_idx=0, prev_edited_indices=set(), probed_indices=probed
    )
    assert math.isclose(d_tgt, 1.0, abs_tol=1e-6)
    assert math.isclose(d_unrel_mean, 0.5, abs_tol=1e-6)
    assert math.isclose(d_unrel_max, 0.5, abs_tol=1e-6)


def test_i7_track2_concept_dag_raises_on_missing_target_concept() -> None:
    """run_track2_concept_dag raises KeyError instead of silently falling back to row 0."""
    bench = ContinualEditRetentionBenchmark()
    specs = [
        ConceptEditSpec(
            edit_id="e0",
            target_concept_idx=99,
            target_concept_label="missing_concept",
            target_texts=["A calm river flows steadily."],
        )
    ]
    archive_dags = {0: {"id": 0}, 1: {"id": 1}}
    with pytest.raises(KeyError, match="99"):
        bench.run_track2_concept_dag(
            specs,
            archive_dags=archive_dags,
            realize_fn=lambda ds: [f"dag_{d['id']}" for d in ds],
            apply_localized_edit_fn=lambda d, sp, rng: d,
            score_texts_fn=lambda ts: torch.zeros((len(ts), 4)),
            compute_nll_fn=lambda ts: torch.zeros((len(ts),)),
        )


# ---------------------------------------------------------------------------
# I3: DSL partial SUB / MOD_SAFE / IF_GT render matches execution
# ---------------------------------------------------------------------------


def _make_partial_ast(op: ProgramOp, edges_spec: list[tuple[ProgramOp, str]]) -> ProgramAST:
    nodes: dict[int, ProgramNode] = {
        OUTPUT_NODE_ID: ProgramNode(node_id=OUTPUT_NODE_ID, op=ProgramOp.OUTPUT),
        1: ProgramNode(node_id=1, op=op),
    }
    edges: dict[int, ProgramEdge] = {
        100: ProgramEdge(in_id=1, out_id=OUTPUT_NODE_ID, role="arg0", weight=1.0, innovation=100, enabled=True)
    }
    for i, (in_op, role) in enumerate(edges_spec, start=2):
        nodes[i] = ProgramNode(node_id=i, op=in_op)
        edges[i] = ProgramEdge(in_id=i, out_id=1, role=role, weight=1.0, innovation=i, enabled=True)
    return ProgramAST(genome_id=1, nodes=nodes, edges=edges)


def test_i3_partial_sub_mod_safe_if_gt_render_matches_execution() -> None:
    # 1. SUB with only arg0=t -> executes t - 0 = t (NOT -t)
    ast_sub = _make_partial_ast(ProgramOp.SUB, [(ProgramOp.INPUT_T, "arg0")])
    expr_sub = render_ast_expression(ast_sub)
    res_sub = execute_program_ast(ast_sub)
    assert "-t" not in expr_sub
    assert float(res_sub.seq_16[-1]) > 0.0  # t is positive at the end of the 1D grid

    # 2. MOD_SAFE with only arg1=x -> executes fmod(0, clip(|x|, 1, 32)) = 0 -> rendered 0%x
    ast_mod = _make_partial_ast(ProgramOp.MOD_SAFE, [(ProgramOp.INPUT_X, "arg1")])
    expr_mod = render_ast_expression(ast_mod)
    res_mod = execute_program_ast(ast_mod)
    assert "0%x" in expr_mod
    assert np.allclose(res_mod.seq_16, 0.0)

    # 3. IF_GT with cond=x and else=y (no then) -> rendered x>0?0:y
    ast_if1 = _make_partial_ast(ProgramOp.IF_GT, [(ProgramOp.INPUT_X, "cond"), (ProgramOp.INPUT_Y, "else")])
    expr_if1 = render_ast_expression(ast_if1)
    assert "x>0?0:y" in expr_if1

    # 4. IF_GT with then=t and else=y (no cond) -> rendered 0>0?t:y
    ast_if2 = _make_partial_ast(ProgramOp.IF_GT, [(ProgramOp.INPUT_T, "then"), (ProgramOp.INPUT_Y, "else")])
    expr_if2 = render_ast_expression(ast_if2)
    assert "0>0?t:y" in expr_if2


# ---------------------------------------------------------------------------
# I5 & I6: LLM mutator fallback label & abbreviation-safe sentence cleaning
# ---------------------------------------------------------------------------


def test_i5_llm_mutator_fallback_labeled_fallback_copy() -> None:
    mut = BaseLLMMutator(
        config=LLMMutatorConfig(max_retries=1),
        generate_fn=lambda _op, suffixes, _rng: ["###@@@"] * len(suffixes),
    )
    tracker = PropositionIDTracker()
    pa = PropositionGenome(genome_id=tracker.next_genome_id(), text="Large rivers carry rich mineral sediment toward coastal marshes every spring.")
    pb = PropositionGenome(genome_id=tracker.next_genome_id(), text="Alpine glaciers carve deep U-shaped valleys through hard granite bedrock over millennia.")
    children = mut.apply_batch_mutations(
        [("conceptual_bridge", pa, pb), ("domain_pivot", pa, None)],
        tracker,
        random.Random(7),
        generation=1,
    )
    assert len(children) == 2
    for ch in children:
        assert ch.operator == "fallback_copy"
        assert ch.parents == (pa.genome_id,)
        assert ch.text == pa.text


def test_i6_clean_generated_proposition_preserves_abbreviations() -> None:
    s_us = "Many large farms across the central plains of the U.S. grow corn and wheat for export."
    out_us = clean_generated_proposition(s_us)
    assert out_us == s_us

    s_dr = "The modern suspension bridge was designed by Dr. Hale to withstand severe coastal windstorms."
    out_dr = clean_generated_proposition(s_dr)
    assert out_dr == s_dr


# ---------------------------------------------------------------------------
# E1, E5, E6: Non-finite residual handling & unseeded stochastic Gumbel
# ---------------------------------------------------------------------------


def _make_frozen_whitening(d_in: int = 32, d_out: int = 12) -> FrozenWhiteningProjection:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn((128, d_in), generator=gen)
    return FrozenWhiteningProjection(r_rogue=2, d_out=d_out, eta_shrinkage=0.1).fit(x)


def test_e1_e6_nonfinite_residual_returns_neginf_and_never_wins() -> None:
    wh = _make_frozen_whitening(d_in=32, d_out=12)
    obs_frozen = WhitenedBatchRffBlrObserver(wh, num_features=64, seed=42)
    obs_raw = RawUnwhitenedRffObserver(embed_dim=32, num_features=64, seed=42)
    obs_online = OnlineWhitenedRffObserver(wh, num_features=64, seed=42)
    obs_knn = WhitenedAsalKnnObserver(wh, k=3)

    gen = torch.Generator().manual_seed(123)
    warm = torch.randn((24, 2, 32), generator=gen)
    for obs in (obs_frozen, obs_raw, obs_online, obs_knn):
        obs.update(warm)

    batch = torch.randn((10, 2, 32), generator=gen)
    batch[0, 0, 3] = float("nan")
    prag = torch.linspace(0.1, 1.0, 10)

    for obs in (obs_frozen, obs_raw, obs_online, obs_knn):
        sc = obs.score(batch)
        assert float(sc.score[0].item()) == float("-inf")
        assert torch.isfinite(sc.score[1:]).all()

        # Deterministic without pragmatic
        sel_det = obs.select_batch_parents(batch, m_parents=4, stochastic=False)
        assert 0 not in sel_det.selected_indices

        # Stochastic with pragmatic across 25 seeds
        for s in range(25):
            sel_st = obs.select_batch_parents(
                batch, m_parents=4, pragmatic_scores=prag, stochastic=True, seed=s
            )
            assert 0 not in sel_st.selected_indices


def test_e5_stochastic_seed_none_is_not_deterministic() -> None:
    wh = _make_frozen_whitening(d_in=24, d_out=8)
    obs = WhitenedBatchRffBlrObserver(wh, num_features=32, seed=42)
    x = torch.randn((16, 24))
    picks = {
        tuple(obs.select_batch_parents(x, m_parents=4, stochastic=True, seed=None, beta=0.5).selected_indices)
        for _ in range(12)
    }
    assert len(picks) > 1


# ---------------------------------------------------------------------------
# E2: Frontier pool refreshes via rescore_frontier & gates unverified Tail-NLL
# ---------------------------------------------------------------------------


class _DummyGenome:
    def __init__(self, gid: int) -> None:
        self.genome_id = gid
        self.parents: tuple[int, ...] = ()

    def clone(self) -> _DummyGenome:
        return _DummyGenome(self.genome_id)


def test_e2_frontier_rescores_and_gates_unverified() -> None:
    wh = _make_frozen_whitening(d_in=24, d_out=8)
    obs = WhitenedBatchRffBlrObserver(wh, num_features=64, seed=42)
    arch = SymmetricConceptArchive(slots_per_niche=2, max_frontier_size=8, min_r_nat=-0.5)

    gen = torch.Generator().manual_seed(99)
    # 1. Unverified candidate must be rejected from frontier when allow_frontier=False
    z0 = torch.randn((1, 8), generator=gen)
    ins_unver = arch.insert(
        _DummyGenome(999),
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.1,
        margin_eot=0.0,
        u_eot_sd=0.1,
        bald_score=10.0,
        generation=0,
        z_white=z0[0],
        r_nat=0.0,
        allow_frontier=False,
    )
    assert ins_unver["frontier_added"] is False
    assert len(arch.frontier_pool) == 0

    # 2. Fill frontier at Gen 0, update observer on those points, rescore, then later-gen novel points enter!
    gid = 1
    early_z = torch.randn((8, 8), generator=gen)
    early_bald = obs.score(early_z, already_whitened=True).score
    for i in range(8):
        arch.insert(
            _DummyGenome(gid),
            concept_idx=i % 4,
            concept_label=f"c{i % 4}",
            u_detail_eot=0.1,
            margin_eot=0.0,
            u_eot_sd=0.1,
            bald_score=float(early_bald[i].item()),
            generation=0,
            z_white=early_z[i],
            r_nat=0.0,
            allow_frontier=True,
        )
        gid += 1

    # Update posterior repeatedly on early_z so its current BALD drops
    for _ in range(15):
        obs.update(early_z, already_whitened=True)

    n_rescored = arch.rescore_frontier(obs)
    assert n_rescored == 8

    # Now insert fresh unseen points from Gen 20; they must displace stale Gen-0 entries
    late_z = torch.randn((8, 8), generator=gen) * 3.0
    late_bald = obs.score(late_z, already_whitened=True).score
    late_admitted = 0
    for i in range(8):
        ins = arch.insert(
            _DummyGenome(gid),
            concept_idx=i % 4,
            concept_label=f"c{i % 4}",
            u_detail_eot=0.1,
            margin_eot=0.0,
            u_eot_sd=0.1,
            bald_score=float(late_bald[i].item()),
            generation=20,
            z_white=late_z[i],
            r_nat=0.0,
            allow_frontier=True,
        )
        gid += 1
        if ins["frontier_added"]:
            late_admitted += 1

    assert late_admitted >= 4
    assert any(e.generation == 20 for e in arch.frontier_pool)


# ---------------------------------------------------------------------------
# E3: Float32 fused concept-slice SAE avoids BF16 cancellation error
# ---------------------------------------------------------------------------


def test_e3_fused_sae_concept_slice_fp32_accuracy_under_offset_cancellation() -> None:
    torch.manual_seed(42)
    d_model, d_sae = 64, 128
    W_enc = torch.randn(d_model, d_sae, dtype=torch.float32) * 0.25
    b_enc = torch.randn(d_sae, dtype=torch.float32) * 0.1
    W_dec = torch.randn(d_sae, d_model, dtype=torch.float32) * 0.1
    b_dec = torch.randn(d_model, dtype=torch.float32) * 10.0  # Large 10x offset!

    sae_bf16 = PureTorchSAE(
        W_enc=W_enc.to(torch.bfloat16),
        b_enc=b_enc.to(torch.bfloat16),
        W_dec=W_dec.to(torch.bfloat16),
        b_dec=b_dec.to(torch.bfloat16),
        kind="relu",
        apply_b_dec_to_input=True,
        center_input_mean=False,
    )
    # x ≈ b_dec + small delta (strong cancellation regime!)
    delta = torch.randn(32, d_model, dtype=torch.float32) * 1.0
    x = b_dec.unsqueeze(0) + delta
    idx = torch.arange(0, 32, dtype=torch.long)

    # Reference in float64 using the exact bf16-stored weights
    ref_pre = (x.double() - sae_bf16.b_dec.double()) @ sae_bf16.W_enc[:, idx].double() + sae_bf16.b_enc[idx].double()
    ref_act = torch.relu(ref_pre).float()

    fused_act = sae_bf16.encode(x, concept_idx=idx)
    assert fused_act.dtype == torch.float32
    pos = ref_act > 0.05
    assert int(pos.sum().item()) > 20
    rel_err = ((fused_act[pos] - ref_act[pos]).abs() / ref_act[pos]).median().item()
    assert rel_err < 1e-2


# ---------------------------------------------------------------------------
# A1: Phase 3 verdict & report are dynamic (no frozen literals, GO reachable)
# ---------------------------------------------------------------------------


def _load_script_module(rel_path: str, name: str):
    p = Path(__file__).resolve().parents[1] / rel_path
    spec = importlib.util.spec_from_file_location(name, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_a1_phase3_verdict_and_report_dynamic_and_go_reachable() -> None:
    p3 = _load_script_module("scripts/run_phase3_sae_eot_ablation.py", "_test_p3_mod")

    gates = {
        "gate1_yield_vs_pure_epistemic": {
            "passed_valid_niches_3x": True,
            "passed_strict_eval_yield": True,
            "valid_niches_v5_ratio": 4.5,
            "valid_niches_v5_wins": "5/5",
            "eval_v5_ratio": 3.5,
            "archive_v5_ratio": 3.2,
        },
        "gate2_super_additive_vs_madlibs_null": {"passed": True},
        "gate3_multiview_fp_vs_no_eot": {"passed": True, "v5_reduction_ratio": 3.1, "v5_wins": "5/5"},
        "gate4_beats_naive_sae_traps": {"passed": True},
        "gate5_beats_fixed_single_concept": {"passed": True},
        "gate6_beats_no_bald_pragmatic": {"passed": True},
    }
    elites = [
        {
            "rank": i + 1,
            "concept_idx": i,
            "sae_feature_id": 100 + i,
            "top_trigger_tokens": ["river", "valley"],
            "u_detail_v2": 0.8,
            "u_detail_v5": 0.78,
            "v5_pass": True,
            "delta_comp_v2": 0.4,
            "delta_comp_v5": 0.38,
            "nll": 3.7,
            "realized_text": f"Unique clean proposition number {i}.",
        }
        for i in range(16)
    ]

    # Without matching blind audit records -> all UNAUDITED, NOT inheriting stale FAIL labels
    v_un = p3.build_h2_verdict_summary(gates, elites, blind_audit_records=None, blind_seed=42, max_exploit_deepity_rate=0.15)
    assert v_un["blind_top16_audit"]["total_audited"] == 0
    assert v_un["blind_top16_audit"]["total_unaudited"] == 16
    assert v_un["overall_go"] is False
    assert all(r["blind_verdict"] == "UNAUDITED" for r in v_un["blind_top16_audit"]["rows"])

    # With matching passing blind audit records keyed by (seed, realized_text) -> GO is reachable!
    pass_records = [
        {"seed": 42, "realized_text": e["realized_text"], "verdict": "PASS", "categories": [], "notes": "clean"}
        for e in elites
    ]
    v_go = p3.build_h2_verdict_summary(gates, elites, blind_audit_records=pass_records, blind_seed=42, max_exploit_deepity_rate=0.15)
    assert v_go["blind_top16_audit"]["passed"] is True
    assert v_go["overall_go"] is True
    assert v_go["overall_h2_verdict"] == "GO"

    # Markdown report must NOT contain frozen Phase-3 literals like 41.6 ± 6.6 or p_two=0.6875
    def _stat(m: float, sd: float = 1.0) -> dict[str, float]:
        return {"mean": m, "sd_ddof1": sd}

    def _r_entry(v: float) -> dict[str, dict[str, float]]:
        return {
            "valid_niches_v5": _stat(v),
            "valid_niches_v2": _stat(v),
            "positive_yield_eval_v5_pct": _stat(80.0),
            "positive_yield_archive_v5_pct": _stat(90.0),
            "delta_comp_v2_mean": _stat(0.42, 0.02),
            "delta_comp_v5_mean": _stat(0.40, 0.02),
            "fp_rate_v5_vs_v1_raw_pct": _stat(1.5, 0.2),
            "fp_rate_ho3_vs_v1_raw_pct": _stat(1.0, 0.2),
            "max_u_detail_v5": _stat(0.90, 0.05),
            "top8_u_detail_v5": _stat(0.75, 0.05),
            "mean_nll": _stat(3.8, 0.1),
            "mean_dark_matter": _stat(0.12, 0.01),
            "rbf_gram_erank": _stat(12.0, 0.5),
            "vendi_cosine": _stat(8.0, 0.4),
            "koleo_entropy": _stat(1.2, 0.1),
            "lag10_revisit_rate": _stat(0.01, 0.002),
            "total_evals": _stat(1000.0, 0.0),
            "total_view_forward_passes": _stat(2000.0, 0.0),
        }

    summary_mock = {
        "timestamp_utc": "2026-12-09T00:00:00Z",
        "seeds": [42, 137, 256, 512, 1024],
        "outer_gens": 10,
        "outer_pop": 48,
        "outer_parents": 12,
        "cumulative_run_wall_time_sec": 120.0,
        "whitening_and_concepts_pt": "outputs/p0/whitening_and_concepts.pt",
        "teacher_meta": {
            "model_id": "google/gemma-3-1b-pt",
            "hook_layer": 17,
            "hook_site": "resid_post",
            "apply_b_dec_to_input": False,
            "num_pos_concepts": 256,
            "num_neg_controls": 12,
            "whitening_d_out": 128,
        },
        "lexicon_screening": {
            "total_original": 200,
            "total_retained": 180,
            "total_removed": 20,
            "removed_reason_counts": {"exact": 10, "stem": 5, "prefix": 5},
            "verify_disjoint": True,
        },
        "regimes_executed": ["full_curated_sae_eot", "pure_epistemic", "no_eot_single_view"],
        "regime_summaries": {
            "full_curated_sae_eot": _r_entry(25.0),
            "pure_epistemic": _r_entry(5.0),
            "no_eot_single_view": _r_entry(20.0),
        },
        "paired_vs_full": {},
        "h2_quantitative_gates": gates,
        "h2_verdict": v_go,
        "naive_sae_trap_summary": {},
        "seed42_top16": elites,
        "output_files": {"figure_png": "fig.png"},
    }
    md = p3.render_phase3_markdown_report(summary_mock)
    assert "41.6 ± 6.6" not in md
    assert "p_two=0.6875" not in md
    assert "16/16 (100.0%)` FAIL" not in md
    assert "25.0 ± 1.0" in md
    assert "`GO`" in md

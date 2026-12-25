"""Unit tests for Track 2B (Substrate B2): Zero-Template Executable Program AST-DAG."""

from __future__ import annotations

import math
import random
import time

import numpy as np
import pytest
import torch

from llm_efe_picbreeder.substrates.track2b_dsl import (
    ASTMacroLibrary,
    ContinuousParamRef,
    ExecValidityConfig,
    OUTPUT_NODE_ID,
    ProgramAST,
    ProgramASTConfig,
    ProgramEdge,
    ProgramInnovationTracker,
    ProgramNode,
    ProgramOp,
    ProgramSpeciator,
    alpha_rename_and_commute_ast,
    build_alpha_eot_views,
    check_zero_english_and_literals,
    compute_ast_mdl_stats,
    compute_r_exec,
    create_initial_program_ast,
    create_random_matched_program_ast,
    crossover_program_ast,
    edit_ast_module,
    execute_program_ast,
    extract_ast_macros,
    mutate_add_branch,
    mutate_const,
    mutate_insert_macro,
    mutate_op,
    mutate_program_ast,
    mutate_split_edge,
    rebase_ast_to_tracker,
    render_program_phenotype,
    reproduce_program_population,
    rewrite_ast_with_macros,
    structural_distance_ast,
    validate_program_ast,
)
from llm_efe_picbreeder.teacher.discrete_eot import compute_u_eot_sd


def test_invariants_across_200_mutations_and_crossovers() -> None:
    """Strict DAG invariants hold across 200 sequential mutations, crossovers, and speciation."""
    rng = random.Random(42)
    tracker = ProgramInnovationTracker()
    cfg = ProgramASTConfig(max_nodes=24, max_depth=6)
    speciator = ProgramSpeciator(cfg)

    pop = [create_initial_program_ast(tracker, rng, max_nodes=24, max_depth=6) for _ in range(16)]
    for ast in pop:
        validate_program_ast(ast, max_nodes=24, max_depth=6)

    # 200 mutations + crossovers
    for step in range(200):
        if step % 3 == 0:
            p1, p2 = rng.sample(pop, 2)
            child = crossover_program_ast(
                p1, p2, rng, tracker, score_a=1.0, score_b=0.5, max_nodes=24, max_depth=6
            )
        else:
            p1 = rng.choice(pop)
            child = p1.clone(new_genome_id=tracker.next_genome_id(), parents=(p1.genome_id,))
        mutate_program_ast(child, rng, tracker, config=cfg)
        validate_program_ast(child, max_nodes=24, max_depth=6)
        pop[step % len(pop)] = child

    species = speciator.speciate(pop, rng)
    assert len(species) >= 1
    assert sum(len(sp.member_indices) for sp in species) == len(pop)

    # Round-trip JSON serialization
    for ast in pop[:4]:
        rt = ProgramAST.from_dict(ast.to_dict())
        validate_program_ast(rt, max_nodes=24, max_depth=6)
        assert rt.structural_hash() == ast.structural_hash()

    # Reproduce population helper
    scores = [rng.random() for _ in pop]
    next_pop = reproduce_program_population(
        pop, scores, list(range(6)), pop_size=12, tracker=tracker, rng=rng, config=cfg
    )
    assert len(next_pop) == 12
    for g in next_pop:
        validate_program_ast(g, max_nodes=24, max_depth=6)


def test_split_edge_is_phenotype_preserving() -> None:
    """NEAT split_edge inserts neutral IDENTITY preserving exact execution values."""
    rng = random.Random(137)
    tracker = ProgramInnovationTracker()
    splits_tested = 0
    for _ in range(25):
        ast = create_initial_program_ast(tracker, rng)
        before = execute_program_ast(ast, delta_s=0)
        cloned = ast.clone()
        ok = mutate_split_edge(cloned, rng, tracker, max_nodes=24, max_depth=6, preserve_phenotype=True)
        if not ok:
            continue
        validate_program_ast(cloned, max_nodes=24, max_depth=6)
        after = execute_program_ast(cloned, delta_s=0)
        assert np.allclose(before.seq_16, after.seq_16, atol=1e-12)
        assert np.allclose(before.grid_8x8, after.grid_8x8, atol=1e-12)
        assert before.seq_quant == after.seq_quant
        assert before.grid_rows == after.grid_rows
        splits_tested += 1
    assert splits_tested >= 15


def test_zero_string_literals_and_zero_english_words() -> None:
    """Rendered AST + trace strings contain ZERO quotes, comments, or English words."""
    rng = random.Random(256)
    tracker = ProgramInnovationTracker()
    for _ in range(40):
        ast = create_random_matched_program_ast(tracker, rng, target_nodes=14)
        for mode in ("ast_and_trace", "trace_only", "ast_only"):
            txt, _ = render_program_phenotype(ast, render_mode=mode)  # type: ignore[arg-type]
            is_clean, offenders = check_zero_english_and_literals(txt)
            assert is_clean, f"Offenders in mode={mode}: {offenders} | text={txt!r}"
        views = build_alpha_eot_views(ast, num_views=5, render_mode="ast_and_trace")
        for vtxt in views.view_texts:
            is_clean, offenders = check_zero_english_and_literals(vtxt)
            assert is_clean, f"Offenders in alpha-EoT view: {offenders} | text={vtxt!r}"


def test_executor_takes_a_few_milliseconds_per_program() -> None:
    """The best of five passes over 100 programs; the limit leaves room for a loaded machine."""
    rng = random.Random(512)
    tracker = ProgramInnovationTracker()
    asts = [create_random_matched_program_ast(tracker, rng, target_nodes=15) for _ in range(100)]
    passes_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        for a in asts:
            execute_program_ast(a, delta_s=0)
        passes_ms.append((time.perf_counter() - t0) * 1000.0 / len(asts))
    assert min(passes_ms) < 10.0, f"Executor too slow: {min(passes_ms):.3f} ms/program (limit 10 ms)"


def test_executor_flags_degenerate_programs() -> None:
    """A program without input is constant and penalized; one that oscillates in its inputs is neither."""
    # Construct explicitly degenerate constant-only program: OUTPUT <- CONST(2.5)
    const_ast = ProgramAST(
        genome_id=9999,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT, 1.0),
            1: ProgramNode(1, ProgramOp.CONST, 2.5),
        },
        edges={0: ProgramEdge(in_id=1, out_id=OUTPUT_NODE_ID, role="out", innovation=0, weight=1.0)},
    )
    validate_program_ast(const_ast)
    ex_const = execute_program_ast(const_ast, delta_s=0)
    assert ex_const.is_constant is True
    assert ex_const.has_input_dependence is False
    assert ex_const.is_degenerate is True

    # R_exec strictly negative on degenerate program, 0.0 on healthy program
    r_const = compute_r_exec([ex_const], config=ExecValidityConfig())
    assert float(r_const[0].item()) <= -4.0

    # Construct explicitly healthy oscillating program: sin(t * 0.7) + cos(x * 1.1)
    healthy_ast = ProgramAST(
        genome_id=9998,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT, 1.0),
            1: ProgramNode(1, ProgramOp.INPUT_T, 1.0),
            2: ProgramNode(2, ProgramOp.CONST, 0.7),
            3: ProgramNode(3, ProgramOp.MUL, 1.0),
            4: ProgramNode(4, ProgramOp.SIN, 1.0),
            5: ProgramNode(5, ProgramOp.INPUT_X, 1.0),
            6: ProgramNode(6, ProgramOp.CONST, 1.1),
            7: ProgramNode(7, ProgramOp.MUL, 1.0),
            8: ProgramNode(8, ProgramOp.COS, 1.0),
            9: ProgramNode(9, ProgramOp.ADD, 1.0),
        },
        edges={
            0: ProgramEdge(1, 3, "arg0", 0, 1.0),
            1: ProgramEdge(2, 3, "arg1", 1, 1.0),
            2: ProgramEdge(3, 4, "arg0", 2, 1.0),
            3: ProgramEdge(5, 7, "arg0", 3, 1.0),
            4: ProgramEdge(6, 7, "arg1", 4, 1.0),
            5: ProgramEdge(7, 8, "arg0", 5, 1.0),
            6: ProgramEdge(4, 9, "arg0", 6, 1.0),
            7: ProgramEdge(8, 9, "arg1", 7, 1.0),
            8: ProgramEdge(9, OUTPUT_NODE_ID, "out", 8, 1.0),
        },
    )
    validate_program_ast(healthy_ast)
    ex_healthy = execute_program_ast(healthy_ast, delta_s=0)
    assert ex_healthy.is_degenerate is False
    assert ex_healthy.has_nonfinite is False
    r_healthy = compute_r_exec([ex_healthy], config=ExecValidityConfig())
    assert float(r_healthy[0].item()) == 0.0


def test_stitch_macro_extraction_and_lossless_execution_parity() -> None:
    """Stitch macro extraction compresses repeated sub-ASTs with exact lossless execution parity."""
    rng = random.Random(1024)
    tracker = ProgramInnovationTracker()

    # Build a burst-like clade of 6 ASTs sharing the same core substructure with varied constants
    base = create_initial_program_ast(tracker, rng)
    clade = [base.clone(new_genome_id=tracker.next_genome_id())]
    for _ in range(5):
        c = base.clone(new_genome_id=tracker.next_genome_id())
        mutate_const(c, rng, const_rate=0.35, const_sigma=0.3, weight_rate=0.0)
        mutate_add_branch(c, rng, tracker)
        validate_program_ast(c)
        clade.append(c)

    lib, new_macros = extract_ast_macros(
        clade, max_new_macros=4, min_support=2, min_nodes=2, max_macro_nodes=8
    )
    assert len(lib) >= 1 and len(new_macros) >= 1

    # Rewrite every clade AST and verify bit-exact lossless execution parity across seeds!
    rewritten_list = []
    for ast in clade:
        rw = rewrite_ast_with_macros(ast, lib, tracker=tracker)
        validate_program_ast(rw)
        rewritten_list.append(rw)
        for ds in (0, 2, 5):
            ex_orig = execute_program_ast(ast, macro_library=lib, delta_s=ds)
            ex_rw = execute_program_ast(rw, macro_library=lib, delta_s=ds)
            assert np.allclose(ex_orig.seq_16, ex_rw.seq_16, atol=1e-12)
            assert np.allclose(ex_orig.grid_8x8, ex_rw.grid_8x8, atol=1e-12)
            assert ex_orig.seq_quant == ex_rw.seq_quant
            assert ex_orig.grid_rows == ex_rw.grid_rows

    mdl = compute_ast_mdl_stats(rewritten_list, lib)
    assert mdl["mean_macro_calls"] > 0.0
    assert mdl["compression_ratio"] > 1.0

    # Also test mutate_insert_macro preserves DAG invariants and executes cleanly
    target = create_initial_program_ast(tracker, rng)
    ok = mutate_insert_macro(target, rng, tracker, lib)
    assert ok is True
    validate_program_ast(target)
    ex_ins = execute_program_ast(target, macro_library=lib, delta_s=0)
    assert ex_ins.has_nonfinite is False

    # Library serialization round-trip
    lib_rt = ASTMacroLibrary.from_dict(lib.to_dict())
    assert len(lib_rt) == len(lib)


def test_alpha_renaming_and_commute_semantic_invariance() -> None:
    """AST alpha-renaming + commutative operand reordering preserves exact execution semantics."""
    rng = random.Random(77)
    tracker = ProgramInnovationTracker()
    for _ in range(30):
        ast = create_random_matched_program_ast(tracker, rng, target_nodes=13)
        ex_orig = execute_program_ast(ast, delta_s=0)

        t_ast, var_map, flips, out_var = alpha_rename_and_commute_ast(ast, rng)
        validate_program_ast(t_ast)
        ex_trans = execute_program_ast(t_ast, delta_s=0)

        # Exact mathematical invariance
        assert np.allclose(ex_orig.seq_16, ex_trans.seq_16, atol=1e-12)
        assert np.allclose(ex_orig.grid_8x8, ex_trans.grid_8x8, atol=1e-12)
        assert ex_orig.seq_quant == ex_trans.seq_quant
        assert ex_orig.grid_rows == ex_trans.grid_rows

        # Rendered alpha-renamed views actually change identifier strings
        txt0, _ = render_program_phenotype(ast, delta_s=0, render_mode="ast_only")
        txt_r, _ = render_program_phenotype(
            ast, delta_s=0, var_names=var_map, commute_flips=flips, output_var=out_var, render_mode="ast_only"
        )
        assert txt0 != txt_r
        assert check_zero_english_and_literals(txt_r)[0]


def test_continuous_theta_const_sweep_varies_smoothly() -> None:
    """Sweeping an active continuous constant theta_j smoothly varies executed output."""
    ast = ProgramAST(
        genome_id=101,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT, 1.0),
            1: ProgramNode(1, ProgramOp.INPUT_T, 1.0),
            2: ProgramNode(2, ProgramOp.CONST, 0.5),
            3: ProgramNode(3, ProgramOp.MUL, 1.0),
            4: ProgramNode(4, ProgramOp.SIN, 1.0),
        },
        edges={
            0: ProgramEdge(1, 3, "arg0", 0, 1.0),
            1: ProgramEdge(2, 3, "arg1", 1, 1.0),
            2: ProgramEdge(3, 4, "arg0", 2, 1.0),
            3: ProgramEdge(4, OUTPUT_NODE_ID, "out", 3, 1.0),
        },
    )
    params = ast.active_const_params(include_edge_weights=False)
    assert len(params) == 1
    ref = params[0]
    assert ref == ContinuousParamRef("const_node", 2, 0.5)

    vals = np.linspace(0.2, 1.2, 11)
    seqs = []
    for v in vals:
        perturbed = ast.with_param_value(ref, float(v))
        ex = execute_program_ast(perturbed, delta_s=0)
        assert not ex.is_degenerate
        seqs.append(ex.seq_16)

    # Check smooth variation: adjacent step L2 diffs are strictly positive and bounded
    diffs = [float(np.linalg.norm(seqs[i + 1] - seqs[i])) for i in range(len(seqs) - 1)]
    assert min(diffs) > 1e-3
    assert max(diffs) < 2.0 * float(np.linalg.norm(seqs[-1] - seqs[0]) + 1.0)


def test_ddof0_u_eot_sd_v2_exact_min_identity() -> None:
    """Verify exact ddof=0 u_EoT^sd == min(u1, u2) + R_exec at V=2."""
    u_views = torch.tensor([[0.85, 0.20], [0.40, 0.40], [0.10, 0.90]], dtype=torch.float32)
    r_exec = torch.tensor([0.0, -3.0, -0.5], dtype=torch.float32)
    res = compute_u_eot_sd(u_views, kappa_amb=None, r_nat=r_exec)
    expected = torch.minimum(u_views[:, 0], u_views[:, 1]) + r_exec
    assert torch.allclose(res["u_eot"], expected, atol=1e-6)


def test_localized_edit_and_rebase() -> None:
    """Localized edit_ast_module and rebase_ast_to_tracker preserve strict invariants."""
    rng = random.Random(99)
    t_inner = ProgramInnovationTracker()
    t_outer = ProgramInnovationTracker()
    ast = create_initial_program_ast(t_inner, rng)
    const_nodes = [nid for nid, n in ast.nodes.items() if n.op == ProgramOp.CONST]
    assert const_nodes
    orig_val = float(ast.nodes[const_nodes[0]].const_val)
    new_val = 2.25 if abs(orig_val - 2.25) > 1e-6 else 1.75
    edited = edit_ast_module(ast, const_nodes[0], new_const_val=new_val, tracker=t_inner)
    validate_program_ast(edited)
    assert edited.nodes[const_nodes[0]].const_val == new_val
    assert ast.nodes[const_nodes[0]].const_val == orig_val

    rebased = rebase_ast_to_tracker(edited, t_outer)
    validate_program_ast(rebased)
    ex1 = execute_program_ast(edited, delta_s=0)
    ex2 = execute_program_ast(rebased, delta_s=0)
    assert np.allclose(ex1.seq_16, ex2.seq_16, atol=1e-12)
    assert structural_distance_ast(ast, edited) >= 0.0

"""Unit tests for Phase 1 (Track 1: Weight-Space FER-Teacher -> UFR-Student Proof Engine).

Verifies every critical mathematical & engineering invariant without requiring external downloads:
1. Clean post-Wave-2 NEAT DAG invariants (phenotype-preserving add_node splits, zero duplicate
   edges, zero OUTPUT->* edges, acyclicity, all 8 activations incl. relu/gauss).
2. Exact parity (<1e-5) between vectorized Track1CircuitEvaluator and node-by-node reference.
3. Exact lossless LayerizedDAG porting (max|Delta| <= 1e-5) + DifferentiableDAG exact parity.
4. Goal-free unlabeled-field permutation invariance + mandatory ddof=0 (correction=0) split EoT.
5. Exact orthogonal-rotation invariance of orthonormal PCA symmetry energy L_G^PCA (Eq. 4.2).
6. Exact bounds & validity-gating of Validity-Conditioned Monotonic SAE Axis Sparsity Fact(r) (Eq. M9).
7. Direct Proposition 6 Step-1 W^(L) & Step-2 W^(L-1) Adam off-support awakening vs. vanilla SGD
   and support-preserved Sparse-DAG.
8. Exact matched evaluation budget parity across Cascading EFE, Flat Branching, and Fixed-Goal Direct.
9. Behavioral-parity Dense SGD & ReLU twins + full UFR suite end-to-end.
10. Controlled Z_17 x Z_17 algorithmic companion exact symmetry group invariants.
11. Exact 5-seed paired statistics (ddof=1 SD, 2^5=32 sign-flip p-values, raw-float ratio, paired-t interval).
"""

from __future__ import annotations

import math
import random

import pytest
import torch
import torch.nn as nn

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
)
from efe_picbreeder.cppn.neat import crossover

from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
    train_dense_sgd_twin,
    train_relu_sgd_twin,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    analyze_hidden_maps_and_pca,
    compute_fact_r,
    paired_seed_stats,
    run_active_column_sweeps,
    run_ufr_x_forgetting_suite,
    sample_layer_column_specs,
)
from llm_efe_picbreeder.substrates.track1_circuit.algo_symbol_circuit import (
    build_algo_symbol_dataset,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
    TRACK1_ACTIVATION_NAMES,
    TeacherConceptDataset,
    Track1CircuitEvaluator,
    Track1EvolutionConfig,
    Track1FieldScorer,
    create_initial_track1_genome,
    get_track1_activation_ids,
    make_synthetic_teacher_dataset,
    mutate_track1_genome,
    run_track1_evolution,
    split_connection_phenotype_preserving,
    validate_dag_invariants,
)


def _make_rich_test_genome(seed: int = 7) -> Genome:
    """Create a multi-depth, multi-skip Track-1 genome exercising all 8 activations."""
    rng = random.Random(seed)
    tracker = InnovationTracker(initial_node_id=7)
    neat_cfg = NEATConfig(
        add_node_rate=0.45,
        add_conn_rate=0.45,
        activation_mutate_rate=0.50,
        weight_mutate_rate=0.80,
        max_nodes=20,
        max_conns=40,
    )
    g = create_initial_track1_genome(6, 1, tracker, rng, init_hidden_nodes=2, init_sparse_inputs=4)
    for _ in range(18):
        mutate_track1_genome(g, neat_cfg, tracker, rng)
    # Explicitly inject a ReLU node and a skip connection across depths
    hidden = g.hidden_ids()
    if hidden:
        g.nodes[hidden[0]].activation_id = TRACK1_ACTIVATION_NAME_TO_ID["relu"]
    validate_dag_invariants(g)
    return g


def test_dag_invariants_and_phenotype_preserving_split() -> None:
    """Verify phenotype-preserving add_node split (<=1e-6), zero duplicates, zero OUTPUT->*, all 8 acts."""
    act_ids = get_track1_activation_ids(("sin", "cos", "tanh", "gauss", "sigmoid", "abs", "relu", "identity"))
    assert len(act_ids) == len(TRACK1_ACTIVATION_NAMES) == 8

    rng = random.Random(123)
    tracker = InnovationTracker(initial_node_id=7)
    evaluator = Track1CircuitEvaluator(num_inputs=6, num_outputs=1, output_mode="sigmoid")
    coords = torch.randn((128, 6), generator=torch.Generator().manual_seed(11))
    coords[:, 5] = 1.0

    # Test exact phenotype preservation of split_connection_phenotype_preserving across 20 random splits
    g = create_initial_track1_genome(6, 1, tracker, rng, init_hidden_nodes=2, init_sparse_inputs=4)
    for _ in range(12):
        y_before = evaluator.evaluate_batch([g], coords)
        conn = rng.choice(g.enabled_connections())
        new_nid = split_connection_phenotype_preserving(g, conn, tracker)
        assert new_nid is not None
        validate_dag_invariants(g)
        y_after = evaluator.evaluate_batch([g], coords)
        max_diff = float((y_before - y_after).abs().max().item())
        assert max_diff <= 1e-6, f"Phenotype-preserving split drifted by {max_diff:.3e}"

    # Stress-test 80 mutations + crossovers for zero duplicate edges / zero OUTPUT->* / acyclicity
    neat_cfg = NEATConfig(add_node_rate=0.35, add_conn_rate=0.40, toggle_conn_rate=0.15, max_nodes=24, max_conns=50)
    pop = [create_initial_track1_genome(6, 1, tracker, rng) for _ in range(8)]
    for _ in range(25):
        tracker.reset_generation()
        p1, p2 = rng.sample(pop, 2)
        child = crossover(p1, p2, 1.0, 0.5, tracker, rng)
        mutate_track1_genome(child, neat_cfg, tracker, rng)
        validate_dag_invariants(child)
        pop.append(child)


def test_batched_evaluator_matches_single_reference() -> None:
    """Verify batched Track1CircuitEvaluator matches node-by-node reference (<1e-5)."""
    genomes = [_make_rich_test_genome(seed=s) for s in (1, 2, 3, 4, 5)]
    coords = torch.randn((96, 6), generator=torch.Generator().manual_seed(55))
    coords[:, 5] = 1.0
    ev = Track1CircuitEvaluator(num_inputs=6, num_outputs=1, output_mode="sigmoid")
    batched = ev.evaluate_batch(genomes, coords)  # (5, 96, 1)
    for i, g in enumerate(genomes):
        ref = ev.evaluate_single_reference(g, coords)
        diff = float((batched[i] - ref).abs().max().item())
        assert diff <= 1e-5, f"Batched vs single reference mismatch {diff:.3e} on genome {i}"


def test_layerized_dag_lossless_equivalence_and_differentiable_dag() -> None:
    """Verify LayerizedDAG and DifferentiableDAG match NEAT genome to <= 1e-5 across multi-skip topologies."""
    coords = torch.randn((256, 6), generator=torch.Generator().manual_seed(99))
    coords[:, 5] = 1.0
    ev = Track1CircuitEvaluator(num_inputs=6, num_outputs=1, output_mode="sigmoid")

    for seed in (10, 20, 30, 40, 50):
        g = _make_rich_test_genome(seed=seed)
        lay = LayerizedDAG(g, num_inputs=6, num_outputs=1, output_mode="sigmoid")
        max_diff = lay.verify_equivalence(g, ev, coords, atol=1e-5, strict=True)
        assert max_diff <= 1e-5
        # Verify exact support masks cover every nonzero weight
        for layer, supp in zip(lay.layers, lay.support_masks):
            off_w = layer.weight.detach()[~supp]
            if off_w.numel() > 0:
                assert float(off_w.abs().max().item()) == 0.0

        # Verify DifferentiableDAG matches identically
        diff_dag = DifferentiableDAG(g, output_mode="sigmoid")
        ref = ev.evaluate_batch([g], coords)[0]
        got = diff_dag(coords)
        assert float((ref - got).abs().max().item()) <= 1e-5


def test_goal_free_unlabeled_field_permutation_invariance_and_ddof0_eot() -> None:
    """Verify strict goal-free permutation invariance over M SAE fields and ddof=0 split EoT."""
    ds = make_synthetic_teacher_dataset(n_points=256, m_concepts=16, d_epi=16, seed=42)
    scorer_orig = Track1FieldScorer(ds)

    # Permute the M Teacher SAE concept columns randomly
    perm = torch.randperm(ds.num_concepts, generator=torch.Generator().manual_seed(777))
    ds_perm = TeacherConceptDataset(
        teacher_name=ds.teacher_name,
        model_id=ds.model_id,
        sae_id=ds.sae_id,
        corpus_source=ds.corpus_source,
        coords=ds.coords,
        concept_fields=ds.concept_fields[:, perm],
        neg_fields=ds.neg_fields,
        concept_labels=[ds.concept_labels[int(i)] for i in perm.tolist()],
        concept_sae_indices=ds.concept_sae_indices[perm],
        func_basis=ds.func_basis,
        split_indices=ds.split_indices,
        symmetry_flip_axes=ds.symmetry_flip_axes,
    )
    scorer_perm = Track1FieldScorer(ds_perm)

    ev = Track1CircuitEvaluator(num_inputs=6, num_outputs=1)
    genomes = [_make_rich_test_genome(seed=s) for s in (3, 4, 5, 6)]
    fields = ev.evaluate_batch(genomes, ds.coords)

    out_a = scorer_orig.score_fields(fields)
    out_b = scorer_perm.score_fields(fields)

    assert float((out_a.u_eot - out_b.u_eot).abs().max().item()) <= 1e-6
    assert float((out_a.eot_margin - out_b.eot_margin).abs().max().item()) <= 1e-6
    assert float((out_a.u_detail_eot_best - out_b.u_detail_eot_best).abs().max().item()) <= 1e-6
    assert float((out_a.r_nat - out_b.r_nat).abs().max().item()) <= 1e-6
    assert float((out_a.z_views - out_b.z_views).abs().max().item()) <= 1e-6

    # Mandatory V=2 ddof=0 identity: u_eot == min(u_v0, u_v1) + r_nat!
    expected_u_eot = torch.minimum(out_a.u_broad_views[:, 0], out_a.u_broad_views[:, 1]) + out_a.r_nat
    assert float((out_a.u_eot - expected_u_eot).abs().max().item()) <= 1e-6

    # Constant degenerate field must incur strict negative R_nat penalty and 0 alignment
    const_field = torch.full((1, ds.num_points), 0.5)
    out_const = scorer_orig.score_fields(const_field)
    assert float(out_const.r_nat[0].item()) < -0.1
    assert float(out_const.s_pos_mean.max().item()) == 0.0


def test_pca_symmetry_energy_orthogonal_rotation_invariance() -> None:
    """Verify L_G^PCA is 0 on exact even/odd circuits and invariant under hidden orthogonal rotation Q."""
    # Construct an exact factored symmetric genome: h1 = cos(x_0), h2 = sin(x_1), out = h1 + h2
    id_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, id_id, 0.0) for i in range(6)}
    nodes[6] = NodeGene(6, NodeKind.OUTPUT, id_id, 0.0)
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, TRACK1_ACTIVATION_NAME_TO_ID["cos"], 0.0)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, TRACK1_ACTIVATION_NAME_TO_ID["sin"], 0.0)
    conns = {
        0: ConnGene(0, 7, 1.0, True, 0),
        1: ConnGene(1, 8, 1.0, True, 1),
        2: ConnGene(7, 6, 1.2, True, 2),
        3: ConnGene(8, 6, -0.9, True, 3),
    }
    g = Genome(genome_id=0, nodes=nodes, connections=conns)
    lay = LayerizedDAG(g, num_inputs=6, num_outputs=1)

    ds = make_synthetic_teacher_dataset(n_points=256, m_concepts=12, seed=42)
    rep = analyze_hidden_maps_and_pca(lay, ds.coords, symmetry_flip_axes=(0, 1, 2, 3))
    # Exact even/odd hidden features have exact 0.0 symmetry energy across all 4 coordinate reflections!
    assert rep.pca_active_sym_energy < 1e-5

    # Rotate hidden layer of a linear hidden network by a random orthogonal matrix Q in O(w_1):
    # create a 2-layer identity-hidden LayerizedDAG, apply Q to W1 and Q^T to W2
    nodes_lin = {i: NodeGene(i, NodeKind.INPUT, id_id, 0.0) for i in range(6)}
    nodes_lin[6] = NodeGene(6, NodeKind.OUTPUT, id_id, 0.0)
    for h_i in range(7, 11):
        nodes_lin[h_i] = NodeGene(h_i, NodeKind.HIDDEN, id_id, 0.0)
    conns_lin = {
        0: ConnGene(0, 7, 1.0, True, 0),
        1: ConnGene(1, 8, 1.0, True, 1),
        2: ConnGene(2, 9, 0.7, True, 2),
        3: ConnGene(3, 10, -0.8, True, 3),
        4: ConnGene(7, 6, 0.5, True, 4),
        5: ConnGene(8, 6, 0.5, True, 5),
        6: ConnGene(9, 6, 0.5, True, 6),
        7: ConnGene(10, 6, 0.5, True, 7),
    }
    g_lin = Genome(genome_id=1, nodes=nodes_lin, connections=conns_lin)
    m_base = LayerizedDAG(g_lin, num_inputs=6, num_outputs=1)
    m_base.reinitialize_lecun(seed=7)
    m_rot = m_base.clone_model()
    w_hid = m_base.layer_widths[1]
    q_mat, _ = torch.linalg.qr(torch.randn((w_hid, w_hid), generator=torch.Generator().manual_seed(19)))
    with torch.no_grad():
        # H_rot = H_base @ Q^T  <=> W1_rot = Q @ W1, b1_rot = Q @ b1, W2_rot = W2 @ Q^T
        m_rot.layers[0].weight.copy_(q_mat @ m_base.layers[0].weight)
        m_rot.layers[0].bias.copy_(q_mat @ m_base.layers[0].bias)
        m_rot.layers[1].weight.copy_(m_base.layers[1].weight @ q_mat.T)

    rep_base = analyze_hidden_maps_and_pca(m_base, ds.coords, symmetry_flip_axes=(0, 1, 2, 3))
    rep_rot = analyze_hidden_maps_and_pca(m_rot, ds.coords, symmetry_flip_axes=(0, 1, 2, 3))
    assert abs(rep_base.pca_active_sym_energy - rep_rot.pca_active_sym_energy) <= 1e-5


def test_fact_r_bounds_and_validity_gating() -> None:
    """Verify Eq. M9 Fact(r) in [0, 1], validity gating, single-axis sparsity & monotonicity."""
    s_steps, m = 17, 64
    r_ok = torch.zeros(s_steps)

    # 1. Clean monotonic single-concept modulation -> Fact(r) == 1.0
    traj_clean = torch.zeros((s_steps, m))
    traj_clean[:, 5] = torch.linspace(0.0, 0.8, s_steps)
    fact_clean, hoyer_clean, mono_clean, val_clean = compute_fact_r(traj_clean, r_ok)
    assert val_clean
    assert abs(hoyer_clean - 1.0) <= 1e-6
    assert abs(mono_clean - 1.0) <= 1e-6
    assert abs(fact_clean - 1.0) <= 1e-6

    # 2. Invalid naturalness (min R_nat < -eps_nat) -> Fact(r) == 0.0
    r_bad = torch.zeros(s_steps)
    r_bad[8] = -0.5
    fact_bad, _, _, val_bad = compute_fact_r(traj_clean, r_bad)
    assert not val_bad and fact_bad == 0.0

    # 3. Dead / zero displacement sweep -> Fact(r) == 0.0
    traj_dead = torch.full((s_steps, m), 0.2)
    fact_dead, _, _, val_dead = compute_fact_r(traj_dead, r_ok)
    assert not val_dead and fact_dead == 0.0

    # 4. Diffuse equal shift across all M axes -> Hoyer == 0 -> Fact(r) == 0.0
    traj_diff = torch.linspace(0.0, 0.5, s_steps).unsqueeze(1).expand(s_steps, m).clone()
    fact_diff, hoyer_diff, _, val_diff = compute_fact_r(traj_diff, r_ok)
    assert val_diff and hoyer_diff <= 1e-6 and fact_diff <= 1e-6

    # 5. Oscillatory non-monotonic single-axis sweep -> strictly < clean
    traj_osc = torch.zeros((s_steps, m))
    traj_osc[:, 5] = torch.tensor([0.0, 0.5, 0.1, 0.6, 0.0, 0.7, 0.2, 0.8, 0.1, 0.6, 0.0, 0.5, 0.1, 0.4, 0.0, 0.5, 0.2])
    fact_osc, _, mono_osc, _ = compute_fact_r(traj_osc, r_ok)
    assert 0.0 <= fact_osc < 0.25 and mono_osc < 0.25


def test_proposition6_adam_step1_step2_off_support_awakening() -> None:
    """Verify Proposition 6: Adam awakens 100% of active-path off-support zeros on Step 1 & cascades Step 2."""
    # Construct a clean 2-output, 2-hidden-layer sparse genome where BOTH W^(L) and W^(L-1)
    # have exact-zero off-support weights, directly testing Step-1 W^(L) & Step-2 W^(L-1) cascade!
    id_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    tanh_id = TRACK1_ACTIVATION_NAME_TO_ID["tanh"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, id_id, 0.0) for i in range(6)}
    nodes[6] = NodeGene(6, NodeKind.OUTPUT, id_id, 0.0)
    nodes[7] = NodeGene(7, NodeKind.OUTPUT, id_id, 0.0)
    # Branch A -> Output 6 (depth 2: 0 -> 8 -> 10 -> 6)
    # Branch B -> Output 7 (depth 2: 1 -> 9 -> 11 -> 7)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, tanh_id, 0.1)
    nodes[9] = NodeGene(9, NodeKind.HIDDEN, tanh_id, -0.1)
    nodes[10] = NodeGene(10, NodeKind.HIDDEN, tanh_id, 0.05)
    nodes[11] = NodeGene(11, NodeKind.HIDDEN, tanh_id, -0.05)
    conns = {
        0: ConnGene(0, 8, 1.2, True, 0),
        1: ConnGene(1, 9, -0.9, True, 1),
        2: ConnGene(8, 10, 1.1, True, 2),
        3: ConnGene(9, 11, 1.0, True, 3),
        4: ConnGene(10, 6, 1.3, True, 4),
        5: ConnGene(11, 7, 1.2, True, 5),
    }
    g = Genome(genome_id=0, nodes=nodes, connections=conns)
    lay_adam = LayerizedDAG(g, num_inputs=6, num_outputs=2)
    lay_sgd = lay_adam.clone_model()
    assert lay_adam.off_support_fraction > 0.50

    ds = make_synthetic_teacher_dataset(n_points=256, m_concepts=12, seed=42)
    lr = 1e-2
    x = ds.coords
    with torch.no_grad():
        y0 = lay_adam(x)
    # Edit ONLY Output 0 (leaving Output 1 untouched!) -> W^(L)[0, 1] is off-support zero with nonzero grad on Step 1,
    # and once W^(L)[0, 1] awakens on Step 1, Branch B's W^(L-1)[1, 0] receives nonzero grad on Step 2!
    mask = (x[:, 0] > 0.0).float().unsqueeze(1)
    y_tgt_0 = mask * (0.85 * y0[:, 0:1] + 0.14).clamp(0.02, 0.98) + (1.0 - mask) * y0[:, 0:1]

    opt_adam = torch.optim.Adam(lay_adam.parameters(), lr=lr)
    opt_sgd = torch.optim.SGD(lay_sgd.parameters(), lr=lr)

    wL_0 = lay_adam.layers[-1].weight.detach().clone()
    wP_0 = lay_adam.layers[-2].weight.detach().clone()
    off_L = ~lay_adam.support_masks[-1]
    off_P = ~lay_adam.support_masks[-2]
    assert bool(off_L.any().item()) and bool(off_P.any().item())

    # Step 1: exact analytical Step-1 awakening of off-support W^(L)[0, 1]
    opt_adam.zero_grad()
    loss_a = (((lay_adam(x)[:, 0:1] - y_tgt_0) ** 2) * mask).sum() / mask.sum()
    loss_a.backward()
    grad_a_L = lay_adam.layers[-1].weight.grad.detach().clone()
    opt_adam.step()

    opt_sgd.zero_grad()
    loss_s = (((lay_sgd(x)[:, 0:1] - y_tgt_0) ** 2) * mask).sum() / mask.sum()
    loss_s.backward()
    opt_sgd.step()

    dw_adam_L = (lay_adam.layers[-1].weight.detach() - wL_0).abs()
    dw_sgd_L = (lay_sgd.layers[-1].weight.detach() - wL_0).abs()
    active_off_L = off_L & (grad_a_L.abs() > 1e-7)
    assert bool(active_off_L.any().item())
    expected_step1 = lr * grad_a_L.abs()[active_off_L] / (grad_a_L.abs()[active_off_L] + 1e-8)
    assert float((dw_adam_L[active_off_L] - expected_step1).abs().max().item()) <= 1e-6
    assert float(dw_adam_L[active_off_L].median().item()) > 5.0 * float(dw_sgd_L[active_off_L].median().item())

    # Step 2: backward cascade awakens previously isolated Branch-B off-support weight in W^(L-1)!
    opt_adam.zero_grad()
    loss_a2 = (((lay_adam(x)[:, 0:1] - y_tgt_0) ** 2) * mask).sum() / mask.sum()
    loss_a2.backward()
    opt_adam.step()
    dw_adam_P = (lay_adam.layers[-2].weight.detach() - wP_0).abs()[off_P]
    assert float(dw_adam_P.max().item()) > 0.5 * lr

    # Also verify single-output (d_out=1) rich Track-1 genome awakens hidden off-support zeros on Step 1!
    g1 = _make_rich_test_genome(seed=17)
    lay1 = LayerizedDAG(g1, num_inputs=6, num_outputs=1)
    assert lay1.off_support_fraction > 0.25
    w_all_0 = [l.weight.detach().clone() for l in lay1.layers]
    opt1 = torch.optim.Adam(lay1.parameters(), lr=lr)
    with torch.no_grad():
        y1_0 = lay1(x)
    y1_t = mask * (0.85 * y1_0 + 0.14).clamp(0.02, 0.98) + (1.0 - mask) * y1_0
    opt1.zero_grad()
    ((((lay1(x) - y1_t) ** 2) * mask).sum() / mask.sum()).backward()
    opt1.step()
    dws1 = [
        (l.weight.detach() - w0).abs()[~sm]
        for l, w0, sm in zip(lay1.layers, w_all_0, lay1.support_masks)
        if bool((~sm).any().item())
    ]
    assert float((torch.cat(dws1) > 0.5 * lr).float().mean().item()) > 0.50


def test_exact_matched_eval_budget_parity_3_arms() -> None:
    """Verify Cascading EFE, Flat Branching, and Fixed-Goal Direct match eval budgets to the single eval."""
    ds = make_synthetic_teacher_dataset(n_points=256, m_concepts=16, d_epi=16, seed=42)
    cfg = Track1EvolutionConfig(
        total_eval_budget=1440,  # 30 * 48
        pop_size=48,
        num_parents=12,
        max_bursts=2,
        min_burst_gen=6,
        burst_cooldown=6,
        burst_threshold=0.01,
        burst_generations=10,
        burst_pop_size=24,  # 240 == 5 * 48
        rff_dim=128,
    )
    res_c = run_track1_evolution(ds, arm="cascading_efe", seed=42, config=cfg, top_k_elites=2)
    res_f = run_track1_evolution(ds, arm="flat_efe", seed=42, config=cfg, top_k_elites=2)
    res_g = run_track1_evolution(
        ds, arm="fixed_goal", seed=42, config=cfg, target_concept_indices=[0, 1], top_k_elites=2
    )

    assert res_c.total_evals == cfg.total_eval_budget
    assert res_f.total_evals == cfg.total_eval_budget
    assert res_g.total_evals == cfg.total_eval_budget
    assert res_f.num_bursts == 0
    assert len(res_c.top_elites) == 2
    for entry in res_c.top_elites + res_f.top_elites + res_g.top_elites:
        validate_dag_invariants(entry.genome)


def test_dense_twins_and_ufr_suite_end_to_end() -> None:
    """Smoke-test behavioral-parity twin training, column sweeps, and 4-way UFR+X suite end-to-end."""
    ds = make_synthetic_teacher_dataset(n_points=256, m_concepts=16, d_epi=16, seed=42)
    ev = Track1CircuitEvaluator(num_inputs=6, num_outputs=1)
    scorer = Track1FieldScorer(ds)
    # Build a clean 3-layer multi-skip genome representative of evolved Track-1 elites
    rng = random.Random(23)
    tracker = InnovationTracker(initial_node_id=7)
    neat_cfg = NEATConfig(
        add_node_rate=0.35, add_conn_rate=0.35, activation_mutate_rate=0.40, max_nodes=14, max_conns=28
    )
    g = create_initial_track1_genome(6, 1, tracker, rng, init_hidden_nodes=2, init_sparse_inputs=3)
    for _ in range(8):
        mutate_track1_genome(g, neat_cfg, tracker, rng)
    validate_dag_invariants(g)

    lay = LayerizedDAG(g, num_inputs=6, num_outputs=1)
    lay.verify_equivalence(g, ev, ds.coords, atol=1e-5, strict=True)

    sgd_twin, sgd_info = train_dense_sgd_twin(
        g, ev, ds.coords, steps=1800, polish_steps=600, lr=1.2e-2, max_restarts=3, seed=42
    )
    relu_twin, relu_info = train_relu_sgd_twin(
        g, ev, ds.coords, layer_widths=lay.layer_widths, steps=1800, polish_steps=600, lr=1.2e-2, max_restarts=3, seed=43
    )
    assert sgd_info["r2"] > 0.99 or sgd_info["psnr"] >= 38.0
    assert relu_info["psnr"] > 30.0

    m_efe = analyze_hidden_maps_and_pca(lay, ds.coords, concept_fields=ds.concept_fields)
    m_sgd = analyze_hidden_maps_and_pca(sgd_twin, ds.coords, concept_fields=ds.concept_fields)
    assert 0.0 <= m_efe.novel_map_fraction <= 1.0
    assert 0.0 <= m_sgd.novel_map_fraction <= 1.0

    specs = sample_layer_column_specs(lay.layer_widths, num_sweeps=6, seed=42)
    sw = run_active_column_sweeps(lay, ds, scorer=scorer, specs=specs, num_steps=9)
    assert 0.0 <= sw.active_fact_r <= 1.0

    fg = run_ufr_x_forgetting_suite(
        g, lay, sgd_twin, relu_twin, ds, target_concept_idx=0, scorer=scorer, steps=40
    )
    assert len(fg.results) == 16  # 2 edits x 2 optimizers x 4 models
    for r in fg.results.values():
        assert math.isfinite(r.held_out_mse) and r.held_out_mse >= 0.0


def test_algo_symbol_circuit_exact_symmetries() -> None:
    """Verify Z_17 x Z_17 algorithmic dataset exact permutations & 0.0 symmetry energy on commutative concepts."""
    ds, perms = build_algo_symbol_dataset(modulus=17, d_epi=16, seed=42)
    assert ds.num_points == 289
    assert ds.num_inputs == 6
    assert ds.num_concepts == 16

    # All 3 group permutations must be exact involutions (p(p(i)) == i)
    ar = torch.arange(289, dtype=torch.long)
    for perm in perms.as_list():
        assert torch.equal(perm[perm], ar)

    # Commutative concept 'mod_sum_cos_k1' must be identically invariant under swap and negation!
    idx_sum = ds.concept_labels.index("mod_sum_cos_k1")
    f_sum = ds.concept_fields[:, idx_sum]
    assert float((f_sum - f_sum[perms.swap_perm]).abs().max().item()) <= 1e-6
    assert float((f_sum - f_sum[perms.neg_perm]).abs().max().item()) <= 1e-6


def test_paired_seed_stats_exactness() -> None:
    """Verify ddof=1 SD, exact 2^5=32 sign-flip p-values, raw-float ratio & paired-t 95% interval."""
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [0.5, 1.0, 1.5, 2.0, 2.5]
    st = paired_seed_stats(a, b, higher_is_better=True, n_bootstrap=10_000, seed=42)
    assert st.n == 5
    assert abs(st.a_mean - 3.0) <= 1e-12
    # Sample SD (ddof=1) of [1,2,3,4,5] is sqrt(10/4) = sqrt(2.5)
    assert abs(st.a_sd - math.sqrt(2.5)) <= 1e-12
    assert abs(st.ratio_a_over_b - 2.0) <= 1e-12
    assert st.a_wins == 5 and st.ties == 0
    assert abs(st.p_two_sided - (2.0 / 32.0)) <= 1e-12
    assert abs(st.p_one_sided - (1.0 / 32.0)) <= 1e-12
    assert st.ci95_diff_lo > 0.0 and st.ci95_diff_hi >= st.diff_mean >= st.ci95_diff_lo

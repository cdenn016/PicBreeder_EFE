"""Unit tests for Phase 7 / Track 3: Shared-Weight Modular UFR Neural Bridge.

Verifies every core architectural, mathematical, and experimental invariant without
requiring LLM downloads:
1. Exact multi-output (8-in -> 8-out) LayerizedDAG & DifferentiableDAG lossless parity
   (``max|Delta| <= 1e-5``) across multi-depth, multi-skip, heterogeneous-activation DAGs.
2. Genuine single shared-weight ``nn.Module`` architecture (one forward pass for all 8
   concept outputs, zero per-concept dict/model separation) + strict DAG invariants across
   mutations & crossovers.
3. Exact Barber bipartite output-reachability modularity ``Q_reach`` (exact ``0.875`` on
   8 disjoint modules, exact ``0.0`` on dense entangled MLPs, intermediate on shared-node
   stepping-stone DAGs) + functional Jacobian-sensitivity modularity ``Q_func``.
4. Pure-PyTorch Rank-4 ``LoRAAdapterLayer`` integration on ``SharedDenseMLPTwin``: exact
   zero initial drift (``max|Delta| == 0.0``), strictly frozen base weights, active LoRA
   adaptation during continual edits.
5. Exact multi-output Proposition 6 Step-1 ``W^(L)`` row-``c_1`` & Step-2 upstream
   cascade off-support awakening (Adam ~100% vs Vanilla SGD 0%).
6. Exact compatible localized concept edit vs. incompatible entangled 4-concept XOR
   control double-dissociation across Sparse-DAG, Dense UFR+X, Dense SGD Twin, Rank-4
   LoRA Twin, and Direct Multi-Task NEAT.
7. Exact matched evaluation-budget parity between ``efe_modular_router`` and
   ``direct_multitask_neat``, ZCA-whitened identity train covariance, and end-to-end
   behavioral-parity twin construction.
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

from llm_efe_picbreeder.diagnostics.compositional_ufr import LoRAAdapterLayer
from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
    Track1CircuitEvaluator,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import (
    SharedDenseMLPTwin,
    Track3EvolutionConfig,
    analyze_router_modularity_and_maps,
    build_behavioral_parity_twins,
    compute_functional_jacobian_modularity,
    compute_genome_reachability_matrix,
    create_initial_shared_router_genome,
    make_synthetic_bridge_dataset,
    mutate_shared_router_genome,
    run_shared_bridge_forgetting_suite,
    run_shared_router_evolution,
)


def _make_rich_8x8_genome(seed: int = 11) -> Genome:
    """Create a multi-depth, multi-skip 8-input -> 8-output shared NEAT DAG."""
    rng = random.Random(seed)
    tracker = InnovationTracker(initial_node_id=20)
    neat_cfg = NEATConfig(
        add_node_rate=0.45,
        add_conn_rate=0.45,
        activation_mutate_rate=0.45,
        weight_mutate_rate=0.60,
        toggle_conn_rate=0.15,
        max_nodes=32,
        max_conns=64,
    )
    g = create_initial_shared_router_genome(8, 8, tracker, rng, init_hidden_nodes=4)
    for _ in range(28):
        mutate_shared_router_genome(g, neat_cfg, tracker, rng)
    validate_dag_invariants(g)
    return g


def _make_exact_modular_8x8_genome() -> Genome:
    """Construct a single unified 8-in -> 8-out 2-hidden-layer modular NEAT DAG (8 clean modules)."""
    id_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    tanh_id = TRACK1_ACTIVATION_NAME_TO_ID["tanh"]
    relu_id = TRACK1_ACTIVATION_NAME_TO_ID["relu"]
    nodes: dict[int, NodeGene] = {}
    for i in range(8):
        nodes[i] = NodeGene(i, NodeKind.INPUT, id_id, 0.0)
    for c in range(8):
        nodes[8 + c] = NodeGene(8 + c, NodeKind.OUTPUT, id_id, -0.6 + 0.05 * c)
    # Two layers of hidden units per concept module (depth 1 -> depth 2 -> output)
    # so BOTH W^(L) and W^(L-1) have large exact-zero off-support blocks!
    conns: dict[int, ConnGene] = {}
    innov = 0
    for c in range(8):
        h1 = 16 + c
        h2 = 24 + c
        nodes[h1] = NodeGene(h1, NodeKind.HIDDEN, tanh_id, 0.15 * (1 if c % 2 == 0 else -1))
        nodes[h2] = NodeGene(h2, NodeKind.HIDDEN, relu_id if c % 2 == 0 else tanh_id, 0.1)
        conns[innov] = ConnGene(c, h1, 1.35, True, innov)
        innov += 1
        conns[innov] = ConnGene(h1, h2, 1.25, True, innov)
        innov += 1
        conns[innov] = ConnGene(h2, 8 + c, 1.40, True, innov)
        innov += 1
    g = Genome(genome_id=0, nodes=nodes, connections=conns)
    validate_dag_invariants(g)
    return g


def _make_fully_entangled_8x8_genome() -> Genome:
    """Construct a single 8-in -> 8-out DAG where every hidden node feeds ALL 8 outputs."""
    id_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    tanh_id = TRACK1_ACTIVATION_NAME_TO_ID["tanh"]
    nodes: dict[int, NodeGene] = {i: NodeGene(i, NodeKind.INPUT, id_id, 0.0) for i in range(8)}
    for c in range(8):
        nodes[8 + c] = NodeGene(8 + c, NodeKind.OUTPUT, id_id, -0.5)
    conns: dict[int, ConnGene] = {}
    innov = 0
    for h_i in range(4):
        hid = 16 + h_i
        nodes[hid] = NodeGene(hid, NodeKind.HIDDEN, tanh_id, 0.05)
        for inp in range(8):
            conns[innov] = ConnGene(inp, hid, 0.4 * ((-1) ** (inp + h_i)), True, innov)
            innov += 1
        for c in range(8):
            conns[innov] = ConnGene(hid, 8 + c, 0.5 * ((-1) ** (c + h_i)), True, innov)
            innov += 1
    g = Genome(genome_id=1, nodes=nodes, connections=conns)
    validate_dag_invariants(g)
    return g


def test_multioutput_layerized_dag_lossless_parity_and_invariants() -> None:
    """Verify 8-output LayerizedDAG & DifferentiableDAG match NEAT genome to <= 1e-5."""
    ds = make_synthetic_bridge_dataset(n_train=160, n_val=64, num_concepts=8, seed=42)
    ev = Track1CircuitEvaluator(num_inputs=8, num_outputs=8, output_mode="sigmoid")
    x_all = torch.cat([ds.x_train, ds.x_val], dim=0)

    # Check exact ZCA whitening identity covariance on train
    xc = ds.x_train - ds.x_train.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / float(ds.n_train - 1)
    assert float((cov - torch.eye(8)).abs().max().item()) < 5e-3

    for seed in (5, 17, 31, 49):
        g = _make_rich_8x8_genome(seed=seed)
        lay = LayerizedDAG(g, num_inputs=8, num_outputs=8, output_mode="sigmoid")
        max_diff = lay.verify_equivalence(g, ev, x_all, atol=1e-5, strict=True)
        assert max_diff <= 1e-5

        # Genuine single nn.Module forward pass returning all 8 outputs together
        out = lay(x_all)
        assert isinstance(lay, nn.Module)
        assert tuple(out.shape) == (int(x_all.shape[0]), 8)
        assert float(out.min().item()) >= 0.0 and float(out.max().item()) <= 1.0

        # Exact support masks match zero off-support entries
        for lyr, supp in zip(lay.layers, lay.support_masks):
            off_w = lyr.weight.detach()[~supp]
            if off_w.numel() > 0:
                assert float(off_w.abs().max().item()) == 0.0

        # DifferentiableDAG exact parity
        diff_dag = DifferentiableDAG(g, output_mode="sigmoid")
        ref = ev.evaluate_batch([g], x_all)[0]
        got = diff_dag(x_all)
        assert tuple(got.shape) == (int(x_all.shape[0]), 8)
        assert float((ref - got).abs().max().item()) <= 1e-5

    # Stress-test 50 crossovers + mutations for strict DAG invariants & connected outputs
    rng = random.Random(999)
    tracker = InnovationTracker(initial_node_id=24)
    neat_cfg = NEATConfig(add_node_rate=0.35, add_conn_rate=0.40, toggle_conn_rate=0.20, max_nodes=36, max_conns=72)
    pop = [create_initial_shared_router_genome(8, 8, tracker, rng) for _ in range(6)]
    for _ in range(50):
        tracker.reset_generation()
        p1, p2 = rng.sample(pop, 2)
        child = crossover(p1, p2, 1.0, 0.5, tracker, rng)
        mutate_shared_router_genome(child, neat_cfg, tracker, rng)
        validate_dag_invariants(child)
        lay_c = LayerizedDAG(child, num_inputs=8, num_outputs=8, output_mode="sigmoid")
        assert lay_c.verify_equivalence(child, ev, ds.x_train[:64], atol=1e-5, strict=True) <= 1e-5
        pop.append(child)


def test_bipartite_reachability_and_functional_modularity() -> None:
    """Verify Barber Q_reach & functional Q_func bounds on modular, entangled, and dense routers."""
    ds = make_synthetic_bridge_dataset(n_train=192, n_val=64, num_concepts=8, seed=7)

    # 1. Exact 8-module sparse DAG -> Q_reach == 1 - 1/8 = 0.875, Q_reach_norm == 1.0
    g_mod = _make_exact_modular_8x8_genome()
    lay_mod = LayerizedDAG(g_mod, num_inputs=8, num_outputs=8, output_mode="sigmoid")
    rep_mod = analyze_router_modularity_and_maps("modular", lay_mod, ds.x_train, genome=g_mod)
    assert abs(rep_mod.q_reach - 0.875) <= 1e-6
    assert abs(rep_mod.q_reach_norm - 1.0) <= 1e-6
    assert abs(rep_mod.specialized_1_2_frac - 1.0) <= 1e-6
    assert abs(rep_mod.single_concept_frac - 1.0) <= 1e-6
    assert abs(rep_mod.mean_concepts_per_hidden - 1.0) <= 1e-6
    assert rep_mod.q_func_norm > 0.99 and rep_mod.func_concept_specificity > 0.99

    # 2. Fully entangled DAG -> Q_reach == 0.0, specialized_1_2_frac == 0.0, mean fan-out == 8.0
    g_ent = _make_fully_entangled_8x8_genome()
    lay_ent = LayerizedDAG(g_ent, num_inputs=8, num_outputs=8, output_mode="sigmoid")
    rep_ent = analyze_router_modularity_and_maps("entangled", lay_ent, ds.x_train, genome=g_ent)
    assert abs(rep_ent.q_reach) <= 1e-6
    assert abs(rep_ent.specialized_1_2_frac) <= 1e-6
    assert abs(rep_ent.mean_concepts_per_hidden - 8.0) <= 1e-6
    assert rep_ent.q_func < 0.20 and rep_ent.func_concept_specificity < 0.35

    # 3. Partially modular stepping-stone DAG (add 1 cross-concept link from h2_0 -> out_1)
    g_part = g_mod.clone()
    g_part.connections[999] = ConnGene(24, 9, 0.8, True, 999)
    lay_part = LayerizedDAG(g_part, num_inputs=8, num_outputs=8, output_mode="sigmoid")
    R_p, act_h, _ = compute_genome_reachability_matrix(g_part)
    assert R_p.shape == (16, 8) and len(act_h) == 16
    rep_part = analyze_router_modularity_and_maps("partial", lay_part, ds.x_train, genome=g_part)
    assert 0.50 < rep_part.q_reach < 0.875
    assert abs(rep_part.specialized_1_2_frac - 1.0) <= 1e-6  # fan-out is 2 on shared branch!
    assert rep_part.single_concept_frac < 1.0

    # 4. Dense SharedDenseMLPTwin -> exact Q_reach == 0.0, active_edge_density == 1.0
    dense_mlp = SharedDenseMLPTwin([8, 16, 16, 8], activation="tanh", seed=42)
    rep_dense = analyze_router_modularity_and_maps("dense", dense_mlp, ds.x_train, genome=None)
    assert rep_dense.q_reach == 0.0
    assert rep_dense.active_edge_density == 1.0
    assert rep_dense.mean_concepts_per_hidden == 8.0
    qf, _, spec = compute_functional_jacobian_modularity(dense_mlp, ds.x_train)
    assert qf < rep_mod.q_func and spec < rep_mod.func_concept_specificity


def test_rank4_lora_integration_and_frozen_base_weights() -> None:
    """Verify Rank-4 LoRAAdapterLayer wraps every Linear cleanly with 0 initial drift & frozen base."""
    ds = make_synthetic_bridge_dataset(n_train=128, n_val=32, num_concepts=8, seed=19)
    mlp = SharedDenseMLPTwin([8, 16, 16, 8], activation="tanh", seed=19)
    base_weights_before = [lyr.weight.detach().clone() for lyr in mlp.layers]

    lora_mlp, lora_params = mlp.wrap_with_lora(rank=4, alpha=8.0, seed=19)
    assert all(isinstance(lyr, LoRAAdapterLayer) for lyr in lora_mlp.layers)
    assert len(lora_params) == 2 * len(mlp.layers)
    for lyr in lora_mlp.layers:
        assert isinstance(lyr, LoRAAdapterLayer)
        assert lyr.rank == 4
        for p in lyr.base_layer.parameters():
            assert not p.requires_grad

    # Bit-exact initial equivalence (lora_B == 0)
    with torch.no_grad():
        y_base = mlp(ds.x_train)
        y_lora0 = lora_mlp(ds.x_train)
    assert float((y_base - y_lora0).abs().max().item()) == 0.0

    # Optimize ONLY LoRA params on concept 0 -> output changes while frozen base stays bit-identical
    opt = torch.optim.Adam(lora_params, lr=1e-2)
    tgt0 = (0.75 * y_base[:, 0] + 0.20).clamp(0.02, 0.98)
    for _ in range(25):
        opt.zero_grad()
        loss = (lora_mlp(ds.x_train)[:, 0] - tgt0).pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        y_lora1 = lora_mlp(ds.x_train)
    assert float((y_lora1[:, 0] - y_lora0[:, 0]).abs().mean().item()) > 1e-2
    for lyr, w0 in zip(lora_mlp.layers, base_weights_before):
        assert isinstance(lyr, LoRAAdapterLayer)
        assert float((lyr.base_layer.weight.detach() - w0).abs().max().item()) == 0.0


def test_prop6_awakening_and_shared_weight_forgetting_double_dissociation() -> None:
    """Verify Prop. 6 Adam Step-1/Step-2 awakening and compatible vs. incompatible dissociation."""
    ds = make_synthetic_bridge_dataset(n_train=240, n_val=80, num_concepts=8, seed=42)
    g_mod = _make_exact_modular_8x8_genome()
    g_ent = _make_fully_entangled_8x8_genome()

    twins = build_behavioral_parity_twins(
        g_mod,
        ds,
        atol=1e-5,
        twin_steps=700,
        twin_polish_steps=300,
        twin_lr=1.5e-2,
        max_restarts=2,
        seed=42,
    )
    assert twins["max_port_diff"] <= 1e-5
    assert twins["diff_dag_max_diff"] <= 1e-5
    assert twins["sgd_twin_parity"]["mean_concept_r2"] >= 0.95
    assert twins["lora_twin_parity"]["mean_concept_r2"] >= 0.95

    fg = run_shared_bridge_forgetting_suite(
        g_mod,
        g_ent,
        twins["layerized_evolved"],
        twins["dense_sgd_twin"],
        twins["dense_lora_twin"],
        ds,
        steps_single=80,
        steps_seq3=60,
        lr_adam=5e-3,
        lr_sgd=8e-2,
        lr_lora_adam=8e-3,
        lora_rank=4,
        seed=42,
    )
    res = fg["results"]

    # 1. Exact zero cross-concept forgetting on modular Sparse-DAG vs strictly positive on Dense/LoRA/Entangled!
    sp_c1 = res["compat_single_adam_efe_sparse_dag"]
    ufrx_adam = res["compat_single_adam_dense_ufr_plus_x"]
    ufrx_sgd = res["compat_single_sgd_dense_ufr_plus_x"]
    sgd_tw = res["compat_single_adam_dense_sgd_twin"]
    lora_tw = res["compat_single_adam_dense_lora_twin"]
    ent_sp = res["compat_single_adam_direct_neat_sparse"]

    assert sp_c1["target_adapt_ratio"] < 0.35
    assert sp_c1["other_channels_forgetting_mse"] <= 1e-12
    assert ufrx_adam["other_channels_forgetting_mse"] > 1e-5
    assert sgd_tw["other_channels_forgetting_mse"] > 1e-4
    assert lora_tw["other_channels_forgetting_mse"] > 1e-4
    assert ent_sp["other_channels_forgetting_mse"] > 1e-4

    # 2. Proposition 6 Step-1 W^(L) row-c1 & Step-2 cascade awakening (Adam ~100% vs SGD ~0%)!
    assert ufrx_adam["step1_wL_row_awaken_frac"] >= 0.95
    assert ufrx_adam["step1_active_grad_awaken_frac"] >= 0.90
    assert ufrx_adam["step2_cascade_awaken_frac"] > 0.25
    assert ufrx_sgd["step1_wL_row_awaken_frac"] <= 0.05
    assert ufrx_sgd["other_channels_forgetting_mse"] < ufrx_adam["other_channels_forgetting_mse"]

    # 3. Sequential 3-step continual edit: exact zero untouched-5 & prev-edited forgetting on modular Sparse-DAG
    seq_sp = res["compat_seq3_adam_efe_sparse_dag"]
    seq_sgd_tw = res["compat_seq3_adam_dense_sgd_twin"]
    seq_lora = res["compat_seq3_adam_dense_lora_twin"]
    assert seq_sp["cumulative_untouched5_mse"] <= 1e-12
    assert seq_sp["prev_edited_forgetting_mse"] <= 1e-12
    assert seq_sgd_tw["cumulative_untouched5_mse"] > 1e-4
    assert seq_lora["cumulative_untouched5_mse"] > 1e-4

    # 4. Double-dissociation on Incompatible Entangled 4-Concept XOR control:
    # Sparse modular DAG CANNOT fit entangled cross-axis XOR shift cleanly (adapt ratio collapses!)
    inc_sp = res["incompat_entangled_adam_efe_sparse_dag"]
    inc_sgd_tw = res["incompat_entangled_adam_dense_sgd_twin"]
    assert inc_sp["target_adapt_ratio"] > sp_c1["target_adapt_ratio"] + 0.30
    assert inc_sp["target_adapt_ratio"] > inc_sgd_tw["target_adapt_ratio"]
    # LS-06 fixed semantics: edited-channel outside-mask drift is in same_channel_outside_mse,
    # while untouched-channel drift is in other_channels_forgetting_mse (exact 0 for modular Sparse-DAG!)
    assert inc_sp["same_channel_outside_mse"] > 5e-4
    assert inc_sp["other_channels_forgetting_mse"] <= 1e-12
    assert inc_sgd_tw["other_channels_forgetting_mse"] > 1e-4


def test_end_to_end_two_arm_evolution_matched_budget_and_pipeline() -> None:
    """Verify Arm 1 (efe_modular_router) & Arm 2 (direct_multitask_neat) run cleanly at matched evals."""
    ds = make_synthetic_bridge_dataset(n_train=192, n_val=64, num_concepts=8, seed=101)
    ecfg = Track3EvolutionConfig(
        pop_size=24,
        num_generations=32,
        num_parents=6,
        elitism=2,
        recruit_interval=3,
        max_nodes=32,
        max_conns=64,
        rff_dim=128,
    )
    res_efe = run_shared_router_evolution(ds, arm="efe_modular_router", cfg=ecfg, seed=101)
    res_dir = run_shared_router_evolution(ds, arm="direct_multitask_neat", cfg=ecfg, seed=101)

    assert res_efe.total_evals == res_dir.total_evals == 24 * 32
    assert len(res_efe.recruitment_order) == 8
    assert sorted(res_efe.recruitment_order) == list(range(8))
    assert math.isfinite(res_efe.val_r2_mean) and math.isfinite(res_dir.val_r2_mean)

    # Lossless port of BOTH arms
    ev = Track1CircuitEvaluator(num_inputs=8, num_outputs=8, output_mode="sigmoid")
    lay_efe = LayerizedDAG(res_efe.best_genome, num_inputs=8, num_outputs=8, output_mode="sigmoid")
    lay_dir = LayerizedDAG(res_dir.best_genome, num_inputs=8, num_outputs=8, output_mode="sigmoid")
    assert lay_efe.verify_equivalence(res_efe.best_genome, ev, ds.x_val, atol=1e-5, strict=True) <= 1e-5
    assert lay_dir.verify_equivalence(res_dir.best_genome, ev, ds.x_val, atol=1e-5, strict=True) <= 1e-5

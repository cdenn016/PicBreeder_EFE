"""Unit tests for Phase 6 weight-space disentanglement diagnostics."""

from __future__ import annotations

import json
import random

import pytest
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.genome import InnovationTracker, create_initial_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.weight_space import (
    DifferentiableCPPN,
    analyze_genome_weight_space,
    compute_axis_disentanglement,
    compute_psnr,
    compute_sweep_metrics,
    create_matched_random_genome,
    get_sorted_enabled_connections,
    sweep_single_weight,
    train_sgd_twin,
)
from efe_picbreeder.encoder.pixel import PixelEncoder


def _make_test_genome(color_mode: str = "rgb", seed: int = 7) -> tuple[CPPNRenderer, object]:
    cfg = CPPNConfig(
        render_size=32,
        init_hidden_nodes=3,
        color_mode=color_mode,
    )
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(cfg, tracker, rng)
    return renderer, genome


def test_sweep_single_weight_batched_and_non_mutating() -> None:
    renderer, genome = _make_test_genome(color_mode="rgb", seed=11)
    enabled = get_sorted_enabled_connections(genome)
    orig_weight = enabled[0].weight

    deltas = torch.linspace(-2.0, 2.0, steps=11)
    frames = sweep_single_weight(genome, conn_idx=0, deltas=deltas, renderer=renderer, render_size=32)

    assert frames.shape == (11, 3, 32, 32)
    assert float(frames.min().item()) >= 0.0
    assert float(frames.max().item()) <= 1.0
    # Source genome must not be mutated
    assert get_sorted_enabled_connections(genome)[0].weight == orig_weight

    # Center frame (delta = 0.0 at index 5) must match unperturbed render
    base_img = renderer.render_batch([genome], render_size=32)[0]
    assert torch.allclose(frames[5], base_img, atol=1e-6)

    with pytest.raises(IndexError):
        sweep_single_weight(genome, conn_idx=len(enabled), deltas=deltas, renderer=renderer)


def test_compute_sweep_metrics_straight_vs_wandering() -> None:
    # Perfectly straight line in R^4
    t = torch.linspace(0.0, 1.0, steps=11).unsqueeze(1)
    d_vec = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    straight_z = t * d_vec
    jitter = torch.full((11,), 0.05)

    m_straight = compute_sweep_metrics(straight_z, jitter_var=jitter)
    assert m_straight["semantic_range"] == pytest.approx(1.0, abs=1e-5)
    assert m_straight["path_length"] == pytest.approx(1.0, abs=1e-5)
    assert m_straight["path_straightness"] == pytest.approx(1.0, abs=1e-5)
    assert m_straight["mid_sweep_jitter"] == pytest.approx(0.05, abs=1e-6)
    assert torch.allclose(m_straight["tangent_vec"], d_vec.squeeze(0), atol=1e-5)

    # Oscillating / wandering path with small net displacement
    angles = torch.linspace(0.0, 4.0 * torch.pi, steps=21)
    wandering_z = torch.stack([torch.cos(angles), torch.sin(angles), 0.1 * angles], dim=1)
    m_wander = compute_sweep_metrics(wandering_z)
    assert 0.0 < m_wander["path_straightness"] < 0.2

    # Constant path -> zero range and zero straightness
    const_z = torch.ones((5, 4))
    m_const = compute_sweep_metrics(const_z)
    assert m_const["semantic_range"] == 0.0
    assert m_const["path_straightness"] == 0.0
    assert float(m_const["tangent_vec"].norm().item()) == 0.0


def test_compute_axis_disentanglement_orthogonal_vs_collinear() -> None:
    # 4 mutually orthogonal axes -> effective rank = 4, off-diag cosine = 0
    eye4 = torch.eye(4, 16)
    res_orth = compute_axis_disentanglement(eye4)
    assert res_orth["axis_effective_rank"] == pytest.approx(4.0, abs=1e-4)
    assert res_orth["axis_effective_rank_norm"] == pytest.approx(1.0, abs=1e-4)
    assert res_orth["mean_off_diag_cosine"] == pytest.approx(0.0, abs=1e-5)

    # 4 collinear axes (with alternating signs) -> effective rank = 1, off-diag |cos| = 1
    base = torch.randn(1, 16)
    collinear = torch.cat([base, -base, 2.0 * base, -0.5 * base], dim=0)
    res_col = compute_axis_disentanglement(collinear)
    assert res_col["axis_effective_rank"] == pytest.approx(1.0, abs=1e-4)
    assert res_col["mean_off_diag_cosine"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("color_mode", ["rgb", "hsv"])
def test_differentiable_cppn_matches_renderer(color_mode: str) -> None:
    renderer, genome = _make_test_genome(color_mode=color_mode, seed=19)
    diff_cppn = DifferentiableCPPN(genome, renderer)

    with torch.no_grad():
        ref_img = renderer.render_batch([genome], render_size=32)
        diff_img = diff_cppn(render_size=32)

    assert torch.allclose(diff_img, ref_img, atol=1e-5)

    # Verify gradients flow cleanly to both edge weights and node biases
    loss = diff_cppn(render_size=32).pow(2).mean()
    loss.backward()
    assert diff_cppn.edge_weights.grad is not None
    assert diff_cppn.node_biases.grad is not None
    assert not torch.isnan(diff_cppn.edge_weights.grad).any()
    assert not torch.isnan(diff_cppn.node_biases.grad).any()


@pytest.mark.parametrize("color_mode", ["rgb", "hsv"])
def test_train_sgd_twin_reconstructs_target(color_mode: str) -> None:
    from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID

    cfg = CPPNConfig(render_size=24, init_hidden_nodes=6, color_mode=color_mode)
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    genome = create_initial_genome(cfg, tracker, random.Random(7))
    # Use non-saturating output activations for fast deterministic unit-test convergence
    for oid in genome.output_ids():
        genome.nodes[oid].activation_id = ACTIVATION_NAME_TO_ID["tanh"]
    twin, info = train_sgd_twin(
        target_genome=genome,
        renderer=renderer,
        steps=600,
        lr=0.03,
        render_size=24,
        seed=101,
        target_psnr=28.0,
        max_restarts=3,
    )

    # Topology & activations must be identical
    assert set(twin.nodes.keys()) == set(genome.nodes.keys())
    for nid in genome.nodes:
        assert twin.nodes[nid].kind == genome.nodes[nid].kind
        assert twin.nodes[nid].activation_id == genome.nodes[nid].activation_id
    assert set(twin.connections.keys()) == set(genome.connections.keys())

    # Verified PSNR via CPPNRenderer
    with torch.no_grad():
        target_img = renderer.render_batch([genome], render_size=24)
        twin_img = renderer.render_batch([twin], render_size=24)
    verified_psnr = compute_psnr(twin_img, target_img)
    assert verified_psnr == pytest.approx(info["psnr"], abs=1e-3)
    assert verified_psnr > 24.0


def test_analyze_genome_weight_space_end_to_end() -> None:
    renderer, genome = _make_test_genome(color_mode="rgb", seed=31)
    encoder = PixelEncoder(target_size=16, device="cpu")
    deltas = torch.linspace(-2.0, 2.0, steps=9)

    report = analyze_genome_weight_space(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        deltas=deltas,
        top_k=6,
        render_size=32,
        jitter_views=2,
        jitter_max_shift_px=1.0,
    )

    assert report.num_enabled_conns == len(get_sorted_enabled_connections(genome))
    assert 1 <= report.top_k <= 6
    assert 0.0 <= report.mean_path_straightness <= 1.0
    assert 1.0 <= report.axis_effective_rank <= report.top_k + 1e-4
    assert 0.0 <= report.mean_off_diag_cosine <= 1.0
    assert report.mean_mid_sweep_jitter >= 0.0

    # JSON serializable
    as_json = json.dumps(report.to_dict())
    assert "mean_path_straightness" in as_json

    # Matched random genome helper preserves topology
    rand_g = create_matched_random_genome(genome, seed=99)
    assert set(rand_g.nodes.keys()) == set(genome.nodes.keys())
    assert len(rand_g.enabled_connections()) == len(genome.enabled_connections())


def test_differentiable_cppn_picbreeder_preset_and_parallel_edges_parity() -> None:
    """Regression: DifferentiableCPPN must match CPPNRenderer (<1e-5) under picbreeder preset & parallel edges."""
    from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
    from efe_picbreeder.cppn.genome import ConnGene

    cfg = CPPNConfig(
        render_size=32,
        init_hidden_nodes=3,
        color_mode="picbreeder_hsv",
        activation_preset="picbreeder",
        radial_scale=1.4,
        activations=["gaussian", "sin", "cos", "tanh", "sigmoid", "identity"],
    )
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    genome = create_initial_genome(cfg, tracker, random.Random(123))

    # Exercise preset-sensitive activations (gaussian, sin, cos, sigmoid)
    for hid, act_name in zip(genome.hidden_ids(), ("gaussian", "sin", "sigmoid")):
        genome.nodes[hid].activation_id = ACTIVATION_NAME_TO_ID[act_name]

    # Add an explicit parallel duplicate enabled edge to verify additive weight accumulation
    first_conn = get_sorted_enabled_connections(genome)[0]
    dup_innov = max(genome.connections.keys()) + 10
    genome.connections[dup_innov] = ConnGene(
        in_id=first_conn.in_id,
        out_id=first_conn.out_id,
        weight=0.73,
        enabled=True,
        innovation_id=dup_innov,
    )

    diff_cppn = DifferentiableCPPN(genome, renderer)
    out_diff = diff_cppn(render_size=32)
    with torch.no_grad():
        out_ref = renderer.render_batch([genome], render_size=32)

    max_diff = float((out_diff.detach() - out_ref).abs().max().item())
    assert max_diff < 1e-5, f"Picbreeder preset parity failed: max_abs_diff={max_diff:.3e}"

    # Verify gradients flow cleanly through index_put_(..., accumulate=True)
    loss = out_diff.pow(2).mean()
    loss.backward()
    assert diff_cppn.edge_weights.grad is not None
    assert torch.isfinite(diff_cppn.edge_weights.grad).all()
    assert diff_cppn.node_biases.grad is not None
    assert torch.isfinite(diff_cppn.node_biases.grad).all()

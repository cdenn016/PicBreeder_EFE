"""Unit tests for Phase 7A UFR & Catastrophic Forgetting diagnostics."""

from __future__ import annotations

import json
import random

import pytest
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind, create_initial_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.ufr_tests import (
    compute_bilateral_symmetry_energy,
    extract_hidden_and_output_maps,
    make_masked_target_edit,
    make_spatial_mask,
    run_masked_finetuning_forgetting,
    run_random_direction_sweeps,
    sweep_weight_direction,
)
from efe_picbreeder.diagnostics.weight_space import get_sorted_enabled_connections, sweep_single_weight
from efe_picbreeder.encoder.pixel import PixelEncoder


def _make_test_genome(color_mode: str = "hsv", seed: int = 17) -> tuple[CPPNRenderer, Genome]:
    cfg = CPPNConfig(render_size=32, init_hidden_nodes=4, color_mode=color_mode)
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    genome = create_initial_genome(cfg, tracker, random.Random(seed))
    return renderer, genome


def test_sweep_weight_direction_matches_single_weight_and_non_mutating() -> None:
    renderer, genome = _make_test_genome(color_mode="hsv", seed=13)
    enabled = get_sorted_enabled_connections(genome)
    orig_weights = [c.weight for c in enabled]

    # Basis vector e_0 should match sweep_single_weight(..., conn_idx=0)
    e0 = torch.zeros(len(enabled), dtype=torch.float32)
    e0[0] = 3.5  # arbitrary positive scale -> normalized internally to unit norm
    deltas = torch.linspace(-2.0, 2.0, steps=9)

    frames_dir = sweep_weight_direction(genome, e0, deltas, renderer, render_size=32)
    frames_single = sweep_single_weight(genome, conn_idx=0, deltas=deltas, renderer=renderer, render_size=32)

    assert frames_dir.shape == (9, 3, 32, 32)
    assert torch.allclose(frames_dir, frames_single, atol=1e-6)
    # Source genome weights untouched
    assert [c.weight for c in get_sorted_enabled_connections(genome)] == orig_weights

    # Center frame delta=0 matches unperturbed render
    base = renderer.render_batch([genome], render_size=32)[0]
    assert torch.allclose(frames_dir[4], base, atol=1e-6)


def test_run_random_direction_sweeps_end_to_end() -> None:
    renderer, genome = _make_test_genome(color_mode="hsv", seed=21)
    encoder = PixelEncoder(target_size=16, device="cpu")
    deltas = torch.linspace(-2.0, 2.0, steps=9)

    report = run_random_direction_sweeps(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        num_directions=4,
        deltas=deltas,
        render_size=32,
        jitter_views=2,
        seed=42,
    )

    assert report.num_directions == 4
    assert len(report.per_direction) == 4
    assert 0.0 <= report.mean_path_straightness <= 1.0
    assert report.mean_mid_sweep_jitter >= 0.0
    assert -1.0 <= report.mean_min_identity_retention <= 1.0
    assert report.mean_min_identity_retention <= report.mean_avg_identity_retention + 1e-6

    # Deterministic with same seed
    report2 = run_random_direction_sweeps(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        num_directions=4,
        deltas=deltas,
        render_size=32,
        jitter_views=2,
        seed=42,
    )
    assert report.mean_path_straightness == pytest.approx(report2.mean_path_straightness, abs=1e-6)

    # JSON serializable
    payload = json.dumps(report.to_dict())
    assert "mean_min_identity_retention" in payload


def test_bilateral_symmetry_energy_exact_symmetric_vs_antisymmetric() -> None:
    cfg = CPPNConfig(render_size=32, color_mode="rgb")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))

    # Construct an explicit CPPN with 2 hidden nodes:
    #   node 7: cos(x)  -> strictly bilaterally symmetric: h(-x, y) == h(x, y) => E_sym == 0
    #   node 8: sin(x)  -> strictly antisymmetric: h(-x, y) == -h(x, y), mean=0 => E_sym == 4
    nodes = {
        0: NodeGene(0, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # x
        1: NodeGene(1, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # y
        2: NodeGene(2, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # d
        3: NodeGene(3, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # b
        4: NodeGene(4, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        5: NodeGene(5, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        6: NodeGene(6, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        7: NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["cos"], 0.0),
        8: NodeGene(8, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["sin"], 0.0),
    }
    conns = {
        1: ConnGene(in_id=0, out_id=7, weight=2.0, enabled=True, innovation_id=1),  # cos(2x) -> symmetric
        2: ConnGene(in_id=0, out_id=8, weight=2.0, enabled=True, innovation_id=2),  # sin(2x) -> antisymmetric
        3: ConnGene(in_id=7, out_id=4, weight=1.0, enabled=True, innovation_id=3),  # output R = sigmoid(cos(2x))
        4: ConnGene(in_id=7, out_id=5, weight=1.0, enabled=True, innovation_id=4),  # output G = sigmoid(cos(2x))
        5: ConnGene(in_id=7, out_id=6, weight=1.0, enabled=True, innovation_id=5),  # output B = sigmoid(cos(2x))
    }
    g = Genome(genome_id=99, nodes=nodes, connections=conns)

    hidden_maps, rgb = extract_hidden_and_output_maps(g, renderer, render_size=32)
    ref_rgb = renderer.render_batch([g], render_size=32)[0]
    assert torch.allclose(rgb, ref_rgb, atol=1e-6)
    assert set(hidden_maps.keys()) == {7, 8}

    sym = compute_bilateral_symmetry_energy(g, renderer, render_size=32)
    assert sym.num_hidden_nodes == 2
    assert sym.num_active_hidden_nodes == 2
    assert sym.per_hidden_node[7] == pytest.approx(0.0, abs=1e-5)
    assert sym.per_hidden_node[8] == pytest.approx(4.0, abs=1e-3)
    assert sym.hidden_sym_energy == pytest.approx(2.0, abs=1e-3)
    assert sym.output_sym_energy == pytest.approx(0.0, abs=1e-5)
    assert sym.output_raw_sym_mse == pytest.approx(0.0, abs=1e-6)

    # JSON serializable
    payload = json.dumps(sym.to_dict())
    assert "hidden_sym_energy" in payload


@pytest.mark.parametrize("mask_type", ["right_half", "central_quadrant"])
@pytest.mark.parametrize("edit_type", ["warm_shift", "contrast_mod"])
def test_masked_finetuning_forgetting_adapts_in_mask_and_measures_heldout(
    mask_type: str,
    edit_type: str,
) -> None:
    renderer, genome = _make_test_genome(color_mode="hsv", seed=29)
    encoder = PixelEncoder(target_size=16, device="cpu")
    orig_weights = [c.weight for c in get_sorted_enabled_connections(genome)]

    mask = make_spatial_mask(32, mask_type=mask_type)
    assert mask.shape == (1, 1, 32, 32)
    assert 0.0 < float(mask.mean().item()) < 1.0

    base = renderer.render_batch([genome], render_size=32)
    target = make_masked_target_edit(base, mask, edit_type=edit_type)
    # Outside mask, target equals base exactly
    assert torch.allclose(target * (1.0 - mask), base * (1.0 - mask), atol=1e-6)

    report = run_masked_finetuning_forgetting(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        mask_type=mask_type,
        edit_type=edit_type,
        steps=60,
        lr=5e-3,
        render_size=32,
    )

    # Source genome not mutated
    assert [c.weight for c in get_sorted_enabled_connections(genome)] == orig_weights
    assert report.finetuned_genome is not None
    # Adaptation strictly reduces in-mask loss
    assert report.in_mask_mse_initial > 0.0
    assert report.in_mask_mse_final < report.in_mask_mse_initial
    assert report.held_out_mse >= 0.0
    assert 0.0 <= report.dinov2_cosine_drift <= 2.0

    # Both errors before training and after every step; the last ones are those of the genome that is written back
    assert len(report.in_mask_mse_path) == len(report.held_out_mse_path) == 61
    assert report.in_mask_mse_path[0] == pytest.approx(report.in_mask_mse_initial, rel=1e-3) and report.in_mask_mse_path[-1] == report.in_mask_mse_final
    assert report.held_out_mse_path[0] < 1e-8 and report.held_out_mse_path[-1] == report.held_out_mse
    assert report.in_mask_mse_path[0] == report.loss_history[0]

    # The held-out drift compares the picture that keeps its starting pixels inside the mask
    after = renderer.render_batch([report.finetuned_genome], render_size=32)
    z = [torch.nn.functional.normalize(encoder.encode(x).float(), dim=-1)[0] for x in (base, mask * base + (1.0 - mask) * after)]
    assert report.held_out_cosine_drift == pytest.approx(1.0 - float(z[0] @ z[1]), abs=1e-6)

    # JSON serializable
    payload = json.dumps(report.to_dict())
    assert "held_out_mse" in payload


def test_extract_hidden_and_output_maps_picbreeder_preset_and_parallel_edges() -> None:
    """Regression: extract_hidden_and_output_maps must match CPPNRenderer (<1e-5) under picbreeder preset & parallel edges."""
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
    genome = create_initial_genome(cfg, tracker, random.Random(42))

    # Exercise preset-divergent activations (gaussian, sin, sigmoid)
    for hid, act_name in zip(genome.hidden_ids(), ("gaussian", "sin", "sigmoid")):
        genome.nodes[hid].activation_id = ACTIVATION_NAME_TO_ID[act_name]

    # Inject a parallel enabled edge to test additive accumulation lockstep
    first_conn = get_sorted_enabled_connections(genome)[0]
    dup_innov = max(genome.connections.keys()) + 10
    genome.connections[dup_innov] = ConnGene(
        in_id=first_conn.in_id,
        out_id=first_conn.out_id,
        weight=-0.65,
        enabled=True,
        innovation_id=dup_innov,
    )

    hidden_maps, rgb = extract_hidden_and_output_maps(genome, renderer, render_size=32)
    ref_rgb = renderer.render_batch([genome], render_size=32)[0]
    max_diff = float((rgb - ref_rgb).abs().max().item())
    assert max_diff < 1e-5, f"extract_hidden_and_output_maps parity failed: max_abs_diff={max_diff:.3e}"
    assert set(hidden_maps.keys()) == set(genome.hidden_ids())
    for hmap in hidden_maps.values():
        assert hmap.shape == (32, 32)
        assert torch.isfinite(hmap).all()

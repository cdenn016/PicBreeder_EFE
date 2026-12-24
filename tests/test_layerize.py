"""Unit tests for Phase 8 Kumar et al. (2025) Exact Protocol Alignment diagnostics."""

from __future__ import annotations

import dataclasses
import json
import random

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
    create_initial_genome,
)
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import (
    LayerizedCPPN,
    ReLUCPPN,
    extract_layer_maps_and_pca,
    float32_render_sensitivity,
    run_layer_column_sweeps,
    run_layerized_masked_forgetting,
    sample_layer_column_specs,
    sweep_layer_column,
    train_layerized_sgd_twin,
    train_relu_sgd_twin,
)
from efe_picbreeder.diagnostics.weight_space import compute_psnr
from efe_picbreeder.encoder.pixel import PixelEncoder


def _make_complex_neat_genome(
    color_mode: str = "hsv",
    activation_preset: str = "default",
    seed: int = 17,
    node_mutations: int = 8,
    conn_mutations: int = 12,
) -> tuple[CPPNRenderer, Genome]:
    cfg = CPPNConfig(
        render_size=32,
        init_hidden_nodes=3,
        color_mode=color_mode,
        activation_preset=activation_preset,
        radial_scale=1.4 if activation_preset == "picbreeder" else 1.0,
    )
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(cfg, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=0.8, add_conn_rate=0.9)
    for _ in range(max(node_mutations, conn_mutations)):
        mutate_genome(genome, neat_cfg, cfg, tracker, rng)
    return renderer, genome


def _make_early_output_with_skip_genome() -> tuple[CPPNRenderer, Genome]:
    """Explicit DAG with multi-hop skips, early output at depth 1 feeding depth 3 output, and dead node."""
    cfg = CPPNConfig(render_size=32, color_mode="hsv")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    nodes = {
        0: NodeGene(0, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        1: NodeGene(1, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        2: NodeGene(2, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        3: NodeGene(3, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        # Output 4 at depth 1, ALSO feeding hidden 8 at depth 2!
        4: NodeGene(4, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["sin"], 0.15),
        # Output 5 at depth 2
        5: NodeGene(5, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["tanh"], -0.2),
        # Output 6 at depth 4 (deepest = L)
        6: NodeGene(6, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["sigmoid"], 0.1),
        7: NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["gaussian"], 0.05),
        8: NodeGene(8, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["cos"], -0.1),
        9: NodeGene(9, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["abs"], 0.25),
        # Dead-end hidden node at depth 5 (> L=4) -> safely excluded without changing output
        10: NodeGene(10, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["tanh"], 0.3),
    }
    conns = {
        1: ConnGene(0, 4, 1.3, True, 1),   # x -> out4 (depth 1)
        2: ConnGene(1, 7, -0.9, True, 2),  # y -> h7 (depth 1)
        3: ConnGene(4, 8, 0.8, True, 3),   # out4 -> h8 (depth 2)
        4: ConnGene(7, 8, -0.6, True, 4),  # h7 -> h8 (depth 2)
        5: ConnGene(7, 5, 1.1, True, 5),   # h7 -> out5 (depth 2)
        6: ConnGene(2, 5, 0.4, True, 6),   # d skip 0 -> 2 (pass-through at depth 1)
        7: ConnGene(8, 9, 1.2, True, 7),   # h8 -> h9 (depth 3)
        8: ConnGene(0, 9, -0.5, True, 8),  # x skip 0 -> 3 (pass-through at depths 1, 2)
        9: ConnGene(9, 6, 0.9, True, 9),   # h9 -> out6 (depth 4)
        10: ConnGene(7, 6, 0.7, True, 10), # h7 skip 1 -> 4 (pass-through at depths 2, 3)
        11: ConnGene(6, 10, 1.0, True, 11),  # dead branch depth 5
    }
    return renderer, Genome(genome_id=42, nodes=nodes, connections=conns)


@pytest.mark.parametrize("color_mode", ["rgb", "hsv", "picbreeder_hsv"])
@pytest.mark.parametrize("preset", ["default", "picbreeder"])
def test_layerized_cppn_exact_equivalence_random_dags(color_mode: str, preset: str) -> None:
    renderer, genome = _make_complex_neat_genome(
        color_mode=color_mode,
        activation_preset=preset,
        seed=101 if color_mode == "rgb" else 202,
        node_mutations=10,
        conn_mutations=16,
    )
    model = LayerizedCPPN(genome, renderer)

    max_diff = model.verify_equivalence(genome, render_size=32, atol=5e-5, strict=True)
    assert max_diff < 5e-5

    # Verify structural invariants: dense sequential nn.Linear layers & is_novel_mask
    assert model.num_layers == len(model.layers)
    assert model.layer_widths[0] == renderer.cfg.num_inputs
    assert model.layer_widths[-1] == renderer.cfg.num_outputs
    assert len(model.is_novel_mask) == model.num_layers
    for l_idx, layer in enumerate(model.layers):
        assert isinstance(layer, torch.nn.Linear)
        assert layer.weight.shape == (model.layer_widths[l_idx + 1], model.layer_widths[l_idx])
        assert model.is_novel_mask[l_idx].shape == (model.layer_widths[l_idx + 1],)

    # Verify gradients flow cleanly through every dense layer
    loss = model(render_size=24).pow(2).mean()
    loss.backward()
    for layer in model.layers:
        assert layer.weight.grad is not None
        assert layer.bias.grad is not None
        assert not torch.isnan(layer.weight.grad).any()


def test_layerized_cppn_early_outputs_skips_and_passthrough_masks() -> None:
    renderer, genome = _make_early_output_with_skip_genome()
    model = LayerizedCPPN(genome, renderer)

    assert model.num_layers == 4
    max_diff = model.verify_equivalence(genome, render_size=32, atol=1e-5, strict=True)
    assert max_diff < 1e-5

    # Verify pass-through slots have weight 1.0, bias 0.0, identity activation, and is_novel=False
    identity_id = ACTIVATION_NAME_TO_ID["identity"]
    found_passthrough = False
    for l_idx in range(model.num_layers):
        nov_mask = model.is_novel_mask[l_idx]
        act_ids = model.layer_act_ids[l_idx]
        W = model.layers[l_idx].weight.detach()
        b = model.layers[l_idx].bias.detach()
        for j in range(len(nov_mask)):
            if not bool(nov_mask[j].item()):
                found_passthrough = True
                assert int(act_ids[j].item()) == identity_id
                assert float(b[j].item()) == pytest.approx(0.0, abs=1e-7)
                # Exactly one 1.0 entry in row W[j]
                assert int((W[j] == 1.0).sum().item()) == 1
                assert float(W[j].abs().sum().item()) == pytest.approx(1.0, abs=1e-7)
    assert found_passthrough

    # Final output layer: out4 & out5 were computed early (is_novel=False), out6 computed at depth 4 (is_novel=True)
    assert model.is_novel_mask[-1].tolist() == [False, False, True]


def test_layerized_reinitialize_lecun_and_clone_independence() -> None:
    renderer, genome = _make_complex_neat_genome(color_mode="hsv", seed=33)
    model = LayerizedCPPN(genome, renderer)
    cloned = model.clone_model()

    # Exact match before modification
    with torch.no_grad():
        assert torch.allclose(model(32), cloned(32), atol=1e-6)

    # LeCun re-init on clone does not affect original
    cloned.reinitialize_lecun(seed=77)
    with torch.no_grad():
        assert model.verify_equivalence(genome, render_size=32) < 1e-5
        for layer in cloned.layers:
            assert torch.allclose(layer.bias, torch.zeros_like(layer.bias))
        assert not torch.allclose(model(32), cloned(32))


@pytest.mark.parametrize("color_mode", ["rgb", "hsv"])
def test_train_layerized_sgd_twin_and_relu_twin_reconstruct_target(color_mode: str) -> None:
    cfg = CPPNConfig(render_size=24, init_hidden_nodes=6, color_mode=color_mode)
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(23)
    genome = create_initial_genome(cfg, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=1.0, add_conn_rate=0.8)
    for _ in range(3):
        mutate_genome(genome, neat_cfg, cfg, tracker, rng)
    # Non-saturating output activations for fast deterministic unit-test convergence
    for oid in genome.output_ids():
        genome.nodes[oid].activation_id = ACTIVATION_NAME_TO_ID["tanh"]

    oracle = LayerizedCPPN(genome, renderer)
    assert oracle.verify_equivalence(genome, render_size=24, atol=1e-5) < 1e-5

    sgd_model, sgd_info = train_layerized_sgd_twin(
        genome=genome,
        renderer=renderer,
        steps=1000,
        lr=1e-2,
        render_size=24,
        seed=42,
        target_psnr=35.0,
        early_stop_psnr=40.0,
        max_restarts=2,
    )
    assert sgd_model.layer_widths == oracle.layer_widths
    assert sgd_model.num_parameters() == oracle.num_parameters()
    assert sgd_info["psnr"] > 25.0
    assert sgd_info["init"] == "lecun_normal"

    relu_model, relu_info = train_relu_sgd_twin(
        genome=genome,
        renderer=renderer,
        layer_widths=oracle.layer_widths,
        steps=1000,
        lr=1e-2,
        render_size=24,
        seed=42,
        target_psnr=35.0,
        early_stop_psnr=40.0,
        max_restarts=2,
    )
    assert isinstance(relu_model, ReLUCPPN)
    assert relu_model.layer_widths == oracle.layer_widths
    assert relu_model.num_parameters() == oracle.num_parameters()
    assert relu_info["psnr"] > 25.0

    with torch.no_grad():
        target = renderer.render_batch([genome], render_size=24)
        assert compute_psnr(sgd_model(24), target) == pytest.approx(sgd_info["psnr"], abs=1e-3)
        assert compute_psnr(relu_model(24), target) == pytest.approx(relu_info["psnr"], abs=1e-3)


def test_layer_column_sweeps_non_mutating_and_paired() -> None:
    renderer, genome = _make_complex_neat_genome(color_mode="hsv", seed=41, node_mutations=5)
    oracle = LayerizedCPPN(genome, renderer)
    relu = ReLUCPPN(oracle.layer_widths, renderer, seed=41)
    encoder = PixelEncoder(target_size=16, device="cpu")

    orig_weights = [l.weight.detach().clone() for l in oracle.layers]
    specs = sample_layer_column_specs(oracle.layer_widths, num_sweeps=6, seed=99)
    assert len(specs) == 6

    deltas = torch.linspace(-1.5, 1.5, steps=9)
    # Single sweep check: center frame delta=0 matches unperturbed render
    l_idx, c_idx, u = specs[0]
    frames = sweep_layer_column(oracle, l_idx, c_idx, u, deltas, render_size=24)
    assert frames.shape == (9, 3, 24, 24)
    with torch.no_grad():
        base = oracle(render_size=24)[0]
        assert torch.allclose(frames[4], base, atol=1e-6)

    rep_oracle = run_layer_column_sweeps(
        oracle, renderer, encoder, num_sweeps=6, deltas=deltas, render_size=24, seed=99
    )
    rep_relu = run_layer_column_sweeps(
        relu, renderer, encoder, num_sweeps=6, deltas=deltas, render_size=24, seed=99
    )

    # Models must not be mutated
    for orig, layer in zip(orig_weights, oracle.layers):
        assert torch.allclose(orig, layer.weight.detach(), atol=1e-7)

    # Exact paired (layer_idx, col_idx) across identical-width models
    assert [(s.layer_idx, s.col_idx) for s in rep_oracle.per_sweep] == [
        (s.layer_idx, s.col_idx) for s in rep_relu.per_sweep
    ]

    for rep in (rep_oracle, rep_relu):
        assert rep.num_sweeps == 6
        assert 0.0 <= rep.mean_path_straightness <= 1.0
        assert rep.mean_mid_sweep_jitter >= 0.0
        assert -1.0 <= rep.mean_min_identity_retention <= 1.0
        assert 0.0 < rep.mean_sym_preservation <= 1.0
        assert 0.0 <= rep.active_mean_path_straightness <= 1.0
        payload = json.dumps(rep.to_dict())
        assert "mean_sym_preservation" in payload
        assert "active_mean_path_straightness" in payload


def test_extract_layer_maps_and_pca_symmetry_and_novel_count() -> None:
    cfg = CPPNConfig(render_size=32, color_mode="rgb")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    # Construct explicit skip-heavy DAG with exact symmetry and pass-throughs:
    #   depth 1: h7 = cos(2*x) (symmetric, novel #1)
    #   depth 2: h8 = gaussian(h7) (symmetric, novel #2)
    #   depth 3: outputs use BOTH h7 (passed through at depth 2!) and h8
    nodes = {
        0: NodeGene(0, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        1: NodeGene(1, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        2: NodeGene(2, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        3: NodeGene(3, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        4: NodeGene(4, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        5: NodeGene(5, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        6: NodeGene(6, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        7: NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["cos"], 0.0),
        8: NodeGene(8, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["gaussian"], 0.0),
    }
    conns = {
        1: ConnGene(0, 7, 2.0, True, 1),   # x -> h7 (depth 1)
        2: ConnGene(7, 8, 1.5, True, 2),   # h7 -> h8 (depth 2)
        3: ConnGene(7, 4, 1.0, True, 3),   # h7 skip 1 -> 3 (pass-through at depth 2!)
        4: ConnGene(8, 4, 0.5, True, 4),   # h8 -> out4 (places out4 at depth 3)
        5: ConnGene(8, 5, 1.0, True, 5),   # h8 -> out5 (depth 3)
        6: ConnGene(1, 6, 1.0, True, 6),   # y skip 0 -> 3 (pass-through at depths 1 & 2!)
        7: ConnGene(8, 6, 0.5, True, 7),   # h8 -> out6 (places out6 at depth 3)
    }
    g = Genome(genome_id=7, nodes=nodes, connections=conns)
    model = LayerizedCPPN(g, renderer)
    assert model.verify_equivalence(g, render_size=32) < 1e-5

    report = extract_layer_maps_and_pca(model, renderer, render_size=32, corr_threshold=0.98)

    # B1: total_hidden_neurons counts only genuine structural hidden nodes (h7, h8);
    # all_slot_total_hidden_neurons preserves the full pass-through slot count (5).
    assert report.total_hidden_neurons == 2
    assert report.all_slot_total_hidden_neurons == 5  # layer1: [h7, y_pt], layer2: [h8, y_pt, h7_pt]
    assert report.num_structural_novel == 2  # only h7 and h8 are real hidden nodes
    # Empirical |rho| <= 0.98 deduplication must exclude y_pt (matches input y) and h7_pt (matches h7)
    assert report.num_novel_maps == 2
    assert report.raw_novel_hidden_sym_energy == pytest.approx(0.0, abs=1e-4)
    assert report.pca_active_hidden_sym_energy == pytest.approx(0.0, abs=1e-4)

    # Verify PCA total variance conservation over genuine structural hidden nodes in every layer
    for raw_l, smask, pca_l in zip(
        report.raw_layer_maps, report.structural_novel_masks, report.pca_layer_maps
    ):
        struct_l = raw_l[smask]
        raw_var = float(struct_l.reshape(struct_l.shape[0], -1).var(dim=1, unbiased=False).sum().item())
        pca_var = float(pca_l.reshape(pca_l.shape[0], -1).var(dim=1, unbiased=False).sum().item())
        assert pca_var == pytest.approx(raw_var, rel=1e-3, abs=1e-5)

    payload = json.dumps(report.to_dict())
    assert "num_novel_maps" in payload
    assert "pca_active_hidden_sym_energy" in payload


def test_run_layerized_masked_forgetting_both_model_types() -> None:
    renderer, genome = _make_complex_neat_genome(
        color_mode="hsv", seed=55, node_mutations=4, conn_mutations=4
    )
    oracle = LayerizedCPPN(genome, renderer)
    relu = ReLUCPPN(oracle.layer_widths, renderer, seed=55)
    encoder = PixelEncoder(target_size=16, device="cpu")

    for model in (oracle, relu):
        orig_w0 = model.layers[0].weight.detach().clone()
        rep = run_layerized_masked_forgetting(
            model=model,
            renderer=renderer,
            encoder=encoder,
            mask_type="right_half",
            edit_type="warm_shift",
            steps=50,
            lr=3e-3,
            render_size=24,
        )
        # Input model is never mutated
        assert torch.allclose(orig_w0, model.layers[0].weight.detach(), atol=1e-7)
        assert rep.finetuned_model is not None
        assert rep.num_parameters == model.num_parameters()
        assert rep.in_mask_mse_final < rep.in_mask_mse_initial
        assert rep.held_out_mse >= 0.0
        assert 0.0 <= rep.dinov2_cosine_drift <= 2.0
        payload = json.dumps(rep.to_dict())
        assert "held_out_mse" in payload
        # both errors are logged before training and after every step, and the ends are the reported values
        assert len(rep.in_mask_mse_path) == len(rep.held_out_mse_path) == 51
        assert rep.in_mask_mse_path[0] == pytest.approx(rep.in_mask_mse_initial, rel=1e-6) and rep.in_mask_mse_path[-1] == rep.in_mask_mse_final
        assert rep.held_out_mse_path[0] == 0.0 and rep.held_out_mse_path[-1] == rep.held_out_mse
        assert [rep.in_mask_mse_path[s] for s in range(0, 50, 3)] == rep.loss_history[:17]


def test_the_held_out_drift_leaves_out_the_edit_itself() -> None:
    """A network that changes only inside the mask forgets nothing, although the whole picture drifts."""
    renderer, _ = _make_complex_neat_genome(color_mode="hsv", seed=55, node_mutations=4, conn_mutations=4)

    class TwoHalves(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shift = torch.nn.Parameter(torch.zeros(2))

        def forward(self, render_size: int) -> torch.Tensor:
            half = torch.zeros(1, 3, render_size, render_size) + 0.4
            left, right = half[..., : render_size // 2] + self.shift[0], half[..., render_size // 2 :] + self.shift[1]
            return torch.cat([left, right], dim=-1)

        def clone_model(self) -> "TwoHalves":
            other = TwoHalves()
            other.load_state_dict(self.state_dict())
            return other

        def num_parameters(self) -> int:
            return 2

    rep = run_layerized_masked_forgetting(TwoHalves(), renderer, PixelEncoder(target_size=8, device="cpu"), steps=20, lr=1e-2, render_size=16)
    assert rep.in_mask_mse_final < rep.in_mask_mse_initial and rep.dinov2_cosine_drift > 1e-4
    assert rep.held_out_mse == 0.0 and rep.held_out_cosine_drift == pytest.approx(0.0, abs=1e-6)


def test_layerized_cppn_hero_checkpoints_exact_equivalence() -> None:
    """Verify lossless < 1e-5 equivalence on all existing deep HSV Hero checkpoints if present."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    hero_specs = [
        (root / "outputs" / "paper1" / "hero_run", "gen_0199.pt"),
        (root / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed137", "gen_0149.pt"),
        (root / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed256", "gen_0149.pt"),
    ]
    checked = 0
    for run_dir, ckpt_name in hero_specs:
        ckpt_path = run_dir / "checkpoints" / ckpt_name
        lineage_path = run_dir / "lineage.json"
        if not ckpt_path.exists() or not lineage_path.exists():
            continue
        from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

        ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        max_gen = max(int(e["gen"]) for e in lineage)
        top_id = int(
            max(
                [e for e in lineage if int(e["gen"]) == max_gen],
                key=lambda e: float(e.get("bald_score", 0.0)),
            )["genome_id"]
        )
        genome = next(g for g in ckpt["population"] if g.genome_id == top_id)
        cppn_raw = ckpt.get("config", {}).get("cppn", {})
        valid_fields = {f.name for f in dataclasses.fields(CPPNConfig)}
        cppn_cfg = CPPNConfig(**{k: v for k, v in cppn_raw.items() if k in valid_fields})
        renderer = CPPNRenderer(cppn_cfg, device=torch.device("cpu"))
        oracle = LayerizedCPPN(genome, renderer)
        max_diff = oracle.verify_equivalence(genome, render_size=64, atol=1e-5, strict=True)
        assert max_diff < 1e-5
        checked += 1
    if checked == 0:
        pytest.skip("No local saved hero checkpoints found under outputs/.")


def test_float32_render_sensitivity_is_small_deterministic_and_non_mutating() -> None:
    renderer, genome = _make_early_output_with_skip_genome()
    before = {cid: c.weight for cid, c in genome.connections.items()}
    s1 = float32_render_sensitivity(genome, renderer, render_size=32, seed=3)
    s2 = float32_render_sensitivity(genome, renderer, render_size=32, seed=3)
    assert s1 == s2
    assert 0.0 <= s1 < 1e-4
    assert {cid: c.weight for cid, c in genome.connections.items()} == before
    # a port error of order 1e-1 is far outside any roundoff multiple
    assert 1e-1 > 4.0 * s1

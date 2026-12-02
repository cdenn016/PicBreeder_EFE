"""Unit and integration tests for the Kumar et al. (2025) App. A.1-A.2 Picbreeder-Exact preset."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig, load_config
from efe_picbreeder.cppn import (
    ACTIVATION_FNS,
    ACTIVATION_NAME_TO_ID,
    CPPNRenderer,
    InnovationTracker,
    create_initial_genome,
    hsv_to_rgb,
    make_coordinate_grid,
    mutate_genome,
)
from efe_picbreeder.cppn.activations import (
    NUM_ACTIVATIONS,
    PICBREEDER_ACTIVATION_FNS,
    get_activation_fns,
)
from efe_picbreeder.engine import EvolutionRunner

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_picbreeder_activations_exact_values() -> None:
    """Verify Kumar et al. (2025) App. A.1 zero-centered activations and default preservation."""
    # Default preset must return exact legacy ACTIVATION_FNS tuple
    assert get_activation_fns() is ACTIVATION_FNS
    assert get_activation_fns("default") is ACTIVATION_FNS

    pb = get_activation_fns("picbreeder")
    assert pb is PICBREEDER_ACTIVATION_FNS
    assert len(pb) == NUM_ACTIVATIONS == 7

    with pytest.raises(ValueError, match="Unknown activation_preset"):
        get_activation_fns("nonexistent_preset")

    x = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=torch.float32)

    # 1. gaussian: 2 * exp(-x^2) - 1 in (-1, 1]
    g_fn = pb[ACTIVATION_NAME_TO_ID["gaussian"]]
    g_val = g_fn(x)
    assert torch.allclose(g_val, 2.0 * torch.exp(-(x * x)) - 1.0, atol=1e-6)
    assert torch.isclose(g_fn(torch.tensor(0.0)), torch.tensor(1.0))
    assert torch.isclose(g_fn(torch.tensor(float("inf"))), torch.tensor(-1.0))
    assert torch.isclose(g_fn(torch.tensor(float("-inf"))), torch.tensor(-1.0))
    assert torch.allclose(g_fn(-x), g_fn(x), atol=1e-6)
    assert (g_val > -1.0).all() and (g_val <= 1.0).all()

    # 2. sin: unscaled sin(x) (NOT sin(pi * x))
    sin_fn = pb[ACTIVATION_NAME_TO_ID["sin"]]
    assert torch.allclose(sin_fn(x), torch.sin(x), atol=1e-6)
    assert torch.isclose(sin_fn(torch.tensor(0.0)), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(sin_fn(torch.tensor(math.pi / 2.0)), torch.tensor(1.0), atol=1e-6)
    assert not torch.isclose(sin_fn(torch.tensor(1.0)), ACTIVATION_FNS[ACTIVATION_NAME_TO_ID["sin"]](torch.tensor(1.0)))

    # 3. cos: unscaled cos(x) (NOT cos(pi * x))
    cos_fn = pb[ACTIVATION_NAME_TO_ID["cos"]]
    assert torch.allclose(cos_fn(x), torch.cos(x), atol=1e-6)
    assert torch.isclose(cos_fn(torch.tensor(0.0)), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(cos_fn(torch.tensor(math.pi)), torch.tensor(-1.0), atol=1e-6)

    # 4. tanh: tanh(x)
    tanh_fn = pb[ACTIVATION_NAME_TO_ID["tanh"]]
    assert torch.allclose(tanh_fn(x), torch.tanh(x), atol=1e-6)
    assert torch.isclose(tanh_fn(torch.tensor(0.0)), torch.tensor(0.0), atol=1e-6)

    # 5. sigmoid: 2 / (1 + exp(-x)) - 1 in (-1, 1)
    sig_fn = pb[ACTIVATION_NAME_TO_ID["sigmoid"]]
    sig_val = sig_fn(x)
    expected_sig = 2.0 / (1.0 + torch.exp(-x)) - 1.0
    assert torch.allclose(sig_val, expected_sig, atol=1e-6)
    assert torch.isclose(sig_fn(torch.tensor(0.0)), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(sig_fn(torch.tensor(float("inf"))), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(sig_fn(torch.tensor(float("-inf"))), torch.tensor(-1.0), atol=1e-6)
    assert torch.allclose(sig_fn(-x), -sig_fn(x), atol=1e-6)
    # Overflow-safe at large magnitudes
    extreme = sig_fn(torch.tensor([-1000.0, 1000.0]))
    assert torch.isfinite(extreme).all()
    assert torch.allclose(extreme, torch.tensor([-1.0, 1.0]), atol=1e-6)

    # 6. abs: |x| (retained for slot compatibility)
    abs_fn = pb[ACTIVATION_NAME_TO_ID["abs"]]
    assert torch.allclose(abs_fn(x), torch.abs(x), atol=1e-6)

    # 7. identity: x
    id_fn = pb[ACTIVATION_NAME_TO_ID["identity"]]
    assert torch.allclose(id_fn(x), x, atol=1e-6)


def test_radial_scale_coordinate_grid() -> None:
    """Verify d = 1.4 * sqrt(x^2 + y^2) coordinate grid matches Kumar et al. (2025) App. A.2."""
    dev = torch.device("cpu")
    grid_default = make_coordinate_grid(33, dev)
    grid_pb = make_coordinate_grid(33, dev, radial_scale=1.4)

    assert grid_pb.shape == (33 * 33, 4)
    # x, y, b channels must remain identical
    assert torch.allclose(grid_pb[:, 0], grid_default[:, 0], atol=1e-6)
    assert torch.allclose(grid_pb[:, 1], grid_default[:, 1], atol=1e-6)
    assert torch.allclose(grid_pb[:, 3], torch.ones(33 * 33), atol=1e-6)

    # d channel must equal exact 1.4 * sqrt(x^2 + y^2)
    x, y, d = grid_pb[:, 0], grid_pb[:, 1], grid_pb[:, 2]
    assert torch.allclose(d, 1.4 * torch.sqrt(x * x + y * y), atol=1e-6)
    assert torch.isclose(d.max(), torch.tensor(1.4 * math.sqrt(2.0)), atol=1e-5)
    assert torch.isclose(d.min(), torch.tensor(0.0), atol=1e-6)

    # CPPNRenderer._get_grid must respect cfg.radial_scale
    renderer = CPPNRenderer(CPPNConfig(render_size=33, radial_scale=1.4), dev)
    assert torch.allclose(renderer._get_grid(33), grid_pb, atol=1e-6)


def test_picbreeder_hsv_color_mapping_and_v_symmetry() -> None:
    """Verify picbreeder_hsv: hsv2rgb(h mod 1, clip(s, 0, 1), clip(|v|, 0, 1)) and |v| symmetry."""
    dev = torch.device("cpu")
    pb_renderer = CPPNRenderer(CPPNConfig(color_mode="picbreeder_hsv"), dev)

    # 1. Exact symmetry between +v and -v across negative/wrapped hues and out-of-range S/V
    raw_pos = torch.tensor(
        [
            [-0.25, 0.6, 0.4],
            [1.0 / 3.0, 1.0, 0.75],
            [4.0 / 3.0, 1.5, 1.8],
            [0.15, -0.4, 0.9],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    ).reshape(5, 3, 1, 1)
    raw_neg_v = raw_pos.clone()
    raw_neg_v[:, 2, :, :] = -raw_pos[:, 2, :, :]

    rgb_pos = pb_renderer._map_color(raw_pos)
    rgb_neg = pb_renderer._map_color(raw_neg_v)
    assert torch.allclose(rgb_pos, rgb_neg, atol=1e-6)

    # 2. Exact formula verification against hsv_to_rgb(h mod 1, clip(s, 0, 1), clip(|v|, 0, 1))
    expected_hsv = torch.cat(
        [
            raw_neg_v[:, 0:1] % 1.0,
            raw_neg_v[:, 1:2].clamp(0.0, 1.0),
            raw_neg_v[:, 2:3].abs().clamp(0.0, 1.0),
        ],
        dim=1,
    )
    assert torch.allclose(rgb_neg, hsv_to_rgb(expected_hsv), atol=1e-6)

    # 3. Anchor values:
    # - negative s clips to 0 -> grayscale (|v|, |v|, |v|)
    assert torch.allclose(rgb_neg[3].reshape(3), torch.tensor([0.9, 0.9, 0.9]), atol=1e-5)
    # - h=4/3 mod 1 = 1/3 (green), s=1.5->1.0, |v|=1.8->1.0 -> pure green (0, 1, 0)
    assert torch.allclose(rgb_neg[2].reshape(3), torch.tensor([0.0, 1.0, 0.0]), atol=1e-5)
    # - v=0 -> pure black (0, 0, 0)
    assert torch.allclose(rgb_neg[4].reshape(3), torch.tensor([0.0, 0.0, 0.0]), atol=1e-5)

    # 4. Existing 'hsv' mode remains asymmetric under v -> -v (uses sigmoid(v))
    hsv_renderer = CPPNRenderer(CPPNConfig(color_mode="hsv"), dev)
    assert not torch.allclose(hsv_renderer._map_color(raw_pos), hsv_renderer._map_color(raw_neg_v))

    # 5. Unknown color_mode raises ValueError
    bad_renderer = CPPNRenderer(CPPNConfig(color_mode="invalid_mode"), dev)
    with pytest.raises(ValueError, match="Unknown color_mode"):
        bad_renderer._map_color(raw_pos)


def test_picbreeder_exact_yaml_and_batch_matches_reference() -> None:
    """Load configs/picbreeder_exact_rff.yaml and check render_batch == render_single_reference."""
    cfg = load_config(REPO_ROOT / "configs" / "picbreeder_exact_rff.yaml")

    assert cfg.cppn.activation_preset == "picbreeder"
    assert cfg.cppn.radial_scale == pytest.approx(1.4)
    assert cfg.cppn.color_mode == "picbreeder_hsv"
    assert cfg.cppn.activations == ["gaussian", "sin", "cos", "tanh", "sigmoid", "identity"]
    assert "abs" not in cfg.cppn.activations
    assert cfg.observer.kind == "rff_blr"
    assert cfg.encoder.backend == "dinov2"
    assert cfg.encoder.cpu_bf16 is True

    rng = random.Random(123)
    neat_cfg = NEATConfig(add_node_rate=0.5, add_conn_rate=0.5, toggle_conn_rate=0.2)
    tracker = InnovationTracker()
    abs_id = ACTIVATION_NAME_TO_ID["abs"]

    genomes = []
    for i in range(12):
        g = create_initial_genome(cfg.cppn, tracker, rng)
        for _ in range(i % 5 + 1):
            mutate_genome(g, neat_cfg, cfg.cppn, tracker, rng)
        # Ensure 'abs' is never sampled under the Picbreeder-Exact config
        for node in g.nodes.values():
            assert node.activation_id != abs_id
        genomes.append(g)

    renderer = CPPNRenderer(cfg.cppn, torch.device("cpu"))
    batched = renderer.render_batch(genomes, render_size=32)
    assert batched.shape == (12, 3, 32, 32)
    assert torch.isfinite(batched).all()
    assert batched.min().item() >= 0.0
    assert batched.max().item() <= 1.0

    for idx, g in enumerate(genomes):
        ref = renderer.render_single_reference(g, render_size=32)
        assert torch.allclose(batched[idx], ref, atol=1e-4), (
            f"Mismatch for genome {idx} (nodes={g.num_nodes}, depth={g.max_depth}): "
            f"max_diff={(batched[idx] - ref).abs().max().item()}"
        )

    # Confirm preset genuinely differs from legacy default HSV rendering on the same genomes
    legacy_renderer = CPPNRenderer(
        CPPNConfig(render_size=32, color_mode="hsv", activation_preset="default", radial_scale=1.0),
        torch.device("cpu"),
    )
    legacy_batched = legacy_renderer.render_batch(genomes, render_size=32)
    assert not torch.allclose(batched, legacy_batched, atol=1e-3)


def test_picbreeder_exact_2gen_evolution_smoke(tmp_path: Path) -> None:
    """Run a 2-generation evolution smoke test directly from configs/picbreeder_exact_rff.yaml."""
    cfg = load_config(REPO_ROOT / "configs" / "picbreeder_exact_rff.yaml")
    cfg.evolution.device = "cpu"
    cfg.evolution.pop_size = 8
    cfg.evolution.generations = 2
    cfg.selection.num_parents = 2
    cfg.encoder.jitter_views = 1
    cfg.observer.rff_dim = 128
    cfg.diagnostics.output_dir = str(tmp_path)
    cfg.diagnostics.grid_interval = 1
    cfg.diagnostics.checkpoint_interval = 2

    run_dir = tmp_path / "picbreeder_exact_smoke"
    runner = EvolutionRunner(cfg, run_dir=run_dir)
    res = runner.run(verbose=False)

    assert Path(res["run_dir"]) == run_dir
    assert (run_dir / "config.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "lineage.json").exists()
    assert (run_dir / "grids" / "gen_0000.png").exists()
    assert (run_dir / "grids" / "gen_0001.png").exists()
    assert (run_dir / "checkpoints" / "gen_0001.pt").exists()

    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["cppn"]["activation_preset"] == "picbreeder"
    assert saved_cfg["cppn"]["radial_scale"] == pytest.approx(1.4)
    assert saved_cfg["cppn"]["color_mode"] == "picbreeder_hsv"
    assert "abs" not in saved_cfg["cppn"]["activations"]

    metrics = runner.logger.load_metrics()
    assert len(metrics) == 2
    assert metrics[-1]["archive_size"] == 4
    for rec in metrics:
        assert math.isfinite(rec["bald_mean"])
        assert math.isfinite(rec["epistemic_mean"])
        assert math.isfinite(rec["aleatoric_mean"])

    # Verify 'abs' remained excluded across evolution
    abs_id = ACTIVATION_NAME_TO_ID["abs"]
    for genome in runner.population:
        for node in genome.nodes.values():
            assert node.activation_id != abs_id

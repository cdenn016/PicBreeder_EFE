"""Unit tests for the batched PyTorch CPPN renderer, activations, and RGB/HSV output modes."""

from __future__ import annotations

import math
import random

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn import (
    ACTIVATION_FNS,
    ACTIVATION_NAMES,
    CPPNRenderer,
    InnovationTracker,
    create_initial_genome,
    hsv_to_rgb,
    make_coordinate_grid,
    mutate_genome,
)


def test_coordinate_grid_properties() -> None:
    grid = make_coordinate_grid(112, torch.device("cpu"))
    assert grid.shape == (112 * 112, 4)
    x, y, d, b = grid[:, 0], grid[:, 1], grid[:, 2], grid[:, 3]
    assert torch.isclose(x.min(), torch.tensor(-1.0))
    assert torch.isclose(x.max(), torch.tensor(1.0))
    assert torch.isclose(y.min(), torch.tensor(-1.0))
    assert torch.isclose(y.max(), torch.tensor(1.0))
    assert torch.allclose(d, torch.sqrt(x * x + y * y), atol=1e-6)
    assert torch.allclose(b, torch.ones_like(b))


def test_all_seven_activations() -> None:
    assert len(ACTIVATION_NAMES) == 7
    assert len(ACTIVATION_FNS) == 7
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    for fn in ACTIVATION_FNS:
        y = fn(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()
    # Spot-check exact formulas
    assert torch.allclose(ACTIVATION_FNS[0](x), torch.exp(-2.5 * x * x))
    assert torch.allclose(ACTIVATION_FNS[1](x), torch.sin(math.pi * x))
    assert torch.allclose(ACTIVATION_FNS[2](x), torch.cos(math.pi * x))
    assert torch.allclose(ACTIVATION_FNS[3](x), torch.tanh(x))
    assert torch.allclose(ACTIVATION_FNS[4](x), torch.sigmoid(4.9 * x))
    assert torch.allclose(ACTIVATION_FNS[5](x), torch.abs(x))
    assert torch.allclose(ACTIVATION_FNS[6](x), x)


def test_hsv_to_rgb_primary_anchors() -> None:
    # Red (H=0), Green (H=1/3), Blue (H=2/3), White (S=0, V=1), Black (V=0)
    hsv = torch.tensor(
        [
            [0.0, 1.0, 1.0],
            [1.0 / 3.0, 1.0, 1.0],
            [2.0 / 3.0, 1.0, 1.0],
            [0.25, 0.0, 1.0],
            [0.75, 1.0, 0.0],
        ],
        dtype=torch.float32,
    ).reshape(5, 3, 1, 1)
    rgb = hsv_to_rgb(hsv).reshape(5, 3)
    expected = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(rgb, expected, atol=1e-5)


@pytest.mark.parametrize("color_mode", ["rgb", "hsv"])
def test_batched_matches_scalar_reference(color_mode: str) -> None:
    """Batched topological-layer evaluator must match unbatched reference across heterogeneous DAGs."""
    rng = random.Random(42)
    cppn_cfg = CPPNConfig(render_size=32, color_mode=color_mode, init_hidden_nodes=2)
    neat_cfg = NEATConfig(add_node_rate=0.5, add_conn_rate=0.5, toggle_conn_rate=0.2)
    tracker = InnovationTracker()

    genomes = []
    for i in range(12):
        g = create_initial_genome(cppn_cfg, tracker, rng)
        # Apply varying rounds of structural mutations so node counts and depths differ
        for _ in range(i % 5 + 1):
            mutate_genome(g, neat_cfg, cppn_cfg, tracker, rng)
        genomes.append(g)

    renderer = CPPNRenderer(cppn_cfg, torch.device("cpu"))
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


@pytest.mark.parametrize("size", [64, 112, 128])
def test_supported_render_resolutions(size: int) -> None:
    rng = random.Random(7)
    cppn_cfg = CPPNConfig(render_size=size)
    tracker = InnovationTracker()
    genomes = [create_initial_genome(cppn_cfg, tracker, rng) for _ in range(4)]
    renderer = CPPNRenderer(cppn_cfg, torch.device("cpu"))
    imgs = renderer.render_batch(genomes)
    assert imgs.shape == (4, 3, size, size)
    assert imgs.min().item() >= 0.0 and imgs.max().item() <= 1.0

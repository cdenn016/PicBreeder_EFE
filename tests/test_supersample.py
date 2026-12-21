"""Supersampled CPPN rendering: nested grid, box average, and removal of aliased patterns.

All tests use 16-pixel renders of hand-built genomes with one hidden node, on the CPU.
"""

from __future__ import annotations

import pytest
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.cppn.supersample import SupersampledRenderer, box_downsample, box_kernel_1d, fine_size

SIZE = 16


def _stripe_genome(weight: float, genome_id: int = 1) -> Genome:
    r"""Three outputs driven by one hidden unit $\sin(\pi w x)$, i.e. $w$ cycles across the image."""
    ident = ACTIVATION_NAME_TO_ID["identity"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, ident, 0.0) for i in range(4)}  # x, y, d, b
    nodes.update({i: NodeGene(i, NodeKind.OUTPUT, ident, 0.0) for i in (4, 5, 6)})
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["sin"], 0.0)
    conns = {1: ConnGene(in_id=0, out_id=7, weight=float(weight), enabled=True, innovation_id=1)}
    for k, out_id in enumerate((4, 5, 6), start=2):
        conns[k] = ConnGene(in_id=7, out_id=out_id, weight=2.0, enabled=True, innovation_id=k)
    return Genome(genome_id=genome_id, nodes=nodes, connections=conns)


def _renderer() -> CPPNRenderer:
    return CPPNRenderer(CPPNConfig(render_size=SIZE, color_mode="rgb"), device=torch.device("cpu"))


def test_box_kernel_is_the_trapezoid_rule_over_one_coarse_pixel() -> None:
    assert torch.allclose(box_kernel_1d(2), torch.tensor([0.25, 0.5, 0.25]))
    assert torch.allclose(box_kernel_1d(4), torch.tensor([0.125, 0.25, 0.25, 0.25, 0.125]))
    assert float(box_kernel_1d(6, dtype=torch.float64).sum()) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        box_kernel_1d(3)


@pytest.mark.parametrize("factor", [2, 4])
def test_box_downsample_keeps_constants_and_interior_linear_ramps(factor: int) -> None:
    n_fine = fine_size(SIZE, factor)
    assert n_fine == factor * (SIZE - 1) + 1
    coords = torch.linspace(-1.0, 1.0, n_fine, dtype=torch.float64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    ramp = (0.3 * xx - 0.2 * yy + 0.5).expand(2, 3, n_fine, n_fine).clone()  # (2, 3, N_f, N_f)
    out = box_downsample(ramp, factor)
    assert out.shape == (2, 3, SIZE, SIZE)
    coarse = ramp[..., ::factor, ::factor]
    assert torch.allclose(out[..., 1:-1, 1:-1], coarse[..., 1:-1, 1:-1], atol=1e-12)
    # A border pixel's box is truncated, which shifts its center inward by h/8 with h = 2/(N-1).
    h = 2.0 / (SIZE - 1)
    assert float((out[0, 0, 5, 0] - coarse[0, 0, 5, 0]).item()) == pytest.approx(0.3 * h / 8.0, abs=1e-12)

    const = torch.full((1, 3, n_fine, n_fine), 0.37, dtype=torch.float64)
    assert torch.allclose(box_downsample(const, factor), torch.full((1, 3, SIZE, SIZE), 0.37, dtype=torch.float64), atol=1e-12)
    with pytest.raises(ValueError):
        box_downsample(torch.zeros(1, 3, n_fine + 1, n_fine + 1), factor)


def test_fine_grid_contains_the_coarse_grid() -> None:
    renderer = _renderer()
    genome = _stripe_genome(1.5)
    coarse = renderer.render_batch([genome], render_size=SIZE)  # (1, 3, 16, 16)
    fine = renderer.render_batch([genome], render_size=fine_size(SIZE, 2))  # (1, 3, 31, 31)
    assert torch.allclose(fine[..., ::2, ::2], coarse, atol=1e-5)


def test_smooth_image_is_unchanged_and_aliased_stripes_are_removed() -> None:
    renderer = _renderer()
    aa = SupersampledRenderer(renderer, factor=4)
    assert aa.cfg is renderer.cfg  # attributes fall through to the wrapped renderer

    smooth = _stripe_genome(1.0)  # one cycle across the image, far below the Nyquist limit of 7.5
    point = renderer.render_batch([smooth])
    averaged = aa.render_batch([smooth])
    assert averaged.shape == point.shape == (1, 3, SIZE, SIZE)
    assert float((averaged - point)[..., 1:-1].abs().max()) < 0.01

    # w = 2 (N - 1) = 30 cycles: every coarse sample falls on the same phase of the stripe, so the
    # point render is a flat image that hides the pattern, and w = 29 folds to a one-cycle stripe.
    for weight in (29.0, 30.0):
        fast = _stripe_genome(weight)
        point = renderer.render_batch([fast])
        averaged = aa.render_batch([fast])
        interior = averaged[..., 1:-1]
        # The average over one pixel of two full cycles is the mean of the stripe, a flat image.
        assert float(interior.std()) < 0.02
        assert float(interior.min()) >= 0.0 and float(interior.max()) <= 1.0
    assert float(renderer.render_batch([_stripe_genome(29.0)]).std()) > 0.2  # the aliased stripe is visible


def test_factor_one_is_the_standard_render_and_chunks_agree() -> None:
    renderer = _renderer()
    genomes = [_stripe_genome(w, genome_id=i) for i, w in enumerate((0.5, 3.0, 11.0, 29.0, 6.5))]
    assert torch.equal(SupersampledRenderer(renderer, factor=1).render_batch(genomes), renderer.render_batch(genomes))
    whole = SupersampledRenderer(renderer, factor=2, chunk_size=8).render_batch(genomes)
    parts = SupersampledRenderer(renderer, factor=2, chunk_size=2).render_batch(genomes)
    assert torch.allclose(whole, parts, atol=1e-6)
    with pytest.raises(ValueError):
        SupersampledRenderer(renderer, factor=3)

"""Cyclic masked fine-tuning helpers and sweep attribute statistics (tiny images, no model download)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics import attribute_sweeps as asw
from efe_picbreeder.diagnostics import cyclic_forgetting as cf
from efe_picbreeder.diagnostics.weight_space import DifferentiableCPPN

SIZE = 12


def _renderer() -> CPPNRenderer:
    return CPPNRenderer(CPPNConfig(render_size=SIZE, color_mode="rgb"), device=torch.device("cpu"))


def _genome() -> Genome:
    """Two hidden layers with a skip connection, one zero-weight link and one zero bias."""
    ident = ACTIVATION_NAME_TO_ID["identity"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, ident, 0.0) for i in range(4)}  # x, y, d, b
    nodes.update({i: NodeGene(i, NodeKind.OUTPUT, ident, 0.1 * (i - 4)) for i in (4, 5, 6)})
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["sin"], 0.3)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["gaussian"], 0.0)
    nodes[9] = NodeGene(9, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["sin"], -0.2)
    edges = [(0, 7, 1.7), (1, 8, -1.1), (7, 9, 0.9), (8, 9, 1.3), (2, 9, 0.0), (9, 4, 1.5), (7, 5, -0.8), (8, 6, 1.1), (3, 6, 0.4)]
    conns = {k: ConnGene(in_id=a, out_id=b, weight=w, enabled=True, innovation_id=k) for k, (a, b, w) in enumerate(edges, start=1)}
    return Genome(genome_id=1, nodes=nodes, connections=conns)


class _GainImage(nn.Module):
    """A fixed picture times one learned gain per channel, so a change inside any region moves every pixel."""

    def __init__(self, base: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("base", base.clone())
        self.gain = nn.Parameter(torch.ones(1, 3, 1, 1))

    def forward(self, render_size: int | None = None) -> torch.Tensor:
        return self.base * self.gain

    def trainable_masks(self) -> dict[str, torch.Tensor]:
        return {}

    def num_trainable(self) -> int:
        return 3


class _FreePixels(nn.Module):
    """One free parameter per pixel, so a change inside a region leaves the rest untouched."""

    def __init__(self, base: torch.Tensor) -> None:
        super().__init__()
        self.pixels = nn.Parameter(base.clone())

    def forward(self, render_size: int | None = None) -> torch.Tensor:
        return self.pixels

    def trainable_masks(self) -> dict[str, torch.Tensor]:
        return {}

    def num_trainable(self) -> int:
        return int(self.pixels.numel())


def test_change_box_recovers_a_planted_rectangle() -> None:
    origin = torch.full((3, SIZE, SIZE), 0.4)
    distal = origin.clone()
    distal[:, 3:6, 5:9] += 0.3
    box = cf.change_box(origin, distal, mass=0.95, pad=0)
    assert (box.row_lo, box.row_hi, box.col_lo, box.col_hi) == (3, 6, 5, 9)
    assert box.area_fraction == pytest.approx(12 / SIZE**2)
    assert box.inside_mse == pytest.approx(0.09, rel=1e-5)
    assert box.outside_mse == 0.0
    assert box.inside_energy_fraction == pytest.approx(1.0)
    padded = cf.change_box(origin, distal, mass=0.95, pad=1)
    assert (padded.row_lo, padded.row_hi, padded.col_lo, padded.col_hi) == (2, 7, 4, 10)
    mask = padded.mask(SIZE, SIZE)
    assert mask.shape == (1, 1, SIZE, SIZE) and float(mask.sum()) == 30.0


def test_change_box_of_identical_images_is_the_whole_image() -> None:
    img = torch.rand(3, SIZE, SIZE)
    box = cf.change_box(img, img)
    assert box.area_fraction == 1.0 and box.total_mse == 0.0 and math.isnan(box.inside_energy_fraction)


def test_cycle_schedule_goes_out_and_back() -> None:
    assert cf.cycle_schedule(3) == [1, 2, 3, 2, 1, 0]
    assert len(cf.cycle_schedule(6)) == 12
    with pytest.raises(ValueError):
        cf.cycle_schedule(0)


def test_select_sweep_task_takes_the_largest_admissible_change() -> None:
    base = {"weight": 1.0, "sign": 1, "outside_mse": 0.0}
    records = [
        {**base, "conn_idx": 0, "area_fraction": 0.10, "inside_mse": 0.05},
        {**base, "conn_idx": 1, "area_fraction": 0.60, "inside_mse": 0.90},  # rectangle too large
        {**base, "conn_idx": 2, "area_fraction": 0.20, "inside_mse": 0.08},
        {**base, "conn_idx": 3, "area_fraction": 0.05, "inside_mse": 0.01},  # change too small
        {**base, "conn_idx": 4, "area_fraction": 0.05, "inside_mse": 0.50, "outside_mse": 0.01},  # leaks
    ]
    assert cf.select_sweep_task(records)["conn_idx"] == 2
    assert cf.select_sweep_task(records, max_area=0.7)["conn_idx"] == 1
    assert cf.select_sweep_task(records, min_inside_mse=0.2) is None


def test_single_weight_frames_start_at_the_origin_and_end_at_the_full_step() -> None:
    renderer, genome = _renderer(), _genome()
    frames = cf.single_weight_frames(genome, 0, -1.0, 4, renderer, render_size=SIZE)
    assert frames.shape == (5, 3, SIZE, SIZE)
    assert torch.allclose(frames[0], renderer.render_batch([genome], render_size=SIZE)[0], atol=1e-6)
    moved = genome.clone(new_genome_id=2, parent_ids=())
    moved.connections[1].weight -= 1.0
    assert torch.allclose(frames[4], renderer.render_batch([moved], render_size=SIZE)[0], atol=1e-6)
    records = cf.screen_single_weight_sweeps(genome, renderer, delta=1.0, render_size=SIZE)
    assert len(records) == 2 * 9 and {r["sign"] for r in records} == {1, -1}


def test_sparse_graph_model_matches_the_renderer_and_the_reference_model() -> None:
    renderer, genome = _renderer(), _genome()
    model = cf.SparseGraphModel(genome, renderer)
    ref = renderer.render_batch([genome], render_size=SIZE)
    old = DifferentiableCPPN(genome, renderer)
    out = model(render_size=SIZE)
    assert torch.allclose(out, ref, atol=1e-6)
    target = (ref * 0.8).detach()
    ((out - target) ** 2).mean().backward()
    ((old(render_size=SIZE) - target) ** 2).mean().backward()
    assert torch.allclose(model.edge_weights.grad, old.edge_weights.grad, atol=1e-7)
    assert torch.allclose(model.node_biases.grad, old.node_biases.grad, atol=1e-7)


def test_sparse_graph_model_gradient_in_float64_matches_finite_differences() -> None:
    renderer, genome = _renderer(), _genome()
    model = cf.SparseGraphModel(genome, renderer).double()
    grid = renderer._get_grid(SIZE).double()
    renderer._get_grid = lambda size: grid  # the float64 model needs a float64 grid
    target = torch.full((1, 3, SIZE, SIZE), 0.3, dtype=torch.float64)

    def loss() -> torch.Tensor:
        return ((model(render_size=SIZE) - target) ** 2).mean()

    loss().backward()
    eps = 1e-6
    for k in (0, 3, 5):
        with torch.no_grad():
            model.edge_weights[k] += eps
            up = float(loss())
            model.edge_weights[k] -= 2 * eps
            down = float(loss())
            model.edge_weights[k] += eps
        assert float(model.edge_weights.grad[k]) == pytest.approx((up - down) / (2 * eps), rel=1e-5, abs=1e-9)


def test_zero_parameters_stay_frozen_and_the_gradient_has_unit_norm() -> None:
    renderer, genome = _renderer(), _genome()
    model = cf.SparseGraphModel(genome, renderer)
    masks = model.trainable_masks()
    assert int(masks["edge_weights"].sum()) == 8  # the zero-weight link is frozen
    assert int(masks["node_biases"].sum()) == 4  # four of the six non-input biases are nonzero
    assert model.num_trainable() == 12
    target = torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    ((model(render_size=SIZE) - target) ** 2).mean().backward()
    norm = cf.unit_norm_gradient_(model, masks)
    assert norm > 0.0
    flat = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
    assert float(flat.norm()) == pytest.approx(1.0, abs=1e-5)
    assert float(model.edge_weights.grad[4]) == 0.0
    before = model.edge_weights.detach().clone()
    frames = torch.stack([model(render_size=SIZE)[0].detach(), target[0]])
    cf.run_cyclic_finetuning(model, frames, torch.ones(1, 1, SIZE, SIZE).index_fill_(3, torch.arange(6, SIZE), 0.0),
                             cycles=1, max_iters=5, warmup_iters=2, loss_threshold=1e-9, render_size=SIZE)
    assert float(model.edge_weights.detach()[4]) == 0.0
    assert not torch.equal(model.edge_weights.detach(), before)


def test_gelu_twin_has_the_published_parameter_count() -> None:
    renderer = _renderer()
    assert cf.GeluCPPN(renderer).num_trainable() == 29_120
    small = cf.GeluCPPN(renderer, num_hidden_layers=2, width=5, seed=3)
    assert small(render_size=SIZE).shape == (1, 3, SIZE, SIZE)
    assert all(layer.bias is None for layer in small.layers)
    again = cf.GeluCPPN(renderer, num_hidden_layers=2, width=5, seed=3)
    assert torch.equal(small.layers[0].weight, again.layers[0].weight)
    target = renderer.render_batch([_genome()], render_size=SIZE)
    _, info = cf.train_gelu_twin(target, renderer, steps=60, lr=3e-3, seed=0, num_hidden_layers=2, width=8, render_size=SIZE)
    start = float(((cf.GeluCPPN(renderer, num_hidden_layers=2, width=8, seed=0)(render_size=SIZE) - target) ** 2).mean())
    assert info["final_mse"] < start and info["steps"] == 60


def _two_frame_task() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(1)
    origin = 0.3 + 0.4 * torch.rand(3, SIZE, SIZE, generator=gen)
    distal = origin.clone()
    distal[:, 2:6, 2:6] = (distal[:, 2:6, 2:6] + 0.25).clamp(0.0, 1.0)
    frames = torch.stack([origin + (j / 2.0) * (distal - origin) for j in range(3)])  # G = 2
    mask = torch.zeros(1, 1, SIZE, SIZE)
    mask[:, :, 2:6, 2:6] = 1.0
    return frames, mask


def test_cyclic_finetuning_without_shared_parameters_forgets_nothing() -> None:
    frames, mask = _two_frame_task()
    model = _FreePixels(frames[0:1])
    report = cf.run_cyclic_finetuning(model, frames, mask, cycles=3, lr=5e-3, warmup_iters=5, max_iters=400, loss_threshold=1e-4)
    assert report.steps_total == 3 * 4 and len(report.val_mse_per_cycle) == 3
    assert report.val_mse_initial == 0.0 and max(report.val_mse_per_cycle) == 0.0
    assert report.threshold_rate == 1.0
    assert all(v < 1e-4 for v in report.distal_train_mse_per_cycle)
    assert report.iterations_total == sum(report.step_iterations) > 0
    assert math.isnan(report.mean_clip_distance)


def test_cyclic_finetuning_with_a_shared_gain_forgets_outside_the_rectangle() -> None:
    frames, mask = _two_frame_task()
    model = _GainImage(frames[0:1])
    embed = lambda x: x.reshape(x.shape[0], -1)  # noqa: E731
    report = cf.run_cyclic_finetuning(model, frames, mask, cycles=2, lr=5e-3, warmup_iters=5, max_iters=60,
                                      loss_threshold=1e-5, embed=embed)
    assert report.val_mse_initial == 0.0 and report.clip_distance_initial == pytest.approx(0.0, abs=1e-12)
    assert report.mean_val_mse > 0.0 and report.mean_clip_distance > 0.0
    assert len(report.step_final_loss) == 2 * 4 and len(report.clip_distance_per_cycle) == 2
    assert report.to_dict()["mean_val_mse"] == pytest.approx(report.mean_val_mse)


def test_a_step_already_under_the_threshold_takes_no_iteration() -> None:
    frames, mask = _two_frame_task()
    model = _FreePixels(frames[0:1])
    report = cf.run_cyclic_finetuning(model, frames[:1].repeat(3, 1, 1, 1), mask, cycles=1, loss_threshold=1e-6)
    assert report.iterations_total == 0 and report.threshold_rate == 1.0


def test_attribute_statistics_of_a_sweep_along_one_attribute() -> None:
    d = 6
    dirs = asw.attribute_directions(torch.eye(d)[:3] + 0.0, -torch.eye(d)[:3])  # axes 0, 1, 2
    scale = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    base = torch.zeros(d, dtype=torch.float64)
    base[5] = 1.0
    steps = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    straight = base.repeat(5, 1)
    straight[:, 1] = steps  # moves monotonically along attribute 1 only
    zigzag = base.repeat(5, 1)
    zigzag[:, 0] = torch.tensor([0.0, 0.2, -0.1, 0.3, 0.4], dtype=torch.float64)
    zigzag[:, 4] = steps  # also leaves the attribute span
    still = base.repeat(5, 1)
    stats = asw.sweep_attribute_statistics(torch.stack([straight, zigzag, still]), dirs, scale)
    assert stats["leading_attribute"].tolist()[:2] == [1, 0]
    assert stats["monotone_fraction"].tolist()[:2] == pytest.approx([1.0, 0.75])
    assert float(stats["selectivity"][0]) == pytest.approx(1.0)
    assert float(stats["semantic_share"][0]) == pytest.approx(1.0)
    assert float(stats["semantic_share"][1]) == pytest.approx(0.5)
    assert float(stats["straightness"][0]) == pytest.approx(1.0)
    assert float(stats["straightness"][1]) < 1.0
    assert float(stats["amplitude"][0]) == pytest.approx(0.4 / 2.0)
    assert math.isnan(float(stats["selectivity"][2])) and float(stats["monotone_fraction"][2]) == 0.0
    summary = asw.summarize_sweeps(stats, torch.tensor([True, True, False]), attribute_names=["a", "b", "c"])
    assert summary["num_visible"] == 2 and summary["visible_fraction"] == pytest.approx(2 / 3)
    assert summary["monotone_fraction"] == pytest.approx(0.875)
    assert summary["strictly_monotone_fraction"] == pytest.approx(0.5)
    assert summary["leading_attribute_counts"] == {"b": 1, "a": 1}


def test_attribute_scale_and_the_attribute_list() -> None:
    names = [a[0] for a in asw.ATTRIBUTE_PAIRS]
    assert len(names) == len(set(names)) == 24
    pool = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    dirs = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    assert float(asw.attribute_scale(pool, dirs)[0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        asw.attribute_scale(pool[:1], dirs)
    with pytest.raises(ValueError):
        asw.attribute_directions(torch.ones(1, 2), torch.ones(1, 2))

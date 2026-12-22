r"""Cyclic masked fine-tuning on single-weight sweep targets (Lehman and Stanley, 2026, Appendix C).

The protocol takes a network that draws an origin image $x_0$ and a curriculum of $G$ target images
$x_1, \dots, x_G$ obtained by moving one connection weight of a CPPN in $G$ equal steps. A cycle
trains toward $x_1, \dots, x_G$ and back through $x_{G-1}, \dots, x_0$, each for at most
``max_iters`` full-batch Adam iterations, with the loss restricted to a rectangle $B$ that contains
the change,

$$ \mathcal{L}_{\text{train}}(\theta; j) = \frac{1}{3|B|} \sum_{p \in B} \lVert f_\theta(p) - x_j(p) \rVert^2 , $$

and stops a step early once $\mathcal{L}_{\text{train}}$ falls below a threshold. After every cycle
the held-out loss compares the network with the origin image on the complement of the rectangle,

$$ \mathcal{L}_{\text{val}}(\theta) = \frac{1}{3|B^c|} \sum_{p \notin B} \lVert f_\theta(p) - x_0(p) \rVert^2 . $$

Forgetting is the mean of $\mathcal{L}_{\text{val}}$ over cycles. Two treatments are provided: the
sparse graph itself, in which only the parameters that are nonzero in the evolved network receive
gradient, and a dense bias-free GELU network of eight hidden layers of width 64 trained from scratch
on $x_0$. The gradient is scaled to unit $\ell_2$ norm before every Adam update, the learning rate
warms up linearly over the first ``warmup_iters`` iterations of the whole run, and the optimizer state
is carried across target changes, as in the source.

Reference: J. Lehman and K. O. Stanley, "Unified Factored Representations Resist Catastrophic
Forgetting", arXiv:2611.11020 (2026), Section 5 and Appendix C.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.cppn.activations import get_activation_fns
from efe_picbreeder.cppn.genome import NodeKind
from efe_picbreeder.diagnostics.weight_space import get_sorted_enabled_connections, sweep_single_weight

__all__ = [
    "ChangeBox",
    "CyclicForgettingReport",
    "GeluCPPN",
    "SparseGraphModel",
    "change_box",
    "cycle_schedule",
    "mask_rectangle",
    "run_cyclic_finetuning",
    "screen_single_weight_sweeps",
    "select_sweep_task",
    "single_weight_frames",
    "train_gelu_twin",
    "unit_norm_gradient_",
]


# ---------------------------------------------------------------------------
# Sweep targets and the training rectangle
# ---------------------------------------------------------------------------


@torch.no_grad()
def single_weight_frames(
    genome: Genome,
    conn_idx: int,
    delta: float,
    num_gradations: int,
    renderer: CPPNRenderer,
    render_size: int | None = None,
) -> torch.Tensor:
    r"""Frames $x_0, \dots, x_G$ of the sweep $w_c \to w_c + (j/G)\,\delta$, shape ``(G + 1, 3, H, W)``."""
    if num_gradations < 1:
        raise ValueError("num_gradations must be at least 1")
    deltas = [float(delta) * j / float(num_gradations) for j in range(num_gradations + 1)]
    return sweep_single_weight(genome, conn_idx, deltas, renderer, render_size=render_size)


@dataclass
class ChangeBox:
    """Rectangle that holds the change between two images, with the statistics used to screen it."""

    row_lo: int
    row_hi: int  # exclusive
    col_lo: int
    col_hi: int  # exclusive
    area_fraction: float
    inside_mse: float
    outside_mse: float
    inside_energy_fraction: float
    total_mse: float

    def mask(self, height: int, width: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Binary mask of shape ``(1, 1, H, W)``, one inside the rectangle."""
        m = torch.zeros((1, 1, height, width), dtype=torch.float32, device=device)
        m[:, :, self.row_lo : self.row_hi, self.col_lo : self.col_hi] = 1.0
        return m

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_lo": self.row_lo, "row_hi": self.row_hi, "col_lo": self.col_lo, "col_hi": self.col_hi,
            "area_fraction": self.area_fraction, "inside_mse": self.inside_mse,
            "outside_mse": self.outside_mse, "inside_energy_fraction": self.inside_energy_fraction,
            "total_mse": self.total_mse,
        }


def _mass_interval(marginal: torch.Tensor, tail: float) -> tuple[int, int]:
    """Smallest index interval ``[lo, hi)`` that leaves at most ``tail`` of the mass on each side."""
    total = float(marginal.sum().item())
    n = int(marginal.numel())
    if total <= 0.0:
        return 0, n
    cdf = torch.cumsum(marginal.double(), dim=0) / total  # (n,)
    lo = int(torch.searchsorted(cdf, torch.tensor(tail, dtype=torch.float64), right=True).item())
    hi = int(torch.searchsorted(cdf, torch.tensor(1.0 - tail, dtype=torch.float64), right=False).item()) + 1
    lo = max(0, min(lo, n - 1))
    hi = max(lo + 1, min(hi, n))
    return lo, hi


def change_box(
    origin: torch.Tensor,
    distal: torch.Tensor,
    mass: float = 0.95,
    pad: int = 1,
) -> ChangeBox:
    r"""Rectangle around the change from ``origin`` to ``distal``.

    With $m(p) = \tfrac13 \lVert x_G(p) - x_0(p) \rVert^2$ the per-pixel change, the rows and the
    columns of the rectangle are the central intervals of the row and column marginals of $m$ that
    leave $(1 - \text{mass})/2$ of the total on each side, widened by ``pad`` pixels. By the union
    bound the rectangle holds at least $2\,\text{mass} - 1$ of the total change before padding.

    Args:
        origin: ``(3, H, W)`` image in ``[0, 1]``.
        distal: ``(3, H, W)`` image in ``[0, 1]``.
        mass: Share of each marginal kept inside the rectangle.
        pad: Pixels added on every side.
    """
    if origin.shape != distal.shape or origin.dim() != 3:
        raise ValueError("origin and distal must both have shape (3, H, W)")
    if not 0.5 < mass < 1.0:
        raise ValueError("mass must lie in (0.5, 1)")
    m = ((distal.double() - origin.double()) ** 2).mean(dim=0)  # (H, W)
    height, width = int(m.shape[0]), int(m.shape[1])
    tail = 0.5 * (1.0 - mass)
    row_lo, row_hi = _mass_interval(m.sum(dim=1), tail)
    col_lo, col_hi = _mass_interval(m.sum(dim=0), tail)
    row_lo, row_hi = max(0, row_lo - pad), min(height, row_hi + pad)
    col_lo, col_hi = max(0, col_lo - pad), min(width, col_hi + pad)
    inside = m[row_lo:row_hi, col_lo:col_hi]
    n_in = int(inside.numel())
    n_out = height * width - n_in
    total = float(m.sum().item())
    e_in = float(inside.sum().item())
    return ChangeBox(
        row_lo=row_lo, row_hi=row_hi, col_lo=col_lo, col_hi=col_hi,
        area_fraction=n_in / float(height * width),
        inside_mse=e_in / max(n_in, 1),
        outside_mse=(total - e_in) / max(n_out, 1),
        inside_energy_fraction=e_in / total if total > 0.0 else float("nan"),
        total_mse=total / float(height * width),
    )


@torch.no_grad()
def screen_single_weight_sweeps(
    genome: Genome,
    renderer: CPPNRenderer,
    delta: float = 1.0,
    render_size: int | None = None,
    mass: float = 0.95,
    pad: int = 1,
    conn_indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    r"""Distal change and its rectangle for $w_c \pm \delta$ on every enabled connection.

    Returns one record per (connection, sign) with the ``ChangeBox`` statistics, in connection
    order with the positive sign first.
    """
    enabled = get_sorted_enabled_connections(genome)
    indices = list(range(len(enabled))) if conn_indices is None else [int(i) for i in conn_indices]
    records: list[dict[str, Any]] = []
    for ci in indices:
        frames = sweep_single_weight(genome, ci, [0.0, float(delta), -float(delta)], renderer, render_size=render_size)
        frames = frames.detach().float().cpu()  # (3, 3, H, W)
        for sign, frame in ((1, frames[1]), (-1, frames[2])):
            box = change_box(frames[0], frame, mass=mass, pad=pad)
            records.append({
                "conn_idx": ci,
                "innovation_id": int(enabled[ci].innovation_id),
                "weight": float(enabled[ci].weight),
                "sign": sign,
                "delta": float(sign) * float(delta),
                **box.to_dict(),
            })
    return records


def select_sweep_task(
    records: Sequence[dict[str, Any]],
    max_area: float = 0.25,
    min_inside_mse: float = 0.02,
    max_outside_mse: float = 0.002,
    min_weight_abs: float = 0.0,
) -> dict[str, Any] | None:
    r"""The admissible sweep with the largest change inside its rectangle, or ``None``.

    A sweep is admissible when its rectangle covers at most ``max_area`` of the image, the change
    inside it is at least ``min_inside_mse`` and the change outside it is at most ``max_outside_mse``.
    Ties go to the smaller rectangle, then to the lower connection index and the positive sign.
    """
    admissible = [
        r for r in records
        if r["area_fraction"] <= max_area
        and r["inside_mse"] >= min_inside_mse
        and r["outside_mse"] <= max_outside_mse
        and abs(float(r["weight"])) >= min_weight_abs
        and math.isfinite(float(r["inside_mse"]))
    ]
    if not admissible:
        return None
    return min(admissible, key=lambda r: (-float(r["inside_mse"]), float(r["area_fraction"]), int(r["conn_idx"]), -int(r["sign"])))


def cycle_schedule(num_gradations: int) -> list[int]:
    r"""Frame indices of one cycle: $1, \dots, G$ and back through $G - 1, \dots, 0$ ($2G$ steps)."""
    if num_gradations < 1:
        raise ValueError("num_gradations must be at least 1")
    return list(range(1, num_gradations + 1)) + list(range(num_gradations - 1, -1, -1))


def mask_rectangle(mask: torch.Tensor) -> tuple[int, int, int, int]:
    """Bounds ``(row_lo, row_hi, col_lo, col_hi)``, the upper ones exclusive, of a mask ``(1, 1, H, W)`` that is one rectangle."""
    rows = torch.nonzero(mask[0, 0].amax(dim=1) > 0).flatten().tolist()
    cols = torch.nonzero(mask[0, 0].amax(dim=0) > 0).flatten().tolist()
    if not rows or not bool((mask[0, 0, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] == 1).all()):
        raise ValueError("the mask is not one filled rectangle")
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _grid_pixels(
    renderer: CPPNRenderer, size: int, box: tuple[int, int, int, int] | None = None
) -> tuple[torch.Tensor, int, int]:
    """Network inputs ``(h * w, 4)`` of a picture of ``size`` pixels, or of the rectangle ``box`` of it, with ``h`` and ``w``.

    The rows are taken from the grid of the full picture. Activations and color map act on each pixel
    alone, so that a model evaluated on them gives the pixels of the full picture inside the rectangle.
    """
    grid = renderer._get_grid(size)  # (P, 4), row by row
    if box is None:
        return grid, size, size
    r0, r1, c0, c1 = box
    return grid.reshape(size, size, -1)[r0:r1, c0:c1].reshape((r1 - r0) * (c1 - c0), -1), r1 - r0, c1 - c0


class SparseGraphModel(nn.Module):
    r"""A genome's own graph, trainable only where the evolved parameter is nonzero.

    The image function is that of ``DifferentiableCPPN`` and of ``CPPNRenderer``: with nodes ordered
    by topological depth, the pre-activations of the $n_d$ nodes at depth $d$ are
    $S_{<d} W_d + b_d$, where $S_{<d}$ holds the activations of all shallower nodes at every pixel and
    $W_d$ is the block of connection weights into depth $d$. Evaluating one block per depth costs
    $O(P \sum_d n_{<d} n_d)$ and is about ten times faster than the all-nodes update for deep graphs.

    ``trainable_masks`` gives, for each parameter, the float mask that multiplies its gradient. A
    connection or bias that is exactly zero in the genome stays frozen, which for an imported
    Picbreeder genome leaves the nonzero connection weights as the only trained parameters.
    """

    def __init__(self, genome: Genome, renderer: CPPNRenderer) -> None:
        super().__init__()
        self.renderer = renderer
        self.num_outputs = int(renderer.cfg.num_outputs)
        self._act_fns = get_activation_fns(renderer.cfg.activation_preset)

        depths = genome.topological_depths()
        inputs = list(genome.input_ids())
        others = [nid for nid in sorted(genome.nodes.keys()) if genome.nodes[nid].kind != NodeKind.INPUT]
        l_max = max(depths.values(), default=0)
        # Column order: inputs, then depth by depth, nodes of equal activation adjacent.
        layers: list[list[int]] = [
            sorted((n for n in others if depths[n] == d), key=lambda n: (genome.nodes[n].activation_id, n))
            for d in range(1, l_max + 1)
        ]
        order = inputs + [n for layer in layers for n in layer]
        col = {nid: i for i, nid in enumerate(order)}
        bias_index = {nid: i for i, nid in enumerate(others)}

        enabled = get_sorted_enabled_connections(genome)
        self.edge_weights = nn.Parameter(torch.tensor([float(c.weight) for c in enabled], dtype=torch.float32))
        self.node_biases = nn.Parameter(torch.tensor([float(genome.nodes[n].bias) for n in others], dtype=torch.float32))

        self._plans: list[tuple[int, int, list[tuple[int, int, int]]]] = []
        offset = len(inputs)
        for li, nodes_d in enumerate(layers):
            local = {nid: j for j, nid in enumerate(nodes_d)}
            e_idx = [k for k, c in enumerate(enabled) if c.out_id in local]
            self.register_buffer(f"e_{li}", torch.tensor(e_idx, dtype=torch.long))
            self.register_buffer(f"src_{li}", torch.tensor([col[enabled[k].in_id] for k in e_idx], dtype=torch.long))
            self.register_buffer(f"dst_{li}", torch.tensor([local[enabled[k].out_id] for k in e_idx], dtype=torch.long))
            self.register_buffer(f"b_{li}", torch.tensor([bias_index[n] for n in nodes_d], dtype=torch.long))
            groups: list[tuple[int, int, int]] = []  # (activation id, first local column, one past last)
            for j, nid in enumerate(nodes_d):
                a = int(genome.nodes[nid].activation_id)
                if groups and groups[-1][0] == a:
                    groups[-1] = (a, groups[-1][1], j + 1)
                else:
                    groups.append((a, j, j + 1))
            self._plans.append((offset, len(nodes_d), groups))
            offset += len(nodes_d)
        self.register_buffer("out_cols", torch.tensor([col[o] for o in genome.output_ids()], dtype=torch.long))

        self._masks: dict[str, torch.Tensor] = {
            name: (p.detach() != 0.0).to(p.dtype) for name, p in self.named_parameters()
        }
        self.to(renderer.device)

    def forward(self, render_size: int | None = None, box: tuple[int, int, int, int] | None = None) -> torch.Tensor:
        """Render to ``(1, 3, H, W)`` in ``[0, 1]``, or only the rectangle ``box`` of that picture."""
        size = self.renderer.cfg.render_size if render_size is None else int(render_size)
        state, height, width = _grid_pixels(self.renderer, size, box)  # (P, 4)
        for li, (offset, n_d, groups) in enumerate(self._plans):
            w_d = state.new_zeros((offset, n_d)).index_put(
                (getattr(self, f"src_{li}"), getattr(self, f"dst_{li}")),
                self.edge_weights[getattr(self, f"e_{li}")],
                accumulate=True,
            )  # (n_<d, n_d)
            pre = state @ w_d + self.node_biases[getattr(self, f"b_{li}")]  # (P, n_d)
            outs = [self._act_fns[a](pre[:, s:t]) for a, s, t in groups]
            state = torch.cat([state, *outs], dim=1)  # (P, n_<d + n_d)
        raw = state.index_select(dim=1, index=self.out_cols)  # (P, 3)
        raw = raw.transpose(0, 1).reshape(1, self.num_outputs, height, width)
        return self.renderer._map_color(raw)

    def trainable_masks(self) -> dict[str, torch.Tensor]:
        return dict(self._masks)

    def num_trainable(self) -> int:
        return int(sum(int(m.sum().item()) for m in self._masks.values()))


class GeluCPPN(nn.Module):
    r"""Dense bias-free GELU network on the renderer's coordinate grid with the renderer's color map.

    Eight hidden layers of width 64 give $4 \cdot 64 + 7 \cdot 64^2 + 64 \cdot 3 = 29{,}120$
    parameters, the from-scratch baseline of Lehman and Stanley (2026, Appendix C). The constant
    input channel supplies the only bias.
    """

    def __init__(
        self,
        renderer: CPPNRenderer,
        num_hidden_layers: int = 8,
        width: int = 64,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.renderer = renderer
        self.num_outputs = int(renderer.cfg.num_outputs)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        dims = [int(renderer.cfg.num_inputs)] + [int(width)] * int(num_hidden_layers) + [self.num_outputs]
        self.layers = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:]))
        with torch.no_grad():
            for layer in self.layers:  # LeCun normal, variance 1 / fan_in
                fan_in = int(layer.weight.shape[1])
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=gen) / math.sqrt(fan_in))
        self.act = nn.GELU()
        self.to(renderer.device)

    def forward(self, render_size: int | None = None, box: tuple[int, int, int, int] | None = None) -> torch.Tensor:
        size = self.renderer.cfg.render_size if render_size is None else int(render_size)
        h, height, width = _grid_pixels(self.renderer, size, box)  # (P, 4)
        for layer in self.layers[:-1]:
            h = self.act(layer(h))  # (P, width)
        raw = self.layers[-1](h)  # (P, 3)
        raw = raw.transpose(0, 1).reshape(1, self.num_outputs, height, width)
        return self.renderer._map_color(raw)

    def trainable_masks(self) -> dict[str, torch.Tensor]:
        return {}

    def num_trainable(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def unit_norm_gradient_(model: nn.Module, masks: dict[str, torch.Tensor] | None = None, eps: float = 1e-12) -> float:
    r"""Mask the gradient, then scale the flattened gradient to unit $\ell_2$ norm in place.

    Returns the norm before scaling. A zero gradient is left at zero.
    """
    sq = 0.0
    named = [(n, p) for n, p in model.named_parameters() if p.grad is not None]
    for name, p in named:
        if masks and name in masks:
            p.grad.mul_(masks[name])
        sq += float((p.grad.double() ** 2).sum().item())
    norm = math.sqrt(sq)
    if norm > eps:
        for _, p in named:
            p.grad.div_(norm)
    return norm


def train_gelu_twin(
    target: torch.Tensor,
    renderer: CPPNRenderer,
    steps: int = 10_000,
    lr: float = 3e-3,
    seed: int = 0,
    num_hidden_layers: int = 8,
    width: int = 64,
    render_size: int | None = None,
) -> tuple[GeluCPPN, dict[str, Any]]:
    r"""Train a ``GeluCPPN`` from scratch on ``target`` (full-batch MSE, Adam, unit-norm gradient).

    Args:
        target: ``(1, 3, H, W)`` origin image in ``[0, 1]``.
        steps: Number of Adam iterations; there is no early stopping.

    Returns:
        The trained model and ``{"final_mse", "psnr", "steps", "lr", "seed", "num_parameters"}``.
    """
    size = int(target.shape[-1]) if render_size is None else int(render_size)
    model = GeluCPPN(renderer, num_hidden_layers=num_hidden_layers, width=width, seed=seed)
    target = target.to(renderer.device).float()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        loss = ((model(render_size=size) - target) ** 2).mean()
        loss.backward()
        unit_norm_gradient_(model)
        opt.step()
    with torch.no_grad():
        final_mse = float(((model(render_size=size) - target) ** 2).mean().item())
    info = {
        "final_mse": final_mse,
        "psnr": float(10.0 * math.log10(1.0 / max(final_mse, 1e-10))),
        "steps": int(steps), "lr": float(lr), "seed": int(seed),
        "num_parameters": model.num_trainable(),
    }
    return model, info


# ---------------------------------------------------------------------------
# Cyclic fine-tuning
# ---------------------------------------------------------------------------


@dataclass
class CyclicForgettingReport:
    """Outcome of one cyclic fine-tuning run."""

    cycles: int
    num_gradations: int
    lr: float
    warmup_iters: int
    max_iters: int
    loss_threshold: float
    num_trainable: int
    val_mse_initial: float
    val_mse_per_cycle: list[float]
    clip_distance_initial: float
    clip_distance_per_cycle: list[float]
    train_mse_origin_per_cycle: list[float]
    distal_train_mse_per_cycle: list[float]
    steps_total: int
    steps_reaching_threshold: int
    iterations_total: int
    step_iterations: list[int] = field(default_factory=list)
    step_final_loss: list[float] = field(default_factory=list)

    @property
    def mean_val_mse(self) -> float:
        return float(sum(self.val_mse_per_cycle) / max(len(self.val_mse_per_cycle), 1))

    @property
    def mean_clip_distance(self) -> float:
        vals = [v for v in self.clip_distance_per_cycle if math.isfinite(v)]
        return float(sum(vals) / len(vals)) if vals else float("nan")

    @property
    def threshold_rate(self) -> float:
        return self.steps_reaching_threshold / float(max(self.steps_total, 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles, "num_gradations": self.num_gradations, "lr": self.lr,
            "warmup_iters": self.warmup_iters, "max_iters": self.max_iters,
            "loss_threshold": self.loss_threshold, "num_trainable": self.num_trainable,
            "val_mse_initial": self.val_mse_initial, "val_mse_per_cycle": self.val_mse_per_cycle,
            "mean_val_mse": self.mean_val_mse,
            "clip_distance_initial": self.clip_distance_initial,
            "clip_distance_per_cycle": self.clip_distance_per_cycle,
            "mean_clip_distance": self.mean_clip_distance,
            "train_mse_origin_per_cycle": self.train_mse_origin_per_cycle,
            "distal_train_mse_per_cycle": self.distal_train_mse_per_cycle,
            "steps_total": self.steps_total, "steps_reaching_threshold": self.steps_reaching_threshold,
            "threshold_rate": self.threshold_rate, "iterations_total": self.iterations_total,
            "step_iterations": self.step_iterations, "step_final_loss": self.step_final_loss,
        }


def run_cyclic_finetuning(
    model: nn.Module,
    frames: torch.Tensor,
    mask: torch.Tensor,
    cycles: int = 30,
    lr: float = 1e-4,
    warmup_iters: int = 25,
    max_iters: int = 300,
    loss_threshold: float = 3e-3,
    embed: Callable[[torch.Tensor], torch.Tensor] | None = None,
    render_size: int | None = None,
    rectangle_only: bool = False,
) -> CyclicForgettingReport:
    r"""Cyclic fine-tuning of ``model`` on the sweep ``frames`` inside ``mask``.

    Args:
        model: Module whose ``forward(render_size)`` returns a ``(1, 3, H, W)`` image and which
            exposes ``trainable_masks()`` and ``num_trainable()``. It is modified in place.
        frames: ``(G + 1, 3, H, W)`` targets, ``frames[0]`` the origin image.
        mask: ``(1, 1, H, W)`` binary mask of the training rectangle.
        cycles: Number of out-and-back cycles ($2G$ target steps each).
        embed: Optional map from ``(B, 3, H, W)`` images to ``(B, d)`` unit vectors. When given, the
            cosine distance between the origin and the output with the origin's pixels pasted into
            the rectangle is recorded after every cycle.
        rectangle_only: Render only the rectangle in the training loop, whose loss reads no other
            pixel. Loss and gradient equal those of the full picture up to rounding. The model must
            accept ``forward(render_size, box)`` and the mask must be one filled rectangle. The
            evaluation after each cycle always renders the full picture.

    The validation loss is the mean squared error against ``frames[0]`` over the pixels outside the
    rectangle, averaged over the three channels.
    """
    device = next(model.parameters()).device
    frames = frames.to(device).float()
    mask = mask.to(device).float()
    size = int(frames.shape[-1]) if render_size is None else int(render_size)
    num_gradations = int(frames.shape[0]) - 1
    origin = frames[0:1]  # (1, 3, H, W)
    inv_mask = 1.0 - mask
    n_in = float(mask.sum().item()) * 3.0
    n_out = float(inv_mask.sum().item()) * 3.0
    if n_in <= 0.0 or n_out <= 0.0:
        raise ValueError("the training rectangle must leave pixels inside and outside it")

    masks = {n: m.to(device) for n, m in model.trainable_masks().items()}
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def _train_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (((pred - target) ** 2) * mask).sum() / n_in

    if rectangle_only:
        box = mask_rectangle(mask)
        part = frames[:, :, box[0] : box[1], box[2] : box[3]].contiguous()  # (G + 1, 3, h, w)

    def _step_loss(j: int) -> torch.Tensor:
        if rectangle_only:
            return ((model(render_size=size, box=box) - part[j : j + 1]) ** 2).sum() / n_in
        return _train_loss(model(render_size=size), frames[j : j + 1])

    @torch.no_grad()
    def _evaluate() -> tuple[float, float, float]:
        pred = model(render_size=size)
        val = float((((pred - origin) ** 2) * inv_mask).sum().item() / n_out)
        train0 = float(_train_loss(pred, origin).item())
        if embed is None:
            return val, float("nan"), train0
        pasted = mask * origin + inv_mask * pred  # only the held-out region can differ
        z = embed(torch.cat([origin, pasted], dim=0)).double()  # (2, d)
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return val, float(1.0 - float((z[0] * z[1]).sum().item())), train0

    val0, clip0, _ = _evaluate()
    schedule = cycle_schedule(num_gradations)
    val_per_cycle: list[float] = []
    clip_per_cycle: list[float] = []
    train0_per_cycle: list[float] = []
    distal_per_cycle: list[float] = []
    step_iters: list[int] = []
    step_loss: list[float] = []
    reached = 0
    it_global = 0

    for _ in range(int(cycles)):
        for j in schedule:
            used = 0
            loss_val = float("nan")
            hit = False
            while True:
                opt.zero_grad(set_to_none=True)
                loss = _step_loss(j)
                loss_val = float(loss.item())
                if loss_val < loss_threshold:
                    hit = True
                    break
                if used >= max_iters:
                    break
                loss.backward()
                unit_norm_gradient_(model, masks)
                scale = min(1.0, (it_global + 1) / float(warmup_iters)) if warmup_iters > 0 else 1.0
                for group in opt.param_groups:
                    group["lr"] = lr * scale
                opt.step()
                used += 1
                it_global += 1
            step_iters.append(used)
            step_loss.append(loss_val)
            reached += int(hit)
            if j == num_gradations:
                distal_per_cycle.append(loss_val)
        val, clip_d, train0 = _evaluate()
        val_per_cycle.append(val)
        clip_per_cycle.append(clip_d)
        train0_per_cycle.append(train0)

    return CyclicForgettingReport(
        cycles=int(cycles), num_gradations=num_gradations, lr=float(lr), warmup_iters=int(warmup_iters),
        max_iters=int(max_iters), loss_threshold=float(loss_threshold),
        num_trainable=int(model.num_trainable()),
        val_mse_initial=val0, val_mse_per_cycle=val_per_cycle,
        clip_distance_initial=clip0, clip_distance_per_cycle=clip_per_cycle,
        train_mse_origin_per_cycle=train0_per_cycle, distal_train_mse_per_cycle=distal_per_cycle,
        steps_total=len(step_iters), steps_reaching_threshold=reached, iterations_total=it_global,
        step_iterations=step_iters, step_final_loss=step_loss,
    )

r"""One rule for counting the distinct activation maps of an evolved graph or a dense twin.

A hidden unit's activation over the domain is a map $h \in R^{P}$. At threshold $\theta$ a unit is live when
$\mathrm{std}(h) > \theta$, and its map is distinct when, in addition, $|\rho(h, m)| \le 0.98$ for every input
map and every distinct map $m$ counted before it, in layer order. The rules differ only in $\theta$ and in the
units of the denominator:

$$s_{\text{own live}} = \frac{D_\theta}{L^{\text{own}}_\theta},\quad
  s_{\text{own all}} = \frac{D_\theta}{N^{\text{own}}},\quad
  s_{\text{slots all}} = \frac{D_\theta}{N^{\text{slots}}},\quad
  s_{\text{slots live}} = \frac{D_\theta}{L^{\text{slots}}_\theta},\quad
  s_{\text{no relay}} = \frac{D_\theta}{L^{\text{own}}_\theta - L^{\text{relay}}_\theta}.$$

A slot is a row of a hidden layer of the layered form. An own unit is a slot that holds a unit of the graph
itself and not a copy carrying an earlier value forward; every slot of a dense twin is an own unit, whatever
masks it inherited from the graph whose layer widths it has. A relay
is an own unit of a graph with one incoming connection and the identity activation, an affine copy of its
source. A copy is never distinct, so only the denominators differ between the unit sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.diagnostics.layerize import _deduplicate_novel_maps

THRESHOLDS: dict[str, float] = {"1e-4": 1e-4, "1e-3": 1e-3}
CORRELATION: float = 0.98
# Distinct maps per live unit of the graph's own, at the threshold that also decides liveness.
PRIMARY_RULE: str = "own_live_1e-3"
RULES: tuple[str, ...] = tuple(
    f"{kind}_{label}"
    for label in THRESHOLDS
    for kind in ("own_live", "own_all", "slots_all", "slots_live", "norelay_live")
)


@dataclass(frozen=True)
class GraphMaps:
    """Hidden maps of one graph or twin over the whole domain."""

    layers: list[torch.Tensor]  # per hidden layer (w_l, P)
    own: list[torch.Tensor]  # per hidden layer (w_l,) bool
    relay: list[torch.Tensor]  # per hidden layer (w_l,) bool, a subset of own
    inputs: torch.Tensor  # (k, P)


def _own_masks(model: Any, genome: Genome | None, keep: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per hidden layer, the slots of the graph's own units; all True without a genome (a dense twin)."""
    if genome is None:
        return [torch.ones(int(mask.sum()), dtype=torch.bool) for mask in keep]
    return [own.detach().cpu().bool()[mask] for own, mask in zip(model.hidden_is_novel_masks, keep)]


def _relay_masks(model: Any, genome: Genome | None, keep: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per hidden layer, the slots of relay units; all False without a genome (a dense twin)."""
    if genome is None:
        return [torch.zeros(int(mask.sum()), dtype=torch.bool) for mask in keep]
    identity = int(model.layer_specs[0][0].activation_id)
    incoming: dict[int, int] = {}
    for conn in genome.enabled_connections():
        incoming[conn.out_id] = incoming.get(conn.out_id, 0) + 1
    masks: list[torch.Tensor] = []
    for layer, mask in enumerate(keep):
        relay = torch.tensor(
            [
                bool(spec.is_novel) and int(spec.activation_id) == identity and incoming.get(spec.neat_node_id, 0) == 1
                for spec in model.layer_specs[layer + 1]
            ],
            dtype=torch.bool,
        )
        masks.append(relay[mask])
    return masks


@torch.no_grad()
def image_maps(model: Any, renderer: Any, genome: Genome | None = None, render_size: int | None = None) -> GraphMaps:
    """Hidden maps of a network or a dense twin over the pixel grid.

    A network is a ``LayerizedCPPN`` passed with its genome. A twin, ``ReLUCPPN`` or a trained copy of the
    layered form, is passed without one. Slots of an output that lies above the deepest layer, and the slots that carry it on, are left out, as in
    ``extract_layer_maps_and_pca``.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    hidden, _, _ = model.forward_with_activations(render_size=size)
    hidden = [layer.detach().float().cpu() for layer in hidden]  # (w_l, H, W)
    if hasattr(model, "hidden_is_non_output_masks"):
        keep = [mask.detach().cpu().bool() for mask in model.hidden_is_non_output_masks]
    else:
        keep = [torch.ones(layer.shape[0], dtype=torch.bool) for layer in hidden]
    grid = renderer._get_grid(size)[:, : renderer.cfg.num_inputs].detach().float().cpu()  # (P, k)
    return GraphMaps(
        layers=[layer[mask].reshape(int(mask.sum()), size * size) for layer, mask in zip(hidden, keep)],
        own=_own_masks(model, genome, keep),
        relay=_relay_masks(model, genome, keep),
        inputs=grid.T,
    )


@torch.no_grad()
def field_maps(model: Any, coords: torch.Tensor, genome: Genome | None = None) -> GraphMaps:
    """Hidden maps of a network (``LayerizedDAG`` with its genome) or of a dense twin over corpus points ``(P, k)``."""
    x = coords.detach().cpu().float()
    hidden, _, _ = model.forward_with_activations(x.to(model.device))
    layers = [layer.detach().float().cpu().T for layer in hidden]  # (w_l, P)
    keep = [torch.ones(layer.shape[0], dtype=torch.bool) for layer in layers]
    return GraphMaps(
        layers=layers,
        own=_own_masks(model, genome, keep),
        relay=_relay_masks(model, genome, keep),
        inputs=x.T,
    )


def count_maps(graph: GraphMaps) -> dict[str, int]:
    """Slots, own units, relays and, per threshold, distinct maps and live units.

    The maps of the own units are the candidates; a copy would never be counted.
    """
    counts = {
        "slots": sum(int(layer.shape[0]) for layer in graph.layers),
        "own": sum(int(mask.sum()) for mask in graph.own),
        "relay": sum(int(mask.sum()) for mask in graph.relay),
    }
    own_layers = [layer[mask] for layer, mask in zip(graph.layers, graph.own)]
    for label, theta in THRESHOLDS.items():
        distinct, _, _ = _deduplicate_novel_maps(own_layers, graph.inputs, CORRELATION, theta)
        live = [layer.var(dim=1, unbiased=False) > theta**2 for layer in graph.layers]  # (w_l,)
        counts[f"distinct_{label}"] = distinct
        counts[f"live_slots_{label}"] = sum(int(m.sum()) for m in live)
        counts[f"live_own_{label}"] = sum(int((m & own).sum()) for m, own in zip(live, graph.own))
        counts[f"live_relay_{label}"] = sum(int((m & relay).sum()) for m, relay in zip(live, graph.relay))
    return counts


def shares(counts: dict[str, int]) -> dict[str, float]:
    """Every rule of ``RULES`` from the counts; NaN when its denominator is zero."""

    def _ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator > 0 else math.nan

    values: dict[str, float] = {}
    for label in THRESHOLDS:
        distinct = counts[f"distinct_{label}"]
        values[f"own_live_{label}"] = _ratio(distinct, counts[f"live_own_{label}"])
        values[f"own_all_{label}"] = _ratio(distinct, counts["own"])
        values[f"slots_all_{label}"] = _ratio(distinct, counts["slots"])
        values[f"slots_live_{label}"] = _ratio(distinct, counts[f"live_slots_{label}"])
        values[f"norelay_live_{label}"] = _ratio(distinct, counts[f"live_own_{label}"] - counts[f"live_relay_{label}"])
    return values

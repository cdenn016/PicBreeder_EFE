r"""The reader of the picbreeder-vlm runs draws what their engine draws.

The reference is a port of the engine's forward pass (neat-python 0.92 and ``blog/breed/cppn.js``): nodes are evaluated
only if all their sources are, ``outAct`` is applied to the three outputs after the network, and the picture is taken on
the grid $x = (2i - (R - 1)) / R$ with $d = \sqrt{2} \sqrt{x^2 + y^2}$. Made-up networks only.
"""

from __future__ import annotations

import colorsys
import math
import random
from typing import Any

import numpy as np
import pytest

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import CPPNRenderer
from efe_picbreeder.cppn.picbreeder_vlm_archive import (
    ENGINE_CLAMP,
    apply_out_act,
    entry_to_graph,
    evaluated_nodes,
    import_entry,
    max_periodic_input,
)

SIZE = 128  # the size of the engine's thumbnails, for which the input weights are rescaled
NAMES = ("sin", "sigmoid", "gaussian", "cos", "identity")
FUNCTIONS = {
    "identity": lambda z: z,
    "sigmoid": lambda z: 2.0 / (1.0 + np.exp(-np.clip(z, -60, 60))) - 1.0,
    "gaussian": lambda z: 2.0 * np.exp(-np.clip(z, -60, 60) ** 2) - 1.0,
    "cos": lambda z: np.cos(np.clip(z, -60, 60)),
    "sin": lambda z: np.sin(np.clip(z, -60, 60)),
}


def _config() -> CPPNConfig:
    return CPPNConfig(activation_preset="picbreeder", color_mode="picbreeder_hsv", radial_scale=1.4, render_size=SIZE)


def _entry(seed: int) -> dict[str, Any]:
    """A made-up network: outputs that feed other nodes, nodes without incoming links, disabled links and ``outAct``."""
    rng = random.Random(seed)
    hidden = list(range(3, 9))
    order = [0, 1, 2, *hidden]
    rng.shuffle(order)
    nodes = [{"key": k, "activation": rng.choice(NAMES)} for k in (-1, -2, -3, -4, 0, 1, 2, *hidden)]
    links = []
    for i, target in enumerate(order):
        sources = [-1, -2, -3, -4, *order[:i]]
        for source in rng.sample(sources, rng.choice((0, 1, 2, 3, 3))):
            links.append({"from": source, "to": target, "weight": rng.uniform(-3, 3), "enabled": rng.random() > 0.1})
    return {"nodes": nodes, "connections": links, "outAct": [rng.choice(NAMES) for _ in range(3)]}


def _engine(entry: dict[str, Any], color: bool) -> np.ndarray:
    """The picture ``(3, SIZE, SIZE)`` of the engine, before the rounding to bytes."""
    axis = (2.0 * np.arange(SIZE) - (SIZE - 1)) / SIZE
    x, y = np.meshgrid(axis, axis)
    values = {-1: x, -2: y, -3: np.hypot(x, y) * math.sqrt(2.0), -4: np.ones_like(x)}
    activation = {n["key"]: n["activation"] for n in entry["nodes"]}
    links = [c for c in entry["connections"] if c["enabled"]]
    while True:
        ready = [n for n in {c["to"] for c in links} if n not in values and all(c["from"] in values for c in links if c["to"] == n)]
        if not ready:
            break
        for n in ready:
            values[n] = FUNCTIONS[activation[n]](sum(values[c["from"]] * c["weight"] for c in links if c["to"] == n))
    o = [FUNCTIONS[g](values.get(k, np.zeros_like(x))) for k, g in zip((0, 1, 2), entry["outAct"])]
    v = np.clip(np.abs(o[2]), 0.0, 1.0)
    if not color:
        return np.stack([v, v, v])
    h, s = (o[0] + 1.0) % 1.0, np.clip(o[1], 0.0, 1.0)
    rgb = np.vectorize(colorsys.hsv_to_rgb)(h, s, v)
    return np.stack(rgb)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("color", [True, False])
def test_the_imported_network_draws_what_the_engine_draws(seed: int, color: bool) -> None:
    cfg = _config()
    genome, _ = import_entry(_entry(seed), color, cfg)
    ours = CPPNRenderer(cfg, device="cpu").render_batch([genome], render_size=SIZE)[0].double().numpy()
    theirs = _engine(_entry(seed), color)
    assert np.abs(ours - theirs).max() < 2e-3  # float32 against float64, through the hue's wrap away from its edges


def test_a_node_without_incoming_links_has_the_value_zero_and_stops_what_it_feeds() -> None:
    links = [(-1, 3, 1.0), (4, 3, 1.0), (-2, 5, 1.0), (5, 0, 1.0), (3, 1, 1.0)]
    assert evaluated_nodes({-1, -2, -3, -4}, links) == {-1, -2, -3, -4, 5, 0}  # 4 has no link, so 3 and 1 are never set


def test_input_activations_that_the_engine_would_apply_are_refused() -> None:
    with pytest.raises(ValueError, match="input activations"):
        entry_to_graph({**_entry(0), "inAct": ["sin"] * 4}, True)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("color", [True, False])
def test_out_act_given_to_the_network_without_it_draws_what_the_engine_draws(seed: int, color: bool) -> None:
    cfg, entry = _config(), _entry(seed)
    without, _ = import_entry({**entry, "outAct": None}, color, cfg)
    genome = apply_out_act(without, entry["outAct"], color)
    ours = CPPNRenderer(cfg, device="cpu").render_batch([genome], render_size=SIZE)[0].double().numpy()
    assert np.abs(ours - _engine(entry, color)).max() < 2e-3
    assert apply_out_act(without, ["identity"] * 3, color).to_dict() == without.to_dict()


@pytest.mark.parametrize("weight, beyond", [(2.0, False), (400.0, True)])
def test_a_periodic_node_beyond_the_engines_clamp_is_found(weight: float, beyond: bool) -> None:
    cfg = _config()
    entry = {
        "nodes": [{"key": k, "activation": "sin" if k == 3 else "identity"} for k in (-1, -2, -3, -4, 0, 1, 2, 3)],
        "connections": [{"from": -4, "to": 3, "weight": weight, "enabled": True}, {"from": -1, "to": 3, "weight": weight, "enabled": True},
                        {"from": 3, "to": 2, "weight": 1.0, "enabled": True}],
        "outAct": ["identity"] * 3,
    }
    genome, _ = import_entry(entry, False, cfg)
    assert (max_periodic_input(genome, cfg, SIZE) > ENGINE_CLAMP) is beyond
    ours = CPPNRenderer(cfg, device="cpu").render_batch([genome], render_size=SIZE)[0].double().numpy()
    assert bool(np.abs(ours - _engine(entry, False)).max() > 0.1) is beyond

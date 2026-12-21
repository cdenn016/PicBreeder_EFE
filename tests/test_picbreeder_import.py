"""Tests for the Picbreeder XML importer (``efe_picbreeder.cppn.picbreeder_import``).

All genomes here are hand-built and tiny; no released genome file is read.
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import CPPNRenderer, NodeKind
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.picbreeder_import import (
    load_picbreeder_zip,
    matched_marginal_random_genome,
    picbreeder_graph_to_genome,
    reference_forward,
)


def _cfg(render_size: int = 16) -> CPPNConfig:
    return CPPNConfig(
        render_size=render_size,
        color_mode="picbreeder_hsv",
        activation_preset="picbreeder",
        radial_scale=1.4,
        activations=["gaussian", "sin", "cos", "tanh", "sigmoid", "identity"],
    )


def _node(node_id: int, activation: str, node_type: str, label: str | None = None) -> str:
    lab = f' label="{label}"' if label else ""
    return (
        f'<node{lab} type="{node_type}"><marking branch="7" id="{node_id}"/>'
        f"<activation>{activation}(x)</activation></node>"
    )


def _link(link_id: int, src: int, dst: int, weight: float) -> str:
    return (
        f'<link><marking branch="7" id="{link_id}"/><source branch="7" id="{src}"/>'
        f'<target branch="7" id="{dst}"/><weight>{weight}</weight></link>'
    )


def _write_zip(path: Path, nodes: list[str], links: list[str]) -> Path:
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?><data version="1.0"><genome age="3">'
        f'<nodes count="{len(nodes)}">{"".join(nodes)}</nodes>'
        f'<links count="{len(links)}">{"".join(links)}</links></genome></data>'
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a", xml)
    return path


INPUTS = [_node(0, "identity", "in", "bias"), _node(1, "identity", "in", "d"),
          _node(2, "identity", "in", "x"), _node(3, "identity", "in", "y")]


def _color_zip(tmp_path: Path) -> Path:
    """Color genome whose brightness output also feeds a hidden node and the hue output."""
    nodes = INPUTS + [
        _node(4, "gaussian", "out", "brightness"),
        _node(5, "sin", "out", "hue"),
        _node(6, "sigmoid", "out", "saturation"),
        _node(10, "gaussian", "hidden"),
        _node(11, "sin", "hidden"),
        _node(12, "sigmoid", "hidden"),
        _node(13, "gaussian", "hidden"),  # reaches no output and must be pruned
    ]
    links = [
        _link(0, 2, 10, 1.3), _link(1, 1, 10, -0.7), _link(2, 3, 11, 2.1), _link(3, 0, 11, 0.4),
        _link(4, 10, 4, 1.9), _link(5, 11, 4, -1.1),
        _link(6, 4, 12, 0.8), _link(7, 2, 12, -0.5),  # output used as an internal node
        _link(8, 12, 5, 1.5), _link(9, 4, 5, 0.6),     # output to output
        _link(10, 11, 6, 2.2), _link(11, 12, 6, 0.0),  # a zero-weight link is kept
        _link(12, 3, 13, 1.0),
    ]
    return _write_zip(tmp_path / "color.zip", nodes, links)


def _gray_zip(tmp_path: Path) -> Path:
    nodes = INPUTS + [_node(4, "gaussian", "out", "ink"), _node(10, "sin", "hidden"), _node(11, "gaussian", "hidden")]
    links = [_link(0, 2, 10, 1.7), _link(1, 3, 11, -2.0), _link(2, 1, 11, 0.9), _link(3, 10, 4, 1.2), _link(4, 11, 4, -0.6)]
    return _write_zip(tmp_path / "gray.zip", nodes, links)


def _max_render_gap(genome, graph, size: int = 16) -> float:
    renderer = CPPNRenderer(_cfg(size), device="cpu")
    rgb = renderer.render_batch([genome])[0].double().numpy()  # (3, H, W)
    ref = reference_forward(graph, render_size=size, radial_scale=1.4)["rgb"]  # (3, H, W)
    return float(np.abs(rgb - ref).max())


def test_color_genome_structure_and_render(tmp_path: Path) -> None:
    graph = load_picbreeder_zip(_color_zip(tmp_path))
    assert not graph.grayscale
    genome, info = picbreeder_graph_to_genome(graph, _cfg())

    assert genome.input_ids() == [0, 1, 2, 3] and genome.output_ids() == [4, 5, 6]
    # Three hidden nodes survive pruning; brightness becomes a fourth hidden node with an identity readout.
    assert info["pruned_nodes"] == 1 and info["split_outputs"] == ["v"]
    assert len(genome.hidden_ids()) == 4
    identity = ACTIVATION_NAME_TO_ID["identity"]
    assert genome.nodes[6].activation_id == identity
    assert genome.nodes[4].activation_id == ACTIVATION_NAME_TO_ID["sin"]
    assert genome.nodes[5].activation_id == ACTIVATION_NAME_TO_ID["sigmoid"]
    # 12 links among kept nodes plus the weight-one readout of the split brightness node.
    assert len(genome.enabled_connections()) == 13
    assert all(genome.nodes[c.in_id].kind != NodeKind.OUTPUT for c in genome.enabled_connections())
    assert _max_render_gap(genome, graph) < 1e-5


def test_grayscale_genome_has_zero_hue_and_saturation(tmp_path: Path) -> None:
    graph = load_picbreeder_zip(_gray_zip(tmp_path))
    assert graph.grayscale
    genome, info = picbreeder_graph_to_genome(graph, _cfg())
    assert info["split_outputs"] == [] and len(genome.hidden_ids()) == 2
    assert len(genome.enabled_connections()) == 5 + 2  # two zero-weight links feed hue and saturation
    rgb = CPPNRenderer(_cfg(), device="cpu").render_batch([genome])[0]
    assert torch.allclose(rgb[0], rgb[1]) and torch.allclose(rgb[1], rgb[2])  # gray image
    assert float(rgb.std()) > 1e-3
    assert _max_render_gap(genome, graph) < 1e-5


def test_orientation_follows_the_x_input(tmp_path: Path) -> None:
    """A genome whose brightness is tanh(x) must vary along image columns and be constant along rows."""
    nodes = INPUTS + [_node(4, "tanh", "out", "ink")]
    graph = load_picbreeder_zip(_write_zip(tmp_path / "x.zip", nodes, [_link(0, 2, 4, 1.0)]))
    genome, _ = picbreeder_graph_to_genome(graph, _cfg())
    img = CPPNRenderer(_cfg(), device="cpu").render_batch([genome])[0, 0]  # (H, W) = |tanh(x)|
    assert float((img - img[0:1, :]).abs().max()) < 1e-6
    assert float(img[0, 0]) == pytest.approx(float(np.tanh(1.0)), abs=1e-5)
    assert float(img[0, 8]) < float(img[0, 0])


def test_cycle_and_doctype_are_rejected(tmp_path: Path) -> None:
    nodes = INPUTS + [_node(4, "gaussian", "out", "ink"), _node(10, "sin", "hidden"), _node(11, "sin", "hidden")]
    links = [_link(0, 2, 10, 1.0), _link(1, 10, 11, 1.0), _link(2, 11, 10, 1.0), _link(3, 11, 4, 1.0)]
    graph = load_picbreeder_zip(_write_zip(tmp_path / "cyc.zip", nodes, links))
    with pytest.raises(ValueError, match="cycle"):
        picbreeder_graph_to_genome(graph, _cfg())

    bad = tmp_path / "dtd.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("a", '<?xml version="1.0"?><!DOCTYPE data [<!ENTITY e "x">]><data/>')
    with pytest.raises(ValueError, match="DTD"):
        load_picbreeder_zip(bad)


def test_matched_marginal_random_genome_preserves_marginals(tmp_path: Path) -> None:
    for make in (_color_zip, _gray_zip):
        graph = load_picbreeder_zip(make(tmp_path))
        genome, _ = picbreeder_graph_to_genome(graph, _cfg())
        rng = random.Random(5)
        twin = matched_marginal_random_genome(genome, _cfg(), rng)
        other = matched_marginal_random_genome(genome, _cfg(), rng)

        def _hidden_acts(g):
            return sorted(g.nodes[h].activation_id for h in g.hidden_ids())

        def _weights(g):
            return sorted(round(c.weight, 9) for c in g.enabled_connections())

        assert len(twin.hidden_ids()) == len(genome.hidden_ids())
        assert len(twin.enabled_connections()) == len(genome.enabled_connections())
        assert _hidden_acts(twin) == _hidden_acts(genome)
        assert [twin.nodes[o].activation_id for o in twin.output_ids()] == [genome.nodes[o].activation_id for o in genome.output_ids()]
        assert _weights(twin) == _weights(genome)
        assert all(n.bias == 0.0 for n in twin.nodes.values())
        twin.topological_depths()  # raises on a cycle
        # every hidden node lies on a path from an input to an output
        outs = set(twin.output_ids())
        succ = {n: [] for n in twin.nodes}
        pred = {n: [] for n in twin.nodes}
        for c in twin.enabled_connections():
            succ[c.in_id].append(c.out_id)
            pred[c.out_id].append(c.in_id)
        for h in twin.hidden_ids():
            assert pred[h], "hidden node without an input"
            stack, seen = [h], set()
            while stack:
                v = stack.pop()
                if v in seen:
                    continue
                seen.add(v)
                stack.extend(succ[v])
            assert seen & outs, "hidden node that reaches no output"
        # a grayscale source stays grayscale
        if graph.grayscale:
            rgb = CPPNRenderer(_cfg(), device="cpu").render_batch([twin])[0]
            assert torch.allclose(rgb[0], rgb[1]) and torch.allclose(rgb[1], rgb[2])
        sig = lambda g: sorted((c.in_id, c.out_id) for c in g.enabled_connections())
        assert sig(twin) != sig(other) or len(genome.hidden_ids()) <= 2


def _load_analysis_module():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "analyze_picbreeder_positive_control.py"
    spec = importlib.util.spec_from_file_location("analyze_picbreeder_positive_control", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_positive_control_statistics_on_hand_values() -> None:
    mod = _load_analysis_module()
    draws = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # M = 9
    low = mod.empirical_p(0.05, draws, lower_is_signature=True)
    assert low["percentile"] == 0.0
    assert low["p_two_sided"] == pytest.approx(2 * 1 / 10)  # no draw at or below the value
    assert low["p_signature"] == pytest.approx(1 / 10)
    mid = mod.empirical_p(0.5, draws, lower_is_signature=True)
    assert mid["percentile"] == pytest.approx(4.5 / 9)
    assert mid["p_two_sided"] == 1.0  # 2 * (1 + 5) / 10 capped at one
    assert mid["p_signature"] == pytest.approx(6 / 10)
    high = mod.empirical_p(0.95, draws, lower_is_signature=False)
    assert high["p_signature"] == pytest.approx(1 / 10)
    assert high["z"] == pytest.approx((0.95 - 0.5) / np.std(draws, ddof=1))

    # chi-square survival with 6 degrees of freedom at x = -2 * 3 * log(0.5)
    half = 3 * np.log(2.0)
    assert mod.fisher_combined([0.5, 0.5, 0.5]) == pytest.approx(np.exp(-half) * (1 + half + half**2 / 2))
    assert mod.fisher_combined([1.0, 1.0, 1.0]) == pytest.approx(1.0)
    stats = pytest.importorskip("scipy.stats")
    ps = [0.03, 0.4, 0.0164]
    assert mod.fisher_combined(ps) == pytest.approx(float(stats.chi2.sf(-2 * np.sum(np.log(ps)), 6)), rel=1e-10)

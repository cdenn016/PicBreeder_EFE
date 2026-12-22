"""Tests for the two opt-in arguments of ``matched_marginal_random_genome``: shuffled biases and edge swaps.

All genomes are hand-built and tiny. The digests in ``test_default_arguments_return_the_same_genomes``
were computed from the function before the arguments were added, because stored rewirings of Paper 1
depend on its random stream.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

import pytest

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.cppn.picbreeder_import import matched_marginal_random_genome

CFG = CPPNConfig()


def _genome(num_inputs: int, num_outputs: int, hidden: int, edges: list[tuple[int, int, float]]) -> Genome:
    """Inputs come first, then outputs, then hidden nodes; biases of hidden and output nodes are nonzero."""
    nodes = {i: NodeGene(id=i, kind=NodeKind.INPUT, activation_id=6) for i in range(num_inputs)}
    for o in range(num_inputs, num_inputs + num_outputs):
        nodes[o] = NodeGene(id=o, kind=NodeKind.OUTPUT, activation_id=6, bias=0.5 + o)
    for k in range(hidden):
        h = num_inputs + num_outputs + k
        nodes[h] = NodeGene(id=h, kind=NodeKind.HIDDEN, activation_id=k % 6, bias=0.1 * (k + 1))
    conns = {i: ConnGene(in_id=u, out_id=v, weight=w, enabled=True, innovation_id=i) for i, (u, v, w) in enumerate(edges)}
    return Genome(genome_id=0, nodes=nodes, connections=conns)


def _color() -> Genome:
    # 2 inputs (0, 1), 2 outputs (2, 3), 4 hidden (4 to 7), 11 connections
    return _genome(2, 2, 4, [(0, 4, 0.3), (1, 4, -0.7), (0, 5, 1.1), (4, 5, 0.9), (4, 6, -1.3), (1, 6, 0.2),
                             (5, 7, 2.0), (6, 7, -0.4), (7, 2, 0.8), (6, 3, 1.7), (1, 3, -0.1)])


def _gray() -> Genome:
    # output 2 is fed by a zero-weight link from an input only and has to keep it
    return _genome(2, 2, 3, [(0, 2, 0.0), (0, 4, 0.3), (1, 5, -0.7), (4, 5, 0.9), (4, 6, -1.3), (5, 6, 0.2),
                             (6, 3, 0.8), (1, 3, -0.1)])


def _digest(source: Genome, seed: int) -> str:
    rng = random.Random(seed)
    out: list[Any] = [matched_marginal_random_genome(source, CFG, rng, genome_id=k).to_dict() for k in range(3)]
    out.append(rng.random())  # the state after the calls counts too
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode("utf-8")).hexdigest()[:20]


GOLDEN: dict[tuple[str, int], str] = {
    ("color", 1): "e819a5b3d8b09790dc25",
    ("color", 7): "eaad963e11e986acb5c6",
    ("gray", 1): "c1cf199475c8cb045dee",
    ("gray", 7): "7b5b7880569668f4215c",
}


@pytest.mark.parametrize("name,seed", [("color", 1), ("color", 7), ("gray", 1), ("gray", 7)])
def test_default_arguments_return_the_same_genomes(name: str, seed: int) -> None:
    assert _digest({"color": _color, "gray": _gray}[name](), seed) == GOLDEN[(name, seed)]


def _edges(g: Genome) -> set[tuple[int, int]]:
    return {(c.in_id, c.out_id) for c in g.enabled_connections()}


def _degrees(g: Genome) -> dict[int, tuple[int, int]]:
    e = _edges(g)
    return {n: (sum(u == n for u, _ in e), sum(v == n for _, v in e)) for n in g.nodes}


def _on_path(g: Genome) -> set[int]:
    """Hidden nodes that an input reaches and that reach an output."""
    def reach(start: list[int], pairs: list[tuple[int, int]]) -> set[int]:
        seen, stack = set(start), list(start)
        while stack:
            n = stack.pop()
            new = [v for u, v in pairs if u == n and v not in seen]
            seen.update(new)
            stack.extend(new)
        return seen

    e = list(_edges(g))
    return reach(g.input_ids(), e) & reach(g.output_ids(), [(v, u) for u, v in e]) & set(g.hidden_ids())


def test_shuffled_biases_stay_among_hidden_nodes_and_outputs_keep_theirs() -> None:
    source = _color()
    drawn = [matched_marginal_random_genome(source, CFG, random.Random(s), shuffle_biases=True) for s in range(6)]
    for g in drawn:
        assert sorted(g.nodes[h].bias for h in g.hidden_ids()) == sorted(source.nodes[h].bias for h in source.hidden_ids())
        assert [g.nodes[o].bias for o in g.output_ids()] == [2.5, 3.5]
        assert all(g.nodes[i].bias == 0.0 for i in g.input_ids())
    assert len({tuple(g.nodes[h].bias for h in g.hidden_ids()) for g in drawn}) > 1
    # the wiring, weights and activations are those of the default call with the same random state
    plain = matched_marginal_random_genome(source, CFG, random.Random(3)).to_dict()
    assert drawn[3].to_dict()["connections"] == plain["connections"]


def _too_few_edges() -> Genome:
    # Two chains 0 -> 4 -> 2 and 1 -> 5 -> 3 and three hidden nodes without a connection:
    # covering five hidden nodes needs at least six connections and there are four.
    return _genome(2, 2, 5, [(0, 4, 0.3), (4, 2, -0.7), (1, 5, 1.1), (5, 3, 0.9)])


def test_fallback_is_opt_in_and_unused_when_the_path_cover_succeeds() -> None:
    with pytest.raises(ValueError, match="path coverage"):
        matched_marginal_random_genome(_too_few_edges(), CFG, random.Random(0))
    info: dict[str, Any] = {}
    g = matched_marginal_random_genome(_color(), CFG, random.Random(1), swap_fallback=True, info=info)
    assert info["from_fallback"] is False and info["swap_possible"] is None
    assert g.to_dict() == matched_marginal_random_genome(_color(), CFG, random.Random(1)).to_dict()


def test_fallback_preserves_degrees_acyclicity_and_paths() -> None:
    source = _too_few_edges()
    wirings = set()
    for seed in range(12):
        info: dict[str, Any] = {}
        g = matched_marginal_random_genome(source, CFG, random.Random(seed), swap_fallback=True, info=info)
        assert info["from_fallback"] and info["swap_possible"]
        assert info["attempted_swaps"] >= 10 * 4
        assert info["wiring_kept"] == (_edges(g) == _edges(source))
        assert _degrees(g) == _degrees(source)
        assert _on_path(source) <= _on_path(g)
        assert sorted(c.weight for c in g.enabled_connections()) == sorted(c.weight for c in source.enabled_connections())
        assert len(g.enabled_connections()) == len(_edges(g)) == 4  # no duplicate edge
        g.topological_depths()  # raises on a cycle
        wirings.add(frozenset(_edges(g)))
    assert len(wirings) > 1


def test_fallback_on_a_larger_graph_keeps_every_live_node_on_a_path() -> None:
    # ten hidden nodes, of which 4 to 9 are wired and 10 to 13 have no connection; node 9 is a dead end
    source = _genome(2, 2, 10, [(0, 4, 0.1), (1, 5, 0.2), (4, 6, 0.3), (5, 7, 0.4), (4, 7, 0.5), (6, 8, 0.6),
                                (7, 8, 0.7), (8, 2, 0.8), (7, 3, 0.9), (0, 9, 1.0)])
    assert 9 not in _on_path(source)
    changed = 0
    for seed in range(8):
        g = matched_marginal_random_genome(source, CFG, random.Random(seed), max_tries=5, swap_fallback=True)
        g.topological_depths()
        assert _degrees(g) == _degrees(source) and _on_path(source) <= _on_path(g)
        changed += _edges(g) != _edges(source)
    assert changed >= 6


def test_fallback_reports_a_wiring_that_no_swap_can_change() -> None:
    # a single chain 0 -> 2 -> 3 -> 1: every swap makes a self-loop or a cycle; 4 to 6 have no connection
    source = _genome(1, 1, 5, [(0, 2, 0.3), (2, 3, -0.7), (3, 1, 0.9)])
    info: dict[str, Any] = {}
    g = matched_marginal_random_genome(source, CFG, random.Random(0), swap_fallback=True, info=info)
    assert info["from_fallback"] and info["swap_possible"] is False and info["wiring_kept"]
    assert _edges(g) == _edges(source)

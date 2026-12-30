"""The rewiring that keeps every node's degree, on made-up genomes."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind, create_initial_genome
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.picbreeder_import import degree_preserving_rewiring

CFG = CPPNConfig(render_size=16, init_hidden_nodes=4, color_mode="hsv")


def _made_up(seed: int) -> Genome:
    tracker = InnovationTracker(initial_node_id=CFG.num_inputs + CFG.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(CFG, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=0.8, add_conn_rate=0.9)
    for _ in range(14):
        mutate_genome(genome, neat_cfg, CFG, tracker, rng)
    for i, node in enumerate(genome.nodes.values()):
        if node.kind != NodeKind.INPUT:
            node.bias = 0.01 * i
    return genome


def _degrees(genome: Genome) -> tuple[Counter, Counter]:
    conns = genome.enabled_connections()
    return Counter(c.in_id for c in conns), Counter(c.out_id for c in conns)


def _on_path(genome: Genome) -> set[int]:
    """Nodes that an input reaches and that reach an output."""
    forward, backward = set(genome.input_ids()), set(genome.output_ids())
    edges = [(c.in_id, c.out_id) for c in genome.enabled_connections()]
    for _ in genome.nodes:
        forward |= {v for u, v in edges if u in forward}
        backward |= {u for u, v in edges if v in backward}
    return forward & backward


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_every_degree_and_every_part_is_kept(seed: int) -> None:
    source = _made_up(seed)
    info: dict = {}
    graph = degree_preserving_rewiring(source, random.Random(seed), info=info)
    assert info["swap_possible"] and info["accepted_swaps"] > 0 and info["free_connections"] == len(source.enabled_connections())
    assert _degrees(graph) == _degrees(source)
    assert set(graph.nodes) == set(source.nodes)
    assert _on_path(source) <= _on_path(graph)
    graph.topological_depths()  # raises on a cycle
    for kind in (NodeKind.HIDDEN, NodeKind.OUTPUT):
        mine = [n for n in graph.nodes.values() if n.kind == kind]
        theirs = [n for n in source.nodes.values() if n.kind == kind]
        assert sorted((n.activation_id, n.bias) for n in mine) != []
        assert sorted(n.activation_id for n in mine) == sorted(n.activation_id for n in theirs)
        assert sorted(n.bias for n in mine) == sorted(n.bias for n in theirs)
    assert sorted(c.weight for c in graph.enabled_connections()) == sorted(c.weight for c in source.enabled_connections())


def test_the_same_random_state_gives_the_same_graph_and_the_source_is_left_alone() -> None:
    source = _made_up(3)
    before = source.to_dict()
    first = degree_preserving_rewiring(source, random.Random(5)).to_dict()
    assert degree_preserving_rewiring(source, random.Random(5)).to_dict() == first
    assert source.to_dict() == before


def test_a_chain_admits_no_swap() -> None:
    identity = 6
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity) for i in range(4)}
    nodes.update({i: NodeGene(i, NodeKind.OUTPUT, identity) for i in (4, 5, 6)})
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, 1)
    wiring = [(0, 7), (7, 4), (7, 5), (7, 6)]
    conns = {k: ConnGene(u, v, 0.5 + k, True, k) for k, (u, v) in enumerate(wiring)}
    info: dict = {}
    degree_preserving_rewiring(Genome(genome_id=0, nodes=nodes, connections=conns), random.Random(0), info=info)
    assert not info["swap_possible"] and info["accepted_swaps"] == 0


def test_the_zero_links_of_an_unused_output_stay_where_they_are() -> None:
    identity, sine = 6, 1
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity) for i in range(4)}
    nodes.update({i: NodeGene(i, NodeKind.OUTPUT, identity) for i in (4, 5, 6)})
    nodes.update({i: NodeGene(i, NodeKind.HIDDEN, sine) for i in (7, 8)})
    wiring = [(0, 7, 1.0), (1, 8, 2.0), (7, 4, 3.0), (8, 4, 4.0), (0, 5, 0.0), (1, 6, 0.0)]
    conns = {k: ConnGene(u, v, w, True, k) for k, (u, v, w) in enumerate(wiring)}
    source = Genome(genome_id=0, nodes=nodes, connections=conns)
    info: dict = {}
    graph = degree_preserving_rewiring(source, random.Random(1), info=info)
    edges = {(c.in_id, c.out_id, c.weight) for c in graph.enabled_connections()}
    assert {(0, 5, 0.0), (1, 6, 0.0)} <= edges and info["free_connections"] == 4
    assert _degrees(graph) == _degrees(source)

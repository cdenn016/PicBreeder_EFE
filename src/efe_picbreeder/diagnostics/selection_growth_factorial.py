r"""Pieces of the selection-versus-growth factorial (``docs/prereg-selection-vs-growth-factorial_2026-12-15.md``).

Three process levels (random construction, mutation without selection, mutation with selection) are
crossed with two growth levels (incremental NEAT, fixed topology) at a matched network size
$(N, E)$: $N$ hidden nodes and $E$ enabled connections. This module provides

- :func:`random_sparse_dag`: the random-construction generator, a feedforward DAG with exactly $N$
  hidden nodes and $E$ enabled connections in which every hidden node lies on an input-to-output path;
- :func:`fixed_topology_neat`: a NEAT configuration whose structural operators are switched off, so
  only weights, biases and activations evolve;
- :func:`population_from_base`: a generation-0 population that shares one topology (identical node
  ids and innovation numbers, so gene-aligned crossover cannot change it) with redrawn parameters;
- :func:`topology_signature`: the structure of a genome, for invariance checks;
- :func:`fixed_goal_prompt`: the per-seed concept prompt of the fixed-goal cells, drawn before a run.
"""

from __future__ import annotations

import copy
import random
import warnings
from typing import Sequence

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID, get_activation_ids

FIXED_GOAL_PROMPT_SALT = 7_331


def matched_num_conns(num_hidden: int, num_conns: int, num_outputs: int) -> int:
    r"""``num_conns``, raised with a warning to the count $2N + O - 1$ that :func:`random_sparse_dag` asks for.

    A random graph matched to a genome with very few links then has more links than the genome. A graph with fewer
    would be possible down to $N + O$ links, but the path construction does not guarantee one.
    """
    least = 2 * int(num_hidden) + int(num_outputs) - 1
    if num_conns < least:
        warnings.warn(f"random graph matched to {num_hidden} hidden nodes gets {least} links, not the genome's {num_conns}",
                      RuntimeWarning, stacklevel=2)
    return max(int(num_conns), least)


def random_sparse_dag(
    cppn_cfg: CPPNConfig,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    num_hidden: int,
    num_conns: int,
) -> Genome:
    r"""Random feedforward CPPN with ``num_hidden`` hidden nodes and ``num_conns`` enabled connections.

    Hidden nodes get a random topological order $h_1, \dots, h_N$. Each $h_i$ receives one edge from
    an input or an earlier hidden node and sends one edge to an output or a later hidden node, so by
    induction every hidden node is reachable from an input and reaches an output. Each output without
    an incoming edge then receives one. The remaining edges are drawn uniformly from the unused
    order-respecting pairs (source not an output, target not an input). Activations are drawn from
    ``cppn_cfg.activations``; weights and biases from NEAT's initializer
    ($\mathcal{N}(0, \sigma_w^2)$, $\mathcal{N}(0, \sigma_b^2)$).
    """
    n_in, n_out = int(cppn_cfg.num_inputs), int(cppn_cfg.num_outputs)
    num_hidden, num_conns = int(num_hidden), int(num_conns)
    if num_hidden < 1:
        raise ValueError("num_hidden must be at least 1")
    min_conns = 2 * num_hidden + n_out - 1  # worst case: only one output is fed by a hidden node
    max_conns = n_in * num_hidden + num_hidden * (num_hidden - 1) // 2 + num_hidden * n_out + n_in * n_out
    if not min_conns <= num_conns <= max_conns:
        raise ValueError(f"num_conns={num_conns} outside the feasible range [{min_conns}, {max_conns}]")

    act_ids = get_activation_ids(cppn_cfg.activations)
    identity_id = ACTIVATION_NAME_TO_ID["identity"]
    inputs = list(range(n_in))
    outputs = list(range(n_in, n_in + n_out))
    first_hidden = n_in + n_out
    hidden = list(range(first_hidden, first_hidden + num_hidden))
    if tracker._next_node_id < first_hidden + num_hidden:
        tracker._next_node_id = first_hidden + num_hidden

    nodes: dict[int, NodeGene] = {i: NodeGene(id=i, kind=NodeKind.INPUT, activation_id=identity_id) for i in inputs}
    for o in outputs:
        nodes[o] = NodeGene(id=o, kind=NodeKind.OUTPUT, activation_id=rng.choice(act_ids),
                            bias=rng.gauss(0.0, cppn_cfg.init_bias_std))
    for h in hidden:
        nodes[h] = NodeGene(id=h, kind=NodeKind.HIDDEN, activation_id=rng.choice(act_ids),
                            bias=rng.gauss(0.0, cppn_cfg.init_bias_std))

    order = list(hidden)
    rng.shuffle(order)
    rank = {h: i for i, h in enumerate(order)}
    edges: set[tuple[int, int]] = set()
    for i, h in enumerate(order):
        edges.add((rng.choice(inputs + order[:i]), h))
    for i, h in enumerate(order):
        edges.add((h, rng.choice(outputs + order[i + 1 :])))
    for o in outputs:
        if not any(v == o for _, v in edges):
            edges.add((rng.choice(inputs + order), o))

    def _allowed(u: int, v: int) -> bool:
        if u in outputs or v in inputs or u == v:
            return False
        if u in rank and v in rank:
            return rank[u] < rank[v]
        return True

    candidates = [(u, v) for u in inputs + order for v in order + outputs if _allowed(u, v) and (u, v) not in edges]
    rng.shuffle(candidates)
    need = num_conns - len(edges)
    if need < 0:
        raise ValueError(f"path coverage needs {len(edges)} edges, more than num_conns={num_conns}")
    edges.update(candidates[:need])

    connections: dict[int, ConnGene] = {}
    for u, v in sorted(edges):
        innov = tracker.get_conn_innovation(u, v)
        connections[innov] = ConnGene(in_id=u, out_id=v, weight=rng.gauss(0.0, cppn_cfg.init_weight_std),
                                      enabled=True, innovation_id=innov)
    return Genome(genome_id=tracker.next_genome_id(), nodes=nodes, connections=connections)


def fixed_topology_neat(neat_cfg: NEATConfig) -> NEATConfig:
    """Copy of ``neat_cfg`` with add-node, add-connection and toggle-connection rates set to zero."""
    out = copy.deepcopy(neat_cfg)
    out.add_node_rate = 0.0
    out.add_conn_rate = 0.0
    out.toggle_conn_rate = 0.0
    return out


def population_from_base(
    base: Genome,
    pop_size: int,
    cppn_cfg: CPPNConfig,
    tracker: InnovationTracker,
    rng: random.Random,
) -> list[Genome]:
    """``pop_size`` genomes with ``base``'s topology and freshly drawn activations, biases and weights."""
    act_ids = get_activation_ids(cppn_cfg.activations)
    pop: list[Genome] = []
    for _ in range(int(pop_size)):
        g = base.clone(new_genome_id=tracker.next_genome_id(), parent_ids=())
        for n in g.nodes.values():
            if n.kind == NodeKind.INPUT:
                continue
            n.activation_id = rng.choice(act_ids)
            n.bias = rng.gauss(0.0, cppn_cfg.init_bias_std)
        for c in g.connections.values():
            c.weight = rng.gauss(0.0, cppn_cfg.init_weight_std)
        pop.append(g)
    return pop


def topology_signature(genome: Genome) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Hidden node ids and enabled edges, both sorted: equal signatures mean equal structure."""
    return (
        tuple(sorted(genome.hidden_ids())),
        tuple(sorted((c.in_id, c.out_id) for c in genome.enabled_connections())),
    )


def fixed_goal_prompt(seed: int, prompts: Sequence[str]) -> str:
    """The fixed-goal concept prompt of ``seed``, drawn with a fixed RNG before any run."""
    return random.Random(int(seed) * 1_000_003 + FIXED_GOAL_PROMPT_SALT).choice(list(prompts))

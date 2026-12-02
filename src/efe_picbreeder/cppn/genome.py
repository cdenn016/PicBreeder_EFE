"""NEAT Genome, NodeGene, ConnGene, and InnovationTracker with strict feedforward DAG invariant."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID, get_activation_ids


class NodeKind(IntEnum):
    """Role of a node in a feedforward CPPN."""

    INPUT = 0
    HIDDEN = 1
    OUTPUT = 2


@dataclass
class NodeGene:
    """Single node gene in a CPPN-NEAT genome."""

    id: int
    kind: NodeKind
    activation_id: int
    bias: float = 0.0

    def clone(self) -> NodeGene:
        return NodeGene(
            id=self.id,
            kind=self.kind,
            activation_id=self.activation_id,
            bias=self.bias,
        )


@dataclass
class ConnGene:
    """Single directed connection gene in a CPPN-NEAT genome."""

    in_id: int
    out_id: int
    weight: float
    enabled: bool
    innovation_id: int

    def clone(self) -> ConnGene:
        return ConnGene(
            in_id=self.in_id,
            out_id=self.out_id,
            weight=self.weight,
            enabled=self.enabled,
            innovation_id=self.innovation_id,
        )


class InnovationTracker:
    """Global NEAT historical-marking tracker for connections, split nodes, and genome IDs."""

    def __init__(self, initial_node_id: int = 7) -> None:
        self._next_innovation: int = 0
        self._next_node_id: int = initial_node_id
        self._next_genome_id: int = 0
        # Per-generation caches so identical structural mutations share innovation IDs
        self._gen_conn_innovs: dict[tuple[int, int], int] = {}
        self._gen_split_innovs: dict[int, tuple[int, int, int]] = {}

    def reset_generation(self) -> None:
        """Clear per-generation innovation deduplication tables."""
        self._gen_conn_innovs.clear()
        self._gen_split_innovs.clear()

    def next_genome_id(self) -> int:
        gid = self._next_genome_id
        self._next_genome_id += 1
        return gid

    def get_conn_innovation(self, in_id: int, out_id: int) -> int:
        """Return innovation ID for directed edge (in_id -> out_id), deduplicated within a generation."""
        key = (in_id, out_id)
        if key not in self._gen_conn_innovs:
            self._gen_conn_innovs[key] = self._next_innovation
            self._next_innovation += 1
        return self._gen_conn_innovs[key]

    def get_split_innovation(self, conn_innov: int) -> tuple[int, int, int]:
        """Return (new_node_id, innov_in, innov_out) for splitting an existing connection."""
        if conn_innov not in self._gen_split_innovs:
            new_node_id = self._next_node_id
            self._next_node_id += 1
            innov_in = self._next_innovation
            self._next_innovation += 1
            innov_out = self._next_innovation
            self._next_innovation += 1
            self._gen_split_innovs[conn_innov] = (new_node_id, innov_in, innov_out)
        return self._gen_split_innovs[conn_innov]

    def state_dict(self) -> dict[str, Any]:
        return {
            "next_innovation": self._next_innovation,
            "next_node_id": self._next_node_id,
            "next_genome_id": self._next_genome_id,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._next_innovation = int(state["next_innovation"])
        self._next_node_id = int(state["next_node_id"])
        self._next_genome_id = int(state["next_genome_id"])
        self.reset_generation()


@dataclass
class Genome:
    """Feedforward CPPN-NEAT genome."""

    genome_id: int
    nodes: dict[int, NodeGene]
    connections: dict[int, ConnGene]  # keyed by innovation_id
    parent_ids: tuple[int, ...] = field(default_factory=tuple)
    species_id: int = -1

    def clone(self, new_genome_id: int | None = None, parent_ids: tuple[int, ...] | None = None) -> Genome:
        return Genome(
            genome_id=self.genome_id if new_genome_id is None else new_genome_id,
            nodes={nid: n.clone() for nid, n in self.nodes.items()},
            connections={cid: c.clone() for cid, c in self.connections.items()},
            parent_ids=self.parent_ids if parent_ids is None else parent_ids,
            species_id=self.species_id,
        )

    def input_ids(self) -> list[int]:
        return sorted(nid for nid, n in self.nodes.items() if n.kind == NodeKind.INPUT)

    def output_ids(self) -> list[int]:
        return sorted(nid for nid, n in self.nodes.items() if n.kind == NodeKind.OUTPUT)

    def hidden_ids(self) -> list[int]:
        return sorted(nid for nid, n in self.nodes.items() if n.kind == NodeKind.HIDDEN)

    def enabled_connections(self) -> list[ConnGene]:
        return [c for c in self.connections.values() if c.enabled]

    def has_connection(self, in_id: int, out_id: int) -> bool:
        return any(c.in_id == in_id and c.out_id == out_id for c in self.connections.values())

    def creates_cycle(self, in_id: int, out_id: int) -> bool:
        """Return True if adding edge (in_id -> out_id) creates a directed cycle.

        Checks reachability over ALL stored connections (enabled and disabled) so that
        later re-enabling a disabled connection can never violate the DAG invariant.
        """
        if in_id == out_id:
            return True
        adj: dict[int, list[int]] = {}
        for c in self.connections.values():
            adj.setdefault(c.in_id, []).append(c.out_id)
        visited: set[int] = {out_id}
        queue: deque[int] = deque([out_id])
        while queue:
            curr = queue.popleft()
            for nxt in adj.get(curr, ()):
                if nxt == in_id:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def topological_depths(self) -> dict[int, int]:
        """Compute topological depth for every node over enabled connections.

        Input nodes have depth 0. Every non-input node has depth:
            depth[u] = max(1, 1 + max_{v -> u, enabled} depth[v])
        Ensures non-input nodes with no enabled incoming edges still evaluate their bias at depth 1.
        """
        depths: dict[int, int] = {}
        in_edges: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        out_edges: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        in_degree: dict[int, int] = {nid: 0 for nid in self.nodes}

        for c in self.connections.values():
            if c.enabled and c.in_id in self.nodes and c.out_id in self.nodes:
                in_edges[c.out_id].append(c.in_id)
                out_edges[c.in_id].append(c.out_id)
                in_degree[c.out_id] += 1

        # Kahn's topological sort
        queue: deque[int] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        order: list[int] = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in out_edges[u]:
                in_degree[v] -= 1
                if in_degree[v] == 0:
                    queue.append(v)

        if len(order) != len(self.nodes):
            raise RuntimeError(f"Cycle detected in genome {self.genome_id}!")

        for u in order:
            node = self.nodes[u]
            if node.kind == NodeKind.INPUT:
                depths[u] = 0
            else:
                preds = in_edges[u]
                depths[u] = 1 if not preds else 1 + max(depths[p] for p in preds)
        return depths

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_enabled_conns(self) -> int:
        return sum(1 for c in self.connections.values() if c.enabled)

    @property
    def max_depth(self) -> int:
        return max(self.topological_depths().values(), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "parent_ids": list(self.parent_ids),
            "species_id": self.species_id,
            "nodes": [
                {
                    "id": n.id,
                    "kind": int(n.kind),
                    "activation_id": n.activation_id,
                    "bias": n.bias,
                }
                for n in self.nodes.values()
            ],
            "connections": [
                {
                    "in_id": c.in_id,
                    "out_id": c.out_id,
                    "weight": c.weight,
                    "enabled": c.enabled,
                    "innovation_id": c.innovation_id,
                }
                for c in self.connections.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Genome:
        nodes = {
            int(n["id"]): NodeGene(
                id=int(n["id"]),
                kind=NodeKind(int(n["kind"])),
                activation_id=int(n["activation_id"]),
                bias=float(n["bias"]),
            )
            for n in data["nodes"]
        }
        connections = {
            int(c["innovation_id"]): ConnGene(
                in_id=int(c["in_id"]),
                out_id=int(c["out_id"]),
                weight=float(c["weight"]),
                enabled=bool(c["enabled"]),
                innovation_id=int(c["innovation_id"]),
            )
            for c in data["connections"]
        }
        return cls(
            genome_id=int(data["genome_id"]),
            nodes=nodes,
            connections=connections,
            parent_ids=tuple(int(p) for p in data.get("parent_ids", ())),
            species_id=int(data.get("species_id", -1)),
        )


def create_initial_genome(
    cppn_cfg: CPPNConfig,
    tracker: InnovationTracker,
    rng: random.Random,
) -> Genome:
    """Create a minimal feedforward CPPN genome with (x, y, d, b) -> [hidden] -> (c1, c2, c3)."""
    valid_act_ids = get_activation_ids(cppn_cfg.activations)
    identity_id = ACTIVATION_NAME_TO_ID["identity"]

    nodes: dict[int, NodeGene] = {}
    input_ids = list(range(cppn_cfg.num_inputs))
    output_start = cppn_cfg.num_inputs
    output_ids = list(range(output_start, output_start + cppn_cfg.num_outputs))

    for nid in input_ids:
        nodes[nid] = NodeGene(id=nid, kind=NodeKind.INPUT, activation_id=identity_id, bias=0.0)

    for nid in output_ids:
        nodes[nid] = NodeGene(
            id=nid,
            kind=NodeKind.OUTPUT,
            activation_id=rng.choice(valid_act_ids),
            bias=rng.gauss(0.0, cppn_cfg.init_bias_std),
        )

    hidden_start = output_start + cppn_cfg.num_outputs
    hidden_ids = list(range(hidden_start, hidden_start + cppn_cfg.init_hidden_nodes))
    # Keep tracker's next_node_id ahead of initial hidden nodes
    if tracker._next_node_id <= hidden_start + cppn_cfg.init_hidden_nodes - 1:
        tracker._next_node_id = hidden_start + cppn_cfg.init_hidden_nodes

    for nid in hidden_ids:
        nodes[nid] = NodeGene(
            id=nid,
            kind=NodeKind.HIDDEN,
            activation_id=rng.choice(valid_act_ids),
            bias=rng.gauss(0.0, cppn_cfg.init_bias_std),
        )

    connections: dict[int, ConnGene] = {}

    def _add_conn(u: int, v: int) -> None:
        innov = tracker.get_conn_innovation(u, v)
        connections[innov] = ConnGene(
            in_id=u,
            out_id=v,
            weight=rng.gauss(0.0, cppn_cfg.init_weight_std),
            enabled=True,
            innovation_id=innov,
        )

    if hidden_ids:
        for u in input_ids:
            for h in hidden_ids:
                _add_conn(u, h)
        for h in hidden_ids:
            for v in output_ids:
                _add_conn(h, v)
    else:
        for u in input_ids:
            for v in output_ids:
                _add_conn(u, v)

    return Genome(
        genome_id=tracker.next_genome_id(),
        nodes=nodes,
        connections=connections,
        parent_ids=(),
    )

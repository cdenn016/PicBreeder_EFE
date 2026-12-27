"""Typed Compositional Concept-DAG Genome, NEAT Operators, Speciator & Surgical Edit.

Implements the Track-2 Compositional Concept-DAG substrate specified in
``00_MASTER_RESEARCH_PLAN.md`` (§2.3, §4.2, §5.1–5.3) and
``05_substrates_and_cpu_feasibility.md`` (§2.3):

- Strict post-Wave-2 NEAT DAG invariants:
  * Acyclic across ALL stored edges (enabled + disabled) via ``creates_cycle``;
  * Zero duplicate ``(in_id, out_id)`` edges across ALL stored edges;
  * Zero ``ROOT -> *`` outgoing edges and zero ``* -> LEAF_*`` incoming edges;
  * Bounded graph size (default ``max_nodes=24``, ``max_depth=6``).
- Phenotype-preserving incremental complexification:
  * ``mutate_split_edge`` (true NEAT ``add_node`` analog inserting a neutral/low-salience
    ``MOD_OP`` or elaborating ``REL_OP``);
  * ``mutate_add_branch`` (typed modifier, clause, or DAG-sharing reuse branch);
  * ``mutate_swap_primitive`` & ``mutate_salience``;
  * ``mutate_insert_macro`` (inserting ``Stitch``-extracted ``MACRO_CALL`` subgraphs);
  * ``mutate_toggle_or_prune`` (controlled structural simplification);
  * ``crossover`` (innovation-aligned DAG-preserving NEAT crossover);
  * ``structural_distance`` & dynamic-threshold ``ConceptSpeciator`` (``Speciator``);
  * ``localized_subdag_edit`` (surgical single-node edit for Phase 5 continual-edit tests).
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from llm_efe_picbreeder.substrates.track2_concept_dag.lexicon import (
    AtomicLexicon,
    LexiconSlot,
)

if TYPE_CHECKING:
    from llm_efe_picbreeder.substrates.track2_concept_dag.stitch_macros import MacroLibrary

ROOT_NODE_ID: int = 0
IDENTITY_SYMBOL_ID: str = "op:identity"


class ConceptNodeKind(str, Enum):
    """Typed node kinds in a Track-2 Compositional Concept-DAG."""

    LEAF_ENTITY = "LEAF_ENTITY"
    LEAF_PROP = "LEAF_PROP"
    MOD_OP = "MOD_OP"
    REL_OP = "REL_OP"
    CLAUSE_JOIN = "CLAUSE_JOIN"
    MACRO_CALL = "MACRO_CALL"
    ROOT = "ROOT"


LEAF_KINDS: frozenset[ConceptNodeKind] = frozenset(
    {ConceptNodeKind.LEAF_ENTITY, ConceptNodeKind.LEAF_PROP}
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass
class ConceptNode:
    """Single typed node in a ``ConceptDAG``."""

    node_id: int
    kind: ConceptNodeKind
    symbol_id: str | None = None
    macro_id: str | None = None
    modifier_weight: float = 1.0

    def clone(self) -> ConceptNode:
        return ConceptNode(
            node_id=int(self.node_id),
            kind=self.kind,
            symbol_id=self.symbol_id,
            macro_id=self.macro_id,
            modifier_weight=float(self.modifier_weight),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "kind": self.kind.value,
            "symbol_id": self.symbol_id,
            "macro_id": self.macro_id,
            "modifier_weight": float(self.modifier_weight),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConceptNode:
        return cls(
            node_id=int(data["node_id"]),
            kind=ConceptNodeKind(str(data["kind"])),
            symbol_id=None if data.get("symbol_id") is None else str(data["symbol_id"]),
            macro_id=None if data.get("macro_id") is None else str(data["macro_id"]),
            modifier_weight=float(data.get("modifier_weight", 1.0)),
        )


@dataclass
class ConceptEdge:
    """Single typed directed edge (bottom-up toward ``ROOT``) in a ``ConceptDAG``."""

    in_id: int
    out_id: int
    role: str
    innovation: int
    enabled: bool = True

    def clone(self) -> ConceptEdge:
        return ConceptEdge(
            in_id=int(self.in_id),
            out_id=int(self.out_id),
            role=str(self.role),
            innovation=int(self.innovation),
            enabled=bool(self.enabled),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_id": int(self.in_id),
            "out_id": int(self.out_id),
            "role": str(self.role),
            "innovation": int(self.innovation),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConceptEdge:
        return cls(
            in_id=int(data["in_id"]),
            out_id=int(data["out_id"]),
            role=str(data["role"]),
            innovation=int(data["innovation"]),
            enabled=bool(data.get("enabled", True)),
        )


class ConceptInnovationTracker:
    """NEAT historical-marking tracker for Concept-DAG edges, splits, nodes, and genome IDs."""

    def __init__(self, initial_node_id: int = 1) -> None:
        if initial_node_id <= ROOT_NODE_ID:
            raise ValueError(f"initial_node_id must be > ROOT_NODE_ID ({ROOT_NODE_ID}).")
        self._next_innovation: int = 0
        self._next_node_id: int = int(initial_node_id)
        self._next_genome_id: int = 0
        self._gen_edge_innovs: dict[tuple[int, int, str], int] = {}
        self._gen_split_innovs: dict[int, tuple[int, int, int]] = {}

    def reset_generation(self) -> None:
        """Clear per-generation structural innovation deduplication caches."""
        self._gen_edge_innovs.clear()
        self._gen_split_innovs.clear()

    def next_genome_id(self) -> int:
        gid = self._next_genome_id
        self._next_genome_id += 1
        return gid

    def next_node_id(self) -> int:
        nid = self._next_node_id
        self._next_node_id += 1
        return nid

    def get_edge_innovation(self, in_id: int, out_id: int, role: str = "") -> int:
        """Return innovation ID for directed edge ``(in_id -> out_id, role)``."""
        key = (int(in_id), int(out_id), str(role))
        if key not in self._gen_edge_innovs:
            self._gen_edge_innovs[key] = self._next_innovation
            self._next_innovation += 1
        return self._gen_edge_innovs[key]

    def get_split_innovation(self, edge_innovation: int) -> tuple[int, int, int]:
        """Return ``(new_node_id, innov_in, innov_out)`` for splitting an existing edge."""
        ei = int(edge_innovation)
        if ei not in self._gen_split_innovs:
            new_node_id = self._next_node_id
            self._next_node_id += 1
            innov_in = self._next_innovation
            self._next_innovation += 1
            innov_out = self._next_innovation
            self._next_innovation += 1
            self._gen_split_innovs[ei] = (new_node_id, innov_in, innov_out)
        return self._gen_split_innovs[ei]

    def state_dict(self) -> dict[str, Any]:
        return {
            "next_innovation": int(self._next_innovation),
            "next_node_id": int(self._next_node_id),
            "next_genome_id": int(self._next_genome_id),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._next_innovation = int(state["next_innovation"])
        self._next_node_id = int(state["next_node_id"])
        self._next_genome_id = int(state["next_genome_id"])
        self.reset_generation()


@dataclass
class ConceptDAG:
    """Typed Compositional Concept-DAG genome with strict feedforward DAG invariants."""

    genome_id: int
    nodes: dict[int, ConceptNode]
    edges: dict[int, ConceptEdge]  # keyed by edge.innovation
    parents: tuple[int, ...] = field(default_factory=tuple)
    generation: int = 0
    ancestry_tags: set[str] = field(default_factory=set)
    is_burst_refined: bool = False
    species_id: int = -1

    def __post_init__(self) -> None:
        if not isinstance(self.ancestry_tags, set):
            self.ancestry_tags = {str(t) for t in self.ancestry_tags}
        if not isinstance(self.parents, tuple):
            self.parents = tuple(int(p) for p in self.parents)

    @property
    def root_id(self) -> int:
        if ROOT_NODE_ID in self.nodes and self.nodes[ROOT_NODE_ID].kind == ConceptNodeKind.ROOT:
            return ROOT_NODE_ID
        for nid, node in self.nodes.items():
            if node.kind == ConceptNodeKind.ROOT:
                return nid
        raise ValueError(f"ConceptDAG {self.genome_id} has no ROOT node.")

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_enabled_edges(self) -> int:
        return sum(1 for e in self.edges.values() if e.enabled)

    def clone(
        self,
        *,
        new_genome_id: int | None = None,
        parents: tuple[int, ...] | None = None,
        generation: int | None = None,
        is_burst_refined: bool | None = None,
    ) -> ConceptDAG:
        return ConceptDAG(
            genome_id=self.genome_id if new_genome_id is None else int(new_genome_id),
            nodes={nid: n.clone() for nid, n in self.nodes.items()},
            edges={eid: e.clone() for eid, e in self.edges.items()},
            parents=self.parents if parents is None else tuple(int(p) for p in parents),
            generation=self.generation if generation is None else int(generation),
            ancestry_tags=set(self.ancestry_tags),
            is_burst_refined=(
                self.is_burst_refined
                if is_burst_refined is None
                else bool(is_burst_refined)
            ),
            species_id=self.species_id,
        )

    def enabled_edges(self) -> list[ConceptEdge]:
        return [e for e in self.edges.values() if e.enabled]

    def has_edge(self, in_id: int, out_id: int) -> bool:
        """Return True if ANY edge (enabled or disabled) connects ``in_id -> out_id``."""
        for e in self.edges.values():
            if e.in_id == in_id and e.out_id == out_id:
                return True
        return False

    def incoming_edges(self, node_id: int, *, enabled_only: bool = True) -> list[ConceptEdge]:
        edges = [
            e
            for e in self.edges.values()
            if e.out_id == node_id and (not enabled_only or e.enabled)
        ]
        edges.sort(key=lambda e: (e.role, e.innovation, e.in_id))
        return edges

    def outgoing_edges(self, node_id: int, *, enabled_only: bool = True) -> list[ConceptEdge]:
        edges = [
            e
            for e in self.edges.values()
            if e.in_id == node_id and (not enabled_only or e.enabled)
        ]
        edges.sort(key=lambda e: (e.role, e.innovation, e.out_id))
        return edges

    def creates_cycle(self, in_id: int, out_id: int) -> bool:
        """Return True if adding edge ``(in_id -> out_id)`` creates a directed cycle.

        Checks reachability across ALL stored edges (enabled + disabled) so re-enabling
        a disabled edge can never introduce a cycle.
        """
        if in_id == out_id:
            return True
        adj: dict[int, list[int]] = {}
        for e in self.edges.values():
            adj.setdefault(e.in_id, []).append(e.out_id)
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

    def topological_order(self, *, enabled_only: bool = True) -> list[int]:
        """Deterministic Kahn's topological sort over nodes (leaves first, ROOT last)."""
        in_deg: dict[int, int] = {nid: 0 for nid in self.nodes}
        out_adj: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges.values():
            if enabled_only and not e.enabled:
                continue
            if e.in_id in self.nodes and e.out_id in self.nodes:
                out_adj[e.in_id].append(e.out_id)
                in_deg[e.out_id] += 1

        ready = sorted(nid for nid, deg in in_deg.items() if deg == 0)
        order: list[int] = []
        while ready:
            u = ready.pop(0)
            order.append(u)
            for v in sorted(out_adj[u]):
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    # Insert keeping sorted order for determinism
                    ready.append(v)
                    ready.sort()

        if len(order) != len(self.nodes):
            raise RuntimeError(f"Directed cycle detected in ConceptDAG {self.genome_id}!")
        return order

    def topological_depths(self, *, enabled_only: bool = True) -> dict[int, int]:
        """Compute topological depth of every node (sources at depth 0)."""
        order = self.topological_order(enabled_only=enabled_only)
        preds: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges.values():
            if enabled_only and not e.enabled:
                continue
            if e.in_id in self.nodes and e.out_id in self.nodes:
                preds[e.out_id].append(e.in_id)
        depths: dict[int, int] = {}
        for u in order:
            p = preds[u]
            depths[u] = 0 if not p else 1 + max(depths[x] for x in p)
        return depths

    @property
    def max_depth(self) -> int:
        """Maximum directed path length over enabled edges."""
        return max(self.topological_depths(enabled_only=True).values(), default=0)

    def all_edges_depth(self) -> int:
        """Maximum directed path length over ALL stored edges (enabled + disabled)."""
        return max(self.topological_depths(enabled_only=False).values(), default=0)

    def would_exceed_depth(
        self,
        extra_edges: Sequence[tuple[int, int]],
        max_depth: int,
        *,
        extra_node_ids: Iterable[int] = (),
        ignore_edge_innovations: set[int] | None = None,
    ) -> bool:
        """Return True if adding ``extra_edges`` would exceed ``max_depth`` (or form a cycle)."""
        node_ids = set(self.nodes.keys()) | set(extra_node_ids)
        in_deg: dict[int, int] = {nid: 0 for nid in node_ids}
        out_adj: dict[int, list[int]] = {nid: [] for nid in node_ids}
        preds: dict[int, list[int]] = {nid: [] for nid in node_ids}

        ignore = ignore_edge_innovations or set()
        for innov, e in self.edges.items():
            if innov in ignore:
                continue
            if e.in_id in node_ids and e.out_id in node_ids:
                out_adj[e.in_id].append(e.out_id)
                preds[e.out_id].append(e.in_id)
                in_deg[e.out_id] += 1

        for u, v in extra_edges:
            if u not in node_ids or v not in node_ids:
                return True
            out_adj[u].append(v)
            preds[v].append(u)
            in_deg[v] += 1

        queue: deque[int] = deque(nid for nid, deg in in_deg.items() if deg == 0)
        depths: dict[int, int] = {}
        visited = 0
        while queue:
            u = queue.popleft()
            visited += 1
            p = preds[u]
            d = 0 if not p else 1 + max(depths[x] for x in p)
            if d > max_depth:
                return True
            depths[u] = d
            for v in out_adj[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)

        return visited != len(node_ids)

    def active_node_ids(self) -> set[int]:
        """Return all node IDs backward-reachable from ``ROOT`` via enabled edges."""
        rid = self.root_id
        in_adj: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges.values():
            if e.enabled and e.in_id in self.nodes and e.out_id in self.nodes:
                in_adj[e.out_id].append(e.in_id)

        active: set[int] = {rid}
        queue: deque[int] = deque([rid])
        while queue:
            curr = queue.popleft()
            for pred in in_adj.get(curr, ()):
                if pred not in active:
                    active.add(pred)
                    queue.append(pred)
        return active

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": int(self.genome_id),
            "parents": [int(p) for p in self.parents],
            "generation": int(self.generation),
            "ancestry_tags": sorted(str(t) for t in self.ancestry_tags),
            "is_burst_refined": bool(self.is_burst_refined),
            "species_id": int(self.species_id),
            "nodes": [
                self.nodes[nid].to_dict() for nid in sorted(self.nodes.keys())
            ],
            "edges": [
                self.edges[eid].to_dict() for eid in sorted(self.edges.keys())
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConceptDAG:
        nodes = {
            int(nd["node_id"]): ConceptNode.from_dict(nd)
            for nd in data.get("nodes", ())
        }
        edges = {
            int(ed["innovation"]): ConceptEdge.from_dict(ed)
            for ed in data.get("edges", ())
        }
        return cls(
            genome_id=int(data["genome_id"]),
            nodes=nodes,
            edges=edges,
            parents=tuple(int(p) for p in data.get("parents", ())),
            generation=int(data.get("generation", 0)),
            ancestry_tags={str(t) for t in data.get("ancestry_tags", ())},
            is_burst_refined=bool(data.get("is_burst_refined", False)),
            species_id=int(data.get("species_id", -1)),
        )


def _head_edges(dag: ConceptDAG, node_id: int) -> list[ConceptEdge] | None:
    """Enabled inputs that can give an operator its head noun or subject; ``None`` for nodes that need neither.

    Without such an input the realizer prints a noun that is not in the genome.
    """
    kind = dag.nodes[node_id].kind
    inc = dag.incoming_edges(node_id, enabled_only=True)
    if kind == ConceptNodeKind.MOD_OP:
        return [e for e in inc if e.role != "modifier"]
    if kind == ConceptNodeKind.REL_OP:
        return [e for e in inc if e.role != "object"]
    return None


def _headless_operators(dag: ConceptDAG) -> list[int]:
    """Operators whose head noun or subject is missing; inactive ones count, since a later mutation can activate them."""
    return [nid for nid in sorted(dag.nodes) if _head_edges(dag, nid) == []]


def validate_dag_invariants(
    dag: ConceptDAG,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
    check_all_edges_depth: bool = True,
    macro_library: MacroLibrary | None = None,
    require_heads: bool = True,
) -> None:
    """Assert all strict Track-2 Concept-DAG structural invariants.

    ``require_heads=False`` admits operators without a head noun or subject, which ``legacy_operators`` leave behind.
    """
    if len(dag.nodes) > max_nodes:
        raise AssertionError(
            f"ConceptDAG {dag.genome_id} has {len(dag.nodes)} nodes > max_nodes={max_nodes}."
        )

    roots = [nid for nid, n in dag.nodes.items() if n.kind == ConceptNodeKind.ROOT]
    if len(roots) != 1:
        raise AssertionError(
            f"ConceptDAG {dag.genome_id} must have exactly 1 ROOT node, found {len(roots)}."
        )

    for nid, node in dag.nodes.items():
        if node.node_id != nid:
            raise AssertionError(
                f"Node dict key {nid} != node.node_id {node.node_id} in ConceptDAG {dag.genome_id}."
            )
        if node.kind == ConceptNodeKind.MACRO_CALL and not node.macro_id:
            raise AssertionError(
                f"MACRO_CALL node {nid} missing macro_id in ConceptDAG {dag.genome_id}."
            )

    seen_pairs: set[tuple[int, int]] = set()
    in_deg: dict[int, int] = {nid: 0 for nid in dag.nodes}
    out_adj: dict[int, list[int]] = {nid: [] for nid in dag.nodes}
    preds: dict[int, list[int]] = {nid: [] for nid in dag.nodes}

    for eid, edge in dag.edges.items():
        if edge.innovation != eid:
            raise AssertionError(
                f"Edge dict key {eid} != edge.innovation {edge.innovation} in ConceptDAG {dag.genome_id}."
            )
        if edge.in_id not in dag.nodes or edge.out_id not in dag.nodes:
            raise AssertionError(
                f"Edge {eid} ({edge.in_id}->{edge.out_id}) references missing node."
            )
        if dag.nodes[edge.in_id].kind == ConceptNodeKind.ROOT:
            raise AssertionError(
                f"Forbidden ROOT->* outgoing edge ({edge.in_id}->{edge.out_id}) in ConceptDAG {dag.genome_id}."
            )
        if dag.nodes[edge.out_id].kind in LEAF_KINDS:
            raise AssertionError(
                f"Forbidden *->LEAF incoming edge ({edge.in_id}->{edge.out_id}) in ConceptDAG {dag.genome_id}."
            )
        pair = (edge.in_id, edge.out_id)
        if pair in seen_pairs:
            raise AssertionError(
                f"Duplicate edge {pair} in ConceptDAG {dag.genome_id}."
            )
        seen_pairs.add(pair)
        out_adj[edge.in_id].append(edge.out_id)
        preds[edge.out_id].append(edge.in_id)
        in_deg[edge.out_id] += 1

    # Full-graph Kahn's acyclicity & depth check across ALL edges (enabled + disabled)
    queue: deque[int] = deque(nid for nid, deg in in_deg.items() if deg == 0)
    depths_all: dict[int, int] = {}
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        p = preds[u]
        depths_all[u] = 0 if not p else 1 + max(depths_all[x] for x in p)
        for v in out_adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    if visited != len(dag.nodes):
        raise AssertionError(f"Directed cycle detected in ConceptDAG {dag.genome_id}.")

    if check_all_edges_depth:
        d_all = max(depths_all.values(), default=0)
        if d_all > max_depth:
            raise AssertionError(
                f"ConceptDAG {dag.genome_id} all-edge depth {d_all} > max_depth={max_depth}."
            )
    else:
        d_en = dag.max_depth
        if d_en > max_depth:
            raise AssertionError(
                f"ConceptDAG {dag.genome_id} enabled depth {d_en} > max_depth={max_depth}."
            )

    # Enforce operator arity and single-occupancy role uniqueness over enabled edges
    enabled_in_by_node: dict[int, list[ConceptEdge]] = {nid: [] for nid in dag.nodes}
    for edge in dag.edges.values():
        if edge.enabled:
            enabled_in_by_node[edge.out_id].append(edge)

    for nid, en_inc in enabled_in_by_node.items():
        kind = dag.nodes[nid].kind
        roles = [e.role for e in en_inc]
        if kind == ConceptNodeKind.MOD_OP:
            if sum(1 for r in roles if r == "primary") > 1:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} MOD_OP node {nid} has duplicate 'primary' edges: {roles}."
                )
            if sum(1 for r in roles if r == "modifier") > 2:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} MOD_OP node {nid} exceeds 2 'modifier' edges: {roles}."
                )
        elif kind == ConceptNodeKind.REL_OP:
            if sum(1 for r in roles if r in ("subject", "primary")) > 1:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} REL_OP node {nid} has duplicate subject/primary edges: {roles}."
                )
            if sum(1 for r in roles if r == "object") > 1:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} REL_OP node {nid} has duplicate 'object' edges: {roles}."
                )
            if len(en_inc) > 2:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} REL_OP node {nid} has {len(en_inc)} enabled edges > arity 2."
                )
        elif kind == ConceptNodeKind.CLAUSE_JOIN:
            if sum(1 for r in roles if r == "left") > 1 or sum(1 for r in roles if r == "right") > 1:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} CLAUSE_JOIN node {nid} has duplicate left/right edges: {roles}."
                )
            if len(en_inc) > 3:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} CLAUSE_JOIN node {nid} has {len(en_inc)} enabled edges > arity 3."
                )
        elif kind == ConceptNodeKind.MACRO_CALL:
            if len(roles) != len(set(roles)):
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} MACRO_CALL node {nid} has duplicate enabled roles: {roles}."
                )
            # Every arg_i role present on any incoming edge (even disabled) must have an enabled edge,
            # and arg indices must form a contiguous 0..k-1 prefix.
            all_inc = [e for e in dag.edges.values() if e.out_id == nid]
            disabled_arg_roles = {
                e.role for e in all_inc if (not e.enabled) and e.role.startswith("arg_")
            }
            missing_disabled = disabled_arg_roles - set(roles)
            if missing_disabled:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} MACRO_CALL node {nid} has disabled required arg roles: {sorted(missing_disabled)}."
                )
            arg_indices = sorted(
                int(r[4:]) for r in roles if r.startswith("arg_") and r[4:].isdigit()
            )
            if arg_indices and arg_indices != list(range(len(arg_indices))):
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} MACRO_CALL node {nid} has non-contiguous arg roles: {roles}."
                )
            if macro_library is not None and dag.nodes[nid].macro_id is not None:
                macro = macro_library.get(dag.nodes[nid].macro_id)
                if macro is not None:
                    required_roles = {f"arg_{i}" for i in range(len(macro.arg_slots))}
                    missing_req = required_roles - set(roles)
                    if missing_req:
                        raise AssertionError(
                            f"ConceptDAG {dag.genome_id} MACRO_CALL node {nid} ({macro.macro_id}) "
                            f"missing required arg roles {sorted(missing_req)} (enabled: {roles})."
                        )
        elif kind == ConceptNodeKind.ROOT:
            if sum(1 for r in roles if r == "context") > 1:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} ROOT node {nid} has duplicate 'context' edges."
                )
            if sum(1 for r in roles if r == "primary") > 1:
                raise AssertionError(
                    f"ConceptDAG {dag.genome_id} ROOT node {nid} has duplicate 'primary' edges."
                )

    if require_heads and (headless := _headless_operators(dag)):
        raise AssertionError(
            f"ConceptDAG {dag.genome_id} operator nodes {headless} have no enabled head noun or subject."
        )


def _can_enable_edge_dag(dag: ConceptDAG, edge: ConceptEdge) -> bool:
    """Return True iff enabling ``edge`` preserves arity and single-occupancy role uniqueness."""
    out_node = dag.nodes.get(edge.out_id)
    if out_node is None or out_node.kind in LEAF_KINDS:
        return False
    inc = [
        e
        for e in dag.incoming_edges(edge.out_id, enabled_only=True)
        if e.innovation != edge.innovation
    ]
    roles = [e.role for e in inc]
    kind = out_node.kind
    role = edge.role
    if kind == ConceptNodeKind.MOD_OP:
        if role == "primary" and any(r == "primary" for r in roles):
            return False
        if role == "modifier" and sum(1 for r in roles if r == "modifier") >= 2:
            return False
        return len(inc) < 3
    if kind == ConceptNodeKind.REL_OP:
        if role in ("subject", "primary") and any(r in ("subject", "primary") for r in roles):
            return False
        if role == "object" and any(r == "object" for r in roles):
            return False
        return len(inc) < 2
    if kind == ConceptNodeKind.CLAUSE_JOIN:
        if role in ("left", "right") and role in roles:
            return False
        return len(inc) < 3
    if kind == ConceptNodeKind.MACRO_CALL:
        return role not in roles
    if kind == ConceptNodeKind.ROOT:
        if role == "context" and "context" in roles:
            return False
        if role == "primary" and "primary" in roles:
            return False
        if role != "context" and sum(1 for r in roles if r != "context") >= 3:
            return False
        return True
    return True


# ---------------------------------------------------------------------------
# Minimal Seed Initialization
# ---------------------------------------------------------------------------


def _sample_rel_symbol(lexicon: AtomicLexicon, rng: random.Random) -> str:
    """Sample a grounded verbal or prepositional relational operator symbol."""
    r = rng.random()
    if r < 0.62:
        return lexicon.sample(LexiconSlot.PROCESSES, rng, transitive=True).symbol_id
    if r < 0.80:
        return lexicon.sample(LexiconSlot.RELATIONS, rng, rel_subtype="link_vp").symbol_id
    if r < 0.92:
        return lexicon.sample(LexiconSlot.RELATIONS, rng, rel_subtype="link_pp").symbol_id
    return lexicon.sample(LexiconSlot.PROCESSES, rng, transitive=False).symbol_id


def _add_edge(
    dag: ConceptDAG,
    in_id: int,
    out_id: int,
    role: str,
    tracker: ConceptInnovationTracker,
    *,
    enabled: bool = True,
) -> ConceptEdge:
    innov = tracker.get_edge_innovation(in_id, out_id, role)
    while innov in dag.edges:
        # Fallback if a same-gen innovation collided with an existing edge
        innov = tracker._next_innovation
        tracker._next_innovation += 1
    edge = ConceptEdge(
        in_id=int(in_id),
        out_id=int(out_id),
        role=str(role),
        innovation=int(innov),
        enabled=bool(enabled),
    )
    dag.edges[edge.innovation] = edge
    return edge


def create_initial_dag(
    lexicon: AtomicLexicon,
    tracker: ConceptInnovationTracker,
    rng: random.Random,
    *,
    generation: int = 0,
    max_nodes: int = 24,
    max_depth: int = 6,
) -> ConceptDAG:
    """Create a minimal, natural multi-clause seed ``ConceptDAG`` (8–11 nodes, depth 3–4).

    Starts clean and compact so NEAT complexification grows modular conceptual
    structures organically up to ``max_nodes`` / ``max_depth`` while already realizing
    into a fluent 12–26 word English proposition.
    """
    dag = ConceptDAG(
        genome_id=tracker.next_genome_id(),
        nodes={ROOT_NODE_ID: ConceptNode(ROOT_NODE_ID, ConceptNodeKind.ROOT, None, None, 1.0)},
        edges={},
        parents=(),
        generation=int(generation),
        ancestry_tags=set(),
        is_burst_refined=False,
    )

    used_symbols: set[str] = set()

    def pick_unique(slot: LexiconSlot, **kwargs: Any) -> str:
        entry = lexicon.sample(slot, rng, exclude_ids=used_symbols, **kwargs)
        used_symbols.add(entry.symbol_id)
        return entry.symbol_id

    # Clause 1: MOD_OP(e1, p1) -[subject]-> r1 <-[object]- e2
    e1_id = tracker.next_node_id()
    p1_id = tracker.next_node_id()
    m1_id = tracker.next_node_id()
    e2_id = tracker.next_node_id()
    r1_id = tracker.next_node_id()

    dag.nodes[e1_id] = ConceptNode(e1_id, ConceptNodeKind.LEAF_ENTITY, pick_unique(LexiconSlot.ENTITIES))
    dag.nodes[p1_id] = ConceptNode(p1_id, ConceptNodeKind.LEAF_PROP, pick_unique(LexiconSlot.PROPERTIES))
    dag.nodes[m1_id] = ConceptNode(m1_id, ConceptNodeKind.MOD_OP, None, None, round(rng.uniform(0.65, 0.95), 3))
    dag.nodes[e2_id] = ConceptNode(e2_id, ConceptNodeKind.LEAF_ENTITY, pick_unique(LexiconSlot.ENTITIES))
    dag.nodes[r1_id] = ConceptNode(r1_id, ConceptNodeKind.REL_OP, _sample_rel_symbol(lexicon, rng), None, round(rng.uniform(0.75, 1.0), 3))

    _add_edge(dag, e1_id, m1_id, "primary", tracker)
    _add_edge(dag, p1_id, m1_id, "modifier", tracker)
    _add_edge(dag, m1_id, r1_id, "subject", tracker)
    _add_edge(dag, e2_id, r1_id, "object", tracker)

    # Clause 2: e3 (or reused e2) -[subject]-> r2 <-[object]- e4 (+ optional p2)
    e3_id = e2_id if rng.random() < 0.25 else tracker.next_node_id()
    if e3_id not in dag.nodes:
        dag.nodes[e3_id] = ConceptNode(e3_id, ConceptNodeKind.LEAF_ENTITY, pick_unique(LexiconSlot.ENTITIES))
    e4_id = tracker.next_node_id()
    dag.nodes[e4_id] = ConceptNode(e4_id, ConceptNodeKind.LEAF_ENTITY, pick_unique(LexiconSlot.ENTITIES))
    r2_id = tracker.next_node_id()
    dag.nodes[r2_id] = ConceptNode(r2_id, ConceptNodeKind.REL_OP, _sample_rel_symbol(lexicon, rng), None, round(rng.uniform(0.75, 1.0), 3))

    _add_edge(dag, e3_id, r2_id, "subject", tracker)
    if len(dag.nodes) + 2 <= max_nodes:
        p2_id = tracker.next_node_id()
        m2_id = tracker.next_node_id()
        dag.nodes[p2_id] = ConceptNode(p2_id, ConceptNodeKind.LEAF_PROP, pick_unique(LexiconSlot.PROPERTIES))
        dag.nodes[m2_id] = ConceptNode(m2_id, ConceptNodeKind.MOD_OP, None, None, round(rng.uniform(0.65, 0.95), 3))
        _add_edge(dag, e4_id, m2_id, "primary", tracker)
        _add_edge(dag, p2_id, m2_id, "modifier", tracker)
        _add_edge(dag, m2_id, r2_id, "object", tracker)
    else:
        _add_edge(dag, e4_id, r2_id, "object", tracker)

    # Join Clause 1 and Clause 2 via CLAUSE_JOIN -> ROOT (depth 4) OR direct to ROOT (depth 3)
    use_clause_join = rng.random() < 0.70 and len(dag.nodes) + 1 <= max_nodes and max_depth >= 4
    if use_clause_join:
        cj_id = tracker.next_node_id()
        cj_sym = pick_unique(LexiconSlot.RELATIONS, rel_subtype="clause_join")
        dag.nodes[cj_id] = ConceptNode(cj_id, ConceptNodeKind.CLAUSE_JOIN, cj_sym, None, round(rng.uniform(0.75, 1.0), 3))
        _add_edge(dag, r1_id, cj_id, "left", tracker)
        _add_edge(dag, r2_id, cj_id, "right", tracker)
        _add_edge(dag, cj_id, ROOT_NODE_ID, "clause", tracker)
    else:
        _add_edge(dag, r1_id, ROOT_NODE_ID, "primary", tracker)
        _add_edge(dag, r2_id, ROOT_NODE_ID, "secondary", tracker)

    # Neutral context framing attached cleanly at depth 1 -> ROOT (always included if e3 reused e2
    # so minimum realized length comfortably stays in the 12-44 word multi-clause band)
    if (e3_id == e2_id or rng.random() < 0.60) and len(dag.nodes) + 1 <= max_nodes:
        ctx_id = tracker.next_node_id()
        dag.nodes[ctx_id] = ConceptNode(ctx_id, ConceptNodeKind.LEAF_ENTITY, pick_unique(LexiconSlot.CONTEXTS))
        _add_edge(dag, ctx_id, ROOT_NODE_ID, "context", tracker)

    validate_dag_invariants(dag, max_nodes=max_nodes, max_depth=max_depth)
    return dag


# ---------------------------------------------------------------------------
# Phenotype-Preserving NEAT Structural & Parametric Mutation Operators
# ---------------------------------------------------------------------------


def mutate_split_edge(
    dag: ConceptDAG,
    rng: random.Random,
    tracker: ConceptInnovationTracker,
    lexicon: AtomicLexicon,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
    preserve_phenotype: bool = True,
    neutral_weight: float = 0.05,
) -> bool:
    """Split an active edge by inserting a neutral ``MOD_OP`` or elaborating ``REL_OP``.

    True NEAT ``add_node`` analog: disables ``u -> v`` and inserts ``u -> w -> v``
    while preserving strict DAG acyclicity, no duplicate edges, and ``max_depth``.
    When ``preserve_phenotype=True`` (default), ``w`` is initialized below the
    realizer's salience threshold (or with ``op:identity``) so the realized text is
    strictly preserved on insertion and articulated smoothly by subsequent mutations.
    """
    if len(dag.nodes) >= max_nodes:
        return False

    # Candidate enabled edges whose endpoints allow inserting a MOD_OP or REL_OP cleanly
    candidates = [
        e
        for e in dag.enabled_edges()
        if dag.nodes[e.in_id].kind != ConceptNodeKind.LEAF_PROP
        and e.role not in ("modifier", "context")
    ]
    if not candidates:
        return False

    rng.shuffle(candidates)
    for edge in candidates:
        src_kind = dag.nodes[edge.in_id].kind
        dst_kind = dag.nodes[edge.out_id].kind

        # Choose a clean typed intermediate node kind
        if src_kind in (ConceptNodeKind.LEAF_ENTITY, ConceptNodeKind.MOD_OP, ConceptNodeKind.MACRO_CALL) and dst_kind in (
            ConceptNodeKind.MOD_OP,
            ConceptNodeKind.REL_OP,
            ConceptNodeKind.MACRO_CALL,
        ):
            # Insert a neutral/identity-like MOD_OP (70%) or elaborating REL_OP (30%)
            if rng.random() < 0.70:
                new_kind = ConceptNodeKind.MOD_OP
                if preserve_phenotype:
                    new_sym = (
                        IDENTITY_SYMBOL_ID
                        if rng.random() < 0.50
                        else lexicon.sample(LexiconSlot.PROPERTIES, rng).symbol_id
                    )
                    new_w = float(neutral_weight)
                else:
                    new_sym = lexicon.sample(LexiconSlot.PROPERTIES, rng).symbol_id
                    new_w = round(rng.uniform(0.55, 0.90), 3)
            else:
                new_kind = ConceptNodeKind.REL_OP
                new_sym = _sample_rel_symbol(lexicon, rng)
                new_w = float(neutral_weight) if preserve_phenotype else round(rng.uniform(0.55, 0.90), 3)
        else:
            # Edge carrying a clause into CLAUSE_JOIN or ROOT: insert neutral pass-through MOD_OP or REL_OP
            new_kind = ConceptNodeKind.MOD_OP if rng.random() < 0.65 else ConceptNodeKind.REL_OP
            if new_kind == ConceptNodeKind.MOD_OP:
                new_sym = IDENTITY_SYMBOL_ID
                new_w = float(neutral_weight) if preserve_phenotype else 0.50
            else:
                new_sym = _sample_rel_symbol(lexicon, rng)
                new_w = float(neutral_weight) if preserve_phenotype else round(rng.uniform(0.55, 0.90), 3)

        new_node_id, innov_in, innov_out = tracker.get_split_innovation(edge.innovation)
        if new_node_id in dag.nodes or innov_in in dag.edges or innov_out in dag.edges:
            new_node_id = tracker.next_node_id()
            innov_in = tracker.get_edge_innovation(edge.in_id, new_node_id, "primary")
            innov_out = tracker.get_edge_innovation(new_node_id, edge.out_id, edge.role)
            while innov_in in dag.edges or innov_out in dag.edges or innov_in == innov_out:
                innov_in = tracker._next_innovation
                tracker._next_innovation += 1
                innov_out = tracker._next_innovation
                tracker._next_innovation += 1

        # Verify depth constraint across ALL edges (old edge remains in dag.edges as disabled)
        if dag.would_exceed_depth(
            extra_edges=((edge.in_id, new_node_id), (new_node_id, edge.out_id)),
            max_depth=max_depth,
            extra_node_ids=(new_node_id,),
        ):
            continue

        # Commit split
        edge.enabled = False
        dag.nodes[new_node_id] = ConceptNode(
            node_id=new_node_id,
            kind=new_kind,
            symbol_id=new_sym,
            macro_id=None,
            modifier_weight=new_w,
        )
        dag.edges[innov_in] = ConceptEdge(
            in_id=edge.in_id,
            out_id=new_node_id,
            role="primary",
            innovation=innov_in,
            enabled=True,
        )
        dag.edges[innov_out] = ConceptEdge(
            in_id=new_node_id,
            out_id=edge.out_id,
            role=edge.role,
            innovation=innov_out,
            enabled=True,
        )
        return True

    return False


def mutate_add_branch(
    dag: ConceptDAG,
    rng: random.Random,
    tracker: ConceptInnovationTracker,
    lexicon: AtomicLexicon,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
) -> bool:
    """Attach a new typed modifier, clause, or DAG-sharing reuse branch cleanly."""
    headroom = max_nodes - len(dag.nodes)
    modes = ["attach_prop", "add_context", "add_reuse_edge", "add_clause"]
    rng.shuffle(modes)

    for mode in modes:
        if mode == "attach_prop" and headroom >= 1:
            # Attach a LEAF_PROP modifier to an existing MOD_OP (or wrap an entity with MOD_OP + LEAF_PROP)
            mod_nodes = [
                nid
                for nid, n in dag.nodes.items()
                if n.kind == ConceptNodeKind.MOD_OP
                and sum(1 for e in dag.incoming_edges(nid, enabled_only=True) if e.role == "modifier") < 2
            ]
            if mod_nodes:
                target_mod = rng.choice(mod_nodes)
                prop_id = tracker.next_node_id()
                if not dag.would_exceed_depth(
                    extra_edges=((prop_id, target_mod),),
                    max_depth=max_depth,
                    extra_node_ids=(prop_id,),
                ):
                    prop_sym = lexicon.sample(LexiconSlot.PROPERTIES, rng).symbol_id
                    dag.nodes[prop_id] = ConceptNode(prop_id, ConceptNodeKind.LEAF_PROP, prop_sym, None, 1.0)
                    _add_edge(dag, prop_id, target_mod, "modifier", tracker)
                    # Gently wake a neutral MOD_OP if needed
                    if dag.nodes[target_mod].symbol_id == IDENTITY_SYMBOL_ID:
                        dag.nodes[target_mod].symbol_id = None
                    if dag.nodes[target_mod].modifier_weight < 0.30:
                        dag.nodes[target_mod].modifier_weight = round(rng.uniform(0.55, 0.85), 3)
                    return True

            # Otherwise attach a new LEAF_PROP + MOD_OP onto an entity -> REL_OP edge
            if headroom >= 2:
                ent_edges = [
                    e
                    for e in dag.enabled_edges()
                    if dag.nodes[e.in_id].kind == ConceptNodeKind.LEAF_ENTITY
                    and dag.nodes[e.out_id].kind == ConceptNodeKind.REL_OP
                    and e.role in ("subject", "object")
                ]
                rng.shuffle(ent_edges)
                for edge in ent_edges:
                    prop_id = tracker.next_node_id()
                    mod_id = tracker.next_node_id()
                    if dag.would_exceed_depth(
                        extra_edges=((edge.in_id, mod_id), (prop_id, mod_id), (mod_id, edge.out_id)),
                        max_depth=max_depth,
                        extra_node_ids=(prop_id, mod_id),
                    ):
                        continue
                    edge.enabled = False
                    prop_sym = lexicon.sample(LexiconSlot.PROPERTIES, rng).symbol_id
                    dag.nodes[prop_id] = ConceptNode(prop_id, ConceptNodeKind.LEAF_PROP, prop_sym, None, 1.0)
                    dag.nodes[mod_id] = ConceptNode(mod_id, ConceptNodeKind.MOD_OP, None, None, round(rng.uniform(0.60, 0.90), 3))
                    _add_edge(dag, edge.in_id, mod_id, "primary", tracker)
                    _add_edge(dag, prop_id, mod_id, "modifier", tracker)
                    _add_edge(dag, mod_id, edge.out_id, edge.role, tracker)
                    return True

        elif mode == "add_context" and headroom >= 1:
            rid = dag.root_id
            has_ctx = any(e.role == "context" and e.enabled for e in dag.incoming_edges(rid, enabled_only=True))
            if not has_ctx:
                ctx_id = tracker.next_node_id()
                if not dag.would_exceed_depth(
                    extra_edges=((ctx_id, rid),),
                    max_depth=max_depth,
                    extra_node_ids=(ctx_id,),
                ):
                    ctx_sym = lexicon.sample(LexiconSlot.CONTEXTS, rng).symbol_id
                    dag.nodes[ctx_id] = ConceptNode(ctx_id, ConceptNodeKind.LEAF_ENTITY, ctx_sym, None, 1.0)
                    _add_edge(dag, ctx_id, rid, "context", tracker)
                    return True

        elif mode == "add_reuse_edge":
            # Wire an existing entity/MOD_OP into an existing REL_OP that lacks an object or context,
            # or wire an existing PROP into a MOD_OP (DAG node sharing!).
            np_sources = [
                nid
                for nid, n in dag.nodes.items()
                if n.kind in (ConceptNodeKind.LEAF_ENTITY, ConceptNodeKind.MOD_OP)
                and (n.symbol_id is None or not n.symbol_id.startswith("ctx:"))
            ]
            rel_targets = [
                nid for nid, n in dag.nodes.items() if n.kind == ConceptNodeKind.REL_OP
            ]
            rng.shuffle(rel_targets)
            rng.shuffle(np_sources)
            for tgt in rel_targets:
                inc = dag.incoming_edges(tgt, enabled_only=True)
                roles = {e.role for e in inc}
                desired_role = None
                if "object" not in roles:
                    desired_role = "object"
                elif "subject" not in roles and "primary" not in roles:
                    desired_role = "subject"
                if desired_role is None:
                    continue
                for src in np_sources:
                    if src == tgt or dag.has_edge(src, tgt) or dag.creates_cycle(src, tgt):
                        continue
                    if dag.would_exceed_depth(extra_edges=((src, tgt),), max_depth=max_depth):
                        continue
                    _add_edge(dag, src, tgt, desired_role, tracker)
                    return True

        elif mode == "add_clause" and headroom >= 2:
            # Attach a new relational clause reusing 1 existing entity + 1 fresh entity -> CLAUSE_JOIN or ROOT
            rid = dag.root_id
            existing_ents = [
                nid
                for nid, n in dag.nodes.items()
                if n.kind in (ConceptNodeKind.LEAF_ENTITY, ConceptNodeKind.MOD_OP)
                and (n.symbol_id is None or not n.symbol_id.startswith("ctx:"))
            ]
            if not existing_ents:
                continue

            subj_id = rng.choice(existing_ents)
            obj_id = tracker.next_node_id()
            rel_id = tracker.next_node_id()

            # Prefer wiring into an existing CLAUSE_JOIN with < 3 clauses, else ROOT (if < 3 clauses)
            cj_nodes = [
                nid
                for nid, n in dag.nodes.items()
                if n.kind == ConceptNodeKind.CLAUSE_JOIN
                and len(dag.incoming_edges(nid, enabled_only=True)) < 3
            ]
            target_parent = rng.choice(cj_nodes) if cj_nodes else rid
            if target_parent == rid:
                root_clauses = [
                    e for e in dag.incoming_edges(rid, enabled_only=True) if e.role != "context"
                ]
                if len(root_clauses) >= 3:
                    continue
            out_role = "clause" if target_parent != rid else "secondary"

            if dag.would_exceed_depth(
                extra_edges=((subj_id, rel_id), (obj_id, rel_id), (rel_id, target_parent)),
                max_depth=max_depth,
                extra_node_ids=(obj_id, rel_id),
            ):
                continue

            dag.nodes[obj_id] = ConceptNode(
                obj_id,
                ConceptNodeKind.LEAF_ENTITY,
                lexicon.sample(LexiconSlot.ENTITIES, rng).symbol_id,
                None,
                1.0,
            )
            dag.nodes[rel_id] = ConceptNode(
                rel_id,
                ConceptNodeKind.REL_OP,
                _sample_rel_symbol(lexicon, rng),
                None,
                round(rng.uniform(0.65, 0.95), 3),
            )
            _add_edge(dag, subj_id, rel_id, "subject", tracker)
            _add_edge(dag, obj_id, rel_id, "object", tracker)
            _add_edge(dag, rel_id, target_parent, out_role, tracker)
            return True

    return False


def mutate_swap_primitive(
    dag: ConceptDAG,
    rng: random.Random,
    lexicon: AtomicLexicon,
) -> bool:
    """Localized single-leaf or operator primitive swap respecting slot types."""
    mutable = [
        n
        for n in dag.nodes.values()
        if n.kind not in (ConceptNodeKind.ROOT, ConceptNodeKind.MACRO_CALL)
    ]
    if not mutable:
        return False

    node = rng.choice(mutable)
    old_sym = node.symbol_id
    excl = {old_sym} if old_sym else None

    if node.kind == ConceptNodeKind.LEAF_ENTITY:
        if old_sym is not None and old_sym.startswith("ctx:"):
            node.symbol_id = lexicon.sample(LexiconSlot.CONTEXTS, rng, exclude_ids=excl).symbol_id
        else:
            node.symbol_id = lexicon.sample(LexiconSlot.ENTITIES, rng, exclude_ids=excl).symbol_id
        return True

    if node.kind == ConceptNodeKind.LEAF_PROP:
        node.symbol_id = lexicon.sample(LexiconSlot.PROPERTIES, rng, exclude_ids=excl).symbol_id
        return True

    if node.kind == ConceptNodeKind.MOD_OP:
        # Either swap/assign a property symbol or toggle salience slightly
        if old_sym is None or old_sym == IDENTITY_SYMBOL_ID:
            if rng.random() < 0.70:
                node.symbol_id = lexicon.sample(LexiconSlot.PROPERTIES, rng).symbol_id
            node.modifier_weight = round(_clamp(node.modifier_weight + rng.uniform(0.25, 0.65), 0.0, 1.0), 3)
        else:
            node.symbol_id = lexicon.sample(LexiconSlot.PROPERTIES, rng, exclude_ids=excl).symbol_id
            node.modifier_weight = round(_clamp(node.modifier_weight + rng.gauss(0.0, 0.15), 0.0, 1.0), 3)
        return True

    if node.kind == ConceptNodeKind.REL_OP:
        cand = _sample_rel_symbol(lexicon, rng)
        if cand == old_sym:
            cand = lexicon.sample(LexiconSlot.PROCESSES, rng, exclude_ids=excl).symbol_id
        node.symbol_id = cand
        if node.modifier_weight < 0.30:
            node.modifier_weight = round(rng.uniform(0.55, 0.95), 3)
        return True

    if node.kind == ConceptNodeKind.CLAUSE_JOIN:
        node.symbol_id = lexicon.sample(
            LexiconSlot.RELATIONS,
            rng,
            rel_subtype="clause_join",
            exclude_ids=excl,
        ).symbol_id
        return True

    return False


def mutate_salience(
    dag: ConceptDAG,
    rng: random.Random,
    *,
    mutate_rate: float = 0.35,
    sigma: float = 0.20,
) -> bool:
    """Smoothly perturb continuous salience ``modifier_weight`` on operator/macro nodes."""
    changed = False
    for node in dag.nodes.values():
        if node.kind in (
            ConceptNodeKind.MOD_OP,
            ConceptNodeKind.REL_OP,
            ConceptNodeKind.CLAUSE_JOIN,
            ConceptNodeKind.MACRO_CALL,
        ):
            if rng.random() < mutate_rate:
                node.modifier_weight = round(
                    _clamp(node.modifier_weight + rng.gauss(0.0, sigma), 0.0, 1.0),
                    3,
                )
                changed = True
    return changed


def mutate_insert_macro(
    dag: ConceptDAG,
    rng: random.Random,
    tracker: ConceptInnovationTracker,
    macro_library: MacroLibrary | None,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
) -> bool:
    """Insert a ``Stitch``-extracted ``MACRO_CALL`` subgraph cleanly into ``dag``."""
    if macro_library is None or len(macro_library) == 0:
        return False
    if len(dag.nodes) >= max_nodes:
        return False

    macros = list(macro_library.macros.values())
    rng.shuffle(macros)
    rid = dag.root_id

    for macro in macros:
        # Match macro input arguments (if any) to existing compatible nodes in dag
        num_args = len(macro.arg_slots)
        arg_sources: list[int] = []

        if num_args > 0:
            used_sources: set[int] = set()
            ok = True
            for slot in macro.arg_slots:
                desired_kind = slot.expected_kind
                if desired_kind in (ConceptNodeKind.LEAF_ENTITY, ConceptNodeKind.MOD_OP):
                    pool = [
                        nid
                        for nid, n in dag.nodes.items()
                        if n.kind in (ConceptNodeKind.LEAF_ENTITY, ConceptNodeKind.MOD_OP)
                        and nid not in used_sources
                        and (n.symbol_id is None or not n.symbol_id.startswith("ctx:"))
                    ]
                elif desired_kind == ConceptNodeKind.LEAF_PROP:
                    pool = [
                        nid
                        for nid, n in dag.nodes.items()
                        if n.kind == ConceptNodeKind.LEAF_PROP and nid not in used_sources
                    ]
                elif desired_kind in (ConceptNodeKind.REL_OP, ConceptNodeKind.CLAUSE_JOIN):
                    pool = [
                        nid
                        for nid, n in dag.nodes.items()
                        if n.kind in (ConceptNodeKind.REL_OP, ConceptNodeKind.CLAUSE_JOIN)
                        and nid not in used_sources
                    ]
                else:
                    pool = [
                        nid
                        for nid, n in dag.nodes.items()
                        if n.kind != ConceptNodeKind.ROOT and nid not in used_sources
                    ]
                if not pool:
                    ok = False
                    break
                chosen_src = rng.choice(pool)
                arg_sources.append(chosen_src)
                used_sources.add(chosen_src)
            if not ok:
                continue

        macro_node_id = tracker.next_node_id()
        extra_edges: list[tuple[int, int]] = [
            (src_id, macro_node_id) for src_id in arg_sources
        ]

        # Choose output attachment point according to macro.output_kind
        out_target: int | None = None
        out_role: str = "clause"
        disable_edge: ConceptEdge | None = None

        if macro.output_kind in (ConceptNodeKind.REL_OP, ConceptNodeKind.CLAUSE_JOIN):
            cj_nodes = [
                nid
                for nid, n in dag.nodes.items()
                if n.kind == ConceptNodeKind.CLAUSE_JOIN
                and len(dag.incoming_edges(nid, enabled_only=True)) < 3
                and nid not in arg_sources
            ]
            if cj_nodes:
                out_target = rng.choice(cj_nodes)
                out_role = "clause"
            else:
                out_target = rid
                out_role = "secondary"
        else:
            # NP-producing macro (MOD_OP / LEAF_ENTITY): replace one object/subject slot of a REL_OP
            rel_edges = [
                e
                for e in dag.enabled_edges()
                if dag.nodes[e.out_id].kind == ConceptNodeKind.REL_OP
                and e.role in ("object", "subject")
                and e.out_id not in arg_sources
            ]
            if rel_edges:
                chosen_e = rng.choice(rel_edges)
                out_target = chosen_e.out_id
                out_role = chosen_e.role
                disable_edge = chosen_e
            else:
                out_target = rid
                out_role = "secondary"

        if out_target is None:
            continue
        extra_edges.append((macro_node_id, out_target))

        if dag.would_exceed_depth(
            extra_edges=extra_edges,
            max_depth=max_depth,
            extra_node_ids=(macro_node_id,),
        ):
            continue

        # Commit MACRO_CALL insertion
        if disable_edge is not None:
            disable_edge.enabled = False
        dag.nodes[macro_node_id] = ConceptNode(
            node_id=macro_node_id,
            kind=ConceptNodeKind.MACRO_CALL,
            symbol_id=None,
            macro_id=macro.macro_id,
            modifier_weight=round(rng.uniform(0.75, 1.0), 3),
        )
        for idx, src_id in enumerate(arg_sources):
            _add_edge(dag, src_id, macro_node_id, f"arg_{idx}", tracker)
        _add_edge(dag, macro_node_id, out_target, out_role, tracker)
        return True

    return False


def mutate_toggle_or_prune(
    dag: ConceptDAG,
    rng: random.Random,
    *,
    min_active_nodes: int = 8,
    legacy_operators: bool = False,
) -> bool:
    """Controlled structural simplification: toggle an optional edge or prune dead/redundant nodes.

    The only head noun or subject of an operator is not optional: it is neither disabled nor pruned, also where the
    operator is inactive, since a later mutation can make it active again.
    """
    # 1. Try pruning unreachable (inactive) non-root nodes first with 55% probability.
    # Never prune an inactive node that still feeds an existing MACRO_CALL node (prune the MACRO_CALL first).
    active = dag.active_node_ids()
    macro_arg_sources = {
        e.in_id
        for e in dag.edges.values()
        if e.out_id in dag.nodes and dag.nodes[e.out_id].kind == ConceptNodeKind.MACRO_CALL
    }
    needed_edges: set[int] = set()
    if not legacy_operators:
        heads = [_head_edges(dag, nid) for nid in dag.nodes]
        needed_edges = {h[0].innovation for h in heads if h is not None and len(h) == 1}
    needed_sources = {dag.edges[eid].in_id for eid in needed_edges}
    inactive = [
        nid
        for nid in dag.nodes
        if nid not in active and nid != dag.root_id and nid not in macro_arg_sources and nid not in needed_sources
    ]
    if inactive and rng.random() < 0.55:
        drop_id = rng.choice(inactive)
        del dag.nodes[drop_id]
        to_del = [
            eid
            for eid, e in dag.edges.items()
            if e.in_id == drop_id or e.out_id == drop_id
        ]
        for eid in to_del:
            del dag.edges[eid]
        return True

    # 2. Try toggling an optional edge without collapsing a multi-clause DAG below min_active_nodes
    all_edges = list(dag.edges.values())
    if not all_edges:
        return False
    rng.shuffle(all_edges)
    rid = dag.root_id

    for edge in all_edges:
        if not edge.enabled:
            # Only re-enable a disabled edge if doing so respects arity & single-occupancy roles!
            if _can_enable_edge_dag(dag, edge):
                edge.enabled = True
                return True
            continue

        out_node = dag.nodes[edge.out_id]
        siblings = [
            e
            for e in dag.incoming_edges(edge.out_id, enabled_only=True)
            if e.innovation != edge.innovation
        ]
        if not siblings or edge.innovation in needed_edges:
            continue

        # Preserve MACRO_CALL argument bindings and binary arity on CLAUSE_JOIN / REL_OP
        if out_node.kind == ConceptNodeKind.MACRO_CALL:
            continue
        if out_node.kind == ConceptNodeKind.CLAUSE_JOIN and len(siblings) < 2:
            continue
        if out_node.kind == ConceptNodeKind.REL_OP and edge.role in ("subject", "object") and len(siblings) < 2:
            continue
        if edge.out_id == rid:
            non_ctx_sibs = [e for e in siblings if e.role != "context"]
            if edge.role != "context":
                # Keep at least 2 top-level clauses unless a CLAUSE_JOIN already provides multi-clause structure
                has_cj = any(
                    dag.nodes[e.in_id].kind == ConceptNodeKind.CLAUSE_JOIN for e in non_ctx_sibs
                )
                if not non_ctx_sibs or (len(non_ctx_sibs) < 2 and not has_cj):
                    continue

        edge.enabled = False
        new_active = dag.active_node_ids()
        if len(new_active) >= min_active_nodes and len(dag.incoming_edges(rid, enabled_only=True)) >= 1:
            return True
        edge.enabled = True

    return False


@dataclass
class ConceptDAGConfig:
    """Hyperparameters for Concept-DAG NEAT mutations, crossover, and speciation."""

    max_nodes: int = 24
    max_depth: int = 6
    salience_threshold: float = 0.25
    neutral_weight: float = 0.05
    swap_primitive_rate: float = 0.65
    salience_mutate_rate: float = 0.35
    salience_sigma: float = 0.20
    split_edge_rate: float = 0.25
    add_branch_rate: float = 0.30
    insert_macro_rate: float = 0.25
    toggle_or_prune_rate: float = 0.20
    crossover_rate: float = 0.50
    elitism: int = 2
    compat_c1: float = 1.0
    compat_c2: float = 1.0
    compat_c3: float = 0.5
    compat_c4: float = 0.4
    compat_threshold: float = 1.8
    compat_threshold_step: float = 0.15
    compat_threshold_min: float = 0.4
    compat_threshold_max: float = 6.0
    target_species: int = 5
    # True repeats the operators of the runs stored before 2026-12-22, which could remove the head noun or subject of
    # an operator, so that the realizer printed a noun of its own.
    legacy_operators: bool = False


def mutate_dag(
    dag: ConceptDAG,
    rng: random.Random,
    tracker: ConceptInnovationTracker,
    lexicon: AtomicLexicon,
    *,
    macro_library: MacroLibrary | None = None,
    config: ConceptDAGConfig | None = None,
) -> ConceptDAG:
    """Apply in-place NEAT structural & parametric mutations to ``dag`` and return it."""
    cfg = config or ConceptDAGConfig()
    changed = False
    before = None if cfg.legacy_operators or _headless_operators(dag) else dag.clone(new_genome_id=dag.genome_id)

    if rng.random() < cfg.swap_primitive_rate:
        changed = mutate_swap_primitive(dag, rng, lexicon) or changed

    if mutate_salience(dag, rng, mutate_rate=cfg.salience_mutate_rate, sigma=cfg.salience_sigma):
        changed = True

    if rng.random() < cfg.split_edge_rate:
        changed = (
            mutate_split_edge(
                dag,
                rng,
                tracker,
                lexicon,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
                preserve_phenotype=True,
                neutral_weight=cfg.neutral_weight,
            )
            or changed
        )

    if rng.random() < cfg.add_branch_rate:
        changed = (
            mutate_add_branch(
                dag,
                rng,
                tracker,
                lexicon,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
            )
            or changed
        )

    if macro_library is not None and len(macro_library) > 0 and rng.random() < cfg.insert_macro_rate:
        changed = (
            mutate_insert_macro(
                dag,
                rng,
                tracker,
                macro_library,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
            )
            or changed
        )

    if rng.random() < cfg.toggle_or_prune_rate:
        changed = mutate_toggle_or_prune(dag, rng, legacy_operators=cfg.legacy_operators) or changed

    if before is not None and _headless_operators(dag):  # a mutation took the head noun or subject of an operator
        dag.nodes, dag.edges = before.nodes, before.edges
        changed = False

    if not changed:
        mutate_swap_primitive(dag, rng, lexicon)

    return dag


# ---------------------------------------------------------------------------
# NEAT Innovation-Aligned Crossover, Compatibility Distance & Speciator
# ---------------------------------------------------------------------------


def crossover(
    parent_a: ConceptDAG,
    parent_b: ConceptDAG,
    rng: random.Random,
    tracker: ConceptInnovationTracker,
    *,
    score_a: float = 1.0,
    score_b: float = 0.0,
    generation: int | None = None,
    max_nodes: int = 24,
    max_depth: int = 6,
    legacy_operators: bool = False,
) -> ConceptDAG:
    """NEAT innovation-aligned crossover preserving strict DAG acyclicity & bounds.

    An edge that the fitter parent uses stays enabled when the other parent has disabled it: the other parent's
    replacement is a disjoint gene, which the child receives only if the scores tie.
    """
    if score_b > score_a:
        p1, p2 = parent_b, parent_a
        tie = False
    else:
        p1, p2 = parent_a, parent_b
        tie = abs(score_a - score_b) < 1e-12

    rid = p1.root_id
    child_nodes: dict[int, ConceptNode] = {rid: p1.nodes[rid].clone()}
    child_edges: dict[int, ConceptEdge] = {}

    next_gen = (
        max(parent_a.generation, parent_b.generation) + 1
        if generation is None
        else int(generation)
    )
    child = ConceptDAG(
        genome_id=tracker.next_genome_id(),
        nodes=child_nodes,
        edges=child_edges,
        parents=(parent_a.genome_id, parent_b.genome_id),
        generation=next_gen,
        ancestry_tags=set(parent_a.ancestry_tags) | set(parent_b.ancestry_tags),
        is_burst_refined=False,
    )

    p1_occupied = {(e.out_id, e.role) for e in p1.edges.values() if e.enabled}
    p2_occupied = {(e.out_id, e.role) for e in p2.edges.values() if e.enabled}

    all_innovs = sorted(set(p1.edges.keys()) | set(p2.edges.keys()))
    for innov in all_innovs:
        e1 = p1.edges.get(innov)
        e2 = p2.edges.get(innov)
        chosen: ConceptEdge | None = None
        preferred_parent = p1

        if e1 is not None and e2 is not None:
            if rng.random() < 0.5:
                chosen = e1.clone()
                preferred_parent = p1
            else:
                chosen = e2.clone()
                preferred_parent = p2
            if not e1.enabled or not e2.enabled:
                slot = (chosen.out_id, chosen.role)
                if slot in p1_occupied or slot in p2_occupied:
                    chosen.enabled = e1.enabled and not tie and not legacy_operators
                else:
                    chosen.enabled = rng.random() >= 0.75
        elif e1 is not None:
            chosen = e1.clone()
            preferred_parent = p1
        elif tie and e2 is not None:
            chosen = e2.clone()
            preferred_parent = p2

        if chosen is None:
            continue

        # Locate endpoint node templates from parents
        u_node = preferred_parent.nodes.get(chosen.in_id) or p1.nodes.get(chosen.in_id) or p2.nodes.get(chosen.in_id)
        v_node = preferred_parent.nodes.get(chosen.out_id) or p1.nodes.get(chosen.out_id) or p2.nodes.get(chosen.out_id)
        if u_node is None or v_node is None:
            continue

        # Enforce strict endpoint kind invariants against existing child nodes if already present
        eff_u = child.nodes.get(chosen.in_id, u_node)
        eff_v = child.nodes.get(chosen.out_id, v_node)
        if eff_u.kind == ConceptNodeKind.ROOT or eff_v.kind in LEAF_KINDS:
            continue
        if eff_v.kind == ConceptNodeKind.ROOT and chosen.out_id != rid:
            continue

        # Enforce no-duplicate-edges, no-cycles, max_nodes, max_depth BEFORE committing
        if child.has_edge(chosen.in_id, chosen.out_id):
            continue
        if child.creates_cycle(chosen.in_id, chosen.out_id):
            continue

        needed_new_nodes = [
            nid for nid in (chosen.in_id, chosen.out_id) if nid not in child.nodes
        ]
        if len(child.nodes) + len(needed_new_nodes) > max_nodes:
            continue
        if child.would_exceed_depth(
            extra_edges=((chosen.in_id, chosen.out_id),),
            max_depth=max_depth,
            extra_node_ids=needed_new_nodes,
        ):
            continue

        if chosen.in_id not in child.nodes:
            child.nodes[chosen.in_id] = u_node.clone()
        if chosen.out_id not in child.nodes:
            child.nodes[chosen.out_id] = v_node.clone()
        if child.nodes[chosen.out_id].kind == ConceptNodeKind.MACRO_CALL:
            # Never leave a MACRO_CALL arg edge disabled if its slot is free
            if not chosen.enabled and _can_enable_edge_dag(child, chosen):
                chosen.enabled = True
        if chosen.enabled and not _can_enable_edge_dag(child, chosen):
            chosen.enabled = False
        child.edges[innov] = chosen

    # Protect MACRO_CALL arg completeness: every MACRO_CALL node in child must retain
    # all enabled arg_* roles that it had in its source parent; otherwise prune it cleanly.
    # Pruning one macro call can take an argument from another, so repeat until none is incomplete.
    while True:
        incomplete_macros: list[int] = []
        for nid, node in list(child.nodes.items()):
            if node.kind != ConceptNodeKind.MACRO_CALL:
                continue
            # The parent whose node the child took: the two parents may call different macros under one node id.
            src_p = next(
                (
                    p for p in (p1, p2)
                    if nid in p.nodes and p.nodes[nid].kind == ConceptNodeKind.MACRO_CALL and p.nodes[nid].macro_id == node.macro_id
                ),
                None,
            )
            if src_p is None:
                continue
            expected_roles = {
                e.role for e in src_p.incoming_edges(nid, enabled_only=True) if e.role.startswith("arg_")
            }
            # First try re-enabling any matching disabled edge already in child
            child_en_roles = {
                e.role for e in child.incoming_edges(nid, enabled_only=True) if e.role.startswith("arg_")
            }
            if not expected_roles.issubset(child_en_roles):
                for e in child.incoming_edges(nid, enabled_only=False):
                    if (not e.enabled) and e.role in (expected_roles - child_en_roles):
                        if _can_enable_edge_dag(child, e):
                            e.enabled = True
                            child_en_roles.add(e.role)
            # Check contiguity and completeness
            arg_idxs = sorted(int(r[4:]) for r in child_en_roles if r.startswith("arg_") and r[4:].isdigit())
            if (not expected_roles.issubset(child_en_roles)) or (
                arg_idxs and arg_idxs != list(range(len(arg_idxs)))
            ):
                incomplete_macros.append(nid)
        if not incomplete_macros:
            break
        drop_set = set(incomplete_macros)
        for nid in drop_set:
            child.nodes.pop(nid, None)
        for eid in [eid for eid, e in child.edges.items() if e.in_id in drop_set or e.out_id in drop_set]:
            child.edges.pop(eid, None)

    # Fallback guarantee: ensure ROOT has at least one enabled incoming path and no operator lost its head noun or
    # subject to an edge that the size, depth or cycle limits kept out
    if not child.incoming_edges(rid, enabled_only=True) or (not legacy_operators and _headless_operators(child)):
        fallback = p1.clone(
            new_genome_id=child.genome_id,
            parents=child.parents,
            generation=next_gen,
            is_burst_refined=False,
        )
        fallback.ancestry_tags = set(child.ancestry_tags)
        return fallback

    return child


def structural_distance(
    dag_a: ConceptDAG,
    dag_b: ConceptDAG,
    *,
    c1: float = 1.0,
    c2: float = 1.0,
    c3: float = 0.5,
    c4: float = 0.4,
) -> float:
    """Symmetric NEAT compatibility distance between two ``ConceptDAG`` genomes.

    Combines excess edges (``c1``), disjoint edges (``c2``), mean salience/role
    difference over matching innovations (``c3``), and symbol/macro mismatch rate
    over shared node IDs (``c4``).
    """
    e1 = dag_a.edges
    e2 = dag_b.edges

    max1 = max(e1.keys(), default=-1)
    max2 = max(e2.keys(), default=-1)
    min_max = min(max1, max2)

    excess = 0
    disjoint = 0
    weight_role_diff = 0.0
    matching = 0

    for k in set(e1.keys()) | set(e2.keys()):
        in1 = k in e1
        in2 = k in e2
        if in1 and in2:
            matching += 1
            ea, eb = e1[k], e2[k]
            na = dag_a.nodes.get(ea.out_id)
            nb = dag_b.nodes.get(eb.out_id)
            w_diff = abs(na.modifier_weight - nb.modifier_weight) if (na and nb) else 0.0
            role_diff = 0.0 if ea.role == eb.role else 0.5
            weight_role_diff += w_diff + role_diff
        elif k > min_max:
            excess += 1
        else:
            disjoint += 1

    n_edges = max(len(e1), len(e2), 1)
    w_bar = (weight_role_diff / matching) if matching > 0 else 0.0

    # Shared-node semantic mismatch
    shared_nids = set(dag_a.nodes.keys()) & set(dag_b.nodes.keys())
    if shared_nids:
        mismatches = 0
        for nid in shared_nids:
            na, nb = dag_a.nodes[nid], dag_b.nodes[nid]
            if (na.kind, na.symbol_id, na.macro_id) != (nb.kind, nb.symbol_id, nb.macro_id):
                mismatches += 1
        sym_bar = float(mismatches) / float(len(shared_nids))
    else:
        sym_bar = 1.0 if (dag_a.nodes or dag_b.nodes) else 0.0

    return float(
        c1 * excess / n_edges
        + c2 * disjoint / n_edges
        + c3 * w_bar
        + c4 * sym_bar
    )


@dataclass
class ConceptSpecies:
    """A NEAT species niche for ``ConceptDAG`` genomes."""

    species_id: int
    representative: ConceptDAG
    member_indices: list[int] = field(default_factory=list)


class ConceptSpeciator:
    """Dynamic-threshold NEAT speciation manager mirroring ``efe_picbreeder.cppn.neat.Speciator``."""

    def __init__(self, config: ConceptDAGConfig | None = None) -> None:
        self.cfg = config or ConceptDAGConfig()
        self.threshold: float = float(self.cfg.compat_threshold)
        self._next_species_id: int = 0
        self.species: list[ConceptSpecies] = []

    def speciate(
        self,
        population: Sequence[ConceptDAG],
        rng: random.Random,
    ) -> list[ConceptSpecies]:
        """Partition ``population`` into species where ``structural_distance < threshold``."""
        for sp in self.species:
            sp.member_indices.clear()

        for idx, dag in enumerate(population):
            assigned = False
            for sp in self.species:
                dist = structural_distance(
                    dag,
                    sp.representative,
                    c1=self.cfg.compat_c1,
                    c2=self.cfg.compat_c2,
                    c3=self.cfg.compat_c3,
                    c4=self.cfg.compat_c4,
                )
                if dist < self.threshold:
                    sp.member_indices.append(idx)
                    dag.species_id = sp.species_id
                    assigned = True
                    break
            if not assigned:
                sp = ConceptSpecies(
                    species_id=self._next_species_id,
                    representative=dag.clone(),
                    member_indices=[idx],
                )
                self._next_species_id += 1
                dag.species_id = sp.species_id
                self.species.append(sp)

        self.species = [sp for sp in self.species if sp.member_indices]
        for sp in self.species:
            rep_idx = rng.choice(sp.member_indices)
            sp.representative = population[rep_idx].clone()

        if len(self.species) < self.cfg.target_species:
            self.threshold -= self.cfg.compat_threshold_step
        elif len(self.species) > self.cfg.target_species:
            self.threshold += self.cfg.compat_threshold_step
        self.threshold = _clamp(
            self.threshold,
            self.cfg.compat_threshold_min,
            self.cfg.compat_threshold_max,
        )
        return self.species

    def state_dict(self) -> dict[str, Any]:
        return {
            "threshold": float(self.threshold),
            "next_species_id": int(self._next_species_id),
            "species": [
                {
                    "species_id": int(sp.species_id),
                    "representative": sp.representative.to_dict(),
                    "member_indices": list(sp.member_indices),
                }
                for sp in self.species
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.threshold = float(state.get("threshold", self.cfg.compat_threshold))
        self._next_species_id = int(state.get("next_species_id", 0))
        loaded: list[ConceptSpecies] = []
        for sp_data in state.get("species", ()):
            rep = sp_data["representative"]
            rep_dag = ConceptDAG.from_dict(rep) if isinstance(rep, dict) else rep.clone()
            loaded.append(
                ConceptSpecies(
                    species_id=int(sp_data["species_id"]),
                    representative=rep_dag,
                    member_indices=[int(i) for i in sp_data.get("member_indices", ())],
                )
            )
        self.species = loaded


# Alias matching efe_picbreeder.cppn.neat.Speciator
Speciator = ConceptSpeciator


def reproduce_population(
    population: Sequence[ConceptDAG],
    scores: Sequence[float],
    parent_indices: Sequence[int],
    pop_size: int,
    tracker: ConceptInnovationTracker,
    lexicon: AtomicLexicon,
    rng: random.Random,
    *,
    macro_library: MacroLibrary | None = None,
    config: ConceptDAGConfig | None = None,
    generation: int | None = None,
    elite_pool_indices: Sequence[int] | None = None,
    reset_tracker: bool = True,
) -> list[ConceptDAG]:
    """Generate the next ``ConceptDAG`` population via elitism, intra-species crossover & mutation."""
    if not parent_indices:
        raise ValueError("parent_indices must be non-empty.")

    cfg = config or ConceptDAGConfig()
    if reset_tracker:
        tracker.reset_generation()

    next_gen = (
        max((population[i].generation for i in parent_indices), default=0) + 1
        if generation is None
        else int(generation)
    )
    next_pop: list[ConceptDAG] = []

    elite_candidates = list(parent_indices if elite_pool_indices is None else elite_pool_indices)
    sorted_elites = sorted(elite_candidates, key=lambda i: scores[i], reverse=True)
    num_elites = min(cfg.elitism, len(sorted_elites), pop_size)
    for idx in sorted_elites[:num_elites]:
        parent = population[idx]
        elite = parent.clone(
            new_genome_id=tracker.next_genome_id(),
            parents=(parent.genome_id,),
            generation=next_gen,
            is_burst_refined=False,
        )
        setattr(elite, "_is_elitism_clone", True)  # an unmutated copy, for the lineage tracker of the engine
        next_pop.append(elite)

    by_species: dict[int, list[int]] = {}
    for idx in parent_indices:
        by_species.setdefault(population[idx].species_id, []).append(idx)

    while len(next_pop) < pop_size:
        i1 = rng.choice(parent_indices)
        p1 = population[i1]
        if len(parent_indices) > 1 and rng.random() < cfg.crossover_rate:
            same_sp = [j for j in by_species.get(p1.species_id, ()) if j != i1]
            if same_sp:
                i2 = rng.choice(same_sp)
            else:
                others = [j for j in parent_indices if j != i1]
                i2 = rng.choice(others)
            child = crossover(
                p1,
                population[i2],
                rng,
                tracker,
                score_a=float(scores[i1]),
                score_b=float(scores[i2]),
                generation=next_gen,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
                legacy_operators=cfg.legacy_operators,
            )
        else:
            child = p1.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(p1.genome_id,),
                generation=next_gen,
                is_burst_refined=False,
            )
        mutate_dag(child, rng, tracker, lexicon, macro_library=macro_library, config=cfg)
        next_pop.append(child)

    return next_pop


# ---------------------------------------------------------------------------
# Surgical Localized Edit (Phase 5 Compositional UFR) & Burst Rebase Helper
# ---------------------------------------------------------------------------


def localized_subdag_edit(
    dag: ConceptDAG,
    target_node_id: int,
    new_symbol_id: str | None,
    *,
    new_macro_id: str | None = None,
    new_modifier_weight: float | None = None,
    tracker: ConceptInnovationTracker | None = None,
) -> ConceptDAG:
    """Apply a clean surgical single-node edit for Phase 5 continual-edit retention tests.

    Returns a cloned ``ConceptDAG`` identical to ``dag`` in every node, edge,
    innovation ID, and sibling sub-DAG except ``target_node_id``, whose ``symbol_id``
    (and optional ``macro_id`` / ``modifier_weight``) is updated cleanly in isolation.
    """
    if target_node_id not in dag.nodes:
        raise KeyError(f"target_node_id={target_node_id} not found in ConceptDAG {dag.genome_id}.")
    if dag.nodes[target_node_id].kind == ConceptNodeKind.ROOT:
        raise ValueError("Cannot apply localized_subdag_edit to the ROOT node.")

    new_gid = tracker.next_genome_id() if tracker is not None else dag.genome_id
    edited = dag.clone(
        new_genome_id=new_gid,
        parents=(dag.genome_id,),
        generation=dag.generation + 1,
    )
    node = edited.nodes[target_node_id]
    if node.kind == ConceptNodeKind.MACRO_CALL:
        if new_macro_id is not None:
            node.macro_id = str(new_macro_id)
        elif new_symbol_id is not None:
            node.macro_id = str(new_symbol_id)
    else:
        node.symbol_id = new_symbol_id
    if new_modifier_weight is not None:
        node.modifier_weight = round(_clamp(float(new_modifier_weight), 0.0, 1.0), 3)
    return edited


def rebase_dag_to_tracker(
    dag: ConceptDAG,
    outer_tracker: ConceptInnovationTracker,
) -> ConceptDAG:
    """Remap node IDs (except ``ROOT``) and edge innovations onto ``outer_tracker`` cleanly."""
    rid = dag.root_id
    node_map: dict[int, int] = {rid: ROOT_NODE_ID}
    for nid in sorted(dag.nodes.keys()):
        if nid == rid:
            continue
        node_map[nid] = outer_tracker.next_node_id()

    new_nodes: dict[int, ConceptNode] = {}
    for old_nid, node in dag.nodes.items():
        new_nid = node_map[old_nid]
        cloned = node.clone()
        cloned.node_id = new_nid
        new_nodes[new_nid] = cloned

    new_edges: dict[int, ConceptEdge] = {}
    for eid in sorted(dag.edges.keys()):
        e = dag.edges[eid]
        u_new = node_map[e.in_id]
        v_new = node_map[e.out_id]
        innov = outer_tracker.get_edge_innovation(u_new, v_new, e.role)
        while innov in new_edges:
            innov = outer_tracker._next_innovation
            outer_tracker._next_innovation += 1
        new_edges[innov] = ConceptEdge(
            in_id=u_new,
            out_id=v_new,
            role=e.role,
            innovation=innov,
            enabled=e.enabled,
        )

    return ConceptDAG(
        genome_id=outer_tracker.next_genome_id(),
        nodes=new_nodes,
        edges=new_edges,
        parents=dag.parents,
        generation=dag.generation,
        ancestry_tags=set(dag.ancestry_tags),
        is_burst_refined=dag.is_burst_refined,
        species_id=-1,
    )


__all__ = [
    "ConceptDAG",
    "ConceptDAGConfig",
    "ConceptEdge",
    "ConceptInnovationTracker",
    "ConceptNode",
    "ConceptNodeKind",
    "ConceptSpeciator",
    "ConceptSpecies",
    "IDENTITY_SYMBOL_ID",
    "LEAF_KINDS",
    "ROOT_NODE_ID",
    "Speciator",
    "create_initial_dag",
    "crossover",
    "localized_subdag_edit",
    "mutate_add_branch",
    "mutate_dag",
    "mutate_insert_macro",
    "mutate_salience",
    "mutate_split_edge",
    "mutate_swap_primitive",
    "mutate_toggle_or_prune",
    "rebase_dag_to_tracker",
    "reproduce_population",
    "structural_distance",
    "validate_dag_invariants",
]

"""Zero-Template Executable Program AST-DAG Genome, NEAT Operators & Stitch Macros.

Implements Track 2B (``Substrate B2`` from ``00_MASTER_RESEARCH_PLAN.md`` §5.2 Phase 6):
- ZERO natural-language string literals, ZERO English words, ZERO comments in genomes.
- Pure typed mathematical / algorithmic / cellular-pattern / symbolic-sequence operations
  over bounded registers/grids with continuous mutable numeric parameters ``theta_const``.
- Strict NEAT DAG invariants:
  * Acyclic across ALL stored edges (enabled + disabled);
  * Zero duplicate ``(in_id, out_id)`` edges across ALL stored edges;
  * Zero ``OUTPUT -> *`` outgoing edges and zero ``* -> LEAF`` incoming edges;
  * Bounded graph size (default ``max_nodes=24``, ``max_depth=6``).
- Phenotype-preserving NEAT complexification:
  * ``mutate_split_edge`` (inserting neutral ``IDENTITY`` with ``weight=1.0`` so execution
    is bit-for-bit preserved on insertion);
  * ``mutate_add_branch`` (typed unary/binary/ternary or DAG-sharing reuse branch);
  * ``mutate_const`` (smooth continuous Gaussian sweeps over ``theta_const``);
  * ``mutate_op`` (arity-preserving operator mutation / IDENTITY articulation);
  * ``mutate_insert_macro`` (inserting ``Stitch``-extracted ``MACRO_CALL`` sub-ASTs);
  * ``mutate_toggle_or_prune``, ``crossover``, ``structural_distance``, ``Speciator``;
  * ``extract_ast_macros``, ``rewrite_ast_with_macros`` (exact lossless execution parity),
    and ``edit_ast_module`` (localized surgical edit for continual-edit tests).
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence

OUTPUT_NODE_ID: int = 0


class ProgramOp(str, Enum):
    """Pure typed mathematical / algorithmic / cellular-pattern operations (zero prose)."""

    # 0-ary leaves (cannot have incoming edges)
    INPUT_T = "INPUT_T"
    INPUT_X = "INPUT_X"
    INPUT_Y = "INPUT_Y"
    CONST = "CONST"

    # 1-ary unary operations
    IDENTITY = "IDENTITY"
    SIN = "SIN"
    COS = "COS"
    ABS = "ABS"
    FOLD_SUM = "FOLD_SUM"
    SHIFT_STEP = "SHIFT_STEP"
    MIRROR_SYM = "MIRROR_SYM"

    # 2-ary binary operations
    ADD = "ADD"
    SUB = "SUB"
    MUL = "MUL"
    MOD_SAFE = "MOD_SAFE"

    # 3-ary conditional operation
    IF_GT = "IF_GT"

    # Callable Stitch-extracted sub-AST macro (0..2 args)
    MACRO_CALL = "MACRO_CALL"

    # Root output sink (cannot have outgoing edges)
    OUTPUT = "OUTPUT"


LEAF_OPS: frozenset[ProgramOp] = frozenset(
    {ProgramOp.INPUT_T, ProgramOp.INPUT_X, ProgramOp.INPUT_Y, ProgramOp.CONST}
)
INPUT_OPS: tuple[ProgramOp, ...] = (
    ProgramOp.INPUT_T,
    ProgramOp.INPUT_X,
    ProgramOp.INPUT_Y,
)
UNARY_OPS: tuple[ProgramOp, ...] = (
    ProgramOp.IDENTITY,
    ProgramOp.SIN,
    ProgramOp.COS,
    ProgramOp.ABS,
    ProgramOp.FOLD_SUM,
    ProgramOp.SHIFT_STEP,
    ProgramOp.MIRROR_SYM,
)
NON_IDENTITY_UNARY_OPS: tuple[ProgramOp, ...] = (
    ProgramOp.SIN,
    ProgramOp.COS,
    ProgramOp.ABS,
    ProgramOp.FOLD_SUM,
    ProgramOp.SHIFT_STEP,
    ProgramOp.MIRROR_SYM,
)
BINARY_OPS: tuple[ProgramOp, ...] = (
    ProgramOp.ADD,
    ProgramOp.SUB,
    ProgramOp.MUL,
    ProgramOp.MOD_SAFE,
)
COMMUTATIVE_OPS: frozenset[ProgramOp] = frozenset({ProgramOp.ADD, ProgramOp.MUL})
TERNARY_OPS: tuple[ProgramOp, ...] = (ProgramOp.IF_GT,)

OP_ARITY: dict[ProgramOp, int] = {
    ProgramOp.INPUT_T: 0,
    ProgramOp.INPUT_X: 0,
    ProgramOp.INPUT_Y: 0,
    ProgramOp.CONST: 0,
    ProgramOp.IDENTITY: 1,
    ProgramOp.SIN: 1,
    ProgramOp.COS: 1,
    ProgramOp.ABS: 1,
    ProgramOp.FOLD_SUM: 1,
    ProgramOp.SHIFT_STEP: 1,
    ProgramOp.MIRROR_SYM: 1,
    ProgramOp.ADD: 2,
    ProgramOp.SUB: 2,
    ProgramOp.MUL: 2,
    ProgramOp.MOD_SAFE: 2,
    ProgramOp.IF_GT: 3,
    ProgramOp.MACRO_CALL: 2,
    ProgramOp.OUTPUT: 1,
}

ROLE_ORDER: dict[str, int] = {
    "arg0": 0,
    "cond": 0,
    "arg_0": 0,
    "arg1": 1,
    "then": 1,
    "arg_1": 1,
    "arg2": 2,
    "else": 2,
    "arg_2": 2,
    "out": 0,
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _qfloat(val: float, decimals: int = 3) -> float:
    if not math.isfinite(val):
        return 0.0
    return round(float(val), decimals)


def edge_sort_key(edge: "ProgramEdge") -> tuple[int, str, int, int]:
    """Deterministic ordering key for incoming edges of an AST node."""
    return (
        ROLE_ORDER.get(edge.role, 99),
        edge.role,
        int(edge.innovation),
        int(edge.in_id),
    )


# ---------------------------------------------------------------------------
# Node, Edge, Innovation Tracker, and ProgramAST Genome
# ---------------------------------------------------------------------------


@dataclass
class ProgramNode:
    """Single typed mathematical / algorithmic AST node."""

    node_id: int
    op: ProgramOp
    const_val: float = 1.0
    macro_id: str | None = None

    def clone(self) -> "ProgramNode":
        return ProgramNode(
            node_id=int(self.node_id),
            op=self.op,
            const_val=float(self.const_val),
            macro_id=self.macro_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "op": self.op.value,
            "const_val": float(self.const_val),
            "macro_id": self.macro_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgramNode":
        return cls(
            node_id=int(data["node_id"]),
            op=ProgramOp(str(data["op"])),
            const_val=float(data.get("const_val", 1.0)),
            macro_id=None if data.get("macro_id") is None else str(data["macro_id"]),
        )


@dataclass
class ProgramEdge:
    """Single directed weighted edge (bottom-up toward ``OUTPUT``)."""

    in_id: int
    out_id: int
    role: str
    innovation: int
    weight: float = 1.0
    enabled: bool = True

    def clone(self) -> "ProgramEdge":
        return ProgramEdge(
            in_id=int(self.in_id),
            out_id=int(self.out_id),
            role=str(self.role),
            innovation=int(self.innovation),
            weight=float(self.weight),
            enabled=bool(self.enabled),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_id": int(self.in_id),
            "out_id": int(self.out_id),
            "role": str(self.role),
            "innovation": int(self.innovation),
            "weight": float(self.weight),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgramEdge":
        return cls(
            in_id=int(data["in_id"]),
            out_id=int(data["out_id"]),
            role=str(data["role"]),
            innovation=int(data["innovation"]),
            weight=float(data.get("weight", 1.0)),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass(frozen=True)
class ContinuousParamRef:
    """Reference to an active continuous numeric parameter in ``theta_const``."""

    kind: str  # "const_node" or "edge_weight"
    target_id: int  # node_id (for const_node) or edge innovation (for edge_weight)
    value: float


class ProgramInnovationTracker:
    """NEAT historical-marking tracker for ProgramAST edges, splits, nodes, and genomes."""

    def __init__(self, initial_node_id: int = 1) -> None:
        if initial_node_id <= OUTPUT_NODE_ID:
            raise ValueError(f"initial_node_id must be > OUTPUT_NODE_ID ({OUTPUT_NODE_ID}).")
        self._next_innovation: int = 0
        self._next_node_id: int = int(initial_node_id)
        self._next_genome_id: int = 0
        self._gen_edge_innovs: dict[tuple[int, int, str], int] = {}
        self._gen_split_innovs: dict[int, tuple[int, int, int]] = {}

    def reset_generation(self) -> None:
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

    def get_edge_innovation(self, in_id: int, out_id: int, role: str = "arg0") -> int:
        key = (int(in_id), int(out_id), str(role))
        if key not in self._gen_edge_innovs:
            self._gen_edge_innovs[key] = self._next_innovation
            self._next_innovation += 1
        return self._gen_edge_innovs[key]

    def get_split_innovation(self, edge_innovation: int) -> tuple[int, int, int]:
        ei = int(edge_innovation)
        if ei not in self._gen_split_innovs:
            new_nid = self._next_node_id
            self._next_node_id += 1
            innov_in = self._next_innovation
            self._next_innovation += 1
            innov_out = self._next_innovation
            self._next_innovation += 1
            self._gen_split_innovs[ei] = (new_nid, innov_in, innov_out)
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
class ProgramAST:
    """Pure typed executable Program AST-DAG genome with continuous ``theta_const``."""

    genome_id: int
    nodes: dict[int, ProgramNode]
    edges: dict[int, ProgramEdge]  # keyed by edge.innovation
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
    def output_id(self) -> int:
        if OUTPUT_NODE_ID in self.nodes and self.nodes[OUTPUT_NODE_ID].op == ProgramOp.OUTPUT:
            return OUTPUT_NODE_ID
        for nid, node in self.nodes.items():
            if node.op == ProgramOp.OUTPUT:
                return nid
        raise ValueError(f"ProgramAST {self.genome_id} has no OUTPUT node.")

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
    ) -> "ProgramAST":
        return ProgramAST(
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

    def enabled_edges(self) -> list[ProgramEdge]:
        return [e for e in self.edges.values() if e.enabled]

    def has_edge(self, in_id: int, out_id: int) -> bool:
        for e in self.edges.values():
            if e.in_id == in_id and e.out_id == out_id:
                return True
        return False

    def incoming_edges(self, node_id: int, *, enabled_only: bool = True) -> list[ProgramEdge]:
        edges = [
            e
            for e in self.edges.values()
            if e.out_id == node_id and (not enabled_only or e.enabled)
        ]
        edges.sort(key=edge_sort_key)
        return edges

    def outgoing_edges(self, node_id: int, *, enabled_only: bool = True) -> list[ProgramEdge]:
        edges = [
            e
            for e in self.edges.values()
            if e.in_id == node_id and (not enabled_only or e.enabled)
        ]
        edges.sort(key=edge_sort_key)
        return edges

    def creates_cycle(self, in_id: int, out_id: int) -> bool:
        """Check cycle creation across ALL stored edges (enabled + disabled)."""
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
                    ready.append(v)
                    ready.sort()

        if len(order) != len(self.nodes):
            raise RuntimeError(f"Directed cycle detected in ProgramAST {self.genome_id}!")
        return order

    def topological_depths(self, *, enabled_only: bool = True) -> dict[int, int]:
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
        return max(self.topological_depths(enabled_only=True).values(), default=0)

    def all_edges_depth(self) -> int:
        return max(self.topological_depths(enabled_only=False).values(), default=0)

    def would_exceed_depth(
        self,
        extra_edges: Sequence[tuple[int, int]],
        max_depth: int,
        *,
        extra_node_ids: Iterable[int] = (),
        ignore_edge_innovations: set[int] | None = None,
    ) -> bool:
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
        """Return all node IDs backward-reachable from ``OUTPUT`` via enabled edges."""
        oid = self.output_id
        in_adj: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        for e in self.edges.values():
            if e.enabled and e.in_id in self.nodes and e.out_id in self.nodes:
                in_adj[e.out_id].append(e.in_id)

        active: set[int] = {oid}
        queue: deque[int] = deque([oid])
        while queue:
            curr = queue.popleft()
            for pred in in_adj.get(curr, ()):
                if pred not in active:
                    active.add(pred)
                    queue.append(pred)
        return active

    def active_const_params(self, *, include_edge_weights: bool = True) -> list[ContinuousParamRef]:
        """Return all active continuous numeric parameters ``theta_const`` feeding ``OUTPUT``."""
        active = self.active_node_ids()
        refs: list[ContinuousParamRef] = []
        for nid in sorted(active):
            node = self.nodes[nid]
            if node.op == ProgramOp.CONST:
                refs.append(ContinuousParamRef("const_node", nid, float(node.const_val)))
        if include_edge_weights:
            for eid in sorted(self.edges.keys()):
                e = self.edges[eid]
                if e.enabled and e.in_id in active and e.out_id in active:
                    refs.append(ContinuousParamRef("edge_weight", eid, float(e.weight)))
        return refs

    def with_param_value(self, ref: ContinuousParamRef, new_value: float) -> "ProgramAST":
        """Non-mutating clone with continuous parameter ``ref`` set to ``new_value``."""
        cloned = self.clone()
        if ref.kind == "const_node":
            if ref.target_id not in cloned.nodes:
                raise KeyError(f"CONST node {ref.target_id} not found.")
            cloned.nodes[ref.target_id].const_val = _clamp(float(new_value), -8.0, 8.0)
        elif ref.kind == "edge_weight":
            if ref.target_id not in cloned.edges:
                raise KeyError(f"Edge innovation {ref.target_id} not found.")
            cloned.edges[ref.target_id].weight = _clamp(float(new_value), -4.0, 4.0)
        else:
            raise ValueError(f"Unknown param ref kind: {ref.kind!r}")
        return cloned

    def structural_hash(self) -> str:
        """Deterministic O(|V|+|E|) structural hash over the active subgraph (DAG-aware via REF)."""
        active = self.active_node_ids()
        in_adj: dict[int, list[ProgramEdge]] = {}
        for e in self.edges.values():
            if e.enabled and e.in_id in active and e.out_id in active:
                in_adj.setdefault(e.out_id, []).append(e)
        for lst in in_adj.values():
            lst.sort(key=edge_sort_key)

        local_map: dict[int, int] = {}

        def _sig(nid: int) -> Any:
            if nid in local_map:
                return ("REF", local_map[nid])
            lid = len(local_map)
            local_map[nid] = lid
            node = self.nodes[nid]
            c_q = _qfloat(node.const_val, 3) if node.op in (ProgramOp.CONST, ProgramOp.SHIFT_STEP) else 0.0
            children = tuple(
                (e.role, _qfloat(e.weight, 3), _sig(e.in_id)) for e in in_adj.get(nid, ())
            )
            return (node.op.value, c_q, node.macro_id, children)

        raw = repr(_sig(self.output_id)).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": int(self.genome_id),
            "parents": [int(p) for p in self.parents],
            "generation": int(self.generation),
            "ancestry_tags": sorted(str(t) for t in self.ancestry_tags),
            "is_burst_refined": bool(self.is_burst_refined),
            "species_id": int(self.species_id),
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes.keys())],
            "edges": [self.edges[eid].to_dict() for eid in sorted(self.edges.keys())],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgramAST":
        nodes = {int(nd["node_id"]): ProgramNode.from_dict(nd) for nd in data.get("nodes", ())}
        edges = {int(ed["innovation"]): ProgramEdge.from_dict(ed) for ed in data.get("edges", ())}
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


def validate_program_ast(
    ast: ProgramAST,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
    check_all_edges_depth: bool = True,
) -> None:
    """Assert all strict Track-2B ProgramAST structural & purity invariants."""
    if len(ast.nodes) > max_nodes:
        raise AssertionError(
            f"ProgramAST {ast.genome_id} has {len(ast.nodes)} nodes > max_nodes={max_nodes}."
        )

    outputs = [nid for nid, n in ast.nodes.items() if n.op == ProgramOp.OUTPUT]
    if len(outputs) != 1:
        raise AssertionError(
            f"ProgramAST {ast.genome_id} must have exactly 1 OUTPUT node, found {len(outputs)}."
        )

    for nid, node in ast.nodes.items():
        if node.node_id != nid:
            raise AssertionError(f"Node key {nid} != node.node_id {node.node_id}.")
        if not isinstance(node.op, ProgramOp):
            raise AssertionError(f"Invalid op type {node.op!r} on node {nid}.")
        if not math.isfinite(node.const_val):
            raise AssertionError(f"Non-finite const_val {node.const_val} on node {nid}.")
        if node.op == ProgramOp.MACRO_CALL and not node.macro_id:
            raise AssertionError(f"MACRO_CALL node {nid} missing macro_id.")

    seen_pairs: set[tuple[int, int]] = set()
    in_deg: dict[int, int] = {nid: 0 for nid in ast.nodes}
    out_adj: dict[int, list[int]] = {nid: [] for nid in ast.nodes}
    preds: dict[int, list[int]] = {nid: [] for nid in ast.nodes}

    for eid, edge in ast.edges.items():
        if edge.innovation != eid:
            raise AssertionError(f"Edge key {eid} != edge.innovation {edge.innovation}.")
        if edge.in_id not in ast.nodes or edge.out_id not in ast.nodes:
            raise AssertionError(f"Edge {eid} ({edge.in_id}->{edge.out_id}) references missing node.")
        if not math.isfinite(edge.weight):
            raise AssertionError(f"Non-finite edge weight {edge.weight} on edge {eid}.")
        if ast.nodes[edge.in_id].op == ProgramOp.OUTPUT:
            raise AssertionError(f"Forbidden OUTPUT->* edge ({edge.in_id}->{edge.out_id}).")
        if ast.nodes[edge.out_id].op in LEAF_OPS:
            raise AssertionError(f"Forbidden *->LEAF edge ({edge.in_id}->{edge.out_id}).")
        pair = (edge.in_id, edge.out_id)
        if pair in seen_pairs:
            raise AssertionError(f"Duplicate edge {pair} in ProgramAST {ast.genome_id}.")
        seen_pairs.add(pair)
        out_adj[edge.in_id].append(edge.out_id)
        preds[edge.out_id].append(edge.in_id)
        in_deg[edge.out_id] += 1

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

    if visited != len(ast.nodes):
        raise AssertionError(f"Directed cycle detected in ProgramAST {ast.genome_id}.")

    if check_all_edges_depth:
        d_all = max(depths_all.values(), default=0)
        if d_all > max_depth:
            raise AssertionError(
                f"ProgramAST {ast.genome_id} all-edge depth {d_all} > max_depth={max_depth}."
            )
    else:
        d_en = ast.max_depth
        if d_en > max_depth:
            raise AssertionError(
                f"ProgramAST {ast.genome_id} enabled depth {d_en} > max_depth={max_depth}."
            )

    # Enforce operator arity caps and single-occupancy role uniqueness over enabled edges
    enabled_in_by_node: dict[int, list[ProgramEdge]] = {nid: [] for nid in ast.nodes}
    for edge in ast.edges.values():
        if edge.enabled:
            enabled_in_by_node[edge.out_id].append(edge)

    for nid, en_inc in enabled_in_by_node.items():
        op = ast.nodes[nid].op
        if op == ProgramOp.OUTPUT:
            if len(en_inc) > 2:
                raise AssertionError(
                    f"ProgramAST {ast.genome_id} OUTPUT node {nid} has {len(en_inc)} enabled edges > arity 2."
                )
            continue
        if op != ProgramOp.MACRO_CALL:
            max_ar = OP_ARITY[op]
            if len(en_inc) > max_ar:
                raise AssertionError(
                    f"ProgramAST {ast.genome_id} node {nid} ({op.value}) has {len(en_inc)} enabled edges > arity {max_ar}."
                )
        roles = [e.role for e in en_inc]
        if len(roles) != len(set(roles)):
            raise AssertionError(
                f"ProgramAST {ast.genome_id} node {nid} ({op.value}) has duplicate enabled roles: {roles}."
            )


def _can_enable_edge_ast(ast: ProgramAST, edge: ProgramEdge) -> bool:
    """Return True iff enabling ``edge`` preserves operator arity and role uniqueness on ``edge.out_id``."""
    out_node = ast.nodes.get(edge.out_id)
    if out_node is None or out_node.op in LEAF_OPS:
        return False
    inc = [
        e
        for e in ast.incoming_edges(edge.out_id, enabled_only=True)
        if e.innovation != edge.innovation
    ]
    if out_node.op == ProgramOp.OUTPUT:
        return len(inc) < 2
    used_roles = {e.role for e in inc}
    if edge.role in used_roles:
        return False
    if out_node.op == ProgramOp.MACRO_CALL:
        return True
    return len(inc) < OP_ARITY[out_node.op]


# ---------------------------------------------------------------------------
# Seed Initialization & NEAT Mutation / Crossover / Speciation Operators
# ---------------------------------------------------------------------------


def _add_edge(
    ast: ProgramAST,
    in_id: int,
    out_id: int,
    role: str,
    tracker: ProgramInnovationTracker,
    *,
    weight: float = 1.0,
    enabled: bool = True,
) -> ProgramEdge:
    innov = tracker.get_edge_innovation(in_id, out_id, role)
    while innov in ast.edges:
        innov = tracker._next_innovation
        tracker._next_innovation += 1
    edge = ProgramEdge(
        in_id=int(in_id),
        out_id=int(out_id),
        role=str(role),
        innovation=int(innov),
        weight=_qfloat(_clamp(weight, -4.0, 4.0), 3),
        enabled=bool(enabled),
    )
    ast.edges[edge.innovation] = edge
    return edge


def _sample_const_val(rng: random.Random) -> float:
    """Sample a clean non-zero continuous numeric constant in [-4, 4]."""
    val = rng.uniform(0.35, 3.25)
    if rng.random() < 0.35:
        val = -val
    return _qfloat(val, 2)


def create_initial_program_ast(
    tracker: ProgramInnovationTracker,
    rng: random.Random,
    *,
    generation: int = 0,
    max_nodes: int = 24,
    max_depth: int = 6,
) -> ProgramAST:
    """Create a minimal, non-degenerate executable seed ProgramAST (8–11 nodes, depth 3–4).

    Always includes at least two spatial/temporal coordinate inputs and two continuous
    ``CONST`` parameters so initial programs produce structured non-constant patterns
    and immediately support continuous ``theta_const`` sweeps.
    """
    ast = ProgramAST(
        genome_id=tracker.next_genome_id(),
        nodes={OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT, 1.0, None)},
        edges={},
        parents=(),
        generation=int(generation),
        ancestry_tags=set(),
        is_burst_refined=False,
    )

    # Branch 1: u1 = unary_op(MUL(in_a, c1))
    in_ops = list(INPUT_OPS)
    rng.shuffle(in_ops)
    in1_id = tracker.next_node_id()
    c1_id = tracker.next_node_id()
    b1_id = tracker.next_node_id()
    u1_id = tracker.next_node_id()

    ast.nodes[in1_id] = ProgramNode(in1_id, in_ops[0], 1.0)
    ast.nodes[c1_id] = ProgramNode(c1_id, ProgramOp.CONST, _sample_const_val(rng))
    b1_op = rng.choice((ProgramOp.MUL, ProgramOp.ADD, ProgramOp.MOD_SAFE))
    ast.nodes[b1_id] = ProgramNode(b1_id, b1_op, 1.0)
    u1_op = rng.choice(NON_IDENTITY_UNARY_OPS)
    u1_c = float(rng.choice((-2, -1, 1, 2))) if u1_op == ProgramOp.SHIFT_STEP else 1.0
    ast.nodes[u1_id] = ProgramNode(u1_id, u1_op, u1_c)

    _add_edge(ast, in1_id, b1_id, "arg0", tracker, weight=1.0)
    _add_edge(ast, c1_id, b1_id, "arg1", tracker, weight=1.0)
    _add_edge(ast, b1_id, u1_id, "arg0", tracker, weight=1.0)

    # Branch 2: u2 = unary_op(bin_op(in_b, c2))
    in2_id = tracker.next_node_id()
    c2_id = tracker.next_node_id()
    b2_id = tracker.next_node_id()
    ast.nodes[in2_id] = ProgramNode(in2_id, in_ops[1], 1.0)
    ast.nodes[c2_id] = ProgramNode(c2_id, ProgramOp.CONST, _sample_const_val(rng))
    b2_op = rng.choice(BINARY_OPS)
    ast.nodes[b2_id] = ProgramNode(b2_id, b2_op, 1.0)
    _add_edge(ast, in2_id, b2_id, "arg0", tracker, weight=1.0)
    _add_edge(ast, c2_id, b2_id, "arg1", tracker, weight=1.0)

    branch2_tip = b2_id
    if rng.random() < 0.70 and len(ast.nodes) + 2 <= max_nodes:
        u2_id = tracker.next_node_id()
        u2_op = rng.choice(NON_IDENTITY_UNARY_OPS)
        u2_c = float(rng.choice((-2, -1, 1, 2))) if u2_op == ProgramOp.SHIFT_STEP else 1.0
        ast.nodes[u2_id] = ProgramNode(u2_id, u2_op, u2_c)
        _add_edge(ast, b2_id, u2_id, "arg0", tracker, weight=1.0)
        branch2_tip = u2_id

    # Combine branches via binary op or IF_GT into OUTPUT
    comb_id = tracker.next_node_id()
    if rng.random() < 0.25 and len(ast.nodes) + 2 <= max_nodes:
        in3_id = tracker.next_node_id()
        ast.nodes[in3_id] = ProgramNode(in3_id, in_ops[2], 1.0)
        ast.nodes[comb_id] = ProgramNode(comb_id, ProgramOp.IF_GT, 1.0)
        _add_edge(ast, in3_id, comb_id, "cond", tracker, weight=1.0)
        _add_edge(ast, u1_id, comb_id, "then", tracker, weight=1.0)
        _add_edge(ast, branch2_tip, comb_id, "else", tracker, weight=1.0)
    else:
        comb_op = rng.choice((ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.MOD_SAFE))
        ast.nodes[comb_id] = ProgramNode(comb_id, comb_op, 1.0)
        _add_edge(ast, u1_id, comb_id, "arg0", tracker, weight=1.0)
        _add_edge(ast, branch2_tip, comb_id, "arg1", tracker, weight=1.0)

    _add_edge(ast, comb_id, OUTPUT_NODE_ID, "out", tracker, weight=1.0)
    validate_program_ast(ast, max_nodes=max_nodes, max_depth=max_depth)
    return ast


def create_random_matched_program_ast(
    tracker: ProgramInnovationTracker,
    rng: random.Random,
    *,
    target_nodes: int = 12,
    max_nodes: int = 24,
    max_depth: int = 6,
    generation: int = 0,
) -> ProgramAST:
    """Create a matched-node / matched-depth random executable AST (zero evolution null)."""
    ast = create_initial_program_ast(
        tracker, rng, generation=generation, max_nodes=max_nodes, max_depth=max_depth
    )
    cap_nodes = min(max_nodes, max(len(ast.nodes), int(target_nodes)))
    attempts = 0
    while len(ast.nodes) < cap_nodes and attempts < 24:
        attempts += 1
        if rng.random() < 0.50:
            if mutate_split_edge(ast, rng, tracker, max_nodes=cap_nodes, max_depth=max_depth):
                # Articulate inserted IDENTITY into a random non-identity op for random null
                id_nodes = [n for n in ast.nodes.values() if n.op == ProgramOp.IDENTITY]
                if id_nodes:
                    nd = rng.choice(id_nodes)
                    nd.op = rng.choice(NON_IDENTITY_UNARY_OPS)
                    if nd.op == ProgramOp.SHIFT_STEP:
                        nd.const_val = float(rng.choice((-2, -1, 1, 2)))
        else:
            mutate_add_branch(ast, rng, tracker, max_nodes=cap_nodes, max_depth=max_depth)
    validate_program_ast(ast, max_nodes=max_nodes, max_depth=max_depth)
    return ast


def mutate_split_edge(
    ast: ProgramAST,
    rng: random.Random,
    tracker: ProgramInnovationTracker,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
    preserve_phenotype: bool = True,
) -> bool:
    """NEAT ``add_node`` analog: split enabled edge ``u -> v`` with neutral ``IDENTITY``.

    When ``preserve_phenotype=True`` (default), inserts ``u --(w=1.0)--> IDENTITY --(w=edge.weight)--> v``
    so execution values are 100% bit-exact invariant on insertion!
    """
    if len(ast.nodes) >= max_nodes:
        return False

    candidates = list(ast.enabled_edges())
    if not candidates:
        return False
    rng.shuffle(candidates)

    for edge in candidates:
        new_nid, innov_in, innov_out = tracker.get_split_innovation(edge.innovation)
        if new_nid in ast.nodes or innov_in in ast.edges or innov_out in ast.edges:
            new_nid = tracker.next_node_id()
            innov_in = tracker.get_edge_innovation(edge.in_id, new_nid, "arg0")
            innov_out = tracker.get_edge_innovation(new_nid, edge.out_id, edge.role)
            while innov_in in ast.edges or innov_out in ast.edges or innov_in == innov_out:
                innov_in = tracker._next_innovation
                tracker._next_innovation += 1
                innov_out = tracker._next_innovation
                tracker._next_innovation += 1

        if ast.would_exceed_depth(
            extra_edges=((edge.in_id, new_nid), (new_nid, edge.out_id)),
            max_depth=max_depth,
            extra_node_ids=(new_nid,),
        ):
            continue

        new_op = ProgramOp.IDENTITY if preserve_phenotype else rng.choice(NON_IDENTITY_UNARY_OPS)
        new_const = (
            float(rng.choice((-2, -1, 1, 2)))
            if new_op == ProgramOp.SHIFT_STEP
            else 1.0
        )

        edge.enabled = False
        ast.nodes[new_nid] = ProgramNode(
            node_id=new_nid,
            op=new_op,
            const_val=new_const,
            macro_id=None,
        )
        ast.edges[innov_in] = ProgramEdge(
            in_id=edge.in_id,
            out_id=new_nid,
            role="arg0",
            innovation=innov_in,
            weight=1.0,
            enabled=True,
        )
        ast.edges[innov_out] = ProgramEdge(
            in_id=new_nid,
            out_id=edge.out_id,
            role=edge.role,
            innovation=innov_out,
            weight=float(edge.weight),
            enabled=True,
        )
        return True

    return False


def mutate_add_branch(
    ast: ProgramAST,
    rng: random.Random,
    tracker: ProgramInnovationTracker,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
) -> bool:
    """Attach a new mathematical branch or DAG-sharing reuse connection without cycles."""
    active = ast.active_node_ids()
    oid = ast.output_id

    # Mode 1 (55%): wrap an active non-OUTPUT edge with a fresh binary op + auxiliary leaf/reuse source
    if rng.random() < 0.55 and len(ast.nodes) + 2 <= max_nodes:
        en_edges = [e for e in ast.enabled_edges() if e.in_id in active and e.out_id in active]
        rng.shuffle(en_edges)
        for edge in en_edges:
            reuse_pool = [
                nid
                for nid in active
                if nid != oid and nid != edge.in_id and nid != edge.out_id
            ]
            use_reuse = bool(reuse_pool) and rng.random() < 0.45
            bin_nid = tracker.next_node_id()
            extra_nids: list[int] = [bin_nid]
            if use_reuse:
                aux_nid = rng.choice(reuse_pool)
            else:
                aux_nid = tracker.next_node_id()
                extra_nids.append(aux_nid)

            extra_edges = [
                (edge.in_id, bin_nid),
                (aux_nid, bin_nid),
                (bin_nid, edge.out_id),
            ]
            if len(ast.nodes) + len(extra_nids) > max_nodes:
                continue
            if ast.would_exceed_depth(
                extra_edges=extra_edges,
                max_depth=max_depth,
                extra_node_ids=extra_nids,
            ):
                continue

            if not use_reuse:
                if rng.random() < 0.60:
                    ast.nodes[aux_nid] = ProgramNode(aux_nid, ProgramOp.CONST, _sample_const_val(rng))
                else:
                    ast.nodes[aux_nid] = ProgramNode(aux_nid, rng.choice(INPUT_OPS), 1.0)
            bin_op = rng.choice(BINARY_OPS)
            ast.nodes[bin_nid] = ProgramNode(bin_nid, bin_op, 1.0)
            edge.enabled = False
            _add_edge(ast, edge.in_id, bin_nid, "arg0", tracker, weight=1.0)
            _add_edge(ast, aux_nid, bin_nid, "arg1", tracker, weight=1.0)
            _add_edge(ast, bin_nid, edge.out_id, edge.role, tracker, weight=float(edge.weight))
            return True

    # Mode 2 (25%): add a DAG-sharing edge to an under-filled binary/ternary node or OUTPUT
    targets = [
        nid
        for nid in active
        if ast.nodes[nid].op in (ProgramOp.ADD, ProgramOp.SUB, ProgramOp.MUL, ProgramOp.MOD_SAFE, ProgramOp.IF_GT, ProgramOp.OUTPUT)
    ]
    rng.shuffle(targets)
    sources = [nid for nid in active if nid != oid]
    rng.shuffle(sources)

    for dst in targets:
        dst_op = ast.nodes[dst].op
        inc = ast.incoming_edges(dst, enabled_only=True)
        max_ar = 2 if dst_op == ProgramOp.OUTPUT else OP_ARITY[dst_op]
        if len(inc) >= max_ar:
            continue
        used_roles = {e.role for e in inc}
        if dst_op == ProgramOp.IF_GT:
            role_opts = [r for r in ("cond", "then", "else") if r not in used_roles]
        elif dst_op == ProgramOp.OUTPUT:
            role_opts = ["out"]
        else:
            role_opts = [r for r in ("arg0", "arg1") if r not in used_roles]
        role = role_opts[0] if role_opts else f"arg{len(inc)}"

        for src in sources:
            if src == dst or ast.has_edge(src, dst) or ast.creates_cycle(src, dst):
                continue
            if ast.would_exceed_depth(extra_edges=((src, dst),), max_depth=max_depth):
                continue
            _add_edge(ast, src, dst, role, tracker, weight=_qfloat(rng.uniform(0.35, 1.0), 2))
            return True

    # Mode 3 (fallback): replace an edge into OUTPUT with a new IF_GT or binary combination
    if len(ast.nodes) + 2 <= max_nodes:
        out_edges = ast.incoming_edges(oid, enabled_only=True)
        if out_edges:
            e_out = rng.choice(out_edges)
            aux_nid = tracker.next_node_id()
            op_nid = tracker.next_node_id()
            if not ast.would_exceed_depth(
                extra_edges=((e_out.in_id, op_nid), (aux_nid, op_nid), (op_nid, oid)),
                max_depth=max_depth,
                extra_node_ids=(aux_nid, op_nid),
            ):
                ast.nodes[aux_nid] = ProgramNode(aux_nid, rng.choice(INPUT_OPS), 1.0)
                ast.nodes[op_nid] = ProgramNode(op_nid, rng.choice(BINARY_OPS), 1.0)
                e_out.enabled = False
                _add_edge(ast, e_out.in_id, op_nid, "arg0", tracker, weight=1.0)
                _add_edge(ast, aux_nid, op_nid, "arg1", tracker, weight=1.0)
                _add_edge(ast, op_nid, oid, e_out.role, tracker, weight=float(e_out.weight))
                return True

    return False


def mutate_const(
    ast: ProgramAST,
    rng: random.Random,
    *,
    const_rate: float = 0.65,
    const_sigma: float = 0.45,
    weight_rate: float = 0.30,
    weight_sigma: float = 0.25,
) -> bool:
    """Smooth Gaussian continuous mutation on ``CONST`` values and enabled edge weights."""
    changed = False
    active = ast.active_node_ids()

    const_nodes = [
        ast.nodes[nid]
        for nid in sorted(active)
        if ast.nodes[nid].op in (ProgramOp.CONST, ProgramOp.SHIFT_STEP)
    ]
    for node in const_nodes:
        if rng.random() < const_rate:
            if node.op == ProgramOp.SHIFT_STEP:
                node.const_val = float(rng.choice((-3, -2, -1, 1, 2, 3)))
            else:
                if rng.random() < 0.12:
                    node.const_val = _sample_const_val(rng)
                else:
                    delta = rng.gauss(0.0, const_sigma)
                    node.const_val = _qfloat(_clamp(node.const_val + delta, -8.0, 8.0), 2)
            changed = True

    en_edges = [e for e in ast.enabled_edges() if e.in_id in active and e.out_id in active]
    for edge in en_edges:
        if rng.random() < weight_rate:
            delta = rng.gauss(0.0, weight_sigma)
            edge.weight = _qfloat(_clamp(edge.weight + delta, -4.0, 4.0), 2)
            if abs(edge.weight) < 0.05:
                edge.weight = 0.25 if edge.weight >= 0 else -0.25
            changed = True

    if not changed and const_nodes:
        nd = rng.choice(const_nodes)
        if nd.op == ProgramOp.SHIFT_STEP:
            nd.const_val = float(rng.choice((-2, -1, 1, 2)))
        else:
            nd.const_val = _qfloat(_clamp(nd.const_val + rng.gauss(0.0, const_sigma), -8.0, 8.0), 2)
        changed = True

    return changed


def mutate_op(
    ast: ProgramAST,
    rng: random.Random,
    *,
    tracker: ProgramInnovationTracker | None = None,
    max_nodes: int = 24,
    max_depth: int = 6,
    guard_operands: bool = False,
) -> bool:
    """Mutate an active node's mathematical op within compatible arity (or articulate IDENTITY).

    With ``guard_operands`` an addition or a multiplication that has lost one input is not turned into a
    subtraction or a modulus, which need both.
    """
    active = ast.active_node_ids()
    oid = ast.output_id

    cands = [
        ast.nodes[nid]
        for nid in sorted(active)
        if nid != oid and ast.nodes[nid].op not in (ProgramOp.CONST, ProgramOp.MACRO_CALL)
    ]
    if not cands:
        return False

    # Prefer articulating IDENTITY nodes when present!
    id_nodes = [n for n in cands if n.op == ProgramOp.IDENTITY]
    node = rng.choice(id_nodes) if (id_nodes and rng.random() < 0.55) else rng.choice(cands)

    if node.op in INPUT_OPS:
        alts = [op for op in INPUT_OPS if op != node.op]
        node.op = rng.choice(alts)
        return True

    if node.op == ProgramOp.IDENTITY:
        # Articulate neutral IDENTITY into a unary op OR promote to binary op with fresh CONST
        if tracker is not None and len(ast.nodes) + 1 <= max_nodes and rng.random() < 0.35:
            c_nid = tracker.next_node_id()
            if not ast.would_exceed_depth(
                extra_edges=((c_nid, node.node_id),),
                max_depth=max_depth,
                extra_node_ids=(c_nid,),
            ):
                ast.nodes[c_nid] = ProgramNode(c_nid, ProgramOp.CONST, _sample_const_val(rng))
                node.op = rng.choice(BINARY_OPS)
                _add_edge(ast, c_nid, node.node_id, "arg1", tracker, weight=1.0)
                return True
        node.op = rng.choice(NON_IDENTITY_UNARY_OPS)
        if node.op == ProgramOp.SHIFT_STEP:
            node.const_val = float(rng.choice((-2, -1, 1, 2)))
        return True

    if node.op in UNARY_OPS:
        alts = [op for op in NON_IDENTITY_UNARY_OPS if op != node.op]
        node.op = rng.choice(alts)
        if node.op == ProgramOp.SHIFT_STEP:
            node.const_val = float(rng.choice((-2, -1, 1, 2)))
        return True

    if node.op in BINARY_OPS:
        alts = [op for op in BINARY_OPS if op != node.op]
        if guard_operands and _lacks_input(ast, node.node_id):
            alts = [op for op in alts if op in COMMUTATIVE_OPS]
            if not alts:
                return False
        node.op = rng.choice(alts)
        return True

    if node.op == ProgramOp.IF_GT:
        # Swap then/else branch roles for instant conditional inversion
        inc = ast.incoming_edges(node.node_id, enabled_only=True)
        for e in inc:
            if e.role == "then":
                e.role = "else"
            elif e.role == "else":
                e.role = "then"
        return True

    return False


def _lacks_input(ast: ProgramAST, node_id: int) -> bool:
    """An argument slot of the operation is empty; for a macro call, a slot for which it stores an edge."""
    node = ast.nodes[node_id]
    filled = {e.role for e in ast.incoming_edges(node_id)}
    if node.op == ProgramOp.MACRO_CALL:
        return any(e.role not in filled for e in ast.incoming_edges(node_id, enabled_only=False))
    return len(filled) < OP_ARITY[node.op]


def _part_lacks_input(ast: ProgramAST, node_id: int) -> bool:
    """An operation in the enabled subgraph behind ``node_id``, itself included, lacks an input."""
    part, stack = {node_id}, [node_id]
    while stack:
        for e in ast.incoming_edges(stack.pop()):
            if e.in_id not in part:
                part.add(e.in_id)
                stack.append(e.in_id)
    return any(_lacks_input(ast, nid) for nid in part)


def mutate_toggle_or_prune(
    ast: ProgramAST,
    rng: random.Random,
    *,
    min_active_nodes: int = 5,
    guard_operands: bool = False,
) -> bool:
    """Prune unreachable dead nodes or toggle an optional edge cleanly.

    The input of an addition or a multiplication may be switched off; those of a subtraction, a modulus, a
    conditional and a macro call may not. With ``guard_operands`` an edge is switched on only if every
    operation behind it has all of its inputs, since pruning can leave an inactive operation without one.
    """
    active = ast.active_node_ids()
    oid = ast.output_id
    inactive = [nid for nid in ast.nodes if nid not in active and nid != oid]
    if inactive and rng.random() < 0.60:
        drop = rng.choice(inactive)
        del ast.nodes[drop]
        for eid in [k for k, e in ast.edges.items() if e.in_id == drop or e.out_id == drop]:
            del ast.edges[eid]
        return True

    all_edges = list(ast.edges.values())
    if not all_edges:
        return False
    rng.shuffle(all_edges)

    for edge in all_edges:
        if not edge.enabled:
            if _can_enable_edge_ast(ast, edge) and not (guard_operands and _part_lacks_input(ast, edge.in_id)):
                edge.enabled = True
                return True
            continue
        out_op = ast.nodes[edge.out_id].op
        # Never disable required argument slots of MACRO_CALL, IF_GT, SUB, or MOD_SAFE
        if out_op in (ProgramOp.MACRO_CALL, ProgramOp.IF_GT, ProgramOp.SUB, ProgramOp.MOD_SAFE):
            continue
        siblings = [
            e
            for e in ast.incoming_edges(edge.out_id, enabled_only=True)
            if e.innovation != edge.innovation
        ]
        if not siblings:
            continue
        edge.enabled = False
        new_active = ast.active_node_ids()
        if len(new_active) >= min_active_nodes and len(ast.incoming_edges(oid, enabled_only=True)) >= 1:
            return True
        edge.enabled = True

    return False


# ---------------------------------------------------------------------------
# Stitch-Style Sub-AST Macro Extraction & Lossless Rewriting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ASTMacroArgSlot:
    """Typed boundary argument placeholder inside an ``ASTStitchMacro``."""

    placeholder_id: int  # Negative local ID (-1, -2, ...)
    role_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {"placeholder_id": int(self.placeholder_id), "role_hint": str(self.role_hint)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ASTMacroArgSlot":
        return cls(placeholder_id=int(data["placeholder_id"]), role_hint=str(data["role_hint"]))


@dataclass
class ASTStitchMacro:
    """Frozen callable sub-AST abstraction extracted by ``extract_ast_macros``."""

    macro_id: str
    canonical_hash: str
    root_local_id: int
    template_nodes: dict[int, ProgramNode]
    template_edges: list[ProgramEdge]
    arg_slots: tuple[ASTMacroArgSlot, ...] = ()
    size: int = 0
    support: int = 0
    occurrence_count: int = 0
    delta_mdl: float = 0.0
    origin_generation: int = 0
    origin_niche: str | None = None
    template_in_adj: dict[int, list[ProgramEdge]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.size <= 0:
            self.size = len(self.template_nodes)
        adj: dict[int, list[ProgramEdge]] = {}
        for e in self.template_edges:
            if e.enabled:
                adj.setdefault(e.out_id, []).append(e)
        for lst in adj.values():
            if len(lst) > 1:
                lst.sort(key=edge_sort_key)
        self.template_in_adj = adj

    def to_dict(self) -> dict[str, Any]:
        return {
            "macro_id": str(self.macro_id),
            "canonical_hash": str(self.canonical_hash),
            "root_local_id": int(self.root_local_id),
            "template_nodes": [
                self.template_nodes[nid].to_dict() for nid in sorted(self.template_nodes.keys())
            ],
            "template_edges": [e.to_dict() for e in self.template_edges],
            "arg_slots": [s.to_dict() for s in self.arg_slots],
            "size": int(self.size),
            "support": int(self.support),
            "occurrence_count": int(self.occurrence_count),
            "delta_mdl": float(self.delta_mdl),
            "origin_generation": int(self.origin_generation),
            "origin_niche": self.origin_niche,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ASTStitchMacro":
        t_nodes = {int(nd["node_id"]): ProgramNode.from_dict(nd) for nd in data.get("template_nodes", ())}
        t_edges = [ProgramEdge.from_dict(ed) for ed in data.get("template_edges", ())]
        slots = tuple(ASTMacroArgSlot.from_dict(sd) for sd in data.get("arg_slots", ()))
        return cls(
            macro_id=str(data["macro_id"]),
            canonical_hash=str(data["canonical_hash"]),
            root_local_id=int(data.get("root_local_id", 0)),
            template_nodes=t_nodes,
            template_edges=t_edges,
            arg_slots=slots,
            size=int(data.get("size", len(t_nodes))),
            support=int(data.get("support", 0)),
            occurrence_count=int(data.get("occurrence_count", 0)),
            delta_mdl=float(data.get("delta_mdl", 0.0)),
            origin_generation=int(data.get("origin_generation", 0)),
            origin_niche=data.get("origin_niche"),
        )


class ASTMacroLibrary:
    """Persistent library of ``Stitch``-extracted sub-AST macros."""

    def __init__(self, macros: Sequence[ASTStitchMacro] = ()) -> None:
        self.macros: dict[str, ASTStitchMacro] = {}
        self._by_hash: dict[str, str] = {}
        self._next_id: int = 0
        for m in macros:
            self.add(m)

    def __len__(self) -> int:
        return len(self.macros)

    def __contains__(self, macro_id: str) -> bool:
        return macro_id in self.macros

    def get(self, macro_id: str) -> ASTStitchMacro | None:
        return self.macros.get(macro_id)

    def has_hash(self, canonical_hash: str) -> bool:
        return canonical_hash in self._by_hash

    def get_by_hash(self, canonical_hash: str) -> ASTStitchMacro | None:
        mid = self._by_hash.get(canonical_hash)
        return self.macros.get(mid) if mid is not None else None

    def next_macro_id(self) -> str:
        while True:
            cand = f"m{self._next_id}"
            self._next_id += 1
            if cand not in self.macros:
                return cand

    def add(self, macro: ASTStitchMacro) -> ASTStitchMacro:
        existing = self.get_by_hash(macro.canonical_hash)
        if existing is not None:
            return existing
        self.macros[macro.macro_id] = macro
        self._by_hash[macro.canonical_hash] = macro.macro_id
        if macro.macro_id.startswith("m") and macro.macro_id[1:].isdigit():
            self._next_id = max(self._next_id, int(macro.macro_id[1:]) + 1)
        return macro

    def expanded_node_count(self, macro_id: str, *, _depth: int = 0) -> int:
        if _depth > 6:
            return 1
        m = self.macros.get(macro_id)
        if m is None:
            return 1
        total = 0
        for node in m.template_nodes.values():
            if node.op == ProgramOp.MACRO_CALL and node.macro_id:
                total += self.expanded_node_count(node.macro_id, _depth=_depth + 1)
            else:
                total += 1
        return total

    def expanded_internal_edge_count(self, macro_id: str, *, _depth: int = 0) -> int:
        """Return net additional internal edges when expanding ``macro_id`` recursively.

        Outer AST ``arg_i`` edges already account for ``len(m.arg_slots)`` boundary
        edges, so expanding ``m`` adds ``len(m.template_edges) - len(m.arg_slots)``
        internal edges at this level plus recursive internal edges for nested macros.
        """
        if _depth > 6:
            return 0
        m = self.macros.get(macro_id)
        if m is None:
            return 0
        total = max(0, len(m.template_edges) - len(m.arg_slots))
        for node in m.template_nodes.values():
            if node.op == ProgramOp.MACRO_CALL and node.macro_id:
                total += self.expanded_internal_edge_count(node.macro_id, _depth=_depth + 1)
        return total

    def collect_transitive_macro_ids(
        self, macro_id: str, *, _seen: set[str] | None = None
    ) -> set[str]:
        """Collect ``macro_id`` and all transitively called nested macro IDs."""
        seen = _seen if _seen is not None else set()
        if macro_id in seen or macro_id not in self.macros:
            return seen
        seen.add(macro_id)
        m = self.macros[macro_id]
        for node in m.template_nodes.values():
            if node.op == ProgramOp.MACRO_CALL and node.macro_id:
                self.collect_transitive_macro_ids(node.macro_id, _seen=seen)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": int(self._next_id),
            "macros": [self.macros[mid].to_dict() for mid in sorted(self.macros.keys())],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ASTMacroLibrary":
        lib = cls([ASTStitchMacro.from_dict(md) for md in data.get("macros", ())])
        lib._next_id = max(lib._next_id, int(data.get("next_id", 0)))
        return lib


@dataclass
class _SubASTMatch:
    ast_index: int
    root_node_id: int
    internal_nodes: frozenset[int]
    boundary_sources: tuple[int, ...]
    canonical_hash: str
    template_nodes: dict[int, ProgramNode]
    template_edges: list[ProgramEdge]
    arg_slots: tuple[ASTMacroArgSlot, ...]
    size: int


def _build_active_adj(
    ast: ProgramAST,
) -> tuple[set[int], dict[int, list[ProgramEdge]], dict[int, list[ProgramEdge]]]:
    active = ast.active_node_ids()
    in_adj: dict[int, list[ProgramEdge]] = {}
    out_adj: dict[int, list[ProgramEdge]] = {}
    for e in ast.edges.values():
        if e.enabled and e.in_id in active and e.out_id in active:
            in_adj.setdefault(e.out_id, []).append(e)
            out_adj.setdefault(e.in_id, []).append(e)
    for lst in in_adj.values():
        lst.sort(key=edge_sort_key)
    for lst in out_adj.values():
        lst.sort(key=edge_sort_key)
    return active, in_adj, out_adj


def _maximal_single_exit_ast_cone(
    root_id: int,
    in_adj: dict[int, list[ProgramEdge]],
    out_adj: dict[int, list[ProgramEdge]],
    *,
    excluded: set[int] | None = None,
) -> set[int]:
    excl = excluded or set()
    nodes: set[int] = {root_id}
    queue: deque[int] = deque([root_id])
    while queue:
        curr = queue.popleft()
        for e in in_adj.get(curr, ()):
            u = e.in_id
            if u in excl or u in nodes or u == OUTPUT_NODE_ID:
                continue
            nodes.add(u)
            queue.append(u)

    changed = True
    while changed:
        changed = False
        to_rem: set[int] = set()
        for v in nodes:
            if v == root_id:
                continue
            for oe in out_adj.get(v, ()):
                if oe.out_id not in nodes:
                    to_rem.add(v)
                    break
        if to_rem:
            nodes -= to_rem
            reach: set[int] = {root_id}
            q: deque[int] = deque([root_id])
            while q:
                c = q.popleft()
                for ie in in_adj.get(c, ()):
                    if ie.in_id in nodes and ie.in_id not in reach:
                        reach.add(ie.in_id)
                        q.append(ie.in_id)
            if len(reach) < len(nodes):
                nodes = reach
            changed = True
    return nodes


def _canonicalize_subast(
    ast: ProgramAST,
    ast_index: int,
    root_node_id: int,
    internal_nodes: set[int],
    in_adj: dict[int, list[ProgramEdge]],
    *,
    max_args: int = 2,
) -> _SubASTMatch | None:
    if root_node_id not in internal_nodes or OUTPUT_NODE_ID in internal_nodes:
        return None

    local_map: dict[int, int] = {}
    arg_map: dict[int, int] = {}
    boundary_sources: list[int] = []
    arg_slots: list[ASTMacroArgSlot] = []
    template_nodes: dict[int, ProgramNode] = {}
    template_edges: list[ProgramEdge] = []
    edge_counter = 0

    def _visit(nid: int, role_hint: str) -> Any:
        nonlocal edge_counter
        if nid not in internal_nodes:
            if nid not in arg_map:
                arg_idx = len(boundary_sources)
                if arg_idx >= max_args:
                    return None
                ph_id = -(arg_idx + 1)
                arg_map[nid] = ph_id
                boundary_sources.append(nid)
                arg_slots.append(ASTMacroArgSlot(placeholder_id=ph_id, role_hint=role_hint))
            return ("ARG", -(arg_map[nid]) - 1)

        if nid in local_map:
            return ("REF", local_map[nid])

        local_id = len(local_map)
        local_map[nid] = local_id
        orig = ast.nodes[nid]
        c_q = _qfloat(orig.const_val, 3) if orig.op in (ProgramOp.CONST, ProgramOp.SHIFT_STEP) else 0.0

        template_nodes[local_id] = ProgramNode(
            node_id=local_id,
            op=orig.op,
            const_val=float(orig.const_val),
            macro_id=orig.macro_id,
        )

        child_sigs: list[tuple[str, float, Any]] = []
        for e in in_adj.get(nid, ()):
            c_sig = _visit(e.in_id, e.role)
            if c_sig is None:
                return None
            src_local = local_map[e.in_id] if e.in_id in internal_nodes else arg_map[e.in_id]
            w_q = _qfloat(e.weight, 3)
            template_edges.append(
                ProgramEdge(
                    in_id=src_local,
                    out_id=local_id,
                    role=e.role,
                    innovation=edge_counter,
                    weight=float(e.weight),
                    enabled=True,
                )
            )
            edge_counter += 1
            child_sigs.append((e.role, w_q, c_sig))

        return (orig.op.value, c_q, orig.macro_id, tuple(child_sigs))

    sig = _visit(root_node_id, "root")
    if sig is None:
        return None

    h = hashlib.sha256(repr(sig).encode("utf-8")).hexdigest()[:12]
    return _SubASTMatch(
        ast_index=ast_index,
        root_node_id=root_node_id,
        internal_nodes=frozenset(internal_nodes),
        boundary_sources=tuple(boundary_sources),
        canonical_hash=h,
        template_nodes=template_nodes,
        template_edges=template_edges,
        arg_slots=tuple(arg_slots),
        size=len(template_nodes),
    )


def _enumerate_subast_matches(
    ast: ProgramAST,
    ast_index: int,
    *,
    min_nodes: int = 2,
    max_macro_nodes: int = 8,
    max_args: int = 2,
    blocked_nodes: set[int] | None = None,
) -> list[_SubASTMatch]:
    active, in_adj, out_adj = _build_active_adj(ast)
    blocked = blocked_nodes or set()
    matches: list[_SubASTMatch] = []
    seen_sets: set[tuple[int, frozenset[int]]] = set()

    for nid in sorted(active):
        node = ast.nodes[nid]
        if node.op == ProgramOp.OUTPUT or node.op in LEAF_OPS or nid in blocked:
            continue
        inc = in_adj.get(nid, ())
        if not inc:
            continue

        cand_sets: list[set[int]] = []
        full_cone = _maximal_single_exit_ast_cone(nid, in_adj, out_adj, excluded=blocked)
        cand_sets.append(full_cone)

        # Single-hole parameterized variants (e.g. abstracting over a CONST or child sub-expression!)
        if max_args >= 1:
            for e in inc:
                if e.in_id == nid:
                    continue
                partial = _maximal_single_exit_ast_cone(
                    nid, in_adj, out_adj, excluded=blocked | {e.in_id}
                )
                cand_sets.append(partial)
            # Also allow parameterizing over any CONST leaf inside full_cone so identical
            # structural formulas with varying theta_const compress cleanly!
            const_leaves = [v for v in full_cone if v != nid and ast.nodes[v].op == ProgramOp.CONST]
            for cl in const_leaves[:2]:
                partial_c = _maximal_single_exit_ast_cone(
                    nid, in_adj, out_adj, excluded=blocked | {cl}
                )
                cand_sets.append(partial_c)

        for v_set in cand_sets:
            if not (min_nodes <= len(v_set) <= max_macro_nodes):
                continue
            if v_set & blocked:
                continue
            key = (nid, frozenset(v_set))
            if key in seen_sets:
                continue
            seen_sets.add(key)

            m = _canonicalize_subast(ast, ast_index, nid, v_set, in_adj, max_args=max_args)
            if m is not None:
                matches.append(m)

    return matches


def _select_non_overlapping(matches: Sequence[_SubASTMatch]) -> list[_SubASTMatch]:
    by_ast: dict[int, list[_SubASTMatch]] = {}
    for m in matches:
        by_ast.setdefault(m.ast_index, []).append(m)
    selected: list[_SubASTMatch] = []
    for idx in sorted(by_ast.keys()):
        used: set[int] = set()
        for m in sorted(by_ast[idx], key=lambda x: (x.root_node_id, -x.size)):
            if m.internal_nodes & used:
                continue
            selected.append(m)
            used |= m.internal_nodes
    return selected


def extract_ast_macros(
    asts: Sequence[ProgramAST],
    *,
    macro_library: ASTMacroLibrary | None = None,
    max_new_macros: int = 4,
    min_support: int = 2,
    min_nodes: int = 2,
    max_macro_nodes: int = 8,
    max_args: int = 2,
    overhead: float = 0.5,
    origin_generation: int = 0,
    origin_niche: str | None = None,
) -> tuple[ASTMacroLibrary, list[ASTStitchMacro]]:
    """Extract top MDL-compressing non-overlapping sub-AST macros across ``asts``."""
    library = macro_library if macro_library is not None else ASTMacroLibrary()
    if not asts or max_new_macros <= 0:
        return library, []

    blocked_by_ast: dict[int, set[int]] = {i: set() for i in range(len(asts))}
    newly_added: list[ASTStitchMacro] = []

    for _ in range(int(max_new_macros)):
        by_hash: dict[str, list[_SubASTMatch]] = {}
        for idx, ast in enumerate(asts):
            cands = _enumerate_subast_matches(
                ast,
                idx,
                min_nodes=min_nodes,
                max_macro_nodes=max_macro_nodes,
                max_args=max_args,
                blocked_nodes=blocked_by_ast[idx],
            )
            for m in cands:
                if library.has_hash(m.canonical_hash):
                    continue
                by_hash.setdefault(m.canonical_hash, []).append(m)

        best_key: tuple[float, int, int, str] | None = None
        best_occ: list[_SubASTMatch] = []
        best_mdl = 0.0
        best_sup = 0

        for h, raw_list in by_hash.items():
            non_ov = _select_non_overlapping(raw_list)
            count = len(non_ov)
            support = len({m.ast_index for m in non_ov})
            if support < min_support or count < min_support:
                continue
            rep = non_ov[0]
            eff_over = float(overhead) + 0.1 * float(len(rep.arg_slots))
            delta_mdl = float((rep.size - 1) * (count - 1)) - eff_over
            if delta_mdl <= 0.0:
                continue
            rk = (delta_mdl, rep.size, support, h)
            if best_key is None or rk > best_key:
                best_key = rk
                best_occ = non_ov
                best_mdl = delta_mdl
                best_sup = support

        if best_key is None or not best_occ:
            break

        rep = best_occ[0]
        macro = ASTStitchMacro(
            macro_id=library.next_macro_id(),
            canonical_hash=rep.canonical_hash,
            root_local_id=0,
            template_nodes={k: v.clone() for k, v in rep.template_nodes.items()},
            template_edges=[e.clone() for e in rep.template_edges],
            arg_slots=rep.arg_slots,
            size=rep.size,
            support=best_sup,
            occurrence_count=len(best_occ),
            delta_mdl=round(best_mdl, 4),
            origin_generation=int(origin_generation),
            origin_niche=origin_niche,
        )
        library.add(macro)
        newly_added.append(macro)
        for occ in best_occ:
            blocked_by_ast[occ.ast_index] |= occ.internal_nodes

    return library, newly_added


def rewrite_ast_with_macros(
    ast: ProgramAST,
    macro_library: ASTMacroLibrary,
    *,
    tracker: ProgramInnovationTracker | None = None,
    max_macro_nodes: int = 8,
    max_args: int = 2,
) -> ProgramAST:
    """Losslessly contract matched sub-ASTs into ``MACRO_CALL`` nodes.

    Guarantees exact execution parity: ``exec(rewritten, lib) == exec(original, lib)``.
    """
    if len(macro_library) == 0:
        return ast.clone()

    rewritten = ast.clone()
    next_local_nid = max(rewritten.nodes.keys(), default=0) + 1
    next_local_innov = max(rewritten.edges.keys(), default=-1) + 1

    def _alloc_nid() -> int:
        nonlocal next_local_nid
        if tracker is not None:
            nid = tracker.next_node_id()
            while nid in rewritten.nodes:
                nid = tracker.next_node_id()
            return nid
        while next_local_nid in rewritten.nodes:
            next_local_nid += 1
        nid = next_local_nid
        next_local_nid += 1
        return nid

    def _alloc_innov(in_id: int, out_id: int, role: str) -> int:
        nonlocal next_local_innov
        if tracker is not None:
            innov = tracker.get_edge_innovation(in_id, out_id, role)
            while innov in rewritten.edges:
                innov = tracker._next_innovation
                tracker._next_innovation += 1
            return innov
        while next_local_innov in rewritten.edges:
            next_local_innov += 1
        innov = next_local_innov
        next_local_innov += 1
        return innov

    for _ in range(len(rewritten.nodes)):
        matches = _enumerate_subast_matches(
            rewritten, 0, min_nodes=2, max_macro_nodes=max_macro_nodes, max_args=max_args
        )
        lib_matches = [m for m in matches if macro_library.has_hash(m.canonical_hash)]
        if not lib_matches:
            break

        lib_matches.sort(
            key=lambda m: (-m.size, len(m.arg_slots), m.root_node_id, m.canonical_hash)
        )
        chosen = lib_matches[0]
        macro = macro_library.get_by_hash(chosen.canonical_hash)
        assert macro is not None

        v_set = set(chosen.internal_nodes)
        r_id = chosen.root_node_id
        outgoing_from_r = [
            e.clone()
            for e in rewritten.edges.values()
            if e.enabled and e.in_id == r_id and e.out_id not in v_set
        ]
        if not outgoing_from_r:
            break

        mac_nid = _alloc_nid()
        for nid in v_set:
            del rewritten.nodes[nid]
        for eid in [k for k, e in rewritten.edges.items() if e.in_id in v_set or e.out_id in v_set]:
            del rewritten.edges[eid]

        rewritten.nodes[mac_nid] = ProgramNode(
            node_id=mac_nid,
            op=ProgramOp.MACRO_CALL,
            const_val=1.0,
            macro_id=macro.macro_id,
        )

        for arg_idx, src_nid in enumerate(chosen.boundary_sources):
            role = f"arg_{arg_idx}"
            innov = _alloc_innov(src_nid, mac_nid, role)
            rewritten.edges[innov] = ProgramEdge(
                in_id=src_nid,
                out_id=mac_nid,
                role=role,
                innovation=innov,
                weight=1.0,
                enabled=True,
            )

        for oe in outgoing_from_r:
            innov = oe.innovation
            if innov in rewritten.edges:
                innov = _alloc_innov(mac_nid, oe.out_id, oe.role)
            rewritten.edges[innov] = ProgramEdge(
                in_id=mac_nid,
                out_id=oe.out_id,
                role=oe.role,
                innovation=innov,
                weight=float(oe.weight),
                enabled=True,
            )

    return rewritten


def mutate_insert_macro(
    ast: ProgramAST,
    rng: random.Random,
    tracker: ProgramInnovationTracker,
    macro_library: ASTMacroLibrary,
    *,
    max_nodes: int = 24,
    max_depth: int = 6,
) -> bool:
    """Insert a ``Stitch``-extracted ``MACRO_CALL`` into ``ast`` preserving DAG invariants."""
    if len(macro_library) == 0 or len(ast.nodes) >= max_nodes:
        return False

    macros = list(macro_library.macros.values())
    rng.shuffle(macros)
    active = ast.active_node_ids()
    oid = ast.output_id
    non_out = [nid for nid in sorted(active) if nid != oid]
    if not non_out:
        return False

    en_edges = [e for e in ast.enabled_edges() if e.in_id in active and e.out_id in active]
    if not en_edges:
        return False

    for macro in macros:
        n_args = len(macro.arg_slots)
        rng.shuffle(en_edges)
        for edge in en_edges:
            if n_args > 0:
                if n_args == 1:
                    arg_sources = [edge.in_id]
                else:
                    others = [n for n in non_out if n != edge.in_id and n != edge.out_id]
                    if not others:
                        continue
                    arg_sources = [edge.in_id, rng.choice(others)]
            else:
                arg_sources = []

            mac_nid = tracker.next_node_id()
            extra_edges = [(s, mac_nid) for s in arg_sources] + [(mac_nid, edge.out_id)]
            if ast.would_exceed_depth(
                extra_edges=extra_edges, max_depth=max_depth, extra_node_ids=(mac_nid,)
            ):
                continue

            edge.enabled = False
            ast.nodes[mac_nid] = ProgramNode(
                node_id=mac_nid,
                op=ProgramOp.MACRO_CALL,
                const_val=1.0,
                macro_id=macro.macro_id,
            )
            for idx, src_id in enumerate(arg_sources):
                _add_edge(ast, src_id, mac_nid, f"arg_{idx}", tracker, weight=1.0)
            _add_edge(ast, mac_nid, edge.out_id, edge.role, tracker, weight=float(edge.weight))
            return True

    return False


def compute_ast_mdl_stats(
    asts: Sequence[ProgramAST],
    macro_library: ASTMacroLibrary,
    *,
    num_occupied_niches: int | None = None,
) -> dict[str, float]:
    """Compute Stitch sub-AST macro reuse & MDL compression statistics."""
    n_asts = len(asts)
    if n_asts == 0:
        return {
            "mean_macro_calls": 0.0,
            "unique_macros_used": 0.0,
            "library_size": float(len(macro_library)),
            "raw_total_nodes": 0.0,
            "compressed_total_nodes": 0.0,
            "compression_ratio": 1.0,
            "mdl_bits_total": 0.0,
            "raw_mdl_bits_total": 0.0,
            "mdl_bits_per_niche": 0.0,
            "mdl_savings_bits": 0.0,
        }

    op_bits = math.log2(max(2, len(ProgramOp) + len(macro_library)))
    edge_bits = math.log2(max(2, len(ROLE_ORDER) + 2)) + 4.0

    total_macro_calls = 0
    used_macros: set[str] = set()
    raw_nodes = 0
    comp_nodes = 0
    comp_edges = 0
    raw_edges = 0

    for ast in asts:
        active = ast.active_node_ids()
        for nid in active:
            nd = ast.nodes[nid]
            comp_nodes += 1
            if nd.op == ProgramOp.MACRO_CALL and nd.macro_id and nd.macro_id in macro_library:
                total_macro_calls += 1
                used_macros.update(macro_library.collect_transitive_macro_ids(nd.macro_id))
                raw_nodes += macro_library.expanded_node_count(nd.macro_id)
                raw_edges += macro_library.expanded_internal_edge_count(nd.macro_id)
            else:
                raw_nodes += 1
        en_e = sum(1 for e in ast.edges.values() if e.enabled and e.in_id in active and e.out_id in active)
        comp_edges += en_e
        raw_edges += en_e

    lib_bits = 0.0
    for mid in used_macros:
        m = macro_library.get(mid)
        if m is not None:
            lib_bits += len(m.template_nodes) * op_bits + len(m.template_edges) * edge_bits

    comp_bits = comp_nodes * op_bits + comp_edges * edge_bits + lib_bits
    raw_bits = raw_nodes * math.log2(len(ProgramOp)) + raw_edges * edge_bits
    denom_niches = max(1, int(num_occupied_niches) if num_occupied_niches else n_asts)

    return {
        "mean_macro_calls": float(total_macro_calls / n_asts),
        "unique_macros_used": float(len(used_macros)),
        "library_size": float(len(macro_library)),
        "raw_total_nodes": float(raw_nodes),
        "compressed_total_nodes": float(comp_nodes),
        "compression_ratio": float(raw_nodes / max(1, comp_nodes)),
        "mdl_bits_total": float(comp_bits),
        "raw_mdl_bits_total": float(raw_bits),
        "mdl_bits_per_niche": float(comp_bits / denom_niches),
        "mdl_savings_bits": float(raw_bits - comp_bits),
    }


# ---------------------------------------------------------------------------
# Unified Mutation, Crossover, Compatibility Distance, Speciator & Surgical Edit
# ---------------------------------------------------------------------------


@dataclass
class ProgramASTConfig:
    """Hyperparameters for Track-2B ProgramAST NEAT mutations, crossover & speciation."""

    max_nodes: int = 24
    max_depth: int = 6
    const_mutate_rate: float = 0.65
    const_sigma: float = 0.45
    weight_mutate_rate: float = 0.30
    weight_sigma: float = 0.25
    op_mutate_rate: float = 0.45
    split_edge_rate: float = 0.25
    add_branch_rate: float = 0.30
    insert_macro_rate: float = 0.28
    toggle_or_prune_rate: float = 0.18
    crossover_rate: float = 0.50
    elitism: int = 2
    compat_c1: float = 1.0
    compat_c2: float = 1.0
    compat_c3: float = 0.4
    compat_c4: float = 0.5
    compat_threshold: float = 1.8
    compat_threshold_step: float = 0.15
    compat_threshold_min: float = 0.4
    compat_threshold_max: float = 6.0
    target_species: int = 5
    # False reproduces the registered crossover, which disables an input of the fitter parent
    # whenever the other parent has disabled the same gene, and can give a node the operation of
    # one parent and the inputs of the other.
    crossover_keeps_fitter_inputs: bool = True
    # True keeps mutation and crossover from leaving a subtraction or a modulus with one input, and from joining
    # a part of the graph in which an operation has lost its input; an addition or a multiplication may still
    # lose one. See mutate_op, mutate_toggle_or_prune and crossover_program_ast, where it acts only together
    # with crossover_keeps_fitter_inputs.
    guard_operands: bool = False


def mutate_program_ast(
    ast: ProgramAST,
    rng: random.Random,
    tracker: ProgramInnovationTracker,
    *,
    macro_library: ASTMacroLibrary | None = None,
    config: ProgramASTConfig | None = None,
) -> ProgramAST:
    """Apply in-place NEAT structural & continuous parameter mutations to ``ast``."""
    cfg = config or ProgramASTConfig()
    changed = False

    if mutate_const(
        ast,
        rng,
        const_rate=cfg.const_mutate_rate,
        const_sigma=cfg.const_sigma,
        weight_rate=cfg.weight_mutate_rate,
        weight_sigma=cfg.weight_sigma,
    ):
        changed = True

    if rng.random() < cfg.op_mutate_rate:
        changed = (
            mutate_op(
                ast,
                rng,
                tracker=tracker,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
                guard_operands=cfg.guard_operands,
            )
            or changed
        )

    if rng.random() < cfg.split_edge_rate:
        changed = (
            mutate_split_edge(
                ast,
                rng,
                tracker,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
                preserve_phenotype=True,
            )
            or changed
        )

    if rng.random() < cfg.add_branch_rate:
        changed = (
            mutate_add_branch(
                ast, rng, tracker, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth
            )
            or changed
        )

    if macro_library is not None and len(macro_library) > 0 and rng.random() < cfg.insert_macro_rate:
        changed = (
            mutate_insert_macro(
                ast, rng, tracker, macro_library, max_nodes=cfg.max_nodes, max_depth=cfg.max_depth
            )
            or changed
        )

    if rng.random() < cfg.toggle_or_prune_rate:
        changed = mutate_toggle_or_prune(ast, rng, guard_operands=cfg.guard_operands) or changed

    if not changed:
        mutate_op(
            ast,
            rng,
            tracker=tracker,
            max_nodes=cfg.max_nodes,
            max_depth=cfg.max_depth,
            guard_operands=cfg.guard_operands,
        )

    return ast


def _node_for_inputs_of(parent: ProgramAST, node: ProgramNode, *, guard_operands: bool = False) -> ProgramNode:
    """``node``, or the node of ``parent`` with the same id if the two take different inputs (arity or macro).

    With ``guard_operands`` also if the node of ``parent`` lacks an input, which another operation may need.
    """
    own = parent.nodes.get(node.node_id)
    if own is None:
        return node
    same_inputs = (OP_ARITY[own.op], own.macro_id) == (OP_ARITY[node.op], node.macro_id)
    return node if same_inputs and not (guard_operands and _lacks_input(parent, node.node_id)) else own


def _disable_incomplete_additions(child: ProgramAST, p1: ProgramAST, p2: ProgramAST) -> None:
    """Disable what is active in ``child`` and not in ``p1`` if an operation in it lacks an input.

    This is what ``child`` took from ``p2`` on a tie, whose inputs the limits on nodes and depth can cut off, or
    what a gene of ``p1`` joins that crossover switched on again. A part is the subgraph behind an edge that
    enters the active graph of ``p1`` and is not enabled in ``p1``. The arguments of a macro call are the roles that
    the parents store for it.
    """

    def lacks_input(nid: int) -> bool:
        node = child.nodes[nid]
        filled = {e.role for e in child.incoming_edges(nid)}
        if node.op != ProgramOp.MACRO_CALL:
            return len(filled) < OP_ARITY[node.op]
        same = [p for p in (p1, p2) if nid in p.nodes and p.nodes[nid].macro_id == node.macro_id]
        return any(e.role not in filled for p in same for e in p.incoming_edges(nid, enabled_only=False))

    own = p1.active_node_ids()
    for innov in sorted(child.edges):
        edge = child.edges[innov]
        if not edge.enabled or edge.out_id not in own or (innov in p1.edges and p1.edges[innov].enabled):
            continue
        part, stack = {edge.in_id}, [edge.in_id]
        while stack:
            for e in child.incoming_edges(stack.pop()):
                if e.in_id not in part:
                    part.add(e.in_id)
                    stack.append(e.in_id)
        if any(lacks_input(nid) for nid in part):
            edge.enabled = False


def crossover_program_ast(
    parent_a: ProgramAST,
    parent_b: ProgramAST,
    rng: random.Random,
    tracker: ProgramInnovationTracker,
    *,
    score_a: float = 1.0,
    score_b: float = 0.0,
    generation: int | None = None,
    max_nodes: int = 24,
    max_depth: int = 6,
    keep_fitter_inputs: bool = True,
    guard_operands: bool = False,
) -> ProgramAST:
    """NEAT innovation-aligned crossover preserving strict DAG acyclicity & bounds.

    With ``keep_fitter_inputs`` a matching gene that is enabled in the fitter parent stays enabled and
    keeps that parent's source, target and argument role, and a node that takes different inputs in the two
    parents (arity or macro) is the fitter parent's. No argument slot of the fitter parent loses its input,
    and at equal scores a part of the other parent stays disabled if one of its operations lacks an input.
    A child of two complete parents is therefore complete. If ``guard_operands`` is set as well, a node that
    lacks an input in the fitter parent also keeps that parent's operation, so that a one-input addition does
    not become a subtraction, and parts that lack an input are disabled at unequal scores too, since a gene that
    is switched on again can join an incomplete part of the fitter parent. With ``keep_fitter_inputs=False`` a
    gene is disabled when the other parent has disabled it, and end nodes come from the parent whose gene was
    drawn (registered behavior).
    """
    if score_b > score_a:
        p1, p2 = parent_b, parent_a
        tie = False
    else:
        p1, p2 = parent_a, parent_b
        tie = abs(score_a - score_b) < 1e-12

    oid = p1.output_id
    next_gen = max(parent_a.generation, parent_b.generation) + 1 if generation is None else int(generation)
    child = ProgramAST(
        genome_id=tracker.next_genome_id(),
        nodes={oid: p1.nodes[oid].clone()},
        edges={},
        parents=(parent_a.genome_id, parent_b.genome_id),
        generation=next_gen,
        ancestry_tags=set(parent_a.ancestry_tags) | set(parent_b.ancestry_tags),
        is_burst_refined=False,
    )

    # Precompute occupied (out_id, role) slots among enabled edges in p1/p2 so disabled
    # historical split edges are never randomly re-enabled on top of active split branches.
    p1_occupied = {(e.out_id, e.role) for e in p1.edges.values() if e.enabled}
    p2_occupied = {(e.out_id, e.role) for e in p2.edges.values() if e.enabled}

    all_innovs = sorted(set(p1.edges.keys()) | set(p2.edges.keys()))
    if keep_fitter_inputs:
        # Active genes of the fitter parent come first, so that a re-enabled old gene or, on a tie, a gene
        # of the other parent cannot take their argument slot or the last free node.
        all_innovs.sort(key=lambda i: (2 if i not in p1.edges else 0 if p1.edges[i].enabled else 1, i))
    for innov in all_innovs:
        e1 = p1.edges.get(innov)
        e2 = p2.edges.get(innov)
        chosen: ProgramEdge | None = None
        pref = p1

        if e1 is not None and e2 is not None:
            if rng.random() < 0.5:
                chosen = e1.clone()
                pref = p1
            else:
                chosen = e2.clone()
                pref = p2
            if keep_fitter_inputs and e1.enabled:
                # This gene is what feeds the slot in the fitter parent; the edges by which the other
                # parent replaced it are its own disjoint genes and are not inherited here. A rewrite
                # into a macro call can also give the gene of the other parent another source.
                weight = chosen.weight
                chosen = e1.clone()
                chosen.weight = weight
            elif not e1.enabled or not e2.enabled:
                slot = (chosen.out_id, chosen.role)
                if slot in p1_occupied or slot in p2_occupied:
                    chosen.enabled = False
                else:
                    chosen.enabled = rng.random() >= 0.75
        elif e1 is not None:
            chosen = e1.clone()
            pref = p1
        elif tie and e2 is not None:
            chosen = e2.clone()
            pref = p2

        if chosen is None:
            continue

        u_nd = pref.nodes.get(chosen.in_id) or p1.nodes.get(chosen.in_id) or p2.nodes.get(chosen.in_id)
        v_nd = pref.nodes.get(chosen.out_id) or p1.nodes.get(chosen.out_id) or p2.nodes.get(chosen.out_id)
        if u_nd is None or v_nd is None:
            continue
        if keep_fitter_inputs:
            u_nd = _node_for_inputs_of(p1, u_nd, guard_operands=guard_operands)
            v_nd = _node_for_inputs_of(p1, v_nd, guard_operands=guard_operands)
        eff_u = child.nodes.get(chosen.in_id, u_nd)
        eff_v = child.nodes.get(chosen.out_id, v_nd)
        if eff_u.op == ProgramOp.OUTPUT or eff_v.op in LEAF_OPS:
            continue
        if eff_v.op == ProgramOp.OUTPUT and chosen.out_id != oid:
            continue
        if child.has_edge(chosen.in_id, chosen.out_id):
            continue
        if child.creates_cycle(chosen.in_id, chosen.out_id):
            continue

        needed = [nid for nid in (chosen.in_id, chosen.out_id) if nid not in child.nodes]
        if len(child.nodes) + len(needed) > max_nodes:
            continue
        if child.would_exceed_depth(
            extra_edges=((chosen.in_id, chosen.out_id),),
            max_depth=max_depth,
            extra_node_ids=needed,
        ):
            continue

        if chosen.in_id not in child.nodes:
            child.nodes[chosen.in_id] = u_nd.clone()
        if chosen.out_id not in child.nodes:
            child.nodes[chosen.out_id] = v_nd.clone()
        if chosen.enabled and not _can_enable_edge_ast(child, chosen):
            chosen.enabled = False
        child.edges[innov] = chosen

    if keep_fitter_inputs and (tie or guard_operands):
        _disable_incomplete_additions(child, p1, p2)

    if not child.incoming_edges(oid, enabled_only=True):
        fb = p1.clone(
            new_genome_id=child.genome_id,
            parents=child.parents,
            generation=next_gen,
            is_burst_refined=False,
        )
        fb.ancestry_tags = set(child.ancestry_tags)
        return fb

    return child


def structural_distance_ast(
    ast_a: ProgramAST,
    ast_b: ProgramAST,
    *,
    c1: float = 1.0,
    c2: float = 1.0,
    c3: float = 0.4,
    c4: float = 0.5,
) -> float:
    """Symmetric NEAT compatibility distance between two ``ProgramAST`` genomes."""
    e1, e2 = ast_a.edges, ast_b.edges
    max1 = max(e1.keys(), default=-1)
    max2 = max(e2.keys(), default=-1)
    min_max = min(max1, max2)

    excess = 0
    disjoint = 0
    w_diff_sum = 0.0
    matching = 0

    for k in set(e1.keys()) | set(e2.keys()):
        in1, in2 = k in e1, k in e2
        if in1 and in2:
            matching += 1
            w_diff_sum += abs(e1[k].weight - e2[k].weight)
        elif k > min_max:
            excess += 1
        else:
            disjoint += 1

    n_edges = max(len(e1), len(e2), 1)
    w_bar = (w_diff_sum / matching) if matching > 0 else 0.0

    shared = set(ast_a.nodes.keys()) & set(ast_b.nodes.keys())
    if shared:
        mism = 0.0
        for nid in shared:
            na, nb = ast_a.nodes[nid], ast_b.nodes[nid]
            if (na.op, na.macro_id) != (nb.op, nb.macro_id):
                mism += 1.0
            elif na.op == ProgramOp.CONST:
                mism += min(1.0, abs(na.const_val - nb.const_val) / 4.0)
        op_bar = mism / float(len(shared))
    else:
        op_bar = 1.0 if (ast_a.nodes or ast_b.nodes) else 0.0

    return float(c1 * excess / n_edges + c2 * disjoint / n_edges + c3 * w_bar + c4 * op_bar)


@dataclass
class ProgramSpecies:
    species_id: int
    representative: ProgramAST
    member_indices: list[int] = field(default_factory=list)


class ProgramSpeciator:
    """Dynamic-threshold NEAT speciation manager for ``ProgramAST`` populations."""

    def __init__(self, config: ProgramASTConfig | None = None) -> None:
        self.cfg = config or ProgramASTConfig()
        self.threshold: float = float(self.cfg.compat_threshold)
        self._next_species_id: int = 0
        self.species: list[ProgramSpecies] = []

    def speciate(self, population: Sequence[ProgramAST], rng: random.Random) -> list[ProgramSpecies]:
        for sp in self.species:
            sp.member_indices.clear()

        for idx, ast in enumerate(population):
            assigned = False
            for sp in self.species:
                dist = structural_distance_ast(
                    ast,
                    sp.representative,
                    c1=self.cfg.compat_c1,
                    c2=self.cfg.compat_c2,
                    c3=self.cfg.compat_c3,
                    c4=self.cfg.compat_c4,
                )
                if dist < self.threshold:
                    sp.member_indices.append(idx)
                    ast.species_id = sp.species_id
                    assigned = True
                    break
            if not assigned:
                sp = ProgramSpecies(
                    species_id=self._next_species_id,
                    representative=ast.clone(),
                    member_indices=[idx],
                )
                self._next_species_id += 1
                ast.species_id = sp.species_id
                self.species.append(sp)

        self.species = [sp for sp in self.species if sp.member_indices]
        for sp in self.species:
            sp.representative = population[rng.choice(sp.member_indices)].clone()

        if len(self.species) < self.cfg.target_species:
            self.threshold -= self.cfg.compat_threshold_step
        elif len(self.species) > self.cfg.target_species:
            self.threshold += self.cfg.compat_threshold_step
        self.threshold = _clamp(
            self.threshold, self.cfg.compat_threshold_min, self.cfg.compat_threshold_max
        )
        return self.species


Speciator = ProgramSpeciator


def reproduce_program_population(
    population: Sequence[ProgramAST],
    scores: Sequence[float],
    parent_indices: Sequence[int],
    pop_size: int,
    tracker: ProgramInnovationTracker,
    rng: random.Random,
    *,
    macro_library: ASTMacroLibrary | None = None,
    config: ProgramASTConfig | None = None,
    generation: int | None = None,
    elite_pool_indices: Sequence[int] | None = None,
    reset_tracker: bool = True,
) -> list[ProgramAST]:
    """Generate the next ``ProgramAST`` population via elitism, intra-species crossover & mutation."""
    if not parent_indices:
        raise ValueError("parent_indices must be non-empty.")

    cfg = config or ProgramASTConfig()
    if reset_tracker:
        tracker.reset_generation()

    next_gen = (
        max((population[i].generation for i in parent_indices), default=0) + 1
        if generation is None
        else int(generation)
    )
    next_pop: list[ProgramAST] = []

    elite_cands = list(parent_indices if elite_pool_indices is None else elite_pool_indices)
    sorted_elites = sorted(elite_cands, key=lambda i: scores[i], reverse=True)
    num_elites = min(cfg.elitism, len(sorted_elites), pop_size)
    for idx in sorted_elites[:num_elites]:
        p = population[idx]
        elite = p.clone(
            new_genome_id=tracker.next_genome_id(),
            parents=(p.genome_id,),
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
            i2 = rng.choice(same_sp) if same_sp else rng.choice([j for j in parent_indices if j != i1])
            child = crossover_program_ast(
                p1,
                population[i2],
                rng,
                tracker,
                score_a=float(scores[i1]),
                score_b=float(scores[i2]),
                generation=next_gen,
                max_nodes=cfg.max_nodes,
                max_depth=cfg.max_depth,
                keep_fitter_inputs=cfg.crossover_keeps_fitter_inputs,
                guard_operands=cfg.guard_operands,
            )
        else:
            child = p1.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(p1.genome_id,),
                generation=next_gen,
                is_burst_refined=False,
            )
        mutate_program_ast(child, rng, tracker, macro_library=macro_library, config=cfg)
        next_pop.append(child)

    return next_pop


def edit_ast_module(
    ast: ProgramAST,
    target_node_id: int,
    *,
    new_op: ProgramOp | None = None,
    new_const_val: float | None = None,
    new_macro_id: str | None = None,
    tracker: ProgramInnovationTracker | None = None,
) -> ProgramAST:
    """Localized surgical single-node edit for continual-edit retention tests."""
    if target_node_id not in ast.nodes:
        raise KeyError(f"target_node_id={target_node_id} not found in ProgramAST {ast.genome_id}.")
    if ast.nodes[target_node_id].op == ProgramOp.OUTPUT:
        raise ValueError("Cannot apply edit_ast_module to OUTPUT node.")

    new_gid = tracker.next_genome_id() if tracker is not None else ast.genome_id
    edited = ast.clone(
        new_genome_id=new_gid,
        parents=(ast.genome_id,),
        generation=ast.generation + 1,
    )
    node = edited.nodes[target_node_id]
    if new_op is not None:
        if new_op == ProgramOp.OUTPUT:
            raise ValueError("Cannot set non-output node op to OUTPUT.")
        if new_op in LEAF_OPS and edited.incoming_edges(target_node_id, enabled_only=False):
            raise ValueError(f"Cannot convert node {target_node_id} with incoming edges to leaf {new_op}.")
        node.op = new_op
    if new_const_val is not None:
        node.const_val = _qfloat(_clamp(float(new_const_val), -8.0, 8.0), 3)
    if new_macro_id is not None:
        node.macro_id = str(new_macro_id)
    return edited


def rebase_ast_to_tracker(
    ast: ProgramAST,
    outer_tracker: ProgramInnovationTracker,
) -> ProgramAST:
    """Remap node IDs (except OUTPUT) and edge innovations cleanly onto ``outer_tracker``."""
    oid = ast.output_id
    node_map: dict[int, int] = {oid: OUTPUT_NODE_ID}
    for nid in sorted(ast.nodes.keys()):
        if nid != oid:
            node_map[nid] = outer_tracker.next_node_id()

    new_nodes: dict[int, ProgramNode] = {}
    for old_nid, nd in ast.nodes.items():
        nn = nd.clone()
        nn.node_id = node_map[old_nid]
        new_nodes[nn.node_id] = nn

    new_edges: dict[int, ProgramEdge] = {}
    for eid in sorted(ast.edges.keys()):
        e = ast.edges[eid]
        u_new, v_new = node_map[e.in_id], node_map[e.out_id]
        innov = outer_tracker.get_edge_innovation(u_new, v_new, e.role)
        while innov in new_edges:
            innov = outer_tracker._next_innovation
            outer_tracker._next_innovation += 1
        new_edges[innov] = ProgramEdge(
            in_id=u_new,
            out_id=v_new,
            role=e.role,
            innovation=innov,
            weight=float(e.weight),
            enabled=e.enabled,
        )

    return ProgramAST(
        genome_id=outer_tracker.next_genome_id(),
        nodes=new_nodes,
        edges=new_edges,
        parents=ast.parents,
        generation=ast.generation,
        ancestry_tags=set(ast.ancestry_tags),
        is_burst_refined=ast.is_burst_refined,
        species_id=-1,
    )


__all__ = [
    "ASTMacroArgSlot",
    "ASTMacroLibrary",
    "ASTStitchMacro",
    "BINARY_OPS",
    "COMMUTATIVE_OPS",
    "ContinuousParamRef",
    "INPUT_OPS",
    "LEAF_OPS",
    "NON_IDENTITY_UNARY_OPS",
    "OP_ARITY",
    "OUTPUT_NODE_ID",
    "ProgramAST",
    "ProgramASTConfig",
    "ProgramEdge",
    "ProgramInnovationTracker",
    "ProgramNode",
    "ProgramOp",
    "ProgramSpeciator",
    "ProgramSpecies",
    "Speciator",
    "TERNARY_OPS",
    "UNARY_OPS",
    "compute_ast_mdl_stats",
    "create_initial_program_ast",
    "create_random_matched_program_ast",
    "crossover_program_ast",
    "edge_sort_key",
    "edit_ast_module",
    "extract_ast_macros",
    "mutate_add_branch",
    "mutate_const",
    "mutate_insert_macro",
    "mutate_op",
    "mutate_program_ast",
    "mutate_split_edge",
    "mutate_toggle_or_prune",
    "rebase_ast_to_tracker",
    "reproduce_program_population",
    "rewrite_ast_with_macros",
    "structural_distance_ast",
    "validate_program_ast",
]

"""Stitch-style frequent sub-DAG macro extractor, lossless rewriter, and MDL statistics.

Implements Track-2 burst-boundary macro compression from
``00_MASTER_RESEARCH_PLAN.md`` (§2.3, §5.1–5.3):

1. Canonicalizes single-exit rooted sub-DAGs (both closed motifs and parameterized
   1–2 argument motifs) ignoring node IDs and innovation numbers, hashing
   ``(node_kind, symbol_id, macro_id, active_flag, ordered child roles)``.
2. Scores candidate abstractions by exact MDL compression utility:
       Delta_MDL(m) = (size(m) - 1) * (count(m) - 1) - overhead
   and greedily adds top non-overlapping sub-DAGs to ``MacroLibrary``.
3. Provides ``rewrite_dag_with_macros(dag, macro_library)`` using single-exit
   sub-DAG contraction that guarantees **exact lossless phenotype preservation**:
       realize(rewritten, macro_library) == realize(original, macro_library).
4. Computes ``compute_mdl_reuse_stats(dags, macro_library)`` reporting
   ``mean_macro_calls``, ``unique_macros_used``, ``compression_ratio``, and
   ``mdl_bits_per_niche`` for Phase 4 & Phase 5 Compositional UFR tables.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

from llm_efe_picbreeder.substrates.track2_concept_dag.concept_dag import (
    ConceptDAG,
    ConceptEdge,
    ConceptInnovationTracker,
    ConceptNode,
    ConceptNodeKind,
    LEAF_KINDS,
    ROOT_NODE_ID,
)
from llm_efe_picbreeder.substrates.track2_concept_dag.realizer import (
    ROLE_PRIORITY,
    _edge_sort_key,
)

if TYPE_CHECKING:
    from llm_efe_picbreeder.substrates.track2_concept_dag.realizer import DeterministicRealizer


@dataclass(frozen=True)
class MacroArgSlot:
    """Typed boundary argument placeholder inside a ``StitchMacro`` template."""

    placeholder_id: int  # Negative local ID (-1, -2, ...)
    expected_kind: ConceptNodeKind
    role_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "placeholder_id": int(self.placeholder_id),
            "expected_kind": self.expected_kind.value,
            "role_hint": str(self.role_hint),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MacroArgSlot:
        return cls(
            placeholder_id=int(data["placeholder_id"]),
            expected_kind=ConceptNodeKind(str(data["expected_kind"])),
            role_hint=str(data["role_hint"]),
        )


@dataclass
class StitchMacro:
    """Frozen callable sub-DAG abstraction extracted by ``extract_stitch_macros``."""

    macro_id: str
    canonical_hash: str
    output_kind: ConceptNodeKind
    root_local_id: int
    template_nodes: dict[int, ConceptNode]
    template_edges: list[ConceptEdge]
    arg_slots: tuple[MacroArgSlot, ...] = ()
    size: int = 0
    support: int = 0
    occurrence_count: int = 0
    delta_mdl: float = 0.0
    origin_generation: int = 0
    origin_niche: str | None = None
    template_in_adj: dict[int, list[ConceptEdge]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.size <= 0:
            self.size = len(self.template_nodes)
        adj: dict[int, list[ConceptEdge]] = {}
        for e in self.template_edges:
            if e.enabled:
                adj.setdefault(e.out_id, []).append(e)
        for lst in adj.values():
            if len(lst) > 1:
                lst.sort(key=_edge_sort_key)
        self.template_in_adj = adj

    def to_dict(self) -> dict[str, Any]:
        return {
            "macro_id": str(self.macro_id),
            "canonical_hash": str(self.canonical_hash),
            "output_kind": self.output_kind.value,
            "root_local_id": int(self.root_local_id),
            "template_nodes": [
                self.template_nodes[nid].to_dict()
                for nid in sorted(self.template_nodes.keys())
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
    def from_dict(cls, data: dict[str, Any]) -> StitchMacro:
        t_nodes = {
            int(nd["node_id"]): ConceptNode.from_dict(nd)
            for nd in data.get("template_nodes", ())
        }
        t_edges = [ConceptEdge.from_dict(ed) for ed in data.get("template_edges", ())]
        slots = tuple(MacroArgSlot.from_dict(sd) for sd in data.get("arg_slots", ()))
        return cls(
            macro_id=str(data["macro_id"]),
            canonical_hash=str(data["canonical_hash"]),
            output_kind=ConceptNodeKind(str(data["output_kind"])),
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


class MacroLibrary:
    """Persistent library of ``Stitch``-extracted sub-DAG macros."""

    def __init__(self, macros: Sequence[StitchMacro] = ()) -> None:
        self.macros: dict[str, StitchMacro] = {}
        self._by_hash: dict[str, str] = {}
        self._next_id: int = 0
        for m in macros:
            self.add(m)

    def __len__(self) -> int:
        return len(self.macros)

    def __contains__(self, macro_id: str) -> bool:
        return macro_id in self.macros

    def get(self, macro_id: str) -> StitchMacro | None:
        return self.macros.get(macro_id)

    def has_hash(self, canonical_hash: str) -> bool:
        return canonical_hash in self._by_hash

    def get_by_hash(self, canonical_hash: str) -> StitchMacro | None:
        mid = self._by_hash.get(canonical_hash)
        return self.macros.get(mid) if mid is not None else None

    def next_macro_id(self) -> str:
        while True:
            cand = f"macro_{self._next_id:03d}"
            self._next_id += 1
            if cand not in self.macros:
                return cand

    def add(self, macro: StitchMacro) -> StitchMacro:
        """Add ``macro`` (deduplicated by ``canonical_hash``) and return the stored entry."""
        existing = self.get_by_hash(macro.canonical_hash)
        if existing is not None:
            return existing
        self.macros[macro.macro_id] = macro
        self._by_hash[macro.canonical_hash] = macro.macro_id
        # Advance _next_id past numeric suffix if present
        if macro.macro_id.startswith("macro_"):
            tail = macro.macro_id[len("macro_") :]
            if tail.isdigit():
                self._next_id = max(self._next_id, int(tail) + 1)
        return macro

    def expanded_node_count(self, macro_id: str, *, _depth: int = 0) -> int:
        """Return total expanded atomic node count of ``macro_id`` (handling nested macros)."""
        if _depth > 6:
            return 1
        m = self.macros.get(macro_id)
        if m is None:
            return 1
        total = 0
        for node in m.template_nodes.values():
            if node.kind == ConceptNodeKind.MACRO_CALL and node.macro_id:
                total += self.expanded_node_count(node.macro_id, _depth=_depth + 1)
            else:
                total += 1
        return total

    def expanded_internal_edge_count(self, macro_id: str, *, _depth: int = 0) -> int:
        """Return net additional internal edges when expanding ``macro_id`` recursively."""
        if _depth > 6:
            return 0
        m = self.macros.get(macro_id)
        if m is None:
            return 0
        total = max(0, len(m.template_edges) - len(m.arg_slots))
        for node in m.template_nodes.values():
            if node.kind == ConceptNodeKind.MACRO_CALL and node.macro_id:
                total += self.expanded_internal_edge_count(node.macro_id, _depth=_depth + 1)
        return total

    def collect_transitive_macro_ids(
        self, macro_id: str, *, _seen: set[str] | None = None
    ) -> set[str]:
        """Return ``macro_id`` plus all transitively called nested macro IDs."""
        seen = _seen if _seen is not None else set()
        if macro_id in seen or macro_id not in self.macros:
            return seen
        seen.add(macro_id)
        m = self.macros[macro_id]
        for node in m.template_nodes.values():
            if node.kind == ConceptNodeKind.MACRO_CALL and node.macro_id:
                self.collect_transitive_macro_ids(node.macro_id, _seen=seen)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": int(self._next_id),
            "macros": [
                self.macros[mid].to_dict() for mid in sorted(self.macros.keys())
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MacroLibrary:
        lib = cls(
            [StitchMacro.from_dict(md) for md in data.get("macros", ())]
        )
        lib._next_id = max(lib._next_id, int(data.get("next_id", 0)))
        return lib


# ---------------------------------------------------------------------------
# Single-Exit Sub-DAG Enumeration & Canonical Hashing
# ---------------------------------------------------------------------------


@dataclass
class _SubDAGMatch:
    """Single concrete occurrence of a single-exit sub-DAG inside a specific ``ConceptDAG``."""

    dag_index: int
    root_node_id: int
    internal_nodes: frozenset[int]
    boundary_sources: tuple[int, ...]  # Ordered external source node IDs matching arg_0, arg_1, ...
    canonical_hash: str
    output_kind: ConceptNodeKind
    template_nodes: dict[int, ConceptNode]
    template_edges: list[ConceptEdge]
    arg_slots: tuple[MacroArgSlot, ...]
    size: int


def _build_active_adjacencies(
    dag: ConceptDAG,
) -> tuple[set[int], dict[int, list[ConceptEdge]], dict[int, list[ConceptEdge]]]:
    """Build active node set plus enabled incoming/outgoing adjacency maps."""
    active = dag.active_node_ids()
    in_adj: dict[int, list[ConceptEdge]] = {}
    out_adj: dict[int, list[ConceptEdge]] = {}
    for e in dag.edges.values():
        if e.enabled and e.in_id in active and e.out_id in active:
            in_adj.setdefault(e.out_id, []).append(e)
            out_adj.setdefault(e.in_id, []).append(e)
    for lst in in_adj.values():
        if len(lst) > 1:
            lst.sort(key=_edge_sort_key)
    for lst in out_adj.values():
        if len(lst) > 1:
            lst.sort(key=_edge_sort_key)
    return active, in_adj, out_adj


def _maximal_single_exit_cone(
    root_id: int,
    in_adj: dict[int, list[ConceptEdge]],
    out_adj: dict[int, list[ConceptEdge]],
    *,
    excluded_subtrees: set[int] | None = None,
) -> set[int]:
    """Compute the maximal single-exit active sub-DAG rooted at ``root_id``.

    Every node ``v != root_id`` in the returned set has ALL of its enabled
    outgoing edges targeting nodes inside the returned set (so contracting the
    set into one ``MACRO_CALL`` node preserves exact graph connectivity and
    lossless realization!).
    """
    excluded = excluded_subtrees or set()
    nodes: set[int] = {root_id}
    queue: deque[int] = deque([root_id])
    while queue:
        curr = queue.popleft()
        for e in in_adj.get(curr, ()):
            u = e.in_id
            if u in excluded or u in nodes or u == ROOT_NODE_ID:
                continue
            nodes.add(u)
            queue.append(u)

    # Fixed-point ejection of any non-root node with an outgoing edge outside `nodes`,
    # and any node that becomes disconnected from `root_id`.
    changed = True
    while changed:
        changed = False
        to_remove: set[int] = set()
        for v in nodes:
            if v == root_id:
                continue
            for oe in out_adj.get(v, ()):
                if oe.out_id not in nodes:
                    to_remove.add(v)
                    break
        if to_remove:
            nodes -= to_remove
            # Keep only nodes still backward-reachable from root_id inside `nodes`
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


def _canonicalize_subdag(
    dag: ConceptDAG,
    dag_index: int,
    root_node_id: int,
    internal_nodes: set[int],
    in_adj: dict[int, list[ConceptEdge]],
    *,
    salience_threshold: float = 0.25,
    max_args: int = 2,
) -> _SubDAGMatch | None:
    """Canonicalize a single-exit sub-DAG ignoring node IDs & edge innovations."""
    if root_node_id not in internal_nodes or ROOT_NODE_ID in internal_nodes:
        return None

    local_map: dict[int, int] = {}
    arg_map: dict[int, int] = {}  # ext_node_id -> negative placeholder_id (-1, -2, ...)
    boundary_sources: list[int] = []
    arg_slots: list[MacroArgSlot] = []
    template_nodes: dict[int, ConceptNode] = {}
    template_edges: list[ConceptEdge] = []
    edge_order_counter = 0

    def _visit(nid: int, incoming_role: str) -> Any:
        nonlocal edge_order_counter
        if nid not in internal_nodes:
            # Boundary external argument slot
            if nid not in arg_map:
                arg_idx = len(boundary_sources)
                if arg_idx >= max_args:
                    return None
                ph_id = -(arg_idx + 1)
                arg_map[nid] = ph_id
                boundary_sources.append(nid)
                arg_slots.append(
                    MacroArgSlot(
                        placeholder_id=ph_id,
                        expected_kind=dag.nodes[nid].kind,
                        role_hint=incoming_role,
                    )
                )
            return ("ARG", -(arg_map[nid]) - 1)

        if nid in local_map:
            return ("REF", local_map[nid])

        local_id = len(local_map)
        local_map[nid] = local_id
        orig_node = dag.nodes[nid]
        active_flag = orig_node.modifier_weight >= salience_threshold

        # Clone node with local ID
        template_nodes[local_id] = ConceptNode(
            node_id=local_id,
            kind=orig_node.kind,
            symbol_id=orig_node.symbol_id,
            macro_id=orig_node.macro_id,
            modifier_weight=float(orig_node.modifier_weight),
        )

        child_sigs: list[tuple[str, Any]] = []
        for e in in_adj.get(nid, ()):
            c_sig = _visit(e.in_id, e.role)
            if c_sig is None:
                return None
            src_local = local_map[e.in_id] if e.in_id in internal_nodes else arg_map[e.in_id]
            template_edges.append(
                ConceptEdge(
                    in_id=src_local,
                    out_id=local_id,
                    role=e.role,
                    innovation=edge_order_counter,
                    enabled=True,
                )
            )
            edge_order_counter += 1
            child_sigs.append((e.role, c_sig))

        return (
            orig_node.kind.value,
            orig_node.symbol_id,
            orig_node.macro_id,
            bool(active_flag),
            tuple(child_sigs),
        )

    sig = _visit(root_node_id, "root")
    if sig is None:
        return None

    h = hashlib.sha256(repr(sig).encode("utf-8")).hexdigest()[:12]
    return _SubDAGMatch(
        dag_index=dag_index,
        root_node_id=root_node_id,
        internal_nodes=frozenset(internal_nodes),
        boundary_sources=tuple(boundary_sources),
        canonical_hash=h,
        output_kind=dag.nodes[root_node_id].kind,
        template_nodes=template_nodes,
        template_edges=template_edges,
        arg_slots=tuple(arg_slots),
        size=len(template_nodes),
    )


def _enumerate_subdag_matches(
    dag: ConceptDAG,
    dag_index: int,
    *,
    min_nodes: int = 2,
    max_macro_nodes: int = 8,
    max_args: int = 2,
    salience_threshold: float = 0.25,
    blocked_nodes: set[int] | None = None,
) -> list[_SubDAGMatch]:
    """Enumerate valid single-exit closed & 1-hole parameterized sub-DAGs in ``dag``."""
    active, in_adj, out_adj = _build_active_adjacencies(dag)
    blocked = blocked_nodes or set()
    matches: list[_SubDAGMatch] = []
    seen_sets: set[tuple[int, frozenset[int]]] = set()

    for nid in sorted(active):
        node = dag.nodes[nid]
        if node.kind == ConceptNodeKind.ROOT or node.kind in LEAF_KINDS or nid in blocked:
            continue
        inc = in_adj.get(nid, ())
        if not inc:
            continue

        # 1. Full single-exit ancestor cone (closed or boundary-shared)
        candidate_sets: list[set[int]] = []
        full_cone = _maximal_single_exit_cone(nid, in_adj, out_adj, excluded_subtrees=blocked)
        candidate_sets.append(full_cone)

        # 2. Single-hole parameterized variants (leave one child subtree as an ARG_0 hole)
        if max_args >= 1 and len(inc) >= 2:
            for e in inc:
                if e.in_id == nid:
                    continue
                partial = _maximal_single_exit_cone(
                    nid,
                    in_adj,
                    out_adj,
                    excluded_subtrees=blocked | {e.in_id},
                )
                candidate_sets.append(partial)

        for v_set in candidate_sets:
            if not (min_nodes <= len(v_set) <= max_macro_nodes):
                continue
            if v_set & blocked:
                continue
            key = (nid, frozenset(v_set))
            if key in seen_sets:
                continue
            seen_sets.add(key)

            m = _canonicalize_subdag(
                dag,
                dag_index,
                nid,
                v_set,
                in_adj,
                salience_threshold=salience_threshold,
                max_args=max_args,
            )
            if m is not None:
                matches.append(m)

    return matches


def _select_non_overlapping_occurrences(matches: Sequence[_SubDAGMatch]) -> list[_SubDAGMatch]:
    """Greedily pick maximum non-overlapping occurrences within each DAG."""
    by_dag: dict[int, list[_SubDAGMatch]] = {}
    for m in matches:
        by_dag.setdefault(m.dag_index, []).append(m)

    selected: list[_SubDAGMatch] = []
    for d_idx in sorted(by_dag.keys()):
        used: set[int] = set()
        # Deterministic ordering by root_node_id
        for m in sorted(by_dag[d_idx], key=lambda x: (x.root_node_id, -x.size)):
            if m.internal_nodes & used:
                continue
            selected.append(m)
            used |= m.internal_nodes
    return selected


# ---------------------------------------------------------------------------
# Public Stitch Extraction, Lossless Rewriting & MDL Reuse Statistics
# ---------------------------------------------------------------------------


def extract_stitch_macros(
    dags: Sequence[ConceptDAG],
    *,
    macro_library: MacroLibrary | None = None,
    max_new_macros: int = 4,
    min_support: int = 2,
    min_nodes: int = 2,
    max_macro_nodes: int = 8,
    max_args: int = 2,
    overhead: float = 0.5,
    salience_threshold: float = 0.25,
    origin_generation: int = 0,
    origin_niche: str | None = None,
) -> tuple[MacroLibrary, list[StitchMacro]]:
    """Extract top MDL-compressing non-overlapping sub-DAG macros across ``dags``.

    Scores every canonical single-exit sub-DAG candidate by:
        Delta_MDL(m) = (size(m) - 1) * (count(m) - 1) - overhead
    filtering by ``support >= min_support``, ``size >= min_nodes``, and
    ``Delta_MDL > 0``, and adds up to ``max_new_macros`` non-overlapping
    abstractions to ``macro_library`` (creating one if not provided).

    Returns ``(library, newly_added_macros)``.
    """
    library = macro_library if macro_library is not None else MacroLibrary()
    if not dags or max_new_macros <= 0:
        return library, []

    blocked_by_dag: dict[int, set[int]] = {i: set() for i in range(len(dags))}
    newly_added: list[StitchMacro] = []

    for _ in range(int(max_new_macros)):
        # Collect all canonical sub-DAG matches over uncovered nodes
        by_hash: dict[str, list[_SubDAGMatch]] = {}
        for d_idx, dag in enumerate(dags):
            cand_matches = _enumerate_subdag_matches(
                dag,
                d_idx,
                min_nodes=min_nodes,
                max_macro_nodes=max_macro_nodes,
                max_args=max_args,
                salience_threshold=salience_threshold,
                blocked_nodes=blocked_by_dag[d_idx],
            )
            for m in cand_matches:
                if library.has_hash(m.canonical_hash):
                    continue
                by_hash.setdefault(m.canonical_hash, []).append(m)

        best_score: tuple[float, int, int, str] | None = None
        best_non_overlap: list[_SubDAGMatch] = []
        best_delta_mdl: float = 0.0
        best_support: int = 0

        for h, raw_list in by_hash.items():
            non_ov = _select_non_overlapping_occurrences(raw_list)
            count = len(non_ov)
            support = len({m.dag_index for m in non_ov})
            if support < min_support or count < min_support:
                continue
            rep = non_ov[0]
            # Exact MDL compression utility: (size - 1) * (count - 1) - overhead
            eff_overhead = float(overhead) + 0.1 * float(len(rep.arg_slots))
            delta_mdl = float((rep.size - 1) * (count - 1)) - eff_overhead
            if delta_mdl <= 0.0:
                continue

            # Deterministic maximization key
            rank_key = (delta_mdl, rep.size, support, h)
            if best_score is None or rank_key > best_score:
                best_score = rank_key
                best_non_overlap = non_ov
                best_delta_mdl = delta_mdl
                best_support = support

        if best_score is None or not best_non_overlap:
            break

        rep = best_non_overlap[0]
        macro = StitchMacro(
            macro_id=library.next_macro_id(),
            canonical_hash=rep.canonical_hash,
            output_kind=rep.output_kind,
            root_local_id=0,
            template_nodes={k: v.clone() for k, v in rep.template_nodes.items()},
            template_edges=[e.clone() for e in rep.template_edges],
            arg_slots=rep.arg_slots,
            size=rep.size,
            support=best_support,
            occurrence_count=len(best_non_overlap),
            delta_mdl=round(best_delta_mdl, 4),
            origin_generation=int(origin_generation),
            origin_niche=origin_niche,
        )
        library.add(macro)
        newly_added.append(macro)

        # Mark matched occurrences as covered so subsequent macros are strictly non-overlapping
        for occ in best_non_overlap:
            blocked_by_dag[occ.dag_index] |= occ.internal_nodes

    return library, newly_added


def rewrite_dag_with_macros(
    dag: ConceptDAG,
    macro_library: MacroLibrary,
    *,
    tracker: ConceptInnovationTracker | None = None,
    realizer: DeterministicRealizer | None = None,
    verify_lossless: bool = False,
    salience_threshold: float = 0.25,
    max_macro_nodes: int = 8,
    max_args: int = 2,
) -> ConceptDAG:
    """Losslessly rewrite ``dag`` by contracting matched library sub-DAGs into ``MACRO_CALL`` nodes.

    Preserves all strict DAG invariants AND exact outgoing edge innovations so
    realization order is bit-for-bit invariant:
        ``realize(rewritten, macro_library) == realize(dag, macro_library)``.
    """
    if len(macro_library) == 0:
        return dag.clone()

    orig_text = realizer.realize(dag, macro_library=macro_library) if (verify_lossless and realizer is not None) else None

    rewritten = dag.clone()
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

    # Iteratively contract the largest matched library sub-DAG until no matches remain
    for _ in range(len(rewritten.nodes)):
        matches = _enumerate_subdag_matches(
            rewritten,
            0,
            min_nodes=2,
            max_macro_nodes=max_macro_nodes,
            max_args=max_args,
            salience_threshold=salience_threshold,
        )
        lib_matches = [m for m in matches if macro_library.has_hash(m.canonical_hash)]
        if not lib_matches:
            break

        # Prefer largest contraction, then fewest args, then deterministic root_node_id
        lib_matches.sort(
            key=lambda m: (-m.size, len(m.arg_slots), m.root_node_id, m.canonical_hash)
        )
        chosen = lib_matches[0]
        macro = macro_library.get_by_hash(chosen.canonical_hash)
        assert macro is not None

        v_set = set(chosen.internal_nodes)
        r_id = chosen.root_node_id

        # Capture enabled outgoing edges from r_id BEFORE removing internal nodes,
        # preserving exact original innovation IDs so parent child-ordering never shifts!
        outgoing_from_r = [
            e.clone()
            for e in rewritten.edges.values()
            if e.enabled and e.in_id == r_id and e.out_id not in v_set
        ]
        if not outgoing_from_r:
            break

        # Allocate new MACRO_CALL node
        mac_nid = _alloc_nid()
        r_weight = rewritten.nodes[r_id].modifier_weight

        # Remove internal nodes and all edges touching any internal node
        for nid in v_set:
            del rewritten.nodes[nid]
        to_del_edges = [
            eid
            for eid, e in rewritten.edges.items()
            if e.in_id in v_set or e.out_id in v_set
        ]
        for eid in to_del_edges:
            del rewritten.edges[eid]

        # Insert MACRO_CALL node
        rewritten.nodes[mac_nid] = ConceptNode(
            node_id=mac_nid,
            kind=ConceptNodeKind.MACRO_CALL,
            symbol_id=None,
            macro_id=macro.macro_id,
            modifier_weight=float(r_weight),
        )

        # Wire external argument edges (each distinct external source gets arg_idx)
        for arg_idx, src_nid in enumerate(chosen.boundary_sources):
            role = f"arg_{arg_idx}"
            innov = _alloc_innov(src_nid, mac_nid, role)
            rewritten.edges[innov] = ConceptEdge(
                in_id=src_nid,
                out_id=mac_nid,
                role=role,
                innovation=innov,
                enabled=True,
            )

        # Reconnect outgoing edges from r_id preserving exact original innovation IDs!
        for oe in outgoing_from_r:
            innov = oe.innovation
            if innov in rewritten.edges:
                innov = _alloc_innov(mac_nid, oe.out_id, oe.role)
            rewritten.edges[innov] = ConceptEdge(
                in_id=mac_nid,
                out_id=oe.out_id,
                role=oe.role,
                innovation=innov,
                enabled=True,
            )

    if verify_lossless and realizer is not None and orig_text is not None:
        new_text = realizer.realize(rewritten, macro_library=macro_library)
        if new_text != orig_text:
            raise AssertionError(
                f"Lossless Stitch macro rewrite violated:\n"
                f"  original : {orig_text!r}\n"
                f"  rewritten: {new_text!r}"
            )

    return rewritten


def compute_mdl_reuse_stats(
    dags: Sequence[ConceptDAG],
    macro_library: MacroLibrary,
    *,
    vocab_size: int = 370,
    num_roles: int = 12,
    num_occupied_niches: int | None = None,
) -> dict[str, float]:
    """Compute MDL compression and hierarchical macro-reuse metrics across ``dags``.

    Returns dictionary with:
      - ``mean_macro_calls``: average active ``MACRO_CALL`` nodes per DAG
      - ``unique_macros_used``: number of distinct active macros referenced
      - ``library_size``: total macros in ``macro_library``
      - ``raw_total_nodes``: total expanded (unrolled) active nodes across ``dags``
      - ``compressed_total_nodes``: total stored active nodes across ``dags``
      - ``compression_ratio``: ``raw_total_nodes / max(1, compressed_total_nodes)``
      - ``mdl_bits_total``: library description bits + compressed graph bits
      - ``raw_mdl_bits_total``: unexpanded graph bits without macros
      - ``mdl_bits_per_niche``: ``mdl_bits_total / max(1, num_occupied_niches or len(dags))``
      - ``mdl_savings_bits``: ``raw_mdl_bits_total - mdl_bits_total``
    """
    n_dags = len(dags)
    if n_dags == 0:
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

    v_bits_raw = math.log2(max(2, int(vocab_size)))
    v_bits_lib = math.log2(max(2, int(vocab_size) + len(macro_library)))

    total_macro_calls = 0
    used_macro_ids: set[str] = set()
    raw_total_nodes = 0
    compressed_total_nodes = 0
    compressed_graph_bits = 0.0
    raw_graph_bits = 0.0

    for dag in dags:
        active = dag.active_node_ids()
        active_edges = [
            e
            for e in dag.edges.values()
            if e.enabled and e.in_id in active and e.out_id in active
        ]
        n_comp = len(active)
        e_comp = len(active_edges)
        compressed_total_nodes += n_comp

        n_raw = 0
        e_raw = e_comp
        for nid in active:
            node = dag.nodes[nid]
            if node.kind == ConceptNodeKind.MACRO_CALL and node.macro_id:
                total_macro_calls += 1
                used_macro_ids.update(macro_library.collect_transitive_macro_ids(node.macro_id))
                exp_nodes = macro_library.expanded_node_count(node.macro_id)
                n_raw += exp_nodes
                e_raw += macro_library.expanded_internal_edge_count(node.macro_id)
            else:
                n_raw += 1

        raw_total_nodes += n_raw
        edge_bits_comp = math.log2(max(2, n_comp * n_comp * max(1, num_roles)))
        edge_bits_raw = math.log2(max(2, n_raw * n_raw * max(1, num_roles)))
        compressed_graph_bits += n_comp * v_bits_lib + e_comp * edge_bits_comp
        raw_graph_bits += n_raw * v_bits_raw + e_raw * edge_bits_raw

    # Add description length of the distinct macros actually used
    library_bits = 0.0
    for mid in used_macro_ids:
        m = macro_library.get(mid)
        if m is None:
            continue
        m_n = max(1, m.size)
        m_e = len(m.template_edges)
        m_edge_bits = math.log2(max(2, (m_n + len(m.arg_slots)) ** 2 * max(1, num_roles)))
        library_bits += m_n * v_bits_raw + m_e * m_edge_bits

    mdl_bits_total = compressed_graph_bits + library_bits
    denom_niches = max(1, int(num_occupied_niches) if num_occupied_niches is not None else n_dags)

    return {
        "mean_macro_calls": float(total_macro_calls) / float(n_dags),
        "unique_macros_used": float(len(used_macro_ids)),
        "library_size": float(len(macro_library)),
        "raw_total_nodes": float(raw_total_nodes),
        "compressed_total_nodes": float(compressed_total_nodes),
        "compression_ratio": float(raw_total_nodes) / float(max(1, compressed_total_nodes)),
        "mdl_bits_total": float(mdl_bits_total),
        "raw_mdl_bits_total": float(raw_graph_bits),
        "mdl_bits_per_niche": float(mdl_bits_total) / float(denom_niches),
        "mdl_savings_bits": float(raw_graph_bits - mdl_bits_total),
    }


__all__ = [
    "MacroArgSlot",
    "MacroLibrary",
    "StitchMacro",
    "compute_mdl_reuse_stats",
    "extract_stitch_macros",
    "rewrite_dag_with_macros",
]

"""Track 1 Goal-Free Unlabeled-Field NEAT Concept-Routing Student (Exact Visual-CPPN Lift).

Implements the exact Weight-Space FER-Teacher -> UFR-Student substrate specified in
``00_MASTER_RESEARCH_PLAN.md`` (§2.2, §4.2, §5.2–5.3) and
``04_math_theory_and_ufr_metrics.md`` (§4.2–4.3):

1. Offline Frozen Teacher Corpus Extraction (``extract_teacher_corpus_dataset``):
   - Single truncated pass over ``N = 4,096`` diverse multi-domain texts capturing
     BOTH early-layer content-masked residuals (via read-only forward hook) AND
     mid-to-late-layer residuals + curated ``M = 64`` Teacher SAE concept fields
     ``A in [0, 1)^{N x M}`` (``tanh(a_k / s_k^+)`` via ``concept_curator.py``).
   - Unsupervised early-layer whitened/standardized coordinates ``X in R^{N x 6}``:
     4 orthogonal early-layer semantic PCs ``(x_0, x_1, x_2, x_3)`` + radial distance
     ``x_4 = sqrt(mean(x_{0:4}^2))`` + constant bias ``x_5 = 1.0`` (exact lift of
     visual CPPN's ``(x, y, d, 1)``, zero leakage from late-layer SAE targets!).
   - Strictly frozen functional-space semantic projection ``U_func`` onto ``S^{d'-1}``
     feeding ``WhitenedBatchRffBlrObserver`` (exact Loewner contraction).

2. Goal-Free Unlabeled-Field NEAT Student (``Track1CircuitEvaluator`` & NEAT ops):
   - Directly reuses ``efe_picbreeder.cppn.genome.{Genome, NodeGene, ConnGene,
     NodeKind, InnovationTracker}`` and ``efe_picbreeder.cppn.neat.{Speciator,
     crossover}`` with clean post-Wave-2 DAG invariants:
     * Strict phenotype-preserving ``add_node`` splits (inserts ``identity`` with
       ``bias=0.0``, ``w_in=1.0``, ``w_out=conn.weight``);
     * Zero duplicate ``(in_id, out_id)`` edges;
     * Zero ``OUTPUT -> *`` or ``* -> INPUT`` edges;
     * Full smooth + ReLU activation set:
       ``gaussian, sin, cos, tanh, sigmoid, abs, identity, relu``.

3. Split-Corpus EoT Scoring (``Track1FieldScorer``) & 3 Exact-Parity Arms:
   - Mandatory ``correction=0`` (``ddof=0``) linear mean-minus-pop-SD EoT
     (``compute_u_eot_sd`` with ``V=2, kappa_amb=1.0`` == exact ``min(u_1, u_2)``)
     across ``V = 2`` disjoint corpus halves ``X_1, X_2``.
   - Three evolutionary arms at exact matched evaluation budgets:
     ``cascading_efe`` (outer BALD + symmetric ``u_detail_eot`` archive + ``0.995``
     dedup + in-basin bursts), ``flat_efe`` (0 bursts, matched evals), and
     ``fixed_goal`` (``lambda_epi = 0`` directly targeting Cascading's discovered
     concepts at matched total eval budget).
"""

from __future__ import annotations

import math
import random
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.activations import (
    act_abs,
    act_cos,
    act_gaussian,
    act_identity,
    act_sigmoid,
    act_sin,
    act_tanh,
)
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
)
from efe_picbreeder.cppn.neat import Speciator, crossover
from efe_picbreeder.engine.branching_archive import (
    MultiNicheBranchingArchive,
    NicheEntry,
)
from efe_picbreeder.engine.cascading_exaptation import (
    CascadeLineageTracker,
    rebase_burst_genome_to_outer_tracker,
)
from efe_picbreeder.observer.semantic_efe import zscore_1d

from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.teacher.concept_curator import (
    CurationConfig,
    curate_concept_bank,
)
from llm_efe_picbreeder.teacher.discrete_eot import compute_u_eot_sd
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# 1. Track-1 Activation Registry (IDs 0..6 match efe_picbreeder + 7='relu')
# ---------------------------------------------------------------------------


def act_relu(x: torch.Tensor) -> torch.Tensor:
    """Rectified linear unit: max(0, x)."""
    return F.relu(x)


TRACK1_ACTIVATION_NAMES: tuple[str, ...] = (
    "gaussian",
    "sin",
    "cos",
    "tanh",
    "sigmoid",
    "abs",
    "identity",
    "relu",
)

TRACK1_ACTIVATION_NAME_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(TRACK1_ACTIVATION_NAMES)
}
# Accept 'gauss' shorthand alias cleanly
TRACK1_ACTIVATION_NAME_TO_ID["gauss"] = TRACK1_ACTIVATION_NAME_TO_ID["gaussian"]

TRACK1_ACTIVATION_FNS: tuple[Callable[[torch.Tensor], torch.Tensor], ...] = (
    act_gaussian,
    act_sin,
    act_cos,
    act_tanh,
    act_sigmoid,
    act_abs,
    act_identity,
    act_relu,
)

NUM_TRACK1_ACTIVATIONS: int = len(TRACK1_ACTIVATION_FNS)


def get_track1_activation_ids(names: Sequence[str]) -> list[int]:
    """Validate and convert Track-1 activation names (accepting 'gauss' alias) to IDs."""
    ids: list[int] = []
    for raw in names:
        key = str(raw).strip().lower()
        if key not in TRACK1_ACTIVATION_NAME_TO_ID:
            raise ValueError(
                f"Unknown Track-1 activation {raw!r}; valid options: {TRACK1_ACTIVATION_NAMES}"
            )
        aid = TRACK1_ACTIVATION_NAME_TO_ID[key]
        if aid not in ids:
            ids.append(aid)
    if not ids:
        raise ValueError("activations list must be non-empty.")
    return ids


# ---------------------------------------------------------------------------
# 2. Clean Post-Wave-2 NEAT DAG Invariants, Creation & Phenotype-Preserving Ops
# ---------------------------------------------------------------------------


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def validate_dag_invariants(genome: Genome) -> None:
    """Assert strict feedforward NEAT DAG invariants on ``genome``.

    Enforces:
      1. Acyclicity across ALL stored connections (enabled + disabled).
      2. Zero duplicate ``(in_id, out_id)`` edges.
      3. Zero ``OUTPUT -> *`` edges and zero ``* -> INPUT`` edges.
      4. Valid activation IDs in ``[0, NUM_TRACK1_ACTIVATIONS)``.
    """
    seen_pairs: set[tuple[int, int]] = set()
    for node in genome.nodes.values():
        if not (0 <= int(node.activation_id) < NUM_TRACK1_ACTIVATIONS):
            raise AssertionError(
                f"Node {node.id} has invalid activation_id={node.activation_id}."
            )

    adj: dict[int, list[int]] = {nid: [] for nid in genome.nodes}
    in_deg: dict[int, int] = {nid: 0 for nid in genome.nodes}
    for conn in genome.connections.values():
        if conn.in_id not in genome.nodes or conn.out_id not in genome.nodes:
            raise AssertionError(
                f"Connection {conn.innovation_id} references missing node ({conn.in_id}->{conn.out_id})."
            )
        if genome.nodes[conn.in_id].kind == NodeKind.OUTPUT:
            raise AssertionError(
                f"Forbidden OUTPUT->* edge ({conn.in_id}->{conn.out_id}) in genome {genome.genome_id}."
            )
        if genome.nodes[conn.out_id].kind == NodeKind.INPUT:
            raise AssertionError(
                f"Forbidden *->INPUT edge ({conn.in_id}->{conn.out_id}) in genome {genome.genome_id}."
            )
        pair = (conn.in_id, conn.out_id)
        if pair in seen_pairs:
            raise AssertionError(
                f"Duplicate edge {pair} in genome {genome.genome_id}."
            )
        seen_pairs.add(pair)
        adj[conn.in_id].append(conn.out_id)
        in_deg[conn.out_id] += 1

    # Kahn's check across ALL edges (enabled + disabled) so toggling can never form cycles
    queue = [nid for nid, deg in in_deg.items() if deg == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    if visited != len(genome.nodes):
        raise AssertionError(f"Directed cycle detected in genome {genome.genome_id}.")


def create_initial_track1_genome(
    num_inputs: int,
    num_outputs: int,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_hidden_nodes: int = 1,
    init_sparse_inputs: int = 3,
    init_weight_std: float = 0.8,
    init_bias_std: float = 0.25,
) -> Genome:
    """Create a minimal sparse feedforward Track-1 NEAT student genome.

    Initializes minimal topology (default: ``init_hidden_nodes=1`` wired to a sparse
    subset of ``init_sparse_inputs`` inputs -> output) so NEAT complexification grows
    sparse factored circuits organically instead of starting densely entangled.
    """
    valid_act_ids = get_track1_activation_ids(activations)
    identity_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]

    nodes: dict[int, NodeGene] = {}
    input_ids = list(range(num_inputs))
    output_start = num_inputs
    output_ids = list(range(output_start, output_start + num_outputs))

    for nid in input_ids:
        nodes[nid] = NodeGene(id=nid, kind=NodeKind.INPUT, activation_id=identity_id, bias=0.0)

    for nid in output_ids:
        # Linear/identity output pre-activation before outer sigmoid (or smooth choice)
        nodes[nid] = NodeGene(
            id=nid,
            kind=NodeKind.OUTPUT,
            activation_id=identity_id,
            bias=rng.gauss(0.0, init_bias_std),
        )

    hidden_start = output_start + num_outputs
    hidden_ids = list(range(hidden_start, hidden_start + max(0, int(init_hidden_nodes))))
    if tracker._next_node_id <= hidden_start + len(hidden_ids) - 1:
        tracker._next_node_id = hidden_start + len(hidden_ids)

    non_id_acts = [a for a in valid_act_ids if a != identity_id] or valid_act_ids
    for nid in hidden_ids:
        nodes[nid] = NodeGene(
            id=nid,
            kind=NodeKind.HIDDEN,
            activation_id=rng.choice(non_id_acts),
            bias=rng.gauss(0.0, init_bias_std),
        )

    connections: dict[int, ConnGene] = {}

    def _add_conn(u: int, v: int) -> None:
        innov = tracker.get_conn_innovation(u, v)
        if any(c.in_id == u and c.out_id == v for c in connections.values()):
            return
        connections[innov] = ConnGene(
            in_id=u,
            out_id=v,
            weight=rng.gauss(0.0, init_weight_std),
            enabled=True,
            innovation_id=innov,
        )

    k_in = max(1, min(num_inputs, int(init_sparse_inputs)))
    if hidden_ids:
        for h in hidden_ids:
            chosen_inputs = rng.sample(input_ids, k_in)
            for u in sorted(chosen_inputs):
                _add_conn(u, h)
        for h in hidden_ids:
            for v in output_ids:
                _add_conn(h, v)
    else:
        for v in output_ids:
            chosen_inputs = rng.sample(input_ids, k_in)
            for u in sorted(chosen_inputs):
                _add_conn(u, v)

    genome = Genome(
        genome_id=tracker.next_genome_id(),
        nodes=nodes,
        connections=connections,
        parent_ids=(),
    )
    return genome


def split_connection_phenotype_preserving(
    genome: Genome,
    conn: ConnGene,
    tracker: InnovationTracker,
) -> int | None:
    """Split enabled edge ``conn = (u -> v, w)`` via exact phenotype-preserving ``identity`` node.

    Replaces ``(u -> v, w)`` with ``(u -> h, 1.0)`` and ``(h -> v, w)`` where hidden
    node ``h`` has ``activation_id = identity`` and ``bias = 0.0``, guaranteeing
    ``max|F_{g'}(X) - F_g(X)| <= 1e-6`` while strictly preserving no-duplicate-edge
    and acyclicity invariants. Returns ``new_node_id`` or ``None`` if unsafe to split.
    """
    if not conn.enabled:
        return None
    u, v = conn.in_id, conn.out_id
    new_node_id, innov_in, innov_out = tracker.get_split_innovation(conn.innovation_id)

    # Guard against innovation reuse colliding with existing node/edges in this genome
    if (
        new_node_id in genome.nodes
        or innov_in in genome.connections
        or innov_out in genome.connections
        or genome.has_connection(u, new_node_id)
        or genome.has_connection(new_node_id, v)
    ):
        # Allocate a clean fresh split node beyond tracker's counter to guarantee safety
        new_node_id = int(tracker._next_node_id)
        tracker._next_node_id = new_node_id + 1
        innov_in = int(tracker._next_innovation)
        tracker._next_innovation = innov_in + 1
        innov_out = int(tracker._next_innovation)
        tracker._next_innovation = innov_out + 1

    conn.enabled = False
    genome.nodes[new_node_id] = NodeGene(
        id=new_node_id,
        kind=NodeKind.HIDDEN,
        activation_id=TRACK1_ACTIVATION_NAME_TO_ID["identity"],
        bias=0.0,
    )
    genome.connections[innov_in] = ConnGene(
        in_id=u,
        out_id=new_node_id,
        weight=1.0,
        enabled=True,
        innovation_id=innov_in,
    )
    genome.connections[innov_out] = ConnGene(
        in_id=new_node_id,
        out_id=v,
        weight=float(conn.weight),
        enabled=True,
        innovation_id=innov_out,
    )
    return new_node_id


def mutate_track1_genome(
    genome: Genome,
    neat_cfg: NEATConfig,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_weight_std: float = 0.8,
    init_bias_std: float = 0.25,
    phenotype_preserving_split: bool = True,
) -> Genome:
    """Apply Track-1 NEAT mutations with strict DAG & phenotype-preserving split invariants."""
    valid_act_ids = get_track1_activation_ids(activations)

    # 1. Connection weight mutations
    for conn in genome.connections.values():
        if rng.random() < neat_cfg.weight_mutate_rate:
            if rng.random() < neat_cfg.weight_replace_rate:
                conn.weight = rng.gauss(0.0, init_weight_std)
            else:
                conn.weight += rng.gauss(0.0, neat_cfg.weight_mutate_power)
            conn.weight = _clamp(conn.weight, neat_cfg.weight_min, neat_cfg.weight_max)

    # 2. Node bias & activation mutations (non-input nodes; keep output linear/smooth)
    for node in genome.nodes.values():
        if node.kind == NodeKind.INPUT:
            continue
        if rng.random() < neat_cfg.bias_mutate_rate:
            if rng.random() < neat_cfg.bias_replace_rate:
                node.bias = rng.gauss(0.0, init_bias_std)
            else:
                node.bias += rng.gauss(0.0, neat_cfg.bias_mutate_power)
            node.bias = _clamp(node.bias, neat_cfg.bias_min, neat_cfg.bias_max)
        if (
            node.kind == NodeKind.HIDDEN
            and rng.random() < neat_cfg.activation_mutate_rate
            and len(valid_act_ids) > 1
        ):
            choices = [a for a in valid_act_ids if a != node.activation_id]
            node.activation_id = rng.choice(choices)

    # 3. Structural mutation: add connection (DAG-preserving; no OUTPUT -> * or * -> INPUT)
    if (
        rng.random() < neat_cfg.add_conn_rate
        and len(genome.connections) < neat_cfg.max_conns
    ):
        non_outputs = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.OUTPUT]
        non_inputs = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.INPUT]
        if non_outputs and non_inputs:
            for _ in range(24):
                u = rng.choice(non_outputs)
                v = rng.choice(non_inputs)
                if u == v or genome.has_connection(u, v):
                    continue
                if genome.creates_cycle(u, v):
                    continue
                innov = tracker.get_conn_innovation(u, v)
                if innov in genome.connections:
                    continue
                genome.connections[innov] = ConnGene(
                    in_id=u,
                    out_id=v,
                    weight=_clamp(
                        rng.gauss(0.0, init_weight_std),
                        neat_cfg.weight_min,
                        neat_cfg.weight_max,
                    ),
                    enabled=True,
                    innovation_id=innov,
                )
                break

    # 4. Structural mutation: phenotype-preserving add_node split
    if (
        rng.random() < neat_cfg.add_node_rate
        and len(genome.nodes) < neat_cfg.max_nodes
        and len(genome.connections) + 2 <= neat_cfg.max_conns
    ):
        enabled = genome.enabled_connections()
        if enabled:
            conn = rng.choice(enabled)
            new_nid = split_connection_phenotype_preserving(genome, conn, tracker)
            if new_nid is not None and not phenotype_preserving_split:
                genome.nodes[new_nid].activation_id = rng.choice(valid_act_ids)

    # 5. Toggle connection enabled flag (guard: never disable last enabled edge)
    if genome.connections and rng.random() < neat_cfg.toggle_conn_rate:
        conn = rng.choice(list(genome.connections.values()))
        if not conn.enabled or genome.num_enabled_conns > 1:
            conn.enabled = not conn.enabled

    return genome


def reproduce_track1_population(
    population: list[Genome],
    scores: list[float],
    parent_indices: list[int],
    pop_size: int,
    neat_cfg: NEATConfig,
    tracker: InnovationTracker,
    rng: random.Random,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_weight_std: float = 0.8,
    init_bias_std: float = 0.25,
    elite_pool_indices: list[int] | None = None,
    reset_tracker: bool = True,
) -> list[Genome]:
    """Generate next Track-1 NEAT population via elitism, intra-species crossover & mutation."""
    if not parent_indices:
        raise ValueError("parent_indices must be non-empty.")

    if reset_tracker:
        tracker.reset_generation()
    next_pop: list[Genome] = []

    elite_candidates = parent_indices if elite_pool_indices is None else elite_pool_indices
    sorted_parents = sorted(elite_candidates, key=lambda i: scores[i], reverse=True)
    num_elites = min(neat_cfg.elitism, len(sorted_parents), pop_size)
    for idx in sorted_parents[:num_elites]:
        parent = population[idx]
        elite = parent.clone(
            new_genome_id=tracker.next_genome_id(),
            parent_ids=(parent.genome_id,),
        )
        setattr(elite, "_is_elitism_clone", True)  # an unmutated copy, for the lineage tracker
        next_pop.append(elite)

    by_species: dict[int, list[int]] = {}
    for idx in parent_indices:
        by_species.setdefault(population[idx].species_id, []).append(idx)

    while len(next_pop) < pop_size:
        i1 = rng.choice(parent_indices)
        p1 = population[i1]
        if len(parent_indices) > 1 and rng.random() < neat_cfg.crossover_rate:
            same_sp = [j for j in by_species.get(p1.species_id, ()) if j != i1]
            if same_sp:
                i2 = rng.choice(same_sp)
            else:
                others = [j for j in parent_indices if j != i1]
                i2 = rng.choice(others)
            child = crossover(p1, population[i2], scores[i1], scores[i2], tracker, rng)
        else:
            child = p1.clone(
                new_genome_id=tracker.next_genome_id(),
                parent_ids=(p1.genome_id,),
            )
        mutate_track1_genome(
            child,
            neat_cfg,
            tracker,
            rng,
            activations=activations,
            init_weight_std=init_weight_std,
            init_bias_std=init_bias_std,
        )
        next_pop.append(child)

    return next_pop


# ---------------------------------------------------------------------------
# 3. Vectorized Batched Topological Evaluator (r -> d_out over arbitrary X)
# ---------------------------------------------------------------------------


class Track1CircuitEvaluator:
    """Fast batched topological-depth PyTorch evaluator for Track-1 NEAT DAGs.

    Generalizes ``efe_picbreeder.cppn.renderer.CPPNRenderer`` from ``4 -> 3`` image
    grids to arbitrary ``X in R^{N x r} -> Y in (0, 1)^{B x N x d_out}`` using
    batched ``torch.bmm`` per topological depth.
    """

    def __init__(
        self,
        num_inputs: int = 6,
        num_outputs: int = 1,
        output_mode: Literal["sigmoid", "identity", "tanh"] = "sigmoid",
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_inputs = int(num_inputs)
        self.num_outputs = int(num_outputs)
        if output_mode not in ("sigmoid", "identity", "tanh"):
            raise ValueError(f"Unsupported output_mode={output_mode!r}")
        self.output_mode: Literal["sigmoid", "identity", "tanh"] = output_mode
        self.device = torch.device(device)

    def map_output(self, raw_out: torch.Tensor) -> torch.Tensor:
        """Apply bounded smooth output activation matching LayerizedDAG & SGD twins."""
        safe = torch.nan_to_num(raw_out, nan=0.0, posinf=50.0, neginf=-50.0)
        if self.output_mode == "sigmoid":
            return torch.sigmoid(safe)
        if self.output_mode == "tanh":
            return torch.tanh(safe)
        return safe

    @torch.no_grad()
    def evaluate_batch(
        self,
        genomes: Sequence[Genome],
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate ``B`` heterogeneous NEAT genomes on ``coords [N, r]``.

        Returns tensor of shape ``(B, N, d_out)`` in float32 on ``self.device``.
        """
        if not genomes:
            raise ValueError("genomes must be non-empty.")
        if coords.ndim != 2 or int(coords.shape[1]) != self.num_inputs:
            raise ValueError(
                f"Expected coords shape (N, {self.num_inputs}), got {tuple(coords.shape)}."
            )

        batch_size = len(genomes)
        num_points = int(coords.shape[0])
        num_inputs = self.num_inputs
        num_outputs = self.num_outputs

        depths_list = [g.topological_depths() for g in genomes]
        n_max = max(max(len(g.nodes) for g in genomes), num_inputs)
        l_max = max(max(d.values(), default=0) for d in depths_list)

        depth_nodes: list[dict[int, tuple[int, list[tuple[int, int, float]]]]] = [
            {} for _ in range(l_max)
        ]
        depth_edges: list[dict[int, list[tuple[int, int, float]]]] = [
            {} for _ in range(l_max)
        ]
        out_flat_indices: list[int] = []

        for b_idx, (genome, depths) in enumerate(zip(genomes, depths_list)):
            inputs = genome.input_ids()
            if len(inputs) != num_inputs:
                raise ValueError(
                    f"Genome {genome.genome_id} has {len(inputs)} inputs, expected {num_inputs}."
                )
            id_to_slot: dict[int, int] = {nid: slot for slot, nid in enumerate(inputs)}

            by_depth: dict[int, list[int]] = {}
            for nid in sorted(genome.nodes.keys()):
                node = genome.nodes[nid]
                if node.kind != NodeKind.INPUT:
                    d = depths[nid]
                    if d >= 1:
                        by_depth.setdefault(d, []).append(nid)

            next_slot = len(inputs)
            slot_starts: dict[int, int] = {}
            for d in sorted(by_depth.keys()):
                slot_starts[d] = next_slot
                entries: list[tuple[int, int, float]] = []
                for nid in by_depth[d]:
                    node = genome.nodes[nid]
                    id_to_slot[nid] = next_slot
                    entries.append((next_slot, int(node.activation_id), float(node.bias)))
                    next_slot += 1
                depth_nodes[d - 1][b_idx] = (slot_starts[d], entries)

            for conn in genome.connections.values():
                if conn.enabled and conn.in_id in id_to_slot and conn.out_id in id_to_slot:
                    dst_d = depths[conn.out_id]
                    if dst_d >= 1:
                        dst_local = id_to_slot[conn.out_id] - slot_starts[dst_d]
                        depth_edges[dst_d - 1].setdefault(b_idx, []).append(
                            (dst_local, id_to_slot[conn.in_id], float(conn.weight))
                        )

            base_offset = b_idx * n_max
            outs = genome.output_ids()
            if len(outs) != num_outputs:
                raise ValueError(
                    f"Genome {genome.genome_id} has {len(outs)} outputs, expected {num_outputs}."
                )
            for oid in outs:
                out_flat_indices.append(base_offset + id_to_slot[oid])

        float_chunks: list[torch.Tensor] = []
        float_offset = 0
        int_values: list[int] = []

        def _alloc_int(vals: list[int]) -> tuple[int, int]:
            st = len(int_values)
            int_values.extend(vals)
            return st, len(int_values)

        out_idx_slice = _alloc_int(out_flat_indices)
        depth_plans: list[
            tuple[
                int,
                bool,
                tuple[int, int] | None,
                int,
                int,
                tuple[int, int] | None,
                tuple[int, int],
                list[tuple[int, tuple[int, int] | None, tuple[int, int], bool]],
            ]
        ] = []

        for d_idx in range(l_max):
            nodes_d = depth_nodes[d_idx]
            if not nodes_d:
                continue
            edges_d = depth_edges[d_idx]
            active_bs = sorted(nodes_d.keys())
            b_act = len(active_bs)
            all_active = b_act == batch_size
            active_bs_slice = None if all_active else _alloc_int(active_bs)

            k_max = max(len(nodes_d[b][1]) for b in active_bs)
            max_src_slot = -1
            for b in active_bs:
                for _, src_slot, _ in edges_d.get(b, ()):
                    if src_slot > max_src_slot:
                        max_src_slot = src_slot
            src_max = max_src_slot + 1

            w_sub = (
                torch.zeros((b_act, k_max, src_max), dtype=torch.float32)
                if src_max > 0
                else None
            )
            bias_sub = torch.zeros((b_act, k_max, 1), dtype=torch.float32)
            act_src: list[list[int]] = [[] for _ in range(NUM_TRACK1_ACTIVATIONS)]
            act_dst: list[list[int]] = [[] for _ in range(NUM_TRACK1_ACTIVATIONS)]

            for i, b in enumerate(active_bs):
                _, node_entries = nodes_d[b]
                pre_base = i * k_max
                st_base = b * n_max
                for j, (dst_slot, aid, b_val) in enumerate(node_entries):
                    bias_sub[i, j, 0] = b_val
                    act_src[aid].append(pre_base + j)
                    act_dst[aid].append(st_base + dst_slot)
                if w_sub is not None:
                    for dst_local, src_slot, wt in edges_d.get(b, ()):
                        w_sub[i, dst_local, src_slot] += wt

            if w_sub is not None:
                wn = w_sub.numel()
                w_slice: tuple[int, int] | None = (float_offset, float_offset + wn)
                float_chunks.append(w_sub.reshape(-1))
                float_offset += wn
            else:
                w_slice = None

            bn = bias_sub.numel()
            bias_slice = (float_offset, float_offset + bn)
            float_chunks.append(bias_sub.reshape(-1))
            float_offset += bn

            total_pre = b_act * k_max
            act_groups: list[tuple[int, tuple[int, int] | None, tuple[int, int], bool]] = []
            for a in range(NUM_TRACK1_ACTIVATIONS):
                if act_src[a]:
                    is_full = (
                        len(act_src[a]) == total_pre
                        and act_src[a][0] == 0
                        and act_src[a][-1] == total_pre - 1
                    )
                    src_s = None if is_full else _alloc_int(act_src[a])
                    dst_s = _alloc_int(act_dst[a])
                    act_groups.append((a, src_s, dst_s, is_full))

            depth_plans.append(
                (b_act, all_active, active_bs_slice, k_max, src_max, w_slice, bias_slice, act_groups)
            )

        float_buf = (
            torch.cat(float_chunks, dim=0).to(self.device)
            if float_chunks
            else torch.empty(0, dtype=torch.float32, device=self.device)
        )
        int_buf = torch.tensor(int_values, dtype=torch.int64, device=self.device)

        x_t = coords.to(device=self.device, dtype=torch.float32).transpose(0, 1).contiguous()  # (r, N)
        state = torch.zeros((batch_size, n_max, num_points), dtype=torch.float32, device=self.device)
        state[:, :num_inputs, :] = x_t.unsqueeze(0)
        state_flat = state.view(batch_size * n_max, num_points)

        for b_act, all_active, active_bs_slice, k_max, src_max, w_slice, bias_slice, act_groups in depth_plans:
            bias_sub = float_buf[bias_slice[0] : bias_slice[1]].view(b_act, k_max, 1)
            if src_max > 0 and w_slice is not None:
                w_sub = float_buf[w_slice[0] : w_slice[1]].view(b_act, k_max, src_max)
                if all_active:
                    state_in = state[:, :src_max, :]
                else:
                    assert active_bs_slice is not None
                    active_bs_t = int_buf[active_bs_slice[0] : active_bs_slice[1]]
                    state_in = state[:, :src_max, :].index_select(0, active_bs_t)
                pre = torch.bmm(w_sub, state_in)
                pre.add_(bias_sub)
                pre_flat = pre.view(b_act * k_max, num_points)
            else:
                pre_flat = bias_sub.expand(b_act, k_max, num_points).reshape(b_act * k_max, num_points)

            for a, src_s, dst_s, is_full in act_groups:
                vals = pre_flat if is_full else pre_flat.index_select(0, int_buf[src_s[0] : src_s[1]])
                activated = torch.nan_to_num(
                    TRACK1_ACTIVATION_FNS[a](vals), nan=0.0, posinf=1e6, neginf=-1e6
                )
                state_flat.index_copy_(0, int_buf[dst_s[0] : dst_s[1]], activated)

        out_idx = int_buf[out_idx_slice[0] : out_idx_slice[1]]
        raw_out = state_flat.index_select(0, out_idx).view(batch_size, num_outputs, num_points)
        mapped = self.map_output(raw_out)  # (B, d_out, N)
        return mapped.transpose(1, 2).contiguous()  # (B, N, d_out)

    @torch.no_grad()
    def evaluate_single_reference(
        self,
        genome: Genome,
        coords: torch.Tensor,
    ) -> torch.Tensor:
        """Unbatched node-by-node topological reference evaluator returning ``(N, d_out)``."""
        x = coords.to(device=self.device, dtype=torch.float32)
        n_pts = int(x.shape[0])
        depths = genome.topological_depths()
        values: dict[int, torch.Tensor] = {}
        for idx, nid in enumerate(genome.input_ids()):
            values[nid] = x[:, idx]

        incoming: dict[int, list[tuple[int, float]]] = {nid: [] for nid in genome.nodes}
        for c in genome.connections.values():
            if c.enabled and c.in_id in genome.nodes and c.out_id in genome.nodes:
                incoming[c.out_id].append((c.in_id, float(c.weight)))

        max_d = max(depths.values(), default=0)
        for d in range(1, max_d + 1):
            for nid, nd in depths.items():
                if nd != d:
                    continue
                node = genome.nodes[nid]
                acc = torch.full((n_pts,), float(node.bias), dtype=torch.float32, device=self.device)
                for src, wt in incoming[nid]:
                    acc = acc + wt * values[src]
                values[nid] = torch.nan_to_num(
                    TRACK1_ACTIVATION_FNS[int(node.activation_id)](acc),
                    nan=0.0,
                    posinf=1e6,
                    neginf=-1e6,
                )

        outs = torch.stack([values[oid] for oid in genome.output_ids()], dim=-1)  # (N, d_out)
        return self.map_output(outs)


# ---------------------------------------------------------------------------
# 4. Offline Frozen Teacher Corpus Dataset & Extraction
# ---------------------------------------------------------------------------


def load_multidomain_corpus(
    n_docs: int = 4096,
    seed: int = 42,
    *,
    allow_synthetic_fallback: bool = False,
) -> tuple[list[str], str]:
    """Load ``n_docs`` clean, unique multi-domain real texts from cached WikiText-2.

    If WikiText cannot be loaded or yields fewer than ``n_docs`` usable documents, a
    ``RuntimeError`` naming the cause is raised, unless ``allow_synthetic_fallback=True``,
    in which case a deterministic templated synthetic corpus is returned with source
    label ``"deterministic_multidomain_fallback"`` (for isolated CI only; it is not a
    substitute for real text in reported experiments).
    """
    clean_re = re.compile(r"\s+")
    failure: str
    try:
        from datasets import load_dataset

        ds = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            download_mode="reuse_dataset_if_exists",
        )
        candidates: list[str] = []
        seen: set[str] = set()
        for split_name in ("train", "validation", "test"):
            for row in ds[split_name]:
                txt = row["text"].strip()
                if not txt or txt.startswith("="):
                    continue
                txt = txt.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
                txt = clean_re.sub(" ", txt).strip()
                if 60 <= len(txt) <= 420 and sum(c.isalpha() for c in txt) / max(1, len(txt)) > 0.68:
                    key = txt[:60].lower()
                    if key not in seen:
                        seen.add(key)
                        candidates.append(txt)
        if len(candidates) >= n_docs:
            rng = random.Random(seed)
            chosen = rng.sample(candidates, n_docs)
            return chosen, "Salesforce/wikitext:wikitext-2-raw-v1 (train+val+test)"
        failure = f"WikiText-2 yielded {len(candidates)} usable documents, fewer than n_docs={n_docs}"
    except Exception as exc:
        failure = f"WikiText-2 could not be loaded: {exc!r}"

    if not allow_synthetic_fallback:
        raise RuntimeError(
            f"load_multidomain_corpus: {failure}. Pass allow_synthetic_fallback=True to use the "
            "templated synthetic corpus instead."
        )

    # Deterministic multi-domain fallback for isolated CI environments (opt-in only)
    domains = [
        "Astronomy", "Biology", "Chemistry", "Economics", "Geology", "History",
        "Literature", "Mathematics", "Medicine", "Music", "Physics", "Architecture",
        "Botany", "Linguistics", "Meteorology", "Oceanography",
    ]
    mechanisms = [
        "oscillatory feedback loops", "phase transitions", "resource gradients",
        "hierarchical modularity", "symmetry breaking", "adaptive specialization",
        "network percolation", "conservation laws", "nonlinear resonance",
        "structural differentiation", "stochastic resonance", "spatial clustering",
    ]
    contexts = [
        "deep marine ecosystems", "galactic accretion disks", "urban infrastructure",
        "cellular metabolic pathways", "historical trade routes", "symphonic counterpoint",
        "tectonic plate boundaries", "financial liquidity networks",
    ]
    rng = random.Random(seed)
    synth: list[str] = []
    for i in range(n_docs):
        d = domains[i % len(domains)]
        m = mechanisms[(i // len(domains)) % len(mechanisms)]
        c = contexts[rng.randrange(len(contexts))]
        synth.append(
            f"Empirical studies in {d} reveal how {m} shape behavior across {c} in observation {i + 1}."
        )
    return synth, "deterministic_multidomain_fallback"


@dataclass
class TeacherConceptDataset:
    """Offline frozen FER-Teacher corpus coordinates ``X`` and curated SAE fields ``A``.

    Attributes:
        teacher_name: Human-readable teacher identifier (e.g. ``gemma3_1b_l17``).
        model_id: HuggingFace repo ID (no local paths).
        sae_id: Pretrained SAE repo ID.
        corpus_source: Dataset source label.
        coords: ``(N, r)`` float32 frozen unsupervised early-layer coordinates
            ``(pc0, pc1, pc2, pc3, radial_d, 1.0)``.
        concept_fields: ``(N, M)`` float32 calibrated Teacher SAE concept fields
            ``tilde_s_k^+(x_i) = tanh(a_k(x_i) / s_k^+) in [0, 1)``.
        neg_fields: ``(N, A_neg)`` float32 negative degeneracy control fields: the mean activation of
            all concepts, fixed noise fields, and syntax/punctuation SAE latents if the curator finds any.
            Both language-model teachers of the stored runs have none, i.e. seven fields.
        concept_labels: Length-``M`` list of human-readable labels (from logit-lens).
        concept_sae_indices: ``(M,)`` int64 original SAE feature IDs.
        func_basis: ``(N, d_epi)`` float32 frozen semantic projection basis derived
            from whitened late-layer Teacher residuals for RFF-BLR BALD.
        split_indices: Tuple of ``V = 2`` disjoint index tensors ``(idx_0, idx_1)``.
        symmetry_flip_axes: Coordinate indices ``(0, 1, 2, 3)`` supporting exact
            coordinate-reflection group ``G_dom`` (leaving radial ``4`` & bias ``5`` invariant).
        metadata: JSON-serializable extraction provenance & curation stats.
    """

    teacher_name: str
    model_id: str
    sae_id: str
    corpus_source: str
    coords: torch.Tensor  # (N, 6)
    concept_fields: torch.Tensor  # (N, M) in [0, 1)
    neg_fields: torch.Tensor  # (N, A_neg) in [0, 1)
    concept_labels: list[str]
    concept_sae_indices: torch.Tensor  # (M,)
    func_basis: torch.Tensor  # (N, d_epi)
    split_indices: tuple[torch.Tensor, torch.Tensor]
    symmetry_flip_axes: tuple[int, ...] = (0, 1, 2, 3)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_points(self) -> int:
        return int(self.coords.shape[0])

    @property
    def num_inputs(self) -> int:
        return int(self.coords.shape[1])

    @property
    def num_concepts(self) -> int:
        return int(self.concept_fields.shape[1])

    @property
    def num_negatives(self) -> int:
        return int(self.neg_fields.shape[1])

    @property
    def epi_dim(self) -> int:
        return int(self.func_basis.shape[1])

    def save(self, path: str) -> None:
        torch.save(
            {
                "teacher_name": self.teacher_name,
                "model_id": self.model_id,
                "sae_id": self.sae_id,
                "corpus_source": self.corpus_source,
                "coords": self.coords.cpu(),
                "concept_fields": self.concept_fields.cpu(),
                "neg_fields": self.neg_fields.cpu(),
                "concept_labels": list(self.concept_labels),
                "concept_sae_indices": self.concept_sae_indices.cpu(),
                "func_basis": self.func_basis.cpu(),
                "split_indices": (self.split_indices[0].cpu(), self.split_indices[1].cpu()),
                "symmetry_flip_axes": tuple(self.symmetry_flip_axes),
                "metadata": dict(self.metadata),
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "TeacherConceptDataset":
        d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            teacher_name=str(d["teacher_name"]),
            model_id=str(d["model_id"]),
            sae_id=str(d["sae_id"]),
            corpus_source=str(d["corpus_source"]),
            coords=d["coords"].float(),
            concept_fields=d["concept_fields"].float(),
            neg_fields=d["neg_fields"].float(),
            concept_labels=[str(x) for x in d["concept_labels"]],
            concept_sae_indices=d["concept_sae_indices"].long(),
            func_basis=d["func_basis"].float(),
            split_indices=(d["split_indices"][0].long(), d["split_indices"][1].long()),
            symmetry_flip_axes=tuple(int(a) for a in d.get("symmetry_flip_axes", (0, 1, 2, 3))),
            metadata=dict(d.get("metadata", {})),
        )


def _build_unsupervised_early_coords(
    early_residuals: torch.Tensor,
    *,
    num_pcs: int = 4,
    r_rogue_early: int = 1,
    soft_bound: float = 2.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Construct frozen ``(N, num_pcs + 2)`` manifold coordinates strictly from early residuals.

    Layout: ``[x_0, x_1, x_2, x_3, radial_d, 1.0]`` where ``x_0..x_3`` are standardized,
    softly bounded orthogonal non-rogue early-layer semantic PCs, ``radial_d`` is the
    sign-flip-invariant RMS radius, and the final column is constant bias ``1.0``.
    """
    h = early_residuals.detach().cpu().double()
    n, d = int(h.shape[0]), int(h.shape[1])
    mu = h.mean(dim=0, keepdim=True)
    hc = h - mu
    cov = (hc.T @ hc) / float(max(1, n))
    cov = 0.5 * (cov + cov.T)
    eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov)
    eigvals = torch.flip(eigvals_asc, dims=(0,)).clamp_min(0.0)
    eigvecs = torch.flip(eigvecs_asc, dims=(1,))

    # Deterministic sign canonicalization
    max_abs = eigvecs.abs().argmax(dim=0)
    signs = torch.sign(eigvecs[max_abs, torch.arange(d)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    eigvecs = eigvecs * signs.unsqueeze(0)

    start = min(max(0, int(r_rogue_early)), max(0, d - num_pcs))
    u_sel = eigvecs[:, start : start + num_pcs]  # (d, 4)
    lam_sel = eigvals[start : start + num_pcs]
    proj = hc @ u_sel  # (N, 4)

    # Standardize to zero mean, unit std, then smoothly bound outliers via soft_bound * tanh(z / soft_bound)
    proj = (proj - proj.mean(dim=0, keepdim=True)) / proj.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    if soft_bound > 0.0:
        proj = soft_bound * torch.tanh(proj / soft_bound)
        # Re-center & rescale softly so std == 1.0 cleanly
        proj = (proj - proj.mean(dim=0, keepdim=True)) / proj.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)

    radial = torch.sqrt(proj.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12))
    bias = torch.ones((n, 1), dtype=torch.float64)
    coords = torch.cat([proj, radial, bias], dim=1).float()

    var_tot = float(eigvals.sum().item())
    info = {
        "num_pcs": int(num_pcs),
        "r_rogue_early": int(start),
        "pc_explained_var_share": [float(v.item() / max(1e-12, var_tot)) for v in lam_sel],
        "coord_means": [float(x) for x in coords.mean(dim=0).tolist()],
        "coord_stds": [float(x) for x in coords.std(dim=0, unbiased=False).tolist()],
    }
    return coords, info


def _build_neg_control_fields(
    pos_fields: torch.Tensor,
    sae_neg_fields: torch.Tensor | None,
    *,
    num_random_controls: int = 6,
    seed: int = 42,
) -> torch.Tensor:
    """Assemble ``D_-`` negative degeneracy fields: syntax SAE latents if given, global density, noise.

    A tensor without columns means that the curator was asked for syntax latents and returned none, which is
    reported. Without degeneracy examples it wants latents that fire on more than ``f_max`` of all tokens and in at
    most a quarter of the documents, and hardly any latent does both.
    """
    n = int(pos_fields.shape[0])
    parts: list[torch.Tensor] = []

    if sae_neg_fields is not None and int(sae_neg_fields.shape[1]) > 0:
        parts.append(sae_neg_fields.detach().cpu().float())
    elif sae_neg_fields is not None:
        warnings.warn("no syntax latent passed the curator: the control fields are the mean activation and noise", stacklevel=2)

    # Global concept-density "everything-on" control blocks generic activity gaming
    global_density = pos_fields.mean(dim=1, keepdim=True).float()
    if float(global_density.std(unbiased=False).item()) > 1e-6:
        parts.append(global_density)

    # Fixed orthogonalized random noise degeneracy controls
    gen = torch.Generator(device="cpu").manual_seed(seed + 505)
    noise = torch.sigmoid(torch.randn((n, max(2, int(num_random_controls))), generator=gen, dtype=torch.float32))
    parts.append(noise)
    return torch.cat(parts, dim=1)


def _make_disjoint_splits(n_points: int, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n_points, generator=gen)
    half = n_points // 2
    return perm[:half].sort().values, perm[half : 2 * half].sort().values


@torch.no_grad()
def extract_teacher_corpus_dataset(
    encoder: LLMTeacherSAEEncoder,
    texts: Sequence[str],
    *,
    teacher_name: str,
    model_id: str,
    sae_id: str,
    corpus_source: str = "Salesforce/wikitext:wikitext-2-raw-v1",
    early_layer: int | None = None,
    target_m: int = 64,
    curation_n: int = 1024,
    batch_size: int = 48,
    max_length: int = 64,
    d_white: int = 128,
    d_epi: int = 64,
    r_rogue_late: int = 3,
    r_rogue_early: int = 1,
    seed: int = 42,
) -> TeacherConceptDataset:
    """One-time offline extraction of ``X in R^{N x 6}`` and ``M=64`` SAE fields ``A in [0, 1)^{N x M}``.

    Uses a single truncated forward pass over all ``N`` texts with a read-only forward hook
    on ``early_layer`` (~25% depth) to simultaneously capture early-layer manifold coordinates
    and mid-to-late-layer curated Teacher SAE fields with zero redundant LLM passes.
    """
    if encoder.sae is None:
        raise ValueError("extract_teacher_corpus_dataset requires an encoder with a loaded PureTorchSAE.")

    t0 = time.perf_counter()
    text_list = [str(t) for t in texts]
    n_docs = len(text_list)
    if n_docs < 64:
        raise ValueError(f"Need at least 64 texts for corpus extraction, got {n_docs}.")

    resolved_early = (
        int(early_layer)
        if early_layer is not None
        else max(1, min(encoder.num_prefix_layers - 2, int(round(0.22 * encoder.num_layers))))
    )
    if not (0 <= resolved_early < encoder.num_prefix_layers):
        raise ValueError(
            f"early_layer={resolved_early} must lie in [0, {encoder.num_prefix_layers - 1}]."
        )

    # Read-only hook capturing early-layer hidden states inside the single truncated pass
    captured_early: list[torch.Tensor] = []

    def _early_hook(_module: Any, _inp: Any, out: Any) -> None:
        h_out = out[0] if isinstance(out, tuple) else out
        captured_early.append(h_out.detach())

    # Pass 1a: Run 7-stage curator on calibration subset (first curation_n docs)
    cal_n = min(n_docs, max(256, int(curation_n)))
    cal_texts = text_list[:cal_n]
    cal_late_chunks: list[torch.Tensor] = []
    for i in range(0, cal_n, batch_size):
        enc = encoder.encode_batch(
            cal_texts[i : i + batch_size],
            max_length=max_length,
            concept_idx=torch.arange(min(8, encoder.sae.d_sae)),
        )
        cal_late_chunks.append(enc.pooled_residual)
    cal_late = torch.cat(cal_late_chunks, dim=0)

    eff_d_white = min(int(d_white), int(cal_late.shape[1]) - r_rogue_late - 1, cal_n - r_rogue_late - 2)
    whitening = FrozenWhiteningProjection(
        r_rogue=r_rogue_late,
        d_out=eff_d_white,
        eta_shrinkage=0.10,
    ).fit(cal_late)

    # Request extra candidates (up to 160) so we can keep the cleanest M=64 concepts with strong manifold structure
    cur_target = max(int(target_m), 96)
    bank = curate_concept_bank(
        encoder,
        whitening,
        cal_texts,
        config=CurationConfig(
            target_m=cur_target,
            target_neg_sae=12,
            f_min=5e-4,
            f_max=0.10,
            min_semantic_token_frac=0.35,
            max_single_token_conc=0.70,
            max_early_pos_conc=0.70,
            dedup_threshold=0.70,
            scale_quantile=0.75,
            top_q=0.20,
            batch_size=min(32, batch_size),
            max_length=max_length,
        ),
    )

    if bank.num_pos_sae < max(8, target_m // 2):
        # Relax logit-lens semantic fraction slightly only if a small/synthetic model yields too few
        bank = curate_concept_bank(
            encoder,
            whitening,
            cal_texts,
            config=CurationConfig(
                target_m=cur_target,
                target_neg_sae=12,
                f_min=2e-4,
                f_max=0.15,
                min_semantic_token_frac=0.20,
                max_single_token_conc=0.80,
                max_early_pos_conc=0.80,
                dedup_threshold=0.75,
                scale_quantile=0.75,
                top_q=0.20,
                batch_size=min(32, batch_size),
                max_length=max_length,
            ),
        )

    # Trim curated bank cleanly to target_m (keeping top logit-lens/entropy ranked concepts!)
    m_keep = min(int(target_m), bank.num_pos_sae)
    pos_idx = bank.pos_sae_indices[:m_keep]
    pos_scales = bank.pos_scales[:m_keep].clamp_min(1e-4)
    pos_tokens = bank.pos_top_tokens[:m_keep]
    neg_idx = bank.neg_sae_indices
    neg_scales = bank.neg_scales.clamp_min(1e-4)
    all_idx = torch.cat([pos_idx, neg_idx], dim=0)

    # Pass 2: Single fast column-sliced truncated pass over ALL N=4,096 texts capturing BOTH early & late
    hook_handle = encoder._layers[resolved_early].register_forward_hook(_early_hook)
    early_chunks: list[torch.Tensor] = []
    late_chunks: list[torch.Tensor] = []
    sae_chunks: list[torch.Tensor] = []
    try:
        for i in range(0, n_docs, batch_size):
            captured_early.clear()
            enc = encoder.encode_batch(
                text_list[i : i + batch_size],
                concept_idx=all_idx,
                top_q=0.20,
                max_length=max_length,
                return_hidden_at_hook=False,
                return_dark_matter=False,
            )
            assert len(captured_early) == 1, f"Expected 1 early-layer hook call, got {len(captured_early)}"
            h_early_seq = captured_early[0].float().cpu()  # (B, S, d_model)
            cmask = enc.content_mask.unsqueeze(-1).float().cpu()
            early_pooled = (h_early_seq * cmask).sum(dim=1) / cmask.sum(dim=1).clamp_min(1.0)
            early_chunks.append(early_pooled)
            late_chunks.append(enc.pooled_residual)
            assert enc.sae_pooled is not None
            sae_chunks.append(enc.sae_pooled)
    finally:
        hook_handle.remove()

    early_all = torch.cat(early_chunks, dim=0)  # (N, d_model)
    late_all = torch.cat(late_chunks, dim=0)  # (N, d_model)
    sae_all = torch.cat(sae_chunks, dim=0)  # (N, m_keep + A_neg)

    # Calibrated positive & negative SAE fields: tanh(a_k / s_k^+) in [0, 1)
    a_pos_raw = sae_all[:, :m_keep].clamp_min(0.0)
    pos_fields = torch.tanh(a_pos_raw / pos_scales.unsqueeze(0))

    a_neg_raw = sae_all[:, m_keep : m_keep + int(neg_idx.numel())].clamp_min(0.0)
    sae_neg_fields = torch.tanh(a_neg_raw / neg_scales.unsqueeze(0))  # (N, A_sae), A_sae = 0 if the curator found none

    neg_fields = _build_neg_control_fields(pos_fields, sae_neg_fields, seed=seed)

    # Build strictly unsupervised early-layer coordinates X in R^{N x 6}
    coords, coord_info = _build_unsupervised_early_coords(
        early_all, num_pcs=4, r_rogue_early=r_rogue_early
    )

    # Build strictly frozen functional-space semantic projection basis U_func from whitened late residuals
    z_late = whitening.transform(late_all, dtype=torch.float64)  # (N, d_white)
    zc_late = z_late - z_late.mean(dim=0, keepdim=True)
    # Use top d_epi columns of whitened late residuals normalized per column -> (N, d_epi)
    u_svd, _, _ = torch.linalg.svd(zc_late, full_matrices=False)
    eff_d_epi = min(int(d_epi), int(u_svd.shape[1]))
    func_basis = u_svd[:, :eff_d_epi].float().contiguous()  # orthonormal columns: U^T U = I

    # Construct clean human-readable labels from logit-lens top promoted tokens
    concept_labels: list[str] = []
    used_labels: set[str] = set()
    for k in range(m_keep):
        fid = int(pos_idx[k].item())
        toks = [t for t in pos_tokens[k] if t and t.isascii()][:2] if k < len(pos_tokens) else []
        base_lbl = "_".join(re.sub(r"[^A-Za-z0-9]+", "", t).lower() for t in toks if re.sub(r"[^A-Za-z0-9]+", "", t))
        lbl = f"f{fid}_{base_lbl}" if base_lbl else f"sae_f{fid}"
        if lbl in used_labels:
            lbl = f"{lbl}_{k}"
        used_labels.add(lbl)
        concept_labels.append(lbl)

    split_0, split_1 = _make_disjoint_splits(n_docs, seed=seed)
    elapsed_s = time.perf_counter() - t0

    # Active density stats of curated M=64 fields across full N=4,096 corpus
    active_fracs = (pos_fields > 0.05).float().mean(dim=0)
    meta = {
        "n_docs": n_docs,
        "early_layer": resolved_early,
        "late_hook_layer": int(encoder.hook_layer),
        "late_hook_site": str(encoder.hook_site),
        "num_layers": int(encoder.num_layers),
        "d_model": int(encoder.d_model),
        "d_sae": int(encoder.sae.d_sae),
        "apply_b_dec_to_input": bool(encoder.sae.apply_b_dec_to_input),
        "m_concepts": m_keep,
        "num_neg_controls": int(neg_fields.shape[1]),
        "num_syntax_controls": int(neg_idx.numel()),
        "d_epi": eff_d_epi,
        "extraction_wall_s": round(elapsed_s, 2),
        "mean_concept_active_frac": float(active_fracs.mean().item()),
        "min_concept_active_frac": float(active_fracs.min().item()),
        "max_concept_active_frac": float(active_fracs.max().item()),
        "early_coords_info": coord_info,
        "curation_stage_stats": dict(bank.stage_stats),
    }

    return TeacherConceptDataset(
        teacher_name=teacher_name,
        model_id=model_id,
        sae_id=sae_id,
        corpus_source=corpus_source,
        coords=coords,
        concept_fields=pos_fields.float(),
        neg_fields=neg_fields.float(),
        concept_labels=concept_labels,
        concept_sae_indices=pos_idx.long(),
        func_basis=func_basis,
        split_indices=(split_0, split_1),
        symmetry_flip_axes=(0, 1, 2, 3),
        metadata=meta,
    )


def make_synthetic_teacher_dataset(
    n_points: int = 512,
    m_concepts: int = 24,
    d_epi: int = 32,
    seed: int = 42,
) -> TeacherConceptDataset:
    """Create a fast deterministic synthetic TeacherConceptDataset for unit tests & dry runs.

    Generates structured multi-factor concept fields over 4D standardized coordinates +
    radial ``d`` + bias ``1`` (sparse non-negative calibrated ``[0, 1)`` fields matching
    real Teacher SAE geometry) so every Track-1 invariant can be tested cleanly on CPU in <1 s.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_pc = torch.randn((n_points, 4), generator=gen, dtype=torch.float32)
    x_pc = (x_pc - x_pc.mean(dim=0, keepdim=True)) / x_pc.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    x_pc = 2.5 * torch.tanh(x_pc / 2.5)
    x_pc = (x_pc - x_pc.mean(dim=0, keepdim=True)) / x_pc.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    radial = torch.sqrt(x_pc.pow(2).mean(dim=1, keepdim=True).clamp_min(1e-12))
    bias = torch.ones((n_points, 1), dtype=torch.float32)
    coords = torch.cat([x_pc, radial, bias], dim=1)

    # Construct M diverse sparse localized / periodic / symmetric concept fields in [0, 1)
    fields: list[torch.Tensor] = []
    labels: list[str] = []
    for k in range(m_concepts):
        ax1 = k % 4
        ax2 = (k + 1 + (k // 4)) % 4
        mode = k % 6
        if mode == 0:
            raw = torch.exp(-1.8 * (x_pc[:, ax1] - 0.8).pow(2)) - 0.35
        elif mode == 1:
            raw = torch.exp(-1.8 * (x_pc[:, ax1] + 0.8).pow(2)) - 0.35
        elif mode == 2:
            raw = torch.exp(-1.4 * (x_pc[:, ax1].pow(2) + x_pc[:, ax2].pow(2))) - 0.30
        elif mode == 3:
            raw = torch.sin(1.4 * x_pc[:, ax1]) * torch.exp(-0.4 * radial.squeeze(1).pow(2)) - 0.25
        elif mode == 4:
            raw = torch.cos(1.6 * x_pc[:, ax1]) - 0.35
        else:
            raw = torch.tanh(1.5 * x_pc[:, ax1]) * torch.tanh(1.5 * x_pc[:, ax2]) - 0.20
        # Add realistic corpus noise + JumpReLU-style sparsity + conditional-active tanh calibration
        noise = 0.08 * torch.randn((n_points,), generator=gen, dtype=torch.float32)
        act = F.relu(raw + noise)
        pos = act[act > 0]
        scale = float(torch.quantile(pos, 0.75).item()) if int(pos.numel()) >= 4 else 1.0
        fields.append(torch.tanh(act / max(1e-4, scale)))
        labels.append(f"synth_c{k:02d}_ax{ax1}")

    concept_fields = torch.stack(fields, dim=1)  # (N, M)
    neg_fields = _build_neg_control_fields(concept_fields, None, num_random_controls=6, seed=seed)

    # Build orthonormal functional basis spanning concept + coordinate subspace
    basis_src = torch.cat([concept_fields, x_pc, radial, torch.randn((n_points, max(8, d_epi)), generator=gen)], dim=1)
    basis_c = basis_src - basis_src.mean(dim=0, keepdim=True)
    u_svd, _, _ = torch.linalg.svd(basis_c.double(), full_matrices=False)
    eff_d = min(d_epi, int(u_svd.shape[1]))
    func_basis = u_svd[:, :eff_d].float().contiguous()

    split_0, split_1 = _make_disjoint_splits(n_points, seed=seed)
    return TeacherConceptDataset(
        teacher_name="synthetic_teacher",
        model_id="synthetic/mock-teacher",
        sae_id="synthetic/mock-sae",
        corpus_source="synthetic_multifactor",
        coords=coords,
        concept_fields=concept_fields,
        neg_fields=neg_fields,
        concept_labels=labels,
        concept_sae_indices=torch.arange(m_concepts, dtype=torch.long),
        func_basis=func_basis,
        split_indices=(split_0, split_1),
        symmetry_flip_axes=(0, 1, 2, 3),
        metadata={"synthetic": True, "n_docs": n_points, "m_concepts": m_concepts, "d_epi": eff_d},
    )


# ---------------------------------------------------------------------------
# 5. Goal-Free Unlabeled-Field Split-Corpus EoT Scorer
# ---------------------------------------------------------------------------


@dataclass
class Track1ScoredBatch:
    """Goal-free split-corpus EoT scores and epistemic embeddings for a batch of students."""

    fields: torch.Tensor  # (B, N)
    z_views: torch.Tensor  # (B, 2, d_epi) float64 unit vectors on S^{d_epi - 1}
    z_mean: torch.Tensor  # (B, d_epi) float32 unit vector
    s_pos_views: torch.Tensor  # (B, 2, M) positive-tail concept alignments
    s_neg_views: torch.Tensor  # (B, 2, A) negative-control alignments
    s_pos_mean: torch.Tensor  # (B, M) mean concept alignment across V=2 splits
    u_broad_views: torch.Tensor  # (B, 2)
    u_eot: torch.Tensor  # (B,) mandatory ddof=0 u_EoT^sd + R_nat
    eot_margin: torch.Tensor  # (B,) mandatory ddof=0 margin + R_nat
    u_detail_eot_all: torch.Tensor  # (B, M) symmetric detail score per concept (ddof=0)
    u_detail_eot_best: torch.Tensor  # (B,) u_detail_eot at best_concept_idx
    best_concept_idx: torch.Tensor  # (B,) int64
    r_nat: torch.Tensor  # (B,) <= 0.0 (0.0 identically on valid non-constant fields)


class Track1FieldScorer:
    """Vectorized goal-free scorer with V=2 split-corpus EoT (mandatory ddof=0).

    Strictly invariant to any permutation of the ``M`` Teacher SAE concept columns!
    """

    def __init__(
        self,
        dataset: TeacherConceptDataset,
        *,
        tau: float = 12.0,
        kappa_amb: float = 1.0,
        min_field_std: float = 0.04,
        eta_const: float = 6.0,
        bleed_weight: float = 0.25,
        bleed_corr_thresh: float = 0.25,
        device: str | torch.device = "cpu",
    ) -> None:
        self.dataset = dataset
        self.tau = float(tau)
        self.kappa_amb = float(kappa_amb)
        self.min_field_std = float(min_field_std)
        self.eta_const = float(eta_const)
        self.bleed_weight = float(bleed_weight)
        self.device = torch.device(device)

        self.idx_v0 = dataset.split_indices[0].to(self.device)
        self.idx_v1 = dataset.split_indices[1].to(self.device)
        self.splits = (self.idx_v0, self.idx_v1)

        # Precompute split-normalized positive SAE fields, positive-tail versions,
        # negative control fields, and frozen functional-space bases for <0.5 ms scoring!
        self._pos_cent_norm: list[torch.Tensor] = []  # each (N_v, M) unit-norm columns
        self._pos_raw_norm: list[torch.Tensor] = []  # each (N_v, M) unit-norm non-neg columns
        self._neg_cent_norm: list[torch.Tensor] = []  # each (N_v, A)
        self._basis_splits: list[torch.Tensor] = []  # each (N_v, d_epi)

        pos_all = dataset.concept_fields.to(device=self.device, dtype=torch.float32)
        neg_all = dataset.neg_fields.to(device=self.device, dtype=torch.float32)
        basis_all = dataset.func_basis.to(device=self.device, dtype=torch.float32)

        for idx_v in self.splits:
            pv = pos_all.index_select(0, idx_v)  # (N_v, M)
            pvc = pv - pv.mean(dim=0, keepdim=True)
            self._pos_cent_norm.append(F.normalize(pvc, p=2, dim=0, eps=1e-8))
            self._pos_raw_norm.append(F.normalize(pv.clamp_min(0.0), p=2, dim=0, eps=1e-8))

            nv = neg_all.index_select(0, idx_v)
            nvc = nv - nv.mean(dim=0, keepdim=True)
            self._neg_cent_norm.append(F.normalize(nvc, p=2, dim=0, eps=1e-8))

            bv = basis_all.index_select(0, idx_v)
            bvc = bv - bv.mean(dim=0, keepdim=True)
            # Re-scale split basis columns uniformly so split projections match global geometry
            self._basis_splits.append(F.normalize(bvc, p=2, dim=0, eps=1e-8))

        # Full-corpus normalized concepts for direct SAE profile projection (used in Fact(r) sweeps)
        pc_full = pos_all - pos_all.mean(dim=0, keepdim=True)
        self._pos_cent_norm_full = F.normalize(pc_full, p=2, dim=0, eps=1e-8)

        # Unrelated-concept mask U(c): True where |corr(A_i, A_j)| < bleed_corr_thresh and i != j
        m = dataset.num_concepts
        corr_mat = (self._pos_cent_norm_full.T @ self._pos_cent_norm_full).abs()  # (M, M)
        unrel = corr_mat < float(bleed_corr_thresh)
        unrel.fill_diagonal_(False)
        self._unrelated_mask = unrel  # (M, M) bool

    @torch.no_grad()
    def compute_sae_profile(self, fields: torch.Tensor) -> torch.Tensor:
        """Compute full-corpus positive-tail SAE alignment profile ``tilde_a(f) in [0, 1]^M``.

        Args:
            fields: ``(B, N)`` or ``(B, N, 1)`` student functional fields.
        """
        f = fields.squeeze(-1) if fields.ndim == 3 else fields
        f = f.to(device=self.device, dtype=torch.float32)
        fc = f - f.mean(dim=1, keepdim=True)
        f_std = fc.std(dim=1, unbiased=False, keepdim=True)
        fn = fc / (torch.linalg.vector_norm(fc, dim=1, keepdim=True).clamp_min(1e-8))
        # Mask near-constant fields to exact 0 alignment
        valid = (f_std.squeeze(1) > 1e-6).float().unsqueeze(1)
        rho = (fn @ self._pos_cent_norm_full).clamp(0.0, 1.0)
        return rho * valid

    @torch.no_grad()
    def compute_r_nat(self, fields: torch.Tensor) -> torch.Tensor:
        """Execution-validity & non-triviality floor ``R_nat(g) <= 0`` (0 on healthy fields)."""
        f = fields.squeeze(-1) if fields.ndim == 3 else fields
        f = f.to(device=self.device, dtype=torch.float32)
        finite_ok = torch.isfinite(f).all(dim=1)
        f_safe = torch.nan_to_num(f, nan=0.0, posinf=1.0, neginf=0.0)
        s0 = f_safe.index_select(1, self.idx_v0).std(dim=1, unbiased=False)
        s1 = f_safe.index_select(1, self.idx_v1).std(dim=1, unbiased=False)
        min_sd = torch.minimum(s0, s1)
        r_nat = -self.eta_const * F.relu(self.min_field_std - min_sd)
        r_nat = torch.where(finite_ok, r_nat, torch.full_like(r_nat, -10.0))
        return r_nat

    @torch.no_grad()
    def score_fields(self, fields: torch.Tensor) -> Track1ScoredBatch:
        """Score a batch of unlabeled student fields ``(B, N)`` or ``(B, N, 1)`` goal-free."""
        f = fields.squeeze(-1) if fields.ndim == 3 else fields
        f = f.to(device=self.device, dtype=torch.float32)
        b_size = int(f.shape[0])
        m = self.dataset.num_concepts
        a_neg = self.dataset.num_negatives

        r_nat = self.compute_r_nat(f)
        f_safe = torch.nan_to_num(f, nan=0.0, posinf=1.0, neginf=0.0)

        s_pos_list: list[torch.Tensor] = []
        s_neg_list: list[torch.Tensor] = []
        u_broad_list: list[torch.Tensor] = []
        detail_views_list: list[torch.Tensor] = []
        z_views_list: list[torch.Tensor] = []

        for v_idx, idx_v in enumerate(self.splits):
            fv = f_safe.index_select(1, idx_v)  # (B, N_v)
            fvc = fv - fv.mean(dim=1, keepdim=True)
            fv_std = fvc.std(dim=1, unbiased=False)
            valid_v = (fv_std > 1e-6).float().unsqueeze(1)
            fvn = fvc / torch.linalg.vector_norm(fvc, dim=1, keepdim=True).clamp_min(1e-8)

            # Positive-tail linear correlation s_k in [0, 1]
            s_pos_v = (fvn @ self._pos_cent_norm[v_idx]).clamp(0.0, 1.0) * valid_v  # (B, M)
            s_neg_v = (fvn @ self._neg_cent_norm[v_idx]).abs().clamp(0.0, 1.0) * valid_v  # (B, A)

            # Positive-tail selectivity: ReLU(f - mean(f)) alignment with positive SAE activations
            fv_pos = F.relu(fvc)
            fv_pos_n = fv_pos / torch.linalg.vector_norm(fv_pos, dim=1, keepdim=True).clamp_min(1e-8)
            top_tail_v = (fv_pos_n @ self._pos_raw_norm[v_idx]).clamp(0.0, 1.0) * valid_v  # (B, M)

            # Broad goal-free LogSumExp over M concepts minus LogSumExp over A negative controls
            lse_pos = (torch.logsumexp(self.tau * s_pos_v, dim=1) - math.log(max(1, m))) / self.tau
            lse_neg = (torch.logsumexp(self.tau * s_neg_v, dim=1) - math.log(max(1, a_neg))) / self.tau
            u_broad_v = lse_pos - lse_neg  # (B,)

            # Multi-aspect detail / specificity margin per concept c:
            # 0.55 * corr_+ + 0.45 * top_tail - max_neg - bleed_weight * max_{j in U(c)} corr_+(j)
            max_neg_v = s_neg_v.max(dim=1, keepdim=True).values  # (B, 1)
            # Vectorized max unrelated bleed per concept c: (B, M)
            if bool(self._unrelated_mask.any().item()):
                # Expand s_pos_v (B, 1, M) masked by unrelated_mask (1, M, M) -> max over dim=-1
                masked_bleed = s_pos_v.unsqueeze(1).expand(b_size, m, m).masked_fill(
                    ~self._unrelated_mask.unsqueeze(0), 0.0
                )
                max_bleed_v = masked_bleed.max(dim=2).values  # (B, M)
            else:
                max_bleed_v = torch.zeros_like(s_pos_v)

            m_detail_v = (
                0.55 * s_pos_v
                + 0.45 * top_tail_v
                - max_neg_v
                - self.bleed_weight * max_bleed_v
            )  # (B, M)

            # Split functional embedding in frozen teacher semantic space S^{d_epi - 1}
            ev = (fvn @ self._basis_splits[v_idx]).double()  # (B, d_epi)
            enorm = torch.linalg.vector_norm(ev, dim=1, keepdim=True)
            # Degenerate/constant fields map cleanly to a fixed canonical pole (pre-seeded in BALD!)
            pole = torch.zeros_like(ev)
            pole[:, 0] = 1.0
            zv = torch.where(enorm > 1e-8, ev / enorm.clamp_min(1e-8), pole)

            s_pos_list.append(s_pos_v)
            s_neg_list.append(s_neg_v)
            u_broad_list.append(u_broad_v)
            detail_views_list.append(m_detail_v)
            z_views_list.append(zv)

        s_pos_views = torch.stack(s_pos_list, dim=1)  # (B, 2, M)
        s_neg_views = torch.stack(s_neg_list, dim=1)  # (B, 2, A)
        u_broad_views = torch.stack(u_broad_list, dim=1)  # (B, 2)
        z_views = torch.stack(z_views_list, dim=1)  # (B, 2, d_epi) float64
        z_mean = F.normalize(z_views.mean(dim=1).float(), p=2, dim=-1, eps=1e-12)  # (B, d_epi)

        # Mandatory ddof=0 (correction=0) linear mean-minus-pop-SD EoT!
        u_eot = compute_u_eot_sd(u_broad_views, kappa_amb=self.kappa_amb, r_nat=r_nat)["u_eot"]

        # Best concept assignment via mean alignment across V=2 splits
        s_pos_mean = s_pos_views.mean(dim=1)  # (B, M)
        best_idx = s_pos_mean.argmax(dim=1)  # (B,)

        # Margin per split at best_idx, aggregated via mandatory ddof=0 u_EoT^sd
        row_ar = torch.arange(b_size, device=self.device)
        best_s_v0 = s_pos_views[row_ar, 0, best_idx]
        best_s_v1 = s_pos_views[row_ar, 1, best_idx]
        neg_max_v0 = s_neg_views[:, 0, :].max(dim=1).values
        neg_max_v1 = s_neg_views[:, 1, :].max(dim=1).values
        margin_views = torch.stack([best_s_v0 - neg_max_v0, best_s_v1 - neg_max_v1], dim=1)
        eot_margin = compute_u_eot_sd(margin_views, kappa_amb=self.kappa_amb, r_nat=r_nat)["u_eot"]

        # Symmetric per-concept u_detail_eot across V=2 splits (mandatory ddof=0)
        det_v0, det_v1 = detail_views_list[0], detail_views_list[1]  # each (B, M)
        det_views_flat = torch.stack([det_v0, det_v1], dim=-1).reshape(b_size * m, 2)
        r_nat_rep = r_nat.unsqueeze(1).expand(b_size, m).reshape(b_size * m)
        u_detail_all = compute_u_eot_sd(
            det_views_flat, kappa_amb=self.kappa_amb, r_nat=r_nat_rep
        )["u_eot"].reshape(b_size, m)
        u_detail_best = u_detail_all[row_ar, best_idx]

        return Track1ScoredBatch(
            fields=f_safe,
            z_views=z_views,
            z_mean=z_mean,
            s_pos_views=s_pos_views,
            s_neg_views=s_neg_views,
            s_pos_mean=s_pos_mean,
            u_broad_views=u_broad_views,
            u_eot=u_eot,
            eot_margin=eot_margin,
            u_detail_eot_all=u_detail_all,
            u_detail_eot_best=u_detail_best,
            best_concept_idx=best_idx,
            r_nat=r_nat,
        )


# ---------------------------------------------------------------------------
# 6. Track-1 Evolution Config, Identity-Whitening Observer Helper & 3-Arm Runner
# ---------------------------------------------------------------------------


def _make_identity_frozen_whitening(dim: int) -> FrozenWhiteningProjection:
    """Create a strictly frozen identity whitening projection on ``S^{dim-1}`` for Track-1 RFF-BLR."""
    state = {
        "d_in": int(dim),
        "d_out": int(dim),
        "r_rogue": 0,
        "eta_shrinkage": 0.10,
        "eps_norm": 1e-12,
        "eps_white": 0.10,
        "mu_ref": torch.zeros((dim,), dtype=torch.float64),
        "w_white": torch.eye(dim, dtype=torch.float64),
        "eigvals_sem": torch.ones((dim,), dtype=torch.float64),
        "chordal_quantiles": (0.4, 0.8, 1.4),
    }
    return FrozenWhiteningProjection.from_state_dict(state)


@dataclass
class Track1EvolutionConfig:
    """Hyperparameters for Track-1 3-Arm Exact-Parity Evolution."""

    # Exact evaluation budget shared across Cascading EFE, Flat EFE, and Fixed-Goal Direct
    total_eval_budget: int = 12480
    pop_size: int = 48
    num_parents: int = 12
    elitism: int = 2

    # Active Inference / EFE weights
    lambda_epi: float = 1.0
    lambda_prag: float = 1.2
    boltzmann_beta: float = 2.0
    rff_dim: int = 512
    sigma0_sq: float = 0.05
    alpha_jit: float = 2.0

    # Symmetric archive & branching
    margin_threshold: float = 0.0
    elites_per_niche: int = 3
    max_frontier_size: int = 64
    dedup_cos_threshold: float = 0.995
    branch_interval: int = 5
    branch_inject_count: int = 3

    # Opportunistic in-basin refinement bursts (Cascading EFE only)
    max_bursts: int = 4
    min_burst_gen: int = 20
    burst_cooldown: int = 20
    burst_threshold: float = 0.04
    burst_generations: int = 30
    burst_pop_size: int = 24  # 30 * 24 = 720 == 15 * 48 (exact pop_size multiple!)
    burst_num_parents: int = 6
    burst_elitism: int = 2
    burst_lambda_prag: float = 3.0
    burst_lambda_epi: float = 0.4
    burst_boltzmann_beta: float = 2.5
    burst_inject_children: int = 5
    burst_inject_crossovers: int = 2

    # NEAT genome constraints (kept compact so LayerizedDAG twins stay fast & clean!)
    activations: tuple[str, ...] = TRACK1_ACTIVATION_NAMES
    init_hidden_nodes: int = 1
    init_sparse_inputs: int = 3
    init_weight_std: float = 0.8
    init_bias_std: float = 0.25
    max_nodes: int = 24
    max_conns: int = 48
    add_node_rate: float = 0.08
    add_conn_rate: float = 0.14
    weight_mutate_rate: float = 0.80
    weight_mutate_power: float = 0.35
    bias_mutate_rate: float = 0.50
    bias_mutate_power: float = 0.25
    activation_mutate_rate: float = 0.15
    toggle_conn_rate: float = 0.03
    crossover_rate: float = 0.65

    def to_neat_config(self) -> NEATConfig:
        return NEATConfig(
            weight_mutate_rate=self.weight_mutate_rate,
            weight_mutate_power=self.weight_mutate_power,
            weight_replace_rate=0.08,
            bias_mutate_rate=self.bias_mutate_rate,
            bias_mutate_power=self.bias_mutate_power,
            bias_replace_rate=0.08,
            activation_mutate_rate=self.activation_mutate_rate,
            add_conn_rate=self.add_conn_rate,
            add_node_rate=self.add_node_rate,
            toggle_conn_rate=self.toggle_conn_rate,
            crossover_rate=self.crossover_rate,
            elitism=self.elitism,
            max_nodes=self.max_nodes,
            max_conns=self.max_conns,
            target_species=6,
        )


@dataclass
class Track1BurstRecord:
    """Telemetry record for one Track-1 opportunistic refinement burst."""

    burst_id: int
    outer_gen: int
    target_concept_idx: int
    target_concept_label: str
    source_genome_id: int
    refined_genome_id: int
    before_u_detail_eot: float
    after_u_detail_eot: float
    gain: float
    burst_evals: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_id": self.burst_id,
            "outer_gen": self.outer_gen,
            "target_concept_idx": self.target_concept_idx,
            "target_concept_label": self.target_concept_label,
            "source_genome_id": self.source_genome_id,
            "refined_genome_id": self.refined_genome_id,
            "before_u_detail_eot": self.before_u_detail_eot,
            "after_u_detail_eot": self.after_u_detail_eot,
            "gain": self.gain,
            "burst_evals": self.burst_evals,
        }


@dataclass
class Track1EvolutionResult:
    """Complete outputs of one Track-1 evolutionary arm run (single seed)."""

    arm: str
    seed: int
    total_evals: int
    outer_gens_run: int
    burst_evals: int
    num_bursts: int
    num_niches: int
    max_u_detail_eot: float
    top8_mean_u_detail_eot: float
    max_eot_margin: float
    # Share of bursts whose niche ends with at least the score of the burst elite. The archive never lowers the head
    # of a niche, so this is 1 whoever holds the niche; ``burst_descent_retention_rate`` asks for the elite itself or
    # a descendant of it.
    burst_retention_rate: float
    outer_only_cascades: int
    in_burst_shifts: int
    wall_time_s: float
    top_elites: list[NicheEntry] = field(repr=False)
    archive_summary: dict[str, Any] = field(default_factory=dict)
    burst_records: list[Track1BurstRecord] = field(default_factory=list)
    cascade_analysis: dict[str, Any] = field(default_factory=dict)
    burst_descent_retention_rate: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "seed": self.seed,
            "total_evals": self.total_evals,
            "outer_gens_run": self.outer_gens_run,
            "burst_evals": self.burst_evals,
            "num_bursts": self.num_bursts,
            "num_niches": self.num_niches,
            "max_u_detail_eot": self.max_u_detail_eot,
            "top8_mean_u_detail_eot": self.top8_mean_u_detail_eot,
            "max_eot_margin": self.max_eot_margin,
            "burst_retention_rate": self.burst_retention_rate,
            "burst_descent_retention_rate": self.burst_descent_retention_rate,
            "outer_only_cascades": self.outer_only_cascades,
            "in_burst_shifts": self.in_burst_shifts,
            "wall_time_s": self.wall_time_s,
            "top_concepts": [e.concept_label for e in self.top_elites],
            "top_u_detail_eots": [float(e.u_detail_eot or 0.0) for e in self.top_elites],
            "burst_records": [b.to_dict() for b in self.burst_records],
        }


def _preseed_observer_trivial(
    observer: WhitenedBatchRffBlrObserver,
    scorer: Track1FieldScorer,
    seed: int,
) -> None:
    """Pre-seed Track-1 RFF-BLR on constant & IID random fields (exact visual make_trivial_stimuli lift)."""
    n_pts = scorer.dataset.num_points
    gen = torch.Generator(device="cpu").manual_seed(seed + 909)
    triv_list = [
        torch.full((n_pts,), 0.5, dtype=torch.float32),
        torch.full((n_pts,), 0.1, dtype=torch.float32),
        torch.full((n_pts,), 0.9, dtype=torch.float32),
    ]
    for _ in range(5):
        triv_list.append(torch.sigmoid(torch.randn((n_pts,), generator=gen, dtype=torch.float32)))
    triv = torch.stack(triv_list, dim=0)
    sc = scorer.score_fields(triv)
    observer.update(sc.z_views, already_whitened=True, r_nat=sc.r_nat, alpha_nat=1.0)


def _run_isolated_burst(
    source_genome: Genome,
    target_concept_idx: int,
    evaluator: Track1CircuitEvaluator,
    scorer: Track1FieldScorer,
    cfg: Track1EvolutionConfig,
    neat_cfg: NEATConfig,
    seed: int,
) -> tuple[Genome, float, float, int]:
    """Run an isolated clade-local refinement burst on ``target_concept_idx`` with fresh RFF-BLR."""
    rng = random.Random(seed)
    burst_tracker = InnovationTracker(
        initial_node_id=max(source_genome.nodes.keys(), default=0) + 1
    )
    burst_tracker._next_innovation = max(source_genome.connections.keys(), default=0) + 1
    burst_speciator = Speciator(neat_cfg)
    burst_neat = cfg.to_neat_config()
    burst_neat.elitism = cfg.burst_elitism

    # Clade-local fresh RFF-BLR observer decoupled from global precision (04_ §3.2)
    id_white = _make_identity_frozen_whitening(scorer.dataset.epi_dim)
    clade_obs = WhitenedBatchRffBlrObserver(
        id_white,
        num_features=cfg.rff_dim,
        sigma0_sq=cfg.sigma0_sq,
        alpha_jit=cfg.alpha_jit,
        seed=seed,
    )
    _preseed_observer_trivial(clade_obs, scorer, seed)

    # Evaluate source baseline
    src_field = evaluator.evaluate_batch([source_genome], scorer.dataset.coords)
    src_sc = scorer.score_fields(src_field)
    before_u_det = float(src_sc.u_detail_eot_all[0, target_concept_idx].item())

    # Seed clade: exact source + mutated variants
    pop: list[Genome] = [source_genome.clone(new_genome_id=burst_tracker.next_genome_id())]
    while len(pop) < cfg.burst_pop_size:
        child = source_genome.clone(new_genome_id=burst_tracker.next_genome_id())
        mutate_track1_genome(
            child,
            burst_neat,
            burst_tracker,
            rng,
            activations=cfg.activations,
            init_weight_std=cfg.init_weight_std,
            init_bias_std=cfg.init_bias_std,
        )
        pop.append(child)

    best_genome = source_genome.clone()
    best_u_det = before_u_det
    evals = 0

    for g_idx in range(cfg.burst_generations):
        fields = evaluator.evaluate_batch(pop, scorer.dataset.coords)
        evals += len(pop)
        sc = scorer.score_fields(fields)
        u_det_t = sc.u_detail_eot_all[:, target_concept_idx]

        # Track strict raw best elite on u_detail_eot
        gen_best_i = int(torch.argmax(u_det_t).item())
        gen_best_val = float(u_det_t[gen_best_i].item())
        if gen_best_val > best_u_det:
            best_u_det = gen_best_val
            best_genome = pop[gen_best_i].clone()

        if g_idx == cfg.burst_generations - 1:
            break

        sel = clade_obs.select_batch_parents(
            sc.z_views,
            m_parents=cfg.burst_num_parents,
            already_whitened=True,
            r_nat=sc.r_nat,
            alpha_nat=1.0,
            pragmatic_scores=u_det_t,
            lambda_epi=cfg.burst_lambda_epi,
            lambda_prag=cfg.burst_lambda_prag,
            beta=cfg.burst_boltzmann_beta,
            stochastic=True,
            seed=seed + g_idx * 31,
        )
        clade_obs.update(
            sc.z_views,
            already_whitened=True,
            selected_indices=sel.selected_indices,
            r_nat=sc.r_nat,
            alpha_nat=1.0,
            generation=g_idx,
        )
        burst_speciator.speciate(pop, rng)
        raw_scores = [float(x) for x in u_det_t.tolist()]
        pop = reproduce_track1_population(
            pop,
            raw_scores,
            sel.selected_indices,
            cfg.burst_pop_size,
            burst_neat,
            burst_tracker,
            rng,
            activations=cfg.activations,
            init_weight_std=cfg.init_weight_std,
            init_bias_std=cfg.init_bias_std,
            elite_pool_indices=list(range(len(pop))),  # strict top-2 raw elitism
        )

    return best_genome, before_u_det, best_u_det, evals


def _run_fixed_goal_single_target(
    target_concept_idx: int,
    eval_budget: int,
    evaluator: Track1CircuitEvaluator,
    scorer: Track1FieldScorer,
    cfg: Track1EvolutionConfig,
    seed: int,
) -> tuple[NicheEntry, int]:
    """Fixed-Goal Direct Evolution control (lambda_epi = 0) targeting one SAE concept directly."""
    rng = random.Random(seed)
    neat_cfg = cfg.to_neat_config()
    tracker = InnovationTracker(initial_node_id=scorer.dataset.num_inputs + 1)
    speciator = Speciator(neat_cfg)
    pop = [
        create_initial_track1_genome(
            scorer.dataset.num_inputs,
            1,
            tracker,
            rng,
            activations=cfg.activations,
            init_hidden_nodes=cfg.init_hidden_nodes,
            init_sparse_inputs=cfg.init_sparse_inputs,
            init_weight_std=cfg.init_weight_std,
            init_bias_std=cfg.init_bias_std,
        )
        for _ in range(cfg.pop_size)
    ]

    best_entry: NicheEntry | None = None
    best_u_det = -float("inf")
    evals = 0
    gens = max(1, eval_budget // cfg.pop_size)
    label = scorer.dataset.concept_labels[target_concept_idx]
    torch_gen = torch.Generator(device="cpu").manual_seed(seed + 404)

    for g_idx in range(gens):
        fields = evaluator.evaluate_batch(pop, scorer.dataset.coords)
        evals += len(pop)
        sc = scorer.score_fields(fields)
        u_det_t = sc.u_detail_eot_all[:, target_concept_idx]

        gen_best_i = int(torch.argmax(u_det_t).item())
        gen_best_val = float(u_det_t[gen_best_i].item())
        if gen_best_val > best_u_det or best_entry is None:
            best_u_det = gen_best_val
            # Compute target-specific margin across splits
            m0 = float(sc.s_pos_views[gen_best_i, 0, target_concept_idx].item() - sc.s_neg_views[gen_best_i, 0].max().item())
            m1 = float(sc.s_pos_views[gen_best_i, 1, target_concept_idx].item() - sc.s_neg_views[gen_best_i, 1].max().item())
            t_margin = min(m0, m1) + float(sc.r_nat[gen_best_i].item())
            best_entry = NicheEntry(
                genome=pop[gen_best_i].clone(),
                concept_label=label,
                eot_margin=t_margin,
                u_eot=float(sc.u_eot[gen_best_i].item()),
                bald_score=0.0,
                generation=g_idx,
                source="niche",
                clip_embedding=sc.z_mean[gen_best_i].detach().cpu().clone(),
                u_detail_eot=gen_best_val,
            )

        if g_idx == gens - 1:
            break

        # Pure pragmatic Boltzmann Gumbel-top-M selection (lambda_epi = 0.0!)
        logits = float(cfg.boltzmann_beta) * zscore_1d(u_det_t).double()
        u_rand = torch.rand(logits.shape, generator=torch_gen, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12)
        gumbel = -torch.log(-torch.log(u_rand))
        parent_idx = torch.topk(logits + gumbel, k=min(cfg.num_parents, len(pop))).indices.tolist()

        speciator.speciate(pop, rng)
        raw_scores = [float(x) for x in u_det_t.tolist()]
        pop = reproduce_track1_population(
            pop,
            raw_scores,
            parent_idx,
            cfg.pop_size,
            neat_cfg,
            tracker,
            rng,
            activations=cfg.activations,
            init_weight_std=cfg.init_weight_std,
            init_bias_std=cfg.init_bias_std,
            elite_pool_indices=list(range(len(pop))),
        )

    assert best_entry is not None
    return best_entry, evals


def run_track1_evolution(
    dataset: TeacherConceptDataset,
    *,
    arm: Literal["cascading_efe", "flat_efe", "fixed_goal"],
    seed: int = 42,
    config: Track1EvolutionConfig | None = None,
    target_concept_indices: Sequence[int] | None = None,
    top_k_elites: int = 2,
    device: str | torch.device = "cpu",
) -> Track1EvolutionResult:
    """Run one Track-1 evolutionary arm at exact matched evaluation budget.

    Args:
        dataset: Offline frozen ``TeacherConceptDataset`` (``X``, ``A``, ``D_-``).
        arm: ``"cascading_efe"``, ``"flat_efe"``, or ``"fixed_goal"``.
        seed: Random seed (matched across arms).
        config: ``Track1EvolutionConfig`` (shared budget across all 3 arms!).
        target_concept_indices: Required for ``arm == "fixed_goal"`` (the exact
            top concepts discovered by ``cascading_efe`` on the matched seed).
        top_k_elites: Number of top diverse elites returned for LayerizedDAG audits.
    """
    t0 = time.perf_counter()
    cfg = config or Track1EvolutionConfig()
    evaluator = Track1CircuitEvaluator(
        num_inputs=dataset.num_inputs, num_outputs=1, output_mode="sigmoid", device=device
    )
    scorer = Track1FieldScorer(dataset, device=device)

    # -----------------------------------------------------------------------
    # Arm 3: Fixed-Goal Direct Evolution (lambda_epi = 0)
    # -----------------------------------------------------------------------
    if arm == "fixed_goal":
        if not target_concept_indices:
            raise ValueError("arm='fixed_goal' requires non-empty target_concept_indices.")
        targets = [int(c) for c in target_concept_indices]
        per_target_budget = cfg.total_eval_budget // len(targets)
        # Ensure exact total eval budget parity by assigning remainder pop-multiples to first target
        per_budgets = [(per_target_budget // cfg.pop_size) * cfg.pop_size for _ in targets]
        rem_gens = (cfg.total_eval_budget - sum(per_budgets)) // cfg.pop_size
        per_budgets[0] += rem_gens * cfg.pop_size

        elites: list[NicheEntry] = []
        total_evals = 0
        for idx_t, (c_idx, b_evals) in enumerate(zip(targets, per_budgets)):
            entry, used = _run_fixed_goal_single_target(
                c_idx, b_evals, evaluator, scorer, cfg, seed=seed + idx_t * 1009
            )
            elites.append(entry)
            total_evals += used

        elites.sort(key=lambda e: float(e.u_detail_eot or -1e9), reverse=True)
        u_dets = [float(e.u_detail_eot or 0.0) for e in elites]
        margins = [float(e.eot_margin) for e in elites]
        return Track1EvolutionResult(
            arm=arm,
            seed=seed,
            total_evals=total_evals,
            outer_gens_run=total_evals // cfg.pop_size,
            burst_evals=0,
            num_bursts=0,
            num_niches=len(elites),
            max_u_detail_eot=max(u_dets) if u_dets else 0.0,
            top8_mean_u_detail_eot=float(sum(u_dets) / max(1, len(u_dets))),
            max_eot_margin=max(margins) if margins else 0.0,
            burst_retention_rate=0.0,
            outer_only_cascades=0,
            in_burst_shifts=0,
            wall_time_s=time.perf_counter() - t0,
            top_elites=elites[:top_k_elites],
            archive_summary={"targets": [dataset.concept_labels[c] for c in targets]},
        )

    # -----------------------------------------------------------------------
    # Arms 1 & 2: Goal-Free Cascading EFE vs. Flat Branching EFE (Exact Parity!)
    # -----------------------------------------------------------------------
    allow_bursts = arm == "cascading_efe" and cfg.max_bursts > 0
    rng = random.Random(seed)
    neat_cfg = cfg.to_neat_config()
    tracker = InnovationTracker(initial_node_id=dataset.num_inputs + 1)
    speciator = Speciator(neat_cfg)

    id_white = _make_identity_frozen_whitening(dataset.epi_dim)
    observer = WhitenedBatchRffBlrObserver(
        id_white,
        num_features=cfg.rff_dim,
        sigma0_sq=cfg.sigma0_sq,
        alpha_jit=cfg.alpha_jit,
        seed=seed,
    )
    _preseed_observer_trivial(observer, scorer, seed)

    # 100% Symmetric Archive: rank_by="u_detail_eot" + 0.995 cosine dedup
    archive = MultiNicheBranchingArchive(
        margin_threshold=cfg.margin_threshold,
        elites_per_niche=cfg.elites_per_niche,
        max_frontier_size=cfg.max_frontier_size,
        rank_by="u_detail_eot",
        dedup_cos_threshold=cfg.dedup_cos_threshold,
    )
    lineage = CascadeLineageTracker()

    population: list[Genome] = [
        create_initial_track1_genome(
            dataset.num_inputs,
            1,
            tracker,
            rng,
            activations=cfg.activations,
            init_hidden_nodes=cfg.init_hidden_nodes,
            init_sparse_inputs=cfg.init_sparse_inputs,
            init_weight_std=cfg.init_weight_std,
            init_bias_std=cfg.init_bias_std,
        )
        for _ in range(cfg.pop_size)
    ]
    lineage.register_initial(population, generation=0)

    burst_records: list[Track1BurstRecord] = []
    bursted_concepts: set[str] = set()
    burst_elite_ids: dict[str, int] = {}
    last_burst_gen = -10_000
    evals_used = 0
    burst_evals_used = 0
    outer_gen = 0
    pending_burst_injections: list[Genome] = []

    while evals_used + cfg.pop_size <= cfg.total_eval_budget:
        fields = evaluator.evaluate_batch(population, dataset.coords)
        evals_used += len(population)
        sc = scorer.score_fields(fields)
        bald_out = observer.score(sc.z_views, already_whitened=True, r_nat=sc.r_nat, alpha_nat=1.0)

        # Insert all outer candidates symmetrically into MultiNicheBranchingArchive
        for i, genome in enumerate(population):
            c_idx = int(sc.best_concept_idx[i].item())
            c_lbl = dataset.concept_labels[c_idx]
            m_val = float(sc.eot_margin[i].item())
            u_val = float(sc.u_eot[i].item())
            b_val = float(bald_out.score[i].item())
            d_val = float(sc.u_detail_eot_best[i].item())
            ins = archive.insert(
                genome=genome,
                concept_label=c_lbl,
                eot_margin=m_val,
                u_eot=u_val,
                bald_score=b_val,
                generation=outer_gen,
                clip_embedding=sc.z_mean[i],
                u_detail_eot=d_val,
            )
            if ins["niche_added"]:
                lineage.record_niche_insertion(
                    genome=genome,
                    concept_label=c_lbl,
                    eot_margin=m_val,
                    generation=outer_gen,
                    in_burst_shift=lineage.is_burst_refined(genome.genome_id),
                )

        # Opportunistic in-basin burst trigger (strictly honoring remaining eval budget!)
        burst_cost = cfg.burst_generations * cfg.burst_pop_size
        pending_burst_injections = []
        if (
            allow_bursts
            and len(burst_records) < cfg.max_bursts
            and outer_gen >= cfg.min_burst_gen
            and (outer_gen - last_burst_gen) >= cfg.burst_cooldown
            and (evals_used + burst_cost + cfg.pop_size) <= cfg.total_eval_budget
        ):
            elig: list[tuple[float, str, NicheEntry]] = []
            for c_lbl, bucket in archive.niches.items():
                if not bucket or c_lbl in bursted_concepts:
                    continue
                top_e = bucket[0]
                if float(top_e.eot_margin) >= cfg.burst_threshold:
                    elig.append((float(top_e.eot_margin), c_lbl, top_e))
            if elig:
                elig.sort(key=lambda x: x[0], reverse=True)
                _, tgt_lbl, src_entry = elig[0]
                tgt_idx = dataset.concept_labels.index(tgt_lbl)
                b_id = len(burst_records)
                raw_best, before_d, after_d, b_evals = _run_isolated_burst(
                    source_genome=src_entry.genome,
                    target_concept_idx=tgt_idx,
                    evaluator=evaluator,
                    scorer=scorer,
                    cfg=cfg,
                    neat_cfg=neat_cfg,
                    seed=seed + 7000 + b_id * 131,
                )
                evals_used += b_evals
                burst_evals_used += b_evals
                last_burst_gen = outer_gen
                bursted_concepts.add(tgt_lbl)

                rebased = rebase_burst_genome_to_outer_tracker(
                    raw_best, src_entry.genome, tracker
                )
                lineage.register_burst_elite(
                    elite_genome=rebased,
                    source_genome_id=src_entry.genome.genome_id,
                    target_concept=tgt_lbl,
                    burst_id=b_id,
                    generation=outer_gen,
                )
                burst_elite_ids[tgt_lbl] = rebased.genome_id

                # Score rebased elite identically under outer scorer & insert symmetrically!
                reb_field = evaluator.evaluate_batch([rebased], dataset.coords)
                reb_sc = scorer.score_fields(reb_field)
                reb_bald = float(
                    observer.score(
                        reb_sc.z_views, already_whitened=True, r_nat=reb_sc.r_nat, alpha_nat=1.0
                    ).score[0].item()
                )
                reb_tgt_d = float(reb_sc.u_detail_eot_all[0, tgt_idx].item())
                reb_m0 = float(reb_sc.s_pos_views[0, 0, tgt_idx].item() - reb_sc.s_neg_views[0, 0].max().item())
                reb_m1 = float(reb_sc.s_pos_views[0, 1, tgt_idx].item() - reb_sc.s_neg_views[0, 1].max().item())
                reb_tgt_margin = min(reb_m0, reb_m1) + float(reb_sc.r_nat[0].item())

                archive.insert(
                    genome=rebased,
                    concept_label=tgt_lbl,
                    eot_margin=reb_tgt_margin,
                    u_eot=float(reb_sc.u_eot[0].item()),
                    bald_score=reb_bald,
                    generation=outer_gen,
                    clip_embedding=reb_sc.z_mean[0],
                    u_detail_eot=reb_tgt_d,
                )
                # Also check if rebased elite scores higher on another concept (recorded cleanly as in_burst_shift=True)
                reb_best_lbl = dataset.concept_labels[int(reb_sc.best_concept_idx[0].item())]
                if reb_best_lbl != tgt_lbl:
                    ins2 = archive.insert(
                        genome=rebased,
                        concept_label=reb_best_lbl,
                        eot_margin=float(reb_sc.eot_margin[0].item()),
                        u_eot=float(reb_sc.u_eot[0].item()),
                        bald_score=reb_bald,
                        generation=outer_gen,
                        clip_embedding=reb_sc.z_mean[0],
                        u_detail_eot=float(reb_sc.u_detail_eot_best[0].item()),
                    )
                    if ins2["niche_added"]:
                        lineage.record_niche_insertion(
                            genome=rebased,
                            concept_label=reb_best_lbl,
                            eot_margin=float(reb_sc.eot_margin[0].item()),
                            generation=outer_gen,
                            in_burst_shift=True,
                        )

                burst_records.append(
                    Track1BurstRecord(
                        burst_id=b_id,
                        outer_gen=outer_gen,
                        target_concept_idx=tgt_idx,
                        target_concept_label=tgt_lbl,
                        source_genome_id=src_entry.genome.genome_id,
                        refined_genome_id=rebased.genome_id,
                        before_u_detail_eot=before_d,
                        after_u_detail_eot=after_d,
                        gain=after_d - before_d,
                        burst_evals=b_evals,
                    )
                )
                pending_burst_injections.append(rebased)

        outer_gen += 1
        if evals_used + cfg.pop_size > cfg.total_eval_budget:
            break

        # Outer parent selection via sequential rank-1 Woodbury BatchBALD/DPP + Boltzmann
        sel = observer.select_batch_parents(
            sc.z_views,
            m_parents=cfg.num_parents,
            already_whitened=True,
            r_nat=sc.r_nat,
            alpha_nat=1.0,
            pragmatic_scores=sc.u_eot,
            lambda_epi=cfg.lambda_epi,
            lambda_prag=cfg.lambda_prag,
            beta=cfg.boltzmann_beta,
            stochastic=True,
            seed=seed + outer_gen * 97,
        )
        observer.update(
            sc.z_views,
            already_whitened=True,
            selected_indices=sel.selected_indices,
            r_nat=sc.r_nat,
            alpha_nat=1.0,
            generation=outer_gen,
        )

        # Reproduce next outer generation
        speciator.speciate(population, rng)
        combined_scores = (
            cfg.lambda_epi * zscore_1d(bald_out.score).float()
            + cfg.lambda_prag * zscore_1d(sc.u_eot).float()
        ).tolist()

        # Reserve slots for periodic under-explored niche branching + burst feedback injection
        injected: list[Genome] = []
        tracker.reset_generation()

        if pending_burst_injections:
            rebased = pending_burst_injections[0]
            injected.append(rebased)
            for _ in range(cfg.burst_inject_children):
                ch = rebased.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parent_ids=(rebased.genome_id,),
                )
                mutate_track1_genome(
                    ch,
                    neat_cfg,
                    tracker,
                    rng,
                    activations=cfg.activations,
                    init_weight_std=cfg.init_weight_std,
                    init_bias_std=cfg.init_bias_std,
                )
                injected.append(ch)
            for _ in range(cfg.burst_inject_crossovers):
                mate_i = rng.choice(sel.selected_indices)
                mate = population[mate_i]
                hyb = crossover(rebased, mate, 1.0, 0.5, tracker, rng)
                mutate_track1_genome(
                    hyb,
                    neat_cfg,
                    tracker,
                    rng,
                    activations=cfg.activations,
                    init_weight_std=cfg.init_weight_std,
                    init_bias_std=cfg.init_bias_std,
                )
                injected.append(hyb)

        if cfg.branch_inject_count > 0 and (outer_gen % cfg.branch_interval == 0):
            branch_parents = archive.sample_branch_parents(cfg.branch_inject_count, rng)
            for bp in branch_parents:
                if len(injected) >= cfg.pop_size // 3:
                    break
                ch = bp.genome.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parent_ids=(bp.genome.genome_id,),
                )
                mutate_track1_genome(
                    ch,
                    neat_cfg,
                    tracker,
                    rng,
                    activations=cfg.activations,
                    init_weight_std=cfg.init_weight_std,
                    init_bias_std=cfg.init_bias_std,
                )
                injected.append(ch)

        rem_slots = max(1, cfg.pop_size - len(injected))
        next_pop = reproduce_track1_population(
            population,
            combined_scores,
            sel.selected_indices,
            rem_slots,
            neat_cfg,
            tracker,
            rng,
            activations=cfg.activations,
            init_weight_std=cfg.init_weight_std,
            init_bias_std=cfg.init_bias_std,
            reset_tracker=False,
        )
        population = (injected + next_pop)[: cfg.pop_size]
        lineage.register_offspring(population, generation=outer_gen)

    # Final archive & cascade accounting
    diverse_top = archive.get_top_diverse_elites(max_items=max(8, top_k_elites))
    niche_bests = sorted(
        [bucket[0] for bucket in archive.niches.values() if bucket],
        key=lambda e: float(e.u_detail_eot if e.u_detail_eot is not None else -1e9),
        reverse=True,
    )
    if niche_bests:
        max_u_det = float(niche_bests[0].u_detail_eot or 0.0)
        top8 = [float(e.u_detail_eot or 0.0) for e in niche_bests[:8]]
        top8_mean = float(sum(top8) / len(top8))
        max_margin = max(float(e.eot_margin) for e in niche_bests)
    else:
        max_u_det = float(diverse_top[0].u_detail_eot or 0.0) if diverse_top else 0.0
        top8_mean = float(sum(float(e.u_detail_eot or 0.0) for e in diverse_top[:8]) / max(1, len(diverse_top[:8])))
        max_margin = max((float(e.eot_margin) for e in diverse_top), default=0.0)

    # Burst #1 retention: by the score of the final niche head, and by descent from the burst elite.
    retained = 0
    kept_by_descent = 0
    for rec in burst_records:
        bucket = archive.niches.get(rec.target_concept_label, [])
        if bucket and float(bucket[0].u_detail_eot or -1e9) >= rec.after_u_detail_eot - 1e-5:
            retained += 1
        if bucket:
            head = int(bucket[0].genome.genome_id)
            kept_by_descent += head == rec.refined_genome_id or rec.burst_id in lineage.get_burst_ids(head)
    retention_rate = float(retained / len(burst_records)) if burst_records else 0.0

    burst_concepts_list = [r.target_concept_label for r in burst_records]
    cascade_info = lineage.analyze_archive_cascades(archive, burst_concepts_list)
    # Strictly separate true outer-only cascades from in-burst shifts!
    outer_only = 0
    in_burst = 0
    for edge in cascade_info.get("cross_concept_edges", []):
        if int(edge.get("outer_descendant_count", 0)) > 0:
            outer_only += 1
        elif int(edge.get("in_burst_shift_count", 0)) > 0:
            in_burst += 1

    return Track1EvolutionResult(
        arm=arm,
        seed=seed,
        total_evals=evals_used,
        outer_gens_run=outer_gen,
        burst_evals=burst_evals_used,
        num_bursts=len(burst_records),
        num_niches=archive.num_niches,
        max_u_detail_eot=max_u_det,
        top8_mean_u_detail_eot=top8_mean,
        max_eot_margin=max_margin,
        burst_retention_rate=retention_rate,
        outer_only_cascades=outer_only,
        in_burst_shifts=in_burst,
        wall_time_s=time.perf_counter() - t0,
        top_elites=diverse_top[:top_k_elites],
        archive_summary=archive.summary(),
        burst_records=burst_records,
        cascade_analysis=cascade_info,
        burst_descent_retention_rate=float(kept_by_descent / len(burst_records)) if burst_records else 0.0,
    )

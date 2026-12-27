"""Phase 12C: Closed-Loop Cascading Exaptation — Two-Timescale Active Inference.

Closes the Two-Timescale Active Inference loop automatically by coupling:
1. **Outer Slow Timescale:** Broad goal-free ``EoTSemanticEfeObserver`` (DINOv2
   RFF-BLR BALD + 64-concept EoT CLIP pragmatic prior) + ``MultiNicheBranchingArchive``
   with periodic Picbreeder-style niche branching.
2. **Automatic Opportunistic Burst Trigger:** Whenever an unbursted concept niche
   crosses ``trigger_score >= burst_threshold`` for the first time (after
   ``min_burst_gen`` warmup and spaced by ``burst_cooldown`` outer generations, up
   to ``max_bursts``), automatically forks an isolated ``ExaptationBurstRunner``
   clade (default 40 gens, ``pop=24``, ``M=6``, ``elitism=2``, ``DetailAwareEoTCritic``)
   from that stepping stone.
3. **Closed-Loop Feedback & Cascade Lineage Tracking:**
   - Rebases burst-created node/innovation/genome IDs cleanly onto the outer
     ``InnovationTracker`` so NEAT crossover alignment with outer relatives is
     preserved with zero ID collisions.
   - Injects the polished burst elite (tagged with ``is_burst_refined = True``,
     ``cascade_source_concept = c*``) back into BOTH the global
     ``MultiNicheBranchingArchive`` AND the next outer generation's breeding
     population (exact clone + mutated children + crossover hybrids with outer
     winners).
   - Propagates ``ancestry_burst_tags`` through every subsequent NEAT clone,
     mutation, and crossover via ``parent_ids`` to measure exact **cross-concept
     cascading exaptations** (distinct concept niches ``c != c*`` descending from
     an earlier burst-refined ancestor ``c*``) as well as multi-hop burst-to-burst
     chains.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from efe_picbreeder.config import (
    ExperimentConfig,
    resolve_device,
    seed_everything,
)
from efe_picbreeder.cppn import (
    CPPNRenderer,
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    Speciator,
    boltzmann_select,
    create_initial_genome,
    crossover,
    mutate_genome,
    reproduce_population,
)
from efe_picbreeder.diagnostics import (
    RunLogger,
    compute_cppn_complexity,
    save_generation_grid,
    save_summary_dashboard,
)
from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats
from efe_picbreeder.encoder import BaseEncoder, EncodedBatch, MultiBackboneEncoder
from efe_picbreeder.engine.branching_archive import (
    MultiNicheBranchingArchive,
    NicheEntry,
    render_branching_showcase,
)
from efe_picbreeder.engine.exaptation import (
    CLIPTextEncoderCache,
    DetailAwareEoTCritic,
    ExaptationBurstConfig,
    ExaptationBurstResult,
    ExaptationBurstRunner,
    MultiConceptDetailScorer,
)
from efe_picbreeder.engine.runner import make_trivial_stimuli
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticBatchDetails,
    EoTSemanticEfeObserver,
    _extract_dino_subbatch,
    get_clip_text_encoder_cache,
)


# ---------------------------------------------------------------------------
# Configuration & Telemetry Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CascadingConfig:
    """Hyperparameters governing automatic opportunistic bursts and feedback."""

    # Automatic opportunistic burst trigger
    burst_threshold: float = 0.022
    burst_trigger_metric: str = "eot_margin"  # "eot_margin" or "u_eot"
    max_bursts: int = 6
    min_burst_gen: int = 20
    burst_cooldown: int = 20

    # Isolated burst budget & Two-Timescale Active Inference weights
    burst_generations: int = 40
    burst_pop_size: int = 24
    burst_num_parents: int = 6
    burst_elitism: int = 2
    burst_lambda_prag: float = 3.0
    burst_lambda_epi: float = 0.4
    burst_gamma_amb: float = 50.0
    burst_brightness_reg_weight: float = 0.15
    burst_min_brightness: float = 0.08
    burst_min_contrast: float = 0.05
    burst_boltzmann_beta: float = 2.5
    burst_preseed_trivial: bool = True

    # Closed-loop feedback injection into next outer generation
    burst_inject_exact: bool = True
    burst_inject_children: int = 5
    burst_inject_crossovers: int = 2
    reset_niche_branch_count_on_burst: bool = True

    def __post_init__(self) -> None:
        if self.burst_trigger_metric not in ("eot_margin", "u_eot"):
            raise ValueError(
                f"burst_trigger_metric must be 'eot_margin' or 'u_eot', got {self.burst_trigger_metric!r}"
            )
        if self.max_bursts < 0:
            raise ValueError(f"max_bursts must be >= 0, got {self.max_bursts}")
        if self.burst_cooldown < 0:
            raise ValueError(f"burst_cooldown must be >= 0, got {self.burst_cooldown}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_threshold": float(self.burst_threshold),
            "burst_trigger_metric": str(self.burst_trigger_metric),
            "max_bursts": int(self.max_bursts),
            "min_burst_gen": int(self.min_burst_gen),
            "burst_cooldown": int(self.burst_cooldown),
            "burst_generations": int(self.burst_generations),
            "burst_pop_size": int(self.burst_pop_size),
            "burst_num_parents": int(self.burst_num_parents),
            "burst_elitism": int(self.burst_elitism),
            "burst_lambda_prag": float(self.burst_lambda_prag),
            "burst_lambda_epi": float(self.burst_lambda_epi),
            "burst_gamma_amb": float(self.burst_gamma_amb),
            "burst_brightness_reg_weight": float(self.burst_brightness_reg_weight),
            "burst_min_brightness": float(self.burst_min_brightness),
            "burst_min_contrast": float(self.burst_min_contrast),
            "burst_boltzmann_beta": float(self.burst_boltzmann_beta),
            "burst_preseed_trivial": bool(self.burst_preseed_trivial),
            "burst_inject_exact": bool(self.burst_inject_exact),
            "burst_inject_children": int(self.burst_inject_children),
            "burst_inject_crossovers": int(self.burst_inject_crossovers),
            "reset_niche_branch_count_on_burst": bool(self.reset_niche_branch_count_on_burst),
        }


@dataclass
class BurstEventRecord:
    """Telemetry record for one automatically triggered exaptation burst."""

    burst_id: int
    outer_gen: int
    target_concept: str
    trigger_metric: str
    trigger_value: float
    source_genome_id: int
    source_eot_margin: float
    source_u_eot: float
    source_ancestry_burst_tags: list[str]
    refined_genome_id: int
    before_u_detail_eot: float
    after_u_detail_eot: float
    u_detail_eot_gain: float
    before_raw_detail_margin: float
    after_raw_detail_margin: float
    refined_outer_best_concept: str
    refined_outer_eot_margin: float
    refined_outer_target_margin: float
    refined_outer_u_eot: float
    before_nodes: int
    before_conns: int
    after_nodes: int
    after_conns: int
    burst_evals: int
    wall_time_s: float
    injected_into_archive: bool
    injected_pop_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_id": int(self.burst_id),
            "outer_gen": int(self.outer_gen),
            "target_concept": str(self.target_concept),
            "trigger_metric": str(self.trigger_metric),
            "trigger_value": float(self.trigger_value),
            "source_genome_id": int(self.source_genome_id),
            "source_eot_margin": float(self.source_eot_margin),
            "source_u_eot": float(self.source_u_eot),
            "source_ancestry_burst_tags": list(self.source_ancestry_burst_tags),
            "refined_genome_id": int(self.refined_genome_id),
            "before_u_detail_eot": float(self.before_u_detail_eot),
            "after_u_detail_eot": float(self.after_u_detail_eot),
            "u_detail_eot_gain": float(self.u_detail_eot_gain),
            "before_raw_detail_margin": float(self.before_raw_detail_margin),
            "after_raw_detail_margin": float(self.after_raw_detail_margin),
            "refined_outer_best_concept": str(self.refined_outer_best_concept),
            "refined_outer_eot_margin": float(self.refined_outer_eot_margin),
            "refined_outer_target_margin": float(self.refined_outer_target_margin),
            "refined_outer_u_eot": float(self.refined_outer_u_eot),
            "before_nodes": int(self.before_nodes),
            "before_conns": int(self.before_conns),
            "after_nodes": int(self.after_nodes),
            "after_conns": int(self.after_conns),
            "burst_evals": int(self.burst_evals),
            "wall_time_s": float(self.wall_time_s),
            "injected_into_archive": bool(self.injected_into_archive),
            "injected_pop_count": int(self.injected_pop_count),
        }


# ---------------------------------------------------------------------------
# NEAT ID Rebasing (Collision-Free Burst -> Outer Population Feedback)
# ---------------------------------------------------------------------------


def rebase_burst_genome_to_outer_tracker(
    burst_genome: Genome,
    source_stepping_stone: Genome,
    outer_tracker: InnovationTracker,
) -> Genome:
    """Rebase a burst-refined ``Genome`` cleanly onto the outer ``InnovationTracker``.

    - Preserves all node IDs and connection innovation IDs inherited from
      ``source_stepping_stone`` so NEAT gene alignment with outer relatives
      remains intact during subsequent crossover.
    - Reassigns any NEW hidden nodes and NEW connections created inside the
      isolated burst to fresh IDs strictly beyond ``outer_tracker``'s counters,
      eliminating any possibility of innovation/node/genome ID collisions.
    - Assigns a fresh outer ``genome_id`` with ``parent_ids=(source_stepping_stone.genome_id,)``.
    - Produces mathematically identical rendered outputs to ``burst_genome``.
    """
    source_node_ids = set(source_stepping_stone.nodes.keys())
    source_conn_map: dict[int, tuple[int, int]] = {
        innov: (c.in_id, c.out_id)
        for innov, c in source_stepping_stone.connections.items()
    }

    # 1. Map node IDs: keep existing source IDs; allocate fresh IDs for burst-new nodes
    node_id_map: dict[int, int] = {}
    for nid in sorted(burst_genome.nodes.keys()):
        if nid in source_node_ids:
            node_id_map[nid] = nid
        else:
            fresh_nid = int(outer_tracker._next_node_id)
            outer_tracker._next_node_id = fresh_nid + 1
            node_id_map[nid] = fresh_nid

    rebased_nodes: dict[int, NodeGene] = {}
    for old_nid, node in burst_genome.nodes.items():
        new_nid = node_id_map[old_nid]
        rebased_nodes[new_nid] = NodeGene(
            id=new_nid,
            kind=node.kind,
            activation_id=node.activation_id,
            bias=node.bias,
        )

    # 2. Map connection innovation IDs: preserve inherited connections; allocate fresh for new ones
    rebased_conns: dict[int, ConnGene] = {}
    for old_innov, conn in sorted(burst_genome.connections.items()):
        new_in = node_id_map[conn.in_id]
        new_out = node_id_map[conn.out_id]
        if (
            old_innov in source_conn_map
            and source_conn_map[old_innov] == (new_in, new_out)
            and old_innov not in rebased_conns
        ):
            new_innov = old_innov
        else:
            new_innov = int(outer_tracker._next_innovation)
            outer_tracker._next_innovation = new_innov + 1
        rebased_conns[new_innov] = ConnGene(
            in_id=new_in,
            out_id=new_out,
            weight=conn.weight,
            enabled=conn.enabled,
            innovation_id=new_innov,
        )

    return Genome(
        genome_id=outer_tracker.next_genome_id(),
        nodes=rebased_nodes,
        connections=rebased_conns,
        parent_ids=(int(source_stepping_stone.genome_id),),
        species_id=-1,
    )


# ---------------------------------------------------------------------------
# Cascade Lineage Tracker (Exact ancestry_burst_tags Propagation)
# ---------------------------------------------------------------------------


@dataclass
class GenomeLineageInfo:
    """Lineage metadata for a single genome in the closed-loop outer run."""

    genome_id: int
    parent_ids: tuple[int, ...]
    generation: int
    is_burst_refined: bool = False
    burst_id: int | None = None
    cascade_source_concept: str | None = None
    ancestry_burst_tags: frozenset[str] = field(default_factory=frozenset)
    ancestry_burst_ids: frozenset[int] = field(default_factory=frozenset)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": int(self.genome_id),
            "parent_ids": list(self.parent_ids),
            "generation": int(self.generation),
            "is_burst_refined": bool(self.is_burst_refined),
            "burst_id": int(self.burst_id) if self.burst_id is not None else None,
            "cascade_source_concept": self.cascade_source_concept,
            "ancestry_burst_tags": sorted(self.ancestry_burst_tags),
            "ancestry_burst_ids": sorted(self.ancestry_burst_ids),
        }


@dataclass
class CascadeEdgeStats:
    """Aggregated statistics for a cross-concept cascade edge ``src_concept -> dst_concept``."""

    source_concept: str
    target_concept: str
    first_gen: int
    best_eot_margin: float
    best_genome_id: int
    event_count: int = 1
    outer_descendant_count: int = 0
    in_burst_shift_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_concept": self.source_concept,
            "target_concept": self.target_concept,
            "first_gen": int(self.first_gen),
            "best_eot_margin": float(self.best_eot_margin),
            "best_genome_id": int(self.best_genome_id),
            "event_count": int(self.event_count),
            "outer_descendant_count": int(self.outer_descendant_count),
            "in_burst_shift_count": int(self.in_burst_shift_count),
        }


def attach_lineage_attributes(genome: Genome, info: GenomeLineageInfo) -> None:
    """Mirror cascade lineage tags onto a ``Genome`` instance without modifying ``Genome`` class."""
    setattr(genome, "is_burst_refined", bool(info.is_burst_refined))
    setattr(genome, "cascade_source_concept", info.cascade_source_concept)
    setattr(genome, "ancestry_burst_tags", frozenset(info.ancestry_burst_tags))
    setattr(genome, "ancestry_burst_ids", frozenset(info.ancestry_burst_ids))


class CascadeLineageTracker:
    """Tracks burst-refined lineage tags through NEAT mutation, cloning, and crossover."""

    def __init__(self) -> None:
        self.records: dict[int, GenomeLineageInfo] = {}
        self.cross_concept_edges: dict[tuple[str, str], CascadeEdgeStats] = {}
        self.burst_to_burst_chains: list[dict[str, Any]] = []

    def get(self, genome_id: int) -> GenomeLineageInfo | None:
        return self.records.get(int(genome_id))

    def get_burst_tags(self, genome_id: int) -> frozenset[str]:
        rec = self.records.get(int(genome_id))
        return rec.ancestry_burst_tags if rec is not None else frozenset()

    def get_burst_ids(self, genome_id: int) -> frozenset[int]:
        rec = self.records.get(int(genome_id))
        return rec.ancestry_burst_ids if rec is not None else frozenset()

    def is_burst_refined(self, genome_id: int) -> bool:
        rec = self.records.get(int(genome_id))
        return bool(rec.is_burst_refined) if rec is not None else False

    def get_cascade_source_concept(self, genome_id: int) -> str | None:
        rec = self.records.get(int(genome_id))
        return rec.cascade_source_concept if rec is not None else None

    def register_initial(self, population: Sequence[Genome], generation: int = 0) -> None:
        """Register Gen-0 genomes with empty burst ancestry."""
        for g in population:
            info = GenomeLineageInfo(
                genome_id=int(g.genome_id),
                parent_ids=tuple(int(p) for p in g.parent_ids),
                generation=int(generation),
                is_burst_refined=False,
                burst_id=None,
                cascade_source_concept=None,
                ancestry_burst_tags=frozenset(),
                ancestry_burst_ids=frozenset(),
            )
            self.records[info.genome_id] = info
            attach_lineage_attributes(g, info)

    def register_burst_elite(
        self,
        elite_genome: Genome,
        source_genome_id: int,
        target_concept: str,
        burst_id: int,
        generation: int,
    ) -> GenomeLineageInfo:
        """Register a burst-refined elite, tagging it with ``target_concept`` and inheriting ancestor bursts."""
        parent_tags = self.get_burst_tags(source_genome_id)
        parent_bids = self.get_burst_ids(source_genome_id)

        # Record multi-hop burst-to-burst chains when this stepping stone descended from earlier bursts
        for prev_concept in sorted(parent_tags):
            if prev_concept != target_concept:
                self.burst_to_burst_chains.append(
                    {
                        "source_burst_concept": prev_concept,
                        "target_burst_concept": str(target_concept),
                        "target_burst_id": int(burst_id),
                        "outer_gen": int(generation),
                        "source_genome_id": int(source_genome_id),
                        "refined_genome_id": int(elite_genome.genome_id),
                    }
                )

        info = GenomeLineageInfo(
            genome_id=int(elite_genome.genome_id),
            parent_ids=(int(source_genome_id),),
            generation=int(generation),
            is_burst_refined=True,
            burst_id=int(burst_id),
            cascade_source_concept=str(target_concept),
            ancestry_burst_tags=parent_tags | {str(target_concept)},
            ancestry_burst_ids=parent_bids | {int(burst_id)},
        )
        self.records[info.genome_id] = info
        attach_lineage_attributes(elite_genome, info)
        return info

    def register_offspring(self, population: Sequence[Genome], generation: int) -> None:
        """Propagate ``ancestry_burst_tags`` through NEAT clone, mutation, and crossover via ``parent_ids``."""
        for g in population:
            gid = int(g.genome_id)
            existing = self.records.get(gid)
            if existing is not None:
                # Already registered (e.g. exact injected burst elite): keep its exact tags
                attach_lineage_attributes(g, existing)
                continue

            tags: set[str] = set()
            bids: set[int] = set()
            for pid in g.parent_ids:
                p_rec = self.records.get(int(pid))
                if p_rec is not None:
                    tags.update(p_rec.ancestry_burst_tags)
                    bids.update(p_rec.ancestry_burst_ids)

            # VE-02: Preserve is_burst_refined=True on zero-mutation NEAT elitism clones
            # of burst-refined elites so pixel-identical copies never inflate outer_descendant_count.
            preserved_burst = False
            preserved_bid: int | None = None
            preserved_src: str | None = None
            if getattr(g, "_is_elitism_clone", False) and len(g.parent_ids) == 1:
                p_rec = self.records.get(int(g.parent_ids[0]))
                if p_rec is not None and p_rec.is_burst_refined:
                    preserved_burst = True
                    preserved_bid = p_rec.burst_id
                    preserved_src = p_rec.cascade_source_concept

            info = GenomeLineageInfo(
                genome_id=gid,
                parent_ids=tuple(int(p) for p in g.parent_ids),
                generation=int(generation),
                is_burst_refined=preserved_burst,
                burst_id=preserved_bid,
                cascade_source_concept=preserved_src,
                ancestry_burst_tags=frozenset(tags),
                ancestry_burst_ids=frozenset(bids),
            )
            self.records[gid] = info
            attach_lineage_attributes(g, info)

    def record_niche_insertion(
        self,
        genome: Genome,
        concept_label: str,
        eot_margin: float,
        generation: int,
        in_burst_shift: bool = False,
    ) -> list[tuple[str, str]]:
        """Record any cross-concept cascading exaptation when ``genome`` enters niche ``concept_label``."""
        tags = self.get_burst_tags(genome.genome_id)
        if not tags:
            return []
        triggered_edges: list[tuple[str, str]] = []
        for src in sorted(tags):
            if src == concept_label:
                continue
            key = (src, str(concept_label))
            triggered_edges.append(key)
            existing = self.cross_concept_edges.get(key)
            if existing is None:
                self.cross_concept_edges[key] = CascadeEdgeStats(
                    source_concept=src,
                    target_concept=str(concept_label),
                    first_gen=int(generation),
                    best_eot_margin=float(eot_margin),
                    best_genome_id=int(genome.genome_id),
                    event_count=1,
                    outer_descendant_count=0 if in_burst_shift else 1,
                    in_burst_shift_count=1 if in_burst_shift else 0,
                )
            else:
                existing.event_count += 1
                if in_burst_shift:
                    existing.in_burst_shift_count += 1
                else:
                    existing.outer_descendant_count += 1
                if float(eot_margin) > existing.best_eot_margin:
                    existing.best_eot_margin = float(eot_margin)
                    existing.best_genome_id = int(genome.genome_id)
        return triggered_edges

    def analyze_archive_cascades(
        self,
        archive: MultiNicheBranchingArchive,
        burst_concepts: Sequence[str],
    ) -> dict[str, Any]:
        """Compute exact final-archive & all-time cross-concept cascading exaptation metrics."""
        burst_set = set(burst_concepts)
        top_cross_niches: dict[str, dict[str, Any]] = {}
        any_cross_niches: dict[str, dict[str, Any]] = {}
        top_same_burst_niches: list[str] = []
        top_any_burst_descendant_niches: list[str] = []
        niche_lineage_map: dict[str, dict[str, Any]] = {}

        for concept, bucket in sorted(archive.niches.items()):
            if not bucket:
                continue
            top_entry = bucket[0]
            top_gid = int(top_entry.genome.genome_id)
            top_tags = sorted(self.get_burst_tags(top_gid))
            top_is_burst = self.is_burst_refined(top_gid)
            top_src = self.get_cascade_source_concept(top_gid)
            top_cross_sources = [t for t in top_tags if t != concept]

            bucket_tags: set[str] = set()
            bucket_cross_sources: set[str] = set()
            bucket_has_burst_refined = False
            for entry in bucket:
                egid = int(entry.genome.genome_id)
                etags = self.get_burst_tags(egid)
                bucket_tags.update(etags)
                bucket_cross_sources.update(t for t in etags if t != concept)
                if self.is_burst_refined(egid):
                    bucket_has_burst_refined = True

            top_u_det = getattr(top_entry, "u_detail_eot", None)
            niche_lineage_map[concept] = {
                "top_genome_id": top_gid,
                "top_generation": int(top_entry.generation),
                "top_eot_margin": float(top_entry.eot_margin),
                "top_u_detail_eot": float(top_u_det) if top_u_det is not None else None,
                "top_is_burst_refined": bool(top_is_burst),
                "top_cascade_source_concept": top_src,
                "top_ancestry_burst_tags": top_tags,
                "top_cross_concept_sources": top_cross_sources,
                "any_elite_burst_tags": sorted(bucket_tags),
                "any_elite_cross_concept_sources": sorted(bucket_cross_sources),
                "any_elite_is_burst_refined": bool(bucket_has_burst_refined),
                "was_burst_target": bool(concept in burst_set),
            }

            if top_tags:
                top_any_burst_descendant_niches.append(concept)
            if concept in top_tags:
                top_same_burst_niches.append(concept)
            if top_cross_sources:
                top_cross_niches[concept] = {
                    "sources": top_cross_sources,
                    "top_genome_id": top_gid,
                    "top_generation": int(top_entry.generation),
                    "top_eot_margin": float(top_entry.eot_margin),
                    "top_is_burst_refined": bool(top_is_burst),
                }
            if bucket_cross_sources:
                any_cross_niches[concept] = {
                    "sources": sorted(bucket_cross_sources),
                    "top_eot_margin": float(top_entry.eot_margin),
                    "top_has_cross_lineage": bool(top_cross_sources),
                }

        all_time_target_niches = sorted({dst for (_, dst) in self.cross_concept_edges.keys()})
        all_time_outer_target_niches = sorted(
            {
                dst
                for (_, dst), stats in self.cross_concept_edges.items()
                if stats.outer_descendant_count > 0
            }
        )

        # Group downstream cascaded concepts by each burst source concept
        by_burst_source: dict[str, dict[str, Any]] = {}
        for src in burst_concepts:
            top_children = sorted(
                c for c, info in top_cross_niches.items() if src in info["sources"]
            )
            any_children = sorted(
                c for c, info in any_cross_niches.items() if src in info["sources"]
            )
            all_time_children = sorted(
                dst for (s, dst) in self.cross_concept_edges.keys() if s == src
            )
            by_burst_source[src] = {
                "final_top_cross_concept_niches": top_children,
                "final_any_cross_concept_niches": any_children,
                "all_time_cross_concept_niches": all_time_children,
                "num_final_top_cross": len(top_children),
                "num_final_any_cross": len(any_children),
                "num_all_time_cross": len(all_time_children),
            }

        return {
            "num_final_top_cross_concept_niches": len(top_cross_niches),
            "num_final_any_cross_concept_niches": len(any_cross_niches),
            "num_all_time_cross_concept_niches": len(all_time_target_niches),
            "num_all_time_outer_cross_concept_niches": len(all_time_outer_target_niches),
            "num_final_top_same_concept_burst_niches": len(top_same_burst_niches),
            "num_final_top_any_burst_descendant_niches": len(top_any_burst_descendant_niches),
            "num_cross_concept_edges": len(self.cross_concept_edges),
            "num_burst_to_burst_chains": len(self.burst_to_burst_chains),
            "final_top_cross_concept_niches": top_cross_niches,
            "final_any_cross_concept_niches": any_cross_niches,
            "all_time_cross_concept_niches": all_time_target_niches,
            "all_time_outer_cross_concept_niches": all_time_outer_target_niches,
            "final_top_same_concept_burst_niches": top_same_burst_niches,
            "by_burst_source": by_burst_source,
            "cross_concept_edges": [
                stats.to_dict()
                for _, stats in sorted(
                    self.cross_concept_edges.items(),
                    key=lambda kv: (kv[1].first_gen, kv[0][0], kv[0][1]),
                )
            ],
            "burst_to_burst_chains": list(self.burst_to_burst_chains),
            "niche_lineage_map": niche_lineage_map,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "records": {gid: rec.to_dict() for gid, rec in self.records.items()},
            "cross_concept_edges": [s.to_dict() for s in self.cross_concept_edges.values()],
            "burst_to_burst_chains": list(self.burst_to_burst_chains),
        }


# ---------------------------------------------------------------------------
# Closed-Loop Cascading Exaptation Runner
# ---------------------------------------------------------------------------


class CascadingExaptationRunner:
    """Closed-Loop Two-Timescale Active Inference Runner with Cascading Exaptation.

    Couples an outer ``MultiNicheBranchingArchive`` + ``EoTSemanticEfeObserver``
    evolution loop with automatic opportunistic ``ExaptationBurstRunner`` bursts
    whenever an unbursted niche crosses ``burst_threshold`` (subject to warmup,
    cooldown, and ``max_bursts``), feeding the refined burst elite back into BOTH
    the global archive and the next outer generation's breeding population while
    tracking exact ``ancestry_burst_tags`` through NEAT crossover and mutation.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        output_dir: str | Path,
        cascading_cfg: CascadingConfig | None = None,
        lambda_prag: float | None = None,
        tau: float | None = None,
        gamma_amb: float | None = None,
        margin_threshold: float | None = None,
        elites_per_niche: int | None = None,
        max_frontier_size: int | None = None,
        branch_interval: int | None = None,
        branch_inject_count: int | None = None,
        branch_children_per_parent: int | None = None,
        encoder: BaseEncoder | None = None,
        observer: EoTSemanticEfeObserver | None = None,
        text_cache: CLIPTextEncoderCache | None = None,
        critic_factory: Callable[[str], DetailAwareEoTCritic] | None = None,
        detail_scorer: MultiConceptDetailScorer | None = None,
        archive_rank_by: str | None = None,
        archive_dedup_cos_threshold: float | None = None,
    ) -> None:
        self.cfg = cfg
        self.casc_cfg = cascading_cfg if cascading_cfg is not None else CascadingConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.lambda_prag = float(cfg.observer.lambda_prag if lambda_prag is None else lambda_prag)
        self.tau = float(cfg.observer.tau if tau is None else tau)
        self.gamma_amb = float(cfg.observer.gamma_amb if gamma_amb is None else gamma_amb)
        resolved_margin = float(
            cfg.branching.margin_threshold if margin_threshold is None else margin_threshold
        )
        resolved_elites = int(
            cfg.branching.elites_per_niche if elites_per_niche is None else elites_per_niche
        )
        resolved_frontier = int(
            cfg.branching.max_frontier_size if max_frontier_size is None else max_frontier_size
        )
        self.branch_interval = max(
            1, int(cfg.branching.branch_interval if branch_interval is None else branch_interval)
        )
        self.branch_inject_count = max(
            0,
            int(
                cfg.branching.branch_inject_count
                if branch_inject_count is None
                else branch_inject_count
            ),
        )
        self.branch_children_per_parent = max(
            1,
            int(
                cfg.branching.branch_children_per_parent
                if branch_children_per_parent is None
                else branch_children_per_parent
            ),
        )

        seed_everything(cfg.evolution.seed)
        self.device = resolve_device(cfg.evolution.device)
        self.rng = random.Random(cfg.evolution.seed)
        self.torch_gen = torch.Generator(device="cpu").manual_seed(cfg.evolution.seed + 101)

        self.renderer = CPPNRenderer(cfg.cppn, device=self.device)
        self.tracker = InnovationTracker(initial_node_id=cfg.cppn.num_inputs + cfg.cppn.num_outputs)
        self.speciator = Speciator(cfg.neat)

        # Shared MultiBackboneEncoder (default DINOv2-S/14 + CLIP ViT-B/32, cpu_bf16=True)
        if encoder is not None:
            self.encoder = encoder
        else:
            if "+" in cfg.encoder.model_name:
                dino_name, clip_name = [p.strip() for p in cfg.encoder.model_name.split("+", 1)]
            else:
                dino_name = "facebook/dinov2-small"
                clip_name = "openai/clip-vit-base-patch32"
            self.encoder = MultiBackboneEncoder(
                dinov2_model_name=dino_name,
                clip_model_name=clip_name,
                device=self.device,
                dinov2_pooling=cfg.encoder.dinov2_pool,
                use_amp_bf16=cfg.encoder.use_amp_bf16,
                cpu_bf16=cfg.encoder.cpu_bf16,
            )

        self.clip_model_name: str = str(
            getattr(self.encoder, "clip_model_name", "openai/clip-vit-base-patch32")
        )
        self.dinov2_model_name: str = str(
            getattr(self.encoder, "dinov2_model_name", "facebook/dinov2-small")
        )

        # Outer EoT-Hardened Semantic EFE Observer
        if observer is not None:
            self.observer = observer
        else:
            dino_dim = int(getattr(self.encoder, "dino_dim", 384))
            self.observer = EoTSemanticEfeObserver.from_clip_model(
                clip_model_name=self.clip_model_name,
                object_prompts=CONCRETE_CONCEPT_PROMPTS_64,
                concept_labels=CONCRETE_CONCEPT_LABELS_64,
                abstract_prompts=ABSTRACT_CONTROL_PROMPTS_10,
                abstract_labels=ABSTRACT_CONTROL_LABELS_10,
                dino_dim=dino_dim,
                lambda_epi=float(cfg.observer.lambda_epi),
                lambda_prag=self.lambda_prag,
                use_eot=bool(cfg.observer.use_eot),
                epistemic_kernel=cfg.observer.epistemic_kernel,
                tau=self.tau,
                gamma_amb=self.gamma_amb,
                num_features=cfg.observer.rff_dim,
                lengthscales=cfg.observer.rff_lengthscales,
                prior_precision=cfg.observer.prior_precision,
                sigma0_sq=cfg.observer.sigma0_sq,
                alpha_jit=cfg.encoder.alpha_jit,
                cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
                seed=cfg.evolution.seed,
                device=self.device,
            )

        # The observer is authoritative for its scoring weights: a prebuilt observer may differ from cfg.
        self.lambda_epi = float(self.observer.lambda_epi)
        self.lambda_prag = float(self.observer.lambda_prag)
        self.use_eot = bool(self.observer.use_eot)
        self.tau = float(self.observer.tau)
        self.gamma_amb = float(self.observer.gamma_amb)

        self._text_cache = text_cache
        self._critic_factory = critic_factory
        self._critics_cache: dict[str, DetailAwareEoTCritic] = {}
        self.detail_scorer: MultiConceptDetailScorer | None = detail_scorer
        resolved_rank_by = (
            str(archive_rank_by)
            if archive_rank_by is not None
            else ("u_detail_eot" if self.detail_scorer is not None else "eot_margin")
        )
        if resolved_rank_by == "u_detail_eot" and self.detail_scorer is None:
            if self._critic_factory is not None:
                self.detail_scorer = MultiConceptDetailScorer.from_critic_factory(
                    concept_labels=self.observer.concept_labels,
                    critic_factory=self._critic_factory,
                )
            else:
                if self._text_cache is None:
                    self._text_cache = get_clip_text_encoder_cache(
                        model_name=self.clip_model_name,
                        device=self.device,
                    )
                self.detail_scorer = MultiConceptDetailScorer.from_clip_cache(
                    concept_labels=self.observer.concept_labels,
                    model_name=self.clip_model_name,
                    device=self.device,
                    text_cache=self._text_cache,
                    gamma_amb=self.casc_cfg.burst_gamma_amb,
                    brightness_reg_weight=self.casc_cfg.burst_brightness_reg_weight,
                    min_brightness=self.casc_cfg.burst_min_brightness,
                    min_contrast=self.casc_cfg.burst_min_contrast,
                )

        self.archive = MultiNicheBranchingArchive(
            margin_threshold=resolved_margin,
            elites_per_niche=resolved_elites,
            max_frontier_size=resolved_frontier,
            rank_by=resolved_rank_by,
            dedup_cos_threshold=archive_dedup_cos_threshold,
            reject_frontier_copies=cfg.branching.reject_frontier_copies,
        )

        self._cached_trivial_dino_batch: EncodedBatch | None = None

        # Pre-seed outer DINOv2 RFF-BLR on trivial stimuli (DINOv2 only; cached for bursts)
        if cfg.observer.preseed_trivial:
            self.observer.preseed(self._get_cached_trivial_dino_batch())

        self._config_dict = cfg.to_dict()
        self._config_dict["cascading"] = self.casc_cfg.to_dict()
        self.logger = RunLogger(self.output_dir, config_dict=self._config_dict)

        self.population: list[Genome] = [
            create_initial_genome(cfg.cppn, self.tracker, self.rng)
            for _ in range(cfg.evolution.pop_size)
        ]

        # Lineage & burst state
        self.lineage = CascadeLineageTracker()
        self.lineage.register_initial(self.population, generation=0)

        self.bursted_concepts: set[str] = set()
        self.burst_events: list[BurstEventRecord] = []
        self.burst_results: list[ExaptationBurstResult] = []
        self.burst_refined_genomes: dict[str, Genome] = {}
        self._last_burst_gen: int = -10_000
        self._last_injected_pop_count: int = 0

        # Evaluation & incremental archive telemetry
        self.total_outer_evals: int = 0
        self.total_burst_evals: int = 0
        self._dino_archive = IncrementalArchiveStats(
            dim=int(getattr(self.encoder, "dino_dim", self.observer.dino_dim)),
            initial_capacity=256,
            incremental_koleo=self.cfg.diagnostics.incremental_koleo,
        )
        self._clip_archive = IncrementalArchiveStats(
            dim=int(getattr(self.encoder, "clip_dim", self.observer.clip_dim)),
            initial_capacity=256,
            incremental_koleo=self.cfg.diagnostics.incremental_koleo,
        )
        self._all_winner_margins: list[float] = []
        self._all_winner_u_eot: list[float] = []
        self._all_winner_u_var: list[float] = []

    @property
    def total_evals(self) -> int:
        return int(self.total_outer_evals + self.total_burst_evals)

    def _encode_with_encoder(self, enc: BaseEncoder, images: torch.Tensor) -> EncodedBatch:
        use_jitter = (
            self.cfg.encoder.jitter_views >= 1
            and self.cfg.encoder.jitter_max_shift_px > 0.0
        )
        if use_jitter:
            return enc.encode_with_jitter(
                images,
                num_views=self.cfg.encoder.jitter_views,
                max_shift_px=self.cfg.encoder.jitter_max_shift_px,
            )
        return enc.encode_with_jitter(images, num_views=0, max_shift_px=0.0)

    def _encode_images(self, images: torch.Tensor) -> EncodedBatch:
        return self._encode_with_encoder(self.encoder, images)

    def _get_cached_trivial_dino_batch(self) -> EncodedBatch:
        """Encode trivial stimuli through DINOv2 once and cache across all cascading bursts."""
        if self._cached_trivial_dino_batch is None:
            trivial_imgs = make_trivial_stimuli(
                render_size=self.cfg.cppn.render_size,
                device=self.device,
                seed=self.cfg.evolution.seed,
            )
            dino_sub = getattr(self.encoder, "dinov2", None)
            if isinstance(dino_sub, BaseEncoder):
                self._cached_trivial_dino_batch = self._encode_with_encoder(dino_sub, trivial_imgs)
            else:
                trivial_enc = self._encode_images(trivial_imgs)
                self._cached_trivial_dino_batch = _extract_dino_subbatch(
                    trivial_enc, int(self.observer.dino_dim)
                )
        return self._cached_trivial_dino_batch

    def _encode_and_score_population(
        self, images: torch.Tensor
    ) -> tuple[EncodedBatch | None, EoTSemanticBatchDetails, float, float, bool]:
        """Encode population images and score with ``EoTSemanticEfeObserver``.

        Applies fast paths for ``use_eot=False`` (single-view CLIP) and
        ``lambda_epi == 0.0`` (skip full-pop DINOv2; encode only ``M`` winners).
        """
        dino_sub = getattr(self.encoder, "dinov2", None)
        clip_sub = getattr(self.encoder, "clip", None)
        can_split = (
            isinstance(dino_sub, BaseEncoder)
            and isinstance(clip_sub, BaseEncoder)
            and isinstance(self.observer, EoTSemanticEfeObserver)
        )
        use_eot = bool(getattr(self.observer, "use_eot", True))
        skip_dino = float(getattr(self.observer, "lambda_epi", 1.0)) == 0.0

        if not can_split or (use_eot and not skip_dino):
            t0 = time.perf_counter()
            encoded = self._encode_images(images)
            encode_ms = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            details = self.observer.score_detailed(encoded)
            score_ms = (time.perf_counter() - t0) * 1000.0
            return encoded, details, encode_ms, score_ms, False

        use_jitter = (
            self.cfg.encoder.jitter_views >= 1
            and self.cfg.encoder.jitter_max_shift_px > 0.0
        )
        t0 = time.perf_counter()
        if use_eot and use_jitter:
            clip_batch = clip_sub.encode_with_jitter(
                images,
                num_views=self.cfg.encoder.jitter_views,
                max_shift_px=self.cfg.encoder.jitter_max_shift_px,
            )
            clip_views = (
                clip_batch.view_embeddings
                if clip_batch.view_embeddings is not None
                else clip_batch.embeddings.unsqueeze(1)
            )
        else:
            clip_views = clip_sub.encode(images).unsqueeze(1)

        dino_batch: EncodedBatch | None
        if skip_dino:
            dino_batch = None
        else:
            dino_batch = self._encode_with_encoder(dino_sub, images)
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        details = self.observer.score_split(dino_batch=dino_batch, clip_views=clip_views)
        score_ms = (time.perf_counter() - t0) * 1000.0
        return dino_batch, details, encode_ms, score_ms, skip_dino

    def _get_or_create_critic(self, target_concept: str) -> DetailAwareEoTCritic:
        if target_concept in self._critics_cache:
            return self._critics_cache[target_concept]
        if self._critic_factory is not None:
            critic = self._critic_factory(target_concept)
        else:
            if self._text_cache is None:
                self._text_cache = get_clip_text_encoder_cache(
                    model_name=self.clip_model_name,
                    device=self.device,
                )
            critic = DetailAwareEoTCritic.from_clip(
                target_concept=target_concept,
                model_name=self.clip_model_name,
                device=self.device,
                text_cache=self._text_cache,
                gamma_amb=self.casc_cfg.burst_gamma_amb,
                brightness_reg_weight=self.casc_cfg.burst_brightness_reg_weight,
                min_brightness=self.casc_cfg.burst_min_brightness,
                min_contrast=self.casc_cfg.burst_min_contrast,
            )
        self._critics_cache[target_concept] = critic
        return critic

    def _entry_trigger_value(self, entry: NicheEntry) -> float:
        if self.casc_cfg.burst_trigger_metric == "u_eot":
            return float(entry.u_eot)
        return float(entry.eot_margin)

    def _select_burst_candidate(self, gen: int) -> tuple[str, NicheEntry, float] | None:
        """Check whether an automatic opportunistic burst should trigger at ``gen``."""
        if len(self.burst_events) >= self.casc_cfg.max_bursts:
            return None
        if gen < self.casc_cfg.min_burst_gen:
            return None
        if (gen - self._last_burst_gen) < self.casc_cfg.burst_cooldown:
            return None

        best_choice: tuple[str, NicheEntry, float] | None = None
        for concept, bucket in self.archive.niches.items():
            if not bucket or concept in self.bursted_concepts:
                continue
            top = bucket[0]
            # Check threshold across the niche bucket (so a niche that crossed the broad
            # discovery threshold still triggers even when bucket[0] is ranked by u_detail_eot),
            # while starting the refinement burst from the top-ranked stepping stone bucket[0].
            val = max(self._entry_trigger_value(e) for e in bucket)
            if val >= self.casc_cfg.burst_threshold:
                if best_choice is None or (val, top.eot_margin, top.u_eot) > (
                    best_choice[2],
                    best_choice[1].eot_margin,
                    best_choice[1].u_eot,
                ):
                    best_choice = (concept, top, val)
        return best_choice

    @torch.no_grad()
    def _run_and_integrate_burst(
        self,
        gen: int,
        target_concept: str,
        stepping_entry: NicheEntry,
        trigger_val: float,
        verbose: bool = True,
    ) -> tuple[BurstEventRecord, Genome, ExaptationBurstResult]:
        """Fork a short isolated ExaptationBurstRunner and integrate its elite into the archive."""
        burst_id = len(self.burst_events) + 1
        source_stone = stepping_entry.genome.clone()
        source_tags = sorted(self.lineage.get_burst_tags(source_stone.genome_id))

        burst_seed = int(self.cfg.evolution.seed) + 1000 * burst_id + int(gen)
        burst_cfg = ExaptationBurstConfig(
            target_concept=target_concept,
            source_concept=target_concept,
            pop_size=self.casc_cfg.burst_pop_size,
            num_parents=self.casc_cfg.burst_num_parents,
            elitism=self.casc_cfg.burst_elitism,
            generations=self.casc_cfg.burst_generations,
            render_size=self.cfg.cppn.render_size,
            color_mode=self.cfg.cppn.color_mode,
            activation_preset=self.cfg.cppn.activation_preset,
            radial_scale=self.cfg.cppn.radial_scale,
            activations=list(self.cfg.cppn.activations),
            jitter_views=self.cfg.encoder.jitter_views,
            jitter_max_shift_px=self.cfg.encoder.jitter_max_shift_px,
            lambda_prag=self.casc_cfg.burst_lambda_prag,
            lambda_epi=self.casc_cfg.burst_lambda_epi,
            gamma_amb=self.casc_cfg.burst_gamma_amb,
            brightness_reg_weight=self.casc_cfg.burst_brightness_reg_weight,
            min_brightness=self.casc_cfg.burst_min_brightness,
            min_contrast=self.casc_cfg.burst_min_contrast,
            boltzmann_beta=self.casc_cfg.burst_boltzmann_beta,
            rff_dim=self.cfg.observer.rff_dim,
            rff_lengthscales=self.cfg.observer.rff_lengthscales,
            prior_precision=self.cfg.observer.prior_precision,
            sigma0_sq=self.cfg.observer.sigma0_sq,
            alpha_jit=self.cfg.encoder.alpha_jit,
            preseed_trivial=self.casc_cfg.burst_preseed_trivial,
            snapshot_gens=(0, max(0, self.casc_cfg.burst_generations - 1)),
            dinov2_model_name=self.dinov2_model_name,
            dinov2_pooling=self.cfg.encoder.dinov2_pool,
            clip_model_name=self.clip_model_name,
            use_amp_bf16=self.cfg.encoder.use_amp_bf16,
            cpu_bf16=self.cfg.encoder.cpu_bf16,
            device=self.cfg.evolution.device,
            seed=burst_seed,
            max_nodes=self.cfg.neat.max_nodes,
            max_conns=self.cfg.neat.max_conns,
            tie_inherits_both=self.cfg.neat.tie_inherits_both,
        )

        critic = self._get_or_create_critic(target_concept)
        burst_runner = ExaptationBurstRunner(
            config=burst_cfg,
            encoder=self.encoder,
            critic=critic,
        )
        burst_res = burst_runner.run(
            stepping_stone=source_stone,
            run_name=f"burst_{burst_id:02d}_g{gen:03d}_{target_concept.replace(' ', '_')}",
            preseed_dino_batch=(
                self._get_cached_trivial_dino_batch()
                if self.casc_cfg.burst_preseed_trivial
                else None
            ),
        )
        burst_evals = int(self.casc_cfg.burst_generations * self.casc_cfg.burst_pop_size)
        self.total_burst_evals += burst_evals

        # Rebase refined genome cleanly onto the outer InnovationTracker
        raw_refined = burst_res.final_snapshot.genome
        rebased_elite = rebase_burst_genome_to_outer_tracker(
            burst_genome=raw_refined,
            source_stepping_stone=source_stone,
            outer_tracker=self.tracker,
        )

        # Register burst-refined elite in lineage tracker (marks is_burst_refined & cascade_source_concept)
        self.lineage.register_burst_elite(
            elite_genome=rebased_elite,
            source_genome_id=source_stone.genome_id,
            target_concept=target_concept,
            burst_id=burst_id,
            generation=gen,
        )

        # Score rebased elite under outer EoTSemanticEfeObserver (preserving outer pop stats)
        prev_last_stats = dict(self.observer._last_stats)
        prev_last_details = self.observer.last_details
        try:
            elite_img = self.renderer.render_batch([rebased_elite])
            elite_enc = self._encode_images(elite_img)
            elite_det = self.observer.score_detailed(elite_enc)
        finally:
            self.observer._last_stats = prev_last_stats
            self.observer.last_details = prev_last_details

        outer_best_concept = str(elite_det.best_concept_labels[0])
        outer_eot_margin = float(elite_det.eot_margin[0].item())
        outer_u_eot = float(elite_det.u_eot[0].item())
        outer_bald = float(elite_det.raw_bald[0].item())
        outer_dino = elite_det.dino_embeddings[0]
        outer_clip = elite_det.clip_embeddings[0]

        # Canonical view-consistent target-concept EoT margin (VE-05 / VC-10):
        # margin_eot(t_idx) = mean_v[cos(z_v, t_{t_idx}) - max_a cos(z_v, t_a)], matching
        # outer eot_margin identically whenever outer_best_concept == target_concept.
        target_margin = outer_eot_margin
        if target_concept in self.observer.concept_labels:
            t_idx = self.observer.concept_labels.index(target_concept)
            if elite_det.concept_eot_margins is not None:
                target_margin = float(elite_det.concept_eot_margins[0, t_idx].item())
            elif elite_det.clip_view_embeddings is not None:
                t_vec = self.observer.object_text_embeds[t_idx].to(
                    elite_det.clip_view_embeddings.device
                )
                abs_t = self.observer.abstract_text_embeds.to(
                    elite_det.clip_view_embeddings.device
                )
                t_views = elite_det.clip_view_embeddings[0] @ t_vec
                max_abs_views = (elite_det.clip_view_embeddings[0] @ abs_t.T).max(dim=-1).values
                target_margin = float((t_views - max_abs_views).mean().item())

        # Compute u_detail_eot under the exact same vectorized scorer used for outer candidates
        elite_clip_views = (
            elite_det.clip_view_embeddings
            if elite_det.clip_view_embeddings is not None
            else outer_clip.unsqueeze(0).unsqueeze(1)
        )
        target_u_detail: float | None = None
        if self.detail_scorer is not None:
            target_u_detail = float(
                self.detail_scorer.score_concept(
                    clip_view_embeds=elite_clip_views,
                    concept_label=target_concept,
                    images=elite_img,
                )[0].item()
            )
        elif self.archive.rank_by == "u_detail_eot":
            target_u_detail = float(
                critic.score_clip_views(elite_clip_views, images=elite_img).u_detail_eot[0].item()
            )

        # Inject refined elite into the global MultiNicheBranchingArchive using the exact same
        # symmetric archive.insert() ranking & entry rules as outer evolution (zero special casing).
        ins_target = self.archive.insert(
            genome=rebased_elite,
            concept_label=target_concept,
            eot_margin=target_margin,
            u_eot=outer_u_eot,
            bald_score=outer_bald,
            generation=gen,
            dino_embedding=outer_dino,
            clip_embedding=outer_clip,
            u_detail_eot=target_u_detail,
            # Burst elites have raw BALD only; the frontier pool ranks within-generation z-scores.
            include_in_frontier=False,
        )
        injected_into_archive = bool(ins_target["niche_added"])

        # Ensure lineage attributes are mirrored on archived copy inside target niche
        for entry in self.archive.niches.get(target_concept, ()):
            if entry.genome.genome_id == rebased_elite.genome_id:
                attach_lineage_attributes(entry.genome, self.lineage.records[rebased_elite.genome_id])

        # Also check if burst elite shifted outer argmax to another positive-margin concept
        if outer_best_concept != target_concept and outer_eot_margin > self.archive.margin_threshold:
            other_u_detail: float | None = None
            if self.detail_scorer is not None:
                other_u_detail = float(
                    self.detail_scorer.score_concept(
                        clip_view_embeds=elite_clip_views,
                        concept_label=outer_best_concept,
                        images=elite_img,
                    )[0].item()
                )
            ins_other = self.archive.insert(
                genome=rebased_elite,
                concept_label=outer_best_concept,
                eot_margin=outer_eot_margin,
                u_eot=outer_u_eot,
                bald_score=outer_bald,
                generation=gen,
                dino_embedding=outer_dino,
                clip_embedding=outer_clip,
                u_detail_eot=other_u_detail,
                include_in_frontier=False,
            )
            if ins_other["niche_added"]:
                for entry in self.archive.niches.get(outer_best_concept, ()):
                    if entry.genome.genome_id == rebased_elite.genome_id:
                        attach_lineage_attributes(
                            entry.genome, self.lineage.records[rebased_elite.genome_id]
                        )
                # VE-02: Gate cascade logging strictly on niche_added == True
                self.lineage.record_niche_insertion(
                    genome=rebased_elite,
                    concept_label=outer_best_concept,
                    eot_margin=outer_eot_margin,
                    generation=gen,
                    in_burst_shift=True,
                )

        # Give newly burst-refined niche immediate fair branching priority
        if self.casc_cfg.reset_niche_branch_count_on_burst and target_concept in self.archive.branch_counts:
            min_bc = min(self.archive.branch_counts.values(), default=0)
            self.archive.branch_counts[target_concept] = int(min_bc)

        self.bursted_concepts.add(target_concept)
        self._last_burst_gen = int(gen)
        self.burst_refined_genomes[target_concept] = rebased_elite.clone()
        attach_lineage_attributes(
            self.burst_refined_genomes[target_concept],
            self.lineage.records[rebased_elite.genome_id],
        )

        # Initial estimate capped by replaceable slots (updated to exact len(injected) after injection)
        elitism_guard = min(max(0, int(self.cfg.neat.elitism)), int(self.cfg.evolution.pop_size))
        max_replaceable = max(0, int(self.cfg.evolution.pop_size) - elitism_guard)
        planned_inject = min(
            max_replaceable,
            (1 if self.casc_cfg.burst_inject_exact else 0)
            + max(0, int(self.casc_cfg.burst_inject_children))
            + max(0, int(self.casc_cfg.burst_inject_crossovers)),
        )

        event = BurstEventRecord(
            burst_id=burst_id,
            outer_gen=int(gen),
            target_concept=target_concept,
            trigger_metric=self.casc_cfg.burst_trigger_metric,
            trigger_value=float(trigger_val),
            source_genome_id=int(source_stone.genome_id),
            source_eot_margin=float(stepping_entry.eot_margin),
            source_u_eot=float(stepping_entry.u_eot),
            source_ancestry_burst_tags=source_tags,
            refined_genome_id=int(rebased_elite.genome_id),
            before_u_detail_eot=float(burst_res.before_snapshot.u_detail_eot),
            after_u_detail_eot=float(burst_res.final_snapshot.u_detail_eot),
            u_detail_eot_gain=float(burst_res.u_detail_eot_gain),
            before_raw_detail_margin=float(burst_res.before_snapshot.raw_detail_margin),
            after_raw_detail_margin=float(burst_res.final_snapshot.raw_detail_margin),
            refined_outer_best_concept=outer_best_concept,
            refined_outer_eot_margin=outer_eot_margin,
            refined_outer_target_margin=target_margin,
            refined_outer_u_eot=outer_u_eot,
            before_nodes=int(burst_res.before_snapshot.num_nodes),
            before_conns=int(burst_res.before_snapshot.num_conns),
            after_nodes=int(burst_res.final_snapshot.num_nodes),
            after_conns=int(burst_res.final_snapshot.num_conns),
            burst_evals=burst_evals,
            wall_time_s=float(burst_res.wall_time_s),
            injected_into_archive=injected_into_archive,
            injected_pop_count=planned_inject,
        )
        self.burst_events.append(event)
        self.burst_results.append(burst_res)

        if verbose:
            chain_str = f" [CASCADE FROM {source_tags}]" if source_tags else ""
            print(
                f"  >>> [AUTO-BURST #{burst_id} @ Gen {gen}] concept='{target_concept}' "
                f"(trigger {self.casc_cfg.burst_trigger_metric}={trigger_val:+.4f}){chain_str} | "
                f"u_detail_eot: {event.before_u_detail_eot:+.4f} -> {event.after_u_detail_eot:+.4f} "
                f"(gain {event.u_detail_eot_gain:+.4f}) | "
                f"outer_margin={target_margin:+.4f} (best='{outer_best_concept}') | "
                f"N/E: {event.before_nodes}/{event.before_conns} -> {event.after_nodes}/{event.after_conns} | "
                f"{event.wall_time_s:.1f}s",
                flush=True,
            )

        return event, rebased_elite, burst_res

    def _inject_burst_elite_into_population(
        self,
        next_pop: list[Genome],
        rebased_elite: Genome,
        current_population: Sequence[Genome],
        winner_idx: Sequence[int],
        scores_list: Sequence[float],
        protected_tail: int = 0,
    ) -> list[Genome]:
        """Inject the burst-refined elite, mutated children, and crossover hybrids into ``next_pop``.

        Preserves both outer elitism slots at the head ``[0 : elitism_guard]`` and any
        Picbreeder ``branch_offspring`` at the tail ``[pop_size - protected_tail :]`` (VE-01).
        """
        pop_size = len(next_pop)
        elitism_guard = min(max(0, int(self.cfg.neat.elitism)), pop_size)
        protected_tail_clamped = min(
            max(0, int(protected_tail)),
            max(0, pop_size - elitism_guard),
        )
        max_replaceable = max(0, pop_size - elitism_guard - protected_tail_clamped)
        if max_replaceable == 0:
            self._last_injected_pop_count = 0
            return next_pop

        injected: list[Genome] = []
        # D6: no tracker.reset_generation() here. Reproduction already reset the per-generation
        # innovation cache, so an injected child and a core child that make the same structural
        # mutation in this generation share one innovation id.

        # 1. Exact burst-refined elite (keeps its exact refined genome_id & is_burst_refined=True)
        if self.casc_cfg.burst_inject_exact and len(injected) < max_replaceable:
            exact_copy = rebased_elite.clone()
            attach_lineage_attributes(exact_copy, self.lineage.records[rebased_elite.genome_id])
            injected.append(exact_copy)

        # 2. Mutated offspring radiating around the refined UFR stepping stone
        for _ in range(max(0, int(self.casc_cfg.burst_inject_children))):
            if len(injected) >= max_replaceable:
                break
            child = rebased_elite.clone(
                new_genome_id=self.tracker.next_genome_id(),
                parent_ids=(rebased_elite.genome_id,),
            )
            mutate_genome(child, self.cfg.neat, self.cfg.cppn, self.tracker, self.rng)
            injected.append(child)

        # 3. Crossover hybrids mating the burst elite with active outer winners
        top_score = max((scores_list[i] for i in winner_idx), default=0.0) + 1.0
        for _ in range(max(0, int(self.casc_cfg.burst_inject_crossovers))):
            if len(injected) >= max_replaceable or not winner_idx:
                break
            mate_idx = self.rng.choice(list(winner_idx))
            mate = current_population[mate_idx]
            hybrid = crossover(
                rebased_elite,
                mate,
                top_score,
                float(scores_list[mate_idx]),
                self.tracker,
                self.rng,
                max_nodes=self.cfg.neat.max_nodes,
                max_conns=self.cfg.neat.max_conns,
                tie_inherits_both=self.cfg.neat.tie_inherits_both,
            )
            mutate_genome(hybrid, self.cfg.neat, self.cfg.cppn, self.tracker, self.rng)
            injected.append(hybrid)

        self._last_injected_pop_count = len(injected)
        if not injected:
            return next_pop

        # Replace non-elite core_pop slots strictly BEFORE any protected branch_offspring tail
        out_pop = list(next_pop)
        end_pos = pop_size - protected_tail_clamped
        start_pos = end_pos - len(injected)
        out_pop[start_pos:end_pos] = injected
        return out_pop

    def _reproduce_with_branching(
        self,
        gen: int,
        scores_list: list[float],
        winner_idx: list[int],
    ) -> tuple[list[Genome], int, list[str]]:
        """Reproduce next generation with periodic Picbreeder-style niche branching."""
        should_branch = (
            self.branch_inject_count > 0
            and gen > 0
            and gen % self.branch_interval == 0
            and (self.archive.num_niches > 0 or len(self.archive.frontier_pool) > 0)
        )
        if not should_branch:
            self._last_branch_offspring_count = 0
            next_pop = reproduce_population(
                population=self.population,
                scores=scores_list,
                parent_indices=winner_idx,
                pop_size=self.cfg.evolution.pop_size,
                neat_cfg=self.cfg.neat,
                cppn_cfg=self.cfg.cppn,
                tracker=self.tracker,
                rng=self.rng,
            )
            return next_pop, 0, []

        branch_entries = self.archive.sample_branch_parents(
            k=self.branch_inject_count,
            rng=self.rng,
            prefer_underexplored=True,
        )
        if not branch_entries:
            self._last_branch_offspring_count = 0
            next_pop = reproduce_population(
                population=self.population,
                scores=scores_list,
                parent_indices=winner_idx,
                pop_size=self.cfg.evolution.pop_size,
                neat_cfg=self.cfg.neat,
                cppn_cfg=self.cfg.cppn,
                tracker=self.tracker,
                rng=self.rng,
            )
            return next_pop, 0, []

        self.tracker.reset_generation()
        branch_offspring: list[Genome] = []
        branched_labels: list[str] = []
        max_branch_slots = max(1, self.cfg.evolution.pop_size // 4)
        for entry in branch_entries:
            branched_labels.append(entry.concept_label)
            for _ in range(self.branch_children_per_parent):
                if len(branch_offspring) >= max_branch_slots:
                    break
                child = entry.genome.clone(
                    new_genome_id=self.tracker.next_genome_id(),
                    parent_ids=(entry.genome.genome_id,),
                )
                mutate_genome(child, self.cfg.neat, self.cfg.cppn, self.tracker, self.rng)
                branch_offspring.append(child)

        active_species_ids = {g.species_id for g in self.population if g.species_id >= 0}
        breeding_pop = list(self.population)
        breeding_scores = list(scores_list)
        breeding_parents = list(winner_idx)
        top_score = max(scores_list[i] for i in winner_idx)
        tie_break_step = max(1e-3, abs(top_score) * 1e-6)
        tie = self.cfg.branching.archived_parents_tie
        for idx_b, entry in enumerate(branch_entries):
            archived_parent = entry.genome.clone()
            if (
                archived_parent.species_id < 0
                or archived_parent.species_id not in active_species_ids
            ):
                archived_parent.species_id = -(idx_b + 1)
            breeding_parents.append(len(breeding_pop))
            breeding_pop.append(archived_parent)
            breeding_scores.append(top_score if tie else top_score + tie_break_step * (idx_b + 1))

        remaining_slots = max(1, self.cfg.evolution.pop_size - len(branch_offspring))
        core_pop = reproduce_population(
            population=breeding_pop,
            scores=breeding_scores,
            parent_indices=breeding_parents,
            pop_size=remaining_slots,
            neat_cfg=replace(self.cfg.neat, tie_inherits_both=False) if tie else self.cfg.neat,
            cppn_cfg=self.cfg.cppn,
            tracker=self.tracker,
            rng=self.rng,
            elite_pool_indices=winner_idx,
            reset_tracker=False,
        )
        next_pop = (core_pop + branch_offspring)[: self.cfg.evolution.pop_size]
        self._last_branch_offspring_count = max(0, len(next_pop) - len(core_pop))
        return next_pop, len(branch_entries), branched_labels

    def run(
        self,
        verbose: bool = True,
        render_showcase: bool = True,
        showcase_tile_size: int | None = None,
        showcase_max_items: int | None = None,
    ) -> dict[str, Any]:
        """Run Closed-Loop Two-Timescale Active Inference with Cascading Exaptation."""
        num_gens = self.cfg.evolution.generations
        grid_interval = self.cfg.diagnostics.grid_interval
        ckpt_interval = self.cfg.diagnostics.checkpoint_interval
        tile_size = int(
            self.cfg.branching.showcase_tile_size
            if showcase_tile_size is None
            else showcase_tile_size
        )
        max_items = int(
            self.cfg.branching.showcase_max_items
            if showcase_max_items is None
            else showcase_max_items
        )

        self.logger.start_fresh()
        t_run_start = time.perf_counter()
        last_record: dict[str, Any] = {}

        for gen in range(num_gens):
            t_gen0 = time.perf_counter()

            # 1. Render population
            t0 = time.perf_counter()
            images = self.renderer.render_batch(self.population)
            render_ms = (time.perf_counter() - t0) * 1000.0
            self.total_outer_evals += len(self.population)

            # 2-3. Encode (with fast paths for use_eot=False / lambda_epi=0.0) & score
            encoded_for_update, details, encode_ms, score_ms, deferred_dino = (
                self._encode_and_score_population(images)
            )
            scores = details.scores

            # 4. Scale-invariant Boltzmann Gumbel-top-M parent selection
            t_post0 = time.perf_counter()
            sel = boltzmann_select(scores.score, self.cfg.selection, generator=self.torch_gen)
            winner_idx = sel.parent_indices
            winner_set = set(winner_idx)

            # When lambda_epi == 0.0 skipped full-pop DINOv2 encoding, encode only the M winners
            if deferred_dino:
                t_enc_w0 = time.perf_counter()
                dino_sub = getattr(self.encoder, "dinov2")
                winner_dino_dev = dino_sub.encode(images[winner_idx])
                encode_ms += (time.perf_counter() - t_enc_w0) * 1000.0
                winner_dino = winner_dino_dev.detach().float().cpu()
                details.dino_embeddings[winner_idx] = winner_dino
                update_batch = EncodedBatch(embeddings=winner_dino_dev)
                update_indices: list[int] | None = None
            else:
                winner_dino = details.dino_embeddings[winner_idx]
                assert encoded_for_update is not None
                update_batch = encoded_for_update
                update_indices = winner_idx

            # 5. Revisit rate on DINOv2 embeddings BEFORE appending current winners
            winner_clip = details.clip_embeddings[winner_idx]
            rev_rate = self._dino_archive.revisit_rate(
                current_embeddings=winner_dino,
                current_gen=gen,
                min_gen_gap=self.cfg.diagnostics.revisit_min_gen_gap,
                cos_threshold=self.cfg.diagnostics.revisit_cos_threshold,
            )

            self._dino_archive.append(winner_dino, gen=gen)
            self._clip_archive.append(winner_clip, gen=gen)

            # 6. Update Multi-Niche Branching Archive + record cross-concept cascades
            candidate_indices = set(winner_idx)
            for idx in range(len(self.population)):
                if float(details.eot_margin[idx].item()) > self.archive.margin_threshold:
                    candidate_indices.add(idx)

            cand_list = sorted(candidate_indices)
            cand_u_detail: dict[int, float] = {}
            if self.detail_scorer is not None and cand_list:
                clip_views_src = (
                    details.clip_view_embeddings
                    if details.clip_view_embeddings is not None
                    else details.clip_embeddings.unsqueeze(1)
                )
                u_det_t = self.detail_scorer.score_selected_concepts(
                    clip_view_embeds=clip_views_src[cand_list],
                    concept_labels=[details.best_concept_labels[i] for i in cand_list],
                    images=images[cand_list],
                )
                for pos, idx in enumerate(cand_list):
                    cand_u_detail[idx] = float(u_det_t[pos].item())

            # D2: Stationary within-generation BALD z-score for frontier pool ranking
            raw_bald_t = details.raw_bald.detach().float().cpu()
            finite_bald = raw_bald_t[torch.isfinite(raw_bald_t)]
            if finite_bald.numel() >= 2:
                b_mean = float(finite_bald.mean().item())
                b_std = float(finite_bald.std(unbiased=False).item())
                bald_z_t = (raw_bald_t - b_mean) / (b_std + 1e-8)
            else:
                bald_z_t = torch.zeros_like(raw_bald_t)

            species = self.speciator.speciate(self.population, self.rng) if self.cfg.branching.speciate_before_archive else None
            new_concepts_this_gen = 0
            cascade_events_this_gen = 0
            for idx in cand_list:
                genome = self.population[idx]
                c_label = details.best_concept_labels[idx]
                c_margin = float(details.eot_margin[idx].item())
                c_u_eot = float(details.u_eot[idx].item())
                f_score_i = float(bald_z_t[idx].item()) if torch.isfinite(bald_z_t[idx]) else float("-inf")
                res = self.archive.insert(
                    genome=genome,
                    concept_label=c_label,
                    eot_margin=c_margin,
                    u_eot=c_u_eot,
                    bald_score=float(details.raw_bald[idx].item()),
                    generation=gen,
                    dino_embedding=(
                        details.dino_embeddings[idx]
                        if (not deferred_dino or idx in winner_set)
                        else None
                    ),
                    clip_embedding=details.clip_embeddings[idx],
                    u_detail_eot=cand_u_detail.get(idx),
                    frontier_score=f_score_i,
                )
                if res["new_concept"]:
                    new_concepts_this_gen += 1
                if res["niche_added"]:
                    # Mirror lineage attributes onto any archived clone
                    rec_info = self.lineage.get(genome.genome_id)
                    if rec_info is not None:
                        for entry in self.archive.niches.get(c_label, ()):
                            if entry.genome.genome_id == genome.genome_id:
                                attach_lineage_attributes(entry.genome, rec_info)
                    # VE-02: Gate cascade recording strictly on niche_added == True and skip
                    # burst-refined elites (and their zero-mutation elitism clones).
                    if not self.lineage.is_burst_refined(genome.genome_id):
                        edges = self.lineage.record_niche_insertion(
                            genome=genome,
                            concept_label=c_label,
                            eot_margin=c_margin,
                            generation=gen,
                            in_burst_shift=False,
                        )
                        if edges:
                            cascade_events_this_gen += len(edges)

            for idx in winner_idx:
                self._all_winner_margins.append(float(details.eot_margin[idx].item()))
                self._all_winner_u_eot.append(float(details.u_eot[idx].item()))
                self._all_winner_u_var.append(float(details.u_var[idx].item()))

            # 7. Online posterior update on selected winners
            obs_stats = self.observer.update(update_batch, update_indices, generation=gen)
            observer_ms = score_ms + (time.perf_counter() - t_post0) * 1000.0

            # 8. Automatic Opportunistic Burst Trigger (only if outer gens remain to receive feedback)
            burst_triggered_concept: str | None = None
            injected_burst_elite: Genome | None = None
            triggered_event: BurstEventRecord | None = None
            if gen < num_gens - 1:
                candidate = self._select_burst_candidate(gen)
                if candidate is not None:
                    b_concept, b_entry, b_val = candidate
                    event, rebased_elite, _ = self._run_and_integrate_burst(
                        gen=gen,
                        target_concept=b_concept,
                        stepping_entry=b_entry,
                        trigger_val=b_val,
                        verbose=verbose,
                    )
                    burst_triggered_concept = event.target_concept
                    injected_burst_elite = rebased_elite
                    triggered_event = event

            # 9. Speciation & telemetry
            if species is None:
                species = self.speciator.speciate(self.population, self.rng)
            complexity = compute_cppn_complexity(self.population)

            score_t = scores.score.detach().float().cpu()
            epi_t = scores.epistemic.detach().float().cpu()
            alea_t = scores.aleatoric.detach().float().cpu()

            dino_erank = self._dino_archive.effective_rank()
            dino_koleo = self._dino_archive.koleo_entropy()
            dino_cos = self._dino_archive.mean_pairwise_cosine_distance()
            clip_erank = self._clip_archive.effective_rank()
            clip_koleo = self._clip_archive.koleo_entropy()

            winner_margins = details.eot_margin[winner_idx]
            winner_pos_frac = float((winner_margins > 0.0).float().mean().item())
            pop_burst_descendants = sum(
                1 for g in self.population if bool(self.lineage.get_burst_tags(g.genome_id))
            )

            # 10. Reproduce with periodic Picbreeder branching + burst feedback injection
            branched_count = 0
            branched_labels: list[str] = []
            next_population: list[Genome] | None = None
            if gen < num_gens - 1:
                next_population, branched_count, branched_labels = self._reproduce_with_branching(
                    gen=gen,
                    scores_list=score_t.tolist(),
                    winner_idx=winner_idx,
                )
                if injected_burst_elite is not None:
                    next_population = self._inject_burst_elite_into_population(
                        next_pop=next_population,
                        rebased_elite=injected_burst_elite,
                        current_population=self.population,
                        winner_idx=winner_idx,
                        scores_list=score_t.tolist(),
                        protected_tail=getattr(self, "_last_branch_offspring_count", 0),
                    )
                    if triggered_event is not None:
                        triggered_event.injected_pop_count = int(self._last_injected_pop_count)
                self.lineage.register_offspring(next_population, generation=gen + 1)

            wall_s = time.perf_counter() - t_run_start
            record: dict[str, Any] = {
                "gen": gen,
                "wall_time_s": wall_s,
                "gen_time_ms": (time.perf_counter() - t_gen0) * 1000.0,
                "render_ms": render_ms,
                "encode_ms": encode_ms,
                "observer_ms": observer_ms,
                "total_outer_evals": self.total_outer_evals,
                "total_burst_evals": self.total_burst_evals,
                "total_evals": self.total_evals,
                "bald_mean": float(details.raw_bald.mean().item()),
                "bald_max": float(details.raw_bald.max().item()),
                "score_mean": float(score_t.mean().item()),
                "score_max": float(score_t.max().item()),
                "epistemic_mean": float(epi_t.mean().item()),
                "aleatoric_mean": float(alea_t.mean().item()),
                "n_eff": float(sel.n_eff),
                "beta_used": float(sel.beta_used),
                "active_species": len(species),
                "mean_nodes": float(complexity["mean_nodes"]),
                "max_nodes": int(complexity["max_nodes"]),
                "mean_conns": float(complexity["mean_conns"]),
                "max_conns": int(complexity["max_conns"]),
                "mean_depth": float(complexity["mean_depth"]),
                "max_depth": int(complexity["max_depth"]),
                "effective_rank": dino_erank,
                "koleo_entropy": dino_koleo,
                "pairwise_cos_dist": dino_cos,
                "clip_effective_rank": clip_erank,
                "clip_koleo_entropy": clip_koleo,
                "revisit_rate": rev_rate,
                "archive_size": int(self._dino_archive.n),
                "winner_eot_margin_mean": float(winner_margins.mean().item()),
                "winner_eot_margin_max": float(winner_margins.max().item()),
                "winner_positive_margin_frac": winner_pos_frac,
                "num_niches": self.archive.num_niches,
                "total_niche_elites": self.archive.total_niche_elites,
                "frontier_size": len(self.archive.frontier_pool),
                "new_concepts_this_gen": new_concepts_this_gen,
                "branched_parents_injected": branched_count,
                "bursts_triggered_total": len(self.burst_events),
                "burst_triggered_this_gen": 1 if burst_triggered_concept is not None else 0,
                "burst_triggered_concept": burst_triggered_concept or "",
                "pop_burst_descendant_frac": float(pop_burst_descendants / max(1, len(self.population))),
                "cascade_events_this_gen": cascade_events_this_gen,
                "cross_concept_edges_total": len(self.lineage.cross_concept_edges),
            }
            for k, v in obs_stats.items():
                record[k] = float(v)

            self.logger.log_generation(record)
            last_record = record

            # Periodic visual grid
            should_grid = (
                gen == 0
                or gen == num_gens - 1
                or (grid_interval > 0 and gen % grid_interval == 0)
            )
            if should_grid:
                grid_path = self.logger.grids_dir / f"gen_{gen:04d}.png"
                winner_imgs = images[winner_idx]
                winner_meta = [
                    {
                        "bald": float(details.eot_margin[i].item()),
                        "epistemic": float(details.raw_bald[i].item()),
                        "num_nodes": len(self.population[i].nodes),
                        "num_conns": len(self.population[i].enabled_connections()),
                    }
                    for i in winner_idx
                ]
                save_generation_grid(
                    winner_images=winner_imgs,
                    winner_meta=winner_meta,
                    sample_images=None,
                    save_path=grid_path,
                    generation=gen,
                )

            # Periodic checkpointing
            should_ckpt = gen == num_gens - 1 or (ckpt_interval > 0 and (gen + 1) % ckpt_interval == 0)
            if should_ckpt:
                self.logger.save_checkpoint(
                    gen,
                    {
                        "generation": gen,
                        "config": self._config_dict,
                        "population": next_population if next_population is not None else self.population,
                        "is_reproduced": next_population is not None,
                        "last_scores": score_t.tolist(),
                        "last_winner_idx": list(winner_idx),
                        "tracker": self.tracker.state_dict(),
                        "speciator": self.speciator.state_dict(),
                        "observer": self.observer.state_dict(),
                        "archive": self.archive.state_dict(),
                        "archive_dino_embeddings": self._dino_archive.archive_tensor().clone(),
                        "archive_clip_embeddings": self._clip_archive.archive_tensor().clone(),
                        "archive_gens": self._dino_archive.gens_list(),
                        "all_winner_margins": list(self._all_winner_margins),
                        "all_winner_u_eot": list(self._all_winner_u_eot),
                        "all_winner_u_var": list(self._all_winner_u_var),
                        "burst_events": [e.to_dict() for e in self.burst_events],
                        "lineage": self.lineage.state_dict(),
                        "total_outer_evals": self.total_outer_evals,
                        "total_burst_evals": self.total_burst_evals,
                        "rng_state": self.rng.getstate(),
                        "torch_gen_state": self.torch_gen.get_state(),
                    },
                )

            if verbose and (gen == 0 or gen == num_gens - 1 or (gen + 1) % max(1, grid_interval) == 0):
                b_str = f" branch={branched_labels}" if branched_labels else ""
                print(
                    f"[Casc Gen {gen:4d}/{num_gens - 1}] "
                    f"evals={self.total_evals} (bursts={len(self.burst_events)}) | "
                    f"BALD={record['bald_mean']:.3f} margin={record['winner_eot_margin_mean']:+.4f} "
                    f"(max={record['winner_eot_margin_max']:+.4f}) | "
                    f"niches={record['num_niches']} cascEdges={record['cross_concept_edges_total']} "
                    f"burstDesc={record['pop_burst_descendant_frac']*100:.0f}% | "
                    f"DINO_eRank={dino_erank:.1f} CLIP_eRank={clip_erank:.1f} rev={rev_rate:.2f} | "
                    f"N={record['mean_nodes']:.1f} E={record['mean_conns']:.1f} | "
                    f"{record['gen_time_ms']:.0f}ms{b_str}",
                    flush=True,
                )

            if next_population is not None:
                self.population = next_population

        # Final summary dashboard
        all_metrics = self.logger.load_metrics()
        if all_metrics:
            save_summary_dashboard(all_metrics, self.logger.plots_dir / "summary.png")

        # Showcase grid
        top_elites = self.archive.get_top_diverse_elites(max_items=max_items)
        showcase_path: Path | None = None
        if render_showcase:
            showcase_path = render_branching_showcase(
                entries=top_elites,
                renderer=self.renderer,
                save_path=self.output_dir / f"cascading_showcase_{tile_size}.png",
                tile_size=tile_size,
                title=f"Phase 12C: Closed-Loop Cascading Exaptation Showcase ({tile_size}×{tile_size})",
            )

        # Aggregate cascade lineage analysis
        burst_concepts_ordered = [ev.target_concept for ev in self.burst_events]
        cascade_analysis = self.lineage.analyze_archive_cascades(
            archive=self.archive,
            burst_concepts=burst_concepts_ordered,
        )

        margins_arr = np.asarray(self._all_winner_margins, dtype=np.float64)
        u_eot_arr = np.asarray(self._all_winner_u_eot, dtype=np.float64)
        u_var_arr = np.asarray(self._all_winner_u_var, dtype=np.float64)
        late_revisits = [
            float(m["revisit_rate"])
            for m in all_metrics
            if int(m["gen"]) >= self.cfg.diagnostics.revisit_min_gen_gap
        ]

        showcase_meta: list[dict[str, Any]] = []
        for entry in top_elites:
            d = entry.to_meta_dict()
            gid = int(entry.genome.genome_id)
            tags = sorted(self.lineage.get_burst_tags(gid))
            d["is_burst_refined"] = self.lineage.is_burst_refined(gid)
            d["cascade_source_concept"] = self.lineage.get_cascade_source_concept(gid)
            d["ancestry_burst_tags"] = tags
            d["cross_concept_sources"] = [t for t in tags if t != entry.concept_label]
            showcase_meta.append(d)

        summary: dict[str, Any] = {
            "output_dir": str(self.output_dir),
            "outer_generations": num_gens,
            "pop_size": self.cfg.evolution.pop_size,
            "num_parents": self.cfg.selection.num_parents,
            "render_size": self.cfg.cppn.render_size,
            "color_mode": self.cfg.cppn.color_mode,
            "seed": self.cfg.evolution.seed,
            "lambda_epi": self.lambda_epi,
            "lambda_prag": self.lambda_prag,
            "use_eot": self.use_eot,
            "tau": self.tau,
            "gamma_amb": self.gamma_amb,
            "cascading_config": self.casc_cfg.to_dict(),
            "eval_budget": {
                "outer_evals": int(self.total_outer_evals),
                "burst_evals": int(self.total_burst_evals),
                "total_evals": int(self.total_evals),
                "num_bursts_triggered": len(self.burst_events),
            },
            "total_wall_time_s": float(time.perf_counter() - t_run_start),
            "winner_stats": {
                "total_winners": int(margins_arr.size),
                "mean_eot_margin": float(margins_arr.mean()) if margins_arr.size else 0.0,
                "median_eot_margin": float(np.median(margins_arr)) if margins_arr.size else 0.0,
                "max_eot_margin": float(margins_arr.max()) if margins_arr.size else 0.0,
                "positive_margin_frac": float((margins_arr > 0.0).mean()) if margins_arr.size else 0.0,
                "mean_u_eot": float(u_eot_arr.mean()) if u_eot_arr.size else 0.0,
                "mean_u_var": float(u_var_arr.mean()) if u_var_arr.size else 0.0,
            },
            "diversity_stats": {
                "final_dino_erank": float(last_record.get("effective_rank", 0.0)),
                "final_dino_koleo": float(last_record.get("koleo_entropy", 0.0)),
                "final_clip_erank": float(last_record.get("clip_effective_rank", 0.0)),
                "final_clip_koleo": float(last_record.get("clip_koleo_entropy", 0.0)),
                "mean_late_revisit_rate": (
                    float(np.mean(late_revisits)) if late_revisits else 0.0
                ),
            },
            "complexity_stats": {
                "final_mean_nodes": float(last_record.get("mean_nodes", 0.0)),
                "final_max_nodes": int(last_record.get("max_nodes", 0)),
                "final_mean_conns": float(last_record.get("mean_conns", 0.0)),
                "final_max_conns": int(last_record.get("max_conns", 0)),
                "final_mean_depth": float(last_record.get("mean_depth", 0.0)),
                "final_active_species": int(last_record.get("active_species", 0)),
            },
            "burst_events": [ev.to_dict() for ev in self.burst_events],
            "cascade_analysis": cascade_analysis,
            "archive_summary": self.archive.summary(),
            "showcase_elites": showcase_meta,
            "showcase_path": str(showcase_path) if showcase_path is not None else None,
            "final_metrics": last_record,
        }

        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

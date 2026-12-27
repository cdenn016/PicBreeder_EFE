"""Phase 10: Multi-Niche Picbreeder Branching Archive & Branching Evolution Runner.

Implements:
1. ``MultiNicheBranchingArchive``:
   - Maintains per-concept elite niches keyed by top-matching concrete concept
     when ``eot_margin > margin_threshold`` (keeping top-K elites per concept).
   - Maintains an open-ended epistemic frontier pool for high-BALD stepping-stone
     genomes before they cross the positive-margin threshold.
   - Supports **Picbreeder-style branching**: periodically sampling stepping-stone
     elites from *under-explored* niches (lowest branch count first) to inject
     into the breeding pool so multiple independent recognizable lineages
     co-evolve without one motif crowding out the population.

2. ``BranchingEvolutionRunner``:
   - Orchestrates CPPN-NEAT + ``MultiBackboneEncoder`` (DINOv2 + CLIP with
     ``cpu_bf16=True``, ``jitter_views=1``) + ``EoTSemanticEfeObserver`` +
     ``MultiNicheBranchingArchive`` with checkpointing and ``--resume`` support.

3. ``render_branching_showcase``:
   - Renders a crisp high-resolution (``512x512`` per tile) Discovered-Concept
     Showcase Grid displaying top diverse niche elites with concept label,
     EoT margin, generation, and node/edge count.
"""

from __future__ import annotations

import json
import math
import random
import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Collection, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from efe_picbreeder.config import (
    ExperimentConfig,
    resolve_device,
    seed_everything,
)
from efe_picbreeder.cppn import (
    CPPNRenderer,
    Genome,
    InnovationTracker,
    Speciator,
    boltzmann_select,
    create_initial_genome,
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
from efe_picbreeder.engine.exaptation import MultiConceptDetailScorer
from efe_picbreeder.engine.runner import make_trivial_stimuli
from efe_picbreeder.observer.base import ObserverScores
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticBatchDetails,
    EoTSemanticEfeObserver,
    zscore_1d,
)


def genotype_signature(genome: Genome, ndigits: int = 6) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Hashable genotype signature that ignores ``genome_id``, lineage and innovation numbers.

    Built from the enabled connection genes ``(in_id, out_id, round(weight))`` and the node genes
    ``(id, activation_id, round(bias))``, each sorted. Two elitism clones with fresh ids map to the
    same signature; a disabled connection does not affect the phenotype and is left out.
    """
    conns = tuple(
        sorted(
            (int(c.in_id), int(c.out_id), round(float(c.weight), ndigits))
            for c in genome.connections.values()
            if c.enabled
        )
    )
    nodes = tuple(
        sorted(
            (int(n.id), int(n.activation_id), round(float(n.bias), ndigits))
            for n in genome.nodes.values()
        )
    )
    return conns, nodes


@dataclass
class NicheEntry:
    """An archived stepping-stone or concept-niche elite genome."""

    genome: Genome
    concept_label: str
    eot_margin: float
    u_eot: float
    bald_score: float
    generation: int
    source: str = "niche"  # "niche" or "frontier"
    num_nodes: int = 0
    num_conns: int = 0
    branch_uses: int = 0
    dino_embedding: torch.Tensor | None = field(default=None, repr=False)
    clip_embedding: torch.Tensor | None = field(default=None, repr=False)
    u_detail_eot: float | None = None
    frontier_score: float | None = None

    def __post_init__(self) -> None:
        if self.num_nodes <= 0:
            self.num_nodes = len(self.genome.nodes)
        if self.num_conns <= 0:
            self.num_conns = len(self.genome.enabled_connections())

    def signature(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """:func:`genotype_signature` of the archived genome, computed once: an archived genome is never mutated."""
        sig = getattr(self, "_signature", None)
        if sig is None:
            sig = self._signature = genotype_signature(self.genome)
        return sig

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict + tensors for ``weights_only=True`` checkpoints (VA-01)."""
        u_det = getattr(self, "u_detail_eot", None)
        f_score = getattr(self, "frontier_score", None)
        return {
            "genome": self.genome.to_dict(),
            "concept_label": str(self.concept_label),
            "eot_margin": float(self.eot_margin),
            "u_eot": float(self.u_eot),
            "bald_score": float(self.bald_score),
            "generation": int(self.generation),
            "source": str(self.source),
            "num_nodes": int(self.num_nodes),
            "num_conns": int(self.num_conns),
            "branch_uses": int(self.branch_uses),
            "dino_embedding": (
                self.dino_embedding.detach().cpu() if self.dino_embedding is not None else None
            ),
            "clip_embedding": (
                self.clip_embedding.detach().cpu() if self.clip_embedding is not None else None
            ),
            "u_detail_eot": float(u_det) if u_det is not None else None,
            "frontier_score": float(f_score) if f_score is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | "NicheEntry") -> "NicheEntry":
        """Deserialize from a plain dict or legacy ``NicheEntry`` instance."""
        if isinstance(data, cls):
            if not hasattr(data, "u_detail_eot"):
                data.u_detail_eot = None
            if not hasattr(data, "frontier_score"):
                data.frontier_score = None
            return data
        raw_g = data["genome"]
        genome = raw_g if isinstance(raw_g, Genome) else Genome.from_dict(raw_g)
        u_det = data.get("u_detail_eot", None)
        f_score = data.get("frontier_score", None)
        return cls(
            genome=genome,
            concept_label=str(data["concept_label"]),
            eot_margin=float(data["eot_margin"]),
            u_eot=float(data["u_eot"]),
            bald_score=float(data["bald_score"]),
            generation=int(data["generation"]),
            source=str(data.get("source", "niche")),
            num_nodes=int(data.get("num_nodes", 0)),
            num_conns=int(data.get("num_conns", 0)),
            branch_uses=int(data.get("branch_uses", 0)),
            dino_embedding=data.get("dino_embedding", None),
            clip_embedding=data.get("clip_embedding", None),
            u_detail_eot=float(u_det) if u_det is not None else None,
            frontier_score=float(f_score) if f_score is not None else None,
        )

    def to_meta_dict(self) -> dict[str, Any]:
        u_det = getattr(self, "u_detail_eot", None)
        return {
            "genome_id": self.genome.genome_id,
            "parent_ids": list(self.genome.parent_ids),
            "concept_label": self.concept_label,
            "eot_margin": float(self.eot_margin),
            "u_eot": float(self.u_eot),
            "u_detail_eot": float(u_det) if u_det is not None else None,
            "bald_score": float(self.bald_score),
            "generation": int(self.generation),
            "source": self.source,
            "num_nodes": int(self.num_nodes),
            "num_conns": int(self.num_conns),
            "branch_uses": int(self.branch_uses),
        }


class MultiNicheBranchingArchive:
    """Multi-niche concept archive + epistemic frontier pool for Picbreeder branching.

    - Concept niches: keyed by concrete concept label when ``eot_margin > margin_threshold``.
      Each niche keeps up to ``elites_per_niche`` top elites ranked by either
      ``rank_by="eot_margin"`` (legacy default: ``(eot_margin, u_eot)``) or
      ``rank_by="u_detail_eot"`` (anti-silhouette detail-aware ranking
      ``(u_detail_eot, eot_margin, u_eot)``, applied 100% symmetrically to every
      candidate inserted from outer evolution or bursts).
    - Optional phenotypic deduplication (``dedup_cos_threshold``): prevents identical
      outer-elitism clones (which receive fresh ``genome_id``s every generation) from
      filling multiple slots in a niche bucket and evicting distinct elites.
    - Genotypic deduplication (``reject_duplicate_genotypes``, default on): a candidate whose
      :func:`genotype_signature` already occurs in the target niche bucket never takes a new
      slot, so elitism clones cannot fill a bucket even when it has free capacity. It may only
      replace its twin when its primary rank key improves by more than ``5e-4``.
    - Frontier pool: keeps up to ``max_frontier_size`` highest-``bald_score`` stepping-stone
      genomes regardless of margin, preserving open-ended pre-object stepping stones. Elitism clones
      get new ids, so copies of one genotype can fill it; with ``reject_frontier_copies`` a genome
      whose :func:`genotype_signature` the pool already holds is not added, unless it ranks higher, in which case it
      replaces the entry that holds it.
    - Branching: ``sample_branch_parents(k, rng)`` prioritizes under-explored niches
      (fewest historical branch injections) so no single motif crowds out the population.
    """

    def __init__(
        self,
        margin_threshold: float = 0.0,
        elites_per_niche: int = 3,
        max_frontier_size: int = 64,
        rank_by: str = "eot_margin",
        dedup_cos_threshold: float | None = None,
        reject_duplicate_genotypes: bool = True,
        reject_frontier_copies: bool = False,
    ) -> None:
        if rank_by not in ("eot_margin", "u_detail_eot"):
            raise ValueError(
                f"rank_by must be 'eot_margin' or 'u_detail_eot', got {rank_by!r}"
            )
        if dedup_cos_threshold is not None and not (0.0 < float(dedup_cos_threshold) <= 1.0):
            raise ValueError(
                f"dedup_cos_threshold must be in (0, 1] or None, got {dedup_cos_threshold!r}"
            )
        self.margin_threshold = float(margin_threshold)
        self.elites_per_niche = max(1, int(elites_per_niche))
        self.max_frontier_size = max(1, int(max_frontier_size))
        self.rank_by: str = str(rank_by)
        self.dedup_cos_threshold: float | None = (
            float(dedup_cos_threshold) if dedup_cos_threshold is not None else None
        )
        self.reject_duplicate_genotypes: bool = bool(reject_duplicate_genotypes)
        self.reject_frontier_copies: bool = bool(reject_frontier_copies)

        self.niches: dict[str, list[NicheEntry]] = {}
        self.frontier_pool: list[NicheEntry] = []
        self.branch_counts: dict[str, int] = {}
        self.niche_discovery_gen: dict[str, int] = {}
        self.total_insertions: int = 0
        self.total_branches: int = 0

    def _rank_key(
        self,
        eot_margin: float,
        u_eot: float,
        u_detail_eot: float | None,
    ) -> tuple[float, float, float]:
        d_val = float(u_detail_eot) if u_detail_eot is not None else float("-inf")
        if self.rank_by == "u_detail_eot":
            return (d_val, float(eot_margin), float(u_eot))
        return (float(eot_margin), float(u_eot), d_val)

    def _entry_rank_key(self, entry: NicheEntry) -> tuple[float, float, float]:
        return self._rank_key(
            eot_margin=entry.eot_margin,
            u_eot=entry.u_eot,
            u_detail_eot=getattr(entry, "u_detail_eot", None),
        )

    @staticmethod
    def _frontier_rank_key(entry: NicheEntry) -> tuple[float, float]:
        """Stationary frontier ranking key (D2): prefers within-generation z-score / re-scored BALD."""
        f_score = getattr(entry, "frontier_score", None)
        primary = float(f_score) if f_score is not None else float(entry.bald_score)
        return (primary, float(entry.eot_margin))

    @property
    def num_niches(self) -> int:
        return len(self.niches)

    @property
    def total_niche_elites(self) -> int:
        return sum(len(entries) for entries in self.niches.values())

    def insert(
        self,
        genome: Genome,
        concept_label: str,
        eot_margin: float,
        u_eot: float,
        bald_score: float,
        generation: int,
        dino_embedding: torch.Tensor | None = None,
        clip_embedding: torch.Tensor | None = None,
        u_detail_eot: float | None = None,
        frontier_score: float | None = None,
        include_in_frontier: bool = True,
    ) -> dict[str, bool]:
        """Consider a candidate genome for concept-niche and/or epistemic-frontier archiving.

        The frontier pool ranks by ``frontier_score`` (a within-generation BALD z-score), falling back to
        raw ``bald_score`` when it is absent. A caller that has no score on the pool's scale passes
        ``include_in_frontier=False`` so that raw and standardized scores are never mixed in one pool.
        """
        self.total_insertions += 1
        m_val = float(eot_margin)
        u_val = float(u_eot)
        b_val = float(bald_score)
        d_val = float(u_detail_eot) if u_detail_eot is not None else None
        f_val = float(frontier_score) if frontier_score is not None else b_val
        gid = genome.genome_id
        cand_key = self._rank_key(m_val, u_val, d_val)

        clip_unit: torch.Tensor | None = None
        if self.dedup_cos_threshold is not None and clip_embedding is not None:
            clip_unit = F.normalize(
                clip_embedding.detach().float().cpu().reshape(-1),
                p=2,
                dim=-1,
                eps=1e-12,
            )

        # 1. Check niche eligibility BEFORE cloning genome or copying embeddings
        will_add_niche = False
        new_concept = False
        niche_replace_idx: int | None = None
        if m_val > self.margin_threshold:
            bucket = self.niches.get(concept_label)
            if bucket is None:
                will_add_niche = True
                new_concept = True
            elif all(e.genome.genome_id != gid for e in bucket):
                dup_idx: int | None = None
                dup_cos: float = -1.0
                # D8: a genotype twin already in the bucket never gets a second slot. It is treated
                # like a pixel-identical clone: it can only replace its twin, and only on a rank
                # improvement above jitter noise.
                if self.reject_duplicate_genotypes:
                    cand_sig = genotype_signature(genome)
                    for b_idx, existing in enumerate(bucket):
                        if existing.signature() == cand_sig:
                            dup_idx = b_idx
                            dup_cos = 1.0
                            break
                if dup_idx is None and self.dedup_cos_threshold is not None and clip_unit is not None:
                    for b_idx, existing in enumerate(bucket):
                        if existing.clip_embedding is not None:
                            ex_unit = F.normalize(
                                existing.clip_embedding.detach().float().cpu().reshape(-1),
                                p=2,
                                dim=-1,
                                eps=1e-12,
                            )
                            cos_val = float(torch.dot(clip_unit, ex_unit).item())
                            if cos_val >= self.dedup_cos_threshold and cos_val > dup_cos:
                                dup_cos = cos_val
                                dup_idx = b_idx

                if dup_idx is not None:
                    ex_key = self._entry_rank_key(bucket[dup_idx])
                    # For pixel-identical clones (cos >= 0.9995 on unperturbed view 0), require a
                    # small improvement above 1px jitter noise so elitism clones do not churn slots.
                    if dup_cos >= 0.9995:
                        better = cand_key[0] > ex_key[0] + 5e-4
                    else:
                        better = cand_key > ex_key
                    if better:
                        will_add_niche = True
                        niche_replace_idx = dup_idx
                elif len(bucket) < self.elites_per_niche or cand_key > self._entry_rank_key(
                    bucket[-1]
                ):
                    will_add_niche = True

        # 2. Check frontier eligibility BEFORE cloning genome or copying embeddings
        # D2: Compare on stationary frontier_score (e.g. within-gen BALD z-score) instead
        # of raw decaying insertion-time BALD so the frontier pool does not freeze after ~gen 12.
        will_add_frontier = False
        twin_idx: int | None = None  # entry of the same genotype, replaced by a better copy
        if include_in_frontier and all(e.genome.genome_id != gid for e in self.frontier_pool):
            if len(self.frontier_pool) < self.max_frontier_size or (f_val, m_val) > self._frontier_rank_key(
                self.frontier_pool[-1]
            ):
                will_add_frontier = True
                if self.reject_frontier_copies:
                    sig = genotype_signature(genome)
                    twin_idx = next((i for i, e in enumerate(self.frontier_pool) if e.signature() == sig), None)
                    will_add_frontier = twin_idx is None or (f_val, m_val) > self._frontier_rank_key(self.frontier_pool[twin_idx])

        if not will_add_niche and not will_add_frontier:
            return {
                "niche_added": False,
                "new_concept": False,
                "frontier_added": False,
            }

        dino_cpu = (
            dino_embedding.detach().float().cpu().clone()
            if dino_embedding is not None
            else None
        )
        clip_cpu = (
            clip_embedding.detach().float().cpu().clone()
            if clip_embedding is not None
            else None
        )

        niche_added = False
        if will_add_niche:
            if new_concept:
                self.niches[concept_label] = []
                self.branch_counts.setdefault(concept_label, 0)
                self.niche_discovery_gen[concept_label] = int(generation)
            bucket = self.niches[concept_label]
            entry = NicheEntry(
                genome=genome.clone(),
                concept_label=str(concept_label),
                eot_margin=m_val,
                u_eot=u_val,
                bald_score=b_val,
                generation=int(generation),
                source="niche",
                dino_embedding=dino_cpu,
                clip_embedding=clip_cpu,
                u_detail_eot=d_val,
            )
            if niche_replace_idx is not None:
                bucket[niche_replace_idx] = entry
            elif len(bucket) < self.elites_per_niche:
                bucket.append(entry)
            else:
                bucket[-1] = entry
            bucket.sort(key=self._entry_rank_key, reverse=True)
            niche_added = True

        frontier_added = False
        if will_add_frontier:
            f_entry = NicheEntry(
                genome=genome.clone(),
                concept_label=str(concept_label),
                eot_margin=m_val,
                u_eot=u_val,
                bald_score=b_val,
                generation=int(generation),
                source="frontier",
                dino_embedding=dino_cpu,
                clip_embedding=clip_cpu,
                u_detail_eot=d_val,
                frontier_score=f_val,
            )
            if twin_idx is not None:
                self.frontier_pool[twin_idx] = f_entry
            elif len(self.frontier_pool) < self.max_frontier_size:
                self.frontier_pool.append(f_entry)
            else:
                self.frontier_pool[-1] = f_entry
            self.frontier_pool.sort(key=self._frontier_rank_key, reverse=True)
            frontier_added = True

        return {
            "niche_added": niche_added,
            "new_concept": new_concept,
            "frontier_added": frontier_added,
        }

    def sample_branch_parents(
        self,
        k: int,
        rng: random.Random,
        prefer_underexplored: bool = True,
    ) -> list[NicheEntry]:
        """Sample up to ``k`` stepping-stone parents for Picbreeder-style branching.

        Prioritizes under-explored concept niches (lowest ``branch_counts`` first,
        random tie-break) so newly discovered motifs receive breeding slots without
        being crowded out by dominant niches. Falls back to the epistemic frontier
        pool when fewer than ``k`` concept niches exist.
        """
        if k <= 0:
            return []

        selected: list[NicheEntry] = []
        used_genome_ids: set[int] = set()

        if self.niches:
            concepts = list(self.niches.keys())
            if prefer_underexplored:
                # Sort by (branch_count, random tie-breaker)
                concepts.sort(key=lambda c: (self.branch_counts.get(c, 0), rng.random()))
            else:
                rng.shuffle(concepts)

            for concept in concepts:
                if len(selected) >= k:
                    break
                bucket = self.niches[concept]
                if not bucket:
                    continue
                # Pick elite from niche (prefer top elite 70% of the time, else random niche member)
                if len(bucket) == 1 or rng.random() < 0.7:
                    chosen = bucket[0]
                else:
                    chosen = rng.choice(bucket)
                if chosen.genome.genome_id in used_genome_ids:
                    continue
                chosen.branch_uses += 1
                self.branch_counts[concept] = self.branch_counts.get(concept, 0) + 1
                self.total_branches += 1
                used_genome_ids.add(chosen.genome.genome_id)
                selected.append(chosen)

        # Fill remaining slots from epistemic frontier pool (least-branched first)
        if len(selected) < k and self.frontier_pool:
            frontier_candidates = [
                e for e in self.frontier_pool if e.genome.genome_id not in used_genome_ids
            ]
            if prefer_underexplored:
                frontier_candidates.sort(key=lambda e: (e.branch_uses, -e.eot_margin, rng.random()))
            else:
                rng.shuffle(frontier_candidates)
            for cand in frontier_candidates[: k - len(selected)]:
                cand.branch_uses += 1
                self.total_branches += 1
                used_genome_ids.add(cand.genome.genome_id)
                selected.append(cand)

        return selected

    def get_top_diverse_elites(self, max_items: int = 16) -> list[NicheEntry]:
        """Return #1 elite per discovered concept niche (sorted by archive rank metric),
        supplemented by runner-up niche elites and frontier elites if fewer than ``max_items`` niches exist.
        """
        results: list[NicheEntry] = []
        seen_ids: set[int] = set()

        # Best single elite per distinct concept niche
        niche_bests = [bucket[0] for bucket in self.niches.values() if bucket]
        niche_bests.sort(key=self._entry_rank_key, reverse=True)
        for entry in niche_bests:
            if len(results) >= max_items:
                break
            if entry.genome.genome_id not in seen_ids:
                results.append(entry)
                seen_ids.add(entry.genome.genome_id)

        # If fewer than max_items niches, add runner-up niche elites (diverse across concepts)
        if len(results) < max_items:
            runner_ups: list[NicheEntry] = []
            for bucket in self.niches.values():
                runner_ups.extend(bucket[1:])
            runner_ups.sort(key=self._entry_rank_key, reverse=True)
            for entry in runner_ups:
                if len(results) >= max_items:
                    break
                if entry.genome.genome_id not in seen_ids:
                    results.append(entry)
                    seen_ids.add(entry.genome.genome_id)

        # Finally supplement from epistemic frontier pool sorted by archive rank metric
        if len(results) < max_items:
            frontier_sorted = sorted(
                self.frontier_pool, key=self._entry_rank_key, reverse=True
            )
            for entry in frontier_sorted:
                if len(results) >= max_items:
                    break
                if entry.genome.genome_id not in seen_ids:
                    results.append(entry)
                    seen_ids.add(entry.genome.genome_id)

        return results

    def summary(self) -> dict[str, Any]:
        niche_summary = {}
        ordered_items = sorted(
            self.niches.items(),
            key=lambda kv: (
                tuple(-x for x in self._entry_rank_key(kv[1][0]))
                if kv[1]
                else (float("inf"), float("inf"), float("inf")),
                kv[0],
            ),
        )
        for concept, bucket in ordered_items:
            if not bucket:
                continue
            top = bucket[0]
            top_u_det = getattr(top, "u_detail_eot", None)
            niche_summary[concept] = {
                "count": len(bucket),
                "top_eot_margin": float(top.eot_margin),
                "top_u_eot": float(top.u_eot),
                "top_u_detail_eot": float(top_u_det) if top_u_det is not None else None,
                "top_gen": int(top.generation),
                "discovery_gen": int(self.niche_discovery_gen.get(concept, top.generation)),
                "branch_count": int(self.branch_counts.get(concept, 0)),
                "top_nodes": int(top.num_nodes),
                "top_conns": int(top.num_conns),
            }
        return {
            "margin_threshold": self.margin_threshold,
            "rank_by": self.rank_by,
            "dedup_cos_threshold": self.dedup_cos_threshold,
            "num_niches": self.num_niches,
            "total_niche_elites": self.total_niche_elites,
            "frontier_size": len(self.frontier_pool),
            "total_insertions": self.total_insertions,
            "total_branches": self.total_branches,
            "discovered_concepts": list(niche_summary.keys()),
            "niches": niche_summary,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "margin_threshold": self.margin_threshold,
            "elites_per_niche": self.elites_per_niche,
            "max_frontier_size": self.max_frontier_size,
            "rank_by": self.rank_by,
            "dedup_cos_threshold": self.dedup_cos_threshold,
            "reject_duplicate_genotypes": self.reject_duplicate_genotypes,
            "reject_frontier_copies": self.reject_frontier_copies,
            "niches": {
                concept: [e.to_dict() for e in bucket]
                for concept, bucket in self.niches.items()
            },
            "frontier_pool": [e.to_dict() for e in self.frontier_pool],
            "branch_counts": dict(self.branch_counts),
            "niche_discovery_gen": dict(self.niche_discovery_gen),
            "total_insertions": self.total_insertions,
            "total_branches": self.total_branches,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.margin_threshold = float(state["margin_threshold"])
        self.elites_per_niche = int(state["elites_per_niche"])
        self.max_frontier_size = int(state["max_frontier_size"])
        self.rank_by = str(state.get("rank_by", "eot_margin"))
        dedup_raw = state.get("dedup_cos_threshold", None)
        self.dedup_cos_threshold = float(dedup_raw) if dedup_raw is not None else None
        # Checkpoints written before genotype dedup existed were built without it; resume them
        # under the same admission rule rather than switching rules mid-run.
        self.reject_duplicate_genotypes = bool(state.get("reject_duplicate_genotypes", False))
        self.reject_frontier_copies = bool(state.get("reject_frontier_copies", False))
        self.niches = {
            str(concept): [NicheEntry.from_dict(entry) for entry in bucket]
            for concept, bucket in state["niches"].items()
        }
        self.frontier_pool = [NicheEntry.from_dict(entry) for entry in state["frontier_pool"]]
        self.branch_counts = dict(state["branch_counts"])
        self.niche_discovery_gen = dict(state["niche_discovery_gen"])
        self.total_insertions = int(state["total_insertions"])
        self.total_branches = int(state["total_branches"])


@torch.no_grad()
def render_branching_showcase(
    entries: Sequence[NicheEntry],
    renderer: CPPNRenderer,
    save_path: str | Path,
    tile_size: int = 512,
    title: str = "Phase 10: EoT-Hardened Semantic EFE — Multi-Niche Discovered Concepts (512×512)",
) -> Path:
    """Render a crisp high-resolution showcase grid of top diverse niche elites.

    Each tile is rendered directly from its CPPN genome at ``tile_size x tile_size``
    (default ``512x512``) and annotated with concept label, EoT margin, generation,
    and CPPN node/edge count.
    """
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = list(entries)
    if not items:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
        ax.text(0.5, 0.5, "No archived elites available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        return out_path

    n = len(items)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)

    # Render each genome at full tile_size x tile_size reusing renderer's grid cache
    rendered_imgs: list[np.ndarray] = []
    for entry in items:
        img = renderer.render_batch([entry.genome], render_size=tile_size)[0]  # (3, H, W)
        img_np = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        rendered_imgs.append(img_np)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.4, nrows * 3.85 + 0.7),
        dpi=160,
        facecolor="#0f1117",
    )
    if nrows == 1 and ncols == 1:
        axes_flat = [axes]
    else:
        axes_flat = list(np.asarray(axes).ravel())

    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#0f1117")
        if idx < n:
            entry = items[idx]
            ax.imshow(rendered_imgs[idx], interpolation="bilinear")
            tag = "NICHE" if entry.source == "niche" else "FRONTIER"
            sign = "+" if entry.eot_margin >= 0 else ""
            ax.set_title(
                f"{entry.concept_label}  ({sign}{entry.eot_margin:.3f})\n"
                f"g{entry.generation} · {entry.num_nodes}N/{entry.num_conns}E · {tag}",
                fontsize=9.5,
                color="#e6edf3",
                pad=6,
                fontweight="bold" if entry.eot_margin > 0 else "normal",
            )
            for spine in ax.spines.values():
                spine.set_edgecolor("#2ea043" if entry.eot_margin > 0 else "#484f58")
                spine.set_linewidth(1.8 if entry.eot_margin > 0 else 1.0)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    fig.suptitle(title, fontsize=13, color="#f0f6fc", fontweight="bold", y=0.992)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    fig.savefig(out_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


class BranchingEvolutionRunner:
    """End-to-end Phase 10 EoT-Hardened Semantic EFE + Multi-Niche Branching Runner."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        output_dir: str | Path,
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
        detail_scorer: MultiConceptDetailScorer | None = None,
        archive_rank_by: str | None = None,
        archive_dedup_cos_threshold: float | None = None,
        resume: bool = False,
        config_fingerprint: str | None = None,
        bar_elite_copies: bool = False,
        resume_fingerprints: Collection[str] = (),
    ) -> None:
        self.cfg = cfg
        self.config_fingerprint: str | None = config_fingerprint
        self.bar_elite_copies = bool(bar_elite_copies)
        self.elite_copies_barred_total: int = 0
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

        # Build encoder (default: MultiBackboneEncoder with DINOv2-S/14 + CLIP-B/32)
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

        # Build EoT-Hardened Semantic EFE Observer
        if observer is not None:
            self.observer = observer
        else:
            dino_dim = int(getattr(self.encoder, "dino_dim", 384))
            clip_name = getattr(self.encoder, "clip_model_name", "openai/clip-vit-base-patch32")
            self.observer = EoTSemanticEfeObserver.from_clip_model(
                clip_model_name=clip_name,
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

        self.detail_scorer: MultiConceptDetailScorer | None = detail_scorer
        resolved_rank_by = (
            str(archive_rank_by)
            if archive_rank_by is not None
            else ("u_detail_eot" if self.detail_scorer is not None else "eot_margin")
        )
        if resolved_rank_by == "u_detail_eot" and self.detail_scorer is None:
            clip_name = str(getattr(self.encoder, "clip_model_name", "openai/clip-vit-base-patch32"))
            self.detail_scorer = MultiConceptDetailScorer.from_clip_cache(
                concept_labels=self.observer.concept_labels,
                model_name=clip_name,
                device=self.device,
                gamma_amb=self.gamma_amb,
            )

        self._resolved_rank_by: str = resolved_rank_by
        self.archive = MultiNicheBranchingArchive(
            margin_threshold=resolved_margin,
            elites_per_niche=resolved_elites,
            max_frontier_size=resolved_frontier,
            rank_by=resolved_rank_by,
            dedup_cos_threshold=archive_dedup_cos_threshold,
            reject_frontier_copies=cfg.branching.reject_frontier_copies,
        )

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
        self._start_gen: int = 0
        self._pending_reproduce: dict[str, Any] | None = None
        self.population: list[Genome] = []

        # Check for existing checkpoint BEFORE preseed / Gen-0 init / overwriting config.json
        # C4: If config_fingerprint is provided and the checkpoint's stored fingerprint does
        # not match, refuse to resume from the stale checkpoint and start fresh instead.
        # ``resume_fingerprints`` are further fingerprints of the same evolution.
        ckpt_path = (
            self._latest_checkpoint_path(self.output_dir / "checkpoints")
            if resume
            else None
        )
        if ckpt_path is not None and self.config_fingerprint is not None:
            from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

            try:
                _probe_state = safe_load_checkpoint(ckpt_path)
                _ckpt_fp = _probe_state.get("config_fingerprint")
                if _ckpt_fp != self.config_fingerprint and _ckpt_fp not in resume_fingerprints:
                    ckpt_path = None
            except Exception:
                ckpt_path = None
        config_json_path = self.output_dir / "config.json"
        write_cfg = (
            None if (ckpt_path is not None and config_json_path.exists()) else cfg.to_dict()
        )
        self.logger = RunLogger(self.output_dir, config_dict=write_cfg)

        if ckpt_path is not None:
            self._try_resume(ckpt_path)
        else:
            # A fresh start must not inherit rows or checkpoints from an earlier run in this directory:
            # RunLogger appends, and a later resume would pick up a stale higher-generation checkpoint.
            self._truncate_metrics_from(0)
            for stale in sorted((self.output_dir / "checkpoints").glob("gen_*.pt")):
                stale.unlink()
            # Pre-seed internal DINOv2 RFF-BLR on trivial stimuli (fresh runs only; skip CLIP)
            if cfg.observer.preseed_trivial:
                trivial_imgs = make_trivial_stimuli(
                    render_size=cfg.cppn.render_size,
                    device=self.device,
                    seed=cfg.evolution.seed,
                )
                trivial_batch = self._encode_dinov2_for_preseed(trivial_imgs)
                self.observer.preseed(trivial_batch)

            self.population = [
                create_initial_genome(cfg.cppn, self.tracker, self.rng)
                for _ in range(cfg.evolution.pop_size)
            ]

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

    def _encode_dinov2_for_preseed(self, images: torch.Tensor) -> EncodedBatch:
        """Encode trivial stimuli via ``encoder.dinov2`` only when available (skipping CLIP)."""
        dino_sub = getattr(self.encoder, "dinov2", None)
        if isinstance(dino_sub, BaseEncoder):
            return self._encode_with_encoder(dino_sub, images)
        return self._encode_images(images)

    def _bar_copies(self, details: EoTSemanticBatchDetails) -> EoTSemanticBatchDetails:
        r"""Take NEAT's unmutated elite copies out of the candidate set before parents are drawn.

        With $K$ the candidates that are not copies, the composite score is standardized again over $K$,

        $$ s_i = \lambda_{\mathrm{epi}} z_K(I_i) + \lambda_{\mathrm{prag}} z_K(u_i) \quad (i \in K), \qquad
        s_i = -\infty \quad (i \notin K), $$

        so that a copy can neither be drawn by :func:`boltzmann_select` nor shift the scale of the others.
        :class:`~efe_picbreeder.observer.clone_bar.CloneBarredObserver` does the same for ``EvolutionRunner``;
        this runner does not call ``observer.score`` and cannot use the wrapper.
        """
        is_copy = [bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in self.population]
        if not any(is_copy):
            return details
        keep = torch.tensor([i for i, c in enumerate(is_copy) if not c], dtype=torch.long)  # (|K|,)
        if keep.numel() == 0:
            raise ValueError("every candidate is an elite copy; nothing is left to score.")
        self.elite_copies_barred_total += int(sum(is_copy))
        kept = torch.zeros(keep.numel(), dtype=torch.float32)
        if self.lambda_epi != 0.0:
            kept = kept + self.lambda_epi * zscore_1d(details.raw_bald[keep]).to(kept)
        if self.lambda_prag != 0.0:
            kept = kept + self.lambda_prag * zscore_1d(details.u_eot[keep]).to(kept)
        old = details.scores
        score = torch.full_like(old.score, float("-inf"))  # (B,)
        score[keep.to(score.device)] = kept.to(score)
        details.scores = ObserverScores(score=score, epistemic=old.epistemic, aleatoric=old.aleatoric)
        return details

    def _encode_and_score_population(
        self, images: torch.Tensor
    ) -> tuple[EncodedBatch | None, EoTSemanticBatchDetails, float, float, bool]:
        """Encode and score the population, without its elite copies if ``bar_elite_copies`` is set."""
        encoded, details, encode_ms, score_ms, deferred_dino = self._encode_and_score_all(images)
        if self.bar_elite_copies:
            details = self._bar_copies(details)
        return encoded, details, encode_ms, score_ms, deferred_dino

    def _encode_and_score_all(
        self, images: torch.Tensor
    ) -> tuple[EncodedBatch | None, EoTSemanticBatchDetails, float, float, bool]:
        """Encode population images and score with ``EoTSemanticEfeObserver``.

        Applies two zero-overhead fast paths when ``self.encoder`` exposes separate
        ``dinov2`` and ``clip`` sub-encoders:
          - ``use_eot=False``: encodes CLIP on the single unperturbed view only.
          - ``lambda_epi == 0.0``: skips encoding all ``B*(1+V)`` images through
            DINOv2 during selection; callers lazily encode only the ``M`` winners.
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

    @staticmethod
    def _parse_checkpoint_gen(path: Path) -> int:
        stem = path.stem  # e.g., "gen_0049" or "gen_10000"
        suffix = stem.split("_", 1)[1] if "_" in stem else stem
        return int(suffix)

    def _latest_checkpoint_path(self, ckpt_dir: Path | None = None) -> Path | None:
        directory = ckpt_dir if ckpt_dir is not None else self.logger.checkpoints_dir
        if not directory.exists():
            return None
        parsed: list[tuple[int, Path]] = []
        for path in directory.glob("gen_*.pt"):
            try:
                parsed.append((self._parse_checkpoint_gen(path), path))
            except ValueError:
                continue
        if not parsed:
            return None
        parsed.sort(key=lambda pair: pair[0])
        return parsed[-1][1]

    def _truncate_metrics_from(self, start_gen: int) -> None:
        if hasattr(self.logger, "truncate_from_gen"):
            self.logger.truncate_from_gen(start_gen)
            return
        if not self.logger.metrics_path.exists():
            return
        kept: list[str] = []
        with self.logger.metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                if int(rec.get("gen", -1)) < start_gen:
                    kept.append(stripped)
        with self.logger.metrics_path.open("w", encoding="utf-8") as f:
            for line in kept:
                f.write(line + "\n")

    def _try_resume(self, ckpt_path: Path | None = None) -> None:
        from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

        path = ckpt_path if ckpt_path is not None else self._latest_checkpoint_path()
        if path is None:
            return
        state = safe_load_checkpoint(path)
        saved_gen = int(state["generation"])
        self._start_gen = saved_gen + 1
        self.population = state["population"]
        self.tracker.load_state_dict(state["tracker"])
        if "speciator" in state:
            self.speciator.load_state_dict(state["speciator"])
        self.observer.load_state_dict(state["observer"])
        self.lambda_epi = float(self.observer.lambda_epi)
        self.lambda_prag = float(self.observer.lambda_prag)
        self.use_eot = bool(self.observer.use_eot)
        self.tau = float(self.observer.tau)
        self.gamma_amb = float(self.observer.gamma_amb)
        for i in state.get("elite_copy_indices", []):
            setattr(self.population[int(i)], ELITISM_CLONE_FLAG, True)
        self.elite_copies_barred_total = int(state.get("elite_copies_barred_total", 0))
        if self.bar_elite_copies and "elite_copy_indices" not in state:
            warnings.warn(
                f"{path} does not say which genomes are elite copies: the first generation after it is scored with them, "
                "and the number of barred copies counts from here.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.archive.load_state_dict(state["archive"])
        if self.archive.rank_by != self._resolved_rank_by:
            raise ValueError(
                f"Checkpoint {path} ranks its archive by {self.archive.rank_by!r}, but this runner "
                f"resolved {self._resolved_rank_by!r}; pass archive_rank_by (and detail_scorer) consistent "
                "with the checkpoint, or start fresh."
            )
        saved_gens = state.get("archive_gens", [])
        if state.get("archive_dino_embeddings") is not None:
            dino_t = state["archive_dino_embeddings"]
            self._dino_archive.load_from_tensor(
                dino_t,
                gens=saved_gens if len(saved_gens) == int(dino_t.shape[0]) else None,
            )
        if state.get("archive_clip_embeddings") is not None:
            clip_t = state["archive_clip_embeddings"]
            self._clip_archive.load_from_tensor(
                clip_t,
                gens=saved_gens if len(saved_gens) == int(clip_t.shape[0]) else None,
            )
        self._all_winner_margins = list(state.get("all_winner_margins", []))
        self._all_winner_u_eot = list(state.get("all_winner_u_eot", []))
        self._all_winner_u_var = list(state.get("all_winner_u_var", []))
        if "rng_state" in state:
            self.rng.setstate(state["rng_state"])
        if "torch_gen_state" in state:
            self.torch_gen.set_state(
                state["torch_gen_state"].to(device="cpu", dtype=torch.uint8)
            )
        self._truncate_metrics_from(self._start_gen)

        if "is_reproduced" in state:
            is_reproduced = bool(state["is_reproduced"])
        else:
            saved_cfg_gens = state.get("config", {}).get("evolution", {}).get("generations")
            is_reproduced = not (
                saved_cfg_gens is not None and saved_gen >= int(saved_cfg_gens) - 1
            )

        if not is_reproduced:
            self._pending_reproduce = {
                "gen": saved_gen,
                "scores_list": state.get("last_scores"),
                "winner_idx": state.get("last_winner_idx"),
            }
        else:
            self._pending_reproduce = None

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

        # Explicitly spawn mutated stepping-stone children from under-explored niches
        # so they are guaranteed representation alongside the active breeding pool.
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

        # Also add branched elites into the parent pool for crossover with current winners,
        # without hijacking current-gen elitism slots or forcing tie=True score collisions.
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
        return next_pop, len(branch_entries), branched_labels

    def run(
        self,
        verbose: bool = True,
        render_showcase: bool = True,
        showcase_tile_size: int | None = None,
        showcase_max_items: int | None = None,
    ) -> dict[str, Any]:
        """Run multi-niche branching EoT Semantic EFE evolution."""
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

        # Guard against zeroing summary.json when resuming an already-completed run
        # C4: Only return cached summary.json if its config_fingerprint matches (when set).
        if self._start_gen >= num_gens:
            summary_path = self.output_dir / "summary.json"
            if summary_path.exists():
                cached_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if (
                    self.config_fingerprint is None
                    or cached_summary.get("config_fingerprint") == self.config_fingerprint
                ):
                    return cached_summary

        # If resuming from an unreproduced final-gen checkpoint, reproduce first so Gen N-1
        # is never double-evaluated or double-updated into RFF-BLR.
        if self._start_gen < num_gens and self._pending_reproduce is not None:
            pending = self._pending_reproduce
            self._pending_reproduce = None
            prev_gen = int(pending["gen"])
            prev_scores = pending.get("scores_list")
            prev_winners = pending.get("winner_idx")
            if prev_scores is None or prev_winners is None:
                prev_imgs = self.renderer.render_batch(self.population)
                _, prev_det, _, _, _ = self._encode_and_score_population(prev_imgs)
                prev_scores_t = prev_det.scores.score.detach().float().cpu()
                prev_sel = boltzmann_select(
                    prev_scores_t, self.cfg.selection, generator=self.torch_gen
                )
                prev_scores = prev_scores_t.tolist()
                prev_winners = prev_sel.parent_indices
            self.population, _, _ = self._reproduce_with_branching(
                gen=prev_gen,
                scores_list=[float(s) for s in prev_scores],
                winner_idx=[int(i) for i in prev_winners],
            )

        t_run_start = time.perf_counter()
        last_record: dict[str, Any] = {}

        for gen in range(self._start_gen, num_gens):
            t_gen0 = time.perf_counter()

            # 1. Render population
            t0 = time.perf_counter()
            images = self.renderer.render_batch(self.population)
            render_ms = (time.perf_counter() - t0) * 1000.0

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

            # 6. Update Multi-Niche Branching Archive (all winners + any positive-margin pop member)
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
            for idx in cand_list:
                f_score_i = float(bald_z_t[idx].item()) if torch.isfinite(bald_z_t[idx]) else float("-inf")
                res = self.archive.insert(
                    genome=self.population[idx],
                    concept_label=details.best_concept_labels[idx],
                    eot_margin=float(details.eot_margin[idx].item()),
                    u_eot=float(details.u_eot[idx].item()),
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

            for idx in winner_idx:
                self._all_winner_margins.append(float(details.eot_margin[idx].item()))
                self._all_winner_u_eot.append(float(details.u_eot[idx].item()))
                self._all_winner_u_var.append(float(details.u_var[idx].item()))

            # 7. Online posterior update on selected winners
            obs_stats = self.observer.update(update_batch, update_indices, generation=gen)
            observer_ms = score_ms + (time.perf_counter() - t_post0) * 1000.0

            # 8. Speciation & telemetry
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

            # 9. Reproduce with periodic Picbreeder-style niche branching
            branched_count = 0
            branched_labels: list[str] = []
            next_population: list[Genome] | None = None
            if gen < num_gens - 1:
                next_population, branched_count, branched_labels = self._reproduce_with_branching(
                    gen=gen,
                    scores_list=score_t.tolist(),
                    winner_idx=winner_idx,
                )

            wall_s = time.perf_counter() - t_run_start
            record: dict[str, Any] = {
                "gen": gen,
                "wall_time_s": wall_s,
                "gen_time_ms": (time.perf_counter() - t_gen0) * 1000.0,
                "render_ms": render_ms,
                "encode_ms": encode_ms,
                "observer_ms": observer_ms,
                "bald_mean": float(details.raw_bald.mean().item()),
                "bald_max": float(details.raw_bald.max().item()),
                "score_mean": float(score_t[torch.isfinite(score_t)].mean().item()),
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

            # Periodic checkpointing (with next_population if advancing)
            should_ckpt = gen == num_gens - 1 or (ckpt_interval > 0 and (gen + 1) % ckpt_interval == 0)
            if should_ckpt:
                saved_population = next_population if next_population is not None else self.population
                self.logger.save_checkpoint(
                    gen,
                    {
                        "generation": gen,
                        "config": self.cfg.to_dict(),
                        "population": saved_population,
                        # Genome.to_dict does not hold the flag of an unmutated elite copy.
                        "elite_copy_indices": [i for i, g in enumerate(saved_population) if getattr(g, ELITISM_CLONE_FLAG, False)],
                        "elite_copies_barred_total": self.elite_copies_barred_total,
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
                        "rng_state": self.rng.getstate(),
                        "torch_gen_state": self.torch_gen.get_state(),
                        "config_fingerprint": self.config_fingerprint,
                    },
                )

            if verbose and (gen == 0 or gen == num_gens - 1 or (gen + 1) % max(1, grid_interval) == 0):
                b_str = f" branch={branched_labels}" if branched_labels else ""
                print(
                    f"[Gen {gen:4d}/{num_gens - 1}] "
                    f"BALD={record['bald_mean']:.3f} uEoT={record.get('u_eot_mean', 0.0):+.4f} "
                    f"uVar={record.get('u_var_mean', 0.0):.2e} | "
                    f"margin={record['winner_eot_margin_mean']:+.4f} (max={record['winner_eot_margin_max']:+.4f}) | "
                    f"niches={record['num_niches']} ({record['total_niche_elites']} elites) | "
                    f"DINO_eRank={dino_erank:.1f} CLIP_eRank={clip_erank:.1f} rev={rev_rate:.2f} | "
                    f"N={record['mean_nodes']:.1f} E={record['mean_conns']:.1f} | "
                    f"{record['gen_time_ms']:.0f}ms{b_str}"
                )

            if next_population is not None:
                self.population = next_population

        # Final summary dashboard
        all_metrics = self.logger.load_metrics()
        if not last_record and all_metrics:
            last_record = all_metrics[-1]
        if all_metrics:
            save_summary_dashboard(all_metrics, self.logger.plots_dir / "summary.png")

        # Render 512x512 Discovered-Concept Showcase Grid
        top_elites = self.archive.get_top_diverse_elites(max_items=max_items)
        showcase_path: Path | None = None
        if render_showcase:
            showcase_path = render_branching_showcase(
                entries=top_elites,
                renderer=self.renderer,
                save_path=self.output_dir / f"branching_showcase_{tile_size}.png",
                tile_size=tile_size,
            )

        # Aggregate final summary.json
        margins_arr = np.asarray(self._all_winner_margins, dtype=np.float64)
        u_eot_arr = np.asarray(self._all_winner_u_eot, dtype=np.float64)
        u_var_arr = np.asarray(self._all_winner_u_var, dtype=np.float64)
        late_revisits = [
            float(m["revisit_rate"])
            for m in all_metrics
            if int(m["gen"]) >= self.cfg.diagnostics.revisit_min_gen_gap
        ]

        summary: dict[str, Any] = {
            "output_dir": str(self.output_dir),
            "generations": num_gens,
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
            "bar_elite_copies": self.bar_elite_copies,
            "elite_copies_barred_total": self.elite_copies_barred_total,
            "config_fingerprint": self.config_fingerprint,
            "num_concrete_concepts": len(self.observer.concept_labels),
            "num_abstract_controls": len(self.observer.abstract_labels),
            "branch_interval": self.branch_interval,
            "branch_inject_count": self.branch_inject_count,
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
            "archive_summary": self.archive.summary(),
            "showcase_elites": [e.to_meta_dict() for e in top_elites],
            "showcase_path": str(showcase_path) if showcase_path is not None else None,
            "final_metrics": last_record,
        }

        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

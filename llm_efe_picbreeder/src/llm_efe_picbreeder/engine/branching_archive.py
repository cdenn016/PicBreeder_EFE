"""100% Symmetric Multi-Niche Concept Archive for Track-2 LLM Latent-Space Picbreeder.

Directly implements Proposition 5 of ``04_math_theory_and_ufr_metrics.md`` (§3.1)
and the visual ``EFE_Picbreeder`` Table-6 symmetry fix:

1. **Symmetric Lexicographic Ranking (``rank_by="u_detail_eot"`` default):**
   Every candidate — whether from outer evolution OR inner exaptation bursts,
   identically across Flat Branching and Cascading — enters via the exact same
   ``insert(...)`` method with ZERO asymmetric burst privilege, ranked inside
   each concept niche bucket (``slots_per_niche = 3``) by:
       ``Key(o; c) = (u_detail_eot, margin_eot, u_eot_sd)``.
2. **Phenotypic Cosine Deduplication in Frozen Whitened Residual Space:**
   Uses ``tau_dup = 0.995`` against existing bucket elites' frozen whitened
   embeddings ``z_white in S^{d'-1}``. For near-identical clones
   (``cos >= 0.9995``), requires a strict ``5e-4`` primary-score improvement
   deadband so outer-elitism clones never churn slots or flood multiple slots
   (capping clone occupancy strictly at ``1 / slots_per_niche``).
3. **Under-Explored Picbreeder Branching:**
   ``sample_branch_parents(rng, count)`` prioritizes niches with the fewest
   historical branch uses, selecting the ``#1`` top-detail stepping stone 70%
   of the time and one of the remaining bucket slots 30% of the time (falling
   back to the epistemic frontier pool when fewer than ``count`` niches exist).
4. **Exact Burst ``#1`` Retention Auditing:**
   ``audit_burst_top1_retention(...)`` audits what fraction of burst-refined
   elites remain ``#1`` or were superseded by an improved descendant in their
   target niche at the final generation.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Generic Decoupled Genome Protocol & Helpers (Zero Hard Import Dependency)
# ---------------------------------------------------------------------------


@runtime_checkable
class Track2GenomeProtocol(Protocol):
    """Minimal duck-typed genome interface decoupling the engine from substrates."""

    genome_id: int

    def clone(self) -> Any:
        ...


def get_genome_id(genome: Any) -> int:
    gid = getattr(genome, "genome_id", None)
    if gid is None:
        raise AttributeError(f"Genome object {type(genome).__name__} must expose integer 'genome_id'.")
    return int(gid)


def get_parent_ids(genome: Any) -> tuple[int, ...]:
    """Read parent IDs transparently from either ``.parents`` (ConceptDAG) or ``.parent_ids`` (NEAT)."""
    raw = getattr(genome, "parents", None)
    if raw is None:
        raw = getattr(genome, "parent_ids", ())
    if raw is None:
        return ()
    return tuple(int(p) for p in raw)


def clone_genome(genome: Any) -> Any:
    clone_fn = getattr(genome, "clone", None)
    if callable(clone_fn):
        return clone_fn()
    return copy.deepcopy(genome)


def get_genome_complexity(genome: Any) -> tuple[int, int]:
    """Return ``(num_nodes, num_enabled_edges)`` across ConceptDAG or NEAT Genome objects."""
    nodes = getattr(genome, "nodes", None)
    n_nodes = len(nodes) if nodes is not None else 0

    edges = getattr(genome, "edges", None)
    if edges is None:
        edges = getattr(genome, "connections", None)
    if edges is None:
        n_edges = 0
    else:
        edge_iter = edges.values() if isinstance(edges, dict) else edges
        n_edges = sum(1 for e in edge_iter if getattr(e, "enabled", True))
    return int(n_nodes), int(n_edges)


# ---------------------------------------------------------------------------
# Archive Entry & 100% Symmetric Concept Archive
# ---------------------------------------------------------------------------


@dataclass
class ArchiveEntry:
    """An archived concept-niche elite or epistemic-frontier stepping stone."""

    genome: Any
    genome_id: int
    parent_ids: tuple[int, ...]
    concept_idx: int
    concept_label: str
    u_detail_eot: float
    margin_eot: float
    u_eot_sd: float
    bald_score: float
    generation: int
    text: str = ""
    r_nat: float = 0.0
    frontier_score: float | None = None
    source: str = "niche"  # "niche" or "frontier"
    num_nodes: int = 0
    num_edges: int = 0
    branch_uses: int = 0
    z_white: torch.Tensor | None = field(default=None, repr=False)
    raw_views: torch.Tensor | None = field(default=None, repr=False)  # (V, d) residuals behind bald_score
    sae_scores: torch.Tensor | None = field(default=None, repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.num_nodes <= 0 and self.num_edges <= 0:
            n_nodes, n_edges = get_genome_complexity(self.genome)
            self.num_nodes = n_nodes
            self.num_edges = n_edges

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "genome_id": int(self.genome_id),
            "parent_ids": list(self.parent_ids),
            "concept_idx": int(self.concept_idx),
            "concept_label": str(self.concept_label),
            "u_detail_eot": float(self.u_detail_eot),
            "margin_eot": float(self.margin_eot),
            "u_eot_sd": float(self.u_eot_sd),
            "bald_score": float(self.bald_score),
            "r_nat": float(self.r_nat),
            "generation": int(self.generation),
            "text": str(self.text),
            "source": str(self.source),
            "num_nodes": int(self.num_nodes),
            "num_edges": int(self.num_edges),
            "branch_uses": int(self.branch_uses),
            "metadata": dict(self.metadata),
        }


class SymmetricConceptArchive:
    """100% symmetric multi-niche concept archive + epistemic frontier pool.

    Enforces Proposition 5 identically for both Flat Branching and Cascading:
    - ``M`` concept niches, ``slots_per_niche = 3``;
    - Lexicographic ranking key ``(u_detail_eot, margin_eot, u_eot_sd)``
      (when ``rank_by="u_detail_eot"``, the default);
    - Phenotypic cosine deduplication in frozen whitened residual space
      (``tau_dup = 0.995``, with ``clone_deadband = 5e-4`` for near-identical
      clones ``cos >= 0.9995``);
    - Zero asymmetric burst privilege: outer and burst candidates pass through
      the exact same ``insert(...)`` method.
    """

    def __init__(
        self,
        *,
        num_concepts: int | None = None,
        slots_per_niche: int = 3,
        margin_threshold: float = 0.0,
        max_frontier_size: int = 64,
        rank_by: Literal["u_detail_eot", "margin_eot"] = "u_detail_eot",
        tau_dup: float | None = 0.995,
        clone_cos_threshold: float = 0.9995,
        clone_deadband: float = 5e-4,
        min_r_nat: float = -1e-6,
    ) -> None:
        if rank_by not in ("u_detail_eot", "margin_eot"):
            raise ValueError(f"rank_by must be 'u_detail_eot' or 'margin_eot', got {rank_by!r}")
        if slots_per_niche < 1:
            raise ValueError(f"slots_per_niche must be >= 1, got {slots_per_niche}")
        if tau_dup is not None and not (0.0 < float(tau_dup) <= 1.0):
            raise ValueError(f"tau_dup must be in (0, 1] or None, got {tau_dup!r}")
        if not (0.0 < float(clone_cos_threshold) <= 1.0):
            raise ValueError(f"clone_cos_threshold must be in (0, 1], got {clone_cos_threshold!r}")
        if clone_deadband < 0.0:
            raise ValueError(f"clone_deadband must be >= 0, got {clone_deadband}")

        self.num_concepts = int(num_concepts) if num_concepts is not None else None
        self.slots_per_niche = int(slots_per_niche)
        self.margin_threshold = float(margin_threshold)
        self.max_frontier_size = max(1, int(max_frontier_size))
        self.rank_by: Literal["u_detail_eot", "margin_eot"] = rank_by
        self.tau_dup: float | None = float(tau_dup) if tau_dup is not None else None
        self.clone_cos_threshold = float(clone_cos_threshold)
        self.clone_deadband = float(clone_deadband)
        self.min_r_nat = float(min_r_nat)

        self.niches: dict[str, list[ArchiveEntry]] = {}
        self.frontier_pool: list[ArchiveEntry] = []
        self.branch_counts: dict[str, int] = {}
        self.niche_discovery_gen: dict[str, int] = {}
        self.total_insertions: int = 0
        self.total_niche_admissions: int = 0
        self.total_duplicate_rejections: int = 0
        self.total_duplicate_replacements: int = 0
        self.total_r_nat_rejections: int = 0
        self.total_branches: int = 0

    def _rank_key(
        self,
        u_detail_eot: float,
        margin_eot: float,
        u_eot_sd: float,
    ) -> tuple[float, float, float]:
        if self.rank_by == "u_detail_eot":
            return (float(u_detail_eot), float(margin_eot), float(u_eot_sd))
        return (float(margin_eot), float(u_eot_sd), float(u_detail_eot))

    def _entry_rank_key(self, entry: ArchiveEntry) -> tuple[float, float, float]:
        return self._rank_key(entry.u_detail_eot, entry.margin_eot, entry.u_eot_sd)

    @property
    def num_niches(self) -> int:
        return len(self.niches)

    @property
    def total_niche_elites(self) -> int:
        return sum(len(bucket) for bucket in self.niches.values())

    def occupied_niches(self) -> list[str]:
        """Return occupied niche labels ordered descending by their ``#1`` elite rank key."""
        ordered = sorted(
            ((c, b) for c, b in self.niches.items() if b),
            key=lambda kv: (tuple(-x for x in self._entry_rank_key(kv[1][0])), kv[0]),
        )
        return [c for c, _ in ordered]

    def get_niche(self, concept_label: str) -> list[ArchiveEntry]:
        return list(self.niches.get(str(concept_label), ()))

    def insert(
        self,
        genome: Any,
        *,
        concept_idx: int,
        concept_label: str,
        u_detail_eot: float,
        margin_eot: float,
        u_eot_sd: float,
        bald_score: float,
        generation: int,
        z_white: torch.Tensor | None = None,
        raw_views: torch.Tensor | None = None,
        text: str = "",
        r_nat: float = 0.0,
        sae_scores: torch.Tensor | None = None,
        metadata: dict[str, Any] | None = None,
        frontier_score: float | None = None,
        allow_frontier: bool = True,
    ) -> dict[str, Any]:
        """Symmetrically consider any outer OR burst candidate for niche & frontier admission.

        Contains ZERO asymmetric burst checks or special privileges.
        """
        self.total_insertions += 1
        gid = get_genome_id(genome)
        pids = get_parent_ids(genome)
        c_label = str(concept_label)
        c_idx = int(concept_idx)
        d_val = float(u_detail_eot)
        m_val = float(margin_eot)
        u_val = float(u_eot_sd)
        b_val = float(bald_score)
        rn_val = float(r_nat)
        cand_key = self._rank_key(d_val, m_val, u_val)

        z_unit: torch.Tensor | None = None
        if z_white is not None:
            z_flat = z_white.detach().float().cpu().reshape(-1)
            z_unit = F.normalize(z_flat, p=2, dim=-1, eps=1e-12)

        # 1. Symmetric concept-niche eligibility check (requires margin > threshold & R_nat >= min_r_nat)
        will_add_niche = False
        new_concept = False
        replaced_duplicate = False
        niche_replace_idx: int | None = None

        if rn_val < self.min_r_nat:
            self.total_r_nat_rejections += 1
        elif m_val > self.margin_threshold:
            bucket = self.niches.get(c_label)
            if bucket is None:
                will_add_niche = True
                new_concept = True
            elif all(e.genome_id != gid for e in bucket):
                dup_idx: int | None = None
                dup_cos: float = -1.0
                if self.tau_dup is not None and z_unit is not None:
                    for b_idx, existing in enumerate(bucket):
                        if existing.z_white is not None:
                            cos_val = float(torch.dot(z_unit, existing.z_white).item())
                            if cos_val >= self.tau_dup and cos_val > dup_cos:
                                dup_cos = cos_val
                                dup_idx = b_idx

                if dup_idx is not None:
                    ex_key = self._entry_rank_key(bucket[dup_idx])
                    if dup_cos >= self.clone_cos_threshold:
                        # Strict 5e-4 deadband on primary ranking coordinate for near-identical clones
                        better = cand_key[0] > ex_key[0] + self.clone_deadband
                    else:
                        better = cand_key > ex_key
                    if better:
                        will_add_niche = True
                        replaced_duplicate = True
                        niche_replace_idx = dup_idx
                    else:
                        self.total_duplicate_rejections += 1
                elif len(bucket) < self.slots_per_niche or cand_key > self._entry_rank_key(
                    bucket[-1]
                ):
                    will_add_niche = True

        # 2. Epistemic frontier pool eligibility (requires verified R_nat >= min_r_nat and allow_frontier)
        f_score = float(b_val if frontier_score is None else frontier_score)
        will_add_frontier = False
        if (
            allow_frontier
            and rn_val >= self.min_r_nat
            and math.isfinite(f_score)
            and all(e.genome_id != gid for e in self.frontier_pool)
        ):
            def _f_key(e: ArchiveEntry) -> tuple[float, float]:
                fs = float(e.bald_score if e.frontier_score is None else e.frontier_score)
                return (fs, float(e.margin_eot))

            if len(self.frontier_pool) < self.max_frontier_size or (f_score, m_val) > _f_key(
                self.frontier_pool[-1]
            ):
                will_add_frontier = True

        if not will_add_niche and not will_add_frontier:
            return {
                "niche_added": False,
                "new_concept": False,
                "frontier_added": False,
                "replaced_duplicate": False,
                "rank_position": -1,
            }

        sae_cpu = sae_scores.detach().float().cpu().clone() if sae_scores is not None else None
        raw_cpu = raw_views.detach().cpu().clone() if raw_views is not None else None
        meta_copy = dict(metadata) if metadata is not None else {}

        niche_added = False
        rank_position = -1
        if will_add_niche:
            if new_concept:
                self.niches[c_label] = []
                self.branch_counts.setdefault(c_label, 0)
                self.niche_discovery_gen[c_label] = int(generation)
            bucket = self.niches[c_label]
            entry = ArchiveEntry(
                genome=clone_genome(genome),
                genome_id=gid,
                parent_ids=pids,
                concept_idx=c_idx,
                concept_label=c_label,
                u_detail_eot=d_val,
                margin_eot=m_val,
                u_eot_sd=u_val,
                bald_score=b_val,
                generation=int(generation),
                text=str(text),
                r_nat=rn_val,
                source="niche",
                z_white=z_unit.clone() if z_unit is not None else None,
                raw_views=raw_cpu,
                sae_scores=sae_cpu,
                metadata=meta_copy,
            )
            if niche_replace_idx is not None:
                bucket[niche_replace_idx] = entry
                self.total_duplicate_replacements += 1
            elif len(bucket) < self.slots_per_niche:
                bucket.append(entry)
            else:
                bucket[-1] = entry
            bucket.sort(key=self._entry_rank_key, reverse=True)
            for idx_r, e_r in enumerate(bucket):
                if e_r.genome_id == gid:
                    rank_position = idx_r
                    break
            niche_added = True
            self.total_niche_admissions += 1

        frontier_added = False
        if will_add_frontier:
            f_entry = ArchiveEntry(
                genome=clone_genome(genome),
                genome_id=gid,
                parent_ids=pids,
                concept_idx=c_idx,
                concept_label=c_label,
                u_detail_eot=d_val,
                margin_eot=m_val,
                u_eot_sd=u_val,
                bald_score=b_val,
                generation=int(generation),
                text=str(text),
                r_nat=rn_val,
                frontier_score=f_score,
                source="frontier",
                z_white=z_unit.clone() if z_unit is not None else None,
                raw_views=raw_cpu,
                sae_scores=sae_cpu,
                metadata=dict(meta_copy),
            )
            if len(self.frontier_pool) < self.max_frontier_size:
                self.frontier_pool.append(f_entry)
            else:
                self.frontier_pool[-1] = f_entry
            self.frontier_pool.sort(
                key=lambda e: (
                    float(e.bald_score if e.frontier_score is None else e.frontier_score),
                    float(e.margin_eot),
                ),
                reverse=True,
            )
            frontier_added = True

        return {
            "niche_added": niche_added,
            "new_concept": new_concept,
            "frontier_added": frontier_added,
            "replaced_duplicate": replaced_duplicate,
            "rank_position": rank_position,
        }

    def rescore_frontier(self, observer: Any) -> int:
        """Re-score stored frontier entries from their whitened mean vectors, as the runs without the views did.

        A mean vector has no spread over the wrappers and no penalty, so the noise of the accepted score is replaced by
        the base noise and older entries rise above new ones. An observer that cannot score the vectors changes nothing.
        """
        if not self.frontier_pool:
            return 0
        valid_entries = [e for e in self.frontier_pool if e.z_white is not None]
        if not valid_entries:
            return 0
        score_fn = getattr(observer, "score", None)
        if not callable(score_fn):
            return 0
        try:
            z_stack = torch.stack([e.z_white for e in valid_entries], dim=0)
            obs = score_fn(z_stack, already_whitened=True)
            new_scores = obs.score.detach().cpu().float().reshape(-1)
        except Exception:
            return 0
        if int(new_scores.shape[0]) != len(valid_entries):
            return 0
        return self._set_frontier_scores(valid_entries, new_scores)

    def rescore_frontier_views(
        self, score: Callable[[torch.Tensor, list[str], torch.Tensor], torch.Tensor]
    ) -> int:
        """Re-score frontier entries with ``score(raw_views, texts, r_nat)``, the function that scored them on entry.

        Views and penalty are those of the accepted score, so an entry keeps its noise. Under the observers with random
        features its score then changes only with the state of the observer. The k-NN observer also counts the other
        vectors of a batch as neighbors, so that it scores the entries relative to each other and not to the population
        with which they entered.
        """
        entries = [e for e in self.frontier_pool if e.raw_views is not None]
        if not entries:
            return 0
        raw = torch.stack([e.raw_views for e in entries], dim=0)  # (N, V, d)
        r_nat = torch.tensor([e.r_nat for e in entries], dtype=torch.float32)  # (N,)
        return self._set_frontier_scores(entries, score(raw, [e.text for e in entries], r_nat))

    def _set_frontier_scores(self, entries: Sequence[ArchiveEntry], scores: torch.Tensor) -> int:
        """Give ``entries`` their finite new scores and rank the pool again; returns the number of entries."""
        for e, sc in zip(entries, scores.detach().cpu().float().reshape(-1).tolist(), strict=True):
            if math.isfinite(sc):
                e.bald_score = float(sc)
                e.frontier_score = float(sc)
        self.frontier_pool.sort(
            key=lambda e: (
                float(e.bald_score if e.frontier_score is None else e.frontier_score),
                float(e.margin_eot),
            ),
            reverse=True,
        )
        return len(entries)

    def sample_branch_parents(
        self,
        rng: random.Random,
        count: int,
        *,
        prefer_underexplored: bool = True,
    ) -> list[ArchiveEntry]:
        """Sample up to ``count`` stepping-stone parents for Picbreeder-style branching.

        Prioritizes under-explored concept niches (lowest ``branch_counts`` first,
        random tie-breaker). Inside each chosen niche, picks the ``#1`` top-detail
        stepping stone with probability ``0.70`` and uniformly from the remaining
        slots ``bucket[1:]`` with probability ``0.30`` (when ``len(bucket) > 1``).
        Falls back to the epistemic frontier pool when fewer than ``count`` niches exist.
        """
        k = int(count)
        if k <= 0:
            return []

        selected: list[ArchiveEntry] = []
        used_gids: set[int] = set()

        if self.niches:
            concepts = list(self.niches.keys())
            if prefer_underexplored:
                concepts.sort(key=lambda c: (self.branch_counts.get(c, 0), rng.random()))
            else:
                rng.shuffle(concepts)

            for concept in concepts:
                if len(selected) >= k:
                    break
                bucket = self.niches[concept]
                if not bucket:
                    continue
                if len(bucket) == 1 or rng.random() < 0.70:
                    chosen = bucket[0]
                else:
                    chosen = rng.choice(bucket[1:])
                if chosen.genome_id in used_gids:
                    continue
                chosen.branch_uses += 1
                self.branch_counts[concept] = self.branch_counts.get(concept, 0) + 1
                self.total_branches += 1
                used_gids.add(chosen.genome_id)
                selected.append(chosen)

        if len(selected) < k and self.frontier_pool:
            frontier_cands = [e for e in self.frontier_pool if e.genome_id not in used_gids]
            if prefer_underexplored:
                frontier_cands.sort(key=lambda e: (e.branch_uses, -e.margin_eot, rng.random()))
            else:
                rng.shuffle(frontier_cands)
            for cand in frontier_cands[: k - len(selected)]:
                cand.branch_uses += 1
                self.total_branches += 1
                used_gids.add(cand.genome_id)
                selected.append(cand)

        return selected

    def top_elites(self, k: int = 16) -> list[ArchiveEntry]:
        """Return top-``k`` diverse elites: ``#1`` per niche, then runner-ups, then frontier."""
        max_items = int(k)
        if max_items <= 0:
            return []

        results: list[ArchiveEntry] = []
        seen_ids: set[int] = set()

        # 1. #1 elite per occupied concept niche, descending by symmetric rank key
        niche_bests = [bucket[0] for bucket in self.niches.values() if bucket]
        niche_bests.sort(key=self._entry_rank_key, reverse=True)
        for entry in niche_bests:
            if len(results) >= max_items:
                return results
            if entry.genome_id not in seen_ids:
                results.append(entry)
                seen_ids.add(entry.genome_id)

        # 2. Remaining runner-up slots across niches
        runner_ups = [e for bucket in self.niches.values() for e in bucket[1:]]
        runner_ups.sort(key=self._entry_rank_key, reverse=True)
        for entry in runner_ups:
            if len(results) >= max_items:
                return results
            if entry.genome_id not in seen_ids:
                results.append(entry)
                seen_ids.add(entry.genome_id)

        # 3. Supplement from epistemic frontier pool
        frontier_sorted = sorted(self.frontier_pool, key=self._entry_rank_key, reverse=True)
        for entry in frontier_sorted:
            if len(results) >= max_items:
                return results
            if entry.genome_id not in seen_ids:
                results.append(entry)
                seen_ids.add(entry.genome_id)

        return results

    def audit_burst_top1_retention(
        self,
        burst_records: Sequence[Any],
        lineage_tracker: Any | None = None,
    ) -> dict[str, Any]:
        """Audit exact ``#1`` retention for every burst elite at the end of evolution.

        A burst targeting ``c*`` with refined elite ``(refined_gid, after_u_detail)`` is
        counted as **retained** iff the final ``#1`` elite in niche ``c*`` is either:
          1. the exact burst elite (``top.genome_id == refined_gid``), OR
          2. an improved descendant carrying burst ``c*`` (or ``burst_id``) in its ancestry
             with ``top.u_detail_eot >= after_u_detail - 1e-9``.
        The refined elite of a burst without improvement is its source, which carries no burst tag; its descendants
        are found by the recorded parent links.
        """
        per_burst: list[dict[str, Any]] = []
        num_retained = 0
        num_exact = 0
        num_descendant = 0
        num_evicted_lower_detail = 0

        for rec in burst_records:
            target = str(rec["target_concept"] if isinstance(rec, dict) else rec.target_concept)
            refined_gid = int(rec["refined_genome_id"] if isinstance(rec, dict) else rec.refined_genome_id)
            after_det = float(rec["after_u_detail_eot"] if isinstance(rec, dict) else rec.after_u_detail_eot)
            burst_id = rec["burst_id"] if isinstance(rec, dict) else getattr(rec, "burst_id", None)

            bucket = self.niches.get(target, [])
            if not bucket:
                per_burst.append(
                    {
                        "burst_id": burst_id,
                        "target_concept": target,
                        "refined_genome_id": refined_gid,
                        "after_u_detail_eot": after_det,
                        "final_top1_genome_id": None,
                        "final_top1_u_detail_eot": None,
                        "exact_top1": False,
                        "descendant_improved_top1": False,
                        "retained": False,
                        "evicted_by_lower_detail": True,
                    }
                )
                num_evicted_lower_detail += 1
                continue

            top = bucket[0]
            exact_top1 = top.genome_id == refined_gid
            is_descendant = False
            if not exact_top1:
                if lineage_tracker is not None:
                    tags = lineage_tracker.get_burst_tags(top.genome_id)
                    bids = lineage_tracker.get_burst_ids(top.genome_id)
                    is_descendant = (
                        (target in tags)
                        or (burst_id is not None and int(burst_id) in bids)
                        or lineage_tracker.descends_from(top.genome_id, refined_gid)
                    )
                else:
                    is_descendant = refined_gid in top.parent_ids

            desc_improved = bool(is_descendant and top.u_detail_eot >= after_det - 1e-9)
            retained = bool(exact_top1 or desc_improved)
            evicted_lower = bool(top.u_detail_eot < after_det - 1e-9)

            if exact_top1:
                num_exact += 1
            if desc_improved:
                num_descendant += 1
            if retained:
                num_retained += 1
            if evicted_lower:
                num_evicted_lower_detail += 1

            per_burst.append(
                {
                    "burst_id": burst_id,
                    "target_concept": target,
                    "refined_genome_id": refined_gid,
                    "after_u_detail_eot": after_det,
                    "final_top1_genome_id": int(top.genome_id),
                    "final_top1_u_detail_eot": float(top.u_detail_eot),
                    "exact_top1": exact_top1,
                    "descendant_improved_top1": desc_improved,
                    "retained": retained,
                    "evicted_by_lower_detail": evicted_lower,
                }
            )

        n_bursts = len(per_burst)
        retention_rate = float(num_retained / n_bursts) if n_bursts > 0 else 1.0
        return {
            "num_bursts": n_bursts,
            "num_retained": num_retained,
            "num_exact_top1": num_exact,
            "num_descendant_improved": num_descendant,
            "num_evicted_lower_detail": num_evicted_lower_detail,
            "burst_top1_retention": retention_rate,
            "per_burst": per_burst,
        }

    def summary(self) -> dict[str, Any]:
        top_all = [bucket[0] for bucket in self.niches.values() if bucket]
        top_all.sort(key=self._entry_rank_key, reverse=True)
        top_details = [e.u_detail_eot for e in top_all]
        top_margins = [e.margin_eot for e in top_all]

        def _top_k_mean(vals: list[float], k: int) -> float:
            if not vals:
                return 0.0
            sub = vals[: min(k, len(vals))]
            return float(sum(sub) / len(sub))

        niche_map: dict[str, dict[str, Any]] = {}
        for concept in self.occupied_niches():
            bucket = self.niches[concept]
            top = bucket[0]
            niche_map[concept] = {
                "count": len(bucket),
                "top_genome_id": int(top.genome_id),
                "top_u_detail_eot": float(top.u_detail_eot),
                "top_margin_eot": float(top.margin_eot),
                "top_u_eot_sd": float(top.u_eot_sd),
                "top_gen": int(top.generation),
                "discovery_gen": int(self.niche_discovery_gen.get(concept, top.generation)),
                "branch_count": int(self.branch_counts.get(concept, 0)),
                "top_nodes": int(top.num_nodes),
                "top_edges": int(top.num_edges),
                "top_text": str(top.text),
            }

        return {
            "rank_by": self.rank_by,
            "slots_per_niche": self.slots_per_niche,
            "margin_threshold": self.margin_threshold,
            "tau_dup": self.tau_dup,
            "clone_cos_threshold": self.clone_cos_threshold,
            "clone_deadband": self.clone_deadband,
            "min_r_nat": self.min_r_nat,
            "num_niches": self.num_niches,
            "total_niche_elites": self.total_niche_elites,
            "frontier_size": len(self.frontier_pool),
            "total_insertions": self.total_insertions,
            "total_niche_admissions": self.total_niche_admissions,
            "total_duplicate_rejections": self.total_duplicate_rejections,
            "total_duplicate_replacements": self.total_duplicate_replacements,
            "total_r_nat_rejections": self.total_r_nat_rejections,
            "total_branches": self.total_branches,
            "max_u_detail_eot": float(top_details[0]) if top_details else 0.0,
            "top8_mean_u_detail_eot": _top_k_mean(top_details, 8),
            "top16_mean_u_detail_eot": _top_k_mean(top_details, 16),
            "max_margin_eot": float(max(top_margins)) if top_margins else 0.0,
            "occupied_niches": list(niche_map.keys()),
            "niches": niche_map,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_concepts": self.num_concepts,
            "slots_per_niche": self.slots_per_niche,
            "margin_threshold": self.margin_threshold,
            "max_frontier_size": self.max_frontier_size,
            "rank_by": self.rank_by,
            "tau_dup": self.tau_dup,
            "clone_cos_threshold": self.clone_cos_threshold,
            "clone_deadband": self.clone_deadband,
            "min_r_nat": self.min_r_nat,
            "niches": self.niches,
            "frontier_pool": self.frontier_pool,
            "branch_counts": dict(self.branch_counts),
            "niche_discovery_gen": dict(self.niche_discovery_gen),
            "total_insertions": self.total_insertions,
            "total_niche_admissions": self.total_niche_admissions,
            "total_duplicate_rejections": self.total_duplicate_rejections,
            "total_duplicate_replacements": self.total_duplicate_replacements,
            "total_r_nat_rejections": self.total_r_nat_rejections,
            "total_branches": self.total_branches,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.num_concepts = state.get("num_concepts")
        self.slots_per_niche = int(state["slots_per_niche"])
        self.margin_threshold = float(state["margin_threshold"])
        self.max_frontier_size = int(state["max_frontier_size"])
        self.rank_by = state["rank_by"]
        self.tau_dup = float(state["tau_dup"]) if state.get("tau_dup") is not None else None
        self.clone_cos_threshold = float(state["clone_cos_threshold"])
        self.clone_deadband = float(state["clone_deadband"])
        self.min_r_nat = float(state["min_r_nat"])
        self.niches = state["niches"]
        self.frontier_pool = state["frontier_pool"]
        self.branch_counts = dict(state["branch_counts"])
        self.niche_discovery_gen = dict(state["niche_discovery_gen"])
        self.total_insertions = int(state["total_insertions"])
        self.total_niche_admissions = int(state["total_niche_admissions"])
        self.total_duplicate_rejections = int(state["total_duplicate_rejections"])
        self.total_duplicate_replacements = int(state["total_duplicate_replacements"])
        self.total_r_nat_rejections = int(state["total_r_nat_rejections"])
        self.total_branches = int(state["total_branches"])

"""Two-Timescale Cascading Exaptation & Flat Branching Engine (Track-2 Decoupled Core).

Implements ``00_MASTER_RESEARCH_PLAN.md`` (§2.3, §3.1, §4.2, §5.2 Phase 4) and
``04_math_theory_and_ufr_metrics.md`` (§3.1–3.3) with ZERO hard import dependency
on any specific genome substrate:

1. **Unified Runner for Both ``flat_branching`` & ``cascading_efe``:**
   - ``mode="flat_branching"`` (or ``max_bursts=0``) executes the exact same outer
     branching loop with identical RNG seeding, guaranteeing bit-for-bit parity
     between ``flat_branching`` and ``cascading_efe(max_bursts=0)``.
2. **Strict ``V = 2`` EoT View Parity Across Outer & Inner Bursts:**
   - Enforces ``outer_eot_views == burst_eot_views`` (default ``2``) and strictly
     uses ``ddof=0`` (``correction=0``) linear mean-minus-pop-SD ``u_EoT^sd``
     (exact ``min(u_1, u_2)`` at ``V = 2``).
   - Tracks exact ``total_evals``, ``total_view_forward_passes``, and
     ``equivalent_outer_batches`` so ``exact_eval_budget_match`` and
     ``exact_forward_pass_parity`` are auditable to the single sequence forward pass.
3. **Tail-Continuation Top-``K_cand = 16`` Exact Bandpass NLL Gate:**
   - Runs exact full-depth Tail-Continuation NLL strictly on the Top-``K_cand``
     pre-selection candidates (plus any archive-eligible candidates) BEFORE
     Boltzmann/Woodbury parent selection AND BEFORE archive admission, actively
     blocking high-PPL gibberish and low-PPL repetition loops. Where nearly every
     candidate could enter the archive, as with the template grammar, nearly the
     whole population passes the tail layers.
4. **Clean Outer-Only Cross-Concept Cascade Accounting:**
   - Strictly separates:
     * ``outer_cross_concept_cascades`` (``not is_burst_refined`` outer descendants
       of a burst-refined ancestor entering a new concept niche ``c' != c*``),
     * ``in_burst_concept_shifts`` (``is_burst_refined == True`` shifts occurring
       inside a burst),
     * ``burst_to_burst_chains`` (multi-hop burst cascades ``c_1* -> c_2*``),
     * ``burst_top1_retention`` (fraction of burst elites still ``#1`` or superseded
       by an improved descendant in their target niche at final generation).
5. **Optional ``Stitch`` Macro Extraction & ``on_burst_complete`` Hooks:**
   - Fires cleanly after every completed burst so Track-2 ``ConceptDAG`` runs
     can extract reusable ``Stitch`` sub-DAG macros into the outer operator library.
"""

from __future__ import annotations

import inspect
import random
import time
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, Literal, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.observer.semantic_efe import zscore_1d

from llm_efe_picbreeder.engine.branching_archive import (
    ArchiveEntry,
    SymmetricConceptArchive,
    Track2GenomeProtocol,
    clone_genome,
    get_genome_complexity,
    get_genome_id,
    get_parent_ids,
)
from llm_efe_picbreeder.observer.rff_blr_batch import (
    BatchSelectionResult,
    WhitenedBatchRffBlrObserver,
    compute_raw_finite_mask,
)
from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank, concept_consistent_margin
from llm_efe_picbreeder.teacher.discrete_eot import (
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_r_nat,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# Configuration & Decoupled Hook Contracts
# ---------------------------------------------------------------------------


@dataclass
class Track2CascadingConfig:
    """Unified configuration for both ``flat_branching`` and ``cascading_efe`` runs."""

    mode: Literal["cascading_efe", "flat_branching"] = "cascading_efe"
    seed: int = 42

    # Outer slow timescale
    outer_gens: int = 250
    outer_pop: int = 48
    outer_parents: int = 12
    outer_elitism: int = 2
    lambda_epi: float = 1.0
    lambda_prag: float = 1.0
    boltzmann_beta: float = 2.0
    stochastic_selection: bool = True
    alpha_nat: float = 0.25

    # Picbreeder under-explored niche branching
    branch_interval: int = 5
    branch_inject_count: int = 3

    # Controls of the selection null (protocol 6 of docs/hypotheses_2026-12-21_protocols.md); off everywhere else.
    # random_parent_scores: the two elite copies are chosen by random numbers and not by the utility.
    # uniform_niche_parents: every parent comes from the archive, a uniform draw of an occupied niche and then of one
    # of its elites. The observer still draws and learns from the population, without effect on the parents.
    random_parent_scores: bool = False
    uniform_niche_parents: bool = False

    # Strict EoT view parity (V=2 in both outer and bursts by default)
    outer_eot_views: int = 2
    burst_eot_views: int = 2
    enforce_eot_view_parity: bool = True
    kappa_amb: float | None = None

    # Tail-Continuation Top-K Exact Bandpass NLL Gate (before selection & archive admission)
    tail_nll_top_k: int = 16
    tail_nll_gate_enabled: bool = True
    strict_nll_parent_mask: bool = True
    nll_gate_block_penalty: float = 5.0

    # Inner fast opportunistic bursts
    max_bursts: int = 6
    min_burst_gen: int = 20
    burst_cooldown: int = 20
    burst_trigger_threshold: float = 0.08
    burst_trigger_metric: Literal["margin_eot", "u_eot_sd", "u_detail_eot"] = "margin_eot"
    burst_gens: int = 40
    burst_pop: int = 24
    burst_parents: int = 6
    burst_elitism: int = 2
    burst_lambda_prag: float = 3.0
    burst_lambda_epi: float = 0.4
    burst_boltzmann_beta: float = 2.5
    burst_inject_exact: bool = True
    burst_inject_children: int = 5
    burst_inject_crossovers: int = 2
    reset_niche_branch_count_on_burst: bool = True
    # True repeats the runs stored before 2026-12-22: a burst that improved nothing gave its source a new id and a
    # burst tag, and was then counted as lost because the source itself still led the niche.
    rebase_unimproved_bursts: bool = False
    # True repeats the runs stored before 2026-12-23: the novelty pool was rescored in every generation from the mean
    # vectors of its entries, without the noise from the spread over the wrappers, so that older entries outranked new ones.
    rescore_frontier_from_mean: bool = False
    # False leaves out the registration of the genomes that a burst adds to the next generation, as in the runs stored
    # before 2026-12-23. Where the hooks copy them under new ids, the copies and their descendants then carry no burst tag,
    # except for the copy of the elite. The setting changes the counts of cascades and of retained bursts, not the search.
    # It does not repeat the counts of those runs exactly: two later changes have no setting, namely that an unmutated copy
    # of a burst elite now counts as burst-refined, and that the hooks for programs no longer make the elite a parent of
    # every hybrid.
    register_burst_feedback: bool = True
    # Inside a burst, hooks without ``reproduce_burst`` get the elites as ``injected_genomes`` and ``reproduce`` adds
    # them a second time through its elitism. True passes ``elitism=0`` there, so that each elite enters once. False,
    # as in the stored runs, keeps both copies.
    burst_elite_once: bool = False

    # Symmetric archive hyperparameters (Proposition 5)
    slots_per_niche: int = 3
    margin_threshold: float = 0.0
    max_frontier_size: int = 64
    rank_by: Literal["u_detail_eot", "margin_eot"] = "u_detail_eot"
    tau_dup: float | None = 0.995
    clone_cos_threshold: float = 0.9995
    clone_deadband: float = 5e-4
    min_r_nat: float = -1e-6

    def __post_init__(self) -> None:
        if self.mode not in ("cascading_efe", "flat_branching"):
            raise ValueError(f"mode must be 'cascading_efe' or 'flat_branching', got {self.mode!r}")
        if self.outer_eot_views < 1 or self.burst_eot_views < 1:
            raise ValueError("outer_eot_views and burst_eot_views must be >= 1.")
        if self.enforce_eot_view_parity and self.outer_eot_views != self.burst_eot_views:
            raise ValueError(
                f"Strict EoT view parity violated: outer_eot_views={self.outer_eot_views} "
                f"!= burst_eot_views={self.burst_eot_views}."
            )
        if self.mode == "flat_branching":
            self.max_bursts = 0
        if self.max_bursts < 0:
            raise ValueError(f"max_bursts must be >= 0, got {self.max_bursts}")
        if self.outer_gens < 1 or self.outer_pop < 2:
            raise ValueError("outer_gens must be >= 1 and outer_pop >= 2.")
        if self.outer_parents < 1 or self.outer_parents > self.outer_pop:
            raise ValueError("outer_parents must lie in [1, outer_pop].")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "seed": int(self.seed),
            "outer_gens": int(self.outer_gens),
            "outer_pop": int(self.outer_pop),
            "outer_parents": int(self.outer_parents),
            "outer_elitism": int(self.outer_elitism),
            "lambda_epi": float(self.lambda_epi),
            "lambda_prag": float(self.lambda_prag),
            "boltzmann_beta": float(self.boltzmann_beta),
            "stochastic_selection": bool(self.stochastic_selection),
            "alpha_nat": float(self.alpha_nat),
            "branch_interval": int(self.branch_interval),
            "branch_inject_count": int(self.branch_inject_count),
            "random_parent_scores": bool(self.random_parent_scores),
            "uniform_niche_parents": bool(self.uniform_niche_parents),
            "outer_eot_views": int(self.outer_eot_views),
            "burst_eot_views": int(self.burst_eot_views),
            "enforce_eot_view_parity": bool(self.enforce_eot_view_parity),
            "kappa_amb": float(self.kappa_amb) if self.kappa_amb is not None else None,
            "tail_nll_top_k": int(self.tail_nll_top_k),
            "tail_nll_gate_enabled": bool(self.tail_nll_gate_enabled),
            "strict_nll_parent_mask": bool(self.strict_nll_parent_mask),
            "nll_gate_block_penalty": float(self.nll_gate_block_penalty),
            "max_bursts": int(self.max_bursts),
            "min_burst_gen": int(self.min_burst_gen),
            "burst_cooldown": int(self.burst_cooldown),
            "burst_trigger_threshold": float(self.burst_trigger_threshold),
            "burst_trigger_metric": self.burst_trigger_metric,
            "burst_gens": int(self.burst_gens),
            "burst_pop": int(self.burst_pop),
            "burst_parents": int(self.burst_parents),
            "burst_elitism": int(self.burst_elitism),
            "burst_lambda_prag": float(self.burst_lambda_prag),
            "burst_lambda_epi": float(self.burst_lambda_epi),
            "burst_boltzmann_beta": float(self.burst_boltzmann_beta),
            "burst_inject_exact": bool(self.burst_inject_exact),
            "burst_inject_children": int(self.burst_inject_children),
            "burst_inject_crossovers": int(self.burst_inject_crossovers),
            "reset_niche_branch_count_on_burst": bool(self.reset_niche_branch_count_on_burst),
            "rebase_unimproved_bursts": bool(self.rebase_unimproved_bursts),
            "rescore_frontier_from_mean": bool(self.rescore_frontier_from_mean),
            "register_burst_feedback": bool(self.register_burst_feedback),
            "slots_per_niche": int(self.slots_per_niche),
            "margin_threshold": float(self.margin_threshold),
            "max_frontier_size": int(self.max_frontier_size),
            "rank_by": self.rank_by,
            "tau_dup": float(self.tau_dup) if self.tau_dup is not None else None,
            "clone_cos_threshold": float(self.clone_cos_threshold),
            "clone_deadband": float(self.clone_deadband),
            "min_r_nat": float(self.min_r_nat),
            # Written only when set, so that the records of stored runs keep their keys.
            **({"burst_elite_once": True} if self.burst_elite_once else {}),
        }


@dataclass
class Track2SubstrateHooks:
    """Clean decoupled callable hooks connecting any Track-2 genome substrate to the engine.

    Enables zero hard import dependency on ``track2_concept_dag/`` while plugging
    directly into ``ConceptDAG`` + ``DeterministicRealizer`` + ``MacroLibrary``.

    Inside a burst the elites come as ``injected_genomes`` and ``elitism`` is their number. A ``reproduce_burst`` that
    keeps the injected genomes must therefore not add elites of its own; ``reproduce``, which is used if there is none,
    does so and puts every elite into the next burst generation twice.
    """

    init_population: Callable[[int, random.Random], list[Any]]
    reproduce: Callable[..., list[Any]]
    realize_batch: Callable[[Sequence[Any]], list[str]]
    mutate_burst: Callable[..., list[Any]]
    reproduce_burst: Callable[..., list[Any]] | None = None
    rebase_burst_elite: Callable[..., Any] | None = None
    make_burst_feedback: Callable[..., list[Any]] | None = None
    extract_macros: Callable[[Sequence[Any], int], dict[str, Any]] | None = None
    on_burst_complete: Callable[..., dict[str, Any] | None] | None = None


@dataclass
class Track2BatchEval:
    """Per-generation multi-view teacher evaluation payload (decoupled from HF models)."""

    texts: list[str]
    raw_residuals: torch.Tensor  # (B, V, d_model) or (B, d_model)
    z_white: torch.Tensor  # (B, V, d_white) or (B, d_white)
    s_pos: torch.Tensor  # (B, V, M)
    s_neg: torch.Tensor  # (B, V, A)
    u_broad_views: torch.Tensor  # (B, V) before R_nat
    margin_views: torch.Tensor  # (B, V) before R_nat
    u_detail_views: torch.Tensor  # (B, V, M) before R_nat
    best_concept_idx: torch.Tensor  # (B,) int64
    concept_labels: tuple[str, ...]  # length M
    r_nat_pre_nll: torch.Tensor  # (B,) cheap O(1) floor (rep + len + dark_matter)
    num_views: int
    content_lengths: torch.Tensor | None = None
    dark_matter: torch.Tensor | None = None
    tail_nll_fn: Callable[[Sequence[int]], torch.Tensor] | None = None
    naturalness_config: NaturalnessConfig = field(default_factory=NaturalnessConfig)


def _expand_rows(batch: Track2BatchEval, rows: Sequence[int]) -> Track2BatchEval:
    """The evaluation of a population from that of its distinct texts; individual ``i`` has row ``rows[i]`` of ``batch``."""
    index = torch.tensor(list(rows), dtype=torch.long)
    tensors = {f.name: getattr(batch, f.name) for f in fields(batch) if isinstance(getattr(batch, f.name), torch.Tensor)}
    distinct_nll = batch.tail_nll_fn
    assert distinct_nll is not None

    def tail_nll(indices: Sequence[int]) -> torch.Tensor:
        wanted = [rows[int(i)] for i in indices]
        position = {row: j for j, row in enumerate(dict.fromkeys(wanted))}
        return distinct_nll(list(position))[torch.tensor([position[row] for row in wanted], dtype=torch.long)]

    return replace(
        batch,
        texts=[batch.texts[row] for row in rows],
        tail_nll_fn=tail_nll,
        **{name: t.index_select(0, index.to(t.device)) for name, t in tensors.items()},
    )


class FrozenTeacherEoTAdapter:
    """Zero-boilerplate adapter plugging ``MultiWrapperDiscreteEoT`` + ``CuratedConceptBank`` into the engine.

    With ``encode_distinct_texts`` a text that occurs more than once in a population passes the model once. The rows keep
    their padded length, but the model sees fewer of them, so the setting is off by default and in the stored runs.
    """

    def __init__(
        self,
        eot: MultiWrapperDiscreteEoT,
        concept_bank: CuratedConceptBank,
        whitening: FrozenWhiteningProjection,
        *,
        concept_labels: Sequence[str] | None = None,
        detail_matrix: torch.Tensor | None = None,
        tau: float = 15.0,
        top_q: float = 0.20,
        max_length: int = 128,
        naturalness_config: NaturalnessConfig | None = None,
        return_dark_matter: bool = False,
        encode_distinct_texts: bool = False,
    ) -> None:
        if not whitening.is_frozen:
            raise RuntimeError("FrozenWhiteningProjection must be frozen.")
        self.eot = eot
        self.concept_bank = concept_bank
        self.whitening = whitening
        self.tau = float(tau)
        self.top_q = float(top_q)
        self.max_length = int(max_length)
        self.naturalness_config = naturalness_config or eot.naturalness_config
        self.return_dark_matter = bool(return_dark_matter)
        self.encode_distinct_texts = bool(encode_distinct_texts)

        m_total = concept_bank.total_pos_concepts
        if concept_labels is not None:
            if len(concept_labels) != m_total:
                raise ValueError(
                    f"Expected {m_total} concept_labels, got {len(concept_labels)}."
                )
            self.concept_labels = tuple(str(c) for c in concept_labels)
        else:
            labels: list[str] = []
            for idx_i, fid in enumerate(concept_bank.pos_sae_indices.tolist()):
                toks = concept_bank.pos_top_tokens[idx_i] if idx_i < len(concept_bank.pos_top_tokens) else []
                tag = toks[0] if toks else f"sae_{fid}"
                labels.append(f"c{idx_i:03d}_{tag}")
            if concept_bank.pos_diffmean_probes is not None:
                for name in concept_bank.pos_diffmean_probes.names:
                    labels.append(f"probe_{name}")
            self.concept_labels = tuple(labels)

        self.detail_matrix: torch.Tensor | None = (
            detail_matrix.detach().cpu().float().clone() if detail_matrix is not None else None
        )

    @torch.inference_mode()
    def __call__(
        self,
        texts: Sequence[str],
        *,
        eot_views: int | None = None,
        target_concept_idx: int | None = None,
    ) -> Track2BatchEval:
        if eot_views is not None and int(eot_views) != self.eot.num_views:
            raise ValueError(
                f"Requested eot_views={eot_views}, but MultiWrapperDiscreteEoT has {self.eot.num_views} views."
            )
        if self.encode_distinct_texts:
            row_of = {t: i for i, t in enumerate(dict.fromkeys(str(t) for t in texts))}
            if len(row_of) < len(texts):
                distinct = self(list(row_of), eot_views=eot_views, target_concept_idx=target_concept_idx)
                return _expand_rows(distinct, [row_of[str(t)] for t in texts])
        eot_batch = self.eot.encode_views(
            texts,
            concept_idx=self.concept_bank.all_sae_indices,
            top_q=self.top_q,
            max_length=self.max_length,
            return_hidden_at_hook_v0=True,
            return_dark_matter=self.return_dark_matter,
        )
        assert eot_batch.sae_pooled is not None
        z_white = self.whitening.transform(eot_batch.pooled_residuals, dtype=torch.float32)  # (B, V, d')
        cal = self.concept_bank.score_calibrated(
            eot_batch.sae_pooled,
            z_white=z_white,
            r_nat=None,
            tau=self.tau,
        )
        s_pos = cal["s_pos"]  # (B, V, M)
        s_neg = cal["s_neg"]  # (B, V, A)
        max_neg = cal["max_neg"]  # (B, V)

        if self.detail_matrix is not None:
            dm = self.detail_matrix.to(device=s_pos.device, dtype=s_pos.dtype)
            pos_detail = torch.matmul(s_pos, dm.T)  # (B, V, M)
        else:
            pos_detail = s_pos
        u_detail_views = pos_detail - max_neg.unsqueeze(-1)  # (B, V, M)

        best_idx = s_pos.mean(dim=1).argmax(dim=-1)  # (B,)
        dm_max = (
            eot_batch.dark_matter.max(dim=1).values
            if eot_batch.dark_matter is not None
            else None
        )
        r_nat_pre = compute_r_nat(
            nll=None,
            texts=eot_batch.texts,
            lengths=eot_batch.content_lengths,
            dark_matter=dm_max,
            config=self.naturalness_config,
        )

        def _tail_nll(indices: Sequence[int]) -> torch.Tensor:
            return self.eot.compute_top_k_tail_nll(eot_batch, candidate_indices=indices)

        return Track2BatchEval(
            texts=eot_batch.texts,
            raw_residuals=eot_batch.pooled_residuals,
            z_white=z_white,
            s_pos=s_pos,
            s_neg=s_neg,
            u_broad_views=cal["u_broad"],
            # Concept-consistent across views (audit L5; as Paper 1's VC-10 fix).
            margin_views=concept_consistent_margin(cal["margin"], s_pos, best_idx),
            u_detail_views=u_detail_views,
            best_concept_idx=best_idx,
            concept_labels=self.concept_labels,
            r_nat_pre_nll=r_nat_pre,
            num_views=self.eot.num_views,
            content_lengths=eot_batch.content_lengths,
            dark_matter=dm_max,
            tail_nll_fn=_tail_nll,
            naturalness_config=self.naturalness_config,
        )


# ---------------------------------------------------------------------------
# Lineage Accounting (Strict Separation of Outer Cascades vs. In-Burst Shifts)
# ---------------------------------------------------------------------------


@dataclass
class Track2LineageRecord:
    """Lineage metadata for a single Track-2 genome."""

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
class Track2CascadeEdge:
    """Aggregated edge statistics separating true outer cascades from in-burst shifts."""

    source_concept: str
    target_concept: str
    first_gen: int
    best_u_detail_eot: float
    best_margin_eot: float
    best_genome_id: int
    outer_cascade_count: int = 0
    in_burst_shift_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_concept": self.source_concept,
            "target_concept": self.target_concept,
            "first_gen": int(self.first_gen),
            "best_u_detail_eot": float(self.best_u_detail_eot),
            "best_margin_eot": float(self.best_margin_eot),
            "best_genome_id": int(self.best_genome_id),
            "outer_cascade_count": int(self.outer_cascade_count),
            "in_burst_shift_count": int(self.in_burst_shift_count),
        }


def _sync_genome_lineage_attrs(genome: Any, rec: Track2LineageRecord) -> None:
    """Mirror lineage tags cleanly onto any genome object when mutable."""
    for attr, val in (
        ("is_burst_refined", bool(rec.is_burst_refined)),
        ("cascade_source_concept", rec.cascade_source_concept),
        ("ancestry_tags", set(rec.ancestry_burst_tags)),
        ("ancestry_burst_tags", frozenset(rec.ancestry_burst_tags)),
        ("ancestry_burst_ids", frozenset(rec.ancestry_burst_ids)),
    ):
        try:
            setattr(genome, attr, val)
        except (AttributeError, TypeError):
            pass


class Track2CascadeLineageTracker:
    """Tracks exact burst ancestry propagation and separates outer cascades from in-burst shifts."""

    def __init__(self) -> None:
        self.records: dict[int, Track2LineageRecord] = {}
        self.outer_cross_edges: dict[tuple[str, str], Track2CascadeEdge] = {}
        self.in_burst_shift_events: list[dict[str, Any]] = []
        self.burst_to_burst_chains: list[dict[str, Any]] = []

    def get(self, genome_id: int) -> Track2LineageRecord | None:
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

    def descends_from(self, genome_id: int, ancestor_id: int) -> bool:
        """True iff ``ancestor_id`` is a proper ancestor of ``genome_id`` in the recorded parent links."""
        seen: set[int] = set()
        stack = [int(genome_id)]
        while stack:
            rec = self.records.get(stack.pop())
            for pid in rec.parent_ids if rec is not None else ():
                if pid == int(ancestor_id):
                    return True
                if pid not in seen:
                    seen.add(pid)
                    stack.append(pid)
        return False

    def register_initial(self, population: Sequence[Any], generation: int = 0) -> None:
        for g in population:
            gid = get_genome_id(g)
            rec = Track2LineageRecord(
                genome_id=gid,
                parent_ids=get_parent_ids(g),
                generation=int(generation),
                is_burst_refined=False,
                burst_id=None,
                cascade_source_concept=None,
                ancestry_burst_tags=frozenset(),
                ancestry_burst_ids=frozenset(),
            )
            self.records[gid] = rec
            _sync_genome_lineage_attrs(g, rec)

    def register_burst_elite(
        self,
        elite_genome: Any,
        *,
        source_genome_id: int,
        target_concept: str,
        burst_id: int,
        generation: int,
    ) -> Track2LineageRecord:
        parent_tags = self.get_burst_tags(source_genome_id)
        parent_bids = self.get_burst_ids(source_genome_id)
        gid = get_genome_id(elite_genome)

        # Record multi-hop burst-to-burst chains (src_burst -> new target_concept burst)
        for prev_c in sorted(parent_tags):
            if prev_c != str(target_concept):
                self.burst_to_burst_chains.append(
                    {
                        "source_burst_concept": prev_c,
                        "target_burst_concept": str(target_concept),
                        "target_burst_id": int(burst_id),
                        "outer_gen": int(generation),
                        "source_genome_id": int(source_genome_id),
                        "refined_genome_id": gid,
                    }
                )

        rec = Track2LineageRecord(
            genome_id=gid,
            parent_ids=(int(source_genome_id),),
            generation=int(generation),
            is_burst_refined=True,
            burst_id=int(burst_id),
            cascade_source_concept=str(target_concept),
            ancestry_burst_tags=parent_tags | {str(target_concept)},
            ancestry_burst_ids=parent_bids | {int(burst_id)},
        )
        self.records[gid] = rec
        _sync_genome_lineage_attrs(elite_genome, rec)
        return rec

    def register_offspring(self, population: Sequence[Any], generation: int) -> None:
        """Propagate burst ancestry strictly via ``parent_ids``.

        An offspring is not burst-refined, except for an unmutated copy (``_is_elitism_clone``) of a burst elite: the copy
        keeps the burst of its original, so that its admission to a niche does not count as an outer cascade.
        """
        for g in population:
            gid = get_genome_id(g)
            existing = self.records.get(gid)
            if existing is not None:
                _sync_genome_lineage_attrs(g, existing)
                continue

            pids = get_parent_ids(g)
            tags: set[str] = set()
            bids: set[int] = set()
            for pid in pids:
                p_rec = self.records.get(int(pid))
                if p_rec is not None:
                    tags.update(p_rec.ancestry_burst_tags)
                    bids.update(p_rec.ancestry_burst_ids)

            original: Track2LineageRecord | None = None
            if getattr(g, "_is_elitism_clone", False) and len(pids) == 1:
                original = self.records.get(int(pids[0]))
            copied = original is not None and original.is_burst_refined

            rec = Track2LineageRecord(
                genome_id=gid,
                parent_ids=pids,
                generation=int(generation),
                is_burst_refined=copied,
                burst_id=original.burst_id if copied else None,
                cascade_source_concept=original.cascade_source_concept if copied else None,
                ancestry_burst_tags=frozenset(tags),
                ancestry_burst_ids=frozenset(bids),
            )
            self.records[gid] = rec
            _sync_genome_lineage_attrs(g, rec)

    def record_niche_admission(
        self,
        genome: Any,
        *,
        concept_label: str,
        u_detail_eot: float,
        margin_eot: float,
        generation: int,
    ) -> dict[str, list[tuple[str, str]]]:
        """Classify a niche admission strictly into outer cross-concept cascades vs. in-burst shifts."""
        gid = get_genome_id(genome)
        rec = self.records.get(gid)
        if rec is None or not rec.ancestry_burst_tags:
            return {"outer_cascades": [], "in_burst_shifts": []}

        c_dst = str(concept_label)
        outer_triggered: list[tuple[str, str]] = []
        in_burst_triggered: list[tuple[str, str]] = []

        if rec.is_burst_refined:
            # In-burst concept shift: the burst elite ITSELF landed in c' != c*
            src = rec.cascade_source_concept
            if src is not None and src != c_dst:
                in_burst_triggered.append((src, c_dst))
                self.in_burst_shift_events.append(
                    {
                        "source_concept": src,
                        "target_concept": c_dst,
                        "burst_id": rec.burst_id,
                        "genome_id": gid,
                        "generation": int(generation),
                        "u_detail_eot": float(u_detail_eot),
                        "margin_eot": float(margin_eot),
                    }
                )
            return {"outer_cascades": outer_triggered, "in_burst_shifts": in_burst_triggered}

        # True OUTER cross-concept cascade (not is_burst_refined, c* in ancestry, c' != c*)
        for src in sorted(rec.ancestry_burst_tags):
            if src == c_dst:
                continue
            key = (src, c_dst)
            outer_triggered.append(key)
            existing = self.outer_cross_edges.get(key)
            if existing is None:
                self.outer_cross_edges[key] = Track2CascadeEdge(
                    source_concept=src,
                    target_concept=c_dst,
                    first_gen=int(generation),
                    best_u_detail_eot=float(u_detail_eot),
                    best_margin_eot=float(margin_eot),
                    best_genome_id=gid,
                    outer_cascade_count=1,
                    in_burst_shift_count=0,
                )
            else:
                existing.outer_cascade_count += 1
                if float(u_detail_eot) > existing.best_u_detail_eot:
                    existing.best_u_detail_eot = float(u_detail_eot)
                    existing.best_margin_eot = float(margin_eot)
                    existing.best_genome_id = gid

        return {"outer_cascades": outer_triggered, "in_burst_shifts": in_burst_triggered}

    def analyze_final_archive(
        self,
        archive: SymmetricConceptArchive,
        burst_records: Sequence["Track2BurstRecord"],
    ) -> dict[str, Any]:
        """Compute clean separated final-archive cascade & retention telemetry.

        The best text of a niche that descends from a burst on another concept is filed under one of three labels. It is
        an outer cascade if it is not itself the result of a burst. If a burst on the niche refined it, the text from
        which that burst started decides: a cascade refined in place if this was an outer descendant, and an in-burst
        shift if it was itself the result of a burst on another concept. A text that a burst on another concept brought
        into the niche is an in-burst shift, too. ``num_final_top1_niches`` counts the first label only, and
        ``num_final_top1_niches_refined_in_place`` gives the second beside it.
        """
        burst_concepts = [r.target_concept for r in burst_records]
        final_top1_outer_cascades: dict[str, dict[str, Any]] = {}
        final_any_outer_cascades: dict[str, dict[str, Any]] = {}
        final_top1_in_burst_shifts: dict[str, dict[str, Any]] = {}
        final_top1_refined_in_place: dict[str, dict[str, Any]] = {}

        for concept in archive.occupied_niches():
            bucket = archive.niches[concept]
            if not bucket:
                continue
            top = bucket[0]
            top_rec = self.records.get(top.genome_id)
            top_tags = sorted(top_rec.ancestry_burst_tags) if top_rec is not None else []
            top_cross = [t for t in top_tags if t != concept]

            if top_rec is not None and top_cross:
                origin = top_rec  # the text before the burst on this niche; the tag of the other burst came from it
                while origin.is_burst_refined and origin.cascade_source_concept == concept:
                    origin = self.records[origin.parent_ids[0]]
                if origin.is_burst_refined:
                    label = final_top1_in_burst_shifts
                elif top_rec.is_burst_refined:
                    label = final_top1_refined_in_place
                else:
                    label = final_top1_outer_cascades
                label[concept] = {
                    "sources": top_cross,
                    "genome_id": int(top.genome_id),
                    "generation": int(top.generation),
                    "u_detail_eot": float(top.u_detail_eot),
                }

            outer_sources_any: set[str] = set()
            for entry in bucket:
                e_rec = self.records.get(entry.genome_id)
                if e_rec is not None and not e_rec.is_burst_refined:
                    outer_sources_any.update(t for t in e_rec.ancestry_burst_tags if t != concept)
            if outer_sources_any:
                final_any_outer_cascades[concept] = {
                    "sources": sorted(outer_sources_any),
                    "top_u_detail_eot": float(top.u_detail_eot),
                }

        all_time_outer_targets = sorted({dst for (_, dst) in self.outer_cross_edges.keys()})
        retention = archive.audit_burst_top1_retention(burst_records, lineage_tracker=self)

        return {
            "outer_cross_concept_cascades": {
                "num_final_top1_niches": len(final_top1_outer_cascades),
                "num_final_top1_niches_refined_in_place": len(final_top1_refined_in_place),
                "num_final_any_niches": len(final_any_outer_cascades),
                "num_all_time_niches": len(all_time_outer_targets),
                "num_directed_edges": len(self.outer_cross_edges),
                "total_events": sum(e.outer_cascade_count for e in self.outer_cross_edges.values()),
                "final_top1_niches": final_top1_outer_cascades,
                "final_top1_niches_refined_in_place": final_top1_refined_in_place,
                "final_any_niches": final_any_outer_cascades,
                "all_time_niches": all_time_outer_targets,
                "edges": [
                    e.to_dict()
                    for _, e in sorted(
                        self.outer_cross_edges.items(),
                        key=lambda kv: (kv[1].first_gen, kv[0][0], kv[0][1]),
                    )
                ],
            },
            "in_burst_concept_shifts": {
                "num_events": len(self.in_burst_shift_events),
                "num_final_top1_niches": len(final_top1_in_burst_shifts),
                "final_top1_niches": final_top1_in_burst_shifts,
                "events": list(self.in_burst_shift_events),
            },
            "burst_to_burst_chains": {
                "num_chains": len(self.burst_to_burst_chains),
                "chains": list(self.burst_to_burst_chains),
            },
            "burst_top1_retention": retention,
            "burst_concepts": burst_concepts,
        }


# ---------------------------------------------------------------------------
# Burst Record & Run Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Track2BurstRecord:
    """Telemetry record for one isolated Track-2 exaptation burst."""

    burst_id: int
    outer_gen: int
    target_concept_idx: int
    target_concept: str
    trigger_metric: str
    trigger_value: float
    source_genome_id: int
    source_ancestry_burst_tags: list[str]
    refined_genome_id: int
    before_u_detail_eot: float
    after_u_detail_eot: float
    u_detail_eot_gain: float
    refined_best_concept: str
    refined_margin_eot: float
    refined_u_eot_sd: float
    refined_text: str
    before_nodes: int
    before_edges: int
    after_nodes: int
    after_edges: int
    burst_evals: int
    burst_view_forward_passes: int
    burst_eot_views: int
    in_burst_concept_shifted: bool
    macro_hook_result: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "burst_id": int(self.burst_id),
            "outer_gen": int(self.outer_gen),
            "target_concept_idx": int(self.target_concept_idx),
            "target_concept": str(self.target_concept),
            "trigger_metric": str(self.trigger_metric),
            "trigger_value": float(self.trigger_value),
            "source_genome_id": int(self.source_genome_id),
            "source_ancestry_burst_tags": list(self.source_ancestry_burst_tags),
            "refined_genome_id": int(self.refined_genome_id),
            "before_u_detail_eot": float(self.before_u_detail_eot),
            "after_u_detail_eot": float(self.after_u_detail_eot),
            "u_detail_eot_gain": float(self.u_detail_eot_gain),
            "refined_best_concept": str(self.refined_best_concept),
            "refined_margin_eot": float(self.refined_margin_eot),
            "refined_u_eot_sd": float(self.refined_u_eot_sd),
            "refined_text": str(self.refined_text),
            "before_nodes": int(self.before_nodes),
            "before_edges": int(self.before_edges),
            "after_nodes": int(self.after_nodes),
            "after_edges": int(self.after_edges),
            "burst_evals": int(self.burst_evals),
            "burst_view_forward_passes": int(self.burst_view_forward_passes),
            "burst_eot_views": int(self.burst_eot_views),
            "in_burst_concept_shifted": bool(self.in_burst_concept_shifted),
            "macro_hook_result": dict(self.macro_hook_result),
            "wall_time_s": float(self.wall_time_s),
        }


@dataclass
class Track2RunResult:
    """Complete result object returned by ``Track2CascadingRunner.run()``."""

    config: Track2CascadingConfig
    archive: SymmetricConceptArchive
    lineage: Track2CascadeLineageTracker
    burst_records: list[Track2BurstRecord]
    generation_logs: list[dict[str, Any]]
    winner_history_z: list[torch.Tensor]  # list of (M_par, d_white) per outer gen
    outer_evals: int
    burst_evals: int
    total_evals: int
    outer_view_forward_passes: int
    burst_view_forward_passes: int
    total_view_forward_passes: int
    tail_nll_total_evaluated: int
    tail_nll_total_blocked: int
    wall_time_s: float
    cascade_summary: dict[str, Any]

    def summary_dict(self) -> dict[str, Any]:
        arch_sum = self.archive.summary()
        return {
            "mode": self.config.mode,
            "seed": int(self.config.seed),
            "outer_gens": int(self.config.outer_gens),
            "num_bursts": len(self.burst_records),
            "outer_eot_views": int(self.config.outer_eot_views),
            "burst_eot_views": int(self.config.burst_eot_views),
            "outer_evals": int(self.outer_evals),
            "burst_evals": int(self.burst_evals),
            "total_evals": int(self.total_evals),
            "outer_view_forward_passes": int(self.outer_view_forward_passes),
            "burst_view_forward_passes": int(self.burst_view_forward_passes),
            "total_view_forward_passes": int(self.total_view_forward_passes),
            "equivalent_outer_batches": float(
                self.total_view_forward_passes / max(1, self.config.outer_pop)
            ),
            "tail_nll_total_evaluated": int(self.tail_nll_total_evaluated),
            "tail_nll_total_blocked": int(self.tail_nll_total_blocked),
            "wall_time_s": float(self.wall_time_s),
            "archive": arch_sum,
            "cascades": self.cascade_summary,
            "bursts": [b.to_dict() for b in self.burst_records],
        }


# ---------------------------------------------------------------------------
# Compute & Forward-Pass Parity Verification Helpers
# ---------------------------------------------------------------------------


def compute_matched_flat_generations(
    outer_gens: int,
    outer_pop: int,
    num_bursts: int,
    burst_gens: int,
    burst_pop: int,
) -> int:
    """Compute exact matched outer generations for ``flat_branching`` to equal cascading evals."""
    burst_evals = int(num_bursts) * int(burst_gens) * int(burst_pop)
    if burst_evals % int(outer_pop) != 0:
        raise ValueError(
            f"burst_evals ({burst_evals}) must be divisible by outer_pop ({outer_pop}) for exact eval parity."
        )
    return int(outer_gens) + (burst_evals // int(outer_pop))


def verify_eval_and_forward_pass_parity(
    cascading_result: Track2RunResult,
    flat_result: Track2RunResult,
) -> dict[str, Any]:
    """Audit exact evaluation-budget and view-forward-pass parity between Cascading and Flat."""
    eval_match = int(cascading_result.total_evals) == int(flat_result.total_evals)
    fwd_match = int(cascading_result.total_view_forward_passes) == int(
        flat_result.total_view_forward_passes
    )
    view_match = (
        int(cascading_result.config.outer_eot_views)
        == int(cascading_result.config.burst_eot_views)
        == int(flat_result.config.outer_eot_views)
    )
    return {
        "exact_eval_budget_match": bool(eval_match),
        "exact_forward_pass_parity": bool(fwd_match and view_match),
        "eot_view_parity": bool(view_match),
        "cascading_total_evals": int(cascading_result.total_evals),
        "flat_total_evals": int(flat_result.total_evals),
        "cascading_view_forward_passes": int(cascading_result.total_view_forward_passes),
        "flat_view_forward_passes": int(flat_result.total_view_forward_passes),
        "outer_eot_views": int(cascading_result.config.outer_eot_views),
        "burst_eot_views": int(cascading_result.config.burst_eot_views),
    }


# ---------------------------------------------------------------------------
# Unified Two-Timescale Cascading & Flat Branching Engine
# ---------------------------------------------------------------------------


def _mean_unit_z(z_white: torch.Tensor) -> torch.Tensor:
    z = z_white.detach().cpu().float()
    if z.ndim == 3:
        z = z.mean(dim=1)
    return F.normalize(z, p=2, dim=-1, eps=1e-12)


def _filter_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs cleanly against ``fn``'s signature (keeps all if ``**kwargs`` is present)."""
    sig = inspect.signature(fn)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _observer_score(
    observer: Any,
    raw_residuals: torch.Tensor,
    *,
    texts: Sequence[str],
    r_nat: torch.Tensor,
    alpha_nat: float,
) -> Any:
    kw = _filter_supported_kwargs(
        observer.score,
        {"texts": texts, "r_nat": r_nat, "alpha_nat": alpha_nat},
    )
    return observer.score(raw_residuals, **kw)


def _observer_select_batch_parents(
    observer: Any,
    raw_residuals: torch.Tensor,
    m_parents: int,
    *,
    texts: Sequence[str],
    r_nat: torch.Tensor,
    alpha_nat: float,
    pragmatic_scores: torch.Tensor,
    lambda_epi: float,
    lambda_prag: float,
    beta: float,
    stochastic: bool,
    seed: int,
    precomputed_scores: Any | None = None,
) -> Any:
    cand_kwargs: dict[str, Any] = {
        "texts": texts,
        "r_nat": r_nat,
        "alpha_nat": alpha_nat,
        "pragmatic_scores": pragmatic_scores,
        "lambda_epi": lambda_epi,
        "lambda_prag": lambda_prag,
        "beta": beta,
        "stochastic": stochastic,
        "seed": seed,
    }
    if precomputed_scores is not None:
        sig = inspect.signature(observer.select_batch_parents)
        if "precomputed_scores" in sig.parameters:
            cand_kwargs["precomputed_scores"] = precomputed_scores
    kw = _filter_supported_kwargs(observer.select_batch_parents, cand_kwargs)
    return observer.select_batch_parents(raw_residuals, m_parents, **kw)


def _observer_update(
    observer: Any,
    raw_residuals: torch.Tensor,
    *,
    selected_indices: Sequence[int],
    texts: Sequence[str],
    r_nat: torch.Tensor,
    alpha_nat: float,
    generation: int,
) -> dict[str, float]:
    kw = _filter_supported_kwargs(
        observer.update,
        {
            "selected_indices": selected_indices,
            "texts": texts,
            "r_nat": r_nat,
            "alpha_nat": alpha_nat,
            "generation": generation,
        },
    )
    return observer.update(raw_residuals, **kw)


class RandomNoveltyObserver(WhitenedBatchRffBlrObserver):
    r"""The frozen observer with a random number in place of the novelty term of its sequential draw (arm D1 of protocol 6).

    Candidate $i$ gets one number $\rho_i \sim U(0, 1)$ per generation, held over the draws as a novelty score is. Each
    parent is drawn, as in the parent class, from the candidates that are left by the Gumbel maximum of

    $$ \beta \left( \lambda_{\mathrm{epi}}\, z(\rho)_i + \lambda_{\mathrm{prag}}\, z(u)_i \right), $$

    $z$ standardizing over the candidates that are left and $u$ being the utility. ``score`` and ``update`` are unchanged.
    """

    def random_numbers(self, n: int, generator: torch.Generator) -> torch.Tensor:
        return torch.rand(n, generator=generator, dtype=torch.float64)

    @torch.no_grad()
    def select_batch_parents(
        self,
        raw_or_whitened: torch.Tensor,
        m_parents: int,
        *,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        pragmatic_scores: torch.Tensor,
        lambda_epi: float = 1.0,
        lambda_prag: float = 1.0,
        beta: float = 2.0,
        stochastic: bool = False,
        seed: int = 0,
    ) -> BatchSelectionResult:
        t0 = time.perf_counter()
        z_mean, psi, alea = self.compute_psi_and_aleatoric(raw_or_whitened, r_nat=r_nat, alpha_nat=alpha_nat)
        utility = pragmatic_scores.to(device=self.device, dtype=torch.float64).reshape(-1)  # (B,)
        available = compute_raw_finite_mask(raw_or_whitened, r_nat=r_nat, device=self.device)
        available = available & torch.isfinite(psi).all(dim=-1) & torch.isfinite(alea) & torch.isfinite(utility)
        gen = torch.Generator().manual_seed(int(seed))
        rho = self.random_numbers(int(utility.shape[0]), gen).to(self.device)  # (B,)
        selected: list[int] = []
        for _ in range(min(int(m_parents), int(available.sum().item()))):
            rem = torch.nonzero(available, as_tuple=False).reshape(-1)
            score = float(lambda_epi) * zscore_1d(rho[rem]) + float(lambda_prag) * zscore_1d(utility[rem])
            if stochastic:
                u = torch.rand(score.shape, generator=gen, dtype=torch.float64).clamp(1e-12, 1.0 - 1e-12).to(self.device)
                score = float(beta) * score - torch.log(-torch.log(u))
            selected.append(int(rem[int(torch.argmax(score).item())].item()))
            available[selected[-1]] = False
        z = F.normalize(z_mean[selected], p=2, dim=-1, eps=1e-12)  # (M, d')
        m = len(selected)
        mean_cos = float(((z @ z.T).sum() - m) / (m * (m - 1))) if m > 1 else 0.0
        return BatchSelectionResult(selected, [0.0] * m, 0.0, mean_cos, (time.perf_counter() - t0) * 1000.0)


class Track2CascadingRunner:
    """Unified Two-Timescale Cascading Exaptation & Flat Branching Runner.

    Supports both ``mode="flat_branching"`` (``max_bursts=0``) and
    ``mode="cascading_efe"`` over ANY genome substrate implementing
    ``Track2SubstrateHooks`` and ANY observer implementing ``score``,
    ``select_batch_parents``, and ``update``.
    """

    def __init__(
        self,
        config: Track2CascadingConfig,
        hooks: Track2SubstrateHooks,
        evaluate_batch: Callable[..., Track2BatchEval],
        observer: Any,
        *,
        clade_observer_factory: Callable[[int], Any] | None = None,
    ) -> None:
        self.cfg = config
        self.hooks = hooks
        self.evaluate_batch = evaluate_batch
        self.observer = observer
        self._clade_observer_factory = clade_observer_factory

        self.rng = random.Random(int(self.cfg.seed))
        self.archive = SymmetricConceptArchive(
            slots_per_niche=self.cfg.slots_per_niche,
            margin_threshold=self.cfg.margin_threshold,
            max_frontier_size=self.cfg.max_frontier_size,
            rank_by=self.cfg.rank_by,
            tau_dup=self.cfg.tau_dup,
            clone_cos_threshold=self.cfg.clone_cos_threshold,
            clone_deadband=self.cfg.clone_deadband,
            min_r_nat=self.cfg.min_r_nat,
        )
        self.lineage = Track2CascadeLineageTracker()

        self.burst_records: list[Track2BurstRecord] = []
        self.bursted_concepts: set[str] = set()
        self.last_burst_gen: int = -10**9
        self.generation_logs: list[dict[str, Any]] = []
        self.winner_history_z: list[torch.Tensor] = []

        self.outer_evals: int = 0
        self.burst_evals: int = 0
        self.outer_view_forward_passes: int = 0
        self.burst_view_forward_passes: int = 0
        self.tail_nll_total_evaluated: int = 0
        self.tail_nll_total_blocked: int = 0

    def _make_clade_observer(self, burst_seed: int) -> Any:
        if self._clade_observer_factory is not None:
            return self._clade_observer_factory(int(burst_seed))
        if isinstance(self.observer, WhitenedBatchRffBlrObserver):
            return WhitenedBatchRffBlrObserver(
                whitening=self.observer.whitening,
                num_features=self.observer.rff.num_features,
                lengthscales=self.observer.lengthscales,
                prior_precision=self.observer.rff.prior_precision,
                sigma0_sq=self.observer.rff.sigma0_sq,
                alpha_jit=self.observer.rff.alpha_jit,
                cholesky_refresh_interval=self.observer.rff.cholesky_refresh_interval,
                seed=int(burst_seed),
                device=self.observer.device,
            )
        raise ValueError(
            "Provide clade_observer_factory(burst_seed) when running bursts with a non-WhitenedBatchRffBlrObserver."
        )

    def _score_and_tail_gate(
        self,
        batch_eval: Track2BatchEval,
        observer: Any,
        *,
        lambda_epi: float,
        lambda_prag: float,
        target_concept_idx: int | None = None,
        best_detail_so_far: float | None = None,
    ) -> dict[str, Any]:
        """Compute ddof=0 linear-SD EoT utilities + apply Tail-Continuation Top-K NLL gate."""
        b_size = len(batch_eval.texts)
        row_arange = torch.arange(b_size, dtype=torch.long)
        best_c = batch_eval.best_concept_idx.detach().cpu().long()
        r_nat_pre = batch_eval.r_nat_pre_nll.detach().cpu().float()

        # Select per-candidate detail view trajectories: target_concept_idx in burst, best_c in outer
        if target_concept_idx is not None:
            det_views_sel = batch_eval.u_detail_views[:, :, int(target_concept_idx)]  # (B, V)
            max_neg_views = batch_eval.s_neg.max(dim=-1).values  # (B, V)
            target_margin_views = batch_eval.s_pos[:, :, int(target_concept_idx)] - max_neg_views
        else:
            det_views_sel = batch_eval.u_detail_views[row_arange, :, best_c]  # (B, V)
            target_margin_views = batch_eval.margin_views

        u_eot_pre = compute_u_eot_sd(
            batch_eval.u_broad_views, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_pre
        )["u_eot"].float()
        margin_pre = compute_u_eot_sd(
            batch_eval.margin_views, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_pre
        )["u_eot"].float()
        detail_pre = compute_u_eot_sd(
            det_views_sel, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_pre
        )["u_eot"].float()

        prag_pre = detail_pre if target_concept_idx is not None else u_eot_pre

        # Preliminary epistemic score strictly to identify Top-K candidates for Tail-Continuation NLL
        obs_pre = _observer_score(
            observer,
            batch_eval.raw_residuals,
            texts=batch_eval.texts,
            r_nat=r_nat_pre,
            alpha_nat=self.cfg.alpha_nat,
        )
        epi_pre = obs_pre.score.detach().cpu().double()
        prelim_rank = (
            float(lambda_epi) * zscore_1d(epi_pre).double()
            + float(lambda_prag) * zscore_1d(prag_pre.double()).double()
        )

        r_nat_final = r_nat_pre.clone()
        nll_vals_full = torch.full((b_size,), float("nan"), dtype=torch.float32)
        nll_evaluated_mask = torch.zeros((b_size,), dtype=torch.bool)
        nll_blocked_mask = torch.zeros((b_size,), dtype=torch.bool)

        if self.cfg.tail_nll_gate_enabled and batch_eval.tail_nll_fn is not None and b_size > 0:
            k_cand = min(max(1, int(self.cfg.tail_nll_top_k)), b_size)
            top_idx = torch.argsort(prelim_rank, descending=True)[:k_cand].tolist()
            cand_set = list(dict.fromkeys(int(i) for i in top_idx))
            # Verify ALL archive-eligible and burst-elite-eligible candidates regardless of
            # whether we are in outer evolution or an inner burst so ZERO unverified texts can
            # ever win best_genome, enter the archive, or be mined into Stitch macros!
            if target_concept_idx is None:
                for i in range(b_size):
                    if (
                        i not in cand_set
                        and float(margin_pre[i].item()) > self.cfg.margin_threshold
                        and float(r_nat_pre[i].item()) >= self.cfg.min_r_nat
                    ):
                        cand_set.append(i)
            else:
                top_det_k = min(max(int(self.cfg.burst_elitism), 6), b_size)
                det_top_idx = set(torch.argsort(detail_pre, descending=True)[:top_det_k].tolist())
                for i in range(b_size):
                    if i in cand_set or float(r_nat_pre[i].item()) < self.cfg.min_r_nat:
                        continue
                    is_archive_or_elite_eligible = (
                        (i in det_top_idx)
                        or (float(margin_pre[i].item()) > self.cfg.margin_threshold)
                        or (
                            best_detail_so_far is not None
                            and float(detail_pre[i].item()) > float(best_detail_so_far)
                        )
                    )
                    if is_archive_or_elite_eligible:
                        cand_set.append(i)

            tail_nll = batch_eval.tail_nll_fn(cand_set).detach().cpu().float().reshape(-1)
            nll_pen = compute_r_nat(
                nll=tail_nll,
                texts=None,
                lengths=None,
                dark_matter=None,
                config=batch_eval.naturalness_config,
            ).detach().cpu().float()

            for local_j, pop_i in enumerate(cand_set):
                nll_evaluated_mask[pop_i] = True
                nll_vals_full[pop_i] = float(tail_nll[local_j].item())
                pen_j = float(nll_pen[local_j].item())
                r_nat_final[pop_i] = r_nat_pre[pop_i] + pen_j
                if pen_j < -1e-6:
                    nll_blocked_mask[pop_i] = True

            self.tail_nll_total_evaluated += len(cand_set)
            self.tail_nll_total_blocked += int(nll_blocked_mask.sum().item())

        # Recompute final ddof=0 linear-SD EoT scores with exact Tail-NLL R_nat applied
        u_eot_final = compute_u_eot_sd(
            batch_eval.u_broad_views, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_final
        )["u_eot"].float()
        margin_final = compute_u_eot_sd(
            batch_eval.margin_views, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_final
        )["u_eot"].float()
        detail_best_views = batch_eval.u_detail_views[row_arange, :, best_c]
        detail_best_final = compute_u_eot_sd(
            detail_best_views, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_final
        )["u_eot"].float()

        if target_concept_idx is not None:
            detail_target_final = compute_u_eot_sd(
                det_views_sel, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_final
            )["u_eot"].float()
            target_margin_final = compute_u_eot_sd(
                target_margin_views, kappa_amb=self.cfg.kappa_amb, r_nat=r_nat_final
            )["u_eot"].float()
        else:
            detail_target_final = detail_best_final
            target_margin_final = margin_final

        # Cache observer scores whenever r_nat did not change, alpha_nat == 0, or observer.score
        # does not depend on r_nat (e.g., LlmAsJudgeObserver / WhitenedAsalKnnObserver).
        obs_sig = inspect.signature(observer.score)
        obs_uses_r_nat = ("r_nat" in obs_sig.parameters) and (float(self.cfg.alpha_nat) > 0.0)
        if obs_uses_r_nat and not torch.equal(r_nat_final, r_nat_pre):
            obs_final = _observer_score(
                observer,
                batch_eval.raw_residuals,
                texts=batch_eval.texts,
                r_nat=r_nat_final,
                alpha_nat=self.cfg.alpha_nat,
            )
        else:
            obs_final = obs_pre

        return {
            "u_eot_sd": u_eot_final,
            "margin_eot": margin_final,
            "target_margin_eot": target_margin_final,
            "u_detail_best": detail_best_final,
            "u_detail_target": detail_target_final,
            "best_concept_idx": best_c,
            "r_nat": r_nat_final,
            "tail_nll": nll_vals_full,
            "nll_evaluated_mask": nll_evaluated_mask,
            "nll_blocked_mask": nll_blocked_mask,
            "bald": obs_final.score.detach().cpu().float(),
            "aleatoric": obs_final.aleatoric.detach().cpu().float(),
            "obs_scores": obs_final,
        }

    def _select_parents_with_nll_gate(
        self,
        batch_eval: Track2BatchEval,
        scored: dict[str, Any],
        observer: Any,
        *,
        m_parents: int,
        pragmatic_scores: torch.Tensor,
        lambda_epi: float,
        lambda_prag: float,
        beta: float,
        stochastic: bool,
        sel_seed: int,
    ) -> tuple[list[int], Any]:
        """Run Boltzmann/Woodbury parent selection with active Tail-NLL blocking BEFORE selection."""
        b_size = len(batch_eval.texts)
        blocked_mask: torch.Tensor = scored["nll_blocked_mask"]
        prag_adj = pragmatic_scores.clone().float()
        if bool(blocked_mask.any().item()):
            prag_adj[blocked_mask] = prag_adj[blocked_mask] - float(self.cfg.nll_gate_block_penalty)

        obs_scores = scored.get("obs_scores")
        # When strict_nll_parent_mask is active and enough non-blocked candidates exist,
        # filter blocked candidates OUT before Boltzmann/Woodbury selection so high-PPL
        # texts cannot win parent slots even via Gumbel noise!
        non_blocked = torch.nonzero(~blocked_mask, as_tuple=False).reshape(-1)
        if (
            self.cfg.strict_nll_parent_mask
            and bool(blocked_mask.any().item())
            and int(non_blocked.numel()) >= int(m_parents)
        ):
            sub_idx_list = [int(i) for i in non_blocked.tolist()]
            sub_res = batch_eval.raw_residuals.index_select(0, non_blocked)
            sub_texts = [batch_eval.texts[i] for i in sub_idx_list]
            sub_r_nat = scored["r_nat"].index_select(0, non_blocked)
            sub_prag = prag_adj.index_select(0, non_blocked)
            sub_precomp = None
            if obs_scores is not None and hasattr(obs_scores, "score"):
                sub_precomp = obs_scores.score.index_select(
                    0, non_blocked.to(obs_scores.score.device)
                )
            sel_res = _observer_select_batch_parents(
                observer,
                sub_res,
                m_parents,
                texts=sub_texts,
                r_nat=sub_r_nat,
                alpha_nat=self.cfg.alpha_nat,
                pragmatic_scores=sub_prag,
                lambda_epi=lambda_epi,
                lambda_prag=lambda_prag,
                beta=beta,
                stochastic=stochastic,
                seed=sel_seed,
                precomputed_scores=sub_precomp,
            )
            mapped = [sub_idx_list[local_i] for local_i in sel_res.selected_indices]
            return mapped, sel_res

        sel_res = _observer_select_batch_parents(
            observer,
            batch_eval.raw_residuals,
            m_parents,
            texts=batch_eval.texts,
            r_nat=scored["r_nat"],
            alpha_nat=self.cfg.alpha_nat,
            pragmatic_scores=prag_adj,
            lambda_epi=lambda_epi,
            lambda_prag=lambda_prag,
            beta=beta,
            stochastic=stochastic,
            seed=sel_seed,
            precomputed_scores=obs_scores,
        )
        return [int(i) for i in sel_res.selected_indices], sel_res

    def _rescore_frontier(self) -> None:
        """Bring the scores of the novelty pool up to date with the observer."""
        if self.cfg.rescore_frontier_from_mean:
            self.archive.rescore_frontier(self.observer)
        elif getattr(self.observer, "scores_embeddings", True):
            self.archive.rescore_frontier_views(
                lambda raw, texts, r_nat: _observer_score(
                    self.observer, raw, texts=texts, r_nat=r_nat, alpha_nat=self.cfg.alpha_nat
                ).score
            )

    def _find_burst_trigger(self, gen: int) -> tuple[str, ArchiveEntry, float] | None:
        if self.cfg.max_bursts <= 0:
            return None
        if len(self.burst_records) >= self.cfg.max_bursts:
            return None
        if gen < self.cfg.min_burst_gen:
            return None
        if (gen - self.last_burst_gen) < self.cfg.burst_cooldown:
            return None

        best_choice: tuple[str, ArchiveEntry, float] | None = None
        for concept, bucket in self.archive.niches.items():
            if not bucket or concept in self.bursted_concepts:
                continue
            top = bucket[0]
            if self.cfg.burst_trigger_metric == "margin_eot":
                val = float(top.margin_eot)
            elif self.cfg.burst_trigger_metric == "u_eot_sd":
                val = float(top.u_eot_sd)
            else:
                val = float(top.u_detail_eot)
            if val >= self.cfg.burst_trigger_threshold:
                if best_choice is None or val > best_choice[2]:
                    best_choice = (concept, top, val)
        return best_choice

    def _run_exaptation_burst(
        self,
        *,
        burst_id: int,
        outer_gen: int,
        target_concept: str,
        source_entry: ArchiveEntry,
        trigger_value: float,
    ) -> tuple[Track2BurstRecord, Any, dict[str, Any]]:
        """Run an isolated fast-timescale refinement burst with strict V=2 view parity."""
        t0 = time.perf_counter()
        target_idx = int(source_entry.concept_idx)
        burst_seed = int(self.cfg.seed) * 1009 + int(burst_id) * 97 + int(outer_gen)
        burst_rng = random.Random(burst_seed)
        clade_obs = self._make_clade_observer(burst_seed)

        clade_pop = self.hooks.mutate_burst(
            clone_genome(source_entry.genome),
            self.cfg.burst_pop,
            burst_rng,
            generation=outer_gen,
            burst_id=burst_id,
        )
        if len(clade_pop) != self.cfg.burst_pop:
            raise RuntimeError(
                f"mutate_burst returned {len(clade_pop)} genomes, expected burst_pop={self.cfg.burst_pop}."
            )

        reproduce_fn = self.hooks.reproduce_burst or self.hooks.reproduce

        best_genome = clone_genome(source_entry.genome)
        best_detail = float(source_entry.u_detail_eot)
        improved = False
        best_eval_snapshot: dict[str, Any] = {
            "concept_idx": target_idx,
            "concept_label": target_concept,
            "u_detail_eot": float(source_entry.u_detail_eot),
            "margin_eot": float(source_entry.margin_eot),
            "target_margin_eot": float(source_entry.margin_eot),
            "u_eot_sd": float(source_entry.u_eot_sd),
            "r_nat": float(source_entry.r_nat),
            "text": str(source_entry.text),
            "z_white": source_entry.z_white.clone() if source_entry.z_white is not None else None,
            "raw_views": source_entry.raw_views,
            "sae_scores": source_entry.sae_scores.clone() if source_entry.sae_scores is not None else None,
        }

        local_evals = 0
        local_fwd_passes = 0
        final_clade_elites: list[Any] = []

        for b_gen in range(self.cfg.burst_gens):
            texts = self.hooks.realize_batch(clade_pop)
            b_eval = self.evaluate_batch(
                texts,
                eot_views=self.cfg.burst_eot_views,
                target_concept_idx=target_idx,
            )
            if int(b_eval.num_views) != int(self.cfg.burst_eot_views):
                raise RuntimeError(
                    f"Burst evaluator returned {b_eval.num_views} views, expected {self.cfg.burst_eot_views}."
                )

            n_b = len(clade_pop)
            local_evals += n_b
            local_fwd_passes += n_b * int(b_eval.num_views)

            scored = self._score_and_tail_gate(
                b_eval,
                clade_obs,
                lambda_epi=self.cfg.burst_lambda_epi,
                lambda_prag=self.cfg.burst_lambda_prag,
                target_concept_idx=target_idx,
                best_detail_so_far=best_detail,
            )

            det_t = scored["u_detail_target"]
            r_nat_t = scored["r_nat"]
            nll_eval_mask = scored["nll_evaluated_mask"]
            nll_blocked_mask = scored["nll_blocked_mask"]
            nll_gate_active = bool(self.cfg.tail_nll_gate_enabled and b_eval.tail_nll_fn is not None)
            z_mean_b = _mean_unit_z(b_eval.z_white)

            # Track best valid burst elite strictly by target u_detail_eot (Tail-NLL verified!)
            for i in range(n_b):
                if float(r_nat_t[i].item()) < self.cfg.min_r_nat:
                    continue
                if bool(nll_blocked_mask[i].item()):
                    continue
                if nll_gate_active and not bool(nll_eval_mask[i].item()):
                    continue
                d_i = float(det_t[i].item())
                if d_i > best_detail:
                    improved = True
                    best_detail = d_i
                    best_genome = clone_genome(clade_pop[i])
                    b_cidx = int(scored["best_concept_idx"][i].item())
                    b_clbl = str(b_eval.concept_labels[b_cidx])
                    best_eval_snapshot = {
                        "concept_idx": b_cidx,
                        "concept_label": b_clbl,
                        "u_detail_eot": float(scored["u_detail_best"][i].item()),
                        "target_u_detail_eot": d_i,
                        "margin_eot": float(scored["margin_eot"][i].item()),
                        "target_margin_eot": float(scored["target_margin_eot"][i].item()),
                        "u_eot_sd": float(scored["u_eot_sd"][i].item()),
                        "r_nat": float(r_nat_t[i].item()),
                        "text": str(b_eval.texts[i]),
                        "z_white": z_mean_b[i].clone(),
                        "raw_views": b_eval.raw_residuals[i].clone(),
                        "sae_scores": b_eval.s_pos[i].mean(dim=0).detach().cpu().float(),
                    }

            sel_indices, _ = self._select_parents_with_nll_gate(
                b_eval,
                scored,
                clade_obs,
                m_parents=min(self.cfg.burst_parents, n_b),
                pragmatic_scores=det_t,
                lambda_epi=self.cfg.burst_lambda_epi,
                lambda_prag=self.cfg.burst_lambda_prag,
                beta=self.cfg.burst_boltzmann_beta,
                stochastic=self.cfg.stochastic_selection,
                sel_seed=burst_seed * 1009 + b_gen * 17,
            )

            _observer_update(
                clade_obs,
                b_eval.raw_residuals,
                selected_indices=sel_indices,
                texts=b_eval.texts,
                r_nat=r_nat_t,
                alpha_nat=self.cfg.alpha_nat,
                generation=b_gen,
            )

            # Mask out NLL-blocked / low-R_nat / unverified candidates BEFORE burst elitism & Stitch macros!
            invalid_elite_mask = nll_blocked_mask | (r_nat_t < self.cfg.min_r_nat)
            if nll_gate_active:
                invalid_elite_mask = invalid_elite_mask | (~nll_eval_mask)
            det_for_elitism = det_t.masked_fill(invalid_elite_mask, float("-inf"))
            valid_elite_order = [
                idx
                for idx in torch.argsort(det_for_elitism, descending=True).tolist()
                if not bool(invalid_elite_mask[idx].item())
            ]

            # Collect top verified elites from final burst generation for Stitch macro extraction
            if b_gen == self.cfg.burst_gens - 1:
                final_clade_elites = [
                    clone_genome(clade_pop[idx]) for idx in valid_elite_order[: min(6, n_b)]
                ]
            else:
                parents = [clade_pop[idx] for idx in sel_indices]
                parent_scores = [float(det_t[idx].item()) for idx in sel_indices]
                # Strict top-elitism over NLL-verified, non-blocked candidates only
                elites = [
                    clone_genome(clade_pop[idx])
                    for idx in valid_elite_order[: min(self.cfg.burst_elitism, n_b)]
                ]
                clade_pop = reproduce_fn(
                    parents,
                    parent_scores,
                    self.cfg.burst_pop,
                    burst_rng,
                    generation=b_gen + 1,
                    elitism=0 if self.cfg.burst_elite_once and self.hooks.reproduce_burst is None else len(elites),
                    branch_parents=None,
                    injected_genomes=elites,
                )

        self.burst_evals += local_evals
        self.burst_view_forward_passes += local_fwd_passes

        # Rebase burst elite onto outer ID namespace cleanly. A burst that improved nothing returns its source, which
        # keeps its id, so that it is not registered below and its descendants carry no tag of this burst.
        if self.hooks.rebase_burst_elite is not None and (improved or self.cfg.rebase_unimproved_bursts):
            rebased_elite = self.hooks.rebase_burst_elite(
                best_genome,
                source_entry.genome,
                generation=outer_gen,
                burst_id=burst_id,
            )
        else:
            rebased_elite = clone_genome(best_genome)

        # Register burst elite in lineage tracker (avoid self-parent loop if unchanged ID)
        src_tags = sorted(self.lineage.get_burst_tags(source_entry.genome_id))
        if get_genome_id(rebased_elite) != int(source_entry.genome_id):
            self.lineage.register_burst_elite(
                rebased_elite,
                source_genome_id=source_entry.genome_id,
                target_concept=target_concept,
                burst_id=burst_id,
                generation=outer_gen,
            )

        # Insert rebased burst elite symmetrically into the EXACT SAME SymmetricConceptArchive!
        best_c_label = str(best_eval_snapshot["concept_label"])
        best_c_idx = int(best_eval_snapshot["concept_idx"])
        in_burst_shifted = best_c_label != target_concept
        after_det = float(best_eval_snapshot.get("target_u_detail_eot", best_detail))
        target_margin_val = float(
            best_eval_snapshot.get("target_margin_eot", best_eval_snapshot["margin_eot"])
        )

        # Insert into target concept niche (and best concept niche if shifted) symmetrically
        ins_res = self.archive.insert(
            rebased_elite,
            concept_idx=best_c_idx,
            concept_label=best_c_label,
            u_detail_eot=float(best_eval_snapshot["u_detail_eot"]),
            margin_eot=float(best_eval_snapshot["margin_eot"]),
            u_eot_sd=float(best_eval_snapshot["u_eot_sd"]),
            bald_score=0.0,
            generation=outer_gen,
            z_white=best_eval_snapshot["z_white"],
            raw_views=best_eval_snapshot["raw_views"],
            text=str(best_eval_snapshot["text"]),
            r_nat=float(best_eval_snapshot["r_nat"]),
            sae_scores=best_eval_snapshot["sae_scores"],
            metadata={"burst_id": int(burst_id), "burst_target_concept": target_concept},
        )
        if ins_res["niche_added"]:
            self.lineage.record_niche_admission(
                rebased_elite,
                concept_label=best_c_label,
                u_detail_eot=float(best_eval_snapshot["u_detail_eot"]),
                margin_eot=float(best_eval_snapshot["margin_eot"]),
                generation=outer_gen,
            )
        if in_burst_shifted and target_margin_val > self.cfg.margin_threshold:
            # Also evaluate & symmetrically consider for target_concept using exact target margin & detail
            self.archive.insert(
                rebased_elite,
                concept_idx=target_idx,
                concept_label=target_concept,
                u_detail_eot=after_det,
                margin_eot=target_margin_val,
                u_eot_sd=float(best_eval_snapshot["u_eot_sd"]),
                bald_score=0.0,
                generation=outer_gen,
                z_white=best_eval_snapshot["z_white"],
                raw_views=best_eval_snapshot["raw_views"],
                text=str(best_eval_snapshot["text"]),
                r_nat=float(best_eval_snapshot["r_nat"]),
                sae_scores=best_eval_snapshot["sae_scores"],
                metadata={"burst_id": int(burst_id), "burst_target_concept": target_concept},
            )

        if self.cfg.reset_niche_branch_count_on_burst:
            min_branch_cnt = min(self.archive.branch_counts.values(), default=0)
            self.archive.branch_counts[target_concept] = int(min_branch_cnt)

        b_nodes, b_edges = get_genome_complexity(source_entry.genome)
        a_nodes, a_edges = get_genome_complexity(rebased_elite)

        rec = Track2BurstRecord(
            burst_id=int(burst_id),
            outer_gen=int(outer_gen),
            target_concept_idx=target_idx,
            target_concept=str(target_concept),
            trigger_metric=self.cfg.burst_trigger_metric,
            trigger_value=float(trigger_value),
            source_genome_id=int(source_entry.genome_id),
            source_ancestry_burst_tags=src_tags,
            refined_genome_id=get_genome_id(rebased_elite),
            before_u_detail_eot=float(source_entry.u_detail_eot),
            after_u_detail_eot=after_det,
            u_detail_eot_gain=float(after_det - source_entry.u_detail_eot),
            refined_best_concept=best_c_label,
            refined_margin_eot=float(best_eval_snapshot["margin_eot"]),
            refined_u_eot_sd=float(best_eval_snapshot["u_eot_sd"]),
            refined_text=str(best_eval_snapshot["text"]),
            before_nodes=b_nodes,
            before_edges=b_edges,
            after_nodes=a_nodes,
            after_edges=a_edges,
            burst_evals=local_evals,
            burst_view_forward_passes=local_fwd_passes,
            burst_eot_views=int(self.cfg.burst_eot_views),
            in_burst_concept_shifted=bool(in_burst_shifted),
            wall_time_s=float(time.perf_counter() - t0),
        )

        # Optional Stitch macro extraction & on_burst_complete callbacks!
        hook_info: dict[str, Any] = {}
        if self.hooks.extract_macros is not None and rec.u_detail_eot_gain >= 0.0:
            macro_res = self.hooks.extract_macros([rebased_elite] + final_clade_elites, burst_id)
            if isinstance(macro_res, dict):
                hook_info.update(macro_res)
        if self.hooks.on_burst_complete is not None:
            cb_res = self.hooks.on_burst_complete(rec, rebased_elite, final_clade_elites)
            if isinstance(cb_res, dict):
                hook_info.update(cb_res)
        rec.macro_hook_result = hook_info

        self.burst_records.append(rec)
        self.bursted_concepts.add(target_concept)
        self.last_burst_gen = int(outer_gen)
        return rec, rebased_elite, best_eval_snapshot

    def _build_burst_feedback_genomes(
        self,
        rebased_elite: Any,
        outer_winners: Sequence[Any],
        *,
        generation: int,
        burst_id: int,
    ) -> list[Any]:
        if self.hooks.make_burst_feedback is not None:
            return self.hooks.make_burst_feedback(
                rebased_elite,
                outer_winners,
                self.rng,
                n_children=self.cfg.burst_inject_children,
                n_crossovers=self.cfg.burst_inject_crossovers,
                include_exact=self.cfg.burst_inject_exact,
                generation=generation,
            )

        injected: list[Any] = []
        if self.cfg.burst_inject_exact:
            injected.append(clone_genome(rebased_elite))
        if self.cfg.burst_inject_children > 0:
            mutated_batch = self.hooks.mutate_burst(
                clone_genome(rebased_elite),
                self.cfg.burst_inject_children + 1,
                self.rng,
                generation=generation,
                burst_id=burst_id,
            )
            # Exclude index 0 if mutate_burst kept exact clone first
            muts = [
                g for g in mutated_batch if get_genome_id(g) != get_genome_id(rebased_elite)
            ][: self.cfg.burst_inject_children]
            injected.extend(muts)
        if self.cfg.burst_inject_crossovers > 0 and outer_winners:
            cross_pool = [rebased_elite] + list(outer_winners)
            cross_scores = [1.0] * len(cross_pool)
            hybrids = self.hooks.reproduce(
                cross_pool,
                cross_scores,
                self.cfg.burst_inject_crossovers,
                self.rng,
                generation=generation,
                elitism=0,
                branch_parents=None,
                injected_genomes=None,
            )
            injected.extend(hybrids)
        return injected

    def _draw_uniform_niche_parents(self, count: int) -> list[ArchiveEntry]:
        """``count`` independent draws: an occupied niche with equal probability, then one of its elites."""
        niches = [bucket for bucket in self.archive.niches.values() if bucket]
        return [self.rng.choice(self.rng.choice(niches)) for _ in range(int(count))]

    def run(self) -> Track2RunResult:
        """Execute the complete outer + optional inner-burst evolutionary loop."""
        t_start = time.perf_counter()
        population = self.hooks.init_population(self.cfg.outer_pop, self.rng)
        if len(population) != self.cfg.outer_pop:
            raise RuntimeError(
                f"init_population returned {len(population)} genomes, expected outer_pop={self.cfg.outer_pop}."
            )
        self.lineage.register_initial(population, generation=0)

        for gen in range(self.cfg.outer_gens):
            texts = self.hooks.realize_batch(population)
            batch_eval = self.evaluate_batch(
                texts,
                eot_views=self.cfg.outer_eot_views,
                target_concept_idx=None,
            )
            if int(batch_eval.num_views) != int(self.cfg.outer_eot_views):
                raise RuntimeError(
                    f"Outer evaluator returned {batch_eval.num_views} views, expected {self.cfg.outer_eot_views}."
                )

            n_pop = len(population)
            self.outer_evals += n_pop
            self.outer_view_forward_passes += n_pop * int(batch_eval.num_views)

            scored = self._score_and_tail_gate(
                batch_eval,
                self.observer,
                lambda_epi=self.cfg.lambda_epi,
                lambda_prag=self.cfg.lambda_prag,
                target_concept_idx=None,
            )

            z_mean = _mean_unit_z(batch_eval.z_white)
            u_eot = scored["u_eot_sd"]
            margin = scored["margin_eot"]
            u_det = scored["u_detail_best"]
            bald = scored["bald"]
            r_nat = scored["r_nat"]
            best_c = scored["best_concept_idx"]

            # 1. Symmetric archive admission for ALL population candidates (exact same insert!)
            # Re-score frontier pool under current observer so stale insertion-time BALD never freezes it (E2),
            # and gate frontier admission on verified Tail-NLL whenever the tail-NLL gate is active.
            self._rescore_frontier()
            nll_gate_active = bool(self.cfg.tail_nll_gate_enabled and batch_eval.tail_nll_fn is not None)
            nll_eval_mask = scored["nll_evaluated_mask"]
            gen_new_concepts = 0
            gen_outer_cascades = 0
            for i in range(n_pop):
                c_idx = int(best_c[i].item())
                c_lbl = str(batch_eval.concept_labels[c_idx])
                allow_f = (not nll_gate_active) or bool(nll_eval_mask[i].item())
                ins = self.archive.insert(
                    population[i],
                    concept_idx=c_idx,
                    concept_label=c_lbl,
                    u_detail_eot=float(u_det[i].item()),
                    margin_eot=float(margin[i].item()),
                    u_eot_sd=float(u_eot[i].item()),
                    bald_score=float(bald[i].item()),
                    generation=gen,
                    z_white=z_mean[i],
                    raw_views=batch_eval.raw_residuals[i],
                    text=str(batch_eval.texts[i]),
                    r_nat=float(r_nat[i].item()),
                    sae_scores=batch_eval.s_pos[i].mean(dim=0).detach().cpu().float(),
                    allow_frontier=allow_f,
                )
                if ins["new_concept"]:
                    gen_new_concepts += 1
                if ins["niche_added"]:
                    c_ev = self.lineage.record_niche_admission(
                        population[i],
                        concept_label=c_lbl,
                        u_detail_eot=float(u_det[i].item()),
                        margin_eot=float(margin[i].item()),
                        generation=gen,
                    )
                    gen_outer_cascades += len(c_ev["outer_cascades"])

            # 2. Parent selection (Tail-NLL gate applied BEFORE Boltzmann/Woodbury!)
            sel_indices, sel_res = self._select_parents_with_nll_gate(
                batch_eval,
                scored,
                self.observer,
                m_parents=min(self.cfg.outer_parents, n_pop),
                pragmatic_scores=u_eot,
                lambda_epi=self.cfg.lambda_epi,
                lambda_prag=self.cfg.lambda_prag,
                beta=self.cfg.boltzmann_beta,
                stochastic=self.cfg.stochastic_selection,
                sel_seed=int(self.cfg.seed) * 100003 + gen * 31,
            )

            # 3. Outer observer update strictly on selected outer winners
            obs_stats = _observer_update(
                self.observer,
                batch_eval.raw_residuals,
                selected_indices=sel_indices,
                texts=batch_eval.texts,
                r_nat=r_nat,
                alpha_nat=self.cfg.alpha_nat,
                generation=gen,
            )
            sel_t = torch.tensor(sel_indices, dtype=torch.long)
            self.winner_history_z.append(z_mean.index_select(0, sel_t).clone())

            # 4. Opportunistic inner refinement burst (skipped identically when max_bursts == 0)
            burst_injected: list[Any] = []
            burst_fired_concept: str | None = None
            trigger = self._find_burst_trigger(gen)
            if trigger is not None and gen < self.cfg.outer_gens - 1:
                t_concept, t_entry, t_val = trigger
                b_id = len(self.burst_records)
                b_rec, rebased_elite, _ = self._run_exaptation_burst(
                    burst_id=b_id,
                    outer_gen=gen,
                    target_concept=t_concept,
                    source_entry=t_entry,
                    trigger_value=t_val,
                )
                burst_fired_concept = b_rec.target_concept
                outer_winners = [population[idx] for idx in sel_indices]
                burst_injected = self._build_burst_feedback_genomes(
                    rebased_elite,
                    outer_winners,
                    generation=gen + 1,
                    burst_id=b_id,
                )
                if self.cfg.register_burst_feedback:
                    self.lineage.register_offspring(burst_injected, generation=gen + 1)

            self.generation_logs.append(
                {
                    "gen": int(gen),
                    "num_niches": int(self.archive.num_niches),
                    "total_niche_elites": int(self.archive.total_niche_elites),
                    "new_concepts": int(gen_new_concepts),
                    "outer_cascades_gen": int(gen_outer_cascades),
                    "mean_u_eot_sd": float(u_eot.mean().item()),
                    "max_u_detail_eot": float(u_det.max().item()),
                    "max_margin_eot": float(margin.max().item()),
                    "mean_bald": float(bald.mean().item()),
                    "nll_evaluated": int(scored["nll_evaluated_mask"].sum().item()),
                    "nll_blocked": int(scored["nll_blocked_mask"].sum().item()),
                    "mean_pairwise_cos_selected": float(sel_res.mean_pairwise_cos),
                    "burst_fired_concept": burst_fired_concept,
                    "observer_stats": dict(obs_stats) if isinstance(obs_stats, dict) else {},
                }
            )

            # 5. Reproduce next outer generation (with periodic under-explored niche branching)
            if gen < self.cfg.outer_gens - 1:
                parents = [population[idx] for idx in sel_indices]
                parent_scores = [float(u_eot[idx].item()) for idx in sel_indices]
                if self.cfg.uniform_niche_parents and self.archive.num_niches > 0:
                    entries = self._draw_uniform_niche_parents(len(parents))
                    parents = [clone_genome(e.genome) for e in entries]
                    parent_scores = [float(e.u_eot_sd) for e in entries]
                if self.cfg.random_parent_scores:
                    parent_scores = [self.rng.random() for _ in parents]

                branch_parents: list[Any] = []
                if (
                    self.cfg.branch_interval > 0
                    and self.cfg.branch_inject_count > 0
                    and (gen + 1) % self.cfg.branch_interval == 0
                ):
                    b_entries = self.archive.sample_branch_parents(
                        self.rng, self.cfg.branch_inject_count
                    )
                    branch_parents = [clone_genome(e.genome) for e in b_entries]

                population = self.hooks.reproduce(
                    parents,
                    parent_scores,
                    self.cfg.outer_pop,
                    self.rng,
                    generation=gen + 1,
                    elitism=self.cfg.outer_elitism,
                    branch_parents=branch_parents if branch_parents else None,
                    injected_genomes=burst_injected if burst_injected else None,
                )
                if len(population) != self.cfg.outer_pop:
                    raise RuntimeError(
                        f"reproduce returned {len(population)} genomes, expected outer_pop={self.cfg.outer_pop}."
                    )
                self.lineage.register_offspring(population, generation=gen + 1)

        cascade_summary = self.lineage.analyze_final_archive(self.archive, self.burst_records)
        return Track2RunResult(
            config=self.cfg,
            archive=self.archive,
            lineage=self.lineage,
            burst_records=self.burst_records,
            generation_logs=self.generation_logs,
            winner_history_z=self.winner_history_z,
            outer_evals=self.outer_evals,
            burst_evals=self.burst_evals,
            total_evals=self.outer_evals + self.burst_evals,
            outer_view_forward_passes=self.outer_view_forward_passes,
            burst_view_forward_passes=self.burst_view_forward_passes,
            total_view_forward_passes=self.outer_view_forward_passes + self.burst_view_forward_passes,
            tail_nll_total_evaluated=self.tail_nll_total_evaluated,
            tail_nll_total_blocked=self.tail_nll_total_blocked,
            wall_time_s=float(time.perf_counter() - t_start),
            cascade_summary=cascade_summary,
        )

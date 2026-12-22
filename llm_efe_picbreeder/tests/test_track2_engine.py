"""Comprehensive unit tests for Track-2 Engine, Baselines, Diversity & Compositional UFR.

Covers all deliverables:
1. SymmetricConceptArchive: Proposition 5 no-eviction, tau_dup=0.995 cosine dedup,
   5e-4 clone deadband (cos>=0.9995), R_nat guard, 70/30 branch sampling, burst #1 retention.
2. Track2CascadingRunner: bit-for-bit Flat vs. Cascading(max_bursts=0) equivalence,
   clean outer-only cascades vs. in-burst concept shifts & burst-to-burst chains,
   strict V=2 EoT view & eval/forward-pass parity, Tail-Continuation Top-16 NLL gate
   blocking high-PPL parents before selection, and Stitch macro / on_burst_complete hooks.
3. Diversity & statistical metrics: eRank, Vendi Score (qVS), KoLeo, Semantic Entropy,
   Lag-10 revisit rate, multi-view FP rate, and paired 5-seed statistics.
4. Phase 2 & 3 baseline observers & scorers: RawUnwhitenedRffObserver,
   OnlineWhitenedRffObserver (Thm. 3B violation), WhitenedAsalKnnObserver,
   LlmAsJudgeObserver (KV-cached single-pass), NaiveAllSaeLseScorer, NaiveZScoreSaeScorer.
5. Phase 5 Compositional UFR: 5-step ISTA check, ContinualEditRetentionBenchmark
   (Track-2 DAG, pure-PyTorch rank-4 LoRA-SFT, GCG discrete swap, Direct Evolution),
   and CrossFamilyTransferAuditor (DiffMean z-score + AUROC).
"""

from __future__ import annotations

import copy
import math
import random
import zlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    ConceptEditSpec,
    ContinualEditRetentionBenchmark,
    CrossFamilyTransferAuditor,
    compute_exact_auroc,
    ista_sparse_code_check,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    compute_diversity_suite,
    effective_rank,
    exact_sign_flip_pvalue,
    koleo_entropy,
    lag_revisit_rate,
    multi_view_fp_rate,
    paired_bootstrap_ci,
    paired_seed_stats,
    semantic_entropy,
    semantic_entropy_details,
    summarize_seeds,
    vendi_score,
)
from llm_efe_picbreeder.engine.branching_archive import (
    SymmetricConceptArchive,
    Track2GenomeProtocol,
)
from llm_efe_picbreeder.engine.cascading_exaptation import (
    FrozenTeacherEoTAdapter,
    Track2BatchEval,
    Track2CascadeLineageTracker,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2SubstrateHooks,
    compute_matched_flat_generations,
    verify_eval_and_forward_pass_parity,
)
from llm_efe_picbreeder.observer.baselines import (
    LlmAsJudgeObserver,
    NaiveAllSaeLseScorer,
    NaiveZScoreSaeScorer,
    OnlineWhitenedRffObserver,
    RawUnwhitenedRffObserver,
    WhitenedAsalKnnObserver,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank
from llm_efe_picbreeder.teacher.discrete_eot import (
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# Lightweight Synthetic Fixtures (Zero HF Downloads, <2s Total Runtime)
# ---------------------------------------------------------------------------


@dataclass
class DummyGenome:
    genome_id: int
    concept_pref: int
    strength: float
    parents: tuple[int, ...] = ()
    tag: str = "clean"
    nodes: dict[int, str] = field(default_factory=lambda: {0: "root", 1: "leaf"})
    edges: list[tuple[int, int]] = field(default_factory=lambda: [(1, 0)])

    def clone(self) -> "DummyGenome":
        return copy.deepcopy(self)


class TinyMockTokenizer:
    """Deterministic whitespace/char tokenizer for tiny synthetic GPT-2 unit tests."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.pad_token = "<|pad|>"
        self.padding_side = "right"
        self._fixed_map = {
            "yes": 3,
            "high": 4,
            "novel": 5,
            "no": 6,
            "low": 7,
            "boring": 8,
            "verdict:": 9,
            "candidate:": 10,
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        words = [w.strip().lower() for w in str(text).split() if w.strip()]
        if not words:
            return [11]
        ids: list[int] = []
        for w in words:
            if w in self._fixed_map:
                ids.append(self._fixed_map[w])
            else:
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(w))
                ids.append(11 + (h % (self.vocab_size - 11)))
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        rev = {v: k for k, v in self._fixed_map.items()}
        out: list[str] = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                continue
            out.append(rev.get(t, f"tok{t}"))
        return " ".join(out)


def _make_tiny_gpt2_teacher(
    *, d_model: int = 32, d_sae: int = 64, vocab_size: int = 64, seed: int = 7
) -> LLMTeacherSAEEncoder:
    torch.manual_seed(seed)
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=128,
        n_embd=d_model,
        n_layer=2,
        n_head=4,
        n_inner=64,
    )
    model = GPT2LMHeadModel(cfg).eval()
    tok = TinyMockTokenizer(vocab_size=vocab_size)
    w_dec = torch.nn.functional.normalize(torch.randn(d_sae, d_model), p=2, dim=-1)
    w_enc = w_dec.T.clone()
    b_enc = torch.zeros(d_sae)
    b_dec = torch.zeros(d_model)
    sae = PureTorchSAE(
        W_enc=w_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=w_dec,
        kind="relu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
    )
    return LLMTeacherSAEEncoder(
        model=model,
        tokenizer=tok,
        sae=sae,
        hook_layer=1,
        hook_site="resid_post",
        prepend_bos=True,
        device="cpu",
        dtype=torch.float32,
    )


def _make_frozen_whitening(
    *, d_in: int = 24, d_out: int = 12, r_rogue: int = 2, n_ref: int = 120, seed: int = 11
) -> tuple[FrozenWhiteningProjection, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    # Build anisotropic corpus with mean shift + r_rogue spiked axes
    raw = torch.randn((n_ref, d_in), generator=gen, dtype=torch.float64)
    raw[:, :r_rogue] *= 15.0
    raw = raw + 8.0
    proj = FrozenWhiteningProjection(r_rogue=r_rogue, d_out=d_out, eta_shrinkage=0.10)
    proj.fit(raw)
    return proj, raw


# ---------------------------------------------------------------------------
# 1. SymmetricConceptArchive Tests (Proposition 5)
# ---------------------------------------------------------------------------


def test_symmetric_archive_no_eviction_and_lexicographic_rank() -> None:
    archive = SymmetricConceptArchive(slots_per_niche=3, rank_by="u_detail_eot", tau_dup=0.995)
    assert isinstance(DummyGenome(1, 0, 0.5), Track2GenomeProtocol)

    # Burst-quality high-detail elite enters niche c0
    g_burst = DummyGenome(genome_id=10, concept_pref=0, strength=0.8)
    z0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    res_b = archive.insert(
        g_burst,
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.80,
        margin_eot=0.35,
        u_eot_sd=0.40,
        bald_score=0.20,
        generation=10,
        z_white=z0,
        text="burst elite",
    )
    assert res_b["niche_added"] and res_b["new_concept"] and res_b["rank_position"] == 0

    # Three broad-margin silhouettes with higher margin_eot (0.95) but LOWER u_detail_eot (0.30)
    # MUST NEVER evict g_burst from #1 (Proposition 5)!
    for k, vec in enumerate(
        (
            torch.tensor([0.0, 1.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0, 0.0]),
            torch.tensor([0.0, 0.0, 0.0, 1.0]),
        ),
        start=1,
    ):
        g_sil = DummyGenome(genome_id=100 + k, concept_pref=0, strength=0.3)
        archive.insert(
            g_sil,
            concept_idx=0,
            concept_label="c0",
            u_detail_eot=0.30 + 0.01 * k,
            margin_eot=0.95,
            u_eot_sd=0.90,
            bald_score=0.50,
            generation=10 + k,
            z_white=vec,
            text=f"silhouette {k}",
        )

    bucket = archive.get_niche("c0")
    assert len(bucket) == 3
    assert bucket[0].genome_id == 10
    assert bucket[0].u_detail_eot == pytest.approx(0.80)

    # R_nat < 0 candidate must be rejected from both niche and frontier
    g_bad = DummyGenome(genome_id=999, concept_pref=1, strength=0.99)
    res_bad = archive.insert(
        g_bad,
        concept_idx=1,
        concept_label="c1",
        u_detail_eot=0.99,
        margin_eot=0.99,
        u_eot_sd=0.99,
        bald_score=5.0,
        generation=15,
        z_white=torch.tensor([1.0, 1.0, 0.0, 0.0]),
        r_nat=-0.25,
        text="gibberish high ppl",
    )
    assert not res_bad["niche_added"]
    assert not res_bad["frontier_added"]
    assert archive.total_r_nat_rejections == 1


def test_symmetric_archive_dedup_and_clone_deadband() -> None:
    archive = SymmetricConceptArchive(
        slots_per_niche=3,
        rank_by="u_detail_eot",
        tau_dup=0.995,
        clone_cos_threshold=0.9995,
        clone_deadband=5e-4,
    )
    z_base = torch.tensor([1.0, 0.0, 0.0, 0.0])
    archive.insert(
        DummyGenome(1, 0, 0.6),
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.6000,
        margin_eot=0.50,
        u_eot_sd=0.50,
        bald_score=0.40,
        generation=1,
        z_white=z_base,
    )

    # Near-identical clone (cos >= 0.9995) with +3e-4 improvement (< 5e-4 deadband) -> REJECTED!
    z_clone = torch.tensor([1.0, 1e-4, 0.0, 0.0])
    res_rej = archive.insert(
        DummyGenome(2, 0, 0.6),
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.6003,
        margin_eot=0.55,
        u_eot_sd=0.55,
        bald_score=0.40,
        generation=2,
        z_white=z_clone,
    )
    assert not res_rej["niche_added"]
    assert len(archive.get_niche("c0")) == 1
    assert archive.get_niche("c0")[0].genome_id == 1

    # Near-identical clone (cos >= 0.9995) with +8e-4 improvement (> 5e-4 deadband) -> REPLACES IN PLACE!
    res_rep = archive.insert(
        DummyGenome(3, 0, 0.6),
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.6008,
        margin_eot=0.55,
        u_eot_sd=0.55,
        bald_score=0.40,
        generation=3,
        z_white=z_clone,
    )
    assert res_rep["niche_added"] and res_rep["replaced_duplicate"]
    assert len(archive.get_niche("c0")) == 1  # Strictly capped at 1 slot for clones!
    assert archive.get_niche("c0")[0].genome_id == 3

    # Near-duplicate in [0.995, 0.9995) with small +1e-4 improvement replaces in place (no deadband)
    # cos([1, 0.07, 0, 0], [1, 0, 0, 0]) = 1 / sqrt(1.0049) = 0.99756 in [0.995, 0.9995)
    z_near = torch.tensor([1.0, 0.07, 0.0, 0.0])
    res_near = archive.insert(
        DummyGenome(4, 0, 0.6),
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.6009,
        margin_eot=0.55,
        u_eot_sd=0.55,
        bald_score=0.40,
        generation=4,
        z_white=z_near,
    )
    assert res_near["niche_added"] and res_near["replaced_duplicate"]
    assert len(archive.get_niche("c0")) == 1
    assert archive.get_niche("c0")[0].genome_id == 4

    # Distinct phenotype (cos = 0.0 < 0.995) occupies slot #2 cleanly
    res_dist = archive.insert(
        DummyGenome(5, 0, 0.5),
        concept_idx=0,
        concept_label="c0",
        u_detail_eot=0.50,
        margin_eot=0.40,
        u_eot_sd=0.40,
        bald_score=0.40,
        generation=5,
        z_white=torch.tensor([0.0, 1.0, 0.0, 0.0]),
    )
    assert res_dist["niche_added"] and not res_dist["replaced_duplicate"]
    assert len(archive.get_niche("c0")) == 2


def test_symmetric_archive_branch_sampling_70_30_and_retention_audit() -> None:
    archive = SymmetricConceptArchive(slots_per_niche=3, tau_dup=0.995)
    for slot, vec in enumerate(
        (
            torch.tensor([1.0, 0.0, 0.0]),
            torch.tensor([0.0, 1.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
        )
    ):
        archive.insert(
            DummyGenome(10 + slot, 0, 0.8 - 0.1 * slot),
            concept_idx=0,
            concept_label="c0",
            u_detail_eot=0.8 - 0.1 * slot,
            margin_eot=0.5,
            u_eot_sd=0.5,
            bald_score=0.3,
            generation=1,
            z_white=vec,
        )

    rng = random.Random(1234)
    top1_picks = 0
    n_draws = 1000
    for _ in range(n_draws):
        chosen = archive.sample_branch_parents(rng, count=1)
        assert len(chosen) == 1
        if chosen[0].genome_id == 10:
            top1_picks += 1
    frac_top1 = top1_picks / n_draws
    assert 0.65 <= frac_top1 <= 0.75

    # Retention audit: exact #1 (c0) and improved descendant #1 (c1)
    archive.insert(
        DummyGenome(21, 1, 0.9, parents=(20,)),
        concept_idx=1,
        concept_label="c1",
        u_detail_eot=0.90,
        margin_eot=0.7,
        u_eot_sd=0.7,
        bald_score=0.3,
        generation=5,
        z_white=torch.tensor([0.0, 1.0, 0.0]),
    )
    audit = archive.audit_burst_top1_retention(
        [
            {"burst_id": 0, "target_concept": "c0", "refined_genome_id": 10, "after_u_detail_eot": 0.80},
            {"burst_id": 1, "target_concept": "c1", "refined_genome_id": 20, "after_u_detail_eot": 0.82},
        ]
    )
    assert audit["num_bursts"] == 2
    assert audit["num_exact_top1"] == 1
    assert audit["num_descendant_improved"] == 1
    assert audit["num_evicted_lower_detail"] == 0
    assert audit["burst_top1_retention"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Track2CascadingRunner Tests (Parity, Cascades, V=2, Top-16 NLL Gate)
# ---------------------------------------------------------------------------


def _build_synthetic_track2_env(
    *,
    num_concepts: int = 4,
    d_in: int = 16,
    d_out: int = 8,
    force_in_burst_shift_from: int | None = None,
    force_outer_cascade_to: int | None = None,
    inject_high_ppl_tag: bool = False,
) -> tuple[
    Track2SubstrateHooks,
    Any,
    WhitenedBatchRffBlrObserver,
    dict[str, Any],
]:
    whitening, _ = _make_frozen_whitening(d_in=d_in, d_out=d_out, r_rogue=2, n_ref=80, seed=5)
    observer = WhitenedBatchRffBlrObserver(
        whitening=whitening, num_features=128, seed=42, device="cpu"
    )
    state: dict[str, Any] = {
        "next_gid": 1,
        "macro_calls": [],
        "burst_callbacks": [],
        "nll_calls": 0,
    }
    concept_labels = tuple(f"concept_{i}" for i in range(num_concepts))

    # Distinct unit direction per concept in raw space
    gen_c = torch.Generator().manual_seed(99)
    concept_vecs = torch.nn.functional.normalize(
        torch.randn((num_concepts, d_in), generator=gen_c), p=2, dim=-1
    )

    def _next_gid() -> int:
        gid = state["next_gid"]
        state["next_gid"] += 1
        return gid

    def init_population(pop_size: int, rng: random.Random) -> list[DummyGenome]:
        pop: list[DummyGenome] = []
        for idx in range(pop_size):
            c = idx % num_concepts
            tag = "high_ppl" if (inject_high_ppl_tag and idx < 6) else "clean"
            strength = 0.98 if tag == "high_ppl" else rng.uniform(0.15, 0.45)
            pop.append(DummyGenome(genome_id=_next_gid(), concept_pref=c, strength=strength, tag=tag))
        return pop

    def realize_batch(genomes: Sequence[DummyGenome]) -> list[str]:
        return [
            f"g{g.genome_id}|c{g.concept_pref}|s{g.strength:.4f}|{g.tag}"
            for g in genomes
        ]

    def reproduce(
        parents: Sequence[DummyGenome],
        parent_scores: Sequence[float],
        target_size: int,
        rng: random.Random,
        *,
        generation: int,
        elitism: int = 0,
        branch_parents: Sequence[DummyGenome] | None = None,
        injected_genomes: Sequence[DummyGenome] | None = None,
    ) -> list[DummyGenome]:
        out: list[DummyGenome] = []
        if injected_genomes:
            for g in injected_genomes:
                if len(out) < target_size:
                    out.append(g.clone())
        pool = list(parents) + (list(branch_parents) if branch_parents else [])
        for _ in range(min(elitism, len(parents))):
            if len(out) < target_size:
                p = parents[len(out) % len(parents)]
                out.append(
                    DummyGenome(
                        genome_id=_next_gid(),
                        concept_pref=p.concept_pref,
                        strength=p.strength,
                        parents=(p.genome_id,),
                        tag=p.tag,
                    )
                )
        while len(out) < target_size:
            p = rng.choice(pool)
            c_new = p.concept_pref
            if (
                force_outer_cascade_to is not None
                and getattr(p, "ancestry_burst_tags", frozenset())
                and rng.random() < 0.55
            ):
                c_new = force_outer_cascade_to
            elif rng.random() < 0.25:
                c_new = rng.randrange(num_concepts)
            s_new = max(0.05, min(0.95, p.strength + rng.uniform(-0.08, 0.14)))
            out.append(
                DummyGenome(
                    genome_id=_next_gid(),
                    concept_pref=c_new,
                    strength=s_new,
                    parents=(p.genome_id,),
                    tag="clean",
                )
            )
        return out

    def mutate_burst(
        source: DummyGenome,
        pop_size: int,
        rng: random.Random,
        *,
        generation: int,
        burst_id: int = 0,
    ) -> list[DummyGenome]:
        clade: list[DummyGenome] = [source.clone()]
        while len(clade) < pop_size:
            c_pref = source.concept_pref
            if (
                force_in_burst_shift_from is not None
                and source.concept_pref == force_in_burst_shift_from
                and burst_id == 0
            ):
                # Force burst elite to shift inside burst to concept 1!
                c_pref = 1
            clade.append(
                DummyGenome(
                    genome_id=_next_gid(),
                    concept_pref=c_pref,
                    strength=min(0.96, source.strength + rng.uniform(0.05, 0.20)),
                    parents=(source.genome_id,),
                    tag="clean",
                )
            )
        return clade

    def rebase_burst_elite(
        burst_elite: DummyGenome, source: DummyGenome, *, generation: int, burst_id: int
    ) -> DummyGenome:
        g = burst_elite.clone()
        g.genome_id = _next_gid()
        g.parents = (source.genome_id,)
        return g

    def extract_macros(dags: Sequence[DummyGenome], burst_id: int) -> dict[str, Any]:
        state["macro_calls"].append((burst_id, len(dags)))
        return {"extracted_macros": 1, "burst_id": burst_id}

    def on_burst_complete(rec: Any, elite: DummyGenome, clade_elites: Sequence[DummyGenome]) -> dict[str, Any]:
        state["burst_callbacks"].append((rec.burst_id, rec.target_concept, elite.genome_id))
        return {"callback_ok": True}

    def evaluate_batch(
        texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None
    ) -> Track2BatchEval:
        b = len(texts)
        v = int(eot_views)
        raw_res = torch.zeros((b, v, d_in), dtype=torch.float32)
        s_pos = torch.full((b, v, num_concepts), 0.05, dtype=torch.float32)
        s_neg = torch.full((b, v, 2), 0.04, dtype=torch.float32)
        nll_true = torch.full((b,), 3.5, dtype=torch.float32)

        for i, txt in enumerate(texts):
            parts = txt.split("|")
            gid = int(parts[0][1:])
            c_idx = int(parts[1][1:])
            strength = float(parts[2][1:])
            tag = parts[3]

            # Deterministic unique perturbation from gid so dedup sees distinct phenotypes
            g_rng = torch.Generator().manual_seed(gid * 37 + 13)
            noise_g = torch.randn((d_in,), generator=g_rng) * 0.25
            for v_i in range(v):
                view_jitter = torch.randn((d_in,), generator=g_rng) * 0.02
                raw_res[i, v_i] = 4.0 * concept_vecs[c_idx] * strength + noise_g + view_jitter
                s_pos[i, v_i, c_idx] = min(0.99, strength - 0.01 * v_i)
                if force_in_burst_shift_from is not None and c_idx == 1 and target_concept_idx == 0:
                    # Also keep strong target concept 0 while concept 1 is slightly higher
                    s_pos[i, v_i, 0] = min(0.95, strength - 0.02)
            if tag == "high_ppl":
                nll_true[i] = 14.0  # Violates nu_hi=6.5 strongly!

        z_white = whitening.transform(raw_res, dtype=torch.float32)
        tau = 15.0
        lse_p = (torch.logsumexp(tau * s_pos, dim=-1) - math.log(num_concepts)) / tau
        lse_n = (torch.logsumexp(tau * s_neg, dim=-1) - math.log(2)) / tau
        u_broad = lse_p - lse_n
        max_p = s_pos.max(dim=-1).values
        max_n = s_neg.max(dim=-1).values
        margin = max_p - max_n
        u_detail = s_pos - max_n.unsqueeze(-1)
        best_c = s_pos.mean(dim=1).argmax(dim=-1)

        def _tail_nll(indices: Sequence[int]) -> torch.Tensor:
            state["nll_calls"] += 1
            idx_t = torch.tensor(list(indices), dtype=torch.long)
            return nll_true.index_select(0, idx_t)

        return Track2BatchEval(
            texts=list(texts),
            raw_residuals=raw_res,
            z_white=z_white,
            s_pos=s_pos,
            s_neg=s_neg,
            u_broad_views=u_broad,
            margin_views=margin,
            u_detail_views=u_detail,
            best_concept_idx=best_c,
            concept_labels=concept_labels,
            r_nat_pre_nll=torch.zeros((b,), dtype=torch.float32),
            num_views=v,
            tail_nll_fn=_tail_nll,
            naturalness_config=NaturalnessConfig(nu_lo=1.5, nu_hi=6.5, eta_hi=0.5),
        )

    hooks = Track2SubstrateHooks(
        init_population=init_population,
        reproduce=reproduce,
        realize_batch=realize_batch,
        mutate_burst=mutate_burst,
        rebase_burst_elite=rebase_burst_elite,
        extract_macros=extract_macros,
        on_burst_complete=on_burst_complete,
    )
    return hooks, evaluate_batch, observer, state


def test_flat_vs_cascading_zero_bursts_bit_exact() -> None:
    hooks_f, eval_f, obs_f, _ = _build_synthetic_track2_env()
    hooks_c, eval_c, obs_c, _ = _build_synthetic_track2_env()

    cfg_flat = Track2CascadingConfig(
        mode="flat_branching",
        seed=42,
        outer_gens=10,
        outer_pop=12,
        outer_parents=4,
        outer_eot_views=2,
        burst_eot_views=2,
        tail_nll_top_k=6,
    )
    cfg_casc0 = Track2CascadingConfig(
        mode="cascading_efe",
        max_bursts=0,
        seed=42,
        outer_gens=10,
        outer_pop=12,
        outer_parents=4,
        outer_eot_views=2,
        burst_eot_views=2,
        tail_nll_top_k=6,
    )

    res_flat = Track2CascadingRunner(cfg_flat, hooks_f, eval_f, obs_f).run()
    res_casc0 = Track2CascadingRunner(cfg_casc0, hooks_c, eval_c, obs_c).run()

    assert res_flat.total_evals == res_casc0.total_evals == 120
    assert res_flat.total_view_forward_passes == res_casc0.total_view_forward_passes == 240
    assert res_flat.archive.occupied_niches() == res_casc0.archive.occupied_niches()
    assert res_flat.archive.summary()["niches"] == res_casc0.archive.summary()["niches"]
    for g_f, g_c in zip(res_flat.generation_logs, res_casc0.generation_logs):
        assert g_f["mean_u_eot_sd"] == pytest.approx(g_c["mean_u_eot_sd"], abs=0.0)
        assert g_f["max_u_detail_eot"] == pytest.approx(g_c["max_u_detail_eot"], abs=0.0)
        assert g_f["mean_bald"] == pytest.approx(g_c["mean_bald"], abs=0.0)


def test_cascading_outer_vs_in_burst_shift_and_chains_and_macro_hook() -> None:
    # Burst 0 targets concept_0 -> shifts in-burst to concept_1 (in_burst_concept_shifts >= 1)
    # Outer mutated descendants of burst 0 discover concept_2 -> true outer_cross_concept_cascades >= 1!
    # Burst 1 fires on concept_2 (whose stepping stone descended from burst 0) -> burst_to_burst_chains >= 1!
    hooks, evaluator, observer, state = _build_synthetic_track2_env(
        num_concepts=4,
        force_in_burst_shift_from=0,
        force_outer_cascade_to=2,
    )
    cfg = Track2CascadingConfig(
        mode="cascading_efe",
        seed=42,
        outer_gens=14,
        outer_pop=12,
        outer_parents=4,
        outer_eot_views=2,
        burst_eot_views=2,
        max_bursts=2,
        min_burst_gen=2,
        burst_cooldown=3,
        burst_trigger_threshold=0.10,
        burst_gens=4,
        burst_pop=6,
        burst_parents=2,
        tail_nll_top_k=6,
    )
    res = Track2CascadingRunner(cfg, hooks, evaluator, observer).run()
    assert len(res.burst_records) == 2

    # Hooks fired on every burst
    assert len(state["macro_calls"]) == 2
    assert len(state["burst_callbacks"]) == 2

    casc = res.cascade_summary
    # True outer cross-concept cascades strictly separated from in-burst shifts!
    assert casc["outer_cross_concept_cascades"]["num_all_time_niches"] >= 1
    assert casc["outer_cross_concept_cascades"]["total_events"] >= 1
    # Verify NO burst-refined genome is counted inside outer_cross_concept_cascades
    for info in casc["outer_cross_concept_cascades"]["final_top1_niches"].values():
        assert not res.lineage.is_burst_refined(info["genome_id"])
    # Verify in-burst shift recorded when burst 0 shifted from concept_0 -> concept_1
    if res.burst_records[0].target_concept == "concept_0":
        assert res.burst_records[0].in_burst_concept_shifted
        assert casc["in_burst_concept_shifts"]["num_events"] >= 1
    # Verify burst #1 retention under symmetric ranking
    assert casc["burst_top1_retention"]["num_evicted_lower_detail"] == 0
    assert casc["burst_top1_retention"]["burst_top1_retention"] >= 0.5


def test_exact_v2_eot_parity_and_eval_budget_match() -> None:
    # Mismatched outer vs burst EoT views MUST raise ValueError under strict parity!
    with pytest.raises(ValueError, match="Strict EoT view parity violated"):
        Track2CascadingConfig(outer_eot_views=2, burst_eot_views=3, enforce_eot_view_parity=True)

    # Verify exact ddof=0 min(u1, u2) identity at V=2
    u_views = torch.tensor([[0.90, 0.20], [0.40, 0.70]])
    eot = compute_u_eot_sd(u_views, kappa_amb=None)
    assert torch.allclose(eot["u_eot"], torch.tensor([0.20, 0.40]), atol=1e-6)

    # Run cascading (2 bursts x 4 gens x 6 pop = 48 burst evals) vs matched flat (+4 outer gens)
    hooks_c, eval_c, obs_c, _ = _build_synthetic_track2_env()
    cfg_c = Track2CascadingConfig(
        mode="cascading_efe",
        seed=7,
        outer_gens=10,
        outer_pop=12,
        outer_parents=4,
        outer_eot_views=2,
        burst_eot_views=2,
        max_bursts=2,
        min_burst_gen=1,
        burst_cooldown=2,
        burst_trigger_threshold=0.05,
        burst_gens=4,
        burst_pop=6,
        burst_parents=2,
    )
    res_c = Track2CascadingRunner(cfg_c, hooks_c, eval_c, obs_c).run()
    b_actual = len(res_c.burst_records)
    assert b_actual == 2

    flat_gens = compute_matched_flat_generations(
        outer_gens=cfg_c.outer_gens,
        outer_pop=cfg_c.outer_pop,
        num_bursts=b_actual,
        burst_gens=cfg_c.burst_gens,
        burst_pop=cfg_c.burst_pop,
    )
    assert flat_gens == 14

    hooks_f, eval_f, obs_f, _ = _build_synthetic_track2_env()
    cfg_f = Track2CascadingConfig(
        mode="flat_branching",
        seed=7,
        outer_gens=flat_gens,
        outer_pop=12,
        outer_parents=4,
        outer_eot_views=2,
        burst_eot_views=2,
    )
    res_f = Track2CascadingRunner(cfg_f, hooks_f, eval_f, obs_f).run()

    parity = verify_eval_and_forward_pass_parity(res_c, res_f)
    assert parity["exact_eval_budget_match"] is True
    assert parity["exact_forward_pass_parity"] is True
    assert parity["cascading_total_evals"] == parity["flat_total_evals"] == 168
    assert parity["cascading_view_forward_passes"] == parity["flat_view_forward_passes"] == 336


def test_tail_continuation_top16_nll_gate_blocks_high_ppl_parents() -> None:
    hooks, evaluator, observer, state = _build_synthetic_track2_env(inject_high_ppl_tag=True)
    cfg = Track2CascadingConfig(
        mode="flat_branching",
        seed=42,
        outer_gens=3,
        outer_pop=20,
        outer_parents=6,
        outer_eot_views=2,
        burst_eot_views=2,
        tail_nll_top_k=16,
        tail_nll_gate_enabled=True,
        strict_nll_parent_mask=True,
    )
    res = Track2CascadingRunner(cfg, hooks, evaluator, observer).run()

    # Gen-0 had 6 high-PPL candidates with strength=0.98 (highest raw scores!); all 6 MUST be
    # caught by Tail-Continuation Top-16 NLL gate and blocked BEFORE parent selection & archive!
    assert state["nll_calls"] == 3
    assert res.generation_logs[0]["nll_blocked"] == 6
    assert res.tail_nll_total_blocked >= 6
    for entry in res.archive.top_elites(32):
        assert "high_ppl" not in entry.text
        assert entry.r_nat >= -1e-6


# ---------------------------------------------------------------------------
# 3. Diversity Metrics & Paired 5-Seed Statistical Tests
# ---------------------------------------------------------------------------


def test_diversity_metrics_erank_vendi_koleo_semantic_revisit_fp() -> None:
    # Effective rank & Vendi Score on identical vs orthogonal vectors
    d = 8
    ident = torch.ones((6, d), dtype=torch.float64)
    ortho = torch.eye(d, dtype=torch.float64)

    assert effective_rank(ident) == pytest.approx(1.0, abs=1e-5)
    assert effective_rank(ortho) == pytest.approx(float(d - 1), abs=1e-3)  # centered eye has rank d-1

    assert vendi_score(ident, q=1.0, kernel="cosine") == pytest.approx(1.0, abs=1e-5)
    assert vendi_score(ortho, q=1.0, kernel="cosine") == pytest.approx(float(d), abs=1e-5)
    assert vendi_score(ortho, q=2.0, kernel="cosine") == pytest.approx(float(d), abs=1e-5)
    assert vendi_score(ortho, q=float("inf"), kernel="cosine") == pytest.approx(float(d), abs=1e-5)
    assert vendi_score(ortho, q=1.0, kernel="rbf") > vendi_score(ident, q=1.0, kernel="rbf")

    # KoLeo: orthogonal sphere points strictly exceed tightly clustered points
    gen_tight = torch.Generator(device="cpu").manual_seed(42)
    tight = torch.nn.functional.normalize(
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 8) + 0.01 * torch.randn((8, 4), generator=gen_tight),
        p=2,
        dim=-1,
    )
    assert koleo_entropy(ortho) > koleo_entropy(tight)

    # Semantic Entropy: 1 cluster -> 0.0; 4 balanced orthogonal clusters -> log(4)
    assert semantic_entropy(tight, cos_threshold=0.80) == pytest.approx(0.0, abs=1e-6)
    four_clusters = torch.cat([torch.eye(4)] * 3, dim=0)
    sem_det = semantic_entropy_details(four_clusters, cos_threshold=0.80)
    assert sem_det["num_clusters"] == 4
    assert sem_det["semantic_entropy"] == pytest.approx(math.log(4.0), abs=1e-6)

    # Lag-10 revisit rate: repeating same vector every gen -> 1.0; orthogonal per gen -> 0.0
    loop_hist = [torch.tensor([[1.0, 0.0, 0.0, 0.0]]) for _ in range(15)]
    assert lag_revisit_rate(loop_hist, lag=10, cos_threshold=0.95) == pytest.approx(1.0)
    novel_hist = [torch.eye(16)[t : t + 1] for t in range(15)]
    assert lag_revisit_rate(novel_hist, lag=10, cos_threshold=0.95) == pytest.approx(0.0)
    # Flat tensor + generations input
    assert lag_revisit_rate(torch.cat(loop_hist, dim=0), lag=10) == pytest.approx(1.0)

    # Multi-view FP rate: 2 of 4 single-view positives fail multi-view -> 0.50
    sv = [0.40, 0.30, 0.25, 0.10, -0.10]
    mv = [0.35, -0.05, 0.20, -0.02, -0.20]
    assert multi_view_fp_rate(sv, mv, threshold=0.0) == pytest.approx(0.50)

    # Paired 5-seed statistics (ddof=1, 5/5 wins, exact 2^5=32 p_two=0.0625, 10k bootstrap CI > 0)
    vals_a = [0.82, 0.85, 0.80, 0.88, 0.84]
    vals_b = [0.60, 0.62, 0.59, 0.64, 0.61]
    stats = paired_seed_stats(vals_a, vals_b, higher_is_better=True)
    assert stats.n == 5
    assert stats.a_wins == 5 and stats.ties == 0
    assert stats.p_two_sided == pytest.approx(2.0 / 32.0)
    assert stats.p_one_sided == pytest.approx(1.0 / 32.0)
    assert stats.ci95_diff_lo > 0.0
    p_two, p_one = exact_sign_flip_pvalue([a - b for a, b in zip(vals_a, vals_b)])
    assert p_two == pytest.approx(0.0625) and p_one == pytest.approx(0.03125)
    ci_lo, ci_hi = paired_bootstrap_ci([a - b for a, b in zip(vals_a, vals_b)])
    assert 0.0 < ci_lo < ci_hi
    s_sum = summarize_seeds(vals_a)
    assert s_sum["sd_ddof1"] == pytest.approx(stats.a_sd)

    suite = compute_diversity_suite(ortho, history_embeddings=novel_hist, lag=10)
    assert suite["vendi_score"] == pytest.approx(float(d), abs=1e-4)
    assert suite["lag_revisit_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. All 5 Baseline Observers & 2 Naive SAE Scorers
# ---------------------------------------------------------------------------


def test_raw_unwhitened_and_online_whitened_and_asal_knn_observers() -> None:
    whitening, corpus = _make_frozen_whitening(d_in=24, d_out=12, r_rogue=2, n_ref=120, seed=19)
    d_in = 24

    # 1. RawUnwhitenedRffObserver: preserves Loewner contraction on raw residuals
    raw_obs = RawUnwhitenedRffObserver(embed_dim=d_in, num_features=128, seed=42)
    b0 = corpus[:16]
    s_before = raw_obs.score(b0).score
    cov_before = raw_obs.covariance.clone()
    sel = raw_obs.select_batch_parents(b0, m_parents=4, stochastic=False)
    assert len(sel.selected_indices) == 4
    raw_obs.update(b0, selected_indices=sel.selected_indices, generation=0)
    s_after = raw_obs.score(b0).score
    min_eig_diff = float(torch.linalg.eigvalsh(cov_before - raw_obs.covariance).min().item())
    assert min_eig_diff >= -1e-10
    assert float(s_after[sel.selected_indices].max().item()) < float(s_before[sel.selected_indices].max().item())

    # 2. OnlineWhitenedRffObserver: tests Theorem 3B No-Go live!
    online_obs = OnlineWhitenedRffObserver(
        whitening,
        initial_corpus_residuals=corpus,
        refit_every=5,
        min_archive_for_pure_refit=20,
        num_features=128,
        seed=42,
    )
    winner_x = corpus[0:1].clone()
    # Suppress winner_x deeply via repeated updates (gens 0..4)
    for g in range(5):
        online_obs.update(winner_x.repeat(4, 1), generation=g)
    bald_suppressed = float(online_obs.score(winner_x).score.item())

    # Inject a strongly shifted new cluster and trigger online refit at gen 5 (refit_every=5)
    gen_shift = torch.Generator().manual_seed(77)
    shifted = torch.randn((40, d_in), generator=gen_shift, dtype=torch.float64) * 3.0 - 25.0
    stats_refit = online_obs.update(shifted, generation=5)
    assert stats_refit["online_did_refit"] == 1.0
    assert online_obs.num_refits == 1
    bald_after_refit = float(online_obs.score(winner_x).score.item())
    # Theorem 3B violation: previously suppressed winner suddenly looks novel again!
    assert bald_after_refit > bald_suppressed

    # 3. WhitenedAsalKnnObserver: k=5 cosine novelty over growing archive
    knn_obs = WhitenedAsalKnnObserver(whitening, k=5)
    # Archive a visited cluster (6 copies of corpus[0]) plus 14 background points
    knn_obs.update(torch.cat([corpus[0:1].repeat(6, 1), corpus[1:15]], dim=0), generation=0)
    assert knn_obs.archive_size == 20
    # Visited cluster duplicate gets ~0 novelty vs antipodal unseen point (~>1.0)
    dup_pt = corpus[0:1]
    z_dup = whitening.transform(dup_pt, dtype=torch.float32)
    z_opp = -z_dup  # antipodal point on S^{d'-1}
    scores_knn = knn_obs.score(torch.cat([z_dup, z_opp], dim=0), already_whitened=True).score
    assert float(scores_knn[0].item()) < 0.05
    assert float(scores_knn[1].item()) > float(scores_knn[0].item()) + 0.5
    knn_sel = knn_obs.select_batch_parents(corpus[20:32], m_parents=4, stochastic=True, seed=7)
    assert len(knn_sel.selected_indices) == 4


def test_llm_as_judge_observer_kv_batched_fast() -> None:
    teacher = _make_tiny_gpt2_teacher(d_model=32, d_sae=64, vocab_size=64, seed=21)
    judge = LlmAsJudgeObserver(teacher=teacher, max_history_items=6, max_history_tokens=128)

    texts = [
        "crystalline lattice resonates beneath tidal pressure",
        "magnetic vortex folds around dormant membrane",
        "fractal canopy filters shifting thermal currents",
        "harmonic wave bridges sparse geometric ridges",
    ]
    obs1 = judge.score_texts(texts)
    assert obs1.score.shape == (4,)
    assert torch.isfinite(obs1.score).all()

    sel = judge.select_batch_parents(None, m_parents=2, texts=texts, stochastic=False)
    assert len(sel.selected_indices) == 2

    upd = judge.update(texts=texts, selected_indices=sel.selected_indices, generation=0)
    assert upd["judge_history_size"] == 2.0

    # Context grows cleanly when history is updated and re-scored in single batched forward pass
    obs2 = judge.score_texts(texts)
    assert obs2.score.shape == (4,)
    assert torch.isfinite(obs2.score).all()
    assert judge.total_judge_batches == 3


def test_naive_sae_lse_and_zscore_theorem1_traps() -> None:
    # Theorem 1(1): structural high-magnitude latent dominates NaiveAllSaeLseScorer
    naive_lse = NaiveAllSaeLseScorer(tau=15.0)
    d_sae = 256
    a_struct = torch.zeros((2, 2, d_sae))
    a_struct[0, :, 0] = 10.0  # high-magnitude structural hub
    a_struct[1, :, 1] = 2.0  # genuine semantic concept
    res_lse = naive_lse.score(a_struct)
    assert float(res_lse["u_eot_sd"][0].item()) > float(res_lse["u_eot_sd"][1].item()) + 5.0

    # Theorem 1(5): unconditional corpus z-score explodes rare latent (f=1/2000) over common (f=0.2)
    n_ref = 2000
    ref_acts = torch.zeros((n_ref, 2), dtype=torch.float64)
    ref_acts[:400, 0] = 1.0  # f_0 = 0.20, mu_0^+ = 1.0
    ref_acts[0, 1] = 1.0  # f_1 = 0.0005, mu_1^+ = 1.0
    z_scorer = NaiveZScoreSaeScorer(tau=15.0).fit(ref_acts)

    test_acts = torch.tensor(
        [
            [2.0, 0.0],  # 2x strong semantic hit on common feature 0
            [0.0, 1.0],  # ordinary 1x misfire on ultra-rare feature 1
        ],
        dtype=torch.float64,
    )
    res_z = z_scorer.score(test_acts)
    # Rare-feature explosion: ordinary rare misfire crushes 2x semantic hit!
    assert float(res_z["z_scores"][1, 1].item()) > 4.0 * float(res_z["z_scores"][0, 0].item())
    assert float(res_z["u_broad"][1].item()) > float(res_z["u_broad"][0].item())


# ---------------------------------------------------------------------------
# 5. Compositional UFR: ISTA, Continual-Edit (4 Arms) & Cross-Family Transfer
# ---------------------------------------------------------------------------


def test_ista_sparse_code_check_improves_recon_and_catches_amortization_artifact() -> None:
    torch.manual_seed(13)
    d_model, d_sae = 24, 48
    w_dec = torch.nn.functional.normalize(torch.randn(d_sae, d_model), p=2, dim=-1)
    # Deliberately add slight encoder amortization mismatch to W_enc
    w_enc = (w_dec + 0.15 * torch.randn_like(w_dec)).T
    b_enc = torch.full((d_sae,), -0.05)
    b_dec = torch.zeros(d_model)
    sae = PureTorchSAE(
        W_enc=w_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=w_dec,
        kind="relu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
    )

    # True sparse combinations of 2 decoder atoms
    true_a = torch.zeros((6, d_sae))
    for i in range(6):
        true_a[i, i * 3] = 2.0
        true_a[i, i * 3 + 1] = 0.8
    h = true_a @ w_dec

    res = ista_sparse_code_check(h, sae, n_steps=5, lr=0.2)
    assert res.recon_mse_after.shape == (6,)
    # 5-step ISTA MUST strictly improve reconstruction MSE over 1-step amortized encoder
    assert float(res.recon_mse_after.mean().item()) < float(res.recon_mse_before.mean().item())
    assert res.recon_improvement_frac > 0.0
    assert float(res.top1_concept_preserved.float().mean().item()) >= 0.80


def test_continual_edit_retention_benchmark_all_4_arms_synthetic() -> None:
    teacher = _make_tiny_gpt2_teacher(d_model=32, d_sae=64, vocab_size=64, seed=31)
    m_concepts = 4
    concept_idx = torch.arange(m_concepts, dtype=torch.long)

    def _score_teacher_texts(enc: LLMTeacherSAEEncoder, texts: Sequence[str]) -> torch.Tensor:
        out = enc.encode_batch(texts, concept_idx=concept_idx, max_length=32)
        assert out.sae_pooled is not None
        return torch.tanh(out.sae_pooled)

    # Snapshot base GPT-2 weights BEFORE reversible rank-4 LoRA-SFT
    base_weights_before = {
        k: v.detach().clone() for k, v in teacher.model.state_dict().items()
    }

    edit_specs = [
        ConceptEditSpec(
            edit_id=0,
            target_concept_idx=0,
            target_concept_label="concept_0",
            target_texts=["bright crystal wave forms", "clear crystal field grows"],
        ),
        ConceptEditSpec(
            edit_id=1,
            target_concept_idx=1,
            target_concept_label="concept_1",
            target_texts=["steady iron bridge holds", "solid iron arch spans"],
        ),
    ]

    bench = ContinualEditRetentionBenchmark()

    # Arm 1: Track-2 Compositional Concept-DAG (localized surgical edit per niche -> 0 unrelated drift!)
    archive_dags = {
        0: DummyGenome(1, 0, 0.5, tag="bright crystal wave"),
        1: DummyGenome(2, 1, 0.5, tag="steady iron bridge"),
        2: DummyGenome(3, 2, 0.5, tag="silent ocean current"),
        3: DummyGenome(4, 3, 0.5, tag="warm desert wind"),
    }

    def _apply_local_dag(dag: DummyGenome, spec: ConceptEditSpec, rng: random.Random) -> DummyGenome:
        g = dag.clone()
        g.tag = spec.target_texts[0]
        return g

    res_dag = bench.run_track2_concept_dag(
        edit_specs,
        archive_dags,
        realize_fn=lambda ds: [d.tag for d in ds],
        apply_localized_edit_fn=_apply_local_dag,
        score_texts_fn=lambda txts: _score_teacher_texts(teacher, txts),
    )
    assert res_dag.method_name == "track2_concept_dag"
    # The entries are separate texts: their drift is zero by construction and is flagged as such. The change of
    # the edited text's own scores on other concepts is reported beside it, not merged into it.
    assert res_dag.mean_delta_unrel == pytest.approx(0.0, abs=1e-7)
    assert res_dag.drift_zero_by_construction
    assert res_dag.steps[0].extra["library_other_niche_drift_mean"] == pytest.approx(0.0, abs=1e-7)
    assert res_dag.steps[0].extra["artifact_offdiag_unrel_mean"] > 0.0

    # Arm 2: Continual Rank-4 LoRA-SFT on frozen GPT-2 Conv1D layers
    probe_map = {k: v.tag for k, v in archive_dags.items()}
    res_lora = bench.run_continual_lora_sft(
        edit_specs,
        probe_map,
        held_out_texts=["silent ocean current flows", "warm desert wind shifts"],
        teacher=teacher,
        score_sae_fn=_score_teacher_texts,
        lora_rank=4,
        steps_per_edit=4,
        lr=5e-3,
        max_lora_layers=2,
    )
    assert res_lora.method_name == "continual_lora_sft"
    assert len(res_lora.steps) == 2
    assert math.isfinite(res_lora.mean_delta_unrel)
    assert res_lora.steps[0].extra["lora_trainable_params"] > 0

    # CRITICAL GUARD: base LLM weights MUST be 100% unchanged after LoRA teardown!
    for k, before_t in base_weights_before.items():
        assert torch.equal(teacher.model.state_dict()[k], before_t), f"Base weight mutated: {k}"

    # Arm 3: Discrete GCG-style Greedy Token-Swap Optimizer
    res_gcg = bench.run_gcg_discrete_swap(
        edit_specs,
        initial_text="bright crystal wave forms",
        teacher=teacher,
        score_sae_fn=_score_teacher_texts,
        n_steps=4,
        candidates_per_step=6,
        seed=42,
    )
    assert res_gcg.method_name == "gcg_discrete_swap"
    assert len(res_gcg.steps) == 2
    assert math.isfinite(res_gcg.mean_held_out_nll_after)

    # Arm 4: Direct-Objective Evolution (global mutations without localization)
    def _mutate_global(dag: DummyGenome, rng: random.Random) -> DummyGenome:
        g = dag.clone()
        words = ["crystal", "iron", "ocean", "desert", "prism", "wave", "bridge", "wind"]
        g.tag = " ".join(rng.sample(words, k=4))
        return g

    res_direct = bench.run_direct_objective_evolution(
        edit_specs,
        archive_dags[0],
        realize_fn=lambda ds: [d.tag for d in ds],
        mutate_global_fn=_mutate_global,
        score_texts_fn=lambda txts: _score_teacher_texts(teacher, txts),
        gens_per_edit=3,
        pop_size=6,
        seed=42,
    )
    assert res_direct.method_name == "direct_objective_evolution"
    assert len(res_direct.steps) == 2


def test_cross_family_transfer_auditor() -> None:
    # Build synthetic unseen external model encoder mapping concept keywords to orthogonal basins
    gen = torch.Generator().manual_seed(101)
    d_ext = 32
    concept_axes = {
        "physics": torch.eye(d_ext)[0],
        "biology": torch.eye(d_ext)[1],
        "music": torch.eye(d_ext)[2],
        "architecture": torch.eye(d_ext)[3],
    }

    def _ext_encode(texts: Sequence[str]) -> torch.Tensor:
        out: list[torch.Tensor] = []
        for idx, txt in enumerate(texts):
            low = txt.lower()
            loc_gen = torch.Generator().manual_seed((zlib.crc32(low.encode("utf-8")) % 100000) + idx)
            vec = 0.25 * torch.randn((d_ext,), generator=loc_gen)
            for cname, axis in concept_axes.items():
                if cname in low:
                    vec = vec + 3.0 * axis
            out.append(vec)
        return torch.stack(out, dim=0)

    auditor = CrossFamilyTransferAuditor(
        external_model_name="synthetic_external_family",
        encode_residuals_fn=_ext_encode,
    )
    ref_concepts = {
        c: [f"{c} principle example {i}" for i in range(12)]
        for c in concept_axes
    }
    null_texts = [f"generic neutral sentence number {i}" for i in range(60)]
    bank = auditor.fit_probes(ref_concepts, null_texts)
    assert len(bank.names) == 4

    # Genuinely transferring elites -> high positive z-score, AUROC > 0.90, p < 0.05!
    aligned_elites = [
        ("physics", "physics harmonic conservation law"),
        ("physics", "physics orbital gravity field"),
        ("biology", "biology cellular evolution pathway"),
        ("biology", "biology neural synapse growth"),
        ("music", "music polyphonic rhythm cadence"),
        ("music", "music resonant acoustic chord"),
        ("architecture", "architecture vaulted stone span"),
        ("architecture", "architecture cantilevered steel truss"),
    ]
    rep_good = auditor.audit_elites(aligned_elites)
    assert rep_good.num_elites == 8
    assert rep_good.num_concepts_tested == 4
    assert rep_good.mean_target_zscore > 2.0
    assert rep_good.positive_z_fraction == pytest.approx(1.0)
    assert rep_good.mean_auroc > 0.90
    assert rep_good.p_value_one_sided_gt0 < 0.05

    # Mismatched / scrambled elites -> AUROC collapses below aligned elites & z <= 0
    bad_elites = [
        ("physics", "music acoustic rhythm"),
        ("biology", "architecture vaulted steel"),
        ("music", "physics orbital gravity"),
        ("architecture", "biology cellular synapse"),
    ]
    rep_bad = auditor.audit_elites(bad_elites)
    assert rep_bad.mean_target_zscore < 0.5
    assert rep_bad.mean_auroc < rep_good.mean_auroc - 0.30
    assert compute_exact_auroc([3.0, 4.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert compute_exact_auroc([1.0, 2.0], [3.0, 4.0]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. End-to-End Integration Guards (Lineage Separation, All 5 Observers, Adapter)
# ---------------------------------------------------------------------------


def test_explicit_in_burst_vs_outer_cascade_and_burst_chain_separation() -> None:
    """Unconditionally verifies strict separation of outer cascades, in-burst shifts, and chains."""
    tracker = Track2CascadeLineageTracker()
    archive = SymmetricConceptArchive(slots_per_niche=3, tau_dup=0.995)

    g_init = DummyGenome(genome_id=1, concept_pref=0, strength=0.4)
    tracker.register_initial([g_init], generation=0)

    # Burst 0 targets concept_0 -> rebased burst elite g_b0 (is_burst_refined=True)
    # lands immediately in concept_1 => MUST count ONLY as in_burst_concept_shifts, NEVER outer!
    g_b0 = DummyGenome(genome_id=2, concept_pref=1, strength=0.8, parents=(1,))
    tracker.register_burst_elite(
        g_b0, source_genome_id=1, target_concept="concept_0", burst_id=0, generation=5
    )
    archive.insert(
        g_b0,
        concept_idx=1,
        concept_label="concept_1",
        u_detail_eot=0.75,
        margin_eot=0.60,
        u_eot_sd=0.60,
        bald_score=0.2,
        generation=5,
        z_white=torch.tensor([1.0, 0.0, 0.0, 0.0]),
    )
    ev_shift = tracker.record_niche_admission(
        g_b0, concept_label="concept_1", u_detail_eot=0.75, margin_eot=0.60, generation=5
    )
    assert ev_shift["in_burst_shifts"] == [("concept_0", "concept_1")]
    assert ev_shift["outer_cascades"] == []

    # Outer mutated descendant g_outer (is_burst_refined=False) of g_b0 enters concept_2
    # => MUST count strictly as outer_cross_concept_cascades, NEVER in_burst_shifts!
    g_outer = DummyGenome(genome_id=3, concept_pref=2, strength=0.85, parents=(2,))
    tracker.register_offspring([g_outer], generation=6)
    assert not tracker.is_burst_refined(3)
    archive.insert(
        g_outer,
        concept_idx=2,
        concept_label="concept_2",
        u_detail_eot=0.85,
        margin_eot=0.70,
        u_eot_sd=0.70,
        bald_score=0.3,
        generation=6,
        z_white=torch.tensor([0.0, 1.0, 0.0, 0.0]),
    )
    ev_outer = tracker.record_niche_admission(
        g_outer, concept_label="concept_2", u_detail_eot=0.85, margin_eot=0.70, generation=6
    )
    assert ev_outer["outer_cascades"] == [("concept_0", "concept_2")]
    assert ev_outer["in_burst_shifts"] == []

    # Burst 1 launched from g_outer (which carries concept_0 tag) targeting concept_2
    # => MUST record a multi-hop burst-to-burst chain concept_0 -> concept_2!
    g_b1 = DummyGenome(genome_id=4, concept_pref=2, strength=0.92, parents=(3,))
    tracker.register_burst_elite(
        g_b1, source_genome_id=3, target_concept="concept_2", burst_id=1, generation=10
    )
    assert len(tracker.burst_to_burst_chains) == 1
    assert tracker.burst_to_burst_chains[0]["source_burst_concept"] == "concept_0"
    assert tracker.burst_to_burst_chains[0]["target_burst_concept"] == "concept_2"


def test_runner_works_with_all_5_phase2_observers() -> None:
    """Verify Track2CascadingRunner executes cleanly across all 5 Phase-2 observer arms."""
    teacher = _make_tiny_gpt2_teacher(d_model=16, d_sae=32, vocab_size=64, seed=55)
    whitening, corpus = _make_frozen_whitening(d_in=16, d_out=8, r_rogue=2, n_ref=80, seed=5)

    observers = [
        ("frozen_rff", WhitenedBatchRffBlrObserver(whitening=whitening, num_features=64, seed=42)),
        ("raw_rff", RawUnwhitenedRffObserver(embed_dim=16, num_features=64, seed=42)),
        (
            "online_rff",
            OnlineWhitenedRffObserver(
                whitening, initial_corpus_residuals=corpus, refit_every=2, num_features=64, seed=42
            ),
        ),
        ("asal_knn", WhitenedAsalKnnObserver(whitening=whitening, k=5)),
        ("llm_judge", LlmAsJudgeObserver(teacher=teacher, whitening=whitening, max_history_items=4)),
    ]

    for arm_name, obs in observers:
        hooks, evaluator, _, _ = _build_synthetic_track2_env(num_concepts=4, d_in=16, d_out=8)
        cfg = Track2CascadingConfig(
            mode="flat_branching",
            seed=42,
            outer_gens=4,
            outer_pop=8,
            outer_parents=3,
            outer_eot_views=2,
            burst_eot_views=2,
            tail_nll_top_k=4,
        )
        res = Track2CascadingRunner(cfg, hooks, evaluator, obs).run()
        assert res.total_evals == 32, f"Observer {arm_name} wrong eval count"
        assert res.total_view_forward_passes == 64, f"Observer {arm_name} wrong fwd count"
        assert len(res.winner_history_z) == 4


def test_frozen_teacher_eot_adapter_end_to_end_with_tail_nll() -> None:
    """Verify FrozenTeacherEoTAdapter connects MultiWrapperDiscreteEoT + CuratedConceptBank + Runner."""
    teacher = _make_tiny_gpt2_teacher(d_model=32, d_sae=64, vocab_size=64, seed=61)
    eot = MultiWrapperDiscreteEoT(
        teacher,
        wrappers=("Analyze the structure:", "Evaluate this concept:"),
        naturalness_config=NaturalnessConfig(nu_lo=0.0, nu_hi=20.0, len_min=1, len_max=64, tau_dm=10.0),
    )

    # Fit frozen whitening on tiny teacher residuals
    ref_texts = [f"alpha beta gamma delta topic{i} item{i % 7}" for i in range(40)]
    enc_ref = teacher.encode_batch(ref_texts, max_length=32)
    whitening = FrozenWhiteningProjection(r_rogue=2, d_out=8, eta_shrinkage=0.10)
    whitening.fit(enc_ref.pooled_residual)

    bank = CuratedConceptBank(
        pos_sae_indices=torch.tensor([0, 1, 2, 3], dtype=torch.long),
        pos_scales=torch.ones(4, dtype=torch.float32),
        pos_frequencies=torch.full((4,), 0.05, dtype=torch.float32),
        pos_top_tokens=[["c0"], ["c1"], ["c2"], ["c3"]],
        neg_sae_indices=torch.tensor([4, 5], dtype=torch.long),
        neg_scales=torch.ones(2, dtype=torch.float32),
    )
    adapter = FrozenTeacherEoTAdapter(
        eot=eot,
        concept_bank=bank,
        whitening=whitening,
        concept_labels=("alpha_c", "beta_c", "gamma_c", "delta_c"),
        max_length=32,
    )
    obs = WhitenedBatchRffBlrObserver(whitening=whitening, num_features=64, seed=42)

    gid_counter = [1]

    def _init_pop(n: int, rng: random.Random) -> list[DummyGenome]:
        words = ["crystal", "orbit", "lattice", "pulse", "bridge", "current", "prism", "flux"]
        out: list[DummyGenome] = []
        for _ in range(n):
            gid = gid_counter[0]
            gid_counter[0] += 1
            out.append(DummyGenome(gid, 0, 0.5, tag=" ".join(rng.sample(words, k=5))))
        return out

    def _reproduce(
        parents: Sequence[DummyGenome],
        scores: Sequence[float],
        target_size: int,
        rng: random.Random,
        *,
        generation: int,
        elitism: int = 0,
        branch_parents: Sequence[DummyGenome] | None = None,
        injected_genomes: Sequence[DummyGenome] | None = None,
    ) -> list[DummyGenome]:
        words = ["crystal", "orbit", "lattice", "pulse", "bridge", "current", "prism", "flux"]
        out: list[DummyGenome] = []
        while len(out) < target_size:
            p = rng.choice(list(parents))
            gid = gid_counter[0]
            gid_counter[0] += 1
            toks = p.tag.split()
            toks[rng.randrange(len(toks))] = rng.choice(words)
            out.append(DummyGenome(gid, 0, 0.5, parents=(p.genome_id,), tag=" ".join(toks)))
        return out

    hooks = Track2SubstrateHooks(
        init_population=_init_pop,
        reproduce=_reproduce,
        realize_batch=lambda gs: [g.tag for g in gs],
        mutate_burst=lambda src, n, rng, **kw: [src.clone() for _ in range(n)],
    )
    cfg = Track2CascadingConfig(
        mode="flat_branching",
        seed=42,
        outer_gens=2,
        outer_pop=6,
        outer_parents=2,
        outer_eot_views=2,
        burst_eot_views=2,
        tail_nll_top_k=4,
        margin_threshold=-1.0,
    )
    res = Track2CascadingRunner(cfg, hooks, adapter, obs).run()
    assert res.total_evals == 12
    assert res.total_view_forward_passes == 24
    assert res.tail_nll_total_evaluated >= 8
    assert res.archive.num_niches >= 1


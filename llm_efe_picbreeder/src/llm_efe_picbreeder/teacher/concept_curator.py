"""Offline 7-Stage Hybrid Concept Curator (Curated SAE Bank D_+ + DiffMean Anchors + D_-).

Implements all 7 curation stages from ``00_MASTER_RESEARCH_PLAN.md`` §2.3 and
``04_math_theory_and_ufr_metrics.md`` §1.4 (Eq. M3 & M5):
  Stage 1: Mid-to-late semantic layer depth check (50%–85% depth).
  Stage 2: Coarse-hierarchy width discipline (optional Matryoshka prefix cap).
  Stage 3: Frequency-band filtering f_k in [f_min, f_max] (drops BOS/syntax hubs & dead noise).
  Stage 4: Output-causal alignment / logit-lens filter (Arad et al., 2025, 2505.20063):
           projects W_dec[k] through final norm + W_U and rejects non-semantic punctuation/stopword triggers.
  Stage 5: Random-transformer lexical & positional concentration filter (Heap et al., 2025, 2501.17727):
           rejects latents with >70% top activations on a single token ID or pos < 2.
  Stage 6: Decoder-cosine + corpus co-activation cluster deduplication (m_c == 1) +
           conditional-active 75th-percentile scale calibration s_k^+ (Eq. M3: tanh(a_k / s_k^+)) +
           calibrated DiffMean / linear-probe fallback anchors in frozen whitened S^{d'-1}.
  Stage 7: Degeneracy negative bank D_- (high-frequency syntax/punctuation SAE latents +
           frozen whitened linear degeneracy probes for random noise, keyword spam,
           gibberish, and boilerplate).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from llm_efe_picbreeder.teacher.llm_sae_encoder import (
    LLMTeacherSAEEncoder,
    trimmed_top_q_pool,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

_ALPHA_WORD_RE = re.compile(r"^[A-Za-z]{3,}$")

# Common English function/stop words excluded from semantic logit-lens credit
ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "they", "their", "them",
        "she", "her", "his", "him", "its", "our", "out", "can", "will", "would",
        "could", "should", "may", "might", "must", "about", "into", "over", "after",
        "before", "under", "between", "through", "during", "without", "within",
        "also", "just", "only", "very", "more", "most", "some", "any", "all", "each",
        "other", "such", "than", "then", "when", "where", "which", "while", "who",
        "whom", "whose", "what", "how", "why", "there", "here", "been", "being",
        "does", "did", "doing", "done", "get", "got", "one", "two", "first", "new",
        "now", "way", "well", "even", "back", "still", "because", "both", "those",
        "these", "same", "many", "much", "like", "make", "made", "take", "use",
        "used", "using", "said", "says", "see", "may", "however", "therefore",
        "thus", "hence", "although", "though", "since", "until", "unless", "whether",
    }
)

# Calibration constants for DiffMean / linear probe unified [0, 1) mapping (04_ Eq. 1.16):
# corpus null (z_std = 0) -> sigmoid(-b0) = 0.05; +2.5 sigma -> sigmoid(2.5*kappa - b0) = tanh(1) ~ 0.7616
_PROBE_B0 = -math.log(0.05 / 0.95)  # 2.944438979...
_PROBE_TARGET_LOGIT = math.log(math.tanh(1.0) / (1.0 - math.tanh(1.0)))  # 1.16143936...
_PROBE_KAPPA = (_PROBE_TARGET_LOGIT + _PROBE_B0) / 2.5  # 1.6423513...


def _is_semantic_token_piece(piece: str) -> bool:
    """Return True if a decoded BPE/SentencePiece token is a clean semantic word."""
    cleaned = piece.replace("▁", " ").replace("Ġ", " ").strip()
    if not cleaned:
        return False
    if not _ALPHA_WORD_RE.match(cleaned):
        return False
    return cleaned.lower() not in ENGLISH_STOPWORDS



def concept_consistent_margin(
    margin_views: torch.Tensor, s_pos: torch.Tensor, best_concept_idx: torch.Tensor
) -> torch.Tensor:
    r"""Per-view margin of one concept: $s_{\text{pos}}[b, v, c_b] - \max_a s_{\text{neg}}[b, v, a]$.

    ``score_calibrated`` returns ``margin = max_c s_pos - max_a s_neg`` per view, so each view may pick a
    different concept, and an EoT aggregate over views then rewards concept flipping. Replacing the per-view
    maximum by the score of the concept chosen from the view mean (``best_concept_idx``) keeps any additive
    naturalness term already in ``margin_views``.

    Args:
        margin_views: ``(B, V)`` per-view margins from ``score_calibrated``.
        s_pos: ``(B, V, M)`` positive concept scores.
        best_concept_idx: ``(B,)`` concept index per item.
    """
    max_pos = s_pos.max(dim=-1).values  # (B, V)
    idx = best_concept_idx.to(device=s_pos.device, dtype=torch.long).view(-1, 1, 1).expand(-1, s_pos.shape[1], 1)
    s_fixed = s_pos.gather(-1, idx).squeeze(-1)  # (B, V)
    return margin_views - max_pos + s_fixed

@dataclass
class DiffMeanProbeBank:
    """Calibrated whitened-space DiffMean linear probes mapped onto ``(0, 1)``."""

    names: tuple[str, ...]
    directions: torch.Tensor  # (K_probe, d_white) float32 unit vectors
    null_means: torch.Tensor  # (K_probe,) float32
    null_stds: torch.Tensor  # (K_probe,) float32
    kappa: float = _PROBE_KAPPA
    b0: float = _PROBE_B0

    @torch.no_grad()
    def score(self, z_white: torch.Tensor) -> torch.Tensor:
        """Compute calibrated bounded probe activations in ``(0, 1)`` for ``[..., d_white]``."""
        if int(self.directions.shape[0]) == 0:
            return torch.empty((*z_white.shape[:-1], 0), dtype=torch.float32, device=z_white.device)
        z = F.normalize(z_white.float(), p=2, dim=-1, eps=1e-12)
        dirs = self.directions.to(device=z.device, dtype=torch.float32)
        mu = self.null_means.to(device=z.device, dtype=torch.float32)
        sd = self.null_stds.to(device=z.device, dtype=torch.float32).clamp_min(1e-6)
        proj = torch.matmul(z, dirs.T)
        z_std = (proj - mu) / sd
        return torch.sigmoid(self.kappa * z_std - self.b0)


def fit_diffmean_probes(
    named_positive_z: dict[str, torch.Tensor],
    reference_z: torch.Tensor,
    *,
    kappa: float = _PROBE_KAPPA,
    b0: float = _PROBE_B0,
) -> DiffMeanProbeBank:
    """Fit corpus-calibrated DiffMean probes in frozen whitened ``S^{d'-1}``."""
    ref = F.normalize(reference_z.detach().cpu().float(), p=2, dim=-1, eps=1e-12)
    ref_mean = ref.mean(dim=0)

    names: list[str] = []
    dirs: list[torch.Tensor] = []
    means: list[float] = []
    stds: list[float] = []

    for name, pos_z in named_positive_z.items():
        pos = F.normalize(pos_z.detach().cpu().float(), p=2, dim=-1, eps=1e-12)
        if int(pos.shape[0]) == 0:
            continue
        diff = pos.mean(dim=0) - ref_mean
        norm = float(torch.linalg.vector_norm(diff).item())
        if norm <= 1e-8:
            continue
        v = diff / norm
        ref_proj = ref @ v
        names.append(str(name))
        dirs.append(v)
        means.append(float(ref_proj.mean().item()))
        stds.append(max(1e-5, float(ref_proj.std(unbiased=False).item())))

    if not dirs:
        d_white = int(ref.shape[-1])
        return DiffMeanProbeBank(
            names=(),
            directions=torch.empty((0, d_white), dtype=torch.float32),
            null_means=torch.empty((0,), dtype=torch.float32),
            null_stds=torch.empty((0,), dtype=torch.float32),
            kappa=kappa,
            b0=b0,
        )

    return DiffMeanProbeBank(
        names=tuple(names),
        directions=torch.stack(dirs, dim=0),
        null_means=torch.tensor(means, dtype=torch.float32),
        null_stds=torch.tensor(stds, dtype=torch.float32),
        kappa=kappa,
        b0=b0,
    )


@dataclass
class CuratedConceptBank:
    """Offline-curated hybrid concept bank ``(D_+, D_-)`` with conditional-active scales."""

    pos_sae_indices: torch.Tensor  # (M_sae,) int64
    pos_scales: torch.Tensor  # (M_sae,) float32 conditional-active q75 scales s_k^+
    pos_frequencies: torch.Tensor  # (M_sae,) float32
    pos_top_tokens: list[list[str]]  # logit-lens top promoted tokens per concept
    neg_sae_indices: torch.Tensor  # (A_sae,) int64 high-freq syntax/structural latents
    neg_scales: torch.Tensor  # (A_sae,) float32 conditional-active q75 scales s_a^-
    pos_diffmean_probes: DiffMeanProbeBank | None = None
    neg_diffmean_probes: DiffMeanProbeBank | None = None
    stage_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def num_pos_sae(self) -> int:
        return int(self.pos_sae_indices.numel())

    @property
    def num_neg_sae(self) -> int:
        return int(self.neg_sae_indices.numel())

    @property
    def all_sae_indices(self) -> torch.Tensor:
        """Concatenated ``[pos_sae_indices, neg_sae_indices]`` for single-pass column slicing."""
        return torch.cat([self.pos_sae_indices, self.neg_sae_indices], dim=0)

    @property
    def total_pos_concepts(self) -> int:
        n_probe = len(self.pos_diffmean_probes.names) if self.pos_diffmean_probes is not None else 0
        return self.num_pos_sae + n_probe

    @property
    def total_neg_controls(self) -> int:
        n_probe = len(self.neg_diffmean_probes.names) if self.neg_diffmean_probes is not None else 0
        return self.num_neg_sae + n_probe

    @torch.no_grad()
    def score_calibrated(
        self,
        sae_pooled_all: torch.Tensor,
        *,
        z_white: torch.Tensor | None = None,
        r_nat: torch.Tensor | None = None,
        tau: float = 15.0,
    ) -> dict[str, torch.Tensor]:
        """Compute Eq. (M3) bounded ``tanh(a_k / s_k^+)`` and Eq. (M5) broad log-odds.

        Supports leading batch dims ``(B, M_all)`` or ``(B, V, M_all)`` where
        ``M_all = num_pos_sae + num_neg_sae`` (matching ``all_sae_indices``).
        """
        m_pos = self.num_pos_sae
        m_neg = self.num_neg_sae
        if int(sae_pooled_all.shape[-1]) != m_pos + m_neg:
            raise ValueError(
                f"Expected last dim {m_pos + m_neg} matching all_sae_indices, "
                f"got shape {tuple(sae_pooled_all.shape)}."
            )

        a_pos = sae_pooled_all[..., :m_pos].float().clamp_min(0.0)
        a_neg = sae_pooled_all[..., m_pos : m_pos + m_neg].float().clamp_min(0.0)
        sc_pos = self.pos_scales.to(device=a_pos.device, dtype=torch.float32).clamp_min(1e-4)
        sc_neg = self.neg_scales.to(device=a_neg.device, dtype=torch.float32).clamp_min(1e-4)

        s_pos_list = [torch.tanh(a_pos / sc_pos)] if m_pos > 0 else []
        s_neg_list = [torch.tanh(a_neg / sc_neg)] if m_neg > 0 else []

        if z_white is not None:
            if self.pos_diffmean_probes is not None and len(self.pos_diffmean_probes.names) > 0:
                s_pos_list.append(self.pos_diffmean_probes.score(z_white).to(device=a_pos.device))
            if self.neg_diffmean_probes is not None and len(self.neg_diffmean_probes.names) > 0:
                s_neg_list.append(self.neg_diffmean_probes.score(z_white).to(device=a_pos.device))

        lead_shape = sae_pooled_all.shape[:-1]
        if s_pos_list:
            s_pos = torch.cat(s_pos_list, dim=-1)  # (..., M_total)
        else:
            s_pos = torch.zeros((*lead_shape, 1), dtype=torch.float32, device=a_pos.device)
        if s_neg_list:
            s_neg = torch.cat(s_neg_list, dim=-1)  # (..., A_total)
        else:
            s_neg = torch.zeros((*s_pos.shape[:-1], 1), dtype=torch.float32, device=s_pos.device)

        m_tot = int(s_pos.shape[-1])
        a_tot = int(s_neg.shape[-1])
        lse_pos = (torch.logsumexp(tau * s_pos, dim=-1) - math.log(max(1, m_tot))) / tau
        lse_neg = (torch.logsumexp(tau * s_neg, dim=-1) - math.log(max(1, a_tot))) / tau
        u_broad = lse_pos - lse_neg

        max_pos, best_idx = s_pos.max(dim=-1)
        max_neg = s_neg.max(dim=-1).values
        margin = max_pos - max_neg

        if r_nat is not None:
            rn = r_nat.to(device=u_broad.device, dtype=torch.float32)
            while rn.ndim < u_broad.ndim:
                rn = rn.unsqueeze(-1)
            u_broad = u_broad + rn
            margin = margin + rn

        return {
            "s_pos": s_pos,
            "s_neg": s_neg,
            "u_broad": u_broad,
            "margin": margin,
            "max_pos": max_pos,
            "max_neg": max_neg,
            "best_concept_idx": best_idx,
        }


@dataclass
class CurationConfig:
    """Configuration for the offline 7-Stage Concept Curator."""

    target_m: int = 128
    target_neg_sae: int = 16
    f_min: float = 2e-4
    f_max: float = 0.10
    max_feature_index: int | None = None
    logit_lens_top_k: int = 10
    min_semantic_token_frac: float = 0.40
    max_single_token_conc: float = 0.70
    max_early_pos_conc: float = 0.70
    dedup_threshold: float = 0.70
    scale_quantile: float = 0.75
    top_q: float = 0.20
    batch_size: int = 32
    max_length: int = 96


def curate_concept_bank(
    encoder: LLMTeacherSAEEncoder,
    whitening: FrozenWhiteningProjection,
    reference_texts: Sequence[str],
    *,
    degeneracy_examples: dict[str, Sequence[str]] | None = None,
    diffmean_anchor_examples: dict[str, Sequence[str]] | None = None,
    config: CurationConfig | None = None,
) -> CuratedConceptBank:
    """Run the offline 7-Stage Concept Curation pipeline on ``reference_texts``."""
    if encoder.sae is None:
        raise ValueError("curate_concept_bank requires an encoder with a loaded PureTorchSAE.")
    if not whitening.is_frozen:
        raise RuntimeError("FrozenWhiteningProjection must be fitted and frozen before curation.")

    cfg = config or CurationConfig()
    sae = encoder.sae
    d_sae = sae.d_sae
    rel_depth = float(encoder.hook_layer) / float(max(1, encoder.num_layers))

    # Stage 2: Optional coarse-hierarchy width cap (e.g. Matryoshka prefix)
    width_limit = d_sae if cfg.max_feature_index is None else min(d_sae, int(cfg.max_feature_index))

    # Pass 1 over reference corpus: collect per-token firing counts, pooled residuals,
    # and per-document top-q activations for Stage 3 (frequency), Stage 5 (lexical/pos),
    # and Stage 6 (co-activation + q75 calibration).
    total_content_tokens = 0
    fire_counts = torch.zeros(width_limit, dtype=torch.int64)
    pos_early_counts = torch.zeros(width_limit, dtype=torch.int64)
    ref_doc_fire_counts = torch.zeros(width_limit, dtype=torch.int64)
    ref_doc_act_sums = torch.zeros(width_limit, dtype=torch.float64)
    # Track per-feature token-id firing histograms only on top-firing positions via sparse pass
    all_pooled_res: list[torch.Tensor] = []
    # Store sparse pooled document activations once we filter Stage 3 (memory-light!)
    doc_hidden_chunks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    text_list = [str(t) for t in reference_texts]
    for start in range(0, len(text_list), cfg.batch_size):
        chunk = text_list[start : start + cfg.batch_size]
        enc = encoder.encode_batch(
            chunk,
            prefix_kv=None,
            concept_idx=None,
            top_q=cfg.top_q,
            max_length=cfg.max_length,
            return_hidden_at_hook=True,
            return_dark_matter=False,
            return_token_acts=True,
        )
        assert enc.hidden_at_hook is not None
        h_cpu = enc.hidden_at_hook.detach().cpu()
        c_mask = enc.content_mask
        suf_ids = enc.suffix_input_ids
        all_pooled_res.append(enc.pooled_residual)
        if enc.sae_pooled is not None:
            sp_w = enc.sae_pooled[:, :width_limit]
            ref_doc_fire_counts += (sp_w > 0).sum(dim=0)
            ref_doc_act_sums += sp_w.to(torch.float64).sum(dim=0)

        # Evaluate per-token SAE on valid content tokens only
        b_sz, s_len, _ = h_cpu.shape
        valid_flat = c_mask.reshape(-1)
        h_valid = h_cpu.reshape(-1, sae.d_model)[valid_flat]
        n_tok = int(h_valid.shape[0])
        total_content_tokens += n_tok
        if n_tok == 0:
            continue

        # Compute content-relative positions (0, 1, 2, ...) inside each sequence
        rel_pos = torch.cumsum(c_mask.long(), dim=1) - 1
        rel_pos_valid = rel_pos.reshape(-1)[valid_flat]
        early_valid = rel_pos_valid < 2

        assert enc.token_acts is not None  # the activations that encode_batch already computed on these tokens
        acts_valid = enc.token_acts[:, :width_limit]
        active_mask = acts_valid > 0
        fire_counts += active_mask.sum(dim=0)
        if bool(early_valid.any().item()):
            pos_early_counts += active_mask[early_valid].sum(dim=0)

        doc_hidden_chunks.append((h_cpu, c_mask, suf_ids))

    ref_residuals = torch.cat(all_pooled_res, dim=0)
    ref_z_white = whitening.transform(ref_residuals, dtype=torch.float32)

    freqs = fire_counts.float() / float(max(1, total_content_tokens))

    # Stage 3: Frequency-band filtering
    in_band_mask = (freqs >= cfg.f_min) & (freqs <= cfg.f_max)
    # Require at least 3 active token hits for reliable quantile & lexical estimates
    min_hits = max(3, int(round(cfg.f_min * total_content_tokens)))
    in_band_mask = in_band_mask & (fire_counts >= min_hits)
    stage3_idx = torch.nonzero(in_band_mask, as_tuple=False).reshape(-1)

    # High-frequency structural candidates for Stage 7 D_-
    high_freq_idx = torch.nonzero(freqs > cfg.f_max, as_tuple=False).reshape(-1)
    if high_freq_idx.numel() > 0:
        order_hf = torch.argsort(freqs[high_freq_idx], descending=True)
        high_freq_idx = high_freq_idx[order_hf]

    # Stage 5a (early position check) + Stage 4 (Logit-lens output-causal alignment)
    early_frac = pos_early_counts.float() / fire_counts.float().clamp_min(1.0)
    stage3_early_ok = stage3_idx[early_frac[stage3_idx] <= cfg.max_early_pos_conc]

    # Cap Stage 4 logit-lens evaluation to top 2048 candidates (sorted near mid-band freq)
    if stage3_early_ok.numel() > 2048:
        log_dist = (torch.log(freqs[stage3_early_ok].clamp_min(1e-8)) - math.log(0.01)).abs()
        keep_order = torch.argsort(log_dist)[:2048]
        stage4_pool = stage3_early_ok[keep_order]
    else:
        stage4_pool = stage3_early_ok

    stage4_survivors: list[int] = []
    stage4_scores: dict[int, float] = {}
    stage4_top_tokens: dict[int, list[str]] = {}

    if stage4_pool.numel() > 0 and sae.W_dec is not None:
        dec_vecs = sae.W_dec.detach().cpu().index_select(0, stage4_pool)
        top_ids, top_vals = encoder.logit_lens_top_tokens(
            dec_vecs, top_k=cfg.logit_lens_top_k, batch_size=256
        )
        for row_i, feat_i in enumerate(stage4_pool.tolist()):
            tok_ids_row = top_ids[row_i].tolist()
            pieces = [encoder.tokenizer.decode([tid]) for tid in tok_ids_row]
            sem_hits = sum(1 for p in pieces if _is_semantic_token_piece(p))
            sem_frac = float(sem_hits) / float(max(1, len(pieces)))
            margin = float((top_vals[row_i, 0] - top_vals[row_i, -1]).item())
            if sem_frac >= cfg.min_semantic_token_frac:
                stage4_survivors.append(int(feat_i))
                stage4_scores[int(feat_i)] = sem_frac + 0.05 * max(0.0, min(margin, 10.0))
                stage4_top_tokens[int(feat_i)] = [p.strip() for p in pieces[:5]]
    else:
        stage4_survivors = stage4_pool.tolist()
        for feat_i in stage4_survivors:
            stage4_scores[int(feat_i)] = 0.5
            stage4_top_tokens[int(feat_i)] = []

    # Stage 5b: Single-token lexical concentration check + pooled doc activations on survivors
    cand_idx_t = torch.tensor(stage4_survivors, dtype=torch.long)
    neg_pool_t = high_freq_idx[: min(64, int(high_freq_idx.numel()))]

    stage5_survivors: list[int] = []
    doc_acts_cand_chunks: list[torch.Tensor] = []
    doc_acts_neg_chunks: list[torch.Tensor] = []
    token_id_hist: list[dict[int, int]] = [{} for _ in range(len(stage4_survivors))]

    has_degen_examples = bool(degeneracy_examples) and any(
        bool(exs) for exs in degeneracy_examples.values()
    )
    for h_cpu, c_mask, suf_ids in doc_hidden_chunks:
        h_dev = h_cpu.to(encoder.device)
        if cand_idx_t.numel() > 0:
            per_tok_c = sae.encode_concepts(h_dev, cand_idx_t).cpu()  # (B, S, C)
            pooled_c = trimmed_top_q_pool(per_tok_c, c_mask, q=cfg.top_q)
            doc_acts_cand_chunks.append(pooled_c)

            # Accumulate activating token IDs per candidate feature
            valid_pos = torch.nonzero(c_mask, as_tuple=False)  # (N_v, 2)
            tok_ids_v = suf_ids[valid_pos[:, 0], valid_pos[:, 1]]
            acts_v = per_tok_c[valid_pos[:, 0], valid_pos[:, 1]]  # (N_v, C)
            nz_r, nz_c = torch.nonzero(acts_v > 0, as_tuple=True)
            for r_i, c_i in zip(nz_r.tolist(), nz_c.tolist()):
                tid = int(tok_ids_v[r_i].item())
                hist = token_id_hist[c_i]
                hist[tid] = hist.get(tid, 0) + 1

        if (not has_degen_examples) and neg_pool_t.numel() > 0:
            per_tok_n = sae.encode_concepts(h_dev, neg_pool_t).cpu()
            pooled_n = trimmed_top_q_pool(per_tok_n, c_mask, q=cfg.top_q)
            doc_acts_neg_chunks.append(pooled_n)

    doc_acts_cand = (
        torch.cat(doc_acts_cand_chunks, dim=0)
        if doc_acts_cand_chunks
        else torch.empty((len(text_list), 0), dtype=torch.float32)
    )
    doc_acts_neg = (
        torch.cat(doc_acts_neg_chunks, dim=0)
        if doc_acts_neg_chunks
        else torch.empty((len(text_list), 0), dtype=torch.float32)
    )

    surv_local_indices: list[int] = []
    for local_i, feat_i in enumerate(stage4_survivors):
        hist = token_id_hist[local_i]
        tot_hits = sum(hist.values())
        if tot_hits < 3:
            continue
        max_tok_id, max_tok_cnt = max(hist.items(), key=lambda kv: kv[1])
        conc = float(max_tok_cnt) / float(tot_hits)
        if conc > cfg.max_single_token_conc:
            continue
        # Reject features whose dominant input trigger token is pure punctuation/stopword
        dom_piece = encoder.tokenizer.decode([max_tok_id])
        if conc > 0.50 and not _is_semantic_token_piece(dom_piece):
            continue
        surv_local_indices.append(local_i)
        stage5_survivors.append(feat_i)

    # Stage 6: Greedy cluster deduplication on max(|cos(d_i, d_j)|, |corr(a_i, a_j)|) >= dedup_threshold
    # Rank Stage 5 survivors by output-causal score + lexical entropy
    ranked_local = sorted(
        surv_local_indices,
        key=lambda li: (
            stage4_scores.get(stage4_survivors[li], 0.0),
            len(token_id_hist[li]),
        ),
        reverse=True,
    )

    selected_feat_ids: list[int] = []
    selected_scales: list[float] = []
    selected_freqs: list[float] = []
    selected_tokens: list[list[str]] = []

    if ranked_local:
        sub_feat_ids = torch.tensor([stage4_survivors[li] for li in ranked_local], dtype=torch.long)
        sub_acts = doc_acts_cand[:, ranked_local]  # (N_ref, R)
        # Centered normalized activation vectors for fast Pearson co-activation correlation
        ac = sub_acts - sub_acts.mean(dim=0, keepdim=True)
        ac_norm = F.normalize(ac, p=2, dim=0, eps=1e-12)
        if sae.W_dec is not None:
            dec_sub = F.normalize(
                sae.W_dec.detach().cpu().float().index_select(0, sub_feat_ids),
                p=2,
                dim=-1,
                eps=1e-12,
            )
        else:
            dec_sub = None

        kept_positions: list[int] = []
        for pos_i in range(len(ranked_local)):
            if len(kept_positions) >= cfg.target_m:
                break
            col_a = sub_acts[:, pos_i]
            pos_vals = col_a[col_a > 0]
            if int(pos_vals.numel()) < 2:
                continue

            is_dup = False
            if kept_positions:
                kept_t = torch.tensor(kept_positions, dtype=torch.long)
                corr = (ac_norm[:, kept_t].T @ ac_norm[:, pos_i]).abs().max().item()
                if corr >= cfg.dedup_threshold:
                    is_dup = True
                elif dec_sub is not None:
                    dcos = (dec_sub.index_select(0, kept_t) @ dec_sub[pos_i]).abs().max().item()
                    if dcos >= cfg.dedup_threshold:
                        is_dup = True
            if is_dup:
                continue

            kept_positions.append(pos_i)
            feat_i = int(sub_feat_ids[pos_i].item())
            q_scale = float(torch.quantile(pos_vals.float(), cfg.scale_quantile).item())
            selected_feat_ids.append(feat_i)
            selected_scales.append(max(1e-4, q_scale))
            selected_freqs.append(float(freqs[feat_i].item()))
            selected_tokens.append(stage4_top_tokens.get(feat_i, []))

    # Stage 7: Degeneracy Negative Bank D_-
    # CRITICAL GUARD: NEVER put normal-corpus prose punctuation (',', '.', '<eos>', '\n') or
    # ordinary English grammar latents into D_-! High-frequency normal-corpus latents (ref_doc_frac
    # ~ 0.95-1.00 on clean Wikipedia, e.g. Gemma Scope 2 comma/period/EOS latents) penalize fluent
    # prose MORE than gibberish or boilerplate. Instead:
    #   (a) When offline degeneracy_examples are provided, select SAE latents strictly ENRICHED on
    #       degeneracy examples while staying quiet on clean reference prose (ref_doc_frac <= 0.10,
    #       enrichment >= 3.0x), balanced across degeneracy categories and disjoint from D_+.
    #   (b) Always pair with calibrated whitened DiffMean degeneracy probes.
    n_ref_docs = max(1, len(text_list))
    ref_doc_frac = ref_doc_fire_counts.float() / float(n_ref_docs)
    ref_doc_mean = (ref_doc_act_sums / float(n_ref_docs)).float()

    pos_diffmean: DiffMeanProbeBank | None = None
    if diffmean_anchor_examples:
        pos_z_map: dict[str, torch.Tensor] = {}
        for name, ex_texts in diffmean_anchor_examples.items():
            if not ex_texts:
                continue
            enc_ex = encoder.encode_batch(list(ex_texts), max_length=cfg.max_length)
            pos_z_map[name] = whitening.transform(enc_ex.pooled_residual, dtype=torch.float32)
        pos_diffmean = fit_diffmean_probes(pos_z_map, ref_z_white)

    neg_feat_ids: list[int] = []
    neg_scales: list[float] = []
    neg_diffmean: DiffMeanProbeBank | None = None
    pos_set = set(selected_feat_ids)

    if has_degen_examples:
        assert degeneracy_examples is not None
        neg_z_map: dict[str, torch.Tensor] = {}
        cat_acts_map: dict[str, torch.Tensor] = {}
        all_deg_acts_list: list[torch.Tensor] = []
        for name, ex_texts in degeneracy_examples.items():
            if not ex_texts:
                continue
            enc_ex = encoder.encode_batch(
                list(ex_texts),
                concept_idx=None,
                top_q=cfg.top_q,
                max_length=cfg.max_length,
            )
            neg_z_map[name] = whitening.transform(enc_ex.pooled_residual, dtype=torch.float32)
            if enc_ex.sae_pooled is not None:
                acts_cat = enc_ex.sae_pooled[:, :width_limit].float()
                cat_acts_map[name] = acts_cat
                all_deg_acts_list.append(acts_cat)
        neg_diffmean = fit_diffmean_probes(neg_z_map, ref_z_white)

        if all_deg_acts_list and cfg.target_neg_sae > 0:
            all_deg_acts = torch.cat(all_deg_acts_list, dim=0)
            # Rank candidate degeneracy-enriched latents per category (quiet on clean reference prose!)
            per_cat_ranked: list[list[int]] = []
            for cat_acts in cat_acts_map.values():
                c_frac = (cat_acts > 0).float().mean(dim=0)
                c_mean = cat_acts.mean(dim=0)
                # Strict normal-prose quietness + strong degeneracy enrichment
                elig = (
                    (ref_doc_frac <= 0.10)
                    & (c_frac >= 0.40)
                    & ((cat_acts > 0).sum(dim=0) >= 2)
                    & (c_mean >= 3.0 * ref_doc_mean.clamp_min(0.5))
                )
                elig_idx = torch.nonzero(elig, as_tuple=False).reshape(-1)
                if elig_idx.numel() > 0:
                    enrich = c_mean[elig_idx] / (ref_doc_mean[elig_idx] + 1.0)
                    order = torch.argsort(enrich, descending=True)
                    per_cat_ranked.append([int(elig_idx[i].item()) for i in order.tolist() if int(elig_idx[i].item()) not in pos_set])

            # Round-robin across degeneracy categories with decoder-cosine dedup (< 0.85)
            chosen_dec_vecs: list[torch.Tensor] = []
            chosen_set: set[int] = set()
            cat_ptrs = [0] * len(per_cat_ranked)
            while len(neg_feat_ids) < cfg.target_neg_sae and per_cat_ranked:
                progressed = False
                for c_idx, ranked_list in enumerate(per_cat_ranked):
                    if len(neg_feat_ids) >= cfg.target_neg_sae:
                        break
                    while cat_ptrs[c_idx] < len(ranked_list):
                        fid = ranked_list[cat_ptrs[c_idx]]
                        cat_ptrs[c_idx] += 1
                        if fid in chosen_set or fid in pos_set:
                            continue
                        if sae.W_dec is not None:
                            d_vec = F.normalize(sae.W_dec[fid].detach().cpu().float(), p=2, dim=0, eps=1e-12)
                            if chosen_dec_vecs:
                                max_cos = max(abs(float(torch.dot(d_vec, prev).item())) for prev in chosen_dec_vecs)
                                if max_cos >= 0.85:
                                    continue
                        else:
                            d_vec = None
                        col_d = all_deg_acts[:, fid]
                        pos_d = col_d[col_d > 0]
                        if int(pos_d.numel()) < 2:
                            continue
                        chosen_set.add(fid)
                        if d_vec is not None:
                            chosen_dec_vecs.append(d_vec)
                        neg_feat_ids.append(fid)
                        neg_scales.append(max(1e-4, float(torch.quantile(pos_d, cfg.scale_quantile).item())))
                        progressed = True
                        break
                if not progressed:
                    break
    elif neg_pool_t.numel() > 0 and int(doc_acts_neg.shape[1]) > 0:
        # Fallback when no degeneracy_examples are given: only keep non-alphabetic latents that
        # are NOT ubiquitous in normal reference prose (ref_doc_frac <= 0.25).
        neg_is_degen: list[bool] = []
        if sae.W_dec is not None:
            neg_dec = sae.W_dec.detach().cpu().index_select(0, neg_pool_t)
            neg_top_ids, _ = encoder.logit_lens_top_tokens(neg_dec, top_k=8, batch_size=64)
            for row_i in range(int(neg_pool_t.numel())):
                pieces = [encoder.tokenizer.decode([tid]) for tid in neg_top_ids[row_i].tolist()]
                alpha_words = sum(
                    1 for p in pieces if p.replace("▁", " ").replace("Ġ", " ").strip().isalpha()
                )
                fid = int(neg_pool_t[row_i].item())
                neg_is_degen.append((alpha_words <= 2) and (float(ref_doc_frac[fid].item()) <= 0.25))
        else:
            neg_is_degen = [
                float(ref_doc_frac[int(neg_pool_t[row_i].item())].item()) <= 0.25
                for row_i in range(int(neg_pool_t.numel()))
            ]

        for local_i in range(int(neg_pool_t.numel())):
            if len(neg_feat_ids) >= cfg.target_neg_sae:
                break
            if not neg_is_degen[local_i]:
                continue
            col_n = doc_acts_neg[:, local_i]
            pos_n = col_n[col_n > 0]
            if int(pos_n.numel()) < 2:
                continue
            neg_feat_ids.append(int(neg_pool_t[local_i].item()))
            neg_scales.append(max(1e-4, float(torch.quantile(pos_n.float(), cfg.scale_quantile).item())))

    stage_stats = {
        "stage1_hook_layer": encoder.hook_layer,
        "stage1_num_layers": encoder.num_layers,
        "stage1_rel_depth": round(rel_depth, 4),
        "stage2_width_considered": width_limit,
        "total_content_tokens": total_content_tokens,
        "stage3_freq_band_survivors": int(stage3_idx.numel()),
        "stage3_early_pos_survivors": int(stage3_early_ok.numel()),
        "stage4_logit_lens_survivors": len(stage4_survivors),
        "stage5_lexical_survivors": len(stage5_survivors),
        "stage6_dedup_selected_m": len(selected_feat_ids),
        "stage6_diffmean_anchors": len(pos_diffmean.names) if pos_diffmean is not None else 0,
        "stage7_neg_sae_count": len(neg_feat_ids),
        "stage7_neg_diffmean_count": len(neg_diffmean.names) if neg_diffmean is not None else 0,
    }

    return CuratedConceptBank(
        pos_sae_indices=torch.tensor(selected_feat_ids, dtype=torch.long),
        pos_scales=torch.tensor(selected_scales, dtype=torch.float32),
        pos_frequencies=torch.tensor(selected_freqs, dtype=torch.float32),
        pos_top_tokens=selected_tokens,
        neg_sae_indices=torch.tensor(neg_feat_ids, dtype=torch.long),
        neg_scales=torch.tensor(neg_scales, dtype=torch.float32),
        pos_diffmean_probes=pos_diffmean,
        neg_diffmean_probes=neg_diffmean,
        stage_stats=stage_stats,
    )

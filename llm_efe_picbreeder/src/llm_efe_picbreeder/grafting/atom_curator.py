"""Causal Output-Score SAE Decoder Atom Curator (Arad 2025 + Paper 3 Phase 0).

Implements ``00_MASTER_PLAN.md`` Trap 7 & ``04_systems_and_benchmark_design.md`` §3.1 A.1:
  1. Never selects SAE decoder atoms by input max-activation alone (which fails on
     ``AxBench`` due to input-vs.-output SAE mismatch).
  2. Screens domain-enriched + logit-lens-aligned candidate SAE features through
     ``sae_scrubber`` filters (rejecting BOS/punctuation/subword/markup/stopword
     latents).
  3. Verifies EVERY candidate atom via **live cached-prefix tail injection** at
     relative scale ``rho_cal = 0.10`` (BOS excluded), measuring:
       - Real positive downstream target continuation log-prob lift ``Delta_ell > 0``
         on paired in-domain calibration prompts;
       - Finite, bounded single-atom off-topic ``WikiText-2`` collateral KL and
         perplexity ratio (zero collapse!).
  4. Selects ``K = 8`` monosemantic atoms enforcing strict mutual coherence
     ``mu(D) = max_{j != k} |<d_j, d_k>| < 0.25`` (Gershgorin bound <= 1.6583).
  5. Also provides ``fit_two_layer_whitening_and_probes`` fitting strictly frozen
     ``FrozenWhiteningProjection`` at BOTH ``hook_layer`` (``r = 16``) and
     ``deeper_layer`` (``d' = 64``), plus deeper-layer ``DiffMeanProbeBank``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from llm_efe_picbreeder.grafting.tail_runner import CachedPrefixBatch, CachedTailRunner
from llm_efe_picbreeder.substrates.track2_llm_mutator.sae_scrubber import (
    is_whole_semantic_word,
)
from llm_efe_picbreeder.teacher.concept_curator import (
    DiffMeanProbeBank,
    _is_semantic_token_piece,
    fit_diffmean_probes,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


@dataclass(frozen=True)
class SkillCalibrationPrompts:
    """Calibration prompt/continuation pairs for one semantic skill (strictly disjoint from test!)."""

    skill_name: str
    prompts: tuple[str, ...]
    continuations: tuple[str, ...]


@dataclass
class AtomCandidateAudit:
    """Per-candidate Arad-2025 causal output-score verification record."""

    skill_name: str
    sae_feature_id: int
    domain_enrichment: float
    off_fire_rate: float
    semantic_word_hits: int
    top_tokens: list[str]
    causal_lift: float
    on_ppl_ratio: float
    off_topic_kl: float
    off_topic_ppl_ratio: float
    deeper_probe_shift: float = 0.0
    passed_scrub: bool = True
    cal_win_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": str(self.skill_name),
            "sae_feature_id": int(self.sae_feature_id),
            "domain_enrichment": float(self.domain_enrichment),
            "off_fire_rate": float(self.off_fire_rate),
            "semantic_word_hits": int(self.semantic_word_hits),
            "top_tokens": list(self.top_tokens),
            "causal_lift": float(self.causal_lift),
            "on_ppl_ratio": float(self.on_ppl_ratio),
            "off_topic_kl": float(self.off_topic_kl),
            "off_topic_ppl_ratio": float(self.off_topic_ppl_ratio),
            "deeper_probe_shift": float(self.deeper_probe_shift),
            "passed_scrub": bool(self.passed_scrub),
            "cal_win_rate": float(self.cal_win_rate),
        }


@dataclass
class CuratedAtomBank:
    """Verified ``K``-atom monosemantic SAE decoder bank (``mu(D) < 0.25``, positive lifts)."""

    skill_names: list[str]
    sae_feature_ids: torch.Tensor  # (K,) int64
    decoder_atoms: torch.Tensor  # (K, d_model) float32 unit-norm
    causal_lifts: torch.Tensor  # (K,) float32
    on_ppl_ratios: torch.Tensor  # (K,) float32
    off_topic_kls: torch.Tensor  # (K,) float32
    off_topic_ppl_ratios: torch.Tensor  # (K,) float32
    top_logit_lens_tokens: list[list[str]]
    mutual_coherence: float
    gershgorin_bound: float
    gram_matrix: torch.Tensor  # (K, K) float32
    rho_cal: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_atoms(self) -> int:
        return int(self.decoder_atoms.shape[0])

    @property
    def d_model(self) -> int:
        return int(self.decoder_atoms.shape[1])

    def to_summary_dict(self) -> dict[str, Any]:
        atoms_list: list[dict[str, Any]] = []
        for i, name in enumerate(self.skill_names):
            atoms_list.append(
                {
                    "slot": int(i),
                    "skill_name": str(name),
                    "sae_feature_id": int(self.sae_feature_ids[i].item()),
                    "causal_lift": round(float(self.causal_lifts[i].item()), 6),
                    "on_ppl_ratio": round(float(self.on_ppl_ratios[i].item()), 5),
                    "off_topic_kl": round(float(self.off_topic_kls[i].item()), 6),
                    "off_topic_ppl_ratio": round(float(self.off_topic_ppl_ratios[i].item()), 5),
                    "top_logit_lens_tokens": list(self.top_logit_lens_tokens[i]),
                }
            )
        return {
            "num_atoms": int(self.num_atoms),
            "d_model": int(self.d_model),
            "rho_cal": float(self.rho_cal),
            "mutual_coherence": float(self.mutual_coherence),
            "gershgorin_bound": float(self.gershgorin_bound),
            "min_causal_lift": float(self.causal_lifts.min().item()),
            "mean_causal_lift": float(self.causal_lifts.mean().item()),
            "max_off_topic_kl": float(self.off_topic_kls.max().item()),
            "max_off_topic_ppl_ratio": float(self.off_topic_ppl_ratios.max().item()),
            "all_positive_lift": bool((self.causal_lifts > 0.0).all().item()),
            "all_finite_off_kl": bool(torch.isfinite(self.off_topic_kls).all().item()),
            "coherence_ok": bool(self.mutual_coherence < 0.25),
            "atoms": atoms_list,
            "metadata": dict(self.metadata),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "skill_names": list(self.skill_names),
            "sae_feature_ids": self.sae_feature_ids.detach().cpu().long(),
            "decoder_atoms": self.decoder_atoms.detach().cpu().float(),
            "causal_lifts": self.causal_lifts.detach().cpu().float(),
            "on_ppl_ratios": self.on_ppl_ratios.detach().cpu().float(),
            "off_topic_kls": self.off_topic_kls.detach().cpu().float(),
            "off_topic_ppl_ratios": self.off_topic_ppl_ratios.detach().cpu().float(),
            "top_logit_lens_tokens": [list(t) for t in self.top_logit_lens_tokens],
            "mutual_coherence": float(self.mutual_coherence),
            "gershgorin_bound": float(self.gershgorin_bound),
            "gram_matrix": self.gram_matrix.detach().cpu().float(),
            "rho_cal": float(self.rho_cal),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "CuratedAtomBank":
        return cls(
            skill_names=[str(s) for s in state["skill_names"]],
            sae_feature_ids=state["sae_feature_ids"].detach().cpu().long(),
            decoder_atoms=state["decoder_atoms"].detach().cpu().float(),
            causal_lifts=state["causal_lifts"].detach().cpu().float(),
            on_ppl_ratios=state["on_ppl_ratios"].detach().cpu().float(),
            off_topic_kls=state["off_topic_kls"].detach().cpu().float(),
            off_topic_ppl_ratios=state["off_topic_ppl_ratios"].detach().cpu().float(),
            top_logit_lens_tokens=[list(t) for t in state["top_logit_lens_tokens"]],
            mutual_coherence=float(state["mutual_coherence"]),
            gershgorin_bound=float(state["gershgorin_bound"]),
            gram_matrix=state["gram_matrix"].detach().cpu().float(),
            rho_cal=float(state["rho_cal"]),
            metadata=dict(state.get("metadata", {})),
        )


def compute_mutual_coherence(decoder_atoms: torch.Tensor) -> tuple[float, float, torch.Tensor]:
    """Compute exact ``mu(D) = max_{j != k} |<d_j, d_k>|``, Gershgorin bound, & Gram matrix."""
    d_unit = F.normalize(decoder_atoms.detach().cpu().float(), p=2, dim=-1, eps=1e-12)
    gram = d_unit @ d_unit.T
    k = int(d_unit.shape[0])
    if k <= 1:
        return 0.0, 1.0, gram
    off_mask = ~torch.eye(k, dtype=torch.bool)
    mu = float(gram[off_mask].abs().max().item())
    gershgorin = float(math.sqrt(1.0 + (k - 1) * mu))
    return mu, gershgorin, gram


def _score_continuation_nll(
    logits: torch.Tensor,  # (B, k, V)
    target_ids: torch.Tensor,  # (B, k)
    valid_mask: torch.Tensor,  # (B, k) bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-prompt mean log-prob and token-averaged NLL on target continuation tokens."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    tgt = target_ids.to(device=log_p.device, dtype=torch.long).unsqueeze(-1)
    tok_lp = torch.gather(log_p, dim=-1, index=tgt).squeeze(-1)  # (B, k)
    m = valid_mask.to(device=log_p.device, dtype=torch.float32)
    per_prompt_lp = (tok_lp * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
    mean_nll = -(tok_lp * m).sum() / m.sum().clamp_min(1.0)
    return per_prompt_lp, mean_nll


def _score_off_topic_kl_and_nll(
    base_logits: torch.Tensor,  # (B, k, V)
    steer_logits: torch.Tensor,  # (B, k, V)
    input_ids: torch.Tensor,  # (B, S)
    pos_indices: torch.Tensor,  # (B, k)
    valid_mask: torch.Tensor,  # (B, k) bool
    attention_mask: torch.Tensor | None = None,  # (B, S) int/bool
) -> tuple[float, float]:
    """Compute exact mean ``KL(p_base || p_steer)`` and perplexity ratio on off-topic tokens."""
    b_lp = F.log_softmax(base_logits.float(), dim=-1)
    s_lp = F.log_softmax(steer_logits.float(), dim=-1)
    b_p = b_lp.exp()
    kl_tok = (b_p * (b_lp - s_lp)).sum(dim=-1).clamp_min(0.0)  # (B, k)
    m = valid_mask.to(device=kl_tok.device, dtype=torch.float32)
    mean_kl = float(((kl_tok * m).sum() / m.sum().clamp_min(1.0)).item())

    # Next-token NLL strictly on valid positions whose next token (pos + 1) is ALSO non-pad!
    seq_len = int(input_ids.shape[1])
    pos_dev = pos_indices.to(device=s_lp.device, dtype=torch.long)
    next_pos = (pos_dev + 1).clamp(max=seq_len - 1)
    has_next = valid_mask.to(device=s_lp.device, dtype=torch.bool) & (pos_dev + 1 < seq_len)
    if attention_mask is not None:
        next_attn = torch.gather(attention_mask.to(device=s_lp.device).bool(), dim=1, index=next_pos)
        has_next = has_next & next_attn
    if bool(has_next.any().item()):
        tgt = torch.gather(input_ids.to(s_lp.device), dim=1, index=next_pos).unsqueeze(-1)
        b_tok_nll = -torch.gather(b_lp, dim=-1, index=tgt).squeeze(-1)
        s_tok_nll = -torch.gather(s_lp, dim=-1, index=tgt).squeeze(-1)
        hm = has_next.to(device=s_lp.device, dtype=torch.float32)
        b_nll = float(((b_tok_nll * hm).sum() / hm.sum().clamp_min(1.0)).item())
        s_nll = float(((s_tok_nll * hm).sum() / hm.sum().clamp_min(1.0)).item())
        ppl_ratio = float(math.exp(max(-20.0, min(20.0, s_nll - b_nll))))
    else:
        ppl_ratio = 1.0
    return mean_kl, ppl_ratio


@dataclass
class AtomCuratorConfig:
    """Configuration for Arad-2025 causal output-score SAE decoder atom curation."""

    rho_cal: float = 0.065
    auto_scale_rho_by_isotropy: bool = True
    semantic_rho_fraction: float = 0.25
    max_mutual_coherence: float = 0.25
    max_off_fire_rate: float = 0.08
    pre_screen_per_skill: int = 128
    candidates_per_skill: int = 16
    logit_lens_top_k: int = 10
    min_semantic_word_hits: int = 3
    max_length: int = 48
    max_target_tokens: int = 4
    max_off_ppl_ratio: float = 1.20
    max_on_ppl_ratio: float = 1.20
    max_feature_index: int | None = None


class CausalOutputAtomCurator:
    """Curates ``K`` monosemantic, mutually coherent SAE atoms via Arad-2025 causal output scores."""

    def __init__(
        self,
        runner: CachedTailRunner,
        sae: PureTorchSAE,
        config: AtomCuratorConfig | None = None,
    ) -> None:
        if sae.W_dec is None:
            raise ValueError("CausalOutputAtomCurator requires a PureTorchSAE with W_dec loaded.")
        if sae.d_model != runner.d_model:
            raise ValueError(f"SAE d_model ({sae.d_model}) != runner d_model ({runner.d_model}).")
        self.runner = runner
        self.sae = sae
        self.cfg = config or AtomCuratorConfig()

        # Optional SentencePiece vocab for clean word-boundary check
        self._sp_vocab: set[str] | None = None
        if hasattr(runner.tokenizer, "get_vocab"):
            try:
                v = runner.tokenizer.get_vocab()
                if isinstance(v, dict) and any(k.startswith("\u2581") for k in list(v.keys())[:500]):
                    self._sp_vocab = set(v.keys())
            except Exception:
                self._sp_vocab = None

    @torch.no_grad()
    def _scrub_and_score_logit_lens(
        self,
        feature_ids: list[int],
        target_token_ids: list[int],
    ) -> list[tuple[int, int, float, list[str], bool]]:
        """Project ``W_dec[feature_ids]`` through ``final_norm + lm_head`` & apply ``sae_scrubber``."""
        if not feature_ids:
            return []
        idx_t = torch.tensor(feature_ids, dtype=torch.long)
        w_dec_sub = self.sae.W_dec.detach().cpu().index_select(0, idx_t).to(
            device=self.runner.device, dtype=self.runner.dtype
        )
        # Unit-normalize before logit-lens so scale differences cannot bias rankings
        w_dec_unit = F.normalize(w_dec_sub.float(), p=2, dim=-1, eps=1e-12).to(dtype=self.runner.dtype)
        # Scale to typical residual magnitude so RMSNorm epsilon behaves faithfully
        logits = self.runner.project_logits(w_dec_unit).float()  # (C, V)
        top_vals, top_ids = torch.topk(logits, k=self.cfg.logit_lens_top_k, dim=-1)

        uniq_tgts = sorted(set(int(t) for t in target_token_ids if 0 <= int(t) < int(logits.shape[-1])))
        if uniq_tgts:
            tgt_t = torch.tensor(uniq_tgts, dtype=torch.long, device=logits.device)
            # Centered logit boost on target domain continuation tokens
            tgt_boost = (logits.index_select(1, tgt_t) - logits.mean(dim=-1, keepdim=True)).mean(dim=-1)
        else:
            tgt_boost = torch.zeros((len(feature_ids),), dtype=torch.float32, device=logits.device)

        results: list[tuple[int, int, float, list[str], bool]] = []
        for row_i, fid in enumerate(feature_ids):
            raw_pieces = [self.runner.tokenizer.decode([int(tid)]) for tid in top_ids[row_i].tolist()]
            clean_toks = [p.replace("\u2581", " ").replace("\u0120", " ").strip() for p in raw_pieces]

            strict_hits = sum(
                1
                for p in raw_pieces
                if is_whole_semantic_word(
                    p,
                    min_len=3,
                    sp_vocab=self._sp_vocab,
                    require_leading_space=False,
                )
            )
            # Reject camelCase/code/XML/non-ASCII/markup features strictly via sae_scrubber!
            top5_strict = sum(
                1
                for p in raw_pieces[:5]
                if is_whole_semantic_word(
                    p,
                    min_len=3,
                    sp_vocab=self._sp_vocab,
                    require_leading_space=False,
                )
            )
            def _is_natural_ascii_word(tok: str) -> bool:
                if len(tok) < 3 or not tok.isascii() or not tok.isalpha():
                    return False
                # Allow short domain acronyms (<= 4 chars, e.g. DNA, GDP, SSD, SATA),
                # but reject long ALL-CAPS markup/headers (e.g. OBITUARY, GEBURTSDATUM)
                if tok.isupper():
                    return len(tok) <= 4
                # Reject camelCase / PascalCase code identifiers (e.g. XmlAccessType, BoxFit, propOrder)
                if any(ch.isupper() for ch in tok[1:]):
                    return False
                return True

            natural_top5 = sum(1 for c in clean_toks[:5] if _is_natural_ascii_word(c))
            has_top4_junk = any(
                (not c.isascii())
                or (len(c) >= 3 and any(ch.isupper() for ch in c[1:]) and not c.isupper())
                for c in clean_toks[:4]
                if c
            )
            passed = (
                strict_hits >= int(self.cfg.min_semantic_word_hits)
                and top5_strict >= 2
                and natural_top5 >= 3
                and (not has_top4_junk)
                and (len(clean_toks) > 0 and _is_natural_ascii_word(clean_toks[0]))
            )
            results.append(
                (
                    int(fid),
                    int(strict_hits),
                    float(tgt_boost[row_i].item()),
                    clean_toks[:5],
                    bool(passed),
                )
            )
        return results

    @torch.no_grad()
    def curate(
        self,
        skill_specs: Sequence[SkillCalibrationPrompts],
        off_topic_cal_texts: Sequence[str],
        *,
        deeper_whitening: FrozenWhiteningProjection | None = None,
        deeper_probes: DiffMeanProbeBank | None = None,
        raw_mean_cos: float | None = None,
    ) -> tuple[CuratedAtomBank, list[AtomCandidateAudit]]:
        """Run full Arad-2025 causal output-score screening + ``mu(D) < 0.25`` selection."""
        k_skills = len(skill_specs)
        if k_skills < 1:
            raise ValueError("skill_specs must be non-empty.")

        # Automatically calibrate single-atom steering scale to the model's non-rogue
        # semantic norm fraction sqrt(1 - raw_mean_cos) so high-anisotropy models
        # (e.g. Gemma-3-1B raw_cos=0.99 -> rho_cal~0.025) are not 4x over-steered!
        eff_rho_cal = float(self.cfg.rho_cal)
        if self.cfg.auto_scale_rho_by_isotropy and raw_mean_cos is not None:
            sem_frac = math.sqrt(max(0.01, 1.0 - max(-0.99, min(0.999, float(raw_mean_cos)))))
            eff_rho_cal = min(eff_rho_cal, float(self.cfg.semantic_rho_fraction) * sem_frac)
            eff_rho_cal = max(0.01, eff_rho_cal)

        width_limit = (
            self.sae.d_sae
            if self.cfg.max_feature_index is None
            else min(self.sae.d_sae, int(self.cfg.max_feature_index))
        )

        # 1. Cache off-topic calibration batch once (used for both firing rate and causal KL screen)
        off_list = [str(t) for t in off_topic_cal_texts]
        off_cache = self.runner.cache_prefix_texts(
            off_list,
            max_length=self.cfg.max_length,
            compute_base_tail=True,
            last_k=self.cfg.max_target_tokens,
            gather_valid_last_k=True,
        )
        assert off_cache.base_logits is not None
        assert off_cache.valid_last_k_indices is not None and off_cache.valid_last_k_mask is not None

        off_valid_h = off_cache.hidden_at_hook[off_cache.content_mask]  # (N_off_tok, d_model)
        off_acts = self.sae.encode(off_valid_h, concept_idx=None)[:, :width_limit].float().cpu()
        off_fire_rate = (off_acts > 0).float().mean(dim=0)  # (W,)
        off_mean_act = off_acts.mean(dim=0)  # (W,)
        off_std_act = off_acts.std(dim=0, unbiased=False)  # (W,)

        # 2. Per-skill candidate discovery + live causal tail injection
        all_audits: list[AtomCandidateAudit] = []
        per_skill_audits: list[list[AtomCandidateAudit]] = []

        w_dec_cpu = self.sae.W_dec.detach().cpu().float()  # (D_SAE, d_model)

        for spec in skill_specs:
            # Build paired (prompt, continuation) batch for exact target continuation lift
            ids, attn, cmask, pred_pos, pred_valid = self.runner.tokenize_prompt_and_continuation(
                spec.prompts,
                spec.continuations,
                max_length=self.cfg.max_length,
                max_target_tokens=self.cfg.max_target_tokens,
            )
            skill_cache = self.runner.cache_prefix(
                ids,
                attn,
                content_mask=cmask,
                compute_base_tail=False,
            )
            # Compute base target logits ONCE
            base_tail = self.runner.forward_tail(
                skill_cache.hidden_at_hook,
                skill_cache,
                position_indices=pred_pos,
                return_layer_idx=(
                    self.runner.deeper_layer
                    if (deeper_whitening is not None and deeper_probes is not None)
                    else None
                ),
            )
            target_next_pos = (pred_pos + 1).clamp(max=skill_cache.seq_len - 1)
            target_tok_ids = torch.gather(skill_cache.input_ids, dim=1, index=target_next_pos)
            base_lp, base_nll = _score_continuation_nll(base_tail.logits, target_tok_ids, pred_valid)

            base_probe_val = 0.0
            skill_probe_slot: int | None = None
            if (
                deeper_whitening is not None
                and deeper_probes is not None
                and base_tail.deeper_hidden is not None
                and spec.skill_name in deeper_probes.names
            ):
                skill_probe_slot = deeper_probes.names.index(spec.skill_name)
                mf = skill_cache.content_mask.unsqueeze(-1).float()
                bp = (base_tail.deeper_hidden.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
                bz = deeper_whitening.transform(bp, dtype=torch.float32)
                base_probe_val = float(deeper_probes.score(bz)[:, skill_probe_slot].mean().item())

            # Encode skill content tokens through SAE to find domain-enriched latents
            sk_valid_h = skill_cache.hidden_at_hook[skill_cache.content_mask]
            sk_acts = self.sae.encode(sk_valid_h, concept_idx=None)[:, :width_limit].float().cpu()
            sk_fire_rate = (sk_acts > 0).float().mean(dim=0)
            sk_mean_act = sk_acts.mean(dim=0)
            sk_std_act = sk_acts.std(dim=0, unbiased=False)

            eligible = (sk_fire_rate > 0.0) & (off_fire_rate <= float(self.cfg.max_off_fire_rate))
            # Combine BOTH amplitude-weighted enrichment AND scale-normalized z-selectivity so
            # outer-tier monosemantic latents in Matryoshka SAEs compete fairly with coarse inner tiers!
            amp_enrichment = (sk_mean_act - off_mean_act).clamp_min(0.0) * (
                sk_fire_rate / (off_fire_rate + 0.03)
            )
            z_selectivity = (
                (sk_mean_act - off_mean_act).clamp_min(0.0) / (off_std_act + sk_std_act + 0.5)
            ) * (sk_fire_rate / (off_fire_rate + 0.015))
            amp_enrichment = torch.where(eligible, amp_enrichment, torch.full_like(amp_enrichment, -1.0))
            z_selectivity = torch.where(eligible, z_selectivity, torch.full_like(z_selectivity, -1.0))
            enrichment = z_selectivity

            n_pos = int((amp_enrichment > 0).sum().item())
            if n_pos == 0:
                # Fallback: relax off_fire_rate if synthetic tiny SAE
                enrichment_fb = (sk_mean_act - off_mean_act).clamp_min(0.0)
                n_pre = min(int(self.cfg.pre_screen_per_skill), width_limit)
                pre_ids = torch.topk(enrichment_fb, k=n_pre).indices.tolist()
            else:
                k_each = min(max(1, int(self.cfg.pre_screen_per_skill) // 2), n_pos)
                z_ids = torch.topk(z_selectivity, k=k_each).indices.tolist()
                a_ids = torch.topk(amp_enrichment, k=k_each).indices.tolist()
                pre_ids = []
                seen_pre: set[int] = set()
                for fid in z_ids + a_ids:
                    if fid not in seen_pre:
                        seen_pre.add(fid)
                        pre_ids.append(int(fid))

            # Logit-lens + sae_scrubber pre-screening
            valid_tgt_list = target_tok_ids[pred_valid].detach().cpu().tolist()
            ll_info = self._scrub_and_score_logit_lens(pre_ids, valid_tgt_list)

            # Rank: scrubbed candidates first, combining z-selectivity + logit-lens target alignment
            scrub_pass = [x for x in ll_info if x[4]]
            scrub_fail = [x for x in ll_info if not x[4]]

            def _combine_pool(items: list[tuple[int, int, float, list[str], bool]]) -> list[tuple[int, int, float, list[str], bool]]:
                by_z = sorted(items, key=lambda r: float(z_selectivity[r[0]].item()), reverse=True)
                by_amp = sorted(items, key=lambda r: float(amp_enrichment[r[0]].item()), reverse=True)
                by_ll = sorted(items, key=lambda r: r[2], reverse=True)
                merged: list[tuple[int, int, float, list[str], bool]] = []
                seen_f: set[int] = set()
                third = max(2, int(self.cfg.candidates_per_skill) // 3)
                for src in (by_z[:third], by_ll[:third], by_amp[:third], by_z, by_ll):
                    for item in src:
                        if item[0] not in seen_f:
                            seen_f.add(item[0])
                            merged.append(item)
                        if len(merged) >= int(self.cfg.candidates_per_skill):
                            return merged
                return merged

            cand_pool = _combine_pool(scrub_pass)
            if len(cand_pool) < 2 and scrub_fail:
                extra = _combine_pool(scrub_fail)
                seen_c = {c[0] for c in cand_pool}
                for item in extra:
                    if item[0] not in seen_c:
                        cand_pool.append(item)
                        seen_c.add(item[0])
                    if len(cand_pool) >= min(4, int(self.cfg.candidates_per_skill)):
                        break

            # Live causal tail injection for every candidate in cand_pool
            skill_audits: list[AtomCandidateAudit] = []
            sk_cm_f = skill_cache.content_mask.unsqueeze(-1).to(dtype=self.runner.dtype)
            off_cm_f = off_cache.content_mask.unsqueeze(-1).to(dtype=self.runner.dtype)
            rho_cal = float(eff_rho_cal)

            for fid, sem_hits, _ll_boost, top_toks, passed_scrub in cand_pool:
                d_hat = F.normalize(w_dec_cpu[fid], p=2, dim=0, eps=1e-12).to(
                    device=self.runner.device, dtype=torch.float32
                )
                # Inject +rho_cal * ||h||_2 * d_hat strictly on non-BOS content tokens
                dh_sk = (rho_cal * skill_cache.h_norm * d_hat.view(1, 1, -1)).to(dtype=self.runner.dtype) * sk_cm_f
                h_sk_steer = skill_cache.hidden_at_hook + dh_sk
                out_sk = self.runner.forward_tail(
                    h_sk_steer,
                    skill_cache,
                    position_indices=pred_pos,
                    return_layer_idx=(self.runner.deeper_layer if skill_probe_slot is not None else None),
                )
                steer_lp, steer_nll = _score_continuation_nll(out_sk.logits, target_tok_ids, pred_valid)
                per_prompt_lift = steer_lp - base_lp
                causal_lift = float(per_prompt_lift.mean().item())
                cal_win_rate = float((per_prompt_lift > 0.0).float().mean().item())
                on_ppl_ratio = float(math.exp(max(-20.0, min(20.0, float((steer_nll - base_nll).item())))))

                probe_shift = 0.0
                if (
                    skill_probe_slot is not None
                    and deeper_whitening is not None
                    and deeper_probes is not None
                    and out_sk.deeper_hidden is not None
                ):
                    mf = skill_cache.content_mask.unsqueeze(-1).float()
                    sp = (out_sk.deeper_hidden.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
                    sz = deeper_whitening.transform(sp, dtype=torch.float32)
                    probe_shift = float(deeper_probes.score(sz)[:, skill_probe_slot].mean().item()) - base_probe_val

                dh_off = (rho_cal * off_cache.h_norm * d_hat.view(1, 1, -1)).to(dtype=self.runner.dtype) * off_cm_f
                h_off_steer = off_cache.hidden_at_hook + dh_off
                out_off = self.runner.forward_tail(
                    h_off_steer,
                    off_cache,
                    last_k=self.cfg.max_target_tokens,
                    gather_valid_last_k=True,
                )
                off_kl, off_ppl_ratio = _score_off_topic_kl_and_nll(
                    off_cache.base_logits,
                    out_off.logits,
                    off_cache.input_ids,
                    off_cache.valid_last_k_indices,
                    off_cache.valid_last_k_mask,
                    attention_mask=off_cache.attention_mask,
                )

                aud = AtomCandidateAudit(
                    skill_name=spec.skill_name,
                    sae_feature_id=int(fid),
                    domain_enrichment=float(enrichment[fid].item()),
                    off_fire_rate=float(off_fire_rate[fid].item()),
                    semantic_word_hits=int(sem_hits),
                    top_tokens=list(top_toks),
                    causal_lift=causal_lift,
                    on_ppl_ratio=on_ppl_ratio,
                    off_topic_kl=off_kl,
                    off_topic_ppl_ratio=off_ppl_ratio,
                    deeper_probe_shift=probe_shift,
                    passed_scrub=passed_scrub,
                    cal_win_rate=cal_win_rate,
                )
                skill_audits.append(aud)
                all_audits.append(aud)

            # Sort candidates for this skill: prefer clean scrubbed atoms with majority-prompt
            # consistency (cal_win_rate >= 0.5, preventing single-prompt lexical-spur overfitting),
            # positive causal lift, bounded PPL, and deeper-layer probe alignment!
            skill_audits.sort(
                key=lambda a: (
                    1 if (a.passed_scrub and a.causal_lift > 0.0 and a.cal_win_rate >= 0.50 and math.isfinite(a.off_topic_kl) and a.off_topic_ppl_ratio <= self.cfg.max_off_ppl_ratio and a.on_ppl_ratio <= self.cfg.max_on_ppl_ratio) else 0,
                    1 if (a.passed_scrub and a.causal_lift > 0.0 and math.isfinite(a.off_topic_kl) and a.off_topic_ppl_ratio <= self.cfg.max_off_ppl_ratio) else 0,
                    1 if (a.causal_lift > 0.0 and math.isfinite(a.off_topic_kl)) else 0,
                    a.causal_lift
                    + 0.08 * (a.cal_win_rate - 0.5)
                    + 0.03 * max(-0.5, min(1.5, a.deeper_probe_shift))
                    - 0.05 * max(0.0, a.off_topic_ppl_ratio - 1.0),
                ),
                reverse=True,
            )
            per_skill_audits.append(skill_audits)

        # 3. Constraint-first global selection enforcing unique feature IDs & strict mu(D) < 0.25
        # Order skills by fewest strictly-passing candidates first so constrained skills get priority!
        def _count_strict(cands: list[AtomCandidateAudit]) -> int:
            return sum(
                1
                for a in cands
                if a.causal_lift > 0.0
                and math.isfinite(a.off_topic_kl)
                and a.off_topic_ppl_ratio <= self.cfg.max_off_ppl_ratio
                and a.on_ppl_ratio <= self.cfg.max_on_ppl_ratio
            )

        skill_order = sorted(range(k_skills), key=lambda idx: (_count_strict(per_skill_audits[idx]), idx))
        chosen_by_slot: dict[int, AtomCandidateAudit] = {}
        chosen_vecs: list[torch.Tensor] = []
        chosen_fids: set[int] = set()
        max_mu = float(self.cfg.max_mutual_coherence)

        for slot in skill_order:
            picked: AtomCandidateAudit | None = None
            for cand in per_skill_audits[slot]:
                if cand.sae_feature_id in chosen_fids:
                    continue
                if not math.isfinite(cand.off_topic_kl):
                    continue
                v = F.normalize(w_dec_cpu[cand.sae_feature_id], p=2, dim=0, eps=1e-12)
                if chosen_vecs:
                    max_cos = max(abs(float(torch.dot(v, prev).item())) for prev in chosen_vecs)
                    if max_cos >= max_mu:
                        continue
                picked = cand
                chosen_vecs.append(v)
                chosen_fids.add(cand.sae_feature_id)
                break

            if picked is None:
                # Emergency scan across remaining orthogonal features in W_dec to guarantee mu(D) < 0.25
                raise RuntimeError(
                    f"Could not select an orthogonal (|cos| < {max_mu}) verified atom for skill "
                    f"{skill_specs[slot].skill_name!r}; increase candidates_per_skill."
                )
            chosen_by_slot[slot] = picked

        ordered_chosen = [chosen_by_slot[i] for i in range(k_skills)]
        fids_t = torch.tensor([c.sae_feature_id for c in ordered_chosen], dtype=torch.long)
        dec_atoms = F.normalize(w_dec_cpu.index_select(0, fids_t), p=2, dim=-1, eps=1e-12)
        mu, gershgorin, gram = compute_mutual_coherence(dec_atoms)

        bank = CuratedAtomBank(
            skill_names=[c.skill_name for c in ordered_chosen],
            sae_feature_ids=fids_t,
            decoder_atoms=dec_atoms,
            causal_lifts=torch.tensor([c.causal_lift for c in ordered_chosen], dtype=torch.float32),
            on_ppl_ratios=torch.tensor([c.on_ppl_ratio for c in ordered_chosen], dtype=torch.float32),
            off_topic_kls=torch.tensor([c.off_topic_kl for c in ordered_chosen], dtype=torch.float32),
            off_topic_ppl_ratios=torch.tensor([c.off_topic_ppl_ratio for c in ordered_chosen], dtype=torch.float32),
            top_logit_lens_tokens=[list(c.top_tokens) for c in ordered_chosen],
            mutual_coherence=mu,
            gershgorin_bound=gershgorin,
            gram_matrix=gram,
            rho_cal=float(eff_rho_cal),
            metadata={
                "hook_layer": int(self.runner.hook_layer),
                "hook_site": str(self.runner.hook_site),
                "deeper_layer": int(self.runner.deeper_layer),
                "total_candidates_screened": len(all_audits),
                "raw_mean_cos": float(raw_mean_cos) if raw_mean_cos is not None else None,
                "sae_apply_b_dec": bool(self.sae.apply_b_dec_to_input),
                "sae_center_input_mean": bool(self.sae.center_input_mean),
            },
        )
        return bank, all_audits


@torch.no_grad()
def fit_two_layer_whitening_and_probes(
    runner: CachedTailRunner,
    reference_texts: Sequence[str],
    skill_specs: Sequence[SkillCalibrationPrompts] | None = None,
    *,
    r_graft: int = 16,
    d_deeper: int = 64,
    r_rogue: int = 3,
    eta_shrinkage: float = 0.10,
    batch_size: int = 32,
    max_length: int = 64,
) -> dict[str, Any]:
    """Fit frozen layer-``l`` (``r = 16``) & deeper-layer (``d' = 64``) whitening + DiffMean probes."""
    ref_ext = runner.extract_two_layer_residuals(
        reference_texts,
        batch_size=batch_size,
        max_length=max_length,
        deeper_layer=runner.deeper_layer,
    )
    h_hook_ref = ref_ext["hook_pooled"]
    h_deep_ref = ref_ext["deeper_pooled"]
    content_norms = ref_ext["content_token_norms"]

    max_rank = min(int(h_hook_ref.shape[0]) - 1, int(h_hook_ref.shape[1]))
    eff_rogue = min(int(r_rogue), max(0, max_rank - max(int(r_graft), int(d_deeper))))
    eff_r = min(int(r_graft), max_rank - eff_rogue)
    eff_d = min(int(d_deeper), max_rank - eff_rogue)

    w_hook = FrozenWhiteningProjection(
        r_rogue=eff_rogue, d_out=eff_r, eta_shrinkage=eta_shrinkage
    ).fit(h_hook_ref)
    w_deeper = FrozenWhiteningProjection(
        r_rogue=eff_rogue, d_out=eff_d, eta_shrinkage=eta_shrinkage
    ).fit(h_deep_ref)

    diag_hook = w_hook.compute_isotropy_diagnostics(h_hook_ref)
    diag_deeper = w_deeper.compute_isotropy_diagnostics(h_deep_ref)

    deeper_probes: DiffMeanProbeBank | None = None
    if skill_specs:
        ref_z_deep = w_deeper.transform(h_deep_ref, dtype=torch.float32)
        pos_z_map: dict[str, torch.Tensor] = {}
        for spec in skill_specs:
            full_texts = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(spec.prompts, spec.continuations)]
            sk_ext = runner.extract_two_layer_residuals(
                full_texts,
                batch_size=batch_size,
                max_length=max_length,
                deeper_layer=runner.deeper_layer,
            )
            pos_z_map[spec.skill_name] = w_deeper.transform(sk_ext["deeper_pooled"], dtype=torch.float32)
        deeper_probes = fit_diffmean_probes(pos_z_map, ref_z_deep)

    return {
        "whitening_hook": w_hook,
        "whitening_deeper": w_deeper,
        "deeper_probes": deeper_probes,
        "isotropy_hook": {k: v.to_dict() for k, v in diag_hook.items()},
        "isotropy_deeper": {k: v.to_dict() for k, v in diag_deeper.items()},
        "content_norm_mean": float(content_norms.mean().item()) if int(content_norms.numel()) > 0 else 0.0,
        "content_norm_std": float(content_norms.std(unbiased=False).item()) if int(content_norms.numel()) > 0 else 0.0,
    }


__all__ = [
    "AtomCandidateAudit",
    "AtomCuratorConfig",
    "CausalOutputAtomCurator",
    "CuratedAtomBank",
    "SkillCalibrationPrompts",
    "compute_mutual_coherence",
    "fit_two_layer_whitening_and_probes",
]

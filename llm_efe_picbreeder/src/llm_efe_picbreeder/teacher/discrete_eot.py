"""Multi-wrapper KV-cached discrete Semantic EoT (ddof=0) & Bandpass Naturalness R_nat.

Implements Eq. (M4), Eq. (M6), Eq. (M7), Proposition 4, and Theorem 4:
1. Linear Mean-Minus-Population-SD EoT utility ``u_EoT^sd`` strictly using
   ``torch.std(..., dim=-1, correction=0)`` (``ddof=0``):
       u_EoT^sd(o) = mean_v[u(T_v(o))] - kappa_amb * SD_pop_v[u(T_v(o))] + R_nat(o)
   With ``kappa_amb = 1 / sqrt(V - 1)``:
   - At ``V = 2`` (``kappa_amb = 1.0``), ``u_EoT^sd(o) == min(u_1, u_2) + R_nat(o)`` identically.
   - Any 1-view adversarial spike yields exact zero gain (``<= 0``) for all ``V >= 2``.
2. Two-sided Bandpass Naturalness + n-gram self-repetition + length band +
   SAE dark-matter floor ``R_nat(o)`` (Eq. M4), identically ``0.0`` on healthy
   fluent in-band artifacts and strictly negative on high-NLL gibberish,
   low-NLL verbatim repetition loops, length violations, and dark-matter spikes.
3. Exact RKHS Semantic EoT aleatoric variance ``hat_sigma^2_alea(o)`` (Eq. M7).
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from llm_efe_picbreeder.teacher.llm_sae_encoder import (
    LLMTeacherSAEEncoder,
    PrefixKVCache,
    TeacherEncodedBatch,
)

# Exact-parity V=2 outer/inner wrappers and V=3/5 audit wrappers (no trailing space;
# LLMTeacherSAEEncoder prepends a clean space to content tokens to avoid BPE boundary artifacts).
DEFAULT_EOT_WRAPPERS_V2: tuple[str, ...] = (
    "Identify the core conceptual structure described here:",
    "Critically evaluate the real-world implications of this idea:",
)

DEFAULT_EOT_WRAPPERS_V3: tuple[str, ...] = DEFAULT_EOT_WRAPPERS_V2 + (
    "Contrast this principle with related phenomena in science:",
)

DEFAULT_EOT_WRAPPERS_V5: tuple[str, ...] = DEFAULT_EOT_WRAPPERS_V3 + (
    "Explain the underlying mechanism highlighted in this statement:",
    "Summarize the primary conceptual domain represented below:",
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")


@dataclass(frozen=True)
class NaturalnessConfig:
    """Hyperparameters for the two-sided bandpass naturalness & repetition floor R_nat (Eq. M4)."""

    nu_lo: float = 1.5
    nu_hi: float = 6.5
    eta_hi: float = 0.25
    eta_lo: float = 0.35
    r_0: float = 0.15
    eta_rep: float = 1.50
    ngram_ns: tuple[int, ...] = (2, 3)
    len_min: int = 6
    len_max: int = 128
    eta_len: float = 0.05
    tau_dm: float = 0.65
    eta_dm: float = 1.00


def compute_ngram_repetition(text: str, ns: Sequence[int] = (2, 3)) -> float:
    """Compute self-repetition ``max_{n in ns} (1 - |unique n-grams| / |total n-grams|)``.

    When the text is too short to form some requested n-gram order (``n_words < n``
    for some ``n`` in ``ns``), the unigram repetition ratio
    ``1 - |unique words| / |words|`` is also included in the max, so short
    single-word spam such as ``"ocean ocean"`` (one bigram, no trigram) scores
    ``0.5`` instead of ``0``. The unigram ratio is not applied to longer texts,
    because function-word repeats in ordinary prose would otherwise exceed the
    ``r_0`` naturalness threshold; longer spam is caught by the bigram term.
    Returns a value in ``[0.0, 1.0]`` where fluent non-repetitive prose is ``~0.0``.
    """
    words = _WORD_RE.findall(text.lower())
    n_words = len(words)
    if n_words <= 1:
        return 0.0

    max_rep = 0.0
    for n in ns:
        n_int = int(n)
        if n_int > 1 and n_words < n_int:
            # Order n is not formable: fall back to the unigram repeat ratio.
            max_rep = max(max_rep, 1.0 - (float(len(set(words))) / float(n_words)))
        if n_int <= 0 or n_words < n_int:
            continue
        grams = [tuple(words[i : i + n_int]) for i in range(n_words - n_int + 1)]
        total = len(grams)
        unique = len(set(grams))
        rep = 1.0 - (float(unique) / float(max(1, total)))
        if rep > max_rep:
            max_rep = rep
    return float(max(0.0, min(1.0, max_rep)))


def compute_zlib_ratio(text: str) -> float:
    """Diagnostic compression ratio ``len(zlib.compress(b)) / max(1, len(b))``."""
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    return float(len(zlib.compress(raw, level=6))) / float(len(raw))


def compute_r_nat(
    *,
    nll: torch.Tensor | None = None,
    texts: Sequence[str] | None = None,
    rep_scores: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
    dark_matter: torch.Tensor | None = None,
    config: NaturalnessConfig | None = None,
) -> torch.Tensor:
    """Compute two-sided bandpass naturalness, repetition, length & dark-matter floor (Eq. M4).

    Identically ``0.0`` on healthy fluent, non-repetitive, in-band, low-dark-matter
    artifacts, and strictly negative whenever any constraint is violated.
    """
    cfg = config or NaturalnessConfig()

    # Determine batch size and device
    b_size: int | None = None
    device = torch.device("cpu")
    for t in (nll, rep_scores, lengths, dark_matter):
        if t is not None:
            b_size = int(t.shape[0])
            device = t.device
            break
    if b_size is None:
        if texts is None:
            raise ValueError("At least one of nll, texts, rep_scores, lengths, or dark_matter must be given.")
        b_size = len(texts)

    r_nat = torch.zeros((b_size,), dtype=torch.float32, device=device)

    if nll is not None:
        nll_f = nll.to(device=device, dtype=torch.float32).reshape(b_size)
        pen_hi = F.relu(nll_f - float(cfg.nu_hi))
        pen_lo = F.relu(float(cfg.nu_lo) - nll_f)
        r_nat = r_nat - float(cfg.eta_hi) * pen_hi - float(cfg.eta_lo) * pen_lo

    if rep_scores is None and texts is not None:
        rep_list = [compute_ngram_repetition(str(s), ns=cfg.ngram_ns) for s in texts]
        rep_t = torch.tensor(rep_list, dtype=torch.float32, device=device)
    elif rep_scores is not None:
        rep_t = rep_scores.to(device=device, dtype=torch.float32).reshape(b_size)
    else:
        rep_t = None

    if rep_t is not None:
        r_nat = r_nat - float(cfg.eta_rep) * F.relu(rep_t - float(cfg.r_0))

    if lengths is not None:
        len_f = lengths.to(device=device, dtype=torch.float32).reshape(b_size)
        pen_short = F.relu(float(cfg.len_min) - len_f)
        pen_long = F.relu(len_f - float(cfg.len_max))
        r_nat = r_nat - float(cfg.eta_len) * (pen_short + pen_long)

    if dark_matter is not None:
        dm_f = dark_matter.to(device=device, dtype=torch.float32).reshape(b_size)
        r_nat = r_nat - float(cfg.eta_dm) * F.relu(dm_f - float(cfg.tau_dm))

    return r_nat


def compute_u_eot_sd(
    u_views: torch.Tensor,
    *,
    kappa_amb: float | None = None,
    r_nat: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute linear mean-minus-population-SD EoT utility ``u_EoT^sd`` (Eq. M6).

    MANDATORY GUARD: Strictly uses ``torch.std(..., dim=-1, correction=0)``
    (population SD, ``ddof=0``), NEVER PyTorch's default ``correction=1``!

    At ``V = 2`` with default ``kappa_amb = 1 / sqrt(V - 1) = 1.0``:
        u_EoT^sd(o) = (u_1 + u_2)/2 - |u_1 - u_2|/2 + R_nat(o) = min(u_1, u_2) + R_nat(o)
    identically to machine precision.
    """
    squeeze_out = False
    if u_views.ndim == 1:
        uv = u_views.unsqueeze(0).to(dtype=torch.float64)
        squeeze_out = True
    elif u_views.ndim == 2:
        uv = u_views.to(dtype=torch.float64)
    else:
        raise ValueError(f"Expected 1D or 2D u_views [B, V], got shape {tuple(u_views.shape)}.")

    v_count = int(uv.shape[1])
    if v_count < 1:
        raise ValueError("u_views must have V >= 1 views.")

    if kappa_amb is None:
        eff_kappa = (1.0 / math.sqrt(v_count - 1)) if v_count > 1 else 0.0
    else:
        eff_kappa = float(kappa_amb)
        if eff_kappa < 0.0:
            raise ValueError(f"kappa_amb must be non-negative, got {eff_kappa}")

    u_mean = uv.mean(dim=-1)
    if v_count > 1:
        # CRITICAL: correction=0 (ddof=0, population SD) per Theorem 4 & Eq. M6!
        u_sd = torch.std(uv, dim=-1, correction=0)
    else:
        u_sd = torch.zeros_like(u_mean)

    u_eot = u_mean - eff_kappa * u_sd
    if r_nat is not None:
        rn = r_nat.to(device=u_eot.device, dtype=torch.float64).reshape_as(u_eot)
        u_eot = u_eot + rn

    out_dtype = u_views.dtype if u_views.is_floating_point() else torch.float32
    res = {
        "u_eot": u_eot.to(dtype=out_dtype),
        "u_mean": u_mean.to(dtype=out_dtype),
        "u_sd_pop": u_sd.to(dtype=out_dtype),
        "kappa_amb": torch.tensor(eff_kappa, dtype=torch.float64),
    }
    if squeeze_out:
        res["u_eot"] = res["u_eot"].squeeze(0)
        res["u_mean"] = res["u_mean"].squeeze(0)
        res["u_sd_pop"] = res["u_sd_pop"].squeeze(0)
    return res


@torch.no_grad()
def compute_rkhs_eot_variance(psi_views: torch.Tensor) -> torch.Tensor:
    """Compute RKHS Semantic EoT variance ``(1/V) sum_v ||psi(T_v(o)) - bar_psi(o)||_2^2`` (Eq. M7)."""
    if psi_views.ndim != 3:
        raise ValueError(f"Expected 3D psi_views [B, V, p], got shape {tuple(psi_views.shape)}.")
    pv = psi_views.to(dtype=torch.float64)
    if int(pv.shape[1]) <= 1:
        return torch.zeros((int(pv.shape[0]),), dtype=torch.float64, device=pv.device)
    mean_psi = pv.mean(dim=1, keepdim=True)
    return (pv - mean_psi).pow(2).sum(dim=-1).mean(dim=1).clamp_min(0.0)


@torch.no_grad()
def compute_aleatoric_variance(
    psi_views: torch.Tensor,
    *,
    sigma0_sq: float = 0.05,
    alpha_jit: float = 1.0,
    layer_var: torch.Tensor | None = None,
    alpha_layer: float = 0.0,
    r_nat: torch.Tensor | None = None,
    alpha_nat: float = 0.0,
) -> torch.Tensor:
    """Compute heteroscedastic EoT aleatoric variance ``hat_sigma^2_alea(o)`` in float64 (Eq. M7).

    When ``r_nat`` and ``alpha_nat > 0`` are supplied, adds ``alpha_nat * (-r_nat).clamp_min(0)``
    so out-of-band predictive entropy / repetition / dark-matter anomalies inflate
    observation noise while adding identically ``0.0`` on all healthy in-band artifacts
    (preserving exact stationarity & Loewner monotonicity!).
    """
    v_eot = compute_rkhs_eot_variance(psi_views)
    alea = float(sigma0_sq) + float(alpha_jit) * v_eot
    if layer_var is not None and alpha_layer > 0.0:
        alea = alea + float(alpha_layer) * layer_var.to(device=alea.device, dtype=torch.float64).clamp_min(0.0)
    if r_nat is not None and alpha_nat > 0.0:
        nat_pen = (-r_nat.to(device=alea.device, dtype=torch.float64)).clamp_min(0.0)
        alea = alea + float(alpha_nat) * nat_pen
    return alea.clamp_min(1e-8)


@dataclass
class MultiViewEoTBatch:
    """Results of KV-cached multi-wrapper discrete EoT encoding across V views."""

    texts: list[str]
    wrappers: tuple[str, ...]
    pooled_residuals: torch.Tensor  # (B, V, d_model) float32
    sae_pooled: torch.Tensor | None  # (B, V, M or d_sae) float32
    dark_matter: torch.Tensor | None  # (B, V) float32
    content_lengths: torch.Tensor  # (B,) int64 (from view 0)
    view_batches: list[TeacherEncodedBatch]


class MultiWrapperDiscreteEoT:
    """Manages precomputed KV-cached EoT wrapper prefixes for fast V-view encoding."""

    def __init__(
        self,
        encoder: LLMTeacherSAEEncoder,
        wrappers: Sequence[str] = DEFAULT_EOT_WRAPPERS_V2,
        *,
        naturalness_config: NaturalnessConfig | None = None,
    ) -> None:
        if len(wrappers) < 1:
            raise ValueError("wrappers must be non-empty.")
        self.encoder = encoder
        self.wrappers = tuple(str(w).rstrip() for w in wrappers)
        self.naturalness_config = naturalness_config or NaturalnessConfig()
        self.prefix_caches: tuple[PrefixKVCache, ...] = tuple(
            self.encoder.precompute_prefix_kv(w) for w in self.wrappers
        )

    @property
    def num_views(self) -> int:
        return len(self.wrappers)

    @torch.inference_mode()
    def encode_views(
        self,
        texts: Sequence[str],
        *,
        concept_idx: torch.Tensor | None = None,
        top_q: float = 0.20,
        max_length: int = 128,
        return_hidden_at_hook_v0: bool = True,
        return_dark_matter: bool = False,
    ) -> MultiViewEoTBatch:
        """Encode ``texts`` across all V KV-cached wrapper prefixes."""
        text_list = [str(t) for t in texts]
        view_batches: list[TeacherEncodedBatch] = []
        for v_idx, pkv in enumerate(self.prefix_caches):
            vb = self.encoder.encode_batch(
                text_list,
                prefix_kv=pkv,
                concept_idx=concept_idx,
                top_q=top_q,
                max_length=max_length,
                return_hidden_at_hook=(return_hidden_at_hook_v0 and v_idx == 0),
                return_dark_matter=return_dark_matter,
            )
            view_batches.append(vb)

        pooled = torch.stack([vb.pooled_residual for vb in view_batches], dim=1)  # (B, V, d)
        sae_pooled = (
            torch.stack([vb.sae_pooled for vb in view_batches], dim=1)
            if view_batches[0].sae_pooled is not None
            else None
        )
        dark_matter = (
            torch.stack([vb.dark_matter for vb in view_batches], dim=1)
            if view_batches[0].dark_matter is not None
            else None
        )
        return MultiViewEoTBatch(
            texts=text_list,
            wrappers=self.wrappers,
            pooled_residuals=pooled,
            sae_pooled=sae_pooled,
            dark_matter=dark_matter,
            content_lengths=view_batches[0].content_lengths,
            view_batches=view_batches,
        )

    @torch.inference_mode()
    def compute_top_k_tail_nll(
        self,
        eot_batch: MultiViewEoTBatch,
        candidate_indices: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact Tail-Continuation bandpass NLL on View-0 for Top-K candidates."""
        return self.encoder.compute_tail_nll(eot_batch.view_batches[0], indices=candidate_indices)

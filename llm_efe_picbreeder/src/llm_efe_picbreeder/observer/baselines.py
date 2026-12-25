"""Phase 2 & Phase 3 Baseline Observers and Naive SAE Pragmatic Scorers.

Implements all controlled ablation baselines from ``00_MASTER_RESEARCH_PLAN.md``
(§5.2 Phases 2–3) and ``04_math_theory_and_ufr_metrics.md`` (Theorems 1–3):

1. ``RawUnwhitenedRffObserver`` (Phase 2 Arm 2):
   Exact same ``p = 1024`` Multi-Scale RFF-BLR + sequential Woodbury BatchBALD/DPP
   operating directly on raw unwhitened L2-normalized LLM residuals (no All-but-the-Top
   rogue removal, no shrinkage whitening).
2. ``OnlineWhitenedRffObserver`` (Phase 2 Arm 3 — Theorem 3B No-Go live test):
   Periodically refits PCA/shrinkage whitening every ``refit_every = 15`` generations
   on the evolving archive WITHOUT transporting ``Lambda_t`` / ``Sigma_t``.
3. ``WhitenedAsalKnnObserver`` (Phase 2 Arm 4 — ASAL analog):
   Frozen-whitened ``k``-NN (``k = 5``) cosine novelty over the growing archive.
4. ``LlmAsJudgeObserver`` (Phase 2 Arm 5 — VLM-Picbreeder / QDAIF analog):
   Scores candidate texts' novelty + interestingness via a frozen teacher log-prob
   rubric conditioned on a rolling history window of recent archive elites using a
   single KV-cached batched forward pass (zero autoregressive generation).
5. ``NaiveAllSaeLseScorer`` & ``NaiveZScoreSaeScorer`` (Phase 3 Arm 5 — Theorem 1):
   Uncurated all-``D_SAE`` LogSumExp and naive unconditional corpus z-score
   ``(a_k - mu_k) / sigma_k`` pragmatic scorers.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DynamicCache

from efe_picbreeder.observer.base import ObserverScores
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.semantic_efe import zscore_1d

from llm_efe_picbreeder.observer.rff_blr_batch import BatchSelectionResult, compute_raw_finite_mask
from llm_efe_picbreeder.teacher.discrete_eot import (
    compute_aleatoric_variance,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# Shared RFF-BLR Helper Operations (Exact Parity with WhitenedBatchRffBlrObserver)
# ---------------------------------------------------------------------------


def _rff_features_2d_or_3d(rff: RffBlrObserver, z: torch.Tensor) -> torch.Tensor:
    if z.ndim == 3:
        b, v, d = z.shape
        flat = rff.features(z.reshape(b * v, d))
        return flat.reshape(b, v, rff.num_features)
    return rff.features(z)


def _compute_psi_and_aleatoric_from_z(
    rff: RffBlrObserver,
    z: torch.Tensor,
    *,
    device: torch.device,
    jitter_var: torch.Tensor | None = None,
    layer_var: torch.Tensor | None = None,
    alpha_layer: float = 0.0,
    r_nat: torch.Tensor | None = None,
    alpha_nat: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z64 = z.to(device=device, dtype=torch.float64)
    if z64.ndim == 3:
        psi_views = _rff_features_2d_or_3d(rff, z64)
        psi_mean = psi_views.mean(dim=1)
        z_mean = F.normalize(z64.mean(dim=1), p=2, dim=-1, eps=1e-12)
        alea = compute_aleatoric_variance(
            psi_views,
            sigma0_sq=rff.sigma0_sq,
            alpha_jit=rff.alpha_jit,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        if jitter_var is not None and rff.alpha_jit > 0.0:
            alea = alea + rff.alpha_jit * jitter_var.to(
                device=alea.device, dtype=torch.float64
            ).clamp_min(0.0)
        return z_mean, psi_mean, alea.clamp_min(1e-8)

    if z64.ndim != 2:
        raise ValueError(f"Expected 2D or 3D embeddings, got shape {tuple(z64.shape)}.")
    psi = rff.features(z64)
    b_size = int(z64.shape[0])
    alea = torch.full((b_size,), rff.sigma0_sq, dtype=torch.float64, device=device)
    if jitter_var is not None and rff.alpha_jit > 0.0:
        alea = alea + rff.alpha_jit * jitter_var.to(
            device=device, dtype=torch.float64
        ).clamp_min(0.0)
    if layer_var is not None and alpha_layer > 0.0:
        alea = alea + float(alpha_layer) * layer_var.to(
            device=device, dtype=torch.float64
        ).clamp_min(0.0)
    if r_nat is not None and alpha_nat > 0.0:
        alea = alea + float(alpha_nat) * (-r_nat.to(device=device, dtype=torch.float64)).clamp_min(0.0)
    return z64, psi, alea.clamp_min(1e-8)


def _safe_zscore_1d_f64(x: torch.Tensor) -> torch.Tensor:
    """Float64 z-score with strict non-finite masking (never lets NaN poison a batch)."""
    v = x.to(dtype=torch.float64)
    finite = torch.isfinite(v)
    if not bool(finite.any().item()):
        return torch.zeros_like(v)
    fv = v[finite]
    mean = fv.mean()
    std = fv.std(unbiased=False)
    if float(std.item()) <= 1e-12:
        out = torch.zeros_like(v)
    else:
        out = (v - mean) / std
    return torch.where(finite, out, torch.full_like(out, float("-inf")))


def _select_batch_woodbury(
    rff: RffBlrObserver,
    z_mean: torch.Tensor,
    psi: torch.Tensor,
    alea: torch.Tensor,
    m_parents: int,
    *,
    device: torch.device,
    pragmatic_scores: torch.Tensor | None = None,
    lambda_epi: float = 1.0,
    lambda_prag: float = 1.0,
    beta: float = 2.0,
    stochastic: bool = False,
    seed: int | None = None,
    raw_finite: torch.Tensor | None = None,
) -> BatchSelectionResult:
    t0 = time.perf_counter()
    n_cand = int(psi.shape[0])
    k_pick = min(int(m_parents), n_cand)
    if k_pick <= 0:
        return BatchSelectionResult([], [], 0.0, 0.0, 0.0)

    prag_t: torch.Tensor | None = None
    if pragmatic_scores is not None:
        prag_t = pragmatic_scores.to(device=device, dtype=torch.float64).reshape(n_cand)

    gen: torch.Generator | None = None
    if stochastic and seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

    finite_mask = (
        torch.isfinite(psi).all(dim=-1)
        & torch.isfinite(alea)
        & (alea > 0.0)
    )
    if raw_finite is not None:
        finite_mask = finite_mask & raw_finite.to(device=device, dtype=torch.bool).reshape(n_cand)
    if prag_t is not None:
        finite_mask = finite_mask & torch.isfinite(prag_t)

    psi_safe = torch.where(torch.isfinite(psi), psi, torch.zeros_like(psi))
    alea_safe = torch.where(torch.isfinite(alea) & (alea > 0.0), alea, torch.ones_like(alea))

    gram = (psi_safe @ rff.covariance) @ psi_safe.T
    gram = 0.5 * (gram + gram.T)
    available = finite_mask.clone()
    selected: list[int] = []
    step_gains: list[float] = []
    neg_inf = float("-inf")

    for _ in range(k_pick):
        if not bool(available.any().item()):
            # Fallback only if fewer than k_pick finite candidates existed
            already = torch.zeros(n_cand, dtype=torch.bool, device=device)
            if selected:
                already[torch.tensor(selected, dtype=torch.long, device=device)] = True
            rem_fallback = torch.nonzero(~already, as_tuple=False).reshape(-1)
            if int(rem_fallback.numel()) == 0:
                break
            pick = int(rem_fallback[0].item())
            selected.append(pick)
            step_gains.append(0.0)
            continue

        epi_all = gram.diagonal().clamp_min(0.0)
        bald_all = 0.5 * torch.log1p(epi_all / alea_safe)

        if prag_t is None and not stochastic:
            score_all = bald_all.masked_fill(~available, neg_inf)
            pick = int(torch.argmax(score_all).item())
        else:
            rem_idx = torch.nonzero(available, as_tuple=False).reshape(-1)
            bald_rem = bald_all.index_select(0, rem_idx)
            if prag_t is None:
                score_rem = bald_rem
            else:
                prag_rem = prag_t.index_select(0, rem_idx)
                score_rem = (
                    float(lambda_epi) * _safe_zscore_1d_f64(bald_rem)
                    + float(lambda_prag) * _safe_zscore_1d_f64(prag_rem)
                )
            if stochastic and int(rem_idx.numel()) > 1:
                logits = float(beta) * (
                    _safe_zscore_1d_f64(score_rem) if prag_t is None else score_rem
                )
                u = torch.rand(
                    logits.shape, generator=gen, device=device, dtype=torch.float64
                ).clamp(1e-12, 1.0 - 1e-12)
                gumbel = -torch.log(-torch.log(u))
                local_pick = int(torch.argmax(logits + gumbel).item())
            else:
                local_pick = int(torch.argmax(score_rem).item())
            pick = int(rem_idx[local_pick].item())

        selected.append(pick)
        step_gains.append(float(bald_all[pick].item()))
        available[pick] = False

        col = gram[:, pick].clone()
        denom = float(alea_safe[pick].item()) + float(col[pick].item())
        if denom > 1e-12 and math.isfinite(denom):
            gram.addr_(col, col, alpha=-1.0 / denom)

    sel_t = torch.tensor(selected, dtype=torch.long, device=device)
    joint_mi = float(sum(step_gains))
    z_sel = F.normalize(z_mean.index_select(0, sel_t), p=2, dim=-1, eps=1e-12)
    if k_pick >= 2:
        sim = z_sel @ z_sel.T
        off = ~torch.eye(k_pick, dtype=torch.bool, device=device)
        mean_cos = float(sim[off].mean().item())
    else:
        mean_cos = 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BatchSelectionResult(
        selected_indices=selected,
        step_bald_gains=step_gains,
        joint_batch_mi=joint_mi,
        mean_pairwise_cos=mean_cos,
        elapsed_ms=elapsed_ms,
    )


def _update_rff_woodbury(
    rff: RffBlrObserver,
    psi: torch.Tensor,
    alea: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    selected_indices: Sequence[int] | torch.Tensor | None = None,
    device: torch.device,
) -> dict[str, float]:
    if selected_indices is not None:
        idx = torch.as_tensor(
            list(selected_indices) if not isinstance(selected_indices, torch.Tensor) else selected_indices,
            dtype=torch.long,
            device=device,
        )
        psi = psi.index_select(0, idx)
        alea = alea.index_select(0, idx)
        valid_mask = valid_mask.index_select(0, idx)

    if not bool(valid_mask.all().item()):
        keep = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
        psi = psi.index_select(0, keep)
        alea = alea.index_select(0, keep)

    if int(psi.shape[0]) == 0:
        return {
            "rff_trace_cov": float(torch.trace(rff.covariance).item()),
            "rff_num_updates": float(rff.num_updates),
            "rff_num_observations": float(rff.num_observations),
        }

    weighted_psi = psi / alea.unsqueeze(-1)
    rff.precision = rff.precision + psi.T @ weighted_psi
    rff.precision = 0.5 * (rff.precision + rff.precision.T)

    a_mat = rff.covariance @ psi.T
    cap = torch.diag(alea) + psi @ a_mat
    cap = 0.5 * (cap + cap.T)
    cap_chol, cap_info = torch.linalg.cholesky_ex(cap)
    refreshed = False
    if int(cap_info.item()) == 0:
        sol = torch.cholesky_solve(a_mat.T, cap_chol)
        cov_next = rff.covariance - a_mat @ sol
        cov_next = 0.5 * (cov_next + cov_next.T)
        if bool(torch.isfinite(cov_next).all().item()):
            rff.covariance = cov_next
        else:
            rff.refresh_covariance()
            refreshed = True
    else:
        rff.refresh_covariance()
        refreshed = True

    rff.num_updates += 1
    rff.num_observations += int(psi.shape[0])
    if (
        not refreshed
        and rff.cholesky_refresh_interval > 0
        and rff.num_updates % rff.cholesky_refresh_interval == 0
    ):
        rff.refresh_covariance()

    return {
        "rff_trace_cov": float(torch.trace(rff.covariance).item()),
        "rff_num_updates": float(rff.num_updates),
        "rff_num_observations": float(rff.num_observations),
    }


# ---------------------------------------------------------------------------
# 1. RawUnwhitenedRffObserver (Phase 2 Arm 2)
# ---------------------------------------------------------------------------


class RawUnwhitenedRffObserver:
    """Phase 2 Arm 2: Multi-Scale RFF-BLR directly on raw L2-normalized LLM residuals."""

    def __init__(
        self,
        embed_dim: int,
        *,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 1.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.device = torch.device(device)
        self.rff = RffBlrObserver(
            embed_dim=self.embed_dim,
            num_features=num_features,
            lengthscales=tuple(float(x) for x in lengthscales),
            prior_precision=prior_precision,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=cholesky_refresh_interval,
            seed=seed,
            device=self.device,
        )

    @property
    def precision(self) -> torch.Tensor:
        return self.rff.precision

    @property
    def covariance(self) -> torch.Tensor:
        return self.rff.covariance

    @property
    def lengthscales(self) -> tuple[float, ...]:
        return self.rff.lengthscales

    @torch.no_grad()
    def project(self, raw_residuals: torch.Tensor) -> torch.Tensor:
        """L2-normalize raw LLM residuals directly onto ``S^{d_model - 1}`` (unwhitened)."""
        h64 = raw_residuals.to(device=self.device, dtype=torch.float64)
        return F.normalize(h64, p=2, dim=-1, eps=1e-12)

    @torch.no_grad()
    def rff_features(self, z: torch.Tensor) -> torch.Tensor:
        return _rff_features_2d_or_3d(self.rff, z.to(device=self.device, dtype=torch.float64))

    @torch.no_grad()
    def compute_psi_and_aleatoric(
        self,
        raw_or_normalized: torch.Tensor,
        *,
        already_whitened: bool = False,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = (
            raw_or_normalized.to(device=self.device, dtype=torch.float64)
            if already_whitened
            else self.project(raw_or_normalized)
        )
        return _compute_psi_and_aleatoric_from_z(
            self.rff,
            z,
            device=self.device,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )

    @torch.no_grad()
    def score(
        self,
        raw_or_normalized: torch.Tensor,
        *,
        already_whitened: bool = False,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        **_: Any,
    ) -> ObserverScores:
        raw_finite = compute_raw_finite_mask(
            raw_or_normalized,
            jitter_var=jitter_var,
            layer_var=layer_var,
            r_nat=r_nat,
            device=self.device,
        )
        _, psi, alea = self.compute_psi_and_aleatoric(
            raw_or_normalized,
            already_whitened=already_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        epi = ((psi @ self.rff.covariance) * psi).sum(dim=-1).clamp_min(0.0)
        bald = 0.5 * torch.log1p(epi / alea)
        valid = (
            raw_finite
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
            & torch.isfinite(bald)
        )
        bald = torch.where(valid, bald, torch.full_like(bald, float("-inf")))
        epi = torch.where(valid, epi, torch.zeros_like(epi))
        return ObserverScores(score=bald, epistemic=epi, aleatoric=alea)

    @torch.no_grad()
    def select_batch_parents(
        self,
        raw_or_normalized: torch.Tensor,
        m_parents: int,
        *,
        already_whitened: bool = False,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        pragmatic_scores: torch.Tensor | None = None,
        lambda_epi: float = 1.0,
        lambda_prag: float = 1.0,
        beta: float = 2.0,
        stochastic: bool = False,
        seed: int | None = None,
        **_: Any,
    ) -> BatchSelectionResult:
        raw_finite = compute_raw_finite_mask(
            raw_or_normalized,
            jitter_var=jitter_var,
            layer_var=layer_var,
            r_nat=r_nat,
            device=self.device,
        )
        z_mean, psi, alea = self.compute_psi_and_aleatoric(
            raw_or_normalized,
            already_whitened=already_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        return _select_batch_woodbury(
            self.rff,
            z_mean,
            psi,
            alea,
            m_parents,
            device=self.device,
            pragmatic_scores=pragmatic_scores,
            lambda_epi=lambda_epi,
            lambda_prag=lambda_prag,
            beta=beta,
            stochastic=stochastic,
            seed=seed,
            raw_finite=raw_finite,
        )

    @torch.no_grad()
    def update(
        self,
        raw_or_normalized: torch.Tensor,
        *,
        already_whitened: bool = False,
        selected_indices: Sequence[int] | torch.Tensor | None = None,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        generation: int = 0,
        **_: Any,
    ) -> dict[str, float]:
        raw_finite = torch.isfinite(raw_or_normalized).reshape(int(raw_or_normalized.shape[0]), -1).all(dim=-1)
        if jitter_var is not None:
            raw_finite = raw_finite & torch.isfinite(jitter_var.to(raw_finite.device)).reshape(-1)
        if layer_var is not None:
            raw_finite = raw_finite & torch.isfinite(layer_var.to(raw_finite.device)).reshape(-1)
        if r_nat is not None:
            raw_finite = raw_finite & torch.isfinite(r_nat.to(raw_finite.device)).reshape(-1)

        _, psi, alea = self.compute_psi_and_aleatoric(
            raw_or_normalized,
            already_whitened=already_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        valid_mask = (
            raw_finite.to(device=self.device)
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
        )
        return _update_rff_woodbury(
            self.rff,
            psi,
            alea,
            valid_mask,
            selected_indices=selected_indices,
            device=self.device,
        )

    def refresh_covariance(self) -> None:
        self.rff.refresh_covariance()

    def state_dict(self) -> dict[str, Any]:
        return {"embed_dim": self.embed_dim, "rff": self.rff.state_dict()}


# ---------------------------------------------------------------------------
# 2. OnlineWhitenedRffObserver (Phase 2 Arm 3 — Theorem 3B Live Counterexample)
# ---------------------------------------------------------------------------


def _fit_online_whitening_params(
    samples: torch.Tensor,
    *,
    r_rogue: int,
    d_out: int,
    eta_shrinkage: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fit All-but-the-Top + Ledoit-Wolf shrinkage whitening params ``(mu, W_white, eps_white)``."""
    h = samples.detach().to(device="cpu", dtype=torch.float64)
    n_ref, d_in = int(h.shape[0]), int(h.shape[1])
    if n_ref < 2:
        raise ValueError(f"Need at least 2 samples to refit online whitening, got {n_ref}.")
    if r_rogue + d_out > d_in:
        raise ValueError(f"r_rogue ({r_rogue}) + d_out ({d_out}) exceeds d_in ({d_in}).")

    mu = h.mean(dim=0)
    hc = h - mu.unsqueeze(0)
    cov = (hc.T @ hc) / float(n_ref)
    cov = 0.5 * (cov + cov.T)

    eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov)
    eigvals = torch.flip(eigvals_asc, dims=(0,)).clamp_min(0.0)
    eigvecs = torch.flip(eigvecs_asc, dims=(1,))

    max_abs_idx = eigvecs.abs().argmax(dim=0)
    signs = torch.sign(eigvecs[max_abs_idx, torch.arange(d_in)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    eigvecs = eigvecs * signs.unsqueeze(0)

    start = int(r_rogue)
    end = int(r_rogue) + int(d_out)
    u_sem = eigvecs[:, start:end]
    lam_sem = eigvals[start:end]

    pos_lam = lam_sem[lam_sem > 1e-12]
    if int(pos_lam.numel()) > 0:
        median_lam = float(torch.median(pos_lam).item())
    else:
        top_lam = float(eigvals[0].item()) if int(eigvals.numel()) > 0 else 1.0
        median_lam = max(top_lam * 1e-2, 1e-4)
    # Nonzero shrinkage floor prevents nullspace rsqrt(~1e-11) ~ 3.16e5 explosion on low-rank pools
    lambda_floor = max(1e-4, float(eta_shrinkage) * max(median_lam, 1e-4))
    eps_white = max(lambda_floor, float(eta_shrinkage) * median_lam)
    inv_sqrt = torch.rsqrt(lam_sem + eps_white)
    w_white = inv_sqrt.unsqueeze(1) * u_sem.T
    return mu, w_white, float(eps_white)


class OnlineWhitenedRffObserver:
    """Phase 2 Arm 3: Online-refitted PCA/shrinkage whitening WITHOUT transporting Lambda_t.

    Starts from an initial ``FrozenWhiteningProjection`` (or offline corpus), accumulates
    raw residuals of selected winners, and periodically refits ``(mu_t, W_white_t)``
    every ``refit_every`` generations on the evolving archive WITHOUT transporting the
    nonlinear RFF precision matrix ``Lambda_t`` — testing Theorem 3B's Loewner-monotonicity
    No-Go live during evolution!
    """

    def __init__(
        self,
        initial_whitening: FrozenWhiteningProjection,
        *,
        initial_corpus_residuals: torch.Tensor | None = None,
        refit_every: int = 15,
        max_archive_residuals: int = 4096,
        min_archive_for_pure_refit: int | None = None,
        num_features: int = 1024,
        lengthscales: Sequence[float] | None = None,
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 1.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        if not initial_whitening.is_frozen:
            raise RuntimeError("initial_whitening must be fitted first.")
        if refit_every <= 0:
            raise ValueError(f"refit_every must be >= 1, got {refit_every}")

        self.d_in = initial_whitening.d_in
        self.d_out = initial_whitening.d_out
        self.r_rogue = initial_whitening.r_rogue
        self.eta_shrinkage = initial_whitening.eta_shrinkage
        self.eps_norm = float(initial_whitening._eps_norm)
        self.refit_every = int(refit_every)
        self.max_archive_residuals = max(16, int(max_archive_residuals))
        self.min_archive_for_pure_refit = (
            int(min_archive_for_pure_refit)
            if min_archive_for_pure_refit is not None
            else max(16, self.r_rogue + self.d_out + 4)
        )
        self.device = torch.device(device)

        # Mutable online whitening state (intentionally NON-stationary per Thm. 3B)
        self.mu_cur: torch.Tensor = initial_whitening.mu_ref.to(dtype=torch.float64, device="cpu")
        self.w_white_cur: torch.Tensor = initial_whitening.W_white.to(dtype=torch.float64, device="cpu")
        self.eps_white_cur: float = initial_whitening.eps_white

        self._initial_corpus: torch.Tensor | None = (
            initial_corpus_residuals.detach().cpu().to(torch.float64).clone()
            if initial_corpus_residuals is not None
            else None
        )
        self._archive_chunks: list[torch.Tensor] = []
        self._archive_count: int = 0
        self.num_refits: int = 0
        self.last_refit_gen: int = -1
        self.refit_log: list[dict[str, float]] = []

        resolved_ls = (
            tuple(float(x) for x in lengthscales)
            if lengthscales is not None
            else initial_whitening.chordal_quantiles
        )
        self.rff = RffBlrObserver(
            embed_dim=self.d_out,
            num_features=num_features,
            lengthscales=resolved_ls,
            prior_precision=prior_precision,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=cholesky_refresh_interval,
            seed=seed,
            device=self.device,
        )

    @property
    def precision(self) -> torch.Tensor:
        return self.rff.precision

    @property
    def covariance(self) -> torch.Tensor:
        return self.rff.covariance

    @property
    def lengthscales(self) -> tuple[float, ...]:
        return self.rff.lengthscales

    @torch.no_grad()
    def project(self, raw_residuals: torch.Tensor) -> torch.Tensor:
        """Project raw residuals through the CURRENT (non-stationary) ``(mu_cur, w_white_cur)``."""
        h64 = raw_residuals.to(device="cpu", dtype=torch.float64)
        centered = h64 - self.mu_cur
        whitened = centered @ self.w_white_cur.T
        norms = torch.linalg.vector_norm(whitened, dim=-1, keepdim=True)
        z = whitened / (norms + self.eps_norm)
        return z.to(device=self.device, dtype=torch.float64)

    @torch.no_grad()
    def force_refit(self, samples: torch.Tensor, *, generation: int = -1) -> dict[str, float]:
        """Refit ``(mu_cur, w_white_cur)`` on ``samples`` WITHOUT transporting ``Lambda_t``."""
        prev_mu = self.mu_cur.clone()
        prev_w = self.w_white_cur.clone()
        new_mu, new_w, new_eps = _fit_online_whitening_params(
            samples,
            r_rogue=self.r_rogue,
            d_out=self.d_out,
            eta_shrinkage=self.eta_shrinkage,
        )
        self.mu_cur = new_mu
        self.w_white_cur = new_w
        self.eps_white_cur = new_eps
        self.num_refits += 1
        self.last_refit_gen = int(generation)

        mu_shift = float(torch.linalg.vector_norm(new_mu - prev_mu).item())
        w_shift = float(torch.linalg.matrix_norm(new_w - prev_w).item())
        rec = {
            "generation": float(generation),
            "num_refits": float(self.num_refits),
            "mu_shift_l2": mu_shift,
            "w_shift_fro": w_shift,
            "refit_samples": float(samples.shape[0]),
        }
        self.refit_log.append(rec)
        return rec

    def _collect_archive_residuals(self) -> torch.Tensor:
        if not self._archive_chunks:
            return torch.empty((0, self.d_in), dtype=torch.float64)
        all_arch = torch.cat(self._archive_chunks, dim=0)
        if int(all_arch.shape[0]) > self.max_archive_residuals:
            all_arch = all_arch[-self.max_archive_residuals :]
            self._archive_chunks = [all_arch]
            self._archive_count = int(all_arch.shape[0])
        return all_arch

    def _maybe_refit(self, generation: int) -> dict[str, float] | None:
        should_refit = (
            generation > 0
            and (generation % self.refit_every == 0)
            and (generation != self.last_refit_gen)
        )
        if not should_refit:
            return None
        arch = self._collect_archive_residuals()
        min_full_rank = max(self.min_archive_for_pure_refit, self.r_rogue + self.d_out + 1)
        if int(arch.shape[0]) >= min_full_rank:
            fit_pool = arch
        elif self._initial_corpus is not None and int(self._initial_corpus.shape[0] + arch.shape[0]) > (self.r_rogue + self.d_out):
            # Blend initial corpus with growing archive until archive reaches full rank
            fit_pool = torch.cat([self._initial_corpus, arch], dim=0)
        else:
            return None
        return self.force_refit(fit_pool, generation=generation)

    @torch.no_grad()
    def compute_psi_and_aleatoric(
        self,
        raw_or_whitened: torch.Tensor,
        *,
        already_whitened: bool = False,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = (
            raw_or_whitened.to(device=self.device, dtype=torch.float64)
            if already_whitened
            else self.project(raw_or_whitened)
        )
        return _compute_psi_and_aleatoric_from_z(
            self.rff,
            z,
            device=self.device,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )

    @torch.no_grad()
    def score(
        self,
        raw_or_whitened: torch.Tensor,
        *,
        already_whitened: bool = False,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        **_: Any,
    ) -> ObserverScores:
        raw_finite = compute_raw_finite_mask(
            raw_or_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            r_nat=r_nat,
            device=self.device,
        )
        _, psi, alea = self.compute_psi_and_aleatoric(
            raw_or_whitened,
            already_whitened=already_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        epi = ((psi @ self.rff.covariance) * psi).sum(dim=-1).clamp_min(0.0)
        bald = 0.5 * torch.log1p(epi / alea)
        valid = (
            raw_finite
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
            & torch.isfinite(bald)
        )
        bald = torch.where(valid, bald, torch.full_like(bald, float("-inf")))
        epi = torch.where(valid, epi, torch.zeros_like(epi))
        return ObserverScores(score=bald, epistemic=epi, aleatoric=alea)

    @torch.no_grad()
    def select_batch_parents(
        self,
        raw_or_whitened: torch.Tensor,
        m_parents: int,
        *,
        already_whitened: bool = False,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        pragmatic_scores: torch.Tensor | None = None,
        lambda_epi: float = 1.0,
        lambda_prag: float = 1.0,
        beta: float = 2.0,
        stochastic: bool = False,
        seed: int | None = None,
        **_: Any,
    ) -> BatchSelectionResult:
        raw_finite = compute_raw_finite_mask(
            raw_or_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            r_nat=r_nat,
            device=self.device,
        )
        z_mean, psi, alea = self.compute_psi_and_aleatoric(
            raw_or_whitened,
            already_whitened=already_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        return _select_batch_woodbury(
            self.rff,
            z_mean,
            psi,
            alea,
            m_parents,
            device=self.device,
            pragmatic_scores=pragmatic_scores,
            lambda_epi=lambda_epi,
            lambda_prag=lambda_prag,
            beta=beta,
            stochastic=stochastic,
            seed=seed,
            raw_finite=raw_finite,
        )

    @torch.no_grad()
    def update(
        self,
        raw_or_whitened: torch.Tensor,
        *,
        already_whitened: bool = False,
        selected_indices: Sequence[int] | torch.Tensor | None = None,
        jitter_var: torch.Tensor | None = None,
        layer_var: torch.Tensor | None = None,
        alpha_layer: float = 0.0,
        r_nat: torch.Tensor | None = None,
        alpha_nat: float = 0.0,
        generation: int = 0,
        **_: Any,
    ) -> dict[str, float]:
        raw_finite = torch.isfinite(raw_or_whitened).reshape(int(raw_or_whitened.shape[0]), -1).all(dim=-1)
        if jitter_var is not None:
            raw_finite = raw_finite & torch.isfinite(jitter_var.to(raw_finite.device)).reshape(-1)
        if layer_var is not None:
            raw_finite = raw_finite & torch.isfinite(layer_var.to(raw_finite.device)).reshape(-1)
        if r_nat is not None:
            raw_finite = raw_finite & torch.isfinite(r_nat.to(raw_finite.device)).reshape(-1)

        # Record raw selected residuals in evolving archive for online whitening refits
        if not already_whitened:
            h_cpu = raw_or_whitened.detach().cpu().to(torch.float64)
            if h_cpu.ndim == 3:
                h_store = h_cpu.mean(dim=1)
            else:
                h_store = h_cpu
            if selected_indices is not None:
                sel_cpu = (
                    selected_indices.detach().to(device="cpu", dtype=torch.long)
                    if isinstance(selected_indices, torch.Tensor)
                    else torch.as_tensor(list(selected_indices), dtype=torch.long, device="cpu")
                )
                h_store = h_store.index_select(0, sel_cpu)
            h_ok = torch.isfinite(h_store).all(dim=-1)
            if bool(h_ok.any().item()):
                kept = h_store[h_ok]
                self._archive_chunks.append(kept)
                self._archive_count += int(kept.shape[0])

        _, psi, alea = self.compute_psi_and_aleatoric(
            raw_or_whitened,
            already_whitened=already_whitened,
            jitter_var=jitter_var,
            layer_var=layer_var,
            alpha_layer=alpha_layer,
            r_nat=r_nat,
            alpha_nat=alpha_nat,
        )
        valid_mask = (
            raw_finite.to(device=self.device)
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
        )
        stats = _update_rff_woodbury(
            self.rff,
            psi,
            alea,
            valid_mask,
            selected_indices=selected_indices,
            device=self.device,
        )

        refit_info = self._maybe_refit(int(generation))
        stats["online_num_refits"] = float(self.num_refits)
        stats["online_did_refit"] = 1.0 if refit_info is not None else 0.0
        if refit_info is not None:
            stats["online_mu_shift_l2"] = refit_info["mu_shift_l2"]
            stats["online_w_shift_fro"] = refit_info["w_shift_fro"]
        return stats

    def refresh_covariance(self) -> None:
        self.rff.refresh_covariance()

    def state_dict(self) -> dict[str, Any]:
        return {
            "d_in": self.d_in,
            "d_out": self.d_out,
            "r_rogue": self.r_rogue,
            "eta_shrinkage": self.eta_shrinkage,
            "refit_every": self.refit_every,
            "num_refits": self.num_refits,
            "last_refit_gen": self.last_refit_gen,
            "mu_cur": self.mu_cur.clone(),
            "w_white_cur": self.w_white_cur.clone(),
            "rff": self.rff.state_dict(),
        }


# ---------------------------------------------------------------------------
# 3. WhitenedAsalKnnObserver (Phase 2 Arm 4 — ASAL Analog)
# ---------------------------------------------------------------------------


class WhitenedAsalKnnObserver:
    """Phase 2 Arm 4: Frozen-whitened k-NN (k=5) cosine novelty over the growing archive."""

    def __init__(
        self,
        whitening: FrozenWhiteningProjection,
        *,
        k: int = 5,
        max_archive_size: int = 10_000,
        device: str | torch.device = "cpu",
    ) -> None:
        if not whitening.is_frozen:
            raise RuntimeError("WhitenedAsalKnnObserver requires a frozen FrozenWhiteningProjection.")
        if k <= 0:
            raise ValueError(f"k must be >= 1, got {k}")
        self.whitening = whitening
        self.k = int(k)
        self.max_archive_size = max(16, int(max_archive_size))
        self.device = torch.device(device)
        self._archive: torch.Tensor = torch.empty((0, whitening.d_out), dtype=torch.float32)

    @property
    def archive_size(self) -> int:
        return int(self._archive.shape[0])

    @torch.no_grad()
    def project(self, raw_residuals: torch.Tensor) -> torch.Tensor:
        return self.whitening.transform(raw_residuals, dtype=torch.float32).to(self.device)

    def _to_unit_2d_and_jitter(
        self, raw_or_whitened: torch.Tensor, *, already_whitened: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = (
            raw_or_whitened.to(device=self.device, dtype=torch.float32)
            if already_whitened
            else self.project(raw_or_whitened)
        )
        if z.ndim == 3:
            z_views = F.normalize(z, p=2, dim=-1, eps=1e-12)
            z_mean_raw = z_views.mean(dim=1)
            jitter = (z_views - z_mean_raw.unsqueeze(1)).pow(2).sum(dim=-1).mean(dim=1)
            z_unit = F.normalize(z_mean_raw, p=2, dim=-1, eps=1e-12)
            return z_unit, jitter
        if z.ndim != 2:
            raise ValueError(f"Expected 2D or 3D embeddings, got shape {tuple(z.shape)}.")
        z_unit = F.normalize(z, p=2, dim=-1, eps=1e-12)
        return z_unit, torch.zeros((int(z_unit.shape[0]),), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def score(
        self,
        raw_or_whitened: torch.Tensor,
        *,
        already_whitened: bool = False,
        **_: Any,
    ) -> ObserverScores:
        raw_finite = compute_raw_finite_mask(raw_or_whitened, device=self.device)
        z_unit, jitter = self._to_unit_2d_and_jitter(
            raw_or_whitened, already_whitened=already_whitened
        )
        b_size = int(z_unit.shape[0])
        z_safe = torch.where(raw_finite.unsqueeze(-1), z_unit, torch.zeros_like(z_unit))
        if self.archive_size > 0:
            arch = self._archive.to(device=self.device, dtype=torch.float32)
            pool = torch.cat([z_safe, arch], dim=0)
            pool_finite = torch.cat(
                [raw_finite, torch.ones((self.archive_size,), dtype=torch.bool, device=self.device)],
                dim=0,
            )
        else:
            pool = z_safe
            pool_finite = raw_finite

        dists = (1.0 - (z_safe @ pool.T)).clamp_min(0.0)
        diag_idx = torch.arange(b_size, device=self.device)
        dists[diag_idx, diag_idx] = float("inf")
        if not bool(pool_finite.all().item()):
            dists[:, ~pool_finite] = float("inf")

        n_valid_pool = int(pool_finite.sum().item())
        n_neighbors = min(self.k, max(0, n_valid_pool - 1))
        if n_neighbors <= 0:
            novelty = torch.zeros((b_size,), dtype=torch.float64, device=self.device)
        else:
            knn_dists, _ = torch.topk(dists, k=n_neighbors, dim=-1, largest=False)
            novelty = knn_dists.double().mean(dim=-1)

        valid_nov = raw_finite & torch.isfinite(novelty)
        score_out = torch.where(valid_nov, novelty, torch.full_like(novelty, float("-inf")))
        epi_out = torch.where(valid_nov, novelty, torch.zeros_like(novelty))
        return ObserverScores(
            score=score_out,
            epistemic=epi_out,
            aleatoric=jitter.double(),
        )

    @torch.no_grad()
    def select_batch_parents(
        self,
        raw_or_whitened: torch.Tensor,
        m_parents: int,
        *,
        already_whitened: bool = False,
        pragmatic_scores: torch.Tensor | None = None,
        lambda_epi: float = 1.0,
        lambda_prag: float = 1.0,
        beta: float = 2.0,
        stochastic: bool = False,
        seed: int | None = None,
        **_: Any,
    ) -> BatchSelectionResult:
        """Select ``m_parents`` distinct parents via independent ASAL k-NN ranking / Boltzmann."""
        t0 = time.perf_counter()
        raw_finite = compute_raw_finite_mask(raw_or_whitened, device=self.device)
        z_unit, _ = self._to_unit_2d_and_jitter(
            raw_or_whitened, already_whitened=already_whitened
        )
        obs = self.score(raw_or_whitened, already_whitened=already_whitened)
        nov = obs.score.to(device=self.device, dtype=torch.float64)
        n_cand = int(nov.shape[0])
        k_pick = min(int(m_parents), n_cand)
        if k_pick <= 0:
            return BatchSelectionResult([], [], 0.0, 0.0, 0.0)

        finite_cand = raw_finite & torch.isfinite(nov)
        if pragmatic_scores is not None:
            prag = pragmatic_scores.to(device=self.device, dtype=torch.float64).reshape(n_cand)
            finite_cand = finite_cand & torch.isfinite(prag)
            combined = float(lambda_epi) * _safe_zscore_1d_f64(nov) + float(lambda_prag) * _safe_zscore_1d_f64(prag)
        else:
            combined = _safe_zscore_1d_f64(nov) if stochastic else nov

        combined = torch.where(finite_cand & torch.isfinite(combined), combined, torch.full_like(combined, float("-inf")))

        if stochastic and n_cand > 1:
            gen: torch.Generator | None = None
            if seed is not None:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(seed))
            logits = float(beta) * combined
            u = torch.rand(logits.shape, generator=gen, device=self.device, dtype=torch.float64).clamp(
                1e-12, 1.0 - 1e-12
            )
            gumbel = -torch.log(-torch.log(u))
            order = torch.argsort(logits + gumbel, descending=True)
        else:
            order = torch.argsort(combined, descending=True)

        selected = [int(i) for i in order[:k_pick].tolist()]
        gains = [float(nov[i].item()) for i in selected]

        sel_t = torch.tensor(selected, dtype=torch.long, device=self.device)
        z_sel = z_unit.index_select(0, sel_t)
        if k_pick >= 2:
            sim = z_sel @ z_sel.T
            off = ~torch.eye(k_pick, dtype=torch.bool, device=self.device)
            mean_cos = float(sim[off].mean().item())
        else:
            mean_cos = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BatchSelectionResult(
            selected_indices=selected,
            step_bald_gains=gains,
            joint_batch_mi=float(sum(gains)),
            mean_pairwise_cos=mean_cos,
            elapsed_ms=elapsed_ms,
        )

    @torch.no_grad()
    def update(
        self,
        raw_or_whitened: torch.Tensor,
        *,
        already_whitened: bool = False,
        selected_indices: Sequence[int] | torch.Tensor | None = None,
        generation: int = 0,
        **_: Any,
    ) -> dict[str, float]:
        z_unit, _ = self._to_unit_2d_and_jitter(
            raw_or_whitened, already_whitened=already_whitened
        )
        if selected_indices is not None:
            idx = torch.as_tensor(
                list(selected_indices) if not isinstance(selected_indices, torch.Tensor) else selected_indices,
                dtype=torch.long,
                device=z_unit.device,
            )
            z_unit = z_unit.index_select(0, idx)
        z_cpu = z_unit.detach().cpu().float()
        valid = torch.isfinite(z_cpu).all(dim=-1)
        if bool(valid.any().item()):
            z_cpu = z_cpu[valid]
            if self.archive_size == 0:
                self._archive = z_cpu
            else:
                self._archive = torch.cat([self._archive, z_cpu], dim=0)
            if self.archive_size > self.max_archive_size:
                # Deterministic strided retention to keep memory bounded
                keep_idx = torch.linspace(0, self.archive_size - 1, steps=self.max_archive_size).long()
                self._archive = self._archive.index_select(0, keep_idx)
        return {"knn_archive_size": float(self.archive_size)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "max_archive_size": self.max_archive_size,
            "archive": self._archive.clone(),
        }


# ---------------------------------------------------------------------------
# 4. LlmAsJudgeObserver (Phase 2 Arm 5 — VLM-Picbreeder / QDAIF Analog)
# ---------------------------------------------------------------------------


def _clone_dynamic_cache(cache: DynamicCache, batch_size: int) -> DynamicCache:
    cloned = copy.deepcopy(cache)
    if batch_size > 1:
        cloned.batch_repeat_interleave(batch_size)
    return cloned


class LlmAsJudgeObserver:
    """Phase 2 Arm 5: Frozen-LLM Log-Prob Rubric Judge (VLM-Picbreeder / QDAIF analog).

    Scores each candidate text's novelty and interestingness conditioned on a rolling
    history window of recently discovered archive elites via a **single batched
    forward pass** using a shared KV-cached history prefix (ZERO autoregressive
    decoding!). Computes the exact log-probability rubric margin:
        ``log P_teacher(positive_tokens | history, candidate) - log P_teacher(negative_tokens | history, candidate)``.

    Because the frozen teacher's judgment conditions on an ever-growing rolling window
    of prior elites without Bayesian precision contraction, it faithfully tests the
    context-growth stalling & auto-sycophancy dynamics reported in Earle et al.
    (GECCO 2026, VLM-Picbreeder) and Bradley et al. (ICLR 2024, QDAIF).

    The prompt is the rubric, the numbered history and a closing question. By default its last ``max_history_tokens``
    tokens are kept, as in the stored runs, so that a long history pushes out the rubric first and may cut an item in
    two. With ``whole_history_items`` the oldest items are left out until rubric, question and the remaining items fit.
    ``project_last_position`` computes the logits at the last position of each text only; the default computes them at
    every position, as in the stored runs, and reads the same row.
    """

    # Every score is a pass of the model over the text, so the engine does not rescore its novelty pool with this observer.
    scores_embeddings: bool = False

    DEFAULT_SYSTEM_PROMPT = (
        "Evaluate whether the candidate conceptual statement is genuinely novel, "
        "coherent, and interesting compared to previously discovered ideas.\n"
    )

    def __init__(
        self,
        teacher: LLMTeacherSAEEncoder | None = None,
        *,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        whitening: FrozenWhiteningProjection | None = None,
        max_history_items: int = 16,
        max_history_tokens: int = 384,
        max_candidate_tokens: int = 64,
        positive_labels: Sequence[str] = (" Yes", " yes", " High", " Novel"),
        negative_labels: Sequence[str] = (" No", " no", " Low", " Boring"),
        rubric_header: str | None = None,
        device: str | torch.device | None = None,
        whole_history_items: bool = False,
        project_last_position: bool = False,
    ) -> None:
        if teacher is not None:
            self.model = teacher.model
            self.tokenizer = teacher.tokenizer
            self.device = torch.device(device) if device is not None else teacher.device
        elif model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.device = (
                torch.device(device)
                if device is not None
                else next(model.parameters()).device
            )
        else:
            raise ValueError("Provide either teacher (LLMTeacherSAEEncoder) or (model, tokenizer).")

        self.whitening = whitening
        self.max_history_items = max(1, int(max_history_items))
        self.max_history_tokens = max(32, int(max_history_tokens))
        self.max_candidate_tokens = max(8, int(max_candidate_tokens))
        self.rubric_header = rubric_header or self.DEFAULT_SYSTEM_PROMPT
        self.whole_history_items = bool(whole_history_items)
        self.project_last_position = bool(project_last_position)

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        self.pos_token_ids = self._resolve_label_token_ids(positive_labels, fallback_idx=0)
        self.neg_token_ids = self._resolve_label_token_ids(negative_labels, fallback_idx=1)

        self.history_texts: list[str] = []
        self._cached_history_key: tuple[str, ...] | None = None
        self._cached_prefix_kv: DynamicCache | None = None
        self._cached_prefix_len: int = 0
        self.last_mean_margin: float = 0.0
        self.total_judge_batches: int = 0

    def _resolve_label_token_ids(self, labels: Sequence[str], *, fallback_idx: int) -> list[int]:
        ids: list[int] = []
        for lbl in labels:
            enc = self.tokenizer.encode(str(lbl), add_special_tokens=False)
            if enc:
                tok = int(enc[0])
                if tok not in ids:
                    ids.append(tok)
        if not ids:
            vocab_size = int(getattr(self.model.config, "vocab_size", 32))
            ids = [min(fallback_idx, max(0, vocab_size - 1))]
        return ids

    def _build_history_prefix_text(self, items: Sequence[str]) -> str:
        lines = [self.rubric_header]
        if items:
            lines.append("Previously discovered ideas:")
            for idx, txt in enumerate(items, start=1):
                lines.append(f"{idx}. {txt.strip()}")
        else:
            lines.append("Previously discovered ideas: (none yet)")
        lines.append("Is the next candidate genuinely novel and interesting? Answer Yes or No.")
        return "\n".join(lines) + "\n"

    def _history_prefix_ids(self) -> list[int]:
        """Token ids of the current history prefix (cut to ``max_history_tokens``, BOS-prepended)."""
        items = list(self.history_texts)
        while True:
            prefix_str = self._build_history_prefix_text(items)
            p_ids = [int(t) for t in self.tokenizer.encode(prefix_str, add_special_tokens=False)]
            if not self.whole_history_items or not items or len(p_ids) <= self.max_history_tokens:
                break
            items.pop(0)  # the oldest
        # Respect max_history_tokens by keeping the tail (most recent elites + question)
        if not self.whole_history_items and len(p_ids) > self.max_history_tokens:
            p_ids = p_ids[-self.max_history_tokens :]
        bos = getattr(self.tokenizer, "bos_token_id", None)
        if bos is not None:
            p_ids = [int(bos)] + p_ids
        if not p_ids:
            p_ids = [int(self.tokenizer.pad_token_id)]
        return p_ids

    def prompt_contents(self) -> dict[str, Any]:
        """What the prompt for the current history holds after the cut to ``max_history_tokens``."""
        prompt = " ".join(self.tokenizer.decode(self._history_prefix_ids(), skip_special_tokens=True).split())
        return {
            "history_items": len(self.history_texts),
            "whole_items_in_prompt": sum(" ".join(t.split()) in prompt for t in self.history_texts),
            "rubric_in_prompt": " ".join(self.rubric_header.split()) in prompt,
        }

    def _last_position_logits(self, inputs: dict[str, Any], positions: torch.Tensor) -> torch.Tensor:
        """Logits ``(B, V)`` at one position per row; the vocabulary projection sees only these rows."""
        backbone = next(m for m in (getattr(self.model, n, None) for n in ("model", "transformer", "gpt_neox")) if m is not None)
        hidden = backbone(**inputs).last_hidden_state  # (B, S, d), after the final norm
        logits = self.model.get_output_embeddings()(hidden[torch.arange(len(positions), device=hidden.device), positions])
        softcap = getattr(self.model.config, "final_logit_softcapping", None)
        return logits if softcap is None else torch.tanh(logits / softcap) * softcap

    @torch.inference_mode()
    def _get_history_prefix_kv(self) -> tuple[DynamicCache, int]:
        key = tuple(self.history_texts)
        if self._cached_history_key == key and self._cached_prefix_kv is not None:
            return self._cached_prefix_kv, self._cached_prefix_len

        p_ids = self._history_prefix_ids()

        prefix_t = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=prefix_t, use_cache=True)
        self._cached_history_key = key
        self._cached_prefix_kv = out.past_key_values
        self._cached_prefix_len = int(prefix_t.shape[1])
        return self._cached_prefix_kv, self._cached_prefix_len

    @torch.inference_mode()
    def score_texts(self, texts: Sequence[str]) -> ObserverScores:
        """Score candidate texts in a single KV-cached batched forward pass."""
        text_list = [str(t) for t in texts]
        b_size = len(text_list)
        if b_size == 0:
            empty = torch.empty((0,), dtype=torch.float64, device=self.device)
            return ObserverScores(score=empty, epistemic=empty.clone(), aleatoric=empty.clone())

        prefix_kv, prefix_len = self._get_history_prefix_kv()
        pad_id = int(self.tokenizer.pad_token_id)

        verdict_suffix = "\nVerdict:"
        verdict_ids = [int(t) for t in self.tokenizer.encode(verdict_suffix, add_special_tokens=False)]

        seq_ids: list[list[int]] = []
        last_positions: list[int] = []
        for raw in text_list:
            cand_str = f"Candidate: {raw.strip()}"
            c_ids = [int(t) for t in self.tokenizer.encode(cand_str, add_special_tokens=False)]
            c_ids = c_ids[: self.max_candidate_tokens]
            full_s = c_ids + verdict_ids
            if not full_s:
                full_s = [pad_id]
            seq_ids.append(full_s)
            last_positions.append(len(full_s) - 1)

        max_s = max(len(s) for s in seq_ids)
        suf_ids = torch.full((b_size, max_s), pad_id, dtype=torch.long, device=self.device)
        suf_attn = torch.zeros((b_size, max_s), dtype=torch.long, device=self.device)
        for i, ids_i in enumerate(seq_ids):
            n_i = len(ids_i)
            suf_ids[i, :n_i] = torch.tensor(ids_i, dtype=torch.long, device=self.device)
            suf_attn[i, :n_i] = 1

        prefix_ones = torch.ones((b_size, prefix_len), dtype=torch.long, device=self.device)
        full_attn = torch.cat([prefix_ones, suf_attn], dim=1)
        pkv_work = _clone_dynamic_cache(prefix_kv, b_size)

        # Ensure cache_position is consistent with prefix_len across GPT-2 / Gemma / Llama
        cache_pos = torch.arange(prefix_len, prefix_len + max_s, dtype=torch.long, device=self.device)
        row_idx = torch.arange(b_size, device=self.device)
        pos_idx = torch.tensor(last_positions, dtype=torch.long, device=self.device)
        inputs = {
            "input_ids": suf_ids,
            "attention_mask": full_attn,
            "past_key_values": pkv_work,
            "cache_position": cache_pos,
            "use_cache": False,
        }
        if self.project_last_position:
            final_logits = self._last_position_logits(inputs, pos_idx).float()  # (B, V)
        else:
            try:
                out = self.model(**inputs)
            except TypeError:
                del inputs["cache_position"]
                out = self.model(**inputs)
            logits = out.logits.float()  # (B, max_s, V)
            final_logits = logits[row_idx, pos_idx, :]  # (B, V)
        log_probs = F.log_softmax(final_logits, dim=-1)

        pos_idx_t = torch.tensor(self.pos_token_ids, dtype=torch.long, device=self.device)
        neg_idx_t = torch.tensor(self.neg_token_ids, dtype=torch.long, device=self.device)
        logp_pos = torch.logsumexp(log_probs.index_select(-1, pos_idx_t), dim=-1)
        logp_neg = torch.logsumexp(log_probs.index_select(-1, neg_idx_t), dim=-1)
        margin = (logp_pos - logp_neg).double()

        # Soft probability entropy as an auxiliary aleatoric diagnostic
        p_yes = torch.sigmoid(margin).clamp(1e-6, 1.0 - 1e-6)
        bin_ent = -(p_yes * torch.log(p_yes) + (1.0 - p_yes) * torch.log(1.0 - p_yes))

        self.last_mean_margin = float(margin.mean().item())
        self.total_judge_batches += 1
        return ObserverScores(score=margin, epistemic=margin.clone(), aleatoric=bin_ent)

    @torch.inference_mode()
    def score(
        self,
        raw_or_whitened: torch.Tensor | None = None,
        *,
        texts: Sequence[str] | None = None,
        **_: Any,
    ) -> ObserverScores:
        if texts is None:
            raise ValueError("LlmAsJudgeObserver.score requires texts=Sequence[str].")
        return self.score_texts(texts)

    @torch.inference_mode()
    def select_batch_parents(
        self,
        raw_or_whitened: torch.Tensor | None,
        m_parents: int,
        *,
        texts: Sequence[str] | None = None,
        already_whitened: bool = False,
        pragmatic_scores: torch.Tensor | None = None,
        precomputed_scores: ObserverScores | torch.Tensor | None = None,
        lambda_epi: float = 1.0,
        lambda_prag: float = 1.0,
        beta: float = 2.0,
        stochastic: bool = False,
        seed: int | None = None,
        **_: Any,
    ) -> BatchSelectionResult:
        if texts is None and precomputed_scores is None:
            raise ValueError("LlmAsJudgeObserver.select_batch_parents requires texts=Sequence[str] or precomputed_scores.")
        t0 = time.perf_counter()
        if precomputed_scores is not None:
            raw_s = (
                precomputed_scores.score
                if isinstance(precomputed_scores, ObserverScores)
                else precomputed_scores
            )
            judge_s = raw_s.to(device=self.device, dtype=torch.float64).reshape(-1)
        else:
            assert texts is not None
            obs = self.score_texts(texts)
            judge_s = obs.score.to(device=self.device, dtype=torch.float64)
        n_cand = int(judge_s.shape[0])
        k_pick = min(int(m_parents), n_cand)
        if k_pick <= 0:
            return BatchSelectionResult([], [], 0.0, 0.0, 0.0)

        if pragmatic_scores is not None:
            prag = pragmatic_scores.to(device=self.device, dtype=torch.float64).reshape(n_cand)
            combined = float(lambda_epi) * zscore_1d(judge_s).double() + float(lambda_prag) * zscore_1d(prag).double()
        else:
            combined = zscore_1d(judge_s).double() if stochastic else judge_s

        if stochastic and n_cand > 1:
            gen = None
            if seed is not None:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(seed))
            logits = float(beta) * combined
            u = torch.rand(logits.shape, generator=gen, device=self.device, dtype=torch.float64).clamp(
                1e-12, 1.0 - 1e-12
            )
            gumbel = -torch.log(-torch.log(u))
            order = torch.argsort(logits + gumbel, descending=True)
        else:
            order = torch.argsort(combined, descending=True)

        selected = [int(i) for i in order[:k_pick].tolist()]
        gains = [float(judge_s[i].item()) for i in selected]

        mean_cos = 0.0
        if raw_or_whitened is not None and k_pick >= 2:
            if already_whitened or self.whitening is None:
                z = raw_or_whitened.to(device=self.device, dtype=torch.float32)
            else:
                z = self.whitening.transform(raw_or_whitened, dtype=torch.float32).to(self.device)
            if z.ndim == 3:
                z = z.mean(dim=1)
            z_unit = F.normalize(z, p=2, dim=-1, eps=1e-12)
            sel_t = torch.tensor(selected, dtype=torch.long, device=self.device)
            z_sel = z_unit.index_select(0, sel_t)
            sim = z_sel @ z_sel.T
            off = ~torch.eye(k_pick, dtype=torch.bool, device=self.device)
            mean_cos = float(sim[off].mean().item())

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BatchSelectionResult(
            selected_indices=selected,
            step_bald_gains=gains,
            joint_batch_mi=float(sum(gains)),
            mean_pairwise_cos=mean_cos,
            elapsed_ms=elapsed_ms,
        )

    @torch.inference_mode()
    def update(
        self,
        raw_or_whitened: torch.Tensor | None = None,
        *,
        texts: Sequence[str] | None = None,
        selected_indices: Sequence[int] | torch.Tensor | None = None,
        generation: int = 0,
        **_: Any,
    ) -> dict[str, float]:
        if texts is not None:
            text_list = [str(t) for t in texts]
            if selected_indices is not None:
                idx_list = (
                    selected_indices.tolist()
                    if isinstance(selected_indices, torch.Tensor)
                    else [int(i) for i in selected_indices]
                )
                chosen = [text_list[i] for i in idx_list if 0 <= i < len(text_list)]
            else:
                chosen = text_list
            # Append top selected elite(s) into rolling history window
            for txt in chosen[:2]:
                clean = txt.strip()
                if clean:
                    self.history_texts.append(clean)
            if len(self.history_texts) > self.max_history_items:
                self.history_texts = self.history_texts[-self.max_history_items :]
            # Invalidate prefix cache when history changed
            self._cached_history_key = None
            self._cached_prefix_kv = None
            # Report the post-update prefix length (tokenization only, no forward pass);
            # the KV cache itself is rebuilt lazily on the next score_texts call.
            self._cached_prefix_len = len(self._history_prefix_ids())

        return {
            "judge_history_size": float(len(self.history_texts)),
            "judge_context_tokens": float(self._cached_prefix_len),
            "judge_mean_margin": float(self.last_mean_margin),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "history_texts": list(self.history_texts),
            "max_history_items": self.max_history_items,
            "max_history_tokens": self.max_history_tokens,
            "pos_token_ids": list(self.pos_token_ids),
            "neg_token_ids": list(self.neg_token_ids),
        }


# ---------------------------------------------------------------------------
# 5. NaiveAllSaeLseScorer & NaiveZScoreSaeScorer (Phase 3 Arm 5 — Theorem 1)
# ---------------------------------------------------------------------------


class NaiveAllSaeLseScorer:
    """Phase 3 Arm 5a: Uncurated all-``D_SAE`` LogSumExp pragmatic scorer (Theorem 1 Eq. 1.9).

    Operates over raw uncurated, uncalibrated SAE activations across all ``D_SAE``
    latents with zero frequency filtering, zero negative bank ``D_-``, and zero
    conditional-active scale normalization.
    """

    def __init__(self, tau: float = 15.0) -> None:
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.tau = float(tau)

    @torch.no_grad()
    def score(
        self,
        sae_acts: torch.Tensor,
        *,
        r_nat: torch.Tensor | None = None,
        kappa_amb: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score raw SAE activations ``(B, D_SAE)`` or ``(B, V, D_SAE)``."""
        a = sae_acts.to(dtype=torch.float64).clamp_min(0.0)
        d_sae = max(1, int(a.shape[-1]))
        u_raw = (torch.logsumexp(self.tau * a, dim=-1) - math.log(float(d_sae))) / self.tau
        max_pos, best_idx = a.max(dim=-1)
        out: dict[str, torch.Tensor] = {
            "u_broad": u_raw.float(),
            "margin": max_pos.float(),
            "max_pos": max_pos.float(),
            "best_concept_idx": best_idx,
        }
        if a.ndim == 3:
            eot = compute_u_eot_sd(u_raw, kappa_amb=kappa_amb, r_nat=r_nat)
            m_eot = compute_u_eot_sd(max_pos, kappa_amb=kappa_amb, r_nat=r_nat)
            out["u_eot_sd"] = eot["u_eot"].float()
            out["u_mean"] = eot["u_mean"].float()
            out["u_sd_pop"] = eot["u_sd_pop"].float()
            out["margin_eot"] = m_eot["u_eot"].float()
            out["best_concept_idx_eot"] = a.mean(dim=1).argmax(dim=-1)
        elif r_nat is not None:
            rn = r_nat.to(device=u_raw.device, dtype=torch.float32).reshape_as(out["u_broad"])
            out["u_broad"] = out["u_broad"] + rn
            out["margin"] = out["margin"] + rn
        return out


class NaiveZScoreSaeScorer:
    """Phase 3 Arm 5b: Naive unconditional corpus z-score SAE scorer (Theorem 1(5)).

    Standardizes every SAE latent by its unconditional corpus mean and population SD:
        ``z_k(o) = (a_k(o) - mu_k) / sigma_k``,
    which explodes ultra-rare latents by ``Theta(f_k^{-1/2})`` on ordinary misfires!
    """

    def __init__(
        self,
        tau: float = 15.0,
        eps: float = 1e-6,
        mu: torch.Tensor | None = None,
        sigma: torch.Tensor | None = None,
    ) -> None:
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.tau = float(tau)
        self.eps = float(eps)
        self.mu: torch.Tensor | None = mu.detach().cpu().to(torch.float64).clone() if mu is not None else None
        self.sigma: torch.Tensor | None = (
            sigma.detach().cpu().to(torch.float64).clone() if sigma is not None else None
        )

    @property
    def is_fitted(self) -> bool:
        return self.mu is not None and self.sigma is not None

    @torch.no_grad()
    def fit(self, ref_sae_acts: torch.Tensor) -> "NaiveZScoreSaeScorer":
        """Fit unconditional corpus ``mu_k`` and population ``sigma_k`` across all ``D_SAE`` latents."""
        a = ref_sae_acts.detach().cpu().to(dtype=torch.float64).clamp_min(0.0)
        if a.ndim != 2 or int(a.shape[0]) < 2:
            raise ValueError(f"Expected 2D [N_ref >= 2, D_SAE] activations, got {tuple(a.shape)}.")
        self.mu = a.mean(dim=0)
        self.sigma = a.std(dim=0, correction=0)
        return self

    @classmethod
    def from_moments(
        cls,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        *,
        tau: float = 15.0,
        eps: float = 1e-6,
    ) -> "NaiveZScoreSaeScorer":
        return cls(tau=tau, eps=eps, mu=mu, sigma=sigma)

    @torch.no_grad()
    def z_scores(self, sae_acts: torch.Tensor) -> torch.Tensor:
        """Compute unconditional z-scores ``(a_k - mu_k) / sigma_k`` (dead features zeroed)."""
        if not self.is_fitted or self.mu is None or self.sigma is None:
            raise RuntimeError("NaiveZScoreSaeScorer must be fitted via fit() before scoring.")
        a = sae_acts.to(dtype=torch.float64).clamp_min(0.0)
        mu = self.mu.to(device=a.device, dtype=torch.float64)
        sig = self.sigma.to(device=a.device, dtype=torch.float64)
        active = sig > self.eps
        safe_sig = torch.where(active, sig, torch.ones_like(sig))
        z = torch.where(active, (a - mu) / safe_sig, torch.zeros_like(a))
        return z

    @torch.no_grad()
    def score(
        self,
        sae_acts: torch.Tensor,
        *,
        r_nat: torch.Tensor | None = None,
        kappa_amb: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute naive unconditional z-score LSE pragmatic scores on ``(B, D_SAE)`` or ``(B, V, D_SAE)``."""
        z = self.z_scores(sae_acts)
        assert self.sigma is not None
        active = self.sigma.to(device=z.device) > self.eps
        n_active = int(active.sum().item())
        if n_active == 0:
            zero_out = torch.zeros(z.shape[:-1], dtype=torch.float64, device=z.device)
            u_raw = zero_out
            max_z = zero_out
            best_idx = torch.zeros(z.shape[:-1], dtype=torch.long, device=z.device)
        else:
            # Mask dead/inactive features to -inf before logsumexp and max so dead z=0
            # never biases logsumexp upward or hijacks best_concept_idx when active z < 0.
            z_masked = z.masked_fill(~active, float("-inf"))
            u_raw = (torch.logsumexp(self.tau * z_masked, dim=-1) - math.log(float(n_active))) / self.tau
            max_z, best_idx = z_masked.max(dim=-1)
        out: dict[str, torch.Tensor] = {
            "z_scores": z.float(),
            "u_broad": u_raw.float(),
            "margin": max_z.float(),
            "max_pos": max_z.float(),
            "best_concept_idx": best_idx,
        }
        if z.ndim == 3:
            eot = compute_u_eot_sd(u_raw, kappa_amb=kappa_amb, r_nat=r_nat)
            m_eot = compute_u_eot_sd(max_z, kappa_amb=kappa_amb, r_nat=r_nat)
            out["u_eot_sd"] = eot["u_eot"].float()
            out["u_mean"] = eot["u_mean"].float()
            out["u_sd_pop"] = eot["u_sd_pop"].float()
            out["margin_eot"] = m_eot["u_eot"].float()
            if n_active > 0:
                out["best_concept_idx_eot"] = z.mean(dim=1).masked_fill(~active, float("-inf")).argmax(dim=-1)
            else:
                out["best_concept_idx_eot"] = torch.zeros((z.shape[0],), dtype=torch.long, device=z.device)
        elif r_nat is not None:
            rn = r_nat.to(device=u_raw.device, dtype=torch.float32).reshape_as(out["u_broad"])
            out["u_broad"] = out["u_broad"] + rn
            out["margin"] = out["margin"] + rn
        return out

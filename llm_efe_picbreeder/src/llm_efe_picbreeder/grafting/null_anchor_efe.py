"""Closed-Loop Grafting EFE: Augmented Null-Anchor Sphere BALD & ``ddof=0`` Split-Prompt EoT.

Implements Theorem 3 from ``00_MASTER_PLAN.md`` §2.3 and ``03_math_grafting_theory.md`` §3:
  1. Frozen deeper-layer whitening ``P_white^(l')`` (``d' = 64``) + strictly frozen
     orthogonal group-concatenation matrix ``P_sig in R^{d' x (K+1)d'}`` (curing
     multi-skill opposite-shift cancellation Trap T6!).
  2. **Augmented Null-Anchor Sphere Map**:
         Delta bar_z_tail^(v)(g) = (delta_v(g), delta_0) / sqrt(||delta_v(g)||_2^2 + delta_0^2) in S^{d'}
     with null anchor ``e_null = (0, ..., 0, 1)`` pre-seeded ``n_null`` times into
     ``Lambda_0 = lambda I_p + (n_null / sigma_0^2) psi(e_null) psi(e_null)^T``
     (curing dead-graft normalization noise singularity Trap T5 while preserving exact
     ``float64`` Loewner contraction ``Sigma_{t+1} <= Sigma_t``!).
  3. **Behavioral Pragmatic Value ``u_graft`` (Eq. M5 / 3.1–3.4)**:
         u_graft = L_on - lambda_KL * C_KL - P_nat - lambda_conn * |E_en|
     with bounded per-prompt lift ``tanh(Delta ell / s_ell)`` (Trap T6), sign-consistent
     non-negative fluency/entropy floor ``P_nat = -R_nat >= 0`` (Trap T7), and
     Clune-Mouret-Lipson connection cost.
  4. **Mandatory ``ddof=0`` (``correction=0``) Split-Prompt Discrete EoT ``u_EoT^sd`` (Eq. M7)**:
         u_EoT^sd(g) = mean_v[u_v] - kappa_amb * SD_pop_v[u_v],  kappa_amb = (V - 1)^{-1/2}
     guaranteeing exact ``0`` 1-split memorization gain for all ``V >= 2`` and exact
     ``min(u_1, u_2)`` identity at ``V = 2``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.observer.base import ObserverScores
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.semantic_efe import zscore_1d

from llm_efe_picbreeder.observer.rff_blr_batch import BatchSelectionResult
from llm_efe_picbreeder.teacher.discrete_eot import (
    compute_aleatoric_variance,
    compute_ngram_repetition,
    compute_rkhs_eot_variance,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# 1. Behavioral Pragmatic Utility & Mandatory ddof=0 Split-Prompt EoT
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraftPragmaticConfig:
    """Hyperparameters for Theorem 3 behavioral pragmatic value ``u_graft`` (Eq. M5)."""

    s_lift: float = 2.0
    min_floor_weight: float = 0.18
    lambda_kl: float = 2.0
    lambda_conn: float = 0.0015
    # Two-sided bandpass fluency + next-token entropy floor P_nat >= 0 (Eq. 3.4)
    nu_lo: float = 1.0
    nu_hi: float = 6.5
    eta_hi: float = 0.25
    eta_lo: float = 0.35
    h_min: float = 0.50
    eta_ent: float = 0.50
    r_0: float = 0.15
    eta_rep: float = 1.50


def compute_bounded_on_trigger_lift(
    per_skill_prompt_shifts: Sequence[torch.Tensor] | torch.Tensor,
    *,
    s_lift: float = 2.0,
    min_floor_weight: float = 0.18,
    active_skills: Sequence[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute bounded per-prompt lift ``tanh(Delta_ell / s_ell)`` & floor-protected ``L_on`` (Eq. 3.2).

    Accepts either:
      - a tensor ``(B, K, N_prompts)`` or ``(B, K)`` of raw log-prob shifts ``Delta ell``; OR
      - a sequence of ``K`` tensors each of shape ``(B, N_k)`` (variable prompts per skill).

    Returns ``(l_on [B], per_skill_r [B, K_act])``.
    """
    scale = max(1e-6, float(s_lift))
    if isinstance(per_skill_prompt_shifts, torch.Tensor):
        t = per_skill_prompt_shifts.float()
        if t.ndim == 2:
            r_bar = torch.tanh(t / scale)  # (B, K)
        elif t.ndim == 3:
            r_bar = torch.tanh(t / scale).mean(dim=-1)  # (B, K)
        else:
            raise ValueError(f"Expected 2D or 3D shifts tensor, got shape {tuple(t.shape)}.")
    else:
        cols = [torch.tanh(x.float() / scale).mean(dim=-1) for x in per_skill_prompt_shifts]
        r_bar = torch.stack(cols, dim=-1)  # (B, K)

    if active_skills is not None:
        idx = torch.tensor(list(active_skills), dtype=torch.long, device=r_bar.device)
        r_act = r_bar.index_select(-1, idx)
    else:
        r_act = r_bar

    w_min = float(min_floor_weight)
    mean_r = r_act.mean(dim=-1)
    min_r = r_act.min(dim=-1).values
    l_on = (1.0 - w_min) * mean_r + w_min * min_r
    return l_on, r_act


def compute_graft_p_nat(
    *,
    nll_graft: torch.Tensor | None = None,
    next_token_entropy: torch.Tensor | None = None,
    rep_rate: torch.Tensor | None = None,
    generated_texts: Sequence[str] | None = None,
    config: GraftPragmaticConfig | None = None,
) -> torch.Tensor:
    """Compute sign-consistent non-negative fluency & entropy penalty ``P_nat = -R_nat >= 0`` (Eq. 3.4).

    Identically ``0.0`` on healthy in-band fluent distributions, strictly positive on
    high-NLL gibberish, low-NLL repetition loops, entropy collapse (``H < H_min``),
    or n-gram repetition violations.
    """
    cfg = config or GraftPragmaticConfig()
    b_size: int | None = None
    device = torch.device("cpu")
    for t in (nll_graft, next_token_entropy, rep_rate):
        if t is not None:
            b_size = int(t.shape[0])
            device = t.device
            break
    if b_size is None:
        if generated_texts is None:
            raise ValueError("Provide at least one of nll_graft, next_token_entropy, rep_rate, or generated_texts.")
        b_size = len(generated_texts)

    p_nat = torch.zeros((b_size,), dtype=torch.float32, device=device)

    if nll_graft is not None:
        nll = nll_graft.to(device=device, dtype=torch.float32).reshape(b_size)
        p_nat = (
            p_nat
            + float(cfg.eta_hi) * F.relu(nll - float(cfg.nu_hi))
            + float(cfg.eta_lo) * F.relu(float(cfg.nu_lo) - nll)
        )

    if next_token_entropy is not None:
        ent = next_token_entropy.to(device=device, dtype=torch.float32).reshape(b_size)
        p_nat = p_nat + float(cfg.eta_ent) * F.relu(float(cfg.h_min) - ent)

    if rep_rate is not None:
        rep_t = rep_rate.to(device=device, dtype=torch.float32).reshape(b_size)
        p_nat = p_nat + float(cfg.eta_rep) * F.relu(rep_t - float(cfg.r_0))
    elif generated_texts is not None:
        reps = [compute_ngram_repetition(str(s), ns=(2, 3)) for s in generated_texts]
        rep_t = torch.tensor(reps, dtype=torch.float32, device=device)
        p_nat = p_nat + float(cfg.eta_rep) * F.relu(rep_t - float(cfg.r_0))

    return p_nat.clamp_min(0.0)


def compute_graft_pragmatic_utility(
    l_on: torch.Tensor,
    c_kl_off: torch.Tensor,
    p_nat: torch.Tensor,
    num_enabled_conns: torch.Tensor | Sequence[int] | float,
    *,
    config: GraftPragmaticConfig | None = None,
    lambda_kl: float | None = None,
    lambda_conn: float | None = None,
) -> torch.Tensor:
    """Compute exact behavioral pragmatic utility ``u_graft`` (Eq. M5 / 3.1)."""
    cfg = config or GraftPragmaticConfig()
    lam_kl = float(cfg.lambda_kl if lambda_kl is None else lambda_kl)
    lam_conn = float(cfg.lambda_conn if lambda_conn is None else lambda_conn)

    l_t = l_on.float()
    kl_t = c_kl_off.to(device=l_t.device, dtype=torch.float32).clamp_min(0.0)
    pn_t = p_nat.to(device=l_t.device, dtype=torch.float32).clamp_min(0.0)
    conn_t = torch.as_tensor(num_enabled_conns, device=l_t.device, dtype=torch.float32)
    return l_t - lam_kl * kl_t - pn_t - lam_conn * conn_t


def compute_split_prompt_eot(
    u_splits: torch.Tensor,
    *,
    kappa_amb: float | None = None,
) -> dict[str, torch.Tensor]:
    """Mandatory ``ddof=0`` (``correction=0``) Split-Prompt Discrete EoT ``u_EoT^sd`` (Eq. M7 / 3.9).

    Directly delegates to ``compute_u_eot_sd`` enforcing ``torch.std(..., correction=0)``:
      - At ``V = 2`` (default ``kappa_amb = 1.0``), ``u_EoT^sd == min(u_1, u_2)`` identically;
      - For any ``V >= 2``, a 1-split memorization spike yields exact ``0.0`` gain.
    """
    return compute_u_eot_sd(u_splits, kappa_amb=kappa_amb, r_nat=None)


# ---------------------------------------------------------------------------
# 2. Augmented Null-Anchor Sphere RFF-BLR Observer (Theorem 3)
# ---------------------------------------------------------------------------


class NullAnchorGraftObserver:
    """Exact ``float64`` Augmented Null-Anchor Sphere Multi-Scale RFF-BLR Observer.

    Cures Trap T5 (dead-graft normalization noise singularity) via:
      - Lifting per-group projected deeper-layer shifts ``delta_v in R^{d'}`` to
            Delta bar_z_tail^(v) = (delta_v, delta_0) / sqrt(||delta_v||_2^2 + delta_0^2) in S^{d'}
      - Pre-seeding ``Lambda_0 = lambda I_p + (n_null / sigma_0^2) psi(e_null) psi(e_null)^T``
        on ``e_null = (0, ..., 0, 1)``, crushing dead/tiny-noise BALD while preserving exact
        ``float64`` Loewner contraction ``Sigma_{t+1} <= Sigma_t`` across all Woodbury updates!
    """

    def __init__(
        self,
        whitening_deeper: FrozenWhiteningProjection | None = None,
        *,
        d_prime: int | None = None,
        num_groups: int = 9,  # K=8 skills + 1 off-topic group
        delta_0: float = 0.25,
        n_null: int = 64,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 1.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        if whitening_deeper is not None:
            if not whitening_deeper.is_frozen:
                raise RuntimeError(
                    "NullAnchorGraftObserver requires a strictly frozen deeper-layer FrozenWhiteningProjection."
                )
            resolved_d = int(whitening_deeper.d_out)
        elif d_prime is not None:
            resolved_d = int(d_prime)
        else:
            raise ValueError("Provide either `whitening_deeper` or explicit `d_prime`.")

        if delta_0 <= 0.0:
            raise ValueError(f"delta_0 must be > 0, got {delta_0}.")
        if n_null < 0:
            raise ValueError(f"n_null must be >= 0, got {n_null}.")
        if num_groups < 1:
            raise ValueError(f"num_groups must be >= 1, got {num_groups}.")

        self.whitening_deeper = whitening_deeper
        self.d_prime = resolved_d
        self.num_groups = int(num_groups)
        self.delta_0 = float(delta_0)
        self.n_null = int(n_null)
        self.device = torch.device(device)
        self.seed = int(seed)

        # Strictly frozen orthogonal group-concatenation matrix P_sig in R^{d' x (num_groups * d')}
        # with exact orthonormal rows (||P_sig||_2 == 1.0, zero multi-skill cancellation!)
        total_in = self.num_groups * self.d_prime
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 104729)
        raw = torch.randn((total_in, self.d_prime), generator=gen, dtype=torch.float64)
        q_mat, _ = torch.linalg.qr(raw, mode="reduced")  # (total_in, d') orthonormal columns
        self.p_sig = q_mat.T.contiguous().to(self.device)  # (d', total_in), P_sig @ P_sig.T == I_{d'}

        # Exact float64 Multi-Scale RFF-BLR on augmented sphere S^{d'} subset R^{d' + 1}
        self.rff = RffBlrObserver(
            embed_dim=self.d_prime + 1,
            num_features=int(num_features),
            lengthscales=tuple(float(x) for x in lengthscales),
            prior_precision=float(prior_precision),
            sigma0_sq=float(sigma0_sq),
            alpha_jit=float(alpha_jit),
            cholesky_refresh_interval=int(cholesky_refresh_interval),
            seed=self.seed,
            device=self.device,
        )

        # Null anchor e_null = (0, ..., 0, 1) in S^{d'}
        e_null = torch.zeros((1, self.d_prime + 1), dtype=torch.float64, device=self.device)
        e_null[0, -1] = 1.0
        self.e_null = e_null

        # Exact Theorem 3 Eq. (M8) null-anchor precision pre-seeding:
        #   Lambda_0 = lambda I_p + (n_null / sigma_0^2) psi(e_null) psi(e_null)^T
        if self.n_null > 0:
            with torch.no_grad():
                psi_null = self.rff.features(self.e_null)  # (1, p) float64
                weight = float(self.n_null) / float(self.rff.sigma0_sq)
                self.rff.precision = self.rff.precision + weight * (psi_null.T @ psi_null)
                self.rff.precision = 0.5 * (self.rff.precision + self.rff.precision.T)
                self.rff.refresh_covariance()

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
    def compute_whitened_deeper_shift(
        self,
        h_deeper_graft: torch.Tensor,
        h_deeper_base: torch.Tensor,
    ) -> torch.Tensor:
        """Apply strictly frozen linear ``W_white^(l') (h'^(l') - h_base^(l'))`` in ``float64`` (Eq. 3.5)."""
        if self.whitening_deeper is None:
            raise RuntimeError("compute_whitened_deeper_shift requires `whitening_deeper` to be set.")
        diff = (h_deeper_graft.detach().to(torch.float64) - h_deeper_base.detach().to(torch.float64)).to(
            self.device
        )
        w = self.whitening_deeper.W_white.to(device=self.device, dtype=torch.float64)
        return torch.matmul(diff, w.T)  # (..., d')

    @torch.no_grad()
    def aggregate_group_shifts(
        self,
        group_means: Sequence[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        """Project concatenated per-group shifts ``[bar_delta_1; ...; bar_delta_{K+1}]`` via ``P_sig`` (Eq. 3.5).

        Accepts either:
          - a sequence of ``num_groups`` tensors each of shape ``(..., d')``; OR
          - a tensor of shape ``(..., num_groups, d')``.
        Returns ``delta_v`` of shape ``(..., d')`` in ``float64``.
        """
        if isinstance(group_means, torch.Tensor):
            t = group_means.detach().to(device=self.device, dtype=torch.float64)
            if t.shape[-2:] != (self.num_groups, self.d_prime):
                raise ValueError(
                    f"Expected trailing dims ({self.num_groups}, {self.d_prime}), got {tuple(t.shape)}."
                )
            concat = t.reshape(*t.shape[:-2], self.num_groups * self.d_prime)
        else:
            if len(group_means) != self.num_groups:
                raise ValueError(f"Expected {self.num_groups} group tensors, got {len(group_means)}.")
            concat = torch.cat(
                [g.detach().to(device=self.device, dtype=torch.float64) for g in group_means],
                dim=-1,
            )
        return torch.matmul(concat, self.p_sig.T)

    @torch.no_grad()
    def lift_to_null_anchor_sphere(self, delta_v: torch.Tensor) -> torch.Tensor:
        """Map ``delta_v in R^{..., d'}`` onto augmented unit sphere ``S^{d'} subset R^{d'+1}`` (Eq. M6 / 3.6)."""
        d = delta_v.detach().to(device=self.device, dtype=torch.float64)
        if int(d.shape[-1]) != self.d_prime:
            raise ValueError(f"Expected last dim {self.d_prime}, got shape {tuple(d.shape)}.")
        anchor = torch.full((*d.shape[:-1], 1), self.delta_0, dtype=torch.float64, device=self.device)
        aug = torch.cat([d, anchor], dim=-1)  # (..., d' + 1)
        denom = torch.sqrt((d * d).sum(dim=-1, keepdim=True) + self.delta_0 * self.delta_0)
        return aug / denom

    @torch.no_grad()
    def rff_features(self, z_aug: torch.Tensor) -> torch.Tensor:
        """Compute multi-scale RFF features ``psi(Delta bar_z_tail)`` in ``float64``."""
        z = z_aug.detach().to(device=self.device, dtype=torch.float64)
        if z.ndim == 3:
            b, v, dim = z.shape
            return self.rff.features(z.reshape(b * v, dim)).reshape(b, v, self.rff.num_features)
        return self.rff.features(z)

    @torch.no_grad()
    def compute_psi_and_aleatoric(
        self,
        delta_or_aug: torch.Tensor,
        *,
        already_lifted: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(z_aug_mean [B, d'+1], psi_mean [B, p], alea [B])`` in ``float64``.

        Supports both single-split ``(B, d')`` and multi-split ``(B, V, d')`` inputs.
        """
        z_aug = (
            delta_or_aug.detach().to(device=self.device, dtype=torch.float64)
            if already_lifted
            else self.lift_to_null_anchor_sphere(delta_or_aug)
        )
        if z_aug.ndim == 3:
            psi_views = self.rff_features(z_aug)  # (B, V, p)
            psi_mean = psi_views.mean(dim=1)  # (B, p)
            z_mean = F.normalize(z_aug.mean(dim=1), p=2, dim=-1, eps=1e-12)
            alea = compute_aleatoric_variance(
                psi_views,
                sigma0_sq=self.rff.sigma0_sq,
                alpha_jit=self.rff.alpha_jit,
            )
            return z_mean, psi_mean, alea.clamp_min(1e-8)

        if z_aug.ndim != 2:
            raise ValueError(f"Expected 2D or 3D input, got shape {tuple(z_aug.shape)}.")
        psi = self.rff_features(z_aug)
        alea = torch.full(
            (int(z_aug.shape[0]),), self.rff.sigma0_sq, dtype=torch.float64, device=self.device
        )
        return z_aug, psi, alea

    @torch.no_grad()
    def score(
        self,
        delta_or_aug: torch.Tensor,
        *,
        already_lifted: bool = False,
    ) -> ObserverScores:
        """Compute exact closed-form Null-Anchor conditional BALD ``I_t(g; theta)`` in ``float64``."""
        _, psi, alea = self.compute_psi_and_aleatoric(delta_or_aug, already_lifted=already_lifted)
        epi = ((psi @ self.rff.covariance) * psi).sum(dim=-1).clamp_min(0.0)
        bald = 0.5 * torch.log1p(epi / alea)
        return ObserverScores(score=bald, epistemic=epi, aleatoric=alea)

    @torch.no_grad()
    def update(
        self,
        delta_or_aug: torch.Tensor,
        *,
        selected_indices: Sequence[int] | torch.Tensor | None = None,
        already_lifted: bool = False,
    ) -> dict[str, float]:
        """Commit exact ``float64`` Loewner-monotone rank-``M`` Woodbury update (Eq. M8 / 3.8)."""
        raw_finite = torch.isfinite(delta_or_aug).reshape(int(delta_or_aug.shape[0]), -1).all(dim=-1)
        _, psi, alea = self.compute_psi_and_aleatoric(delta_or_aug, already_lifted=already_lifted)
        valid_mask = (
            raw_finite.to(device=self.device)
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
        )

        if selected_indices is not None:
            idx = (
                selected_indices.to(device=self.device, dtype=torch.long)
                if isinstance(selected_indices, torch.Tensor)
                else torch.tensor(list(selected_indices), dtype=torch.long, device=self.device)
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
                "rff_trace_cov": float(torch.trace(self.rff.covariance).item()),
                "rff_num_updates": float(self.rff.num_updates),
                "rff_num_observations": float(self.rff.num_observations),
            }

        weighted_psi = psi / alea.unsqueeze(-1)
        self.rff.precision = self.rff.precision + psi.T @ weighted_psi
        self.rff.precision = 0.5 * (self.rff.precision + self.rff.precision.T)

        a_mat = self.rff.covariance @ psi.T
        cap = torch.diag(alea) + psi @ a_mat
        cap = 0.5 * (cap + cap.T)
        cap_chol, cap_info = torch.linalg.cholesky_ex(cap)
        refreshed = False
        if int(cap_info.item()) == 0:
            sol = torch.cholesky_solve(a_mat.T, cap_chol)
            cov_next = self.rff.covariance - a_mat @ sol
            cov_next = 0.5 * (cov_next + cov_next.T)
            if bool(torch.isfinite(cov_next).all().item()):
                self.rff.covariance = cov_next
            else:
                self.rff.refresh_covariance()
                refreshed = True
        else:
            self.rff.refresh_covariance()
            refreshed = True

        self.rff.num_updates += 1
        self.rff.num_observations += int(psi.shape[0])
        if (
            not refreshed
            and self.rff.cholesky_refresh_interval > 0
            and self.rff.num_updates % self.rff.cholesky_refresh_interval == 0
        ):
            self.rff.refresh_covariance()

        return {
            "rff_trace_cov": float(torch.trace(self.rff.covariance).item()),
            "rff_num_updates": float(self.rff.num_updates),
            "rff_num_observations": float(self.rff.num_observations),
        }

    @torch.no_grad()
    def select_batch_parents(
        self,
        delta_or_aug: torch.Tensor,
        m_parents: int,
        *,
        pragmatic_scores: torch.Tensor | None = None,
        lambda_epi: float = 1.0,
        lambda_prag: float = 1.0,
        beta: float = 2.0,
        stochastic: bool = False,
        seed: int | None = None,
        already_lifted: bool = False,
    ) -> BatchSelectionResult:
        """Sequential rank-1 Woodbury BatchBALD/DPP parent selection with EFE scoring (Eq. M8 / 3.10)."""
        t0 = time.perf_counter()
        raw_finite = torch.isfinite(delta_or_aug).reshape(int(delta_or_aug.shape[0]), -1).all(dim=-1)
        z_mean, psi, alea = self.compute_psi_and_aleatoric(delta_or_aug, already_lifted=already_lifted)
        n_cand = int(psi.shape[0])
        k_pick = min(int(m_parents), n_cand)
        if k_pick <= 0:
            return BatchSelectionResult([], [], 0.0, 0.0, 0.0)

        prag_t = (
            pragmatic_scores.to(device=self.device, dtype=torch.float64).reshape(n_cand)
            if pragmatic_scores is not None
            else None
        )
        valid_cand = (
            raw_finite.to(device=self.device)
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
        )
        if prag_t is not None:
            valid_cand = valid_cand & torch.isfinite(prag_t)

        # Replace non-finite rows before Gram construction so NaN never contaminates valid rows!
        psi_safe = torch.where(valid_cand.unsqueeze(-1), psi, torch.zeros_like(psi))
        alea_safe = torch.where(valid_cand, alea, torch.ones_like(alea))
        prag_safe = (
            torch.where(valid_cand, prag_t, torch.zeros_like(prag_t))
            if prag_t is not None
            else None
        )

        gen: torch.Generator | None = None
        if stochastic:
            gen = torch.Generator(device=self.device)
            if seed is not None:
                gen.manual_seed(int(seed))

        gram = (psi_safe @ self.rff.covariance) @ psi_safe.T
        gram = 0.5 * (gram + gram.T)
        available = valid_cand.clone()
        n_valid = int(valid_cand.sum().item())
        k_eff = min(k_pick, n_valid)
        if k_eff <= 0:
            return BatchSelectionResult([], [], 0.0, 0.0, (time.perf_counter() - t0) * 1000.0)

        selected: list[int] = []
        step_gains: list[float] = []

        for _ in range(k_eff):
            epi_all = gram.diagonal().clamp_min(0.0)
            bald_all = 0.5 * torch.log1p(epi_all / alea_safe)

            rem_idx = torch.nonzero(available, as_tuple=False).reshape(-1)
            bald_rem = bald_all.index_select(0, rem_idx)
            if prag_safe is None:
                score_rem = bald_rem
            else:
                prag_rem = prag_safe.index_select(0, rem_idx)
                score_rem = (
                    float(lambda_epi) * zscore_1d(bald_rem).double()
                    + float(lambda_prag) * zscore_1d(prag_rem).double()
                )

            if stochastic and int(rem_idx.numel()) > 1:
                logits = float(beta) * (
                    zscore_1d(score_rem).double() if prag_safe is None else score_rem
                )
                u = torch.rand(
                    logits.shape, generator=gen, device=self.device, dtype=torch.float64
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
            if denom > 1e-12:
                gram.addr_(col, col, alpha=-1.0 / denom)

        sel_t = torch.tensor(selected, dtype=torch.long, device=self.device)
        joint_mi = float(sum(step_gains))
        z_sel = F.normalize(z_mean.index_select(0, sel_t), p=2, dim=-1, eps=1e-12)
        if k_eff >= 2:
            sim = z_sel @ z_sel.T
            off = ~torch.eye(k_eff, dtype=torch.bool, device=self.device)
            mean_cos = float(sim[off].mean().item())
        else:
            mean_cos = 0.0

        return BatchSelectionResult(
            selected_indices=selected,
            step_bald_gains=step_gains,
            joint_batch_mi=joint_mi,
            mean_pairwise_cos=mean_cos,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


__all__ = [
    "GraftPragmaticConfig",
    "NullAnchorGraftObserver",
    "compute_bounded_on_trigger_lift",
    "compute_graft_p_nat",
    "compute_graft_pragmatic_utility",
    "compute_split_prompt_eot",
]

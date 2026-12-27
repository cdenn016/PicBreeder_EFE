"""Frozen-Whitened Multi-Scale RFF-BLR Observer with Sequential Woodbury BatchBALD/DPP.

Reuses ``efe_picbreeder.observer.rff_blr.RffBlrObserver`` directly for exact
``float64`` Loewner-monotone precision/covariance updates and periodic Cholesky
refresh, paired with:
1. Strictly frozen ``FrozenWhiteningProjection`` (calibrated to empirical
   25th / 50th / 75th chordal distance quantiles on ``S^{d'-1}``, Eq. M1–M2);
2. Exact joint BatchBALD log-determinant evaluation
   ``I_t(O_S; theta) = 0.5 * log det(I_M + R_S^{-1/2} Psi_S Sigma_t Psi_S^T R_S^{-1/2})``;
3. Sequential rank-1 Woodbury BatchBALD / L-ensemble DPP parent selection
   (Eq. M8, ``< 1 ms/gen`` on CPU), supporting both deterministic greedy
   BatchBALD and Boltzmann/Gumbel-1 stochastic parent draws (``beta = 2.0``).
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

from llm_efe_picbreeder.teacher.discrete_eot import compute_aleatoric_variance
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


def compute_raw_finite_mask(
    raw_or_whitened: torch.Tensor,
    *,
    jitter_var: torch.Tensor | None = None,
    layer_var: torch.Tensor | None = None,
    r_nat: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute per-row finite mask BEFORE any nan_to_num sanitization (E1)."""
    b_size = int(raw_or_whitened.shape[0])
    mask = torch.isfinite(raw_or_whitened).reshape(b_size, -1).all(dim=-1)
    if device is not None:
        mask = mask.to(device=device)
    if jitter_var is not None:
        mask = mask & torch.isfinite(jitter_var.to(device=mask.device)).reshape(b_size)
    if layer_var is not None:
        mask = mask & torch.isfinite(layer_var.to(device=mask.device)).reshape(b_size)
    if r_nat is not None:
        mask = mask & torch.isfinite(r_nat.to(device=mask.device)).reshape(b_size)
    return mask


@dataclass
class BatchSelectionResult:
    """Output of sequential rank-1 Woodbury BatchBALD/DPP parent selection."""

    selected_indices: list[int]
    step_bald_gains: list[float]
    joint_batch_mi: float
    mean_pairwise_cos: float
    elapsed_ms: float


def _same_argument(a: object, b: object) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
            and a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
        )
    return a == b


class WhitenedBatchRffBlrObserver:
    """Exact float64 Multi-Scale RFF-BLR + sequential rank-1 Woodbury BatchBALD/DPP."""

    def __init__(
        self,
        whitening: FrozenWhiteningProjection,
        *,
        num_features: int = 1024,
        lengthscales: Sequence[float] | None = None,
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 1.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        if not whitening.is_frozen:
            raise RuntimeError(
                "WhitenedBatchRffBlrObserver requires a strictly frozen FrozenWhiteningProjection "
                "(Theorem 3A: online whitening breaks Loewner monotonicity)."
            )
        self.whitening = whitening
        self.device = torch.device(device)
        resolved_ls = (
            tuple(float(x) for x in lengthscales)
            if lengthscales is not None
            else whitening.chordal_quantiles
        )
        self.rff = RffBlrObserver(
            embed_dim=whitening.d_out,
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
        """Map raw LLM residuals ``[..., d_model]`` through frozen ``P_white`` into ``S^{d'-1}``."""
        return self.whitening.transform(raw_residuals, dtype=torch.float64).to(self.device)

    @torch.no_grad()
    def rff_features(self, z_white: torch.Tensor) -> torch.Tensor:
        """Compute multi-scale RFF features ``psi(z)`` in float64."""
        if z_white.ndim == 3:
            b, v, d = z_white.shape
            flat = self.rff.features(z_white.reshape(b * v, d))
            return flat.reshape(b, v, self.rff.num_features)
        return self.rff.features(z_white)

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
        """Return ``(z_mean [B, d'], psi_mean [B, p], alea [B])`` in float64.

        Supports both single-view ``(B, D)`` and multi-view ``(B, V, D)`` inputs!
        For multi-view inputs, computes RKHS EoT aleatoric variance directly from
        ``psi(T_v(o))`` (Eq. M7 / Proposition 4).

        The last result is kept and returned for equal arguments, so that ``select_batch_parents`` and ``update`` on the
        same candidates whiten and project them once. The projection and the features are frozen.
        """
        key = (raw_or_whitened, already_whitened, jitter_var, layer_var, float(alpha_layer), r_nat, float(alpha_nat))
        cached = getattr(self, "_psi_cache", None)
        if cached is not None and all(_same_argument(a, b) for a, b in zip(cached[0], key)):
            return tuple(t.clone() for t in cached[1])
        out = self._compute_psi_and_aleatoric(*key)
        self._psi_cache = (
            tuple(a.detach().clone() if isinstance(a, torch.Tensor) else a for a in key),
            tuple(t.detach().clone() for t in out),
        )
        return out

    def _compute_psi_and_aleatoric(
        self,
        raw_or_whitened: torch.Tensor,
        already_whitened: bool,
        jitter_var: torch.Tensor | None,
        layer_var: torch.Tensor | None,
        alpha_layer: float,
        r_nat: torch.Tensor | None,
        alpha_nat: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = raw_or_whitened.to(self.device, dtype=torch.float64) if already_whitened else self.project(raw_or_whitened)
        if z.ndim == 3:
            psi_views = self.rff_features(z)  # (B, V, p)
            psi_mean = psi_views.mean(dim=1)  # (B, p)
            z_mean = F.normalize(z.mean(dim=1), p=2, dim=-1, eps=1e-12)
            alea = compute_aleatoric_variance(
                psi_views,
                sigma0_sq=self.rff.sigma0_sq,
                alpha_jit=self.rff.alpha_jit,
                layer_var=layer_var,
                alpha_layer=alpha_layer,
                r_nat=r_nat,
                alpha_nat=alpha_nat,
            )
            if jitter_var is not None and self.rff.alpha_jit > 0.0:
                alea = alea + self.rff.alpha_jit * jitter_var.to(
                    device=alea.device, dtype=torch.float64
                ).clamp_min(0.0)
            return z_mean, psi_mean, alea.clamp_min(1e-8)

        if z.ndim != 2:
            raise ValueError(f"Expected 2D or 3D embeddings, got shape {tuple(z.shape)}.")
        psi = self.rff_features(z)
        b_size = int(z.shape[0])
        alea = torch.full((b_size,), self.rff.sigma0_sq, dtype=torch.float64, device=self.device)
        if jitter_var is not None and self.rff.alpha_jit > 0.0:
            alea = alea + self.rff.alpha_jit * jitter_var.to(
                device=self.device, dtype=torch.float64
            ).clamp_min(0.0)
        if layer_var is not None and alpha_layer > 0.0:
            alea = alea + float(alpha_layer) * layer_var.to(
                device=self.device, dtype=torch.float64
            ).clamp_min(0.0)
        if r_nat is not None and alpha_nat > 0.0:
            alea = alea + float(alpha_nat) * (-r_nat.to(device=self.device, dtype=torch.float64)).clamp_min(0.0)
        return z, psi, alea.clamp_min(1e-8)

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
    ) -> ObserverScores:
        """Compute exact closed-form conditional BALD ``I_t(o; theta)`` in float64."""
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
    def joint_batch_bald(
        self,
        psi_subset: torch.Tensor,
        alea_subset: torch.Tensor,
    ) -> float:
        """Exact joint BatchBALD mutual information ``0.5 * log det(I_M + R^{-1/2} Psi Sigma Psi^T R^{-1/2})``."""
        m = int(psi_subset.shape[0])
        if m == 0:
            return 0.0
        psi = psi_subset.to(device=self.device, dtype=torch.float64)
        inv_sqrt_r = torch.rsqrt(alea_subset.to(device=self.device, dtype=torch.float64).clamp_min(1e-8))
        scaled_psi = psi * inv_sqrt_r.unsqueeze(-1)  # (M, p)
        gram = scaled_psi @ self.rff.covariance @ scaled_psi.T  # (M, M)
        mat = torch.eye(m, dtype=torch.float64, device=self.device) + 0.5 * (gram + gram.T)
        sign, logdet = torch.linalg.slogdet(mat)
        if float(sign.item()) <= 0.0:
            eigvals = torch.linalg.eigvalsh(mat).clamp_min(1e-12)
            return float(0.5 * torch.log(eigvals).sum().item())
        return float(0.5 * logdet.item())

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
    ) -> BatchSelectionResult:
        """Select ``m_parents`` distinct parents via sequential rank-1 Woodbury BatchBALD/DPP (Eq. M8).

        Does NOT mutate ``self.rff.covariance`` or ``self.rff.precision``; callers commit
        the chosen winners afterwards via ``update(...)``.
        """
        t0 = time.perf_counter()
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
        n_cand = int(psi.shape[0])
        k_pick = min(int(m_parents), n_cand)
        if k_pick <= 0:
            return BatchSelectionResult([], [], 0.0, 0.0, 0.0)

        prag_t: torch.Tensor | None = None
        if pragmatic_scores is not None:
            prag_t = pragmatic_scores.to(device=self.device, dtype=torch.float64).reshape(n_cand)

        gen: torch.Generator | None = None
        if stochastic and seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))

        # Exact algebraic equivalent of sequential p x p rank-1 Woodbury downdates
        # in the B x B posterior kernel Gram G^(m) = Psi Sigma^(m) Psi^T:
        #   Sigma^(m+1) = Sigma^(m) - (v v^T)/(r + psi_p^T v)
        #   => G^(m+1)  = G^(m)     - (g_p g_p^T)/(r + G^(m)_{p,p}),  g_p = G^(m)_{:, p}
        # In-place BLAS rank-1 addr_ update -> zero allocations inside the M-step loop!
        finite_mask = (
            raw_finite
            & torch.isfinite(psi).all(dim=-1)
            & torch.isfinite(alea)
            & (alea > 0.0)
        )
        if prag_t is not None:
            finite_mask = finite_mask & torch.isfinite(prag_t)

        psi_safe = torch.where(torch.isfinite(psi), psi, torch.zeros_like(psi))
        alea_safe = torch.where(torch.isfinite(alea) & (alea > 0.0), alea, torch.ones_like(alea))

        def _zscore_f64(v: torch.Tensor) -> torch.Tensor:
            f_m = torch.isfinite(v)
            if not bool(f_m.any().item()):
                return torch.zeros_like(v)
            fv = v[f_m]
            sd = fv.std(unbiased=False)
            if float(sd.item()) <= 1e-12:
                out = torch.zeros_like(v)
            else:
                out = (v - fv.mean()) / sd
            return torch.where(f_m, out, torch.full_like(out, float("-inf")))

        gram = (psi_safe @ self.rff.covariance) @ psi_safe.T  # (B, B)
        gram = 0.5 * (gram + gram.T)
        available = finite_mask.clone()
        selected: list[int] = []
        step_gains: list[float] = []
        neg_inf = float("-inf")

        for _ in range(k_pick):
            if not bool(available.any().item()):
                already = torch.zeros(n_cand, dtype=torch.bool, device=self.device)
                if selected:
                    already[torch.tensor(selected, dtype=torch.long, device=self.device)] = True
                rem_fb = torch.nonzero(~already, as_tuple=False).reshape(-1)
                if int(rem_fb.numel()) == 0:
                    break
                pick = int(rem_fb[0].item())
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
                        float(lambda_epi) * _zscore_f64(bald_rem)
                        + float(lambda_prag) * _zscore_f64(prag_rem)
                    )
                if stochastic and int(rem_idx.numel()) > 1:
                    logits = float(beta) * (
                        _zscore_f64(score_rem) if prag_t is None else score_rem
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

            # Exact in-place rank-1 Woodbury / Schur downdate on G^(m)
            col = gram[:, pick].clone()  # (B,)
            denom = float(alea_safe[pick].item()) + float(col[pick].item())
            if denom > 1e-12 and math.isfinite(denom):
                gram.addr_(col, col, alpha=-1.0 / denom)

        sel_t = torch.tensor(selected, dtype=torch.long, device=self.device)
        # Exact chain-rule identity: sum_{m} I(y_m; theta | y_{<m}) == 0.5 log det(I_M + R^{-1/2} G_S R^{-1/2})
        # Avoids a redundant second O(B * p^2) matrix multiplication inside the selection hot path!
        joint_mi = float(sum(step_gains))

        z_sel = F.normalize(z_mean.index_select(0, sel_t), p=2, dim=-1, eps=1e-12)
        if k_pick >= 2:
            sim = z_sel @ z_sel.T
            off = ~torch.eye(k_pick, dtype=torch.bool, device=self.device)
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
    ) -> dict[str, float]:
        """Commit exact Loewner-monotone rank-M Woodbury update on selected winners.

        Guards against non-finite input embeddings or aleatoric terms so NaN/Inf rows
        cannot poison ``precision`` or ``covariance``, and uses exact ``alea`` directly
        (supporting ``layer_var`` and ``r_nat`` identically even when ``alpha_jit == 0``).
        """
        # Guard non-finite inputs BEFORE projection/features so nan_to_num does not hide poison rows
        raw_finite = torch.isfinite(raw_or_whitened).reshape(int(raw_or_whitened.shape[0]), -1).all(dim=-1)
        if jitter_var is not None:
            raw_finite = raw_finite & torch.isfinite(jitter_var.to(raw_finite.device)).reshape(-1)
        if layer_var is not None:
            raw_finite = raw_finite & torch.isfinite(layer_var.to(raw_finite.device)).reshape(-1)
        if r_nat is not None:
            raw_finite = raw_finite & torch.isfinite(r_nat.to(raw_finite.device)).reshape(-1)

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

        if selected_indices is not None:
            idx = torch.as_tensor(
                list(selected_indices) if not isinstance(selected_indices, torch.Tensor) else selected_indices,
                dtype=torch.long,
                device=self.device,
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

        # Exact float64 rank-M Woodbury update mirroring RffBlrObserver.update directly on (psi, alea)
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
    def refresh_covariance(self) -> None:
        self.rff.refresh_covariance()

    def state_dict(self) -> dict[str, Any]:
        return {
            "whitening": self.whitening.state_dict(),
            "rff": self.rff.state_dict(),
        }

r"""Rank fidelity of the RFF-BLR observer against the exact-kernel GP, and the jitter share of the score.

:class:`RankFidelityProbe` keeps an RFF-BLR observer and an exact GP observer with the same kernel,
prior and noise model, conditions both on the same winners every generation, and on request scores
one candidate batch under both. It reports

* the Spearman rank correlation of the two BALD vectors (and of the two epistemic variances),
* the ratio of the two mean epistemic variances over the candidates where both are finite, and
* for each observer, the share of the across-candidate score variance carried by the jitter term.

For the share, write the BALD score as

.. math::

    s_i = \tfrac12 \log(\sigma^2_{\mathrm{epi},i} + \sigma^2_{\mathrm{alea},i})
          \underbrace{- \tfrac12 \log \sigma^2_{\mathrm{alea},i}}_{J_i}.

Because $\operatorname{Var}(s) = \operatorname{Cov}(s, s - J) + \operatorname{Cov}(s, J)$, the share
$\operatorname{Cov}(s, J) / \operatorname{Var}(s)$ is the fraction of score variance attributed to
the jitter term $J$ (it is 0 when $\alpha_{\mathrm{jit}} = 0$, and it can leave $[0, 1]$ when the two
parts are anticorrelated). Within-generation z-scoring before Boltzmann selection is affine, so the
share is the same for the z-scored score. The probe never influences selection.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch

from efe_picbreeder.observer.base import BaseObserver, ObserverScores
from efe_picbreeder.observer.exact_gp import ExactGpObserver
from efe_picbreeder.observer.rff_blr import RffBlrObserver

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


def jitter_variance_share(score: Sequence[float] | np.ndarray, aleatoric: Sequence[float] | np.ndarray) -> float:
    r"""$\operatorname{Cov}(s, J) / \operatorname{Var}(s)$ with $J = -\tfrac12 \log \sigma^2_{\mathrm{alea}}$.

    Uses finite entries only; returns NaN when fewer than two remain or the score has zero variance.
    """
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    a = np.asarray(aleatoric, dtype=np.float64).reshape(-1)
    mask = np.isfinite(s) & np.isfinite(a) & (a > 0.0)
    if int(mask.sum()) < 2:
        return math.nan
    s, a = s[mask], a[mask]
    var_s = float(np.var(s))
    if var_s <= 0.0:
        return math.nan
    j = -0.5 * np.log(a)
    cov = float(np.mean((s - s.mean()) * (j - j.mean())))
    return cov / var_s


def spearman_finite(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Spearman correlation (Pearson on average ranks) over entries finite in both vectors; NaN if undefined.

    Implemented in NumPy: importing ``scipy.stats.spearmanr`` after torch aborts this machine's
    Anaconda build with a duplicate OpenMP runtime.
    """
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 3 or np.ptp(a[mask]) == 0.0 or np.ptp(b[mask]) == 0.0:
        return math.nan
    ra, rb = _average_ranks(a[mask]), _average_ranks(b[mask])
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra @ rb) / math.sqrt(float(ra @ ra) * float(rb @ rb)))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n with ties given their average rank (the Spearman convention)."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


class RankFidelityProbe:
    """Shadow RFF-BLR and exact-GP observers driven by the run's winners.

    Either observer may be the run's own observer (pass it in); the other is created here with the
    matching kernel, prior precision and noise model.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        rff: RffBlrObserver | None = None,
        exact: ExactGpObserver | None = None,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 2.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        if rff is not None:
            lengthscales = rff.lengthscales
            prior_precision = rff.prior_precision
            sigma0_sq = rff.sigma0_sq
            alpha_jit = rff.alpha_jit
        elif exact is not None:
            lengthscales = exact.lengthscales
            prior_precision = exact.prior_precision
            sigma0_sq = exact.sigma0_sq
            alpha_jit = exact.alpha_jit
        self.owns_rff = rff is None
        self.owns_exact = exact is None
        self.rff = rff if rff is not None else RffBlrObserver(
            embed_dim=embed_dim,
            num_features=num_features,
            lengthscales=lengthscales,
            prior_precision=prior_precision,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=cholesky_refresh_interval,
            seed=seed,
            device=device,
        )
        self.exact = exact if exact is not None else ExactGpObserver(
            embed_dim=embed_dim,
            lengthscales=lengthscales,
            prior_precision=prior_precision,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            device=device,
        )

    @classmethod
    def for_observer(
        cls,
        observer: BaseObserver,
        embed_dim: int,
        *,
        num_features: int,
        lengthscales: Sequence[float],
        prior_precision: float,
        sigma0_sq: float,
        alpha_jit: float,
        cholesky_refresh_interval: int,
        seed: int,
        device: str | torch.device,
    ) -> "RankFidelityProbe":
        """Reuse ``observer`` when it is one of the pair; otherwise build both as shadows."""
        return cls(
            embed_dim,
            rff=observer if isinstance(observer, RffBlrObserver) else None,
            exact=observer if isinstance(observer, ExactGpObserver) else None,
            num_features=num_features,
            lengthscales=lengthscales,
            prior_precision=prior_precision,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=cholesky_refresh_interval,
            seed=seed,
            device=device,
        )

    def preseed(self, batch: EncodedBatch) -> None:
        """Preseed only the shadow observers (the run already preseeded its own)."""
        if self.owns_rff:
            self.rff.preseed(batch)
        if self.owns_exact:
            self.exact.preseed(batch)

    def update(self, batch: EncodedBatch, winner_idx: Sequence[int], generation: int) -> None:
        """Assimilate the generation's winners into the shadow observers."""
        if self.owns_rff:
            self.rff.update(batch, list(winner_idx), generation=generation)
        if self.owns_exact:
            self.exact.update(batch, list(winner_idx), generation=generation)

    @torch.no_grad()
    def measure(self, batch: EncodedBatch) -> dict[str, float]:
        """Score ``batch`` under both observers (before this generation's update) and compare."""
        s_rff: ObserverScores = self.rff.score(batch)
        s_ex: ObserverScores = self.exact.score(batch)
        b_rff = s_rff.score.detach().double().cpu().numpy()
        b_ex = s_ex.score.detach().double().cpu().numpy()
        e_rff = s_rff.epistemic.detach().double().cpu().numpy()
        e_ex = s_ex.epistemic.detach().double().cpu().numpy()
        a_rff = s_rff.aleatoric.detach().double().cpu().numpy()
        a_ex = s_ex.aleatoric.detach().double().cpu().numpy()
        fin = np.isfinite(e_rff) & np.isfinite(e_ex)
        mean_ex = float(np.mean(e_ex[fin])) if fin.any() else 0.0
        out: dict[str, Any] = {
            "rankfid_spearman_bald": spearman_finite(b_rff, b_ex),
            "rankfid_spearman_epistemic": spearman_finite(e_rff, e_ex),
            "rankfid_jitter_share_rff": jitter_variance_share(b_rff, a_rff),
            "rankfid_jitter_share_exact": jitter_variance_share(b_ex, a_ex),
            "rankfid_mean_epi_rff": float(np.nanmean(e_rff)),
            "rankfid_mean_epi_exact": float(np.nanmean(e_ex)),
            "rankfid_mean_epi_ratio_rff_over_exact": float(np.mean(e_rff[fin])) / mean_ex if mean_ex > 0.0 else math.nan,
            "rankfid_num_observations": float(self.exact.num_observations),
        }
        return {k: float(v) for k, v in out.items()}

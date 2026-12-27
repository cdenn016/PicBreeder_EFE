r"""Expected free energy of parent selection under a learned model of offspring.

The policy is "individual $i$ reproduces". Its outcome is a child whose content $s \in \mathbb{R}^d$
is hidden and is seen through $V$ shifted views. With $z_i$ the parent's embedding and
$\psi_i = \psi(z_i) \in \mathbb{R}^p$ its random features, the generative model is

$$ s = z_i + W\psi_i + \tau\xi, \quad \xi \sim \mathcal{N}(0, C), \qquad
   o^{(v)} = s + \varepsilon^{(v)}, \quad \varepsilon^{(v)} \sim \mathcal{N}(0, \sigma_{a,i}^2 I_d), $$

with a matrix-normal prior $W \sim \mathcal{MN}(0, C, \kappa^{-1} I_p)$ on the drift field, so that
$\operatorname{Cov}(W\psi) = (\|\psi\|^2/\kappa) C$, and a child-specific scale $\tau^2$ drawn from a
mixture of $K$ equally weighted values. After $n$ observed children with parent features $\psi_n$,
displacements $\delta_n$ and scales $\tau_n^2$, the posterior is
$W \sim \mathcal{MN}(M_t, C, \Sigma_t)$ with

$$ \Sigma_t = \Bigl(\kappa I_p + \sum_n \psi_n\psi_n^\top/\tau_n^2\Bigr)^{-1}, \qquad
   M_t^\top = \Sigma_t \sum_n \psi_n\delta_n^\top/\tau_n^2, $$

and the content of a child of $i$, given its scale, is distributed as
$\mathcal{N}(z_i + M_t\psi_i, (\ell_i + \tau^2) C)$ with leverage $\ell_i = \psi_i^\top\Sigma_t\psi_i$.

With flat preferences over observations the expected free energy of the policy is minus the
information its observations carry about the hidden variables $(W, s)$. Because the views depend on
$W$ only through $s$, that information is $I(s; o \mid i)$, and for a given scale it is the
log-determinant

$$ I(s; o \mid i, \tau) = \frac12 \sum_{j=1}^{d}
   \ln\Bigl(1 + \frac{V(\ell_i + \tau^2)\lambda_j}{\sigma_{a,i}^2}\Bigr), $$

where $\lambda_j$ are the eigenvalues of $C$. It splits into the information about the drift field,
$I(W; o \mid i, \tau)$, and the information about the content given the field, and for $C = \sigma_m^2 I$
it reduces to $\frac{d}{2}\ln(1 + q/(\sigma_m^2 + \sigma_a^2/V)) + \frac{d}{2}\ln(1 + V\sigma_m^2/\sigma_a^2)$
with $q = \ell\sigma_m^2$. For the mixture, the chain rule and $o \perp \tau \mid s$ give
$I(s; o \mid i) = I(\tau; o \mid i) + \mathbb{E}_\tau I(s; o \mid i, \tau)$ with
$0 \le I(\tau; o \mid i) \le \ln K$, so

$$ G(i) = -\frac1K \sum_{k=1}^{K} \frac12 \sum_{j=1}^{d}
   \ln\Bigl(1 + \frac{V(\ell_i + \tau_k^2)\lambda_j}{\sigma_{a,i}^2}\Bigr) $$

is the expected free energy up to a term bounded by $\ln K$ nats. Every policy-dependent quantity
enters through the ratio $(\ell_i + \tau_k^2)/\sigma_{a,i}^2$: the predictive variance of the child's
content over the view noise expected for it.

What is exact and what is plugged in. The hyperparameters are learned in the run from the
parent-child pairs seen so far and are treated as known when $G$ is evaluated. A prequential
residual $r_n = \delta_n - M_t\psi_n$ has covariance $(\ell_n + \tau_n^2) C$, so with the convention
$\mathbb{E}\tau^2 = 1$ the residual second moment $\hat S$ estimates $(1 + \bar\ell) C$, where $\bar\ell$
is the mean leverage of the pairs absorbed so far. $C$ is $\hat S/(1 + \bar\ell)$ with $\hat S$ shrunk
toward isotropic, less the view noise the measured displacements carry. Each observed child's own
scale is the plug-in $\hat\tau_n^2 = (1 + \bar\ell) r_n^\top \hat S^{-1} r_n / d - \ell_n$, the
$\tau_k^2$ are quantiles of the past $\hat\tau_n^2$, and the weight of a child in $\Sigma_t$ uses
$\hat\tau_n^2$ clamped to the range of the mixture. The view noise in $\hat S$ pulls these plug-ins toward
one; with ``single_view_noise`` the $\tau_k^2$ of $G$ are corrected for it (:meth:`absorb_pairs`).
$\ln\sigma_{a,i}^2$ is the conditional mean of the
child's log shift variance given the parent's, from a regression centered within generation; shift
variances are floored at the reproducibility noise of the encoder, measured on exact copies, because
an image whose views coincide would otherwise have no view noise and an unbounded information gain.
A pair is a child that is not an elitism clone with its first parent. Nothing is preseeded.

Selection uses the runner's Boltzmann rule on the standardized score $-G$, which is a softmax
$q(i) \propto \exp(-\gamma_t G(i))$ with the precision $\gamma_t = \beta / \operatorname{sd}_i G(i)$.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from efe_picbreeder.observer.base import BaseObserver, ObserverScores
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG
from efe_picbreeder.observer.rff_blr import RffBlrObserver

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


def expected_information_gain(
    leverage: torch.Tensor,
    scales: torch.Tensor,
    spectrum: torch.Tensor,
    view_noise: torch.Tensor,
    num_views: int,
) -> torch.Tensor:
    r"""$\frac1K\sum_k \frac12\sum_j \ln(1 + V(\ell_i + \tau_k^2)\lambda_j/\sigma_{a,i}^2)$ in nats, shape ``(N,)``.

    ``leverage`` $\ell_i$ and ``view_noise`` $\sigma_{a,i}^2$ have shape ``(N,)``, ``scales``
    $\tau_k^2$ shape ``(K,)`` and ``spectrum`` $\lambda_j$ shape ``(d,)``.
    """
    lev = leverage.double()[:, None, None]  # (N, 1, 1)
    tau2 = scales.double()[None, :, None]  # (1, K, 1)
    lam = spectrum.double()[None, None, :]  # (1, 1, d)
    noise = view_noise.double()[:, None, None]  # (N, 1, 1)
    gain = 0.5 * torch.log1p(float(num_views) * (lev + tau2) * lam / noise).sum(dim=-1)  # (N, K)
    return gain.mean(dim=1)


def _chi2_cdf_wh(x: torch.Tensor, dof: int) -> torch.Tensor:
    r"""Wilson-Hilferty approximation of the $\chi^2_{\mathrm{dof}}$ distribution function."""
    c = 2.0 / (9.0 * dof)
    zed = ((x.clamp_min(1e-300) / dof) ** (1.0 / 3.0) - (1.0 - c)) / math.sqrt(c)
    return 0.5 * (1.0 + torch.erf(zed / math.sqrt(2.0)))


def _rank_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman correlation of two vectors without ties handling, ``nan`` when undefined."""
    if a.numel() < 3:
        return math.nan
    ra = torch.argsort(torch.argsort(a)).double()
    rb = torch.argsort(torch.argsort(b)).double()
    da, db = ra - ra.mean(), rb - rb.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    return float((da * db).sum() / denom) if denom > 0.0 else math.nan


class OffspringEfeObserver(BaseObserver):
    """Scores each individual by minus the expected free energy of letting it reproduce.

    ``population_getter`` returns the population in the order of the batch being scored; it can be
    bound after construction. ``heteroscedastic_views=False`` gives every policy the same view noise,
    which leaves the leverage as the only policy-dependent quantity. ``bar_clones`` gives the
    unmutated elitism clones a score of minus infinity; they are still used as possible parents of
    the next generation's pairs. ``single_view_noise`` (``observer.offspring_single_view_noise`` of a
    config) selects the view noise that :meth:`content_spectrum` takes off, and takes the same noise out of
    the scales $\tau_k^2$.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        kappa: float = 1.0,
        num_views: int = 2,
        num_scales: int = 33,
        heteroscedastic_views: bool = True,
        bar_clones: bool = False,
        prior_spread_per_dim: float = 1.0e-3,
        prior_view_noise_per_dim: float = 1.0e-5,
        min_shift_variance: float = 3.0e-6,
        min_scale: float = 0.02,
        min_pairs_for_slope: int = 96,
        single_view_noise: bool = False,
        seed: int = 0,
        population_getter: Callable[[], Sequence[Any]] | None = None,
    ) -> None:
        if kappa <= 0.0:
            raise ValueError(f"kappa must be positive, got {kappa}")
        if num_views < 2:
            raise ValueError(f"num_views must be at least 2, got {num_views}")
        self.embed_dim = int(embed_dim)
        self.num_features = int(num_features)
        self.kappa = float(kappa)
        self.num_views = int(num_views)
        self.num_scales = int(num_scales)
        self.heteroscedastic_views = bool(heteroscedastic_views)
        self.bar_clones = bool(bar_clones)
        self.prior_spread_per_dim = float(prior_spread_per_dim)
        self.prior_view_noise_per_dim = float(prior_view_noise_per_dim)
        self.min_shift_variance = float(min_shift_variance)
        self.min_scale = float(min_scale)
        self.min_pairs_for_slope = int(min_pairs_for_slope)
        self.single_view_noise = bool(single_view_noise)
        self._population_getter = population_getter
        self._rff = RffBlrObserver(
            embed_dim=self.embed_dim, num_features=self.num_features, lengthscales=lengthscales, seed=int(seed), device="cpu"
        )
        p, d = self.num_features, self.embed_dim
        self.precision = self.kappa * torch.eye(p, dtype=torch.float64)  # (p, p)  kappa I + sum psi psi^T / tau^2
        self.rhs = torch.zeros((p, d), dtype=torch.float64)  # (p, d)  sum psi delta^T / tau^2
        self.second = torch.zeros((d, d), dtype=torch.float64)  # (d, d)  sum of residual outer products
        self.sum_sq: float = 0.0
        self.num_pairs: int = 0
        self.leverage_sum: float = 0.0
        self.scale_history: list[torch.Tensor] = []
        self.content_scale_history: list[torch.Tensor] = []  # the same scales without the view noise; single_view_noise only
        self._chol: tuple[torch.Tensor, torch.Tensor] | None = None  # (precision, its Cholesky factor)
        self._scales: tuple[tuple[Any, ...], torch.Tensor] | None = None  # (history it was taken from, quantiles)
        self._moment_evals: tuple[tuple[Any, ...], torch.Tensor] | None = None  # (state, eigenvalues of the second moment)
        self.jitter_cp: float = 0.0
        self.jitter_pp: float = 0.0
        self.num_jitter_pairs: int = 0
        self.view_noise_sum: float = 0.0
        self.view_noise_count: int = 0
        self.check_count: int = 0
        self.check_in50: int = 0
        self.check_in90: int = 0
        self.check_logp_sum: float = 0.0
        self.num_barred: int = 0
        self.last_stats: dict[str, float] = {}
        self._prev: dict[str, Any] | None = None
        self._seen_key: tuple[int, ...] | None = None

    def bind(self, population_getter: Callable[[], Sequence[Any]]) -> None:
        """Set the callable that returns the population aligned with the next scored batch."""
        self._population_getter = population_getter

    # model quantities

    def features(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Random features of unit embeddings, float64, shape ``(B, p)``."""
        return self._rff.features(embeddings).cpu()

    def _cholesky(self) -> torch.Tensor:
        """Factor of the precision, kept until :meth:`absorb_pairs` replaces the precision."""
        if self._chol is None or self._chol[0] is not self.precision:
            self._chol = (self.precision, torch.linalg.cholesky(0.5 * (self.precision + self.precision.T)))
        return self._chol[1]

    def _second_moment_eigenvalues(self) -> torch.Tensor:
        """Eigenvalues of :meth:`displacement_covariance`, kept until the pairs behind it change."""
        old = self._moment_evals
        if old is None or old[0][0] is not self.second or old[0][1:] != (self.sum_sq, self.num_pairs):
            old = ((self.second, self.sum_sq, self.num_pairs), torch.linalg.eigvalsh(self.displacement_covariance()))
            self._moment_evals = old
        return old[1]

    def leverage(self, psi: torch.Tensor) -> torch.Tensor:
        r"""$\ell_i = \psi_i^\top\Sigma_t\psi_i$ for rows of ``psi`` ``(N, p)``, shape ``(N,)``."""
        sol = torch.cholesky_solve(psi.double().T, self._cholesky())  # (p, N)
        return (psi.double().T * sol).sum(dim=0).clamp_min(0.0)

    def displacement_covariance(self) -> torch.Tensor:
        r"""Residual second moment shrunk toward isotropic, $(S + d\hat\sigma^2 I)/(n + d)$, shape ``(d, d)``."""
        d = self.embed_dim
        sigma2 = self.sum_sq / (self.num_pairs * d) if self.num_pairs > 0 else self.prior_spread_per_dim
        return (self.second + d * sigma2 * torch.eye(d, dtype=torch.float64)) / (self.num_pairs + d)

    def leverage_normalizer(self) -> float:
        r"""$1 + \bar\ell$: the factor by which the residual second moment exceeds $C$."""
        return 1.0 + (self.leverage_sum / self.num_pairs if self.num_pairs > 0 else 0.0)

    def mixture_scales(self) -> torch.Tensor:
        r"""The $\tau_k^2$: ``num_scales`` quantiles of the past plug-in scales, or one unit scale."""
        history = self.content_scale_history if self.single_view_noise else self.scale_history
        key = (history, len(history), history[-1] if history else None)
        old = self._scales
        if old is None or old[0][0] is not history or old[0][1] != key[1] or old[0][2] is not key[2]:
            self._scales = old = (key, self._quantile_scales(history))
        return old[1]

    def _quantile_scales(self, history: list[torch.Tensor]) -> torch.Tensor:
        if not history:
            return torch.ones(1, dtype=torch.float64)
        hist = torch.cat(history)
        if hist.numel() < self.num_scales:
            return torch.ones(1, dtype=torch.float64)
        k = self.num_scales
        qs = torch.linspace(0.5 / k, 1.0 - 0.5 / k, k, dtype=torch.float64)
        return torch.quantile(hist, qs).clamp_min(1e-6)

    def mean_view_noise(self) -> float:
        r"""Mean per-dimension view noise $\bar\sigma_a^2$ over the individuals seen so far."""
        if self.view_noise_count == 0:
            return self.prior_view_noise_per_dim
        return self.view_noise_sum / self.view_noise_count

    def jitter_slope(self) -> float:
        """Regression slope of the child's log shift variance on the parent's, zero until enough pairs."""
        if not self.heteroscedastic_views or self.num_jitter_pairs < self.min_pairs_for_slope or self.jitter_pp <= 0.0:
            return 0.0
        return self.jitter_cp / self.jitter_pp

    def _view_noise_from_log_jitter(self, log_jitter: torch.Tensor) -> torch.Tensor:
        r"""$\sigma_a^2 = V j / ((V - 1) d)$ per dimension from $\ln j$, the log shift variance."""
        v = float(self.num_views)
        return (v / ((v - 1.0) * self.embed_dim)) * torch.exp(log_jitter)

    def content_spectrum(self) -> torch.Tensor:
        r"""Eigenvalues of $C$: the residual second moment $S$ less its view noise, shape ``(d,)``.

        A displacement is the difference of two single views, so $S = (1 + \bar\ell) C + 2\bar\sigma_a^2 I$. With
        ``single_view_noise`` the eigenvalues are $(s_j - 2\bar\sigma_a^2) / (1 + \bar\ell)$. Otherwise, as in the stored
        runs, they are $s_j / (1 + \bar\ell) - 2\bar\sigma_a^2 / V$, which takes off about half as much for $V = 2$.
        """
        evals = self._second_moment_eigenvalues()
        noise = 2.0 * self.mean_view_noise()
        if self.single_view_noise:
            return ((evals - noise) / self.leverage_normalizer()).clamp_min(0.0)
        return (evals / self.leverage_normalizer() - noise / self.num_views).clamp_min(0.0)

    def expected_free_energy(
        self, psi: torch.Tensor, log_jitter: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(G, leverage, view_noise)`` for candidate parents with features ``psi`` ``(N, p)``, each ``(N,)``."""
        lev = self.leverage(psi)
        n = int(psi.shape[0])
        if log_jitter is None:
            noise = torch.full((n,), self.mean_view_noise(), dtype=torch.float64)
        else:
            lj = log_jitter.double()
            finite = torch.isfinite(lj)
            center = float(lj[finite].mean()) if bool(finite.any()) else 0.0
            predicted = center + self.jitter_slope() * (torch.where(finite, lj, torch.full_like(lj, center)) - center)
            noise = self._view_noise_from_log_jitter(predicted)
        gain = expected_information_gain(lev, self.mixture_scales(), self.content_spectrum(), noise, self.num_views)
        return -gain, lev, noise

    # learning

    @torch.no_grad()
    def absorb_pairs(
        self,
        psi_parent: torch.Tensor,
        delta: torch.Tensor,
        log_jitter_child: torch.Tensor | None = None,
        log_jitter_parent: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
    ) -> None:
        r"""Update the model with ``m`` parent-child pairs.

        ``psi_parent`` has shape ``(m, p)`` and ``delta`` (child minus parent embedding) ``(m, d)``.
        ``scales`` overrides the plug-in scale of each child, shape ``(m,)``.

        A measured residual has covariance $(\ell_n + \tau_n^2) C + 2\bar\sigma_a^2 I$. With
        $S = (1 + \bar\ell) C + 2\bar\sigma_a^2 I$ and $\rho = 2\bar\sigma_a^2 \operatorname{tr}(S^{-1})/d$,

        $$ \mathbb{E}\, r_n^\top S^{-1} r_n / d = (1 - \rho) \frac{\ell_n + \tau_n^2}{1 + \bar\ell} + \rho , $$

        so the plug-in scale of the module text is compressed toward one by $1 - \rho$. It is right for the
        weight in $\Sigma_t$ and for the predictive check, which concern the measured displacement. With
        ``single_view_noise`` the scales of the content, which enter $G$, solve this equation for $\tau_n^2$.
        """
        psi, dlt = psi_parent.double(), delta.double()
        m, d = dlt.shape
        if m == 0:
            return
        chol = self._cholesky()
        drift = psi @ torch.cholesky_solve(self.rhs, chol)  # (m, d) posterior-mean drift
        resid = dlt - drift  # (m, d) prequential residual
        lev = (psi.T * torch.cholesky_solve(psi.T, chol)).sum(dim=0).clamp_min(0.0)  # (m,)
        evals, evecs = torch.linalg.eigh(self.displacement_covariance())
        evals = evals.clamp_min(1e-12)
        maha = ((resid @ evecs) ** 2 / evals).sum(dim=1)  # (m,)
        norm = self.leverage_normalizer()
        size = (norm * maha / d - lev).clamp_min(self.min_scale)  # (m,) plug-in tau_n^2
        tau2 = self._quantile_scales(self.scale_history)
        has_mixture = tau2.numel() > 1
        if self.num_pairs >= d and has_mixture:
            # prequential check of the predictive N(drift, (lev + tau_k^2) C) on these children,
            # with C = S / (1 + mean leverage) in the metric of the measured second moment S
            var = (lev[:, None] + tau2[None, :]) / norm  # (m, K)
            pit = _chi2_cdf_wh(maha[:, None] / var, d).mean(dim=1)
            comp = -0.5 * (d * math.log(2.0 * math.pi) + float(torch.log(evals).sum()) + d * torch.log(var) + maha[:, None] / var)
            logp = (torch.logsumexp(comp, dim=1) - math.log(tau2.numel())) / d
            self.check_count += m
            self.check_in50 += int(((pit >= 0.25) & (pit <= 0.75)).sum())
            self.check_in90 += int(((pit >= 0.05) & (pit <= 0.95)).sum())
            self.check_logp_sum += float(logp.sum())
        if scales is not None:
            weight = scales.double()
        elif has_mixture:
            weight = size.clamp(float(tau2.min()), float(tau2.max()))
        else:
            weight = torch.ones(m, dtype=torch.float64)
        weighted = psi / weight[:, None]  # (m, p)
        self.precision = self.precision + psi.T @ weighted
        self.rhs = self.rhs + weighted.T @ dlt
        if self.num_pairs >= d:
            self.scale_history.append(size)
            if self.single_view_noise:
                # at most 0.95: where the noise makes up all of S the residuals say nothing about the content
                rho = min(2.0 * self.mean_view_noise() * float((1.0 / evals).mean()), 0.95)
                self.content_scale_history.append((norm * (maha / d - rho) / (1.0 - rho) - lev).clamp_min(self.min_scale))
        self.second = self.second + resid.T @ resid
        self.sum_sq += float((resid * resid).sum())
        self.num_pairs += m
        self.leverage_sum += float(lev.sum())
        if log_jitter_child is not None and log_jitter_parent is not None:
            c, a = log_jitter_child.double(), log_jitter_parent.double()
            ok = torch.isfinite(c) & torch.isfinite(a)
            if int(ok.sum()) > 1:
                c, a = c[ok] - c[ok].mean(), a[ok] - a[ok].mean()
                self.jitter_cp += float((c * a).sum())
                self.jitter_pp += float((a * a).sum())
                self.num_jitter_pairs += int(ok.sum())

    def _perceive(
        self,
        population: Sequence[Any],
        ids: list[int],
        z: torch.Tensor,
        psi: torch.Tensor,
        log_jitter: torch.Tensor | None,
        valid: torch.Tensor,
    ) -> None:
        """Pair the new population with the previous one, learn from the pairs and cache it."""
        if self._prev is not None:
            index: dict[int, int] = self._prev["index"]
            child, parent = [], []
            for j, genome in enumerate(population):
                if bool(getattr(genome, ELITISM_CLONE_FLAG, False)) or not bool(valid[j]):
                    continue
                parents = tuple(getattr(genome, "parent_ids", ()) or ())
                a = index.get(int(parents[0])) if parents else None
                if a is None or not bool(self._prev["valid"][a]):
                    continue
                child.append(j)
                parent.append(a)
            if child:
                c, a = torch.tensor(child), torch.tensor(parent)
                prev_lj = self._prev["log_jitter"]
                both = log_jitter is not None and prev_lj is not None
                self.absorb_pairs(
                    self._prev["psi"][a],
                    z[c] - self._prev["z"][a],
                    log_jitter[c] if both else None,
                    prev_lj[a] if both else None,
                )
        if log_jitter is not None and bool(valid.any()):
            self.view_noise_sum += float(self._view_noise_from_log_jitter(log_jitter[valid]).sum())
            self.view_noise_count += int(valid.sum())
        self._prev = {"index": {gid: j for j, gid in enumerate(ids)}, "z": z, "psi": psi, "log_jitter": log_jitter, "valid": valid}

    # observer interface

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Minus the expected free energy of each candidate parent.

        The first call on a new population also performs the perception step: the population is
        paired with the previous one and the model is updated before the candidates are scored.
        """
        if self._population_getter is None:
            raise RuntimeError("OffspringEfeObserver.score called before bind(population_getter).")
        population = self._population_getter()
        n = len(batch)
        if len(population) != n:
            raise ValueError(f"population has {len(population)} genomes but the batch has {n} candidates.")
        out_device, out_dtype = batch.embeddings.device, batch.embeddings.dtype
        z_raw = batch.embeddings.detach().to(device="cpu", dtype=torch.float64)  # (N, d)
        valid = torch.isfinite(z_raw).all(dim=-1)
        log_jitter: torch.Tensor | None = None
        if batch.jitter_var is not None:
            jv = batch.jitter_var.detach().to(device="cpu", dtype=torch.float64)
            valid = valid & torch.isfinite(jv)
            log_jitter = torch.log(torch.nan_to_num(jv, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(self.min_shift_variance))
        z = torch.nan_to_num(z_raw, nan=0.0, posinf=0.0, neginf=0.0)
        psi = self.features(z)  # (N, p)
        ids = [int(g.genome_id) for g in population]
        if tuple(ids) != self._seen_key:
            self._perceive(population, ids, z, psi, log_jitter, valid)
            self._seen_key = tuple(ids)

        g_val, lev, noise = self.expected_free_energy(psi, log_jitter)
        score = -g_val
        eligible = valid.clone()
        if self.bar_clones:
            is_clone = torch.tensor([bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in population])
            self.num_barred += int((is_clone & valid).sum())
            eligible = eligible & ~is_clone
        score = torch.where(eligible, score, torch.full_like(score, float("-inf")))

        spectrum = self.content_spectrum()
        cov_evals = self._second_moment_eigenvalues().clamp_min(0.0)
        fin = eligible
        stats: dict[str, float] = {
            "efe_num_pairs": float(self.num_pairs),
            "efe_spread_per_dim": float(cov_evals.mean()),
            "efe_participation_ratio": float(cov_evals.sum() ** 2 / (cov_evals * cov_evals).sum().clamp_min(1e-300)),
            "efe_directions_above_view_noise": float((self.num_views * spectrum > self.mean_view_noise()).sum()),
            "efe_view_noise_per_dim": float(self.mean_view_noise()),
            "efe_jitter_slope": float(self.jitter_slope()),
            "efe_num_mixture_scales": float(self.mixture_scales().numel()),
            "efe_mean_leverage": float(lev[fin].mean()) if bool(fin.any()) else math.nan,
            "efe_leverage_normalizer": float(self.leverage_normalizer()),
            "efe_share_at_shift_floor": (
                float((log_jitter[valid] <= math.log(self.min_shift_variance) + 1e-9).double().mean())
                if log_jitter is not None and bool(valid.any())
                else math.nan
            ),
            "efe_g_sd_nats": float(g_val[fin].std(unbiased=False)) if int(fin.sum()) > 1 else math.nan,
            "efe_g_mean_nats": float(g_val[fin].mean()) if bool(fin.any()) else math.nan,
            "efe_score_rank_corr_leverage": _rank_correlation(score[fin], lev[fin]),
            "efe_score_rank_corr_log_jitter": (
                _rank_correlation(score[fin], log_jitter[fin]) if log_jitter is not None else math.nan
            ),
            "efe_check_count": float(self.check_count),
            "efe_check_coverage50": self.check_in50 / self.check_count if self.check_count else math.nan,
            "efe_check_coverage90": self.check_in90 / self.check_count if self.check_count else math.nan,
            "efe_check_logp_per_dim": self.check_logp_sum / self.check_count if self.check_count else math.nan,
        }
        self.last_stats = stats
        return ObserverScores(
            score=score.to(device=out_device, dtype=out_dtype),
            epistemic=lev.to(device=out_device, dtype=out_dtype),
            aleatoric=noise.to(device=out_device, dtype=out_dtype),
        )

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Nothing is learned from the winners themselves; returns the diagnostics of the last ``score``."""
        stats = dict(self.last_stats)
        if selected_indices is not None and self._prev is not None and self._prev["log_jitter"] is not None:
            idx = torch.as_tensor(
                [selected_indices] if isinstance(selected_indices, int) else list(selected_indices), dtype=torch.long
            )
            lj = self._prev["log_jitter"]
            if idx.numel() > 0 and int(idx.max()) < lj.numel():
                stats["efe_winner_mean_log_jitter"] = float(lj[idx].mean())
                stats["efe_population_mean_log_jitter"] = float(lj[self._prev["valid"]].mean())
        return stats

    def state_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "num_features": self.num_features,
            "kappa": self.kappa,
            "num_views": self.num_views,
            "num_scales": self.num_scales,
            "heteroscedastic_views": self.heteroscedastic_views,
            "bar_clones": self.bar_clones,
            "precision": self.precision.clone(),
            "rhs": self.rhs.clone(),
            "second": self.second.clone(),
            "sum_sq": self.sum_sq,
            "num_pairs": self.num_pairs,
            "leverage_sum": self.leverage_sum,
            "scale_history": torch.cat(self.scale_history) if self.scale_history else torch.zeros(0, dtype=torch.float64),
            **({"content_scale_history": torch.cat(self.content_scale_history)} if self.content_scale_history else {}),
            "jitter_cp": self.jitter_cp,
            "jitter_pp": self.jitter_pp,
            "num_jitter_pairs": self.num_jitter_pairs,
            "view_noise_sum": self.view_noise_sum,
            "view_noise_count": self.view_noise_count,
            "check_count": self.check_count,
            "check_in50": self.check_in50,
            "check_in90": self.check_in90,
            "check_logp_sum": self.check_logp_sum,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.precision = state["precision"].to(dtype=torch.float64).clone()
        self.rhs = state["rhs"].to(dtype=torch.float64).clone()
        self.second = state["second"].to(dtype=torch.float64).clone()
        self.sum_sq = float(state["sum_sq"])
        self.num_pairs = int(state["num_pairs"])
        self.leverage_sum = float(state["leverage_sum"])
        hist = state["scale_history"].to(dtype=torch.float64)
        self.scale_history = [hist.clone()] if hist.numel() else []
        self.content_scale_history = [state["content_scale_history"].to(dtype=torch.float64).clone()] if "content_scale_history" in state else []
        self.jitter_cp = float(state["jitter_cp"])
        self.jitter_pp = float(state["jitter_pp"])
        self.num_jitter_pairs = int(state["num_jitter_pairs"])
        self.view_noise_sum = float(state["view_noise_sum"])
        self.view_noise_count = int(state["view_noise_count"])
        self.check_count = int(state["check_count"])
        self.check_in50 = int(state["check_in50"])
        self.check_in90 = int(state["check_in90"])
        self.check_logp_sum = float(state["check_logp_sum"])

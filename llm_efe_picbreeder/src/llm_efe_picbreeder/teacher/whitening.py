"""Strictly frozen corpus-calibrated All-but-the-Top + shrinkage whitening projection.

Implements Eq. (M1) & Theorem 2–3 of ``00_MASTER_RESEARCH_PLAN.md`` /
``04_math_theory_and_ufr_metrics.md``:
1. Fit corpus mean ``mu_ref`` and centered covariance eigendecomposition in ``float64``
   strictly offline at ``t = 0``.
2. Discard top ``r_rogue in [1, 5]`` rogue eigenvectors (All-but-the-Top).
3. Retain next ``d_out in [64, 256]`` semantic eigenvectors ``U_sem`` with
   shrinkage regularization ``eps_white = eta_w * median(lambda_{r+1:r+d'})``.
4. Project ``z(o) = W_white (h - mu_ref) / (||W_white (h - mu_ref)||_2 + eps_norm)``
   onto ``S^{d'-1}`` and strictly freeze all parameters (immutability enforced!).
5. Provide isotropy diagnostics (``mean_random_cos``, Rudman et al. 2022 ``IsoScore``,
   ``max_dim_var_share``, ``cov_erank``, ``gram_erank``) and empirical RFF chordal
   quantile calibration (25th / 50th / 75th percentiles).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class IsotropyDiagnostics:
    """Comprehensive isotropy & spectral health report on ``S^{d-1}``."""

    mean_random_cos: float
    std_random_cos: float
    iso_score: float
    max_dim_var_share: float
    max_eig_var_share: float
    cov_erank: float
    gram_erank: float
    dim: int
    num_samples: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean_random_cos": self.mean_random_cos,
            "std_random_cos": self.std_random_cos,
            "iso_score": self.iso_score,
            "max_dim_var_share": self.max_dim_var_share,
            "max_eig_var_share": self.max_eig_var_share,
            "cov_erank": self.cov_erank,
            "gram_erank": self.gram_erank,
            "dim": self.dim,
            "num_samples": self.num_samples,
        }


@torch.no_grad()
def compute_isoscore(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute exact Rudman et al. (2022) IsoScore in ``[0, 1]`` on centered covariance.

    For covariance eigenvalues ``lambda_1, ..., lambda_d >= 0``:
        lambda_hat = sqrt(d) * lambda / ||lambda||_2
        delta      = ||lambda_hat - 1_d||_2 / sqrt(2 * (d - sqrt(d)))
        IsoScore   = ((d - delta^2 * (d - sqrt(d)))^2 - d) / (d^2 - d)
    """
    x = embeddings.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return 0.0
    n, d = int(x.shape[0]), int(x.shape[1])
    xc = x - x.mean(dim=0, keepdim=True)
    # Use Gram if n < d, covariance if n >= d; pad zero eigenvalues to full length d
    if n < d:
        s = torch.linalg.svdvals(xc)
        eig_nz = (s.pow(2) / max(1, n - 1)).clamp_min(0.0)
        eigvals = torch.zeros(d, dtype=torch.float64)
        eigvals[: eig_nz.numel()] = eig_nz
    else:
        cov = (xc.T @ xc) / max(1, n - 1)
        cov = 0.5 * (cov + cov.T)
        eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)

    norm = float(torch.linalg.vector_norm(eigvals).item())
    if norm <= eps:
        return 0.0
    sqrt_d = math.sqrt(d)
    lam_hat = (sqrt_d / norm) * eigvals
    ones = torch.ones(d, dtype=torch.float64)
    denom = math.sqrt(2.0 * (d - sqrt_d))
    delta = float(torch.linalg.vector_norm(lam_hat - ones).item()) / max(denom, eps)
    delta = min(1.0, max(0.0, delta))
    inner = d - (delta * delta) * (d - sqrt_d)
    score = (inner * inner - d) / (d * d - d)
    return float(min(1.0, max(0.0, score)))


@torch.no_grad()
def compute_rbf_gram_erank(
    unit_embeddings: torch.Tensor,
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
    max_samples: int = 512,
    eps: float = 1e-12,
) -> float:
    """Compute Roy-Vetterli effective rank of the multi-scale spherical RBF Gram matrix."""
    z = F.normalize(unit_embeddings.detach().to(device="cpu", dtype=torch.float64), p=2, dim=-1, eps=eps)
    n = int(z.shape[0])
    if n < 2:
        return 1.0
    if n > max_samples:
        idx = torch.linspace(0, n - 1, steps=max_samples).long()
        z = z.index_select(0, idx)
        n = int(z.shape[0])

    sim = (z @ z.T).clamp(-1.0, 1.0)
    dist_sq = (2.0 - 2.0 * sim).clamp_min(0.0)
    gram = torch.zeros((n, n), dtype=torch.float64)
    for ls in lengthscales:
        gram = gram + torch.exp(-dist_sq / (2.0 * float(ls) * float(ls)))
    gram = gram / float(len(lengthscales))
    gram = 0.5 * (gram + gram.T)
    eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    total = float(eigvals.sum().item())
    if total <= eps:
        return 1.0
    p = eigvals / total
    p = p[p > eps]
    return float(math.exp(-float((p * torch.log(p)).sum().item())))


@torch.no_grad()
def compute_isotropy_diagnostics(
    embeddings: torch.Tensor,
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
    max_gram_samples: int = 512,
    eps: float = 1e-12,
) -> IsotropyDiagnostics:
    """Compute mean random cosine, IsoScore, max variance shares, cov eRank, and Gram eRank."""
    x = embeddings.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D embeddings with N >= 2, got shape {tuple(x.shape)}.")
    n, d = int(x.shape[0]), int(x.shape[1])

    z = F.normalize(x, p=2, dim=-1, eps=eps)
    sim = (z @ z.T).clamp(-1.0, 1.0)
    off_mask = ~torch.eye(n, dtype=torch.bool)
    off_vals = sim[off_mask]
    mean_cos = float(off_vals.mean().item())
    std_cos = float(off_vals.std(unbiased=False).item())

    zc = z - z.mean(dim=0, keepdim=True)
    # Coordinate variance share across axes of z on S^{d-1}
    coord_var = zc.var(dim=0, unbiased=False)
    coord_var_sum = float(coord_var.sum().item())
    max_dim_var_share = float((coord_var.max() / max(coord_var_sum, eps)).item())

    # Eigenvalue spectrum of centered unit embeddings
    s = torch.linalg.svdvals(zc)
    eigvals = s.pow(2)
    eig_sum = float(eigvals.sum().item())
    max_eig_var_share = float((eigvals.max() / max(eig_sum, eps)).item()) if eig_sum > eps else 1.0
    if eig_sum > eps:
        p = eigvals / eig_sum
        p = p[p > eps]
        cov_erank = float(math.exp(-float((p * torch.log(p)).sum().item())))
    else:
        cov_erank = 1.0

    iso_score = compute_isoscore(z, eps=eps)
    gram_erank = compute_rbf_gram_erank(
        z, lengthscales=lengthscales, max_samples=max_gram_samples, eps=eps
    )

    return IsotropyDiagnostics(
        mean_random_cos=mean_cos,
        std_random_cos=std_cos,
        iso_score=iso_score,
        max_dim_var_share=max_dim_var_share,
        max_eig_var_share=max_eig_var_share,
        cov_erank=cov_erank,
        gram_erank=gram_erank,
        dim=d,
        num_samples=n,
    )


class FrozenWhiteningProjection:
    """Strictly frozen All-but-the-Top + Ledoit-Wolf shrinkage whitening to ``S^{d'-1}``.

    Once fitted (or constructed via ``fit_corpus`` / ``from_state_dict``), the
    projection is permanently frozen: calling ``fit`` again or attempting to
    mutate ``mu_ref`` / ``W_white`` raises ``RuntimeError`` / ``AttributeError``,
    preserving Theorem 3A's exact Loewner monotonicity (``Sigma_{t+1} <= Sigma_t``).
    """

    _IMMUTABLE_ATTRS = frozenset(
        {
            "_frozen",
            "_mu_ref",
            "_w_white",
            "_eigvals_all",
            "_eigvals_sem",
            "_eps_white",
            "_d_in",
            "_d_out",
            "_r_rogue",
            "_eta_shrinkage",
            "_eps_norm",
            "_chordal_quantiles",
        }
    )

    def __init__(
        self,
        r_rogue: int = 3,
        d_out: int = 128,
        eta_shrinkage: float = 0.10,
        eps_norm: float = 1e-8,
    ) -> None:
        if r_rogue < 0:
            raise ValueError(f"r_rogue must be >= 0, got {r_rogue}")
        if d_out < 2:
            raise ValueError(f"d_out must be >= 2, got {d_out}")
        if eta_shrinkage <= 0.0:
            raise ValueError(f"eta_shrinkage must be > 0 (mandatory shrinkage), got {eta_shrinkage}")

        object.__setattr__(self, "_frozen", False)
        object.__setattr__(self, "_r_rogue", int(r_rogue))
        object.__setattr__(self, "_d_out", int(d_out))
        object.__setattr__(self, "_eta_shrinkage", float(eta_shrinkage))
        object.__setattr__(self, "_eps_norm", float(eps_norm))
        object.__setattr__(self, "_d_in", 0)
        object.__setattr__(self, "_mu_ref", None)
        object.__setattr__(self, "_w_white", None)
        object.__setattr__(self, "_eigvals_all", None)
        object.__setattr__(self, "_eigvals_sem", None)
        object.__setattr__(self, "_eps_white", 0.0)
        object.__setattr__(self, "_chordal_quantiles", None)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise RuntimeError(
                f"FrozenWhiteningProjection is strictly immutable after fit(); cannot set {name!r}."
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_frozen", False):
            raise RuntimeError(
                f"FrozenWhiteningProjection is strictly immutable after fit(); cannot delete {name!r}."
            )
        object.__delattr__(self, name)

    @property
    def is_frozen(self) -> bool:
        return bool(self._frozen)

    @property
    def d_in(self) -> int:
        return int(self._d_in)

    @property
    def d_out(self) -> int:
        return int(self._d_out)

    @property
    def r_rogue(self) -> int:
        return int(self._r_rogue)

    @property
    def eta_shrinkage(self) -> float:
        return float(self._eta_shrinkage)

    @property
    def eps_white(self) -> float:
        return float(self._eps_white)

    @property
    def mu_ref(self) -> torch.Tensor:
        if not self._frozen or self._mu_ref is None:
            raise RuntimeError("FrozenWhiteningProjection has not been fitted yet.")
        # Return a defensive clone so callers cannot mutate internal state in-place
        return self._mu_ref.clone()

    @property
    def W_white(self) -> torch.Tensor:
        if not self._frozen or self._w_white is None:
            raise RuntimeError("FrozenWhiteningProjection has not been fitted yet.")
        return self._w_white.clone()

    @property
    def chordal_quantiles(self) -> tuple[float, float, float]:
        if not self._frozen or self._chordal_quantiles is None:
            raise RuntimeError("FrozenWhiteningProjection has not been fitted yet.")
        return self._chordal_quantiles

    @torch.no_grad()
    def fit(self, corpus_residuals: torch.Tensor) -> "FrozenWhiteningProjection":
        """Fit whitening parameters offline once on ``corpus_residuals [N_ref, d_model]`` and freeze."""
        if self._frozen:
            raise RuntimeError(
                "FrozenWhiteningProjection is already frozen; online refitting violates "
                "Theorem 3B (Loewner monotonicity). Create a fresh instance for offline refits."
            )
        h = corpus_residuals.detach().to(device="cpu", dtype=torch.float64)
        if h.ndim != 2:
            raise ValueError(f"Expected 2D [N_ref, d_model] tensor, got shape {tuple(h.shape)}.")
        n_ref, d_in = int(h.shape[0]), int(h.shape[1])
        if n_ref < 4:
            raise ValueError(f"Need at least 4 reference samples, got {n_ref}.")
        if self._r_rogue + self._d_out > d_in:
            raise ValueError(
                f"r_rogue ({self._r_rogue}) + d_out ({self._d_out}) exceeds d_in ({d_in})."
            )
        max_rank = min(n_ref - 1, d_in)
        if self._r_rogue + self._d_out > max_rank:
            raise ValueError(
                f"r_rogue ({self._r_rogue}) + d_out ({self._d_out}) exceeds empirical rank "
                f"min(N_ref - 1, d_in) = {max_rank}."
            )

        mu_ref = h.mean(dim=0)  # (d_in,)
        hc = h - mu_ref.unsqueeze(0)
        cov = (hc.T @ hc) / float(n_ref)
        cov = 0.5 * (cov + cov.T)

        eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov)
        eigvals = torch.flip(eigvals_asc, dims=(0,)).clamp_min(0.0)
        eigvecs = torch.flip(eigvecs_asc, dims=(1,))

        # Deterministic sign canonicalization (largest abs entry positive per column)
        max_abs_idx = eigvecs.abs().argmax(dim=0)
        signs = torch.sign(eigvecs[max_abs_idx, torch.arange(d_in)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        eigvecs = eigvecs * signs.unsqueeze(0)

        start = self._r_rogue
        end = self._r_rogue + self._d_out
        u_sem = eigvecs[:, start:end]  # (d_in, d_out)
        lam_sem = eigvals[start:end]  # (d_out,)

        median_lam = float(torch.median(lam_sem).item())
        eps_white = max(1e-12, self._eta_shrinkage * median_lam)
        inv_sqrt = torch.rsqrt(lam_sem + eps_white)
        w_white = inv_sqrt.unsqueeze(1) * u_sem.T  # (d_out, d_in)

        # Compute empirical 25th / 50th / 75th chordal distance quantiles on whitened ref corpus
        z_ref = self._project_raw(h, mu_ref, w_white, self._eps_norm)
        quantiles = self.calibrate_rff_lengthscales(z_ref)

        object.__setattr__(self, "_d_in", d_in)
        object.__setattr__(self, "_mu_ref", mu_ref.detach().clone())
        object.__setattr__(self, "_w_white", w_white.detach().clone())
        object.__setattr__(self, "_eigvals_all", eigvals.detach().clone())
        object.__setattr__(self, "_eigvals_sem", lam_sem.detach().clone())
        object.__setattr__(self, "_eps_white", float(eps_white))
        object.__setattr__(self, "_chordal_quantiles", quantiles)
        object.__setattr__(self, "_frozen", True)
        return self

    @staticmethod
    def _project_raw(
        h: torch.Tensor,
        mu_ref: torch.Tensor,
        w_white: torch.Tensor,
        eps_norm: float,
    ) -> torch.Tensor:
        h64 = h.to(device=mu_ref.device, dtype=torch.float64)
        centered = h64 - mu_ref
        whitened = centered @ w_white.T
        norms = torch.linalg.vector_norm(whitened, dim=-1, keepdim=True)
        return whitened / (norms + eps_norm)

    @torch.no_grad()
    def transform(self, h: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Project residual vectors ``[..., d_model]`` onto frozen whitened ``S^{d'-1}``."""
        if not self._frozen or self._mu_ref is None or self._w_white is None:
            raise RuntimeError("FrozenWhiteningProjection must be fitted before transform().")
        if h.shape[-1] != self._d_in:
            raise ValueError(f"Expected last dim {self._d_in}, got shape {tuple(h.shape)}.")
        out = self._project_raw(h, self._mu_ref, self._w_white, self._eps_norm)
        return out.to(device=h.device, dtype=dtype)

    def __call__(self, h: torch.Tensor, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return self.transform(h, dtype=dtype)

    @staticmethod
    @torch.no_grad()
    def calibrate_rff_lengthscales(
        z_ref: torch.Tensor,
        quantiles: tuple[float, float, float] = (0.25, 0.50, 0.75),
        max_samples: int = 512,
    ) -> tuple[float, float, float]:
        """Return multi-scale RFF lengthscales anchored to empirical chordal distance quantiles.

        In high-dimensional isotropic spheres ``S^{d'-1}`` (``d' >= 64``), raw pairwise
        chordal quantiles ``(q25, q50, q75)`` concentrate tightly near ``sqrt(2)``
        (``q75 / q25 < 1.35``), which would collapse the multi-scale RBF kernel into a
        single coarse bandwidth. When concentration is detected, anchors genuine short /
        medium / long bandwidths at ``(0.30 * q25, 0.60 * q50, 1.00 * q75)`` — mirroring
        visual ``EFE_Picbreeder``'s ``(0.4, 0.8, 1.4)`` calibrated to the empirical sphere scale.
        """
        z = F.normalize(z_ref.detach().to(device="cpu", dtype=torch.float64), p=2, dim=-1, eps=1e-12)
        n = int(z.shape[0])
        if n > max_samples:
            idx = torch.linspace(0, n - 1, steps=max_samples).long()
            z = z.index_select(0, idx)
            n = int(z.shape[0])
        sim = (z @ z.T).clamp(-1.0, 1.0)
        triu_idx = torch.triu_indices(n, n, offset=1)
        chord_sq = (2.0 - 2.0 * sim[triu_idx[0], triu_idx[1]]).clamp_min(0.0)
        chord = torch.sqrt(chord_sq)
        q_t = torch.tensor(list(quantiles), dtype=torch.float64)
        vals = torch.quantile(chord, q_t).clamp_min(0.05)
        q25, q50, q75 = float(vals[0].item()), float(vals[1].item()), float(vals[2].item())
        if q75 / max(q25, 1e-6) < 1.35:
            return (max(0.10, 0.30 * q25), max(0.20, 0.60 * q50), max(0.30, q75))
        return (q25, q50, q75)

    def compute_isotropy_diagnostics(
        self,
        raw_embeddings: torch.Tensor,
        use_calibrated_lengthscales: bool = True,
    ) -> dict[str, IsotropyDiagnostics]:
        """Compare raw L2 residuals vs. frozen-whitened spherical embeddings."""
        if not self._frozen:
            raise RuntimeError("FrozenWhiteningProjection must be fitted first.")
        ls = self._chordal_quantiles if use_calibrated_lengthscales else (0.4, 0.8, 1.4)
        raw_diag = compute_isotropy_diagnostics(raw_embeddings, lengthscales=ls)
        z_white = self.transform(raw_embeddings, dtype=torch.float64)
        white_diag = compute_isotropy_diagnostics(z_white, lengthscales=ls)
        return {"raw": raw_diag, "whitened": white_diag}

    def state_dict(self) -> dict[str, Any]:
        if not self._frozen:
            raise RuntimeError("Cannot serialize unfitted FrozenWhiteningProjection.")
        return {
            "d_in": self._d_in,
            "d_out": self._d_out,
            "r_rogue": self._r_rogue,
            "eta_shrinkage": self._eta_shrinkage,
            "eps_norm": self._eps_norm,
            "eps_white": self._eps_white,
            "mu_ref": self._mu_ref.clone(),
            "w_white": self._w_white.clone(),
            "eigvals_sem": self._eigvals_sem.clone(),
            "chordal_quantiles": self._chordal_quantiles,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "FrozenWhiteningProjection":
        proj = cls(
            r_rogue=int(state["r_rogue"]),
            d_out=int(state["d_out"]),
            eta_shrinkage=float(state["eta_shrinkage"]),
            eps_norm=float(state["eps_norm"]),
        )
        object.__setattr__(proj, "_d_in", int(state["d_in"]))
        object.__setattr__(proj, "_eps_white", float(state["eps_white"]))
        object.__setattr__(proj, "_mu_ref", state["mu_ref"].detach().cpu().to(torch.float64).clone())
        object.__setattr__(proj, "_w_white", state["w_white"].detach().cpu().to(torch.float64).clone())
        object.__setattr__(
            proj, "_eigvals_sem", state["eigvals_sem"].detach().cpu().to(torch.float64).clone()
        )
        q = state["chordal_quantiles"]
        object.__setattr__(proj, "_chordal_quantiles", (float(q[0]), float(q[1]), float(q[2])))
        object.__setattr__(proj, "_frozen", True)
        return proj

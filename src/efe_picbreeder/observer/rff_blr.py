"""Multi-Scale Random Fourier Feature Bayesian Linear Regression Observer.

Implements the primary exact BALD / Expected Free Energy observer from
RESEARCH_NOTES.md & ARCHITECTURE.md using exact Bayesian linear regression
in the p-dimensional RFF space:

1. Multi-scale RFF map psi: S^{d-1} -> R^p (default p=1024, L={0.4, 0.8, 1.4}):
       psi_l(z) = sqrt(2 / p_l) * cos(Omega_l z + b_l)
       psi(z)   = (1 / sqrt(|L|)) * concat_{l in L} psi_l(z)
   approximating the multi-scale spherical RBF kernel with psi(z)^T psi(z) ~ 1.

2. Exact closed-form BALD mutual information (per output dimension, in nats):
       sigma^2_epi(z_i) = psi(z_i)^T Sigma_t psi(z_i)
       sigma^2_alea(o_i) = sigma^2_0 + alpha_jit * jitter_var(o_i)
       I_t(o_i; theta) = 0.5 * log(1 + sigma^2_epi(z_i) / sigma^2_alea(o_i))

3. Exact rank-M Woodbury online posterior update (float64) with periodic
   Cholesky inversion refresh to prevent numerical drift:
       Lambda_{t+1} = Lambda_t + Psi_S^T R_S^{-1} Psi_S
       Sigma_{t+1}  = Sigma_t - Sigma_t Psi_S^T (R_S + Psi_S Sigma_t Psi_S^T)^{-1} Psi_S Sigma_t
   Since Lambda_{t+1} >= Lambda_t in the Loewner order, Sigma_{t+1} <= Sigma_t
   monotonically, providing exact sufficient-statistic memory in the p-dimensional
   RFF feature space (note: as a finite-rank approximation of rank p, epistemic
   variance undergoes finite-rank saturation once cumulative observations N >= p).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import torch

from efe_picbreeder.observer.base import BaseObserver, ObserverScores, slice_encoded_batch

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


class RffBlrObserver(BaseObserver):
    """Exact Bayesian linear regression observer in the p-dimensional Multi-Scale RFF space."""

    def __init__(
        self,
        embed_dim: int = 384,
        num_features: int = 1024,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 1.0,
        cholesky_refresh_interval: int = 50,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_features <= 0:
            raise ValueError(f"num_features must be positive, got {num_features}")
        if not lengthscales:
            raise ValueError("lengthscales must be non-empty")
        if num_features < len(lengthscales):
            raise ValueError(
                f"num_features ({num_features}) must be >= len(lengthscales) ({len(lengthscales)})"
            )
        if prior_precision <= 0.0:
            raise ValueError(f"prior_precision must be positive, got {prior_precision}")
        if sigma0_sq <= 0.0:
            raise ValueError(f"sigma0_sq must be positive, got {sigma0_sq}")

        self.embed_dim = int(embed_dim)
        self.num_features = int(num_features)
        self.lengthscales = tuple(float(ls) for ls in lengthscales)
        self.prior_precision = float(prior_precision)
        self.sigma0_sq = float(sigma0_sq)
        self.alpha_jit = float(alpha_jit)
        self.cholesky_refresh_interval = int(cholesky_refresh_interval)
        self.seed = int(seed)
        self.device = torch.device(device)

        # Build frozen multi-scale RFF projection parameters in float64
        gen = torch.Generator().manual_seed(self.seed)
        num_scales = len(self.lengthscales)
        base_count = self.num_features // num_scales
        counts = [base_count] * num_scales
        counts[-1] += self.num_features - sum(counts)

        omega_blocks: list[torch.Tensor] = []
        bias_blocks: list[torch.Tensor] = []
        scale_blocks: list[torch.Tensor] = []

        inv_sqrt_l = 1.0 / math.sqrt(num_scales)
        for ls, p_l in zip(self.lengthscales, counts):
            if ls <= 0.0:
                raise ValueError(f"All lengthscales must be positive, got {ls}")
            w = torch.randn((self.embed_dim, p_l), generator=gen, dtype=torch.float64) / ls
            b = torch.rand((p_l,), generator=gen, dtype=torch.float64) * (2.0 * math.pi)
            s = torch.full((p_l,), math.sqrt(2.0 / p_l) * inv_sqrt_l, dtype=torch.float64)
            omega_blocks.append(w)
            bias_blocks.append(b)
            scale_blocks.append(s)

        self.omega = torch.cat(omega_blocks, dim=1).to(self.device)  # (d, p)
        self.bias = torch.cat(bias_blocks, dim=0).to(self.device)    # (p,)
        self.scale = torch.cat(scale_blocks, dim=0).to(self.device)  # (p,)

        # Exact posterior precision Lambda_t and covariance Sigma_t in float64
        eye = torch.eye(self.num_features, dtype=torch.float64, device=self.device)
        self.precision = self.prior_precision * eye
        self.covariance = (1.0 / self.prior_precision) * eye
        self.num_updates: int = 0
        self.num_observations: int = 0

    def features(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Compute multi-scale RFF features psi(z) in float64, shape (B, p)."""
        z = torch.nan_to_num(
            embeddings.to(device=self.device, dtype=torch.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        proj = z @ self.omega + self.bias
        return torch.cos(proj) * self.scale

    def compute_aleatoric(self, batch: EncodedBatch) -> torch.Tensor:
        """Compute OOD-safe heteroscedastic aleatoric variance in float64, shape (B,)."""
        b_size = batch.embeddings.shape[0]
        alea = torch.full(
            (b_size,),
            self.sigma0_sq,
            dtype=torch.float64,
            device=self.device,
        )
        if self.alpha_jit > 0.0 and batch.jitter_var is not None:
            # Map NaN/Inf jitter variance to high penalty (1.0) rather than 0.0 (VC-04)
            jv = torch.nan_to_num(
                batch.jitter_var.to(device=self.device, dtype=torch.float64),
                nan=1.0,
                posinf=1.0,
                neginf=1.0,
            ).clamp_min(0.0)
            alea = alea + self.alpha_jit * jv
        return alea.clamp_min(1e-8)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Compute exact closed-form BALD score I_t(o_i; theta) for a batch."""
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype

        # VC-04: Detect non-finite embeddings or jitter_var so corrupted candidates never win BALD
        valid_mask = torch.isfinite(batch.embeddings.to(device=self.device)).all(dim=-1)
        if batch.jitter_var is not None:
            valid_mask = valid_mask & torch.isfinite(batch.jitter_var.to(device=self.device))

        psi = self.features(batch.embeddings)  # (B, p), float64
        # sigma^2_epi(z_i) = psi_i^T Sigma_t psi_i
        epi = ((psi @ self.covariance) * psi).sum(dim=-1).clamp_min(0.0)
        alea = self.compute_aleatoric(batch)
        bald = 0.5 * torch.log1p(epi / alea)

        if not bool(valid_mask.all().item()):
            epi = torch.where(valid_mask, epi, torch.zeros_like(epi))
            bald = torch.where(valid_mask, bald, torch.full_like(bald, float("-inf")))

        return ObserverScores(
            score=bald.to(device=out_device, dtype=out_dtype),
            epistemic=epi.to(device=out_device, dtype=out_dtype),
            aleatoric=alea.to(device=out_device, dtype=out_dtype),
        )

    @torch.no_grad()
    def refresh_covariance(self) -> None:
        """Recompute Sigma_t = Lambda_t^{-1} via SPD Cholesky with diagonal jitter retry fallback."""
        self.precision = 0.5 * (self.precision + self.precision.T)
        chol, info = torch.linalg.cholesky_ex(self.precision)
        if int(info.item()) != 0:
            eye = torch.eye(self.num_features, dtype=torch.float64, device=self.device)
            jitter = 1e-10
            for _ in range(8):
                cand = self.precision + jitter * eye
                chol, info = torch.linalg.cholesky_ex(cand)
                if int(info.item()) == 0:
                    self.precision = cand
                    break
                jitter *= 10.0
            else:
                eigvals, eigvecs = torch.linalg.eigh(self.precision)
                eigvals = eigvals.clamp_min(1e-8)
                self.precision = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
                self.precision = 0.5 * (self.precision + self.precision.T)
                chol = torch.linalg.cholesky(self.precision)
        cov = torch.cholesky_inverse(chol)
        self.covariance = 0.5 * (cov + cov.T)

    @torch.no_grad()
    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Apply exact rank-M Woodbury update on selected winners O_{S_t}."""
        selected, _ = self._resolve_update_args(batch, selected_indices, generation)
        if selected.embeddings.shape[0] == 0:
            return {
                "rff_trace_cov": float(torch.trace(self.covariance).item()),
                "rff_num_updates": float(self.num_updates),
                "rff_num_observations": float(self.num_observations),
            }

        # Guard against non-finite embeddings or jitter variances poisoning Lambda_t / Sigma_t
        valid_mask = torch.isfinite(selected.embeddings).all(dim=-1)
        if selected.jitter_var is not None:
            valid_mask = valid_mask & torch.isfinite(selected.jitter_var)
        if not bool(valid_mask.all().item()):
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).reshape(-1)
            if valid_idx.numel() == 0:
                return {
                    "rff_trace_cov": float(torch.trace(self.covariance).item()),
                    "rff_num_updates": float(self.num_updates),
                    "rff_num_observations": float(self.num_observations),
                }
            selected = slice_encoded_batch(selected, valid_idx)

        psi = self.features(selected.embeddings)       # (M, p), float64
        r_vec = self.compute_aleatoric(selected)       # (M,), float64

        # Exact precision update: Lambda_{t+1} = Lambda_t + Psi^T R^{-1} Psi
        weighted_psi = psi / r_vec.unsqueeze(-1)
        self.precision = self.precision + psi.T @ weighted_psi
        self.precision = 0.5 * (self.precision + self.precision.T)

        # Exact rank-M Woodbury covariance update via single triangular Cholesky downdate (VC-20):
        # Sigma_{t+1} = Sigma_t - V^T V, where L V = A^T and L L^T = R + Psi A
        a_mat = self.covariance @ psi.T                # (p, M)
        cap = torch.diag(r_vec) + psi @ a_mat          # (M, M)
        cap = 0.5 * (cap + cap.T)
        cap_chol, cap_info = torch.linalg.cholesky_ex(cap)
        refreshed = False
        if int(cap_info.item()) == 0:
            v_mat = torch.linalg.solve_triangular(cap_chol, a_mat.T, upper=False)  # (M, p)
            cov_next = self.covariance - v_mat.T @ v_mat
            cov_next = 0.5 * (cov_next + cov_next.T)
            cov_ok = bool(
                (torch.isfinite(cov_next).all() & (cov_next.diagonal() >= 0.0).all()).item()
            )
            if cov_ok:
                self.covariance = cov_next
            else:
                self.refresh_covariance()
                refreshed = True
        else:
            self.refresh_covariance()
            refreshed = True

        self.num_updates += 1
        self.num_observations += int(psi.shape[0])

        if (
            not refreshed
            and self.cholesky_refresh_interval > 0
            and self.num_updates % self.cholesky_refresh_interval == 0
        ):
            self.refresh_covariance()

        return {
            "rff_trace_cov": float(torch.trace(self.covariance).item()),
            "rff_num_updates": float(self.num_updates),
            "rff_num_observations": float(self.num_observations),
        }

    @torch.no_grad()
    def preseed(self, trivial_batch: EncodedBatch) -> dict[str, float]:
        """Pre-condition Lambda_0 / Sigma_0 on trivial stimuli (blanks, ramps, noise)."""
        return self.update(trivial_batch, selected_indices=None, generation=-1)

    def state_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "num_features": self.num_features,
            "lengthscales": self.lengthscales,
            "prior_precision": self.prior_precision,
            "sigma0_sq": self.sigma0_sq,
            "alpha_jit": self.alpha_jit,
            "cholesky_refresh_interval": self.cholesky_refresh_interval,
            "seed": self.seed,
            "omega": self.omega.detach().cpu(),
            "bias": self.bias.detach().cpu(),
            "scale": self.scale.detach().cpu(),
            "precision": self.precision.detach().cpu(),
            "covariance": self.covariance.detach().cpu(),
            "num_updates": self.num_updates,
            "num_observations": self.num_observations,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.embed_dim = int(state["embed_dim"])
        self.num_features = int(state["num_features"])
        self.lengthscales = tuple(float(ls) for ls in state["lengthscales"])
        self.prior_precision = float(state["prior_precision"])
        self.sigma0_sq = float(state["sigma0_sq"])
        self.alpha_jit = float(state["alpha_jit"])
        self.cholesky_refresh_interval = int(state["cholesky_refresh_interval"])
        self.seed = int(state["seed"])
        self.omega = state["omega"].to(device=self.device, dtype=torch.float64)
        self.bias = state["bias"].to(device=self.device, dtype=torch.float64)
        self.scale = state["scale"].to(device=self.device, dtype=torch.float64)
        self.precision = state["precision"].to(device=self.device, dtype=torch.float64)
        self.covariance = state["covariance"].to(device=self.device, dtype=torch.float64)
        self.num_updates = int(state["num_updates"])
        self.num_observations = int(state["num_observations"])

r"""Exact-kernel Gaussian-process observer over the winner archive.

This is the kernel (function-space) counterpart of :class:`RffBlrObserver`. The RFF observer
approximates the multi-scale RBF kernel

.. math::

    k(z, z') = \frac{1}{|L|} \sum_{\ell \in L} \exp\!\left(-\frac{\|z - z'\|_2^2}{2 \ell^2}\right),

with $p$ random features and a weight prior $w \sim \mathcal{N}(0, \lambda^{-1} I_p)$, so its
implied prior over $f(z) = \psi(z)^\top w$ has covariance $\lambda^{-1} k(z, z')$. Here the same
prior is used without the feature approximation. With archive inputs $Z_N$, per-observation noise
$r_i = \sigma_0^2 + \alpha_{\mathrm{jit}}\, \mathrm{jitter}(o_i)$ (the same noise model the RFF
update uses) and $A = \lambda^{-1} K_{NN} + \operatorname{diag}(r)$, the epistemic variance is

.. math::

    \sigma^2_{\mathrm{epi}}(z) = \lambda^{-1} k(z, z)
        - \lambda^{-2} k_N(z)^\top A^{-1} k_N(z),

and the score is the same BALD quantity
$I(z) = \tfrac{1}{2} \log(1 + \sigma^2_{\mathrm{epi}}(z) / \sigma^2_{\mathrm{alea}}(o))$.

$A = L L^\top$ is kept as a lower Cholesky factor that is extended block-wise on each update:
for new inputs with cross block $A_{12}$ and diagonal block $A_{22}$,
$B = L^{-1} A_{12}$ and $C = \operatorname{chol}(A_{22} - B^\top B)$ give
$L_{\mathrm{new}} = \begin{pmatrix} L & 0 \\ B^\top & C \end{pmatrix}$.
Memory is $O(N^2)$ and an update with $M$ winners costs $O(N^2 M)$.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import torch

from efe_picbreeder.observer.base import BaseObserver, ObserverScores, slice_encoded_batch

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


def multiscale_rbf_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    lengthscales: Sequence[float],
) -> torch.Tensor:
    r"""Multi-scale RBF Gram matrix $k(x_i, y_j)$ in float64, shape ``(N_x, N_y)``."""
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    sq = (
        x64.pow(2).sum(dim=-1, keepdim=True)
        + y64.pow(2).sum(dim=-1).unsqueeze(0)
        - 2.0 * (x64 @ y64.T)
    ).clamp_min(0.0)  # (N_x, N_y)
    k = torch.zeros_like(sq)
    for ls in lengthscales:
        k = k + torch.exp(-sq / (2.0 * float(ls) ** 2))
    return k / float(len(lengthscales))


class ExactGpObserver(BaseObserver):
    """Exact GP posterior over all assimilated winners, with the RFF-BLR prior and noise model."""

    def __init__(
        self,
        embed_dim: int = 384,
        lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
        prior_precision: float = 1.0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 1.0,
        device: str | torch.device = "cpu",
        chol_jitter: float = 1e-10,
    ) -> None:
        if not lengthscales or any(float(ls) <= 0.0 for ls in lengthscales):
            raise ValueError(f"lengthscales must be non-empty and positive, got {lengthscales}")
        if prior_precision <= 0.0:
            raise ValueError(f"prior_precision must be positive, got {prior_precision}")
        if sigma0_sq <= 0.0:
            raise ValueError(f"sigma0_sq must be positive, got {sigma0_sq}")
        self.embed_dim = int(embed_dim)
        self.lengthscales = tuple(float(ls) for ls in lengthscales)
        self.prior_precision = float(prior_precision)
        self.sigma0_sq = float(sigma0_sq)
        self.alpha_jit = float(alpha_jit)
        self.device = torch.device(device)
        self.chol_jitter = float(chol_jitter)

        self.inputs = torch.empty((0, self.embed_dim), dtype=torch.float64, device=self.device)  # (N, d)
        self.noise = torch.empty((0,), dtype=torch.float64, device=self.device)  # (N,)
        self.chol = torch.empty((0, 0), dtype=torch.float64, device=self.device)  # (N, N) lower
        self.num_updates: int = 0

    @property
    def num_observations(self) -> int:
        return int(self.inputs.shape[0])

    def _clean(self, embeddings: torch.Tensor) -> torch.Tensor:
        return torch.nan_to_num(
            embeddings.to(device=self.device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
        )

    def _kernel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Prior function covariance $\\lambda^{-1} k(x, y)$."""
        return multiscale_rbf_kernel(x, y, self.lengthscales) / self.prior_precision

    def compute_aleatoric(self, batch: EncodedBatch) -> torch.Tensor:
        r"""$\sigma^2_0 + \alpha_{\mathrm{jit}}\,\mathrm{jitter}$, identical to :class:`RffBlrObserver`."""
        b_size = batch.embeddings.shape[0]
        alea = torch.full((b_size,), self.sigma0_sq, dtype=torch.float64, device=self.device)
        if self.alpha_jit > 0.0 and batch.jitter_var is not None:
            jv = torch.nan_to_num(
                batch.jitter_var.to(device=self.device, dtype=torch.float64), nan=1.0, posinf=1.0, neginf=1.0
            ).clamp_min(0.0)
            alea = alea + self.alpha_jit * jv
        return alea.clamp_min(1e-8)

    @torch.no_grad()
    def epistemic_variance(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Exact posterior variance of $f$ at ``embeddings``, shape ``(B,)``."""
        z = self._clean(embeddings)  # (B, d)
        prior_var = torch.full((z.shape[0],), 1.0 / self.prior_precision, dtype=torch.float64, device=self.device)
        if self.num_observations == 0:
            return prior_var
        k_nq = self._kernel(self.inputs, z)  # (N, B)
        v = torch.linalg.solve_triangular(self.chol, k_nq, upper=False)  # (N, B)
        return (prior_var - v.pow(2).sum(dim=0)).clamp_min(0.0)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """BALD $\\tfrac12 \\log(1 + \\sigma^2_{\\mathrm{epi}} / \\sigma^2_{\\mathrm{alea}})$ per candidate."""
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype
        valid = torch.isfinite(batch.embeddings.to(device=self.device)).all(dim=-1)
        if batch.jitter_var is not None:
            valid = valid & torch.isfinite(batch.jitter_var.to(device=self.device))
        epi = self.epistemic_variance(batch.embeddings)
        alea = self.compute_aleatoric(batch)
        bald = 0.5 * torch.log1p(epi / alea)
        if not bool(valid.all().item()):
            epi = torch.where(valid, epi, torch.zeros_like(epi))
            bald = torch.where(valid, bald, torch.full_like(bald, float("-inf")))
        return ObserverScores(
            score=bald.to(device=out_device, dtype=out_dtype),
            epistemic=epi.to(device=out_device, dtype=out_dtype),
            aleatoric=alea.to(device=out_device, dtype=out_dtype),
        )

    def _stats(self) -> dict[str, float]:
        return {
            "gp_num_observations": float(self.num_observations),
            "gp_num_updates": float(self.num_updates),
        }

    @torch.no_grad()
    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Append the selected winners to the archive and extend the Cholesky factor."""
        selected, _ = self._resolve_update_args(batch, selected_indices, generation)
        if selected.embeddings.shape[0] == 0:
            return self._stats()
        valid = torch.isfinite(selected.embeddings).all(dim=-1)
        if selected.jitter_var is not None:
            valid = valid & torch.isfinite(selected.jitter_var)
        if not bool(valid.all().item()):
            idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
            if idx.numel() == 0:
                return self._stats()
            selected = slice_encoded_batch(selected, idx)

        z_new = self._clean(selected.embeddings)  # (M, d)
        r_new = self.compute_aleatoric(selected)  # (M,)
        a22 = self._kernel(z_new, z_new) + torch.diag(r_new)  # (M, M)
        a22 = 0.5 * (a22 + a22.T)
        n = self.num_observations
        if n == 0:
            b_mat = torch.empty((0, z_new.shape[0]), dtype=torch.float64, device=self.device)
            schur = a22
        else:
            a12 = self._kernel(self.inputs, z_new)  # (N, M)
            b_mat = torch.linalg.solve_triangular(self.chol, a12, upper=False)  # (N, M)
            schur = a22 - b_mat.T @ b_mat
            schur = 0.5 * (schur + schur.T)
        c_mat = self._chol_with_jitter(schur)  # (M, M)

        m = z_new.shape[0]
        new_chol = torch.zeros((n + m, n + m), dtype=torch.float64, device=self.device)
        if n > 0:
            new_chol[:n, :n] = self.chol
            new_chol[n:, :n] = b_mat.T
        new_chol[n:, n:] = c_mat
        self.chol = new_chol
        self.inputs = torch.cat([self.inputs, z_new], dim=0)
        self.noise = torch.cat([self.noise, r_new], dim=0)
        self.num_updates += 1
        return self._stats()

    def _chol_with_jitter(self, mat: torch.Tensor) -> torch.Tensor:
        chol, info = torch.linalg.cholesky_ex(mat)
        if int(info.item()) == 0:
            return chol
        eye = torch.eye(mat.shape[0], dtype=torch.float64, device=self.device)
        jitter = self.chol_jitter
        for _ in range(10):
            chol, info = torch.linalg.cholesky_ex(mat + jitter * eye)
            if int(info.item()) == 0:
                return chol
            jitter *= 10.0
        raise RuntimeError("ExactGpObserver: Schur complement is not positive definite after jitter retries")

    @torch.no_grad()
    def preseed(self, trivial_batch: EncodedBatch) -> dict[str, float]:
        """Condition on trivial stimuli, as :meth:`RffBlrObserver.preseed` does."""
        return self.update(trivial_batch, selected_indices=None, generation=-1)

    def state_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "lengthscales": self.lengthscales,
            "prior_precision": self.prior_precision,
            "sigma0_sq": self.sigma0_sq,
            "alpha_jit": self.alpha_jit,
            "inputs": self.inputs.detach().cpu(),
            "noise": self.noise.detach().cpu(),
            "chol": self.chol.detach().cpu(),
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.embed_dim = int(state["embed_dim"])
        self.lengthscales = tuple(float(ls) for ls in state["lengthscales"])
        self.prior_precision = float(state["prior_precision"])
        self.sigma0_sq = float(state["sigma0_sq"])
        self.alpha_jit = float(state["alpha_jit"])
        self.inputs = state["inputs"].to(device=self.device, dtype=torch.float64)
        self.noise = state["noise"].to(device=self.device, dtype=torch.float64)
        self.chol = state["chol"].to(device=self.device, dtype=torch.float64)
        self.num_updates = int(state["num_updates"])

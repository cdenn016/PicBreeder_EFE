"""Baseline observers for Phase 4 controlled ablations.

Provides:
- ``RandomObserver``: Uniform neutral drift floor (all scores zero).
- ``KnnNoveltyObserver``: ASAL-style / pixel-space k-NN distance novelty search.
- ``PixelSurprisalObserver``: Static (or online) pixel reconstruction-error surprisal
  without epistemic/aleatoric uncertainty separation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.observer.base import BaseObserver, ObserverScores
from efe_picbreeder.observer.replay import StratifiedReplayBuffer

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


class RandomObserver(BaseObserver):
    """Baseline: Uniform random parent selection (returns zero scores)."""

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        b_size = batch.embeddings.shape[0]
        zeros = torch.zeros(
            (b_size,),
            device=batch.embeddings.device,
            dtype=batch.embeddings.dtype,
        )
        return ObserverScores(score=zeros, epistemic=zeros.clone(), aleatoric=zeros.clone())

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


class KnnNoveltyObserver(BaseObserver):
    """Baseline: k-NN novelty search in frozen perceptual or pixel space (ASAL-style).

    Scores each candidate by its mean cosine (or Euclidean) distance to the
    ``k`` nearest neighbors in ``archive U current_batch`` (excluding self).
    """

    def __init__(
        self,
        k: int = 15,
        metric: str = "cosine",
        max_archive_size: int = 10_000,
        seed: int = 0,
    ) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if metric not in ("cosine", "l2"):
            raise ValueError(f"metric must be 'cosine' or 'l2', got {metric!r}")
        self.k = int(k)
        self.metric = metric
        self.archive = StratifiedReplayBuffer(max_size=max_archive_size, seed=seed)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        z = batch.embeddings
        device = z.device
        dtype = z.dtype
        b_size = z.shape[0]

        z_raw = z.to(dtype=torch.float32)
        valid_z = torch.isfinite(z_raw).all(dim=-1)
        z_f = torch.where(valid_z.unsqueeze(-1), z_raw, torch.zeros_like(z_raw))

        if len(self.archive) > 0:
            arch = self.archive.all_embeddings(device=device).to(dtype=torch.float32)
            valid_arch = torch.isfinite(arch).all(dim=-1)
            arch_clean = torch.where(valid_arch.unsqueeze(-1), arch, torch.zeros_like(arch))
            pool = torch.cat([z_f, arch_clean], dim=0)  # (B + N_arch, d)
            valid_pool = torch.cat([valid_z, valid_arch], dim=0)
        else:
            pool = z_f
            valid_pool = valid_z

        if self.metric == "cosine":
            z_norm = z_f / z_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            pool_norm = pool / pool.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dists = (1.0 - z_norm @ pool_norm.T).clamp_min(0.0)
        else:
            dists = torch.cdist(z_f, pool, p=2)

        # Mask exact self-distance along the first B columns and any non-finite pool columns
        diag_idx = torch.arange(b_size, device=device)
        dists[diag_idx, diag_idx] = float("inf")
        if not bool(valid_pool.all().item()):
            dists[:, ~valid_pool] = float("inf")

        n_valid_pool = int(valid_pool.sum().item())
        n_neighbors = min(self.k, max(0, n_valid_pool - 1))
        if n_neighbors <= 0:
            novelty = torch.zeros((b_size,), device=device, dtype=torch.float32)
        else:
            knn_dists, _ = torch.topk(dists, k=n_neighbors, dim=-1, largest=False)
            knn_dists = torch.where(torch.isfinite(knn_dists), knn_dists, torch.zeros_like(knn_dists))
            novelty = knn_dists.mean(dim=-1)

        if not bool(valid_z.all().item()):
            score_f = torch.where(valid_z, novelty, torch.full_like(novelty, float("-inf")))
            epi_f = torch.where(valid_z, novelty, torch.zeros_like(novelty))
        else:
            score_f = novelty
            epi_f = novelty.clone()

        zeros = torch.zeros((b_size,), device=device, dtype=dtype)
        return ObserverScores(
            score=score_f.to(dtype=dtype),
            epistemic=epi_f.to(dtype=dtype),
            aleatoric=zeros,
        )

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        selected, gen_idx = self._resolve_update_args(batch, selected_indices, generation)
        self.archive.add(selected.embeddings, generation=gen_idx)
        return {"knn_archive_size": float(len(self.archive))}

    def state_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "metric": self.metric,
            "archive": self.archive.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.k = int(state["k"])
        self.metric = str(state["metric"])
        self.archive.load_state_dict(state["archive"])


class JitterMatchedKnnObserver(KnnNoveltyObserver):
    r"""k-NN novelty divided by the aleatoric jitter term the EFE score uses.

    The EFE observers score $\tfrac12 \log(1 + \sigma^2_{\mathrm{epi}} / \sigma^2_{\mathrm{alea}})$ with
    $\sigma^2_{\mathrm{alea}}(o) = \sigma_0^2 + \alpha_{\mathrm{jit}}\, \mathrm{jitter}(o)$. This control
    keeps the ASAL k-NN novelty $n_k(z)$ as the numerator and applies the same divisor,

    .. math::

        s(o) = \frac{n_k(z)}{\sigma_0^2 + \alpha_{\mathrm{jit}}\, \mathrm{jitter}(o)},

    so a jitter comparison against the EFE selector no longer favors EFE by construction. The
    archive and neighbor search are those of :class:`KnnNoveltyObserver`. Without ``jitter_var``
    (jitter views disabled) the divisor is the constant $\sigma_0^2$ and the ranking equals plain k-NN.
    """

    def __init__(
        self,
        k: int = 15,
        metric: str = "cosine",
        max_archive_size: int = 10_000,
        seed: int = 0,
        sigma0_sq: float = 0.05,
        alpha_jit: float = 2.0,
    ) -> None:
        super().__init__(k=k, metric=metric, max_archive_size=max_archive_size, seed=seed)
        if sigma0_sq <= 0.0:
            raise ValueError(f"sigma0_sq must be positive, got {sigma0_sq}")
        self.sigma0_sq = float(sigma0_sq)
        self.alpha_jit = float(alpha_jit)

    def compute_aleatoric(self, batch: EncodedBatch) -> torch.Tensor:
        """Aleatoric divisor in float64, shape ``(B,)``; non-finite jitter maps to 1.0 as in RFF-BLR."""
        b_size = batch.embeddings.shape[0]
        alea = torch.full((b_size,), self.sigma0_sq, dtype=torch.float64, device=batch.embeddings.device)
        if self.alpha_jit > 0.0 and batch.jitter_var is not None:
            jv = torch.nan_to_num(
                batch.jitter_var.to(device=alea.device, dtype=torch.float64), nan=1.0, posinf=1.0, neginf=1.0
            ).clamp_min(0.0)
            alea = alea + self.alpha_jit * jv
        return alea.clamp_min(1e-8)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        base = super().score(batch)
        alea = self.compute_aleatoric(batch)  # (B,)
        novelty = base.epistemic.to(dtype=torch.float64)  # (B,)
        score = novelty / alea
        finite_in = torch.isfinite(base.score.to(dtype=torch.float64))
        score = torch.where(finite_in, score, torch.full_like(score, float("-inf")))
        dtype = base.score.dtype
        return ObserverScores(score=score.to(dtype=dtype), epistemic=base.epistemic, aleatoric=alea.to(dtype=dtype))

    def state_dict(self) -> dict[str, Any]:
        out = super().state_dict()
        out["sigma0_sq"] = self.sigma0_sq
        out["alpha_jit"] = self.alpha_jit
        return out

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.sigma0_sq = float(state.get("sigma0_sq", self.sigma0_sq))
        self.alpha_jit = float(state.get("alpha_jit", self.alpha_jit))


def _infer_spatial_side(embed_dim: int) -> int | None:
    """Return spatial side ``S`` if ``embed_dim == 3 * S * S`` with ``S >= 4``, else ``None``."""
    if embed_dim <= 0 or embed_dim % 3 != 0:
        return None
    pixels = embed_dim // 3
    side = math.isqrt(pixels)
    if side >= 4 and 3 * side * side == embed_dim:
        return side
    return None


def _spatial_multiscale_prediction(x: torch.Tensor, side: int) -> torch.Tensor:
    """Compute multi-scale low-pass patch prediction for flattened ``(B, 3 * S * S)`` pixels.

    Reconstructs constant/solid images with exact zero error, smooth gradients with
    minimal residual, and incompressible high-frequency/IID white noise with high MSE.
    """
    img = x.reshape(x.shape[0], 3, side, side)
    low2 = F.interpolate(
        F.avg_pool2d(img, kernel_size=2, stride=2),
        size=(side, side),
        mode="bilinear",
        align_corners=False,
    )
    if side >= 8:
        low4 = F.interpolate(
            F.avg_pool2d(img, kernel_size=4, stride=4),
            size=(side, side),
            mode="bilinear",
            align_corners=False,
        )
        pred = 0.5 * (low2 + low4)
    else:
        pred = low2
    return pred.reshape(x.shape[0], -1)


class PixelSurprisalObserver(BaseObserver):
    """Baseline: Pixel-space reconstruction-error surprisal without epistemic/aleatoric split.

    For RGB pixel inputs (``embed_dim == 3 * S * S`` with ``S >= 4``), decomposes each
    image around a multi-scale spatial patch prediction ``x_low`` so uniform solid
    images (black, gray, white) have exact zero residual while incompressible IID noise
    retains high surprisal:
      - When ``static=True``, scores pure multi-scale spatial patch prediction residual
        ``||x - x_low||^2``.
      - When ``static=False`` (default), trains an online bottleneck autoencoder on the
        spatial residual ``x_res = x - x_low`` so repeated patterns become predictable
        while novel high-frequency structure and IID noise remain high-surprisal.
    For non-spatial 1D vectors (e.g. unit-test embeddings), applies the bottleneck
    autoencoder directly to ``x``.
    """

    def __init__(
        self,
        embed_dim: int = 3072,
        bottleneck_dim: int = 32,
        static: bool = False,
        lr: float = 1e-3,
        update_steps: int = 5,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        if bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
        self.embed_dim = int(embed_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.static = bool(static)
        self.lr = float(lr)
        self.update_steps = int(update_steps)
        self.device = torch.device(device)
        self._spatial_side = _infer_spatial_side(self.embed_dim)

        gen = torch.Generator().manual_seed(seed)
        use_bias = self._spatial_side is None
        enc = nn.Linear(self.embed_dim, self.bottleneck_dim, bias=use_bias)
        dec = nn.Linear(self.bottleneck_dim, self.embed_dim, bias=use_bias)
        with torch.no_grad():
            nn.init.orthogonal_(enc.weight, gain=math.sqrt(2.0), generator=gen)
            if enc.bias is not None:
                nn.init.zeros_(enc.bias)
            # Small initial decoder gain on spatial residuals keeps step-0 MSE aligned
            # with true multi-scale spatial surprisal while preserving non-zero gradients
            dec_gain = 0.1 if self._spatial_side is not None else 1.0
            nn.init.orthogonal_(dec.weight, gain=dec_gain, generator=gen)
            if dec.bias is not None:
                nn.init.zeros_(dec.bias)

        self.autoencoder = nn.Sequential(enc, nn.GELU(), dec).to(self.device)
        if self.static:
            for p in self.autoencoder.parameters():
                p.requires_grad_(False)
            self.optimizer: torch.optim.Optimizer | None = None
        else:
            self.optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=self.lr)

    def _reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        if self._spatial_side is not None:
            base_pred = _spatial_multiscale_prediction(x, self._spatial_side)
            if self.static:
                return base_pred
            return base_pred + self.autoencoder(x - base_pred)
        return self.autoencoder(x)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype
        x_raw = batch.embeddings.to(device=self.device, dtype=torch.float32)
        valid_mask = torch.isfinite(x_raw).all(dim=-1)
        x = torch.where(valid_mask.unsqueeze(-1), x_raw, torch.zeros_like(x_raw))

        self.autoencoder.eval()
        recon = self._reconstruct(x)
        mse = ((x - recon) ** 2).mean(dim=-1)

        if not bool(valid_mask.all().item()):
            score_out = torch.where(valid_mask, mse, torch.full_like(mse, float("-inf")))
            epi_out = torch.where(valid_mask, mse, torch.zeros_like(mse))
        else:
            score_out = mse
            epi_out = mse.clone()

        zeros = torch.zeros_like(mse)
        return ObserverScores(
            score=score_out.to(device=out_device, dtype=out_dtype),
            epistemic=epi_out.to(device=out_device, dtype=out_dtype),
            aleatoric=zeros.to(device=out_device, dtype=out_dtype),
        )

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        if self.static or self.optimizer is None:
            return {"surprisal_loss": 0.0}

        selected, _ = self._resolve_update_args(batch, selected_indices, generation)
        if selected.embeddings.shape[0] == 0:
            return {"surprisal_loss": 0.0}

        x_raw = selected.embeddings.detach().to(device=self.device, dtype=torch.float32)
        valid_mask = torch.isfinite(x_raw).all(dim=-1)
        x = x_raw[valid_mask]
        if x.shape[0] == 0:
            return {"surprisal_loss": 0.0}

        self.autoencoder.train()
        base_pred = (
            _spatial_multiscale_prediction(x, self._spatial_side)
            if self._spatial_side is not None
            else None
        )
        x_target = (x - base_pred) if base_pred is not None else x

        total_loss = 0.0
        steps_applied = 0
        for _ in range(self.update_steps):
            self.optimizer.zero_grad(set_to_none=True)
            recon_part = self.autoencoder(x_target)
            loss = ((x_target - recon_part) ** 2).mean()
            if not bool(torch.isfinite(loss).item()):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.autoencoder.parameters(), max_norm=10.0)
            self.optimizer.step()
            total_loss += float(loss.item())
            steps_applied += 1

        return {"surprisal_loss": total_loss / max(1, steps_applied)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "autoencoder": self.autoencoder.state_dict(),
            "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
            "static": self.static,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.autoencoder.load_state_dict(state["autoencoder"])
        if self.optimizer is not None and state.get("optimizer") is not None:
            self.optimizer.load_state_dict(state["optimizer"])

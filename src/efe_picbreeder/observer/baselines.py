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

        z_f = z.to(dtype=torch.float32)
        if len(self.archive) > 0:
            arch = self.archive.all_embeddings(device=device).to(dtype=torch.float32)
            pool = torch.cat([z_f, arch], dim=0)  # (B + N_arch, d)
        else:
            pool = z_f

        if self.metric == "cosine":
            z_norm = z_f / z_f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            pool_norm = pool / pool.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            dists = (1.0 - z_norm @ pool_norm.T).clamp_min(0.0)
        else:
            dists = torch.cdist(z_f, pool, p=2)

        # Mask exact self-distance along the first B columns
        diag_idx = torch.arange(b_size, device=device)
        dists[diag_idx, diag_idx] = float("inf")

        n_neighbors = min(self.k, pool.shape[0] - 1)
        if n_neighbors <= 0:
            novelty = torch.zeros((b_size,), device=device, dtype=torch.float32)
        else:
            knn_dists, _ = torch.topk(dists, k=n_neighbors, dim=-1, largest=False)
            novelty = knn_dists.mean(dim=-1)

        zeros = torch.zeros((b_size,), device=device, dtype=dtype)
        novelty_out = novelty.to(dtype=dtype)
        return ObserverScores(score=novelty_out, epistemic=novelty_out.clone(), aleatoric=zeros)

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


class PixelSurprisalObserver(BaseObserver):
    """Baseline: Reconstruction-error surprisal via a bottleneck autoencoder.

    Scores candidates by raw MSE reconstruction error ``||x - dec(enc(x))||^2``
    without epistemic vs. aleatoric decomposition. When ``static=True`` (default),
    acts as a fixed static pixel surprisal critic; when ``static=False``, updates
    online via SGD on selected winners.
    """

    def __init__(
        self,
        embed_dim: int = 3072,
        bottleneck_dim: int = 32,
        static: bool = True,
        lr: float = 1e-3,
        update_steps: int = 5,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.static = bool(static)
        self.lr = float(lr)
        self.update_steps = int(update_steps)
        self.device = torch.device(device)

        gen = torch.Generator().manual_seed(seed)
        enc = nn.Linear(self.embed_dim, self.bottleneck_dim)
        dec = nn.Linear(self.bottleneck_dim, self.embed_dim)
        with torch.no_grad():
            nn.init.orthogonal_(enc.weight, gain=math.sqrt(2.0), generator=gen)
            nn.init.zeros_(enc.bias)
            nn.init.orthogonal_(dec.weight, gain=1.0, generator=gen)
            nn.init.zeros_(dec.bias)

        self.autoencoder = nn.Sequential(enc, nn.GELU(), dec).to(self.device)
        if self.static:
            for p in self.autoencoder.parameters():
                p.requires_grad_(False)
            self.optimizer: torch.optim.Optimizer | None = None
        else:
            self.optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=self.lr)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        out_device = batch.embeddings.device
        out_dtype = batch.embeddings.dtype
        x = batch.embeddings.to(device=self.device, dtype=torch.float32)

        self.autoencoder.eval()
        recon = self.autoencoder(x)
        mse = ((x - recon) ** 2).mean(dim=-1)

        zeros = torch.zeros_like(mse)
        return ObserverScores(
            score=mse.to(device=out_device, dtype=out_dtype),
            epistemic=mse.to(device=out_device, dtype=out_dtype),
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

        x = selected.embeddings.detach().to(device=self.device, dtype=torch.float32)
        self.autoencoder.train()
        total_loss = 0.0
        for _ in range(self.update_steps):
            self.optimizer.zero_grad(set_to_none=True)
            recon = self.autoencoder(x)
            loss = ((x - recon) ** 2).mean()
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.item())

        return {"surprisal_loss": total_loss / max(1, self.update_steps)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "autoencoder": self.autoencoder.state_dict(),
            "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.autoencoder.load_state_dict(state["autoencoder"])
        if self.optimizer is not None and state["optimizer"] is not None:
            self.optimizer.load_state_dict(state["optimizer"])

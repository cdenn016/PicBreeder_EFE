"""Stratified reservoir-sampled Archive & Replay Buffer.

Prevents catastrophic forgetting and evolutionary limit cycles in online neural
observers by maintaining uniform historical coverage over all past winners via
Algorithm R reservoir sampling (capacity B_max = 10,000) and constructing
stratified mini-batches mixing 50% newly selected winners O_{S_t} with 50%
uniform archive samples.
"""

from __future__ import annotations

import random
from typing import Any

import torch


class StratifiedReplayBuffer:
    """Reservoir-sampled archive with 50/50 stratified mini-batch sampling."""

    def __init__(
        self,
        max_size: int = 10_000,
        seed: int = 0,
    ) -> None:
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = max_size
        self._rng = random.Random(seed)
        self._torch_gen = torch.Generator().manual_seed(seed)

        self._embeddings: torch.Tensor | None = None
        self._view_embeddings: torch.Tensor | None = None
        self._generations: torch.Tensor | None = None
        self._size: int = 0
        self._total_seen: int = 0

    def __len__(self) -> int:
        return self._size

    @property
    def total_seen(self) -> int:
        return self._total_seen

    def _init_storage(
        self,
        embed_dim: int,
        view_shape: tuple[int, int] | None,
        dtype: torch.dtype,
    ) -> None:
        self._embeddings = torch.empty((self.max_size, embed_dim), dtype=dtype)
        self._generations = torch.empty((self.max_size,), dtype=torch.long)
        if view_shape is not None:
            num_views, view_dim = view_shape
            self._view_embeddings = torch.empty(
                (self.max_size, num_views, view_dim),
                dtype=dtype,
            )

    def add(
        self,
        embeddings: torch.Tensor,
        view_embeddings: torch.Tensor | None = None,
        generation: int = 0,
    ) -> None:
        """Add winner embeddings (B, d) using exact Algorithm R reservoir sampling."""
        emb_cpu = embeddings.detach().to(device="cpu")
        if emb_cpu.ndim != 2:
            raise ValueError(f"Expected 2D embeddings (B, d), got {tuple(emb_cpu.shape)}")
        batch_n, embed_dim = emb_cpu.shape
        if batch_n == 0:
            return

        views_cpu = (
            view_embeddings.detach().to(device="cpu")
            if view_embeddings is not None
            else None
        )

        # VC-05: Filter out non-finite rows so NaN/Inf embeddings never poison the archive
        valid_mask = torch.isfinite(emb_cpu).all(dim=-1)
        if views_cpu is not None:
            valid_mask = valid_mask & torch.isfinite(views_cpu).reshape(batch_n, -1).all(dim=-1)
        if not bool(valid_mask.all().item()):
            emb_cpu = emb_cpu[valid_mask]
            if views_cpu is not None:
                views_cpu = views_cpu[valid_mask]
            batch_n = int(emb_cpu.shape[0])
            if batch_n == 0:
                return

        if self._embeddings is None:
            view_shape = (
                (int(views_cpu.shape[1]), int(views_cpu.shape[2]))
                if views_cpu is not None
                else None
            )
            self._init_storage(embed_dim, view_shape, emb_cpu.dtype)
        elif views_cpu is not None and self._view_embeddings is None:
            # Lazily allocate view buffer if views appear later
            num_views, view_dim = int(views_cpu.shape[1]), int(views_cpu.shape[2])
            self._view_embeddings = self._embeddings.unsqueeze(1).repeat(1, num_views, 1)

        assert self._embeddings is not None and self._generations is not None

        for i in range(batch_n):
            self._total_seen += 1
            if self._size < self.max_size:
                slot = self._size
                self._size += 1
            else:
                slot = self._rng.randint(0, self._total_seen - 1)
                if slot >= self.max_size:
                    continue

            self._embeddings[slot] = emb_cpu[i]
            self._generations[slot] = generation
            if self._view_embeddings is not None:
                if views_cpu is not None:
                    self._view_embeddings[slot] = views_cpu[i]
                else:
                    self._view_embeddings[slot] = emb_cpu[i].unsqueeze(0).expand_as(
                        self._view_embeddings[slot]
                    )

    def all_embeddings(self, device: torch.device | str | None = None) -> torch.Tensor:
        """Return all stored embeddings of shape (len(self), d)."""
        if self._size == 0 or self._embeddings is None:
            return torch.empty((0, 0), device=device)
        out = self._embeddings[: self._size]
        return out.to(device=device) if device is not None else out

    def all_generations(self) -> torch.Tensor:
        """Return stored generation indices of shape (len(self),)."""
        if self._size == 0 or self._generations is None:
            return torch.empty((0,), dtype=torch.long)
        return self._generations[: self._size]

    def sample_stratified(
        self,
        new_embeddings: torch.Tensor,
        new_view_embeddings: torch.Tensor | None = None,
        batch_size: int = 32,
        new_fraction: float = 0.5,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Construct a stratified mini-batch mixing new winners and archive samples.

        Args:
            new_embeddings: Current generation's selected winners O_{S_t}, shape (M, d).
            new_view_embeddings: Optional jittered views of O_{S_t}, shape (M, V, d).
            batch_size: Total mini-batch size.
            new_fraction: Target fraction of new winners in the mini-batch (default 0.5).
            device: Target tensor device.

        Returns:
            ``(batch_embeddings, batch_view_embeddings)`` where ``batch_view_embeddings``
            is ``None`` if neither new winners nor archive contain views.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        target_device = device if device is not None else new_embeddings.device
        new_cpu = new_embeddings.detach().to(device="cpu")
        n_new_avail = new_cpu.shape[0]
        if n_new_avail == 0:
            raise ValueError("new_embeddings must be non-empty")

        new_views_cpu = (
            new_view_embeddings.detach().to(device="cpu")
            if new_view_embeddings is not None
            else None
        )

        if self._size == 0 or self._embeddings is None or new_fraction >= 1.0:
            idx_new = torch.randint(0, n_new_avail, (batch_size,), generator=self._torch_gen)
            emb_out = new_cpu.index_select(0, idx_new).to(target_device)
            views_out = (
                new_views_cpu.index_select(0, idx_new).to(target_device)
                if new_views_cpu is not None
                else None
            )
            return emb_out, views_out

        n_new = max(1, min(batch_size - 1, int(round(batch_size * new_fraction))))
        n_old = batch_size - n_new

        idx_new = torch.randint(0, n_new_avail, (n_new,), generator=self._torch_gen)
        idx_old = torch.randint(0, self._size, (n_old,), generator=self._torch_gen)

        emb_new = new_cpu.index_select(0, idx_new)
        emb_old = self._embeddings.index_select(0, idx_old)
        emb_out = torch.cat([emb_new, emb_old], dim=0).to(target_device)

        views_out: torch.Tensor | None = None
        if new_views_cpu is not None and self._view_embeddings is not None:
            v_new = new_views_cpu.index_select(0, idx_new)
            v_old = self._view_embeddings.index_select(0, idx_old)
            views_out = torch.cat([v_new, v_old], dim=0).to(target_device)
        elif new_views_cpu is not None:
            num_views = new_views_cpu.shape[1]
            v_new = new_views_cpu.index_select(0, idx_new)
            v_old = emb_old.unsqueeze(1).expand(-1, num_views, -1)
            views_out = torch.cat([v_new, v_old], dim=0).to(target_device)
        elif self._view_embeddings is not None:
            num_views = self._view_embeddings.shape[1]
            v_new = emb_new.unsqueeze(1).expand(-1, num_views, -1)
            v_old = self._view_embeddings.index_select(0, idx_old)
            views_out = torch.cat([v_new, v_old], dim=0).to(target_device)

        return emb_out, views_out

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_size": self.max_size,
            "size": self._size,
            "total_seen": self._total_seen,
            "embeddings": (
                self._embeddings[: self._size].clone()
                if self._embeddings is not None
                else None
            ),
            "view_embeddings": (
                self._view_embeddings[: self._size].clone()
                if self._view_embeddings is not None
                else None
            ),
            "generations": (
                self._generations[: self._size].clone()
                if self._generations is not None
                else None
            ),
            "rng_state": self._rng.getstate(),
            "torch_gen_state": self._torch_gen.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.max_size = int(state["max_size"])
        self._size = int(state["size"])
        self._total_seen = int(state["total_seen"])
        self._rng.setstate(state["rng_state"])
        self._torch_gen.set_state(
            state["torch_gen_state"].to(device="cpu", dtype=torch.uint8)
        )

        emb = state["embeddings"]
        if emb is not None and self._size > 0:
            views = state["view_embeddings"]
            view_shape = (
                (int(views.shape[1]), int(views.shape[2]))
                if views is not None
                else None
            )
            self._init_storage(int(emb.shape[1]), view_shape, emb.dtype)
            assert self._embeddings is not None and self._generations is not None
            self._embeddings[: self._size] = emb.to(device="cpu")
            self._generations[: self._size] = state["generations"].to(
                device="cpu", dtype=torch.long
            )
            if self._view_embeddings is not None and views is not None:
                self._view_embeddings[: self._size] = views.to(device="cpu")
        else:
            self._embeddings = None
            self._view_embeddings = None
            self._generations = None

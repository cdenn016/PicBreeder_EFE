"""Base interfaces and data structures for online Bayesian observers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import torch

if TYPE_CHECKING:
    from efe_picbreeder.encoder.base import EncodedBatch


@dataclass
class ObserverScores:
    """Per-candidate observer outputs for a population batch.

    Attributes:
        score: Final selection score I_t(o_i; theta) of shape (B,).
        epistemic: Epistemic uncertainty / variance term of shape (B,).
        aleatoric: Aleatoric uncertainty / variance term of shape (B,).
    """

    score: torch.Tensor
    epistemic: torch.Tensor
    aleatoric: torch.Tensor

    @property
    def bald(self) -> torch.Tensor:
        """Alias for ``score`` matching ARCHITECTURE.md terminology."""
        return self.score


def slice_encoded_batch(
    batch: EncodedBatch,
    selected_indices: Sequence[int] | torch.Tensor | None,
) -> EncodedBatch:
    """Return a sub-batch containing only ``selected_indices`` (or ``batch`` if None)."""
    if selected_indices is None:
        return batch

    if hasattr(batch, "select"):
        idx_arg = (
            selected_indices
            if isinstance(selected_indices, (list, torch.Tensor))
            else list(selected_indices)
        )
        return batch.select(idx_arg)

    if isinstance(selected_indices, torch.Tensor):
        idx = selected_indices.to(device=batch.embeddings.device, dtype=torch.long)
    else:
        idx = torch.as_tensor(
            list(selected_indices),
            device=batch.embeddings.device,
            dtype=torch.long,
        )

    embeddings = batch.embeddings.index_select(0, idx)
    jitter_var = (
        batch.jitter_var.index_select(0, idx)
        if batch.jitter_var is not None
        else None
    )
    view_embeddings = (
        batch.view_embeddings.index_select(0, idx)
        if batch.view_embeddings is not None
        else None
    )

    batch_cls = type(batch)
    return batch_cls(
        embeddings=embeddings,
        jitter_var=jitter_var,
        view_embeddings=view_embeddings,
    )


class BaseObserver(ABC):
    """Abstract base class for online Bayesian observers q_t(theta)."""

    @staticmethod
    def _resolve_update_args(
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None,
        generation: int,
    ) -> tuple[EncodedBatch, int]:
        """Support ``update(batch, selected_indices, generation=t)`` and
        ``update(selected_batch, generation=t)`` calling conventions.

        H4: A scalar ``int`` passed as ``selected_indices`` is treated as a single
        candidate index ``[selected_indices]`` (never silently misinterpreted as
        ``generation`` over the whole batch). Pass ``generation=t`` by keyword when
        updating on an already-sliced batch.
        """
        if isinstance(selected_indices, bool):
            raise TypeError("selected_indices cannot be a bool.")
        if isinstance(selected_indices, int):
            return slice_encoded_batch(batch, [selected_indices]), generation
        return slice_encoded_batch(batch, selected_indices), generation

    @abstractmethod
    def score(self, batch: EncodedBatch) -> ObserverScores:
        """Score a batch of encoded candidates without mutating observer state."""

    @abstractmethod
    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        """Update posterior q_t -> q_{t+1} on selected winners O_{S_t}."""

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Serialize observer state for checkpointing."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore observer state from checkpoint."""

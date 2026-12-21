r"""Observer wrapper that keeps the last scored batch, for logging runs.

:class:`efe_picbreeder.engine.runner.EvolutionRunner` encodes each population once and hands the
:class:`EncodedBatch` (embeddings $z_i \in \mathbb{R}^d$, shift variance, view embeddings) to the
observer; its ``on_generation_end`` callback receives the population and the images but not the
embeddings. Wrapping the observer exposes them without touching the runner or the configuration,
so a logged run consumes the same random numbers and makes the same selections as an unlogged one.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.base import BaseObserver, ObserverScores


class RecordingObserver(BaseObserver):
    """Delegates everything to ``inner`` and remembers the most recent ``score`` call.

    ``last_batch`` and ``last_scores`` hold the batch of the latest ``score`` call and what ``inner``
    returned for it. Attributes the wrapper does not define are looked up on ``inner``, so an
    ``inner`` with ``preseed`` keeps its pre-seed under the runner.
    """

    def __init__(self, inner: BaseObserver) -> None:
        self.inner = inner
        self.last_batch: EncodedBatch | None = None
        self.last_scores: ObserverScores | None = None
        self.num_score_calls: int = 0

    def __getattr__(self, name: str) -> Any:
        # Called only when normal lookup fails; guard the name set first in __init__.
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        scores = self.inner.score(batch)
        self.last_batch, self.last_scores = batch, scores
        self.num_score_calls += 1
        return scores

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        return self.inner.update(batch, selected_indices, generation=generation)

    def state_dict(self) -> dict[str, Any]:
        return self.inner.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.inner.load_state_dict(state)

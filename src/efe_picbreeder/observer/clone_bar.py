"""Observer wrapper that removes NEAT elitism clones from the candidate set."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.base import BaseObserver, ObserverScores, slice_encoded_batch

ELITISM_CLONE_FLAG: str = "_is_elitism_clone"


class CloneBarredObserver(BaseObserver):
    r"""Scores a population with ``inner`` after removing the unmutated elitism clones.

    :func:`efe_picbreeder.cppn.neat.reproduce_population` carries the top ``neat.elitism`` selected
    parents into the next generation unmutated and flags each copy ``_is_elitism_clone``. Such a
    genome renders the image its parent rendered, so its embedding $z_i$ equals an archived winner.
    A mean-of-$k$ nearest-neighbor score with $k > 1$ still ranks it highly when the other $k - 1$
    neighbors are far, and the winner archive then holds the same image twice.

    Let $C_t$ be the clone indices of generation $t$. The wrapper returns

    $$ s_i = \begin{cases} s^{\mathrm{inner}}_i\big(\{z_j\}_{j \notin C_t}\big), & i \notin C_t, \\
    -\infty, & i \in C_t, \end{cases} $$

    so the wrapped observer never sees a clone, either as a candidate or as a current-batch
    neighbor, and :func:`efe_picbreeder.cppn.selection.boltzmann_select` gives every clone zero
    selection probability (it standardizes over the finite scores only). The clones stay in the
    population; they are rendered and encoded but cannot be archived or become parents.

    ``population_getter`` returns the population in the order of the batch being scored. It can be
    bound after construction, because the runner that owns the population takes the observer as a
    constructor argument. Attributes the wrapper does not define are looked up on ``inner``, so an
    ``inner`` with ``preseed`` keeps its pre-seed under :class:`EvolutionRunner`.
    """

    def __init__(
        self,
        inner: BaseObserver,
        population_getter: Callable[[], Sequence[Any]] | None = None,
    ) -> None:
        self.inner = inner
        self._population_getter = population_getter
        self.last_num_barred: int = 0
        self.total_barred: int = 0

    def bind(self, population_getter: Callable[[], Sequence[Any]]) -> None:
        """Set the callable that returns the population aligned with the next scored batch."""
        self._population_getter = population_getter

    def __getattr__(self, name: str) -> Any:
        # Called only when normal lookup fails. Guard the two names set in __init__ so that a
        # half-built instance raises AttributeError and does not recurse.
        if name in ("inner", "_population_getter"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        if self._population_getter is None:
            raise RuntimeError("CloneBarredObserver.score called before bind(population_getter).")
        population = self._population_getter()
        b_size = len(batch)  # B
        if len(population) != b_size:
            raise ValueError(
                f"population has {len(population)} genomes but the batch has {b_size} candidates."
            )
        is_clone = [bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in population]
        self.last_num_barred = int(sum(is_clone))
        self.total_barred += self.last_num_barred
        if self.last_num_barred == 0:
            return self.inner.score(batch)

        keep = [i for i, c in enumerate(is_clone) if not c]
        if not keep:
            raise ValueError("every candidate is an elitism clone; nothing is left to score.")
        sub_scores = self.inner.score(slice_encoded_batch(batch, keep))  # each field (B - |C_t|,)

        device = sub_scores.score.device
        keep_t = torch.tensor(keep, dtype=torch.long, device=device)

        def _scatter(values: torch.Tensor, fill: float) -> torch.Tensor:
            full = torch.full((b_size,), fill, dtype=values.dtype, device=device)  # (B,)
            full[keep_t] = values
            return full

        return ObserverScores(
            score=_scatter(sub_scores.score, float("-inf")),
            # NaN keeps the barred candidates out of the runner's finite-only telemetry means.
            epistemic=_scatter(sub_scores.epistemic, float("nan")),
            aleatoric=_scatter(sub_scores.aleatoric, float("nan")),
        )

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

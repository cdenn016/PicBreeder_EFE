"""Observer wrapper that routes the shift variance to the score, to the update, to both or to neither."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch

from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.base import BaseObserver, ObserverScores


class JitterRoutingObserver(BaseObserver):
    r"""Separates the two places where an observer uses the shift variance of a candidate.

    :class:`~efe_picbreeder.observer.rff_blr.RffBlrObserver` forms the noise variance
    $\hat\sigma^2_{\mathrm{alea}}(o) = \sigma_0^2 + \alpha_{\mathrm{jit}}\,\mathrm{jitter}(o)$ and
    uses it twice: as the divisor of the score,
    $$ s(o) = \tfrac12 \ln\!\big(1 + \sigma^2_{\mathrm{epi}}(z)/\hat\sigma^2_{\mathrm{alea}}(o)\big), $$
    and as the weight of the posterior update,
    $$ \Lambda_{t+1} = \Lambda_t + \sum_{i \in S_t} \psi_i \psi_i^\top / \hat\sigma^2_{\mathrm{alea}}(o_i). $$
    The wrapper passes ``inner`` a batch without ``jitter_var`` on the path that is switched off,
    which makes $\hat\sigma^2_{\mathrm{alea}} = \sigma_0^2$ there. The pre-seed is an update and
    follows the update switch. With both switches on the wrapper changes nothing, and with both
    off it equals ``inner`` built with $\alpha_{\mathrm{jit}} = 0$.

    Attributes the wrapper does not define are looked up on ``inner``.
    """

    def __init__(self, inner: BaseObserver, *, score_uses_jitter: bool, update_uses_jitter: bool) -> None:
        self.inner = inner
        self.score_uses_jitter = bool(score_uses_jitter)
        self.update_uses_jitter = bool(update_uses_jitter)

    def __getattr__(self, name: str) -> Any:
        if name in ("inner", "score_uses_jitter", "update_uses_jitter"):
            raise AttributeError(name)
        if name == "preseed":
            # Resolved here and not as a method, so that ``hasattr(wrapper, "preseed")`` is true
            # exactly when the wrapped observer has a pre-seed, which is what the runner tests.
            inner_preseed = getattr(self.inner, "preseed")

            def _routed_preseed(trivial_batch: EncodedBatch) -> dict[str, float]:
                routed = trivial_batch if self.update_uses_jitter else self._without_jitter(trivial_batch)
                return inner_preseed(routed)

            return _routed_preseed
        return getattr(self.inner, name)

    @staticmethod
    def _without_jitter(batch: EncodedBatch) -> EncodedBatch:
        return replace(batch, jitter_var=None)

    @torch.no_grad()
    def score(self, batch: EncodedBatch) -> ObserverScores:
        return self.inner.score(batch if self.score_uses_jitter else self._without_jitter(batch))

    def update(
        self,
        batch: EncodedBatch,
        selected_indices: Sequence[int] | torch.Tensor | int | None = None,
        generation: int = 0,
    ) -> dict[str, float]:
        routed = batch if self.update_uses_jitter else self._without_jitter(batch)
        return self.inner.update(routed, selected_indices, generation=generation)

    def state_dict(self) -> dict[str, Any]:
        return self.inner.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.inner.load_state_dict(state)

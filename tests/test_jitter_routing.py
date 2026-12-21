"""Routing of the shift variance to the score and to the update of RFF-BLR.

All tests use an 8-dimensional embedding, 32 random features and hand-built batches.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.jitter_routing import JitterRoutingObserver
from efe_picbreeder.observer.rff_blr import RffBlrObserver

DIM = 8
FEATURES = 32


def _batch(n: int, seed: int) -> EncodedBatch:
    g = torch.Generator().manual_seed(seed)
    z = F.normalize(torch.randn(n, DIM, generator=g), p=2, dim=-1)  # (n, d)
    jitter = 0.002 + 0.05 * torch.rand(n, generator=g)  # (n,)
    return EncodedBatch(embeddings=z, jitter_var=jitter)


def _observer(alpha_jit: float = 2.0) -> RffBlrObserver:
    return RffBlrObserver(embed_dim=DIM, num_features=FEATURES, alpha_jit=alpha_jit, seed=3)


def _run(observer: object, steps: int = 3) -> tuple[list[torch.Tensor], torch.Tensor]:
    scores: list[torch.Tensor] = []
    observer.preseed(_batch(4, seed=100))  # type: ignore[attr-defined]
    for t in range(steps):
        batch = _batch(6, seed=t)
        scores.append(observer.score(batch).score.double())  # type: ignore[attr-defined]
        observer.update(batch, [0, 2, 5], generation=t)  # type: ignore[attr-defined]
    scores.append(observer.score(_batch(6, seed=99)).score.double())  # type: ignore[attr-defined]
    return scores, observer.precision.clone()  # type: ignore[attr-defined]


def test_both_switches_on_changes_nothing() -> None:
    ref_scores, ref_precision = _run(_observer())
    scores, precision = _run(JitterRoutingObserver(_observer(), score_uses_jitter=True, update_uses_jitter=True))
    assert all(torch.equal(a, b) for a, b in zip(ref_scores, scores))
    assert torch.equal(ref_precision, precision)


def test_both_switches_off_equals_alpha_jit_zero() -> None:
    ref_scores, ref_precision = _run(_observer(alpha_jit=0.0))
    scores, precision = _run(JitterRoutingObserver(_observer(), score_uses_jitter=False, update_uses_jitter=False))
    assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(ref_scores, scores))
    assert torch.allclose(ref_precision, precision, atol=1e-12)


def test_divisor_only_and_update_only_match_their_formulas() -> None:
    r"""$s = \tfrac12\ln(1 + \sigma^2_{\mathrm{epi}}/r)$ and $\Lambda \mathrel{+}= \psi\psi^\top / r$ with $r$ switched per path."""
    seed_batch, batch = _batch(4, seed=100), _batch(6, seed=0)
    sigma0_sq, alpha = 0.05, 2.0
    r_jit = sigma0_sq + alpha * batch.jitter_var.double()  # (6,)

    divisor = JitterRoutingObserver(_observer(), score_uses_jitter=True, update_uses_jitter=False)
    divisor.preseed(seed_batch)
    psi = divisor.features(batch.embeddings)  # (6, p)
    epi = (psi @ divisor.covariance * psi).sum(dim=-1)  # (6,)
    assert torch.allclose(divisor.score(batch).score.double(), 0.5 * torch.log1p(epi / r_jit), atol=1e-6)
    before = divisor.precision.clone()
    divisor.update(batch, [1, 4], generation=0)
    expected = before + psi[[1, 4]].T @ psi[[1, 4]] / sigma0_sq
    assert torch.allclose(divisor.precision, expected, atol=1e-9)

    weighted = JitterRoutingObserver(_observer(), score_uses_jitter=False, update_uses_jitter=True)
    weighted.preseed(seed_batch)
    psi = weighted.features(batch.embeddings)
    epi = (psi @ weighted.covariance * psi).sum(dim=-1)
    assert torch.allclose(weighted.score(batch).score.double(), 0.5 * torch.log1p(epi / sigma0_sq), atol=1e-6)
    before = weighted.precision.clone()
    weighted.update(batch, [1, 4], generation=0)
    expected = before + (psi[[1, 4]] / r_jit[[1, 4]].unsqueeze(-1)).T @ psi[[1, 4]]
    assert torch.allclose(weighted.precision, expected, atol=1e-9)
    # The two pre-seeds differ: the pre-seed is an update and follows the update switch.
    assert not torch.allclose(divisor.covariance, weighted.covariance)


def test_preseed_is_exposed_only_when_the_wrapped_observer_has_one() -> None:
    class _NoPreseed:
        def score(self, batch: EncodedBatch) -> None:
            return None

    assert hasattr(JitterRoutingObserver(_observer(), score_uses_jitter=True, update_uses_jitter=True), "preseed")
    assert not hasattr(JitterRoutingObserver(_NoPreseed(), score_uses_jitter=True, update_uses_jitter=True), "preseed")  # type: ignore[arg-type]

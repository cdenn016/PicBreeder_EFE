"""Tests for the dual-form replay of scripts/analyze_rff_saturation.py (tiny dimensions)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.exact_gp import ExactGpObserver, multiscale_rbf_kernel
from efe_picbreeder.observer.rff_blr import RffBlrObserver


def _load(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sat = _load("analyze_rff_saturation")


def _stream(seed: int = 0, d: int = 6, gens: int = 4, pre: int = 4, winners: int = 3, candidates: int = 5):
    gen = torch.Generator().manual_seed(seed)
    unit = lambda n: torch.nn.functional.normalize(torch.randn((n, d), generator=gen), dim=-1)
    jit = lambda n: 0.01 * torch.rand(n, generator=gen)
    blocks = [(unit(pre), jit(pre))] + [(unit(winners), jit(winners)) for _ in range(gens)]
    queries = [unit(candidates) for _ in range(gens)]
    return blocks, queries


def _replay(kernel, diag_fn, blocks, queries, sigma0_sq: float, alpha_jit: float, lam: float):
    z_c = torch.cat([b[0] for b in blocks]).double()
    noise = sigma0_sq + alpha_jit * torch.cat([b[1] for b in blocks]).double()
    prefix, n = [], blocks[0][0].shape[0]
    for g in range(len(queries)):
        prefix.append(n)
        n += blocks[g + 1][0].shape[0]
    return sat.replay_epistemic(kernel(z_c, z_c), [kernel(q.double(), z_c) for q in queries], [diag_fn(q) for q in queries], noise, prefix, lam)


def test_replay_matches_the_rff_blr_observer() -> None:
    blocks, queries = _stream()
    lam, s0, alpha = 2.0, 0.05, 2.0
    obs = RffBlrObserver(embed_dim=6, num_features=16, lengthscales=(0.8,), prior_precision=lam, sigma0_sq=s0, alpha_jit=alpha, seed=3)
    feats = lambda x: obs.features(x.float())
    got = _replay(lambda x, y: feats(x) @ feats(y).T, lambda q: (feats(q) ** 2).sum(dim=1), blocks, queries, s0, alpha, lam)
    obs.preseed(EncodedBatch(embeddings=blocks[0][0], jitter_var=blocks[0][1]))
    for g, q in enumerate(queries):
        want = obs.score(EncodedBatch(embeddings=q, jitter_var=torch.zeros(q.shape[0]))).epistemic.double()
        assert torch.allclose(got[g], want, rtol=1e-5, atol=1e-7)
        obs.update(EncodedBatch(embeddings=blocks[g + 1][0], jitter_var=blocks[g + 1][1]))


def test_replay_matches_the_exact_gp_observer() -> None:
    blocks, queries = _stream(seed=1)
    lam, s0, alpha, scales = 1.0, 0.05, 2.0, (0.4, 0.8)
    obs = ExactGpObserver(embed_dim=6, lengthscales=scales, prior_precision=lam, sigma0_sq=s0, alpha_jit=alpha)
    got = _replay(lambda x, y: multiscale_rbf_kernel(x, y, scales), lambda q: torch.ones(q.shape[0], dtype=torch.float64), blocks, queries, s0, alpha, lam)
    obs.preseed(EncodedBatch(embeddings=blocks[0][0], jitter_var=blocks[0][1]))
    for g, q in enumerate(queries):
        want = obs.score(EncodedBatch(embeddings=q, jitter_var=torch.zeros(q.shape[0]))).epistemic.double()
        assert torch.allclose(got[g], want, rtol=1e-5, atol=1e-7)
        obs.update(EncodedBatch(embeddings=blocks[g + 1][0], jitter_var=blocks[g + 1][1]))


def test_rank_statistics_on_hand_values() -> None:
    a = torch.tensor([0.1, 0.4, 0.3, 0.9, 0.2])
    assert sat.spearman(a, a * 2.0 + 1.0) == 1.0
    assert sat.spearman(a, -a) == -1.0
    assert sat.top_overlap(a, torch.tensor([0.9, 0.1, 0.2, 0.8, 0.0]), 2) == 0.5


def test_gumbel_top_m_inclusion_limits() -> None:
    gen = torch.Generator().manual_seed(0)
    flat = sat.gumbel_top_m_inclusion(torch.zeros(8), 2.0, 2, 4000, gen)
    assert torch.allclose(flat, torch.full((8,), 0.25, dtype=torch.float64), atol=0.03)  # m / n when scores are equal
    z = torch.zeros(8)
    z[0] = -20.0
    skewed = sat.gumbel_top_m_inclusion(z, 2.0, 2, 4000, gen)
    assert float(skewed[0]) == 0.0 and abs(float(skewed.sum()) - 2.0) < 1e-9

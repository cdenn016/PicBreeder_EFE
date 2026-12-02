"""Comprehensive unit tests for online Bayesian observers and baselines."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from efe_picbreeder.observer import (
    KnnNoveltyObserver,
    ObserverScores,
    PixelSurprisalObserver,
    RandomObserver,
    RffBlrObserver,
    RndEnsembleObserver,
    StratifiedReplayBuffer,
)

try:
    from efe_picbreeder.encoder.base import EncodedBatch
except ImportError:
    @dataclass
    class EncodedBatch:  # type: ignore[no-redef]
        embeddings: torch.Tensor
        jitter_var: torch.Tensor | None = None
        view_embeddings: torch.Tensor | None = None


def _unit_sphere(n: int, d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n, d), generator=g)
    return x / x.norm(dim=-1, keepdim=True)


def _clustered_unit_sphere(
    n: int, d: int, center: torch.Tensor, noise_std: float = 0.05, seed: int = 0
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = center.unsqueeze(0) + noise_std * torch.randn((n, d), generator=g)
    return x / x.norm(dim=-1, keepdim=True)


class TestRffBlrObserver:
    def test_rff_kernel_normalization(self) -> None:
        obs = RffBlrObserver(
            embed_dim=64,
            num_features=2048,
            lengthscales=(0.4, 0.8, 1.4),
            seed=42,
        )
        z = _unit_sphere(32, 64, seed=1)
        psi = obs.features(z)
        self_dots = (psi * psi).sum(dim=-1)
        # E[psi(z)^T psi(z)] = 1.0 across multi-scale normalized RFF
        assert torch.allclose(self_dots.mean(), torch.tensor(1.0, dtype=torch.float64), atol=0.05)

    def test_woodbury_matches_exact_cholesky(self) -> None:
        obs = RffBlrObserver(
            embed_dim=32,
            num_features=128,
            lengthscales=(0.4, 0.8, 1.4),
            prior_precision=1.0,
            sigma0_sq=0.05,
            alpha_jit=2.0,
            cholesky_refresh_interval=1000,  # disable refresh to test pure Woodbury
            seed=0,
        )
        for step in range(25):
            z = _unit_sphere(8, 32, seed=100 + step)
            jv = torch.linspace(0.0, 0.2, 8)
            obs.update(EncodedBatch(embeddings=z, jitter_var=jv), generation=step)

        chol = torch.linalg.cholesky(obs.precision)
        exact_cov = torch.cholesky_inverse(chol)
        max_err = (obs.covariance - exact_cov).abs().max().item()
        assert max_err < 1e-10, f"Woodbury vs Cholesky max error too large: {max_err}"

    def test_loewner_monotonicity_and_score_decay(self) -> None:
        obs = RffBlrObserver(
            embed_dim=32,
            num_features=128,
            sigma0_sq=0.05,
            alpha_jit=0.0,
            seed=7,
        )
        probe = EncodedBatch(embeddings=_unit_sphere(20, 32, seed=999))
        prev_scores = obs.score(probe).score
        prev_cov = obs.covariance.clone()

        for step in range(10):
            winners = EncodedBatch(embeddings=_unit_sphere(4, 32, seed=10 + step))
            obs.update(winners, generation=step)

            # Sigma_{t+1} <= Sigma_t in the Loewner order
            diff = prev_cov - obs.covariance
            diff = 0.5 * (diff + diff.T)
            min_eig = torch.linalg.eigvalsh(diff).min().item()
            assert min_eig >= -1e-11, f"Loewner monotonicity violated: min_eig={min_eig}"

            curr_scores = obs.score(probe).score
            assert torch.all(curr_scores <= prev_scores + 1e-6)
            prev_scores = curr_scores
            prev_cov = obs.covariance.clone()

    def test_aleatoric_jitter_suppresses_bald(self) -> None:
        obs = RffBlrObserver(embed_dim=32, num_features=128, sigma0_sq=0.05, alpha_jit=3.0, seed=0)
        z = _unit_sphere(8, 32, seed=5)
        low_jit = obs.score(EncodedBatch(embeddings=z, jitter_var=torch.zeros(8)))
        high_jit = obs.score(EncodedBatch(embeddings=z, jitter_var=torch.full((8,), 0.5)))

        assert torch.all(high_jit.aleatoric > low_jit.aleatoric)
        assert torch.all(high_jit.score < low_jit.score)
        assert torch.allclose(high_jit.bald, high_jit.score)
        # Verify exact closed-form BALD formula
        expected = 0.5 * torch.log1p(high_jit.epistemic / high_jit.aleatoric)
        assert torch.allclose(high_jit.score, expected, atol=1e-6)

    def test_decay_repulsion_and_no_forgetting(self) -> None:
        obs = RffBlrObserver(embed_dim=64, num_features=256, sigma0_sq=0.05, seed=3)
        c_a = torch.zeros(64)
        c_a[0] = 1.0
        c_b = torch.zeros(64)
        c_b[1] = 1.0

        batch_a = EncodedBatch(embeddings=_clustered_unit_sphere(16, 64, c_a, 0.05, seed=1))
        batch_b = EncodedBatch(embeddings=_clustered_unit_sphere(16, 64, c_b, 0.05, seed=2))

        s_a0 = obs.score(batch_a).score.mean().item()
        for t in range(10):
            obs.update(batch_a, generation=t)
        s_a10 = obs.score(batch_a).score.mean().item()
        s_b10 = obs.score(batch_b).score.mean().item()

        assert s_a10 <= 0.3 * s_a0  # >= 70% decay
        assert s_b10 > 2.0 * s_a10  # strong repulsion toward novel cluster B

        # Update on B for 10 steps; A must not be forgotten
        for t in range(10, 20):
            obs.update(batch_b, generation=t)
        s_a20 = obs.score(batch_a).score.mean().item()
        assert s_a20 <= s_a10 + 1e-6
        assert s_a20 < 0.3 * s_a0

    def test_calling_conventions_and_state_roundtrip(self) -> None:
        obs1 = RffBlrObserver(embed_dim=16, num_features=64, seed=11)
        obs2 = RffBlrObserver(embed_dim=16, num_features=64, seed=11)
        batch = EncodedBatch(embeddings=_unit_sphere(10, 16, seed=22))
        sel_idx = [1, 4, 7]

        # Convention 1: update(batch, selected_indices)
        obs1.update(batch, sel_idx, generation=1)
        # Convention 2: update(selected_batch, generation)
        sub_batch = EncodedBatch(embeddings=batch.embeddings[sel_idx])
        obs2.update(sub_batch, 1)

        probe = EncodedBatch(embeddings=_unit_sphere(6, 16, seed=33))
        assert torch.allclose(obs1.score(probe).score, obs2.score(probe).score, atol=1e-7)

        # Round-trip checkpoint
        obs3 = RffBlrObserver(embed_dim=16, num_features=64, seed=99)
        obs3.load_state_dict(obs1.state_dict())
        assert torch.allclose(obs1.score(probe).score, obs3.score(probe).score, atol=1e-7)


class TestStratifiedReplayBuffer:
    def test_stratified_50_50_mix_and_reservoir_cap(self) -> None:
        buf = StratifiedReplayBuffer(max_size=50, seed=0)
        # Fill beyond max_size across 20 generations (100 total items)
        for gen in range(20):
            z = torch.full((5, 8), float(gen))
            buf.add(z, generation=gen)

        assert len(buf) == 50
        assert buf.total_seen == 100
        # Reservoir sampling keeps diverse generations (including early ones)
        gens = buf.all_generations()
        assert (gens < 5).any()
        assert (gens >= 15).any()

        # Stratified batch: 50% new (value 999.0) + 50% archive (< 20.0)
        new_z = torch.full((4, 8), 999.0)
        mb_z, mb_v = buf.sample_stratified(new_z, batch_size=32, new_fraction=0.5)
        assert mb_z.shape == (32, 8)
        assert mb_v is None
        is_new = (mb_z[:, 0] == 999.0).sum().item()
        assert is_new == 16

        # State dict round-trip
        buf2 = StratifiedReplayBuffer(max_size=10, seed=123)
        buf2.load_state_dict(buf.state_dict())
        assert len(buf2) == len(buf)
        assert torch.equal(buf2.all_embeddings(), buf.all_embeddings())


class TestRndEnsembleObserver:
    def test_score_decay_repulsion_and_replay_toggle(self) -> None:
        obs_replay = RndEnsembleObserver(
            embed_dim=32,
            hidden_dim=64,
            out_dim=16,
            ensemble_size=4,
            update_steps=10,
            batch_size=16,
            use_replay=True,
            seed=0,
        )
        c_a = torch.zeros(32)
        c_a[0] = 1.0
        c_b = torch.zeros(32)
        c_b[1] = 1.0

        z_a = _clustered_unit_sphere(8, 32, c_a, 0.03, seed=1)
        views_a = torch.stack([z_a, _clustered_unit_sphere(8, 32, c_a, 0.04, seed=11)], dim=1)
        batch_a = EncodedBatch(embeddings=z_a, view_embeddings=views_a)

        z_b = _clustered_unit_sphere(8, 32, c_b, 0.03, seed=2)
        views_b = torch.stack([z_b, _clustered_unit_sphere(8, 32, c_b, 0.04, seed=22)], dim=1)
        batch_b = EncodedBatch(embeddings=z_b, view_embeddings=views_b)

        s_a0 = obs_replay.score(batch_a)
        assert isinstance(s_a0, ObserverScores)
        assert torch.all(s_a0.score >= 0.0)
        assert torch.all(s_a0.aleatoric >= 1e-2 - 1e-6)

        for t in range(8):
            obs_replay.update(batch_a, generation=t)

        s_a8 = obs_replay.score(batch_a).score.mean().item()
        s_b8 = obs_replay.score(batch_b).score.mean().item()
        assert s_a8 < 0.5 * s_a0.score.mean().item()
        assert s_b8 > s_a8
        assert len(obs_replay.replay) == 64

        # Check state_dict round-trip
        obs_copy = RndEnsembleObserver(
            embed_dim=32, hidden_dim=64, out_dim=16, ensemble_size=4, seed=99
        )
        obs_copy.load_state_dict(obs_replay.state_dict())
        assert torch.allclose(
            obs_replay.score(batch_b).score, obs_copy.score(batch_b).score, atol=1e-6
        )

        # Verify use_replay=False leaves archive empty
        obs_noreplay = RndEnsembleObserver(
            embed_dim=32, hidden_dim=64, out_dim=16, ensemble_size=3,
            update_steps=3, use_replay=False, seed=0
        )
        obs_noreplay.update(batch_a, generation=0)
        assert len(obs_noreplay.replay) == 0


class TestBaselineObservers:
    def test_random_observer(self) -> None:
        obs = RandomObserver()
        batch = EncodedBatch(embeddings=_unit_sphere(12, 16, seed=0))
        scores = obs.score(batch)
        assert torch.equal(scores.score, torch.zeros(12))
        assert obs.update(batch, [0, 1], generation=0) == {}

    def test_knn_novelty_observer(self) -> None:
        obs = KnnNoveltyObserver(k=4, metric="cosine", seed=0)
        c_a = torch.zeros(32)
        c_a[0] = 1.0
        c_b = torch.zeros(32)
        c_b[1] = 1.0

        seen = EncodedBatch(embeddings=_clustered_unit_sphere(10, 32, c_a, 0.02, seed=1))
        obs.update(seen, generation=0)

        probe_z = torch.cat(
            [
                _clustered_unit_sphere(4, 32, c_a, 0.02, seed=2),
                _clustered_unit_sphere(4, 32, c_b, 0.02, seed=3),
            ],
            dim=0,
        )
        scores = obs.score(EncodedBatch(embeddings=probe_z)).score
        # Novel cluster B must score strictly higher than already-archived cluster A
        assert scores[4:].mean() > 5.0 * scores[:4].mean()

    def test_pixel_surprisal_observer(self) -> None:
        z = _unit_sphere(10, 64, seed=4)
        batch = EncodedBatch(embeddings=z)

        static_obs = PixelSurprisalObserver(embed_dim=64, bottleneck_dim=8, static=True, seed=0)
        s0 = static_obs.score(batch).score
        static_obs.update(batch, [0, 1, 2], generation=0)
        s1 = static_obs.score(batch).score
        assert torch.allclose(s0, s1)  # static critic does not change

        online_obs = PixelSurprisalObserver(
            embed_dim=64, bottleneck_dim=8, static=False, update_steps=20, lr=1e-2, seed=0
        )
        o0 = online_obs.score(batch).score.mean().item()
        online_obs.update(batch, generation=0)
        o1 = online_obs.score(batch).score.mean().item()
        assert o1 < o0

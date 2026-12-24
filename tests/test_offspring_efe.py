"""Tests for the offspring expected-free-energy observer (tiny dimensions throughout)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from efe_picbreeder.config import ExperimentConfig
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.observer.offspring_efe import OffspringEfeObserver, expected_information_gain

F64 = torch.float64


class _Genome:
    def __init__(self, genome_id: int, parent_ids: tuple[int, ...] = (), clone: bool = False) -> None:
        self.genome_id = genome_id
        self.parent_ids = tuple(parent_ids)
        if clone:
            self._is_elitism_clone = True


def _spd(n: int, gen: torch.Generator) -> torch.Tensor:
    a = torch.randn((n, n), generator=gen, dtype=F64)
    return a @ a.T / n + 0.1 * torch.eye(n, dtype=F64)


def _unit(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, dim=-1)


def test_information_gain_matches_brute_force_log_determinants() -> None:
    gen = torch.Generator().manual_seed(0)
    d, v = 4, 3
    c = _spd(d, gen)
    lev, tau2, noise = 0.37, 0.8, 0.05
    ones_v = torch.ones((v, v), dtype=F64)
    eye = torch.eye(v * d, dtype=F64)
    # stacked views o = (o^1, ..., o^V); the content is common to the views, the view noise is not
    cov_o = torch.kron(ones_v, (lev + tau2) * c) + noise * eye
    cov_o_given_w = torch.kron(ones_v, tau2 * c) + noise * eye
    total = 0.5 * (float(torch.logdet(cov_o)) - v * d * math.log(noise))  # I(W, s; o) = I(s; o)
    about_w = 0.5 * (float(torch.logdet(cov_o)) - float(torch.logdet(cov_o_given_w)))  # I(W; o)
    about_s_given_w = 0.5 * (float(torch.logdet(cov_o_given_w)) - v * d * math.log(noise))  # I(s; o | W)
    lam = torch.linalg.eigvalsh(c)
    t = lambda x: torch.tensor([x], dtype=F64)
    got = expected_information_gain(t(lev), t(tau2), lam, t(noise), v)
    assert float(got[0]) == pytest.approx(total, rel=1e-10)
    assert about_w + about_s_given_w == pytest.approx(total, rel=1e-10)
    assert about_w > 0.0 and about_s_given_w > 0.0

    # isotropic C = sigma_m^2 I: the two-term closed form with q = lev * sigma_m^2
    sm2 = 0.3
    iso = expected_information_gain(t(lev), t(1.0), torch.full((d,), sm2, dtype=F64), t(noise), v)
    closed = 0.5 * d * math.log(1.0 + lev * sm2 / (sm2 + noise / v)) + 0.5 * d * math.log(1.0 + v * sm2 / noise)
    assert float(iso[0]) == pytest.approx(closed, rel=1e-12)

    # a mixture of scales averages the per-scale gains
    scales = torch.tensor([0.5, 1.0, 2.0], dtype=F64)
    mixed = expected_information_gain(t(lev), scales, lam, t(noise), v)
    single = [float(expected_information_gain(t(lev), s[None], lam, t(noise), v)[0]) for s in scales]
    assert float(mixed[0]) == pytest.approx(sum(single) / 3.0, rel=1e-12)


def test_leverage_and_drift_match_brute_force_gaussian_conditioning() -> None:
    gen = torch.Generator().manual_seed(1)
    d, p, n, kappa = 3, 5, 7, 2.5
    obs = OffspringEfeObserver(d, num_features=p, lengthscales=(0.8,), kappa=kappa, seed=1)
    c = _spd(d, gen)
    psi = torch.randn((n + 1, p), generator=gen, dtype=F64)
    tau2 = 0.5 + torch.rand(n, generator=gen, dtype=F64)
    delta = torch.randn((n, d), generator=gen, dtype=F64)
    obs.absorb_pairs(psi[:n], delta, scales=tau2)

    # f_a = W psi_a has prior covariance kron(K, C) with K_ab = psi_a . psi_b / kappa; the noise is kron(diag(tau2), C)
    k = psi @ psi.T / kappa
    prior = torch.kron(k, c)  # ((n + 1) d, (n + 1) d)
    nd = n * d
    s_yy = prior[:nd, :nd] + torch.kron(torch.diag(tau2), c)
    s_fy = prior[nd:, :nd]
    post_cov = prior[nd:, nd:] - s_fy @ torch.linalg.solve(s_yy, s_fy.T)  # (d, d)
    post_mean = s_fy @ torch.linalg.solve(s_yy, delta.reshape(-1))  # (d,)

    lev_star = float(obs.leverage(psi[n:])[0])
    assert torch.allclose(post_cov, lev_star * c, rtol=1e-8, atol=1e-10)
    drift = psi[n:] @ torch.cholesky_solve(obs.rhs, torch.linalg.cholesky(obs.precision))
    assert torch.allclose(drift[0], post_mean, rtol=1e-8, atol=1e-10)


def test_unvisited_parents_and_quiet_offspring_have_lower_expected_free_energy() -> None:
    gen = torch.Generator().manual_seed(2)
    d, p = 6, 48
    population: list[Any] = []
    make = lambda **kw: OffspringEfeObserver(d, num_features=p, lengthscales=(0.8,), seed=0, min_pairs_for_slope=8, **kw)
    obs = make(population_getter=lambda: population)
    z0 = _unit(torch.randn((6, d), generator=gen, dtype=F64))
    jit = torch.full((6,), 1e-3)
    population[:] = [_Genome(i) for i in range(6)]
    first = obs.score(EncodedBatch(embeddings=z0.float(), jitter_var=jit))
    assert obs.num_pairs == 0 and bool(torch.isfinite(first.score).all())

    # every child of the next generation descends from individual 0
    z1 = _unit(z0[0] + 0.05 * torch.randn((6, d), generator=gen, dtype=F64))
    population[:] = [_Genome(10 + j, parent_ids=(0,)) for j in range(6)]
    batch1 = EncodedBatch(embeddings=z1.float(), jitter_var=jit)
    obs.score(batch1)
    assert obs.num_pairs == 6
    obs.score(batch1)  # scoring the same population again does not learn from it twice
    assert obs.num_pairs == 6

    psi0 = obs.features(z0.float())
    g, lev, _ = obs.expected_free_energy(psi0, torch.log(jit.double()))
    assert float(lev[0]) < float(lev[1:].min())  # its offspring have been observed
    assert float(g[0]) > float(g[1:].max())  # so letting it reproduce again is the least informative policy

    # a learned inheritance of shift variance makes parents with quiet offspring preferable
    lj_parent = torch.randn(200, generator=gen, dtype=F64)
    lj_child = 0.5 * lj_parent + 0.1 * torch.randn(200, generator=gen, dtype=F64)
    psi_many = obs.features(_unit(torch.randn((200, d), generator=gen, dtype=F64)).float())
    delta_many = 0.05 * torch.randn((200, d), generator=gen, dtype=F64)
    obs.absorb_pairs(psi_many, delta_many, lj_child, lj_parent)
    assert obs.jitter_slope() == pytest.approx(0.5, abs=0.05)
    same = psi0[1:2].repeat(2, 1)
    lj_two = torch.log(torch.tensor([1e-3, 4e-3], dtype=F64))
    g2, _, noise2 = obs.expected_free_energy(same, lj_two)
    assert float(noise2[0]) < float(noise2[1]) and float(g2[0]) < float(g2[1])

    flat = make(heteroscedastic_views=False)
    flat.absorb_pairs(psi_many, delta_many, lj_child, lj_parent)
    g3, _, noise3 = flat.expected_free_energy(same, lj_two)
    assert flat.jitter_slope() == 0.0
    assert float(noise3[0]) == pytest.approx(float(noise3[1])) and float(g3[0]) == pytest.approx(float(g3[1]))


def test_online_estimates_recover_spread_slope_and_calibration() -> None:
    gen = torch.Generator().manual_seed(3)
    d, p, per_gen, gens = 48, 16, 60, 80
    obs = OffspringEfeObserver(d, num_features=p, lengthscales=(0.8,), seed=0, num_scales=17)
    var = torch.linspace(0.2, 2.0, d, dtype=F64) * 1e-3  # an anisotropic C
    for _ in range(gens):
        z_parent = _unit(torch.randn((per_gen, d), generator=gen, dtype=F64))
        scale = torch.where(torch.rand(per_gen, generator=gen) < 0.2, 3.0, 1.0).double()  # heavy-tailed sizes
        delta = torch.randn((per_gen, d), generator=gen, dtype=F64) * var.sqrt() * scale[:, None]
        lj_parent = torch.randn(per_gen, generator=gen, dtype=F64)
        lj_child = 0.4 * lj_parent + 0.3 * torch.randn(per_gen, generator=gen, dtype=F64)
        obs.absorb_pairs(obs.features(z_parent.float()), delta, lj_child, lj_parent)
    assert obs.num_pairs == per_gen * gens
    second_moment_of_scale = 0.8 * 1.0 + 0.2 * 9.0
    assert float(torch.trace(obs.displacement_covariance()) / d) == pytest.approx(float(var.mean()) * second_moment_of_scale, rel=0.1)
    assert obs.jitter_slope() == pytest.approx(0.4, abs=0.05)
    assert obs.mixture_scales().numel() == 17
    assert obs.check_count > 0.9 * per_gen * gens
    assert 0.84 <= obs.check_in90 / obs.check_count <= 0.97
    assert 0.42 <= obs.check_in50 / obs.check_count <= 0.66


def test_joint_predictive_is_calibrated_while_the_drift_is_being_learned() -> None:
    gen = torch.Generator().manual_seed(4)
    d, p, per_gen, gens = 48, 64, 60, 40
    obs = OffspringEfeObserver(d, num_features=p, lengthscales=(0.8,), kappa=1.0, seed=0, num_scales=17)
    var = torch.linspace(0.2, 2.0, d, dtype=F64) * 1e-3
    w = var.sqrt()[:, None] * torch.randn((d, p), generator=gen, dtype=F64)  # W ~ MN(0, C, I / kappa), kappa = 1
    a = 1.0 / 2.6  # scales a and 9a with weights 0.8 and 0.2 have mean one
    leverages = []
    for _ in range(gens):
        psi = obs.features(_unit(torch.randn((per_gen, d), generator=gen, dtype=F64)).float())
        leverages.append(float(obs.leverage(psi).mean()))
        tau2 = torch.where(torch.rand(per_gen, generator=gen) < 0.2, 9.0 * a, a).double()
        delta = psi @ w.T + torch.randn((per_gen, d), generator=gen, dtype=F64) * var.sqrt() * tau2.sqrt()[:, None]
        obs.absorb_pairs(psi, delta)
    assert leverages[0] > 0.5 and leverages[-1] < 0.2 * leverages[0]  # the drift field is learned
    assert 0.8 <= float(torch.cat(obs.scale_history).mean()) <= 1.25  # plug-in scales keep the convention E tau^2 = 1
    assert 0.84 <= obs.check_in90 / obs.check_count <= 0.98
    assert 0.40 <= obs.check_in50 / obs.check_count <= 0.68


def test_zero_shift_variance_is_floored_at_the_encoder_noise() -> None:
    d = 6
    population: list[Any] = [_Genome(i) for i in range(4)]
    obs = OffspringEfeObserver(d, num_features=16, lengthscales=(0.8,), seed=0, population_getter=lambda: population)
    z = _unit(torch.randn((4, d), generator=torch.Generator().manual_seed(5), dtype=F64))
    scores = obs.score(EncodedBatch(embeddings=z.float(), jitter_var=torch.tensor([0.0, 1e-9, 1e-3, 2e-3])))
    assert bool(torch.isfinite(scores.score).all())
    assert float(scores.aleatoric[0]) == pytest.approx(float(scores.aleatoric[3]))  # no slope yet, one noise level
    assert obs.last_stats["efe_share_at_shift_floor"] == pytest.approx(0.5)  # the two below the floor


def test_tiny_run_bars_clones_and_learns_from_offspring(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg.evolution.pop_size, cfg.evolution.generations, cfg.evolution.seed, cfg.evolution.device = 8, 5, 3, "cpu"
    cfg.cppn.render_size = 16
    cfg.selection.num_parents = 3
    cfg.encoder.backend = "pixel"
    cfg.diagnostics.grid_interval = 0
    cfg.diagnostics.checkpoint_interval = 0
    encoder = PixelEncoder(target_size=8, normalize=True)
    obs = OffspringEfeObserver(encoder.dim, num_features=16, lengthscales=(0.8,), seed=3, bar_clones=True)
    assert not hasattr(obs, "preseed")
    runner = EvolutionRunner(cfg, encoder=encoder, observer=obs, run_dir=tmp_path / "run")
    obs.bind(lambda: runner.population)
    clone_winners: list[int] = []

    def _on_gen(gen: int, population: list[Any], winner_idx: list[int], **_: Any) -> None:
        clone_winners.append(sum(bool(getattr(population[i], "_is_elitism_clone", False)) for i in winner_idx))

    runner.run(verbose=False, on_generation_end=_on_gen)
    assert len(clone_winners) == 5 and sum(clone_winners) == 0
    assert obs.num_pairs == 4 * (8 - 2)  # six mutated children in each generation after the first
    assert obs.num_barred == 4 * 2
    assert math.isfinite(obs.last_stats["efe_mean_leverage"])

    fresh = OffspringEfeObserver(encoder.dim, num_features=16, lengthscales=(0.8,), seed=3)
    fresh.load_state_dict(obs.state_dict())
    assert fresh.num_pairs == obs.num_pairs and torch.equal(fresh.precision, obs.precision)


@pytest.mark.parametrize("view_noise", [0.0, 1.0e-4, 1.0e-3])
def test_single_view_noise_recovers_the_scales_of_the_children(view_noise: float) -> None:
    """Displacements from the model with two scales, seen through single views with noise: the option returns the true scales."""
    d, gen, small, large = 24, torch.Generator().manual_seed(4), 0.385, 3.46
    spectrum = 1.0e-3 * torch.logspace(-0.5, 0.5, d, dtype=F64)
    spread: dict[bool, tuple[float, float]] = {}
    data = []
    for _ in range(120):
        is_large = torch.rand(20, generator=gen) < 0.2  # mean scale one
        tau2 = torch.where(is_large, torch.tensor(large, dtype=F64), torch.tensor(small, dtype=F64))
        content = torch.randn((20, d), generator=gen, dtype=F64) * (tau2[:, None] * spectrum).sqrt()
        noise = math.sqrt(2.0 * view_noise) * torch.randn((20, d), generator=gen, dtype=F64)
        data.append((_unit(torch.randn((20, 8), generator=gen, dtype=F64)), content + noise, is_large))
    for single in (False, True):
        obs = OffspringEfeObserver(d, num_features=8, lengthscales=(0.8,), kappa=1.0e3, single_view_noise=single)
        obs.view_noise_sum, obs.view_noise_count = view_noise, 1
        for psi, delta, _ in data:
            obs.absorb_pairs(psi, delta)
        history = obs.content_scale_history if single else obs.scale_history
        late, groups = torch.cat(history[-60:]), torch.cat([g for _, _, g in data[-60:]])
        spread[single] = (float(late[~groups].median()), float(late[groups].median()))
        assert obs.mixture_scales().numel() == obs.num_scales
    assert spread[True] == pytest.approx((small, large), rel=0.2)
    if view_noise > 0.0:
        assert spread[False][0] > 1.2 * small and spread[False][1] < 0.95 * large  # pulled toward one
    else:
        assert spread[False] == pytest.approx(spread[True], rel=1e-9)


def test_the_factorizations_are_kept_until_the_pairs_change(monkeypatch: pytest.MonkeyPatch) -> None:
    d, gen = 5, torch.Generator().manual_seed(2)
    calls = {"cholesky": 0, "eigvalsh": 0}
    for name in calls:
        real = getattr(torch.linalg, name)
        monkeypatch.setattr(torch.linalg, name, lambda *a, _real=real, _name=name, **k: (calls.__setitem__(_name, calls[_name] + 1), _real(*a, **k))[1])
    obs = OffspringEfeObserver(d, num_features=8, lengthscales=(0.8,))
    calls["cholesky"] = calls["eigvalsh"] = 0
    for step in range(3):
        obs.absorb_pairs(torch.randn((6, 8), generator=gen, dtype=F64), 0.1 * torch.randn((6, d), generator=gen, dtype=F64))
        psi = torch.randn((4, 8), generator=gen, dtype=F64)
        lev, spectrum = obs.leverage(psi), obs.content_spectrum()
        assert torch.equal(obs.leverage(psi), lev) and torch.equal(obs.content_spectrum(), spectrum)
        fresh = OffspringEfeObserver(d, num_features=8, lengthscales=(0.8,))
        counted = dict(calls)
        fresh.load_state_dict(obs.state_dict())
        assert torch.equal(fresh.leverage(psi), lev) and torch.equal(fresh.content_spectrum(), spectrum)
        calls.update(counted)
        assert calls == {"cholesky": step + 2, "eigvalsh": step + 1}  # the first pairs also need the factor of the prior

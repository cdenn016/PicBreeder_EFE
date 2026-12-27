"""Small corrections of observers, archives and diagnostics, each on hand-made numbers or runs of a few tiny genomes."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from efe_picbreeder.config import CPPNConfig, load_config
from efe_picbreeder.cppn import ConnGene, CPPNRenderer, Genome, InnovationTracker, NodeGene, NodeKind, create_initial_genome
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.diagnostics.rank_fidelity import RankFidelityProbe
from efe_picbreeder.diagnostics.weight_space import compute_axis_disentanglement
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.engine.branching_archive import BranchingEvolutionRunner, MultiNicheBranchingArchive
from efe_picbreeder.engine.cascading_exaptation import CascadingConfig, CascadingExaptationRunner
from efe_picbreeder.observer.base import ObserverScores
from efe_picbreeder.observer.offspring_efe import OffspringEfeObserver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cascading_exaptation import MockDualBackboneEncoder, _make_fast_exp_config, _make_mock_critic_factory, _make_mock_observer  # noqa: E402


def _load(name: str) -> ModuleType:
    """Import a script without letting it set more than two threads."""
    argv, sys.argv = sys.argv, [name, "--num-threads", "2"]
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    torch.set_num_threads(2)
    return module


# --- view noise of a displacement ------------------------------------------------------------------------------------

def test_single_view_noise_recovers_the_content_spectrum(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the second moment $(1 + l) C + 2 s I$ of differences of two single views, the option returns the spectrum of $C$."""
    content, leverage, noise = torch.tensor([0.5, 1.0, 4.0], dtype=torch.float64), 0.21, 0.1
    moment = torch.diag((1.0 + leverage) * content + 2.0 * noise)
    spectra = {}
    for single in (False, True):
        obs = OffspringEfeObserver(3, num_features=4, lengthscales=(0.8,), single_view_noise=single)
        obs.num_pairs, obs.leverage_sum, obs.view_noise_sum, obs.view_noise_count = 10, 10 * leverage, 5 * noise, 5
        monkeypatch.setattr(obs, "displacement_covariance", lambda: moment)
        spectra[single] = obs.content_spectrum()
    assert torch.allclose(spectra[True], content)
    stored = torch.diag(moment) / (1.0 + leverage) - 2.0 * noise / 2  # the rule of the stored runs, for two views
    assert torch.equal(spectra[False], stored) and not torch.allclose(stored, content)


def test_the_offspring_script_sets_the_option_and_keeps_finished_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("run_efe_offspring")
    build = mod.control.build_cfg

    def _small(*args: Any, **kwargs: Any) -> Any:
        cfg = build(*args, **kwargs)
        cfg.observer.rff_dim, cfg.observer.preseed_trivial = 16, False
        return cfg

    monkeypatch.setattr(mod.control, "build_cfg", _small)
    seen: list[bool] = []
    real = mod.OffspringEfeObserver
    monkeypatch.setattr(mod, "OffspringEfeObserver", lambda *a, **kw: (seen.append(kw["single_view_noise"]), real(*a, **kw))[1])
    arm, encoder = mod.DEFAULT_ARMS[0], PixelEncoder(target_size=4, normalize=True)
    size = dict(pop_size=6, num_parents=2, generations=3, render_size=16, kappa=1.0)
    stored = mod.run_one(arm, 1, encoder, tmp_path / "a", resume=False, **size)
    assert seen == [False] and "offspring_single_view_noise" not in stored["config"]["observer"]
    assert mod.run_one(arm, 1, encoder, tmp_path / "a", resume=True, **size)["wall_time_s"] == stored["wall_time_s"] and len(seen) == 1
    for settings in (dict(resume=True, single_view_noise=True), dict(resume=False)):
        with pytest.raises(SystemExit, match="holds a finished run"):
            mod.run_one(arm, 1, encoder, tmp_path / "a", **settings, **size)
    changed = mod.run_one(arm, 1, encoder, tmp_path / "b", resume=False, single_view_noise=True, **size)
    assert seen == [False, True] and changed["config"]["observer"]["offspring_single_view_noise"] is True


# --- copies in the frontier pool -------------------------------------------------------------------------------------

def _insert(archive: MultiNicheBranchingArchive, genome: Genome, score: float) -> bool:
    return archive.insert(genome, "eye", eot_margin=-1.0, u_eot=0.0, bald_score=score, generation=0)["frontier_added"]


def test_the_frontier_pool_can_refuse_copies() -> None:
    cfg, tracker, rng = CPPNConfig(), InnovationTracker(initial_node_id=7), random.Random(0)
    first, second = (create_initial_genome(cfg, tracker, rng) for _ in range(2))
    copies = [first.clone(new_genome_id=tracker.next_genome_id()) for _ in range(3)]
    stored, new = MultiNicheBranchingArchive(max_frontier_size=3), MultiNicheBranchingArchive(max_frontier_size=3, reject_frontier_copies=True)
    for archive in (stored, new):
        assert _insert(archive, first, 1.0) and _insert(archive, second, 0.5)
    assert [_insert(stored, g, 2.0 + i) for i, g in enumerate(copies)] == [True, True, True]
    assert second.genome_id not in {e.genome.genome_id for e in stored.frontier_pool}  # driven out by the copies
    assert all(_insert(new, g, 2.0 + i) for i, g in enumerate(copies))  # each ranks higher than the one it replaces
    assert [e.genome.genome_id for e in new.frontier_pool] == [copies[-1].genome_id, second.genome_id]
    assert not _insert(new, copies[0], 1.5)  # a lower-ranked copy is refused
    restored = MultiNicheBranchingArchive()
    restored.load_state_dict(new.state_dict())
    assert restored.reject_frontier_copies
    restored.load_state_dict({k: v for k, v in new.state_dict().items() if k != "reject_frontier_copies"})
    assert not restored.reject_frontier_copies  # a checkpoint of a stored run


@pytest.mark.parametrize("runner", [BranchingEvolutionRunner, CascadingExaptationRunner])
def test_both_branching_runners_read_the_option(runner: type, tmp_path: Path) -> None:
    for i, value in enumerate((False, True)):
        cfg = _make_fast_exp_config(generations=1, pop_size=4)
        cfg.branching.reject_frontier_copies = value
        more = dict(cascading_cfg=CascadingConfig(burst_preseed_trivial=False), critic_factory=_make_mock_critic_factory()) if runner is CascadingExaptationRunner else {}
        made = runner(cfg=cfg, output_dir=tmp_path / str(i), encoder=MockDualBackboneEncoder(), observer=_make_mock_observer(), **more)
        assert made.archive.reject_frontier_copies is value


# --- diagnostics -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("num_valid", [0, 1])
def test_axis_statistics_of_fewer_than_two_axes_are_undefined(num_valid: int) -> None:
    axes = torch.zeros(3, 5)
    axes[:num_valid, 0] = 1.0
    out = compute_axis_disentanglement(axes)
    assert math.isnan(out["mean_off_diag_cosine"]) and math.isnan(out["axis_effective_rank_norm"])
    assert out["axis_effective_rank"] == num_valid


def test_the_weight_space_figure_accepts_an_undefined_cosine(tmp_path: Path) -> None:
    mod = _load("run_weight_space_experiment")
    report = {"mean_path_straightness": 0.5, "axis_effective_rank": 1.0, "mean_mid_sweep_jitter": 0.1}
    results = {k: {"report": {**report, "mean_off_diag_cosine": c}} for k, c in (("efe_hero_hsv", math.nan), ("random_matched_cppn", 0.4))}
    mod.save_metrics_comparison_figure(results, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0


def test_the_epistemic_ratio_is_a_ratio_of_means() -> None:
    def _observer(epistemic: list[float]) -> SimpleNamespace:
        e = torch.tensor(epistemic, dtype=torch.float64)
        return SimpleNamespace(score=lambda batch: ObserverScores(score=e, epistemic=e, aleatoric=torch.ones_like(e)), num_observations=4)

    probe = RankFidelityProbe.__new__(RankFidelityProbe)
    key = "rankfid_mean_epi_ratio_rff_over_exact"
    probe.rff, probe.exact = _observer([1.0, 2.0, 3.0, math.nan]), _observer([0.0, 1.0, 3.0, 9.0])
    assert probe.measure(None)[key] == pytest.approx(6.0 / 4.0)  # one exact variance is zero, one candidate not finite
    probe.exact = _observer([0.0] * 4)
    assert math.isnan(probe.measure(None)[key])


def _hue_ramp(chromatic_rows: bool) -> Genome:
    """Hue rises with x; the saturation is high everywhere, or only in the rows with y above about zero."""
    identity = ACTIVATION_NAME_TO_ID["identity"]
    nodes = {i: NodeGene(id=i, kind=NodeKind.INPUT, activation_id=identity) for i in range(4)}
    nodes |= {o: NodeGene(id=o, kind=NodeKind.OUTPUT, activation_id=identity, bias=b) for o, b in ((4, 0.0), (5, 0.0 if chromatic_rows else 3.0), (6, 3.0))}
    links = [(0, 4, 1.0), (1, 5, 40.0 if chromatic_rows else 0.0), (0, 6, 0.0)]
    return Genome(genome_id=0, nodes=nodes, connections={i: ConnGene(a, b, w, True, i) for i, (a, b, w) in enumerate(links)})


def test_hue_variation_does_not_depend_on_the_chromatic_share() -> None:
    mod = _load("run_picbreeder_basis_branching")
    renderer = CPPNRenderer(CPPNConfig(color_mode="hsv", render_size=16), device="cpu")
    values, shares = [], []
    for rows in (False, True):
        metrics, raw = mod._analyze_genome_optics_with_raw(_hue_ramp(rows), renderer, render_size=16)
        chromatic = torch.sigmoid(raw[1]) > 0.25
        steps = [abs(float(raw[0][i, j] - raw[0][k, m])) for i in range(16) for j in range(16) for k, m in ((i, j + 1), (i + 1, j))
                 if k < 16 and m < 16 and chromatic[i, j] and chromatic[k, m]]
        assert metrics["chromatic_hue_tv"] == pytest.approx(sum(steps) / len(steps), rel=1e-5)
        values.append(metrics["chromatic_hue_tv"])
        shares.append(metrics["chromatic_frac"])
    assert shares[0] == 1.0 and shares[1] < 0.6 and values[1] == pytest.approx(values[0], rel=0.05)


def test_random_sign_flips_use_no_numpy_product_and_keep_their_value(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("analyze_human_bred_forgetting")
    d, draws, seed = [0.3, -0.1, 0.25, 0.4, -0.2], 2_000, 7
    signs = 2 * np.random.default_rng(seed).integers(0, 2, size=(draws, 5), dtype=np.int8).astype(int) - 1
    extreme = sum(abs(sum(int(s) * v for s, v in zip(row, d))) >= abs(sum(d)) - 1e-12 for row in signs)

    class _NoProduct(np.ndarray):
        def __matmul__(self, other: Any) -> Any:
            raise AssertionError("NumPy matrix product")

    real = np.random.default_rng
    monkeypatch.setattr(mod.np.random, "default_rng", lambda s: SimpleNamespace(integers=lambda *a, **kw: real(s).integers(*a, **kw).view(_NoProduct)))
    assert mod.random_sign_flip(d, draws=draws, seed=seed) == (1 + extreme) / (1 + draws)

"""Clone-barred observer wrapper: NEAT elitism clones leave the candidate set.

All tests use tiny dimensions, the pixel encoder or hand-built embeddings, and no model downloads.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.config import (
    CPPNConfig,
    DiagnosticsConfig,
    EncoderConfig,
    EvolutionConfig,
    ExperimentConfig,
    ObserverConfig,
    SelectionConfig,
)
from efe_picbreeder.cppn.selection import boltzmann_select
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.observer import KnnNoveltyObserver
from efe_picbreeder.observer.clone_bar import CloneBarredObserver


def _unit(n: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g), p=2, dim=-1)


def _population(clone_idx: set[int], n: int) -> list[Any]:
    pop: list[Any] = []
    for i in range(n):
        g = SimpleNamespace(genome_id=i)
        if i in clone_idx:
            setattr(g, "_is_elitism_clone", True)
        pop.append(g)
    return pop


def _seeded_knn(archive: torch.Tensor, k: int = 2) -> KnnNoveltyObserver:
    obs = KnnNoveltyObserver(k=k, metric="cosine", max_archive_size=100, seed=0)
    obs.update(EncodedBatch(embeddings=archive), generation=0)
    return obs


def test_clones_get_minus_inf_and_leave_the_neighbor_pool() -> None:
    archive = _unit(5, 6, seed=1)  # (5, d)
    z = _unit(7, 6, seed=2)  # (B, d)
    z[0] = archive[3]  # candidate 0 is an exact copy of an archived winner
    z[4] = archive[1]
    batch = EncodedBatch(embeddings=z)
    clones = {0, 4}
    keep = [i for i in range(7) if i not in clones]

    wrapped = CloneBarredObserver(_seeded_knn(archive), population_getter=lambda: _population(clones, 7))
    out = wrapped.score(batch)

    assert out.score.shape == (7,)
    for i in clones:
        assert out.score[i].item() == -math.inf
        assert not torch.isfinite(out.epistemic[i])
    # The wrapped observer scores the clone-free sub-batch: a clone is neither candidate nor neighbor.
    expected = _seeded_knn(archive).score(EncodedBatch(embeddings=z[keep]))
    assert torch.allclose(out.score[keep], expected.score, atol=0.0, rtol=0.0)
    assert wrapped.last_num_barred == 2


def test_no_clones_is_the_wrapped_observer_unchanged() -> None:
    archive = _unit(5, 6, seed=3)
    batch = EncodedBatch(embeddings=_unit(7, 6, seed=4))
    wrapped = CloneBarredObserver(_seeded_knn(archive), population_getter=lambda: _population(set(), 7))
    plain = _seeded_knn(archive).score(batch)
    out = wrapped.score(batch)
    assert torch.equal(out.score, plain.score)
    assert torch.equal(out.epistemic, plain.epistemic)
    assert wrapped.last_num_barred == 0


def test_selection_never_returns_a_barred_clone() -> None:
    archive = _unit(5, 6, seed=5)
    z = _unit(8, 6, seed=6)
    clones = {0, 1}
    wrapped = CloneBarredObserver(_seeded_knn(archive), population_getter=lambda: _population(clones, 8))
    scores = wrapped.score(EncodedBatch(embeddings=z)).score
    gen = torch.Generator().manual_seed(0)
    cfg = SelectionConfig(num_parents=4, beta=2.0)
    for _ in range(200):
        picked = set(boltzmann_select(scores, cfg, generator=gen).parent_indices)
        assert len(picked) == 4
        assert not (picked & clones)


def test_update_and_state_delegate_to_the_wrapped_observer() -> None:
    archive = _unit(5, 6, seed=7)
    inner = _seeded_knn(archive)
    wrapped = CloneBarredObserver(inner, population_getter=lambda: _population({0}, 4))
    batch = EncodedBatch(embeddings=_unit(4, 6, seed=8))
    stats = wrapped.update(batch, [1, 2], generation=1)
    assert stats["knn_archive_size"] == 7.0
    assert wrapped.state_dict()["k"] == inner.k
    assert not hasattr(wrapped, "preseed")  # the k-NN observer has no pre-seed; the wrapper adds none


def test_population_size_mismatch_raises() -> None:
    wrapped = CloneBarredObserver(_seeded_knn(_unit(5, 6, seed=9)), population_getter=lambda: _population(set(), 3))
    try:
        wrapped.score(EncodedBatch(embeddings=_unit(4, 6, seed=10)))
    except ValueError as exc:
        assert "population" in str(exc)
    else:
        raise AssertionError("expected ValueError for a population/batch size mismatch")


def _tiny_cfg(gens: int = 8, seed: int = 3) -> ExperimentConfig:
    return ExperimentConfig(
        evolution=EvolutionConfig(pop_size=8, generations=gens, seed=seed, device="cpu"),
        cppn=CPPNConfig(render_size=16, init_hidden_nodes=2),
        selection=SelectionConfig(num_parents=3),
        encoder=EncoderConfig(backend="pixel", pixel_downsample_size=8, alpha_jit=0.0, jitter_views=1,
                              jitter_max_shift_px=0.0, cpu_bf16=False, use_amp_bf16=False),
        observer=ObserverConfig(kind="knn_novelty", knn_k=3),
        diagnostics=DiagnosticsConfig(grid_interval=0, checkpoint_interval=0),
    )


def test_runner_with_barred_clones_never_selects_one(tmp_path: Path) -> None:
    enc = PixelEncoder(target_size=8, normalize=True)
    cfg = _tiny_cfg()
    inner = KnnNoveltyObserver(k=cfg.observer.knn_k, metric="cosine", max_archive_size=100, seed=cfg.evolution.seed)
    wrapped = CloneBarredObserver(inner)
    runner = EvolutionRunner(cfg, encoder=enc, observer=wrapped, run_dir=tmp_path / "barred")
    wrapped.bind(lambda: runner.population)

    seen: dict[str, int] = {"clones_in_population": 0, "clone_winners": 0}

    def _on_gen(gen: int, population: list[Any], winner_idx: list[int], **_: Any) -> None:
        flags = [bool(getattr(g, "_is_elitism_clone", False)) for g in population]
        seen["clones_in_population"] += sum(flags)
        seen["clone_winners"] += sum(flags[i] for i in winner_idx)

    runner.run(verbose=False, on_generation_end=_on_gen)
    # elitism = 2 clones enter every generation after the first, and none of them is ever a winner
    assert seen["clones_in_population"] == 2 * (cfg.evolution.generations - 1)
    assert seen["clone_winners"] == 0


def _load_analysis_module() -> Any:
    path = Path(__file__).resolve().parent.parent / "scripts" / "analyze_knn_clone_control.py"
    spec = importlib.util.spec_from_file_location("analyze_knn_clone_control", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_archive_metrics_on_a_hand_built_archive() -> None:
    mod = _load_analysis_module()
    e = torch.eye(4, dtype=torch.float32)
    near = 0.99 * e[0] + math.sqrt(1.0 - 0.99**2) * e[3]  # cosine 0.99 to e1, distance sqrt(0.02)
    # rows: e1, e2, copy of e1 one generation later, e3, copy of e2 twelve generations later, near-e1
    emb = torch.stack([e[0], e[1], e[0], e[2], e[1], near])  # (6, 4)
    gens = [0, 0, 1, 5, 12, 15]
    m = mod.archive_metrics(emb, gens)

    eps = 1e-6
    d_near = math.sqrt(0.02)
    raw = (4 * math.log(eps) + math.log(math.sqrt(2.0) + eps) + math.log(d_near + eps)) / 6.0
    distinct = (2 * math.log(math.sqrt(2.0) + eps) + 2 * math.log(d_near + eps)) / 4.0
    assert m["koleo_raw"] == pytest.approx(raw, rel=1e-6, abs=1e-6)
    assert m["koleo_repo"] == pytest.approx(raw, rel=1e-6, abs=1e-6)
    assert m["copies"] == 4.0
    assert m["distinct_points"] == 4.0
    assert m["copies_after_dedup"] == 0.0
    assert m["koleo_distinct"] == pytest.approx(distinct, rel=1e-6, abs=1e-6)
    assert m["repeat_winners"] == 2.0
    assert m["repeat_gap1"] == 1.0
    assert m["repeat_gap2to9"] == 0.0
    assert m["repeat_gap10plus"] == 1.0
    assert m["late_winners"] == 2.0
    assert m["late_revisits"] == 2.0  # the late copy of e2 and the near-copy of e1
    assert m["late_revisits_exact_copy"] == 1.0

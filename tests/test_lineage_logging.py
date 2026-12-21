"""Tests for the lineage recorder and the parent-to-child analysis; tiny synthetic data only."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from efe_picbreeder.config import ExperimentConfig
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.engine.runner import build_observer
from efe_picbreeder.observer.recording import RecordingObserver


def _load(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ana = _load("analyze_lineage_heritability")


def test_recorder_logs_a_tiny_run_and_pairs_resolve(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg.evolution.pop_size, cfg.evolution.generations, cfg.evolution.seed, cfg.evolution.device = 8, 5, 3, "cpu"
    cfg.cppn.render_size = 16
    cfg.selection.num_parents = 3
    cfg.encoder.backend = "pixel"
    cfg.observer.kind = "knn_novelty"
    cfg.observer.knn_k = 3
    cfg.diagnostics.grid_interval = 0
    cfg.diagnostics.checkpoint_interval = 0
    encoder = PixelEncoder(target_size=8, normalize=True)
    recorder = RecordingObserver(build_observer(cfg, embed_dim=encoder.dim, device=torch.device("cpu"), encoder=encoder))
    assert not hasattr(recorder, "preseed")  # the k-NN observer has none; lookups fall through to inner
    runner = EvolutionRunner(cfg, encoder=encoder, observer=recorder, run_dir=tmp_path / "run")
    rows: dict[str, list[torch.Tensor]] = {k: [] for k in ("genome_id", "parent1_id", "parent2_id", "is_clone", "embeddings")}

    def _on_gen(gen, population, winner_idx, images, **_):
        assert len(recorder.last_batch) == len(population) == 8
        parents = [tuple(g.parent_ids) for g in population]
        rows["genome_id"].append(torch.tensor([g.genome_id for g in population]))
        rows["parent1_id"].append(torch.tensor([p[0] if p else -1 for p in parents]))
        rows["parent2_id"].append(torch.tensor([p[1] if len(p) > 1 else -1 for p in parents]))
        rows["is_clone"].append(torch.tensor([bool(getattr(g, "_is_elitism_clone", False)) for g in population]))
        rows["embeddings"].append(recorder.last_batch.embeddings.float().cpu())

    runner.run(verbose=False, on_generation_end=_on_gen)
    assert recorder.num_score_calls == 5
    log = {k: torch.stack(v) for k, v in rows.items()}
    pairs = ana.build_pairs(log)
    num_clones = int(log["is_clone"][1:].sum())
    assert num_clones == 2 * 4 and pairs["clone_gen"].numel() == num_clones
    assert pairs["gen"].numel() == 4 * 8 - num_clones
    # a clone is an exact copy, so its embedding equals its parent's
    z = log["embeddings"]
    gap = (z[pairs["clone_gen"], pairs["clone_child"]] - z[pairs["clone_gen"] - 1, pairs["clone_parent"]]).abs().max()
    assert float(gap) < 1e-6


def test_build_pairs_on_a_hand_built_log() -> None:
    log = {
        "genome_id": torch.tensor([[10, 11, 12], [20, 21, 22]]),
        "parent1_id": torch.tensor([[-1, -1, -1], [11, 10, 12]]),
        "parent2_id": torch.tensor([[-1, -1, -1], [-1, 12, -1]]),
        "is_clone": torch.tensor([[False, False, False], [False, False, True]]),
    }
    pairs = ana.build_pairs(log)
    assert pairs["gen"].tolist() == [1, 1] and pairs["child"].tolist() == [0, 1]
    assert pairs["p1"].tolist() == [1, 0] and pairs["p2"].tolist() == [-1, 2]
    assert pairs["clone_child"].tolist() == [2] and pairs["clone_parent"].tolist() == [2]
    log["parent1_id"][1, 0] = 99
    with pytest.raises(ValueError, match="not in generation"):
        ana.build_pairs(log)


def test_within_generation_stats_ignore_a_shared_trend() -> None:
    gen = torch.arange(50).repeat_interleave(40)  # 50 generations of 40 pairs
    rng = torch.Generator().manual_seed(0)
    trend = gen.double() * 3.0  # shared by parents and children of a generation
    parent = torch.randn(gen.numel(), generator=rng, dtype=torch.float64)
    child = 0.5 * parent + torch.randn(gen.numel(), generator=rng, dtype=torch.float64)
    stats = ana.within_generation_stats(child + trend, parent + trend, gen)
    assert stats["slope"] == pytest.approx(0.5, abs=0.06)
    assert stats["pearson"] == pytest.approx(0.5 / math.sqrt(1.25), abs=0.05)
    unrelated = ana.within_generation_stats(torch.randn(gen.numel(), generator=rng, dtype=torch.float64) + trend, parent + trend, gen)
    assert abs(unrelated["pearson"]) < 0.08  # the raw correlation would be near one


def test_icc_matches_the_variance_ratio() -> None:
    rng = torch.Generator().manual_seed(1)
    families = torch.arange(400).repeat_interleave(4)
    values = torch.randn(400, generator=rng, dtype=torch.float64)[families] + torch.randn(1600, generator=rng, dtype=torch.float64)
    assert ana.icc_oneway(values, families) == pytest.approx(0.5, abs=0.07)
    gen = families // 20
    res = ana.sibling_icc(values, families, gen, num_perm=50, seed=0)
    assert res["icc"] > 0.3 and res["p_perm"] == pytest.approx(1 / 51)
    noise = torch.randn(1600, generator=rng, dtype=torch.float64)
    assert abs(ana.icc_oneway(noise, families)) < 0.08


def test_prequential_calibration_detects_the_right_family() -> None:
    d, per_gen, gens = 6, 60, 40
    rng = torch.Generator().manual_seed(2)
    gen = torch.arange(gens).repeat_interleave(per_gen)
    gauss = 0.3 * torch.randn((gens * per_gen, d), generator=rng, dtype=torch.float64)
    res = ana.prequential_calibration(gauss, gen, None, start_gen=5)
    assert res["coverage90_iso"] == pytest.approx(0.9, abs=0.04)
    assert res["logp_per_dim_iso"] == pytest.approx(-0.5 * math.log(2 * math.pi * math.e * 0.09), abs=0.03)
    # heavy tails: a tenth of the pairs are ten times larger
    scale = torch.where(torch.rand(gens * per_gen, generator=rng) < 0.1, 10.0, 1.0).double()[:, None]
    heavy = ana.prequential_calibration(gauss * scale, gen, None, start_gen=5)
    assert heavy["coverage90_iso"] < 0.3
    assert heavy["logp_per_dim_mix"] > heavy["logp_per_dim_iso"] + 0.5
    assert heavy["coverage90_mix"] == pytest.approx(0.9, abs=0.1)
    # a real drift field is found by the linear-Gaussian model
    feats = torch.randn((gens * per_gen, 5), generator=rng, dtype=torch.float64)
    w = torch.randn((5, d), generator=rng, dtype=torch.float64)
    drift = ana.prequential_calibration(feats @ w + gauss, gen, feats, kappas=(1.0,), start_gen=5)
    assert drift["logp_per_dim_blr_kappa1"] > drift["logp_per_dim_iso"] + 0.5


def test_reference_scales_recover_a_parent_centered_population() -> None:
    rng = torch.Generator().manual_seed(0)
    num_gens, pop, d = 4, 6, 8
    unit = lambda x: torch.nn.functional.normalize(x, dim=-1)
    z = torch.zeros((num_gens, pop, d), dtype=torch.float64)
    genome_id = torch.arange(num_gens * pop).reshape(num_gens, pop)
    p1 = torch.full((num_gens, pop), -1)
    selected = torch.zeros((num_gens, pop), dtype=torch.bool)
    z[0] = unit(torch.randn((pop, d), generator=rng, dtype=torch.float64))
    for g in range(1, num_gens):
        selected[g - 1, :3] = True  # three parents, each with two children near it
        for j in range(pop):
            p1[g, j] = genome_id[g - 1, j % 3]
            z[g, j] = unit(z[g - 1, j % 3] + 0.01 * torch.randn(d, generator=rng, dtype=torch.float64))
    log = {"genome_id": genome_id, "parent1_id": p1, "parent2_id": torch.full((num_gens, pop), -1),
           "is_clone": torch.zeros((num_gens, pop), dtype=torch.bool), "selected": selected, "embeddings": z}
    ref = ana.reference_scales(log, ana.build_pairs(log))
    assert ref["parent_is_nearest_selected_share"] == 1.0 and ref["parent_mean_rank_among_selected"] == 1.0
    assert ref["num_unselected_parents"] == 0.0
    assert ref["mean_sq_dist_to_parent"] < 0.01 * ref["mean_sq_dist_to_other_selected"]
    assert ref["mean_cosine_to_parent"] == pytest.approx(1.0 - 0.5 * ref["mean_sq_dist_to_parent"])
    assert ref["embedding_regression_slope"] == pytest.approx(1.0, abs=0.05) and ref["embedding_correlation"] > 0.99

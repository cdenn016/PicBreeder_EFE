"""Regression tests for the stage-1 visual-package fixes D4, D6, D8, C14 and C8.

All tests use tiny genomes or the pixel encoder with a k-NN observer, so no model is loaded.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from efe_picbreeder.config import (
    CPPNConfig,
    DiagnosticsConfig,
    EncoderConfig,
    EvolutionConfig,
    ExperimentConfig,
    ObserverConfig,
    SelectionConfig,
)
from efe_picbreeder.cppn import InnovationTracker, create_initial_genome
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.engine.branching_archive import (
    MultiNicheBranchingArchive,
    genotype_signature,
)
from efe_picbreeder.engine.cascading_exaptation import (
    CascadeLineageTracker,
    CascadingConfig,
    CascadingExaptationRunner,
)
from efe_picbreeder.engine.runner import EvolutionRunner
from efe_picbreeder.stats import paired_t_interval

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    path = REPO_ROOT / "scripts" / name
    mod_name = f"_stage1_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_genome(seed: int, tracker: InnovationTracker | None = None) -> Genome:
    cppn_cfg = CPPNConfig(init_hidden_nodes=0, render_size=8)
    trk = tracker if tracker is not None else InnovationTracker()
    return create_initial_genome(cppn_cfg, trk, random.Random(seed))


# ---------------------------------------------------------------------------
# D4: grid cadence must not perturb the evolutionary RNG stream
# ---------------------------------------------------------------------------


def _tiny_runner_cfg(grid_interval: int) -> ExperimentConfig:
    return ExperimentConfig(
        evolution=EvolutionConfig(pop_size=8, generations=4, seed=11, device="cpu"),
        cppn=CPPNConfig(render_size=8, init_hidden_nodes=1),
        selection=SelectionConfig(num_parents=2),
        encoder=EncoderConfig(backend="pixel", pixel_downsample_size=4, alpha_jit=0.0, jitter_views=0),
        observer=ObserverConfig(kind="knn_novelty", knn_k=2, preseed_trivial=False),
        diagnostics=DiagnosticsConfig(
            grid_interval=grid_interval,
            checkpoint_interval=0,
            revisit_min_gen_gap=1,
        ),
    )


def test_d4_grid_cadence_does_not_change_trajectory(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    pops: list[list[dict]] = []
    trackers: list[dict] = []
    for interval in (1, 0):
        runner = EvolutionRunner(_tiny_runner_cfg(interval), run_dir=tmp_path / f"grid_{interval}")
        runner.run(verbose=False)
        pops.append([g.to_dict() for g in runner.population])
        trackers.append(runner.tracker.state_dict())
    # Interval 1 renders grids on generations 1 and 2 that interval 0 skips.
    assert any((tmp_path / "grid_1").rglob("gen_0001.png"))
    assert not any((tmp_path / "grid_0").rglob("gen_0001.png"))
    assert pops[0] == pops[1]
    assert trackers[0] == trackers[1]


# ---------------------------------------------------------------------------
# D6: burst injection must not reset the per-generation innovation cache
# ---------------------------------------------------------------------------


def test_d6_injection_keeps_generation_innovation_cache() -> None:
    tracker = InnovationTracker()
    pop = [_tiny_genome(s, tracker) for s in range(6)]
    for i, g in enumerate(pop):
        g.genome_id = 100 + i
    refined = _tiny_genome(99, tracker)
    refined.genome_id = 999

    # A core child registered a new edge earlier in this generation (after reproduction's reset).
    tracker.reset_generation()
    core_innov = tracker.get_conn_innovation(0, 1000)

    dummy = CascadingExaptationRunner.__new__(CascadingExaptationRunner)
    dummy.casc_cfg = CascadingConfig(
        burst_inject_exact=False,
        burst_inject_children=1,
        burst_inject_crossovers=0,
    )
    dummy.cfg = ExperimentConfig(cppn=CPPNConfig(init_hidden_nodes=0, render_size=8))
    dummy.cfg.neat.elitism = 1
    dummy.tracker = tracker
    dummy.rng = random.Random(3)
    dummy.lineage = CascadeLineageTracker()

    dummy._inject_burst_elite_into_population(
        next_pop=list(pop),
        rebased_elite=refined,
        current_population=pop,
        winner_idx=[0, 1],
        scores_list=[1.0] * len(pop),
    )
    assert dummy._last_injected_pop_count == 1
    # The same structural mutation later in this generation must reuse the cached innovation id.
    assert tracker.get_conn_innovation(0, 1000) == core_innov


# ---------------------------------------------------------------------------
# D8: niche buckets reject genotype-identical clones
# ---------------------------------------------------------------------------


def test_d8_genotype_signature_ignores_ids_and_disabled_genes() -> None:
    g = _tiny_genome(5)
    clone = g.clone(new_genome_id=12345, parent_ids=(g.genome_id,))
    assert genotype_signature(clone) == genotype_signature(g)
    conn = next(iter(clone.connections.values()))
    conn.weight += 0.25
    assert genotype_signature(clone) != genotype_signature(g)
    conn.weight -= 0.25
    conn.enabled = False
    assert genotype_signature(clone) != genotype_signature(g)


def test_d8_bucket_rejects_duplicate_genotype_with_free_capacity() -> None:
    g = _tiny_genome(5)
    clone = g.clone(new_genome_id=g.genome_id + 1000)
    mutant = g.clone(new_genome_id=g.genome_id + 2000)
    next(iter(mutant.connections.values())).weight += 0.5

    archive = MultiNicheBranchingArchive(elites_per_niche=3)
    assert archive.reject_duplicate_genotypes is True
    assert archive.insert(g, "eye", eot_margin=0.1, u_eot=0.1, bald_score=1.0, generation=0)["niche_added"]
    # A twin within jitter noise of the stored score is rejected although two slots are free.
    res = archive.insert(clone, "eye", eot_margin=0.1002, u_eot=0.2, bald_score=1.0, generation=1)
    assert not res["niche_added"]
    assert len(archive.niches["eye"]) == 1
    assert archive.niches["eye"][0].genome.genome_id == g.genome_id
    # A clearly better twin replaces its twin in place instead of taking a second slot.
    res = archive.insert(clone, "eye", eot_margin=0.2, u_eot=0.2, bald_score=1.0, generation=1)
    assert res["niche_added"]
    assert len(archive.niches["eye"]) == 1
    assert archive.niches["eye"][0].genome.genome_id == clone.genome_id
    # A genotypically distinct candidate is still admitted.
    assert archive.insert(mutant, "eye", eot_margin=0.05, u_eot=0.05, bald_score=1.0, generation=2)["niche_added"]
    assert len(archive.niches["eye"]) == 2
    # The same genotype is allowed in a different niche.
    assert archive.insert(clone, "skull", eot_margin=0.2, u_eot=0.2, bald_score=1.0, generation=1)["niche_added"]

    legacy = MultiNicheBranchingArchive(elites_per_niche=3, reject_duplicate_genotypes=False)
    legacy.insert(g, "eye", eot_margin=0.1, u_eot=0.1, bald_score=1.0, generation=0)
    assert legacy.insert(clone, "eye", eot_margin=0.2, u_eot=0.2, bald_score=1.0, generation=1)["niche_added"]
    assert len(legacy.niches["eye"]) == 2


def test_d8_flag_round_trips_and_old_checkpoints_default_off() -> None:
    archive = MultiNicheBranchingArchive(reject_duplicate_genotypes=True)
    state = archive.state_dict()
    assert state["reject_duplicate_genotypes"] is True
    restored = MultiNicheBranchingArchive(reject_duplicate_genotypes=False)
    restored.load_state_dict(state)
    assert restored.reject_duplicate_genotypes is True

    old_state = {k: v for k, v in state.items() if k != "reject_duplicate_genotypes"}
    restored_old = MultiNicheBranchingArchive()
    restored_old.load_state_dict(old_state)
    assert restored_old.reject_duplicate_genotypes is False


# ---------------------------------------------------------------------------
# C14: missing lineage winner raises instead of silently using population[0]
# ---------------------------------------------------------------------------


def _write_fake_run(run_dir: Path, ckpt_name: str, lineage_ids: list[int] | None) -> list[Genome]:
    pop = [_tiny_genome(s) for s in range(3)]
    for i, g in enumerate(pop):
        g.genome_id = 10 + i
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.save(
        {
            "generation": 1,
            "config": {"cppn": {"render_size": 8, "init_hidden_nodes": 0}},
            "population": [g.to_dict() for g in pop],
        },
        run_dir / "checkpoints" / ckpt_name,
    )
    if lineage_ids is not None:
        lineage = [{"gen": 1, "genome_id": gid, "bald_score": 1.0 + j} for j, gid in enumerate(lineage_ids)]
        (run_dir / "lineage.json").write_text(json.dumps(lineage), encoding="utf-8")
    return pop


@pytest.mark.parametrize("lineage_ids", [None, [777]])
def test_c14_ufr_forgetting_raises_without_lineage_winner(tmp_path: Path, lineage_ids: list[int] | None) -> None:
    mod = _load_script("run_ufr_forgetting.py")
    _write_fake_run(tmp_path, "gen_0001.pt", lineage_ids)
    with pytest.raises(RuntimeError, match="lineage winner"):
        mod.load_winner_from_run(tmp_path, "gen_0001.pt", torch.device("cpu"))


@pytest.mark.parametrize("lineage_ids", [None, [777]])
def test_c14_kumar_alignment_raises_without_lineage_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lineage_ids: list[int] | None
) -> None:
    mod = _load_script("run_kumar_alignment.py")
    _write_fake_run(tmp_path, "gen_0001.pt", lineage_ids)
    monkeypatch.setattr(mod, "HERO_CHECKPOINTS", {0: (tmp_path, "gen_0001.pt")})
    with pytest.raises(RuntimeError, match="lineage winner"):
        mod.load_hero_checkpoint(0, torch.device("cpu"))


# ---------------------------------------------------------------------------
# C8: every reported interval is the paired t interval, with neutral key names
# ---------------------------------------------------------------------------

_A = [1.0, 1.4, 0.9, 1.6, 1.2]
_B = [0.8, 1.1, 1.0, 1.2, 0.9]
_EXPECTED = paired_t_interval(np.asarray(_A) - np.asarray(_B))


def _no_boot_keys(obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert "boot" not in str(k).lower(), k
            _no_boot_keys(v)


def test_c8_ablations_use_paired_t() -> None:
    mod = _load_script("run_ablations.py")
    assert not hasattr(mod, "_paired_bootstrap_ci")
    reg_a, reg_b = mod.PAIRED_COMPARISONS[0][1], mod.PAIRED_COMPARISONS[0][2]
    seeds = [1, 2, 3, 4, 5]
    per_regime = {
        reg_a: [{"m": v} for v in _A],
        reg_b: [{"m": v} for v in _B],
    }
    res = mod.compute_paired_comparisons(per_regime, seeds, ["m"])
    entry = next(iter(res.values()))["metrics"]["m"]
    assert entry["ci_method"] == "paired_t"
    assert entry["ci95_diff"] == pytest.approx(list(_EXPECTED))
    _no_boot_keys(res)


def test_c8_cascading_uses_paired_t() -> None:
    mod = _load_script("run_cascading_exaptation.py")
    assert not hasattr(mod, "_paired_bootstrap_ci")
    st = mod._paired_metric_stats(_A, _B, [1, 2, 3, 4, 5], higher_is_better=True)
    assert st["ci_method"] == "paired_t"
    assert st["ci95_diff"] == pytest.approx(list(_EXPECTED))
    _no_boot_keys(st)
    st_nan = mod._paired_metric_stats([*_A[:4], float("nan")], _B, [1, 2, 3, 4, 5])
    assert all(math.isnan(v) for v in st_nan["ci95_diff"])


def test_c8_phase10_uses_paired_t() -> None:
    mod = _load_script("run_phase10_ablation.py")
    assert not hasattr(mod, "_paired_bootstrap_ci")
    assert mod._paired_t_ci95(np.asarray(_A) - np.asarray(_B)) == pytest.approx(list(_EXPECTED))
    assert all(math.isnan(v) for v in mod._paired_t_ci95(np.array([0.1, float("nan")])))


def test_c8_semantic_emergence_uses_paired_t() -> None:
    mod = _load_script("run_semantic_emergence.py")
    ps = mod.compute_paired_stats(_A, _B, [1, 2, 3, 4, 5], higher_is_better=True)
    assert ps["ci_method"] == "paired_t"
    assert ps["ci95_diff"] == pytest.approx(list(_EXPECTED))
    _no_boot_keys(ps)
    ps_nan = mod.compute_paired_stats([*_A[:4], float("nan")], _B, [1, 2, 3, 4, 5], higher_is_better=True)
    assert all(math.isnan(v) for v in ps_nan["ci95_diff"])
    assert "ci95_diff" in ps_nan and "ci_method" in ps_nan

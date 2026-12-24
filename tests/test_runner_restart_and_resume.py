"""A second run in the same folder, a resumed run with barred elite copies, and the options of the archive and the bursts."""

from __future__ import annotations

import json
import random
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch

import efe_picbreeder.engine.branching_archive as ba
from efe_picbreeder.config import CPPNConfig, ExperimentConfig, load_config
from efe_picbreeder.cppn import InnovationTracker, create_initial_genome
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.engine.branching_archive import BranchingEvolutionRunner, MultiNicheBranchingArchive, genotype_signature
from efe_picbreeder.engine.cascading_exaptation import CascadingConfig, CascadingExaptationRunner
from efe_picbreeder.engine.exaptation import ExaptationBurstConfig, ExaptationBurstRunner
from efe_picbreeder.observer.semantic_efe import ABSTRACT_CONTROL_LABELS_10, CONCRETE_CONCEPT_LABELS_64, EoTSemanticEfeObserver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_branching_efe import _make_orthogonal_prototypes, _SyntheticDualEncoder  # noqa: E402
from test_cascading_exaptation import MockDualBackboneEncoder, _make_fast_exp_config, _make_mock_critic_factory, _make_mock_observer  # noqa: E402


def _rows(folder: Path) -> list[int]:
    return [int(json.loads(line)["gen"]) for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def _evolution(folder: Path, generations: int) -> EvolutionRunner:
    cfg = ExperimentConfig()
    cfg.evolution.pop_size, cfg.evolution.generations, cfg.evolution.seed, cfg.evolution.device = 6, generations, 3, "cpu"
    cfg.cppn.render_size, cfg.selection.num_parents, cfg.encoder.backend = 16, 3, "pixel"
    cfg.observer.rff_dim, cfg.observer.preseed_trivial = 16, False
    cfg.diagnostics.grid_interval = cfg.diagnostics.checkpoint_interval = 0
    return EvolutionRunner(cfg, encoder=PixelEncoder(target_size=4, normalize=True), run_dir=folder)


def _cascading(folder: Path, generations: int, **branching: Any) -> CascadingExaptationRunner:
    cfg = _make_fast_exp_config(generations=generations, pop_size=8)
    cfg.neat.crossover_rate = 1.0
    for name, value in branching.items():
        setattr(cfg.branching, name, value)
    return CascadingExaptationRunner(
        cfg=cfg, output_dir=folder, cascading_cfg=CascadingConfig(max_bursts=0, burst_preseed_trivial=False), encoder=MockDualBackboneEncoder(),
        observer=_make_mock_observer(), critic_factory=_make_mock_critic_factory(), archive_rank_by="eot_margin")


@pytest.mark.parametrize("make", [_evolution, _cascading])
def test_a_second_run_in_the_folder_replaces_the_first(make: Any, tmp_path: Path) -> None:
    kwargs = {"verbose": False} if make is _evolution else {"verbose": False, "render_showcase": False}
    make(tmp_path / "run", 5).run(**kwargs)
    make(tmp_path / "run", 3).run(**kwargs)
    assert _rows(tmp_path / "run") == [0, 1, 2]
    assert [p.name for p in (tmp_path / "run" / "checkpoints").glob("gen_*.pt")] == ["gen_0002.pt"]


# --- elite copies across a checkpoint --------------------------------------------------------------------------------

def _barred(folder: Path, generations: int, seed: int, resume: bool = False) -> BranchingEvolutionRunner:
    cfg = load_config(str(ROOT / "configs/semantic_branching_efe.yaml"))
    cfg.evolution.generations, cfg.evolution.pop_size, cfg.evolution.seed, cfg.evolution.device = generations, 8, seed, "cpu"
    cfg.cppn.render_size, cfg.selection.num_parents, cfg.encoder.jitter_views, cfg.observer.rff_dim = 16, 4, 1, 32
    cfg.diagnostics.checkpoint_interval, cfg.diagnostics.grid_interval = 3, 0
    obj, abstract = _make_orthogonal_prototypes(64, 10, dim=128, seed=5)
    observer = EoTSemanticEfeObserver(object_text_embeds=obj, abstract_text_embeds=abstract, concept_labels=CONCRETE_CONCEPT_LABELS_64,
                                      abstract_labels=ABSTRACT_CONTROL_LABELS_10, dino_dim=32, clip_dim=128, num_features=32, seed=7)
    return BranchingEvolutionRunner(cfg=cfg, output_dir=folder, branch_interval=2, branch_inject_count=1, observer=observer, resume=resume,
                                    encoder=_SyntheticDualEncoder(dino_dim=32, clip_dim=128, obj_protos=obj), bar_elite_copies=True)


def test_a_resumed_run_bars_the_copies_of_the_checkpoint(tmp_path: Path) -> None:
    for seed in (1, 2, 3):
        straight = _barred(tmp_path / f"straight{seed}", 7, seed)
        whole = straight.run(verbose=False, render_showcase=False)
        _barred(tmp_path / f"parts{seed}", 7, seed).run(verbose=False, render_showcase=False)
        for late in ("gen_0005.pt", "gen_0006.pt"):
            (tmp_path / f"parts{seed}" / "checkpoints" / late).unlink()  # as if the run had stopped after generation 3
        resumed = _barred(tmp_path / f"parts{seed}", 7, seed, resume=True)
        assert resumed._start_gen == 3
        summary = resumed.run(verbose=False, render_showcase=False)
        assert summary["elite_copies_barred_total"] == whole["elite_copies_barred_total"] == 2 * 6
        assert [genotype_signature(g) for g in resumed.population] == [genotype_signature(g) for g in straight.population]


def test_a_checkpoint_without_the_flags_is_resumed_with_a_warning(tmp_path: Path) -> None:
    _barred(tmp_path / "run", 4, 1).run(verbose=False, render_showcase=False)
    path = tmp_path / "run" / "checkpoints" / "gen_0002.pt"
    (tmp_path / "run" / "checkpoints" / "gen_0003.pt").unlink()
    state = torch.load(path, weights_only=True)
    torch.save({k: v for k, v in state.items() if not k.startswith("elite_cop")}, path)
    with pytest.warns(RuntimeWarning, match="elite copies"):
        _barred(tmp_path / "run", 4, 1, resume=True)


# --- options that the stored runs do not set -------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["branching", "cascading"])
def test_species_can_be_assigned_before_the_archive_takes_a_genome(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unassigned: dict[bool, int] = {}
    insert = MultiNicheBranchingArchive.insert
    for first in (False, True):
        seen: list[int] = []

        def _spy(self: MultiNicheBranchingArchive, genome: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(genome.species_id)
            return insert(self, genome, *args, **kwargs)

        monkeypatch.setattr(MultiNicheBranchingArchive, "insert", _spy)
        if kind == "cascading":
            runner: Any = _cascading(tmp_path / str(first), 4, speciate_before_archive=first)
        else:
            cfg = _make_fast_exp_config(generations=4, pop_size=8)
            cfg.neat.crossover_rate, cfg.branching.speciate_before_archive = 1.0, first
            runner = BranchingEvolutionRunner(cfg=cfg, output_dir=tmp_path / str(first), encoder=MockDualBackboneEncoder(), observer=_make_mock_observer())
        runner.run(verbose=False, render_showcase=False)
        unassigned[first] = sum(s < 0 for s in seen)
        assert ("speciate_before_archive" in runner.cfg.to_dict()["branching"]) is first
    assert unassigned[False] > 0 and unassigned[True] == 0


def test_the_crossover_rule_reaches_the_bursts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules: list[bool] = []
    init = ExaptationBurstRunner.__init__

    def _spy(self: ExaptationBurstRunner, config: ExaptationBurstConfig, **kwargs: Any) -> None:
        init(self, config, **kwargs)
        rules.append(self.burst_neat_cfg.tie_inherits_both)

    monkeypatch.setattr(ExaptationBurstRunner, "__init__", _spy)
    for i, both in enumerate((True, False)):
        cfg = _make_fast_exp_config(generations=2, pop_size=6)
        cfg.neat.tie_inherits_both = both
        small = CascadingConfig(burst_generations=1, burst_pop_size=4, burst_num_parents=2, burst_elitism=1, burst_preseed_trivial=False)
        runner = CascadingExaptationRunner(cfg=cfg, output_dir=tmp_path / str(i), cascading_cfg=small, encoder=MockDualBackboneEncoder(),
                                           observer=_make_mock_observer(), critic_factory=_make_mock_critic_factory(), archive_rank_by="eot_margin")
        entry = ba.NicheEntry(genome=runner.population[0], concept_label="eye", eot_margin=0.1, u_eot=0.1, bald_score=0.0, generation=0)
        runner._run_and_integrate_burst(0, "eye", entry, 0.1, verbose=False)
    assert rules == [True, False]
    assert "tie_inherits_both" not in ExaptationBurstConfig(target_concept="eye").to_dict()
    assert ExaptationBurstConfig(target_concept="eye", tie_inherits_both=False).to_dict()["tie_inherits_both"] is False


def test_an_archived_genome_is_signed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, tracker, rng = CPPNConfig(), InnovationTracker(initial_node_id=7), random.Random(0)
    archive = MultiNicheBranchingArchive(max_frontier_size=8, reject_frontier_copies=True)
    calls: list[int] = []
    monkeypatch.setattr(ba, "genotype_signature", lambda g, ndigits=6: (calls.append(g.genome_id), genotype_signature(g, ndigits))[1])
    for k in range(8):
        archive.insert(create_initial_genome(cfg, tracker, rng), "eye", eot_margin=-1.0, u_eot=0.0, bald_score=float(k), generation=0)
    assert len(archive.frontier_pool) == 8
    assert len(calls) <= 2 * 8  # each genome once as a candidate and once as an archived entry


def test_no_warning_without_the_bar(tmp_path: Path) -> None:
    cfg = _make_fast_exp_config(generations=2, pop_size=6)
    BranchingEvolutionRunner(cfg=cfg, output_dir=tmp_path, encoder=MockDualBackboneEncoder(), observer=_make_mock_observer()).run(verbose=False, render_showcase=False)
    cfg.evolution.generations = 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert BranchingEvolutionRunner(cfg=cfg, output_dir=tmp_path, encoder=MockDualBackboneEncoder(), observer=_make_mock_observer(), resume=True)._start_gen == 2

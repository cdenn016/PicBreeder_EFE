"""The elite-copy bar of the branching runner and of ``run_phase10_ablation.py --bar-elite-copies``."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

import efe_picbreeder.engine.branching_archive as ba
from efe_picbreeder.config import load_config
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG
from efe_picbreeder.observer.semantic_efe import ABSTRACT_CONTROL_LABELS_10, CONCRETE_CONCEPT_LABELS_64, EoTSemanticEfeObserver, zscore_1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_branching_efe import _make_orthogonal_prototypes, _SyntheticDualEncoder  # noqa: E402


def _runner(out: Path, bar: bool, lambda_epi: float = 1.0) -> ba.BranchingEvolutionRunner:
    cfg = load_config(str(ROOT / "configs/semantic_branching_efe.yaml"))
    cfg.evolution.generations, cfg.evolution.pop_size, cfg.evolution.seed, cfg.evolution.device = 5, 8, 7, "cpu"
    cfg.cppn.render_size, cfg.selection.num_parents, cfg.encoder.jitter_views, cfg.observer.rff_dim = 24, 4, 1, 64
    obj, abstract = _make_orthogonal_prototypes(64, 10, dim=128, seed=5)
    encoder = _SyntheticDualEncoder(dino_dim=32, clip_dim=128, obj_protos=obj)
    observer = EoTSemanticEfeObserver(
        object_text_embeds=obj, abstract_text_embeds=abstract, concept_labels=CONCRETE_CONCEPT_LABELS_64,
        abstract_labels=ABSTRACT_CONTROL_LABELS_10, dino_dim=32, clip_dim=128, lambda_epi=lambda_epi,
        lambda_prag=1.0, tau=20.0, gamma_amb=50.0, num_features=64, seed=7,
    )
    return ba.BranchingEvolutionRunner(cfg=cfg, output_dir=out, branch_interval=2, branch_inject_count=1, encoder=encoder, observer=observer, bar_elite_copies=bar)


def _copies_drawn(runner: ba.BranchingEvolutionRunner, monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Run the search; return the number of elite copies in all populations and the number drawn as parents."""
    seen = [0, 0]
    select = ba.boltzmann_select

    def spy(*args: object, **kwargs: object) -> object:
        chosen = select(*args, **kwargs)
        flags = [bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in runner.population]
        seen[0] += sum(flags)
        seen[1] += sum(flags[i] for i in chosen.parent_indices)
        return chosen

    monkeypatch.setattr(ba, "boltzmann_select", spy)
    runner.run(verbose=False, render_showcase=False)
    return seen[0], seen[1]


@pytest.mark.parametrize("lambda_epi", [1.0, 0.0])
def test_no_copy_is_drawn_when_the_bar_is_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lambda_epi: float) -> None:
    runner = _runner(tmp_path / "bar", bar=True, lambda_epi=lambda_epi)
    present, drawn = _copies_drawn(runner, monkeypatch)
    assert present > 0 and drawn == 0
    summary = json.loads((tmp_path / "bar" / "summary.json").read_text(encoding="utf-8"))
    assert summary["bar_elite_copies"] is True and summary["elite_copies_barred_total"] == present


def test_scores_are_standardized_over_the_other_candidates(tmp_path: Path) -> None:
    runner = _runner(tmp_path / "score", bar=True)
    images = runner.renderer.render_batch(runner.population)
    for g in runner.population[:2]:
        setattr(g, ELITISM_CLONE_FLAG, True)
    details = runner._encode_and_score_population(images)[1]
    full = runner._encode_and_score_all(images)[1]
    expected = zscore_1d(full.raw_bald[2:]) + zscore_1d(full.u_eot[2:])
    assert torch.isneginf(details.scores.score[:2]).all()
    assert torch.allclose(details.scores.score[2:].float(), expected.float(), atol=1e-5)


def test_default_leaves_the_scores_alone(tmp_path: Path) -> None:
    runner = _runner(tmp_path / "off", bar=False)
    images = runner.renderer.render_batch(runner.population)
    for g in runner.population[:2]:
        setattr(g, ELITISM_CLONE_FLAG, True)
    assert torch.equal(runner._encode_and_score_population(images)[1].scores.score, runner._encode_and_score_all(images)[1].scores.score)


@pytest.fixture(scope="module")
def ablation() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_phase10_ablation_bar", ROOT / "scripts" / "run_phase10_ablation.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fingerprint_and_folder_guard(tmp_path: Path, ablation: ModuleType) -> None:
    cfg = load_config(str(ROOT / "configs/semantic_branching_efe.yaml"))
    plain = ablation._compute_run_config_fingerprint(cfg, ablation.REGIMES[0])
    assert plain == ablation._compute_run_config_fingerprint(cfg, ablation.REGIMES[0], bar_elite_copies=False)
    assert plain != ablation._compute_run_config_fingerprint(cfg, ablation.REGIMES[0], bar_elite_copies=True)
    ablation.check_output_dir(tmp_path, True)
    (tmp_path / "summary.json").write_text(json.dumps({"protocol": {"num_parents": 12}}), encoding="utf-8")
    ablation.check_output_dir(tmp_path, False)
    with pytest.raises(SystemExit, match="choose another"):
        ablation.check_output_dir(tmp_path, True)

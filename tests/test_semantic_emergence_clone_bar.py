"""The elite-copy bar of ``run_semantic_emergence.py --bar-elite-copies``."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, DiagnosticsConfig, EncoderConfig, EvolutionConfig, ExperimentConfig, ObserverConfig, SelectionConfig
from efe_picbreeder.diagnostics.metrics import effective_rank, repeated_rows
from efe_picbreeder.diagnostics.semantic_emergence import BroadSemanticEfeObserver, CLIPSemanticScorer, FixedGoalClipObserver
from efe_picbreeder.encoder.multi import MultiBackboneEncoder
from efe_picbreeder.observer.rff_blr import RffBlrObserver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_semantic_emergence import _TinyDeterministicEncoder  # noqa: E402

GENERATIONS = 6


@pytest.fixture(scope="module")
def emergence() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_semantic_emergence_bar", ROOT / "scripts" / "run_semantic_emergence.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _TinyClipScorer(CLIPSemanticScorer):
    """The real scoring code on a random projection, without the CLIP weights."""

    def __init__(self) -> None:
        self._tiny = _TinyDeterministicEncoder(dim=40, seed=2)
        self.dim, self.device, self.tau = 40, torch.device("cpu"), 20.0
        eye = torch.eye(40)
        self.object_text_embeds, self.abstract_text_embeds = eye[:24], eye[24:30]
        self.object_prompts = self.object_short_labels = tuple(f"object {i}" for i in range(24))
        self.abstract_prompts = tuple(f"abstract {i}" for i in range(6))
        self.skull_idx, self.skull_text_embed = 0, eye[0]

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self._tiny.encode(images)


def _run(emergence: ModuleType, out: Path, regime: str, **bar: bool) -> Any:
    dino, clip = _TinyDeterministicEncoder(dim=16, seed=1), _TinyClipScorer()
    cfg = ExperimentConfig(
        evolution=EvolutionConfig(pop_size=8, generations=GENERATIONS, seed=42, device="cpu"),
        cppn=CPPNConfig(render_size=24, color_mode="hsv"),
        selection=SelectionConfig(mode="boltzmann", num_parents=4, beta=2.0),
        encoder=EncoderConfig(jitter_views=1, jitter_max_shift_px=1.0, alpha_jit=2.0),
        observer=ObserverConfig(rff_dim=32),
        diagnostics=DiagnosticsConfig(output_dir=str(out), exp_name=regime, grid_interval=50, checkpoint_interval=50),
    )
    if regime == "pure_epistemic":
        encoder, observer = dino, RffBlrObserver(embed_dim=16, num_features=32, seed=42)
    elif regime == "broad_semantic_efe":
        encoder = MultiBackboneEncoder(device="cpu", dinov2_encoder=dino, clip_encoder=clip)
        observer = BroadSemanticEfeObserver(clip.object_text_embeds, clip.abstract_text_embeds, dino_dim=16, clip_dim=40, num_features=32, seed=42)
    else:
        encoder, observer = clip, FixedGoalClipObserver(target_text_embed=clip.skull_text_embed)
    return emergence.run_single_regime(regime, regime, cfg, encoder, observer, dino, clip, out, preseed_broad=regime == "broad_semantic_efe", **bar)


@pytest.mark.parametrize("regime", ["pure_epistemic", "broad_semantic_efe", "fixed_goal_skull"])
def test_no_copy_wins_when_the_bar_is_on(tmp_path: Path, emergence: ModuleType, regime: str) -> None:
    run = _run(emergence, tmp_path, regime, bar_elite_copies=True)
    assert run.summary["bar_elite_copies"] is True
    assert run.summary["elite_copies_barred_total"] == 2 * (GENERATIONS - 1)
    assert run.summary["elite_copy_winners_total"] == 0
    assert all(math.isfinite(c["score_mean"]) and math.isfinite(c["aleatoric_mean"]) for c in run.gen_curves)
    json.dumps(run.summary, allow_nan=False)


def test_copies_win_without_the_bar_and_the_stored_summary_keeps_its_keys(tmp_path: Path, emergence: ModuleType) -> None:
    run = _run(emergence, tmp_path, "fixed_goal_skull")
    assert int(repeated_rows(run.winner_dino_embs).sum()) > 0
    assert not [k for k in run.summary if "elite_cop" in k or "without_repeats" in k]


def test_barred_summary_reads_the_archive_without_repeated_rows(tmp_path: Path, emergence: ModuleType) -> None:
    run = _run(emergence, tmp_path, "broad_semantic_efe", bar_elite_copies=True)
    rows = repeated_rows(run.winner_dino_embs)
    assert run.summary["dinov2_repeated_rows"] == int(rows.sum())
    assert run.summary["dinov2_archive_effective_rank_without_repeats"] == pytest.approx(effective_rank(run.winner_dino_embs[~rows]))


def _args(**over: Any) -> argparse.Namespace:
    base = dict(pop_size=48, num_parents=12, generations=100, render_size=112, jitter_views=1, lambda_prag=1.0, tau=20.0, top_k_ufr=5, ufr_sweeps=16)
    return argparse.Namespace(**{**base, **over})


def test_fingerprint_changes_only_when_the_bar_is_set(emergence: ModuleType) -> None:
    # The value of the code before the option was added, so stored runs still resume.
    plain = emergence._compute_run_fingerprint(_args(), 42, "pure_epistemic")
    assert plain == "11b9a44bcf34c7e8bd65256d5a4b1a63f91d74c2f7055954a787681919123343"
    assert plain == emergence._compute_run_fingerprint(_args(bar_elite_copies=False), 42, "pure_epistemic")
    assert plain != emergence._compute_run_fingerprint(_args(bar_elite_copies=True), 42, "pure_epistemic")


def test_a_folder_holds_runs_of_one_kind_only(tmp_path: Path, emergence: ModuleType) -> None:
    emergence.check_output_dir(tmp_path, True)  # an empty folder takes either kind
    (tmp_path / "per_seed").mkdir()
    record = tmp_path / "per_seed" / "seed_42_pure_epistemic.json"
    record.write_text(json.dumps({"run_config": {"pop_size": 48}}), encoding="utf-8")  # a stored run without the key
    emergence.check_output_dir(tmp_path, False)
    with pytest.raises(SystemExit, match="choose another"):
        emergence.check_output_dir(tmp_path, True)
    record.write_text(json.dumps({"run_config": {"bar_elite_copies": True}}), encoding="utf-8")
    emergence.check_output_dir(tmp_path, True)
    with pytest.raises(SystemExit, match="choose another"):
        emergence.check_output_dir(tmp_path, False)


def test_winner_embeddings_are_stored_in_archive_order(tmp_path: Path, emergence: ModuleType) -> None:
    run = _run(emergence, tmp_path, "fixed_goal_skull", bar_elite_copies=True)
    path = tmp_path / "winners.pt"
    emergence.save_winner_embeddings(run, path)
    stored = torch.load(path, weights_only=True)
    assert torch.equal(stored["dinov2"], run.winner_dino_embs) and torch.equal(stored["clip"], run.winner_clip_embs)
    assert stored["gens"] == [g for g in range(GENERATIONS) for _ in range(4)]

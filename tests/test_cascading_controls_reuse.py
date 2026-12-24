"""Reuse of finished arms in ``run_cascading_exaptation.py``, and its readings at equal length and equal number of niches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.diagnostics import effective_rank
from efe_picbreeder.engine.branching_archive import BranchingEvolutionRunner, MultiNicheBranchingArchive
from efe_picbreeder.provenance import build_provenance, write_provenance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_cascading_exaptation import MockDualBackboneEncoder, _make_fast_exp_config, _make_mock_observer  # noqa: E402
from test_paper1_small_corrections import _load  # noqa: E402

BASE = dict(outer_gens=4, pop_size=4, num_parents=2, max_bursts=1, burst_gens=1, burst_pop=4, burst_parents=2, burst_threshold=0.022, min_burst_gen=0,
            burst_cooldown=1, archive_rank_by="eot_margin", archive_dedup_cos=0.995, heldout_critic_views=4, heldout_critic_view_seed=8819, num_threads=1)
SEED, FLAT_GENS = 42, 5


@pytest.fixture(scope="module")
def script() -> ModuleType:
    return _load("run_cascading_exaptation")


def _args(**changed: Any) -> argparse.Namespace:
    return argparse.Namespace(**{**BASE, "flat_matched_injection": False, "heldout_critic_model": None, "resume": False, "eval_only": False, "force": False, **changed})


def _finished_seed(script: ModuleType, folder: Path, schedule: list[int]) -> None:
    """Three finished arms with empty archives, stamped as the stored runs are: with the fingerprint of the injection control."""
    stamp = script._compute_seed_fingerprint(_args(flat_matched_injection=True), SEED)
    for arm, gens in (("cascading_efe", 4), ("flat_branching", FLAT_GENS), ("flat_matched_injection", FLAT_GENS)):
        run = folder / f"seed_{SEED}" / arm
        (run / "checkpoints").mkdir(parents=True)
        torch.save({"archive": MultiNicheBranchingArchive().state_dict(), "archive_dino_embeddings": torch.eye(4), "archive_clip_embeddings": torch.eye(4),
                    "population": []}, run / "checkpoints" / f"gen_{gens - 1:04d}.pt")
        (run / "metrics.jsonl").write_text("".join(json.dumps({"gen": g, "revisit_rate": 0.0}) + "\n" for g in range(gens)), encoding="utf-8")
        stats = {"final_dino_erank": 1.0, "final_clip_erank": 1.0, "mean_late_revisit_rate": 0.0}
        summary = {"total_wall_time_s": 1.0, "diversity_stats": stats, "complexity_stats": {"final_mean_nodes": 1.0, "final_mean_conns": 1.0, "final_mean_depth": 1.0},
                   "eval_budget": {"total_evals": 20, "outer_evals": 16, "burst_evals": 4, "num_bursts_triggered": 1},
                   "burst_events": [{"outer_gen": g, "injected_pop_count": 1, "target_concept": "eye"} for g in schedule], "marker": arm}
        if arm != "flat_matched_injection":
            summary["config_fingerprint"] = stamp
        else:
            write_provenance(run, build_provenance({"fingerprint": stamp, "schedule": [1], "cfg": {}}, commit="c" * 40))
        (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


class _Evolved(Exception):
    pass


def _run_seed(script: ModuleType, folder: Path, args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch, flat: Any = None) -> dict[str, Any]:
    def _no_evolution(**kwargs: Any) -> None:
        raise _Evolved(Path(kwargs["output_dir"]).name)

    for name in ("CascadingExaptationRunner", "BranchingEvolutionRunner", "MatchedInjectionFlatRunner"):
        monkeypatch.setattr(script, name, flat if flat is not None and name == "BranchingEvolutionRunner" else _no_evolution)
    monkeypatch.setattr(script, "_audit_top3_ufr", lambda *a, **k: {})
    text = F.normalize(torch.randn(74, 8, generator=torch.Generator().manual_seed(0)), dim=-1)
    return script.run_single_seed(SEED, args, folder, torch.device("cpu"), SimpleNamespace(dino_dim=4, clip_dim=8), None, text[:64], text[64:], {})[0]


def test_a_new_control_keeps_the_finished_arms(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finished_seed(script, tmp_path, [1])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    args = _args(resume=True, flat_matched_injection=True, heldout_critic_model="some/critic")
    assert script._compute_seed_fingerprint(args, SEED) != json.loads((tmp_path / f"seed_{SEED}/flat_branching/summary.json").read_text())["config_fingerprint"]
    result = _run_seed(script, tmp_path, args, monkeypatch)
    assert result["stage2_controls"]["flat_matched_injection"]["total_evals"] == 20
    assert all(p.read_bytes() == content for p, content in before.items())


def test_an_interrupted_flat_arm_is_resumed_if_its_checkpoint_has_the_same_settings(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _flat(folder: Path, generations: int, **kwargs: Any) -> BranchingEvolutionRunner:
        return BranchingEvolutionRunner(cfg=_make_fast_exp_config(generations=generations, pop_size=6), output_dir=folder, encoder=MockDualBackboneEncoder(),
                                        observer=_make_mock_observer(), **kwargs)

    starts: list[int] = []

    def _resume(**kwargs: Any) -> None:
        passed = {k: kwargs[k] for k in ("resume", "config_fingerprint", "resume_fingerprints") if k in kwargs}
        starts.append(_flat(kwargs["output_dir"], FLAT_GENS, **passed)._start_gen)
        raise _Evolved("flat_branching")

    args = _args(resume=True, flat_matched_injection=True)
    for stamp in (script._compute_seed_fingerprint(args, SEED), "of other settings"):  # the first is the stamp of a seed with its control
        _finished_seed(script, tmp_path / str(len(starts)), [1])
        flat = tmp_path / str(len(starts)) / f"seed_{SEED}" / "flat_branching"
        (flat / "checkpoints" / f"gen_{FLAT_GENS - 1:04d}.pt").unlink()
        _flat(flat, 2, config_fingerprint=stamp).run(verbose=False, render_showcase=False)
        (flat / "summary.json").unlink()
        with pytest.raises(_Evolved, match="flat_branching"):
            _run_seed(script, flat.parents[1], args, monkeypatch, flat=_resume)
    assert starts == [2, 0]


def test_evaluation_only_does_not_evolve_the_injection_arm(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finished_seed(script, tmp_path, [1])
    args = _args(eval_only=True, flat_matched_injection=True)
    assert _run_seed(script, tmp_path, args, monkeypatch)["stage2_controls"]["flat_matched_injection"]["injection_schedule"] == [1]
    (tmp_path / f"seed_{SEED}/flat_matched_injection/summary.json").unlink()
    with pytest.raises(FileNotFoundError, match="injection"):
        _run_seed(script, tmp_path, args, monkeypatch)


def test_an_arm_of_other_settings_is_evolved_again(script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _finished_seed(script, tmp_path / "schedule", [2])  # the injection arm was run with another schedule
    with pytest.raises(_Evolved, match="flat_matched_injection"):
        _run_seed(script, tmp_path / "schedule", _args(resume=True, flat_matched_injection=True), monkeypatch)
    _finished_seed(script, tmp_path / "threshold", [1])
    with pytest.raises(_Evolved, match="cascading_efe"):
        _run_seed(script, tmp_path / "threshold", _args(resume=True, burst_threshold=0.5), monkeypatch)


def test_new_arms_are_stamped_without_the_controls(script: ModuleType) -> None:
    plain, accepted = script._arm_fingerprints(_args(flat_matched_injection=True, heldout_critic_model="some/critic"), SEED)
    assert plain == script._compute_seed_fingerprint(_args(), SEED) == script._arm_fingerprints(_args(), SEED)[0]
    assert accepted == {script._compute_seed_fingerprint(_args(flat_matched_injection=i, heldout_critic_model=c), SEED) for i in (False, True) for c in (None, "some/critic")}


def test_the_revisit_rate_is_compared_over_the_same_generations(script: ModuleType) -> None:
    summary = {"matched_eval_budget": {"cascading_efe_outer_gens": 14}, "head_to_head": {"cascading_efe": {}, "flat_branching": {}}}
    rows = [{"gen": g, "revisit_rate": 1.0 if g >= 14 or g < 10 else 0.25} for g in range(20)]
    script.add_matched_late_revisits(summary, {"cascading_efe": rows[:14], "flat_branching": rows})
    assert [h["matched_late_revisit_rate"] for h in summary["head_to_head"].values()] == [0.25, 0.25]
    assert script.HEAD_METRICS_DIRECTION["matched_late_revisit_rate"] is False and script.HEAD_METRICS_DIRECTION["mean_late_revisit_rate"] is False


def test_leader_ranks_are_compared_at_the_same_number_of_leaders(script: ModuleType) -> None:
    gen = torch.Generator().manual_seed(1)
    rows = [F.normalize(torch.randn(24, 32, generator=gen), dim=-1) for _ in range(5)]
    leaders = {"cascading_efe": [{"dino": z[:12], "clip": z[:12]} for z in rows], "flat_branching": [{"dino": z, "clip": z} for z in rows]}
    out = script.leader_ranks_at_equal_count(leaders, draws=50)
    res = out["cascading_efe_vs_flat_branching"]["niche_dino_erank"]
    gap_as_stored = np.mean([effective_rank(z[:12]) - effective_rank(z) for z in rows])
    assert list(out) == ["cascading_efe_vs_flat_branching"]
    assert res["mean_a"] == pytest.approx(np.mean([effective_rank(z[:12]) for z in rows]))
    assert gap_as_stored < -5 and abs(res["mean_diff"]) < 0.5  # the rows come from one distribution, so only their number differs


def test_the_second_correction_leaves_out_the_repeated_outcomes(script: ModuleType) -> None:
    rng = np.random.default_rng(0)
    summaries = {s: {"uniform_eval": {a: {k: float(rng.normal(loc=float(a == "cascading_efe"))) for k in script.STAGE2_HEAD_KEYS} for a in ("cascading_efe", "flat_branching")}}
                 for s in range(8)}
    family = script.aggregate_stage2_controls(list(summaries), summaries)["comparisons"]["cascading_efe_vs_flat_branching__archive_metrics"]
    assert {k for k, v in family.items() if "p_holm_without_repeats" not in v} == set(script.STAGE2_REPEATED_KEYS)
    own = {k: v["p_two_sided"] for k, v in family.items() if k not in script.STAGE2_REPEATED_KEYS}
    assert {k: family[k]["p_holm_without_repeats"] for k in own} == script.holm_adjust(own)
    assert {k: v["p_holm"] for k, v in family.items()} == script.holm_adjust({k: v["p_two_sided"] for k, v in family.items()})

"""Figure titles follow the data, and the Table 1 replot reads stored runs.

The Paper 1 ten-seed figures were drawn with titles that hard-coded five regimes
or five seeds. These tests pin the title helpers to the counts they are given and
check that ``load_ablation_runs_for_plot`` rebuilds the inputs of
``save_ablation_curves`` from a run folder without rerunning evolution.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_ablations  # noqa: E402
import run_semantic_emergence  # noqa: E402


def test_ablation_title_counts_regimes_and_seeds() -> None:
    title = run_ablations.ablation_figure_title(n_regimes=7, n_seeds=10, generations=200)
    assert "7 Regimes" in title
    assert "10 Seeds" in title
    assert "200 Generations" in title
    assert "5-Regime" not in title


def test_semantic_gallery_title_counts_seeds() -> None:
    seeds = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
    title = run_semantic_emergence.semantic_gallery_title(seeds=seeds, render_size=384, generations=100)
    assert "10 Seeds" in title
    assert "5-Seed" not in title
    assert "100 Gens" in title


def test_figure_labels_cover_every_regime_without_exact_rff() -> None:
    for regime, _cfg, _label in run_ablations.ALL_REGIMES:
        assert regime in run_ablations.FIGURE_LABELS
        assert regime in run_ablations.SHORT_LABELS
    assert "Exact" not in run_ablations.FIGURE_LABELS["full_rff_blr"]
    assert "Exact" not in run_ablations.SHORT_LABELS["full_rff_blr"]


def _write_run(run_dir: Path, regime: str, seed: int, generations: int, with_uniform: bool) -> None:
    run_dir.mkdir(parents=True)
    with (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as fh:
        for gen in range(generations + 2):  # extra lines must be ignored
            fh.write(json.dumps({"gen": gen, "effective_rank": float(gen), "mean_nodes": 9.0 + gen}) + "\n")
    (run_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "regime": regime,
                "seed": seed,
                "dinov2_effective_rank": 20.0 + seed,
                "clip_effective_rank": 10.0 + seed,
            }
        ),
        encoding="utf-8",
    )
    if with_uniform:
        (run_dir / "uniform_dinov2_archive.json").write_text(
            json.dumps(
                {
                    "curve_dinov2_effective_rank": [100.0 + g for g in range(generations)],
                    "curve_dinov2_koleo_entropy": [-1.0] * generations,
                    "curve_dinov2_revisit_rate": [0.5] * generations,
                }
            ),
            encoding="utf-8",
        )


def test_load_ablation_runs_for_plot_rebuilds_curves_and_eval(tmp_path: Path) -> None:
    generations = 4
    seeds = [1, 2]
    regimes = ["baseline_a_pixel_surprisal", "full_rff_blr"]
    for regime in regimes:
        for seed in seeds:
            _write_run(
                tmp_path / "runs" / f"{regime}_seed{seed}",
                regime,
                seed,
                generations,
                with_uniform=(regime == "baseline_a_pixel_surprisal"),
            )

    curves, evals, active = run_ablations.load_ablation_runs_for_plot(
        tmp_path / "runs", regimes=regimes, seeds=seeds, generations=generations
    )

    assert [r[0] for r in active] == regimes
    assert [len(curves[r]) for r in regimes] == [2, 2]
    assert all(len(run) == generations for r in regimes for run in curves[r])
    # The pixel regime takes its archive curves from the uniform DINOv2 re-encoding.
    assert curves["baseline_a_pixel_surprisal"][0][3]["uniform_dinov2_effective_rank"] == 103.0
    assert "uniform_dinov2_effective_rank" not in curves["full_rff_blr"][0][3]
    assert [e["seed"] for e in evals["full_rff_blr"]] == seeds


def test_load_ablation_runs_for_plot_refuses_missing_runs(tmp_path: Path) -> None:
    _write_run(tmp_path / "runs" / "full_rff_blr_seed1", "full_rff_blr", 1, 3, with_uniform=False)
    with pytest.raises(FileNotFoundError):
        run_ablations.load_ablation_runs_for_plot(
            tmp_path / "runs", regimes=["full_rff_blr"], seeds=[1, 2], generations=3
        )

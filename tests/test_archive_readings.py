"""Readings of winner archives that do not depend on their length, and the analysis of random-parent runs."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.diagnostics.metrics import koleo_entropy, late_revisit_rate_single_space, repeated_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_paper1_small_corrections import _load  # noqa: E402


def _unit(n: int, d: int, seed: int) -> torch.Tensor:
    return F.normalize(torch.randn((n, d), generator=torch.Generator().manual_seed(seed)), dim=-1)


def test_repeated_rows_marks_the_later_of_two_equal_rows() -> None:
    e = torch.eye(4)
    assert repeated_rows(torch.stack([e[2], e[0], e[2], e[1], e[0], e[2]])).tolist() == [False, False, True, False, True, True]
    assert repeated_rows(torch.zeros(0, 3)).tolist() == []


def test_a_look_back_ignores_older_originals() -> None:
    e = torch.eye(8)
    archive, gens = torch.stack([e[0], e[1], e[2], e[3], e[4], e[0], e[4]]), [0, 1, 2, 3, 4, 6, 7]
    rate = lambda **kw: late_revisit_rate_single_space(archive, gens, start_gen=5, min_gen_gap=2, **kw)  # noqa: E731
    assert rate() == pytest.approx(1.0) and rate(max_gen_gap=6) == pytest.approx(1.0)
    assert rate(max_gen_gap=4) == pytest.approx(0.5)  # generation 0 lies six generations before generation 6


def test_the_branching_analysis_reads_archives_at_equal_length() -> None:
    mod = _load("analyze_branching_500")
    z = _unit(40, 6, 0)
    z[10], z[30] = z[8], z[2]
    margins = [1.0 if i in (10, 30, 5) else -1.0 for i in range(40)]
    ckpt = {"archive_dino_embeddings": z, "archive_clip_embeddings": _unit(40, 5, 1), "archive_gens": [i // 2 for i in range(40)], "all_winner_margins": margins,
            "config": {"diagnostics": {"revisit_min_gen_gap": 3}}}
    out = mod.archive_readings(ckpt, lookbacks=(4,), sizes=(20, 40, 80))
    assert out["repeated_winners"] == 2 and out["repeated_winner_share"] == pytest.approx(0.05)
    assert out["positive_margin_frac"] == pytest.approx(3 / 40) and out["positive_margin_frac_without_repeats"] == pytest.approx(1 / 38)
    assert out["late_revisit_rate"] >= 0.5 / 17 and out["late_revisit_rate_by_lookback"]["4"] <= out["late_revisit_rate"] - 0.5 / 17 + 1e-9
    assert set(out["effective_rank_at"]) == {"20", "40"}


def test_the_readings_need_no_encoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("analyze_branching_500")
    (tmp_path / "checkpoints").mkdir()
    torch.save({"archive_dino_embeddings": _unit(12, 4, 0), "archive_clip_embeddings": _unit(12, 4, 1), "archive_gens": list(range(12)), "all_winner_margins": [1.0] * 12,
                "config": {"diagnostics": {"revisit_min_gen_gap": 3}}}, tmp_path / "checkpoints" / "gen_0011.pt")
    monkeypatch.setattr(mod, "DINOv2Encoder", lambda **_: pytest.fail("an encoder was built"))
    monkeypatch.setattr(sys, "argv", ["x", "--input-dir", str(tmp_path), "--archive-readings-only", "--device", "cpu"])
    mod.main()
    assert json.loads((tmp_path / "archive_readings.json").read_text(encoding="utf-8"))["num_winners"] == 12


def test_spacing_of_all_rows_counts_every_copy() -> None:
    mod = _load("analyze_knn_clone_control")
    z = _unit(60, 8, 3)
    z[1::4] = z[0::4]  # every other pair holds one image twice
    m = mod.archive_metrics(z, [i // 4 for i in range(60)], max_samples=40)
    assert m["koleo_all_rows"] == pytest.approx(koleo_entropy(z, max_samples=60), abs=1e-9)
    assert m["koleo_raw"] == pytest.approx(koleo_entropy(z, max_samples=40), abs=1e-9)
    assert m["koleo_all_rows"] < m["koleo_raw"] - 1.0 and dict(mod.METRICS)["koleo_all_rows"] is True


def test_the_random_parent_runs_are_scored_against_rff_blr(tmp_path: Path) -> None:
    mod = _load("score_random_parent_archives")
    for folder, arm, spread in (("random", "uniform_random_barred_one_parent", 0.2), ("rff", mod.RFF_ARM, 2.0)):
        for seed in (1, 2):
            run = tmp_path / folder / "runs" / f"{arm}_seed{seed}"
            (run / "checkpoints").mkdir(parents=True)
            rows = torch.ones(48, 5) + spread * torch.randn((48, 5), generator=torch.Generator().manual_seed(seed))
            torch.save({"archive_embeddings": rows, "archive_gens": [i // 4 for i in range(48)]}, run / "checkpoints" / "gen_0199.pt")
            (run / "metrics.jsonl").write_text(json.dumps({"gen": 199, "mean_nodes": 30.0}) + "\n", encoding="utf-8")
    call = ["--random-dir", str(tmp_path / "random"), "--rff-dir", str(tmp_path / "rff"), "--num-winners", "20", "--num-threads", "1"]
    mod.main([*call, "--seeds", "1", "2"])
    out = json.loads((tmp_path / "random" / "archive_analysis_uniform_random_barred_one_parent.json").read_text(encoding="utf-8"))
    spacing = out["rff_blr_minus_random_parents"]["log_spacing"]
    assert spacing["ratio"] == pytest.approx(math.exp(spacing["mean_diff"])) and spacing["ratio"] > 1.5 and spacing["a_wins"] == 2
    assert set(out["per_run"]["random_parents"][0]) == set(mod.METRICS)
    with pytest.raises(SystemExit, match="missing final checkpoints"):
        mod.main([*call, "--seeds", "1", "3"])

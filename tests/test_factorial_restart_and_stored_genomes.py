"""The selection-versus-growth factorial after an interruption, and audits of the genomes that a finished run stored.

Populations have six genomes, runs four generations and pictures 16 pixels; a pixel encoder stands in for the image model.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.cppn import Genome
from efe_picbreeder.encoder import PixelEncoder

ROOT = Path(__file__).resolve().parents[1]
SMALL = ["--seeds", "42", "137", "--cells", "G-DRIFT", "F-DRIFT", "R-MATCHED", "--generations", "4", "--pop-size", "6", "--num-parents", "3",
         "--render-size", "16", "--genomes-per-cell", "2", "--winner-window", "2", "--n-hidden", "3", "--n-conns", "10", "--num-sweeps", "2",
         "--forget-steps", "1", "--num-threads", "1"]


def _load(name: str) -> ModuleType:
    """Import a script without letting it set more than one thread."""
    argv, sys.argv = sys.argv, [name, "--num-threads", "1"]
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    torch.set_num_threads(1)
    return module


@pytest.fixture
def factorial(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr("efe_picbreeder.encoder.DINOv2Encoder", lambda **kw: PixelEncoder(target_size=8))
    return _load("run_selection_growth_factorial")


def _summary(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "summary.json").read_text(encoding="utf-8"))


def _without_times(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _without_times(v) for k, v in obj.items() if not k.endswith("wall_s")}
    return [_without_times(v) for v in obj] if isinstance(obj, list) else obj


def test_a_restarted_run_keeps_the_finished_seeds_and_logs_every_generation_once(
    factorial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    whole, broken = tmp_path / "whole", tmp_path / "broken"
    factorial.main([*SMALL, "--output-dir", str(whole)])
    audit, made = factorial.audit_genome_against_twins, []

    def _stops_in_the_second_seed(genome: Genome, *args: Any, **kwargs: Any) -> dict[str, Any]:
        made.append(kwargs["sweep_seed"])
        if len([s for s in made if s == 1137]) == 2:
            raise KeyboardInterrupt
        return audit(genome, *args, **kwargs)

    monkeypatch.setattr(factorial, "audit_genome_against_twins", _stops_in_the_second_seed)
    with pytest.raises(KeyboardInterrupt):
        factorial.main([*SMALL, "--output-dir", str(broken)])
    assert not (broken / "summary.json").exists() and [p.name for p in (broken / "seeds").glob("*.json")] == ["seed42.json"]
    monkeypatch.setattr(factorial, "audit_genome_against_twins", audit)
    capsys.readouterr()
    factorial.main([*SMALL, "--output-dir", str(broken)])  # the same command again
    out = capsys.readouterr().out
    assert "seed=42 was finished before" in out and "evolve G-DRIFT seed=42" not in out and "evolve G-DRIFT seed=137" in out
    assert _without_times(_summary(broken)["records"]) == _without_times(_summary(whole)["records"])
    for run in (broken / "runs").iterdir():
        assert len((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 4, run.name
    with pytest.raises(SystemExit, match="other settings"):
        (broken / "summary.json").rename(broken / "old.json")
        factorial.main([*SMALL, "--output-dir", str(broken), "--forget-lr", "1e-4"])


def test_the_replay_names_a_log_of_another_length_and_goes_on(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    replay = _load("replay_random_parents")
    argv = ["--copies", "eligible", "--rules", "both", "--generations", "3", "--pop-size", "6", "--num-parents", "3", "--genomes-per-seed", "2",
            "--num-threads", "1", "--stored-dir", str(tmp_path)]
    logs = {s: tmp_path / replay.STORED_RUNS["eligible", "both"].format(seed=s) / "metrics.jsonl" for s in (1, 2)}
    sizes = {s: replay.replay(replay.run_config("eligible", "both", s, replay.build_parser().parse_args(argv)), False)[0] for s in logs}
    for (seed, path), times in zip(logs.items(), (1, 2)):  # the second log holds an interrupted run and its repetition
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps({"mean_nodes": n, "mean_conns": c}) + "\n" for n, c in sizes[seed]) * times, encoding="utf-8")
    row = replay.main([*argv, "--seeds", "1", "2", "--output", str(tmp_path / "table.json")])["rows"][0]
    assert row["runs_compared"] == 1 and row["largest_difference_from_runs"] == 0.0
    assert row["per_seed"][1]["generations_logged"] == 6 and "generations_logged" not in row["per_seed"][0]
    assert (tmp_path / "table.json").exists() and "holds 6 generations and the replay 3; not compared" in capsys.readouterr().out


def test_a_finished_run_ends_without_an_error_only_when_asked_and_with_its_settings(
    factorial: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [*SMALL, "--cells", "R-CONSTRUCT", "--output-dir", str(tmp_path)]
    factorial.main(argv)
    before = (tmp_path / "summary.json").read_bytes()
    with pytest.raises(SystemExit, match="holds a finished run"):
        factorial.main(argv)
    factorial.main([*argv, "--resume"])
    assert "holds this run, finished" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="holds a finished run"):
        factorial.main([*argv, "--resume", "--forget-lr", "1e-4"])
    assert (tmp_path / "summary.json").read_bytes() == before


def test_the_recount_reads_the_genomes_that_a_run_stored(factorial: ModuleType, tmp_path: Path) -> None:
    factorial.main([*SMALL, "--output-dir", str(tmp_path)])
    recount = _load("recount_live_units")
    for checkpoint in tmp_path.rglob("*.pt"):
        checkpoint.unlink()
    items = list(recount.factorial(tmp_path))
    audited = [a for cells in _summary(tmp_path)["records"].values() for rec in cells.values() for a in rec["audits"]]
    assert [i[3].to_dict() for i in items] == [a["genome"] for a in audited if recount.render_is_fp32_determined(a)]
    assert all(recount.recount(i[3], i[4], i[5], i[6], render_size=16, sweeps=False)["reproduced"] for i in items)


def test_stored_genomes_are_audited_without_evolving_again(factorial: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first, late, again = tmp_path / "first", tmp_path / "late", tmp_path / "again"
    factorial.main([*SMALL, "--output-dir", str(first)])
    run = _summary(first)
    assert "genomes_from" not in run["protocol"] and "selection" not in run["protocol"]  # as in the runs made before the options
    monkeypatch.setattr(factorial, "evolve_cell", lambda *a, **k: pytest.fail("evolved again"))
    source = ["--genomes-from", str(first / "summary.json")]
    factorial.main([*SMALL, *source, "--output-dir", str(late)])
    factorial.main([*SMALL, *source, "--selection", "primary", "--output-dir", str(again)])
    for seed in ("42", "137"):
        for cell in ("G-DRIFT", "F-DRIFT"):
            stored = run["records"][seed][cell]
            assert [a["genome"] for a in _summary(late)["records"][seed][cell]["audits"]] == stored["selection"]["final_window_genomes"]
            assert _without_times(_summary(again)["records"][seed][cell]["audits"]) == _without_times(stored["audits"])
        matched = _summary(late)["records"][seed]["R-MATCHED"]["matched_to"]
        assert [m["genome_id"] for m in matched] == [g["genome_id"] for g in run["records"][seed]["G-DRIFT"]["selection"]["final_window_genomes"]]
    with pytest.raises(SystemExit, match="evolved with other settings"):
        factorial.main([*SMALL, *source, "--drift-crossover", "one_parent", "--output-dir", str(tmp_path / "other")])

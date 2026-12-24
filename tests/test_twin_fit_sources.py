"""The table of twin comparisons by fit limit: which summaries it accepts, and what it says about failed fine-tuning.

All records are made by hand; no network is built.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from efe_picbreeder.diagnostics.selector_ufr import aggregate_selector_ufr, twin_spread_summary

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1, 2, 3, 4]
HELD_OUT, FINAL = "dense_forget_held_out_mse", "dense_forget_in_mask_mse_final"


@pytest.fixture(scope="module")
def twin_fit() -> ModuleType:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import analyze_twin_fit
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return analyze_twin_fit


def _record(seed: int, evolved: float, final: float = 0.001, r2: float = 0.97) -> dict[str, Any]:
    """An audit with three twins of one fit, as stored before the starting error was kept."""
    twins = [{"twin_index": k, "dense_twin_r2": r2, "dense_twin_psnr": 30.0, "novel_map_fraction": 0.9, FINAL: 0.001} for k in range(3)]
    spread = {HELD_OUT: twin_spread_summary(evolved, [0.01] * 3), "novel_map_fraction": twin_spread_summary(0.5, [0.9] * 3)}
    return {"seed": seed, "rank": 0, "audit": {"genome_id": seed, "evolved": {FINAL: final}, "twins": twins, "twin_spread": spread}}


RECORDS = {"efe_rff_blr": [_record(s, 0.02 + 0.001 * s) for s in SEEDS],
           "uniform_random": [_record(s, 0.3 if s < 3 else 0.02 + 0.001 * s, final=0.2 if s < 3 else 0.001) for s in SEEDS]}


@pytest.mark.parametrize("rule", [{"r2_min": 0.95, "psnr_min": None}, {"r2_min": 0.99, "psnr_min": 38.0}])
def test_a_summary_is_checked_under_the_fit_rule_that_it_states(twin_fit: ModuleType, rule: dict[str, Any]) -> None:
    stored = aggregate_selector_ufr(RECORDS, SEEDS, **rule)
    assert str(rule["r2_min"]) in twin_fit.check_stored_rule(RECORDS, SEEDS, stored)
    if rule["psnr_min"] is None:
        stored["per_arm"]["efe_rff_blr"][HELD_OUT]["evolved_vs_twin"]["mean_a"] += 1e-3
        with pytest.raises(RuntimeError, match="recomputed"):
            twin_fit.check_stored_rule(RECORDS, SEEDS, stored)


def test_forgetting_is_repeated_without_the_genomes_whose_edit_failed(twin_fit: ModuleType) -> None:
    entry = twin_fit.analyze_audits(RECORDS, SEEDS)["by_limit"][0]
    assert entry["r2_min"] is None
    before, after = entry["arms"]["uniform_random"][HELD_OUT], entry["without_failed_edits"]["arms"]["uniform_random"][HELD_OUT]
    assert (before["n"], after["n"]) == (4, 2) and before["mean_a"] > 0.1 > after["mean_a"]
    assert entry["without_failed_edits"]["runs"]["uniform_random"]["num_not_learned"] == 2
    assert "novel_map_fraction" not in entry["without_failed_edits"]["arms"]["uniform_random"]  # not a forgetting metric


def test_tables_with_other_probe_settings_are_not_compared(twin_fit: ModuleType, tmp_path: Path) -> None:
    probe = {"num_twins": 3, "render_size": 112, "num_sweeps": 16, "forget_steps": 150, "forget_lr": 3e-3}
    selector, random_nets = tmp_path / "selector.json", tmp_path / "random.json"
    selector.write_text(json.dumps({"protocol": {"audit": {**probe, "forget_lr": 1e-4}}, "seeds": SEEDS, "records": {}}), encoding="utf-8")
    random_nets.write_text(json.dumps({"audit": probe, "records": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="forget_lr"):
        twin_fit.main(["--selector-summary", str(selector), "--random-summary", str(random_nets), "--output-dir", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
    # Without paths of their own both tables, and the networks behind them, are those of the checkout that --root names.
    folder = tmp_path / "outputs" / "paper1"
    for name, table in (("selector_ablated_ufr_dense_v2", selector), ("rconstruct_twins", random_nets)):
        (folder / name).mkdir(parents=True)
        (folder / name / "summary.json").write_bytes(table.read_bytes())
    with pytest.raises(SystemExit, match="forget_lr"):
        twin_fit.main(["--root", str(tmp_path)])


def test_networks_are_loaded_from_the_checkout_that_is_named(twin_fit: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_kumar_alignment as heroes
        import run_object_ufr_showdown as objects
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    for module, names in ((heroes, ("ROOT", "UFR_RUNS_DIR", "HERO_CHECKPOINTS")), (objects, ("ROOT", "BURSTS_DIR"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))  # given back after the test
    for folder, content in ((twin_fit.KUMAR_DIR, {"seeds": [42], "per_seed": {"42": {}}}), (twin_fit.OBJECT_DIR, {"per_object": {o: {} for o in objects.OBJECTS}})):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "summary.json").write_text(json.dumps(content), encoding="utf-8")
    for analyze, module in ((twin_fit.analyze_heroes, heroes), (twin_fit.analyze_objects, objects)):
        with pytest.raises(FileNotFoundError) as missing:
            analyze(tmp_path)
        assert str(tmp_path) in str(missing.value) and module.ROOT == tmp_path

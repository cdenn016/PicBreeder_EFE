"""The analysis of the selection-versus-growth factorial: which runs it reads, what it refuses to mix, and what it describes.

All records are made by hand; no network is built.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
CELLS = ("G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT")
METRICS = ("novel_map_fraction_active", "pca_active_hidden_sym_energy", "novel_map_fraction", "num_novel_maps", "raw_hidden_sym_energy",
           "raw_active_hidden_sym_energy", "col_sweep_sym_preservation", "dense_forget_held_out_mse", "dense_forget_dinov2_drift")
S1 = "S1: G-EFE < G-DRIFT"


@pytest.fixture(scope="module")
def analysis() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_sgf_sources", ROOT / "scripts" / "analyze_selection_growth_factorial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _audit(value: float, hidden: int = 5, **more: float) -> dict[str, Any]:
    return {"genome_id": 0, "num_hidden_nodes": hidden, "num_enabled_conns": 3 * hidden, "layerize_fp32_sensitivity": 0.0,
            "evolved": {**{m: value for m in METRICS}, **more}}


def _run(cells: tuple[str, ...] = CELLS, **protocol: Any) -> dict[str, Any]:
    """Three seeds with one audit per cell, whose values rise with the position of the cell and with the seed.

    One random graph is matched to every growth cell, as in the runs.
    """
    records = {str(s): {c: {"audits": [_audit(0.1 * i + 0.01 * s * (i + 1))]} for i, c in enumerate(cells)} for s in (1, 2, 3)}
    growth = [c for c in cells if c.startswith("G-")]
    for s, row in records.items():
        row["R-MATCHED"] = {"matched_to": [{"cell": c, "genome_id": 0} for c in growth], "audits": [_audit(0.9 + 0.01 * int(s)) for _ in growth]}
    return {"protocol": {"forget_lr": 1e-4, "cells": list(cells), **protocol}, "records": records}


def test_the_analysis_lies_beside_its_run_and_names_it(analysis: ModuleType, tmp_path: Path) -> None:
    folder = tmp_path / "other_run"
    folder.mkdir()
    src = folder / "summary.json"
    src.write_text(json.dumps(_run(color_mode="hsv")), encoding="utf-8")
    analysis.main(["--summary", str(src)])
    stored = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
    assert stored["sources"]["summary"]["path"] == src.as_posix() and stored["sources"]["summary"]["protocol"]["color_mode"] == "hsv"
    assert len(stored["sources"]["summary"]["sha256"]) == 64 and (folder / "analysis.json.provenance.json").exists()


def test_cells_of_another_color_mode_or_another_count_of_live_units_are_refused(analysis: ModuleType) -> None:
    first = _run()  # a run made before the color mode was an option; its cells are RGB
    with pytest.raises(ValueError, match="color_mode"):
        analysis.analyze(first, _run(("G-DRIFT",), color_mode="hsv"))
    analysis.analyze(first, _run(("G-DRIFT",), color_mode="rgb", drift_crossover="one_parent"))
    with pytest.raises(ValueError, match="selection"):
        analysis.analyze(first, _run(("G-DRIFT",), genomes_from="summary.json", selection="final_window"))
    recounted = _run(("G-DRIFT",))
    for row in recounted["records"].values():
        row["G-DRIFT"]["audits"][0]["evolved"]["num_novel_live_maps"] = 3.0
    with pytest.raises(ValueError, match="live units"):
        analysis.analyze(first, recounted)


def test_wins_count_the_better_value_of_each_metric(analysis: ModuleType) -> None:
    out = analysis.analyze(_run())["secondary"]  # every value of G-EFE lies below that of G-DRIFT
    assert out["col_sweep_sym_preservation"][S1]["a_wins"] == 0 and out["col_sweep_sym_preservation"][S1]["b_wins"] == 3
    assert out["raw_hidden_sym_energy"][S1]["a_wins"] == 3


def test_the_sizes_behind_a_contrast_and_the_contrasts_of_the_design_are_given(analysis: ModuleType) -> None:
    run = _run()
    run["records"]["2"]["G-DRIFT"]["audits"][0] |= {"num_hidden_nodes": 11}
    out = analysis.analyze(run)
    assert out["sizes"][S1]["mean_hidden_nodes"] == [5.0, 7.0] and out["sizes"][S1]["largest_difference_in_hidden_nodes_on_a_seed"] == 6.0
    table = out["per_seed_cell_means"]["novel_map_fraction_active"]
    interaction = [(r["G-EFE"] - r["G-DRIFT"]) - (r["F-EFE"] - r["F-DRIFT"]) for r in table.values()]
    block = out["design_contrasts"]["novel_map_fraction_active"]
    assert block["interaction (G-EFE - G-DRIFT) - (F-EFE - F-DRIFT)"]["mean_diff"] == pytest.approx(sum(interaction) / 3)
    assert block["F-EFE - F-DRIFT"]["n"] == 3
    assert set(out["superiority"]["novel_map_fraction_active"]) == {name for name, *_ in analysis.SUPERIORITY}  # the registered family alone


def test_forgetting_is_repeated_without_networks_that_did_not_learn(analysis: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run()
    ratio, final, held_out = "dense_forget_in_mask_adaptation_ratio", "dense_forget_in_mask_mse_final", "dense_forget_held_out_mse"
    for seed, row in run["records"].items():
        row["G-DRIFT"]["audits"] = [_audit(0.1, **{ratio: 0.5, held_out: 0.01}), _audit(0.1, **{ratio: 1.2, held_out: 0.07})]
        row["G-EFE"]["audits"] = [_audit(0.1, **{final: 0.07 if seed == "1" else 0.001, held_out: 0.02})]  # no starting error stored
    src = tmp_path / "summary.json"
    src.write_text(json.dumps(run), encoding="utf-8")
    analysis.main(["--summary", str(src)])
    assert "still hold failed networks" in capsys.readouterr().out
    out = analysis.analyze(run)["forgetting"]
    assert out["networks_per_cell"]["G-DRIFT"] == {"networks": 6, "not_learned": 3, "unknown": 0}
    assert out["networks_per_cell"]["G-EFE"] == {"networks": 3, "not_learned": 1, "unknown": 2}
    before, after = (out[k][held_out]["contrasts"][S1] for k in ("all_networks", "without_networks_that_did_not_learn"))
    assert (before["mean_b"], before["n"], before["a_wins"]) == (pytest.approx(0.04), 3, 3)
    assert (after["mean_b"], after["n"], after["a_wins"]) == (pytest.approx(0.01), 2, 0)
    assert all(math.isfinite(v) for v in out["all_networks"][held_out]["cell_means"].values())


def test_a_run_with_some_of_the_cells_is_analyzed_alone(analysis: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "summary.json"
    src.write_text(json.dumps(_run(("G-DRIFT",))), encoding="utf-8")  # the drift cell and the random graphs of its sizes
    analysis.main(["--summary", str(src)])
    text = capsys.readouterr().out
    assert "fewer than two seeds hold both cells" in text and S1 in text and "--replace-cells" in text
    out = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    own = "G-DRIFT vs R-MATCHED[G-DRIFT]"
    assert set(out["contrasts_not_computed"]) == {name for name, *_ in (*analysis.SUPERIORITY, *analysis.EQUIVALENCE, *analysis.growth_against_own_graphs())} - {own}
    assert out["verdicts"][S1]["supports_on_both_primary_metrics"] is None
    assert out["equivalence"]["S4: G-FG ~ G-EFE"]["equivalent_on_both_primary_metrics"] is None
    row = out["r_matched"]["novel_map_fraction_active"]
    assert set(row) == {own} and row[own]["n"] == 3
    assert row[own]["p_holm"] == pytest.approx(min(1.0, 3 * row[own]["p_two_sided"]))  # the family still counts three contrasts
    assert analysis.analyze(_run())["contrasts_not_computed"] == []

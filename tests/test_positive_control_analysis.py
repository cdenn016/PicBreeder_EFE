"""The analysis of the positive control: active sweeps, fine-tuning that failed, and graphs that never learn a share.

The networks have three hidden units and their audits are made by hand; no model is loaded.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn import InnovationTracker
from efe_picbreeder.diagnostics.selection_growth_factorial import random_sparse_dag

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT, RATIO = "dense_forget_held_out_mse", "dense_forget_in_mask_adaptation_ratio"


@pytest.fixture(scope="module")
def analysis() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_positive_control", ROOT / "scripts" / "analyze_picbreeder_positive_control.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evolved(value: float, ratio: float, held_out: float, active: float) -> dict[str, Any]:
    """Metrics of one network whose error inside the mask falls evenly to ``ratio`` of its start."""
    inside = [0.01 * (1.0 + (ratio - 1.0) * t / 10) for t in range(11)]
    return {**{m: value for m in ("novel_map_fraction", "novel_map_fraction_active", "pca_active_hidden_sym_energy", "col_sweep_straightness", "col_sweep_mid_jitter")},
            "col_sweep_active_straightness": active, "col_sweep_active_mid_jitter": 0.1, "col_sweep_num_active": 14.0,
            HELD_OUT: held_out, "dense_forget_dinov2_drift": held_out, RATIO: ratio, "dense_forget_in_mask_mse_final": inside[-1],
            "dense_forget_in_mask_mse_path": inside, "dense_forget_held_out_mse_path": [held_out * t / 10 for t in range(11)]}


def test_failed_edits_and_missing_shares_are_counted(analysis: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = load_config(ROOT / "configs/picbreeder_exact_rff.yaml").cppn
    genome = random_sparse_dag(cfg, InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs), random.Random(1), num_hidden=3, num_conns=10).to_dict()
    folder = tmp_path / "units" / "skull"
    folder.mkdir(parents=True)

    def _unit(name: str, cell: str, evolved: dict[str, Any], **more: Any) -> None:
        audit = {"num_hidden_nodes": 3, "num_enabled_conns": 10, "layer_widths": [4, 3, 3], "layerize_fp32_determined": True, "evolved": evolved, **more}
        (folder / f"{name}.json").write_text(json.dumps({"cell": cell, "genome": genome, "audit": audit}), encoding="utf-8")

    _unit("picbreeder_levels", "picbreeder", _evolved(0.5, 0.4, 0.02, 0.32))
    # Two graphs learned the edit well, one a tenth of it only, and one ended above its starting error with a large held-out error.
    for cell in ("r1", "r2"):
        for i, (ratio, held_out) in enumerate(((0.2, 0.01), (0.3, 0.03), (0.9, 0.001), (1.5, 0.5))):
            _unit(f"{cell}_{i:04d}", cell, _evolved(0.4 + 0.1 * i, ratio, held_out, 0.2 + 0.05 * i))
    twin = {**_evolved(0.9, 0.5, 0.02, 0.2), "dense_twin_psnr": 20.0, "dense_twin_r2": 0.8}
    _unit("picbreeder_twins", "picbreeder", _evolved(0.5, 0.4, 0.02, 0.32), twins=[twin], parity={"dense": {"genome_ok": False}})
    monkeypatch.setattr(sys, "argv", ["analyze", "--output-dir", str(tmp_path), "--genomes", "skull", "--num-random", "4"])
    analysis.main()
    out, result = capsys.readouterr().out, json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))

    assert result["primary"] == [m for m, _ in analysis.PRIMARY] and "col_sweep_straightness" in result["primary"]
    active = result["levels"]["col_sweep_active_straightness"]
    assert active["primary"] is False and active["cells"]["r2"]["per_genome"]["skull"]["percentile"] == 0.75  # 0.32 among 0.2, 0.25, 0.3 and 0.35
    learned = result["forgetting_where_learned"]["skull"]["r2"]
    assert learned["network_learned"] is True and (learned["graphs"], learned["not_learned"], learned["unknown"]) == (4, 1, 0)
    assert learned["metrics"][HELD_OUT]["percentile"] == pytest.approx(2 / 3)
    assert result["levels"][HELD_OUT]["cells"]["r2"]["per_genome"]["skull"]["percentile"] == 0.5
    at = result["levels"][f"{HELD_OUT}_at_0.75"]["cells"]["r2"]["per_genome"]["skull"]
    assert at["num_draws_without_value"] == 2 and at["num_draws"] == 2.0
    assert at["percentile_missing_ranked_last"] == pytest.approx(at["percentile"] / 2)
    assert result["twins"]["skull"]["edit_learned"] == {"evolved": True, "twins": [True]}
    assert "1 of 4 graphs did not learn" in out and "describe and compare nothing" in out

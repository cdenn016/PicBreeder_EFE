"""Folders of the cyclic forgetting test: which runs may write where, and how a partial run enters the analysis.

Unit files are made by hand; no network is trained and no model is loaded.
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

ROOT = Path(__file__).resolve().parents[1]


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


def test_the_sweeps_stage_replaces_no_units_of_another_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _load("run_cyclic_forgetting")
    started: list[bool] = []
    monkeypatch.setattr(run, "stage_sweeps", lambda args, out: started.append(args.resume))
    argv = ["--stage", "sweeps", "--output-dir", str(tmp_path), "--num-threads", "1"]
    key = run._settings_key(run.sweep_settings(run.build_parser().parse_args(argv)))
    assert key == "e4c0a38dcff03e99"  # that of the stored sweeps
    unit = tmp_path / "units" / "sweeps" / "picbreeder" / "skull.pt"
    unit.parent.mkdir(parents=True)
    torch.save({"settings_key": key}, unit)  # an interrupted run: units and no index
    with pytest.raises(SystemExit, match="holds finished sweeps units; pass --resume"):
        run.main(argv)
    run.main([*argv, "--resume"])
    with pytest.raises(SystemExit, match="made with other settings"):  # a small trial in the folder of the full run
        run.main([*argv, "--resume", "--picbreeder", "skull", "--hero-seeds", "--num-rewired", "1"])
    assert started == [True]
    run.main(["--stage", "sweeps", "--output-dir", str(tmp_path / "new"), "--num-threads", "1", "--num-rewired", "1"])
    assert started == [True, False]


SETTINGS = {"cycles": 2, "task_tiers": [{"max_area": 0.25}]}


def _write_run(folder: Path, names: tuple[str, ...], index_name: str, mse: float, conn: int, **settings: Any) -> None:
    """A graph run and one twin for every rewiring named, all with one held-out error, and their index."""
    runs = []
    for i, name in enumerate(names):
        for treatment, seed in (("graph", None), ("sgd", 1000 * i)):
            stem = f"{name}__{treatment}" + ("" if seed is None else f"_s{seed}")
            path = folder / "units" / "forget" / "rewired" / f"{stem}.json"
            report = {"mean_val_mse": mse * (1 if treatment == "graph" else 4), "mean_clip_distance": 0.1, "val_mse_initial": 0.0, "clip_distance_initial": 0.0,
                      "val_mse_per_cycle": [mse, mse], "num_trainable": 3, "threshold_rate": 1.0, "iterations_total": 5, "distal_train_mse_per_cycle": [0.0, 0.0]}
            twin = None if treatment == "graph" else {"psnr": 40.0, "r2": 0.99, "parity": True}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"task": {"conn_idx": conn, "inside_mse": 0.1}, "tier": 1, "twin": twin, "report": report, "wall_s": 1.0}), encoding="utf-8")
            runs.append({"group": "rewired", "name": name, "parent": name[:3], "treatment": treatment, "twin_seed": seed,
                         "path": path.relative_to(folder).as_posix()})
    (folder / index_name).write_text(json.dumps({"settings": {**SETTINGS, **settings}, "runs": runs, "excluded": []}), encoding="utf-8")


def test_units_of_a_partial_run_replace_those_of_the_same_network(tmp_path: Path) -> None:
    analysis = _load("analyze_cyclic_forgetting")
    full, partial = tmp_path / "full", tmp_path / "partial"
    _write_run(full, ("fly_r000", "fly_r001"), "forget_index.json", 0.01, 16)
    _write_run(partial, ("fly_r000",), "forget_index_partial.json", 0.05, 108, task_tiers=[{"max_area": 0.25, "min_weight_abs": 1e-12}])
    before, after = analysis.part_b(full), analysis.part_b(full, partial)
    assert "replaced_units" not in before and after["replaced_units"]["units"] == [["rewired", "fly_r000", "graph", None], ["rewired", "fly_r000", "sgd", 0]]
    assert after["genomes"]["rewired/fly_r000"]["task"]["conn_idx"] == 108 and after["genomes"]["rewired/fly_r000"]["graph"]["mse"] == 0.05
    assert after["genomes"]["rewired/fly_r001"] == before["genomes"]["rewired/fly_r001"]
    with pytest.raises(SystemExit, match="--replace-units"):  # a partial run is no analysis of its own
        analysis.part_b(partial)
    assert analysis.part_b(tmp_path) is None


@pytest.mark.parametrize("change,reason", [("cycles", "other settings"), ("twin", "not the same in both folders"), ("unit", "are absent")])
def test_a_partial_run_that_does_not_fit_is_refused(change: str, reason: str, tmp_path: Path) -> None:
    analysis = _load("analyze_cyclic_forgetting")
    full, partial = tmp_path / "full", tmp_path / "partial"
    _write_run(full, ("fly_r000", "fly_r001"), "forget_index.json", 0.01, 16)
    _write_run(partial, ("fly_r000",), "forget_index_partial.json", 0.05, 108, **({"cycles": 3} if change == "cycles" else {}))
    index = json.loads((partial / "forget_index_partial.json").read_text(encoding="utf-8"))
    if change == "twin":
        index["runs"][1]["twin_seed"] = 7
    if change == "unit":
        (partial / index["runs"][1]["path"]).unlink()
    (partial / "forget_index_partial.json").write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(SystemExit, match=reason):
        analysis.part_b(full, partial)

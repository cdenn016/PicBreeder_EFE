"""The repeated fine-tuning of the factorial's networks: where they come from, what is measured, and how it is read.

The factorial has six genomes per population, four generations and pictures of 16 pixels; a pixel encoder stands in for
the image model.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.encoder import PixelEncoder

ROOT = Path(__file__).resolve().parents[1]
CELLS = ("G-EFE", "G-DRIFT", "F-DRIFT", "R-CONSTRUCT", "R-MATCHED")
SMALL = ["--seeds", "42", "137", "--cells", *CELLS, "--generations", "4", "--pop-size", "6", "--num-parents", "3", "--render-size", "16",
         "--genomes-per-cell", "2", "--n-hidden", "3", "--n-conns", "10", "--num-sweeps", "2", "--forget-steps", "30", "--num-threads", "1"]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    argv, sys.argv = sys.argv, ["repeat", "--num-threads", "1"]
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import repeat_factorial_forgetting
    finally:
        sys.path.remove(str(ROOT / "scripts"))
        sys.argv = argv
    torch.set_num_threads(1)
    return repeat_factorial_forgetting


@pytest.fixture(scope="module")
def runs(script: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A factorial that stored its genomes, and the same run as an older one: without genomes and with one lost."""
    folder = tmp_path_factory.mktemp("factorial")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("efe_picbreeder.encoder.DINOv2Encoder", lambda **kw: PixelEncoder(target_size=8))
        import run_selection_growth_factorial as factorial

        factorial.main([*SMALL, "--output-dir", str(folder)])
    path = folder / "summary.json"
    later = folder.parent / "later.json"
    later.write_bytes(path.read_bytes())
    summary = json.loads(path.read_text(encoding="utf-8"))
    for cells in summary["records"].values():
        for rec in cells.values():
            for a in rec["audits"]:
                del a["genome"]
    path.write_text(json.dumps(summary), encoding="utf-8")
    checkpoint = next((folder / "runs" / "G-EFE_seed42" / "checkpoints").glob("*.pt"))
    payload = torch.load(checkpoint, weights_only=False)
    gone = summary["records"]["42"]["G-EFE"]["audits"][0]["genome_id"]
    payload["population"] = [g for g in payload["population"] if g["genome_id"] != gone]
    torch.save(payload, checkpoint)
    return {"folder": folder, "later": later}


@pytest.fixture
def encoder(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    loaded: list[bool] = []
    monkeypatch.setattr(script, "_load_encoder", lambda: loaded.append(True) or PixelEncoder(target_size=8))
    return loaded


def _argv(runs: dict[str, Path], out: Path, *more: str) -> list[str]:
    return ["--run-dir", str(runs["folder"]), "--output-dir", str(out), "--num-threads", "1", *more]


def test_a_dry_run_rebuilds_the_networks_and_writes_nothing(
    script: ModuleType, runs: dict[str, Path], encoder: list[bool], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script.main(_argv(runs, tmp_path / "out", "--dry-run"))
    text = capsys.readouterr().out
    # The drift cell is evolved again and the random graphs are drawn again; the lost genome is in no file of the run.
    for cell in ("G-DRIFT", "R-CONSTRUCT", "R-MATCHED[G-DRIFT]", "R-MATCHED[G-EFE]"):
        assert f"{cell} 4 of 4" in text
    assert "G-EFE 4 of 4" not in text
    script.main(_argv(runs, tmp_path / "out", "--dry-run", "--genomes-from", str(runs["later"])))
    text = capsys.readouterr().out
    assert "G-EFE 4 of 4" in text and "F-DRIFT 4 of 4" in text
    assert not (tmp_path / "out").exists() and not encoder
    assert text.index("[stored run] error inside the mask no lower after the steps") < text.index("[repeat] networks")


def test_failed_networks_of_a_run_without_starting_errors_are_told_from_the_rebuilt_ones(script: ModuleType, runs: dict[str, Path]) -> None:
    later = json.loads(runs["later"].read_text(encoding="utf-8"))
    cfg = script.stored_runs.factorial_config(later)
    cfg.render_size = 16
    renderer = script.CPPNRenderer(cfg, device="cpu")
    final, ratio = "dense_forget_in_mask_mse_final", "dense_forget_in_mask_adaptation_ratio"
    networks = []
    for seed, cells in later["records"].items():
        for k, audit in enumerate(cells["F-DRIFT"]["audits"]):
            genome, evolved = script.Genome.from_dict(audit["genome"]), dict(audit["evolved"])
            start = evolved["dense_forget_in_mask_mse_initial"]
            assert script.starting_error(genome, renderer) == pytest.approx(start, rel=1e-6)
            del evolved[ratio], evolved["dense_forget_in_mask_mse_initial"]
            evolved[final] = (1.5 if k == 0 else 0.5) * start
            networks.append({"seed": seed, "cell": "F-DRIFT", "genome": genome, "audit": {**audit, "evolved": evolved}})
    out = script.stored_values_without_failed_networks(networks, renderer)
    assert out["networks_per_cell"]["F-DRIFT"] == {"networks": 4, "not_learned": 2, "unknown": 0}
    assert out["median_final_over_starting_error"]["F-DRIFT"] == pytest.approx(1.0)
    networks[0]["genome"] = None
    networks[0]["audit"]["evolved"][final] = 0.001
    assert script.stored_values_without_failed_networks(networks, renderer)["networks_per_cell"]["F-DRIFT"] == {"networks": 4, "not_learned": 1, "unknown": 1}


def test_the_repetition_returns_the_stored_values_and_resumes(
    script: ModuleType, runs: dict[str, Path], encoder: list[bool], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out, more = tmp_path / "out", ("--genomes-from", str(runs["later"]))
    script.main(_argv(runs, out, *more))
    text = capsys.readouterr().out
    assert all(f"CHECK {k} [PASS]" in text for k in (1, 2, 3, 4))
    assert text.index("CHECK 4") < text.index("means over seeds") < text.index("READING") and "second run" not in text
    summary = json.loads((runs["folder"] / "summary.json").read_text(encoding="utf-8"))
    unit = json.loads((out / "units" / "G-DRIFT_seed137_1.json").read_text(encoding="utf-8"))
    stored = summary["records"]["137"]["G-DRIFT"]["audits"][1]["evolved"]
    run = unit["rates"]["0.003"]
    assert all(run[f] == pytest.approx(stored[f], rel=1e-6, abs=1e-7) for f in script.STORED_FIELDS)
    assert run["dense_forget_held_out_dinov2_drift"] == pytest.approx(stored["dense_forget_held_out_dinov2_drift"], abs=1e-7)
    assert set(unit["rates"]) == {"0.003", "0.0001"} and unit["edit_dinov2_drift"] > 0.0
    started = json.loads((out / "started.json").read_text(encoding="utf-8"))
    assert len(started) == 1 and started[0]["config"]["settings"]["num_threads"] == 1 and "git_commit" in started[0]
    assert "stored_run" in json.loads((out / "analysis.json").read_text(encoding="utf-8"))

    with pytest.raises(SystemExit, match="--resume"):
        script.main(_argv(runs, out, *more))
    (out / "units" / "G-DRIFT_seed137_1.json").unlink()
    encoder.clear()
    measured: list[float] = []
    real = script.measure
    monkeypatch.setattr(script, "measure", lambda *a: measured.append(1.0) or real(*a))
    script.main(_argv(runs, out, *more, "--resume"))
    assert len(measured) == 1 and json.loads((out / "units" / "G-DRIFT_seed137_1.json").read_text(encoding="utf-8")) == unit
    encoder.clear()
    script.main(_argv(runs, out, *more, "--resume"))  # the analysis alone needs no encoder
    assert not encoder
    with pytest.raises(SystemExit, match="other settings"):
        script.main(_argv(runs, out, *more, "--resume", "--second-lr", "1e-3"))
    monkeypatch.setattr(script.torch, "set_num_threads", lambda n: None)
    with pytest.raises(SystemExit, match="number of threads"):
        script.main(["--run-dir", str(runs["folder"]), "--output-dir", str(out), *more, "--resume", "--num-threads", "2"])


def test_a_network_that_differs_from_its_audit_stops_the_script(script: ModuleType, runs: dict[str, Path], tmp_path: Path) -> None:
    folder = tmp_path / "changed"
    folder.mkdir()
    summary = json.loads((runs["folder"] / "summary.json").read_text(encoding="utf-8"))
    summary["records"]["42"] = {"R-CONSTRUCT": summary["records"]["42"]["R-CONSTRUCT"]}
    summary["records"]["42"]["R-CONSTRUCT"]["audits"][1]["render_std"] += 0.01
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(SystemExit, match="network 1 is not the audited one: standard deviation"):
        script.main(["--run-dir", str(folder), "--output-dir", str(tmp_path / "out"), "--seeds", "42", "--num-threads", "1", "--dry-run"])


def test_a_network_of_the_later_run_that_differs_is_left_out(script: ModuleType, runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    later = json.loads(runs["later"].read_text(encoding="utf-8"))
    for audit in later["records"]["42"]["G-EFE"]["audits"]:
        audit["genome"]["nodes"][-1]["bias"] += 0.5
    (tmp_path / "later.json").write_text(json.dumps(later), encoding="utf-8")
    script.main(_argv(runs, tmp_path / "out", "--dry-run", "--seeds", "42", "--genomes-from", str(tmp_path / "later.json")))
    out = capsys.readouterr().out
    assert "the later run holds another network under this id" in out and "G-EFE 2 of 2" not in out


def test_a_picture_at_a_share_is_that_of_the_step_where_the_share_is_reached(script: ModuleType, runs: dict[str, Path]) -> None:
    summary = json.loads(runs["later"].read_text(encoding="utf-8"))
    cfg = script.stored_runs.factorial_config(summary)
    cfg.render_size = 16
    renderer = script.CPPNRenderer(cfg, device="cpu")
    genome = script.Genome.from_dict(summary["records"]["42"]["R-CONSTRUCT"]["audits"][0]["genome"])
    run = script.measure(genome, renderer, PixelEncoder(target_size=8), (3e-2,), 60)["rates"]["0.03"]
    inside, step = run["dense_forget_in_mask_mse_path"], run["step_at_0.75"]
    assert step is not None and inside[step] <= 0.75 * inside[0] < inside[step - 1] and run["path_error_at_0.75"] == 0.0
    assert 0.0 <= run["dense_forget_held_out_dinov2_drift_at_0.75"] and math.isfinite(run["dense_forget_dinov2_drift_at_0.75"])
    never = script.measure(genome, renderer, PixelEncoder(target_size=8), (1e-9,), 3)["rates"]["1e-09"]
    assert never["step_at_0.5"] is None and math.isnan(never["dense_forget_held_out_dinov2_drift_at_0.5"])


# --- the readings ----------------------------------------------------------------------------------------------------

NAME = "G-EFE vs R-MATCHED[G-EFE]"


def _blocks(diffs: tuple[float, float, float], p: float, ranked: tuple[int, int], n: int = 10) -> tuple[dict[str, Any], dict[str, Any]]:
    def contrast(d: float) -> dict[str, Any]:
        return {"mean_diff": d, "p_two_sided": p, "n": n}
    metric = "dense_forget_held_out_dinov2_drift"
    at_rate = {k: {metric: {"contrasts": {NAME: contrast(d)}}} for k, d in zip(("all_networks", "without_networks_that_did_not_learn"), diffs)}
    return at_rate, {"0.75": {"contrasts_where_reached": {NAME: contrast(diffs[2])}, "contrasts_missing_ranked_last": {NAME: {"wins": ranked[0], "losses": ranked[1]}}}}


@pytest.mark.parametrize("case,expected", [
    (_blocks((0.1, 0.1, 0.1), 0.004, (1, 9)), "a difference in forgetting is shown: the drift outside the edit is larger"),
    (_blocks((-0.1, -0.1, -0.1), 0.004, (9, 1)), "a difference in forgetting is shown: the drift outside the edit is smaller"),
    (_blocks((0.1, 0.1, -0.1), 0.004, (1, 9)), "undecided"),
    (_blocks((0.1, 0.1, 0.1), 0.004, (5, 5)), "undecided"),
    (_blocks((0.1, 0.1, 0.1), 0.2, (1, 9)), "no difference in the drift outside the edit is shown"),
    (_blocks((0.1, 0.1, 0.1), 0.004, (1, 9), n=5), "not read: networks of both sides on 5 of 10 seeds"),
])
def test_the_reading_of_a_contrast(script: ModuleType, case: tuple[dict[str, Any], dict[str, Any]], expected: str) -> None:
    assert script.reading(NAME, *case, 10).startswith(expected)


def test_a_repetition_that_loses_a_printed_contrast_is_not_read(script: ModuleType) -> None:
    def contrast(d: float, p: float) -> dict[str, float]:
        return {"mean_diff": d, "p_two_sided": p}
    assert script.same_reading(contrast(0.1, 0.004), contrast(0.08, 0.02)) and script.same_reading(contrast(-0.004, 0.9), contrast(0.01, 0.6))
    assert not script.same_reading(contrast(0.1, 0.004), contrast(0.08, 0.2)) and not script.same_reading(contrast(0.1, 0.004), contrast(-0.1, 0.004))


def test_the_part_of_the_edit_is_read_from_the_interval_of_the_ratio(script: ModuleType) -> None:
    def rows(ratios: list[float]) -> dict[str, Any]:
        return {str(s): {"X": [{"layerize_fp32_sensitivity": 0.0, "evolved": {script.DRIFTS[0]: 0.2, script.DRIFTS[1]: 0.2 * r}}]} for s, r in enumerate(ratios)}
    assert script.part_of_the_edit(script.remaining_share(rows([0.2, 0.22, 0.18]), "X")) == "most of the drift is the edit"
    assert script.part_of_the_edit(script.remaining_share(rows([0.9, 0.92, 0.88]), "X")) == "most of the drift is change outside the mask"
    assert script.part_of_the_edit(script.remaining_share(rows([0.2, 0.9, 0.5]), "X")) == "undecided"
    assert script.remaining_share(rows([0.5]), "X") is None

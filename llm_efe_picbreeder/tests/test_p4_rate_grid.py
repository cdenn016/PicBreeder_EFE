"""Experiment E4 (``docs/reading-rules_2026-12-29_e4.md``): the stopped stream with rates chosen on validation data.

Tiny random-init models and synthetic unit files only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from test_p4_equal_gain import _load_script, _tiny_cfg, _trim, run
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset
from llm_efe_picbreeder.plasticity import p4_runner_core as core

PKG_ROOT = Path(__file__).resolve().parents[1]
grid = _load_script("run_p4_rate_grid")
ss = grid.ss


@pytest.fixture(scope="module")
def suite_a() -> Any:
    ds = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    ds.off_dormancy_train = ds.off_dormancy_train[:6]
    ds.off_test_wikitext = ds.off_test_wikitext[:4]
    ds.integrity_probe_32 = ds.integrity_probe_32[:4]
    return ds


def test_selection_takes_the_highest_validation_lift_and_the_lower_rate_on_a_tie() -> None:
    def row(lifts: list[float]) -> dict[str, Any]:
        return {"lift_val": lifts, "steps": ss.chosen_steps(lifts)}

    assert grid.select_factor({0.3: row([0.1, 0.5]), 1.0: row([0.9, 0.2]), 3.0: row([0.6, 0.8])}) == 1.0
    assert grid.select_factor({1.0: row([0.7]), 0.3: row([0.7]), 3.0: row([0.1])}) == 0.3
    with pytest.raises(ValueError):
        grid.select_factor({})


def test_the_plan_uses_new_splits_and_three_rates() -> None:
    assert not set(grid.SPLITS) & ({42, 137} | set(ss.SPLITS)) and len(grid.SPLITS) == 8
    units = grid.plan_units(grid.ARM_NAMES, (grid.CHECK_SPLIT, *grid.SPLITS))
    check = [u for u in units if u.seed == grid.CHECK_SPLIT]
    assert {u.arm for u in check} == set(grid.CHECK_ARMS) and {u.factor for u in check} == {1.0}
    assert len(check) == 6 * 3 + 3 and len(units) - len(check) == 8 * (6 * 4 * 3 + 4 * 2)
    assert len({u.stem for u in units}) == len(units)


def test_rate_factor_one_trains_as_protocol_11(suite_a: Any) -> None:
    cfg = _tiny_cfg()
    bench = ss.StreamBench(cfg, _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 256, seed=19), suite_a)
    task = _trim(run.build_streams(suite_a, 1009, 42)).c1.tasks[0]
    packs = {p: bench.prompt_pack(getattr(task, "val" if p == "val" else p), "c1", base_tail=p != "train", tag=p) for p in ("train", "val", "test")}
    out = []
    for kwargs in ({}, {"lr_factor": 1.0}, {"lr_factor": 3.0}):
        router = bench.new_router()
        router.register_task(core._gather_pred_h(packs["train"], 1), bench.bg)
        graft = bench.new_graft(run.ARMS["free_r4"], "c1", router)
        with run.attached(graft):
            result, module = ss.train_unit(bench, grid.GridUnit(1009, "free_r4", 1, "train"), graft, packs, **kwargs)
        out.append((result, module))
    assert out[0][0]["lift_val"] == out[1][0]["lift_val"] != out[2][0]["lift_val"]
    assert torch.equal(out[0][1]["snapshots"][out[0][1]["steps"]["fixed"]]["W_val"], out[1][1]["snapshots"][out[1][1]["steps"]["fixed"]]["W_val"])


def test_the_campaign_runs_and_streams_take_the_chosen_runs(suite_a: Any, tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    bench = ss.StreamBench(cfg, _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 256, seed=19), suite_a)
    streams = {1009: _trim(run.build_streams(suite_a, 1009, 42))}
    units = grid.plan_units(["free_r4", "span64_attr"], [1009])
    grid.run_campaign(bench, streams, units, tmp_path)
    for arm in ("free_r4", "span64_attr"):
        rows = {
            t: {f: json.loads((tmp_path / f"{grid.GridUnit(1009, arm, t, 'train', f).stem}.json").read_text(encoding="utf-8")) for f in grid.FACTORS}
            for t in range(1, 7)
        }
        tuned = json.loads((tmp_path / f"{grid.GridUnit(1009, arm, 0, 'tuned').stem}.json").read_text(encoding="utf-8"))
        default = json.loads((tmp_path / f"{grid.GridUnit(1009, arm, 0, 'default').stem}.json").read_text(encoding="utf-8"))
        assert tuned["factors"] == [grid.select_factor(rows[t]) for t in range(1, 7)] and default["factors"] == [1.0] * 6
        for stream in (tuned, default):
            assert stream["steps"] == [rows[t][f]["steps"]["stopped"] for t, f in enumerate(stream["factors"], start=1)]
            assert math.isfinite(stream["final"]["kl_t0"]) and len(stream["final"]["lift"]) == 6
    grid.run_campaign(bench, streams, units, tmp_path)  # a finished campaign computes nothing
    assert grid.unit_status(cfg, units[0], tmp_path) == "current"


@pytest.mark.parametrize("model", ["gemma3_1b", "gemma2_2b"])
def test_configs_differ_from_protocol_11_in_the_arms_splits_and_folder_only(model: str) -> None:
    new = run.load_config(PKG_ROOT / "configs" / f"p4_rate_grid_{model}.yaml")
    old = run.load_config(PKG_ROOT / "configs" / f"p4_stopped_stream_{model}.yaml")
    run.check_config(new)
    assert ss.departures(new) == ss.departures(old)
    assert new["experiment"]["arms"] == list(grid.ARM_NAMES) and new["experiment"]["splits"] == [42, *grid.SPLITS]
    for block in ("model", "routing", "suite_c1", "suite_c2", "controls", "equal_gain"):
        assert new[block] == old[block]


def _fake_runs(root: Path, *, ratio: float, lift_gap: float = 0.0) -> list[Path]:
    """Unit files of both models; the KL of the unconfined streams is ``ratio`` times that of the spans."""
    paths = []
    for model in grid.MODELS:
        cfg = run.load_config(PKG_ROOT / "configs" / f"p4_rate_grid_{model}.yaml")
        cfg["experiment"]["output_root"] = str(root / model)
        path = root / f"{model}.yaml"
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        paths.append(path)
        for i, u in enumerate(grid.plan_units(grid.ARM_NAMES, (grid.CHECK_SPLIT, *grid.SPLITS))):
            head = {**grid.unit_header(cfg, u), "code": {"git_commit": "abc", "code_diff_sha256": None}}
            if u.kind == "train":
                lifts = [0.2, 0.5 + 0.01 * (u.factor == 1.0), 0.4]
                row = {**head, "read_init_sha256": "x", "lift_val": lifts, "steps": ss.chosen_steps(lifts), "validation_overlap": 0}
            else:
                wobble = 1.0 + 0.02 * (u.seed % 7)
                kl = 0.05 * wobble * (ratio if u.arm == "free_r4" else 1.0)
                if u.seed == grid.CHECK_SPLIT:
                    kl = ss.REGISTERED_KL[model][u.arm]
                lift = [1.0 + (lift_gap if u.arm == "free_r4" else 0.0)] * 6
                final = {"kl_t0": kl, "kl_t0_bf16": kl, "mean_lift": sum(lift) / 6, "lift": lift, "kl_t0_by_task": [kl / 6] * 6,
                         "t0_top1": 0.1, "kl_t0_t5": kl, "wiki_kl": 0.001}
                row = {**head, "router": {"t0": {"acting_tokens": 5}}, "final": final, "factors": [1.0] * 6, "steps": [2] * 6}
            core.atomic_write_json(root / model / f"{u.stem}.json", row)
    return paths


def test_analysis_reads_the_checks_first_and_applies_the_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def analyze(ratio: float, gap: float, name: str) -> dict[str, Any]:
        paths = _fake_runs(tmp_path / name, ratio=ratio, lift_gap=gap)
        return grid.analyze([run.load_config(p) for p in paths], tmp_path / name)

    res = analyze(4.0, 0.0, "a")
    text = capsys.readouterr().out
    assert text.index("Check 0") < text.index("Check 6") < text.index("PRIMARY")
    assert res["verdict"] == "supported" and res["faults"] == [] and res["marks"] == []
    assert res["primary"]["ratio"] == pytest.approx(4.0)
    assert analyze(1.0, 0.0, "b")["verdict"] == "refuted"
    assert analyze(1.0, -0.3, "c")["verdict"] == "undecided"  # the unconfined edit learned less: no refutation
    assert analyze(4.0, 0.3, "d")["verdict"] == "undecided"  # the confined edit learned less: no support
    assert grid.decide([0.5, 1.5], [0.0], grid.MAX_CLOSED_PAIRS + 1) == "no verdict"

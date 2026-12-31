"""Experiments E7 and E8 (``docs/reading-rules_2026-12-30_e7.md``, ``..._e8.md``): gradient span and span size.

Tiny random-init models and synthetic unit files only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from test_p4_equal_gain import _load_script, _tiny_cfg, _trim, run
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset

PKG_ROOT = Path(__file__).resolve().parents[1]
follow = _load_script("analyze_p4_equal_gain_followups")
NEW = ["span64_grad", "span16_attr", "span256_attr", "span1024_attr"]


@pytest.fixture(scope="module")
def suite_a() -> Any:
    ds = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    ds.off_dormancy_train = ds.off_dormancy_train[:6]
    ds.off_test_wikitext = ds.off_test_wikitext[:4]
    ds.integrity_probe_32 = ds.integrity_probe_32[:4]
    return ds


@pytest.fixture(scope="module")
def bench(suite_a: Any) -> Any:
    return run.Bench(_tiny_cfg(), _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 2048, seed=19), suite_a)


def test_gradient_directions_are_the_leading_ones_of_the_gradient() -> None:
    grad = torch.tensor([[3.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, -1.0, 0.0]])
    two = run.gradient_directions(grad, 2)
    assert two.shape == (2, 3) and two.abs()[0].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert two.abs()[1].tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)  # not centered: the mean comes first
    assert run.gradient_directions(grad, 3).shape == (2, 3)  # the gradient has rank two
    projected = grad @ two.T @ two
    assert torch.allclose(projected, grad, atol=1e-6)


@pytest.mark.parametrize("arm, size", [("span64_grad", 8), ("span16_attr", 16), ("span256_attr", 256), ("span1024_attr", 1024)])
def test_each_new_span_has_its_own_number_of_directions(bench: Any, suite_a: Any, arm: str, size: int) -> None:
    task = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[0]
    train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
    basis = bench.write_basis(run.ARMS[arm], "c1", train, 11)
    assert basis is not None and basis.shape[1] == 8
    assert basis.shape[0] == size if arm != "span64_grad" else basis.shape[0] <= size  # at most d gradient directions
    if arm == "span64_grad":
        assert torch.allclose(basis @ basis.T, torch.eye(basis.shape[0]), atol=1e-5)
    router = bench.new_router()
    graft = bench.new_graft(run.ARMS[arm], "c1", router)
    mod = bench.add_module(run.ARMS[arm], graft, basis, 77)
    assert mod.U.shape == (mod.read_rank, basis.shape[0]) and not mod.U.any()


def test_the_new_arms_leave_the_fingerprints_of_stored_units_alone() -> None:
    for name in ("span64", "span64_attr", "free_r4", "span64_rand"):
        assert not {"preservation", "atoms"} & set(run.arm_settings(name))
    assert [run.arm_settings(a).get("atoms") for a in NEW] == [None, 16, 256, 1024]


def test_configs_differ_from_experiment_3_in_the_experiment_block_only() -> None:
    for model in ("gemma3_1b", "gemma2_2b"):
        stored = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{model}.yaml")
        for experiment, tag in follow.TAGS.items():
            new = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{tag}_{model}.yaml")
            assert new["experiment"]["arms"] == list(follow.ARMS[experiment]) and follow.model_of(new) == model
            assert new["experiment"]["output_root"].endswith(f"p4_equal_gain_{tag}/{model}")
            follow.e1.check_same_settings(new, stored)
            run.check_config(new)


def _write_units(cfg: dict[str, Any], folder: Path, arms: list[str], slope: dict[str, float], seeds=(42, 137), suites=None) -> None:
    """Synthetic units: the lift rises to 1 nat and the change is ``slope[arm]`` times its square."""
    steps = [1, 2, 3, 5, 8, 12, 18, 35]
    for u in run.plan_units(arms, list(seeds), 42, suites):
        row = {**run.unit_header(cfg, u), "read_init_sha256": f"{u.suite}{u.step}{u.seed}", "n_parameters": 4 * 8 + 4 + 4 * 64,
               "snapshots": [{"step": s, "lift_matching": i / 8, "lift_test": i / 8, "relative_edit_norm": 0.01 * i,
                              "kl_t0": slope[u.arm] * (i / 8) ** 2} for i, s in enumerate(steps, start=1)]}
        path = folder / f"{u.stem}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row), encoding="utf-8")


@pytest.mark.parametrize("experiment, expected", [
    ("e7", {"span64_grad": "supported"}),
    ("e8", {"span16_attr": "supported", "span256_attr": "refuted", "span1024_attr": "refuted"}),
])
def test_the_analysis_reads_synthetic_units_by_its_rule(tmp_path: Path, experiment: str, expected: dict[str, str]) -> None:
    slope = {"span64_attr": 1.0, "free_r4": 1.0, "span64": 2.0, "span64_grad": 3.0,
             "span16_attr": 0.25, "span256_attr": 1.0, "span1024_attr": 2.0}
    cfgs, attr, stored = [], [], []
    for model in ("gemma3_1b", "gemma2_2b"):
        for store, name, arms in ((cfgs, follow.TAGS[experiment] + "_", list(follow.ARMS[experiment])),
                                  (attr, "attribution_", ["span64_attr"]), (stored, "", ["span64", "free_r4"])):
            cfg = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{name}{model}.yaml")
            cfg["experiment"]["output_root"] = str(tmp_path / (name or "stored_") / model)
            _write_units(cfg, Path(cfg["experiment"]["output_root"]), arms, slope)
            store.append(cfg)
        _write_units(attr[-1], tmp_path / "check" / model, ["span64_attr"], slope, seeds=(42,), suites=["c1"])
        _write_units(stored[-1], tmp_path / "check" / model, ["free_r4"], slope, seeds=(42,), suites=["c1"])
    out = tmp_path / "out"
    out.mkdir()
    result = follow.analyze(experiment, cfgs, attr, stored, tmp_path / "check", out)
    assert result["failed_checks"] == [] and result["verdicts"] == expected
    assert (out / follow.report_name(experiment)).exists() and result["never_gains"]["span64_attr"] == 0

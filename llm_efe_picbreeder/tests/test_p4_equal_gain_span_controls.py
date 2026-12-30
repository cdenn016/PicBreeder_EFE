"""Experiment E6 (``docs/reading-rules_2026-12-30_e6.md``): spans of 64 directions that hold no SAE atom.

Tiny random-init models only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from test_p4_equal_gain import _load_script, _tiny_cfg, _trim, run
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset

PKG_ROOT = Path(__file__).resolve().parents[1]
e6 = _load_script("analyze_p4_equal_gain_span_controls")
ARMS_E6 = ["span64_pca_attr", "span64_rand"]


@pytest.fixture(scope="module")
def suite_a() -> Any:
    ds = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    ds.off_dormancy_train = ds.off_dormancy_train[:6]
    ds.off_test_wikitext = ds.off_test_wikitext[:4]
    ds.integrity_probe_32 = ds.integrity_probe_32[:4]
    return ds


@pytest.fixture(scope="module")
def bench(suite_a: Any) -> Any:
    return run.Bench(_tiny_cfg(), _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 256, seed=19), suite_a)


def test_principal_directions_are_those_along_which_the_points_vary() -> None:
    points = torch.tensor([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    directions, spread = run.principal_directions(points)
    assert directions.shape == (2, 3)  # nothing varies along the third axis
    assert directions.abs()[0].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert spread.tolist() == pytest.approx([(18.0 / 3.0) ** 0.5, (2.0 / 3.0) ** 0.5])


def test_attributed_directions_divide_the_attribution_by_one_plus_the_spread() -> None:
    directions, spread = torch.eye(3), torch.tensor([9.0, 0.0, 0.0])
    grad = torch.tensor([[5.0, 2.0, 0.1], [-5.0, -2.0, -0.1]])
    chosen = run.attributed_directions(directions, spread, grad, 2)
    assert chosen.argmax(dim=1).tolist() == [1, 0]  # 2.0 and 0.5 against 0.1


def test_random_directions_are_orthonormal_and_follow_their_seed() -> None:
    first = run.random_directions(8, 4, 5)
    assert torch.allclose(first @ first.T, torch.eye(4), atol=1e-6)
    assert torch.equal(first, run.random_directions(8, 4, 5)) and not torch.equal(first, run.random_directions(8, 4, 6))


@pytest.mark.parametrize("arm", ARMS_E6)
def test_each_new_span_writes_into_orthonormal_directions_of_its_own(bench: Any, suite_a: Any, arm: str) -> None:
    task = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[0]
    train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
    basis = bench.write_basis(run.ARMS[arm], "c1", train, 11)
    assert basis is not None and basis.shape[1] == 8 and basis.shape[0] <= int(bench.cfg["equal_gain"]["span_atoms"])
    assert torch.allclose(basis @ basis.T, torch.eye(basis.shape[0]), atol=1e-5)
    router = bench.new_router()
    graft = bench.new_graft(run.ARMS[arm], "c1", router)
    bench.add_module(run.ARMS[arm], graft, basis, 77)


def test_the_new_arms_leave_the_fingerprints_of_stored_units_alone() -> None:
    for name in ("span64", "span64_attr", "free_r4"):
        assert "preservation" not in run.arm_settings(name)
    assert [run.ARMS[a].basis for a in ARMS_E6] == ["pca_attributed", "random"]


@pytest.mark.parametrize("ci, verdict", [([0.9, 1.2], "refuted"), ([1.05, 1.2], "refuted"), ([1.1, 1.6], "supported"),
                                         ([0.9, 1.6], "undecided"), (None, "undecided")])
def test_the_reading_takes_its_cases_in_order(ci: list[float] | None, verdict: str) -> None:
    assert e6.decide(ci) == verdict


def test_configs_differ_from_experiment_3_in_the_experiment_block_only() -> None:
    for model in ("gemma3_1b", "gemma2_2b"):
        new = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_span_controls_{model}.yaml")
        stored = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{model}.yaml")
        assert new["experiment"]["arms"] == ARMS_E6 and e6.model_of(new) == model
        e6.e1.check_same_settings(new, stored)

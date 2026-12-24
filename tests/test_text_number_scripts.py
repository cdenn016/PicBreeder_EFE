"""The scripts that recompute numbers of the texts, on made-up results."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root: Path, path: str, content: Any) -> None:
    target = root / "llm_efe_picbreeder" / "outputs" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(content), encoding="utf-8")


def test_rewirings_are_read_with_and_without_unlearnable_tasks_and_by_parent(capsys: pytest.CaptureFixture[str]) -> None:
    text = _load("recompute_text_numbers_2026_12_22")
    logs = {"skull_r0": 0.0, "butterfly_r0": 0.3, "butterfly_r1": 0.9, "apple_r0": 0.1, "apple_r1": 0.3, "apple_r2": 9.0}
    genomes = {f"rewired/{k}": {"log_ratio_mse": v, "log_ratio_clip": v} for k, v in logs.items()}
    genomes |= {f"picbreeder/{n}": {"log_ratio_mse": 0.5, "log_ratio_clip": 0.5} for n in ("skull", "butterfly", "apple")}
    text.rewired_against_twins(genomes, {"rewired/butterfly_r1"}, {"rewired/apple_r2"})
    lines = capsys.readouterr().out.splitlines()
    whole, whole_parents, some, some_parents = lines[:4]
    assert f"rewired {10 ** 0.32:.2f} [" in whole and "ahead on 4/5" in whole  # the graph with a collapsed twin is in neither
    assert f"rewired {10 ** 0.175:.2f} [" in some and "ahead on 3/4" in some
    assert f"networks: {10 ** (0.8 / 3):.2f} [" in whole_parents and f"networks: {10 ** (0.5 / 3):.2f} [" in some_parents
    assert f"skull {10 ** 0.5:.1f}, butterfly {10 ** 0.2:.1f}, apple {10 ** 0.3:.1f}" in some_parents


def test_the_vector_that_a_step_adds_follows_from_the_stored_means(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _load("recompute_text_numbers_2026_12_24")
    kl = [0.001 * (i + 1) for i in range(14)]  # of the eight vectors in use before the first task and of the six added ones
    ppl = [1.0] * 8 + [1.01, 1.02, 1.09, 1.03, 1.04, 1.05]
    steps = [{"wikitext_kl": sum(kl[: 8 + t]) / (8 + t), "wikitext_ppl_ratio": sum(ppl[: 8 + t]) / (8 + t)} for t in range(7)]
    _write(tmp_path, "paper3/p3_suite_b_gemma2_2b/runs/seed_42.json", {"suite_b2": {"arms": {"static_caa": {"steps": steps}}}})
    text.main(["--root", str(tmp_path), "--only", "static_vector_of_one_task"])
    out = capsys.readouterr().out
    assert "vector of T6 0.01400" in out and "one task 1.0900" in out and "stored means over all vectors 0.00750" in out


def test_collateral_is_read_at_the_lift_of_the_graft(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = _load("recompute_text_numbers_2026_12_24")
    sweep = [{"value": v, "lift": 0.1 * v, "collateral_kl": 0.001 * v} for v in (3, 1, 2)]
    run = {"arms": {"ufr_efe_graft": {"a_test_lift": 0.25, "a_off_wiki_kl": 0.00125}}, "static_strength_sweep": {"static_caa": sweep, "static_sae_clamp": sweep}}
    for seed in text.SEEDS:
        _write(tmp_path, f"paper3/p3_suite_a_gemma3_1b/runs/seed_{seed}.json", run)
    text.main(["--root", str(tmp_path), "--only", "suite_a_without_the_plateau"])
    ratio = (0.0025 - 6.3e-4) / (0.00125 - 6.3e-4)
    assert f"static_caa: 2.0 to 2.0; without the plateau {ratio:.1f} to {ratio:.1f} (5 seeds)" in capsys.readouterr().out

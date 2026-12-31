"""Experiment E9 (``docs/reading-rules_2026-12-30_e9.md``): a stored stream read with and without the router's anchors.

Tiny random-init models only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from test_p4_equal_gain import _load_script, suite_a  # noqa: F401
from test_p4_stopped_stream import _units, bench, campaign, streams  # noqa: F401

ra = _load_script("run_p4_router_anchors")
ss = ra.ss
torch.set_num_threads(2)


def test_decide_takes_a_refutation_first() -> None:
    assert ra.decide([[0.1, 0.3], [0.2, 0.4], [0.05, 0.1]]) == "supported"
    assert ra.decide([[0.1, 0.3], [0.6, 0.9], [0.05, 0.1]]) == "refuted"
    assert ra.decide([[0.1, 0.3], [0.4, 0.6], [0.05, 0.1]]) == "undecided"
    assert ra.decide([[0.1, 0.3], None, [0.05, 0.1]]) == "undecided"


@pytest.mark.parametrize("arm", [ss.SPAN, ss.LORA])
def test_the_anchored_reading_is_the_stored_one(bench: Any, streams: dict[int, Any], campaign: Path, arm: str) -> None:  # noqa: F811
    tasks = streams[42].tasks("c1")
    packs: dict[tuple[int, str], dict[str, Any]] = {}

    def pack(step: int, part: str) -> dict[str, Any]:
        if (step, part) not in packs:
            packs[step, part] = bench.prompt_pack(getattr(tasks[step - 1], part), "c1", base_tail=part != "train", tag=f"c1_t{step}_{part}")
        return packs[step, part]

    got = ra.evaluate(bench, 42, arm, pack, campaign)
    left = [m for blk in bench.runner.tail_layers for m in blk.modules() if type(m).__name__ == "_RoutedLoRALinear"]
    assert not left, "an adapter stays attached, so that the next stream cannot attach its own"
    stored = json.loads((campaign / f"{ss.Unit(42, arm, 0, 'stopped').stem}.json").read_text(encoding="utf-8"))["final"]
    assert got["anchors"]["mean_lift"] == pytest.approx(stored["mean_lift"], abs=1e-6)
    assert got["anchors"]["kl_t0"] == pytest.approx(stored["kl_t0"], rel=1e-6, abs=1e-9)
    assert got["superset"]
    assert got["no_anchors"]["opened"]["open_tokens"] >= got["anchors"]["opened"]["open_tokens"]
    assert len(got["held_open"]) == ss.N_TASKS and all(k >= 0.0 for k in got["held_open"])


def test_analysis_reads_the_checks_first_and_then_the_ratio(tmp_path: Path) -> None:
    cfgs = []
    for model in ss.MODELS:
        cfg = ra.eg.load_config(f"llm_efe_picbreeder/configs/{ss.EXPERIMENT}_{model}.yaml")
        cfg["experiment"]["output_root"] = str(tmp_path / ss.EXPERIMENT / model)
        cfgs.append(cfg)
        for n, (split, arm) in enumerate(ra.plan(cfg)):
            final = {"kl_t0": 0.02 + 0.001 * (n % 5), "mean_lift": 1.0}
            path = ra.source_folder(cfg) / f"{ss.Unit(split, arm, 0, 'stopped').stem}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"final": final}), encoding="utf-8")
            opened = {"sha256": "x", "open_tokens": 10, "content_tokens": 100}
            unit = {"anchors": {**final, "opened": opened}, "superset": True, "held_open": [0.4] * 6,
                    "no_anchors": {"kl_t0": 2 * final["kl_t0"], "mean_lift": 1.1, "opened": {**opened, "open_tokens": 20}}}
            target = ra.unit_path(ra.output_folder(cfg), split, arm)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(unit), encoding="utf-8")
    result = ra.analyze(cfgs, tmp_path / ra.EXPERIMENT)
    assert result["checks"]["complete"]["ok"] and result["checks"]["reproduction"]["ok"] and result["checks"]["superset"]["ok"]
    assert result["verdict"] == "supported"
    assert result["primary"][ss.SPAN]["ratio"] == pytest.approx(0.11, rel=0.15)
    assert result["described"][ss.SPAN]["without_over_with_anchors"]["ratio"] == pytest.approx(2.0)
    assert (tmp_path / ra.EXPERIMENT / "E9_REPORT.md").is_file()


def test_the_anchors_are_back_after_a_reading(bench: Any, streams: dict[int, Any], campaign: Path) -> None:  # noqa: F811
    router = bench.new_router()
    assert router.t0_anchor_gamma > 0.0 and router.t0_lda_keys.shape[0] == 8

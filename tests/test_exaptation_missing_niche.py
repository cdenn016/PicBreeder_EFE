"""A burst spec whose source niche is absent from the upstream archive is skipped, never substituted.

Pure bookkeeping on a fake archive dict: no checkpoint, encoder or model is loaded.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script() -> Any:
    path = REPO_ROOT / "scripts" / "run_exaptation_bursts.py"
    spec = importlib.util.spec_from_file_location("_test_exaptation_missing_niche", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_script()


def _fake_checkpoint(drop: tuple[str, ...] = ("dragonfly",), empty: tuple[str, ...] = ()) -> dict[str, Any]:
    names = {s.source_concept for s in mod.BURST_SPECS if s.source_concept} | {"cat", "tree"}
    niches: dict[str, Any] = {n: [{"fake": "entry"}] for n in sorted(names) if n not in drop}
    for n in empty:
        niches[n] = []
    return {"config": {}, "archive": {"niches": niches}}


def test_missing_source_niche_is_skipped_with_reason_and_available_niches() -> None:
    ckpt = _fake_checkpoint()
    kept, skipped = mod.partition_specs_by_archive(mod.BURST_SPECS, mod.archive_niches(ckpt))
    kept_names = [s.run_name for s in kept]
    assert "dragonfly" not in kept_names
    # Other exaptation specs and both from-scratch controls still run, in their original order.
    assert kept_names == [s.run_name for s in mod.BURST_SPECS if s.run_name != "dragonfly"]
    assert {"from_scratch_skull", "from_scratch_butterfly"} <= set(kept_names)
    assert len(skipped) == 1
    rec = skipped[0]
    assert rec["run_name"] == "dragonfly" and rec["source_concept"] == "dragonfly"
    assert "absent" in rec["reason"] and "not substituted" in rec["reason"]
    assert rec["available_niches"] == sorted(ckpt["archive"]["niches"])
    assert "dragonfly" not in rec["available_niches"]
    # No spec was rewritten to another source concept.
    assert all(s in mod.BURST_SPECS for s in kept)


def test_empty_niche_bucket_counts_as_absent() -> None:
    ckpt = _fake_checkpoint(drop=(), empty=("eye",))
    kept, skipped = mod.partition_specs_by_archive(mod.BURST_SPECS, mod.archive_niches(ckpt))
    assert [r["run_name"] for r in skipped] == ["eye"]
    assert "eye" not in skipped[0]["available_niches"]
    assert len(kept) == len(mod.BURST_SPECS) - 1


def test_unknown_archive_keeps_every_spec() -> None:
    assert mod.archive_niches({"config": {}}) is None
    kept, skipped = mod.partition_specs_by_archive(mod.BURST_SPECS, None)
    assert kept == list(mod.BURST_SPECS) and skipped == []


def test_budget_matched_spec_subset_uses_the_same_rule() -> None:
    exapt = [s for s in mod.BURST_SPECS if s.source_concept is not None]
    kept, skipped = mod.partition_specs_by_archive(exapt, mod.archive_niches(_fake_checkpoint(drop=("dragonfly", "apple"))))
    assert [r["run_name"] for r in skipped] == ["dragonfly", "apple"]
    assert [s.run_name for s in kept] == ["eye", "butterfly", "skull_exapted", "mushroom"]


def test_matched_comparison_marks_missing_runs_skipped() -> None:
    per_run = {"butterfly": {"final": {"u_detail_eot": 0.5}}, "from_scratch_butterfly": {"final": {"u_detail_eot": 0.2}}}
    ok = mod._matched_comparison(per_run, "butterfly", "from_scratch_butterfly")
    assert ok["delta_u_detail_eot"] == 0.5 - 0.2
    assert "skipped" in mod._matched_comparison(per_run, "skull_exapted", "from_scratch_skull")

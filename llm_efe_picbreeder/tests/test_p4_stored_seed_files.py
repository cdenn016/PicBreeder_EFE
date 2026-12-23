"""Stored seed files of Suites C1 to C3: when they count as current, and that nothing replaces them unasked.

``run_p4_cli`` itself is run; the step that would load the language model is replaced by an exception.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")

import pytest
import torch
import yaml

from llm_efe_picbreeder.plasticity import p4_runner_core as core

torch.set_num_threads(2)
CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# Fingerprint and time in the seed-42 files of the two registered runs of December 2026.
REGISTERED = {
    "gemma3_1b": {
        "c1": ("ae1eead9e711d2ecb38df19e11f39a2aad4240681031120e62dd20db24fb1e55", "2026-12-11T16:29:12Z"),
        "c2": ("32547ab86cc75c6aa680eaee84c53d98ca16f7d58d3cf8c6dc42688d1fcc82de", "2026-12-11T21:13:21Z"),
        "c3": ("6896a6b9267e1b0fb33fb7c487df948aeaf2496c6d7521af28b6b1e0ffac4396", "2026-12-11T19:25:59Z"),
    },
    "gemma2_2b": {
        "c1": ("21cb183e6d51adbdae328a643b43bf167d0030c3b6bf32c6e6a28f99e9d3d525", "2026-12-12T05:23:34Z"),
        "c2": ("a66cbf0415f7b603e3bf1ec9c785b338936e1fc88f1a1d48ec40348737200860", "2026-12-12T12:06:41Z"),
        "c3": ("b26d88e3335557881b6cf263c65c75f901d8fe23acd8baaa6f4688e6aed08c8a", "2026-12-12T09:36:56Z"),
    },
}


class TrainingStarted(Exception):
    pass


@pytest.fixture(autouse=True)
def no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading a model or an auditor ends the run, and the data sets are built without the WikiText download."""

    def _start(*a: Any, **k: Any) -> None:
        raise TrainingStarted

    build = core.build_suite_a_dataset
    monkeypatch.setattr(core.CachedTailRunner, "from_pretrained", _start)
    monkeypatch.setattr(core, "BlindCrossFamilyEvaluator", _start)
    monkeypatch.setattr(core, "build_suite_a_dataset", lambda **kw: build(**{**kw, "use_wikitext": False}))


@pytest.fixture
def p3_files(tmp_path: Path) -> dict[str, str]:
    """Stand-ins for the two Paper 3 inputs, in folders that no earlier config named."""
    (tmp_path / "moved" / "checkpoints").mkdir(parents=True)
    (tmp_path / "moved" / "artifacts.pt").write_bytes(b"phase 0")
    for s in (42, 137):
        (tmp_path / "moved" / "checkpoints" / f"seed_{s}.pt").write_bytes(b"checkpoint %d" % s)
    return {"p3_phase0_artifacts": str(tmp_path / "moved" / "artifacts.pt"), "p3_suite_a_ckpt_dir": str(tmp_path / "moved" / "checkpoints")}


def _config(tmp_path: Path, model: str = "gemma3_1b", **experiment: Any) -> tuple[Path, dict[str, Any], Path]:
    """The registered config with its results under ``tmp_path``: file, content and ``runs`` folder."""
    cfg = yaml.safe_load((CONFIGS / f"p4_{model}.yaml").read_text(encoding="utf-8"))
    cfg["experiment"].update({"output_root": str(tmp_path / "out"), **experiment})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path, cfg, tmp_path / "out" / "runs"


def _store(runs: Path, name: str, fingerprint: str, time: str = "t") -> bytes:
    core.atomic_write_json(runs / f"{name}.json", {"fingerprint": {"sha256": fingerprint}, "timestamp_utc": time})
    return (runs / f"{name}.json").read_bytes()


def _cli(config: Path, *args: str) -> Any:
    return core.run_p4_cli("unused", argv=["--config", str(config), "--num-threads", "2", *args])


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("model", list(REGISTERED))
def test_registered_seed_files_are_current_wherever_the_folders_lie(
    tmp_path: Path, p3_files: dict[str, str], model: str, moved: bool
) -> None:
    config, cfg, runs = _config(tmp_path, model, **({"name": "renamed", **p3_files} if moved else {}))
    before = {suite: _store(runs, f"{suite}_seed_42", *entry) for suite, entry in REGISTERED[model].items()}
    for suite in ("c1", "c2", "c3"):
        assert _cli(config, "--suite", suite, "--seeds", "42", "--resume") is None  # nothing left to compute
    assert before == {suite: (runs / f"{suite}_seed_42.json").read_bytes() for suite in before}
    # Any other setting still makes them stale.
    cfg["routing"]["beta_soft"] = 3.0
    for suite in ("C1", "C2", "C3"):
        fps = core._expected_seed_fps(cfg, suite, 42, runs)
        assert core.seed_json_status(runs / f"{suite.lower()}_seed_42.json", fps) == "stale"


def test_stored_seed_files_are_replaced_on_request_only(tmp_path: Path, p3_files: dict[str, str]) -> None:
    config, cfg, runs = _config(tmp_path, **p3_files)
    current = _store(runs, "c2_seed_42", core.p4_config_seed_fingerprint(cfg, 42, suite="C2"))
    stale = _store(runs, "c2_seed_137", "made under other settings")
    c2 = ("--suite", "c2")

    assert _cli(config, *c2, "--seeds", "42", "--resume") is None
    with pytest.raises(SystemExit, match=r"c2_seed_42.json \(current\)"):
        _cli(config, *c2, "--seeds", "42")
    for resume in ([], ["--resume"]):
        with pytest.raises(SystemExit, match=r"c2_seed_137.json \(stale\)"):
            _cli(config, *c2, "--seeds", "42", "137", *resume)
    with pytest.raises(SystemExit, match="c2_seed_42.json"):  # the control arms need a folder of their own
        _cli(config, *c2, "--seeds", "42", "--resume", "--controls")
    assert (runs / "c2_seed_42.json").read_bytes() == current and (runs / "c2_seed_137.json").read_bytes() == stale

    with pytest.raises(TrainingStarted):  # a seed without a file is computed
        _cli(config, *c2, "--seeds", "42", "256", "--resume")
    for args in (["--overwrite"], ["--overwrite", "--resume"]):
        with pytest.raises(TrainingStarted):
            _cli(config, *c2, "--seeds", "42", "137", *args)
    assert _cli(config, *c2, "--seeds", "42", "--overwrite", "--resume") is None


def test_dry_run_reports_what_would_stop_the_run(tmp_path: Path, p3_files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    config, _, runs = _config(tmp_path, **p3_files)
    _store(runs, "c2_seed_42", "made under other settings")
    assert _cli(config, "--seeds", "42", "--dry-run")["dry_run"]
    assert "c2_seed_42.json (stale)" in capsys.readouterr().out


def test_c1_seed_depends_on_the_content_of_its_paper3_inputs(tmp_path: Path, p3_files: dict[str, str]) -> None:
    _, cfg, runs = _config(tmp_path, **p3_files)
    ids = core._p3_input_ids(cfg, 42)
    payload = core.attach_fingerprint({}, core._c1_fingerprint(cfg, 42, ids), seed=42)
    payload["fingerprint"]["p3_inputs"] = ids
    core.atomic_write_json(runs / "c1_seed_42.json", payload)

    def _status() -> str:
        return core.seed_json_status(runs / "c1_seed_42.json", core._expected_seed_fps(cfg, "C1", 42, runs))

    assert None not in ids.values() and _status() == "current"
    checkpoint = Path(p3_files["p3_suite_a_ckpt_dir"]) / "seed_42.pt"
    checkpoint.write_bytes(b"another graph")
    assert _status() == "stale"
    checkpoint.unlink()  # aggregation works where the checkpoints are gone
    assert _status() == "current"


def test_blind_audit_of_other_seeds_stops_the_aggregation(tmp_path: Path, p3_files: dict[str, str]) -> None:
    """Scoring one seed of a finished run must not replace the audits (and then the summary) of all its seeds."""
    config, cfg, runs = _config(tmp_path, **p3_files)
    for s in (42, 137):
        _store(runs, f"c1_seed_{s}", core._expected_seed_fps(cfg, "C1", s, runs)[0])
        _store(runs, f"c2_seed_{s}", core.p4_config_seed_fingerprint(cfg, s, suite="C2"))
        _store(runs, f"c3_seed_{s}", core._c3_expected_fp(cfg, s, runs))
    audits = {t: _store(runs, f"{t.lower()}_blind_audit", core._blind_audit_fingerprint(t, [42, 137], runs)) for t in ("C1", "C2")}
    (tmp_path / "out" / "summary.json").write_text("{}", encoding="utf-8")
    assert [core.blind_audit_status(t, [42, 137], runs) for t in audits] == ["current", "current"]

    with pytest.raises(RuntimeError, match="c1_blind_audit.json"):
        _cli(config, "--suite", "aggregate", "--seeds", "42", "--summary-dir", str(tmp_path / "elsewhere"))
    with pytest.raises(SystemExit, match=r"c1_blind_audit.json \(stale\)"):
        _cli(config, "--suite", "all", "--seeds", "42", "--resume")
    assert audits == {t: (runs / f"{t.lower()}_blind_audit.json").read_bytes() for t in audits}
    assert (tmp_path / "out" / "summary.json").read_text(encoding="utf-8") == "{}"
    with pytest.raises(TrainingStarted):  # the auditors are loaded on request
        _cli(config, "--suite", "aggregate", "--seeds", "42", "--overwrite")


def test_suite_c3_is_scored_from_the_run_it_is_taken_from(tmp_path: Path, p3_files: dict[str, str]) -> None:
    config, old, old_runs = _config(tmp_path, **p3_files)
    new = json.loads(json.dumps(old))
    new["experiment"].update({"output_root": str(tmp_path / "new"), "unchanged_from": str(config)})
    new["suite_c3"]["unchanged"] = True
    new_config = tmp_path / "new.yaml"
    new_config.write_text(yaml.safe_dump(new), encoding="utf-8")
    assert core._suite_source(new, "C3", tmp_path / "new" / "runs") == (old, old_runs)
    assert core._suite_source(new, "C2", tmp_path / "new" / "runs") == (new, tmp_path / "new" / "runs")
    with pytest.raises(RuntimeError, match="C3"):
        _cli(new_config, "--suite", "c3", "--seeds", "42")
    _store(old_runs, "c3_seed_42", core._c3_expected_fp(old, 42, old_runs))
    assert _cli(new_config, "--suite", "c3", "--seeds", "42") is None
    with pytest.raises(ValueError, match="verify-consensus-seed"):
        _cli(new_config, "--suite", "c2", "--seeds", "42", "--verify-consensus-seed", "42")


def test_arms_of_a_missing_run_stop_the_command_before_any_training(tmp_path: Path, p3_files: dict[str, str]) -> None:
    config, old, _ = _config(tmp_path, **p3_files)
    old["experiment"].update({"output_root": str(tmp_path / "new"), "unchanged_from": str(config)})
    old["suite_c2"]["unchanged_arms"] = ["loreft_r4"]
    new_config = tmp_path / "new.yaml"
    new_config.write_text(yaml.safe_dump(old), encoding="utf-8")
    with pytest.raises(RuntimeError, match="c2_seed_42.json: it is missing"):
        _cli(new_config, "--suite", "c2", "--seeds", "42")


def test_summary_may_go_to_a_folder_outside_the_repository(tmp_path: Path) -> None:
    agg = {"arm": {"final_avg_top1_t1_t6": {"mean": 0.3}, "final_avg_top1_t1_t12": {"mean": 0.2}}}
    figures = core._make_summary_figures("toy", agg, agg, agg, tmp_path / "figures")
    assert len(figures) == 3
    for name in figures.values():
        assert (tmp_path / "figures" / name).exists() and not Path(name).is_absolute()


def test_a_stored_summary_is_replaced_on_request_only(tmp_path: Path, p3_files: dict[str, str]) -> None:
    """The seeds match and nothing has to be computed; the stored summary and report still stay."""
    config, cfg, runs = _config(tmp_path, **p3_files)
    _store(runs, "c1_seed_42", core._expected_seed_fps(cfg, "C1", 42, runs)[0])
    _store(runs, "c2_seed_42", core._expected_seed_fps(cfg, "C2", 42, runs)[0])
    _store(runs, "c3_seed_42", core._c3_expected_fp(cfg, 42, runs))
    for t in ("C1", "C2"):
        _store(runs, f"{t.lower()}_blind_audit", core._blind_audit_fingerprint(t, [42], runs))
    (tmp_path / "out" / "summary.json").write_text("{}", encoding="utf-8")
    for args in (("--suite", "aggregate"), ("--suite", "all", "--resume")):
        with pytest.raises(SystemExit, match="already holds summary.json"):
            _cli(config, *args, "--seeds", "42")
    assert (tmp_path / "out" / "summary.json").read_text(encoding="utf-8") == "{}"
    assert core._stored_summary_stop(tmp_path / "elsewhere", False) is None and core._stored_summary_stop(tmp_path / "out", True) is None


@pytest.mark.parametrize("suite, arm", [("C1", "p3_loreft_r4"), ("C2", "loreft_r4")])
def test_a_seed_with_arms_of_another_run_is_stale_once_that_run_changes(tmp_path: Path, p3_files: dict[str, str], suite: str, arm: str) -> None:
    config, old, old_runs = _config(tmp_path, **p3_files)
    new = json.loads(json.dumps(old))
    new["experiment"].update({"output_root": str(tmp_path / "new"), "unchanged_from": str(config)})
    new[f"suite_{suite.lower()}"]["unchanged_arms"] = [arm]
    runs, name = tmp_path / "new" / "runs", f"{suite.lower()}_seed_42"
    _store(old_runs, name, core._expected_seed_fps(old, suite, 42, old_runs)[0], "first")
    ids = core._seed_input_ids(new, suite, 42)
    payload = core.attach_fingerprint({"timestamp_utc": "t"}, core._expected_seed_fps(new, suite, 42, runs)[0], seed=42)
    payload["fingerprint"]["p3_inputs"] = ids
    core.atomic_write_json(runs / f"{name}.json", payload)

    def _status() -> str:
        return core.seed_json_status(runs / f"{name}.json", core._expected_seed_fps(new, suite, 42, runs))

    assert ids["taken_from"] and _status() == "current"
    stored = (old_runs / f"{name}.json").read_bytes()
    _store(old_runs, name, core._expected_seed_fps(old, suite, 42, old_runs)[0], "computed again")
    assert _status() == "stale"
    (old_runs / f"{name}.json").rename(old_runs / "moved.json")
    assert _status() == "current"  # the run is not on disk: the recorded identity counts
    (old_runs / f"{name}.json").write_bytes(stored)
    assert _status() == "current"


def test_the_report_marks_modules_behind_another_gate(tmp_path: Path) -> None:
    runs = [{"arms": {"grace_codebook": {"source": "trained"}, "grace_codebook_loose": {"source": "zero_retrain_key_ablation"}}}]
    assert core._view_arms(runs) == ["grace_codebook_loose"]
    row = next(r for r in core.deviations_of_config({"routing": {"train_gate": "deployed"}}) if r["id"] == "T1")
    assert "views" in row["scorer"] and "never trained" in row["scorer"]

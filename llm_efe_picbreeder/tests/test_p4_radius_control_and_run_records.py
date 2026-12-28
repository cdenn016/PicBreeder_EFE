"""The radius-only arm whose gain follows the radius, runs of that arm alone, and what a run records and reports.

Tiny random-init models only; no pretrained model is loaded.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from test_p4_deployed_gate import _config, _run_c1, tiny  # noqa: F401  (fixture)
from test_p4_stored_seed_files import TrainingStarted, _cli, _store, no_model, p3_files  # noqa: F401  (fixtures)
from test_p4_stored_seed_files import _config as _cli_config
from test_stage2_p4_controls import _mock_runs

from llm_efe_picbreeder.plasticity import p4_runner_core as core
from llm_efe_picbreeder.plasticity.dark_matter_audit import SafeTailEvaluator

torch.set_num_threads(2)
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODELS = ("gemma3_1b", "gemma2_2b")
ARM = core.RADIUS_ONLY_ARM


def _timeless(arm: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(core._sanitize_json(arm)))
    out["summary"].pop("wall_time_s")
    return out


@pytest.fixture(scope="module")
def runs(tiny: SimpleNamespace, tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest) -> SimpleNamespace:  # noqa: F811
    """A stored run of the whole suite, a run of the radius-only arm alone, and the suite with that arm's setting."""
    root = tmp_path_factory.mktemp("radius")
    old = _config()
    old["experiment"].update({"output_root": "stored", "data_root": str(root), "p3_phase0_artifacts": "none.pt"})
    old["experiment"].pop("p3_suite_b_runs_dir")
    (root / "old.yaml").write_text(yaml.safe_dump(old), encoding="utf-8")
    start = core._p3_graft_start
    mp = pytest.MonkeyPatch()  # an untrained graph stays inside the deadzone and would write nothing
    mp.setattr(core, "_p3_graft_start", lambda *a: {**start(*a), "tau_gate": 0.0})
    request.addfinalizer(mp.undo)
    stored = _run_c1(tiny, old)
    path = root / "stored" / "runs" / "c1_seed_42.json"
    ids = core._seed_input_ids(old, "C1", 42)
    core.attach_fingerprint(stored, core._c1_fingerprint(old, 42, ids), seed=42)["fingerprint"]["p3_inputs"] = ids
    core.atomic_write_json(path, stored)

    whole = copy.deepcopy(old)
    whole["suite_c1"]["l1_gain_follows_radius"] = True
    alone = copy.deepcopy(whole)
    alone["experiment"].update({"output_root": "alone", "unchanged_from": str(root / "old.yaml")})
    alone["suite_c1"]["only_arms"] = [ARM]
    return SimpleNamespace(
        root=root, old=old, alone=alone, stored=json.loads(path.read_text(encoding="utf-8")), single=_run_c1(tiny, alone), full=_run_c1(tiny, whole)
    )


# ---------------------------------------------------------------------------
# The arm
# ---------------------------------------------------------------------------


def test_the_gain_follows_the_radius_on_request_only(runs: SimpleNamespace) -> None:
    old, new = runs.stored["arms"][ARM]["summary"], runs.full["arms"][ARM]["summary"]
    assert (old["gamma_tilde"], old["rho_cap"], old["gain_follows_radius"]) == (pytest.approx(0.05), 1.0, False)  # calibrated value
    assert (new["gamma_tilde"], new["rho_cap"], new["gain_follows_radius"]) == (pytest.approx(1.0 / 1.5), 1.0, True)
    norms = [r["arms"][ARM]["extras"]["relative_edit_norm"] for r in (runs.stored, runs.full)]
    assert norms[0]["routed_tokens"] == norms[1]["routed_tokens"] > 0
    assert norms[1]["mean"] > 3.0 * norms[0]["mean"]
    others = [a for a in runs.stored["arms"] if a != ARM]
    assert others == [a for a in runs.full["arms"] if a != ARM]
    for arm in others:
        if "steps" in runs.full["arms"][arm]:
            assert _timeless(runs.full["arms"][arm]) == _timeless(runs.stored["arms"][arm]), arm


def test_a_run_of_the_arm_alone_returns_the_arm_of_the_whole_suite(runs: SimpleNamespace) -> None:
    assert list(runs.single["arms"]) == [ARM]
    assert _timeless(runs.single["arms"][ARM]) == _timeless(runs.full["arms"][ARM])
    assert runs.single["base_ungrafted"] == runs.full["base_ungrafted"]


def test_the_arm_alone_is_refused_beside_another_base_or_other_inputs(runs: SimpleNamespace, tiny: SimpleNamespace) -> None:  # noqa: F811
    path = runs.root / "stored" / "runs" / "c1_seed_42.json"
    before = path.read_bytes()
    try:
        other = copy.deepcopy(runs.stored)
        other["base_ungrafted"]["per_task_top1"][0] += 0.25
        core.atomic_write_json(path, other)
        with pytest.raises(RuntimeError, match="unedited model"):
            _run_c1(tiny, runs.alone)
        core.atomic_write_json(path, runs.stored)
        (runs.root / "none.pt").write_bytes(b"another phase 0")
        with pytest.raises(RuntimeError, match="stale|p3_phase0_artifacts"):
            _run_c1(tiny, runs.alone)
    finally:
        (runs.root / "none.pt").unlink(missing_ok=True)
        path.write_bytes(before)
    wrong = copy.deepcopy(runs.alone)
    wrong["suite_c1"]["only_arms"] = ["dyn_sae_m64"]
    with pytest.raises(ValueError, match="only_arms"):
        _run_c1(tiny, wrong)


def test_the_radius_only_arm_is_not_copied_under_another_gain_setting(runs: SimpleNamespace) -> None:
    """A copy carries the gain it was trained with, whatever the config that copies it says about the gain."""
    path = runs.root / "stored" / "runs" / "c1_seed_42.json"
    copying = copy.deepcopy(runs.old)
    copying["experiment"].update({"output_root": "copy", "unchanged_from": str(runs.root / "old.yaml")})
    copying["suite_c1"]["unchanged_arms"] = [ARM]
    assert core._load_unchanged_arms(copying, "C1", 42)[ARM]["result"]["summary"]["gain_follows_radius"] is False
    copying["suite_c1"]["l1_gain_follows_radius"] = True
    with pytest.raises(ValueError, match="stays calibrated.*l1_gain_follows_radius is true here"):
        core._load_unchanged_arms(copying, "C1", 42)
    before = path.read_bytes()
    try:
        scaled = copy.deepcopy(runs.stored)
        scaled["arms"][ARM] = json.loads(json.dumps(core._sanitize_json(runs.full["arms"][ARM])))
        core.atomic_write_json(path, scaled)
        assert core._load_unchanged_arms(copying, "C1", 42)[ARM]["result"]["summary"]["gain_follows_radius"] is True
        del copying["suite_c1"]["l1_gain_follows_radius"]
        with pytest.raises(ValueError, match="follows the radius.*l1_gain_follows_radius is false here"):
            core._load_unchanged_arms(copying, "C1", 42)
    finally:
        path.write_bytes(before)


def test_the_reading_names_the_checks_before_the_clauses(runs: SimpleNamespace) -> None:
    stored, single = copy.deepcopy(runs.stored), json.loads(json.dumps(core._sanitize_json(runs.single)))
    reading = core.radius_control_reading([single], [stored])
    assert all(ok for name, ok in reading["checks"].items() if "calibrated cap" not in name)
    summ = single["arms"][ARM]["summary"]
    summ["calibrated_cap"] = 0.5 * reading["relative_edit_norm"][0]
    summ["avg_current_top1_t1_t6"] = 0.3
    reading = core.radius_control_reading([single], [stored])
    assert reading["readable"] and reading["c4_ceiling_holds"] and not reading["kill_clause_mean_above_0.55"]
    text = core.radius_control_lines(reading)
    assert [x.startswith("check, ") for x in text[:5]] == [True] * 5 and "ceiling clause of P4-H1 holds" in text[6]
    summ["avg_current_top1_t1_t6"] = 0.6
    reading = core.radius_control_reading([single], [stored])
    assert not reading["c4_ceiling_holds"] and reading["kill_clause_mean_above_0.55"]
    # An edit inside the calibrated ball, or another router, does not test the radius.
    summ["calibrated_cap"] = 2.0 * reading["relative_edit_norm"][0]
    single["arms"][ARM]["steps"][3]["train_info"]["key_tau"] += 0.1
    reading = core.radius_control_reading([single], [stored])
    assert not reading["readable"] and sum(not ok for ok in reading["checks"].values()) == 2
    text = " ".join(core.radius_control_lines(reading))
    assert "says nothing about the larger radius" in text and text.count("[NOT TO BE READ, A CHECK FAILED]") == 3


@pytest.mark.parametrize(
    ("lifts", "decision"),
    [
        ([0.10, 0.12, 0.11, 0.09, 0.13], "lifted"),
        ([0.004, 0.005, 0.006, 0.005, 0.005], "lifted by less than one point"),
        ([0.0, 0.0, 0.0, 0.0, 0.0], "not lifted"),
        ([0.002, -0.001, 0.0, 0.001, 0.0], "not lifted"),
        ([0.03, 0.04, 0.0, 0.03, 0.04], "undecided"),  # interval above zero, but not above the unedited model on every seed
        ([0.01, 0.30, 0.01, 0.01, 0.01], "undecided"),  # above it on every seed, but the interval contains zero
        ([-0.10, -0.12, -0.11, -0.09, -0.13], "undecided"),
        ([0.10, 0.12, 0.11, 0.09], "undecided"),  # the rule asks for five seeds
    ],
)
def test_the_decision_on_the_larger_radius(runs: SimpleNamespace, lifts: list[float], decision: str) -> None:
    stored, single = runs.stored, json.loads(json.dumps(core._sanitize_json(runs.single)))
    base = single["base_ungrafted"]["avg_top1"]
    control = [copy.deepcopy(single) for _ in lifts]
    for run, x in zip(control, lifts):
        run["arms"][ARM]["summary"].update(avg_current_top1_t1_t6=base + x, calibrated_cap=0.0)
    reading = core.radius_control_reading(control, [stored] * len(lifts))
    assert reading["readable"] and reading["decision"] == decision
    lines = core.radius_control_lines(reading)
    at = next(i for i, x in enumerate(lines) if x.startswith("decision, "))
    assert lines[at].endswith(f": {decision}") and at > max(i for i, x in enumerate(lines) if x.startswith("check, "))
    control[0]["arms"][ARM]["steps"][3]["train_info"]["key_tau"] += 0.1
    lines = core.radius_control_lines(core.radius_control_reading(control, [stored] * len(lifts)))
    assert next(x for x in lines if x.startswith("decision, ")).endswith("[NOT TO BE READ, A CHECK FAILED]")


def test_a_gain_factor_multiplies_the_gain_and_names_it_in_the_checks(runs: SimpleNamespace, tiny: SimpleNamespace) -> None:  # noqa: F811
    cfg = copy.deepcopy(runs.alone)
    cfg["experiment"]["output_root"] = "alone_x4"
    cfg["suite_c1"]["l1_gain_factor"] = 4.0
    core._unchanged_source(cfg)  # the factor is a setting of this arm alone
    run = _run_c1(tiny, cfg)
    summ = run["arms"][ARM]["summary"]
    assert (summ["gain_factor"], summ["gamma_tilde"], summ["rho_cap"]) == (4.0, pytest.approx(4.0 / 1.5), 1.0)
    assert "gain_factor" not in runs.single["arms"][ARM]["summary"]
    reading = core.radius_control_reading([json.loads(json.dumps(core._sanitize_json(run)))], [runs.stored])
    assert reading["checks"]["gain is 4 times the cap over 1.5 on every seed"] and reading["gain_factor"] == 4.0
    assert "gain is the cap over 1.5 on every seed" not in reading["checks"]
    wrong = json.loads(json.dumps(core._sanitize_json(run)))
    wrong["arms"][ARM]["summary"]["gamma_tilde"] = 1.0 / 1.5
    assert not core.radius_control_reading([wrong], [runs.stored])["checks"]["gain is 4 times the cap over 1.5 on every seed"]
    with pytest.raises(ValueError, match="needs a gain that follows the radius"):
        core.TriggerGatedRadiusOnlyK8(SimpleNamespace(), None, scale_gain=False, gain_factor=2.0)  # type: ignore[arg-type]
    for k in (2, 4, 8):
        new = yaml.safe_load((CONFIGS / f"p4_gemma2_2b_radius_control_gain{k}.yaml").read_text(encoding="utf-8"))
        base = yaml.safe_load((CONFIGS / "p4_gemma2_2b_radius_control.yaml").read_text(encoding="utf-8"))
        assert new["suite_c1"].pop("l1_gain_factor") == float(k) and new["suite_c1"] == base["suite_c1"]
        assert {key for key in new if new[key] != base[key]} <= {"experiment"}
        assert core._only_arms(new) == [ARM] and core._unchanged_source({**new, "suite_c1": {**new["suite_c1"], "l1_gain_factor": float(k)}}) is not None
        assert new["experiment"]["output_root"].endswith(f"_gain{k}") and new["experiment"]["num_threads"] == base["experiment"]["num_threads"]


@pytest.mark.parametrize("model", MODELS)
def test_radius_configs_differ_from_the_deployed_gate_in_this_arm_only(model: str) -> None:
    new, old = (yaml.safe_load((CONFIGS / f"p4_{model}_{tail}.yaml").read_text(encoding="utf-8")) for tail in ("radius_control", "deployed_gate"))
    assert core._only_arms(new) == [ARM] and new["suite_c1"]["l1_gain_follows_radius"] is True
    src, _ = core._unchanged_source(new)  # raises if any other setting differs
    assert src == old
    assert {k for k in new["experiment"] if new["experiment"][k] != old["experiment"][k]} == {"name", "output_root", "unchanged_from"}
    assert "T4" in [r["id"] for r in core.deviations_of_config(new)] and "T4" not in [r["id"] for r in core.deviations_of_config(old)]


def test_scoring_beside_a_radius_control_keeps_the_registered_verdict(
    tmp_path: Path, p3_files: dict[str, str], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The arm enters P4-H1 in a second score, which is described; the registered score and its verdict stay."""
    config, cfg, folder = _cli_config(tmp_path, **p3_files)
    c1, c2, c3, *audits = _mock_runs([42])
    guard, base = SafeTailEvaluator(None).snapshot_stats(), {"per_task_top1": [0.2] * 6, "avg_top1": 0.2}  # type: ignore[arg-type]
    steps = [{"step": i, "train_info": {k: 0.5 for k in ("key_tau", "key_scale", "key_pos_med", "pos_route_recall")} if i else {}} for i in range(7)]
    for r in (*c1, *c2, *c3):
        r.update(seed=42, bf16_sanity_guard=guard, base_ungrafted=base, n16_scaling_probe={})
    c1[0]["arms"]["dyn_sae_m256"]["steps"] = steps
    alone = copy.deepcopy(cfg)
    alone["experiment"].update({"output_root": str(tmp_path / "alone"), "unchanged_from": str(config)})
    alone["suite_c1"].update({"only_arms": [ARM], "l1_gain_follows_radius": True})
    (tmp_path / "alone.yaml").write_text(yaml.safe_dump(alone), encoding="utf-8")
    summ = {
        "gamma_tilde": 1.0 / 1.5, "rho_cap": 1.0, "gain_follows_radius": True, "calibrated_cap": 0.04, "avg_current_top1_t1_t6": 0.9,
        "avg_current_lift_t1_t6": 0.5, "final_avg_top1_t1_t6": 0.8, "final_forget_kl_t0": 0.1, "final_forget_kl_t0_t5": 0.1,
    }  # fmt: skip
    control = {"seed": 42, "base_ungrafted": base, "arms": {ARM: {"summary": summ, "steps": steps, "extras": {"relative_edit_norm": {"mean": 0.3}}}}}

    def _put(run_cfg: dict[str, Any], where: Path, suite: str, payload: dict[str, Any]) -> None:
        core.attach_fingerprint(payload, core._expected_seed_fps(run_cfg, suite, 42, where)[0], seed=42)
        core.atomic_write_json(where / f"{suite.lower()}_seed_42.json", payload)

    for suite, (run,) in (("C1", c1), ("C2", c2), ("C3", c3)):
        _put(cfg, folder, suite, run)
    _put(alone, tmp_path / "alone" / "runs", "C1", control)
    for audit in audits:
        audit.setdefault("aggregated", {})
    monkeypatch.setattr(core, "run_blind_generation_audit_suite", lambda tag, *a, **k: audits[0 if tag == "C1" else 1])
    monkeypatch.setattr(core, "answer_floors", lambda *a: {f"suite_c{i}": {"test": [0.1]} for i in (1, 2, 3)})
    monkeypatch.setattr(core, "summarize_dark_matter_with_nulls", lambda *_: {})
    monkeypatch.setattr(core, "_KNOWN_D_MODEL", {})

    def _score(name: str, *more: str) -> dict[str, Any]:
        _cli(config, "--suite", "aggregate", "--seeds", "42", "--summary-dir", str(tmp_path / name), *more)
        return json.loads((tmp_path / name / "summary.json").read_text(encoding="utf-8"))

    plain, beside = _score("plain"), _score("beside", "--radius-control", str(tmp_path / "alone.yaml"))
    assert beside["hypotheses"] == plain["hypotheses"] and "radius_control" not in plain
    reading = beside["radius_control"]
    assert reading["readable"] and reading["kill_clause_mean_above_0.55"] and not reading["c4_ceiling_holds"]
    assert reading["p4_h1_registered"] == plain["hypotheses"]["P4-H1"]["verdict"] != "FAIL (NO-GO)"
    assert reading["p4_h1_with_this_arm"]["verdict"] == "FAIL (NO-GO)" and reading["decision"] == "undecided"  # one seed
    report = next((tmp_path / "beside").glob("*_REPORT.md")).read_text(encoding="utf-8")
    assert "described, not part of the registered score" in report and report.index("check, same seeds") < report.index("ceiling clause")
    with pytest.raises(SystemExit, match="--suite aggregate"):
        _cli(config, "--suite", "c1", "--radius-control", str(tmp_path / "alone.yaml"))
    control["fingerprint"]["sha256"] = "other"
    core.atomic_write_json(tmp_path / "alone" / "runs" / "c1_seed_42.json", control)
    with pytest.raises(SystemExit, match="stale"):
        _score("again", "--radius-control", str(tmp_path / "alone.yaml"))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def test_stored_inputs_may_lie_in_another_folder(tmp_path: Path, p3_files: dict[str, str]) -> None:  # noqa: F811
    root = tmp_path / "moved"
    config, cfg, _ = _cli_config(tmp_path, p3_phase0_artifacts="artifacts.pt", p3_suite_a_ckpt_dir="checkpoints", output_root="results")
    here = {**cfg, "experiment": {**cfg["experiment"], "data_root": str(root)}}
    assert None not in core._p3_input_ids(here, 42).values()
    moved = {**cfg, "experiment": {**cfg["experiment"], **p3_files}}
    assert core._expected_seed_fps(here, "C1", 42, tmp_path) == core._expected_seed_fps(moved, "C1", 42, tmp_path)
    _store(root / "results" / "runs", "c1_seed_42", core._expected_seed_fps(here, "C1", 42, root / "results" / "runs")[0])
    args = ("--suite", "c1", "--seeds", "42", "--resume", "--data-root", str(root))
    assert _cli(config, *args) is None  # the stored seed is found and current
    out = tmp_path / "elsewhere"
    assert _cli(config, *args, "--output-root", str(out), "--dry-run")["dry_run"] and not out.exists()  # a dry run writes nothing


def test_a_run_records_its_code_and_settings_before_it_trains(tmp_path: Path, p3_files: dict[str, str]) -> None:  # noqa: F811
    config, _, runs_dir = _cli_config(tmp_path, **p3_files)
    for _ in range(2):
        with pytest.raises(TrainingStarted):
            _cli(config, "--suite", "c2", "--seeds", "42")
    text = (runs_dir.parent / "run_starts.json").read_text(encoding="utf-8")
    starts = json.loads(text)["starts"]
    assert len(starts) == 2 and starts[0]["seeds"] == [42] and starts[0]["suite"] == "c2"
    assert len(starts[0]["code"]["git_commit"]) == 40 and starts[0]["code"]["num_threads"] == 2
    assert starts[0]["config"]["suite_c2"]["steps_per_task"] == 28 and "output_root" not in starts[0]["config"]["experiment"]


def test_seeds_made_by_other_code_are_named(tmp_path: Path, p3_files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    config, cfg, runs_dir = _cli_config(tmp_path, **p3_files)
    _store(runs_dir, "c2_seed_42", core.p4_config_seed_fingerprint(cfg, 42, suite="C2"))
    code = {"git_commit": "0123456789abcdef", "code_diff_sha256": None}
    payload = {"fingerprint": {"sha256": core.p4_config_seed_fingerprint(cfg, 137, suite="C2")}, "timestamp_utc": "t", "code": code}
    core.atomic_write_json(runs_dir / "c2_seed_137.json", payload)
    assert _cli(config, "--suite", "c2", "--seeds", "42", "137", "--resume") is None
    out = capsys.readouterr().out
    assert "commit not recorded" in out and "commit 01234567;" in out and "C2 seed 42" in out and "C2 seed 137" in out


def test_dry_run_names_a_stored_summary(tmp_path: Path, p3_files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:  # noqa: F811
    config, _, runs_dir = _cli_config(tmp_path, **p3_files)
    runs_dir.mkdir(parents=True)
    (runs_dir.parent / "summary.json").write_text("{}", encoding="utf-8")
    assert _cli(config, "--seeds", "42", "--dry-run")["dry_run"]
    out = capsys.readouterr().out
    assert "without --dry-run this command stops" in out and "already holds summary.json" in out
    with pytest.raises(SystemExit, match="already holds summary.json"):
        _cli(config, "--seeds", "42")


def test_float32_evaluations_have_their_own_fingerprint_and_no_copied_arms(tmp_path: Path, p3_files: dict[str, str]) -> None:  # noqa: F811
    config, cfg, runs_dir = _cli_config(tmp_path, **p3_files)
    _store(runs_dir, "c2_seed_42", core.p4_config_seed_fingerprint(cfg, 42, suite="C2"))
    assert _cli(config, "--suite", "c2", "--seeds", "42", "--resume") is None
    with pytest.raises(SystemExit, match=r"c2_seed_42.json \(stale\)"):
        _cli(config, "--suite", "c2", "--seeds", "42", "--resume", "--force-consensus-evals")
    cfg["experiment"]["unchanged_from"] = str(config)
    cfg["suite_c2"]["unchanged_arms"] = ["loreft_r4"]
    mixed = tmp_path / "mixed.yaml"
    mixed.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="force-consensus-evals"):
        _cli(mixed, "--suite", "c2", "--seeds", "42", "--force-consensus-evals")


@pytest.mark.parametrize("args", [("--suite", "all"), ("--suite", "c2"), ("--suite", "c1", "--verify-consensus-seed", "42")])
def test_a_run_of_one_arm_has_no_other_suites(tmp_path: Path, p3_files: dict[str, str], args: tuple[str, ...]) -> None:  # noqa: F811
    config, cfg, _ = _cli_config(tmp_path, **p3_files)
    cfg["experiment"].update({"output_root": str(tmp_path / "alone"), "unchanged_from": str(config)})
    cfg["suite_c1"]["only_arms"] = [ARM]
    alone = tmp_path / "alone.yaml"
    alone.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(SystemExit, match="--suite c1"):
        _cli(alone, *args, "--seeds", "42")


# ---------------------------------------------------------------------------
# What the reports say
# ---------------------------------------------------------------------------


def test_texts_of_the_unedited_model_are_compared_with_the_run_of_the_copied_arms(capsys: pytest.CaptureFixture[str]) -> None:
    here = {"on_completions": ["a", "b"], "off_completions": ["c"]}
    same = {"base_ungrafted": {"samples": copy.deepcopy(here)}}
    assert core._same_base_texts({}, here, tag="C1 seed 42") is None
    assert core._same_base_texts(same, here, tag="C1 seed 42") == {"texts": 3, "different": 0} and not capsys.readouterr().out
    same["base_ungrafted"]["samples"]["off_completions"] = ["other"]
    assert core._same_base_texts(same, here, tag="C1 seed 42") == {"texts": 3, "different": 1}
    assert "WARNING: C1 seed 42: 1 of 3 texts" in capsys.readouterr().out


def _report(tmp_path: Path, c1: dict[str, Any], c2: dict[str, Any], h3: dict[str, Any] | None = None) -> str:
    hypotheses = {"P4-H3": {"verdict": "PARTIAL", "criteria": {"kill_triggered": False}, "metrics": h3 or {}}}
    summary = {
        "model_id": "tiny", "timestamp_utc": "t", "seeds": [42], "zero_leakage": {"total_overlap": 0}, "hypotheses": hypotheses,
        "suite_c1": c1, "suite_c2": c2,
    }  # fmt: skip
    core._write_markdown_report(summary, tmp_path / "report.md")
    return (tmp_path / "report.md").read_text(encoding="utf-8")


def test_decay_rows_are_copies_and_not_modules_behind_another_gate(tmp_path: Path) -> None:
    seed = {
        "seed": 42,
        "arms": {
            "kv_free_r4_decay": {"source": "zero_retrain_decay_view"},
            "pure_lda_key": {"source": "zero_retrain_key_ablation"},
            "dyn_sae_m64": {},
        },
    }
    assert core._view_arms([seed]) == ["pure_lda_key"]
    assert core._view_arms([seed], "zero_retrain_decay_view") == ["kv_free_r4_decay"]
    arms = {a: {} for a in seed["arms"]}
    text = _report(tmp_path, {"arms": arms, "views_behind_another_gate": ["pure_lda_key"], "decay_views": ["kv_free_r4_decay"]}, {"arms": {}})
    rows = {a: next(x for x in text.splitlines() if x.startswith(f"| {a}")) for a in arms}
    assert "values of the arm without decay" in rows["kv_free_r4_decay"] and "another gate" not in rows["kv_free_r4_decay"]
    assert "trained behind another gate" in rows["pure_lda_key"] and "view" not in rows["dyn_sae_m64"]


def test_the_row_of_the_radius_only_arm_says_whether_its_gain_was_scaled(tmp_path: Path) -> None:
    for follows in (False, True):
        text = _report(tmp_path, {"arms": {ARM: {}}, "l1_gain_follows_radius": follows}, {"arms": {}})
        assert ("the radius is not tested" in text) is not follows


def test_keys_at_the_scale_floor_are_listed(tmp_path: Path) -> None:
    steps = [{"step": i, "train_info": {"key_scale": v}} for i, v in ((1, 0.2), (2, 0.001), (3, 0.4))]
    runs_ = [{"seed": 42, "arms": {"pure_sae_soft_key": {"steps": steps, "summary": {}}, "unrouted": {"steps": [], "summary": {}}}}]
    agg = core._agg_arm_metrics(runs_, ["pure_sae_soft_key", "unrouted"], ())
    assert agg == {"pure_sae_soft_key": {"tasks_with_key_at_scale_floor": [2]}, "unrouted": {}}
    assert "median training token below the threshold of its own key at T2" in _report(tmp_path, {"arms": {}}, {"arms": agg})


def test_a_measure_without_a_training_seed_is_one_observation(tmp_path: Path) -> None:
    seeds = [42, 137, 256]
    runs_ = _mock_runs(seeds)
    for i, r in enumerate(runs_[1]):
        for arm, coll in (("dyn_sae_m256_hybrid", 0.18), ("pure_sae_soft_key", 0.15)):
            r["arms"][arm]["summary"].update(para_pair_collision=coll, para_route_recall=0.5, para_pair_collision_per_task=[coll, 0.1])
    met = core.score_pre_registered_hypotheses(seeds, *runs_, n_boot=50)["P4-H3"]["metrics"]
    one = met["hyb_vs_sae_pair_coll"]
    assert one["independent_observations"] == 1 and one["sign_flip"]["diff_mean"] == pytest.approx(0.03)
    assert one["sign_flip"]["p_two_sided"] is one["ci95_paired_t"]["ci_low"] is None
    assert met["seed_free_measures"] == ["para_pair_collision", "para_route_recall"]
    assert met["over_tasks"]["hyb_vs_sae_pair_coll"]["sign_flip"]["n"] == 2.0 and met["over_tasks"]["hyb_vs_grace_para_route_recall"] is None
    assert "do not depend on the training seed" in _report(tmp_path, {"arms": {}}, {"arms": {}}, met)
    runs_[1][0]["arms"]["pure_sae_soft_key"]["summary"]["para_pair_collision"] = 0.16
    met = core.score_pre_registered_hypotheses(seeds, *runs_, n_boot=50)["P4-H3"]["metrics"]
    assert met["hyb_vs_sae_pair_coll"]["sign_flip"]["p_two_sided"] is not None


def test_the_scored_majority_stays_and_the_verdicts_with_four_fifths_are_described(
    tmp_path: Path, p3_files: dict[str, str], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """All but one seed is scored; where 80% of the seeds is another number, its verdicts stand beside the score."""
    assert [core._seed_thresholds(n)[1] for n in (1, 2, 3, 4, 5, 10)] == [1, 2, 3, 3, 4, 9]
    config, cfg, folder = _cli_config(tmp_path, **p3_files)
    seeds = list(range(1, 11))
    c1, c2, c3, *audits = _mock_runs(seeds)
    guard, base = SafeTailEvaluator(None).snapshot_stats(), {"per_task_top1": [0.2] * 6, "avg_top1": 0.2}  # type: ignore[arg-type]
    for group in (c1, c2, c3):
        for s, r in zip(seeds, group):
            r.update(seed=s, bf16_sanity_guard=guard, base_ungrafted=base, n16_scaling_probe={})
    # On two of ten seeds the momentum-SGD twin forgets more than the Adam arm: 8 wins, short of 9.
    for r in c3[:2]:
        r["arms"]["shared_ufr_momsgd"]["summary"]["final_forget_kl_t0_t5"] = 2.0 * r["arms"]["shared_ufr_adam"]["summary"]["final_forget_kl_t0_t5"]
    for suite, group in (("C1", c1), ("C2", c2), ("C3", c3)):
        for s, r in zip(seeds, group):
            core.attach_fingerprint(r, "-", seed=s)
            core.atomic_write_json(folder / f"{suite.lower()}_seed_{s}.json", r)
    for audit in audits:
        audit.setdefault("aggregated", {})
    monkeypatch.setattr(core, "_expected_seed_fps", lambda *a: ("-",))
    monkeypatch.setattr(core, "run_blind_generation_audit_suite", lambda tag, *a, **k: audits[0 if tag == "C1" else 1])
    monkeypatch.setattr(core, "answer_floors", lambda *a: {f"suite_c{i}": {"test": [0.1]} for i in (1, 2, 3)})
    monkeypatch.setattr(core, "summarize_dark_matter_with_nulls", lambda *_: {})
    monkeypatch.setattr(core, "_KNOWN_D_MODEL", {})

    def _summary(chosen: list[int]) -> tuple[dict[str, Any], str]:
        out = tmp_path / f"seeds_{len(chosen)}"
        _cli(config, "--suite", "aggregate", "--seeds", *map(str, chosen), "--summary-dir", str(out))
        return json.loads((out / "summary.json").read_text(encoding="utf-8")), next(out.glob("*_REPORT.md")).read_text(encoding="utf-8")

    ten, report = _summary(seeds)
    other = ten["other_majority"]
    assert (other["scored_majority"], other["four_fifths_majority"]) == (9, 8)
    assert ten["hypotheses"]["P4-H4"]["verdict"] == "FAIL (NO-GO)" != other["verdicts_with_four_fifths"]["P4-H4"]
    assert "scored with 9 of 10 seeds. Described, not scored: with 8 of 10" in report
    five, report = _summary(seeds[:5])
    assert "other_majority" not in five and "Described, not scored" not in report

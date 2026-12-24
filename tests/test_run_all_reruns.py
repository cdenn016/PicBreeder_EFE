"""Tests of the stage 3 run-everything orchestrator (``scripts/run_all_reruns.py``) and the device helper.

No experiment runs here: step commands are ``python -c`` one-liners injected through ``steps=``, and
the git, runtime and determinism probes are fakes.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_orchestrator() -> Any:
    spec = importlib.util.spec_from_file_location("run_all_reruns", REPO_ROOT / "scripts" / "run_all_reruns.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_all_reruns"] = mod
    spec.loader.exec_module(mod)
    return mod


rar = _load_orchestrator()


class FakeGit:
    def __init__(self, commit: str = "a" * 40, dirty: list[str] | None = None, tracked: set[str] | None = None) -> None:
        self._commit = commit
        self._dirty = dirty or []
        self._tracked = tracked or set()

    def commit(self) -> str:
        return self._commit

    def dirty_code_paths(self) -> list[str]:
        return list(self._dirty)

    def tracked_files(self) -> set[str]:
        return set(self._tracked)


def fake_runtime(device: str) -> dict[str, Any]:
    return {"device": device, "cpu_model": "Test CPU", "cpu_flags": ["avx2"], "torch": "0.0-test",
            "gpu_name": "Test GPU" if device == "cuda" else None, "cuda_bf16_supported": device == "cuda"}


class FakeDeterminism:
    def __init__(self, passed: bool = True) -> None:
        self.passed = passed
        self.calls: list[str] = []

    def __call__(self, device: str, **_: Any) -> dict[str, Any]:
        self.calls.append(device)
        return {"passed": self.passed, "differing_passes": 0 if self.passed else 3, "repeat_passes": 10}


def _fake_steps(fail_second: bool = False) -> list[Any]:
    ok = (sys.executable, "-c", "print(1)")
    bad = (sys.executable, "-c", "import sys; sys.exit(3)")
    return [
        rar.Step("a_first", "p1", "first", raw_command=ok, estimate_h=0.1),
        rar.Step("b_second", "p1", "second", raw_command=bad if fail_second else ok, needs=("a_first",), estimate_h=0.2),
    ]


def _run(tmp_path: Path, argv: list[str], *, steps: list[Any] | None = None, git: FakeGit | None = None,
         det: FakeDeterminism | None = None) -> int:
    state = tmp_path / "campaign" / "state.json"
    return rar.run(
        ["--state-file", str(state), *argv],
        steps=steps if steps is not None else _fake_steps(),
        repo_root=tmp_path,
        git=git or FakeGit(),
        runtime_probe=fake_runtime,
        determinism_runner=det or FakeDeterminism(),
    )


def _state(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "campaign" / "state.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Step list
# ---------------------------------------------------------------------------


def test_default_steps_are_a_dag_in_dependency_order() -> None:
    steps = rar.default_steps()
    rar.validate_dag(steps)
    index = {s.id: i for i, s in enumerate(steps)}
    for s in steps:
        for d in s.needs:
            assert index[d] < index[s.id], (s.id, d)
    # Shared artifacts come before every paper step.
    first_paper = min(i for s, i in ((s, index[s.id]) for s in steps) if s.paper != "shared")
    assert all(index[s.id] < first_paper for s in steps if s.paper == "shared")


def test_validate_dag_rejects_bad_order_unknown_and_duplicates() -> None:
    a = rar.Step("a", "p1", "a", raw_command=("x",))
    b = rar.Step("b", "p1", "b", raw_command=("x",), needs=("a",))
    rar.validate_dag([a, b])
    with pytest.raises(ValueError, match="does not precede"):
        rar.validate_dag([b, a])
    with pytest.raises(ValueError, match="unknown"):
        rar.validate_dag([rar.Step("c", "p1", "c", raw_command=("x",), needs=("zzz",))])
    with pytest.raises(ValueError, match="duplicate"):
        rar.validate_dag([a, a])


def _producer(steps: list[Any], rel_path: str) -> str | None:
    rel = rel_path.rstrip("/")
    for s in steps:
        for o in s.outputs:
            if rel == o or rel.startswith(o.rstrip("/") + "/"):
                return s.id
    return None


@pytest.mark.parametrize(
    ("step_id", "config", "keys"),
    [
        ("p4_gemma3", "p4_gemma3_1b.yaml", ("p3_suite_b_runs_dir", "p3_phase0_artifacts", "preflight_dir")),
        ("p4_gemma2", "p4_gemma2_2b.yaml", ("p3_suite_b_runs_dir", "p3_phase0_artifacts", "preflight_dir")),
        ("p3_suite_a_gemma3", "p3_gemma3_1b_full.yaml", ("phase0_artifacts",)),
        ("p3_suite_a_gemma2", "p3_gemma2_2b_full.yaml", ("phase0_artifacts",)),
        ("p2_phase2", "phase2_observer_ablation.yaml", ("artifact_pt",)),
        ("p2_phase3", "phase3_sae_eot_ablation.yaml", ("whitening_and_concepts_pt",)),
        ("p2_phase3b", "phase3b_deepity_cure.yaml", ("whitening_and_concepts_pt",)),
        ("p2_phase7", "phase7_shared_bridge.yaml", ("phase0_pt", "phase3b_runs_dir")),
    ],
)
def test_config_inputs_are_produced_by_declared_dependencies(step_id: str, config: str, keys: tuple[str, ...]) -> None:
    """Every upstream path a YAML config reads comes from a step listed in ``needs``."""
    steps = rar.default_steps()
    step = next(s for s in steps if s.id == step_id)
    cfg = yaml.safe_load((REPO_ROOT / "llm_efe_picbreeder" / "configs" / config).read_text(encoding="utf-8"))

    def find(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
            for v in obj.values():
                hit = find(v, key)
                if hit is not None:
                    return hit
        return None

    for key in keys:
        path = find(cfg, key)
        assert isinstance(path, str), (config, key)
        producer = _producer(steps, path)
        assert producer is not None, f"no step produces {path}"
        assert producer in step.needs, f"{step_id} reads {path} from {producer} but does not need it"


def test_hardcoded_cross_step_inputs_are_declared() -> None:
    needs = {s.id: set(s.needs) for s in rar.default_steps()}
    assert "p3_suite_a_gemma3" in needs["p3_suite_b_gemma3"]  # SUITE_A_CKPT_DIR
    assert "p3_suite_a_gemma2" in needs["p3_suite_b_gemma2"]  # WAVE1_CKPT_DIR
    assert "p1_branching_2000" in needs["p1_exaptation_bursts"]  # gen_1999.pt
    assert {"p1_branching_1000", "p1_exaptation_bursts"} <= needs["p1_picbreeder_basis"]
    assert {"p1_hero_run", "p1_ufr_forgetting"} <= needs["p1_kumar"]
    assert {"p1_hero_run", "p1_ablations_legacy"} <= needs["p1_weight_space"]


# ---------------------------------------------------------------------------
# Dry run and commands
# ---------------------------------------------------------------------------


def test_dry_run_prints_plan_and_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EFE_DEVICE", raising=False)
    code = rar.run(["--dry-run", "--state-file", str(tmp_path / "s.json")])
    out = capsys.readouterr().out
    assert code == 0
    assert "device=cpu" in out and "Total estimate" in out
    for s in rar.select_steps(rar.default_steps()):
        assert s.id in out
    assert "scripts/run_ablations.py --seeds 42 137 256 512 1024" in out
    assert "launch_deterministic" not in out
    assert not (tmp_path / "s.json").exists()


def test_dry_run_cuda_routes_only_paper1_through_the_deterministic_launcher(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = rar.run(["--dry-run", "--device", "cuda", "--state-file", str(tmp_path / "s.json")])
    out = capsys.readouterr().out
    assert code == 0
    cmds = [ln for ln in out.splitlines() if ln.strip().startswith("$ ")]
    # run_r2_verify_p1.py (block 3, RFF versus exact GP) is a CPU-only Paper 1 analysis.
    p1 = [c for c in cmds if (" scripts/run_" in c or "render_gallery" in c) and "run_r2_verify_p1.py" not in c]
    assert all("launch_deterministic" not in c and "--device" not in c for c in cmds if "run_r2_verify_p1.py" in c)
    llm = [c for c in cmds if "llm_efe_picbreeder/scripts/" in c]
    assert p1 and all("launch_deterministic.py" in c and "--device cuda" in c for c in p1)
    assert llm and all("launch_deterministic" not in c and "--device" not in c for c in llm)


def test_seed_preset_and_controls_reach_the_commands() -> None:
    steps = {s.id: s for s in rar.default_steps()}
    cfg = rar.RunConfig(seed_preset="dev5_plus_fresh5", with_controls=True)
    abl = rar.build_command(steps["p1_ablations"], cfg)
    assert "--seed-preset" in abl and "--seeds" not in abl and "full_exact_gp" in abl
    p2 = rar.build_command(steps["p2_phase3b"], cfg)
    assert "llm_efe_picbreeder/configs/phase3b_deepity_cure_10seed.yaml" in p2 and "--with-factorial" in p2
    kumar_default = rar.build_command(steps["p1_kumar"], rar.RunConfig())
    assert "--seed-preset" not in kumar_default  # registered: the script keeps its own three seeds
    with pytest.raises(ValueError, match="fresh10"):
        rar.build_command(steps["p2_phase2"], rar.RunConfig(seed_preset="fresh10"))


# ---------------------------------------------------------------------------
# State file: resume, commit lock, determinism gate
# ---------------------------------------------------------------------------


def test_resume_skips_completed_and_reruns_interrupted(tmp_path: Path) -> None:
    det = FakeDeterminism()
    assert _run(tmp_path, [], det=det) == 0
    st = _state(tmp_path)
    assert {k: v["status"] for k, v in st["steps"].items()} == {"a_first": "completed", "b_second": "completed"}
    assert st["steps"]["a_first"]["git_commit"] == "a" * 40 and st["steps"]["a_first"]["device"] == "cpu"
    assert st["steps"]["a_first"]["determinism_check"]["passed"] is True
    log = Path(st["steps"]["a_first"]["log_path"])
    assert log.exists() and "1" in log.read_text(encoding="utf-8")

    assert _run(tmp_path, []) == 0
    st = _state(tmp_path)
    assert st["steps"]["a_first"]["attempts"] == 1 and st["steps"]["b_second"]["attempts"] == 1

    st["steps"]["b_second"]["status"] = "running"  # a session died mid-step
    (tmp_path / "campaign" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    assert _run(tmp_path, []) == 0
    st = _state(tmp_path)
    assert st["steps"]["a_first"]["attempts"] == 1
    assert st["steps"]["b_second"]["attempts"] == 2
    assert st["steps"]["b_second"]["previous_attempts"][-1]["status"] == "interrupted"


def test_commit_mismatch_is_refused_unless_overridden(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = _fake_steps()
    assert _run(tmp_path, ["--only", "a_first"], steps=steps) == 0
    code = _run(tmp_path, [], steps=steps, git=FakeGit(commit="b" * 40))
    assert code == rar.EXIT_REFUSED
    assert "one commit" in capsys.readouterr().err
    assert "b_second" not in _state(tmp_path)["steps"]

    # The override runs the step, records itself, and the final provenance check flags the mixed commits.
    code = _run(tmp_path, ["--allow-commit-mismatch"], steps=steps, git=FakeGit(commit="b" * 40))
    assert code == rar.EXIT_PROVENANCE
    st = _state(tmp_path)
    assert st["steps"]["b_second"]["status"] == "completed"
    assert any(o["flag"] == "--allow-commit-mismatch" for o in st["overrides"])
    summary = (tmp_path / "campaign" / "rerun_summary.md").read_text(encoding="utf-8")
    assert "step ran at " + "b" * 40 in summary


def test_dirty_tree_and_settings_change_are_refused(tmp_path: Path) -> None:
    assert _run(tmp_path, [], git=FakeGit(dirty=["src/x.py"])) == rar.EXIT_REFUSED
    assert not (tmp_path / "campaign" / "state.json").exists()
    assert _run(tmp_path, ["--only", "a_first"]) == 0
    assert _run(tmp_path, ["--with-controls"]) == rar.EXIT_REFUSED


def test_determinism_failure_blocks_steps_unless_overridden(tmp_path: Path) -> None:
    assert _run(tmp_path, [], det=FakeDeterminism(passed=False)) == rar.EXIT_REFUSED
    st = _state(tmp_path)
    assert st["steps"] == {} and st["determinism_checks"][-1]["passed"] is False
    assert _run(tmp_path, ["--allow-nondeterminism"], det=FakeDeterminism(passed=False)) == 0
    st = _state(tmp_path)
    assert any(o["flag"] == "--allow-nondeterminism" for o in st["overrides"])
    assert st["steps"]["a_first"]["determinism_check"]["passed"] is False


def test_failed_step_stops_the_run_and_is_recorded(tmp_path: Path) -> None:
    assert _run(tmp_path, [], steps=_fake_steps(fail_second=True)) == rar.EXIT_STEP_FAILED
    st = _state(tmp_path)
    assert st["steps"]["b_second"]["status"] == "failed" and st["steps"]["b_second"]["exit_code"] == 3


def test_stale_outputs_are_refused(tmp_path: Path) -> None:
    old = tmp_path / "outputs" / "x" / "cache.pt"
    old.parent.mkdir(parents=True)
    old.write_text("old", encoding="utf-8")
    past = time.time() - 86400
    os.utime(old, (past, past))
    steps = [rar.Step("a_first", "p1", "first", raw_command=(sys.executable, "-c", "print(1)"), outputs=("outputs/x",))]
    assert _run(tmp_path, [], steps=steps) == rar.EXIT_REFUSED
    # A refused session writes no state (audit S4), so nothing records a_first.
    assert not (tmp_path / "campaign" / "state.json").exists()
    # A tracked file is not a cache; the step runs, and the provenance check reports the file it did not write.
    assert _run(tmp_path, [], steps=steps, git=FakeGit(tracked={"outputs/x/cache.pt"})) == rar.EXIT_PROVENANCE
    summary = (tmp_path / "campaign" / "rerun_summary.md").read_text(encoding="utf-8")
    assert "files older than the step" in summary and "outputs/x/cache.pt" in summary


# A script that keeps its stored file. ``--resume`` reuses the file if the present code (code.txt) made it; otherwise
# the script stops, unless it is told to replace the file.
_GUARDED_SCRIPT = """
import sys
from pathlib import Path
seed, calls, code = Path("outputs/x/seed.json"), Path("calls.txt"), Path("code.txt").read_text()
with calls.open("a") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")
if not (seed.exists() and "--resume" in sys.argv and seed.read_text() == code):
    if seed.exists() and "--overwrite-stored" not in sys.argv:
        sys.exit(5)
    seed.parent.mkdir(parents=True, exist_ok=True)
    seed.write_text(code)
sys.exit(int(Path("exit.txt").read_text()))
"""


def _guarded(tmp_path: Path, exit_code: int, code: str = "new") -> list[Any]:
    (tmp_path / "guarded.py").write_text(_GUARDED_SCRIPT, encoding="utf-8")
    (tmp_path / "code.txt").write_text(code, encoding="utf-8")
    (tmp_path / "exit.txt").write_text(str(exit_code), encoding="utf-8")
    return [rar.Step("guarded", "p3", "guarded", script="guarded.py", outputs=("outputs/x",), estimate_h=0.1,
                     resume_args=("--resume",), overwrite_args=("--overwrite-stored",))]


def _calls(tmp_path: Path) -> list[str]:
    return (tmp_path / "calls.txt").read_text(encoding="utf-8").splitlines()


def test_a_repeated_attempt_replaces_the_files_of_the_earlier_one(tmp_path: Path) -> None:
    assert _run(tmp_path, [], steps=_guarded(tmp_path, 1)) == rar.EXIT_STEP_FAILED  # dies after storing its file
    assert _run(tmp_path, [], steps=_guarded(tmp_path, 0)) == 0
    assert _run(tmp_path, ["--rerun", "guarded"], steps=_guarded(tmp_path, 1)) == rar.EXIT_STEP_FAILED
    assert _run(tmp_path, ["--resume-interrupted"], steps=_guarded(tmp_path, 0)) == 0
    assert _calls(tmp_path) == ["", "--overwrite-stored", "--overwrite-stored", "--resume --overwrite-stored"]


def test_a_resumed_attempt_replaces_the_stored_runs_that_no_longer_match(tmp_path: Path) -> None:
    seed = tmp_path / "outputs" / "x" / "seed.json"
    assert _run(tmp_path, [], steps=_guarded(tmp_path, 1, code="first")) == rar.EXIT_STEP_FAILED
    later = ["--resume-interrupted", "--allow-commit-mismatch"]
    _run(tmp_path, later, steps=_guarded(tmp_path, 0, code="second"), git=FakeGit(commit="b" * 40))
    assert _state(tmp_path)["steps"]["guarded"]["status"] == "completed" and seed.read_text(encoding="utf-8") == "second"


def test_files_from_before_the_first_attempt_are_never_replaced(tmp_path: Path) -> None:
    old = tmp_path / "outputs" / "x" / "seed.json"
    old.parent.mkdir(parents=True)
    old.write_text("old", encoding="utf-8")
    past = time.time() - 86400
    os.utime(old, (past, past))
    for _ in range(2):  # the script stops on both attempts, although the second one is a repetition
        assert _run(tmp_path, ["--allow-stale-outputs"], steps=_guarded(tmp_path, 0)) == rar.EXIT_STEP_FAILED
    assert _run(tmp_path, ["--allow-stale-outputs", "--resume-interrupted"], steps=_guarded(tmp_path, 0)) == rar.EXIT_STEP_FAILED
    assert _calls(tmp_path) == ["", "", "--resume"] and old.read_text(encoding="utf-8") == "old"


def _an_hour_earlier(tmp_path: Path, *files: Path) -> None:
    """Move the times of the stored campaign and of ``files`` back by an hour, as if a long step had run."""
    path = tmp_path / "campaign" / "state.json"

    def back(match: re.Match[str]) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(rar._parse_time(match[0]) - 3600))

    path.write_text(re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", back, path.read_text(encoding="utf-8")), encoding="utf-8")
    for f in files:
        os.utime(f, (f.stat().st_mtime - 3600,) * 2)


@pytest.mark.parametrize("dirty", [[], ["src/x.py"]])
def test_files_kept_from_an_attempt_with_uncommitted_code_fail_the_provenance_check(tmp_path: Path, dirty: list[str]) -> None:
    assert _run(tmp_path, ["--allow-dirty"], steps=_guarded(tmp_path, 1), git=FakeGit(dirty=dirty)) == rar.EXIT_STEP_FAILED
    _an_hour_earlier(tmp_path, tmp_path / "outputs" / "x" / "seed.json")
    code = _run(tmp_path, ["--resume-interrupted"], steps=_guarded(tmp_path, 0))
    st = _state(tmp_path)["steps"]["guarded"]
    assert st["uncommitted_code"] == [] and st["previous_attempts"][0]["uncommitted_code"] == dirty
    assert st["output_files_not_written_by_step"] == 1
    summary = (tmp_path / "campaign" / "rerun_summary.md").read_text(encoding="utf-8")
    assert code == (rar.EXIT_PROVENANCE if dirty else 0)
    assert ("1 files kept from an attempt that started with uncommitted changes: outputs/x/seed.json" in summary) == bool(dirty)


# Scripts that hand their command line to a shared module, by the call that does it.
_SHARED_COMMAND_LINES = {"run_suite_a(": "grafting/p3_suite_a_protocol.py", "run_p4_cli(": "plasticity/p4_runner_core.py"}


def _command_line_source(script: str) -> str:
    """Text of a script, with that of the shared module that parses its options, if there is one."""
    text = (REPO_ROOT / script).read_text(encoding="utf-8")
    package = REPO_ROOT / "llm_efe_picbreeder" / "src" / "llm_efe_picbreeder"
    return text + "".join((package / module).read_text(encoding="utf-8") for call, module in _SHARED_COMMAND_LINES.items() if call in text)


def test_every_script_that_keeps_its_stored_files_can_be_repeated() -> None:
    for s in rar.default_steps():
        text = _command_line_source(s.script)
        assert bool(s.overwrite_args) == ("--overwrite" in text or "refuse_to_replace(" in text), s.id
        assert all(f'"{a}' in text or f"``{a}``" in text for a in s.overwrite_args), s.id
        if s.overwrite_args:
            assert rar.build_command(s, rar.RunConfig(), overwrite=True) != rar.build_command(s, rar.RunConfig())


def test_ten_seed_configs_of_the_language_model_steps_name_the_declared_folders() -> None:
    """No ten-seed run writes into a registered folder, and Suite B starts from the Suite A checkpoints of its own seeds."""
    ten, registered = rar.RunConfig(seed_preset="dev5_plus_fresh5"), _registered_outputs()
    steps = {s.id: s for s in rar.default_steps() if s.seed_mode == "config10"}
    keys = {"p3_suite_a": "suite_a_output_dir", "p3_suite_b": "suite_b_output_dir", "p4": "output_root"}
    for sid, step in steps.items():
        folder = rar.step_outputs(step, ten)[0]
        assert folder.endswith("_10seed") and not any(_nested(folder, r) for r in registered), sid
        exp = yaml.safe_load((REPO_ROOT / step.config_10seed).read_text(encoding="utf-8"))["experiment"]
        named = exp[keys.get(sid.rsplit("_", 1)[0], "output_dir")]
        assert folder.endswith(named), sid  # one config names its folder relative to the package
        if sid.startswith("p3_suite_b"):
            suite_a = rar.step_outputs(steps[sid.replace("suite_b", "suite_a")], ten)[0]
            assert exp["suite_a_checkpoints_dir"] == f"{suite_a}/checkpoints"


@pytest.mark.parametrize("model", ["gemma3", "gemma2"])
def test_ten_seed_paper4_starts_from_the_ten_seed_paper3_runs(model: str) -> None:
    """Paper 4 finds the Suite A checkpoints beside the Suite B folder that its config names."""
    ten = rar.RunConfig(seed_preset="dev5_plus_fresh5")
    steps = {s.id: s for s in rar.default_steps()}
    exp = yaml.safe_load((REPO_ROOT / steps[f"p4_{model}"].config_10seed).read_text(encoding="utf-8"))["experiment"]
    assert exp["p3_suite_b_runs_dir"] == rar.step_outputs(steps[f"p3_suite_b_{model}"], ten)[0] + "/runs"


def test_uncommitted_code_is_checked_in_every_session_with_steps_to_run(tmp_path: Path) -> None:
    assert _run(tmp_path, ["--only", "a_first"]) == 0
    dirty = FakeGit(dirty=["src/x.py", "README.md"])
    assert _run(tmp_path, [], git=dirty) == rar.EXIT_REFUSED
    assert "b_second" not in _state(tmp_path)["steps"]
    assert _run(tmp_path, ["--only", "a_first"], git=dirty) == 0  # nothing to run
    assert _run(tmp_path, ["--allow-dirty"], git=dirty) == rar.EXIT_PROVENANCE
    st = _state(tmp_path)
    assert st["steps"]["a_first"]["uncommitted_code"] == [] and st["steps"]["b_second"]["uncommitted_code"] == ["src/x.py"]
    assert st["overrides"][-1]["flag"] == "--allow-dirty"
    assert "started with uncommitted changes in src/x.py" in (tmp_path / "campaign" / "rerun_summary.md").read_text(encoding="utf-8")


def test_a_failed_determinism_check_binds_and_mirrors_nothing(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "local.txt").write_text("l", encoding="utf-8")
    root = tmp_path / "mirror"
    argv = ["--output-root", str(root)]
    assert _run(tmp_path, argv, det=FakeDeterminism(passed=False)) == rar.EXIT_REFUSED
    assert not (root / "outputs").exists()
    # No step ran, so another commit and other settings are free to start the campaign; the failed check stays on record.
    assert _run(tmp_path, [*argv, "--with-controls"], git=FakeGit(commit="b" * 40)) == 0
    st = _state(tmp_path)
    assert st["git_commit"] == "b" * 40 and st["settings"]["with_controls"] is True and st["overrides"] == []
    assert [d["passed"] for d in st["determinism_checks"]] == [False, True]
    assert (root / "outputs" / "local.txt").exists()


def test_rerun_marks_dependents_and_refuses_unknown_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, []) == 0
    assert _run(tmp_path, ["--rerun", "a_first", "typo"]) == rar.EXIT_REFUSED
    assert "typo" in capsys.readouterr().err
    assert _run(tmp_path, ["--only", "a_first", "--rerun", "a_first"]) == 0
    st = _state(tmp_path)["steps"]
    assert (st["a_first"]["attempts"], st["b_second"]["attempts"], st["b_second"]["status"]) == (2, 1, "pending")
    assert "[rerun] b_second: marked for rerun with a step it depends on (not selected in this session)" in capsys.readouterr().out
    assert _run(tmp_path, []) == 0
    assert _state(tmp_path)["steps"]["b_second"]["attempts"] == 2


def test_a_step_that_ran_before_its_dependency_fails_the_provenance_check(tmp_path: Path) -> None:
    assert _run(tmp_path, []) == 0
    st = _state(tmp_path)
    st["steps"]["a_first"]["ended_at"] = "2999-01-01T00:00:00Z"
    (tmp_path / "campaign" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    assert _run(tmp_path, ["--check-only"]) == rar.EXIT_PROVENANCE
    assert "started before the present run of a_first" in (tmp_path / "campaign" / "rerun_summary.md").read_text(encoding="utf-8")


def test_a_dependency_of_another_campaign_that_ran_again_fails_the_provenance_check(tmp_path: Path) -> None:
    other, summary = tmp_path / "main" / "state.json", tmp_path / "campaign" / "rerun_summary.md"
    other.parent.mkdir()
    dep = {"status": "completed", "git_commit": "a" * 40, "started_at": "2000-01-01T00:00:00Z", "ended_at": "2000-01-01T01:00:00Z"}
    main = {"git_commit": "a" * 40, "settings": {"device": "cpu"}, "processors": rar.runtime_lock(fake_runtime("cpu"))}

    def write(**change: str) -> None:
        other.write_text(json.dumps({**main, "steps": {"a_first": {**dep, **change}}}), encoding="utf-8")

    write()
    argv = ["--only", "b_second", "--deps-from-state", str(other)]
    assert _run(tmp_path, argv) == 0 and _run(tmp_path, ["--check-only"]) == 0
    write(ended_at="2999-01-01T00:00:00Z")
    assert _run(tmp_path, ["--check-only"]) == rar.EXIT_PROVENANCE
    assert "started before the present run of a_first in " in summary.read_text(encoding="utf-8")
    write(status="failed")
    assert _run(tmp_path, ["--check-only"]) == rar.EXIT_PROVENANCE
    assert "a_first, which it depends on, is no longer completed in " in summary.read_text(encoding="utf-8")
    other.unlink()  # nothing left to compare with
    assert _run(tmp_path, ["--check-only"]) == 0


# ---------------------------------------------------------------------------
# Parallel scheduling (--jobs, --thread-budget)
# ---------------------------------------------------------------------------


_TIMED_STEP = """
import sys, time
from pathlib import Path
ev, name, code, waits = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
t0 = time.time()
(ev / f"{name}.start").write_text(str(t0))
while not all((ev / w).exists() for w in waits):
    if time.time() - t0 > 60:
        sys.exit(9)
    time.sleep(0.02)
(ev / f"{name}.txt").write_text(f"{t0} {time.time()}")
sys.exit(code)
"""


def _timed(tmp_path: Path, name: str, *, needs: tuple[str, ...] = (), outputs: tuple[str, ...] = (),
           waits_for: tuple[str, ...] = (), exit_code: int = 0, threads_pin: int | None = None) -> Any:
    """A fake step that records its start in ``ev/<name>.start`` and its start and end time in ``ev/<name>.txt``.

    It ends only when every file of ``waits_for`` exists in ``ev``, or fails with exit code 9 after a minute. Steps that
    wait for each other's start show that they ran at the same time, however slowly their processes start.
    """
    (tmp_path / "ev").mkdir(exist_ok=True)
    return rar.Step(name, "p1", name, raw_command=(sys.executable, "-c", _TIMED_STEP, str(tmp_path / "ev"), name, str(exit_code), *waits_for),
                    needs=needs, outputs=outputs, estimate_h=0.01, threads_pin=threads_pin)


def _intervals(tmp_path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for f in (tmp_path / "ev").glob("*.txt"):
        a, b = f.read_text(encoding="utf-8").split()
        out[f.stem] = (float(a), float(b))
    return out


def _running(out: str) -> list[tuple[set[str], int]]:
    """The running steps and their summed threads, as the orchestrator printed them after every start and end."""
    return [(set(re.findall(r"(\w+):\d+", names)), int(threads)) for names, threads in re.findall(r"running \[([^\]]*)\] (\d+)", out)]


def test_parallel_runs_steps_in_dependency_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    together = ("a.start", "b.start", "c.start")
    steps = [
        _timed(tmp_path, "a", waits_for=together), _timed(tmp_path, "b", waits_for=together), _timed(tmp_path, "c", waits_for=together),
        _timed(tmp_path, "d", needs=("a", "b")), _timed(tmp_path, "e", needs=("d",)), _timed(tmp_path, "f", needs=("c",)),
    ]
    assert _run(tmp_path, ["--jobs", "3"], steps=steps) == 0
    st = _state(tmp_path)
    assert all(st["steps"][s.id]["status"] == "completed" for s in steps)
    iv = _intervals(tmp_path)
    for s in steps:
        for d in s.needs:
            assert iv[d][1] <= iv[s.id][0], (d, s.id)
    out = capsys.readouterr().out
    assert max(len(names) for names, _ in _running(out)) == 3
    assert "[start] a" in out and "running [" in out and "[done] e" in out
    assert st["sessions"][-1]["jobs"] == 3


def test_thread_budget_limits_concurrency_and_threads_are_recorded(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    partner = {"a": "b", "b": "a", "c": "d", "d": "c"}
    steps = [_timed(tmp_path, n, threads_pin=6, waits_for=(f"{p}.start",)) for n, p in partner.items()]
    assert _run(tmp_path, ["--jobs", "4", "--thread-budget", "12"], steps=steps) == 0
    st = _state(tmp_path)
    assert all(st["steps"][n]["threads"] == 6 and st["steps"][n]["threads_source"] == "script pin" for n in "abcd")
    assert max(threads for _, threads in _running(capsys.readouterr().out)) == 12


def test_step_over_the_thread_budget_is_refused_in_parallel_mode(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, "big", threads_pin=20), _timed(tmp_path, "small")]
    assert _run(tmp_path, ["--jobs", "2"], steps=steps) == rar.EXIT_REFUSED
    assert not (tmp_path / "campaign" / "state.json").exists()


def test_step_threads_sources() -> None:
    steps = {s.id: s for s in rar.default_steps()}
    cfg = rar.RunConfig()
    assert rar.step_threads(steps["p1_ablations"], cfg) == (3, "command")
    assert rar.step_threads(steps["s0_phase0_gemma3"], cfg) == (6, "command")
    assert rar.step_threads(steps["p1_kumar"], cfg) == (12, "script pin")
    assert rar.step_threads(steps["p1_hero_run"], cfg) == (rar.UNKNOWN_STEP_THREADS, "unknown")
    pinned = rar.RunConfig(threads=2)
    assert rar.step_threads(steps["p1_ablations"], pinned) == (2, "--threads")
    assert rar.step_threads(steps["p1_kumar"], pinned) == (12, "script pin")
    assert rar.step_threads(steps["p1_hero_run"], pinned) == (2, "--threads (environment)")
    extra = rar.RunConfig(extra_args=(("p1_branching_500", ("--threads", "5")),))
    assert rar.step_threads(steps["p1_branching_500"], extra) == (5, "command")


def test_overlapping_outputs_are_never_co_scheduled(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert rar.outputs_overlap(["outputs/x"], ["outputs/x/sub"]) and rar.outputs_overlap(["outputs/x/"], ["outputs/x"])
    assert not rar.outputs_overlap(["outputs/x"], ["outputs/xy"])
    steps = [_timed(tmp_path, "x", outputs=("outputs/x",), waits_for=("z.start",)),
             _timed(tmp_path, "y", outputs=("outputs/x/sub",)),
             _timed(tmp_path, "z", outputs=("outputs/z",), waits_for=("x.start",))]
    assert _run(tmp_path, ["--jobs", "3"], steps=steps) == 0
    sets = [names for names, _ in _running(capsys.readouterr().out)]
    assert not any({"x", "y"} <= names for names in sets)
    assert any({"x", "z"} <= names for names in sets)


def test_parallel_failure_blocks_only_its_dependents(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, "a", exit_code=3), _timed(tmp_path, "b", needs=("a",)),
             _timed(tmp_path, "c"), _timed(tmp_path, "d", needs=("c",))]
    assert _run(tmp_path, ["--jobs", "2", "--keep-going"], steps=steps) == rar.EXIT_STEP_FAILED
    st = _state(tmp_path)["steps"]
    assert st["a"]["status"] == "failed" and st["a"]["exit_code"] == 3
    assert "b" not in st
    assert st["c"]["status"] == "completed" and st["d"]["status"] == "completed"


def test_parallel_failure_without_keep_going_lets_running_steps_finish_and_starts_nothing(tmp_path: Path) -> None:
    # c outlives a, so that no place is free for d before a has failed.
    steps = [_timed(tmp_path, "a", exit_code=3), _timed(tmp_path, "c", waits_for=("a.txt",)), _timed(tmp_path, "d")]
    assert _run(tmp_path, ["--jobs", "2"], steps=steps) == rar.EXIT_STEP_FAILED
    st = _state(tmp_path)["steps"]
    assert st["a"]["status"] == "failed" and st["c"]["status"] == "completed" and "d" not in st


def test_resume_after_an_interrupted_parallel_session(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, "a"), _timed(tmp_path, "b"), _timed(tmp_path, "c", needs=("a",))]
    assert _run(tmp_path, [], steps=steps) == 0  # serial session first: state as the serial orchestrator wrote it
    st = _state(tmp_path)
    st["steps"]["b"]["status"] = "running"  # a parallel session died with two steps running
    st["steps"]["c"]["status"] = "running"
    (tmp_path / "campaign" / "state.json").write_text(json.dumps(st), encoding="utf-8")
    # --jobs and --thread-budget are scheduling only: no settings-mismatch refusal.
    assert _run(tmp_path, ["--jobs", "2", "--thread-budget", "8"], steps=steps) == 0
    st = _state(tmp_path)
    assert st["steps"]["a"]["attempts"] == 1
    for n in ("b", "c"):
        assert st["steps"][n]["status"] == "completed" and st["steps"][n]["attempts"] == 2
        assert st["steps"][n]["previous_attempts"][-1]["status"] == "interrupted"
    assert not any(o["flag"] == "--allow-settings-change" for o in st["overrides"])


def test_child_processes_get_utf8_stdio(tmp_path: Path) -> None:
    env = rar.step_env(rar.Step("a", "p1", "a", raw_command=("x",)), rar.RunConfig(), online=False, repo_root=tmp_path, base={})
    assert env["PYTHONUTF8"] == "1" and env["PYTHONIOENCODING"] == "utf-8"
    assert "PYTHONUTF8" not in rar.RunConfig().locked_settings()
    steps = [rar.Step("greek", "p1", "greek", raw_command=(sys.executable, "-c", "print('\\u03b1 \\u03b2 \\u0393')"))]
    assert _run(tmp_path, [], steps=steps) == 0
    log = Path(_state(tmp_path)["steps"]["greek"]["log_path"])
    assert "α β Γ" in log.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Persistence and the device helper
# ---------------------------------------------------------------------------


def test_sync_tree_restores_and_mirrors(tmp_path: Path) -> None:
    src, dst = tmp_path / "src", tmp_path / "dst"
    (src / "a").mkdir(parents=True)
    (src / "a" / "f.json").write_text("1", encoding="utf-8")
    assert rar.sync_tree(src, dst, delete_extraneous=False)["copied"] == 1
    assert rar.sync_tree(src, dst, delete_extraneous=False)["copied"] == 0
    (dst / "extra.txt").write_text("x", encoding="utf-8")
    assert rar.sync_tree(src, dst, delete_extraneous=True)["deleted"] == 1
    assert (dst / "a" / "f.json").read_text(encoding="utf-8") == "1"


def test_device_helper_defaults_to_cpu() -> None:
    from efe_picbreeder.device import resolve_device_choice

    assert resolve_device_choice(None, env={}) == "cpu"
    assert resolve_device_choice(None, env={"EFE_DEVICE": "cpu"}) == "cpu"
    assert resolve_device_choice("auto", env={}, cuda_available=False) == "cpu"
    assert resolve_device_choice(None, env={"EFE_DEVICE": "cuda"}, cuda_available=True) == "cuda"
    with pytest.raises(RuntimeError):
        resolve_device_choice("cuda", env={}, cuda_available=False)
    with pytest.raises(ValueError):
        resolve_device_choice("tpu", env={})


# ---------------------------------------------------------------------------
# Ten-seed Paper 1 runs (stage 2 decisions, addendum of 2026-12-10)
# ---------------------------------------------------------------------------

TEN_SEED_P1_STEPS: tuple[str, ...] = (
    "p1_ablations", "p1_phase10_ablation", "p1_cascading", "p1_semantic_emergence", "p1_phase5",
    "p1_ufr_forgetting", "p1_kumar", "p1_weight_space", "p1c_selector_ablated_ufr", "p1c_exaptation_budget_matched",
)
LAUNCHER = REPO_ROOT / "scripts" / "launch_supplementary.ps1"


def _launcher_list(name: str) -> list[str]:
    """The items of ``$<name> = @( ... )`` in the launcher, ``$Variable`` items included."""
    block = re.search(rf"^\${name} = @\((.*?)^\)", LAUNCHER.read_text(encoding="utf-8"), re.M | re.S)
    assert block is not None, name
    return [quoted or variable for quoted, variable in re.findall(r'"([^"]*)"|(\$\w+)', block[1])]


SUPPLEMENTARY_STEPS: tuple[str, ...] = tuple(_launcher_list("Steps"))


def _registered_outputs() -> list[str]:
    """Every output folder of every step under the registered (five-seed) settings, controls on."""
    cfg = rar.RunConfig(with_controls=True)
    return [o for s in rar.default_steps() for o in rar.step_outputs(s, cfg)]


def _nested(a: str, b: str) -> bool:
    a, b = a.rstrip("/"), b.rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


@pytest.mark.parametrize("preset", ["dev5_plus_fresh5", "fresh10"])
@pytest.mark.parametrize("step_id", TEN_SEED_P1_STEPS)
def test_ten_seed_paper1_outputs_and_commands_never_touch_five_seed_folders(step_id: str, preset: str) -> None:
    steps = {s.id: s for s in rar.default_steps()}
    step = steps[step_id]
    cfg = rar.RunConfig(seed_preset=preset, with_controls=True)
    outs = rar.step_outputs(step, cfg)
    suffix = "_10seed" if preset == "dev5_plus_fresh5" else "_fresh10"
    assert outs and all(suffix in o for o in outs), outs
    registered = _registered_outputs()
    for o in outs:
        assert not any(_nested(o, r) for r in registered), (step_id, o)
    cmd = rar.build_command(step, cfg)
    path_args = [a for a in cmd if a.startswith("outputs/")]
    assert path_args, cmd  # the ten-seed folder is passed explicitly
    for a in path_args:
        assert suffix in a, (step_id, a)
        assert not any(_nested(a, r) for r in registered), (step_id, a)


def test_every_preset_step_has_a_ten_seed_folder_or_refuses() -> None:
    """No Paper 1 step that takes a seed preset may run a ten-seed preset into its registered folder."""
    cfg = rar.RunConfig(seed_preset="dev5_plus_fresh5", with_controls=True)
    registered = _registered_outputs()
    for s in rar.default_steps():
        if s.paper != "p1":
            continue
        if s.seed_mode in ("preset", "preset_replaces_seeds") or s.ten_seed_refusal:
            try:
                outs = rar.step_outputs(s, cfg)
                rar.build_command(s, cfg)
            except ValueError:
                assert s.ten_seed_refusal, s.id
                continue
            assert not any(_nested(o, r) for o in outs for r in registered), s.id


def test_ten_seed_kumar_reads_the_ten_seed_ufr_runs_and_five_seed_commands_are_unchanged() -> None:
    steps = {s.id: s for s in rar.default_steps()}
    ten = rar.RunConfig(seed_preset="dev5_plus_fresh5")
    kumar = rar.build_command(steps["p1_kumar"], ten)
    assert kumar[kumar.index("--ufr-runs-dir") + 1] == "outputs/paper1/ufr_forgetting_10seed/runs"
    assert kumar[kumar.index("--output-dir") + 1] == "outputs/paper1/kumar_alignment_10seed"
    ufr = rar.build_command(steps["p1_ufr_forgetting"], ten)
    assert ufr[ufr.index("--output-dir") + 1] == "outputs/paper1/ufr_forgetting_10seed"
    phase5 = rar.build_command(steps["p1_phase5"], ten)
    assert "--seed" not in phase5 and phase5[phase5.index("--seed-preset") + 1] == "dev5_plus_fresh5"
    # Block 3 is a single-archive analysis; a ten-seed preset would only repeat it (audit S5).
    with pytest.raises(ValueError, match="no ten-seed run"):
        rar.build_command(steps["p1_rff_vs_exact_gp"], ten)
    # Registered (five-seed) commands carry none of the ten-seed options.
    reg = rar.RunConfig()
    for sid in TEN_SEED_P1_STEPS:
        cmd = rar.build_command(steps[sid], reg)
        assert not any("10seed" in a for a in cmd), (sid, cmd)
        assert rar.step_outputs(steps[sid], reg) == steps[sid].outputs
    assert rar.build_command(steps["p1_kumar"], reg)[-2:] == ["--device", "cpu"]
    assert "--seed" in rar.build_command(steps["p1_phase5"], reg)


def test_ten_seed_weight_space_command_outputs_and_needs() -> None:
    steps = {s.id: s for s in rar.default_steps()}
    ws = steps["p1_weight_space"]
    ten = rar.RunConfig(seed_preset="dev5_plus_fresh5", with_controls=True, threads=8)
    cmd = rar.build_command(ws, ten)
    assert cmd[1] == "scripts/run_weight_space_experiment.py"
    assert cmd[cmd.index("--output-dir") + 1] == "outputs/paper1/weight_space_10seed"
    assert cmd[cmd.index("--ufr-runs-dir") + 1] == "outputs/paper1/ufr_forgetting_10seed/runs"
    assert cmd[cmd.index("--ablation-runs-dir") + 1] == "outputs/paper1/ablations_10seed/runs"
    assert cmd[cmd.index("--seed-preset") + 1] == "dev5_plus_fresh5"
    assert rar.step_outputs(ws, ten) == ("outputs/paper1/weight_space_10seed",)
    # Seed 42 reads outputs/paper1/hero_run directly (audit S8).
    assert set(rar.step_needs(ws, ten)) == {"p1_hero_run", "p1_ufr_forgetting", "p1_ablations"}
    # fresh10 reads and writes its own tree.
    fresh = rar.build_command(ws, rar.RunConfig(seed_preset="fresh10"))
    assert fresh[fresh.index("--output-dir") + 1] == "outputs/paper1/weight_space_fresh10"
    assert fresh[fresh.index("--ufr-runs-dir") + 1] == "outputs/paper1/ufr_forgetting_fresh10/runs"
    assert fresh[fresh.index("--ablation-runs-dir") + 1] == "outputs/paper1/ablations_fresh10/runs"
    # The ten-seed producers precede the step, so the scheduler can order them.
    order = [s.id for s in rar.default_steps()]
    assert order.index("p1_ufr_forgetting") < order.index("p1_weight_space")
    assert order.index("p1_ablations") < order.index("p1_weight_space")


def test_five_seed_weight_space_command_is_unchanged() -> None:
    ws = {s.id: s for s in rar.default_steps()}["p1_weight_space"]
    for cfg in (rar.RunConfig(), rar.RunConfig(seed_preset="dev5"), rar.RunConfig(with_controls=True)):
        cmd = rar.build_command(ws, cfg)
        assert cmd[1:] == ["scripts/run_weight_space_experiment.py", "--device", "cpu"], cmd
        assert rar.step_outputs(ws, cfg) == ("outputs/paper1/weight_space",)
        assert rar.step_needs(ws, cfg) == ("p1_hero_run", "p1_ablations_legacy")


def test_paper4_campaign_runs_its_own_preflight_over_a_failed_one_in_the_main_state(tmp_path: Path) -> None:
    """A dependency selected in --only runs here even when the other state lists it as failed; a
    dependency completed in this campaign's state wins over the other state; the rest come from there."""
    ok = (sys.executable, "-c", "print(1)")
    steps = [rar.Step("phase0", "shared", "p3 phase 0", raw_command=ok, estimate_h=0.1),
             rar.Step("preflight", "shared", "p4 preflight", raw_command=ok, estimate_h=0.1),
             rar.Step("suite_b", "p3", "suite b", raw_command=ok, needs=("phase0",), estimate_h=0.1),
             rar.Step("p4", "p4", "paper 4", raw_command=ok, needs=("phase0", "preflight", "suite_b"), estimate_h=0.1)]
    main = tmp_path / "main" / "state.json"
    main.parent.mkdir(parents=True)
    main.write_text(json.dumps({"git_commit": "b" * 40, "steps": {
        "phase0": {"status": "completed"}, "suite_b": {"status": "completed"}, "preflight": {"status": "failed"},
        "p4": {"status": "skipped"}}}), encoding="utf-8")
    argv = ["--only", "preflight", "p4", "--deps-from-state", str(main), "--keep-going", "--allow-external-mismatch"]
    assert _run(tmp_path, argv, steps=steps) == 0
    st = _state(tmp_path)
    assert st["steps"]["preflight"]["status"] == "completed" and st["steps"]["p4"]["status"] == "completed"
    assert "phase0" not in st["steps"] and "suite_b" not in st["steps"]
    assert st["external_dependencies"][-1]["steps"] == ["phase0", "suite_b"]
    # Only --only p4 now: the preflight is completed in this campaign's state, so the main state's
    # failed record is never consulted for it (it is not listed among the external dependencies).
    assert _run(tmp_path, ["--only", "p4", "--rerun", "p4", "--deps-from-state", str(main), "--allow-external-mismatch"], steps=steps) == 0
    st = _state(tmp_path)
    assert st["external_dependencies"][-1]["steps"] == ["phase0", "suite_b"]
    assert st["steps"]["p4"]["attempts"] == 2


def test_new_paper1_steps_have_their_own_folders() -> None:
    steps = {s.id: s for s in rar.default_steps()}
    san = steps["p1_sanity_checks"]
    assert san.script == "scripts/run_sanity_checks.py" and san.outputs == ("outputs/paper1/sanity_checks",)
    cmd = rar.build_command(san, rar.RunConfig())
    assert cmd[cmd.index("--save-dir") + 1] == "outputs/paper1/sanity_checks"
    gp = steps["p1_rff_vs_exact_gp"]
    assert "p1_ablations" in gp.needs and gp.outputs == ("outputs/paper1/rff_vs_exact_gp",)
    cmd = rar.build_command(gp, rar.RunConfig())
    assert cmd[cmd.index("--ablation-runs-dir") + 1] == "outputs/paper1/ablations_5seed/runs"
    others = [o for s in rar.default_steps() if s.id not in ("p1_sanity_checks", "p1_rff_vs_exact_gp")
              for o in s.outputs]
    for o in (*san.outputs, *gp.outputs):
        assert not any(_nested(o, r) for r in others), o
    for s in (san, gp):
        assert s.estimate_h is not None


def test_only_with_controls_selects_the_supplementary_steps_and_their_control_args() -> None:
    steps = rar.default_steps()
    sel = rar.select_steps(steps, only=SUPPLEMENTARY_STEPS, with_controls=True)
    assert {s.id for s in sel} == set(SUPPLEMENTARY_STEPS)
    cfg = rar.RunConfig(seed_preset="dev5_plus_fresh5", with_controls=True, threads=8)
    by_id = {s.id: s for s in sel}
    assert "full_exact_gp" in rar.build_command(by_id["p1_ablations"], cfg)
    assert "--flat-matched-injection" in rar.build_command(by_id["p1_cascading"], cfg)
    p2 = rar.build_command(by_id["p2_phase1"], cfg)
    assert "--matched-adaptation" in p2 and "llm_efe_picbreeder/configs/tier1_gemma3_1b_track1_10seed.yaml" in p2
    # Control-only steps listed in --only run even without --with-controls; unlisted ones never do.
    assert [s.id for s in rar.select_steps(steps, only=["p1c_selector_ablated_ufr"])] == ["p1c_selector_ablated_ufr"]
    assert all(not s.control_only for s in rar.select_steps(steps, only=["p1_ablations", "p2_phase1"], with_controls=True))
    # No output collision between any two supplementary steps.
    outs = {s.id: rar.step_outputs(s, cfg) for s in sel}
    ids = sorted(outs)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            assert not rar.outputs_overlap(outs[a], outs[b]), (a, b)


def test_supplementary_dry_run_lists_only_ten_seed_paper1_folders(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = rar.run(["--dry-run", "--device", "cpu", "--state-file", str(tmp_path / "s.json"),
                    "--seed-preset", "dev5_plus_fresh5", "--with-controls", "--threads", "8", "--only", *SUPPLEMENTARY_STEPS])
    out = capsys.readouterr().out
    assert code == 0
    registered = _registered_outputs()
    out_lines = [ln.split("outputs:", 1)[1] for ln in out.splitlines() if ln.strip().startswith("outputs:")]
    order = [s.id for s in rar.select_steps(rar.default_steps(), only=SUPPLEMENTARY_STEPS, with_controls=True)]
    assert len(out_lines) == len(order) == len(SUPPLEMENTARY_STEPS)
    for sid, line in zip(order, out_lines):
        if sid in TEN_SEED_P1_STEPS:
            for o in (p.strip() for p in line.split(",")):
                assert not any(_nested(o, r) for r in registered), (sid, o)


def test_the_launchers_two_campaigns_can_start(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The dry runs that the launcher makes before anything else, with the step lists and options of its own file."""
    assert set(TEN_SEED_P1_STEPS) <= set(SUPPLEMENTARY_STEPS)
    variables = {f"${n}": str(tmp_path / f"{n}.json") for n in ("StateFile", "P4StateFile", "MainState")}
    p4_steps = re.search(r'^\$P4Steps = @\((.*)\)$', LAUNCHER.read_text(encoding="utf-8"), re.M)
    assert p4_steps is not None
    for name, steps in (("Common", SUPPLEMENTARY_STEPS), ("P4Common", tuple(re.findall(r'"(\w+)"', p4_steps[1])))):
        script, *argv = [variables.get(a, a) for a in _launcher_list(name)]
        assert script == "scripts/run_all_reruns.py" and argv[-1] == "--only"
        assert rar.run([*argv, *steps, "--dry-run", "--device", "cpu"]) == 0, capsys.readouterr().err
        out = capsys.readouterr().out
        assert all(s in out for s in steps)


@pytest.mark.parametrize("preset", ["dev5_plus_fresh5", "fresh10"])
def test_the_folders_of_every_step_can_be_listed_under_a_ten_seed_preset(preset: str) -> None:
    """The stale-output check and the provenance check compare a step's folders with those of all other steps."""
    steps, cfg = rar.default_steps(), rar.RunConfig(seed_preset=preset, with_controls=True)
    for s in steps:
        assert isinstance(rar.owned_exclusions(s.id, steps, cfg), list), s.id


def _with_a_refused_step() -> list[Any]:
    refused = rar.Step("c_refused", "p1", "third", script="scripts/absent.py", outputs=("outputs/c",), ten_seed_refusal="one archive only")
    return [*_fake_steps(), refused]


def test_a_step_without_a_ten_seed_run_does_not_stop_the_others(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--seed-preset", "dev5_plus_fresh5"]
    assert _run(tmp_path, argv, steps=_with_a_refused_step()) == 0
    assert set(_state(tmp_path)["steps"]) == {"a_first", "b_second"}
    assert "[left out] c_refused: no ten-seed run: one archive only" in capsys.readouterr().out
    assert _run(tmp_path, [*argv, "--check-only"], steps=_with_a_refused_step()) == 0
    # Named in --only, it is refused with the reason.
    assert _run(tmp_path, [*argv, "--only", "c_refused"], steps=_with_a_refused_step()) == rar.EXIT_REFUSED
    assert "one archive only" in capsys.readouterr().err


def test_a_ten_seed_campaign_leaves_out_what_cannot_run() -> None:
    steps = rar.default_steps()
    for preset, left_out in (("registered", {"p1x_factorial_ufr"}), ("dev5_plus_fresh5", {"p1x_factorial_ufr", "p1_rff_vs_exact_gp"}),
                             ("fresh10", {"p1x_factorial_ufr", "p1_rff_vs_exact_gp"})):
        sel = rar.select_steps(steps, papers=["shared", "p1"], with_controls=True, seed_preset=preset)
        assert {s.id for s in steps if s.paper in ("shared", "p1")} - {s.id for s in sel} == left_out
        for s in sel:
            rar.build_command(s, rar.RunConfig(seed_preset=preset, with_controls=True))
        assert not left_out & {d for s in sel for d in rar.step_needs(s, rar.RunConfig(seed_preset=preset))}


@pytest.mark.parametrize("preset, papers", [("registered", None), ("dev5", None), ("dev5_plus_fresh5", None), ("fresh10", ["shared", "p1"])])
def test_the_notebooks_plan_cell_accepts_every_preset_of_its_form(preset: str, papers: list[str] | None, tmp_path: Path) -> None:
    """The settings cell and the plan cell run as written, with the orchestrator called in this process."""
    cells = ["".join(c["source"]) for c in json.loads((REPO_ROOT / "notebooks" / "Rerun_All_Colab.ipynb").read_text(encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    settings, plan = (next(c for c in cells if mark in c) for mark in ("REPO_COMMIT = ", "def orchestrator_args"))
    form = re.search(r"^SEED_PRESET = .*@param (\[.*\])$", settings, re.M)
    assert form is not None and set(json.loads(form[1])) == set(rar.SEED_PRESET_CHOICES)
    space: dict[str, Any] = {"sys": sys}
    exec(settings.replace('REPO_COMMIT = ""', f'REPO_COMMIT = "{"a" * 40}"'), space)
    space.update(SEED_PRESET=preset, PAPERS=papers, DRIVE_ROOT=str(tmp_path), STATE_FILE=str(tmp_path / "state.json"), WITH_CONTROLS=True)
    calls: list[list[str]] = []

    class Calls:
        @staticmethod
        def run(argv: list[str], check: bool) -> None:
            calls.append(argv)
            assert rar.run(argv[2:]) == 0

    space["subprocess"] = Calls
    exec(plan, space)
    space["SKIP"] = ["p1_kumar", "p1_phase5"]
    exec(plan, space)
    assert calls[0][-1] == "--dry-run" and "--skip" not in calls[0]
    assert calls[1][calls[1].index("--skip") + 1:][:2] == ["p1_kumar", "p1_phase5"]


def test_factorial_step_runs_only_under_the_ten_seed_preset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = {s.id: s for s in rar.default_steps()}
    fac = steps["p1x_factorial_ufr"]
    ten = rar.RunConfig(seed_preset="dev5_plus_fresh5", with_controls=True, threads=8)
    cmd = rar.build_command(fac, ten)
    assert cmd[1] == "scripts/run_factorial_ufr.py" and "--device" not in cmd
    assert cmd[cmd.index("--targets-runs-dir") + 1] == "outputs/paper1/ufr_forgetting_10seed/runs"
    assert cmd[cmd.index("--seed-preset") + 1] == "dev5_plus_fresh5"
    assert cmd[cmd.index("--output-dir") + 1] == "outputs/paper1/factorial_ufr"
    assert cmd[cmd.index("--pilot-json") + 1] == "outputs/paper1/factorial_ufr_pilot/pilot.json"
    assert cmd[cmd.index("--neat-tuning-json") + 1] == "outputs/paper1/factorial_ufr_tuning/tuning.json"
    assert not rar.outputs_overlap(rar.step_outputs(fac, ten), ["outputs/paper1/factorial_ufr_pilot", "outputs/paper1/factorial_ufr_tuning"])
    assert rar.build_command(fac, ten, resume=True)[-1] == "--resume"
    assert rar.step_outputs(fac, ten) == ("outputs/paper1/factorial_ufr",)
    assert "p1_ufr_forgetting" in rar.step_needs(fac, ten)
    assert rar.step_threads(fac, ten) == (16, "script pin")
    assert fac.estimate_h is not None
    order = [s.id for s in rar.default_steps()]
    assert all(order.index(d) < order.index("p1x_factorial_ufr") for d in fac.needs)
    for preset in ("registered", "dev5", "fresh10"):
        with pytest.raises(ValueError, match="runs only under --seed-preset dev5_plus_fresh5"):
            rar.build_command(fac, rar.RunConfig(seed_preset=preset))
        sel = rar.select_steps(rar.default_steps(), with_controls=True, seed_preset=preset)
        assert "p1x_factorial_ufr" not in {s.id for s in sel}
    # Its runner refuses without a usable pilot made by hand, so a campaign that does not name it goes on without it.
    named = rar.select_steps(rar.default_steps(), only=["p1x_factorial_ufr"], seed_preset="dev5_plus_fresh5")
    assert [s.id for s in named] == ["p1x_factorial_ufr"]
    # Named in --only under another preset: the campaign is refused with the reason.
    code = rar.run(["--dry-run", "--device", "cpu", "--state-file", str(tmp_path / "s.json"), "--only", "p1x_factorial_ufr"])
    assert code == rar.EXIT_REFUSED
    assert "runs only under --seed-preset dev5_plus_fresh5" in capsys.readouterr().err


def test_phase5_multiseed_aggregate_pools_seeds_and_compares_with_the_reference() -> None:
    spec = importlib.util.spec_from_file_location("_p5_script", REPO_ROOT / "scripts" / "run_phase5_experiments.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def summary(seed: int, shift: float) -> dict[str, Any]:
        return {"budget": {"seed": seed}, "runs": [
            {"regime": "rff_dinov2_jit2", "label": "ref", "seed": seed, "run_dir": "x", "dinov2_effective_rank": 10.0 + seed * 1e-3,
             "archive_clip_effective_rank": None},
            {"regime": "rff_dinov2_jit0", "label": "j0", "seed": seed, "run_dir": "x", "dinov2_effective_rank": 10.0 + shift + seed * 1e-3,
             "archive_clip_effective_rank": None},
        ]}

    out = mod.aggregate_phase5_seeds([summary(s, -1.0) for s in (1, 2, 3, 4, 5)])
    assert out["seeds"] == [1, 2, 3, 4, 5]
    assert out["regimes"]["rff_dinov2_jit0"]["dinov2_effective_rank"]["n"] == 5
    c = out["paired_comparisons"]["rff_dinov2_jit0_vs_rff_dinov2_jit2"]["dinov2_effective_rank"]
    assert c["mean_diff"] == pytest.approx(-1.0) and c["p_two_sided"] == pytest.approx(0.0625) and c["a_wins"] == 0
    assert "archive_clip_effective_rank" not in out["regimes"]["rff_dinov2_jit0"]  # None never enters


def test_ten_seed_script_options_point_at_the_ten_seed_tree() -> None:
    def load(name: str) -> Any:
        spec = importlib.util.spec_from_file_location(f"_ten_{name}", REPO_ROOT / "scripts" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    kumar = load("run_kumar_alignment")
    assert kumar.hero_checkpoint_location(137)[0] == REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed137"
    p = kumar.build_parser().parse_args(["--seed-preset", "dev5_plus_fresh5", "--output-dir", "outputs/paper1/kumar_alignment_10seed",
                                         "--ufr-runs-dir", "outputs/paper1/ufr_forgetting_10seed/runs"])
    assert p.output_dir == "outputs/paper1/kumar_alignment_10seed"
    kumar._use_ufr_runs_dir(p.ufr_runs_dir)
    ten = REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting_10seed" / "runs"
    assert kumar.hero_checkpoint_location(137)[0] == ten / "full_rff_blr_hsv_seed137"
    assert kumar.hero_checkpoint_location(2027)[0] == ten / "full_rff_blr_hsv_seed2027"
    assert kumar.hero_checkpoint_location(42)[0] == REPO_ROOT / "outputs" / "paper1" / "hero_run"
    ufr = load("run_ufr_forgetting")
    assert ufr.build_parser().parse_args([]).output_dir == "outputs/paper1/ufr_forgetting"


def test_dependencies_completed_in_another_campaign_are_accepted(tmp_path: Path) -> None:
    ok = (sys.executable, "-c", "print(1)")
    steps = [rar.Step("a_first", "p1", "first", raw_command=ok, estimate_h=0.1),
             rar.Step("b_second", "p1", "second", raw_command=ok, needs=("a_first",), estimate_h=0.1)]
    # Without the other campaign the dependency is missing.
    assert _run(tmp_path, ["--only", "b_second"], steps=steps) == rar.EXIT_REFUSED
    other = tmp_path / "main" / "state.json"
    other.parent.mkdir(parents=True)
    other.write_text(json.dumps({"git_commit": "b" * 40, "steps": {"a_first": {"status": "failed"}}}), encoding="utf-8")
    assert _run(tmp_path, ["--only", "b_second", "--deps-from-state", str(other)], steps=steps) == rar.EXIT_REFUSED
    other.write_text(json.dumps({"git_commit": "b" * 40, "steps": {"a_first": {"status": "completed"}}}), encoding="utf-8")
    assert _run(tmp_path, ["--only", "b_second", "--deps-from-state", str(other), "--allow-external-mismatch"], steps=steps) == 0
    st = _state(tmp_path)
    assert st["steps"]["b_second"]["status"] == "completed" and "a_first" not in st["steps"]
    ext = st["external_dependencies"][-1]
    assert ext["steps"] == ["a_first"] and ext["git_commit"] == "b" * 40


def test_dependencies_from_other_conditions_need_a_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Commit, device and processor of the steps taken from another campaign are compared with this session."""
    ok = (sys.executable, "-c", "print(1)")
    steps = [rar.Step("a_first", "p1", "first", raw_command=ok, estimate_h=0.1),
             rar.Step("b_second", "p1", "second", raw_command=ok, needs=("a_first",), estimate_h=0.1)]
    other = tmp_path / "main" / "state.json"
    other.parent.mkdir(parents=True)
    here = {"git_commit": "a" * 40, "settings": {"device": "cpu"}, "processors": rar.runtime_lock(fake_runtime("cpu")),
            "steps": {"a_first": {"status": "completed", "git_commit": "a" * 40}}}

    def _start(change: dict[str, Any], *flags: str) -> int:
        other.write_text(json.dumps({**here, **change}), encoding="utf-8")
        return _run(tmp_path, ["--only", "b_second", "--deps-from-state", str(other), *flags], steps=steps)

    for change, text in (({"steps": {"a_first": {"status": "completed", "git_commit": "c" * 40}}}, "a_first ran at commit cccccccccc"),
                         ({"settings": {"device": "cuda"}}, "device cuda, not cpu"),
                         ({"processors": {**here["processors"], "torch": "9.9"}}, "9.9")):
        assert _start(change) == rar.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "WARNING" in err and text in err and "--allow-external-mismatch" in err
        assert not (tmp_path / "campaign" / "state.json").exists()
    assert _start({"settings": {"device": "cuda"}}, "--allow-external-mismatch") == 0
    (override,) = _state(tmp_path)["overrides"]
    assert override["flag"] == "--allow-external-mismatch" and override["detail"]["differences"] == ["device cuda, not cpu"]
    (tmp_path / "campaign" / "state.json").unlink()
    assert _start({}) == 0 and _state(tmp_path)["overrides"] == []


def test_a_refused_session_mirrors_nothing(tmp_path: Path) -> None:
    ok = (sys.executable, "-c", "print(1)")
    steps = [rar.Step("a_first", "p1", "first", raw_command=ok, estimate_h=0.1),
             rar.Step("b_second", "p1", "second", raw_command=ok, needs=("a_first",), estimate_h=0.1)]
    root = tmp_path / "mirror"
    (root / "outputs").mkdir(parents=True)
    (root / "outputs" / "remote.txt").write_text("r", encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "local.txt").write_text("l", encoding="utf-8")
    argv = ["--output-root", str(root), "--only"]
    assert _run(tmp_path, [*argv, "b_second"], steps=steps) == rar.EXIT_REFUSED
    assert (tmp_path / "outputs" / "remote.txt").exists() and not (root / "outputs" / "local.txt").exists()
    assert _run(tmp_path, [*argv, "a_first"], steps=steps) == 0
    assert (root / "outputs" / "local.txt").exists() and (root / "outputs" / "remote.txt").exists()


def test_the_registered_control_commands_are_unchanged() -> None:
    steps = {s.id: s for s in rar.default_steps()}
    for sid, tail in (("p1c_selector_ablated_ufr", ["scripts/run_selector_ablated_ufr.py"]),
                      ("p1c_exaptation_budget_matched", ["scripts/run_exaptation_bursts.py", "--budget-matched-controls", "--no-resume"])):
        assert rar.build_command(steps[sid], rar.RunConfig())[1:-2] == tail


@pytest.mark.parametrize("stage", ["posteval", "kumar", "report", "all"])
def test_comparisons_with_replaced_results_stop_before_writing(stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location("_wave_c_p1", REPO_ROOT / "scripts" / "run_wave_c_p1_reverify.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "USE_TF"):
        monkeypatch.setenv(name, os.environ.get(name, "1"))  # the module sets these on import
    monkeypatch.setattr(sys, "argv", ["run_wave_c_p1_reverify.py", stage, "--num-threads", "1"])
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "out")
    with pytest.raises(SystemExit, match="replaced by later runs"):
        mod.main()
    assert not (tmp_path / "out").exists()


def test_the_commands_of_the_corrected_reruns_name_existing_files_and_options() -> None:
    """The manifest lists the runs that the orchestrator does not start; their scripts, configs and flags must exist."""
    text = (REPO_ROOT / "docs" / "rerun-manifest_2026-12-09.md").read_text(encoding="utf-8")
    section = text[text.index("## Corrected reruns (2026-12-23)"):text.index("## How to run it")]
    commands = [ln.split() for ln in section.splitlines() if ln.startswith("python ")]
    assert len(commands) == 26
    configs = set()
    for cmd in commands:
        script = next(a for a in cmd if a.endswith(".py"))
        source = _command_line_source(script)
        for flag in (a for a in cmd if a.startswith("--") and a != "--config"):
            assert f'"{flag}"' in source, (script, flag)
        if "--config" in cmd:
            configs.add(cmd[cmd.index("--config") + 1])
            assert (REPO_ROOT / cmd[cmd.index("--config") + 1]).is_file(), cmd
    index = (REPO_ROOT / "outputs" / "INDEX.md").read_text(encoding="utf-8")
    for name in configs:
        cfg = yaml.safe_load((REPO_ROOT / name).read_text(encoding="utf-8"))
        folder = cfg.get("output_dir") or next(v for k, v in cfg["experiment"].items() if k in ("output_dir", "output_root", "suite_b_output_dir"))
        assert f"{Path(folder).name}`" in index and Path(folder).name in section, name

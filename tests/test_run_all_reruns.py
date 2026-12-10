"""Tests of the stage 3 run-everything orchestrator (``scripts/run_all_reruns.py``) and the device helper.

No experiment runs here: step commands are ``python -c`` one-liners injected through ``steps=``, and
the git, runtime and determinism probes are fakes.
"""

from __future__ import annotations

import importlib.util
import json
import os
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
    p1 = [c for c in cmds if " scripts/run_" in c or "render_gallery" in c]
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
    assert "a_first" not in _state(tmp_path)["steps"]
    # A tracked file is not a cache; the step runs, and the provenance check reports the file it did not write.
    assert _run(tmp_path, [], steps=steps, git=FakeGit(tracked={"outputs/x/cache.pt"})) == rar.EXIT_PROVENANCE
    summary = (tmp_path / "campaign" / "rerun_summary.md").read_text(encoding="utf-8")
    assert "files older than the step" in summary and "outputs/x/cache.pt" in summary


# ---------------------------------------------------------------------------
# Parallel scheduling (--jobs, --thread-budget)
# ---------------------------------------------------------------------------


def _timed(tmp_path: Path, name: str, *, needs: tuple[str, ...] = (), outputs: tuple[str, ...] = (),
           sleep: float = 0.2, exit_code: int = 0, threads_pin: int | None = None) -> Any:
    """A fake step that sleeps and records its own start and end time in ``ev/<name>.txt``."""
    (tmp_path / "ev").mkdir(exist_ok=True)
    code = ("import sys, time; from pathlib import Path; t0 = time.time(); "
            f"time.sleep({sleep}); Path(sys.argv[1]).write_text(f'{{t0}} {{time.time()}}'); sys.exit({exit_code})")
    return rar.Step(name, "p1", name, raw_command=(sys.executable, "-c", code, str(tmp_path / "ev" / f"{name}.txt")),
                    needs=needs, outputs=outputs, estimate_h=0.01, threads_pin=threads_pin)


def _intervals(tmp_path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    for f in (tmp_path / "ev").glob("*.txt"):
        a, b = f.read_text(encoding="utf-8").split()
        out[f.stem] = (float(a), float(b))
    return out


def _max_concurrency(iv: dict[str, tuple[float, float]], names: set[str] | None = None) -> int:
    pts = sorted([(a, 1) for k, (a, _) in iv.items() if names is None or k in names]
                 + [(b, -1) for k, (_, b) in iv.items() if names is None or k in names], key=lambda p: (p[0], p[1]))
    cur = best = 0
    for _, d in pts:
        cur += d
        best = max(best, cur)
    return best


def _overlaps(iv: dict[str, tuple[float, float]], x: str, y: str) -> bool:
    return iv[x][0] < iv[y][1] and iv[y][0] < iv[x][1]


def test_parallel_runs_steps_in_dependency_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = [
        _timed(tmp_path, "a"), _timed(tmp_path, "b"), _timed(tmp_path, "c"),
        _timed(tmp_path, "d", needs=("a", "b")), _timed(tmp_path, "e", needs=("d",)), _timed(tmp_path, "f", needs=("c",)),
    ]
    assert _run(tmp_path, ["--jobs", "3"], steps=steps) == 0
    st = _state(tmp_path)
    assert all(st["steps"][s.id]["status"] == "completed" for s in steps)
    iv = _intervals(tmp_path)
    for s in steps:
        for d in s.needs:
            assert iv[d][1] <= iv[s.id][0], (d, s.id)
    assert 2 <= _max_concurrency(iv) <= 3
    out = capsys.readouterr().out
    assert "[start] a" in out and "running [" in out and "[done] e" in out
    assert st["sessions"][-1]["jobs"] == 3


def test_thread_budget_limits_concurrency_and_threads_are_recorded(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, n, threads_pin=6) for n in ("a", "b", "c", "d")]
    assert _run(tmp_path, ["--jobs", "4", "--thread-budget", "12"], steps=steps) == 0
    st = _state(tmp_path)
    assert all(st["steps"][n]["threads"] == 6 and st["steps"][n]["threads_source"] == "script pin" for n in "abcd")
    assert _max_concurrency(_intervals(tmp_path)) == 2


def test_step_over_the_thread_budget_is_refused_in_parallel_mode(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, "big", threads_pin=20), _timed(tmp_path, "small")]
    assert _run(tmp_path, ["--jobs", "2"], steps=steps) == rar.EXIT_REFUSED
    assert _state(tmp_path)["steps"] == {}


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


def test_overlapping_outputs_are_never_co_scheduled(tmp_path: Path) -> None:
    assert rar.outputs_overlap(["outputs/x"], ["outputs/x/sub"]) and rar.outputs_overlap(["outputs/x/"], ["outputs/x"])
    assert not rar.outputs_overlap(["outputs/x"], ["outputs/xy"])
    steps = [_timed(tmp_path, "x", outputs=("outputs/x",), sleep=0.4),
             _timed(tmp_path, "y", outputs=("outputs/x/sub",), sleep=0.4),
             _timed(tmp_path, "z", outputs=("outputs/z",), sleep=0.4)]
    assert _run(tmp_path, ["--jobs", "3"], steps=steps) == 0
    iv = _intervals(tmp_path)
    assert not _overlaps(iv, "x", "y")
    assert _overlaps(iv, "x", "z")


def test_parallel_failure_blocks_only_its_dependents(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, "a", exit_code=3, sleep=0.0), _timed(tmp_path, "b", needs=("a",)),
             _timed(tmp_path, "c", sleep=0.3), _timed(tmp_path, "d", needs=("c",))]
    assert _run(tmp_path, ["--jobs", "2", "--keep-going"], steps=steps) == rar.EXIT_STEP_FAILED
    st = _state(tmp_path)["steps"]
    assert st["a"]["status"] == "failed" and st["a"]["exit_code"] == 3
    assert "b" not in st
    assert st["c"]["status"] == "completed" and st["d"]["status"] == "completed"


def test_parallel_failure_without_keep_going_lets_running_steps_finish_and_starts_nothing(tmp_path: Path) -> None:
    steps = [_timed(tmp_path, "a", exit_code=3, sleep=0.0), _timed(tmp_path, "c", sleep=0.6), _timed(tmp_path, "d")]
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

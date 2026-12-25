"""Suites A and B: reuse of stored files, arms kept from another run, retained lift, and what the reports say about a run."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("USE_TF", "0")  # before transformers is imported

import matplotlib.pyplot as plt
import pytest
import torch
import yaml
from test_p3_matched_curve_and_scoring import CELL, D_MODEL, G2, G3, _load_script, _tiny, _Tokenizer
from test_p3_suite_b_corrected_protocol import _main, _stub_main

from llm_efe_picbreeder.grafting import SKILL_NAMES, StaticSteeringBaseline
from llm_efe_picbreeder.grafting import p3_suite_a_protocol as A
from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P
from llm_efe_picbreeder.grafting.stage2_controls import interpolate_at_lift
from llm_efe_picbreeder.grafting.tail_runner import EXACT_MODEL_NOTE

CONFIGS = Path(P.__file__).resolve().parents[3] / "configs"


# ---------------------------------------------------------------------------
# Which stored files a start reuses, and which it does not replace
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["gemma2", "gemma3", "suite_a"])
def test_a_commit_can_be_ignored_but_a_setting_cannot(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if kind == "gemma2":
        mod = _load_script(G2)

        def fingerprint(commit: str, steps: int) -> dict[str, Any]:
            monkeypatch.setattr(mod, "_git_commit_info", lambda: {"commit": commit, "dirty": commit == "b"})
            return mod.compute_run_fingerprint("b2", 42, SimpleNamespace(b2_steps=steps), None)
    else:
        mod = _load_script(G3) if kind == "gemma3" else A

        def fingerprint(commit: str, steps: int) -> dict[str, Any]:
            return mod.compute_run_fingerprint({"steps": steps, "grid": (1, 2)}, commit)

    stored = json.loads(json.dumps(fingerprint("a", 50)))
    same, other_commit, other_steps = fingerprint("a", 50), fingerprint("b", 50), fingerprint("b", 40)
    assert mod.fingerprint_matches(stored, same)[0] and not mod.fingerprint_matches(stored, other_commit)[0]
    assert mod.fingerprint_matches(stored, other_commit, ignore_code=True) == (True, "same settings, code of commit a")
    assert not mod.fingerprint_matches(stored, other_steps, ignore_code=True)[0]
    assert not mod.fingerprint_matches(None, same, ignore_code=True)[0]


@pytest.mark.parametrize("name", [G2, G3])
def test_seed_files_of_another_commit_are_reused_only_on_request(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod, calls = _stub_main(name, monkeypatch, tmp_path)
    cfg = tmp_path / "run.yaml"
    cfg.write_text("experiment: {seeds: [42], suite_b_output_dir: run}\n", encoding="utf-8")
    _main(mod, monkeypatch, "--config", str(cfg))
    stored = (tmp_path / "run" / "runs" / "seed_42.json").read_bytes()
    n_models = len(calls["models"])

    later = {"commit": "d", "dirty": False} if name == G2 else "d"
    monkeypatch.setattr(mod, "_git_commit_info" if name == G2 else "_git_commit_full", lambda: later)
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg), "--resume"])
    with pytest.raises(SystemExit, match="would be replaced"):
        mod.main()
    _main(mod, monkeypatch, "--config", str(cfg), "--resume", "--resume-allow-commit-mismatch")
    assert len(calls["models"]) == n_models and (tmp_path / "run" / "runs" / "seed_42.json").read_bytes() == stored


@pytest.mark.parametrize("name", [G2, G3])
def test_a_suite_b1_file_names_the_code_that_ran_when_the_seed_started(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod, _ = _stub_main(name, monkeypatch, tmp_path)
    git, b1 = ("_git_commit_info", "run_suite_b1_for_seed") if name == G2 else ("_git_commit_full", "run_suite_b1_seed")
    commit = {"now": "c"}
    monkeypatch.setattr(mod, git, lambda: {"commit": commit["now"], "dirty": False} if name == G2 else commit["now"])
    run = getattr(mod, b1)

    def seed_during_which_the_checkout_moves_on(*a: Any, **k: Any) -> Any:
        commit["now"] = "d"
        return run(*a, **k)

    monkeypatch.setattr(mod, b1, seed_during_which_the_checkout_moves_on)
    cfg = tmp_path / "run.yaml"
    cfg.write_text("experiment: {seeds: [42], suite_b_output_dir: run}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg), "--stage", "b1"])
    monkeypatch.setattr(mod.torch, "set_num_threads", lambda n: None)
    mod.main()
    payload = json.loads((tmp_path / "run" / "runs" / "b1_seed_42.json").read_text(encoding="utf-8"))
    commit_of = payload["run_fingerprint"]["components"]["git"]["commit"] if name == G2 else payload["fingerprint"]["git_commit"]
    assert commit_of == "c"


def test_the_commit_of_a_run_is_that_of_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    from efe_picbreeder import provenance

    at_start = {"git_commit": "0123456789", "git_dirty": True, "code_diff_sha256": "x"}
    for mod in (_load_script(G2), _load_script(G3), A):
        monkeypatch.setitem(provenance._STATE_AT_START, Path(mod.REPO_ROOT).resolve(), at_start)
    assert _load_script(G2)._git_commit_info() == {"commit": "0123456789", "dirty": True}
    assert _load_script(G3)._git_commit_full() == A._git_commit_short() == "0123456789"


def test_suite_a_does_not_replace_stored_seeds_or_checkpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ds = A.build_suite_a_dataset(seed=42, use_wikitext=False)
    bank = SimpleNamespace(num_atoms=8, mutual_coherence=0.1, rho_cal=0.03)
    probes = {"names": [], "directions": torch.zeros(1), "null_means": torch.zeros(1), "null_stds": torch.ones(1), "kappa": 1.0, "b0": 0.0}
    art = {"atom_bank": None, "whitening_hook_state_dict": None, "whitening_deeper_state_dict": None, "deeper_probes": probes, "deeper_layer": 22, "hook_layer": 17, "hook_site": "resid_post"}
    monkeypatch.setattr(A, "load_phase0_artifact", lambda spec: art)
    monkeypatch.setattr(A, "CuratedAtomBank", SimpleNamespace(from_state_dict=lambda d: bank))
    monkeypatch.setattr(A, "FrozenWhiteningProjection", SimpleNamespace(from_state_dict=lambda d: None))
    monkeypatch.setattr(A, "DiffMeanProbeBank", lambda **k: None)
    monkeypatch.setattr(A, "build_suite_a_dataset", lambda **k: ds)
    monkeypatch.setattr(A.torch, "set_num_threads", lambda n: None)

    class ModelLoaded(Exception):
        pass

    def load(*a: Any, **k: Any) -> None:
        raise ModelLoaded

    monkeypatch.setattr(A, "CachedTailRunner", SimpleNamespace(from_pretrained=load))
    argv = ["--seeds", "42", "--output-dir", str(tmp_path)]
    ckpt = tmp_path / "checkpoints" / "seed_42.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"stored")
    for extra in ([], ["--resume"]):
        with pytest.raises(SystemExit, match="(?s)would be replaced.*seed_42.pt"):
            A.run_suite_a(A.GEMMA3_1B_SPEC, [*argv, *extra])
    with pytest.raises(ModelLoaded):
        A.run_suite_a(A.GEMMA3_1B_SPEC, [*argv, "--overwrite-stored"])
    assert ckpt.read_bytes() == b"stored"


def test_ten_seed_configs_write_and_read_their_own_folders(monkeypatch: pytest.MonkeyPatch) -> None:
    for spec, script in ((A.GEMMA2_2B_SPEC, G2), (A.GEMMA3_1B_SPEC, G3)):
        five, ten = CONFIGS / f"p3_{spec.key}_full.yaml", CONFIGS / f"p3_{spec.key}_full_10seed.yaml"
        a5, a10 = (A.parse_suite_a_args(spec, ["--config", str(c)]) for c in (five, ten))
        assert a5.output_dir is None and Path(a10.output_dir).name == f"p3_suite_a_{spec.key}_10seed"
        assert a5.protocol.fingerprint_dict() == a10.protocol.fingerprint_dict()
        b = []
        for c in (five, ten):
            monkeypatch.setattr(sys, "argv", ["prog", "--config", str(c)])
            b.append(_load_script(script).parse_args())
        assert b[0].output_dir is None and b[0].suite_a_checkpoints_dir is None
        assert Path(b[1].output_dir).name == f"p3_suite_b_{spec.key}_10seed"
        assert Path(b[1].suite_a_checkpoints_dir) == A.REPO_ROOT / a10.output_dir / "checkpoints"


def test_registered_configs_name_the_registered_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Gemma-2 config has named the float32 evaluation of Suite B1 since that rerun."""
    for script, model, eval_dtype in ((G2, "gemma2_2b", "float32"), (G3, "gemma3_1b", "bfloat16")):
        monkeypatch.setattr(sys, "argv", ["prog", "--config", str(CONFIGS / f"p3_{model}_full.yaml")])
        args = _load_script(script).parse_args()
        assert {k: getattr(args, k) for k in P.REGISTERED_SETTINGS} == {**P.REGISTERED_SETTINGS, "b1_eval_dtype": eval_dtype}
        assert P.settings_line(args.protocol_b).startswith("- Settings: " + ("mixed" if script == G2 else "registered"))


@pytest.mark.parametrize(("script", "cfg"), [
    (G2, "p3_gemma2_2b_suite_b_v6.yaml"), (G3, "p3_gemma3_1b_suite_b_v5.yaml"), (G2, "p3_gemma2_2b_full_10seed.yaml"), (G3, "p3_gemma3_1b_full_10seed.yaml"),
])
def test_reruns_and_ten_seed_runs_use_the_corrected_settings(script: str, cfg: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the curves of Suite B1 the score of P3-H4 has nothing to match."""
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(CONFIGS / cfg)])
    args = _load_script(script).parse_args()
    assert args.b1_curve_every == 1 and P.settings_line(args.protocol_b).startswith("- Settings: corrected.")
    named = yaml.safe_load((CONFIGS / cfg).read_text(encoding="utf-8"))
    assert {"eval_dtype", "curve_every", "random_sparse_match"} <= set(named["suite_b1"]) and "t0_lora_selection" in named["suite_b2"]


# ---------------------------------------------------------------------------
# A report describes the run that made the seed files, not the config of the call that writes it
# ---------------------------------------------------------------------------


def test_settings_come_from_the_seed_files_of_either_script() -> None:
    corrected = {**P.CORRECTED_SETTINGS, "exact_model": False}
    flat = {"sha256": "x", "components": {"hyperparams": dict(P.CORRECTED_SETTINGS)}}
    nested = {"sha256": "x", "hyperparams": {"protocol_b": dict(P.CORRECTED_SETTINGS), "exact_model": True}}
    old = {"sha256": "x", "components": {"script_version": "v3", "hyperparams": {"b1_steps": 60}}}  # written before the settings existed
    assert P.settings_of_seed_files([flat] * 2, [flat] * 2) == corrected
    assert P.settings_of_seed_files([nested], [nested]) == {**corrected, "exact_model": True}
    assert P.settings_of_seed_files([old], [old]) == {**P.REGISTERED_SETTINGS, "exact_model": False}
    parts = P.settings_of_seed_files([flat], [old])  # Suite B1 run again, Suite B2 as stored
    assert parts == {**corrected, "t0_lora_selection": "fixed_budget"} and "mixed" in P.settings_line(parts)
    differ = P.settings_of_seed_files([flat, old], [flat, flat])
    assert differ["b1_curve_every"] == "differs between seeds: 1, 0" and differ["t0_lora_selection"] == "val"
    assert P.settings_line(P.settings_of_seed_files([None], [None])).startswith("- Settings: not recorded.")

    report = lambda s: "\n".join(P.protocol_report_lines({"verdict": "GO"}, {"verdict": "GO"}, None, s))  # noqa: E731
    assert EXACT_MODEL_NOTE in report(P.settings_of_seed_files([nested], [nested])) and "exact_model" not in report(corrected)
    assert "`experiment.exact_model`: differs between seeds: False, True." in report(P.settings_of_seed_files([flat], [nested]))


@pytest.mark.parametrize("name", [G2, G3])
def test_a_summary_made_with_another_config_names_the_settings_of_the_run(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod, _ = _stub_main(name, monkeypatch, tmp_path)
    ran, other = tmp_path / "ran.yaml", tmp_path / "other.yaml"
    text = "experiment: {seeds: [42], suite_b_output_dir: run%s}\n"
    ran.write_text(text % "", encoding="utf-8")
    other.write_text(
        text % ", suite_a_checkpoints_dir: ckpts, exact_model: true"
        + "suite_b1: {eval_dtype: bfloat16, curve_every: 0, random_sparse_match: edges}\nsuite_b2: {t0_lora_selection: fixed_budget}\n", encoding="utf-8",
    )
    _main(mod, monkeypatch, "--config", str(ran))
    path = tmp_path / "run" / "runs" / "seed_42.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["suite_b2"]["arms"]["conditional_cast"]["measurement_status"] = {"cast_gain": 0.13, "graft_gain": 0.065}
    path.write_text(json.dumps(payload), encoding="utf-8")

    seen: list[dict[str, Any]] = []
    verdict = {"status": "GO", "verdict": "GO"}
    hyps = {"P3-H4": verdict, "P3-H5": {**verdict, "ufr_efe_graft_adam": verdict, "ufr_efe_graft_sgd": verdict}}
    monkeypatch.setattr(mod, "constant_answer_floor", lambda *a: {"test": {}})
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(mod, "write_summary_csv", lambda *a, **k: None)
    if name == G2:
        monkeypatch.setattr(mod, "run_b2_t6_cross_family_audit", lambda *a, **k: ({"wall_time_s": 0.0}, {}))
        monkeypatch.setattr(mod, "aggregate_5seed_suite_b", lambda *a, **k: {"verdicts": hyps})
        monkeypatch.setattr(mod, "read_run_constants", lambda seeds: {})
        monkeypatch.setattr(mod, "generate_suite_b_figure", lambda *a, **k: None)
        monkeypatch.setattr(mod, "check_zero_leaks", lambda files: {"scanned_files": 0, "leak_count": 0, "passed": True})
        monkeypatch.setattr(mod, "write_markdown_report", lambda *a: seen.append(a[-1]))
    else:
        art = torch.load(mod.PHASE0_ARTIFACT_PATH, weights_only=False)
        torch.save({**art, "sae_repo_id": "s"}, mod.PHASE0_ARTIFACT_PATH)
        bank = SimpleNamespace(rho_cal=0.02, num_atoms=2, mutual_coherence=0.1, to_summary_dict=dict)
        monkeypatch.setattr(mod, "CuratedAtomBank", SimpleNamespace(from_state_dict=lambda d: bank))
        monkeypatch.setattr(mod, "run_cross_family_generation_audit", lambda *a, **k: {"audit_wall_time_s": 0.0})
        monkeypatch.setattr(mod, "aggregate_and_score_hypotheses", lambda *a, **k: ({}, {}, hyps))
        monkeypatch.setattr(mod, "make_suite_b_figure", lambda *a, **k: None)
        monkeypatch.setattr(mod, "audit_zero_leaks", lambda files: {"zero_leak_pass": True, "files_scanned": 0})
        monkeypatch.setattr(mod, "write_markdown_report", lambda summary, *a: seen.append(summary))
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(other), "--stage", "aggregate"])
    mod.main()
    assert seen[0]["settings_of_seed_files"] == {**P.CORRECTED_SETTINGS, "exact_model": False} and seen[0]["exact_model"] is False
    assert seen[0]["suite_a_checkpoints_dir"] == "ckpts"
    if name == G2:
        assert seen[0]["cast_gain_from_checkpoint"] is True


class _Numbers(float):
    """A nested summary for a report: an entry that is not given reads as the number 1 and as a further summary."""

    def __new__(cls, given: dict[Any, Any] | None = None) -> _Numbers:
        self = super().__new__(cls, 1.0)
        self.given = {k: _Numbers(v) if isinstance(v, dict) else v for k, v in (given or {}).items()}
        for method in ("get", "items", "keys", "values"):
            setattr(self, method, getattr(self.given, method))
        return self

    def __getitem__(self, key: Any) -> Any:
        return self.given[key] if key in self.given else _Numbers()

    def __contains__(self, key: Any) -> bool:
        return key in self.given

    def __iter__(self) -> Any:
        return iter(self.given)


@pytest.mark.parametrize("exact", [False, True])
def test_suite_a_report_names_the_loader_and_when_the_chord_overstates(exact: bool, tmp_path: Path) -> None:
    texts = {a: {"on_completions": ["x", "x"], "off_completions": ["y"]} for a in A.GEN_AUDIT_ARMS}
    summary = _Numbers({"seeds": [42], "protocol": {"exact_model": exact}})
    A.write_markdown_report(summary, {42: {"on_skills": ["s", "s"], "on_prompts": ["p", "p"], "off_prompts": ["o"], "samples": texts}}, tmp_path / "report.md")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert (EXACT_MODEL_NOTE in text) is exact
    assert "overstates the static KL where the KL grows faster than the lift" in text
    plateau = [{"lift": m, "collateral_kl": 1e-3 * m**0.1} for m in (1.0, 2.0)]  # rounding: the KL hardly grows with the lift
    chord, power = (A.matched_lift_kl_with_status(plateau, 1.5, power_law=p)[0] for p in (False, True))
    assert chord < power


@pytest.mark.parametrize("graft_kl", [3.0e-4, 8.0e-4])  # the rounding level is 4.0e-4 on Gemma-2 and 6.3e-4 on Gemma-3
@pytest.mark.parametrize("name", [G2, G3])
def test_no_kl_ratio_is_given_for_a_graft_below_the_rounding_level(name: str, graft_kl: float, tmp_path: Path) -> None:
    mod, out = _load_script(name), tmp_path / "report.md"
    if name == G2:
        arms = {"ufr_efe_graft_adam": {"final_wikitext_kl": {"mean": graft_kl}}, **{a: {"final_wikitext_kl": {"mean": 8.0e-3}} for a in ("loreft_r4", "continual_lora_qv", "continual_olora_qv")}}
        meta = _Numbers({"suite_a_checkpoints_dir": "folder/of/this/run"})
        mod.write_markdown_report(out, _Numbers({"suite_b2": {"arms": arms}}), _Numbers(), _Numbers(), _Numbers(), meta)
        ratio, withheld = "`WikiText-2` KL `10.0x to 10.0x`", "`WikiText-2` KL `not given, the graft's 3.0e-04 is below the bf16 rounding floor"
        assert "Suite A checkpoints (`folder/of/this/run/seed_<S>.pt`)" in out.read_text(encoding="utf-8")
    else:
        pair = {"a_mean": graft_kl, "b_mean": 8.0e-3, "raw_float_ratio": 10.0}
        summary = _Numbers({"seeds": [42], "hypotheses": {"P3-H5": {"ufr_efe_graft_adam": {"paired": {"wiki_kl_vs_loreft_r4": pair}}}}})
        texts = {a: {"on_completions": ["x"], "off_completions": ["y"]} for a in ("base", *mod.B2_ALL_ARMS)}
        mod.write_markdown_report(summary, {42: {"on_task_ids": ["t"], "on_prompts": ["p"], "off_prompts": ["o"], "samples": texts}}, out)
        ratio, withheld = "| `0.00800 ± 1.00000` | `10.00×` |", "| `0.00800 ± 1.00000` | below bf16 rounding |"
    text = out.read_text(encoding="utf-8")
    assert ((ratio in text), (withheld in text)) == ((True, False) if graft_kl > 6.3e-4 else (False, True))


@pytest.mark.parametrize("name", [G2, G3])
@pytest.mark.parametrize("of_suite_a", [False, True])
def test_suite_b_does_not_start_from_checkpoints_of_the_other_loader(name: str, of_suite_a: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod, calls = _stub_main(name, monkeypatch, tmp_path)
    protocol = {"exact_model": True} if of_suite_a else {}
    torch.save({"suite_a_ckpt_version": 3, "fingerprint": {"sha256": "a", "hyperparams": {"protocol": protocol}}}, tmp_path / "seed_42.pt")
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"experiment: {{seeds: [42], suite_b_output_dir: run, exact_model: {str(not of_suite_a).lower()}}}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg)])
    with pytest.raises(ValueError, match="seed_42.pt were made with experiment.exact_model"):
        mod.main()
    assert calls["models"] == []
    cfg.write_text(f"experiment: {{seeds: [42], suite_b_output_dir: run, exact_model: {str(of_suite_a).lower()}}}\n", encoding="utf-8")
    _main(mod, monkeypatch, "--config", str(cfg))
    assert calls["models"]


def test_suite_b2_figure_reads_the_named_run_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _load_script("replot_merged_figures")
    arm = {"kl_matrix": [[1e-3] * (i + 1) for i in range(7)], "steps": [{"wiki_kl": 1e-3}] * 7}
    for folder, version in (("p3_suite_b_gemma3_1b", "v3"), ("other", "v6")):  # no registered folder for Gemma-2
        (tmp_path / folder / "runs").mkdir(parents=True)
        run = {"fingerprint": {"hyperparams": {"script_version": version}}, "suite_b2": {"arms": {a: arm for a, *_ in m.SUITE_B2_ARMS}}}
        for seed in m.SEEDS:
            (tmp_path / folder / "runs" / f"seed_{seed}.json").write_text(json.dumps(run), encoding="utf-8")
    argv = ["--only", "suite-b2", "--results", str(tmp_path), "--output-dir", str(tmp_path / "figures")]
    assert m.main([*argv, "--suite-b-runs", "gemma2_2b=other"]) == 0
    text = capsys.readouterr().out
    assert "other, script version v6" in text and "p3_suite_b_gemma3_1b, script version v3" in text and (tmp_path / "figures" / "suite_b2_course.png").exists()
    for wrong, message in (("gemma2_2b", "gemma2_2b is not of the form MODEL=FOLDER"), ("gemma9=other", "unknown model gemma9")):
        with pytest.raises(SystemExit):
            m.main([*argv, "--suite-b-runs", wrong])
        assert message in capsys.readouterr().err


def test_generations_of_seed_files_that_are_replaced_are_not_reused(tmp_path: Path) -> None:
    g2 = _load_script(G2)
    for seed in (42, 137):
        (tmp_path / f"seed_{seed}.json").write_text(json.dumps({"generations": {"base": seed, "conditional_cast": seed}}), encoding="utf-8")
    assert g2.stored_generations(tmp_path, ("base", "conditional_cast"), skip_seeds=[137]) == {"base": 42, "conditional_cast": 42}
    assert g2.stored_generations(tmp_path, ("base",), skip_seeds=[42]) == {"base": 137}


def test_a_folder_outside_the_checkout_is_named_without_its_place_on_disk(tmp_path: Path) -> None:
    outside = tmp_path / "a" / "b" / "c" / "d.json"
    for mod in (_load_script(G2).to_repo_rel_posix, _load_script(G3)._repo_rel_posix, A._repo_rel_posix):
        assert mod(outside) == ".../b/c/d.json"
        assert mod(Path(A.REPO_ROOT) / "llm_efe_picbreeder" / "x.json") == "llm_efe_picbreeder/x.json"


# ---------------------------------------------------------------------------
# Arms kept from another run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", [{"use_val_early_stop": True}, {"stage2_val_stop": {"every": 5}}, {"stage2_dataset_seed_follows_run_seed": True}, {"exact_model": True}])
def test_kept_arms_need_the_same_validation_data_and_model_settings(flag: dict[str, Any], tmp_path: Path) -> None:
    path = tmp_path / "seed_42.json"

    def load(stored: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
        path.write_text(json.dumps({"fingerprint": {"hyperparams": {"steps": 1, **stored}}, "suite_b2": {"b2_dormancy_cell": CELL, "lr_grid": {}}}), encoding="utf-8")
        return P.load_kept_b2_run(path, current_fingerprint={"hyperparams": {"steps": 1, **now}}, same_keys=("steps",), dormancy_cell=CELL, lr_grid_record={})

    unset = {k: False for k in flag}
    assert load(unset, {}) and load(flag, flag)  # a flag that is off is the same as one that is not named
    for stored, now in ((flag, {}), ({}, flag)):
        with pytest.raises(ValueError, match=next(iter(flag))):
            load(stored, now)


def test_kept_generations_carry_the_unedited_texts_of_their_run_when_these_differ() -> None:
    texts = lambda t: {"on_completions": [t], "off_completions": [t], "wall_time_s": 1.0}  # noqa: E731
    stored = {"base": texts("x"), "loreft_r4": texts("y"), "static_caa": texts("z")}
    assert P.kept_generations(["loreft_r4"], stored, {**texts("x"), "wall_time_s": 9.0}) == ({"loreft_r4": texts("y")}, True)
    kept, same = P.kept_generations(["loreft_r4"], stored, texts("other"))
    assert not same and kept["loreft_r4"] == {**texts("y"), "own_base": {"on_completions": ["x"], "off_completions": ["x"]}}
    assert P.unedited_model_differences({"a": 0.5, "b": [1, 2], "old": 1}, {"a": 0.5, "b": [1, 3], "new": 2}) == ["b"]
    lines = "\n".join(P.protocol_report_lines({"verdict": "GO"}, {"verdict": "GO", "kept_arms": [{"kept": [], "rerun": [], "source": "s", "source_script_version": "v", "unedited_model_differs": ["b"], "same_unedited_texts": False}]}, None))
    assert "did not score the same" in lines and "(b)" in lines and "did not write the same texts" in lines


def test_gemma2_generation_audit_compares_a_kept_arm_with_the_unedited_texts_of_its_run(monkeypatch: pytest.MonkeyPatch) -> None:
    g2, tiny = _load_script(G2), _tiny(G2)

    class Auditor:
        def __init__(self, *_: Any, **__: Any) -> None: ...

        def fit_probes(self, *_: Any) -> None: ...

        def audit_elites(self, *_: Any) -> SimpleNamespace:
            return SimpleNamespace(mean_target_zscore=0.0, mean_auroc=0.5)

        def _encode_texts(self, t: list[str]) -> torch.Tensor:
            return torch.ones(len(t), 2)

    monkeypatch.setattr(g2, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: _Tokenizer()))
    monkeypatch.setattr(g2, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=lambda *a, **k: tiny.eval_runner.model))
    monkeypatch.setattr(g2, "CrossFamilyTransferAuditor", Auditor)
    spec = {"on_prompts": ["a b c"], "on_skills": [SKILL_NAMES[0]], "on_labels": ["l"], "off_prompts": ["d e f"]}
    old, new = ({"on_completions": ["g"], "off_completions": [t]} for t in ("old text", "new text"))
    gens = {arm: dict(new) for arm in g2.B2_GEN_AUDIT_ARMS}
    gens["loreft_r4"] = {**old, "own_base": old}
    gens["dense_mlp_1216"] = dict(old)  # the same text, compared with the unedited model of this run
    audit, _ = g2.run_b2_t6_cross_family_audit({42: gens}, spec, SimpleNamespace(calibration={s: [] for s in SKILL_NAMES}, whitening_ref_texts=[]), num_threads=2)
    exact = {a: next(v for k, v in r["gpt2"].items() if "exact" in k) for a, r in audit["per_seed"]["42"].items()}
    assert exact["loreft_r4"] == exact["continual_lora_qv"] == 1.0 and exact["dense_mlp_1216"] == 0.0


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def test_a_value_that_is_not_finite_meets_no_bar() -> None:
    assert math.isnan(P._ratio(1e-3, math.nan)) and math.isnan(P._ratio(math.nan, 1e-3)) and P._ratio(1.0, 0.5) == 2.0
    res = P._log_paired([2.0, math.nan, 2.0, 2.0], [1.0, 1.0, math.inf, 1.0])
    assert (res["n"], res["n_not_finite"]) == (2, 2) and res["mean_diff"] == pytest.approx(math.log(2.0))
    assert P._log_paired([math.nan], [1.0]) == {"n": 0, "n_not_finite": 1}


def test_power_law_reading_of_the_static_kl_lies_on_the_curve_and_below_the_chord() -> None:
    points = [{"lift": 0.5 * m, "collateral_kl": 0.01 * m * m} for m in (0.25, 0.5, 1.0, 2.0)]
    exact = 0.01 * (0.35 / 0.5) ** 2
    assert interpolate_at_lift(points, 0.35, metric="collateral_kl", power_law=True) == pytest.approx(exact)
    chord = interpolate_at_lift(points, 0.35, metric="collateral_kl")
    assert chord == pytest.approx(0.01 * (0.25 + 0.75 * 0.4)) and chord > 1.1 * exact
    assert A.matched_lift_kl_with_status(points, 0.35) == (chord, A.MATCHED_LIFT_INTERPOLATED)  # the registered reading
    through_zero = [{"lift": -0.1, "collateral_kl": 0.0}, {"lift": 0.5, "collateral_kl": 0.01}]
    assert interpolate_at_lift(through_zero, 0.2, metric="collateral_kl", power_law=True) == pytest.approx(0.005)


def test_gain_above_an_answer_that_ignores_the_prompt() -> None:
    out = P.constant_answer_summary([0.2, 0.6], 0.3, {"graft": 0.31, "loreft_r4": 0.5})
    assert out["mean"] == pytest.approx(0.4)
    assert out["gain_above_unedited"] == pytest.approx({"graft": 0.01, "loreft_r4": 0.2})
    assert out["gain_above_both_floors"] == pytest.approx({"graft": -0.09, "loreft_r4": 0.1})
    text = "\n".join(P.constant_answer_lines(out))
    assert "`0.400`" in text and "`graft` `+0.010`, `-0.090`" in text and P.constant_answer_lines(None) == []


@pytest.mark.parametrize("name", [G2, G3])
def test_report_shows_what_the_grafts_still_do_on_the_untouched_skills(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cells = json.loads(json.dumps(_tiny(name).b1(monkeypatch, tmp_path, curve_every=1)))
    names = ("untouched_lift_t0", "untouched_lift_after") if name == G2 else ("untouched_pre_lift", "untouched_post_lift")
    kept = P.b1_cell_key("compatible", "adam", "sparse_dag_ufr")
    for key, rec in cells.items():  # the graft keeps 80% of its lift, every other run 10%
        rec.update(zip(names, (0.05, 0.04 if key == kept else 0.005)))
    payload = {"dormancy_cells": {c: {"cells": cells} for c in P.B1_DORMANCY_CELL_NAMES}, "port_max_diff": 0.0}
    payload["random_sparse_distill"] = {"live_params": 9, "nominal_params": 9, "match": "trainable", "distill_r2": 0.6, "rewired_edge_frac": 0.59}
    h4 = P.score_h4_from_payloads([payload] * 5, headline_cell=None)
    ps = h4["cells"][CELL]["per_seed"]
    assert ps["untouched_lift_before_after"][kept] == [[0.05, 0.04]] * 5 and ps["both_runs_keep_lift"] == {n: [False] * 5 for n in P.H4_MATCHED_PAIRS}
    text = "\n".join(P.protocol_report_lines(h4, {"verdict": "GO"}, None))
    assert f"Adam/SGD >=3x `{h4['cells'][CELL]['matched_counts']['adam_over_sgd_ge_3']}/5`" in P.matched_counts_text(h4) and P.matched_counts_text({}) == ""
    assert "+0.0500 -> +0.0400" in text and "80%, 80%" in text and "10%, 10%" in text and "`dense_ufr_over_sparse_adam` 0/5" in text
    assert "the evolved graph does not have: `0.59`" in text and "on seed number 1, 2, 3, 4, 5 of 5" in text and "names no number for it" in text

    for rec in cells.values():  # a file without the lifts gives the same verdict and no table
        for k in names:
            rec.pop(k)
    without = P.score_h4_from_payloads([payload] * 5, headline_cell=None)
    assert without["verdict"] == h4["verdict"] and without["cells"][CELL]["kills"] == h4["cells"][CELL]["kills"]
    assert "+0.0500 -> " not in "\n".join(P.protocol_report_lines(without, {"verdict": "GO"}, None))


# ---------------------------------------------------------------------------
# Suite B2 on Gemma-2: strength of conditional steering, static steering at T0
# ---------------------------------------------------------------------------


def _gemma2_checkpoint(folder: Path) -> None:
    """Suite A checkpoint of seed 42 in the layout that the Gemma-2 script reads."""
    tiny = _tiny(G2)
    s, tensors = tiny.start, lambda m: {k: v.clone() for k, v in m.state_dict().items()}
    graph = {"genome_dict": s["genome"].to_dict()}
    cast = tiny.mod.ConditionalCASTBaseline(tiny.atoms, s["cast"]["condition_vectors"], s["cast"]["thresholds"], whitening=tiny.w_hook)
    dense = {n: {"layer_widths": m.router.layer_widths, "state_dict": tensors(m)} for n, m in zip(("dense_mlp_1216", "dense_mlp_9220"), s["dense"].values())}
    torch.save(
        {
            "suite_a_ckpt_version": 3, "gamma_tilde": 0.15, "rho_cal": 0.15, "rho_cap": 0.2, "tau_gate": 0.15, "delta_dz": 0.05,
            "ufr_efe_graft": graph, "direct_goal_neat": graph, **dense, "loreft_r1": {"state_dict": tensors(s["loreft"][1])},
            "loreft_r4": {"state_dict": tensors(s["loreft"][4])}, "static_caa": {"directions": s["caa"].directions.clone()},
            "conditional_cast": {"state_dict": tensors(cast), "gamma_tilde": 0.3, "rho": 0.2, "gate_mode": "relu_excess"},
        },
        folder / "seed_42.pt",
    )


def test_gemma2_conditional_steering_takes_the_gain_of_suite_a_on_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tiny = _tiny(G2)
    g2 = tiny.mod
    _gemma2_checkpoint(tmp_path)
    fit = g2.distill_random_sparse_to_t0_parity
    monkeypatch.setattr(g2, "distill_random_sparse_to_t0_parity", lambda *a, **k: fit(*a, **{**k, "steps": 2}))
    x = torch.randn(16, 16, generator=torch.Generator().manual_seed(2))
    banks = {}
    for flag in (False, True):
        w1 = g2.load_wave1_models(42, tmp_path, tiny.bank, tiny.w_hook, SimpleNamespace(d_model=D_MODEL), x, x, cast_gain_from_checkpoint=flag)
        banks[flag] = w1["conditional_cast"]
        packs = (tiny.pair(tiny.runner, tiny.tasks[0].train), tiny.texts(tiny.runner, tiny.off))
        longer = g2._extend_cast_with_task(banks[flag], *packs, tiny.bank, tiny.w_hook, (0,))
        assert longer.condition_vectors.shape[0] == 9 and longer.gamma_tilde == banks[flag].gamma_tilde  # a later task steers as strongly
    assert (banks[False].gamma_tilde, banks[True].gamma_tilde) == (0.15, 0.3)
    assert torch.equal(banks[False].condition_vectors, banks[True].condition_vectors)

    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(CONFIGS / "p3_gemma2_2b_full.yaml")])
    args = g2.parse_args()
    assert args.cast_gain_from_checkpoint is False and "cast_gain_from_checkpoint" not in g2.compute_run_fingerprint("b2", 42, args, None)["components"]
    args.cast_gain_from_checkpoint = True
    assert g2.compute_run_fingerprint("b2", 42, args, None)["components"]["cast_gain_from_checkpoint"] is True and g2._wave1_kwargs(args)["cast_gain_from_checkpoint"]
    assert "half of the gain" in g2._b2_scoring_note(True, {}) and "half of the gain" not in g2._b2_scoring_note(True, {}, cast_gain_from_checkpoint=True)


def test_gemma2_static_steering_can_start_from_the_mean_vector(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tiny = _tiny(G2)
    own = tiny.b2(monkeypatch, tmp_path, ("static_caa",), static_applied_vector=True)["static_caa"]
    mean = tiny.b2(monkeypatch, tmp_path, ("static_caa",), static_applied_vector=True, static_t0_mean_vector=True)["static_caa"]
    assert mean["matrices"]["lift"][0] != own["matrices"]["lift"][0] and mean["steps"][0]["wikitext_kl"] != own["steps"][0]["wikitext_kl"]
    assert mean["matrices"]["lift"][1:] == own["matrices"]["lift"][1:]  # from T1 on both apply the newest vector
    assert mean["measurement_status"]["static_t0"] == "mean_vector" and "static_t0" not in own["measurement_status"]
    caa = tiny.start["caa"]
    bank = StaticSteeringBaseline(caa.directions.mean(dim=0), rho=0.15)
    pack = tiny.pair(tiny.runner, [it for k in range(8) for it in tiny.tasks[k % 6].test])
    res = tiny.mod.eval_pair_pack_guarded(tiny.runner, pack, bank, tiny.mod.SanityGuardStats(), is_bounded_span=True)
    assert math.isfinite(res["mean_logprob_lift"])
    assert "vector of its own skill" in tiny.mod._b2_scoring_note(True, {}) and "mean of the eight" in tiny.mod._b2_scoring_note(True, {}, static_t0_mean_vector=True)


@pytest.mark.parametrize(("name", "arms"), [(G2, ("loreft_r1", "no_adapter")), (G3, ("loreft_r1", "no_adapter"))])
def test_forgetting_per_nat_is_undefined_without_a_gain(name: str, arms: tuple[str, ...], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    res = _tiny(name).b2(monkeypatch, tmp_path, arms)
    for rec in res.values():
        s = rec["summary"]
        lift = s["mean_current_lift_t1_t6"] if name == G2 else s["avg_current_lift_t1_t6"]
        assert (s["forget_kl_per_nat_lift"] is None) == (lift <= 0.0)
    assert res["no_adapter"]["summary"]["forget_kl_per_nat_lift"] is None


# ---------------------------------------------------------------------------
# Suite A generation prompts, figure of the Gemma-3 script
# ---------------------------------------------------------------------------


def test_suite_a_generation_prompt_length_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = yaml.safe_load((CONFIGS / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
    registered = A.build_protocol_config(cfg)
    cfg["suite_a"]["gen_max_prompt_length"] = 96
    longer = A.build_protocol_config(cfg)
    assert registered.gen_max_prompt_length == 64 and "gen_max_prompt_length" not in registered.fingerprint_dict() and "exact_model" not in registered.fingerprint_dict()
    assert longer.fingerprint_dict()["gen_max_prompt_length"] == 96

    tok, prompts = _Tokenizer(), ["w " * 63, "w " * 64, "w"]
    assert A.cut_generation_prompts(tok, prompts, max_prompt_length=64) == [1] and A.cut_generation_prompts(tok, prompts, max_prompt_length=96) == []
    lengths: list[int] = []
    runner = SimpleNamespace(generate_grafted=lambda p, f, **k: (lengths.append(k["max_prompt_length"]), [""] * len(p))[1])
    monkeypatch.setattr(A, "GEN_AUDIT_ARMS", ("base", "graft"))
    spec = {"on_prompts": ["a"], "off_prompts": ["b"], "on_skill_ids": [0], "on_skills": [SKILL_NAMES[0]], "on_labels": ["l"], "off_labels": ["o"]}
    A.generate_seed_audit_samples(42, runner, spec, {"graft": torch.nn.Identity()}, max_new_tokens=1, max_prompt_length=96)
    assert lengths == [96] * 4


def test_gemma3_figure_shows_every_bar_of_suite_b1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The lowest bar of the stored run, 2.3e-4 nats, lay below a fixed axis limit of 5e-4."""
    cells = {P.b1_cell_key(r, o, a): 4e-3 for r in ("compatible", "incompatible") for o in ("adam", "sgd") for a in ("sparse_dag_ufr", "random_sparse_mask", "dense_ufr_x", "dense_mlp_1216")}
    cells[P.b1_cell_key("compatible", "sgd", "dense_mlp_1216")] = 2.3e-4

    class FirstPanelDone(Exception):
        pass

    def first_limits(ax: Any, *limits: Any, **_: Any) -> None:
        if len(limits) == 2:
            raise FirstPanelDone(*limits)

    monkeypatch.setattr(plt.Axes, "set_ylim", first_limits)
    with pytest.raises(FirstPanelDone) as drawn:
        _load_script(G3).make_suite_b_figure({"cells": {k: {"untouched_forget_kl": {"mean": v, "sd_ddof1": 0.0}} for k, v in cells.items()}}, {}, {}, tmp_path / "f.png", n_seeds=1)
    plt.close("all")
    low, high = drawn.value.args
    assert low < 2.3e-4 and high > 4e-3

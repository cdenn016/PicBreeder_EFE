"""The control scripts keep finished runs, and their analyses say what was computed from which inputs."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import CPPNRenderer, InnovationTracker, create_initial_genome
from efe_picbreeder.encoder import PixelEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_paper1_small_corrections import _load  # noqa: E402

SIZE = dict(pop_size=6, num_parents=2, generations=3, render_size=16)


def _small_configs(control: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    build = control.build_cfg

    def _small(*args: Any, **kwargs: Any) -> Any:
        cfg = build(*args, **kwargs)
        cfg.observer.rff_dim, cfg.observer.preseed_trivial = 16, False
        return cfg

    monkeypatch.setattr(control, "build_cfg", _small)


@pytest.mark.parametrize("name", ["run_knn_clone_control", "run_shift_penalty_control"])
def test_a_finished_run_is_reused_or_the_script_stops(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load(name)
    control = mod if name == "run_knn_clone_control" else mod.control
    _small_configs(control, monkeypatch)
    encoder = PixelEncoder(target_size=4, normalize=True)

    def _run(resume: bool, **changed: int) -> dict[str, Any]:
        size = {**SIZE, **changed}
        if control is mod:
            return mod.run_one(mod.ALL_ARMS["knn_k1_clones_barred"], 1, encoder, encoder, tmp_path, resume=resume, **size)
        return mod.run_one(mod.ARMS["knn_k15_reference"], 1, encoder, tmp_path, resume=resume, aa_chunk_size=4, **size)

    first = _run(resume=False)
    files = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert _run(resume=True)["wall_time_s"] == first["wall_time_s"]
    for call in (dict(resume=False), dict(resume=True, generations=2), dict(resume=True, num_parents=3), dict(resume=True, render_size=24), dict(resume=True, pop_size=7)):
        with pytest.raises(SystemExit, match="holds a finished run"):
            _run(**call)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == files


def test_cached_measures_belong_to_their_inputs() -> None:
    mod = _load("analyze_shift_penalty_control")
    inputs = {"aa_factor": 4, "checkpoint_sha256": "a", "winner_genomes_sha256": "b"}
    record = {"inputs": inputs, "measures": {"spacing_aa": 1.0}}
    assert mod.cached_measures(record, dict(inputs)) == {"spacing_aa": 1.0}
    assert mod.cached_measures(None, inputs) is None
    assert all(mod.cached_measures(record, {**inputs, k: v}) is None for k, v in (("aa_factor", 8), ("checkpoint_sha256", "x"), ("winner_genomes_sha256", "x")))
    stored = {"spacing_aa": 2.0}  # a record without inputs, made at factor 4
    assert mod.cached_measures(stored, inputs) == stored and mod.cached_measures(stored, {**inputs, "aa_factor": 8}) is None


def test_the_offspring_script_reads_the_noise_rule_of_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("run_efe_offspring")
    seen: list[bool] = []
    load = mod.load_config

    def _with_key(path: Path) -> Any:
        cfg = load(path)
        cfg.observer.offspring_single_view_noise = True
        return cfg

    def _run(arm: Any, seed: int, encoder: Any, out: Path, *, single_view_noise: bool, **_: Any) -> dict[str, Any]:
        seen.append(single_view_noise)
        return {"efe_final": {}, "wall_time_s": 0.0, "clone_winners_total": 0}

    monkeypatch.setattr(mod, "run_one", _run)
    monkeypatch.setattr(mod, "DINOv2Encoder", lambda **_: None)
    for i, (reader, flag) in enumerate(((load, []), (load, ["--single-view-noise"]), (_with_key, []))):
        monkeypatch.setattr(mod, "load_config", reader)
        monkeypatch.setattr(sys, "argv", ["x", "--seeds", "1", "--arms", "efe_offspring_clones_barred", "--output-dir", str(tmp_path / str(i)), "--num-threads", "1", *flag])
        mod.main()
        manifest = json.loads((tmp_path / str(i) / "run_manifest.json").read_text(encoding="utf-8"))
        assert manifest["single_view_noise"] is seen[-1]
    assert seen == [False, True, True]


def _offspring_run(folder: Path, seed: int, evaluation: dict[str, float]) -> None:
    (folder / "checkpoints").mkdir(parents=True)
    gen = torch.Generator().manual_seed(seed)
    torch.save({"archive_embeddings": torch.randn(24, 5, generator=gen), "archive_gens": [g for g in range(12) for _ in range(2)]}, folder / "checkpoints" / "gen_0011.pt")
    (folder / "metrics.jsonl").write_text("".join(json.dumps({"gen": g, "effective_rank": 1.0 + g}) + "\n" for g in range(30)), encoding="utf-8")
    (folder / "run_summary.json").write_text(json.dumps({"clone_winners_total": 0, "clones_in_population_total": 4}), encoding="utf-8")
    (folder / "final_population_eval.json").write_text(json.dumps({"clip_effective_rank": 2.0, "dinov2_effective_rank": 3.0, **evaluation}), encoding="utf-8")


@pytest.mark.parametrize("has_shift", [True, False])
def test_the_offspring_analysis_compares_shift_sensitivity_or_says_why_not(has_shift: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load("analyze_efe_offspring")
    evaluation = {"final_mean_jitter_var": 0.5} if has_shift else {}
    for arm in mod.NEW_ARMS:
        for seed in (1, 2):
            _offspring_run(tmp_path / "efe" / "runs" / f"{arm}_seed{seed}", seed, evaluation)
    metrics = {name: 1.0 for name, _ in mod.METRICS} | {"copies": 0.0, "late_winners": 1.0}
    (tmp_path / "control").mkdir()
    (tmp_path / "control" / "analysis.json").write_text(json.dumps({"per_run": {a: {"1": metrics, "2": metrics} for a in mod.COMPARATORS}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--efe-dir", str(tmp_path / "efe"), "--control-dir", str(tmp_path / "control"), "--lineage-dir", str(tmp_path), "--generations", "12", "--seeds", "1", "2"])
    mod.main()
    result = json.loads((tmp_path / "efe" / "analysis.json").read_text(encoding="utf-8"))
    compared = [k for k in result["descriptive_comparisons"] if k.endswith("| final_pop_shift_sens")]
    assert bool(compared) is has_shift
    assert result["metrics_missing_per_arm"] == ({} if has_shift else {a: ["final_pop_shift_sens"] for a in mod.NEW_ARMS})
    assert ("not compared" in capsys.readouterr().out) is not has_shift


def test_a_repeated_evaluation_adds_metrics_and_keeps_the_earlier_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("eval_knn_clone_control_final_population")
    run = tmp_path / "runs" / "efe_offspring_clones_barred_seed1"
    (run / "checkpoints").mkdir(parents=True)
    cfg = mod.load_config(ROOT / "configs/default_rff_dinov2.yaml")
    cfg.cppn.render_size = 16
    summary = {"arm": "efe_offspring_clones_barred", "seed": 1, "generations": 1, "base_config": "configs/default_rff_dinov2.yaml", "config": cfg.to_dict()}
    (run / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    tracker, rng = InnovationTracker(initial_node_id=7), random.Random(0)
    torch.save({"population": [create_initial_genome(cfg.cppn, tracker, rng) for _ in range(5)]}, run / "checkpoints" / "gen_0000.pt")
    for name in ("DINOv2Encoder", "CLIPEncoder"):
        monkeypatch.setattr(mod, name, lambda **_: PixelEncoder(target_size=4, normalize=True))
    monkeypatch.setattr(sys, "argv", ["x", "--control-dir", str(tmp_path), "--stored-dir", str(tmp_path / "none"), "--num-threads", "1"])
    path, check = run / "final_population_eval.json", tmp_path / "final_population_eval_check.json"

    mod.main()
    whole = json.loads(path.read_text(encoding="utf-8"))
    assert json.loads(check.read_text(encoding="utf-8"))["runs_compared_with_earlier_evaluation"] == 0
    earlier = {k: v for k, v in whole.items() if "jitter" not in k}  # an evaluation made before the shift sensitivity was added
    earlier["clip_effective_rank"] += 1e-6
    path.write_text(json.dumps(earlier), encoding="utf-8")
    mod.main()
    assert json.loads(path.read_text(encoding="utf-8")) == {**whole, **earlier}
    report = json.loads(check.read_text(encoding="utf-8"))
    assert report["runs_compared_with_earlier_evaluation"] == 1
    assert report["max_abs_diff_vs_earlier_evaluation"]["clip_effective_rank"] == pytest.approx(1e-6, rel=1e-3)

    for changed in ({"clip_effective_rank": earlier["clip_effective_rank"] + 0.01}, {"population_size": 48}):
        path.write_text(json.dumps({**earlier, **changed}), encoding="utf-8")
        with pytest.raises(SystemExit, match="was not changed"):
            mod.main()
        assert json.loads(path.read_text(encoding="utf-8")) == {**earlier, **changed}


def test_inactive_sweeps_do_not_stop_the_verification_report() -> None:
    mod = _load("run_r2_verify_p1")
    payload = {"per_sweep": [{"is_active": False, "path_straightness": math.nan, "pixel_range": 0.0}, {"is_active": True, "path_straightness": 0.5}],
               "per_layer_raw_sym": [math.nan, 1.0]}
    clean = mod._sanitize_empty_layer_nans(payload)
    assert mod._check_no_nans(clean) == [] and json.dumps(clean, allow_nan=False)
    assert clean["per_sweep"][0]["path_straightness"] is None and clean["per_sweep"][1]["path_straightness"] == 0.5
    broken = mod._sanitize_empty_layer_nans({"per_sweep": [{"is_active": True, "path_straightness": math.nan}]})
    assert mod._check_no_nans(broken) == ["root.per_sweep[0].path_straightness"]


def test_a_gap_of_the_layerized_port_is_judged_by_roundoff(monkeypatch: pytest.MonkeyPatch) -> None:
    import efe_picbreeder.diagnostics.semantic_emergence as se

    cfg = CPPNConfig(render_size=16)
    genome = create_initial_genome(cfg, InnovationTracker(initial_node_id=7), random.Random(0))
    renderer, encoder = CPPNRenderer(cfg, device="cpu"), PixelEncoder(target_size=4, normalize=True)

    def _audit(gap: float, sensitivity: float) -> Any:
        monkeypatch.setattr(se.LayerizedCPPN, "verify_equivalence", lambda self, *a, strict=True, **k: gap)
        monkeypatch.setattr(se, "float32_render_sensitivity", lambda *a, **k: sensitivity)
        return se.audit_genome_kumar_ufr(genome, renderer, encoder, render_size=16, num_sweeps=2, sweep_steps=3)

    assert _audit(5e-5, 1.0).layerize_fp32_sensitivity is None
    accepted = _audit(2e-4, 1e-4)
    assert accepted.to_dict()["layerize_fp32_sensitivity"] == 1e-4 and accepted.layerize_max_abs_diff == 2e-4
    for gap, sensitivity in ((2e-4, 1e-5), (math.nan, 1.0)):
        with pytest.raises(AssertionError, match="equivalence"):
            _audit(gap, sensitivity)


def test_the_burst_comparison_holds_no_test_of_unlike_gains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("run_exaptation_bursts")
    spec = SimpleNamespace(run_name="eye_to_skull", source_concept="eye", target_concept="skull")
    monkeypatch.setattr(mod, "BURST_SPECS", [spec])
    monkeypatch.setattr(mod, "partition_specs_by_archive", lambda specs, niches: (specs, []))
    monkeypatch.setattr(mod, "archive_niches", lambda ckpt: {})
    monkeypatch.setattr(mod, "load_niche_stepping_stone", lambda *a, **k: (None, {"generation": 0}))
    monkeypatch.setattr(mod, "CLIPTextEncoderCache", lambda **k: None)
    monkeypatch.setattr(mod.DetailAwareEoTCritic, "from_clip", classmethod(lambda cls, **k: None))
    configs: list[dict[str, Any]] = []
    build = mod.build_provenance
    monkeypatch.setattr(mod, "build_provenance", lambda config, **k: (configs.append(config), build(config, **k))[1])

    class _Runner:
        def __init__(self, config: Any, **_: Any) -> None:
            self.config = config

        def run(self, **_: Any) -> Any:
            shot = SimpleNamespace(u_detail_eot=float(self.config.seed))
            return SimpleNamespace(before_snapshot=shot, final_snapshot=shot, u_detail_eot_gain=0.0)

    monkeypatch.setattr(mod, "ExaptationBurstRunner", _Runner)
    ckpt = tmp_path / "ckpt.pt"
    torch.save({"config": {"evolution": {"pop_size": 4}}}, ckpt)
    args = SimpleNamespace(control_seeds=[1, 2, 3, 4, 5], seed_preset=None, control_specs=None, checkpoint=ckpt, output_dir=tmp_path / "out", pop_size=4, num_parents=2,
                           elitism=1, generations=2, render_size=16, no_resume=False, upstream_evals=None)
    summary = mod.run_budget_matched_controls(args, None, torch.device("cpu"), CPPNConfig(color_mode="hsv"))
    assert set(summary["per_spec"]["eye_to_skull"]) == {"final_u_detail_eot"}
    assert "stepping stone" in summary["gain_reference"] and "treatment_gain" in summary["rows"][0]
    assert all("tie_inherits_both" not in c["burst_cfg"] for c in configs if "burst_cfg" in c)

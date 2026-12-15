"""Multi-seed mode of ``scripts/run_weight_space_experiment.py``: argument resolution and aggregation.

Pure functions only, on tiny fake data: no model, no encoder, no checkpoint.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location("_weight_space_script", REPO_ROOT / "scripts" / "run_weight_space_experiment.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_weight_space_script"] = mod
    spec.loader.exec_module(mod)
    return mod


ws = _load_script()


def _plan(argv: list[str]) -> Any:
    return ws.resolve_multiseed_plan(ws.build_parser().parse_args(argv), root=REPO_ROOT)


def test_no_seed_option_keeps_the_single_hero_default() -> None:
    assert _plan([]) is None
    assert _plan(["--device", "cpu"]) is None
    for extra in (["--output-dir", "outputs/x"], ["--ufr-runs-dir", "outputs/u"], ["--ablation-runs-dir", "outputs/a"]):
        with pytest.raises(ValueError, match="--seeds or --seed-preset"):
            _plan(extra)


def test_ten_seed_plan_resolves_heroes_and_ablation_runs() -> None:
    plan = _plan(["--seed-preset", "dev5_plus_fresh5", "--output-dir", "outputs/paper1/weight_space_10seed",
                  "--ufr-runs-dir", "outputs/paper1/ufr_forgetting_10seed/runs", "--ablation-runs-dir", "outputs/paper1/ablations_10seed/runs"])
    assert plan.seeds == (42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067)
    assert plan.output_dir == REPO_ROOT / "outputs" / "paper1" / "weight_space_10seed"
    assert plan.hero_location(42) == (REPO_ROOT / "outputs" / "paper1" / "hero_run", "gen_0149.pt")
    ten = REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting_10seed" / "runs"
    assert plan.hero_location(137) == (ten / "full_rff_blr_hsv_seed137", "gen_0149.pt")
    assert plan.hero_location(6067) == (ten / "full_rff_blr_hsv_seed6067", "gen_0149.pt")
    abl = REPO_ROOT / "outputs" / "paper1" / "ablations_10seed" / "runs"
    assert plan.ablation_run_dir("full_rff_blr", 2027) == abl / "full_rff_blr_seed2027"
    assert plan.ablation_run_dir("baseline_b_asal_knn", 42) == abl / "baseline_b_asal_knn_seed42"
    assert set(ws.ABLATION_CONDITIONS.values()) == {"full_rff_blr", "baseline_a_pixel_surprisal", "baseline_b_asal_knn"}
    assert ws.MULTISEED_TWIN_TARGET_PSNR == 40.0


def test_explicit_seeds_and_refusals() -> None:
    plan = _plan(["--seeds", "42", "137", "--output-dir", "outputs/ws_test"])
    assert plan.seeds == (42, 137)
    assert plan.ufr_runs_dir == REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs"
    assert plan.ablation_runs_dir == REPO_ROOT / "outputs" / "paper1" / "ablations_5seed" / "runs"
    with pytest.raises(ValueError, match="--output-dir"):
        _plan(["--seeds", "42"])
    for bad in ("outputs/paper1/weight_space", "outputs/paper1/weight_space/", "outputs/paper1/weight_space/sub", "outputs"):
        with pytest.raises(ValueError, match="overlaps"):
            _plan(["--seeds", "42", "--output-dir", bad])
    with pytest.raises(ValueError, match="duplicate"):
        _plan(["--seeds", "42", "42", "--output-dir", "outputs/ws_test"])
    with pytest.raises(ValueError, match="either --seeds or --seed-preset"):
        _plan(["--seeds", "42", "--seed-preset", "dev5", "--output-dir", "outputs/ws_test"])


def test_final_checkpoint_and_lineage_winner() -> None:
    assert ws.final_checkpoint_name(["gen_0099.pt", "gen_0199.pt", "gen_0010.pt", "notes.txt"]) == "gen_0199.pt"
    with pytest.raises(FileNotFoundError):
        ws.final_checkpoint_name(["notes.txt"])
    lineage = [
        {"gen": 149, "genome_id": 5, "bald_score": 0.2},
        {"gen": 149, "genome_id": 7, "bald_score": 0.9},
        {"gen": 199, "genome_id": 11, "bald_score": 5.0},
    ]
    assert ws.select_lineage_winner(lineage, 149) == (7, 0.9)  # the checkpoint's generation, not the last
    assert ws.select_lineage_winner(lineage, 150) == (11, 5.0)  # absent generation: last generation
    assert ws.select_lineage_winner(lineage, -1) == (11, 5.0)
    assert ws.select_lineage_winner([], 149) is None


def _report(straight: float, jitter: float) -> dict[str, float]:
    return {"mean_path_straightness": straight, "axis_effective_rank": 4.0, "mean_semantic_range": 1.0,
            "mean_off_diag_cosine": 0.3, "mean_mid_sweep_jitter": jitter}


def _fake_seed(seed: int, *, hero_twin_ok: bool, efe_straight: float = 0.9) -> dict[str, dict[str, Any]]:
    def twin(ok: bool) -> dict[str, Any]:
        info = {"psnr": 41.0 if ok else 25.0, "r2": 0.999 if ok else 0.8}
        return {"report": _report(0.5, 0.02), "twin_info": info, "excluded_from_comparison": not ok}

    return {
        "efe_hero_hsv": {"report": _report(efe_straight + seed * 1e-4, 0.01)},
        "sgd_twin_hero_hsv": twin(hero_twin_ok),
        "efe_ablation_rgb": {"report": _report(0.8, 0.01)},
        "sgd_twin_ablation_rgb": twin(True),
        "baseline_b_asal_knn": {"report": _report(0.6, 0.03)},
        "baseline_a_pixel_surprisal": {"report": _report(0.7, 0.03)},
        "random_matched_cppn": {"report": _report(0.4, 0.05)},
    }


def test_aggregate_filters_twin_comparisons_by_parity_and_not_baselines() -> None:
    seeds = (1, 2, 3, 4, 5, 6)
    per_seed = {s: _fake_seed(s, hero_twin_ok=(s != 6)) for s in seeds}
    agg = ws.aggregate_multiseed(per_seed)
    assert agg["seeds"] == list(seeds)
    hero_twin = agg["paired_comparisons"]["efe_hero_hsv_vs_sgd_twin"]
    assert hero_twin["parity_filtered"] and hero_twin["seeds"] == [1, 2, 3, 4, 5]
    assert hero_twin["seeds_excluded_by_parity"] == [6]
    st = hero_twin["metrics"]["mean_path_straightness"]
    # Five positive differences: the exact two-sided sign-flip p is 2/2^5.
    assert st["n"] == 5 and st["a_wins"] == 5 and st["p_two_sided"] == pytest.approx(0.0625)
    assert st["ci_method"] == "paired_t" and st["ci_low"] > 0.0
    jit = hero_twin["metrics"]["mean_mid_sweep_jitter"]
    assert jit["higher_is_better"] is False and jit["a_wins"] == 5  # lower jitter wins
    base = agg["paired_comparisons"]["efe_ablation_rgb_vs_baseline_b"]
    assert not base["parity_filtered"] and base["seeds"] == list(seeds)
    assert base["metrics"]["mean_path_straightness"]["n"] == 6
    assert base["metrics"]["mean_path_straightness"]["p_two_sided"] == pytest.approx(2 / 2**6)
    assert set(agg["paired_comparisons"]) == {c[0] for c in ws.AGGREGATE_COMPARISONS}
    cond = agg["conditions"]["random_matched_cppn"]["metrics"]["mean_mid_sweep_jitter"]
    assert cond["n"] == 6 and cond["mean"] == pytest.approx(0.05) and cond["sd"] == pytest.approx(0.0)


def test_aggregate_drops_non_finite_pairs_and_handles_no_parity_seed() -> None:
    per_seed = {s: _fake_seed(s, hero_twin_ok=False) for s in (1, 2, 3)}
    per_seed[2]["efe_ablation_rgb"]["report"]["mean_path_straightness"] = float("nan")
    agg = ws.aggregate_multiseed(per_seed)
    hero_twin = agg["paired_comparisons"]["efe_hero_hsv_vs_sgd_twin"]
    assert hero_twin["seeds"] == [] and hero_twin["metrics"]["mean_path_straightness"]["n"] == 0
    base = agg["paired_comparisons"]["efe_ablation_rgb_vs_baseline_a"]["metrics"]["mean_path_straightness"]
    assert base["n"] == 2 and base["seeds_dropped_non_finite"] == [2]


def test_fit_gap_block_covers_every_evolved_genome_of_every_seed() -> None:
    per_seed = {s: _fake_seed(s, hero_twin_ok=(s != 3)) for s in (1, 2, 3)}
    fg = ws.multiseed_fit_gap(per_seed)
    assert set(fg["per_genome"]) == {f"seed{s}/{c}" for s in (1, 2, 3) for c in ("efe_hero_hsv", "efe_ablation_rgb")}
    assert fg["counts"]["num_genomes"] == 6
    assert fg["counts"]["num_with_required_twins_at_parity"] == 5
    assert fg["per_genome"]["seed3/efe_hero_hsv"]["sgd_twin"]["best_psnr"] == pytest.approx(25.0)

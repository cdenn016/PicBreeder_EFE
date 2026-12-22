"""Twin fit in Paper 1: the R^2 floor, the no-limit mode and the registered rule. Tiny images, no models."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from efe_picbreeder.diagnostics.selector_ufr import (
    LAYERIZE_FP32_SENSITIVITY_MAX,
    PARITY_FILTERED_METRICS,
    UFR_METRICS,
    aggregate_selector_ufr,
    audit_parity,
    render_is_fp32_determined,
    twin_spread_summary,
)
from efe_picbreeder.diagnostics.twin_parity import (
    PSNR_MIN,
    R2_MIN,
    REGISTERED_PSNR_MIN,
    REGISTERED_R2_MIN,
    compute_image_psnr,
    compute_image_r2,
    genome_parity_record,
    paired_comparison_finite,
    parity_criterion,
    summarize_parity,
    twin_meets_parity,
)
from efe_picbreeder.diagnostics.weight_space import compute_psnr

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / name
    mod_name = f"_twin_parity_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _image(seed: int = 0, size: int = 8) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, size, size, generator=g, dtype=torch.float64)


# ---------------------------------------------------------------------------
# Thresholds and metrics
# ---------------------------------------------------------------------------


def test_default_is_an_r2_floor_and_the_registered_rule_is_kept_by_name() -> None:
    assert R2_MIN == 0.95 and PSNR_MIN is None
    assert REGISTERED_R2_MIN == 0.99 and REGISTERED_PSNR_MIN == 38.0
    p2 = pytest.importorskip("llm_efe_picbreeder.diagnostics.stage2_controls")
    assert p2.PARITY_R2_MIN == REGISTERED_R2_MIN and p2.PARITY_PSNR_MIN_DB == REGISTERED_PSNR_MIN


def test_r2_and_psnr_on_synthetic_images() -> None:
    y = _image(1)
    assert compute_image_r2(y, y) == pytest.approx(1.0)
    # Constant prediction at the mean gives R^2 = 0.
    assert compute_image_r2(torch.full_like(y, float(y.mean())), y) == pytest.approx(0.0, abs=1e-12)
    # Known residual: R^2 = 1 - SS_res / SS_tot and PSNR = -10 log10(MSE).
    d = 0.01 * torch.sign(_image(2) - 0.5)
    pred = y + d
    ss_res = float((d**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    assert compute_image_r2(pred, y) == pytest.approx(1.0 - ss_res / ss_tot, rel=1e-12)
    assert compute_image_psnr(pred, y) == pytest.approx(40.0, abs=1e-9)
    # Same PSNR as the trainers' helper on float32 images.
    assert compute_image_psnr(pred.float(), y.float()) == pytest.approx(compute_psnr(pred.float(), y.float()), abs=1e-3)
    # Constant target: exact fit -> 1, otherwise 0.
    c = torch.full((1, 3, 4, 4), 0.3)
    assert compute_image_r2(c, c) == 1.0 and compute_image_r2(c + 0.1, c) == 0.0
    with pytest.raises(ValueError):
        compute_image_r2(torch.zeros(4), torch.zeros(5))


def test_floor_uses_r2_alone() -> None:
    assert twin_meets_parity(0.95, 20.0) and twin_meets_parity(0.95, None)  # PSNR plays no part
    assert not twin_meets_parity(0.9499, 50.0)
    assert not twin_meets_parity(float("nan"), 50.0)
    assert not twin_meets_parity(None, 50.0)  # legacy record without R^2
    # A high-PSNR twin of a low-contrast image can still be a failed fit.
    y = 0.5 + 0.004 * (_image(3) - 0.5)
    pred = y + 0.002 * torch.sign(_image(4) - 0.5)
    r2, psnr = compute_image_r2(pred, y), compute_image_psnr(pred, y)
    assert psnr > 50.0 and r2 < R2_MIN and not twin_meets_parity(r2, psnr)


def test_registered_rule_needs_both_conditions() -> None:
    rule = {"r2_min": REGISTERED_R2_MIN, "psnr_min": REGISTERED_PSNR_MIN}
    assert twin_meets_parity(0.99, 38.0, **rule)
    assert not twin_meets_parity(0.9899, 50.0, **rule)  # R^2 fails
    assert not twin_meets_parity(0.999, 37.99, **rule)  # PSNR fails
    assert not twin_meets_parity(0.999, float("inf"), **rule)
    assert not twin_meets_parity(0.999, None, **rule)


def test_no_limit_admits_every_genome_and_says_so() -> None:
    assert twin_meets_parity(-3.0, 5.0, r2_min=None) and twin_meets_parity(None, None, r2_min=None)
    rec = genome_parity_record({"sgd": {"r2": 0.2, "psnr": 12.0}}, r2_min=None)
    assert rec["genome_ok"] and rec["twins"]["sgd"]["r2"] == 0.2  # the fit is still recorded
    s = summarize_parity([rec], r2_min=None)
    assert s["num_excluded"] == 0 and s["criterion"] == parity_criterion(r2_min=None)
    assert s["criterion"]["r2_min"] is None and s["criterion"]["rule"].startswith("no genome is excluded")
    assert json.loads(json.dumps(s))["criterion"]["psnr_min_db"] is None


# ---------------------------------------------------------------------------
# Genome-level rule: any required twin missing parity excludes the genome
# ---------------------------------------------------------------------------


def test_genome_with_k_twins_is_excluded_if_any_required_twin_misses() -> None:
    good = {"r2": 0.995, "psnr": 41.0}
    bad = {"r2": 0.94, "psnr": 45.0}
    rec = genome_parity_record({"t0": good, "t1": good, "t2": bad})
    assert not rec["genome_ok"] and rec["failed_twins"] == ["t2"]
    assert rec["twins"]["t2"] == {"r2": 0.94, "psnr": 45.0, "meets_parity": False}
    # Only the required twins count.
    assert genome_parity_record({"sgd": good, "extra": bad}, required_twins=["sgd"])["genome_ok"]
    assert genome_parity_record({"t0": good, "t1": good})["genome_ok"]
    with pytest.raises(KeyError):
        genome_parity_record({"sgd": good}, required_twins=["sgd", "relu"])
    # No twin, no parity evidence.
    assert not genome_parity_record({})["genome_ok"]


def test_summarize_parity_counts_and_per_twin_values() -> None:
    recs = [
        genome_parity_record({"sgd": {"r2": 0.999, "psnr": 45.0}, "relu": {"r2": 0.995, "psnr": 40.0}}),
        genome_parity_record({"sgd": {"r2": 0.93, "psnr": 45.0}, "relu": {"r2": 0.995, "psnr": 39.0}}),
        genome_parity_record({"sgd": {"r2": 0.999, "psnr": 42.0}, "relu": {"r2": 0.90, "psnr": 30.0}}),
    ]
    s = summarize_parity(recs)
    assert (s["num_genomes"], s["num_included"], s["num_excluded"]) == (3, 1, 2)
    assert s["per_twin"]["sgd"]["n_missing_parity"] == 1 and s["per_twin"]["relu"]["n_missing_parity"] == 1
    assert s["per_twin"]["sgd"]["r2_min"] == pytest.approx(0.93)
    assert s["per_twin"]["relu"]["psnr_min"] == pytest.approx(30.0)
    assert s["criterion"]["r2_min"] == R2_MIN and s["criterion"]["psnr_min_db"] is None


def test_paired_comparison_finite_drops_nan_seeds() -> None:
    out = paired_comparison_finite([1.0, float("nan"), 3.0, 4.0], [0.5, 1.0, 2.0, 3.5], higher_is_better=True, seeds=[7, 8, 9, 10])
    assert out["status"] == "ok" and out["n"] == 3
    assert out["seeds_dropped"] == [8] and out["seeds_used"] == [7, 9, 10]
    empty = paired_comparison_finite([float("nan")], [1.0], higher_is_better=True, seeds=[1])
    assert empty["status"] == "no_valid_pairs" and empty["seeds_dropped"] == [1]


# ---------------------------------------------------------------------------
# Selector-ablated UFR: exclusion (not keep-and-flag) in the aggregate
# ---------------------------------------------------------------------------


def _twins(dense: list[tuple[float, float]], sparse: list[tuple[float, float]] | None = None) -> list[dict]:
    out = []
    for k, (r2, psnr) in enumerate(dense):
        t = {"twin_index": k, "dense_twin_r2": r2, "dense_twin_psnr": psnr}
        if sparse is not None:
            t["sparse_twin_r2"], t["sparse_twin_psnr"] = sparse[k]
        out.append(t)
    return out


def _record(seed: int, evolved: float, twins: list[dict]) -> dict:
    spread = {m: twin_spread_summary(evolved, [0.0, 0.1, -0.1]) for m in UFR_METRICS}
    return {"seed": seed, "rank": 0, "audit": {"genome_id": seed, "twin_spread": spread, "twins": twins}}


OK3 = [(0.999, 44.0)] * 3


def test_audit_parity_families_and_legacy_records() -> None:
    par = audit_parity(_twins([(0.999, 44.0), (0.94, 44.0)], sparse=[(0.96, 30.0), (0.999, 39.0)]))
    assert not par["dense"]["genome_ok"] and par["dense"]["failed_twins"] == ["dense_1"]
    assert par["sparse"]["genome_ok"]
    assert audit_parity(_twins(OK3), include_sparse=False)["sparse"] is None
    # A twin record written before R^2 was logged fails parity.
    legacy = [{"twin_index": 0, "dense_twin_psnr": 45.0}]
    assert not audit_parity(legacy)["dense"]["genome_ok"]


def test_selector_aggregate_excludes_genomes_from_filtered_metrics_only() -> None:
    seeds = [1, 2, 3]
    bad_dense = _twins([(0.999, 44.0), (0.94, 44.0), (0.999, 44.0)], sparse=OK3)  # one of K=3 dense twins misses
    recs = {
        "efe_rff_blr": [
            _record(1, 1.0, _twins(OK3, sparse=OK3)),
            _record(1, 100.0, bad_dense),  # would dominate seed 1 if it were kept
            _record(2, 2.0, _twins(OK3, sparse=OK3)),
            _record(3, 3.0, bad_dense),  # seed 3 has no included genome for dense filtered metrics
        ],
        "uniform_random": [_record(s, 0.5, _twins(OK3, sparse=OK3)) for s in seeds],
    }
    agg = aggregate_selector_ufr(recs, seeds)

    nm = agg["per_arm"]["efe_rff_blr"]["num_novel_maps"]
    assert nm["parity_filtered"] and nm["num_genomes_included"] == 2 and nm["num_genomes_excluded"] == 2
    ev = nm["evolved_vs_twin"]
    assert ev["seeds_used"] == [1, 2] and ev["seeds_dropped"] == [3]
    assert ev["mean_a"] == pytest.approx(1.5)  # seeds 1 and 2 use only their parity genome (1.0, 2.0)

    # Symmetry is not parity-filtered: every genome and seed enters.
    sym = agg["per_arm"]["efe_rff_blr"]["raw_hidden_sym_energy"]
    assert not sym["parity_filtered"] and sym["num_genomes_excluded"] == 0
    assert sym["evolved_vs_twin"]["n"] == 3
    assert sym["evolved_vs_twin"]["mean_a"] == pytest.approx((50.5 + 2.0 + 3.0) / 3)

    # Sparse forgetting follows the sparse twins, which all meet parity here.
    sp = agg["per_arm"]["efe_rff_blr"]["sparse_forget_held_out_mse"]
    assert sp["num_genomes_excluded"] == 0 and sp["evolved_vs_twin"]["n"] == 3

    # Between-arm comparisons use the same filtered seed values.
    between = agg["reference_vs_arm"]["dense_forget_held_out_mse"]["uniform_random"]["evolved"]
    assert between["seeds_dropped"] == [3] and between["n"] == 2

    par = agg["parity"]
    assert par["r2_min"] == R2_MIN and par["psnr_min_db"] is None
    assert set(par["filtered_metrics"]) == set(PARITY_FILTERED_METRICS)
    dense_sum = par["per_arm"]["efe_rff_blr"]["dense"]
    assert dense_sum["num_genomes"] == 4 and dense_sum["num_excluded"] == 2
    assert par["per_arm"]["uniform_random"]["dense"]["num_excluded"] == 0
    assert len(par["genomes"]) == 7
    g = par["genomes"][1]["parity"]["dense"]["twins"]["dense_1"]
    assert g == {"r2": 0.94, "psnr": 44.0, "meets_parity": False}


def test_selector_aggregate_with_every_genome_excluded_has_no_filtered_entries() -> None:
    seeds = [1, 2]
    bad = _twins([(0.5, 20.0)] * 2, sparse=[(0.5, 20.0)] * 2)
    recs = {"efe_rff_blr": [_record(s, 1.0, bad) for s in seeds], "knn_novelty": [_record(s, 0.0, bad) for s in seeds]}
    agg = aggregate_selector_ufr(recs, seeds)
    for m in PARITY_FILTERED_METRICS:
        assert m not in agg["per_arm"]["efe_rff_blr"]
        assert m not in agg["reference_vs_arm"]
    assert "col_sweep_straightness" in agg["per_arm"]["efe_rff_blr"]
    assert agg["parity"]["per_arm"]["efe_rff_blr"]["dense"]["num_excluded"] == 2


def test_fp32_sensitivity_cap_is_unchanged_and_predicate_edges() -> None:
    assert LAYERIZE_FP32_SENSITIVITY_MAX == pytest.approx(10.0 ** (-38.0 / 20.0))  # independent of the fit rule
    assert 0.012 < LAYERIZE_FP32_SENSITIVITY_MAX < 0.013
    assert render_is_fp32_determined({})  # gap below 1e-4: sensitivity never measured
    assert render_is_fp32_determined({"layerize_fp32_sensitivity": None})
    assert render_is_fp32_determined({"layerize_fp32_sensitivity": 4.4e-3})
    assert not render_is_fp32_determined({"layerize_fp32_sensitivity": 0.32})
    assert not render_is_fp32_determined({"layerize_fp32_sensitivity": float("nan")})


def test_selector_aggregate_excludes_fp32_ill_conditioned_genome_from_every_metric() -> None:
    seeds = [1, 2, 3]
    ok = _twins(OK3, sparse=OK3)
    ill = _record(2, 100.0, ok)
    ill["audit"]["layerize_fp32_sensitivity"] = 0.32
    fine = _record(3, 3.0, ok)
    fine["audit"]["layerize_fp32_sensitivity"] = 3e-3
    recs = {
        "efe_rff_blr": [_record(1, 1.0, ok), _record(2, 2.0, ok), _record(3, 3.0, ok)],
        "uniform_random": [_record(1, 1.0, ok), ill, fine],
    }
    agg = aggregate_selector_ufr(recs, seeds)
    for m in ("raw_hidden_sym_energy", "num_novel_maps"):  # unfiltered and parity-filtered alike
        e = agg["per_arm"]["uniform_random"][m]
        assert e["num_genomes_excluded"] == 1 and e["num_genomes_included"] == 2
        assert e["evolved_vs_twin"]["seeds_dropped"] == [2]
        assert e["evolved_vs_twin"]["mean_a"] == pytest.approx(2.0)
    between = agg["reference_vs_arm"]["raw_hidden_sym_energy"]["uniform_random"]["evolved"]
    assert between["seeds_dropped"] == [2] and between["n"] == 2
    block = agg["fp32_ill_conditioned"]
    assert block["sensitivity_max"] == pytest.approx(LAYERIZE_FP32_SENSITIVITY_MAX)
    assert [(g["arm"], g["seed"]) for g in block["genomes"]] == [("uniform_random", 2)]
    assert agg["per_arm"]["efe_rff_blr"]["raw_hidden_sym_energy"]["num_genomes_excluded"] == 0


def test_selector_reaggregate_rewrites_statistics_and_keeps_backup(tmp_path: Path) -> None:
    mod = _load_script("run_selector_ablated_ufr.py")
    ok = _twins(OK3, sparse=OK3)
    ill = _record(2, 100.0, ok)
    ill["audit"]["layerize_fp32_sensitivity"] = 0.32
    records = {"efe_rff_blr": [_record(s, float(s), ok) for s in (1, 2)], "uniform_random": [_record(1, 1.0, ok), ill]}
    summary = {"seeds": [1, 2], "arms": list(records), "protocol": {"p": 1}, "statistics": {"stale": True}, "records": records}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    out = mod.reaggregate_summary(tmp_path)
    assert "stale" not in out["statistics"]
    assert len(out["statistics"]["fp32_ill_conditioned"]["genomes"]) == 1
    on_disk = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["statistics"]["fp32_ill_conditioned"]["genomes"][0]["seed"] == 2
    assert json.loads((tmp_path / "summary.pre_reaggregate.json").read_text(encoding="utf-8"))["statistics"] == {"stale": True}
    assert (tmp_path / "summary.json.provenance.json").exists()


# ---------------------------------------------------------------------------
# Seed flags of the Kumar alignment and UFR forgetting scripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script", ["run_kumar_alignment.py", "run_ufr_forgetting.py"])
def test_scripts_accept_seeds_and_seed_preset(script: str) -> None:
    from efe_picbreeder.seeds import load_seed_presets, resolve_seeds

    mod = _load_script(script)
    assert mod.DEFAULT_SEEDS == [42, 137, 256]
    parser = mod.build_parser()
    a = parser.parse_args([])
    assert resolve_seeds(a.seeds, a.seed_preset, mod.DEFAULT_SEEDS) == [42, 137, 256]
    b = parser.parse_args(["--seeds", "7", "8"])
    assert resolve_seeds(b.seeds, b.seed_preset, mod.DEFAULT_SEEDS) == [7, 8]
    c = parser.parse_args(["--seed-preset", "dev5"])
    assert resolve_seeds(c.seeds, c.seed_preset, mod.DEFAULT_SEEDS) == load_seed_presets()["dev5"]
    d = parser.parse_args(["--seed-preset", "dev5", "--seeds", "7"])
    with pytest.raises(ValueError):
        resolve_seeds(d.seeds, d.seed_preset, mod.DEFAULT_SEEDS)


def test_kumar_hero_location_for_non_table_seeds() -> None:
    mod = _load_script("run_kumar_alignment.py")
    run_dir, ckpt = mod.hero_checkpoint_location(42)
    assert run_dir == REPO_ROOT / "outputs" / "paper1" / "hero_run" and ckpt == mod.MATCHED_CKPT_NAME
    run_dir, ckpt = mod.hero_checkpoint_location(2027)
    assert run_dir == REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed2027"
    assert ckpt == mod.MATCHED_CKPT_NAME
    assert set(mod.PARITY_REQUIRED_TWINS) == {"layerized_sgd", "relu_mlp"}
    assert {"num_novel_maps", "forget_held_out_mse"} <= mod.PARITY_FILTERED_KEYS
    assert not any("sym" in k or k.startswith("col_") for k in mod.PARITY_FILTERED_KEYS)


@pytest.mark.parametrize(
    "script",
    ["run_kumar_alignment.py", "run_object_ufr_showdown.py", "run_ufr_forgetting.py", "run_weight_space_experiment.py"],
)
def test_hero_and_object_scripts_exclude_no_genome_by_default(script: str) -> None:
    assert _load_script(script).TWIN_R2_LIMIT is None

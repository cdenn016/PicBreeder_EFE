"""Regression tests for the stage-1 LLM script fixes (audit 2026-12-09: A7, A11, A15, C8).

Only pure helpers are exercised; no model or SAE is loaded.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import yaml
from scipy import stats as sps

from efe_picbreeder.stats import paired_t_interval

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent

_MODULE_CACHE: dict[str, ModuleType] = {}


def _load_script(stem: str) -> ModuleType:
    if stem in _MODULE_CACHE:
        return _MODULE_CACHE[stem]
    name = f"_stage1_{stem}"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _MODULE_CACHE[stem] = mod
    return mod


PHASE_SCRIPTS = (
    "run_phase0_sanity",
    "run_phase3_sae_eot_ablation",
    "run_phase3b_deepity_cure",
    "run_phase5b_tier2_and_horizon",
)
AUDIT_SCRIPTS_AND_CONFIGS = (
    ("run_phase3_sae_eot_ablation", "phase3_sae_eot_ablation.yaml"),
    ("run_phase3b_deepity_cure", "phase3b_deepity_cure.yaml"),
    ("run_phase5b_tier2_and_horizon", "phase5b_tier2_and_horizon.yaml"),
)
CI_SCRIPTS = (
    "run_phase3_sae_eot_ablation",
    "run_phase3b_deepity_cure",
    "run_phase5b_tier2_and_horizon",
    "run_p3_suite_a_gemma3",
    "run_p3_suite_b_gemma3",
)


# ---------------------------------------------------------------------------
# A15: repo-relative path helper falls back to an absolute POSIX path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem", PHASE_SCRIPTS)
def test_a15_path_helper_inside_and_outside_repo(stem: str, tmp_path: Path) -> None:
    mod = _load_script(stem)
    inside = REPO_ROOT / "llm_efe_picbreeder" / "outputs" / "x" / "summary.json"
    assert mod.to_repo_rel_posix(inside) == "llm_efe_picbreeder/outputs/x/summary.json"

    outside = tmp_path / "out" / "summary.json"
    try:
        outside.resolve().relative_to(REPO_ROOT.resolve())
        pytest.skip("tmp_path lies inside the repo on this machine")
    except ValueError:
        pass
    got = mod.to_repo_rel_posix(outside)
    assert got == outside.resolve().as_posix()
    assert "\\" not in got


# ---------------------------------------------------------------------------
# A11: YAML audit.* keys are threaded and v_audit_views is checked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem,cfg_name", AUDIT_SCRIPTS_AND_CONFIGS)
def test_a11_audit_kwargs_read_from_yaml(stem: str, cfg_name: str) -> None:
    mod = _load_script(stem)
    with open(PKG_ROOT / "configs" / cfg_name, "r", encoding="utf-8") as f:
        aud = yaml.safe_load(f)["audit"]
    kw = mod.audit_diagnostics_kwargs(aud)
    assert kw == {
        "revisit_lag": int(aud["revisit_lag"]),
        "revisit_cos_threshold": float(aud["revisit_cos_threshold"]),
        "semantic_cos_threshold": float(aud["semantic_cos_threshold"]),
        "v_audit_views": int(aud["v_audit_views"]),
    }
    # The YAML count must equal the fixed view set the auditor builds (held-out wrappers + 2 perturbations).
    n_used = len(mod.DEFAULT_EOT_WRAPPERS_V5[2:5]) + 2
    mod.check_v_audit_views(kw["v_audit_views"], n_used)

    # A changed YAML value reaches the kwargs instead of being shadowed by a literal.
    changed = {**aud, "revisit_lag": 7, "revisit_cos_threshold": 0.9, "semantic_cos_threshold": 0.7}
    kw2 = mod.audit_diagnostics_kwargs(changed)
    assert (kw2["revisit_lag"], kw2["revisit_cos_threshold"], kw2["semantic_cos_threshold"]) == (7, 0.9, 0.7)

    # Required keys: a missing key fails instead of falling back to a default.
    missing = {k: v for k, v in aud.items() if k != "revisit_lag"}
    with pytest.raises(KeyError):
        mod.audit_diagnostics_kwargs(missing)


@pytest.mark.parametrize("stem", [s for s, _ in AUDIT_SCRIPTS_AND_CONFIGS])
def test_a11_v_audit_views_mismatch_fails_loudly(stem: str) -> None:
    mod = _load_script(stem)
    with pytest.raises(ValueError, match="v_audit_views"):
        mod.check_v_audit_views(3, 5)


# ---------------------------------------------------------------------------
# C8: reported intervals are paired t, not percentile bootstrap
# ---------------------------------------------------------------------------


def _manual_t_interval(d: list[float]) -> tuple[float, float]:
    arr = np.asarray(d, dtype=np.float64)
    n = arr.size
    half = float(sps.t.ppf(0.975, df=n - 1)) * float(arr.std(ddof=1)) / math.sqrt(n)
    return float(arr.mean()) - half, float(arr.mean()) + half


@pytest.mark.parametrize("stem", CI_SCRIPTS)
def test_c8_paired_t_ci95_matches_formula(stem: str) -> None:
    mod = _load_script(stem)
    d = [0.31, 0.12, 0.45, 0.08, 0.27]
    lo, hi = mod.paired_t_ci95(d)
    mlo, mhi = _manual_t_interval(d)
    assert lo == pytest.approx(mlo, rel=1e-12) and hi == pytest.approx(mhi, rel=1e-12)
    assert (lo, hi) == paired_t_interval(d, confidence=0.95)
    assert all(math.isnan(x) for x in mod.paired_t_ci95([0.1, float("nan"), 0.2]))
    assert all(math.isnan(x) for x in mod.paired_t_ci95([0.1]))


@pytest.mark.parametrize("stem", ["run_p3_suite_a_gemma3", "run_p3_suite_b_gemma3"])
def test_c8_suite_paired_comparison_reports_t_interval(stem: str) -> None:
    mod = _load_script(stem)
    a = [1.0, 1.4, 0.9, 1.6, 1.2]
    b = [0.8, 1.1, 1.0, 1.2, 0.9]
    out = mod.paired_comparison(a, b, higher_is_better=True)
    assert not any("boot" in k for k in out)
    assert out["ci_method"] == "paired_t"
    mlo, mhi = _manual_t_interval([x - y for x, y in zip(a, b)])
    assert out["ci95_diff_lo"] == pytest.approx(mlo) and out["ci95_diff_hi"] == pytest.approx(mhi)


@pytest.mark.parametrize("stem", ["run_phase3_sae_eot_ablation", "run_phase3b_deepity_cure", "run_phase5b_tier2_and_horizon"])
def test_c8_with_paired_t_ci_replaces_bootstrap(stem: str) -> None:
    mod = _load_script(stem)
    # Five same-sign differences: the percentile bootstrap excludes zero automatically, the t interval need not.
    a = [1.0, 1.01, 3.0, 1.02, 1.0]
    b = [0.99, 1.0, 1.0, 1.0, 0.995]
    ps = mod.paired_seed_stats(a, b, higher_is_better=True).to_dict()
    out = mod.with_paired_t_ci(ps, a, b)
    mlo, mhi = _manual_t_interval([x - y for x, y in zip(a, b)])
    assert out["ci_method"] == "paired_t"
    assert out["ci95_diff_lo"] == pytest.approx(mlo) and out["ci95_diff_hi"] == pytest.approx(mhi)
    assert out["ci95_diff_lo"] < 0.0
    assert out["p_two_sided"] == ps["p_two_sided"]  # sign-flip p-values untouched
    with pytest.raises(ValueError):
        mod.with_paired_t_ci(ps, a, b[:4])


def _fake_runs(metric_keys: list[str], arms: list[str], seeds: list[int]) -> dict[str, dict[int, dict[str, Any]]]:
    rng = random.Random(0)
    return {
        arm: {s: {"metrics": {k: rng.uniform(0.0, 10.0) for k in metric_keys}} for s in seeds}
        for arm in arms
    }


def test_c8_phase3_summary_consumers_use_t_interval() -> None:
    mod = _load_script("run_phase3_sae_eot_ablation")
    seeds = [42, 137, 256, 512, 1024]
    keys = [m for m, _ in mod.PRIMARY_METRICS] + [
        "num_archive_elites", "mean_nodes", "mean_depth", "mean_words", "lemma_unique_pct", "archive_r_nat_zero_pct",
    ]
    runs = _fake_runs(keys, ["full_curated_sae_eot", "pure_epistemic"], seeds)
    _, paired = mod.compute_5seed_summary(runs, seeds)
    m0 = mod.PRIMARY_METRICS[0][0]
    entry = paired["pure_epistemic"][m0]
    d = [runs["full_curated_sae_eot"][s]["metrics"][m0] - runs["pure_epistemic"][s]["metrics"][m0] for s in seeds]
    mlo, mhi = _manual_t_interval(d)
    assert entry["ci_method"] == "paired_t"
    assert entry["ci95_diff_lo"] == pytest.approx(mlo) and entry["ci95_diff_hi"] == pytest.approx(mhi)


@pytest.mark.parametrize("stem", ["run_phase3b_deepity_cure", "run_phase5b_tier2_and_horizon"])
def test_c8_phase3b_5b_statistics_use_t_interval(stem: str) -> None:
    mod = _load_script(stem)
    seeds = [42, 137, 256, 512, 1024]
    if stem == "run_phase3b_deepity_cure":
        arms = ["llm_mut_cascading_efe", "llm_mut_flat_efe"]
        runs = _fake_runs(["mean_nll", "rbf_gram_erank"], arms, seeds)
        _, paired = mod.compute_5seed_statistics(runs, seeds)
    else:
        arms = ["llm_mut_cascading_3600", "llm_mut_flat_3600"]
        runs = _fake_runs([m for m, _ in mod.METRICS_SPEC_ALL], arms, seeds)
        _, paired = mod.compute_5seed_statistics(runs, seeds, [(arms[0], arms[1])])
    entry = paired[f"{arms[0]}__vs__{arms[1]}"]["rbf_gram_erank"]
    d = [runs[arms[0]][s]["metrics"]["rbf_gram_erank"] - runs[arms[1]][s]["metrics"]["rbf_gram_erank"] for s in seeds]
    mlo, mhi = _manual_t_interval(d)
    assert entry["ci_method"] == "paired_t"
    assert entry["ci95_diff_lo"] == pytest.approx(mlo) and entry["ci95_diff_hi"] == pytest.approx(mhi)


@pytest.mark.parametrize("stem", CI_SCRIPTS)
def test_c8_no_bootstrap_interval_import_left(stem: str) -> None:
    src = (PKG_ROOT / "scripts" / f"{stem}.py").read_text(encoding="utf-8")
    assert "paired_bootstrap_ci" not in src
    assert "boot_ci95" not in src
    assert "n_bootstrap" not in src


# ---------------------------------------------------------------------------
# A7 / A11 tau: no literal teacher settings left at the fixed call sites
# ---------------------------------------------------------------------------


def test_a7_phase5b_timing_probe_and_cross_family_use_yaml() -> None:
    src = (PKG_ROOT / "scripts" / "run_phase5b_tier2_and_horizon.py").read_text(encoding="utf-8")
    assert "cpu_bf16=True" not in src
    assert "tau=15.0)" not in src.replace(" ", "")
    assert 'tau=float(cfg["exp_a_horizon"]["teacher"]["tau"])' in src
    assert 'tau=float(cfg["exp_b_tier2"]["teacher"]["tau"])' in src


def test_a11_phase3b_audits_use_teacher_tau() -> None:
    src = (PKG_ROOT / "scripts" / "run_phase3b_deepity_cure.py").read_text(encoding="utf-8")
    assert "tau=15.0)" not in src
    assert src.count("tau=teacher_tau") == 2

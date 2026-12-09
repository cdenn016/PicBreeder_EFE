"""The script-level statistics and fingerprint helpers must return what they did before delegating
to ``efe_picbreeder.stats`` and ``efe_picbreeder.provenance``.

Reference implementations below are the pre-migration algorithms, kept here only as oracles.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from efe_picbreeder.provenance import json_sha256
from efe_picbreeder.stats import sign_flip_pvalues

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / name
    mod_name = f"_migration_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _reference_pvalues(d: np.ndarray) -> tuple[float, float, float]:
    """Pre-migration enumeration on the mean statistic (as in ``run_ablations``)."""
    n = int(d.size)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    perm = (signs * d[None, :]).mean(axis=1)
    t = float(d.mean())
    tol = 1e-12
    return (
        float(np.sum(np.abs(perm) >= abs(t) - tol) / perm.size),
        float(np.sum(perm >= t - tol) / perm.size),
        float(np.sum(perm <= t + tol) / perm.size),
    )


def _cases() -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    cases = [rng.normal(size=n) for n in range(1, 9) for _ in range(25)]
    # Integer-valued differences produce exact ties between sign patterns.
    cases += [rng.integers(-3, 4, size=n).astype(np.float64) for n in range(2, 8) for _ in range(25)]
    cases += [np.array([0.1, 0.1, 0.1, 0.1, 0.1]), np.array([1.0, -1.0, 2.0, -2.0]), np.array([0.0, 0.0, 3.0])]
    return cases


def test_shared_core_matches_reference_enumeration() -> None:
    for d in _cases():
        assert sign_flip_pvalues(d) == pytest.approx(_reference_pvalues(d), abs=1e-12), d


def test_visual_script_sign_flip_helpers_match_reference_and_keep_nan_contract() -> None:
    abl = _load_script("run_ablations.py")
    casc = _load_script("run_cascading_exaptation.py")
    p10 = _load_script("run_phase10_ablation.py")
    for d in _cases():
        ref_two, ref_gt, ref_lt = _reference_pvalues(d)
        all_zero = bool(np.all(d == 0.0))
        out = abl._exact_paired_sign_flip_pvalues(d)
        assert out["n_valid"] == d.size
        assert out["two_sided"] == pytest.approx(ref_two, abs=1e-12)
        if not all_zero:
            assert out["one_sided_a_gt_b"] == pytest.approx(ref_gt, abs=1e-12)
            assert out["one_sided_a_lt_b"] == pytest.approx(ref_lt, abs=1e-12)
            assert out["num_flips"] == 1 << d.size
        assert casc._exact_sign_flip_p_value(d) == pytest.approx(ref_two, abs=1e-12)
        assert p10._exact_paired_sign_flip_pvalue(d) == pytest.approx(ref_two, abs=1e-12)

    bad = np.array([0.1, -0.2, float("nan"), 0.3, 0.05])
    assert math.isnan(abl._exact_paired_sign_flip_pvalues(bad)["two_sided"])
    assert math.isnan(casc._exact_sign_flip_p_value(bad))
    assert math.isnan(p10._exact_paired_sign_flip_pvalue(bad))
    assert casc._exact_sign_flip_p_value(np.array([])) == 1.0
    assert p10._exact_paired_sign_flip_pvalue(np.array([])) == 1.0


def test_json_sha256_reproduces_both_legacy_formulas() -> None:
    payload = {"b": [1, 2.5, "x"], "a": {"z": None, "y": True}, "p": Path("a") / "b"}
    plain = {k: v for k, v in payload.items() if k != "p"}
    compact = hashlib.sha256(json.dumps(plain, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert json_sha256(plain, compact=True) == compact
    spaced = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    assert json_sha256(payload, default=str) == spaced
    assert json_sha256(plain, compact=True) != json_sha256(plain)


def test_visual_fingerprint_functions_keep_their_stored_values() -> None:
    casc = _load_script("run_cascading_exaptation.py")
    args = argparse.Namespace(
        outer_gens=7,
        pop_size=6,
        num_parents=3,
        max_bursts=2,
        burst_gens=4,
        burst_pop=5,
        burst_parents=2,
        burst_threshold=0.01,
        min_burst_gen=1,
        burst_cooldown=2,
        archive_rank_by="u_detail_eot",
        archive_dedup_cos=0.995,
    )
    expected_payload = {
        "schema_version": casc.SEED_SUMMARY_SCHEMA_VERSION,
        "seed": 42,
        "outer_gens": 7,
        "pop_size": 6,
        "num_parents": 3,
        "max_bursts": 2,
        "burst_gens": 4,
        "burst_pop": 5,
        "burst_parents": 2,
        "burst_threshold": 0.01,
        "min_burst_gen": 1,
        "burst_cooldown": 2,
        "archive_rank_by": "u_detail_eot",
        "archive_dedup_cos": 0.995,
    }
    expected = hashlib.sha256(
        json.dumps(expected_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert casc._compute_seed_fingerprint(args, 42) == expected
    args.burst_gens = 5
    assert casc._compute_seed_fingerprint(args, 42) != expected

    sem = _load_script("run_semantic_emergence.py")
    sargs = argparse.Namespace(
        pop_size=6, num_parents=3, generations=4, render_size=32, jitter_views=1,
        lambda_prag=1.5, tau=20.0, top_k_ufr=2, ufr_sweeps=3,
    )
    sem_payload = {
        "seed": 1, "regime_key": "r1", "pop_size": 6, "num_parents": 3, "generations": 4, "render_size": 32,
        "jitter_views": 1, "lambda_prag": 1.5, "tau": 20.0, "top_k_ufr": 2, "ufr_sweeps": 3,
    }
    sem_expected = hashlib.sha256(
        json.dumps(sem_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert sem._compute_run_fingerprint(sargs, 1, "r1") == sem_expected

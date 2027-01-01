"""LLM-package statistics and fingerprint helpers must return what they did before delegating to
``efe_picbreeder.stats`` and ``efe_picbreeder.provenance``."""

from __future__ import annotations

import hashlib
import itertools
import json
import math

import numpy as np
import pytest

from llm_efe_picbreeder.diagnostics.diversity_metrics import exact_sign_flip_pvalue
from llm_efe_picbreeder.diagnostics.ufr_suite import paired_seed_stats
from llm_efe_picbreeder.plasticity.dark_matter_audit import paired_sign_flip_test
from llm_efe_picbreeder.plasticity.p4_runner_core import (
    _VOLATILE_EXPERIMENT_KEYS,
    P4_FINGERPRINT_SCHEMA,
    p4_config_seed_fingerprint,
)


def _reference(d: np.ndarray) -> tuple[float, float, float]:
    """Pre-migration enumeration on the mean statistic: ``(p_two, p_greater, p_less)``."""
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
    rng = np.random.default_rng(11)
    cases = [rng.normal(size=n) for n in range(1, 8) for _ in range(20)]
    cases += [rng.integers(-3, 4, size=n).astype(np.float64) for n in range(2, 7) for _ in range(20)]
    cases += [np.array([0.2, 0.2, 0.2, 0.2, 0.2]), np.array([1.0, -1.0, 2.0, -2.0])]
    return cases


def test_exact_sign_flip_pvalue_matches_reference_in_both_directions() -> None:
    for d in _cases():
        ref_two, ref_gt, ref_lt = _reference(d)
        assert exact_sign_flip_pvalue(d.tolist(), higher_is_better=True) == pytest.approx((ref_two, ref_gt), abs=1e-12)
        assert exact_sign_flip_pvalue(d.tolist(), higher_is_better=False) == pytest.approx((ref_two, ref_lt), abs=1e-12)
    assert all(math.isnan(v) for v in exact_sign_flip_pvalue([0.1, float("nan")]))


def test_paired_sign_flip_test_and_paired_seed_stats_match_reference() -> None:
    rng = np.random.default_rng(3)
    for d in _cases():
        b = rng.normal(size=d.size)
        a = b + d
        dd = a - b  # the difference the helpers actually see, after float rounding
        ref_two, ref_gt, ref_lt = _reference(dd)
        out = paired_sign_flip_test(a.tolist(), b.tolist())
        assert out["p_two_sided"] == pytest.approx(ref_two, abs=1e-12)
        assert out["p_one_sided_a_gt_b"] == pytest.approx(ref_gt, abs=1e-12)
        assert out["p_one_sided_a_lt_b"] == pytest.approx(ref_lt, abs=1e-12)
        assert out["diff_mean"] == pytest.approx(float(dd.mean()))

        hi = paired_seed_stats(a.tolist(), b.tolist(), higher_is_better=True, n_bootstrap=50)
        lo = paired_seed_stats(a.tolist(), b.tolist(), higher_is_better=False, n_bootstrap=50)
        assert (hi.p_two_sided, hi.p_one_sided) == pytest.approx((ref_two, ref_gt), abs=1e-12)
        assert (lo.p_two_sided, lo.p_one_sided) == pytest.approx((ref_two, ref_lt), abs=1e-12)

    nan_out = paired_sign_flip_test([1.0, float("nan")], [0.0, 0.0])
    assert math.isnan(nan_out["p_two_sided"])


def test_p4_fingerprint_keeps_its_stored_value() -> None:
    cfg = {
        "experiment": {"name": "x", "seeds": [1, 2], "num_threads": 4, "lr": 0.5},
        "suite_c1": {"steps": 3},
        "stats": {"alpha": 0.05},
    }
    cfg_eff = {k: v for k, v in cfg.items() if k != "stats"}
    cfg_eff["experiment"] = {k: v for k, v in cfg["experiment"].items() if k not in _VOLATILE_EXPERIMENT_KEYS}
    blob = json.dumps(
        {"schema": P4_FINGERPRINT_SCHEMA, "suite": "C1", "seed": 7, "upstream": "u", "config": cfg_eff},
        sort_keys=True,
        default=str,
    )
    expected = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    assert p4_config_seed_fingerprint(cfg, 7, suite="C1", upstream="u") == expected
    changed = {**cfg, "suite_c1": {"steps": 4}}
    assert p4_config_seed_fingerprint(changed, 7, suite="C1", upstream="u") != expected
    stats_only = {**cfg, "stats": {"alpha": 0.1}}
    assert p4_config_seed_fingerprint(stats_only, 7, suite="C1", upstream="u") == expected


def test_count_distinct_text_clusters_merges_near_duplicates_only() -> None:
    from llm_efe_picbreeder.diagnostics.diversity_metrics import count_distinct_text_clusters

    birds = [
        "River birds migrate south each autumn carrying seeds across the plains.",
        "River birds migrate south each autumn, carrying seeds across the wide plains.",
        "river birds migrate south each autumn carrying small seeds across the plains",
    ]
    other = ["Congress passed a bill regulating internet providers last spring."]
    assert count_distinct_text_clusters(birds) == 1
    assert count_distinct_text_clusters(birds + other) == 2
    assert count_distinct_text_clusters(birds + other, jaccard_threshold=1.0) == 4
    assert count_distinct_text_clusters([]) == 0
    assert count_distinct_text_clusters(["", ""]) == 1

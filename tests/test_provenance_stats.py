"""Tests for the shared provenance and paired-statistics modules."""

from __future__ import annotations

import argparse
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from efe_picbreeder import provenance as pv
from efe_picbreeder import stats as st


@dataclasses.dataclass
class _Cfg:
    pop_size: int = 6
    lr: float = 0.5
    tags: tuple[str, ...] = ("a", "b")


def test_config_hash_ignores_key_order_and_container_type() -> None:
    assert pv.config_hash({"a": 1, "b": [1, 2]}) == pv.config_hash({"b": (1, 2), "a": 1})
    assert pv.config_hash({"a": 1}) != pv.config_hash({"a": 2})
    assert pv.config_hash(_Cfg()) == pv.config_hash({"pop_size": 6, "lr": 0.5, "tags": ["a", "b"]})
    assert pv.config_hash(argparse.Namespace(x=1, p=Path("a/b"))) == pv.config_hash({"x": 1, "p": "a/b"})
    assert pv.config_hash({"v": np.float64(0.25), "n": np.int64(3)}) == pv.config_hash({"v": 0.25, "n": 3})
    assert pv.config_hash({"v": math.nan}) == pv.config_hash({"v": float("nan")})


def test_status_current_stale_legacy_and_reason_names_changed_key() -> None:
    cur = pv.build_provenance({"cfg": _Cfg(), "gens": 4}, commit="c" * 40)
    assert pv.provenance_status(cur, cur)[0] == pv.STATUS_CURRENT
    assert pv.provenance_status(None, cur)[0] == pv.STATUS_LEGACY
    assert pv.provenance_status({"note": "old"}, cur)[0] == pv.STATUS_LEGACY

    changed = pv.build_provenance({"cfg": _Cfg(lr=0.1), "gens": 4}, commit="c" * 40)
    status, reason = pv.provenance_status(changed, cur)
    assert status == pv.STATUS_STALE and "cfg.lr" in reason and "gens" not in reason


def test_commit_and_upstream_changes_make_a_record_stale() -> None:
    base = pv.build_provenance({"g": 1}, commit="a" * 40, upstream={"ckpt": "x"})
    other_commit = pv.build_provenance({"g": 1}, commit="b" * 40, upstream={"ckpt": "x"})
    status, reason = pv.provenance_status(base, other_commit)
    assert status == pv.STATUS_STALE and "git_commit" in reason

    other_up = pv.build_provenance({"g": 1}, commit="a" * 40, upstream={"ckpt": "y"})
    status, reason = pv.provenance_status(base, other_up)
    assert status == pv.STATUS_STALE and "upstream.ckpt" in reason

    loose_a = pv.build_provenance({"g": 1}, commit="a" * 40, include_commit=False)
    loose_b = pv.build_provenance({"g": 1}, commit="b" * 40, include_commit=False)
    assert pv.provenance_status(loose_a, loose_b)[0] == pv.STATUS_CURRENT


def test_sidecar_round_trip_for_directory_and_file(tmp_path: Path) -> None:
    prov = pv.build_provenance({"g": 1}, commit="a" * 40)
    run_dir = tmp_path / "run_seed1"
    run_dir.mkdir()
    assert pv.run_is_reusable(run_dir, prov) == (False, pv.provenance_status(None, prov)[1])
    assert pv.write_provenance(run_dir, prov) == run_dir / "provenance.json"
    assert pv.run_is_reusable(run_dir, prov)[0]
    assert not pv.run_is_reusable(run_dir, pv.build_provenance({"g": 2}, commit="a" * 40))[0]

    result = tmp_path / "burst.pt"
    result.write_bytes(b"\x00\x01")
    assert pv.write_provenance(result, prov) == tmp_path / "burst.pt.provenance.json"
    assert pv.run_is_reusable(result, prov)[0]
    pv.invalidate_provenance(result)
    assert not pv.run_is_reusable(result, prov)[0]
    assert pv.file_sha256(result) == "b413f47d13ee2fe6c845b2ee141af81de858df4ec549a58b7970bb96645bc8d2"


def test_git_commit_of_this_checkout_is_a_hash_or_unknown() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    commit = pv.git_commit(repo_root)
    assert commit == "unknown" or (len(commit) == 40 and all(c in "0123456789abcdef" for c in commit))
    assert pv.git_commit(repo_root / "does_not_exist") == "unknown"


def test_sign_flip_matches_hand_enumeration() -> None:
    res = st.exact_sign_flip_test([1.0, 2.0, 3.0, 4.0, 5.0])
    assert res["p_two_sided"] == pytest.approx(2 / 32)
    assert res["p_one_sided_greater"] == pytest.approx(1 / 32)
    assert res["p_one_sided_less"] == pytest.approx(1.0)
    assert res["min_attainable_p_two_sided"] == pytest.approx(0.0625)
    assert (res["positive"], res["negative"], res["ties"]) == (5, 0, 0)

    # diffs (3, -1, -1): |S| = 1; sign patterns with |S_s| >= 1 are all 8 (sums are odd), so p = 1.
    assert st.exact_sign_flip_test([3.0, -1.0, -1.0])["p_two_sided"] == pytest.approx(1.0)
    # diffs (1, 1, -3): S = -1; the 8 sums are {5, 3, 3, 1, -1, -3, -3, -5}, of which 5 are >= -1.
    assert st.exact_sign_flip_test([1.0, 1.0, -3.0])["p_one_sided_greater"] == pytest.approx(5 / 8)

    # 4 of 5 same sign with the dissenter smallest: sums >= 13 are {15, 13}, so p_one = 2/32.
    res = st.exact_sign_flip_test([5.0, 4.0, 3.0, 2.0, -1.0])
    assert res["p_one_sided_greater"] == pytest.approx(2 / 32)
    assert res["p_two_sided"] == pytest.approx(4 / 32)


def test_sign_flip_rejects_non_finite_and_empty() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        st.exact_sign_flip_test([0.1, -0.2, float("nan"), 0.3, 0.05])
    with pytest.raises(ValueError, match="non-finite"):
        st.paired_comparison([1.0, float("inf")], [0.0, 0.0])
    with pytest.raises(ValueError, match="empty"):
        st.exact_sign_flip_test([])
    with pytest.raises(ValueError, match="not paired"):
        st.paired_comparison([1.0, 2.0], [1.0])


def test_all_zero_differences_give_p_one_and_floor_one() -> None:
    res = st.exact_sign_flip_test([0.0, 0.0, 0.0])
    assert res["p_two_sided"] == 1.0 and res["ties"] == 3
    assert res["min_attainable_p_two_sided"] == 1.0


def test_paired_t_interval_against_closed_form() -> None:
    d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lo, hi = st.paired_t_interval(d)
    half = 2.7764451051977987 * d.std(ddof=1) / math.sqrt(5)  # t_{4, 0.975}
    assert lo == pytest.approx(3.0 - half) and hi == pytest.approx(3.0 + half)
    assert all(math.isnan(v) for v in st.paired_t_interval([1.0]))


def test_paired_t_interval_coverage_is_nominal_at_n5() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(4000, 5))
    excluded = 0
    for row in samples:
        lo, hi = st.paired_t_interval(row)
        excluded += int(lo > 0.0 or hi < 0.0)
    assert 0.035 <= excluded / 4000 <= 0.065


def test_paired_comparison_direction_and_fields() -> None:
    a, b = [0.9, 0.8, 0.7, 0.6, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5]
    hi = st.paired_comparison(a, b, higher_is_better=True)
    assert (hi["a_wins"], hi["b_wins"], hi["ties"]) == (4, 0, 1)
    assert hi["p_one_sided_a_better"] == pytest.approx(1 / 16)
    assert hi["min_attainable_p_two_sided"] == pytest.approx(2 / 16)
    assert hi["ci_method"] == "paired_t" and hi["sd_a"] == pytest.approx(np.std(a, ddof=1))

    lo = st.paired_comparison(a, b, higher_is_better=False)
    assert (lo["a_wins"], lo["b_wins"]) == (0, 4)
    assert lo["p_one_sided_a_better"] == pytest.approx(1.0)


def test_holm_adjust_matches_definition() -> None:
    adj = st.holm_adjust({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == pytest.approx(0.03)
    assert adj["z"] == pytest.approx(0.06)
    assert adj["y"] == pytest.approx(0.06)
    assert st.holm_adjust({"a": 0.03125, "b": 0.03125})["a"] == pytest.approx(0.0625)
    assert st.holm_adjust({}) == {}
    with pytest.raises(ValueError):
        st.holm_adjust({"a": float("nan")})


def test_lift_over_base_flags_an_arm_that_did_not_move() -> None:
    inert = st.lift_over_base([0.2227] * 4, 0.2227)
    assert inert["mean_lift"] == 0.0 and inert["seeds_above_base"] == 0 and inert["p_two_sided"] == 1.0
    moved = st.lift_over_base([0.40, 0.38, 0.41, 0.39, 0.42], [0.22, 0.23, 0.22, 0.24, 0.22])
    assert moved["seeds_above_base"] == 5 and moved["p_two_sided"] == pytest.approx(0.0625)
    assert moved["ci_low"] > 0.0


def test_late_revisit_rate_single_space_counts_only_old_near_duplicates() -> None:
    import torch

    from efe_picbreeder.diagnostics.metrics import late_revisit_rate_single_space

    e = torch.eye(6)
    # gen 0: e0, e1. gen 5: e0 again (revisit of a gen-0 winner) and e2 (new). gen 6: e2 (gap 1 only), e3.
    embs = torch.stack([e[0], e[1], e[0], e[2], e[2], e[3]])
    gens = [0, 0, 5, 5, 6, 6]
    # start_gen=5, gap=5: gen 5 -> 1 of 2 revisits; gen 6 -> archive older than gen 1 is {e0, e1}, 0 of 2.
    assert late_revisit_rate_single_space(embs, gens, start_gen=5, min_gen_gap=5) == pytest.approx(0.25)
    # gap=1: gen 6 now sees gen-5 e2, so 1 of 2 there as well.
    assert late_revisit_rate_single_space(embs, gens, start_gen=5, min_gen_gap=1) == pytest.approx(0.5)
    assert late_revisit_rate_single_space(embs, gens, start_gen=50, min_gen_gap=5) == 0.0
    with pytest.raises(ValueError):
        late_revisit_rate_single_space(embs, gens[:-1])

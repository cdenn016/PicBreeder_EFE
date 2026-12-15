"""Paired small-sample statistics shared by every experiment script.

The experiments compare arms on a handful of matched seeds. This module gives one implementation
of the exact sign-flip test, a paired t interval, a Holm correction, and lift over an unedited
baseline. Non-finite inputs raise: a NaN metric must never be turned into a p-value.

No percentile bootstrap is provided. On five paired differences its nominal 95% interval excludes
zero in about 16% of null samples, so it is not a valid inferential device at these sample sizes.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as _sps

MAX_EXACT_N = 20


def _as_finite_1d(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        bad = [int(i) for i in np.flatnonzero(~np.isfinite(arr))]
        raise ValueError(f"{name} has non-finite entries at indices {bad}; drop the pair from both arms explicitly")
    return arr


def sample_sd(values: Sequence[float] | np.ndarray) -> float:
    """Sample standard deviation (``ddof=1``); 0.0 for a single value."""
    arr = _as_finite_1d(values, "values")
    return float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def min_attainable_p(n: int, *, two_sided: bool = True) -> float:
    r"""Smallest p-value an exact sign-flip test on ``n`` nonzero differences can return.

    One-sided the floor is $2^{-n}$ and two-sided $2^{1-n}$, so $n=5$ gives 0.03125 and 0.0625.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    return float(min(1.0, (2.0 if two_sided else 1.0) / (2.0**n)))


def sign_flip_pvalues(diffs: Sequence[float] | np.ndarray, *, rel_tol: float = 1e-12) -> tuple[float, float, float]:
    r"""Exact sign-flip p-values ``(p_two_sided, p_one_sided_greater, p_one_sided_less)``.

    The statistic is $S = \sum_i d_i$. All $2^n$ sign assignments $s$ are enumerated and
    $p_{\text{two}} = 2^{-n}\,\#\{s : |S_s| \ge |S_{\text{obs}}|\}$, with
    $p_{>} = 2^{-n}\,\#\{s : S_s \ge S_{\text{obs}}\}$ and $p_{<}$ defined symmetrically.
    Sums within ``rel_tol * sum|d|`` of the observed one count as extreme, a tolerance relative to the
    scale of the differences so that the test is invariant to rescaling ``diffs``. This is the
    single enumeration every script-level helper delegates to.

    Raises:
        ValueError: on empty or non-finite input, or ``n > 20``.
    """
    d = _as_finite_1d(diffs, "diffs")
    n = int(d.size)
    if n > MAX_EXACT_N:
        raise ValueError(f"exact enumeration supports n <= {MAX_EXACT_N}; got {n}")
    s_obs = float(d.sum())
    tol = rel_tol * float(np.abs(d).sum())  # scale-relative; 0 for an all-zero vector, where 0 >= 0 holds
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)), dtype=np.float64)  # (2^n, n)
    s_perm = signs @ d  # (2^n,)
    total = float(s_perm.size)
    return (
        float(np.count_nonzero(np.abs(s_perm) >= abs(s_obs) - tol) / total),
        float(np.count_nonzero(s_perm >= s_obs - tol) / total),
        float(np.count_nonzero(s_perm <= s_obs + tol) / total),
    )


def exact_sign_flip_test(diffs: Sequence[float] | np.ndarray, *, rel_tol: float = 1e-12) -> dict[str, Any]:
    r"""Exact paired sign-flip (randomization) test of $H_0$: differences are symmetric about 0.

    Wraps :func:`sign_flip_pvalues` and adds the sample size, sign counts and the smallest
    p-value the test could have returned.

    Raises:
        ValueError: on empty or non-finite input, or ``n > 20``.
    """
    d = _as_finite_1d(diffs, "diffs")
    n = int(d.size)
    p_two, p_gt, p_lt = sign_flip_pvalues(d, rel_tol=rel_tol)
    n_nonzero = int(np.count_nonzero(d))
    return {
        "n": n,
        "n_nonzero": n_nonzero,
        "statistic_sum": float(d.sum()),
        "mean_diff": float(d.mean()),
        "p_two_sided": p_two,
        "p_one_sided_greater": p_gt,
        "p_one_sided_less": p_lt,
        "min_attainable_p_two_sided": min_attainable_p(max(n_nonzero, 1), two_sided=True),
        "positive": int(np.count_nonzero(d > 0)),
        "negative": int(np.count_nonzero(d < 0)),
        "ties": int(n - n_nonzero),
    }


def paired_t_interval(diffs: Sequence[float] | np.ndarray, *, confidence: float = 0.95) -> tuple[float, float]:
    r"""Student-t interval for the mean paired difference, $\bar d \pm t_{n-1,\,1-\alpha/2}\, s_d/\sqrt{n}$.

    Returns ``(nan, nan)`` for ``n < 2``. Exact under normal differences, unlike the percentile
    bootstrap, whose coverage at $n=5$ is far below nominal.
    """
    d = _as_finite_1d(diffs, "diffs")
    n = int(d.size)
    if n < 2:
        return (math.nan, math.nan)
    half = float(_sps.t.ppf(0.5 + confidence / 2.0, df=n - 1)) * float(d.std(ddof=1)) / math.sqrt(n)
    mean = float(d.mean())
    return (mean - half, mean + half)


def paired_comparison(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compare arm ``a`` with arm ``b`` on matched seeds.

    ``diff = a - b``. ``a_wins`` counts seeds where ``a`` is strictly better in the direction given
    by ``higher_is_better``. The dict carries ``n`` and the attainable p-value floor so that a
    reader can see when a test could not have rejected.
    """
    xa = _as_finite_1d(a, "a")
    xb = _as_finite_1d(b, "b")
    if xa.size != xb.size:
        raise ValueError(f"arms are not paired: len(a)={xa.size}, len(b)={xb.size}")
    d = xa - xb
    test = exact_sign_flip_test(d)
    lo, hi = paired_t_interval(d, confidence=confidence)
    better = d > 0 if higher_is_better else d < 0
    worse = d < 0 if higher_is_better else d > 0
    return {
        "n": int(d.size),
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "sd_a": sample_sd(xa),
        "sd_b": sample_sd(xb),
        "mean_diff": float(d.mean()),
        "sd_diff": sample_sd(d),
        "a_wins": int(np.count_nonzero(better)),
        "b_wins": int(np.count_nonzero(worse)),
        "ties": int(np.count_nonzero(d == 0)),
        "higher_is_better": bool(higher_is_better),
        "p_two_sided": test["p_two_sided"],
        "p_one_sided_a_better": test["p_one_sided_greater"] if higher_is_better else test["p_one_sided_less"],
        "min_attainable_p_two_sided": test["min_attainable_p_two_sided"],
        "ci_method": "paired_t",
        "ci_confidence": float(confidence),
        "ci_low": lo,
        "ci_high": hi,
    }


def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    r"""Holm step-down adjusted p-values for a family of tests.

    With sorted $p_{(1)} \le \dots \le p_{(m)}$, the adjusted value is
    $\tilde p_{(k)} = \max_{j \le k} \min\{1, (m - j + 1)\, p_{(j)}\}$ (Holm 1979).
    """
    if not pvalues:
        return {}
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    for name, p in items:
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"p-value for {name!r} is not in [0, 1]: {p}")
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for j, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - j) * float(p)))
        out[name] = running
    return out


def lift_over_base(arm: Sequence[float] | np.ndarray, base: Sequence[float] | np.ndarray | float) -> dict[str, Any]:
    """Per-seed lift of an arm over the unedited baseline, with a paired test against zero lift.

    ``base`` may be a scalar (a deterministic baseline shared by all seeds) or per-seed values.
    Reporting this beside every arm shows when an intervention has not moved the model.
    """
    xa = _as_finite_1d(arm, "arm")
    xb = np.full_like(xa, float(base)) if np.isscalar(base) else _as_finite_1d(base, "base")
    cmp = paired_comparison(xa, xb, higher_is_better=True)
    return {
        "n": cmp["n"],
        "mean_arm": cmp["mean_a"],
        "mean_base": cmp["mean_b"],
        "mean_lift": cmp["mean_diff"],
        "sd_lift": cmp["sd_diff"],
        "seeds_above_base": cmp["a_wins"],
        "p_two_sided": cmp["p_two_sided"],
        "ci_low": cmp["ci_low"],
        "ci_high": cmp["ci_high"],
    }

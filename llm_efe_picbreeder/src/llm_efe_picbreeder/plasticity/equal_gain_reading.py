r"""Readings of a training curve at a given held-out gain (experiment 3 of ``docs/hypotheses_2026-12-21_protocols.md``).

A curve is a list of snapshots with a lift (nats) and a value: the change $K$ on the T0 prompts or the norm of the
edit. ``read_at`` is the registered rule, ``read_power`` the second reading; ``scripts/analyze_p4_equal_gain.py``
and ``scripts/run_p4_stopped_stream.py`` use them from here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

SMALL_GAIN = 0.05  # nats; second reading: below it a measured gain does not fix the exponent of the next interval


@dataclass(frozen=True)
class Reading:
    ln_kl: float
    test_lift: float
    before_first: bool  # the level is passed before the first snapshot


def read_at(level: float, lift: Sequence[float], kl: Sequence[float], test: Sequence[float]) -> Reading:
    """Value of the curve where the lift first reaches ``level > 0``; see the module docstring."""
    if any(k is None or not (math.isfinite(k) and k > 0.0) for k in kl):
        raise ValueError(f"a T0 KL is zero or missing, which is an error and not a number: {list(kl)}")
    i = next((j for j, x in enumerate(lift) if x >= level), None)
    if i is None:
        raise ValueError(f"the curve never reaches {level}")
    if i == 0:
        f = level / lift[0]
        return Reading(math.log(kl[0]) + 2.0 * math.log(f), f * test[0], bool(level < lift[0]))
    f = (level - lift[i - 1]) / (lift[i] - lift[i - 1])
    lo, hi = math.log(kl[i - 1]), math.log(kl[i])
    return Reading(lo + f * (hi - lo), test[i - 1] + f * (test[i] - test[i - 1]), False)


def first_crossing(level: float, lift: Sequence[float]) -> int:
    """Index of the first snapshot whose lift reaches ``level``."""
    i = next((j for j, x in enumerate(lift) if x >= level), None)
    if i is None:
        raise ValueError(f"the curve never reaches {level}")
    return i


def read_power(level: float, lift: Sequence[float], values: Sequence[float], exponent: float) -> tuple[float, bool]:
    r"""$\ln v$ where the lift first reaches ``level > 0``, and whether the law of small edits was used for it.

    Between two snapshots $v$ is a power of the lift through both points. Where the earlier lift is below
    ``SMALL_GAIN`` or there is no earlier snapshot, $v \propto \mathrm{lift}^{p}$ with ``exponent`` $p$: to leading
    order the lift and the norm of a small edit are linear in its size (norm: $p = 1$) and the KL is quadratic ($p = 2$).
    """
    i = first_crossing(level, lift)
    if i == 0 or lift[i - 1] < SMALL_GAIN:
        return math.log(values[i]) + exponent * math.log(level / lift[i]), True
    share = math.log(level / lift[i - 1]) / math.log(lift[i] / lift[i - 1])
    return math.log(values[i - 1]) + share * math.log(values[i] / values[i - 1]), False

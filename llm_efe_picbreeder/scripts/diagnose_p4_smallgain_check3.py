r"""Why check 3 of experiment E2 failed: the test lifts at the snapshots that are read differ (described).

Written after the outcome of E2. It reads the stored units and changes nothing. For each pair of arms it splits the
difference of the test lifts at the read snapshots into the difference of the matching lifts there (each arm is read at
its first snapshot above the level, so the two need not be equal) and the difference between the two arms of test lift
minus matching lift. Means over the 18 task groups.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p4_equal_gain as base  # noqa: E402
import analyze_p4_equal_gain_smallgain as sg  # noqa: E402

Curves = dict[str, dict[base.Key, base.Curve]]


def split(curves: Curves, a: str, b: str, levels: Sequence[float]) -> dict[str, float]:
    """Mean over the task groups of the matching gap, the test gap and test minus matching of each arm at ``levels``."""
    fields = ("matching_gap", "test_gap", "a_test_minus_matching", "b_test_minus_matching")
    rows: dict[str, dict[base.Key, dict]] = {n: {} for n in fields}
    for k in (k for k in curves[a] if k in curves[b]):
        ca, cb = curves[a][k], curves[b][k]
        l_star = min(max(ca["lift"]), max(cb["lift"]))
        if l_star < base.MIN_GAIN:
            continue
        sums = dict.fromkeys(fields, 0.0)
        for f in levels:
            i, j = base.first_crossing(f * l_star, ca["lift"]), base.first_crossing(f * l_star, cb["lift"])
            sums["matching_gap"] += ca["lift"][i] - cb["lift"][j]
            sums["test_gap"] += ca["test"][i] - cb["test"][j]
            sums["a_test_minus_matching"] += ca["test"][i] - ca["lift"][i]
            sums["b_test_minus_matching"] += cb["test"][j] - cb["lift"][j]
        for n in fields:
            rows[n][k] = {"entered": True, "x": sums[n] / len(levels)}
    means = {n: base.cluster_means(rows[n], "x") for n in fields}
    return {n: sum(v.values()) / len(v) for n, v in means.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=sg.DEFAULT_CONFIGS)
    args = ap.parse_args(argv)
    curves: Curves = {}
    for path in args.configs:
        cfg = sg.run.load_config(path)
        m = sg.model_of(cfg)
        out_dir = sg.core._resolve_data_path(cfg, cfg["experiment"]["output_root"])
        rows, absent = base.load_units(cfg, out_dir, arms=sg.ARMS, seeds=[int(s) for s in cfg["experiment"]["seeds"]])
        if absent:
            raise SystemExit(f"{len(absent)} units missing, first: {absent[0]}")
        for u, r in rows.items():
            if u.kind == "train":
                curves.setdefault(u.arm, {})[(m, u.seed, u.suite, u.step)] = base.curve_of(r)
    for a, b in sg.PAIRS:
        for name, levels in (("small gains", sg.SMALL), *((f"{f:.0%}", (f,)) for f in sg.LEVELS)):
            r = split(curves, a, b, levels)
            print(
                f"{a}/{b} {name}: matching gap {r['matching_gap']:+.3f}, test gap {r['test_gap']:+.3f}, "
                f"test minus matching {r['a_test_minus_matching']:+.3f} and {r['b_test_minus_matching']:+.3f}"
            )


if __name__ == "__main__":
    main()

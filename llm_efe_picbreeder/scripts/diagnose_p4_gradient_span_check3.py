r"""Why check 3 of experiment E7 failed: the two spans differ in test lift at equal matching lift (described).

Written after the outcome of E7. It reads the stored units and changes nothing. The readings of the primary pair are
interpolated to the same lift on the matching prompts, so that a gap in test lift between the arms is a gap in how much
of the matching lift reaches the test prompts. It prints, over the 18 task groups, the test lift minus the level read for
each arm, by level and by model, and then the primary ratio read a second way, at equal lift on the test prompts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p4_equal_gain as base  # noqa: E402
import analyze_p4_equal_gain_followups as fu  # noqa: E402

Curves = dict[str, dict[base.Key, base.Curve]]
GRAD, ATTR = "span64_grad", fu.ATTR


def group_mean(values: dict[base.Key, float], model: str | None = None) -> tuple[float, list[float]]:
    """Mean over the task groups of ``values``, each group the mean of what it holds, and the group means."""
    pairs = {k: {"entered": True, "x": v} for k, v in values.items()}
    means = list(base.cluster_means(pairs, "x", model).values())
    return sum(means) / len(means), means


def transfer(curves: Curves, levels: tuple[float, ...]) -> dict[str, dict[base.Key, float]]:
    """Test lift minus the level read, per arm and task, at ``levels`` of the common matching gain."""
    out: dict[str, dict[base.Key, float]] = {GRAD: {}, ATTR: {}}
    for key in (k for k in curves[GRAD] if k in curves[ATTR]):
        a, b = curves[GRAD][key], curves[ATTR][key]
        common = min(max(a["lift"]), max(b["lift"]))
        if common < base.MIN_GAIN:
            continue
        for arm, c in ((GRAD, a), (ATTR, b)):
            read = [base.read_at(f * common, c["lift"], c["kl"], c["test"]).test_lift - f * common for f in levels]
            out[arm][key] = sum(read) / len(read)
    return out


def at_equal_test_gain(curves: Curves, *, linear: bool = False) -> dict[base.Key, float]:
    r"""$\ln K_{grad} - \ln K_{attr}$ over the four levels of the common gain measured on the test prompts.

    Between snapshots the change is a power of the gain, as in the primary reading. ``linear`` takes $\ln K$ as linear
    in the gain instead, the rule that the editing paper rejects and by which the values were first printed.
    """
    out: dict[base.Key, float] = {}
    for key in (k for k in curves[GRAD] if k in curves[ATTR]):
        a, b = curves[GRAD][key], curves[ATTR][key]
        common = min(max(a["test"]), max(b["test"]))
        if common < base.MIN_GAIN:
            continue

        def _ln_kl(c: base.Curve, level: float) -> float:
            if linear:
                return base.read_at(level, c["test"], c["kl"], c["lift"]).ln_kl
            return base.read_power(level, c["test"], c["kl"], 2.0)[0]

        diffs = [_ln_kl(a, f * common) - _ln_kl(b, f * common) for f in base.LEVELS]
        out[key] = sum(diffs) / len(diffs)
    return out


def load_curves() -> Curves:
    curves: Curves = {}
    for m in fu.MODELS:
        cfg_dir = Path(__file__).resolve().parents[1] / "configs"
        new = fu.run.load_config(str(cfg_dir / f"p4_equal_gain_gradient_span_{m}.yaml"))
        attr = fu.run.load_config(str(cfg_dir / f"p4_equal_gain_attribution_{m}.yaml"))
        for cfg, arm in ((new, GRAD), (attr, ATTR)):
            out_dir = fu.core._resolve_data_path(cfg, cfg["experiment"]["output_root"])
            rows, absent = base.load_units(cfg, out_dir, arms=[arm])
            if absent:
                raise SystemExit(f"{len(absent)} units missing, first: {absent[0]}")
            for u, r in rows.items():
                if u.kind == "train":
                    curves.setdefault(u.arm, {})[(m, u.seed, u.suite, u.step)] = base.curve_of(r)
    return curves


def main() -> None:
    curves = load_curves()
    for name, levels in (("four levels", base.LEVELS), *((f"{f:.0%}", (f,)) for f in base.LEVELS)):
        t = transfer(curves, levels)
        for model in (None, *fu.MODELS):
            a, b = group_mean(t[GRAD], model)[0], group_mean(t[ATTR], model)[0]
            print(f"{name}, {model or 'both models'}: test lift minus matching lift, {GRAD} {a:+.3f}, {ATTR} {b:+.3f}, "
                  f"difference {a - b:+.3f}")
    for linear, rule in ((False, "power of the gain"), (True, "ln KL linear in the gain, as first printed")):
        ratios = at_equal_test_gain(curves, linear=linear)
        for model in (None, *fu.MODELS):
            _, means = group_mean(ratios, model)
            r = base.infer(means, 1.0)
            lo, hi = r["ci95"]
            print(f"{GRAD}/{ATTR} at equal test lift, {rule}, {model or 'both models'}: ratio {r['ratio']:.2f}, "
                  f"95% CI [{lo:.2f}, {hi:.2f}], {r['n_clusters']} clusters")


if __name__ == "__main__":
    main()

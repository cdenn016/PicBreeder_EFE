r"""Analysis of experiment E2: confined and unconfined edits at small gains, with nothing interpolated.

The reading rule, written before the run, is ``docs/reading-rules_2026-12-28_e2.md``. The run is experiment 3 with
one tenth of the rate of the edits, 140 and 112 steps and dense snapshots, so that every edit passes through small
gains in several snapshots.

For two arms on one task, model and seed let $L^*$ be the lower of their best lifts on the matching prompts. Each arm
is read at its first snapshot whose lift reaches $f L^*$, and $d_f = \ln K_a - \ln K_b$ is the log ratio of the
changes $K$ on the T0 prompts at the two snapshots. The primary ratio is $\exp$ of the mean of $d_{0.25}$ and
$d_{0.5}$, ``free_r4`` over ``span64_attr``, over 18 task groups: refuted if the upper 95% limit lies below 2,
supported if the lower limit lies above 2, undecided otherwise.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # before torch and NumPy are imported

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p4_equal_gain as base  # noqa: E402
import run_p4_equal_gain as run  # noqa: E402

import torch  # noqa: E402

from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

FREE, ACTIVATION, ATTRIBUTED = "free_r4", "span64", "span64_attr"
ARMS = (FREE, ACTIVATION, ATTRIBUTED)
PRIMARY = (FREE, ATTRIBUTED)
PAIRS = (PRIMARY, (FREE, ACTIVATION), (ACTIVATION, ATTRIBUTED))
LEVELS = base.LEVELS
SMALL = (0.25, 0.50)  # the levels of the primary ratio
MODELS = base.MODELS
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_smallgain_{m}.yaml" for m in MODELS]
DEFAULT_OUT = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_smallgain"
MAX_OVERSHOOT = 1.5  # median gain at the snapshot that is read, over the level
MIN_GROUPS = 14
MARGIN = base.MARGIN
OWN_FILES = {"analysis.json", "P4_SMALLGAIN_REPORT.md", "smallgain_pairs.csv"}

Key = base.Key


def model_of(cfg: dict[str, Any]) -> str:
    return str(cfg["experiment"]["name"]).removeprefix(f"{run.EXPERIMENT}_").removeprefix("smallgain_")


def read_pair(a: base.Curve, b: base.Curve) -> dict[str, Any]:
    """The log ratio of ``a`` to ``b`` at every level, the overshoot of each arm and the difference of the test lifts."""
    l_star = min(max(a["lift"]), max(b["lift"]))
    out: dict[str, Any] = {"l_star": l_star, "entered": bool(l_star >= base.MIN_GAIN)}
    if not out["entered"]:
        return out
    d, over_a, over_b, test = {}, {}, {}, {}
    for f in LEVELS:
        level = f * l_star
        i, j = base.first_crossing(level, a["lift"]), base.first_crossing(level, b["lift"])
        d[f] = math.log(a["kl"][i] / b["kl"][j])
        over_a[f], over_b[f] = a["lift"][i] / level, b["lift"][j] / level
        test[f] = a["test"][i] - b["test"][j]
    out.update(d=d, over_a=over_a, over_b=over_b, test=test)
    return out


def median(values: Sequence[float]) -> float | None:
    s = sorted(values)
    return None if not s else 0.5 * (s[(len(s) - 1) // 2] + s[len(s) // 2])


def reading(
    curves: dict[str, dict[Key, base.Curve]],
    a: str,
    b: str,
    levels: Sequence[float],
    models: Sequence[str] = MODELS,
    *,
    without: Sequence[tuple[str, int]] = (),
) -> dict[str, Any]:
    """Ratio of ``a`` to ``b`` over the task groups at the mean of ``levels``, with overshoot and test-lift gap."""
    keys = [k for k in curves.get(a, {}) if k in curves.get(b, {}) and k[0] in models and (k[2], k[3]) not in without]
    pairs = {k: read_pair(curves[a][k], curves[b][k]) for k in keys}
    mean = lambda p, name: sum(p[name][f] for f in levels) / len(levels)  # noqa: E731
    rows = {k: {"entered": p["entered"], "x": mean(p, "d") if p["entered"] else None} for k, p in pairs.items()}
    gaps = {k: {"entered": p["entered"], "x": mean(p, "test") if p["entered"] else None} for k, p in pairs.items()}
    means = base.cluster_means(rows, "x")
    gap = list(base.cluster_means(gaps, "x").values())
    entered = [p for p in pairs.values() if p["entered"]]
    return {
        **base.infer(list(means.values()), MARGIN),
        "n_pairs": len(entered),
        "n_below_one": sum(v < 0 for v in means.values()),
        "clusters": {c: math.exp(v) for c, v in means.items()},
        "overshoot_a": median([p["over_a"][f] for p in entered for f in levels]),
        "overshoot_b": median([p["over_b"][f] for p in entered for f in levels]),
        "test_gap": sum(gap) / len(gap) if gap else None,
    }


def verdict(res: dict[str, Any], failed: Sequence[str] = ()) -> tuple[str, list[str]]:
    """The case of the primary ratio, and the reasons for which it is not read (empty if it is).

    An overshoot of the first arm (unconfined) raises the ratio, so it bars a support verdict only; an overshoot of
    the second arm (confined) lowers it and bars a refutation only.
    """
    if res["n_clusters"] < MIN_GROUPS:
        return "undecided", []
    case = base.decide(res["ci95"], MARGIN)
    barred = list(failed)
    if case == "supported" and res["overshoot_a"] > MAX_OVERSHOOT:
        barred.append(f"the unconfined edit is read {res['overshoot_a']:.2f} times above the level")
    if case == "refuted" and res["overshoot_b"] > MAX_OVERSHOOT:
        barred.append(f"the confined edit is read {res['overshoot_b']:.2f} times above the level")
    return case, barred


def _show(res: dict[str, Any]) -> str:
    over = "" if res["overshoot_a"] is None else f", overshoot {res['overshoot_a']:.2f} and {res['overshoot_b']:.2f}"
    return f"{base._fmt(res)}, below one in {res['n_below_one']}{over}"


def analyze(cfgs: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    models = [model_of(c) for c in cfgs]
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    rows: dict[str, dict[run.Unit, dict[str, Any]]] = {}
    absent: list[str] = []
    for m, cfg in zip(models, cfgs):
        seeds = [int(s) for s in cfg["experiment"]["seeds"]]
        rows[m], missing = base.load_units(cfg, core._resolve_data_path(cfg, cfg["experiment"]["output_root"]), arms=ARMS, seeds=seeds)
        absent += [f"{m}: {x}" for x in missing]

    say("## Checks")
    failed: list[str] = []
    complete = not absent and sorted(models) == sorted(MODELS)
    say(f"Check 1, all units present: {base._mark(complete)} ({len(absent)} absent, models {', '.join(models)})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if not complete:
        failed.append("units missing")

    mismatched, n_compared = [], 0
    for m in models:
        for u, r in rows[m].items():
            if u.kind != "train" or u.arm != ATTRIBUTED:
                continue
            other = rows[m].get(run.Unit("train", u.suite, u.step, u.seed, ACTIVATION))
            n_compared += 1
            if other is None or other["read_init_sha256"] != r["read_init_sha256"]:
                mismatched.append(f"{m}/{u.stem}")
    ok = n_compared > 0 and not mismatched
    say(f"Check 2, the two spans start from one read matrix: {base._mark(ok)} ({n_compared} comparisons, {len(mismatched)} differ)")
    if not ok:
        failed.append("read matrices differ")

    curves: dict[str, dict[Key, base.Curve]] = {}
    for m in models:
        for u, r in rows[m].items():
            if u.kind != "train":
                continue
            c = base.curve_of(r)
            if any(k is None or k <= 0.0 for k in c["kl"]):
                raise SystemExit(f"{m}/{u.stem}: a T0 KL is zero or missing, which is an error and not a number")
            curves.setdefault(u.arm, {})[(m, u.seed, u.suite, u.step)] = c

    primary = reading(curves, *PRIMARY, SMALL, models)
    gap_ok = primary["test_gap"] is not None and abs(primary["test_gap"]) <= base.TEST_LIFT_TOLERANCE
    say(
        "Check 3, test lift at the snapshots that are read agrees within 0.1 nats: "
        f"{base._mark(gap_ok)} (mean gap {'none' if primary['test_gap'] is None else format(primary['test_gap'], '+.3f')})"
    )
    if not gap_ok:
        failed.append("test lift does not agree")
    say(
        f"Check 4, the snapshots that are read exceed the level by at most {MAX_OVERSHOOT} times in the median: "
        f"unconfined {primary['overshoot_a']}, attributed span {primary['overshoot_b']}"
    )
    say(f"Check 5, at least {MIN_GROUPS} of 18 task groups enter: {base._mark(primary['n_clusters'] >= MIN_GROUPS)} ({primary['n_clusters']} groups)")

    case, barred = verdict(primary, failed)
    say()
    say("## Outcome")
    flag = base._flag(barred)
    say(f"PRIMARY: claim (attributed span protects at least twofold at small gains) {case}: {FREE}/{ATTRIBUTED} {base._fmt(primary)}{flag}")

    say()
    say("## Second readings, described")
    second: dict[str, Any] = {}
    for a, b in PAIRS:
        name = f"{a}/{b}"
        second[name] = {
            "small_gains": reading(curves, a, b, SMALL, models),
            "four_levels": reading(curves, a, b, LEVELS, models),
            "by_level": {f"{f:g}": reading(curves, a, b, (f,), models) for f in LEVELS},
            "by_model_small_gains": {m: reading(curves, a, b, SMALL, [m]) for m in models},
            "without_fixed_format_small_gains": reading(curves, a, b, SMALL, models, without=tuple(base.FIXED_FORMAT)),
            "power_of_the_gain": base.second_reading(curves, a, b, models),
        }
        r = second[name]
        say(f"{name}, small gains: {_show(r['small_gains'])}")
        say(f"  four levels: {_show(r['four_levels'])}")
        for f, v in r["by_level"].items():
            say(f"  at {float(f):.0%} of the common gain: {_show(v)}")
        for m, v in r["by_model_small_gains"].items():
            say(f"  {m}, small gains: {_show(v)}")
        say(f"  without the fixed-format tasks, small gains: {_show(r['without_fixed_format_small_gains'])}")
        say(f"  with the change interpolated as a power of the gain, four levels: {base._fmt(r['power_of_the_gain']['equal_gain'])}")
        say(f"  with interpolation, at 25% of the common gain: {base._fmt(r['power_of_the_gain']['equal_gain_by_level']['0.25'])}")
    gains = {arm: base.gains_of_arm(curves[arm]) for arm in ARMS}
    for arm, g in gains.items():
        say(f"{arm}: best gain {g['best_lift']:+.3f} nats at step {g['median_step_of_best']:g} in the median, after the last step {g['last_lift']:+.3f}")
    routed: dict[str, dict[str, float]] = {}
    for m in models:
        for u, r in rows[m].items():
            if u.kind == "routed":
                s = r["routed"]["summary"]
                routed[f"{m} {u.arm}"] = {k: s[k] for k in ("final_forget_kl_t0_t5", "t6_wiki_kl", "t0_final_top1", "t0_top1")}
                say(f"behind the router after T6, {m} {u.arm}: KL on T0 to T5 {s['final_forget_kl_t0_t5']:.4f}, WikiText-2 KL {s['t6_wiki_kl']:.5f}")

    result = {
        "experiment": "p4_equal_gain_smallgain",
        "failed_checks": failed,
        "not_read": barred,
        "primary": {**primary, "verdict": case},
        "second_readings": second,
        "gains": gains,
        "routed": routed,
    }
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "P4_SMALLGAIN_REPORT.md").write_text(f"# Confined and unconfined edits at small gains (E2)\n\n{body}\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data-root", default=None, help="folder to which the relative result folders refer instead of this checkout")
    ap.add_argument("--overwrite", action="store_true", help="replace the analysis that --out already holds")
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfgs = [run.load_config(c) for c in args.configs]
    if args.data_root is not None:
        for c in cfgs:
            c["experiment"]["data_root"] = str(Path(args.data_root).resolve())
    out = core._resolve_data_path(cfgs[0], args.out)
    own = {core._resolve_data_path(c, c["experiment"]["output_root"]).resolve() for c in cfgs}
    foreign = [p.name for p in out.iterdir() if (p.name not in OWN_FILES if p.is_file() else p.resolve() not in own)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    if (out / "analysis.json").exists() and not args.overwrite:
        raise SystemExit(f"{core._repo_rel_posix(out)} already holds an analysis; give another --out, or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    analyze(cfgs, out)


if __name__ == "__main__":
    main()

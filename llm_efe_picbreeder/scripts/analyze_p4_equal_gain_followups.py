r"""Analysis of experiments E7 and E8: a span without a dictionary, and spans of other sizes, at equal gain.

The reading rules, written before the runs, are ``docs/reading-rules_2026-12-30_e7.md`` and ``..._e8.md``. The new
units are compared with the stored units of experiment E1 (``span64_attr``) and of experiment 3 (``free_r4`` and
``span64``), after six units each of ``span64_attr`` and ``free_r4`` per model have been computed again and found to
return the stored values. Ratios of the change $K$ on the T0 prompts are read at equal gain as in E1
(``analyze_p4_equal_gain.second_reading``) over 18 task groups.

E7: ``span64_grad`` over ``span64_attr``, above one where the SAE span changes less. Refuted (by a factor of at least
1.25) if the upper 95% limit lies below 1.25, else supported if the lower limit lies above 1, else undecided.

E8: ``free_r4`` over each of ``span16_attr``, ``span256_attr`` and ``span1024_attr``. Refuted (at least twofold
protection) if the upper 95% limit lies below 2, supported if the lower limit lies above 2, else undecided.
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
import analyze_p4_equal_gain_attribution as e1  # noqa: E402
import analyze_p4_equal_gain_span_controls as e6  # noqa: E402
import run_p4_equal_gain as run  # noqa: E402

import torch  # noqa: E402

from efe_picbreeder.stats import holm_adjust  # noqa: E402
from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

ATTR, FREE, ACTIVATION = e1.NEW, e1.FREE, e1.ACTIVATION
MODELS = base.MODELS
MIN_GROUPS = e1.MIN_GROUPS
ARMS: dict[str, tuple[str, ...]] = {"e7": ("span64_grad",), "e8": ("span16_attr", "span256_attr", "span1024_attr")}
NAMES = {
    "span64_grad": "span of gradient directions",
    "span16_attr": "span of 16 atoms",
    "span256_attr": "span of 256 atoms",
    "span1024_attr": "span of 1024 atoms",
}
TAGS = {"e7": "gradient_span", "e8": "span_size"}
TITLES = {"e7": "A span of gradient directions at equal gain (E7)", "e8": "The size of the span at equal gain (E8)"}
DEFAULT_CHECK = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_followups_check"


def default_out(experiment: str) -> str:
    return f"llm_efe_picbreeder/outputs/paper4/p4_equal_gain_{TAGS[experiment]}"


def report_name(experiment: str) -> str:
    return f"{experiment.upper()}_REPORT.md"


def model_of(cfg: dict[str, Any]) -> str:
    name = str(cfg["experiment"]["name"]).removeprefix(f"{run.EXPERIMENT}_")
    return name.removeprefix("gradient_span_").removeprefix("span_size_")


def never_gains(curves: dict[base.Key, base.Curve]) -> int:
    """Number of task, model and seed combinations in which no snapshot reaches a lift of 0.1 nats."""
    return sum(max(c["lift"]) < base.MIN_GAIN for c in curves.values())


def analyze(experiment: str, cfgs: Sequence[dict[str, Any]], attr_cfgs: Sequence[dict[str, Any]],
            stored_cfgs: Sequence[dict[str, Any]], check_root: Path, out: Path) -> dict[str, Any]:
    arms = ARMS[experiment]
    comparator = ATTR if experiment == "e7" else FREE  # the arm each new arm is read against
    models = [model_of(c) for c in cfgs]
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    rows: dict[str, dict[str, dict[run.Unit, dict[str, Any]]]] = {}
    absent: list[str] = []
    for m, cfg, attr, stored in zip(models, cfgs, attr_cfgs, stored_cfgs):
        e1.check_same_settings(cfg, stored)
        e1.check_same_settings(attr, stored)
        new_rows, missing_new = base.load_units(cfg, core._resolve_data_path(cfg, cfg["experiment"]["output_root"]), arms=arms)
        attr_rows, missing_attr = base.load_units(attr, core._resolve_data_path(attr, attr["experiment"]["output_root"]), arms=[ATTR])
        old_rows, missing_old = base.load_units(stored, core._resolve_data_path(stored, stored["experiment"]["output_root"]),
                                                arms=[ACTIVATION, FREE])
        again_attr, missing_a = base.load_units(attr, check_root / m, arms=[ATTR], seeds=[42], suites=["c1"])
        again_free, missing_f = base.load_units(stored, check_root / m, arms=[FREE], seeds=[42], suites=["c1"])
        rows[m] = {"new": new_rows, "attr": attr_rows, "stored": old_rows, "again": {**again_attr, **again_free}}
        absent += missing_new + missing_attr + missing_old + [f"check: {x}" for x in missing_a + missing_f]

    say("## Checks")
    failed: list[str] = []
    complete = not absent and sorted(models) == sorted(MODELS)
    say(f"Check 0, new, stored and recomputed units complete: {base._mark(complete)} ({len(absent)} absent, models {', '.join(models)})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if not complete:
        failed.append("units missing")

    worst: dict[str, float] = {}
    for m in models:
        for u, r in rows[m]["again"].items():
            if u.kind == "train":
                old = rows[m]["attr" if u.arm == ATTR else "stored"].get(u)
                worst[f"{m}/{u.stem}"] = math.inf if old is None else e1.rows_agree(r, old)
    ok = bool(worst) and max(worst.values()) <= e1.CHECK_TOLERANCE
    say(f"Check 1, recomputed stored units return the stored lifts and KLs: {base._mark(ok)} "
        f"({len(worst)} units, largest relative difference {max(worst.values(), default=math.nan):.2e})")
    if not ok:
        failed.append("stored units are not reproduced")

    mismatched: list[str] = []
    compared = 0
    short: list[str] = []
    for m in models:
        for u, r in rows[m]["new"].items():
            if u.kind != "train":
                continue
            other = rows[m]["attr"].get(run.Unit("train", u.suite, u.step, u.seed, ATTR))
            compared += 1
            if other is None or other["read_init_sha256"] != r["read_init_sha256"]:
                mismatched.append(f"{m}/{u.stem}")
            elif u.arm == "span64_grad" and r["n_parameters"] != other["n_parameters"]:
                short.append(f"{m}/{u.stem}")
    ok = compared > 0 and not mismatched
    say(f"Check 2, the new arms start from the read matrix of the attributed span: {base._mark(ok)} ({compared} comparisons, {len(mismatched)} differ)")
    if not ok:
        failed.append("read matrices differ")
    if experiment == "e7":
        say(f"Described: units of the gradient span with fewer than 64 directions: {len(short)}")

    curves: dict[str, dict[base.Key, base.Curve]] = {}
    for m in models:
        for source in ("new", "attr", "stored"):
            for u, r in rows[m][source].items():
                if u.kind != "train":
                    continue
                c = base.curve_of(r)
                if any(k is None or k <= 0.0 for k in c["kl"]):
                    raise SystemExit(f"{m}/{u.stem}: a T0 KL is zero or missing, which is an error and not a number")
                curves.setdefault(u.arm, {})[(m, u.seed, u.suite, u.step)] = c

    readings: dict[str, dict[str, Any]] = {}
    own_failed: dict[str, list[str]] = {}
    for arm in arms:
        here: list[str] = []
        a, b = (arm, ATTR) if experiment == "e7" else (FREE, arm)
        pairs = base.compare_arms(curves, a, b)
        gaps = list(base.cluster_means(pairs, "test_lift_gap").values())
        gap = sum(gaps) / len(gaps) if gaps else None
        ok = gap is not None and abs(gap) <= base.TEST_LIFT_TOLERANCE
        say(f"Check 3 for the {NAMES[arm]}, test lift at the matched readings agrees with {comparator} within 0.1 nats: "
            f"{base._mark(ok)} (mean gap {'none' if gap is None else f'{gap:+.3f}'})")
        if not ok:
            here.append("test lift does not agree")
        full = base.second_reading(curves, a, b, models)
        groups = full["equal_gain"]["n_clusters"]
        say(f"Check 4 for the {NAMES[arm]}, at least {MIN_GROUPS} of 18 task groups enter: {base._mark(groups >= MIN_GROUPS)} ({groups} groups)")
        if groups < MIN_GROUPS:
            here.append("too few task groups")
        readings[arm] = full
        own_failed[arm] = here

    say()
    say("## Outcome")
    primary_key = "equal_gain" if experiment == "e7" else "equal_gain_against_2"
    p = holm_adjust({arm: readings[arm][primary_key]["p_two_sided"] for arm in arms
                     if readings[arm][primary_key]["p_two_sided"] is not None})

    def case(ci95: Sequence[float] | None) -> str:
        return e6.decide(ci95) if experiment == "e7" else base.decide(ci95, base.MARGIN)

    verdicts: dict[str, str] = {}
    for arm in arms:
        primary = readings[arm][primary_key]
        blocked = failed + [x for x in own_failed[arm] if x != "too few task groups"]
        if blocked:
            verdicts[arm] = "not read: a check failed"
        elif "too few task groups" in own_failed[arm]:
            verdicts[arm] = "undecided"
        else:
            verdicts[arm] = case(primary["ci95"])
        holm = f", Holm over {len(arms)} {p[arm]:.6f}" if len(arms) > 1 and arm in p else ""
        claim = ("the attributed SAE span changes less at equal gain" if experiment == "e7"
                 else f"the {NAMES[arm]} protects at least twofold at equal gain")
        ratio = f"{arm}/{ATTR}" if experiment == "e7" else f"{FREE}/{arm}"
        say(f"PRIMARY, {NAMES[arm]}: claim ({claim}) {verdicts[arm]}: {ratio} {base._fmt(primary)}{holm}")
        whole = readings[arm]["whole_steps_by_level"]["1"]
        agrees = whole["ci95"] is not None and case(whole["ci95"]) == verdicts[arm]
        say(f"  the reading without interpolation at the whole common gain {'gives the same case' if agrees else 'does not give the same case'}: "
            f"{base._fmt(whole)}")

    say()
    say("## Second readings, described")
    beside: dict[str, Any] = {}
    for arm in arms:
        if experiment == "e7":
            for line in e1.reading_lines(readings[arm], f"{arm}/{ATTR} (above one: the SAE span changes less)"):
                say(line)
            pairs_beside = {f"{FREE}/{arm}": (FREE, arm), f"{ACTIVATION}/{arm}": (ACTIVATION, arm)}
        else:
            for line in e1.reading_lines(readings[arm], f"{FREE}/{arm} (above one: the span changes less)"):
                say(line)
            pairs_beside = {f"{arm}/{ATTR}": (arm, ATTR)}
        for label, (a, b) in pairs_beside.items():
            beside[label] = base.second_reading(curves, a, b, models)
            say(f"{label}, equal gain: {base._fmt(beside[label]['equal_gain'])}")
    if experiment == "e8":
        beside[f"{FREE}/{ATTR}"] = base.second_reading(curves, FREE, ATTR, models)
        say(f"Stored comparison of E1 computed again, {FREE}/{ATTR}: {base._fmt(beside[f'{FREE}/{ATTR}']['equal_gain'])}")
    gains, never = {}, {}
    for arm in (*arms, ATTR, ACTIVATION, FREE):
        gains[arm], never[arm] = base.gains_of_arm(curves[arm]), never_gains(curves[arm])
        g = gains[arm]
        say(f"{arm}: best gain {g['best_lift']:+.3f} nats at step {g['median_step_of_best']:g} in the median, after the last step "
            f"{g['last_lift']:+.3f}; never gains 0.1 nats on {never[arm]} of {len(curves[arm])}")

    result = {"experiment": f"p4_equal_gain_{TAGS[experiment]}", "failed_checks": failed, "failed_checks_by_arm": own_failed,
              "absent": absent, "reproduction_relative_difference": worst, "verdicts": verdicts, "readings": readings,
              "beside": beside, "holm_p": p, "gains": gains, "never_gains": never, "short_spans": short}
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / report_name(experiment)).write_text(f"# {TITLES[experiment]}\n\n{body}\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=tuple(ARMS))
    ap.add_argument("--check-root", default=DEFAULT_CHECK)
    ap.add_argument("--out", default=None, help="default: the output folder of the experiment")
    ap.add_argument("--data-root", default=None, help="folder to which the relative result folders refer instead of this checkout")
    ap.add_argument("--overwrite", action="store_true", help="replace the analysis that --out already holds")
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    tag = TAGS[args.experiment]
    cfgs = [run.load_config(f"llm_efe_picbreeder/configs/p4_equal_gain_{tag}_{m}.yaml") for m in MODELS]
    attr = [run.load_config(c) for c in e6.DEFAULT_ATTR_CONFIGS]
    stored = [run.load_config(c) for c in e6.DEFAULT_STORED_CONFIGS]
    if args.data_root is not None:
        for c in [*cfgs, *attr, *stored]:
            c["experiment"]["data_root"] = str(Path(args.data_root).resolve())
    out = core._resolve_data_path(cfgs[0], args.out or default_out(args.experiment))
    own = {core._resolve_data_path(c, c["experiment"]["output_root"]).resolve() for c in cfgs}
    own_files = {"analysis.json", report_name(args.experiment)}
    foreign = [p.name for p in out.iterdir() if (p.name not in own_files if p.is_file() else p.resolve() not in own)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    if (out / "analysis.json").exists() and not args.overwrite:
        raise SystemExit(f"{core._repo_rel_posix(out)} already holds an analysis; give another --out, or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    analyze(args.experiment, cfgs, attr, stored, core._resolve_data_path(cfgs[0], args.check_root), out)


if __name__ == "__main__":
    main()

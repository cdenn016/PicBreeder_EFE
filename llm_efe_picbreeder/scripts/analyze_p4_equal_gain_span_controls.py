r"""Analysis of experiment E6: spans without SAE atoms against the span of attributed SAE atoms at equal gain.

The reading rule, written before the run, is ``docs/reading-rules_2026-12-30_e6.md``. The new units (arms
``span64_pca_attr`` and ``span64_rand``) are compared with the stored units of experiment E1 (``span64_attr``), after a
few of them have been computed again and found to return the stored values, and described beside the stored units of
experiment 3 (``span64`` and ``free_r4``).

For each new arm the change $K$ on the T0 prompts is read against that of ``span64_attr`` at equal gain as in E1
(``analyze_p4_equal_gain.second_reading``). The ratio new over attributed, above one where the SAE span changes less,
is read over 18 task groups: refuted (the SAE atoms change less by a factor of at least 1.25) if the upper 95% limit
lies below 1.25, else supported (they change less) if the lower limit lies above 1, else undecided.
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
import run_p4_equal_gain as run  # noqa: E402

import torch  # noqa: E402

from efe_picbreeder.stats import holm_adjust  # noqa: E402
from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

PCA, RAND, ATTR = "span64_pca_attr", "span64_rand", "span64_attr"
NEW_ARMS = (PCA, RAND)
NAMES = {PCA: "principal-component span", RAND: "random span"}
MODELS = base.MODELS
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_span_controls_{m}.yaml" for m in MODELS]
DEFAULT_ATTR_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_attribution_{m}.yaml" for m in MODELS]
DEFAULT_STORED_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_{m}.yaml" for m in MODELS]
DEFAULT_OUT = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_span_controls"
DEFAULT_CHECK = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_span_controls_check"
WORTH = 1.25  # an advantage of the SAE atoms smaller than this factor is refuted
MIN_GROUPS = e1.MIN_GROUPS
OWN_FILES = {"analysis.json", "E6_REPORT.md"}


def model_of(cfg: dict[str, Any]) -> str:
    return str(cfg["experiment"]["name"]).removeprefix(f"{run.EXPERIMENT}_").removeprefix("span_controls_")


def decide(ci95: Sequence[float] | None) -> str:
    """The reading of one ratio new over attributed, its cases in order."""
    if ci95 is None:
        return "undecided"
    if ci95[1] < WORTH:
        return "refuted"
    return "supported" if ci95[0] > 1.0 else "undecided"


def analyze(cfgs: Sequence[dict[str, Any]], attr_cfgs: Sequence[dict[str, Any]], stored_cfgs: Sequence[dict[str, Any]],
            check_root: Path, out: Path) -> dict[str, Any]:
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
        new_rows, missing_new = base.load_units(cfg, core._resolve_data_path(cfg, cfg["experiment"]["output_root"]), arms=NEW_ARMS)
        attr_rows, missing_attr = base.load_units(attr, core._resolve_data_path(attr, attr["experiment"]["output_root"]), arms=[ATTR])
        old_rows, missing_old = base.load_units(stored, core._resolve_data_path(stored, stored["experiment"]["output_root"]),
                                                arms=[e1.ACTIVATION, e1.FREE])
        again, missing_again = base.load_units(attr, check_root / m, arms=[ATTR], seeds=[42], suites=["c1"])
        rows[m] = {"new": new_rows, "attr": attr_rows, "stored": old_rows, "again": again}
        absent += missing_new + missing_attr + missing_old + [f"check: {x}" for x in missing_again]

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
                old = rows[m]["attr"].get(u)
                worst[f"{m}/{u.stem}"] = math.inf if old is None else e1.rows_agree(r, old)
    ok = bool(worst) and max(worst.values()) <= e1.CHECK_TOLERANCE
    say(f"Check 1, recomputed units of E1 return the stored lifts and KLs: {base._mark(ok)} "
        f"({len(worst)} units, largest relative difference {max(worst.values(), default=math.nan):.2e})")
    if not ok:
        failed.append("stored units are not reproduced")

    mismatched: list[str] = []
    compared = 0
    for m in models:
        for u, r in rows[m]["new"].items():
            if u.kind != "train":
                continue
            other = rows[m]["attr"].get(run.Unit("train", u.suite, u.step, u.seed, ATTR))
            compared += 1
            if other is None or other["read_init_sha256"] != r["read_init_sha256"]:
                mismatched.append(f"{m}/{u.stem}")
    ok = compared > 0 and not mismatched
    say(f"Check 2, the new arms start from the read matrix of the attributed span: {base._mark(ok)} ({compared} comparisons, {len(mismatched)} differ)")
    if not ok:
        failed.append("read matrices differ")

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
    for arm in NEW_ARMS:
        here: list[str] = []
        pairs = base.compare_arms(curves, arm, ATTR)
        gaps = list(base.cluster_means(pairs, "test_lift_gap").values())
        gap = sum(gaps) / len(gaps) if gaps else None
        ok = gap is not None and abs(gap) <= base.TEST_LIFT_TOLERANCE
        say(f"Check 3 for the {NAMES[arm]}, test lift at the matched readings agrees within 0.1 nats: {base._mark(ok)} "
            f"(mean gap {'none' if gap is None else f'{gap:+.3f}'})")
        if not ok:
            here.append("test lift does not agree")
        full = base.second_reading(curves, arm, ATTR, models)
        groups = full["equal_gain"]["n_clusters"]
        say(f"Check 4 for the {NAMES[arm]}, at least {MIN_GROUPS} of 18 task groups enter: {base._mark(groups >= MIN_GROUPS)} ({groups} groups)")
        if groups < MIN_GROUPS:
            here.append("too few task groups")
        readings[arm] = full
        own_failed[arm] = here

    say()
    say("## Outcome")
    p = holm_adjust({arm: readings[arm]["equal_gain"]["p_two_sided"] for arm in NEW_ARMS
                     if readings[arm]["equal_gain"]["p_two_sided"] is not None})
    verdicts: dict[str, str] = {}
    for arm in NEW_ARMS:
        primary = readings[arm]["equal_gain"]
        blocked = failed + [x for x in own_failed[arm] if x != "too few task groups"]
        if blocked:
            verdicts[arm] = "not read: a check failed"
        elif "too few task groups" in own_failed[arm]:
            verdicts[arm] = "undecided"
        else:
            verdicts[arm] = decide(primary["ci95"])
        holm = f", Holm over two {p[arm]:.6f}" if arm in p else ""
        say(f"PRIMARY, {NAMES[arm]}: claim (the attributed SAE span changes less at equal gain) {verdicts[arm]}: "
            f"{arm}/{ATTR} {base._fmt(primary)}{holm}")
        whole = readings[arm]["whole_steps_by_level"]["1"]
        agrees = whole["ci95"] is not None and decide(whole["ci95"]) == verdicts[arm]
        say(f"  the reading without interpolation at the whole common gain {'gives the same case' if agrees else 'does not give the same case'}: "
            f"{base._fmt(whole)}")

    say()
    say("## Second readings, described")
    between = base.second_reading(curves, RAND, PCA, models)
    for arm in NEW_ARMS:
        for line in e1.reading_lines(readings[arm], f"{arm}/{ATTR} (above one: the SAE span changes less)"):
            say(line)
    say(f"{RAND}/{PCA}, equal gain: {base._fmt(between['equal_gain'])}")
    beside: dict[str, Any] = {}
    for arm in NEW_ARMS:
        free = base.second_reading(curves, e1.FREE, arm, models)
        act = base.second_reading(curves, e1.ACTIVATION, arm, models)
        beside[arm] = {f"{e1.FREE}/{arm}": free, f"{e1.ACTIVATION}/{arm}": act}
        say(f"{e1.FREE}/{arm}, equal gain: {base._fmt(free['equal_gain'])}")
        say(f"{e1.ACTIVATION}/{arm}, equal gain: {base._fmt(act['equal_gain'])}")
    gains = {arm: base.gains_of_arm(curves[arm]) for arm in (PCA, RAND, ATTR, e1.ACTIVATION, e1.FREE) if arm in curves}
    for arm, g in gains.items():
        say(f"{arm}: best gain {g['best_lift']:+.3f} nats at step {g['median_step_of_best']:g} in the median, after the last step {g['last_lift']:+.3f}")

    result = {"experiment": "p4_equal_gain_span_controls", "failed_checks": failed, "failed_checks_by_arm": own_failed,
              "absent": absent, "reproduction_relative_difference": worst, "verdicts": verdicts,
              "readings": readings, f"{RAND}/{PCA}": between, "beside": beside, "holm_p": p, "gains": gains}
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "E6_REPORT.md").write_text(f"# Spans without SAE atoms at equal gain (E6)\n\n{body}\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--attr-configs", nargs="+", default=DEFAULT_ATTR_CONFIGS)
    ap.add_argument("--stored-configs", nargs="+", default=DEFAULT_STORED_CONFIGS)
    ap.add_argument("--check-root", default=DEFAULT_CHECK)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data-root", default=None, help="folder to which the relative result folders refer instead of this checkout")
    ap.add_argument("--overwrite", action="store_true", help="replace the analysis that --out already holds")
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfgs, attr, stored = ([run.load_config(c) for c in group] for group in (args.configs, args.attr_configs, args.stored_configs))
    if args.data_root is not None:
        for c in [*cfgs, *attr, *stored]:
            c["experiment"]["data_root"] = str(Path(args.data_root).resolve())
    out = core._resolve_data_path(cfgs[0], args.out)
    own = {core._resolve_data_path(c, c["experiment"]["output_root"]).resolve() for c in cfgs}
    foreign = [q.name for q in out.iterdir() if (q.name not in OWN_FILES if q.is_file() else q.resolve() not in own)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    if (out / "analysis.json").exists() and not args.overwrite:
        raise SystemExit(f"{core._repo_rel_posix(out)} already holds an analysis; give another --out, or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    analyze(cfgs, attr, stored, core._resolve_data_path(cfgs[0], args.check_root), out)


if __name__ == "__main__":
    main()

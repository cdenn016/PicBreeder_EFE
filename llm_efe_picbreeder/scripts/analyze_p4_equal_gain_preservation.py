r"""Analysis of experiment E3: both edits trained with a loss that preserves off-topic outputs, compared at equal gain.

The reading rule, written before the run, is ``docs/reading-rules_2026-12-29_e3.md``. The new units (arms
``free_r4_pres`` and ``span64_attr_pres``) are compared with each other and with the stored units without that loss
(``free_r4`` of experiment 3, ``span64_attr`` of experiment E1), after a few stored units have been computed again
and found to return the stored values.

For two arms on one task, model and seed the change $K$ on the T0 prompts is compared at 25, 50, 75 and 100% of the
lower of their best lifts on the matching prompts, $K$ being a power of the lift between two snapshots and
proportional to its square below the first one (``analyze_p4_equal_gain.second_reading``). The primary ratio is
``free_r4_pres`` over ``span64_attr_pres`` over 18 task groups, refuted if the upper 95% limit lies below 2,
supported if the lower limit lies above 2, undecided otherwise.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # before torch and NumPy are imported

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p4_equal_gain as base  # noqa: E402
import analyze_p4_equal_gain_attribution as att  # noqa: E402
import run_p4_equal_gain as run  # noqa: E402

import torch  # noqa: E402

from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

FREE, SPAN = "free_r4_pres", "span64_attr_pres"  # trained with the preservation loss
STORED_OF = {FREE: "free_r4", SPAN: "span64_attr"}  # the same arm without it
MODELS = base.MODELS
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_preservation_{m}.yaml" for m in MODELS]
DEFAULT_FREE_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_{m}.yaml" for m in MODELS]
DEFAULT_SPAN_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_attribution_{m}.yaml" for m in MODELS]
DEFAULT_OUT = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_preservation"
DEFAULT_CHECK = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_preservation_check"
CHECK_TOLERANCE = att.CHECK_TOLERANCE
MIN_GROUPS = att.MIN_GROUPS
MARGIN = base.MARGIN
OWN_FILES = {"analysis.json", "P4_PRESERVATION_REPORT.md"}

Key = base.Key


def model_of(cfg: dict[str, Any]) -> str:
    name = str(cfg["experiment"]["name"]).removeprefix(f"{run.EXPERIMENT}_")
    return name.removeprefix("preservation_").removeprefix("attribution_")


def check_same_settings(new: dict[str, Any], stored: dict[str, Any]) -> None:
    """The new run has to differ from a stored one in the arms and in the weight of the preservation loss only."""
    eg = {k: v for k, v in new["equal_gain"].items() if k != "preservation_weight"}
    att.check_same_settings({**new, "equal_gain": eg}, stored)


def ratio(curves: dict[str, dict[Key, base.Curve]], a: str, b: str, models: Sequence[str]) -> dict[str, Any]:
    """Change of ``a`` over change of ``b`` at equal gain over the task groups, with its verdict against 2."""
    out = base.second_reading(curves, a, b, models)["equal_gain_against_2"]
    if out["n_clusters"] < MIN_GROUPS:
        return {**out, "verdict": "undecided", "too_few_groups": True}
    return {**out, "verdict": base.decide(out["ci95"], MARGIN), "too_few_groups": False}


def preservation_summary(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Medians over units of the preservation loss: at the first step, and the mean of the last three steps."""
    first = [float(r["preservation_losses"][0]) for r in rows]
    last = [sum(r["preservation_losses"][-3:]) / len(r["preservation_losses"][-3:]) for r in rows]
    return {"units": len(rows), "median_first": statistics.median(first), "median_last3": statistics.median(last)}


def analyze(
    cfgs: Sequence[dict[str, Any]],
    free_cfgs: Sequence[dict[str, Any]],
    span_cfgs: Sequence[dict[str, Any]],
    check_root: Path,
    out: Path,
) -> dict[str, Any]:
    models = [model_of(c) for c in cfgs]
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    rows: dict[str, dict[str, dict[run.Unit, dict[str, Any]]]] = {}
    folders: dict[str, dict[str, Path]] = {}
    absent: list[str] = []
    for m, cfg, free_cfg, span_cfg in zip(models, cfgs, free_cfgs, span_cfgs):
        check_same_settings(cfg, free_cfg)
        check_same_settings(cfg, span_cfg)
        new_dir = core._resolve_data_path(cfg, cfg["experiment"]["output_root"])
        rows[m] = {"new": {}, "stored": {}, "again": {}}
        folders[m] = {"new": new_dir}
        new_rows, missing = base.load_units(cfg, new_dir, arms=[FREE, SPAN])
        rows[m]["new"] = new_rows
        absent += missing
        for arm, stored_cfg in ((STORED_OF[FREE], free_cfg), (STORED_OF[SPAN], span_cfg)):
            old_dir = core._resolve_data_path(stored_cfg, stored_cfg["experiment"]["output_root"])
            folders[m][arm] = old_dir
            old_rows, missing_old = base.load_units(stored_cfg, old_dir, arms=[arm])
            again, missing_again = base.load_units(stored_cfg, check_root / m, arms=[arm], seeds=[42], suites=["c1"])
            rows[m]["stored"].update(old_rows)
            rows[m]["again"].update(again)
            absent += missing_old + [f"check: {x}" for x in missing_again]

    say("## Checks")
    failed: list[str] = []
    complete = not absent and sorted(models) == sorted(MODELS)
    say(f"Check 1, new, stored and recomputed units complete: {base._mark(complete)} ({len(absent)} absent, models {', '.join(models)})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if not complete:
        failed.append("units missing")

    worst: dict[str, float] = {}
    for m in models:
        for u, r in rows[m]["again"].items():
            if u.kind == "train":
                old = rows[m]["stored"].get(u)
                worst[f"{m}/{u.stem}"] = math.inf if old is None else att.rows_agree(r, old)
    ok = bool(worst) and max(worst.values()) <= CHECK_TOLERANCE
    say(
        f"Check 2, recomputed stored units return the stored lifts and KLs: {base._mark(ok)} "
        f"({len(worst)} units, largest relative difference {max(worst.values(), default=math.nan):.2e})"
    )
    if not ok:
        failed.append("stored units are not reproduced")

    mismatched: list[str] = []
    n_compared = 0
    for m in models:
        for u, r in rows[m]["new"].items():
            if u.kind != "train":
                continue
            stored = rows[m]["stored"].get(run.Unit("train", u.suite, u.step, u.seed, STORED_OF[u.arm]))
            n_compared += 1
            if stored is None or stored["read_init_sha256"] != r["read_init_sha256"]:
                mismatched.append(f"{m}/{u.stem}: read matrix")
            elif abs(float(stored["losses"][0]) - float(r["losses"][0])) > CHECK_TOLERANCE * abs(float(stored["losses"][0])):
                mismatched.append(f"{m}/{u.stem}: task loss of the first step")
            if u.arm == FREE and u.seed != 42:  # at seed 42 the two families keep their registered module seeds
                other = rows[m]["new"].get(run.Unit("train", u.suite, u.step, u.seed, SPAN))
                n_compared += 1
                if other is None or other["read_init_sha256"] != r["read_init_sha256"]:
                    mismatched.append(f"{m}/{u.stem}: read matrix against {SPAN}")
    ok = n_compared > 0 and not mismatched
    say(
        f"Check 3, each new unit starts from the read matrix and the first task loss of its stored counterpart: {base._mark(ok)} "
        f"({n_compared} comparisons, {len(mismatched)} differ)"
    )
    for x in mismatched[:10]:
        say(f"  differs: {x}")
    if not ok:
        failed.append("starting points differ")

    curves: dict[str, dict[Key, base.Curve]] = {}
    for m in models:
        for source in ("new", "stored"):
            for u, r in rows[m][source].items():
                if u.kind != "train":
                    continue
                c = base.curve_of(r)
                if any(k is None or k <= 0.0 for k in c["kl"]):
                    raise SystemExit(f"{m}/{u.stem}: a T0 KL is zero or missing, which is an error and not a number")
                curves.setdefault(u.arm, {})[(m, u.seed, u.suite, u.step)] = c

    pairs = base.compare_arms(curves, FREE, SPAN)
    gaps = list(base.cluster_means(pairs, "test_lift_gap").values())
    gap = sum(gaps) / len(gaps) if gaps else None
    ok = gap is not None and abs(gap) <= base.TEST_LIFT_TOLERANCE
    say(f"Check 4, test lift at the matched readings agrees within 0.1 nats: {base._mark(ok)} (mean gap {'none' if gap is None else f'{gap:+.3f}'})")
    if not ok:
        failed.append("test lift does not agree")

    primary = ratio(curves, FREE, SPAN, models)
    say(f"Check 5, at least {MIN_GROUPS} of 18 task groups enter: {base._mark(not primary['too_few_groups'])} ({primary['n_clusters']} groups)")
    if primary["too_few_groups"]:
        failed.append("too few task groups")

    say()
    say("## Outcome")
    flag = base._flag(failed)
    say(
        f"PRIMARY: claim (attributed span protects at least twofold at equal gain when both edits preserve off-topic outputs) "
        f"{primary['verdict']}: {FREE}/{SPAN} {base._fmt(primary)}{flag}"
    )
    full = base.second_reading(curves, FREE, SPAN, models)
    whole = full["whole_steps_by_level"]["1"]
    agrees = whole["ci95"] is not None and base.decide(whole["ci95"], MARGIN) == primary["verdict"]
    say(
        f"  the reading without interpolation at the whole common gain {'gives the same verdict' if agrees else 'does not give the same verdict'}: "
        f"{base._fmt(whole)}{flag}"
    )

    say()
    say("## Second readings, described")
    for line in att.reading_lines(full, f"{FREE}/{SPAN}"):
        say(line)
    effects: dict[str, dict[str, Any]] = {}
    for arm in (FREE, SPAN):
        old = STORED_OF[arm]
        effects[arm] = base.second_reading(curves, old, arm, models)
        for line in att.reading_lines(effects[arm], f"{old}/{arm} (above one: the preservation loss lowers the change)"):
            say(line)
    across = base.second_reading(curves, STORED_OF[SPAN], FREE, models)
    for line in att.reading_lines(across, f"{STORED_OF[SPAN]}/{FREE} (above one: the preservation loss does more than the span)"):
        say(line)
    fixed = base.second_reading(curves, FREE, SPAN, models, without=base.FIXED_FORMAT)["equal_gain"]
    say(f"{FREE}/{SPAN} without the five fixed-format tasks: {base._fmt(fixed)}")
    stored_pair = base.second_reading(curves, STORED_OF[FREE], STORED_OF[SPAN], models)["equal_gain"]
    say(f"Stored comparison without the loss computed again, {STORED_OF[FREE]}/{STORED_OF[SPAN]}: {base._fmt(stored_pair)}")
    gains = {arm: base.gains_of_arm(curves[arm]) for arm in (FREE, SPAN, STORED_OF[FREE], STORED_OF[SPAN])}
    for arm, g in gains.items():
        say(f"{arm}: best gain {g['best_lift']:+.3f} nats at step {g['median_step_of_best']:g} in the median, after the last step {g['last_lift']:+.3f}")
    preserved: dict[str, dict[str, float]] = {}
    for m in models:
        for arm in (FREE, SPAN):
            here = [r for u, r in rows[m]["new"].items() if u.kind == "train" and u.arm == arm]
            if here:
                preserved[f"{m} {arm}"] = s = preservation_summary(here)
                say(f"preservation loss, {m} {arm}: first step {s['median_first']:.2e}, last three steps {s['median_last3']:.4f} (medians over {s['units']} units)")
    routed: dict[str, dict[str, float]] = {}
    for m in models:
        for source in ("new", "stored"):
            for u, r in rows[m][source].items():
                if u.kind == "routed":
                    s = r["routed"]["summary"]
                    routed[f"{m} {u.arm}"] = {k: s[k] for k in ("final_forget_kl_t0_t5", "t6_wiki_kl", "t0_final_top1", "t0_top1")}
                    say(f"behind the router after T6, {m} {u.arm}: KL on T0 to T5 {s['final_forget_kl_t0_t5']:.4f}, WikiText-2 KL {s['t6_wiki_kl']:.5f}, top-1 on T0 {s['t0_final_top1']:.4f}")

    result = {
        "experiment": "p4_equal_gain_preservation",
        "failed_checks": failed,
        "absent": absent,
        "reproduction_relative_difference": worst,
        "primary": primary,
        "primary_without_interpolation": whole,
        "second_reading": {
            f"{FREE}/{SPAN}": full,
            **{f"{STORED_OF[a]}/{a}": effects[a] for a in (FREE, SPAN)},
            f"{STORED_OF[SPAN]}/{FREE}": across,
        },
        "gains": gains,
        "preservation_loss": preserved,
        "routed": routed,
    }
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "P4_PRESERVATION_REPORT.md").write_text(f"# Both edits with a preservation loss at equal gain (E3)\n\n{body}\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--free-configs", nargs="+", default=DEFAULT_FREE_CONFIGS, help="configs of the stored unconfined edit")
    ap.add_argument("--span-configs", nargs="+", default=DEFAULT_SPAN_CONFIGS, help="configs of the stored attributed span")
    ap.add_argument("--check-root", default=DEFAULT_CHECK)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data-root", default=None, help="folder to which the relative result folders refer instead of this checkout")
    ap.add_argument("--overwrite", action="store_true", help="replace the analysis that --out already holds")
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfgs, free, span = ([run.load_config(c) for c in paths] for paths in (args.configs, args.free_configs, args.span_configs))
    if args.data_root is not None:
        for c in [*cfgs, *free, *span]:
            c["experiment"]["data_root"] = str(Path(args.data_root).resolve())
    out = core._resolve_data_path(cfgs[0], args.out)
    own = {core._resolve_data_path(c, c["experiment"]["output_root"]).resolve() for c in cfgs}
    foreign = [p.name for p in out.iterdir() if (p.name not in OWN_FILES if p.is_file() else p.resolve() not in own)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    if (out / "analysis.json").exists() and not args.overwrite:
        raise SystemExit(f"{core._repo_rel_posix(out)} already holds an analysis; give another --out, or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    analyze(cfgs, free, span, core._resolve_data_path(cfgs[0], args.check_root), out)


if __name__ == "__main__":
    main()

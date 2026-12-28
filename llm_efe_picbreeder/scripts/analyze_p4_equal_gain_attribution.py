r"""Analysis of experiment E1: atoms chosen by gradient attribution against the unconfined edit at equal gain.

The reading rule, written before the run, is ``docs/reading-rules_2026-12-28_e1.md``. The new units (arm
``span64_attr``) are compared with the stored units of experiment 3 (``free_r4`` and ``span64``), after a few stored
units have been computed again and found to return the stored values.

For two arms on one task, model and seed the change $K$ on the T0 prompts is compared at 25, 50, 75 and 100% of the
lower of their best lifts on the matching prompts, $K$ being a power of the lift between two snapshots and
proportional to its square below the first one (``analyze_p4_equal_gain.second_reading``). The primary ratio is
``free_r4`` over ``span64_attr`` over 18 task groups, refuted if the upper 95% limit lies below 2, supported if the
lower limit lies above 2, undecided otherwise.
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

NEW, FREE, ACTIVATION = "span64_attr", "free_r4", "span64"
MODELS = base.MODELS
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_attribution_{m}.yaml" for m in MODELS]
DEFAULT_STORED_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_{m}.yaml" for m in MODELS]
DEFAULT_OUT = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_attribution"
DEFAULT_CHECK = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain_attribution_check"
SHARED_BLOCKS = ("model", "routing", "suite_c1", "suite_c2", "controls", "equal_gain")
CHECK_TOLERANCE = 1e-6  # relative, for lifts and KLs of the recomputed stored units
MIN_GROUPS = 14  # of 18 task groups that have to enter the primary ratio
MARGIN = base.MARGIN
OWN_FILES = {"analysis.json", "P4_ATTRIBUTION_REPORT.md"}

Key = base.Key


def model_of(cfg: dict[str, Any]) -> str:
    return str(cfg["experiment"]["name"]).removeprefix(f"{run.EXPERIMENT}_").removeprefix("attribution_")


def check_same_settings(new: dict[str, Any], stored: dict[str, Any]) -> None:
    """The new run has to differ from the stored one in the arm only."""
    differ = [b for b in SHARED_BLOCKS if new[b] != stored[b]]
    differ += [k for k in ("cpu_bf16", "use_wikitext", "seeds") if new["experiment"][k] != stored["experiment"][k]]
    if differ:
        raise SystemExit(f"{new['experiment']['name']} differs from {stored['experiment']['name']} in {differ}")


def rows_agree(a: dict[str, Any], b: dict[str, Any], tolerance: float = CHECK_TOLERANCE) -> float:
    """Largest relative difference of the lifts and KLs of two units over their snapshots; ``inf`` if they do not align."""
    sa, sb = a["snapshots"], b["snapshots"]
    if [s["step"] for s in sa] != [s["step"] for s in sb]:
        return math.inf
    worst = 0.0
    for x, y in zip(sa, sb):
        for key in ("lift_matching", "lift_test", "kl_t0"):
            worst = max(worst, abs(float(x[key]) - float(y[key])) / max(abs(float(y[key])), tolerance))
    return worst


def atom_overlap(a: torch.Tensor, b: torch.Tensor) -> int:
    """Number of rows of ``a`` (unit atoms) that occur in ``b``."""
    return int(((a.float() @ b.float().T).max(dim=1).values > 1.0 - 1e-4).sum())


def primary_ratio(curves: dict[str, dict[Key, base.Curve]], models: Sequence[str]) -> dict[str, Any]:
    """``free_r4`` over ``span64_attr`` at equal gain over the task groups, with its verdict."""
    out = base.second_reading(curves, FREE, NEW, models)["equal_gain_against_2"]
    if out["n_clusters"] < MIN_GROUPS:
        return {**out, "verdict": "undecided", "too_few_groups": True}
    return {**out, "verdict": base.decide(out["ci95"], MARGIN), "too_few_groups": False}


def reading_lines(full: dict[str, Any], label: str) -> list[str]:
    """The second readings of one pair of arms, as in the report of experiment 3."""
    def show(res: dict[str, Any]) -> str:
        return f"{base._fmt(res)}, below one in {res['n_below_one']}"

    lines = [
        f"{label}, four levels, power of the gain: {show(full['equal_gain'])}",
        f"  square law used in {full['square_law_readings'][0]} and {full['square_law_readings'][1]} of {full['readings_per_arm']} readings",
    ]
    lines += [f"  {m}: {show(v)}" for m, v in full["equal_gain_by_model"].items()]
    lines += [f"  at {float(f):.0%} of the common gain: {show(v)}" for f, v in full["equal_gain_by_level"].items()]
    lines += [
        f"  nothing interpolated, first snapshot at the whole common gain: {show(full['whole_steps_by_level']['1'])}",
        f"  nothing interpolated, four levels: {show(full['whole_steps'])}",
        f"  first arm at whole snapshots, second interpolated, four levels: {show(full['whole_steps_of_first_only'])}",
        f"  relative norm on the T0 prompts at equal gain: {show(full['norm_at_equal_gain'])}",
        f"  change per squared norm: {show(full['change_per_squared_norm'])}",
        f"  each at its best gain: {show(full['at_best_gain'])}",
        f"  after the last step: {show(full['after_the_last_step'])}",
    ]
    return lines


def analyze(cfgs: Sequence[dict[str, Any]], stored_cfgs: Sequence[dict[str, Any]], check_root: Path, out: Path) -> dict[str, Any]:
    models = [model_of(c) for c in cfgs]
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    rows: dict[str, dict[str, dict[run.Unit, dict[str, Any]]]] = {}
    folders: dict[str, dict[str, Path]] = {}
    absent: list[str] = []
    for m, cfg, stored in zip(models, cfgs, stored_cfgs):
        check_same_settings(cfg, stored)
        new_dir = core._resolve_data_path(cfg, cfg["experiment"]["output_root"])
        old_dir = core._resolve_data_path(stored, stored["experiment"]["output_root"])
        folders[m] = {"new": new_dir, "stored": old_dir}
        new_rows, missing_new = base.load_units(cfg, new_dir, arms=[NEW])
        old_rows, missing_old = base.load_units(stored, old_dir, arms=[ACTIVATION, FREE])
        again, missing_again = base.load_units(stored, check_root / m, arms=[ACTIVATION, FREE], seeds=[42], suites=["c1"])
        rows[m] = {"new": new_rows, "stored": old_rows, "again": again}
        absent += missing_new + missing_old + [f"check: {x}" for x in missing_again]

    say("## Checks")
    failed: list[str] = []
    both = sorted(models) == sorted(MODELS)
    complete = not absent and both
    say(f"Check 0, new, stored and recomputed units complete: {base._mark(complete)} ({len(absent)} absent, models {', '.join(models)})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if not complete:
        failed.append("units missing")

    worst: dict[str, float] = {}
    for m in models:
        for u, r in rows[m]["again"].items():
            if u.kind == "train":
                old = rows[m]["stored"].get(u)
                worst[f"{m}/{u.stem}"] = math.inf if old is None else rows_agree(r, old)
    ok = bool(worst) and max(worst.values()) <= CHECK_TOLERANCE
    say(
        f"Check 1, recomputed stored units return the stored lifts and KLs: {base._mark(ok)} "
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
            partners = [ACTIVATION] + ([FREE] if u.seed != 42 else [])
            for arm in partners:
                other = rows[m]["stored"].get(run.Unit("train", u.suite, u.step, u.seed, arm))
                n_compared += 1
                if other is None or other["read_init_sha256"] != r["read_init_sha256"]:
                    mismatched.append(f"{m}/{u.stem} against {arm}")
    ok = n_compared > 0 and not mismatched
    say(f"Check 2, the new arm starts from the read matrix of the stored arms: {base._mark(ok)} ({n_compared} comparisons, {len(mismatched)} differ)")
    if not ok:
        failed.append("read matrices differ")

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

    pairs = base.compare_arms(curves, FREE, NEW)
    gaps = list(base.cluster_means(pairs, "test_lift_gap").values())
    gap = sum(gaps) / len(gaps) if gaps else None
    ok = gap is not None and abs(gap) <= base.TEST_LIFT_TOLERANCE
    say(f"Check 3, test lift at the matched readings agrees within 0.1 nats: {base._mark(ok)} (mean gap {'none' if gap is None else f'{gap:+.3f}'})")
    if not ok:
        failed.append("test lift does not agree")

    primary = primary_ratio(curves, models)
    say(f"Check 4, at least {MIN_GROUPS} of 18 task groups enter: {base._mark(not primary['too_few_groups'])} ({primary['n_clusters']} groups)")
    if primary["too_few_groups"]:
        failed.append("too few task groups")

    overlaps: list[int] = []
    for m in models:
        for u in rows[m]["new"]:
            if u.kind != "train":
                continue
            old = run.Unit("train", u.suite, u.step, u.seed, ACTIVATION)
            a = folders[m]["new"] / f"{u.stem}.pt"
            b = folders[m]["stored"] / f"{old.stem}.pt"
            if a.exists() and b.exists():
                load = lambda p: torch.load(p, map_location="cpu", weights_only=True)["write_basis"]  # noqa: E731
                overlaps.append(atom_overlap(load(a), load(b)))
    overlaps.sort()
    median = overlaps[len(overlaps) // 2] if overlaps else None
    say(f"Described: atoms shared with the activation rule, median {median} of 64 over {len(overlaps)} units (range {overlaps[:1]} to {overlaps[-1:]})")

    say()
    say("## Outcome")
    flag = base._flag(failed)
    say(f"PRIMARY: claim (attributed span protects at least twofold at equal gain) {primary['verdict']}: {FREE}/{NEW} {base._fmt(primary)}{flag}")
    full = base.second_reading(curves, FREE, NEW, models)
    whole = full["whole_steps_by_level"]["1"]
    agrees = whole["ci95"] is not None and base.decide(whole["ci95"], MARGIN) == primary["verdict"]
    say(
        f"  the reading without interpolation at the whole common gain {'gives the same verdict' if agrees else 'does not give the same verdict'}: "
        f"{base._fmt(whole)}{flag}"
    )

    say()
    say("## Second readings, described")
    between = base.second_reading(curves, ACTIVATION, NEW, models)
    stored_primary = base.second_reading(curves, FREE, ACTIVATION, models)
    for line in reading_lines(full, f"{FREE}/{NEW}"):
        say(line)
    for line in reading_lines(between, f"{ACTIVATION}/{NEW} (above one: the attributed span changes less)"):
        say(line)
    say(f"Stored comparison computed again, {FREE}/{ACTIVATION}: {base._fmt(stored_primary['equal_gain'])}")
    fixed = base.second_reading(curves, FREE, NEW, models, without=base.FIXED_FORMAT)["equal_gain"]
    say(f"{FREE}/{NEW} without the five fixed-format tasks: {base._fmt(fixed)}")
    gains = {arm: base.gains_of_arm(curves[arm]) for arm in (NEW, ACTIVATION, FREE)}
    for arm, g in gains.items():
        say(f"{arm}: best gain {g['best_lift']:+.3f} nats at step {g['median_step_of_best']:g} in the median, after the last step {g['last_lift']:+.3f}")
    routed: dict[str, dict[str, float]] = {}
    for m in models:
        for source in ("new", "stored"):
            for u, r in rows[m][source].items():
                if u.kind == "routed":
                    s = r["routed"]["summary"]
                    routed[f"{m} {u.arm}"] = {k: s[k] for k in ("final_forget_kl_t0_t5", "t6_wiki_kl", "t0_final_top1", "t0_top1")}
                    say(f"behind the router after T6, {m} {u.arm}: KL on T0 to T5 {s['final_forget_kl_t0_t5']:.4f}, WikiText-2 KL {s['t6_wiki_kl']:.5f}, top-1 on T0 {s['t0_final_top1']:.4f}")

    result = {
        "experiment": "p4_equal_gain_attribution",
        "failed_checks": failed,
        "absent": absent,
        "reproduction_relative_difference": worst,
        "primary": primary,
        "primary_without_interpolation": whole,
        "second_reading": {f"{FREE}/{NEW}": full, f"{ACTIVATION}/{NEW}": between, f"{FREE}/{ACTIVATION}": stored_primary},
        "atom_overlap": overlaps,
        "gains": gains,
        "routed": routed,
    }
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "P4_ATTRIBUTION_REPORT.md").write_text(f"# Atoms chosen by gradient attribution at equal gain (E1)\n\n{body}\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--stored-configs", nargs="+", default=DEFAULT_STORED_CONFIGS)
    ap.add_argument("--check-root", default=DEFAULT_CHECK)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data-root", default=None, help="folder to which the relative result folders refer instead of this checkout")
    ap.add_argument("--overwrite", action="store_true", help="replace the analysis that --out already holds")
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfgs = [run.load_config(c) for c in args.configs]
    stored = [run.load_config(c) for c in args.stored_configs]
    if args.data_root is not None:
        for c in [*cfgs, *stored]:
            c["experiment"]["data_root"] = str(Path(args.data_root).resolve())
    out = core._resolve_data_path(cfgs[0], args.out)
    own = {core._resolve_data_path(c, c["experiment"]["output_root"]).resolve() for c in cfgs}
    foreign = [p.name for p in out.iterdir() if (p.name not in OWN_FILES if p.is_file() else p.resolve() not in own)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    if (out / "analysis.json").exists() and not args.overwrite:
        raise SystemExit(f"{core._repo_rel_posix(out)} already holds an analysis; give another --out, or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    analyze(cfgs, stored, core._resolve_data_path(cfgs[0], args.check_root), out)


if __name__ == "__main__":
    main()

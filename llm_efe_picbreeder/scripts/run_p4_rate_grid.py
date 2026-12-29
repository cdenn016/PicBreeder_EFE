r"""Experiment E4: the stopped stream of protocol 11 with every edit's rate chosen on validation data.

The reading rule, written before the run, is ``docs/reading-rules_2026-12-29_e4.md``. The six tasks of Suite C1 are
learned behind the registered router by a span of 64 activation-selected atoms, a span of 64 atoms chosen by the
gradient, an unconfined edit of rank 4 and a LoRA of rank 4, as in ``run_p4_stopped_stream.py``. Every module is
trained at 0.3, 1 and 3 times its registered rate. For each task and arm the run whose best validation lift is the
highest is chosen (the lower rate on a tie), and its module stopped at that step goes into the ``tuned`` stream. The
``default`` stream takes the stopped modules of the registered rate. Eight splits of the cases that no earlier run
used.

At split 42 the three arms of protocol 11 are trained at their registered rates and their streams of last-step
modules must return the stored KL on T0 (check 1); the campaign stops if one is missed, unless ``--go-on``.

A unit is one training run (``t<nn>_<arm>_x<factor>``) or one stream (``stream_<kind>_<arm>``) under
``units/seed_<split>``. ``--analyze`` reads both models.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if __name__ == "__main__":  # before NumPy and PyTorch are imported
    _n = re.search(r"--num-threads[= ](\d+)", " ".join(sys.argv))
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(min(8, int(_n.group(1)) if _n else 6))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p4_stopped_stream as ss  # noqa: E402  (puts the src folders of this checkout first in sys.path)

import torch  # noqa: E402

eg = ss.eg
core = ss.core

EXPERIMENT = "p4_rate_grid"
UNIT_SCHEMA = 1

# The design of the reading rule.
MODELS = ss.MODELS
CHECK_SPLIT = ss.CHECK_SPLIT
SPLITS = (1009, 2003, 3001, 4001, 5003, 6007, 7001, 8009)  # no earlier run used one of them
FACTORS = (0.3, 1.0, 3.0)
SPAN, ATTR, FREE, LORA = ARM_NAMES = ("span64", "span64_attr", "free_r4", "routed_lora_r4")
CHECK_ARMS = (SPAN, FREE, LORA)  # the arms whose values at split 42 are stored
KINDS = ("tuned", "default")
N_TASKS = ss.N_TASKS
LIFT_TOLERANCE = ss.LIFT_TOLERANCE  # nats
MARGIN = 2.0
MAX_CLOSED_PAIRS = ss.MAX_CLOSED_PAIRS
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/{EXPERIMENT}_{m}.yaml" for m in MODELS]
SECONDS = {"train": 25.0, "stream": 70.0}  # per unit at 6 threads, from the units of protocol 11


@dataclass(frozen=True)
class GridUnit:
    seed: int  # the split
    arm: str
    step: int  # 1-based position of the task; 0 for a stream
    kind: str  # "train", "tuned", "default" or, at the check split, "fixed"
    factor: float = 1.0  # rate of a training run as a multiple of the registered one

    @property
    def stem(self) -> str:
        name = f"t{self.step:02d}_{self.arm}_x{self.factor:g}" if self.kind == "train" else f"stream_{self.kind}_{self.arm}"
        return f"units/seed_{self.seed}/{name}"


def factors_of(split: int) -> tuple[float, ...]:
    return (1.0,) if split == CHECK_SPLIT else FACTORS


def plan_units(arms: Sequence[str], splits: Sequence[int]) -> list[GridUnit]:
    """All units in the order in which they run: split, then task, arm and rate, then the streams."""
    units: list[GridUnit] = []
    for s in splits:
        here = [a for a in arms if s != CHECK_SPLIT or a in CHECK_ARMS]
        units += [GridUnit(int(s), a, t, "train", f) for t in range(1, N_TASKS + 1) for a in here for f in factors_of(s)]
        units += [GridUnit(int(s), a, 0, k) for a in here for k in (("fixed",) if s == CHECK_SPLIT else KINDS)]
    return units


def select_factor(rows: Mapping[float, Mapping[str, Any]]) -> float:
    r"""$\arg\max_f \ell^{\mathrm{val}}_f(t^*_f)$ with $t^*_f$ the stopped step of the run at factor $f$; ties go to the lower $f$."""
    best, value = None, -math.inf
    for f in sorted(rows):
        v = float(rows[f]["lift_val"][int(rows[f]["steps"]["stopped"]) - 1])
        if v > value:
            best, value = f, v
    if best is None:
        raise ValueError("no training run to choose from, or a validation lift is not a number")
    return best


def unit_header(cfg: dict[str, Any], u: GridUnit) -> dict[str, Any]:
    """Identity of a unit and the hash of every setting that determines its result."""
    settings = {
        "schema": UNIT_SCHEMA,
        "unit": asdict(u),
        "arm": eg.arm_settings(u.arm),
        "factors": list(FACTORS),
        "patience": ss.PATIENCE,
        "precision": bool(cfg["experiment"]["cpu_bf16"]),
        "use_wikitext": bool(cfg["experiment"]["use_wikitext"]),
        **{k: cfg[k] for k in ("model", "routing", "suite_c1", "controls", "equal_gain")},
        **{k: cfg[k] for k in ("evaluation",) if k in cfg},
    }
    return {"unit": asdict(u), "fingerprint": eg.config_hash(settings)}


def unit_status(cfg: dict[str, Any], u: GridUnit, out_dir: Path) -> str:
    """``"missing"``, ``"stale"`` (made under other settings) or ``"current"``."""
    path = out_dir / f"{u.stem}.json"
    if not path.exists() or (u.kind == "train" and not path.with_suffix(".pt").exists()):
        return "missing"
    return "current" if (core._read_json_or_none(path) or {}).get("fingerprint") == unit_header(cfg, u)["fingerprint"] else "stale"


def check_output(cfg: dict[str, Any], units: Sequence[GridUnit], out_dir: Path, *, resume: bool) -> None:
    """Refuse a foreign folder, units made under other settings and, without ``resume``, any finished unit."""
    if not out_dir.exists() or not any(out_dir.iterdir()):
        return
    stored = (eg.read_provenance(out_dir) or {}).get("config") or {}
    if (stored.get("experiment"), stored.get("model_id")) != (EXPERIMENT, cfg["model"]["model_id"]):
        raise SystemExit(f"refusing to write into {out_dir}: it holds results of something else")
    stale = [u.stem for u in units if unit_status(cfg, u, out_dir) == "stale"]
    if stale:
        raise SystemExit(f"{out_dir} holds {len(stale)} units made under other settings, e.g. {stale[0]}; use another output_root")
    eg.check_no_overwrite(cfg, units, out_dir, resume=resume)


# ---------------------------------------------------------------------------
# The campaign
# ---------------------------------------------------------------------------


def run_split(
    bench: ss.StreamBench,
    tasks: Sequence[Any],
    units: Sequence[GridUnit],
    current: set[GridUnit],
    out_dir: Path,
    store: Callable[[GridUnit, dict[str, Any]], None],
) -> None:
    """All missing units of one split. Each arm and rate has a graft of its own behind one router."""
    packs: dict[tuple[int, str], dict[str, Any]] = {}

    def _pack(step: int, part: str) -> dict[str, Any]:
        if (step, part) not in packs:
            packs[step, part] = bench.prompt_pack(getattr(tasks[step - 1], part), "c1", base_tail=part != "train", tag=f"c1_t{step}_{part}")
        return packs[step, part]

    train = [u for u in units if u.kind == "train"]
    last = max((u.step for u in train if u not in current), default=0)
    if last:
        router = bench.new_router()
        grafts = {(u.arm, u.factor): bench.new_graft(eg.ARMS[u.arm], "c1", router) for u in train}
    for step in range(1, last + 1):
        router.register_task(core._gather_pred_h(_pack(step, "train"), bench.layer), bench.bg)
        for u in (u for u in train if u.step == step):
            with eg.attached(grafts[u.arm, u.factor]) as graft:
                if u in current:
                    ss.restore_module(bench, u, graft, out_dir, "fixed")
                    continue
                core._reset_safe_eval(bench.safe_eval)
                result, module = ss.train_unit(bench, u, graft, {p: _pack(step, p) for p in ("train", "val", "test")}, lr_factor=u.factor)
            (out_dir / u.stem).parent.mkdir(parents=True, exist_ok=True)
            eg._save_module(out_dir / f"{u.stem}.pt", module)
            store(u, {**result, "validation_overlap": ss.validation_overlap(tasks[step - 1])})
        packs.pop((step, "val"), None)

    for u in (u for u in units if u.kind != "train" and u not in current):
        rows = {
            t: {f: core._read_json_or_none(out_dir / f"{GridUnit(u.seed, u.arm, t, 'train', f).stem}.json") for f in factors_of(u.seed)}
            for t in range(1, N_TASKS + 1)
        }
        chosen = [select_factor(rows[t]) if u.kind == "tuned" else 1.0 for t in range(1, N_TASKS + 1)]
        if u.kind == "default":  # equal to the tuned stream if that one chose the registered rate on every task
            twin = core._read_json_or_none(out_dir / f"{GridUnit(u.seed, u.arm, 0, 'tuned').stem}.json")
            if twin and twin["factors"] == chosen:
                store(u, {**{k: twin[k] for k in ("steps", "router", "final", "factors")}, "same_as": "tuned"})
                continue

        def _source(t: int, unit: GridUnit = u, factors: list[float] = chosen) -> GridUnit:
            return GridUnit(unit.seed, unit.arm, t, "train", factors[t - 1])

        result = ss.stream_unit(bench, u, _pack, out_dir, source=_source, kind="fixed" if u.kind == "fixed" else "stopped")
        store(u, {**result, "factors": chosen})


def compare_with_registered(registered: Mapping[str, float], out_dir: Path, *, go_on: bool) -> None:
    """Print check 1 for the last-step streams of split 42; stop if one misses its stored KL, unless ``go_on``."""
    missed = []
    for arm, want in registered.items():
        row = core._read_json_or_none(out_dir / f"{GridUnit(CHECK_SPLIT, arm, 0, 'fixed').stem}.json")
        if row is None:  # the campaign leaves this arm out
            continue
        got = float(row["final"]["kl_t0_bf16"])
        ok = ss.reproduces(got, want)
        missed += [] if ok else [arm]
        print(f"[{EXPERIMENT}] check 1, {arm}: {'pass' if ok else 'FAIL'} (stored {want:.4f}, now {got:.4f})", flush=True)
    if missed and not go_on:
        raise SystemExit(f"the last-step edits of split {CHECK_SPLIT} do not return the stored KL within {ss.REPRODUCTION_TOLERANCE:.0%}: "
                         f"{', '.join(missed)}; stopped before the other splits (--resume --go-on continues)")


def run_campaign(
    bench: ss.StreamBench,
    streams: dict[int, eg.Streams],
    units: Sequence[GridUnit],
    out_dir: Path,
    *,
    registered: Mapping[str, float] | None = None,
    go_on: bool = False,
) -> None:
    """Compute every unit that is not on disk, one file per unit, written atomically."""
    cfg = bench.cfg
    code = {"git_commit": eg.git_commit(eg.REPO_ROOT), "code_diff_sha256": eg.code_diff_sha256(eg.REPO_ROOT), "num_threads": torch.get_num_threads()}
    current = {u for u in units if unit_status(cfg, u, out_dir) == "current"}
    trained = lambda u: all(GridUnit(u.seed, u.arm, t, "train", f) in current for t in range(1, N_TASKS + 1) for f in factors_of(u.seed))  # noqa: E731
    current = {u for u in current if u.kind == "train" or trained(u)}  # a stream follows its training runs
    print(f"[{EXPERIMENT}] {len(units)} units, {len(current)} on disk, {len(units) - len(current)} to compute", flush=True)
    t_unit, n_done = time.perf_counter(), len(current)

    def _store(u: GridUnit, result: dict[str, Any]) -> None:
        nonlocal t_unit, n_done
        now = time.perf_counter()
        payload = {**unit_header(cfg, u), "code": code, **result, "guard": bench.safe_eval.snapshot_stats(), "wall_time_s": now - t_unit}
        core.atomic_write_json(out_dir / f"{u.stem}.json", payload)
        n_done += 1
        print(f"[{EXPERIMENT}] {n_done}/{len(units)} {u.stem} ({now - t_unit:.1f} s)", flush=True)
        t_unit = now

    for seed in dict.fromkeys(u.seed for u in units):
        run_split(bench, streams[seed].tasks("c1"), [u for u in units if u.seed == seed], current, out_dir, _store)
        gc.collect()
        if seed == CHECK_SPLIT and registered:
            compare_with_registered(registered, out_dir, go_on=go_on)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

Edit = tuple[str, str]  # arm, stream kind
PRIMARY: tuple[Edit, Edit] = ((FREE, "tuned"), (ATTR, "tuned"))
SECOND_FAMILY: dict[str, tuple[Edit, Edit, float]] = {
    f"1) tuned {FREE} over tuned {SPAN}": ((FREE, "tuned"), (SPAN, "tuned"), MARGIN),
    f"2) tuned {LORA} over tuned {ATTR}": ((LORA, "tuned"), (ATTR, "tuned"), 1.0),
    f"3) tuned {ATTR} over tuned {SPAN}": ((ATTR, "tuned"), (SPAN, "tuned"), 1.0),
}


def decide(ci95: Sequence[float] | None, gaps: Sequence[float], n_closed: int) -> str:
    r"""Verdict on "the span protects at least twofold". ``gaps``: lift of the unconfined minus that of the confined edit.

    A refutation is not written if the unconfined edit gains less by more than 0.1 nats, since its lower change may
    then come from learning less; a support is not written if the confined edit gains less by more than 0.1 nats.
    """
    if n_closed > MAX_CLOSED_PAIRS:
        return "no verdict"
    if ci95 is None or not gaps:
        return "undecided"
    if ci95[1] < MARGIN:
        return "refuted" if min(gaps) >= -LIFT_TOLERANCE else "undecided"
    if ci95[0] > MARGIN:
        return "supported" if max(gaps) <= LIFT_TOLERANCE else "undecided"
    return "undecided"


def analyze(cfgs: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    """Checks, then the primary outcome, the second family and the description; the checks only while units are absent."""
    import analyze_p4_equal_gain as ana

    models = [str(c["experiment"]["name"]).replace(f"{EXPERIMENT}_", "") for c in cfgs]
    units = plan_units(ARM_NAMES, (CHECK_SPLIT, *SPLITS))
    rows: dict[tuple[str, GridUnit], dict[str, Any]] = {}
    absent: list[str] = []
    for m, cfg in zip(models, cfgs):
        root = core._resolve_repo_path(cfg["experiment"]["output_root"])
        for u in units:
            row = core._read_json_or_none(root / f"{u.stem}.json")
            if row is None or row.get("fingerprint") != unit_header(cfg, u)["fingerprint"]:
                absent.append(f"{m}/{u.stem} ({'missing' if row is None else 'made under other settings'})")
            else:
                rows[m, u] = row
    lines: list[str] = []
    faults: list[str] = []
    checks: dict[str, Any] = {}

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    say("## Checks")
    states = sorted({(r["code"]["git_commit"][:8], (r["code"]["code_diff_sha256"] or "clean")[:8]) for r in rows.values() if "code" in r})
    changed = {m: ss.departures(c) for m, c in zip(models, cfgs) if ss.departures(c)}
    both = sorted(models) == sorted(MODELS)
    checks["complete"] = {"ok": not absent and both and not changed, "units": len(rows), "absent": len(absent), "departures": changed, "code_states": states}
    say(f"Check 0, design as written and complete: {ana._mark(checks['complete']['ok'])} ({len(rows)} units of {', '.join(models)}, {len(absent)} absent; code states {states or 'not recorded'})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if not checks["complete"]["ok"]:
        faults.append("campaign not complete or settings differ")

    checks["reproduction"] = []
    for m in (m for m in models if m in ss.REGISTERED_KL):
        for arm, want in ss.REGISTERED_KL[m].items():
            row = rows.get((m, GridUnit(CHECK_SPLIT, arm, 0, "fixed")))
            got = row["final"]["kl_t0_bf16"] if row else None
            ok = ss.reproduces(got, want)
            checks["reproduction"].append({"model": m, "arm": arm, "stored": want, "measured": got, "ok": ok})
            say(f"Check 1, T0 KL after T6 of the last-step edit at split 42 returns the stored value within 1%, {m} {arm}: "
                f"{ana._mark(ok)} (stored {want:.4f}, now {'none' if got is None else format(got, '.4f')})")
            if not ok:
                faults.append(f"reproduction of {arm} on {m}")

    reads: dict[tuple[str, int, int, float], list[str]] = {}
    for (m, u), r in rows.items():
        if u.kind == "train" and u.arm in (SPAN, ATTR, FREE) and u.seed != CHECK_SPLIT:
            reads.setdefault((m, u.seed, u.step, u.factor), []).append(str(r["read_init_sha256"]))
    expected = len(models) * len(SPLITS) * N_TASKS * len(FACTORS)
    complete, unequal = sum(len(v) == 3 for v in reads.values()), sum(len(set(v)) > 1 for v in reads.values())
    checks["shared_read"] = {"ok": complete == expected and not unequal, "compared": complete, "expected": expected, "different": unequal}
    say(f"Check 2, the two spans and the unconfined edit start from one read matrix: {ana._mark(checks['shared_read']['ok'])} ({complete} of {expected} compared, {unequal} different)")
    if unequal:
        faults.append("read matrices differ")

    routers: dict[tuple[str, int], list[str]] = {}
    closed: list[tuple[str, int]] = []
    for (m, u), r in rows.items():
        if u.kind != "train":
            routers.setdefault((m, u.seed), []).append(json.dumps(r["router"], sort_keys=True))
            if u.seed in SPLITS and r["router"]["t0"]["acting_tokens"] == 0 and (m, u.seed) not in closed:
                closed.append((m, u.seed))
    differing = [f"{m} split {s}" for (m, s), v in routers.items() if len(set(v)) > 1]
    checks["same_router"] = {"ok": bool(routers) and not differing, "differing": differing}
    say(f"Check 3, the router opens on the same tokens for all streams of a split: {ana._mark(checks['same_router']['ok'])} ({len(routers)} splits{'; differs in ' + ', '.join(differing) if differing else ''})")
    if differing:
        faults.append("router differs between streams")
    leaks = [f"{m}/{u.stem}" for (m, u), r in rows.items() if u.kind == "train" and r["validation_overlap"] != 0]
    checks["validation_disjoint"] = {"ok": not leaks and any(u.kind == "train" for _, u in rows), "units": leaks}
    say(f"Check 4, no validation case among the training or test cases of its task: {ana._mark(checks['validation_disjoint']['ok'])} ({len(leaks)} with an overlap)")
    if leaks:
        faults.append("validation cases occur in training or test")
    names = [f"{m} split {s}" for m, s in closed]
    checks["router_closed"] = {"ok": len(closed) <= MAX_CLOSED_PAIRS, "pairs": names}
    say(f"Check 5, at most {MAX_CLOSED_PAIRS} pairs of model and split in which the router opens on no scored T0 token: {ana._mark(len(closed) <= MAX_CLOSED_PAIRS)} ({len(closed)}, left out: {', '.join(names) or 'none'})")

    if absent:  # nothing is written, and the outcome of the splits that are finished stays unseen
        raise SystemExit("no outcome: " + "; ".join(faults))

    chosen: dict[str, dict[str, Any]] = {}
    marks: list[str] = []
    for arm in ARM_NAMES:
        picks: list[float] = []
        steps: list[bool] = []
        for m in models:
            for s in SPLITS:
                stream = rows[m, GridUnit(s, arm, 0, "tuned")]
                picks += stream["factors"]
                for t, f in enumerate(stream["factors"], start=1):
                    r = rows[m, GridUnit(s, arm, t, "train", f)]
                    steps.append(r["steps"]["stopped"] == r["steps"]["fixed"])
        counts = {f"{f:g}": sum(p == f for p in picks) for f in FACTORS}
        at_end = counts[f"{FACTORS[0]:g}"] + counts[f"{FACTORS[-1]:g}"]
        mark = 2 * at_end > len(picks)
        chosen[arm] = {"factors": counts, "at_grid_end": at_end, "stopped_at_last_step": sum(steps), "tasks": len(picks), "marked": mark}
        say(f"Check 6, chosen rates of {arm}: {', '.join(f'{k} on {v}' for k, v in counts.items())} of {len(picks)} tasks; stopped at the last step on {sum(steps)}"
            f"{' [MARKED: more than half at an end of the grid]' if mark else ''}")
        if mark:
            marks.append(f"{arm} mostly at an end of the grid")
    checks["chosen"] = chosen

    finals: dict[tuple[str, int, Edit], dict[str, Any]] = {
        (m, u.seed, (u.arm, u.kind)): r["final"] for (m, u), r in rows.items() if u.kind != "train" and u.seed in SPLITS and (m, u.seed) not in closed
    }
    for (m, s, (arm, kind)), f in finals.items():
        if f["kl_t0"] is None or f["kl_t0"] <= 0.0:
            raise SystemExit(f"{m} split {s}, {kind} {arm}: the T0 KL is zero or missing although the router opens, which is an error and not a number")

    def compare(a: Edit, b: Edit, null_ratio: float | None, only: Sequence[str] = MODELS) -> dict[str, Any]:
        logs: dict[int, float] = {}
        lifts: list[float] = []
        carrying: list[float] = []
        for s in SPLITS:
            pairs = [(finals[m, s, a], finals[m, s, b]) for m in only if (m, s, a) in finals and (m, s, b) in finals]
            if pairs:
                logs[s] = ss._mean([math.log(x["kl_t0"]) - math.log(y["kl_t0"]) for x, y in pairs])
                lifts.append(ss._mean([x["mean_lift"] - y["mean_lift"] for x, y in pairs]))
                carrying.append(ss._mean([ss.carrying_lift_difference(x, y) for x, y in pairs]))
        res = ana.infer(list(logs.values()), null_ratio)
        return {
            "n_splits": res.pop("n_clusters"),
            **res,
            "ln_ratio_by_split": logs,
            "lift_difference": ss._mean(lifts) if lifts else None,
            "carrying_lift_difference": ss._mean(carrying) if carrying else None,
        }

    def fmt(r: dict[str, Any]) -> str:
        if r["ratio"] is None:
            return "no split entered"
        ci = "no interval" if r["ci95"] is None else f"95% CI [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
        p = "" if r["p_two_sided"] is None else f", p = {r['p_two_sided']:.4f} against {r['null_ratio']:g}"
        return (f"ratio {r['ratio']:.2f}, {ci}, {r['n_splits']} splits{p}; lift difference {r['lift_difference']:+.3f} nats, "
                f"{r['carrying_lift_difference']:+.3f} on the tasks that carry the change")

    flag = ana._flag(faults) + (f"  [marked: {'; '.join(marks)}]" if marks else "")
    say()
    say("## Outcome")
    primary = compare(*PRIMARY, MARGIN)
    gaps = [g for g in (primary["lift_difference"], primary["carrying_lift_difference"]) if g is not None]
    verdict = decide(primary["ci95"], gaps, len(closed))
    say(f"PRIMARY: T0 KL after T6, tuned {FREE} over tuned {ATTR}: {fmt(primary)}")
    say(f"VERDICT: claim (with rates chosen on validation data, the attributed span protects at least twofold) {verdict}{flag}")
    for s, v in primary["ln_ratio_by_split"].items():
        say(f"  split {s}: {math.exp(v):.2f}")

    say()
    say("Second family, Holm")
    second = {name: compare(a, b, null) for name, (a, b, null) in SECOND_FAMILY.items()}
    holm = ana.holm_adjust({k: r["p_two_sided"] for k, r in second.items() if r["p_two_sided"] is not None})
    for name, r in second.items():
        r["p_holm"] = holm.get(name)
        told = ""
        if r["p_holm"] is not None:
            side = "below" if r["ratio"] < r["null_ratio"] else "above"
            told = f"; Holm p = {r['p_holm']:.4f}: " + (f"{side} {r['null_ratio']:g}" if r["p_holm"] < 0.05 else f"not told from {r['null_ratio']:g}")
        say(f"  {name}: {fmt(r)}{told}{flag}")

    say()
    say("Described, not tested")
    described: dict[str, Any] = {"comparisons": {}, "streams": []}
    more = {f"tuned {FREE} over tuned {ATTR}, {m} alone": (*PRIMARY, [m]) for m in models}
    more[f"default {FREE} over default {ATTR}"] = ((FREE, "default"), (ATTR, "default"), MODELS)
    more[f"default {FREE} over default {SPAN}"] = ((FREE, "default"), (SPAN, "default"), MODELS)
    more.update({f"tuned over default, {a}": ((a, "tuned"), (a, "default"), MODELS) for a in ARM_NAMES})
    for name, (a, b, only) in more.items():
        described["comparisons"][name] = compare(a, b, None, only)
        say(f"  {name}: {fmt(described['comparisons'][name])}")
    for m in models:
        for arm in ARM_NAMES:
            for kind in KINDS:
                mine = [finals[m, s, (arm, kind)] for s in SPLITS if (m, s, (arm, kind)) in finals]
                if not mine:
                    continue
                row = {"model": m, "arm": arm, "kind": kind, "splits": len(mine)}
                row.update({k: ss._mean([f[k] for f in mine]) for k in ("kl_t0", "mean_lift", "t0_top1", "kl_t0_t5", "wiki_kl")})
                described["streams"].append(row)
                say(f"  {m} {arm} {kind}, means over {len(mine)} splits: KL on T0 {row['kl_t0']:.4f}, lift {row['mean_lift']:.3f}, "
                    f"KL on T0 to T5 {row['kl_t0_t5']:.4f}, top-1 on T0 {row['t0_top1']:.3f}, WikiText-2 KL {row['wiki_kl']:.5f}")

    result = {"experiment": EXPERIMENT, "checks": checks, "faults": faults, "marks": marks, "primary": primary, "verdict": verdict,
              "second_family": second, "described": described}
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "P4_RATE_GRID_REPORT.md").write_text(f"# The stopped stream with rates chosen on validation data (E4)\n\n{body}\n", encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def print_plan(cfg: dict[str, Any], units: Sequence[GridUnit], out_dir: Path) -> None:
    todo = [u for u in units if unit_status(cfg, u, out_dir) != "current"]
    n_train = sum(u.kind == "train" for u in units)
    seconds = sum(SECONDS["train" if u.kind == "train" else "stream"] for u in todo)
    print(f"[{EXPERIMENT}] {cfg['experiment']['name']}, output {core._repo_rel_posix(out_dir)}")
    print(f"  departures from the registered settings: {', '.join(ss.departures(cfg)) or 'none'}")
    print(f"  arms {', '.join(cfg['experiment']['arms'])}; rate factors {', '.join(f'{f:g}' for f in FACTORS)}; splits {', '.join(map(str, cfg['experiment']['splits']))}")
    print(f"  {len(units)} units: {n_train} training runs and {len(units) - n_train} streams, {len(units) - len(todo)} on disk; about {seconds / 3600:.1f} h at most")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=None, help="one file for a campaign; with --analyze both, which is the default there")
    ap.add_argument("--num-threads", type=int, default=eg.DEFAULT_THREADS, help=f"at most {eg.MAX_THREADS}")
    ap.add_argument("--resume", action="store_true", help="continue a campaign; finished units are kept")
    ap.add_argument("--go-on", action="store_true", help="go on after split 42 although its edits miss the stored KL (check 1)")
    ap.add_argument("--dry-run", action="store_true", help="check settings, inputs and output folder and print the plan; loads no model")
    ap.add_argument("--analyze", action="store_true", help="analyze the units of both models; an unfinished campaign gets its checks only")
    args = ap.parse_args(argv)
    if not (1 <= args.num_threads <= eg.MAX_THREADS):
        raise SystemExit(f"--num-threads must lie between 1 and {eg.MAX_THREADS}, got {args.num_threads}")
    if args.analyze:
        cfgs = [eg.load_config(c) for c in args.config or DEFAULT_CONFIGS]
        analyze(cfgs, core._resolve_repo_path(cfgs[0]["experiment"]["output_root"]).parent)
        return
    if args.config is None or len(args.config) != 1:
        raise SystemExit("a campaign takes one --config")

    cfg = eg.load_config(args.config[0])
    exp, mcfg = cfg["experiment"], cfg["model"]
    eg.check_config(cfg)
    if set(exp["arms"]) - set(ARM_NAMES):
        raise SystemExit(f"arms must be among {', '.join(ARM_NAMES)}")
    units = plan_units(exp["arms"], exp["splits"])
    out_dir = core._resolve_repo_path(exp["output_root"])
    check_output(cfg, units, out_dir, resume=args.resume or args.dry_run)
    for repo in (mcfg["model_id"], mcfg["primary_sae"]["repo_id"]):
        print(f"[{EXPERIMENT}] found in the local cache: {eg._cached_weights(str(repo))}")
    suite_a = ss.build_suite_a_dataset(seed=42, use_wikitext=bool(exp["use_wikitext"]))
    streams = {
        int(s): eg.with_answer_openings(cfg, eg.build_streams(suite_a, int(s), int(cfg["equal_gain"]["registered_split_seed"])))
        for s in exp["splits"]
    }
    for s, st in streams.items():
        eg.verify_p4_zero_leakage(suite_a, suite_c1=st.c1, suite_c2=st.c2, strict=True)
        if any(ss.validation_overlap(t) for t in st.tasks("c1")):
            raise SystemExit(f"split {s}: a validation case occurs among the training or test cases of its task")
    print_plan(cfg, units, out_dir)
    if args.dry_run:
        print(f"[{EXPERIMENT}] DRY RUN: no model loaded, nothing written")
        return

    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(int(exp["num_interop_threads"]))
    except RuntimeError:
        pass
    config = {"experiment": EXPERIMENT, "model_id": mcfg["model_id"], "cfg": cfg, "wikitext_source": suite_a.wikitext_source}
    eg.write_provenance(out_dir, eg.build_provenance(config, repo_root=eg.REPO_ROOT))
    runner = ss.CachedTailRunner.from_pretrained(
        str(mcfg["model_id"]),
        hook_layer=int(mcfg["hook_layer"]),
        hook_site=str(mcfg["hook_site"]),
        deeper_layer=int(mcfg["deeper_layer"]),
        cpu_bf16=bool(exp["cpu_bf16"]),
        local_files_only=bool(exp["local_files_only"]),
        num_threads=args.num_threads,
    )
    if float(runner.final_logit_softcapping or 0.0) != float(mcfg["final_logit_softcapping"] or 0.0):
        raise SystemExit(f"expected softcap {mcfg['final_logit_softcapping']}, got {runner.final_logit_softcapping}")
    saes, _ = core.load_model_saes_from_cfg(cfg, need_multilayer=False, need_controls=False)
    t0 = time.perf_counter()
    model = str(exp["name"]).replace(f"{EXPERIMENT}_", "")
    bench = ss.StreamBench(cfg, runner, saes[int(mcfg["hook_layer"])], suite_a)
    run_campaign(bench, streams, units, out_dir, registered=ss.REGISTERED_KL.get(model), go_on=args.go_on)
    print(f"[{EXPERIMENT}] done in {(time.perf_counter() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()

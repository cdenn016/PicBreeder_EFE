r"""Analysis of experiment 3 of ``docs/hypotheses_2026-12-21_protocols.md`` (``run_p4_equal_gain.py``).

For two arms on one task, model and seed let $L^*$ be the lower of their best lifts on the matching prompts. At
25, 50, 75 and 100% of $L^*$ the change $K$ on the T0 prompts (gate held at 1) is read from each arm's curve at
the first upward crossing, $\ln K$ being linear in the lift between two snapshots. A level below the lift $l_1$
of the first snapshot is read as $\ln K_1 + 2 \ln(l / l_1)$, since to leading order the lift is linear and the
KL quadratic in the size of the edit. The unit value is the mean of $\ln K_a - \ln K_b$ over the four levels;
a cluster is the mean over the tasks, models and seeds that entered it.

Primary outcome: the ratio of ``free_r4`` to ``span64`` over 18 clusters, exact two-sided sign-flip test of the
difference from $\ln 2$ and t interval. Refuted if the upper 95% limit lies below 2, supported if the lower
limit lies above 2, undecided otherwise; if both held, the refutation would count. All checks are printed
before the outcome, and a verdict names every check that failed in its own line.

Second reading, added after the result was known. The unconfined edit makes most of its gain in one step, across
which $K$ grows by about four decades, and there a $\ln K$ that is linear in the lift lies far below any curve
through the two points. In the second reading $K$ is a power of the lift between two snapshots, and proportional to
its square where the earlier lift is below 0.05 nats or there is no earlier snapshot. The report gives it after the
registered outcome, with the number of readings that rest on the square law, with readings that interpolate nothing,
and without the five tasks whose answers have a fixed format. These are the values and the figure
(``c1_equal_gain.png``) of the merged manuscript of Papers 3 and 4. The registered verdict stays as it is.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # before torch and NumPy are imported

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replot_merged_figures as merged  # noqa: E402
import run_p4_equal_gain as run  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from efe_picbreeder.stats import holm_adjust, paired_t_interval, sample_sd, sign_flip_pvalues  # noqa: E402
from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/p4_equal_gain_{m}.yaml" for m in ("gemma3_1b", "gemma2_2b")]
DEFAULT_OUT = "llm_efe_picbreeder/outputs/paper4/p4_equal_gain"
LEVELS = (0.25, 0.50, 0.75, 1.00)
MIN_GAIN = 0.1  # nats
MARGIN = 2.0
NO_ADVANTAGE = 1.5  # 90% interval inside (1/1.5, 1.5)
REPRODUCTION_TOLERANCE = 0.05
TEST_LIFT_TOLERANCE = 0.1  # nats
OLORA_KL_T0_T5 = {"gemma3_1b": 0.772, "gemma2_2b": 1.362}  # stored five-seed means, equal steps, no router
PRIMARY = ("free_r4", "span64")
SLOWED = ("free_r4", "free_r4_slow")  # same direction as the primary test: does slowing alone protect by a factor of 1.5?
SECOND_TESTS = {SLOWED: 1.5, ("routed_lora_r4", "span64"): 2.0}
MODELS = ("gemma3_1b", "gemma2_2b")
SECOND_SEED = 137  # with the registered split seed; the design is fixed here and not read from the configuration
OWN_FILES = {"analysis.json", "P4_EQUAL_GAIN_REPORT.md", "equal_gain_curves.png", "equal_gain_curves.pdf", "c1_equal_gain.png"}
SMALL_GAIN = 0.05  # nats; second reading: below it a measured gain does not fix the exponent of the next interval
FIXED_FORMAT = {("c1", 1), ("c1", 3), ("c2", 1), ("c2", 9), ("c2", 11)}  # tasks whose answers have a fixed format

# Six tasks of C1; the conflicting pairs T1/T2 to T7/T8 of C2 count once; T9 to T12 and T13 to T16 are single.
CLUSTERS = (
    [f"C1 T{i}" for i in range(1, 7)] + [f"C2 T{i}/T{i + 1}" for i in (1, 3, 5, 7)] + [f"C2 T{i}" for i in range(9, 17)]
)

Key = tuple[str, int, str, int]  # model, seed, suite, step
Curve = dict[str, list[float]]  # "step", "lift", "kl", "test", "norm", one value per snapshot


def cluster_of(suite: str, step: int) -> str:
    if suite == "c2" and step <= 8:
        first = step - 1 if step % 2 == 0 else step
        return f"C2 T{first}/T{first + 1}"
    return f"{suite.upper()} T{step}"


# ---------------------------------------------------------------------------
# Readings at equal gain
# ---------------------------------------------------------------------------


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


def compare_pair(a: Curve, b: Curve) -> dict[str, Any]:
    """Mean of $\\ln K_a - \\ln K_b$ over the four levels, with and without levels read before a first snapshot."""
    l_star = min(max(a["lift"]), max(b["lift"]))
    out: dict[str, Any] = {"l_star": l_star, "entered": bool(l_star >= MIN_GAIN)}
    if not out["entered"]:
        return out
    ra, rb = ([read_at(f * l_star, c["lift"], c["kl"], c["test"]) for f in LEVELS] for c in (a, b))
    diffs = [x.ln_kl - y.ln_kl for x, y in zip(ra, rb)]
    late = [d for d, x, y in zip(diffs, ra, rb) if not (x.before_first or y.before_first)]
    out["ln_ratio"] = sum(diffs) / len(diffs)
    out["ln_ratio_without_early"] = sum(late) / len(late) if late else None
    out["early_readings"] = [sum(r.before_first for r in rs) for rs in (ra, rb)]
    out["test_lift_gap"] = sum(x.test_lift - y.test_lift for x, y in zip(ra, rb)) / len(LEVELS)
    return out


# ---------------------------------------------------------------------------
# Second reading
# ---------------------------------------------------------------------------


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


def best_snapshot(c: Curve) -> int:
    return max(range(len(c["lift"])), key=lambda i: c["lift"][i])


def second_reading_of_pair(a: Curve, b: Curve) -> dict[str, Any]:
    """Log ratios of arm ``a`` to arm ``b`` on one task under the second reading and without interpolation.

    ``by_level``, ``norm``: power rule at the four levels, for the KL and the relative norm of the edit;
    ``whole``: both arms at their first snapshot that reaches a level; ``whole_a``: ``a`` at that snapshot and ``b``
    by the power rule; ``at_own``: at the snapshots of ``a`` on its first rise between 0.1 nats and the best lift of ``b``,
    with ``b`` by the power rule; ``at_best`` and ``at_last``: both arms at their best and at their last snapshot.
    """
    l_star = min(max(a["lift"]), max(b["lift"]))
    out: dict[str, Any] = {
        "l_star": l_star,
        "entered": bool(l_star >= MIN_GAIN),
        "at_best": math.log(a["kl"][best_snapshot(a)] / b["kl"][best_snapshot(b)]),
        "at_last": math.log(a["kl"][-1] / b["kl"][-1]),
    }
    if not out["entered"]:
        return out
    levels = [f * l_star for f in LEVELS]
    ka, kb = ([read_power(x, c["lift"], c["kl"], 2.0) for x in levels] for c in (a, b))
    na, nb = ([read_power(x, c["lift"], c["norm"], 1.0)[0] for x in levels] for c in (a, b))
    sa, sb = ([math.log(c["kl"][first_crossing(x, c["lift"])]) for x in levels] for c in (a, b))
    out["by_level"] = [x[0] - y[0] for x, y in zip(ka, kb)]
    out["norm"] = [x - y for x, y in zip(na, nb)]
    out["whole"] = [x - y for x, y in zip(sa, sb)]
    out["whole_a"] = [x - y[0] for x, y in zip(sa, kb)]
    out["square_law"] = [sum(x[1] for x in rs) for rs in (ka, kb)]
    own: list[float] = []
    top = -math.inf
    for x, k in zip(a["lift"], a["kl"]):
        if x > top and MIN_GAIN <= x <= max(b["lift"]):
            own.append(math.log(k) - read_power(x, b["lift"], b["kl"], 2.0)[0])
        top = max(top, x)
    out["at_own"] = own
    return out


def second_reading(
    curves: dict[str, dict[Key, Curve]], a: str, b: str, models: Sequence[str], *, without: Collection[tuple[str, int]] = ()
) -> dict[str, Any]:
    """All values of the second reading of ``a`` over ``b``, as ratios over the task groups; ``without`` leaves tasks out."""
    keys = [k for k in curves.get(a, {}) if k in curves.get(b, {}) and (k[2], k[3]) not in without]
    pairs = {k: second_reading_of_pair(curves[a][k], curves[b][k]) for k in keys}

    def over_groups(
        value: Any, *, model: str | None = None, suite: str | None = None, every_pair: bool = False, null_ratio: float | None = None
    ) -> dict[str, Any]:
        """``value(pair)`` is a log ratio or ``None``. ``every_pair`` keeps pairs in which an edit never gains 0.1 nats."""
        rows = {
            k: {"entered": True, "x": value(p)}
            for k, p in pairs.items()
            if (p["entered"] or every_pair) and model in (None, k[0]) and suite in (None, k[2])
        }
        means = cluster_means(rows, "x")
        return {
            **infer(list(means.values()), null_ratio),
            "n_pairs": sum(r["x"] is not None for r in rows.values()),
            "n_below_one": sum(v < 0 for v in means.values()),
            "clusters": {c: math.exp(v) for c, v in means.items()},
        }

    def mean(name: str) -> Any:
        return lambda p: sum(p[name]) / len(p[name]) if p[name] else None

    def at(name: str, i: int) -> Any:
        return lambda p: p[name][i]

    def per_norm(p: dict[str, Any]) -> float:
        return sum(k - 2.0 * n for k, n in zip(p["by_level"], p["norm"])) / len(LEVELS)

    entered = [p for p in pairs.values() if p["entered"]]
    return {
        "arms": [a, b],
        "pairs": len(pairs),
        "pairs_entered": len(entered),
        "readings_per_arm": len(LEVELS) * len(entered),
        "square_law_readings": [sum(p["square_law"][i] for p in entered) for i in (0, 1)],
        "equal_gain": over_groups(mean("by_level"), null_ratio=1.0),
        "equal_gain_against_2": over_groups(mean("by_level"), null_ratio=MARGIN),
        "equal_gain_by_model": {m: over_groups(mean("by_level"), model=m) for m in models},
        "equal_gain_by_level": {f"{f:g}": over_groups(at("by_level", i)) for i, f in enumerate(LEVELS)},
        "at_own_snapshots_of_first": over_groups(mean("at_own")),
        "whole_steps": over_groups(mean("whole")),
        "whole_steps_by_level": {f"{f:g}": over_groups(at("whole", i)) for i, f in enumerate(LEVELS)},
        "whole_steps_of_first_only": over_groups(mean("whole_a")),
        "norm_at_equal_gain": over_groups(mean("norm")),
        "change_per_squared_norm": over_groups(per_norm),
        "change_per_squared_norm_by_model": {m: over_groups(per_norm, model=m) for m in models},
        "at_best_gain": over_groups(lambda p: p["at_best"]),
        "at_best_gain_every_pair": over_groups(lambda p: p["at_best"], every_pair=True),
        "at_best_gain_suite_c1": over_groups(lambda p: p["at_best"], suite="c1", every_pair=True),
        "after_the_last_step": over_groups(lambda p: p["at_last"], every_pair=True),
    }


def gains_of_arm(curves: dict[Key, Curve]) -> dict[str, float]:
    """Best and last lift, averaged over the task groups, and the median step of the best one."""
    def over_groups(value: Any) -> float:
        means = cluster_means({k: {"entered": True, "x": value(c)} for k, c in curves.items()}, "x")
        return sum(means.values()) / len(means)

    steps = sorted(c["step"][best_snapshot(c)] for c in curves.values())
    n = len(steps)
    return {
        "best_lift": over_groups(lambda c: max(c["lift"])),
        "last_lift": over_groups(lambda c: c["lift"][-1]),
        "median_step_of_best": 0.5 * (steps[(n - 1) // 2] + steps[n // 2]),
    }


def second_reading_lines(full: dict[str, Any], reduced: dict[str, Any]) -> list[str]:
    """Text of the second reading of the primary pair; ``reduced`` is without the tasks of fixed answer format."""
    def show(name: str, *more: str) -> str:
        x, y = full, reduced
        for k in (name, *more):
            x, y = x[k], y[k]
        return f"{_fmt(x)}, {x['n_pairs']} pairs, below one in {x['n_below_one']} (without the fixed-format tasks {_fmt(y)}, below one in {y['n_below_one']})"

    a, b = full["arms"]
    n_a, n_b = full["square_law_readings"]
    lines = [
        f"{a}/{b} at equal gain: {show('equal_gain')}",
        f"  square law used in {n_a} of {full['readings_per_arm']} readings of {a} and {n_b} of {b}",
    ]
    lines += [f"  {m}: {show('equal_gain_by_model', m)}" for m in full["equal_gain_by_model"]]
    lines += [f"  at {float(f):.0%} of the common gain: {show('equal_gain_by_level', f)}" for f in full["equal_gain_by_level"]]
    lines += [
        f"  at the snapshots of {a} itself, {b} between two of its own: {show('at_own_snapshots_of_first')}",
        f"  nothing interpolated, first snapshot at the whole common gain: {show('whole_steps_by_level', '1')}",
        f"  nothing interpolated, first snapshot at a quarter of it: {show('whole_steps_by_level', '0.25')}",
        f"  nothing interpolated, four levels: {show('whole_steps')}",
        f"  {a} at whole snapshots, {b} interpolated, four levels: {show('whole_steps_of_first_only')}",
        f"  relative norm on the T0 prompts at equal gain: {show('norm_at_equal_gain')}",
        f"  change per squared norm: {show('change_per_squared_norm')}",
    ]
    lines += [f"    {m}: {show('change_per_squared_norm_by_model', m)}" for m in full["change_per_squared_norm_by_model"]]
    lines += [
        f"  each at its best gain: {show('at_best_gain')}; with the pairs that never gain {MIN_GAIN} nats {_fmt(full['at_best_gain_every_pair'])}; "
        f"six tasks of Suite C1 {_fmt(full['at_best_gain_suite_c1'])}",
        f"  after the last step: {show('after_the_last_step')}",
    ]
    return lines


def cluster_means(pairs: dict[Key, dict[str, Any]], field: str, model: str | None = None) -> dict[str, float]:
    """Mean of ``field`` over what entered each cluster; clusters without an entry are absent."""
    groups: dict[str, list[float]] = {}
    for (m, _seed, suite, step), p in pairs.items():
        if p["entered"] and p[field] is not None and model in (None, m):
            groups.setdefault(cluster_of(suite, step), []).append(float(p[field]))
    return {c: sum(groups[c]) / len(groups[c]) for c in CLUSTERS if c in groups}


# ---------------------------------------------------------------------------
# Tests and the decision rule
# ---------------------------------------------------------------------------


def t_interval(values: Sequence[float], confidence: float = 0.95) -> list[float] | None:
    """t interval of the mean log ratio, as a ratio; ``None`` with fewer than two clusters."""
    if len(values) < 2:
        return None
    return [math.exp(x) for x in paired_t_interval(values, confidence=confidence)]


def infer(values: Sequence[float], null_ratio: float | None) -> dict[str, Any]:
    """Estimate, intervals and the exact sign-flip p-value against ``null_ratio`` (``None``: described only)."""
    n = len(values)
    return {
        "n_clusters": n,
        "ratio": math.exp(sum(values) / n) if n else None,
        "sd_ln_ratio": sample_sd(values) if n > 1 else None,
        "ci95": t_interval(values),
        "ci90": t_interval(values, 0.90),
        "null_ratio": null_ratio,
        "p_two_sided": sign_flip_pvalues([v - math.log(null_ratio) for v in values])[0] if n and null_ratio else None,
    }


def within_no_advantage(ci90: Sequence[float] | None) -> bool:
    """Whether the 90% interval of a ratio lies between 1/1.5 and 1.5."""
    return ci90 is not None and 1 / NO_ADVANTAGE < ci90[0] and ci90[1] < NO_ADVANTAGE


def decide(ci95: Sequence[float] | None, margin: float) -> str:
    if ci95 is None:
        return "undecided"
    if ci95[1] < margin:
        return "refuted"
    return "supported" if ci95[0] > margin else "undecided"


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def model_tag(cfg: dict[str, Any]) -> str:
    return str(cfg["experiment"]["name"]).replace(f"{run.EXPERIMENT}_", "")


def load_units(cfg: dict[str, Any], out_dir: Path) -> tuple[dict[run.Unit, dict[str, Any]], list[str]]:
    """Units made under the settings of ``cfg``, and the list of planned units that are missing or stale."""
    registered = int(cfg["equal_gain"]["registered_split_seed"])
    units = run.plan_units(list(run.ARMS), [registered, SECOND_SEED], registered)
    rows, absent = {}, []
    for u in units:
        row = core._read_json_or_none(out_dir / f"{u.stem}.json")
        if row is None or row.get("fingerprint") != run.unit_header(cfg, u)["fingerprint"]:
            absent.append(f"{model_tag(cfg)}/{u.stem} ({'missing' if row is None else 'made under other settings'})")
        else:
            rows[u] = row
    return rows, absent


def stored_routed_kl(cfg: dict[str, Any]) -> dict[str, float]:
    """Stored T0 KL after T6 of the registered arms at the registered split seed."""
    exp, eg = cfg["experiment"], cfg["equal_gain"]
    path = core._resolve_data_path(cfg, exp["registered_run"]) / "runs" / f"c1_seed_{int(eg['registered_split_seed'])}.json"
    stored = core._read_json_or_none(path)
    if stored is None:
        raise SystemExit(f"cannot read the registered run {path}")
    names = {"span64": f"dyn_sae_m{eg['span_atoms']}", "free_r4": f"kv_free_r{eg['rank']}_l{cfg['model']['hook_layer']}"}
    return {arm: float(stored["arms"][name]["summary"]["t0_final_forget_kl"]) for arm, name in names.items()}


def curve_of(row: dict[str, Any]) -> Curve:
    s = row["snapshots"]
    fields = (("step", "step"), ("lift", "lift_matching"), ("kl", "kl_t0"), ("test", "lift_test"), ("norm", "relative_edit_norm"))
    return {k: [x[f] for x in s] for k, f in fields}


def compare_arms(curves: dict[str, dict[Key, Curve]], a: str, b: str) -> dict[Key, dict[str, Any]]:
    keys = [k for k in curves.get(a, {}) if k in curves.get(b, {})]
    return {k: compare_pair(curves[a][k], curves[b][k]) for k in keys}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

_STYLE = {  # Okabe-Ito colors, with marker and line style as the second code
    "span64": ("span of 64 atoms", "#0072B2", "o", "-"),
    "free_r4": ("unconfined, rank 4", "#D55E00", "s", "-"),
    "free_r4_slow": ("unconfined, write slowed", "#E69F00", "^", "--"),
    "routed_lora_r4": ("routed LoRA", "#009E73", "D", "-."),
    "routed_loreft_r4": ("routed LoReFT-style (six C1 tasks)", "#CC79A7", "v", ":"),
}


def draw_curves(curves: dict[str, dict[Key, Curve]], models: Sequence[str], seed: int, out: Path) -> None:
    """T0 KL against lift, one panel per model: snapshot means of every arm, single tasks of the two main arms."""
    style = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.9), sharey=True, squeeze=False)
        handles: dict[str, Any] = {}
        for ax, model in zip(axes[0], models):
            for arm, (label, color, marker, line) in _STYLE.items():
                mine = [c for (m, s, _su, _st), c in curves.get(arm, {}).items() if (m, s) == (model, seed)]
                if not mine:
                    continue
                if arm in PRIMARY:
                    for c in mine:
                        ax.plot(c["lift"], c["kl"], color=color, lw=0.6, alpha=0.25, zorder=1)
                n_snap = min(len(c["lift"]) for c in mine)
                x = [sum(c["lift"][i] for c in mine) / len(mine) for i in range(n_snap)]
                y = [math.exp(sum(math.log(c["kl"][i]) for c in mine) / len(mine)) for i in range(n_snap)]
                handles[label] = ax.plot(x, y, color=color, marker=marker, ls=line, lw=1.8, ms=5, mec="white", mew=0.6, zorder=3)[0]
            ax.set_yscale("log")
            ax.set_title({"gemma3_1b": "Gemma-3-1B", "gemma2_2b": "Gemma-2-2B"}.get(model, model))
            ax.set_xlabel("held-out lift (nats per token)")
            ax.grid(True, which="major", color="#E4E4E4", lw=0.6, zorder=0)
        axes[0][0].set_ylabel("KL on base-skill prompts (nats)")
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.17, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(out / f"equal_gain_curves.{ext}")
        plt.close(fig)


_GROUP_LABELS = {f"C1 T{i}": f"C1 $T_{i}$" for i in range(1, 7)}
_GROUP_LABELS |= {f"C2 T{i}/T{i + 1}": f"C2 $T_{i}$, $T_{i + 1}$" for i in (1, 3, 5, 7)}
_GROUP_LABELS |= {f"C2 T{i}": f"C2 $T_{{{i}}}$" if i <= 12 else f"$T_{{{i}}}$" for i in range(9, 17)}


def draw_equal_gain_figure(curves: dict[str, dict[Key, Curve]], models: Sequence[str], seed: int, reading: dict[str, Any], path: Path) -> None:
    """Change against gain on both models (first seed, means over the task groups), and the ratio for every task group.

    Between symbols the curves follow the power rule, below the first symbol the square law (dotted).
    """
    merged._style()
    ink, muted, grid = merged.INK, merged.MUTED, merged.GRID
    arms = (
        ("span64", "span of 64 atoms", merged.BLUE, "o"),
        ("free_r4", "unconfined, rank 4", merged.ORANGE, "s"),
        ("routed_lora_r4", "LoRA, one module per task", merged.AQUA, "^"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.35), gridspec_kw={"width_ratios": [1, 1, 1.12]})
    for ax, model, letter in zip(axes, MODELS, "ab"):
        for arm, _, color, marker in arms:
            mine = {k: c for k, c in curves.get(arm, {}).items() if (k[0], k[1]) == (model, seed)}
            if not mine:
                continue
            points = []
            for i in range(min(len(c["lift"]) for c in mine.values())):
                gain = cluster_means({k: {"entered": True, "x": c["lift"][i]} for k, c in mine.items()}, "x")
                ln_kl = cluster_means({k: {"entered": True, "x": math.log(c["kl"][i])} for k, c in mine.items()}, "x")
                points.append((sum(gain.values()) / len(gain), math.exp(sum(ln_kl.values()) / len(ln_kl))))
            j = next(i for i, (g, _k) in enumerate(points) if g >= SMALL_GAIN)
            low = [0.004 * (points[j][0] / 0.004) ** (t / 59) for t in range(60)]
            ax.plot(low, [points[j][1] * (g / points[j][0]) ** 2 for g in low], color=color, lw=1.3, ls=(0, (1.5, 1.5)), zorder=3)
            for (g0, k0), (g1, k1) in zip(points[j:], points[j + 1 :]):
                gains = [g0 + (g1 - g0) * t / 29 for t in range(30)]
                rising = 0 < g0 < g1
                shares = [math.log(g / g0) / math.log(g1 / g0) if rising else (g - g0) / (g1 - g0) for g in gains]
                ax.plot(gains, [k0 * (k1 / k0) ** s for s in shares], color=color, lw=1.6, zorder=3)
            ax.plot(*zip(*points[j:]), ls="none", marker=marker, ms=4.8, color=color, mec="white", mew=0.6, zorder=4)
            if arm in PRIMARY:
                left = arm == "span64"
                steps = next(iter(mine.values()))["step"]
                for i in range(j, j + (3 if left else 2)):
                    ax.annotate(
                        str(steps[i]), points[i], xytext=(-5 if left else 5, 3 if left else -3), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=6.6, color=ink,
                    )  # fmt: skip
        ax.set_yscale("log")
        ax.set_xlim(-1.05, 1.75)
        ax.set_ylim(1.2e-4, 5)
        ax.axvline(0, color=muted, lw=0.8, zorder=1)
        ax.grid(color=grid, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel("held-out gain on the task (nats)")
        ax.set_title(f"({letter}) {'Gemma-3-1B' if model == 'gemma3_1b' else 'Gemma-2-2B'}", loc="left")
    axes[0].set_ylabel("change on the base skills, KL (nats)")
    ax = axes[2]
    equal, last = reading["equal_gain"], reading["after_the_last_step"]
    order = sorted(equal["clusters"], key=lambda c: -equal["clusters"][c])
    for row, c in enumerate(order):
        y = len(order) - row
        ax.plot([equal["clusters"][c], last["clusters"][c]], [y, y], color=grid, lw=1.4, zorder=2)
        ax.plot(last["clusters"][c], y, "o", ms=4.2, mfc="white", mec=ink, mew=1, zorder=3)
        ax.plot(equal["clusters"][c], y, "o", ms=4.6, color=ink, zorder=4)
    for res, face in ((equal, ink), (last, "white")):
        if res["ci95"] is not None:
            ax.plot(res["ci95"], [-0.7, -0.7], color=ink, lw=1.4, zorder=3)
        ax.plot(res["ratio"], -0.7, "D", ms=5.4, mfc=face, mec=ink, mew=1.1, zorder=4)
    ax.axhline(0.25, color=grid, lw=0.8)
    ax.axvline(1, color=muted, lw=0.9, zorder=1)
    ax.set_yticks([*(len(order) - row for row in range(len(order))), -0.7])
    ax.set_yticklabels([*(_GROUP_LABELS[c] for c in order), "mean, 95%"], fontsize=6.2)
    ax.set_xscale("log")
    ax.set_xlim(0.09, 14)
    ax.set_ylim(-1.5, len(order) + 0.8)
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ax.set_xlabel("change, unconfined / span")
    ax.set_title("(c) By group of tasks", loc="left")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    handles = [mlines.Line2D([], [], color=color, marker=marker, ms=5, lw=1.6, mec="white", mew=0.6, label=label) for _, label, color, marker in arms]
    handles += [
        mlines.Line2D([], [], ls="none", marker="o", ms=4.8, color=ink, label="at equal gain"),
        mlines.Line2D([], [], ls="none", marker="o", ms=4.6, mfc="white", mec=ink, label="after equal steps"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.012), columnspacing=1.4, handletextpad=0.5, fontsize=6.9)
    fig.tight_layout(rect=(0, 0.065, 1, 1), w_pad=0.9)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _fmt(res: dict[str, Any]) -> str:
    if res["ratio"] is None:
        return "no cluster entered"
    ci = "no interval" if res["ci95"] is None else f"95% CI [{res['ci95'][0]:.2f}, {res['ci95'][1]:.2f}]"
    p = "" if res["p_two_sided"] is None else f", p = {res['p_two_sided']:.6f} against {res['null_ratio']:g}"
    return f"ratio {res['ratio']:.2f}, {ci}, {res['n_clusters']} clusters{p}"


def _flag(failed: Sequence[str]) -> str:
    return f"  [NOT TO BE READ AS IT STANDS, FAILED: {'; '.join(failed)}]" if failed else ""


def _mark(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def _geo_ratio(curves: dict[str, dict[Key, Curve]], a: str, b: str, model: str) -> float | None:
    """Geometric mean over tasks of the ratio of T0 KLs at the last snapshot."""
    keys = [k for k in curves.get(a, {}) if k[0] == model and k in curves.get(b, {})]
    logs = [math.log(curves[a][k]["kl"][-1] / curves[b][k]["kl"][-1]) for k in keys]
    return math.exp(sum(logs) / len(logs)) if logs else None


def analyze(cfgs: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    models = [model_tag(c) for c in cfgs]
    rows: dict[str, dict[run.Unit, dict[str, Any]]] = {}
    absent: list[str] = []
    for m, cfg in zip(models, cfgs):
        rows[m], missing = load_units(cfg, core._resolve_data_path(cfg, cfg["experiment"]["output_root"]))
        absent += missing
    seed0 = int(cfgs[0]["equal_gain"]["registered_split_seed"])
    train = [(m, u, r) for m in models for u, r in rows[m].items() if u.kind == "train"]
    routed = {(m, u.arm): r["routed"]["summary"] for m in models for u, r in rows[m].items() if u.kind == "routed"}
    curves: dict[str, dict[Key, Curve]] = {}
    for m, u, r in train:
        c = curve_of(r)
        if any(k is None or k <= 0.0 for k in c["kl"]):
            raise SystemExit(f"{m}/{u.stem}: a T0 KL is zero or missing, which is an error and not a number")
        curves.setdefault(u.arm, {})[(m, u.seed, u.suite, u.step)] = c

    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    # ----- checks, before any outcome -----
    say("## Checks")
    checks: dict[str, Any] = {}
    failed: list[str] = []  # those that concern the primary comparison
    states = sorted({(r["code"]["git_commit"][:8], (r["code"]["code_diff_sha256"] or "clean")[:8]) for _, _, r in train if "code" in r})
    n_rows = sum(len(rows[m]) for m in models)
    both_models = sorted(models) == sorted(MODELS)
    checks["complete"] = {"ok": not absent and both_models, "units": n_rows, "absent": absent, "models": models, "code_states": states}
    say(f"Check 0, campaign complete: {_mark(not absent and both_models)} ({n_rows} units of {', '.join(models)}, {len(absent)} absent; code states {states or 'not recorded'})")
    for a in absent[:20]:
        say(f"  absent: {a}")
    if absent:
        failed.append("campaign not complete")
    if not both_models:
        failed.append("the protocol asks for both models")

    reads: dict[tuple[str, str, int], list[str]] = {}
    for m, u, r in train:
        if u.arm in PRIMARY and u.seed != seed0:
            reads.setdefault((m, u.suite, u.step), []).append(str(r["read_init_sha256"]))
    ok = len(reads) == sum(run.N_TASKS.values()) * len(models) and all(len(v) == 2 and len(set(v)) == 1 for v in reads.values())
    checks["shared_read"] = {"ok": ok, "tasks": len(reads)}
    say(f"Check 0b, both main arms start from one read matrix at every seed but {seed0}: {_mark(ok)} ({len(reads)} tasks)")
    if not ok:
        failed.append("read matrices differ")

    checks["reproduction"] = []
    for m, cfg in zip(models, cfgs):
        for arm, want in stored_routed_kl(cfg).items():
            got = routed.get((m, arm), {}).get("final_forget_kl_t0")
            ok = got is not None and abs(got / want - 1.0) <= REPRODUCTION_TOLERANCE
            checks["reproduction"].append({"model": m, "arm": arm, "stored": want, "measured": got, "ok": ok})
            say(f"Check 1, routed T0 KL after T6 returns the stored value within 5%, {m} {arm}: {_mark(ok)} (stored {want:.4f}, now {got if got is None else format(got, '.4f')})")
            if not ok:
                failed.append(f"reproduction of {arm} on {m}")

    prim_pairs = compare_arms(curves, *PRIMARY)
    second_pairs = {ab: compare_arms(curves, *ab) for ab in SECOND_TESTS}
    checks["test_lift"] = {}
    own_failures: dict[tuple[str, str], list[str]] = {}
    for ab, pairs in {PRIMARY: prim_pairs, **second_pairs}.items():
        gaps = list(cluster_means(pairs, "test_lift_gap").values())
        gap = sum(gaps) / len(gaps) if gaps else None
        ok = gap is not None and abs(gap) <= TEST_LIFT_TOLERANCE
        name = "/".join(ab)
        spread = sum(abs(g) for g in gaps) / len(gaps) if gaps else None
        checks["test_lift"][name] = {"ok": ok, "mean_gap_nats": gap, "mean_absolute_gap_nats": spread}
        say(f"Check 2, test lift at the matched readings agrees within 0.1 nats, {name}: {_mark(ok)} (mean gap {'none' if gap is None else f'{gap:+.3f}, mean absolute gap over clusters {spread:.3f}'})")
        if not ok:
            (failed if ab == PRIMARY else own_failures.setdefault(ab, [])).append(f"test lift agreement of {name}")

    checks["slowed"] = []
    for m in models:
        ratio = _geo_ratio(curves, "free_r4_slow", "free_r4", m)
        loss = [r["snapshots"][-1]["loss_last3"] for mm, u, r in train if mm == m and u.arm == "free_r4_slow"]
        mean_loss = sum(loss) / len(loss) if loss else None
        ok = ratio is not None and mean_loss is not None and ratio <= 0.5 and mean_loss > 1.0
        checks["slowed"].append({"model": m, "final_kl_ratio": ratio, "final_loss": mean_loss, "ok": ok})
        values = "no units" if ratio is None else f"ratio {ratio:.2f}, loss {mean_loss:.2f}"
        say(f"Check 3, the slowed edit ends with at most half the T0 change and a loss above 1 nat, {m}: {_mark(ok)} ({values})")
        if not ok:
            own_failures.setdefault(SLOWED, []).append(f"slowed enough on {m}")

    norms: dict[str, float] = {}
    recorded = True
    for m in models:
        for arm in run.ARMS:
            per_unit = [[s.get("relative_edit_norm") for s in r["snapshots"]] for mm, u, r in train if (mm, u.arm) == (m, arm)]
            recorded &= all(x is not None and math.isfinite(x) for xs in per_unit for x in xs)
            finals = [xs[-1] for xs in per_unit if xs[-1] is not None]
            if finals:
                norms[f"{m} {arm}"] = sum(finals) / len(finals)
    checks["edit_norm"] = {"ok": bool(recorded and norms), "mean_at_last_step": norms}
    say(f"Check 4, relative norm of every edit on the T0 prompts recorded: {_mark(checks['edit_norm']['ok'])}")
    for k, v in norms.items():
        say(f"  {k}: {v:.4f} at the last step")

    early = {arm: 0 for arm in PRIMARY}
    n_readings = 0
    for p in prim_pairs.values():
        if p["entered"]:
            n_readings += len(LEVELS)
            for arm, n in zip(PRIMARY, p["early_readings"]):
                early[arm] += n
    say(f"Readings before the first snapshot, of {n_readings} per arm: {', '.join(f'{a} {n}' for a, n in early.items())}")
    fallen: dict[str, list[str]] = {}
    for ab, pairs in {PRIMARY: prim_pairs, **second_pairs}.items():
        out_names = [f"{m} seed {s} {su.upper()} T{st} (L* {p['l_star']:.3f})" for (m, s, su, st), p in pairs.items() if not p["entered"]]
        fallen["/".join(ab)] = out_names
        say(f"Below {MIN_GAIN} nats and left out, {'/'.join(ab)}: {'; '.join(out_names) if out_names else 'none'}")
    prim_clusters = cluster_means(prim_pairs, "ln_ratio")
    empty = [c for c in CLUSTERS if c not in prim_clusters]
    say(f"Clusters without an entry in the primary test: {', '.join(empty) if empty else 'none'}")

    # ----- outcome -----
    say()
    say("## Outcome")
    primary = infer(list(prim_clusters.values()), MARGIN)
    primary.update(verdict=decide(primary["ci95"], MARGIN), empty_clusters=empty, clusters={c: math.exp(v) for c, v in prim_clusters.items()})
    say(f"PRIMARY: claim (span protects at least twofold at equal gain) {primary['verdict']}: free_r4/span64 {_fmt(primary)}{_flag(failed)}")
    without = infer(list(cluster_means(prim_pairs, "ln_ratio_without_early").values()), MARGIN)
    say(f"  without the readings before the first snapshot: {_fmt(without)}{_flag(failed)}")
    allowed = within_no_advantage(primary["ci90"])
    ci90 = "no interval" if primary["ci90"] is None else f"[{primary['ci90'][0]:.2f}, {primary['ci90'][1]:.2f}]"
    say(f"  'no advantage at equal gain' may be written: {'yes' if allowed else 'no'} (90% CI {ci90} against [0.67, 1.50]){_flag(failed)}")
    for c, v in primary["clusters"].items():
        say(f"  {c}: {v:.2f}")

    say()
    say("Second family, Holm")
    second = {f"free_r4/span64 on {m}": infer(list(cluster_means(prim_pairs, "ln_ratio", m).values()), MARGIN) for m in models}
    flags = {k: list(failed) for k in second}
    base_failed = [f for f in failed if "test lift" not in f]
    for ab, null in SECOND_TESTS.items():
        name = "/".join(ab)
        second[name] = infer(list(cluster_means(second_pairs[ab], "ln_ratio").values()), null)
        flags[name] = base_failed + own_failures.get(ab, [])
    holm = holm_adjust({k: v["p_two_sided"] for k, v in second.items() if v["p_two_sided"] is not None})
    for name, res in second.items():
        res["p_holm"] = holm.get(name)
        verdict = ""
        if res["p_holm"] is not None:
            side = "below" if res["ratio"] < res["null_ratio"] else "above"
            verdict = f", Holm p = {res['p_holm']:.6f}: " + (f"{side} {res['null_ratio']:g}" if res["p_holm"] < 0.05 else f"not told from {res['null_ratio']:g}")
        say(f"  {name}: {_fmt(res)}{verdict}{_flag(flags[name])}")
    slowed_again = second_reading(curves, *SLOWED, models)["equal_gain"] if recorded else None
    if slowed_again is not None and slowed_again["ratio"] is not None:
        say(f"    second reading (power of the gain) of {'/'.join(SLOWED)}, described: {_fmt(slowed_again)}{_flag(flags['/'.join(SLOWED)])}")
    slowed = second["/".join(SLOWED)]
    slowed["same_curve"] = within_no_advantage(slowed["ci90"])
    say(f"  'the slowed edit follows the curve of the unconfined one' may be written: {'yes' if slowed['same_curve'] else 'no'} "
        f"(90% CI within [0.67, 1.50]){_flag(flags['/'.join(SLOWED)])}")

    say()
    say("Described, not tested")
    loreft = infer(list(cluster_means(compare_arms(curves, "routed_loreft_r4", "span64"), "ln_ratio").values()), None)
    say(f"  routed_loreft_r4/span64 on Suite C1: {_fmt(loreft)}")
    described = []
    for (m, arm), s in routed.items():
        described.append({"model": m, "arm": arm, "kl_t0_t5": s["final_forget_kl_t0_t5"], "wiki_kl": s["t6_wiki_kl"], "t0_top1": s["t0_final_top1"], "t0_top1_base": s["t0_top1"]})
        say(
            f"  behind the router after T6, {m} {arm}: KL on T0 to T5 {s['final_forget_kl_t0_t5']:.4f} (O-LoRA {OLORA_KL_T0_T5.get(m, math.nan):.3f}), "
            f"WikiText-2 KL {s['t6_wiki_kl']:.5f}, top-1 on T0 {s['t0_final_top1']:.4f} (base {s['t0_top1']:.4f})"
        )
    if curves:
        draw_curves(curves, models, seed0, out)
        say("Curves: equal_gain_curves.png and .pdf")

    power: dict[str, Any] = {"free_r4/free_r4_slow at equal gain": slowed_again}
    if recorded and prim_clusters:
        say()
        say("## Second reading, after the result was known: the change as a power of the gain")
        lora, loreft_pair = ("routed_lora_r4", PRIMARY[1]), ("routed_loreft_r4", PRIMARY[1])
        full = second_reading(curves, *PRIMARY, models)
        reduced = second_reading(curves, *PRIMARY, models, without=FIXED_FORMAT)
        for line in second_reading_lines(full, reduced):
            say(line + (_flag(failed) if not line.startswith(" ") else ""))
        power.update({"/".join(PRIMARY): full, "/".join(PRIMARY) + " without the fixed-format tasks": reduced})
        for ab in (lora, loreft_pair):
            both = [second_reading(curves, *ab, models, without=w) for w in ((), FIXED_FORMAT)]
            power.update({"/".join(ab): both[0], "/".join(ab) + " without the fixed-format tasks": both[1]})
            say(
                f"{'/'.join(ab)} at equal gain: {_fmt(both[0]['equal_gain'])}, below one in {both[0]['equal_gain']['n_below_one']} "
                f"(without the fixed-format tasks {_fmt(both[1]['equal_gain'])})"
            )
        power["gains"] = {arm: gains_of_arm(curves[arm]) for arm in PRIMARY}
        for arm, g in power["gains"].items():
            say(
                f"{arm}: best gain {g['best_lift']:+.2f} nats at step {g['median_step_of_best']:g} in the median, "
                f"gain after the last step {g['last_lift']:+.2f}"
            )
        if sorted(models) == sorted(MODELS):
            draw_equal_gain_figure(curves, models, seed0, full, out / "c1_equal_gain.png")
            say("Figure of the merged manuscript: c1_equal_gain.png")

    result = {
        "experiment": run.EXPERIMENT,
        "checks": checks,
        "failed_checks": failed + [f for v in own_failures.values() for f in v],
        "early_readings": early,
        "fallen_out": fallen,
        "primary": primary,
        "primary_without_early_readings": without,
        "no_advantage_sentence_allowed": bool(allowed),
        "second_family": second,
        "described": {"routed_loreft_r4/span64": loreft, "routed": described},
        "second_reading": power,
        "pairs": {"/".join(ab): [{"unit": list(k), **p} for k, p in ps.items()] for ab, ps in {PRIMARY: prim_pairs, **second_pairs}.items()},
    }
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "P4_EQUAL_GAIN_REPORT.md").write_text(f"# Span against unconfined edit at equal gain\n\n{body}\n", encoding="utf-8")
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
    own_folders = {core._resolve_data_path(c, c["experiment"]["output_root"]).resolve() for c in cfgs}
    foreign = [p.name for p in out.iterdir() if (p.name not in OWN_FILES if p.is_file() else p.resolve() not in own_folders)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    if (out / "analysis.json").exists() and not args.overwrite:
        raise SystemExit(f"{core._repo_rel_posix(out)} already holds an analysis; give another --out, or --overwrite to replace it")
    out.mkdir(parents=True, exist_ok=True)
    analyze(cfgs, out)


if __name__ == "__main__":
    main()

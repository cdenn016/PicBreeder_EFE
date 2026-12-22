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
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")  # before torch and NumPy are imported

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p4_equal_gain as run  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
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
OWN_FILES = {"analysis.json", "P4_EQUAL_GAIN_REPORT.md", "equal_gain_curves.png", "equal_gain_curves.pdf"}

# Six tasks of C1; the conflicting pairs T1/T2 to T7/T8 of C2 count once; T9 to T12 and T13 to T16 are single.
CLUSTERS = (
    [f"C1 T{i}" for i in range(1, 7)] + [f"C2 T{i}/T{i + 1}" for i in (1, 3, 5, 7)] + [f"C2 T{i}" for i in range(9, 17)]
)

Key = tuple[str, int, str, int]  # model, seed, suite, step
Curve = dict[str, list[float]]  # "lift", "kl", "test", one value per snapshot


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
    path = core._resolve_repo_path(exp["registered_run"]) / "runs" / f"c1_seed_{int(eg['registered_split_seed'])}.json"
    stored = core._read_json_or_none(path)
    if stored is None:
        raise SystemExit(f"cannot read the registered run {path}")
    names = {"span64": f"dyn_sae_m{eg['span_atoms']}", "free_r4": f"kv_free_r{eg['rank']}_l{cfg['model']['hook_layer']}"}
    return {arm: float(stored["arms"][name]["summary"]["t0_final_forget_kl"]) for arm, name in names.items()}


def curve_of(row: dict[str, Any]) -> Curve:
    s = row["snapshots"]
    return {k: [x[f] for x in s] for k, f in (("lift", "lift_matching"), ("kl", "kl_t0"), ("test", "lift_test"))}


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
        rows[m], missing = load_units(cfg, core._resolve_repo_path(cfg["experiment"]["output_root"]))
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
    args = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cfgs = [run.load_config(c) for c in args.configs]
    out = core._resolve_repo_path(args.out)
    own_folders = {core._resolve_repo_path(c["experiment"]["output_root"]).resolve() for c in cfgs}
    foreign = [p.name for p in out.iterdir() if (p.name not in OWN_FILES if p.is_file() else p.resolve() not in own_folders)] if out.exists() else []
    if foreign:
        raise SystemExit(f"refusing to write into {out}: it holds other files ({', '.join(foreign[:5])})")
    out.mkdir(parents=True, exist_ok=True)
    analyze(cfgs, out)


if __name__ == "__main__":
    main()

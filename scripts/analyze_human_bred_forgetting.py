r"""Do networks that people bred forget less than rewirings of their own parts? (Paper 1, protocol 8, stage 2)

Specification: section 8 of ``docs/hypotheses_2026-12-21_protocols.md``. Input: the output folder of
``scripts/run_cyclic_forgetting.py --group human_bred --graph-only --cycles 10``. With $F$ the held-out error averaged
over the ten cycles and $M$ the mean squared change that the task requests inside its rectangle, the outcome of a
network $i$ with rewirings $r_{i1}, r_{i2}$ is

$$ d_i = \ell(i) - \tfrac12 \big( \ell(r_{i1}) + \ell(r_{i2}) \big), \qquad \ell = \log_{10}(F / M), $$

and its lead is $-d_i$, which is positive if the bred network forgets less. Test: two-sided sign-flip over
founding roots (the mean over the networks of a root) with 1,000,000 random sign vectors. The 95% t interval of the mean lead decides: refuted if its upper limit lies below
$\log_{10} 2$, else supported if its lower limit lies above zero, else undecided. If both criteria are met, the
refutation counts and the size is printed. The same against the neutral growth comes second and decides nothing.

A network counts in the primary outcome if both of its rewirings have a task. The checks are printed before the
outcome, failed ones are named in the verdict line, and an incomplete run is refused. ``--dry-run`` checks the inputs
and prints no outcome. Outputs: ``analysis.json`` with a provenance sidecar and ``REPORT.md`` in the input folder.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.provenance import build_provenance, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import paired_t_interval, sample_sd  # noqa: E402

DEFAULT_OUTPUT = "outputs/paper1/cyclic_forgetting_human_bred"
DEFAULT_STORED = "outputs/paper1/cyclic_forgetting"
REFUTE_BELOW = math.log10(2.0)
SIGN_VECTORS, SIGN_SEED = 1_000_000, 20_261_222
LOG_FLOOR = 1e-9  # on the held-out error, as in scripts/analyze_cyclic_forgetting.py
REDRAW_TOL = 1e-8  # held-out error before training; the stored graph runs start below 3e-12
# Own minus mean of the rewirings after ten cycles, as the protocol quotes it from the stored runs.
STORED_TEN_CYCLES = {"skull": 0.93, "butterfly": -1.25, "apple": -1.21}
STORED_TOL = 0.006
TARGETS_REACHED = 0.9  # as in the stored analysis; used for a sensitivity reading only
# The design of the protocol; every other value is marked in the verdict line.
PROTOCOL: dict[str, Any] = {
    "group": "human_bred", "num_networks": 60, "max_hidden": 35, "rewirings": 2, "growths": 1, "rewired_per_genome": 2,
    "render_size": 112, "num_gradations": 6, "delta": 1.0, "box_mass": 0.95, "box_pad": 1, "cycles": 10, "lr": 1e-4, "warmup_iters": 25,
    "max_iters": 300, "loss_threshold": 3e-3, "graph_only": True, "loss_render": "rectangle",
    "task_tiers": [{"max_area": 0.25, "min_inside_mse": 0.02, "max_outside_mse": 0.002, "min_weight_abs": 1e-12},
                   {"max_area": 0.50, "min_inside_mse": 0.02, "max_outside_mse": 0.002, "min_weight_abs": 1e-12}],
}


# --- statistics -----------------------------------------------------------------------------------------------------

def random_sign_flip(d: Sequence[float] | np.ndarray, draws: int = SIGN_VECTORS, seed: int = SIGN_SEED) -> float:
    r"""Two-sided sign-flip p-value from random sign vectors, $p = (1 + \#\{|S_s| \ge |S_{\text{obs}}|\}) / (1 + \text{draws})$.

    Sums within a relative $10^{-12}$ of the observed one count as extreme, as in ``stats.sign_flip_pvalues``.
    The sums are taken with torch in float64, because a NumPy matrix product can crash once torch is loaded.
    """
    x = np.asarray(d, dtype=np.float64)
    limit = abs(float(x.sum())) - 1e-12 * float(np.abs(x).sum())
    values = torch.from_numpy(x)
    rng, extreme, left = np.random.default_rng(seed), 0, int(draws)
    while left:
        n = min(left, 100_000)
        signs = torch.from_numpy(2.0 * rng.integers(0, 2, size=(n, x.size), dtype=np.int8) - 1.0)  # (n, networks)
        extreme += int(torch.count_nonzero((signs @ values).abs() >= limit))
        left -= n
    return (1 + extreme) / (1 + int(draws))


def decide(lead_low: float, lead_high: float) -> str:
    """Decision rule of stage 2 on the interval of the lead in decades; if both criteria are met, the refutation counts."""
    if lead_high < REFUTE_BELOW:
        return "refuted"
    return "supported" if lead_low > 0.0 else "undecided"


def contrast(d: Sequence[float]) -> dict[str, Any] | None:
    """Mean of own minus null, its lead with a 95% t interval, and the sign-flip p; ``None`` below two units."""
    if len(d) < 2:
        return None
    lo, hi = paired_t_interval(d)
    return {"n": len(d), "mean_own_minus_null": float(np.mean(d)), "sd": sample_sd(d), "lead_low": -hi, "lead_high": -lo,
            "forgets_less": int(np.sum(np.asarray(d) < 0)), "p_two_sided": random_sign_flip(d), "sign_vectors": SIGN_VECTORS}


# --- stored files ---------------------------------------------------------------------------------------------------

def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def log_error(unit: dict[str, Any], cycles: int, per_change: bool = True) -> float:
    r"""$\log_{10}(F / M)$, or $\log_{10} F$, with $F$ the held-out error averaged over the first ``cycles`` cycles."""
    f = max(float(np.mean(unit["report"]["val_mse_per_cycle"][:cycles])), LOG_FLOOR)
    return math.log10(f / float(unit["task"]["inside_mse"]) if per_change else f)


def stored_ten_cycles(stored: Path) -> dict[str, float]:
    """Own minus mean of the rewirings for the three released networks, from their stored runs read after ten cycles."""
    root, out = stored / "units" / "forget", {}
    for name in STORED_TEN_CYCLES:
        own = log_error(_json(root / "picbreeder" / f"{name}__graph.json"), 10)
        out[name] = own - float(np.mean([log_error(_json(p), 10) for p in sorted((root / "rewired").glob(f"{name}_r*__graph.json"))]))
    return out


def load_run(out_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Both indices, the units by group and name, and what is missing or does not belong to the run."""
    paths = [out_dir / "sweeps_index.json", out_dir / "forget_index.json"]
    if absent := [f"{p} is absent" for p in paths if not p.exists()]:
        return {}, {}, {}, absent
    sweeps, forget = map(_json, paths)
    problems = [] if forget["settings"]["sweeps_settings_key"] == sweeps["settings_key"] else ["the two indices belong to different runs"]
    units = {}
    for r in forget["runs"]:
        path = out_dir / r["path"]
        unit = _json(path) if path.exists() else None
        if unit is None:
            problems.append(f"{r['name']}: no unit")
        elif unit["settings_key"] != forget["settings_key"] or unit["treatment"] != "graph":
            problems.append(f"{r['name']}: its unit belongs to another run")
        else:
            units[r["group"], r["name"]] = unit
    return sweeps, forget, units, problems


# --- analysis -------------------------------------------------------------------------------------------------------

def analyze(sweeps: dict[str, Any], forget: dict[str, Any], units: dict[tuple[str, str], dict[str, Any]], stored: Path) -> tuple[dict[str, Any], list[str]]:
    """Checks first, then the outcome; returns the JSON report and the printed lines."""
    lines: list[str] = []
    failed: list[str] = []

    def _say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    def _check(number: int, passed: bool, text: str) -> None:
        if not passed:
            failed.append(f"CHECK {number}")
        _say(f"CHECK {number} [{'PASS' if passed else 'FAIL'}] {text}")

    settings = {**sweeps["settings"], **forget["settings"]}
    departures = [f"{k} {settings.get(k)}" for k, v in PROTOCOL.items() if settings.get(k) != v]
    departs = f" [NOT THE PROTOCOL: {'; '.join(departures)}]" if departures else ""
    cycles = int(settings["cycles"])

    start = max(float(u["report"]["val_mse_initial"]) for u in units.values())
    _check(1, start <= REDRAW_TOL, f"every graph draws its own picture before training: largest held-out error {start:.1e}, allowed {REDRAW_TOL:.0e}")
    try:
        old = stored_ten_cycles(stored)
        _check(2, all(abs(old[n] - v) <= STORED_TOL for n, v in STORED_TEN_CYCLES.items()),
               "the outcome computed on the stored runs of the released networks, ten cycles: "
               + ", ".join(f"{n} {old[n]:+.2f} (protocol {v:+.2f})" for n, v in STORED_TEN_CYCLES.items()))
    except FileNotFoundError as exc:
        _check(2, False, f"not computed, a stored unit is absent: {exc.filename}")
    warning = f" [NOT VALID AS IT STANDS: {', '.join(failed)} failed]" if failed else ""

    # Networks and their children.
    own = {n: u for (g, n), u in units.items() if g == "human_bred"}
    root = {u["name"]: u["root"] for u in sweeps["units"] if u["group"] == "human_bred"}
    children = {g: {n: [u for (h, _), u in sorted(units.items()) if h == g and u["parent"] == n] for n in own} for g in ("rewired", "grown")}
    wanted, counts, skipped = int(settings["num_networks"]), sweeps["counts"], sweeps["skipped"]
    _say(f"Networks: {len(own)} of {wanted} with at most {settings['max_hidden']} hidden nodes and a first-tier task; {counts['screened']} screened of "
         f"{counts['within_size']} within the size, {sum(s['tier'] == 2 for s in skipped)} skipped with a second-tier task and "
         f"{sum(s['tier'] is None for s in skipped)} without a task" + ("" if len(own) >= wanted else "; fewer than wanted qualify and all of them are used"))
    both = [n for n in own if len(children["rewired"][n]) == int(settings["rewired_per_genome"])]
    some = [n for n in own if children["rewired"][n]]
    grown = [n for n in own if children["grown"][n]]
    second_tier = {g: sum(u["tier"] == 2 for us in children[g].values() for u in us) for g in children}
    _say(f"Children with a task: both rewirings for {len(both)} networks, one for {len(some) - len(both)}, none for {len(own) - len(some)}; the growth for "
         f"{len(grown)}; second-tier tasks among them {second_tier['rewired']} and {second_tier['grown']}")

    def _difference(names: Sequence[str], group: str, per_change: bool = True) -> list[float]:
        return [log_error(own[n], cycles, per_change) - float(np.mean([log_error(u, cycles, per_change) for u in children[group][n]])) for n in names]

    def _by_root(names: Sequence[str], group: str, per_change: bool = True) -> dict[str, Any] | None:
        """The contrast with the founding root as the unit: the mean over the networks of a root."""
        values: dict[str, list[float]] = {}
        for n, d in zip(names, _difference(names, group, per_change)):
            values.setdefault(root[n], []).append(d)
        c = contrast([float(np.mean(v)) for v in values.values()])
        return None if c is None else {**c, "networks": len(names)}

    def _text(c: dict[str, Any] | None) -> str:
        if c is None:
            return "not computed, fewer than two founding roots"
        d = c["mean_own_minus_null"]
        return (f"own minus null {d:+.3f} decades (SD {c['sd']:.2f}, {c['networks']} networks of {c['n']} founding roots), lead {-d:+.3f} [{c['lead_low']:+.3f}, {c['lead_high']:+.3f}], i.e. factor "
                f"{10**-d:.2f} [{10**c['lead_low']:.2f}, {10**c['lead_high']:.2f}]; forgets less on {c['forgets_less']}; sign-flip p = {c['p_two_sided']:.2g}")

    differences = {"rewirings": dict(zip(both, _difference(both, "rewired"))), "growth": dict(zip(grown, _difference(grown, "grown")))}
    primary = _by_root(both, "rewired")
    if primary is None:
        raise SystemExit("fewer than two founding roots have a network with both rewirings; no outcome.")
    verdict = primary["verdict"] = decide(primary["lead_low"], primary["lead_high"])
    _say(f"PRIMARY against the mean of two rewirings: {_text(primary)}{departs}")
    met_both = "; both criteria are met, the refutation counts" if verdict == "refuted" and primary["lead_low"] > 0 else ""
    _say(f"VERDICT: {verdict}; lead over the rewirings by a factor {10**-primary['mean_own_minus_null']:.2f} "
         f"[{10**primary['lead_low']:.2f}, {10**primary['lead_high']:.2f}], bound 2{met_both}{warning}{departs}")
    second = _by_root(grown, "grown")
    _say(f"SECOND against the neutral growth, decides nothing: {_text(second)}{warning}{departs}")
    missed = {n for (_, n), u in units.items() if u["report"]["threshold_rate"] < TARGETS_REACHED}
    learned = [n for n in both if n not in missed and not any(u["name"] in missed for u in children["rewired"][n])]
    sensitivity = {"any_rewiring": _by_root(some, "rewired"), "error_not_divided_by_change": _by_root(both, "rewired", per_change=False),
                   "targets_reached": _by_root(learned, "rewired")}
    _say(f"Sensitivity, networks with at least one rewiring that has a task: {_text(sensitivity['any_rewiring'])}")
    _say(f"Sensitivity, held-out error not divided by the requested change: {_text(sensitivity['error_not_divided_by_change'])}")
    _say(f"Sensitivity, networks that like both rewirings reached {100 * TARGETS_REACHED:.0f}% of their targets: {_text(sensitivity['targets_reached'])}")
    by_group = {g: [u for (h, _), u in units.items() if h == g] for g in ("human_bred", "rewired", "grown")}
    described = {g: {"runs": len(us), "median_log10": float(np.median([log_error(u, cycles) for u in us])),
                     "targets_reached": float(np.mean([u["report"]["threshold_rate"] for u in us])),
                     "missed_targets": sum(u["name"] in missed for u in us),
                     "at_floor": sum(np.mean(u["report"]["val_mse_per_cycle"]) < LOG_FLOOR for u in us)} for g, us in by_group.items() if us}
    _say("Described: " + "; ".join(f"{g} {v['runs']} runs, median {v['median_log10']:+.2f}, targets reached {100 * v['targets_reached']:.0f}%, {v['missed_targets']} runs below {100 * TARGETS_REACHED:.0f}%, "
                                   f"{v['at_floor']} at the floor of {LOG_FLOOR:.0e}" for g, v in described.items()))
    report = {"experiment": "human_bred_forgetting", "protocol_design": not departures, "departures": departures, "failed_checks": failed,
              "networks": {"wanted": wanted, "used": len(own), "both_rewirings": len(both), "growth": len(grown), **counts},
              "primary": primary, "second_growth": second, "sensitivity": sensitivity, "described": described, "differences": differences,
              "refute_below_decades": REFUTE_BELOW, "sign_seed": SIGN_SEED}
    return report, lines


def _path(text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else REPO_ROOT / p


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output-dir", type=_path, default=DEFAULT_OUTPUT, help="Folder of the run; the analysis is written into it.")
    p.add_argument("--stored-dir", type=_path, default=DEFAULT_STORED, help="Stored runs of the released networks, for check 2.")
    p.add_argument("--dry-run", action="store_true", help="Check the inputs; compute no outcome and write nothing.")
    args = p.parse_args(argv)
    sweeps, forget, units, problems = load_run(args.output_dir)
    if args.dry_run:
        print(f"{len(units)} complete units in {args.output_dir}; {SIGN_VECTORS} sign vectors, seed {SIGN_SEED}; stored runs in {args.stored_dir}")
        for text in problems:
            print(f"  problem: {text}")
        print(f"READY: {f'no, {len(problems)} problems' if problems else 'yes'}")
        return
    if problems:
        raise SystemExit("no analysis:\n  " + "\n  ".join(problems))
    report, lines = analyze(sweeps, forget, units, args.stored_dir)
    path = args.output_dir / "analysis.json"
    write_json_atomic(path, report)
    write_provenance(path, build_provenance({"protocol": PROTOCOL, "sign": [SIGN_VECTORS, SIGN_SEED], "refute_below": REFUTE_BELOW}, repo_root=REPO_ROOT,
                                            upstream={"forget_index": file_sha256(args.output_dir / "forget_index.json"), "settings_key": forget["settings_key"]}))
    (args.output_dir / "REPORT.md").write_text("# Forgetting of networks that people bred\n\n" + "\n\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path} and REPORT.md")


if __name__ == "__main__":
    main()

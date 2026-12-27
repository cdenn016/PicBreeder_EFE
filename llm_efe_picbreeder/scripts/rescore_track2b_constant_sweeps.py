r"""Track 2B: score the constant sweeps of a stored run again, judged by execution and not by the length of the text.

``Fact(r)`` of a sweep counts as zero if one of its steps has an execution penalty below -0.05. With the length limit in
force this includes programs that run correctly but print two tokens more than the limit, which a new value of a
constant can add. This script rebuilds the swept programs from the stored run files, reads them with the same model, the
same views and the same functions as the run did, and reports for every arm the registered ``Fact(r)`` beside the one in
which a sweep is judged by its execution only. Nothing is searched, and the stored folders are not written to.

All sweeps are scored again and not only those that were zeroed, so that the stored values serve as a check: they must
be returned within ``TOLERANCE``, or no result is read. The programs swept in a run are its three best niche heads. An
arm with fewer niches (Direct-Goal) swept programs that were not stored; its sweeps are scored as far as they can be
rebuilt, and no mean of that arm is formed.

Reading rule. The registered clause compares the mean over five seeds of Cascading with that of the random null and
stays as it was scored. Beside it stands the same comparison with sweeps judged by execution. A lead of Cascading
counts as shown only if it holds on every seed and the 95% paired-t interval of the difference excludes zero.

Usage (the stored runs lie in another checkout)::

    python llm_efe_picbreeder/scripts/rescore_track2b_constant_sweeps.py --root <checkout with the stored runs> --dry-run
    python llm_efe_picbreeder/scripts/rescore_track2b_constant_sweeps.py --root <checkout with the stored runs>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "6")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase6_track2b_dsl as phase6  # noqa: E402

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.provenance import build_provenance, file_sha256, json_sha256, write_provenance  # noqa: E402
from llm_efe_picbreeder.diagnostics.ufr_suite import paired_seed_stats  # noqa: E402
from llm_efe_picbreeder.substrates.track2b_dsl import ASTMacroLibrary, ProgramAST  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG = "llm_efe_picbreeder"
DEFAULT_CONFIG = REPO_ROOT / PKG / "configs" / "phase6_track2b_dsl_full_input.yaml"
DEFAULT_OUTPUT = "outputs/paper2/phase6_track2b_dsl_full_input_sweeps_by_execution"
FULL_NULL = "random_ast_null_full_budget"  # label of the null read from --null-run-dir
TOLERANCE = 0.01  # the model runs in BF16, whose rounding depends on how the work is split


def stored_programs(run: Mapping[str, Any], top_k: int) -> tuple[list[ProgramAST], ASTMacroLibrary | None, bool]:
    """The swept programs of one stored run in their order, the macros they call, and whether they are complete."""
    library = ASTMacroLibrary.from_dict(run["macro_library"]) if run["arm"] == "cascading_ast_stitch" else None
    if "swept_programs_json" in run:
        return [ProgramAST.from_dict(json.loads(p)) for p in run["swept_programs_json"]], library, True
    heads = [ProgramAST.from_dict(e["ast_dict"]) for e in run["top1_elites"][:top_k]]  # stored best first, as the archive ranks them
    return heads, library, len(heads) == top_k


def expected_sweeps(run: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Active sweeps of the programs that can be rebuilt, found by running them, and the stored value of each."""
    a = cfg["audits"]
    programs, library, complete = stored_programs(run, int(a["sweep_top_k_elites_per_seed"]))
    deltas = np.linspace(-float(a["sweep_delta_radius"]), float(a["sweep_delta_radius"]), int(a["sweep_steps"]))
    active = sum(
        is_active
        for p in programs
        for *_, is_active in phase6.constant_sweeps(p, deltas, max_params=int(a["sweep_max_params_per_elite"]), macro_library=library)
    )
    stored = [float(x) for x in run["theta_sweeps"]["per_sweep_fact_r"]]
    return {"programs": len(programs), "complete": complete, "active": active, "stored": stored[:active],
            "count_agrees": active == len(stored) if complete else active <= len(stored)}


def rescore_run(run: Mapping[str, Any], evaluator: Any, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Sweeps of one stored run, scored by the function and with the settings of the run."""
    a = cfg["audits"]
    programs, library, complete = stored_programs(run, int(a["sweep_top_k_elites_per_seed"]))
    evaluator.clear_caches()
    evaluator.macro_library = library
    rep = phase6.run_theta_const_sweeps(
        programs, evaluator, macro_library=library, max_params_per_elite=int(a["sweep_max_params_per_elite"]), num_steps=int(a["sweep_steps"]),
        delta_radius=float(a["sweep_delta_radius"]), fixed_view_names=bool(a.get("sweep_fixed_view_names", False)),
    )
    return {"complete": complete, "per_sweep": rep["per_sweep"], "input_stats": dict(evaluator.input_stats)}


def check_unit(unit: Mapping[str, Any], run: Mapping[str, Any], cfg: Mapping[str, Any]) -> list[tuple[str, bool, str]]:
    """The rebuilt programs sweep as stored, the stored values are returned, and no text was cut."""
    want = expected_sweeps(run, cfg)
    got = [float(s["fact_r"]) for s in unit["per_sweep"]]
    off = [abs(a - b) for a, b in zip(got, want["stored"])]
    return [
        ("number of active sweeps", want["count_agrees"] and len(got) == want["active"], f"{len(got)} of {len(run['theta_sweeps']['per_sweep_fact_r'])} stored"),
        ("stored values returned", len(got) == len(want["stored"]) and all(d <= TOLERANCE for d in off), f"largest difference {max(off, default=0.0):.1e}"),
        ("no text cut", unit["input_stats"]["programs_truncated"] == 0, f"longest {unit['input_stats']['max_tokens']} tokens"),
    ]


def comparison(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Paired seeds, higher is better, with what counts as shown."""
    st = paired_seed_stats(a, b, higher_is_better=True).to_dict()
    return {**st, "mean_is_higher": bool(st["a_mean"] > st["b_mean"]), "lead_shown": bool(st["a_wins"] == st["n"] and st["ci95_diff_lo"] > 0.0)}


def analyze(units: Mapping[str, Mapping[int, Mapping[str, Any]]], runs: Mapping[str, Mapping[int, Mapping[str, Any]]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Checks, then the clause as registered and with sweeps judged by execution; the latter only if every check holds."""
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    checks = [
        {"arm": arm, "seed": s, "check": name, "holds": bool(ok), "detail": detail}
        for arm in units for s in seeds for name, ok, detail in check_unit(units[arm][s], runs[arm][s], cfg)
    ]
    out: dict[str, Any] = {"seeds": seeds, "checks": checks, "all_checks_hold": all(c["holds"] for c in checks)}
    if not out["all_checks_hold"]:
        return out

    def mean(xs: Sequence[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    arms: dict[str, Any] = {}
    for arm, by_seed in units.items():
        sweeps = [x for s in seeds for x in by_seed[s]["per_sweep"]]
        arms[arm] = {
            "complete": all(by_seed[s]["complete"] for s in seeds),
            "active_sweeps": len(sweeps),
            "zero_because": {k: sum(x["zero_because"] == k for x in sweeps) for k in ("length", "execution", "no change of the scores")},
            "zeroed_for_length": [
                {"seed": s, **{k: x[k] for k in ("genome_id", "param_kind", "param_target_id", "max_tokens", "fact_r_by_execution")}}
                for s in seeds for x in by_seed[s]["per_sweep"] if x["zero_because"] == "length"
            ],
        }
        if arms[arm]["complete"]:
            arms[arm]["registered"] = [mean([x["fact_r"] for x in by_seed[s]["per_sweep"]]) for s in seeds]
            arms[arm]["by_execution"] = [mean([x["fact_r_by_execution"] for x in by_seed[s]["per_sweep"]]) for s in seeds]
    out["arms"] = arms
    casc = arms["cascading_ast_stitch"]
    out["clause"] = {
        null: {how: comparison(casc[how], arms[null][how]) for how in ("registered", "by_execution")}
        for null in ("random_ast_null", FULL_NULL) if null in arms
    }
    return out


def report(result: Mapping[str, Any]) -> str:
    """Markdown report; checks before results."""
    lines = ["# Track 2B: constant sweeps judged by execution", "", "## Checks", "", "| Arm | Seed | Check | Holds | Detail |", "| :--- | :---: | :--- | :---: | :--- |"]
    lines += [f"| `{c['arm']}` | {c['seed']} | {c['check']} | {'yes' if c['holds'] else '**NO**'} | {c['detail']} |" for c in result["checks"]]
    if not result["all_checks_hold"]:
        return "\n".join([*lines, "", "A check fails; no result is read."]) + "\n"
    lines += [
        "", "## Sweeps", "", "| Arm | Active sweeps | Zero for length | Zero for execution | Zero, scores unchanged | Fact(r) registered | Fact(r) by execution |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm, a in result["arms"].items():
        means = [f"{sum(a[k]) / len(a[k]):.4f}" if k in a else "not all programs stored" for k in ("registered", "by_execution")]
        z = a["zero_because"]
        lines.append(f"| `{arm}` | {a['active_sweeps']} | {z['length']} | {z['execution']} | {z['no change of the scores']} | {means[0]} | {means[1]} |")
    lines += ["", "Sweeps that were zero for their length:", "", "| Arm | Seed | Program | Constant | Longest text | Fact(r) by execution |", "| :--- | :---: | :---: | :--- | :---: | :---: |"]
    for arm, a in result["arms"].items():
        lines += [
            f"| `{arm}` | {x['seed']} | {x['genome_id']} | {x['param_kind']} {x['param_target_id']} | {x['max_tokens']} | {x['fact_r_by_execution']:.4f} |"
            for x in a["zeroed_for_length"]
        ]
    lines += [
        "", "## Clause: Fact(r) of Cascading exceeds that of the random null", "",
        "| Null | Sweeps | Cascading | Null mean | Difference [95%] | Seeds | p | Mean higher | Lead shown |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for null, by_how in result["clause"].items():
        for how, st in by_how.items():
            lines.append(
                f"| `{null}` | {'as registered' if how == 'registered' else 'by execution'} | {st['a_mean']:.4f} | {st['b_mean']:.4f} | {st['diff_mean']:+.4f} "
                f"[{st['ci95_diff_lo']:+.4f}, {st['ci95_diff_hi']:+.4f}] | {st['a_wins']}/{st['n']} | {st['p_two_sided']:.4f} | {'yes' if st['mean_is_higher'] else 'no'} | {'yes' if st['lead_shown'] else 'no'} |"
            )
    lines += ["", "The clause of the plan is scored with the sweeps as registered; the other line stands beside it and changes no verdict.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="configuration of the stored run")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="checkout that holds the stored runs and the Phase 0 artifact")
    parser.add_argument("--null-run-dir", type=Path, default=None, help="output folder of a random null with the full budget, read beside the stored one")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-threads", type=int, default=None, help="default: that of the stored run")
    parser.add_argument("--dry-run", action="store_true", help="rebuild and run the programs without the model, compare the number of sweeps, write nothing")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = args.root.resolve() / PKG
    stored_dir = base / cfg["experiment"]["output_dir"]
    out_dir = args.output_dir or base / DEFAULT_OUTPUT
    if out_dir.resolve() in {d.resolve() for d in (stored_dir, args.null_run_dir) if d is not None}:
        parser.error("the output folder is a folder of stored runs")
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    files = {arm: {s: stored_dir / "runs" / f"{arm}_seed{s}.json" for s in seeds} for arm in phase6.ALL_ARMS}
    if args.null_run_dir is not None:
        files[FULL_NULL] = {s: args.null_run_dir / "runs" / f"random_ast_null_seed{s}.json" for s in seeds}
    runs = {arm: {s: json.loads(p.read_text(encoding="utf-8")) for s, p in by_seed.items()} for arm, by_seed in files.items()}

    if args.dry_run:
        total, ok = 0, True
        for arm, by_seed in runs.items():
            for s, run in by_seed.items():
                e = expected_sweeps(run, cfg)
                total, ok = total + e["active"], ok and e["count_agrees"]
                print(f"{'ok  ' if e['count_agrees'] else 'FAIL'} {arm} seed {s}: {e['programs']} programs rebuilt{'' if e['complete'] else ' (others not stored)'}, "
                      f"{e['active']} active sweeps, {len(run['theta_sweeps']['per_sweep_fact_r'])} stored")
        print(f"{total} sweeps, {total * int(cfg['audits']['sweep_steps']) * 2} texts to read; output folder of the real run: {out_dir}{' (exists)' if out_dir.exists() else ''}")
        return int(not ok)

    if args.num_threads is not None:
        cfg["experiment"]["num_threads"] = args.num_threads
    torch.set_num_threads(int(cfg["experiment"]["num_threads"]))
    hashes = {arm: {s: file_sha256(p) for s, p in by_seed.items()} for arm, by_seed in files.items()}
    prov = build_provenance({"cfg": cfg, "arms": list(files)}, repo_root=REPO_ROOT, upstream=hashes)
    started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_provenance(out_dir, prov, filename=f"provenance_{started}.json")
    print(f"commit {prov['git_commit']} (uncommitted changes: {prov['git_dirty']}), settings in provenance_{started}.json", flush=True)

    units: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in files}
    evaluator = None
    for arm, by_seed in runs.items():
        for s, run in by_seed.items():
            path = out_dir / "runs" / f"{arm}_seed{s}.json"
            fingerprint = json_sha256({"teacher": cfg["teacher"], "audits": cfg["audits"], "exec_validity": cfg.get("exec_validity"), "stored_run": hashes[arm][s]})
            if path.exists():
                unit = json.loads(path.read_text(encoding="utf-8"))
                if unit["fingerprint"] != fingerprint:
                    raise SystemExit(f"{path} was made with other settings; choose another --output-dir")
            else:
                if evaluator is None:
                    evaluator, _, _ = phase6.load_evaluator(cfg, base / cfg["experiment"]["phase0_artifact"])
                t0 = time.perf_counter()
                unit = {"arm": arm, "seed": s, "fingerprint": fingerprint, "git_commit": prov["git_commit"], **rescore_run(run, evaluator, cfg)}
                phase6.atomic_write_json(path, unit)
                print(f"{arm} seed {s}: {len(unit['per_sweep'])} sweeps in {time.perf_counter() - t0:.0f} s", flush=True)
            units[arm][s] = unit

    result = analyze(units, runs, cfg)
    phase6.atomic_write_json(out_dir / "summary.json", result)
    text = report(result)
    (out_dir / "TRACK2B_SWEEPS_REPORT.md").write_text(text, encoding="utf-8")
    print(text)
    return int(not result["all_checks_hold"])


if __name__ == "__main__":
    raise SystemExit(main())

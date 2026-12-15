"""Factored-representation ingredient factorial (pre-registration of 2026-12-11).

Specification: ``docs/prereg-factored-representation-factorial_2026-12-11.md``, including its section
"Implementation details fixed before the first run (2026-12-11)". The pieces live in
``efe_picbreeder.diagnostics.factorial_ufr``; this script loads the target images, schedules the runs,
computes the metrics and writes the analysis.

Targets. For each image seed the target is the lineage winner of ``gen_0149.pt`` in
``<targets-runs-dir>/full_rff_blr_hsv_seed{seed}`` (seed 42: ``--hero42-run-dir``), chosen as
``scripts/run_ufr_forgetting.py`` ``load_winner_from_run`` chooses it.

Cells (``--cells`` selects a subset): NEAT and SGD fixed-target cells crossing growth (incremental,
fixed) and connection cost (on, off), three runs per image and cell with the best objective kept;
``neat_open_nocost`` is the hero run itself (the Paper 1 HSV ``full_rff_blr`` configuration at
150 generations by 48), and ``neat_open_cost`` reruns that configuration with the same seed and the
edge-count term in the selection score.

Execution. Units of work are (cell, image, rep) runs, then one metric evaluation per (cell, image).
Each unit writes a JSON file fingerprinted on its configuration and the git commit
(``efe_picbreeder.provenance``); ``--resume`` reuses a unit whose stored fingerprint matches and reruns
any other. Units run in a process pool of ``--workers`` processes with ``--threads-per-worker`` torch
threads each (``--workers 1`` runs in this process).

Outputs in ``--output-dir`` (default ``outputs/paper1/factorial_ufr``):
  - ``units/<cell>/image<seed>_rep<r>.json``: one training run (genome, fit, objective, wall time);
  - ``runs/<cell>/image<seed>.json``: the kept network of a (cell, image), its metrics and fit;
  - ``efe_runs/``: the open-ended runs with the connection cost;
  - ``summary.json``: per-cell metrics, filter counts, every pre-registered test and its verdict;
  - ``report.md``: a short report written from ``summary.json``.

Amendment 1 (fit feasibility). Fixed-target NEAT runs ``--neat-generations`` (2,000) generations with
scheduled growth; ``--resolution`` (112, or the 32-pixel fallback) sets the render size of targets, fits
and metrics. ``--pilot`` runs only the fixed-target cells, computes no factoredness metric, and writes
``pilot.json`` with the kept networks' PSNR and R^2 and the bar B with its verdict (``use_bar``,
``fallback_32px``, ``not_comparable``). A registered run needs ``--pilot-json`` (bar and resolution from the
pilot; refused unless the verdict is ``use_bar``) or an explicit ``--fit-bar-db``; the filter is PSNR >= B.

Amendment 2 (NEAT operators). ``--neat-tuning`` runs the operator grid on the apple object genome
(fit only, no factoredness metric) and writes ``tuning.json``; the pilot and the registered run require
``--neat-tuning-json`` and put the chosen operators into every NEAT unit's fingerprint.

``--budget-scale`` multiplies generations and Adam steps for smoke runs only; it is recorded in the
summary, and the report marks a run with a scale other than 1 as not a result of the design.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as _dt
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efe_picbreeder.diagnostics import factorial_ufr as fu  # noqa: E402
from efe_picbreeder.provenance import config_hash, git_commit, git_is_dirty  # noqa: E402
from efe_picbreeder.seeds import add_seed_preset_argument, load_seed_presets, resolve_seeds  # noqa: E402

DEFAULT_PRESET = "dev5_plus_fresh5"
TARGET_CKPT = "gen_0149.pt"
PREREG = "docs/prereg-factored-representation-factorial_2026-12-11.md"
H4_SOURCES: tuple[fu.H4Source, ...] = (
    fu.H4Source("hero_10seed", "outputs/paper1/kumar_alignment_10seed/summary.json"),
    fu.H4Source("hero_5seed", "outputs/paper1/kumar_alignment/summary.json"),
    fu.H4Source("object", "outputs/paper1/phase12_object_ufr/summary.json"),
)
H4_DEDUPE = {"hero_5seed": "hero_10seed"}
H4_SPARSE = ("outputs/paper1/ufr_forgetting_10seed/summary.json", "outputs/paper1/kumar_alignment_10seed/summary.json")


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Factored-representation ingredient factorial (prereg 2026-12-11)")
    parser.add_argument("--targets-runs-dir", type=str, default="outputs/paper1/ufr_forgetting_10seed/runs",
                        help="Folder of the hero runs full_rff_blr_hsv_seed{seed} (seeds other than 42).")
    parser.add_argument("--hero42-run-dir", type=str, default="outputs/paper1/hero_run", help="Hero run of seed 42.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Image (hero) seeds.")
    add_seed_preset_argument(parser)
    parser.add_argument("--cells", type=str, nargs="+", default=None, choices=[c.name for c in fu.CELLS],
                        help="Subset of cells (default: all ten).")
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/factorial_ufr")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--budget-scale", type=float, default=1.0,
                        help="Multiplies generations and Adam steps (smoke runs only; recorded in the summary).")
    parser.add_argument("--resume", action="store_true", help="Reuse units whose stored fingerprint matches.")
    parser.add_argument("--h4-root", type=str, default=str(ROOT),
                        help="Checkout whose outputs/ holds the H4 source summaries.")
    parser.add_argument("--neat-generations", type=int, default=fu.FactorialBudget().neat_generations,
                        help="Generations of the fixed-target NEAT cells (Amendment 1: 2000).")
    parser.add_argument("--resolution", type=int, default=None,
                        help="Render size of targets, fits and metrics (112; 32 is the Amendment 1 fallback). "
                             "Default: the pilot's resolution with --pilot-json, else 112.")
    parser.add_argument("--pilot", action="store_true",
                        help="Fit-only pilot (Amendment 1): fixed-target cells only, no factoredness metric; "
                             "writes pilot.json with the bar B and the verdict.")
    parser.add_argument("--pilot-json", type=str, default=None,
                        help="pilot.json whose bar B sets the fit filter of the registered run.")
    parser.add_argument("--neat-tuning", action="store_true",
                        help="Fit-only NEAT operator tuning on an object genome (Amendment 2); writes tuning.json.")
    parser.add_argument("--tuning-object-pt", type=str, default="outputs/paper1/phase11_exaptation/bursts/apple.pt",
                        help="Object genome of the tuning run (the Paper 1 apple).")
    parser.add_argument("--neat-tuning-json", type=str, default=None,
                        help="tuning.json with the chosen NEAT operators; required by the pilot and the registered run.")
    parser.add_argument("--fit-bar-db", type=float, default=None,
                        help="Fit-filter bar in dB (PSNR >= bar); the registered run needs this or --pilot-json.")
    return parser


def resolve_fit_bar(pilot_json: str | None, fit_bar_db: float | None, resolution: int | None) -> tuple[float, int, dict[str, Any]]:
    """``(bar_db, resolution, record)`` of a registered run; refuses without a bar or with an unusable pilot."""
    if (pilot_json is None) == (fit_bar_db is None):
        raise SystemExit("REFUSED: give exactly one of --pilot-json and --fit-bar-db (Amendment 1: the fit bar "
                         "comes from the pilot; there is no default bar)")
    if fit_bar_db is not None:
        return float(fit_bar_db), int(resolution or 112), {"source": "--fit-bar-db", "bar_db": float(fit_bar_db)}
    path = _resolve(pilot_json)  # type: ignore[arg-type]
    if not path.exists():
        raise SystemExit(f"REFUSED: pilot result {path} not found; run the pilot first "
                         "(scripts/run_factorial_ufr.py --pilot ..., Amendment 1)")
    pilot = json.loads(path.read_text(encoding="utf-8"))
    rule = pilot["bar_rule"]
    if rule["verdict"] != "use_bar":
        raise SystemExit(f"REFUSED: pilot verdict {rule['verdict']!r} (B = {rule['bar_db']} dB at "
                         f"{rule['resolution']} px): " + ("rerun the pilot with --resolution 32" if
                         rule["verdict"] == "fallback_32px" else "the factorial is not comparable; H1-H3 are not tested"))
    res = int(rule["resolution"])
    if resolution is not None and int(resolution) != res:
        raise SystemExit(f"REFUSED: --resolution {resolution} differs from the pilot's {res} px")
    return float(rule["bar_db"]), res, {"source": str(path), **rule}


def run_pilot(cells: list[fu.CellSpec], targets: dict[int, dict[str, Any]], budget: fu.FactorialBudget,
              coeffs: fu.CostCoefficients, out_dir: Path, *, resolution: int, workers: int, threads: int,
              resume: bool, commit: str, neat_ops: dict[str, fu.NeatOperators] | None = None,
              tuning_record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Amendment 1 fit-only pilot: train the fixed-target cells, keep the best of three, apply the bar rule.

    Computes no factoredness metric. Writes ``pilot.json`` (and ``pilot_<resolution>px.json``).
    """
    fixed = [c for c in cells if c.objective == "fixed_target"]
    train = training_units(fixed, targets, budget, coeffs, out_dir, neat_ops)
    to_run, reused = fu.pending_units(train, resume=resume, commit=commit)
    print(f"[pilot] {len(to_run)} units to run, {len(reused)} reused", flush=True)
    run_units(to_run, workers, threads, "pilot")
    per_cell: dict[str, dict[str, Any]] = {}
    kept_psnr: dict[str, dict[str, float]] = {}
    for c in fixed:
        per_cell[c.name], kept_psnr[c.name] = {}, {}
        for s in targets:
            reps = [fu.read_unit_result(fu.unit_path(out_dir, c.name, s, r)) for r in range(fu.unit_reps(c, budget))]
            if any(r is None for r in reps):
                raise RuntimeError(f"missing pilot unit {c.name} image {s}")
            best = fu.select_best_rep(reps)  # type: ignore[arg-type]
            per_cell[c.name][str(s)] = {
                "kept_rep": int(best["rep"]), "psnr": best["info"].get("psnr"), "r2": best["info"].get("r2"),
                "rep_psnr": [r["info"].get("psnr") for r in reps], "rep_r2": [r["info"].get("r2") for r in reps],  # type: ignore[index]
                "num_hidden_nodes": best["info"].get("num_hidden_nodes")}
            kept_psnr[c.name][str(s)] = float(best["info"].get("psnr") or float("nan"))
    rule = fu.pilot_bar_rule(kept_psnr, resolution)
    pilot = {"experiment": "factorial_ufr_fit_pilot (Amendment 1)", "preregistration": PREREG,
             "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
             "seeds": sorted(targets), "resolution": resolution, "budget": budget.to_dict(),
             "cost_coefficients": coeffs.to_dict(), "neat_tuning": tuning_record,
             "per_cell": per_cell, "bar_rule": rule,
             "factoredness_metrics": "none (fit-only pilot)",
             "units": {"run": len(to_run), "reused": len(reused)}, "unit_wall_times": unit_walls(out_dir)}
    fu.write_json_atomic(out_dir / "pilot.json", pilot)
    fu.write_json_atomic(out_dir / f"pilot_{resolution}px.json", pilot)
    print(f"[pilot] B = {rule['bar_db']} dB (limiting cell {rule['limiting_cell']}) -> {rule['verdict']}", flush=True)
    return pilot


def load_neat_tuning(path: str | None) -> tuple[dict[str, fu.NeatOperators], dict[str, Any]]:
    """Chosen NEAT operators per growth level from ``tuning.json``; refuses without the file (Amendment 2)."""
    if not path:
        raise SystemExit("REFUSED: --neat-tuning-json is required for the pilot and the registered run "
                         "(Amendment 2: NEAT operators come from the tuning run, --neat-tuning)")
    f = _resolve(path)
    if not f.exists():
        raise SystemExit(f"REFUSED: tuning result {f} not found; run --neat-tuning first (Amendment 2)")
    data = json.loads(f.read_text(encoding="utf-8"))
    chosen = data["chosen"]
    ops = {g: fu.NeatOperators.from_dict(chosen[g]) for g in fu.GROWTH_LEVELS}
    return ops, {"source": str(f), "chosen": {g: o.to_dict() for g, o in ops.items()},
                 "object": data.get("object"), "git_commit": data.get("git_commit")}


def run_tuning(genome: Any, renderer: Any, meta: dict[str, Any], budget: fu.FactorialBudget, out_dir: Path, *,
               workers: int, threads: int, resume: bool, commit: str, image_seed: int = 1202,
               resolution: int = 112) -> dict[str, Any]:
    """Amendment 2 fit-only NEAT tuning on an object genome: the grid by growth level, two seeds, cost off.

    Computes no factoredness metric; writes ``tuning.json`` with per-point PSNR and the chosen point per
    growth level (:func:`efe_picbreeder.diagnostics.factorial_ufr.select_tuning_point`).
    """
    template = fu.enabled_subgraph(genome)
    cppn = dataclasses.asdict(renderer.cfg)
    units: list[dict[str, Any]] = []
    for growth in fu.GROWTH_LEVELS:
        for op in fu.TUNING_GRID:
            name = f"tune_{growth}_p{op.perturb_prob}_s{op.perturb_std}"
            for r in range(fu.TUNING_SEEDS):
                units.append({"kind": "neat_fixed", "cell": name, "image_seed": int(image_seed), "rep": r,
                              "seed": fu.unit_seed("neat_fixed", image_seed, r), "render_size": int(resolution),
                              "cppn": cppn, "target_genome": genome.to_dict(), "template_genome": template.to_dict(),
                              "budget": budget.to_dict(), "growth": growth == "incremental", "edge_cost": 0.0,
                              "operators": op.to_dict(), "out_path": str(fu.unit_path(out_dir, name, image_seed, r))})
    to_run, reused = fu.pending_units(units, resume=resume, commit=commit)
    print(f"[tuning] {len(to_run)} units to run, {len(reused)} reused", flush=True)
    run_units(to_run, workers, threads, "tuning")
    points: dict[str, list[dict[str, Any]]] = {g: [] for g in fu.GROWTH_LEVELS}
    for u in units:
        if int(u["rep"]) != 0:
            continue
        res = [fu.read_unit_result(fu.unit_path(out_dir, u["cell"], image_seed, r)) for r in range(fu.TUNING_SEEDS)]
        if any(x is None for x in res):
            raise RuntimeError(f"missing tuning unit {u['cell']}")
        psnrs = [float(x["info"]["psnr"]) for x in res]  # type: ignore[index]
        g = "incremental" if u["growth"] else "fixed"
        points[g].append({**u["operators"], "cell": u["cell"], "psnr_per_seed": psnrs, "best_psnr": max(psnrs),
                          "r2_per_seed": [x["info"].get("r2") for x in res],  # type: ignore[index]
                          "num_hidden_nodes": [x["info"].get("num_hidden_nodes") for x in res],  # type: ignore[index]
                          "num_enabled_conns": [x["info"].get("num_enabled_conns") for x in res]})  # type: ignore[index]
    chosen = {g: {k: v for k, v in fu.select_tuning_point(points[g]).items()
                  if k in ("perturb_prob", "perturb_std", "elitism")} for g in fu.GROWTH_LEVELS}
    tuning = {"experiment": "factorial_ufr_neat_tuning (Amendment 2)", "preregistration": PREREG,
              "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
              "object": meta, "resolution": int(resolution), "budget": budget.to_dict(),
              "grid": [op.to_dict() for op in fu.TUNING_GRID], "seeds_per_point": fu.TUNING_SEEDS,
              "rule": "highest best-of-two PSNR; ties: smaller std, then smaller probability",
              "points": points, "chosen": chosen, "factoredness_metrics": "none (fit-only tuning)",
              "units": {"run": len(to_run), "reused": len(reused)}, "unit_wall_times": unit_walls(out_dir)}
    fu.write_json_atomic(out_dir / "tuning.json", tuning)
    print(f"[tuning] chosen: {chosen}", flush=True)
    return tuning


def load_targets(seeds: list[int], targets_runs_dir: Path, hero42: Path, resolution: int = 112) -> dict[int, dict[str, Any]]:
    """Target genome, renderer, topology and render size (``resolution``, used for targets, fits and metrics)."""
    out: dict[int, dict[str, Any]] = {}
    for s in seeds:
        run_dir = hero42 if s == 42 else targets_runs_dir / f"full_rff_blr_hsv_seed{s}"
        genome, renderer, meta = fu.load_lineage_winner(run_dir, TARGET_CKPT, "cpu")
        template = fu.enabled_subgraph(genome)
        out[s] = {"genome": genome, "renderer": renderer, "meta": meta, "template": template,
                  "render_size": int(resolution), "cppn": dataclasses.asdict(renderer.cfg),
                  "genome_hash": config_hash(genome.to_dict())}
        print(f"[target] seed {s}: genome {meta['genome_id']} from {run_dir}, hidden {len(template.hidden_ids())}, "
              f"edges {template.num_enabled_conns}", flush=True)
    return out


def training_units(cells: list[fu.CellSpec], targets: dict[int, dict[str, Any]], budget: fu.FactorialBudget,
                   coeffs: fu.CostCoefficients, out_dir: Path,
                   neat_ops: dict[str, fu.NeatOperators] | None = None) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for cell in cells:
        kind = fu.unit_kind(cell)
        if kind == "hero":
            continue
        for s, t in targets.items():
            for r in range(fu.unit_reps(cell, budget)):
                u: dict[str, Any] = {
                    "kind": kind, "cell": cell.name, "image_seed": s, "rep": r, "seed": fu.unit_seed(kind, s, r),
                    "render_size": t["render_size"], "cppn": t["cppn"], "target_genome": t["genome"].to_dict(),
                    "budget": budget.to_dict(), "out_path": str(fu.unit_path(out_dir, cell.name, s, r)),
                }
                if kind == "neat_fixed":
                    if neat_ops is None or cell.growth not in neat_ops:
                        raise SystemExit("REFUSED: NEAT fixed-target units need the operators of the tuning run "
                                         "(--neat-tuning-json, Amendment 2)")
                    u.update(growth=cell.growth == "incremental", edge_cost=coeffs.neat_edge if cell.cost else 0.0,
                             template_genome=t["template"].to_dict(), operators=neat_ops[cell.growth].to_dict())
                elif kind == "sgd":
                    u.update(growth=cell.growth == "incremental", l1=coeffs.sgd_l1 if cell.cost else 0.0,
                             template_genome=t["template"].to_dict())
                else:  # efe_open
                    u.update(edge_cost=coeffs.efe_edge if cell.cost else 0.0,
                             config=fu.config_hash(fu.load_config(fu.HERO_CONFIG_PATH).to_dict()),
                             run_dir=str(out_dir / "efe_runs" / f"{cell.name}_seed{s}"))
                units.append(u)
    return units


def run_units(units: list[dict[str, Any]], workers: int, threads: int, label: str) -> None:
    if not units:
        print(f"[{label}] nothing to run", flush=True)
        return
    # Open-ended runs are the longest; start them first.
    units = sorted(units, key=lambda u: 0 if u["kind"] == "efe_open" else 1)
    for u in units:
        if u["kind"] == "efe_open" and Path(u["run_dir"]).exists():
            shutil.rmtree(u["run_dir"])  # a stale or partial run of this unit; it is rerun from scratch
    t0 = time.perf_counter()
    print(f"[{label}] {len(units)} units on {workers} worker(s) x {threads} thread(s)", flush=True)

    def _done(i: int, res: dict[str, Any]) -> None:
        info = res.get("info") or res.get("metrics") or {}
        print(f"  [{label} {i}/{len(units)}] {res['cell']} image {res['image_seed']} rep {res['rep']}: "
              f"PSNR {info.get('psnr', float('nan')):.2f} dB, {res['wall_s']:.1f} s "
              f"(elapsed {time.perf_counter() - t0:.0f} s)", flush=True)

    if workers <= 1:
        fu.init_worker(threads)
        for i, u in enumerate(units, 1):
            _done(i, fu.execute_unit(u))
        return
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=fu.init_worker, initargs=(threads,)) as pool:
        futs = [pool.submit(fu.execute_unit, u) for u in units]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            _done(i, f.result())


def metric_units(cells: list[fu.CellSpec], targets: dict[int, dict[str, Any]], budget: fu.FactorialBudget,
                 out_dir: Path) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for cell in cells:
        kind = fu.unit_kind(cell)
        for s, t in targets.items():
            base = {"kind": "metrics", "cell": cell.name, "image_seed": s, "render_size": t["render_size"],
                    "cppn": t["cppn"], "target_genome": t["genome"].to_dict(), "metric_protocol": fu.METRIC_PROTOCOL,
                    "out_path": str(fu.run_record_path(out_dir, cell.name, s))}
            if kind == "hero":
                units.append({**base, "rep": 0, "genome": t["genome"].to_dict(), "genome_cppn": t["cppn"],
                              "source": {"hero_genome_hash": t["genome_hash"], "winner_meta": t["meta"]},
                              "record_extra": {"origin": "hero run (the open-ended cell without connection cost)",
                                               "winner_meta": t["meta"]}})
                continue
            reps = []
            for r in range(fu.unit_reps(cell, budget)):
                res = fu.read_unit_result(fu.unit_path(out_dir, cell.name, s, r))
                if res is None:
                    raise RuntimeError(f"missing unit result {cell.name} image {s} rep {r}")
                reps.append(res)
            best = fu.select_best_rep(reps)
            units.append({**base, "rep": int(best["rep"]), "genome": best["genome"],
                          "genome_cppn": best.get("cppn") or t["cppn"],
                          "source": {"unit_sha256": best["provenance"]["sha256"]},
                          "record_extra": {"chosen_rep": int(best["rep"]),
                                           "rep_objectives": [r["info"].get("objective") for r in reps],
                                           "rep_psnr": [r["info"].get("psnr") for r in reps],
                                           "chosen_info": {k: v for k, v in best["info"].items()
                                                           if k not in ("history", "loss_history")}}})
    return units


def collect_records(cells: list[fu.CellSpec], seeds: list[int], out_dir: Path,
                    bar_db: float | None = None) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for cell in cells:
        records[cell.name] = {}
        for s in seeds:
            res = fu.read_unit_result(fu.run_record_path(out_dir, cell.name, s))
            if res is None:
                raise RuntimeError(f"missing run record {cell.name} image {s}")
            m = res["metrics"]
            ok = fu.passes_fit_filter(m.get("psnr"), m.get("r2"), bar_db) if cell.fit_filter_applies else True
            records[cell.name][str(s)] = {"fit_ok": bool(ok), "metrics": m}
    return records


def unit_walls(out_dir: Path) -> dict[str, Any]:
    walls: dict[str, list[float]] = {}
    for p in (out_dir / "units").glob("*/*.json"):
        res = fu.read_unit_result(p)
        if res:
            walls.setdefault(res["kind"], []).append(float(res.get("wall_s", 0.0)))
    for p in (out_dir / "runs").glob("*/*.json"):
        res = fu.read_unit_result(p)
        if res:
            walls.setdefault("metrics", []).append(float(res.get("wall_s", 0.0)))
    return {k: {"n": len(v), "mean_s": sum(v) / len(v), "total_s": sum(v)} for k, v in walls.items() if v}


def h4_block(h4_root: Path) -> dict[str, Any]:
    pts, missing = fu.gather_h4_points(H4_SOURCES, root=h4_root, dedupe_groups=H4_DEDUPE)
    res = fu.analyze_h4(pts)
    res["missing_sources"] = missing
    res["sources"] = [dataclasses.asdict(s) for s in H4_SOURCES]
    res["dedupe"] = H4_DEDUPE
    res["fit_gap_definition"] = (f"{fu.FIT_GAP_REFERENCE_DB} dB minus the best PSNR of the dense layerized SGD twin "
                                 "(fit_gap family layerized_sgd); monotone in the twin PSNR, so Spearman is unaffected by the offset")
    # Secondary: the exact-topology sparse twin of the ten-seed heroes, novel-map fraction from Kumar.
    try:
        ufr = json.loads((h4_root / H4_SPARSE[0]).read_text(encoding="utf-8"))
        kumar = json.loads((h4_root / H4_SPARSE[1]).read_text(encoding="utf-8"))
        merged = {"fit_gap": ufr.get("fit_gap") or {}, "per_seed": kumar.get("per_seed") or {}}
        sparse = fu.h4_points_from_summary(merged, fu.H4Source("hero_10seed_sparse", H4_SPARSE[0], family="sgd_twin"))
        res["secondary_sparse_twin"] = fu.analyze_h4(sparse)
    except (OSError, json.JSONDecodeError):
        res["secondary_sparse_twin"] = {"status": "not_run", "missing_sources": list(H4_SPARSE)}
    return res


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preset = args.seed_preset if (args.seed_preset or args.seeds) else DEFAULT_PRESET
    seeds = resolve_seeds(args.seeds, preset, load_seed_presets()[DEFAULT_PRESET])
    cells = [c for c in fu.CELLS if args.cells is None or c.name in set(args.cells)]
    budget = fu.FactorialBudget(neat_generations=int(args.neat_generations)).scaled(args.budget_scale)
    coeffs = fu.CostCoefficients()
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit(ROOT)
    t_start = time.perf_counter()
    torch.set_num_threads(int(args.threads_per_worker))
    print(f"[factorial] seeds {seeds}, cells {[c.name for c in cells]}, budget scale {args.budget_scale}, "
          f"commit {commit[:10]}, output {out_dir}", flush=True)

    if args.neat_tuning:
        genome, renderer, meta = fu.load_object_genome(_resolve(args.tuning_object_pt), 112)
        run_tuning(genome, renderer, meta, budget, out_dir, workers=args.workers, threads=args.threads_per_worker,
                   resume=args.resume, commit=commit)
        return 0
    neat_ops, tuning_record = load_neat_tuning(args.neat_tuning_json)
    if args.pilot:
        resolution = int(args.resolution or 112)
        targets = load_targets(seeds, _resolve(args.targets_runs_dir), _resolve(args.hero42_run_dir), resolution)
        run_pilot(cells, targets, budget, coeffs, out_dir, resolution=resolution, workers=args.workers,
                  threads=args.threads_per_worker, resume=args.resume, commit=commit, neat_ops=neat_ops,
                  tuning_record=tuning_record)
        return 0
    bar_db, resolution, bar_record = resolve_fit_bar(args.pilot_json, args.fit_bar_db, args.resolution)
    print(f"[factorial] fit filter PSNR >= {bar_db} dB at {resolution} px ({bar_record['source']})", flush=True)
    targets = load_targets(seeds, _resolve(args.targets_runs_dir), _resolve(args.hero42_run_dir), resolution)

    train = training_units(cells, targets, budget, coeffs, out_dir, neat_ops)
    to_run, reused = fu.pending_units(train, resume=args.resume, commit=commit)
    print(f"[factorial] training units: {len(to_run)} to run, {len(reused)} reused", flush=True)
    run_units(to_run, args.workers, args.threads_per_worker, "train")

    metrics = metric_units(cells, targets, budget, out_dir)
    m_run, m_reused = fu.pending_units(metrics, resume=args.resume, commit=commit)
    print(f"[factorial] metric units: {len(m_run)} to run, {len(m_reused)} reused", flush=True)
    run_units(m_run, args.workers, args.threads_per_worker, "metrics")

    records = collect_records(cells, seeds, out_dir, bar_db)
    h4 = h4_block(Path(args.h4_root))
    analysis = fu.analyze_all(records, h4=h4)
    summary = {
        "experiment": "factored_representation_ingredient_factorial",
        "preregistration": PREREG,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": git_is_dirty(ROOT),
        "seeds": seeds,
        "seed_preset": preset if not args.seeds else None,
        "cells": [c.to_dict() for c in cells],
        "budget_scale": float(args.budget_scale),
        "budget": budget.to_dict(),
        "cost_coefficients": coeffs.to_dict(),
        "neat_tuning": tuning_record,
        "metric_protocol": fu.METRIC_PROTOCOL,
        "resolution": resolution,
        "fit_filter": {"psnr_min_db": bar_db, "r2": "reported, not filtered (Amendment 1)", "bar": bar_record,
                       "not_comparable_rule": "more than half of a cell's networks excluded"},
        "margins": {"novel_map_fraction": fu.NMF_MARGIN, "pca_symmetry_energy_relative_to_neat_mean": fu.PCA_MARGIN_REL},
        "reference_neat_cell": fu.REFERENCE_NEAT_CELL,
        "h3_pairing": "neat_open_nocost for image s is the hero run of seed s itself; neat_open_cost reruns that "
                      "configuration with evolution seed s and the edge-count term; both pair with the fixed-target "
                      "cells of image s",
        "targets": {str(s): {**t["meta"], "genome_hash": t["genome_hash"],
                             "template_hidden_nodes": len(t["template"].hidden_ids()),
                             "template_enabled_conns": int(t["template"].num_enabled_conns)} for s, t in targets.items()},
        "units": {"training_run": len(to_run), "training_reused": len(reused), "metrics_run": len(m_run),
                  "metrics_reused": len(m_reused), "resume": bool(args.resume),
                  "workers": int(args.workers), "threads_per_worker": int(args.threads_per_worker)},
        "unit_wall_times": unit_walls(out_dir),
        "wall_time_s": float(time.perf_counter() - t_start),
        "analysis": analysis,
    }
    fu.write_json_atomic(out_dir / "summary.json", summary)
    (out_dir / "report.md").write_text(fu.render_report(summary), encoding="utf-8")
    print(f"[factorial] {analysis['H1_H2_verdict']}; {analysis['H3_verdict']}; H4 "
          f"{'supported' if analysis['H4'].get('supported') else 'not supported'} -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

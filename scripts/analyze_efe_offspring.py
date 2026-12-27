r"""Comparison of the offspring expected-free-energy selector with the stored arms.

The new arms are the runs of ``scripts/run_efe_offspring.py``. The comparison arms are read from
the analysis of the clone control (``outputs/paper1/knn_clone_control_10seed/analysis.json``), whose
per-run metrics were computed by :func:`archive_metrics` of ``scripts/analyze_knn_clone_control.py``;
the same function is applied here to the new winner archives, so every arm is scored by one code
path. Final-population effective ranks come from ``final_population_eval.json``, written by
``scripts/eval_knn_clone_control_final_population.py``.

Primary family, Holm-adjusted over its eight tests: archive spacing (``koleo_raw``, the mean log
nearest-neighbor distance on the strided 2,048 subsample, float64) and late revisits, for each of
the two new arms against the two clone-barred comparison arms. The four tests of the full score
were fixed before any run of the selector. The four of the novelty-only score were added after a
60-generation smoke run of seed 42 had shown the full score moving the population to the floor of
the shift variance, and before any archive of a ten-seed run was read. Paired tests are the exact
two-sided sign-flip test with a paired-t interval (:func:`efe_picbreeder.stats.paired_comparison`).

Selector diagnostics are read from the ``efe_*`` keys of each run's ``metrics.jsonl``. For the
stored RFF-BLR runs the share of the population at the shift-variance floor is read from the logged
replays of ``scripts/run_lineage_logging.py`` when they are present.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import numpy as np
import torch  # linear algebra is torch; numpy is used elementwise only (one OpenMP runtime)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import holm_adjust, paired_comparison, sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
FULL, NOVELTY = "efe_offspring_clones_barred", "efe_novelty_only_clones_barred"
NEW_ARMS: list[str] = [FULL, NOVELTY]
COMPARATORS: list[str] = ["rff_blr_clones_barred", "knn_k15_clones_barred", "rff_blr_stored", "knn_k1_clones_eligible"]
PRIMARY: list[tuple[str, str, str]] = [  # (arm a, arm b, metric)
    (FULL, "rff_blr_clones_barred", "koleo_raw"),
    (FULL, "knn_k15_clones_barred", "koleo_raw"),
    (FULL, "rff_blr_clones_barred", "late_revisits"),
    (FULL, "knn_k15_clones_barred", "late_revisits"),
    (NOVELTY, "rff_blr_clones_barred", "koleo_raw"),
    (NOVELTY, "knn_k15_clones_barred", "koleo_raw"),
    (NOVELTY, "rff_blr_clones_barred", "late_revisits"),
    (NOVELTY, "knn_k15_clones_barred", "late_revisits"),
]
DESCRIPTIVE_PAIRS: list[tuple[str, str]] = [(new, old) for new in NEW_ARMS for old in COMPARATORS] + [(NOVELTY, FULL)]
SHIFT_FLOOR: float = 3.0e-6  # OffspringEfeObserver.min_shift_variance
LATE_WINDOW: int = 50  # generations at the end of a run over which late-run means are taken


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


clone_ana = _load_script("analyze_knn_clone_control")  # archive_metrics, _load_archive, METRICS
METRICS: list[tuple[str, bool]] = list(clone_ana.METRICS)


def _finite_mean(values: list[float]) -> float:
    v = [x for x in values if isinstance(x, (int, float)) and math.isfinite(x)]
    return float(np.mean(v)) if v else math.nan


def selector_diagnostics(run_dir: Path) -> dict[str, float]:
    """Per-run summaries of the selector's own ``efe_*`` diagnostics and of the population it produced."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    last, late, body = rows[-1], rows[-LATE_WINDOW:], rows[20:]
    col = lambda rs, key: [float(r.get(key, math.nan)) for r in rs]
    floor = col(rows, "efe_share_at_shift_floor")
    onset = next((i for i, x in enumerate(floor) if math.isfinite(x) and x >= 0.25), None)
    gap = [a - b for a, b in zip(col(body, "efe_winner_mean_log_jitter"), col(body, "efe_population_mean_log_jitter"))]
    sd_g = [x for x in col(body, "efe_g_sd_nats") if math.isfinite(x)]
    return {
        "check_coverage50": float(last.get("efe_check_coverage50", math.nan)),
        "check_coverage90": float(last.get("efe_check_coverage90", math.nan)),
        "check_logp_per_dim": float(last.get("efe_check_logp_per_dim", math.nan)),
        "check_count": float(last.get("efe_check_count", math.nan)),
        "num_pairs": float(last.get("efe_num_pairs", math.nan)),
        "jitter_slope_final": float(last.get("efe_jitter_slope", math.nan)),
        "spread_per_dim_final": float(last.get("efe_spread_per_dim", math.nan)),
        "participation_ratio_final": float(last.get("efe_participation_ratio", math.nan)),
        "leverage_normalizer_final": float(last.get("efe_leverage_normalizer", math.nan)),
        "mean_leverage_late": _finite_mean(col(late, "efe_mean_leverage")),
        "rank_corr_score_leverage": _finite_mean(col(body, "efe_score_rank_corr_leverage")),
        "rank_corr_score_log_jitter": _finite_mean(col(body, "efe_score_rank_corr_log_jitter")),
        "g_sd_nats_median": float(np.median(sd_g)) if sd_g else math.nan,
        "share_at_shift_floor_late": _finite_mean(floor[-LATE_WINDOW:]),
        "share_at_shift_floor_max": float(np.nanmax(floor)) if any(math.isfinite(x) for x in floor) else math.nan,
        "generation_quarter_at_floor": float(onset) if onset is not None else math.nan,
        "reached_quarter_at_floor": 1.0 if onset is not None else 0.0,
        "population_log_jitter_late": _finite_mean(col(late, "efe_population_mean_log_jitter")),
        "winner_minus_population_log_jitter": _finite_mean(gap),
        "mean_nodes_final": float(last.get("mean_nodes", math.nan)),
        "archive_effective_rank_peak": float(np.nanmax(col(rows, "effective_rank"))),
        "archive_effective_rank_peak_generation": float(int(np.nanargmax(col(rows, "effective_rank")))),
    }


def stored_selector_shift_reference(lineage_dir: Path, seeds: list[int]) -> dict[str, dict[str, float]]:
    """Share at the shift floor and floored log shift variance in the logged replays of the stored RFF-BLR runs."""
    out: dict[str, dict[str, float]] = {}
    for seed in seeds:
        path = lineage_dir / "runs" / f"rff_blr_logged_seed{seed}" / "lineage_log.pt"
        if not path.exists():
            continue
        log = torch.load(path, map_location="cpu", weights_only=True)
        jv = log["jitter_var"].double()  # (G, N)
        sel = log["selected"].bool()
        lj = torch.log(jv.clamp_min(SHIFT_FLOOR))
        at_floor = (jv <= SHIFT_FLOOR).double()
        win = (torch.where(sel, lj, torch.zeros_like(lj)).sum(dim=1) / sel.sum(dim=1)) - lj.mean(dim=1)
        out[str(seed)] = {
            "share_at_shift_floor_late": float(at_floor[-LATE_WINDOW:].mean()),
            "share_at_shift_floor_max": float(at_floor.mean(dim=1).max()),
            "population_log_jitter_late": float(lj[-LATE_WINDOW:].mean()),
            "winner_minus_population_log_jitter": float(win[20:].mean()),
            "mean_nodes_final": float(log["num_nodes"][-1].double().mean()),
        }
    return out


def _mean_sd(values: list[float]) -> dict[str, float]:
    v = [x for x in values if math.isfinite(x)]
    if not v:
        return {"mean": math.nan, "sd": math.nan, "min": math.nan, "max": math.nan, "n": 0}
    return {"mean": float(np.mean(v)), "sd": sample_sd(v) if len(v) > 1 else math.nan, "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--efe-dir", type=str, default="outputs/paper1/efe_offspring_10seed")
    parser.add_argument("--control-dir", type=str, default="outputs/paper1/knn_clone_control_10seed")
    parser.add_argument("--lineage-dir", type=str, default="outputs/paper1/lineage_logging_10seed")
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    resolve = lambda p: Path(p) if Path(p).is_absolute() else REPO_ROOT / p
    efe_dir, control_dir, lineage_dir = resolve(args.efe_dir), resolve(args.control_dir), resolve(args.lineage_dir)
    seeds = [int(s) for s in args.seeds]

    stored = json.loads((control_dir / "analysis.json").read_text(encoding="utf-8"))["per_run"]
    per_run: dict[str, dict[int, dict[str, float]]] = {
        arm: {int(s): {k: float(v) for k, v in m.items()} for s, m in stored[arm].items() if int(s) in seeds}
        for arm in COMPARATORS
        if arm in stored
    }
    diagnostics: dict[str, dict[int, dict[str, float]]] = {}
    missing: list[str] = []
    for arm in NEW_ARMS:
        for seed in seeds:
            run_dir = efe_dir / "runs" / f"{arm}_seed{seed}"
            if not (run_dir / "checkpoints" / f"gen_{args.generations - 1:04d}.pt").exists():
                missing.append(f"{arm} seed {seed}")
                continue
            emb, gens = clone_ana._load_archive(run_dir, args.generations)
            m = clone_ana.archive_metrics(emb, gens)
            summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
            m["clone_winners"] = float(summary["clone_winners_total"])
            m["clones_carried"] = float(summary["clones_in_population_total"])
            eval_path = run_dir / "final_population_eval.json"
            if eval_path.exists():
                ev = json.loads(eval_path.read_text(encoding="utf-8"))
                m["final_pop_clip_erank"] = float(ev["clip_effective_rank"])
                m["final_pop_dinov2_erank"] = float(ev["dinov2_effective_rank"])
                if "final_mean_jitter_var" in ev:
                    m["final_pop_shift_sens"] = float(ev["final_mean_jitter_var"])
            per_run.setdefault(arm, {})[seed] = m
            diagnostics.setdefault(arm, {})[seed] = selector_diagnostics(run_dir)
    complete = [a for a, runs in per_run.items() if all(s in runs for s in seeds)]
    # A comparison is left out when a run of either arm lacks the metric; say which.
    metrics_missing = {
        arm: absent
        for arm in complete
        if (absent := [metric for metric, _ in METRICS if any(metric not in per_run[arm][s] for s in seeds)])
    }

    keys = sorted({k for runs in per_run.values() for m in runs.values() for k in m})
    aggregates: dict[str, dict[str, Any]] = {}
    for arm in complete:
        aggregates[arm] = {k: _mean_sd([per_run[arm][s][k] for s in seeds]) for k in keys if all(k in per_run[arm][s] for s in seeds)}
        aggregates[arm]["totals"] = {
            k: float(sum(per_run[arm][s][k] for s in seeds)) for k in ("late_revisits", "late_winners", "copies", "repeat_winners")
        }
    diag_aggregates = {
        arm: {k: _mean_sd([runs[s][k] for s in runs]) for k in next(iter(runs.values()))} for arm, runs in diagnostics.items() if runs
    }
    reference = stored_selector_shift_reference(lineage_dir, seeds)
    reference_aggregates = {k: _mean_sd([r[k] for r in reference.values()]) for k in next(iter(reference.values()))} if reference else {}

    def _compare(a: str, b: str, metric: str, higher: bool) -> dict[str, Any] | None:
        if a not in complete or b not in complete or any(metric not in per_run[arm][s] for arm in (a, b) for s in seeds):
            return None
        out = paired_comparison([per_run[a][s][metric] for s in seeds], [per_run[b][s][metric] for s in seeds], higher_is_better=higher)
        if metric.startswith("koleo"):
            out["distance_ratio_exp_mean_diff"] = float(math.exp(out["mean_diff"]))
        return out

    higher = dict(METRICS)
    primary: dict[str, Any] = {}
    for a, b, metric in PRIMARY:
        res = _compare(a, b, metric, higher[metric])
        if res is not None:
            primary[f"{a} - {b} | {metric}"] = res
    if primary:
        adj = holm_adjust({k: float(v["p_two_sided"]) for k, v in primary.items()})
        for k, v in primary.items():
            v["p_holm"] = adj[k]
    descriptive: dict[str, Any] = {}
    for a, b in DESCRIPTIVE_PAIRS:
        for metric, hib in METRICS:
            res = _compare(a, b, metric, hib)
            if res is not None:
                descriptive[f"{a} - {b} | {metric}"] = res

    result = {
        "seeds": seeds,
        "generations": int(args.generations),
        "complete_arms": complete,
        "missing_runs": missing,
        "metrics_missing_per_arm": metrics_missing,
        "aggregates": aggregates,
        "selector_diagnostics": diag_aggregates,
        "stored_rff_blr_shift_reference": reference_aggregates,
        "primary_family": primary,
        "descriptive_comparisons": descriptive,
        "per_run": {arm: {str(s): m for s, m in runs.items()} for arm, runs in per_run.items()},
        "per_run_diagnostics": {arm: {str(s): m for s, m in runs.items()} for arm, runs in diagnostics.items()},
    }
    out_path = efe_dir / "analysis.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_provenance(
        out_path,
        build_provenance({"seeds": seeds, "generations": int(args.generations), "primary": PRIMARY, "pairs": DESCRIPTIVE_PAIRS}, repo_root=REPO_ROOT),
    )

    print(f"complete arms: {complete}; missing runs: {missing}")
    for arm, absent in metrics_missing.items():
        print(f"not compared, because {arm} lacks them: {', '.join(absent)} (final-population metrics: "
              f"scripts/eval_knn_clone_control_final_population.py --control-dir {args.efe_dir})")
    cols = ["koleo_raw", "copies", "median_nn", "effective_rank", "final_pop_clip_erank", "final_pop_dinov2_erank", "final_pop_shift_sens"]
    print("\n| arm | " + " | ".join(cols) + " | late revisits (total / late winners) |")
    for arm in NEW_ARMS + COMPARATORS:
        if arm not in aggregates:
            continue
        ag = aggregates[arm]
        cells = [f"{ag[c]['mean']:.3f} +/- {ag[c]['sd']:.3f}" if c in ag else "n/a" for c in cols]
        print(f"| {arm} | " + " | ".join(cells) + f" | {ag['totals']['late_revisits']:.0f} / {ag['totals']['late_winners']:.0f} |")
    print("\nSelector diagnostics (mean +/- sd over seeds [min, max]):")
    for arm, block in diag_aggregates.items():
        print(f"  {arm}")
        for k, b in block.items():
            print(f"    {k}: {b['mean']:.4g} +/- {b['sd']:.3g} [{b['min']:.4g}, {b['max']:.4g}]")
    if reference_aggregates:
        print("  stored RFF-BLR runs (logged replays)")
        for k, b in reference_aggregates.items():
            print(f"    {k}: {b['mean']:.4g} +/- {b['sd']:.3g} [{b['min']:.4g}, {b['max']:.4g}]")
    print(f"\nPrimary family (Holm over {len(primary)}):")
    for k, v in primary.items():
        extra = f", ratio {v['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in v else ""
        print(
            f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f}, diff {v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]{extra}, "
            f"a better on {v['a_wins']}/{v['n']}, p={v['p_two_sided']:.4f}, Holm p={v['p_holm']:.4f}"
        )
    print("\nDescriptive comparisons (unadjusted):")
    for k, v in descriptive.items():
        extra = f", ratio {v['distance_ratio_exp_mean_diff']:.3f}x" if "distance_ratio_exp_mean_diff" in v else ""
        print(
            f"  {k}: {v['mean_a']:.4f} vs {v['mean_b']:.4f}, diff {v['mean_diff']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]{extra}, "
            f"a better {v['a_wins']}/{v['n']}, ties {v['ties']}, p={v['p_two_sided']:.4f}"
        )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

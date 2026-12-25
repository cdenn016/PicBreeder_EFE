r"""Winner archives of runs with random parents, against those of RFF-BLR on the same seeds.

``scripts/run_shift_penalty_control.py`` writes the random-parent runs: ``uniform_random_barred``, in which a child of
two parents gets the genes that only one of them has from both, and ``uniform_random_barred_one_parent``, in which one of
the two, drawn at random, supplies them, so that the networks stay about as large as under RFF-BLR. The comparison runs
are ``rff_blr_clones_barred`` of ``scripts/run_knn_clone_control.py``. Copies are barred from selection in all of them.

For each seed this script computes, from the archives stored in the final checkpoints,

``log_spacing``      mean log nearest-neighbor distance among 1,500 distinct winners (``score_names_forced_choice.py``),
                     whose paired difference exponentiates to the spacing ratio;
``late_revisits``    winners of generations 10 and later with a near copy at least ten generations older;
``effective_rank``   effective rank of the DINOv2 archive;
``mean_nodes``       network size of the last population.

Tests are the exact two-sided sign-flip test over seeds with a paired t interval. They describe the archives; no threshold
was registered for them. No model is loaded. The report goes to ``<random-dir>/archive_analysis_<random-arm>.json``.

    python scripts/score_random_parent_archives.py
    python scripts/score_random_parent_archives.py --random-dir outputs/paper1/uniform_random_barred_10seed --random-arm uniform_random_barred
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]

import analyze_knn_clone_control as clone  # noqa: E402
import torch  # noqa: E402
from score_names_forced_choice import NUM_WINNERS, RFF_ARM, SEEDS, log_spacing  # noqa: E402

from efe_picbreeder.provenance import build_provenance, write_provenance  # noqa: E402
from efe_picbreeder.stats import paired_comparison, sample_sd  # noqa: E402

GENERATIONS = 200
METRICS: dict[str, bool] = {"log_spacing": True, "effective_rank": True, "late_revisits": False, "mean_nodes": False}  # higher is better; a smaller network counts as a win


def run_measures(run: Path, num_winners: int) -> dict[str, float]:
    """The four quantities of one run."""
    embeddings, gens = clone._load_archive(run, GENERATIONS)
    m = clone.archive_metrics(embeddings, gens)
    last = json.loads([line for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()][-1])
    return {"log_spacing": log_spacing(embeddings, num_winners), "effective_rank": m["effective_rank"],
            "late_revisits": m["late_revisits"], "mean_nodes": float(last["mean_nodes"])}


def compare(random_runs: Sequence[dict[str, float]], rff_runs: Sequence[dict[str, float]]) -> dict[str, Any]:
    """RFF-BLR against random parents, paired by seed, with the spacing also as a ratio of distances."""
    out: dict[str, Any] = {}
    for metric, higher in METRICS.items():
        res = paired_comparison([r[metric] for r in rff_runs], [r[metric] for r in random_runs], higher_is_better=higher)
        if metric == "log_spacing":
            res["ratio"], res["ratio_ci"] = math.exp(res["mean_diff"]), [math.exp(res["ci_low"]), math.exp(res["ci_high"])]
        out[metric] = res
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--random-dir", type=Path, default=Path("outputs/paper1/uniform_random_barred_one_parent_10seed"))
    p.add_argument("--random-arm", default="uniform_random_barred_one_parent", help="Name of the runs in <random-dir>/runs, without the seed.")
    p.add_argument("--rff-dir", type=Path, default=Path("outputs/paper1/knn_clone_control_10seed"))
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--num-winners", type=int, default=NUM_WINNERS, help="Distinct winners per run in the spacing.")
    p.add_argument("--num-threads", type=int, default=4)
    args = p.parse_args(argv)
    torch.set_num_threads(int(args.num_threads))
    random_dir, rff_dir = (d if d.is_absolute() else REPO_ROOT / d for d in (args.random_dir, args.rff_dir))

    folders = {name: [d / "runs" / f"{arm}_seed{s}" for s in args.seeds]
               for name, d, arm in (("random_parents", random_dir, args.random_arm), ("rff_blr", rff_dir, RFF_ARM))}
    missing = [str(f) for runs in folders.values() for f in runs if not (f / "checkpoints" / f"gen_{GENERATIONS - 1:04d}.pt").exists()]
    if missing:
        raise SystemExit("missing final checkpoints:\n  " + "\n  ".join(missing))
    per_run = {name: [run_measures(f, args.num_winners) for f in runs] for name, runs in folders.items()}
    comparisons = compare(per_run["random_parents"], per_run["rff_blr"])

    print(f"{args.random_arm} against {RFF_ARM}, {len(args.seeds)} seeds, {args.num_winners} distinct winners for the spacing")
    for name, rows in per_run.items():
        parts = [f"{m} {sum(r[m] for r in rows) / len(rows):.3f} +/- {sample_sd([r[m] for r in rows]):.3f}" for m in METRICS]
        print(f"  {name}: " + ", ".join(parts) + f"; late revisits in total {sum(r['late_revisits'] for r in rows):.0f}")
    s = comparisons["log_spacing"]
    print(f"  spacing of RFF-BLR over random parents: {s['ratio']:.2f} [{s['ratio_ci'][0]:.2f}, {s['ratio_ci'][1]:.2f}], wider on {s['a_wins']}/{s['n']}, p = {s['p_two_sided']:.4f}")
    for m in ("effective_rank", "late_revisits", "mean_nodes"):
        c = comparisons[m]
        print(f"  {m}, RFF-BLR minus random parents: {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}], "
              f"RFF-BLR {'smaller' if m == 'mean_nodes' else 'better'} on {c['a_wins']}/{c['n']}, ties {c['ties']}, p = {c['p_two_sided']:.4f}")

    settings = {"random_arm": args.random_arm, "rff_arm": RFF_ARM, "seeds": [int(v) for v in args.seeds], "num_winners": int(args.num_winners)}
    path = random_dir / f"archive_analysis_{args.random_arm}.json"
    path.write_text(json.dumps({**settings, "per_run": per_run, "rff_blr_minus_random_parents": comparisons}, indent=2), encoding="utf-8")
    write_provenance(path, build_provenance(settings, repo_root=REPO_ROOT))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

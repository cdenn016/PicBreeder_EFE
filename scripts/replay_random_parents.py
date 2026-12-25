r"""Runs with random parents, repeated without pictures under both crossover rules for parents with equal scores.

Where parents are drawn at random, neither the choice nor the reproduction looks at the pictures, so the networks of
such a run follow from its seed alone. This script evolves them again without rendering or encoding, with the
configurations of the run scripts themselves:

- copies eligible: the cell ``G-DRIFT`` of ``scripts/run_selection_growth_factorial.py``. The color mode does not enter
  the evolution, so the RGB and the HSV run of that cell hold the same networks;
- copies barred: the arms ``uniform_random_barred`` and ``uniform_random_barred_one_parent`` of
  ``scripts/run_shift_penalty_control.py``, where unmutated elite copies cannot be drawn as parents.

Under random selection all scores are equal, so the rule for equal scores decides every crossover. ``both`` gives a child
the genes that only one parent has from both parents (``neat.tie_inherits_both``, the rule of the stored runs),
``one_parent`` from one of the two, drawn at random.

For each rule the script prints the size of the final population (mean over the population, then mean and sample SD over
seeds) and the size and generation of the genomes that the factorial would audit: per seed the five distinct winners
closest to 23 hidden nodes, chosen by the code of the factorial script. Where a run with pictures exists below
``--stored-dir``, its logged mean sizes of every generation are compared with the replay; a run whose log holds another
number of generations is named and not compared. Ten seeds take about half a minute under ``one_parent`` and about two
minutes under ``both``, whose networks grow to the limit of 64 nodes.

    python scripts/replay_random_parents.py --output outputs/paper1/replay_random_parents.json    # 2.5 minutes
    python scripts/replay_random_parents.py --rules one_parent                                    # half a minute
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]

import run_selection_growth_factorial as factorial  # noqa: E402
import run_shift_penalty_control as barred_runs  # noqa: E402

from efe_picbreeder.config import ExperimentConfig  # noqa: E402
from efe_picbreeder.cppn import Genome, InnovationTracker, Speciator, boltzmann_select, create_initial_genome, reproduce_population  # noqa: E402
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG  # noqa: E402
from efe_picbreeder.provenance import build_provenance, write_provenance  # noqa: E402
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds  # noqa: E402
from efe_picbreeder.stats import sample_sd  # noqa: E402

DEFAULT_SEEDS: list[int] = list(barred_runs.DEFAULT_SEEDS)
RULES: tuple[str, ...] = ("both", "one_parent")
# Folder of each run with pictures, below --stored-dir.
STORED_RUNS: dict[tuple[str, str], str] = {
    ("eligible", "both"): "selection_growth_factorial/runs/G-DRIFT_seed{seed}",
    ("eligible", "one_parent"): "selection_growth_factorial_rgb_one_parent/runs/G-DRIFT_seed{seed}",
    ("barred", "both"): "uniform_random_barred_10seed/runs/uniform_random_barred_seed{seed}",
    ("barred", "one_parent"): "uniform_random_barred_one_parent_10seed/runs/uniform_random_barred_one_parent_seed{seed}",
}


def run_config(copies: str, rule: str, seed: int, args: argparse.Namespace) -> ExperimentConfig:
    """The evolution config that the run script builds for this case."""
    if copies == "eligible":
        size = ["--generations", str(args.generations), "--pop-size", str(args.pop_size), "--num-parents", str(args.num_parents)]
        cell_args = factorial.build_parser().parse_args(["--drift-crossover", rule, *size])
        return factorial.cell_config("G-DRIFT", factorial.base_config("rgb"), cell_args, seed)
    arm = barred_runs.ARMS["uniform_random_barred" + ("" if rule == "both" else "_one_parent")]
    return barred_runs.build_cfg(arm, seed, pop_size=args.pop_size, num_parents=args.num_parents, generations=args.generations, render_size=112)


def replay(cfg: ExperimentConfig, bar_copies: bool) -> tuple[list[tuple[float, float]], list[tuple[Genome, float, int]]]:
    """Evolve under random parents; return mean nodes and enabled connections per generation, and all winners.

    The random streams and the order of the steps are those of ``EvolutionRunner``. Every score is zero, or minus
    infinity for an elite copy if ``bar_copies``.
    """
    seed = int(cfg.evolution.seed)
    rng, gumbel = random.Random(seed), torch.Generator(device="cpu").manual_seed(seed + 101)
    tracker = InnovationTracker(initial_node_id=cfg.cppn.num_inputs + cfg.cppn.num_outputs)
    speciator = Speciator(cfg.neat)
    population = [create_initial_genome(cfg.cppn, tracker, rng) for _ in range(cfg.evolution.pop_size)]
    sizes: list[tuple[float, float]] = []
    pool: list[tuple[Genome, float, int]] = []
    for gen in range(cfg.evolution.generations):
        scores = [-math.inf if bar_copies and getattr(g, ELITISM_CLONE_FLAG, False) else 0.0 for g in population]
        winners = boltzmann_select(torch.tensor(scores), cfg.selection, generator=gumbel).parent_indices
        speciator.speciate(population, rng)
        n = len(population)
        sizes.append((sum(len(g.nodes) for g in population) / n, sum(len(g.enabled_connections()) for g in population) / n))
        pool += [(population[i].clone(), 0.0, gen) for i in winners]
        if gen < cfg.evolution.generations - 1:
            population = reproduce_population(population, scores, winners, cfg.evolution.pop_size, cfg.neat, cfg.cppn, tracker, rng)
    return sizes, pool


def comparison_with_run(sizes: Sequence[tuple[float, float]], run_dir: Path) -> dict[str, Any]:
    """Largest difference of the replayed mean sizes from those a run logged, over all generations.

    The value is ``None`` without a run, and for a log that holds another number of generations than the replay, which is
    then stated in ``generations_logged``.
    """
    path = run_dir / "metrics.jsonl"
    if not path.exists():
        return {"largest_difference_from_run": None}
    logged = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(logged) != len(sizes):
        print(f"{path} holds {len(logged)} generations and the replay {len(sizes)}; not compared", flush=True)
        return {"largest_difference_from_run": None, "generations_logged": len(logged)}
    return {"largest_difference_from_run": max(max(abs(m["mean_nodes"] - s[0]), abs(m["mean_conns"] - s[1])) for m, s in zip(logged, sizes))}


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    return {"mean": sum(values) / len(values), "sd": sample_sd(values) if len(values) > 1 else math.nan}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    add_seed_preset_argument(p)
    p.add_argument("--copies", nargs="+", default=["eligible", "barred"], choices=("eligible", "barred"), help="Whether elite copies can be parents.")
    p.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES, help="Rules for the genes that only one parent has.")
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--pop-size", type=int, default=48)
    p.add_argument("--num-parents", type=int, default=12)
    p.add_argument("--genomes-per-seed", type=int, default=5)
    p.add_argument("--n-hidden", type=int, default=factorial.DEFAULT_N_HIDDEN)
    p.add_argument("--stored-dir", type=Path, default=REPO_ROOT / "outputs" / "paper1", help="Folder with the runs to compare with.")
    p.add_argument("--output", type=Path, default=None, help="Also write the table as JSON; an existing file is not replaced.")
    p.add_argument("--num-threads", type=int, default=2)
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(int(args.num_threads))
    if args.output is not None and args.output.exists():
        raise SystemExit(f"{args.output} exists; choose another --output")
    seeds = resolve_seeds(args.seeds, args.seed_preset, DEFAULT_SEEDS)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for copies in args.copies:
        for rule in args.rules:
            per_seed: list[dict[str, Any]] = []
            for seed in seeds:
                sizes, pool = replay(run_config(copies, rule, seed, args), bar_copies=copies == "barred")
                picked, report = factorial.select_genomes("G-DRIFT", pool, int(args.genomes_per_seed), int(args.n_hidden), 0)
                per_seed.append({
                    "seed": seed, "final_nodes": sizes[-1][0], "final_connections": sizes[-1][1],
                    "matched_genome_ids": [g.genome_id for g in picked],
                    "matched_hidden": sum(len(g.hidden_ids()) for g in picked) / len(picked),
                    "matched_connections": sum(len(g.enabled_connections()) for g in picked) / len(picked),
                    "matched_generation": sum(report["primary"]["generations"]) / len(picked),
                    **comparison_with_run(sizes, args.stored_dir / STORED_RUNS[copies, rule].format(seed=seed)),
                })
            compared = [r["largest_difference_from_run"] for r in per_seed if r["largest_difference_from_run"] is not None]
            keys = ("final_nodes", "final_connections", "matched_hidden", "matched_connections", "matched_generation")
            row = {"copies": copies, "rule": rule, **{k: _mean_sd([r[k] for r in per_seed]) for k in keys}, "per_seed": per_seed,
                   "runs_compared": len(compared), "largest_difference_from_runs": max(compared) if compared else None}
            rows.append(row)
            text = {k: f"{row[k]['mean']:.1f} +- {row[k]['sd']:.1f}" for k in keys}
            print(f"copies {copies}, unmatched genes from {rule.replace('_', ' ')}: final population {text['final_nodes']} nodes, "
                  f"{text['final_connections']} connections; {args.genomes_per_seed} genomes closest to {args.n_hidden} hidden nodes: "
                  f"{text['matched_hidden']} hidden, {text['matched_connections']} connections, generation {text['matched_generation']}; "
                  + (f"largest difference from {len(compared)} runs with pictures {max(compared):.1e}" if compared else "no run with pictures to compare with"),
                  flush=True)
    settings = {"seeds": list(seeds), **{k: getattr(args, k) for k in ("generations", "pop_size", "num_parents", "genomes_per_seed", "n_hidden")}}
    payload = {"experiment": "replay_random_parents", "settings": settings, "rows": rows}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        write_provenance(args.output, build_provenance(settings, repo_root=REPO_ROOT))
        print(f"wrote {args.output}")
    print(f"{len(seeds) * len(rows)} replays in {time.perf_counter() - t0:.0f} s")
    return payload


if __name__ == "__main__":
    gc.disable()  # the genomes hold no reference cycles, and looking for some takes a third of the time
    main()

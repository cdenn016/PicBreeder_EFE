r"""Selection-versus-growth factorial (``docs/prereg-selection-vs-growth-factorial_2026-12-15.md``).

Seven cells per seed at a matched size of $N$ hidden nodes and $E$ enabled connections:

- ``G-EFE``, ``G-FG``, ``G-DRIFT``: incremental NEAT under EFE RFF-BLR, fixed-goal CLIP and uniform
  random selection;
- ``F-EFE``, ``F-FG``, ``F-DRIFT``: the same selections with structural mutation off, every genome
  starting from one random sparse DAG at $(N, E)$;
- ``R-CONSTRUCT``: random sparse DAGs at $(N, E)$ with no evolution;
- ``R-MATCHED``: one random sparse DAG per audited growth-cell genome, with that genome's exact hidden-node
  and enabled-connection counts (a size-specific null for growth cells that do not reach $N$).

Growth cells record the winners of every generation; the audited genomes are the ``--genomes-per-cell``
distinct winners whose hidden-node count is closest to $N$ (ties by selector score), and their
generations are reported, because uniform-random drift grows past $N$ long before the last generation.
The last-``--winner-window`` selection is recorded beside it, with its genomes, as the secondary, budget-matched choice.
Every audited genome gets the twin-free selector audit (novel maps, symmetry energies, column sweeps,
dense forgetting probe; no SGD twins).

The records of each seed are written to ``seeds/`` when the seed is finished. A run that was interrupted takes them from
there when the same command is started again, and evolves only the other seeds. ``--resume`` also accepts a finished run,
so that a list of commands can go on to its analysis.

``--genomes-from SUMMARY`` audits the genomes that a finished run stored and evolves nothing: with ``--selection
final_window`` those of the last ``--winner-window`` generations, with ``primary`` the audited ones once more, for example
at another learning rate. The settings of the evolution must be those of that run.

``--color-mode`` sets the CPPN color mode of every cell. The stored run in ``outputs/paper1/selection_growth_factorial``
is ``rgb``, the default; the design names the HSV configuration, which ``configs/reruns/selection_growth_factorial_hsv.yaml``
runs into a folder of its own. A finished ``summary.json`` is never replaced.

``--drift-crossover`` acts on ``G-DRIFT`` only. There all scores are equal, and under ``both``, the default and the rule
of the stored run, a child of two parents gets the genes that only one of them has from both, which the other growth
cells do only for the rare parents with equal scores. Under ``one_parent`` one of the two, drawn at random, supplies
them, as the parent with the higher score does in the other growth cells. In ``F-DRIFT`` all genomes share one topology,
so no gene belongs to only one parent. That cell keeps the stored rule, and with it the same networks for a seed,
because the two rules assign the draw between the parents differently.

``--pilot`` runs one seed, computes no comparison, and writes ``pilot.json`` with per-cell wall times,
the fixed-topology invariance check, render non-constancy and the size match.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.config import ExperimentConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.selection_growth_factorial import (  # noqa: E402
    fixed_goal_prompt,
    fixed_topology_neat,
    population_from_base,
    random_sparse_dag,
    topology_signature,
)
from efe_picbreeder.diagnostics.selector_ufr import (  # noqa: E402
    audit_genome_against_twins,
    match_genomes_by_size,
    parse_args_with_config,
)
from efe_picbreeder.engine.runner import EvolutionRunner  # noqa: E402
from efe_picbreeder.provenance import build_provenance, json_sha256, write_provenance  # noqa: E402
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds  # noqa: E402

BASE_CONFIG = "configs/default_rff_dinov2.yaml"
CELL_CONFIG = {
    "efe": ("configs/default_rff_dinov2.yaml", None),
    "drift": ("configs/uniform_random_dinov2.yaml", "uniform"),
    "fg": ("configs/default_rff_dinov2.yaml", None),
}
CELLS: tuple[str, ...] = ("G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT", "R-MATCHED")
# Fixed from the stored selector-table EFE winners before any factorial run (median hidden nodes and
# enabled connections of the ten audited EFE RFF-BLR genomes).
DEFAULT_N_HIDDEN = 23
DEFAULT_N_CONNS = 74
CLIP_MODEL = "openai/clip-vit-base-patch32"
CONSTANT_RENDER_STD = 1e-3
# Options that are no setting of the records of a seed.
NOT_IN_PROTOCOL: tuple[str, ...] = ("num_threads", "output_dir", "resume")
NOT_IN_SEED_RECORDS: tuple[str, ...] = ("seeds", "seed_preset", "config", "pilot")
# Settings that decide which genomes a run holds.
EVOLUTION_SETTINGS: tuple[str, ...] = ("color_mode", "generations", "pop_size", "num_parents", "render_size", "winner_window", "genomes_per_cell",
                                       "n_hidden", "n_conns", "drift_crossover")


def base_config(color_mode: str) -> ExperimentConfig:
    """The configuration that every cell shares, in the given CPPN color mode."""
    base = load_config(REPO_ROOT / BASE_CONFIG)
    base.cppn.color_mode = color_mode
    return base


def cell_config(cell: str, base: ExperimentConfig, args: argparse.Namespace, seed: int) -> ExperimentConfig:
    """Evolution config of a cell: observer and encoder from its YAML, evolution settings from ``base``."""
    growth, process = cell.split("-")[0], cell.split("-")[1].lower()
    path, mode = CELL_CONFIG[process]
    cfg = load_config(REPO_ROOT / path)
    cfg.neat = copy.deepcopy(base.neat) if growth == "G" else fixed_topology_neat(base.neat)
    cfg.cppn = copy.deepcopy(base.cppn)
    cfg.selection = copy.deepcopy(base.selection)
    if mode is not None:
        cfg.selection.mode = mode
    if cell == "G-DRIFT":
        cfg.neat.tie_inherits_both = args.drift_crossover == "both"
    cfg.selection.num_parents = int(args.num_parents)
    cfg.evolution.seed = int(seed)
    cfg.evolution.generations = int(args.generations)
    cfg.evolution.pop_size = int(args.pop_size)
    cfg.evolution.device = "cpu"
    cfg.cppn.render_size = int(args.render_size)
    cfg.diagnostics.exp_name = cell
    cfg.diagnostics.grid_interval = 0
    cfg.diagnostics.checkpoint_interval = int(args.generations)
    return cfg


def evolve_cell(
    cell: str,
    cfg: ExperimentConfig,
    encoder: Any,
    observer: Any,
    run_dir: Path,
    *,
    n_hidden: int,
    n_conns: int,
    seed: int,
) -> tuple[list[tuple[Genome, float, int]], dict[str, Any]]:
    """Run one cell; return ``(genome, score, generation)`` for every winner and the fixed-topology base info.

    The logs of an interrupted run in the same folder are removed first, because the runner appends to them.
    """
    for name in ("metrics.jsonl", "lineage.json"):
        (run_dir / name).unlink(missing_ok=True)
    pool: list[tuple[Genome, float, int]] = []

    def _on_gen(gen: int, population: list[Genome], winner_idx: list[int], scores: Any, images: Any, record: Any) -> None:
        sc = scores.score.detach().double().cpu()
        for i in winner_idx:
            pool.append((population[i].clone(), float(sc[i].item()), int(gen)))

    runner = EvolutionRunner(cfg, encoder=encoder, observer=observer, run_dir=run_dir)
    info: dict[str, Any] = {}
    if cell.startswith("F-"):
        base_rng = random.Random(int(seed) * 7_919 + 11)
        base = random_sparse_dag(cfg.cppn, runner.tracker, base_rng, num_hidden=n_hidden, num_conns=n_conns)
        runner.population = population_from_base(base, cfg.evolution.pop_size, cfg.cppn, runner.tracker, base_rng)
        info["base_signature"] = topology_signature(base)
    runner.run(verbose=False, on_generation_end=_on_gen)
    return pool, info


def select_genomes(
    cell: str, pool: list[tuple[Genome, float, int]], k: int, n_hidden: int, last_gen_start: int
) -> tuple[list[Genome], dict[str, Any]]:
    """Size-matched selection over the whole run (primary) and the last-window selection (secondary)."""
    gen_of = {int(g.genome_id): gen for g, _, gen in pool}
    # Ties in size are broken by the latest generation, not the selector score: scores are not
    # comparable across generations (the EFE posterior contracts, drift has no score), and in the
    # fixed-topology cells every genome ties on size.
    picked, rep = match_genomes_by_size({cell: [(g, float(gen)) for g, _, gen in pool]}, k, target_hidden=n_hidden)
    late = [(g, float(gen)) for g, _, gen in pool if gen >= last_gen_start]
    late_pick, late_rep = match_genomes_by_size({cell: late}, k, target_hidden=n_hidden)
    report = {
        "primary": rep["arms"][cell] | {"generations": [gen_of[int(g.genome_id)] for g in picked[cell]]},
        "final_window": late_rep["arms"][cell],
        "final_window_genomes": [g.to_dict() for g in late_pick[cell]],
        "final_window_median_hidden": float(np.median([len(g.hidden_ids()) for g, _ in late])) if late else float("nan"),
    }
    return picked[cell], report


def other_connection_counts(cells: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The R-MATCHED graphs of one seed whose connection count is not that of the genome they are matched to.

    ``cells`` holds the records of a seed by cell. A graph gets more connections than its genome if the genome has
    fewer than the path construction of ``random_sparse_dag`` may need.
    """
    matched = cells.get("R-MATCHED", {"matched_to": [], "audits": []})
    out = []
    for src, audit in zip(matched["matched_to"], matched["audits"]):
        genome = next(a for a in cells[src["cell"]]["audits"] if int(a["genome_id"]) == int(src["genome_id"]))
        if int(genome["num_enabled_conns"]) != int(audit["num_enabled_conns"]):
            out.append({**src, "genome_connections": int(genome["num_enabled_conns"]), "graph_connections": int(audit["num_enabled_conns"])})
    return out


def protocol_of(args: argparse.Namespace) -> dict[str, Any]:
    """The settings that ``summary.json`` states; the two options for stored genomes only where they are used."""
    unused = () if args.genomes_from else ("genomes_from", "selection")
    return {k: v for k, v in vars(args).items() if k not in (*NOT_IN_PROTOCOL, *unused)}


def finished_seed(path: Path, key: str) -> dict[str, Any] | None:
    """The stored records of a seed, ``None`` without a file; records made under other settings stop the run."""
    if not path.exists():
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["settings_key"] != key:
        raise SystemExit(f"{path} was made under other settings; choose another --output-dir")
    return stored


def stored_genomes(run: Mapping[str, Any], seed: int, cell: str, selection: str) -> list[Genome]:
    """The genomes of one cell and seed that a finished run stored: the audited ones or those of the last generations."""
    entry = run["records"][str(seed)][cell]
    raw = entry["selection"].get("final_window_genomes") if selection == "final_window" else [a.get("genome") for a in entry["audits"]]
    if not raw or any(g is None for g in raw):
        raise SystemExit(f"the run holds no genomes of the {selection} selection for {cell}, seed {seed}")
    return [Genome.from_dict(g) for g in raw]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    add_seed_preset_argument(p)
    p.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--pop-size", type=int, default=48)
    p.add_argument("--num-parents", type=int, default=12)
    p.add_argument("--render-size", type=int, default=112)
    p.add_argument("--winner-window", type=int, default=10)
    p.add_argument("--genomes-per-cell", type=int, default=5)
    p.add_argument("--n-hidden", type=int, default=DEFAULT_N_HIDDEN)
    p.add_argument("--n-conns", type=int, default=DEFAULT_N_CONNS)
    p.add_argument("--num-sweeps", type=int, default=16)
    p.add_argument("--forget-steps", type=int, default=150)
    p.add_argument("--forget-lr", type=float, default=3e-3, help="Learning rate of the masked fine-tuning (stored run: 3e-3).")
    p.add_argument("--color-mode", choices=("rgb", "hsv"), default="rgb", help="CPPN color mode of every cell (stored run: rgb).")
    p.add_argument("--drift-crossover", choices=("both", "one_parent"), default="both",
                   help="Who supplies the genes that only one parent has in G-DRIFT (stored run: both).")
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--output-dir", type=str, default="outputs/paper1/selection_growth_factorial")
    p.add_argument("--pilot", action="store_true", help="One seed, no comparisons; writes pilot.json.")
    p.add_argument("--resume", action="store_true", help="Leave a finished run with the same settings as it is and end without an error.")
    p.add_argument("--genomes-from", type=str, default=None, help="summary.json of a finished run whose stored genomes are audited; nothing is evolved.")
    p.add_argument("--selection", choices=("primary", "final_window"), default="final_window", help="With --genomes-from: which of its genomes.")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args_with_config(build_parser(), argv)
    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    seeds = resolve_seeds(args.seeds, args.seed_preset, [42])
    if args.pilot:
        seeds = seeds[:1]
    out_dir = Path(args.output_dir)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    path = out_dir / ("pilot.json" if args.pilot else "summary.json")
    protocol = protocol_of(args)
    if path.exists():
        same = json.loads(path.read_text(encoding="utf-8"))["protocol"] == json.loads(json.dumps(protocol))
        if args.resume and same:
            print(f"[factorial] {path} holds this run, finished", flush=True)
            return
        raise SystemExit(f"{path} holds a finished run; choose another --output-dir")
    source = None
    if args.genomes_from:
        source = json.loads((REPO_ROOT / args.genomes_from).read_text(encoding="utf-8"))
        made = {"color_mode": "rgb", "drift_crossover": "both", **source["protocol"]}  # the first run did not name these two
        if other := {k: (made[k], protocol[k]) for k in EVOLUTION_SETTINGS if made[k] != protocol[k]}:
            raise SystemExit(f"{args.genomes_from} was evolved with other settings: {other}")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_key = json_sha256({k: v for k, v in protocol.items() if k not in NOT_IN_SEED_RECORDS})[:16]
    commit = build_provenance({}, repo_root=REPO_ROOT)["git_commit"]

    from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder
    from efe_picbreeder.diagnostics.semantic_emergence import FixedGoalClipObserver
    from efe_picbreeder.observer.semantic_efe import CONCRETE_CONCEPT_PROMPTS_64, CLIPTextEncoderCache

    dino = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", pooling="cls", cpu_bf16=True)
    clip = CLIPEncoder(model_name=CLIP_MODEL, device="cpu", cpu_bf16=True) if source is None and any("FG" in c for c in args.cells) else None
    text_cache = CLIPTextEncoderCache(model_name=CLIP_MODEL, device="cpu") if clip is not None else None
    base = base_config(args.color_mode)
    audit_cppn = copy.deepcopy(base.cppn)
    audit_cppn.render_size = int(args.render_size)
    renderer = CPPNRenderer(audit_cppn, device="cpu")
    last_gen_start = max(0, int(args.generations) - int(args.winner_window))

    records: dict[str, dict[str, Any]] = {}
    seed_runs: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        seed_path = out_dir / "seeds" / f"seed{seed}.json"
        done = None if args.pilot else finished_seed(seed_path, seed_key)
        if done is not None:
            print(f"[factorial] seed={seed} was finished before", flush=True)
            records[str(seed)] = done["records"]
            seed_runs[str(seed)] = {k: done[k] for k in ("git_commit", "wall_time_s")}
            continue
        t_seed = time.perf_counter()
        rec_seed: dict[str, Any] = {}
        for cell in args.cells:
            t0 = time.perf_counter()
            entry: dict[str, Any] = {}
            if cell in ("R-CONSTRUCT", "R-MATCHED"):
                from efe_picbreeder.cppn import InnovationTracker

                tracker = InnovationTracker(initial_node_id=base.cppn.num_inputs + base.cppn.num_outputs)
                rng = random.Random(int(seed) * 104_729 + (5 if cell == "R-CONSTRUCT" else 6))
                if cell == "R-CONSTRUCT":
                    sizes = [(int(args.n_hidden), int(args.n_conns))] * int(args.genomes_per_cell)
                    entry["matched_to"] = None
                else:
                    sizes, entry["matched_to"] = [], []
                    for src in ("G-EFE", "G-FG", "G-DRIFT"):
                        for a in rec_seed.get(src, {}).get("audits", []):
                            sizes.append((int(a["num_hidden_nodes"]), int(a["num_enabled_conns"])))
                            entry["matched_to"].append({"cell": src, "genome_id": int(a["genome_id"])})
                genomes = []
                for h, e in sizes:
                    lo = 2 * h + int(base.cppn.num_outputs) - 1
                    genomes.append(random_sparse_dag(base.cppn, tracker, rng, num_hidden=h, num_conns=max(e, lo)))
                entry["evolution_wall_s"] = 0.0
            elif source is not None:
                genomes = stored_genomes(source, seed, cell, args.selection)
                entry["evolution_wall_s"] = 0.0
            else:
                cfg = cell_config(cell, base, args, seed)
                encoder, observer = dino, None
                if "FG" in cell:
                    prompt = fixed_goal_prompt(seed, CONCRETE_CONCEPT_PROMPTS_64)
                    encoder = clip
                    observer = FixedGoalClipObserver(
                        target_text_embed=text_cache.encode_texts([prompt])[0],
                        target_label=prompt,
                        sigma0_sq=cfg.observer.sigma0_sq,
                        alpha_jit=cfg.encoder.alpha_jit,
                        device="cpu",
                    )
                    entry["fixed_goal_prompt"] = prompt
                print(f"[factorial] evolve {cell} seed={seed}", flush=True)
                pool, info = evolve_cell(
                    cell, cfg, encoder, observer, out_dir / "runs" / f"{cell}_seed{seed}",
                    n_hidden=args.n_hidden, n_conns=args.n_conns, seed=seed,
                )
                entry["evolution_wall_s"] = float(time.perf_counter() - t0)
                genomes, sel = select_genomes(cell, pool, int(args.genomes_per_cell), args.n_hidden, last_gen_start)
                entry["selection"] = sel
                if cell.startswith("F-"):
                    entry["topology_invariant"] = all(
                        topology_signature(g) == info["base_signature"] for g, _, _ in pool
                    )
            t1 = time.perf_counter()
            audits = []
            for rank, g in enumerate(genomes):
                img = renderer.render_batch([g], render_size=int(args.render_size))
                render_std = float(img.float().std().item())
                print(f"[factorial] audit {cell} seed={seed} genome={g.genome_id} hidden={len(g.hidden_ids())}", flush=True)
                a = audit_genome_against_twins(
                    g, renderer, dino, num_twins=0, include_sparse=False,
                    render_size=int(args.render_size), num_sweeps=int(args.num_sweeps),
                    sweep_seed=1000 + int(seed), forget_steps=int(args.forget_steps), forget_lr=float(args.forget_lr),
                )
                a["render_std"] = render_std
                a["render_non_constant"] = render_std > CONSTANT_RENDER_STD
                a["genome"] = g.to_dict()  # so that a probe can be repeated without evolving again
                audits.append(a)
            entry["audit_wall_s"] = float(time.perf_counter() - t1)
            entry["audits"] = audits
            rec_seed[cell] = entry
            if cell == "R-MATCHED":
                entry["other_connection_count"] = other_connection_counts(rec_seed)
                print(f"[factorial] {len(entry['other_connection_count'])} of {len(audits)} matched random graphs have another "
                      "connection count than their genome", flush=True)
            print(f"[factorial] {cell} seed={seed}: evolve {entry['evolution_wall_s']:.0f}s audit {entry['audit_wall_s']:.0f}s", flush=True)
        records[str(seed)] = rec_seed
        seed_runs[str(seed)] = {"git_commit": commit, "wall_time_s": float(time.perf_counter() - t_seed)}
        if not args.pilot:
            seed_path.parent.mkdir(exist_ok=True)
            tmp = seed_path.with_name(seed_path.name + ".tmp")
            tmp.write_text(json.dumps({"settings_key": seed_key, **seed_runs[str(seed)], "records": rec_seed}, default=float), encoding="utf-8")
            tmp.replace(seed_path)

    payload: dict[str, Any] = {
        "experiment": "selection_growth_factorial" + ("_pilot" if args.pilot else ""),
        "design": "docs/prereg-selection-vs-growth-factorial_2026-12-15.md",
        "protocol": protocol,
        "seeds": [int(s) for s in seeds],
        "records": records,
        "seed_runs": seed_runs,
        "wall_time_s": float(sum(r["wall_time_s"] for r in seed_runs.values())),
    }
    if "R-MATCHED" in args.cells:
        payload["matched_graphs"] = {
            "graphs": sum(len(r["R-MATCHED"]["audits"]) for r in records.values()),
            "with_other_connection_count": sum(len(r["R-MATCHED"]["other_connection_count"]) for r in records.values()),
        }
    if args.pilot:
        checks: dict[str, Any] = {}
        for seed, rs in records.items():
            for cell, e in rs.items():
                checks[f"{cell}_seed{seed}"] = {
                    "evolution_wall_s": e["evolution_wall_s"],
                    "audit_wall_s": e["audit_wall_s"],
                    "topology_invariant": e.get("topology_invariant"),
                    "all_renders_non_constant": all(a["render_non_constant"] for a in e["audits"]),
                    "audited_hidden_nodes": [a["num_hidden_nodes"] for a in e["audits"]],
                    "audited_enabled_conns": [a["num_enabled_conns"] for a in e["audits"]],
                    "selection": e.get("selection"),
                    "fixed_goal_prompt": e.get("fixed_goal_prompt"),
                }
        payload["pilot_checks"] = checks
        payload["note"] = "Pilot: no comparison is computed."
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    write_provenance(path, build_provenance({"protocol": protocol}, repo_root=REPO_ROOT))
    print(f"[factorial] wrote {path} ({payload['wall_time_s'] / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

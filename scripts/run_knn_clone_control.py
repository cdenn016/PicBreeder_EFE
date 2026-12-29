r"""Clone-control runs for the nearest-neighbor novelty baseline of Paper 1.

The Table 1 baseline ``baseline_b_asal_knn`` scores a candidate by its mean cosine distance to the
``k = 15`` nearest points of ``archive U current batch``. NEAT carries two unmutated elitism clones
into every generation, and a mean over fifteen neighbors still ranks a clone highly when fourteen of
them are far, so the winner archive stores the same image twice. This script varies the two knobs
that decide whether that happens:

``knn_k``            1, 3 or 15. With ``k = 1`` a clone scores exactly zero (its nearest neighbor is
                     its archived original) and is never preferred.
``clones barred``    the elitism clones are removed from the candidate set by
                     :class:`efe_picbreeder.observer.clone_bar.CloneBarredObserver`.

Every other setting is the Table 1 budget of ``scripts/run_ablations.py`` (population 48, 12 winners,
200 generations, 112-pixel renders, frozen DINOv2-S/14 with CPU bf16, ``revisit_min_gen_gap = 10``),
so the ``k = 15`` arm with clones eligible is a rerun of the stored baseline on the current code.

One further arm applies the same bar to the proposed selector (``rff_blr_clones_barred``, built from
``configs/default_rff_dinov2.yaml``), so that a comparison of clone-free archives treats both
selectors alike. ``rff_blr_clones_eligible`` is a rerun of the stored ``full_rff_blr`` regime and
exists only as a reproduction check. Neither is in the default arm list; name them with ``--arms``.

The other five Table 1 selectors have arms of the same two kinds, each built from its Table 1
config: ``pixel_surprisal``, ``knn_k15_jitter`` (nearest-neighbor novelty with the shift penalty),
``rnd_no_replay``, ``rnd_replay`` and ``exact_gp``. Their ``clones_eligible`` arms are reruns of the
stored regimes and serve as reproduction checks. Pixel surprisal selects on a 32-pixel pixel
encoder, so its winner archive is in pixel space; as in ``scripts/run_ablations.py`` the winners'
images are also encoded with DINOv2, and those embeddings are saved to
``uniform_dinov2_archive.pt`` so that the archive metrics of every arm are in one space.

Each run folder holds what :class:`EvolutionRunner` writes (``metrics.jsonl``, ``lineage.json``, the
final checkpoint with the winner archive) plus ``run_summary.json`` with the number of elitism
clones selected as winners in each generation. Analysis is in ``scripts/analyze_knn_clone_control.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def _early_threads(argv: list[str], default: int = 8) -> int:
    """Read ``--num-threads`` before NumPy and PyTorch are imported so BLAS and OpenMP honor it."""
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


_NUM_THREADS = _early_threads(sys.argv[1:])
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(_NUM_THREADS)

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import ExperimentConfig, load_config
from efe_picbreeder.cppn import Genome
from efe_picbreeder.encoder import DINOv2Encoder, PixelEncoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.engine.runner import build_observer
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG, CloneBarredObserver
from efe_picbreeder.provenance import build_provenance, write_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent
KNN_CONFIG = "configs/baseline_b_asal_knn.yaml"
RFF_CONFIG = "configs/default_rff_dinov2.yaml"
DEFAULT_SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]


@dataclass(frozen=True)
class Arm:
    """One selector setting: a base config, an optional ``knn_k`` override and the clone bar."""

    name: str
    base_config: str
    knn_k: int | None
    clones_barred: bool


def _knn_arm(knn_k: int, clones_barred: bool) -> Arm:
    name = f"knn_k{int(knn_k)}_clones_{'barred' if clones_barred else 'eligible'}"
    return Arm(name=name, base_config=KNN_CONFIG, knn_k=int(knn_k), clones_barred=bool(clones_barred))


# Most decisive arms first so an interrupted batch still answers the question.
DEFAULT_ARMS: list[Arm] = [
    _knn_arm(15, True),
    _knn_arm(1, False),
    _knn_arm(15, False),
    _knn_arm(1, True),
    _knn_arm(3, False),
    _knn_arm(3, True),
]
EXTRA_ARMS: list[Arm] = [
    Arm(name="rff_blr_clones_barred", base_config=RFF_CONFIG, knn_k=None, clones_barred=True),
    Arm(name="rff_blr_clones_eligible", base_config=RFF_CONFIG, knn_k=None, clones_barred=False),
]
# The remaining Table 1 selectors: label -> (config, stored regime of scripts/run_ablations.py).
TABLE1_SELECTORS: dict[str, tuple[str, str]] = {
    "pixel_surprisal": ("configs/baseline_a_pixel_surprisal.yaml", "baseline_a_pixel_surprisal"),
    "knn_k15_jitter": ("configs/baseline_b_asal_knn_jitter.yaml", "baseline_b_asal_knn_jitter"),
    "rnd_no_replay": ("configs/baseline_c_no_replay.yaml", "baseline_c_no_replay"),
    "rnd_replay": ("configs/ensemble_rnd_dinov2.yaml", "full_ensemble_replay"),
    "exact_gp": ("configs/exact_gp_dinov2.yaml", "full_exact_gp"),
}
for _label, (_config, _regime) in TABLE1_SELECTORS.items():
    for _barred in (True, False):
        EXTRA_ARMS.append(
            Arm(name=f"{_label}_clones_{'barred' if _barred else 'eligible'}", base_config=_config, knn_k=None, clones_barred=_barred)
        )
ALL_ARMS: dict[str, Arm] = {a.name: a for a in DEFAULT_ARMS + EXTRA_ARMS}


def build_cfg(
    arm: Arm,
    seed: int,
    *,
    pop_size: int,
    num_parents: int,
    generations: int,
    render_size: int,
    exp_name: str,
) -> ExperimentConfig:
    """The stored baseline config with the Table 1 budget overrides of ``run_ablations.py``."""
    cfg = load_config(REPO_ROOT / arm.base_config)
    cfg.evolution.seed = int(seed)
    cfg.evolution.pop_size = int(pop_size)
    cfg.evolution.generations = int(generations)
    cfg.evolution.device = "cpu"
    cfg.cppn.render_size = int(render_size)
    cfg.selection.num_parents = int(num_parents)
    cfg.encoder.cpu_bf16 = True
    cfg.observer.update_steps = 10
    if arm.knn_k is not None:
        cfg.observer.knn_k = int(arm.knn_k)
    cfg.diagnostics.exp_name = exp_name
    cfg.diagnostics.grid_interval = 20
    cfg.diagnostics.checkpoint_interval = int(generations)
    cfg.diagnostics.revisit_min_gen_gap = 10
    cfg.diagnostics.revisit_cos_threshold = 0.95
    return cfg


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def is_same_run(stored: dict[str, Any], name: str, *, generations: int, pop_size: int, num_parents: int, render_size: int) -> bool:
    """Whether a stored ``run_summary.json`` belongs to arm ``name`` at this budget."""
    return (
        stored.get("arm") == name
        and int(stored.get("generations", -1)) == generations
        and int(stored.get("pop_size", -1)) == pop_size
        and int(stored.get("num_parents", -1)) == num_parents
        and int(stored["config"]["cppn"]["render_size"]) == render_size
    )


def run_one(
    arm: Arm,
    seed: int,
    dinov2: DINOv2Encoder,
    pixel: PixelEncoder,
    output_dir: Path,
    *,
    pop_size: int,
    num_parents: int,
    generations: int,
    render_size: int,
    resume: bool,
    on_generation: Callable[[int, list[Genome], list[int]], None] | None = None,
) -> dict[str, Any]:
    """Run one arm and seed, or return its stored summary when ``resume`` finds it complete.

    A finished run that is not reused is never deleted: the script stops instead. ``on_generation``, if given, gets
    the generation, its population and the indices of its winners before the next population is bred; it reads and
    changes nothing of the search. A reused run calls it for no generation.
    """
    name = arm.name
    run_dir = output_dir / "runs" / f"{name}_seed{seed}"
    summary_path = run_dir / "run_summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    ckpt_path = run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt"
    uniform_path = run_dir / "uniform_dinov2_archive.pt"
    cfg = build_cfg(
        arm,
        seed,
        pop_size=pop_size,
        num_parents=num_parents,
        generations=generations,
        render_size=render_size,
        exp_name=name,
    )
    pixel_space = cfg.encoder.backend == "pixel"
    encoder = pixel if pixel_space else dinov2
    if (
        resume
        and summary_path.exists()
        and ckpt_path.exists()
        and metrics_path.exists()
        and _count_lines(metrics_path) >= generations
        and (not pixel_space or uniform_path.exists())
    ):
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
        if is_same_run(stored, name, generations=generations, pop_size=pop_size, num_parents=num_parents, render_size=render_size):
            print(f"  reusing completed run {name} seed={seed}", flush=True)
            return stored
    if summary_path.exists():
        raise SystemExit(f"{run_dir} holds a finished run, which would be deleted; pass --resume with its settings to reuse it or choose another --output-dir.")
    for stale in (metrics_path, run_dir / "lineage.json", summary_path, uniform_path):
        if stale.exists():
            stale.unlink()

    wrapper: CloneBarredObserver | None = None
    if arm.clones_barred:
        inner = build_observer(cfg, embed_dim=encoder.dim, device=torch.device("cpu"), encoder=encoder)
        wrapper = CloneBarredObserver(inner)
        runner = EvolutionRunner(cfg, encoder=encoder, observer=wrapper, run_dir=run_dir)
        wrapper.bind(lambda: runner.population)
    else:
        runner = EvolutionRunner(cfg, encoder=encoder, run_dir=run_dir)

    clone_winners_per_gen: list[int] = []
    clones_in_population_per_gen: list[int] = []
    uniform_rows: list[torch.Tensor] = []
    uniform_gens: list[int] = []

    def _on_gen(gen: int, population: list[Genome], winner_idx: list[int], images: torch.Tensor | None = None, **_: Any) -> None:
        flags = [bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in population]
        clones_in_population_per_gen.append(int(sum(flags)))
        clone_winners_per_gen.append(int(sum(flags[i] for i in winner_idx)))
        if pixel_space:
            # as scripts/run_ablations.py: the winners' images, one unshifted view, in DINOv2 space
            uniform_rows.append(dinov2.encode(images[winner_idx]).detach().float().cpu())  # (M, d)
            uniform_gens.extend([int(gen)] * len(winner_idx))
        if on_generation is not None:
            on_generation(int(gen), population, [int(i) for i in winner_idx])

    t0 = time.perf_counter()
    runner.run(verbose=False, on_generation_end=_on_gen)
    wall = time.perf_counter() - t0
    if pixel_space:
        torch.save({"archive_embeddings": torch.cat(uniform_rows, dim=0), "archive_gens": uniform_gens}, uniform_path)

    summary: dict[str, Any] = {
        "arm": name,
        "base_config": arm.base_config,
        "knn_k": arm.knn_k,
        "clones_barred": bool(arm.clones_barred),
        "seed": int(seed),
        "generations": int(generations),
        "pop_size": int(pop_size),
        "num_parents": int(num_parents),
        "wall_time_s": float(wall),
        "num_threads": int(torch.get_num_threads()),
        "clone_winners_total": int(sum(clone_winners_per_gen)),
        "clones_in_population_total": int(sum(clones_in_population_per_gen)),
        "clone_winners_per_gen": clone_winners_per_gen,
        "clones_removed_from_candidates_total": int(wrapper.total_barred) if wrapper is not None else 0,
        "config": cfg.to_dict(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--arms",
        type=str,
        nargs="+",
        default=None,
        choices=sorted(ALL_ARMS),
        help="Arms to run, in the order given (default: the six nearest-neighbor arms).",
    )
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/knn_clone_control_10seed")
    parser.add_argument("--num-threads", type=int, default=8, help="CPU intra-op threads (at most 8 here).")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs on disk.")
    args = parser.parse_args()

    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine.")
    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    arms = list(DEFAULT_ARMS) if args.arms is None else [ALL_ARMS[a] for a in args.arms]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"arms={[a.name for a in arms]} seeds={args.seeds} gens={args.generations} "
        f"pop={args.pop_size} M={args.num_parents} threads={torch.get_num_threads()} resume={args.resume}",
        flush=True,
    )
    dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device=torch.device("cpu"), cpu_bf16=True)
    pixel = PixelEncoder(target_size=32, device=torch.device("cpu"))

    total = len(arms) * len(args.seeds)
    done = 0
    t_all = time.perf_counter()
    for arm in arms:
        for seed in args.seeds:
            done += 1
            print(f"[{done}/{total}] {arm.name} seed={seed}", flush=True)
            s = run_one(
                arm,
                seed,
                dinov2,
                pixel,
                output_dir,
                pop_size=args.pop_size,
                num_parents=args.num_parents,
                generations=args.generations,
                render_size=args.render_size,
                resume=args.resume,
            )
            print(
                f"    wall={s['wall_time_s']:.1f}s clone_winners={s['clone_winners_total']} "
                f"of {s['clones_in_population_total']} clones carried; elapsed {time.perf_counter() - t_all:.0f}s",
                flush=True,
            )

    # The manifest lists every completed run in the output folder, including earlier invocations.
    rows: list[dict[str, Any]] = []
    for summary_path in sorted((output_dir / "runs").glob("*/run_summary.json")):
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append({k: v for k, v in stored.items() if k not in ("config", "clone_winners_per_gen")})
    manifest = {
        "arms": sorted({str(r["arm"]) for r in rows}),
        "seeds": sorted({int(r["seed"]) for r in rows}),
        "generations": int(args.generations),
        "pop_size": int(args.pop_size),
        "num_parents": int(args.num_parents),
        "render_size": int(args.render_size),
        "num_threads": int(args.num_threads),
        "base_configs": {a.name: a.base_config for a in ALL_ARMS.values()},
        "runs": rows,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_provenance(
        manifest_path,
        build_provenance(
            {k: v for k, v in manifest.items() if k != "runs"},
            repo_root=REPO_ROOT,
        ),
    )
    print(f"done: {total} runs in {time.perf_counter() - t_all:.0f}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

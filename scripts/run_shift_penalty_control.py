r"""Runs for hypothesis 8 of ``docs/peer-review_2026-12-20.md``: what the shift penalty removes.

Every arm runs at the Table 1 budget with elitism clones barred from selection, as in
``scripts/run_knn_clone_control.py``, whose configuration builder and run layout this script reuses.
The arms change one thing each relative to a clone-barred Table 1 selector.

Anti-aliased rendering. The standard renderer takes one point sample of the CPPN per pixel. The
``*_aa4`` arms replace the runner's renderer by
:class:`efe_picbreeder.cppn.supersample.SupersampledRenderer` with factor 4, which evaluates the
genome on a grid four times finer per axis and averages over one pixel. The pre-seed stimuli of
RFF-BLR are images and not genomes, so they are unchanged.

``knn_k15_aa4``              nearest-neighbor novelty, k = 15, no shift penalty.
``rff_blr_aa4``              RFF-BLR with its shift penalty.
``rff_blr_no_penalty_aa4``   RFF-BLR with $\alpha_{\mathrm{jit}} = 0$.

Standard rendering.

``rff_blr_no_penalty``       RFF-BLR with $\alpha_{\mathrm{jit}} = 0$, so that
                             $\hat\sigma^2_{\mathrm{alea}} = \sigma_0^2$ in the score and in the update.
``rff_blr_divisor_only``     the shift variance enters the score's divisor and not the update weight.
``rff_blr_update_only``      the shift variance enters the update weight and not the score.
``rff_blr_integer_shift``    the second view is a diagonal translation by one whole pixel
                             (``jitter_max_shift_px = 2``), which involves no interpolation, where the
                             standard view is the half-pixel bilinear resample, a $2 \times 2$ box blur.
``rff_blr_reference``        RFF-BLR through this script's code path with every switch at its default;
                             it must reproduce ``rff_blr_clones_barred`` of the clone-control runs.
``knn_k15_reference``       plain nearest-neighbor novelty, k = 15; it must reproduce
                             ``knn_k15_clones_barred``.
``knn_k15_jitter_reference`` nearest-neighbor novelty with the shift penalty as a divisor; it must
                             reproduce ``knn_k15_jitter_clones_barred``.

``uniform_random_barred``    parents drawn uniformly among the candidates that are not elite copies
                             (Boltzmann selection with $\beta = 0$, since mode ``uniform`` ignores the bar).
``uniform_random_barred_one_parent``
                             the same, but the genes that only one of two parents has come from one of them,
                             drawn at random, and not from both (``neat.tie_inherits_both`` false). Under random
                             selection all scores are equal, so this rule decides every crossover.

The three reference arms exist because the clone-control runs kept no genomes.

Each run stores the genomes of its winners (``winner_genomes.json.gz``) so that an archive can be
re-rendered under the other renderer afterwards. ``--config`` reads the options from a YAML file.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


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
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_knn_clone_control as control  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.cppn import Genome  # noqa: E402
from efe_picbreeder.cppn.supersample import SupersampledRenderer  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import parse_args_with_config  # noqa: E402
from efe_picbreeder.encoder import DINOv2Encoder  # noqa: E402
from efe_picbreeder.engine import EvolutionRunner  # noqa: E402
from efe_picbreeder.engine.runner import build_observer  # noqa: E402
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG, CloneBarredObserver  # noqa: E402
from efe_picbreeder.observer.jitter_routing import JitterRoutingObserver  # noqa: E402
from efe_picbreeder.provenance import build_provenance, write_provenance  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS: list[int] = list(control.DEFAULT_SEEDS)


@dataclass(frozen=True)
class ShiftArm:
    """One arm: a clone-barred Table 1 selector with at most one change."""

    name: str
    base_config: str
    knn_k: int | None = None
    alpha_jit: float | None = None  # None keeps the value of the base config
    jitter_max_shift_px: float | None = None  # None keeps the value of the base config
    score_uses_jitter: bool = True
    update_uses_jitter: bool = True
    route_jitter: bool = False  # wrap the observer in JitterRoutingObserver
    aa_factor: int = 1
    tie_inherits_both: bool = True  # crossover of parents with equal scores (neat.tie_inherits_both)


ARMS: dict[str, ShiftArm] = {
    a.name: a
    for a in [
        ShiftArm("knn_k15_reference", control.KNN_CONFIG, knn_k=15),
        ShiftArm("knn_k15_jitter_reference", "configs/baseline_b_asal_knn_jitter.yaml"),
        ShiftArm("knn_k15_aa4", control.KNN_CONFIG, knn_k=15, aa_factor=4),
        ShiftArm("rff_blr_aa4", control.RFF_CONFIG, aa_factor=4),
        ShiftArm("rff_blr_no_penalty", control.RFF_CONFIG, alpha_jit=0.0),
        ShiftArm("rff_blr_no_penalty_aa4", control.RFF_CONFIG, alpha_jit=0.0, aa_factor=4),
        ShiftArm("rff_blr_integer_shift", control.RFF_CONFIG, jitter_max_shift_px=2.0),
        ShiftArm("rff_blr_divisor_only", control.RFF_CONFIG, score_uses_jitter=True, update_uses_jitter=False, route_jitter=True),
        ShiftArm("rff_blr_update_only", control.RFF_CONFIG, score_uses_jitter=False, update_uses_jitter=True, route_jitter=True),
        ShiftArm("rff_blr_reference", control.RFF_CONFIG, route_jitter=True),
        ShiftArm("uniform_random_barred", "configs/uniform_random_barred_dinov2.yaml"),
        ShiftArm("uniform_random_barred_one_parent", "configs/uniform_random_barred_dinov2.yaml", tie_inherits_both=False),
    ]
}


def build_cfg(arm: ShiftArm, seed: int, *, pop_size: int, num_parents: int, generations: int, render_size: int) -> Any:
    """The clone-control configuration of the arm's selector with the arm's overrides applied."""
    cfg = control.build_cfg(
        control.Arm(name=arm.name, base_config=arm.base_config, knn_k=arm.knn_k, clones_barred=True),
        seed,
        pop_size=pop_size,
        num_parents=num_parents,
        generations=generations,
        render_size=render_size,
        exp_name=arm.name,
    )
    if arm.alpha_jit is not None:
        cfg.encoder.alpha_jit = float(arm.alpha_jit)
    if arm.jitter_max_shift_px is not None:
        cfg.encoder.jitter_max_shift_px = float(arm.jitter_max_shift_px)
    cfg.neat.tie_inherits_both = arm.tie_inherits_both
    return cfg


def run_one(
    arm: ShiftArm,
    seed: int,
    dinov2: DINOv2Encoder,
    output_dir: Path,
    *,
    pop_size: int,
    num_parents: int,
    generations: int,
    render_size: int,
    resume: bool,
    aa_chunk_size: int,
) -> dict[str, Any]:
    """Run one arm and seed, or return its stored summary when ``resume`` finds it complete.

    A finished run that is not reused is never deleted: the script stops instead.
    """
    run_dir = output_dir / "runs" / f"{arm.name}_seed{seed}"
    summary_path = run_dir / "run_summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    genomes_path = run_dir / "winner_genomes.json.gz"
    ckpt_path = run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt"
    cfg = build_cfg(arm, seed, pop_size=pop_size, num_parents=num_parents, generations=generations, render_size=render_size)
    if (
        resume
        and summary_path.exists()
        and ckpt_path.exists()
        and genomes_path.exists()
        and metrics_path.exists()
        and control._count_lines(metrics_path) >= generations
    ):
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
        if control.is_same_run(stored, arm.name, generations=generations, pop_size=pop_size, num_parents=num_parents, render_size=render_size):
            print(f"  reusing completed run {arm.name} seed={seed}", flush=True)
            return stored
    if summary_path.exists():
        raise SystemExit(f"{run_dir} holds a finished run, which would be deleted; pass --resume with its settings to reuse it or choose another --output-dir.")
    for stale in (metrics_path, run_dir / "lineage.json", summary_path, genomes_path):
        if stale.exists():
            stale.unlink()

    inner = build_observer(cfg, embed_dim=dinov2.dim, device=torch.device("cpu"), encoder=dinov2)
    if arm.route_jitter:
        inner = JitterRoutingObserver(inner, score_uses_jitter=arm.score_uses_jitter, update_uses_jitter=arm.update_uses_jitter)
    wrapper = CloneBarredObserver(inner)
    runner = EvolutionRunner(cfg, encoder=dinov2, observer=wrapper, run_dir=run_dir)
    wrapper.bind(lambda: runner.population)
    if arm.aa_factor > 1:
        # The runner builds its renderer from cfg.cppn; the pre-seed above has already been encoded.
        runner.renderer = SupersampledRenderer(runner.renderer, factor=arm.aa_factor, chunk_size=aa_chunk_size)

    clone_winners_per_gen: list[int] = []
    clones_in_population_per_gen: list[int] = []
    winner_genomes: list[dict[str, Any]] = []

    def _on_gen(gen: int, population: list[Genome], winner_idx: list[int], **_: Any) -> None:
        flags = [bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in population]
        clones_in_population_per_gen.append(int(sum(flags)))
        clone_winners_per_gen.append(int(sum(flags[i] for i in winner_idx)))
        for i in winner_idx:
            record = population[i].to_dict()
            record["gen"] = int(gen)
            winner_genomes.append(record)

    t0 = time.perf_counter()
    runner.run(verbose=False, on_generation_end=_on_gen)
    wall = time.perf_counter() - t0
    with gzip.open(genomes_path, "wt", encoding="utf-8") as fh:
        json.dump(winner_genomes, fh)

    summary: dict[str, Any] = {
        "arm": arm.name,
        "base_config": arm.base_config,
        "knn_k": arm.knn_k,
        "clones_barred": True,
        "alpha_jit": float(cfg.encoder.alpha_jit),
        "jitter_max_shift_px": float(cfg.encoder.jitter_max_shift_px),
        "score_uses_jitter": bool(arm.score_uses_jitter),
        "update_uses_jitter": bool(arm.update_uses_jitter),
        "route_jitter": bool(arm.route_jitter),
        "aa_factor": int(arm.aa_factor),
        "seed": int(seed),
        "generations": int(generations),
        "pop_size": int(pop_size),
        "num_parents": int(num_parents),
        "wall_time_s": float(wall),
        "num_threads": int(torch.get_num_threads()),
        "clone_winners_total": int(sum(clone_winners_per_gen)),
        "clones_in_population_total": int(sum(clones_in_population_per_gen)),
        "clone_winners_per_gen": clone_winners_per_gen,
        "clones_removed_from_candidates_total": int(wrapper.total_barred),
        "winner_genomes_stored": len(winner_genomes),
        "config": cfg.to_dict(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--arms", type=str, nargs="+", default=None, choices=sorted(ARMS), help="Arms to run, in the order given (required).")
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--aa-chunk-size", type=int, default=16, help="Genomes per fine-grid render call.")
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/shift_penalty_control_10seed")
    parser.add_argument("--num-threads", type=int, default=8, help="CPU intra-op threads (at most 8 here).")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs on disk.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parse_args_with_config(parser)
    if not args.arms:
        parser.error("name the arms to run with --arms or in the file of --config")
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine.")
    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    arms = [ARMS[a] for a in args.arms]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"arms={[a.name for a in arms]} seeds={args.seeds} gens={args.generations} pop={args.pop_size} "
        f"M={args.num_parents} threads={torch.get_num_threads()} resume={args.resume}",
        flush=True,
    )
    dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device=torch.device("cpu"), cpu_bf16=True)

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
                output_dir,
                pop_size=args.pop_size,
                num_parents=args.num_parents,
                generations=args.generations,
                render_size=args.render_size,
                resume=args.resume,
                aa_chunk_size=args.aa_chunk_size,
            )
            print(
                f"    wall={s['wall_time_s']:.1f}s clone_winners={s['clone_winners_total']} "
                f"of {s['clones_in_population_total']} clones carried; elapsed {time.perf_counter() - t_all:.0f}s",
                flush=True,
            )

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
        "arm_definitions": {a.name: a.__dict__ for a in ARMS.values()},
        "runs": rows,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_provenance(manifest_path, build_provenance({k: v for k, v in manifest.items() if k != "runs"}, repo_root=REPO_ROOT))
    print(f"done: {total} runs in {time.perf_counter() - t_all:.0f}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

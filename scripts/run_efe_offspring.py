r"""Runs of the offspring expected-free-energy selector at the Table 1 budget.

The selector is :class:`efe_picbreeder.observer.offspring_efe.OffspringEfeObserver`: each individual
is scored by minus the expected free energy of letting it reproduce, under a model of offspring that
is learned in the run from the parent-child pairs seen so far. Every other setting is that of the
stored RFF-BLR runs (``configs/default_rff_dinov2.yaml`` with the Table 1 overrides of
``scripts/run_knn_clone_control.py``: population 48, 12 winners, 200 generations, 112-pixel renders,
frozen DINOv2-S/14 with CPU bf16, two shifted views), so the encoder, the random features, the
reproduction operators and the Boltzmann rule are shared with the comparison arms.

``efe_offspring``       the full score: leverage and the view noise predicted for the child.
``efe_novelty_only``    the same score with one view noise for every policy, which leaves the
                        leverage as the only policy-dependent quantity.

Each is available with the elitism clones barred from selection (the default arms, matching
``rff_blr_clones_barred`` and ``knn_k15_clones_barred`` of the clone control) or eligible.

Run folders have the layout of the clone control (``metrics.jsonl``, ``lineage.json``, the final
checkpoint with the winner archive, ``run_summary.json``), and ``metrics.jsonl`` carries the
selector's per-generation diagnostics under ``efe_*`` keys. Analysis is in
``scripts/analyze_efe_offspring.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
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

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn import Genome
from efe_picbreeder.encoder import DINOv2Encoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG
from efe_picbreeder.observer.offspring_efe import OffspringEfeObserver
from efe_picbreeder.provenance import build_provenance, write_provenance

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module


control = _load_script("run_knn_clone_control")  # build_cfg, Arm and the Table 1 seeds
DEFAULT_SEEDS: list[int] = list(control.DEFAULT_SEEDS)


@dataclass(frozen=True)
class EfeArm:
    """One setting of the selector."""

    name: str
    heteroscedastic_views: bool
    clones_barred: bool


def _arm(full: bool, barred: bool) -> EfeArm:
    name = f"{'efe_offspring' if full else 'efe_novelty_only'}_clones_{'barred' if barred else 'eligible'}"
    return EfeArm(name=name, heteroscedastic_views=bool(full), clones_barred=bool(barred))


DEFAULT_ARMS: list[EfeArm] = [_arm(True, True), _arm(False, True)]
ALL_ARMS: dict[str, EfeArm] = {a.name: a for a in DEFAULT_ARMS + [_arm(True, False), _arm(False, False)]}


def _count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def run_one(
    arm: EfeArm,
    seed: int,
    encoder: DINOv2Encoder,
    output_dir: Path,
    *,
    pop_size: int,
    num_parents: int,
    generations: int,
    render_size: int,
    kappa: float,
    resume: bool,
    single_view_noise: bool = False,
) -> dict[str, Any]:
    """Run one arm and seed, or return its stored summary when ``resume`` finds it complete."""
    run_dir = output_dir / "runs" / f"{arm.name}_seed{seed}"
    summary_path = run_dir / "run_summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    ckpt_path = run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt"
    if resume and summary_path.exists() and ckpt_path.exists() and metrics_path.exists() and _count_lines(metrics_path) >= generations:
        stored = json.loads(summary_path.read_text(encoding="utf-8"))
        same_noise = bool(stored["config"]["observer"].get("offspring_single_view_noise", False)) == single_view_noise
        same_run = control.is_same_run(stored, arm.name, generations=generations, pop_size=pop_size, num_parents=num_parents, render_size=render_size)
        if same_run and float(stored.get("kappa", -1.0)) == kappa and same_noise:
            print(f"  reusing completed run {arm.name} seed={seed}", flush=True)
            return stored
    if summary_path.exists():
        raise SystemExit(f"{run_dir} holds a finished run, which would be deleted; pass --resume with its settings to reuse it or choose another --output-dir.")
    for stale in (metrics_path, run_dir / "lineage.json", summary_path):
        if stale.exists():
            stale.unlink()

    cfg = control.build_cfg(
        control.Arm(name=arm.name, base_config=control.RFF_CONFIG, knn_k=None, clones_barred=arm.clones_barred),
        seed,
        pop_size=pop_size,
        num_parents=num_parents,
        generations=generations,
        render_size=render_size,
        exp_name=arm.name,
    )
    cfg.observer.offspring_single_view_noise = single_view_noise
    observer = OffspringEfeObserver(
        encoder.dim,
        num_features=cfg.observer.rff_dim,
        lengthscales=cfg.observer.rff_lengthscales,
        kappa=kappa,
        num_views=cfg.encoder.jitter_views,
        heteroscedastic_views=arm.heteroscedastic_views,
        bar_clones=arm.clones_barred,
        single_view_noise=cfg.observer.offspring_single_view_noise,
        seed=cfg.evolution.seed,
    )
    runner = EvolutionRunner(cfg, encoder=encoder, observer=observer, run_dir=run_dir)
    observer.bind(lambda: runner.population)

    clone_winners_per_gen: list[int] = []
    clones_in_population_per_gen: list[int] = []

    def _on_gen(gen: int, population: list[Genome], winner_idx: list[int], **_: Any) -> None:
        flags = [bool(getattr(g, ELITISM_CLONE_FLAG, False)) for g in population]
        clones_in_population_per_gen.append(int(sum(flags)))
        clone_winners_per_gen.append(int(sum(flags[i] for i in winner_idx)))

    t0 = time.perf_counter()
    runner.run(verbose=False, on_generation_end=_on_gen)
    wall = time.perf_counter() - t0

    summary: dict[str, Any] = {
        "arm": arm.name,
        "base_config": control.RFF_CONFIG,
        "knn_k": None,
        "clones_barred": bool(arm.clones_barred),
        "heteroscedastic_views": bool(arm.heteroscedastic_views),
        "kappa": float(kappa),
        "single_view_noise": single_view_noise,
        "seed": int(seed),
        "generations": int(generations),
        "pop_size": int(pop_size),
        "num_parents": int(num_parents),
        "wall_time_s": float(wall),
        "num_threads": int(torch.get_num_threads()),
        "clone_winners_total": int(sum(clone_winners_per_gen)),
        "clones_in_population_total": int(sum(clones_in_population_per_gen)),
        "clone_winners_per_gen": clone_winners_per_gen,
        "clones_removed_from_candidates_total": int(observer.num_barred),
        "efe_final": dict(observer.last_stats),
        "config": cfg.to_dict(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--arms", type=str, nargs="+", default=None, choices=sorted(ALL_ARMS))
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--kappa", type=float, default=1.0, help="Prior precision of the drift field in noise units.")
    parser.add_argument("--single-view-noise", action="store_true",
                        help="Take the noise of two single views off the displacement spectrum and the scales (stored runs: off). "
                             f"Also on if {control.RFF_CONFIG} sets observer.offspring_single_view_noise.")
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/efe_offspring_10seed")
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

    single_view_noise = bool(args.single_view_noise or load_config(REPO_ROOT / control.RFF_CONFIG).observer.offspring_single_view_noise)
    arms = list(DEFAULT_ARMS) if args.arms is None else [ALL_ARMS[a] for a in args.arms]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"arms={[a.name for a in arms]} seeds={args.seeds} gens={args.generations} pop={args.pop_size} "
        f"M={args.num_parents} kappa={args.kappa} single_view_noise={single_view_noise} threads={torch.get_num_threads()} resume={args.resume}",
        flush=True,
    )

    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=torch.device("cpu"), cpu_bf16=True)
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
                encoder,
                output_dir,
                pop_size=args.pop_size,
                num_parents=args.num_parents,
                generations=args.generations,
                render_size=args.render_size,
                kappa=float(args.kappa),
                resume=args.resume,
                single_view_noise=single_view_noise,
            )
            f = s["efe_final"]
            print(
                f"    wall={s['wall_time_s']:.1f}s pairs={f.get('efe_num_pairs', float('nan')):.0f} "
                f"slope={f.get('efe_jitter_slope', float('nan')):.3f} cov50={f.get('efe_check_coverage50', float('nan')):.3f} "
                f"cov90={f.get('efe_check_coverage90', float('nan')):.3f} clone_winners={s['clone_winners_total']}; "
                f"elapsed {time.perf_counter() - t_all:.0f}s",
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
        "kappa": float(args.kappa),
        "single_view_noise": single_view_noise,
        "num_threads": int(args.num_threads),
        "base_config": control.RFF_CONFIG,
        "runs": rows,
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_provenance(manifest_path, build_provenance({k: v for k, v in manifest.items() if k != "runs"}, repo_root=REPO_ROOT))
    print(f"done: {total} runs in {time.perf_counter() - t_all:.0f}s -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

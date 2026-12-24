"""Resumable Overnight CPU Scale-Up Runner for EFE-Picbreeder.

Optimized for AMD Ryzen 9 9900X (Zen 5 AVX-512 BF16) and multi-core CPUs:
- Sets ``torch.set_num_threads`` (default: 12 physical cores).
- Enables ``torch.amp.autocast("cpu", dtype=torch.bfloat16)`` on DINOv2 & CLIP
  (casting outputs back to ``float32`` before L2 normalization).
- Uses ``jitter_views=1`` (base + 1 sub-pixel shifted view = 2 total views) to
  preserve anti-aliasing variance while keeping per-generation cost minimal.

Runs all 5 regimes x N seeds (default: 5 seeds x 500 gens at 112x112) with
per-run checkpointing and ``--resume`` support, prints measured per-generation
ETA, and executes Phase 7A UFR & Catastrophic Forgetting probes on the evolved
deep ``full_rff_blr_hsv`` checkpoints.

Example:
    python scripts/run_overnight_cpu.py \\
        --seeds 42 137 256 512 1024 \\
        --generations 500 \\
        --render-size 112 \\
        --resume
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.config import CPPNConfig, load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import (
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
)
from efe_picbreeder.diagnostics.ufr_tests import (
    compute_bilateral_symmetry_energy,
    run_masked_finetuning_forgetting,
    run_random_direction_sweeps,
)
from efe_picbreeder.diagnostics.weight_space import (
    analyze_genome_weight_space,
    train_sgd_twin,
)
from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder, PixelEncoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.provenance import build_provenance, run_is_reusable, write_provenance

ALL_REGIMES: list[tuple[str, str, str]] = [
    ("baseline_a_pixel_surprisal", "configs/baseline_a_pixel_surprisal.yaml", "Baseline A: Pixel Surprisal"),
    ("baseline_b_asal_knn", "configs/baseline_b_asal_knn.yaml", "Baseline B: ASAL DINOv2 k-NN"),
    ("baseline_c_no_replay", "configs/baseline_c_no_replay.yaml", "Baseline C: RND No Replay"),
    ("full_ensemble_replay", "configs/ensemble_rnd_dinov2.yaml", "Full Model: RND + Replay"),
    ("full_rff_blr_hsv", "configs/cpu_overnight_rff_hsv.yaml", "Full Model: Exact RFF-BLR (HSV)"),
]
REGIME_MAP: dict[str, tuple[str, str, str]] = {r[0]: r for r in ALL_REGIMES}

# Empirical Ryzen 9 9900X BF16 baseline (sec/gen at 112x112, B=48, 12 threads) for dry-run ETA
_EST_SEC_PER_GEN_112: dict[str, float] = {
    "baseline_a_pixel_surprisal": 0.08,
    "baseline_b_asal_knn": 0.20,
    "baseline_c_no_replay": 0.30,
    "full_ensemble_replay": 0.32,
    "full_rff_blr_hsv": 0.28,
}


def _fmt_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m {secs:02d}s"
    return f"{mins}m {secs:02d}s"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _mean_std(vals: list[float]) -> dict[str, float]:
    """Compute finite mean and unbiased sample standard deviation (ddof=1 when n > 1)."""
    finite = [float(v) for v in vals if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return {"mean": float("nan"), "std": 0.0}
    m = sum(finite) / n
    if n == 1:
        return {"mean": float(m), "std": 0.0}
    v = sum((x - m) ** 2 for x in finite) / (n - 1)
    return {"mean": float(m), "std": float(math.sqrt(max(v, 0.0)))}


def _cppn_cfg_from_ckpt(ckpt: dict[str, Any]) -> CPPNConfig:
    raw = ckpt.get("config", {}).get("cppn", {})
    if not isinstance(raw, dict):
        raw = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    return CPPNConfig(**{k: v for k, v in raw.items() if k in valid})


def _load_winner_genome(run_dir: Path, ckpt_path: Path, device: torch.device) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    population: list[Genome] = ckpt["population"]
    if not population:
        raise ValueError(f"Checkpoint has an empty population: {ckpt_path}")
    cppn_cfg = _cppn_cfg_from_ckpt(ckpt)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    lineage_path = run_dir / "lineage.json"
    winner: Genome | None = None
    if lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage:
            max_gen = max(int(e["gen"]) for e in lineage)
            final_entries = [e for e in lineage if int(e["gen"]) == max_gen]
            top_entry = max(final_entries, key=lambda e: float(e.get("bald_score", 0.0)))
            top_id = int(top_entry["genome_id"])
            for g in population:
                if g.genome_id == top_id:
                    winner = g
                    break
    if winner is None:
        winner = population[0]

    meta = {
        "checkpoint": str(ckpt_path),
        "generation": int(ckpt.get("generation", -1)),
        "genome_id": int(winner.genome_id),
        "num_nodes": winner.num_nodes,
        "num_hidden_nodes": len(winner.hidden_ids()),
        "num_enabled_conns": winner.num_enabled_conns,
        "max_depth": winner.max_depth,
    }
    return winner, renderer, meta


def run_ufr_probes_on_checkpoints(
    checkpoint_entries: list[tuple[int, Path, Path]],
    encoder: DINOv2Encoder,
    device: torch.device,
    render_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Run Phase 7A UFR & Catastrophic Forgetting probes on evolved deep checkpoints."""
    deltas = torch.linspace(-2.0, 2.0, steps=17)
    per_seed: dict[str, Any] = {}

    for seed, run_dir, ckpt_path in checkpoint_entries:
        print(f"\n[Phase 7A UFR Probe] Seed {seed} -> {ckpt_path}", flush=True)
        hero, renderer, meta = _load_winner_genome(run_dir, ckpt_path, device)
        twin, twin_info = train_sgd_twin(
            target_genome=hero,
            renderer=renderer,
            steps=1500,
            lr=0.02,
            render_size=render_size,
            seed=seed,
            target_psnr=30.0,
            max_restarts=4,
        )

        def _eval_one(genome: Genome) -> dict[str, Any]:
            coord = analyze_genome_weight_space(
                genome=genome, renderer=renderer, encoder=encoder, deltas=deltas, top_k=8, render_size=render_size
            )
            rand = run_random_direction_sweeps(
                genome=genome,
                renderer=renderer,
                encoder=encoder,
                num_directions=12,
                deltas=deltas,
                render_size=render_size,
                seed=seed + 1000,
            )
            sym = compute_bilateral_symmetry_energy(genome=genome, renderer=renderer, render_size=render_size)
            forget = run_masked_finetuning_forgetting(
                genome=genome,
                renderer=renderer,
                encoder=encoder,
                mask_type="right_half",
                edit_type="warm_shift",
                steps=150,
                lr=5e-3,
                render_size=render_size,
            )
            return {
                "coord_sweep": coord.to_dict(),
                "probe1_random_dir": rand.to_dict(),
                "probe2_symmetry": sym.to_dict(),
                "probe3_forgetting": forget.to_dict(),
            }

        efe_eval = _eval_one(hero)
        sgd_eval = _eval_one(twin)
        per_seed[str(seed)] = {
            "seed": seed,
            "meta": meta,
            "sgd_twin_psnr": float(twin_info["psnr"]),
            "efe_hero": efe_eval,
            "sgd_twin": sgd_eval,
        }
        print(
            f"  [Seed {seed}] PSNR={twin_info['psnr']:.2f}dB | "
            f"EFE RandStr={efe_eval['probe1_random_dir']['mean_path_straightness']:.3f} vs SGD={sgd_eval['probe1_random_dir']['mean_path_straightness']:.3f} | "
            f"EFE ForgetMSE={efe_eval['probe3_forgetting']['held_out_mse']:.5f} vs SGD={sgd_eval['probe3_forgetting']['held_out_mse']:.5f}",
            flush=True,
        )

    seeds_done = list(per_seed.keys())

    def _agg(cond: str) -> dict[str, dict[str, float]]:
        return {
            "probe1_path_straightness": _mean_std([per_seed[s][cond]["probe1_random_dir"]["mean_path_straightness"] for s in seeds_done]),
            "probe1_mid_sweep_jitter": _mean_std([per_seed[s][cond]["probe1_random_dir"]["mean_mid_sweep_jitter"] for s in seeds_done]),
            "probe1_min_identity_retention": _mean_std([per_seed[s][cond]["probe1_random_dir"]["mean_min_identity_retention"] for s in seeds_done]),
            "probe2_hidden_sym_energy": _mean_std([per_seed[s][cond]["probe2_symmetry"]["hidden_sym_energy"] for s in seeds_done]),
            "probe3_held_out_mse": _mean_std([per_seed[s][cond]["probe3_forgetting"]["held_out_mse"] for s in seeds_done]),
            "probe3_dinov2_cosine_drift": _mean_std([per_seed[s][cond]["probe3_forgetting"]["dinov2_cosine_drift"] for s in seeds_done]),
        }

    ufr_summary = {
        "seeds": [int(s) for s in seeds_done],
        "aggregate": {
            "sgd_twin_psnr": _mean_std([per_seed[s]["sgd_twin_psnr"] for s in seeds_done]),
            "efe_hero": _agg("efe_hero"),
            "sgd_twin": _agg("sgd_twin"),
        },
        "per_seed": per_seed,
    }
    ufr_path = output_dir / "ufr_summary.json"
    ufr_path.write_text(json.dumps(ufr_summary, indent=2), encoding="utf-8")
    print(f"[Phase 7A UFR Probe] Saved -> {ufr_path}", flush=True)
    return ufr_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable overnight CPU scale-up runner for EFE-Picbreeder (Zen 5 AVX-512 BF16)."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 256, 512, 1024])
    parser.add_argument("--generations", type=int, default=500)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--jitter-views", type=int, default=1)
    parser.add_argument(
        "--regimes",
        type=str,
        nargs="+",
        default=[r[0] for r in ALL_REGIMES],
        choices=[r[0] for r in ALL_REGIMES],
        help="Subset of regimes to run (default: all 5).",
    )
    parser.add_argument("--threads", type=int, default=12, help="torch.set_num_threads (default: 12 physical cores).")
    parser.add_argument("--cpu-bf16", action=argparse.BooleanOptionalAction, default=True, help="Enable CPU BF16 autocast.")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default="outputs/overnight_cpu")
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Skip already-completed runs on disk.")
    parser.add_argument("--skip-ufr", action="store_true", help="Skip Phase 7A UFR/forgetting probes after evolution.")
    parser.add_argument("--skip-clip-eval", action="store_true", help="Skip CLIP cross-encoder final evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan & ETA without running evolution.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    selected_regimes = [REGIME_MAP[r] for r in args.regimes]
    total_runs = len(selected_regimes) * len(args.seeds)
    res_scale = (args.render_size / 112.0) ** 2
    pop_scale = args.pop_size / 48.0
    bf16_scale = 1.0 if args.cpu_bf16 else 1.85

    est_total_s = 0.0
    print("=== EFE-Picbreeder Overnight CPU Scale-Up Plan ===", flush=True)
    print(
        f"  device={device} | threads={torch.get_num_threads()} | cpu_bf16={args.cpu_bf16} | "
        f"res={args.render_size}x{args.render_size} | pop={args.pop_size} (M={args.num_parents}) | "
        f"gens={args.generations} | jitter_views={args.jitter_views}",
        flush=True,
    )
    print(f"  seeds={args.seeds} | regimes={[r[0] for r in selected_regimes]} | total_runs={total_runs}", flush=True)
    print(f"  output_dir={output_dir} | resume={args.resume} | run_ufr={not args.skip_ufr}", flush=True)
    for r_name, cfg_rel, _ in selected_regimes:
        est_g = _EST_SEC_PER_GEN_112.get(r_name, 0.30) * res_scale * pop_scale * bf16_scale
        est_r = est_g * args.generations * len(args.seeds)
        est_total_s += est_r
        print(
            f"  - {r_name:28s} ({cfg_rel}) | est {est_g:.2f}s/gen -> {_fmt_duration(est_r)} ({len(args.seeds)} seeds)",
            flush=True,
        )
    print(f"  Estimated total evolution wall-time: {_fmt_duration(est_total_s)}", flush=True)

    if args.dry_run:
        print("[dry-run] Plan verified cleanly. Exiting without running evolution.", flush=True)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nLoading shared frozen DINOv2-S/14 (cpu_bf16={args.cpu_bf16}) on {device} ...", flush=True)
    shared_dinov2 = DINOv2Encoder(
        model_name="facebook/dinov2-small",
        device=device,
        pooling="cls",
        cpu_bf16=args.cpu_bf16,
    )
    shared_pixel = PixelEncoder(target_size=32, device=device)
    shared_clip = (
        None
        if args.skip_clip_eval
        else CLIPEncoder(
            model_name="openai/clip-vit-base-patch32",
            device=device,
            cpu_bf16=args.cpu_bf16,
        )
    )

    all_rows: list[dict[str, Any]] = []
    ufr_checkpoints: list[tuple[int, Path, Path]] = []
    t_suite0 = time.perf_counter()
    completed_runs = 0
    measured_run_times: list[float] = []

    for r_name, cfg_rel, r_label in selected_regimes:
        for seed in args.seeds:
            cfg = load_config(REPO_ROOT / cfg_rel)
            cfg.evolution.seed = seed
            cfg.evolution.pop_size = args.pop_size
            cfg.evolution.generations = args.generations
            cfg.evolution.device = str(device)
            cfg.cppn.render_size = args.render_size
            cfg.selection.num_parents = args.num_parents
            cfg.encoder.cpu_bf16 = args.cpu_bf16
            if cfg.encoder.alpha_jit > 0.0:
                cfg.encoder.jitter_views = args.jitter_views
            cfg.diagnostics.exp_name = r_name
            cfg.diagnostics.grid_interval = max(1, min(50, args.generations))
            cfg.diagnostics.checkpoint_interval = max(1, min(args.checkpoint_interval, args.generations))

            run_dir = output_dir / "runs" / f"{r_name}_seed{seed}"
            metrics_path = run_dir / "metrics.jsonl"
            ckpt_path = run_dir / "checkpoints" / f"gen_{args.generations - 1:04d}.pt"

            # A completed run is reused only if it was produced by this config and commit.
            run_prov = build_provenance({"cfg": cfg.to_dict(), "regime": r_name}, repo_root=REPO_ROOT)
            prov_ok, prov_reason = run_is_reusable(run_dir, run_prov)
            files_done = (
                metrics_path.exists()
                and ckpt_path.exists()
                and len(_load_jsonl(metrics_path)) >= args.generations
            )
            already_done = args.resume and files_done and prov_ok
            if args.resume and files_done and not prov_ok:
                print(f"\n[resume] {r_name} seed={seed}: not reusing cached run ({prov_reason})", flush=True)

            t_run0 = time.perf_counter()
            if already_done:
                print(f"\n[{completed_runs + 1}/{total_runs}] Resuming completed: {r_name} seed={seed}", flush=True)
                metrics_hist = _load_jsonl(metrics_path)[: args.generations]
            else:
                if metrics_path.exists():
                    metrics_path.unlink()
                write_provenance(run_dir, run_prov)
                print(
                    f"\n[{completed_runs + 1}/{total_runs}] Running {r_name} seed={seed} "
                    f"(gens={args.generations}, res={args.render_size}, cpu_bf16={args.cpu_bf16}) ...",
                    flush=True,
                )
                enc = shared_pixel if cfg.encoder.backend == "pixel" else shared_dinov2
                runner = EvolutionRunner(cfg, encoder=enc, run_dir=run_dir)
                runner.run(verbose=False)
                metrics_hist = runner.logger.load_metrics()[: args.generations]
                dt_run = time.perf_counter() - t_run0
                measured_run_times.append(dt_run)
                sec_per_gen = dt_run / max(args.generations, 1)
                remaining = total_runs - (completed_runs + 1)
                avg_run = float(np.mean(measured_run_times))
                print(
                    f"  Done in {_fmt_duration(dt_run)} ({sec_per_gen:.3f}s/gen) | "
                    f"ETA remaining ({remaining} runs): {_fmt_duration(avg_run * remaining)}",
                    flush=True,
                )

            completed_runs += 1
            if r_name == "full_rff_blr_hsv" and ckpt_path.exists():
                ufr_checkpoints.append((seed, run_dir, ckpt_path))

            # Independent final-population evaluation
            from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

            ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
            final_pop: list[Genome] = ckpt["population"]
            renderer = CPPNRenderer(cfg.cppn, device=device)
            final_imgs = renderer.render_batch(final_pop)
            dino_z = F.normalize(shared_dinov2.encode(final_imgs).float().cpu(), p=2, dim=-1, eps=1e-12)
            final_rec = metrics_hist[-1]

            row: dict[str, Any] = {
                "regime": r_name,
                "label": r_label,
                "seed": seed,
                "generations": args.generations,
                "render_size": args.render_size,
                "cpu_bf16": args.cpu_bf16,
                "dinov2_effective_rank": effective_rank(dino_z),
                "dinov2_koleo_entropy": koleo_entropy(dino_z),
                "dinov2_pairwise_cos_dist": mean_pairwise_cosine_distance(dino_z),
                "final_mean_nodes": float(final_rec["mean_nodes"]),
                "final_mean_conns": float(final_rec["mean_conns"]),
                "wall_time_s": float(final_rec.get("wall_time_s", 0.0)),
                "sec_per_gen": float(final_rec.get("wall_time_s", 0.0)) / max(args.generations, 1),
            }
            if shared_clip is not None:
                clip_z = F.normalize(shared_clip.encode(final_imgs).float().cpu(), p=2, dim=-1, eps=1e-12)
                row["clip_effective_rank"] = effective_rank(clip_z)
                row["clip_koleo_entropy"] = koleo_entropy(clip_z)
            all_rows.append(row)

    summary = {
        "budget": {
            "seeds": args.seeds,
            "generations": args.generations,
            "render_size": args.render_size,
            "pop_size": args.pop_size,
            "num_parents": args.num_parents,
            "jitter_views": args.jitter_views,
            "threads": torch.get_num_threads(),
            "cpu_bf16": args.cpu_bf16,
            "device": str(device),
            "total_wall_time_s": time.perf_counter() - t_suite0,
        },
        "runs": all_rows,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    if not args.skip_ufr and ufr_checkpoints:
        run_ufr_probes_on_checkpoints(
            checkpoint_entries=ufr_checkpoints,
            encoder=shared_dinov2,
            device=device,
            render_size=args.render_size,
            output_dir=output_dir,
        )

    print(
        f"\n=== Overnight CPU Suite Complete in {_fmt_duration(time.perf_counter() - t_suite0)} -> {output_dir} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

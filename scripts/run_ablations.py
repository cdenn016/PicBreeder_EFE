"""Phase 4 Controlled Ablations Harness for EFE-Picbreeder.

Runs a strictly matched-budget, multi-seed comparison across 5 regimes:
1. ``baseline_a_pixel_surprisal`` — Static Pixel Surprisal (pixel reconstruction MSE)
2. ``baseline_b_asal_knn``        — ASAL-style Frozen DINOv2 k-NN Novelty (k=15)
3. ``baseline_c_no_replay``       — Anchored Heteroscedastic RND Ensemble WITHOUT Replay
4. ``full_ensemble_replay``       — Anchored Heteroscedastic RND Ensemble WITH 50/50 Replay
5. ``full_rff_blr``               — Multi-Scale RFF-BLR / Exact Online GP + Spatial Jitter

Supports ``--resume`` so completed runs (verified via ``metrics.jsonl`` and final
checkpoint ``checkpoints/gen_{G-1:04d}.pt``) are reused cleanly.

After all runs complete, performs uniform independent semantic diversity
evaluation in BOTH frozen DINOv2 (``facebook/dinov2-small``, d=384) and frozen
CLIP (``openai/clip-vit-base-patch32``, d=512) spaces on every run's final
evolved population, combines with 100-generation structural complexity and
limit-cycle revisit metrics from ``metrics.jsonl``, and generates:
- ``outputs/ablations/summary.json``
- ``outputs/ablations/summary.csv``
- ``outputs/ablations/figures/ablation_curves.png``
- ``outputs/ablations/figures/lineage_<regime>_seed42.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from efe_picbreeder.config import load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import (
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
)
from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder, PixelEncoder
from efe_picbreeder.engine import EvolutionRunner

REPO_ROOT = Path(__file__).resolve().parent.parent

REGIMES: list[tuple[str, str, str]] = [
    ("baseline_a_pixel_surprisal", "configs/baseline_a_pixel_surprisal.yaml", "Baseline A: Pixel Surprisal"),
    ("baseline_b_asal_knn", "configs/baseline_b_asal_knn.yaml", "Baseline B: ASAL DINOv2 k-NN"),
    ("baseline_c_no_replay", "configs/baseline_c_no_replay.yaml", "Baseline C: RND No Replay"),
    ("full_ensemble_replay", "configs/ensemble_rnd_dinov2.yaml", "Full Model: RND + Replay"),
    ("full_rff_blr", "configs/default_rff_dinov2.yaml", "Full Model: Exact RFF-BLR"),
]


@torch.no_grad()
def log_det_cov_volume(embeddings: torch.Tensor, eps: float = 1e-3) -> float:
    """Volume proxy ``0.5 * log det(I + Cov(Z) / eps)`` (Gaussian differential entropy proxy)."""
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0
    z = embeddings.float()
    z_c = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z_c)
    eigvals = s.pow(2) / max(n - 1, 1)
    return float(0.5 * torch.log1p(eigvals / eps).sum().item())


@torch.no_grad()
def evaluate_population_embeddings(
    embeddings: torch.Tensor,
    prefix: str,
) -> dict[str, float]:
    """Compute independent semantic diversity & coverage metrics on L2-normalized embeddings."""
    z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
    return {
        f"{prefix}_pairwise_cos_dist": mean_pairwise_cosine_distance(z),
        f"{prefix}_koleo_entropy": koleo_entropy(z),
        f"{prefix}_effective_rank": effective_rank(z),
        f"{prefix}_log_det_vol": log_det_cov_volume(z),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_lineage_montage(
    regime_label: str,
    milestone_images: list[tuple[int, torch.Tensor, dict[str, Any]]],
    traced_chain: list[tuple[int, torch.Tensor, dict[str, Any]]],
    save_path: Path,
) -> Path:
    """Save 2-row stepping-stone visual montage: milestone winners (top) & traced ancestry (bottom)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_top = len(milestone_images)
    n_bot = len(traced_chain)
    cols = max(n_top, n_bot, 1)
    rows = 2 if n_bot > 0 else 1

    fig, axes = plt.subplots(rows, cols, figsize=(1.85 * cols, 2.35 * rows), dpi=140)
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[None, :]
    elif cols == 1:
        axes = axes[:, None]

    for c in range(cols):
        ax = axes[0, c]
        ax.axis("off")
        if c < n_top:
            gen, img, meta = milestone_images[c]
            arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            ax.imshow(arr)
            ax.set_title(f"Gen {gen}\nN={meta['nodes']} E={meta['conns']}", fontsize=7.5)

    if rows == 2:
        for c in range(cols):
            ax = axes[1, c]
            ax.axis("off")
            if c < n_bot:
                gen, img, meta = traced_chain[c]
                arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                ax.imshow(arr)
                ax.set_title(f"Ancestor g{gen}\nN={meta['nodes']} E={meta['conns']}", fontsize=7.5)

    fig.suptitle(
        f"{regime_label} (seed=42) — Milestone Top Winners (top) & Traced Ancestry Chain (bottom)",
        fontsize=10,
    )
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_ablation_curves(
    per_regime_curves: dict[str, list[list[dict[str, Any]]]],
    per_regime_eval: dict[str, list[dict[str, float]]],
    save_path: Path,
) -> Path:
    """Save 4-panel Phase 4 ablation comparison dashboard (mean +/- std across seeds)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    colors = {
        "baseline_a_pixel_surprisal": "tab:gray",
        "baseline_b_asal_knn": "tab:orange",
        "baseline_c_no_replay": "tab:red",
        "full_ensemble_replay": "tab:blue",
        "full_rff_blr": "tab:green",
    }
    labels = {r[0]: r[2] for r in REGIMES}

    def _plot_mean_std(ax, key: str, title: str, ylabel: str) -> None:
        for regime, seed_runs in per_regime_curves.items():
            if not seed_runs:
                continue
            min_len = min(len(r) for r in seed_runs)
            arr = np.array([[r[t].get(key, 0.0) for t in range(min_len)] for r in seed_runs], dtype=np.float64)
            gens = np.arange(min_len)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            c = colors.get(regime, "black")
            ax.plot(gens, mean, label=labels.get(regime, regime), color=c, linewidth=1.8)
            if len(seed_runs) > 1:
                ax.fill_between(gens, mean - std, mean + std, color=c, alpha=0.16)
        ax.set_title(title)
        ax.set_xlabel("Generation")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

    # Panel 1: Independent CLIP & DINOv2 Effective Rank on Final Evolved Populations
    ax = axes[0, 0]
    reg_names = [r[0] for r in REGIMES if r[0] in per_regime_eval]
    x = np.arange(len(reg_names))
    w = 0.36
    clip_means = [np.mean([e["clip_effective_rank"] for e in per_regime_eval[r]]) for r in reg_names]
    clip_stds = [np.std([e["clip_effective_rank"] for e in per_regime_eval[r]]) for r in reg_names]
    dino_means = [np.mean([e["dinov2_effective_rank"] for e in per_regime_eval[r]]) for r in reg_names]
    dino_stds = [np.std([e["dinov2_effective_rank"] for e in per_regime_eval[r]]) for r in reg_names]
    ax.bar(x - w / 2, clip_means, w, yerr=clip_stds, capsize=3, label="CLIP Eff. Rank", color="tab:purple", alpha=0.85)
    ax.bar(x + w / 2, dino_means, w, yerr=dino_stds, capsize=3, label="DINOv2 Eff. Rank", color="tab:cyan", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[r].replace(": ", "\n") for r in reg_names], fontsize=7.5)
    ax.set_title("Independent Semantic Coverage (Final Population)")
    ax.set_ylabel("Effective Rank (higher = broader)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: CPPN Structural Complexification (Mean Nodes)
    _plot_mean_std(axes[0, 1], "mean_nodes", "CPPN Structural Growth (Mean Nodes)", "Nodes")

    # Panel 3: Limit-Cycle / Revisit Rate (lag >= 10)
    _plot_mean_std(axes[1, 0], "revisit_rate", "Limit-Cycle Revisit Rate (lag >= 10, cos > 0.95)", "Revisit Fraction")
    axes[1, 0].set_ylim(-0.05, 1.05)

    # Panel 4: Epistemic vs. Aleatoric Trajectories (Bayesian Observers)
    ax = axes[1, 1]
    for regime in ("full_rff_blr", "full_ensemble_replay", "baseline_c_no_replay"):
        seed_runs = per_regime_curves.get(regime, [])
        if not seed_runs:
            continue
        min_len = min(len(r) for r in seed_runs)
        gens = np.arange(min_len)
        epi = np.mean([[r[t].get("epistemic_mean", 0.0) for t in range(min_len)] for r in seed_runs], axis=0)
        alea = np.mean([[r[t].get("aleatoric_mean", 0.0) for t in range(min_len)] for r in seed_runs], axis=0)
        c = colors[regime]
        ax.plot(gens, epi, color=c, linewidth=1.8, label=f"{labels[regime]} (epi)")
        ax.plot(gens, alea, color=c, linewidth=1.2, linestyle="--", label=f"{labels[regime]} (alea)")
    ax.set_title("Epistemic vs. Aleatoric Uncertainty Trajectories")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Variance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

    fig.suptitle("EFE-Picbreeder Phase 4 Controlled Ablations (Mean ± Std Across Seeds)", fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _trace_ancestry_chain(
    genome_store: dict[int, tuple[int, Genome]],
    start_gid: int,
    max_steps: int = 10,
) -> list[tuple[int, Genome]]:
    chain: list[tuple[int, Genome]] = []
    cur = start_gid
    visited: set[int] = set()
    while cur in genome_store and cur not in visited:
        visited.add(cur)
        gen, g = genome_store[cur]
        chain.append((gen, g))
        parents = [p for p in g.parent_ids if p in genome_store]
        if not parents:
            break
        cur = parents[0]
    chain.reverse()
    if len(chain) <= max_steps:
        return chain
    idx = np.linspace(0, len(chain) - 1, num=max_steps, dtype=int)
    return [chain[int(i)] for i in idx]


def run_ablations(
    seeds: list[int],
    pop_size: int,
    num_parents: int,
    generations: int,
    render_size: int,
    update_steps: int,
    output_dir: Path,
    device_str: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Run all 5 regimes across ``seeds`` and produce full Phase 4 evaluation artifacts."""
    device = resolve_device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading shared frozen encoders (DINOv2-S/14 + CLIP-B/32) on device={device} ...", flush=True)
    shared_dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device=device)
    shared_clip = CLIPEncoder(model_name="openai/clip-vit-base-patch32", device=device)
    shared_pixel = PixelEncoder(target_size=32, device=device)

    all_run_summaries: list[dict[str, Any]] = []
    per_regime_curves: dict[str, list[list[dict[str, Any]]]] = {r[0]: [] for r in REGIMES}
    per_regime_eval: dict[str, list[dict[str, float]]] = {r[0]: [] for r in REGIMES}

    milestone_gens = sorted(set(np.linspace(0, max(generations - 1, 0), num=min(10, generations), dtype=int).tolist()))
    t_total0 = time.perf_counter()

    for regime_name, cfg_rel, regime_label in REGIMES:
        for seed in seeds:
            cfg = load_config(REPO_ROOT / cfg_rel)
            cfg.evolution.seed = seed
            cfg.evolution.pop_size = pop_size
            cfg.evolution.generations = generations
            cfg.evolution.device = device_str
            cfg.cppn.render_size = render_size
            cfg.selection.num_parents = num_parents
            cfg.observer.update_steps = update_steps
            cfg.diagnostics.exp_name = regime_name
            cfg.diagnostics.grid_interval = 20
            cfg.diagnostics.checkpoint_interval = generations
            cfg.diagnostics.revisit_min_gen_gap = 10
            cfg.diagnostics.revisit_cos_threshold = 0.95

            run_dir = output_dir / "runs" / f"{regime_name}_seed{seed}"
            metrics_path = run_dir / "metrics.jsonl"
            ckpt_path = run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt"
            lineage_fig_path = figures_dir / f"lineage_{regime_name}_seed{seed}.png"

            already_done = (
                resume
                and metrics_path.exists()
                and ckpt_path.exists()
                and len(_load_jsonl(metrics_path)) >= generations
            )

            if already_done:
                print(f"\n=== Resuming completed run: {regime_name} (seed={seed}) ===", flush=True)
                metrics_hist = _load_jsonl(metrics_path)[:generations]
            else:
                # Clean any partial metrics/lineage/checkpoints before fresh run
                if metrics_path.exists():
                    metrics_path.unlink()
                lineage_path = run_dir / "lineage.json"
                if lineage_path.exists():
                    lineage_path.unlink()
                ckpt_dir = run_dir / "checkpoints"
                if ckpt_dir.exists():
                    for old_ckpt in ckpt_dir.glob("gen_*.pt"):
                        old_ckpt.unlink()
                print(
                    f"\n=== Running {regime_name} (seed={seed}, gens={generations}, pop={pop_size}, M={num_parents}) ===",
                    flush=True,
                )
                enc = shared_pixel if cfg.encoder.backend == "pixel" else shared_dinov2
                runner = EvolutionRunner(cfg, encoder=enc, run_dir=run_dir)

                genome_store: dict[int, tuple[int, Genome]] = {}
                milestone_snaps: list[tuple[int, torch.Tensor, dict[str, Any]]] = []
                final_best_gid: list[int] = [-1]

                def _on_gen(
                    gen: int,
                    population: list[Genome],
                    winner_idx: list[int],
                    scores: Any,
                    images: torch.Tensor,
                    record: dict[str, Any],
                ) -> None:
                    if seed == seeds[0]:
                        bald_cpu = scores.score.detach().float().cpu()
                        sorted_winners = sorted(winner_idx, key=lambda idx: float(bald_cpu[idx].item()), reverse=True)
                        for idx in winner_idx:
                            g_obj = population[idx]
                            genome_store[g_obj.genome_id] = (gen, g_obj.clone())
                        best_i = sorted_winners[0]
                        final_best_gid[0] = population[best_i].genome_id
                        if gen in milestone_gens:
                            g_best = population[best_i]
                            milestone_snaps.append(
                                (
                                    gen,
                                    images[best_i].detach().cpu(),
                                    {
                                        "nodes": len(g_best.nodes),
                                        "conns": len(g_best.enabled_connections()),
                                        "bald": float(bald_cpu[best_i].item()),
                                    },
                                )
                            )

                runner.run(verbose=True, on_generation_end=_on_gen)
                metrics_hist = runner.logger.load_metrics()[:generations]

                if seed == seeds[0]:
                    chain_genomes = _trace_ancestry_chain(genome_store, final_best_gid[0], max_steps=10)
                    renderer = CPPNRenderer(cfg.cppn, device=device)
                    traced_snaps: list[tuple[int, torch.Tensor, dict[str, Any]]] = []
                    if chain_genomes:
                        chain_imgs = renderer.render_batch([g for _, g in chain_genomes]).cpu()
                        for (g_gen, g_obj), img in zip(chain_genomes, chain_imgs):
                            traced_snaps.append(
                                (
                                    g_gen,
                                    img,
                                    {
                                        "nodes": len(g_obj.nodes),
                                        "conns": len(g_obj.enabled_connections()),
                                    },
                                )
                            )
                    save_lineage_montage(
                        regime_label=regime_label,
                        milestone_images=milestone_snaps,
                        traced_chain=traced_snaps,
                        save_path=lineage_fig_path,
                    )

            per_regime_curves[regime_name].append(metrics_hist)

            # Uniform independent semantic evaluation on final evolved population (48 phenotypes)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            final_pop: list[Genome] = ckpt["population"]
            renderer = CPPNRenderer(cfg.cppn, device=device)
            final_imgs = renderer.render_batch(final_pop)

            dino_z = shared_dinov2.encode(final_imgs).cpu()
            clip_z = shared_clip.encode(final_imgs).cpu()

            eval_metrics: dict[str, float] = {}
            eval_metrics.update(evaluate_population_embeddings(dino_z, prefix="dinov2"))
            eval_metrics.update(evaluate_population_embeddings(clip_z, prefix="clip"))

            # Archive-level coverage & revisit across all 100 generations from metrics.jsonl
            final_rec = metrics_hist[-1]
            eval_metrics["archive_effective_rank"] = float(final_rec.get("effective_rank", 1.0))
            eval_metrics["archive_koleo_entropy"] = float(final_rec.get("koleo_entropy", 0.0))
            eval_metrics["archive_pairwise_cos_dist"] = float(final_rec.get("pairwise_cos_dist", 0.0))
            eval_metrics["final_mean_nodes"] = float(final_rec["mean_nodes"])
            eval_metrics["final_max_nodes"] = float(final_rec["max_nodes"])
            eval_metrics["final_mean_conns"] = float(final_rec["mean_conns"])
            eval_metrics["final_max_conns"] = float(final_rec["max_conns"])
            eval_metrics["final_active_species"] = float(final_rec["active_species"])
            eval_metrics["mean_revisit_rate_lag10"] = float(
                np.mean([m["revisit_rate"] for m in metrics_hist[10:]]) if len(metrics_hist) > 10 else 0.0
            )
            eval_metrics["max_revisit_rate_lag10"] = float(
                np.max([m["revisit_rate"] for m in metrics_hist[10:]]) if len(metrics_hist) > 10 else 0.0
            )
            eval_metrics["wall_time_s"] = float(final_rec.get("wall_time_s", 0.0))

            per_regime_eval[regime_name].append(eval_metrics)
            all_run_summaries.append(
                {
                    "regime": regime_name,
                    "label": regime_label,
                    "seed": seed,
                    "run_dir": str(run_dir),
                    **eval_metrics,
                }
            )

            print(
                f"  [{regime_name} seed={seed}] "
                f"CLIP erank={eval_metrics['clip_effective_rank']:.2f} cos={eval_metrics['clip_pairwise_cos_dist']:.3f} | "
                f"DINOv2 erank={eval_metrics['dinov2_effective_rank']:.2f} cos={eval_metrics['dinov2_pairwise_cos_dist']:.3f} | "
                f"revisit10={eval_metrics['mean_revisit_rate_lag10']:.3f} | "
                f"nodes={eval_metrics['final_mean_nodes']:.1f} (max={eval_metrics['final_max_nodes']:.0f}) "
                f"conns={eval_metrics['final_mean_conns']:.1f}",
                flush=True,
            )

    # Aggregate mean +/- std across seeds per regime
    aggregated: dict[str, dict[str, Any]] = {}
    metric_keys = [k for k in per_regime_eval[REGIMES[0][0]][0].keys()]
    for regime_name, _, regime_label in REGIMES:
        runs = per_regime_eval[regime_name]
        agg: dict[str, Any] = {"label": regime_label, "num_seeds": len(runs)}
        for k in metric_keys:
            vals = [r[k] for r in runs]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        aggregated[regime_name] = agg

    summary = {
        "budget": {
            "seeds": seeds,
            "pop_size": pop_size,
            "num_parents": num_parents,
            "generations": generations,
            "render_size": render_size,
            "update_steps": update_steps,
            "device": str(device),
            "total_eval_wall_time_s": time.perf_counter() - t_total0,
        },
        "aggregated": aggregated,
        "runs": all_run_summaries,
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = output_dir / "summary.csv"
    fieldnames = ["regime", "label", "seed"] + metric_keys
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_run_summaries:
            writer.writerow({k: row[k] for k in fieldnames})

    save_ablation_curves(
        per_regime_curves=per_regime_curves,
        per_regime_eval=per_regime_eval,
        save_path=figures_dir / "ablation_curves.png",
    )

    print(f"\n=== Phase 4 Ablations Complete! Artifacts saved to: {output_dir} ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 controlled ablations for EFE-Picbreeder.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137])
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--update-steps", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="outputs/ablations")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs on disk.")
    args = parser.parse_args()

    run_ablations(
        seeds=args.seeds,
        pop_size=args.pop_size,
        num_parents=args.num_parents,
        generations=args.generations,
        render_size=args.render_size,
        update_steps=args.update_steps,
        output_dir=REPO_ROOT / args.output_dir,
        device_str=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

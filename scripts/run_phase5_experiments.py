"""Phase 5 Multi-Backbone Lens & Jitter-Sweep Experiment Harness for EFE-Picbreeder.

Compares 4 controlled Exact RFF-BLR regimes under a strictly matched evolutionary
budget (``seed=42``, ``pop_size=48``, ``M=12``, ``generations=100``, ``112x112``):
1. ``rff_dinov2_jit0``  — Homoscedastic ablation (``alpha_jit = 0.0``) isolating jitter penalty
2. ``rff_dinov2_jit2``  — Default DINOv2 + RGB + spatial jitter (``alpha_jit = 2.0``)
3. ``rff_dinov2_hsv``   — HSV CPPN output mode + DINOv2 + spatial jitter (``alpha_jit = 2.0``)
4. ``rff_dinov2_clip``  — Multi-Backbone DINOv2+CLIP lens in ``S^{895}`` + spatial jitter (``alpha_jit = 2.0``)

Evaluates all 4 regimes uniformly in both frozen DINOv2 (``facebook/dinov2-small``, d=384)
and frozen CLIP (``openai/clip-vit-base-patch32``, d=512) spaces, computes archive KoLeo
(both native observer space and uniform DINOv2 space), CPPN structural complexity, and
lag-10 revisit rate, and generates:
- ``outputs/paper1/phase5/summary.json``
- ``outputs/paper1/phase5/summary.csv``
- ``outputs/paper1/phase5/figures/phase5_comparison.png``
- ``outputs/paper1/phase5/figures/lineage_<regime>_seed42.png``

``--seeds`` or ``--seed-preset`` (for example ``dev5_plus_fresh5``) runs the same single-seed
experiment once per seed into ``<output-dir>/seed<seed>/`` and pools the seeds in
``<output-dir>/summary_multiseed.json`` (per-regime mean and sample SD, and every regime against
``rff_dinov2_jit2`` with the exact sign-flip test and a paired t interval). Without either flag the
registered single-seed run is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import (
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
)
from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder, MultiBackboneEncoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.provenance import build_provenance, run_is_reusable, write_provenance
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds
from efe_picbreeder.stats import paired_comparison, sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent

# (regime_name, config_rel_path, alpha_jit_override, display_label)
REGIMES: list[tuple[str, str, float | None, str]] = [
    ("rff_dinov2_jit0", "configs/default_rff_dinov2.yaml", 0.0, "DINOv2 (α_jit=0.0, No Jitter)"),
    ("rff_dinov2_jit2", "configs/default_rff_dinov2.yaml", 2.0, "DINOv2 (α_jit=2.0, Default RGB)"),
    ("rff_dinov2_hsv", "configs/rff_dinov2_hsv.yaml", 2.0, "DINOv2 + HSV (α_jit=2.0)"),
    ("rff_dinov2_clip", "configs/rff_dinov2_clip.yaml", 2.0, "DINOv2 + CLIP S^895 (α_jit=2.0)"),
]


@torch.no_grad()
def log_det_cov_volume(embeddings: torch.Tensor, eps: float = 1e-3) -> float:
    """Volume proxy ``0.5 * log det(I + Cov(Z) / eps)``."""
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0
    z = embeddings.float()
    z_c = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z_c)
    eigvals = s.pow(2) / max(n - 1, 1)
    return float(0.5 * torch.log1p(eigvals / eps).sum().item())


@torch.no_grad()
def evaluate_population_embeddings(embeddings: torch.Tensor, prefix: str) -> dict[str, float]:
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


def save_lineage_montage(
    regime_label: str,
    seed: int,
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
        f"{regime_label} (seed={seed}) — Milestone Top Winners (top) & Traced Ancestry Chain (bottom)",
        fontsize=10,
    )
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_phase5_comparison(
    per_regime_curves: dict[str, list[dict[str, Any]]],
    per_regime_eval: dict[str, dict[str, float]],
    save_path: Path,
) -> Path:
    """Save 4-panel Phase 5 comparison dashboard."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)

    colors = {
        "rff_dinov2_jit0": "tab:red",
        "rff_dinov2_jit2": "tab:green",
        "rff_dinov2_hsv": "tab:blue",
        "rff_dinov2_clip": "tab:purple",
    }
    short_labels = {
        "rff_dinov2_jit0": "DINOv2\n(α_jit=0.0)",
        "rff_dinov2_jit2": "DINOv2 RGB\n(α_jit=2.0)",
        "rff_dinov2_hsv": "DINOv2 HSV\n(α_jit=2.0)",
        "rff_dinov2_clip": "DINOv2+CLIP\n(α_jit=2.0)",
    }
    legend_labels = {r[0]: r[3] for r in REGIMES}
    reg_names = [r[0] for r in REGIMES if r[0] in per_regime_eval]

    # Panel 1: Independent DINOv2 & CLIP Effective Rank (Final Population)
    ax = axes[0, 0]
    x = np.arange(len(reg_names))
    w = 0.36
    dino_vals = [per_regime_eval[r]["dinov2_effective_rank"] for r in reg_names]
    clip_vals = [per_regime_eval[r]["clip_effective_rank"] for r in reg_names]
    b1 = ax.bar(x - w / 2, dino_vals, w, label="DINOv2 Eff. Rank", color="tab:cyan", alpha=0.88)
    b2 = ax.bar(x + w / 2, clip_vals, w, label="CLIP Eff. Rank", color="tab:purple", alpha=0.88)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[r] for r in reg_names], fontsize=8)
    ax.set_title("Independent Semantic Coverage (Final Population)")
    ax.set_ylabel("Effective Rank (higher = broader)")
    ax.set_ylim(0, max(dino_vals + clip_vals) * 1.18)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 2: Archive Spacing (KoLeo Entropy — Higher / Less Negative = Better Spacing)
    ax = axes[0, 1]
    native_koleo = [per_regime_eval[r]["archive_koleo_entropy"] for r in reg_names]
    dino_koleo = [per_regime_eval[r]["archive_dinov2_koleo_entropy"] for r in reg_names]
    b1 = ax.bar(x - w / 2, native_koleo, w, label="Archive KoLeo (Native Space)", color="tab:green", alpha=0.85)
    b2 = ax.bar(x + w / 2, dino_koleo, w, label="Archive KoLeo (Uniform DINOv2)", color="tab:orange", alpha=0.85)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h - 0.03 if h < 0 else h + 0.02,
            f"{h:.2f}",
            ha="center",
            va="top" if h < 0 else "bottom",
            fontsize=7.5,
        )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels[r] for r in reg_names], fontsize=8)
    ax.set_title("Archive Local Spacing (KoLeo Entropy, Higher = Less Clumping)")
    ax.set_ylabel("KoLeo Entropy")
    ymin = min(native_koleo + dino_koleo)
    ax.set_ylim(ymin * 1.25 - 0.1, 0.15)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: CPPN Structural Growth (Mean Nodes)
    ax = axes[1, 0]
    for r in reg_names:
        hist = per_regime_curves[r]
        gens = np.arange(len(hist))
        nodes = [m["mean_nodes"] for m in hist]
        ax.plot(gens, nodes, label=legend_labels[r], color=colors[r], linewidth=2.0)
    ax.set_title("CPPN Structural Complexification (Mean Nodes)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean Nodes")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 4: Epistemic vs. Aleatoric Variance Trajectories
    ax = axes[1, 1]
    for r in reg_names:
        hist = per_regime_curves[r]
        gens = np.arange(len(hist))
        epi = [m.get("epistemic_mean", 0.0) for m in hist]
        alea = [m.get("aleatoric_mean", 0.0) for m in hist]
        ax.plot(gens, epi, color=colors[r], linewidth=1.9, label=f"{short_labels[r].replace(chr(10), ' ')} (epi)")
        ax.plot(gens, alea, color=colors[r], linewidth=1.2, linestyle="--", label=f"{short_labels[r].replace(chr(10), ' ')} (alea)")
    ax.set_title("Epistemic vs. Aleatoric Variance Trajectories")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Variance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, ncol=2)

    fig.suptitle("EFE-Picbreeder Phase 5: Multi-Backbone Lens, HSV Color & Jitter-Penalty Sweep (seed=42)", fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def run_phase5(
    seed: int,
    pop_size: int,
    num_parents: int,
    generations: int,
    render_size: int,
    output_dir: Path,
    device_str: str = "auto",
    resume: bool = False,
) -> dict[str, Any]:
    """Run all 4 Phase 5 regimes and save metrics, summary tables, and figures."""
    device = resolve_device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading shared frozen encoders (DINOv2-S/14 + CLIP-B/32) on device={device} ...", flush=True)
    shared_dinov2 = DINOv2Encoder(model_name="facebook/dinov2-small", device=device)
    shared_clip = CLIPEncoder(model_name="openai/clip-vit-base-patch32", device=device)
    shared_multi = MultiBackboneEncoder(
        dinov2_encoder=shared_dinov2,
        clip_encoder=shared_clip,
        device=device,
    )

    per_regime_curves: dict[str, list[dict[str, Any]]] = {}
    per_regime_eval: dict[str, dict[str, float]] = {}
    all_rows: list[dict[str, Any]] = []

    milestone_gens = sorted(set(np.linspace(0, max(generations - 1, 0), num=min(10, generations), dtype=int).tolist()))
    t_total0 = time.perf_counter()

    for regime_name, cfg_rel, alpha_override, regime_label in REGIMES:
        cfg = load_config(REPO_ROOT / cfg_rel)
        cfg.evolution.seed = seed
        cfg.evolution.pop_size = pop_size
        cfg.evolution.generations = generations
        cfg.evolution.device = device_str
        cfg.cppn.render_size = render_size
        cfg.selection.num_parents = num_parents
        if alpha_override is not None:
            cfg.encoder.alpha_jit = alpha_override
        cfg.diagnostics.exp_name = regime_name
        cfg.diagnostics.grid_interval = 20
        cfg.diagnostics.checkpoint_interval = generations
        cfg.diagnostics.revisit_min_gen_gap = 10
        cfg.diagnostics.revisit_cos_threshold = 0.95

        run_dir = output_dir / "runs" / f"{regime_name}_seed{seed}"
        metrics_path = run_dir / "metrics.jsonl"
        ckpt_path = run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt"
        lineage_fig_path = figures_dir / f"lineage_{regime_name}_seed{seed}.png"

        # A completed run is reused only if it was produced by this config and commit.
        run_prov = build_provenance({"cfg": cfg.to_dict(), "regime": regime_name}, repo_root=REPO_ROOT)
        prov_ok, prov_reason = run_is_reusable(run_dir, run_prov)
        files_done = (
            metrics_path.exists()
            and ckpt_path.exists()
            and lineage_fig_path.exists()
            and len(_load_jsonl(metrics_path)) >= generations
        )
        already_done = resume and files_done and prov_ok
        if resume and files_done and not prov_ok:
            print(f"\n[resume] {regime_name} seed={seed}: not reusing cached run ({prov_reason})", flush=True)

        if already_done:
            print(f"\n=== Resuming completed run: {regime_name} (seed={seed}) ===", flush=True)
            metrics_hist = _load_jsonl(metrics_path)[:generations]
        else:
            if metrics_path.exists():
                metrics_path.unlink()
            write_provenance(run_dir, run_prov)
            print(
                f"\n=== Running {regime_name} (seed={seed}, backend={cfg.encoder.backend}, "
                f"color={cfg.cppn.color_mode}, alpha_jit={cfg.encoder.alpha_jit}) ===",
                flush=True,
            )
            enc = shared_multi if cfg.encoder.backend == "dinov2_clip" else shared_dinov2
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
                seed=seed,
                milestone_images=milestone_snaps,
                traced_chain=traced_snaps,
                save_path=lineage_fig_path,
            )

        per_regime_curves[regime_name] = metrics_hist

        # Uniform independent semantic evaluation on final population (48 phenotypes)
        from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

        ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
        final_pop: list[Genome] = ckpt["population"]
        renderer = CPPNRenderer(cfg.cppn, device=device)
        final_imgs = renderer.render_batch(final_pop)

        dino_z = shared_dinov2.encode(final_imgs).cpu()
        clip_z = shared_clip.encode(final_imgs).cpu()

        eval_metrics: dict[str, float] = {}
        eval_metrics.update(evaluate_population_embeddings(dino_z, prefix="dinov2"))
        eval_metrics.update(evaluate_population_embeddings(clip_z, prefix="clip"))

        # Measure empirical spatial jitter on final population (diagnostic for aliasing!)
        dino_jit_batch = shared_dinov2.encode_with_jitter(final_imgs, num_views=2, max_shift_px=1.0)
        clip_jit_batch = shared_clip.encode_with_jitter(final_imgs, num_views=2, max_shift_px=1.0)
        eval_metrics["final_pop_dinov2_jitter_mean"] = (
            float(dino_jit_batch.jitter_var.mean().item()) if dino_jit_batch.jitter_var is not None else 0.0
        )
        eval_metrics["final_pop_clip_jitter_mean"] = (
            float(clip_jit_batch.jitter_var.mean().item()) if clip_jit_batch.jitter_var is not None else 0.0
        )

        # Archive coverage: native observer space + uniform DINOv2 space
        final_rec = metrics_hist[-1]
        eval_metrics["archive_effective_rank"] = float(final_rec.get("effective_rank", 1.0))
        eval_metrics["archive_koleo_entropy"] = float(final_rec.get("koleo_entropy", 0.0))
        eval_metrics["archive_pairwise_cos_dist"] = float(final_rec.get("pairwise_cos_dist", 0.0))

        arch_emb: torch.Tensor = ckpt["archive_embeddings"].float()
        if arch_emb.shape[-1] == 896:
            arch_dino = F.normalize(arch_emb[:, :384], p=2, dim=-1, eps=1e-12)
            arch_clip = F.normalize(arch_emb[:, 384:], p=2, dim=-1, eps=1e-12)
            eval_metrics["archive_dinov2_effective_rank"] = effective_rank(arch_dino)
            eval_metrics["archive_dinov2_koleo_entropy"] = koleo_entropy(arch_dino)
            eval_metrics["archive_clip_effective_rank"] = effective_rank(arch_clip)
            eval_metrics["archive_clip_koleo_entropy"] = koleo_entropy(arch_clip)
        else:
            arch_dino = F.normalize(arch_emb, p=2, dim=-1, eps=1e-12)
            eval_metrics["archive_dinov2_effective_rank"] = effective_rank(arch_dino)
            eval_metrics["archive_dinov2_koleo_entropy"] = koleo_entropy(arch_dino)
            eval_metrics["archive_clip_effective_rank"] = None
            eval_metrics["archive_clip_koleo_entropy"] = None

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

        per_regime_eval[regime_name] = eval_metrics
        all_rows.append(
            {
                "regime": regime_name,
                "label": regime_label,
                "seed": seed,
                "run_dir": str(run_dir),
                **eval_metrics,
            }
        )

        print(
            f"  [{regime_name}] "
            f"DINOv2 erank={eval_metrics['dinov2_effective_rank']:.2f} | "
            f"CLIP erank={eval_metrics['clip_effective_rank']:.2f} | "
            f"Arch KoLeo(native)={eval_metrics['archive_koleo_entropy']:.3f} "
            f"(DINOv2)={eval_metrics['archive_dinov2_koleo_entropy']:.3f} | "
            f"jitter(DINO)={eval_metrics['final_pop_dinov2_jitter_mean']:.4f} | "
            f"nodes={eval_metrics['final_mean_nodes']:.1f} conns={eval_metrics['final_mean_conns']:.1f} | "
            f"revisit10={eval_metrics['mean_revisit_rate_lag10']:.4f}",
            flush=True,
        )

    summary = {
        "budget": {
            "seed": seed,
            "pop_size": pop_size,
            "num_parents": num_parents,
            "generations": generations,
            "render_size": render_size,
            "device": str(device),
            "total_wall_time_s": time.perf_counter() - t_total0,
        },
        "runs": all_rows,
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    metric_keys = list(per_regime_eval[REGIMES[0][0]].keys())
    fieldnames = ["regime", "label", "seed"] + metric_keys
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row[k] for k in fieldnames})

    save_phase5_comparison(
        per_regime_curves=per_regime_curves,
        per_regime_eval=per_regime_eval,
        save_path=figures_dir / "phase5_comparison.png",
    )

    print(f"\n=== Phase 5 Experiments Complete! Artifacts saved to: {output_dir} ===", flush=True)
    return summary


PHASE5_REFERENCE_REGIME = "rff_dinov2_jit2"
PHASE5_LOWER_IS_BETTER: frozenset[str] = frozenset(
    {"mean_revisit_rate_lag10", "max_revisit_rate_lag10", "final_pop_dinov2_jitter_mean", "final_pop_clip_jitter_mean", "wall_time_s"}
)


def aggregate_phase5_seeds(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    r"""Pool single-seed Phase 5 summaries: per-regime mean and sample SD, and paired comparisons.

    Every regime is compared with ``PHASE5_REFERENCE_REGIME`` (DINOv2, RGB, $\alpha_{\text{jit}}=2$) on
    the seeds where both have a finite value, with the exact sign-flip test and the paired t interval
    of :func:`efe_picbreeder.stats.paired_comparison` (``diff = regime - reference``). Metrics that are
    ``None`` or non-finite for a seed (for example the CLIP archive metrics of single-backbone regimes)
    drop that seed from that metric only, and the dropped seeds are listed.
    """
    per: dict[str, dict[str, dict[int, float]]] = {}
    for s in summaries:
        for row in s["runs"]:
            reg = str(row["regime"])
            for k, v in row.items():
                if k in ("regime", "label", "seed", "run_dir") or isinstance(v, (str, bool)) or v is None:
                    continue
                fv = float(v)
                if math.isfinite(fv):
                    per.setdefault(reg, {}).setdefault(k, {})[int(row["seed"])] = fv
    seeds = sorted({int(s["budget"]["seed"]) for s in summaries})
    regimes_out: dict[str, Any] = {}
    for reg, metrics in per.items():
        regimes_out[reg] = {
            k: {"n": len(v), "mean": float(np.mean(list(v.values()))),
                "sd": sample_sd(list(v.values())), "per_seed": {str(s): v[s] for s in sorted(v)}}
            for k, v in metrics.items()
        }
    comparisons: dict[str, Any] = {}
    ref = per.get(PHASE5_REFERENCE_REGIME, {})
    for reg, metrics in per.items():
        if reg == PHASE5_REFERENCE_REGIME:
            continue
        comp: dict[str, Any] = {}
        for k, vals in metrics.items():
            common = [s for s in seeds if s in vals and s in ref.get(k, {})]
            if len(common) < 2:
                continue
            c = paired_comparison([vals[s] for s in common], [ref[k][s] for s in common],
                                  higher_is_better=k not in PHASE5_LOWER_IS_BETTER)
            c["seeds_used"] = common
            c["seeds_dropped"] = [s for s in seeds if s not in common]
            comp[k] = c
        comparisons[f"{reg}_vs_{PHASE5_REFERENCE_REGIME}"] = comp
    return {"seeds": seeds, "reference_regime": PHASE5_REFERENCE_REGIME, "regimes": regimes_out, "paired_comparisons": comparisons}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 Multi-Backbone Lens & Jitter-Sweep experiments.")
    parser.add_argument("--seed", type=int, default=42, help="Single seed (the registered run).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Several seeds: each runs into <output-dir>/seed<seed>/, pooled in summary_multiseed.json.")
    add_seed_preset_argument(parser)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/phase5")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs on disk.")
    args = parser.parse_args(argv)

    common = dict(
        pop_size=args.pop_size,
        num_parents=args.num_parents,
        generations=args.generations,
        render_size=args.render_size,
        device_str=args.device,
        resume=args.resume,
    )
    out_root = REPO_ROOT / args.output_dir
    if args.seeds is None and not args.seed_preset:
        run_phase5(seed=args.seed, output_dir=out_root, **common)
        return

    seeds = resolve_seeds(args.seeds, args.seed_preset, [args.seed])
    summaries = [run_phase5(seed=int(s), output_dir=out_root / f"seed{int(s)}", **common) for s in seeds]
    pooled = aggregate_phase5_seeds(summaries)
    pooled["seed_preset"] = args.seed_preset
    pooled["per_seed_dirs"] = [f"seed{int(s)}" for s in seeds]
    with (out_root / "summary_multiseed.json").open("w", encoding="utf-8") as f:
        json.dump(pooled, f, indent=2, allow_nan=True)
    print(f"\n=== Phase 5 multi-seed summary ({len(seeds)} seeds): {out_root / 'summary_multiseed.json'} ===", flush=True)


if __name__ == "__main__":
    main()

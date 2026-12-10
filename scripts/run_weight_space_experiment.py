"""Phase 6 Weight-Space Disentanglement Experiment for EFE-Picbreeder.

Probes evolved final-generation winner genomes from:
  1. EFE Hero Run (HSV, Gen 199) + its exact-topology SGD-Reconstructed Twin
  2. EFE Ablation (RGB, Gen 99) + its exact-topology SGD-Reconstructed Twin
  3. Baseline B: ASAL k-NN (RGB, Gen 99)
  4. Baseline A: Pixel Surprisal (RGB, Gen 99)
  5. Randomly-initialized matched-topology CPPN (HSV, matched to Hero)

Twin parity (stage 2 rule shared with Paper 2, thresholds in
``efe_picbreeder.diagnostics.twin_parity``): each SGD twin is the single required twin (K = 1) of its
evolved genome. A twin with R^2 < 0.99 or PSNR < 38 dB on the evolved image (both from the same
reconstruction) is kept in ``summary.json`` with ``excluded_from_comparison: true`` and is left out
of ``weight_space_metrics.png``, so no EFE-versus-twin weight-sweep comparison rests on it. The
filmstrip is still drawn and its title carries the parity verdict. ``summary.json`` reports the
excluded count and every twin's R^2 and PSNR under ``twin_parity``. The twins are still trained
toward the historical 30 dB restart target; parity is judged afterwards.

Fit gap (stage 2 addendum of 2026-12-10, ``efe_picbreeder.diagnostics.wide_control.fit_gap_block``):
``summary.json`` carries a ``fit_gap`` block with, per evolved genome (``efe_hero_hsv``,
``efe_ablation_rgb``), the best R^2 and PSNR its exact-topology sparse twin reached under the fixed
schedule, the parity flag, and the count of genomes with the twin at parity. Training is unchanged.

Produces publication-grade artifacts in ``outputs/weight_space/``:
  - ``efe_vs_sgd_weight_sweep.png``
  - ``hero_weight_articulation.gif``
  - ``weight_space_metrics.png``
  - ``summary.json``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efe_picbreeder.config import CPPNConfig, resolve_device
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.weight_space import (
    GenomeWeightSpaceReport,
    analyze_genome_weight_space,
    create_matched_random_genome,
    sweep_single_weight,
    train_sgd_twin,
)
from efe_picbreeder.diagnostics.twin_parity import genome_parity_record, parity_criterion, summarize_parity
from efe_picbreeder.diagnostics.wide_control import fit_gap_block
from efe_picbreeder.encoder.dinov2 import DINOv2Encoder


def _cppn_cfg_from_ckpt(ckpt: dict[str, Any]) -> CPPNConfig:
    raw = ckpt.get("config", {}).get("cppn", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    return CPPNConfig(**{k: v for k, v in raw.items() if k in valid})


def load_winner_from_run(
    run_dir: Path,
    ckpt_name: str,
    device: torch.device,
) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Load the highest-scoring final-generation winner genome and its renderer."""
    ckpt_path = run_dir / "checkpoints" / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    population: list[Genome] = ckpt.get("population", [])
    if not population:
        raise ValueError(f"Checkpoint has an empty population: {ckpt_path}")
    cppn_cfg = _cppn_cfg_from_ckpt(ckpt)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    lineage_path = run_dir / "lineage.json"
    winner: Genome | None = None
    winner_score = float("nan")
    if lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage:
            max_gen = max(int(e["gen"]) for e in lineage)
            final_entries = [e for e in lineage if int(e["gen"]) == max_gen]
            top_entry = max(final_entries, key=lambda e: float(e.get("bald_score", 0.0)))
            top_id = int(top_entry["genome_id"])
            winner_score = float(top_entry.get("bald_score", 0.0))
            for g in population:
                if g.genome_id == top_id:
                    winner = g
                    break

    if winner is None:
        winner = population[0]

    meta = {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "generation": int(ckpt.get("generation", -1)),
        "genome_id": int(winner.genome_id),
        "bald_score": winner_score,
        "color_mode": cppn_cfg.color_mode,
        "render_size": cppn_cfg.render_size,
        "num_nodes": winner.num_nodes,
        "num_enabled_conns": winner.num_enabled_conns,
        "max_depth": winner.max_depth,
    }
    return winner, renderer, meta


def tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` float tensor in ``[0, 1]`` to ``(H, W, 3)`` uint8 numpy array."""
    arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def save_efe_vs_sgd_filmstrip(
    efe_genome: Genome,
    efe_report: GenomeWeightSpaceReport,
    sgd_genome: Genome,
    sgd_report: GenomeWeightSpaceReport,
    renderer: CPPNRenderer,
    sgd_psnr: float,
    save_path: Path,
    num_weights: int = 4,
    frame_size: int = 160,
    sgd_parity_note: str = "",
) -> None:
    """Create side-by-side filmstrips sweeping top-4 weights of EFE Hero vs. SGD Twin."""
    deltas = torch.linspace(-2.0, 2.0, steps=7)
    n_cols_half = len(deltas)
    n_rows = min(num_weights, len(efe_report.per_weight), len(sgd_report.per_weight))

    efe_strips: list[torch.Tensor] = []
    sgd_strips: list[torch.Tensor] = []
    for r in range(n_rows):
        efe_w = efe_report.per_weight[r]
        sgd_w = sgd_report.per_weight[r]
        efe_strips.append(
            sweep_single_weight(efe_genome, efe_w.conn_idx, deltas, renderer, render_size=frame_size)
        )
        sgd_strips.append(
            sweep_single_weight(sgd_genome, sgd_w.conn_idx, deltas, renderer, render_size=frame_size)
        )

    fig = plt.figure(figsize=(21.0, 2.75 * n_rows + 1.4), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    gs = fig.add_gridspec(
        n_rows,
        n_cols_half * 2 + 1,
        width_ratios=[1.0] * n_cols_half + [0.95] + [1.0] * n_cols_half,
        wspace=0.05,
        hspace=0.22,
        left=0.068,
        right=0.988,
        top=0.86,
        bottom=0.05,
    )

    fig.suptitle(
        f"Single-Weight Sweep Disentanglement: Automated EFE-Picbreeder Hero vs. Exact-Topology SGD Twin (PSNR = {sgd_psnr:.2f} dB{sgd_parity_note})",
        fontsize=14,
        fontweight="bold",
        color="white",
        y=0.965,
    )
    fig.text(
        0.285,
        0.905,
        f"EFE-RFF-BLR Hero (Gen 199, HSV) — Straightness={efe_report.mean_path_straightness:.3f}, "
        f"Axis Rank={efe_report.axis_effective_rank:.2f}/{efe_report.top_k}, Jitter={efe_report.mean_mid_sweep_jitter:.4f}",
        ha="center",
        fontsize=10.5,
        fontweight="bold",
        color="#56d364",
    )
    fig.text(
        0.765,
        0.905,
        f"SGD-Reconstructed Twin (Same DAG) — Straightness={sgd_report.mean_path_straightness:.3f}, "
        f"Axis Rank={sgd_report.axis_effective_rank:.2f}/{sgd_report.top_k}, Jitter={sgd_report.mean_mid_sweep_jitter:.4f}",
        ha="center",
        fontsize=10.5,
        fontweight="bold",
        color="#f78166",
    )

    center_col = n_cols_half // 2
    for r in range(n_rows):
        efe_w = efe_report.per_weight[r]
        sgd_w = sgd_report.per_weight[r]
        for c in range(n_cols_half):
            d_val = float(deltas[c].item())

            # Left panel: EFE Hero
            ax_l = fig.add_subplot(gs[r, c])
            ax_l.imshow(tensor_to_uint8(efe_strips[r][c]))
            ax_l.set_xticks([])
            ax_l.set_yticks([])
            for spine in ax_l.spines.values():
                if c == center_col:
                    spine.set_edgecolor("#56d364")
                    spine.set_linewidth(2.2)
                else:
                    spine.set_edgecolor("#30363d")
                    spine.set_linewidth(0.7)
            if r == 0:
                ax_l.set_title(
                    f"d={d_val:+.2f}" if c != center_col else "d=0 (base)",
                    fontsize=8.5,
                    color="#56d364" if c == center_col else "#c9d1d9",
                    pad=4,
                )
            if c == 0:
                ax_l.set_ylabel(
                    f"EFE W#{r+1}\n({efe_w.in_id}->{efe_w.out_id})\nS={efe_w.path_straightness:.2f}",
                    fontsize=8.0,
                    color="#c9d1d9",
                    rotation=0,
                    labelpad=38,
                    va="center",
                )

            # Right panel: SGD Twin
            ax_r = fig.add_subplot(gs[r, n_cols_half + 1 + c])
            ax_r.imshow(tensor_to_uint8(sgd_strips[r][c]))
            ax_r.set_xticks([])
            ax_r.set_yticks([])
            for spine in ax_r.spines.values():
                if c == center_col:
                    spine.set_edgecolor("#f78166")
                    spine.set_linewidth(2.2)
                else:
                    spine.set_edgecolor("#30363d")
                    spine.set_linewidth(0.7)
            if r == 0:
                ax_r.set_title(
                    f"d={d_val:+.2f}" if c != center_col else "d=0 (base)",
                    fontsize=8.5,
                    color="#f78166" if c == center_col else "#c9d1d9",
                    pad=4,
                )
            if c == 0:
                ax_r.set_ylabel(
                    f"SGD W#{r+1}\n({sgd_w.in_id}->{sgd_w.out_id})\nS={sgd_w.path_straightness:.2f}",
                    fontsize=8.0,
                    color="#c9d1d9",
                    rotation=0,
                    labelpad=36,
                    va="center",
                )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_hero_articulation_gif(
    hero_genome: Genome,
    hero_report: GenomeWeightSpaceReport,
    renderer: CPPNRenderer,
    save_path: Path,
    panel_size: int = 256,
    num_steps: int = 21,
) -> None:
    """Create a smooth ping-pong 2x2 animated GIF of the top 4 Hero weight sweeps."""
    deltas = torch.linspace(-2.0, 2.0, steps=num_steps)
    top4 = hero_report.per_weight[:4]
    sweeps = [
        sweep_single_weight(hero_genome, w.conn_idx, deltas, renderer, render_size=panel_size)
        for w in top4
    ]

    # Ping-pong index sequence: 0..20, 19..1 (40 frames total)
    fwd = list(range(num_steps))
    bwd = list(range(num_steps - 2, 0, -1))
    frame_order = fwd + bwd

    header_h = 28
    pad = 8
    tile_w = panel_size
    tile_h = panel_size + header_h
    canvas_w = tile_w * 2 + pad * 3
    canvas_h = tile_h * 2 + pad * 3 + 28

    pil_frames: list[Image.Image] = []
    for idx in frame_order:
        d_val = float(deltas[idx].item())
        frac = (d_val + 2.0) / 4.0  # in [0, 1]
        canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 17, 23))
        draw = ImageDraw.Draw(canvas)

        # Global title bar
        draw.text(
            (pad, 7),
            f"EFE-Picbreeder Hero (Gen 199) — Top-4 Single-Weight Articulation | delta = {d_val:+.2f}",
            fill=(235, 240, 248),
        )

        for p_idx, (w_meta, frames) in enumerate(zip(top4, sweeps)):
            row = p_idx // 2
            col = p_idx % 2
            x0 = pad + col * (tile_w + pad)
            y0 = 28 + pad + row * (tile_h + pad)

            # Panel header + progress bar
            draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(26, 31, 42))
            draw.text(
                (x0 + 6, y0 + 5),
                f"W#{p_idx+1} ({w_meta.in_id}->{w_meta.out_id}) | S={w_meta.path_straightness:.2f} R={w_meta.semantic_range:.2f}",
                fill=(180, 225, 195),
            )
            bar_y = y0 + header_h - 4
            draw.rectangle([x0 + 4, bar_y, x0 + tile_w - 4, bar_y + 2], fill=(55, 62, 78))
            knob_x = int(x0 + 4 + frac * (tile_w - 8))
            draw.rectangle([knob_x - 3, bar_y - 2, knob_x + 3, bar_y + 3], fill=(86, 211, 100))

            img_pil = Image.fromarray(tensor_to_uint8(frames[idx]))
            canvas.paste(img_pil, (x0, y0 + header_h))

        pil_frames.append(canvas)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        save_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=75,
        loop=0,
        optimize=True,
    )


def save_metrics_comparison_figure(
    results: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Create 2x2 summary bar chart comparing all probed conditions."""
    order = [
        ("efe_hero_hsv", "EFE Hero\n(HSV, G199)", "#2ea043"),
        ("sgd_twin_hero_hsv", "SGD Twin\n(Hero DAG)", "#f85149"),
        ("efe_ablation_rgb", "EFE-RFF-BLR\n(RGB, G99)", "#58a6ff"),
        ("sgd_twin_ablation_rgb", "SGD Twin\n(Abl. DAG)", "#ff7b72"),
        ("baseline_b_asal_knn", "ASAL k-NN\n(RGB, G99)", "#d29922"),
        ("baseline_a_pixel_surprisal", "Pixel Surp.\n(RGB, G99)", "#bc8cff"),
        ("random_matched_cppn", "Random CPPN\n(Hero DAG)", "#8b949e"),
    ]

    def _shown(key: str) -> bool:
        # Twins that miss parity are not compared (stage 2 twin-parity rule).
        return key in results and not bool(results[key].get("excluded_from_comparison", False))

    labels = [lbl for key, lbl, _ in order if _shown(key)]
    colors = [col for key, _, col in order if _shown(key)]
    keys = [key for key, _, _ in order if _shown(key)]

    straightness = [results[k]["report"]["mean_path_straightness"] for k in keys]
    axis_erank = [results[k]["report"]["axis_effective_rank"] for k in keys]
    off_diag_cos = [results[k]["report"]["mean_off_diag_cosine"] for k in keys]
    mid_jitter = [results[k]["report"]["mean_mid_sweep_jitter"] for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0), dpi=160)
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle(
        "Phase 6: Weight-Space Disentanglement Across Automated Evolution, SGD Twins & Baselines (Frozen DINOv2-S/14)",
        fontsize=13.5,
        fontweight="bold",
        color="white",
        y=0.965,
    )

    panels = [
        (axes[0, 0], straightness, "Path Straightness / Geodesic Efficiency (higher = cleaner 1D axis)", "{:.3f}", (0.0, 1.08)),
        (axes[0, 1], axis_erank, "Axis Effective Rank across Top-8 Weights (higher = more independent axes)", "{:.2f}", (0.0, 8.6)),
        (axes[1, 0], off_diag_cos, "Mean Off-Diagonal |cos(v_i, v_j)| (lower = more orthogonal / factorized)", "{:.3f}", (0.0, max(off_diag_cos) * 1.25 + 0.05)),
        (axes[1, 1], mid_jitter, "Mid-Sweep Spatial Jitter Variance (lower = structurally stable, less aliasing)", "{:.4f}", (0.0, max(mid_jitter) * 1.28 + 0.002)),
    ]

    x = np.arange(len(labels))
    for ax, vals, title, fmt, ylim in panels:
        ax.set_facecolor("#161b22")
        bars = ax.bar(x, vals, color=colors, width=0.64, edgecolor="#30363d", linewidth=0.9)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#e6edf3", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, color="#c9d1d9")
        ax.tick_params(axis="y", colors="#8b949e", labelsize=8.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.22, color="#8b949e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + (ylim[1] - ylim[0]) * 0.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="white",
            )

    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.93))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Weight-Space Disentanglement Experiment")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    args = parser.parse_args()

    t_start = time.perf_counter()
    device = resolve_device(args.device)
    out_dir = ROOT / "outputs" / "weight_space"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 6] Loading frozen DINOv2-S/14 encoder on {device}...")
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls")
    deltas = torch.linspace(-2.0, 2.0, steps=21)

    results: dict[str, dict[str, Any]] = {}

    # 1. EFE Hero Run (HSV, Gen 199) + SGD Twin
    print("\n[1/5] Loading EFE Hero Run (HSV, Gen 199)...")
    hero_genome, hero_renderer, hero_meta = load_winner_from_run(
        ROOT / "outputs" / "hero_run", "gen_0199.pt", device
    )
    print(f"  Hero winner: id={hero_meta['genome_id']}, nodes={hero_meta['num_nodes']}, conns={hero_meta['num_enabled_conns']}, depth={hero_meta['max_depth']}")
    hero_report = analyze_genome_weight_space(
        hero_genome, hero_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    results["efe_hero_hsv"] = {"meta": hero_meta, "report": hero_report.to_dict()}
    print(
        f"  EFE Hero metrics: Range={hero_report.mean_semantic_range:.3f}, "
        f"Straight={hero_report.mean_path_straightness:.3f}, "
        f"AxisRank={hero_report.axis_effective_rank:.2f}/{hero_report.top_k}, "
        f"OffCos={hero_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={hero_report.mean_mid_sweep_jitter:.4f}"
    )

    print("  Training exact-topology SGD Twin for EFE Hero (1500 steps, lr=0.02)...")
    t_sgd = time.perf_counter()
    hero_sgd_genome, hero_sgd_info = train_sgd_twin(
        hero_genome, hero_renderer, steps=1500, lr=0.02, render_size=112, seed=42, target_psnr=40.0, max_restarts=3
    )
    print(f"  Hero SGD Twin: PSNR={hero_sgd_info['psnr']:.2f} dB, restarts={hero_sgd_info['restarts_used']} ({time.perf_counter()-t_sgd:.1f}s)")
    hero_sgd_report = analyze_genome_weight_space(
        hero_sgd_genome, hero_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    hero_parity = genome_parity_record({"sgd_twin": hero_sgd_info})
    print(
        f"  Hero SGD Twin parity: R^2={hero_sgd_info['r2']:.4f}, PSNR={hero_sgd_info['psnr']:.2f} dB -> "
        f"{'included' if hero_parity['genome_ok'] else 'EXCLUDED from comparison'}"
    )
    results["sgd_twin_hero_hsv"] = {
        "meta": {**hero_meta, "source": "sgd_twin", "sgd_psnr": hero_sgd_info["psnr"], "sgd_r2": hero_sgd_info["r2"], "sgd_mse": hero_sgd_info["mse"], "sgd_restarts": hero_sgd_info["restarts_used"]},
        "report": hero_sgd_report.to_dict(),
        "twin_parity": hero_parity,
        "excluded_from_comparison": not hero_parity["genome_ok"],
    }
    print(
        f"  Hero SGD Twin metrics: Range={hero_sgd_report.mean_semantic_range:.3f}, "
        f"Straight={hero_sgd_report.mean_path_straightness:.3f}, "
        f"AxisRank={hero_sgd_report.axis_effective_rank:.2f}/{hero_sgd_report.top_k}, "
        f"OffCos={hero_sgd_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={hero_sgd_report.mean_mid_sweep_jitter:.4f}"
    )

    # 2. EFE Ablation (RGB, Gen 99) + SGD Twin
    print("\n[2/5] Loading EFE Ablation (RGB, Gen 99)...")
    abl_genome, abl_renderer, abl_meta = load_winner_from_run(
        ROOT / "outputs" / "ablations" / "runs" / "full_rff_blr_seed42", "gen_0099.pt", device
    )
    abl_report = analyze_genome_weight_space(
        abl_genome, abl_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    results["efe_ablation_rgb"] = {"meta": abl_meta, "report": abl_report.to_dict()}
    print(
        f"  EFE Ablation metrics: Range={abl_report.mean_semantic_range:.3f}, "
        f"Straight={abl_report.mean_path_straightness:.3f}, "
        f"AxisRank={abl_report.axis_effective_rank:.2f}/{abl_report.top_k}, "
        f"OffCos={abl_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={abl_report.mean_mid_sweep_jitter:.4f}"
    )

    print("  Training exact-topology SGD Twin for EFE Ablation (1500 steps, lr=0.02)...")
    t_sgd = time.perf_counter()
    abl_sgd_genome, abl_sgd_info = train_sgd_twin(
        abl_genome, abl_renderer, steps=1500, lr=0.02, render_size=112, seed=42, target_psnr=40.0, max_restarts=3
    )
    print(f"  Ablation SGD Twin: PSNR={abl_sgd_info['psnr']:.2f} dB, restarts={abl_sgd_info['restarts_used']} ({time.perf_counter()-t_sgd:.1f}s)")
    abl_sgd_report = analyze_genome_weight_space(
        abl_sgd_genome, abl_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    abl_parity = genome_parity_record({"sgd_twin": abl_sgd_info})
    print(
        f"  Ablation SGD Twin parity: R^2={abl_sgd_info['r2']:.4f}, PSNR={abl_sgd_info['psnr']:.2f} dB -> "
        f"{'included' if abl_parity['genome_ok'] else 'EXCLUDED from comparison'}"
    )
    results["sgd_twin_ablation_rgb"] = {
        "meta": {**abl_meta, "source": "sgd_twin", "sgd_psnr": abl_sgd_info["psnr"], "sgd_r2": abl_sgd_info["r2"], "sgd_mse": abl_sgd_info["mse"], "sgd_restarts": abl_sgd_info["restarts_used"]},
        "report": abl_sgd_report.to_dict(),
        "twin_parity": abl_parity,
        "excluded_from_comparison": not abl_parity["genome_ok"],
    }
    print(
        f"  Ablation SGD Twin metrics: Range={abl_sgd_report.mean_semantic_range:.3f}, "
        f"Straight={abl_sgd_report.mean_path_straightness:.3f}, "
        f"AxisRank={abl_sgd_report.axis_effective_rank:.2f}/{abl_sgd_report.top_k}, "
        f"OffCos={abl_sgd_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={abl_sgd_report.mean_mid_sweep_jitter:.4f}"
    )

    # 3. Baseline B: ASAL k-NN
    print("\n[3/5] Loading Baseline B ASAL k-NN (RGB, Gen 99)...")
    knn_genome, knn_renderer, knn_meta = load_winner_from_run(
        ROOT / "outputs" / "ablations" / "runs" / "baseline_b_asal_knn_seed42", "gen_0099.pt", device
    )
    knn_report = analyze_genome_weight_space(
        knn_genome, knn_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    results["baseline_b_asal_knn"] = {"meta": knn_meta, "report": knn_report.to_dict()}
    print(
        f"  ASAL k-NN metrics: Range={knn_report.mean_semantic_range:.3f}, "
        f"Straight={knn_report.mean_path_straightness:.3f}, "
        f"AxisRank={knn_report.axis_effective_rank:.2f}/{knn_report.top_k}, "
        f"OffCos={knn_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={knn_report.mean_mid_sweep_jitter:.4f}"
    )

    # 4. Baseline A: Pixel Surprisal
    print("\n[4/5] Loading Baseline A Pixel Surprisal (RGB, Gen 99)...")
    pix_genome, pix_renderer, pix_meta = load_winner_from_run(
        ROOT / "outputs" / "ablations" / "runs" / "baseline_a_pixel_surprisal_seed42", "gen_0099.pt", device
    )
    pix_report = analyze_genome_weight_space(
        pix_genome, pix_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    results["baseline_a_pixel_surprisal"] = {"meta": pix_meta, "report": pix_report.to_dict()}
    print(
        f"  Pixel Surprisal metrics: Range={pix_report.mean_semantic_range:.3f}, "
        f"Straight={pix_report.mean_path_straightness:.3f}, "
        f"AxisRank={pix_report.axis_effective_rank:.2f}/{pix_report.top_k}, "
        f"OffCos={pix_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={pix_report.mean_mid_sweep_jitter:.4f}"
    )

    # 5. Randomly-initialized matched-topology CPPN (matched to Hero topology)
    print("\n[5/5] Evaluating Randomly-Initialized Matched-Topology CPPN (Hero DAG)...")
    rand_genome = create_matched_random_genome(hero_genome, seed=1234, weight_std=1.0, bias_std=0.5)
    rand_report = analyze_genome_weight_space(
        rand_genome, hero_renderer, encoder, deltas=deltas, top_k=8, render_size=112
    )
    results["random_matched_cppn"] = {
        "meta": {**hero_meta, "source": "random_matched_topology", "seed": 1234},
        "report": rand_report.to_dict(),
    }
    print(
        f"  Random CPPN metrics: Range={rand_report.mean_semantic_range:.3f}, "
        f"Straight={rand_report.mean_path_straightness:.3f}, "
        f"AxisRank={rand_report.axis_effective_rank:.2f}/{rand_report.top_k}, "
        f"OffCos={rand_report.mean_off_diag_cosine:.3f}, "
        f"Jitter={rand_report.mean_mid_sweep_jitter:.4f}"
    )

    # Generate visual artifacts
    print("\n[Visuals] Generating efe_vs_sgd_weight_sweep.png...")
    save_efe_vs_sgd_filmstrip(
        efe_genome=hero_genome,
        efe_report=hero_report,
        sgd_genome=hero_sgd_genome,
        sgd_report=hero_sgd_report,
        renderer=hero_renderer,
        sgd_psnr=hero_sgd_info["psnr"],
        sgd_parity_note=(
            f", R^2 = {hero_sgd_info['r2']:.4f}"
            + ("" if hero_parity["genome_ok"] else "; misses twin parity, excluded from the comparison")
        ),
        save_path=out_dir / "efe_vs_sgd_weight_sweep.png",
    )

    print("[Visuals] Generating hero_weight_articulation.gif (2x2 @ 256x256)...")
    save_hero_articulation_gif(
        hero_genome=hero_genome,
        hero_report=hero_report,
        renderer=hero_renderer,
        save_path=out_dir / "hero_weight_articulation.gif",
        panel_size=256,
        num_steps=21,
    )

    print("[Visuals] Generating weight_space_metrics.png...")
    save_metrics_comparison_figure(
        results=results,
        save_path=out_dir / "weight_space_metrics.png",
    )

    wall_s = time.perf_counter() - t_start
    twin_keys = ("sgd_twin_hero_hsv", "sgd_twin_ablation_rgb")
    parity_summary = summarize_parity([results[k]["twin_parity"] for k in twin_keys])
    parity_summary["per_twin_condition"] = {k: results[k]["twin_parity"] for k in twin_keys}
    parity_summary["excluded_conditions"] = [k for k in twin_keys if results[k]["excluded_from_comparison"]]
    print(f"[Parity] excluded {parity_summary['num_excluded']}/{parity_summary['num_genomes']} twin comparisons {parity_summary['excluded_conditions']}")
    summary = {
        "experiment": "phase6_weight_space_disentanglement",
        "twin_parity": {"criterion": parity_criterion(), **parity_summary},
        "fit_gap": fit_gap_block(
            {
                "efe_hero_hsv": {"sgd_twin": hero_sgd_info},
                "efe_ablation_rgb": {"sgd_twin": abl_sgd_info},
            },
            required_families=["sgd_twin"],
            twin_kind="exact-topology sparse SGD twin",
        ),
        "encoder": "facebook/dinov2-small (cls)",
        "sweep_deltas": [-2.0, 2.0, 21],
        "top_k": 8,
        "wall_time_s": wall_s,
        "conditions": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Phase 6 complete in {wall_s:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

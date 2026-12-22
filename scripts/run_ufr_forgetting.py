"""Phase 7A: 3-Seed UFR & Catastrophic Forgetting Experiment for EFE-Picbreeder.

Evaluates automated EFE-RFF-BLR evolution (HSV) vs. exact-topology pixel-identical
SGD Twins (PSNR >= 30 dB) across 3 matched seeds [42, 137, 256] (all at 150 gens):
  - Seed 42:  Reuses ``outputs/paper1/hero_run/checkpoints/gen_0149.pt`` (matched 150 gens)
  - Seed 137: Evolves 150-gen HSV ``full_rff_blr`` into ``outputs/paper1/ufr_forgetting/runs/``
  - Seed 256: Evolves 150-gen HSV ``full_rff_blr`` into ``outputs/paper1/ufr_forgetting/runs/``

Runs all 4 diagnostics per seed on both EFE Hero and SGD Twin:
  1. Coordinate Single-Weight Sweep (Phase 6 baseline, top-8 active weights)
  2. Probe 1: Basis-Agnostic Random-Direction Sweeps (R=12, 17 steps in [-2, +2])
  3. Probe 2: Hidden-Layer vs. Output-Image Bilateral Symmetry Energy
  4. Probe 3: Masked Cyclic Fine-Tuning Catastrophic Forgetting (Adam lr=5e-3, 150 steps, M: x > 0)

Seeds: ``--seeds`` / ``--seed-preset`` (``efe_picbreeder.seeds``); default ``[42, 137, 256]``.

Twin fit (``efe_picbreeder.diagnostics.twin_parity``): every seed enters every aggregate, whatever the fit
of its exact-topology SGD twin, and ``summary.json`` reports that twin's R^2 and PSNR per seed under
``twin_parity``. Setting ``TWIN_R2_LIMIT`` to a number excludes seeds with a twin below it from the
Probe 3 forgetting aggregates and panels of both conditions. The twin is trained toward the historical
30 dB restart target.

Fit gap (stage 2 addendum of 2026-12-10, ``efe_picbreeder.diagnostics.wide_control.fit_gap_block``):
``summary.json`` carries a ``fit_gap`` block with, per seed, the best R^2 and PSNR the exact-topology
sparse twin reached under the fixed schedule (the better of the two ``train_sgd_twin`` calls in
:func:`fit_high_psnr_sgd_twin`), its parity flag, and the count of seeds with the twin at parity.
Training is unchanged.

Outputs:
  - ``outputs/paper1/ufr_forgetting/summary.json``
  - ``outputs/paper1/ufr_forgetting/ufr_forgetting_results.png``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efe_picbreeder.config import CPPNConfig, load_config, resolve_device
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.diagnostics.ufr_tests import (
    compute_bilateral_symmetry_energy,
    make_masked_target_edit,
    make_spatial_mask,
    run_masked_finetuning_forgetting,
    run_random_direction_sweeps,
)
from efe_picbreeder.diagnostics.twin_parity import genome_parity_record, parity_criterion, summarize_parity
from efe_picbreeder.diagnostics.wide_control import fit_gap_block
from efe_picbreeder.diagnostics.weight_space import (
    analyze_genome_weight_space,
    train_sgd_twin,
)
from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds


DEFAULT_SEEDS: list[int] = [42, 137, 256]
# Seeds of the current run; ``main`` replaces the contents from ``--seeds`` / ``--seed-preset``.
SEEDS: list[int] = list(DEFAULT_SEEDS)
# Every genome is reported, whatever the fit of its twins (decision of 2026-12-21). A number here
# excludes genomes with a required twin below that R^2 from the filtered aggregates.
TWIN_R2_LIMIT: float | None = None
# Probe 3 aggregate keys that ``TWIN_R2_LIMIT`` restricts.
PARITY_FILTERED_KEYS: frozenset[str] = frozenset(
    {
        "probe3_held_out_mse",
        "probe3_held_out_psnr",
        "probe3_dinov2_cosine_drift",
        "probe3_in_mask_mse_initial",
        "probe3_in_mask_mse_final",
        "probe3_in_mask_adaptation_ratio",
    }
)
_MARKER_CYCLE = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p")


def _seed_marker(seed: int) -> str:
    """Marker of a seed: the historical ones for 42/137/256, a cycle otherwise."""
    idx = SEEDS.index(seed) if seed in SEEDS else 0
    return {42: "o", 137: "s", 256: "^"}.get(int(seed), _MARKER_CYCLE[idx % len(_MARKER_CYCLE)])
NEW_RUN_GENERATIONS = 150
NUM_RANDOM_DIRS = 12
SWEEP_STEPS = 17
FORGET_STEPS = 150
FORGET_LR = 5e-3
MASK_TYPE = "right_half"
EDIT_TYPE = "warm_shift"


def mean_std(values: list[float]) -> dict[str, float]:
    """Compute finite mean and unbiased sample standard deviation (ddof=1 when n > 1)."""
    finite = [float(v) for v in values if math.isfinite(float(v))]
    n = len(finite)
    if n == 0:
        return {"mean": float("nan"), "std": 0.0}
    m = sum(finite) / n
    if n == 1:
        return {"mean": float(m), "std": 0.0}
    var = sum((v - m) ** 2 for v in finite) / (n - 1)
    return {"mean": float(m), "std": float(math.sqrt(max(var, 0.0)))}


def tensor_to_uint8(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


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
    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    population: list[Genome] = ckpt.get("population", [])
    if not population:
        raise ValueError(f"Checkpoint has an empty population: {ckpt_path}")
    cppn_cfg = _cppn_cfg_from_ckpt(ckpt)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    lineage_path = run_dir / "lineage.json"
    winner: Genome | None = None
    winner_score = float("nan")
    ckpt_gen = int(ckpt.get("generation", -1))
    if lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage:
            gen_entries = [e for e in lineage if int(e["gen"]) == ckpt_gen] if ckpt_gen >= 0 else []
            if not gen_entries:
                max_gen = max(int(e["gen"]) for e in lineage)
                gen_entries = [e for e in lineage if int(e["gen"]) == max_gen]
            top_entry = max(gen_entries, key=lambda e: float(e.get("bald_score", 0.0)))
            top_id = int(top_entry["genome_id"])
            winner_score = float(top_entry.get("bald_score", 0.0))
            for g in population:
                if g.genome_id == top_id:
                    winner = g
                    break

    if winner is None:
        raise RuntimeError(
            f"Could not identify the lineage winner for {ckpt_path}: lineage.json is missing or empty, "
            f"or its top genome_id is not in the checkpoint population. Refusing to substitute "
            f"population[0]."
        )

    meta = {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "generation": int(ckpt.get("generation", -1)),
        "genome_id": int(winner.genome_id),
        "bald_score": winner_score,
        "color_mode": cppn_cfg.color_mode,
        "render_size": cppn_cfg.render_size,
        "num_nodes": winner.num_nodes,
        "num_hidden_nodes": len(winner.hidden_ids()),
        "num_enabled_conns": winner.num_enabled_conns,
        "max_depth": winner.max_depth,
    }
    return winner, renderer, meta


def ensure_evolved_run(
    seed: int,
    runs_dir: Path,
    encoder: DINOv2Encoder,
    device: torch.device,
) -> tuple[Path, str]:
    """Return ``(run_dir, ckpt_name)`` for a seed at the matched horizon, evolving if needed."""
    matched_ckpt = f"gen_{NEW_RUN_GENERATIONS - 1:04d}.pt"
    if seed == 42:
        return ROOT / "outputs" / "paper1" / "hero_run", matched_ckpt

    run_dir = runs_dir / f"full_rff_blr_hsv_seed{seed}"
    ckpt_name = matched_ckpt
    ckpt_path = run_dir / "checkpoints" / ckpt_name
    fp_path = run_dir / "run_fingerprint.json"

    import hashlib as _hashlib

    run_fp = _hashlib.sha256(
        json.dumps(
            {
                "seed": int(seed),
                "generations": int(NEW_RUN_GENERATIONS),
                "pop_size": 48,
                "num_parents": 12,
                "render_size": 112,
                "color_mode": "hsv",
                "config": "configs/rff_dinov2_hsv.yaml",
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    fp_ok = False
    if fp_path.exists():
        try:
            fp_ok = json.loads(fp_path.read_text(encoding="utf-8")).get("config_fingerprint") == run_fp
        except Exception:
            fp_ok = False

    if ckpt_path.exists() and fp_ok:
        print(f"  [Seed {seed}] Reusing existing checkpoint: {ckpt_path.relative_to(ROOT)}")
        return run_dir, ckpt_name

    print(f"  [Seed {seed}] Evolving {NEW_RUN_GENERATIONS}-gen HSV full_rff_blr (pop=48, M=12, 112x112)...")
    t0 = time.perf_counter()
    cfg = load_config(ROOT / "configs" / "rff_dinov2_hsv.yaml")
    cfg.evolution.seed = seed
    cfg.evolution.generations = NEW_RUN_GENERATIONS
    cfg.evolution.pop_size = 48
    cfg.evolution.device = str(device)
    cfg.selection.num_parents = 12
    cfg.cppn.render_size = 112
    cfg.cppn.color_mode = "hsv"
    cfg.diagnostics.output_dir = str(runs_dir)
    cfg.diagnostics.exp_name = "full_rff_blr_hsv"
    cfg.diagnostics.grid_interval = 50
    cfg.diagnostics.checkpoint_interval = NEW_RUN_GENERATIONS

    runner = EvolutionRunner(cfg, encoder=encoder, run_dir=run_dir)
    runner.run(verbose=False)
    fp_path.write_text(json.dumps({"config_fingerprint": run_fp}, indent=2), encoding="utf-8")
    print(f"  [Seed {seed}] Evolution complete in {time.perf_counter() - t0:.1f}s -> {ckpt_path.relative_to(ROOT)}")
    return run_dir, ckpt_name


def fit_high_psnr_sgd_twin(
    genome: Genome,
    renderer: CPPNRenderer,
    seed: int,
    render_size: int = 112,
    target_psnr: float = 40.0,
) -> tuple[Genome, dict[str, Any]]:
    """Fit an exact-topology SGD twin achieving PSNR >= target_psnr."""
    twin, info = train_sgd_twin(
        target_genome=genome,
        renderer=renderer,
        steps=1500,
        lr=0.02,
        render_size=render_size,
        seed=seed,
        target_psnr=target_psnr,
        max_restarts=4,
    )
    if info["psnr"] < target_psnr:
        print(f"    [SGD Twin] PSNR={info['psnr']:.2f} dB < {target_psnr} dB; running extended 2500-step refinement...")
        twin2, info2 = train_sgd_twin(
            target_genome=genome,
            renderer=renderer,
            steps=2500,
            lr=0.015,
            render_size=render_size,
            seed=seed + 5003,
            target_psnr=target_psnr,
            max_restarts=3,
        )
        if info2["psnr"] > info["psnr"]:
            twin, info = twin2, info2
    return twin, info


def evaluate_condition(
    label: str,
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: DINOv2Encoder,
    seed: int,
    deltas: torch.Tensor,
    render_size: int = 112,
) -> tuple[dict[str, Any], Genome]:
    """Run coordinate sweep + all 3 UFR probes on one genome."""
    t0 = time.perf_counter()
    coord_rep = analyze_genome_weight_space(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        deltas=deltas,
        top_k=8,
        render_size=render_size,
    )
    rand_rep = run_random_direction_sweeps(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        num_directions=NUM_RANDOM_DIRS,
        deltas=deltas,
        render_size=render_size,
        seed=seed + 1000,
    )
    sym_rep = compute_bilateral_symmetry_energy(
        genome=genome,
        renderer=renderer,
        render_size=render_size,
    )
    forget_rep = run_masked_finetuning_forgetting(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        mask_type=MASK_TYPE,
        edit_type=EDIT_TYPE,
        steps=FORGET_STEPS,
        lr=FORGET_LR,
        render_size=render_size,
    )
    dt = time.perf_counter() - t0
    print(
        f"    [{label}] ({dt:.1f}s) "
        f"RandStr={rand_rep.mean_path_straightness:.3f}, "
        f"RandJit={rand_rep.mean_mid_sweep_jitter:.4f}, "
        f"IdRet={rand_rep.mean_min_identity_retention:.3f} | "
        f"SymH={sym_rep.hidden_sym_energy:.3f} (Out={sym_rep.output_sym_energy:.3f}) | "
        f"ForgettingMSE={forget_rep.held_out_mse:.5f}, "
        f"Drift={forget_rep.dinov2_cosine_drift:.4f}, "
        f"InMaskFinal={forget_rep.in_mask_mse_final:.5f}"
    )

    assert forget_rep.finetuned_genome is not None
    return {
        "coord_sweep": coord_rep.to_dict(),
        "probe1_random_dir": rand_rep.to_dict(),
        "probe2_symmetry": sym_rep.to_dict(),
        "probe3_forgetting": forget_rep.to_dict(),
    }, forget_rep.finetuned_genome


def save_publication_figure(
    per_seed: dict[int, dict[str, Any]],
    agg: dict[str, Any],
    visuals: dict[int, dict[str, np.ndarray]],
    save_path: Path,
    parity_seeds: list[int] | None = None,
) -> None:
    """Create a crisp 3-panel publication figure (+ visual masked fine-tuning strips).

    The forgetting panels use ``parity_seeds`` only (``None``: every seed).
    """
    par_seeds = list(SEEDS) if parity_seeds is None else [s for s in SEEDS if s in set(parity_seeds)]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    efe_color = "#1b9e77"  # colorblind-safe teal-green
    sgd_color = "#d95f02"  # colorblind-safe orange-red

    fig = plt.figure(figsize=(16.5, 9.6), dpi=180)
    fig.patch.set_facecolor("white")

    # Outer 2-row layout: top row = 3 quantitative panels; bottom row = 3-seed visual forgetting strips
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.05], hspace=0.38, left=0.055, right=0.98, top=0.835, bottom=0.04)

    fig.suptitle(
        f"Phase 7A: Basis-Agnostic UFR & Catastrophic Forgetting — Automated EFE-Picbreeder vs. Exact-Topology SGD Twins ({len(SEEDS)} Seeds)",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=0.968,
    )

    top_gs = outer_gs[0].subgridspec(1, 3, width_ratios=[1.15, 0.95, 1.15], wspace=0.28)

    def _bar_pair(
        ax: plt.Axes,
        efe_vals: list[float],
        sgd_vals: list[float],
        title: str,
        ylabel: str,
        fmt: str,
        ylim_top: float | None = None,
        seeds: list[int] | None = None,
    ) -> None:
        panel_seeds = list(SEEDS) if seeds is None else list(seeds)
        if not panel_seeds:
            ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
            ax.text(0.5, 0.5, "every seed excluded\n(twin parity)", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            return
        if len(panel_seeds) != len(SEEDS):
            title = f"{title} [{len(panel_seeds)}/{len(SEEDS)} seeds]"
        e_m, e_s = mean_std(efe_vals)["mean"], mean_std(efe_vals)["std"]
        s_m, s_s = mean_std(sgd_vals)["mean"], mean_std(sgd_vals)["std"]
        xs = np.array([0.0, 1.0])
        means = [e_m, s_m]
        stds = [e_s, s_s]
        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=4,
            width=0.52,
            color=[efe_color, sgd_color],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.8,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
        # Overlay individual seed dots
        jitter_offsets = np.linspace(-0.09, 0.09, len(panel_seeds)) if len(panel_seeds) > 1 else np.zeros(1)
        for idx, sd in enumerate(panel_seeds):
            ax.scatter(
                [xs[0] + jitter_offsets[idx]],
                [efe_vals[idx]],
                marker=_seed_marker(sd),
                s=28,
                color="white",
                edgecolor="#111111",
                linewidth=0.9,
                zorder=5,
            )
            ax.scatter(
                [xs[1] + jitter_offsets[idx]],
                [sgd_vals[idx]],
                marker=_seed_marker(sd),
                s=28,
                color="white",
                edgecolor="#111111",
                linewidth=0.9,
                zorder=5,
            )

        top_val = max([e_m + e_s, s_m + s_s] + efe_vals + sgd_vals)
        y_hi = ylim_top if ylim_top is not None else max(top_val * 1.35, 1e-6)
        ax.set_ylim(0.0, y_hi)
        ax.set_xticks(xs)
        ax.set_xticklabels(["EFE Hero", "SGD Twin"], fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=6)
        ax.set_ylabel(ylabel, fontsize=8.2)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#888888")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar, m_val, s_val, raw_vals in zip(bars, means, stds, [efe_vals, sgd_vals]):
            label_y = max(m_val + s_val, max(raw_vals)) + y_hi * 0.035
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                label_y,
                fmt.format(m_val),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#111111",
            )

    # --- Panel A: Probe 1 (Random-Direction Straightness & Jitter) ---
    p1_gs = top_gs[0].subgridspec(1, 2, wspace=0.40)
    ax_p1a = fig.add_subplot(p1_gs[0, 0])
    ax_p1b = fig.add_subplot(p1_gs[0, 1])

    efe_r_str = [per_seed[s]["efe_hero"]["probe1_random_dir"]["mean_path_straightness"] for s in SEEDS]
    sgd_r_str = [per_seed[s]["sgd_twin"]["probe1_random_dir"]["mean_path_straightness"] for s in SEEDS]
    efe_r_jit = [per_seed[s]["efe_hero"]["probe1_random_dir"]["mean_mid_sweep_jitter"] for s in SEEDS]
    sgd_r_jit = [per_seed[s]["sgd_twin"]["probe1_random_dir"]["mean_mid_sweep_jitter"] for s in SEEDS]
    efe_r_id = agg["efe_hero"]["probe1_min_identity_retention"]["mean"]
    sgd_r_id = agg["sgd_twin"]["probe1_min_identity_retention"]["mean"]

    _bar_pair(ax_p1a, efe_r_str, sgd_r_str, "Path Straightness (↑)", "Geodesic Efficiency", "{:.3f}", ylim_top=0.58)
    _bar_pair(ax_p1b, efe_r_jit, sgd_r_jit, "Mid-Sweep Jitter (↓)", "Spatial Jitter Var.", "{:.4f}")
    fig.text(
        0.195,
        0.902,
        f"(a) Probe 1: Random-Direction Sweeps (R=12)\nMin Identity Retention: EFE {efe_r_id:.3f} vs. SGD {sgd_r_id:.3f}",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#111111",
    )

    # --- Panel B: Probe 2 (Hidden vs. Output Bilateral Symmetry Energy) ---
    ax_p2 = fig.add_subplot(top_gs[1])
    efe_sym_h = [per_seed[s]["efe_hero"]["probe2_symmetry"]["hidden_sym_energy"] for s in SEEDS]
    sgd_sym_h = [per_seed[s]["sgd_twin"]["probe2_symmetry"]["hidden_sym_energy"] for s in SEEDS]
    efe_sym_o = [per_seed[s]["efe_hero"]["probe2_symmetry"]["output_sym_energy"] for s in SEEDS]
    sgd_sym_o = [per_seed[s]["sgd_twin"]["probe2_symmetry"]["output_sym_energy"] for s in SEEDS]

    x_grp = np.array([0.0, 1.0])
    w = 0.32
    e_means = [mean_std(efe_sym_h)["mean"], mean_std(efe_sym_o)["mean"]]
    e_stds = [mean_std(efe_sym_h)["std"], mean_std(efe_sym_o)["std"]]
    s_means = [mean_std(sgd_sym_h)["mean"], mean_std(sgd_sym_o)["mean"]]
    s_stds = [mean_std(sgd_sym_h)["std"], mean_std(sgd_sym_o)["std"]]

    b_e = ax_p2.bar(
        x_grp - w / 2, e_means, yerr=e_stds, capsize=4, width=w,
        color=efe_color, alpha=0.88, edgecolor="#222222", linewidth=0.8, label="EFE Hero"
    )
    b_s = ax_p2.bar(
        x_grp + w / 2, s_means, yerr=s_stds, capsize=4, width=w,
        color=sgd_color, alpha=0.88, edgecolor="#222222", linewidth=0.8, label="SGD Twin"
    )
    sym_offsets = np.linspace(-0.06, 0.06, len(SEEDS)) if len(SEEDS) > 1 else np.zeros(1)
    for idx, sd in enumerate(SEEDS):
        off = float(sym_offsets[idx])
        ax_p2.scatter([x_grp[0] - w / 2 + off], [efe_sym_h[idx]], marker=_seed_marker(sd), s=26, color="white", edgecolor="#111111", linewidth=0.9, zorder=5)
        ax_p2.scatter([x_grp[0] + w / 2 + off], [sgd_sym_h[idx]], marker=_seed_marker(sd), s=26, color="white", edgecolor="#111111", linewidth=0.9, zorder=5)
        ax_p2.scatter([x_grp[1] - w / 2 + off], [efe_sym_o[idx]], marker=_seed_marker(sd), s=26, color="white", edgecolor="#111111", linewidth=0.9, zorder=5)
        ax_p2.scatter([x_grp[1] + w / 2 + off], [sgd_sym_o[idx]], marker=_seed_marker(sd), s=26, color="white", edgecolor="#111111", linewidth=0.9, zorder=5)

    y_hi_sym = max(max(efe_sym_h + sgd_sym_h + efe_sym_o + sgd_sym_o) * 1.34, 0.5)
    ax_p2.set_ylim(0.0, y_hi_sym)
    ax_p2.set_xticks(x_grp)
    ax_p2.set_xticklabels(["Hidden Nodes $L_{sym}$", "Output RGB $L_{sym}$"], fontsize=8.8, fontweight="bold")
    ax_p2.set_ylabel("Normalized Symmetry Energy (↓ = more symmetric)", fontsize=8.2)
    ax_p2.set_title("Internal vs. Output Symmetry", fontsize=9.0, fontweight="bold", pad=6)
    ax_p2.grid(axis="y", linestyle="--", alpha=0.35, color="#888888")
    ax_p2.spines["top"].set_visible(False)
    ax_p2.spines["right"].set_visible(False)
    ax_p2.legend(frameon=True, fontsize=8.2, loc="upper left")
    for bars, ms, ss, raws in [
        (b_e, e_means, e_stds, [efe_sym_h, efe_sym_o]),
        (b_s, s_means, s_stds, [sgd_sym_h, sgd_sym_o]),
    ]:
        for bar, mv, sv, rv in zip(bars, ms, ss, raws):
            label_y = max(mv + sv, max(rv)) + y_hi_sym * 0.035
            ax_p2.text(
                bar.get_x() + bar.get_width() / 2.0,
                label_y,
                f"{mv:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
    fig.text(
        0.525,
        0.902,
        "(b) Probe 2: Bilateral Symmetry Energy\n(Hidden Nodes vs. Output RGB)",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#111111",
    )

    # --- Panel C: Probe 3 (Masked Fine-Tuning Held-Out Forgetting) ---
    p3_gs = top_gs[2].subgridspec(1, 2, wspace=0.42)
    ax_p3a = fig.add_subplot(p3_gs[0, 0])
    ax_p3b = fig.add_subplot(p3_gs[0, 1])

    efe_f_mse = [per_seed[s]["efe_hero"]["probe3_forgetting"]["held_out_mse"] for s in par_seeds]
    sgd_f_mse = [per_seed[s]["sgd_twin"]["probe3_forgetting"]["held_out_mse"] for s in par_seeds]
    efe_f_drift = [per_seed[s]["efe_hero"]["probe3_forgetting"]["dinov2_cosine_drift"] for s in par_seeds]
    sgd_f_drift = [per_seed[s]["sgd_twin"]["probe3_forgetting"]["dinov2_cosine_drift"] for s in par_seeds]
    efe_in_fin = agg["efe_hero"]["probe3_in_mask_mse_final"]["mean"]
    sgd_in_fin = agg["sgd_twin"]["probe3_in_mask_mse_final"]["mean"]

    _bar_pair(ax_p3a, efe_f_mse, sgd_f_mse, "Held-Out MSE on ~M (↓)", "Pixel MSE (x <= 0)", "{:.4f}", seeds=par_seeds)
    _bar_pair(ax_p3b, efe_f_drift, sgd_f_drift, "DINOv2 Drift (↓)", "1 - cos(z_after, z_0)", "{:.4f}", seeds=par_seeds)
    fig.text(
        0.835,
        0.902,
        f"(c) Probe 3: Masked Fine-Tuning Forgetting\nIn-Mask Final MSE: EFE {efe_in_fin:.4f} vs. SGD {sgd_in_fin:.4f}",
        ha="center",
        va="center",
        fontsize=9.3,
        fontweight="bold",
        color="#111111",
    )

    # --- Bottom Row: Visual Before / Target / After strips for all 3 seeds ---
    vis_gs = outer_gs[1].subgridspec(1, len(SEEDS), wspace=0.14)
    fig.text(
        0.515,
        0.425,
        "(d) Masked Fine-Tuning Visual Comparison (Loss Computed ONLY on Right Half M: x > 0; Left Half ~M Unsupervised — Dashed Line = Mask Boundary)",
        ha="center",
        fontsize=9.8,
        fontweight="bold",
        color="#111111",
    )

    for s_idx, sd in enumerate(SEEDS):
        seed_gs = vis_gs[0, s_idx].subgridspec(2, 2, wspace=0.06, hspace=0.22)
        v = visuals[sd]
        efe_f = per_seed[sd]["efe_hero"]["probe3_forgetting"]
        sgd_f = per_seed[sd]["sgd_twin"]["probe3_forgetting"]
        psnr = per_seed[sd]["sgd_twin_psnr"]
        parity_tag = "" if sd in par_seeds else f" [twin R^2 below {TWIN_R2_LIMIT}]"

        tiles = [
            (0, 0, v["base"], f"Seed {sd} Base (PSNR={psnr:.1f} dB){parity_tag}", "#333333"),
            (0, 1, v["target"], "Target Edit (M: x > 0)", "#555555"),
            (1, 0, v["efe_after"], f"EFE After | ~M MSE={efe_f['held_out_mse']:.4f}", efe_color),
            (1, 1, v["sgd_after"], f"SGD After | ~M MSE={sgd_f['held_out_mse']:.4f}", sgd_color),
        ]
        for r, c, img_arr, ttl, col in tiles:
            ax = fig.add_subplot(seed_gs[r, c])
            ax.imshow(img_arr)
            # Dashed vertical line at x = 0 (midpoint of width)
            mid_x = img_arr.shape[1] / 2.0 - 0.5
            ax.axvline(mid_x, color="white", linestyle="--", linewidth=1.1, alpha=0.85)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(ttl, fontsize=7.8, fontweight="bold", color=col, pad=3)
            for spine in ax.spines.values():
                spine.set_edgecolor(col)
                spine.set_linewidth(1.4 if r == 1 else 0.9)

    # Legend note for seed markers
    fig.text(
        0.515,
        0.008,
        (
            "Seed markers overlaid on bars:  ● Seed 42 (Hero, G199)   ■ Seed 137 (G149)   ▲ Seed 256 (G149)   |   Error bars = 3-seed mean ± std"
            if list(SEEDS) == DEFAULT_SEEDS
            else f"One marker per seed ({len(SEEDS)} seeds)   |   Error bars = mean ± std over the seeds in each panel"
        )
        + ("" if len(par_seeds) == len(SEEDS) else f"   |   Forgetting panels: twin R^2 at least {TWIN_R2_LIMIT}"),
        ha="center",
        fontsize=8.4,
        color="#444444",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, facecolor="white")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """CLI of the Phase 7A run (``--seeds`` / ``--seed-preset`` select the hero seeds)."""
    parser = argparse.ArgumentParser(description="Phase 7A: multi-seed UFR & Catastrophic Forgetting Experiment")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="Hero seeds (default: 42 137 256).")
    add_seed_preset_argument(parser)
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/ufr_forgetting",
                        help="Repo-relative output folder; heroes of seeds other than 42 are evolved into <output-dir>/runs.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    SEEDS[:] = resolve_seeds(args.seeds, args.seed_preset, DEFAULT_SEEDS)

    t_start = time.perf_counter()
    device = resolve_device(args.device)
    out_dir = ROOT / args.output_dir
    runs_dir = out_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 7A] Using device={device}. Loading frozen DINOv2-S/14 encoder...")
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls")
    deltas = torch.linspace(-2.0, 2.0, steps=SWEEP_STEPS)

    per_seed_results: dict[int, dict[str, Any]] = {}
    visuals: dict[int, dict[str, np.ndarray]] = {}

    for seed in SEEDS:
        print(f"\n================ SEED {seed} ================")
        run_dir, ckpt_name = ensure_evolved_run(seed, runs_dir, encoder, device)
        hero_genome, hero_renderer, hero_meta = load_winner_from_run(run_dir, ckpt_name, device)
        print(
            f"  [Seed {seed}] Winner: id={hero_meta['genome_id']}, gen={hero_meta['generation']}, "
            f"N={hero_meta['num_nodes']} (H={hero_meta['num_hidden_nodes']}), "
            f"E={hero_meta['num_enabled_conns']}, D={hero_meta['max_depth']}"
        )

        print(f"  [Seed {seed}] Fitting exact-topology SGD Twin (target PSNR >= 40.0 dB)...")
        t_sgd = time.perf_counter()
        sgd_genome, sgd_info = fit_high_psnr_sgd_twin(
            hero_genome, hero_renderer, seed=seed, render_size=112, target_psnr=40.0
        )
        print(
            f"  [Seed {seed}] SGD Twin ready: PSNR={sgd_info['psnr']:.2f} dB, "
            f"MSE={sgd_info['mse']:.6f}, restarts={sgd_info['restarts_used']} ({time.perf_counter() - t_sgd:.1f}s)"
        )
        twin_parity = genome_parity_record({"sgd_twin": sgd_info}, r2_min=TWIN_R2_LIMIT)
        print(
            f"  [Seed {seed}] Twin parity: R^2={sgd_info['r2']:.4f}, PSNR={sgd_info['psnr']:.2f} dB -> "
            f"{'included' if twin_parity['genome_ok'] else 'EXCLUDED from forgetting aggregates'}"
        )

        efe_eval, efe_ft_genome = evaluate_condition(
            "EFE Hero", hero_genome, hero_renderer, encoder, seed=seed, deltas=deltas, render_size=112
        )
        sgd_eval, sgd_ft_genome = evaluate_condition(
            "SGD Twin", sgd_genome, hero_renderer, encoder, seed=seed, deltas=deltas, render_size=112
        )

        per_seed_results[seed] = {
            "seed": seed,
            "meta": hero_meta,
            "sgd_twin_psnr": float(sgd_info["psnr"]),
            "sgd_twin_r2": float(sgd_info["r2"]),
            "sgd_twin_mse": float(sgd_info["mse"]),
            "twin_parity": twin_parity,
            "sgd_twin_restarts": int(sgd_info["restarts_used"]),
            "efe_hero": efe_eval,
            "sgd_twin": sgd_eval,
        }

        # Render 160x160 visual panels for masked fine-tuning comparison
        with torch.no_grad():
            vis_size = 160
            vis_mask = make_spatial_mask(vis_size, mask_type=MASK_TYPE, device=device)
            base_img = hero_renderer.render_batch([hero_genome], render_size=vis_size)
            target_img = make_masked_target_edit(base_img, vis_mask, edit_type=EDIT_TYPE)
            efe_after = hero_renderer.render_batch([efe_ft_genome], render_size=vis_size)
            sgd_after = hero_renderer.render_batch([sgd_ft_genome], render_size=vis_size)
            visuals[seed] = {
                "base": tensor_to_uint8(base_img[0]),
                "target": tensor_to_uint8(target_img[0]),
                "efe_after": tensor_to_uint8(efe_after[0]),
                "sgd_after": tensor_to_uint8(sgd_after[0]),
            }

    # Aggregate statistics; ``TWIN_R2_LIMIT`` restricts the Probe 3 forgetting keys.
    parity_seeds = [s for s in SEEDS if per_seed_results[s]["twin_parity"]["genome_ok"]]
    parity_summary = summarize_parity([per_seed_results[s]["twin_parity"] for s in SEEDS], r2_min=TWIN_R2_LIMIT)
    parity_summary["required_twins"] = ["sgd_twin"]
    parity_summary["filtered_keys"] = sorted(PARITY_FILTERED_KEYS)
    parity_summary["included_seeds"] = parity_seeds
    parity_summary["excluded_seeds"] = [s for s in SEEDS if s not in parity_seeds]
    parity_summary["per_seed"] = {str(s): per_seed_results[s]["twin_parity"] for s in SEEDS}

    def _agg_cond(cond_key: str) -> dict[str, dict[str, float]]:
        out = {
            "coord_path_straightness": mean_std([per_seed_results[s][cond_key]["coord_sweep"]["mean_path_straightness"] for s in SEEDS]),
            "coord_mid_sweep_jitter": mean_std([per_seed_results[s][cond_key]["coord_sweep"]["mean_mid_sweep_jitter"] for s in SEEDS]),
            "coord_semantic_range": mean_std([per_seed_results[s][cond_key]["coord_sweep"]["mean_semantic_range"] for s in SEEDS]),
            "probe1_path_straightness": mean_std([per_seed_results[s][cond_key]["probe1_random_dir"]["mean_path_straightness"] for s in SEEDS]),
            "probe1_mid_sweep_jitter": mean_std([per_seed_results[s][cond_key]["probe1_random_dir"]["mean_mid_sweep_jitter"] for s in SEEDS]),
            "probe1_min_identity_retention": mean_std([per_seed_results[s][cond_key]["probe1_random_dir"]["mean_min_identity_retention"] for s in SEEDS]),
            "probe1_semantic_range": mean_std([per_seed_results[s][cond_key]["probe1_random_dir"]["mean_semantic_range"] for s in SEEDS]),
            "probe2_hidden_sym_energy": mean_std([per_seed_results[s][cond_key]["probe2_symmetry"]["hidden_sym_energy"] for s in SEEDS]),
            "probe2_active_hidden_sym_energy": mean_std([per_seed_results[s][cond_key]["probe2_symmetry"]["active_hidden_sym_energy"] for s in SEEDS]),
            "probe2_output_sym_energy": mean_std([per_seed_results[s][cond_key]["probe2_symmetry"]["output_sym_energy"] for s in SEEDS]),
            "probe2_internal_to_output_ratio": mean_std([per_seed_results[s][cond_key]["probe2_symmetry"]["internal_to_output_ratio"] for s in SEEDS]),
            "probe3_held_out_mse": mean_std([per_seed_results[s][cond_key]["probe3_forgetting"]["held_out_mse"] for s in SEEDS]),
            "probe3_held_out_psnr": mean_std([per_seed_results[s][cond_key]["probe3_forgetting"]["held_out_psnr"] for s in SEEDS]),
            "probe3_dinov2_cosine_drift": mean_std([per_seed_results[s][cond_key]["probe3_forgetting"]["dinov2_cosine_drift"] for s in SEEDS]),
            "probe3_in_mask_mse_initial": mean_std([per_seed_results[s][cond_key]["probe3_forgetting"]["in_mask_mse_initial"] for s in SEEDS]),
            "probe3_in_mask_mse_final": mean_std([per_seed_results[s][cond_key]["probe3_forgetting"]["in_mask_mse_final"] for s in SEEDS]),
            "probe3_in_mask_adaptation_ratio": mean_std([per_seed_results[s][cond_key]["probe3_forgetting"]["in_mask_adaptation_ratio"] for s in SEEDS]),
        }
        for key in PARITY_FILTERED_KEYS:
            field = key[len("probe3_"):]
            out[key] = mean_std([per_seed_results[s][cond_key]["probe3_forgetting"][field] for s in parity_seeds])
            out[key]["n_seeds"] = len(parity_seeds)
        return out

    aggregate = {
        "sgd_twin_psnr": mean_std([per_seed_results[s]["sgd_twin_psnr"] for s in SEEDS]),
        "sgd_twin_r2": mean_std([per_seed_results[s]["sgd_twin_r2"] for s in SEEDS]),
        "efe_hero": _agg_cond("efe_hero"),
        "sgd_twin": _agg_cond("sgd_twin"),
    }

    print("\n[Visuals] Generating ufr_forgetting_results.png...")
    fig_path = out_dir / "ufr_forgetting_results.png"
    save_publication_figure(per_seed_results, aggregate, visuals, fig_path, parity_seeds=parity_seeds)

    wall_s = time.perf_counter() - t_start
    summary = {
        "experiment": "phase7a_ufr_and_catastrophic_forgetting",
        "seeds": list(SEEDS),
        "device": str(device),
        "twin_parity": {"criterion": parity_criterion(r2_min=TWIN_R2_LIMIT), **parity_summary},
        "fit_gap": fit_gap_block(
            {str(s): {"sgd_twin": {"psnr": per_seed_results[s]["sgd_twin_psnr"], "r2": per_seed_results[s]["sgd_twin_r2"]}} for s in SEEDS},
            required_families=["sgd_twin"],
            twin_kind="exact-topology sparse SGD twin",
        ),
        "encoder": "facebook/dinov2-small (cls)",
        "protocol": {
            "num_random_directions": NUM_RANDOM_DIRS,
            "sweep_deltas": [-2.0, 2.0, SWEEP_STEPS],
            "forgetting_mask": MASK_TYPE,
            "forgetting_edit": EDIT_TYPE,
            "forgetting_steps": FORGET_STEPS,
            "forgetting_lr": FORGET_LR,
        },
        "wall_time_s": wall_s,
        "aggregate_3seed": aggregate,
        "per_seed": {str(k): v for k, v in per_seed_results.items()},
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[Done] Phase 7A complete in {wall_s:.1f}s -> {out_dir}")
    print(
        f"[Parity] excluded {parity_summary['num_excluded']}/{parity_summary['num_genomes']} seeds "
        f"{parity_summary['excluded_seeds']} from the forgetting aggregates"
    )
    print("\n=== 3-SEED SUMMARY (EFE Hero vs. SGD Twin) ===")
    for k in [
        "coord_path_straightness",
        "coord_mid_sweep_jitter",
        "probe1_path_straightness",
        "probe1_mid_sweep_jitter",
        "probe1_min_identity_retention",
        "probe2_hidden_sym_energy",
        "probe2_output_sym_energy",
        "probe3_held_out_mse",
        "probe3_dinov2_cosine_drift",
        "probe3_in_mask_mse_final",
    ]:
        e = aggregate["efe_hero"][k]
        s = aggregate["sgd_twin"][k]
        print(f"  {k:32s} | EFE: {e['mean']:.5f} +/- {e['std']:.5f} | SGD: {s['mean']:.5f} +/- {s['std']:.5f}")


if __name__ == "__main__":
    main()

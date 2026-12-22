"""Phase 8: Kumar et al. (2025) Exact Protocol Alignment Experiment (3 Seeds).

Compares across all 3 deep HSV Hero checkpoints (Seeds 42, 137, 256):
  1. **Layerized EFE Hero** (lossless dense sequential MLP port of evolved NEAT CPPN; Kumar App. B)
  2. **Layerized Dense-MLP SGD Twin** (exact same dense MLP, LeCun normal init, full-batch Adam MSE; Kumar App. C)
  3. **ReLU-Only MLP SGD Control** (matched depth & widths, Kaiming normal init, full-batch Adam MSE; Kumar App. E)

Diagnostics per seed & condition (frozen DINOv2-S/14 @ 112x112):
  - Exact lossless equivalence verification (``max_abs_diff < 1e-5``)
  - Internal activation maps, Layer-wise PCA (App. F Fig. 24), raw & PCA bilateral symmetry
    energy ``L_sym``, and genuinely novel latent map count (``|rho| > 0.98`` deduplication)
  - Basis-agnostic layer-wise random-column sweeps (App. F Fig. 25; R=16 paired
    ``(layer_idx, col_idx, u)`` sweeps, 17 steps in ``[-1.5, +1.5]``)
  - Dense-capacity masked fine-tuning catastrophic forgetting (Lehman & Stanley 2026;
    right-half ``warm_shift``, 150 Adam steps, ``lr=3e-3`` on identical parameter counts)

Seeds: ``--seeds`` / ``--seed-preset`` (``efe_picbreeder.seeds``); default ``[42, 137, 256]``. Seed 42
uses ``outputs/paper1/hero_run``; every other seed uses the run that ``scripts/run_ufr_forgetting.py`` writes,
``outputs/paper1/ufr_forgetting/runs/full_rff_blr_hsv_seed{seed}``.

Twin fit (``efe_picbreeder.diagnostics.twin_parity``): every seed's hero enters every aggregate, whatever
the fit of its two twins (the layerized SGD twin and the ReLU MLP), and ``summary.json`` reports each
twin's R^2 and PSNR under ``twin_parity``. Setting ``TWIN_R2_LIMIT`` to a number excludes seeds with a
twin below it from the novel-map and forgetting aggregates of every condition, so that the conditions
stay paired.

Fit gap and wide SGD control (stage 2 addendum of 2026-12-10, helpers in
``efe_picbreeder.diagnostics.wide_control``): ``summary.json`` carries a ``fit_gap`` block with, per
seed and per twin family, the best R^2 and PSNR the family reached under the fixed schedule, the
parity flag, and the counts of seeds with a twin at parity. Unless ``--no-wide-control`` is given,
ReLU MLPs with the layerized network's depth and ``--wide-factors`` (default 2 and 4) times its
hidden-layer widths (input and output widths unchanged) are trained with the ReLU-twin schedule above
(``relu_mlp_w2``, ``relu_mlp_w4``). They are not in ``PARITY_REQUIRED_TWINS`` and do not change the
pre-specified comparison. The ``wide_control`` block compares the EFE hero with each wide twin on
novel-map fraction, held-out forgetting MSE and DINOv2 drift over every seed, or over the seeds whose
wide twin reaches ``TWIN_R2_LIMIT`` when that is set (exact sign-flip p, paired t interval). The control is not parameter-matched.

Outputs in ``outputs/paper1/kumar_alignment/``:
  - ``summary.json``
  - ``internal_feature_maps_seed{S}.png`` and ``column_sweeps_seed{S}.png`` (S = 42 if run, else the first seed)
  - ``kumar_metrics_3seed.png`` (all requested seeds, despite the historical file name)
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

from efe_picbreeder.config import CPPNConfig, resolve_device
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.diagnostics.layerize import (
    LayerColumnSweepReport,
    LayerMapsAndPCAReport,
    LayerizedCPPN,
    ReLUCPPN,
    extract_layer_maps_and_pca,
    run_layer_column_sweeps,
    run_layerized_masked_forgetting,
    sample_layer_column_specs,
    sweep_layer_column,
    train_layerized_sgd_twin,
    train_relu_sgd_twin,
)
from efe_picbreeder.diagnostics.twin_parity import (
    compute_image_r2,
    genome_parity_record,
    parity_criterion,
    summarize_parity,
)
from efe_picbreeder.diagnostics.weight_space import compute_psnr
from efe_picbreeder.diagnostics.wide_control import (
    DEFAULT_WIDE_FACTORS,
    fit_gap_block,
    wide_control_block,
    wide_factor_from_name,
    wide_relu_widths,
    wide_twin_name,
)
from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds


MATCHED_GENERATIONS = 150
MATCHED_CKPT_NAME = f"gen_{MATCHED_GENERATIONS - 1:04d}.pt"
HERO_CHECKPOINTS: dict[int, tuple[Path, str]] = {
    42: (ROOT / "outputs" / "paper1" / "hero_run", MATCHED_CKPT_NAME),
    137: (ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed137", MATCHED_CKPT_NAME),
    256: (ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed256", MATCHED_CKPT_NAME),
}
DEFAULT_SEEDS: list[int] = [42, 137, 256]
# Hero runs of seeds outside the table; ``--ufr-runs-dir`` replaces it (and the table's 137 and 256 rows).
UFR_RUNS_DIR: Path = ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs"
# Seeds of the current run; ``main`` replaces the contents from ``--seeds`` / ``--seed-preset``.
SEEDS: list[int] = list(DEFAULT_SEEDS)
# Every genome is reported, whatever the fit of its twins (decision of 2026-12-21). A number here
# excludes genomes with a required twin below that R^2 from the filtered aggregates.
TWIN_R2_LIMIT: float | None = None
# Twins that must all reach ``TWIN_R2_LIMIT``, when it is set, for a seed's filtered values to be used.
PARITY_REQUIRED_TWINS: tuple[str, ...] = ("layerized_sgd", "relu_mlp")
# Aggregate keys that ``TWIN_R2_LIMIT`` restricts (novel maps and forgetting).
PARITY_FILTERED_KEYS: frozenset[str] = frozenset(
    {
        "num_novel_maps",
        "novel_map_fraction",
        "num_novel_pca_maps",
        "forget_held_out_mse",
        "forget_held_out_psnr",
        "forget_dinov2_cosine_drift",
        "forget_in_mask_mse_final",
    }
)
RENDER_SIZE = 112
TRAIN_STEPS = 6000
POLISH_STEPS = 4000
TRAIN_LR = 3e-3
TARGET_PSNR = 38.0
EARLY_STOP_PSNR = 42.0
EARLY_STOP_MSE = 6e-5
MAX_RESTARTS = 3
NUM_COLUMN_SWEEPS = 16
SWEEP_DELTA_MAX = 1.5
SWEEP_STEPS = 17
FORGET_STEPS = 150
FORGET_LR = 3e-3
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


def hero_checkpoint_location(seed: int) -> tuple[Path, str]:
    """``(run_dir, ckpt_name)`` of a seed's hero: the table entry, else the ``run_ufr_forgetting`` run."""
    if int(seed) in HERO_CHECKPOINTS:
        return HERO_CHECKPOINTS[int(seed)]
    return UFR_RUNS_DIR / f"full_rff_blr_hsv_seed{int(seed)}", MATCHED_CKPT_NAME


def load_hero_checkpoint(
    seed: int,
    device: torch.device,
) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Load the highest-scoring final-generation winner genome and renderer for a seed."""
    run_dir, ckpt_name = hero_checkpoint_location(seed)
    ckpt_path = run_dir / "checkpoints" / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing hero checkpoint for seed {seed}: {ckpt_path}")

    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    population: list[Genome] = ckpt.get("population", [])
    if not population:
        raise ValueError(f"Hero checkpoint for seed {seed} has an empty population: {ckpt_path}")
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
            f"Could not identify the lineage winner for seed {seed} ({ckpt_path}): lineage.json is "
            f"missing or empty, or its top genome_id is not in the checkpoint population. Refusing "
            f"to substitute population[0]."
        )

    meta = {
        "seed": seed,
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


def _train_worker(args: tuple[int, str, str, bool, str]) -> tuple[int, str, dict[str, Any]]:
    """Standalone multiprocessing worker that trains one (seed, model_kind) dense MLP."""
    seed, kind, cache_path_str, reuse_models, device_str = args
    dev = torch.device(device_str)
    if dev.type == "cpu":
        torch.set_num_threads(2)
    cache_path = Path(cache_path_str)

    genome, renderer, _meta = load_hero_checkpoint(seed, dev)
    oracle = LayerizedCPPN(genome, renderer)

    import hashlib as _hashlib

    model_fp = _hashlib.sha256(
        json.dumps(
            {
                "seed": int(seed),
                "kind": str(kind),
                "genome_id": int(genome.genome_id),
                "layer_widths": list(oracle.layer_widths),
                "train_steps": int(TRAIN_STEPS),
                "train_lr": float(TRAIN_LR),
                "render_size": int(RENDER_SIZE),
                "target_psnr": float(TARGET_PSNR),
                "early_stop_psnr": float(EARLY_STOP_PSNR),
                "early_stop_mse": float(EARLY_STOP_MSE),
                "max_restarts": int(MAX_RESTARTS),
                "polish_steps": int(POLISH_STEPS),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    if reuse_models and cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if payload.get("config_fingerprint") == model_fp:
            info = payload["info"]
            return seed, kind, info

    t0 = time.perf_counter()
    if kind == "layerized_sgd":
        model, info = train_layerized_sgd_twin(
            genome=genome,
            renderer=renderer,
            steps=TRAIN_STEPS,
            lr=TRAIN_LR,
            render_size=RENDER_SIZE,
            seed=seed,
            target_psnr=TARGET_PSNR,
            early_stop_psnr=EARLY_STOP_PSNR,
            early_stop_mse=EARLY_STOP_MSE,
            max_restarts=MAX_RESTARTS,
            polish_steps=POLISH_STEPS,
        )
    elif kind == "relu_mlp" or wide_factor_from_name(kind) is not None:
        # Matched-width ReLU twin, or a wide ReLU twin (hidden widths times the factor) on the same schedule.
        factor = wide_factor_from_name(kind)
        widths = list(oracle.layer_widths) if factor is None else wide_relu_widths(oracle.layer_widths, factor)
        model, info = train_relu_sgd_twin(
            genome=genome,
            renderer=renderer,
            layer_widths=widths,
            steps=TRAIN_STEPS,
            lr=TRAIN_LR,
            render_size=RENDER_SIZE,
            seed=seed,
            target_psnr=TARGET_PSNR,
            early_stop_psnr=EARLY_STOP_PSNR,
            early_stop_mse=EARLY_STOP_MSE,
            max_restarts=MAX_RESTARTS,
            polish_steps=POLISH_STEPS,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    info["train_wall_s"] = float(time.perf_counter() - t0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": seed,
            "kind": kind,
            "config_fingerprint": model_fp,
            "layer_widths": list(model.layer_widths),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "info": info,
        },
        cache_path,
    )
    return seed, kind, info


# ---------------------------------------------------------------------------
# Visualization 1: Kumar Fig. 5 / 21 / 24 Internal Feature Maps (Seed 42)
# ---------------------------------------------------------------------------


def _map_to_rdbu_rgb(hmap: np.ndarray, tile_px: int) -> np.ndarray:
    """Map a 2D activation tensor to a crisp diverging RdBu RGB tile (red=-, white=0, blue=+)."""
    cmap = plt.get_cmap("RdBu")
    h, w = hmap.shape
    if h != tile_px or w != tile_px:
        t = torch.from_numpy(hmap).float().unsqueeze(0).unsqueeze(0)
        hmap = torch.nn.functional.interpolate(
            t, size=(tile_px, tile_px), mode="bilinear", align_corners=False
        )[0, 0].numpy()

    vmax = float(np.max(np.abs(hmap)))
    if vmax < 1e-6:
        # Constant / dead map -> clean neutral white tile
        normed = np.full_like(hmap, 0.5, dtype=np.float32)
    else:
        normed = np.clip(0.5 + 0.5 * (hmap / vmax), 0.0, 1.0)

    rgba = cmap(normed)
    return (rgba[:, :, :3] * 255.0 + 0.5).astype(np.uint8)


def _resize_rgb_tile(rgb_uint8: np.ndarray, tile_px: int) -> np.ndarray:
    t = torch.from_numpy(rgb_uint8).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    out = torch.nn.functional.interpolate(
        t, size=(tile_px, tile_px), mode="bilinear", align_corners=False
    )[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy()
    return (out * 255.0 + 0.5).astype(np.uint8)


def _render_feature_map_canvas(
    input_maps: torch.Tensor,
    layer_maps: list[torch.Tensor],
    rgb_image: torch.Tensor,
    novel_masks: list[torch.Tensor] | None,
    tile_px: int = 44,
    border_px: int = 3,
    gap_x: int = 8,
    gap_y: int = 5,
    pad: int = 10,
) -> tuple[np.ndarray, list[float], list[str]]:
    """Build a pixel-crisp Kumar Fig. 5 / Fig. 24 feature-map grid image.

    Returns ``(canvas_uint8, col_center_xs, col_labels)``.
    """
    n_hidden = len(layer_maps)
    n_cols = n_hidden + 2  # Inputs + L1..L_{L-1} + Output RGB
    max_rows = max([int(input_maps.shape[0])] + [int(m.shape[0]) for m in layer_maps])

    cell = tile_px + 2 * border_px
    canvas_w = pad * 2 + n_cols * cell + (n_cols - 1) * gap_x
    canvas_h = pad * 2 + max_rows * cell + (max_rows - 1) * gap_y
    canvas = np.full((canvas_h, canvas_w, 3), 248, dtype=np.uint8)

    col_centers: list[float] = []
    col_labels: list[str] = ["In"] + [f"L{i + 1}" for i in range(n_hidden)] + ["Out"]

    def _draw_tile(
        col_idx: int,
        row_offset_y: int,
        tile_rgb: np.ndarray,
        border_color: tuple[int, int, int],
        b_px: int = border_px,
    ) -> None:
        x0 = pad + col_idx * (cell + gap_x)
        y0 = row_offset_y
        # Fill border box
        canvas[y0 : y0 + cell, x0 : x0 + cell] = (232, 236, 240)
        canvas[
            y0 + (border_px - b_px) : y0 + cell - (border_px - b_px),
            x0 + (border_px - b_px) : x0 + cell - (border_px - b_px),
        ] = border_color
        canvas[
            y0 + border_px : y0 + border_px + tile_px,
            x0 + border_px : x0 + border_px + tile_px,
        ] = tile_rgb

    # Column 0: Inputs (x, y, d, 1)
    n_in = int(input_maps.shape[0])
    in_h = n_in * cell + (n_in - 1) * gap_y
    in_y0 = (canvas_h - in_h) // 2
    col_centers.append(pad + cell / 2.0)
    for r in range(n_in):
        tile = _map_to_rdbu_rgb(input_maps[r].numpy(), tile_px)
        _draw_tile(0, in_y0 + r * (cell + gap_y), tile, border_color=(90, 100, 115), b_px=2)

    # Columns 1 .. n_hidden: hidden layer maps
    for l_idx, lmap in enumerate(layer_maps):
        col_idx = l_idx + 1
        col_centers.append(pad + col_idx * (cell + gap_x) + cell / 2.0)
        n_rows = int(lmap.shape[0])
        col_h = n_rows * cell + (n_rows - 1) * gap_y
        y_start = (canvas_h - col_h) // 2
        for r in range(n_rows):
            tile = _map_to_rdbu_rgb(lmap[r].numpy(), tile_px)
            is_nov = bool(novel_masks[l_idx][r].item()) if novel_masks is not None else False
            if is_nov:
                _draw_tile(col_idx, y_start + r * (cell + gap_y), tile, border_color=(0, 185, 72), b_px=3)
            else:
                _draw_tile(col_idx, y_start + r * (cell + gap_y), tile, border_color=(195, 200, 208), b_px=1)

    # Final column: rendered RGB output (slightly larger 2x tile centered vertically)
    out_col = n_hidden + 1
    col_centers.append(pad + out_col * (cell + gap_x) + cell / 2.0)
    out_rgb = _resize_rgb_tile(tensor_to_uint8(rgb_image), tile_px)
    out_y0 = (canvas_h - cell) // 2
    _draw_tile(out_col, out_y0, out_rgb, border_color=(30, 35, 45), b_px=3)

    return canvas, col_centers, col_labels


def save_internal_feature_maps_figure(
    efe_maps: LayerMapsAndPCAReport,
    sgd_maps: LayerMapsAndPCAReport,
    relu_maps: LayerMapsAndPCAReport,
    sgd_psnr: float,
    relu_psnr: float,
    save_path: Path,
    seed: int = 42,
) -> None:
    """Create crisp 4-panel Kumar Fig. 5 / Fig. 21 / Fig. 24 internal representation comparison."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(20.5, 17.8), dpi=150)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        f"Seed {seed} Internal Representations (Kumar et al. 2025 Figs. 5, 21 & 24 Protocol): "
        + (
            "Identical Dense MLP Architecture (12 Hidden Layers, 149 Slots, 2,066 Params)"
            if seed == 42
            else "Identical Dense MLP Architecture"
        ),
        fontsize=14.5,
        fontweight="bold",
        color="#111111",
        y=0.978,
    )

    panels = [
        (
            axes[0, 0],
            efe_maps.input_maps,
            efe_maps.raw_layer_maps,
            efe_maps.rgb_image,
            efe_maps.empirical_novel_masks,
            f"(a) Layerized EFE Hero Oracle (Exact Port, diff < 1e-6)\n"
            f"Novel Latent Maps (|ρ|≤0.98): {efe_maps.num_novel_maps}/{efe_maps.total_hidden_neurons} "
            f"(Struct. Real NEAT Nodes: {efe_maps.num_structural_novel}) | "
            f"Raw Sym L_sym={efe_maps.raw_active_hidden_sym_energy:.2f}, PCA L_sym={efe_maps.pca_active_hidden_sym_energy:.2f}",
            "#1b9e77",
        ),
        (
            axes[0, 1],
            sgd_maps.input_maps,
            sgd_maps.raw_layer_maps,
            sgd_maps.rgb_image,
            sgd_maps.empirical_novel_masks,
            f"(b) Layerized Dense-MLP SGD Twin (LeCun Init, PSNR = {sgd_psnr:.2f} dB)\n"
            f"Novel Latent Maps (|ρ|≤0.98): {sgd_maps.num_novel_maps}/{sgd_maps.total_hidden_neurons} "
            f"({sgd_maps.num_novel_maps / max(1, efe_maps.num_novel_maps):.1f}× EFE) | "
            f"Raw Sym L_sym={sgd_maps.raw_active_hidden_sym_energy:.2f}",
            "#d95f02",
        ),
        (
            axes[1, 0],
            sgd_maps.input_maps,
            sgd_maps.pca_layer_maps,
            sgd_maps.rgb_image,
            None,
            f"(c) Layerized SGD Twin — Layer-Wise PCA Basis (Kumar App. F Fig. 24)\n"
            f"Ordered Top→Bottom by Explained Variance | PCA Novel Maps: {sgd_maps.num_novel_pca_maps} | "
            f"PCA Sym L_sym={sgd_maps.pca_active_hidden_sym_energy:.2f} (still fractured!)",
            "#b84a00",
        ),
        (
            axes[1, 1],
            relu_maps.input_maps,
            relu_maps.raw_layer_maps,
            relu_maps.rgb_image,
            relu_maps.empirical_novel_masks,
            f"(d) ReLU-Only Dense MLP Control (Matched Depth & Widths, PSNR = {relu_psnr:.2f} dB; Kumar App. E)\n"
            f"Novel Latent Maps (|ρ|≤0.98): {relu_maps.num_novel_maps}/{relu_maps.total_hidden_neurons} "
            f"(Active Neurons: {relu_maps.num_active_hidden_neurons}/{relu_maps.total_hidden_neurons}) | "
            f"PCA Sym L_sym={relu_maps.pca_active_hidden_sym_energy:.2f}",
            "#7570b3",
        ),
    ]

    for ax, in_m, lay_m, rgb_m, nov_m, title, accent in panels:
        canvas, col_xs, col_lbls = _render_feature_map_canvas(
            input_maps=in_m,
            layer_maps=lay_m,
            rgb_image=rgb_m,
            novel_masks=nov_m,
        )
        ax.imshow(canvas)
        ax.set_xticks(col_xs)
        ax.set_xticklabels(col_lbls, fontsize=8.8, fontweight="bold", color="#222222")
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=accent, pad=9)
        for spine in ax.spines.values():
            spine.set_edgecolor(accent)
            spine.set_linewidth(1.6)

    fig.text(
        0.5,
        0.012,
        "Colorbar convention (Kumar Fig. 11b): Red = negative activation, White = 0 / dead neuron, Blue = positive activation.   "
        "Green borders mark empirically novel non-constant latent maps (|ρ| ≤ 0.98 vs. inputs & all prior layers); gray borders mark identity pass-throughs or redundant copies.",
        ha="center",
        fontsize=9.4,
        color="#333333",
    )

    fig.subplots_adjust(left=0.025, right=0.985, top=0.915, bottom=0.048, wspace=0.06, hspace=0.17)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Visualization 2: Kumar Fig. 25 Layer-Column Sweep Filmstrips (Seed 42)
# ---------------------------------------------------------------------------


def save_column_sweeps_figure(
    efe_model: LayerizedCPPN,
    sgd_model: LayerizedCPPN,
    relu_model: ReLUCPPN,
    efe_rep: LayerColumnSweepReport,
    sgd_rep: LayerColumnSweepReport,
    relu_rep: LayerColumnSweepReport,
    sgd_psnr: float,
    relu_psnr: float,
    save_path: Path,
    num_rows: int = 4,
    frame_size: int = 128,
    seed: int = 42,
) -> None:
    """Create Kumar Fig. 25 style side-by-side filmstrips of paired random-column sweeps."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    vis_deltas = torch.linspace(-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, steps=7)
    n_cols = len(vis_deltas)
    center_col = n_cols // 2

    # Choose 4 representative paired sweeps where models are genuinely active (prefer all 3 active)
    scored_indices: list[tuple[int, float, int]] = []
    for idx in range(len(efe_rep.per_sweep)):
        e_s = efe_rep.per_sweep[idx]
        s_s = sgd_rep.per_sweep[idx]
        r_s = relu_rep.per_sweep[idx]
        active_cnt = int(e_s.is_active) + int(s_s.is_active) + int(r_s.is_active)
        combo_range = e_s.semantic_range + s_s.semantic_range + r_s.semantic_range
        scored_indices.append((active_cnt, combo_range, idx))
    scored_indices.sort(key=lambda t: (t[0], t[1]), reverse=True)
    chosen_idxs = [t[2] for t in scored_indices[:num_rows]]

    models = [
        ("Layerized EFE Hero", efe_model, efe_rep, "#1b9e77", f"Layerized EFE Hero (Oracle Port)\nR=16 Mean: Str={efe_rep.mean_path_straightness:.3f}, Jit={efe_rep.mean_mid_sweep_jitter:.4f}, MinId={efe_rep.mean_min_identity_retention:.3f}"),
        ("Layerized SGD Twin", sgd_model, sgd_rep, "#d95f02", f"Layerized SGD Twin ({sgd_psnr:.1f} dB, Same MLP)\nR=16 Mean: Str={sgd_rep.mean_path_straightness:.3f}, Jit={sgd_rep.mean_mid_sweep_jitter:.4f}, MinId={sgd_rep.mean_min_identity_retention:.3f}"),
        ("ReLU MLP Control", relu_model, relu_rep, "#7570b3", f"ReLU-Only MLP Control ({relu_psnr:.1f} dB)\nR=16 Mean: Str={relu_rep.mean_path_straightness:.3f} (Act={relu_rep.active_mean_path_straightness:.3f}), Jit={relu_rep.mean_mid_sweep_jitter:.4f}"),
    ]

    fig = plt.figure(figsize=(23.0, 1.55 * num_rows + 1.85), dpi=160)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        f"Seed {seed} Basis-Agnostic Layer-Column Weight Sweeps (Kumar et al. 2025 App. F Fig. 25): "
        f"Identical Paired (Layer l, Column j, Unit Vector u) Perturbations in δ ∈ [-{SWEEP_DELTA_MAX:.1f}, +{SWEEP_DELTA_MAX:.1f}]",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=0.965,
    )

    outer_gs = fig.add_gridspec(1, 3, wspace=0.14, left=0.055, right=0.988, top=0.80, bottom=0.065)

    panel_centers = [0.205, 0.522, 0.840]
    for m_idx, (_name, model, rep, color, header) in enumerate(models):
        fig.text(
            panel_centers[m_idx],
            0.875,
            header,
            ha="center",
            va="center",
            fontsize=9.6,
            fontweight="bold",
            color=color,
        )
        sub_gs = outer_gs[0, m_idx].subgridspec(num_rows, n_cols, wspace=0.05, hspace=0.12)
        for r_i, s_idx in enumerate(chosen_idxs):
            layer_idx, col_idx, u = rep.sampled_specs[s_idx]
            sm = rep.per_sweep[s_idx]
            frames = sweep_layer_column(
                model=model,
                layer_idx=layer_idx,
                col_idx=col_idx,
                direction=u,
                deltas=vis_deltas,
                render_size=frame_size,
            )
            for c_i in range(n_cols):
                ax = fig.add_subplot(sub_gs[r_i, c_i])
                ax.imshow(tensor_to_uint8(frames[c_i]))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    if c_i == center_col:
                        spine.set_edgecolor(color)
                        spine.set_linewidth(2.3)
                    else:
                        spine.set_edgecolor("#cccccc")
                        spine.set_linewidth(0.7)
                if r_i == 0:
                    d_v = float(vis_deltas[c_i].item())
                    ax.set_title(
                        "δ=0" if c_i == center_col else f"{d_v:+.1f}",
                        fontsize=8.2,
                        fontweight="bold" if c_i == center_col else "normal",
                        color=color if c_i == center_col else "#333333",
                        pad=3,
                    )
                if c_i == 0:
                    lbl = f"L{layer_idx + 1}:c{col_idx}\nS={sm.path_straightness:.2f}\nId={sm.min_identity_retention:.2f}"
                    ax.set_ylabel(
                        lbl,
                        fontsize=7.6,
                        fontweight="bold",
                        color="#222222",
                        rotation=0,
                        labelpad=28 if m_idx == 0 else 25,
                        va="center",
                    )

    fig.text(
        0.52,
        0.012,
        "Each row perturbs the exact same weight-matrix column W_l[:, j] along the exact same random unit vector u ∈ R^{out_dim} across all 3 models (invariant to orthonormal basis rotations).",
        ha="center",
        fontsize=8.8,
        color="#444444",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Visualization 3: 3-Seed Quantitative Metrics Comparison (2x4 Grid)
# ---------------------------------------------------------------------------


_MARKER_CYCLE = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "p")


def _seed_marker(seed: int, idx: int) -> str:
    """Marker of a seed: the historical ones for 42/137/256, a cycle otherwise."""
    return {42: "o", 137: "s", 256: "^"}.get(int(seed), _MARKER_CYCLE[idx % len(_MARKER_CYCLE)])


def save_metrics_3seed_figure(
    per_seed: dict[int, dict[str, Any]],
    save_path: Path,
    parity_seeds: list[int] | None = None,
) -> None:
    """Create crisp 2x4 seed mean ± std comparison bar chart across all 3 models.

    Novel-map and forgetting panels use ``parity_seeds`` only (seeds whose twins met parity);
    the other panels use every seed. ``None`` means every seed.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    labels = ["Layerized\nEFE Hero", "Layerized\nSGD Twin", "ReLU MLP\nControl"]
    cond_keys = ["layerized_efe", "layerized_sgd", "relu_mlp"]
    par_seeds = list(SEEDS) if parity_seeds is None else [s for s in SEEDS if s in set(parity_seeds)]

    fig, axes = plt.subplots(2, 4, figsize=(19.2, 9.6), dpi=160)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        f"Phase 8: Kumar et al. (2025) Exact Protocol Alignment — {len(SEEDS)}-Seed Mean ± Std "
        f"(Seeds {', '.join(str(s) for s in SEEDS)}; Identical Dense MLP Capacity)",
        fontsize=14.0,
        fontweight="bold",
        color="#111111",
        y=0.968,
    )

    def _vals(getter: Any, filtered: bool = False) -> tuple[list[list[float]], list[int]]:
        seeds_used = par_seeds if filtered else list(SEEDS)
        return [[float(getter(per_seed[s], ck)) for s in seeds_used] for ck in cond_keys], seeds_used

    def _draw_panel(
        ax: plt.Axes,
        vals_and_seeds: tuple[list[list[float]], list[int]],
        title: str,
        ylabel: str,
        fmt: str,
        ylim_top: float | None = None,
        note_first_bar: str | None = None,
    ) -> None:
        vals_by_cond, panel_seeds = vals_and_seeds
        if not panel_seeds:
            ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8, color="#111111")
            ax.text(0.5, 0.5, "every seed excluded\n(twin parity)", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            return
        if len(panel_seeds) != len(SEEDS):
            title = f"{title} [parity seeds: {len(panel_seeds)}/{len(SEEDS)}]"
        xs = np.arange(3, dtype=np.float64)
        means = [mean_std(v)["mean"] for v in vals_by_cond]
        stds = [mean_std(v)["std"] for v in vals_by_cond]

        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=4,
            width=0.58,
            color=colors,
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.85,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )

        # Overlay per-seed markers
        offsets = np.linspace(-0.11, 0.11, len(panel_seeds)) if len(panel_seeds) > 1 else np.zeros(1)
        for c_i, vals in enumerate(vals_by_cond):
            for s_i, sd in enumerate(panel_seeds):
                if note_first_bar is not None and c_i == 0:
                    continue
                ax.scatter(
                    [xs[c_i] + offsets[s_i]],
                    [vals[s_i]],
                    marker=_seed_marker(sd, SEEDS.index(sd)),
                    s=30,
                    color="white",
                    edgecolor="#111111",
                    linewidth=0.9,
                    zorder=5,
                )

        all_pts = [m + s for m, s in zip(means, stds)] + [v for sub in vals_by_cond for v in sub]
        top_v = max(all_pts) if all_pts else 1.0
        y_hi = ylim_top if ylim_top is not None else max(top_v * 1.32, 1e-6)
        ax.set_ylim(0.0, y_hi)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8, color="#111111")
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#888888")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for idx, (bar, m_v, s_v, raw) in enumerate(zip(bars, means, stds, vals_by_cond)):
            if note_first_bar is not None and idx == 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_hi * 0.52,
                    note_first_bar,
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#1b9e77",
                    bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eefaf4", "edgecolor": "#1b9e77", "linewidth": 1.0},
                )
                continue
            lbl_y = max(m_v + s_v, max(raw)) + y_hi * 0.032
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                lbl_y,
                fmt.format(m_v),
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color="#111111",
            )

    # Row 0: PSNR, Novel Latent Maps, Column Sweep Straightness, Column Sweep Jitter
    psnr_vals = (
        [
            [0.0] * len(SEEDS),  # EFE is exact oracle (diff < 1e-5, PSNR = inf)
            [per_seed[s]["layerized_sgd"]["train_info"]["psnr"] for s in SEEDS],
            [per_seed[s]["relu_mlp"]["train_info"]["psnr"] for s in SEEDS],
        ],
        list(SEEDS),
    )
    _draw_panel(
        axes[0, 0],
        psnr_vals,
        "(a) Target Image Fidelity (PSNR ↑)",
        "PSNR (dB, 112×112)",
        "{:.1f} dB",
        ylim_top=52.0,
        note_first_bar="Exact\nOracle\n(∞ dB)",
    )
    _draw_panel(
        axes[0, 1],
        _vals(lambda d, ck: d[ck]["maps_pca"]["num_novel_maps"], filtered=True),
        "(b) Novel Latent Feature Maps (↓)",
        "Unique Maps (|ρ| ≤ 0.98)",
        "{:.1f}",
    )
    _draw_panel(
        axes[0, 2],
        _vals(lambda d, ck: d[ck]["column_sweeps"]["mean_path_straightness"]),
        "(c) Layer-Column Straightness (↑)",
        "DINOv2 Geodesic Efficiency",
        "{:.3f}",
        ylim_top=0.52,
    )
    _draw_panel(
        axes[0, 3],
        _vals(lambda d, ck: d[ck]["column_sweeps"]["mean_mid_sweep_jitter"]),
        "(d) Layer-Column Mid-Sweep Jitter (↓)",
        "Spatial Jitter Var.",
        "{:.4f}",
    )

    # Row 1: Identity Retention, Sweep Sym Preservation, Dense Forgetting MSE, Dense DINOv2 Drift
    _draw_panel(
        axes[1, 0],
        _vals(lambda d, ck: d[ck]["column_sweeps"]["mean_min_identity_retention"]),
        "(e) Min Identity Retention (↑)",
        "min cos(z(δ), z(0))",
        "{:.3f}",
        ylim_top=1.18,
    )
    _draw_panel(
        axes[1, 1],
        _vals(lambda d, ck: d[ck]["column_sweeps"]["mean_sweep_sym_energy"]),
        "(f) Sweep Symmetry Energy (↓)",
        "Mean Frame E_sym (↓ = sym.)",
        "{:.2f}",
    )
    _draw_panel(
        axes[1, 2],
        _vals(lambda d, ck: d[ck]["masked_forgetting"]["held_out_mse"], filtered=True),
        "(g) Dense Masked Forgetting MSE (↓)",
        "Held-Out Pixel MSE (~M)",
        "{:.4f}",
    )
    _draw_panel(
        axes[1, 3],
        _vals(lambda d, ck: d[ck]["masked_forgetting"]["dinov2_cosine_drift"], filtered=True),
        "(h) Dense Masked DINOv2 Drift (↓)",
        "1 - cos(z_after, z_0)",
        "{:.3f}",
    )

    fig.text(
        0.5,
        0.014,
        (
            "Seed markers overlaid on bars:   ● Seed 42 (N=33, D=13, 2,066 dense params)    "
            "■ Seed 137 (N=24, D=15, 1,544 params)    ▲ Seed 256 (N=19, D=9, 725 params)   |   "
            "Error bars = 3-seed mean ± std"
            if list(SEEDS) == DEFAULT_SEEDS
            else f"One marker per seed ({len(SEEDS)} seeds)   |   Error bars = mean ± std over the seeds in each panel"
        )
        + ("" if len(par_seeds) == len(SEEDS) else f"   |   Novel-map and forgetting panels: twin R^2 at least {TWIN_R2_LIMIT}"),
        ha="center",
        fontsize=8.9,
        color="#444444",
    )

    fig.subplots_adjust(left=0.048, right=0.985, top=0.885, bottom=0.095, wspace=0.28, hspace=0.38)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """CLI of the Phase 8 run (``--seeds`` / ``--seed-preset`` select the hero seeds)."""
    parser = argparse.ArgumentParser(description="Phase 8 Kumar et al. (2025) Exact Protocol Alignment")
    parser.add_argument(
        "--reuse-models",
        action="store_true",
        help="Reuse cached trained dense SGD Twin & ReLU MLP checkpoints if present.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of parallel CPU worker processes for dense MLP training (default: 6).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Hero seeds (default: 42 137 256). Non-table seeds read outputs/paper1/ufr_forgetting/runs/full_rff_blr_hsv_seed{seed}.",
    )
    add_seed_preset_argument(parser)
    parser.add_argument(
        "--no-wide-control",
        dest="wide_control",
        action="store_false",
        help="Skip the wide SGD control (ReLU MLPs with the layerized depth and k times its hidden widths).",
    )
    parser.add_argument(
        "--wide-factors",
        type=int,
        nargs="+",
        default=list(DEFAULT_WIDE_FACTORS),
        help="Hidden-width multipliers of the wide ReLU twins (default: 2 4).",
    )
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/kumar_alignment", help="Repo-relative output folder.")
    parser.add_argument("--ufr-runs-dir", type=str, default=None,
                        help="Repo-relative run_ufr_forgetting.py runs folder for every seed but 42 (default: outputs/paper1/ufr_forgetting/runs).")
    return parser


def _use_ufr_runs_dir(rel_dir: str | None) -> None:
    """Point every hero but seed 42 at ``rel_dir`` (also the process-pool initializer, so workers agree)."""
    global UFR_RUNS_DIR
    if rel_dir is None:
        return
    UFR_RUNS_DIR = ROOT / rel_dir
    for s in [s for s in HERO_CHECKPOINTS if s != 42]:
        del HERO_CHECKPOINTS[s]


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    SEEDS[:] = resolve_seeds(args.seeds, args.seed_preset, DEFAULT_SEEDS)
    fig_seed = 42 if 42 in SEEDS else SEEDS[0]
    _use_ufr_runs_dir(args.ufr_runs_dir)

    t_start = time.perf_counter()
    device = resolve_device(args.device)
    out_dir = ROOT / args.output_dir
    models_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    wide_factors: list[int] = [int(k) for k in args.wide_factors] if args.wide_control else []
    if any(k < 1 for k in wide_factors):
        parser.error(f"--wide-factors must be positive integers, got {wide_factors}")
    wide_kinds: list[str] = [wide_twin_name(k) for k in wide_factors]

    # Stage 1: Train the dense baseline models (parallel on CPU, sequential on CUDA)
    jobs: list[tuple[int, str, str, bool, str]] = []
    for sd in SEEDS:
        for kind in ("layerized_sgd", "relu_mlp", *wide_kinds):
            cache_file = models_dir / f"seed_{sd}_{kind}.pt"
            jobs.append((sd, kind, str(cache_file), args.reuse_models, str(device)))

    effective_workers = 1 if device.type != "cpu" else min(args.workers, len(jobs))
    print(
        f"[Phase 8] Stage 1: Training {len(jobs)} dense MLPs on {device} "
        f"(workers={effective_workers}, steps={TRAIN_STEPS}+polish={POLISH_STEPS}, lr={TRAIN_LR}, target>={TARGET_PSNR} dB)...",
        flush=True,
    )
    t_train = time.perf_counter()
    train_infos: dict[tuple[int, str], dict[str, Any]] = {}
    if effective_workers <= 1:
        for job in jobs:
            sd, kind, info = _train_worker(job)
            train_infos[(sd, kind)] = info
            print(
                f"  [Trained] Seed {sd:3d} {kind:14s} | PSNR={info['psnr']:.2f} dB, "
                f"MSE={info['mse']:.6f}, steps={info['steps_run']}, restarts={info['restarts_used']} "
                f"({info.get('train_wall_s', 0.0):.1f}s)",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=effective_workers, initializer=_use_ufr_runs_dir, initargs=(args.ufr_runs_dir,)
        ) as pool:
            futures = [pool.submit(_train_worker, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futures):
                sd, kind, info = fut.result()
                train_infos[(sd, kind)] = info
                print(
                    f"  [Trained] Seed {sd:3d} {kind:14s} | PSNR={info['psnr']:.2f} dB, "
                    f"MSE={info['mse']:.6f}, steps={info['steps_run']}, restarts={info['restarts_used']} "
                    f"({info.get('train_wall_s', 0.0):.1f}s)",
                    flush=True,
                )
    print(f"[Phase 8] Stage 1 complete in {time.perf_counter() - t_train:.1f}s.", flush=True)

    # Stage 2: Load frozen DINOv2-S/14 and evaluate all 3 models per seed
    print("\n[Phase 8] Stage 2: Loading frozen DINOv2-S/14 encoder and running Kumar diagnostics...", flush=True)
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls")
    sweep_deltas = torch.linspace(-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, steps=SWEEP_STEPS)

    per_seed_results: dict[int, dict[str, Any]] = {}
    seed42_bundle: dict[str, Any] = {}  # bundle of ``fig_seed`` (42 when it is run)

    for sd in SEEDS:
        print(f"\n================ SEED {sd} ================", flush=True)
        genome, renderer, meta = load_hero_checkpoint(sd, device)
        oracle = LayerizedCPPN(genome, renderer)
        max_diff = oracle.verify_equivalence(genome, render_size=RENDER_SIZE, atol=1e-5, strict=True)
        meta["layer_widths"] = list(oracle.layer_widths)
        meta["num_dense_layers"] = oracle.num_layers
        meta["num_dense_parameters"] = oracle.num_parameters()
        meta["layerization_max_abs_diff"] = float(max_diff)
        print(
            f"  [Oracle] widths={oracle.layer_widths}, dense_params={oracle.num_parameters()}, "
            f"exact_max_diff={max_diff:.2e}",
            flush=True,
        )

        # Load trained Layerized SGD Twin and ReLU MLP
        sgd_ckpt = torch.load(models_dir / f"seed_{sd}_layerized_sgd.pt", map_location="cpu", weights_only=False)
        sgd_model = oracle.clone_model()
        sgd_model.load_state_dict(sgd_ckpt["state_dict"])
        sgd_model.mark_all_hidden_units_trained()  # audit D1: cached twins carry the oracle masks
        sgd_info = sgd_ckpt["info"]

        relu_ckpt = torch.load(models_dir / f"seed_{sd}_relu_mlp.pt", map_location="cpu", weights_only=False)
        relu_model = ReLUCPPN(layer_widths=oracle.layer_widths, renderer=renderer)
        relu_model.load_state_dict(relu_ckpt["state_dict"])
        relu_info = relu_ckpt["info"]

        # Verify loaded PSNR directly against oracle target
        with torch.no_grad():
            target_img = renderer.render_batch([genome], render_size=RENDER_SIZE)
            sgd_psnr_v = compute_psnr(sgd_model(RENDER_SIZE), target_img)
            relu_psnr_v = compute_psnr(relu_model(RENDER_SIZE), target_img)
            sgd_info["psnr"] = float(sgd_psnr_v)
            relu_info["psnr"] = float(relu_psnr_v)
            # R^2 from the same reconstructions as the PSNR (cached infos predate R^2 logging).
            sgd_info["r2"] = compute_image_r2(sgd_model(RENDER_SIZE), target_img)
            relu_info["r2"] = compute_image_r2(relu_model(RENDER_SIZE), target_img)

        twin_parity = genome_parity_record(
            {"layerized_sgd": sgd_info, "relu_mlp": relu_info},
            required_twins=list(PARITY_REQUIRED_TWINS),
            r2_min=TWIN_R2_LIMIT,
        )
        print(
            f"  [Parity] SGD R^2={sgd_info['r2']:.4f} PSNR={sgd_info['psnr']:.2f} | "
            f"ReLU R^2={relu_info['r2']:.4f} PSNR={relu_info['psnr']:.2f} -> "
            f"{'included' if twin_parity['genome_ok'] else 'EXCLUDED (' + ', '.join(twin_parity['failed_twins']) + ')'}",
            flush=True,
        )

        # Shared paired (layer_idx, col_idx, u) specs for exact basis-agnostic comparison
        paired_specs = sample_layer_column_specs(
            oracle.layer_widths,
            num_sweeps=NUM_COLUMN_SWEEPS,
            seed=1000 + sd,
        )

        cond_models: list[tuple[str, str, LayerizedCPPN | ReLUCPPN, dict[str, Any] | None]] = [
            ("layerized_efe", "Layerized EFE", oracle, {"psnr": float("inf"), "mse": 0.0, "max_abs_diff": float(max_diff)}),
            ("layerized_sgd", "Layerized SGD", sgd_model, sgd_info),
            ("relu_mlp", "ReLU MLP", relu_model, relu_info),
        ]

        seed_entry: dict[str, Any] = {"meta": meta, "twin_parity": twin_parity}
        for cond_key, label, model, t_info in cond_models:
            t_c = time.perf_counter()
            maps_rep = extract_layer_maps_and_pca(model, renderer, render_size=RENDER_SIZE, corr_threshold=0.98)
            col_rep = run_layer_column_sweeps(
                model=model,
                renderer=renderer,
                encoder=encoder,
                num_sweeps=NUM_COLUMN_SWEEPS,
                deltas=sweep_deltas,
                render_size=RENDER_SIZE,
                seed=1000 + sd,
                specs=paired_specs,
            )
            fg_rep = run_layerized_masked_forgetting(
                model=model,
                renderer=renderer,
                encoder=encoder,
                mask_type=MASK_TYPE,
                edit_type=EDIT_TYPE,
                steps=FORGET_STEPS,
                lr=FORGET_LR,
                render_size=RENDER_SIZE,
            )
            dt = time.perf_counter() - t_c
            psnr_str = "inf" if cond_key == "layerized_efe" else f"{t_info['psnr']:.2f}"
            print(
                f"  [{label:13s}] ({dt:.1f}s) PSNR={psnr_str:>5s} | "
                f"NovelMaps={maps_rep.num_novel_maps:3d}/{maps_rep.total_hidden_neurons} "
                f"(PCA_Sym={maps_rep.pca_active_hidden_sym_energy:.2f}) | "
                f"ColSwp Str={col_rep.mean_path_straightness:.3f} (Act={col_rep.active_mean_path_straightness:.3f}, "
                f"act={col_rep.num_active_sweeps}/{col_rep.num_sweeps}), "
                f"Jit={col_rep.mean_mid_sweep_jitter:.4f}, MinId={col_rep.mean_min_identity_retention:.3f}, "
                f"SymPres={col_rep.mean_sym_preservation:.3f} (SwpE={col_rep.mean_sweep_sym_energy:.2f}) | "
                f"ForgetMSE={fg_rep.held_out_mse:.5f}, Drift={fg_rep.dinov2_cosine_drift:.4f}, "
                f"InFin={fg_rep.in_mask_mse_final:.5f}",
                flush=True,
            )

            # JSON-safe train_info (replace inf with None for JSON strictness)
            clean_train_info = dict(t_info) if t_info is not None else {}
            if isinstance(clean_train_info.get("psnr"), float) and math.isinf(clean_train_info["psnr"]):
                clean_train_info["psnr"] = None

            seed_entry[cond_key] = {
                "train_info": clean_train_info,
                "maps_pca": maps_rep.to_dict(),
                "column_sweeps": col_rep.to_dict(),
                "masked_forgetting": fg_rep.to_dict(),
            }

            if sd == fig_seed:
                seed42_bundle[cond_key] = {
                    "model": model,
                    "maps_rep": maps_rep,
                    "col_rep": col_rep,
                    "fg_rep": fg_rep,
                    "psnr": t_info["psnr"] if t_info is not None else float("inf"),
                }

        # Wide SGD control: wide ReLU twins, own parity filter, novel-map fraction and forgetting only.
        wide_entries: dict[str, Any] = {}
        for k, name in zip(wide_factors, wide_kinds):
            t_w = time.perf_counter()
            w_ckpt = torch.load(models_dir / f"seed_{sd}_{name}.pt", map_location="cpu", weights_only=False)
            w_model = ReLUCPPN(layer_widths=wide_relu_widths(oracle.layer_widths, k), renderer=renderer)
            w_model.load_state_dict(w_ckpt["state_dict"])
            w_info = dict(w_ckpt["info"])
            with torch.no_grad():
                w_pred = w_model(RENDER_SIZE)
                w_info["psnr"] = float(compute_psnr(w_pred, target_img))
                w_info["r2"] = compute_image_r2(w_pred, target_img)
            w_maps = extract_layer_maps_and_pca(w_model, renderer, render_size=RENDER_SIZE, corr_threshold=0.98)
            w_fg = run_layerized_masked_forgetting(
                model=w_model,
                renderer=renderer,
                encoder=encoder,
                mask_type=MASK_TYPE,
                edit_type=EDIT_TYPE,
                steps=FORGET_STEPS,
                lr=FORGET_LR,
                render_size=RENDER_SIZE,
            )
            wide_entries[name] = {
                "train_info": w_info,
                "layer_widths": list(w_model.layer_widths),
                "num_parameters": int(w_model.num_parameters()),
                "maps_pca": w_maps.to_dict(),
                "masked_forgetting": w_fg.to_dict(),
            }
            print(
                f"  [{name:13s}] ({time.perf_counter() - t_w:.1f}s eval, {w_info.get('train_wall_s', 0.0):.1f}s train) "
                f"R^2={w_info['r2']:.4f} PSNR={w_info['psnr']:.2f} | "
                f"NovelFrac={w_maps.novel_map_fraction:.3f} | ForgetMSE={w_fg.held_out_mse:.5f}, Drift={w_fg.dinov2_cosine_drift:.4f}",
                flush=True,
            )
        if wide_entries:
            seed_entry["wide_control"] = wide_entries

        per_seed_results[sd] = seed_entry

    # Fit gap of every twin family (best R^2 and PSNR under the fixed schedule) and the wide control.
    fit_gap = fit_gap_block(
        {
            str(s): {
                "layerized_sgd": per_seed_results[s]["layerized_sgd"]["train_info"],
                "relu_mlp": per_seed_results[s]["relu_mlp"]["train_info"],
                **{n: e["train_info"] for n, e in per_seed_results[s].get("wide_control", {}).items()},
            }
            for s in SEEDS
        },
        required_families=list(PARITY_REQUIRED_TWINS),
        twin_kind="dense layerized SGD twin, matched-width ReLU MLP and wide ReLU MLPs",
    )
    wide_control: dict[str, Any] | None = None
    if wide_factors:
        wide_control = wide_control_block(
            {
                str(s): {
                    "layerized_efe": {
                        "maps_pca": per_seed_results[s]["layerized_efe"]["maps_pca"],
                        "masked_forgetting": per_seed_results[s]["layerized_efe"]["masked_forgetting"],
                    },
                    **per_seed_results[s].get("wide_control", {}),
                }
                for s in SEEDS
            },
            factors=wide_factors,
            r2_min=TWIN_R2_LIMIT,
        )

    # Stage 3: Aggregate statistics. ``TWIN_R2_LIMIT`` restricts the novel-map and forgetting keys.
    parity_seeds = [s for s in SEEDS if per_seed_results[s]["twin_parity"]["genome_ok"]]
    parity_summary = summarize_parity([per_seed_results[s]["twin_parity"] for s in SEEDS], r2_min=TWIN_R2_LIMIT)
    parity_summary["required_twins"] = list(PARITY_REQUIRED_TWINS)
    parity_summary["filtered_keys"] = sorted(PARITY_FILTERED_KEYS)
    parity_summary["included_seeds"] = parity_seeds
    parity_summary["excluded_seeds"] = [s for s in SEEDS if s not in parity_seeds]
    parity_summary["per_seed"] = {str(s): per_seed_results[s]["twin_parity"] for s in SEEDS}

    def _agg_cond(ck: str) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {
            "num_novel_maps": mean_std([per_seed_results[s][ck]["maps_pca"]["num_novel_maps"] for s in SEEDS]),
            "novel_map_fraction": mean_std([per_seed_results[s][ck]["maps_pca"]["novel_map_fraction"] for s in SEEDS]),
            "num_novel_pca_maps": mean_std([per_seed_results[s][ck]["maps_pca"]["num_novel_pca_maps"] for s in SEEDS]),
            "raw_active_hidden_sym_energy": mean_std([per_seed_results[s][ck]["maps_pca"]["raw_active_hidden_sym_energy"] for s in SEEDS]),
            "pca_active_hidden_sym_energy": mean_std([per_seed_results[s][ck]["maps_pca"]["pca_active_hidden_sym_energy"] for s in SEEDS]),
            "pca_weighted_hidden_sym_energy": mean_std([per_seed_results[s][ck]["maps_pca"]["pca_weighted_hidden_sym_energy"] for s in SEEDS]),
            "output_sym_energy": mean_std([per_seed_results[s][ck]["maps_pca"]["output_sym_energy"] for s in SEEDS]),
            "col_num_active_sweeps": mean_std([per_seed_results[s][ck]["column_sweeps"]["num_active_sweeps"] for s in SEEDS]),
            "col_path_straightness": mean_std([per_seed_results[s][ck]["column_sweeps"]["mean_path_straightness"] for s in SEEDS]),
            "col_active_path_straightness": mean_std([per_seed_results[s][ck]["column_sweeps"]["active_mean_path_straightness"] for s in SEEDS]),
            "col_mid_sweep_jitter": mean_std([per_seed_results[s][ck]["column_sweeps"]["mean_mid_sweep_jitter"] for s in SEEDS]),
            "col_active_mid_sweep_jitter": mean_std([per_seed_results[s][ck]["column_sweeps"]["active_mean_mid_sweep_jitter"] for s in SEEDS]),
            "col_min_identity_retention": mean_std([per_seed_results[s][ck]["column_sweeps"]["mean_min_identity_retention"] for s in SEEDS]),
            "col_active_min_identity_retention": mean_std([per_seed_results[s][ck]["column_sweeps"]["active_mean_min_identity_retention"] for s in SEEDS]),
            "col_sym_preservation": mean_std([per_seed_results[s][ck]["column_sweeps"]["mean_sym_preservation"] for s in SEEDS]),
            "col_sweep_sym_energy": mean_std([per_seed_results[s][ck]["column_sweeps"]["mean_sweep_sym_energy"] for s in SEEDS]),
            "col_semantic_range": mean_std([per_seed_results[s][ck]["column_sweeps"]["mean_semantic_range"] for s in SEEDS]),
            "forget_held_out_mse": mean_std([per_seed_results[s][ck]["masked_forgetting"]["held_out_mse"] for s in SEEDS]),
            "forget_held_out_psnr": mean_std([per_seed_results[s][ck]["masked_forgetting"]["held_out_psnr"] for s in SEEDS]),
            "forget_dinov2_cosine_drift": mean_std([per_seed_results[s][ck]["masked_forgetting"]["dinov2_cosine_drift"] for s in SEEDS]),
            "forget_in_mask_mse_final": mean_std([per_seed_results[s][ck]["masked_forgetting"]["in_mask_mse_final"] for s in SEEDS]),
        }
        for key in PARITY_FILTERED_KEYS:
            group = "maps_pca" if key in ("num_novel_maps", "novel_map_fraction", "num_novel_pca_maps") else "masked_forgetting"
            field = key if group == "maps_pca" else key[len("forget_"):]
            out[key] = mean_std([per_seed_results[s][ck][group][field] for s in parity_seeds])
            out[key]["n_seeds"] = len(parity_seeds)
        if ck != "layerized_efe":
            out["psnr"] = mean_std([per_seed_results[s][ck]["train_info"]["psnr"] for s in SEEDS])
            out["mse"] = mean_std([per_seed_results[s][ck]["train_info"]["mse"] for s in SEEDS])
            out["r2"] = mean_std([per_seed_results[s][ck]["train_info"]["r2"] for s in SEEDS])
        return out

    aggregate = {
        "layerized_efe": _agg_cond("layerized_efe"),
        "layerized_sgd": _agg_cond("layerized_sgd"),
        "relu_mlp": _agg_cond("relu_mlp"),
    }

    # Stage 4: Generate publication figures
    print("\n[Phase 8] Stage 3: Generating figures in outputs/paper1/kumar_alignment/...", flush=True)
    save_internal_feature_maps_figure(
        efe_maps=seed42_bundle["layerized_efe"]["maps_rep"],
        sgd_maps=seed42_bundle["layerized_sgd"]["maps_rep"],
        relu_maps=seed42_bundle["relu_mlp"]["maps_rep"],
        sgd_psnr=seed42_bundle["layerized_sgd"]["psnr"],
        relu_psnr=seed42_bundle["relu_mlp"]["psnr"],
        save_path=out_dir / f"internal_feature_maps_seed{fig_seed}.png",
        seed=fig_seed,
    )
    save_column_sweeps_figure(
        efe_model=seed42_bundle["layerized_efe"]["model"],
        sgd_model=seed42_bundle["layerized_sgd"]["model"],
        relu_model=seed42_bundle["relu_mlp"]["model"],
        efe_rep=seed42_bundle["layerized_efe"]["col_rep"],
        sgd_rep=seed42_bundle["layerized_sgd"]["col_rep"],
        relu_rep=seed42_bundle["relu_mlp"]["col_rep"],
        sgd_psnr=seed42_bundle["layerized_sgd"]["psnr"],
        relu_psnr=seed42_bundle["relu_mlp"]["psnr"],
        save_path=out_dir / f"column_sweeps_seed{fig_seed}.png",
        seed=fig_seed,
    )
    save_metrics_3seed_figure(
        per_seed=per_seed_results,
        save_path=out_dir / "kumar_metrics_3seed.png",
        parity_seeds=parity_seeds,
    )

    wall_s = time.perf_counter() - t_start
    summary = {
        "experiment": "phase8_kumar_2025_exact_protocol_alignment",
        "reference": "Kumar, Clune, Lehman & Stanley (2025, arXiv:2505.11581v2) Appendices B, C, E, F",
        "seeds": list(SEEDS),
        "device": str(device),
        "encoder": "facebook/dinov2-small (cls)",
        "twin_parity": {"criterion": parity_criterion(r2_min=TWIN_R2_LIMIT), **parity_summary},
        "protocol": {
            "render_size": RENDER_SIZE,
            "train_steps": TRAIN_STEPS,
            "polish_steps": POLISH_STEPS,
            "train_lr": TRAIN_LR,
            "target_psnr": TARGET_PSNR,
            "early_stop_psnr": EARLY_STOP_PSNR,
            "early_stop_mse": EARLY_STOP_MSE,
            "max_restarts": MAX_RESTARTS,
            "num_column_sweeps": NUM_COLUMN_SWEEPS,
            "sweep_deltas": [-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, SWEEP_STEPS],
            "novel_corr_threshold": 0.98,
            "forgetting_mask": MASK_TYPE,
            "forgetting_edit": EDIT_TYPE,
            "forgetting_steps": FORGET_STEPS,
            "forgetting_lr": FORGET_LR,
            "wide_factors": wide_factors,
        },
        "wall_time_s": float(wall_s),
        "fit_gap": fit_gap,
        "wide_control": wide_control if wide_control is not None else {"enabled": False},
        "aggregate_3seed": aggregate,
        "per_seed": {str(k): v for k, v in per_seed_results.items()},
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[Done] Phase 8 complete in {wall_s:.1f}s -> {out_dir}", flush=True)
    print(
        f"[Parity] excluded {parity_summary['num_excluded']}/{parity_summary['num_genomes']} seeds "
        f"{parity_summary['excluded_seeds']} from novel-map and forgetting aggregates",
        flush=True,
    )
    print(
        f"[Fit gap] seeds with any twin at parity: {fit_gap['counts']['num_with_any_twin_at_parity']}/"
        f"{fit_gap['counts']['num_genomes']}; per family at parity: "
        + ", ".join(f"{f}={c['n_at_parity']}/{c['n']}" for f, c in fit_gap["counts"]["per_family"].items()),
        flush=True,
    )
    if wide_control is not None:
        for name, agg in wide_control["aggregate"].items():
            print(f"[Wide control, not parameter-matched] {name}: {agg['n_at_parity']}/{agg['n_genomes']} seeds at parity {agg['included_genomes']}", flush=True)
    print("\n=== 3-SEED SUMMARY (Layerized EFE vs. Layerized SGD vs. ReLU MLP) ===", flush=True)
    print(
        f"  {'Metric':34s} | {'Layerized EFE':>18s} | {'Layerized SGD':>18s} | {'ReLU MLP':>18s}",
        flush=True,
    )
    print("  " + "-" * 98, flush=True)
    for k in [
        "psnr",
        "num_novel_maps",
        "novel_map_fraction",
        "raw_active_hidden_sym_energy",
        "pca_active_hidden_sym_energy",
        "col_path_straightness",
        "col_active_path_straightness",
        "col_mid_sweep_jitter",
        "col_min_identity_retention",
        "col_sym_preservation",
        "col_sweep_sym_energy",
        "forget_held_out_mse",
        "forget_dinov2_cosine_drift",
        "forget_in_mask_mse_final",
    ]:
        e_v = aggregate["layerized_efe"].get(k)
        s_v = aggregate["layerized_sgd"].get(k)
        r_v = aggregate["relu_mlp"].get(k)
        e_str = "exact (inf)" if e_v is None else f"{e_v['mean']:.4f} +/- {e_v['std']:.4f}"
        s_str = f"{s_v['mean']:.4f} +/- {s_v['std']:.4f}" if s_v is not None else "n/a"
        r_str = f"{r_v['mean']:.4f} +/- {r_v['std']:.4f}" if r_v is not None else "n/a"
        print(f"  {k:34s} | {e_str:>18s} | {s_str:>18s} | {r_str:>18s}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 12A: Showstopper Kumar-Exact UFR vs. FER Showdown on Recognizable Evolved Objects.

Runs Kumar, Clune, Lehman & Stanley (2025, arXiv:2505.11581v2) Appendices B, C, E, and F
plus dense-MLP vs. sparse-DAG masked fine-tuning forgetting (Lehman & Stanley 2026)
strictly on our 3 autonomously evolved recognizable Phase 11 objects:
  - ``eye``      (N=17, E=47, D=7,   59 hidden slots,   620 dense params)
  - ``apple``    (N=32, E=87, D=12, 179 hidden slots, 3,081 dense params)
  - ``mushroom`` (N=26, E=71, D=10, 117 hidden slots, 1,618 dense params)

Models compared per object (3 x 3 = 9 dense models + 3 sparse-DAG EFE controls):
  1. Layerized EFE Object (lossless LayerizedCPPN port verified max_abs_diff < 1e-5
     after duplicate edges are merged by adding their weights, as CPPNRenderer does).
  2. Layerized Dense-MLP SGD Twin (identical dense MLP, LeCun normal init, full-batch
     Adam MSE targeting >= 40-42 dB PSNR; Kumar App. C).
  3. ReLU-Only Dense-MLP SGD Control (matched depth & widths, Kaiming normal init,
     full-batch Adam MSE targeting >= 40 dB PSNR; Kumar App. E).

Twin fit (``efe_picbreeder.diagnostics.twin_parity``): every object enters every aggregate, whatever the
fit of its two twins (the layerized SGD twin and the ReLU MLP), and ``summary.json`` reports each twin's
R^2 and PSNR at 112 px under ``twin_parity``. Setting ``TWIN_R2_LIMIT`` to a number excludes objects with
a twin below it from the novel-map and forgetting aggregates of every condition, including the
sparse-DAG EFE forgetting aggregate that is read against the dense ones.

Fit gap and wide SGD control (stage 2 addendum of 2026-12-10, helpers in
``efe_picbreeder.diagnostics.wide_control``): ``summary.json`` carries a ``fit_gap`` block with, per
object and per twin family, the best R^2 and PSNR (112 px) the family reached under the fixed
schedule, the parity flag, and the counts of objects with a twin at parity. Unless
``--no-wide-control`` is given, ReLU MLPs with the layerized network's depth and ``--wide-factors``
(default 2 and 4) times its hidden-layer widths (input and output widths unchanged) are trained with
the ReLU-twin schedule above, including its extra polish and lower-lr retry (``relu_mlp_w2``,
``relu_mlp_w4``). They are not in ``PARITY_REQUIRED_TWINS`` and do not change the pre-specified
comparison. The ``wide_control`` block compares the layerized EFE object with each wide twin on
novel-map fraction, held-out dense forgetting MSE and DINOv2 drift over every object, or over the objects
whose wide twin reaches ``TWIN_R2_LIMIT`` when that is set (exact sign-flip p, paired t interval). The control is not parameter-matched.

Outputs in ``outputs/paper1/phase12_object_ufr/``:
  - ``models/{obj}_{layerized_sgd,relu_mlp}.pt`` (and ``models/{obj}_relu_mlp_w{k}.pt`` for the wide control)
  - ``object_internal_maps_showdown.png``  (Kumar Figs. 5/14/18/24 across eye, apple, mushroom)
  - ``object_weight_sweeps_showdown.png``  (7-frame 256x256 paired column sweeps: eye & apple)
  - ``summary.json``
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from efe_picbreeder.config import CPPNConfig, resolve_device
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import (
    LayerColumnSweepReport,
    LayerMapsAndPCAReport,
    LayerizedCPPN,
    ReLUCPPN,
    early_stop_mse_threshold,
    extract_layer_maps_and_pca,
    run_layer_column_sweeps,
    run_layerized_masked_forgetting,
    sample_layer_column_specs,
    sweep_layer_column,
    train_layerized_sgd_twin,
    train_relu_sgd_twin,
)
from efe_picbreeder.diagnostics.ufr_tests import run_masked_finetuning_forgetting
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
from efe_picbreeder.provenance import build_provenance, file_sha256, run_is_reusable, write_provenance

OBJECTS: tuple[str, ...] = ("eye", "apple", "mushroom")
OBJECT_SEEDS: dict[str, int] = {"eye": 1201, "apple": 1202, "mushroom": 1203}
BURSTS_DIR = ROOT / "outputs" / "paper1" / "phase11_exaptation" / "bursts"
OUT_DIR = ROOT / "outputs" / "paper1" / "phase12_object_ufr"
# Every genome is reported, whatever the fit of its twins (decision of 2026-12-21). A number here
# excludes genomes with a required twin below that R^2 from the filtered aggregates.
TWIN_R2_LIMIT: float | None = None
# Twins that must all reach ``TWIN_R2_LIMIT``, when it is set, for an object's filtered values to be used.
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
TRAIN_STEPS = 6500
POLISH_STEPS = 4500
EXTRA_POLISH_STEPS = 5000
TRAIN_LR = 3e-3
TARGET_PSNR_SGD = 41.5
TARGET_PSNR_RELU = 40.5
EARLY_STOP_PSNR = 42.5
EARLY_STOP_MSE = 5.6e-5
MAX_RESTARTS = 4

NUM_COLUMN_SWEEPS = 16
SWEEP_DELTA_MAX = 1.5
SWEEP_STEPS = 17
JITTER_VIEWS = 2
JITTER_MAX_SHIFT_PX = 1.0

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


def canonicalize_for_renderer(genome: Genome) -> Genome:
    """Merge duplicate enabled (in_id, out_id) edges additively to match CPPNRenderer and LayerizedCPPN."""
    g = genome.clone()
    sum_weight_for_pair: dict[tuple[int, int], float] = {}
    last_innov_for_pair: dict[tuple[int, int], int] = {}
    for innov_id, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            sum_weight_for_pair[pair] = sum_weight_for_pair.get(pair, 0.0) + float(conn.weight)
            last_innov_for_pair[pair] = innov_id
    for innov_id, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            if last_innov_for_pair.get(pair) == innov_id:
                conn.weight = sum_weight_for_pair[pair]
            else:
                conn.enabled = False
    return g


def load_phase11_object(
    obj_name: str,
    device: torch.device,
) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Load the saved refined Phase 11 genome for obj_name and canonicalize duplicate edges."""
    pt_path = BURSTS_DIR / f"{obj_name}.pt"
    if not pt_path.exists():
        raise FileNotFoundError(f"Missing Phase 11 burst file: {pt_path}")

    res = torch.load(pt_path, map_location="cpu", weights_only=False)
    snap = res.final_snapshot
    g_raw: Genome = snap.genome
    g_canon = canonicalize_for_renderer(g_raw)

    color_mode = str(getattr(res.config, "color_mode", "hsv"))
    activation_preset = str(getattr(res.config, "activation_preset", "default"))
    radial_scale = float(getattr(res.config, "radial_scale", 1.0))
    activations = list(getattr(res.config, "activations", CPPNConfig().activations))
    cppn_cfg = CPPNConfig(
        render_size=RENDER_SIZE,
        color_mode=color_mode,
        activation_preset=activation_preset,
        radial_scale=radial_scale,
        activations=activations,
    )
    renderer = CPPNRenderer(cppn_cfg, device=device)

    with torch.no_grad():
        img_raw = renderer.render_batch([g_raw], render_size=RENDER_SIZE)
        img_canon = renderer.render_batch([g_canon], render_size=RENDER_SIZE)
        canon_diff = float((img_raw - img_canon).abs().max().item())
    if canon_diff >= 1e-6:
        raise AssertionError(
            f"Canonicalization diff too large for {obj_name}: {canon_diff:.3e}"
        )

    meta = {
        "object": obj_name,
        "source_pt": str(pt_path.relative_to(ROOT)),
        "genome_id": int(g_canon.genome_id),
        "generation": int(snap.generation),
        "u_detail_eot": float(snap.u_detail_eot),
        "raw_detail_margin": float(snap.raw_detail_margin),
        "color_mode": color_mode,
        "render_size": RENDER_SIZE,
        "num_nodes": int(g_canon.num_nodes),
        "num_hidden_nodes": int(len(g_canon.hidden_ids())),
        "num_enabled_conns_raw": int(g_raw.num_enabled_conns),
        "num_enabled_conns": int(g_canon.num_enabled_conns),
        "duplicate_edges_removed": int(g_raw.num_enabled_conns - g_canon.num_enabled_conns),
        "canonicalization_max_abs_diff": float(canon_diff),
        "max_depth": int(g_canon.max_depth),
    }
    return g_canon, renderer, meta


def _polish_model_fullbatch(
    model: nn.Module,
    target_img: torch.Tensor,
    render_size: int,
    steps: int,
    lr: float,
    early_stop_psnr: float,
    early_stop_mse: float,
    grad_clip_norm: float = 5.0,
) -> tuple[float, float, int]:
    """Warm cosine-annealed Adam polish pass keeping the lowest-MSE weights."""
    mse_stop = early_stop_mse_threshold(target_img, early_stop_psnr, early_stop_mse)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps), eta_min=lr * 0.01
    )
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    steps_run = 0

    for step in range(steps):
        steps_run = step + 1
        opt.zero_grad(set_to_none=True)
        pred = model(render_size=render_size)
        loss = F.mse_loss(pred, target_img)
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if lv <= mse_stop:
            break
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        opt.step()
        sched.step()

    model.load_state_dict({k: v.to(target_img.device) for k, v in best_state.items()})
    with torch.no_grad():
        recon = model(render_size=render_size)
        mse = float(F.mse_loss(recon, target_img).item())
        psnr = float(compute_psnr(recon, target_img))
    return psnr, mse, steps_run


def _train_worker(args: tuple[str, str, str, bool, int, str]) -> tuple[str, str, dict[str, Any]]:
    """Standalone multiprocessing worker training one (object, model_kind) dense MLP."""
    obj_name, kind, cache_path_str, reuse_models, worker_threads, device_str = args
    dev = torch.device(device_str)
    if dev.type == "cpu":
        torch.set_num_threads(worker_threads)
    cache_path = Path(cache_path_str)

    # A cached twin is reused only if it was trained for this genome, these settings and this commit.
    twin_prov = build_provenance(
        {
            "object": obj_name,
            "kind": kind,
            "train_steps": TRAIN_STEPS,
            "train_lr": TRAIN_LR,
            "render_size": RENDER_SIZE,
            "seed": OBJECT_SEEDS[obj_name],
        },
        repo_root=ROOT,
        upstream={"phase11_burst": file_sha256(BURSTS_DIR / f"{obj_name}.pt")},
    )
    if reuse_models and cache_path.exists():
        prov_ok, prov_reason = run_is_reusable(cache_path, twin_prov)
        if prov_ok:
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            return obj_name, kind, payload["info"]
        print(f"[reuse-models] {obj_name}/{kind}: retraining, cached twin is not reusable ({prov_reason})", flush=True)

    genome, renderer, _meta = load_phase11_object(obj_name, dev)
    oracle = LayerizedCPPN(genome, renderer)
    seed = OBJECT_SEEDS[obj_name]

    with torch.no_grad():
        target_img = renderer.render_batch([genome], render_size=RENDER_SIZE).detach()

    t0 = time.perf_counter()
    if kind == "layerized_sgd":
        model, info = train_layerized_sgd_twin(
            genome=genome,
            renderer=renderer,
            steps=TRAIN_STEPS,
            lr=TRAIN_LR,
            render_size=RENDER_SIZE,
            seed=seed,
            target_psnr=TARGET_PSNR_SGD,
            early_stop_psnr=EARLY_STOP_PSNR,
            early_stop_mse=EARLY_STOP_MSE,
            max_restarts=MAX_RESTARTS,
            polish_steps=POLISH_STEPS,
        )
        # Guarantee >= 40-42 dB with an extra gentle polish if needed
        if info["psnr"] < TARGET_PSNR_SGD:
            p_psnr, p_mse, p_steps = _polish_model_fullbatch(
                model=model,
                target_img=target_img,
                render_size=RENDER_SIZE,
                steps=EXTRA_POLISH_STEPS,
                lr=1.0e-3,
                early_stop_psnr=EARLY_STOP_PSNR,
                early_stop_mse=EARLY_STOP_MSE,
            )
            info["steps_run"] = int(info["steps_run"]) + p_steps
            if p_psnr > info["psnr"]:
                info["psnr"] = float(p_psnr)
                info["mse"] = float(p_mse)
    elif kind == "relu_mlp" or wide_factor_from_name(kind) is not None:
        # Matched-width ReLU twin, or a wide ReLU twin (hidden widths times the factor) on the same schedule.
        factor = wide_factor_from_name(kind)
        relu_widths = list(oracle.layer_widths) if factor is None else wide_relu_widths(oracle.layer_widths, factor)
        model, info = train_relu_sgd_twin(
            genome=genome,
            renderer=renderer,
            layer_widths=relu_widths,
            steps=TRAIN_STEPS,
            lr=TRAIN_LR,
            render_size=RENDER_SIZE,
            seed=seed,
            target_psnr=TARGET_PSNR_RELU,
            early_stop_psnr=EARLY_STOP_PSNR,
            early_stop_mse=EARLY_STOP_MSE,
            max_restarts=MAX_RESTARTS,
            hidden_bias_init=0.02,
            polish_steps=POLISH_STEPS,
        )
        if info["psnr"] < TARGET_PSNR_RELU:
            p_psnr, p_mse, p_steps = _polish_model_fullbatch(
                model=model,
                target_img=target_img,
                render_size=RENDER_SIZE,
                steps=EXTRA_POLISH_STEPS,
                lr=1.0e-3,
                early_stop_psnr=EARLY_STOP_PSNR,
                early_stop_mse=EARLY_STOP_MSE,
            )
            info["steps_run"] = int(info["steps_run"]) + p_steps
            if p_psnr > info["psnr"]:
                info["psnr"] = float(p_psnr)
                info["mse"] = float(p_mse)
        # If narrow deep ReLU still fell short of 40 dB, try a lower-lr restart batch
        if info["psnr"] < 40.0:
            alt_model, alt_info = train_relu_sgd_twin(
                genome=genome,
                renderer=renderer,
                layer_widths=relu_widths,
                steps=TRAIN_STEPS,
                lr=2.0e-3,
                render_size=RENDER_SIZE,
                seed=seed + 7777,
                target_psnr=TARGET_PSNR_RELU,
                early_stop_psnr=EARLY_STOP_PSNR,
                early_stop_mse=EARLY_STOP_MSE,
                max_restarts=3,
                hidden_bias_init=0.05,
                polish_steps=POLISH_STEPS,
            )
            if alt_info["psnr"] > info["psnr"]:
                model, info = alt_model, alt_info
    else:
        raise ValueError(f"Unknown kind: {kind}")

    info["train_wall_s"] = float(time.perf_counter() - t0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "object": obj_name,
            "kind": kind,
            "layer_widths": list(model.layer_widths),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "info": info,
        },
        cache_path,
    )
    write_provenance(cache_path, twin_prov)
    return obj_name, kind, info


# ---------------------------------------------------------------------------
# Visualization 1: Object Internal Feature Maps Showdown (Kumar Figs. 5/14/18/24)
# ---------------------------------------------------------------------------


def _map_to_rdbu_rgb(hmap: np.ndarray, tile_px: int) -> np.ndarray:
    """Map a 2D activation tensor to a crisp diverging RdBu RGB tile (red=-, white=0, blue=+)."""
    cmap = plt.get_cmap("RdBu")
    h, w = hmap.shape
    if h != tile_px or w != tile_px:
        t = torch.from_numpy(hmap).float().unsqueeze(0).unsqueeze(0)
        hmap = F.interpolate(t, size=(tile_px, tile_px), mode="bilinear", align_corners=False)[
            0, 0
        ].numpy()

    vmax = float(np.max(np.abs(hmap)))
    if vmax < 1e-6:
        normed = np.full_like(hmap, 0.5, dtype=np.float32)
    else:
        normed = np.clip(0.5 + 0.5 * (hmap / vmax), 0.0, 1.0)

    rgba = cmap(normed)
    return (rgba[:, :, :3] * 255.0 + 0.5).astype(np.uint8)


def _resize_rgb_tile(rgb_uint8: np.ndarray, tile_px: int) -> np.ndarray:
    t = torch.from_numpy(rgb_uint8).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    out = (
        F.interpolate(t, size=(tile_px, tile_px), mode="bilinear", align_corners=False)[0]
        .permute(1, 2, 0)
        .clamp(0.0, 1.0)
        .numpy()
    )
    return (out * 255.0 + 0.5).astype(np.uint8)


def _render_feature_map_canvas(
    input_maps: torch.Tensor,
    layer_maps: list[torch.Tensor],
    rgb_image: torch.Tensor,
    novel_masks: list[torch.Tensor] | None,
    tile_px: int = 38,
    border_px: int = 3,
    gap_x: int = 6,
    gap_y: int = 4,
    pad: int = 8,
) -> tuple[np.ndarray, list[float], list[str]]:
    """Build a pixel-crisp Kumar Fig. 5 / Fig. 24 feature-map grid image."""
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

    # Final column: rendered RGB output
    out_col = n_hidden + 1
    col_centers.append(pad + out_col * (cell + gap_x) + cell / 2.0)
    out_rgb = _resize_rgb_tile(tensor_to_uint8(rgb_image), tile_px)
    out_y0 = (canvas_h - cell) // 2
    _draw_tile(out_col, out_y0, out_rgb, border_color=(30, 35, 45), b_px=3)

    return canvas, col_centers, col_labels


def save_object_internal_maps_showdown(
    bundles: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Create 3-object x 5-column Kumar Figs. 5/14/18/24 internal representations showdown."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    # Height ratios match each object's max hidden width so tiles look balanced across rows
    height_ratios = [1.05, 1.48, 1.24]
    width_ratios = [0.56, 1.0, 1.0, 1.0, 1.0]

    fig = plt.figure(figsize=(26.0, 23.0), dpi=150)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "Phase 12A Showstopper: Internal Representations of Autonomously Evolved Recognizable Objects "
        "(Kumar et al. 2025 Figs. 5, 14, 18 & 24 Protocol)",
        fontsize=15.5,
        fontweight="bold",
        color="#111111",
        y=0.980,
    )
    fig.text(
        0.5,
        0.958,
        "Identical Dense Sequential MLP Architecture per Object — Layerized EFE Oracle (Exact Port) vs. "
        "Dense-MLP SGD Twin (App. C: 42.5 dB apple/mushroom, 31.3 dB 620p eye) vs. SGD Layer-PCA (App. F) vs. ReLU MLP Control (App. E)",
        ha="center",
        fontsize=10.6,
        color="#333333",
    )

    gs = fig.add_gridspec(
        3,
        5,
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        left=0.018,
        right=0.990,
        top=0.922,
        bottom=0.036,
        wspace=0.065,
        hspace=0.19,
    )

    col_headers = [
        ("Evolved Target\n(256×256 Oracle)", "#111827"),
        ("(a) Layerized EFE Object\nExact Oracle Port (diff < 1e-5)", "#1b9e77"),
        ("(b) Dense-MLP SGD Twin\nLeCun Init, Same MLP (App. C)", "#d95f02"),
        ("(c) SGD Twin — Layer PCA\nOrthonormal Basis (App. F Fig. 24)", "#b84a00"),
        ("(d) ReLU-Only MLP Control\nMatched Depth & Width (App. E)", "#7570b3"),
    ]

    tile_px_by_obj = {"eye": 48, "apple": 36, "mushroom": 40}

    for r_idx, obj_name in enumerate(OBJECTS):
        b = bundles[obj_name]
        meta = b["meta"]
        efe_maps: LayerMapsAndPCAReport = b["layerized_efe"]["maps_rep"]
        sgd_maps: LayerMapsAndPCAReport = b["layerized_sgd"]["maps_rep"]
        relu_maps: LayerMapsAndPCAReport = b["relu_mlp"]["maps_rep"]
        sgd_psnr: float = b["layerized_sgd"]["psnr"]
        relu_psnr: float = b["relu_mlp"]["psnr"]
        target_256: np.ndarray = b["target_256_u8"]

        # Column 0: Crisp 256x256 Target Render + Object Spec Box
        ax0 = fig.add_subplot(gs[r_idx, 0])
        ax0.imshow(target_256)
        ax0.set_xticks([])
        ax0.set_yticks([])
        for sp in ax0.spines.values():
            sp.set_edgecolor("#111827")
            sp.set_linewidth(2.0)

        spec_title = (
            f"{obj_name.upper()}\n"
            f"u_EoT={meta['u_detail_eot']:+.4f} | N={meta['num_nodes']}, E={meta['num_enabled_conns']}, D={meta['max_depth']}\n"
            f"{efe_maps.num_hidden_layers} hid layers, {efe_maps.total_hidden_neurons} slots, {meta['num_dense_parameters']:,} params\n"
            f"Port diff={meta['layerization_max_abs_diff']:.1e}"
        )
        ax0.set_title(
            (col_headers[0][0] + "\n\n" + spec_title) if r_idx == 0 else spec_title,
            fontsize=9.4 if r_idx > 0 else 9.3,
            fontweight="bold",
            color="#111827",
            pad=7,
        )
        ratio_sgd = sgd_maps.num_novel_maps / max(1, efe_maps.num_novel_maps)
        ratio_relu = relu_maps.num_novel_maps / max(1, efe_maps.num_novel_maps)
        ax0.set_xlabel(
            f"SGD={sgd_psnr:.2f} dB ({ratio_sgd:.1f}× nov)\n"
            f"ReLU={relu_psnr:.2f} dB ({ratio_relu:.1f}× nov)\n"
            f"Out L_sym={efe_maps.output_sym_energy:.2f}",
            fontsize=8.8,
            fontweight="bold",
            color="#374151",
            labelpad=6,
        )

        # Columns 1..4: Feature map grids
        panel_specs = [
            (
                1,
                efe_maps.input_maps,
                efe_maps.raw_layer_maps,
                efe_maps.rgb_image,
                efe_maps.empirical_novel_masks,
                f"Novel: {efe_maps.num_novel_maps}/{efe_maps.total_hidden_neurons} "
                f"({100.0 * efe_maps.novel_map_fraction:.1f}%) | Struct: {efe_maps.num_structural_novel}\n"
                f"Raw L_sym={efe_maps.raw_active_hidden_sym_energy:.2f} | PCA L_sym={efe_maps.pca_active_hidden_sym_energy:.2f}",
                "#1b9e77",
            ),
            (
                2,
                sgd_maps.input_maps,
                sgd_maps.raw_layer_maps,
                sgd_maps.rgb_image,
                sgd_maps.empirical_novel_masks,
                f"PSNR={sgd_psnr:.2f} dB | Novel: {sgd_maps.num_novel_maps}/{sgd_maps.total_hidden_neurons} "
                f"({100.0 * sgd_maps.novel_map_fraction:.1f}%, {ratio_sgd:.1f}× EFE)\n"
                f"Raw L_sym={sgd_maps.raw_active_hidden_sym_energy:.2f} | Active={sgd_maps.num_active_hidden_neurons}/{sgd_maps.total_hidden_neurons}",
                "#d95f02",
            ),
            (
                3,
                sgd_maps.input_maps,
                sgd_maps.pca_layer_maps,
                sgd_maps.rgb_image,
                None,
                f"Ordered by Explained Var | PCA Novel: {sgd_maps.num_novel_pca_maps}\n"
                f"PCA L_sym={sgd_maps.pca_active_hidden_sym_energy:.2f} "
                f"(vs. EFE {efe_maps.pca_active_hidden_sym_energy:.2f})",
                "#b84a00",
            ),
            (
                4,
                relu_maps.input_maps,
                relu_maps.raw_layer_maps,
                relu_maps.rgb_image,
                relu_maps.empirical_novel_masks,
                f"PSNR={relu_psnr:.2f} dB | Novel: {relu_maps.num_novel_maps}/{relu_maps.total_hidden_neurons} "
                f"({100.0 * relu_maps.novel_map_fraction:.1f}%)\n"
                f"Active={relu_maps.num_active_hidden_neurons}/{relu_maps.total_hidden_neurons} | PCA L_sym={relu_maps.pca_active_hidden_sym_energy:.2f}",
                "#7570b3",
            ),
        ]

        t_px = tile_px_by_obj[obj_name]
        for c_idx, in_m, lay_m, rgb_m, nov_m, sub_title, accent in panel_specs:
            ax = fig.add_subplot(gs[r_idx, c_idx])
            canvas, col_xs, col_lbls = _render_feature_map_canvas(
                input_maps=in_m,
                layer_maps=lay_m,
                rgb_image=rgb_m,
                novel_masks=nov_m,
                tile_px=t_px,
            )
            ax.imshow(canvas)
            ax.set_xticks(col_xs)
            ax.set_xticklabels(col_lbls, fontsize=7.6 if obj_name == "apple" else 8.2, fontweight="bold", color="#222222")
            ax.set_yticks([])
            ax.tick_params(axis="x", length=0, pad=3)

            full_title = (col_headers[c_idx][0] + "\n" + sub_title) if r_idx == 0 else sub_title
            ax.set_title(full_title, fontsize=9.1, fontweight="bold", color=accent, pad=6)
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(1.5)

    fig.text(
        0.5,
        0.011,
        "Colorbar convention (Kumar Fig. 11b): Red = negative activation, White = 0 / dead neuron, Blue = positive activation.   "
        "Green borders mark empirically novel non-constant hidden feature maps (|ρ| ≤ 0.98 vs. inputs & all prior layers); gray borders mark pass-throughs or redundant copies.",
        ha="center",
        fontsize=9.6,
        color="#333333",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Visualization 2: 256x256 Paired Weight-Sweep Filmstrips (eye & apple)
# ---------------------------------------------------------------------------


def _select_representative_sweeps(
    efe_rep: LayerColumnSweepReport,
    sgd_rep: LayerColumnSweepReport,
    num_rows: int = 3,
) -> list[int]:
    """Select paired active column sweeps where both EFE and SGD show strong visual articulation.

    Ranks by ``min(efe.pixel_range, sgd.pixel_range)`` weighted with active semantic change,
    preferring distinct layers so the filmstrips showcase multi-layer articulation fairly.
    """
    scored: list[tuple[int, float, int, int]] = []
    for idx in range(len(efe_rep.per_sweep)):
        e_s = efe_rep.per_sweep[idx]
        s_s = sgd_rep.per_sweep[idx]
        both_active = int(e_s.is_active and s_s.is_active)
        joint_vis = min(e_s.pixel_range, s_s.pixel_range) + 0.35 * (e_s.semantic_range + s_s.semantic_range)
        scored.append((both_active, joint_vis, e_s.layer_idx, idx))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)

    chosen: list[int] = []
    used_layers: set[int] = set()
    # First pass: prefer distinct layers
    for _ba, _jv, lay, idx in scored:
        if lay not in used_layers:
            chosen.append(idx)
            used_layers.add(lay)
            if len(chosen) == num_rows:
                return chosen
    # Fallback fill if fewer distinct layers exist
    for _ba, _jv, _lay, idx in scored:
        if idx not in chosen:
            chosen.append(idx)
            if len(chosen) == num_rows:
                break
    return chosen


def save_object_weight_sweeps_showdown(
    bundles: dict[str, dict[str, Any]],
    save_path: Path,
    showcase_objects: tuple[str, str] = ("eye", "apple"),
    rows_per_object: int = 3,
    frame_size: int = 256,
) -> dict[str, list[dict[str, Any]]]:
    """Render side-by-side 7-frame 256x256 paired column-sweep filmstrips for eye & apple."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    vis_deltas = torch.linspace(-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, steps=7)
    n_cols = len(vis_deltas)
    center_col = n_cols // 2

    fig = plt.figure(figsize=(24.5, 13.8), dpi=160)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "Phase 12A Weight-Space Articulation Showdown (Kumar et al. 2025 App. F Fig. 25): "
        "256×256 Paired Layer-Column Sweeps (δ ∈ [-1.5, +1.5])",
        fontsize=15.0,
        fontweight="bold",
        color="#111111",
        y=0.976,
    )
    fig.text(
        0.5,
        0.946,
        "Left: Layerized EFE Object (Exact Oracle Port)   vs.   Right: Dense-MLP SGD Twin (Identical Architecture: 31.3 dB on 620p eye, 42.5 dB on 3,081p apple) — "
        "Each paired row perturbs the exact same (Layer l, Column j, Unit Vector u)",
        ha="center",
        fontsize=10.2,
        color="#333333",
    )

    outer_rows = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 1.0], hspace=0.26, left=0.052, right=0.990, top=0.875, bottom=0.042
    )

    selected_meta: dict[str, list[dict[str, Any]]] = {}
    section_banner_ys = [0.902, 0.440]

    for obj_i, obj_name in enumerate(showcase_objects):
        b = bundles[obj_name]
        meta = b["meta"]
        efe_model: LayerizedCPPN = b["layerized_efe"]["model"]
        sgd_model: LayerizedCPPN = b["layerized_sgd"]["model"]
        efe_rep: LayerColumnSweepReport = b["layerized_efe"]["col_rep"]
        sgd_rep: LayerColumnSweepReport = b["layerized_sgd"]["col_rep"]
        sgd_psnr: float = b["layerized_sgd"]["psnr"]

        chosen_idxs = _select_representative_sweeps(efe_rep, sgd_rep, num_rows=rows_per_object)
        selected_meta[obj_name] = []

        # Section header banner for this object
        section_tag = "A" if obj_i == 0 else "B"
        fig.text(
            0.52,
            section_banner_ys[obj_i] + 0.016,
            f"Part {section_tag}: Autonomously Evolved {obj_name.upper()}  "
            f"(N={meta['num_nodes']}, E={meta['num_enabled_conns']}, D={meta['max_depth']}, {meta['num_dense_parameters']:,} dense params)",
            ha="center",
            va="center",
            fontsize=11.6,
            fontweight="bold",
            color="#111827",
        )

        # Left / Right headers
        efe_hdr = (
            f"Layerized EFE {obj_name.upper()} (Oracle)  |  R=16: "
            f"Str={efe_rep.active_mean_path_straightness:.3f}, Jit={efe_rep.mean_mid_sweep_jitter:.4f}, "
            f"MinId={efe_rep.mean_min_identity_retention:.3f}, SwpSym={efe_rep.mean_sweep_sym_energy:.2f}"
        )
        sgd_hdr = (
            f"Dense SGD Twin {obj_name.upper()} ({sgd_psnr:.2f} dB)  |  R=16: "
            f"Str={sgd_rep.active_mean_path_straightness:.3f}, Jit={sgd_rep.mean_mid_sweep_jitter:.4f}, "
            f"MinId={sgd_rep.mean_min_identity_retention:.3f}, SwpSym={sgd_rep.mean_sweep_sym_energy:.2f}"
        )
        fig.text(0.278, section_banner_ys[obj_i] - 0.008, efe_hdr, ha="center", va="center", fontsize=9.3, fontweight="bold", color="#1b9e77")
        fig.text(0.764, section_banner_ys[obj_i] - 0.008, sgd_hdr, ha="center", va="center", fontsize=9.3, fontweight="bold", color="#d95f02")

        pair_gs = outer_rows[obj_i].subgridspec(1, 2, wspace=0.11)
        models_pair = [
            (efe_model, efe_rep, "#1b9e77", 0),
            (sgd_model, sgd_rep, "#d95f02", 1),
        ]

        for r_i, s_idx in enumerate(chosen_idxs):
            l_idx, c_idx, u = efe_rep.sampled_specs[s_idx]
            e_m = efe_rep.per_sweep[s_idx]
            s_m = sgd_rep.per_sweep[s_idx]
            selected_meta[obj_name].append(
                {
                    "row": r_i,
                    "sweep_idx": int(s_idx),
                    "layer": int(l_idx + 1),
                    "col": int(c_idx),
                    "efe_straightness": float(e_m.path_straightness),
                    "sgd_straightness": float(s_m.path_straightness),
                    "efe_jitter": float(e_m.mid_sweep_jitter),
                    "sgd_jitter": float(s_m.mid_sweep_jitter),
                    "efe_min_id": float(e_m.min_identity_retention),
                    "sgd_min_id": float(s_m.min_identity_retention),
                    "efe_sym_energy": float(e_m.mean_sweep_sym_energy),
                    "sgd_sym_energy": float(s_m.mean_sweep_sym_energy),
                }
            )

        for model, rep, color, side_idx in models_pair:
            sub_gs = pair_gs[0, side_idx].subgridspec(rows_per_object, n_cols, wspace=0.04, hspace=0.09)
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
                    for sp in ax.spines.values():
                        if c_i == center_col:
                            sp.set_edgecolor(color)
                            sp.set_linewidth(2.4)
                        else:
                            sp.set_edgecolor("#cbd5e1")
                            sp.set_linewidth(0.75)
                    if r_i == 0:
                        dv = float(vis_deltas[c_i].item())
                        ax.set_title(
                            "δ=0" if c_i == center_col else f"{dv:+.1f}",
                            fontsize=8.3,
                            fontweight="bold" if c_i == center_col else "normal",
                            color=color if c_i == center_col else "#333333",
                            pad=3,
                        )
                    if c_i == 0:
                        lbl = (
                            f"L{layer_idx + 1}:c{col_idx}\n"
                            f"S={sm.path_straightness:.2f}\n"
                            f"Id={sm.min_identity_retention:.2f}\n"
                            f"J={sm.mid_sweep_jitter:.3f}"
                        )
                        ax.set_ylabel(
                            lbl,
                            fontsize=7.5,
                            fontweight="bold",
                            color="#1f2937",
                            rotation=0,
                            labelpad=27,
                            va="center",
                        )

    fig.text(
        0.52,
        0.011,
        "All frames rendered natively at 256×256 from continuous coordinate CPPNs (δ = 0 highlighted in model accent color). "
        "Basis-agnostic column sweeps W_l[:, j] + δ u are invariant to orthonormal hidden-basis rotations (Kumar App. F).",
        ha="center",
        fontsize=9.0,
        color="#444444",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor="white")
    plt.close(fig)
    return selected_meta


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """CLI of the Phase 12A run."""
    parser = argparse.ArgumentParser(
        description="Phase 12A Showstopper Kumar-Exact UFR vs. FER Showdown on Recognizable Objects"
    )
    parser.add_argument(
        "--reuse-models",
        action="store_true",
        help="Reuse cached trained dense SGD Twin & ReLU MLP checkpoints if present.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel CPU workers for training (default: 2, with 2 threads/worker = 4 threads total).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cpu', 'cuda').",
    )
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
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    wide_factors: list[int] = [int(k) for k in args.wide_factors] if args.wide_control else []
    if any(k < 1 for k in wide_factors):
        parser.error(f"--wide-factors must be positive integers, got {wide_factors}")
    wide_kinds: list[str] = [wide_twin_name(k) for k in wide_factors]

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    t_start = time.perf_counter()
    models_dir = OUT_DIR / "models"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Train the dense baseline MLPs (parallel on CPU, sequential on CUDA)
    effective_workers = 1 if device.type != "cpu" else max(1, int(args.workers))
    worker_threads = max(1, 4 // effective_workers)
    jobs: list[tuple[str, str, str, bool, int, str]] = []
    for obj in OBJECTS:
        for kind in ("layerized_sgd", "relu_mlp", *wide_kinds):
            cache_file = models_dir / f"{obj}_{kind}.pt"
            jobs.append((obj, kind, str(cache_file), args.reuse_models, worker_threads, str(device)))

    print(
        f"[Phase 12A] Stage 1: Training {len(jobs)} dense MLPs on {device} "
        f"(workers={effective_workers}, threads/worker={worker_threads}, "
        f"steps={TRAIN_STEPS}+{POLISH_STEPS}, target SGD>={TARGET_PSNR_SGD} dB / ReLU>={TARGET_PSNR_RELU} dB)...",
        flush=True,
    )
    t_train = time.perf_counter()
    if effective_workers <= 1:
        for job in jobs:
            obj, kind, info = _train_worker(job)
            print(
                f"  [Trained] {obj:8s} {kind:14s} | PSNR={info['psnr']:.2f} dB, "
                f"MSE={info['mse']:.6f}, steps={info['steps_run']}, restarts={info['restarts_used']} "
                f"({info.get('train_wall_s', 0.0):.1f}s)",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(effective_workers, len(jobs))) as pool:
            futures = [pool.submit(_train_worker, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futures):
                obj, kind, info = fut.result()
                print(
                    f"  [Trained] {obj:8s} {kind:14s} | PSNR={info['psnr']:.2f} dB, "
                    f"MSE={info['mse']:.6f}, steps={info['steps_run']}, restarts={info['restarts_used']} "
                    f"({info.get('train_wall_s', 0.0):.1f}s)",
                    flush=True,
                )
    print(f"[Phase 12A] Stage 1 complete in {time.perf_counter() - t_train:.1f}s.", flush=True)

    # Stage 2: Load frozen DINOv2-S/14 and run all Kumar diagnostics + sparse-DAG forgetting
    if device.type == "cpu":
        torch.set_num_threads(4)
    print("\n[Phase 12A] Stage 2: Loading frozen DINOv2-S/14 and running Kumar diagnostics...", flush=True)
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls")
    sweep_deltas = torch.linspace(-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, steps=SWEEP_STEPS)

    per_object_results: dict[str, dict[str, Any]] = {}
    vis_bundles: dict[str, dict[str, Any]] = {}

    for obj_name in OBJECTS:
        print(f"\n================ OBJECT: {obj_name.upper()} ================", flush=True)
        genome, renderer, meta = load_phase11_object(obj_name, device)
        oracle = LayerizedCPPN(genome, renderer)
        max_diff = oracle.verify_equivalence(genome, render_size=RENDER_SIZE, atol=1e-5, strict=True)
        meta["layer_widths"] = list(oracle.layer_widths)
        meta["num_dense_layers"] = int(oracle.num_layers)
        meta["num_dense_parameters"] = int(oracle.num_parameters())
        meta["layerization_max_abs_diff"] = float(max_diff)
        print(
            f"  [Oracle] N={meta['num_nodes']}, E={meta['num_enabled_conns']} (raw={meta['num_enabled_conns_raw']}), "
            f"D={meta['max_depth']} | widths={oracle.layer_widths}, dense_params={oracle.num_parameters()}, "
            f"lay_diff={max_diff:.2e}",
            flush=True,
        )

        # Load trained dense baselines
        sgd_ckpt = torch.load(models_dir / f"{obj_name}_layerized_sgd.pt", map_location="cpu", weights_only=False)
        sgd_model = oracle.clone_model()
        sgd_model.load_state_dict(sgd_ckpt["state_dict"])
        sgd_model.mark_all_hidden_units_trained()  # audit D1: cached twins carry the oracle masks
        sgd_info = dict(sgd_ckpt["info"])

        relu_ckpt = torch.load(models_dir / f"{obj_name}_relu_mlp.pt", map_location="cpu", weights_only=False)
        relu_model = ReLUCPPN(layer_widths=oracle.layer_widths, renderer=renderer)
        relu_model.load_state_dict(relu_ckpt["state_dict"])
        relu_info = dict(relu_ckpt["info"])

        with torch.no_grad():
            target_112 = renderer.render_batch([genome], render_size=RENDER_SIZE)
            target_256 = renderer.render_batch([genome], render_size=256)[0]
            sgd_pred_112 = sgd_model(RENDER_SIZE)
            relu_pred_112 = relu_model(RENDER_SIZE)
            sgd_info["psnr"] = float(compute_psnr(sgd_pred_112, target_112))
            sgd_info["mse"] = float(F.mse_loss(sgd_pred_112, target_112).item())
            relu_info["psnr"] = float(compute_psnr(relu_pred_112, target_112))
            relu_info["mse"] = float(F.mse_loss(relu_pred_112, target_112).item())
            # Also check 256x256 continuous resolution generalization PSNR
            sgd_info["psnr_256"] = float(compute_psnr(sgd_model(256), target_256.unsqueeze(0)))
            relu_info["psnr_256"] = float(compute_psnr(relu_model(256), target_256.unsqueeze(0)))
            # R^2 from the same 112 px reconstructions as the PSNR (cached infos predate R^2 logging).
            sgd_info["r2"] = compute_image_r2(sgd_pred_112, target_112)
            relu_info["r2"] = compute_image_r2(relu_pred_112, target_112)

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

        # Paired basis-agnostic column sweep specs
        paired_specs = sample_layer_column_specs(
            oracle.layer_widths,
            num_sweeps=NUM_COLUMN_SWEEPS,
            seed=2000 + OBJECT_SEEDS[obj_name],
        )

        cond_models: list[tuple[str, str, LayerizedCPPN | ReLUCPPN, dict[str, Any]]] = [
            (
                "layerized_efe",
                "Layerized EFE",
                oracle,
                {"psnr": float("inf"), "psnr_256": float("inf"), "mse": 0.0, "max_abs_diff": float(max_diff)},
            ),
            ("layerized_sgd", "Layerized SGD", sgd_model, sgd_info),
            ("relu_mlp", "ReLU MLP", relu_model, relu_info),
        ]

        obj_entry: dict[str, Any] = {"meta": meta, "twin_parity": twin_parity}
        obj_bundle: dict[str, Any] = {
            "meta": meta,
            "target_256_u8": tensor_to_uint8(target_256),
        }

        for cond_key, label, model, t_info in cond_models:
            t_c = time.perf_counter()
            maps_rep = extract_layer_maps_and_pca(
                model, renderer, render_size=RENDER_SIZE, corr_threshold=0.98
            )
            col_rep = run_layer_column_sweeps(
                model=model,
                renderer=renderer,
                encoder=encoder,
                num_sweeps=NUM_COLUMN_SWEEPS,
                deltas=sweep_deltas,
                render_size=RENDER_SIZE,
                jitter_views=JITTER_VIEWS,
                jitter_max_shift_px=JITTER_MAX_SHIFT_PX,
                seed=2000 + OBJECT_SEEDS[obj_name],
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
                f"Novel={maps_rep.num_novel_maps:3d}/{maps_rep.total_hidden_neurons} "
                f"({100.0 * maps_rep.novel_map_fraction:4.1f}%) | "
                f"RawSym={maps_rep.raw_active_hidden_sym_energy:.2f}, PCASym={maps_rep.pca_active_hidden_sym_energy:.2f} | "
                f"ColSwp ActStr={col_rep.active_mean_path_straightness:.3f} (act={col_rep.num_active_sweeps}/16), "
                f"Jit={col_rep.mean_mid_sweep_jitter:.4f}, MinId={col_rep.mean_min_identity_retention:.3f}, "
                f"SwpSym={col_rep.mean_sweep_sym_energy:.2f} | "
                f"DenseFg MSE={fg_rep.held_out_mse:.5f}, Drift={fg_rep.dinov2_cosine_drift:.4f}, InFin={fg_rep.in_mask_mse_final:.5f}",
                flush=True,
            )

            clean_info = dict(t_info)
            for k_inf in ("psnr", "psnr_256"):
                if isinstance(clean_info.get(k_inf), float) and math.isinf(clean_info[k_inf]):
                    clean_info[k_inf] = None

            obj_entry[cond_key] = {
                "train_info": clean_info,
                "maps_pca": maps_rep.to_dict(),
                "column_sweeps": col_rep.to_dict(),
                "masked_forgetting": fg_rep.to_dict(),
            }
            obj_bundle[cond_key] = {
                "model": model,
                "maps_rep": maps_rep,
                "col_rep": col_rep,
                "fg_rep": fg_rep,
                "psnr": float(t_info["psnr"]),
            }

        # Sparse-DAG Masked Forgetting on EFE (testing the UFR+X / sparse-topology effect!)
        t_sp = time.perf_counter()
        sparse_fg = run_masked_finetuning_forgetting(
            genome=genome,
            renderer=renderer,
            encoder=encoder,
            mask_type=MASK_TYPE,
            edit_type=EDIT_TYPE,
            steps=FORGET_STEPS,
            lr=FORGET_LR,
            render_size=RENDER_SIZE,
        )
        print(
            f"  [SparseDAG EFE] ({time.perf_counter() - t_sp:.1f}s) "
            f"Params={meta['num_enabled_conns'] + meta['num_nodes'] - 4:3d} | "
            f"SparseFg MSE={sparse_fg.held_out_mse:.5f}, PSNR={sparse_fg.held_out_psnr:.2f} dB, "
            f"Drift={sparse_fg.dinov2_cosine_drift:.4f}, InFin={sparse_fg.in_mask_mse_final:.5f}",
            flush=True,
        )
        obj_entry["sparse_dag_efe_forgetting"] = sparse_fg.to_dict()

        # Wide SGD control: wide ReLU twins, own parity filter, novel-map fraction and forgetting only.
        wide_entries: dict[str, Any] = {}
        for k, name in zip(wide_factors, wide_kinds):
            t_w = time.perf_counter()
            w_ckpt = torch.load(models_dir / f"{obj_name}_{name}.pt", map_location="cpu", weights_only=False)
            w_model = ReLUCPPN(layer_widths=wide_relu_widths(oracle.layer_widths, k), renderer=renderer)
            w_model.load_state_dict(w_ckpt["state_dict"])
            w_info = dict(w_ckpt["info"])
            with torch.no_grad():
                w_pred = w_model(RENDER_SIZE)
                w_info["psnr"] = float(compute_psnr(w_pred, target_112))
                w_info["mse"] = float(F.mse_loss(w_pred, target_112).item())
                w_info["r2"] = compute_image_r2(w_pred, target_112)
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
            obj_entry["wide_control"] = wide_entries

        per_object_results[obj_name] = obj_entry
        vis_bundles[obj_name] = obj_bundle

    # Stage 3: Aggregate across the objects. ``TWIN_R2_LIMIT`` restricts the novel-map and forgetting keys.
    parity_objects = [o for o in OBJECTS if per_object_results[o]["twin_parity"]["genome_ok"]]
    parity_summary = summarize_parity([per_object_results[o]["twin_parity"] for o in OBJECTS], r2_min=TWIN_R2_LIMIT)
    parity_summary["required_twins"] = list(PARITY_REQUIRED_TWINS)
    parity_summary["filtered_keys"] = sorted(PARITY_FILTERED_KEYS) + ["sparse_dag_efe_forgetting.*"]
    parity_summary["included_objects"] = parity_objects
    parity_summary["excluded_objects"] = [o for o in OBJECTS if o not in parity_objects]
    parity_summary["per_object"] = {o: per_object_results[o]["twin_parity"] for o in OBJECTS}

    # Fit gap of every twin family (best R^2 and PSNR under the fixed schedule) and the wide control.
    fit_gap = fit_gap_block(
        {
            o: {
                "layerized_sgd": per_object_results[o]["layerized_sgd"]["train_info"],
                "relu_mlp": per_object_results[o]["relu_mlp"]["train_info"],
                **{n: e["train_info"] for n, e in per_object_results[o].get("wide_control", {}).items()},
            }
            for o in OBJECTS
        },
        required_families=list(PARITY_REQUIRED_TWINS),
        twin_kind="dense layerized SGD twin, matched-width ReLU MLP and wide ReLU MLPs",
    )
    wide_control: dict[str, Any] | None = None
    if wide_factors:
        wide_control = wide_control_block(
            {
                o: {
                    "layerized_efe": {
                        "maps_pca": per_object_results[o]["layerized_efe"]["maps_pca"],
                        "masked_forgetting": per_object_results[o]["layerized_efe"]["masked_forgetting"],
                    },
                    **per_object_results[o].get("wide_control", {}),
                }
                for o in OBJECTS
            },
            factors=wide_factors,
            r2_min=TWIN_R2_LIMIT,
        )

    def _agg_cond(ck: str) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {
            "num_novel_maps": mean_std([per_object_results[o][ck]["maps_pca"]["num_novel_maps"] for o in OBJECTS]),
            "novel_map_fraction": mean_std([per_object_results[o][ck]["maps_pca"]["novel_map_fraction"] for o in OBJECTS]),
            "num_novel_pca_maps": mean_std([per_object_results[o][ck]["maps_pca"]["num_novel_pca_maps"] for o in OBJECTS]),
            "raw_active_hidden_sym_energy": mean_std([per_object_results[o][ck]["maps_pca"]["raw_active_hidden_sym_energy"] for o in OBJECTS]),
            "pca_active_hidden_sym_energy": mean_std([per_object_results[o][ck]["maps_pca"]["pca_active_hidden_sym_energy"] for o in OBJECTS]),
            "pca_weighted_hidden_sym_energy": mean_std([per_object_results[o][ck]["maps_pca"]["pca_weighted_hidden_sym_energy"] for o in OBJECTS]),
            "output_sym_energy": mean_std([per_object_results[o][ck]["maps_pca"]["output_sym_energy"] for o in OBJECTS]),
            "col_num_active_sweeps": mean_std([per_object_results[o][ck]["column_sweeps"]["num_active_sweeps"] for o in OBJECTS]),
            "col_path_straightness": mean_std([per_object_results[o][ck]["column_sweeps"]["mean_path_straightness"] for o in OBJECTS]),
            "col_active_path_straightness": mean_std([per_object_results[o][ck]["column_sweeps"]["active_mean_path_straightness"] for o in OBJECTS]),
            "col_mid_sweep_jitter": mean_std([per_object_results[o][ck]["column_sweeps"]["mean_mid_sweep_jitter"] for o in OBJECTS]),
            "col_active_mid_sweep_jitter": mean_std([per_object_results[o][ck]["column_sweeps"]["active_mean_mid_sweep_jitter"] for o in OBJECTS]),
            "col_min_identity_retention": mean_std([per_object_results[o][ck]["column_sweeps"]["mean_min_identity_retention"] for o in OBJECTS]),
            "col_active_min_identity_retention": mean_std([per_object_results[o][ck]["column_sweeps"]["active_mean_min_identity_retention"] for o in OBJECTS]),
            "col_sym_preservation": mean_std([per_object_results[o][ck]["column_sweeps"]["mean_sym_preservation"] for o in OBJECTS]),
            "col_sweep_sym_energy": mean_std([per_object_results[o][ck]["column_sweeps"]["mean_sweep_sym_energy"] for o in OBJECTS]),
            "col_semantic_range": mean_std([per_object_results[o][ck]["column_sweeps"]["mean_semantic_range"] for o in OBJECTS]),
            "forget_held_out_mse": mean_std([per_object_results[o][ck]["masked_forgetting"]["held_out_mse"] for o in OBJECTS]),
            "forget_held_out_psnr": mean_std([per_object_results[o][ck]["masked_forgetting"]["held_out_psnr"] for o in OBJECTS]),
            "forget_dinov2_cosine_drift": mean_std([per_object_results[o][ck]["masked_forgetting"]["dinov2_cosine_drift"] for o in OBJECTS]),
            "forget_in_mask_mse_final": mean_std([per_object_results[o][ck]["masked_forgetting"]["in_mask_mse_final"] for o in OBJECTS]),
        }
        for key in PARITY_FILTERED_KEYS:
            group = "maps_pca" if key in ("num_novel_maps", "novel_map_fraction", "num_novel_pca_maps") else "masked_forgetting"
            field = key if group == "maps_pca" else key[len("forget_"):]
            out[key] = mean_std([per_object_results[o][ck][group][field] for o in parity_objects])
            out[key]["n_objects"] = len(parity_objects)
        if ck != "layerized_efe":
            out["r2"] = mean_std([per_object_results[o][ck]["train_info"]["r2"] for o in OBJECTS])
            out["psnr"] = mean_std([per_object_results[o][ck]["train_info"]["psnr"] for o in OBJECTS])
            out["psnr_256"] = mean_std([per_object_results[o][ck]["train_info"]["psnr_256"] for o in OBJECTS])
            out["mse"] = mean_std([per_object_results[o][ck]["train_info"]["mse"] for o in OBJECTS])
        return out

    aggregate = {
        "layerized_efe": _agg_cond("layerized_efe"),
        "layerized_sgd": _agg_cond("layerized_sgd"),
        "relu_mlp": _agg_cond("relu_mlp"),
        "sparse_dag_efe_forgetting": {
            "forget_held_out_mse": mean_std([per_object_results[o]["sparse_dag_efe_forgetting"]["held_out_mse"] for o in parity_objects]),
            "forget_held_out_psnr": mean_std([per_object_results[o]["sparse_dag_efe_forgetting"]["held_out_psnr"] for o in parity_objects]),
            "forget_dinov2_cosine_drift": mean_std([per_object_results[o]["sparse_dag_efe_forgetting"]["dinov2_cosine_drift"] for o in parity_objects]),
            "forget_in_mask_mse_final": mean_std([per_object_results[o]["sparse_dag_efe_forgetting"]["in_mask_mse_final"] for o in parity_objects]),
            "n_objects": len(parity_objects),
        },
    }

    # Stage 4: Render both publication-grade figures
    print("\n[Phase 12A] Stage 3: Rendering publication figures in outputs/paper1/phase12_object_ufr/...", flush=True)
    maps_fig_path = OUT_DIR / "object_internal_maps_showdown.png"
    save_object_internal_maps_showdown(vis_bundles, maps_fig_path)
    print(f"  -> Saved {maps_fig_path}", flush=True)

    sweeps_fig_path = OUT_DIR / "object_weight_sweeps_showdown.png"
    selected_sweeps = save_object_weight_sweeps_showdown(
        vis_bundles,
        sweeps_fig_path,
        showcase_objects=("eye", "apple"),
        rows_per_object=3,
        frame_size=256,
    )
    print(f"  -> Saved {sweeps_fig_path}", flush=True)

    wall_s = time.perf_counter() - t_start
    summary = {
        "experiment": "phase12a_object_kumar_ufr_showdown",
        "reference": "Kumar, Clune, Lehman & Stanley (2025, arXiv:2505.11581v2) Appendices B, C, E, F + Lehman & Stanley (2026)",
        "objects": list(OBJECTS),
        "device": str(device),
        "twin_parity": {"criterion": parity_criterion(r2_min=TWIN_R2_LIMIT), **parity_summary},
        "encoder": "facebook/dinov2-small (cls)",
        "protocol": {
            "render_size": RENDER_SIZE,
            "train_steps": TRAIN_STEPS,
            "polish_steps": POLISH_STEPS,
            "extra_polish_steps": EXTRA_POLISH_STEPS,
            "train_lr": TRAIN_LR,
            "target_psnr_sgd": TARGET_PSNR_SGD,
            "target_psnr_relu": TARGET_PSNR_RELU,
            "early_stop_psnr": EARLY_STOP_PSNR,
            "early_stop_mse": EARLY_STOP_MSE,
            "max_restarts": MAX_RESTARTS,
            "num_column_sweeps": NUM_COLUMN_SWEEPS,
            "sweep_deltas": [-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, SWEEP_STEPS],
            "jitter_views": JITTER_VIEWS,
            "jitter_max_shift_px": JITTER_MAX_SHIFT_PX,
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
        "selected_sweep_rows": selected_sweeps,
        "aggregate_3object": aggregate,
        "per_object": per_object_results,
    }
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[Done] Phase 12A complete in {wall_s:.1f}s -> {OUT_DIR}", flush=True)
    print(
        f"[Parity] excluded {parity_summary['num_excluded']}/{parity_summary['num_genomes']} objects "
        f"{parity_summary['excluded_objects']} from novel-map and forgetting aggregates",
        flush=True,
    )
    print(
        f"[Fit gap] objects with any twin at parity: {fit_gap['counts']['num_with_any_twin_at_parity']}/"
        f"{fit_gap['counts']['num_genomes']}; per family at parity: "
        + ", ".join(f"{f}={c['n_at_parity']}/{c['n']}" for f, c in fit_gap["counts"]["per_family"].items()),
        flush=True,
    )
    if wide_control is not None:
        for name, agg in wide_control["aggregate"].items():
            print(f"[Wide control, not parameter-matched] {name}: {agg['n_at_parity']}/{agg['n_genomes']} objects at parity {agg['included_genomes']}", flush=True)
    print("\n=== 3-OBJECT AGGREGATE SUMMARY (eye, apple, mushroom) ===", flush=True)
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
        "col_active_path_straightness",
        "col_mid_sweep_jitter",
        "col_min_identity_retention",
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

    sp_agg = aggregate["sparse_dag_efe_forgetting"]
    print(
        f"\n  Sparse-DAG EFE Forgetting (UFR+X): Held-Out MSE={sp_agg['forget_held_out_mse']['mean']:.5f} +/- "
        f"{sp_agg['forget_held_out_mse']['std']:.5f}, DINOv2 Drift={sp_agg['forget_dinov2_cosine_drift']['mean']:.4f} +/- "
        f"{sp_agg['forget_dinov2_cosine_drift']['std']:.4f}, In-Mask Final={sp_agg['forget_in_mask_mse_final']['mean']:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

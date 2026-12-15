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
excluded count and every twin's R^2 and PSNR under ``twin_parity``. The twins are trained toward a
40 dB restart target (``target_psnr=40.0``, up to three restarts), the twin target the stage 2
decisions of 2026-12-09 fixed; an earlier version of this docstring still named the historical 30 dB
target, which the code no longer used. Parity is judged afterwards.

Fit gap (stage 2 addendum of 2026-12-10, ``efe_picbreeder.diagnostics.wide_control.fit_gap_block``):
``summary.json`` carries a ``fit_gap`` block with, per evolved genome (``efe_hero_hsv``,
``efe_ablation_rgb``), the best R^2 and PSNR its exact-topology sparse twin reached under the fixed
schedule, the parity flag, and the count of genomes with the twin at parity. Training is unchanged.

Produces publication-grade artifacts in ``outputs/paper1/weight_space/``:
  - ``efe_vs_sgd_weight_sweep.png``
  - ``hero_weight_articulation.gif``
  - ``weight_space_metrics.png``
  - ``summary.json``

That single-hero run is the default (no seed option given) and is unchanged.

Multi-seed mode (stage 2 addendum of 2026-12-10, ten hero genomes). ``--seeds`` or ``--seed-preset``
(``efe_picbreeder.seeds``) together with ``--output-dir`` run the same probes once per seed:

  - EFE hero (HSV) at the matched ``gen_0149.pt`` checkpoint, the winner taken from that checkpoint's
    generation in ``lineage.json`` exactly as ``run_ufr_forgetting.py`` and ``run_kumar_alignment.py``
    select it (no ``population[0]`` fallback). Seed 42 reads ``outputs/paper1/hero_run``; every other seed
    reads ``<ufr-runs-dir>/full_rff_blr_hsv_seed{seed}``.
  - The RGB ``full_rff_blr``, ``baseline_a_pixel_surprisal`` and ``baseline_b_asal_knn`` winners of
    the Table 1 ablation (``<ablation-runs-dir>/{regime}_seed{seed}``) at each run's final checkpoint
    (the highest ``gen_*.pt``; ``run_ablations.py`` writes ``gen_{G-1:04d}.pt``).
  - The exact-topology sparse SGD twins of the hero and of the RGB EFE genome, trained with the same
    schedule as the single-hero mode and the recorded 40 dB restart target, twin initialization seeded
    by the hero seed; and the random matched-topology init of the hero DAG (seed ``1234 + seed``).

It writes ``<output-dir>/per_seed/seed{seed}.json`` as each seed finishes and ``<output-dir>/summary.json``
with the per-seed entries, a ``fit_gap`` block over every evolved genome of every seed, the twin
parity counts, and an ``aggregate`` block (:func:`aggregate_multiseed`): per-condition means and sample
SDs, and paired comparisons (exact sign-flip p-values and paired t intervals from
``efe_picbreeder.stats``) of each EFE genome against its twin over the seeds whose twin meets parity,
and of both EFE genomes against each baseline over all seeds. No figures are drawn in this mode and no
correction across comparisons is applied.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds
from efe_picbreeder.stats import paired_comparison, sample_sd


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
    *,
    match_checkpoint_generation: bool = False,
) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Load the highest-scoring winner genome and its renderer.

    Default (the single-hero run): the winner is the top ``bald_score`` entry of the last generation in
    ``lineage.json``, with ``population[0]`` as fallback. With ``match_checkpoint_generation`` (the
    multi-seed mode) the winner is the top entry of the checkpoint's own generation, falling back to the
    last lineage generation only when the checkpoint generation is absent, and a missing winner raises,
    exactly as ``run_ufr_forgetting.load_winner_from_run`` selects the matched heroes.
    """
    if match_checkpoint_generation:
        return _load_winner_matched(run_dir, ckpt_name, device)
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


def select_lineage_winner(lineage: Sequence[Mapping[str, Any]], ckpt_gen: int) -> tuple[int, float] | None:
    """``(genome_id, bald_score)`` of the top lineage entry of generation ``ckpt_gen``.

    Falls back to the last generation in ``lineage`` when ``ckpt_gen`` is negative or absent, as
    ``run_ufr_forgetting.py`` and ``run_kumar_alignment.py`` do; ``None`` for an empty lineage.
    """
    if not lineage:
        return None
    gen_entries = [e for e in lineage if int(e["gen"]) == ckpt_gen] if ckpt_gen >= 0 else []
    if not gen_entries:
        max_gen = max(int(e["gen"]) for e in lineage)
        gen_entries = [e for e in lineage if int(e["gen"]) == max_gen]
    top = max(gen_entries, key=lambda e: float(e.get("bald_score", 0.0)))
    return int(top["genome_id"]), float(top.get("bald_score", 0.0))


def _load_winner_matched(
    run_dir: Path,
    ckpt_name: str,
    device: torch.device,
) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Winner of the checkpoint's own generation; refuses to substitute ``population[0]``."""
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
    ckpt_gen = int(ckpt.get("generation", -1))
    lineage_path = run_dir / "lineage.json"
    lineage = json.loads(lineage_path.read_text(encoding="utf-8")) if lineage_path.exists() else []
    picked = select_lineage_winner(lineage, ckpt_gen)
    winner = None
    if picked is not None:
        winner = next((g for g in population if g.genome_id == picked[0]), None)
    if winner is None or picked is None:
        raise RuntimeError(
            f"Could not identify the lineage winner for {ckpt_path}: lineage.json is missing or empty, or its "
            f"top genome_id is not in the checkpoint population. Refusing to substitute population[0]."
        )
    meta = {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "generation": ckpt_gen,
        "genome_id": int(winner.genome_id),
        "bald_score": picked[1],
        "color_mode": cppn_cfg.color_mode,
        "render_size": cppn_cfg.render_size,
        "num_nodes": winner.num_nodes,
        "num_enabled_conns": winner.num_enabled_conns,
        "max_depth": winner.max_depth,
    }
    return winner, renderer, meta


# ---------------------------------------------------------------------------
# Multi-seed mode: argument resolution and aggregation (pure functions)
# ---------------------------------------------------------------------------

SINGLE_HERO_OUTPUT_DIR = "outputs/paper1/weight_space"
MATCHED_GENERATIONS = 150
MATCHED_CKPT_NAME = f"gen_{MATCHED_GENERATIONS - 1:04d}.pt"
DEFAULT_UFR_RUNS_DIR = "outputs/paper1/ufr_forgetting/runs"
DEFAULT_ABLATION_RUNS_DIR = "outputs/paper1/ablations_5seed/runs"
# Twin restart target of the multi-seed mode: the 40 dB target the stage 2 decisions fixed.
MULTISEED_TWIN_TARGET_PSNR = 40.0
TWIN_STEPS = 1500
TWIN_LR = 0.02
TWIN_MAX_RESTARTS = 3
PROBE_RENDER_SIZE = 112
PROBE_TOP_K = 8
# Table 1 regimes probed per seed: condition key -> run_ablations.py regime name.
ABLATION_CONDITIONS: dict[str, str] = {
    "efe_ablation_rgb": "full_rff_blr",
    "baseline_a_pixel_surprisal": "baseline_a_pixel_surprisal",
    "baseline_b_asal_knn": "baseline_b_asal_knn",
}
# Per-seed condition keys, in the order of the single-hero mode.
CONDITION_KEYS: tuple[str, ...] = (
    "efe_hero_hsv",
    "sgd_twin_hero_hsv",
    "efe_ablation_rgb",
    "sgd_twin_ablation_rgb",
    "baseline_b_asal_knn",
    "baseline_a_pixel_surprisal",
    "random_matched_cppn",
)
# Report metrics compared across seeds and whether higher is better.
AGGREGATE_METRICS: dict[str, bool] = {
    "mean_path_straightness": True,
    "axis_effective_rank": True,
    "mean_semantic_range": True,
    "mean_off_diag_cosine": False,
    "mean_mid_sweep_jitter": False,
}
# (comparison name, condition a, condition b, twin condition whose parity filters the seeds or None).
AGGREGATE_COMPARISONS: tuple[tuple[str, str, str, str | None], ...] = (
    ("efe_hero_hsv_vs_sgd_twin", "efe_hero_hsv", "sgd_twin_hero_hsv", "sgd_twin_hero_hsv"),
    ("efe_ablation_rgb_vs_sgd_twin", "efe_ablation_rgb", "sgd_twin_ablation_rgb", "sgd_twin_ablation_rgb"),
    ("efe_ablation_rgb_vs_baseline_a", "efe_ablation_rgb", "baseline_a_pixel_surprisal", None),
    ("efe_ablation_rgb_vs_baseline_b", "efe_ablation_rgb", "baseline_b_asal_knn", None),
    ("efe_hero_hsv_vs_baseline_a", "efe_hero_hsv", "baseline_a_pixel_surprisal", None),
    ("efe_hero_hsv_vs_baseline_b", "efe_hero_hsv", "baseline_b_asal_knn", None),
)


@dataclasses.dataclass(frozen=True)
class MultiSeedPlan:
    """Resolved multi-seed run: seeds and absolute folders."""

    seeds: tuple[int, ...]
    output_dir: Path
    ufr_runs_dir: Path
    ablation_runs_dir: Path

    def hero_location(self, seed: int) -> tuple[Path, str]:
        """``(run_dir, ckpt_name)`` of a seed's EFE hero at the matched ``gen_0149`` checkpoint."""
        if int(seed) == 42:
            return ROOT / "outputs" / "paper1" / "hero_run", MATCHED_CKPT_NAME
        return self.ufr_runs_dir / f"full_rff_blr_hsv_seed{int(seed)}", MATCHED_CKPT_NAME

    def ablation_run_dir(self, regime: str, seed: int) -> Path:
        """Table 1 run folder of ``regime`` and ``seed`` (``run_ablations.py`` layout)."""
        return self.ablation_runs_dir / f"{regime}_seed{int(seed)}"


def final_checkpoint_name(names: Iterable[str]) -> str:
    """Highest-generation ``gen_NNNN.pt`` among ``names`` (the run's final checkpoint)."""
    gens: list[tuple[int, str]] = []
    for n in names:
        if n.startswith("gen_") and n.endswith(".pt") and n[4:-3].isdigit():
            gens.append((int(n[4:-3]), n))
    if not gens:
        raise FileNotFoundError(f"no gen_NNNN.pt checkpoint among {sorted(names)}")
    return max(gens)[1]


def build_parser() -> argparse.ArgumentParser:
    """CLI: no seed option runs the single-hero default; ``--seeds``/``--seed-preset`` the multi-seed mode."""
    parser = argparse.ArgumentParser(description="Phase 6 Weight-Space Disentanglement Experiment")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Multi-seed mode: hero seeds (seed 42 reads outputs/paper1/hero_run). Omit for the single-hero run.")
    add_seed_preset_argument(parser)
    parser.add_argument("--output-dir", type=str, default=None,
                        help=f"Multi-seed mode only: repo-relative output folder (required; never {SINGLE_HERO_OUTPUT_DIR}).")
    parser.add_argument("--ufr-runs-dir", type=str, default=None,
                        help=f"Multi-seed mode: run_ufr_forgetting.py runs folder for every seed but 42 "
                             f"(default {DEFAULT_UFR_RUNS_DIR}).")
    parser.add_argument("--ablation-runs-dir", type=str, default=None,
                        help=f"Multi-seed mode: run_ablations.py runs folder of the Table 1 ablation "
                             f"(default {DEFAULT_ABLATION_RUNS_DIR}).")
    return parser


def resolve_multiseed_plan(args: argparse.Namespace, *, root: Path = ROOT) -> MultiSeedPlan | None:
    """``None`` for the single-hero default, else the multi-seed plan.

    Raises ``ValueError`` when a multi-seed folder option is given without seeds, when ``--output-dir``
    is missing, or when it is (or nests with) the single-hero folder.
    """
    multi = args.seeds is not None or bool(args.seed_preset)
    folder_opts = [f for f, v in (("--output-dir", args.output_dir), ("--ufr-runs-dir", args.ufr_runs_dir),
                                  ("--ablation-runs-dir", args.ablation_runs_dir)) if v is not None]
    if not multi:
        if folder_opts:
            raise ValueError(f"{folder_opts} need --seeds or --seed-preset; the single-hero run has fixed inputs and "
                             f"writes {SINGLE_HERO_OUTPUT_DIR}")
        return None
    seeds = resolve_seeds(args.seeds, args.seed_preset, [])
    if not seeds:
        raise ValueError("multi-seed mode needs at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    if args.output_dir is None:
        raise ValueError("multi-seed mode needs --output-dir")
    out_rel = args.output_dir.replace("\\", "/").rstrip("/")
    single = SINGLE_HERO_OUTPUT_DIR
    if out_rel == single or out_rel.startswith(single + "/") or single.startswith(out_rel + "/"):
        raise ValueError(f"--output-dir {args.output_dir} overlaps the single-hero folder {single}")
    return MultiSeedPlan(
        seeds=tuple(int(s) for s in seeds),
        output_dir=root / out_rel,
        ufr_runs_dir=root / (args.ufr_runs_dir or DEFAULT_UFR_RUNS_DIR),
        ablation_runs_dir=root / (args.ablation_runs_dir or DEFAULT_ABLATION_RUNS_DIR),
    )


def multiseed_fit_gap(per_seed: Mapping[int, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """``fit_gap`` block over every evolved genome of every seed (labels ``seed{seed}/{condition}``)."""
    per_genome: dict[str, dict[str, Mapping[str, Any]]] = {}
    for seed in sorted(per_seed):
        conds = per_seed[seed]
        for evolved, twin in (("efe_hero_hsv", "sgd_twin_hero_hsv"), ("efe_ablation_rgb", "sgd_twin_ablation_rgb")):
            if twin in conds:
                per_genome[f"seed{seed}/{evolved}"] = {"sgd_twin": conds[twin]["twin_info"]}
    return fit_gap_block(per_genome, required_families=["sgd_twin"], twin_kind="exact-topology sparse SGD twin")


def aggregate_multiseed(per_seed: Mapping[int, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    r"""Pool the per-seed reports.

    ``per_seed[seed][condition]`` holds ``"report"`` (a ``GenomeWeightSpaceReport.to_dict()``) and, for
    twin conditions, ``"excluded_from_comparison"``. Returns per-condition mean and sample SD of every
    :data:`AGGREGATE_METRICS` entry and, per :data:`AGGREGATE_COMPARISONS` entry, the paired comparison
    $d_s = a_s - b_s$ over the usable seeds (``efe_picbreeder.stats.paired_comparison``: exact sign-flip
    p-values and a paired t interval). Twin comparisons use only the seeds whose twin meets parity;
    baseline comparisons use every seed. Seeds with a non-finite value of a metric are dropped from
    that metric's comparison and listed.
    """
    seeds = sorted(int(s) for s in per_seed)
    conditions: dict[str, dict[str, Any]] = {}
    for cond in CONDITION_KEYS:
        have = [s for s in seeds if cond in per_seed[s]]
        if not have:
            continue
        metrics: dict[str, Any] = {}
        for m in AGGREGATE_METRICS:
            vals = [float(per_seed[s][cond]["report"][m]) for s in have]
            finite = [v for v in vals if math.isfinite(v)]
            metrics[m] = {"n": len(finite), "mean": float(np.mean(finite)) if finite else math.nan,
                          "sd": sample_sd(finite) if finite else math.nan}
        conditions[cond] = {"seeds": have, "metrics": metrics}

    comparisons: dict[str, Any] = {}
    for name, a, b, twin in AGGREGATE_COMPARISONS:
        paired = [s for s in seeds if a in per_seed[s] and b in per_seed[s]]
        excluded = [s for s in paired if twin is not None and bool(per_seed[s][twin].get("excluded_from_comparison", True))]
        usable = [s for s in paired if s not in excluded]
        entry: dict[str, Any] = {
            "a": a, "b": b, "parity_filtered": twin is not None, "seeds": usable,
            "seeds_excluded_by_parity": excluded, "metrics": {},
        }
        for m, higher in AGGREGATE_METRICS.items():
            pairs = [(s, float(per_seed[s][a]["report"][m]), float(per_seed[s][b]["report"][m])) for s in usable]
            dropped = [s for s, x, y in pairs if not (math.isfinite(x) and math.isfinite(y))]
            kept = [(s, x, y) for s, x, y in pairs if s not in dropped]
            if not kept:
                entry["metrics"][m] = {"n": 0, "seeds_dropped_non_finite": dropped}
                continue
            cmp = paired_comparison([x for _, x, _ in kept], [y for _, _, y in kept], higher_is_better=higher)
            cmp["seeds_dropped_non_finite"] = dropped
            entry["metrics"][m] = cmp
        comparisons[name] = entry
    return {
        "seeds": seeds,
        "metrics_higher_is_better": dict(AGGREGATE_METRICS),
        "conditions": conditions,
        "paired_comparisons": comparisons,
        "multiplicity": "none: each comparison and metric is reported on its own, with no correction",
    }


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


def _probe(genome: Genome, renderer: CPPNRenderer, encoder: DINOv2Encoder, deltas: torch.Tensor) -> GenomeWeightSpaceReport:
    """Coordinate weight sweeps of one genome with the settings of the single-hero mode."""
    return analyze_genome_weight_space(
        genome, renderer, encoder, deltas=deltas, top_k=PROBE_TOP_K, render_size=PROBE_RENDER_SIZE
    )


def _twin_entry(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: DINOv2Encoder,
    deltas: torch.Tensor,
    meta: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Train the exact-topology sparse SGD twin at the recorded 40 dB target and probe it."""
    t0 = time.perf_counter()
    twin, info = train_sgd_twin(
        genome, renderer, steps=TWIN_STEPS, lr=TWIN_LR, render_size=PROBE_RENDER_SIZE, seed=int(seed),
        target_psnr=MULTISEED_TWIN_TARGET_PSNR, max_restarts=TWIN_MAX_RESTARTS,
    )
    report = _probe(twin, renderer, encoder, deltas)
    parity = genome_parity_record({"sgd_twin": info})
    print(f"    twin: R^2={info['r2']:.4f}, PSNR={info['psnr']:.2f} dB, restarts={info['restarts_used']} "
          f"({time.perf_counter() - t0:.1f}s) -> {'parity' if parity['genome_ok'] else 'EXCLUDED (misses parity)'}")
    twin_info = {k: info[k] for k in ("psnr", "r2", "mse", "restarts_used") if k in info}
    return {
        "meta": {**meta, "source": "sgd_twin", "sgd_psnr": info["psnr"], "sgd_r2": info["r2"], "sgd_mse": info["mse"],
                 "sgd_restarts": info["restarts_used"], "twin_init_seed": int(seed),
                 "target_psnr": MULTISEED_TWIN_TARGET_PSNR},
        "report": report.to_dict(),
        "twin_info": twin_info,
        "twin_parity": parity,
        "excluded_from_comparison": not parity["genome_ok"],
    }


def run_seed(
    plan: MultiSeedPlan,
    seed: int,
    encoder: DINOv2Encoder,
    device: torch.device,
    deltas: torch.Tensor,
) -> dict[str, dict[str, Any]]:
    """All probes of one seed: hero and its twin, RGB EFE genome and its twin, both baselines, random init."""
    out: dict[str, dict[str, Any]] = {}
    run_dir, ckpt = plan.hero_location(seed)
    print(f"\n[seed {seed}] EFE hero {run_dir.relative_to(ROOT)} {ckpt}")
    hero, hero_renderer, hero_meta = load_winner_from_run(run_dir, ckpt, device, match_checkpoint_generation=True)
    hero_meta = {**hero_meta, "seed": int(seed)}
    out["efe_hero_hsv"] = {"meta": hero_meta, "report": _probe(hero, hero_renderer, encoder, deltas).to_dict()}
    out["sgd_twin_hero_hsv"] = _twin_entry(hero, hero_renderer, encoder, deltas, hero_meta, seed)

    loaded: dict[str, tuple[Genome, CPPNRenderer, dict[str, Any]]] = {}
    for cond, regime in ABLATION_CONDITIONS.items():
        rd = plan.ablation_run_dir(regime, seed)
        ckpt_dir = rd / "checkpoints"
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Missing Table 1 run for {regime} seed {seed}: {ckpt_dir}")
        name = final_checkpoint_name(p.name for p in ckpt_dir.iterdir())
        print(f"[seed {seed}] {cond}: {rd.relative_to(ROOT)} {name}")
        g, r, meta = load_winner_from_run(rd, name, device, match_checkpoint_generation=True)
        meta = {**meta, "seed": int(seed), "regime": regime}
        loaded[cond] = (g, r, meta)
        out[cond] = {"meta": meta, "report": _probe(g, r, encoder, deltas).to_dict()}
    abl, abl_renderer, abl_meta = loaded["efe_ablation_rgb"]
    out["sgd_twin_ablation_rgb"] = _twin_entry(abl, abl_renderer, encoder, deltas, abl_meta, seed)

    rand_seed = 1234 + int(seed)
    rand = create_matched_random_genome(hero, seed=rand_seed, weight_std=1.0, bias_std=0.5)
    out["random_matched_cppn"] = {
        "meta": {**hero_meta, "source": "random_matched_topology", "seed": int(seed), "init_seed": rand_seed},
        "report": _probe(rand, hero_renderer, encoder, deltas).to_dict(),
    }
    return {k: out[k] for k in CONDITION_KEYS}


def main_multiseed(plan: MultiSeedPlan, device: torch.device) -> None:
    """Multi-seed mode: probes per seed, then ``summary.json`` with fit gap, parity and aggregate."""
    t_start = time.perf_counter()
    out_dir = plan.output_dir
    (out_dir / "per_seed").mkdir(parents=True, exist_ok=True)
    print(f"[Phase 6, multi-seed] seeds={list(plan.seeds)} -> {out_dir.relative_to(ROOT)}; twins toward "
          f"{MULTISEED_TWIN_TARGET_PSNR:.0f} dB (stage 2 decision)")
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls")
    deltas = torch.linspace(-2.0, 2.0, steps=21)
    per_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for seed in plan.seeds:
        t_seed = time.perf_counter()
        per_seed[int(seed)] = run_seed(plan, int(seed), encoder, device, deltas)
        (out_dir / "per_seed" / f"seed{seed}.json").write_text(
            json.dumps({"seed": int(seed), "wall_time_s": time.perf_counter() - t_seed, "conditions": per_seed[int(seed)]},
                       indent=2),
            encoding="utf-8",
        )

    twin_keys = ("sgd_twin_hero_hsv", "sgd_twin_ablation_rgb")
    parity_records = [per_seed[s][k]["twin_parity"] for s in sorted(per_seed) for k in twin_keys]
    parity_summary = summarize_parity(parity_records)
    parity_summary["excluded"] = [f"seed{s}/{k}" for s in sorted(per_seed) for k in twin_keys
                                  if per_seed[s][k]["excluded_from_comparison"]]
    wall_s = time.perf_counter() - t_start
    summary = {
        "experiment": "phase6_weight_space_disentanglement_multiseed",
        "seeds": list(plan.seeds),
        "inputs": {
            "hero": f"seed 42: outputs/paper1/hero_run; other seeds: {plan.ufr_runs_dir.relative_to(ROOT).as_posix()}"
                    f"/full_rff_blr_hsv_seed{{seed}}; checkpoint {MATCHED_CKPT_NAME}, winner of that generation",
            "ablation_runs_dir": plan.ablation_runs_dir.relative_to(ROOT).as_posix(),
            "ablation_regimes": dict(ABLATION_CONDITIONS),
            "ablation_checkpoint": "final checkpoint of each run (highest gen_*.pt)",
        },
        "twin_training": {
            "kind": "exact-topology sparse SGD twin", "steps": TWIN_STEPS, "lr": TWIN_LR,
            "render_size": PROBE_RENDER_SIZE, "target_psnr": MULTISEED_TWIN_TARGET_PSNR,
            "max_restarts": TWIN_MAX_RESTARTS, "init_seed": "the hero seed",
            "note": "40 dB is the twin target fixed by the stage 2 decisions of 2026-12-09",
        },
        "twin_parity": {"criterion": parity_criterion(), **parity_summary},
        "fit_gap": multiseed_fit_gap(per_seed),
        "aggregate": aggregate_multiseed(per_seed),
        "encoder": "facebook/dinov2-small (cls)",
        "sweep_deltas": [-2.0, 2.0, 21],
        "top_k": PROBE_TOP_K,
        "wall_time_s": wall_s,
        "per_seed": {str(s): per_seed[s] for s in sorted(per_seed)},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Parity] excluded {parity_summary['num_excluded']}/{parity_summary['num_genomes']} twins {parity_summary['excluded']}")
    print(f"\n[Done] Phase 6 multi-seed complete in {wall_s:.1f}s -> {out_dir}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = resolve_multiseed_plan(args)
    except ValueError as exc:
        parser.error(str(exc))
    if plan is not None:
        main_multiseed(plan, resolve_device(args.device))
        return

    t_start = time.perf_counter()
    device = resolve_device(args.device)
    out_dir = ROOT / "outputs" / "paper1" / "weight_space"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Phase 6] Loading frozen DINOv2-S/14 encoder on {device}...")
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls")
    deltas = torch.linspace(-2.0, 2.0, steps=21)

    results: dict[str, dict[str, Any]] = {}

    # 1. EFE Hero Run (HSV, Gen 199) + SGD Twin
    print("\n[1/5] Loading EFE Hero Run (HSV, Gen 199)...")
    hero_genome, hero_renderer, hero_meta = load_winner_from_run(
        ROOT / "outputs" / "paper1" / "hero_run", "gen_0199.pt", device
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
        ROOT / "outputs" / "paper1" / "ablations" / "runs" / "full_rff_blr_seed42", "gen_0099.pt", device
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
        ROOT / "outputs" / "paper1" / "ablations" / "runs" / "baseline_b_asal_knn_seed42", "gen_0099.pt", device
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
        ROOT / "outputs" / "paper1" / "ablations" / "runs" / "baseline_a_pixel_surprisal_seed42", "gen_0099.pt", device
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

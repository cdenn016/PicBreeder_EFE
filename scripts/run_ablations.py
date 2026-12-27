"""Phase 4 Controlled Ablations Harness for EFE-Picbreeder (5-Seed x 200-Gen Ready).

Runs a strictly matched-budget, multi-seed comparison across 5 regimes:
1. ``baseline_a_pixel_surprisal`` — Static Pixel Surprisal (pixel reconstruction MSE)
2. ``baseline_b_asal_knn``        — ASAL-style Frozen DINOv2 k-NN Novelty (k=15)
3. ``baseline_c_no_replay``       — Anchored Heteroscedastic RND Ensemble WITHOUT Replay
4. ``full_ensemble_replay``       — Anchored Heteroscedastic RND Ensemble WITH 50/50 Replay
5. ``full_rff_blr``               — Multi-Scale RFF-BLR / Exact Online GP + Spatial Jitter

Key features:
- Early CPU thread pinning via ``--num-threads`` (sets ``OMP_NUM_THREADS``,
  ``MKL_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` before importing NumPy/PyTorch, plus
  ``torch.set_num_threads`` and ``torch.set_num_interop_threads(1)``).
- Optional Zen-5/AVX-512 ``cpu_bf16`` acceleration (enabled by default; disable with
  ``--no-cpu-bf16``).
- Per-run ``--resume`` skipping verified via ``metrics.jsonl`` length and final
  checkpoint ``checkpoints/gen_{G-1:04d}.pt``.
- Uniform independent semantic evaluation in BOTH frozen DINOv2
  (``facebook/dinov2-small``, d=384) and frozen CLIP
  (``openai/clip-vit-base-patch32``, d=512) on every run's final evolved population,
  plus uniform DINOv2 archive coverage/revisit evaluation even for pixel-space
  Baseline A.
- Complete multi-seed statistics computed from exact raw floats (mean, sample SD
  ``ddof=1``, population SD ``ddof=0``, min, max, per-seed values) and paired
  comparisons (exact paired seed win counts, exact ``2^n`` sign-flip permutation
  p-values, paired Wilcoxon signed-rank p-values, and paired Student-t 95%
  intervals on the mean difference).
- Strictly repo-relative POSIX paths in all saved JSON, CSV, and figure metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _extract_early_num_threads(argv: list[str], default: int = 3) -> int | None:
    """Parse ``--num-threads`` before importing NumPy/PyTorch so BLAS/OpenMP honour it."""
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            try:
                val = int(argv[i + 1])
                return val if val > 0 else None
            except ValueError:
                return default
        if tok.startswith("--num-threads="):
            try:
                val = int(tok.split("=", 1)[1])
                return val if val > 0 else None
            except ValueError:
                return default
    return default


def _apply_early_thread_env(num_threads: int | None) -> None:
    if num_threads is not None and num_threads > 0:
        val = str(num_threads)
        os.environ["OMP_NUM_THREADS"] = val
        os.environ["MKL_NUM_THREADS"] = val
        os.environ["OPENBLAS_NUM_THREADS"] = val
        os.environ["NUMEXPR_NUM_THREADS"] = val


_EARLY_NUM_THREADS = _extract_early_num_threads(sys.argv[1:])
if _EARLY_NUM_THREADS is not None:
    _apply_early_thread_env(_EARLY_NUM_THREADS)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import (
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
)
from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats
from efe_picbreeder.encoder import CLIPEncoder, DINOv2Encoder, PixelEncoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds
from efe_picbreeder.stats import paired_t_interval, sign_flip_pvalues

REPO_ROOT = Path(__file__).resolve().parent.parent

REGIMES: list[tuple[str, str, str]] = [
    ("baseline_a_pixel_surprisal", "configs/baseline_a_pixel_surprisal.yaml", "Baseline A: Pixel Surprisal"),
    ("baseline_b_asal_knn", "configs/baseline_b_asal_knn.yaml", "Baseline B: ASAL DINOv2 k-NN"),
    ("baseline_c_no_replay", "configs/baseline_c_no_replay.yaml", "Baseline C: RND No Replay"),
    ("full_ensemble_replay", "configs/ensemble_rnd_dinov2.yaml", "Full Model: RND + Replay"),
    ("full_rff_blr", "configs/default_rff_dinov2.yaml", "Full Model: Exact RFF-BLR"),
]

# Stage 2 control regimes. They are never part of the default run; select them with ``--regimes``.
EXTRA_REGIMES: list[tuple[str, str, str]] = [
    (
        "baseline_b_asal_knn_jitter",
        "configs/baseline_b_asal_knn_jitter.yaml",
        "Baseline B-jit: ASAL k-NN / Jitter Term",
    ),
    ("full_exact_gp", "configs/exact_gp_dinov2.yaml", "Full Model: Exact-Kernel GP"),
]
ALL_REGIMES: list[tuple[str, str, str]] = REGIMES + EXTRA_REGIMES
DEFAULT_SEEDS: list[int] = [42, 137, 256, 512, 1024]

# Two-line tick labels for the bar panel; each line stays short enough that seven
# regimes fit side by side without overlapping.
SHORT_LABELS: dict[str, str] = {
    "baseline_a_pixel_surprisal": "A: pixel\nsurprisal",
    "baseline_b_asal_knn": "B: ASAL\nk-NN",
    "baseline_c_no_replay": "C: RND,\nno replay",
    "full_ensemble_replay": "RND +\nreplay",
    "full_rff_blr": "RFF-BLR\n(ours)",
    "baseline_b_asal_knn_jitter": "ASAL +\nshift pen.",
    "full_exact_gp": "Exact\nGP",
}

# Legend labels of the curve panels. The rank-p RFF-BLR posterior is not an exact
# Bayesian observer, so its label does not say "exact"; the GP control is exact.
FIGURE_LABELS: dict[str, str] = {
    "baseline_a_pixel_surprisal": "A: pixel surprisal",
    "baseline_b_asal_knn": "B: ASAL k-NN",
    "baseline_c_no_replay": "C: RND, no replay",
    "full_ensemble_replay": "RND + replay",
    "full_rff_blr": "RFF-BLR (ours)",
    "baseline_b_asal_knn_jitter": "ASAL + shift penalty (control)",
    "full_exact_gp": "Exact GP (control)",
}


def ablation_figure_title(n_regimes: int, n_seeds: int, generations: int) -> str:
    """Title of the Table 1 trajectory figure, built from the regimes and seeds actually plotted."""
    return (
        f"EFE-Picbreeder Selector Comparison ({n_regimes} Regimes, {n_seeds} Seeds x "
        f"{generations} Generations, Mean ± 1 SD)"
    )


def load_ablation_runs_for_plot(
    runs_dir: Path,
    regimes: list[str],
    seeds: list[int],
    generations: int,
) -> tuple[
    dict[str, list[list[dict[str, Any]]]],
    dict[str, list[dict[str, Any]]],
    list[tuple[str, str, str]],
]:
    """Rebuild the inputs of :func:`save_ablation_curves` from completed run folders.

    Each run folder ``<runs_dir>/<regime>_seed<seed>`` holds ``metrics.jsonl`` (one record
    per generation), ``eval_summary.json`` (the final-population evaluation) and, for the
    pixel regime, ``uniform_dinov2_archive.json`` (the archive re-encoded in DINOv2 space).
    The uniform curves are attached to the per-generation records exactly as the harness
    attaches them after a run. Nothing is evolved or re-encoded.

    Raises:
        FileNotFoundError: if a regime and seed has no run folder or no metrics.
        KeyError: if a regime is not a known ablation regime.
    """
    regime_meta = {r[0]: r for r in ALL_REGIMES}
    active_regimes = [regime_meta[r] for r in regimes]
    per_regime_curves: dict[str, list[list[dict[str, Any]]]] = {r: [] for r in regimes}
    per_regime_eval: dict[str, list[dict[str, Any]]] = {r: [] for r in regimes}
    for regime in regimes:
        for seed in seeds:
            run_dir = runs_dir / f"{regime}_seed{seed}"
            metrics_path = run_dir / "metrics.jsonl"
            eval_path = run_dir / "eval_summary.json"
            if not metrics_path.exists() or not eval_path.exists():
                raise FileNotFoundError(f"missing metrics or eval summary in {run_dir}")
            metrics_hist = _load_jsonl(metrics_path)[:generations]
            uniform_path = run_dir / "uniform_dinov2_archive.json"
            if uniform_path.exists():
                uniform = json.loads(uniform_path.read_text(encoding="utf-8"))
                for key in ("effective_rank", "koleo_entropy", "revisit_rate"):
                    curve = uniform.get(f"curve_dinov2_{key}", [])
                    for t, rec in enumerate(metrics_hist):
                        if t < len(curve):
                            rec[f"uniform_dinov2_{key}"] = curve[t]
            per_regime_curves[regime].append(metrics_hist)
            per_regime_eval[regime].append(json.loads(eval_path.read_text(encoding="utf-8")))
    return per_regime_curves, per_regime_eval, active_regimes

REGIME_COLORS: dict[str, str] = {
    "baseline_a_pixel_surprisal": "#6b7280",  # slate gray
    "baseline_b_asal_knn": "#d97706",         # amber/orange
    "baseline_c_no_replay": "#dc2626",        # crimson red
    "full_ensemble_replay": "#2563eb",        # royal blue
    "full_rff_blr": "#059669",                # emerald green
    "baseline_b_asal_knn_jitter": "#92400e",  # dark amber
    "full_exact_gp": "#7c3aed",               # violet
}

LOWER_IS_BETTER_METRICS: set[str] = {
    "mean_revisit_rate_lag10",
    "max_revisit_rate_lag10",
    "uniform_dinov2_mean_revisit_rate_lag10",
    "uniform_dinov2_max_revisit_rate_lag10",
    "final_mean_jitter_var",
    "final_max_jitter_var",
    "wall_time_s",
}

PAIRED_COMPARISONS: list[tuple[str, str, str]] = [
    ("full_rff_blr_vs_baseline_a", "full_rff_blr", "baseline_a_pixel_surprisal"),
    ("full_rff_blr_vs_baseline_b", "full_rff_blr", "baseline_b_asal_knn"),
    ("full_rff_blr_vs_baseline_c", "full_rff_blr", "baseline_c_no_replay"),
    ("full_rff_blr_vs_full_ensemble", "full_rff_blr", "full_ensemble_replay"),
    ("full_ensemble_vs_baseline_c", "full_ensemble_replay", "baseline_c_no_replay"),
    # Stage 2 controls; skipped when either regime was not run.
    ("full_rff_blr_vs_baseline_b_jitter", "full_rff_blr", "baseline_b_asal_knn_jitter"),
    ("baseline_b_jitter_vs_baseline_b", "baseline_b_asal_knn_jitter", "baseline_b_asal_knn"),
    ("full_rff_blr_vs_full_exact_gp", "full_rff_blr", "full_exact_gp"),
]


def _configure_torch_threads(num_threads: int | None) -> int:
    """Apply PyTorch intra-op and inter-op CPU thread pinning safely."""
    if num_threads is not None and num_threads > 0:
        _apply_early_thread_env(num_threads)
        torch.set_num_threads(int(num_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    return int(torch.get_num_threads())


def _to_repo_relative_posix(path: Path) -> str:
    """Convert any path inside the repository to a repo-relative POSIX string."""
    resolved = path.resolve()
    root_resolved = REPO_ROOT.resolve()
    try:
        rel = resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to serialize path outside repository root: {resolved.name}"
        ) from exc
    return rel.as_posix()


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


def _count_unique_archived_genomes(lineage_path: Path) -> float:
    """Count distinct winner genome_ids recorded in ``lineage.json``."""
    if not lineage_path.exists():
        return 0.0
    try:
        entries = json.loads(lineage_path.read_text(encoding="utf-8"))
        return float(len({int(e["genome_id"]) for e in entries if "genome_id" in e}))
    except Exception:
        return 0.0


def _exact_paired_sign_flip_pvalues(diffs: np.ndarray) -> dict[str, float]:
    """Exact paired sign-flip permutation p-values over all ``2^n`` sign flips.

    C5: Returns ``float('nan')`` p-values if any input is non-finite (never p=0.0),
    and always reports ``n_valid``.
    """
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(d.size)
    n_valid = int(np.isfinite(d).sum())
    if n == 0:
        return {
            "two_sided": 1.0,
            "one_sided_a_gt_b": 1.0,
            "one_sided_a_lt_b": 1.0,
            "num_flips": 0,
            "n_valid": 0,
        }
    if n_valid < n:
        return {
            "two_sided": float("nan"),
            "one_sided_a_gt_b": float("nan"),
            "one_sided_a_lt_b": float("nan"),
            "num_flips": 0,
            "n_valid": n_valid,
        }
    t_obs = float(np.mean(d))
    if np.all(np.abs(d) <= 1e-15):
        return {
            "two_sided": 1.0,
            "one_sided_a_gt_b": 1.0,
            "one_sided_a_lt_b": 1.0,
            "num_flips": int(1 << n),
            "n_valid": n_valid,
        }

    num_flips = int(1 << n)
    p_two, p_gt, p_lt = sign_flip_pvalues(d)
    return {
        "two_sided": p_two,
        "one_sided_a_gt_b": p_gt,
        "one_sided_a_lt_b": p_lt,
        "num_flips": num_flips,
        "n_valid": n_valid,
    }


def _paired_wilcoxon(diffs: np.ndarray) -> tuple[float | None, float]:
    """Two-sided paired Wilcoxon signed-rank test handling zero-diff edge cases."""
    nonzero = diffs[np.abs(diffs) > 1e-15]
    if nonzero.size == 0:
        return None, 1.0
    try:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", method="auto")
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return None, 1.0


PIXEL_REGIME: str = "baseline_a_pixel_surprisal"


def _paired_t_ci95(diffs: np.ndarray) -> tuple[float, float]:
    """Paired Student-t 95% interval on the mean difference; ``(nan, nan)`` if any diff is non-finite."""
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    if d.size == 0 or not np.all(np.isfinite(d)):
        return float("nan"), float("nan")
    return paired_t_interval(d, confidence=0.95)


def compute_paired_comparisons(
    per_regime_eval: dict[str, list[dict[str, float]]],
    seeds: list[int],
    metric_keys: list[str],
) -> dict[str, Any]:
    """Compute exact raw-float paired comparisons across matched seeds."""
    results: dict[str, Any] = {}
    n_seeds = len(seeds)

    for comp_key, reg_a, reg_b in PAIRED_COMPARISONS:
        if reg_a not in per_regime_eval or reg_b not in per_regime_eval:
            continue
        runs_a = per_regime_eval[reg_a]
        runs_b = per_regime_eval[reg_b]
        if len(runs_a) != n_seeds or len(runs_b) != n_seeds:
            continue

        comp_metrics: dict[str, Any] = {}
        for k in metric_keys:
            a_vals = np.array([float(r[k]) for r in runs_a], dtype=np.float64)
            b_vals = np.array([float(r[k]) for r in runs_b], dtype=np.float64)
            diffs = a_vals - b_vals

            mean_a = float(np.mean(a_vals))
            mean_b = float(np.mean(b_vals))
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1)) if n_seeds > 1 else 0.0
            median_diff = float(np.median(diffs))

            ratio = float(mean_a / mean_b) if abs(mean_b) > 1e-12 else None
            pct_change = float(100.0 * (mean_a - mean_b) / abs(mean_b)) if abs(mean_b) > 1e-12 else None

            tol = 1e-15
            wins_gt = int(np.sum(diffs > tol))
            wins_lt = int(np.sum(diffs < -tol))
            ties = int(n_seeds - wins_gt - wins_lt)
            lower_better = k in LOWER_IS_BETTER_METRICS
            fav_wins = wins_lt if lower_better else wins_gt

            perm = _exact_paired_sign_flip_pvalues(diffs)
            w_stat, w_p = _paired_wilcoxon(diffs)
            ci_lo, ci_hi = _paired_t_ci95(diffs)

            # the pixel regime's native archive is in pixel space; its DINOv2 values are the uniform_archive_* metrics
            cross_space = k.startswith("archive_") and PIXEL_REGIME in (reg_a, reg_b)
            comp_metrics[k] = {
                **({"cross_space": True} if cross_space else {}),
                "direction": "lower_is_better" if lower_better else "higher_is_better",
                "mean_a": mean_a,
                "mean_b": mean_b,
                "mean_diff": mean_diff,
                "std_diff_ddof1": std_diff,
                "median_diff": median_diff,
                "ratio_a_over_b": ratio,
                "pct_change_vs_b": pct_change,
                "per_seed_diffs": {str(s): float(d) for s, d in zip(seeds, diffs)},
                "wins_a_gt_b": wins_gt,
                "wins_a_lt_b": wins_lt,
                "ties": ties,
                "favorable_wins": fav_wins,
                "n_seeds": n_seeds,
                "exact_sign_flip_p_two_sided": perm["two_sided"],
                "exact_sign_flip_p_one_sided_a_gt_b": perm["one_sided_a_gt_b"],
                "exact_sign_flip_p_one_sided_a_lt_b": perm["one_sided_a_lt_b"],
                "exact_sign_flip_p_one_sided_favorable": (
                    perm["one_sided_a_lt_b"] if lower_better else perm["one_sided_a_gt_b"]
                ),
                "wilcoxon_stat": w_stat,
                "wilcoxon_p_two_sided": w_p,
                "ci95_diff": [ci_lo, ci_hi],
                "ci_method": "paired_t",
            }

        results[comp_key] = {
            "regime_a": reg_a,
            "regime_b": reg_b,
            "seeds": list(seeds),
            "metrics": comp_metrics,
        }

    return results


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

    fig, axes = plt.subplots(rows, cols, figsize=(1.85 * cols, 2.35 * rows), dpi=150)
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
            ax.set_title(f"Gen {gen}\nH={meta['hidden']} E={meta['conns']}", fontsize=7.5)

    if rows == 2:
        for c in range(cols):
            ax = axes[1, c]
            ax.axis("off")
            if c < n_bot:
                gen, img, meta = traced_chain[c]
                arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                ax.imshow(arr)
                ax.set_title(f"Anc g{gen}\nH={meta['hidden']} E={meta['conns']}", fontsize=7.5)

    fig.suptitle(
        f"{regime_label} (seed={seed}) — Milestone Winners (top) & Traced Ancestry (bottom)",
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
    seeds: list[int],
    generations: int,
    active_regimes: list[tuple[str, str, str]],
) -> Path:
    """Save the 6-panel selector-comparison figure over all plotted regimes and seeds (mean ± 1 SD, ddof=1)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_seeds = len(seeds)
    ddof = 1 if n_seeds > 1 else 0

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=220)
    labels = {r[0]: FIGURE_LABELS.get(r[0], r[2]) for r in active_regimes}
    reg_order = [r[0] for r in active_regimes if r[0] in per_regime_eval and per_regime_eval[r[0]]]

    def _curve_stats(regime: str, transform_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        seed_runs = per_regime_curves.get(regime, [])
        if not seed_runs:
            return None
        min_len = min(len(r) for r in seed_runs)
        arr = np.array(
            [[float(transform_fn(r[t])) for t in range(min_len)] for r in seed_runs],
            dtype=np.float64,
        )
        gens = np.arange(min_len, dtype=np.float64)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=ddof) if len(seed_runs) > 1 else np.zeros_like(mean)
        return gens, mean, std

    def _plot_shaded(
        ax,
        transform_fn,
        title: str,
        ylabel: str,
        start_gen: int = 0,
        show_legend: bool = False,
        legend_loc: str = "best",
    ) -> None:
        for regime in reg_order:
            stats = _curve_stats(regime, transform_fn)
            if stats is None:
                continue
            gens, mean, std = stats
            sl = slice(start_gen, None)
            c = REGIME_COLORS.get(regime, "black")
            lw = 2.2 if regime == "full_rff_blr" else 1.7
            zorder = 5 if regime == "full_rff_blr" else 3
            ax.plot(gens[sl], mean[sl], label=labels[regime], color=c, linewidth=lw, zorder=zorder)
            if n_seeds > 1:
                ax.fill_between(
                    gens[sl],
                    mean[sl] - std[sl],
                    mean[sl] + std[sl],
                    color=c,
                    alpha=0.16,
                    linewidth=0.0,
                    zorder=zorder - 1,
                )
        ax.set_title(title, pad=8)
        ax.set_xlabel("Generation")
        ax.set_ylabel(ylabel)
        ax.set_xlim(start_gen, max(generations - 1, start_gen + 1))
        ax.grid(True, alpha=0.28, linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if show_legend:
            ax.legend(loc=legend_loc, frameon=True, framealpha=0.92)

    # Panel (a): Independent Semantic Coverage (Final Population DINOv2 & CLIP Effective Rank)
    ax = axes[0, 0]
    x = np.arange(len(reg_order), dtype=np.float64)
    w = 0.36
    dino_vals_list = [[e["dinov2_effective_rank"] for e in per_regime_eval[r]] for r in reg_order]
    clip_vals_list = [[e["clip_effective_rank"] for e in per_regime_eval[r]] for r in reg_order]
    dino_means = np.array([np.mean(v) for v in dino_vals_list], dtype=np.float64)
    dino_stds = np.array([np.std(v, ddof=ddof) if len(v) > 1 else 0.0 for v in dino_vals_list], dtype=np.float64)
    clip_means = np.array([np.mean(v) for v in clip_vals_list], dtype=np.float64)
    clip_stds = np.array([np.std(v, ddof=ddof) if len(v) > 1 else 0.0 for v in clip_vals_list], dtype=np.float64)

    bars_d = ax.bar(
        x - w / 2,
        dino_means,
        w,
        yerr=dino_stds,
        capsize=3.5,
        error_kw={"elinewidth": 1.1, "ecolor": "#1f2937"},
        label="DINOv2 eRank (d=384)",
        color="#0891b2",
        alpha=0.88,
        zorder=3,
    )
    bars_c = ax.bar(
        x + w / 2,
        clip_means,
        w,
        yerr=clip_stds,
        capsize=3.5,
        error_kw={"elinewidth": 1.1, "ecolor": "#1f2937"},
        label="CLIP eRank (d=512)",
        color="#7c3aed",
        alpha=0.84,
        zorder=3,
    )

    # Overlay individual seed dots for full 5-seed transparency
    dot_offsets = np.linspace(-0.08, 0.08, max(n_seeds, 1))
    for i, (dv, cv) in enumerate(zip(dino_vals_list, clip_vals_list)):
        ax.scatter(
            np.full(len(dv), x[i] - w / 2) + dot_offsets[: len(dv)],
            dv,
            color="#0e7490",
            edgecolor="white",
            linewidth=0.4,
            s=18,
            zorder=5,
        )
        ax.scatter(
            np.full(len(cv), x[i] + w / 2) + dot_offsets[: len(cv)],
            cv,
            color="#5b21b6",
            edgecolor="white",
            linewidth=0.4,
            s=18,
            zorder=5,
        )

    dino_maxs = np.array([max(v) for v in dino_vals_list], dtype=np.float64)
    clip_maxs = np.array([max(v) for v in clip_vals_list], dtype=np.float64)
    ymax_a = float(
        max(
            np.max(dino_means + dino_stds),
            np.max(clip_means + clip_stds),
            np.max(dino_maxs),
            np.max(clip_maxs),
            1.0,
        )
    )
    ax.set_ylim(0.0, ymax_a * 1.26)
    # Mean values are written vertically inside the base of each bar, so labels of
    # adjacent DINOv2 and CLIP bars cannot collide however close the two means are.
    for bars, means, color in ((bars_d, dino_means, "#ffffff"), (bars_c, clip_means, "#ffffff")):
        for bar, mean_v in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                ymax_a * 0.03,
                f"{mean_v:.1f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=7.4,
                color=color,
                fontweight="bold",
                zorder=6,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS.get(r, r) for r in reg_order], fontsize=8.0)
    ax.set_title("(a) Final Population Semantic Coverage", pad=8)
    ax.set_ylabel("Effective Rank (higher = broader)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)
    ax.grid(True, axis="y", alpha=0.28, linestyle="--", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Archive Nearest-Neighbor Spacing (Uniform DINOv2 Archive KoLeo Entropy)
    _plot_shaded(
        axes[0, 1],
        lambda rec: rec.get("uniform_dinov2_koleo_entropy", rec.get("koleo_entropy", 0.0)),
        title="(b) Archive Spacing (DINOv2 KoLeo Entropy)",
        ylabel="Archive KoLeo (higher = less clumping)",
        start_gen=1,
        show_legend=False,
    )

    # Panel (c): Archive Effective Rank Over Generations (Uniform DINOv2)
    _plot_shaded(
        axes[0, 2],
        lambda rec: rec.get("uniform_dinov2_effective_rank", rec.get("effective_rank", 1.0)),
        title="(c) Cumulative Archive Effective Rank (DINOv2)",
        ylabel="Archive Effective Rank",
        start_gen=1,
        show_legend=False,
    )

    # Panel (d): CPPN Structural Complexification (Mean Hidden Nodes = total_nodes - 7)
    _plot_shaded(
        axes[1, 0],
        lambda rec: float(rec.get("mean_nodes", 7.0)) - 7.0,
        title="(d) CPPN Complexification (Mean Hidden Nodes)",
        ylabel="Hidden Nodes (excl. 7 I/O)",
        start_gen=0,
        show_legend=False,
    )

    # Panel (e): Late revisit rate (lag >= 10, cos > 0.95 in DINOv2 space) with a zoom inset for the low regimes
    ax_rev = axes[1, 1]
    _plot_shaded(
        ax_rev,
        lambda rec: rec.get("uniform_dinov2_revisit_rate", rec.get("revisit_rate", 0.0)),
        title="(e) Late Revisit Rate (lag >= 10, cos > 0.95)",
        ylabel="Revisit Fraction (lower = better)",
        start_gen=10,
        show_legend=False,
    )
    ax_rev.set_ylim(-0.03, 1.05)

    non_pixel_regimes = [r for r in reg_order if r != "baseline_a_pixel_surprisal"]
    if non_pixel_regimes:
        ax_ins = inset_axes(
            ax_rev,
            width="54%",
            height="38%",
            loc="upper left",
            bbox_to_anchor=(0.06, -0.02, 0.94, 0.99),
            bbox_transform=ax_rev.transAxes,
            borderpad=0.6,
        )
        ax_ins.set_facecolor("white")
        ax_ins.patch.set_alpha(0.96)
        ax_ins.set_zorder(10)
        ymax_ins = 0.02
        for regime in non_pixel_regimes:
            stats = _curve_stats(
                regime,
                lambda rec: rec.get("uniform_dinov2_revisit_rate", rec.get("revisit_rate", 0.0)),
            )
            if stats is None:
                continue
            gens, mean, std = stats
            sl = slice(10, None)
            c = REGIME_COLORS.get(regime, "black")
            lw = 2.0 if regime == "full_rff_blr" else 1.4
            ax_ins.plot(gens[sl], mean[sl], color=c, linewidth=lw)
            if n_seeds > 1:
                ax_ins.fill_between(
                    gens[sl],
                    np.maximum(0.0, mean[sl] - std[sl]),
                    mean[sl] + std[sl],
                    color=c,
                    alpha=0.16,
                    linewidth=0.0,
                )
            if mean[sl].size > 0:
                ymax_ins = max(ymax_ins, float(np.max(mean[sl] + std[sl])))
        ax_ins.set_xlim(10, max(generations - 1, 11))
        ax_ins.set_ylim(-0.002, min(0.16, max(0.03, ymax_ins * 1.15)))
        ax_ins.set_title("Zoom: all regimes but pixel surprisal", fontsize=7.5, pad=2.5)
        ax_ins.tick_params(labelsize=6.8)
        ax_ins.grid(True, alpha=0.25, linestyle=":", linewidth=0.5)

    # Panel (f): Epistemic vs. Aleatoric Uncertainty Trajectories (Log-Scale)
    ax_unc = axes[1, 2]
    for regime in ("full_rff_blr", "full_ensemble_replay", "baseline_c_no_replay"):
        if regime not in reg_order:
            continue
        epi_stats = _curve_stats(regime, lambda rec: max(float(rec.get("epistemic_mean", 1e-6)), 1e-6))
        alea_stats = _curve_stats(regime, lambda rec: max(float(rec.get("aleatoric_mean", 1e-6)), 1e-6))
        if epi_stats is None or alea_stats is None:
            continue
        gens, epi_m, epi_s = epi_stats
        _, alea_m, _ = alea_stats
        c = REGIME_COLORS[regime]
        short_name = SHORT_LABELS[regime].replace("\n", " ")
        ax_unc.plot(gens, epi_m, color=c, linewidth=2.0, label=f"{short_name} (epi)")
        if n_seeds > 1:
            ax_unc.fill_between(
                gens,
                np.maximum(1e-6, epi_m - epi_s),
                epi_m + epi_s,
                color=c,
                alpha=0.14,
                linewidth=0.0,
            )
        ax_unc.plot(gens, alea_m, color=c, linewidth=1.35, linestyle="--", label=f"{short_name} (alea)")
    ax_unc.set_yscale("log")
    ax_unc.set_xlim(0, max(generations - 1, 1))
    # Extend the lower limit so the legend sits in empty space below the curves.
    y_lo, y_hi = ax_unc.get_ylim()
    ax_unc.set_ylim(y_lo * 0.25, y_hi)
    ax_unc.set_title("(f) Epistemic vs. Aleatoric Variance (Log)", pad=8)
    ax_unc.set_xlabel("Generation")
    ax_unc.set_ylabel("Mean Variance (log scale)")
    ax_unc.grid(True, which="both", alpha=0.25, linestyle="--", linewidth=0.5)
    ax_unc.spines["top"].set_visible(False)
    ax_unc.spines["right"].set_visible(False)
    ax_unc.legend(
        loc="lower left",
        fontsize=7.0,
        ncol=2,
        frameon=True,
        framealpha=0.95,
    )

    # Shared top legend for all plotted regimes across Panels (b)-(e)
    handles, leg_labels = axes[0, 1].get_legend_handles_labels()
    if not handles:
        handles = [
            plt.Line2D([0], [0], color=REGIME_COLORS[r], lw=2.2 if r == "full_rff_blr" else 1.8)
            for r in reg_order
        ]
        leg_labels = [labels[r] for r in reg_order]

    fig.suptitle(
        ablation_figure_title(len(reg_order), n_seeds, generations),
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=min(4, len(leg_labels)),
        frameon=True,
        framealpha=0.95,
        fontsize=8.6,
    )

    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.07, top=0.855, wspace=0.24, hspace=0.31)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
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


def _fmt_duration(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    mins, rem = divmod(sec, 60.0)
    hrs, mins = divmod(mins, 60.0)
    if hrs >= 1.0:
        return f"{int(hrs)}h {int(mins):02d}m {rem:04.1f}s"
    if mins >= 1.0:
        return f"{int(mins)}m {rem:04.1f}s"
    return f"{rem:.1f}s"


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
    num_threads: int | None = 3,
    cpu_bf16: bool = True,
    regime_filter: list[str] | None = None,
    rank_fidelity_interval: int = 0,
) -> dict[str, Any]:
    """Run controlled ablations across ``seeds`` and produce full evaluation artifacts.

    ``regime_filter`` selects from :data:`ALL_REGIMES`; without it only :data:`REGIMES` run.
    ``rank_fidelity_interval > 0`` attaches the RFF-versus-exact-GP probe to every run (see
    :class:`efe_picbreeder.diagnostics.rank_fidelity.RankFidelityProbe`); its per-generation values
    land in ``metrics.jsonl`` and their run means in the evaluation summary.
    """
    active_threads = _configure_torch_threads(num_threads)
    device = resolve_device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    active_regimes = (
        [r for r in ALL_REGIMES if r[0] in set(regime_filter)]
        if regime_filter
        else list(REGIMES)
    )
    if not active_regimes:
        raise ValueError(f"No matching regimes found for filter={regime_filter!r}")

    total_runs = len(active_regimes) * len(seeds)
    print(
        f"Config: regimes={len(active_regimes)}, seeds={seeds}, gens={generations}, "
        f"pop={pop_size}, M={num_parents}, render={render_size}x{render_size}, "
        f"device={device}, threads={active_threads}, cpu_bf16={cpu_bf16}, resume={resume}",
        flush=True,
    )
    print("Loading shared frozen encoders (DINOv2-S/14 + CLIP-B/32 + Pixel32) ...", flush=True)
    shared_dinov2 = DINOv2Encoder(
        model_name="facebook/dinov2-small",
        device=device,
        cpu_bf16=cpu_bf16,
    )
    shared_clip = CLIPEncoder(
        model_name="openai/clip-vit-base-patch32",
        device=device,
        cpu_bf16=cpu_bf16,
    )
    shared_pixel = PixelEncoder(target_size=32, device=device)

    all_run_summaries: list[dict[str, Any]] = []
    per_regime_curves: dict[str, list[list[dict[str, Any]]]] = {r[0]: [] for r in active_regimes}
    per_regime_eval: dict[str, list[dict[str, float]]] = {r[0]: [] for r in active_regimes}

    milestone_gens = sorted(
        set(np.linspace(0, max(generations - 1, 0), num=min(10, generations), dtype=int).tolist())
    )
    t_total0 = time.perf_counter()
    completed_fresh = 0
    fresh_elapsed_total = 0.0
    run_counter = 0

    for regime_name, cfg_rel, regime_label in active_regimes:
        for seed in seeds:
            run_counter += 1
            cfg = load_config(REPO_ROOT / cfg_rel)
            cfg.evolution.seed = seed
            cfg.evolution.pop_size = pop_size
            cfg.evolution.generations = generations
            cfg.evolution.device = device_str
            cfg.cppn.render_size = render_size
            cfg.selection.num_parents = num_parents
            cfg.encoder.cpu_bf16 = cpu_bf16
            cfg.observer.update_steps = update_steps
            cfg.diagnostics.exp_name = regime_name
            cfg.diagnostics.grid_interval = 20
            cfg.diagnostics.checkpoint_interval = generations
            cfg.diagnostics.revisit_min_gen_gap = 10
            cfg.diagnostics.revisit_cos_threshold = 0.95

            run_dir = output_dir / "runs" / f"{regime_name}_seed{seed}"
            metrics_path = run_dir / "metrics.jsonl"
            ckpt_path = run_dir / "checkpoints" / f"gen_{generations - 1:04d}.pt"
            lineage_path = run_dir / "lineage.json"
            uniform_dino_path = run_dir / "uniform_dinov2_archive.json"
            lineage_fig_path = figures_dir / f"lineage_{regime_name}_seed{seed}.png"

            import hashlib as _hashlib

            fp_path = run_dir / "run_fingerprint.json"
            run_fp = _hashlib.sha256(
                json.dumps(
                    {
                        "regime": regime_name,
                        "seed": int(seed),
                        "generations": int(generations),
                        "config": cfg.to_dict(),
                        **({"rank_fidelity_interval": int(rank_fidelity_interval)} if rank_fidelity_interval > 0 else {}),
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            fp_matches = False
            if fp_path.exists():
                try:
                    fp_matches = (
                        json.loads(fp_path.read_text(encoding="utf-8")).get("config_fingerprint")
                        == run_fp
                    )
                except Exception:
                    fp_matches = False

            already_done = (
                resume
                and fp_matches
                and metrics_path.exists()
                and ckpt_path.exists()
                and len(_load_jsonl(metrics_path)) >= generations
                and (cfg.encoder.backend != "pixel" or uniform_dino_path.exists())
            )

            uniform_dino_archive: dict[str, float] | None = None

            if already_done:
                print(
                    f"\n[{run_counter}/{total_runs}] Resuming completed run: {regime_name} (seed={seed})",
                    flush=True,
                )
                metrics_hist = _load_jsonl(metrics_path)[:generations]
                if uniform_dino_path.exists():
                    uniform_dino_archive = json.loads(uniform_dino_path.read_text(encoding="utf-8"))
            else:
                # Clean any partial metrics/lineage/checkpoints before fresh run
                if metrics_path.exists():
                    metrics_path.unlink()
                if lineage_path.exists():
                    lineage_path.unlink()
                if uniform_dino_path.exists():
                    uniform_dino_path.unlink()
                ckpt_dir = run_dir / "checkpoints"
                if ckpt_dir.exists():
                    for old_ckpt in ckpt_dir.glob("gen_*.pt"):
                        old_ckpt.unlink()

                print(
                    f"\n[{run_counter}/{total_runs}] Running {regime_name} "
                    f"(seed={seed}, gens={generations}, pop={pop_size}, M={num_parents})",
                    flush=True,
                )
                t_run0 = time.perf_counter()
                enc = shared_pixel if cfg.encoder.backend == "pixel" else shared_dinov2
                runner = EvolutionRunner(
                    cfg, encoder=enc, run_dir=run_dir, rank_fidelity_interval=rank_fidelity_interval
                )

                genome_store: dict[int, tuple[int, Genome]] = {}
                milestone_snaps: list[tuple[int, torch.Tensor, dict[str, Any]]] = []
                final_best_gid: list[int] = [-1]

                # For non-DINOv2 regimes (Baseline A), also compute uniform DINOv2 archive metrics
                track_uniform_dino = cfg.encoder.backend != "dinov2"
                uniform_dino_stats = (
                    IncrementalArchiveStats(dim=shared_dinov2.dim, initial_capacity=256)
                    if track_uniform_dino
                    else None
                )
                uniform_dino_revisits: list[float] = []
                uniform_dino_erank_hist: list[float] = []
                uniform_dino_koleo_hist: list[float] = []

                def _on_gen(
                    gen: int,
                    population: list[Genome],
                    winner_idx: list[int],
                    scores: Any,
                    images: torch.Tensor,
                    record: dict[str, Any],
                ) -> None:
                    if gen == 10:
                        elapsed_10 = time.perf_counter() - t_run0
                        est_run = elapsed_10 * (generations / 11.0)
                        print(
                            f"  [timing] {regime_name} seed={seed} reached gen 10 in "
                            f"{elapsed_10:.1f}s (~{_fmt_duration(est_run)} est. for {generations} gens)",
                            flush=True,
                        )

                    if uniform_dino_stats is not None:
                        win_dino = shared_dinov2.encode(images[winner_idx]).detach().cpu()
                        rev_d = uniform_dino_stats.revisit_rate(
                            current_embeddings=win_dino,
                            current_gen=gen,
                            min_gen_gap=cfg.diagnostics.revisit_min_gen_gap,
                            cos_threshold=cfg.diagnostics.revisit_cos_threshold,
                        )
                        uniform_dino_revisits.append(float(rev_d))
                        uniform_dino_stats.append(win_dino, gen=gen)
                        uniform_dino_erank_hist.append(float(uniform_dino_stats.effective_rank()))
                        uniform_dino_koleo_hist.append(float(uniform_dino_stats.koleo_entropy()))

                    if seed == seeds[0]:
                        bald_cpu = scores.score.detach().float().cpu()
                        sorted_winners = sorted(
                            winner_idx,
                            key=lambda idx: float(bald_cpu[idx].item()),
                            reverse=True,
                        )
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
                                        "hidden": len(g_best.hidden_ids()),
                                        "conns": len(g_best.enabled_connections()),
                                        "bald": float(bald_cpu[best_i].item()),
                                    },
                                )
                            )

                runner.run(verbose=True, on_generation_end=_on_gen)
                fp_path.write_text(
                    json.dumps({"config_fingerprint": run_fp}, indent=2),
                    encoding="utf-8",
                )
                metrics_hist = runner.logger.load_metrics()[:generations]
                run_wall = time.perf_counter() - t_run0
                completed_fresh += 1
                fresh_elapsed_total += run_wall

                if uniform_dino_stats is not None:
                    uniform_dino_archive = {
                        "uniform_archive_dinov2_effective_rank": float(uniform_dino_stats.effective_rank()),
                        "uniform_archive_dinov2_koleo_entropy": float(uniform_dino_stats.koleo_entropy()),
                        "uniform_archive_dinov2_pairwise_cos_dist": float(
                            uniform_dino_stats.mean_pairwise_cosine_distance()
                        ),
                        "uniform_dinov2_mean_revisit_rate_lag10": float(
                            np.mean(uniform_dino_revisits[10:]) if len(uniform_dino_revisits) > 10 else 0.0
                        ),
                        "uniform_dinov2_max_revisit_rate_lag10": float(
                            np.max(uniform_dino_revisits[10:]) if len(uniform_dino_revisits) > 10 else 0.0
                        ),
                        "curve_dinov2_effective_rank": uniform_dino_erank_hist,
                        "curve_dinov2_koleo_entropy": uniform_dino_koleo_hist,
                        "curve_dinov2_revisit_rate": uniform_dino_revisits,
                    }
                    uniform_dino_path.write_text(
                        json.dumps(uniform_dino_archive, indent=2),
                        encoding="utf-8",
                    )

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
                                        "hidden": len(g_obj.hidden_ids()),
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

            if uniform_dino_archive is not None:
                c_erank = uniform_dino_archive.get("curve_dinov2_effective_rank", [])
                c_koleo = uniform_dino_archive.get("curve_dinov2_koleo_entropy", [])
                c_rev = uniform_dino_archive.get("curve_dinov2_revisit_rate", [])
                for t, rec in enumerate(metrics_hist):
                    if t < len(c_erank):
                        rec["uniform_dinov2_effective_rank"] = c_erank[t]
                    if t < len(c_koleo):
                        rec["uniform_dinov2_koleo_entropy"] = c_koleo[t]
                    if t < len(c_rev):
                        rec["uniform_dinov2_revisit_rate"] = c_rev[t]

            per_regime_curves[regime_name].append(metrics_hist)

            # Uniform independent semantic evaluation on final evolved population
            from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

            ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
            final_pop: list[Genome] = ckpt["population"]
            renderer = CPPNRenderer(cfg.cppn, device=device)
            final_imgs = renderer.render_batch(final_pop)

            dino_z = shared_dinov2.encode(final_imgs).cpu()
            clip_z = shared_clip.encode(final_imgs).cpu()
            jit_batch = shared_dinov2.encode_with_jitter(final_imgs, num_views=2, max_shift_px=1.0)
            jit_var = jit_batch.jitter_var.detach().float().cpu() if jit_batch.jitter_var is not None else torch.zeros(len(final_pop))

            eval_metrics: dict[str, float] = {}
            eval_metrics.update(evaluate_population_embeddings(dino_z, prefix="dinov2"))
            eval_metrics.update(evaluate_population_embeddings(clip_z, prefix="clip"))
            eval_metrics["final_mean_jitter_var"] = float(jit_var.mean().item())
            eval_metrics["final_max_jitter_var"] = float(jit_var.max().item())

            # Native archive coverage & revisit across all generations from metrics.jsonl
            final_rec = metrics_hist[-1]
            eval_metrics["archive_effective_rank"] = float(final_rec.get("effective_rank", 1.0))
            eval_metrics["archive_koleo_entropy"] = float(final_rec.get("koleo_entropy", 0.0))
            eval_metrics["archive_pairwise_cos_dist"] = float(final_rec.get("pairwise_cos_dist", 0.0))

            mean_rev_native = float(
                np.mean([m["revisit_rate"] for m in metrics_hist[10:]]) if len(metrics_hist) > 10 else 0.0
            )
            max_rev_native = float(
                np.max([m["revisit_rate"] for m in metrics_hist[10:]]) if len(metrics_hist) > 10 else 0.0
            )
            eval_metrics["mean_revisit_rate_lag10"] = mean_rev_native
            eval_metrics["max_revisit_rate_lag10"] = max_rev_native

            # Uniform DINOv2 archive metrics (identical to native for DINOv2 regimes)
            if uniform_dino_archive is not None:
                for k, v in uniform_dino_archive.items():
                    if isinstance(v, (int, float)):
                        eval_metrics[k] = float(v)
            else:
                eval_metrics["uniform_archive_dinov2_effective_rank"] = eval_metrics["archive_effective_rank"]
                eval_metrics["uniform_archive_dinov2_koleo_entropy"] = eval_metrics["archive_koleo_entropy"]
                eval_metrics["uniform_archive_dinov2_pairwise_cos_dist"] = eval_metrics["archive_pairwise_cos_dist"]
                eval_metrics["uniform_dinov2_mean_revisit_rate_lag10"] = mean_rev_native
                eval_metrics["uniform_dinov2_max_revisit_rate_lag10"] = max_rev_native

            hidden_counts = [len(g.hidden_ids()) for g in final_pop]
            eval_metrics["final_mean_nodes"] = float(final_rec["mean_nodes"])
            eval_metrics["final_max_nodes"] = float(final_rec["max_nodes"])
            eval_metrics["final_mean_hidden_nodes"] = float(np.mean(hidden_counts))
            eval_metrics["final_max_hidden_nodes"] = float(max(hidden_counts))
            eval_metrics["final_mean_conns"] = float(final_rec["mean_conns"])
            eval_metrics["final_max_conns"] = float(final_rec["max_conns"])
            eval_metrics["final_mean_depth"] = float(final_rec.get("mean_depth", 0.0))
            eval_metrics["final_max_depth"] = float(final_rec.get("max_depth", 0.0))
            eval_metrics["final_active_species"] = float(final_rec["active_species"])
            eval_metrics["total_archived"] = float(
                final_rec.get("archive_size", len(metrics_hist) * num_parents)
            )
            eval_metrics["unique_archived_genomes"] = _count_unique_archived_genomes(lineage_path)
            eval_metrics["wall_time_s"] = float(final_rec.get("wall_time_s", 0.0))
            if rank_fidelity_interval > 0:
                for rk in (
                    "rankfid_spearman_bald",
                    "rankfid_spearman_epistemic",
                    "rankfid_jitter_share_rff",
                    "rankfid_jitter_share_exact",
                    "rankfid_mean_epi_ratio_rff_over_exact",
                ):
                    rvals = [float(m[rk]) for m in metrics_hist if rk in m and np.isfinite(float(m[rk]))]
                    eval_metrics[f"{rk}_run_mean"] = float(np.mean(rvals)) if rvals else float("nan")
                    late = [float(m[rk]) for m in metrics_hist[len(metrics_hist) // 2 :] if rk in m and np.isfinite(float(m[rk]))]
                    eval_metrics[f"{rk}_late_mean"] = float(np.mean(late)) if late else float("nan")

            per_regime_eval[regime_name].append(eval_metrics)
            run_row = {
                "regime": regime_name,
                "label": regime_label,
                "seed": seed,
                "run_dir": _to_repo_relative_posix(run_dir),
                **eval_metrics,
            }
            all_run_summaries.append(run_row)

            # Persist per-run eval snapshot for incremental visibility
            (run_dir / "eval_summary.json").write_text(
                json.dumps(run_row, indent=2),
                encoding="utf-8",
            )

            eta_str = ""
            if completed_fresh > 0 and run_counter < total_runs:
                avg_fresh = fresh_elapsed_total / completed_fresh
                eta_str = f" | est remaining ~{_fmt_duration(avg_fresh * (total_runs - run_counter))}"

            print(
                f"  [{regime_name} seed={seed}] "
                f"DINOv2 eRank={eval_metrics['dinov2_effective_rank']:.2f} | "
                f"CLIP eRank={eval_metrics['clip_effective_rank']:.2f} | "
                f"Arch KoLeo={eval_metrics['archive_koleo_entropy']:.3f} | "
                f"revisit10={eval_metrics['mean_revisit_rate_lag10']:.4f} | "
                f"hidden={eval_metrics['final_mean_hidden_nodes']:.2f} "
                f"conns={eval_metrics['final_mean_conns']:.2f} | "
                f"archived={int(eval_metrics['total_archived'])} "
                f"(uniq={int(eval_metrics['unique_archived_genomes'])}) | "
                f"wall={eval_metrics['wall_time_s']:.1f}s{eta_str}",
                flush=True,
            )

    # Aggregate raw-float multi-seed statistics per regime
    aggregated: dict[str, dict[str, Any]] = {}
    metric_keys = list(per_regime_eval[active_regimes[0][0]][0].keys())
    ddof = 1 if len(seeds) > 1 else 0

    for regime_name, _, regime_label in active_regimes:
        runs = per_regime_eval[regime_name]
        agg: dict[str, Any] = {
            "label": regime_label,
            "num_seeds": len(runs),
            "seeds": list(seeds),
        }
        for k in metric_keys:
            vals = np.array([float(r[k]) for r in runs], dtype=np.float64)
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals, ddof=ddof))
            agg[f"{k}_std_ddof0"] = float(np.std(vals, ddof=0))
            agg[f"{k}_min"] = float(np.min(vals))
            agg[f"{k}_max"] = float(np.max(vals))
            agg[f"{k}_per_seed"] = {str(s): float(v) for s, v in zip(seeds, vals)}
        aggregated[regime_name] = agg

    paired_stats = compute_paired_comparisons(
        per_regime_eval=per_regime_eval,
        seeds=seeds,
        metric_keys=metric_keys,
    )

    curves_path = figures_dir / "ablation_curves.png"
    save_ablation_curves(
        per_regime_curves=per_regime_curves,
        per_regime_eval=per_regime_eval,
        save_path=curves_path,
        seeds=seeds,
        generations=generations,
        active_regimes=active_regimes,
    )

    summary_json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"

    lineage_figs_rel = {
        r[0]: _to_repo_relative_posix(figures_dir / f"lineage_{r[0]}_seed{seeds[0]}.png")
        for r in active_regimes
        if (figures_dir / f"lineage_{r[0]}_seed{seeds[0]}.png").exists()
    }

    summary = {
        "budget": {
            "seeds": list(seeds),
            "pop_size": pop_size,
            "num_parents": num_parents,
            "generations": generations,
            "render_size": render_size,
            "update_steps": update_steps,
            "device": str(device),
            "num_threads": active_threads,
            "cpu_bf16": bool(cpu_bf16),
            "std_ddof": ddof,
            "revisit_min_gen_gap": 10,
            "revisit_cos_threshold": 0.95,
            "total_evolution_wall_time_s": float(sum(r["wall_time_s"] for r in all_run_summaries)),
            "total_harness_wall_time_s": float(time.perf_counter() - t_total0),
        },
        "artifacts": {
            "output_dir": _to_repo_relative_posix(output_dir),
            "summary_json": _to_repo_relative_posix(summary_json_path),
            "summary_csv": _to_repo_relative_posix(csv_path),
            "ablation_curves": _to_repo_relative_posix(curves_path),
            "lineage_figures": lineage_figs_rel,
        },
        "aggregated": aggregated,
        "paired_comparisons": paired_stats,
        "runs": all_run_summaries,
    }

    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_provenance(
        summary_json_path,
        build_provenance(
            {
                "script": "run_ablations",
                "regimes": [r[0] for r in active_regimes],
                "regime_configs": {
                    r[0]: load_config(REPO_ROOT / r[1]).to_dict() for r in active_regimes
                },
                "budget": {k: v for k, v in summary["budget"].items() if "wall_time" not in k},
                "rank_fidelity_interval": int(rank_fidelity_interval),
            },
            repo_root=REPO_ROOT,
        ),
    )

    fieldnames = ["regime", "label", "seed", "run_dir"] + metric_keys
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_run_summaries:
            writer.writerow({k: row[k] for k in fieldnames})

    print(
        f"\n=== Phase 4 Ablations Complete in {_fmt_duration(summary['budget']['total_harness_wall_time_s'])}! "
        f"Artifacts saved to: {_to_repo_relative_posix(output_dir)} ===",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 controlled ablations for EFE-Picbreeder.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    add_seed_preset_argument(parser)
    parser.add_argument(
        "--rank-fidelity-interval",
        type=int,
        default=0,
        help="Every k generations, log Spearman(BALD_RFF, BALD_exactGP) and the jitter share of the score (0 = off).",
    )
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--update-steps", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/ablations_5seed")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-threads", type=int, default=3, help="Pin CPU intra-op threads (<=0 leaves default).")
    parser.add_argument("--no-cpu-bf16", action="store_true", help="Disable CPU bfloat16 autocast.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs on disk.")
    parser.add_argument(
        "--regimes",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Optional subset of regime names to run. Stage 2 controls (not in the default set): "
            + ", ".join(r[0] for r in EXTRA_REGIMES)
        ),
    )
    args = parser.parse_args()
    seeds = resolve_seeds(args.seeds, args.seed_preset, DEFAULT_SEEDS)

    out_path = Path(args.output_dir)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    run_ablations(
        seeds=seeds,
        pop_size=args.pop_size,
        num_parents=args.num_parents,
        generations=args.generations,
        render_size=args.render_size,
        update_steps=args.update_steps,
        output_dir=out_path,
        device_str=args.device,
        resume=args.resume,
        num_threads=args.num_threads if args.num_threads > 0 else None,
        cpu_bf16=not args.no_cpu_bf16,
        regime_filter=args.regimes,
        rank_fidelity_interval=int(args.rank_fidelity_interval),
    )


if __name__ == "__main__":
    main()

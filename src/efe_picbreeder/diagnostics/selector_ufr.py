r"""Selector-ablated structural UFR audit: evolved CPPN against K independently trained SGD twins.

The UFR comparison in Paper 1 contrasts EFE-evolved CPPNs with dense SGD twins only, so a difference
cannot be attributed to the selector rather than to NEAT. This module supplies the pieces that the
selector-ablated script (``scripts/run_selector_ablated_ufr.py``) applies to every selector arm:

* :func:`match_genomes_by_size` picks, from each arm's pool of late winners, the genomes whose hidden
  node count is closest to a common target, so arms are compared at matched genome size;
* :func:`audit_genome_against_twins` runs the structural-only layerized audit (novel maps, hidden
  symmetry, column sweeps) and masked dense and sparse forgetting on the evolved genome and on
  ``num_twins`` SGD twins trained from independent seeds, and reports the across-twin spread;
* :func:`aggregate_selector_ufr` reduces genome records to seed-level values and reports paired
  statistics through :mod:`efe_picbreeder.stats`.

For metric $m$, genome $g$ and twins $t = 1, \dots, K$, the per-genome effect is
$\Delta_g = m(g) - \bar m_{\mathrm{twin}}(g)$ with $\bar m_{\mathrm{twin}} = K^{-1} \sum_t m(t)$, and the
twin spread is the sample standard deviation $s_{\mathrm{twin}}(g)$ over the $K$ twins. A seed-level
value averages over that seed's genomes; tests use seeds as the unit, because genomes within one
seed share an evolutionary run and are not independent.

Twin fit (:mod:`efe_picbreeder.diagnostics.twin_parity`): a twin clears the fit floor when
$R^2 \ge 0.95$ on the evolved image (called parity below; :data:`R2_MIN`). For the metrics in
:data:`PARITY_FILTERED_METRICS` (novel maps and forgetting) a genome is excluded from every seed-level
value and every comparison if any of its $K$ required twins misses parity: the dense twins for the
dense metrics and the sparse twins for the sparse forgetting metrics. Hidden symmetry and column
sweeps use every genome, as in Paper 2. Excluded counts and per-twin $R^2$/PSNR are in the
``parity`` block of :func:`aggregate_selector_ufr`.

Fine-tuning that does not learn the edit cannot measure forgetting (:func:`edit_learned`). The ``edit_learned``
block of :func:`aggregate_selector_ufr` lists such runs and repeats the forgetting comparisons without them.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics.twin_parity import (
    PSNR_MIN,
    R2_MIN,
    genome_parity_record,
    paired_comparison_finite,
    summarize_parity,
)
from efe_picbreeder.encoder.base import BaseEncoder
from efe_picbreeder.stats import holm_adjust, sample_sd


@dataclass(frozen=True)
class SelectorArm:
    """One selector arm: a config whose observer/encoder block replaces the EFE arm's."""

    name: str
    config: str
    label: str
    selection_mode: str | None = None  # overrides selection.mode when set (uniform arm)


SELECTOR_ARMS: tuple[SelectorArm, ...] = (
    SelectorArm("efe_rff_blr", "configs/default_rff_dinov2.yaml", "EFE RFF-BLR"),
    SelectorArm("uniform_random", "configs/uniform_random_dinov2.yaml", "Uniform random", selection_mode="uniform"),
    SelectorArm("knn_novelty", "configs/baseline_b_asal_knn.yaml", "k-NN novelty (ASAL)"),
    SelectorArm("rnd", "configs/ensemble_rnd_dinov2.yaml", "RND ensemble + replay"),
    SelectorArm("pixel_surprisal", "configs/baseline_a_pixel_surprisal.yaml", "Pixel surprisal"),
)
SELECTOR_ARM_BY_NAME: dict[str, SelectorArm] = {a.name: a for a in SELECTOR_ARMS}
REFERENCE_ARM = "efe_rff_blr"
# A layerization gap above 1e-4 is accepted when it is at most this multiple of the float32 one-ulp
# weight sensitivity of the reference render (layerize.float32_render_sensitivity).
LAYERIZE_ROUNDOFF_FACTOR = 4.0
# Largest float32 one-ulp render sensitivity (max |pixel change| on the unit intensity range) at which
# a genome's render counts as determined: 10^{-38/20} ~ 0.0126, about three gray levels of 255. Above it,
# float32 roundoff alone visibly moves pixels, so no metric of that genome is interpretable and the genome
# is excluded from every metric (not only the parity-filtered ones). The value was first derived from the
# former 38 dB twin rule and is kept, so that the same genome is excluded as before.
LAYERIZE_FP32_SENSITIVITY_MAX = 10.0 ** (-38.0 / 20.0)


def render_is_fp32_determined(audit: Mapping[str, Any], *, cap: float = LAYERIZE_FP32_SENSITIVITY_MAX) -> bool:
    r"""Whether the audited render is stable under one-ulp float32 weight perturbations.

    ``audit["layerize_fp32_sensitivity"]`` is the largest single-pixel change (an $L_\infty$ norm) under
    one-ulp perturbations of the weights and biases. ``cap`` is the RMSE at the parity PSNR bar, so the
    test is stricter than an RMSE test would be. Audits written before every genome was measured carry
    ``None`` when the layerization gap stayed below 1e-4; such a render counts as determined. A
    non-finite sensitivity, or one above ``cap``, does not.
    """
    s = audit.get("layerize_fp32_sensitivity")
    if s is None:
        return True
    s = float(s)
    return math.isfinite(s) and s <= float(cap)


# Fine-tuning learned something of the edit if it lowered the error inside the mask, i.e. if the ratio of the final to
# the initial error lies below this value. Otherwise it diverged or stood still, and its held-out error and drift say
# nothing about forgetting. The rule finds failed runs only: networks that pass it have learned different shares of the
# edit, and are compared at equal shares by :func:`held_out_mse_at_share`.
EDIT_LEARNED_MAX_RATIO = 1.0
# Largest initial error inside the mask that the ``warm_shift`` edit (0.85 x + (0.22, 0.12, 0), clamped) can give a
# picture, reached at (0, 0, 1). Older audits hold the final error only; one above this value cannot have learned.
WARM_SHIFT_MAX_INITIAL_MSE = (0.22**2 + 0.12**2 + 0.15**2) / 3.0

# Shares of the initial in-mask error at which forgetting is read, so that networks which learned equally much are
# compared: the primary reading, the secondary one, and a third for description.
MATCHED_EDIT_SHARES: tuple[float, ...] = (0.75, 0.5, 0.25)

# Metrics compared between the evolved genome and its twins.
UFR_METRICS: tuple[str, ...] = (
    "num_novel_maps",
    "novel_map_fraction",
    "num_structural_novel",
    "raw_hidden_sym_energy",
    # Live units only: a dead (constant) unit scores as perfectly symmetric and biases the raw mean.
    "raw_active_hidden_sym_energy",
    "pca_active_hidden_sym_energy",
    "col_sweep_straightness",
    "col_sweep_mid_jitter",
    "col_sweep_min_id_retention",
    "col_sweep_sym_preservation",
    # The same means over the sweeps that move the picture. Audits written before these were stored lack them.
    "col_sweep_active_straightness",
    "col_sweep_active_mid_jitter",
    "col_sweep_active_min_id_retention",
    "col_sweep_active_sym_preservation",
    "dense_forget_held_out_mse",
    "dense_forget_dinov2_drift",
    "dense_forget_in_mask_adaptation_ratio",
    "sparse_forget_held_out_mse",
    "sparse_forget_dinov2_drift",
    "sparse_forget_in_mask_adaptation_ratio",
)

# Direction of each metric: True when a larger value is better. Fewer novel maps, lower symmetry
# energy, lower jitter and less forgetting are better; straighter sweeps and higher identity retention
# and symmetry preservation are better. ``num_structural_novel`` is a size count with no better
# direction; it is reported with ``higher_is_better=True`` only so that "a_wins" means "a larger".
UFR_METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "num_novel_maps": False,
    "novel_map_fraction": False,
    "num_structural_novel": True,
    "raw_hidden_sym_energy": False,
    "raw_active_hidden_sym_energy": False,
    "pca_active_hidden_sym_energy": False,
    "col_sweep_straightness": True,
    "col_sweep_mid_jitter": False,
    "col_sweep_min_id_retention": True,
    "col_sweep_sym_preservation": True,
    "col_sweep_active_straightness": True,
    "col_sweep_active_mid_jitter": False,
    "col_sweep_active_min_id_retention": True,
    "col_sweep_active_sym_preservation": True,
    "dense_forget_held_out_mse": False,
    "dense_forget_dinov2_drift": False,
    "dense_forget_in_mask_adaptation_ratio": False,
    "sparse_forget_held_out_mse": False,
    "sparse_forget_dinov2_drift": False,
    "sparse_forget_in_mask_adaptation_ratio": False,
}
assert set(UFR_METRIC_HIGHER_IS_BETTER) == set(UFR_METRICS)

# Metrics whose genome set is restricted to twin-parity genomes (novel maps and forgetting).
PARITY_FILTERED_METRICS: frozenset[str] = frozenset(
    {
        "num_novel_maps",
        "novel_map_fraction",
        "num_structural_novel",
        "dense_forget_held_out_mse",
        "dense_forget_dinov2_drift",
        "dense_forget_in_mask_adaptation_ratio",
        "sparse_forget_held_out_mse",
        "sparse_forget_dinov2_drift",
        "sparse_forget_in_mask_adaptation_ratio",
    }
)


def twin_family(metric: str) -> str:
    """``"sparse"`` for the sparse forgetting metrics (sparse twins), ``"dense"`` otherwise."""
    return "sparse" if metric.startswith("sparse_") else "dense"


def edit_learned(metrics: Mapping[str, Any], family: str) -> bool | None:
    """Whether the fine-tuning of one network lowered the error inside the mask.

    ``metrics`` is the record of an evolved genome or of a twin, ``family`` is ``"dense"`` or ``"sparse"``. ``None``
    means that the record cannot tell: it holds no initial error, and its final error is not above
    :data:`WARM_SHIFT_MAX_INITIAL_MSE`.
    """
    ratio = metrics.get(f"{family}_forget_in_mask_adaptation_ratio")
    if ratio is not None:
        return float(ratio) < EDIT_LEARNED_MAX_RATIO  # a NaN did not learn
    final = metrics.get(f"{family}_forget_in_mask_mse_final")
    return None if final is None or float(final) <= WARM_SHIFT_MAX_INITIAL_MSE else False


def held_out_mse_at_share(metrics: Mapping[str, Any], share: float) -> float:
    r"""Held-out error of the dense fine-tuning where the in-mask error has fallen to ``share`` of its start.

    With in-mask error $m_t$ and held-out error $h_t$ after $t$ steps, this is $h_{t^*}$ at
    $t^* = \min\{t : m_t \le \mathrm{share} \cdot m_0\}$. NaN if the edit never gets that far, or if the record holds
    no path (audits written before the paths were stored).
    """
    inside, outside = metrics.get("dense_forget_in_mask_mse_path"), metrics.get("dense_forget_held_out_mse_path")
    if not inside or not outside:
        return math.nan
    level = float(share) * float(inside[0])
    return next((float(h) for m, h in zip(inside, outside) if float(m) <= level), math.nan)


def matched_forgetting_readings(metrics: Mapping[str, Any]) -> dict[str, float]:
    """:func:`held_out_mse_at_share` at every :data:`MATCHED_EDIT_SHARES`; empty for a record without paths."""
    if not metrics.get("dense_forget_in_mask_mse_path"):
        return {}
    return {f"dense_forget_held_out_mse_at_{s:g}": held_out_mse_at_share(metrics, s) for s in MATCHED_EDIT_SHARES}


def parse_args_with_config(parser: argparse.ArgumentParser, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse ``argv``; the YAML file named by ``--config`` replaces defaults, and flags on the command line win."""
    parser.add_argument("--config", type=str, default=None, help="YAML file with values for the other options, e.g. configs/reruns/*.yaml.")
    args = parser.parse_args(argv)
    if args.config is None:
        return args
    values = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if unknown := sorted(set(values) - (set(vars(args)) - {"config"})):
        parser.error(f"{args.config} sets unknown options: {', '.join(unknown)}")
    # Defaults are not checked by argparse, so the values of the file are.
    for action in parser._actions:
        if action.dest not in values or values[action.dest] is None:
            continue
        value = values[action.dest]
        if action.nargs == 0:
            if not isinstance(value, bool):
                parser.error(f"{args.config}: {action.dest} must be true or false, not {value!r}")
            continue
        if isinstance(value, list) != (action.nargs in ("+", "*")):
            parser.error(f"{args.config}: {action.dest} must be {'a list' if action.nargs in ('+', '*') else 'a single value'}, not {value!r}")
        try:
            items = [parser._get_value(action, str(v)) for v in (value if isinstance(value, list) else [value])]
            for item in items:
                parser._check_value(action, item)
        except argparse.ArgumentError as err:
            parser.error(f"{args.config}: {err}")
        values[action.dest] = items if isinstance(value, list) else items[0]
    parser.set_defaults(**values)
    return parser.parse_args(argv)


def canonicalize_for_renderer(genome: Genome) -> Genome:
    """Merge duplicate enabled ``(in_id, out_id)`` edges additively, as the renderer does."""
    g = genome.clone()
    sum_w: dict[tuple[int, int], float] = {}
    last: dict[tuple[int, int], int] = {}
    for innov, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            sum_w[pair] = sum_w.get(pair, 0.0) + float(conn.weight)
            last[pair] = innov
    for innov, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            if last.get(pair) == innov:
                conn.weight = sum_w[pair]
            else:
                conn.enabled = False
    return g


def genome_signature(genome: Genome) -> tuple[Any, ...]:
    """Genotype identity ignoring ``genome_id`` (catches elitism clones)."""
    nodes = tuple(sorted((int(nid), int(n.kind), int(n.activation_id), round(float(n.bias), 6)) for nid, n in genome.nodes.items()))
    conns = tuple(
        sorted(
            (int(c.in_id), int(c.out_id), round(float(c.weight), 6))
            for c in genome.connections.values()
            if c.enabled
        )
    )
    return (nodes, conns)


def match_genomes_by_size(
    pools: Mapping[str, Sequence[tuple[Genome, float]]],
    n_per_arm: int,
    *,
    target_hidden: float | None = None,
    min_hidden: int = 1,
) -> tuple[dict[str, list[Genome]], dict[str, Any]]:
    """Select ``n_per_arm`` distinct genomes per arm with hidden-node count closest to a common target.

    The target defaults to the median hidden-node count over the union of all arms' eligible pools
    (genomes with at least ``min_hidden`` hidden nodes, which the layerized audit needs). Ties are
    broken by higher selector score, then lower ``genome_id``. The report lists the selected sizes
    and the largest deviation from the target per arm, so the quality of the match is visible.
    """
    eligible: dict[str, list[tuple[Genome, float]]] = {}
    for arm, pool in pools.items():
        seen: set[tuple[Any, ...]] = set()
        uniq: list[tuple[Genome, float]] = []
        for g, sc in pool:
            if len(g.hidden_ids()) < min_hidden:
                continue
            sig = genome_signature(g)
            if sig in seen:
                continue
            seen.add(sig)
            uniq.append((g, float(sc) if math.isfinite(float(sc)) else -math.inf))
        eligible[arm] = uniq
    all_sizes = [len(g.hidden_ids()) for pool in eligible.values() for g, _ in pool]
    if target_hidden is None:
        target = float(np.median(all_sizes)) if all_sizes else float(min_hidden)
    else:
        target = float(target_hidden)

    selected: dict[str, list[Genome]] = {}
    report: dict[str, Any] = {"target_hidden": target, "min_hidden": int(min_hidden), "arms": {}}
    for arm, pool in eligible.items():
        ranked = sorted(pool, key=lambda gs: (abs(len(gs[0].hidden_ids()) - target), -gs[1], int(gs[0].genome_id)))
        pick = [g for g, _ in ranked[: max(0, int(n_per_arm))]]
        selected[arm] = pick
        sizes = [len(g.hidden_ids()) for g in pick]
        report["arms"][arm] = {
            "pool_size": len(pools.get(arm, ())),
            "eligible_distinct": len(pool),
            "selected": len(pick),
            "selected_hidden_nodes": sizes,
            "mean_hidden_nodes": float(np.mean(sizes)) if sizes else math.nan,
            "max_abs_deviation_from_target": float(max(abs(s - target) for s in sizes)) if sizes else math.nan,
            "short_of_request": len(pick) < int(n_per_arm),
        }
    return selected, report


def twin_spread_summary(evolved: float, twins: Sequence[float]) -> dict[str, float]:
    r"""Evolved value against $K$ twins: mean, sample SD, range, $\Delta$ and $|\Delta| / s_{\mathrm{twin}}$."""
    t = np.asarray([float(v) for v in twins], dtype=np.float64)
    t = t[np.isfinite(t)]
    out: dict[str, float] = {"evolved": float(evolved), "num_twins": float(t.size)}
    if t.size == 0:
        out.update(twin_mean=math.nan, twin_sd=math.nan, twin_min=math.nan, twin_max=math.nan,
                   diff=math.nan, abs_diff_over_twin_sd=math.nan)
        return out
    mean = float(t.mean())
    sd = sample_sd(t) if t.size > 1 else math.nan
    diff = float(evolved) - mean
    out.update(
        twin_mean=mean,
        twin_sd=sd,
        twin_min=float(t.min()),
        twin_max=float(t.max()),
        diff=diff,
        abs_diff_over_twin_sd=(abs(diff) / sd) if (sd == sd and sd > 0.0) else math.nan,
    )
    return out


def dense_forgetting_metrics(report: Any) -> dict[str, Any]:
    """The fields that an audit holds of a :class:`~efe_picbreeder.diagnostics.layerize.LayerizedMaskedForgettingReport`."""
    return {
        "dense_forget_held_out_mse": float(report.held_out_mse),
        "dense_forget_dinov2_drift": float(report.dinov2_cosine_drift),
        "dense_forget_in_mask_mse_initial": float(report.in_mask_mse_initial),
        "dense_forget_in_mask_mse_final": float(report.in_mask_mse_final),
        "dense_forget_in_mask_adaptation_ratio": float(report.in_mask_adaptation_ratio),
        "dense_forget_held_out_dinov2_drift": float(report.held_out_cosine_drift),
        # Both errors before training and after every step, read by :func:`held_out_mse_at_share`.
        "dense_forget_in_mask_mse_path": [float(v) for v in report.in_mask_mse_path],
        "dense_forget_held_out_mse_path": [float(v) for v in report.held_out_mse_path],
    }


def _structural_metrics(
    model: Any,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    specs: list[tuple[int, int, torch.Tensor]],
    *,
    render_size: int,
    num_sweeps: int,
    sweep_deltas: torch.Tensor,
    sweep_seed: int,
    forget_steps: int,
    forget_lr: float,
    mask_type: str,
    edit_type: str,
) -> dict[str, Any]:
    from efe_picbreeder.diagnostics.layerize import (
        extract_layer_maps_and_pca,
        run_layer_column_sweeps,
        run_layerized_masked_forgetting,
    )

    maps = extract_layer_maps_and_pca(model, renderer, render_size=render_size, corr_threshold=0.98)
    sweeps = run_layer_column_sweeps(
        model=model,
        renderer=renderer,
        encoder=encoder,
        num_sweeps=num_sweeps,
        deltas=sweep_deltas,
        render_size=render_size,
        seed=sweep_seed,
        specs=specs,
    )
    fg = run_layerized_masked_forgetting(
        model=model,
        renderer=renderer,
        encoder=encoder,
        mask_type=mask_type,
        edit_type=edit_type,
        steps=forget_steps,
        lr=forget_lr,
        render_size=render_size,
    )
    return {
        "num_novel_maps": float(maps.num_novel_maps),
        "novel_map_fraction": float(maps.novel_map_fraction),
        # Live-unit denominator (audit D2); reported beside the all-unit fraction, not in UFR_METRICS.
        "novel_map_fraction_active": float(maps.novel_map_fraction_active),
        "num_novel_live_maps": float(maps.num_novel_live_maps),
        "num_active_hidden_neurons": float(maps.num_active_hidden_neurons),
        "num_structural_novel": float(maps.num_structural_novel),
        "total_hidden_neurons": float(maps.total_hidden_neurons),
        "raw_hidden_sym_energy": float(maps.raw_hidden_sym_energy),
        "raw_active_hidden_sym_energy": float(maps.raw_active_hidden_sym_energy),
        "pca_active_hidden_sym_energy": float(maps.pca_active_hidden_sym_energy),
        "col_sweep_straightness": float(sweeps.mean_path_straightness),
        "col_sweep_mid_jitter": float(sweeps.mean_mid_sweep_jitter),
        "col_sweep_min_id_retention": float(sweeps.mean_min_identity_retention),
        "col_sweep_sym_preservation": float(sweeps.mean_sym_preservation),
        "col_sweep_num_active": float(sweeps.num_active_sweeps),
        "col_sweep_active_straightness": float(sweeps.active_mean_path_straightness),
        "col_sweep_active_mid_jitter": float(sweeps.active_mean_mid_sweep_jitter),
        "col_sweep_active_min_id_retention": float(sweeps.active_mean_min_identity_retention),
        "col_sweep_active_sym_preservation": float(sweeps.active_mean_sym_preservation),
        **dense_forgetting_metrics(fg),
    }


def _sparse_forgetting(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    *,
    render_size: int,
    forget_steps: int,
    forget_lr: float,
    mask_type: str,
    edit_type: str,
) -> dict[str, Any]:
    from efe_picbreeder.diagnostics.ufr_tests import run_masked_finetuning_forgetting

    rep = run_masked_finetuning_forgetting(
        genome=genome,
        renderer=renderer,
        encoder=encoder,
        mask_type=mask_type,
        edit_type=edit_type,
        steps=forget_steps,
        lr=forget_lr,
        render_size=render_size,
    )
    return {
        "sparse_forget_held_out_mse": float(rep.held_out_mse),
        "sparse_forget_dinov2_drift": float(rep.dinov2_cosine_drift),
        "sparse_forget_in_mask_mse_initial": float(rep.in_mask_mse_initial),
        "sparse_forget_in_mask_mse_final": float(rep.in_mask_mse_final),
        "sparse_forget_in_mask_adaptation_ratio": float(rep.in_mask_adaptation_ratio),
        "sparse_forget_held_out_dinov2_drift": float(rep.held_out_cosine_drift),
        "sparse_forget_in_mask_mse_path": [float(v) for v in rep.in_mask_mse_path],
        "sparse_forget_held_out_mse_path": [float(v) for v in rep.held_out_mse_path],
    }


def audit_genome_against_twins(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    *,
    num_twins: int = 3,
    twin_seed_base: int = 0,
    render_size: int = 112,
    num_sweeps: int = 16,
    sweep_steps: int = 17,
    sweep_delta_max: float = 1.5,
    sweep_seed: int = 1000,
    forget_steps: int = 150,
    forget_lr: float = 3e-3,
    mask_type: str = "right_half",
    edit_type: str = "warm_shift",
    dense_twin_steps: int = 6000,
    dense_twin_lr: float = 3e-3,
    dense_twin_target_psnr: float = 40.0,
    dense_twin_max_restarts: int = 3,
    dense_twin_polish_steps: int = 0,
    include_sparse: bool = True,
    sparse_twin_steps: int = 1500,
    sparse_twin_lr: float = 0.02,
    sparse_twin_target_psnr: float = 40.0,
    sparse_twin_max_restarts: int = 2,
    twin_dir: str | Path | None = None,
    sparse_depth_blocks: bool = False,
    twin_workers: int = 1,
) -> dict[str, Any]:
    """Structural-only UFR audit of ``genome`` against ``num_twins`` independently seeded SGD twins.

    Dense twins are LeCun-initialized copies of the layerized architecture trained to the evolved
    image (:func:`train_layerized_sgd_twin`); sparse twins keep the NEAT topology with fresh weights
    (:func:`train_sgd_twin`). Twin ``k`` uses seed ``twin_seed_base + 7919 k``. Every twin is
    reported with its reconstruction $R^2$ and PSNR and a parity flag (:data:`R2_MIN`,
    :data:`PSNR_MIN`). The audit keeps every twin; the exclusion is applied at the genome level by
    :func:`aggregate_selector_ufr`, which drops the genome from the novel-map and forgetting
    comparisons if any of its $K$ dense (or, for sparse metrics, sparse) twins misses parity.
    ``*_twin_target_psnr`` only steer training restarts; they are not the parity threshold.

    ``sparse_depth_blocks`` trains the sparse twins with the faster forward pass of :class:`DifferentiableCPPN`, and
    ``twin_workers`` above 1 trains the twins side by side in that many single-thread processes. Both change the last
    bits of the trained parameters, which the stored runs did not.
    With ``twin_dir`` every twin is kept there, so that a probe can be repeated without training again:
    ``dense_twin_<k>.pt`` holds the ``state_dict`` of a clone of the layerized genome, ``sparse_twin_<k>.json`` a genome.
    """
    from efe_picbreeder.diagnostics.layerize import (
        LayerizedCPPN,
        float32_render_sensitivity,
        sample_layer_column_specs,
        train_layerized_sgd_twin,
    )
    from efe_picbreeder.diagnostics.weight_space import train_sgd_twin

    g = canonicalize_for_renderer(genome)
    oracle = LayerizedCPPN(g, renderer)
    max_diff = float(oracle.verify_equivalence(g, render_size=render_size, atol=1e-4, strict=False))
    # An ill-conditioned genome can miss the absolute 1e-4 bar by float32 summation order alone; such a
    # gap is accepted only when it is within LAYERIZE_ROUNDOFF_FACTOR of the measured one-ulp weight
    # sensitivity of the reference render. A porting error is orders of magnitude larger and still raises.
    # The sensitivity is measured for every genome (a few renders): a genome whose two render paths
    # happen to agree can still be ill-conditioned, so the gap alone does not certify it.
    fp32_sensitivity: float | None = float32_render_sensitivity(g, renderer, render_size=render_size)
    fp32_determined = render_is_fp32_determined({"layerize_fp32_sensitivity": fp32_sensitivity})
    if max_diff >= 1e-4:
        if max_diff > LAYERIZE_ROUNDOFF_FACTOR * fp32_sensitivity:
            raise AssertionError(
                f"LayerizedCPPN equivalence check failed: max_abs_diff={max_diff:.3e} exceeds 1e-4 and "
                f"{LAYERIZE_ROUNDOFF_FACTOR:g} x the float32 one-ulp sensitivity {fp32_sensitivity:.3e}"
            )
    specs = sample_layer_column_specs(oracle.layer_widths, num_sweeps=num_sweeps, seed=sweep_seed)
    deltas = torch.linspace(-float(sweep_delta_max), float(sweep_delta_max), steps=int(sweep_steps))
    common = dict(
        render_size=render_size,
        num_sweeps=num_sweeps,
        sweep_deltas=deltas,
        sweep_seed=sweep_seed,
        forget_steps=forget_steps,
        forget_lr=forget_lr,
        mask_type=mask_type,
        edit_type=edit_type,
    )
    sparse_kw = dict(render_size=render_size, forget_steps=forget_steps, forget_lr=forget_lr,
                     mask_type=mask_type, edit_type=edit_type)

    evolved = _structural_metrics(oracle, renderer, encoder, specs, **common)
    if include_sparse:
        evolved.update(_sparse_forgetting(g, renderer, encoder, **sparse_kw))

    dense_kw: dict[str, Any] = dict(steps=dense_twin_steps, lr=dense_twin_lr, render_size=render_size,
                                    target_psnr=dense_twin_target_psnr, early_stop_psnr=dense_twin_target_psnr + 4.0,
                                    max_restarts=dense_twin_max_restarts, polish_steps=dense_twin_polish_steps)
    sparse_train_kw: dict[str, Any] = dict(steps=sparse_twin_steps, lr=sparse_twin_lr, render_size=render_size,
                                           target_psnr=sparse_twin_target_psnr, max_restarts=sparse_twin_max_restarts,
                                           **({"depth_blocks": True} if sparse_depth_blocks else {}))
    seeds_k = [int(twin_seed_base) + 7919 * k for k in range(max(0, int(num_twins)) if fp32_determined else 0)]
    trained: list[dict[str, Any]] = []
    if int(twin_workers) > 1 and len(seeds_k) > 1:
        if type(renderer) is not CPPNRenderer:
            raise ValueError("twin_workers above 1 rebuilds the renderer in each process and needs a plain CPPNRenderer")
        jobs = [{"genome": g, "cfg": renderer.cfg, "device": str(renderer.device), "seed": s, "dense_kw": dense_kw,
                 "sparse_kw": sparse_train_kw if include_sparse else None} for s in seeds_k]
        with TWIN_POOL(max_workers=min(int(twin_workers), 8), initializer=torch.set_num_threads, initargs=(1,)) as pool:
            trained = list(pool.map(_train_twin_job, jobs))

    twins: list[dict[str, Any]] = []
    # An ill-conditioned genome is excluded from every metric, so its twins would never be used.
    for k, t_seed in enumerate(seeds_k):
        if trained:
            dense_model = oracle.clone_model()
            dense_model.load_state_dict(trained[k]["dense_state"])
            dense_info = trained[k]["dense_info"]
        else:
            dense_model, dense_info = train_layerized_sgd_twin(genome=g, renderer=renderer, seed=t_seed, **dense_kw)
        rec: dict[str, Any] = {
            "twin_index": k,
            "twin_seed": t_seed,
            "dense_twin_psnr": float(dense_info["psnr"]),
            "dense_twin_r2": float(dense_info["r2"]),
        }
        if twin_dir is not None:
            Path(twin_dir).mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": dense_model.state_dict(), **rec}, Path(twin_dir) / f"dense_twin_{k}.pt")
        rec["dense_twin_meets_parity"] = genome_parity_record(
            {"t": {"r2": rec["dense_twin_r2"], "psnr": rec["dense_twin_psnr"]}}
        )["genome_ok"]
        rec.update(_structural_metrics(dense_model, renderer, encoder, specs, **common))
        if include_sparse:
            if trained:
                sparse_genome, sparse_info = trained[k]["sparse_genome"], trained[k]["sparse_info"]
            else:
                sparse_genome, sparse_info = train_sgd_twin(target_genome=g, renderer=renderer, seed=t_seed, **sparse_train_kw)
            if twin_dir is not None:
                (Path(twin_dir) / f"sparse_twin_{k}.json").write_text(json.dumps(sparse_genome.to_dict(), default=float), encoding="utf-8")
            rec["sparse_twin_psnr"] = float(sparse_info["psnr"])
            rec["sparse_twin_r2"] = float(sparse_info["r2"])
            rec["sparse_twin_meets_parity"] = genome_parity_record(
                {"t": {"r2": rec["sparse_twin_r2"], "psnr": rec["sparse_twin_psnr"]}}
            )["genome_ok"]
            rec.update(_sparse_forgetting(sparse_genome, renderer, encoder, **sparse_kw))
        twins.append(rec)

    spread = {
        m: twin_spread_summary(evolved[m], [t[m] for t in twins])
        for m in UFR_METRICS
        if m in evolved
    }
    return {
        "genome_id": int(genome.genome_id),
        "num_nodes": int(len(g.nodes)),
        "num_hidden_nodes": int(len(g.hidden_ids())),
        "num_enabled_conns": int(len(g.enabled_connections())),
        "layer_widths": list(oracle.layer_widths),
        "layerize_max_abs_diff": max_diff,
        "layerize_fp32_sensitivity": fp32_sensitivity,
        "layerize_fp32_determined": fp32_determined,
        "evolved": evolved,
        "twins": twins,
        "twin_spread": spread,
        "parity": audit_parity(twins, include_sparse=include_sparse),
        "edit_learned": audit_edit_learned({"evolved": evolved, "twins": twins}),
    }


TWIN_POOL = ProcessPoolExecutor


def _train_twin_job(job: Mapping[str, Any]) -> dict[str, Any]:
    """Train the dense and, if asked, the sparse twin of one seed (a process-pool worker)."""
    from efe_picbreeder.diagnostics.layerize import train_layerized_sgd_twin
    from efe_picbreeder.diagnostics.weight_space import train_sgd_twin

    renderer = CPPNRenderer(job["cfg"], torch.device(job["device"]))
    dense, dense_info = train_layerized_sgd_twin(genome=job["genome"], renderer=renderer, seed=job["seed"], **job["dense_kw"])
    out: dict[str, Any] = {"dense_state": dense.state_dict(), "dense_info": dense_info}
    if job["sparse_kw"] is not None:
        out["sparse_genome"], out["sparse_info"] = train_sgd_twin(
            target_genome=job["genome"], renderer=renderer, seed=job["seed"], **job["sparse_kw"]
        )
    return out


def audit_edit_learned(audit: Mapping[str, Any]) -> dict[str, dict[str, Any] | None]:
    """:func:`edit_learned` of the evolved genome and of every twin, per family; ``None`` for a family without records."""
    runs = [audit.get("evolved") or {}, *audit.get("twins", [])]
    out: dict[str, dict[str, Any] | None] = {}
    for fam in ("dense", "sparse"):
        flags = [edit_learned(r, fam) for r in runs]
        has_family = any(f"{fam}_forget_in_mask_mse_final" in r for r in runs)
        out[fam] = {"evolved": flags[0], "twins": flags[1:]} if has_family else None
    return out


def audit_parity(
    twins: Sequence[Mapping[str, Any]],
    *,
    include_sparse: bool = True,
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    """Per-family parity records (``"dense"``, ``"sparse"``) of one genome from its twin records.

    Every one of the $K$ twins of a family is required, so one twin missing parity excludes the
    genome from that family's metrics. Twin records without ``*_twin_r2`` (written before $R^2$ was
    logged) fail parity. A family absent from the twin records gets ``None``.
    """
    out: dict[str, Any] = {}
    for fam in ("dense", "sparse"):
        if fam == "sparse" and not include_sparse:
            out[fam] = None
            continue
        have = [t for t in twins if f"{fam}_twin_psnr" in t]
        if not have:
            out[fam] = None
            continue
        out[fam] = genome_parity_record(
            {
                f"{fam}_{int(t.get('twin_index', i))}": {"r2": t.get(f"{fam}_twin_r2"), "psnr": t.get(f"{fam}_twin_psnr")}
                for i, t in enumerate(have)
            },
            r2_min=r2_min,
            psnr_min=psnr_min,
        )
    return out


def _genome_included(record: Mapping[str, Any], metric: str, r2_min: float | None, psnr_min: float | None) -> bool:
    """Whether ``record``'s genome enters ``metric``.

    A genome whose render is not float32-determined (:func:`render_is_fp32_determined`) enters no
    metric. Otherwise it enters every metric that is not parity-filtered, and a parity-filtered metric
    only when all twins of the metric's family meet parity.
    """
    audit = record["audit"]
    if not render_is_fp32_determined(audit):
        return False
    if metric not in PARITY_FILTERED_METRICS:
        return True
    fam_rec = audit_parity(audit.get("twins", []), r2_min=r2_min, psnr_min=psnr_min).get(twin_family(metric))
    return bool(fam_rec is not None and fam_rec["genome_ok"])


def _seed_level(
    records: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    metric: str,
    field: str,
    *,
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> list[float] | None:
    """Average ``twin_spread[metric][field]`` over a seed's included genomes.

    A seed with no included finite value gets NaN (it is dropped from paired tests and listed);
    ``None`` when no seed has a value.
    """
    out: list[float] = []
    for s in seeds:
        vals = [
            float(r["audit"]["twin_spread"][metric][field])
            for r in records
            if int(r["seed"]) == int(s)
            and metric in r["audit"]["twin_spread"]
            and _genome_included(r, metric, r2_min, psnr_min)
        ]
        vals = [v for v in vals if math.isfinite(v)]
        out.append(float(np.mean(vals)) if vals else math.nan)
    if not any(math.isfinite(v) for v in out):
        return None
    return out


def selector_parity_block(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    """Excluded counts per arm and twin family, and the per-genome, per-twin $R^2$/PSNR table."""
    out: dict[str, Any] = {
        "r2_min": None if r2_min is None else float(r2_min),
        "psnr_min_db": None if psnr_min is None else float(psnr_min),
        "filtered_metrics": sorted(PARITY_FILTERED_METRICS),
        "rule": "a genome is excluded from the filtered metrics of a twin family (dense or sparse) if any "
        "of its K twins of that family has R^2 < r2_min or PSNR < psnr_min_db (null: no limit)",
        "per_arm": {},
        "genomes": [],
    }
    for arm, recs in records_by_arm.items():
        fam_recs: dict[str, list[dict[str, Any]]] = {"dense": [], "sparse": []}
        for r in recs:
            par = audit_parity(r["audit"].get("twins", []), r2_min=r2_min, psnr_min=psnr_min)
            for fam, fr in par.items():
                # Ill-conditioned genomes enter no metric; leave them out of the parity counts too.
                if fr is not None and render_is_fp32_determined(r["audit"]):
                    fam_recs[fam].append(fr)
            out["genomes"].append(
                {
                    "arm": arm,
                    "seed": int(r["seed"]),
                    "rank": int(r.get("rank", 0)),
                    "genome_id": r["audit"].get("genome_id"),
                    "fp32_determined": render_is_fp32_determined(r["audit"]),
                    "parity": par,
                }
            )
        out["per_arm"][arm] = {fam: summarize_parity(v, r2_min=r2_min, psnr_min=psnr_min) for fam, v in fam_recs.items() if v}
    return out


def edit_learned_block(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    seeds: Sequence[int],
    *,
    reference_arm: str = REFERENCE_ARM,
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    """Runs that did not learn the edit, per arm and family, and the forgetting comparisons without their genomes.

    A genome leaves the comparisons of a family if its own fine-tuning, or that of any of its twins, is known not to
    have learned the edit. Runs whose record cannot tell stay in and are counted. Genomes whose render is not
    float32-determined enter no metric and are not counted.
    """
    out: dict[str, Any] = {
        "max_ratio": float(EDIT_LEARNED_MAX_RATIO),
        "rule": "a run learned the edit if its final in-mask error lies below max_ratio times its initial one; without a "
        "stored initial error, a final error above the largest possible initial one shows that it did not",
        "per_arm": {arm: {} for arm in records_by_arm},
        "not_learned": [],
        "comparisons": {},
    }
    for fam in ("dense", "sparse"):
        kept: dict[str, list[Mapping[str, Any]]] = {}
        for arm, recs in records_by_arm.items():
            kept[arm] = []
            counts = {"num_runs": 0, "num_not_learned": 0, "num_unknown": 0}
            for r in recs:
                flags = audit_edit_learned(r["audit"])[fam]
                if flags is None or not render_is_fp32_determined(r["audit"]):
                    continue
                runs = {"evolved": flags["evolved"], **{f"twin {k}": v for k, v in enumerate(flags["twins"])}}
                failed = [name for name, learned in runs.items() if learned is False]
                counts["num_runs"] += len(runs)
                counts["num_not_learned"] += len(failed)
                counts["num_unknown"] += sum(learned is None for learned in runs.values())
                if failed:
                    out["not_learned"].append({"arm": arm, "seed": int(r["seed"]), "rank": int(r.get("rank", 0)),
                                               "genome_id": r["audit"].get("genome_id"), "family": fam, "runs": failed})
                else:
                    kept[arm].append(r)
            if counts["num_runs"]:
                out["per_arm"][arm][fam] = {**counts, "num_genomes_kept": len(kept[arm])}
        if any(kept.values()):
            sub = aggregate_selector_ufr(kept, seeds, reference_arm=reference_arm, r2_min=r2_min, psnr_min=psnr_min,
                                         metrics=[m for m in UFR_METRICS if m.startswith(f"{fam}_forget_")])
            out["comparisons"][fam] = {"per_arm": sub["per_arm"], "reference_vs_arm": sub["reference_vs_arm"]}
    return out


def aggregate_selector_ufr(
    records_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    seeds: Sequence[int],
    *,
    reference_arm: str = REFERENCE_ARM,
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
    metrics: Sequence[str] | None = None,
) -> dict[str, Any]:
    r"""Seed-level statistics per arm and between the reference arm and each other arm.

    ``records_by_arm[arm]`` holds ``{"seed": s, "audit": audit_genome_against_twins(...)}`` dicts.
    Per arm and metric: the evolved-versus-twin paired comparison over seeds, and the mean twin SD
    beside the mean absolute effect, so that an effect smaller than twin-retraining variance shows.
    Between arms: paired comparisons over seeds of the evolved value and of the evolved-minus-twin
    effect, with Holm adjustment across the non-reference arms for each metric.

    For :data:`PARITY_FILTERED_METRICS` a genome enters only if all $K$ twins of the metric's family
    meet parity ($R^2 \ge$ ``r2_min`` and PSNR $\ge$ ``psnr_min``, ``None`` for no limit); a seed left with no genome is
    dropped from that metric's paired tests (``seeds_dropped``). Exclusion counts are in ``parity``.
    A genome whose render is not float32-determined is excluded from every metric; those genomes are
    listed in ``fp32_ill_conditioned``.

    ``edit_learned`` (:func:`edit_learned_block`) holds the forgetting comparisons without the genomes whose
    fine-tuning did not learn the edit. ``metrics`` restricts the comparisons to some metrics and leaves that block out.
    """

    def _lvl(recs: Sequence[Mapping[str, Any]], m: str, field: str) -> list[float] | None:
        return _seed_level(recs, seeds, m, field, r2_min=r2_min, psnr_min=psnr_min)

    per_arm: dict[str, Any] = {}
    for arm, recs in records_by_arm.items():
        arm_out: dict[str, Any] = {"num_genomes": len(recs)}
        for m in metrics or UFR_METRICS:
            ev = _lvl(recs, m, "evolved")
            tw = _lvl(recs, m, "twin_mean")
            if ev is None or tw is None:
                continue
            inc = [r for r in recs if m in r["audit"]["twin_spread"] and _genome_included(r, m, r2_min, psnr_min)]
            g_abs = [abs(float(r["audit"]["twin_spread"][m]["diff"])) for r in inc]
            g_sd = [float(r["audit"]["twin_spread"][m]["twin_sd"]) for r in inc]
            g_abs = [v for v in g_abs if math.isfinite(v)]
            g_sd = [v for v in g_sd if math.isfinite(v)]
            entry: dict[str, Any] = {
                "parity_filtered": m in PARITY_FILTERED_METRICS,
                "num_genomes_included": len(inc),
                "num_genomes_excluded": sum(1 for r in recs if m in r["audit"]["twin_spread"]) - len(inc),
                "evolved_vs_twin": paired_comparison_finite(
                    ev, tw, higher_is_better=UFR_METRIC_HIGHER_IS_BETTER[m], seeds=seeds
                ),
                "mean_abs_effect_per_genome": float(np.mean(g_abs)) if g_abs else math.nan,
                "mean_twin_sd_per_genome": float(np.mean(g_sd)) if g_sd else math.nan,
            }
            entry["effect_exceeds_twin_sd"] = bool(
                g_abs and g_sd and entry["mean_abs_effect_per_genome"] > entry["mean_twin_sd_per_genome"]
            )
            arm_out[m] = entry
        per_arm[arm] = arm_out

    between: dict[str, Any] = {}
    others = [a for a in records_by_arm if a != reference_arm]
    if reference_arm in records_by_arm:
        ref = records_by_arm[reference_arm]
        for m in metrics or UFR_METRICS:
            m_out: dict[str, Any] = {}
            p_raw: dict[str, float] = {}
            p_eff: dict[str, float] = {}
            for arm in others:
                recs = records_by_arm[arm]
                ev_r, ev_a = _lvl(ref, m, "evolved"), _lvl(recs, m, "evolved")
                d_r, d_a = _lvl(ref, m, "diff"), _lvl(recs, m, "diff")
                if ev_r is None or ev_a is None:
                    continue
                cmp_raw = paired_comparison_finite(
                    ev_r, ev_a, higher_is_better=UFR_METRIC_HIGHER_IS_BETTER[m], seeds=seeds
                )
                m_out[arm] = {"evolved": cmp_raw, "parity_filtered": m in PARITY_FILTERED_METRICS}
                if cmp_raw["status"] == "ok":
                    p_raw[arm] = cmp_raw["p_two_sided"]
                if d_r is not None and d_a is not None:
                    cmp_eff = paired_comparison_finite(
                        d_r, d_a, higher_is_better=UFR_METRIC_HIGHER_IS_BETTER[m], seeds=seeds
                    )
                    m_out[arm]["effect_vs_twin"] = cmp_eff
                    if cmp_eff["status"] == "ok":
                        p_eff[arm] = cmp_eff["p_two_sided"]
            for arm, p in holm_adjust(p_raw).items():
                m_out[arm]["evolved"]["p_holm"] = p
            for arm, p in holm_adjust(p_eff).items():
                m_out[arm]["effect_vs_twin"]["p_holm"] = p
            if m_out:
                between[m] = m_out
    return {
        "unit_of_analysis": "seed (genome values averaged within seed)",
        "seeds": [int(s) for s in seeds],
        "reference_arm": reference_arm,
        "parity": selector_parity_block(records_by_arm, r2_min=r2_min, psnr_min=psnr_min),
        "fp32_ill_conditioned": {
            "sensitivity_max": float(LAYERIZE_FP32_SENSITIVITY_MAX),
            "rule": "a genome whose float32 one-ulp render sensitivity exceeds sensitivity_max "
            "is excluded from every metric",
            "genomes": [
                {
                    "arm": arm,
                    "seed": int(r["seed"]),
                    "rank": int(r.get("rank", 0)),
                    "genome_id": r["audit"].get("genome_id"),
                    "layerize_fp32_sensitivity": r["audit"].get("layerize_fp32_sensitivity"),
                    "layerize_max_abs_diff": r["audit"].get("layerize_max_abs_diff"),
                }
                for arm, recs in records_by_arm.items()
                for r in recs
                if not render_is_fp32_determined(r["audit"])
            ],
        },
        "per_arm": per_arm,
        "reference_vs_arm": between,
        **({} if metrics else {"edit_learned": edit_learned_block(records_by_arm, seeds, reference_arm=reference_arm,
                                                                  r2_min=r2_min, psnr_min=psnr_min)}),
    }

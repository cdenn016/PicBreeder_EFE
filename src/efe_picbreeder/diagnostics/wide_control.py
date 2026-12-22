r"""Twin fit gap and the wide SGD control of Paper 1 (stage 2 addendum of 2026-12-10).

Two reporting blocks shared by the dense-twin scripts (``run_kumar_alignment.py``,
``run_object_ufr_showdown.py``) and, for the fit gap only, the sparse-twin scripts
(``run_ufr_forgetting.py``, ``run_weight_space_experiment.py``).

**Fit gap.** "At parity" means that a twin clears the fit limits passed in, by default the floor of
:mod:`efe_picbreeder.diagnostics.twin_parity` (R^2 at least ``R2_MIN``); ``None`` sets no limit.
:func:`fit_gap_block` reports, for every evolved genome entering a twin comparison and every twin
family, the best R^2 and PSNR the family reached under the script's fixed schedule, the parity flag,
and how many genomes have a twin at parity. Nothing here changes which genomes enter the
pre-specified comparisons.

**Wide SGD control.** An added control, not a replacement: ReLU MLPs with the layerized network's
depth and ``factor`` times its hidden-layer widths (:func:`wide_relu_widths`), trained with the
script's existing ReLU-twin schedule and held to the same fit limit. Because widths differ, novel
maps are compared as a fraction of hidden units, and forgetting by held-out MSE and DINOv2 drift.
Each width has its own parity filter: every genome whose wide twin of that width is at parity enters
that width's comparison, whatever its matched-width twins did. The wide twins are never added to a
script's ``PARITY_REQUIRED_TWINS``. The control is not parameter-matched (a factor-$k$ twin has
roughly $k^2$ times the hidden-to-hidden weights), and :func:`wide_control_block` says so in its
output.

Nothing here trains or loads a model; the functions take dicts, sequences and floats.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from efe_picbreeder.diagnostics.twin_parity import PSNR_MIN, R2_MIN, parity_criterion, twin_meets_parity
from efe_picbreeder.stats import paired_comparison

DEFAULT_WIDE_FACTORS: tuple[int, ...] = (2, 4)
WIDE_TWIN_PREFIX = "relu_mlp_w"
# (output key, report group, field in the report's to_dict(), higher_is_better)
WIDE_CONTROL_METRICS: tuple[tuple[str, str, str, bool], ...] = (
    ("novel_map_fraction", "maps_pca", "novel_map_fraction", False),
    # Width-comparable version: dead units of the wide twins are excluded from the denominator.
    ("novel_map_fraction_active", "maps_pca", "novel_map_fraction_active", False),
    ("forget_held_out_mse", "masked_forgetting", "held_out_mse", False),
    ("forget_dinov2_cosine_drift", "masked_forgetting", "dinov2_cosine_drift", False),
)
WIDE_CONTROL_NOTE = (
    "Added control, not parameter-matched: ReLU MLPs with the layerized network's depth and factor "
    "times its hidden-layer widths (input and output widths unchanged), trained with the existing "
    "ReLU-twin schedule. Each width is compared on the genomes whose wide twin of that width clears the "
    "fit limit given under criterion; novel maps as a fraction of hidden units, forgetting by "
    "held-out MSE and DINOv2 cosine drift. diff = EFE - wide twin."
)


def wide_relu_widths(layer_widths: Sequence[int], factor: int) -> list[int]:
    r"""Widths of a factor-``factor`` wide ReLU twin of a layerized network.

    ``layer_widths`` is ``[w_0, w_1, ..., w_L]`` from ``LayerizedCPPN(genome, renderer).layer_widths``,
    with $w_0$ the CPPN inputs and $w_L$ the outputs. The wide twin keeps the depth $L$ and the input
    and output layers and multiplies every hidden width,

    $$\tilde w_0 = w_0, \quad \tilde w_l = k\, w_l \ (0 < l < L), \quad \tilde w_L = w_L,$$

    with $k$ = ``factor``. ``factor = 1`` returns the matched-width ReLU twin's widths.
    """
    k = int(factor)
    if k < 1 or k != factor:
        raise ValueError(f"factor must be a positive integer, got {factor!r}")
    widths = [int(w) for w in layer_widths]
    if len(widths) < 2:
        raise ValueError(f"layer_widths must have length >= 2, got {widths}")
    return [widths[0]] + [k * w for w in widths[1:-1]] + [widths[-1]]


def wide_twin_name(factor: int) -> str:
    """Twin-family name of the factor-``factor`` wide ReLU twin, for example ``"relu_mlp_w2"``."""
    return f"{WIDE_TWIN_PREFIX}{int(factor)}"


def wide_factor_from_name(name: str) -> int | None:
    """Inverse of :func:`wide_twin_name`; ``None`` for any other twin name."""
    if not name.startswith(WIDE_TWIN_PREFIX):
        return None
    tail = name[len(WIDE_TWIN_PREFIX):]
    return int(tail) if tail.isdigit() and int(tail) >= 1 else None


def _float_or_nan(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def fit_gap_entry(
    info: Mapping[str, Any],
    *,
    psnr_key: str = "psnr",
    r2_key: str = "r2",
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    """``{"best_psnr", "best_r2", "meets_parity"}`` of one twin family on one genome.

    ``info`` is the twin's training-info dict; its PSNR and R^2 are those of the best model the fixed
    schedule returned (the trainers keep the best restart and the best step). Missing values are NaN
    and fail parity.
    """
    psnr = _float_or_nan(info.get(psnr_key))
    r2 = _float_or_nan(info.get(r2_key))
    return {"best_psnr": psnr, "best_r2": r2, "meets_parity": twin_meets_parity(r2, psnr, r2_min=r2_min, psnr_min=psnr_min)}


def fit_gap_block(
    per_genome: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    required_families: Sequence[str] | None = None,
    twin_kind: str = "",
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    """Fit-gap report over genomes and twin families.

    ``per_genome`` maps a genome label (seed or object name, as a string) to ``{family: info}``, with
    ``info`` as in :func:`fit_gap_entry`. ``required_families`` are the families of the script's
    pre-specified comparison (its ``PARITY_REQUIRED_TWINS``); they define
    ``num_with_required_twins_at_parity``. Families present for only some genomes are counted over the
    genomes that have them.

    Returns ``{"criterion", "twin_kind", "families", "required_families", "per_genome", "counts"}``.
    ``per_genome[g]`` holds one :func:`fit_gap_entry` per family plus ``any_twin_at_parity`` and
    ``required_twins_at_parity``; ``counts`` holds the genome counts and, per family, ``n``,
    ``n_at_parity``, the maximum and median best PSNR and R^2, and the genomes at parity.
    """
    families: list[str] = []
    for fams in per_genome.values():
        for f in fams:
            if f not in families:
                families.append(str(f))
    req = list(required_families) if required_families is not None else list(families)

    out_per_genome: dict[str, dict[str, Any]] = {}
    for g, fams in per_genome.items():
        entry: dict[str, Any] = {
            str(f): fit_gap_entry(info, r2_min=r2_min, psnr_min=psnr_min) for f, info in fams.items()
        }
        flags = [e["meets_parity"] for e in entry.values()]
        entry["any_twin_at_parity"] = bool(any(flags))
        entry["required_twins_at_parity"] = bool(req) and all(
            f in entry and bool(entry[f]["meets_parity"]) for f in req
        )
        out_per_genome[str(g)] = entry

    def _stat(vals: list[float], fn: Any) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(fn(arr)) if arr.size else math.nan

    per_family: dict[str, dict[str, Any]] = {}
    for f in families:
        rows = [(g, e[f]) for g, e in out_per_genome.items() if f in e]
        psnrs = [r["best_psnr"] for _, r in rows]
        r2s = [r["best_r2"] for _, r in rows]
        per_family[f] = {
            "n": len(rows),
            "n_at_parity": sum(1 for _, r in rows if r["meets_parity"]),
            "genomes_at_parity": [g for g, r in rows if r["meets_parity"]],
            "best_psnr_max": _stat(psnrs, np.max),
            "best_psnr_median": _stat(psnrs, np.median),
            "best_r2_max": _stat(r2s, np.max),
            "best_r2_median": _stat(r2s, np.median),
        }

    return {
        "criterion": parity_criterion(r2_min=r2_min, psnr_min=psnr_min),
        "twin_kind": twin_kind,
        "families": families,
        "required_families": req,
        "per_genome": out_per_genome,
        "counts": {
            "num_genomes": len(out_per_genome),
            "num_with_any_twin_at_parity": sum(1 for e in out_per_genome.values() if e["any_twin_at_parity"]),
            "num_with_required_twins_at_parity": sum(
                1 for e in out_per_genome.values() if e["required_twins_at_parity"]
            ),
            "per_family": per_family,
        },
    }


def _metric_value(cond: Mapping[str, Any], group: str, field: str) -> float:
    return _float_or_nan(cond.get(group, {}).get(field))


def _mean_sd(values: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": math.nan, "std": 0.0, "n": 0}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0, "n": int(arr.size)}


def wide_control_block(
    per_genome: Mapping[str, Mapping[str, Any]],
    *,
    factors: Sequence[int],
    efe_key: str = "layerized_efe",
    confidence: float = 0.95,
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    r"""Per-genome entries and per-width paired comparisons of the wide SGD control.

    ``per_genome`` maps a genome label to its condition records: ``per_genome[g][efe_key]`` and
    ``per_genome[g][wide_twin_name(k)]`` each hold ``"maps_pca"`` and ``"masked_forgetting"`` dicts
    (``to_dict()`` of the layerize reports); the wide records also hold ``"train_info"`` with
    ``"psnr"`` and ``"r2"`` and may hold ``"layer_widths"`` and ``"num_parameters"``. A genome
    without a record for width $k$ is skipped for that width.

    For width $k$ the included genomes are those whose wide twin meets parity. On them, each metric of
    :data:`WIDE_CONTROL_METRICS` is compared with :func:`efe_picbreeder.stats.paired_comparison`
    (exact sign-flip p and paired t interval) on $d = \text{EFE} - \text{wide}$; genomes with a
    non-finite value of that metric are dropped from both arms and listed. With no usable pair the
    comparison has ``status = "no_valid_pairs"``.
    """
    metric_names = [m[0] for m in WIDE_CONTROL_METRICS]
    out_per_genome: dict[str, dict[str, Any]] = {}
    aggregate: dict[str, dict[str, Any]] = {}

    for k in factors:
        name = wide_twin_name(k)
        rows: list[tuple[str, dict[str, float], dict[str, float], bool]] = []
        for g, conds in per_genome.items():
            if name not in conds or efe_key not in conds:
                continue
            wide = conds[name]
            efe = conds[efe_key]
            info = wide.get("train_info", {})
            r2 = _float_or_nan(info.get("r2"))
            psnr = _float_or_nan(info.get("psnr"))
            ok = twin_meets_parity(r2, psnr, r2_min=r2_min, psnr_min=psnr_min)
            efe_vals = {m: _metric_value(efe, grp, fld) for m, grp, fld, _ in WIDE_CONTROL_METRICS}
            wide_vals = {m: _metric_value(wide, grp, fld) for m, grp, fld, _ in WIDE_CONTROL_METRICS}
            rows.append((str(g), efe_vals, wide_vals, ok))
            out_per_genome.setdefault(str(g), {"efe": efe_vals})[name] = {
                "factor": int(k),
                "layer_widths": list(wide.get("layer_widths", info.get("layer_widths", []))),
                "num_parameters": wide.get("num_parameters", info.get("num_parameters")),
                "psnr": psnr,
                "r2": r2,
                "meets_parity": ok,
                **wide_vals,
            }

        included = [r for r in rows if r[3]]
        comparisons: dict[str, Any] = {}
        for m, _grp, _fld, hib in WIDE_CONTROL_METRICS:
            usable = [r for r in included if math.isfinite(r[1][m]) and math.isfinite(r[2][m])]
            dropped = [r[0] for r in included if r not in usable]
            if not usable:
                comparisons[m] = {"status": "no_valid_pairs", "n": 0, "genomes_dropped": dropped, "higher_is_better": hib}
                continue
            comp = paired_comparison(
                [r[1][m] for r in usable], [r[2][m] for r in usable], higher_is_better=hib, confidence=confidence
            )
            comp["status"] = "ok"
            comp["genomes_used"] = [r[0] for r in usable]
            comp["genomes_dropped"] = dropped
            comparisons[m] = comp

        aggregate[name] = {
            "factor": int(k),
            "n_genomes": len(rows),
            "n_at_parity": len(included),
            "included_genomes": [r[0] for r in included],
            "excluded_genomes": [r[0] for r in rows if not r[3]],
            "efe": {m: _mean_sd([r[1][m] for r in included]) for m in metric_names},
            "wide": {m: _mean_sd([r[2][m] for r in included]) for m in metric_names},
            "comparisons": comparisons,
        }

    return {
        "enabled": True,
        "note": WIDE_CONTROL_NOTE,
        "parameter_matched": False,
        "criterion": parity_criterion(r2_min=r2_min, psnr_min=psnr_min),
        "factors": [int(k) for k in factors],
        "twins": [wide_twin_name(k) for k in factors],
        "width_rule": "hidden widths times factor; input and output widths unchanged",
        "metrics": {m: {"group": grp, "field": fld, "higher_is_better": hib} for m, grp, fld, hib in WIDE_CONTROL_METRICS},
        "per_genome": out_per_genome,
        "aggregate": aggregate,
    }

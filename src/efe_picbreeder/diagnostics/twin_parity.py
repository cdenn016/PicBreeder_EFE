r"""Twin fit in Paper 1 (``efe_picbreeder``): what is recorded, and when a poor fit excludes a genome.

An SGD twin is a freshly initialized network trained to reproduce an evolved CPPN's image. Its fit is

$$R^2 = 1 - \frac{\sum_p (y_p - \hat y_p)^2}{\sum_p (y_p - \bar y)^2},
\qquad
\mathrm{PSNR} = 10 \log_{10} \frac{1}{\mathrm{MSE}(\hat y, y)},$$

with $y$ the evolved image and $\hat y$ the twin's reconstruction on the same pixel grid (values in
$[0, 1]$). Every summary carries both for every twin.

The rule since 2026-12-21 (``docs/stage2-decisions_2026-12-09.md``, addendum of that date):

* The ten hero genomes and the three objects are reported whatever the fit of their twins. Their
  scripts pass ``r2_min=None``, which admits every genome.
* The selector and random-network comparisons, some of whose twins fail outright, use a floor of
  $R^2 \ge$ :data:`R2_MIN` and no PSNR condition (:data:`PSNR_MIN` is ``None``). The floor removes
  failed fits. It does not show that a twin draws the same picture, because $R^2$ is dominated by
  smooth background. ``scripts/analyze_twin_fit.py`` repeats the comparisons over a range of limits.

The earlier rule ($R^2 \ge 0.99$ and PSNR $\ge 38$ dB) had no stated basis, and because training stops
near 42 dB it excluded low-variance images that no twin could have passed. It is kept as
:data:`REGISTERED_R2_MIN` and :data:`REGISTERED_PSNR_MIN` for the experiments registered under it, and
Paper 2 still uses those numbers (``llm_efe_picbreeder.diagnostics.stage2_controls``).

A genome with $K$ twins is excluded when *any* required twin misses the limit; one under-fit twin is
enough, because the twin mean and the twin spread both use every twin. Excluded genomes are counted and
reported, never silently dropped. A missing or non-finite value fails any limit set on it.

Nothing here loads a model; the functions take tensors, arrays, floats and dicts.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from efe_picbreeder.stats import paired_comparison

R2_MIN: float = 0.95
PSNR_MIN: float | None = None
REGISTERED_R2_MIN: float = 0.99
REGISTERED_PSNR_MIN: float = 38.0


def parity_criterion(*, r2_min: float | None = R2_MIN, psnr_min: float | None = PSNR_MIN) -> dict[str, Any]:
    """The exclusion rule as a JSON-ready dict, for summaries. ``None`` means no limit on that measure."""
    limits = [t for t, v in (("R^2 < r2_min", r2_min), ("PSNR < psnr_min_db", psnr_min)) if v is not None]
    return {
        "r2_min": None if r2_min is None else float(r2_min),
        "psnr_min_db": None if psnr_min is None else float(psnr_min),
        "rule": "genome excluded from novel-map and forgetting comparisons if any required twin has "
        f"{' or '.join(limits)} (non-finite fails)" if limits else "no genome is excluded for the fit of its twins",
    }


def compute_image_r2(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray, eps: float = 1e-12) -> float:
    r"""Coefficient of determination $R^2 = 1 - SS_{\mathrm{res}} / SS_{\mathrm{tot}}$ over all pixels and channels.

    Same definition as Paper 2's ``compute_field_r2``. A constant target ($SS_{\mathrm{tot}} \le$ ``eps``)
    gives 1 for an exact fit and 0 otherwise.
    """
    p = torch.as_tensor(pred).detach().double().reshape(-1)
    t = torch.as_tensor(target).detach().double().reshape(-1)
    if p.shape != t.shape:
        raise ValueError(f"pred and target differ in size: {tuple(p.shape)} vs {tuple(t.shape)}")
    ss_res = float((t - p).pow(2).sum().item())
    ss_tot = float((t - t.mean()).pow(2).sum().item())
    if ss_tot <= eps:
        return 1.0 if ss_res <= eps else 0.0
    return float(1.0 - ss_res / ss_tot)


def compute_image_psnr(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray, eps: float = 1e-10) -> float:
    r"""$\mathrm{PSNR} = 10 \log_{10}(1 / \mathrm{MSE})$ in dB for images in $[0, 1]$ (as ``weight_space.compute_psnr``)."""
    p = torch.as_tensor(pred).detach().double().reshape(-1)
    t = torch.as_tensor(target).detach().double().reshape(-1)
    mse = float((p - t).pow(2).mean().item())
    return float(10.0 * math.log10(1.0 / max(mse, eps)))


def twin_meets_parity(
    r2: float | None, psnr: float | None, *, r2_min: float | None = R2_MIN, psnr_min: float | None = PSNR_MIN
) -> bool:
    r"""True when $R^2 \ge$ ``r2_min`` and PSNR $\ge$ ``psnr_min``.

    A limit of ``None`` is not applied; a missing or non-finite value fails a limit that is set.
    """
    return all(
        limit is None or (value is not None and math.isfinite(float(value)) and float(value) >= float(limit))
        for value, limit in ((r2, r2_min), (psnr, psnr_min))
    )


def twin_parity_entry(
    r2: float | None, psnr: float | None, *, r2_min: float | None = R2_MIN, psnr_min: float | None = PSNR_MIN
) -> dict[str, Any]:
    """``{"r2", "psnr", "meets_parity"}`` for one twin (missing values become NaN)."""
    r2_f = float(r2) if r2 is not None else math.nan
    psnr_f = float(psnr) if psnr is not None else math.nan
    return {"r2": r2_f, "psnr": psnr_f, "meets_parity": twin_meets_parity(r2_f, psnr_f, r2_min=r2_min, psnr_min=psnr_min)}


def genome_parity_record(
    twins: Mapping[str, Mapping[str, Any]],
    *,
    required_twins: Sequence[str] | None = None,
    r2_key: str = "r2",
    psnr_key: str = "psnr",
    r2_min: float | None = R2_MIN,
    psnr_min: float | None = PSNR_MIN,
) -> dict[str, Any]:
    """Parity record of one genome with $K$ twins.

    ``twins`` maps a twin name (for example ``"dense_0"`` or ``"relu"``) to a dict holding its $R^2$
    and PSNR under ``r2_key`` and ``psnr_key``. The genome is included (``genome_ok``) only when every
    twin in ``required_twins`` (all twins when ``None``) meets :func:`twin_meets_parity`; a genome
    with no required twin has no parity evidence and is excluded.
    """
    names = list(required_twins) if required_twins is not None else list(twins)
    missing = [n for n in names if n not in twins]
    if missing:
        raise KeyError(f"genome has no parity record for required twins {missing}")
    rec_twins = {
        str(name): twin_parity_entry(info.get(r2_key), info.get(psnr_key), r2_min=r2_min, psnr_min=psnr_min)
        for name, info in twins.items()
    }
    failed = [n for n in names if not rec_twins[n]["meets_parity"]]
    return {
        "twins": rec_twins,
        "required_twins": names,
        "failed_twins": failed,
        "genome_ok": bool(names) and not failed,
    }


def summarize_parity(
    records: Sequence[Mapping[str, Any]], *, r2_min: float | None = R2_MIN, psnr_min: float | None = PSNR_MIN
) -> dict[str, Any]:
    """Counts of included and excluded genomes and per-twin $R^2$/PSNR statistics.

    ``records`` are :func:`genome_parity_record` outputs (extra keys such as seed or arm are kept in
    the caller's per-genome list, not here).
    """
    n = len(records)
    n_ok = sum(1 for r in records if bool(r.get("genome_ok", False)))
    per_twin: dict[str, dict[str, Any]] = {}
    for r in records:
        for name, t in r.get("twins", {}).items():
            d = per_twin.setdefault(name, {"r2": [], "psnr": [], "n_miss": 0})
            d["r2"].append(float(t["r2"]))
            d["psnr"].append(float(t["psnr"]))
            d["n_miss"] += 0 if t["meets_parity"] else 1

    def _stat(vals: list[float], fn: Any) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(fn(arr)) if arr.size else math.nan

    return {
        "criterion": parity_criterion(r2_min=r2_min, psnr_min=psnr_min),
        "num_genomes": n,
        "num_included": n_ok,
        "num_excluded": n - n_ok,
        "per_twin": {
            name: {
                "n": len(d["r2"]),
                "n_missing_parity": int(d["n_miss"]),
                "r2_min": _stat(d["r2"], np.min),
                "r2_mean": _stat(d["r2"], np.mean),
                "psnr_min": _stat(d["psnr"], np.min),
                "psnr_mean": _stat(d["psnr"], np.mean),
            }
            for name, d in per_twin.items()
        },
    }


def finite_mean(values: Sequence[float]) -> float:
    """Mean over finite entries; NaN when there are none."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else math.nan


def mean_over_included(values: Sequence[float], included: Sequence[bool]) -> float:
    """Mean of ``values`` over entries whose genome passed parity; NaN when none did."""
    if len(values) != len(included):
        raise ValueError(f"{len(values)} values but {len(included)} inclusion flags")
    return finite_mean([v for v, ok in zip(values, included) if ok])


def paired_comparison_finite(
    a: Sequence[float],
    b: Sequence[float],
    *,
    higher_is_better: bool,
    seeds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """:func:`efe_picbreeder.stats.paired_comparison` on the seeds where both values are finite.

    A seed whose every genome was excluded for parity has a NaN value; it is dropped from both arms
    and listed in ``seeds_dropped``. With no finite pair the result has ``status="no_valid_pairs"``.
    """
    xa = np.asarray([float(v) for v in a], dtype=np.float64)
    xb = np.asarray([float(v) for v in b], dtype=np.float64)
    if xa.size != xb.size:
        raise ValueError(f"arms are not paired: {xa.size} vs {xb.size}")
    sd = [int(s) for s in seeds] if seeds is not None else list(range(xa.size))
    keep = np.isfinite(xa) & np.isfinite(xb)
    dropped = [s for s, k in zip(sd, keep) if not k]
    if not bool(keep.any()):
        return {"status": "no_valid_pairs", "n": 0, "seeds_dropped": dropped, "higher_is_better": bool(higher_is_better)}
    out = paired_comparison(xa[keep], xb[keep], higher_is_better=higher_is_better)
    out["status"] = "ok"
    out["seeds_used"] = [s for s, k in zip(sd, keep) if k]
    out["seeds_dropped"] = dropped
    return out

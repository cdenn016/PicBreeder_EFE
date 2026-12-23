r"""Registered analysis of the selection-versus-growth factorial.

Implements the analysis of ``docs/prereg-selection-vs-growth-factorial_2026-12-15.md`` (with
Amendment 2) on the records written by ``run_selection_growth_factorial.py``. The seed is the unit
of analysis: each primary metric is averaged over a cell's audited genomes within a seed, and cells
are compared paired by seed with the exact two-sided sign-flip p and a paired-t interval.

Primary metrics (lower is more factored):

* ``novel_map_fraction_active``: novel maps over live hidden units;
* ``pca_active_hidden_sym_energy``: PCA symmetry energy over active hidden units.

Superiority (S1, S2): Holm over the four registered contrasts on each metric; a contrast supports
its hypothesis when the incremental-growth (S2) or EFE (S1) cell is lower with Holm $p \le 0.05$ on
both metrics. Equivalence (S3, S4): the 90% paired-t interval of the difference must lie within
$\pm 0.10$ in novel-map fraction and within $\pm 10\%$ of the reference cell's mean in symmetry
energy. Amendment 2 compares every growth cell with its own size-matched random DAGs (R-MATCHED).
A secondary per-genome regression of each metric on cell indicators and hidden-node count is
reported with ordinary least-squares coefficients; genomes within a seed are not independent, so
its standard errors are descriptive only.

Genomes whose float32 one-ulp render sensitivity exceeds the selector-table bar are excluded from
every metric, as in the selector table.

``--replace-cells`` reads a second summary that holds only some of the cells, such as the drift cell
with another crossover rule, and analyzes its cells in place of the same cells of ``--summary``. Both
runs must have been audited with the same settings and by the same rule for live units.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.stats import holm_adjust, paired_comparison, paired_t_interval  # noqa: E402

PRIMARY_METRICS: tuple[str, ...] = ("novel_map_fraction_active", "pca_active_hidden_sym_energy")
SECONDARY_METRICS: tuple[str, ...] = (
    "novel_map_fraction",
    "num_novel_maps",
    "raw_hidden_sym_energy",
    "raw_active_hidden_sym_energy",
    "col_sweep_sym_preservation",
    "dense_forget_held_out_mse",
)
GROWTH_CELLS: tuple[str, ...] = ("G-EFE", "G-FG", "G-DRIFT")
# Registered superiority family: (name, a, b, hypothesis, size_matched). a is predicted lower.
SUPERIORITY: tuple[tuple[str, str, str, str, bool], ...] = (
    ("S1: G-EFE < G-DRIFT", "G-EFE", "G-DRIFT", "S1", True),
    ("S2: G-EFE < F-EFE", "G-EFE", "F-EFE", "S2", True),
    ("S2: G-DRIFT < F-DRIFT", "G-DRIFT", "F-DRIFT", "S2", True),
    ("S2: G-FG < F-FG", "G-FG", "F-FG", "S2", False),
)
# Registered equivalence tests: (name, a, reference, size_matched).
EQUIVALENCE: tuple[tuple[str, str, str, bool], ...] = (
    ("S3: F-DRIFT ~ R-CONSTRUCT", "F-DRIFT", "R-CONSTRUCT", True),
    ("S4: G-FG ~ G-EFE", "G-FG", "G-EFE", False),
)
NMF_MARGIN = 0.10
# Same bar as selector_ufr.LAYERIZE_FP32_SENSITIVITY_MAX (RMSE at the 38 dB parity PSNR); kept local so the
# analysis does not import torch. tests/test_selection_growth_factorial.py checks the two agree.
LAYERIZE_FP32_SENSITIVITY_MAX = 10.0 ** (-38.0 / 20.0)
SYM_MARGIN_REL = 0.10
ALPHA = 0.05


def usable(audit: Mapping[str, Any]) -> bool:
    """Whether an audit passes the float32 conditioning bar of the selector table."""
    sens = audit.get("layerize_fp32_sensitivity")
    return sens is not None and math.isfinite(float(sens)) and float(sens) <= LAYERIZE_FP32_SENSITIVITY_MAX


def split_r_matched(cell_record: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Assign each R-MATCHED audit to the growth cell of the genome it was matched to.

    ``matched_to`` lists the source genomes in the order the random DAGs were drawn and audited.
    """
    matched = cell_record["matched_to"]
    audits = cell_record["audits"]
    if len(matched) != len(audits):
        raise ValueError(f"R-MATCHED has {len(audits)} audits for {len(matched)} matched genomes")
    out: dict[str, list[dict[str, Any]]] = {}
    for src, audit in zip(matched, audits):
        out.setdefault(f"R-MATCHED[{src['cell']}]", []).append(audit)
    return out


def per_seed_audits(records: Mapping[str, Any]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """``{seed: {cell: [audit, ...]}}`` with R-MATCHED split by source cell."""
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for seed, cells in records.items():
        row: dict[str, list[dict[str, Any]]] = {}
        for cell, rec in cells.items():
            if cell == "R-MATCHED":
                row.update(split_r_matched(rec))
            else:
                row[cell] = list(rec["audits"])
        out[str(seed)] = row
    return out


def cell_seed_mean(audits: Sequence[Mapping[str, Any]], metric: str) -> float:
    vals = [float(a["evolved"][metric]) for a in audits if usable(a) and metric in a["evolved"]]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def paired_arrays(table: Mapping[str, Mapping[str, float]], a: str, b: str) -> tuple[list[float], list[float], list[str]]:
    xa: list[float] = []
    xb: list[float] = []
    seeds: list[str] = []
    for seed, row in table.items():
        va, vb = row.get(a, float("nan")), row.get(b, float("nan"))
        if math.isfinite(va) and math.isfinite(vb):
            xa.append(va)
            xb.append(vb)
            seeds.append(seed)
    return xa, xb, seeds


def equivalence(xa: Sequence[float], xb: Sequence[float], margin: float) -> dict[str, Any]:
    r"""Two one-sided tests as an interval: equivalent iff the 90% paired-t interval of $a-b$ lies in $(-m, m)$."""
    d = np.asarray(xa, dtype=float) - np.asarray(xb, dtype=float)
    lo, hi = paired_t_interval(d, confidence=0.90)
    return {
        "n": int(d.size),
        "mean_diff": float(d.mean()),
        "ci90_low": float(lo),
        "ci90_high": float(hi),
        "margin": float(margin),
        "equivalent": bool(-margin < lo and hi < margin),
    }


def size_regression(per_genome: Sequence[tuple[str, float, float]], cells: Sequence[str], baseline: str) -> dict[str, Any]:
    r"""OLS of $y$ on cell indicators (``baseline`` omitted) and hidden-node count.

    $y = \beta_0 + \sum_{c \ne c_0} \beta_c 1[c] + \beta_N N + \varepsilon$. Standard errors assume
    independent genomes, which genomes of one seed are not; they are descriptive only.
    """
    rows = [(c, n, y) for c, n, y in per_genome if math.isfinite(y)]
    others = [c for c in cells if c != baseline and any(r[0] == c for r in rows)]
    X = np.array([[1.0] + [1.0 if c == o else 0.0 for o in others] + [float(n)] for c, n, _ in rows])
    y = np.array([r[2] for r in rows])
    # torch.linalg in float64: numpy's MKL linalg clashes with torch's OpenMP runtime on this machine.
    Xt = torch.from_numpy(X).to(torch.float64)
    yt = torch.from_numpy(y).to(torch.float64)
    beta = torch.linalg.pinv(Xt) @ yt
    resid = yt - Xt @ beta
    dof = max(1, X.shape[0] - X.shape[1])
    sigma2 = float(resid @ resid) / dof
    cov = (sigma2 * torch.linalg.pinv(Xt.T @ Xt)).numpy()
    beta = beta.numpy()
    names = ["intercept"] + [f"cell[{o}]" for o in others] + ["hidden_nodes"]
    return {
        "baseline_cell": baseline,
        "n_genomes": int(len(rows)),
        "coefficients": {nm: {"estimate": float(b), "se_descriptive": float(math.sqrt(max(0.0, cov[i, i])))} for i, (nm, b) in enumerate(zip(names, beta))},
    }


def analyze(summary: Mapping[str, Any], replacement: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The registered analysis of ``summary``, with the cells that ``replacement`` holds taken from it."""
    audits = per_seed_audits(summary["records"])
    other = per_seed_audits(replacement["records"]) if replacement is not None else {}
    if replacement is not None and set(other) != set(audits):
        raise ValueError(f"the two runs have different seeds: {sorted(audits)} and {sorted(other)}")
    for seed, row in other.items():
        audits[seed].update(row)
    cells = sorted({c for row in audits.values() for c in row})
    excluded = [
        {"seed": s, "cell": c, "genome_id": a.get("genome_id"), "layerize_fp32_sensitivity": a.get("layerize_fp32_sensitivity")}
        for s, row in audits.items() for c, al in row.items() for a in al if not usable(a)
    ]
    metrics = PRIMARY_METRICS + SECONDARY_METRICS
    tables = {m: {s: {c: cell_seed_mean(al, m) for c, al in row.items()} for s, row in audits.items()} for m in metrics}
    hidden = {s: {c: float(np.mean([a["num_hidden_nodes"] for a in al if usable(a)] or [float("nan")])) for c, al in row.items()} for s, row in audits.items()}

    cell_means = {
        m: {c: float(np.nanmean([tables[m][s].get(c, float("nan")) for s in tables[m]])) for c in cells} for m in metrics
    }
    cell_means["hidden_nodes"] = {c: float(np.nanmean([hidden[s].get(c, float("nan")) for s in hidden])) for c in cells}

    superiority: dict[str, Any] = {}
    for m in PRIMARY_METRICS:
        res = {}
        for name, a, b, _hyp, matched in SUPERIORITY:
            xa, xb, seeds = paired_arrays(tables[m], a, b)
            res[name] = {**paired_comparison(xa, xb, higher_is_better=False), "seeds_used": seeds, "size_matched": matched}
        holm = holm_adjust({k: v["p_two_sided"] for k, v in res.items()})
        for k in res:
            res[k]["p_holm"] = holm[k]
            res[k]["supports"] = bool(res[k]["mean_diff"] < 0 and holm[k] <= ALPHA)
        superiority[m] = res
    verdicts: dict[str, Any] = {}
    for name, _a, _b, hyp, matched in SUPERIORITY:
        verdicts[name] = {
            "hypothesis": hyp,
            "size_matched": matched,
            "supports_on_both_primary_metrics": all(superiority[m][name]["supports"] for m in PRIMARY_METRICS),
        }

    equiv: dict[str, Any] = {}
    for name, a, ref, matched in EQUIVALENCE:
        out = {"size_matched": matched}
        both = True
        for m in PRIMARY_METRICS:
            xa, xb, seeds = paired_arrays(tables[m], a, ref)
            margin = NMF_MARGIN if m == "novel_map_fraction_active" else SYM_MARGIN_REL * abs(float(np.mean(xb)))
            e = {**equivalence(xa, xb, margin), "seeds_used": seeds,
                 "two_sided": paired_comparison(xa, xb, higher_is_better=False)}
            out[m] = e
            both = both and e["equivalent"]
        out["equivalent_on_both_primary_metrics"] = both
        equiv[name] = out

    matched_null: dict[str, Any] = {}
    for m in PRIMARY_METRICS + ("novel_map_fraction", "raw_hidden_sym_energy"):
        res = {}
        for g in GROWTH_CELLS:
            xa, xb, seeds = paired_arrays(tables[m], g, f"R-MATCHED[{g}]")
            res[f"{g} vs R-MATCHED[{g}]"] = {**paired_comparison(xa, xb, higher_is_better=False), "seeds_used": seeds}
        holm = holm_adjust({k: v["p_two_sided"] for k, v in res.items()})
        for k in res:
            res[k]["p_holm"] = holm[k]
        matched_null[m] = res

    regression: dict[str, Any] = {}
    reg_cells = ["G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT"]
    for m in PRIMARY_METRICS:
        rows = [
            (c, float(a["num_hidden_nodes"]), float(a["evolved"][m]))
            for s, row in audits.items() for c, al in row.items() if c in reg_cells for a in al if usable(a)
        ]
        regression[m] = size_regression(rows, reg_cells, baseline="R-CONSTRUCT")

    secondary: dict[str, Any] = {}
    for m in SECONDARY_METRICS:
        secondary[m] = {}
        for name, a, b, _h, matched in SUPERIORITY:
            xa, xb, seeds = paired_arrays(tables[m], a, b)
            if len(xa) >= 2:
                secondary[m][name] = {**paired_comparison(xa, xb, higher_is_better=False), "size_matched": matched}

    return {
        "experiment": "selection_growth_factorial_analysis",
        "design": summary.get("design"),
        "primary_metrics": list(PRIMARY_METRICS),
        "excluded_fp32_ill_conditioned": excluded,
        "cell_means": cell_means,
        "superiority": superiority,
        "verdicts": verdicts,
        "equivalence": equiv,
        "r_matched": matched_null,
        "size_regression": regression,
        "secondary": secondary,
        "per_seed_cell_means": tables,
        "per_seed_hidden_nodes": hidden,
        **({"replaced_cells": sorted({c for row in other.values() for c in row})} if other else {}),
    }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--summary", type=str, default="outputs/paper1/selection_growth_factorial/summary.json")
    p.add_argument("--output", type=str, default="outputs/paper1/selection_growth_factorial/analysis.json")
    p.add_argument("--replace-cells", type=str, default=None, help="Summary whose cells replace the same cells of --summary; needs --output.")
    args = p.parse_args(argv)
    if args.replace_cells and args.output == p.get_default("output"):
        p.error("--replace-cells needs its own --output, since the default holds the analysis of the registered run")
    src = Path(args.summary) if Path(args.summary).is_absolute() else REPO_ROOT / args.summary
    dst = Path(args.output) if Path(args.output).is_absolute() else REPO_ROOT / args.output
    other = json.loads((REPO_ROOT / args.replace_cells).read_text(encoding="utf-8")) if args.replace_cells else None
    result = analyze(json.loads(src.read_text(encoding="utf-8")), other)
    dst.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"excluded (fp32): {len(result['excluded_fp32_ill_conditioned'])}")
    print("cell means (nmf_active / pca_sym / hidden):")
    for c in sorted(result["cell_means"]["hidden_nodes"]):
        print(f"  {c:24s} {result['cell_means']['novel_map_fraction_active'][c]:.3f} / "
              f"{result['cell_means']['pca_active_hidden_sym_energy'][c]:.3f} / {result['cell_means']['hidden_nodes'][c]:.1f}")
    for m, res in result["superiority"].items():
        for k, v in res.items():
            print(f"[{m}] {k}: diff={v['mean_diff']:+.4f} lower={v['a_wins']}/{v['n']} p={v['p_two_sided']:.4f} holm={v['p_holm']:.4f}")
    for k, v in result["verdicts"].items():
        print(f"verdict {k}: {v['supports_on_both_primary_metrics']} (size matched: {v['size_matched']})")
    for k, v in result["equivalence"].items():
        for m in PRIMARY_METRICS:
            e = v[m]
            print(f"[{m}] {k}: diff={e['mean_diff']:+.4f} ci90=[{e['ci90_low']:+.4f},{e['ci90_high']:+.4f}] margin={e['margin']:.4f} equiv={e['equivalent']}")
        print(f"verdict {k}: {v['equivalent_on_both_primary_metrics']}")
    for m, res in result["r_matched"].items():
        for k, v in res.items():
            print(f"[{m}] {k}: diff={v['mean_diff']:+.4f} lower={v['a_wins']}/{v['n']} p={v['p_two_sided']:.4f} holm={v['p_holm']:.4f}")
    for m, r in result["size_regression"].items():
        co = r["coefficients"]
        print(f"[{m}] regression: " + ", ".join(f"{k}={v['estimate']:+.4f}({v['se_descriptive']:.4f})" for k, v in co.items()))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()

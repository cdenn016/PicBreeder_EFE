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
runs must have been audited with the same settings and by the same rule for live units; otherwise the
script stops and names the difference.

Runs that store the errors of the masked fine-tuning at every step (Amendment 4) are also compared in
held-out error where the error inside the mask has fallen to 0.75, 0.5 and 0.25 of its start, because
after a fixed number of steps the networks have learned different shares of the edit. Networks that
never reach a share are counted per cell; ``matched_forgetting`` also ranks them last.

Three blocks are described and enter no verdict. ``forgetting`` gives held-out error and both encoder
drifts after the fixed number of steps, over all networks and without those whose fine-tuning is known not
to have lowered the error inside the mask, with the counts of the latter. Runs older than Amendment 4 did not store
the error before the fine-tuning, so that most of their networks cannot be told; ``repeat_factorial_forgetting.py
--dry-run`` rebuilds them and gives the counts and the comparisons with it. ``design_contrasts`` holds the
contrast of selection on the fixed topology and the interaction that the design asks for. ``sizes`` gives
the nodes and connections behind every contrast, because a contrast that the design calls size matched can
still compare networks of other sizes on a seed.

A run that holds only some of the cells can be analyzed alone. Every contrast with fewer than two seeds that hold
both of its cells is then left out, is named in ``contrasts_not_computed``, and its verdict is ``null``. Holm's
correction still counts the whole registered family, with p = 1 for the contrasts that are left out.

The result is written to ``analysis.json`` beside ``--summary`` unless ``--output`` names another file, and it
holds the path, the hash and the settings of every summary that was read.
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

from efe_picbreeder.diagnostics.selector_ufr import (  # noqa: E402
    MATCHED_EDIT_SHARES,
    UFR_METRIC_HIGHER_IS_BETTER,
    edit_learned,
    matched_forgetting_readings,
)
from efe_picbreeder.provenance import build_provenance, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_comparison, paired_t_interval  # noqa: E402

PRIMARY_METRICS: tuple[str, ...] = ("novel_map_fraction_active", "pca_active_hidden_sym_energy")
SECONDARY_METRICS: tuple[str, ...] = (
    "novel_map_fraction",
    "num_novel_maps",
    "raw_hidden_sym_energy",
    "raw_active_hidden_sym_energy",
    "col_sweep_sym_preservation",
    "dense_forget_held_out_mse",
    "dense_forget_dinov2_drift",
)
# Secondary metrics that only runs with the errors of every fine-tuning step have (Amendment 4).
MATCHED_METRICS: tuple[str, ...] = ("dense_forget_in_mask_adaptation_ratio", "dense_forget_held_out_dinov2_drift") + tuple(
    f"dense_forget_held_out_mse_at_{s:g}" for s in MATCHED_EDIT_SHARES
)
# What the probe gives after the fixed number of steps; a run holds the metrics that existed when it was made.
FORGETTING_METRICS: tuple[str, ...] = (
    "dense_forget_held_out_mse", "dense_forget_dinov2_drift", "dense_forget_held_out_dinov2_drift", "dense_forget_in_mask_adaptation_ratio",
)
# Settings that two runs must share before cells of one can stand in for cells of the other, and the values of those
# that the first run did not name.
SHARED_SETTINGS: tuple[str, ...] = (
    "color_mode", "generations", "pop_size", "num_parents", "render_size", "genomes_per_cell", "n_hidden", "n_conns",
    "num_sweeps", "forget_steps", "forget_lr", "selection",
)
UNNAMED_SETTINGS: dict[str, str] = {"color_mode": "rgb", "selection": "primary"}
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


def compare_family(table: Mapping[str, Mapping[str, float]], family: Sequence[tuple[str, str, str]]) -> dict[str, dict[str, Any]]:
    """Paired comparison and Holm's p for every contrast ``(name, a, b)`` with at least two seeds.

    The correction counts the whole family; a contrast that is left out enters it with p = 1.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, a, b in family:
        xa, xb, seeds = paired_arrays(table, a, b)
        if len(xa) >= 2:
            out[name] = {**paired_comparison(xa, xb, higher_is_better=False), "seeds_used": seeds}
    holm = holm_adjust({name: out[name]["p_two_sided"] if name in out else 1.0 for name, _a, _b in family})
    for name, v in out.items():
        v["p_holm"] = holm[name]
    return out


def growth_against_own_graphs() -> tuple[tuple[str, str, str], ...]:
    """``(name, a, b)`` of every growth cell against the random graphs of its own sizes."""
    return tuple((f"{g} vs R-MATCHED[{g}]", g, f"R-MATCHED[{g}]") for g in GROWTH_CELLS)


def matched_forgetting(
    audits: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    contrasts: Sequence[tuple[str, str, str]],
    stem: str = "dense_forget_held_out_mse",
    shares: Sequence[float] = MATCHED_EDIT_SHARES,
) -> dict[str, Any]:
    """A forgetting metric at equal learning, in two versions of every contrast ``(name, a, b)``.

    ``stem`` names the metric, whose value at a share is ``<stem>_at_<share>``, NaN for a network that never reaches it.
    ``contrasts_where_reached`` compares the seed means over the networks that reach the share (``None`` below two seeds).
    ``contrasts_missing_ranked_last`` compares, per seed, the medians of two cells with a network that never reaches the
    share counted as worse than every other. ``wins`` and ``losses`` are seeds on which the first cell is lower or
    higher; seeds with equal medians, both cells out of reach included, are ties and leave the exact two-sided sign test.
    """
    out: dict[str, Any] = {}
    for share in shares:
        m = f"{stem}_at_{share:g}"
        reached: dict[str, dict[str, int]] = {}
        medians: dict[str, dict[str, float]] = {}
        for seed, row in audits.items():
            for cell, al in row.items():
                vals = [float(a["evolved"].get(m, math.nan)) for a in al if usable(a)]
                n = reached.setdefault(cell, {"networks": 0, "reached": 0})
                n["networks"] += len(vals)
                n["reached"] += sum(math.isfinite(v) for v in vals)
                if vals:
                    medians.setdefault(cell, {})[seed] = float(np.median([v if math.isfinite(v) else math.inf for v in vals]))
        means = {s: {c: cell_seed_mean(al, m) for c, al in row.items()} for s, row in audits.items()}
        ranked, paired = {}, {}
        for name, a, b in contrasts:
            xa, xb, used = paired_arrays(means, a, b)
            paired[name] = {**paired_comparison(xa, xb, higher_is_better=False), "seeds_used": used} if len(xa) >= 2 else None
            seeds = sorted(set(medians.get(a, {})) & set(medians.get(b, {})))
            wins = sum(medians[a][s] < medians[b][s] for s in seeds)
            losses = sum(medians[a][s] > medians[b][s] for s in seeds)
            k, n = min(wins, losses), wins + losses
            p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n) if n else math.nan
            ranked[name] = {"wins": wins, "losses": losses, "ties": len(seeds) - n, "p_sign_two_sided": p}
        out[f"{share:g}"] = {"reached_per_cell": reached, "contrasts_where_reached": paired, "contrasts_missing_ranked_last": ranked}
    return out


def forgetting(audits: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]], contrasts: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    """Forgetting after the fixed number of steps, over all networks and without those that did not learn the edit.

    ``contrasts`` holds ``(name, a, b)``. ``unknown`` counts networks of older runs, whose starting error was not stored
    and whose final error lies below the largest possible one; they stay in both versions.
    """
    learned: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    counts: dict[str, dict[str, int]] = {}
    for seed, row in audits.items():
        learned[seed] = {}
        for cell, al in row.items():
            flags = [(a, edit_learned(a["evolved"], "dense")) for a in al if usable(a)]
            n = counts.setdefault(cell, {"networks": 0, "not_learned": 0, "unknown": 0})
            n["networks"] += len(flags)
            n["not_learned"] += sum(f is False for _, f in flags)
            n["unknown"] += sum(f is None for _, f in flags)
            learned[seed][cell] = [a for a, f in flags if f is not False]
    out: dict[str, Any] = {"networks_per_cell": counts}
    for label, group in (("all_networks", audits), ("without_networks_that_did_not_learn", learned)):
        out[label] = {}
        for m in FORGETTING_METRICS:
            table = {s: {c: cell_seed_mean(al, m) for c, al in row.items()} for s, row in group.items()}
            cells = {c: [row[c] for row in table.values() if math.isfinite(row.get(c, math.nan))] for c in counts}
            if not any(cells.values()):
                continue
            block: dict[str, Any] = {"cell_means": {c: float(np.mean(v)) for c, v in cells.items() if v}, "contrasts": {}}
            for name, a, b in contrasts:
                xa, xb, seeds = paired_arrays(table, a, b)
                if len(xa) >= 2:
                    block["contrasts"][name] = {**paired_comparison(xa, xb, higher_is_better=False), "seeds_used": seeds}
            out[label][m] = block
    return out


def refuse_other_settings(summary: Mapping[str, Any], replacement: Mapping[str, Any]) -> None:
    """Stop when the two runs were made with different settings, apart from their cells and the drift crossover.

    Audits with ``num_novel_live_maps`` count novel maps and live units by one rule; earlier ones do not.
    """
    if summary.get("protocol") and replacement.get("protocol"):
        a, b = ({**UNNAMED_SETTINGS, **r["protocol"]} for r in (summary, replacement))
        differ = {k: (a[k], b[k]) for k in SHARED_SETTINGS if k in a and k in b and a[k] != b[k]}
        if differ:
            raise ValueError(f"the cells of the two runs cannot be compared; settings that differ: {differ}")
    rules = [{"num_novel_live_maps" in x["evolved"] for cells in r["records"].values() for rec in cells.values() for x in rec["audits"]}
             for r in (summary, replacement)]
    if rules[0] != rules[1]:
        raise ValueError("the cells of the two runs cannot be compared: only one of them counts live units by the present rule")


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
    if replacement is not None:
        refuse_other_settings(summary, replacement)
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
    readings = [(a, matched_forgetting_readings(a["evolved"])) for row in audits.values() for al in row.values() for a in al]
    has_paths = bool(readings) and all(r for _, r in readings)
    if any(r for _, r in readings) and not has_paths:
        raise ValueError("only some audits hold the errors of every fine-tuning step, so forgetting cannot be matched across cells")
    for a, r in readings:
        a["evolved"].update(r)
    secondary_metrics = SECONDARY_METRICS + (MATCHED_METRICS if has_paths else ())
    metrics = PRIMARY_METRICS + secondary_metrics
    tables = {m: {s: {c: cell_seed_mean(al, m) for c, al in row.items()} for s, row in audits.items()} for m in metrics}
    hidden, conns = (
        {s: {c: float(np.mean([a[k] for a in al if usable(a)] or [float("nan")])) for c, al in row.items()} for s, row in audits.items()}
        for k in ("num_hidden_nodes", "num_enabled_conns")
    )

    cell_means = {
        m: {c: float(np.nanmean([tables[m][s].get(c, float("nan")) for s in tables[m]])) for c in cells} for m in metrics
    }
    cell_means["hidden_nodes"] = {c: float(np.nanmean([hidden[s].get(c, float("nan")) for s in hidden])) for c in cells}
    sizes: dict[str, Any] = {}
    for name, a, b, *_ in SUPERIORITY + EQUIVALENCE:
        xa, xb, _seeds = paired_arrays(hidden, a, b)
        ca, cb, _seeds = paired_arrays(conns, a, b)
        sizes[name] = {"mean_hidden_nodes": [float(np.mean(xa)), float(np.mean(xb))], "mean_connections": [float(np.mean(ca)), float(np.mean(cb))],
                       "largest_difference_in_hidden_nodes_on_a_seed": max(abs(u - v) for u, v in zip(xa, xb))} if xa else None

    superiority: dict[str, Any] = {}
    for m in PRIMARY_METRICS:
        res = compare_family(tables[m], [(name, a, b) for name, a, b, *_ in SUPERIORITY])
        for name, _a, _b, _hyp, matched in SUPERIORITY:
            if name in res:
                res[name] |= {"size_matched": matched, "supports": bool(res[name]["mean_diff"] < 0 and res[name]["p_holm"] <= ALPHA)}
        superiority[m] = res
    verdicts: dict[str, Any] = {}
    for name, _a, _b, hyp, matched in SUPERIORITY:
        verdicts[name] = {
            "hypothesis": hyp,
            "size_matched": matched,
            "supports_on_both_primary_metrics": all(superiority[m][name]["supports"] for m in PRIMARY_METRICS)
            if all(name in superiority[m] for m in PRIMARY_METRICS) else None,
        }

    equiv: dict[str, Any] = {}
    for name, a, ref, matched in EQUIVALENCE:
        out = {"size_matched": matched}
        both = True
        for m in PRIMARY_METRICS:
            xa, xb, seeds = paired_arrays(tables[m], a, ref)
            if len(xa) < 2:
                both = None
                continue
            margin = NMF_MARGIN if m == "novel_map_fraction_active" else SYM_MARGIN_REL * abs(float(np.mean(xb)))
            e = {**equivalence(xa, xb, margin), "seeds_used": seeds,
                 "two_sided": paired_comparison(xa, xb, higher_is_better=False)}
            out[m] = e
            both = both and e["equivalent"]  # stays None once a metric was left out
        out["equivalent_on_both_primary_metrics"] = both
        equiv[name] = out

    matched_null: dict[str, Any] = {}
    for m in PRIMARY_METRICS + ("novel_map_fraction", "raw_hidden_sym_energy"):
        matched_null[m] = compare_family(tables[m], growth_against_own_graphs())

    regression: dict[str, Any] = {}
    reg_cells = ["G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT"]
    for m in PRIMARY_METRICS:
        rows = [
            (c, float(a["num_hidden_nodes"]), float(a["evolved"][m]))
            for s, row in audits.items() for c, al in row.items() if c in reg_cells for a in al if usable(a)
        ]
        if any(c == "R-CONSTRUCT" for c, _n, _y in rows):
            regression[m] = size_regression(rows, reg_cells, baseline="R-CONSTRUCT")

    secondary: dict[str, Any] = {}
    for m in secondary_metrics:
        secondary[m] = {}
        for name, a, b, _h, matched in SUPERIORITY:
            xa, xb, seeds = paired_arrays(tables[m], a, b)
            if len(xa) >= 2:
                higher = UFR_METRIC_HIGHER_IS_BETTER.get(m, False)
                secondary[m][name] = {**paired_comparison(xa, xb, higher_is_better=higher), "size_matched": matched}

    # Asked for by the design beside the registered family: selection on the fixed topology, and the interaction.
    design: dict[str, Any] = {}
    for m in PRIMARY_METRICS:
        four = {s: [row.get(c, math.nan) for c in ("G-EFE", "G-DRIFT", "F-EFE", "F-DRIFT")] for s, row in tables[m].items()}
        full = [v for v in four.values() if all(map(math.isfinite, v))]
        if len(full) >= 2:
            design[m] = {
                "F-EFE - F-DRIFT": paired_comparison([v[2] for v in full], [v[3] for v in full], higher_is_better=False),
                "interaction (G-EFE - G-DRIFT) - (F-EFE - F-DRIFT)": paired_comparison([v[0] - v[1] for v in full], [v[2] - v[3] for v in full],
                                                                                       higher_is_better=False),
            }

    not_computed = sorted(
        {name for name, *_ in SUPERIORITY if any(name not in superiority[m] for m in PRIMARY_METRICS)}
        | {name for name, *_ in EQUIVALENCE if any(m not in equiv[name] for m in PRIMARY_METRICS)}
        | {name for name, *_ in growth_against_own_graphs() if any(name not in res for res in matched_null.values())}
    )
    described = tuple((name, a, b) for name, a, b, *_ in SUPERIORITY) + growth_against_own_graphs()
    return {
        "experiment": "selection_growth_factorial_analysis",
        "design": summary.get("design"),
        "primary_metrics": list(PRIMARY_METRICS),
        "excluded_fp32_ill_conditioned": excluded,
        "contrasts_not_computed": not_computed,
        "cell_means": cell_means,
        "superiority": superiority,
        "verdicts": verdicts,
        "equivalence": equiv,
        "r_matched": matched_null,
        "size_regression": regression,
        "secondary": secondary,
        "design_contrasts": design,
        "sizes": sizes,
        "forgetting": forgetting(audits, described),
        **({"matched_forgetting": matched_forgetting(audits, described)} if has_paths else {}),
        "per_seed_cell_means": tables,
        "per_seed_hidden_nodes": hidden,
        **({"replaced_cells": sorted({c for row in other.values() for c in row})} if other else {}),
    }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--summary", type=str, default="outputs/paper1/selection_growth_factorial/summary.json")
    p.add_argument("--output", type=str, default=None, help="Default: analysis.json beside --summary.")
    p.add_argument("--replace-cells", type=str, default=None, help="Summary whose cells replace the same cells of --summary; needs --output.")
    args = p.parse_args(argv)
    if args.replace_cells and args.output is None:
        p.error("--replace-cells needs its own --output, since the default holds the analysis of --summary alone")
    src = REPO_ROOT / args.summary
    dst = REPO_ROOT / args.output if args.output else src.with_name("analysis.json")
    read = {"summary": src, **({"replace_cells": REPO_ROOT / args.replace_cells} if args.replace_cells else {})}
    runs = {k: json.loads(path.read_text(encoding="utf-8")) for k, path in read.items()}
    sources = {k: {"path": path.as_posix(), "sha256": file_sha256(path), "protocol": runs[k].get("protocol")} for k, path in read.items()}
    result = {**analyze(runs["summary"], runs.get("replace_cells")), "sources": sources}
    dst.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_provenance(dst, build_provenance({"sources": sources}, repo_root=REPO_ROOT))

    for k, s in sources.items():
        kept = {x: s["protocol"].get(x) for x in ("color_mode", "forget_lr", "drift_crossover", "cells")} if s["protocol"] else "not stated"
        print(f"{k}: {s['path']}, settings {kept}")
    print(f"excluded (fp32): {len(result['excluded_fp32_ill_conditioned'])}")
    if result["contrasts_not_computed"]:
        print("not computed, because fewer than two seeds hold both cells: " + "; ".join(result["contrasts_not_computed"])
              + ". To analyze the cells of this run with those of a complete one, name it by --replace-cells.")
    print("cell means (nmf_active / pca_sym / hidden):")
    for c in sorted(result["cell_means"]["hidden_nodes"]):
        print(f"  {c:24s} {result['cell_means']['novel_map_fraction_active'][c]:.3f} / "
              f"{result['cell_means']['pca_active_hidden_sym_energy'][c]:.3f} / {result['cell_means']['hidden_nodes'][c]:.1f}")
    for m, res in result["superiority"].items():
        for k, v in res.items():
            print(f"[{m}] {k}: diff={v['mean_diff']:+.4f} lower={v['a_wins']}/{v['n']} p={v['p_two_sided']:.4f} holm={v['p_holm']:.4f}")
    for k, v in result["verdicts"].items():
        if v["supports_on_both_primary_metrics"] is None:
            continue
        size = result["sizes"][k]
        text = ("" if size is None else f"; hidden nodes {size['mean_hidden_nodes'][0]:.1f} and {size['mean_hidden_nodes'][1]:.1f}, at most "
                f"{size['largest_difference_in_hidden_nodes_on_a_seed']:.1f} apart on a seed; connections {size['mean_connections'][0]:.1f} and "
                f"{size['mean_connections'][1]:.1f}")
        print(f"verdict {k}: {v['supports_on_both_primary_metrics']} (size matched by design: {v['size_matched']}{text})")
    for k, v in result["equivalence"].items():
        for m in PRIMARY_METRICS:
            if m not in v:
                continue
            e = v[m]
            print(f"[{m}] {k}: diff={e['mean_diff']:+.4f} ci90=[{e['ci90_low']:+.4f},{e['ci90_high']:+.4f}] margin={e['margin']:.4f} equiv={e['equivalent']}")
        if v["equivalent_on_both_primary_metrics"] is not None:
            print(f"verdict {k}: {v['equivalent_on_both_primary_metrics']}")
    for m, res in result["design_contrasts"].items():
        for k, v in res.items():
            print(f"[{m}] described only, {k}: diff={v['mean_diff']:+.4f} lower={v['a_wins']}/{v['n']} p={v['p_two_sided']:.4f}")
    lost = result["forgetting"]["networks_per_cell"]
    print("networks whose fine-tuning did not lower the error inside the mask: " + ", ".join(
        f"{c} {n['not_learned']}/{n['networks']}" + (f" ({n['unknown']} cannot be told)" if n["unknown"] else "") for c, n in sorted(lost.items())))
    if any(n["unknown"] for n in lost.values()):
        print("  the comparisons without them below still hold failed networks among those that cannot be told; "
              "scripts/repeat_factorial_forgetting.py --dry-run rebuilds the networks and tells them")
    for label in ("all_networks", "without_networks_that_did_not_learn"):
        for m, block in result["forgetting"][label].items():
            for k, v in block["contrasts"].items():
                print(f"[{m}, {label.replace('_', ' ')}] {k}: {v['mean_a']:.4f} against {v['mean_b']:.4f}, lower={v['a_wins']}/{v['n']} p={v['p_two_sided']:.4f}")
    for share, block in result.get("matched_forgetting", {}).items():
        counts = ", ".join(f"{c} {v['reached']}/{v['networks']}" for c, v in sorted(block["reached_per_cell"].items()))
        print(f"networks whose in-mask error fell to {share} of its start: {counts}")
        for name, r in block["contrasts_missing_ranked_last"].items():
            pair = block["contrasts_where_reached"][name]
            means = (f"diff={pair['mean_diff']:+.5f} lower={pair['a_wins']}/{pair['n']} p={pair['p_two_sided']:.4f}" if pair
                     else "fewer than two seeds with networks of both cells there")
            print(f"  held-out error there, {name}: {means}; missing ranked last: lower {r['wins']}, higher {r['losses']}, "
                  f"equal {r['ties']}, sign-test p={r['p_sign_two_sided']:.4f}")
    for m, res in result["r_matched"].items():
        for k, v in res.items():
            print(f"[{m}] {k}: diff={v['mean_diff']:+.4f} lower={v['a_wins']}/{v['n']} p={v['p_two_sided']:.4f} holm={v['p_holm']:.4f}")
    for m, r in result["size_regression"].items():
        co = r["coefficients"]
        print(f"[{m}] regression: " + ", ".join(f"{k}={v['estimate']:+.4f}({v['se_descriptive']:.4f})" for k, v in co.items()))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()

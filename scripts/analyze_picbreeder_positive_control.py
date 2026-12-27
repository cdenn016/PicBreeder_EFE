r"""Analysis of the Picbreeder positive control (``scripts/run_picbreeder_positive_control.py``).

For each Picbreeder genome $g$, null cell $c \in \{\texttt{r1}, \texttt{r2}\}$ and proxy $m$, the
genome's value $v$ is placed in the distribution of the $M$ matched random graphs $r_1, \dots, r_M$
(the first $M$ draws with a float32-determined render):

``percentile``   $\big(\#\{r_k < v\} + \tfrac12 \#\{r_k = v\}\big) / M$;
``z``            $(v - \bar r)/s_r$;
``p_two_sided``  $\min\!\big(1,\ 2\min\{(1 + \#\{r_k \le v\}),\ (1 + \#\{r_k \ge v\})\}/(M + 1)\big)$, the
                 Monte Carlo p-value of the null that $v$ is one more draw from the cell;
``p_signature``  the one-sided version in the direction the manuscript reads as the signature (fewer
                 novel maps, lower symmetry energy, straighter sweeps, less jitter).

The three genomes have independent null samples, so their p-values are combined by Fisher's method,
$X = -2\sum_{g} \log p_g \sim \chi^2_{6}$ under the joint null, with
$P(\chi^2_{2k} > x) = e^{-x/2}\sum_{j=0}^{k-1} (x/2)^j / j!$.

The primary family was fixed before any unit of the run was read: the five proxies named in
hypothesis 2 of ``docs/peer-review_2026-12-20.md`` (novel-map fraction over structural and over live
units, PCA-basis live symmetry energy, column-sweep straightness and mid-sweep jitter), each tested
two-sided against each null cell, with a Holm correction over the five within a cell. Every other
metric is descriptive. The twin block, present once the ``twins`` stage has run, lists each genome
against its three dense twins with their fit and the parity verdict.

A sweep that moves nothing enters the two primary sweep metrics with a straightness and jitter of about zero, and networks
differ in how many of their sweeps do so. The means over the sweeps that move the picture stand beside them as descriptive
metrics, with their number. ``forgetting_where_learned`` repeats the forgetting percentiles over the random graphs whose
fine-tuning lowered the error inside the mask, and counts the others.

One block was added after the level results were seen and is descriptive only. Hidden symmetry energy
is expected to be low in any network that draws a left-right symmetric picture, so each genome's
output symmetry energy, $E_{\text{sym}} = \sum_c \mathrm{MSE}(x_c, \tilde x_c) / \sum_c \mathrm{Var}(x_c)$
with $\tilde x$ the mirror image, is computed from the stored genomes, together with its rank
correlation with the hidden symmetry energy across the random graphs of a cell.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import torch  # imported here, next to numpy, so that one OpenMP runtime is initialized

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics.selector_ufr import MATCHED_EDIT_SHARES, audit_edit_learned, edit_learned, matched_forgetting_readings
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import holm_adjust, sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
GENOMES: tuple[str, ...] = ("skull", "butterfly", "apple")
CELLS: tuple[str, ...] = ("r1", "r2")
# (metric, True when a lower value is the signature direction)
PRIMARY: tuple[tuple[str, bool], ...] = (
    ("novel_map_fraction", True),
    ("novel_map_fraction_active", True),
    ("pca_active_hidden_sym_energy", True),
    ("col_sweep_straightness", False),
    ("col_sweep_mid_jitter", True),
)
SECONDARY: tuple[tuple[str, bool], ...] = (
    ("num_novel_maps", True),
    ("raw_active_hidden_sym_energy", True),
    ("raw_hidden_sym_energy", True),
    ("col_sweep_min_id_retention", False),
    ("col_sweep_sym_preservation", False),
    # Over the sweeps that move the picture; older units lack them. Their number has no better direction.
    ("col_sweep_active_straightness", False),
    ("col_sweep_active_mid_jitter", True),
    ("col_sweep_num_active", False),
    ("dense_forget_held_out_mse", True),
    ("dense_forget_dinov2_drift", True),
    # Stored since the errors of every fine-tuning step are kept; older units lack them. Networks learn different shares
    # of the edit in a fixed number of steps, so held-out error is also read where equal shares are learned.
    ("dense_forget_in_mask_adaptation_ratio", True),
    ("dense_forget_held_out_dinov2_drift", True),
    *((f"dense_forget_held_out_mse_at_{s:g}", True) for s in MATCHED_EDIT_SHARES),
)
TWIN_METRICS: tuple[str, ...] = (
    "num_novel_maps", "novel_map_fraction", "novel_map_fraction_active", "pca_active_hidden_sym_energy",
    "raw_active_hidden_sym_energy", "col_sweep_straightness", "col_sweep_mid_jitter", "col_sweep_min_id_retention",
    "col_sweep_active_straightness", "col_sweep_active_mid_jitter", "col_sweep_num_active",
    "dense_forget_held_out_mse", "dense_forget_dinov2_drift", "dense_forget_in_mask_adaptation_ratio",
    "dense_forget_held_out_dinov2_drift", *(f"dense_forget_held_out_mse_at_{s:g}" for s in MATCHED_EDIT_SHARES),
)


def empirical_p(value: float, draws: Sequence[float], lower_is_signature: bool) -> dict[str, float]:
    """Percentile, z-score and Monte Carlo p-values of ``value`` against ``draws``."""
    r = np.asarray(draws, dtype=np.float64)
    m = int(r.size)
    le, ge = int((r <= value).sum()), int((r >= value).sum())
    sd = sample_sd(r) if m > 1 else math.nan
    return {
        "value": float(value),
        "null_mean": float(r.mean()),
        "null_sd": float(sd),
        "null_min": float(r.min()),
        "null_median": float(np.median(r)),
        "null_max": float(r.max()),
        "num_draws": float(m),
        "percentile": float((int((r < value).sum()) + 0.5 * int((r == value).sum())) / m),
        "z": float((value - r.mean()) / sd) if sd and sd > 0.0 else math.nan,
        "p_two_sided": float(min(1.0, 2.0 * min(1 + le, 1 + ge) / (m + 1))),
        "p_signature": float((1 + (le if lower_is_signature else ge)) / (m + 1)),
    }


def forgetting_where_learned(own: dict[str, Any], graphs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Percentiles of the forgetting metrics of one network among the graphs that learned the edit.

    ``own`` and ``graphs`` are records of evolved networks. ``unknown`` counts graphs of older runs, whose starting error
    was not stored and whose final error is not above the largest possible one; they stay in.
    """
    flags = [edit_learned(g, "dense") for g in graphs]
    kept = [g for g, f in zip(graphs, flags) if f is not False]
    out: dict[str, Any] = {"network_learned": edit_learned(own, "dense"), "graphs": len(graphs), "not_learned": flags.count(False),
                           "unknown": flags.count(None), "metrics": {}}
    for m in ("dense_forget_held_out_mse", "dense_forget_dinov2_drift", "dense_forget_held_out_dinov2_drift"):
        draws = [float(g[m]) for g in kept if m in g]
        if m in own and len(draws) >= 2:
            out["metrics"][m] = empirical_p(float(own[m]), draws, True)
    return out


def fisher_combined(p_values: Sequence[float]) -> float:
    r"""Fisher's combined p-value, $P(\chi^2_{2k} > -2\sum_i \log p_i)$ for $k$ independent tests."""
    k = len(p_values)
    half = -sum(math.log(max(float(p), 1e-300)) for p in p_values)  # x / 2
    return float(min(1.0, math.exp(-half) * sum(half**j / math.factorial(j) for j in range(k))))


def spearman_rho(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""

    def _ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(x.size, dtype=np.float64)
        ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
        for value in np.unique(x):
            tie = x == value
            ranks[tie] = ranks[tie].mean()
        return ranks

    ra, rb = _ranks(np.asarray(a, dtype=np.float64)), _ranks(np.asarray(b, dtype=np.float64))
    da, db = ra - ra.mean(), rb - rb.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    # Elementwise sums only: a BLAS call here would start a second OpenMP runtime beside torch's.
    return float((da * db).sum() / denom) if denom > 0.0 else math.nan


def output_symmetry_energy(genome_dict: dict[str, Any], renderer: Any) -> float:
    r"""$\sum_c \mathrm{MSE}(x_c, \tilde x_c) / (\sum_c \mathrm{Var}(x_c) + 10^{-6})$ of the rendered image."""
    rgb = renderer.render_batch([Genome.from_dict(genome_dict)])[0].double()  # (3, H, W)
    mse = (rgb - torch.flip(rgb, dims=[-1])).pow(2).flatten(1).mean(dim=1)  # (3,)
    var = rgb.flatten(1).var(dim=1, unbiased=False)  # (3,)
    return float(mse.sum().item() / (float(var.sum().item()) + 1e-6))


def _load_units(out_dir: Path, name: str) -> dict[str, Any]:
    folder = out_dir / "units" / name
    units: dict[str, Any] = {"r1": [], "r2": [], "rejected": {"r1": 0, "r2": 0}}
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith(".provenance.json"):
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        for run in (rec["audit"].get("evolved") or {}, *rec["audit"].get("twins", [])):
            run.update(matched_forgetting_readings(run))
        if path.stem == "picbreeder_levels":
            units["picbreeder"] = rec["audit"]
            units["picbreeder_genome"] = rec["genome"]
        elif path.stem == "picbreeder_twins":
            units["twins"] = rec["audit"]
        else:
            cell = str(rec["cell"])
            audit = rec["audit"]
            if "failed" in audit or not bool(audit.get("layerize_fp32_determined", False)):
                units["rejected"][cell] += 1
            else:
                audit["_genome"] = rec["genome"]
                units[cell].append(audit)
    return units


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/picbreeder_positive_control")
    parser.add_argument("--num-random", type=int, default=60)
    parser.add_argument("--genomes", type=str, nargs="+", default=list(GENOMES))
    args = parser.parse_args()
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else REPO_ROOT / args.output_dir
    m_target = int(args.num_random)

    units = {name: _load_units(out_dir, name) for name in args.genomes}
    genomes = [n for n in args.genomes if "picbreeder" in units[n]]
    sizes = {
        n: {"num_hidden": int(units[n]["picbreeder"]["num_hidden_nodes"]),
            "num_conns": int(units[n]["picbreeder"]["num_enabled_conns"]),
            "layer_widths": units[n]["picbreeder"]["layer_widths"],
            "draws_used": {c: min(m_target, len(units[n][c])) for c in CELLS},
            "draws_rejected": dict(units[n]["rejected"])}
        for n in genomes
    }

    levels: dict[str, Any] = {}
    for metric, lower in PRIMARY + SECONDARY:
        levels[metric] = {"lower_is_signature": lower, "primary": metric in dict(PRIMARY), "cells": {}}
        for cell in CELLS:
            per_genome = {}
            for n in genomes:
                draws = [float(a["evolved"][metric]) for a in units[n][cell][:m_target] if metric in a["evolved"]]
                measured = len(draws)
                draws = [d for d in draws if math.isfinite(d)]
                value = float(units[n]["picbreeder"]["evolved"].get(metric, math.nan))
                if len(draws) >= 2 and math.isfinite(value):
                    per_genome[n] = empirical_p(value, draws, lower)
                    lost = measured - len(draws)
                    per_genome[n]["num_draws_without_value"] = lost
                    if metric.startswith("dense_forget_held_out_mse_at_"):  # a graph that never learns the share ranks behind all others
                        per_genome[n]["percentile_missing_ranked_last"] = per_genome[n]["percentile"] * len(draws) / measured
            block: dict[str, Any] = {"per_genome": per_genome}
            if len(per_genome) == len(genomes) and genomes:
                block["fisher_p_two_sided"] = fisher_combined([per_genome[n]["p_two_sided"] for n in genomes])
                block["fisher_p_signature"] = fisher_combined([per_genome[n]["p_signature"] for n in genomes])
                block["genomes_on_signature_side_of_null_median"] = int(sum(
                    (per_genome[n]["value"] < per_genome[n]["null_median"]) if lower
                    else (per_genome[n]["value"] > per_genome[n]["null_median"]) for n in genomes
                ))
            levels[metric]["cells"][cell] = block
    levels = {m: block for m, block in levels.items() if any(c["per_genome"] for c in block["cells"].values())}
    for cell in CELLS:
        raw = {m: levels[m]["cells"][cell]["fisher_p_two_sided"] for m, _ in PRIMARY if "fisher_p_two_sided" in levels[m]["cells"][cell]}
        if raw:
            for m, p in holm_adjust(raw).items():
                levels[m]["cells"][cell]["holm_p_two_sided"] = float(p)

    learned = {n: {c: forgetting_where_learned(units[n]["picbreeder"]["evolved"], [a["evolved"] for a in units[n][c][:m_target]]) for c in CELLS}
               for n in genomes}

    twins: dict[str, Any] = {}
    for n in genomes:
        audit = units[n].get("twins")
        if audit is None:
            continue
        dense = (audit.get("parity") or {}).get("dense") or {}
        twins[n] = {
            "dense_parity": dense.get("genome_ok"),
            "twin_psnr": [float(t["dense_twin_psnr"]) for t in audit["twins"]],
            "twin_r2": [float(t["dense_twin_r2"]) for t in audit["twins"]],
            "wall_s": float(audit.get("wall_s", math.nan)),
            "edit_learned": audit_edit_learned(audit)["dense"],
            "metrics": {
                m: {"picbreeder": float(audit["evolved"][m]), "twins": [float(t[m]) for t in audit["twins"]],
                    "twin_mean": float(np.mean([float(t[m]) for t in audit["twins"]])) if audit["twins"] else math.nan}
                for m in TWIN_METRICS if m in audit["evolved"]
            },
        }

    # Descriptive, added after the level results were seen: output symmetry against hidden symmetry.
    torch.set_num_threads(2)
    cppn_cfg = load_config(REPO_ROOT / "configs/picbreeder_exact_rff.yaml").cppn
    cppn_cfg.render_size = 112
    sym_renderer = CPPNRenderer(cppn_cfg, device="cpu")
    hidden_metric = "pca_active_hidden_sym_energy"
    output_symmetry: dict[str, Any] = {}
    for n in genomes:
        p_out = output_symmetry_energy(units[n]["picbreeder_genome"], sym_renderer)
        p_hidden = float(units[n]["picbreeder"]["evolved"][hidden_metric])
        output_symmetry[n] = {"picbreeder_output": p_out, "picbreeder_hidden": p_hidden, "cells": {}}
        for cell in CELLS:
            audits = units[n][cell][:m_target]
            out_vals = [output_symmetry_energy(a["_genome"], sym_renderer) for a in audits]
            hid_vals = [float(a["evolved"][hidden_metric]) for a in audits]
            near = [(o, h) for o, h in zip(out_vals, hid_vals) if o <= max(2.0 * p_out, 0.05)]
            output_symmetry[n]["cells"][cell] = {
                "output": empirical_p(p_out, out_vals, True),
                "spearman_output_vs_hidden": spearman_rho(out_vals, hid_vals),
                "num_symmetric_draws": len(near),
                "symmetric_draw_threshold": float(max(2.0 * p_out, 0.05)),
                "hidden_of_symmetric_draws": sorted(h for _, h in near),
            }

    result = {"genomes": genomes, "num_random": m_target, "sizes": sizes, "levels": levels,
              "forgetting_where_learned": learned, "twins": twins,
              "primary": [m for m, _ in PRIMARY], "output_symmetry": output_symmetry}
    out_path = out_dir / "analysis.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_provenance(out_path, build_provenance({"primary": PRIMARY, "secondary": SECONDARY, "num_random": m_target}, repo_root=REPO_ROOT))

    for n in genomes:
        print(f"{n}: N={sizes[n]['num_hidden']} E={sizes[n]['num_conns']} draws used {sizes[n]['draws_used']} rejected {sizes[n]['draws_rejected']}")
    for cell in CELLS:
        print(f"\nLevels against {cell} (value | null mean +/- sd | percentile | z | two-sided p)")
        for metric, lower in PRIMARY + SECONDARY:
            if metric not in levels:  # not stored by older runs
                continue
            block = levels[metric]["cells"][cell]
            tag = "primary" if levels[metric]["primary"] else "descriptive"
            cells_txt = []
            for n in genomes:
                e = block["per_genome"].get(n)
                cells_txt.append("n/a" if e is None else
                                 f"{n} {e['value']:.4g} | {e['null_mean']:.4g} +/- {e['null_sd']:.3g} | {e['percentile']:.2f} | {e['z']:+.2f} | {e['p_two_sided']:.3f}")
            tail = ""
            if "fisher_p_two_sided" in block:
                tail = (f" || Fisher two-sided {block['fisher_p_two_sided']:.4f}, signature {block['fisher_p_signature']:.4f}"
                        + (f", Holm {block['holm_p_two_sided']:.4f}" if "holm_p_two_sided" in block else "")
                        + f", on signature side {block['genomes_on_signature_side_of_null_median']}/{len(genomes)}")
            print(f"  [{tag}] {metric} ({'lower' if lower else 'higher'} = signature): " + " ; ".join(cells_txt) + tail)
    print("\nForgetting among the random graphs that learned the edit (value | percentile)")
    for n in genomes:
        for cell, b in learned[n].items():
            text = "; ".join(f"{m} {e['value']:.4g} | {e['percentile']:.2f}" for m, e in b["metrics"].items())
            own = {True: "learned", False: "did not learn", None: "cannot be told"}[b["network_learned"]]
            print(f"  {n} ({own}) vs {cell}: {b['not_learned']} of {b['graphs']} graphs did not learn"
                  + (f", {b['unknown']} cannot be told" if b["unknown"] else "") + f"; {text}")
    for n, t in twins.items():
        print(f"\nTwins of {n}: PSNR {[round(x, 1) for x in t['twin_psnr']]}, R2 {[round(x, 3) for x in t['twin_r2']]}, dense parity {t['dense_parity']}"
              + ("" if t["dense_parity"] else ": a twin misses the fit rule, so the lines below describe and compare nothing")
              + f"; edit learned {t['edit_learned']}")
        for m, v in t["metrics"].items():
            print(f"  {m}: picbreeder {v['picbreeder']:.4g} vs twins {[round(x, 4) for x in v['twins']]} (mean {v['twin_mean']:.4g})")
    print("\nOutput symmetry energy (descriptive, added after the level results were seen)")
    for n in genomes:
        o = output_symmetry[n]
        for cell in CELLS:
            c = o["cells"][cell]
            e = c["output"]
            print(f"  {n} vs {cell}: picbreeder output {o['picbreeder_output']:.4g} (hidden {o['picbreeder_hidden']:.4g}); null output "
                  f"{e['null_mean']:.3g} +/- {e['null_sd']:.3g}, min {e['null_min']:.3g}, percentile {e['percentile']:.2f}; "
                  f"Spearman(output, hidden) {c['spearman_output_vs_hidden']:+.2f}; draws with output <= {c['symmetric_draw_threshold']:.3g}: "
                  f"{c['num_symmetric_draws']}, their hidden energies {[round(h, 3) for h in c['hidden_of_symmetric_draws'][:8]]}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

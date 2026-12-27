r"""Analysis of ``scripts/run_cyclic_forgetting.py`` (hypothesis 13 of ``docs/peer-review_2026-12-20.md``).

Part A scores single-weight sweeps along the attribute directions of
``efe_picbreeder.diagnostics.attribute_sweeps`` and tests two contrasts on each statistic. The ten
hero genomes are compared with the mean of their size-matched random graphs (exact two-sided
sign-flip test over heroes). Each Picbreeder genome is placed in the distribution of its
wiring-randomized graphs (two-sided Monte Carlo p with the genome counted among the draws), and the
three p-values are combined by Fisher's method,

$$ p = P\!\left(\chi^2_{2k} > -2 \sum_{i=1}^{k} \log p_i\right), \qquad k = 3 . $$

The second contrast is the positive control of the first: a statistic that does not separate
human-bred genomes from random wiring of their own parts does not measure the property it is named
for, whatever it says about the heroes.

Part B reads the cyclic fine-tuning runs. Forgetting is the held-out mean squared error against the
origin image averaged over cycles, $F = \tfrac1C \sum_c \mathcal{L}_{\text{val}}(\theta_c)$, and the
same average of the CLIP cosine distance. Tests are on $\log_{10} F$:

``B1``  evolved graph against its dense twin, paired over heroes;
``B2``  random graph against its dense twin, paired over heroes' matched graphs;
``B3``  the twin-to-graph log ratio of the evolved genome against that of its matched random graph.

A genome enters the registered tests when it has an admissible sweep, its dense twin is at parity
(R^2 of at least 0.99 and PSNR of at least 38 dB on the origin image) and both treatments reach the
early-stopping threshold on at least 90% of the targets. The same tests without the parity and
threshold filters are reported beside them. Holm corrections run over the five Part A statistics
within each contrast and over the six Part B tests.

``part_b_post_hoc`` adds descriptive quantities that were chosen after the runs were read (the
course of the held-out error over cycles, last-cycle ratios, forgetting per unit of task change, the
position of the Picbreeder log ratios among the other genomes). They are stored under
``part_b.post_hoc`` and are not part of the registered family.

``--replace-units DIR`` takes the units of a partial run in ``DIR``, i.e. one that ``--only`` restricted to some
networks, in place of the units of the same network, treatment and twin seed, and writes the result to ``DIR``. The two
runs must share every setting but the rule for the tasks (``task_tiers``), and every run of a replaced network must be
there, because its task may have changed. ``part_b.replaced_units`` names what was taken.

``--register`` writes the family, the filters and the predictions to ``registered_family.json`` and
refuses to overwrite an existing file.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np
import torch  # imported next to numpy so that one OpenMP runtime is initialized

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.diagnostics.attribute_sweeps import (
    SWEEP_STATISTICS,
    attribute_directions,
    attribute_scale,
    summarize_sweeps,
    sweep_attribute_statistics,
)
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import holm_adjust, paired_comparison, sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
VISIBLE_MSE = 1e-3
LOCALIZED_AREA = 0.25
MIN_THRESHOLD_RATE = 0.9
LOG_FLOOR = 1e-9

# (statistic, True if a higher value is the reported Picbreeder property)
PART_A_PRIMARY: tuple[tuple[str, bool], ...] = (
    ("monotone_fraction", True),
    ("selectivity", True),
    ("semantic_share", True),
    ("identity", True),
    ("straightness", True),
)
PART_A_DESCRIPTIVE: tuple[str, ...] = (
    "amplitude", "strictly_monotone_fraction", "visible_fraction", "localized_fraction", "median_area", "tier1_sweeps",
)
PART_B_TESTS: tuple[str, ...] = ("B1_mse", "B2_mse", "B3_mse", "B1_clip", "B2_clip", "B3_clip")

REGISTRATION: dict[str, Any] = {
    "hypothesis": "13: evolved objects show attribute-monotone weight sweeps that random graphs lack, and the "
                  "forgetting null fails to replicate under the protocol of Lehman and Stanley (2026).",
    "part_a": {
        "statistics": [s for s, _ in PART_A_PRIMARY],
        "contrast_evolved": "hero value minus the mean of its size-matched random graphs, exact two-sided sign-flip "
                            "test over heroes, Holm over the five statistics",
        "contrast_picbreeder": "two-sided Monte Carlo p of each Picbreeder genome against its wiring-randomized graphs, "
                               "Fisher over the three genomes, Holm over the five statistics",
        "visible_sweep": f"pixel MSE between the distal frame and the origin of at least {VISIBLE_MSE}",
        "reading": "the hypothesis needs the evolved contrast positive on monotone_fraction and selectivity with the "
                   "Picbreeder contrast in the same direction; without the second, the first is not evidence of the "
                   "Picbreeder property",
    },
    "part_b": {
        "tests": {
            "B1": "log10 F(evolved graph) - log10 F(its dense twin), paired over heroes",
            "B2": "log10 F(random graph) - log10 F(its dense twin), paired over the heroes' matched random graphs",
            "B3": "[log10 F(twin) - log10 F(graph)] of the hero minus the same for its matched random graph",
        },
        "outcomes": ["mean held-out MSE over cycles", "mean CLIP cosine distance over cycles"],
        "filter": f"an admissible sweep, dense twin at parity (R^2 >= 0.99 and PSNR >= 38 dB), both treatments reaching "
                  f"the threshold on at least {MIN_THRESHOLD_RATE:.0%} of targets",
        "correction": "Holm over the six tests; exact two-sided sign-flip p",
        "descriptive": "the same tests without the parity and threshold filters; the three Picbreeder genomes and "
                       "their rewired graphs per genome and twin seed; the increase of held-out MSE over its value "
                       "before fine-tuning",
    },
    "predictions": {
        "part_a": "no statistic separates the heroes from their random graphs after correction, and none separates "
                  "the Picbreeder genomes from their rewired graphs in the direction of the property",
        "B1": "the evolved graph forgets less than its dense twin",
        "B2": "the random graph also forgets less than its dense twin",
        "B3": "no difference between the two log ratios",
        "picbreeder": "all three Picbreeder graphs forget less than every dense twin, and so do their rewired graphs",
    },
    "seen_before_registration": "sweep screening and a two-cycle timing run on hero 42 and the skull; a one-cycle smoke "
                                "test with 150-step twins on hero 42, the skull and one random graph of each; the fit "
                                "of one full-budget dense twin on the skull and on hero 42",
}


def empirical_p(value: float, draws: Sequence[float]) -> dict[str, float]:
    """Percentile and two-sided Monte Carlo p of ``value`` against ``draws`` (the value counted among them)."""
    r = np.asarray([d for d in draws if math.isfinite(d)], dtype=np.float64)
    m = int(r.size)
    if m == 0 or not math.isfinite(value):
        return {"value": float(value), "num_draws": float(m), "percentile": math.nan, "p_two_sided": math.nan,
                "null_mean": math.nan, "null_sd": math.nan}
    le, ge = int((r <= value).sum()), int((r >= value).sum())
    return {
        "value": float(value), "num_draws": float(m),
        "null_mean": float(r.mean()), "null_sd": float(sample_sd(r)) if m > 1 else math.nan,
        "percentile": float((int((r < value).sum()) + 0.5 * int((r == value).sum())) / m),
        "p_two_sided": float(min(1.0, 2.0 * min(1 + le, 1 + ge) / (m + 1))),
    }


def fisher_combined(p_values: Sequence[float]) -> float:
    r"""Fisher's combined p-value, $P(\chi^2_{2k} > -2\sum_i \log p_i)$ for $k$ independent tests."""
    k = len(p_values)
    half = -sum(math.log(max(float(p), 1e-300)) for p in p_values)  # x / 2
    return float(min(1.0, math.exp(-half) * sum(half**j / math.factorial(j) for j in range(k))))


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"n": 0, "mean": math.nan, "sd": math.nan}
    return {"n": int(v.size), "mean": float(v.mean()), "sd": float(sample_sd(v)) if v.size > 1 else math.nan}


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------


def localization(records: Sequence[dict[str, Any]], tier1: dict[str, float]) -> dict[str, float]:
    """Rectangle statistics over the visible half-sweeps of every connection."""
    vis = [r for r in records if float(r["total_mse"]) >= VISIBLE_MSE]
    if not vis:
        return {"localized_fraction": math.nan, "median_area": math.nan, "tier1_sweeps": 0.0, "screened_visible": 0.0}
    areas = sorted(float(r["area_fraction"]) for r in vis)
    tier = [r for r in vis if r["area_fraction"] <= tier1["max_area"] and r["inside_mse"] >= tier1["min_inside_mse"]
            and r["outside_mse"] <= tier1["max_outside_mse"]]
    return {
        "localized_fraction": float(sum(a <= LOCALIZED_AREA for a in areas) / len(areas)),
        "median_area": float(np.median(np.asarray(areas))),
        "tier1_sweeps": float(len(tier)),
        "screened_visible": float(len(vis)),
    }


def part_a(out_dir: Path) -> dict[str, Any]:
    index = json.loads((out_dir / "sweeps_index.json").read_text(encoding="utf-8"))
    text = torch.load(out_dir / "attribute_text.pt", map_location="cpu", weights_only=True)
    directions = attribute_directions(text["pos"], text["neg"])  # (A, d)
    names = list(text["names"])
    tier1 = {"max_area": 0.25, "min_inside_mse": 0.02, "max_outside_mse": 0.002}

    units = [torch.load(out_dir / u["path"], map_location="cpu", weights_only=True) for u in index["units"]]
    pool = torch.stack([u["origin_embedding"].double() for u in units])  # (N, d)
    scale = attribute_scale(pool, directions)

    per_genome: dict[str, dict[str, Any]] = {}
    for meta, unit in zip(index["units"], units):
        origin = unit["origin_embedding"].double()
        sweeps = unit["sweep_embeddings"].double()  # (S, G, d)
        emb = torch.cat([origin.expand(sweeps.shape[0], 1, -1), sweeps], dim=1)  # (S, G + 1, d)
        stats = sweep_attribute_statistics(emb, directions, scale)
        visible = unit["sweep_pixel_mse"].double() >= VISIBLE_MSE
        summary = summarize_sweeps(stats, visible, attribute_names=names)
        summary.update(localization(unit["records"], tier1))
        summary.update({"group": meta["group"], "parent": meta["parent"], "num_hidden": meta["num_hidden"],
                        "num_conns": meta["num_conns"], "max_depth": meta["max_depth"]})
        per_genome[f"{meta['group']}/{meta['name']}"] = summary

    def _children(group: str, parent: str) -> list[dict[str, Any]]:
        return [v for v in per_genome.values() if v["group"] == group and v["parent"] == parent]

    all_stats = [s for s, _ in PART_A_PRIMARY] + list(PART_A_DESCRIPTIVE)
    heroes = sorted(k.split("/", 1)[1] for k, v in per_genome.items() if v["group"] == "evolved")
    picbreeder = [k.split("/", 1)[1] for k, v in per_genome.items() if v["group"] == "picbreeder"]

    evolved: dict[str, Any] = {}
    for stat in all_stats:
        a = [per_genome[f"evolved/{h}"][stat] for h in heroes]
        b = [float(np.nanmean([c[stat] for c in _children("random", h)])) for h in heroes]
        keep = [i for i in range(len(heroes)) if math.isfinite(a[i]) and math.isfinite(b[i])]
        if len(keep) >= 2:
            evolved[stat] = paired_comparison([a[i] for i in keep], [b[i] for i in keep], higher_is_better=True)
            evolved[stat]["heroes"] = [heroes[i] for i in keep]
    holm_e = holm_adjust({s: evolved[s]["p_two_sided"] for s, _ in PART_A_PRIMARY if s in evolved})
    for s, p in holm_e.items():
        evolved[s]["holm_p"] = p

    pic: dict[str, Any] = {}
    for stat in all_stats:
        block: dict[str, Any] = {"per_genome": {}}
        for name in picbreeder:
            block["per_genome"][name] = empirical_p(per_genome[f"picbreeder/{name}"][stat], [c[stat] for c in _children("rewired", name)])
        ps = [g["p_two_sided"] for g in block["per_genome"].values()]
        if ps and all(math.isfinite(p) for p in ps):
            block["fisher_p_two_sided"] = fisher_combined(ps)
        pic[stat] = block
    holm_p = holm_adjust({s: pic[s]["fisher_p_two_sided"] for s, _ in PART_A_PRIMARY if "fisher_p_two_sided" in pic[s]})
    for s, p in holm_p.items():
        pic[s]["holm_p"] = p

    groups = {g: {stat: _mean_sd([v[stat] for v in per_genome.values() if v["group"] == g]) for stat in all_stats}
              for g in ("picbreeder", "rewired", "evolved", "random")}
    return {"attribute_names": names, "attribute_scale": [float(x) for x in scale], "per_genome": per_genome,
            "group_means": groups, "evolved_vs_random": evolved, "picbreeder_vs_rewired": pic,
            "num_genomes": len(units), "draws": index.get("draws", {})}


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------


def _run_metrics(run: dict[str, Any]) -> dict[str, Any]:
    rep = run["report"]
    twin = run.get("twin") or {}
    return {
        "mse": float(rep["mean_val_mse"]),
        "clip": float(rep["mean_clip_distance"]),
        "mse_increase": float(rep["mean_val_mse"]) - float(rep["val_mse_initial"]),
        "mse_last": float(rep["val_mse_per_cycle"][-1]),
        "mse_initial": float(rep["val_mse_initial"]),
        "clip_initial": float(rep["clip_distance_initial"]),
        "val_mse_per_cycle": [float(v) for v in rep["val_mse_per_cycle"]],
        "num_trainable": int(rep["num_trainable"]),
        "threshold_rate": float(rep["threshold_rate"]),
        "iterations": float(rep["iterations_total"]),
        "distal_loss_last": float(rep["distal_train_mse_per_cycle"][-1]),
        "psnr": float(twin["psnr"]) if twin else math.nan,
        "r2": float(twin["r2"]) if twin else math.nan,
        "parity": bool(twin.get("parity", False)) if twin else None,
        "wall_s": float(run["wall_s"]),
    }


def _log(x: float) -> float:
    return math.log10(max(float(x), LOG_FLOOR))


def replacement_paths(index: dict[str, Any], folder: Path) -> dict[tuple[Any, ...], Path]:
    """Unit files of a partial run in ``folder`` by group, name, treatment and twin seed, if they can stand in for units of ``index``."""
    names = ("forget_index_partial.json", "forget_index.json")
    found = next((folder / n for n in names if (folder / n).exists()), None)
    if found is None:
        raise SystemExit(f"{folder} holds neither {names[0]} nor {names[1]}")
    partial = json.loads(found.read_text(encoding="utf-8"))
    a, b = index["settings"], partial["settings"]
    if other := {k: (a.get(k), b.get(k)) for k in sorted({*a, *b} - {"task_tiers"}) if a.get(k) != b.get(k)}:
        raise SystemExit(f"{folder} was run with other settings: {other}")
    stored, new = ({_run_key(r): r["path"] for r in i["runs"]} for i in (index, partial))
    networks = {key[:2] for key in new}
    if unequal := sorted({key for key in stored if key[:2] in networks} ^ set(new), key=str):
        raise SystemExit(f"the runs of the replaced networks are not the same in both folders: {unequal}")
    paths = {key: folder / path for key, path in new.items()}
    if absent := [str(p) for p in paths.values() if not p.exists()]:
        raise SystemExit(f"units that {found.name} names are absent: {absent}")
    return paths


def _run_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    return entry["group"], entry["name"], entry["treatment"], entry["twin_seed"]


def part_b(out_dir: Path, replace: Path | None = None) -> dict[str, Any] | None:
    index_path = out_dir / "forget_index.json"
    if not index_path.exists():
        if (out_dir / "forget_index_partial.json").exists():
            raise SystemExit(f"{out_dir} holds runs of some networks only; analyze the folder of the full run with --replace-units {out_dir}")
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    replaced = replacement_paths(index, replace) if replace else {}
    genomes: dict[str, dict[str, Any]] = {}
    missing = 0
    for entry in index["runs"]:
        path = replaced.get(_run_key(entry), out_dir / entry["path"])
        if not path.exists():
            missing += 1
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        g = genomes.setdefault(f"{entry['group']}/{entry['name']}", {
            "group": entry["group"], "name": entry["name"], "parent": entry["parent"], "task": run["task"],
            "tier": run["tier"], "graph": None, "sgd": []})
        if entry["treatment"] == "graph":
            g["graph"] = _run_metrics(run)
        else:
            g["sgd"].append({"twin_seed": entry["twin_seed"], **_run_metrics(run)})

    def _twin_mean(g: dict[str, Any], key: str) -> float:
        vals = [t[key] for t in g["sgd"]]
        return float(np.mean(vals)) if vals else math.nan

    def _admissible(g: dict[str, Any]) -> bool:
        return (g["graph"] is not None and bool(g["sgd"]) and all(t["parity"] for t in g["sgd"])
                and g["graph"]["threshold_rate"] >= MIN_THRESHOLD_RATE
                and all(t["threshold_rate"] >= MIN_THRESHOLD_RATE for t in g["sgd"]))

    def _complete(g: dict[str, Any]) -> bool:
        return g["graph"] is not None and bool(g["sgd"])

    for g in genomes.values():
        g["complete"] = _complete(g)
        g["admissible"] = _admissible(g)
        if g["complete"]:
            for key in ("mse", "clip"):
                g[f"log_ratio_{key}"] = _log(_twin_mean(g, key)) - _log(g["graph"][key])  # > 0: the graph forgets less

    heroes = sorted(g["name"] for g in genomes.values() if g["group"] == "evolved")
    matched = {g["parent"]: g for g in genomes.values() if g["group"] == "random"}

    def _family(filter_fn: Any) -> dict[str, Any]:
        tests: dict[str, Any] = {}
        for key in ("mse", "clip"):
            ev = [genomes[f"evolved/{h}"] for h in heroes if filter_fn(genomes[f"evolved/{h}"])]
            # B2 is registered over every matched random graph with a task, whether or not its hero has one.
            rd = [matched[h] for h in sorted(matched) if filter_fn(matched[h])]
            both = [h for h in heroes if filter_fn(genomes[f"evolved/{h}"]) and h in matched and filter_fn(matched[h])]
            if len(ev) >= 2:
                tests[f"B1_{key}"] = {**paired_comparison([_log(g["graph"][key]) for g in ev], [_log(_twin_mean(g, key)) for g in ev],
                                                          higher_is_better=False), "genomes": [g["name"] for g in ev]}
            if len(rd) >= 2:
                tests[f"B2_{key}"] = {**paired_comparison([_log(g["graph"][key]) for g in rd], [_log(_twin_mean(g, key)) for g in rd],
                                                          higher_is_better=False), "genomes": [g["name"] for g in rd]}
            if len(both) >= 2:
                tests[f"B3_{key}"] = {**paired_comparison([genomes[f"evolved/{h}"][f"log_ratio_{key}"] for h in both],
                                                          [matched[h][f"log_ratio_{key}"] for h in both], higher_is_better=True),
                                      "genomes": both}
        holm = holm_adjust({t: tests[t]["p_two_sided"] for t in PART_B_TESTS if t in tests})
        for t, p in holm.items():
            tests[t]["holm_p"] = p
        return tests

    groups: dict[str, Any] = {}
    for grp in ("picbreeder", "rewired", "evolved", "random"):
        gs = [g for g in genomes.values() if g["group"] == grp and g["complete"]]
        groups[grp] = {
            "num_genomes": len(gs), "num_admissible": sum(g["admissible"] for g in gs),
            "num_twins_at_parity": sum(all(t["parity"] for t in g["sgd"]) for g in gs),
            "graph_wins_mse": sum(g["log_ratio_mse"] > 0 for g in gs), "graph_wins_clip": sum(g["log_ratio_clip"] > 0 for g in gs),
            "graph_mse": _mean_sd([g["graph"]["mse"] for g in gs]), "twin_mse": _mean_sd([_twin_mean(g, "mse") for g in gs]),
            "graph_clip": _mean_sd([g["graph"]["clip"] for g in gs]), "twin_clip": _mean_sd([_twin_mean(g, "clip") for g in gs]),
            "log_ratio_mse": _mean_sd([g["log_ratio_mse"] for g in gs]), "log_ratio_clip": _mean_sd([g["log_ratio_clip"] for g in gs]),
            "graph_threshold_rate": _mean_sd([g["graph"]["threshold_rate"] for g in gs]),
            "twin_threshold_rate": _mean_sd([_twin_mean(g, "threshold_rate") for g in gs]),
            "twin_psnr": _mean_sd([_twin_mean(g, "psnr") for g in gs]),
            "graph_mse_increase": _mean_sd([g["graph"]["mse_increase"] for g in gs]),
            "twin_mse_increase": _mean_sd([_twin_mean(g, "mse_increase") for g in gs]),
            "tiers": [g["tier"] for g in gs],
        }
    taken = {"replaced_units": {"folder": replace.as_posix(), "units": [list(k) for k in replaced]}} if replace else {}
    return {"settings": index["settings"], **taken, "genomes": genomes, "groups": groups, "missing_runs": missing,
            "excluded": index.get("excluded", []), "registered": _family(_admissible), "unfiltered": _family(_complete)}


LIVE_TWIN_R2 = 0.5
POST_HOC_CYCLES: tuple[int, ...] = (1, 10, 20, 30)


def part_b_post_hoc(b: dict[str, Any]) -> dict[str, Any]:
    r"""Descriptive quantities chosen after the fine-tuning runs were read; none is a registered test.

    A twin is live when its $R^2$ on the origin image is at least ``LIVE_TWIN_R2``; a twin below that
    draws a constant picture and does not move under fine-tuning. Log ratios are
    $\log_{10}(F_{\text{twin}} / F_{\text{graph}})$, positive when the graph forgets less. The
    normalized forgetting of a run is $F$ divided by the mean squared change inside the task
    rectangle, the size of the change the run was asked to make.
    """
    genomes = b["genomes"]

    def _twin(g: dict[str, Any], fn: Any) -> float:
        return float(np.mean([fn(t) for t in g["sgd"]]))

    def _live(g: dict[str, Any]) -> bool:
        return g["complete"] and all(t["r2"] >= LIVE_TWIN_R2 for t in g["sgd"])

    def _gm(values: Sequence[float]) -> float:
        return float(10 ** np.mean([_log(v) for v in values])) if len(values) else math.nan

    def _slice_ratio(g: dict[str, Any], lo: int, hi: int) -> float:
        graph = float(np.mean(g["graph"]["val_mse_per_cycle"][lo:hi]))
        return _log(_twin(g, lambda t: float(np.mean(t["val_mse_per_cycle"][lo:hi])))) - _log(graph)

    out: dict[str, Any] = {"collapsed_twins": sorted(k for k, g in genomes.items() if g["complete"] and not _live(g))}
    groups: dict[str, Any] = {}
    for grp in ("picbreeder", "rewired", "evolved", "random"):
        rows = [g for g in genomes.values() if g["group"] == grp and _live(g)]
        if not rows:
            continue
        block: dict[str, Any] = {
            "num_live": len(rows),
            "graph_gm": _gm([g["graph"]["mse"] for g in rows]),
            "twin_gm": _gm([_twin(g, lambda t: t["mse"]) for g in rows]),
            "graph_gm_normalized": _gm([g["graph"]["mse"] / g["task"]["inside_mse"] for g in rows]),
            "twin_gm_normalized": _gm([_twin(g, lambda t: t["mse"]) / g["task"]["inside_mse"] for g in rows]),
            "twin_psnr": _mean_sd([_twin(g, lambda t: t["psnr"]) for g in rows]),
            "graph_threshold_rate": _mean_sd([g["graph"]["threshold_rate"] for g in rows]),
            "twin_threshold_rate": _mean_sd([_twin(g, lambda t: t["threshold_rate"]) for g in rows]),
            "iteration_ratio": sorted(g["graph"]["iterations"] / _twin(g, lambda t: t["iterations"]) for g in rows),
            "graph_gm_by_cycle": {c: _gm([g["graph"]["val_mse_per_cycle"][c - 1] for g in rows]) for c in POST_HOC_CYCLES},
            "twin_gm_by_cycle": {c: _gm([_twin(g, lambda t, c=c: t["val_mse_per_cycle"][c - 1]) for g in rows]) for c in POST_HOC_CYCLES},
        }
        for label, values in (
            ("log_ratio_mse", [g["log_ratio_mse"] for g in rows]),
            ("log_ratio_clip", [g["log_ratio_clip"] for g in rows]),
            ("log_ratio_mse_increase", [_log(max(_twin(g, lambda t: t["mse"] - t["mse_initial"]), LOG_FLOOR))
                                        - _log(max(g["graph"]["mse"] - g["graph"]["mse_initial"], LOG_FLOOR)) for g in rows]),
            ("log_ratio_mse_last_cycle", [_slice_ratio(g, -1, None) for g in rows]),
        ):
            block[label] = {**_mean_sd(values), "graph_better": int(sum(v > 0 for v in values)),
                            "p_two_sided": paired_comparison(values, [0.0] * len(values))["p_two_sided"] if len(values) >= 2 else math.nan}
        groups[grp] = block
    out["groups"] = groups

    # Twin-seed spread and per-twin wins of the Picbreeder genomes.
    out["picbreeder"] = {}
    for g in (x for x in genomes.values() if x["group"] == "picbreeder"):
        out["picbreeder"][g["name"]] = {
            "graph_mse": g["graph"]["mse"], "twin_mse": [t["mse"] for t in g["sgd"]],
            "graph_clip": g["graph"]["clip"], "twin_clip": [t["clip"] for t in g["sgd"]],
            "ratio_mse": _twin(g, lambda t: t["mse"]) / g["graph"]["mse"],
            "ratio_clip": _twin(g, lambda t: t["clip"]) / g["graph"]["clip"],
            "twin_log_sd_mse": float(sample_sd(np.asarray([_log(t["mse"]) for t in g["sgd"]]))),
            "twins_worse_mse": int(sum(t["mse"] > g["graph"]["mse"] for t in g["sgd"])),
            "twins_worse_clip": int(sum(t["clip"] > g["graph"]["clip"] for t in g["sgd"])),
            "graph_normalized": g["graph"]["mse"] / g["task"]["inside_mse"],
            "rewired_graph_mse": {k["name"]: k["graph"]["mse"] for k in genomes.values() if k["group"] == "rewired" and k["parent"] == g["name"]},
            "rewired_graph_normalized": {k["name"]: k["graph"]["mse"] / k["task"]["inside_mse"] for k in genomes.values()
                                         if k["group"] == "rewired" and k["parent"] == g["name"]},
        }

    # The three Picbreeder log ratios among the other genomes with a live twin (exact, one-sided).
    pb = [g["log_ratio_mse"] for g in genomes.values() if g["group"] == "picbreeder" and _live(g)]
    others = [g["log_ratio_mse"] for g in genomes.values() if g["group"] != "picbreeder" and _live(g)]
    if pb and others:
        pooled, observed = others + pb, float(np.mean(pb))
        combos = list(itertools.combinations(range(len(pooled)), len(pb)))
        hits = sum(float(np.mean([pooled[i] for i in c])) >= observed - 1e-12 for c in combos)
        out["picbreeder_among_others"] = {"picbreeder_mean": observed, "others": _mean_sd(others),
                                          "others_positive": int(sum(v > 0 for v in others)),
                                          "p_one_sided": hits / len(combos), "num_subsets": len(combos)}

    # Absolute forgetting of each hero against its matched random graph, per treatment.
    matched = {g["parent"]: g for g in genomes.values() if g["group"] == "random"}
    pairs = [(g, matched[g["name"]]) for g in genomes.values() if g["group"] == "evolved" and g["name"] in matched]
    if len(pairs) >= 2:
        out["evolved_vs_random_absolute"] = {
            "graph": paired_comparison([_log(h["graph"]["mse"]) for h, _ in pairs], [_log(r["graph"]["mse"]) for _, r in pairs], higher_is_better=False),
            "twin": paired_comparison([_log(_twin(h, lambda t: t["mse"])) for h, _ in pairs],
                                      [_log(_twin(r, lambda t: t["mse"])) for _, r in pairs], higher_is_better=False),
        }
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _fmt(x: float, digits: int = 3) -> str:
    return "nan" if x is None or not math.isfinite(float(x)) else f"{float(x):.{digits}g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=str, default="outputs/paper1/cyclic_forgetting")
    parser.add_argument("--register", action="store_true", help="Write registered_family.json and stop.")
    parser.add_argument("--replace-units", type=str, default=None,
                        help="Folder of a partial run whose units replace those of the same networks; the result is written there.")
    args = parser.parse_args()
    out_dir = (REPO_ROOT / args.output_dir).resolve()
    replace = (REPO_ROOT / args.replace_units).resolve() if args.replace_units else None
    if replace == out_dir:
        parser.error("--replace-units names the folder of the full run")

    reg_path = out_dir / "registered_family.json"
    if args.register:
        if reg_path.exists():
            raise SystemExit(f"{reg_path} exists; the registration is not rewritten.")
        out_dir.mkdir(parents=True, exist_ok=True)
        reg_path.write_text(json.dumps({**REGISTRATION, "registered_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2), encoding="utf-8")
        print(f"registered -> {reg_path}")
        return

    b = part_b(out_dir, replace)  # first, since it stops for a folder that holds a partial run
    result: dict[str, Any] = {"registration": json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else None}
    a = part_a(out_dir)
    result["part_a"] = a
    print(f"Part A: {a['num_genomes']} genomes")
    print("  group means (visible sweeps):")
    for stat in [s for s, _ in PART_A_PRIMARY] + list(PART_A_DESCRIPTIVE):
        row = "  ".join(f"{g} {_fmt(a['group_means'][g][stat]['mean'])}" for g in ("picbreeder", "rewired", "evolved", "random"))
        print(f"    {stat:28s} {row}")
    print("  evolved minus matched random (paired over heroes):")
    for stat, block in a["evolved_vs_random"].items():
        print(f"    {stat:28s} diff {_fmt(block['mean_diff'])} [{_fmt(block['ci_low'])}, {_fmt(block['ci_high'])}] "
              f"wins {block['a_wins']}/{block['n']} p {_fmt(block['p_two_sided'])}" + (f" Holm {_fmt(block['holm_p'])}" if "holm_p" in block else ""))
    print("  Picbreeder against rewired (percentile per genome; Fisher):")
    for stat, block in a["picbreeder_vs_rewired"].items():
        cells = "  ".join(f"{n} {_fmt(v['value'])} vs {_fmt(v['null_mean'])} ({_fmt(100 * v['percentile'], 3)}th)" for n, v in block["per_genome"].items())
        tail = f" Fisher {_fmt(block['fisher_p_two_sided'])}" + (f" Holm {_fmt(block['holm_p'])}" if "holm_p" in block else "") if "fisher_p_two_sided" in block else ""
        print(f"    {stat:28s} {cells}{tail}")

    result["part_b"] = b
    if b is None:
        print("Part B: no forget_index.json, so no fine-tuning run is read")
    else:
        if replace:
            print(f"Part B with {len(b['replaced_units']['units'])} units of {replace}: {sorted({u[1] for u in b['replaced_units']['units']})}")
        print(f"Part B: {len(b['genomes'])} genomes, {b['missing_runs']} missing runs, {len(b['excluded'])} exclusions")
        for grp, block in b["groups"].items():
            print(f"  {grp:10s} n {block['num_genomes']} (admissible {block['num_admissible']}, twins at parity {block['num_twins_at_parity']}) "
                  f"graph MSE {_fmt(block['graph_mse']['mean'])} twin MSE {_fmt(block['twin_mse']['mean'])} "
                  f"graph wins {block['graph_wins_mse']} (MSE) {block['graph_wins_clip']} (CLIP); "
                  f"threshold rate graph {_fmt(block['graph_threshold_rate']['mean'])} twin {_fmt(block['twin_threshold_rate']['mean'])}; "
                  f"twin PSNR {_fmt(block['twin_psnr']['mean'])}")
        for label in ("registered", "unfiltered"):
            print(f"  {label} tests:")
            for name, block in b[label].items():
                print(f"    {name:8s} n {block['n']} diff {_fmt(block['mean_diff'])} [{_fmt(block['ci_low'])}, {_fmt(block['ci_high'])}] "
                      f"wins {block['a_wins']}/{block['n']} p {_fmt(block['p_two_sided'])} Holm {_fmt(block.get('holm_p', math.nan))}")

        b["post_hoc"] = post = part_b_post_hoc(b)
        print(f"  post hoc (not registered); twins that collapsed to a constant picture: {post['collapsed_twins']}")
        for grp, block in post["groups"].items():
            print(f"    {grp:10s} live {block['num_live']} gm F graph {_fmt(block['graph_gm'])} twin {_fmt(block['twin_gm'])}; "
                  f"log ratio {_fmt(block['log_ratio_mse']['mean'])} sd {_fmt(block['log_ratio_mse']['sd'])} graph better {block['log_ratio_mse']['graph_better']}; "
                  f"last cycle {_fmt(block['log_ratio_mse_last_cycle']['mean'])} graph better {block['log_ratio_mse_last_cycle']['graph_better']} "
                  f"p {_fmt(block['log_ratio_mse_last_cycle']['p_two_sided'])}; "
                  f"by cycle graph {[_fmt(v, 2) for v in block['graph_gm_by_cycle'].values()]} twin {[_fmt(v, 2) for v in block['twin_gm_by_cycle'].values()]}")
        if "picbreeder_among_others" in post:
            pa = post["picbreeder_among_others"]
            print(f"    Picbreeder mean log ratio {_fmt(pa['picbreeder_mean'])} against {pa['others']['n']} others (mean {_fmt(pa['others']['mean'])}, "
                  f"sd {_fmt(pa['others']['sd'])}, {pa['others_positive']} positive): one-sided p {_fmt(pa['p_one_sided'])}")
        if "evolved_vs_random_absolute" in post:
            for which, block in post["evolved_vs_random_absolute"].items():
                print(f"    hero minus random, log10 F of the {which}: {_fmt(block['mean_diff'])} sd {_fmt(block['sd_diff'])} "
                      f"hero lower on {block['a_wins']}/{block['n']} p {_fmt(block['p_two_sided'])}")

    out_path = (replace or out_dir) / "analysis.json"
    out_path.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    write_provenance(out_path, build_provenance({"analysis": "cyclic_forgetting", "visible_mse": VISIBLE_MSE, "min_threshold_rate": MIN_THRESHOLD_RATE,
                                                 **({"replace_units": replace} if replace else {})}, repo_root=REPO_ROOT))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()

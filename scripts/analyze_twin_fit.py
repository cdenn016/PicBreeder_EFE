r"""Paper 1's twin comparisons as a function of how well the twins fit, from stored runs only.

A twin is a network trained to reproduce an evolved image. Until 2026-12-21 Paper 1 compared a genome
with its twins only when every required twin reached $R^2 \ge 0.99$ and PSNR $\ge 38$ dB. The paper now
reports all ten hero genomes and all three objects with no limit, and uses $R^2 \ge 0.95$ as a floor
against failed fits for the selector and random-network comparisons
(:mod:`efe_picbreeder.diagnostics.twin_parity`). This script computes those numbers, repeats every
comparison over a range of $R^2$ limits so that no result rests on the choice, and first checks that
every stored summary is reproduced under the fit rule that it states.

Fine-tuning that did not lower the error inside the mask measures no forgetting. For every limit the
forgetting comparisons are therefore also given without the genomes for which this is known, with the
number of failed runs (``without_failed_edits``).

Nothing is evolved, trained or encoded. Hero and object networks are rebuilt from their checkpoints and
cached twins, and their novel maps are recounted with every hidden unit of a twin counted (the cached
``summary.json`` files predate that correction).

Usage::

    python scripts/analyze_twin_fit.py [--output-dir outputs/paper1/twin_fit] [--num-threads 4]
        [--selector-summary SUMMARY] [--random-summary SUMMARY] [--root CHECKOUT]

``--root`` names the checkout whose ``outputs/paper1`` holds the stored runs, if it is not the one of this script. All
default paths, the output folder included, then lie there.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, ReLUCPPN, extract_layer_maps_and_pca  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import aggregate_selector_ufr  # noqa: E402
from efe_picbreeder.diagnostics.twin_parity import R2_MIN, compute_image_psnr, compute_image_r2  # noqa: E402
from efe_picbreeder.provenance import build_provenance, write_provenance  # noqa: E402
from efe_picbreeder.stats import paired_comparison  # noqa: E402

# Folders under the root of a checkout.
PAPER1 = Path("outputs") / "paper1"
KUMAR_DIR = PAPER1 / "kumar_alignment_10seed"
OBJECT_DIR = PAPER1 / "phase12_object_ufr"
SELECTOR_SUMMARY = PAPER1 / "selector_ablated_ufr_dense_v2" / "summary.json"
RANDOM_SUMMARY = PAPER1 / "rconstruct_twins" / "summary.json"

R2_LIMITS: tuple[float | None, ...] = (None, 0.80, 0.90, 0.95, 0.98, 0.99)
# Settings of the probes that the selector table and the random networks must share to be compared.
PROBE_SETTINGS: tuple[str, ...] = ("num_twins", "render_size", "num_sweeps", "forget_steps", "forget_lr")
DETAIL_SIGMA_PX = 4.0
TWINS: tuple[str, ...] = ("layerized_sgd", "relu_mlp")
WIDE_TWINS: tuple[str, ...] = ("relu_mlp_w2", "relu_mlp_w4")
# (name, group in the stored per-condition record, field, higher is better)
STORED_METRICS: tuple[tuple[str, str, str, bool], ...] = (
    ("forget_held_out_mse", "masked_forgetting", "held_out_mse", False),
    ("forget_dinov2_drift", "masked_forgetting", "dinov2_cosine_drift", False),
    ("forget_in_mask_mse_final", "masked_forgetting", "in_mask_mse_final", False),
)
MAP_METRICS: tuple[str, ...] = ("num_novel_maps", "novel_map_fraction_active", "pca_active_hidden_sym_energy")
SELECTOR_METRICS: tuple[str, ...] = (
    "novel_map_fraction", "num_novel_maps", "dense_forget_held_out_mse", "dense_forget_dinov2_drift",
)


def detail_r2(pred: np.ndarray, target: np.ndarray, sigma: float = DETAIL_SIGMA_PX) -> tuple[float, float]:
    r"""$R^2$ on fine structure, and that structure's share of the target's variance.

    Fine structure is $x - G_\sigma * x$ per color channel, for images of shape (H, W, C).
    """
    def high_pass(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x - gaussian_filter(x, sigma=(sigma, sigma, 0.0), mode="nearest")

    t = high_pass(target)
    return compute_image_r2(high_pass(pred), t), float(t.var() / np.asarray(target, dtype=np.float64).var())


def within_limit(twin_r2: Sequence[float], limit: float | None) -> bool:
    """Whether every twin reaches ``limit``; ``None`` admits every genome."""
    return limit is None or all(math.isfinite(r) and r >= limit for r in twin_r2)


def compare(genomes: Mapping[str, Mapping[str, Any]], twin: str, metric: str, *, higher_is_better: bool = False) -> dict[str, Any]:
    """Paired comparison of the evolved networks with one twin family over ``genomes``."""
    return paired_comparison(
        [g["evolved"][metric] for g in genomes.values()],
        [g[twin][metric] for g in genomes.values()],
        higher_is_better=higher_is_better,
    )


def _maps(model: torch.nn.Module, renderer: Any) -> dict[str, float]:
    rep = extract_layer_maps_and_pca(model, renderer, render_size=112, corr_threshold=0.98)
    return {
        "num_novel_maps": int(rep.num_novel_maps),
        "num_live_units": int(rep.num_active_hidden_neurons),
        "num_units": int(rep.total_hidden_neurons),
        "novel_map_fraction": float(rep.novel_map_fraction),
        "novel_map_fraction_active": float(rep.novel_map_fraction_active),
        "pca_active_hidden_sym_energy": float(rep.pca_active_hidden_sym_energy),
    }


def recount(
    genome: Any, renderer: Any, models_dir: Path, prefix: str, stored: Mapping[str, Any], twins: Sequence[str]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Rebuild one evolved network and its cached twins; recount maps and measure each twin's fit."""
    oracle = LayerizedCPPN(genome, renderer)
    images: dict[str, np.ndarray] = {}

    def to_hwc(x: torch.Tensor) -> np.ndarray:
        return x[0].permute(1, 2, 0).double().cpu().numpy()

    with torch.no_grad():
        images["evolved"] = to_hwc(renderer.render_batch([genome], render_size=112))
        out: dict[str, Any] = {
            "image_variance": float(images["evolved"].var()),
            "evolved": _maps(oracle, renderer),
        }
        for name in twins:
            ckpt = torch.load(models_dir / f"{prefix}_{name}.pt", map_location="cpu", weights_only=False)
            if name == "layerized_sgd":
                model: torch.nn.Module = oracle.clone_model()
                model.load_state_dict(ckpt["state_dict"])
                model.mark_all_hidden_units_trained()
            else:
                model = ReLUCPPN(layer_widths=ckpt["layer_widths"], renderer=renderer)
                model.load_state_dict(ckpt["state_dict"])
            images[name] = to_hwc(model(112))
            fine, share = detail_r2(images[name], images["evolved"])
            out[name] = {
                **_maps(model, renderer),
                "r2": compute_image_r2(images[name], images["evolved"]),
                "psnr": compute_image_psnr(images[name], images["evolved"]),
                "fine_structure_r2": fine,
            }
            out["fine_structure_share"] = share
    for cond, key in [("evolved", "layerized_efe"), *((t, t) for t in twins)]:
        for metric, group, fld, _ in STORED_METRICS:
            if group in stored.get(key, {}):
                out[cond][metric] = float(stored[key][group][fld])
    return out, images


def analyze_heroes(root: Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """All ten heroes, then the same comparisons with the poorer twin above each R^2 limit."""
    import run_kumar_alignment as rka

    rka.ROOT = root
    rka.UFR_RUNS_DIR = root / PAPER1 / "ufr_forgetting_10seed" / "runs"
    rka.HERO_CHECKPOINTS = {42: (root / PAPER1 / "hero_run", rka.MATCHED_CKPT_NAME)}
    summary = json.loads((root / KUMAR_DIR / "summary.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = {}
    images: dict[str, dict[str, np.ndarray]] = {}
    for seed in summary["seeds"]:
        stored = summary["per_seed"][str(seed)]
        genome, renderer, meta = rka.load_hero_checkpoint(int(seed), torch.device("cpu"))
        if meta["genome_id"] != stored["meta"]["genome_id"]:
            raise RuntimeError(f"seed {seed}: checkpoint winner {meta['genome_id']} is not the audited genome")
        stored = {**stored, **stored["wide_control"].get("twins", {})}
        rows[str(seed)], images[str(seed)] = recount(
            genome, renderer, root / KUMAR_DIR / "models", f"seed_{seed}", stored, [*TWINS, *WIDE_TWINS]
        )
        wide = summary["wide_control"]["per_genome"][str(seed)]
        for name in WIDE_TWINS:
            rows[str(seed)][name]["forget_held_out_mse"] = float(wide[name]["forget_held_out_mse"])
            rows[str(seed)][name]["forget_dinov2_drift"] = float(wide[name]["forget_dinov2_cosine_drift"])

    metrics = [*MAP_METRICS, *(m[0] for m in STORED_METRICS)]
    table = {t: {m: compare(rows, t, m) for m in metrics} for t in TWINS}
    for t in WIDE_TWINS:
        table[t] = {m: compare(rows, t, m) for m in ("novel_map_fraction_active", "forget_held_out_mse", "forget_dinov2_drift")}
    sweep = []
    for limit in R2_LIMITS:
        kept = {s: g for s, g in rows.items() if within_limit([g[t]["r2"] for t in TWINS], limit)}
        sweep.append({
            "r2_min": limit, "n": len(kept), "dropped": [s for s in rows if s not in kept],
            "comparisons": {t: {m: compare(kept, t, m) for m in ("num_novel_maps", "novel_map_fraction_active", "forget_held_out_mse")} for t in TWINS},
        })
    return {"genomes": rows, "all_genomes": table, "r2_sweep": sweep}, images


def analyze_objects(root: Path) -> dict[str, Any]:
    """The three refined objects, no limit."""
    import run_object_ufr_showdown as ros

    ros.ROOT = root
    ros.BURSTS_DIR = root / PAPER1 / "phase11_exaptation" / "bursts"
    summary = json.loads((root / OBJECT_DIR / "summary.json").read_text(encoding="utf-8"))
    rows: dict[str, Any] = {}
    for name in ros.OBJECTS:
        stored = summary["per_object"][name]
        genome, renderer, _ = ros.load_phase11_object(name, torch.device("cpu"))
        rows[name], _ = recount(genome, renderer, root / OBJECT_DIR / "models", name, stored, TWINS)
        rows[name]["sparse_graph"] = {
            m: float(stored["sparse_dag_efe_forgetting"][fld]) for m, _, fld, _ in STORED_METRICS
        }
    return {"genomes": rows}


def _slim(entry: Mapping[str, Any]) -> dict[str, Any]:
    ev = entry["evolved_vs_twin"]
    return {"genomes_included": entry["num_genomes_included"], "genomes_excluded": entry["num_genomes_excluded"], **ev}


def analyze_audits(records: Mapping[str, Sequence[Mapping[str, Any]]], seeds: Sequence[int]) -> dict[str, Any]:
    """Every arm against its own twins, and RFF-BLR against every arm, for each R^2 limit."""
    def tables(agg: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "arms": {arm: {m: _slim(v[m]) for m in SELECTOR_METRICS if m in v} for arm, v in agg["per_arm"].items()},
            "reference_vs_arm": {m: agg["reference_vs_arm"].get(m, {}) for m in SELECTOR_METRICS},
        }

    out: dict[str, Any] = {"by_limit": []}
    for limit in R2_LIMITS:
        agg = aggregate_selector_ufr(records, seeds, r2_min=limit, psnr_min=None)
        edits = agg["edit_learned"]
        without = {"runs": {arm: fams.get("dense") for arm, fams in edits["per_arm"].items()}}
        if "dense" in edits["comparisons"]:
            without |= tables(edits["comparisons"]["dense"])
        out["by_limit"].append({"r2_min": limit, **tables(agg), "without_failed_edits": without})
    out["lowest_twin_r2"] = {
        arm: min(float(t["dense_twin_r2"]) for r in recs for t in r["audit"]["twins"]) for arm, recs in records.items()
    }
    return out


def fit_dependence(records: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    r"""How a dense twin's novel-map fraction varies with its own fit.

    ``by_range`` gives the mean fraction of the twins in each range of $R^2$. ``within_image`` regresses the
    fraction on $\log_{10}(1-R^2)$ after removing each genome's mean, with a standard error clustered by genome.
    """
    edges = (-math.inf, 0.80, 0.90, 0.95, 0.98, 0.99, math.inf)
    twins, groups = [], []
    for recs in records.values():
        for r in recs:
            t = [(float(x["dense_twin_r2"]), float(x["novel_map_fraction"])) for x in r["audit"]["twins"]]
            if t:
                twins += t
                groups.append(np.array([(math.log10(max(1.0 - a, 1e-6)), b) for a, b in t]))
    centered = [g - g.mean(axis=0) for g in groups]
    sxx = sum(float((g[:, 0] ** 2).sum()) for g in centered)
    slope = sum(float((g[:, 0] * g[:, 1]).sum()) for g in centered) / sxx
    score = [float((g[:, 0] * (g[:, 1] - slope * g[:, 0])).sum()) for g in centered]
    return {
        "by_range": [
            {"r2_from": None if lo == -math.inf else lo, "r2_below": None if hi == math.inf else hi,
             "n_twins": len(v), "mean_novel_map_fraction": float(np.mean(v))}
            for lo, hi in zip(edges[:-1], edges[1:])
            if (v := [b for a, b in twins if lo <= a < hi])
        ],
        "within_image": {"slope_per_decade": slope, "se": math.sqrt(sum(u * u for u in score)) / sxx, "n_twins": len(twins), "n_genomes": len(groups)},
    }


def check_stored_rule(records: Mapping[str, Any], seeds: Sequence[int], stored: Mapping[str, Any]) -> str:
    """The fit rule that stored statistics state must reproduce them before any other limit is trusted; returns the rule."""
    r2_min, psnr_min = stored["parity"]["r2_min"], stored["parity"]["psnr_min_db"]
    agg = aggregate_selector_ufr(records, seeds, r2_min=r2_min, psnr_min=psnr_min)
    for arm, metrics in stored["per_arm"].items():
        for m in SELECTOR_METRICS:
            if m not in metrics:
                continue
            a, b = agg["per_arm"][arm][m]["evolved_vs_twin"], metrics[m]["evolved_vs_twin"]
            for key in ("n", "a_wins", "mean_a", "mean_b", "p_two_sided"):
                if not math.isclose(float(a[key]), float(b[key]), rel_tol=1e-9, abs_tol=1e-12):
                    raise RuntimeError(f"{arm}/{m}/{key}: recomputed {a[key]} but stored {b[key]}")
    return f"R^2 >= {r2_min}" + ("" if psnr_min is None else f" and PSNR >= {psnr_min:g} dB")


def draw_hero_twins(rows: Mapping[str, Any], images: Mapping[str, Mapping[str, np.ndarray]], path: Path) -> None:
    """Contact sheet: each hero image above its two twins, poorest fit on the left."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = sorted(rows, key=lambda s: min(rows[s][t]["r2"] for t in TWINS))
    panels = (("evolved", "Evolved"), ("layerized_sgd", "Dense twin"), ("relu_mlp", "ReLU twin"))
    fig, axes = plt.subplots(3, len(order), figsize=(7.0, 2.62), gridspec_kw={"wspace": 0.06, "hspace": 0.27})
    for j, seed in enumerate(order):
        for i, (key, _) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(np.clip(images[seed][key], 0.0, 1.0), interpolation="nearest")
            ax.set_title(f"seed {seed}" if key == "evolved" else f"$R^2$ {rows[seed][key]['r2']:.3f}", fontsize=6.2, pad=2.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.35)
    for i, (_, label) in enumerate(panels):
        axes[i, 0].set_ylabel(label, fontsize=6.8, labelpad=3.0)
    fig.savefig(path, dpi=450, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def _line(label: str, c: Mapping[str, Any]) -> str:
    if not c.get("n"):
        return f"  {label:<44} no genome"
    return (
        f"  {label:<44} {c['mean_a']:.4f} ± {c['sd_a']:.4f} vs {c['mean_b']:.4f} ± {c['sd_b']:.4f}, diff {c['mean_diff']:+.4f} "
        f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}], {c['a_wins']}/{c['n']}, p={c['p_two_sided']:.4f}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--root", type=Path, default=REPO_ROOT, help="Checkout whose outputs/paper1 holds the stored runs.")
    p.add_argument("--output-dir", type=Path, default=None, help="Default: outputs/paper1/twin_fit under --root.")
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--selector-summary", type=Path, default=None, help="Output of scripts/run_selector_ablated_ufr.py.")
    p.add_argument("--random-summary", type=Path, default=None, help="Output of scripts/run_rconstruct_twins.py with the same probe settings.")
    args = p.parse_args(argv)
    root = args.root.resolve()
    args.output_dir = args.output_dir or root / PAPER1 / "twin_fit"
    args.selector_summary = args.selector_summary or root / SELECTOR_SUMMARY
    args.random_summary = args.random_summary or root / RANDOM_SUMMARY
    torch.set_num_threads(int(args.num_threads))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    selector = json.loads(args.selector_summary.read_text(encoding="utf-8"))
    random_nets = json.loads(args.random_summary.read_text(encoding="utf-8"))
    one, two = selector["protocol"]["audit"], random_nets["audit"]
    if other := {k: (one[k], two[k]) for k in PROBE_SETTINGS if one[k] != two[k]}:
        raise SystemExit(f"the selector table and the random networks were probed with other settings: {other}")
    seeds = [int(s) for s in selector["seeds"]]
    pair = {"efe_rff_blr": selector["records"]["efe_rff_blr"], **random_nets["records"]}
    for path, records, stored in ((args.selector_summary, selector["records"], selector["statistics"]), (args.random_summary, pair, random_nets["statistics"])):
        print(f"{path}: the stated rule ({check_stored_rule(records, seeds, stored)}) reproduces the stored statistics.")

    heroes, images = analyze_heroes(root)
    result = {
        "experiment": "twin_fit",
        "floor_r2": R2_MIN,
        "r2_limits": list(R2_LIMITS),
        "detail_sigma_px": DETAIL_SIGMA_PX,
        "sources": {"selectors": args.selector_summary.as_posix(), "random_networks": args.random_summary.as_posix(), "probe": {k: one[k] for k in PROBE_SETTINGS}},
        "heroes": heroes,
        "objects": analyze_objects(root),
        "selectors": analyze_audits(selector["records"], seeds),
        "random_networks": analyze_audits(pair, seeds),
        "fit_dependence": fit_dependence({**selector["records"], **random_nets["records"]}),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "summary.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_provenance(out, build_provenance({"floor_r2": R2_MIN, "r2_limits": list(R2_LIMITS)}, repo_root=REPO_ROOT))
    draw_hero_twins(heroes["genomes"], images, args.output_dir / "hero_twins.png")

    print("\nTEN HEROES, no limit")
    for twin, metrics in heroes["all_genomes"].items():
        fits = [g[twin]["r2"] for g in heroes["genomes"].values()]
        print(f" {twin}: R^2 {min(fits):.3f} to {max(fits):.3f}, median {np.median(fits):.3f}")
        for m, c in metrics.items():
            print(_line(m, c))
    print("\nTHREE OBJECTS, no limit")
    for name, g in result["objects"]["genomes"].items():
        print(f"  {name}: " + json.dumps({k: {q: round(v, 4) for q, v in g[k].items()} for k in ("evolved", *TWINS, "sparse_graph")}))
    for block, label in (("selectors", "SELECTORS"), ("random_networks", "RANDOM NETWORKS")):
        for entry in result[block]["by_limit"]:
            if entry["r2_min"] not in (None, R2_MIN):
                continue
            print(f"\n{label}, R^2 limit {entry['r2_min']}")
            for arm, metrics in entry["arms"].items():
                for m, c in metrics.items():
                    print(_line(f"{arm} {m} ({c['genomes_included']} genomes)", c))
                runs = entry["without_failed_edits"]["runs"].get(arm)
                if runs and runs["num_not_learned"]:
                    print(f"  {arm}: the edit is known to have failed in {runs['num_not_learned']} of {runs['num_runs']} runs ({runs['num_unknown']} cannot be told); without them")
                    for m, c in entry["without_failed_edits"].get("arms", {}).get(arm, {}).items():
                        print(_line(f"{arm} {m} ({c['genomes_included']} genomes)", c))
    print("\nTWIN NOVEL-MAP FRACTION BY FIT")
    for b in result["fit_dependence"]["by_range"]:
        print(f"  R^2 from {b['r2_from']} to below {b['r2_below']}: {b['mean_novel_map_fraction']:.3f} ({b['n_twins']} twins)")
    w = result["fit_dependence"]["within_image"]
    print(f"  same image: {w['slope_per_decade']:+.3f} (SE {w['se']:.3f}) per tenfold increase of 1 - R^2")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

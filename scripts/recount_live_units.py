r"""Recount the live-unit novel-map fractions and the inactive column sweeps of stored genomes; no encoder, no training.

Two fields of the stored audits need the genomes to be corrected:

* ``novel_map_fraction_active`` counted novel maps and live units with different thresholds, so that it could exceed
  one. Here both parts use the variance threshold of ``extract_layer_maps_and_pca``.
* ``col_sweep_straightness`` averages over all sweeps, also over those that move no pixel, whose number was not stored.
  With $S$ sweeps, $A$ of them active, the stored mean $\bar s$ and $k$ inactive sweeps whose frames are not
  bit-identical, the mean over the active sweeps lies in $[(S \bar s - k)/A,\ S \bar s / A]$; it is exact for $k = 0$.

Sources, each skipped if its folder is absent: the Picbreeder positive control (its units hold the genomes), the
human-bred control (``sample.json``), the selector audit (winner pools), and the selection-versus-growth factorial, whose
later runs store every audited genome; in the first run the two random cells are drawn again from their seeds and an
evolved genome is found only if it is in the last checkpoint. Twins were not stored and cannot be recounted. ``reproduced`` counts the graphs whose novel-map count over
all units equals the stored one; a graph that is not reproduced is not the audited one.

The script writes nothing unless ``--output`` names a new file, which then holds one row per graph and no genome.
Two threads need 0.2 to 0.5 s per graph with the sweeps and about 0.1 s with ``--no-sweeps``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.config import CPPNConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker  # noqa: E402
from efe_picbreeder.diagnostics.layerize import (  # noqa: E402
    LayerizedCPPN,
    extract_layer_maps_and_pca,
    sample_layer_column_specs,
    sweep_activity,
    sweep_layer_column,
)
from efe_picbreeder.diagnostics.selection_growth_factorial import matched_num_conns, random_sparse_dag  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer, render_is_fp32_determined  # noqa: E402

RENDER_SIZE, NUM_SWEEPS = 112, 16  # of every stored run read here
SWEEP_DELTAS = (-1.5, 1.5, 17)  # first and last offset, number of frames
CONTROL_SWEEP_SEED = 1000
# (source, group, name, genome, CPPN configuration, seed of the sweeps, stored metrics)
Item = tuple[str, str, str, Genome, CPPNConfig, int, dict[str, Any]]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def positive_control(folder: Path) -> Iterator[Item]:
    cfg = load_config(REPO_ROOT / "configs/picbreeder_exact_rff.yaml").cppn
    for path in sorted((folder / "units").glob("*/*.json")):
        rec = _json(path)
        if "genome" in rec and "failed" not in rec["audit"] and render_is_fp32_determined(rec["audit"]):
            yield "positive_control", rec["cell"], f"{path.parent.name}/{path.stem}", Genome.from_dict(rec["genome"]), cfg, CONTROL_SWEEP_SEED, rec["audit"]["evolved"]


def human_bred(folder: Path) -> Iterator[Item]:
    sample = _json(folder / "sample.json")
    cfg = CPPNConfig(**sample["settings"]["cppn"])
    for net in sample["networks"]:
        path = folder / "units" / f"{net['id']}.json"
        audits = _json(path)["audits"] if path.exists() else {}
        for arm, stored in audits.items():
            genomes = [net["genome"]] if arm == "network" else net[arm]
            for k, (raw, audit) in enumerate(zip(genomes, stored, strict=True)):
                if "failed" not in audit:
                    yield "human_bred", arm, f"{net['id']}/{k}", Genome.from_dict(raw), cfg, CONTROL_SWEEP_SEED, audit


def selector(folder: Path) -> Iterator[Item]:
    cfg = load_config(REPO_ROOT / "configs/default_rff_dinov2.yaml").cppn
    for arm, records in _json(folder / "summary.json")["records"].items():
        for r in records:
            pool = _json(folder / "runs" / f"{arm}_seed{r['seed']}" / "winner_pool.json")["pool"]
            raw = next((e["genome"] for e in pool if int(e["genome"]["genome_id"]) == int(r["audit"]["genome_id"])), None)
            if raw is not None and render_is_fp32_determined(r["audit"]):
                yield "selector", arm, f"seed{r['seed']}/{r['rank']}", Genome.from_dict(raw), cfg, 1000 + int(r["seed"]), r["audit"]["evolved"]


def random_cell(cell: str, seed: int, cells: dict[str, Any], cfg: CPPNConfig, protocol: dict[str, Any]) -> list[Genome]:
    """The graphs of a random cell of the factorial, drawn again as ``run_selection_growth_factorial.py`` draws them."""
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed * 104_729 + (5 if cell == "R-CONSTRUCT" else 6))
    if cell == "R-CONSTRUCT":
        sizes = [(int(protocol["n_hidden"]), int(protocol["n_conns"]))] * int(protocol["genomes_per_cell"])
    else:
        sizes = [(int(a["num_hidden_nodes"]), int(a["num_enabled_conns"])) for src in ("G-EFE", "G-FG", "G-DRIFT") if src in cells for a in cells[src]["audits"]]
    return [random_sparse_dag(cfg, tracker, rng, num_hidden=h, num_conns=matched_num_conns(h, e, cfg.num_outputs)) for h, e in sizes]


def factorial_config(summary: dict[str, Any]) -> CPPNConfig:
    cfg = load_config(REPO_ROOT / "configs/default_rff_dinov2.yaml").cppn
    cfg.color_mode = summary["protocol"].get("color_mode", cfg.color_mode)
    return cfg


def factorial_genomes(folder: Path, summary: dict[str, Any], seed: str, cell: str, cfg: CPPNConfig) -> list[Genome | None]:
    """The audited genomes of one cell and seed in the order of their audits; ``None`` for one that no file holds."""
    cells = summary["records"][seed]
    audits = cells[cell]["audits"]
    if all("genome" in a for a in audits):
        return [Genome.from_dict(a["genome"]) for a in audits]
    if cell.startswith("R-"):
        return [*random_cell(cell, int(seed), cells, cfg, summary["protocol"])]
    checkpoint = sorted((folder / "runs" / f"{cell}_seed{seed}" / "checkpoints").glob("*.pt"))[-1]
    population = {int(g["genome_id"]): g for g in torch.load(checkpoint, map_location="cpu", weights_only=False)["population"]}
    return [Genome.from_dict(population[a["genome_id"]]) if a["genome_id"] in population else None for a in audits]


def factorial(folder: Path) -> Iterator[Item]:
    summary = _json(folder / "summary.json")
    cfg = factorial_config(summary)
    for seed, cells in summary["records"].items():
        for cell, rec in cells.items():
            genomes = factorial_genomes(folder, summary, seed, cell, cfg)
            for k, (genome, audit) in enumerate(zip(genomes, rec["audits"], strict=True)):
                if genome is not None and render_is_fp32_determined(audit):
                    yield "factorial", cell, f"seed{seed}/{k}", genome, cfg, 1000 + int(seed), audit["evolved"]


@torch.no_grad()
def recount(genome: Genome, cfg: CPPNConfig, sweep_seed: int, stored: dict[str, Any], *, render_size: int = RENDER_SIZE, sweeps: bool = True) -> dict[str, Any]:
    """Live-unit fraction and active sweeps of one genome beside the stored values."""
    renderer = CPPNRenderer(CPPNConfig(**{**cfg.__dict__, "render_size": render_size}), device="cpu")
    model = LayerizedCPPN(canonicalize_for_renderer(genome), renderer)
    maps = extract_layer_maps_and_pca(model, renderer, corr_threshold=0.98)
    row = {
        "stored_fraction": float(stored.get("novel_map_fraction_active", math.nan)), "fraction": maps.novel_map_fraction_active,
        "novel_live_maps": maps.num_novel_live_maps, "live_units": maps.num_active_hidden_neurons,
        "reproduced": math.isclose(maps.novel_map_fraction, float(stored["novel_map_fraction"]), abs_tol=1e-9),
    }
    if not sweeps:
        return row
    base = model(render_size=render_size)[0].cpu()  # (3, H, W)
    deltas = torch.linspace(*SWEEP_DELTAS)
    active = moved_by_rounding = 0
    for layer, col, u in sample_layer_column_specs(model.layer_widths, num_sweeps=NUM_SWEEPS, seed=sweep_seed):
        if sweep_activity(sweep_layer_column(model, layer, col, u, deltas[[0, -1]], render_size=render_size), base)[1]:
            active += 1  # the end frames decide most sweeps
            continue
        frames = sweep_layer_column(model, layer, col, u, deltas, render_size=render_size)  # (S, 3, H, W)
        if sweep_activity(frames, base)[1]:
            active += 1
        else:
            moved_by_rounding += not bool((frames == base).all())
    total = NUM_SWEEPS * float(stored["col_sweep_straightness"])
    return {**row, "num_active_sweeps": active, "inactive_not_identical": moved_by_rounding,
            "active_straightness_low": (total - moved_by_rounding) / active if active else math.nan,
            "active_straightness_high": total / active if active else math.nan}


def _mean(values: Sequence[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else math.nan


def report(rows: Sequence[dict[str, Any]]) -> list[str]:
    """One line per source and group."""
    lines = []
    for source, group in dict.fromkeys((r["source"], r["group"]) for r in rows):
        part = [r for r in rows if (r["source"], r["group"]) == (source, group)]
        kept = [r["stored_fraction"] for r in part if math.isfinite(r["stored_fraction"])]
        changed = [r for r in part if math.isfinite(r["stored_fraction"]) and not math.isclose(r["fraction"], r["stored_fraction"], abs_tol=1e-9)]
        before = f"changed in {len(changed)}, largest stored {max(kept):.3f}, mean {_mean(kept):.4f} stored" if kept else "not stored"
        text = (f"{source} {group}: {len(part)} graphs, {sum(r['reproduced'] for r in part)} reproduced; live-unit fraction {before}, "
                f"{_mean([r['fraction'] for r in part]):.4f} recounted")
        if "num_active_sweeps" in part[0]:
            inactive = 1.0 - _mean([r["num_active_sweeps"] for r in part]) / NUM_SWEEPS
            low, high = (_mean([r[f"active_straightness_{end}"] for r in part]) for end in ("low", "high"))
            text += f"; inactive sweeps {100.0 * inactive:.1f}%, straightness over active sweeps {low:.4f} to {high:.4f}"
        lines.append(text)
    return lines


SOURCES = {"positive_control": (positive_control, "outputs/paper1/picbreeder_positive_control"),
           "human_bred": (human_bred, "outputs/paper1/human_bred_control"),
           "selector": (selector, "outputs/paper1/selector_ablated_ufr_dense_v2"),
           "factorial": (factorial, "outputs/paper1/selection_growth_factorial")}


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    p.add_argument("--root", type=str, default=str(REPO_ROOT), help="Folder that holds outputs/paper1.")
    p.add_argument("--no-sweeps", action="store_true", help="Leave the column sweeps out.")
    p.add_argument("--limit", type=int, default=0, help="Read only this many graphs per source.")
    p.add_argument("--num-threads", type=int, default=2)
    p.add_argument("--output", type=str, default=None, help="New JSON file for the rows; an existing file is refused.")
    args = p.parse_args(argv)
    torch.set_num_threads(int(args.num_threads))
    if args.output and Path(args.output).exists():
        raise SystemExit(f"{args.output} exists; choose another file")

    rows: list[dict[str, Any]] = []
    for source in args.sources:
        read, folder = SOURCES[source]
        path = Path(args.root) / folder
        if not path.exists():
            print(f"{source}: {path} is absent, skipped", flush=True)
            continue
        t0, count = time.perf_counter(), 0
        for src, group, name, genome, cfg, sweep_seed, stored in read(path):
            if args.limit and count == args.limit:
                break
            rows.append({"source": src, "group": group, "name": name, **recount(genome, cfg, sweep_seed, stored, sweeps=not args.no_sweeps)})
            count += 1
        print(f"{source}: {count} graphs in {time.perf_counter() - t0:.1f} s", flush=True)
    print("\n".join(report(rows)))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Redraw Paper 1 figures from completed run outputs, without rerunning any search.

Two figures can be redrawn:

* ``ablation``: the Table 1 trajectory figure, ``<output-dir>/figures/ablation_curves.png``,
  from the run folders under ``<output-dir>/runs`` and the seeds, generations and regimes
  recorded in ``<output-dir>/summary.json``.
* ``semantic-gallery``: the three-regime peak-archive gallery,
  ``<output-dir>/three_regimes_gallery.png``, from the cached per-seed records and genomes
  under ``<output-dir>/per_seed``.

Only the PNG is rewritten; ``summary.json``, ``summary.csv`` and every other output are
left as they are. Rendering the gallery evaluates the saved CPPN genomes once on the CPU.

Usage::

    python scripts/replot_paper1_figures.py ablation --output-dir outputs/paper1/ablations_10seed
    python scripts/replot_paper1_figures.py semantic-gallery --output-dir outputs/paper1/semantic_emergence_10seed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else REPO_ROOT / path


def replot_ablation(output_dir: Path) -> Path:
    """Redraw ``figures/ablation_curves.png`` of a completed ``run_ablations.py`` output folder."""
    import run_ablations

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in summary["budget"]["seeds"]]
    generations = int(summary["budget"]["generations"])
    regimes = list(summary["aggregated"].keys())
    curves, evals, active = run_ablations.load_ablation_runs_for_plot(
        output_dir / "runs", regimes=regimes, seeds=seeds, generations=generations
    )
    save_path = output_dir / "figures" / "ablation_curves.png"
    return run_ablations.save_ablation_curves(
        per_regime_curves=curves,
        per_regime_eval=evals,
        save_path=save_path,
        seeds=seeds,
        generations=generations,
        active_regimes=active,
    )


def replot_semantic_gallery(output_dir: Path) -> Path:
    """Redraw ``three_regimes_gallery.png`` of a completed multi-seed ``run_semantic_emergence.py`` folder."""
    import torch

    import run_semantic_emergence as rse
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    config = summary["config"]
    seeds = [int(s) for s in config["seeds"]]
    per_seed_records: dict[int, dict[str, dict]] = {s: {} for s in seeds}
    per_seed_genomes: dict[int, dict[str, dict]] = {s: {} for s in seeds}
    cache_dir = output_dir / "per_seed"
    for seed in seeds:
        for regime in rse.REGIME_ORDER:
            json_path = cache_dir / f"seed_{seed}_{regime}.json"
            pt_path = cache_dir / f"seed_{seed}_{regime}_genomes.pt"
            if not json_path.exists() or not pt_path.exists():
                raise FileNotFoundError(f"missing cached result for seed {seed}, regime {regime} in {cache_dir}")
            per_seed_records[seed][regime] = json.loads(json_path.read_text(encoding="utf-8"))
            per_seed_genomes[seed][regime] = rse._deserialize_saved_genomes(
                safe_load_checkpoint(pt_path, map_location="cpu")
            )
    save_path = output_dir / "three_regimes_gallery.png"
    with torch.no_grad():
        rse.save_multiseed_three_regimes_gallery(
            per_seed_records=per_seed_records,
            per_seed_genomes=per_seed_genomes,
            seeds=seeds,
            device=torch.device("cpu"),
            save_path=save_path,
            render_size=int(config.get("gallery_render_size", 384)),
            generations=int(config["generations"]),
        )
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=["ablation", "semantic-gallery"])
    parser.add_argument("--output-dir", required=True, help="completed output folder of the experiment")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(max(1, args.num_threads))
    output_dir = _resolve(args.output_dir)
    if args.figure == "ablation":
        path = replot_ablation(output_dir)
    else:
        path = replot_semantic_gallery(output_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

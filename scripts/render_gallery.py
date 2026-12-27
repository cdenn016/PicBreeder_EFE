"""CLI for running the EFE-Picbreeder Hero Run and rendering high-resolution gallery artifacts.

Examples:
    # Run the 200-generation HSV Hero Run and generate all gallery artifacts:
    python scripts/render_gallery.py --run-hero --run-dir outputs/paper1/hero_run

    # Re-render high-res gallery artifacts from any existing run directory:
    python scripts/render_gallery.py --run-dir outputs/paper1/hero_run --render-size 512
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config, resolve_device
from efe_picbreeder.diagnostics.gallery import (
    WinnerArchiveCollector,
    load_run_genomes,
    render_evolution_timelapse,
    render_phylogeny_tree,
    render_stepping_stones_poster,
    trace_best_phylogenetic_chain,
)
from efe_picbreeder.engine import EvolutionRunner

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EFE-Picbreeder Hero Run and/or render high-res gallery visuals."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="outputs/paper1/hero_run",
        help="Target run directory (contains config.json, winner_archive.pt / checkpoints).",
    )
    parser.add_argument(
        "--run-hero",
        action="store_true",
        help="Execute the 200-generation full_rff_blr HSV Hero Run before rendering.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_rff_dinov2.yaml",
        help="Base YAML config for --run-hero.",
    )
    parser.add_argument("--generations", type=int, default=200, help="Hero run generations.")
    parser.add_argument("--pop-size", type=int, default=48, help="Hero run population size.")
    parser.add_argument("--num-parents", type=int, default=12, help="Hero run selected winners M.")
    parser.add_argument("--render-size-evol", type=int, default=112, help="Evolution render size.")
    parser.add_argument(
        "--color-mode",
        type=str,
        default="hsv",
        choices=["hsv", "rgb", "picbreeder_hsv"],
        help="CPPN color mode.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Hero run random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', 'cuda').")

    # Gallery rendering options
    parser.add_argument("--render-size", type=int, default=512, help="High-res stepping-stone panel size.")
    parser.add_argument("--num-stones", type=int, default=10, help="Number of stepping-stone panels.")
    parser.add_argument("--thumb-size", type=int, default=128, help="Phylogeny tree embedded thumbnail size.")
    parser.add_argument("--max-thumbs", type=int, default=16, help="Max embedded thumbnails in phylogeny tree.")
    parser.add_argument("--timelapse-size", type=int, default=256, help="Timelapse GIF frame resolution.")
    parser.add_argument("--fps", type=int, default=10, help="Timelapse GIF frames per second.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip rendering evolution_timelapse.gif.")
    return parser.parse_args()


def _load_metrics_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run_hero_evolution(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    """Execute the 200-generation HSV full_rff_blr Hero Run with full winner genome archiving."""
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path

    cfg = load_config(cfg_path)
    cfg.evolution.generations = args.generations
    cfg.evolution.pop_size = args.pop_size
    cfg.evolution.seed = args.seed
    cfg.evolution.device = args.device

    cfg.cppn.color_mode = args.color_mode
    cfg.cppn.render_size = args.render_size_evol

    cfg.selection.num_parents = args.num_parents

    cfg.diagnostics.exp_name = "hero_full_rff_blr_hsv"
    cfg.diagnostics.grid_interval = 25
    cfg.diagnostics.checkpoint_interval = 50

    collector = WinnerArchiveCollector()
    runner = EvolutionRunner(cfg, run_dir=run_dir)
    print(
        f"[Hero Run] Starting {cfg.evolution.generations} gens | observer={cfg.observer.kind} "
        f"| color={cfg.cppn.color_mode} | pop={cfg.evolution.pop_size} | M={cfg.selection.num_parents} "
        f"| size={cfg.cppn.render_size} | seed={cfg.evolution.seed} | device={runner.device}"
    )
    t0 = time.perf_counter()
    result = runner.run(verbose=True, on_generation_end=collector)
    elapsed_s = time.perf_counter() - t0

    archive_path = collector.save(run_dir / "winner_archive.pt")
    print(
        f"[Hero Run] Completed in {elapsed_s:.1f}s. Saved {len(collector.records)} winner genomes -> {archive_path}"
    )
    result["elapsed_s"] = elapsed_s
    return result


def render_all_gallery_artifacts(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    """Render stepping-stone 512x512 poster, phylogeny tree, timelapse GIF, and hero_summary.json."""
    device = resolve_device(args.device)
    cppn_cfg, records, cfg_dict = load_run_genomes(run_dir)
    if not records:
        raise RuntimeError(f"No genomes found in {run_dir} (checked winner_archive.pt and checkpoints/).")

    t_gallery0 = time.perf_counter()
    sampled_stones, full_chain = trace_best_phylogenetic_chain(records, num_stones=args.num_stones)
    full_chain_ids = [r.genome_id for r in full_chain]

    color_label = cppn_cfg.color_mode.upper()
    ev_cfg = cfg_dict.get("evolution", {})
    sel_cfg = cfg_dict.get("selection", {})
    obs_cfg = cfg_dict.get("observer", {})
    run_meta_str = (
        f"{obs_cfg.get('kind', 'rff_blr')} ({color_label})  ·  "
        f"pop={ev_cfg.get('pop_size', '?')}, M={sel_cfg.get('num_parents', '?')}, "
        f"seed={ev_cfg.get('seed', '?')}"
    )

    # 1. High-Res Stepping-Stone Poster (512x512)
    poster_path = run_dir / "hero_stepping_stones_512.png"
    t0 = time.perf_counter()
    render_stepping_stones_poster(
        chain_records=sampled_stones,
        cppn_cfg=cppn_cfg,
        save_path=poster_path,
        render_size=args.render_size,
        device=device,
        subtitle=(
            f"{run_meta_str}  ·  "
            f"Chain length: {len(full_chain)} gens  ·  "
            f"N={sampled_stones[0].num_nodes}→{sampled_stones[-1].num_nodes} nodes, "
            f"E={sampled_stones[0].num_conns}→{sampled_stones[-1].num_conns} edges"
        ),
    )
    print(f"[Gallery] Saved {poster_path} ({time.perf_counter() - t0:.1f}s)")

    # 2. Picbreeder Phylogenetic Tree with Embedded Thumbnails
    tree_path = run_dir / "phylogeny_tree.png"
    t0 = time.perf_counter()
    render_phylogeny_tree(
        records=records,
        cppn_cfg=cppn_cfg,
        save_path=tree_path,
        hero_chain_ids=full_chain_ids,
        thumb_size=args.thumb_size,
        max_thumbs=args.max_thumbs,
        device=device,
        subtitle=f"{run_meta_str}  ·  Orange backbone = traced hero stepping-stone lineage",
    )
    print(f"[Gallery] Saved {tree_path} ({time.perf_counter() - t0:.1f}s)")

    # 3. Evolution Timelapse GIF (256x256)
    gif_path = run_dir / "evolution_timelapse.gif"
    if not args.skip_gif:
        t0 = time.perf_counter()
        render_evolution_timelapse(
            records=records,
            cppn_cfg=cppn_cfg,
            save_path=gif_path,
            frame_size=args.timelapse_size,
            fps=args.fps,
            device=device,
        )
        print(f"[Gallery] Saved {gif_path} ({time.perf_counter() - t0:.1f}s)")

    # 4. Assemble hero_summary.json
    metrics = _load_metrics_jsonl(run_dir / "metrics.jsonl")
    first_m = metrics[0] if metrics else {}
    final_m = metrics[-1] if metrics else {}

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "config_summary": {
            "observer": obs_cfg.get("kind", "rff_blr"),
            "encoder": cfg_dict.get("encoder", {}).get("model_name", "facebook/dinov2-small"),
            "color_mode": cppn_cfg.color_mode,
            "pop_size": ev_cfg.get("pop_size"),
            "num_parents": sel_cfg.get("num_parents"),
            "render_size_evolution": cppn_cfg.render_size,
            "seed": ev_cfg.get("seed"),
            "generations": len(metrics) if metrics else ev_cfg.get("generations"),
        },
        "evolution_metrics": {
            "wall_time_s": final_m.get("wall_time_s"),
            "initial_mean_nodes": first_m.get("mean_nodes"),
            "final_mean_nodes": final_m.get("mean_nodes"),
            "final_max_nodes": final_m.get("max_nodes"),
            "initial_mean_conns": first_m.get("mean_conns"),
            "final_mean_conns": final_m.get("mean_conns"),
            "final_max_conns": final_m.get("max_conns"),
            "final_mean_depth": final_m.get("mean_depth"),
            "final_effective_rank": final_m.get("effective_rank"),
            "final_koleo_entropy": final_m.get("koleo_entropy"),
            "final_pairwise_cos_dist": final_m.get("pairwise_cos_dist"),
            "final_revisit_rate": final_m.get("revisit_rate"),
            "mean_revisit_rate": (
                sum(float(m.get("revisit_rate", 0.0)) for m in metrics) / len(metrics)
                if metrics
                else None
            ),
            "final_bald_mean": final_m.get("bald_mean"),
            "final_bald_max": final_m.get("bald_max"),
            "final_active_species": final_m.get("active_species"),
            "total_archived_winners": len(records),
        },
        "hero_phylogenetic_chain": {
            "full_chain_length": len(full_chain),
            "start_gen": full_chain[0].gen,
            "end_gen": full_chain[-1].gen,
            "start_nodes": full_chain[0].num_nodes,
            "end_nodes": full_chain[-1].num_nodes,
            "start_conns": full_chain[0].num_conns,
            "end_conns": full_chain[-1].num_conns,
            "sampled_stones": [
                {
                    "gen": r.gen,
                    "genome_id": r.genome_id,
                    "num_nodes": r.num_nodes,
                    "num_conns": r.num_conns,
                    "bald_score": round(r.bald_score, 4),
                    "epistemic": round(r.epistemic, 4),
                }
                for r in sampled_stones
            ],
        },
        "artifacts": {
            "stepping_stones_poster": str(poster_path),
            "phylogeny_tree": str(tree_path),
            "evolution_timelapse": str(gif_path) if (not args.skip_gif or gif_path.exists()) else None,
            "winner_archive": str(run_dir / "winner_archive.pt"),
            "summary_dashboard": str(run_dir / "plots" / "summary.png"),
        },
        "gallery_render_time_s": round(time.perf_counter() - t_gallery0, 2),
    }

    summary_path = run_dir / "hero_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Gallery] Saved {summary_path}")
    return summary


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = REPO_ROOT / run_dir

    if args.run_hero:
        run_hero_evolution(args, run_dir)

    render_all_gallery_artifacts(args, run_dir)


if __name__ == "__main__":
    main()

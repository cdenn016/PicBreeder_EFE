"""CLI runner for Phase 10: EoT-Hardened Semantic EFE + Multi-Niche Branching Archive.

Example:
    python scripts/run_branching_efe.py \
        --generations 120 --render-size 112 --pop-size 48 --num-parents 12 \
        --seed 42 --output-dir outputs/paper1/phase10_branching
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config
from efe_picbreeder.engine.branching_archive import BranchingEvolutionRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EoT-Hardened Semantic EFE with Multi-Niche Picbreeder Branching Archive."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/semantic_branching_efe.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--generations", type=int, default=None, help="Number of generations.")
    parser.add_argument("--render-size", type=int, default=None, help="Evolution render resolution.")
    parser.add_argument("--pop-size", type=int, default=None, help="Population size B.")
    parser.add_argument("--num-parents", type=int, default=None, help="Number of Boltzmann parents M.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    parser.add_argument("--device", type=str, default=None, help="Device ('auto', 'cpu', 'cuda').")
    parser.add_argument(
        "--clip-model",
        type=str,
        default=None,
        help="Optional CLIP model name override (e.g. 'openai/clip-vit-base-patch16').",
    )
    parser.add_argument("--lambda-prag", type=float, default=None, help="Pragmatic prior weight.")
    parser.add_argument("--gamma-amb", type=float, default=None, help="EoT ambiguity variance penalty.")
    parser.add_argument("--tau", type=float, default=None, help="Log-sum-exp inverse temperature.")
    parser.add_argument("--jitter-views", type=int, default=None, help="Number of spatial jitter views.")
    parser.add_argument("--branch-interval", type=int, default=None, help="Generations between niche branching.")
    parser.add_argument("--branch-inject-count", type=int, default=None, help="Stepping-stone parents injected per branch.")
    parser.add_argument("--epistemic-kernel", choices=("rff", "exact"), default=None,
                        help="Epistemic term from random features (stored runs) or from the exact kernel, whose memory grows with the "
                             "square of the number of winners (observer.epistemic_kernel).")
    parser.add_argument("--bar-elite-copies", action="store_true",
                        help="Keep the unmutated copies that NEAT carries forward from being selected again (stored runs: selectable).")
    parser.add_argument("--tile-size", type=int, default=None, help="Showcase grid tile resolution (default 512).")
    parser.add_argument("--threads", type=int, default=None, help="Optional PyTorch CPU thread count.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in output-dir.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-generation progress logs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.threads is not None and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    cfg = load_config(args.config)

    if args.generations is not None:
        cfg.evolution.generations = int(args.generations)
    if args.render_size is not None:
        cfg.cppn.render_size = int(args.render_size)
    if args.pop_size is not None:
        cfg.evolution.pop_size = int(args.pop_size)
    if args.num_parents is not None:
        cfg.selection.num_parents = int(args.num_parents)
    if args.seed is not None:
        cfg.evolution.seed = int(args.seed)
    if args.device is not None:
        cfg.evolution.device = str(args.device)
    if args.clip_model is not None:
        clip_override = str(args.clip_model).strip()
        if "+" in cfg.encoder.model_name:
            dino_part = cfg.encoder.model_name.split("+", 1)[0].strip()
            cfg.encoder.model_name = f"{dino_part}+{clip_override}"
        else:
            cfg.encoder.model_name = f"facebook/dinov2-small+{clip_override}"
    if args.lambda_prag is not None:
        cfg.observer.lambda_prag = float(args.lambda_prag)
    if args.gamma_amb is not None:
        cfg.observer.gamma_amb = float(args.gamma_amb)
    if args.tau is not None:
        cfg.observer.tau = float(args.tau)
    if args.epistemic_kernel is not None:
        cfg.observer.epistemic_kernel = str(args.epistemic_kernel)
    if args.jitter_views is not None:
        cfg.encoder.jitter_views = int(args.jitter_views)
    if args.branch_interval is not None:
        cfg.branching.branch_interval = int(args.branch_interval)
    if args.branch_inject_count is not None:
        cfg.branching.branch_inject_count = int(args.branch_inject_count)
    if args.tile_size is not None:
        cfg.branching.showcase_tile_size = int(args.tile_size)

    output_dir = Path(args.output_dir) if args.output_dir is not None else Path(cfg.diagnostics.output_dir)

    runner = BranchingEvolutionRunner(
        cfg=cfg,
        output_dir=output_dir,
        lambda_prag=cfg.observer.lambda_prag,
        tau=cfg.observer.tau,
        gamma_amb=cfg.observer.gamma_amb,
        margin_threshold=cfg.branching.margin_threshold,
        elites_per_niche=cfg.branching.elites_per_niche,
        max_frontier_size=cfg.branching.max_frontier_size,
        branch_interval=cfg.branching.branch_interval,
        branch_inject_count=cfg.branching.branch_inject_count,
        branch_children_per_parent=cfg.branching.branch_children_per_parent,
        resume=bool(args.resume),
        bar_elite_copies=bool(args.bar_elite_copies),
    )

    summary = runner.run(
        verbose=not args.quiet,
        render_showcase=True,
        showcase_tile_size=cfg.branching.showcase_tile_size,
        showcase_max_items=cfg.branching.showcase_max_items,
    )

    arch = summary["archive_summary"]
    ws = summary["winner_stats"]
    ds = summary["diversity_stats"]
    cs = summary["complexity_stats"]
    print("\n=== Phase 10 Branching EoT Semantic EFE Complete ===")
    print(f"Output dir      : {summary['output_dir']}")
    print(f"Wall time       : {summary['total_wall_time_s']:.1f} s")
    print(f"Niches found    : {arch['num_niches']} ({arch['total_niche_elites']} elites, {arch['total_branches']} branch injections)")
    print(f"Concepts        : {', '.join(arch['discovered_concepts'][:12]) or '(none > threshold)'}")
    print(
        f"Winner EoT Marg : mean={ws['mean_eot_margin']:+.4f}, max={ws['max_eot_margin']:+.4f}, "
        f"pos={100.0 * ws['positive_margin_frac']:.1f}%"
    )
    print(
        f"Diversity       : DINOv2 eRank={ds['final_dino_erank']:.2f} (KoLeo={ds['final_dino_koleo']:.3f}) | "
        f"CLIP eRank={ds['final_clip_erank']:.2f} | Late Revisit={ds['mean_late_revisit_rate']:.4f}"
    )
    print(
        f"Complexity      : mean_nodes={cs['final_mean_nodes']:.1f} (max={cs['final_max_nodes']}), "
        f"mean_conns={cs['final_mean_conns']:.1f} (max={cs['final_max_conns']})"
    )
    print(f"Showcase image  : {summary['showcase_path']}")
    if args.bar_elite_copies:
        print(f"Elite copies    : {summary['elite_copies_barred_total']} barred from selection")


if __name__ == "__main__":
    main()

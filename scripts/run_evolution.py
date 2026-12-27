"""CLI entry point to run EFE-Picbreeder evolution from any YAML configuration.

Example:
    python scripts/run_evolution.py --config configs/default_rff_dinov2.yaml --seed 0 --generations 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import load_config
from efe_picbreeder.engine import EvolutionRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EFE-Picbreeder evolutionary experiment.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_rff_dinov2.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--generations", type=int, default=None, help="Override number of generations.")
    parser.add_argument("--pop-size", type=int, default=None, help="Override population size.")
    parser.add_argument("--device", type=str, default=None, help="Override device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--output-dir", type=str, default=None, help="Override root output directory.")
    parser.add_argument("--exp-name", type=str, default=None, help="Override experiment name.")
    parser.add_argument("--grid-interval", type=int, default=None, help="Override image grid save cadence.")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Override checkpoint save cadence.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-generation console output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))

    if args.seed is not None:
        cfg.evolution.seed = args.seed
    if args.generations is not None:
        cfg.evolution.generations = args.generations
    if args.pop_size is not None:
        cfg.evolution.pop_size = args.pop_size
    if args.device is not None:
        cfg.evolution.device = args.device
    if args.output_dir is not None:
        cfg.diagnostics.output_dir = args.output_dir
    if args.exp_name is not None:
        cfg.diagnostics.exp_name = args.exp_name
    if args.grid_interval is not None:
        cfg.diagnostics.grid_interval = args.grid_interval
    if args.checkpoint_interval is not None:
        cfg.diagnostics.checkpoint_interval = args.checkpoint_interval

    runner = EvolutionRunner(cfg)
    result = runner.run(verbose=not args.quiet)
    final = result["final_metrics"]
    print(
        f"\nFinished {result['generations']} generations -> {result['run_dir']}\n"
        f"  Final BALD mean={final.get('bald_mean', 0.0):.4f}, "
        f"erank={final.get('effective_rank', 0.0):.2f}, "
        f"koleo={final.get('koleo_entropy', 0.0):.4f}, "
        f"revisit={final.get('revisit_rate', 0.0):.3f}, "
        f"mean_nodes={final.get('mean_nodes', 0.0):.2f}"
    )


if __name__ == "__main__":
    main()

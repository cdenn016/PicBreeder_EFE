"""Redraw the Paper 3 figures from stored run summaries, without rerunning any experiment.

Each subcommand reads a completed run's ``summary.json`` and calls the same figure function the run
script uses, so a change to a figure function can be applied to an existing run. Figures are written to
``--output-dir`` (default: ``figures_replot/`` inside the run folder), so the run's own figure is kept.

Usage::

    python llm_efe_picbreeder/scripts/replot_paper3_figures.py suite-a --run-dir llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b
    python llm_efe_picbreeder/scripts/replot_paper3_figures.py suite-b-gemma2 --run-dir llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma2_2b
    python llm_efe_picbreeder/scripts/replot_paper3_figures.py suite-b-gemma3 --run-dir llm_efe_picbreeder/outputs/paper3/p3_suite_b_gemma3_1b
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PKG_ROOT / "src"))
sys.path.insert(0, str(SCRIPT_DIR))


def nan_for_none(obj: Any) -> Any:
    """Undo the JSON writers' mapping of non-finite floats to ``null`` so figure code sees NaN."""
    if obj is None:
        return math.nan
    if isinstance(obj, dict):
        return {k: nan_for_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [nan_for_none(v) for v in obj]
    return obj


def load_summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"No summary.json in {run_dir}")
    return nan_for_none(json.loads(path.read_text(encoding="utf-8")))


def suite_a_title(summary: dict[str, Any]) -> str:
    """The title the run script draws: model, hook layer, SAE and seed count."""
    model = summary["model"]
    n = len(summary["seeds"])
    layer = int(summary["phase0_artifact"]["hook_layer"]) if isinstance(summary.get("phase0_artifact"), dict) else int(
        summary.get("hook_layer", model.get("hook_layer", 0))
    )
    return f"Paper 3 Suite A ({model['display_name']} L{layer} + {model['sae_label']}, n={n} seeds, ddof=1)"


def replot_suite_a(run_dir: Path, out_dir: Path) -> Path:
    from llm_efe_picbreeder.grafting.p3_suite_a_protocol import make_suite_a_figure

    s = load_summary(run_dir)
    out = out_dir / Path(str(s["figure_path"]).replace("\\", "/")).name
    make_suite_a_figure(s["arm_aggregates"], s["cross_family_generation_audit"], out, title=suite_a_title(s))
    return out


def replot_suite_b_gemma2(run_dir: Path, out_dir: Path) -> Path:
    import run_p3_suite_b_gemma2 as g2

    s = load_summary(run_dir)
    out = out_dir / "p3_suite_b_gemma2.png"
    g2.generate_suite_b_figure(out, s["aggregate"], s["step_t6_generation_audit"])
    return out


def replot_suite_b_gemma3(run_dir: Path, out_dir: Path) -> Path:
    import run_p3_suite_b_gemma3 as g3

    s = load_summary(run_dir)
    out = out_dir / "p3_suite_b_gemma3.png"
    g3.make_suite_b_figure(
        s["suite_b1_aggregates"], s["suite_b2_aggregates"], s["cross_family_generation_audit"], out,
        n_seeds=len(s["seeds"]),
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("figure", choices=("suite-a", "suite-b-gemma2", "suite-b-gemma3"))
    p.add_argument("--run-dir", type=Path, required=True, help="Completed run folder holding summary.json.")
    p.add_argument("--output-dir", type=Path, default=None, help="Default: <run-dir>/figures_replot.")
    p.add_argument("--num-threads", type=int, default=2)
    args = p.parse_args(argv)

    import torch

    torch.set_num_threads(max(1, int(args.num_threads)))
    out_dir = args.output_dir or (args.run_dir / "figures_replot")
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = {"suite-a": replot_suite_a, "suite-b-gemma2": replot_suite_b_gemma2, "suite-b-gemma3": replot_suite_b_gemma3}[args.figure]
    print(f"wrote {fn(args.run_dir, out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

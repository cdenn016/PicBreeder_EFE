r"""Figure 1 of the editing paper: change against gain, with the confined edit on atoms chosen both ways.

Drawn from the stored units of ``p4_equal_gain`` (atoms by activation, the unconfined edit, LoRA) and of
``p4_equal_gain_attribution`` (atoms by the gradient, experiment E1). Nothing is trained and no value is new: the two
ratios at equal gain are those of the second reading of each study.

Usage: python make_editing_figure.py --out <file.png> [--data-root <checkout that holds the result folders>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
for _p in (SCRIPTS, SCRIPTS.parent / "src", SCRIPTS.parents[1] / "src", SCRIPTS.parents[1] / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_p4_equal_gain as base  # noqa: E402
import run_p4_equal_gain as run  # noqa: E402
from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

GRADIENT_ARM, GRADIENT_COLOR = "span64_attr", "#7b4ab8"
CONFIGS = SCRIPTS.parent / "configs"


def _cfg(name: str, data_root: Path | None) -> dict[str, Any]:
    cfg = run.load_config(CONFIGS / name)
    if data_root is not None:
        cfg["experiment"]["data_root"] = str(data_root.resolve())
    return cfg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None)
    args = ap.parse_args(argv)

    curves: dict[str, dict[base.Key, base.Curve]] = {}
    models = []
    seed0 = None
    for model in base.MODELS:
        stored = _cfg(f"p4_equal_gain_{model}.yaml", args.data_root)
        gradient = _cfg(f"p4_equal_gain_attribution_{model}.yaml", args.data_root)
        models.append(base.model_tag(stored))
        seed0 = int(stored["equal_gain"]["registered_split_seed"])
        for cfg, arms in ((stored, ["span64", "free_r4", "routed_lora_r4"]), (gradient, [GRADIENT_ARM])):
            rows, absent = base.load_units(cfg, core._resolve_data_path(cfg, cfg["experiment"]["output_root"]), arms=arms)
            if absent:
                raise SystemExit(f"units missing or stale: {absent[:5]}")
            for u, r in rows.items():
                if u.kind == "train":
                    curves.setdefault(u.arm, {})[(model, u.seed, u.suite, u.step)] = base.curve_of(r)

    first = base.second_reading(curves, "free_r4", "span64", base.MODELS)
    second = base.second_reading(curves, "free_r4", GRADIENT_ARM, base.MODELS)
    for label, reading in (("activation", first), ("gradient", second)):
        r = reading["equal_gain"]
        print(f"unconfined over span by {label}: {r['ratio']:.2f} [{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.draw_equal_gain_figure(
        curves, base.MODELS, seed0, first, args.out,
        first_label="64 atoms by activation", second=(GRADIENT_ARM, "64 atoms by gradient", GRADIENT_COLOR, second),
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

r"""The primary equal-gain ratios on split seed 137 alone, where both edits start from one read matrix (described).

Written after the outcomes. At split seed 42, the registered split, ``run_p4_equal_gain.module_seed`` gives the
unconfined edit and the span different read matrices $V$; at seed 137 the unconfined edit takes the span's. A review of
30 December 2026 (finding A4) asked for the ratios where the matrix is shared. This reads the stored units and changes
nothing. A ratio is the change of the unconfined edit over that of the span at equal gain, as in the stored analyses.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p4_equal_gain as base  # noqa: E402
import run_p4_equal_gain as run  # noqa: E402

from llm_efe_picbreeder.plasticity import p4_runner_core as core  # noqa: E402

SEED = base.SECOND_SEED
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
# label, config stem of the unconfined edit, its arm, config stem of the span, its arm
COMPARISONS = (
    ("atoms by activation (experiment 3)", "p4_equal_gain", "free_r4", "p4_equal_gain", "span64"),
    ("atoms by gradient (E1)", "p4_equal_gain", "free_r4", "p4_equal_gain_attribution", "span64_attr"),
    ("preservation loss on both (E3)", "p4_equal_gain_preservation", "free_r4_pres", "p4_equal_gain_preservation", "span64_attr_pres"),
    ("16 atoms (E8)", "p4_equal_gain", "free_r4", "p4_equal_gain_span_size", "span16_attr"),
    ("256 atoms (E8)", "p4_equal_gain", "free_r4", "p4_equal_gain_span_size", "span256_attr"),
    ("1024 atoms (E8)", "p4_equal_gain", "free_r4", "p4_equal_gain_span_size", "span1024_attr"),
)


def curves_of(stem: str, arm: str) -> dict[base.Key, base.Curve]:
    out: dict[base.Key, base.Curve] = {}
    for model in base.MODELS:
        cfg = run.load_config(str(CONFIG_DIR / f"{stem}_{model}.yaml"))
        rows, absent = base.load_units(cfg, core._resolve_data_path(cfg, cfg["experiment"]["output_root"]), arms=[arm], seeds=[SEED])
        if absent:
            raise SystemExit(f"{len(absent)} units missing, first: {absent[0]}")
        for u, r in rows.items():
            if u.kind == "train":
                out[(model, u.seed, u.suite, u.step)] = base.curve_of(r)
    return out


def main() -> None:
    for label, free_stem, free, span_stem, span in COMPARISONS:
        curves = {free: curves_of(free_stem, free), span: curves_of(span_stem, span)}
        r = base.second_reading(curves, free, span, base.MODELS)
        main_, whole = r["equal_gain_against_2"], r["whole_steps_by_level"]["1"]
        print(f"{label}: {free}/{span} at seed {SEED}: ratio {main_['ratio']:.2f}, 95% CI [{main_['ci95'][0]:.2f}, {main_['ci95'][1]:.2f}], "
              f"{main_['n_clusters']} groups, verdict against 2 {base.decide(main_['ci95'], base.MARGIN)}; whole common gain, nothing interpolated, "
              f"{whole['ratio']:.2f} [{whole['ci95'][0]:.2f}, {whole['ci95'][1]:.2f}]", flush=True)


if __name__ == "__main__":
    main()

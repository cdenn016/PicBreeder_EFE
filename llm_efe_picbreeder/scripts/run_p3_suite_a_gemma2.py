"""Paper 3 Suite A (P3-H1..H3) on Gemma-2-2B: thin wrapper over the shared Suite A protocol.

Model: ``google/gemma-2-2b`` (hook ``L20 -> L21..L25``, deeper ``L24``, ``final_logit_softcapping=30.0`` applied by
``CachedTailRunner`` from the model config, chanind Matryoshka 32k with ``apply_b_dec=True``), read from
``outputs/paper3/p3_phase0_sanity/gemma2_2b_artifacts.pt``.

Every protocol choice (evolution, observer, radial cap, baselines and their selection, evaluation, generation
audit, hypothesis scoring, summary schema, resume) lives in ``llm_efe_picbreeder.grafting.p3_suite_a_protocol`` and
is shared with ``run_p3_suite_a_gemma3.py``. The Taylor-surrogate evolution of the previous version of this script
is retired (decision 2 of ``docs/stage2-decisions_2026-12-09.md``). This file holds only the model spec (category (i)
items of ``docs/p3-protocol-differences.md``) and the script version that enters every run fingerprint. The
protocol settings are read from ``configs/p3_gemma2_2b_full.yaml``.

Outputs (repo-relative): ``llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma2_2b/{runs,checkpoints,figures}``,
``summary.json``, ``summary.csv``, ``blind_gen_audit.json`` and ``P3_SUITE_A_GEMMA2_REPORT.md``.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, "6")
os.environ["USE_TF"] = "0"
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import dataclasses
from typing import Sequence

import sys
from pathlib import Path

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from llm_efe_picbreeder.grafting.p3_suite_a_protocol import (  # noqa: F401  (re-exported for tests and tools)
    GEMMA2_2B_SPEC,
    P3_SUITE_A_CKPT_VERSION,
    P3_SUITE_A_PROTOCOL_VERSION,
    SuiteAModelSpec,
    _add_stage2_args,
    _off_ppl_ratio,
    _stage2_hparams,
    _stage2_pareto_grid,
    _stage2_val_stop_cfg,
    compute_run_fingerprint,
    fingerprint_matches,
    paired_comparison,
    paired_t_ci95,
    parse_suite_a_args,
    run_suite_a,
)

# Bump on any change to this wrapper that alters results; it enters every run fingerprint, so checkpoints written
# by the pre-unification script (Taylor surrogate, different baselines) are never reused.
SCRIPT_VERSION = "p3_suite_a_gemma2/2026-12-09-unified-protocol-v1"
SPEC: SuiteAModelSpec = dataclasses.replace(GEMMA2_2B_SPEC, script_version=SCRIPT_VERSION)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Shared Suite A CLI bound to the Gemma-2-2B spec."""
    return parse_suite_a_args(SPEC, argv)


def main(argv: Sequence[str] | None = None) -> None:
    run_suite_a(SPEC, argv)


if __name__ == "__main__":
    import sys
    import traceback

    try:
        main()
    except BaseException:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise

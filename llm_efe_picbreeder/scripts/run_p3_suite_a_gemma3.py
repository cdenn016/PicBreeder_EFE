"""Paper 3 Suite A (P3-H1..H3) on Gemma-3-1B: thin wrapper over the shared Suite A protocol.

Model: ``google/gemma-3-1b-pt`` (hook ``L17 -> L18..L25``, deeper ``L22``, Gemma Scope 2 16k with
``apply_b_dec=False``), read from ``outputs/paper3/p3_phase0_sanity/gemma3_1b_artifacts.pt``.

Every protocol choice (evolution, observer, radial cap, baselines and their selection, evaluation, generation
audit, hypothesis scoring, summary schema, resume) lives in ``llm_efe_picbreeder.grafting.p3_suite_a_protocol`` and
is shared with ``run_p3_suite_a_gemma2.py``. This file holds only the model spec (category (i) items of
``docs/p3-protocol-differences.md``) and the script version that enters every run fingerprint. The protocol
settings are read from ``configs/p3_gemma3_1b_full.yaml``.

Outputs (repo-relative): ``llm_efe_picbreeder/outputs/paper3/p3_suite_a_gemma3_1b/{runs,checkpoints,figures}``,
``summary.json``, ``summary.csv``, ``blind_gen_audit.json`` and ``P3_SUITE_A_GEMMA3_REPORT.md``.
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
    GEMMA3_1B_SPEC,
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
# by the pre-unification script (different protocol) are never reused.
SCRIPT_VERSION = "p3_suite_a_gemma3/2026-12-09-unified-protocol-v1"
SPEC: SuiteAModelSpec = dataclasses.replace(GEMMA3_1B_SPEC, script_version=SCRIPT_VERSION)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Shared Suite A CLI bound to the Gemma-3-1B spec."""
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

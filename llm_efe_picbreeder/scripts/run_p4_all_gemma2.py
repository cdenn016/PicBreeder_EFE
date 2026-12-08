"""Paper 4 Full 5-Seed Benchmark Runner for ``google/gemma-2-2b``.

Thin config-driven wrapper delegating 100% of execution, evaluation, blind
cross-family auditing, and pre-registered hypothesis scoring (``P4-H1..P4-H5``)
to the shared ``llm_efe_picbreeder.plasticity.p4_runner_core`` module so every
metric and gate is bitwise identical across ``Gemma-3-1B`` and ``Gemma-2-2B``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "llm_efe_picbreeder" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from llm_efe_picbreeder.plasticity.p4_runner_core import (  # noqa: E402
    build_p4_arg_parser,
    run_p4_cli,
    score_pre_registered_hypotheses,
)

DEFAULT_CONFIG = "llm_efe_picbreeder/configs/p4_gemma2_2b.yaml"


def main(argv: list[str] | None = None) -> None:
    run_p4_cli(
        default_config=DEFAULT_CONFIG,
        description="Paper 4 Full 5-Seed Benchmark Runner (google/gemma-2-2b)",
        argv=argv,
    )


if __name__ == "__main__":
    main()

__all__ = ["DEFAULT_CONFIG", "build_p4_arg_parser", "main", "score_pre_registered_hypotheses"]

"""Paper 4 Full 5-Seed Benchmark Runner for ``google/gemma-2-2b``.

Thin config-driven wrapper delegating 100% of execution, evaluation, blind
cross-family auditing, and pre-registered hypothesis scoring (`P4-H1..P4-H5`)
to the shared ``llm_efe_picbreeder.plasticity.p4_runner_core`` module so every
metric and gate is bitwise identical across ``Gemma-3-1B`` and ``Gemma-2-2B``.

The default config is that of the registered run, whose seed files are kept: ``--suite aggregate`` scores them
again, and a run that would replace them stops unless ``--overwrite`` is given. The routed arms trained through
the gate they are evaluated with have their own config and folder:

  --config llm_efe_picbreeder/configs/p4_gemma2_2b_deployed_gate.yaml

The fixed eight-atom graft with a gain that follows the larger radius is trained alone and then reported beside the
verdicts of that run, which keep the stored arm:

  --config llm_efe_picbreeder/configs/p4_gemma2_2b_radius_control.yaml --suite c1 --resume
  --config llm_efe_picbreeder/configs/p4_gemma2_2b_deployed_gate.yaml --suite aggregate
      --radius-control llm_efe_picbreeder/configs/p4_gemma2_2b_radius_control.yaml --summary-dir <new folder>

From a checkout that does not hold the stored results, ``--data-root <checkout with the results>`` is added.

BF16 consensus flags (every continuation, off-topic and base pass runs the 2-pass BF16 consensus check):

  --force-consensus-evals       run the final norm and lm_head of every continuation eval in FP32, for the
                                unedited and the edited model; not together with arms taken from a stored run.
  --verify-consensus-seed INT   re-run that one seed's continuation evals with
                                force_consensus=True and eval_fp32_lm_head=True and
                                report any mismatch against the standard pass.

Stage-2 peer-review controls (all OFF by default; see ``P4_CONTROL_DEFAULTS`` in the runner):

  --controls                    enable every control arm/metric; a YAML ``controls:`` block can instead
                                enable them one at a time. 10-seed presets: ``configs/p4_*_10seed.yaml``.

Both flags are forwarded unchanged to the shared runner CLI; this wrapper only checks
that they are well formed and that the runner supports them, so a stale runner cannot
silently ignore a verification request.
"""

from __future__ import annotations

import argparse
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
DESCRIPTION = "Paper 4 Full 5-Seed Benchmark Runner (google/gemma-2-2b)"


def _consensus_flag_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--force-consensus-evals", action="store_true")
    ap.add_argument("--verify-consensus-seed", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    return ap


def prepare_argv(argv: list[str] | None = None) -> list[str]:
    """Validate the F2 consensus flags and return the argv forwarded to the runner."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    known, _ = _consensus_flag_parser().parse_known_args(args_list)
    wanted: list[str] = []
    if known.force_consensus_evals:
        wanted.append("--force-consensus-evals")
    if known.verify_consensus_seed is not None:
        wanted.append("--verify-consensus-seed")
        if known.seeds is not None and int(known.verify_consensus_seed) not in {int(s) for s in known.seeds}:
            raise SystemExit(
                f"--verify-consensus-seed {known.verify_consensus_seed} is not in --seeds {known.seeds}"
            )
    if wanted:
        supported = build_p4_arg_parser(DEFAULT_CONFIG, DESCRIPTION)._option_string_actions
        missing = [f for f in wanted if f not in supported]
        if missing:
            raise SystemExit(
                f"p4_runner_core CLI does not support {missing}; refusing to run without the "
                "requested BF16 consensus verification."
            )
    return args_list


def main(argv: list[str] | None = None) -> None:
    run_p4_cli(
        default_config=DEFAULT_CONFIG,
        description=DESCRIPTION,
        argv=prepare_argv(argv),
    )


if __name__ == "__main__":
    main()

__all__ = [
    "DEFAULT_CONFIG",
    "build_p4_arg_parser",
    "main",
    "prepare_argv",
    "score_pre_registered_hypotheses",
]
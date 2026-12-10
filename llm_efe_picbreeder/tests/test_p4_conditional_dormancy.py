"""Paper 4 preflight: the conditional-dormancy verdict (Theorem 3 part 3), pure function only."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_p4_phase0_preflight.py"


@pytest.fixture(scope="module")
def pre():
    spec = importlib.util.spec_from_file_location("p4_preflight_for_tests", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_false_trigger_with_inert_quiet_passages_passes(pre) -> None:
    # The re-run's Gemma-2-2B pattern: one passage triggered (nonzero KL), seven quiet at exactly zero.
    v = pre.conditional_dormancy_verdict(
        passage_active=[True] + [False] * 7,
        per_passage_kl=[2.97e-4] + [0.0] * 7,
        edit_abs_max_inactive=0.0,
    )
    assert v["dormant_pass"] and v["n_trigger_free_passages"] == 7 and v["trigger_free_kl_max"] == 0.0


def test_nonzero_kl_on_quiet_passage_fails(pre) -> None:
    v = pre.conditional_dormancy_verdict(
        passage_active=[False, False], per_passage_kl=[0.0, 1e-12], edit_abs_max_inactive=0.0
    )
    assert not v["dormant_pass"]


def test_edit_on_inactive_token_fails(pre) -> None:
    v = pre.conditional_dormancy_verdict(passage_active=[False], per_passage_kl=[0.0], edit_abs_max_inactive=1e-30)
    assert not v["dormant_pass"]


def test_non_finite_fails_and_lengths_checked(pre) -> None:
    assert not pre.conditional_dormancy_verdict(
        passage_active=[True], per_passage_kl=[math.nan], edit_abs_max_inactive=0.0
    )["dormant_pass"]
    with pytest.raises(ValueError):
        pre.conditional_dormancy_verdict(passage_active=[True], per_passage_kl=[], edit_abs_max_inactive=0.0)


def test_all_passages_triggered_fails_as_untested(pre) -> None:
    v = pre.conditional_dormancy_verdict(passage_active=[True, True], per_passage_kl=[0.1, 0.2], edit_abs_max_inactive=0.0)
    assert not v["dormant_pass"] and v["n_trigger_free_passages"] == 0

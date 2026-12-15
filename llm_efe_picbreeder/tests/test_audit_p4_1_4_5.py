"""Regression tests for audit findings P4-1, P4-4 and P4-5 (2026-12-15); no model is loaded."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import yaml

from llm_efe_picbreeder.plasticity.p4_runner_core import (
    p3_suite_a_checkpoint_seeds,
    sync_continuation_base_precision,
)

PKG_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = PKG_ROOT / "configs"


# P4-1 --------------------------------------------------------------------------------------------


def test_checkpoint_gate_scoped_to_c1_seeds_that_run() -> None:
    seeds = [42, 137, 256, 512, 1024, 2048, 3141, 4096, 5555, 8192]
    # A --resume run whose C1 JSONs are all current needs no checkpoint at all.
    assert p3_suite_a_checkpoint_seeds(seeds, [], [], dry_run=False) == []
    assert p3_suite_a_checkpoint_seeds(seeds, [3141, 42], [], dry_run=False) == [42, 3141]
    assert p3_suite_a_checkpoint_seeds(seeds, [42], [42, 137], dry_run=False) == [42, 137]


def test_checkpoint_gate_dry_run_checks_every_seed() -> None:
    seeds = [42, 137, 256]
    assert p3_suite_a_checkpoint_seeds(seeds, [], [], dry_run=True) == seeds


def _yaml_seeds(name: str) -> list[int]:
    with open(CONFIGS / name, "r", encoding="utf-8") as f:
        return [int(s) for s in yaml.safe_load(f)["experiment"]["seeds"]]


def test_ten_seed_p4_presets_match_p3_ten_seed_presets() -> None:
    for model in ("gemma2_2b", "gemma3_1b"):
        p4 = _yaml_seeds(f"p4_{model}_10seed.yaml")
        p3 = _yaml_seeds(f"p3_{model}_full_10seed.yaml")
        assert p4 == p3
        assert p4[:5] == _yaml_seeds(f"p4_{model}.yaml")


# P4-4 --------------------------------------------------------------------------------------------


def test_diag_parity_check_no_longer_passes_empty_grafts() -> None:
    src = (PKG_ROOT / "scripts" / "run_p4_plasticity_diag.py").read_text(encoding="utf-8")
    assert "layer_grafts={}," not in src
    assert "runner.num_layers,\n            c1.tail_ctx," in src


# P4-5 --------------------------------------------------------------------------------------------

B, T, V = 3, 2, 5
_BF16_OFFSET = 0.25  # stands in for BF16 head rounding


class _FakeCache:
    def __init__(self, h: torch.Tensor) -> None:
        self.hidden_at_hook = h
        self.batch_size = int(h.shape[0])
        self.base_logits: torch.Tensor | None = None
        self.base_log_probs: torch.Tensor | None = None

    def slice_batch(self, idx: torch.Tensor) -> "_FakeCache":
        sub = _FakeCache(self.hidden_at_hook[idx])
        sub.base_logits = None if self.base_logits is None else self.base_logits[idx]
        return sub


class _FakeEval:
    """Logits are a deterministic function of the hidden state and the ``lm_head`` precision."""

    def __init__(self) -> None:
        self.continuation_force_consensus = True
        self.continuation_fp32_lm_head = False
        self.stats: dict[str, int] = {"triggered": 0, "fp32_lm_head_fallbacks": 0}
        self.calls: list[bool] = []

    def forward_tail_safe(self, h: torch.Tensor, sub: Any, *, eval_fp32_lm_head: bool = False, **_: Any) -> Any:
        self.calls.append(bool(eval_fp32_lm_head))
        lg = h[:, :T, :V].float() + (0.0 if eval_fp32_lm_head else _BF16_OFFSET)
        return SimpleNamespace(logits=lg)


def _pack(gen: torch.Generator, se: _FakeEval) -> dict[str, Any]:
    cache = _FakeCache(torch.randn(B, T, V, generator=gen))
    base = se.forward_tail_safe(cache.hidden_at_hook, cache, eval_fp32_lm_head=False).logits
    cache.base_logits = base
    cache.base_log_probs = torch.log_softmax(base, dim=-1)
    return {
        "cache": cache,
        "pp": torch.zeros(B, T, dtype=torch.long),
        "tgt": torch.randint(0, V, (B, T), generator=gen),
        "pv": torch.ones(B, T, dtype=torch.bool),
        "base_fp32_lm_head": False,
    }


def test_strict_mode_resyncs_base_logits_and_step0_cache() -> None:
    gen = torch.Generator().manual_seed(0)
    se = _FakeEval()
    splits = {"t0_test": _pack(gen, se), "t1_test": _pack(gen, se), "off_dorm": {"cache": _FakeCache(torch.zeros(B, T, V))}}
    bf16_t0 = splits["t0_test"]["cache"].base_logits
    step0 = {"t0_metrics": {"top1_acc": 0.0}, "t0_logits": bf16_t0.clone(), "wiki": {"mean_kl": 0.0}, "fp32_lm_head": False}
    wiki = step0["wiki"]

    se.continuation_fp32_lm_head = True  # what _enter_strict_policy does
    changed = sync_continuation_base_precision(se, splits, step0)
    assert set(changed) == {"t0_test", "t1_test", "base_step0"}
    for key in ("t0_test", "t1_test"):
        c = splits[key]["cache"]
        torch.testing.assert_close(c.base_logits, c.hidden_at_hook.float())  # FP32 head, no offset
        torch.testing.assert_close(c.base_log_probs, torch.log_softmax(c.base_logits, dim=-1))
        assert splits[key]["base_fp32_lm_head"] is True
    # Step-0 reference equals the FP32 base itself, so an identity arm has zero lift and full agreement.
    torch.testing.assert_close(step0["t0_logits"], splits["t0_test"]["cache"].base_logits)
    assert step0["fp32_lm_head"] is True
    assert step0["wiki"] is wiki
    assert splits["off_dorm"]["cache"].base_logits is None

    n_calls = len(se.calls)
    se.continuation_fp32_lm_head = False  # what _exit_strict_policy does without --force-consensus-evals
    sync_continuation_base_precision(se, splits, step0)
    assert len(se.calls) == n_calls  # both precisions were stashed, no recompute
    assert splits["t0_test"]["cache"].base_logits is bf16_t0
    torch.testing.assert_close(step0["t0_logits"], bf16_t0)
    assert step0["fp32_lm_head"] is False

    assert sync_continuation_base_precision(se, splits, step0) == []

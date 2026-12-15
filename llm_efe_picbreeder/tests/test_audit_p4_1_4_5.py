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


def test_diag_markdown_report_handles_none_orth_leak_and_passes_leak_audit(tmp_path: Path) -> None:
    import sys

    scripts_dir = str(PKG_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_p4_plasticity_diag as diag  # noqa: E402

    base_row = {
        "block": "Lever1",
        "active_params": 65,
        "avg_current_top1_t1_t6": 0.25,
        "final_avg_top1_t1_t6": 0.24,
        "avg_current_lift_t1_t6": 0.1,
        "final_bwt_top1_t0_t5": -0.01,
        "final_forget_kl_t0_t5": 0.02,
        "t6_wiki_kl": 0.001,
        "max_wiki_ppl_ratio": 1.001,
        "t6_integrity_acc": 0.594,
        "t6_subspace_orth_leak": None,
        "t1_mean_rel_edit_norm": 0.1,
    }
    anchors = {k: dict(base_row) for k, _, _ in diag.P3_ANCHOR_ARMS}
    cf_arm = {
        "target_zscore": 4.0,
        "z_lift_vs_base": 0.0,
        "me_ppl_on": 25.0,
        "me_ppl_off": 25.0,
        "collapse_rate_on": 0.0,
        "rep3_on": 0.15,
        "off_exact_text_match": 1.0,
        "blind_fluency_pass_rate": 0.5,
    }
    summary = {
        "timestamp_utc": "2026-12-15T00:00:00Z",
        "model_id": "google/gemma-3-1b-pt",
        "num_threads": 4,
        "zero_leakage": {"total_overlap": 0, "zero_leakage_pass": True},
        "bf16_sanity_guard": {
            "total_eval_calls": 1,
            "triggered": 0,
            "bf16_consensus_resolved": 0,
            "fp32_lm_head_fallbacks": 0,
        },
        "total_wall_time_s": 10.0,
        "figure_path": "llm_efe_picbreeder/outputs/paper4/p4_plasticity_diag/figures/p4_plasticity_frontier.png",
        "synthesis": {
            "recommendation": "TEST",
            "root_cause_summary": "test",
            "best_sae_arm": "a",
            "best_sae_cur_top1": 0.3,
            "best_sae_final_top1": 0.3,
            "best_sae_bwt": 0.0,
            "best_sae_fgt_kl": 0.01,
            "best_sae_wiki_kl": 0.001,
            "best_sae_max_ppl": 1.0,
            "best_free_arm": "b",
            "best_free_cur_top1": 0.3,
            "best_free_final_top1": 0.3,
            "best_free_bwt": 0.0,
            "best_free_fgt_kl": 0.01,
            "best_free_wiki_kl": 0.001,
            "best_free_max_ppl": 1.0,
            "ufr_separation_summary": "test",
            "lever1_finding": "l1",
            "lever2a_finding": "l2a",
            "lever3_finding": "l3",
        },
        "p3_seed42_anchors": anchors,
        "diagnostic_arms": {"l1_test": {"summary": dict(base_row)}},
        "dark_matter_summary": {},
        "cross_family_generation_audit": {
            "auditors": {
                "pythia_160m": {"arms": {"base": dict(cf_arm)}},
                "gpt2": {"arms": {"base": dict(cf_arm)}},
            }
        },
    }
    md = tmp_path / "report.md"
    diag.write_markdown_report(summary, md)
    text = md.read_text(encoding="utf-8")
    assert "| `n/a` | `n/a` |" in text
    assert diag.audit_zero_leaks([md])["zero_leak_pass"] is True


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

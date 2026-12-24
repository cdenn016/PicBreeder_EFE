"""Regression tests for the 2026-12-09 audit fixes in the LLM library (E7, E8, I4, I10, I11,
I13, I14, I15, I17, C8). Tiny inputs only; no model loads, no network."""

from __future__ import annotations

import math
import sys
import types
import warnings
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from efe_picbreeder.stats import paired_t_interval


# ---------------------------------------------------------------------------
# E7: judge_context_tokens reports the post-update prefix length
# ---------------------------------------------------------------------------


class _WordTokenizer:
    bos_token_id = None
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (hash(w) % 50) for w in text.split()]


def test_e7_judge_context_tokens_reflects_post_update_history() -> None:
    from llm_efe_picbreeder.observer.baselines import LlmAsJudgeObserver

    obs = object.__new__(LlmAsJudgeObserver)
    obs.tokenizer = _WordTokenizer()
    obs.rubric_header = "Rubric header."
    obs.max_history_items = 8
    obs.max_history_tokens = 4096
    obs.whole_history_items = False
    obs.history_texts = []
    obs._cached_history_key = None
    obs._cached_prefix_kv = None
    obs._cached_prefix_len = 0
    obs.last_mean_margin = 0.0

    expected_before = len(obs._history_prefix_ids())
    out = obs.update(texts=["a brand new elite idea about tides"], selected_indices=[0])
    expected_after = len(obs._history_prefix_ids())
    assert expected_after > expected_before
    assert out["judge_context_tokens"] == float(expected_after)


# ---------------------------------------------------------------------------
# E8: unigram repetition is reachable for default ns=(2, 3)
# ---------------------------------------------------------------------------


def test_e8_short_unigram_spam_detected_with_default_ns() -> None:
    from llm_efe_picbreeder.teacher.discrete_eot import compute_ngram_repetition

    assert compute_ngram_repetition("ocean ocean") == pytest.approx(0.5)
    assert compute_ngram_repetition("ocean wave") == 0.0
    # Long prose with function-word repeats is not penalized by the unigram term.
    assert compute_ngram_repetition("the cat sat on the mat near a door") == 0.0


# ---------------------------------------------------------------------------
# I4: optimizer-independent off-support gradient support fraction
# ---------------------------------------------------------------------------


def _two_layer_with_grads() -> tuple[list[nn.Linear], list[torch.Tensor]]:
    l0 = nn.Linear(3, 2, bias=False)
    l1 = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        l0.weight.zero_()
        l1.weight.zero_()
    l0.weight.grad = torch.tensor([[1e-3, 0.0, 2.0], [0.0, 0.0, -1e-6]])
    l1.weight.grad = torch.tensor([[0.0, 5.0]])
    off0 = torch.tensor([[True, True, False], [True, True, True]])  # 5 off-support entries
    off1 = torch.tensor([[True, False]])  # 1 off-support entry
    return [l0, l1], [off0, off1]


def test_i4_grad_support_frac_is_optimizer_independent() -> None:
    from llm_efe_picbreeder.diagnostics.ufr_suite import _off_support_grad_support_frac
    from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import _grad_support_frac

    # Off-support grads: l0 -> [1e-3, 0, 0, 0, -1e-6], l1 -> [0]; 2 of 6 nonzero.
    for opt_kind in ("adam", "sgd"):
        layers, offs = _two_layer_with_grads()
        params = [p for lyr in layers for p in lyr.parameters()]
        opt = torch.optim.Adam(params, lr=1e-2) if opt_kind == "adam" else torch.optim.SGD(params, lr=1e-2)
        opt.step()  # .grad survives the step, as in the training loops
        assert _off_support_grad_support_frac(layers, offs) == pytest.approx(2.0 / 6.0)
        grads = [lyr.weight.grad for lyr in layers]
        assert _grad_support_frac(grads, offs) == pytest.approx(2.0 / 6.0)

    from llm_efe_picbreeder.diagnostics.ufr_suite import ForgettingConditionResult
    from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import SharedEditResult

    fc = ForgettingConditionResult("dense_ufr_x", "adam", "compat_concept", 1, 0, 0, 0, 0, 0, 0, 0).to_dict()
    assert "step1_wL_grad_support_frac" in fc and "step2_wprev_grad_support_frac" in fc
    se = SharedEditResult("m", "adam", "compat_single", 1, 0, 0, 0, 0, 0, 0).to_dict()
    for k in ("step1_wL_row_grad_support_frac", "step1_active_grad_support_frac", "step2_cascade_grad_support_frac"):
        assert k in se


# ---------------------------------------------------------------------------
# I10: parity_reached requires both R^2 and PSNR
# ---------------------------------------------------------------------------


class _FixedPred(nn.Module):
    def __init__(self, pred: torch.Tensor) -> None:
        super().__init__()
        self.pred = pred
        self.dummy = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pred + 0.0 * self.dummy


def test_i10_parity_reached_uses_and() -> None:
    from llm_efe_picbreeder.diagnostics.layerize_dag import _train_dense_dag_fullbatch

    # Large-variance target: R^2 ~ 0.998 but MSE 0.25 gives PSNR ~ 6 dB.
    target = torch.linspace(-20.0, 20.0, 16).reshape(-1, 1)
    pred = target + 0.5 * torch.tensor([1.0, -1.0] * 8).reshape(-1, 1)
    _, info = _train_dense_dag_fullbatch(
        lambda s: _FixedPred(pred), torch.zeros(16, 2), target, steps=0, max_restarts=1, polish_steps=0
    )
    assert info["r2"] >= 0.99 and info["psnr"] < 38.0
    assert info["parity_reached"] is False


# ---------------------------------------------------------------------------
# I11: worst_execs picks the minimum-R_exec degenerate view
# ---------------------------------------------------------------------------


def _exec(*, nonfinite: bool, constant: bool) -> Any:
    from llm_efe_picbreeder.substrates.track2b_dsl.executor import ExecutionResult

    return ExecutionResult(
        seq_16=np.zeros(16),
        grid_8x8=np.zeros((8, 8)),
        seq_quant=tuple([0] * 16),
        grid_rows=tuple(["a" * 8] * 8),
        delta_s=0,
        ops_executed=1,
        has_nonfinite=nonfinite,
        has_input_dependence=True,
        seq_std=1.0,
        grid_std=1.0,
        seq_unique=16,
        grid_unique=16,
        seq_entropy_bits=4.0,
        grid_entropy_bits=4.0,
        is_constant=constant,
        is_trivial_loop=False,
        is_degenerate=True,
    )


def test_i11_select_worst_exec_takes_min_r_exec() -> None:
    from llm_efe_picbreeder.substrates.track2b_dsl.alpha_eot import compute_r_exec, select_worst_exec

    mild = _exec(nonfinite=False, constant=True)
    severe = _exec(nonfinite=True, constant=True)
    views = [mild, severe]
    r = compute_r_exec(views)
    assert float(r[1]) < float(r[0])
    assert select_worst_exec(views) is severe


# ---------------------------------------------------------------------------
# I13: e-final stems collapse to one lemma
# ---------------------------------------------------------------------------


def test_i13_e_final_stems_collapse() -> None:
    from llm_efe_picbreeder.substrates.track2_llm_mutator.sae_scrubber import _approx_lemma

    assert len({_approx_lemma(w) for w in ("bridge", "bridges")}) == 1
    assert len({_approx_lemma(w) for w in ("move", "moved", "moving", "moves")}) == 1
    assert len({_approx_lemma(w) for w in ("string", "strings")}) == 1
    assert len({_approx_lemma(w) for w in ("speed", "speeds")}) == 1
    assert _approx_lemma("ocean") != _approx_lemma("river")


# ---------------------------------------------------------------------------
# I14 / I17: KV-path fallback is counted and warned; min_words is deprecated
# ---------------------------------------------------------------------------


class _FakeTok:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.ones((len(prompts), 3), dtype=torch.long)}

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        return "decoded"


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def generate(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        return torch.cat([input_ids, torch.full((input_ids.shape[0], 2), 7)], dim=1)


def test_i14_kv_path_fallback_counted_and_warned_once() -> None:
    from llm_efe_picbreeder.substrates.track2_llm_mutator import llm_mutator as lm

    mut = object.__new__(lm.BaseLLMMutator)
    mut.cfg = lm.LLMMutatorConfig(use_prefix_kv_cache=True)
    mut.model = _FakeModel()
    mut.tokenizer = _FakeTok()
    mut._custom_generate_fn = None
    mut._prefix_kv_caches = {"local_refine": (None, 3)}
    mut._eos_ids = [1]
    mut.kv_path_fallbacks = 0
    mut._kv_fallback_warned = False

    def _boom(**_: Any) -> list[str]:
        raise RuntimeError("cache api mismatch")

    mut._generate_with_prefix_kv = _boom
    import random

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out1 = mut._generate_batch_for_op("local_refine", ["Draft: x"], random.Random(0))
        out2 = mut._generate_batch_for_op("local_refine", ["Draft: y"], random.Random(1))
    assert out1 == ["decoded"] and out2 == ["decoded"]
    assert mut.kv_path_fallbacks == 2
    msgs = [str(w.message) for w in rec if issubclass(w.category, RuntimeWarning)]
    assert len(msgs) == 1 and "cache api mismatch" in msgs[0]


def test_i17_min_words_deprecated_warns_and_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_efe_picbreeder.substrates.track2_llm_mutator import llm_mutator as lm

    monkeypatch.setattr(lm, "_MIN_WORDS_DEPRECATION_WARNED", False)
    txt = "Rivers carry sediment from mountain slopes into wide coastal deltas."  # 10 words
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        a = lm.clean_generated_proposition(txt, min_words=30, soft_min_words=9)
        b = lm.clean_generated_proposition(txt, min_words=30, soft_min_words=9)
    assert a == b == txt
    dep = [w for w in rec if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1


# ---------------------------------------------------------------------------
# I15: no silent synthetic-corpus fallback
# ---------------------------------------------------------------------------


def test_i15_corpus_fallback_requires_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import load_multidomain_corpus

    fake = types.ModuleType("datasets")

    def _fail(*_: Any, **__: Any) -> Any:
        raise OSError("offline")

    fake.load_dataset = _fail  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    with pytest.raises(RuntimeError, match="offline"):
        load_multidomain_corpus(n_docs=4, seed=0)
    texts, src = load_multidomain_corpus(n_docs=4, seed=0, allow_synthetic_fallback=True)
    assert len(texts) == 4 and src == "deterministic_multidomain_fallback"


# ---------------------------------------------------------------------------
# C8: reported intervals are paired t intervals
# ---------------------------------------------------------------------------


def test_c8_paired_intervals_are_student_t() -> None:
    from llm_efe_picbreeder.diagnostics.ufr_suite import paired_seed_stats
    from llm_efe_picbreeder.plasticity.dark_matter_audit import full_paired_comparison

    a = [1.0, 0.2, 0.9, 0.4, 1.3]
    b = [0.5, 0.6, 0.1, 0.3, 0.2]
    d = [x - y for x, y in zip(a, b)]
    lo, hi = paired_t_interval(d)
    st = paired_seed_stats(a, b, n_bootstrap=7)
    assert st.ci95_diff_lo == pytest.approx(lo) and st.ci95_diff_hi == pytest.approx(hi)
    full = full_paired_comparison(a, b)
    assert full["ci95_paired_t"]["ci_low"] == pytest.approx(lo)
    assert full["ci95_paired_t"]["ci_high"] == pytest.approx(hi)
    one = paired_seed_stats([1.0], [0.0])
    assert math.isnan(one.ci95_diff_lo) and math.isnan(one.ci95_diff_hi)

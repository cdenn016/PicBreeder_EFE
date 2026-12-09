"""Non-tautological regression tests for all Paper 3 & Paper 4 audit findings.

Covers:
  - LG-01: ContinualOLoRA true cumulative branching (frozen_delta + fresh A/B + retention)
  - LG-02: WISEAdapter common-origin shard training & masked delta_b_up
  - LG-04 / LG-05: Zero verbatim cross-split reuse, zero prefix shortcuts, 96/96 valid
    near-miss anchors, 100% source-task prompt anchors, unconditional C3 leakage audit
  - LG-06: fit_layer_background_stats zero held-out calibration leakage
  - LG-07: _score_off_topic_kl_and_nll ignores right-padded <pad> tokens
  - LG-08 / Seam 8: slice_batch preserves 1D cache_position when B == S; prompt_len == 1 decode
  - LG-09 / LG-11 / LG-19: unified token_decay fallback, SafeTailEvaluator empty layer_grafts
    & prompt_last_positions threading, lazy base_probs
  - LG-12: GRACEAdapter & GraceCosineBallGate clamped tau <= 1.0, nearest-active-key
    argmax(sims) routing, d_p <= 1e-6 conflict shrinkage, live firing & retention
  - LG-13 / LG-14 / LG-15 / LG-17: unified p4_runner_core hypothesis scoring (both Pythia
    & GPT-2 averaged, positive BWT -> 0 forgetting, dynamic len(seeds), P4-H5) & script checks
  - LG-21 / LG-22 / LG-24 / LG-29: NaN -> nan stats (never p=0.0!), observer NaN safety,
    2D active_token_frac, detached LoRA param count, local RNG & attach rollback
"""

from __future__ import annotations

import math
import py_compile
import re
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from llm_efe_picbreeder.grafting.atom_curator import _score_off_topic_kl_and_nll
from llm_efe_picbreeder.grafting.baselines_graft import ContinualOLoRA, ContinualTailLoRA, OLoRAAdapterLayer
from llm_efe_picbreeder.grafting.benchmark_suites import (
    build_suite_a_dataset,
    build_suite_b1_dataset,
    build_suite_b2_stream,
    verify_zero_leakage,
)
from llm_efe_picbreeder.grafting.null_anchor_efe import NullAnchorGraftObserver
from llm_efe_picbreeder.grafting.sae_span_graft import SAESpanResidualGraft
from llm_efe_picbreeder.grafting.tail_runner import CachedPrefixBatch, CachedTailRunner
from llm_efe_picbreeder.plasticity.baselines_p4 import GRACEAdapter, WISEAdapter
from llm_efe_picbreeder.plasticity.dark_matter_audit import (
    SafeTailEvaluator,
    compute_cross_block_coherence,
    compute_dark_matter_audit,
    compute_orthogonal_decomposition,
    exact_wilcoxon_signed_rank,
    generate_grafted_with_decay,
    paired_bootstrap_ci,
    paired_sign_flip_test,
)
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import DynamicModularSAEGraft
from llm_efe_picbreeder.plasticity.kv_residual_graft import KVFreeResidualGraft, MultiLayerGraftEnsemble
from llm_efe_picbreeder.plasticity.p4_runner_core import score_pre_registered_hypotheses
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import (
    build_suite_c1_stream,
    build_suite_c2_stream,
    build_suite_c3_stream,
    verify_p4_zero_leakage,
)
from llm_efe_picbreeder.plasticity.trigger_routing import (
    AutoregressiveDecayContext,
    GraceCosineBallGate,
    ShrinkageLDAGate,
    TokenDecayGate,
    fit_layer_background_stats,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# Minimal Deterministic Fixtures
# ---------------------------------------------------------------------------


class _DetTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = [int((zlib.crc32(w.lower().encode("utf-8")) % (self.vocab_size - 4)) + 3) for w in str(text).split()]
        if add_special_tokens:
            return [self.bos_token_id] + toks
        return toks or [3]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            ti = int(t)
            if skip_special_tokens and ti in (0, 1, 2):
                continue
            out.append(f" w{ti}")
        return "".join(out)


def _make_tiny_runner(d_model: int = 32, num_layers: int = 4, hook_layer: int = 1, vocab_size: int = 128) -> CachedTailRunner:
    torch.manual_seed(7)
    cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        max_position_embeddings=64,
        layer_types=["sliding_attention", "full_attention"] * (num_layers // 2),
        sliding_window=16,
    )
    model = Gemma3ForCausalLM(cfg).eval()
    with torch.no_grad():
        # Match realistic trained-LLM logit dynamic range (random init std=0.02 caps logits at ~0.6 after RMSNorm)
        model.model.embed_tokens.weight.mul_(15.0)
    return CachedTailRunner(model, _DetTokenizer(vocab_size), hook_layer=hook_layer, hook_site="resid_post")


def _make_tiny_sae(d_model: int = 32, d_sae: int = 64, seed: int = 13) -> PureTorchSAE:
    gen = torch.Generator().manual_seed(seed)
    w_enc = torch.randn(d_model, d_sae, generator=gen) * 0.2
    b_enc = torch.zeros(d_sae)
    w_dec = F.normalize(torch.randn(d_sae, d_model, generator=gen), dim=-1)
    b_dec = torch.zeros(d_model)
    return PureTorchSAE(W_enc=w_enc, b_enc=b_enc, W_dec=w_dec, b_dec=b_dec, apply_b_dec_to_input=False, kind="relu")


# ---------------------------------------------------------------------------
# 1. LG-01 / LG-15 / LG-24: ContinualOLoRA True Cumulative Branching
# ---------------------------------------------------------------------------


def test_lg01_continual_olora_true_cumulative_branching_and_safety() -> None:
    runner = _make_tiny_runner(d_model=32, num_layers=4, hook_layer=1)

    # LG-24: num_trainable_parameters() > 0 even BEFORE attach()!
    olora = ContinualOLoRA(runner, rank=4, alpha=32.0, lambda_orth=2.0, seed=42)
    n_pre = olora.num_trainable_parameters()
    assert n_pre > 0

    # LG-15: attach() does NOT clobber global PyTorch RNG state!
    torch.manual_seed(999)
    rng_before = torch.get_rng_state().clone()
    olora.attach()
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert olora.num_trainable_parameters() == n_pre

    try:
        # Build two disjoint tasks on distinct prompt tokens with distinct target tokens
        ids_t1 = torch.tensor([[2, 10, 11, 12, 13, 14], [2, 10, 11, 15, 16, 17]], dtype=torch.long)
        ids_t2 = torch.tensor([[3, 50, 51, 52, 53, 54], [3, 50, 51, 55, 56, 57]], dtype=torch.long)
        am = torch.ones_like(ids_t1)
        c1 = runner.cache_prefix(ids_t1, am, compute_base_tail=False)
        c2 = runner.cache_prefix(ids_t2, am, compute_base_tail=False)
        tgt1 = torch.tensor([20, 20], dtype=torch.long)
        tgt2 = torch.tensor([80, 80], dtype=torch.long)

        # Train Task 1
        with torch.no_grad():
            loss_t1_init = float(F.cross_entropy(runner.forward_tail(c1.hidden_at_hook, c1, last_k=1).logits[:, 0, :], tgt1).item())
        opt1 = torch.optim.Adam(olora.parameters(), lr=0.04)
        for _ in range(35):
            opt1.zero_grad()
            lg = runner.forward_tail(c1.hidden_at_hook, c1, last_k=1).logits[:, 0, :]
            F.cross_entropy(lg, tgt1).backward()
            opt1.step()

        with torch.no_grad():
            lg_t1_after_t1 = runner.forward_tail(c1.hidden_at_hook, c1, last_k=1).logits[:, 0, :].clone()
            loss_t1_after_t1 = float(F.cross_entropy(lg_t1_after_t1, tgt1).item())
        assert loss_t1_after_t1 < 0.35 * loss_t1_init

        # Commit Task 1 branch into frozen_delta and reset fresh (A_2, B_2)
        n_rec = olora.record_task_subspace()
        assert n_rec == 1
        for _, ad in olora.adapters:
            assert isinstance(ad, OLoRAAdapterLayer)
            assert ad._has_frozen_delta is True
            assert float(ad.frozen_delta.abs().max().item()) > 1e-4
            assert float(ad.lora_B.abs().max().item()) == 0.0

        # Output immediately after record_task_subspace() MUST be bitwise identical to before!
        with torch.no_grad():
            lg_t1_post_commit = runner.forward_tail(c1.hidden_at_hook, c1, last_k=1).logits[:, 0, :]
        assert torch.allclose(lg_t1_post_commit, lg_t1_after_t1, atol=1e-5)

        # Orthogonality penalty is active (> 0) on the fresh Task-2 A_2!
        orth_before_t2 = float(olora.orthogonality_loss().item())
        assert orth_before_t2 > 0.0

        # Train Task 2 with active orthogonality penalty
        with torch.no_grad():
            loss_t2_init = float(F.cross_entropy(runner.forward_tail(c2.hidden_at_hook, c2, last_k=1).logits[:, 0, :], tgt2).item())
        opt2 = torch.optim.Adam(olora.parameters(), lr=0.04)
        for _ in range(35):
            opt2.zero_grad()
            lg = runner.forward_tail(c2.hidden_at_hook, c2, last_k=1).logits[:, 0, :]
            (F.cross_entropy(lg, tgt2) + olora.orthogonality_loss(lambda_orth=5.0)).backward()
            opt2.step()

        with torch.no_grad():
            loss_t1_after_t2 = float(F.cross_entropy(runner.forward_tail(c1.hidden_at_hook, c1, last_k=1).logits[:, 0, :], tgt1).item())
            loss_t2_after_t2 = float(F.cross_entropy(runner.forward_tail(c2.hidden_at_hook, c2, last_k=1).logits[:, 0, :], tgt2).item())
            orth_after_t2 = float(olora.orthogonality_loss().item())

        # Both Task 2 learned, orthogonality enforced, AND Task 1 strongly retained via frozen_delta!
        assert orth_after_t2 < 0.25 * orth_before_t2
        assert loss_t2_after_t2 < 0.35 * loss_t2_init
        assert loss_t1_after_t2 < 0.45 * loss_t1_init

        # get_adapted_weight_pairs() MUST include cumulative frozen_delta + current B @ A!
        pairs = olora.get_adapted_weight_pairs()
        assert len(pairs) == len(olora.adapters)
        for (_, wb, wa), (_, ad) in zip(pairs, olora.adapters):
            assert isinstance(ad, OLoRAAdapterLayer)
            assert torch.allclose(wa - wb, ad.total_delta_matrix().cpu(), atol=1e-5)
    finally:
        olora.detach()

    # LG-15: Rollback on mid-loop attach failure leaves model 100% clean!
    class _BrokenLoRA(ContinualTailLoRA):
        def _make_adapter(self, module: nn.Module) -> Any:
            if len(self._handles) >= 1:
                raise RuntimeError("injected mid-attach failure")
            return super()._make_adapter(module)

    broken = _BrokenLoRA(runner, rank=4, seed=42)
    with pytest.raises(RuntimeError, match="injected mid-attach failure"):
        broken.attach()
    assert broken._attached is False
    assert len(broken._handles) == 0
    for mod in runner.model.modules():
        assert not isinstance(mod, OLoRAAdapterLayer)


# ---------------------------------------------------------------------------
# 2. LG-02: WISEAdapter Common-Origin Shards & Masked Bias
# ---------------------------------------------------------------------------


def test_lg02_wise_common_origin_and_masked_bias() -> None:
    d_model = 32
    gen = torch.Generator().manual_seed(101)
    h_off = torch.randn(16, 6, d_model, generator=gen) * 0.2
    bg = fit_layer_background_stats(1, h_off)

    for merge_mode in ("ties", "linear"):
        wise = WISEAdapter(d_model, bg.mu_off, layer_idx=1, d_side=24, shard_density=0.5, rho_cap=1.0, merge_mode=merge_mode, seed=7)

        # Distinct directional inputs for Task 1 and Task 2
        x1 = torch.zeros(8, 4, d_model)
        x1[..., :8] = 1.5
        y1_tgt = torch.zeros(8, 4, d_model)
        y1_tgt[..., 8:16] = 0.5

        x2 = torch.zeros(8, 4, d_model)
        x2[..., 16:24] = 1.5
        y2_tgt = torch.zeros(8, 4, d_model)
        y2_tgt[..., 24:32] = 0.5

        # Train Task 1 shard
        wise.start_task_shard(seed=11)
        # Verify unmasked bias entries have ZERO effect in forward_train_shard!
        with torch.no_grad():
            wise.delta_W_down.fill_(0.1)
            wise.delta_b_up.zero_()
            dh_b0 = wise.forward_train_shard(x1) - x1
            inactive_b = wise.mask_b_up == 0.0
            assert bool(inactive_b.any().item())
            wise.delta_b_up[inactive_b] = 50.0
            dh_b_masked = wise.forward_train_shard(x1) - x1
            assert torch.allclose(dh_b0, dh_b_masked, atol=1e-6)
            wise.delta_W_down.zero_()
            wise.delta_b_up.zero_()

        opt1 = torch.optim.Adam([wise.delta_W_up, wise.delta_b_up, wise.delta_W_down], lr=0.05)
        for _ in range(60):
            opt1.zero_grad()
            dh = wise.forward_train_shard(x1) - x1
            F.mse_loss(dh, y1_tgt).backward()
            opt1.step()
        wise.commit_and_merge_shard(x1.reshape(-1, d_model), bg)

        with torch.no_grad():
            dh1_after_t1 = wise.forward_delta(x1)
            err1_t1 = float(F.mse_loss(dh1_after_t1, y1_tgt).item())
        assert err1_t1 < 0.02

        # Start Task 2 shard: MUST start from common frozen origin (zero delta!), NOT on top of Task 1 merged!
        wise.start_task_shard(seed=22)
        with torch.no_grad():
            dh_init_t2 = wise.forward_train_shard(x1) - x1
        assert float(dh_init_t2.abs().max().item()) == 0.0

        opt2 = torch.optim.Adam([wise.delta_W_up, wise.delta_b_up, wise.delta_W_down], lr=0.05)
        for _ in range(60):
            opt2.zero_grad()
            dh = wise.forward_train_shard(x2) - x2
            F.mse_loss(dh, y2_tgt).backward()
            opt2.step()
        wise.commit_and_merge_shard(x2.reshape(-1, d_model), bg)

        # Both Task 1 AND Task 2 deltas retained cleanly after merge!
        with torch.no_grad():
            dh1_after_t2 = wise.forward_delta(x1)
            dh2_after_t2 = wise.forward_delta(x2)
            # Cosine alignment with target outputs must remain strongly positive for BOTH tasks!
            cos1 = float(F.cosine_similarity(dh1_after_t2.reshape(-1, d_model), y1_tgt.reshape(-1, d_model), dim=-1).mean().item())
            cos2 = float(F.cosine_similarity(dh2_after_t2.reshape(-1, d_model), y2_tgt.reshape(-1, d_model), dim=-1).mean().item())
        assert cos1 > 0.65 and cos2 > 0.65

        # LG-09: WISEAdapter honors unified token_decay + prompt_last_positions
        gate = TokenDecayGate(mode="exponential", s0=1, decay_lambda=1.0)
        wise.set_token_decay(gate)
        with torch.no_grad():
            dh_dec = wise.forward_delta(x1, prompt_last_positions=torch.zeros((8,), dtype=torch.long))
        assert float(dh_dec[:, 3, :].abs().max().item()) < 0.5 * float(dh_dec[:, 0, :].abs().max().item())


# ---------------------------------------------------------------------------
# 3. LG-12: GRACEAdapter & GraceCosineBallGate Routing, Clamping, Shrinkage
# ---------------------------------------------------------------------------


def test_lg12_grace_nearest_active_key_clamped_tau_and_identical_shrinkage() -> None:
    d_model = 16
    # 1. Explicit adversarial routing check: Entry 0 has lower tau=0.50 (sim=0.75, excess=0.25)
    #    while Entry 1 has higher tau=0.85 (sim=0.95, excess=0.10).
    #    True GRACE MUST route to Entry 1 (nearest active key argmax(sims)), NOT Entry 0!
    k0 = F.normalize(torch.tensor([1.0, 0.0] + [0.0] * (d_model - 2)), dim=0)
    k1 = F.normalize(torch.tensor([0.5, math.sqrt(0.75)] + [0.0] * (d_model - 2)), dim=0)
    # Construct query q with sim(q, k0) ~ 0.75 and sim(q, k1) ~ 0.96
    q = F.normalize(0.35 * k0 + 0.85 * k1, dim=0)
    sim0 = float(torch.dot(q, k0).item())
    sim1 = float(torch.dot(q, k1).item())
    assert sim1 > sim0 and (sim0 - 0.50) > (sim1 - 0.85)  # confirms old argmax(sims - tau) would fail!

    grace = GRACEAdapter(d_model, center_by_bg_mean=False, threshold_mode="tight")
    grace.keys = torch.stack([k0, k1], dim=0)
    grace.taus_tight = torch.tensor([0.50, 0.85])
    grace.taus_loose = torch.tensor([0.50, 0.85])
    grace.entry_task_ids = torch.tensor([0, 1], dtype=torch.long)
    act, e_idx, t_idx = grace.route_entries(q.unsqueeze(0))
    assert bool(act[0].item()) is True
    assert int(e_idx[0].item()) == 1 and int(t_idx[0].item()) == 1

    gate = GraceCosineBallGate(d_model, threshold_mode="tight")
    gate.task_keys = torch.stack([k0, k1], dim=0)
    gate.taus_tight = torch.tensor([0.50, 0.85])
    gate.taus_loose = torch.tensor([0.50, 0.85])
    rout = gate.route(q.unsqueeze(0), top1_only=True)
    assert bool(rout.active_mask[0].item()) is True
    assert int(rout.best_task_idx[0].item()) == 1

    # 2. Clamped tau <= 1.0 - 1e-5 even under extreme anisotropic stream + d_p <= 1e-6 shrinkage!
    gen = torch.Generator().manual_seed(55)
    # Anisotropic off-topic stream clustered tightly around e_0
    base_dir = F.normalize(torch.ones(d_model), dim=0)
    h_off = base_dir.view(1, 1, -1) + 0.02 * torch.randn(16, 4, d_model, generator=gen)
    bg = fit_layer_background_stats(1, h_off)

    h_t0 = base_dir.view(1, -1) + 0.15 * F.one_hot(torch.tensor(0), d_model).float() + 0.01 * torch.randn(24, d_model, generator=gen)
    h_t1_dup = h_t0.clone()  # identical centroid (d_p == 0.0 <= 1e-6!)
    h_t2 = base_dir.view(1, -1) + 0.15 * F.one_hot(torch.tensor(1), d_model).float() + 0.01 * torch.randn(24, d_model, generator=gen)

    grace2 = GRACEAdapter(d_model, threshold_mode="loose", loose_off_std_margin=5.0, shrink_on_conflict=True)
    grace2.add_task_entries(0, h_t0, bg)
    grace2.add_task_entries(1, h_t1_dup, bg)
    grace2.add_task_entries(2, h_t2, bg)

    # All taus strictly <= 1.0 - 1e-5 (NEVER dead > 1.0!)
    assert float(grace2.taus_tight.max().item()) <= 1.0 - 1e-5 + 1e-9
    assert float(grace2.taus_loose.max().item()) <= 1.0 - 1e-5 + 1e-9
    # Identical-key collision (entries 0 & 1) was shrunk tightly instead of skipped!
    assert float(grace2.taus_tight[0].item()) >= 1.0 - 2e-5
    assert float(grace2.taus_tight[1].item()) >= 1.0 - 2e-5
    # Distinct Task 2 fires cleanly on its own samples!
    act2, _, tid2 = grace2.route_entries(h_t2)
    assert float((act2 & (tid2 == 2)).float().mean().item()) >= 0.80


# ---------------------------------------------------------------------------
# 4. LG-04 & LG-05: Zero Verbatim Split Reuse, Zero Prefix Cues, 96/96 Anchors, C3 Audit
# ---------------------------------------------------------------------------


def test_lg04_lg05_disjoint_splits_zero_shortcuts_96of96_anchors_and_c3_audit() -> None:
    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=128, use_wikitext=False)
    b1 = build_suite_b1_dataset(suite_a)
    b2 = build_suite_b2_stream(suite_a)
    c1 = build_suite_c1_stream(suite_a)
    c2 = build_suite_c2_stream(suite_a)
    c3 = build_suite_c3_stream(suite_a)

    # 1. Zero prefix cues ("C2 ... #i:", "P16 ... #i:", "#i:") anywhere in B1, B2, C1, C2, C3, T13..T16!
    cue_re = re.compile(r"(?:(?:^|\s)(?:C2|P16)\b.*#\d+:|#\d+:)")
    all_b1_b2 = [b1.compatible_task, b1.incompatible_task] + list(b2.tasks)
    for t in all_b1_b2:
        for it in t.train + t.val + t.test:
            assert cue_re.search(it.prompt) is None, f"Prefix shortcut found in {t.task_id}: {it.prompt}"
        # Zero continuation overlap across train / val / test!
        tr_c = {it.continuation.strip().lower() for it in t.train}
        va_c = {it.continuation.strip().lower() for it in t.val}
        te_c = {it.continuation.strip().lower() for it in t.test}
        assert len(tr_c & te_c) == 0, f"Continuation leak train/test in {t.task_id}"
        assert len(tr_c & va_c) == 0, f"Continuation leak train/val in {t.task_id}"
        assert len(va_c & te_c) == 0, f"Continuation leak val/test in {t.task_id}"

    for t in list(c2.tasks) + list(c2.probe_tasks_t13_t16):
        for it in t.train + t.test + t.paraphrase_test:
            assert cue_re.search(it.prompt) is None, f"Prefix shortcut found in {t.task_id}: {it.prompt}"
        tr_c = {it.continuation.strip().lower() for it in t.train}
        te_c = {it.continuation.strip().lower() for it in t.test}
        pa_c = {it.continuation.strip().lower() for it in t.paraphrase_test}
        assert len(tr_c & te_c) == 0, f"Continuation leak train/test in {t.task_id}"
        assert len(tr_c & pa_c) == 0, f"Continuation leak train/para in {t.task_id}"
        assert len(te_c & pa_c) == 0, f"Continuation leak test/para in {t.task_id}"

    # 2. 96/96 near-miss probes contain their declared shared_anchor AND 100% of source task prompts do too!
    assert len(c2.near_miss_probes) == 96
    for nm in c2.near_miss_probes:
        anc = nm.shared_anchor.lower()
        assert anc in nm.prompt.lower(), f"{nm.probe_id} missing anchor {nm.shared_anchor!r}"
        src_t = c2.tasks[nm.source_task_idx]
        for it in src_t.train + src_t.test + src_t.paraphrase_test:
            assert anc in it.prompt.lower(), f"{src_t.task_id} prompt missing anchor {nm.shared_anchor!r}"

    # 3. Clean full audits pass
    rep_p3 = verify_zero_leakage(suite_a, suite_b1=b1, suite_b2=b2, strict=True)
    assert rep_p3["zero_leakage_pass"] and rep_p3["total_overlap"] == 0
    rep_p4 = verify_p4_zero_leakage(suite_a, suite_c1=c1, suite_c2=c2, suite_c3=c3, strict=True)
    assert rep_p4["zero_leakage_pass"] and rep_p4["total_overlap"] == 0
    assert rep_p4["missing_near_miss_anchors"] == 0
    assert rep_p4["missing_task_prompt_anchors"] == 0

    # 4. Prove verify_p4_zero_leakage ALWAYS audits suite_c3 EVEN WHEN suite_c1 is passed!
    c3_bad = build_suite_c3_stream(suite_a)
    c3_bad.tasks[0].test[0] = c3_bad.tasks[0].train[0]  # Inject train->test leak ONLY into c3!
    rep_bad = verify_p4_zero_leakage(suite_a, suite_c1=c1, suite_c2=c2, suite_c3=c3_bad, strict=False)
    assert rep_bad["zero_leakage_pass"] is False
    assert rep_bad["total_overlap"] > 0


# ---------------------------------------------------------------------------
# 5. LG-06 & LG-07: Zero Cal Leak in Background Stats & Pad Masking in Off-Topic NLL
# ---------------------------------------------------------------------------


def test_lg06_fit_layer_background_stats_zero_cal_leakage() -> None:
    sae = _make_tiny_sae(d_model=32, d_sae=64)
    gen = torch.Generator().manual_seed(33)
    h1 = torch.randn(16, 6, 32, generator=gen)
    h2 = h1.clone()
    # Violently perturb ONLY the held-out second half (h_cal_raw)!
    h2[8:] = h2[8:] + 100.0 * torch.randn(8, 6, 32, generator=gen)
    cm = torch.ones((16, 6), dtype=torch.bool)

    bg1 = fit_layer_background_stats(1, h1, cm, sae=sae)
    bg2 = fit_layer_background_stats(1, h2, cm, sae=sae)
    assert bg1.off_sae_mean is not None and bg2.off_sae_mean is not None
    assert bg1.off_sae_std is not None and bg2.off_sae_std is not None
    assert bg1.off_sae_fire_rate is not None and bg2.off_sae_fire_rate is not None

    assert torch.equal(bg1.mu_off, bg2.mu_off)
    assert torch.equal(bg1.off_sae_mean, bg2.off_sae_mean)
    assert torch.equal(bg1.off_sae_std, bg2.off_sae_std)
    assert torch.equal(bg1.off_sae_fire_rate, bg2.off_sae_fire_rate)


def test_lg07_off_topic_kl_and_nll_ignores_right_padded_tokens() -> None:
    torch.manual_seed(19)
    b, k, v, s = 4, 4, 32, 8
    base_lp = F.log_softmax(torch.randn(b, k, v), dim=-1)
    steer_lg = torch.randn(b, k, v)
    pos_idx = torch.tensor([[1, 2, 3, 4], [0, 1, 2, 3], [2, 3, 4, 5], [1, 2, 3, 4]], dtype=torch.long)
    valid = torch.ones((b, k), dtype=torch.bool)
    # Row 0 has real length 5 (idx 0..4 valid, 5..7 pad), so pos=4 has next_pos=5 which is PAD!
    attn = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    ids_a = torch.randint(3, v, (b, s))
    ids_b = ids_a.clone()
    # Mutate ONLY the pad positions (attn == 0)!
    ids_b[attn == 0] = 0
    ids_a[attn == 0] = v - 1

    kl_a, ppl_a = _score_off_topic_kl_and_nll(base_lp, steer_lg, ids_a, pos_idx, valid, attention_mask=attn)
    kl_b, ppl_b = _score_off_topic_kl_and_nll(base_lp, steer_lg, ids_b, pos_idx, valid, attention_mask=attn)
    assert kl_a == kl_b
    assert ppl_a == ppl_b


# ---------------------------------------------------------------------------
# 6. LG-08 / Seam 8 / LG-09 / LG-11 / LG-19: Slicing, prompt_len=1, Decay, Guard
# ---------------------------------------------------------------------------


def test_lg08_lg09_lg11_lg19_slicing_prompt_len_one_decay_and_safe_tail() -> None:
    runner = _make_tiny_runner(d_model=32, num_layers=4, hook_layer=1)

    # LG-08: B == S square batch preserves 1D cache_position!
    b_sq = 6
    ids_sq = torch.randint(3, 64, (b_sq, b_sq))
    am_sq = torch.ones_like(ids_sq)
    cache_sq = runner.cache_prefix(ids_sq, am_sq, compute_base_tail=True)
    # LG-19: _base_probs is NOT eagerly allocated by default, while lazy .base_probs still works!
    assert cache_sq._base_probs is None
    assert cache_sq.base_probs is not None and not cache_sq.base_probs.is_inference()

    sub_sq = cache_sq.slice_batch(torch.tensor([0, 2, 4], dtype=torch.long))
    assert sub_sq.tail_ctx["cache_position"].shape == (b_sq,)
    out_sq = runner.forward_tail(sub_sq.hidden_at_hook, sub_sq)
    assert out_sq.logits.shape == (3, b_sq, 128)

    # Seam 8: AutoregressiveDecayContext handles prompt_len == 1 cleanly AND advances on dormant steps!
    gate = TokenDecayGate(mode="exponential", s0=1, decay_lambda=1.0)
    ar_ctx = AutoregressiveDecayContext(gate)
    ar_ctx.reset(prompt_len=1)
    ones = torch.ones((1, 1, 4), dtype=torch.float32)
    a0 = float(ar_ctx.step_and_scale(ones, advance=True)[0, 0, 0].item())  # prefill step (s=0)
    a1 = float(ar_ctx.step_and_scale(ones, advance=True)[0, 0, 0].item())  # decode step 1 (s=1 <= s0=1)
    a2 = float(ar_ctx.step_and_scale(ones, advance=True)[0, 0, 0].item())  # decode step 2 (s=2 -> exp(-1))
    assert abs(a0 - 1.0) < 1e-6 and abs(a1 - 1.0) < 1e-6 and abs(a2 - math.exp(-1.0)) < 1e-6
    assert ar_ctx.advance_for_seq_len(1) == 3  # dormant step still advances cleanly!

    # Seam 8 + LG-09: prompt_len == 1 decode AND auto-resolution of mod.token_decay when decay_gate=None!
    h_off = torch.randn(8, 4, 32)
    bg = fit_layer_background_stats(1, h_off)
    rtr = ShrinkageLDAGate(bg)
    rtr.register_task(torch.randn(12, 32) + 2.0, bg)
    kv = KVFreeResidualGraft(rtr, bg.mu_off, layer_idx=1, rank=2, rho_cap=0.5, token_decay=gate)
    kv.add_task_module(seed=5)
    with torch.no_grad():
        kv.modules_list[0].W_val.fill_(0.2)
        kv.modules_list[0].b.fill_(0.5)

    # Runner decode with single-token prompt (max_prompt_length=1 -> prompt_len==1!)
    gens = generate_grafted_with_decay(runner, ["hello"], graft_mod=kv, decay_gate=None, max_new_tokens=3, max_prompt_length=1)
    assert len(gens) == 1 and isinstance(gens[0], str)

    ens = MultiLayerGraftEnsemble({1: kv})
    gens_ml = ens.generate_grafted(runner, ["hello"], max_new_tokens=3, max_prompt_length=1, decay_gate=None)
    assert len(gens_ml) == 1 and gens_ml[0] == gens[0]

    # LG-11: SafeTailEvaluator handles empty layer_grafts={} as ungrafted AND threads prompt_last_positions!
    safe = SafeTailEvaluator(runner)
    out_empty = safe.forward_tail_safe(cache_sq.hidden_at_hook, cache_sq, layer_grafts={})
    assert torch.allclose(out_empty.logits.float(), cache_sq.base_logits.float(), atol=1e-5)

    out_with_p = safe.forward_tail_safe(
        cache_sq.hidden_at_hook,
        cache_sq,
        layer_grafts={1: kv},
        prompt_last_positions=torch.zeros((b_sq,), dtype=torch.long),
    )
    assert out_with_p.logits.shape == cache_sq.base_logits.shape


# ---------------------------------------------------------------------------
# 7. LG-21, LG-22, LG-29 (Seam 7): NaN Safety & 2D Active Token Fraction
# ---------------------------------------------------------------------------


def test_lg21_lg22_lg29_nan_safety_and_2d_active_frac() -> None:
    # LG-29 (Seam 7): NaN inputs MUST return nan (NEVER p = 0.0!)
    sf = paired_sign_flip_test([1.0, float("nan"), 2.0], [0.5, 0.5, 0.5])
    assert math.isnan(sf["p_two_sided"]) and math.isnan(sf["p_one_sided_a_gt_b"]) and math.isnan(sf["diff_mean"])

    wx = exact_wilcoxon_signed_rank([1.0, float("nan"), 2.0], [0.5, 0.5, 0.5])
    assert math.isnan(wx["p_two_sided"]) and math.isnan(wx["w_plus"])

    bc = paired_bootstrap_ci([1.0, float("nan"), 2.0], [0.5, 0.5, 0.5], n_resamples=100)
    assert math.isnan(bc["mean_diff"]) and math.isnan(bc["ci_low"]) and math.isnan(bc["ci_high"])

    # LG-21: NullAnchorGraftObserver ignores NaN/Inf candidates cleanly!
    obs = NullAnchorGraftObserver(d_prime=8, num_groups=1, n_null=8, num_features=16, lengthscales=(0.5,), seed=42)
    cand_z = torch.randn(4, 8)
    cand_z[0, 0] = float("nan")
    cand_z[1, 1] = float("inf")
    prag = torch.tensor([float("nan"), 1.0, 0.5, 0.2], dtype=torch.float64)
    res = obs.select_batch_parents(cand_z, m_parents=2, pragmatic_scores=prag)
    assert 0 not in res.selected_indices and 1 not in res.selected_indices
    assert all(i in (2, 3) for i in res.selected_indices)

    # LG-22: 2D active_token_frac denominator respects content_mask sum (never > 1.0!)
    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=8).fit(
        torch.randn(32, 16, generator=torch.Generator().manual_seed(9))
    )
    atoms = F.normalize(torch.randn(4, 16), dim=-1)
    router = nn.Linear(8, 4)
    with torch.no_grad():
        router.weight.fill_(2.0)
        router.bias.fill_(5.0)
    graft = SAESpanResidualGraft(router, atoms, w_hook, gamma_tilde=0.2, tau_gate=0.1, delta_dz=0.05, rho=0.5)
    h2d = torch.ones(10, 16)
    cm2d = torch.tensor([True, True, False, False, False, False, False, False, False, False])
    det = graft.forward_detailed(h2d, cm2d)
    assert 0.0 <= det.active_token_frac <= 1.0
    assert abs(det.active_token_frac - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 8. LG-13 / LG-14 / LG-17: Unified P4 Hypothesis Scorer & Script Smoke Checks
# ---------------------------------------------------------------------------


def _make_mock_p4_runs(seeds: list[int], *, gpt2_rep3_kv_decay: float = 0.05, ufr_bwt: float = 0.04) -> tuple[Any, ...]:
    c1_runs, c2_runs, c3_runs = [], [], []
    c1_by_seed: dict[str, Any] = {}
    c2_by_seed: dict[str, Any] = {}
    for s in seeds:
        c1_runs.append(
            {
                "hook_layer": 20,
                "kv_r4_arm": "kv_free_r4_l20",
                "coherence": {
                    "primary_m64": {"mean_cross_op_norm": 0.45},
                    "gs1_16k_l0_38_m64": {"mean_cross_op_norm": 0.62},
                },
                "arms": {
                    "dyn_sae_m16": {"summary": {"avg_current_top1_t1_t6": 0.55}},
                    "dyn_sae_m64": {"summary": {"avg_current_top1_t1_t6": 0.72}},
                    "dyn_sae_m256": {
                        "summary": {
                            "avg_current_top1_t1_t6": 0.85,
                            "final_avg_top1_t1_t6": 0.84,
                            "final_bwt_top1_t0_t5": 0.01,  # positive BWT -> 0 forgetting!
                            "final_forget_kl_t0_t5": 0.01,
                            "t6_wiki_kl": 0.001,
                            "max_wiki_ppl_ratio": 1.005,
                            "t6_integrity_delta_vs_base": 0.0,
                        }
                    },
                    "l1_radius_only_k8_rho100": {"summary": {"avg_current_top1_t1_t6": 0.30}},
                    "kv_free_r4_l20": {"summary": {"avg_current_top1_t1_t6": 0.86}},
                    "p3_loreft_r4": {"summary": {"final_avg_top1_t1_t6": 0.55, "final_forget_kl_t0_t5": 0.30}},
                    "p3_continual_olora_qv": {"summary": {"final_avg_top1_t1_t6": 0.58, "final_forget_kl_t0_t5": 0.25}},
                    "p3_continual_lora_qv": {"summary": {"final_avg_top1_t1_t6": 0.52, "final_forget_kl_t0_t5": 0.35}},
                },
                "dark_matter_audits": {
                    "dyn_sae_m256": {"lift_normalized_edit_norm": 0.10},
                    "kv_free_r4_l20": {
                        "lift_normalized_edit_norm": 0.06,
                        "engels_dm_ratio_factor": 2.2,
                        "by_m": {
                            "256": {
                                "cos_psi": 0.58,
                                "proj_norm_deficit": 0.42,
                                "sin_psi": 0.81,
                                "sin2_psi": 0.66,
                                "excess_cos_over_null": 0.10,
                                "excess_sin2_over_null": 0.05,
                            }
                        },
                    },
                    "kv_free_r4_vs_gs1_16k_l0_38": {
                        "by_m": {"256": {"cos_psi": 0.50, "excess_cos_over_null": 0.02}},
                    },
                },
                "token_decay_4tok_parity": {"kv_free_r4_l20": {"final_top1_diff": 0.0}},
            }
        )
        c2_runs.append(
            {
                "arms": {
                    "dyn_sae_m256_hybrid": {
                        "summary": {
                            "final_avg_top1_t1_t12": 0.80,
                            "final_bwt_top1_t1_t11": -0.01,
                            "final_forget_kl_t1_t11": 0.02,
                            "para_top1": 0.72,
                            "para_route_recall": 0.88,
                            "para_pair_collision": 0.04,
                            "near_miss_kl": 0.005,
                            "t12_wiki_kl": 0.002,
                            "max_wiki_ppl_ratio": 1.01,
                        }
                    },
                    "wise_dual_memory": {"summary": {"final_avg_top1_t1_t12": 0.55, "para_top1": 0.45, "near_miss_kl": 0.05}},
                    "loreft_r4": {"summary": {"final_avg_top1_t1_t12": 0.50, "near_miss_kl": 0.08}},
                    "continual_olora_qv": {"summary": {"final_avg_top1_t1_t12": 0.55, "near_miss_kl": 0.07}},
                    "continual_lora_qv": {"summary": {"final_avg_top1_t1_t12": 0.48}},
                    "grace_codebook": {"summary": {"para_top1": 0.52, "para_route_recall": 0.60, "near_miss_kl": 0.01}},
                    "grace_codebook_loose": {"summary": {"near_miss_kl": 0.04}},
                    "pure_sae_soft_key": {"summary": {"para_pair_collision": 0.14}},
                }
            }
        )
        c3_runs.append(
            {
                "arms": {
                    "shared_ufr_adam": {
                        "summary": {
                            "final_avg_top1_t1_t6": 0.78,
                            "final_bwt_top1_t0_t5": ufr_bwt,  # Positive BWT test!
                            "final_forget_kl_t0_t5": 0.08,
                            "structural_mask_overlap_invariant": 0.02,
                            "live_w2_support_overlap": 0.02,
                        }
                    },
                    "shared_randsparse_adam": {
                        "summary": {
                            "final_avg_top1_t1_t6": 0.62,
                            "final_bwt_top1_t0_t5": -0.05,
                            "final_forget_kl_t0_t5": 0.20,
                            "structural_mask_overlap_invariant": 0.94,
                            "live_w2_support_overlap": 0.94,
                        }
                    },
                    "shared_dense_adam": {
                        "summary": {
                            "final_avg_top1_t1_t6": 0.58,
                            "final_bwt_top1_t0_t5": -0.08,
                            "final_forget_kl_t0_t5": 0.30,
                        }
                    },
                    "shared_ufr_momsgd": {"summary": {"final_forget_kl_t0_t5": 0.02}},
                    "shared_randsparse_momsgd": {"summary": {"final_forget_kl_t0_t5": 0.12}},
                }
            }
        )
        c1_by_seed[str(s)] = {
            "auditors": {
                "pythia_160m": {
                    "arms": {
                        "base": {"rep3_on": 0.06, "blind_fluency_pass_rate": 0.95, "collapse_rate_on": 0.0},
                        "dyn_sae_m256": {"rep3_on": 0.08, "blind_fluency_pass_rate": 0.92, "collapse_rate_on": 0.0},
                        "kv_free_r4_l20": {"rep3_on": 0.25, "blind_fluency_pass_rate": 0.70, "collapse_rate_on": 0.0},
                        "kv_free_r4_decay": {"rep3_on": 0.07, "blind_fluency_pass_rate": 0.92, "collapse_rate_on": 0.0},
                    }
                },
                "gpt2": {
                    "arms": {
                        "base": {"rep3_on": 0.06, "blind_fluency_pass_rate": 0.95, "collapse_rate_on": 0.0},
                        "dyn_sae_m256": {"rep3_on": 0.08, "blind_fluency_pass_rate": 0.92, "collapse_rate_on": 0.0},
                        "kv_free_r4_l20": {"rep3_on": 0.25, "blind_fluency_pass_rate": 0.70, "collapse_rate_on": 0.0},
                        "kv_free_r4_decay": {
                            "rep3_on": gpt2_rep3_kv_decay,
                            "blind_fluency_pass_rate": 0.92,
                            "collapse_rate_on": 0.0,
                        },
                    }
                },
            }
        }
        c2_by_seed[str(s)] = {
            "auditors": {
                "pythia_160m": {"arms": {"dyn_sae_m256_hybrid_decay": {"off_exact_text_match": 0.96}}},
                "gpt2": {"arms": {"dyn_sae_m256_hybrid_decay": {"off_exact_text_match": 0.94}}},
            }
        }
    return c1_runs, c2_runs, c3_runs, {"by_seed": c1_by_seed}, {"by_seed": c2_by_seed}


def test_lg13_unified_p4_hypothesis_scoring_and_script_compilation() -> None:
    # 1. Dynamic len(seeds) == 3 (NOT hardcoded == 5!) + positive BWT (+0.04) treated as 0.0 forgetting!
    seeds3 = [42, 137, 256]
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds3, gpt2_rep3_kv_decay=0.07, ufr_bwt=0.04)
    sc = score_pre_registered_hypotheses(
        seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, control_sae_names=("gs1_16k_l0_38",), n_boot=200
    )
    assert sc["P4-H1"]["verdict"] == "PASS (GO)"
    assert sc["P4-H2"]["verdict"] == "PASS (GO)"
    assert sc["P4-H3"]["verdict"] == "PASS (GO)"
    assert sc["P4-H4"]["verdict"] == "PASS (GO)"
    assert sc["P4-H5"]["verdict"] == "PASS (GO)"
    assert sc["P4-H4"]["metrics"]["ufr_adam_forgetting_mag"]["mean"] == 0.0

    # 2. Prove GPT-2 IS genuinely averaged into P4-H2 (degrading GPT-2 alone flips P4-H2 to FAIL!)
    c1_r2, c2_r2, c3_r2, c1_b2, c2_b2 = _make_mock_p4_runs(seeds3, gpt2_rep3_kv_decay=0.60, ufr_bwt=0.04)
    sc2 = score_pre_registered_hypotheses(seeds3, c1_r2, c2_r2, c3_r2, c1_b2, c2_b2, n_boot=200)
    assert sc2["P4-H2"]["verdict"] == "FAIL (NO-GO)"

    # 3. Compile check ALL owned Paper 3 & Paper 4 scripts + CLI --help smoke checks on unified P4 wrappers!
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    owned_scripts = [
        "run_p3_phase0_sanity.py",
        "run_p3_suite_a_gemma2.py",
        "run_p3_suite_a_gemma3.py",
        "run_p3_suite_b_gemma2.py",
        "run_p3_suite_b_gemma3.py",
        "run_p4_all_gemma2.py",
        "run_p4_all_gemma3.py",
        "run_p4_phase0_preflight.py",
        "run_p4_plasticity_diag.py",
    ]
    for sname in owned_scripts:
        py_compile.compile(str(scripts_dir / sname), doraise=True)

    for wrapper in ("run_p4_all_gemma3.py", "run_p4_all_gemma2.py"):
        proc = subprocess.run(
            [sys.executable, str(scripts_dir / wrapper), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--config" in proc.stdout and "--resume" in proc.stdout


def test_p4_runner_core_training_and_eval_helpers_smoke() -> None:
    """Exercise every p4_runner_core cache/train/eval helper end-to-end on tiny Gemma-3."""
    from llm_efe_picbreeder.grafting.benchmark_suites import PromptContinuationItem
    from llm_efe_picbreeder.plasticity.baselines_p4 import ContinualPEFTController
    from llm_efe_picbreeder.plasticity.p4_runner_core import (
        _gather_pred_h,
        _pad_split_to_seq_len,
        cache_off_topic_split,
        cache_prompt_continuation_split,
        eval_continuation_split,
        eval_off_topic_kl,
        train_grace_task,
        train_modular_single_task,
        train_multilayer_ensemble_task,
        train_peft_task,
        train_wise_task,
    )

    runner = _make_tiny_runner(d_model=32, num_layers=4, hook_layer=1)
    safe_eval = SafeTailEvaluator(runner)
    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=8).fit(
        torch.randn(32, 32, generator=torch.Generator().manual_seed(7))
    )

    items = [
        PromptContinuationItem(0, "t1", "p1", "alpha beta gamma", "delta epsilon"),
        PromptContinuationItem(0, "t1", "p2", "alpha beta zeta", "delta theta"),
        PromptContinuationItem(0, "t1", "p3", "alpha beta eta", "delta iota"),
    ]
    off_texts = ["unrelated prose one two three four", "another random passage five six seven"]
    tr_pack = cache_prompt_continuation_split(
        runner, safe_eval, items, w_hook=w_hook, multilayer_sites=(1, 2), compute_base_tail=True, tag="smoke_tr"
    )
    off_pack = cache_off_topic_split(
        runner, safe_eval, off_texts, w_hook=w_hook, multilayer_sites=(1, 2), tag="smoke_off"
    )
    assert tr_pack["u"] is not None and off_pack["u"] is not None
    assert off_pack["cache"].valid_last_k_indices is not None and off_pack["cache"].valid_last_k_mask is not None

    bg1 = fit_layer_background_stats(1, off_pack["h_layers"][1], content_mask=off_pack["cache"].content_mask)
    bg2 = fit_layer_background_stats(2, off_pack["h_layers"][2], content_mask=off_pack["cache"].content_mask)
    h_pred1 = _gather_pred_h(tr_pack, 1)
    h_pred2 = _gather_pred_h(tr_pack, 2)

    # 1. DynamicModularSAEGraft + train_modular_single_task + eval
    rtr1 = ShrinkageLDAGate(bg1)
    rtr1.register_task(h_pred1, bg1)
    atoms = F.normalize(torch.randn(8, 32, generator=torch.Generator().manual_seed(11)), dim=-1)
    dyn = DynamicModularSAEGraft(rtr1, bg1.mu_off, layer_idx=1, read_rank=2, rho_cap=0.5)
    dyn.add_task_module(atoms, seed=1)
    tr_dyn = train_modular_single_task(runner, dyn, 0, tr_pack, steps=2, batch_size=2, lr=0.01, seed=1)
    assert math.isfinite(tr_dyn["train_ce_end"])
    ev_dyn, _ = eval_continuation_split(safe_eval, tr_pack, single_mod=dyn, tag="smoke_dyn")
    off_dyn = eval_off_topic_kl(safe_eval, off_pack, single_mod=dyn, tag="smoke_dyn_off")
    assert math.isfinite(ev_dyn["top1_acc"]) and math.isfinite(off_dyn["mean_kl"])

    # 2. MultiLayerGraftEnsemble + train_multilayer_ensemble_task + eval
    rtr2 = ShrinkageLDAGate(bg2)
    rtr2.register_task(h_pred2, bg2)
    dyn2 = DynamicModularSAEGraft(rtr2, bg2.mu_off, layer_idx=2, read_rank=2, rho_cap=0.5)
    dyn2.add_task_module(atoms, seed=2)
    ens = MultiLayerGraftEnsemble({1: dyn, 2: dyn2})
    tr_ml = train_multilayer_ensemble_task(runner, ens, 0, tr_pack, steps=2, batch_size=2, lr=0.01, seed=2)
    assert math.isfinite(tr_ml["train_ce_end"])
    ev_ml, _ = eval_continuation_split(safe_eval, tr_pack, layer_grafts=ens.as_layer_dict(), tag="smoke_ml")
    assert math.isfinite(ev_ml["top1_acc"])

    # 3. GRACEAdapter + train_grace_task
    grace = GRACEAdapter(32, layer_idx=1, rho_cap=0.5)
    e_ids = grace.add_task_entries(0, h_pred1, bg1, seed=3)
    tr_g = train_grace_task(runner, grace, e_ids, tr_pack, steps=2, batch_size=2, lr=0.01, seed=3)
    assert math.isfinite(tr_g["train_ce_end"])

    # 4. WISEAdapter + train_wise_task
    wise = WISEAdapter(32, bg1.mu_off, layer_idx=1, d_side=8, shard_density=0.5, rho_cap=0.5, seed=4)
    wise.start_task_shard(seed=4)
    tr_w = train_wise_task(runner, wise, tr_pack, steps=2, batch_size=2, lr=0.01, seed=4)
    wise.commit_and_merge_shard(h_pred1, bg1)
    assert math.isfinite(tr_w["train_ce_end"])

    # 5. ContinualPEFTController (O-LoRA) + _pad_split_to_seq_len + train_peft_task (fused on+off!)
    max_s = max(tr_pack["cache"].seq_len, off_pack["cache"].seq_len)
    tr_pad = _pad_split_to_seq_len(runner, tr_pack, max_s)
    off_pad = _pad_split_to_seq_len(runner, off_pack, max_s)
    with ContinualPEFTController("olora_qv", runner, rank=2, alpha=4.0, lambda_orth=0.5, seed=5) as ctl:
        tr_p = train_peft_task(runner, ctl, tr_pad, off_pad, steps=2, batch_size=2, off_batch_size=2, lr=0.01, seed=5)
        assert math.isfinite(tr_p["train_ce_end"]) and math.isfinite(tr_p["train_off_kl_end"])
        ctl.on_task_complete()


def test_p4_c1_c3_zero_stale_p3_json_and_fresh_cumulative_olora(tmp_path: Path) -> None:
    """Verify Paper 4 C1/C3 NEVER load pre-fix Paper 3 JSONs & run fresh LG-01/LG-04 arms."""
    import copy
    import json

    import yaml

    from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
    from llm_efe_picbreeder.grafting.benchmark_suites import SKILL_NAMES
    from llm_efe_picbreeder.plasticity import p4_runner_core as core
    from llm_efe_picbreeder.plasticity.dynamic_sae_graft import recruit_nested_sae_atoms

    # 1. Stale P3 Suite B JSON loader is completely removed from p4_runner_core!
    assert not hasattr(core, "_load_p3_anchors")

    # 2. Build tiny synthetic Gemma-3 + clean LG-04 disjoint Suite C1 / C3 slices
    runner = _make_tiny_runner(d_model=32, num_layers=4, hook_layer=1)
    safe_eval = SafeTailEvaluator(runner)
    sae = _make_tiny_sae(d_model=32, d_sae=256, seed=19)
    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=8).fit(
        torch.randn(64, 32, generator=torch.Generator().manual_seed(11))
    )
    atoms_8 = F.normalize(sae.W_dec[:8].clone(), p=2, dim=-1)
    atom_bank = CuratedAtomBank(
        skill_names=list(SKILL_NAMES),
        sae_feature_ids=torch.arange(8, dtype=torch.long),
        decoder_atoms=atoms_8,
        causal_lifts=torch.ones(8),
        on_ppl_ratios=torch.ones(8),
        off_topic_kls=torch.zeros(8),
        off_topic_ppl_ratios=torch.ones(8),
        top_logit_lens_tokens=[["tok"]] * 8,
        mutual_coherence=0.1,
        gershgorin_bound=1.1,
        gram_matrix=atoms_8 @ atoms_8.T,
        rho_cal=0.05,
    )

    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=64, use_wikitext=False)
    c1_full = build_suite_c1_stream(suite_a)
    c3_full = build_suite_c3_stream(suite_a)
    # Trim split item counts for a fast (~2s) end-to-end smoke while keeping clean LG-04 disjoint pools
    c1 = copy.deepcopy(c1_full)
    for t in c1.tasks:
        t.train = t.train[:4]
        t.test = t.test[:4]
    c1.dormancy_train_texts = c1.dormancy_train_texts[:8]
    c1.off_test_texts = c1.off_test_texts[:8]
    c1.integrity_probe_32 = c1.integrity_probe_32[:6]
    c3 = copy.deepcopy(c3_full)
    c3.tasks = c1.tasks
    c3.dormancy_train_texts = c1.dormancy_train_texts
    c3.off_test_texts = c1.off_test_texts
    c3.integrity_probe_32 = c1.integrity_probe_32

    t0_evo_items = [suite_a.evo_v0[s][0] for s in SKILL_NAMES]
    t0_test_items = [suite_a.test_std[s][0] for s in SKILL_NAMES]
    splits: dict[str, Any] = {
        "t0_evo": core.cache_prompt_continuation_split(
            runner, safe_eval, t0_evo_items, w_hook=w_hook, max_length=24, compute_base_tail=False, tag="t0_evo"
        ),
        "t0_test": core.cache_prompt_continuation_split(
            runner, safe_eval, t0_test_items, w_hook=w_hook, max_length=24, compute_base_tail=True, tag="t0_test"
        ),
        "off_dorm": core.cache_off_topic_split(
            runner, safe_eval, c1.dormancy_train_texts, w_hook=w_hook, max_length=24, last_k=4, tag="off_dorm"
        ),
        "off_test_wiki": core.cache_off_topic_split(
            runner, safe_eval, c1.off_test_texts, w_hook=w_hook, max_length=24, last_k=4, tag="off_wiki"
        ),
        "integrity_32": core.cache_integrity_probe(
            runner, safe_eval, c1.integrity_probe_32, w_hook=w_hook, max_length=28, max_target_tokens=4
        ),
    }
    for i_t, task in enumerate(c1.tasks, start=1):
        splits[f"t{i_t}_train"] = core.cache_prompt_continuation_split(
            runner, safe_eval, task.train, w_hook=w_hook, max_length=24, compute_base_tail=False, tag=f"t{i_t}_tr"
        )
        splits[f"t{i_t}_test"] = core.cache_prompt_continuation_split(
            runner, safe_eval, task.test, w_hook=w_hook, max_length=24, compute_base_tail=True, tag=f"t{i_t}_te"
        )

    bg1 = fit_layer_background_stats(1, splits["off_dorm"]["h_layers"][1], splits["off_dorm"]["cache"].content_mask, sae=sae)
    base_integrity = core.evaluate_integrity_probe_base(splits["integrity_32"])
    m0_base, lg0_base = core.eval_continuation_split(safe_eval, splits["t0_test"], single_mod=None, tag="b_t0", return_logits=True)
    wk0_base = core.eval_off_topic_kl(safe_eval, splits["off_test_wiki"], single_mod=None, tag="b_wk")
    assert lg0_base is not None
    base_step0_cache = {"t0_metrics": m0_base, "t0_logits": lg0_base.detach().clone(), "wiki": wk0_base}

    recruited: list[dict[int, torch.Tensor]] = []
    for i_t in range(1, 7):
        h_tr = core._gather_pred_h(splits[f"t{i_t}_train"], 1)
        _, atoms_by_m, _ = recruit_nested_sae_atoms(bg1, sae, h_tr, m_values=(8, 16, 64, 256), lambda_bg=2.0)
        recruited.append(atoms_by_m)

    cfg: dict[str, Any] = {
        "model": {"hook_layer": 1, "multilayer_sites": [1]},
        "routing": {
            "shrinkage": 1.0,
            "sae_weight": 0.35,
            "key_atoms_per_task": 8,
            "lambda_bg": 2.0,
            "std_margin": 0.60,
            "pos_blend": 0.25,
            "beta_soft": 2.0,
            "t0_anchor_gamma": 0.85,
            "use_union_bound": False,
            "alpha_fp": 0.01,
            "grace_tight_quantile": 0.15,
            "grace_loose_std_margin": 0.60,
        },
        "token_decay": {"mode": "exponential", "s0": 3, "decay_lambda": 0.5, "min_alpha_cutoff": 0.0},
        "suite_c1": {
            "batch_size": 4,
            "steps_per_task": 2,
            "max_length": 24,
            "rho_cap": 1.0,
            "read_rank": 2,
            "m_grid": [16, 64, 256],
            "kv_ranks": [4],
            "lr_modular": 0.01,
            "lr_grace": 0.01,
            "lr_wise": 0.01,
            "wise_d_side": 8,
            "wise_shard_density": 0.5,
            "wise_merge_mode": "ties",
            "gen_max_new_tokens": 4,
            "gen_batch_size": 8,
            "lora_rank": 2,
            "lora_alpha": 4.0,
            "lr_loreft": 0.005,
            "lr_lora": 0.005,
            "lambda_off_kl": 1.0,
            "lambda_olora_orth": 0.5,
        },
        "suite_c3": {
            "batch_size": 4,
            "steps_per_task": 1,
            "n_tasks": 6,
            "in_per_task": 4,
            "hid_per_task": 2,
            "atoms_per_task": 64,
            "rho_cap": 1.0,
            "tau_gate": 0.15,
            "delta_dz": 0.05,
            "tau_margin": 0.10,
            "leaky_ste_eps": 0.05,
            "input_scale": 4.0,
            "bridge_frac_ablation": 0.05,
            "lr_adam": 0.01,
            "lr_sgd": 0.05,
            "sgd_momentum": 0.9,
            "lambda_dorm": 1.0,
        },
    }

    base_weights_before = [p.detach().clone() for p in runner.model.parameters()]

    # Run Suite C1 completely fresh with ZERO p3_suite_b_* files!
    res_c1 = core.run_suite_c1_seed(
        42,
        cfg,
        runner,
        safe_eval,
        {1: sae},
        {},
        atom_bank,
        w_hook,
        c1,
        splits,
        {1: bg1},
        {},
        {1: recruited},
        {},
        base_integrity,
        base_step0_cache,
        p3_a_ckpt_dir=None,
    )

    # Base model weights 100% restored after LoRA & O-LoRA!
    for p_now, p_ref in zip(runner.model.parameters(), base_weights_before):
        assert torch.equal(p_now.detach(), p_ref)

    # All 4 P3 comparison arms ran FRESH post-audit on clean LG-04 splits
    for fresh_arm in ("p3_ufr_adam", "p3_loreft_r4", "p3_continual_olora_qv", "p3_continual_lora_qv"):
        assert fresh_arm in res_c1["arms"]
        assert res_c1["arms"][fresh_arm]["source"] == "fresh_clean_c1_post_audit"
        assert len(res_c1["arms"][fresh_arm]["steps"]) == 7
        assert math.isfinite(float(res_c1["arms"][fresh_arm]["summary"]["final_avg_top1_t1_t6"]))
        assert fresh_arm in res_c1["generation_samples"]["samples"]
        assert len(res_c1["generation_samples"]["samples"][fresh_arm]["on_completions"]) == len(
            res_c1["generation_samples"]["on_prompts"]
        )

    # Confirm LG-01 true cumulative frozen_delta O-LoRA ran across all 6 tasks!
    olora_ext = res_c1["arms"]["p3_continual_olora_qv"]["extras"]
    assert olora_ext["olora_recorded_tasks"] == 6
    assert olora_ext["olora_all_adapters_frozen_delta"] is True
    assert olora_ext["olora_frozen_delta_abs_max"] > 0.0

    # Confirm generation prompts come strictly from clean LG-04 c1 / t0_test pools and base was freshly generated
    valid_on_prompts = {it.prompt for t in c1.tasks for it in t.test} | {it.prompt for it in t0_test_items}
    assert all(p in valid_on_prompts for p in res_c1["generation_samples"]["on_prompts"])
    assert "base" in res_c1["generation_samples"]["samples"]

    # 3. Suite C3 reads fresh c1_seed_42.json when present and stays cleanly optional when absent!
    core.atomic_write_json(tmp_path / "c1_seed_42.json", res_c1)
    res_c3_with = core.run_suite_c3_seed(
        42, cfg, runner, safe_eval, c3, splits, bg1, recruited, base_integrity, base_step0_cache, c1_runs_dir=tmp_path
    )
    assert res_c3_with["p3_low_rho_anchors"]["p3_ufr_adam"]["final_avg_top1_t1_t6"] == pytest.approx(
        res_c1["arms"]["p3_ufr_adam"]["summary"]["final_avg_top1_t1_t6"]
    )
    res_c3_without = core.run_suite_c3_seed(
        42,
        cfg,
        runner,
        safe_eval,
        c3,
        splits,
        bg1,
        recruited,
        base_integrity,
        base_step0_cache,
        c1_runs_dir=tmp_path / "nonexistent_dir",
    )
    assert res_c3_without["p3_low_rho_anchors"] == {}

    # 4. --dry-run passes with ZERO outputs/p3_suite_b_*/runs/seed_*.json files present!
    fake_phase0 = tmp_path / "phase0.pt"
    fake_phase0.write_bytes(b"ok")
    dry_cfg = {
        "experiment": {
            "name": "p4_dry_no_p3b",
            "seeds": [42, 137],
            "output_root": str(tmp_path / "out_dry"),
            "p3_phase0_artifacts": str(fake_phase0),
            # Intentionally point p3_suite_a_ckpt_dir to absent / unset and NO p3_suite_b_runs_dir at all!
            "use_wikitext": False,
        }
    }
    dry_cfg_path = tmp_path / "dry.yaml"
    dry_cfg_path.write_text(yaml.safe_dump(dry_cfg), encoding="utf-8")
    dry_res = core.run_p4_cli(str(dry_cfg_path), argv=["--config", str(dry_cfg_path), "--dry-run"])
    assert dry_res is not None and dry_res["dry_run"] is True and dry_res["zero_leakage"]["total_overlap"] == 0

    # 5. Summary figures & CSV helpers handle summarize_seeds's "sd_ddof1" key cleanly (no KeyError: 'sd')!
    mock_agg = {"dyn_sae_m256": {"final_avg_top1_t1_t6": core.summarize_seeds([0.80, 0.82])}}
    mock_agg_c2 = {"dyn_sae_m256_hybrid": {"final_avg_top1_t1_t12": core.summarize_seeds([0.75, 0.77])}}
    figs = core._make_summary_figures("test_tag", mock_agg, mock_agg_c2, mock_agg, tmp_path / "figs")
    assert set(figs.keys()) == {"c1", "c2", "c3"}
    csv_out = tmp_path / "summary.csv"
    core._write_summary_csv(mock_agg, mock_agg_c2, mock_agg, csv_out)
    assert "dyn_sae_m256" in csv_out.read_text(encoding="utf-8")


def test_p4_none_lift_normalized_edit_norm_is_non_win_and_json_safe(tmp_path: Path) -> None:
    """Negative-lift arms store lift_normalized_edit_norm=None; scorer/JSON/report/figures must not crash."""
    import json
    import matplotlib

    matplotlib.use("Agg")
    from llm_efe_picbreeder.plasticity import p4_runner_core as core

    seeds5 = [42, 137, 256, 512, 1024]

    # (a) ALL 5 seeds None for both arms -> 0 wins, JSON-safe N/A summary, no crash.
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds5)
    for r in c1_r:
        r["dark_matter_audits"]["dyn_sae_m256"]["lift_normalized_edit_norm"] = None
        r["dark_matter_audits"]["kv_free_r4_l20"]["lift_normalized_edit_norm"] = None
    sc = score_pre_registered_hypotheses(seeds5, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    m = sc["P4-H2"]["metrics"]
    assert m["norm_save_20pct_wins"] == "0/5"
    assert m["lift_norm_saving_frac"]["n_valid"] == 0
    assert m["lift_norm_saving_frac"]["mean"] is None and m["lift_norm_saving_frac"]["sd_ddof1"] is None
    assert sc["P4-H2"]["criteria"]["c1_dark_matter_efficiency"] is False

    # (b) JSON serializer with allow_nan=False (strict) succeeds.
    json.dumps(sc, allow_nan=False)
    out_json = tmp_path / "summary.json"
    core.atomic_write_json(out_json, {"hypotheses": sc})
    assert "NaN" not in out_json.read_text(encoding="utf-8")

    # (c) Report writer prints N/A cleanly.
    summary = {
        "model_id": "tiny",
        "timestamp_utc": "2026-01-01T00:00:00Z",
        "seeds": seeds5,
        "zero_leakage": {"total_overlap": 0},
        "hypotheses": sc,
    }
    md = tmp_path / "REPORT.md"
    core._write_markdown_report(summary, md)
    assert "N/A (negative test lift)" in md.read_text(encoding="utf-8")

    # (d) CSV + figure builder tolerate None / missing means.
    agg_ok = {"armA": {"final_avg_top1_t1_t6": {"mean": 0.8, "sd_ddof1": 0.01}}}
    agg_none = {
        "armA": {"final_avg_top1_t1_t6": {"mean": 0.8, "sd_ddof1": 0.01}},
        "armB": {"final_avg_top1_t1_t6": {"mean": None, "sd_ddof1": None, "n_valid": 0}},
    }
    core._write_summary_csv(agg_none, agg_ok, agg_ok, tmp_path / "s.csv")
    figs = core._make_summary_figures("tiny", agg_none, {"armA": {"final_avg_top1_t1_t12": {"mean": 0.7}}}, agg_ok, tmp_path / "figs")
    assert set(figs) == {"c1", "c2", "c3"}

    # (e) Mixed: seed 0 valid win (0.06 vs 0.10 -> 40% saving), others None / non-finite / <=0 -> non-wins.
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds5)
    bad = [None, None, float("nan"), 0.0, -1.0]
    for r, b in zip(c1_r[1:], bad[:4]):
        r["dark_matter_audits"]["kv_free_r4_l20"]["lift_normalized_edit_norm"] = b
    c1_r[4]["dark_matter_audits"]["dyn_sae_m256"]["lift_normalized_edit_norm"] = None
    sc2 = score_pre_registered_hypotheses(seeds5, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    m2 = sc2["P4-H2"]["metrics"]
    assert m2["norm_save_20pct_wins"] == "1/5"
    assert m2["lift_norm_saving_frac"]["n_valid"] == 1
    assert math.isclose(m2["lift_norm_saving_frac"]["mean"], 0.4, rel_tol=1e-9)
    json.dumps(sc2, allow_nan=False)


# ===========================================================================
# 9. ROUND-2 AUDIT (F1, F2, F3, F5, F7, F9, F12): Paper 4 regression tests
# ===========================================================================


def _c3_set(c3_runs: list[dict[str, Any]], arm: str, key: str, value: float) -> None:
    for r in c3_runs:
        r["arms"][arm]["summary"][key] = value


def test_f1_h4_c3_is_scored_on_live_overlap_not_the_static_mask_invariant() -> None:
    seeds3 = [42, 137, 256]
    # Baseline: live UFR 0.02 (passes < 0.15) and live RSP 0.94 (passes > 0.85) -> c3 True.
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds3)
    ok = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    assert ok["P4-H4"]["criteria"]["c3_w2_grad_overlap"] is True

    # Measured live overlap 0.40 FAILS c3 even when the static structural mask value is 0.00 (UFR) / 0.95 (RSP).
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds3)
    _c3_set(c3_r, "shared_ufr_adam", "live_w2_support_overlap", 0.40)
    _c3_set(c3_r, "shared_ufr_adam", "structural_mask_overlap_invariant", 0.0)
    _c3_set(c3_r, "shared_randsparse_adam", "structural_mask_overlap_invariant", 0.955)
    bad = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    assert bad["P4-H4"]["criteria"]["c3_w2_grad_overlap"] is False
    assert bad["P4-H4"]["verdict"] != "PASS (GO)"
    m = bad["P4-H4"]["metrics"]
    assert abs(m["ufr_live_w2_overlap"]["mean"] - 0.40) < 1e-12
    assert abs(m["ufr_structural_mask_overlap_invariant"]["mean"] - 0.0) < 1e-12

    # The structural invariant alone can never rescue or sink c3: live passes, invariant is garbage -> c3 True.
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds3)
    _c3_set(c3_r, "shared_ufr_adam", "structural_mask_overlap_invariant", 0.99)
    _c3_set(c3_r, "shared_randsparse_adam", "structural_mask_overlap_invariant", 0.01)
    inv = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    assert inv["P4-H4"]["criteria"]["c3_w2_grad_overlap"] is True

    # The runner no longer emits the old mislabeled key.
    import inspect

    import llm_efe_picbreeder.plasticity.p4_runner_core as core

    src = inspect.getsource(core._compute_c3_mechanistic_grad_audit)
    assert "structural_mask_overlap_invariant" in src and '"clean_w2_support_overlap"' not in src


def test_f3_exact_analytic_isotropic_null_and_excess_over_null() -> None:
    from llm_efe_picbreeder.plasticity.dark_matter_audit import analytic_isotropic_null

    d, rank = 256, 32
    gen = torch.Generator().manual_seed(2024)
    atoms = torch.randn(rank, d, generator=gen)
    dh_rand = torch.randn(6000, d, generator=gen)  # isotropic random directions
    dec = compute_orthogonal_decomposition(dh_rand, atoms)
    assert int(dec["rank"]) == rank and int(dec["d_model"]) == d
    # Exact analytic null: null_sin2 = 1 - r/d, null_cos = sqrt(r/d); excess = raw - null.
    assert dec["null_sin2"] == pytest.approx(1.0 - rank / d, abs=1e-12)
    assert dec["null_cos"] == pytest.approx(math.sqrt(rank / d), abs=1e-12)
    assert dec["excess_sin2_over_null"] == pytest.approx(dec["sin2_psi"] - dec["null_sin2"], abs=1e-12)
    assert dec["excess_cos_over_null"] == pytest.approx(dec["cos_psi"] - dec["null_cos"], abs=1e-12)
    # A random direction sits ON the null (empirical sin2 within 0.01 of 1 - r/d; cos within 0.03 of sqrt(r/d)).
    assert abs(dec["excess_sin2_over_null"]) < 0.01
    assert abs(dec["excess_cos_over_null"]) < 0.03
    # An in-span edit has strongly NEGATIVE sin2 excess (and positive cos excess).
    dh_span = torch.randn(64, rank, generator=gen) @ atoms
    dec_in = compute_orthogonal_decomposition(dh_span, atoms)
    assert dec_in["excess_sin2_over_null"] < -0.8 and dec_in["excess_cos_over_null"] > 0.4
    # Pure function check, including the rank-deficient edge.
    assert analytic_isotropic_null(0, 10) == (0.0, 1.0)
    assert analytic_isotropic_null(10, 10) == (1.0, 0.0)

    # compute_dark_matter_audit logs the null and the excess per m and for the active-support projection.
    sae = _make_tiny_sae(d_model=32, d_sae=64)
    atoms16 = F.normalize(sae.W_dec[:16].clone(), p=2, dim=-1)
    h_t = torch.randn(20, 32, generator=gen) * 0.5
    dh_t = torch.randn(20, 32, generator=gen)
    rep = compute_dark_matter_audit(sae, [{16: atoms16}], [h_t], [dh_t], m_values=(16,))
    row = rep["by_m"]["16"]
    assert row["rank"] == pytest.approx(16.0) and row["null_sin2"] == pytest.approx(1.0 - 16 / 32)
    assert row["excess_sin2_over_null"] == pytest.approx(row["sin2_psi"] - row["null_sin2"], abs=1e-9)
    assert "active_sae_excess_sin2_over_null" in rep and "active_sae_null_cos" in rep


def test_f3_scorer_requires_positive_excess_over_null_for_h2_c1() -> None:
    seeds3 = [42, 137, 256]
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds3)
    base = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    assert base["P4-H2"]["criteria"]["c1_dark_matter_efficiency"] is True
    # Same raw sin2 = 0.66 (>= 0.58) but BELOW the isotropic null -> must fail.
    for r in c1_r:
        r["dark_matter_audits"]["kv_free_r4_l20"]["by_m"]["256"]["excess_sin2_over_null"] = -0.05
    neg = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    assert neg["P4-H2"]["criteria"]["c1_dark_matter_efficiency"] is False
    assert neg["P4-H2"]["metrics"]["kv_sin2_excess_over_null_256"]["mean"] == pytest.approx(-0.05)


def test_f5_decay_parity_is_structural_and_not_an_h2_pass_or_kill_criterion() -> None:
    seeds3 = [42, 137, 256]
    c1_r, c2_r, c3_r, c1_b, c2_b = _make_mock_p4_runs(seeds3)
    ref = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    for r in c1_r:  # a (fictional) 0.50 Top-1 parity break must not change H2 (it cannot occur with s0=3).
        r["token_decay_4tok_parity"]["kv_free_r4_l20"]["final_top1_diff"] = 0.50
    brk = score_pre_registered_hypotheses(seeds3, c1_r, c2_r, c3_r, c1_b, c2_b, n_boot=100)
    assert brk["P4-H2"]["criteria"] == ref["P4-H2"]["criteria"]
    meta = brk["P4-H2"]["metrics"]["token_decay_4tok_structural_window_parity_check"]
    assert meta["kind"] == "structural_window_parity_check" and meta["scored"] is False
    assert meta["max_abs_final_top1_diff"] == pytest.approx(0.50)


def test_f9_theorem1_flag_requires_nondegenerate_blocks() -> None:
    gen = torch.Generator().manual_seed(5)
    healthy = [torch.randn(4, 64, generator=gen), torch.randn(4, 64, generator=gen), torch.randn(4, 64, generator=gen)]
    ok = compute_cross_block_coherence(healthy)
    assert ok["theorem1_bound_pass"] == 1.0 and ok["min_sigma_min"] > 1e-3
    # A block made of duplicated atoms has sigma_min = 0: the old tautological flag still returned 1.0.
    v = torch.randn(1, 64, generator=gen)
    dup_block = v.repeat(3, 1)
    bad = compute_cross_block_coherence([dup_block, healthy[0], healthy[1]])
    assert bad["min_sigma_min"] <= 1e-6
    assert bad["theorem1_bound_pass"] == 0.0
    assert bad["theorem1_nondegenerate_blocks"] == 0.0
    # Duplicated atoms across blocks are not by themselves degenerate blocks.
    cross = compute_cross_block_coherence([healthy[0], healthy[0].clone()])
    assert cross["theorem1_nondegenerate_blocks"] == 1.0


def test_f12_mismatches_caught_increments_and_event_counts_are_not_truncated() -> None:
    runner = _make_tiny_runner(d_model=32, num_layers=4, hook_layer=1)
    cache = runner.cache_prefix_texts(
        ["alpha beta gamma delta", "epsilon zeta eta theta"], max_length=10, last_k=4, gather_valid_last_k=True
    )
    safe = SafeTailEvaluator(runner, max_logged_events=3)
    kw = dict(
        last_k=4,
        gather_valid_last_k=True,
        base_logits=cache.base_logits,
        kl_mask=cache.valid_last_k_mask,
    )
    # Clean pass without consensus: no mismatch.
    safe.forward_tail_safe(cache.hidden_at_hook, cache, tag="clean", **kw)
    assert safe.stats["mismatches_caught"] == 0

    # force_consensus=True with a SMALL (1e-2) non-finite-free disagreement between passes: the old guard
    # (anomaly check only) would not trigger; consensus must catch it and the counter must increment.
    orig = safe._run_tail_once
    n = {"i": 0}

    def _drift(*a: Any, **k: Any) -> Any:
        res = orig(*a, **k)
        n["i"] += 1
        if n["i"] % 2 == 1:  # every first pass of a (primary, recheck) pair is perturbed
            res.logits = res.logits + 1e-2
        return res

    safe._run_tail_once = _drift  # type: ignore[method-assign]
    for i in range(5):
        safe.forward_tail_safe(cache.hidden_at_hook, cache, force_consensus=True, tag=f"drift{i}", **kw)
    assert safe.stats["mismatches_caught"] >= 5
    assert safe.stats["mismatch_diff_ge_1e-3"] >= 5
    # Counts are exact; only the event PAYLOAD list is capped (3 here), never silently truncated at 50.
    snap = safe.snapshot_stats()
    assert snap["events_total"] >= 5 and len(snap["events"]) == 3
    assert snap["mismatches_caught"] == safe.stats["mismatches_caught"]

    # A NaN glitch is counted too and the FP32 fallback is re-verified (not returned blind).
    safe._run_tail_once = orig  # type: ignore[method-assign]

    def _nan_bf16(*a: Any, **k: Any) -> Any:
        res = orig(*a, **k)
        if not k.get("fp32_lm_head", False):
            bad = res.logits.clone()
            bad[0, 0, 0] = float("nan")
            res.logits = bad
        return res

    before = safe.stats["mismatches_caught"]
    safe._run_tail_once = _nan_bf16  # type: ignore[method-assign]
    out = safe.forward_tail_safe(cache.hidden_at_hook, cache, tag="nan", **kw)
    assert bool(torch.isfinite(out.logits).all().item())
    assert safe.stats["mismatches_caught"] == before + 1
    assert safe.stats["fp32_fallback_verified"] >= 1


def test_f2_continuation_evals_default_to_consensus_and_support_fp32_lm_head() -> None:
    from llm_efe_picbreeder.grafting.benchmark_suites import PromptContinuationItem
    from llm_efe_picbreeder.plasticity.p4_runner_core import cache_prompt_continuation_split, eval_continuation_split

    runner = _make_tiny_runner(d_model=32, num_layers=4, hook_layer=1)
    safe_eval = SafeTailEvaluator(runner)
    w_hook = FrozenWhiteningProjection(r_rogue=0, d_out=8).fit(
        torch.randn(32, 32, generator=torch.Generator().manual_seed(7))
    )
    items = [
        PromptContinuationItem(0, "t1", "p1", "alpha beta gamma", "delta epsilon"),
        PromptContinuationItem(0, "t1", "p2", "alpha beta zeta", "delta theta"),
    ]
    pack = cache_prompt_continuation_split(
        runner, safe_eval, items, w_hook=w_hook, compute_base_tail=True, tag="f2_pack"
    )
    seen: list[dict[str, Any]] = []
    orig = safe_eval.forward_tail_safe

    def _spy(*a: Any, **k: Any) -> Any:
        seen.append({"force_consensus": k.get("force_consensus"), "eval_fp32_lm_head": k.get("eval_fp32_lm_head")})
        return orig(*a, **k)

    safe_eval.forward_tail_safe = _spy  # type: ignore[method-assign]
    m_def, _ = eval_continuation_split(safe_eval, pack, single_mod=None, tag="f2_default")
    assert seen and all(s["force_consensus"] is True and s["eval_fp32_lm_head"] is False for s in seen)
    seen.clear()
    m_fp, _ = eval_continuation_split(safe_eval, pack, single_mod=None, eval_fp32_lm_head=True, tag="f2_fp32")
    assert seen and all(s["force_consensus"] is True and s["eval_fp32_lm_head"] is True for s in seen)
    # Unedited model: both heads reproduce the cached base log-probs (lift ~ 0) on the tiny BF16-free runner.
    assert abs(m_def["mean_logprob_lift"]) < 1e-3 and abs(m_fp["mean_logprob_lift"]) < 1e-2
    assert safe_eval.stats["mismatches_caught"] == 0


def test_f7_fingerprints_invalidate_resume_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    import llm_efe_picbreeder.plasticity.p4_runner_core as core

    cfg = {"experiment": {"name": "x", "seeds": [1, 2], "output_root": "a"}, "routing": {"k": 1}, "stats": {"b": 10}}
    fp = core.p4_config_seed_fingerprint(cfg, 42, suite="C1")
    assert len(fp) == 64 and int(fp, 16) >= 0
    assert fp == core.p4_config_seed_fingerprint(cfg, 42, suite="C1")
    assert fp != core.p4_config_seed_fingerprint(cfg, 43, suite="C1")  # seed
    assert fp != core.p4_config_seed_fingerprint(cfg, 42, suite="C2")  # suite
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["routing"]["k"] = 2
    assert fp != core.p4_config_seed_fingerprint(cfg2, 42, suite="C1")  # compute-relevant config
    cfg3 = json.loads(json.dumps(cfg))
    cfg3["stats"]["b"] = 99
    cfg3["experiment"]["output_root"] = "elsewhere"
    cfg3["experiment"]["seeds"] = [9]
    assert fp == core.p4_config_seed_fingerprint(cfg3, 42, suite="C1")  # post-hoc / volatile keys excluded

    # seed_json_status: missing / current / stale (mismatch) / legacy (no fingerprint)
    p = tmp_path / "c1_seed_42.json"
    assert core.seed_json_status(p, fp) == "missing"
    core.atomic_write_json(p, core.attach_fingerprint({"suite": "C1", "seed": 42}, fp, seed=42))
    assert core.seed_json_status(p, fp) == "current"
    assert core.seed_json_status(p, core.p4_config_seed_fingerprint(cfg2, 42, suite="C1")) == "stale"
    core.atomic_write_json(p, {"suite": "C1", "seed": 42})
    assert core.seed_json_status(p, fp) == "legacy"

    # C3 depends on the C1 anchor of the same seed: re-running C1 invalidates C3.
    core.atomic_write_json(
        tmp_path / "c1_seed_42.json",
        core.attach_fingerprint({"suite": "C1", "timestamp_utc": "2026-01-01T00:00:00Z"}, fp, seed=42),
    )
    c3_a = core._c3_expected_fp(cfg, 42, tmp_path)
    core.atomic_write_json(
        tmp_path / "c1_seed_42.json",
        core.attach_fingerprint({"suite": "C1", "timestamp_utc": "2026-02-02T00:00:00Z"}, fp, seed=42),
    )
    assert core._c3_expected_fp(cfg, 42, tmp_path) != c3_a

    # Blind audit: re-running ONE seed makes the cached audit stale (previously reused on seed-list match).
    class _FakeEval:
        constructed = 0

        def __init__(self, **_: Any) -> None:
            type(self).constructed += 1

        def evaluate_generations(self, samples: Any, suite_a: Any, seed: int) -> dict[str, Any]:
            arms = {"base": {m: 1.0 for m in core_metrics}}
            return {"auditors": {"pythia_160m": {"arms": arms}, "gpt2": {"arms": arms}}}

    core_metrics = (
        "target_zscore", "z_lift_vs_base", "auroc", "me_ppl_on", "me_ppl_off", "collapse_rate_on",
        "collapse_rate_off", "rep3_on", "rep3_off", "off_exact_text_match", "blind_fluency_pass_rate",
    )  # fmt: skip
    monkeypatch.setattr(core, "BlindCrossFamilyEvaluator", _FakeEval)
    for s in (1, 2):
        core.atomic_write_json(
            tmp_path / f"c1_seed_{s}.json",
            core.attach_fingerprint({"generation_samples": {}, "timestamp_utc": "t0"}, f"fp{s}", seed=s),
        )
    first = core.run_blind_generation_audit_suite("C1", [1, 2], None, runs_dir=tmp_path, resume=True)  # type: ignore[arg-type]
    assert _FakeEval.constructed == 1 and "fingerprint" in first
    again = core.run_blind_generation_audit_suite("C1", [1, 2], None, runs_dir=tmp_path, resume=True)  # type: ignore[arg-type]
    assert _FakeEval.constructed == 1 and again["fingerprint"] == first["fingerprint"]  # valid cache reused
    core.atomic_write_json(  # seed 2 re-run: new timestamp
        tmp_path / "c1_seed_2.json",
        core.attach_fingerprint({"generation_samples": {}, "timestamp_utc": "t1"}, "fp2", seed=2),
    )
    third = core.run_blind_generation_audit_suite("C1", [1, 2], None, runs_dir=tmp_path, resume=True)  # type: ignore[arg-type]
    assert _FakeEval.constructed == 2 and third["fingerprint"] != first["fingerprint"]
    # Legacy audit without a fingerprint is never reused.
    legacy = {k: v for k, v in third.items() if k != "fingerprint"}
    core.atomic_write_json(tmp_path / "c1_blind_audit.json", legacy)
    core.run_blind_generation_audit_suite("C1", [1, 2], None, runs_dir=tmp_path, resume=True)  # type: ignore[arg-type]
    assert _FakeEval.constructed == 3

# ===========================================================================
# 10. ROUND-2 AUDIT: Paper 3 Gemma-3 regression tests (G2/G6/G7/G8/G9/G10/G11)
# ===========================================================================

# Append-ready pytest functions for tests/test_p3_grafting.py (Gemma-3 fixes G9 / G6 / G7 / G10 / G8 / G4 / G2 / G11).
# Self-contained: each test loads scripts/run_p3_suite_{a,b}_gemma3.py via importlib inline (no heavy work at import).


def _load_p3_gemma3_script(which: str):
    import importlib.util
    import sys
    from pathlib import Path

    fname = f"run_p3_suite_{which}_gemma3.py"
    here = Path(__file__).resolve()
    cwd = Path.cwd().resolve()
    script = next(
        p / "scripts" / fname
        for p in [*here.parents, *cwd.parents, cwd, cwd / "llm_efe_picbreeder"]
        if (p / "scripts" / fname).exists()
    )
    name = f"_p3_suite_{which}_gemma3_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pad_target_fixture():
    import torch

    vocab = 7
    # One row of true length 4 padded to 6 (pad id 0): last valid position (3) has a PAD next token.
    input_ids = torch.tensor([[2, 3, 4, 5, 0, 0]])
    attn = torch.tensor([[1, 1, 1, 1, 0, 0]])
    pos = torch.tensor([[2, 3]])
    valid = torch.tensor([[True, True]])
    base = torch.zeros(1, 2, vocab)
    graft = torch.zeros(1, 2, vocab)
    graft[0, 0, 5] = 1.0  # position 2 -> true target token 5 (ids[3]) gets MORE mass
    graft[0, 1, 0] = -8.0  # position 3 -> PAD target (id 0) heavily penalised; must NOT be scored
    return base, graft, input_ids, attn, pos, valid


def test_g9_gemma3_scripts_off_ppl_ratio_never_scores_pad_target():
    import math

    import torch
    import torch.nn.functional as F

    base, graft, input_ids, attn, pos, valid = _pad_target_fixture()
    b_lp, g_lp = F.log_softmax(base, dim=-1), F.log_softmax(graft, dim=-1)
    expected = math.exp(float(-g_lp[0, 0, 5] + b_lp[0, 0, 5]))  # only the single non-pad target
    for which in ("a", "b"):
        m = _load_p3_gemma3_script(which)
        with_mask = m._off_ppl_ratio(base, graft, input_ids, pos, valid, attention_mask=attn)
        no_mask = m._off_ppl_ratio(base, graft, input_ids, pos, valid)
        assert abs(with_mask - expected) < 1e-6, which
        assert with_mask < 1.0, which
        assert no_mask > with_mask + 1e-3, which  # legacy (no attention mask) leaks the pad target into the ratio
        only_pad = m._off_ppl_ratio(base, graft, input_ids, torch.tensor([[3, 4]]), valid, attention_mask=attn)
        assert only_pad == 1.0, which


def test_g6_gemma3_diverged_soft_prompt_control_cannot_grant_h1_beats_sp_3x():
    import inspect

    m = _load_p3_gemma3_script("a")
    # Audit case: control fluency-cond lift -1.61, PPL 1.71x, UFR +0.0174.
    bad = m.p3_h1_symmetric_verdict(0.0174, -1.61, 1.71, True, float("nan"), wins=5, n_seeds=5)
    assert bad["h1_beats_sp_3x"] is False and bad["control_valid"] is False
    assert not bad["verdict"].startswith("GO")
    # A negative-lift control with a (meaningless) huge raw ratio must still never grant GO
    neg = m.p3_h1_symmetric_verdict(0.5, -0.2, 1.0, False, 999999.0, wins=5, n_seeds=5)
    assert neg["h1_beats_sp_3x"] is False and not neg["verdict"].startswith("GO")
    zero = m.p3_h1_symmetric_verdict(0.5, 0.0, 1.0, False, 999999.0, wins=5, n_seeds=5)
    assert zero["h1_beats_sp_3x"] is False and not zero["verdict"].startswith("GO")
    nonfluent = m.p3_h1_symmetric_verdict(0.9, 0.1, 1.40, False, 9.0, wins=5, n_seeds=5)
    assert nonfluent["h1_beats_sp_3x"] is False and nonfluent["control_fluent"] is False
    ok = m.p3_h1_symmetric_verdict(0.6, 0.15, 1.02, False, 4.0, wins=5, n_seeds=5)
    assert ok["h1_beats_sp_3x"] is True and ok["verdict"] == "GO (CONFIRMED)"
    weak = m.p3_h1_symmetric_verdict(0.3, 0.2, 1.02, False, 1.5, wins=5, n_seeds=5)
    assert weak["h1_beats_sp_3x"] is False
    # 4/5 wins on a valid control is not 5/5 -> no GO
    assert m.p3_h1_symmetric_verdict(0.6, 0.15, 1.02, False, 4.0, wins=4, n_seeds=5)["h1_beats_sp_3x"] is False
    assert list(inspect.signature(m.p3_h1_symmetric_verdict).parameters)[:5] == [
        "ufr_lift_mean", "control_lift_mean", "control_ppl_ratio", "control_diverged", "raw_float_ratio",
    ]


def test_g7_gemma3_guard_thresholds_symmetric_and_skipped_steps_counted():
    import types

    import torch
    import torch.nn as nn

    m = _load_p3_gemma3_script("b")
    # --- single threshold set: result must not depend on any bounded/unbounded flag (flag no longer exists) ---
    base = torch.zeros(1, 2, 5)
    steer = base.clone()
    steer[0, 0, 0] = 9.0  # large KL/lift outlier -> flagged identically for every arm
    kl_mask = torch.ones(1, 2, dtype=torch.bool)
    r1 = m.guard_anomaly_reason(steer, base_logits=base, target_ids=None, valid_mask=None, kl_mask=kl_mask)
    r2 = m.guard_anomaly_reason(steer, base_logits=base, target_ids=None, valid_mask=None, kl_mask=kl_mask)
    assert r1 is not None and r1 == r2 and r1.startswith("kl_outlier")
    assert m.guard_anomaly_reason(base.clone(), base_logits=base, target_ids=None, valid_mask=None, kl_mask=kl_mask) is None
    assert m.guard_anomaly_reason(base + float("nan"), base_logits=None, target_ids=None, valid_mask=None, kl_mask=None) == "non_finite_logits"

    # --- evaluator: deterministic outlier is ACCEPTED (not silently swapped to a different-precision path) ---
    class _Runner:
        def __init__(self, logits):
            self.logits = logits
            self.calls = 0

        def forward_tail(self, h, cache, fp32_head=False, **kw):
            self.calls += 1
            return types.SimpleNamespace(logits=self.logits.clone() + (1e-3 if fp32_head else 0.0))

    runner = _Runner(steer)
    ev = m.SafeTailEvaluator(runner)
    outs = []
    for flag in (True, False):  # legacy kwarg is accepted and IGNORED
        o = ev.forward_tail_safe(
            torch.zeros(1), None, base_logits=base, kl_mask=kl_mask, is_bounded_graft=flag, tag=f"arm_{flag}"
        )
        outs.append(o.logits)
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], steer)  # BF16 path value kept for both
    snap = ev.snapshot_stats()
    assert snap["triggered"] == 2 and snap["deterministic_outlier_accepted"] == 2 and snap["fp32_lm_head_fallbacks"] == 0
    assert snap["guard_thresholds"]["symmetric_across_arms"] is True

    # --- skipped (non-finite) training steps are counted, never silent, and never touch the parameters ---
    n, k, vocab = 6, 2, 5

    class _Mod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, h, cm):
            return h * self.w

    class _Cache:
        def __init__(self, seq_len, kk):
            self.batch_size, self.seq_len, self._kk = n, seq_len, kk
            self.valid_last_k_indices = torch.zeros(n, kk, dtype=torch.long)
            self.valid_last_k_mask = torch.ones(n, kk, dtype=torch.bool)
            self.base_log_probs = torch.log_softmax(torch.zeros(n, kk, vocab), dim=-1)

        def slice_batch(self, idx):
            sub = _Cache(self.seq_len, self._kk)
            sub.batch_size = len(idx)
            sub.valid_last_k_indices = self.valid_last_k_indices[idx]
            sub.valid_last_k_mask = self.valid_last_k_mask[idx]
            sub.base_log_probs = self.base_log_probs[idx]
            sub.hidden_at_hook = torch.ones(len(idx), 3, 4)
            sub.content_mask = torch.ones(len(idx), 3, dtype=torch.bool)
            return sub

    class _TrainRunner:
        calls = 0

        def forward_tail(self, h, sub, position_indices=None, last_k=None, gather_valid_last_k=False, **kw):
            type(self).calls += 1
            kk = k if position_indices is not None else 4
            logits = h.sum(dim=(1, 2)).reshape(-1, 1, 1).expand(-1, kk, vocab) * 0.01
            if position_indices is not None and type(self).calls in (1, 5):  # NaN on-topic logits at steps 0 and 2
                logits = logits + float("nan")
            return types.SimpleNamespace(logits=logits)

    train_pack = {
        "cache": _Cache(seq_len=3, kk=k),
        "pp": torch.zeros(n, k, dtype=torch.long),
        "pv": torch.ones(n, k, dtype=torch.bool),
        "tgt": torch.zeros(n, k, dtype=torch.long),
    }
    off_pack = {"cache": _Cache(seq_len=5, kk=4)}  # seq_len differs -> unfused path
    mod = _Mod()
    opt = torch.optim.SGD(mod.parameters(), lr=0.1)
    res = m.train_kl_reg_adapter_steps(
        _TrainRunner(), mod, list(mod.parameters()), opt, train_pack, off_pack, steps=4, batch_size=3, off_batch_size=2, seed=1
    )
    assert res["skipped_steps"] == 2
    assert bool(torch.isfinite(mod.w).all())
    assert res["train_ce_start"] == res["train_ce_start"] and res["train_ce_end"] == res["train_ce_end"]  # not NaN

    # --- G4: optional val early stopping restores the best-val step and records it (default off => no val keys) ---
    _TrainRunner.calls = 100  # no NaN injection
    mod2 = _Mod()
    opt2 = torch.optim.SGD(mod2.parameters(), lr=0.1)
    seen_w: list[float] = []
    scores = iter([0.1, 0.9, 0.2, 0.3])  # evaluated at steps 0, 2, 4, 5 (val_every=2, steps=5)

    def _val() -> float:
        seen_w.append(float(mod2.w.item()))
        return next(scores)

    res2 = m.train_kl_reg_adapter_steps(
        _TrainRunner(), mod2, list(mod2.parameters()), opt2, train_pack, off_pack,
        steps=5, batch_size=3, off_batch_size=2, seed=1, val_fn=_val, val_every=2,
    )
    assert res2["val_selected_step"] == 2 and res2["val_steps_trained"] == 5
    assert abs(float(mod2.w.item()) - seen_w[1]) < 1e-9  # parameters restored to the step-2 snapshot
    assert "val_selected_step" not in m.train_kl_reg_adapter_steps(
        _TrainRunner(), _Mod(), [], torch.optim.SGD([nn.Parameter(torch.ones(1))], lr=0.1), train_pack, off_pack,
        steps=1, batch_size=3, off_batch_size=2, seed=1,
    )


def test_g10_fp32_lm_head_kl_parity_vs_bf16_rounding_floor():
    import copy

    import torch
    import torch.nn.functional as F

    m = _load_p3_gemma3_script("b")
    # --- synthetic logits at V=20,000: true KL ~5e-7, BF16-rounded KL sits on a ~1e-5 rounding floor ---
    torch.manual_seed(0)
    v = 20000
    z = 3.0 * torch.randn(8, 4, v)
    steer = z + 1e-3 * torch.randn(8, 4, v)
    mask = torch.ones(8, 4, dtype=torch.bool)
    kl32 = float(m.compute_kl_divergence(z, steer, mask)["mean_kl"])
    kl16 = float(m.compute_kl_divergence(z.bfloat16().float(), steer.bfloat16().float(), mask)["mean_kl"])
    assert kl32 < 2e-6
    assert kl16 > 5e-6 and kl16 > 10.0 * kl32  # BF16 logit rounding floors the KL

    # --- library: CachedTailRunner.project_logits(fp32_head=True) is FP32 and matches an FP32 reference ---
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    from llm_efe_picbreeder.grafting import CachedTailRunner

    torch.manual_seed(11)
    cfg = Gemma3TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, sliding_window=16,
        layer_types=["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
    )
    model = Gemma3ForCausalLM(cfg).eval().to(torch.bfloat16)

    class _Tok:
        pad_token_id, bos_token_id, eos_token_id, padding_side = 0, 1, 2, "right"

    runner = CachedTailRunner(model, _Tok(), hook_layer=1, hook_site="resid_post", deeper_layer=2, dtype=torch.bfloat16)
    h = (torch.randn(2, 5, 64) * 4.0).to(torch.bfloat16)
    with torch.no_grad():
        l32 = runner.project_logits(h, fp32_head=True)
        l16 = runner.project_logits(h).float()
        w32 = model.lm_head.weight.detach().float()
        b32 = model.lm_head.bias.detach().float() if model.lm_head.bias is not None else None
        ref = F.linear(model.model.norm(h.float()).float(), w32, b32)
    assert l32.dtype == torch.float32
    err32 = float((l32 - ref).abs().max())
    err16 = float((l16 - ref).abs().max())
    assert err32 < 1e-5 and err16 > 10.0 * err32


def test_g8_orth_leak_design_fp32_vs_realized_bf16_uniform_and_not_measured_labels():
    import torch
    import torch.nn as nn

    m = _load_p3_gemma3_script("b")
    torch.manual_seed(3)
    d, k = 64, 4
    q_basis, _ = torch.linalg.qr(torch.randn(d, k), mode="reduced")
    h = (torch.randn(2, 6, d) * 8.0).to(torch.bfloat16)
    cm = torch.ones(2, 6, dtype=torch.bool)

    class _Cache:
        hidden_at_hook = h
        content_mask = cm
        h_norm = h.float().norm(dim=-1, keepdim=True)

    class _InSpan(nn.Module):  # dh lies EXACTLY in span(Q); rho ~ 3e-3 so BF16 rounding of (h + dh) leaks mass out of span
        def forward(self, hh, content_mask):
            coords = torch.tensor([1.0, -0.5, 0.25, 0.75])
            dh = (0.003 * hh.float().norm(dim=-1, keepdim=True)) * (q_basis @ coords).view(1, 1, -1)
            return (hh.float() + dh).to(hh.dtype)

    leaks = m.compute_subspace_orth_leaks(_InSpan(), _Cache, q_basis, None)
    assert leaks["design_fp32"] is not None and leaks["realized_bf16"] is not None
    assert leaks["design_fp32"] < 1e-4  # FP32 recomputation: ~0 leak (the old "0.000" headline)
    assert leaks["realized_bf16"] > 0.05 and leaks["realized_bf16"] > 100.0 * leaks["design_fp32"]

    out = m.audit_intruder_dimensions_arm("x", _InSpan(), None, {"cache": _Cache, "u": None}, q_basis)
    assert out["subspace_orth_leak_design_fp32"] == leaks["design_fp32"]
    assert out["subspace_orth_leak_rel"] == out["subspace_orth_leak_realized_bf16"]  # headline = realized, not design
    assert out["intruder_label"].startswith("zero_by_construction")

    # LoRA / O-LoRA: weight-space adapter -> not measured (None + label), NEVER the old literal 1.0
    class _FakeLoRA:
        def get_adapted_weight_pairs(self):
            return []

    lo = m.audit_intruder_dimensions_arm("continual_lora_qv", None, _FakeLoRA(), {"cache": _Cache, "u": None}, q_basis)
    assert lo["subspace_orth_leak_rel"] is None and lo["orth_leak_label"] == "not_measured_weight_space_adapter"
    assert lo["subspace_orth_leak_design_fp32"] is None and lo["subspace_orth_leak_realized_bf16"] is None

    # LoReFT: realized leak measured; intruder count NOT the old literal 0.0
    lr = m.audit_intruder_dimensions_arm(
        "loreft_r4", m.LoReFTAdapter(d_model=d, rank=2, seed=1), None, {"cache": _Cache, "u": None}, q_basis
    )
    assert lr["mean_intruder_count"] is None and lr["total_intruder_count"] is None
    assert lr["intruder_label"] == "not_measured_activation_space_adapter"
    assert lr["subspace_orth_leak_realized_bf16"] is not None

    # aggregation tolerates not-measured entries explicitly
    agg = m._summarize_optional([None, None])
    assert agg["mean"] is None and agg["not_measured"] is True
    assert m._summarize_optional([1.0, 3.0])["mean"] == 2.0


def test_g2_g11_gemma3_fingerprint_ckpt_version_and_yaml_wiring(monkeypatch):
    import sys

    import pytest

    mb = _load_p3_gemma3_script("b")
    ma = _load_p3_gemma3_script("a")

    # --- fingerprints: any hyperparameter / commit change invalidates; same inputs match ---
    for mod in (ma, mb):
        base = mod.compute_run_fingerprint({"steps": 60, "lr": 0.005}, git_commit="abc")
        same = mod.compute_run_fingerprint({"steps": 60, "lr": 0.005}, git_commit="abc")
        assert mod.fingerprint_matches(base, same)[0] is True
        ok, why = mod.fingerprint_matches(base, mod.compute_run_fingerprint({"steps": 100, "lr": 0.005}, git_commit="abc"))
        assert ok is False and "steps" in why
        ok, why = mod.fingerprint_matches(base, mod.compute_run_fingerprint({"steps": 60, "lr": 0.005}, git_commit="def"))
        assert ok is False and "git_commit" in why
        assert mod.fingerprint_matches(None, base)[0] is False  # legacy payload without fingerprint is rejected
        # commit-insensitive mode: commit is not part of the hash
        assert (
            mod.compute_run_fingerprint({"s": 1}, git_commit="a", include_commit=False)["sha256"]
            == mod.compute_run_fingerprint({"s": 1}, git_commit="b", include_commit=False)["sha256"]
        )

    # --- Suite B warm-start refuses pre-fix Suite A checkpoints unless explicitly allowed ---
    with pytest.raises(RuntimeError, match="suite_a_ckpt_version"):
        mb.check_suite_a_ckpt_version({}, 42, allow_legacy=False)
    with pytest.raises(RuntimeError):
        mb.check_suite_a_ckpt_version({"suite_a_ckpt_version": 1}, 42, allow_legacy=False)
    assert mb.check_suite_a_ckpt_version({}, 42, allow_legacy=True)["suite_a_ckpt_version"] == 0
    meta = mb.check_suite_a_ckpt_version({"suite_a_ckpt_version": ma.P3_SUITE_A_CKPT_VERSION, "fingerprint": {"sha256": "x"}}, 42, allow_legacy=False)
    assert meta["suite_a_ckpt_fingerprint_sha256"] == "x" and ma.P3_SUITE_A_CKPT_VERSION >= mb.P3_MIN_SUITE_A_CKPT_VERSION

    # --- G11: argparse default None -> YAML -> hardcoded fallback (Suite B: --b1-steps no longer pinned to 60 by argparse) ---
    import yaml
    from pathlib import Path

    cfg_path = Path(mb.__file__).resolve().parents[1] / "configs" / "p3_gemma3_1b_full.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    args = mb.parse_args([])
    assert args.b1_steps == int(cfg["suite_b1"]["steps"])
    assert args.b2_steps_per_task == int(cfg["suite_b2"]["steps_per_task"])
    assert args.eval_fp32_lm_head is True and args.use_val_early_stop is False  # G10 default ON, G4 default OFF
    assert mb.parse_args(["--no-eval-fp32-lm-head"]).eval_fp32_lm_head is False
    assert mb.parse_args(["--b1-steps", "7", "--use-val-early-stop"]).b1_steps == 7
    assert mb.parse_args(["--use-val-early-stop"]).use_val_early_stop is True

    monkeypatch.setattr(sys, "argv", ["prog"])
    a_args = ma.parse_args()
    sa = cfg.get("suite_a", {})
    assert a_args.dense_steps == int(sa.get("dense_steps", ma._SUITE_A_DEFAULTS["dense_steps"]))
    assert a_args.pop_size == int(sa.get("pop_size", ma._SUITE_A_DEFAULTS["pop_size"]))
    assert a_args.runtime_cfg["observer"]["lambda_kl"] == float(cfg["observer"]["lambda_kl"])  # observer block is now live
    assert ma._RT["graft"]["tau_gate"] == float(cfg["graft"]["tau_gate"])
    monkeypatch.setattr(sys, "argv", ["prog", "--dense-steps", "3"])
    assert ma.parse_args().dense_steps == 3


# ===========================================================================
# 11. ROUND-2 AUDIT: Paper 3 Gemma-2 regression tests (G2/G4/G6/G7/G8/G9/G10)
# ===========================================================================

"""Append-ready regression tests for run_p3_suite_b_gemma2.py (G2, G3-schema, G4, G7, G8, G9, G10).

Plain pytest functions; the script is loaded via importlib (no heavy top-level work in the script).
Merge by appending to tests/test_audit_p3_p4_regressions.py (or any test module); needs `pytest`, `torch`.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_SCRIPTS_DIR_G2 = Path(__file__).resolve().parents[1] / "scripts"  # tests/../scripts when merged into llm_efe_picbreeder/tests


def _load_p3_gemma2_script(name: str, scripts_dir: Path | None = None):
    if scripts_dir is not None:
        path = scripts_dir / f"{name}.py"
    else:
        here = Path(__file__).resolve()
        cwd = Path.cwd().resolve()
        path = next(
            p / "scripts" / f"{name}.py"
            for p in [*here.parents, *cwd.parents, cwd, cwd / "llm_efe_picbreeder"]
            if (p / "scripts" / f"{name}.py").exists()
        )
    mod_name = f"_gemma2_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------
# G9: off-topic PPL ratio must not score <pad> as the target (both Gemma-2 scripts)
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("script", ["run_p3_suite_a_gemma2", "run_p3_suite_b_gemma2"])
def test_g9_gemma2_off_ppl_ratio_masks_pad_next_token(script: str) -> None:
    from llm_efe_picbreeder.grafting.atom_curator import _score_off_topic_kl_and_nll

    mod = _load_p3_gemma2_script(script)
    V = 6
    # row 0: full length 4; row 1: only 2 real tokens, positions 2,3 are PAD (token 0)
    input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 0, 0]])
    attn = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    pos = torch.tensor([[0, 1], [0, 1]])  # last valid pos of row 1 is 1 -> next token (pos 2) is PAD
    valid = torch.ones(2, 2, dtype=torch.bool)
    base = torch.zeros(2, 2, V)
    graft = torch.zeros(2, 2, V)
    graft[1, 1, 0] = -30.0  # graft assigns ~zero probability to PAD: scoring it would explode the ratio
    no_mask = mod._score_off_ppl_ratio(base, graft, input_ids, pos, valid)
    masked = mod._score_off_ppl_ratio(base, graft, input_ids, pos, valid, attention_mask=attn)
    assert no_mask > 1.5, "legacy behaviour scores the pad target"
    assert masked == pytest.approx(1.0, abs=1e-6), masked
    _kl, lib_ratio = _score_off_topic_kl_and_nll(base, graft, input_ids, pos, valid, attention_mask=attn)
    assert masked == pytest.approx(lib_ratio, rel=1e-6)


# ----------------------------------------------------------------------------------------------
# G10: FP32 final norm + lm_head + softcap, honoured by safe_forward_tail
# ----------------------------------------------------------------------------------------------
class _StubRunner:
    """Minimal CachedTailRunner stand-in: identity tail layers, BF16 lm_head, Gemma-2 softcap 30."""

    def __init__(self, d: int = 16, vocab: int = 64) -> None:
        torch.manual_seed(0)
        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16
        self.d_model = d
        self.num_prefix_layers = 0
        self.num_layers = 1
        self.final_logit_softcapping = 30.0
        self.model = types.SimpleNamespace(lm_head=nn.Linear(d, vocab, bias=False).to(torch.bfloat16))
        self._final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.forward_tail_calls = 0

    def _run_layers(self, h, a, b, ctx, return_layer_idx=None):
        return h, None

    def forward_tail(self, h, cached_prefix, *, last_k=None, gather_valid_last_k=False, position_indices=None, return_layer_idx=None):
        self.forward_tail_calls += 1
        pos = position_indices
        idx = pos.unsqueeze(-1).expand(-1, -1, self.d_model)
        hh = torch.gather(h.to(self.dtype), 1, idx)
        logits = self.model.lm_head(self._final_norm(hh).to(self.dtype))
        sc = self.final_logit_softcapping
        logits = torch.tanh(logits / sc) * sc
        from llm_efe_picbreeder.grafting import TailForwardOutput

        return TailForwardOutput(logits=logits, deeper_hidden=None, final_hidden=None, sliced_positions=pos, sliced_mask=None)


def test_g10_fp32_lm_head_projection_is_float32_softcapped_and_more_precise() -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    r = _StubRunner()
    h = (torch.randn(2, 3, 16) * 4).to(torch.bfloat16)
    lg32 = mod.project_logits_fp32(r, h)
    assert lg32.dtype == torch.float32
    assert float(lg32.abs().max()) <= 30.0 + 1e-4  # softcap respected
    # exact FP64 reference
    w = r.model.lm_head.weight.detach().double()
    ref = torch.nn.functional.layer_norm(h.double(), (16,))
    ref = torch.tanh((ref @ w.T) / 30.0) * 30.0
    err32 = float((lg32.double() - ref).abs().max())
    bf = r.model.lm_head(r._final_norm(h).to(torch.bfloat16)).float()
    bf = torch.tanh(bf / 30.0) * 30.0
    err_bf = float((bf.detach().double() - ref).abs().max())
    assert err32 < 1e-4 < err_bf, (err32, err_bf)
    mod.clear_fp32_head_cache()


def test_g10_safe_forward_tail_uses_fp32_head_by_default_and_flag_disables_it() -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    r = _StubRunner()
    h = (torch.randn(2, 5, 16)).to(torch.bfloat16)
    pos = torch.tensor([[1, 2], [2, 3]])
    g_on = mod.SanityGuardStats()  # default True
    assert g_on.eval_fp32_lm_head is True
    stub_prefix = types.SimpleNamespace(tail_ctx=None)
    out = mod.safe_forward_tail(r, h, stub_prefix, g_on, position_indices=pos, label="t")
    assert out.logits.dtype == torch.float32 and g_on.fp32_head_evals == 1 and r.forward_tail_calls == 0
    g_off = mod.SanityGuardStats(eval_fp32_lm_head=False)
    out2 = mod.safe_forward_tail(r, h, stub_prefix, g_off, position_indices=pos, label="t")
    assert g_off.fp32_head_evals == 0 and r.forward_tail_calls == 1
    # the FP32 path agrees with the BF16 path to BF16 rounding only
    assert float((out.logits - out2.logits.float()).abs().max()) < 0.5
    mod.clear_fp32_head_cache()


def test_g10_cli_flag_defaults_true_and_negation_works(monkeypatch) -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    monkeypatch.setattr(sys, "argv", ["x", "--config", "does_not_exist.yaml"])
    assert mod.parse_args().eval_fp32_lm_head is True
    monkeypatch.setattr(sys, "argv", ["x", "--config", "does_not_exist.yaml", "--no-eval-fp32-lm-head"])
    assert mod.parse_args().eval_fp32_lm_head is False


# ----------------------------------------------------------------------------------------------
# G7: one threshold set for bounded and unbounded arms; skipped steps counted
# ----------------------------------------------------------------------------------------------
def test_g7_guard_thresholds_symmetric_across_bounded_and_unbounded() -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    r = _StubRunner()
    h = torch.randn(2, 5, 16).to(torch.bfloat16)
    pos = torch.tensor([[1, 2], [2, 3]])
    tgt = torch.tensor([[3, 4], [5, 6]])
    pv = torch.ones(2, 2, dtype=torch.bool)
    ref = torch.zeros(2, 2, 64)  # uniform reference -> any confident logits look like a big 'lift'
    stub_prefix = types.SimpleNamespace(tail_ctx=None)
    res = {}
    for bounded in (True, False):
        g = mod.SanityGuardStats()
        mod.safe_forward_tail(r, h * 3, stub_prefix, g, position_indices=pos, is_bounded_span=bounded, ref_logits=ref, target_ids=tgt, pred_valid=pv, label="sym")
        res[bounded] = (g.retries_triggered, g.fp32_fallbacks, g.mismatches_caught)
    assert res[True] == res[False], res
    th = mod.GUARD_THRESHOLDS
    assert isinstance(th, dict) and "row_max_abs_lift" in th


def test_g7_training_skips_are_counted_not_silent() -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    from llm_efe_picbreeder.grafting import TailForwardOutput

    class _Cache:
        batch_size = 4
        hidden_at_hook = torch.zeros(4, 3, 8)
        content_mask = torch.ones(4, 3, dtype=torch.bool)
        base_log_probs = torch.zeros(4, 2, 5)
        valid_last_k_mask = torch.ones(4, 2, dtype=torch.bool)

        def slice_batch(self, idx):
            return self

    class _Runner:
        final_logit_softcapping = 30.0

        def forward_tail(self, h, c, **kw):
            n = h.shape[0]
            return TailForwardOutput(
                logits=torch.full((n, 2, 5), float("nan")), deeper_hidden=None, final_hidden=None, sliced_positions=None, sliced_mask=None
            )

    class _Ad(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, h, cm):
            return h + self.w

    pack = {"cache": _Cache(), "pred_pos": torch.zeros(4, 2, dtype=torch.long), "pred_valid": torch.ones(4, 2, dtype=torch.bool), "target_ids": torch.zeros(4, 2, dtype=torch.long)}
    out = mod.train_loreft_task(_Ad(), _Runner(), pack, {"cache": _Cache()}, steps=7, batch_size=2)
    assert out["skipped_steps"] == 7 and out["skipped_reasons"] == {"nonfinite_logits": 7}
    g = mod.SanityGuardStats()
    g.record_skipped_steps(out["skipped_steps"], out["skipped_reasons"])
    d = g.to_dict()
    assert d["skipped_train_steps"] == 7 and d["skipped_train_reasons"]["nonfinite_logits"] == 7


# ----------------------------------------------------------------------------------------------
# G8: not-measured is None (never a literal 1.0 / 0.0); aggregation and formatting are None-safe
# ----------------------------------------------------------------------------------------------
def test_g8_not_measured_aggregates_to_none_and_formats_nm() -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    a = mod._agg_list([None, None, None])
    assert a["mean"] is None and a["status"] == "not_measured" and a["n"] == 0
    b = mod._agg_list([0.1, None, 0.3])
    assert b["mean"] == pytest.approx(0.2) and b["status"] == "partially_measured" and b["n_missing"] == 1
    assert mod._fmt_opt(a) == "n/m" and mod._fmt_opt(b, ".2f") == "0.20"
    assert mod._opt_float(None) is None and mod._opt_float(2) == 2.0


# ----------------------------------------------------------------------------------------------
# G2: run fingerprint changes with config / hyperparameters / commit; mismatch is explained
# ----------------------------------------------------------------------------------------------
def test_g2_run_fingerprint_detects_changed_hyperparameters(tmp_path) -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    args = types.SimpleNamespace(**{k: 1 for k in mod._FP_ARG_KEYS})
    ck = tmp_path / "seed_42.pt"
    ck.write_bytes(b"ckpt-v1")
    fp1 = mod.compute_run_fingerprint("b2", 42, args, {"suite_b2": {"steps_per_task": 40}}, ck)
    ok, why = mod.fingerprint_matches(fp1, mod.compute_run_fingerprint("b2", 42, args, {"suite_b2": {"steps_per_task": 40}}, ck))
    assert ok, why
    args.b2_steps = 999
    ok2, why2 = mod.fingerprint_matches(fp1, mod.compute_run_fingerprint("b2", 42, args, {"suite_b2": {"steps_per_task": 40}}, ck))
    assert not ok2 and "hyperparams" in why2
    args.b2_steps = 1
    ck.write_bytes(b"ckpt-v2")  # stale Suite A checkpoint -> mismatch
    ok3, why3 = mod.fingerprint_matches(fp1, mod.compute_run_fingerprint("b2", 42, args, {"suite_b2": {"steps_per_task": 40}}, ck))
    assert not ok3 and "wave1_ckpt_sha256" in why3
    ok4, why4 = mod.fingerprint_matches(None, fp1)
    assert not ok4 and "legacy" in why4


# ----------------------------------------------------------------------------------------------
# G4: validation early stopping restores the best-val-lift checkpoint and records the chosen step
# ----------------------------------------------------------------------------------------------
def test_g4_val_early_stopper_restores_best_step() -> None:
    mod = _load_p3_gemma2_script("run_p3_suite_b_gemma2")
    V = 4
    p = nn.Parameter(torch.zeros(1))
    base = torch.zeros(1, 1, V)
    pack = {"base_logits": base, "target_ids": torch.zeros(1, 1, dtype=torch.long), "pred_valid": torch.ones(1, 1, dtype=torch.bool)}

    def logits_fn():  # lift = log-prob of the target token rises with p, then collapses past p=2
        x = float(p.item())
        lg = torch.zeros(1, 1, V)
        lg[0, 0, 0] = x if x <= 2.0 else 4.0 - 4.0 * x  # peak at x=2
        return lg

    st = mod.ValEarlyStopper([p], logits_fn, pack, every=1, patience=2)
    st.check(0)
    stop = False
    for step in range(1, 8):
        with torch.no_grad():
            p += 1.0
        stop = st.check(step)
        if stop:
            break
    info = st.finish(step)
    assert info["enabled"] and info["chosen_step"] == 2 and info["stopped_early"]
    assert float(p.item()) == pytest.approx(2.0)  # best checkpoint restored


# === Suite A Gemma-2 regression tests ===
# Append-ready pytest functions for tests/test_p3_grafting.py (Gemma-2 Suite A fixes G9 / G6 / G7 / G2).
# Self-contained: each test loads scripts/run_p3_suite_a_gemma2.py via importlib inline.


def _load_p3_suite_a_gemma2():
    import importlib.util
    import sys
    from pathlib import Path

    here = Path(__file__).resolve()
    cwd = Path.cwd().resolve()
    script = next(
        p / "scripts" / "run_p3_suite_a_gemma2.py"
        for p in [*here.parents, *cwd.parents, cwd, cwd / "llm_efe_picbreeder"]
        if (p / "scripts" / "run_p3_suite_a_gemma2.py").exists()
    )
    name = "_p3_suite_a_gemma2_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_g9_gemma2_suite_a_off_ppl_ratio_never_scores_pad_target():
    import math

    import torch
    import torch.nn.functional as F

    m = _load_p3_suite_a_gemma2()
    vocab = 7
    # One row of true length 4 padded to 6 (pad id 0): last valid position (3) has a PAD next token.
    input_ids = torch.tensor([[2, 3, 4, 5, 0, 0]])
    attn = torch.tensor([[1, 1, 1, 1, 0, 0]])
    pos = torch.tensor([[2, 3]])
    valid = torch.tensor([[True, True]])
    base = torch.zeros(1, 2, vocab)
    graft = torch.zeros(1, 2, vocab)
    graft[0, 0, 5] = 1.0  # position 2 -> true target token 5 (ids[3]) gets MORE mass
    graft[0, 1, 0] = -8.0  # position 3 -> PAD target (id 0) is heavily penalised; must NOT be scored
    with_mask = m._score_off_ppl_ratio(base, graft, input_ids, pos, valid, attention_mask=attn)
    no_mask = m._score_off_ppl_ratio(base, graft, input_ids, pos, valid)
    b_lp = F.log_softmax(base, dim=-1)
    g_lp = F.log_softmax(graft, dim=-1)
    expected = math.exp(float(-g_lp[0, 0, 5] + b_lp[0, 0, 5]))  # only the single non-pad target
    assert abs(with_mask - expected) < 1e-6
    assert with_mask < 1.0  # graft improves the only real target
    assert no_mask > with_mask + 1e-3  # legacy behaviour leaks the pad target into the ratio
    # every next-token is pad -> nothing to score -> neutral ratio
    only_pad = m._score_off_ppl_ratio(base, graft, input_ids, torch.tensor([[3, 4]]), valid, attention_mask=attn)
    assert only_pad == 1.0


def test_g6_gemma2_diverged_soft_prompt_control_cannot_grant_h1_beats_sp_3x():
    m = _load_p3_suite_a_gemma2()
    # Audit case: control fluency-cond lift -1.61, PPL 1.71x, UFR +0.0174.
    bad = m.p3_h1_symmetric_verdict(0.0174, -1.61, 1.71, True, float("nan"), wins=5, n_seeds=5)
    assert bad["h1_beats_sp_3x"] is False
    assert bad["control_valid"] is False
    assert not bad["verdict"].startswith("GO")
    # non-positive lift alone (finite, fluent, not diverged) is also invalid
    zero = m.p3_h1_symmetric_verdict(0.5, 0.0, 1.0, False, 999999.0, wins=5, n_seeds=5)
    assert zero["h1_beats_sp_3x"] is False and not zero["verdict"].startswith("GO")
    # fluency check failed (ppl > 1.15) with positive lift: invalid
    nonfluent = m.p3_h1_symmetric_verdict(0.9, 0.1, 1.40, False, 9.0, wins=5, n_seeds=5)
    assert nonfluent["h1_beats_sp_3x"] is False
    # healthy control: valid, ratio >= 3, 5/5 wins => True / GO
    ok = m.p3_h1_symmetric_verdict(0.6, 0.15, 1.02, False, 4.0, wins=5, n_seeds=5)
    assert ok["h1_beats_sp_3x"] is True and ok["verdict"] == "GO (CONFIRMED)"
    # healthy control but ratio < 3 => not beaten
    weak = m.p3_h1_symmetric_verdict(0.3, 0.2, 1.02, False, 1.5, wins=5, n_seeds=5)
    assert weak["h1_beats_sp_3x"] is False
    # signature must stay compatible with the Gemma-3 helper
    import inspect

    assert list(inspect.signature(m.p3_h1_symmetric_verdict).parameters)[:5] == [
        "ufr_lift_mean", "control_lift_mean", "control_ppl_ratio", "control_diverged", "raw_float_ratio",
    ]


def test_g6_gemma2_cross_family_rule_requires_both_auditors_on_same_statistic():
    m = _load_p3_suite_a_gemma2()

    def t(pf, pp, gf, gp, pc=1.0, gc=1.0):
        return {
            "pythia_160m": {"on_full": {"lift_mean": pf, "p_one_sided": pp}, "on_cont": {"lift_mean": 1.0, "p_one_sided": pc}},
            "gpt2": {"on_full": {"lift_mean": gf, "p_one_sided": gp}, "on_cont": {"lift_mean": 1.0, "p_one_sided": gc}},
        }

    assert m.p3_h1_cross_family_rule(t(0.5, 0.03, 0.4, 0.06))["ok"] is True
    # one auditor failing (old OR-over-four-tests rule would pass via any single test)
    assert m.p3_h1_cross_family_rule(t(0.5, 0.03, 0.4, 0.5, pc=0.01, gc=0.01))["ok"] is False
    assert m.p3_h1_cross_family_rule(t(0.5, 0.03, -0.1, 0.01))["ok"] is False


def test_g7_gemma2_training_counts_skipped_nonfinite_steps():
    import types

    import torch
    import torch.nn as nn

    m = _load_p3_suite_a_gemma2()
    n, k, vocab = 8, 2, 5

    class _Control(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(1))

        def forward(self, h, content_mask):
            return h * self.w

    class _Cache:
        batch_size = n

        def slice_batch(self, idx):
            return types.SimpleNamespace(
                hidden_at_hook=torch.ones(len(idx), 3, 4), content_mask=torch.ones(len(idx), 3, dtype=torch.bool)
            )

    class _Runner:
        calls = 0

        def forward_tail(self, h, sub, position_indices=None, **kw):
            type(self).calls += 1
            logits = h.sum(dim=(1, 2)).reshape(-1, 1, 1).expand(-1, k, vocab) * 0.01
            if type(self).calls in (1, 3):  # inject non-finite logits at steps 0 and 2
                logits = logits + float("nan")
            return types.SimpleNamespace(logits=logits)

    pack = {
        "cache": _Cache(),
        "pred_pos": torch.zeros(n, k, dtype=torch.long),
        "pred_valid": torch.ones(n, k, dtype=torch.bool),
        "target_ids": torch.zeros(n, k, dtype=torch.long),
    }
    ctl = _Control()
    res = m.train_unconstrained_soft_prompt(ctl, _Runner(), pack, steps=6, batch_size=4, seed=1)
    assert res["skipped_steps"] == 2
    assert torch.isfinite(ctl.w).all()  # skipped steps never touched the parameters
    assert res["init_ce"] == res["init_ce"] and res["final_ce"] == res["final_ce"]  # finite (not NaN)


def test_g2_gemma2_run_fingerprint_changes_with_hparams_config_commit_and_version():
    m = _load_p3_suite_a_gemma2()
    base = m.compute_run_fingerprint({"a": 1}, {"baseline_steps": 45}, git_commit="abc")
    assert base == m.compute_run_fingerprint({"a": 1}, {"baseline_steps": 45}, git_commit="abc")
    assert base != m.compute_run_fingerprint({"a": 1}, {"baseline_steps": 100}, git_commit="abc")
    assert base != m.compute_run_fingerprint({"a": 2}, {"baseline_steps": 45}, git_commit="abc")
    assert base != m.compute_run_fingerprint({"a": 1}, {"baseline_steps": 45}, git_commit="def")
    assert base != m.compute_run_fingerprint({"a": 1}, {"baseline_steps": 45}, git_commit="abc", script_version="v2")
    assert m._resolve_opt(None, 100, 45, int) == (100, "yaml")
    assert m._resolve_opt(None, None, 45, int) == (45, "default")
    assert m._resolve_opt(7, 100, 45, int) == (7, "cli")


# ===========================================================================
# 12. ROUND-2 AUDIT: Paper 4 scripts regression tests (F2 CLI / F6 / F7 / F10)
# ===========================================================================

"""Regression tests for the P4 scripts fixes (F2 CLI, F6, F7, F10). Plain pytest functions.

Merge into llm_efe_picbreeder/tests/test_p4_plasticity.py (or a sibling file). They only need
CPU torch; no model or SAE downloads.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_p4_script(name: str):
    path = _SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_p4script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# F7: resume fingerprints
# ---------------------------------------------------------------------------


def test_diag_fingerprint_deterministic_and_sensitive():
    diag = _load_p4_script("run_p4_plasticity_diag")
    cfg = {"steps_per_task": 50, "gen_max_new_tokens": 48, "multilayer_sites": [13, 17, 22]}
    fp = diag.compute_run_fingerprint(cfg, 42)
    assert fp == diag.compute_run_fingerprint(dict(reversed(list(cfg.items()))), 42)  # key order irrelevant
    assert len(fp) == 64
    assert fp != diag.compute_run_fingerprint({**cfg, "steps_per_task": 51}, 42)
    assert fp != diag.compute_run_fingerprint(cfg, 43)
    assert fp != diag.compute_run_fingerprint(cfg, 42, version="other_version")


def test_diag_fingerprint_mismatch_forces_recompute():
    diag = _load_p4_script("run_p4_plasticity_diag")
    fp = diag.compute_run_fingerprint({"a": 1}, 42)
    assert diag.fingerprint_matches({"run_fingerprint": fp, "summary": {}}, fp)
    assert not diag.fingerprint_matches({"summary": {}}, fp)  # legacy cache without fingerprint
    assert not diag.fingerprint_matches({"run_fingerprint": "deadbeef"}, fp)
    assert not diag.fingerprint_matches(None, fp)
    assert not diag.fingerprint_matches([fp], fp)


def test_diag_blind_audit_fingerprint_tracks_generations():
    diag = _load_p4_script("run_p4_plasticity_diag")
    run_fp = diag.compute_run_fingerprint({"x": 1}, 42)
    ver = diag.DIAG_FINGERPRINT_VERSION + "_blind_audit"
    a = diag.compute_run_fingerprint({"run": run_fp, "samples": {"arm": ["one"]}}, 42, version=ver)
    b = diag.compute_run_fingerprint({"run": run_fp, "samples": {"arm": ["two"]}}, 42, version=ver)
    assert a != b  # re-running one arm changes its samples and must invalidate the cached audit


# ---------------------------------------------------------------------------
# F6: diag script hygiene
# ---------------------------------------------------------------------------


def test_diag_uses_shared_lib_and_is_marked_superseded():
    diag = _load_p4_script("run_p4_plasticity_diag")
    from llm_efe_picbreeder.plasticity import dark_matter_audit as dma

    assert diag.SafeTailEvaluator is dma.SafeTailEvaluator  # no private copy
    assert diag._shared_compute_dark_matter_audit is dma.compute_dark_matter_audit
    src = (_SCRIPTS / "run_p4_plasticity_diag.py").read_text(encoding="utf-8")
    assert "class SafeTailEvaluator" not in src
    assert "torch.linalg.qr" not in src.split("def compute_orth_leak_against_basis")[0].split("def compute_dark_matter_audit")[-1]
    assert "Pre-Audit Verbatim-Split Diagnostic" in diag.__doc__
    assert diag.SUPERSEDED_TITLE == "Pre-Audit Verbatim-Split Diagnostic (Superseded)"
    assert "\u2014" not in src


def test_diag_pair_hash_distinguishes_continuations():
    diag = _load_p4_script("run_p4_plasticity_diag")
    assert diag._pair_hash("The capital of France is", " Paris") == diag._pair_hash("the capital  of france is", "paris ")
    assert diag._pair_hash("The capital of France is", " Paris") != diag._pair_hash("The capital of France is", " Lyon")


def test_diag_refuses_pre_fix_p3_reference_without_flag(monkeypatch):
    diag = _load_p4_script("run_p4_plasticity_diag")
    monkeypatch.setattr(sys, "argv", ["run_p4_plasticity_diag.py"])
    with pytest.raises(SystemExit) as ei:
        diag.main()
    assert "Superseded" in str(ei.value)


# ---------------------------------------------------------------------------
# F10: natural-threshold dormancy gate in preflight
# ---------------------------------------------------------------------------


class _FakeRouter:
    def __init__(self, taus, active: bool, d: int = 4):
        self.task_taus = torch.tensor(taus, dtype=torch.float32)
        self._active = active
        self.d_model = d

    def route(self, h, *, top1_only=True):
        lead = h.shape[:-1]
        n = int(self.task_taus.numel())
        act = torch.full(lead, self._active, dtype=torch.bool)
        gates = torch.where(act.unsqueeze(-1), torch.full((*lead, n), 0.5), torch.zeros((*lead, n)))
        z = torch.zeros((*lead, n))
        return SimpleNamespace(
            gate_weights=gates,
            active_mask=act,
            best_task_idx=torch.where(act, torch.zeros(lead, dtype=torch.long), torch.full(lead, -1)),
            best_task_gate=gates.max(dim=-1, keepdim=True).values,
            raw_scores=z,
            excess_z=z,
        )


class _FakeSafeEval:
    def __init__(self, shift: float = 0.0):
        self.shift = shift
        self.calls: list[dict] = []

    def forward_tail_safe(self, h, cache, **kw):
        self.calls.append(kw)
        base = cache.base_logits
        return SimpleNamespace(logits=base + self.shift * (h.float().sum() - cache.hidden_at_hook.float().sum()))


def _fake_cache(b=2, s=3, d=4, v=5, k=4):
    g = torch.Generator().manual_seed(0)
    return SimpleNamespace(
        hidden_at_hook=torch.randn(b, s, d, generator=g),
        content_mask=torch.tensor([[True, True, False], [True, True, True]]),
        base_logits=torch.randn(b, k, v, generator=g),
        valid_last_k_mask=torch.ones(b, k, dtype=torch.bool),
    )


def test_preflight_natural_dormancy_uses_real_taus_and_passes_when_dormant():
    pre = _load_p4_script("run_p4_phase0_preflight")
    cache = _fake_cache()
    router = _FakeRouter([0.37, 0.52], active=False)
    taus_before = router.task_taus.clone()
    graft = lambda h, cm: h  # dormant graft: exact identity
    se = _FakeSafeEval()
    rep = pre.natural_dormancy_check(graft, router, cache, se, tag="t")
    assert rep["forced_taus"] is False
    assert rep["calibrated_taus"] == pytest.approx([0.37, 0.52])
    assert torch.equal(router.task_taus, taus_before)  # never overwritten
    assert rep["gate_max"] == 0.0 and rep["active_tokens"] == 0 and rep["edit_abs_max"] == 0.0
    assert rep["gate_bitwise_zero"] is True and rep["mean_kl"] == 0.0 and rep["dormant_pass"] is True
    assert se.calls and se.calls[0]["force_consensus"] is True  # benchmark eval path


def test_preflight_natural_dormancy_fails_when_router_leaks_on_offtopic_text():
    pre = _load_p4_script("run_p4_phase0_preflight")
    cache = _fake_cache()
    router = _FakeRouter([0.37], active=True)
    graft = lambda h, cm: h + 1e-3 * cm.unsqueeze(-1).to(h.dtype)
    rep = pre.natural_dormancy_check(graft, router, cache, _FakeSafeEval(shift=1.0), tag="t")
    assert rep["active_tokens"] == int(cache.content_mask.sum())
    assert rep["gate_max"] > 0.0
    assert rep["gate_bitwise_zero"] is False
    assert rep["dormant_pass"] is False  # a leaking router is reported, not masked by forcing taus


def test_preflight_does_not_force_taus_to_make_dormancy_pass():
    src = (_SCRIPTS / "run_p4_phase0_preflight.py").read_text(encoding="utf-8")
    assert "task_taus.fill_" not in src
    assert "1e6" not in src
    assert "natural_dormancy" in src and "multilayer_safe_path_max_diff" in src


# ---------------------------------------------------------------------------
# F2 CLI: consensus flags on the gemma wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["run_p4_all_gemma2", "run_p4_all_gemma3"])
def test_wrapper_consensus_flags_validated_and_forwarded(name):
    mod = _load_p4_script(name)
    # no flags: argv forwarded untouched
    assert mod.prepare_argv(["--suite", "c1"]) == ["--suite", "c1"]
    # verify seed must be one of the requested seeds
    with pytest.raises(SystemExit):
        mod.prepare_argv(["--seeds", "1", "2", "--verify-consensus-seed", "3"])
    supported = mod.build_p4_arg_parser(mod.DEFAULT_CONFIG, "x")._option_string_actions
    argv = ["--force-consensus-evals", "--verify-consensus-seed", "1", "--seeds", "1", "2"]
    if "--force-consensus-evals" in supported and "--verify-consensus-seed" in supported:
        assert mod.prepare_argv(argv) == argv  # forwarded unchanged to run_p4_cli
    else:
        with pytest.raises(SystemExit):  # stale runner must not silently ignore a verification request
            mod.prepare_argv(argv)


def test_diag_dark_matter_adapter_delegates_to_shared_audit_and_keeps_report_keys():
    diag = _load_p4_script("run_p4_plasticity_diag")
    dm, n_atoms, n_tasks = 16, 64, 3
    g = torch.Generator().manual_seed(0)

    class _FakeSAE:
        d_model = dm
        apply_b_dec_to_input = False
        W_dec = torch.nn.functional.normalize(torch.randn(n_atoms, dm, generator=g), dim=-1)

        @property
        def d_sae(self):
            return n_atoms

        def reconstruct(self, h):
            a = torch.relu(h @ self.W_dec.T - 0.5)
            return a, a @ self.W_dec

        def preprocess_input(self, h):
            return h

    class _Bank:
        def forward_delta(self, h, cm, **kw):
            return 0.1 * torch.ones_like(h) * cm.unsqueeze(-1)

    packs = [
        {
            "cache": SimpleNamespace(content_mask=torch.ones(4, 6, dtype=torch.bool)),
            "h_layers": {17: torch.randn(4, 6, dm, generator=g)},
            "pp": torch.randint(0, 6, (4, 4), generator=g),
            "pv": torch.ones(4, 4, dtype=torch.bool),
        }
        for _ in range(n_tasks)
    ]
    atoms = {17: {t: {m: torch.randn(min(m, 16), dm, generator=g) for m in (8, 16, 64, 256)} for t in range(n_tasks)}}
    out = diag.compute_dark_matter_audit({17: _FakeSAE()}, atoms, {17: _Bank()}, packs)
    prim = out["primary"]
    for k in (
        "mean_rel_edit_norm", "proj_frac_m8", "proj_frac_m16", "proj_frac_m64", "proj_frac_m256",
        "dark_matter_outside_m256", "proj_frac_active_sae_support", "dark_matter_outside_active_sae",
        "sae_delta_recon_ratio", "sae_dark_matter_ratio_base", "sae_dark_matter_ratio_grafted", "sae_dark_matter_delta",
    ):
        assert k in prim
    assert prim["dark_matter_outside_m256"] == pytest.approx(1.0 - prim["proj_frac_m256"])
    assert 0.0 <= prim["proj_frac_m64"] <= 1.0

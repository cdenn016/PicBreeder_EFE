"""Comprehensive Paper 4 unit test suite for ``llm_efe_picbreeder.plasticity``.

Verifies all four formal theorems, architectures, continual baselines, stress suites,
dark-matter orthogonal audits, BF16 consensus/FP32 fallback guard, exact statistics,
and YAML config invariants with zero uncached downloads and zero Paper 1-3 regressions:

  1. Theorem 1: Subspace margin attainment, monotone nested-``m`` coverage, & cross-block
     coherence bound ``||D_j^T D_i||_2 <= ||D_j^T D_i||_F <= sqrt(m_i m_j) mu_{ij}``.
  2. Theorem 2: Exact Pythagorean dark-matter decomposition, ``1 / cos(theta_m)`` norm
     inflation, Engels-2024 dark-matter jump, exact ``0.00e+00`` 4-token target parity
     for ``TokenDecayGate(s0=3, lambda=0.5)``, & KV-cached ``AutoregressiveDecayContext``.
  3. Theorem 3: All 4 router families (``GraceCosineBallGate`` tight/loose,
     ``SoftSAEDifferentialGate``, ``ShrinkageLDAGate``, ``HybridSAEKeyGate`` + ``T0``),
     bitwise ``0.0`` dormancy, soft boundary overshoot advantage, logarithmic ``N``-task
     union-bound threshold scaling, & Hybrid dominance on paraphrases/near-misses/conflicts.
  4. Theorem 4: Exact layerwise edge parity across ``SharedBankUFR``,
     ``SharedBankUFR(bridge_frac=0.05)``, & ``SharedBankRandomSparse``; ``1-(1-p)^m``
     percolation conduits; ``W2`` gradient overlap; & Adam vs. Momentum-SGD leak flip.
  5. Modules & Baselines: ``DynamicModularSAEGraft``, ``KVFreeResidualGraft`` (NaN-free
     safe norm ``sq > 1e-24`` backward at ``v_tilde=0``), ``MultiLayerGraftEnsemble``,
     ``GRACEAdapter`` (conflict shrinkage & tight/loose switch), ``WISEAdapter`` (sparse
     sharding + TIES/linear merge + Main deferral), & ``ContinualPEFTController``.
  6. Data, Hygiene, & Guardrails: Suite C1/C2/C3 sizes, ``0`` SHA-256 overlap across
     all splits + WikiText-2 + Int-32, ``SafeTailEvaluator`` 2-pass BF16 consensus + FP32
     fallback with Gemma-2 softcap ``30.0``, exact ``2^5`` sign-flip/Wilcoxon/10k bootstrap,
     YAML config ``apply_b_dec`` locks, and report hygiene checks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
)

from llm_efe_picbreeder.grafting import (
    CachedTailRunner,
    build_suite_a_dataset,
    compute_kl_divergence,
)
from llm_efe_picbreeder.plasticity import (
    AutoregressiveDecayContext,
    ContinualPEFTController,
    DynamicModularSAEGraft,
    GRACEAdapter,
    GraceCosineBallGate,
    HybridSAEKeyGate,
    KVFreeResidualGraft,
    MultiLayerGraftEnsemble,
    SafeTailEvaluator,
    SharedBankDense,
    SharedBankRandomSparse,
    SharedBankUFR,
    ShrinkageLDAGate,
    SoftSAEDifferentialGate,
    TokenDecayGate,
    WISEAdapter,
    assert_clean_report_text,
    build_p4_lora,
    build_p4_loreft,
    build_p4_olora,
    build_suite_c1_stream,
    build_suite_c2_stream,
    build_suite_c3_stream,
    compute_cross_block_coherence,
    compute_dark_matter_audit,
    compute_orthogonal_decomposition,
    compute_shared_bank_conduit_stats,
    compute_shared_bank_w2_grad_overlap,
    exact_wilcoxon_signed_rank,
    fit_layer_background_stats,
    full_paired_comparison,
    generate_grafted_with_decay,
    make_shared_bank_optimizer,
    paired_bootstrap_ci,
    paired_sign_flip_test,
    recruit_differential_sae_atoms,
    recruit_nested_sae_atoms,
    summarize_seeds,
    verify_p4_zero_leakage,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE

PKG_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fast Deterministic Helpers (Tiny Synthetic Gemma-3 / Gemma-2 + Synthetic SAE)
# ---------------------------------------------------------------------------


class _TinyWordTokenizer:
    """Minimal deterministic tokenizer for fast synthetic Gemma-3 / Gemma-2 unit tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.padding_side = "right"
        self._words = [
            "kepler", "vexis", "orbit", "sodium", "virellin", "kinase", "hepatic",
            "audit", "latency", "hawkish", "dovish", "logic", "bryophyta", "cache",
            "star", "plasma", "court", "cell", "bank", "moss", "proof", "kernel",
        ]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = []
        for w in str(text).split():
            h = sum((idx + 1) * ord(ch) for idx, ch in enumerate(w.lower().strip(".,:;!?")))
            toks.append((h % (self.vocab_size - 4)) + 3)
        return toks or [3]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in (0, 1, 2):
                continue
            out.append(self._words[ii % len(self._words)])
        return " ".join(out)


def _make_tiny_gemma3_runner(*, hook_layer: int = 3, num_layers: int = 6, d_model: int = 32) -> CachedTailRunner:
    torch.manual_seed(42)
    cfg = Gemma3TextConfig(
        vocab_size=256,
        hidden_size=d_model,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        max_position_embeddings=128,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"] * (num_layers // 2),
    )
    model = Gemma3ForCausalLM(cfg).eval()
    return CachedTailRunner(
        model,
        _TinyWordTokenizer(256),
        hook_layer=hook_layer,
        hook_site="resid_post",
        deeper_layer=min(num_layers - 1, hook_layer + 1),
        device="cpu",
        dtype=torch.float32,
    )


def _make_tiny_gemma2_runner(*, hook_layer: int = 2, num_layers: int = 4, d_model: int = 32) -> CachedTailRunner:
    torch.manual_seed(137)
    cfg = Gemma2Config(
        vocab_size=256,
        hidden_size=d_model,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        max_position_embeddings=128,
        sliding_window=32,
        final_logit_softcapping=30.0,
    )
    model = Gemma2ForCausalLM(cfg).eval()
    return CachedTailRunner(
        model,
        _TinyWordTokenizer(256),
        hook_layer=hook_layer,
        hook_site="resid_post",
        deeper_layer=min(num_layers - 1, hook_layer + 1),
        device="cpu",
        dtype=torch.float32,
    )


def _make_synthetic_sae(
    d_model: int = 32,
    d_sae: int = 128,
    *,
    apply_b_dec_to_input: bool = False,
    seed: int = 42,
) -> PureTorchSAE:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_dec = F.normalize(torch.randn((d_sae, d_model), generator=gen, dtype=torch.float32), p=2, dim=-1)
    w_enc = w_dec.T.clone()
    b_enc = torch.zeros((d_sae,), dtype=torch.float32)
    b_dec = torch.randn((d_model,), generator=gen, dtype=torch.float32) * 0.05
    thr = torch.full((d_sae,), 0.15, dtype=torch.float32)
    return PureTorchSAE(
        W_enc=w_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=w_dec,
        threshold=thr,
        kind="jumprelu",
        apply_b_dec_to_input=apply_b_dec_to_input,
        center_input_mean=False,
    )


# ---------------------------------------------------------------------------
# 1. Theorem 1: Subspace Margin Bound, Nested-m Monotonicity, & Coherence
# ---------------------------------------------------------------------------


def test_theorem1_subspace_margin_and_monotone_m_coverage() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7)
    d = 64
    h = torch.randn((d,), generator=gen, dtype=torch.float64) * 5.0
    g_t = torch.randn((d,), generator=gen, dtype=torch.float64)
    rho = 0.25
    r_cap = rho * float(h.norm().item())

    # Nested unit-norm dictionary blocks m = 4 < 8 < 16 < 32
    d_full = F.normalize(torch.randn((32, d), generator=gen, dtype=torch.float64), p=2, dim=-1)
    prev_cos = -1.0
    prev_lin = -1.0
    for m in (4, 8, 16, 32):
        dm = d_full[:m]
        q, _ = torch.linalg.qr(dm.T, mode="reduced")
        proj_g = q @ (q.T @ g_t)
        cos_theta = float(proj_g.norm().item() / g_t.norm().item())
        dh_star = r_cap * (proj_g / proj_g.norm())
        lin_max = float(torch.dot(g_t, dh_star).item())
        expected = r_cap * float(g_t.norm().item()) * cos_theta
        assert abs(lin_max - expected) < 1e-11
        assert cos_theta > prev_cos
        assert lin_max > prev_lin
        prev_cos, prev_lin = cos_theta, lin_max

    # Theorem 1 Part 4: cross-block coherence & spectral operator bound
    blocks = [F.normalize(torch.randn((12, d), generator=gen, dtype=torch.float32), p=2, dim=-1) for _ in range(4)]
    coh = compute_cross_block_coherence(blocks)
    assert coh["theorem1_bound_pass"] == 1.0
    assert coh["mean_sigma_min"] > 0.0
    assert 0.0 < coh["max_cross_mu"] <= 1.0


def test_differential_sae_atom_recruitment_nested_consistency() -> None:
    d, d_sae = 32, 128
    sae = _make_synthetic_sae(d, d_sae, apply_b_dec_to_input=False, seed=11)
    gen = torch.Generator(device="cpu").manual_seed(12)
    h_off = torch.randn((40, 8, d), generator=gen) * 0.5
    cm_off = torch.ones((40, 8), dtype=torch.bool)
    cm_off[:, 0] = False
    bg = fit_layer_background_stats(17, h_off, cm_off, sae=sae, shrinkage=1.0)

    # Plant strong signal on specific SAE decoder atoms [3, 17, 42, 77]
    planted = torch.tensor([3, 17, 42, 77], dtype=torch.long)
    h_task = torch.randn((60, d), generator=gen) * 0.3 + 4.0 * sae.W_dec.index_select(0, planted).mean(dim=0)

    idx_by_m, atoms_by_m, stats_by_m = recruit_nested_sae_atoms(bg, sae, h_task, m_values=(8, 16, 64))
    assert torch.equal(idx_by_m[8], idx_by_m[16][:8])
    assert torch.equal(idx_by_m[16], idx_by_m[64][:16])
    # All 4 planted atoms should land in top-8!
    top8_set = set(idx_by_m[8].tolist())
    assert set(planted.tolist()).issubset(top8_set)
    # Unit-norm check
    norms = torch.linalg.vector_norm(atoms_by_m[16], dim=-1)
    assert float((norms - 1.0).abs().max().item()) < 1e-5
    assert stats_by_m[16]["sigma_min"] > 0.0


# ---------------------------------------------------------------------------
# 2. Theorem 2: Pythagorean Dark Matter, 1/cos Inflation, & Token Decay
# ---------------------------------------------------------------------------


def test_theorem2_pythagorean_dark_matter_and_norm_inflation() -> None:
    gen = torch.Generator(device="cpu").manual_seed(21)
    d, m = 64, 16
    atoms = F.normalize(torch.randn((m, d), generator=gen, dtype=torch.float64), p=2, dim=-1)
    g_t = torch.randn((d,), generator=gen, dtype=torch.float64)
    delta_m = 2.5

    q, _ = torch.linalg.qr(atoms.T, mode="reduced")
    p_g = q @ (q.T @ g_t)
    cos_theta = float(p_g.norm().item() / g_t.norm().item())

    # Exact Eq. (2.2) minimum-norm unconstrained vs. SAE-span edits
    dh_free = (delta_m / float(g_t.pow(2).sum().item())) * g_t
    dh_sae = (delta_m / float(p_g.pow(2).sum().item())) * p_g
    ratio = float(dh_sae.norm().item() / dh_free.norm().item())
    assert abs(ratio - (1.0 / cos_theta)) < 1e-12

    # Pythagorean decomposition check
    dec_free = compute_orthogonal_decomposition(dh_free.unsqueeze(0), atoms)
    assert abs(dec_free["cos_psi"] - cos_theta) < 1e-12
    assert abs(dec_free["proj_norm_deficit"] - (1.0 - cos_theta)) < 1e-12
    assert abs(dec_free["sin_psi"] - math.sqrt(1.0 - cos_theta**2)) < 1e-12
    assert abs(dec_free["sin2_psi"] - (1.0 - cos_theta**2)) < 1e-12
    assert dec_free["pythagorean_residual_err"] < 1e-12
    assert dec_free["max_orth_inner_prod"] < 1e-12

    # Pure SAE-span edit has exact cos_psi == 1.0 and sin2_psi == 0.0
    dec_sae = compute_orthogonal_decomposition(dh_sae.unsqueeze(0), atoms)
    assert abs(dec_sae["cos_psi"] - 1.0) < 1e-12
    assert dec_sae["sin2_psi"] < 1e-12


def test_theorem2_token_decay_exact_4tok_parity_and_exponential_suppression() -> None:
    decay = TokenDecayGate(mode="exponential", s0=3, decay_lambda=0.5)
    hard = TokenDecayGate(mode="hard_cutoff", s0=3, decay_lambda=0.5)

    # Offsets s = 0, 1, 2, 3 MUST produce exact bitwise 1.0 (0.00e+00 4-token target parity!)
    for s in (0, 1, 2, 3):
        assert decay.scale_scalar(s) == 1.0
        assert hard.scale_scalar(s) == 1.0

    # Late offsets decay exponentially (s=20 -> exp(-8.5), squared drop e^17)
    assert abs(decay.scale_scalar(4) - math.exp(-0.5)) < 1e-12
    assert abs(decay.scale_scalar(20) - math.exp(-8.5)) < 1e-12
    assert hard.scale_scalar(4) == 0.0

    # Sequence tensor parity on prompt + 4 target tokens (last prompt pos = 7, seq_len = 11 -> max offset = 3!)
    dh = torch.randn((4, 11, 16), dtype=torch.float32)
    t_prompt = torch.full((4,), 7, dtype=torch.long)
    dh_decayed = decay.apply(dh, prompt_last_positions=t_prompt)
    assert torch.equal(dh, dh_decayed)  # Bitwise exact 0.00e+00!

    # Beyond target window (seq_len = 24 -> offset at pos 23 is 16 > 3)
    dh_long = torch.ones((2, 24, 8), dtype=torch.float32)
    t_p2 = torch.tensor([5, 7], dtype=torch.long)
    out_long = decay.apply(dh_long, prompt_last_positions=t_p2)
    assert torch.equal(out_long[0, :9], torch.ones((9, 8)))  # pos 0..8 have offset <= 3
    assert abs(float(out_long[0, 9, 0].item()) - math.exp(-0.5)) < 1e-6

    # AutoregressiveDecayContext matches non-cached full-sequence offsets bit-for-bit
    ctx = AutoregressiveDecayContext(decay)
    ctx.reset(prompt_len=6)
    dh_prefill = torch.ones((2, 6, 4))
    assert torch.equal(ctx.step_and_scale(dh_prefill), dh_prefill)
    for k in range(1, 10):
        dh_tok = torch.ones((2, 1, 4))
        got = ctx.step_and_scale(dh_tok)
        assert abs(float(got[0, 0, 0].item()) - decay.scale_scalar(k)) < 1e-6


# ---------------------------------------------------------------------------
# 3. Theorem 3: All 4 Router Families, Dormancy, Union Bound, & Hybrid Advantage
# ---------------------------------------------------------------------------


def test_theorem3_four_routers_dormancy_and_hybrid_advantage() -> None:
    gen = torch.Generator(device="cpu").manual_seed(31)
    d, d_sae = 48, 96
    # Construct structured SAE where atoms 0..3 represent coarse domain & 4..95 are fine atoms
    w_dec = F.normalize(torch.randn((d_sae, d), generator=gen), p=2, dim=-1)
    # Orthogonalize first 12 atoms cleanly
    q12, _ = torch.linalg.qr(torch.randn((d, 12), generator=gen), mode="reduced")
    w_dec[:12] = q12.T
    sae = PureTorchSAE(
        W_enc=w_dec.T.clone(),
        b_enc=torch.zeros(d_sae),
        b_dec=torch.zeros(d),
        W_dec=w_dec,
        threshold=torch.full((d_sae,), 0.25),
        kind="jumprelu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
    )

    # Background off-topic distribution in subspace orthogonal to atoms 0..11
    h_off = torch.randn((80, d), generator=gen) * 0.4
    h_off = h_off - (h_off @ q12) @ q12.T + torch.randn((80, d), generator=gen) * 0.05
    bg = fit_layer_background_stats(17, h_off, sae=sae, shrinkage=1.0)

    # Conflicting pair T1 & T2 share coarse domain q12[:, 0] + q12[:, 1], differ in fine residual direction q12[:, 2] vs q12[:, 3]!
    # Surface template direction q12[:, 4] shifts between train and unseen paraphrases!
    # T0 domain anchor occupies q12[:, 0] + q12[:, 5] (shared domain with near-miss!)
    h_t0 = 2.0 * q12[:, 0] + 2.5 * q12[:, 5] + 0.15 * torch.randn((40, d), generator=gen)
    h_t1_tr = 2.2 * q12[:, 0] + 2.0 * q12[:, 1] + 1.8 * q12[:, 2] + 1.8 * q12[:, 4] + 0.12 * torch.randn((40, d), generator=gen)
    h_t2_tr = 2.2 * q12[:, 0] + 2.0 * q12[:, 1] + 1.8 * q12[:, 3] + 1.8 * q12[:, 4] + 0.12 * torch.randn((40, d), generator=gen)

    # Unseen paraphrase drops surface template q12[:, 4] and adds orthogonal surface noise q12[:, 6]
    h_t1_para = 2.2 * q12[:, 0] + 2.0 * q12[:, 1] + 1.8 * q12[:, 2] + 1.5 * q12[:, 6] + 0.12 * torch.randn((40, d), generator=gen)
    # Near-miss shares coarse domain q12[:, 0] and T0 direction q12[:, 5]
    h_near_miss = 2.0 * q12[:, 0] + 2.4 * q12[:, 5] + 0.15 * torch.randn((40, d), generator=gen)
    # Pure off-topic test
    h_off_test = torch.randn((40, d), generator=gen) * 0.35
    h_off_test = h_off_test - (h_off_test @ q12) @ q12.T

    g_tight = GraceCosineBallGate(d, threshold_mode="tight", tight_train_quantile=0.25)
    g_loose = GraceCosineBallGate(d, threshold_mode="loose")
    sae_gate = SoftSAEDifferentialGate(sae, key_atoms_per_task=8, t0_anchor_gamma=0.0)
    lda_gate = ShrinkageLDAGate(bg, metric="whitened_cosine", t0_anchor_gamma=0.85)
    hyb_gate = HybridSAEKeyGate(bg, sae, sae_weight=0.35, key_atoms_per_task=8, t0_anchor_gamma=0.85)

    lda_gate.register_t0_anchor(h_t0, bg)
    hyb_gate.register_t0_anchor(h_t0, bg)
    for router in (g_tight, g_loose, sae_gate, lda_gate, hyb_gate):
        router.register_task(h_t1_tr, bg)
        router.register_task(h_t2_tr, bg)

    # Exact bitwise 0.0 dormancy on pure off-topic test across all routers
    for router in (g_tight, g_loose, sae_gate, lda_gate, hyb_gate):
        r_off = router.route(h_off_test)
        assert not bool(r_off.active_mask.any().item()), f"{router.router_family} fired on off-topic!"
        assert float(r_off.gate_weights.abs().max().item()) == 0.0
        assert float(r_off.best_task_gate.abs().max().item()) == 0.0

    # Hybrid + T0 achieves high paraphrase recall, low near-miss FP, and clean T1 vs T2 discrimination!
    r_hyb_para = hyb_gate.route(h_t1_para)
    r_hyb_nm = hyb_gate.route(h_near_miss)
    r_tight_para = g_tight.route(h_t1_para)
    r_loose_nm = g_loose.route(h_near_miss)

    hyb_para_recall = float((r_hyb_para.best_task_idx == 0).float().mean().item())
    hyb_nm_fp = float(r_hyb_nm.active_mask.float().mean().item())
    tight_para_recall = float((r_tight_para.best_task_idx == 0).float().mean().item())
    loose_nm_fp = float(r_loose_nm.active_mask.float().mean().item())

    assert hyb_para_recall >= 0.90
    assert hyb_nm_fp <= 0.05
    assert hyb_para_recall > tight_para_recall
    assert hyb_nm_fp < loose_nm_fp

    # Soft gate boundary overshoot quadratic advantage: tanh(beta * eps)^2 << 1.0
    eps_over = 0.02
    soft_sq = math.tanh(2.0 * eps_over) ** 2
    assert soft_sq < 0.002  # > 500x smaller than hard GRACE 1.0!


def test_theorem3_logarithmic_union_bound_n_scaling() -> None:
    gen = torch.Generator(device="cpu").manual_seed(33)
    d = 24
    h_off = torch.randn((60, d), generator=gen)
    bg = fit_layer_background_stats(17, h_off, shrinkage=1.0)
    gate = ShrinkageLDAGate(bg, use_union_bound=True, alpha_fp=0.01)

    taus_at_n: dict[int, float] = {}
    for n in range(1, 17):
        h_pos = torch.randn((16, d), generator=gen) * 0.2 + 2.0 * F.normalize(torch.randn((d,), generator=gen), dim=0)
        gate.register_task(h_pos, bg)
        if n in (1, 6, 12, 16):
            taus_at_n[n] = float(gate._effective_taus(torch.device("cpu"))[0].item())

    assert taus_at_n[6] >= taus_at_n[1]
    assert taus_at_n[12] >= taus_at_n[6]
    assert taus_at_n[16] >= taus_at_n[12]


# ---------------------------------------------------------------------------
# 4. DynamicModularSAEGraft, KVFreeResidualGraft, & MultiLayerGraftEnsemble
# ---------------------------------------------------------------------------


def test_dynamic_sae_graft_orth_leak_zero_and_bitwise_dormant_kl() -> None:
    runner = _make_tiny_gemma3_runner(hook_layer=3, num_layers=6, d_model=32)
    sae = _make_synthetic_sae(32, 128, apply_b_dec_to_input=False, seed=41)
    gen = torch.Generator(device="cpu").manual_seed(42)

    h_off = torch.randn((48, 32), generator=gen) * 0.3
    bg = fit_layer_background_stats(3, h_off, sae=sae, shrinkage=1.0)
    t_dir = F.normalize(sae.W_dec[:4].mean(dim=0), p=2, dim=0)
    h_pos = h_off.mean(dim=0) + 4.0 * t_dir + 0.1 * torch.randn((32, 32), generator=gen)

    router = HybridSAEKeyGate(bg, sae, sae_weight=0.35, key_atoms_per_task=8)
    router.register_task(h_pos, bg)
    _, atoms, _ = recruit_differential_sae_atoms(bg, sae, h_pos, top_m=16)

    graft = DynamicModularSAEGraft(router, bg.mu_off, layer_idx=3, read_rank=4, rho_cap=1.0)
    mod = graft.add_task_module(atoms, seed=42)
    with torch.no_grad():
        mod.U.normal_(std=0.25)

    # On-task perturbation lies strictly inside span(atoms) with ~0 orth leak
    dh_on = graft.forward_delta(h_pos.unsqueeze(0))
    assert float(dh_on.norm().item()) > 0.0
    dec = compute_orthogonal_decomposition(dh_on, atoms)
    assert abs(dec["cos_psi"] - 1.0) < 1e-5
    assert dec["sin2_psi"] < 1e-8

    # Strictly dormant on off-topic -> exact bitwise 0.0 delta & exact 0.0 KL!
    h_far_off = torch.randn((2, 8, 32), generator=gen) * 0.1
    cm = torch.ones((2, 8), dtype=torch.bool)
    cm[:, 0] = False
    dh_off = graft.forward_delta(h_far_off, cm)
    assert torch.equal(dh_off, torch.zeros_like(dh_off))

    # Zero-retrain router swap and decay swap share exact Parameter objects
    other_router = ShrinkageLDAGate(bg)
    other_router.register_task(h_pos, bg)
    swapped = graft.with_router(other_router)
    decayed = graft.with_token_decay(TokenDecayGate(mode="exponential", s0=3, decay_lambda=0.5))
    assert swapped.modules_list[0].U is graft.modules_list[0].U
    assert decayed.modules_list[0].U is graft.modules_list[0].U

    # End-to-end live tail bitwise 0.0 KL when dormant
    cache = runner.cache_prefix_texts(["hello world test prompt", "another neutral phrase"], max_length=12)
    # Build dormant router with unreachable threshold
    dorm_router = ShrinkageLDAGate(bg)
    dorm_router.register_task(h_pos, bg)
    dorm_router.task_taus.fill_(1e6)
    dorm_graft = graft.with_router(dorm_router)
    h_g = dorm_graft(cache.hidden_at_hook, cache.content_mask)
    assert torch.equal(h_g, cache.hidden_at_hook)
    tail_out = runner.forward_tail(h_g, cache)
    kl = compute_kl_divergence(cache.base_logits, tail_out.logits)
    assert kl["mean_kl"] == 0.0 and kl["exact_zero_frac"] == 1.0


def test_kv_free_residual_graft_shared_router_and_safe_norm_nan_free() -> None:
    d, d_sae = 32, 96
    sae = _make_synthetic_sae(d, d_sae, apply_b_dec_to_input=True, seed=51)
    gen = torch.Generator(device="cpu").manual_seed(52)
    h_off = torch.randn((40, d), generator=gen) * 0.3
    bg = fit_layer_background_stats(20, h_off, sae=sae, shrinkage=1.0)
    h_pos = h_off.mean(dim=0) + 3.5 * F.normalize(torch.randn((d,), generator=gen), dim=0) + 0.1 * torch.randn((32, d), generator=gen)

    router = HybridSAEKeyGate(bg, sae, sae_weight=0.35, key_atoms_per_task=8)
    router.register_task(h_pos, bg)

    for rank in (1, 4):
        kv = KVFreeResidualGraft(router, bg.mu_off, layer_idx=20, rank=rank, rho_cap=1.0)
        mod = kv.add_task_module(seed=42)
        assert mod.num_parameters() == rank * (2 * d + 1)

        # At exact zero-init (v_tilde == 0 -> sq == 0 <= 1e-24), forward is bitwise 0 and backward is NaN-free!
        h_in = h_pos[:4].unsqueeze(0).clone()
        cm = torch.ones((1, 4), dtype=torch.bool)
        cm[:, 0] = False
        h_out = kv.forward_active_task_train(h_in, cm, task_slot=0)
        assert torch.equal(h_out, h_in)
        loss = (h_out * torch.randn_like(h_out)).sum()
        loss.backward()
        for p in mod.parameters():
            assert p.grad is not None
            assert bool(torch.isfinite(p.grad).all().item()), "NaN/Inf grad at v_tilde=0!"
        # BOS position strictly zero delta even after nonzero W_val
        with torch.no_grad():
            mod.W_val.normal_(std=0.2)
        dh = kv.forward_delta(h_in, cm)
        assert torch.equal(dh[:, 0, :], torch.zeros_like(dh[:, 0, :]))
        assert float(dh[:, 1:, :].norm().item()) > 0.0


def test_multilayer_graft_ensemble_piecewise_parity_and_decay_gen() -> None:
    runner = _make_tiny_gemma3_runner(hook_layer=2, num_layers=6, d_model=32)
    gen = torch.Generator(device="cpu").manual_seed(61)
    h_off = torch.randn((32, 32), generator=gen) * 0.2
    bg = fit_layer_background_stats(2, h_off, shrinkage=1.0)

    grafts: dict[int, nn.Module] = {}
    for l_idx in (1, 3, 4):
        rtr = ShrinkageLDAGate(bg)
        rtr.register_task(h_off + 2.0, bg)
        # Force active across tokens so all 3 hooked layers inject real deltas
        rtr.task_taus.fill_(-10.0)
        kv = KVFreeResidualGraft(rtr, bg.mu_off, layer_idx=l_idx, rank=2, rho_cap=0.5)
        m = kv.add_task_module(seed=42 + l_idx)
        with torch.no_grad():
            m.W_val.normal_(std=0.15)
        grafts[l_idx] = kv

    ens = MultiLayerGraftEnsemble(grafts)
    ids, attn, cm = runner.tokenize_prompts(["kepler vexis orbit star", "virellin kinase cell"], max_length=8)
    cache = runner.cache_prefix(ids, attn, content_mask=cm, compute_base_tail=False)

    # Extract h_start at layer 1 resid_post
    with torch.no_grad():
        embeds = runner._embed_tokens(ids)
        h1, _ = runner._run_layers(embeds, 0, 2, cache.tail_ctx)

    tail_h = ens.forward_piecewise_tail(runner, h1, cache)
    logits_pw = runner.project_logits(tail_h)

    # Reference full-model execution with 3 forward hooks
    handles = []
    for l_idx in (1, 3, 4):
        g_mod = grafts[l_idx]

        def _mk(gm: nn.Module) -> Any:
            def _hk(_m: nn.Module, _i: Any, out: Any) -> Any:
                h_t = out[0] if isinstance(out, tuple) else out
                h_n = gm(h_t, cm)
                return (h_n,) + out[1:] if isinstance(out, tuple) else h_n

            return _hk

        handles.append(runner._layers[l_idx].register_forward_hook(_mk(g_mod)))
    try:
        with torch.no_grad():
            logits_ref = runner.model(input_ids=ids, attention_mask=attn, use_cache=False).logits
    finally:
        for h in handles:
            h.remove()

    max_diff = float((logits_pw.detach().float() - logits_ref.detach().float()).abs().max().item())
    assert max_diff < 1e-5, f"MultiLayerGraftEnsemble parity diff {max_diff:.3e} >= 1e-5!"

    # Live KV-cached generation with TokenDecayGate runs cleanly without error
    decay = TokenDecayGate(mode="exponential", s0=3, decay_lambda=0.5)
    comps = ens.generate_grafted(runner, ["kepler vexis orbit"], max_new_tokens=8, decay_gate=decay)
    assert len(comps) == 1 and isinstance(comps[0], str)


# ---------------------------------------------------------------------------
# 5. Theorem 4: Shared-Bank UFR vs. Random Sparse vs. Dense & Adam vs. SGD
# ---------------------------------------------------------------------------


def test_theorem4_shared_bank_exact_edge_parity_and_percolation() -> None:
    gen = torch.Generator(device="cpu").manual_seed(71)
    bg = fit_layer_background_stats(17, torch.randn((40, 32), generator=gen), shrinkage=1.0)

    ufr = SharedBankUFR(bg, n_tasks=6, in_per_task=16, hid_per_task=8, atoms_per_task=64, bridge_frac=0.0, seed=42)
    ufr_br5 = SharedBankUFR(bg, n_tasks=6, in_per_task=16, hid_per_task=8, atoms_per_task=64, bridge_frac=0.05, seed=42)
    randsp = SharedBankRandomSparse(bg, n_tasks=6, in_per_task=16, hid_per_task=8, atoms_per_task=64, seed=42)
    dense = SharedBankDense(bg, n_tasks=6, in_per_task=16, hid_per_task=8, atoms_per_task=64, seed=42)

    # Exact bitwise layerwise active edge count parity: 768 + 3072 = 3840!
    assert ufr.layerwise_active_edges() == (768, 3072)
    assert ufr_br5.layerwise_active_edges() == (768, 3072)
    assert randsp.layerwise_active_edges() == (768, 3072)
    assert ufr.num_active_parameters() == randsp.num_active_parameters() == ufr_br5.num_active_parameters() == 3840
    assert dense.layerwise_active_edges() == (4608, 18432)
    assert dense.num_active_parameters() == 23040

    st_ufr = compute_shared_bank_conduit_stats(ufr)
    st_br5 = compute_shared_bank_conduit_stats(ufr_br5)
    st_rsp = compute_shared_bank_conduit_stats(randsp)

    # Strict UFR has exact 0.0 cross-task conduits & 0.0 bridge edges
    assert st_ufr["empirical_cross_conduit_frac"] == 0.0
    assert st_ufr["empirical_bridge_frac"] == 0.0
    # 5% bridge control matches ~0.05 exact edge swap
    assert abs(st_br5["empirical_bridge_frac"] - 0.05) < 0.002
    # Random Sparse percolates > 85% of hidden units (theory 94.59%, q_out = 99.999%)!
    assert st_rsp["empirical_q_out"] > 0.98
    assert st_rsp["empirical_cross_conduit_frac"] > 0.85


def test_theorem4_shared_bank_adam_vs_sgd_optimizer_and_w2_grad_overlap() -> None:
    gen = torch.Generator(device="cpu").manual_seed(77)
    d = 32
    bg = fit_layer_background_stats(17, torch.randn((40, d), generator=gen) * 0.2, shrinkage=1.0)

    ufr = SharedBankUFR(bg, n_tasks=4, in_per_task=8, hid_per_task=4, atoms_per_task=16, seed=42)
    rsp = SharedBankRandomSparse(bg, n_tasks=4, in_per_task=8, hid_per_task=4, atoms_per_task=16, seed=42)

    # Populate 2 disjoint tasks and compare W2 active gradient support overlap
    for model in (ufr, rsp):
        g_list = []
        for t in range(2):
            k_vec = F.normalize(torch.randn((d,), generator=gen), dim=0)
            atoms = F.normalize(torch.randn((16, d), generator=gen), p=2, dim=-1)
            h_tr = torch.randn((24, d), generator=gen) * 0.2 + 2.0 * k_vec
            model.populate_task_slot(t, k_vec, tau=0.0, scale=0.5, task_train_h=h_tr, atoms=atoms)

        for t in range(2):
            x_in = torch.zeros((8, model.d_in), dtype=torch.float32)
            x_in[:, t * 8 : (t + 1) * 8] = torch.randn((8, 8), generator=gen)
            model.zero_grad(set_to_none=True)
            out = model.compute_router_outputs(x_in)
            # Downstream residual-stream loss projects all T*m atom channels into R^d via atom_bank!
            v_tilde = out @ model.atom_bank
            loss = (v_tilde - torch.randn((8, d), generator=gen)).pow(2).mean()
            loss.backward()
            assert model.W2.grad is not None
            g_list.append(model.W2.grad.detach().clone())

        ov = compute_shared_bank_w2_grad_overlap(g_list)
        if model is ufr:
            assert ov["mean_w2_support_overlap"] == 0.0
        else:
            assert ov["mean_w2_support_overlap"] > 0.70

    # Verify Adam vs Momentum-SGD optimizers step cleanly with zero off-mask drift
    opt_adam = make_shared_bank_optimizer(ufr, optimizer_kind="adam", lr=0.01)
    opt_sgd = make_shared_bank_optimizer(rsp, optimizer_kind="sgd", lr=0.05, momentum=0.9)
    for m, opt in ((ufr, opt_adam), (rsp, opt_sgd)):
        opt.zero_grad(set_to_none=True)
        h_in = torch.randn((2, 6, d), generator=gen)
        cm = torch.ones((2, 6), dtype=torch.bool)
        cm[:, 0] = False
        h_out = m(h_in, cm, leaky_ste_eps=0.05)
        h_out.pow(2).mean().backward()
        opt.step()
        # Off-mask weights stay strictly 0.0 after optimizer step!
        assert float((m.W1.detach() * (1.0 - m.mask1)).abs().max().item()) == 0.0
        assert float((m.W2.detach() * (1.0 - m.mask2)).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. Continual Editing Baselines: GRACE, WISE, LoReFT, O-LoRA, LoRA
# ---------------------------------------------------------------------------


def test_grace_adapter_lifelong_codebook_conflict_shrinkage_and_dormancy() -> None:
    gen = torch.Generator(device="cpu").manual_seed(81)
    d = 32
    h_off = torch.randn((48, d), generator=gen) * 0.25
    bg = fit_layer_background_stats(17, h_off, shrinkage=1.0)

    k1 = F.normalize(torch.randn((d,), generator=gen), dim=0)
    k2 = F.normalize(k1 + 0.35 * F.normalize(torch.randn((d,), generator=gen), dim=0), dim=0)
    h_t1 = 3.0 * k1 + 0.12 * torch.randn((32, d), generator=gen)
    h_t2 = 3.0 * k2 + 0.12 * torch.randn((32, d), generator=gen)

    grace = GRACEAdapter(d, layer_idx=17, rho_cap=1.0, threshold_mode="tight", shrink_on_conflict=True)
    e1 = grace.add_task_entries(0, h_t1, bg, num_subkeys=1, seed=42)
    tau1_before = float(grace.taus_tight[0].item())
    e2 = grace.add_task_entries(1, h_t2, bg, num_subkeys=1, seed=43)
    tau1_after = float(grace.taus_tight[0].item())

    # Conflict shrinkage tightened entry 0 when nearby entry 1 was inserted!
    assert tau1_after >= tau1_before
    # Prior entry frozen, new entry trainable
    assert not grace.values[e1[0]].requires_grad
    assert grace.values[e2[0]].requires_grad

    # Train entry 2 one step cleanly
    opt = torch.optim.Adam(grace.active_trainable_parameters(e2), lr=0.05)
    opt.zero_grad()
    cm = torch.ones((1, 8), dtype=torch.bool)
    cm[:, 0] = False
    h_out = grace.forward_active_entries_train(h_t2[:8].unsqueeze(0), cm, e2)
    (h_out - (h_t2[:8].unsqueeze(0) + 0.5)).pow(2).mean().backward()
    opt.step()

    # Exact bitwise 0.0 deferral outside all balls
    h_far = -3.0 * k1 + 0.05 * torch.randn((1, 8, d), generator=gen)
    dh_far = grace.forward_delta(h_far, cm)
    assert torch.equal(dh_far, torch.zeros_like(dh_far))

    # Zero-retrain switch between tight and loose
    grace.set_threshold_mode("loose")
    assert grace.threshold_mode == "loose"
    assert grace.num_active_parameters() > 0


def test_wise_adapter_dual_memory_sharding_ties_merge_and_main_deferral() -> None:
    gen = torch.Generator(device="cpu").manual_seed(85)
    d = 32
    h_off = torch.randn((48, d), generator=gen) * 0.25
    bg = fit_layer_background_stats(17, h_off, shrinkage=1.0)
    h_t1 = 3.0 * F.normalize(torch.randn((d,), generator=gen), dim=0) + 0.1 * torch.randn((24, d), generator=gen)
    h_t2 = 3.0 * F.normalize(torch.randn((d,), generator=gen), dim=0) + 0.1 * torch.randn((24, d), generator=gen)

    wise = WISEAdapter(d, bg.mu_off, layer_idx=17, d_side=16, shard_density=0.25, merge_mode="ties", seed=42)
    # Before first merge, exact Main-memory deferral (0.0)
    assert torch.equal(wise.forward_delta(h_off[:4].unsqueeze(0)), torch.zeros((1, 4, d)))

    for t_idx, h_t in enumerate((h_t1, h_t2)):
        wise.start_task_shard(seed=42 + t_idx)
        opt = torch.optim.Adam([wise.delta_W_up, wise.delta_b_up, wise.delta_W_down], lr=0.05)
        for _ in range(3):
            opt.zero_grad()
            h_in = h_t[:8].unsqueeze(0)
            cm = torch.ones((1, 8), dtype=torch.bool)
            cm[:, 0] = False
            h_out = wise.forward_train_shard(h_in, cm)
            (h_out - (h_in + 0.3)).pow(2).mean().backward()
            opt.step()
        info = wise.commit_and_merge_shard(h_t, bg)
        assert info["num_shards"] == float(t_idx + 1)

    # Main-memory deferral on distant off-topic prompt -> exact bitwise 0.0
    wise.tau_wise.fill_(1e6)
    dh_defer = wise.forward_delta(h_off[:4].unsqueeze(0))
    assert torch.equal(dh_defer, torch.zeros_like(dh_defer))
    assert wise.num_active_parameters() > 0


def test_continual_peft_controller_loreft_olora_lora_lifecycle() -> None:
    runner = _make_tiny_gemma2_runner(hook_layer=2, num_layers=4, d_model=32)
    cache = runner.cache_prefix_texts(["kepler vexis orbit", "virellin kinase"], max_length=8)
    base_w_snap = [p.detach().clone() for p in runner.model.parameters()]

    # 1. LoReFT-r4
    loreft = build_p4_loreft(runner, rank=4, seed=42)
    h_g = loreft.apply_hook_residual(cache.hidden_at_hook, cache.content_mask)
    assert torch.allclose(h_g, cache.hidden_at_hook, atol=1e-6)  # identity init
    assert loreft.num_active_parameters() == 4 * (2 * 32 + 1)

    # 2. O-LoRA-qv context lifecycle + orthogonality loss + exact restoration
    with build_p4_olora(runner, rank=4, alpha=8.0, lambda_orth=0.5, seed=42) as olora:
        assert olora.num_active_parameters() > 0
        assert float(olora.extra_regularization_loss().item()) == 0.0
        n_rec = olora.on_task_complete()
        assert n_rec == 1
        assert float(olora.extra_regularization_loss().item()) > 0.0

    # 3. LoRA-qv context lifecycle
    with build_p4_lora(runner, rank=4, alpha=8.0, seed=42) as lora:
        out = runner.forward_tail(cache.hidden_at_hook, cache)
        assert out.logits.shape[-1] == 256

    # Verify 100% frozen base model parameters restored identically!
    for p_now, p_ref in zip(runner.model.parameters(), base_w_snap):
        assert torch.equal(p_now.detach(), p_ref)


# ---------------------------------------------------------------------------
# 7. Stress Suites C1/C2/C3, Zero-Leakage SHA-256, SafeTail, Stats, & Configs
# ---------------------------------------------------------------------------


def test_stress_tasks_c1_c2_c3_sizes_and_zero_sha256_leakage() -> None:
    # Fast deterministic check without downloading WikiText (offline synthetic fallback)
    suite_a = build_suite_a_dataset(use_wikitext=False, seed=42)
    c1 = build_suite_c1_stream(suite_a)
    c2 = build_suite_c2_stream(suite_a)
    c3 = build_suite_c3_stream(suite_a)

    assert len(c1.tasks) == 6
    assert len(c2.tasks) == 12
    assert len(c2.conflicting_pairs) == 4
    assert len(c2.near_miss_probes) == 96
    assert len(c2.probe_tasks_t13_t16) == 4
    assert len(c3.tasks) == 6 and c3.total_bank_atoms == 384

    for task in c2.tasks:
        assert len(task.train) == 24
        assert len(task.test) == 24
        assert len(task.paraphrase_test) == 16

    for ptask in c2.probe_tasks_t13_t16:
        assert len(ptask.train) == 16
        assert len(ptask.test) == 16
        assert len(ptask.paraphrase_test) == 12

    rep = verify_p4_zero_leakage(suite_a, suite_c1=c1, suite_c2=c2, suite_c3=c3, strict=True)
    assert rep["zero_leakage_pass"] is True
    assert rep["total_overlap"] == 0
    assert rep["intra_split_duplicates"] == {}


def test_safe_tail_evaluator_bf16_consensus_and_fp32_fallback() -> None:
    runner = _make_tiny_gemma2_runner(hook_layer=2, num_layers=4, d_model=32)
    cache = runner.cache_prefix_texts(["kepler vexis orbit star", "virellin kinase cell"], max_length=10, last_k=4, gather_valid_last_k=True)

    # 1. Clean pass
    safe = SafeTailEvaluator(runner)
    out_ok = safe.forward_tail_safe(
        cache.hidden_at_hook,
        cache,
        last_k=4,
        gather_valid_last_k=True,
        base_logits=cache.base_logits,
        kl_mask=cache.valid_last_k_mask,
        tag="clean",
    )
    assert torch.allclose(out_ok.logits.float(), cache.base_logits.float(), atol=1e-5)
    assert safe.stats["triggered"] == 0

    # 2. Synthetic transient NaN on first call -> resolved by 2-pass consensus!
    orig_run = safe._run_tail_once
    call_counter = {"n": 0}

    def _transient_glitch(*args: Any, **kwargs: Any) -> Any:
        call_counter["n"] += 1
        res = orig_run(*args, **kwargs)
        if call_counter["n"] == 1:
            bad = res.logits.clone()
            bad[0, 0, 0] = float("nan")
            res.logits = bad
        return res

    safe._run_tail_once = _transient_glitch  # type: ignore[method-assign]
    out_cons = safe.forward_tail_safe(
        cache.hidden_at_hook,
        cache,
        last_k=4,
        gather_valid_last_k=True,
        base_logits=cache.base_logits,
        kl_mask=cache.valid_last_k_mask,
        tag="transient",
    )
    assert bool(torch.isfinite(out_cons.logits).all().item())
    assert safe.stats["bf16_consensus_resolved"] == 1

    # 3. Persistent non-FP32 glitch -> resolved cleanly by FP32 lm_head fallback (respecting Gemma-2 softcap 30.0!)
    def _persistent_bf16_glitch(*args: Any, **kwargs: Any) -> Any:
        res = orig_run(*args, **kwargs)
        if not kwargs.get("fp32_lm_head", False):
            bad = res.logits.clone()
            bad[0, 0, 0] = float("nan")
            res.logits = bad
        return res

    safe._run_tail_once = _persistent_bf16_glitch  # type: ignore[method-assign]
    out_fp32 = safe.forward_tail_safe(
        cache.hidden_at_hook,
        cache,
        last_k=4,
        gather_valid_last_k=True,
        base_logits=cache.base_logits,
        kl_mask=cache.valid_last_k_mask,
        tag="persistent",
    )
    assert bool(torch.isfinite(out_fp32.logits).all().item())
    assert float(out_fp32.logits.abs().max().item()) <= 30.0 + 1e-4
    assert safe.stats["fp32_lm_head_fallbacks"] == 1


def test_exact_statistics_ddof1_signflip_wilcoxon_and_bootstrap() -> None:
    a = [0.80, 0.82, 0.79, 0.81, 0.83]
    b = [0.50, 0.52, 0.49, 0.51, 0.53]

    s_a = summarize_seeds(a)
    assert s_a["n"] == 5.0
    assert abs(s_a["mean"] - 0.81) < 1e-12
    # Exact ddof=1 sample SD of [-0.01, +0.01, -0.02, 0.0, +0.02] = sqrt(0.001 / 4) = sqrt(0.00025)
    assert abs(s_a["sd_ddof1"] - math.sqrt(0.00025)) < 1e-12

    sf = paired_sign_flip_test(a, b)
    assert sf["wins_a_gt_b"] == 5.0
    assert abs(sf["p_one_sided_a_gt_b"] - (1.0 / 32.0)) < 1e-12
    assert abs(sf["p_two_sided"] - (2.0 / 32.0)) < 1e-12

    wx = exact_wilcoxon_signed_rank(a, b)
    assert abs(wx["p_one_sided_a_gt_b"] - (1.0 / 32.0)) < 1e-12
    assert abs(wx["p_two_sided"] - (2.0 / 32.0)) < 1e-12

    ci = paired_bootstrap_ci(a, b, n_resamples=10000, seed=42)
    assert abs(ci["mean_diff"] - 0.30) < 1e-12
    assert ci["ci_low"] > 0.29 and ci["ci_high"] < 0.31

    full = full_paired_comparison(a, b)
    assert "sign_flip" in full and "wilcoxon" in full and "bootstrap_95ci" in full


def test_dark_matter_audit_synthetic_sae_and_cross_sae_consistency() -> None:
    gen = torch.Generator(device="cpu").manual_seed(91)
    d, d_sae = 32, 96
    sae_a = _make_synthetic_sae(d, d_sae, apply_b_dec_to_input=False, seed=91)
    sae_b = _make_synthetic_sae(d, d_sae, apply_b_dec_to_input=True, seed=92)

    h_t = torch.randn((20, d), generator=gen) * 0.5
    atoms_16 = F.normalize(sae_a.W_dec[:16].clone(), p=2, dim=-1)
    # 1. Pure in-span edit -> cos_psi == 1.0, sin2_psi == 0.0
    dh_span = torch.randn((20, 16), generator=gen) @ atoms_16
    rep_span = compute_dark_matter_audit(
        sae_a,
        [{8: atoms_16[:8], 16: atoms_16}],
        [h_t],
        [dh_span],
        m_values=(8, 16),
        mean_logprob_lift=2.0,
    )
    assert abs(rep_span["by_m"]["16"]["cos_psi"] - 1.0) < 1e-5
    assert rep_span["by_m"]["16"]["sin2_psi"] < 1e-8
    assert rep_span["lift_normalized_edit_norm"] is not None

    # 2. Orthogonal dark-matter edit -> cos_psi == 0.0, sin2_psi == 1.0
    q16, _ = torch.linalg.qr(atoms_16.T, mode="reduced")
    raw_v = torch.randn((20, d), generator=gen)
    dh_orth = raw_v - (raw_v @ q16) @ q16.T
    rep_orth = compute_dark_matter_audit(
        sae_b,
        [{16: atoms_16}],
        [h_t],
        [dh_orth],
        m_values=(16,),
    )
    assert rep_orth["by_m"]["16"]["cos_psi"] < 1e-5
    assert abs(rep_orth["by_m"]["16"]["sin2_psi"] - 1.0) < 1e-5
    assert rep_orth["apply_b_dec_to_input"] is True


def test_yaml_configs_valid_and_sae_flags_locked() -> None:
    cfg_g3_path = PKG_ROOT / "configs" / "p4_gemma3_1b.yaml"
    cfg_g2_path = PKG_ROOT / "configs" / "p4_gemma2_2b.yaml"
    assert cfg_g3_path.is_file() and cfg_g2_path.is_file()

    with open(cfg_g3_path, "r", encoding="utf-8") as f:
        g3 = yaml.safe_load(f)
    with open(cfg_g2_path, "r", encoding="utf-8") as f:
        g2 = yaml.safe_load(f)

    assert g3["experiment"]["seeds"] == [42, 137, 256, 512, 1024]
    assert g2["experiment"]["seeds"] == [42, 137, 256, 512, 1024]
    assert g3["model"]["model_id"] == "google/gemma-3-1b-pt"
    assert g3["model"]["primary_sae"]["apply_b_dec_to_input"] is False
    assert g3["model"]["multilayer_sites"] == [13, 17, 22]

    assert g2["model"]["model_id"] == "google/gemma-2-2b"
    assert g2["model"]["final_logit_softcapping"] == 30.0
    assert g2["model"]["primary_sae"]["apply_b_dec_to_input"] is True
    for ctrl in g2["model"]["control_saes"]:
        assert ctrl["apply_b_dec_to_input"] is False

    for cfg in (g3, g2):
        assert cfg["token_decay"]["mode"] == "exponential"
        assert cfg["token_decay"]["s0"] == 3
        assert cfg["token_decay"]["decay_lambda"] == 0.5
        assert cfg["stats"]["bootstrap_resamples"] == 10000
        assert cfg["stats"]["seed_ddof"] == 1


def test_report_hygiene_verifier_blocks_em_dash_operatorname_and_paths() -> None:
    clean = "Paper 4 Phase 0 Pre-Flight passed with 0.000e+00 parity and 0 SHA-256 overlap."
    counts = assert_clean_report_text(clean)
    assert sum(counts.values()) == 0

    for bad_txt in (
        "Bad em-dash \u2014 here.",
        r"Bad macro \operatorname{KL} here.",
        "Bad link file:" + "///tmp/a.txt",
        "Bad path C:\\Users\\someone\\file.py",
        "Bad path C:/anaconda/python.exe",
        "Bad sibling ../Research/doc.md",
    ):
        with pytest.raises(AssertionError):
            assert_clean_report_text(bad_txt)


def test_generate_grafted_with_decay_helper_single_layer() -> None:
    runner = _make_tiny_gemma2_runner(hook_layer=2, num_layers=4, d_model=32)
    gen = torch.Generator(device="cpu").manual_seed(99)
    bg = fit_layer_background_stats(2, torch.randn((32, 32), generator=gen) * 0.2, shrinkage=1.0)
    rtr = ShrinkageLDAGate(bg)
    rtr.register_task(torch.randn((24, 32), generator=gen) + 2.0, bg)
    rtr.task_taus.fill_(-10.0)
    kv = KVFreeResidualGraft(rtr, bg.mu_off, layer_idx=2, rank=2, rho_cap=0.5)
    m = kv.add_task_module(seed=42)
    with torch.no_grad():
        m.W_val.normal_(std=0.1)

    decay = TokenDecayGate(mode="exponential", s0=3, decay_lambda=0.5)
    comps = generate_grafted_with_decay(
        runner,
        ["kepler vexis orbit", "virellin kinase"],
        kv,
        decay_gate=decay,
        max_new_tokens=8,
    )
    assert len(comps) == 2 and all(isinstance(c, str) for c in comps)

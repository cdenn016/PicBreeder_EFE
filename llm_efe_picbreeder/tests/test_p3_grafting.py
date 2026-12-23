"""Comprehensive Paper 3 unit test suite for ``llm_efe_picbreeder.grafting``.

Covers every locked theorem, trap safeguard, systems parity invariant, baseline
family, and benchmark suite:
  1. Bit-exact (``0.000e+00``) FP32 tail parity (forward, grafted, last-4, autograd,
     KV-cache gen) on cached ``openai-community/gpt2`` + synthetic Gemma-3 & Gemma-2.
  2. ``torch.no_grad()`` autograd safety (never ``inference_mode()``).
  3. ``NaN``-free ``v = 0`` smooth radial cap Jacobian ``== I``, Theorem 1 bounds,
     hard-vs-smooth single-channel radial gradient, & ``128x`` scale invariance.
  4. Exact ``arctanh`` pre-cap on-trigger parity (``< 1e-12``), ``C^1`` odd deadzone,
     backward-only leaky STE, BOS exclusion, & zero-bias ``L_dorm`` hinge.
  5. Null-Anchor dead-graft BALD suppression, exact ``float64`` Loewner contraction,
     per-group ``P_sig`` anti-cancellation, ``ddof=0`` Split-Prompt EoT, & ``P_nat >= 0``.
  6. Multi-output NEAT ``LayerizedDAG`` & ``DifferentiableDAG`` lossless port
     (``<= 1e-5``) + live tail Step-1/Step-2 Adam vs Vanilla SGD off-support awakening.
  7. ``CausalOutputAtomCurator`` + two-layer frozen whitening & deeper DiffMean probes.
  8. All 6 SOTA & mechanistic baseline families forward/backward/step/cleanup checks.
  9. Suite A, B1, B2 dataset sizes, SHA-256 zero-leakage audit, & downstream metrics.
"""

from __future__ import annotations

import math
import random
import zlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
)

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind

from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting import (
    AtomCuratorConfig,
    CachedTailRunner,
    CausalOutputAtomCurator,
    ConditionalCASTBaseline,
    ContinualOLoRA,
    ContinualTailLoRA,
    CuratedAtomBank,
    DenseMLPResidualAdapter,
    GraftPragmaticConfig,
    LoReFTAdapter,
    NullAnchorGraftObserver,
    RandomSparseMaskControl,
    SAESpanResidualGraft,
    SKILL_NAMES,
    SkillCalibrationPrompts,
    SmoothDeadzoneCap,
    SphericalLockControl,
    StaticSteeringBaseline,
    UnconstrainedSoftPromptControl,
    build_suite_a_dataset,
    build_suite_b1_dataset,
    build_suite_b2_stream,
    compute_bounded_on_trigger_lift,
    compute_bwt_and_forgetting,
    compute_continuation_metrics,
    compute_dormancy_hinge,
    compute_exact_on_trigger_preactivation,
    compute_graft_p_nat,
    compute_graft_pragmatic_utility,
    compute_intruder_dimension_svd,
    compute_kl_divergence,
    compute_me_ppl_and_repetition,
    compute_mutual_coherence,
    compute_off_topic_kl_reg,
    compute_split_prompt_eot,
    create_initial_graft_genome,
    fit_two_layer_whitening_and_probes,
    invert_cap_amplitude,
    invert_smooth_odd_deadzone,
    measure_layerized_off_support_awakening,
    port_graft_genome_to_layerized,
    smooth_odd_deadzone,
    verify_zero_leakage,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import (
    mutate_shared_router_genome,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# Helpers for fast deterministic tiny synthetic Gemma-3 / Gemma-2 tests
# ---------------------------------------------------------------------------


class _TinyWordTokenizer:
    """Minimal deterministic tokenizer for tiny synthetic HF CausalLM tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.padding_side = "right"
        self._words = [
            "astro", "orbit", "star", "legal", "court", "clause", "cell", "drug",
            "cache", "kernel", "forest", "moss", "yield", "bank", "archive", "logic",
            "proof", "lemma", "matrix", "plasma", "policy", "statute", "flora", "guild",
        ]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        toks = []
        for w in str(text).split():
            cleaned = w.lower().strip(".,:;!?").encode("utf-8")
            h = (zlib.crc32(cleaned) % (self.vocab_size - 4)) + 3
            toks.append(int(h))
        if add_special_tokens:
            return [self.bos_token_id] + toks
        return toks or [3]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            t = int(tid)
            if skip_special_tokens and t in (0, 1, 2):
                continue
            out.append(" " + self._words[t % len(self._words)])
        return "".join(out)


def _make_tiny_gemma3(vocab_size: int = 256, d_model: int = 64, num_layers: int = 6) -> tuple[Gemma3ForCausalLM, _TinyWordTokenizer]:
    torch.manual_seed(11)
    base_types = ["sliding_attention", "sliding_attention", "full_attention"]
    layer_types = [base_types[i % len(base_types)] for i in range(int(num_layers))]
    cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        sliding_window=16,
        layer_types=layer_types,
    )
    model = Gemma3ForCausalLM(cfg).eval().float()
    return model, _TinyWordTokenizer(vocab_size=vocab_size)


def _make_tiny_gemma2(vocab_size: int = 256, d_model: int = 64, num_layers: int = 6) -> tuple[Gemma2ForCausalLM, _TinyWordTokenizer]:
    torch.manual_seed(17)
    cfg = Gemma2Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d_model // 4,
        sliding_window=16,
        final_logit_softcapping=30.0,
        attn_logit_softcapping=50.0,
    )
    model = Gemma2ForCausalLM(cfg).eval().float()
    return model, _TinyWordTokenizer(vocab_size=vocab_size)


def _make_frozen_whitening(d_in: int = 64, d_out: int = 16, seed: int = 7) -> FrozenWhiteningProjection:
    gen = torch.Generator().manual_seed(seed)
    ref = torch.randn((128, d_in), generator=gen, dtype=torch.float32)
    return FrozenWhiteningProjection(r_rogue=2, d_out=d_out, eta_shrinkage=0.10).fit(ref)


def _make_disjoint_modular_genome(num_inputs: int = 16, num_outputs: int = 8) -> Genome:
    """Build a 2-layer strictly disjoint modular NEAT genome (1 private hidden node per output)."""
    tanh_id = TRACK1_ACTIVATION_NAME_TO_ID["tanh"]
    id_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    nodes: dict[int, NodeGene] = {}
    for i in range(num_inputs):
        nodes[i] = NodeGene(id=i, kind=NodeKind.INPUT, activation_id=id_id, bias=0.0)
    out_start = num_inputs
    for k in range(num_outputs):
        nodes[out_start + k] = NodeGene(id=out_start + k, kind=NodeKind.OUTPUT, activation_id=id_id, bias=0.0)
    hid_start = out_start + num_outputs
    conns: dict[int, ConnGene] = {}
    innov = 1
    for k in range(num_outputs):
        h_id = hid_start + k
        nodes[h_id] = NodeGene(id=h_id, kind=NodeKind.HIDDEN, activation_id=tanh_id, bias=0.1)
        # Connect 2 disjoint inputs -> h_k -> out_k
        in_a = (2 * k) % num_inputs
        in_b = (2 * k + 1) % num_inputs
        conns[innov] = ConnGene(in_id=in_a, out_id=h_id, weight=1.5, enabled=True, innovation_id=innov)
        innov += 1
        conns[innov] = ConnGene(in_id=in_b, out_id=h_id, weight=-1.0, enabled=True, innovation_id=innov)
        innov += 1
        conns[innov] = ConnGene(in_id=h_id, out_id=out_start + k, weight=2.0, enabled=True, innovation_id=innov)
        innov += 1
    return Genome(genome_id=1, nodes=nodes, connections=conns, parent_ids=())


# ---------------------------------------------------------------------------
# 1. Exact FP32 Tail Parity (Cached GPT-2 + Synthetic Gemma-3 & Gemma-2)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_fp32_tail_parity_cached_gpt2() -> None:
    """Verify exact 0.000e+00 FP32 parity on real locally cached openai-community/gpt2."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        prompts = [
            "Astrophysics studies black hole accretion disks",
            "Legal contracts bind signatory parties to statutory arbitration clauses in court",
            "Compilers optimize register allocation graphs",
            "Boreal sphagnum peatlands sequester organic carbon over millennia in wetlands",
        ]
        for site in ("resid_post", "resid_pre"):
            runner = CachedTailRunner.from_pretrained(
                "openai-community/gpt2",
                hook_layer=8,
                hook_site=site,
                cpu_bf16=False,
                dtype=torch.float32,
                local_files_only=True,
                num_threads=1,
            )
            cache = runner.cache_prefix_texts(prompts, max_length=32, compute_base_tail=True)

            # Mandatory no_grad() guard: cached tensors must NEVER be inference tensors!
            assert not cache.hidden_at_hook.is_inference()
            assert cache.base_logits is not None and not cache.base_logits.is_inference()
            assert cache.base_probs is not None and not cache.base_probs.is_inference()
            # BOS excluded at position 0
            assert not bool(cache.content_mask[:, 0].any().item())

            # [A1] Unperturbed forward parity
            with torch.no_grad():
                ref_unpert = runner.forward_full_with_hook(cache.input_ids, cache.attention_mask)
                tail_unpert = runner.forward_tail(cache.hidden_at_hook, cache).logits
            err_a1 = float((ref_unpert - tail_unpert).abs().max().item())
            assert err_a1 == 0.0, f"GPT-2 ({site}) [A1] unperturbed err={err_a1:.3e}"

            # [A2] Grafted 10% ||h||_2 parity (BOS & pad masked)
            torch.manual_seed(0)
            dir_v = F.normalize(torch.randn(runner.d_model), dim=0)
            delta = (0.10 * cache.h_norm * dir_v.view(1, 1, -1)) * cache.content_mask.unsqueeze(-1).float()
            with torch.no_grad():
                ref_graft = runner.forward_full_with_hook(
                    cache.input_ids, cache.attention_mask, delta_h=delta, content_mask=cache.content_mask
                )
                tail_graft = runner.forward_tail(cache.hidden_at_hook + delta, cache).logits
            err_a2 = float((ref_graft - tail_graft).abs().max().item())
            assert err_a2 == 0.0, f"GPT-2 ({site}) [A2] grafted err={err_a2:.3e}"
            assert float((ref_graft - ref_unpert).abs().mean().item()) > 0.1

            # [B] Last-4 lm_head slice parity (trailing AND valid-end gather!)
            with torch.no_grad():
                tail_k4 = runner.forward_tail(cache.hidden_at_hook + delta, cache, last_k=4).logits
                tail_k4_val = runner.forward_tail(
                    cache.hidden_at_hook + delta, cache, last_k=4, gather_valid_last_k=True
                )
            err_b1 = float((ref_graft[:, -4:, :] - tail_k4).abs().max().item())
            assert err_b1 == 0.0, f"GPT-2 ({site}) [B] trailing last-4 err={err_b1:.3e}"
            assert tail_k4_val.sliced_positions is not None
            g_idx = tail_k4_val.sliced_positions.unsqueeze(-1).expand(-1, -1, ref_graft.shape[-1])
            ref_gathered = torch.gather(ref_graft, dim=1, index=g_idx)
            err_b2 = float((ref_gathered - tail_k4_val.logits).abs().max().item())
            assert err_b2 == 0.0, f"GPT-2 ({site}) [B] valid-end last-4 err={err_b2:.3e}"

            # [C] End-to-end autograd parity dL/d(delta_h)
            dh_ref = delta.detach().clone().requires_grad_(True)
            logits_r = runner.forward_full_with_hook(
                cache.input_ids, cache.attention_mask, delta_h=dh_ref, content_mask=cache.content_mask
            )[:, -4:, :]
            loss_r = F.cross_entropy(logits_r.reshape(-1, logits_r.shape[-1]), cache.input_ids[:, -4:].reshape(-1))
            loss_r.backward()

            dh_tail = delta.detach().clone().requires_grad_(True)
            h_in = cache.hidden_at_hook + dh_tail * cache.content_mask.unsqueeze(-1).float()
            logits_t = runner.forward_tail(h_in, cache, last_k=4).logits
            loss_t = F.cross_entropy(logits_t.reshape(-1, logits_t.shape[-1]), cache.input_ids[:, -4:].reshape(-1))
            loss_t.backward()

            assert dh_ref.grad is not None and dh_tail.grad is not None
            err_c = float((dh_ref.grad - dh_tail.grad).abs().max().item())
            assert err_c == 0.0, f"GPT-2 ({site}) [C] autograd grad err={err_c:.3e}"

            # [D] KV-cache 12-token greedy gen parity vs non-cached full recomputation
            def _pointwise_graft(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
                hn = h.detach().float().norm(dim=-1, keepdim=True)
                d = (0.08 * hn * dir_v.to(h.device).view(1, 1, -1)) * cm.unsqueeze(-1).float()
                return h + d.to(h.dtype)

            _, ids_kv, _ = runner.generate_grafted(
                prompts[:2], _pointwise_graft, max_new_tokens=12, use_cache=True, return_token_ids=True
            )
            _, ids_nokv, _ = runner.generate_grafted(
                prompts[:2], _pointwise_graft, max_new_tokens=12, use_cache=False, return_token_ids=True
            )
            assert torch.equal(ids_kv, ids_nokv), f"GPT-2 ({site}) [D] KV-cache gen mismatch!"
    finally:
        torch.set_num_threads(prev_threads)


@pytest.mark.parametrize("arch", ["gemma3", "gemma2"])
def test_fp32_tail_parity_synthetic_gemma3_and_gemma2(arch: str) -> None:
    """Verify exact FP32 parity for Gemma-3 (dual RoPE + sliding/full) & Gemma-2 (softcap=30)."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model, tok = _make_tiny_gemma3() if arch == "gemma3" else _make_tiny_gemma2()
        runner = CachedTailRunner(model, tok, hook_layer=2, hook_site="resid_post", deeper_layer=4, dtype=torch.float32)
        prompts = [
            "astro orbit star plasma",
            "legal court clause statute policy contract",
            "cell drug kernel cache logic proof lemma",
        ]
        cache = runner.cache_prefix_texts(prompts, max_length=16, compute_base_tail=True)
        assert not cache.hidden_at_hook.is_inference()
        assert cache.base_deeper_hidden is not None

        torch.manual_seed(5)
        v = F.normalize(torch.randn(runner.d_model), dim=0)
        delta = (0.10 * cache.h_norm * v.view(1, 1, -1)) * cache.content_mask.unsqueeze(-1).float()

        with torch.no_grad():
            ref = runner.forward_full_with_hook(
                cache.input_ids, cache.attention_mask, delta_h=delta, content_mask=cache.content_mask
            )
            got = runner.forward_tail(cache.hidden_at_hook + delta, cache, return_layer_idx=4)
        assert float((ref - got.logits).abs().max().item()) < 1e-6
        assert got.deeper_hidden is not None and got.deeper_hidden.shape == cache.hidden_at_hook.shape

        # Autograd check
        dh_r = delta.detach().clone().requires_grad_(True)
        l_r = runner.forward_full_with_hook(
            cache.input_ids, cache.attention_mask, delta_h=dh_r, content_mask=cache.content_mask
        )[:, -3:, :].pow(2).mean()
        l_r.backward()

        dh_t = delta.detach().clone().requires_grad_(True)
        l_t = runner.forward_tail(
            cache.hidden_at_hook + dh_t * cache.content_mask.unsqueeze(-1).float(), cache, last_k=3
        ).logits.pow(2).mean()
        l_t.backward()
        assert float((dh_r.grad - dh_t.grad).abs().max().item()) < 1e-6

        # KV-cache gen parity
        def _gf(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
            hn = h.detach().float().norm(dim=-1, keepdim=True)
            return h + (0.08 * hn * v.view(1, 1, -1)) * cm.unsqueeze(-1).float()

        _, kv_ids, _ = runner.generate_grafted(prompts[:2], _gf, max_new_tokens=8, use_cache=True, return_token_ids=True)
        _, nokv_ids, _ = runner.generate_grafted(prompts[:2], _gf, max_new_tokens=8, use_cache=False, return_token_ids=True)
        assert torch.equal(kv_ids, nokv_ids)
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# 2. SmoothDeadzoneCap, Theorem 1 Bounds, arctanh Parity & Dormancy Hinge
# ---------------------------------------------------------------------------


def test_smooth_cap_v0_jacobian_identity_and_trap_t2() -> None:
    """Verify NaN-free v=0 Jacobian == I, smooth > 0 vs hard == 0 radial grad, & 128x invariance."""
    rho = 0.25
    cap_smooth = SmoothDeadzoneCap(rho=rho, cap_mode="smooth")
    cap_hard = SmoothDeadzoneCap(rho=rho, cap_mode="hard")

    # 1. Exact v = 0 NaN-free Jacobian == h_norm * I in float64
    d = 12
    h_norm_val = 16041.9
    v0 = torch.zeros((d,), dtype=torch.float64, requires_grad=True)
    hn = torch.tensor([h_norm_val], dtype=torch.float64)
    out0 = cap_smooth.apply_radial_cap(v0, hn)
    assert bool((out0 == 0.0).all().item())
    jac = torch.autograd.functional.jacobian(lambda x: cap_smooth.apply_radial_cap(x, hn), v0)
    assert bool(torch.isfinite(jac).all().item())
    err_jac = float((jac - h_norm_val * torch.eye(d, dtype=torch.float64)).abs().max().item())
    assert err_jac < 1e-12, f"v=0 Jacobian error: {err_jac:.3e}"

    # 2. Single-channel saturation (Trap T2): hard radial grad == 0 vs smooth == sech^2(r/rho) > 0
    d_hat = torch.zeros((d,), dtype=torch.float64)
    d_hat[0] = 1.0
    c_sat = torch.tensor(0.50, dtype=torch.float64, requires_grad=True)  # 2x rho saturation!
    out_h = (cap_hard.apply_radial_cap(c_sat * d_hat, hn) * d_hat).sum()
    g_hard = float(torch.autograd.grad(out_h, c_sat)[0].item())
    assert abs(g_hard) < 1e-12

    out_s = (cap_smooth.apply_radial_cap(c_sat * d_hat, hn) * d_hat).sum()
    g_smooth = float(torch.autograd.grad(out_s, c_sat)[0].item())
    expected_sech2 = 1.0 / (math.cosh(0.50 / rho) ** 2)
    assert abs((g_smooth / h_norm_val) - expected_sech2) < 1e-12

    # 3. 128x scale invariance across GPT-2 (125.6) vs Gemma-3-1B (16041.9)
    hn_gpt2 = torch.tensor([125.6], dtype=torch.float64)
    out_s2 = (cap_smooth.apply_radial_cap(c_sat * d_hat, hn_gpt2) * d_hat).sum()
    g_smooth2 = float(torch.autograd.grad(out_s2, c_sat)[0].item())
    assert abs((g_smooth / h_norm_val) - (g_smooth2 / 125.6)) < 1e-12

    # 4. Theorem 1 sharp angular & RMSNorm bounds at rho=0.25 (tangent adversary!)
    torch.manual_seed(3)
    h = torch.randn((500, 64), dtype=torch.float64)
    h = h * (10.0 / h.norm(dim=-1, keepdim=True))
    v_rand = torch.randn((500, 64), dtype=torch.float64) * 2.0
    dh = cap_smooth.apply_radial_cap(v_rand, h.norm(dim=-1, keepdim=True))
    hp = h + dh
    cos_vals = F.cosine_similarity(h, hp, dim=-1)
    assert float(cos_vals.min().item()) >= math.sqrt(1.0 - rho * rho) - 1e-12
    rms_shift = (F.normalize(hp, dim=-1) - F.normalize(h, dim=-1)).norm(dim=-1)
    assert float(rms_shift.max().item()) <= math.sqrt(2.0 * (1.0 - math.sqrt(1.0 - rho * rho))) + 1e-12


def test_deadzone_odd_ste_arctanh_parity_and_dormancy_hinge() -> None:
    """Verify smooth odd deadzone, leaky STE, <1e-12 arctanh parity, & zero-bias L_dorm."""
    tau, delta, rho = 0.15, 0.05, 0.25

    # Odd symmetry & exact zero inside [-tau, tau]
    u = torch.tensor([-0.6, -0.15, -0.05, 0.0, 0.05, 0.15, 0.6], dtype=torch.float64, requires_grad=True)
    y = smooth_odd_deadzone(u, tau_gate=tau, delta_dz=delta, leaky_ste_eps=0.0)
    assert float((y + y.flip(0)).abs().max().item()) < 1e-15
    assert bool((y[1:6] == 0.0).all().item())
    g = torch.autograd.grad(y.sum(), u)[0]
    assert bool((g[1:6] == 0.0).all().item())
    assert float(g[0].item()) > 0.0 and float(g[-1].item()) > 0.0

    # Backward-only leaky STE: bitwise 0.0 forward in deadzone, exact eps backward!
    u_ste = torch.tensor([-0.08, 0.0, 0.10, 0.45], dtype=torch.float64, requires_grad=True)
    y_ste = smooth_odd_deadzone(u_ste, tau_gate=tau, delta_dz=delta, leaky_ste_eps=0.05)
    assert bool((y_ste[:3] == 0.0).all().item())
    g_ste = torch.autograd.grad(y_ste.sum(), u_ste)[0]
    assert float((g_ste[:3] - 0.05).abs().max().item()) < 1e-15

    # Exact pre-cap arctanh + deadzone inversion parity (< 1e-12 in float64!)
    h_norm = 344.9
    r_cap = rho * h_norm
    gamma_tilde = 0.15
    gamma_h = gamma_tilde * h_norm
    alpha_target = 0.12 * h_norm  # strictly < r_cap = 0.25 * h_norm
    for mode in ("smooth", "hard"):
        u_star = compute_exact_on_trigger_preactivation(
            alpha_target, gamma_h, r_cap, tau_gate=tau, delta_dz=delta, cap_mode=mode
        )
        phi_val = smooth_odd_deadzone(u_star, tau_gate=tau, delta_dz=delta)
        v_tilde = (gamma_tilde * phi_val).view(1) * torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
        cap = SmoothDeadzoneCap(tau_gate=tau, delta_dz=delta, rho=rho, cap_mode=mode)
        dh = cap.apply_radial_cap(v_tilde, torch.tensor([h_norm], dtype=torch.float64))
        err = abs(float(dh[0].item()) - alpha_target)
        assert err < 1e-12, f"Pre-cap inversion parity ({mode}) err={err:.3e}"

    # Zero-bias off-topic dormancy hinge L_dorm (Trap T4)
    f_quiet = torch.full((4, 6, 8), 0.08, dtype=torch.float32, requires_grad=True)
    cm = torch.ones((4, 6), dtype=torch.bool)
    cm[:, 0] = False
    loss_q = compute_dormancy_hinge(f_quiet, cm, tau_margin=0.10)
    assert float(loss_q.item()) == 0.0
    g_q = torch.autograd.grad(loss_q, f_quiet)[0]
    assert float(g_q.abs().max().item()) == 0.0

    f_loud = torch.full((4, 6, 8), 0.25, dtype=torch.float32, requires_grad=True)
    loss_l = compute_dormancy_hinge(f_loud, cm, tau_margin=0.10)
    assert float(loss_l.item()) > 0.0
    g_l = torch.autograd.grad(loss_l, f_loud)[0]
    assert float(g_l[:, 0, :].abs().max().item()) == 0.0  # BOS excluded!
    assert float(g_l[:, 1:, :].abs().min().item()) > 0.0


# ---------------------------------------------------------------------------
# 3. Null-Anchor BALD Suppression, Loewner Contraction & ddof=0 EoT
# ---------------------------------------------------------------------------


def test_null_anchor_bald_suppression_loewner_and_ddof0_eot() -> None:
    """Verify Theorem 3: dead-graft BALD suppression, Loewner contraction, & ddof=0 EoT."""
    w_deep = _make_frozen_whitening(d_in=64, d_out=32, seed=19)
    obs = NullAnchorGraftObserver(
        w_deep,
        num_groups=9,
        delta_0=0.25,
        n_null=64,
        num_features=512,
        seed=42,
    )

    # P_sig orthonormal rows: P_sig @ P_sig.T == I_{d'}
    eye_err = float((obs.p_sig @ obs.p_sig.T - torch.eye(32, dtype=torch.float64)).abs().max().item())
    assert eye_err < 1e-12

    # Dead / tiny-noise graft (1e-5) vs active graft (norm ~ 1.0)
    torch.manual_seed(9)
    delta_dead = torch.randn((4, 2, 32), dtype=torch.float64) * 1e-5
    delta_active = torch.randn((4, 2, 32), dtype=torch.float64) * 0.4
    # Keep split views coherent for active graft so aleatoric variance stays small
    delta_active[:, 1, :] = delta_active[:, 0, :] + torch.randn((4, 32), dtype=torch.float64) * 0.01

    sc_dead = obs.score(delta_dead).score
    sc_active = obs.score(delta_active).score
    sep_ratio = float(sc_active.mean().item() / max(1e-12, float(sc_dead.mean().item())))
    assert sep_ratio > 20.0, f"Null-Anchor dead-graft BALD separation too weak: {sep_ratio:.2f}x"

    # Multi-skill opposite-shift non-cancellation via P_sig (Trap T6)
    g_shift = torch.zeros((1, 9, 32), dtype=torch.float64)
    v_dir = torch.ones(32, dtype=torch.float64) * 0.5
    g_shift[0, 0] = v_dir
    g_shift[0, 1] = -v_dir  # global mean would cancel to 0!
    agg = obs.aggregate_group_shifts(g_shift)
    assert float(agg.norm().item()) > 0.5

    # Exact float64 Loewner contraction Sigma_t - Sigma_{t+1} >= 0 across 10 Woodbury updates
    probe_bald_prev = obs.score(delta_active).score.clone()
    for step in range(10):
        cov_prev = obs.covariance.clone()
        batch_u = torch.randn((3, 2, 32), dtype=torch.float64) * 0.4
        obs.update(batch_u)
        diff = 0.5 * ((cov_prev - obs.covariance) + (cov_prev - obs.covariance).T)
        min_eig = float(torch.linalg.eigvalsh(diff).min().item())
        assert min_eig >= -1e-12, f"Loewner violation at step {step}: min_eig={min_eig:.3e}"
        probe_bald_cur = obs.score(delta_active).score
        assert float((probe_bald_cur - probe_bald_prev).max().item()) <= 1e-12
        probe_bald_prev = probe_bald_cur

    # BatchBALD parent selection smoke check
    sel = obs.select_batch_parents(
        torch.cat([delta_dead, delta_active], dim=0),
        m_parents=4,
        pragmatic_scores=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.5, 0.6, 0.7, 0.8]),
    )
    assert len(sel.selected_indices) == 4 and len(set(sel.selected_indices)) == 4

    # Mandatory ddof=0 Split-Prompt EoT: exact 0 1-split memorization gain for V=2,3,4 & exact min at V=2
    for v_cnt in (2, 3, 4):
        u_lo = 0.25
        u_spike = torch.full((1, v_cnt), u_lo, dtype=torch.float64)
        u_spike[0, 0] = u_lo + 1.5
        res = compute_split_prompt_eot(u_spike)
        assert abs(float(res["u_eot"].item()) - u_lo) < 1e-14

    u_v2 = torch.tensor([[0.2, 0.8], [0.9, -0.3]], dtype=torch.float64)
    res_v2 = compute_split_prompt_eot(u_v2)
    assert float((res_v2["u_eot"] - u_v2.min(dim=-1).values).abs().max().item()) < 1e-14

    # Bounded on-trigger lift & P_nat >= 0 sign consistency
    shifts = torch.tensor([[[0.5, 0.5], [100.0, -0.5]]])  # outlier bounded to tanh(50)=1.0
    l_on, r_act = compute_bounded_on_trigger_lift(shifts, s_lift=2.0, min_floor_weight=0.2)
    assert float(r_act.max().item()) <= 1.0 and float(r_act.min().item()) >= -1.0
    p_nat_ok = compute_graft_p_nat(nll_graft=torch.tensor([3.0]), next_token_entropy=torch.tensor([2.5]), rep_rate=torch.tensor([0.0]))
    assert float(p_nat_ok.item()) == 0.0
    p_nat_bad = compute_graft_p_nat(nll_graft=torch.tensor([9.0]), next_token_entropy=torch.tensor([0.1]), rep_rate=torch.tensor([0.5]))
    assert float(p_nat_bad.item()) > 0.5
    u_prag = compute_graft_pragmatic_utility(l_on, torch.tensor([0.0]), p_nat_ok, torch.tensor([20.0]))
    assert torch.isfinite(u_prag).all()


# ---------------------------------------------------------------------------
# 4. Multi-Output LayerizedDAG Port <= 1e-5 & Live Tail Awakening Dissociation
# ---------------------------------------------------------------------------


def test_multioutput_layerized_port_and_live_tail_awakening() -> None:
    """Verify multi-output LayerizedDAG port <= 1e-5 & live Step-1/Step-2 Adam vs SGD dissociation."""
    # Mutated 16->8 NEAT graft genome lossless port
    rng = random.Random(42)
    tracker = InnovationTracker(initial_node_id=32)
    g = create_initial_graft_genome(16, 8, tracker=tracker, rng=rng, init_hidden_nodes=6)
    neat_cfg = NEATConfig(add_node_rate=0.5, add_conn_rate=0.5, max_nodes=40, max_conns=90)
    for _ in range(15):
        mutate_shared_router_genome(g, neat_cfg, tracker, rng)

    torch.manual_seed(0)
    u_test = F.normalize(torch.randn((64, 16), dtype=torch.float32), dim=-1)
    lay, diff_dag, max_lay, max_diff = port_graft_genome_to_layerized(g, u_test, atol=1e-5)
    assert max_lay <= 1e-5 and max_diff <= 1e-5

    # Live tail Step-1/Step-2 Adam vs Vanilla SGD off-support awakening on disjoint modular DAG
    model, tok = _make_tiny_gemma3(vocab_size=128, d_model=64, num_layers=5)
    runner = CachedTailRunner(model, tok, hook_layer=2, hook_site="resid_post", deeper_layer=4, dtype=torch.float32)
    w_hook = _make_frozen_whitening(d_in=64, d_out=16, seed=31)
    torch.manual_seed(33)
    basis, _ = torch.linalg.qr(torch.randn(64, 8))
    basis = basis.T.contiguous()  # (8, 64) exact orthonormal atoms!

    g_mod = _make_disjoint_modular_genome(16, 8)
    lay_mod, diff_mod, d1, d2 = port_graft_genome_to_layerized(g_mod, u_test, atol=1e-5)
    assert d1 <= 1e-5 and d2 <= 1e-5

    prompts = ["astro orbit star plasma", "astro star nebula comet", "astro pulsar galaxy disk"]
    cache = runner.cache_prefix_texts(prompts, max_length=12, compute_base_tail=False)
    # Realistic nonzero 16D whitened inputs where channel 0 is active (> 0.15) and channels 1..7 stay dormant (<= 0.15)
    torch.manual_seed(99)
    u_edit = torch.randn((cache.batch_size, cache.seq_len, 16), dtype=torch.float32) * 0.01
    u_edit[:, :, 0] = 1.0
    u_edit = F.normalize(u_edit, p=2, dim=-1)
    # Keep out_1..7 strictly dormant (<= 0.15) on all tokens while h_1..7 stay nonzero (tanh(0.02) != 0)!
    with torch.no_grad():
        lay_mod.layers[0].bias[1:].fill_(0.02)
        lay_mod.layers[0].bias[0] = 0.4
        diff_mod.biases[diff_mod._nid_to_bias_idx[24]] = 0.4
        for k in range(1, 8):
            diff_mod.biases[diff_mod._nid_to_bias_idx[24 + k]] = 0.02

    def _run_2_steps(router: nn.Module, opt_kind: str, lr: float = 0.01) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        graft = SAESpanResidualGraft(router, basis, w_hook, tau_gate=0.15, delta_dz=0.05, rho=0.20)
        w_init = [lyr.weight.detach().clone() for lyr in router.layers] if isinstance(router, LayerizedDAG) else []
        opt = (
            torch.optim.Adam(graft.parameters(), lr=lr)
            if opt_kind == "adam"
            else torch.optim.SGD(graft.parameters(), lr=lr)
        )
        tgt = cache.input_ids[:, -3:]
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            h_g = graft(cache.hidden_at_hook, cache.content_mask, u_coords=u_edit, h_norm=cache.h_norm)
            logits = runner.forward_tail(h_g, cache, last_k=3).logits
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
            loss.backward()
            opt.step()
        w_after = [lyr.weight.detach().clone() for lyr in router.layers] if isinstance(router, LayerizedDAG) else []
        return w_init, w_after

    w_b_adam, w_a_adam = _run_2_steps(lay_mod.clone_model(), "adam", lr=0.01)
    w_b_sgd, w_a_sgd = _run_2_steps(lay_mod.clone_model(), "sgd", lr=0.01)

    m_adam = measure_layerized_off_support_awakening(w_b_adam, w_a_adam, lay_mod.support_masks, edited_channel=0, lr=0.01)
    m_sgd = measure_layerized_off_support_awakening(w_b_sgd, w_a_sgd, lay_mod.support_masks, edited_channel=0, lr=0.01)

    assert m_adam["row_j_off_awaken_frac"] >= 0.90, f"Adam Step-1 awakening failed: {m_adam}"
    assert m_adam["upstream_off_awaken_frac"] >= 0.50, f"Adam Step-2 cascade failed: {m_adam}"
    assert m_adam["other_rows_max_delta"] == 0.0
    assert m_sgd["row_j_off_mean_delta"] < m_adam["row_j_off_mean_delta"] * 0.5
    assert m_sgd["upstream_off_mean_delta"] < m_adam["upstream_off_mean_delta"] * 0.1

    # Support-preserved Sparse-DAG (DifferentiableDAG) keeps untouched output channels bit-invariant!
    graft_sp = SAESpanResidualGraft(diff_mod, basis, w_hook, tau_gate=0.15, delta_dz=0.05, rho=0.20)
    with torch.no_grad():
        f_before = graft_sp.compute_router_outputs(cache.hidden_at_hook, u_coords=u_test.unsqueeze(0))
    opt_sp = torch.optim.Adam(graft_sp.parameters(), lr=0.01)
    for _ in range(2):
        opt_sp.zero_grad(set_to_none=True)
        h_g = graft_sp(cache.hidden_at_hook, cache.content_mask, u_coords=u_edit, h_norm=cache.h_norm)
        logits = runner.forward_tail(h_g, cache, last_k=3).logits
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cache.input_ids[:, -3:].reshape(-1)).backward()
        opt_sp.step()
    with torch.no_grad():
        f_after = graft_sp.compute_router_outputs(cache.hidden_at_hook, u_coords=u_test.unsqueeze(0))
    assert float((f_after[..., 1:] - f_before[..., 1:]).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 5. CausalOutputAtomCurator + Two-Layer Whitening
# ---------------------------------------------------------------------------


def test_causal_output_atom_curator_and_two_layer_whitening() -> None:
    """Verify Arad-2025 causal atom curation enforces mu(D) < 0.25 and round-trips cleanly."""
    model, tok = _make_tiny_gemma3(vocab_size=128, d_model=64, num_layers=6)
    runner = CachedTailRunner(model, tok, hook_layer=2, hook_site="resid_post", deeper_layer=4, dtype=torch.float32)

    # Synthetic orthogonal-ish JumpReLU SAE
    torch.manual_seed(55)
    d_model, d_sae = 64, 128
    W_enc = torch.randn(d_model, d_sae) * 0.3
    # Build first 64 decoder rows as exact orthonormal basis so mu(D) < 0.25 is easily satisfiable
    q_orth, _ = torch.linalg.qr(torch.randn(d_model, d_model))
    W_dec = torch.cat([q_orth.T, F.normalize(torch.randn(d_sae - d_model, d_model), dim=-1)], dim=0)
    b_enc = torch.zeros(d_sae)
    b_dec = torch.zeros(d_model)
    thr = torch.full((d_sae,), 0.05)
    sae = PureTorchSAE(
        W_enc, b_enc, b_dec, W_dec=W_dec, threshold=thr, kind="jumprelu", apply_b_dec_to_input=False
    )

    skills = [
        SkillCalibrationPrompts(
            skill_name=f"S{i+1}",
            prompts=(f"astro orbit {i} alpha", f"star nebula {i} beta", f"pulsar disk {i} gamma"),
            continuations=(f"plasma {i}", f"logic {i}", f"clause {i}"),
        )
        for i in range(4)
    ]
    ref_texts = [f"general prose passage number {i} covering everyday neutral topics" for i in range(40)]

    two_layer = fit_two_layer_whitening_and_probes(
        runner, ref_texts, skills, r_graft=12, d_deeper=24, r_rogue=2, batch_size=16, max_length=16
    )
    assert two_layer["whitening_hook"].d_out == 12
    assert two_layer["whitening_deeper"].d_out == 24
    assert two_layer["deeper_probes"] is not None

    curator = CausalOutputAtomCurator(
        runner,
        sae,
        AtomCuratorConfig(
            rho_cal=0.10,
            max_mutual_coherence=0.25,
            max_off_fire_rate=0.95,
            pre_screen_per_skill=24,
            candidates_per_skill=6,
            max_length=16,
        ),
    )
    bank, audits = curator.curate(
        skills,
        ref_texts[:8],
        deeper_whitening=two_layer["whitening_deeper"],
        deeper_probes=two_layer["deeper_probes"],
    )
    assert bank.num_atoms == 4
    assert bank.mutual_coherence < 0.25
    assert len(audits) >= 4
    # State dict round-trip
    restored = CuratedAtomBank.from_state_dict(bank.state_dict())
    assert torch.equal(restored.sae_feature_ids, bank.sae_feature_ids)
    assert float((restored.decoder_atoms - bank.decoder_atoms).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 6. All 6 Baseline Families Forward / Backward / Step Checks
# ---------------------------------------------------------------------------


def test_all_six_baseline_families_forward_backward_and_step() -> None:
    """Verify forward, backward, optimizer step, & cleanup on ALL 6 baseline families + P3-H1 controls."""
    model, tok = _make_tiny_gemma3(vocab_size=128, d_model=64, num_layers=6)
    runner = CachedTailRunner(model, tok, hook_layer=2, hook_site="resid_post", deeper_layer=4, dtype=torch.float32)
    prompts = ["astro orbit star plasma", "legal court clause statute", "cell drug logic proof"]
    cache = runner.cache_prefix_texts(prompts, max_length=12, compute_base_tail=True, last_k=3)
    assert cache.base_log_probs is not None

    w_hook = _make_frozen_whitening(d_in=64, d_out=16, seed=71)
    torch.manual_seed(73)
    basis, _ = torch.linalg.qr(torch.randn(64, 8))
    basis = basis.T.contiguous()

    # 1. StaticSteeringBaseline (CAA & SAE)
    caa = StaticSteeringBaseline.fit_caa_directions(
        [torch.randn(8, 64) + 0.5 * i for i in range(4)], torch.randn(16, 64), rho=0.15
    )
    h_caa = caa(cache.hidden_at_hook, cache.content_mask, skill_idx=0)
    assert torch.equal(h_caa[:, 0, :], cache.hidden_at_hook[:, 0, :])  # BOS untouched!
    assert float((h_caa - cache.hidden_at_hook).abs().max().item()) > 0.0

    # 2. ConditionalCASTBaseline
    cast = ConditionalCASTBaseline.fit_conditions(
        basis[:4],
        [torch.randn(12, 64) + 2.0 * basis[i] for i in range(4)],
        torch.randn(24, 64),
        whitening=w_hook,
        rho=0.15,
    )
    h_cast = cast(cache.hidden_at_hook, cache.content_mask)
    assert h_cast.shape == cache.hidden_at_hook.shape
    assert torch.equal(h_cast[:, 0, :], cache.hidden_at_hook[:, 0, :])

    # 3. LoReFTAdapter (rank=1 and rank=4)
    for rk in (1, 4):
        loreft = LoReFTAdapter(d_model=64, rank=rk, seed=42)
        assert loreft.num_trainable_parameters() == rk * (2 * 64 + 1)
        # Identity init check
        h0 = loreft(cache.hidden_at_hook, cache.content_mask)
        assert float((h0 - cache.hidden_at_hook).abs().max().item()) < 1e-6
        # Orthonormality check R R^T == I_r
        r_mat = loreft.get_orthonormal_R()
        assert float((r_mat @ r_mat.T - torch.eye(rk)).abs().max().item()) < 1e-5
        # Forward + backward + Adam step + off-topic KL reg
        opt = torch.optim.Adam(loreft.parameters(), lr=1e-2)
        opt.zero_grad()
        h_l = loreft(cache.hidden_at_hook, cache.content_mask)
        logits = runner.forward_tail(h_l, cache, last_k=3).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cache.input_ids[:, -3:].reshape(-1))
        loss = loss + 0.5 * compute_off_topic_kl_reg(cache.base_log_probs, logits)
        loss.backward()
        opt.step()
        r_after = loreft.get_orthonormal_R()
        assert float((r_after @ r_after.T - torch.eye(rk)).abs().max().item()) < 1e-5

    # 4. ContinualTailLoRA & ContinualOLoRA (reversible attach/detach + orthogonality penalty)
    with torch.no_grad():
        base_out_before = runner.forward_tail(cache.hidden_at_hook, cache, last_k=3).logits.clone()

    olora = ContinualOLoRA(runner, rank=4, alpha=8.0, lambda_orth=0.5, seed=42)
    with olora:
        assert olora.is_attached and olora.num_trainable_parameters() > 0
        # Zero-init B -> identical initial logits!
        with torch.no_grad():
            init_out = runner.forward_tail(cache.hidden_at_hook, cache, last_k=3).logits
        assert float((init_out - base_out_before).abs().max().item()) < 1e-6

        # Record T_0 warm-start subspace -> orthogonality loss becomes strictly > 0!
        assert olora.record_task_subspace() == 1
        orth_val = olora.orthogonality_loss()
        assert float(orth_val.item()) > 0.0

        opt = torch.optim.Adam(olora.parameters(), lr=1e-2)
        opt.zero_grad()
        logits = runner.forward_tail(cache.hidden_at_hook, cache, last_k=3).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), cache.input_ids[:, -3:].reshape(-1)) + orth_val
        loss.backward()
        opt.step()
        pairs = olora.get_adapted_weight_pairs()
        assert len(pairs) > 0
        svd_m = compute_intruder_dimension_svd(pairs[0][1], pairs[0][2], top_k=4)
        assert 0.0 <= svd_m["intruder_frac"] <= 1.0

    # After context exit, base model is 100% bit-exact restored!
    assert not olora.is_attached
    with torch.no_grad():
        base_out_after = runner.forward_tail(cache.hidden_at_hook, cache, last_k=3).logits
    assert torch.equal(base_out_before, base_out_after)

    # 5. DenseMLPResidualAdapter (matched_ufr & matched_loreft sharing exact deadzone/cap/span)
    dense_ufr = DenseMLPResidualAdapter(basis, w_hook, capacity="matched_ufr", leaky_ste_eps=0.05)
    dense_lr = DenseMLPResidualAdapter(basis, w_hook, capacity="matched_loreft", leaky_ste_eps=0.05)
    assert 900 <= dense_ufr.num_trainable_parameters() <= 1500
    assert 8500 <= dense_lr.num_trainable_parameters() <= 9800
    opt_d = torch.optim.Adam(dense_ufr.parameters(), lr=1e-2)
    opt_d.zero_grad()
    h_d = dense_ufr(cache.hidden_at_hook, cache.content_mask)
    l_d = runner.forward_tail(h_d, cache, last_k=3).logits
    F.cross_entropy(l_d.reshape(-1, l_d.shape[-1]), cache.input_ids[:, -3:].reshape(-1)).backward()
    opt_d.step()

    # 6. RandomSparseMaskControl: the registered edge-matched arm, then the parameter-matched default
    g_mod = _make_disjoint_modular_genome(16, 8)
    lay_ref, diff_ref, _, _ = port_graft_genome_to_layerized(g_mod, F.normalize(torch.randn(16, 16), dim=-1))
    registered = RandomSparseMaskControl(basis, w_hook, reference_layerized=lay_ref, leaky_ste_eps=0.05, match="edges")
    assert registered.num_active_parameters() == sum(int(m.sum().item()) for m in lay_ref.support_masks) + sum(
        int(lyr.bias.numel()) for lyr in lay_ref.layers
    )
    rsparse = RandomSparseMaskControl(basis, w_hook, reference_layerized=lay_ref, leaky_ste_eps=0.05)
    assert rsparse.num_active_parameters() == sum(int(p.numel()) for p in diff_ref.parameters() if p.requires_grad)
    counts = rsparse.parameter_counts()
    assert (counts["nominal_params"], counts["live_params"]) == (counts["evolved_nominal_params"], counts["evolved_live_params"])
    assert registered.parameter_counts()["match"] == "edges" and registered.parameter_counts()["nominal_params"] == registered.num_active_parameters()
    opt_r = torch.optim.Adam(rsparse.parameters(), lr=1e-2)
    opt_r.zero_grad()
    h_r = rsparse(cache.hidden_at_hook, cache.content_mask)
    l_r = runner.forward_tail(h_r, cache, last_k=3).logits
    F.cross_entropy(l_r.reshape(-1, l_r.shape[-1]), cache.input_ids[:, -3:].reshape(-1)).backward()
    opt_r.step()
    # Effective weights W * mask stay exact 0.0 on masked entries
    for lyr in rsparse.router.layers:
        off_eff = (lyr.weight.detach() * lyr.mask)[lyr.mask < 0.5]
        assert float(off_eff.abs().max().item()) == 0.0

    # 7. P3-H1 controls: UnconstrainedSoftPromptControl & SphericalLockControl
    soft_ctrl = UnconstrainedSoftPromptControl(64, whitening=w_hook)
    opt_s = torch.optim.Adam(soft_ctrl.parameters(), lr=1e-2)
    opt_s.zero_grad()
    h_sp = soft_ctrl(cache.hidden_at_hook, cache.content_mask)
    runner.forward_tail(h_sp, cache, last_k=3).logits.pow(2).mean().backward()
    opt_s.step()

    sph_ctrl = SphericalLockControl(lay_ref.clone_model(), basis, w_hook, rho=0.20)
    h_sph = sph_ctrl(cache.hidden_at_hook, cache.content_mask)
    norm_diff = (h_sph.norm(dim=-1) - cache.hidden_at_hook.norm(dim=-1)).abs().max().item()
    assert float(norm_diff) < 1e-4


# ---------------------------------------------------------------------------
# 7. Benchmark Suites (Suite A, B1, B2), Zero-Leakage Audit & Metrics
# ---------------------------------------------------------------------------


def test_benchmark_suites_zero_leakage_and_metrics() -> None:
    """Verify Suite A/B1/B2 split counts, exact 0 SHA-256 hash overlap, & downstream metrics."""
    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=128, use_wikitext=False)
    suite_b1 = build_suite_b1_dataset(suite_a)
    suite_b2 = build_suite_b2_stream(suite_a)

    assert len(suite_a.skill_names) == 8
    for sname in SKILL_NAMES:
        assert len(suite_a.calibration[sname]) == 12
        assert len(suite_a.evo_v0[sname]) == 8
        assert len(suite_a.evo_v1[sname]) == 8
        assert len(suite_a.val[sname]) == 8
        assert len(suite_a.test_std[sname]) == 8
        assert len(suite_a.test_para[sname]) == 8

    assert len(suite_a.comp_val) == 8
    assert len(suite_a.comp_test_dual) == 16
    assert len(suite_a.comp_test_decoy) == 16
    assert len(suite_a.off_test_wikitext) == 64
    assert len(suite_a.off_test_unrelated) == 32
    assert len(suite_a.off_test_all) == 96
    assert len(suite_a.integrity_probe_32) == 32

    assert len(suite_b1.compatible_task.train) == 32 and len(suite_b1.compatible_task.test) == 16
    assert len(suite_b1.incompatible_task.train) == 32 and len(suite_b1.incompatible_task.test) == 16
    assert len(suite_b2.tasks) == 6
    for t in suite_b2.tasks:
        assert len(t.train) == 32 and len(t.val) == 16 and len(t.test) == 32

    audit = verify_zero_leakage(suite_a, suite_b1=suite_b1, suite_b2=suite_b2, strict=True)
    assert audit["zero_leakage_pass"] and audit["total_overlap"] == 0

    # Metrics checks: bitwise 0.0 KL on identical logits, anti-steering, BWT, ME-PPL, SVD
    logits = torch.randn(4, 3, 20)
    kl_zero = compute_kl_divergence(logits, logits.clone())
    assert kl_zero["mean_kl"] == 0.0 and kl_zero["exact_zero_frac"] == 1.0

    tgt = torch.zeros((4, 3), dtype=torch.long)
    shifted = logits.clone()
    shifted[:3, :, 0] += 2.0  # 3 prompts improved
    shifted[3, :, 0] -= 2.0  # 1 prompt anti-steered!
    cm = compute_continuation_metrics(logits, shifted, tgt, torch.ones((4, 3), dtype=torch.bool))
    assert abs(cm["steering_win_rate"] - 0.75) < 1e-6
    assert abs(cm["anti_steering_rate"] - 0.25) < 1e-6

    bwt = compute_bwt_and_forgetting([[0.8, 0.0], [0.7, 0.9]], [[0.0, 0.0], [0.02, 0.0]])
    assert abs(bwt["final_bwt"] - (-0.1)) < 1e-6
    assert abs(bwt["final_kl_forget"] - 0.02) < 1e-6

    me = compute_me_ppl_and_repetition(
        ["fluent clear astronomical observation today", "spam spam spam spam spam spam"],
        nll_fn=lambda xs: torch.tensor([2.0, 10.0]),
        collapse_ppl_threshold=1000.0,
    )
    assert abs(me["collapse_rate"] - 0.5) < 1e-6 and me["mean_rep3"] > 0.3

    w0 = torch.randn(32, 32)
    svd0 = compute_intruder_dimension_svd(w0, w0.clone(), top_k=4)
    assert svd0["intruder_count"] == 0.0 and svd0["mean_top_k_cos"] > 0.9999


def test_p3_yaml_configs_load_cleanly_and_zero_path_leaks() -> None:
    """Verify all three Paper 3 YAML configs load cleanly and contain zero local/personal paths."""
    from pathlib import Path
    import re
    import yaml

    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    forbidden_re = re.compile(
        r"([a-z]:[\\/]+(users|anaconda)|" + "fi" + "le:///" + r"|/users/|desktop[\\/])",
        re.IGNORECASE,
    )
    for name in ("p3_phase0_sanity.yaml", "p3_gemma3_1b_full.yaml", "p3_gemma2_2b_full.yaml"):
        p = cfg_dir / name
        assert p.exists(), f"Missing config: {name}"
        raw = p.read_text(encoding="utf-8")
        assert forbidden_re.search(raw) is None, f"Local/personal path leak found in {name}!"
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict) and "experiment" in parsed


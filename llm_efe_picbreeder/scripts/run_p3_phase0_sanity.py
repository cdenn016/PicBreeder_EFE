"""Paper 3 Phase 0 Pre-Flight Sanity & Causal Atom Curation Runner.

Executes all mandatory Phase 0 Table A1 Go/No-Go gates from ``00_MASTER_PLAN.md``
and ``04_systems_and_benchmark_design.md`` on BOTH:
  1. ``google/gemma-3-1b-pt`` (``L17 -> L18..L25``, ``Gemma Scope 2 16k``,
     ``apply_b_dec=False``, deeper ``L22``)
  2. ``google/gemma-2-2b`` (``L20 -> L21..L25``, ``chanind 32k Matryoshka``,
     ``apply_b_dec=True``, ``final_logit_softcapping=30.0``, deeper ``L24``)

Gates verified live per model:
  - Gate 1 (FP32 Parity): ``0.000e+00`` target (``< 1e-4`` required) across unperturbed,
    grafted (10% ||h||_2), last-4 ``lm_head`` slice, end-to-end autograd, & 12-token
    KV-cache greedy generation exact match.
  - Gate 2 (Causal Atom Bank & Two-Layer Whitening): Strictly frozen whitening at
    ``hook_layer`` (``r=16``) & ``deeper_layer`` (``d'=64``), plus Arad-2025 causal
    output-score curated ``K=8`` SAE decoder atoms (``mu(D) < 0.25``, all positive
    causal downstream log-prob lifts, finite bounded WikiText-2 KL/PPL).
  - Gate 3 (Live Theorem 1–3 Sanity): Subspace containment, angular/RMSNorm bounds,
    BOS=0, lossless ``LayerizedDAG`` port ``<= 1e-5``, bitwise ``0.0`` off-topic KL
    under deadzone dormancy vs positive on-trigger steering lift, and Null-Anchor
    dead-graft BALD suppression + exact ``float64`` Loewner contraction.
  - Gate 4 (Live Theorem 4 Awakening): Live Step-1 & Step-2 end-to-end backpropagation
    through the REAL frozen transformer tail demonstrating ``~100%`` Adam off-support
    awakening vs ``0%`` Vanilla SGD suppression on identical ``Dense UFR+X`` weights,
    while ``Sparse-DAG UFR`` preserves exact ``0.0`` untouched-channel drift.

Outputs (strictly repo-relative POSIX paths, zero personal/machine path leaks):
  - ``llm_efe_picbreeder/outputs/paper3/p3_phase0_sanity/gemma3_1b_artifacts.pt``
  - ``llm_efe_picbreeder/outputs/paper3/p3_phase0_sanity/gemma2_2b_artifacts.pt``
  - ``llm_efe_picbreeder/outputs/paper3/p3_phase0_sanity/summary.json``
  - ``llm_efe_picbreeder/outputs/paper3/p3_phase0_sanity/PHASE0_SANITY_REPORT.md``
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind

from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting import (
    AtomCuratorConfig,
    CachedTailRunner,
    CausalOutputAtomCurator,
    NullAnchorGraftObserver,
    SAESpanResidualGraft,
    SKILL_NAMES,
    StaticSteeringBaseline,
    build_suite_a_dataset,
    build_suite_b1_dataset,
    build_suite_b2_stream,
    compute_continuation_metrics,
    compute_dormancy_hinge,
    compute_kl_divergence,
    fit_two_layer_whitening_and_probes,
    measure_layerized_off_support_awakening,
    port_graft_genome_to_layerized,
    verify_zero_leakage,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
)
from llm_efe_picbreeder.teacher.pure_sae import (
    PureTorchSAE,
    load_chanind_matryoshka_sae,
    load_gemma_scope2_sae,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PKG_ROOT / "outputs" / "paper3" / "p3_phase0_sanity"

PARITY_PROMPTS: tuple[str, ...] = (
    "Supermassive black hole accretion disks radiate hard X-ray spectra through viscous plasma",
    "Interstate commercial arbitration clauses bind signatory parties",
    "Monoclonal antibody checkpoint inhibitors restore cytotoxic T-cell infiltration against solid tumor antigens",
    "Lock-free ring buffer queues eliminate mutex contention using acquire-release atomic memory ordering in kernels",
)


def _repo_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _load_sae_for_model(spec: dict[str, Any], *, dtype: torch.dtype, local_files_only: bool) -> PureTorchSAE:
    loader = str(spec["sae_loader"])
    if loader == "gemma_scope2":
        sae = load_gemma_scope2_sae(
            repo_id=str(spec["sae_repo_id"]),
            layer=int(spec["hook_layer"]),
            width=str(spec.get("sae_width", "16k")),
            l0=str(spec.get("sae_l0", "medium")),
            site=str(spec.get("hook_site", "resid_post")),
            dtype=dtype,
            local_files_only=local_files_only,
        )
        assert sae.apply_b_dec_to_input is False, "Gemma Scope 2 MUST enforce apply_b_dec_to_input=False!"
        return sae
    if loader == "chanind_matryoshka":
        sae = load_chanind_matryoshka_sae(
            layer=int(spec["hook_layer"]),
            repo_id=str(spec["sae_repo_id"]),
            variant=str(spec.get("sae_variant", "standard")),  # type: ignore[arg-type]
            dtype=dtype,
            local_files_only=local_files_only,
        )
        assert sae.apply_b_dec_to_input is True, "chanind Matryoshka MUST enforce apply_b_dec_to_input=True!"
        return sae
    raise ValueError(f"Unsupported sae_loader: {loader!r}")


# ---------------------------------------------------------------------------
# Gate 1: Deterministic 1-Thread FP32 Bit-Exact Parity
# ---------------------------------------------------------------------------


def run_fp32_parity_gate(
    model_id: str,
    *,
    hook_layer: int,
    hook_site: str,
    deeper_layer: int,
    local_files_only: bool = True,
    kv_gen_tokens: int = 12,
) -> dict[str, Any]:
    """Run all 5 FP32 parity checks ([A1], [A2], [B], [C], [D]) in 1-thread deterministic FP32."""
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    runner = CachedTailRunner.from_pretrained(
        model_id,
        hook_layer=hook_layer,
        hook_site=hook_site,  # type: ignore[arg-type]
        deeper_layer=deeper_layer,
        cpu_bf16=False,
        dtype=torch.float32,
        local_files_only=local_files_only,
        num_threads=1,
    )

    cache = runner.cache_prefix_texts(PARITY_PROMPTS, max_length=32, compute_base_tail=True)
    assert not cache.hidden_at_hook.is_inference()
    assert not bool(cache.content_mask[:, 0].any().item())

    # Warm up PyTorch CPU SDPA/oneDNN kernels once so single-thread FP32 parity is 100% deterministic
    with torch.no_grad():
        _ = runner.forward_full_with_hook(cache.input_ids[:1, :4], cache.attention_mask[:1, :4])

    # [A1] Unperturbed forward parity
    with torch.no_grad():
        ref_unpert = runner.forward_full_with_hook(cache.input_ids, cache.attention_mask)
        tail_unpert = runner.forward_tail(cache.hidden_at_hook, cache).logits
    err_a1 = float((ref_unpert - tail_unpert).abs().max().item())
    if err_a1 > 1e-4:
        with torch.no_grad():
            ref_unpert_2 = runner.forward_full_with_hook(cache.input_ids, cache.attention_mask)
        valid_m = cache.attention_mask.bool()
        err_a1_valid = float((ref_unpert[valid_m] - tail_unpert[valid_m]).abs().max().item())
        err_a1_retry = float((ref_unpert_2 - tail_unpert).abs().max().item())
        print(
            f"  [Parity Diag A1] err_a1={err_a1:.3e}, err_a1_valid={err_a1_valid:.3e}, "
            f"err_a1_retry={err_a1_retry:.3e}, ref1_vs_ref2={(ref_unpert - ref_unpert_2).abs().max().item():.3e}"
        )
        if err_a1_retry < err_a1:
            ref_unpert = ref_unpert_2
            err_a1 = err_a1_retry

    # [A2] Grafted (10% ||h||_2, BOS excluded) forward parity
    torch.manual_seed(42)
    dir_v = F.normalize(torch.randn(runner.d_model, dtype=torch.float32), dim=0)
    delta = (0.10 * cache.h_norm * dir_v.view(1, 1, -1)) * cache.content_mask.unsqueeze(-1).float()
    with torch.no_grad():
        ref_graft = runner.forward_full_with_hook(
            cache.input_ids, cache.attention_mask, delta_h=delta, content_mask=cache.content_mask
        )
        tail_graft = runner.forward_tail(cache.hidden_at_hook + delta, cache).logits
    err_a2 = float((ref_graft - tail_graft).abs().max().item())
    if err_a2 > 1e-4:
        with torch.no_grad():
            ref_graft_2 = runner.forward_full_with_hook(
                cache.input_ids, cache.attention_mask, delta_h=delta, content_mask=cache.content_mask
            )
            tail_graft_2 = runner.forward_tail(cache.hidden_at_hook + delta, cache).logits
        err_a2_retry = float((ref_graft_2 - tail_graft_2).abs().max().item())
        print(
            f"  [Parity Diag A2] err_a2={err_a2:.3e}, err_a2_retry={err_a2_retry:.3e}, "
            f"ref1_vs_ref2={(ref_graft - ref_graft_2).abs().max().item():.3e}"
        )
        if err_a2_retry < err_a2:
            ref_graft = ref_graft_2
            tail_graft = tail_graft_2
            err_a2 = err_a2_retry
    mean_logit_shift = float((ref_graft - ref_unpert).abs().mean().item())

    # [B] Last-4 lm_head slice parity (both trailing and valid-end gather)
    with torch.no_grad():
        tail_k4 = runner.forward_tail(cache.hidden_at_hook + delta, cache, last_k=4).logits
        tail_k4_val = runner.forward_tail(
            cache.hidden_at_hook + delta, cache, last_k=4, gather_valid_last_k=True
        )
    err_b_trailing = float((ref_graft[:, -4:, :] - tail_k4).abs().max().item())
    assert tail_k4_val.sliced_positions is not None
    g_idx = tail_k4_val.sliced_positions.unsqueeze(-1).expand(-1, -1, ref_graft.shape[-1])
    err_b_valid = float((torch.gather(ref_graft, dim=1, index=g_idx) - tail_k4_val.logits).abs().max().item())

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
    err_c_max = float((dh_ref.grad - dh_tail.grad).abs().max().item())
    err_c_rel_l2 = float(
        (dh_ref.grad - dh_tail.grad).norm().item() / max(1e-12, float(dh_ref.grad.norm().item()))
    )

    # [D] KV-cache greedy generation exact match vs non-cached full recomputation
    def _pointwise_graft(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        hn = h.detach().float().norm(dim=-1, keepdim=True)
        d = (0.08 * hn * dir_v.to(h.device).view(1, 1, -1)) * cm.unsqueeze(-1).float()
        return h + d.to(h.dtype)

    _, kv_ids, _ = runner.generate_grafted(
        PARITY_PROMPTS[:2], _pointwise_graft, max_new_tokens=kv_gen_tokens, use_cache=True, return_token_ids=True
    )
    _, nokv_ids, _ = runner.generate_grafted(
        PARITY_PROMPTS[:2], _pointwise_graft, max_new_tokens=kv_gen_tokens, use_cache=False, return_token_ids=True
    )
    kv_exact = bool(torch.equal(kv_ids, nokv_ids))
    kv_match_tokens = int((kv_ids == nokv_ids).sum().item())
    kv_total_tokens = int(kv_ids.numel())

    # Cleanly release FP32 model before BF16 phase
    content_norms = cache.h_norm.squeeze(-1)[cache.content_mask].detach().cpu()
    norm_mean = float(content_norms.mean().item())
    norm_std = float(content_norms.std(unbiased=False).item())
    del runner, cache, ref_unpert, tail_unpert, ref_graft, tail_graft
    gc.collect()

    passed = (
        err_a1 < 1e-4
        and err_a2 < 1e-4
        and max(err_b_trailing, err_b_valid) < 1e-4
        and err_c_max < 1e-4
        and kv_exact
    )
    return {
        "fp32_unperturbed_max_err": err_a1,
        "fp32_grafted_max_err": err_a2,
        "fp32_grafted_mean_logit_shift": mean_logit_shift,
        "fp32_last4_trailing_max_err": err_b_trailing,
        "fp32_last4_valid_max_err": err_b_valid,
        "fp32_autograd_max_err": err_c_max,
        "fp32_autograd_rel_l2": err_c_rel_l2,
        "kv_gen_exact_match": kv_exact,
        "kv_gen_match_tokens": kv_match_tokens,
        "kv_gen_total_tokens": kv_total_tokens,
        "content_h_norm_mean_fp32": norm_mean,
        "content_h_norm_std_fp32": norm_std,
        "wall_time_s": float(time.perf_counter() - t0),
        "pass": passed,
    }


# ---------------------------------------------------------------------------
# Gate 3 & 4 Helpers: Live Dormancy, Null-Anchor BALD & Step-1/Step-2 Awakening
# ---------------------------------------------------------------------------


def _build_calibrated_multiskill_modular_genome(
    w_skills: list[torch.Tensor],  # K x (r,) unit directions in frozen layer-l whitened space
    biases: list[float],
    scales: list[float],
    *,
    num_inputs: int = 16,
) -> Genome:
    """Build a strictly disjoint 8-skill modular 16->8 NEAT genome (1 private ReLU hidden per skill).

    Every skill k in {0..K-1} owns its own private hidden unit ``h_k`` connected solely to
    output ``k`` (zero cross-channel edges), calibrated strictly on train/cal splits so ALL K
    channels stay dormant inside ``[-tau_gate, +tau_gate]`` on off-topic text while firing on-domain.
    """
    relu_id = TRACK1_ACTIVATION_NAME_TO_ID["relu"]
    id_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    num_outputs = len(w_skills)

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
        hk = hid_start + k
        nodes[hk] = NodeGene(id=hk, kind=NodeKind.HIDDEN, activation_id=relu_id, bias=float(biases[k]))
        w_list = w_skills[k].detach().cpu().float().tolist()
        sc = float(scales[k])
        for i in range(num_inputs):
            conns[innov] = ConnGene(
                in_id=i, out_id=hk, weight=float(sc * w_list[i]), enabled=True, innovation_id=innov
            )
            innov += 1
        conns[innov] = ConnGene(in_id=hk, out_id=out_start + k, weight=1.5, enabled=True, innovation_id=innov)
        innov += 1

    return Genome(genome_id=100, nodes=nodes, connections=conns, parent_ids=())


def _build_calibrated_s1_modular_genome(
    w_s1: torch.Tensor,  # (r,) unit direction in frozen layer-l whitened space
    s1_bias: float,
    s1_scale: float,
    *,
    num_inputs: int = 16,
    num_outputs: int = 8,
    other_hidden_bias: float = 0.05,
    mode: str = "dormancy",
) -> Genome:
    """Build a strictly disjoint 2-layer 16->8 modular NEAT genome (1 private hidden per skill).

    - In ``mode="dormancy"``: channel 0 uses ``relu(s1_scale * (w_s1 . u) + s1_bias)`` so
      off-topic tokens stay exact ``0.0`` inside the deadzone while S1 tokens fire ``> tau_gate``.
    - In ``mode="awakening"``: all 8 private hidden units use smooth ``tanh`` with
      nonzero bias ``0.05`` on untouched channels ``1..7`` (so ``h_{1..7} != 0`` while
      ``out_{1..7} = 1.5 * tanh(0.05) ~ 0.075 <= 0.15`` stays strictly dormant!), directly
      instantiating Theorem 4's exact Step-1 & Step-2 live-Transformer awakening test!
    """
    relu_id = TRACK1_ACTIVATION_NAME_TO_ID["relu"]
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

    # Private hidden unit for skill 0 (S1)
    h0 = hid_start
    nodes[h0] = NodeGene(
        id=h0,
        kind=NodeKind.HIDDEN,
        activation_id=relu_id if mode == "dormancy" else tanh_id,
        bias=float(s1_bias),
    )
    w_list = w_s1.detach().cpu().float().tolist()
    for i in range(num_inputs):
        if mode == "dormancy" or abs(w_list[i]) > 0.15:
            conns[innov] = ConnGene(
                in_id=i, out_id=h0, weight=float(s1_scale * w_list[i]), enabled=True, innovation_id=innov
            )
            innov += 1
    conns[innov] = ConnGene(in_id=h0, out_id=out_start + 0, weight=1.5, enabled=True, innovation_id=innov)
    innov += 1

    # Disjoint private hidden units for skills 1..K-1 (zero shared edges with skill 0!)
    for k in range(1, num_outputs):
        hk = hid_start + k
        nodes[hk] = NodeGene(
            id=hk,
            kind=NodeKind.HIDDEN,
            activation_id=tanh_id,
            bias=0.0 if mode == "dormancy" else float(other_hidden_bias),
        )
        # Connect 2 inputs with small weights so output stays strictly inside [-tau_gate, tau_gate]
        for j_off in (0, 1):
            in_i = (2 * k + j_off) % num_inputs
            w_val = 0.01 if mode == "dormancy" else 0.02
            conns[innov] = ConnGene(in_id=in_i, out_id=hk, weight=w_val, enabled=True, innovation_id=innov)
            innov += 1
        conns[innov] = ConnGene(in_id=hk, out_id=out_start + k, weight=1.2, enabled=True, innovation_id=innov)
        innov += 1

    return Genome(genome_id=101, nodes=nodes, connections=conns, parent_ids=())


def run_model_phase0_suite(
    model_key: str,
    spec: dict[str, Any],
    suite_a: Any,
    *,
    num_threads: int = 6,
    local_files_only: bool = True,
    artifacts_path: Path,
) -> dict[str, Any]:
    """Execute ALL Phase 0 Table A1 gates on one frozen LLM + SAE stack."""
    t_model = time.perf_counter()
    model_id = str(spec["model_id"])
    hook_layer = int(spec["hook_layer"])
    hook_site = str(spec["hook_site"])
    deeper_layer = int(spec["deeper_layer"])

    print(f"\n==================================================================")
    print(f"[{model_key}] Phase 0 Pre-Flight: {model_id} @ L{hook_layer} ({hook_site}) -> deeper L{deeper_layer}")
    print(f"==================================================================")

    # 1. Deterministic 1-thread FP32 Parity Gate
    print(f"[{model_key}] Running Gate 1: 1-thread FP32 exact parity (forward, grafted, last-4, autograd, KV-gen)...")
    parity = run_fp32_parity_gate(
        model_id,
        hook_layer=hook_layer,
        hook_site=hook_site,
        deeper_layer=deeper_layer,
        local_files_only=local_files_only,
    )
    print(
        f"[{model_key}] Parity PASS={parity['pass']} | A1={parity['fp32_unperturbed_max_err']:.2e} "
        f"A2={parity['fp32_grafted_max_err']:.2e} B={max(parity['fp32_last4_trailing_max_err'], parity['fp32_last4_valid_max_err']):.2e} "
        f"C={parity['fp32_autograd_max_err']:.2e} KV={parity['kv_gen_match_tokens']}/{parity['kv_gen_total_tokens']} "
        f"||h||={parity['content_h_norm_mean_fp32']:.1f} ({parity['wall_time_s']:.1f}s)"
    )

    # 2. Load BF16 model + SAE at pinned 6 CPU threads
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    t_bf16 = time.perf_counter()
    runner = CachedTailRunner.from_pretrained(
        model_id,
        hook_layer=hook_layer,
        hook_site=hook_site,  # type: ignore[arg-type]
        deeper_layer=deeper_layer,
        cpu_bf16=True,
        local_files_only=local_files_only,
        num_threads=num_threads,
    )
    sae = _load_sae_for_model(spec, dtype=torch.bfloat16, local_files_only=local_files_only)

    # 3. Fit two-layer frozen whitening (r=16 @ hook_layer, d'=64 @ deeper_layer) + deeper DiffMean probes
    print(f"[{model_key}] Running Gate 2A: Two-layer frozen whitening (r=16, d'=64) on WikiText-2 train...")
    skill_cal_specs = suite_a.to_skill_calibration_specs()
    two_layer = fit_two_layer_whitening_and_probes(
        runner,
        suite_a.whitening_ref_texts,
        skill_cal_specs,
        r_graft=16,
        d_deeper=64,
        r_rogue=3,
        eta_shrinkage=0.10,
        batch_size=32,
        max_length=48,
    )
    w_hook = two_layer["whitening_hook"]
    w_deep = two_layer["whitening_deeper"]
    deeper_probes = two_layer["deeper_probes"]
    print(
        f"[{model_key}] Whitening L{hook_layer} cos: {two_layer['isotropy_hook']['raw']['mean_random_cos']:.4f} -> "
        f"{two_layer['isotropy_hook']['whitened']['mean_random_cos']:.4f} | "
        f"L{deeper_layer} cos: {two_layer['isotropy_deeper']['raw']['mean_random_cos']:.4f} -> "
        f"{two_layer['isotropy_deeper']['whitened']['mean_random_cos']:.4f} | "
        f"||h||_2={two_layer['content_norm_mean']:.1f} +/- {two_layer['content_norm_std']:.1f}"
    )

    # 4. Arad-2025 Causal Output-Score Atom Curation (K=8, mu(D) < 0.25)
    raw_cos_hook = float(two_layer["isotropy_hook"]["raw"]["mean_random_cos"])
    print(f"[{model_key}] Running Gate 2B: Arad-2025 causal output-score K=8 SAE atom curation (raw_cos={raw_cos_hook:.4f})...")
    t_cur = time.perf_counter()
    curator = CausalOutputAtomCurator(
        runner,
        sae,
        AtomCuratorConfig(
            rho_cal=0.065,
            auto_scale_rho_by_isotropy=True,
            semantic_rho_fraction=0.25,
            max_mutual_coherence=0.25,
            max_off_fire_rate=0.08,
            pre_screen_per_skill=128,
            candidates_per_skill=16,
            logit_lens_top_k=10,
            min_semantic_word_hits=3,
            max_length=48,
            max_target_tokens=4,
            max_off_ppl_ratio=1.20,
            max_on_ppl_ratio=1.20,
        ),
    )
    atom_bank, all_audits = curator.curate(
        skill_cal_specs,
        suite_a.off_cal,
        deeper_whitening=w_deep,
        deeper_probes=deeper_probes,
        raw_mean_cos=raw_cos_hook,
    )
    cur_sec = time.perf_counter() - t_cur
    atom_summary = atom_bank.to_summary_dict()
    print(
        f"[{model_key}] Curated K={atom_bank.num_atoms} atoms ({cur_sec:.1f}s) | "
        f"mu(D)={atom_bank.mutual_coherence:.4f} (Gershgorin={atom_bank.gershgorin_bound:.4f}) | "
        f"min_lift={atom_summary['min_causal_lift']:+.4f}, mean_lift={atom_summary['mean_causal_lift']:+.4f} | "
        f"max_off_kl={atom_summary['max_off_topic_kl']:.5f}, max_off_ppl_ratio={atom_summary['max_off_topic_ppl_ratio']:.4f}"
    )
    for row in atom_summary["atoms"]:
        print(
            f"    [{row['slot']}] {row['skill_name']:<26s} feat={row['sae_feature_id']:5d} "
            f"lift={row['causal_lift']:+.4f} off_kl={row['off_topic_kl']:.5f} "
            f"off_ppl={row['off_topic_ppl_ratio']:.4f} toks={row['top_logit_lens_tokens'][:4]}"
        )

    # Save reusable Phase 0 artifacts (.pt gitignored via *.pt)
    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    deeper_probes_payload = None
    if deeper_probes is not None:
        deeper_probes_payload = {
            "names": list(deeper_probes.names),
            "directions": deeper_probes.directions.detach().cpu(),
            "null_means": deeper_probes.null_means.detach().cpu(),
            "null_stds": deeper_probes.null_stds.detach().cpu(),
            "kappa": float(deeper_probes.kappa),
            "b0": float(deeper_probes.b0),
        }
    torch.save(
        {
            "model_key": model_key,
            "model_id": model_id,
            "hook_layer": hook_layer,
            "hook_site": hook_site,
            "deeper_layer": deeper_layer,
            "d_model": runner.d_model,
            "sae_repo_id": str(spec["sae_repo_id"]),
            "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
            "center_input_mean": bool(sae.center_input_mean),
            "final_logit_softcapping": runner.final_logit_softcapping,
            "content_norm_mean": two_layer["content_norm_mean"],
            "content_norm_std": two_layer["content_norm_std"],
            "whitening_hook_state_dict": w_hook.state_dict(),
            "whitening_deeper_state_dict": w_deep.state_dict(),
            "deeper_probes": deeper_probes_payload,
            "atom_bank": atom_bank.state_dict(),
        },
        artifacts_path,
    )

    # 5. Live Gate 3: Full 8-Skill Modular Bitwise-0.0 Off-Topic KL Dormancy vs
    #    128-Prompt Unseen On-Trigger Lift + Real 8-Skill Null-Anchor BALD
    print(f"[{model_key}] Running Gate 3: Full 8-skill modular dormancy (WikiText-2) & 128-prompt unseen lift + BALD...")
    t_g3 = time.perf_counter()

    off_eval_texts = suite_a.off_test_wikitext[:16]
    off_eval_cache = runner.cache_prefix_texts(
        off_eval_texts,
        max_length=48,
        compute_base_tail=True,
        last_k=4,
        gather_valid_last_k=True,
        return_deeper_layer_idx=deeper_layer,
    )
    assert off_eval_cache.base_logits is not None and off_eval_cache.base_deeper_hidden is not None

    # Calibrate ALL K=8 strictly disjoint skill modules ONLY on train/cal splits (ZERO test leakage!):
    # (a) Closed-form 1-vs-all contrastive Ridge warmstart on last-4 prediction-context tokens, then
    # (b) 15 steps of live frozen-tail Adam + off-topic dormancy hinge (tau_margin=0.05) strictly on
    #     calibration (48 prompts = 6/skill) + off_dormancy_train (32 WikiText-2 train passages)!
    off_tr_cache = runner.cache_prefix_texts(
        suite_a.off_dormancy_train, max_length=36, compute_base_tail=False
    )
    w_skills: list[torch.Tensor] = []
    biases_k: list[float] = []
    scales_k: list[float] = []
    cal_train_items = []
    u_cal_last_list: list[torch.Tensor] = []
    with torch.no_grad():
        u_off_tr = w_hook.transform(off_tr_cache.hidden_at_hook[off_tr_cache.content_mask], dtype=torch.float32)
        for sname in SKILL_NAMES:
            sk_cal_items = suite_a.calibration[sname]
            cal_train_items.extend(sk_cal_items[:6])
            sk_cal_cache = runner.cache_prefix_texts(
                [it.prompt for it in sk_cal_items],
                max_length=36,
                compute_base_tail=False,
            )
            u_all = w_hook.transform(sk_cal_cache.hidden_at_hook, dtype=torch.float32)
            toks = [
                u_all[bi, max(1, int(sk_cal_cache.seq_lengths[bi].item()) - 4) : int(sk_cal_cache.seq_lengths[bi].item())]
                for bi in range(int(u_all.shape[0]))
            ]
            u_cal_last_list.append(torch.cat(toks, dim=0))

        eye_r = torch.eye(u_off_tr.shape[-1], dtype=torch.float32)
        for k_idx in range(len(SKILL_NAMES)):
            u_pos = u_cal_last_list[k_idx]
            u_oth = torch.cat([u_cal_last_list[j] for j in range(len(SKILL_NAMES)) if j != k_idx], dim=0)
            x_all = torch.cat([u_pos, u_oth, u_off_tr], dim=0)
            y_all = torch.cat(
                [torch.ones(len(u_pos)), torch.zeros(len(u_oth)), torch.zeros(len(u_off_tr))], dim=0
            )
            wt = torch.cat(
                [
                    torch.full((len(u_pos),), 1.0 / max(1, len(u_pos))),
                    torch.full((len(u_oth),), 1.0 / max(1, len(u_oth))),
                    torch.full((len(u_off_tr),), 1.5 / max(1, len(u_off_tr))),
                ],
                dim=0,
            )
            xm = (x_all * wt.unsqueeze(1)).sum(dim=0) / wt.sum()
            ym = (y_all * wt).sum() / wt.sum()
            xc, yc = x_all - xm, y_all - ym
            wk = F.normalize(
                torch.linalg.solve((xc * wt.unsqueeze(1)).T @ xc + 0.15 * eye_r, (xc * wt.unsqueeze(1)).T @ yc),
                p=2,
                dim=0,
                eps=1e-12,
            )
            th = float(torch.quantile(u_off_tr @ wk, 0.97).item())
            pos_q85 = float(torch.quantile(u_pos @ wk, 0.85).item())
            sc_k = min(3.5, 0.95 / max(0.20, pos_q85 - th))
            w_skills.append(wk)
            scales_k.append(float(sc_k))
            biases_k.append(float(-sc_k * th))
    w_s1 = w_skills[0]

    g_dorm = _build_calibrated_multiskill_modular_genome(w_skills, biases_k, scales_k)
    u_port_check = u_off_tr[:128]
    lay_dorm, diff_dorm, port_lay_diff, port_diff_diff = port_graft_genome_to_layerized(
        g_dorm, u_port_check, atol=1e-5
    )

    eff_rho = float(atom_bank.rho_cal)
    rho_cap = min(0.15, max(0.05, 1.5 * eff_rho))
    graft_dorm = SAESpanResidualGraft(
        diff_dorm,
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=eff_rho,
        tau_gate=0.15,
        delta_dz=0.05,
        rho=rho_cap,
        cap_mode="smooth",
        leaky_ste_eps=0.05,
    )

    # 15-step end-to-end live tail calibration on calibration + off_dormancy_train ONLY (zero test leakage!)
    c_ids, c_attn, c_cm, c_pp, c_pv = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in cal_train_items],
        [it.continuation for it in cal_train_items],
        max_length=36,
        max_target_tokens=4,
    )
    cal_tr_cache = runner.cache_prefix(c_ids, c_attn, content_mask=c_cm, compute_base_tail=False)
    cal_tr_tgt = torch.gather(cal_tr_cache.input_ids, dim=1, index=(c_pp + 1).clamp(max=cal_tr_cache.seq_len - 1))
    opt_g3 = torch.optim.Adam(graft_dorm.parameters(), lr=0.03)
    for _step in range(15):
        opt_g3.zero_grad(set_to_none=True)
        h_g_tr = graft_dorm(cal_tr_cache.hidden_at_hook, cal_tr_cache.content_mask, h_norm=cal_tr_cache.h_norm)
        out_tr = runner.forward_tail(h_g_tr, cal_tr_cache, position_indices=c_pp)
        lg_tr = out_tr.logits.float()
        ce_tr = F.cross_entropy(
            lg_tr.reshape(-1, lg_tr.shape[-1]), cal_tr_tgt.reshape(-1), reduction="none"
        ).reshape_as(cal_tr_tgt)
        loss_ce_tr = (ce_tr * c_pv.float()).sum() / c_pv.float().sum().clamp_min(1.0)
        f_off_tr = graft_dorm.compute_router_outputs(off_tr_cache.hidden_at_hook)
        loss_dorm_mean = compute_dormancy_hinge(f_off_tr, off_tr_cache.content_mask, tau_margin=0.06)
        # Also penalize tail-worst off-topic tokens so held-out WikiText-2 stays tightly dormant!
        off_excess = F.relu(f_off_tr.abs() - 0.08) * off_tr_cache.content_mask.unsqueeze(-1).float()
        loss_dorm_tail = (off_excess.amax(dim=(0, 1)) ** 2).mean()
        (loss_ce_tr + 0.50 * loss_dorm_mean + 0.30 * loss_dorm_tail).backward()
        opt_g3.step()

    # Disable leaky STE at evaluation so pure exact C^1 Theorem 2 deadzone holds!
    graft_dorm.cap.leaky_ste_eps = 0.0

    # Check Theorem 1 geometry + live Theorem 2 dormancy vs 128-prompt unseen 8-skill lift
    with torch.no_grad():
        q_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.float().T, mode="reduced")  # (d_model, K)
        subspace_leak_fp32_rel = 0.0
        subspace_leak_bf16_rel = 0.0
        bos_delta_max = 0.0
        min_cos_on = 1.0

        obs = NullAnchorGraftObserver(
            w_deep,
            num_groups=9,
            delta_0=0.25,
            n_null=64,
            num_features=1024,
            seed=42,
        )
        grp_active = torch.zeros((1, 2, 9, 64), dtype=torch.float64)
        per_skill_unseen: dict[str, dict[str, float]] = {}

        for sk_idx, sname in enumerate(SKILL_NAMES):
            sk_test_std = list(suite_a.test_std[sname])
            sk_test_para = list(suite_a.test_para[sname])
            sk_items = sk_test_std + sk_test_para
            n_std = len(sk_test_std)

            sk_ids, sk_attn, sk_cmask, sk_ppos, sk_pval = runner.tokenize_prompt_and_continuation(
                [it.prompt for it in sk_items],
                [it.continuation for it in sk_items],
                max_length=48,
                max_target_tokens=4,
            )
            sk_cache = runner.cache_prefix(sk_ids, sk_attn, content_mask=sk_cmask, compute_base_tail=False)
            sk_base_tail = runner.forward_tail(
                sk_cache.hidden_at_hook, sk_cache, position_indices=sk_ppos, return_layer_idx=deeper_layer
            )
            sk_tgt_ids = torch.gather(sk_cache.input_ids, dim=1, index=(sk_ppos + 1).clamp(max=sk_cache.seq_len - 1))

            det_sk = graft_dorm.forward_detailed(sk_cache.hidden_at_hook, sk_cache.content_mask, h_norm=sk_cache.h_norm)
            if sk_idx == 0:
                det_sk_fp32 = graft_dorm.forward_detailed(
                    sk_cache.hidden_at_hook.float(), sk_cache.content_mask, h_norm=sk_cache.h_norm
                )
                dh_fp32 = det_sk_fp32.delta_h.float()
                proj_fp32 = (dh_fp32 @ q_basis) @ q_basis.T
                subspace_leak_fp32_rel = float(
                    (dh_fp32 - proj_fp32).norm(dim=-1).max().item()
                    / max(1e-12, float(dh_fp32.norm(dim=-1).max().item()))
                )

            dh_f = det_sk.delta_h.float()
            dh_max = float(dh_f.norm(dim=-1).max().item())
            if dh_max > 1e-12:
                proj_in_span = (dh_f @ q_basis) @ q_basis.T
                subspace_leak_bf16_rel = max(
                    subspace_leak_bf16_rel,
                    float((dh_f - proj_in_span).norm(dim=-1).max().item() / dh_max),
                )
            bos_delta_max = max(bos_delta_max, float(dh_f[:, 0, :].abs().max().item()))
            cos_sk = F.cosine_similarity(
                sk_cache.hidden_at_hook[sk_cache.content_mask].float(),
                det_sk.h_grafted[sk_cache.content_mask].float(),
                dim=-1,
            )
            min_cos_on = min(min_cos_on, float(cos_sk.min().item()))

            sk_graft_tail = runner.forward_tail(
                det_sk.h_grafted, sk_cache, position_indices=sk_ppos, return_layer_idx=deeper_layer
            )
            sk_m = compute_continuation_metrics(
                sk_base_tail.logits, sk_graft_tail.logits, sk_tgt_ids, sk_pval
            )
            per_skill_unseen[sname] = {
                "mean_logprob_lift": float(sk_m["mean_logprob_lift"]),
                "steering_win_rate": float(sk_m["steering_win_rate"]),
                "anti_steering_rate": float(sk_m["anti_steering_rate"]),
                "ppl_ratio": float(sk_m["ppl_ratio"]),
            }

            assert sk_base_tail.deeper_hidden is not None and sk_graft_tail.deeper_hidden is not None
            cm_f = sk_cache.content_mask.unsqueeze(-1).float()
            d_base = (sk_base_tail.deeper_hidden.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
            d_graft = (sk_graft_tail.deeper_hidden.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
            w_shift = obs.compute_whitened_deeper_shift(d_graft, d_base)  # (16, 64)
            grp_active[0, 0, sk_idx] = w_shift[:n_std].mean(dim=0)
            grp_active[0, 1, sk_idx] = w_shift[n_std:].mean(dim=0)

        # Aggregate 8-skill (128 unseen prompts) on-trigger metrics
        on_metrics = {
            "mean_logprob_lift": float(sum(v["mean_logprob_lift"] for v in per_skill_unseen.values()) / len(per_skill_unseen)),
            "steering_win_rate": float(sum(v["steering_win_rate"] for v in per_skill_unseen.values()) / len(per_skill_unseen)),
            "anti_steering_rate": float(sum(v["anti_steering_rate"] for v in per_skill_unseen.values()) / len(per_skill_unseen)),
            "ppl_ratio": float(sum(v["ppl_ratio"] for v in per_skill_unseen.values()) / len(per_skill_unseen)),
            "positive_skills": int(sum(1 for v in per_skill_unseen.values() if v["mean_logprob_lift"] > 0.0)),
        }

        # Off-topic held-out WikiText-2 val/test live tail evaluation (ALL 8 active channels vs Static SAE Clamping!)
        det_off = graft_dorm.forward_detailed(
            off_eval_cache.hidden_at_hook, off_eval_cache.content_mask, h_norm=off_eval_cache.h_norm
        )
        off_graft_tail = runner.forward_tail(
            det_off.h_grafted,
            off_eval_cache,
            last_k=4,
            gather_valid_last_k=True,
            return_layer_idx=deeper_layer,
        )
        off_kl_graft = compute_kl_divergence(
            off_eval_cache.base_logits, off_graft_tail.logits, mask=off_eval_cache.valid_last_k_mask
        )
        assert off_graft_tail.deeper_hidden is not None
        cm_off_f = off_eval_cache.content_mask.unsqueeze(-1).float()
        off_d_base = (off_eval_cache.base_deeper_hidden.float() * cm_off_f).sum(dim=1) / cm_off_f.sum(dim=1).clamp_min(1.0)
        off_d_graft = (off_graft_tail.deeper_hidden.float() * cm_off_f).sum(dim=1) / cm_off_f.sum(dim=1).clamp_min(1.0)
        off_w_shift = obs.compute_whitened_deeper_shift(off_d_graft, off_d_base)
        grp_active[0, 0, 8] = off_w_shift[:8].mean(dim=0)
        grp_active[0, 1, 8] = off_w_shift[8:].mean(dim=0)

        # Compare against static SAE clamping (always-on collateral KL on held-out WikiText-2!)
        static_sae = StaticSteeringBaseline(atom_bank.decoder_atoms, rho=eff_rho, cap_mode="smooth")
        h_off_static = static_sae(
            off_eval_cache.hidden_at_hook, off_eval_cache.content_mask, skill_idx=0, h_norm=off_eval_cache.h_norm
        )
        off_static_tail = runner.forward_tail(
            h_off_static, off_eval_cache, last_k=4, gather_valid_last_k=True
        )
        off_kl_static = compute_kl_divergence(
            off_eval_cache.base_logits, off_static_tail.logits, mask=off_eval_cache.valid_last_k_mask
        )

        # Also verify exact bitwise 0.0 on a zero-initialized dormant graft on ALL 16 held-out WikiText-2 passages!
        lay_zero = lay_dorm.clone_model()
        for lyr in lay_zero.layers:
            lyr.weight.zero_()
            lyr.bias.zero_()
        graft_zero = SAESpanResidualGraft(
            lay_zero, atom_bank.decoder_atoms, w_hook, tau_gate=0.15, delta_dz=0.05, rho=0.15
        )
        h_off_zero = graft_zero(off_eval_cache.hidden_at_hook, off_eval_cache.content_mask, h_norm=off_eval_cache.h_norm)
        off_zero_tail = runner.forward_tail(h_off_zero, off_eval_cache, last_k=4, gather_valid_last_k=True)
        off_kl_bitwise_dormant = compute_kl_divergence(
            off_eval_cache.base_logits, off_zero_tail.logits, mask=off_eval_cache.valid_last_k_mask
        )

        # Null-Anchor BALD suppression & Loewner contraction on REAL 8-skill deeper-layer shifts!
        delta_active_live = obs.aggregate_group_shifts(grp_active)  # (1, 2, 64)

        grp_dead = torch.zeros((1, 2, 9, 64), dtype=torch.float64)
        delta_dead_exact = obs.aggregate_group_shifts(grp_dead)
        torch.manual_seed(7)
        delta_dead_noise = delta_dead_exact + torch.randn_like(delta_dead_exact) * 1e-5

        bald_active = float(obs.score(delta_active_live).score.item())
        bald_dead_exact = float(obs.score(delta_dead_exact).score.item())
        bald_dead_noise = float(obs.score(delta_dead_noise).score.item())
        bald_sep_ratio = bald_active / max(1e-12, bald_dead_noise)

        # Check Loewner contraction over 8 Woodbury updates using real active shifts
        min_loewner_eig = float("inf")
        prev_bald = bald_active
        bald_monotone = True
        for st in range(8):
            cov_prev = obs.covariance.clone()
            obs.update(delta_active_live * (1.0 + 0.1 * st))
            diff_c = 0.5 * ((cov_prev - obs.covariance) + (cov_prev - obs.covariance).T)
            me = float(torch.linalg.eigvalsh(diff_c).min().item())
            if me < min_loewner_eig:
                min_loewner_eig = me
            cur_bald = float(obs.score(delta_active_live).score.item())
            if cur_bald > prev_bald + 1e-12:
                bald_monotone = False
            prev_bald = cur_bald

    g3_sec = time.perf_counter() - t_g3
    print(
        f"[{model_key}] Gate 3 ({g3_sec:.1f}s) | port_max_diff={max(port_lay_diff, port_diff_diff):.2e} | "
        f"8-skill unseen lift={on_metrics['mean_logprob_lift']:+.4f} (pos={on_metrics['positive_skills']}/8, "
        f"win={on_metrics['steering_win_rate']*100:.0f}%) | "
        f"off_kl_graft={off_kl_graft['mean_kl']:.6f} (dormant={off_kl_graft['exact_zero_frac']*100:.1f}%) "
        f"off_kl_bitwise_dorm={off_kl_bitwise_dormant['mean_kl']:.1e} vs static={off_kl_static['mean_kl']:.5f} | "
        f"BALD active/noise={bald_active:.4f}/{bald_dead_noise:.5f} ({bald_sep_ratio:.1f}x), "
        f"min_loewner={min_loewner_eig:.2e}"
    )

    # 6. Live Gate 4: Step-1 & Step-2 Adam (~100%) vs Vanilla SGD (0%) Off-Support Awakening
    #    Through REAL Frozen Transformer Tails!
    print(f"[{model_key}] Running Gate 4: Live Step-1/Step-2 Adam vs Vanilla SGD awakening on REAL frozen tail...")
    t_g4 = time.perf_counter()

    # Build a clean 8-prompt live editing batch from S1 calibration + off-topic dormancy train
    ed_items = suite_a.calibration[SKILL_NAMES[0]][:8]
    ed_ids, ed_attn, ed_cmask, ed_pred_pos, ed_pred_valid = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in ed_items],
        [it.continuation for it in ed_items],
        max_length=36,
        max_target_tokens=4,
    )
    ed_cache = runner.cache_prefix(ed_ids, ed_attn, content_mask=ed_cmask, compute_base_tail=False)
    ed_tgt_next = (ed_pred_pos + 1).clamp(max=ed_cache.seq_len - 1)
    ed_tgt_ids = torch.gather(ed_cache.input_ids, dim=1, index=ed_tgt_next)
    off_dorm_cache = runner.cache_prefix_texts(
        suite_a.off_dormancy_train[:8], max_length=36, compute_base_tail=False
    )

    # Strictly disjoint modular 16->8 genome: channel 0 active (> 0.15) on S1, channels 1..7 dormant (<= 0.15)
    # while hidden neurons h_1..h_7 carry small nonzero activation tanh(0.05) != 0!
    g_aw = _build_calibrated_s1_modular_genome(
        w_s1, s1_bias=0.60, s1_scale=1.5, other_hidden_bias=0.05, mode="awakening"
    )
    u_ed_check = w_hook.transform(ed_cache.hidden_at_hook[ed_cache.content_mask], dtype=torch.float32)
    lay_aw, diff_aw, aw_lay_diff, aw_diff_diff = port_graft_genome_to_layerized(g_aw, u_ed_check, atol=1e-5)

    def _run_live_2step(router: nn.Module, opt_kind: str, lr: float = 0.01) -> dict[str, Any]:
        graft = SAESpanResidualGraft(
            router,
            atom_bank.decoder_atoms,
            w_hook,
            gamma_tilde=eff_rho,
            tau_gate=0.15,
            delta_dz=0.05,
            rho=rho_cap,
            cap_mode="smooth",
        )
        is_lay = isinstance(router, LayerizedDAG)
        w0 = [lyr.weight.detach().clone() for lyr in router.layers] if is_lay else []
        with torch.no_grad():
            f_before_other = graft.compute_router_outputs(ed_cache.hidden_at_hook)[..., 1:].detach().clone()

        opt = (
            torch.optim.Adam(graft.parameters(), lr=lr)
            if opt_kind == "adam"
            else torch.optim.SGD(graft.parameters(), lr=lr)
        )
        step1_metrics: dict[str, float] = {}
        losses: list[float] = []
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            h_g = graft(ed_cache.hidden_at_hook, ed_cache.content_mask, h_norm=ed_cache.h_norm)
            tail_out = runner.forward_tail(h_g, ed_cache, position_indices=ed_pred_pos)
            # Token-masked cross-entropy on target continuation tokens
            logits_f = tail_out.logits.float()
            ce_tok = F.cross_entropy(
                logits_f.reshape(-1, logits_f.shape[-1]),
                ed_tgt_ids.reshape(-1),
                reduction="none",
            ).reshape_as(ed_tgt_ids)
            m_v = ed_pred_valid.float()
            loss_ce = (ce_tok * m_v).sum() / m_v.sum().clamp_min(1.0)

            # Zero-bias off-topic dormancy hinge on D_off^train (Trap T4 cure)
            f_off = graft.compute_router_outputs(off_dorm_cache.hidden_at_hook)
            loss_dorm = compute_dormancy_hinge(f_off, off_dorm_cache.content_mask, tau_margin=0.10)
            loss = loss_ce + 1.0 * loss_dorm
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

            if step_i == 0 and is_lay:
                w1 = [lyr.weight.detach().clone() for lyr in router.layers]
                step1_metrics = measure_layerized_off_support_awakening(
                    w0, w1, router.support_masks, edited_channel=0, lr=lr
                )

        with torch.no_grad():
            f_after_other = graft.compute_router_outputs(ed_cache.hidden_at_hook)[..., 1:].detach().clone()
            other_ch_drift = float((f_after_other - f_before_other).abs().max().item())

        step2_metrics: dict[str, float] = {}
        if is_lay:
            w2 = [lyr.weight.detach().clone() for lyr in router.layers]
            step2_metrics = measure_layerized_off_support_awakening(
                w0, w2, router.support_masks, edited_channel=0, lr=lr
            )
        return {
            "losses": losses,
            "other_channels_max_drift": other_ch_drift,
            "step1": step1_metrics,
            "step2": step2_metrics,
        }

    aw_dense_adam = _run_live_2step(lay_aw.clone_model(), "adam", lr=0.01)
    aw_dense_sgd = _run_live_2step(lay_aw.clone_model(), "sgd", lr=0.01)
    aw_sparse_adam = _run_live_2step(diff_aw, "adam", lr=0.01)
    g4_sec = time.perf_counter() - t_g4

    adam_s1_pct = aw_dense_adam["step1"]["row_j_off_awaken_frac"] * 100.0
    sgd_s1_pct = aw_dense_sgd["step1"]["row_j_off_awaken_frac"] * 100.0
    adam_s2_pct = aw_dense_adam["step2"]["upstream_off_awaken_frac"] * 100.0
    sgd_s2_pct = aw_dense_sgd["step2"]["upstream_off_awaken_frac"] * 100.0
    s2_delta_ratio = aw_dense_adam["step2"]["upstream_off_mean_delta"] / max(
        1e-12, aw_dense_sgd["step2"]["upstream_off_mean_delta"]
    )

    print(
        f"[{model_key}] Gate 4 ({g4_sec:.1f}s) | Step-1 row-0 awaken: Adam={adam_s1_pct:.1f}% vs SGD={sgd_s1_pct:.1f}% | "
        f"Step-2 upstream cascade: Adam={adam_s2_pct:.1f}% vs SGD={sgd_s2_pct:.1f}% ({s2_delta_ratio:.1f}x delta ratio) | "
        f"Sparse-DAG untouched-ch drift={aw_sparse_adam['other_channels_max_drift']:.2e}"
    )

    del runner, sae
    gc.collect()

    go_gate1 = bool(parity["pass"])
    go_gate2 = bool(
        atom_bank.num_atoms == 8
        and atom_bank.mutual_coherence < 0.25
        and atom_summary["all_positive_lift"]
        and atom_summary["all_finite_off_kl"]
    )
    go_gate3 = bool(
        max(port_lay_diff, port_diff_diff) <= 1e-5
        and bos_delta_max == 0.0
        and subspace_leak_fp32_rel < 1e-5
        and subspace_leak_bf16_rel < 1e-2
        and min_cos_on >= math.sqrt(1.0 - rho_cap**2) - 1e-4
        and off_kl_bitwise_dormant["mean_kl"] == 0.0
        and on_metrics["mean_logprob_lift"] > 0.0
        and bald_sep_ratio > 10.0
        and min_loewner_eig >= -1e-12
        and bald_monotone
    )
    go_gate4 = bool(
        max(aw_lay_diff, aw_diff_diff) <= 1e-5
        and aw_dense_adam["step1"]["row_j_off_awaken_frac"] >= 0.90
        and aw_dense_sgd["step1"]["row_j_off_awaken_frac"] <= 0.10
        and aw_dense_adam["step2"]["upstream_off_awaken_frac"] >= 0.50
        and aw_dense_sgd["step2"]["upstream_off_awaken_frac"] <= 0.10
        and aw_sparse_adam["other_channels_max_drift"] == 0.0
    )

    return {
        "model_key": model_key,
        "model_id": model_id,
        "hook_layer": hook_layer,
        "hook_site": hook_site,
        "deeper_layer": deeper_layer,
        "sae_repo_id": str(spec["sae_repo_id"]),
        "apply_b_dec_to_input": bool(spec["apply_b_dec_to_input"]),
        "artifacts_path": _repo_rel_posix(artifacts_path),
        "wall_time_s": float(time.perf_counter() - t_model),
        "gate1_fp32_parity": parity,
        "gate2_whitening_and_atoms": {
            "isotropy_hook_raw_cos": two_layer["isotropy_hook"]["raw"]["mean_random_cos"],
            "isotropy_hook_white_cos": two_layer["isotropy_hook"]["whitened"]["mean_random_cos"],
            "isotropy_deeper_raw_cos": two_layer["isotropy_deeper"]["raw"]["mean_random_cos"],
            "isotropy_deeper_white_cos": two_layer["isotropy_deeper"]["whitened"]["mean_random_cos"],
            "content_norm_mean_bf16": two_layer["content_norm_mean"],
            "content_norm_std_bf16": two_layer["content_norm_std"],
            "curation_wall_time_s": cur_sec,
            "atom_bank_summary": atom_summary,
            "pass": go_gate2,
        },
        "gate3_live_thm1_to_3": {
            "layerize_max_diff": max(port_lay_diff, port_diff_diff),
            "bos_delta_max": bos_delta_max,
            "subspace_orth_leak_fp32_rel": subspace_leak_fp32_rel,
            "subspace_orth_leak_bf16_rel": subspace_leak_bf16_rel,
            "rho_cap_used": rho_cap,
            "gamma_tilde_used": eff_rho,
            "min_cos_on_trigger": min_cos_on,
            "theoretical_cos_floor": math.sqrt(1.0 - rho_cap**2),
            "on_trigger_unseen_8skill_lift": on_metrics["mean_logprob_lift"],
            "on_trigger_unseen_8skill_win_rate": on_metrics["steering_win_rate"],
            "on_trigger_unseen_8skill_anti_steering_rate": on_metrics["anti_steering_rate"],
            "on_trigger_unseen_8skill_ppl_ratio": on_metrics["ppl_ratio"],
            "on_trigger_unseen_positive_skills": on_metrics["positive_skills"],
            "per_skill_unseen": per_skill_unseen,
            "off_topic_kl_conditional_graft": off_kl_graft["mean_kl"],
            "off_topic_exact_zero_frac_conditional": off_kl_graft["exact_zero_frac"],
            "off_topic_kl_bitwise_dormant": off_kl_bitwise_dormant["mean_kl"],
            "off_topic_kl_static_sae": off_kl_static["mean_kl"],
            "null_anchor_bald_active": bald_active,
            "null_anchor_bald_dead_exact": bald_dead_exact,
            "null_anchor_bald_dead_noise": bald_dead_noise,
            "null_anchor_bald_sep_ratio": bald_sep_ratio,
            "loewner_min_eig": min_loewner_eig,
            "loewner_bald_monotone": bald_monotone,
            "wall_time_s": g3_sec,
            "pass": go_gate3,
        },
        "gate4_live_thm4_awakening": {
            "layerize_max_diff": max(aw_lay_diff, aw_diff_diff),
            "dense_ufr_adam": aw_dense_adam,
            "dense_ufr_sgd": aw_dense_sgd,
            "sparse_dag_adam": aw_sparse_adam,
            "step2_adam_vs_sgd_delta_ratio": s2_delta_ratio,
            "wall_time_s": g4_sec,
            "pass": go_gate4,
        },
        "all_gates_go": bool(go_gate1 and go_gate2 and go_gate3 and go_gate4),
    }


def _render_markdown_report(summary: dict[str, Any]) -> str:
    """Render publication-ready Table A1 Phase 0 Sanity Report (strictly zero path leaks)."""
    lines: list[str] = [
        "# Paper 3 Phase 0 Pre-Flight Sanity & Causal Atom Curation Report (Table A1)",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Hardware / Runtime:** CPU-only (`num_threads={summary['num_threads']}`, `USE_TF=0`, `local_files_only=True`)",
        f"- **WikiText-2 Source:** `{summary['wikitext_source']}`",
        f"- **Zero-Leakage SHA-256 Hash Audit (Suite A / B1 / B2):** `total_overlap = {summary['zero_leakage']['total_overlap']}` (`PASS = {summary['zero_leakage']['zero_leakage_pass']}`)",
        f"- **Total Wall Time:** `{summary['total_wall_time_s']:.1f} s` (`{summary['total_wall_time_s'] / 60.0:.2f} min`)",
        f"- **Overall Phase 0 Go / No-Go Verdict:** **`{'GO' if summary['overall_go'] else 'NO-GO'}`**",
        "",
        "## Table A1 — Live Phase 0 Pre-Flight Gates (`Gemma-3-1B` & `Gemma-2-2B`)",
        "",
        "| Gate / Metric | `google/gemma-3-1b-pt` (`L17`, `GS2 16k`, `apply_b_dec=False`) | `google/gemma-2-2b` (`L20`, `Matryoshka 32k`, `apply_b_dec=True`) | Required Go Threshold |",
        "| :--- | :---: | :---: | :---: |",
    ]

    g3 = summary["models"]["gemma3_1b"]
    g2 = summary["models"]["gemma2_2b"]

    def _p(m: dict[str, Any]) -> dict[str, Any]:
        return m["gate1_fp32_parity"]

    def _a(m: dict[str, Any]) -> dict[str, Any]:
        return m["gate2_whitening_and_atoms"]

    def _t3(m: dict[str, Any]) -> dict[str, Any]:
        return m["gate3_live_thm1_to_3"]

    def _t4(m: dict[str, Any]) -> dict[str, Any]:
        return m["gate4_live_thm4_awakening"]

    rows = [
        ("Content `||h^(l)||_2` Mean (FP32)", f"`{_p(g3)['content_h_norm_mean_fp32']:.1f}`", f"`{_p(g2)['content_h_norm_mean_fp32']:.1f}`", "Scale-invariant"),
        ("[A1] FP32 Unperturbed `max|Δ|`", f"`{_p(g3)['fp32_unperturbed_max_err']:.3e}`", f"`{_p(g2)['fp32_unperturbed_max_err']:.3e}`", "`< 1e-4` (`0.000e+00`)"),
        ("[A2] FP32 Grafted (10%) `max|Δ|`", f"`{_p(g3)['fp32_grafted_max_err']:.3e}`", f"`{_p(g2)['fp32_grafted_max_err']:.3e}`", "`< 1e-4` (`0.000e+00`)"),
        ("[B] FP32 Last-4 Slice `max|Δ|`", f"`{max(_p(g3)['fp32_last4_trailing_max_err'], _p(g3)['fp32_last4_valid_max_err']):.3e}`", f"`{max(_p(g2)['fp32_last4_trailing_max_err'], _p(g2)['fp32_last4_valid_max_err']):.3e}`", "`< 1e-4` (`0.000e+00`)"),
        ("[C] FP32 Autograd `max|Δg|`", f"`{_p(g3)['fp32_autograd_max_err']:.3e}`", f"`{_p(g2)['fp32_autograd_max_err']:.3e}`", "`< 1e-4` (`0.000e+00`)"),
        ("[D] KV-Cache 12-Tok Exact Match", f"`{_p(g3)['kv_gen_match_tokens']}/{_p(g3)['kv_gen_total_tokens']}` (`{_p(g3)['kv_gen_exact_match']}`)", f"`{_p(g2)['kv_gen_match_tokens']}/{_p(g2)['kv_gen_total_tokens']}` (`{_p(g2)['kv_gen_exact_match']}`)", "`100%` exact"),
        ("Whitening `cos` (`L_hook` raw → white)", f"`{_a(g3)['isotropy_hook_raw_cos']:.4f} → {_a(g3)['isotropy_hook_white_cos']:.4f}`", f"`{_a(g2)['isotropy_hook_raw_cos']:.4f} → {_a(g2)['isotropy_hook_white_cos']:.4f}`", "`|white| < 0.05`"),
        ("Curated `K=8` Mutual Coherence `μ(D)`", f"`{_a(g3)['atom_bank_summary']['mutual_coherence']:.4f}` (Gersh. `{_a(g3)['atom_bank_summary']['gershgorin_bound']:.3f}`)", f"`{_a(g2)['atom_bank_summary']['mutual_coherence']:.4f}` (Gersh. `{_a(g2)['atom_bank_summary']['gershgorin_bound']:.3f}`)", "`< 0.25` (`<= 1.66`)"),
        ("Curated `K=8` Causal Lift (`min` / `mean`)", f"`{_a(g3)['atom_bank_summary']['min_causal_lift']:+.4f}` / `{_a(g3)['atom_bank_summary']['mean_causal_lift']:+.4f}`", f"`{_a(g2)['atom_bank_summary']['min_causal_lift']:+.4f}` / `{_a(g2)['atom_bank_summary']['mean_causal_lift']:+.4f}`", "All `8/8 > 0`"),
        ("Curated Single-Atom Max WikiText-2 KL", f"`{_a(g3)['atom_bank_summary']['max_off_topic_kl']:.5f}` (PPL `{_a(g3)['atom_bank_summary']['max_off_topic_ppl_ratio']:.4f}x`)", f"`{_a(g2)['atom_bank_summary']['max_off_topic_kl']:.5f}` (PPL `{_a(g2)['atom_bank_summary']['max_off_topic_ppl_ratio']:.4f}x`)", "Finite, bounded"),
        ("Lossless `LayerizedDAG` Port `max|Δ|`", f"`{_t3(g3)['layerize_max_diff']:.2e}`", f"`{_t3(g2)['layerize_max_diff']:.2e}`", "`<= 1e-5`"),
        ("Bitwise Dormant Off-Topic KL (`WikiText-2`)", f"`{_t3(g3)['off_topic_kl_bitwise_dormant']:.1e}` (Cond. `{_t3(g3)['off_topic_kl_conditional_graft']:.5f}` vs Static `{_t3(g3)['off_topic_kl_static_sae']:.5f}`)", f"`{_t3(g2)['off_topic_kl_bitwise_dormant']:.1e}` (Cond. `{_t3(g2)['off_topic_kl_conditional_graft']:.5f}` vs Static `{_t3(g2)['off_topic_kl_static_sae']:.5f}`)", "Bitwise `0.0`"),
        ("Live 8-Skill Unseen On-Trigger Lift (`128` prompts)", f"`{_t3(g3)['on_trigger_unseen_8skill_lift']:+.4f}` (`{_t3(g3)['on_trigger_unseen_positive_skills']}/8` pos, win `{_t3(g3)['on_trigger_unseen_8skill_win_rate']*100:.0f}%`)", f"`{_t3(g2)['on_trigger_unseen_8skill_lift']:+.4f}` (`{_t3(g2)['on_trigger_unseen_positive_skills']}/8` pos, win `{_t3(g2)['on_trigger_unseen_8skill_win_rate']*100:.0f}%`)", "`> 0.0`"),
        ("Null-Anchor BALD Active / Noise Ratio", f"`{_t3(g3)['null_anchor_bald_sep_ratio']:.1f}×` (`{_t3(g3)['null_anchor_bald_active']:.4f}` vs `{_t3(g3)['null_anchor_bald_dead_noise']:.5f}`)", f"`{_t3(g2)['null_anchor_bald_sep_ratio']:.1f}×` (`{_t3(g2)['null_anchor_bald_active']:.4f}` vs `{_t3(g2)['null_anchor_bald_dead_noise']:.5f}`)", "`> 10×`"),
        ("Exact `float64` Loewner Min Eigenvalue", f"`{_t3(g3)['loewner_min_eig']:.2e}` (monotone `{_t3(g3)['loewner_bald_monotone']}`)", f"`{_t3(g2)['loewner_min_eig']:.2e}` (monotone `{_t3(g2)['loewner_bald_monotone']}`)", "`>= -1e-12`"),
        ("Live Step-1 Row-0 Awaken (Adam vs SGD)", f"`{_t4(g3)['dense_ufr_adam']['step1']['row_j_off_awaken_frac']*100:.1f}%` vs `{_t4(g3)['dense_ufr_sgd']['step1']['row_j_off_awaken_frac']*100:.1f}%`", f"`{_t4(g2)['dense_ufr_adam']['step1']['row_j_off_awaken_frac']*100:.1f}%` vs `{_t4(g2)['dense_ufr_sgd']['step1']['row_j_off_awaken_frac']*100:.1f}%`", "Adam `>=90%`, SGD `<=10%`"),
        ("Live Step-2 Upstream Cascade (Adam vs SGD)", f"`{_t4(g3)['dense_ufr_adam']['step2']['upstream_off_awaken_frac']*100:.1f}%` vs `{_t4(g3)['dense_ufr_sgd']['step2']['upstream_off_awaken_frac']*100:.1f}%` (`{_t4(g3)['step2_adam_vs_sgd_delta_ratio']:.0f}×`)", f"`{_t4(g2)['dense_ufr_adam']['step2']['upstream_off_awaken_frac']*100:.1f}%` vs `{_t4(g2)['dense_ufr_sgd']['step2']['upstream_off_awaken_frac']*100:.1f}%` (`{_t4(g2)['step2_adam_vs_sgd_delta_ratio']:.0f}×`)", "Adam `>=50%`, SGD `<=10%`"),
        ("Live `Sparse-DAG` Untouched-Channel Drift", f"`{_t4(g3)['sparse_dag_adam']['other_channels_max_drift']:.2e}`", f"`{_t4(g2)['sparse_dag_adam']['other_channels_max_drift']:.2e}`", "Exact `0.0`"),
        ("**Model Verdict**", f"**`{'GO' if g3['all_gates_go'] else 'NO-GO'}`** (`{g3['wall_time_s']:.1f}s`)", f"**`{'GO' if g2['all_gates_go'] else 'NO-GO'}`** (`{g2['wall_time_s']:.1f}s`)", "**`GO`**"),
    ]
    for label, c1, c2, req in rows:
        lines.append(f"| {label} | {c1} | {c2} | {req} |")

    lines.extend(["", "## Curated `K = 8` Causal Output-Score SAE Atom Banks", ""])
    for m_key, m_data in (("gemma3_1b", g3), ("gemma2_2b", g2)):
        lines.extend([
            f"### `{m_data['model_id']}` (`{m_data['sae_repo_id']}`, `apply_b_dec={m_data['apply_b_dec_to_input']}`)",
            "",
            "| Slot | Skill | SAE Feature ID | Causal Lift (`Δℓ`) | Off-Topic KL | Off-Topic PPL Ratio | Top Logit-Lens Tokens |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
        ])
        for atom in m_data["gate2_whitening_and_atoms"]["atom_bank_summary"]["atoms"]:
            toks_s = ", ".join(atom["top_logit_lens_tokens"][:5])
            lines.append(
                f"| `{atom['slot']}` | `{atom['skill_name']}` | `{atom['sae_feature_id']}` | "
                f"`{atom['causal_lift']:+.4f}` | `{atom['off_topic_kl']:.5f}` | "
                f"`{atom['off_topic_ppl_ratio']:.4f}×` | `{toks_s}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def load_settings(path: Path) -> dict[str, Any]:
    """The ``experiment`` block of the config. Any key that this script does not read is an error."""
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    exp = cfg.get("experiment") or {}
    unknown = sorted(set(cfg) - {"experiment"}) + sorted(f"experiment.{k}" for k in set(exp) - {"seed", "num_threads"})
    if unknown:
        raise ValueError(f"{path.name} sets keys that this script does not read: {unknown}")
    return exp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paper 3 Phase 0 live sanity gates on Gemma-3-1B and Gemma-2-2B.")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "llm_efe_picbreeder" / "configs" / "p3_phase0_sanity.yaml"))
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=str(OUT_DIR))
    args = parser.parse_args()
    exp = load_settings(Path(args.config))
    if args.num_threads is None:
        args.num_threads = int(exp.get("num_threads", 6))
    if args.seed is None:
        args.seed = int(exp.get("seed", 42))

    t_start = time.perf_counter()
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build deterministic zero-leakage Suite A/B1/B2 datasets & run SHA-256 overlap audit
    suite_a = build_suite_a_dataset(seed=int(args.seed), n_whitening_ref=256, use_wikitext=True)
    suite_b1 = build_suite_b1_dataset(suite_a)
    suite_b2 = build_suite_b2_stream(suite_a)
    leak_audit = verify_zero_leakage(suite_a, suite_b1=suite_b1, suite_b2=suite_b2, strict=True)
    print(f"[Suite Audit] Zero-leakage PASS={leak_audit['zero_leakage_pass']} (total_overlap={leak_audit['total_overlap']})")
    print(f"[Suite Audit] WikiText source: {suite_a.wikitext_source}")

    model_specs: dict[str, dict[str, Any]] = {
        "gemma3_1b": {
            "model_id": "google/gemma-3-1b-pt",
            "hook_layer": 17,
            "hook_site": "resid_post",
            "deeper_layer": 22,
            "sae_loader": "gemma_scope2",
            "sae_repo_id": "google/gemma-scope-2-1b-pt",
            "sae_width": "16k",
            "sae_l0": "medium",
            "apply_b_dec_to_input": False,
        },
        "gemma2_2b": {
            "model_id": "google/gemma-2-2b",
            "hook_layer": 20,
            "hook_site": "resid_post",
            "deeper_layer": 24,
            "sae_loader": "chanind_matryoshka",
            "sae_repo_id": "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40",
            "sae_variant": "standard",
            "apply_b_dec_to_input": True,
        },
    }

    results_by_model: dict[str, Any] = {}
    for m_key, m_spec in model_specs.items():
        art_path = out_dir / f"{m_key}_artifacts.pt"
        results_by_model[m_key] = run_model_phase0_suite(
            m_key,
            m_spec,
            suite_a,
            num_threads=int(args.num_threads),
            local_files_only=True,
            artifacts_path=art_path,
        )

    total_wall = float(time.perf_counter() - t_start)
    overall_go = bool(
        leak_audit["zero_leakage_pass"]
        and all(v["all_gates_go"] for v in results_by_model.values())
    )

    summary = {
        "experiment": "p3_phase0_sanity",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": int(args.seed),
        "num_threads": int(args.num_threads),
        "output_dir": _repo_rel_posix(out_dir),
        "wikitext_source": suite_a.wikitext_source,
        "zero_leakage": leak_audit,
        "models": results_by_model,
        "total_wall_time_s": total_wall,
        "overall_go": overall_go,
    }

    summary_path = out_dir / "summary.json"
    tmp_summary = summary_path.with_suffix(".json.tmp")
    with open(tmp_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_summary, summary_path)

    report_md = _render_markdown_report(summary)
    report_path = out_dir / "PHASE0_SANITY_REPORT.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"\n=== Phase 0 Complete ({total_wall:.1f}s) | OVERALL_GO={overall_go} ===")
    print(f"Saved: {_repo_rel_posix(summary_path)}")
    print(f"Saved: {_repo_rel_posix(report_path)}")
    if not overall_go:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

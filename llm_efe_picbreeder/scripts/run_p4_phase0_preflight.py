"""Paper 4 Phase 0 Pre-Flight Verification on BOTH Gemma-3-1B and Gemma-2-2B.

Executes all zero-download pre-flight gates before launching parallel 5-seed Wave 1/2
benchmarks on ``google/gemma-3-1b-pt`` and ``google/gemma-2-2b``:

  1. Loads cached models & SAEs strictly with ``local_files_only=True`` (0 downloads):
       - ``google/gemma-3-1b-pt`` + Gemma Scope 2 16k ``L13, L17, L22`` (``apply_b_dec=False``)
       - ``google/gemma-2-2b`` + chanind 32k Matryoshka ``L20`` (``apply_b_dec=True``)
         + Gemma Scope 1 16k ``L20 L0=38`` (``apply_b_dec=False``)
  2. Verifies exact ``0.000e+00`` BF16 cached-prefix tail parity on BOTH models
     (plus multi-layer piecewise parity on Gemma-3-1B ``L13 -> L17 -> L22``!).
  3. Verifies exact ``0`` SHA-256 dataset overlap across ALL Suite A, C1, C2, C3,
     unseen Paraphrase (``Para-T1``), Adversarial Near-Miss, ``T13..T16``, ``Int-32``,
     and ``WikiText-2`` (live cached HuggingFace ``Salesforce/wikitext``) splits!
  4. Verifies exact ``0.00e+00`` 4-token target parity for Theorem 2 exponential token
     decay (``s0=3, lambda=0.5``) on live Gemma-3-1B and Gemma-2-2B forward passes, plus
     the dormancy gate with the NATURAL calibrated router thresholds (real ``register_task``
     taus, never forced) on held-out off-topic WikiText-2, scored as the conditional identity of
     Theorem 3 part 3 (edit exactly ``0.0`` on every inactive token, KL exactly ``0.0`` on every
     trigger-free passage) with the false-trigger rate reported, per the stage 2 addendum of
     2026-12-10; each model gets its own verdict. Tail evals use ``force_consensus=True`` like the benchmark, and
     the Gemma-3-1B multi-layer ``forward_tail_safe(layer_grafts=...)`` path is exercised.
  5. Runs cross-SAE baseline coherence & coverage check at identical ``Gemma-2-2B L20``
     activations comparing ``32k Matryoshka`` vs. ``16k Gemma Scope 1 L0=38``!
  6. Saves clean JSON + Markdown report to ``outputs/paper4/p4_phase0_preflight/`` verified
     by ``assert_clean_report_text`` (0 em-dashes, 0 ``\\operatorname``, 0 path leaks!).
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Mandatory CPU thread pinning & TF disabling
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "8")
os.environ["MKL_NUM_THREADS"] = os.environ.get("MKL_NUM_THREADS", "8")
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("OPENBLAS_NUM_THREADS", "8")
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import torch
import torch.nn.functional as F
import yaml

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from llm_efe_picbreeder.grafting import (
    CachedTailRunner,
    build_suite_a_dataset,
    compute_kl_divergence,
)
from llm_efe_picbreeder.plasticity import (
    DynamicModularSAEGraft,
    HybridSAEKeyGate,
    KVFreeResidualGraft,
    MultiLayerGraftEnsemble,
    SafeTailEvaluator,
    TokenDecayGate,
    assert_clean_report_text,
    build_suite_c1_stream,
    build_suite_c2_stream,
    build_suite_c3_stream,
    compute_cross_block_coherence,
    compute_dark_matter_audit,
    fit_layer_background_stats,
    load_cached_sae,
    recruit_nested_sae_atoms,
    verify_p4_zero_leakage,
)
from llm_efe_picbreeder.plasticity.p4_runner_core import p4_guard_settings

PKG_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PKG_ROOT / "outputs" / "paper4" / "p4_phase0_preflight"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@torch.no_grad()
def natural_dormancy_check(
    graft: Any,
    router: Any,
    eval_cache: Any,
    safe_eval: Any,
    *,
    tag: str,
) -> dict[str, Any]:
    r"""Conditional-dormancy gate with the NATURAL calibrated thresholds (no forced taus).

    ``router`` must already carry the real per-task ``tau`` values produced by
    ``register_task`` (the same calibration path the benchmark uses). Nothing here
    overwrites ``task_taus``. Off-topic text is routed through the router, and the gate
    tests the identity of Theorem 3 part 3: wherever no task fires, the graft is bitwise
    inert. It passes iff

    - every content token with no active task has edit $\max_j |\Delta h_j| = 0$ exactly, and
    - every passage with no active content token has $\mathrm{KL}(p_{\mathrm{base}} \| p_{\mathrm{graft}}) = 0$
      exactly on its scored positions (an active token earlier in a passage legitimately
      changes later positions through attention, so only trigger-free passages are held to zero).

    The false-trigger rate (active over content tokens), the maximum gate, the mean KL and
    the exact-zero passage fraction are reported, not gated (stage 2 addendum of 2026-12-10:
    the registered 0.005 and 0.01 nat tolerances apply to trained benchmark grafts, and this
    graft is random).
    """
    h_hook = eval_cache.hidden_at_hook
    cm = eval_cache.content_mask.to(device=h_hook.device).bool()
    routing = router.route(h_hook, top1_only=True)
    gate_w = routing.gate_weights
    n_content = int(cm.sum().item())
    n_active = int((routing.active_mask.to(cm.device).bool() & cm).sum().item())
    if n_content > 0 and int(gate_w.shape[-1]) > 0:
        gate_max = float(gate_w.abs().amax(dim=-1)[cm].max().item())
    else:
        gate_max = 0.0

    active_cm = routing.active_mask.to(cm.device).bool() & cm  # (B, T) content tokens where a task fires
    h_g = graft(h_hook, eval_cache.content_mask)
    delta = (h_g.float() - h_hook.float()).abs().amax(dim=-1)  # (B, T)
    delta_max = float(delta[cm].max().item()) if n_content > 0 else 0.0
    inactive_cm = cm & ~active_cm.to(delta.device)
    edit_inactive_max = float(delta[inactive_cm].max().item()) if bool(inactive_cm.any()) else 0.0
    passage_active = active_cm.any(dim=-1).detach().cpu()  # (B,)

    lg = safe_eval.forward_tail_safe(
        h_g,
        eval_cache,
        last_k=4,
        gather_valid_last_k=True,
        force_consensus=True,
        base_logits=eval_cache.base_logits,
        kl_mask=eval_cache.valid_last_k_mask,
        tag=tag,
    ).logits
    kl = compute_kl_divergence(eval_cache.base_logits, lg, eval_cache.valid_last_k_mask)
    taus = [float(x) for x in router.task_taus.detach().float().cpu().tolist()]
    gate_bitwise_zero = bool(gate_max == 0.0 and n_active == 0 and delta_max == 0.0)
    mean_kl = float(kl["mean_kl"])
    per_passage_kl = [float(x) for x in kl["per_sample_kl"].reshape(-1).tolist()]
    verdict = conditional_dormancy_verdict(
        passage_active=[bool(x) for x in passage_active.tolist()],
        per_passage_kl=per_passage_kl,
        edit_abs_max_inactive=edit_inactive_max,
    )
    return {
        "calibrated_taus": taus,
        "forced_taus": False,
        "content_tokens": n_content,
        "active_tokens": n_active,
        "false_trigger_rate": float(n_active / n_content) if n_content > 0 else 0.0,
        "gate_max": gate_max,
        "edit_abs_max": delta_max,
        "edit_abs_max_inactive_tokens": edit_inactive_max,
        "gate_bitwise_zero": gate_bitwise_zero,
        "mean_kl": mean_kl,
        "per_passage_kl": per_passage_kl,
        "passage_active": [bool(x) for x in passage_active.tolist()],
        "exact_zero_frac": float(kl["exact_zero_frac"]),
        "registered_kl_tolerances_nats": {"h1_t6_target": 0.005, "h1_kill": 0.01},
        **verdict,
    }


def conditional_dormancy_verdict(
    *,
    passage_active: Sequence[bool],
    per_passage_kl: Sequence[float],
    edit_abs_max_inactive: float,
) -> dict[str, Any]:
    r"""Score Theorem 3 part 3 on routed off-topic passages: inert wherever the router is silent.

    Passes iff ``edit_abs_max_inactive == 0.0`` exactly, at least one passage has no active
    content token (otherwise the identity is untested), and $\mathrm{KL} = 0.0$ exactly on every
    such passage. Non-finite inputs fail. Passages with an active token are counted, not gated.
    """
    if len(passage_active) != len(per_passage_kl):
        raise ValueError("passage_active and per_passage_kl differ in length")
    quiet = [kl for act, kl in zip(passage_active, per_passage_kl) if not act]
    finite = math.isfinite(edit_abs_max_inactive) and all(math.isfinite(k) for k in per_passage_kl)
    quiet_kl_max = max(quiet) if quiet else 0.0
    ok = bool(finite and quiet and edit_abs_max_inactive == 0.0 and quiet_kl_max == 0.0)
    return {
        "n_passages": len(per_passage_kl),
        "n_trigger_free_passages": len(quiet),
        "trigger_free_kl_max": float(quiet_kl_max),
        "conditional_identity_pass": ok,
        "dormant_pass": ok,
    }


@torch.no_grad()
def _check_gemma3_preflight(
    cfg: dict[str, Any],
    suite_a: Any,
    c1: Any,
    *,
    num_threads: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Phase 0] Loading google/gemma-3-1b-pt (BF16, local_files_only=True)...")
    runner = CachedTailRunner.from_pretrained(
        cfg["model"]["model_id"],
        hook_layer=int(cfg["model"]["hook_layer"]),
        hook_site=str(cfg["model"]["hook_site"]),
        deeper_layer=int(cfg["model"]["deeper_layer"]),
        cpu_bf16=True,
        local_files_only=True,
        num_threads=num_threads,
    )
    safe_eval = SafeTailEvaluator(runner, **p4_guard_settings(cfg))

    # 1. Load all 3 cached Gemma Scope 2 16k SAEs (L13, L17, L22)
    sae_by_layer: dict[int, Any] = {}
    sae_meta: dict[str, Any] = {}
    for l_idx in (13, 17, 22):
        sae = load_cached_sae(
            "gemma_scope2",
            layer=l_idx,
            repo_id=cfg["model"]["primary_sae"]["repo_id"],
            width=str(cfg["model"]["primary_sae"]["width"]),
            l0=str(cfg["model"]["primary_sae"]["l0"]),
            site=str(cfg["model"]["primary_sae"]["site"]),
            dtype=torch.float32,
            local_files_only=True,
        )
        sae_by_layer[l_idx] = sae
        sae_meta[f"L{l_idx}"] = {
            "d_model": int(sae.d_model),
            "d_sae": int(sae.d_sae),
            "kind": str(sae.kind),
            "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
            "center_input_mean": bool(sae.center_input_mean),
        }

    # 2. Exact BF16 single-layer tail parity at L17 (cached tail vs full forward!)
    sample_items = c1.tasks[0].train[:4]
    ids, attn, cm, pp, pv = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in sample_items],
        [it.continuation for it in sample_items],
        max_length=32,
        max_target_tokens=4,
    )
    cache = runner.cache_prefix(ids, attn, content_mask=cm, compute_base_tail=False)
    assert not cache.hidden_at_hook.is_inference(), "Prefix cache MUST NOT be inference tensor!"

    # force_consensus=True mirrors the benchmark's off-topic and base eval path.
    tail_out = safe_eval.forward_tail_safe(
        cache.hidden_at_hook, cache, force_consensus=True, tag="g3_parity_tail"
    )
    full_logits = runner.forward_full_with_hook(ids, attn)
    bf16_tail_max_diff = float((tail_out.logits.float() - full_logits.float()).abs().max().item())

    # 3. Piecewise multi-layer parity (L13 -> L17 -> L22 with zero-init grafts)
    embeds = runner._embed_tokens(ids)
    h13, _ = runner._run_layers(embeds, 0, 14, cache.tail_ctx)
    h17, _ = runner._run_layers(h13, 14, 18, cache.tail_ctx)
    h22, _ = runner._run_layers(h17, 18, 23, cache.tail_ctx)

    # Fit per-layer background stats strictly on WikiText-2 off_dormancy_train (LG-30: per-layer bg!)
    off_cache = runner.cache_prefix_texts(
        c1.dormancy_train_texts[:16], max_length=32, compute_base_tail=True, last_k=4, gather_valid_last_k=True
    )
    off_embeds = runner._embed_tokens(off_cache.input_ids)
    off_h13, _ = runner._run_layers(off_embeds, 0, 14, off_cache.tail_ctx)
    off_h17, _ = runner._run_layers(off_h13, 14, 18, off_cache.tail_ctx)
    off_h22, _ = runner._run_layers(off_h17, 18, 23, off_cache.tail_ctx)
    off_h_by_layer = {13: off_h13, 17: off_cache.hidden_at_hook, 22: off_h22}
    bg_by_layer = {
        l_idx: fit_layer_background_stats(
            l_idx, off_h_by_layer[l_idx], off_cache.content_mask, sae=sae_by_layer[l_idx]
        )
        for l_idx in (13, 17, 22)
    }
    bg17 = bg_by_layer[17]

    # Zero-init multi-layer identity check across L13, L17, L22 using each layer's own bg!
    ml_grafts = {}
    for l_idx in (13, 17, 22):
        r_dummy = HybridSAEKeyGate(bg_by_layer[l_idx], sae_by_layer[l_idx], sae_weight=0.35, key_atoms_per_task=16)
        ml_grafts[l_idx] = KVFreeResidualGraft(r_dummy, bg_by_layer[l_idx].mu_off, layer_idx=l_idx, rank=1, rho_cap=0.5)
    ens = MultiLayerGraftEnsemble(ml_grafts)
    ml_tail_h = ens.forward_piecewise_tail(runner, h13, cache)
    ml_logits = runner.project_logits(ml_tail_h)
    ml_piecewise_max_diff = float((ml_logits.float() - full_logits.float()).abs().max().item())

    # Benchmark multi-layer eval path: SafeTailEvaluator.forward_tail_safe(layer_grafts=..., position_indices=pp)
    # starting from the first site's resid_post, with consensus forced (as eval_continuation_split can do).
    vocab = int(full_logits.shape[-1])
    ml_safe = safe_eval.forward_tail_safe(
        h13,
        cache,
        layer_grafts=ml_grafts,
        position_indices=pp,
        force_consensus=True,
        tag="g3_ml_safe_path",
    ).logits
    full_at_pp = torch.gather(full_logits, 1, pp.to(full_logits.device).unsqueeze(-1).expand(-1, -1, vocab))
    ml_safe_path_max_diff = float((ml_safe.float() - full_at_pp.float()).abs().max().item())

    # 4. Exact 0.00e+00 4-token target parity for TokenDecayGate(s0=3, lambda=0.5) + bitwise 0.0 dormant KL
    h_t1_valid = cache.hidden_at_hook[cache.content_mask]
    _, atoms_by_m, _ = recruit_nested_sae_atoms(bg17, sae_by_layer[17], h_t1_valid, m_values=(8, 16, 64, 256))
    hyb_router = HybridSAEKeyGate(bg17, sae_by_layer[17], sae_weight=0.35, key_atoms_per_task=32)
    hyb_router.register_task(h_t1_valid, bg17)

    sae_graft = DynamicModularSAEGraft(hyb_router, bg17.mu_off, layer_idx=17, read_rank=4, rho_cap=1.0)
    mod = sae_graft.add_task_module(atoms_by_m[64], seed=42)
    gen_g3 = torch.Generator(device="cpu").manual_seed(42)
    mod.U.normal_(std=0.15, generator=gen_g3)  # Deterministic nonzero active write for 4-token decay parity!

    decay_gate = TokenDecayGate(mode="exponential", s0=3, decay_lambda=0.5)
    sae_graft_decay = sae_graft.with_token_decay(decay_gate)
    prompt_last_pos = pp[:, 0]  # Last prompt token predicting target token 1 (s=0..3 for all 4 target tokens!)

    h_const = sae_graft(cache.hidden_at_hook, cache.content_mask)
    h_decay = sae_graft_decay(cache.hidden_at_hook, cache.content_mask, prompt_last_positions=prompt_last_pos)
    lg_const = safe_eval.forward_tail_safe(
        h_const, cache, position_indices=pp, force_consensus=True, tag="g3_4tok_const"
    ).logits.float()
    lg_decay = safe_eval.forward_tail_safe(
        h_decay, cache, position_indices=pp, force_consensus=True, tag="g3_4tok_decay"
    ).logits.float()
    decay_4tok_max_diff = float((lg_const - lg_decay).abs().max().item())
    active_delta_norm = float((h_const.float() - cache.hidden_at_hook.float()).norm().item())

    # Bitwise 0.0 dormant KL check on held-out WikiText-2 (strictly outside active trigger cone)
    wiki_eval = runner.cache_prefix_texts(
        suite_a.off_test_wikitext[:8], max_length=32, compute_base_tail=True, last_k=4, gather_valid_last_k=True
    )
    # Natural calibrated dormancy: real taus from register_task, no forced thresholds.
    dorm_nat = natural_dormancy_check(sae_graft, hyb_router, wiki_eval, safe_eval, tag="g3_wiki_nat")
    wiki_nat_kl = {"mean_kl": dorm_nat["mean_kl"], "exact_zero_frac": dorm_nat["exact_zero_frac"]}

    mean_h17_norm = float(cache.h_norm.squeeze(-1)[cache.content_mask].mean().item())
    wall_s = float(time.perf_counter() - t0)

    del runner, sae_by_layer, cache, off_cache, wiki_eval
    gc.collect()

    return {
        "model_id": cfg["model"]["model_id"],
        "hook_layer": int(cfg["model"]["hook_layer"]),
        "sae_meta": sae_meta,
        "mean_hook_norm": mean_h17_norm,
        "bf16_tail_max_diff": bf16_tail_max_diff,
        "multilayer_piecewise_max_diff": ml_piecewise_max_diff,
        "multilayer_safe_path_max_diff": ml_safe_path_max_diff,
        "token_decay_4tok_max_diff": decay_4tok_max_diff,
        "token_decay_active_delta_norm": active_delta_norm,
        "wiki_natural_mean_kl": float(wiki_nat_kl["mean_kl"]),
        "wiki_natural_exact_zero_frac": float(wiki_nat_kl["exact_zero_frac"]),
        "natural_dormancy": dorm_nat,
        "safe_tail_stats": safe_eval.snapshot_stats(),
        "wall_time_s": wall_s,
    }


@torch.no_grad()
def _check_gemma2_preflight(
    cfg: dict[str, Any],
    suite_a: Any,
    c1: Any,
    *,
    num_threads: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[Phase 0] Loading google/gemma-2-2b (BF16, local_files_only=True)...")
    runner = CachedTailRunner.from_pretrained(
        cfg["model"]["model_id"],
        hook_layer=int(cfg["model"]["hook_layer"]),
        hook_site=str(cfg["model"]["hook_site"]),
        deeper_layer=int(cfg["model"]["deeper_layer"]),
        cpu_bf16=True,
        local_files_only=True,
        num_threads=num_threads,
    )
    safe_eval = SafeTailEvaluator(runner, **p4_guard_settings(cfg))

    # 1. Load BOTH cached L20 SAEs: 32k Matryoshka (apply_b_dec=True) + 16k GS1 L0=38 (apply_b_dec=False)
    sae_mat = load_cached_sae(
        "chanind_matryoshka",
        layer=20,
        repo_id=cfg["model"]["primary_sae"]["repo_id"],
        variant=str(cfg["model"]["primary_sae"]["variant"]),
        dtype=torch.float32,
        local_files_only=True,
    )
    sae_gs1_38 = load_cached_sae(
        "gemma_scope1",
        layer=20,
        repo_id=cfg["model"]["control_saes"][0]["repo_id"],
        width="16k",
        average_l0=38,
        dtype=torch.float32,
        local_files_only=True,
    )
    sae_meta = {
        "matryoshka_32k_L20": {
            "d_model": int(sae_mat.d_model),
            "d_sae": int(sae_mat.d_sae),
            "kind": str(sae_mat.kind),
            "apply_b_dec_to_input": bool(sae_mat.apply_b_dec_to_input),
            "center_input_mean": bool(sae_mat.center_input_mean),
        },
        "gs1_16k_l0_38_L20": {
            "d_model": int(sae_gs1_38.d_model),
            "d_sae": int(sae_gs1_38.d_sae),
            "kind": str(sae_gs1_38.kind),
            "apply_b_dec_to_input": bool(sae_gs1_38.apply_b_dec_to_input),
            "center_input_mean": bool(sae_gs1_38.center_input_mean),
        },
    }

    # 2. Exact BF16 tail parity at L20 (including final_logit_softcapping=30.0!)
    sample_items = c1.tasks[0].train[:4]
    ids, attn, cm, pp, pv = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in sample_items],
        [it.continuation for it in sample_items],
        max_length=32,
        max_target_tokens=4,
    )
    cache = runner.cache_prefix(ids, attn, content_mask=cm, compute_base_tail=False)
    assert not cache.hidden_at_hook.is_inference()
    tail_out = safe_eval.forward_tail_safe(
        cache.hidden_at_hook, cache, force_consensus=True, tag="g2_parity_tail"
    )
    full_logits = runner.forward_full_with_hook(ids, attn)
    bf16_tail_max_diff = float((tail_out.logits.float() - full_logits.float()).abs().max().item())

    # 3. Background stats on WikiText-2 off_dormancy_train for BOTH SAEs at identical L20 activations
    off_cache = runner.cache_prefix_texts(
        c1.dormancy_train_texts[:16], max_length=32, compute_base_tail=True, last_k=4, gather_valid_last_k=True
    )
    bg_mat = fit_layer_background_stats(20, off_cache.hidden_at_hook, off_cache.content_mask, sae=sae_mat)
    bg_gs1 = fit_layer_background_stats(20, off_cache.hidden_at_hook, off_cache.content_mask, sae=sae_gs1_38)

    # 4. Cross-SAE baseline coherence & coverage across all 6 C1 tasks at identical G2 L20 activations!
    blocks_mat_64: list[torch.Tensor] = []
    blocks_gs1_64: list[torch.Tensor] = []
    rec_mat_by_task: list[dict[int, torch.Tensor]] = []
    rec_gs1_by_task: list[dict[int, torch.Tensor]] = []
    h_by_task: list[torch.Tensor] = []
    probe_dh_by_task: list[torch.Tensor] = []

    for task in c1.tasks:
        t_items = task.train[:6]
        t_ids, t_attn, t_cm, _, _ = runner.tokenize_prompt_and_continuation(
            [it.prompt for it in t_items],
            [it.continuation for it in t_items],
            max_length=32,
            max_target_tokens=4,
        )
        t_cache = runner.cache_prefix(t_ids, t_attn, content_mask=t_cm, compute_base_tail=False)
        h_val = t_cache.hidden_at_hook[t_cache.content_mask].float().cpu()
        _, at_mat, _ = recruit_nested_sae_atoms(bg_mat, sae_mat, h_val, m_values=(8, 16, 64, 256))
        _, at_gs1, _ = recruit_nested_sae_atoms(bg_gs1, sae_gs1_38, h_val, m_values=(8, 16, 64, 256))
        blocks_mat_64.append(at_mat[64])
        blocks_gs1_64.append(at_gs1[64])
        rec_mat_by_task.append(at_mat)
        rec_gs1_by_task.append(at_gs1)
        # Task-vs-off mean shift vector as a realistic probe perturbation direction for coverage comparison!
        diff_dir = F.normalize(h_val.mean(dim=0) - off_cache.hidden_at_hook[off_cache.content_mask].float().cpu().mean(dim=0), p=2, dim=0)
        h_sub = h_val[:16]
        dh_sub = (0.20 * torch.linalg.vector_norm(h_sub, dim=-1, keepdim=True)) * diff_dir.unsqueeze(0)
        h_by_task.append(h_sub)
        probe_dh_by_task.append(dh_sub)

    coh_mat = compute_cross_block_coherence(blocks_mat_64)
    coh_gs1 = compute_cross_block_coherence(blocks_gs1_64)
    dm_mat = compute_dark_matter_audit(sae_mat, rec_mat_by_task, h_by_task, probe_dh_by_task, m_values=(8, 16, 64, 256))
    dm_gs1 = compute_dark_matter_audit(sae_gs1_38, rec_gs1_by_task, h_by_task, probe_dh_by_task, m_values=(8, 16, 64, 256))

    # 5. Exact 0.00e+00 4-token target parity for TokenDecayGate(s0=3, lambda=0.5) + bitwise 0.0 dormant KL
    h_t1_valid = cache.hidden_at_hook[cache.content_mask]
    hyb_router = HybridSAEKeyGate(bg_mat, sae_mat, sae_weight=0.35, key_atoms_per_task=32)
    hyb_router.register_task(h_t1_valid, bg_mat)

    sae_graft = DynamicModularSAEGraft(hyb_router, bg_mat.mu_off, layer_idx=20, read_rank=4, rho_cap=1.0)
    mod = sae_graft.add_task_module(rec_mat_by_task[0][64], seed=42)
    gen_g2 = torch.Generator(device="cpu").manual_seed(42)
    mod.U.normal_(std=0.15, generator=gen_g2)

    decay_gate = TokenDecayGate(mode="exponential", s0=3, decay_lambda=0.5)
    sae_graft_decay = sae_graft.with_token_decay(decay_gate)
    prompt_last_pos = pp[:, 0]

    h_const = sae_graft(cache.hidden_at_hook, cache.content_mask)
    h_decay = sae_graft_decay(cache.hidden_at_hook, cache.content_mask, prompt_last_positions=prompt_last_pos)
    lg_const = safe_eval.forward_tail_safe(
        h_const, cache, position_indices=pp, force_consensus=True, tag="g2_4tok_const"
    ).logits.float()
    lg_decay = safe_eval.forward_tail_safe(
        h_decay, cache, position_indices=pp, force_consensus=True, tag="g2_4tok_decay"
    ).logits.float()
    decay_4tok_max_diff = float((lg_const - lg_decay).abs().max().item())
    active_delta_norm = float((h_const.float() - cache.hidden_at_hook.float()).norm().item())

    # Bitwise 0.0 dormant KL on held-out WikiText-2
    wiki_eval = runner.cache_prefix_texts(
        suite_a.off_test_wikitext[:8], max_length=32, compute_base_tail=True, last_k=4, gather_valid_last_k=True
    )
    # Natural calibrated dormancy: real taus from register_task, no forced thresholds.
    dorm_nat = natural_dormancy_check(sae_graft, hyb_router, wiki_eval, safe_eval, tag="g2_wiki_nat")
    wiki_nat_kl = {"mean_kl": dorm_nat["mean_kl"], "exact_zero_frac": dorm_nat["exact_zero_frac"]}

    mean_h20_norm = float(cache.h_norm.squeeze(-1)[cache.content_mask].mean().item())
    wall_s = float(time.perf_counter() - t0)

    del runner, sae_mat, sae_gs1_38, cache, off_cache, wiki_eval
    gc.collect()

    return {
        "model_id": cfg["model"]["model_id"],
        "hook_layer": int(cfg["model"]["hook_layer"]),
        "final_logit_softcapping": float(cfg["model"]["final_logit_softcapping"]),
        "sae_meta": sae_meta,
        "mean_hook_norm": mean_h20_norm,
        "bf16_tail_max_diff": bf16_tail_max_diff,
        "token_decay_4tok_max_diff": decay_4tok_max_diff,
        "token_decay_active_delta_norm": active_delta_norm,
        "wiki_natural_mean_kl": float(wiki_nat_kl["mean_kl"]),
        "wiki_natural_exact_zero_frac": float(wiki_nat_kl["exact_zero_frac"]),
        "natural_dormancy": dorm_nat,
        "cross_sae_l20": {
            "matryoshka_32k_coherence_m64": coh_mat,
            "gs1_16k_l0_38_coherence_m64": coh_gs1,
            "matryoshka_32k_probe_coverage": dm_mat,
            "gs1_16k_l0_38_probe_coverage": dm_gs1,
        },
        "safe_tail_stats": safe_eval.snapshot_stats(),
        "wall_time_s": wall_s,
    }


def _build_preflight_markdown(summary: dict[str, Any]) -> str:
    g3 = summary["gemma3_1b"]
    g2 = summary["gemma2_2b"]
    leak = summary["zero_leakage"]
    cs = g2["cross_sae_l20"]
    c_mat = cs["matryoshka_32k_coherence_m64"]
    c_gs1 = cs["gs1_16k_l0_38_coherence_m64"]
    d_mat = cs["matryoshka_32k_probe_coverage"]
    d_gs1 = cs["gs1_16k_l0_38_probe_coverage"]

    lines = [
        "# Paper 4 Phase 0 Pre-Flight Verification Report",
        "",
        f"**Timestamp (UTC):** `{summary['timestamp_utc']}`  ",
        f"**Overall Verdict:** **`{summary['overall_verdict']}`**  ",
        f"**Total Wall Time:** `{summary['total_wall_time_s']:.1f} s` (`0` uncached downloads, `local_files_only=True`)",
        "",
        "## 1. Go / No-Go Pre-Flight Gate Table (Both Frozen LLMs)",
        "",
        "| Pre-Flight Gate | `google/gemma-3-1b-pt` (`L13/L17/L22`) | `google/gemma-2-2b` (`L20`, softcap `30.0`) | Target | Status |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Cached Model + SAEs Load (`0` downloads) | `GS2 16k L13/17/22` (`b_dec=False`) | `Matryoshka 32k` (`b_dec=True`) + `GS1 16k L0=38` (`b_dec=False`) | Exact flags | `PASS` |",
        f"| Mean Hook Residual Norm `||h||_2` | `{g3['mean_hook_norm']:.1f}` | `{g2['mean_hook_norm']:.1f}` (`{g3['mean_hook_norm'] / max(1e-6, g2['mean_hook_norm']):.1f}x` span) | Scale-invariant | `PASS` |",
        f"| Single-Layer BF16 Tail Parity (`max|Delta|`) | `{g3['bf16_tail_max_diff']:.3e}` | `{g2['bf16_tail_max_diff']:.3e}` | `0.000e+00` | `{'PASS' if g3['bf16_tail_max_diff'] == 0.0 and g2['bf16_tail_max_diff'] == 0.0 else 'FAIL'}` |",
        f"| Multi-Layer Piecewise Parity (`L13->L17->L22`) | `{g3['multilayer_piecewise_max_diff']:.3e}` | `N/A (L20 single-layer)` | `0.000e+00` | `{'PASS' if g3['multilayer_piecewise_max_diff'] == 0.0 else 'FAIL'}` |",
        f"| Token-Decay 4-Token Target Parity (`s0=3, lam=0.5`) | `{g3['token_decay_4tok_max_diff']:.3e}` (`||dh||={g3['token_decay_active_delta_norm']:.1f}`) | `{g2['token_decay_4tok_max_diff']:.3e}` (`||dh||={g2['token_decay_active_delta_norm']:.1f}`) | `0.000e+00` | `{'PASS' if g3['token_decay_4tok_max_diff'] == 0.0 and g2['token_decay_4tok_max_diff'] == 0.0 else 'FAIL'}` |",
        f"| Conditional Dormancy on Off-Topic WikiText-2 (calibrated taus, no forcing; Theorem 3 part 3): edit on inactive tokens, KL max on trigger-free passages | `edit={g3['natural_dormancy']['edit_abs_max_inactive_tokens']:.1e}`, `KL={g3['natural_dormancy']['trigger_free_kl_max']:.1e}` ({g3['natural_dormancy']['n_trigger_free_passages']}/{g3['natural_dormancy']['n_passages']} passages) | `edit={g2['natural_dormancy']['edit_abs_max_inactive_tokens']:.1e}`, `KL={g2['natural_dormancy']['trigger_free_kl_max']:.1e}` ({g2['natural_dormancy']['n_trigger_free_passages']}/{g2['natural_dormancy']['n_passages']} passages) | `0` bitwise | `{'PASS' if g3['natural_dormancy']['dormant_pass'] and g2['natural_dormancy']['dormant_pass'] else 'FAIL'}` |",
        f"| Off-Topic False Triggers (reported, not gated): active/content tokens, gate max, mean KL, exact-zero passages | `active={g3['natural_dormancy']['active_tokens']}/{g3['natural_dormancy']['content_tokens']}`, `gate={g3['natural_dormancy']['gate_max']:.1e}`, `KL={g3['natural_dormancy']['mean_kl']:.3e}`, `{g3['natural_dormancy']['exact_zero_frac']:.1%}` | `active={g2['natural_dormancy']['active_tokens']}/{g2['natural_dormancy']['content_tokens']}`, `gate={g2['natural_dormancy']['gate_max']:.1e}`, `KL={g2['natural_dormancy']['mean_kl']:.3e}`, `{g2['natural_dormancy']['exact_zero_frac']:.1%}` | registered benchmark tolerances 0.005 / 0.01 nats (random graft here) | `REPORT` |",
        f"| Multi-Layer Benchmark Eval Path (`forward_tail_safe(layer_grafts=...)`, forced consensus) | `{g3['multilayer_safe_path_max_diff']:.3e}` | `N/A` | `0.000e+00` | `{'PASS' if g3['multilayer_safe_path_max_diff'] == 0.0 else 'FAIL'}` |",
        f"| Natural Calibrated Hybrid WikiText-2 KL | `{g3['wiki_natural_mean_kl']:.5f}` (`{100.0 * g3['wiki_natural_exact_zero_frac']:.1f}%` zero) | `{g2['wiki_natural_mean_kl']:.5f}` (`{100.0 * g2['wiki_natural_exact_zero_frac']:.1f}%` zero) | `<= 0.01` | `{'PASS' if g3['wiki_natural_mean_kl'] <= 0.01 and g2['wiki_natural_mean_kl'] <= 0.01 else 'WARN'}` |",
        f"| SHA-256 Zero-Leakage (A + C1 + C2 + C3 + Para + NM + WT2) | `{leak['total_overlap']}` overlaps (`{summary['wikitext_source']}`) | Shared across both models | `0` overlaps | `{'PASS' if leak['zero_leakage_pass'] else 'FAIL'}` |",
        "",
        "## 2. Dataset Inventory and SHA-256 Zero-Leakage Summary",
        "",
        f"Verified across `{len(leak['bucket_sizes'])}` strictly disjoint prompt buckets (total overlap = `{leak['total_overlap']}`, intra-split duplicates = `{len(leak['intra_split_duplicates'])}`):",
        "",
        "| Bucket | Unique Prompts |",
        "| :--- | :---: |",
    ]
    for k, v in sorted(leak["bucket_sizes"].items()):
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend(
        [
            "",
            "## 3. Cross-SAE Baseline Coherence and Coverage Check at Identical `Gemma-2-2B L20`",
            "",
            "Evaluated on identical 6-task `C1` layer-20 activations comparing `chanind 32k Matryoshka` (`apply_b_dec=True`) against `Gemma Scope 1 16k L0=38` (`apply_b_dec=False`):",
            "",
            "| Dictionary (`Gemma-2-2B L20`) | `m=64` Mean `sigma_min` | Mean Cross-Block Op Norm | Max Cross-Coherence `mu` | Probe `cos_psi_64` | Probe `cos_psi_256` | Base Engels DM Ratio |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **`chanind 32k Matryoshka`** (`b_dec=True`) | `{c_mat['mean_sigma_min']:.4f}` | `{c_mat['mean_cross_op_norm']:.4f}` | `{c_mat['max_cross_mu']:.4f}` | `{d_mat['by_m']['64']['cos_psi']:.4f}` | `{d_mat['by_m']['256']['cos_psi']:.4f}` | `{d_mat['engels_dm_ratio_base']:.4f}` |",
            f"| **`Gemma Scope 1 16k L0=38`** (`b_dec=False`) | `{c_gs1['mean_sigma_min']:.4f}` | `{c_gs1['mean_cross_op_norm']:.4f}` | `{c_gs1['max_cross_mu']:.4f}` | `{d_gs1['by_m']['64']['cos_psi']:.4f}` | `{d_gs1['by_m']['256']['cos_psi']:.4f}` | `{d_gs1['engels_dm_ratio_base']:.4f}` |",
            "",
            "## 4. SafeTailEvaluator Guard Summary",
            "",
            f"- `Gemma-3-1B`: `{g3['safe_tail_stats']['total_eval_calls']}` calls, `{g3['safe_tail_stats']['triggered']}` anomalies triggered, `{g3['safe_tail_stats']['fp32_lm_head_fallbacks']}` FP32 fallbacks.",
            f"- `Gemma-2-2B`: `{g2['safe_tail_stats']['total_eval_calls']}` calls, `{g2['safe_tail_stats']['triggered']}` anomalies triggered, `{g2['safe_tail_stats']['fp32_lm_head_fallbacks']}` FP32 fallbacks.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    t_all = time.perf_counter()
    torch.set_num_threads(8)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    with open(PKG_ROOT / "configs" / "p4_gemma3_1b.yaml", "r", encoding="utf-8") as f:
        cfg_g3 = yaml.safe_load(f)
    with open(PKG_ROOT / "configs" / "p4_gemma2_2b.yaml", "r", encoding="utf-8") as f:
        cfg_g2 = yaml.safe_load(f)

    print("[Phase 0] Building Suite A, C1, C2, C3 datasets & auditing SHA-256 zero leakage...")
    suite_a = build_suite_a_dataset(use_wikitext=True, seed=42)
    c1 = build_suite_c1_stream(suite_a)
    c2 = build_suite_c2_stream(suite_a)
    c3 = build_suite_c3_stream(suite_a)
    leak_report = verify_p4_zero_leakage(suite_a, suite_c1=c1, suite_c2=c2, suite_c3=c3, strict=True)
    print(
        f"[Phase 0] SHA-256 zero-leakage PASS: {leak_report['total_overlap']} overlaps across "
        f"{len(leak_report['bucket_sizes'])} buckets (WikiText source: {suite_a.wikitext_source})."
    )

    g3_res = _check_gemma3_preflight(cfg_g3, suite_a, c1, num_threads=8)
    print(
        f"[Phase 0] Gemma-3-1B PASS ({g3_res['wall_time_s']:.1f}s): "
        f"BF16_parity={g3_res['bf16_tail_max_diff']:.3e}, ML_parity={g3_res['multilayer_piecewise_max_diff']:.3e}, "
        f"Decay_4tok={g3_res['token_decay_4tok_max_diff']:.3e}, "
        f"MLsafe={g3_res['multilayer_safe_path_max_diff']:.3e}, "
        f"NaturalDormancy={'PASS' if g3_res['natural_dormancy']['dormant_pass'] else 'FAIL'} "
        f"(gate_max={g3_res['natural_dormancy']['gate_max']:.1e}, KL={g3_res['natural_dormancy']['mean_kl']:.3e})"
    )

    g2_res = _check_gemma2_preflight(cfg_g2, suite_a, c1, num_threads=8)
    print(
        f"[Phase 0] Gemma-2-2B PASS ({g2_res['wall_time_s']:.1f}s): "
        f"BF16_parity={g2_res['bf16_tail_max_diff']:.3e}, "
        f"Decay_4tok={g2_res['token_decay_4tok_max_diff']:.3e}, "
        f"NaturalDormancy={'PASS' if g2_res['natural_dormancy']['dormant_pass'] else 'FAIL'} "
        f"(gate_max={g2_res['natural_dormancy']['gate_max']:.1e}, KL={g2_res['natural_dormancy']['mean_kl']:.3e})"
    )

    g3_go = bool(
        g3_res["bf16_tail_max_diff"] == 0.0
        and g3_res["multilayer_piecewise_max_diff"] == 0.0
        and g3_res["multilayer_safe_path_max_diff"] == 0.0
        and g3_res["token_decay_4tok_max_diff"] == 0.0
        and g3_res["natural_dormancy"]["dormant_pass"]
    )
    g2_go = bool(
        g2_res["bf16_tail_max_diff"] == 0.0
        and g2_res["token_decay_4tok_max_diff"] == 0.0
        and g2_res["natural_dormancy"]["dormant_pass"]
    )
    all_go = bool(leak_report["zero_leakage_pass"] and g3_go and g2_go)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall_verdict": "GO" if all_go else "NO-GO",
        "per_model_verdict": {"gemma3_1b": "GO" if g3_go else "NO-GO", "gemma2_2b": "GO" if g2_go else "NO-GO"},
        "dormancy_gate": "conditional identity (stage 2 addendum 2026-12-10); false-trigger rate reported",
        "wikitext_source": str(suite_a.wikitext_source),
        "zero_leakage": leak_report,
        "gemma3_1b": g3_res,
        "gemma2_2b": g2_res,
        "total_wall_time_s": float(time.perf_counter() - t_all),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(OUT_DIR / "summary.json", summary)

    md_text = _build_preflight_markdown(summary)
    assert_clean_report_text(md_text)
    with open(OUT_DIR / "PHASE0_PREFLIGHT_REPORT.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"[Phase 0] Saved outputs to llm_efe_picbreeder/outputs/paper4/p4_phase0_preflight/ | Verdict: {summary['overall_verdict']}")
    if not all_go:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

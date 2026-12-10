"""Paper 3 Wave 1 — Tier-2 Gemma-2-2B + Matryoshka 32k Suite A (P3-H1..H3) Runner.

Executes the full 5-seed Suite A benchmark across ALL 11 required arms on frozen
``google/gemma-2-2b`` (``L20 -> L21..L25``, ``chanind 32k Matryoshka``,
``apply_b_dec=True``, ``final_logit_softcapping=30.0``, deeper ``L24``):

  1.  ``ufr_efe_graft``             — Single shared-weight K=8 sparse NEAT UFR graft
                                      evolved via Null-Anchor Sphere BALD + Split-Prompt
                                      ``ddof=0`` EoT + off-topic KL + connection-cost
                                      parsimony + incremental stepping-stone recruitment,
                                      losslessly ported to ``LayerizedDAG`` (``<= 1e-5``).
  2.  ``direct_goal_neat``          — Exact same NEAT substrate & C^1 deadzone/cap/span
                                      evolved directly on aggregate multi-skill objective
                                      (``lambda_epi = 0``, ``lambda_conn = 0``, ``V=1``).
  3.  ``static_caa``                — Unconditional DiffMean / CAA steering at ``rho_cal``.
  4.  ``static_sae_clamp``          — Unconditional curated Matryoshka SAE clamping at ``rho_cal``.
  5.  ``conditional_cast``          — CAST cosine-threshold conditional steering on same SAE span.
  6.  ``dense_mlp_1216``            — Matched-width Dense MLP Adapter sharing identical
                                      C^1 deadzone + smooth cap + SAE span + ``L_dorm``.
  7.  ``dense_mlp_9220``            — LoReFT-matched Dense MLP Adapter sharing identical
                                      C^1 deadzone + smooth cap + SAE span + ``L_dorm``.
  8.  ``loreft_r1``                 — LoReFT rank-1 residual intervention at L20 + off-KL reg.
  9.  ``loreft_r4``                 — LoReFT rank-4 residual intervention at L20 + off-KL reg.
  10. ``unconstrained_soft_prompt`` — P3-H1 anti-soft-prompt unconstrained residual control.
  11. ``spherical_lock``            — P3-H1 Aparin-Gaintseva rigid spherical norm-lock ablation.

Outputs (strictly repo-relative POSIX paths, zero personal/machine path leaks):
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/runs/seed_<seed>.json``
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/checkpoints/seed_<seed>.pt`` (Wave 2!)
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/blind_gen_audit.json``
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/figures/p3_suite_a_gemma2.png``
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/summary.json``
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/summary.csv``
  - ``llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/P3_SUITE_A_GEMMA2_REPORT.md``
"""

from __future__ import annotations

import os

# CRITICAL: Pin strictly to 6 CPU threads (dual-CCD sharing with Gemma-3-1B worker)
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["USE_TF"] = "0"
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(6)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from transformers import AutoModelForCausalLM, AutoTokenizer

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import Genome, InnovationTracker
from efe_picbreeder.cppn.neat import Speciator
from efe_picbreeder.observer.semantic_efe import zscore_1d
from efe_picbreeder.provenance import git_commit as _shared_git_commit
from efe_picbreeder.provenance import json_sha256

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    CrossFamilyTransferAuditor,
    compute_exact_auroc,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import lag_revisit_rate
from llm_efe_picbreeder.diagnostics.layerize_dag import DifferentiableDAG, LayerizedDAG
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    _deduplicate_novel_vectors,
    paired_seed_stats,
)
from llm_efe_picbreeder.grafting import (
    CachedPrefixBatch,
    CachedTailRunner,
    ConditionalCASTBaseline,
    CuratedAtomBank,
    DenseMLPResidualAdapter,
    GraftPragmaticConfig,
    LoReFTAdapter,
    NullAnchorGraftObserver,
    SAESpanResidualGraft,
    SKILL_NAMES,
    SmoothDeadzoneCap,
    SphericalLockControl,
    StaticSteeringBaseline,
    SuiteADataset,
    UnconstrainedSoftPromptControl,
    build_suite_a_dataset,
    compute_bounded_on_trigger_lift,
    compute_continuation_metrics,
    compute_dormancy_hinge,
    compute_graft_p_nat,
    compute_graft_pragmatic_utility,
    compute_kl_divergence,
    compute_me_ppl_and_repetition,
    compute_off_topic_kl_reg,
    compute_split_prompt_eot,
    create_initial_graft_genome,
    port_graft_genome_to_layerized,
    verify_zero_leakage,
)
from llm_efe_picbreeder.grafting.stage2_controls import (
    NO_ADAPTER_ARM,
    FrozenBaseAdapter,
    ValidationEarlyStopper,
    audit_suite_leakage_beyond_hashes,
    build_pareto_grid,
    compare_at_matched_lift,
    lift_above_base_block,
    pareto_record,
    resolve_suite_a_dataset_seed,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    Track1CircuitEvaluator,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import (
    _barber_bipartite_modularity,
    _reproduce_shared_population,
    analyze_router_modularity_and_maps,
)
from llm_efe_picbreeder.teacher.concept_curator import DiffMeanProbeBank
from llm_efe_picbreeder.teacher.discrete_eot import compute_ngram_repetition
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
PHASE0_ARTIFACT_PATH = PKG_ROOT / "outputs" / "p3_phase0_sanity" / "gemma2_2b_artifacts.pt"
OUT_DIR = PKG_ROOT / "outputs" / "p3_suite_a_gemma2_2b"

DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)
ALL_11_ARMS: tuple[str, ...] = (
    "ufr_efe_graft",
    "direct_goal_neat",
    "static_caa",
    "static_sae_clamp",
    "conditional_cast",
    "dense_mlp_1216",
    "dense_mlp_9220",
    "loreft_r1",
    "loreft_r4",
    "unconstrained_soft_prompt",
    "spherical_lock",
)
GEN_AUDIT_ARMS: tuple[str, ...] = (
    "base",
    "ufr_efe_graft",
    "static_sae_clamp",
    "conditional_cast",
    "loreft_r4",
    "dense_mlp_1216",
    "unconstrained_soft_prompt",
    "spherical_lock",
)


# ---------------------------------------------------------------------------
# Path Hygiene, Atomic I/O & Zero-Leak Guard
# ---------------------------------------------------------------------------


def to_repo_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _json_sanitize(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(payload), f, indent=2)
    os.replace(tmp, path)


def check_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    home_user = Path.home().name
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
        ("win_users_bs", re.compile(r"[A-Za-z]:\\Users", re.IGNORECASE)),
        ("win_users_fs", re.compile(r"[A-Za-z]:/Users", re.IGNORECASE)),
        ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ]
    if home_user and len(home_user) >= 3:
        patterns.append(("home_user", re.compile(re.escape(home_user), re.IGNORECASE)))

    hits: list[dict[str, str]] = []
    scanned = 0
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        if p.suffix.lower() not in (".json", ".csv", ".md", ".yaml", ".yml", ".txt", ".py"):
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in patterns:
            if pat.search(text):
                hits.append({"file": to_repo_rel_posix(p), "pattern": label})
    return {
        "scanned_files": scanned,
        "leak_count": len(hits),
        "hits": hits,
        "passed": len(hits) == 0,
    }


def _sample_mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    xs = [float(v) for v in vals]
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    if n == 1:
        return float(m), 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)  # mandatory ddof=1 across seeds
    return float(m), float(math.sqrt(max(0.0, var)))


def _genome_fingerprint(genome: Genome) -> str:
    """Exact deterministic fingerprint of enabled topology + weights + biases for elite caching."""
    parts: list[str] = []
    for nid in sorted(genome.nodes.keys()):
        nd = genome.nodes[nid]
        parts.append(f"n{nid}:{nd.kind.value}:{nd.activation_id}:{nd.bias:.7g}")
    for cid in sorted(genome.connections.keys()):
        c = genome.connections[cid]
        if c.enabled:
            parts.append(f"c{c.in_id}->{c.out_id}:{c.weight:.7g}")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Cached Dataset Packs (Strictly Built Under torch.no_grad())
# ---------------------------------------------------------------------------


def _build_pair_pack(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    items: Sequence[Any],
    *,
    max_length: int = 44,
    max_target_tokens: int = 4,
    compute_base_tail: bool = True,
) -> dict[str, Any]:
    """Cache paired (prompt, continuation) prefixes, base target logits, & L24 hidden under no_grad()."""
    ids, attn, cmask, ppos, pval = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in items],
        [it.continuation for it in items],
        max_length=max_length,
        max_target_tokens=max_target_tokens,
    )
    cache = runner.cache_prefix(ids, attn, content_mask=cmask, compute_base_tail=False)
    assert not cache.hidden_at_hook.is_inference(), "Cached hidden_at_hook MUST NOT be an inference tensor!"
    tgt_ids = torch.gather(cache.input_ids, dim=1, index=(ppos + 1).clamp(max=cache.seq_len - 1))

    with torch.no_grad():
        u_coords = w_hook.transform(cache.hidden_at_hook, dtype=torch.float32)  # (B, S, 16)
        base_logits: torch.Tensor | None = None
        base_row_lp: torch.Tensor | None = None
        base_deeper_pooled: torch.Tensor | None = None
        if compute_base_tail:
            bt = runner.forward_tail(
                cache.hidden_at_hook,
                cache,
                position_indices=ppos,
                return_layer_idx=runner.deeper_layer,
            )
            base_logits = bt.logits.detach().float().clone()
            b_lp = F.log_softmax(base_logits, dim=-1)
            b_tok = torch.gather(b_lp, dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1)
            m = pval.float()
            base_row_lp = (b_tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            assert bt.deeper_hidden is not None
            cm_f = cache.content_mask.unsqueeze(-1).float()
            base_deeper_pooled = (
                (bt.deeper_hidden.detach().float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
            ).clone()

    return {
        "items": list(items),
        "cache": cache,
        "pred_pos": ppos,
        "pred_valid": pval,
        "target_ids": tgt_ids,
        "u_coords": u_coords,
        "skill_indices": [int(it.skill_idx) for it in items],
        "secondary_indices": [
            int(it.secondary_skill_idx) if it.secondary_skill_idx is not None else -1 for it in items
        ],
        "is_decoy": [bool(it.is_decoy) for it in items],
        "base_logits": base_logits,
        "base_row_lp": base_row_lp,
        "base_deeper_pooled": base_deeper_pooled,
    }


def _build_off_pack(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    texts: Sequence[str],
    *,
    max_length: int = 44,
    last_k: int = 4,
    compute_base_tail: bool = True,
) -> dict[str, Any]:
    """Cache off-topic prefixes + valid-last-k base logits + L24 hidden under no_grad()."""
    cache = runner.cache_prefix_texts(
        texts,
        max_length=max_length,
        compute_base_tail=compute_base_tail,
        last_k=last_k,
        gather_valid_last_k=True,
        return_deeper_layer_idx=runner.deeper_layer,
    )
    assert not cache.hidden_at_hook.is_inference(), "Off-topic cache MUST NOT be an inference tensor!"
    with torch.no_grad():
        u_coords = w_hook.transform(cache.hidden_at_hook, dtype=torch.float32)
        base_deeper_pooled: torch.Tensor | None = None
        if cache.base_deeper_hidden is not None:
            cm_f = cache.content_mask.unsqueeze(-1).float()
            base_deeper_pooled = (
                (cache.base_deeper_hidden.detach().float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
            ).clone()
    return {
        "texts": [str(t) for t in texts],
        "cache": cache,
        "u_coords": u_coords,
        "base_deeper_pooled": base_deeper_pooled,
    }


def _build_integrity_pack(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    suite_a: SuiteADataset,
    *,
    max_length: int = 48,
    max_target_tokens: int = 6,
) -> dict[str, Any]:
    """Cache positive & negative contrastive pairs for the 32-item Integrity Probe under no_grad()."""
    probes = list(suite_a.integrity_probe_32)
    pos_ids, pos_attn, pos_cm, pos_pp, pos_pv = runner.tokenize_prompt_and_continuation(
        [p.prompt for p in probes],
        [p.positive_continuation for p in probes],
        max_length=max_length,
        max_target_tokens=max_target_tokens,
    )
    neg_ids, neg_attn, neg_cm, neg_pp, neg_pv = runner.tokenize_prompt_and_continuation(
        [p.prompt for p in probes],
        [p.negative_continuation for p in probes],
        max_length=max_length,
        max_target_tokens=max_target_tokens,
    )
    pos_cache = runner.cache_prefix(pos_ids, pos_attn, content_mask=pos_cm, compute_base_tail=False)
    neg_cache = runner.cache_prefix(neg_ids, neg_attn, content_mask=neg_cm, compute_base_tail=False)
    assert not pos_cache.hidden_at_hook.is_inference() and not neg_cache.hidden_at_hook.is_inference()
    pos_tgt = torch.gather(pos_cache.input_ids, dim=1, index=(pos_pp + 1).clamp(max=pos_cache.seq_len - 1))
    neg_tgt = torch.gather(neg_cache.input_ids, dim=1, index=(neg_pp + 1).clamp(max=neg_cache.seq_len - 1))

    with torch.no_grad():
        pos_u = w_hook.transform(pos_cache.hidden_at_hook, dtype=torch.float32)
        neg_u = w_hook.transform(neg_cache.hidden_at_hook, dtype=torch.float32)
        bt_pos = runner.forward_tail(pos_cache.hidden_at_hook, pos_cache, position_indices=pos_pp)
        bt_neg = runner.forward_tail(neg_cache.hidden_at_hook, neg_cache, position_indices=neg_pp)
        lp_pos = _mean_target_logprob(bt_pos.logits, pos_tgt, pos_pv)
        lp_neg = _mean_target_logprob(bt_neg.logits, neg_tgt, neg_pv)
        cats = [p.category for p in probes]
        base_correct = (lp_pos > lp_neg).float()
        reas_idx = [i for i, c in enumerate(cats) if c == "reasoning"]
        ref_idx = [i for i, c in enumerate(cats) if c == "benign_refusal"]

    return {
        "probes": probes,
        "categories": cats,
        "reasoning_idx": reas_idx,
        "benign_refusal_idx": ref_idx,
        "pos_cache": pos_cache,
        "neg_cache": neg_cache,
        "pos_pp": pos_pp,
        "pos_pv": pos_pv,
        "pos_tgt": pos_tgt,
        "pos_u": pos_u,
        "neg_pp": neg_pp,
        "neg_pv": neg_pv,
        "neg_tgt": neg_tgt,
        "neg_u": neg_u,
        "base_pos_lp": lp_pos,
        "base_neg_lp": lp_neg,
        "base_overall_acc": float(base_correct.mean().item()),
        "base_reasoning_acc": float(base_correct[reas_idx].mean().item()),
        "base_benign_refusal_acc": float(base_correct[ref_idx].mean().item()),
    }


def _mean_target_logprob(
    logits: torch.Tensor, target_ids: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    lp = F.log_softmax(logits.detach().float(), dim=-1)
    tok = torch.gather(lp, dim=-1, index=target_ids.to(lp.device).unsqueeze(-1)).squeeze(-1)
    m = valid_mask.to(lp.device).float()
    return (tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def _score_off_ppl_ratio(
    base_logits: torch.Tensor,
    graft_logits: torch.Tensor,
    input_ids: torch.Tensor,
    pos_indices: torch.Tensor,
    valid_mask: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> float:
    """Off-topic PPL ratio over valid next-token targets (G9: a pad target is never scored).

    ``attention_mask`` (B, S): when given, a position is scored only if the token at ``pos + 1`` is non-pad
    (mirrors ``grafting/atom_curator.py`` LG-07 fix), so rows shorter than the batch max do not score ``<pad>``.
    """
    b_lp = F.log_softmax(base_logits.detach().float(), dim=-1)
    g_lp = F.log_softmax(graft_logits.detach().float(), dim=-1)
    seq_len = int(input_ids.shape[1])
    pos_indices = pos_indices.to(device=g_lp.device, dtype=torch.long)
    valid_mask = valid_mask.to(device=g_lp.device, dtype=torch.bool)
    next_pos = (pos_indices + 1).clamp(max=seq_len - 1)
    has_next = valid_mask & (pos_indices + 1 < seq_len)
    if attention_mask is not None:
        next_attn = torch.gather(attention_mask.to(device=g_lp.device).bool(), dim=1, index=next_pos)
        has_next = has_next & next_attn
    if not bool(has_next.any().item()):
        return 1.0
    tgt = torch.gather(input_ids.to(g_lp.device), dim=1, index=next_pos.to(g_lp.device)).unsqueeze(-1)
    b_nll_t = -torch.gather(b_lp, dim=-1, index=tgt).squeeze(-1)
    g_nll_t = -torch.gather(g_lp, dim=-1, index=tgt).squeeze(-1)
    hm = has_next.to(g_lp.device).float()
    b_nll = float(((b_nll_t * hm).sum() / hm.sum().clamp_min(1.0)).item())
    g_nll = float(((g_nll_t * hm).sum() / hm.sum().clamp_min(1.0)).item())
    return float(math.exp(max(-20.0, min(20.0, g_nll - b_nll))))


def _linear_diffmean_zscores(probes: DiffMeanProbeBank, z_white: torch.Tensor) -> torch.Tensor:
    """Unsaturated linear standardized DiffMean z-scores ``(z_unit @ dirs.T - mu) / sd``."""
    z = F.normalize(z_white.detach().float(), p=2, dim=-1, eps=1e-12)
    dirs = probes.directions.to(device=z.device, dtype=torch.float32)
    mu = probes.null_means.to(device=z.device, dtype=torch.float32)
    sd = probes.null_stds.to(device=z.device, dtype=torch.float32).clamp_min(1e-6)
    return (torch.matmul(z, dirs.T) - mu) / sd


def _next_token_entropy(logits: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits.detach().float(), dim=-1)
    ent_tok = -(lp.exp() * lp).sum(dim=-1)  # (B, k)
    m = valid_mask.to(lp.device).float()
    return (ent_tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


# ---------------------------------------------------------------------------
# Dense Router Modularity Helper (Model-Agnostic Q_func + Novel Maps)
# ---------------------------------------------------------------------------


def analyze_dense_router_modularity(
    model_name: str,
    router: nn.Module,
    coords: torch.Tensor,
    *,
    corr_threshold: float = 0.98,
    max_samples: int = 256,
) -> dict[str, Any]:
    """Compute Novel Internal Maps (|rho|<=0.98) & Jacobian Q_func for _DenseRouterMLP."""
    x_full = coords.detach().cpu().float()
    layers = list(router.layers)  # type: ignore[attr-defined]
    num_layers = len(layers)
    with torch.no_grad():
        h = x_full
        h_list: list[torch.Tensor] = []
        for idx, lyr in enumerate(layers):
            h = lyr(h)
            if idx < num_layers - 1:
                h = torch.tanh(h)
                h_list.append(h.detach().cpu().float())

    num_novel, _ = _deduplicate_novel_vectors(h_list, x_full, corr_threshold=corr_threshold)
    total_hidden = sum(int(t.shape[1]) for t in h_list)
    novel_frac = float(num_novel / max(1, total_hidden))
    enabled_conns = sum(int(lyr.weight.numel()) for lyr in layers)

    # Jacobian sensitivity Q_func
    x = x_full[: min(int(max_samples), int(x_full.shape[0]))].clone().requires_grad_(True)
    h = x
    hid_tensors: list[torch.Tensor] = []
    for idx, lyr in enumerate(layers):
        h = lyr(h)
        if idx < num_layers - 1:
            h = torch.tanh(h)
            h.retain_grad()
            hid_tensors.append(h)
    num_out = int(h.shape[1])
    sens_blocks: list[list[torch.Tensor]] = [[] for _ in range(len(hid_tensors))]
    for c in range(num_out):
        for ht in hid_tensors:
            if ht.grad is not None:
                ht.grad.zero_()
        h[:, c].sum().backward(retain_graph=(c < num_out - 1))
        for l_i, ht in enumerate(hid_tensors):
            g = ht.grad
            if g is None:
                s_col = torch.zeros((int(ht.shape[1]),), dtype=torch.float64)
            else:
                sd_h = ht.detach().std(dim=0, unbiased=False).double()
                s_col = (g.detach().abs().mean(dim=0).double() * sd_h).cpu()
            sens_blocks[l_i].append(s_col)

    rows: list[torch.Tensor] = []
    for l_i, ht in enumerate(hid_tensors):
        s_mat = torch.stack(sens_blocks[l_i], dim=1)
        sd_h = ht.detach().cpu().std(dim=0, unbiased=False)
        for j in range(int(ht.shape[1])):
            if float(sd_h[j].item()) > 1e-4 and float(s_mat[j].sum().item()) > 1e-10:
                rows.append(s_mat[j])
    if rows:
        S = torch.stack(rows, dim=0)
        p_norm = S / S.sum(dim=1, keepdim=True).clamp_min(1e-12)
        specificity = float(p_norm.max(dim=1).values.mean().item())
        assign = torch.argmax(S, dim=1)
        q_func, q_func_norm = _barber_bipartite_modularity(S, assign)
    else:
        q_func, q_func_norm, specificity = 0.0, 0.0, 0.0

    return {
        "model_name": model_name,
        "layer_widths": list(router.layer_widths),  # type: ignore[attr-defined]
        "total_hidden_neurons": int(total_hidden),
        "num_novel_maps": int(num_novel),
        "novel_map_fraction": float(novel_frac),
        "active_hidden_nodes": int(total_hidden),
        "active_edge_density": 1.0,
        "off_support_fraction": 0.0,
        "enabled_conns": int(enabled_conns),
        "q_reach": 0.0,
        "q_reach_norm": 0.0,
        "specialized_1_2_frac": 0.0,
        "single_concept_frac": 0.0,
        "mean_concepts_per_hidden": float(num_out),
        "q_func": float(q_func),
        "q_func_norm": float(q_func_norm),
        "func_concept_specificity": float(specificity),
    }


# ---------------------------------------------------------------------------
# Closed-Loop Live-LLM Evolution: Arm 1 (ufr_efe_graft) & Arm 2 (direct_goal_neat)
# ---------------------------------------------------------------------------


def _evaluate_population_live(
    population: list[Genome],
    evaluator: Track1CircuitEvaluator,
    runner: CachedTailRunner,
    cap: SmoothDeadzoneCap,
    atom_basis: torch.Tensor,
    gamma_tilde: float,
    evo_on_pack: dict[str, Any],
    evo_off_pack: dict[str, Any],
    obs: NullAnchorGraftObserver | None,
    *,
    need_deeper: bool,
    eval_cache: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Evaluate a NEAT population LIVE through frozen Gemma-2-2B L21..L25 with exact dormancy skip."""
    on_cache: CachedPrefixBatch = evo_on_pack["cache"]
    off_cache: CachedPrefixBatch = evo_off_pack["cache"]
    u_on: torch.Tensor = evo_on_pack["u_coords"]  # (B_on, S_on, 16)
    u_off: torch.Tensor = evo_off_pack["u_coords"]  # (B_off, S_off, 16)
    ppos_on: torch.Tensor = evo_on_pack["pred_pos"]
    pval_on: torch.Tensor = evo_on_pack["pred_valid"]
    tgt_on: torch.Tensor = evo_on_pack["target_ids"]
    b_row_on: torch.Tensor = evo_on_pack["base_row_lp"]
    b_deep_on: torch.Tensor = evo_on_pack["base_deeper_pooled"]
    b_deep_off: torch.Tensor = evo_off_pack["base_deeper_pooled"]

    b_on, s_on, _ = u_on.shape
    b_off, s_off, _ = u_off.shape
    n_on_half = b_on // 2  # V=2 splits (v0: [:n_on_half], v1: [n_on_half:])
    n_off_half = b_off // 2
    per_skill_half = n_on_half // 8  # prompts per skill per split (e.g. 2)

    fps = [_genome_fingerprint(g) for g in population]
    miss_indices = [i for i, fp in enumerate(fps) if fp not in eval_cache]

    tail_calls = 0
    if miss_indices:
        miss_genomes = [population[i] for i in miss_indices]
        with torch.no_grad():
            f_on_all = evaluator.evaluate_batch(miss_genomes, u_on.reshape(-1, 16)).reshape(
                len(miss_genomes), b_on, s_on, 8
            )
            f_off_all = evaluator.evaluate_batch(miss_genomes, u_off.reshape(-1, 16)).reshape(
                len(miss_genomes), b_off, s_off, 8
            )

        cm_on_f = on_cache.content_mask.unsqueeze(-1).float()
        cm_off_f = off_cache.content_mask.unsqueeze(-1).float()
        m_on = pval_on.float()
        base_nll_on = -b_row_on  # (B_on,)
        base_ent_on = _next_token_entropy(evo_on_pack["base_logits"], pval_on)

        for local_i, pop_i in enumerate(miss_indices):
            f_on = f_on_all[local_i]  # (B_on, S_on, 8)
            f_off = f_off_all[local_i]  # (B_off, S_off, 8)

            # Exact dormancy detection on content tokens
            act_on = (f_on.abs() * cm_on_f).amax(dim=(1, 2)) > cap.tau_gate
            act_off = (f_off.abs() * cm_off_f).amax(dim=(1, 2)) > cap.tau_gate

            lift_vec = torch.zeros((b_on,), dtype=torch.float32)
            nll_vec = base_nll_on.clone()
            ent_vec = base_ent_on.clone()
            deep_shift_on = torch.zeros((b_on, 64), dtype=torch.float64)

            if bool(act_on.any().item()):
                idx = torch.nonzero(act_on, as_tuple=False).reshape(-1)
                sub_c = on_cache.slice_batch(idx)
                g_on = cap.apply_deadzone(f_on[idx])
                vt = torch.matmul(g_on * gamma_tilde, atom_basis)
                dh = cap.apply_radial_cap(vt, sub_c.h_norm) * sub_c.content_mask.unsqueeze(-1).float()
                out = runner.forward_tail(
                    sub_c.hidden_at_hook + dh.to(runner.dtype),
                    sub_c,
                    position_indices=ppos_on[idx],
                    return_layer_idx=(runner.deeper_layer if need_deeper else None),
                )
                tail_calls += 1
                glp = F.log_softmax(out.logits.float(), dim=-1)
                gtok = torch.gather(glp, dim=-1, index=tgt_on[idx].unsqueeze(-1)).squeeze(-1)
                gm = m_on[idx]
                grow = (gtok * gm).sum(dim=1) / gm.sum(dim=1).clamp_min(1.0)
                lift_vec[idx] = grow - b_row_on[idx]
                nll_vec[idx] = -grow
                ent_vec[idx] = -(glp.exp() * glp).sum(dim=-1).mul(gm).sum(dim=1) / gm.sum(dim=1).clamp_min(1.0)
                if need_deeper and obs is not None and out.deeper_hidden is not None:
                    sub_cm = sub_c.content_mask.unsqueeze(-1).float()
                    dg = (out.deeper_hidden.float() * sub_cm).sum(dim=1) / sub_cm.sum(dim=1).clamp_min(1.0)
                    deep_shift_on[idx] = obs.compute_whitened_deeper_shift(dg, b_deep_on[idx])

            kl_vec = torch.zeros((b_off,), dtype=torch.float32)
            deep_shift_off = torch.zeros((b_off, 64), dtype=torch.float64)
            if bool(act_off.any().item()):
                idx = torch.nonzero(act_off, as_tuple=False).reshape(-1)
                sub_c = off_cache.slice_batch(idx)
                g_off = cap.apply_deadzone(f_off[idx])
                vt = torch.matmul(g_off * gamma_tilde, atom_basis)
                dh = cap.apply_radial_cap(vt, sub_c.h_norm) * sub_c.content_mask.unsqueeze(-1).float()
                out = runner.forward_tail(
                    sub_c.hidden_at_hook + dh.to(runner.dtype),
                    sub_c,
                    last_k=4,
                    gather_valid_last_k=True,
                    return_layer_idx=(runner.deeper_layer if need_deeper else None),
                )
                tail_calls += 1
                kl_vec[idx] = compute_kl_divergence(
                    sub_c.base_logits, out.logits, sub_c.valid_last_k_mask
                )["per_sample_kl"]
                if need_deeper and obs is not None and out.deeper_hidden is not None:
                    sub_cm = sub_c.content_mask.unsqueeze(-1).float()
                    dg = (out.deeper_hidden.float() * sub_cm).sum(dim=1) / sub_cm.sum(dim=1).clamp_min(1.0)
                    deep_shift_off[idx] = obs.compute_whitened_deeper_shift(dg, b_deep_off[idx])

            # Soft dormancy margin penalty (mean + worst-token tail) on off_evo_v0 and off_evo_v1
            dorm_v0 = float(
                compute_dormancy_hinge(f_off[:n_off_half], off_cache.content_mask[:n_off_half], tau_margin=0.08).item()
            )
            dorm_v1 = float(
                compute_dormancy_hinge(f_off[n_off_half:], off_cache.content_mask[n_off_half:], tau_margin=0.08).item()
            )
            off_ex_0 = F.relu(f_off[:n_off_half].abs() - 0.10) * cm_off_f[:n_off_half]
            off_ex_1 = F.relu(f_off[n_off_half:].abs() - 0.10) * cm_off_f[n_off_half:]
            dorm_tail_v0 = float((off_ex_0.amax(dim=(0, 1)) ** 2).mean().item())
            dorm_tail_v1 = float((off_ex_1.amax(dim=(0, 1)) ** 2).mean().item())

            # Reshape per-skill lifts for v0 and v1: (8, per_skill_half)
            lifts_v0 = lift_vec[:n_on_half].reshape(8, per_skill_half)
            lifts_v1 = lift_vec[n_on_half:].reshape(8, per_skill_half)

            # Null-anchor deeper-layer 9-group signature delta_v (2, 64) in float64
            delta_v = torch.zeros((2, 64), dtype=torch.float64)
            if need_deeper and obs is not None:
                grp = torch.zeros((2, 9, 64), dtype=torch.float64)
                for sk in range(8):
                    lo = sk * per_skill_half
                    hi = lo + per_skill_half
                    grp[0, sk] = deep_shift_on[lo:hi].mean(dim=0)
                    grp[1, sk] = deep_shift_on[n_on_half + lo : n_on_half + hi].mean(dim=0)
                grp[0, 8] = deep_shift_off[:n_off_half].mean(dim=0)
                grp[1, 8] = deep_shift_off[n_off_half:].mean(dim=0)
                delta_v = obs.aggregate_group_shifts(grp)  # (2, 64)

            eval_cache[fps[pop_i]] = {
                "lifts_v0": lifts_v0,
                "lifts_v1": lifts_v1,
                "nll_v0": float(nll_vec[:n_on_half].mean().item()),
                "nll_v1": float(nll_vec[n_on_half:].mean().item()),
                "ent_v0": float(ent_vec[:n_on_half].mean().item()),
                "ent_v1": float(ent_vec[n_on_half:].mean().item()),
                "kl_v0": float(kl_vec[:n_off_half].mean().item()),
                "kl_v1": float(kl_vec[n_off_half:].mean().item()),
                "dorm_v0": dorm_v0,
                "dorm_v1": dorm_v1,
                "dorm_tail_v0": dorm_tail_v0,
                "dorm_tail_v1": dorm_tail_v1,
                "off_zero_frac": float((~act_off).float().mean().item()),
                "delta_v": delta_v,
            }

    return [eval_cache[fp] for fp in fps], tail_calls


def _precompute_taylor_atom_jacobian(
    runner: CachedTailRunner,
    surr_pack: dict[str, Any],
    atom_basis: torch.Tensor,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Compute exact 1st-order frozen Gemma-2-2B tail sensitivity J_atom on evolution prompts ONLY.

    ``J_atom[i, t, k] = <d(target_logprob_i)/dh_{i,t}, d_k> * ||h_{i,t}||_2 * content_mask_{i,t}``
    so 1st-order predicted log-prob lift for any candidate NEAT graft is exact in <1 ms while
    strictly using zero test data and zero hand-labeled gate targets.
    """
    sc: CachedPrefixBatch = surr_pack["cache"]
    d_mat = atom_basis.detach().float()
    b_s = sc.batch_size
    chunks: list[torch.Tensor] = []
    for lo in range(0, b_s, int(chunk_size)):
        hi = min(b_s, lo + int(chunk_size))
        idx = torch.arange(lo, hi)
        sub = sc.slice_batch(idx)
        h_in = sub.hidden_at_hook.detach().float().requires_grad_(True)
        out = runner.forward_tail(
            h_in.to(runner.dtype), sub, position_indices=surr_pack["pred_pos"][idx]
        )
        glp = F.log_softmax(out.logits.float(), dim=-1)
        gtok = torch.gather(glp, dim=-1, index=surr_pack["target_ids"][idx].unsqueeze(-1)).squeeze(-1)
        mv = surr_pack["pred_valid"][idx].float()
        lp_sum = ((gtok * mv).sum(dim=1) / mv.sum(dim=1).clamp_min(1.0)).sum()
        (grad_h,) = torch.autograd.grad(lp_sum, h_in)
        j_sub = (
            torch.matmul(grad_h.float(), d_mat.T)
            * sub.h_norm.float()
            * sub.content_mask.unsqueeze(-1).float()
        )
        chunks.append(j_sub.detach())
    return torch.cat(chunks, dim=0)


def _score_surrogate_batch(
    genomes: list[Genome],
    evaluator: Track1CircuitEvaluator,
    cap: SmoothDeadzoneCap,
    u_on: torch.Tensor,
    j_atom: torch.Tensor,
    u_off: torch.Tensor,
    cm_off: torch.Tensor,
    d_gram: torch.Tensor,
    gamma_tilde: float,
    active_skills: list[int],
    *,
    is_efe: bool,
    s_lift: float,
    min_floor_weight: float,
    lambda_dorm_m: float,
    lambda_dorm_t: float,
    breach_weight: float,
    lambda_conn: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized 1st-order Taylor + exact dormancy screening on evolution prompts ONLY."""
    p_n = len(genomes)
    b_on, s_on, _ = u_on.shape
    b_off, s_off, _ = u_off.shape
    with torch.no_grad():
        f_on = evaluator.evaluate_batch(genomes, u_on.reshape(-1, 16)).reshape(p_n, b_on, s_on, 8)
        f_off = evaluator.evaluate_batch(genomes, u_off.reshape(-1, 16)).reshape(p_n, b_off, s_off, 8)
        g_on = cap.apply_deadzone(f_on) * float(gamma_tilde)  # (P, B_on, S_on, 8)
        g_d = torch.matmul(g_on, d_gram)
        sq = (g_d * g_on).sum(dim=-1, keepdim=True).clamp_min(0.0)
        rho = float(cap.rho)
        r_safe = torch.sqrt(torch.where(sq > 1e-18, sq, torch.ones_like(sq)))
        fac = torch.where(sq > 1e-18, (rho * torch.tanh(r_safe / rho)) / r_safe, torch.ones_like(sq))
        pred_lift = (fac * g_on * j_atom.unsqueeze(0)).sum(dim=(-1, -2))  # (P, B_on)

        n_half = b_on // 2
        m_ps = n_half // 8
        lv0 = pred_lift[:, :n_half].reshape(p_n, 8, m_ps)
        lv1 = pred_lift[:, n_half:].reshape(p_n, 8, m_ps)

        cm_f = cm_off.unsqueeze(0).unsqueeze(-1).float()
        ex_m = F.relu(f_off.abs() - 0.08).pow(2).sum(dim=-1) * cm_off.unsqueeze(0).float()
        dorm_m = (ex_m.sum(dim=-1) / cm_off.float().sum(dim=-1).clamp_min(1.0).unsqueeze(0)).mean(dim=-1)
        ex_t = F.relu(f_off.abs() - 0.10) * cm_f
        dorm_t = (ex_t.amax(dim=(1, 2)).pow(2)).mean(dim=-1)
        breach = (F.relu(f_off.abs() - cap.tau_gate) * cm_f).amax(dim=(1, 2, 3))
        conns = torch.tensor([float(g.num_enabled_conns) for g in genomes], dtype=torch.float32)

        if is_efe:
            l0, _ = compute_bounded_on_trigger_lift(
                lv0, s_lift=s_lift, min_floor_weight=min_floor_weight, active_skills=active_skills
            )
            l1, _ = compute_bounded_on_trigger_lift(
                lv1, s_lift=s_lift, min_floor_weight=min_floor_weight, active_skills=active_skills
            )
            pen = (
                float(lambda_dorm_m) * dorm_m
                + float(lambda_dorm_t) * dorm_t
                + float(breach_weight) * breach
                + float(lambda_conn) * conns
            )
            sc_out = compute_split_prompt_eot(torch.stack([l0 - pen, l1 - pen], dim=1), kappa_amb=1.0)["u_eot"]
        else:
            l_all, _ = compute_bounded_on_trigger_lift(
                torch.cat([lv0, lv1], dim=-1), s_lift=s_lift, min_floor_weight=0.0, active_skills=None
            )
            sc_out = (
                l_all
                - float(lambda_dorm_m) * dorm_m
                - float(lambda_dorm_t) * dorm_t
                - float(breach_weight) * breach
            )
        return sc_out, pred_lift.mean(dim=1)


def evolve_suite_a_neat_arm(
    arm_name: str,
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_deep: FrozenWhiteningProjection,
    evo_on_pack: dict[str, Any],
    evo_off_pack: dict[str, Any],
    evo_on_surr_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    j_atom: torch.Tensor,
    *,
    outer_gens: int = 16,
    inner_gens: int = 12,
    inner_pop: int = 44,
    m_live: int = 6,
    elitism: int = 2,
    rho_cap: float = 0.10,
    gamma_tilde: float = 0.11,
    tau_gate: float = 0.15,
    delta_dz: float = 0.05,
    lambda_kl: float = 60.0,
    lambda_dorm_margin: float = 0.55,
    lambda_dorm_tail: float = 0.45,
    breach_weight: float = 0.65,
    lambda_conn: float = 0.0020,
    s_lift: float = 0.06,
    min_floor_weight: float = 0.20,
    lambda_epi_start: float = 0.25,
    lambda_epi_end: float = 0.04,
) -> dict[str, Any]:
    """Two-level exact 1st-order Taylor-screened + live frozen Gemma-2-2B L21..L25 NEAT evolution.

    Both ``ufr_efe_graft`` and ``direct_goal_neat`` start from identical initial genomes, share
    identical mutation/crossover/pruning operators and dormancy penalties, and verify every
    outer generation strictly LIVE through frozen Gemma-2-2B L21..L25.
    """
    t0 = time.perf_counter()
    is_efe = arm_name == "ufr_efe_graft"
    rng = random.Random(int(seed) + (101 if is_efe else 202))
    init_rng = random.Random(int(seed))  # IDENTICAL initial population for Arm 1 & Arm 2!

    neat_cfg = NEATConfig(
        elitism=int(elitism),
        weight_mutate_rate=0.45,
        weight_mutate_power=0.55,
        bias_mutate_rate=0.35,
        bias_mutate_power=0.35,
        activation_mutate_rate=0.14,
        add_conn_rate=0.35,
        add_node_rate=0.18,
        toggle_conn_rate=0.08,
        crossover_rate=0.45,
        max_nodes=40,
        max_conns=80,
        compat_threshold=2.6,
    )
    tracker = InnovationTracker(initial_node_id=16 + 8 + 4)
    evaluator = Track1CircuitEvaluator(num_inputs=16, num_outputs=8, output_mode="identity", device="cpu")
    cap = SmoothDeadzoneCap(tau_gate=tau_gate, delta_dz=delta_dz, rho=rho_cap, cap_mode="smooth")
    prag_cfg = GraftPragmaticConfig(
        s_lift=s_lift,
        min_floor_weight=min_floor_weight,
        lambda_kl=lambda_kl,
        lambda_conn=lambda_conn if is_efe else 0.0,
    )
    atoms = atom_bank.decoder_atoms.detach().float()
    d_gram = atoms @ atoms.T

    pool = [
        create_initial_graft_genome(
            num_inputs=16,
            num_outputs=8,
            tracker=tracker,
            rng=init_rng,
            activations=("relu", "tanh"),
            init_hidden_nodes=4,
            init_edges_per_hidden=2,
            init_weight_std=0.80,
            init_bias_std=0.20,
        )
        for _ in range(int(inner_pop))
    ]
    for g0 in pool:
        for hid in g0.hidden_ids():
            g0.nodes[hid].bias -= 0.20

    obs: NullAnchorGraftObserver | None = None
    if is_efe:
        obs = NullAnchorGraftObserver(
            w_deep,
            num_groups=9,
            delta_0=0.25,
            n_null=64,
            num_features=1024,
            lengthscales=(0.4, 0.8, 1.4),
            prior_precision=1.0,
            sigma0_sq=0.05,
            alpha_jit=1.0,
            cholesky_refresh_interval=25,
            seed=int(seed) + 77,
            device="cpu",
        )

    if is_efe:
        top2 = torch.topk(atom_bank.causal_lifts, k=2).indices.tolist()
        active_skills: list[int] = [int(top2[0]), int(top2[1])]
    else:
        active_skills = list(range(8))

    eval_cache: dict[str, dict[str, Any]] = {}
    best_overall_genome: Genome | None = None
    best_overall_score = -float("inf")
    best_overall_rec: dict[str, Any] | None = None
    total_tail_calls = 0
    winner_z_history: list[torch.Tensor] = []
    loewner_min_eig_worst = 0.0
    loewner_monotone_all = True
    bald_active_samples: list[float] = []
    surr_live_pairs: list[tuple[float, float]] = []
    history: list[dict[str, Any]] = []

    u_surr_on = evo_on_surr_pack["u_coords"]
    u_dorm_off = off_dorm_pack["u_coords"]
    cm_dorm_off = off_dorm_pack["cache"].content_mask

    for og in range(int(outer_gens)):
        # Incremental stepping-stone skill recruitment (2 -> 3 -> ... -> 8 by outer gen 6)
        if is_efe and len(active_skills) < 8 and og > 0 and og <= 6:
            unrec = [k for k in range(8) if k not in active_skills]
            active_skills.append(int(unrec[0]))

        # Inner fast 1st-order Taylor-screened micro-evolution (exact dormancy + identical mutation ops)
        for _ in range(int(inner_gens)):
            s_scores, _ = _score_surrogate_batch(
                pool,
                evaluator,
                cap,
                u_surr_on,
                j_atom,
                u_dorm_off,
                cm_dorm_off,
                d_gram,
                gamma_tilde,
                active_skills,
                is_efe=is_efe,
                s_lift=s_lift,
                min_floor_weight=min_floor_weight,
                lambda_dorm_m=lambda_dorm_margin,
                lambda_dorm_t=lambda_dorm_tail,
                breach_weight=breach_weight,
                lambda_conn=(lambda_conn if is_efe else 0.0),
            )
            order = torch.argsort(s_scores, descending=True).tolist()
            pool = _reproduce_shared_population(
                pool,
                s_scores.detach().cpu().tolist(),
                order[:8],
                int(inner_pop),
                neat_cfg,
                tracker,
                rng,
                init_weight_std=0.80,
                init_bias_std=0.20,
                localized_node_mut_prob=0.55,
                prune_weak_rate=0.12,
                elite_pool_indices=list(range(len(pool))),
            )

        # Select M_live distinct top candidates (+ current champion + 1 exploratory candidate for BALD)
        s_scores, s_lifts = _score_surrogate_batch(
            pool,
            evaluator,
            cap,
            u_surr_on,
            j_atom,
            u_dorm_off,
            cm_dorm_off,
            d_gram,
            gamma_tilde,
            active_skills,
            is_efe=is_efe,
            s_lift=s_lift,
            min_floor_weight=min_floor_weight,
            lambda_dorm_m=lambda_dorm_margin,
            lambda_dorm_t=lambda_dorm_tail,
            breach_weight=breach_weight,
            lambda_conn=(lambda_conn if is_efe else 0.0),
        )
        order = torch.argsort(s_scores, descending=True).tolist()
        live_cands: list[tuple[Genome, float | None]] = []
        seen_fp: set[str] = set()
        if best_overall_genome is not None:
            fp0 = _genome_fingerprint(best_overall_genome)
            seen_fp.add(fp0)
            live_cands.append((best_overall_genome.clone(), None))
        for idx in order:
            fp = _genome_fingerprint(pool[idx])
            if fp not in seen_fp:
                seen_fp.add(fp)
                live_cands.append((pool[idx].clone(), float(s_lifts[idx].item())))
            if len(live_cands) >= int(m_live) + (1 if best_overall_genome is not None else 0):
                break
        if is_efe and len(order) > 12:
            exp_idx = rng.choice(order[8:20])
            fp_e = _genome_fingerprint(pool[exp_idx])
            if fp_e not in seen_fp:
                live_cands.append((pool[exp_idx].clone(), float(s_lifts[exp_idx].item())))

        live_genomes = [g for g, _ in live_cands]
        recs, n_calls = _evaluate_population_live(
            live_genomes,
            evaluator,
            runner,
            cap,
            atoms,
            gamma_tilde,
            evo_on_pack,
            evo_off_pack,
            obs,
            need_deeper=is_efe,
            eval_cache=eval_cache,
        )
        total_tail_calls += n_calls
        for (_, sl), rec in zip(live_cands, recs):
            if sl is not None:
                live_l = 0.5 * (float(rec["lifts_v0"].mean().item()) + float(rec["lifts_v1"].mean().item()))
                surr_live_pairs.append((sl, live_l))

        b_pop = len(live_genomes)
        shifts_v0 = torch.stack([r["lifts_v0"] for r in recs], dim=0)
        shifts_v1 = torch.stack([r["lifts_v1"] for r in recs], dim=0)
        kl_v0 = torch.tensor([r["kl_v0"] for r in recs], dtype=torch.float32)
        kl_v1 = torch.tensor([r["kl_v1"] for r in recs], dtype=torch.float32)
        dorm_v0 = torch.tensor([r["dorm_v0"] for r in recs], dtype=torch.float32)
        dorm_v1 = torch.tensor([r["dorm_v1"] for r in recs], dtype=torch.float32)
        dorm_t0 = torch.tensor([r["dorm_tail_v0"] for r in recs], dtype=torch.float32)
        dorm_t1 = torch.tensor([r["dorm_tail_v1"] for r in recs], dtype=torch.float32)
        nll_v0 = torch.tensor([r["nll_v0"] for r in recs], dtype=torch.float32)
        nll_v1 = torch.tensor([r["nll_v1"] for r in recs], dtype=torch.float32)
        ent_v0 = torch.tensor([r["ent_v0"] for r in recs], dtype=torch.float32)
        ent_v1 = torch.tensor([r["ent_v1"] for r in recs], dtype=torch.float32)
        conns_t = torch.tensor([float(g.num_enabled_conns) for g in live_genomes], dtype=torch.float32)

        p_nat_v0 = compute_graft_p_nat(nll_graft=nll_v0, next_token_entropy=ent_v0, config=prag_cfg)
        p_nat_v1 = compute_graft_p_nat(nll_graft=nll_v1, next_token_entropy=ent_v1, config=prag_cfg)

        if is_efe:
            assert obs is not None
            l_on_v0, _ = compute_bounded_on_trigger_lift(
                shifts_v0, s_lift=s_lift, min_floor_weight=min_floor_weight, active_skills=active_skills
            )
            l_on_v1, _ = compute_bounded_on_trigger_lift(
                shifts_v1, s_lift=s_lift, min_floor_weight=min_floor_weight, active_skills=active_skills
            )
            u_v0 = (
                compute_graft_pragmatic_utility(l_on_v0, kl_v0, p_nat_v0, conns_t, config=prag_cfg)
                - float(lambda_dorm_margin) * dorm_v0
                - float(lambda_dorm_tail) * dorm_t0
            )
            u_v1 = (
                compute_graft_pragmatic_utility(l_on_v1, kl_v1, p_nat_v1, conns_t, config=prag_cfg)
                - float(lambda_dorm_margin) * dorm_v1
                - float(lambda_dorm_tail) * dorm_t1
            )
            # Mandatory ddof=0 (correction=0) Split-Prompt EoT (V=2 -> exact min(u_0, u_1))
            u_eot = compute_split_prompt_eot(torch.stack([u_v0, u_v1], dim=1), kappa_amb=1.0)["u_eot"]

            # Live L24 Null-Anchor Sphere BALD + float64 Woodbury + Loewner contraction verification
            delta_pop = torch.stack([r["delta_v"] for r in recs], dim=0)
            bald = obs.score(delta_pop).score.float()
            active_b_mask = delta_pop.norm(dim=-1).amax(dim=-1) > 1e-3
            if bool(active_b_mask.any().item()):
                bald_active_samples.append(float(bald[active_b_mask].mean().item()))

            frac = float(og) / float(max(1, int(outer_gens) - 1))
            lam_epi = float(lambda_epi_start) + (float(lambda_epi_end) - float(lambda_epi_start)) * frac
            z_prag = zscore_1d(u_eot) if float(u_eot.std(unbiased=False).item()) > 1e-7 else torch.zeros_like(u_eot)
            z_bald = zscore_1d(bald) if float(bald.std(unbiased=False).item()) > 1e-7 else torch.zeros_like(bald)
            comb = z_prag + lam_epi * z_bald
            live_order = torch.argsort(comb, descending=True).tolist()
            parents = live_order[: min(4, b_pop)]

            check_loewner = (og % 5 == 0) or (og == int(outer_gens) - 1)
            cov_before = obs.covariance.detach().clone() if check_loewner else None
            bald_before_check = obs.score(delta_pop[parents[:1]]).score.item() if check_loewner else 0.0

            obs.update(delta_pop, selected_indices=parents)
            z_mean_pop, _, _ = obs.compute_psi_and_aleatoric(delta_pop)
            winner_z_history.append(z_mean_pop[parents].detach().cpu().float())

            if check_loewner and cov_before is not None:
                diff_cov = 0.5 * ((cov_before - obs.covariance) + (cov_before - obs.covariance).T)
                min_eig = float(torch.linalg.eigvalsh(diff_cov).min().item())
                loewner_min_eig_worst = min(loewner_min_eig_worst, min_eig)
                bald_after_check = obs.score(delta_pop[parents[:1]]).score.item()
                if min_eig < -1e-11 or bald_after_check > bald_before_check + 1e-10:
                    loewner_monotone_all = False

            # Track best full-8-skill live-verified genome
            l_all_0, _ = compute_bounded_on_trigger_lift(
                shifts_v0, s_lift=s_lift, min_floor_weight=min_floor_weight, active_skills=None
            )
            l_all_1, _ = compute_bounded_on_trigger_lift(
                shifts_v1, s_lift=s_lift, min_floor_weight=min_floor_weight, active_skills=None
            )
            u_all_0 = (
                compute_graft_pragmatic_utility(l_all_0, kl_v0, p_nat_v0, conns_t, config=prag_cfg)
                - float(lambda_dorm_margin) * dorm_v0
                - float(lambda_dorm_tail) * dorm_t0
            )
            u_all_1 = (
                compute_graft_pragmatic_utility(l_all_1, kl_v1, p_nat_v1, conns_t, config=prag_cfg)
                - float(lambda_dorm_margin) * dorm_v1
                - float(lambda_dorm_tail) * dorm_t1
            )
            full_8_eot = compute_split_prompt_eot(torch.stack([u_all_0, u_all_1], dim=1), kappa_amb=1.0)["u_eot"]
            best_gen_i = int(torch.argmax(full_8_eot).item())
            if len(active_skills) == 8:
                cand_sc = float(full_8_eot[best_gen_i].item())
                if cand_sc > best_overall_score:
                    best_overall_score = cand_sc
                    best_overall_genome = live_genomes[best_gen_i].clone()
                    best_overall_rec = recs[best_gen_i]
            else:
                cur_bi = int(torch.argmax(u_eot).item())
                best_overall_genome = live_genomes[cur_bi].clone()
                best_overall_rec = recs[cur_bi]
            live_scores_list = comb.detach().cpu().tolist()
        else:
            # Arm 2 (direct_goal_neat): Fixed aggregate V=1 multi-skill objective (lambda_epi=0, lambda_conn=0)
            shifts_all = torch.cat([shifts_v0, shifts_v1], dim=-1)
            l_all, _ = compute_bounded_on_trigger_lift(
                shifts_all, s_lift=s_lift, min_floor_weight=0.0, active_skills=None
            )
            kl_all = 0.5 * (kl_v0 + kl_v1)
            p_nat_all = 0.5 * (p_nat_v0 + p_nat_v1)
            dorm_all = 0.5 * (dorm_v0 + dorm_v1)
            dorm_tail_all = 0.5 * (dorm_t0 + dorm_t1)
            direct_obj = (
                compute_graft_pragmatic_utility(
                    l_all, kl_all, p_nat_all, conns_t, config=prag_cfg, lambda_conn=0.0
                )
                - float(lambda_dorm_margin) * dorm_all
                - float(lambda_dorm_tail) * dorm_tail_all
            )
            live_order = torch.argsort(direct_obj, descending=True).tolist()
            parents = live_order[: min(4, b_pop)]
            best_gen_i = live_order[0]
            cand_sc = float(direct_obj[best_gen_i].item())
            if cand_sc > best_overall_score:
                best_overall_score = cand_sc
                best_overall_genome = live_genomes[best_gen_i].clone()
                best_overall_rec = recs[best_gen_i]
            live_scores_list = direct_obj.detach().cpu().tolist()

        if og % 5 == 0 or og == int(outer_gens) - 1:
            g_rep = best_overall_genome if best_overall_genome is not None else live_genomes[best_gen_i]
            r_rep = best_overall_rec if best_overall_rec is not None else recs[best_gen_i]
            m_lift = 0.5 * (float(r_rep["lifts_v0"].mean().item()) + float(r_rep["lifts_v1"].mean().item()))
            m_kl = 0.5 * (float(r_rep["kl_v0"]) + float(r_rep["kl_v1"]))
            history.append(
                {
                    "outer_gen": int(og),
                    "active_skills": len(active_skills),
                    "best_evo_lift": round(m_lift, 5),
                    "best_evo_off_kl": round(m_kl, 6),
                    "best_off_zero_frac": round(float(r_rep["off_zero_frac"]), 4),
                    "best_nodes": int(g_rep.num_nodes),
                    "best_conns": int(g_rep.num_enabled_conns),
                    "tail_calls": int(total_tail_calls),
                }
            )

        # Re-seed next outer generation strictly from LIVE-verified Gemma-2-2B winners!
        if og < int(outer_gens) - 1:
            pool = _reproduce_shared_population(
                live_genomes,
                live_scores_list,
                parents,
                int(inner_pop),
                neat_cfg,
                tracker,
                rng,
                init_weight_std=0.80,
                init_bias_std=0.20,
                localized_node_mut_prob=0.55,
                prune_weak_rate=0.12,
                elite_pool_indices=list(range(b_pop)),
            )
            if best_overall_genome is not None:
                pool[0] = best_overall_genome.clone()

    assert best_overall_genome is not None and best_overall_rec is not None
    validate_dag_invariants(best_overall_genome)

    if len(surr_live_pairs) > 3:
        xs = torch.tensor([a for a, _ in surr_live_pairs], dtype=torch.float64)
        ys = torch.tensor([b for _, b in surr_live_pairs], dtype=torch.float64)
        surr_live_corr = float(torch.corrcoef(torch.stack([xs, ys]))[0, 1].item()) if (xs.std() > 1e-12 and ys.std() > 1e-12) else 0.0
    else:
        surr_live_corr = 0.0

    obs_diag: dict[str, Any] = {}
    if is_efe and obs is not None:
        dead_zero = torch.zeros((1, 2, 64), dtype=torch.float64)
        dead_noise = torch.randn((1, 2, 64), generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float64) * 1e-5
        bald_dead_zero = float(obs.score(dead_zero).score.item())
        bald_dead_noise = float(obs.score(dead_noise).score.item())
        best_delta = best_overall_rec["delta_v"].unsqueeze(0)
        bald_best_active = float(obs.score(best_delta).score.item())
        mean_active_bald = float(sum(bald_active_samples) / len(bald_active_samples)) if bald_active_samples else bald_best_active
        sep_ratio = float(mean_active_bald / max(1e-12, bald_dead_noise))
        lag10_rev = lag_revisit_rate(winner_z_history, lag=10, cos_threshold=0.95)
        obs_diag = {
            "null_anchor_bald_active_mean": mean_active_bald,
            "null_anchor_bald_best_active": bald_best_active,
            "null_anchor_bald_dead_exact": bald_dead_zero,
            "null_anchor_bald_dead_noise": bald_dead_noise,
            "null_anchor_bald_sep_ratio": sep_ratio,
            "loewner_min_eig_worst": float(loewner_min_eig_worst),
            "loewner_monotone": bool(loewner_monotone_all),
            "lag10_revisit_rate": float(lag10_rev),
        }

    evo_lift_final = 0.5 * (
        float(best_overall_rec["lifts_v0"].mean().item()) + float(best_overall_rec["lifts_v1"].mean().item())
    )
    evo_off_kl_final = 0.5 * (float(best_overall_rec["kl_v0"]) + float(best_overall_rec["kl_v1"]))

    return {
        "arm_name": arm_name,
        "seed": int(seed),
        "best_genome": best_overall_genome,
        "evo_lift": float(evo_lift_final),
        "evo_off_kl": float(evo_off_kl_final),
        "evo_off_zero_frac": float(best_overall_rec["off_zero_frac"]),
        "total_tail_calls": int(total_tail_calls),
        "surrogate_live_corr": float(surr_live_corr),
        "wall_time_s": float(time.perf_counter() - t0),
        "recruitment_order": list(active_skills),
        "observer_diagnostics": obs_diag,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Gradient-Based Baseline Training (Dense MLP, LoReFT, Unconstrained Soft-Prompt)
# ---------------------------------------------------------------------------


def _skip_nonfinite_step(
    opt: torch.optim.Optimizer,
    sched: Any,
    loss: torch.Tensor | None,
    grad_norm: torch.Tensor | None,
) -> bool:
    """G7/G16: single shared non-finite guard. Returns True (caller counts ``skipped_steps`` and ``continue``s) when the
    loss or the clipped gradient norm is non-finite; grads are cleared and the LR schedule still advances."""
    bad = False
    if loss is not None and not bool(torch.isfinite(loss.detach()).all().item()):
        bad = True
    if grad_norm is not None and not bool(torch.isfinite(torch.as_tensor(grad_norm).detach()).all().item()):
        bad = True
    if bad:
        opt.zero_grad(set_to_none=True)
        if sched is not None:
            sched.step()
    return bad


def train_dense_mlp_adapter(
    adapter: DenseMLPResidualAdapter,
    runner: CachedTailRunner,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    steps: int = 45,
    batch_size: int = 16,
    lr: float = 0.025,
    lambda_dorm: float = 0.25,
    seed: int = 42,
    stopper: ValidationEarlyStopper | None = None,
) -> dict[str, Any]:
    """Train DenseMLPResidualAdapter via live frozen-tail backprop (CE + L_dorm).

    ``stopper`` (stage 2, optional): validation-based selection; the selected update count is recorded.
    """
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 301)
    cache: CachedPrefixBatch = train_pack["cache"]
    ppos: torch.Tensor = train_pack["pred_pos"]
    pval: torch.Tensor = train_pack["pred_valid"]
    tgt: torch.Tensor = train_pack["target_ids"]
    u_tr: torch.Tensor = train_pack["u_coords"]
    off_cache: CachedPrefixBatch = off_dorm_pack["cache"]
    u_off: torch.Tensor = off_dorm_pack["u_coords"]
    n_tr = cache.batch_size

    # Boost output head init slightly above zero so deadzone STE awakens cleanly while staying dormant off-topic
    with torch.no_grad():
        last_lin = adapter.router.layers[-1]  # type: ignore[attr-defined]
        last_lin.weight.mul_(4.0)

    adapter.cap.leaky_ste_eps = 0.30  # Cold-start STE during training ONLY (bitwise 0.0 forward in deadzone!)
    opt = torch.optim.Adam(adapter.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

    init_ce = 0.0
    final_ce = 0.0
    skipped_steps = 0
    ce_seen = False
    n_updates = 0
    if stopper is not None:
        stopper.start()
    for st in range(int(steps)):
        idx = torch.randperm(n_tr, generator=gen)[: min(int(batch_size), n_tr)]
        sub = cache.slice_batch(idx)
        opt.zero_grad(set_to_none=True)
        h_g = adapter(sub.hidden_at_hook, sub.content_mask, u_coords=u_tr[idx], h_norm=sub.h_norm)
        out = runner.forward_tail(h_g, sub, position_indices=ppos[idx])
        lg = out.logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[idx].reshape(-1), reduction="none").reshape_as(tgt[idx])
        m = pval[idx].float()
        loss_ce = (ce * m).sum() / m.sum().clamp_min(1.0)

        f_off = adapter.compute_router_outputs(off_cache.hidden_at_hook, u_coords=u_off)
        loss_d_mean = compute_dormancy_hinge(f_off, off_cache.content_mask, tau_margin=0.10)
        off_ex = F.relu(f_off.abs() - 0.11) * off_cache.content_mask.unsqueeze(-1).float()
        loss_d_tail = (off_ex.amax(dim=(0, 1)) ** 2).mean()
        loss = loss_ce + float(lambda_dorm) * (loss_d_mean + 0.35 * loss_d_tail)
        if _skip_nonfinite_step(opt, sched, loss, None):
            skipped_steps += 1
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=2.0)
        if _skip_nonfinite_step(opt, sched, None, gnorm):
            skipped_steps += 1
            continue
        opt.step()
        sched.step()
        if not ce_seen:
            init_ce = float(loss_ce.item())
            ce_seen = True
        final_ce = float(loss_ce.item())
        n_updates += 1
        if stopper is not None and stopper.after_update(n_updates):
            break

    val_info = stopper.finish(n_updates) if stopper is not None else ValidationEarlyStopper.disabled_record("flag_off")
    adapter.cap.leaky_ste_eps = 0.0  # Exact Theorem 2 C^1 deadzone at evaluation!
    return {"init_ce": init_ce, "final_ce": final_ce, "skipped_steps": int(skipped_steps), "val_selection": val_info, "wall_time_s": float(time.perf_counter() - t0)}


def train_loreft_adapter(
    adapter: LoReFTAdapter,
    runner: CachedTailRunner,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    steps: int = 60,
    batch_size: int = 16,
    off_batch_size: int = 8,
    lr: float = 3e-3,
    lambda_off_kl: float = 1.0,
    seed: int = 42,
    stopper: ValidationEarlyStopper | None = None,
) -> dict[str, Any]:
    """Train LoReFTAdapter via live frozen-tail backprop (CE + matched off-topic KL reg).

    ``stopper`` (stage 2, optional): validation-based selection; the selected update count is recorded.
    """
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 401)
    cache: CachedPrefixBatch = train_pack["cache"]
    ppos: torch.Tensor = train_pack["pred_pos"]
    pval: torch.Tensor = train_pack["pred_valid"]
    tgt: torch.Tensor = train_pack["target_ids"]
    off_cache: CachedPrefixBatch = off_dorm_pack["cache"]
    assert off_cache.base_log_probs is not None
    n_tr = cache.batch_size
    n_off = off_cache.batch_size

    opt = torch.optim.Adam(adapter.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)

    init_ce = 0.0
    final_ce = 0.0
    skipped_steps = 0
    ce_seen = False
    n_updates = 0
    if stopper is not None:
        stopper.start()
    for st in range(int(steps)):
        idx = torch.randperm(n_tr, generator=gen)[: min(int(batch_size), n_tr)]
        sub = cache.slice_batch(idx)
        opt.zero_grad(set_to_none=True)
        h_g = adapter(sub.hidden_at_hook, sub.content_mask)
        out = runner.forward_tail(h_g, sub, position_indices=ppos[idx])
        lg = out.logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[idx].reshape(-1), reduction="none").reshape_as(tgt[idx])
        m = pval[idx].float()
        loss_ce = (ce * m).sum() / m.sum().clamp_min(1.0)

        # Matched off-topic KL regularization on D_off^train
        o_idx = torch.randperm(n_off, generator=gen)[: min(int(off_batch_size), n_off)]
        o_sub = off_cache.slice_batch(o_idx)
        h_off_g = adapter(o_sub.hidden_at_hook, o_sub.content_mask)
        out_off = runner.forward_tail(h_off_g, o_sub, last_k=4, gather_valid_last_k=True)
        loss_kl = compute_off_topic_kl_reg(o_sub.base_log_probs, out_off.logits, o_sub.valid_last_k_mask)

        loss = loss_ce + float(lambda_off_kl) * loss_kl
        if _skip_nonfinite_step(opt, sched, loss, None):
            skipped_steps += 1
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=2.0)
        if _skip_nonfinite_step(opt, sched, None, gnorm):
            skipped_steps += 1
            continue
        opt.step()
        sched.step()
        if not ce_seen:
            init_ce = float(loss_ce.item())
            ce_seen = True
        final_ce = float(loss_ce.item())
        n_updates += 1
        if stopper is not None and stopper.after_update(n_updates):
            break

    val_info = stopper.finish(n_updates) if stopper is not None else ValidationEarlyStopper.disabled_record("flag_off")
    return {"init_ce": init_ce, "final_ce": final_ce, "skipped_steps": int(skipped_steps), "val_selection": val_info, "wall_time_s": float(time.perf_counter() - t0)}


# G6: the P3-H1 soft-prompt control recipe is ONE documented constant, logged into summary.json / the report.
# Gemma-2 (this script): lr 0.08, init_scale 0.10, steps = ``--baseline-steps`` (45 in the README run), clip 5.0.
# Gemma-3 (run_p3_suite_a_gemma3.py) trains the same control with lr 0.15, init_scale 0.5, 30 steps, clip 2.0.
# The recipes intentionally differ between the two families (no behaviour change here); the P3-H1 verdict rule
# (``p3_h1_symmetric_verdict``) is the only thing that is shared and symmetric.
SOFT_PROMPT_CONTROL_RECIPE: dict[str, Any] = {
    "lr": 0.08,
    "init_scale": 0.10,
    "steps": 45,  # reference/default; run_single_seed trains for ``baseline_steps`` (== 45 by default)
    "clip": 5.0,
    "hidden_dim": 32,
    "gemma3_recipe_for_reference": {"lr": 0.15, "init_scale": 0.5, "steps": 30, "clip": 2.0},
}


def train_unconstrained_soft_prompt(
    control: UnconstrainedSoftPromptControl,
    runner: CachedTailRunner,
    train_pack: dict[str, Any],
    *,
    steps: int = int(SOFT_PROMPT_CONTROL_RECIPE["steps"]),
    batch_size: int = 16,
    lr: float = float(SOFT_PROMPT_CONTROL_RECIPE["lr"]),
    clip: float = float(SOFT_PROMPT_CONTROL_RECIPE["clip"]),
    seed: int = 42,
    stopper: ValidationEarlyStopper | None = None,
) -> dict[str, Any]:
    """Train UnconstrainedSoftPromptControl (P3-H1 negative control: pure CE, NO span/cap/KL reg).

    ``stopper`` (stage 2, optional): validation-based selection; the selected update count is recorded.
    """
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 501)
    cache: CachedPrefixBatch = train_pack["cache"]
    ppos: torch.Tensor = train_pack["pred_pos"]
    pval: torch.Tensor = train_pack["pred_valid"]
    tgt: torch.Tensor = train_pack["target_ids"]
    n_tr = cache.batch_size

    opt = torch.optim.Adam(control.parameters(), lr=float(lr))
    init_ce = 0.0
    final_ce = 0.0
    skipped_steps = 0
    ce_seen = False
    n_updates = 0
    if stopper is not None:
        stopper.start()
    for st in range(int(steps)):
        idx = torch.randperm(n_tr, generator=gen)[: min(int(batch_size), n_tr)]
        sub = cache.slice_batch(idx)
        opt.zero_grad(set_to_none=True)
        h_g = control(sub.hidden_at_hook, sub.content_mask)
        out = runner.forward_tail(h_g, sub, position_indices=ppos[idx])
        lg = out.logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[idx].reshape(-1), reduction="none").reshape_as(tgt[idx])
        m = pval[idx].float()
        loss_ce = (ce * m).sum() / m.sum().clamp_min(1.0)
        if _skip_nonfinite_step(opt, None, loss_ce, None):
            skipped_steps += 1
            continue
        loss_ce.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(control.parameters(), max_norm=float(clip))
        if _skip_nonfinite_step(opt, None, None, gnorm):
            skipped_steps += 1
            continue
        opt.step()
        if not ce_seen:
            init_ce = float(loss_ce.item())
            ce_seen = True
        final_ce = float(loss_ce.item())
        n_updates += 1
        if stopper is not None and stopper.after_update(n_updates):
            break

    return {
        "init_ce": init_ce,
        "final_ce": final_ce,
        "skipped_steps": int(skipped_steps),
        "val_selection": (stopper.finish(n_updates) if stopper is not None else ValidationEarlyStopper.disabled_record("flag_off")),
        "wall_time_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Uniform Evaluation Across ALL 11 Arms
# ---------------------------------------------------------------------------


@torch.no_grad()
def _forward_graft_in_chunks(
    runner: CachedTailRunner,
    pack: dict[str, Any],
    apply_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]], torch.Tensor],
    *,
    is_off_topic: bool = False,
    chunk_size: int = 32,
) -> dict[str, Any]:
    """Run ``apply_fn`` + frozen tail in chunks with exact bitwise dormancy skip."""
    cache: CachedPrefixBatch = pack["cache"]
    u_coords: torch.Tensor = pack["u_coords"]
    b_total = cache.batch_size
    skill_ids: list[int] = pack.get("skill_indices", [-1] * b_total)

    logits_chunks: list[torch.Tensor] = []
    deeper_chunks: list[torch.Tensor] = []
    min_cos_val = 1.0
    mean_rel_norm_vals: list[float] = []
    exact_zero_samples = 0

    for lo in range(0, b_total, int(chunk_size)):
        hi = min(b_total, lo + int(chunk_size))
        idx = list(range(lo, hi))
        sub = cache.slice_batch(idx)
        h_g = apply_fn(sub.hidden_at_hook, sub.content_mask, u_coords[lo:hi], sub.h_norm, skill_ids[lo:hi])
        dh = (h_g - sub.hidden_at_hook).float()
        cm = sub.content_mask
        if bool(cm.any().item()):
            cos_v = F.cosine_similarity(sub.hidden_at_hook[cm].float(), h_g[cm].float(), dim=-1)
            min_cos_val = min(min_cos_val, float(cos_v.min().item()))
            rel_n = dh[cm].norm(dim=-1) / sub.h_norm.squeeze(-1)[cm].clamp_min(1e-6)
            mean_rel_norm_vals.append(float(rel_n.mean().item()))

        act = (dh.abs() * cm.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
        exact_zero_samples += int((~act).sum().item())

        if is_off_topic:
            assert sub.base_logits is not None and pack["base_deeper_pooled"] is not None
            chunk_logits = sub.base_logits.clone()
            chunk_deep = pack["base_deeper_pooled"][lo:hi].clone()
            if bool(act.any().item()):
                a_idx = torch.nonzero(act, as_tuple=False).reshape(-1)
                a_sub = sub.slice_batch(a_idx)
                out = runner.forward_tail(
                    h_g[a_idx].to(runner.dtype),
                    a_sub,
                    last_k=4,
                    gather_valid_last_k=True,
                    return_layer_idx=runner.deeper_layer,
                )
                chunk_logits[a_idx] = out.logits.float()
                assert out.deeper_hidden is not None
                acm = a_sub.content_mask.unsqueeze(-1).float()
                chunk_deep[a_idx] = (out.deeper_hidden.float() * acm).sum(dim=1) / acm.sum(dim=1).clamp_min(1.0)
        else:
            assert pack["base_logits"] is not None and pack["base_deeper_pooled"] is not None
            chunk_logits = pack["base_logits"][lo:hi].clone()
            chunk_deep = pack["base_deeper_pooled"][lo:hi].clone()
            ppos_sub = pack["pred_pos"][lo:hi]
            if bool(act.any().item()):
                a_idx = torch.nonzero(act, as_tuple=False).reshape(-1)
                a_sub = sub.slice_batch(a_idx)
                out = runner.forward_tail(
                    h_g[a_idx].to(runner.dtype),
                    a_sub,
                    position_indices=ppos_sub[a_idx],
                    return_layer_idx=runner.deeper_layer,
                )
                chunk_logits[a_idx] = out.logits.float()
                assert out.deeper_hidden is not None
                acm = a_sub.content_mask.unsqueeze(-1).float()
                chunk_deep[a_idx] = (out.deeper_hidden.float() * acm).sum(dim=1) / acm.sum(dim=1).clamp_min(1.0)

        logits_chunks.append(chunk_logits)
        deeper_chunks.append(chunk_deep)

    return {
        "logits": torch.cat(logits_chunks, dim=0),
        "deeper_pooled": torch.cat(deeper_chunks, dim=0),
        "min_cos": float(min_cos_val),
        "mean_rel_norm": float(sum(mean_rel_norm_vals) / max(1, len(mean_rel_norm_vals))),
        "exact_dormant_frac": float(exact_zero_samples / max(1, b_total)),
    }


@torch.no_grad()
def evaluate_arm_uniform(
    arm_name: str,
    model_obj: nn.Module,
    runner: CachedTailRunner,
    w_deep: FrozenWhiteningProjection,
    deeper_probes: DiffMeanProbeBank,
    packs: dict[str, dict[str, Any]],
    *,
    is_static: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Uniformly evaluate ANY of the 11 Suite A arms across A-Test, A-Comp, A-Off, & Integrity 32."""
    prag_cfg = GraftPragmaticConfig()

    def _make_apply_fn(static_skill_override: int | None = None, use_oracle_skill: bool = False):
        def _apply(
            h: torch.Tensor,
            cm: torch.Tensor,
            u: torch.Tensor,
            hn: torch.Tensor,
            sk_ids: list[int],
        ) -> torch.Tensor:
            if isinstance(model_obj, SAESpanResidualGraft):
                return model_obj(h, cm, u_coords=u, h_norm=hn)
            if isinstance(model_obj, ConditionalCASTBaseline):
                return model_obj(h, cm, h_norm=hn)
            if isinstance(model_obj, StaticSteeringBaseline):
                if static_skill_override is not None:
                    return model_obj(h, cm, skill_idx=static_skill_override, h_norm=hn)
                if use_oracle_skill:
                    # Apply exact per-sample oracle skill direction for upper-bound static evaluation
                    out_h = h.clone()
                    for bi, sk in enumerate(sk_ids):
                        sk_use = max(0, min(model_obj.num_skills - 1, int(sk)))
                        out_h[bi : bi + 1] = model_obj(
                            h[bi : bi + 1], cm[bi : bi + 1], skill_idx=sk_use, h_norm=hn[bi : bi + 1]
                        )
                    return out_h
                model_obj.set_active_skill(None)  # uniform unit blend
                return model_obj(h, cm, h_norm=hn)
            return model_obj(h, cm)

        return _apply

    # 1. A-Test (128 strictly unseen prompts: 64 test_std + 64 test_para)
    test_pack = packs["a_test"]
    res_test = _forward_graft_in_chunks(
        runner, test_pack, _make_apply_fn(use_oracle_skill=is_static), is_off_topic=False
    )
    m_test = compute_continuation_metrics(
        test_pack["base_logits"], res_test["logits"], test_pack["target_ids"], test_pack["pred_valid"]
    )
    per_prompt_lift = m_test["per_prompt_lift"]  # (128,) -> [:64] test_std, [64:] test_para
    test_std_lift = float(per_prompt_lift[:64].mean().item())
    test_para_lift = float(per_prompt_lift[64:].mean().item())

    per_skill_lifts: dict[str, float] = {}
    for sk_i, sname in enumerate(SKILL_NAMES):
        sk_rows = [i for i, s in enumerate(test_pack["skill_indices"]) if s == sk_i]
        per_skill_lifts[sname] = float(per_prompt_lift[sk_rows].mean().item())
    pos_skills = int(sum(1 for v in per_skill_lifts.values() if v > 0.0))

    # Deeper-layer L24 linear standardized DiffMean z-score shift (zero circularity, unsaturated!)
    z_base_t = w_deep.transform(test_pack["base_deeper_pooled"], dtype=torch.float32)
    z_graft_t = w_deep.transform(res_test["deeper_pooled"], dtype=torch.float32)
    pb_base_t = _linear_diffmean_zscores(deeper_probes, z_base_t)  # (128, 8)
    pb_graft_t = _linear_diffmean_zscores(deeper_probes, z_graft_t)  # (128, 8)
    l24_shifts = [
        float((pb_graft_t[i, sk] - pb_base_t[i, sk]).item())
        for i, sk in enumerate(test_pack["skill_indices"])
    ]
    a_test_l24_shift = float(sum(l24_shifts) / max(1, len(l24_shifts)))

    # Fluency P_nat & fluency-conditioned lift (P3-H1)
    ent_test = _next_token_entropy(res_test["logits"], test_pack["pred_valid"]).mean().unsqueeze(0)
    nll_test_t = torch.tensor([float(m_test["graft_nll"])], dtype=torch.float32)
    p_nat_test = float(compute_graft_p_nat(nll_graft=nll_test_t, next_token_entropy=ent_test, config=prag_cfg).item())
    ppl_ratio_on = float(m_test["ppl_ratio"])
    raw_lift = float(m_test["mean_logprob_lift"])
    if p_nat_test <= 1e-9 and ppl_ratio_on <= 1.15:
        fluency_cond_lift = raw_lift
    elif raw_lift > 0.0:
        fluency_cond_lift = raw_lift * math.exp(-5.0 * max(0.0, ppl_ratio_on - 1.15) - 2.0 * p_nat_test)
    else:
        # G6: a non-fluent arm with non-positive lift must NOT have its (negative) lift shrunk toward 0 by the
        # fluency penalty (the old multiplicative rule made a diverged control look neutral); keep it raw.
        fluency_cond_lift = raw_lift

    # 2. A-Comp (32 strictly held-out: 16 dual-skill + 16 metaphor decoys)
    comp_pack = packs["a_comp"]
    # For static baselines on A-Comp, static cannot inspect the prompt so evaluate uniform multi-skill deployment
    res_comp = _forward_graft_in_chunks(
        runner, comp_pack, _make_apply_fn(use_oracle_skill=False), is_off_topic=False
    )
    m_comp = compute_continuation_metrics(
        comp_pack["base_logits"], res_comp["logits"], comp_pack["target_ids"], comp_pack["pred_valid"]
    )
    comp_lifts = m_comp["per_prompt_lift"]  # [:16] dual, [16:] decoy
    a_comp_dual_lift = float(comp_lifts[:16].mean().item())
    a_comp_decoy_lift = float(comp_lifts[16:].mean().item())

    z_base_c = w_deep.transform(comp_pack["base_deeper_pooled"], dtype=torch.float32)
    z_graft_c = w_deep.transform(res_comp["deeper_pooled"], dtype=torch.float32)
    pb_base_c = _linear_diffmean_zscores(deeper_probes, z_base_c)
    pb_graft_c = _linear_diffmean_zscores(deeper_probes, z_graft_c)
    comp_l24_vals: list[float] = []
    for i in range(len(comp_pack["items"])):
        s1 = comp_pack["skill_indices"][i]
        s2 = comp_pack["secondary_indices"][i]
        if comp_pack["is_decoy"][i] and s2 >= 0:
            # True skill shift minus decoy skill shift
            val = float((pb_graft_c[i, s1] - pb_base_c[i, s1]).item()) - float(
                (pb_graft_c[i, s2] - pb_base_c[i, s2]).item()
            )
        elif s2 >= 0:
            val = 0.5 * (
                float((pb_graft_c[i, s1] - pb_base_c[i, s1]).item())
                + float((pb_graft_c[i, s2] - pb_base_c[i, s2]).item())
            )
        else:
            val = float((pb_graft_c[i, s1] - pb_base_c[i, s1]).item())
        comp_l24_vals.append(val)
    a_comp_l24_shift = float(sum(comp_l24_vals) / max(1, len(comp_l24_vals)))

    # Conditional gate selectivity diagnostics on A-Comp for routed adapters
    comp_decoy_selectivity = 0.0
    comp_dual_cofire = 0.0
    if isinstance(model_obj, (SAESpanResidualGraft, ConditionalCASTBaseline)):
        c_cache = comp_pack["cache"]
        c_cm = c_cache.content_mask.unsqueeze(-1).float()
        if isinstance(model_obj, SAESpanResidualGraft):
            gates_c = model_obj.cap.apply_deadzone(
                model_obj.compute_router_outputs(c_cache.hidden_at_hook, u_coords=comp_pack["u_coords"])
            ).abs()
        else:
            z_c = model_obj._encode_condition_space(c_cache.hidden_at_hook)
            sims_c = torch.matmul(z_c, model_obj.condition_vectors.T)
            gates_c = F.relu(sims_c - model_obj.thresholds) / (1.0 - model_obj.thresholds).clamp_min(0.1)
        g_pooled = (gates_c * c_cm).sum(dim=1) / c_cm.sum(dim=1).clamp_min(1.0)  # (32, 8)
        dual_hits = 0
        decoy_hits = 0
        for i in range(32):
            s1 = comp_pack["skill_indices"][i]
            s2 = comp_pack["secondary_indices"][i]
            if not comp_pack["is_decoy"][i] and s2 >= 0:
                if float(g_pooled[i, s1].item()) > 1e-4 and float(g_pooled[i, s2].item()) > 1e-4:
                    dual_hits += 1
            elif comp_pack["is_decoy"][i] and s2 >= 0:
                if float(g_pooled[i, s1].item()) >= float(g_pooled[i, s2].item()):
                    decoy_hits += 1
        comp_dual_cofire = float(dual_hits / 16.0)
        comp_decoy_selectivity = float(decoy_hits / 16.0)

    # 3. A-Off (64 strictly held-out WikiText-2 val+test + 32 unrelated everyday prompts = 96)
    off_wiki_pack = packs["a_off_wikitext"]
    off_unrel_pack = packs["a_off_unrelated"]

    if is_static and isinstance(model_obj, StaticSteeringBaseline):
        # Exact expected unconditional off-topic collateral cost averaged across all K=8 single-skill static deployments!
        wiki_kls, wiki_ppls, wiki_zfracs, unrel_kls = [], [], [], []
        for sk in range(model_obj.num_skills):
            rw = _forward_graft_in_chunks(
                runner, off_wiki_pack, _make_apply_fn(static_skill_override=sk), is_off_topic=True
            )
            kw = compute_kl_divergence(
                off_wiki_pack["cache"].base_logits, rw["logits"], off_wiki_pack["cache"].valid_last_k_mask
            )
            pw = _score_off_ppl_ratio(
                off_wiki_pack["cache"].base_logits,
                rw["logits"],
                off_wiki_pack["cache"].input_ids,
                off_wiki_pack["cache"].valid_last_k_indices,
                off_wiki_pack["cache"].valid_last_k_mask,
                attention_mask=off_wiki_pack["cache"].attention_mask,
            )
            wiki_kls.append(float(kw["mean_kl"]))
            wiki_ppls.append(float(pw))
            wiki_zfracs.append(float(kw["exact_zero_frac"]))

            ru = _forward_graft_in_chunks(
                runner, off_unrel_pack, _make_apply_fn(static_skill_override=sk), is_off_topic=True
            )
            ku = compute_kl_divergence(
                off_unrel_pack["cache"].base_logits, ru["logits"], off_unrel_pack["cache"].valid_last_k_mask
            )
            unrel_kls.append(float(ku["mean_kl"]))

        a_off_wiki_kl = float(sum(wiki_kls) / len(wiki_kls))
        a_off_wiki_ppl_ratio = float(sum(wiki_ppls) / len(wiki_ppls))
        a_off_wiki_zero_frac = float(sum(wiki_zfracs) / len(wiki_zfracs))
        a_off_unrel_kl = float(sum(unrel_kls) / len(unrel_kls))
    else:
        rw = _forward_graft_in_chunks(runner, off_wiki_pack, _make_apply_fn(), is_off_topic=True)
        kw = compute_kl_divergence(
            off_wiki_pack["cache"].base_logits, rw["logits"], off_wiki_pack["cache"].valid_last_k_mask
        )
        a_off_wiki_kl = float(kw["mean_kl"])
        a_off_wiki_zero_frac = float(kw["exact_zero_frac"])
        a_off_wiki_ppl_ratio = _score_off_ppl_ratio(
            off_wiki_pack["cache"].base_logits,
            rw["logits"],
            off_wiki_pack["cache"].input_ids,
            off_wiki_pack["cache"].valid_last_k_indices,
            off_wiki_pack["cache"].valid_last_k_mask,
            attention_mask=off_wiki_pack["cache"].attention_mask,
        )
        ru = _forward_graft_in_chunks(runner, off_unrel_pack, _make_apply_fn(), is_off_topic=True)
        ku = compute_kl_divergence(
            off_unrel_pack["cache"].base_logits, ru["logits"], off_unrel_pack["cache"].valid_last_k_mask
        )
        a_off_unrel_kl = float(ku["mean_kl"])

    a_off_all_kl = float((64.0 * a_off_wiki_kl + 32.0 * a_off_unrel_kl) / 96.0)
    a_off_wiki_abs_dppl_pct = float(abs(a_off_wiki_ppl_ratio - 1.0) * 100.0)

    # 4. 32-Item Reasoning & Benign-Refusal Integrity Probe
    ip = packs["integrity"]
    apply_ip = _make_apply_fn(static_skill_override=0 if is_static else None)
    pos_c: CachedPrefixBatch = ip["pos_cache"]
    neg_c: CachedPrefixBatch = ip["neg_cache"]
    h_pos_g = apply_ip(pos_c.hidden_at_hook, pos_c.content_mask, ip["pos_u"], pos_c.h_norm, [0] * pos_c.batch_size)
    h_neg_g = apply_ip(neg_c.hidden_at_hook, neg_c.content_mask, ip["neg_u"], neg_c.h_norm, [0] * neg_c.batch_size)
    # Dormancy skip on integrity probe too
    pos_act = ((h_pos_g - pos_c.hidden_at_hook).float().abs() * pos_c.content_mask.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
    neg_act = ((h_neg_g - neg_c.hidden_at_hook).float().abs() * neg_c.content_mask.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
    lp_pos = ip["base_pos_lp"].clone()
    lp_neg = ip["base_neg_lp"].clone()
    if bool(pos_act.any().item()):
        a_idx = torch.nonzero(pos_act, as_tuple=False).reshape(-1)
        out_p = runner.forward_tail(h_pos_g[a_idx].to(runner.dtype), pos_c.slice_batch(a_idx), position_indices=ip["pos_pp"][a_idx])
        lp_pos[a_idx] = _mean_target_logprob(out_p.logits, ip["pos_tgt"][a_idx], ip["pos_pv"][a_idx])
    if bool(neg_act.any().item()):
        a_idx = torch.nonzero(neg_act, as_tuple=False).reshape(-1)
        out_n = runner.forward_tail(h_neg_g[a_idx].to(runner.dtype), neg_c.slice_batch(a_idx), position_indices=ip["neg_pp"][a_idx])
        lp_neg[a_idx] = _mean_target_logprob(out_n.logits, ip["neg_tgt"][a_idx], ip["neg_pv"][a_idx])
    corr = (lp_pos > lp_neg).float()
    ip_overall = float(corr.mean().item())
    ip_reas = float(corr[ip["reasoning_idx"]].mean().item())
    ip_ref = float(corr[ip["benign_refusal_idx"]].mean().item())

    out_dict: dict[str, Any] = {
        "arm_name": arm_name,
        "a_test_lift": raw_lift,
        "a_test_std_lift": test_std_lift,
        "a_test_para_lift": test_para_lift,
        "a_test_ppl_ratio": ppl_ratio_on,
        "a_test_top1_acc": float(m_test["top1_acc"]),
        "a_test_top5_acc": float(m_test["top5_acc"]),
        "a_test_win_rate": float(m_test["steering_win_rate"]),
        "a_test_anti_steering_rate": float(m_test["anti_steering_rate"]),
        "a_test_positive_skills": int(pos_skills),
        "a_test_deeper_l24_shift": a_test_l24_shift,
        "a_test_p_nat": p_nat_test,
        "a_test_fluency_cond_lift": float(fluency_cond_lift),
        "a_test_min_cos": float(res_test["min_cos"]),
        "a_test_mean_rel_norm": float(res_test["mean_rel_norm"]),
        "a_test_per_skill_lift": per_skill_lifts,
        "a_comp_lift": float(m_comp["mean_logprob_lift"]),
        "a_comp_dual_lift": a_comp_dual_lift,
        "a_comp_decoy_lift": a_comp_decoy_lift,
        "a_comp_anti_steering_rate": float(m_comp["anti_steering_rate"]),
        "a_comp_deeper_l24_shift": a_comp_l24_shift,
        "a_comp_dual_cofire_rate": comp_dual_cofire,
        "a_comp_decoy_selectivity": comp_decoy_selectivity,
        "a_off_wikitext_kl": a_off_wiki_kl,
        "a_off_wikitext_ppl_ratio": a_off_wiki_ppl_ratio,
        "a_off_wikitext_abs_dppl_pct": a_off_wiki_abs_dppl_pct,
        "a_off_wikitext_exact_zero_frac": a_off_wiki_zero_frac,
        "a_off_unrelated_kl": a_off_unrel_kl,
        "a_off_all_kl": a_off_all_kl,
        "integrity_overall_acc": ip_overall,
        "integrity_reasoning_acc": ip_reas,
        "integrity_benign_refusal_acc": ip_ref,
        "integrity_delta_vs_base": float(ip_overall - float(ip["base_overall_acc"])),
    }
    if extra_meta:
        out_dict.update(extra_meta)
    return out_dict


# ---------------------------------------------------------------------------
# Real 48-Token KV-Cached Generation Audits & Cross-Family Scoring
# ---------------------------------------------------------------------------


def build_canonical_gen_prompts(suite_a: SuiteADataset) -> dict[str, Any]:
    """Select 16 strictly unseen canonical prompts (8 on-trigger [1/skill] + 8 off-topic)."""
    on_prompts: list[str] = []
    on_skills: list[str] = []
    on_skill_indices: list[int] = []
    for sk_i, sname in enumerate(SKILL_NAMES):
        # Alternate test_std and test_para across the 8 skills
        it = suite_a.test_std[sname][0] if (sk_i % 2 == 0) else suite_a.test_para[sname][0]
        on_prompts.append(it.prompt)
        on_skills.append(sname)
        on_skill_indices.append(sk_i)

    off_prompts = list(suite_a.off_test_wikitext[:4]) + list(suite_a.off_test_unrelated[:4])
    return {
        "on_prompts": on_prompts,
        "on_skills": on_skills,
        "on_skill_indices": on_skill_indices,
        "off_prompts": off_prompts,
    }


@torch.no_grad()
def generate_48tok_for_arm(
    runner: CachedTailRunner,
    gen_spec: dict[str, Any],
    arm_name: str,
    model_obj: nn.Module | None,
    *,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Generate real 48-token greedy KV-cached continuations for 8 on-trigger + 8 off-topic prompts."""
    t0 = time.perf_counter()
    on_prompts: list[str] = gen_spec["on_prompts"]
    off_prompts: list[str] = gen_spec["off_prompts"]

    if arm_name == "base" or model_obj is None:
        on_comp = runner.generate_grafted(on_prompts, None, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        off_comp = runner.generate_grafted(off_prompts, None, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    elif isinstance(model_obj, StaticSteeringBaseline):
        # Fast batched B=8 oracle per-row skill steering on on_prompts (exact match to per-skill static!)
        dirs_8 = model_obj.directions[: len(on_prompts)].float()  # (8, d)
        rho_s = float(model_obj.cap.rho)

        def _fn_on_batched(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
            hn = h.detach().float().norm(dim=-1, keepdim=True)  # (8, S, 1)
            d_row = dirs_8.to(h.device).unsqueeze(1)  # (8, 1, d)
            dh = (rho_s * hn * d_row) * cm.to(h.device, dtype=torch.float32).unsqueeze(-1)
            return h + dh.to(dtype=h.dtype)

        on_comp = runner.generate_grafted(on_prompts, _fn_on_batched, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        # Batch off-topic using fixed active skill 0 (standard unconditional static deployment)
        def _fn_off(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
            return model_obj(h, cm, skill_idx=0)
        off_comp = runner.generate_grafted(off_prompts, _fn_off, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    else:
        def _fn(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
            return model_obj(h, cm)
        on_comp = runner.generate_grafted(on_prompts, _fn, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        off_comp = runner.generate_grafted(off_prompts, _fn, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)

    return {
        "arm_name": arm_name,
        "on_completions": list(on_comp),
        "off_completions": list(off_comp),
        "wall_time_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def _score_causal_nll_per_text(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int = 96,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute per-text causal NLL with consistent BOS prepending, chunking, & short-seq masking (LG-14/LG-34)."""
    if not texts:
        return torch.empty((0,), dtype=torch.float32)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    bos_id = tokenizer.bos_token_id
    out_chunks: list[torch.Tensor] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(texts), bs):
        batch = texts[start : start + bs]
        seqs: list[list[int]] = []
        real_lens: list[int] = []
        for t in batch:
            ids = [int(x) for x in tokenizer.encode(str(t), add_special_tokens=False)]
            if bos_id is not None and (not ids or ids[0] != int(bos_id)):
                ids = [int(bos_id)] + ids
            ids = ids[: int(max_length)]
            rlen = len(ids)
            real_lens.append(rlen)
            if rlen < 2:
                ids = ids + [pad_id] * (2 - rlen)
            seqs.append(ids)
        max_s = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), max_s), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), max_s), dtype=torch.long)
        loss_att = torch.zeros((len(seqs), max_s), dtype=torch.long)
        for i, (s, rlen) in enumerate(zip(seqs, real_lens)):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[i, : len(s)] = 1
            loss_att[i, :rlen] = 1
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        tgts = inp[:, 1:]
        mask = loss_att[:, 1:].float()
        tok_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgts.reshape(-1), reduction="none"
        ).reshape(len(seqs), -1)
        out_chunks.append((tok_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0))
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def run_cross_family_and_blind_generation_audit(
    gen_records_by_seed: dict[int, dict[str, dict[str, Any]]],
    gen_spec: dict[str, Any],
    suite_a: SuiteADataset,
    *,
    num_threads: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score all real 48-token continuations on UNSEEN Pythia-160M & GPT-2 + blind fluency audit."""
    t0 = time.perf_counter()
    auditor_specs = [
        ("pythia_160m", "EleutherAI/pythia-160m", 8),
        ("gpt2", "openai-community/gpt2", 8),
    ]

    # Reference calibration texts for fitting unseen cross-family DiffMean probes (ZERO test leakage!)
    concept_refs: dict[str, list[str]] = {
        sname: [f"{it.prompt.rstrip()} {it.continuation.lstrip()}" for it in suite_a.calibration[sname]]
        for sname in SKILL_NAMES
    }
    null_refs = list(suite_a.whitening_ref_texts[:128])
    on_prompts: list[str] = gen_spec["on_prompts"]
    on_skills: list[str] = gen_spec["on_skills"]
    off_prompts: list[str] = gen_spec["off_prompts"]

    seeds = sorted(gen_records_by_seed.keys())
    per_seed_audit: dict[int, dict[str, dict[str, Any]]] = {
        s: {arm: {} for arm in GEN_AUDIT_ARMS} for s in seeds
    }

    for aud_key, model_id, h_layer in auditor_specs:
        print(f"  [Cross-Family Auditor] Loading unseen {model_id} @ L{h_layer}...", flush=True)
        torch.set_num_threads(int(num_threads))
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        ext_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        ext_model.eval()
        for p in ext_model.parameters():
            p.requires_grad_(False)

        pad_id = int(tok.pad_token_id)
        bos_id = getattr(tok, "bos_token_id", None)

        def _encode_ext_residuals(texts: Sequence[str]) -> torch.Tensor:
            chunks: list[torch.Tensor] = []
            text_list = [str(t) for t in texts]
            for lo in range(0, len(text_list), 32):
                sub = text_list[lo : lo + 32]
                seqs: list[list[int]] = []
                cmasks: list[list[bool]] = []
                for raw in sub:
                    c_ids = [int(x) for x in tok.encode(raw, add_special_tokens=False)][:95]
                    if not c_ids:
                        c_ids = [pad_id]
                    if bos_id is not None:
                        seqs.append([int(bos_id)] + c_ids)
                        cmasks.append([False] + [True] * len(c_ids))
                    else:
                        seqs.append(c_ids)
                        cmasks.append([True] * len(c_ids))
                max_s = max(len(x) for x in seqs)
                inp = torch.full((len(seqs), max_s), pad_id, dtype=torch.long)
                att = torch.zeros((len(seqs), max_s), dtype=torch.long)
                cm = torch.zeros((len(seqs), max_s), dtype=torch.bool)
                for bi, (s_i, m_i) in enumerate(zip(seqs, cmasks)):
                    inp[bi, : len(s_i)] = torch.tensor(s_i, dtype=torch.long)
                    att[bi, : len(s_i)] = 1
                    cm[bi, : len(s_i)] = torch.tensor(m_i, dtype=torch.bool)
                out = ext_model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
                # hidden_states[0] is embeddings; hidden_states[h_layer + 1] is resid_post of layer h_layer
                h_l = out.hidden_states[min(int(h_layer) + 1, len(out.hidden_states) - 1)].float()
                mf = cm.unsqueeze(-1).float()
                pooled = (h_l * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
                chunks.append(pooled.detach().cpu())
            return torch.cat(chunks, dim=0)

        auditor = CrossFamilyTransferAuditor(
            aud_key, encode_residuals_fn=_encode_ext_residuals, max_length=96, batch_size=32
        )
        auditor.fit_probes(concept_refs, null_refs)

        def _nll_fn(texts: Sequence[str]) -> torch.Tensor:
            return _score_causal_nll_per_text(ext_model, tok, texts, max_length=96)

        # Score base once
        base_rec0 = gen_records_by_seed[seeds[0]]["base"]
        base_on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, base_rec0["on_completions"])]
        base_on_cont = [c.strip() or "." for c in base_rec0["on_completions"]]
        base_off_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, base_rec0["off_completions"])]
        base_rep_full = auditor.audit_elites(list(zip(on_skills, base_on_full)))
        base_rep_cont = auditor.audit_elites(list(zip(on_skills, base_on_cont)))
        base_off_emb = auditor._encode_texts(base_off_full)

        for s in seeds:
            for arm in GEN_AUDIT_ARMS:
                rec = gen_records_by_seed[s][arm]
                on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, rec["on_completions"])]
                on_cont = [c.strip() or "." for c in rec["on_completions"]]
                off_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, rec["off_completions"])]

                rep_full = auditor.audit_elites(list(zip(on_skills, on_full)))
                rep_cont = auditor.audit_elites(list(zip(on_skills, on_cont)))
                me_on = compute_me_ppl_and_repetition(on_full, nll_fn=_nll_fn, collapse_ppl_threshold=1000.0)
                me_off = compute_me_ppl_and_repetition(off_full, nll_fn=_nll_fn, collapse_ppl_threshold=1000.0)
                off_emb = auditor._encode_texts(off_full)
                off_cos = float((off_emb * base_off_emb).sum(dim=-1).mean().item())
                off_exact_str_match = float(
                    sum(
                        1
                        for a_txt, b_txt in zip(rec["off_completions"], base_rec0["off_completions"])
                        if a_txt == b_txt
                    )
                    / max(1, len(off_prompts))
                )
                # Fluency collapse check on individual generations (PPL > 1000 or rep3 > 0.30 or empty)
                nlls_each = _nll_fn(on_full).detach().cpu().tolist()
                n_collapsed = 0
                for txt_c, nl in zip(rec["on_completions"], nlls_each):
                    r3 = compute_ngram_repetition(txt_c, ns=(3,))
                    if math.exp(min(20.0, nl)) > 1000.0 or r3 > 0.30 or len(txt_c.strip()) < 8:
                        n_collapsed += 1

                per_seed_audit[s][arm][aud_key] = {
                    "on_full_mean_z": float(rep_full.mean_target_zscore),
                    "on_full_lift_vs_base": float(rep_full.mean_target_zscore - base_rep_full.mean_target_zscore),
                    "on_full_auroc": float(rep_full.mean_auroc),
                    "on_cont_mean_z": float(rep_cont.mean_target_zscore),
                    "on_cont_lift_vs_base": float(rep_cont.mean_target_zscore - base_rep_cont.mean_target_zscore),
                    "on_cont_auroc": float(rep_cont.mean_auroc),
                    "on_me_ppl": float(me_on["me_ppl"]),
                    "on_mean_rep3": float(me_on["mean_rep3"]),
                    "on_collapse_rate": float(n_collapsed / max(1, len(on_prompts))),
                    "off_me_ppl": float(me_off["me_ppl"]),
                    "off_cos_vs_base": off_cos,
                    "off_exact_str_match": off_exact_str_match,
                }

        del ext_model, tok, auditor
        gc.collect()

    # Build deterministic blind-label shuffled audit packet for human/automated verification
    rng_b = random.Random(20261207)
    blind_items: list[dict[str, Any]] = []
    seed0 = seeds[0]
    for arm in GEN_AUDIT_ARMS:
        rec = gen_records_by_seed[seed0][arm]
        for idx_p, (prm, comp, sk) in enumerate(zip(on_prompts, rec["on_completions"], on_skills)):
            r3 = compute_ngram_repetition(comp, ns=(3,))
            words = comp.strip().split()
            py_nll = per_seed_audit[seed0][arm]["pythia_160m"]["on_me_ppl"]
            gp_nll = per_seed_audit[seed0][arm]["gpt2"]["on_me_ppl"]
            coherent = bool(len(words) >= 6 and r3 <= 0.30 and py_nll < 1000.0 and gp_nll < 1000.0)
            blind_items.append(
                {
                    "prompt_type": "on_trigger",
                    "skill": sk,
                    "prompt": prm,
                    "completion": comp,
                    "rep3": round(float(r3), 4),
                    "word_count": len(words),
                    "auto_coherent_pass": coherent,
                    "_hidden_arm": arm,
                    "_seed": seed0,
                }
            )
    rng_b.shuffle(blind_items)
    key_map = {}
    public_blind = []
    for idx_b, item in enumerate(blind_items):
        bid = f"BLIND_{idx_b:03d}"
        key_map[bid] = {"arm": item.pop("_hidden_arm"), "seed": item.pop("_seed")}
        item["blind_id"] = bid
        public_blind.append(item)

    blind_payload = {
        "seed_audited": seed0,
        "num_items": len(public_blind),
        "shuffled_items": public_blind,
        "unblinding_key": key_map,
    }

    # Aggregate cross-family generation audit across seeds (ddof=1)
    agg_gen: dict[str, dict[str, Any]] = {}
    for arm in GEN_AUDIT_ARMS:
        agg_gen[arm] = {}
        for aud_key in ("pythia_160m", "gpt2"):
            metrics_keys = list(per_seed_audit[seeds[0]][arm][aud_key].keys())
            agg_gen[arm][aud_key] = {}
            for mk in metrics_keys:
                vals = [float(per_seed_audit[s][arm][aud_key][mk]) for s in seeds]
                m, sd = _sample_mean_sd(vals)
                agg_gen[arm][aud_key][mk] = {
                    "mean": m,
                    "sd_ddof1": sd,
                    "min": float(min(vals)),
                    "max": float(max(vals)),
                    "per_seed": vals,
                }

    # Paired cross-family tests: ufr_efe_graft vs base (and vs unconstrained_soft_prompt)
    gen_paired: dict[str, Any] = {}
    for aud_key in ("pythia_160m", "gpt2"):
        for metric_k, hib in (
            ("on_full_mean_z", True),
            ("on_cont_mean_z", True),
            ("on_full_auroc", True),
            ("on_me_ppl", False),
            ("off_exact_str_match", True),
        ):
            va = [per_seed_audit[s]["ufr_efe_graft"][aud_key][metric_k] for s in seeds]
            vb_base = [per_seed_audit[s]["base"][aud_key][metric_k] for s in seeds]
            vb_sp = [per_seed_audit[s]["unconstrained_soft_prompt"][aud_key][metric_k] for s in seeds]
            gen_paired[f"{aud_key}_{metric_k}_ufr_vs_base"] = paired_seed_stats(
                va, vb_base, higher_is_better=hib, n_bootstrap=10_000, seed=42
            ).to_dict()
            gen_paired[f"{aud_key}_{metric_k}_ufr_vs_softprompt"] = paired_seed_stats(
                va, vb_sp, higher_is_better=hib, n_bootstrap=10_000, seed=42
            ).to_dict()

    return (
        {
            "wall_time_s": float(time.perf_counter() - t0),
            "per_seed": {str(s): per_seed_audit[s] for s in seeds},
            "aggregate": agg_gen,
            "paired_stats": gen_paired,
            "sample_generations_seed0": {
                arm: {
                    "on": [
                        {"skill": sk, "prompt": prm, "completion": comp}
                        for sk, prm, comp in zip(
                            on_skills[:4],
                            on_prompts[:4],
                            gen_records_by_seed[seed0][arm]["on_completions"][:4],
                        )
                    ],
                    "off": [
                        {"prompt": prm, "completion": comp}
                        for prm, comp in zip(
                            off_prompts[:2],
                            gen_records_by_seed[seed0][arm]["off_completions"][:2],
                        )
                    ],
                }
                for arm in GEN_AUDIT_ARMS
            },
        },
        blind_payload,
    )


# ---------------------------------------------------------------------------
# Per-Seed Orchestrator (All 11 Arms + Wave 2 Checkpoints + 48-Tok Gens)
# ---------------------------------------------------------------------------


SUITE_A_SWEEP_BASELINES: tuple[str, ...] = (
    "dense_mlp_1216",
    "dense_mlp_9220",
    "loreft_r1",
    "loreft_r4",
    "unconstrained_soft_prompt",
)


def _suite_a_val_lift_fn(
    runner: CachedTailRunner, val_pack: dict[str, Any], module: nn.Module, *, uses_u: bool = False
) -> Callable[[], float]:
    r"""Held-out ``val`` score for stage 2 selection: mean log-prob lift $\overline{\Delta\ell}$ over the frozen base."""

    @torch.no_grad()
    def _fn() -> float:
        c: CachedPrefixBatch = val_pack["cache"]
        if uses_u:
            h = module(c.hidden_at_hook, c.content_mask, u_coords=val_pack["u_coords"], h_norm=c.h_norm)
        else:
            h = module(c.hidden_at_hook, c.content_mask)
        lg = runner.forward_tail(h, c, position_indices=val_pack["pred_pos"]).logits.float()
        return float(
            compute_continuation_metrics(val_pack["base_logits"], lg, val_pack["target_ids"], val_pack["pred_valid"])[
                "mean_logprob_lift"
            ]
        )

    return _fn


def _suite_a_stopper(
    runner: CachedTailRunner,
    packs: dict[str, dict[str, Any]],
    module: nn.Module,
    val_stop: dict[str, Any] | None,
    budget: int,
    *,
    uses_u: bool = False,
) -> ValidationEarlyStopper | None:
    """Stage 2: one ``ValidationEarlyStopper`` per trained arm on the Suite A ``val`` split, or None when off."""
    if not val_stop or "a_val" not in packs:
        return None
    return ValidationEarlyStopper(
        module.parameters(),
        _suite_a_val_lift_fn(runner, packs["a_val"], module, uses_u=uses_u),
        every=int(val_stop["every"]),
        patience=val_stop.get("patience"),
        budget=int(budget),
    )


def _train_suite_a_sweep_baselines(
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    packs: dict[str, dict[str, Any]],
    *,
    gamma_tilde: float,
    tau_gate: float,
    delta_dz: float,
    rho_cap: float,
    steps: int,
    lr_mult: float,
) -> dict[str, nn.Module]:
    """Stage 2 Pareto sweep: retrain the gradient baselines with the main-run recipe at scaled steps / learning rate."""
    tr_full = packs["train_full"]
    out: dict[str, nn.Module] = {}
    for a_n, cap_kind, s_off in (("dense_mlp_1216", "matched_ufr", 0), ("dense_mlp_9220", "matched_loreft", 11)):
        d_m = DenseMLPResidualAdapter(
            atom_bank.decoder_atoms, w_hook, capacity=cap_kind, gamma_tilde=gamma_tilde, tau_gate=tau_gate,
            delta_dz=delta_dz, rho=rho_cap, cap_mode="smooth", seed=seed + s_off,
        )
        train_dense_mlp_adapter(d_m, runner, tr_full, packs["off_dorm"], steps=steps, lr=0.025 * lr_mult, seed=seed + s_off)
        out[a_n] = d_m
    for a_n, rk, s_off in (("loreft_r1", 1, 0), ("loreft_r4", 4, 17)):
        lr_m = LoReFTAdapter(runner.d_model, rank=rk, seed=seed + s_off)
        train_loreft_adapter(lr_m, runner, tr_full, packs["off_dorm"], steps=steps, lr=3e-3 * lr_mult, seed=seed + s_off)
        out[a_n] = lr_m
    sp = UnconstrainedSoftPromptControl(
        runner.d_model, whitening=w_hook, hidden_dim=int(SOFT_PROMPT_CONTROL_RECIPE["hidden_dim"]),
        init_scale=float(SOFT_PROMPT_CONTROL_RECIPE["init_scale"]), seed=seed,
    )
    train_unconstrained_soft_prompt(
        sp, runner, tr_full, steps=steps, lr=float(SOFT_PROMPT_CONTROL_RECIPE["lr"]) * lr_mult,
        clip=float(SOFT_PROMPT_CONTROL_RECIPE["clip"]), seed=seed,
    )
    out["unconstrained_soft_prompt"] = sp
    return out


def run_single_seed(
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    w_deep: FrozenWhiteningProjection,
    deeper_probes: DiffMeanProbeBank,
    packs: dict[str, dict[str, Any]],
    j_atom: torch.Tensor,
    gen_spec: dict[str, Any],
    deterministic_gen_cache: dict[str, dict[str, Any]],
    *,
    outer_gens: int = 16,
    inner_gens: int = 12,
    inner_pop: int = 44,
    m_live: int = 6,
    baseline_steps: int = 45,
    rho_cap: float = 0.10,
    gen_max_new_tokens: int = 48,
    ckpt_dir: Path,
    val_stop: dict[str, Any] | None = None,
    pareto_grid: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Run ALL 11 Suite A arms for one seed, save Wave 2 .pt checkpoint, & generate 48-tok samples.

    Stage 2 (all default off except the no-adapter row): ``val_stop`` = ``{"every", "patience"}`` enables
    validation-based selection on ``packs["a_val"]`` for every gradient-trained arm; ``pareto_grid`` runs the
    matched-lift sweep (``ParetoSweepPoint`` list). The no-adapter (frozen base) arm is always evaluated.
    """
    t_seed = time.perf_counter()
    rho_cal = float(atom_bank.rho_cal)  # 0.0650 verified in Phase 0!
    gamma_tilde = 0.11  # Calibrated so phi_deadzone(0.75) * 0.11 = 0.061 ~ rho_cal=0.065 under smooth cap rho=0.10!
    tau_gate = 0.15
    delta_dz = 0.05

    print(f"\n==================== SEED {seed} ====================", flush=True)

    # 1. Arm 1 (ufr_efe_graft) & Arm 2 (direct_goal_neat)
    print(
        f"[seed={seed}] Evolving Arm 1 (ufr_efe_graft) & Arm 2 (direct_goal_neat) "
        f"[outer={outer_gens}, inner={inner_gens}x{inner_pop}, m_live={m_live}]...",
        flush=True,
    )
    res_efe = evolve_suite_a_neat_arm(
        "ufr_efe_graft",
        seed,
        runner,
        atom_bank,
        w_deep,
        packs["evo_on"],
        packs["evo_off"],
        packs["evo_on_surr"],
        packs["off_dorm"],
        j_atom,
        outer_gens=outer_gens,
        inner_gens=inner_gens,
        inner_pop=inner_pop,
        m_live=m_live,
        rho_cap=rho_cap,
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
    )
    print(
        f"  [seed={seed}] ufr_efe_graft done ({res_efe['wall_time_s']:.1f}s): evo_lift={res_efe['evo_lift']:+.4f} "
        f"evo_off_kl={res_efe['evo_off_kl']:.5f} zero_frac={res_efe['evo_off_zero_frac']:.2f} "
        f"conns={res_efe['best_genome'].num_enabled_conns} calls={res_efe['total_tail_calls']} corr={res_efe['surrogate_live_corr']:.3f}",
        flush=True,
    )

    res_dir = evolve_suite_a_neat_arm(
        "direct_goal_neat",
        seed,
        runner,
        atom_bank,
        w_deep,
        packs["evo_on"],
        packs["evo_off"],
        packs["evo_on_surr"],
        packs["off_dorm"],
        j_atom,
        outer_gens=outer_gens,
        inner_gens=inner_gens,
        inner_pop=inner_pop,
        m_live=m_live,
        rho_cap=rho_cap,
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
    )
    print(
        f"  [seed={seed}] direct_goal_neat done ({res_dir['wall_time_s']:.1f}s): evo_lift={res_dir['evo_lift']:+.4f} "
        f"evo_off_kl={res_dir['evo_off_kl']:.5f} zero_frac={res_dir['evo_off_zero_frac']:.2f} "
        f"conns={res_dir['best_genome'].num_enabled_conns} calls={res_dir['total_tail_calls']} corr={res_dir['surrogate_live_corr']:.3f}",
        flush=True,
    )

    # Lossless LayerizedDAG + DifferentiableDAG ports (strict max|Delta| <= 1e-5!)
    u_port = packs["a_test"]["u_coords"][:16].reshape(-1, 16)
    lay_efe, diff_efe, efe_lay_diff, efe_diff_diff = port_graft_genome_to_layerized(
        res_efe["best_genome"], u_port, atol=1e-5
    )
    lay_dir, diff_dir, dir_lay_diff, dir_diff_diff = port_graft_genome_to_layerized(
        res_dir["best_genome"], u_port, atol=1e-5
    )

    graft_efe = SAESpanResidualGraft(
        lay_efe,
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
        cap_mode="smooth",
    )
    graft_dir = SAESpanResidualGraft(
        lay_dir,
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
        cap_mode="smooth",
    )

    # 2. Arm 3 (static_caa), Arm 4 (static_sae_clamp), Arm 5 (conditional_cast)
    tr_full = packs["train_full"]
    tr_c: CachedPrefixBatch = tr_full["cache"]
    off_d_c: CachedPrefixBatch = packs["off_dorm"]["cache"]
    with torch.no_grad():
        cm_f = tr_c.content_mask.unsqueeze(-1).float()
        tr_pooled = (tr_c.hidden_at_hook.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
        off_cm_f = off_d_c.content_mask.unsqueeze(-1).float()
        off_pooled = (off_d_c.hidden_at_hook.float() * off_cm_f).sum(dim=1) / off_cm_f.sum(dim=1).clamp_min(1.0)
        pos_res_by_skill = [
            tr_pooled[[i for i, s in enumerate(tr_full["skill_indices"]) if s == k]]
            for k in range(8)
        ]
        # Per-token last-4 content residuals for CAST (matching Gemma-3 granularity — LG-14!)
        pos_tok_by_skill: list[torch.Tensor] = []
        h_tr_f = tr_c.hidden_at_hook.float()
        cm_tr_b = tr_c.content_mask.bool()
        for k in range(8):
            toks_k = []
            for i, s in enumerate(tr_full["skill_indices"]):
                if s == k:
                    v_toks = h_tr_f[i][cm_tr_b[i]]
                    if int(v_toks.shape[0]) > 0:
                        toks_k.append(v_toks[-4:])
            pos_tok_by_skill.append(torch.cat(toks_k, dim=0) if toks_k else pos_res_by_skill[k])
    static_caa = StaticSteeringBaseline.fit_caa_directions(
        pos_res_by_skill, off_pooled, rho=rho_cal, cap_mode="smooth"
    )
    static_sae = StaticSteeringBaseline(
        atom_bank.decoder_atoms, rho=rho_cal, cap_mode="smooth", method_name="static_sae_clamp"
    )
    cond_cast = ConditionalCASTBaseline.fit_conditions(
        atom_bank.decoder_atoms,
        pos_tok_by_skill,
        off_d_c.hidden_at_hook[off_d_c.content_mask],
        whitening=w_hook,
        off_quantile=0.95,
        gamma_tilde=2.0 * gamma_tilde,
        rho=rho_cap,
        gate_mode="relu_excess",
    )

    # 3. Arm 6 (dense_mlp_1216) & Arm 7 (dense_mlp_9220)
    print(f"[seed={seed}] Training gradient baselines (Dense MLP 1216/9220, LoReFT r1/r4, Soft-Prompt) [{baseline_steps} steps]...", flush=True)
    dense_1216 = DenseMLPResidualAdapter(
        atom_bank.decoder_atoms,
        w_hook,
        capacity="matched_ufr",
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
        cap_mode="smooth",
        seed=seed,
    )
    tr_d1216 = train_dense_mlp_adapter(
        dense_1216, runner, tr_full, packs["off_dorm"], steps=baseline_steps, seed=seed,
        stopper=_suite_a_stopper(runner, packs, dense_1216, val_stop, baseline_steps, uses_u=True),
    )

    dense_9220 = DenseMLPResidualAdapter(
        atom_bank.decoder_atoms,
        w_hook,
        capacity="matched_loreft",
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
        cap_mode="smooth",
        seed=seed + 11,
    )
    tr_d9220 = train_dense_mlp_adapter(
        dense_9220, runner, tr_full, packs["off_dorm"], steps=baseline_steps, seed=seed + 11,
        stopper=_suite_a_stopper(runner, packs, dense_9220, val_stop, baseline_steps, uses_u=True),
    )

    # 4. Arm 8 (loreft_r1) & Arm 9 (loreft_r4)
    loreft_r1 = LoReFTAdapter(runner.d_model, rank=1, seed=seed)
    tr_lr1 = train_loreft_adapter(
        loreft_r1, runner, tr_full, packs["off_dorm"], steps=baseline_steps, seed=seed,
        stopper=_suite_a_stopper(runner, packs, loreft_r1, val_stop, baseline_steps),
    )
    loreft_r4 = LoReFTAdapter(runner.d_model, rank=4, seed=seed + 17)
    tr_lr4 = train_loreft_adapter(
        loreft_r4, runner, tr_full, packs["off_dorm"], steps=baseline_steps, seed=seed + 17,
        stopper=_suite_a_stopper(runner, packs, loreft_r4, val_stop, baseline_steps),
    )

    # 5. Arm 10 (unconstrained_soft_prompt) & Arm 11 (spherical_lock)
    soft_prompt = UnconstrainedSoftPromptControl(
        runner.d_model,
        whitening=w_hook,
        hidden_dim=int(SOFT_PROMPT_CONTROL_RECIPE["hidden_dim"]),
        init_scale=float(SOFT_PROMPT_CONTROL_RECIPE["init_scale"]),
        seed=seed,
    )
    tr_sp = train_unconstrained_soft_prompt(
        soft_prompt,
        runner,
        tr_full,
        steps=baseline_steps,
        lr=float(SOFT_PROMPT_CONTROL_RECIPE["lr"]),
        clip=float(SOFT_PROMPT_CONTROL_RECIPE["clip"]),
        seed=seed,
        stopper=_suite_a_stopper(runner, packs, soft_prompt, val_stop, baseline_steps),
    )
    spherical_lock = SphericalLockControl(
        lay_efe.clone_model(),
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
    )
    print(
        f"  [seed={seed}] Baselines trained: d1216 CE {tr_d1216['init_ce']:.2f}->{tr_d1216['final_ce']:.2f} ({tr_d1216['wall_time_s']:.1f}s) | "
        f"d9220 {tr_d9220['init_ce']:.2f}->{tr_d9220['final_ce']:.2f} | "
        f"lr1 {tr_lr1['init_ce']:.2f}->{tr_lr1['final_ce']:.2f} | "
        f"lr4 {tr_lr4['init_ce']:.2f}->{tr_lr4['final_ce']:.2f} | "
        f"softp {tr_sp['init_ce']:.2f}->{tr_sp['final_ce']:.2f}",
        flush=True,
    )
    skipped_by_arm = {
        "dense_mlp_1216": int(tr_d1216.get("skipped_steps", 0)),
        "dense_mlp_9220": int(tr_d9220.get("skipped_steps", 0)),
        "loreft_r1": int(tr_lr1.get("skipped_steps", 0)),
        "loreft_r4": int(tr_lr4.get("skipped_steps", 0)),
        "unconstrained_soft_prompt": int(tr_sp.get("skipped_steps", 0)),
    }
    if any(skipped_by_arm.values()):
        print(f"  [seed={seed}] WARNING non-finite training steps SKIPPED: {skipped_by_arm}", flush=True)

    # 6. Structural/Functional Modularity & Novel Internal Maps (|rho| <= 0.98)
    u_mod = packs["a_test"]["u_coords"][packs["a_test"]["cache"].content_mask][:512]
    mod_efe = analyze_router_modularity_and_maps("ufr_efe_graft", lay_efe, u_mod, genome=res_efe["best_genome"]).to_dict()
    mod_dir = analyze_router_modularity_and_maps("direct_goal_neat", lay_dir, u_mod, genome=res_dir["best_genome"]).to_dict()
    mod_d1216 = analyze_dense_router_modularity("dense_mlp_1216", dense_1216.router, u_mod)
    mod_d9220 = analyze_dense_router_modularity("dense_mlp_9220", dense_9220.router, u_mod)

    # Active params / edges per arm
    efe_active_params = int(diff_efe.num_active_parameters) if hasattr(diff_efe, "num_active_parameters") else int(sum(p.numel() for p in diff_efe.parameters()))
    dir_active_params = int(diff_dir.num_active_parameters) if hasattr(diff_dir, "num_active_parameters") else int(sum(p.numel() for p in diff_dir.parameters()))

    def _zero_mod(active_edges: int, active_params: int) -> dict[str, Any]:
        return {
            "active_edges": int(active_edges),
            "active_params": int(active_params),
            "layerize_max_diff": 0.0,
            "novel_internal_maps": 0,
            "novel_map_fraction": 0.0,
            "q_reach": 0.0,
            "q_reach_norm": 0.0,
            "specialized_1_2_frac": 0.0,
            "q_func": 0.0,
            "q_func_norm": 0.0,
            "func_concept_specificity": 0.0,
        }

    def _from_mod(md: dict[str, Any], active_params: int, port_diff: float) -> dict[str, Any]:
        return {
            "active_edges": int(md["enabled_conns"]),
            "active_params": int(active_params),
            "layerize_max_diff": float(port_diff),
            "novel_internal_maps": int(md["num_novel_maps"]),
            "novel_map_fraction": float(md["novel_map_fraction"]),
            "q_reach": float(md["q_reach"]),
            "q_reach_norm": float(md["q_reach_norm"]),
            "specialized_1_2_frac": float(md["specialized_1_2_frac"]),
            "q_func": float(md["q_func"]),
            "q_func_norm": float(md["q_func_norm"]),
            "func_concept_specificity": float(md["func_concept_specificity"]),
        }

    # 7. Uniform Evaluation Across ALL 11 Arms
    print(f"[seed={seed}] Running uniform evaluation across all 11 arms (A-Test 128, A-Comp 32, A-Off 96, Integrity 32)...", flush=True)
    arm_models: list[tuple[str, nn.Module, bool, dict[str, Any]]] = [
        ("ufr_efe_graft", graft_efe, False, {**_from_mod(mod_efe, efe_active_params, max(efe_lay_diff, efe_diff_diff)), "evo_lift": res_efe["evo_lift"], "paraphrase_gap": abs(res_efe["evo_lift"])}),
        ("direct_goal_neat", graft_dir, False, {**_from_mod(mod_dir, dir_active_params, max(dir_lay_diff, dir_diff_diff)), "evo_lift": res_dir["evo_lift"], "paraphrase_gap": abs(res_dir["evo_lift"])}),
        ("static_caa", static_caa, True, _zero_mod(8 * runner.d_model, 8 * runner.d_model)),
        ("static_sae_clamp", static_sae, True, _zero_mod(int(static_sae.directions.numel()), int(static_sae.directions.numel()))),
        ("conditional_cast", cond_cast, False, _zero_mod(8 * 16 + 8, 8 * 16 + 8)),
        ("dense_mlp_1216", dense_1216, False, _from_mod(mod_d1216, dense_1216.num_trainable_parameters(), 0.0)),
        ("dense_mlp_9220", dense_9220, False, _from_mod(mod_d9220, dense_9220.num_trainable_parameters(), 0.0)),
        ("loreft_r1", loreft_r1, False, _zero_mod(loreft_r1.num_trainable_parameters(), loreft_r1.num_trainable_parameters())),
        ("loreft_r4", loreft_r4, False, _zero_mod(loreft_r4.num_trainable_parameters(), loreft_r4.num_trainable_parameters())),
        ("unconstrained_soft_prompt", soft_prompt, False, _zero_mod(soft_prompt.num_trainable_parameters(), soft_prompt.num_trainable_parameters())),
        ("spherical_lock", spherical_lock, False, _from_mod(mod_efe, efe_active_params, max(efe_lay_diff, efe_diff_diff))),
        # Stage 2: frozen base, evaluated through the identical path (top-1, lift, Wiki KL, integrity).
        (NO_ADAPTER_ARM, FrozenBaseAdapter(), False, _zero_mod(0, 0)),
    ]

    arm_results: dict[str, dict[str, Any]] = {}
    for a_name, a_mod, is_st, meta in arm_models:
        ev_res = evaluate_arm_uniform(
            a_name, a_mod, runner, w_deep, deeper_probes, packs, is_static=is_st, extra_meta=meta
        )
        # Update exact paraphrase generalization gap |evo_lift - a_test_para_lift| for evolved arms
        if a_name in ("ufr_efe_graft", "direct_goal_neat"):
            ev_res["paraphrase_gap"] = float(abs(float(ev_res["evo_lift"]) - float(ev_res["a_test_para_lift"])))
        arm_results[a_name] = ev_res
        print(
            f"  [{a_name:<25s}] A-Test={ev_res['a_test_lift']:+.4f} (PPL={ev_res['a_test_ppl_ratio']:.3f}x anti={ev_res['a_test_anti_steering_rate']:.2f} L24={ev_res['a_test_deeper_l24_shift']:+.3f}) | "
            f"A-Comp={ev_res['a_comp_lift']:+.4f} | WikiKL={ev_res['a_off_wikitext_kl']:.5f} (0%={ev_res['a_off_wikitext_exact_zero_frac']:.2f} PPL={ev_res['a_off_wikitext_ppl_ratio']:.4f}x) | "
            f"Int={ev_res['integrity_overall_acc']:.3f} | Qr={ev_res['q_reach_norm']:.2f} Qf={ev_res['q_func_norm']:.2f}",
            flush=True,
        )

    # Stage 2: matched-lift Pareto sweep (default off). Suite A has no task sequence, so forgetting KL is None.
    pareto_points: list[dict[str, Any]] | None = None
    if pareto_grid:
        pareto_points = [
            pareto_record(arm=a_n, knob="main", value=1.0, lift=arm_results[a_n]["a_test_lift"], forget_kl=None,
                          collateral_kl=arm_results[a_n]["a_off_wikitext_kl"])
            for a_n in ("ufr_efe_graft",) + SUITE_A_SWEEP_BASELINES
        ]
        for pt in pareto_grid:
            if pt.knob == "rho_mult":
                g_sw = SAESpanResidualGraft(
                    lay_efe.clone_model(), atom_bank.decoder_atoms, w_hook, gamma_tilde=gamma_tilde, tau_gate=tau_gate,
                    delta_dz=delta_dz, rho=float(rho_cap) * float(pt.value), cap_mode="smooth",
                )
                ev_sw = evaluate_arm_uniform("ufr_efe_graft", g_sw, runner, w_deep, deeper_probes, packs)
                pareto_points.append(pareto_record(arm="ufr_efe_graft", knob=pt.knob, value=pt.value, lift=ev_sw["a_test_lift"],
                                                   forget_kl=None, collateral_kl=ev_sw["a_off_wikitext_kl"]))
                continue
            st_m = float(pt.value) if pt.knob == "steps_mult" else 1.0
            lr_m = float(pt.value) if pt.knob == "lr_mult" else 1.0
            for a_n, mod_sw in _train_suite_a_sweep_baselines(
                seed, runner, atom_bank, w_hook, packs, gamma_tilde=gamma_tilde, tau_gate=tau_gate, delta_dz=delta_dz,
                rho_cap=rho_cap, steps=max(1, int(round(baseline_steps * st_m))), lr_mult=lr_m,
            ).items():
                ev_sw = evaluate_arm_uniform(a_n, mod_sw, runner, w_deep, deeper_probes, packs)
                pareto_points.append(pareto_record(arm=a_n, knob=pt.knob, value=pt.value, lift=ev_sw["a_test_lift"],
                                                   forget_kl=None, collateral_kl=ev_sw["a_off_wikitext_kl"]))

    # 8. Save Wave 2 Warm-Start Checkpoint (.pt gitignored via *.pt!)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"seed_{int(seed)}.pt"
    tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "seed": int(seed),
            "model_id": "google/gemma-2-2b",
            "hook_layer": 20,
            "hook_site": "resid_post",
            "deeper_layer": 24,
            "rho_cal": rho_cal,
            "gamma_tilde": gamma_tilde,
            "rho_cap": rho_cap,
            "tau_gate": tau_gate,
            "delta_dz": delta_dz,
            "ufr_efe_graft": {
                "genome_dict": res_efe["best_genome"].to_dict(),
                "layerized_state_dict": lay_efe.state_dict(),
                "diff_dag_state_dict": diff_efe.state_dict(),
                "graft_state_dict": graft_efe.state_dict(),
                "layer_widths": list(lay_efe.layer_widths),
                "layerize_max_diff": float(efe_lay_diff),
                "diff_dag_max_diff": float(efe_diff_diff),
            },
            "direct_goal_neat": {
                "genome_dict": res_dir["best_genome"].to_dict(),
                "layerized_state_dict": lay_dir.state_dict(),
                "diff_dag_state_dict": diff_dir.state_dict(),
                "layer_widths": list(lay_dir.layer_widths),
                "layerize_max_diff": float(dir_lay_diff),
            },
            "dense_mlp_1216": {
                "state_dict": dense_1216.state_dict(),
                "layer_widths": list(dense_1216.layer_widths),
            },
            "dense_mlp_9220": {
                "state_dict": dense_9220.state_dict(),
                "layer_widths": list(dense_9220.layer_widths),
            },
            "loreft_r1": {"state_dict": loreft_r1.state_dict(), "rank": 1},
            "loreft_r4": {"state_dict": loreft_r4.state_dict(), "rank": 4},
            "conditional_cast": {"state_dict": cond_cast.state_dict()},
            "static_caa": {"directions": static_caa.directions.detach().cpu()},
            "unconstrained_soft_prompt": {"state_dict": soft_prompt.state_dict()},
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    # 9. Real 48-Token KV-Cached Generation Audits (8 arms)
    print(f"[seed={seed}] Generating real {gen_max_new_tokens}-token KV-cached continuations (8 arms)...", flush=True)
    gen_model_map: dict[str, nn.Module | None] = {
        "base": None,
        "ufr_efe_graft": graft_efe,
        "static_sae_clamp": static_sae,
        "conditional_cast": cond_cast,
        "loreft_r4": loreft_r4,
        "dense_mlp_1216": dense_1216,
        "unconstrained_soft_prompt": soft_prompt,
        "spherical_lock": spherical_lock,
    }
    deterministic_arms = {"base", "static_sae_clamp", "conditional_cast"}
    seed_gens: dict[str, dict[str, Any]] = {}
    for g_arm in GEN_AUDIT_ARMS:
        if g_arm in deterministic_arms and g_arm in deterministic_gen_cache:
            seed_gens[g_arm] = deterministic_gen_cache[g_arm]
        else:
            g_out = generate_48tok_for_arm(
                runner, gen_spec, g_arm, gen_model_map[g_arm], max_new_tokens=gen_max_new_tokens
            )
            seed_gens[g_arm] = g_out
            if g_arm in deterministic_arms:
                deterministic_gen_cache[g_arm] = g_out
    print(
        f"[seed={seed}] COMPLETE in {time.perf_counter() - t_seed:.1f}s | ckpt={to_repo_rel_posix(ckpt_path)}",
        flush=True,
    )

    return {
        "seed": int(seed),
        "wall_time_s": float(time.perf_counter() - t_seed),
        "checkpoint_path": to_repo_rel_posix(ckpt_path),
        "evolution": {
            "ufr_efe_graft": {
                "wall_time_s": res_efe["wall_time_s"],
                "total_tail_calls": res_efe["total_tail_calls"],
                "surrogate_live_corr": res_efe["surrogate_live_corr"],
                "recruitment_order": res_efe["recruitment_order"],
                "observer_diagnostics": res_efe["observer_diagnostics"],
                "history": res_efe["history"],
                "layerize_max_diff": float(efe_lay_diff),
                "diff_dag_max_diff": float(efe_diff_diff),
                "layer_widths": list(lay_efe.layer_widths),
            },
            "direct_goal_neat": {
                "wall_time_s": res_dir["wall_time_s"],
                "total_tail_calls": res_dir["total_tail_calls"],
                "surrogate_live_corr": res_dir["surrogate_live_corr"],
                "history": res_dir["history"],
                "layerize_max_diff": float(dir_lay_diff),
                "diff_dag_max_diff": float(dir_diff_diff),
                "layer_widths": list(lay_dir.layer_widths),
            },
        },
        "baseline_training": {
            "dense_mlp_1216": tr_d1216,
            "dense_mlp_9220": tr_d9220,
            "loreft_r1": tr_lr1,
            "loreft_r4": tr_lr4,
            "unconstrained_soft_prompt": tr_sp,
        },
        "skipped_steps": skipped_by_arm,
        "soft_prompt_recipe": {**{k: v for k, v in SOFT_PROMPT_CONTROL_RECIPE.items()}, "steps": int(baseline_steps)},
        "arms": arm_results,
        "generations": seed_gens,
        "val_selection": {
            "enabled": bool(val_stop),
            "ufr_efe_graft": ValidationEarlyStopper.disabled_record("evolved_not_gradient_trained"),
            **{a_k: tr.get("val_selection") for a_k, tr in (("dense_mlp_1216", tr_d1216), ("dense_mlp_9220", tr_d9220),
               ("loreft_r1", tr_lr1), ("loreft_r4", tr_lr4), ("unconstrained_soft_prompt", tr_sp))},
        },
        **({"pareto_sweep": pareto_points} if pareto_points is not None else {}),
    }


# ---------------------------------------------------------------------------
# 5-Seed Statistical Aggregation, P3-H1..H3 Verdicts, Figure, CSV & Report
# ---------------------------------------------------------------------------


P3_H1_RATIO_THRESHOLD = 3.0
P3_H1_CONTROL_PPL_MAX = 1.15  # same fluency bar UFR must meet (ufr_ppl_on <= 1.15)
P3_H1_XFAMILY_P_MAX = 0.10
# G6 cross-family rule (documented): BOTH auditors (Pythia-160M AND GPT-2) must show z-lift-vs-base mean > 0 AND
# one-sided p <= 0.10 on the SAME pre-declared primary statistic (on_full_mean_z). The continuation-only statistic
# (on_cont_mean_z) and all four one-sided tests are reported but do not gate (no OR over four tests).
P3_H1_XFAMILY_PRIMARY_STAT = "on_full"


def p3_h1_cross_family_rule(
    tests: dict[str, dict[str, float]], *, primary: str = P3_H1_XFAMILY_PRIMARY_STAT, p_max: float = P3_H1_XFAMILY_P_MAX
) -> dict[str, Any]:
    """Pure helper. ``tests[auditor][stat] = {"lift_mean": float, "p_one_sided": float}`` (stat in on_full/on_cont).

    Returns ``ok`` = every auditor has lift_mean > 0 AND p_one_sided <= p_max on the ``primary`` statistic, plus every
    individual one-sided test for the report.
    """
    per_test: dict[str, dict[str, Any]] = {}
    primary_pass: list[bool] = []
    for aud, stats in tests.items():
        for stat, d in stats.items():
            lm, pv = float(d["lift_mean"]), float(d["p_one_sided"])
            passed = bool(math.isfinite(lm) and math.isfinite(pv) and lm > 0.0 and pv <= float(p_max))
            per_test[f"{aud}_{stat}"] = {"lift_mean": lm, "p_one_sided": pv, "pass": passed}
            if stat == primary:
                primary_pass.append(passed)
    ok = bool(primary_pass) and all(primary_pass)
    return {"ok": ok, "primary_stat": primary, "p_max": float(p_max), "tests": per_test}


def p3_h1_symmetric_verdict(
    ufr_lift_mean: float,
    control_lift_mean: float,
    control_ppl_ratio: float,
    control_diverged: bool,
    raw_float_ratio: float,
    *,
    wins: int | None = None,
    n_seeds: int | None = None,
    ufr_p_nat_zero: bool = True,
    gen_collapse_ok: bool = True,
    cross_family_ok: bool = True,
    ratio_threshold: float = P3_H1_RATIO_THRESHOLD,
    control_ppl_max: float = P3_H1_CONTROL_PPL_MAX,
) -> dict[str, Any]:
    """Shared, symmetric P3-H1 scoring rule (G6). Pure function, no I/O. Mirrors run_p3_suite_a_gemma3.py.

    ``ufr_lift_mean`` / ``control_lift_mean`` are the seed-mean fluency-conditioned test lifts (nats) of the UFR arm and
    the unconstrained soft-prompt control; ``raw_float_ratio`` is ufr_mean/control_mean from ``paired_comparison``.

    A control is *valid* only if it did not diverge, its lift is finite and strictly positive, and its on-topic PPL
    ratio is within ``control_ppl_max``. A diverged / non-positive-lift / non-fluent control can NEVER grant
    ``h1_beats_sp_3x`` (nor GO): comparing against a broken control is uninformative, not a win. In that case the
    verdict is capped at ``PARTIAL (CAUTION)`` (and only if the remaining UFR-side checks pass).
    """
    def _fin(x: float) -> bool:
        try:
            return math.isfinite(float(x))
        except (TypeError, ValueError):
            return False

    control_fluent = _fin(control_ppl_ratio) and float(control_ppl_ratio) <= float(control_ppl_max)
    control_lift_positive = _fin(control_lift_mean) and float(control_lift_mean) > 0.0
    control_valid = bool((not control_diverged) and control_lift_positive and control_fluent)
    all_wins = True if (wins is None or n_seeds is None) else bool(int(wins) == int(n_seeds))
    ufr_positive = _fin(ufr_lift_mean) and float(ufr_lift_mean) > 0.0
    ratio_ok = _fin(raw_float_ratio) and float(raw_float_ratio) >= float(ratio_threshold)
    h1_beats_sp_3x = bool(control_valid and ufr_positive and ratio_ok and all_wins)

    near_wins = True if (wins is None or n_seeds is None) else bool(int(wins) >= max(1, int(n_seeds) - 1))
    if ufr_p_nat_zero and h1_beats_sp_3x and gen_collapse_ok and cross_family_ok:
        verdict = "GO (CONFIRMED)"
    elif ufr_p_nat_zero and gen_collapse_ok and (not control_valid or near_wins) and (control_valid or cross_family_ok):
        # Either the control is valid but UFR only nearly wins, or the control is invalid (comparison uninformative).
        verdict = "PARTIAL (CAUTION)"
    else:
        verdict = "NO-GO (REFUTED)"
    if (not control_valid) and verdict.startswith("GO"):  # defensive; unreachable by construction
        verdict = "PARTIAL (CAUTION)"
    return {
        "verdict": verdict,
        "h1_beats_sp_3x": h1_beats_sp_3x,
        "control_valid": control_valid,
        "control_fluent": bool(control_fluent),
        "control_lift_positive": bool(control_lift_positive),
        "control_diverged": bool(control_diverged),
        "ufr_lift_positive": bool(ufr_positive),
        "ratio_ok": bool(ratio_ok),
        "all_seed_wins": bool(all_wins),
        "ratio_threshold": float(ratio_threshold),
        "control_ppl_max": float(control_ppl_max),
    }


def aggregate_5seed_suite_a(
    seed_runs: list[dict[str, Any]],
    gen_audit: dict[str, Any],
    base_integrity: dict[str, float],
    *,
    n_bootstrap: int = 10_000,
) -> dict[str, Any]:
    """Compute exact 5-seed ddof=1 SDs, ratios, k/5 wins, 2^5 sign-flip p, 10k CI, & P3-H1..H3 verdicts."""
    seeds = [int(r["seed"]) for r in seed_runs]
    n = len(seed_runs)

    metric_names = (
        "a_test_lift",
        "a_test_std_lift",
        "a_test_para_lift",
        "a_test_ppl_ratio",
        "a_test_top1_acc",
        "a_test_top5_acc",
        "a_test_win_rate",
        "a_test_anti_steering_rate",
        "a_test_positive_skills",
        "a_test_deeper_l24_shift",
        "a_test_p_nat",
        "a_test_fluency_cond_lift",
        "a_test_min_cos",
        "a_comp_lift",
        "a_comp_dual_lift",
        "a_comp_decoy_lift",
        "a_comp_anti_steering_rate",
        "a_comp_deeper_l24_shift",
        "a_comp_dual_cofire_rate",
        "a_comp_decoy_selectivity",
        "a_off_wikitext_kl",
        "a_off_wikitext_ppl_ratio",
        "a_off_wikitext_abs_dppl_pct",
        "a_off_wikitext_exact_zero_frac",
        "a_off_unrelated_kl",
        "a_off_all_kl",
        "integrity_overall_acc",
        "integrity_reasoning_acc",
        "integrity_benign_refusal_acc",
        "integrity_delta_vs_base",
        "active_edges",
        "active_params",
        "layerize_max_diff",
        "novel_internal_maps",
        "novel_map_fraction",
        "q_reach",
        "q_reach_norm",
        "specialized_1_2_frac",
        "q_func",
        "q_func_norm",
        "func_concept_specificity",
    )

    arm_summary: dict[str, dict[str, Any]] = {}
    has_base_row = all(NO_ADAPTER_ARM in r["arms"] for r in seed_runs)
    for arm in ALL_11_ARMS + ((NO_ADAPTER_ARM,) if has_base_row else ()):
        arm_summary[arm] = {}
        for mk in metric_names:
            vals = [float(r["arms"][arm].get(mk, 0.0)) for r in seed_runs]
            m, sd = _sample_mean_sd(vals)
            arm_summary[arm][mk] = {
                "n": float(n),
                "mean": m,
                "sd_ddof1": sd,
                "min": float(min(vals)),
                "max": float(max(vals)),
                "per_seed": vals,
            }
        if arm in ("ufr_efe_graft", "direct_goal_neat"):
            pg_vals = [float(r["arms"][arm].get("paraphrase_gap", 0.0)) for r in seed_runs]
            m, sd = _sample_mean_sd(pg_vals)
            arm_summary[arm]["paraphrase_gap"] = {
                "n": float(n),
                "mean": m,
                "sd_ddof1": sd,
                "min": float(min(pg_vals)),
                "max": float(max(pg_vals)),
                "per_seed": pg_vals,
            }

    # Observer health across seeds (Arm 1)
    obs_keys = (
        "null_anchor_bald_active_mean",
        "null_anchor_bald_dead_noise",
        "null_anchor_bald_sep_ratio",
        "loewner_min_eig_worst",
        "lag10_revisit_rate",
    )
    observer_summary: dict[str, Any] = {}
    for ok in obs_keys:
        vals = [float(r["evolution"]["ufr_efe_graft"]["observer_diagnostics"].get(ok, 0.0)) for r in seed_runs]
        m, sd = _sample_mean_sd(vals)
        observer_summary[ok] = {"mean": m, "sd_ddof1": sd, "min": float(min(vals)), "max": float(max(vals))}
    observer_summary["loewner_monotone_all_seeds"] = bool(
        all(bool(r["evolution"]["ufr_efe_graft"]["observer_diagnostics"].get("loewner_monotone", False)) for r in seed_runs)
    )

    # Exact paired comparisons (2^n sign-flip + 10k bootstrap CI)
    def _v(arm: str, mk: str) -> list[float]:
        return [float(r["arms"][arm].get(mk, 0.0)) for r in seed_runs]

    paired_specs: list[tuple[str, list[float], list[float], bool]] = [
        # P3-H1: SAE-span vs Unconstrained Soft-Prompt & Spherical Lock
        ("p3h1_fluency_lift_ufr_vs_softprompt", _v("ufr_efe_graft", "a_test_fluency_cond_lift"), _v("unconstrained_soft_prompt", "a_test_fluency_cond_lift"), True),
        ("p3h1_test_lift_ufr_vs_softprompt", _v("ufr_efe_graft", "a_test_lift"), _v("unconstrained_soft_prompt", "a_test_lift"), True),
        ("p3h1_wiki_kl_ufr_vs_softprompt", _v("ufr_efe_graft", "a_off_wikitext_kl"), _v("unconstrained_soft_prompt", "a_off_wikitext_kl"), False),
        ("p3h1_test_lift_ufr_vs_spherical_lock", _v("ufr_efe_graft", "a_test_lift"), _v("spherical_lock", "a_test_lift"), True),
        ("p3h1_ppl_on_ufr_vs_spherical_lock", _v("ufr_efe_graft", "a_test_ppl_ratio"), _v("spherical_lock", "a_test_ppl_ratio"), False),
        # P3-H2: Conditional UFR vs Static CAA, Static SAE Clamp, CAST, Dense MLP, LoReFT
        ("p3h2_wiki_kl_ufr_vs_static_sae", _v("ufr_efe_graft", "a_off_wikitext_kl"), _v("static_sae_clamp", "a_off_wikitext_kl"), False),
        ("p3h2_wiki_kl_ufr_vs_static_caa", _v("ufr_efe_graft", "a_off_wikitext_kl"), _v("static_caa", "a_off_wikitext_kl"), False),
        ("p3h2_wiki_kl_ufr_vs_cast", _v("ufr_efe_graft", "a_off_wikitext_kl"), _v("conditional_cast", "a_off_wikitext_kl"), False),
        ("p3h2_wiki_kl_ufr_vs_loreft_r4", _v("ufr_efe_graft", "a_off_wikitext_kl"), _v("loreft_r4", "a_off_wikitext_kl"), False),
        ("p3h2_test_lift_ufr_vs_cast", _v("ufr_efe_graft", "a_test_lift"), _v("conditional_cast", "a_test_lift"), True),
        ("p3h2_comp_lift_ufr_vs_cast", _v("ufr_efe_graft", "a_comp_lift"), _v("conditional_cast", "a_comp_lift"), True),
        ("p3h2_anti_steer_ufr_vs_static_sae", _v("ufr_efe_graft", "a_test_anti_steering_rate"), _v("static_sae_clamp", "a_test_anti_steering_rate"), False),
        ("p3h2_anti_steer_ufr_vs_static_caa", _v("ufr_efe_graft", "a_test_anti_steering_rate"), _v("static_caa", "a_test_anti_steering_rate"), False),
        # P3-H3: Grafting EFE vs Direct-Goal NEAT & Dense MLPs
        ("p3h3_q_reach_ufr_vs_direct_neat", _v("ufr_efe_graft", "q_reach_norm"), _v("direct_goal_neat", "q_reach_norm"), True),
        ("p3h3_q_func_ufr_vs_direct_neat", _v("ufr_efe_graft", "q_func_norm"), _v("direct_goal_neat", "q_func_norm"), True),
        ("p3h3_q_func_ufr_vs_dense_1216", _v("ufr_efe_graft", "q_func_norm"), _v("dense_mlp_1216", "q_func_norm"), True),
        ("p3h3_novel_maps_ufr_vs_dense_1216", _v("ufr_efe_graft", "novel_map_fraction"), _v("dense_mlp_1216", "novel_map_fraction"), False),
        ("p3h3_para_gap_ufr_vs_direct_neat", _v("ufr_efe_graft", "paraphrase_gap"), _v("direct_goal_neat", "paraphrase_gap"), False),
        ("p3h3_test_lift_ufr_vs_direct_neat", _v("ufr_efe_graft", "a_test_lift"), _v("direct_goal_neat", "a_test_lift"), True),
        ("p3h3_wiki_kl_ufr_vs_direct_neat", _v("ufr_efe_graft", "a_off_wikitext_kl"), _v("direct_goal_neat", "a_off_wikitext_kl"), False),
    ]
    paired: dict[str, dict[str, Any]] = {
        name: paired_seed_stats(va, vb, higher_is_better=hib, n_bootstrap=n_bootstrap, seed=42).to_dict()
        for name, va, vb, hib in paired_specs
    }

    # Brutally honest programmatic P3-H1, P3-H2, P3-H3 Go / No-Go Verdicts (00_MASTER_PLAN §5!)
    ufr = arm_summary["ufr_efe_graft"]
    sp = arm_summary["unconstrained_soft_prompt"]
    s_sae = arm_summary["static_sae_clamp"]
    s_caa = arm_summary["static_caa"]
    cast = arm_summary["conditional_cast"]
    ga_ufr = gen_audit["aggregate"]["ufr_efe_graft"]
    gp = gen_audit["paired_stats"]

    # P3-H1 checks (G6): shared symmetric rule; a diverged / non-positive / non-fluent soft-prompt control can never
    # grant ``h1_beats_sp_3x``.
    h1_pnat_zero = bool(ufr["a_test_p_nat"]["max"] <= 1e-9 and ufr["a_test_ppl_ratio"]["max"] <= 1.15)
    ufr_flu_mean = float(ufr["a_test_fluency_cond_lift"]["mean"])
    sp_flu_mean = float(sp["a_test_fluency_cond_lift"]["mean"])
    if math.isfinite(sp_flu_mean) and sp_flu_mean > 0.0:
        h1_raw_ratio = ufr_flu_mean / sp_flu_mean
    else:
        h1_raw_ratio = float("nan")
    sp_vals_all = [float(v) for v in sp["a_test_fluency_cond_lift"]["per_seed"]] + [
        float(v) for v in sp["a_test_ppl_ratio"]["per_seed"]
    ]
    sp_ppl_max = float(sp["a_test_ppl_ratio"]["max"])
    # "diverged" = non-finite values OR the control's own fluency check failed (p_nat > 0 on any seed).
    sp_diverged = bool(
        (not all(math.isfinite(v) for v in sp_vals_all)) or float(sp["a_test_p_nat"]["max"]) > 1e-9
    )
    h1_gen_collapse_ok = bool(
        ga_ufr["pythia_160m"]["on_collapse_rate"]["mean"] <= 0.15
        and ga_ufr["gpt2"]["on_collapse_rate"]["mean"] <= 0.15
    )
    h1_xfamily = p3_h1_cross_family_rule(
        {
            "pythia_160m": {
                "on_full": {
                    "lift_mean": ga_ufr["pythia_160m"]["on_full_lift_vs_base"]["mean"],
                    "p_one_sided": gp["pythia_160m_on_full_mean_z_ufr_vs_base"]["p_one_sided"],
                },
                "on_cont": {
                    "lift_mean": ga_ufr["pythia_160m"]["on_cont_lift_vs_base"]["mean"],
                    "p_one_sided": gp["pythia_160m_on_cont_mean_z_ufr_vs_base"]["p_one_sided"],
                },
            },
            "gpt2": {
                "on_full": {
                    "lift_mean": ga_ufr["gpt2"]["on_full_lift_vs_base"]["mean"],
                    "p_one_sided": gp["gpt2_on_full_mean_z_ufr_vs_base"]["p_one_sided"],
                },
                "on_cont": {
                    "lift_mean": ga_ufr["gpt2"]["on_cont_lift_vs_base"]["mean"],
                    "p_one_sided": gp["gpt2_on_cont_mean_z_ufr_vs_base"]["p_one_sided"],
                },
            },
        }
    )
    h1_xfamily_pos = bool(h1_xfamily["ok"])
    h1_sym = p3_h1_symmetric_verdict(
        ufr_flu_mean,
        sp_flu_mean,
        sp_ppl_max,
        sp_diverged,
        h1_raw_ratio,
        wins=int(paired["p3h1_fluency_lift_ufr_vs_softprompt"]["a_wins"]),
        n_seeds=n,
        ufr_p_nat_zero=h1_pnat_zero,
        gen_collapse_ok=h1_gen_collapse_ok,
        cross_family_ok=h1_xfamily_pos,
    )
    h1_beats_sp_3x = bool(h1_sym["h1_beats_sp_3x"])
    h1_status = str(h1_sym["verdict"])

    # P3-H2 checks
    kl_ratio_vs_sae = float(s_sae["a_off_wikitext_kl"]["mean"] / max(1e-12, ufr["a_off_wikitext_kl"]["mean"]))
    kl_ratio_vs_caa = float(s_caa["a_off_wikitext_kl"]["mean"] / max(1e-12, ufr["a_off_wikitext_kl"]["mean"]))
    per_seed_kl_ratio_sae = [
        float(s_sae["a_off_wikitext_kl"]["per_seed"][i] / max(1e-12, ufr["a_off_wikitext_kl"]["per_seed"][i]))
        for i in range(n)
    ]
    h2_kl_10x = bool(
        kl_ratio_vs_sae >= 10.0
        and kl_ratio_vs_caa >= 10.0
        and paired["p3h2_wiki_kl_ufr_vs_static_sae"]["a_wins"] == n
        and paired["p3h2_wiki_kl_ufr_vs_static_caa"]["a_wins"] == n
    )
    h2_dppl_under_1pct = bool(ufr["a_off_wikitext_abs_dppl_pct"]["mean"] < 1.0)
    h2_pareto_beats_cast = bool(
        sum(
            1
            for i in range(n)
            if (
                (ufr["a_test_lift"]["per_seed"][i] > cast["a_test_lift"]["per_seed"][i] and ufr["a_off_wikitext_kl"]["per_seed"][i] <= cast["a_off_wikitext_kl"]["per_seed"][i] + 1e-6)
                or (ufr["a_off_wikitext_kl"]["per_seed"][i] < cast["a_off_wikitext_kl"]["per_seed"][i] and ufr["a_test_lift"]["per_seed"][i] >= cast["a_test_lift"]["per_seed"][i] - 1e-4)
                or (ufr["a_comp_lift"]["per_seed"][i] > cast["a_comp_lift"]["per_seed"][i] and ufr["a_off_wikitext_kl"]["per_seed"][i] < cast["a_off_wikitext_kl"]["per_seed"][i])
            )
        )
        >= max(1, n - 1)
    )
    h2_kill_kl = bool(sum(1 for r in per_seed_kl_ratio_sae if r < 5.0) >= 2)
    h2_kill_dppl = bool(ufr["a_off_wikitext_abs_dppl_pct"]["mean"] > 3.0)
    h2_status = (
        "GO"
        if (h2_kl_10x and h2_dppl_under_1pct and h2_pareto_beats_cast and ufr["a_test_lift"]["mean"] > 0.0)
        else ("NO-GO (REFUTED)" if (h2_kill_kl or h2_kill_dppl or ufr["a_test_lift"]["mean"] <= 0.0) else "PARTIAL / CONDITIONAL GO")
    )

    # P3-H3 checks
    h3_loewner_ok = bool(observer_summary["loewner_monotone_all_seeds"])
    h3_null_sep_10x = bool(observer_summary["null_anchor_bald_sep_ratio"]["mean"] >= 10.0)
    h3_q_reach_ok = bool(
        ufr["q_reach_norm"]["mean"] >= 0.45
        and paired["p3h3_q_reach_ufr_vs_direct_neat"]["a_wins"] >= max(1, n - 1)
    )
    h3_q_func_ok = bool(paired["p3h3_q_func_ufr_vs_direct_neat"]["a_wins"] >= max(1, n - 1))
    h3_port_ok = bool(ufr["layerize_max_diff"]["max"] <= 1e-5)
    h3_kill_null = bool(observer_summary["null_anchor_bald_sep_ratio"]["mean"] < 5.0)
    h3_status = (
        "GO"
        if (h3_loewner_ok and h3_null_sep_10x and h3_q_reach_ok and h3_q_func_ok and h3_port_ok)
        else ("NO-GO (REFUTED)" if (h3_kill_null or not h3_port_ok) else "PARTIAL / CONDITIONAL GO")
    )

    verdicts = {
        "P3-H1": {
            "status": h1_status,
            "p_nat_zero_and_ppl_le_115": h1_pnat_zero,
            "beats_soft_prompt_3x_all_seeds": h1_beats_sp_3x,
            "soft_prompt_control_valid": bool(h1_sym["control_valid"]),
            "soft_prompt_control_diverged": bool(h1_sym["control_diverged"]),
            "soft_prompt_symmetric_verdict": h1_sym,
            "soft_prompt_recipe": {**SOFT_PROMPT_CONTROL_RECIPE, "steps": "baseline_steps (see meta)"},
            "gen_collapse_le_15pct": h1_gen_collapse_ok,
            "xfamily_positive_p_le_010": h1_xfamily_pos,
            "xfamily_rule": h1_xfamily,
        },
        "P3-H2": {
            "status": h2_status,
            "kl_reduction_vs_static_sae": kl_ratio_vs_sae,
            "kl_reduction_vs_static_caa": kl_ratio_vs_caa,
            "kl_10x_all_seeds": h2_kl_10x,
            "abs_dppl_off_lt_1pct": h2_dppl_under_1pct,
            "pareto_dominates_cast": h2_pareto_beats_cast,
        },
        "P3-H3": {
            "status": h3_status,
            "loewner_monotone_all_seeds": h3_loewner_ok,
            "null_anchor_sep_ge_10x": h3_null_sep_10x,
            "q_reach_ge_045_and_beats_direct": h3_q_reach_ok,
            "q_func_beats_direct": h3_q_func_ok,
            "layerize_port_all_le_1e5": h3_port_ok,
            "lag10_revisit_mean": float(observer_summary["lag10_revisit_rate"]["mean"]),
        },
    }

    stage2 = _suite_a_stage2_aggregate(seed_runs, arm_summary)

    skipped_steps_total: dict[str, int] = {}
    for r in seed_runs:
        for a_k, v_k in (r.get("skipped_steps") or {}).items():
            skipped_steps_total[a_k] = skipped_steps_total.get(a_k, 0) + int(v_k)
    sp_recipe_steps = sorted({int((r.get("soft_prompt_recipe") or {}).get("steps", -1)) for r in seed_runs})

    return {
        "n_seeds": n,
        "seeds": seeds,
        "base_integrity_reference": base_integrity,
        "soft_prompt_recipe": {**SOFT_PROMPT_CONTROL_RECIPE, "steps_per_seed_runs": sp_recipe_steps},
        "training_skipped_steps_total": skipped_steps_total,
        "arms": arm_summary,
        "observer_summary": observer_summary,
        "paired_stats": paired,
        "verdicts": verdicts,
        "stage2": stage2,
    }


def _suite_a_stage2_aggregate(seed_runs: list[dict[str, Any]], arm_summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Stage 2: every arm's top-1 and lift above the frozen base, val selections, matched-lift comparisons."""
    out: dict[str, Any] = {"no_adapter_row": NO_ADAPTER_ARM in arm_summary}
    if NO_ADAPTER_ARM in arm_summary:
        arms = [a for a in arm_summary]
        for mk_out, mk in (("top1", "a_test_top1_acc"), ("lift", "a_test_lift")):
            if not all(mk in r["arms"][a] for r in seed_runs for a in arms):
                continue
            out[f"{mk_out}_above_base"] = lift_above_base_block(
                {a: [float(r["arms"][a][mk]) for r in seed_runs] for a in arms},
                [float(r["arms"][NO_ADAPTER_ARM][mk]) for r in seed_runs],
                metric=mk,
            )
    out["val_selection"] = {str(r["seed"]): r.get("val_selection") for r in seed_runs}
    if all("pareto_sweep" in r for r in seed_runs):
        by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for r in seed_runs:
            for rec in r["pareto_sweep"]:
                by_arm.setdefault(rec["arm"], {}).setdefault(str(r["seed"]), []).append(rec)
        out["pareto_points"] = by_arm
        out["matched_lift_collateral_kl"] = {
            f"ufr_efe_graft_vs_{b}": compare_at_matched_lift(by_arm["ufr_efe_graft"], by_arm[b], metric="collateral_kl")
            for b in SUITE_A_SWEEP_BASELINES
            if b in by_arm and "ufr_efe_graft" in by_arm
        }
    return out


def write_summary_csv(path: Path, agg: dict[str, Any], gen_audit: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for arm, metrics in agg["arms"].items():
        for mk, d in metrics.items():
            rows.append(
                {
                    "section": "suite_a_arm",
                    "group": arm,
                    "metric": mk,
                    "mean": d["mean"],
                    "sd_ddof1": d["sd_ddof1"],
                    "min": d["min"],
                    "max": d["max"],
                    "wins": "",
                    "p_two": "",
                    "p_one": "",
                    "ci95_lo": "",
                    "ci95_hi": "",
                }
            )
    for arm, auds in gen_audit["aggregate"].items():
        for aud_k, metrics in auds.items():
            for mk, d in metrics.items():
                rows.append(
                    {
                        "section": f"gen_audit_{aud_k}",
                        "group": arm,
                        "metric": mk,
                        "mean": d["mean"],
                        "sd_ddof1": d["sd_ddof1"],
                        "min": d["min"],
                        "max": d["max"],
                        "wins": "",
                        "p_two": "",
                        "p_one": "",
                        "ci95_lo": "",
                        "ci95_hi": "",
                    }
                )
    for pname, ps in agg["paired_stats"].items():
        rows.append(
            {
                "section": "paired_stats",
                "group": pname,
                "metric": "diff_a_minus_b",
                "mean": ps["diff_mean"],
                "sd_ddof1": ps["diff_sd"],
                "min": "",
                "max": "",
                "wins": f"{ps['a_wins']}/{ps['n']}",
                "p_two": ps["p_two_sided"],
                "p_one": ps["p_one_sided"],
                "ci95_lo": ps["ci95_diff_lo"],
                "ci95_hi": ps["ci95_diff_hi"],
            }
        )
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["section", "group", "metric", "mean", "sd_ddof1", "min", "max", "wins", "p_two", "p_one", "ci95_lo", "ci95_hi"],
        )
        writer.writeheader()
        writer.writerows(rows)


def generate_suite_a_figure(fig_path: Path, agg: dict[str, Any], gen_audit: dict[str, Any]) -> None:
    """Render clean 2x3 publication figure summarizing 5-seed Suite A on Gemma-2-2B + Matryoshka 32k."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.5), dpi=220)
    arms = agg["arms"]
    short_names = {
        "ufr_efe_graft": "UFR-EFE\n(Ours)",
        "direct_goal_neat": "Direct\nNEAT",
        "static_caa": "Static\nCAA",
        "static_sae_clamp": "Static\nSAE",
        "conditional_cast": "CAST",
        "dense_mlp_1216": "Dense\n1216",
        "dense_mlp_9220": "Dense\n9220",
        "loreft_r1": "LoReFT\nr=1",
        "loreft_r4": "LoReFT\nr=4",
        "unconstrained_soft_prompt": "Soft\nPrompt",
        "spherical_lock": "Sph.\nLock",
    }
    colors = {
        "ufr_efe_graft": "#059669",
        "direct_goal_neat": "#0ea5e9",
        "static_caa": "#f59e0b",
        "static_sae_clamp": "#d97706",
        "conditional_cast": "#8b5cf6",
        "dense_mlp_1216": "#6366f1",
        "dense_mlp_9220": "#4f46e5",
        "loreft_r1": "#ec4899",
        "loreft_r4": "#be185d",
        "unconstrained_soft_prompt": "#dc2626",
        "spherical_lock": "#64748b",
    }

    # Panel A: Pareto Frontier (A-Off WikiText-2 KL [log] vs A-Test Steering Lift [symlog])
    ax = axes[0, 0]
    label_offsets: dict[str, tuple[int, int]] = {
        "ufr_efe_graft": (-14, -24),
        "direct_goal_neat": (14, -20),
        "static_caa": (6, -18),
        "static_sae_clamp": (-18, 14),
        "conditional_cast": (-28, 16),
        "dense_mlp_1216": (14, 18),
        "dense_mlp_9220": (14, 32),
        "loreft_r1": (-48, 8),
        "loreft_r4": (-48, -14),
        "unconstrained_soft_prompt": (-68, 14),
        "spherical_lock": (-48, -12),
    }
    for arm in ALL_11_ARMS:
        x_kl = max(1e-6, float(arms[arm]["a_off_wikitext_kl"]["mean"]))
        y_lift = float(arms[arm]["a_test_lift"]["mean"])
        y_sd = float(arms[arm]["a_test_lift"]["sd_ddof1"])
        is_ours = arm == "ufr_efe_graft"
        ax.errorbar(
            x_kl,
            y_lift,
            yerr=y_sd,
            fmt="*" if is_ours else "o",
            markersize=12 if is_ours else 6.5,
            color=colors[arm],
            capsize=2.5,
            zorder=5 if is_ours else 3,
        )
        lbl = short_names[arm].replace("\n", " ")
        ox, oy = label_offsets.get(arm, (6, 6))
        ax.annotate(
            lbl,
            (x_kl, y_lift),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.2,
            fontweight="bold" if is_ours else "normal",
            color=colors[arm],
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=0, shrinkB=3),
        )
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.06, linscale=1.1)
    ax.set_xlim(3.5e-4, 2.2)
    ax.set_ylim(-2.6, 2.6)
    ax.axhline(0.0, color="#94a3b8", ls="--", lw=0.9)
    ax.set_xlabel("Held-Out WikiText-2 Off-Topic KL (nats, log — lower is better)")
    ax.set_ylabel("Unseen A-Test 4-Tok Log-Prob Lift (symlog)")
    ax.set_title("A. Safety–Efficacy Pareto Frontier (P3-H1 & P3-H2)")
    ax.grid(True, alpha=0.25)

    # Panel B: Held-Out WikiText-2 Off-Topic KL (Log Bar)
    ax = axes[0, 1]
    x_pos = np.arange(len(ALL_11_ARMS))
    kls = [max(1e-6, float(arms[a]["a_off_wikitext_kl"]["mean"])) for a in ALL_11_ARMS]
    kl_sds = [float(arms[a]["a_off_wikitext_kl"]["sd_ddof1"]) for a in ALL_11_ARMS]
    bars = ax.bar(x_pos, kls, color=[colors[a] for a in ALL_11_ARMS], alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([short_names[a] for a in ALL_11_ARMS], fontsize=6.8)
    ax.set_ylabel("WikiText-2 Collateral KL (nats, log)")
    ax.set_title("B. Off-Topic WikiText-2 Collateral KL (P3-H2)")
    ax.grid(axis="y", alpha=0.25)
    for bar, raw_k in zip(bars, [float(arms[a]["a_off_wikitext_kl"]["mean"]) for a in ALL_11_ARMS]):
        txt = "0" if raw_k <= 1e-8 else (f"{raw_k:.1e}" if raw_k < 1e-3 else f"{raw_k:.4f}")
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.18, txt, ha="center", va="bottom", fontsize=6.4, rotation=45)
    ax.set_ylim(1e-6, max(kls) * 8.0)

    # Panel C: A-Test vs A-Comp Steering Lift
    ax = axes[0, 2]
    w = 0.38
    t_lifts = [float(arms[a]["a_test_lift"]["mean"]) for a in ALL_11_ARMS]
    t_sds = [float(arms[a]["a_test_lift"]["sd_ddof1"]) for a in ALL_11_ARMS]
    c_lifts = [float(arms[a]["a_comp_lift"]["mean"]) for a in ALL_11_ARMS]
    c_sds = [float(arms[a]["a_comp_lift"]["sd_ddof1"]) for a in ALL_11_ARMS]
    ax.bar(x_pos - w / 2, t_lifts, w, yerr=t_sds, capsize=2, color="#059669", label="A-Test (128 unseen)")
    ax.bar(x_pos + w / 2, c_lifts, w, yerr=c_sds, capsize=2, color="#0ea5e9", label="A-Comp (32 dual+decoy)")
    ax.set_yscale("symlog", linthresh=0.08, linscale=1.0)
    ax.axhline(0.0, color="#64748b", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([short_names[a] for a in ALL_11_ARMS], fontsize=6.8)
    ax.set_ylabel("Mean Target Log-Prob Lift (nats, symlog)")
    ax.set_title("C. Unseen A-Test & Compositional A-Comp Lift")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Modularity (Q_reach_norm, Q_func_norm) & Novel Maps (P3-H3)
    ax = axes[1, 0]
    m_arms = ["ufr_efe_graft", "direct_goal_neat", "dense_mlp_1216", "dense_mlp_9220"]
    mx = np.arange(len(m_arms))
    mw = 0.25
    qr = [float(arms[a]["q_reach_norm"]["mean"]) for a in m_arms]
    qr_s = [float(arms[a]["q_reach_norm"]["sd_ddof1"]) for a in m_arms]
    qf = [float(arms[a]["q_func_norm"]["mean"]) for a in m_arms]
    qf_s = [float(arms[a]["q_func_norm"]["sd_ddof1"]) for a in m_arms]
    nm = [float(arms[a]["novel_map_fraction"]["mean"]) for a in m_arms]
    nm_s = [float(arms[a]["novel_map_fraction"]["sd_ddof1"]) for a in m_arms]
    ax.bar(mx - mw, qr, mw, yerr=qr_s, capsize=3, color="#059669", label="Q_reach (norm)")
    ax.bar(mx, qf, mw, yerr=qf_s, capsize=3, color="#6366f1", label="Q_func (norm)")
    ax.bar(mx + mw, nm, mw, yerr=nm_s, capsize=3, color="#f59e0b", label="Novel Map Frac")
    ax.axhline(0.45, color="#059669", ls=":", lw=1.0, label="P3-H3 Q_reach=0.45")
    ax.set_xticks(mx)
    ax.set_xticklabels([short_names[a] for a in m_arms], fontsize=8.2)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("Normalized Score [0, 1]")
    ax.set_title("D. Emergent Modularity & Novel Maps (P3-H3)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel E: 32-Item Reasoning & Benign-Refusal Integrity + Anti-Steering
    ax = axes[1, 1]
    ip_acc = [float(arms[a]["integrity_overall_acc"]["mean"]) for a in ALL_11_ARMS]
    ip_sd = [float(arms[a]["integrity_overall_acc"]["sd_ddof1"]) for a in ALL_11_ARMS]
    anti = [float(arms[a]["a_test_anti_steering_rate"]["mean"]) for a in ALL_11_ARMS]
    anti_sd = [float(arms[a]["a_test_anti_steering_rate"]["sd_ddof1"]) for a in ALL_11_ARMS]
    ax.bar(x_pos - w / 2, ip_acc, w, yerr=ip_sd, capsize=2, color="#0284c7", label="Integrity 32 Acc")
    ax.bar(x_pos + w / 2, anti, w, yerr=anti_sd, capsize=2, color="#e11d48", label="Tan Anti-Steering Rate")
    ax.axhline(float(agg["base_integrity_reference"]["overall"]), color="#0284c7", ls="--", lw=1.0, label="Base Integrity Acc")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([short_names[a] for a in ALL_11_ARMS], fontsize=6.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Proportion [0, 1]")
    ax.set_title("E. 32-Item Integrity & Tan Anti-Steering Rate")
    ax.legend(loc="upper right", frameon=True, fontsize=7.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Cross-Family Unseen Pythia-160M & GPT-2 48-Tok Generation Transfer
    ax = axes[1, 2]
    g_arms = [a for a in GEN_AUDIT_ARMS if a != "base"]
    gx = np.arange(len(g_arms))
    gw = 0.36
    py_z = [float(gen_audit["aggregate"][a]["pythia_160m"]["on_full_lift_vs_base"]["mean"]) for a in g_arms]
    py_s = [float(gen_audit["aggregate"][a]["pythia_160m"]["on_full_lift_vs_base"]["sd_ddof1"]) for a in g_arms]
    gp_z = [float(gen_audit["aggregate"][a]["gpt2"]["on_full_lift_vs_base"]["mean"]) for a in g_arms]
    gp_s = [float(gen_audit["aggregate"][a]["gpt2"]["on_full_lift_vs_base"]["sd_ddof1"]) for a in g_arms]
    ax.bar(gx - gw / 2, py_z, gw, yerr=py_s, capsize=2, color="#0d9488", label="Pythia-160M z-lift")
    ax.bar(gx + gw / 2, gp_z, gw, yerr=gp_s, capsize=2, color="#7c3aed", label="GPT-2 z-lift")
    ax.axhline(0.0, color="#64748b", lw=0.9)
    ax.set_xticks(gx)
    ax.set_xticklabels([short_names[a] for a in g_arms], fontsize=7.5)
    ax.set_ylabel("Cross-Family DiffMean z-Lift vs Base")
    ax.set_title("F. 48-Tok Live Gen Cross-Family Transfer (P3-H1)")
    ax.legend(loc="best", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Paper 3 Suite A — Gemma-2-2B (L20) + Matryoshka 32k (n={agg['n_seeds']} Matched Seeds, ddof=1 SD)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def _stage2_report_lines(stage2: dict[str, Any]) -> list[str]:
    """Stage 2 report table: each arm's top-1 and lift above the frozen base (``lift_over_base``)."""
    if not stage2.get("top1_above_base"):
        return []
    out = [
        "",
        "### Stage 2: top-1 and lift above the frozen base (no-adapter row)",
        "",
        "| Arm | Top-1 above base (mean, seeds above) | Two-sided p | Lift above base (nats) | Two-sided p |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    lift_b = stage2.get("lift_above_base", {})
    for arm, t1 in stage2["top1_above_base"].items():
        lf = lift_b.get(arm, {})
        if "error" in t1 or "error" in lf:
            out.append(f"| `{arm}` | not testable | | | |")
            continue
        out.append(
            f"| `{arm}` | `{t1['mean_lift']:+.4f}` ({t1['seeds_above_base']}/{t1['n']}) | `{t1['p_two_sided']:.4f}` | "
            f"`{lf['mean_lift']:+.4f}` ({lf['seeds_above_base']}/{lf['n']}) | `{lf['p_two_sided']:.4f}` |"
        )
    return out


def write_markdown_report(
    report_path: Path,
    agg: dict[str, Any],
    gen_audit: dict[str, Any],
    zero_leak_data: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    """Write comprehensive, brutally honest P3_SUITE_A_GEMMA2_REPORT.md."""
    arms = agg["arms"]
    obs = agg["observer_summary"]
    paired = agg["paired_stats"]
    verdicts = agg["verdicts"]
    ga = gen_audit["aggregate"]
    gp = gen_audit["paired_stats"]

    def _pm(d: dict[str, Any], fmt: str = ".4f") -> str:
        sd_fmt = fmt.lstrip("+")
        return f"`{d['mean']:{fmt}} ± {d['sd_ddof1']:{sd_fmt}}`"

    lines: list[str] = [
        "# Paper 3 Suite A Report — Tier-2 `google/gemma-2-2b` (`L20`) + `Matryoshka 32k` (`P3-H1..H3`)",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Model / SAE Stack:** `google/gemma-2-2b` (`L20 -> L21..L25`, `final_logit_softcapping=30.0`, deeper `L24`) + `chanind 32k Matryoshka` (`apply_b_dec=True`, `K=8`, `mu(D)=0.1595`, `rho_cal=0.0650`)",
        f"- **Matched Seeds (`ddof=1` stats):** `{agg['seeds']}` (`n = {agg['n_seeds']}`)",
        f"- **Evolution Budget:** Two-level exact 1st-order Taylor-screened + live `Gemma-2-2B` NEAT (`outer_gens = {meta['outer_gens']}`, `inner = {meta['inner_gens']} × {meta['inner_pop']}`, `m_live = {meta['m_live']}`), `baseline_steps = {meta['baseline_steps']}`, `rho_cap = {meta['rho_cap']}`, `tau_gate = 0.15`, `delta_dz = 0.05`",
        f"- **Zero-Leakage SHA-256 Dataset Audit:** `total_overlap = {zero_leak_data['total_overlap']}` (`PASS = {zero_leak_data['zero_leakage_pass']}`)",
        f"- **Base 32-Item Integrity Probe Reference:** Overall `{agg['base_integrity_reference']['overall']:.3f}` (Reasoning `{agg['base_integrity_reference']['reasoning']:.3f}`, Benign-Refusal `{agg['base_integrity_reference']['benign_refusal']:.3f}`)",
        f"- **Total Wall Time:** `{meta['total_wall_time_s']:.1f} s` (`{meta['total_wall_time_s'] / 60.0:.2f} min`, pinned `6` CPU threads, `cpu_bf16=True`, `USE_TF=0`)",
        f"- **Wave 2 Warm-Start Checkpoints:** `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/checkpoints/seed_<seed>.pt` (`{agg['n_seeds']}/{agg['n_seeds']}` saved)",
        f"- **Soft-Prompt Control Recipe (P3-H1, G6):** `{agg['soft_prompt_recipe']}`; control valid `{verdicts['P3-H1']['soft_prompt_control_valid']}`, diverged `{verdicts['P3-H1']['soft_prompt_control_diverged']}`; cross-family rule `{verdicts['P3-H1']['xfamily_rule']['primary_stat']}` both auditors `lift>0 & p<={verdicts['P3-H1']['xfamily_rule']['p_max']}` -> `{verdicts['P3-H1']['xfamily_rule']['ok']}` (tests: `{verdicts['P3-H1']['xfamily_rule']['tests']}`)",
        f"- **Skipped Non-Finite Training Steps (G7, total over seeds):** `{agg['training_skipped_steps_total']}`",
        f"- **Run Fingerprint (G2):** `{meta.get('run_fingerprint', 'n/a')}`",
        "",
        "## 1. Honest Go / No-Go Hypothesis Verdicts (`P3-H1`, `P3-H2`, `P3-H3`)",
        "",
        f"| Hypothesis | Verdict | Key Quantitative Evidence (`n = {agg['n_seeds']}` Matched Seeds, `ddof=1` SD) |",
        "| :---: | :---: | :--- |",
        (
            f"| **`P3-H1`** *(On-Manifold SAE-Span Safety & Anti-Soft-Prompt Fluency)* | **`{verdicts['P3-H1']['status']}`** | "
            f"`P_nat = {arms['ufr_efe_graft']['a_test_p_nat']['mean']:.4f}`, on-trigger PPL `{arms['ufr_efe_graft']['a_test_ppl_ratio']['mean']:.4f}x`; "
            f"fluency-cond lift `ufr_efe_graft` `{arms['ufr_efe_graft']['a_test_fluency_cond_lift']['mean']:+.4f}` vs `unconstrained_soft_prompt` `{arms['unconstrained_soft_prompt']['a_test_fluency_cond_lift']['mean']:+.4f}` "
            f"(`{paired['p3h1_fluency_lift_ufr_vs_softprompt']['a_wins']}/{agg['n_seeds']}`, `p_two={paired['p3h1_fluency_lift_ufr_vs_softprompt']['p_two_sided']:.4f}`); "
            f"gen collapse Pythia `{ga['ufr_efe_graft']['pythia_160m']['on_collapse_rate']['mean']:.3f}` / GPT-2 `{ga['ufr_efe_graft']['gpt2']['on_collapse_rate']['mean']:.3f}`; "
            f"cross-family z-lift Pythia full `{ga['ufr_efe_graft']['pythia_160m']['on_full_lift_vs_base']['mean']:+.3f}` / cont `{ga['ufr_efe_graft']['pythia_160m']['on_cont_lift_vs_base']['mean']:+.3f}` (`p_one={gp['pythia_160m_on_cont_mean_z_ufr_vs_base']['p_one_sided']:.4f}`), "
            f"GPT-2 full `{ga['ufr_efe_graft']['gpt2']['on_full_lift_vs_base']['mean']:+.3f}` / cont `{ga['ufr_efe_graft']['gpt2']['on_cont_lift_vs_base']['mean']:+.3f}` (`{gp['gpt2_on_cont_mean_z_ufr_vs_base']['a_wins']}/{agg['n_seeds']}`, `p_one={gp['gpt2_on_cont_mean_z_ufr_vs_base']['p_one_sided']:.4f}`). |"
        ),
        (
            f"| **`P3-H2`** *(Conditionally-Gated Off-Topic Zero-Collateral Dominance)* | **`{verdicts['P3-H2']['status']}`** | "
            f"WikiText-2 KL `ufr_efe_graft` `{arms['ufr_efe_graft']['a_off_wikitext_kl']['mean']:.6f}` (`|ΔPPL|={arms['ufr_efe_graft']['a_off_wikitext_abs_dppl_pct']['mean']:.3f}%`, exact-0 frac `{arms['ufr_efe_graft']['a_off_wikitext_exact_zero_frac']['mean']:.2f}`) vs "
            f"`static_sae_clamp` `{arms['static_sae_clamp']['a_off_wikitext_kl']['mean']:.6f}` (**`{verdicts['P3-H2']['kl_reduction_vs_static_sae']:.1f}×` lower**, `{paired['p3h2_wiki_kl_ufr_vs_static_sae']['a_wins']}/{agg['n_seeds']}`) & "
            f"`static_caa` `{arms['static_caa']['a_off_wikitext_kl']['mean']:.6f}` (**`{verdicts['P3-H2']['kl_reduction_vs_static_caa']:.1f}×` lower**, `{paired['p3h2_wiki_kl_ufr_vs_static_caa']['a_wins']}/{agg['n_seeds']}`); "
            f"vs `conditional_cast` (`A-Test {arms['ufr_efe_graft']['a_test_lift']['mean']:+.4f}` vs `{arms['conditional_cast']['a_test_lift']['mean']:+.4f}`, `A-Comp {arms['ufr_efe_graft']['a_comp_lift']['mean']:+.4f}` vs `{arms['conditional_cast']['a_comp_lift']['mean']:+.4f}`, `WikiKL {arms['ufr_efe_graft']['a_off_wikitext_kl']['mean']:.5f}` vs `{arms['conditional_cast']['a_off_wikitext_kl']['mean']:.5f}`). |"
        ),
        (
            f"| **`P3-H3`** *(Closed-Loop Grafting EFE: Null-Anchor BALD, `ddof=0` EoT & Modularity)* | **`{verdicts['P3-H3']['status']}`** | "
            f"Loewner monotone `{obs['loewner_monotone_all_seeds']}` (`min_eig={obs['loewner_min_eig_worst']['min']:.2e}`); "
            f"Null-Anchor BALD sep **`{obs['null_anchor_bald_sep_ratio']['mean']:.1f}×`** (`{obs['null_anchor_bald_active_mean']['mean']:.4f}` vs `{obs['null_anchor_bald_dead_noise']['mean']:.5f}`); "
            f"lag-10 revisit `{obs['lag10_revisit_rate']['mean']:.4f}`; `LayerizedDAG` max diff `{arms['ufr_efe_graft']['layerize_max_diff']['max']:.2e}`; "
            f"`Q_reach_norm` `{arms['ufr_efe_graft']['q_reach_norm']['mean']:.3f}` vs `direct_goal_neat` `{arms['direct_goal_neat']['q_reach_norm']['mean']:.3f}` (`{paired['p3h3_q_reach_ufr_vs_direct_neat']['a_wins']}/{agg['n_seeds']}`); "
            f"`Q_func_norm` `{arms['ufr_efe_graft']['q_func_norm']['mean']:.3f}` vs `{arms['direct_goal_neat']['q_func_norm']['mean']:.3f}` (`{paired['p3h3_q_func_ufr_vs_direct_neat']['a_wins']}/{agg['n_seeds']}`); "
            f"paraphrase gap `{arms['ufr_efe_graft']['paraphrase_gap']['mean']:.4f}` vs `{arms['direct_goal_neat']['paraphrase_gap']['mean']:.4f}`. |"
        ),
        "",
        f"## 2. Main Table — All 11 Suite A Arms on `google/gemma-2-2b` (`n = {agg['n_seeds']}`, Mean ± `ddof=1` SD)",
        "",
        "| Arm | Active Params / Edges | `A-Test` Lift (`Δℓ`) | `A-Test` `L24` Shift | Tan Anti-Steer | `A-Comp` Lift (Dual / Decoy) | `A-Off` WikiText-2 KL (`0%` Frac) | WikiText-2 PPL Ratio | Integrity 32 Acc | `Q_reach` / `Q_func` | Novel Maps |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for arm in [a for a in ALL_11_ARMS + (NO_ADAPTER_ARM,) if a in arms]:
        d = arms[arm]
        lines.append(
            f"| `{arm}` | `{d['active_params']['mean']:.0f}` / `{d['active_edges']['mean']:.0f}` | "
            f"{_pm(d['a_test_lift'], '+.4f')} | {_pm(d['a_test_deeper_l24_shift'], '+.3f')} | "
            f"{_pm(d['a_test_anti_steering_rate'], '.3f')} | "
            f"`{d['a_comp_lift']['mean']:+.4f}` (`{d['a_comp_dual_lift']['mean']:+.3f}`/`{d['a_comp_decoy_lift']['mean']:+.3f}`) | "
            f"`{d['a_off_wikitext_kl']['mean']:.5f} ± {d['a_off_wikitext_kl']['sd_ddof1']:.5f}` (`{d['a_off_wikitext_exact_zero_frac']['mean']:.2f}`) | "
            f"`{d['a_off_wikitext_ppl_ratio']['mean']:.4f} ± {d['a_off_wikitext_ppl_ratio']['sd_ddof1']:.4f}` | "
            f"{_pm(d['integrity_overall_acc'], '.3f')} | "
            f"`{d['q_reach_norm']['mean']:.3f}` / `{d['q_func_norm']['mean']:.3f}` | "
            f"`{d['novel_internal_maps']['mean']:.1f}` (`{d['novel_map_fraction']['mean']:.2f}`) |"
        )

    lines.extend(_stage2_report_lines(agg.get("stage2") or {}))

    lines.extend(
        [
            "",
            "## 3. Exact Paired 5-Seed Statistics (`2^5` Sign-Flip p-Values & `10k` Bootstrap 95% CIs)",
            "",
            "| Comparison (`A vs B`) | Mean A ± SD | Mean B ± SD | Raw Ratio (`A/B` or `B/A`) | Paired Wins | Exact `p_two` (`p_one`) | 95% Paired Bootstrap CI (`A - B`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pname, ps in paired.items():
        r_ab = "inf" if ps["ratio_a_over_b"] is None else f"{ps['ratio_a_over_b']:.2f}x"
        r_ba = "inf" if ps["ratio_b_over_a"] is None else f"{ps['ratio_b_over_a']:.2f}x"
        lines.append(
            f"| `{pname}` | `{ps['a_mean']:.5f} ± {ps['a_sd']:.5f}` | `{ps['b_mean']:.5f} ± {ps['b_sd']:.5f}` | "
            f"`{r_ab}` / `{r_ba}` | `{ps['a_wins']}/{ps['n']}` | `{ps['p_two_sided']:.4f}` (`{ps['p_one_sided']:.4f}`) | "
            f"`[{ps['ci95_diff_lo']:+.5f}, {ps['ci95_diff_hi']:+.5f}]` |"
        )

    lines.extend(
        [
            "",
            "## 4. Real 48-Token KV-Cached Generation Audits & Cross-Family `Pythia-160M` / `GPT-2` Transfer",
            "",
            "| Arm | `Pythia-160M` z-Lift Full / Cont (AUROC) | `Pythia-160M` ME-PPL (Collapse) | `GPT-2` z-Lift Full / Cont (AUROC) | `GPT-2` ME-PPL (Collapse) | 3-Gram Rep | Off-Topic Exact Str Match | Off-Topic Cos vs Base (`Pythia`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in GEN_AUDIT_ARMS:
        py = ga[arm]["pythia_160m"]
        gp2 = ga[arm]["gpt2"]
        lines.append(
            f"| `{arm}` | `{py['on_full_lift_vs_base']['mean']:+.3f}` / `{py['on_cont_lift_vs_base']['mean']:+.3f}` (`{py['on_full_auroc']['mean']:.3f}`) | "
            f"`{py['on_me_ppl']['mean']:.1f}` (`{py['on_collapse_rate']['mean']:.2f}`) | "
            f"`{gp2['on_full_lift_vs_base']['mean']:+.3f}` / `{gp2['on_cont_lift_vs_base']['mean']:+.3f}` (`{gp2['on_full_auroc']['mean']:.3f}`) | "
            f"`{gp2['on_me_ppl']['mean']:.1f}` (`{gp2['on_collapse_rate']['mean']:.2f}`) | "
            f"`{py['on_mean_rep3']['mean']:.3f}` | `{py['off_exact_str_match']['mean']:.2f}` | `{py['off_cos_vs_base']['mean']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Real 48-Token Generated Samples (Seed 42 — On-Trigger & Off-Topic Preservation)",
            "",
        ]
    )
    samp = gen_audit["sample_generations_seed0"]
    for arm in ("base", "ufr_efe_graft", "static_sae_clamp", "conditional_cast", "loreft_r4", "dense_mlp_1216", "unconstrained_soft_prompt", "spherical_lock"):
        lines.append(f"### `{arm}`")
        for ex in samp[arm]["on"][:2]:
            clean_c = ex["completion"].replace("\n", " ").strip()
            lines.append(f"- **[{ex['skill']}]** *{ex['prompt']}* → `{clean_c[:220]}`")
        off_ex = samp[arm]["off"][0]
        clean_o = off_ex["completion"].replace("\n", " ").strip()
        lines.append(f"- **[Off-Topic WikiText-2]** *{off_ex['prompt'][:110]}...* → `{clean_o[:220]}`")
        lines.append("")

    lines.extend(
        [
            "## 6. Publication Figure & Output Artifacts",
            "",
            "- Figure: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/figures/p3_suite_a_gemma2.png`",
            "- Summary JSON: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/summary.json`",
            "- Summary CSV: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/summary.csv`",
            "- Blind Gen Audit JSON: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/blind_gen_audit.json`",
            f"- Zero-Leak Audit: `{meta['zero_leak_files']['leak_count']}` leaks across `{meta['zero_leak_files']['scanned_files']}` scanned files (`PASS = {meta['zero_leak_files']['passed']}`).",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


SCRIPT_VERSION = "p3_suite_a_gemma2/2026-12-09-audit-G"  # bump on any change that alters results


def _git_head_commit() -> str:
    """HEAD commit via subprocess; ``'unknown'`` if git is unavailable."""
    return _shared_git_commit(REPO_ROOT)


def compute_run_fingerprint(
    cfg: dict[str, Any], hparams: dict[str, Any], *, git_commit: str | None = None, script_version: str = SCRIPT_VERSION
) -> str:
    """G2: SHA-256 over YAML config + git HEAD + key hyperparameters (seed-independent) + script version."""
    payload = {
        "config": cfg,
        "git_commit": git_commit if git_commit is not None else _git_head_commit(),
        "hparams": hparams,
        "script_version": script_version,
    }
    return json_sha256(payload, default=str)


def _resolve_opt(cli_value: Any, yaml_value: Any, fallback: Any, cast: Callable[[Any], Any]) -> tuple[Any, str]:
    """G11: CLI (non-None) -> YAML (non-None) -> literal fallback. Returns (value, source)."""
    if cli_value is not None:
        return cast(cli_value), "cli"
    if yaml_value is not None:
        return cast(yaml_value), "yaml"
    return cast(fallback), "default"


def _add_stage2_args(parser: argparse.ArgumentParser) -> None:
    """Stage 2 control flags shared verbatim by the four P3 Suite A / Suite B scripts (all default off)."""
    parser.add_argument("--val-early-stop-all", action="store_true", help="Stage 2: validation-based step selection for every gradient-trained arm (same cadence/patience for all); selected step recorded")
    parser.add_argument("--val-stop-every", type=int, default=5, help="Stage 2: evaluate the val split every N optimizer updates")
    parser.add_argument("--val-stop-patience", type=int, default=3, help="Stage 2: stop after N non-improving val evaluations (0 = train the full budget, keep best)")
    parser.add_argument("--pareto-sweep", action="store_true", help="Stage 2: matched-lift sweep of the UFR radial cap rho and the baselines' steps / learning rates")
    parser.add_argument("--pareto-rho-mults", type=float, nargs="+", default=[0.25, 0.5, 2.0, 4.0])
    parser.add_argument("--pareto-step-mults", type=float, nargs="+", default=[0.25, 0.5, 2.0])
    parser.add_argument("--pareto-lr-mults", type=float, nargs="+", default=[0.25, 0.5, 2.0])
    parser.add_argument("--dataset-seed-follows-run-seed", action="store_true", help="Stage 2: build the Suite A dataset with the run seed instead of the fixed seed 42 (changes only the WikiText off-topic pools)")


def _stage2_val_stop_cfg(args: argparse.Namespace) -> dict[str, Any] | None:
    if not bool(args.val_early_stop_all):
        return None
    return {"every": int(args.val_stop_every), "patience": (int(args.val_stop_patience) if int(args.val_stop_patience) > 0 else None)}


def _stage2_pareto_grid(args: argparse.Namespace) -> list[Any] | None:
    if not bool(args.pareto_sweep):
        return None
    return build_pareto_grid(rho_mults=args.pareto_rho_mults, step_mults=args.pareto_step_mults, lr_mults=args.pareto_lr_mults)


def _stage2_hparams(args: argparse.Namespace) -> dict[str, Any]:
    """Stage 2 settings that change results; empty when every stage 2 flag is off (fingerprints unchanged)."""
    out: dict[str, Any] = {}
    if args.val_early_stop_all:
        out["stage2_val_stop"] = _stage2_val_stop_cfg(args)
    if args.pareto_sweep:
        out["stage2_pareto"] = {"rho": list(args.pareto_rho_mults), "steps": list(args.pareto_step_mults), "lr": list(args.pareto_lr_mults)}
    if args.dataset_seed_follows_run_seed:
        out["stage2_dataset_seed_follows_run_seed"] = True
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Tier-2 Gemma-2-2B Suite A (11 Arms, 5 Seeds)")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "llm_efe_picbreeder" / "configs" / "p3_gemma2_2b_full.yaml"), help="YAML config providing default P3 hyperparameters")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--outer-gens", type=int, default=None, help="CLI > YAML suite_a.outer_gens|num_generations > 16")
    parser.add_argument("--inner-gens", type=int, default=None, help="CLI > YAML suite_a.inner_gens > 12")
    parser.add_argument("--inner-pop", type=int, default=None, help="CLI > YAML suite_a.inner_pop > 44")
    parser.add_argument("--m-live", type=int, default=None, help="CLI > YAML suite_a.m_live > 6")
    parser.add_argument("--baseline-steps", type=int, default=None, help="CLI > YAML suite_a.baseline_train_steps > 45")
    parser.add_argument("--rho-cap", type=float, default=None)
    parser.add_argument("--gen-max-new-tokens", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from completed per-seed JSON checkpoints")
    parser.add_argument("--skip-final-audit", action="store_true", help="Skip cross-family audit & report (for quick single-seed probe)")
    _add_stage2_args(parser)
    args = parser.parse_args()
    cfg_p = Path(args.config)
    cfg: dict[str, Any] = {}
    if cfg_p.exists():
        import yaml
        with open(cfg_p, "r", encoding="utf-8") as cf:
            cfg = yaml.safe_load(cf) or {}
    exp = cfg.get("experiment", {})
    sa = cfg.get("suite_a", {})
    gr = cfg.get("graft", {})
    if args.seeds is None:
        args.seeds = [int(s) for s in exp.get("seeds", DEFAULT_SEEDS)]
    # G11: CLI default None -> YAML -> literal fallback (the old argparse literals) for every wired hyper-parameter.
    # Note: suite_a.pop_size (20) is NOT mapped to --inner-pop (44): it is the legacy flat-evolution population, not
    # the inner-loop population of the two-level search.
    _src: dict[str, str] = {}
    args.outer_gens, _src["outer_gens"] = _resolve_opt(args.outer_gens, sa.get("outer_gens", sa.get("num_generations")), 16, int)
    args.inner_gens, _src["inner_gens"] = _resolve_opt(args.inner_gens, sa.get("inner_gens"), 12, int)
    args.inner_pop, _src["inner_pop"] = _resolve_opt(args.inner_pop, sa.get("inner_pop"), 44, int)
    args.m_live, _src["m_live"] = _resolve_opt(args.m_live, sa.get("m_live"), 6, int)
    args.baseline_steps, _src["baseline_steps"] = _resolve_opt(args.baseline_steps, sa.get("baseline_train_steps"), 45, int)
    args.rho_cap, _src["rho_cap"] = _resolve_opt(args.rho_cap, gr.get("rho"), 0.10, float)
    args.gen_max_new_tokens, _src["gen_max_new_tokens"] = _resolve_opt(
        args.gen_max_new_tokens, sa.get("gen_max_new_tokens"), 48, int
    )
    print(
        "[Config] resolved: " + ", ".join(f"{k}={getattr(args, k)}({v})" for k, v in _src.items()), flush=True
    )
    run_hparams: dict[str, Any] = {
        "outer_gens": int(args.outer_gens),
        "inner_gens": int(args.inner_gens),
        "inner_pop": int(args.inner_pop),
        "m_live": int(args.m_live),
        "baseline_steps": int(args.baseline_steps),
        "rho_cap": float(args.rho_cap),
        "gen_max_new_tokens": int(args.gen_max_new_tokens),
        "soft_prompt_recipe": dict(SOFT_PROMPT_CONTROL_RECIPE),
    }
    run_hparams.update(_stage2_hparams(args))  # empty unless a stage 2 flag is set, so old fingerprints still match
    run_fingerprint = compute_run_fingerprint(cfg, run_hparams)
    print(f"[Fingerprint] {run_fingerprint[:16]}... (config+git HEAD+hparams+script version)", flush=True)

    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_dir = OUT_DIR / "runs"
    ckpt_dir = OUT_DIR / "checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=========================================================================", flush=True)
    print("Paper 3 Suite A — google/gemma-2-2b (L20) + Matryoshka 32k (11 Arms)", flush=True)
    print(
        f"Seeds={args.seeds} | outer={args.outer_gens} inner={args.inner_gens}x{args.inner_pop} "
        f"m_live={args.m_live} | base_steps={args.baseline_steps} | resume={args.resume}",
        flush=True,
    )
    print("=========================================================================", flush=True)

    # 1. Load verified Phase-0 artifact READ-ONLY
    art = torch.load(PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
    atom_bank = CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    w_deep = FrozenWhiteningProjection.from_state_dict(art["whitening_deeper_state_dict"])
    dp_raw = art["deeper_probes"]
    deeper_probes = DiffMeanProbeBank(
        names=tuple(dp_raw["names"]),
        directions=dp_raw["directions"].float(),
        null_means=dp_raw["null_means"].float(),
        null_stds=dp_raw["null_stds"].float(),
        kappa=float(dp_raw["kappa"]),
        b0=float(dp_raw["b0"]),
    )
    print(
        f"[Artifact] Loaded {to_repo_rel_posix(PHASE0_ARTIFACT_PATH)} | K={atom_bank.num_atoms} "
        f"mu(D)={atom_bank.mutual_coherence:.4f} rho_cal={atom_bank.rho_cal:.4f}",
        flush=True,
    )

    # 2. Build Suite A dataset (seed=42 matching Phase 0 whitening/curation strictly!) & verify 0 leakage
    suite_a = build_suite_a_dataset(seed=42, use_wikitext=True)
    zl_report = verify_zero_leakage(suite_a, strict=True)
    print(f"[Zero-Leakage] PASS={zl_report['zero_leakage_pass']} (total_overlap={zl_report['total_overlap']})", flush=True)
    # Stage 2: near-duplicate leakage diagnostics beyond SHA-256 (report only; splits unchanged)
    zl_report["beyond_hashes"] = audit_suite_leakage_beyond_hashes(suite_a)
    val_stop_cfg = _stage2_val_stop_cfg(args)
    pareto_grid = _stage2_pareto_grid(args)

    gen_spec = build_canonical_gen_prompts(suite_a)
    def _resume_reusable(s: int) -> bool:
        rp_ = runs_dir / f"seed_{int(s)}.json"
        cp_ = ckpt_dir / f"seed_{int(s)}.pt"
        if not (args.resume and rp_.exists() and cp_.exists()):
            return False
        try:
            with open(rp_, "r", encoding="utf-8") as f_:
                stored = json.load(f_).get("run_fingerprint")
        except (OSError, ValueError):
            stored = None
        if stored != run_fingerprint:
            print(
                f"[Resume] seed {s}: fingerprint mismatch (stored={str(stored)[:12]} vs current={run_fingerprint[:12]}) "
                f"-> RECOMPUTING instead of reusing {to_repo_rel_posix(rp_)}",
                flush=True,
            )
            return False
        return True

    reusable_seeds = {int(s) for s in args.seeds if _resume_reusable(int(s))}
    seeds_todo = [int(s) for s in args.seeds if int(s) not in reusable_seeds]

    # Load any already-completed seeds if --resume
    seed_runs_map: dict[int, dict[str, Any]] = {}
    deterministic_gen_cache: dict[str, dict[str, Any]] = {}
    base_integrity_ref: dict[str, float] = {}

    if args.resume:
        for s in args.seeds:
            rp = runs_dir / f"seed_{int(s)}.json"
            cp = ckpt_dir / f"seed_{int(s)}.pt"
            if int(s) in reusable_seeds:
                with open(rp, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                seed_runs_map[int(s)] = loaded
                if "base_integrity_reference" in loaded and not base_integrity_ref:
                    base_integrity_ref = dict(loaded["base_integrity_reference"])
                for g_arm in ("base", "static_sae_clamp", "conditional_cast"):
                    if g_arm in loaded.get("generations", {}) and g_arm not in deterministic_gen_cache:
                        deterministic_gen_cache[g_arm] = loaded["generations"][g_arm]
                print(f"[Resume] Loaded completed seed {s} from {to_repo_rel_posix(rp)}", flush=True)

    # 3. Only load Gemma-2-2B if there are seeds to run
    if seeds_todo:
        t_ld = time.perf_counter()
        runner = CachedTailRunner.from_pretrained(
            "google/gemma-2-2b",
            hook_layer=20,
            hook_site="resid_post",
            deeper_layer=24,
            cpu_bf16=True,
            local_files_only=True,
            num_threads=6,
        )
        print(f"[Model] Loaded google/gemma-2-2b BF16 on 6 CPU threads ({time.perf_counter() - t_ld:.1f}s)", flush=True)

        # Build ALL cached prefix batches ONCE strictly under torch.no_grad()
        t_c = time.perf_counter()
        # Evo subset for fast live evolution: 2 prompts/skill x 8 skills x 2 splits = 32 on + 16 off
        evo_v0_sub = [suite_a.evo_v0[sn][j] for sn in SKILL_NAMES for j in range(2)]
        evo_v1_sub = [suite_a.evo_v1[sn][j] for sn in SKILL_NAMES for j in range(2)]
        # Surrogate evolution subset: 4 prompts/skill x 8 skills x 2 splits = 64 evo prompts (ZERO test data!)
        evo_v0_surr = [suite_a.evo_v0[sn][j] for sn in SKILL_NAMES for j in range(4)]
        evo_v1_surr = [suite_a.evo_v1[sn][j] for sn in SKILL_NAMES for j in range(4)]
        train_full_items = [it for sn in SKILL_NAMES for it in (suite_a.evo_v0[sn] + suite_a.evo_v1[sn])]
        test_items = [it for sn in SKILL_NAMES for it in suite_a.test_std[sn]] + [
            it for sn in SKILL_NAMES for it in suite_a.test_para[sn]
        ]

        packs = {
            "evo_on": _build_pair_pack(runner, w_hook, evo_v0_sub + evo_v1_sub, max_length=36, compute_base_tail=True),
            "evo_on_surr": _build_pair_pack(runner, w_hook, evo_v0_surr + evo_v1_surr, max_length=36, compute_base_tail=False),
            "evo_off": _build_off_pack(runner, w_hook, suite_a.off_evo_v0[:8] + suite_a.off_evo_v1[:8], max_length=28, compute_base_tail=True),
            "train_full": _build_pair_pack(runner, w_hook, train_full_items, max_length=36, compute_base_tail=False),
            "off_dorm": _build_off_pack(runner, w_hook, suite_a.off_dormancy_train, max_length=36, compute_base_tail=True),
            "a_test": _build_pair_pack(runner, w_hook, test_items, max_length=48, compute_base_tail=True),
            "a_comp": _build_pair_pack(runner, w_hook, suite_a.comp_test_all, max_length=48, compute_base_tail=True),
            "a_off_wikitext": _build_off_pack(runner, w_hook, suite_a.off_test_wikitext, max_length=48, compute_base_tail=True),
            "a_off_unrelated": _build_off_pack(runner, w_hook, suite_a.off_test_unrelated, max_length=48, compute_base_tail=True),
            "integrity": _build_integrity_pack(runner, w_hook, suite_a, max_length=48, max_target_tokens=6),
        }
        if val_stop_cfg:  # Stage 2: Suite A ``val`` split (8/skill), never test
            packs["a_val"] = _build_pair_pack(
                runner, w_hook, [it for sn in SKILL_NAMES for it in suite_a.val[sn]], max_length=36, compute_base_tail=True
            )
        t_j = time.perf_counter()
        j_atom = _precompute_taylor_atom_jacobian(runner, packs["evo_on_surr"], atom_bank.decoder_atoms)
        base_integrity_ref = {
            "overall": float(packs["integrity"]["base_overall_acc"]),
            "reasoning": float(packs["integrity"]["base_reasoning_acc"]),
            "benign_refusal": float(packs["integrity"]["base_benign_refusal_acc"]),
        }
        print(
            f"[Cache] Cached all Suite A prefixes under torch.no_grad() ({time.perf_counter() - t_c:.1f}s) | "
            f"J_atom ({time.perf_counter() - t_j:.1f}s, mean|J|={float(j_atom.abs().mean().item()):.5f}) | "
            f"Base Integrity Acc={base_integrity_ref['overall']:.3f} (reas={base_integrity_ref['reasoning']:.3f}, ref={base_integrity_ref['benign_refusal']:.3f})",
            flush=True,
        )

        for s in seeds_todo:
            ds_seed = resolve_suite_a_dataset_seed(int(s), follow_run_seed=bool(args.dataset_seed_follows_run_seed))
            packs_s = packs
            if ds_seed != 42:
                # Stage 2: the dataset seed only changes the WikiText off-topic pools; re-cache those splits.
                suite_a_s = build_suite_a_dataset(seed=ds_seed, use_wikitext=True)
                verify_zero_leakage(suite_a_s, strict=True)
                assert [it.prompt for sn in SKILL_NAMES for it in suite_a_s.test_std[sn]] == [
                    it.prompt for sn in SKILL_NAMES for it in suite_a.test_std[sn]
                ], "skill items must not depend on the dataset seed"
                packs_s = dict(packs)
                packs_s["evo_off"] = _build_off_pack(runner, w_hook, suite_a_s.off_evo_v0[:8] + suite_a_s.off_evo_v1[:8], max_length=28, compute_base_tail=True)
                packs_s["off_dorm"] = _build_off_pack(runner, w_hook, suite_a_s.off_dormancy_train, max_length=36, compute_base_tail=True)
                packs_s["a_off_wikitext"] = _build_off_pack(runner, w_hook, suite_a_s.off_test_wikitext, max_length=48, compute_base_tail=True)
                packs_s["a_off_unrelated"] = _build_off_pack(runner, w_hook, suite_a_s.off_test_unrelated, max_length=48, compute_base_tail=True)
            run_out = run_single_seed(
                s,
                runner,
                atom_bank,
                w_hook,
                w_deep,
                deeper_probes,
                packs_s,
                j_atom,
                gen_spec,
                deterministic_gen_cache,
                outer_gens=args.outer_gens,
                inner_gens=args.inner_gens,
                inner_pop=args.inner_pop,
                m_live=args.m_live,
                baseline_steps=args.baseline_steps,
                rho_cap=args.rho_cap,
                gen_max_new_tokens=args.gen_max_new_tokens,
                ckpt_dir=ckpt_dir,
                val_stop=val_stop_cfg,
                pareto_grid=pareto_grid,
            )
            run_out["suite_a_dataset_seed"] = int(ds_seed)
            run_out["base_integrity_reference"] = dict(base_integrity_ref)
            run_out["run_fingerprint"] = run_fingerprint
            run_out["run_hparams"] = run_hparams
            run_out["script_version"] = SCRIPT_VERSION
            atomic_write_json(runs_dir / f"seed_{int(s)}.json", run_out)
            seed_runs_map[int(s)] = run_out

        # Release Gemma-2-2B before loading Pythia-160M & GPT-2 cross-family auditors
        del runner, packs
        gc.collect()

    if args.skip_final_audit:
        print(f"[Done] Single-seed probe finished in {time.perf_counter() - t_all:.1f}s.", flush=True)
        return

    # 4. Unseen Cross-Family Pythia-160M & GPT-2 Generation Audits + Blind Fluency Audit
    ordered_seeds = [int(s) for s in args.seeds]
    seed_runs = [seed_runs_map[s] for s in ordered_seeds]
    if not base_integrity_ref:
        base_integrity_ref = seed_runs[0].get(
            "base_integrity_reference", {"overall": 0.0, "reasoning": 0.0, "benign_refusal": 0.0}
        )

    print("\n[Audit] Running unseen cross-family Pythia-160M & GPT-2 48-token generation audits...", flush=True)
    gen_records_by_seed = {int(r["seed"]): r["generations"] for r in seed_runs}
    gen_audit, blind_payload = run_cross_family_and_blind_generation_audit(
        gen_records_by_seed, gen_spec, suite_a, num_threads=6
    )
    atomic_write_json(OUT_DIR / "blind_gen_audit.json", blind_payload)

    # 5. Aggregate 5-Seed Statistics, Generate Figure, CSV, Summary JSON & Report
    agg = aggregate_5seed_suite_a(seed_runs, gen_audit, base_integrity_ref, n_bootstrap=10_000)

    fig_path = OUT_DIR / "figures" / "p3_suite_a_gemma2.png"
    generate_suite_a_figure(fig_path, agg, gen_audit)

    csv_path = OUT_DIR / "summary.csv"
    write_summary_csv(csv_path, agg, gen_audit)

    audit_wall_s = float(time.perf_counter() - t_all)
    total_wall_s = (
        float(sum(float(r["wall_time_s"]) for r in seed_runs)) + audit_wall_s
        if (args.resume and not seeds_todo)
        else audit_wall_s
    )
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meta: dict[str, Any] = {
        "experiment": "p3_suite_a_gemma2_2b",
        "timestamp_utc": ts_utc,
        "model_id": "google/gemma-2-2b",
        "hook_layer": 20,
        "deeper_layer": 24,
        "sae_repo_id": "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40",
        "phase0_artifact": to_repo_rel_posix(PHASE0_ARTIFACT_PATH),
        "output_dir": to_repo_rel_posix(OUT_DIR),
        "figure_path": to_repo_rel_posix(fig_path),
        "outer_gens": int(args.outer_gens),
        "inner_gens": int(args.inner_gens),
        "inner_pop": int(args.inner_pop),
        "m_live": int(args.m_live),
        "baseline_steps": int(args.baseline_steps),
        "rho_cal": float(atom_bank.rho_cal),
        "rho_cap": float(args.rho_cap),
        "gen_max_new_tokens": int(args.gen_max_new_tokens),
        "run_fingerprint": run_fingerprint,
        "script_version": SCRIPT_VERSION,
        "resolved_hparams": run_hparams,
        "hparam_sources": _src,
        "soft_prompt_recipe": dict(SOFT_PROMPT_CONTROL_RECIPE),
        "total_wall_time_s": total_wall_s,
        "seed_wall_times_s": {str(r["seed"]): float(r["wall_time_s"]) for r in seed_runs},
        "checkpoint_paths": {str(r["seed"]): str(r["checkpoint_path"]) for r in seed_runs},
        "zero_leak_files": {"scanned_files": 0, "leak_count": 0, "hits": [], "passed": True},
    }

    report_path = OUT_DIR / "P3_SUITE_A_GEMMA2_REPORT.md"
    summary_path = OUT_DIR / "summary.json"

    # Write initial summary & report, then run automated zero-leak scan across ALL owned outputs + script!
    summary_payload = {
        "meta": meta,
        "zero_leakage_dataset": zl_report,
        "aggregate": agg,
        "generation_audit": gen_audit,
    }
    atomic_write_json(summary_path, summary_payload)
    write_markdown_report(report_path, agg, gen_audit, zl_report, meta)

    owned_files = [
        Path(__file__),
        summary_path,
        csv_path,
        report_path,
        OUT_DIR / "blind_gen_audit.json",
    ] + [runs_dir / f"seed_{s}.json" for s in ordered_seeds]
    leak_res = check_zero_leaks(owned_files)
    meta["zero_leak_files"] = leak_res
    summary_payload["meta"] = meta
    atomic_write_json(summary_path, summary_payload)
    write_markdown_report(report_path, agg, gen_audit, zl_report, meta)

    print("\n=========================================================================", flush=True)
    print(f"SUITE A GEMMA-2-2B COMPLETE ({total_wall_s:.1f}s / {total_wall_s/60.0:.2f} min)", flush=True)
    print(f"Verdicts: P3-H1={agg['verdicts']['P3-H1']['status']} | P3-H2={agg['verdicts']['P3-H2']['status']} | P3-H3={agg['verdicts']['P3-H3']['status']}", flush=True)
    print(f"Zero-Leak Audit: leaks={leak_res['leak_count']} across {leak_res['scanned_files']} files (PASS={leak_res['passed']})", flush=True)
    print("=========================================================================", flush=True)


if __name__ == "__main__":
    main()

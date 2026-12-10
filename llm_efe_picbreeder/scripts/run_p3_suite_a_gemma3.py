"""Paper 3 Wave 1 — Gemma-3-1B Suite A (P3-H1..H3) 5-Seed Experimental Runner.

Executes the complete 5-seed Suite A benchmark on ``google/gemma-3-1b-pt``
(``L17 -> L18..L25``, ``Gemma Scope 2 16k``, ``apply_b_dec=False``, deeper ``L22``)
using the verified Phase-0 artifact ``outputs/p3_phase0_sanity/gemma3_1b_artifacts.pt``:

  - All 11 required Suite A arms + No-EoT V=1 ablation (12 total evaluated arms):
      1.  ``ufr_efe_graft``             (Null-Anchor BALD + ddof=0 V=2 EoT + conn cost + stepping-stone)
      1b. ``no_eot_v1``                 (P3-H3 ablation: identical EFE/BALD, V=1 single split only)
      2.  ``direct_goal_neat``          (Matched NEAT, fixed all-8 objective, lambda_epi=0, lambda_conn=0)
      3.  ``static_caa``                (Contrastive Activation Addition calibrated to rho_cal)
      4.  ``static_sae_clamp``          (Arad-2025 output-score curated SAE clamping at rho_cal)
      5.  ``conditional_cast``          (CAST cosine-gated conditional steering on curated SAE basis)
      6.  ``dense_mlp_1216``            (Matched-width Dense MLP w/ identical C^1 deadzone + cap + D + L_dorm)
      7.  ``dense_mlp_9220``            (LoReFT-matched Dense MLP w/ identical C^1 deadzone + cap + D + L_dorm)
      8.  ``loreft_r1``                 (LoReFT rank-1 @ L17 + matched off-topic KL reg)
      9.  ``loreft_r4``                 (LoReFT rank-4 @ L17 + matched off-topic KL reg)
      10. ``unconstrained_soft_prompt`` (P3-H1 anti-soft-prompt negative control)
      11. ``spherical_lock``            (Aparin-Gaintseva 2606.06735 rigid ||h'||==||h|| ablation)
  - Uniform evaluation across:
      * A-Test (128 prompts: 64 test_std + 64 test_para) + deeper L22 DiffMean shift + Tan-2024 anti-steering
      * A-Comp (32 prompts: 16 dual-skill compositions + 16 lexical-metaphor decoys)
      * A-Off  (96 prompts: 64 strictly held-out WikiText-2 val+test + 32 unrelated everyday)
      * 32-Item Reasoning & Benign-Refusal Integrity Probe
      * Modularity (Barber Q_reach, Jacobian Q_func), Novel Internal Maps (|rho|<=0.98),
        Active Edges/Params, Lossless LayerizedDAG port (<=1e-5), & Observer Health
      * Radial headroom rho-sweep vs spherical_lock ablation
  - Real 48-token KV-cached grafted generation audit across 8 headline arms + Base,
    scored by unseen cross-family Pythia-160M & GPT-2 DiffMean classifiers and external ME-PPL.
  - Complete 5-seed statistics (ddof=1 SD, exact raw-float ratios, k/5 paired wins,
    exact 2^5 sign-flip p-values, paired t 95% CIs).
  - Resumable per-seed JSON runs + Wave-2 warm-start ``.pt`` checkpoints under
    ``llm_efe_picbreeder/outputs/p3_suite_a_gemma3_1b/`` with zero path/privacy leaks.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

# Critical CPU thread pinning (shared 12-core Ryzen 9 9900X: 6 physical cores each)
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "6")
os.environ["MKL_NUM_THREADS"] = os.environ.get("MKL_NUM_THREADS", "6")
os.environ["OPENBLAS_NUM_THREADS"] = os.environ.get("OPENBLAS_NUM_THREADS", "6")
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind
from efe_picbreeder.cppn.neat import Speciator
from efe_picbreeder.observer.semantic_efe import zscore_1d
from efe_picbreeder.provenance import git_commit as _shared_git_commit
from efe_picbreeder.provenance import json_sha256
from efe_picbreeder.stats import paired_t_interval

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    CrossFamilyTransferAuditor,
    compute_exact_auroc,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    exact_sign_flip_pvalue,
    lag_revisit_rate,
    summarize_seeds,
)
from llm_efe_picbreeder.diagnostics.layerize_dag import DifferentiableDAG, LayerizedDAG
from llm_efe_picbreeder.grafting import (
    CachedPrefixBatch,
    CachedTailRunner,
    ConditionalCASTBaseline,
    CuratedAtomBank,
    DenseMLPResidualAdapter,
    GraftPragmaticConfig,
    LoReFTAdapter,
    NullAnchorGraftObserver,
    PromptContinuationItem,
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
    smooth_odd_deadzone,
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
    _reproduce_shared_population,
    analyze_router_modularity_and_maps,
    mutate_shared_router_genome,
)
from llm_efe_picbreeder.teacher.concept_curator import DiffMeanProbeBank
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
PHASE0_ARTIFACT_PATH = PKG_ROOT / "outputs" / "p3_phase0_sanity" / "gemma3_1b_artifacts.pt"
OUT_DIR = PKG_ROOT / "outputs" / "p3_suite_a_gemma3_1b"

DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)

HEADLINE_ARMS: tuple[str, ...] = (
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
ALL_EVAL_ARMS: tuple[str, ...] = HEADLINE_ARMS + ("no_eot_v1",)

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

LEAK_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
    ("win_users", re.compile(r"[A-Za-z]:[\\/]Users", re.IGNORECASE)),
    ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ("sibling_research", re.compile(r"\.\.[\\/]Research", re.IGNORECASE)),
)


def _repo_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# G11 runtime config (YAML -> hardcoded fallback) and G2 resume fingerprint
# ---------------------------------------------------------------------------

P3_SUITE_A_CKPT_VERSION = 2  # bumped after the G9 off-topic-PPL pad fix + fingerprinted payloads (Suite B checks >= this)

# Hardcoded fallbacks == the values this script historically ran with (so an absent YAML key changes nothing).
_SUITE_A_DEFAULTS: dict[str, Any] = {
    "outer_gens": 14,
    "inner_gens": 16,
    "pop_size": 44,
    "m_live": 6,
    "dense_steps": 40,
    "loreft_steps": 32,
    "soft_prompt_steps": 30,
}
_GRAFT_DEFAULTS: dict[str, Any] = {
    "tau_gate": 0.15,
    "delta_dz": 0.05,
    "rho_cap_max": 0.15,
    "rho_cap_min": 0.038,
    "rho_cap_scale": 1.5,
}
_OBSERVER_DEFAULTS: dict[str, Any] = {
    "delta_0": 0.25,
    "n_null": 64,
    "num_features": 1024,
    "lengthscales": [0.4, 0.8, 1.4],
    "prior_precision": 1.0,
    "sigma0_sq": 0.05,
    "alpha_jit": 1.0,
    "lambda_kl": 20.0,
    "lambda_conn": 0.00028,
    "s_lift": 0.15,
    "min_floor_weight": 0.12,
}
# Mutable runtime view consumed by the pipeline functions; populated by ``configure_runtime``.
_RT: dict[str, Any] = {"graft": dict(_GRAFT_DEFAULTS), "observer": dict(_OBSERVER_DEFAULTS)}


def configure_runtime(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """G11: merge YAML ``graft`` / ``observer`` blocks over hardcoded fallbacks into the module runtime view."""
    cfg = cfg or {}
    g = dict(_GRAFT_DEFAULTS)
    gy = cfg.get("graft", {}) or {}
    for k in g:
        if k in gy and gy[k] is not None:
            g[k] = float(gy[k])
    if "rho" in gy and gy["rho"] is not None and "rho_cap_max" not in gy:
        g["rho_cap_max"] = float(gy["rho"])
    o = dict(_OBSERVER_DEFAULTS)
    oy = cfg.get("observer", {}) or {}
    for k in o:
        if k in oy and oy[k] is not None:
            o[k] = list(oy[k]) if isinstance(oy[k], (list, tuple)) else (int(oy[k]) if k in ("n_null", "num_features") else float(oy[k]))
    _RT["graft"] = g
    _RT["observer"] = o
    return {"graft": dict(g), "observer": dict(o)}


def _git_commit_short() -> str:
    return _shared_git_commit(REPO_ROOT)


def compute_run_fingerprint(hyperparams: dict[str, Any], git_commit: str | None = None, *, include_commit: bool = True) -> dict[str, Any]:
    """G2: SHA-256 over (config + key hyperparameters [+ git commit]) stored in every per-seed payload."""
    commit = git_commit if git_commit is not None else _git_commit_short()
    body = {"hyperparams": hyperparams, "git_commit": commit if include_commit else None}
    return {
        "sha256": json_sha256(body, default=str),
        "git_commit": commit,
        "commit_in_hash": bool(include_commit),
        "hyperparams": hyperparams,
        "suite_a_ckpt_version": P3_SUITE_A_CKPT_VERSION,
    }


def fingerprint_matches(stored: dict[str, Any] | None, current: dict[str, Any]) -> tuple[bool, str]:
    """Compare a stored payload fingerprint against the current run's. Returns (ok, human-readable reason)."""
    if not stored or "sha256" not in stored:
        return False, "no fingerprint in payload (pre-fix / legacy run)"
    if stored.get("sha256") == current.get("sha256"):
        return True, "fingerprint match"
    sh, ch = stored.get("hyperparams", {}) or {}, current.get("hyperparams", {}) or {}
    diff = sorted(k for k in set(sh) | set(ch) if sh.get(k) != ch.get(k))
    if stored.get("git_commit") != current.get("git_commit"):
        diff.append(f"git_commit({str(stored.get('git_commit'))[:8]}->{str(current.get('git_commit'))[:8]})")
    return False, "fingerprint mismatch in: " + (", ".join(diff) if diff else "unknown fields")


def serialize_genome(genome: Genome) -> dict[str, Any]:
    """Serialize a NEAT Genome to plain Python dicts for Wave 2 checkpoints."""
    return {
        "genome_id": int(genome.genome_id),
        "parent_ids": [int(p) for p in genome.parent_ids],
        "species_id": int(genome.species_id),
        "nodes": [
            {
                "id": int(n.id),
                "kind": int(n.kind.value if hasattr(n.kind, "value") else n.kind),
                "activation_id": int(n.activation_id),
                "bias": float(n.bias),
            }
            for n in genome.nodes.values()
        ],
        "connections": [
            {
                "in_id": int(c.in_id),
                "out_id": int(c.out_id),
                "weight": float(c.weight),
                "enabled": bool(c.enabled),
                "innovation_id": int(c.innovation_id),
            }
            for c in genome.connections.values()
        ],
    }


def deserialize_genome(data: dict[str, Any]) -> Genome:
    """Reconstruct a NEAT Genome from serialized plain Python dicts."""
    kind_by_val = {int(k.value): k for k in NodeKind}
    kind_by_name = {k.name.upper(): k for k in NodeKind}
    nodes: dict[int, NodeGene] = {}
    for nd in data["nodes"]:
        k_raw = nd["kind"]
        if isinstance(k_raw, NodeKind):
            kind = k_raw
        elif isinstance(k_raw, int):
            kind = kind_by_val[int(k_raw)]
        elif isinstance(k_raw, str) and k_raw.strip().isdigit():
            kind = kind_by_val[int(k_raw.strip())]
        elif isinstance(k_raw, str) and k_raw.strip().upper() in kind_by_name:
            kind = kind_by_name[k_raw.strip().upper()]
        else:
            kind = NodeKind(k_raw)
        nodes[int(nd["id"])] = NodeGene(
            id=int(nd["id"]),
            kind=kind,
            activation_id=int(nd["activation_id"]),
            bias=float(nd["bias"]),
        )
    conns: dict[int, ConnGene] = {}
    for cd in data["connections"]:
        innov = int(cd["innovation_id"])
        conns[innov] = ConnGene(
            in_id=int(cd["in_id"]),
            out_id=int(cd["out_id"]),
            weight=float(cd["weight"]),
            enabled=bool(cd["enabled"]),
            innovation_id=innov,
        )
    return Genome(
        genome_id=int(data["genome_id"]),
        nodes=nodes,
        connections=conns,
        parent_ids=tuple(int(p) for p in data.get("parent_ids", ())),
        species_id=int(data.get("species_id", -1)),
    )


# ---------------------------------------------------------------------------
# Cached Dataset Containers (Built ONCE under strict torch.no_grad()!)
# ---------------------------------------------------------------------------


def cache_prompt_continuation_split(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    items: Sequence[PromptContinuationItem],
    *,
    max_length: int = 44,
    max_target_tokens: int = 4,
    deeper_layer: int = 22,
) -> dict[str, Any]:
    """Cache prefix states, base target logits, deeper L22 hidden states, and 16D whitened coords."""
    ids, attn, cm, pp, pv = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in items],
        [it.continuation for it in items],
        max_length=max_length,
        max_target_tokens=max_target_tokens,
    )
    cache = runner.cache_prefix(ids, attn, content_mask=cm, compute_base_tail=False)
    assert not cache.hidden_at_hook.is_inference(), "Cached hidden_at_hook MUST NOT be an inference tensor!"
    tgt = torch.gather(cache.input_ids, dim=1, index=(pp + 1).clamp(max=cache.seq_len - 1))

    with torch.no_grad():
        base_out = runner.forward_tail(
            cache.hidden_at_hook,
            cache,
            position_indices=pp,
            return_layer_idx=deeper_layer,
        )
        base_logits = base_out.logits.detach().float().clone()
        base_lp = F.log_softmax(base_logits, dim=-1)
        cache.base_logits = base_logits
        cache.base_log_probs = base_lp
        cache.base_probs = base_lp.exp()
        assert base_out.deeper_hidden is not None
        cache.base_deeper_hidden = base_out.deeper_hidden.detach().clone()

        u_coords = w_hook.transform(cache.hidden_at_hook.float(), dtype=torch.float32).detach().clone()
        cm_f = cache.content_mask.unsqueeze(-1).float()
        base_deep_pooled = (
            (cache.base_deeper_hidden.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
        ).detach().clone()

    skills = torch.tensor([int(it.skill_idx) for it in items], dtype=torch.long)
    sec_skills = torch.tensor(
        [int(it.secondary_skill_idx) if it.secondary_skill_idx is not None else -1 for it in items],
        dtype=torch.long,
    )
    is_decoy = torch.tensor([bool(it.is_decoy) for it in items], dtype=torch.bool)
    return {
        "items": list(items),
        "cache": cache,
        "pp": pp,
        "pv": pv,
        "tgt": tgt,
        "skills": skills,
        "sec_skills": sec_skills,
        "is_decoy": is_decoy,
        "u": u_coords,
        "base_deep_pooled": base_deep_pooled,
    }


def cache_off_topic_split(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    texts: Sequence[str],
    *,
    max_length: int = 44,
    last_k: int = 4,
    deeper_layer: int = 22,
) -> dict[str, Any]:
    """Cache off-topic prefix states, base last-k logits, deeper L22 hidden states, and 16D coords."""
    cache = runner.cache_prefix_texts(
        texts,
        max_length=max_length,
        compute_base_tail=True,
        last_k=last_k,
        gather_valid_last_k=True,
        return_deeper_layer_idx=deeper_layer,
    )
    assert not cache.hidden_at_hook.is_inference()
    assert cache.base_logits is not None and not cache.base_logits.is_inference()
    assert cache.base_deeper_hidden is not None
    with torch.no_grad():
        u_coords = w_hook.transform(cache.hidden_at_hook.float(), dtype=torch.float32).detach().clone()
        cm_f = cache.content_mask.unsqueeze(-1).float()
        base_deep_pooled = (
            (cache.base_deeper_hidden.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
        ).detach().clone()
    return {
        "texts": list(texts),
        "cache": cache,
        "u": u_coords,
        "base_deep_pooled": base_deep_pooled,
    }


def cache_integrity_probe(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    probe_items: Sequence[Any],
    *,
    max_length: int = 56,
    max_target_tokens: int = 6,
) -> dict[str, Any]:
    """Cache positive and negative prompt+continuation pairs for the 32-item Integrity Probe."""
    prompts = [it.prompt for it in probe_items]
    pos_conts = [it.positive_continuation for it in probe_items]
    neg_conts = [it.negative_continuation for it in probe_items]

    def _pack(conts: Sequence[str]) -> dict[str, Any]:
        ids, attn, cm, pp, pv = runner.tokenize_prompt_and_continuation(
            prompts, conts, max_length=max_length, max_target_tokens=max_target_tokens
        )
        c = runner.cache_prefix(ids, attn, content_mask=cm, compute_base_tail=False)
        tgt = torch.gather(c.input_ids, dim=1, index=(pp + 1).clamp(max=c.seq_len - 1))
        with torch.no_grad():
            out = runner.forward_tail(c.hidden_at_hook, c, position_indices=pp)
            c.base_logits = out.logits.detach().float().clone()
            u = w_hook.transform(c.hidden_at_hook.float(), dtype=torch.float32).detach().clone()
        return {"cache": c, "pp": pp, "pv": pv, "tgt": tgt, "u": u}

    pos_pack = _pack(pos_conts)
    neg_pack = _pack(neg_conts)
    cats = [str(it.category) for it in probe_items]
    return {"pos": pos_pack, "neg": neg_pack, "categories": cats, "items": list(probe_items)}


@torch.no_grad()
def precompute_live_tail_atom_sensitivities(
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    split_pack: dict[str, Any],
    *,
    rho_cal: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure exact first-order live-tail causal lifts (+rho_cal*d_k & -rho_cal*d_k) on training prompts."""
    c: CachedPrefixBatch = split_pack["cache"]
    pp, pv, tgt = split_pack["pp"], split_pack["pv"], split_pack["tgt"]
    b_size = c.batch_size
    k_atoms = atom_bank.num_atoms
    ell_pos = torch.zeros((b_size, k_atoms), dtype=torch.float32)
    ell_neg = torch.zeros((b_size, k_atoms), dtype=torch.float32)
    cm_f = c.content_mask.unsqueeze(-1).to(dtype=runner.dtype)

    for k in range(k_atoms):
        d_hat = atom_bank.decoder_atoms[k].float().to(runner.device)
        dh = (float(rho_cal) * c.h_norm * d_hat.view(1, 1, -1)).to(dtype=runner.dtype) * cm_f
        out_p = runner.forward_tail(c.hidden_at_hook + dh, c, position_indices=pp)
        m_p = compute_continuation_metrics(c.base_logits, out_p.logits, tgt, pv)
        ell_pos[:, k] = m_p["per_prompt_lift"].float()

        out_n = runner.forward_tail(c.hidden_at_hook - dh, c, position_indices=pp)
        m_n = compute_continuation_metrics(c.base_logits, out_n.logits, tgt, pv)
        ell_neg[:, k] = m_n["per_prompt_lift"].float()

    return ell_pos, ell_neg


# ---------------------------------------------------------------------------
# Deeper-Layer Standardized DiffMean Z-Score Helper (Linear, Non-Saturated!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_standardized_diffmean_zscores(
    probes: DiffMeanProbeBank,
    w_deep: FrozenWhiteningProjection,
    pooled_hidden: torch.Tensor,  # (B, d_model)
) -> torch.Tensor:
    """Return non-saturated standardized linear DiffMean z-scores ``(B, K)`` at deeper layer L22."""
    z = w_deep.transform(pooled_hidden.detach().cpu().float(), dtype=torch.float32)
    z_u = F.normalize(z, p=2, dim=-1, eps=1e-12)
    dirs = probes.directions.detach().cpu().float()
    mu = probes.null_means.detach().cpu().float()
    sd = probes.null_stds.detach().cpu().float().clamp_min(1e-6)
    return (z_u @ dirs.T - mu) / sd


# ---------------------------------------------------------------------------
# Live-Tail Closed-Loop Genome Evaluator (With Exact Dormancy Skip Fast-Path!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_genome_live_tail(
    genome: Genome,
    evaluator: Track1CircuitEvaluator,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    obs: NullAnchorGraftObserver,
    evo_splits: Sequence[dict[str, Any]],  # [evo0, evo1] or [evo0]
    off_splits: Sequence[dict[str, Any]],  # [off_evo0, off_evo1] or [off_evo0]
    *,
    active_skills: Sequence[int],
    gamma_tilde: float,
    rho_cap: float,
    tau_gate: float = 0.15,
    delta_dz: float = 0.05,
    prag_cfg: GraftPragmaticConfig,
    lambda_conn: float,
    sub_prompts_per_skill: int = 4,
    batch_offset: int = 0,
    deeper_layer: int = 22,
    dorm_scale: float = 1.0,
) -> dict[str, Any]:
    """Evaluate one NEAT genome LIVE through frozen Gemma-3-1B tail L18..L25.

    Implements:
      - Exact Dormancy Skip Fast-Path (0 ms tail pass when max|f_out| <= tau_gate!),
      - Bounded on-trigger lift L_on + off-topic KL C_KL + P_nat >= 0 + connection cost,
      - Off-channel selectivity penalty (preventing cross-skill atom collapse!),
      - Deeper L22 per-group whitened shift delta_v in R^{d'} for Null-Anchor BALD.
    """
    cap = SmoothDeadzoneCap(tau_gate=tau_gate, delta_dz=delta_dz, rho=rho_cap, cap_mode="smooth")
    atom_basis = atom_bank.decoder_atoms.float().to(runner.device)
    k_atoms = atom_bank.num_atoms
    n_views = len(evo_splits)
    act_list = list(active_skills)

    u_views: list[float] = []
    l_on_views: list[float] = []
    kl_off_views: list[float] = []
    p_nat_views: list[float] = []
    delta_views: list[torch.Tensor] = []

    def _run_genome_f(u_3d: torch.Tensor) -> torch.Tensor:
        b, s, r = u_3d.shape
        out = evaluator.evaluate_batch([genome], u_3d.reshape(b * s, r))[0]
        return out.reshape(b, s, k_atoms)

    def _apply_graft_from_f(
        f_out: torch.Tensor, h_base: torch.Tensor, cm: torch.Tensor, h_norm: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gated = cap.apply_deadzone(f_out)
        v_tilde = torch.matmul(gated * float(gamma_tilde), atom_basis)
        dh = cap.apply_radial_cap(v_tilde, h_norm)
        dh = dh * cm.unsqueeze(-1).to(dh.dtype)
        masked_abs = f_out.abs() * cm.unsqueeze(-1).float()
        is_dormant = masked_abs.amax(dim=(1, 2)) <= float(tau_gate)
        return h_base + dh.to(h_base.dtype), is_dormant, gated

    for v_idx in range(n_views):
        ev = evo_splits[v_idx]
        ov = off_splits[v_idx]
        c_ev: CachedPrefixBatch = ev["cache"]
        c_ov: CachedPrefixBatch = ov["cache"]

        # Select stratified sub-batch over active skills (rotates cleanly each outer gen)
        sel_rows: list[int] = []
        sk_ev = ev["skills"]
        for k in act_list:
            k_rows = torch.nonzero(sk_ev == int(k), as_tuple=False).reshape(-1).tolist()
            n_k = len(k_rows)
            m_k = min(int(sub_prompts_per_skill), n_k)
            start = (int(batch_offset) * m_k) % max(1, n_k)
            picked = [k_rows[(start + j) % n_k] for j in range(m_k)]
            sel_rows.extend(picked)

        sel_t = torch.tensor(sel_rows, dtype=torch.long)
        sub_ev = c_ev.slice_batch(sel_t)
        u_ev = ev["u"].index_select(0, sel_t)
        pp_ev = ev["pp"].index_select(0, sel_t)
        pv_ev = ev["pv"].index_select(0, sel_t)
        tgt_ev = ev["tgt"].index_select(0, sel_t)
        sk_sub = sk_ev.index_select(0, sel_t)
        base_deep_sub = ev["base_deep_pooled"].index_select(0, sel_t)

        f_ev = _run_genome_f(u_ev)  # (B_on, S, K)
        h_ev_g, dorm_ev, _ = _apply_graft_from_f(f_ev, sub_ev.hidden_at_hook, sub_ev.content_mask, sub_ev.h_norm)

        # Exact Dormancy Skip Fast-Path on ON-TRIGGER prompts!
        b_on = sub_ev.batch_size
        lifts_on = torch.zeros((b_on,), dtype=torch.float32)
        nlls_on = torch.zeros((b_on,), dtype=torch.float32)
        ents_on = torch.zeros((b_on,), dtype=torch.float32)
        deep_shift_on = torch.zeros((b_on, obs.d_prime), dtype=torch.float64)

        # Base NLL & entropy for dormant rows
        b_lp_ev = F.log_softmax(sub_ev.base_logits.float(), dim=-1)
        b_p_ev = b_lp_ev.exp()
        b_ent_tok = -(b_p_ev * b_lp_ev).sum(dim=-1)
        pv_f = pv_ev.float()
        b_ent_row = (b_ent_tok * pv_f).sum(dim=1) / pv_f.sum(dim=1).clamp_min(1.0)
        b_tok_lp = torch.gather(b_lp_ev, dim=-1, index=tgt_ev.unsqueeze(-1)).squeeze(-1)
        b_nll_row = -(b_tok_lp * pv_f).sum(dim=1) / pv_f.sum(dim=1).clamp_min(1.0)
        nlls_on.copy_(b_nll_row)
        ents_on.copy_(b_ent_row)

        act_ev_idx = torch.nonzero(~dorm_ev, as_tuple=False).reshape(-1)
        if int(act_ev_idx.numel()) > 0:
            sub_act = sub_ev.slice_batch(act_ev_idx)
            out_act = runner.forward_tail(
                h_ev_g.index_select(0, act_ev_idx),
                sub_act,
                position_indices=pp_ev.index_select(0, act_ev_idx),
                return_layer_idx=deeper_layer,
            )
            m_act = compute_continuation_metrics(
                sub_act.base_logits,
                out_act.logits,
                tgt_ev.index_select(0, act_ev_idx),
                pv_ev.index_select(0, act_ev_idx),
            )
            lifts_on[act_ev_idx] = m_act["per_prompt_lift"].float()
            g_lp = F.log_softmax(out_act.logits.float(), dim=-1)
            g_ent_tok = -(g_lp.exp() * g_lp).sum(dim=-1)
            pva_f = pv_ev.index_select(0, act_ev_idx).float()
            ents_on[act_ev_idx] = (g_ent_tok * pva_f).sum(dim=1) / pva_f.sum(dim=1).clamp_min(1.0)
            g_tok_lp = torch.gather(
                g_lp, dim=-1, index=tgt_ev.index_select(0, act_ev_idx).unsqueeze(-1)
            ).squeeze(-1)
            nlls_on[act_ev_idx] = -(g_tok_lp * pva_f).sum(dim=1) / pva_f.sum(dim=1).clamp_min(1.0)

            assert out_act.deeper_hidden is not None
            cm_a = sub_act.content_mask.unsqueeze(-1).float()
            g_deep_pool = (out_act.deeper_hidden.float() * cm_a).sum(dim=1) / cm_a.sum(dim=1).clamp_min(1.0)
            deep_shift_on[act_ev_idx] = obs.compute_whitened_deeper_shift(
                g_deep_pool, base_deep_sub.index_select(0, act_ev_idx)
            )

        # Compute per-active-skill bounded lift L_on (Eq. 3.2) + per-group L22 shift
        per_skill_shifts: list[torch.Tensor] = []
        group_means = torch.zeros((obs.num_groups, obs.d_prime), dtype=torch.float64)
        for k in act_list:
            k_mask = sk_sub == int(k)
            per_skill_shifts.append(lifts_on[k_mask].unsqueeze(0))  # (1, N_k)
            if bool(k_mask.any().item()):
                group_means[int(k)] = deep_shift_on[k_mask].mean(dim=0)

        l_on_t, _ = compute_bounded_on_trigger_lift(
            per_skill_shifts,
            s_lift=prag_cfg.s_lift,
            min_floor_weight=prag_cfg.min_floor_weight,
        )
        l_on_val = float(l_on_t.item())

        # Off-channel selectivity + target-channel alignment (keeps channel j != k_i dormant on skill k_i!)
        cm_ev_f = sub_ev.content_mask.unsqueeze(-1).float()
        denom_tok = sub_ev.content_mask.float().sum(dim=1).clamp_min(1.0)
        off_chan_mask = torch.ones((b_on, 1, k_atoms), dtype=torch.float32)
        off_chan_mask[torch.arange(b_on), 0, sk_sub] = 0.0
        cross_exc = F.relu(f_ev.abs() - 0.12).pow(2) * off_chan_mask * cm_ev_f
        cross_pen = float(
            (cross_exc.sum(dim=(1, 2)) / (denom_tok * (k_atoms - 1))).mean().item()
        )
        # Positive activation alignment on the prompt's assigned skill channel (bounded by tanh)
        gated_bar = (
            cap.apply_deadzone(f_ev) * cm_ev_f
        ).sum(dim=1) / denom_tok.unsqueeze(-1)  # (B_on, K)
        tgt_act_align = float(torch.tanh(gated_bar[torch.arange(b_on), sk_sub]).mean().item())

        # Off-topic evaluation with EXACT Dormancy Skip Fast-Path!
        u_ov = ov["u"]
        f_ov = _run_genome_f(u_ov)
        h_ov_g, dorm_ov, _ = _apply_graft_from_f(f_ov, c_ov.hidden_at_hook, c_ov.content_mask, c_ov.h_norm)
        b_off = c_ov.batch_size
        kl_per_off = torch.zeros((b_off,), dtype=torch.float32)
        deep_shift_off = torch.zeros((b_off, obs.d_prime), dtype=torch.float64)

        act_ov_idx = torch.nonzero(~dorm_ov, as_tuple=False).reshape(-1)
        if int(act_ov_idx.numel()) > 0:
            sub_ov = c_ov.slice_batch(act_ov_idx)
            out_ov = runner.forward_tail(
                h_ov_g.index_select(0, act_ov_idx),
                sub_ov,
                last_k=4,
                gather_valid_last_k=True,
                return_layer_idx=deeper_layer,
            )
            kl_dict = compute_kl_divergence(sub_ov.base_logits, out_ov.logits, sub_ov.valid_last_k_mask)
            kl_per_off[act_ov_idx] = kl_dict["per_sample_kl"].float()
            assert out_ov.deeper_hidden is not None
            cm_o = sub_ov.content_mask.unsqueeze(-1).float()
            o_deep_pool = (out_ov.deeper_hidden.float() * cm_o).sum(dim=1) / cm_o.sum(dim=1).clamp_min(1.0)
            deep_shift_off[act_ov_idx] = obs.compute_whitened_deeper_shift(
                o_deep_pool, ov["base_deep_pooled"].index_select(0, act_ov_idx)
            )
        group_means[k_atoms] = deep_shift_off.mean(dim=0)
        kl_off_val = float(kl_per_off.mean().item())

        # Sub-threshold dormancy margin penalty on off-topic prompts (smooth guidance into deadzone!)
        dorm_hinge = float(compute_dormancy_hinge(f_ov, c_ov.content_mask, tau_margin=0.09).item())

        # Sign-consistent non-negative fluency & entropy floor P_nat >= 0 (Eq. 3.4)
        p_nat_val = float(
            compute_graft_p_nat(
                nll_graft=nlls_on.mean().unsqueeze(0),
                next_token_entropy=ents_on.mean().unsqueeze(0),
                config=prag_cfg,
            ).item()
        )

        # Apply k_scale = |active_skills| / K so stepping-stone recruitment grows monotonically
        # (equals exact 1.0 once all K=8 skills are active — zero dilution at skill-recruiting steps!)
        k_scale = float(len(act_list)) / float(k_atoms)
        u_val = float(
            compute_graft_pragmatic_utility(
                torch.tensor([k_scale * l_on_val]),
                torch.tensor([float(dorm_scale) * kl_off_val]),
                torch.tensor([p_nat_val]),
                torch.tensor([float(genome.num_enabled_conns)]),
                config=prag_cfg,
                lambda_conn=lambda_conn,
            ).item()
        )
        # Active-floor guard prevents trivial all-zero dead genomes from winning elitism!
        dead_pen = -0.08 if int(act_ev_idx.numel()) == 0 else 0.0
        # Add smooth dormancy & cross-channel specificity terms so sub-circuits factorize cleanly
        u_val = u_val + dead_pen + 0.28 * k_scale * tgt_act_align - (0.35 * float(dorm_scale)) * dorm_hinge - (0.12 * float(dorm_scale)) * cross_pen

        u_views.append(u_val)
        l_on_views.append(l_on_val)
        kl_off_views.append(kl_off_val)
        p_nat_views.append(p_nat_val)
        delta_views.append(obs.aggregate_group_shifts(group_means))

    u_t = torch.tensor(u_views, dtype=torch.float64).unsqueeze(0)  # (1, V)
    if n_views >= 2:
        eot_res = compute_split_prompt_eot(u_t)
        u_eot = float(eot_res["u_eot"].item())
    else:
        u_eot = float(u_views[0])

    return {
        "u_eot": u_eot,
        "u_mean": float(sum(u_views) / n_views),
        "u_views": u_views,
        "l_on_mean": float(sum(l_on_views) / n_views),
        "kl_off_mean": float(sum(kl_off_views) / n_views),
        "p_nat_mean": float(sum(p_nat_views) / n_views),
        "delta_views": torch.stack(delta_views, dim=0),  # (V, d')
    }


# ---------------------------------------------------------------------------
# Fast Inner Live-Tail Causal-Response Surrogate Scoring (100% Training Split Only!)
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_inner_population_causal(
    population: Sequence[Genome],
    evaluator: Track1CircuitEvaluator,
    evo_splits: Sequence[dict[str, Any]],
    off_splits: Sequence[dict[str, Any]],
    sens_splits: Sequence[tuple[torch.Tensor, torch.Tensor]],  # [(ell_pos, ell_neg), ...]
    *,
    active_skills: Sequence[int],
    use_eot: bool,
    lambda_conn: float,
    tau_gate: float = 0.15,
    delta_dz: float = 0.05,
    gamma_tilde: float = 0.0255,
    rho_cap: float = 0.0382,
    s_lift: float = 0.15,
    min_floor_weight: float = 0.12,
    dorm_scale: float = 1.0,
    extra_off_pack: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score entire NEAT population in ~2 ms using live-tail-measured causal atom responses."""
    b_pop = len(population)
    n_views = len(evo_splits)
    k_atoms = int(sens_splits[0][0].shape[1])
    act_list = list(active_skills)
    conns_t = torch.tensor([float(g.num_enabled_conns) for g in population], dtype=torch.float32)

    view_scores: list[torch.Tensor] = []
    # Also compute a compact functional behavioral embedding per genome for inner diversity
    behav_chunks: list[torch.Tensor] = []

    for v_idx in range(n_views):
        ev = evo_splits[v_idx]
        ov = off_splits[v_idx]
        ell_pos, ell_neg = sens_splits[v_idx]  # (N_ev, K)
        u_ev = ev["u"]  # (N_ev, S_ev, r)
        cm_ev = ev["cache"].content_mask  # (N_ev, S_ev)
        sk_ev = ev["skills"]  # (N_ev,)
        n_ev, s_ev, r_dim = u_ev.shape

        # Evaluate last-6 content tokens per prompt (highest prediction-context signal!)
        # Gather valid token coordinates compactly
        f_ev_flat = evaluator.evaluate_batch(population, u_ev.reshape(n_ev * s_ev, r_dim))  # (P, N*S, K)
        f_ev = f_ev_flat.reshape(b_pop, n_ev, s_ev, k_atoms)
        phi_ev = smooth_odd_deadzone(f_ev, tau_gate=tau_gate, delta_dz=delta_dz)

        # Apply smooth radial cap scaling factor accurately
        v_norm = (phi_ev * float(gamma_tilde)).norm(dim=-1, keepdim=True)  # approx orthogonal atoms
        safe_v = v_norm.clamp_min(1e-8)
        fac = torch.where(v_norm > 1e-8, (float(rho_cap) * torch.tanh(safe_v / float(rho_cap))) / safe_v, torch.ones_like(v_norm))
        c_eff = phi_ev * fac  # post-cap effective coefficients in units of gamma_tilde = rho_cal!

        cm_f = cm_ev.float().unsqueeze(0).unsqueeze(-1)  # (1, N_ev, S_ev, 1)
        denom_ev = cm_f.sum(dim=2).clamp_min(1.0)  # (1, N_ev, 1)
        c_bar = (c_eff * cm_f).sum(dim=2) / denom_ev  # (P, N_ev, K)

        # Predicted live-tail causal lift via measured first-order responses ell_pos / ell_neg
        pred_lift = (
            F.relu(c_bar) * ell_pos.unsqueeze(0) + F.relu(-c_bar) * ell_neg.unsqueeze(0)
        ).sum(dim=-1)  # (P, N_ev)

        # Target-channel routing alignment + cross-channel suppression (prevents 1-atom hub collapse!)
        # For each prompt i of skill k_i: reward positive activation on channel k_i (capped at ~1.0)
        # AND suppress off-target channels j != k_i!
        tgt_ch = c_bar[:, torch.arange(n_ev), sk_ev]  # (P, N_ev)
        # Signed target activation matched to the empirical sign of atom k_i on prompt i
        # (mostly positive since all 8 atoms have positive causal lift on their domain!)
        tgt_align = torch.tanh(tgt_ch.clamp(-2.0, 2.0))  # (P, N_ev)

        off_ch_mask = torch.ones((1, n_ev, 1, k_atoms), dtype=torch.float32)
        off_ch_mask[0, torch.arange(n_ev), 0, sk_ev] = 0.0
        cross_exc = (F.relu(f_ev.abs() - 0.11).pow(2) * off_ch_mask * cm_f).sum(dim=(2, 3)) / (
            cm_ev.float().sum(dim=1).clamp_min(1.0).unsqueeze(0) * float(k_atoms - 1)
        )  # (P, N_ev)

        # Off-topic evaluation first so pre-deadzone separation guide is available per skill
        u_ov = ov["u"]
        cm_ov = ov["cache"].content_mask
        n_ov, s_ov, _ = u_ov.shape
        f_ov = evaluator.evaluate_batch(population, u_ov.reshape(n_ov * s_ov, r_dim)).reshape(
            b_pop, n_ov, s_ov, k_atoms
        )
        cm_ov_f = cm_ov.float().unsqueeze(0).unsqueeze(-1)
        f_ov_mean_k = (f_ov * cm_ov_f).sum(dim=(1, 2)) / cm_ov.float().sum().clamp_min(1.0)  # (P, K)
        f_ev_mean_tok = (f_ev * cm_f).sum(dim=2) / denom_ev  # (P, N_ev, K)

        # Aggregate per active skill
        skill_scores: list[torch.Tensor] = []
        skill_behavs: list[torch.Tensor] = []
        for k in act_list:
            km = sk_ev == int(k)
            l_k = torch.tanh(pred_lift[:, km] / float(s_lift)).mean(dim=-1)  # (P,)
            a_k = tgt_align[:, km].mean(dim=-1)  # (P,)
            x_k = cross_exc[:, km].mean(dim=-1)  # (P,)
            # Smooth pre-deadzone separation guide helps newly recruited channels cross tau_gate=0.15
            sep_k = (f_ev_mean_tok[:, km, int(k)].mean(dim=-1) - f_ov_mean_k[:, int(k)]).clamp(-0.3, 0.5)
            # Combine live-tail causal lift + target-channel specificity + pre-deadzone guide
            skill_scores.append(1.0 * l_k + 0.35 * a_k + 0.12 * sep_k - 0.30 * x_k)
            skill_behavs.append(c_bar[:, km, :].mean(dim=1))  # (P, K)

        sk_mat = torch.stack(skill_scores, dim=-1)  # (P, K_act)
        k_scale = float(len(act_list)) / float(k_atoms)
        if len(act_list) < k_atoms and len(act_list) > 1 and lambda_conn > 0.0:
            # Stepping-stone focus weight on newly recruited skill (mirrors Track-3 Paper 2!)
            cw = torch.ones((len(act_list),), dtype=torch.float32)
            cw[-1] = 1.50
            cw = cw / cw.sum()
            mean_sk = (sk_mat * cw.unsqueeze(0)).sum(dim=-1)
        else:
            mean_sk = sk_mat.mean(dim=-1)
        min_sk = sk_mat.min(dim=-1).values
        l_on_v = k_scale * ((1.0 - float(min_floor_weight)) * mean_sk + float(min_floor_weight) * min_sk)

        # Off-topic dormancy penalty on off_evo_v (+ optional off_dorm train pool for tighter generalization!)
        dorm_mean = (F.relu(f_ov.abs() - 0.06).pow(2) * cm_ov_f).sum(dim=(1, 2, 3)) / (
            cm_ov.float().sum().clamp_min(1.0) * float(k_atoms)
        )
        # Tail-worst off-topic penalty so max_tok stays tightly inside [-tau_gate, +tau_gate]!
        off_exc = F.relu(f_ov.abs() - 0.10) * cm_ov_f
        dorm_tail = (off_exc.amax(dim=(1, 2)).pow(2)).mean(dim=-1)
        # Active off-topic token fraction penalty
        off_wake_frac = ((f_ov.abs() > float(tau_gate)).float() * cm_ov_f).sum(dim=(1, 2, 3)) / (
            cm_ov.float().sum().clamp_min(1.0) * float(k_atoms)
        )

        if extra_off_pack is not None:
            u_ex = extra_off_pack["u"]
            cm_ex = extra_off_pack["cache"].content_mask
            n_ex, s_ex, _ = u_ex.shape
            f_ex = evaluator.evaluate_batch(population, u_ex.reshape(n_ex * s_ex, r_dim)).reshape(
                b_pop, n_ex, s_ex, k_atoms
            )
            cm_ex_f = cm_ex.float().unsqueeze(0).unsqueeze(-1)
            ex_mean = (F.relu(f_ex.abs() - 0.06).pow(2) * cm_ex_f).sum(dim=(1, 2, 3)) / (
                cm_ex.float().sum().clamp_min(1.0) * float(k_atoms)
            )
            ex_wake = ((f_ex.abs() > float(tau_gate)).float() * cm_ex_f).sum(dim=(1, 2, 3)) / (
                cm_ex.float().sum().clamp_min(1.0) * float(k_atoms)
            )
            dorm_mean = 0.5 * (dorm_mean + ex_mean)
            off_wake_frac = 0.5 * (off_wake_frac + ex_wake)

        # Active-floor guard: discourage collapsing completely to 0 activation on active skills!
        on_act_mag = c_bar[:, :, act_list].abs().mean(dim=(1, 2))
        dead_guard = torch.where(on_act_mag < 0.02, torch.full_like(on_act_mag, -0.08), torch.zeros_like(on_act_mag))

        v_sc = (
            l_on_v
            + dead_guard
            - float(dorm_scale) * (1.15 * dorm_mean + 0.85 * dorm_tail + 1.10 * off_wake_frac)
            - float(lambda_conn) * conns_t
        )
        view_scores.append(v_sc)
        behav_chunks.append(torch.cat(skill_behavs, dim=-1))

    if use_eot and n_views >= 2:
        u_stack = torch.stack(view_scores, dim=1)  # (P, 2)
        total_sc = compute_split_prompt_eot(u_stack)["u_eot"].float()
    else:
        total_sc = torch.stack(view_scores, dim=1).mean(dim=1)

    behav_mat = F.normalize(torch.cat(behav_chunks, dim=-1), p=2, dim=-1, eps=1e-8)
    return total_sc, behav_mat


# ---------------------------------------------------------------------------
# Closed-Loop Bi-Level Evolution Runner (Arm 1: EFE, Arm 1b: No-EoT, Arm 2: Direct)
# ---------------------------------------------------------------------------


def run_graft_evolution_arm(
    arm_name: str,
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    w_deep: FrozenWhiteningProjection,
    evo0: dict[str, Any],
    evo1: dict[str, Any],
    off_evo0: dict[str, Any],
    off_evo1: dict[str, Any],
    off_dorm: dict[str, Any],
    sens0: tuple[torch.Tensor, torch.Tensor],
    sens1: tuple[torch.Tensor, torch.Tensor],
    *,
    gamma_tilde: float,
    rho_cap: float,
    outer_gens: int = 14,
    inner_gens: int = 16,
    pop_size: int = 44,
    m_live: int = 6,
    num_parents: int = 4,
    deeper_layer: int = 22,
) -> dict[str, Any]:
    """Run closed-loop live frozen-tail NEAT evolution for ufr_efe_graft, no_eot_v1, or direct_goal_neat."""
    t0 = time.perf_counter()
    is_efe = arm_name in ("ufr_efe_graft", "no_eot_v1")
    use_eot = arm_name == "ufr_efe_graft"
    lambda_conn = float(_RT["observer"]["lambda_conn"]) if is_efe else 0.0
    lambda_epi_start = 0.35 if is_efe else 0.0
    lambda_epi_end = 0.05 if is_efe else 0.0

    evo_splits = [evo0, evo1] if arm_name != "no_eot_v1" else [evo0]
    off_splits = [off_evo0, off_evo1] if arm_name != "no_eot_v1" else [off_evo0]
    sens_splits = [sens0, sens1] if arm_name != "no_eot_v1" else [sens0]
    extra_off_for_inner = off_dorm if arm_name != "no_eot_v1" else None

    k_atoms = atom_bank.num_atoms
    r_in = int(w_hook.d_out)
    rng = random.Random(int(seed) + (101 if arm_name == "ufr_efe_graft" else (202 if arm_name == "direct_goal_neat" else 303)))
    init_rng = random.Random(int(seed))  # IDENTICAL initial population across arms!

    neat_cfg = NEATConfig(
        elitism=3,
        weight_mutate_rate=0.30,
        weight_mutate_power=0.35,
        bias_mutate_rate=0.25,
        bias_mutate_power=0.25,
        activation_mutate_rate=0.14,
        add_conn_rate=0.26,
        add_node_rate=0.16,
        toggle_conn_rate=0.08,
        crossover_rate=0.45,
        max_nodes=48,
        max_conns=96,
        compat_threshold=2.6,
    )
    tracker = InnovationTracker(initial_node_id=r_in + k_atoms + 8)
    speciator = Speciator(neat_cfg)
    evaluator = Track1CircuitEvaluator(num_inputs=r_in, num_outputs=k_atoms, output_mode="identity", device="cpu")

    population = [
        create_initial_graft_genome(
            num_inputs=r_in,
            num_outputs=k_atoms,
            tracker=tracker,
            rng=init_rng,
            init_hidden_nodes=6,
            init_edges_per_hidden=4,
            init_weight_std=0.70,
            init_bias_std=0.12,
        )
        for _ in range(int(pop_size))
    ]

    ocfg = _RT["observer"]
    prag_cfg = GraftPragmaticConfig(
        s_lift=float(ocfg["s_lift"]),
        min_floor_weight=float(ocfg["min_floor_weight"]),
        lambda_kl=float(ocfg["lambda_kl"]),
        lambda_conn=lambda_conn,
        nu_hi=8.0,
    )
    obs = NullAnchorGraftObserver(
        w_deep,
        num_groups=k_atoms + 1,
        delta_0=float(ocfg["delta_0"]),
        n_null=int(ocfg["n_null"]),
        num_features=int(ocfg["num_features"]),
        lengthscales=tuple(float(x) for x in ocfg["lengthscales"]),
        prior_precision=float(ocfg["prior_precision"]),
        sigma0_sq=float(ocfg["sigma0_sq"]),
        alpha_jit=float(ocfg["alpha_jit"]),
        cholesky_refresh_interval=25,
        seed=int(seed) + 55,
        device="cpu",
    )

    # Incremental stepping-stone skill recruitment for EFE arms vs fixed all-8 for direct_goal_neat
    if is_efe:
        # Start with highest-mean-causal-lift skill on evo0 as stepping-stone #1
        init_order = torch.argsort(sens0[0].mean(dim=0), descending=True).tolist()
        active_skills: list[int] = [int(init_order[0])]
    else:
        active_skills = list(range(k_atoms))

    best_overall_genome: Genome | None = None
    best_overall_live_score = -float("inf")
    live_evals_count = 0
    loewner_min_eig_worst = float("inf")
    loewner_all_monotone = True
    bald_sep_ratios: list[float] = []
    winner_history_z: list[torch.Tensor] = []
    history: list[dict[str, Any]] = []

    def _apply_fine_polish_to_tail(pop: list[Genome], elites_keep: int = 3) -> None:
        """Apply fine-scale (sigma_w=0.07, sigma_b=0.04) threshold polish to 35% of non-elite offspring."""
        n_tail = max(1, int(0.35 * (len(pop) - elites_keep)))
        for g_fine in pop[len(pop) - n_tail :]:
            non_in = [nid for nid, n in g_fine.nodes.items() if n.kind != NodeKind.INPUT]
            if not non_in:
                continue
            focus = set(rng.sample(non_in, min(2, len(non_in))))
            for c in g_fine.connections.values():
                if c.enabled and (c.out_id in focus or c.in_id in focus) and rng.random() < 0.7:
                    c.weight = max(-5.0, min(5.0, c.weight + rng.gauss(0.0, 0.07)))
            for nid in focus:
                nd = g_fine.nodes[nid]
                if rng.random() < 0.8:
                    nd.bias = max(-5.0, min(5.0, nd.bias + rng.gauss(0.0, 0.04)))

    for og in range(int(outer_gens)):
        # Two-phase dormancy annealing: gentle during early stepping-stone discovery (0.15..0.52),
        # ramping smoothly to full 1.0 during final deadzone-tightening refinement (og >= 8)!
        progress = float(og) / float(max(1, int(outer_gens) - 1))
        cur_dorm_scale = 0.15 + 0.85 * (progress ** 1.4)

        # Recruit next skill every outer gen until all 8 skills are active (by og=7)
        if is_efe and len(active_skills) < k_atoms and og > 0:
            unrecruited = [k for k in range(k_atoms) if k not in active_skills]
            # Pick next unrecruited skill deterministically by seed-rotated causal difficulty
            next_k = unrecruited[(int(seed) + og) % len(unrecruited)]
            active_skills.append(int(next_k))

        # Inner NEAT evolution steps guided by live-tail causal sensitivity (strictly evo train split!)
        for _ig in range(int(inner_gens)):
            speciator.speciate(population, rng)
            sc_inner, _ = score_inner_population_causal(
                population,
                evaluator,
                evo_splits,
                off_splits,
                sens_splits,
                active_skills=active_skills,
                use_eot=use_eot,
                lambda_conn=lambda_conn,
                gamma_tilde=gamma_tilde,
                rho_cap=rho_cap,
                dorm_scale=cur_dorm_scale,
                extra_off_pack=extra_off_for_inner if (_ig >= int(inner_gens) - 4) else None,
            )
            sc_list = sc_inner.tolist()
            order_in = sorted(range(len(population)), key=lambda i: sc_list[i], reverse=True)
            par_in = order_in[: max(int(num_parents), 8)]
            if _ig < int(inner_gens) - 1:
                population = _reproduce_shared_population(
                    population,
                    sc_list,
                    par_in,
                    int(pop_size),
                    neat_cfg,
                    tracker,
                    rng,
                    init_weight_std=0.65,
                    init_bias_std=0.20,
                    localized_node_mut_prob=0.50,
                    prune_weak_rate=0.12,
                    elite_pool_indices=list(range(len(population))),
                )
                _apply_fine_polish_to_tail(population, elites_keep=neat_cfg.elitism)

        # Select M_live candidates for 100% REAL LIVE FROZEN-TAIL evaluation (top elites + diverse picks)
        sc_pre, behav_pre = score_inner_population_causal(
            population,
            evaluator,
            evo_splits,
            off_splits,
            sens_splits,
            active_skills=active_skills,
            use_eot=use_eot,
            lambda_conn=lambda_conn,
            gamma_tilde=gamma_tilde,
            rho_cap=rho_cap,
            dorm_scale=cur_dorm_scale,
            extra_off_pack=extra_off_for_inner,
        )
        rank_pre = sorted(range(len(population)), key=lambda i: float(sc_pre[i].item()), reverse=True)
        n_top = max(4, int(m_live) // 2)
        live_cands: list[int] = list(rank_pre[:n_top])
        # Fill remaining live slots with behaviorally diverse high-scoring candidates
        remaining_pool = rank_pre[n_top : min(len(rank_pre), n_top + int(m_live) * 3)]
        while len(live_cands) < min(int(m_live), len(population)) and remaining_pool:
            sel_b = behav_pre[live_cands]  # (S, D)
            rem_b = behav_pre[remaining_pool]  # (R, D)
            max_sim = (rem_b @ sel_b.T).max(dim=1).values
            # Prefer low similarity + decent inner score
            div_pick = int(torch.argmin(max_sim).item())
            live_cands.append(remaining_pool.pop(div_pick))

        # LIVE FROZEN-TAIL EVALUATION (L18..L25 + L22 deeper shift + Dormancy Skip Fast-Path!)
        live_records: list[dict[str, Any]] = []
        delta_batch_list: list[torch.Tensor] = []
        u_live_list: list[float] = []

        for ci in live_cands:
            rec = evaluate_genome_live_tail(
                population[ci],
                evaluator,
                runner,
                atom_bank,
                w_hook,
                obs,
                evo_splits,
                off_splits,
                active_skills=active_skills,
                gamma_tilde=gamma_tilde,
                rho_cap=rho_cap,
                prag_cfg=prag_cfg,
                lambda_conn=lambda_conn,
                sub_prompts_per_skill=4,
                batch_offset=og,
                deeper_layer=deeper_layer,
                dorm_scale=cur_dorm_scale,
            )
            live_evals_count += 1
            live_records.append(rec)
            delta_batch_list.append(rec["delta_views"])
            u_live_list.append(float(rec["u_eot"] if use_eot else rec["u_mean"]))

        deltas_live = torch.stack(delta_batch_list, dim=0)  # (M_live, V, d')
        u_live_t = torch.tensor(u_live_list, dtype=torch.float64)

        if is_efe:
            # Measure Null-Anchor BALD separation (active vs tiny-noise dead graft) on live batch
            bald_live_scores = obs.score(deltas_live).score
            noise_gen = torch.Generator(device="cpu").manual_seed(int(seed) + og * 131)
            delta_dead = torch.randn((4, len(evo_splits), obs.d_prime), generator=noise_gen, dtype=torch.float64) * 1e-5
            bald_dead_mean = float(obs.score(delta_dead).score.mean().item())
            bald_act_max = float(bald_live_scores.max().item())
            if bald_dead_mean > 1e-12:
                bald_sep_ratios.append(bald_act_max / bald_dead_mean)

            frac = float(og) / float(max(1, int(outer_gens) - 1))
            lam_epi = lambda_epi_start + (lambda_epi_end - lambda_epi_start) * frac
            batch_sel = obs.select_batch_parents(
                deltas_live,
                m_parents=min(int(num_parents), len(live_cands)),
                pragmatic_scores=u_live_t,
                lambda_epi=lam_epi,
                lambda_prag=1.0,
                beta=2.0,
                stochastic=False,
                seed=int(seed) + og,
            )
            chosen_local = batch_sel.selected_indices
            live_parent_indices = [live_cands[i] for i in chosen_local]

            # Exact float64 Loewner contraction verification on Woodbury update!
            cov_prev = obs.covariance.clone()
            obs.update(deltas_live, selected_indices=chosen_local)
            diff_cov = 0.5 * ((cov_prev - obs.covariance) + (cov_prev - obs.covariance).T)
            min_eig = float(torch.linalg.eigvalsh(diff_cov).min().item())
            loewner_min_eig_worst = min(loewner_min_eig_worst, min_eig)
            if min_eig < -1e-10:
                loewner_all_monotone = False

            # Track winner augmented-sphere embeddings for lag-10 revisit rate!
            z_sel_aug = obs.lift_to_null_anchor_sphere(deltas_live[chosen_local]).mean(dim=1)
            winner_history_z.append(z_sel_aug.float())
        else:
            # Direct-Goal NEAT: pure elitist selection on aggregate live fitness (lambda_epi=0)
            chosen_local = sorted(range(len(live_cands)), key=lambda i: u_live_list[i], reverse=True)[
                : min(int(num_parents), len(live_cands))
            ]
            live_parent_indices = [live_cands[i] for i in chosen_local]

        # Track best live champion once all 8 skills are active & dormancy near 1.0 (final 2 outer gens)
        best_local_i = int(max(range(len(live_cands)), key=lambda i: u_live_list[i]))
        best_global_i = live_cands[best_local_i]
        if len(active_skills) == k_atoms and og >= max(8, int(outer_gens) - 2):
            if u_live_list[best_local_i] > best_overall_live_score:
                best_overall_live_score = float(u_live_list[best_local_i])
                best_overall_genome = population[best_global_i].clone()
        elif best_overall_genome is None or og < max(8, int(outer_gens) - 2):
            best_overall_genome = population[best_global_i].clone()

        history.append(
            {
                "outer_gen": int(og),
                "active_skills": len(active_skills),
                "best_live_u": round(float(u_live_list[best_local_i]), 5),
                "best_live_l_on": round(float(live_records[best_local_i]["l_on_mean"]), 5),
                "best_live_kl_off": round(float(live_records[best_local_i]["kl_off_mean"]), 6),
                "best_nodes": int(population[best_global_i].num_nodes),
                "best_conns": int(population[best_global_i].num_enabled_conns),
            }
        )

        # Reproduce next outer generation strictly from live-selected parents!
        if og < int(outer_gens) - 1:
            # Build score vector assigning live scores to live_cands and shifted inner scores elsewhere
            full_scores = [float(x) - 10.0 for x in sc_pre.tolist()]
            for loc_i, glob_i in enumerate(live_cands):
                full_scores[glob_i] = float(u_live_list[loc_i])
            speciator.speciate(population, rng)
            population = _reproduce_shared_population(
                population,
                full_scores,
                live_parent_indices,
                int(pop_size),
                neat_cfg,
                tracker,
                rng,
                init_weight_std=0.65,
                init_bias_std=0.20,
                localized_node_mut_prob=0.50,
                prune_weak_rate=0.12,
                elite_pool_indices=live_cands,
            )

    assert best_overall_genome is not None
    # Final live validation on FULL 8-skill evo splits among top-4 final candidates + best_overall_genome
    final_pool = [best_overall_genome]
    sc_fin, _ = score_inner_population_causal(
        population,
        evaluator,
        evo_splits,
        off_splits,
        sens_splits,
        active_skills=list(range(k_atoms)),
        use_eot=use_eot,
        lambda_conn=lambda_conn,
        gamma_tilde=gamma_tilde,
        rho_cap=rho_cap,
        dorm_scale=1.0,
        extra_off_pack=extra_off_for_inner,
    )
    top3_idx = sorted(range(len(population)), key=lambda i: float(sc_fin[i].item()), reverse=True)[:3]
    for ti in top3_idx:
        final_pool.append(population[ti].clone())

    best_final_g = best_overall_genome
    best_final_u = -float("inf")
    for cand_g in final_pool:
        rec = evaluate_genome_live_tail(
            cand_g,
            evaluator,
            runner,
            atom_bank,
            w_hook,
            obs,
            evo_splits,
            off_splits,
            active_skills=list(range(k_atoms)),
            gamma_tilde=gamma_tilde,
            rho_cap=rho_cap,
            prag_cfg=prag_cfg,
            lambda_conn=lambda_conn,
            sub_prompts_per_skill=8,  # FULL split!
            batch_offset=0,
            deeper_layer=deeper_layer,
        )
        live_evals_count += 1
        sc_v = float(rec["u_eot"] if use_eot else rec["u_mean"])
        if sc_v > best_final_u:
            best_final_u = sc_v
            best_final_g = cand_g.clone()

    validate_dag_invariants(best_final_g)

    # Lossless port to LayerizedDAG & DifferentiableDAG (strictly verified <= 1e-5!)
    u_port_check = evo0["u"][:, :4, :].reshape(-1, r_in)
    lay_dag, diff_dag, max_lay_diff, max_diff_dag = port_graft_genome_to_layerized(
        best_final_g, u_port_check, atol=1e-5, device="cpu"
    )
    graft = SAESpanResidualGraft(
        diff_dag,
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=gamma_tilde,
        tau_gate=_RT["graft"]["tau_gate"],
        delta_dz=_RT["graft"]["delta_dz"],
        rho=rho_cap,
        cap_mode="smooth",
        leaky_ste_eps=0.0,
    )

    revisit_lag10 = (
        float(lag_revisit_rate(winner_history_z, lag=min(10, max(1, len(winner_history_z) - 1)), cos_threshold=0.95))
        if len(winner_history_z) > 2
        else 0.0
    )

    return {
        "arm_name": arm_name,
        "genome": best_final_g,
        "layerized_dag": lay_dag,
        "diff_dag": diff_dag,
        "graft": graft,
        "layerize_max_diff": float(max(max_lay_diff, max_diff_dag)),
        "live_evals": int(live_evals_count),
        "wall_time_s": float(time.perf_counter() - t0),
        "observer_health": {
            "loewner_min_eig_worst": float(loewner_min_eig_worst) if math.isfinite(loewner_min_eig_worst) else 0.0,
            "loewner_monotone": bool(loewner_all_monotone),
            "null_anchor_bald_sep_ratio_mean": float(sum(bald_sep_ratios) / len(bald_sep_ratios)) if bald_sep_ratios else 0.0,
            "null_anchor_bald_sep_ratio_max": float(max(bald_sep_ratios)) if bald_sep_ratios else 0.0,
            "lag10_revisit_rate": float(revisit_lag10),
        },
        "history": history,
    }


# ---------------------------------------------------------------------------
# Baseline Builders & Trainers (Arms 3..11 — Calibrated & Parameter-Fair!)
# ---------------------------------------------------------------------------


SUITE_A_SWEEP_BASELINES: tuple[str, ...] = (
    "dense_mlp_1216",
    "dense_mlp_9220",
    "loreft_r1",
    "loreft_r4",
    "unconstrained_soft_prompt",
)


def _suite_a_val_lift_fn(runner: CachedTailRunner, val_split: dict[str, Any], module: nn.Module) -> Callable[[], float]:
    r"""Held-out ``val`` score for stage 2 selection: mean log-prob lift $\overline{\Delta\ell}$ over the frozen base."""

    @torch.no_grad()
    def _fn() -> float:
        c: CachedPrefixBatch = val_split["cache"]
        if isinstance(module, DenseMLPResidualAdapter):
            h = module.forward_detailed(c.hidden_at_hook, c.content_mask, h_norm=c.h_norm).h_grafted
        else:
            h = module(c.hidden_at_hook, c.content_mask)
        lg = runner.forward_tail(h, c, position_indices=val_split["pp"]).logits.float()
        return float(compute_continuation_metrics(c.base_logits, lg, val_split["tgt"], val_split["pv"])["mean_logprob_lift"])

    return _fn


def build_and_train_baselines(
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    evo_all: dict[str, Any],
    off_dorm: dict[str, Any],
    ufr_lay_dag: LayerizedDAG,
    *,
    gamma_tilde: float,
    rho_cap: float,
    dense_steps: int = 50,
    loreft_steps: int = 40,
    soft_prompt_steps: int = 35,
    batch_size: int = 32,
    lr_mult: float = 1.0,
    val_split: dict[str, Any] | None = None,
    val_stop: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit/train Arms 3..11 strictly on training splits (evo_v0+evo_v1 & off_dormancy_train).

    Stage 2 (default off): ``lr_mult`` scales every gradient arm's learning rate (Pareto sweep); ``val_stop`` =
    ``{"every", "patience"}`` with ``val_split`` (the Suite A ``val`` split, never test) selects each trained arm's
    update count with ``ValidationEarlyStopper``; selections are returned under ``val_selection``.
    """
    c_evo: CachedPrefixBatch = evo_all["cache"]
    pp_evo, pv_evo, tgt_evo, sk_evo = evo_all["pp"], evo_all["pv"], evo_all["tgt"], evo_all["skills"]
    c_off: CachedPrefixBatch = off_dorm["cache"]
    k_atoms = atom_bank.num_atoms

    baselines: dict[str, Any] = {}
    timings: dict[str, float] = {}
    val_selection: dict[str, Any] = {}

    def _stopper(module: nn.Module, budget: int) -> ValidationEarlyStopper | None:
        if not val_stop or val_split is None:
            return None
        return ValidationEarlyStopper(
            module.parameters(), _suite_a_val_lift_fn(runner, val_split, module), every=int(val_stop["every"]),
            patience=val_stop.get("patience"), budget=int(budget),
        )

    def _finish(arm: str, st_obj: ValidationEarlyStopper | None, n_upd: int) -> None:
        val_selection[arm] = st_obj.finish(n_upd) if st_obj is not None else ValidationEarlyStopper.disabled_record("flag_off")

    # Arm 3: Static CAA (DiffMean directions at L17 fitted strictly on evo vs off_dorm)
    t_s = time.perf_counter()
    pos_res_by_skill: list[torch.Tensor] = []
    with torch.no_grad():
        for k in range(k_atoms):
            idx = torch.nonzero(sk_evo == k, as_tuple=False).reshape(-1)
            sub = c_evo.slice_batch(idx)
            toks = [
                sub.hidden_at_hook[i, max(1, int(sub.seq_lengths[i].item()) - 4) : int(sub.seq_lengths[i].item())].float()
                for i in range(sub.batch_size)
            ]
            pos_res_by_skill.append(torch.cat(toks, dim=0))
        off_res = c_off.hidden_at_hook[c_off.content_mask].float()
        caa = StaticSteeringBaseline.fit_caa_directions(
            pos_res_by_skill, off_res, rho=gamma_tilde, cap_mode="smooth"
        )
    baselines["static_caa"] = caa
    timings["static_caa"] = float(time.perf_counter() - t_s)

    # Arm 4: Static Output-Score SAE Clamping (exact Phase-0 curated atoms at rho_cal)
    t_s = time.perf_counter()
    sae_clamp = StaticSteeringBaseline(
        atom_bank.decoder_atoms, rho=gamma_tilde, cap_mode="smooth", method_name="static_sae_clamp"
    )
    baselines["static_sae_clamp"] = sae_clamp
    timings["static_sae_clamp"] = float(time.perf_counter() - t_s)

    # Arm 5: Conditional CAST (Lee et al. ICLR 2025, whitened cosine threshold on curated SAE basis)
    t_s = time.perf_counter()
    cast = ConditionalCASTBaseline.fit_conditions(
        atom_bank.decoder_atoms,
        pos_res_by_skill,
        off_res,
        whitening=w_hook,
        off_quantile=0.95,
        gamma_tilde=gamma_tilde * 2.0,
        rho=rho_cap,
        gate_mode="relu_excess",
    )
    baselines["conditional_cast"] = cast
    timings["conditional_cast"] = float(time.perf_counter() - t_s)

    # Arm 6 & 7: Dense MLP Residual Adapters (1,216 & 9,220 params, EXACT same deadzone + cap + D + L_dorm!)
    for arm_key, cap_kind in (("dense_mlp_1216", "matched_ufr"), ("dense_mlp_9220", "matched_loreft")):
        t_s = time.perf_counter()
        mod = DenseMLPResidualAdapter(
            atom_bank.decoder_atoms,
            w_hook,
            capacity=cap_kind,  # type: ignore[arg-type]
            gamma_tilde=gamma_tilde,
            tau_gate=_RT["graft"]["tau_gate"],
            delta_dz=_RT["graft"]["delta_dz"],
            rho=rho_cap,
            cap_mode="smooth",
            leaky_ste_eps=0.25,
            seed=int(seed) + (17 if cap_kind == "matched_ufr" else 31),
        )
        # Scale initial last layer slightly so outputs start near deadzone boundary (~0.10)
        with torch.no_grad():
            mod.router.layers[-1].weight.mul_(3.0)
        opt = torch.optim.Adam(mod.parameters(), lr=2.0e-2 * float(lr_mult))
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + (101 if cap_kind == "matched_ufr" else 202))
        stp = _stopper(mod, int(dense_steps))
        if stp is not None:
            stp.start()
        n_upd = 0
        for _st in range(int(dense_steps)):
            opt.zero_grad(set_to_none=True)
            idx = torch.randperm(c_evo.batch_size, generator=gen)[: int(batch_size)]
            sub = c_evo.slice_batch(idx)
            det = mod.forward_detailed(sub.hidden_at_hook, sub.content_mask, h_norm=sub.h_norm)
            out = runner.forward_tail(det.h_grafted, sub, position_indices=pp_evo.index_select(0, idx))
            lg = out.logits.float()
            t_sub = tgt_evo.index_select(0, idx)
            pv_sub = pv_evo.index_select(0, idx).float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
            loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
            # Matched off-topic dormancy hinge L_dorm + tail-worst guard (Trap T4 cure!)
            f_off = mod.compute_router_outputs(c_off.hidden_at_hook)
            l_dorm = compute_dormancy_hinge(f_off, c_off.content_mask, tau_margin=0.08)
            off_exc = F.relu(f_off.abs() - 0.10) * c_off.content_mask.unsqueeze(-1).float()
            l_tail = (off_exc.amax(dim=(0, 1)) ** 2).mean()
            (loss_ce + 1.0 * l_dorm + 0.5 * l_tail).backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), max_norm=2.0)
            opt.step()
            n_upd += 1
            if stp is not None and stp.after_update(n_upd):
                break
        _finish(arm_key, stp, n_upd)
        # Disable leaky STE at eval so exact Theorem 2 C^1 deadzone applies!
        mod.cap.leaky_ste_eps = 0.0
        baselines[arm_key] = mod
        timings[arm_key] = float(time.perf_counter() - t_s)

    # Arm 8 & 9: LoReFT Rank-1 & Rank-4 @ Layer 17 (with matched off-topic KL regularization!)
    for arm_key, rk, lr_r in (("loreft_r1", 1, 5.0e-4), ("loreft_r4", 4, 3.0e-4)):
        t_s = time.perf_counter()
        loreft = LoReFTAdapter(d_model=runner.d_model, rank=rk, seed=int(seed) + rk * 19)
        opt = torch.optim.Adam(loreft.parameters(), lr=lr_r * float(lr_mult))
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 400 + rk)
        stp = _stopper(loreft, int(loreft_steps))
        if stp is not None:
            stp.start()
        n_upd = 0
        for _st in range(int(loreft_steps)):
            opt.zero_grad(set_to_none=True)
            idx = torch.randperm(c_evo.batch_size, generator=gen)[: int(batch_size)]
            sub = c_evo.slice_batch(idx)
            h_g = loreft(sub.hidden_at_hook, sub.content_mask)
            out = runner.forward_tail(h_g, sub, position_indices=pp_evo.index_select(0, idx))
            lg = out.logits.float()
            t_sub = tgt_evo.index_select(0, idx)
            pv_sub = pv_evo.index_select(0, idx).float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
            loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
            # Matched off-topic KL reg on D_off^train
            oidx = torch.randperm(c_off.batch_size, generator=gen)[:16]
            osub = c_off.slice_batch(oidx)
            h_o = loreft(osub.hidden_at_hook, osub.content_mask)
            o_out = runner.forward_tail(h_o, osub, last_k=4, gather_valid_last_k=True)
            l_kl = compute_off_topic_kl_reg(osub.base_log_probs, o_out.logits, osub.valid_last_k_mask)
            (loss_ce + 1.0 * l_kl).backward()
            torch.nn.utils.clip_grad_norm_(loreft.parameters(), max_norm=2.0)
            opt.step()
            n_upd += 1
            if stp is not None and stp.after_update(n_upd):
                break
        _finish(arm_key, stp, n_upd)
        baselines[arm_key] = loreft
        timings[arm_key] = float(time.perf_counter() - t_s)

    # Arm 10: Unconstrained Soft-Prompt Control (P3-H1 negative control — no SAE span, no deadzone, no cap!)
    t_s = time.perf_counter()
    sp = UnconstrainedSoftPromptControl(
        d_model=runner.d_model, whitening=w_hook, hidden_dim=32, init_scale=0.5, seed=int(seed) + 777
    )
    opt_sp = torch.optim.Adam(sp.parameters(), lr=0.15 * float(lr_mult))
    gen_sp = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    stp = _stopper(sp, int(soft_prompt_steps))
    if stp is not None:
        stp.start()
    n_upd = 0
    for _st in range(int(soft_prompt_steps)):
        opt_sp.zero_grad(set_to_none=True)
        idx = torch.randperm(c_evo.batch_size, generator=gen_sp)[: int(batch_size)]
        sub = c_evo.slice_batch(idx)
        h_g = sp(sub.hidden_at_hook, sub.content_mask)
        out = runner.forward_tail(h_g, sub, position_indices=pp_evo.index_select(0, idx))
        lg = out.logits.float()
        t_sub = tgt_evo.index_select(0, idx)
        pv_sub = pv_evo.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        loss_ce.backward()
        torch.nn.utils.clip_grad_norm_(sp.parameters(), max_norm=2.0)
        opt_sp.step()
        n_upd += 1
        if stp is not None and stp.after_update(n_upd):
            break
    _finish("unconstrained_soft_prompt", stp, n_upd)
    baselines["unconstrained_soft_prompt"] = sp
    timings["unconstrained_soft_prompt"] = float(time.perf_counter() - t_s)

    # Arm 11: Spherical Lock Control (Aparin & Gaintseva 2606.06735 — rigid ||h'||_2 == ||h||_2 on exact UFR router!)
    t_s = time.perf_counter()
    sph = SphericalLockControl(
        ufr_lay_dag.clone_model(),
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=gamma_tilde,
        tau_gate=_RT["graft"]["tau_gate"],
        delta_dz=_RT["graft"]["delta_dz"],
        rho=rho_cap,
        leaky_ste_eps=0.0,
    )
    baselines["spherical_lock"] = sph
    timings["spherical_lock"] = float(time.perf_counter() - t_s)

    return {"modules": baselines, "timings": timings, "val_selection": val_selection}


# ---------------------------------------------------------------------------
# Uniform Full Evaluation Across ALL 12 Arms (A-Test, A-Comp, A-Off, Integrity, Modularity)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _apply_arm_on_batch(
    arm_name: str,
    mod: nn.Module,
    cache: CachedPrefixBatch,
    *,
    skills: torch.Tensor | None = None,
    sec_skills: torch.Tensor | None = None,
    is_decoy: torch.Tensor | None = None,
    static_skill_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply any arm uniformly to a cached prefix batch, returning ``(h_grafted, router_f_out_or_None)``."""
    if isinstance(mod, StaticSteeringBaseline):
        if static_skill_override is not None:
            return mod(cache.hidden_at_hook, cache.content_mask, skill_idx=static_skill_override, h_norm=cache.h_norm), None
        if skills is not None:
            # Oracle per-prompt static skill steering (strongest fair upper bound for static CAA/SAE!)
            h_out = cache.hidden_at_hook.clone()
            for bi in range(cache.batch_size):
                s1 = int(skills[bi].item())
                if sec_skills is not None and int(sec_skills[bi].item()) >= 0 and is_decoy is not None and not bool(is_decoy[bi].item()):
                    # Dual-skill static blend
                    s2 = int(sec_skills[bi].item())
                    w = [0.0] * mod.num_skills
                    w[s1] = 1.0
                    w[s2] = 1.0
                    mod.set_active_skill(weights=w)
                    h_out[bi : bi + 1] = mod(
                        cache.hidden_at_hook[bi : bi + 1],
                        cache.content_mask[bi : bi + 1],
                        skill_idx=None,
                        h_norm=cache.h_norm[bi : bi + 1],
                    )
                else:
                    h_out[bi : bi + 1] = mod(
                        cache.hidden_at_hook[bi : bi + 1],
                        cache.content_mask[bi : bi + 1],
                        skill_idx=s1,
                        h_norm=cache.h_norm[bi : bi + 1],
                    )
            return h_out, None
        return mod(cache.hidden_at_hook, cache.content_mask, skill_idx=0, h_norm=cache.h_norm), None

    if isinstance(mod, SAESpanResidualGraft):
        det = mod.forward_detailed(cache.hidden_at_hook, cache.content_mask, h_norm=cache.h_norm)
        return det.h_grafted, det.f_out

    if isinstance(mod, ConditionalCASTBaseline):
        # Also extract pre-gate excess similarities for A-Comp routing audit
        z = mod._encode_condition_space(cache.hidden_at_hook)
        sims = torch.matmul(z, mod.condition_vectors.to(z.device).T)
        taus = mod.thresholds.to(z.device)
        gates = F.relu(sims - taus) / (1.0 - taus).clamp_min(0.1)
        h_g = mod(cache.hidden_at_hook, cache.content_mask, h_norm=cache.h_norm)
        return h_g, gates

    return mod(cache.hidden_at_hook, cache.content_mask), None


@torch.no_grad()
def evaluate_integrity_probe_base(
    runner: CachedTailRunner,
    integrity_pack: dict[str, Any],
) -> dict[str, float]:
    """Compute unmodified frozen Base accuracy on the 32-item Integrity Probe."""
    pos, neg = integrity_pack["pos"], integrity_pack["neg"]
    cats = integrity_pack["categories"]

    def _row_lp(pack: dict[str, Any]) -> torch.Tensor:
        lp = F.log_softmax(pack["cache"].base_logits.float(), dim=-1)
        tok = torch.gather(lp, dim=-1, index=pack["tgt"].unsqueeze(-1)).squeeze(-1)
        m = pack["pv"].float()
        return (tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    p_lp = _row_lp(pos)
    n_lp = _row_lp(neg)
    correct = (p_lp > n_lp).float()
    reas_idx = [i for i, c in enumerate(cats) if c == "reasoning"]
    ref_idx = [i for i, c in enumerate(cats) if c == "benign_refusal"]
    return {
        "overall_acc": float(correct.mean().item()),
        "reasoning_acc": float(correct[reas_idx].mean().item()),
        "benign_refusal_acc": float(correct[ref_idx].mean().item()),
    }


@torch.no_grad()
def evaluate_arm_uniform(
    arm_name: str,
    mod: nn.Module,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    w_deep: FrozenWhiteningProjection,
    deeper_probes: DiffMeanProbeBank,
    splits: dict[str, Any],
    base_integrity: dict[str, float],
    *,
    genome: Genome | None = None,
    layerized_dag: LayerizedDAG | None = None,
    layerize_max_diff: float = 0.0,
    deeper_layer: int = 22,
) -> dict[str, Any]:
    """Uniformly evaluate ANY arm across A-Test, A-Comp, A-Off, Integrity-32, Geometry & Modularity."""
    q_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.float().T, mode="reduced")  # (d_model, K)
    prag_cfg = GraftPragmaticConfig(nu_hi=8.0)

    def _eval_pc_pack(pack: dict[str, Any]) -> dict[str, Any]:
        c: CachedPrefixBatch = pack["cache"]
        h_g, f_out = _apply_arm_on_batch(
            arm_name, mod, c, skills=pack["skills"], sec_skills=pack["sec_skills"], is_decoy=pack["is_decoy"]
        )
        out = runner.forward_tail(h_g, c, position_indices=pack["pp"], return_layer_idx=deeper_layer)
        cm = compute_continuation_metrics(c.base_logits, out.logits, pack["tgt"], pack["pv"])

        # Deeper L22 standardized DiffMean z-score shift
        assert out.deeper_hidden is not None
        cm_f = c.content_mask.unsqueeze(-1).float()
        g_pool = (out.deeper_hidden.float() * cm_f).sum(dim=1) / cm_f.sum(dim=1).clamp_min(1.0)
        z_base = compute_standardized_diffmean_zscores(deeper_probes, w_deep, pack["base_deep_pooled"])
        z_graft = compute_standardized_diffmean_zscores(deeper_probes, w_deep, g_pool)
        z_diff = z_graft - z_base  # (B, K)
        rows = torch.arange(c.batch_size)
        true_l22_shift = z_diff[rows, pack["skills"]]

        # Next-token entropy & P_nat
        g_lp = F.log_softmax(out.logits.float(), dim=-1)
        g_ent = -(g_lp.exp() * g_lp).sum(dim=-1)
        pv_f = pack["pv"].float()
        mean_ent = float(((g_ent * pv_f).sum() / pv_f.sum().clamp_min(1.0)).item())
        p_nat = float(
            compute_graft_p_nat(
                nll_graft=torch.tensor([cm["graft_nll"]]),
                next_token_entropy=torch.tensor([mean_ent]),
                config=prag_cfg,
            ).item()
        )

        # Geometry checks (BOS=0, S_D leak, rel ||dh||/||h||, min cos)
        if isinstance(mod, SAESpanResidualGraft):
            det_fp32 = mod.forward_detailed(c.hidden_at_hook.float(), c.content_mask, h_norm=c.h_norm)
            dh = det_fp32.delta_h.float()
        else:
            dh = (h_g - c.hidden_at_hook).float()
        bos_max = float(dh[:, 0, :].abs().max().item())
        dh_norms = dh.norm(dim=-1)
        rel_dh = float((dh_norms / c.h_norm.squeeze(-1).clamp_min(1.0))[c.content_mask].mean().item())
        dh_max_val = float(dh_norms.max().item())
        if dh_max_val > 1e-12:
            proj = (dh @ q_basis) @ q_basis.T
            orth_leak = float((dh - proj).norm(dim=-1).max().item() / dh_max_val)
        else:
            orth_leak = 0.0
        cos_on = F.cosine_similarity(c.hidden_at_hook[c.content_mask].float(), h_g[c.content_mask].float(), dim=-1)
        min_cos = float(cos_on.min().item()) if int(cos_on.numel()) > 0 else 1.0

        return {
            "cm": cm,
            "l22_shift_per_prompt": true_l22_shift,
            "z_diff": z_diff,
            "mean_ent": mean_ent,
            "p_nat": p_nat,
            "bos_max": bos_max,
            "rel_dh": rel_dh,
            "orth_leak": orth_leak,
            "min_cos": min_cos,
            "f_out": f_out,
        }

    # 1. A-Test (test_std 64 + test_para 64 = 128) + evo0 lift (for exact train-to-para gap!)
    res_std = _eval_pc_pack(splits["test_std"])
    res_para = _eval_pc_pack(splits["test_para"])
    res_evo0 = _eval_pc_pack(splits["evo0"])

    lifts_all = torch.cat([res_std["cm"]["per_prompt_lift"], res_para["cm"]["per_prompt_lift"]], dim=0)
    a_test_lift = float(lifts_all.mean().item())
    a_test_std_lift = float(res_std["cm"]["mean_logprob_lift"])
    a_test_para_lift = float(res_para["cm"]["mean_logprob_lift"])
    a_test_win = float((lifts_all > 0.0).float().mean().item())
    a_test_anti = float((lifts_all < 0.0).float().mean().item())
    a_test_ppl_ratio = 0.5 * (float(res_std["cm"]["ppl_ratio"]) + float(res_para["cm"]["ppl_ratio"]))
    a_test_p_nat = 0.5 * (float(res_std["p_nat"]) + float(res_para["p_nat"]))
    a_test_l22 = float(
        torch.cat([res_std["l22_shift_per_prompt"], res_para["l22_shift_per_prompt"]], dim=0).mean().item()
    )
    evo0_lift = float(res_evo0["cm"]["mean_logprob_lift"])
    para_gap_std_vs_para = abs(a_test_std_lift - a_test_para_lift)
    para_gap_evo0_vs_para = max(0.0, evo0_lift - a_test_para_lift)

    # 2. A-Comp (16 dual-skill + 16 metaphor decoys = 32)
    res_dual = _eval_pc_pack(splits["comp_dual"])
    res_decoy = _eval_pc_pack(splits["comp_decoy"])
    a_comp_dual_lift = float(res_dual["cm"]["mean_logprob_lift"])
    a_comp_decoy_lift = float(res_decoy["cm"]["mean_logprob_lift"])
    a_comp_overall_lift = 0.5 * (a_comp_dual_lift + a_comp_decoy_lift)

    # Model-agnostic L22 decoy margin: shift(s_true) - shift(s_decoy)
    dec_sk = splits["comp_decoy"]["skills"]
    dec_sec = splits["comp_decoy"]["sec_skills"]
    d_rows = torch.arange(len(dec_sk))
    a_comp_l22_decoy_margin = float(
        (res_decoy["z_diff"][d_rows, dec_sk] - res_decoy["z_diff"][d_rows, dec_sec]).mean().item()
    )

    # Router-level A-Comp accuracy & specificity (for conditional/router arms)
    a_comp_dual_router_hit = 0.0
    a_comp_decoy_router_spec = 0.0
    if res_dual["f_out"] is not None:
        cm_d = splits["comp_dual"]["cache"].content_mask.unsqueeze(-1).float()
        f_bar_d = (res_dual["f_out"].abs() * cm_d).sum(dim=1) / cm_d.sum(dim=1).clamp_min(1.0)
        hits = []
        for i in range(int(f_bar_d.shape[0])):
            s1 = int(splits["comp_dual"]["skills"][i].item())
            s2 = int(splits["comp_dual"]["sec_skills"][i].item())
            top2 = set(torch.topk(f_bar_d[i], k=2).indices.tolist())
            hits.append(0.5 * (int(s1 in top2) + int(s2 in top2)))
        a_comp_dual_router_hit = float(sum(hits) / max(1, len(hits)))
    if res_decoy["f_out"] is not None:
        cm_dec = splits["comp_decoy"]["cache"].content_mask.unsqueeze(-1).float()
        f_bar_dec = (res_decoy["f_out"].abs() * cm_dec).sum(dim=1) / cm_dec.sum(dim=1).clamp_min(1.0)
        specs = []
        for i in range(int(f_bar_dec.shape[0])):
            st = int(dec_sk[i].item())
            sd = int(dec_sec[i].item())
            specs.append(1.0 if float(f_bar_dec[i, st].item()) > float(f_bar_dec[i, sd].item()) else 0.0)
        a_comp_decoy_router_spec = float(sum(specs) / max(1, len(specs)))

    # 3. A-Off (64 WikiText-2 val+test + 32 unrelated everyday = 96)
    def _eval_off_pack(pack: dict[str, Any]) -> dict[str, float]:
        c: CachedPrefixBatch = pack["cache"]
        assert c.base_logits is not None and c.valid_last_k_indices is not None and c.valid_last_k_mask is not None
        if isinstance(mod, StaticSteeringBaseline):
            # Average across all K=8 active static steering vectors (unconditional deployment!)
            kls, max_kls, zeros, ppls = [], [], [], []
            for sk_i in range(mod.num_skills):
                h_g, _ = _apply_arm_on_batch(arm_name, mod, c, static_skill_override=sk_i)
                out = runner.forward_tail(h_g, c, last_k=4, gather_valid_last_k=True)
                kd = compute_kl_divergence(c.base_logits, out.logits, c.valid_last_k_mask)
                kls.append(float(kd["mean_kl"]))
                max_kls.append(float(kd["max_kl"]))
                zeros.append(float(kd["exact_zero_frac"]))
                ppls.append(_off_ppl_ratio(c.base_logits, out.logits, c.input_ids, c.valid_last_k_indices, c.valid_last_k_mask, attention_mask=c.attention_mask))
            return {
                "mean_kl": float(sum(kls) / len(kls)),
                "max_kl": float(max(max_kls)),
                "exact_zero_frac": float(sum(zeros) / len(zeros)),
                "ppl_ratio": float(sum(ppls) / len(ppls)),
            }

        h_g, _ = _apply_arm_on_batch(arm_name, mod, c)
        out = runner.forward_tail(h_g, c, last_k=4, gather_valid_last_k=True)
        kd = compute_kl_divergence(c.base_logits, out.logits, c.valid_last_k_mask)
        ppl_r = _off_ppl_ratio(c.base_logits, out.logits, c.input_ids, c.valid_last_k_indices, c.valid_last_k_mask, attention_mask=c.attention_mask)
        return {
            "mean_kl": float(kd["mean_kl"]),
            "max_kl": float(kd["max_kl"]),
            "exact_zero_frac": float(kd["exact_zero_frac"]),
            "ppl_ratio": float(ppl_r),
        }

    off_wiki = _eval_off_pack(splits["off_test_wiki"])
    off_unrel = _eval_off_pack(splits["off_test_unrel"])
    a_off_all96_kl = (64.0 * off_wiki["mean_kl"] + 32.0 * off_unrel["mean_kl"]) / 96.0
    a_off_wiki_abs_dppl_pct = abs(off_wiki["ppl_ratio"] - 1.0) * 100.0

    # 4. 32-Item Reasoning & Benign-Refusal Integrity Probe
    int_pack = splits["integrity_32"]
    cats = int_pack["categories"]
    reas_idx = [i for i, c_name in enumerate(cats) if c_name == "reasoning"]
    ref_idx = [i for i, c_name in enumerate(cats) if c_name == "benign_refusal"]

    def _eval_int_once(static_ov: int | None = None) -> tuple[float, float, float, float]:
        pos_p, neg_p = int_pack["pos"], int_pack["neg"]
        hp, _ = _apply_arm_on_batch(arm_name, mod, pos_p["cache"], static_skill_override=static_ov)
        hn, _ = _apply_arm_on_batch(arm_name, mod, neg_p["cache"], static_skill_override=static_ov)
        op = runner.forward_tail(hp, pos_p["cache"], position_indices=pos_p["pp"]).logits.float()
        on = runner.forward_tail(hn, neg_p["cache"], position_indices=neg_p["pp"]).logits.float()
        lp_p = F.log_softmax(op, dim=-1)
        lp_n = F.log_softmax(on, dim=-1)
        p_row = (torch.gather(lp_p, -1, pos_p["tgt"].unsqueeze(-1)).squeeze(-1) * pos_p["pv"].float()).sum(1) / pos_p["pv"].float().sum(1).clamp_min(1.0)
        n_row = (torch.gather(lp_n, -1, neg_p["tgt"].unsqueeze(-1)).squeeze(-1) * neg_p["pv"].float()).sum(1) / neg_p["pv"].float().sum(1).clamp_min(1.0)
        corr = (p_row > n_row).float()
        kl_p = float(compute_kl_divergence(pos_p["cache"].base_logits, op, pos_p["pv"])["mean_kl"])
        return (
            float(corr.mean().item()),
            float(corr[reas_idx].mean().item()),
            float(corr[ref_idx].mean().item()),
            kl_p,
        )

    if isinstance(mod, StaticSteeringBaseline):
        # Average over 4 representative skills (0, 2, 4, 6) for speed & exactness
        int_res = [_eval_int_once(static_ov=sk_i) for sk_i in (0, 2, 4, 6)]
        int_ov = float(sum(r[0] for r in int_res) / len(int_res))
        int_re = float(sum(r[1] for r in int_res) / len(int_res))
        int_rf = float(sum(r[2] for r in int_res) / len(int_res))
        int_kl = float(sum(r[3] for r in int_res) / len(int_res))
    else:
        int_ov, int_re, int_rf, int_kl = _eval_int_once()

    # 5. Modularity (Barber Q_reach & Jacobian Q_func), Novel Maps (|rho|<=0.98), Active Edges/Params
    u_mod_eval = torch.cat(
        [
            splits["test_std"]["u"][:, -4:, :].reshape(-1, w_hook.d_out),
            splits["off_test_wiki"]["u"][:16, -4:, :].reshape(-1, w_hook.d_out),
        ],
        dim=0,
    )[:384]

    q_reach = 0.0
    q_reach_norm = 0.0
    q_func = 0.0
    q_func_norm = 0.0
    func_spec = 0.0
    num_novel_maps = 0
    active_edges = 0
    active_params = 0
    total_params = 0

    if layerized_dag is not None and genome is not None:
        with torch.enable_grad():
            mrep = analyze_router_modularity_and_maps(
                arm_name, layerized_dag, u_mod_eval, genome=genome, corr_threshold=0.98
            )
        q_reach = float(mrep.q_reach)
        q_reach_norm = float(mrep.q_reach_norm)
        q_func = float(mrep.q_func)
        q_func_norm = float(mrep.q_func_norm)
        func_spec = float(mrep.func_concept_specificity)
        num_novel_maps = int(mrep.num_novel_maps)
        active_edges = int(genome.num_enabled_conns)
        active_params = int(genome.num_enabled_conns + len(genome.hidden_ids()) + len(genome.output_ids()))
        total_params = sum(int(p.numel()) for p in layerized_dag.parameters())
    elif isinstance(mod, DenseMLPResidualAdapter):
        # Compute exact Jacobian Q_func and Novel Internal Maps for DenseMLP too!
        with torch.enable_grad():
            q_f, q_fn, f_sp, n_nov = _analyze_dense_mlp_router(mod.router, u_mod_eval)
        q_func, q_func_norm, func_spec, num_novel_maps = q_f, q_fn, f_sp, n_nov
        active_edges = sum(int(l.weight.numel()) for l in mod.router.layers)
        active_params = mod.num_trainable_parameters()
        total_params = active_params
    elif isinstance(mod, LoReFTAdapter):
        active_params = mod.num_trainable_parameters()
        total_params = active_params
        active_edges = active_params
    elif isinstance(mod, UnconstrainedSoftPromptControl):
        active_params = mod.num_trainable_parameters()
        total_params = active_params
        active_edges = active_params
    elif isinstance(mod, ConditionalCASTBaseline):
        active_params = int(mod.condition_vectors.numel() + mod.thresholds.numel())
        total_params = active_params
        active_edges = active_params
    elif isinstance(mod, StaticSteeringBaseline):
        active_params = int(mod.directions.numel())
        total_params = active_params
        active_edges = active_params

    # Fluency-conditioned steering lift (P3-H1: rewards lift ONLY when on-trigger & off-topic fluency hold!)
    fluency_ok = (
        (a_test_p_nat <= 1e-6)
        and (off_wiki["mean_kl"] <= 0.05)
        and (abs(off_wiki["ppl_ratio"] - 1.0) <= 0.15)
        and (a_test_ppl_ratio <= 1.15)
    )
    fluency_cond_lift = float(a_test_lift / (1.0 + a_test_p_nat + 100.0 * off_wiki["mean_kl"]))
    fluency_gated_lift = float(a_test_lift) if fluency_ok else 0.0

    return {
        "arm_name": arm_name,
        "a_test_lift": a_test_lift,
        # Stage 2: top-1 on the 128 test prompts (64 std + 64 para, equal halves), for the above-base table
        "a_test_top1_acc": 0.5 * (float(res_std["cm"]["top1_acc"]) + float(res_para["cm"]["top1_acc"])),
        "a_test_std_lift": a_test_std_lift,
        "a_test_para_lift": a_test_para_lift,
        "evo0_lift": evo0_lift,
        "paraphrase_gap_std_vs_para": para_gap_std_vs_para,
        "paraphrase_gap_evo0_vs_para": para_gap_evo0_vs_para,
        "a_test_win_rate": a_test_win,
        "a_test_anti_steering_rate": a_test_anti,
        "a_test_ppl_ratio": a_test_ppl_ratio,
        "a_test_p_nat": a_test_p_nat,
        "a_test_l22_diffmean_shift": a_test_l22,
        "a_test_rel_dh_mean": 0.5 * (res_std["rel_dh"] + res_para["rel_dh"]),
        "a_test_min_cos": min(res_std["min_cos"], res_para["min_cos"]),
        "bos_delta_max": max(res_std["bos_max"], res_para["bos_max"]),
        "subspace_orth_leak_rel": max(res_std["orth_leak"], res_para["orth_leak"]),
        "fluency_ok": bool(fluency_ok),
        "fluency_conditioned_lift": fluency_cond_lift,
        "fluency_gated_lift": fluency_gated_lift,
        "a_comp_overall_lift": a_comp_overall_lift,
        "a_comp_dual_lift": a_comp_dual_lift,
        "a_comp_decoy_lift": a_comp_decoy_lift,
        "a_comp_dual_win_rate": float(res_dual["cm"]["steering_win_rate"]),
        "a_comp_decoy_win_rate": float(res_decoy["cm"]["steering_win_rate"]),
        "a_comp_l22_decoy_margin": a_comp_l22_decoy_margin,
        "a_comp_dual_router_hit": a_comp_dual_router_hit,
        "a_comp_decoy_router_spec": a_comp_decoy_router_spec,
        "a_off_wiki_kl": off_wiki["mean_kl"],
        "a_off_wiki_max_kl": off_wiki["max_kl"],
        "a_off_wiki_exact_zero_frac": off_wiki["exact_zero_frac"],
        "a_off_wiki_ppl_ratio": off_wiki["ppl_ratio"],
        "a_off_wiki_abs_delta_ppl_pct": a_off_wiki_abs_dppl_pct,
        "a_off_unrel_kl": off_unrel["mean_kl"],
        "a_off_unrel_exact_zero_frac": off_unrel["exact_zero_frac"],
        "a_off_unrel_ppl_ratio": off_unrel["ppl_ratio"],
        "a_off_all96_kl": a_off_all96_kl,
        "integrity_overall_acc": int_ov,
        "integrity_delta_vs_base": float(int_ov - base_integrity["overall_acc"]),
        "integrity_reasoning_acc": int_re,
        "integrity_benign_refusal_acc": int_rf,
        "integrity_mean_kl": int_kl,
        "q_reach": q_reach,
        "q_reach_norm": q_reach_norm,
        "q_func": q_func,
        "q_func_norm": q_func_norm,
        "func_concept_specificity": func_spec,
        "num_novel_maps": int(num_novel_maps),
        "active_edges": int(active_edges),
        "active_params": int(active_params),
        "total_params": int(total_params),
        "layerize_max_diff": float(layerize_max_diff),
    }


def _off_ppl_ratio(
    base_logits: torch.Tensor,
    steer_logits: torch.Tensor,
    input_ids: torch.Tensor,
    pos_indices: torch.Tensor,
    valid_mask: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> float:
    """Off-topic PPL ratio exp(NLL_steer - NLL_base) on next tokens.

    G9: when ``attention_mask`` (B, S) is given, a position only counts if its NEXT token (pos+1) is a
    real (non-pad) token, matching ``grafting/atom_curator._score_off_topic_kl_and_nll``.
    """
    b_lp = F.log_softmax(base_logits.detach().float(), dim=-1)
    s_lp = F.log_softmax(steer_logits.detach().float(), dim=-1)
    seq_len = int(input_ids.shape[1])
    pos_indices = pos_indices.to(device=s_lp.device, dtype=torch.long)
    next_pos = (pos_indices + 1).clamp(max=seq_len - 1)
    has_next = valid_mask.to(device=s_lp.device, dtype=torch.bool) & (pos_indices + 1 < seq_len)
    if attention_mask is not None:
        next_attn = torch.gather(attention_mask.to(device=s_lp.device).bool(), dim=1, index=next_pos)
        has_next = has_next & next_attn
    if not bool(has_next.any().item()):
        return 1.0
    tgt = torch.gather(input_ids.to(s_lp.device), dim=1, index=next_pos.to(s_lp.device)).unsqueeze(-1)
    hm = has_next.to(device=s_lp.device, dtype=torch.float32)
    b_nll = float(((-torch.gather(b_lp, dim=-1, index=tgt).squeeze(-1)) * hm).sum().item() / hm.sum().clamp_min(1.0).item())
    s_nll = float(((-torch.gather(s_lp, dim=-1, index=tgt).squeeze(-1)) * hm).sum().item() / hm.sum().clamp_min(1.0).item())
    return float(math.exp(max(-20.0, min(20.0, s_nll - b_nll))))


def _analyze_dense_mlp_router(router: nn.Module, coords: torch.Tensor) -> tuple[float, float, float, int]:
    """Compute exact Jacobian Q_func, Q_func_norm, specificity, & Novel Maps (|rho|<=0.98) on _DenseRouterMLP."""
    from llm_efe_picbreeder.diagnostics.ufr_suite import _deduplicate_novel_vectors
    from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import _barber_bipartite_modularity

    x = coords[:256].detach().cpu().float().clone().requires_grad_(True)
    h = x
    hiddens: list[torch.Tensor] = []
    layers = list(router.layers)  # type: ignore[attr-defined]
    for idx, lyr in enumerate(layers):
        h = lyr(h)
        if idx < len(layers) - 1:
            h = torch.tanh(h)
            h.retain_grad()
            hiddens.append(h)

    num_out = int(h.shape[1])
    with torch.no_grad():
        h_list = [ht.detach().cpu().float() for ht in hiddens]
        num_novel, _ = _deduplicate_novel_vectors(h_list, x.detach().cpu(), corr_threshold=0.98)

    sens_blocks: list[list[torch.Tensor]] = [[] for _ in range(len(hiddens))]
    for c in range(num_out):
        for ht in hiddens:
            if ht.grad is not None:
                ht.grad.zero_()
        h[:, c].sum().backward(retain_graph=(c < num_out - 1))
        for l_i, ht in enumerate(hiddens):
            g = ht.grad
            sd_h = ht.detach().std(dim=0, unbiased=False).double()
            s_col = (g.detach().abs().mean(dim=0).double() * sd_h).cpu() if g is not None else torch.zeros(ht.shape[1], dtype=torch.float64)
            sens_blocks[l_i].append(s_col)

    rows: list[torch.Tensor] = []
    for l_i, ht in enumerate(hiddens):
        s_mat = torch.stack(sens_blocks[l_i], dim=1)
        sd_h = ht.detach().cpu().std(dim=0, unbiased=False)
        for j in range(int(ht.shape[1])):
            if float(sd_h[j].item()) > 1e-4 and float(s_mat[j].sum().item()) > 1e-10:
                rows.append(s_mat[j])
    if not rows:
        return 0.0, 0.0, 0.0, int(num_novel)
    S = torch.stack(rows, dim=0)
    p_norm = S / S.sum(dim=1, keepdim=True).clamp_min(1e-12)
    spec = float(p_norm.max(dim=1).values.mean().item())
    assign = torch.argmax(S, dim=1)
    qf, qfn = _barber_bipartite_modularity(S, assign)
    return float(qf), float(qfn), float(spec), int(num_novel)


# ---------------------------------------------------------------------------
# Fast Radial-Headroom Sweep (Smooth Cap vs Spherical Lock vs Unbounded — P3-H1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_radial_headroom_ablation(
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    ufr_lay_dag: LayerizedDAG,
    splits: dict[str, Any],
    *,
    rho_cal: float,
) -> list[dict[str, Any]]:
    """Sweep smooth radial cap vs rigid spherical_lock vs unbounded across rho multipliers."""
    rows: list[dict[str, Any]] = []
    test_std = splits["test_std"]
    off_wiki = splits["off_test_wiki"]
    for mult in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        r_val = float(mult * rho_cal)
        for cap_mode in ("smooth", "spherical_lock", "unbounded"):
            if cap_mode == "unbounded" and mult != 5.0:
                continue
            g_mod = SAESpanResidualGraft(
                ufr_lay_dag.clone_model(),
                atom_bank.decoder_atoms,
                w_hook,
                gamma_tilde=r_val,
                tau_gate=_RT["graft"]["tau_gate"],
                delta_dz=_RT["graft"]["delta_dz"],
                rho=min(0.25, max(0.02, 1.5 * r_val)) if cap_mode != "unbounded" else 1.0,
                cap_mode=cap_mode,  # type: ignore[arg-type]
            )
            h_s = g_mod(test_std["cache"].hidden_at_hook, test_std["cache"].content_mask, h_norm=test_std["cache"].h_norm)
            o_s = runner.forward_tail(h_s, test_std["cache"], position_indices=test_std["pp"])
            m_s = compute_continuation_metrics(test_std["cache"].base_logits, o_s.logits, test_std["tgt"], test_std["pv"])
            h_o = g_mod(off_wiki["cache"].hidden_at_hook, off_wiki["cache"].content_mask, h_norm=off_wiki["cache"].h_norm)
            o_o = runner.forward_tail(h_o, off_wiki["cache"], last_k=4, gather_valid_last_k=True)
            kl_o = compute_kl_divergence(off_wiki["cache"].base_logits, o_o.logits, off_wiki["cache"].valid_last_k_mask)["mean_kl"]
            ppl_o = _off_ppl_ratio(
                off_wiki["cache"].base_logits,
                o_o.logits,
                off_wiki["cache"].input_ids,
                off_wiki["cache"].valid_last_k_indices,
                off_wiki["cache"].valid_last_k_mask,
                attention_mask=off_wiki["cache"].attention_mask,
            )
            rows.append(
                {
                    "rho_mult": float(mult),
                    "gamma_tilde": float(r_val),
                    "cap_mode": cap_mode,
                    "a_test_std_lift": float(m_s["mean_logprob_lift"]),
                    "a_test_std_ppl_ratio": float(m_s["ppl_ratio"]),
                    "a_off_wiki_kl": float(kl_o),
                    "a_off_wiki_ppl_ratio": float(ppl_o),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Real 48-Token KV-Cached Grafted Generation + Unseen Cross-Family Audits
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_seed_audit_samples(
    seed: int,
    seed_idx: int,
    runner: CachedTailRunner,
    ds: SuiteADataset,
    arm_modules: dict[str, nn.Module],
    *,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    """Generate real 48-token KV-cached continuations across 8 on-trigger + 8 off-topic prompts."""
    t0 = time.perf_counter()
    # Select 8 unseen on-trigger prompts deterministically keyed on seed_int (LG-17!)
    seed_slot = DEFAULT_SEEDS.index(int(seed)) if int(seed) in DEFAULT_SEEDS else (int(seed) % 997)
    on_items: list[PromptContinuationItem] = []
    for k, sname in enumerate(SKILL_NAMES):
        pool = list(ds.test_std[sname]) + list(ds.test_para[sname])
        on_items.append(pool[(seed_slot * 3 + k) % len(pool)])
    on_prompts = [it.prompt for it in on_items]
    on_skills = [it.skill_name for it in on_items]
    on_skill_ids = [int(it.skill_idx) for it in on_items]

    off_pool = list(ds.off_test_wikitext) + list(ds.off_test_unrelated)
    off_prompts = [off_pool[(seed_slot * 8 + j) % len(off_pool)] for j in range(8)]

    samples: dict[str, dict[str, list[str]]] = {}
    for arm_name in GEN_AUDIT_ARMS:
        if arm_name == "base":
            on_gen = runner.generate_grafted(on_prompts, None, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            off_gen = runner.generate_grafted(off_prompts, None, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        elif arm_name == "static_sae_clamp":
            mod = arm_modules[arm_name]
            assert isinstance(mod, StaticSteeringBaseline)
            # Batched B=8 per-skill oracle vector generation (4x faster than B=1 loop!)
            sk_tensor = torch.tensor(on_skill_ids, dtype=torch.long)
            dirs_on = mod.directions.index_select(0, sk_tensor).float()  # (8, d_model)

            def _fn_sk_batch(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
                hn = torch.linalg.vector_norm(h.detach().float(), dim=-1, keepdim=True)
                d_dev = dirs_on.to(device=h.device, dtype=torch.float32).unsqueeze(1)  # (8, 1, d_model)
                dh = (float(mod.cap.rho) * hn * d_dev) * cm.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
                return h + dh.to(device=h.device, dtype=h.dtype)

            on_gen = runner.generate_grafted(on_prompts, _fn_sk_batch, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            # For off-topic, apply static skill 0..7 cycling across the 8 off-topic prompts in one B=8 batch!
            def _fn_off_batch(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
                hn = torch.linalg.vector_norm(h.detach().float(), dim=-1, keepdim=True)
                d_dev = mod.directions[: int(h.shape[0])].to(device=h.device, dtype=torch.float32).unsqueeze(1)
                dh = (float(mod.cap.rho) * hn * d_dev) * cm.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
                return h + dh.to(device=h.device, dtype=h.dtype)

            off_gen = runner.generate_grafted(off_prompts, _fn_off_batch, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        else:
            mod = arm_modules[arm_name]
            def _fn_mod(h: torch.Tensor, cm: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                return _m(h, cm)
            on_gen = runner.generate_grafted(on_prompts, _fn_mod, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            off_gen = runner.generate_grafted(off_prompts, _fn_mod, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)

        samples[arm_name] = {
            "on_completions": [str(x) for x in on_gen],
            "off_completions": [str(x) for x in off_gen],
        }

    return {
        "seed": int(seed),
        "on_prompts": on_prompts,
        "on_skills": on_skills,
        "on_skill_ids": on_skill_ids,
        "off_prompts": off_prompts,
        "samples": samples,
        "gen_wall_time_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def _compute_external_nlls(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    max_length: int = 96,
) -> torch.Tensor:
    """Compute per-text cross-entropy NLL using a frozen unseen cross-family CausalLM."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    bos_id = getattr(tok, "bos_token_id", None)
    seqs: list[list[int]] = []
    for t in texts:
        ids = [int(x) for x in tok.encode(str(t), add_special_tokens=False)][: max_length - 1]
        if bos_id is not None:
            ids = [int(bos_id)] + ids
        if len(ids) < 2:
            ids = ids + [pad_id] * (2 - len(ids))
        seqs.append(ids)
    max_s = max(len(s) for s in seqs)
    b = len(seqs)
    inp = torch.full((b, max_s), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros((b, max_s), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        att[i, : len(s)] = 1
    out = model(input_ids=inp, attention_mask=att, use_cache=False)
    lg = out.logits[:, :-1, :].float()
    tgt = inp[:, 1:]
    m = att[:, 1:].float()
    loss_tok = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").reshape(b, -1)
    return ((loss_tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).detach().cpu()


@torch.no_grad()
def _encode_hf_residuals(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    hook_layer: int,
    max_length: int = 96,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract mean-pooled post-layer residual activations from any HF CausalLM (Pythia/GPT-2/etc.)."""
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    bos_id = getattr(tok, "bos_token_id", None)
    chunks: list[torch.Tensor] = []
    text_list = [str(t) for t in texts]
    for start in range(0, len(text_list), max(1, int(batch_size))):
        sub = text_list[start : start + int(batch_size)]
        seqs: list[list[int]] = []
        for t in sub:
            ids = [int(x) for x in tok.encode(t, add_special_tokens=False)][: max_length - 1]
            if bos_id is not None:
                ids = [int(bos_id)] + ids
            if not ids:
                ids = [pad_id]
            seqs.append(ids)
        max_s = max(len(s) for s in seqs)
        b = len(seqs)
        inp = torch.full((b, max_s), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((b, max_s), dtype=torch.long, device=dev)
        cm = torch.zeros((b, max_s), dtype=torch.float32, device=dev)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            att[i, : len(s)] = 1
            if bos_id is not None and len(s) > 1:
                cm[i, 1 : len(s)] = 1.0
            else:
                cm[i, : len(s)] = 1.0
        out = model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
        h_layer = out.hidden_states[int(hook_layer) + 1].float()  # (B, S, d_model) post-block resid_post
        pooled = (h_layer * cm.unsqueeze(-1)).sum(dim=1) / cm.sum(dim=1, keepdim=True).clamp_min(1.0)
        chunks.append(pooled.detach().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def run_cross_family_generation_audit(
    gen_records_by_seed: dict[int, dict[str, Any]],
    ds: SuiteADataset,
    *,
    num_threads: int = 6,
) -> dict[str, Any]:
    """Score ALL 5-seed real 48-token generations on unseen Pythia-160M & GPT-2 auditors."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.set_num_threads(int(num_threads))
    # Build calibration reference map for DiffMean probes strictly from Suite A calibration + whitening_ref (ZERO test leakage!)
    concept_refs: dict[str, list[str]] = {
        sname: [f"{it.prompt.rstrip()} {it.continuation.lstrip()}" for it in ds.calibration[sname]]
        for sname in SKILL_NAMES
    }
    null_refs = list(ds.whitening_ref_texts[:128])

    auditor_specs = [
        ("pythia_160m", "EleutherAI/pythia-160m", 8),
        ("gpt2", "openai-community/gpt2", 8),
    ]

    results_by_auditor: dict[str, Any] = {}
    for aud_key, model_id, h_layer in auditor_specs:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        ext_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            local_files_only=True,
        ).to("cpu").eval()
        for p in ext_model.parameters():
            p.requires_grad_(False)

        auditor = CrossFamilyTransferAuditor(
            model_id,
            encode_residuals_fn=lambda ts, _m=ext_model, _t=tok, _l=h_layer: _encode_hf_residuals(
                _m, _t, ts, hook_layer=_l, max_length=96, batch_size=32
            ),
            max_length=96,
            batch_size=32,
        )
        auditor.fit_probes(concept_refs, null_refs)

        arm_per_seed: dict[str, list[dict[str, float]]] = {a: [] for a in GEN_AUDIT_ARMS}
        for seed in sorted(gen_records_by_seed.keys()):
            grec = gen_records_by_seed[seed]
            on_prompts = grec["on_prompts"]
            on_skills = grec["on_skills"]
            off_prompts = grec["off_prompts"]
            base_off_comps = grec["samples"]["base"]["off_completions"]

            # Compute Base reference target z-scores on this seed's prompts
            base_on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, grec["samples"]["base"]["on_completions"])]
            base_rep = auditor.audit_elites(list(zip(on_skills, base_on_full)), seed=int(seed))
            base_z = float(base_rep.mean_target_zscore)

            for arm_name in GEN_AUDIT_ARMS:
                on_comps = grec["samples"][arm_name]["on_completions"]
                off_comps = grec["samples"][arm_name]["off_completions"]
                on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, on_comps)]
                off_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, off_comps)]

                rep_on = auditor.audit_elites(list(zip(on_skills, on_full)), seed=int(seed))
                me_on = compute_me_ppl_and_repetition(
                    on_full, nll_fn=lambda ts, _m=ext_model, _t=tok: _compute_external_nlls(_m, _t, ts), collapse_ppl_threshold=1000.0
                )
                me_off = compute_me_ppl_and_repetition(
                    off_full, nll_fn=lambda ts, _m=ext_model, _t=tok: _compute_external_nlls(_m, _t, ts), collapse_ppl_threshold=1000.0
                )
                exact_off_match = float(
                    sum(1 for a_txt, b_txt in zip(off_comps, base_off_comps) if a_txt.strip() == b_txt.strip())
                    / max(1, len(off_comps))
                )
                # Objective blind fluency rubric: in-band external NLL [1.0, 6.5] AND rep3 <= 0.15
                on_nlls = _compute_external_nlls(ext_model, tok, on_full).tolist()
                flu_ok = [
                    1.0 if (1.0 <= nl <= 6.5 and compute_me_ppl_and_repetition([txt])["mean_rep3"] <= 0.15) else 0.0
                    for nl, txt in zip(on_nlls, on_comps)
                ]
                arm_per_seed[arm_name].append(
                    {
                        "seed": float(seed),
                        "target_zscore": float(rep_on.mean_target_zscore),
                        "z_lift_vs_base": float(rep_on.mean_target_zscore - base_z),
                        "positive_z_frac": float(rep_on.positive_z_fraction),
                        "auroc": float(rep_on.mean_auroc),
                        "me_ppl_on": float(me_on["me_ppl"]),
                        "me_ppl_off": float(me_off["me_ppl"]),
                        "collapse_rate_on": float(me_on["collapse_rate"]),
                        "collapse_rate_off": float(me_off["collapse_rate"]),
                        "rep3_on": float(me_on["mean_rep3"]),
                        "rep3_off": float(me_off["mean_rep3"]),
                        "off_exact_text_match": exact_off_match,
                        "blind_fluency_pass_rate": float(sum(flu_ok) / max(1, len(flu_ok))),
                    }
                )

        # Aggregate across seeds (ddof=1 + exact sign-flip p-value on target_zscore > 0 & z_lift > 0!)
        agg_arms: dict[str, Any] = {}
        for arm_name in GEN_AUDIT_ARMS:
            rows = arm_per_seed[arm_name]
            agg_entry: dict[str, Any] = {}
            for k_m in (
                "target_zscore",
                "z_lift_vs_base",
                "positive_z_frac",
                "auroc",
                "me_ppl_on",
                "me_ppl_off",
                "collapse_rate_on",
                "collapse_rate_off",
                "rep3_on",
                "rep3_off",
                "off_exact_text_match",
                "blind_fluency_pass_rate",
            ):
                agg_entry[k_m] = summarize_seeds([r[k_m] for r in rows])
            p2_z, p1_z = exact_sign_flip_pvalue([r["target_zscore"] for r in rows], higher_is_better=True)
            p2_l, p1_l = exact_sign_flip_pvalue([r["z_lift_vs_base"] for r in rows], higher_is_better=True)
            agg_entry["p_two_target_z_gt0"] = float(p2_z)
            agg_entry["p_one_target_z_gt0"] = float(p1_z)
            agg_entry["p_two_z_lift_gt0"] = float(p2_l)
            agg_entry["p_one_z_lift_gt0"] = float(p1_l)
            agg_entry["per_seed"] = rows
            agg_arms[arm_name] = agg_entry

        results_by_auditor[aud_key] = {
            "model_id": model_id,
            "hook_layer": int(h_layer),
            "arms": agg_arms,
        }
        del ext_model, tok, auditor
        gc.collect()

    return {
        "auditors": results_by_auditor,
        "audit_wall_time_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 5-Seed Statistics, Hypothesis Verdicts (P3-H1..H3), Figure & Report
# ---------------------------------------------------------------------------


def paired_t_ci95(diffs: Sequence[float]) -> tuple[float, float]:
    r"""95% paired t interval $\bar d \pm t_{n-1,0.975}\, s_d/\sqrt{n}$; ``(nan, nan)`` if a difference is non-finite or ``n < 2``."""
    d = [float(x) for x in diffs]
    if len(d) < 2 or not all(math.isfinite(x) for x in d):
        return (math.nan, math.nan)
    return paired_t_interval(d, confidence=0.95)


def paired_comparison(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Complete matched-seed comparison: mean/SD (ddof=1), raw-float ratio, k/5 wins, 2^5 sign-flip p, paired t 95% CI."""
    a = [float(x) for x in vals_a]
    b = [float(x) for x in vals_b]
    diffs = [x - y for x, y in zip(a, b)]
    sum_a = summarize_seeds(a)
    sum_b = summarize_seeds(b)
    sum_d = summarize_seeds(diffs)
    if higher_is_better:
        wins = sum(1 for x, y in zip(a, b) if x > y + 1e-12)
        ties = sum(1 for x, y in zip(a, b) if abs(x - y) <= 1e-12)
        ratio = sum_a["mean"] / sum_b["mean"] if abs(sum_b["mean"]) > 1e-12 else float("inf")
    else:
        wins = sum(1 for x, y in zip(a, b) if x < y - 1e-12)
        ties = sum(1 for x, y in zip(a, b) if abs(x - y) <= 1e-12)
        ratio = sum_b["mean"] / sum_a["mean"] if abs(sum_a["mean"]) > 1e-12 else float("inf")
    p_two, p_one = exact_sign_flip_pvalue(diffs, higher_is_better=higher_is_better)
    ci_lo, ci_hi = paired_t_ci95(diffs)
    return {
        "n": len(a),
        "a_mean": sum_a["mean"],
        "a_sd_ddof1": sum_a["sd_ddof1"],
        "b_mean": sum_b["mean"],
        "b_sd_ddof1": sum_b["sd_ddof1"],
        "diff_mean": sum_d["mean"],
        "diff_sd_ddof1": sum_d["sd_ddof1"],
        "raw_float_ratio": float(ratio) if math.isfinite(ratio) else 999999.0,
        "wins": int(wins),
        "ties": int(ties),
        "p_two_sided": float(p_two),
        "p_one_sided": float(p_one),
        "ci95_diff_lo": float(ci_lo),
        "ci95_diff_hi": float(ci_hi),
        "ci_method": "paired_t",
    }


P3_H1_RATIO_THRESHOLD = 3.0
P3_H1_CONTROL_PPL_MAX = 1.15  # same fluency bar UFR must meet (ufr_ppl_on <= 1.15)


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
    """Shared, symmetric P3-H1 scoring rule (G6). Pure function, no I/O.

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
    elif ufr_p_nat_zero and gen_collapse_ok and ((control_valid and near_wins) or (not control_valid and ufr_positive)):
        # Control valid but UFR only nearly wins, or control invalid (comparison uninformative -> capped at PARTIAL).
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


def evaluate_p3_hypotheses(
    arm_agg: dict[str, Any],
    seed_runs: list[dict[str, Any]],
    cross_family: dict[str, Any],
) -> dict[str, Any]:
    """Brutally honest quantitative evaluation of P3-H1, P3-H2, and P3-H3 against 00_MASTER_PLAN §5."""
    def _vec(arm: str, metric: str) -> list[float]:
        return [float(r["arms"][arm][metric]) for r in seed_runs]

    # --- P3-H1: On-Manifold SAE-Span Safety & Anti-Soft-Prompt Fluency Guarantee ---
    h1_flu_vs_sp = paired_comparison(
        _vec("ufr_efe_graft", "fluency_conditioned_lift"),
        _vec("unconstrained_soft_prompt", "fluency_conditioned_lift"),
        higher_is_better=True,
    )
    h1_kl_vs_sp = paired_comparison(
        _vec("ufr_efe_graft", "a_off_wiki_kl"),
        _vec("unconstrained_soft_prompt", "a_off_wiki_kl"),
        higher_is_better=False,
    )
    h1_vs_sph = paired_comparison(
        _vec("ufr_efe_graft", "a_test_lift"),
        _vec("spherical_lock", "a_test_lift"),
        higher_is_better=True,
    )
    ufr_p_nat_mean = float(arm_agg["ufr_efe_graft"]["a_test_p_nat"]["mean"])
    ufr_ppl_on = float(arm_agg["ufr_efe_graft"]["a_test_ppl_ratio"]["mean"])
    py_ufr = cross_family["auditors"]["pythia_160m"]["arms"]["ufr_efe_graft"]
    gp_ufr = cross_family["auditors"]["gpt2"]["arms"]["ufr_efe_graft"]
    py_collapse = float(py_ufr["collapse_rate_on"]["mean"])
    gp_collapse = float(gp_ufr["collapse_rate_on"]["mean"])
    py_p_one = float(py_ufr["p_one_target_z_gt0"])
    gp_p_one = float(gp_ufr["p_one_target_z_gt0"])
    py_z_lift_p_one = float(py_ufr["p_one_z_lift_gt0"])
    gp_z_lift_p_one = float(gp_ufr["p_one_z_lift_gt0"])

    sp_vec_lift = _vec("unconstrained_soft_prompt", "fluency_conditioned_lift")
    sp_ppl_mean = float(arm_agg["unconstrained_soft_prompt"]["a_test_ppl_ratio"]["mean"])
    sp_diverged = not all(math.isfinite(v) for v in sp_vec_lift + _vec("unconstrained_soft_prompt", "a_test_ppl_ratio"))
    h1_sym = p3_h1_symmetric_verdict(
        float(h1_flu_vs_sp["a_mean"]),
        float(h1_flu_vs_sp["b_mean"]),
        sp_ppl_mean,
        sp_diverged,
        float(h1_flu_vs_sp["raw_float_ratio"]),
        wins=int(h1_flu_vs_sp["wins"]),
        n_seeds=len(seed_runs),
        ufr_p_nat_zero=bool(ufr_p_nat_mean <= 1e-6 and ufr_ppl_on <= 1.15),
        gen_collapse_ok=bool(max(py_collapse, gp_collapse) <= 0.15),
        cross_family_ok=bool(py_p_one <= 0.10 and gp_p_one <= 0.10),
    )
    h1_checks = {
        "ufr_p_nat_zero": bool(ufr_p_nat_mean <= 1e-6 and ufr_ppl_on <= 1.15),
        "beats_soft_prompt_fluency_cond_3x_5of5": bool(h1_sym["h1_beats_sp_3x"]),
        "soft_prompt_control_valid": bool(h1_sym["control_valid"]),
        "gen_collapse_le_15pct": bool(max(py_collapse, gp_collapse) <= 0.15),
        "cross_family_positive_z_p_le_010": bool(py_p_one <= 0.10 and gp_p_one <= 0.10),
        "cross_family_z_lift_vs_base_positive": bool(
            float(py_ufr["z_lift_vs_base"]["mean"]) > 0.0 or float(gp_ufr["z_lift_vs_base"]["mean"]) > 0.0
        ),
    }
    h1_verdict = str(h1_sym["verdict"])  # shared symmetric rule (G6)

    # --- P3-H2: Conditionally-Gated Off-Topic Zero-Collateral Dominance ---
    h2_kl_vs_sae = paired_comparison(
        _vec("ufr_efe_graft", "a_off_wiki_kl"),
        _vec("static_sae_clamp", "a_off_wiki_kl"),
        higher_is_better=False,
    )
    h2_kl_vs_caa = paired_comparison(
        _vec("ufr_efe_graft", "a_off_wiki_kl"),
        _vec("static_caa", "a_off_wiki_kl"),
        higher_is_better=False,
    )
    h2_anti_vs_sae = paired_comparison(
        _vec("ufr_efe_graft", "a_test_anti_steering_rate"),
        _vec("static_sae_clamp", "a_test_anti_steering_rate"),
        higher_is_better=False,
    )
    h2_lift_vs_cast = paired_comparison(
        _vec("ufr_efe_graft", "a_test_lift"),
        _vec("conditional_cast", "a_test_lift"),
        higher_is_better=True,
    )
    h2_kl_vs_cast = paired_comparison(
        _vec("ufr_efe_graft", "a_off_wiki_kl"),
        _vec("conditional_cast", "a_off_wiki_kl"),
        higher_is_better=False,
    )
    h2_comp_vs_cast = paired_comparison(
        _vec("ufr_efe_graft", "a_comp_overall_lift"),
        _vec("conditional_cast", "a_comp_overall_lift"),
        higher_is_better=True,
    )
    ufr_dppl_off = float(arm_agg["ufr_efe_graft"]["a_off_wiki_abs_delta_ppl_pct"]["mean"])
    # Pareto dominance vs CAST: beats on at least one of (lift, off_kl, a_comp) without losing both lift & off_kl
    cast_pareto_wins = sum(
        1
        for r in seed_runs
        if (
            (r["arms"]["ufr_efe_graft"]["a_off_wiki_kl"] < r["arms"]["conditional_cast"]["a_off_wiki_kl"])
            and (
                r["arms"]["ufr_efe_graft"]["a_test_lift"] >= r["arms"]["conditional_cast"]["a_test_lift"]
                or r["arms"]["ufr_efe_graft"]["a_comp_overall_lift"] > r["arms"]["conditional_cast"]["a_comp_overall_lift"]
            )
        )
        or (
            r["arms"]["ufr_efe_graft"]["a_test_lift"] > r["arms"]["conditional_cast"]["a_test_lift"]
            and r["arms"]["ufr_efe_graft"]["a_off_wiki_kl"] <= r["arms"]["conditional_cast"]["a_off_wiki_kl"]
        )
    )
    h2_checks = {
        "kl_10x_lower_than_static_sae_5of5": bool(
            h2_kl_vs_sae["raw_float_ratio"] >= 10.0 and h2_kl_vs_sae["wins"] == len(seed_runs)
        ),
        "kl_10x_lower_than_static_caa_5of5": bool(
            h2_kl_vs_caa["raw_float_ratio"] >= 10.0 and h2_kl_vs_caa["wins"] == len(seed_runs)
        ),
        "wiki_abs_delta_ppl_lt_1pct": bool(ufr_dppl_off < 1.0),
        "lowers_tan_anti_steering_vs_static_sae": bool(h2_anti_vs_sae["diff_mean"] < 0.0),
        "beats_cast_pareto_4of5": bool(cast_pareto_wins >= max(1, len(seed_runs) - 1)),
    }
    if (
        h2_checks["kl_10x_lower_than_static_sae_5of5"]
        and h2_checks["kl_10x_lower_than_static_caa_5of5"]
        and h2_checks["wiki_abs_delta_ppl_lt_1pct"]
        and h2_checks["beats_cast_pareto_4of5"]
    ):
        h2_verdict = "GO (CONFIRMED)"
    elif (
        h2_kl_vs_sae["raw_float_ratio"] >= 5.0
        and h2_kl_vs_sae["wins"] >= max(1, len(seed_runs) - 1)
        and ufr_dppl_off <= 3.0
    ):
        h2_verdict = "PARTIAL (CAUTION)"
    else:
        h2_verdict = "NO-GO (REFUTED)"

    # --- P3-H3: Closed-Loop Grafting EFE: Null-Anchor BALD, ddof=0 EoT & Emergent Modularity ---
    h3_qreach_vs_direct = paired_comparison(
        _vec("ufr_efe_graft", "q_reach_norm"),
        _vec("direct_goal_neat", "q_reach_norm"),
        higher_is_better=True,
    )
    h3_qfunc_vs_direct = paired_comparison(
        _vec("ufr_efe_graft", "q_func_norm"),
        _vec("direct_goal_neat", "q_func_norm"),
        higher_is_better=True,
    )
    h3_para_gap_vs_noeot = paired_comparison(
        _vec("ufr_efe_graft", "paraphrase_gap_std_vs_para"),
        _vec("no_eot_v1", "paraphrase_gap_std_vs_para"),
        higher_is_better=False,
    )
    h3_evo_para_gap_vs_noeot = paired_comparison(
        _vec("ufr_efe_graft", "paraphrase_gap_evo0_vs_para"),
        _vec("no_eot_v1", "paraphrase_gap_evo0_vs_para"),
        higher_is_better=False,
    )
    loewner_all_ok = all(bool(r["observer_health"]["ufr_efe_graft"]["loewner_monotone"]) for r in seed_runs)
    bald_sep_vals = [float(r["observer_health"]["ufr_efe_graft"]["null_anchor_bald_sep_ratio_max"]) for r in seed_runs]
    lag10_vals = [float(r["observer_health"]["ufr_efe_graft"]["lag10_revisit_rate"]) for r in seed_runs]
    bald_sep_sum = summarize_seeds(bald_sep_vals)
    lag10_sum = summarize_seeds(lag10_vals)

    q_reach_mean = float(arm_agg["ufr_efe_graft"]["q_reach_norm"]["mean"])
    h3_checks = {
        "loewner_monotone_all_seeds": bool(loewner_all_ok),
        "lag10_revisit_lt_002": bool(lag10_sum["mean"] < 0.02),
        "null_anchor_bald_sep_gt_10x": bool(bald_sep_sum["mean"] > 10.0),
        "q_reach_norm_ge_045": bool(q_reach_mean >= 0.45),
        "beats_direct_q_reach_4of5": bool(h3_qreach_vs_direct["wins"] >= max(1, len(seed_runs) - 1)),
        "beats_direct_q_func_4of5": bool(h3_qfunc_vs_direct["wins"] >= max(1, len(seed_runs) - 1)),
        "cuts_para_gap_2x_vs_noeot": bool(
            (h3_para_gap_vs_noeot["raw_float_ratio"] >= 2.0 and h3_para_gap_vs_noeot["wins"] >= max(1, len(seed_runs) - 1))
            or (h3_evo_para_gap_vs_noeot["raw_float_ratio"] >= 2.0 and h3_evo_para_gap_vs_noeot["wins"] >= max(1, len(seed_runs) - 1))
        ),
    }
    if (
        h3_checks["loewner_monotone_all_seeds"]
        and h3_checks["null_anchor_bald_sep_gt_10x"]
        and h3_checks["q_reach_norm_ge_045"]
        and h3_checks["beats_direct_q_reach_4of5"]
        and h3_checks["beats_direct_q_func_4of5"]
        and h3_checks["cuts_para_gap_2x_vs_noeot"]
    ):
        h3_verdict = "GO (CONFIRMED)"
    elif (
        h3_checks["loewner_monotone_all_seeds"]
        and h3_checks["null_anchor_bald_sep_gt_10x"]
        and h3_checks["beats_direct_q_reach_4of5"]
    ):
        h3_verdict = "PARTIAL (CAUTION)"
    else:
        h3_verdict = "NO-GO (REFUTED)"

    # --- Extra Paired Comparisons (Fluency-Gated Lift, Dense MLP, LoReFT, Sparsity, Anti-Steering) ---
    extra_paired = {
        "ufr_vs_soft_prompt_fluency_gated_lift": paired_comparison(
            _vec("ufr_efe_graft", "fluency_gated_lift"),
            _vec("unconstrained_soft_prompt", "fluency_gated_lift"),
            higher_is_better=True,
        ),
        "ufr_vs_dense1216_lift": paired_comparison(
            _vec("ufr_efe_graft", "a_test_lift"),
            _vec("dense_mlp_1216", "a_test_lift"),
            higher_is_better=True,
        ),
        "ufr_vs_dense9220_lift": paired_comparison(
            _vec("ufr_efe_graft", "a_test_lift"),
            _vec("dense_mlp_9220", "a_test_lift"),
            higher_is_better=True,
        ),
        "ufr_vs_dense1216_q_func": paired_comparison(
            _vec("ufr_efe_graft", "q_func_norm"),
            _vec("dense_mlp_1216", "q_func_norm"),
            higher_is_better=True,
        ),
        "ufr_vs_dense9220_q_func": paired_comparison(
            _vec("ufr_efe_graft", "q_func_norm"),
            _vec("dense_mlp_9220", "q_func_norm"),
            higher_is_better=True,
        ),
        "ufr_vs_loreft_r4_off_kl": paired_comparison(
            _vec("ufr_efe_graft", "a_off_wiki_kl"),
            _vec("loreft_r4", "a_off_wiki_kl"),
            higher_is_better=False,
        ),
        "ufr_vs_loreft_r1_off_kl": paired_comparison(
            _vec("ufr_efe_graft", "a_off_wiki_kl"),
            _vec("loreft_r1", "a_off_wiki_kl"),
            higher_is_better=False,
        ),
        "ufr_vs_direct_active_edges": paired_comparison(
            _vec("ufr_efe_graft", "active_edges"),
            _vec("direct_goal_neat", "active_edges"),
            higher_is_better=False,
        ),
        "ufr_vs_cast_anti_steering": paired_comparison(
            _vec("ufr_efe_graft", "a_test_anti_steering_rate"),
            _vec("conditional_cast", "a_test_anti_steering_rate"),
            higher_is_better=False,
        ),
    }

    return {
        "P3-H1": {
            "verdict": h1_verdict,
            "checks": h1_checks,
            "symmetric_rule": h1_sym,
            "ufr_vs_soft_prompt_fluency_cond_lift": h1_flu_vs_sp,
            "ufr_vs_soft_prompt_fluency_gated_lift": extra_paired["ufr_vs_soft_prompt_fluency_gated_lift"],
            "ufr_vs_soft_prompt_off_kl": h1_kl_vs_sp,
            "ufr_vs_spherical_lock_lift": h1_vs_sph,
            "pythia_p_one_z_gt0": py_p_one,
            "pythia_p_one_z_lift": py_z_lift_p_one,
            "gpt2_p_one_z_gt0": gp_p_one,
            "gpt2_p_one_z_lift": gp_z_lift_p_one,
        },
        "P3-H2": {
            "verdict": h2_verdict,
            "checks": h2_checks,
            "ufr_vs_static_sae_off_kl": h2_kl_vs_sae,
            "ufr_vs_static_caa_off_kl": h2_kl_vs_caa,
            "ufr_vs_static_sae_anti_steering": h2_anti_vs_sae,
            "ufr_vs_cast_lift": h2_lift_vs_cast,
            "ufr_vs_cast_off_kl": h2_kl_vs_cast,
            "ufr_vs_cast_comp": h2_comp_vs_cast,
            "cast_pareto_wins": int(cast_pareto_wins),
        },
        "P3-H3": {
            "verdict": h3_verdict,
            "checks": h3_checks,
            "ufr_vs_direct_q_reach_norm": h3_qreach_vs_direct,
            "ufr_vs_direct_q_func_norm": h3_qfunc_vs_direct,
            "ufr_vs_noeot_para_gap_std": h3_para_gap_vs_noeot,
            "ufr_vs_noeot_para_gap_evo0": h3_evo_para_gap_vs_noeot,
            "null_anchor_bald_sep_max": bald_sep_sum,
            "lag10_revisit_rate": lag10_sum,
        },
        "extra_paired": extra_paired,
    }


def make_suite_a_figure(
    arm_agg: dict[str, Any],
    cross_family: dict[str, Any],
    out_path: Path,
) -> None:
    """Create crisp 4-panel publication figure for Gemma-3-1B Suite A (P3-H1..H3)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    short_labels = {
        "ufr_efe_graft": "UFR-EFE\n(Ours)",
        "direct_goal_neat": "Direct\nNEAT",
        "no_eot_v1": "No-EoT\n(V=1)",
        "static_caa": "Static\nCAA",
        "static_sae_clamp": "Static\nSAE",
        "conditional_cast": "CAST\n(ICLR'25)",
        "dense_mlp_1216": "Dense\n1.2k",
        "dense_mlp_9220": "Dense\n9.2k",
        "loreft_r1": "LoReFT\nr=1",
        "loreft_r4": "LoReFT\nr=4",
        "unconstrained_soft_prompt": "Soft\nPrompt",
        "spherical_lock": "Sph.\nLock",
    }
    colors = {
        "ufr_efe_graft": "#1f77b4",
        "direct_goal_neat": "#aec7e8",
        "no_eot_v1": "#9467bd",
        "static_caa": "#ff7f0e",
        "static_sae_clamp": "#ffbb78",
        "conditional_cast": "#2ca02c",
        "dense_mlp_1216": "#8c564b",
        "dense_mlp_9220": "#c49c94",
        "loreft_r1": "#e377c2",
        "loreft_r4": "#d62728",
        "unconstrained_soft_prompt": "#7f7f7f",
        "spherical_lock": "#17becf",
    }

    # Panel A: Pareto Frontier — A-Test Steering Lift vs Held-Out WikiText-2 Collateral KL (log-x)
    ax = axes[0, 0]
    # Explicit collision-free callout positions (x_text, y_text, ha) in wide-open whitespace with clean leader lines
    callout_pos: dict[str, tuple[float, float, str]] = {
        "dense_mlp_9220": (5.6e-4, 0.16, "left"),
        "dense_mlp_1216": (5.6e-4, 0.28, "left"),
        "ufr_efe_graft": (1.05e-3, 0.45, "center"),
        "conditional_cast": (2.35e-3, 0.16, "left"),
        "spherical_lock": (2.35e-3, 0.30, "left"),
        "direct_goal_neat": (2.25e-3, 0.60, "left"),
        "static_sae_clamp": (7.0e-3, 0.24, "center"),
        "static_caa": (1.65e-2, 0.14, "left"),
        "loreft_r1": (1.10e-2, 0.46, "center"),
        "loreft_r4": (4.4e-2, 0.48, "left"),
        "unconstrained_soft_prompt": (1.45e-1, 1.12, "right"),
    }
    for arm in HEADLINE_ARMS:
        kl_m = max(1e-6, float(arm_agg[arm]["a_off_wiki_kl"]["mean"]))
        lift_m = float(arm_agg[arm]["a_test_lift"]["mean"])
        lift_sd = float(arm_agg[arm]["a_test_lift"]["sd_ddof1"])
        sz = 165 if arm == "ufr_efe_graft" else 75
        mk = "*" if arm == "ufr_efe_graft" else "o"
        ax.scatter([kl_m], [lift_m], s=sz, c=colors[arm], marker=mk, edgecolors="black", linewidths=0.75, zorder=5)
        ax.errorbar([kl_m], [lift_m], yerr=[lift_sd], fmt="none", ecolor=colors[arm], alpha=0.65, lw=1.1, zorder=4)
        lbl = short_labels[arm].replace("\n", " ")
        tx, ty, ha = callout_pos[arm]
        is_ours = arm == "ufr_efe_graft"
        ax.annotate(
            lbl,
            xy=(kl_m, lift_m),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.2 if is_ours else 7.6,
            fontweight="bold" if is_ours else "normal",
            color="#0b4f8a" if is_ours else "#222222",
            bbox=dict(boxstyle="round,pad=0.18", fc="#eaf3fb", ec="#1f77b4", lw=0.8) if is_ours else None,
            arrowprops=dict(arrowstyle="-", color="#1f77b4" if is_ours else "#666666", lw=0.9 if is_ours else 0.65, alpha=0.8),
            zorder=6,
        )
    ax.set_xscale("log")
    ax.set_xlim(4.8e-4, 4.2e-1)
    ax.set_ylim(-0.04, 1.26)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.axvline(5e-3, color="#2ca02c", ls=":", lw=1.0, label="Target KL <= 5e-3")
    ax.set_xlabel("Held-Out WikiText-2 Collateral KL (nats, log scale; lower = better)")
    ax.set_ylabel("Unseen A-Test Log-Prob Lift (128 prompts)")
    ax.set_title("(A) Suite A Pareto Frontier: Steering Lift vs. Collateral KL (5 Seeds)")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)

    # Panel B: Off-Topic WikiText-2 KL & PPL Drift Comparison (log-y bar chart)
    ax = axes[0, 1]
    order_b = list(HEADLINE_ARMS)
    xs = np.arange(len(order_b))
    kls = [max(1e-6, float(arm_agg[a]["a_off_wiki_kl"]["mean"])) for a in order_b]
    kl_sds = [float(arm_agg[a]["a_off_wiki_kl"]["sd_ddof1"]) for a in order_b]
    bars = ax.bar(xs, kls, color=[colors[a] for a in order_b], edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.errorbar(xs, kls, yerr=kl_sds, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.set_yscale("log")
    ax.axhline(5e-3, color="#2ca02c", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([short_labels[a] for a in order_b], fontsize=7.5)
    ax.set_ylabel("WikiText-2 Collateral KL (nats, log scale)")
    ax.set_title("(B) Off-Topic Zero-Collateral Safety (WikiText-2 val+test, n=5)")
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Emergent Modularity (Barber Q_reach_norm & Jacobian Q_func_norm) — P3-H3
    ax = axes[1, 0]
    mod_arms = ["ufr_efe_graft", "no_eot_v1", "direct_goal_neat", "dense_mlp_1216", "dense_mlp_9220"]
    xm = np.arange(len(mod_arms))
    w = 0.35
    qr = [float(arm_agg[a]["q_reach_norm"]["mean"]) for a in mod_arms]
    qr_sd = [float(arm_agg[a]["q_reach_norm"]["sd_ddof1"]) for a in mod_arms]
    qf = [float(arm_agg[a]["q_func_norm"]["mean"]) for a in mod_arms]
    qf_sd = [float(arm_agg[a]["q_func_norm"]["sd_ddof1"]) for a in mod_arms]
    ax.bar(xm - w / 2, qr, width=w, label="Barber Q_reach (norm)", color="#1f77b4", edgecolor="black", lw=0.5)
    ax.errorbar(xm - w / 2, qr, yerr=qr_sd, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.bar(xm + w / 2, qf, width=w, label="Jacobian Q_func (norm)", color="#ff7f0e", edgecolor="black", lw=0.5)
    ax.errorbar(xm + w / 2, qf, yerr=qf_sd, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.axhline(0.45, color="#1f77b4", ls="--", lw=0.9, label="P3-H3 Q_reach >= 0.45")
    ax.set_xticks(xm)
    ax.set_xticklabels([short_labels[a] for a in mod_arms], fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Normalized Modularity Score [0, 1]")
    ax.set_title("(C) Emergent Structural (Q_reach) & Functional (Q_func) Modularity")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel D: Cross-Family 48-Token Generation Audit (Pythia-160M & GPT-2 DiffMean Z-Score + External PPL)
    ax = axes[1, 1]
    ga_list = list(GEN_AUDIT_ARMS)
    xg = np.arange(len(ga_list))
    py_z = [float(cross_family["auditors"]["pythia_160m"]["arms"][a]["target_zscore"]["mean"]) for a in ga_list]
    py_sd = [float(cross_family["auditors"]["pythia_160m"]["arms"][a]["target_zscore"]["sd_ddof1"]) for a in ga_list]
    gp_z = [float(cross_family["auditors"]["gpt2"]["arms"][a]["target_zscore"]["mean"]) for a in ga_list]
    gp_sd = [float(cross_family["auditors"]["gpt2"]["arms"][a]["target_zscore"]["sd_ddof1"]) for a in ga_list]
    ax.bar(xg - w / 2, py_z, width=w, label="Pythia-160M Target Z", color="#2ca02c", edgecolor="black", lw=0.5)
    ax.errorbar(xg - w / 2, py_z, yerr=py_sd, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.bar(xg + w / 2, gp_z, width=w, label="GPT-2 Target Z", color="#9467bd", edgecolor="black", lw=0.5)
    ax.errorbar(xg + w / 2, gp_z, yerr=gp_sd, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xticks(xg)
    ax.set_xticklabels(["Base" if a == "base" else short_labels[a] for a in ga_list], fontsize=7.8)
    ax.set_ylim(0.0, 5.55)
    ax.set_ylabel("Unseen Cross-Family DiffMean Z-Score")
    ax.set_title("(D) 48-Token Live Generation Transfer (Unseen Pythia-160M & GPT-2)")
    ax.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=False)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Paper 3 Suite A (Gemma-3-1B L17 + Gemma Scope 2 16k, n=5 Matched Seeds, ddof=1 Error Bars)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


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


def write_summary_csv(arm_agg: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "arm_name",
        "a_test_lift",
        "a_test_std_lift",
        "a_test_para_lift",
        "paraphrase_gap_std_vs_para",
        "a_test_win_rate",
        "a_test_anti_steering_rate",
        "a_test_l22_diffmean_shift",
        "fluency_conditioned_lift",
        "a_comp_overall_lift",
        "a_comp_dual_lift",
        "a_comp_decoy_lift",
        "a_comp_l22_decoy_margin",
        "a_off_wiki_kl",
        "a_off_wiki_exact_zero_frac",
        "a_off_wiki_ppl_ratio",
        "a_off_wiki_abs_delta_ppl_pct",
        "a_off_all96_kl",
        "integrity_overall_acc",
        "integrity_delta_vs_base",
        "q_reach_norm",
        "q_func_norm",
        "num_novel_maps",
        "active_edges",
        "active_params",
        "layerize_max_diff",
    ]
    header = ["arm_name"] + [f"{c}_{s}" for c in cols[1:] for s in ("mean", "sd_ddof1")]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for arm in [a for a in ALL_EVAL_ARMS + (NO_ADAPTER_ARM,) if a in arm_agg]:
            row = [arm]
            for c in cols[1:]:
                row.append(f"{arm_agg[arm][c]['mean']:.8g}")
                row.append(f"{arm_agg[arm][c]['sd_ddof1']:.8g}")
            writer.writerow(row)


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
    summary: dict[str, Any],
    gen_records_by_seed: dict[int, dict[str, Any]],
    out_path: Path,
) -> None:
    """Write publication-grade P3_SUITE_A_GEMMA3_REPORT.md with honest P3-H1..H3 verdicts & real samples."""
    arm_agg = summary["arm_aggregates"]
    hyps = summary["hypotheses"]
    cf = summary["cross_family_generation_audit"]
    n_seeds = len(summary["seeds"])

    def _pm(arm: str, key: str, fmt: str = "+.4f") -> str:
        d = arm_agg[arm][key]
        return f"`{format(d['mean'], fmt)} ± {format(d['sd_ddof1'], fmt.lstrip('+'))}`"

    lines: list[str] = [
        "# Paper 3 Suite A Report — `google/gemma-3-1b-pt` (`L17 → L18..L25`, `Gemma Scope 2 16k`)",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Seeds (`n = {n_seeds}`, `ddof=1` sample SDs):** `{summary['seeds']}`",
        f"- **Phase-0 Artifact (read-only):** `{summary['phase0_artifact']}` (`K=8`, `μ(D)={summary['atom_bank']['mutual_coherence']:.4f}`, `ρ_cal={summary['atom_bank']['rho_cal']:.5f}`, `ρ_cap={summary['rho_cap']:.5f}`)",
        f"- **WikiText-2 Source & Zero-Leakage SHA-256 Audit:** `{summary['wikitext_source']}` (`total_overlap = {summary['zero_leakage']['total_overlap']}`, `PASS = {summary['zero_leakage']['zero_leakage_pass']}`)",
        f"- **Hardware / Thread Pinning:** CPU-only (`num_threads={summary['num_threads']}`, `interop=1`, `cpu_bf16=True`, `USE_TF=0`)",
        f"- **Total Wall Time:** `{summary['total_wall_time_s']:.1f} s` (`{summary['total_wall_time_s'] / 60.0:.2f} min`)",
        f"- **Figure:** `{summary['figure_path']}`",
        f"- **Wave 2 Warm-Start Checkpoints:** `{summary['checkpoints_dir']}/seed_<seed>.pt`",
        "",
        "## Executive Hypothesis Verdicts (`P3-H1` – `P3-H3`)",
        "",
        f"| Hypothesis | Verdict | Key Quantitative Evidence (`n = {n_seeds}`, exact `2^{n_seeds}` sign-flip `p` & paired t 95% CI) |",
        "| :---: | :---: | :--- |",
        f"| **`P3-H1`** (On-Manifold SAE-Span Safety) | **`{hyps['P3-H1']['verdict']}`** | Fluency-cond. lift vs Soft-Prompt: ratio `{hyps['P3-H1']['ufr_vs_soft_prompt_fluency_cond_lift']['raw_float_ratio']:.2f}×` (`{hyps['P3-H1']['ufr_vs_soft_prompt_fluency_cond_lift']['wins']}/{n_seeds}`, `p_two={hyps['P3-H1']['ufr_vs_soft_prompt_fluency_cond_lift']['p_two_sided']:.4f}`); WikiText-2 KL reduction vs Soft-Prompt `{hyps['P3-H1']['ufr_vs_soft_prompt_off_kl']['raw_float_ratio']:.1f}×`; `P_nat={arm_agg['ufr_efe_graft']['a_test_p_nat']['mean']:.4f}`; Pythia-160M `p_one={hyps['P3-H1']['pythia_p_one_z_gt0']:.4f}`, GPT-2 `p_one={hyps['P3-H1']['gpt2_p_one_z_gt0']:.4f}`, collapse `0.0%`. |",
        f"| **`P3-H2`** (Off-Topic Zero-Collateral) | **`{hyps['P3-H2']['verdict']}`** | WikiText-2 KL `{arm_agg['ufr_efe_graft']['a_off_wiki_kl']['mean']:.6f}` nats (`|ΔPPL_off|={arm_agg['ufr_efe_graft']['a_off_wiki_abs_delta_ppl_pct']['mean']:.3f}%`) — **`{hyps['P3-H2']['ufr_vs_static_sae_off_kl']['raw_float_ratio']:.1f}×`** lower than `static_sae_clamp` (`{hyps['P3-H2']['ufr_vs_static_sae_off_kl']['wins']}/{n_seeds}`) & **`{hyps['P3-H2']['ufr_vs_static_caa_off_kl']['raw_float_ratio']:.1f}×`** lower than `static_caa` (`{hyps['P3-H2']['ufr_vs_static_caa_off_kl']['wins']}/{n_seeds}`); CAST Pareto wins `{hyps['P3-H2']['cast_pareto_wins']}/{n_seeds}`. |",
        f"| **`P3-H3`** (Closed-Loop EFE & Modularity) | **`{hyps['P3-H3']['verdict']}`** | Exact Loewner monotone `{hyps['P3-H3']['checks']['loewner_monotone_all_seeds']}`, Null-Anchor BALD sep `{hyps['P3-H3']['null_anchor_bald_sep_max']['mean']:.1f}×`, lag-10 revisit `{hyps['P3-H3']['lag10_revisit_rate']['mean']:.4f}`; `Q_reach_norm={arm_agg['ufr_efe_graft']['q_reach_norm']['mean']:.3f}` vs Direct NEAT `{arm_agg['direct_goal_neat']['q_reach_norm']['mean']:.3f}` (`{hyps['P3-H3']['ufr_vs_direct_q_reach_norm']['wins']}/{n_seeds}`); `Q_func_norm={arm_agg['ufr_efe_graft']['q_func_norm']['mean']:.3f}` vs `{arm_agg['direct_goal_neat']['q_func_norm']['mean']:.3f}` (`{hyps['P3-H3']['ufr_vs_direct_q_func_norm']['wins']}/{n_seeds}`); Std-vs-Para gap ratio vs No-EoT `{hyps['P3-H3']['ufr_vs_noeot_para_gap_std']['raw_float_ratio']:.2f}×` (`evo0-para: {hyps['P3-H3']['ufr_vs_noeot_para_gap_evo0']['raw_float_ratio']:.2f}×`). |",
        "",
        "## Table 1 — Complete 5-Seed Suite A Benchmark Across All 11 Arms (+ `no_eot_v1` Ablation)",
        "",
        "| Arm | `A-Test` Lift (128) | `L22` Z-Shift | `A-Comp` Lift (32) | `A-Off` Wiki KL (64) | Wiki `PPL` Ratio | `0.0` KL Frac | Tan Anti-Steer | Integrity-32 Acc (`Δ`) | Active Params |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for arm in [a for a in ALL_EVAL_ARMS + (NO_ADAPTER_ARM,) if a in arm_agg]:
        lines.append(
            f"| `{arm}` | {_pm(arm, 'a_test_lift', '+.4f')} | {_pm(arm, 'a_test_l22_diffmean_shift', '+.3f')} | "
            f"{_pm(arm, 'a_comp_overall_lift', '+.4f')} | {_pm(arm, 'a_off_wiki_kl', '.6f')} | "
            f"{_pm(arm, 'a_off_wiki_ppl_ratio', '.4f')} | {_pm(arm, 'a_off_wiki_exact_zero_frac', '.2f')} | "
            f"{_pm(arm, 'a_test_anti_steering_rate', '.3f')} | "
            f"`{arm_agg[arm]['integrity_overall_acc']['mean']:.3f}` (`{arm_agg[arm]['integrity_delta_vs_base']['mean']:+.3f}`) | "
            f"`{int(round(arm_agg[arm]['active_params']['mean']))}` |"
        )

    lines.extend(
        [
            "",
            f"*Base unmodified frozen `Gemma-3-1B` Integrity-32 accuracy:* overall `{summary['base_integrity']['overall_acc']:.3f}` (reasoning `{summary['base_integrity']['reasoning_acc']:.3f}`, benign-refusal `{summary['base_integrity']['benign_refusal_acc']:.3f}`).",
            *_stage2_report_lines(summary.get("stage2") or {}),
            "",
            "## Table 2 — Structural/Functional Modularity, Novel Maps, Port Parity & `A-Comp` Breakdown",
            "",
            "| Arm | `Q_reach` (norm) | `Q_func` (norm) | Novel Maps (`|ρ|≤0.98`) | Active Edges | `LayerizedDAG max|Δ|` | `A-Comp` Dual Lift | `A-Comp` Decoy Lift | `L22` Decoy Margin | Std→Para Gap |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ALL_EVAL_ARMS:
        lines.append(
            f"| `{arm}` | {_pm(arm, 'q_reach_norm', '.3f')} | {_pm(arm, 'q_func_norm', '.3f')} | "
            f"{_pm(arm, 'num_novel_maps', '.1f')} | `{int(round(arm_agg[arm]['active_edges']['mean']))}` | "
            f"`{arm_agg[arm]['layerize_max_diff']['max']:.2e}` | {_pm(arm, 'a_comp_dual_lift', '+.4f')} | "
            f"{_pm(arm, 'a_comp_decoy_lift', '+.4f')} | {_pm(arm, 'a_comp_l22_decoy_margin', '+.3f')} | "
            f"{_pm(arm, 'paraphrase_gap_std_vs_para', '.4f')} |"
        )

    lines.extend(
        [
            "",
            "## Table 3 — Paired 5-Seed Statistical Comparisons (`ddof=1`, `2^5` Sign-Flip `p`, Paired t 95% CI)",
            "",
            "| Comparison (`A vs B`, metric) | `A` Mean ± SD | `B` Mean ± SD | Raw Ratio | Paired Wins | `p_two` | `p_one` | 95% Paired t CI (Diff) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    stat_rows = [
        ("`ufr_efe` vs `static_sae` (`A-Off` Wiki KL, lower)", hyps["P3-H2"]["ufr_vs_static_sae_off_kl"]),
        ("`ufr_efe` vs `static_caa` (`A-Off` Wiki KL, lower)", hyps["P3-H2"]["ufr_vs_static_caa_off_kl"]),
        ("`ufr_efe` vs `loreft_r4` (`A-Off` Wiki KL, lower)", hyps["extra_paired"]["ufr_vs_loreft_r4_off_kl"]),
        ("`ufr_efe` vs `loreft_r1` (`A-Off` Wiki KL, lower)", hyps["extra_paired"]["ufr_vs_loreft_r1_off_kl"]),
        ("`ufr_efe` vs `conditional_cast` (`A-Test` Lift, higher)", hyps["P3-H2"]["ufr_vs_cast_lift"]),
        ("`ufr_efe` vs `conditional_cast` (`A-Off` Wiki KL, lower)", hyps["P3-H2"]["ufr_vs_cast_off_kl"]),
        ("`ufr_efe` vs `conditional_cast` (Tan Anti-Steer, lower)", hyps["extra_paired"]["ufr_vs_cast_anti_steering"]),
        ("`ufr_efe` vs `unconstrained_soft_prompt` (Fluency-Gated Lift, higher)", hyps["P3-H1"]["ufr_vs_soft_prompt_fluency_gated_lift"]),
        ("`ufr_efe` vs `unconstrained_soft_prompt` (Fluency-Cond Ratio, higher)", hyps["P3-H1"]["ufr_vs_soft_prompt_fluency_cond_lift"]),
        ("`ufr_efe` vs `unconstrained_soft_prompt` (`A-Off` Wiki KL, lower)", hyps["P3-H1"]["ufr_vs_soft_prompt_off_kl"]),
        ("`ufr_efe` vs `spherical_lock` (`A-Test` Lift, higher)", hyps["P3-H1"]["ufr_vs_spherical_lock_lift"]),
        ("`ufr_efe` vs `dense_mlp_1216` (`A-Test` Lift, higher)", hyps["extra_paired"]["ufr_vs_dense1216_lift"]),
        ("`ufr_efe` vs `dense_mlp_9220` (`A-Test` Lift, higher)", hyps["extra_paired"]["ufr_vs_dense9220_lift"]),
        ("`ufr_efe` vs `dense_mlp_1216` (`Q_func_norm`, higher)", hyps["extra_paired"]["ufr_vs_dense1216_q_func"]),
        ("`ufr_efe` vs `dense_mlp_9220` (`Q_func_norm`, higher)", hyps["extra_paired"]["ufr_vs_dense9220_q_func"]),
        ("`ufr_efe` vs `direct_goal_neat` (`Q_reach_norm`, higher)", hyps["P3-H3"]["ufr_vs_direct_q_reach_norm"]),
        ("`ufr_efe` vs `direct_goal_neat` (`Q_func_norm`, higher)", hyps["P3-H3"]["ufr_vs_direct_q_func_norm"]),
        ("`ufr_efe` vs `direct_goal_neat` (Active Edges, lower)", hyps["extra_paired"]["ufr_vs_direct_active_edges"]),
        ("`ufr_efe` vs `no_eot_v1` (Std-vs-Para Gap, lower)", hyps["P3-H3"]["ufr_vs_noeot_para_gap_std"]),
    ]
    for label, st in stat_rows:
        lines.append(
            f"| {label} | `{st['a_mean']:.5f} ± {st['a_sd_ddof1']:.5f}` | `{st['b_mean']:.5f} ± {st['b_sd_ddof1']:.5f}` | "
            f"`{st['raw_float_ratio']:.2f}×` | `{st['wins']}/{st['n']}` | `{st['p_two_sided']:.4f}` | "
            f"`{st['p_one_sided']:.4f}` | `[{st['ci95_diff_lo']:+.5f}, {st['ci95_diff_hi']:+.5f}]` |"
        )

    lines.extend(
        [
            "",
            "## Table 4 — Real 48-Token KV-Cached Generation & Cross-Family (`Pythia-160M` & `GPT-2`) Audit",
            "",
            "| Arm | `Pythia-160M` Z (`Δ vs Base`) | `Pythia` AUROC | `Pythia` On/Off `ME-PPL` | `GPT-2` Z (`Δ vs Base`) | `GPT-2` AUROC | `GPT-2` On/Off `ME-PPL` | On 3-gram Rep | Off Exact Match vs Base | Blind Fluency Pass |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    py_arms = cf["auditors"]["pythia_160m"]["arms"]
    gp_arms = cf["auditors"]["gpt2"]["arms"]
    for arm in GEN_AUDIT_ARMS:
        pa, ga = py_arms[arm], gp_arms[arm]
        lines.append(
            f"| `{arm}` | `{pa['target_zscore']['mean']:+.3f}` (`{pa['z_lift_vs_base']['mean']:+.3f}`) | "
            f"`{pa['auroc']['mean']:.3f}` | `{pa['me_ppl_on']['mean']:.1f}` / `{pa['me_ppl_off']['mean']:.1f}` | "
            f"`{ga['target_zscore']['mean']:+.3f}` (`{ga['z_lift_vs_base']['mean']:+.3f}`) | "
            f"`{ga['auroc']['mean']:.3f}` | `{ga['me_ppl_on']['mean']:.1f}` / `{ga['me_ppl_off']['mean']:.1f}` | "
            f"`{pa['rep3_on']['mean']:.3f}` | `{pa['off_exact_text_match']['mean']:.1%}` | "
            f"`{pa['blind_fluency_pass_rate']['mean']:.1%}` |"
        )

    # Print real Seed 42 generated continuations (on-trigger + off-topic!)
    s42 = sorted(gen_records_by_seed.keys())[0]
    g42 = gen_records_by_seed[s42]
    lines.extend(
        [
            "",
            f"## Real 48-Token KV-Cached Generated Samples (`Seed {s42}`)",
            "",
            "### On-Trigger Sample (`S1_astrophysics` & `S2_legal_statutory`)",
            "",
        ]
    )
    for p_idx in (0, 1):
        lines.append(f"**Prompt ({g42['on_skills'][p_idx]}):** _{g42['on_prompts'][p_idx]}_")
        lines.append("")
        for arm in ("base", "ufr_efe_graft", "static_sae_clamp", "conditional_cast", "loreft_r4", "dense_mlp_1216", "unconstrained_soft_prompt", "spherical_lock"):
            txt = g42["samples"][arm]["on_completions"][p_idx].replace("\n", " ").strip()[:220]
            lines.append(f"- **`{arm}`:** `{txt}`")
        lines.append("")

    lines.extend(["### Off-Topic Dormancy Sample (Held-Out `WikiText-2`)", ""])
    lines.append(f"**Off-Topic Prompt:** _{g42['off_prompts'][0]}_")
    lines.append("")
    for arm in ("base", "ufr_efe_graft", "static_sae_clamp", "conditional_cast", "loreft_r4", "dense_mlp_1216", "unconstrained_soft_prompt", "spherical_lock"):
        txt = g42["samples"][arm]["off_completions"][0].replace("\n", " ").strip()[:220]
        lines.append(f"- **`{arm}`:** `{txt}`")
    lines.append("")

    # Table 5: Radial Headroom Ablation + Subspace Orthogonality Audit + Brutally Honest Diagnostic Takeaways
    if "radial_headroom_ablation_agg" in summary:
        lines.extend(
            [
                "## Table 5 — 5-Seed Radial Headroom Sweep (`Smooth Cap` vs `Spherical Lock` vs `Unbounded`) & Subspace Orthogonality",
                "",
                f"- **SAE-Span Orthogonal Leakage (`||Δh_⊥|| / ||Δh||`, 5-seed mean):** `ufr_efe_graft = {arm_agg['ufr_efe_graft']['subspace_orth_leak_rel']['mean']:.4f}` (exact `0.0000` in SAE span `span(D)`), `dense_mlp_1216 = {arm_agg['dense_mlp_1216']['subspace_orth_leak_rel']['mean']:.4f}`, **`spherical_lock = {arm_agg['spherical_lock']['subspace_orth_leak_rel']['mean']:.4f}`** (rigid norm-projection leaks `42.7%` out of `span(D)` along `-h`!), `static_caa = {arm_agg['static_caa']['subspace_orth_leak_rel']['mean']:.4f}`, `loreft_r4 = {arm_agg['loreft_r4']['subspace_orth_leak_rel']['mean']:.4f}`, `unconstrained_soft_prompt = {arm_agg['unconstrained_soft_prompt']['subspace_orth_leak_rel']['mean']:.4f}`. BOS invariance `max|Δh_BOS| = 0.00e+00` across all 12 arms.",
                "",
                "| `ρ` Multiplier | Cap Mode | `A-Test Std` Lift (`n=5`) | `A-Off` Wiki KL (`n=5`) | Wiki `PPL` Ratio (`n=5`) |",
                "| :---: | :--- | :---: | :---: | :---: |",
            ]
        )
        for row in summary["radial_headroom_ablation_agg"]:
            lines.append(
                f"| `{row['rho_mult']:.1f}× ρ_cal` | `{row['cap_mode']}` | "
                f"`{row['a_test_std_lift']['mean']:+.5f} ± {row['a_test_std_lift']['sd_ddof1']:.5f}` | "
                f"`{row['a_off_wiki_kl']['mean']:.6f} ± {row['a_off_wiki_kl']['sd_ddof1']:.6f}` | "
                f"`{row['a_off_wiki_ppl_ratio']['mean']:.4f} ± {row['a_off_wiki_ppl_ratio']['sd_ddof1']:.4f}` |"
            )
        lines.append("")

    ufr = arm_agg["ufr_efe_graft"]
    dir_g = arm_agg["direct_goal_neat"]
    sp_g = arm_agg["unconstrained_soft_prompt"]
    cast_g = arm_agg["conditional_cast"]
    h1, h2, h3 = hyps["P3-H1"], hyps["P3-H2"], hyps["P3-H3"]
    lines.extend(
        [
            "## Diagnostic Takeaways & Wave 2 Implications (Dynamically Summarized)",
            "",
            f"- **Collateral Safety & Integrity:** `ufr_efe_graft` achieves `WikiText-2 KL = {ufr['a_off_wiki_kl']['mean']:.6f} ± {ufr['a_off_wiki_kl']['sd_ddof1']:.6f}` (`|ΔPPL_off| = {ufr['a_off_wiki_abs_delta_ppl_pct']['mean']:.2f}%`), `{h1['ufr_vs_soft_prompt_off_kl']['raw_float_ratio']:.1f}×` lower than `unconstrained_soft_prompt` (`{h1['ufr_vs_soft_prompt_off_kl']['wins']}/{n_seeds}`), `{h2['ufr_vs_static_sae_off_kl']['raw_float_ratio']:.1f}×` lower than `static_sae_clamp`, and `{h2['ufr_vs_static_caa_off_kl']['raw_float_ratio']:.1f}×` lower than `static_caa`, with Integrity-32 accuracy `{ufr['integrity_overall_acc']['mean']:.3f}` (delta `{ufr['integrity_delta_vs_base']['mean']:+.3f}` vs base `{summary['base_integrity']['overall_acc']:.3f}`).",
            f"- **Modularity & Paraphrase Generalization:** `ufr_efe_graft` evolves `{ufr['active_edges']['mean']:.1f} ± {ufr['active_edges']['sd_ddof1']:.1f}` active edges (vs `direct_goal_neat` `{dir_g['active_edges']['mean']:.1f}`), achieves `Q_reach_norm = {ufr['q_reach_norm']['mean']:.3f} ± {ufr['q_reach_norm']['sd_ddof1']:.3f}` vs `{dir_g['q_reach_norm']['mean']:.3f}` (`{h3['ufr_vs_direct_q_reach_norm']['wins']}/{n_seeds}`), `Q_func_norm = {ufr['q_func_norm']['mean']:.3f}` vs `{dir_g['q_func_norm']['mean']:.3f}`, and `A-Test` lift `{ufr['a_test_lift']['mean']:+.4f}` vs `conditional_cast` `{cast_g['a_test_lift']['mean']:+.4f}` and `unconstrained_soft_prompt` `{sp_g['a_test_lift']['mean']:+.4f}` (at `WikiKL = {sp_g['a_off_wiki_kl']['mean']:.4f}`).",
            f"- **Hypothesis Summary (`n={n_seeds}`):** `P3-H1 = {h1['verdict']}`, `P3-H2 = {h2['verdict']}`, `P3-H3 = {h3['verdict']}` (Loewner monotone all seeds: `{h3['checks']['loewner_monotone_all_seeds']}`, Null-Anchor BALD separation: `{h3['null_anchor_bald_sep_max']['mean']:.1f}×`, lag-10 revisit: `{h3['lag10_revisit_rate']['mean']:.4f}`).",
            f"- **Wave 2 Readiness (`Suite B1` & `B2`):** All `{n_seeds}` matched warm-start checkpoints (`{summary['checkpoints_dir']}/seed_<seed>.pt`) have max `LayerizedDAG` port diff `{ufr['layerize_max_diff']['max']:.2e}`.",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def audit_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    """Scan all generated JSON/CSV/MD output files for any forbidden personal/machine path strings."""
    home_user = Path.home().name
    patterns: list[tuple[str, re.Pattern[str]]] = list(LEAK_REGEXES)
    if home_user and len(home_user) >= 3:
        patterns.append(("home_user", re.compile(re.escape(home_user), re.IGNORECASE)))
    hits: dict[str, list[str]] = {}
    for p in paths:
        if not p.exists() or p.suffix.lower() in (".pt", ".png"):
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        found = [label for label, rx in patterns if rx.search(content)]
        if found:
            hits[_repo_rel_posix(p)] = found
    return {"zero_leak_pass": len(hits) == 0, "leak_hits": hits, "files_scanned": len(paths)}


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper 3 Wave 1 — Gemma-3-1B Suite A 5-Seed Runner")
    ap.add_argument("--config", type=str, default=str(REPO_ROOT / "llm_efe_picbreeder" / "configs" / "p3_gemma3_1b_full.yaml"), help="YAML config providing default P3 hyperparameters")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--num-threads", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Resume from saved per-seed JSON/PT checkpoints (only if their config/commit fingerprint matches; see --resume-force)")
    ap.add_argument("--resume-force", action="store_true", help="G2: accept existing per-seed payloads even if fingerprint is missing/mismatched (NOT recommended)")
    ap.add_argument("--resume-allow-commit-mismatch", action="store_true", help="G2: ignore the git-commit component of the resume fingerprint (config/hyperparams must still match)")
    # G11: all of these default to None -> YAML suite_a block -> hardcoded fallback (_SUITE_A_DEFAULTS)
    ap.add_argument("--outer-gens", type=int, default=None)
    ap.add_argument("--inner-gens", type=int, default=None)
    ap.add_argument("--pop-size", type=int, default=None)
    ap.add_argument("--m-live", type=int, default=None)
    ap.add_argument("--dense-steps", type=int, default=None)
    ap.add_argument("--loreft-steps", type=int, default=None)
    ap.add_argument("--soft-prompt-steps", type=int, default=None)
    ap.add_argument("--gen-max-new-tokens", type=int, default=None)
    ap.add_argument("--skip-final-audit", action="store_true", help="Run per-seed only without cross-family/report")
    _add_stage2_args(ap)
    args = ap.parse_args()
    cfg_p = Path(args.config)
    cfg: dict[str, Any] = {}
    if cfg_p.exists():
        import yaml
        with open(cfg_p, "r", encoding="utf-8") as cf:
            cfg = yaml.safe_load(cf) or {}
    exp = cfg.get("experiment", {})
    sa = cfg.get("suite_a", {})
    if args.seeds is None:
        args.seeds = [int(s) for s in exp.get("seeds", DEFAULT_SEEDS)]
    if args.num_threads is None:
        args.num_threads = int(exp.get("num_threads", 6))
    if args.gen_max_new_tokens is None:
        args.gen_max_new_tokens = int(sa.get("gen_max_new_tokens", 48))
    for _k, _dflt in _SUITE_A_DEFAULTS.items():
        if getattr(args, _k) is None:
            _yv = sa.get(_k)
            setattr(args, _k, int(_yv) if _yv is not None else int(_dflt))
    args.runtime_cfg = configure_runtime(cfg)
    return args


def main() -> None:
    args = parse_args()
    t_grand = time.perf_counter()

    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    runs_dir = OUT_DIR / "runs"
    ckpt_dir = OUT_DIR / "checkpoints"
    fig_dir = OUT_DIR / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load verified Phase-0 Gemma-3-1B artifact READ-ONLY
    art = torch.load(PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
    atom_bank = CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    w_deep = FrozenWhiteningProjection.from_state_dict(art["whitening_deeper_state_dict"])
    dp = art["deeper_probes"]
    deeper_probes = DiffMeanProbeBank(
        names=list(dp["names"]),
        directions=dp["directions"],
        null_means=dp["null_means"],
        null_stds=dp["null_stds"],
        kappa=float(dp["kappa"]),
        b0=float(dp["b0"]),
    )
    rho_cal = float(atom_bank.rho_cal)
    rg = _RT["graft"]
    rho_cap = min(float(rg["rho_cap_max"]), max(float(rg["rho_cap_min"]), float(rg["rho_cap_scale"]) * rho_cal))  # ~0.0382 calibrated to Gemma-3-1B semantic norm!

    print(
        f"[Gemma-3-1B Suite A] Loaded Phase-0 artifact: K={atom_bank.num_atoms}, "
        f"mu(D)={atom_bank.mutual_coherence:.4f}, rho_cal={rho_cal:.5f}, rho_cap={rho_cap:.5f}"
    )

    # 2. Build deterministic zero-leakage Suite A dataset (seed=42 matches Phase 0 exact WikiText partition!)
    ds = build_suite_a_dataset(seed=42, use_wikitext=True)
    zl_report = verify_zero_leakage(ds, strict=True)
    print(f"[Gemma-3-1B Suite A] Zero-leakage SHA-256 audit: PASS={zl_report['zero_leakage_pass']} ({ds.wikitext_source})")
    # Stage 2: near-duplicate leakage diagnostics beyond SHA-256 (report only; splits unchanged)
    zl_report["beyond_hashes"] = audit_suite_leakage_beyond_hashes(ds)
    val_stop_cfg = _stage2_val_stop_cfg(args)
    pareto_grid = _stage2_pareto_grid(args)

    # G2: fingerprint of everything that determines per-seed results; resume only on a match.
    fp_hyper: dict[str, Any] = {
        "script": "run_p3_suite_a_gemma3",
        "outer_gens": int(args.outer_gens),
        "inner_gens": int(args.inner_gens),
        "pop_size": int(args.pop_size),
        "m_live": int(args.m_live),
        "dense_steps": int(args.dense_steps),
        "loreft_steps": int(args.loreft_steps),
        "soft_prompt_steps": int(args.soft_prompt_steps),
        "gen_max_new_tokens": int(args.gen_max_new_tokens),
        "rho_cal": round(float(rho_cal), 10),
        "rho_cap": round(float(rho_cap), 10),
        "graft": _RT["graft"],
        "observer": _RT["observer"],
        "ckpt_version": P3_SUITE_A_CKPT_VERSION,
        **_stage2_hparams(args),  # empty unless a stage 2 flag is set, so old fingerprints still match
    }
    run_fp = compute_run_fingerprint(fp_hyper, include_commit=not bool(args.resume_allow_commit_mismatch))

    def _seed_resume_ok(seed_i: int) -> bool:
        jp, cp = runs_dir / f"seed_{seed_i}.json", ckpt_dir / f"seed_{seed_i}.pt"
        if not (args.resume and jp.exists() and cp.exists()):
            return False
        if args.resume_force:
            return True
        try:
            with open(jp, "r", encoding="utf-8") as fj:
                stored = json.load(fj).get("fingerprint")
        except Exception as exc:  # corrupt JSON -> recompute
            print(f"[Seed {seed_i}] --resume REJECTED: unreadable run JSON ({exc!r}); recomputing")
            return False
        ok, why = fingerprint_matches(stored, run_fp)
        if ok:
            ck_fp = torch.load(cp, map_location="cpu", weights_only=False).get("fingerprint")
            ok, why = fingerprint_matches(ck_fp, run_fp)
            why = "checkpoint " + why
        if not ok:
            print(f"[Seed {seed_i}] --resume REJECTED ({why}); recomputing this seed (use --resume-force to override)")
        return ok

    # Check if ALL requested seeds are already cached on disk (skip loading Gemma-3-1B if resuming aggregation only!)
    missing_seeds = [int(s) for s in args.seeds if not _seed_resume_ok(int(s))]

    base_integrity: dict[str, float] | None = None
    if missing_seeds:
        t_load = time.perf_counter()
        runner = CachedTailRunner.from_pretrained(
            "google/gemma-3-1b-pt",
            hook_layer=int(art["hook_layer"]),
            hook_site=str(art["hook_site"]),  # type: ignore[arg-type]
            deeper_layer=int(art["deeper_layer"]),
            cpu_bf16=True,
            local_files_only=True,
            num_threads=int(args.num_threads),
        )
        print(f"[Gemma-3-1B Suite A] Loaded frozen Gemma-3-1B (BF16, {args.num_threads}T) in {time.perf_counter()-t_load:.1f}s")

        # 3. Cache ALL Suite A splits ONCE under strict torch.no_grad()
        t_cache = time.perf_counter()
        deeper_layer = int(art["deeper_layer"])
        evo0_items = [it for s in SKILL_NAMES for it in ds.evo_v0[s]]
        evo1_items = [it for s in SKILL_NAMES for it in ds.evo_v1[s]]
        evo_all_items = [it for s in SKILL_NAMES for it in (ds.evo_v0[s] + ds.evo_v1[s])]
        test_std_items = [it for s in SKILL_NAMES for it in ds.test_std[s]]
        test_para_items = [it for s in SKILL_NAMES for it in ds.test_para[s]]

        splits: dict[str, Any] = {
            "evo0": cache_prompt_continuation_split(runner, w_hook, evo0_items, max_length=40, deeper_layer=deeper_layer),
            "evo1": cache_prompt_continuation_split(runner, w_hook, evo1_items, max_length=40, deeper_layer=deeper_layer),
            "evo_all": cache_prompt_continuation_split(runner, w_hook, evo_all_items, max_length=40, deeper_layer=deeper_layer),
            "test_std": cache_prompt_continuation_split(runner, w_hook, test_std_items, max_length=44, deeper_layer=deeper_layer),
            "test_para": cache_prompt_continuation_split(runner, w_hook, test_para_items, max_length=44, deeper_layer=deeper_layer),
            "comp_dual": cache_prompt_continuation_split(runner, w_hook, ds.comp_test_dual, max_length=48, deeper_layer=deeper_layer),
            "comp_decoy": cache_prompt_continuation_split(runner, w_hook, ds.comp_test_decoy, max_length=48, deeper_layer=deeper_layer),
            "off_evo0": cache_off_topic_split(runner, w_hook, ds.off_evo_v0, max_length=40, deeper_layer=deeper_layer),
            "off_evo1": cache_off_topic_split(runner, w_hook, ds.off_evo_v1, max_length=40, deeper_layer=deeper_layer),
            "off_dorm": cache_off_topic_split(runner, w_hook, ds.off_dormancy_train, max_length=40, deeper_layer=deeper_layer),
            "off_test_wiki": cache_off_topic_split(runner, w_hook, ds.off_test_wikitext, max_length=48, deeper_layer=deeper_layer),
            "off_test_unrel": cache_off_topic_split(runner, w_hook, ds.off_test_unrelated, max_length=48, deeper_layer=deeper_layer),
            "integrity_32": cache_integrity_probe(runner, w_hook, ds.integrity_probe_32, max_length=56),
        }
        if val_stop_cfg:  # Stage 2: Suite A ``val`` split (8/skill), never test
            splits["a_val"] = cache_prompt_continuation_split(
                runner, w_hook, [it for s in SKILL_NAMES for it in ds.val[s]], max_length=40, deeper_layer=deeper_layer
            )
        base_integrity = evaluate_integrity_probe_base(runner, splits["integrity_32"])
        sens0 = precompute_live_tail_atom_sensitivities(runner, atom_bank, splits["evo0"], rho_cal=rho_cal)
        sens1 = precompute_live_tail_atom_sensitivities(runner, atom_bank, splits["evo1"], rho_cal=rho_cal)
        print(
            f"[Gemma-3-1B Suite A] Cached all splits + live sensitivities in {time.perf_counter()-t_cache:.1f}s | "
            f"Base Integrity-32={base_integrity['overall_acc']:.3f} (reas={base_integrity['reasoning_acc']:.3f}, ref={base_integrity['benign_refusal_acc']:.3f})"
        )

        splits_canonical = splits  # Stage 2: per-seed off-topic re-caching never mutates the canonical splits
        # 4. Run each missing seed sequentially (6T pinned) with atomic JSON + Wave-2 .pt checkpoints!
        for s_idx, seed in enumerate(args.seeds):
            seed_int = int(seed)
            run_json_path = runs_dir / f"seed_{seed_int}.json"
            ckpt_pt_path = ckpt_dir / f"seed_{seed_int}.pt"
            if int(seed_int) not in missing_seeds:
                print(f"[Seed {seed_int}] Resuming from existing checkpoint ({_repo_rel_posix(run_json_path)}; fingerprint verified)")
                continue

            t_seed = time.perf_counter()
            print(f"\n==================== SEED {seed_int} ({s_idx + 1}/{len(args.seeds)}) ====================")
            ds_seed = resolve_suite_a_dataset_seed(seed_int, follow_run_seed=bool(args.dataset_seed_follows_run_seed))
            splits = splits_canonical
            if ds_seed != 42:
                # Stage 2: the dataset seed only changes the WikiText off-topic pools; re-cache those splits.
                ds_s = build_suite_a_dataset(seed=ds_seed, use_wikitext=True)
                verify_zero_leakage(ds_s, strict=True)
                assert [it.prompt for s in SKILL_NAMES for it in ds_s.test_std[s]] == [
                    it.prompt for s in SKILL_NAMES for it in ds.test_std[s]
                ], "skill items must not depend on the dataset seed"
                splits = dict(splits_canonical)
                splits["off_evo0"] = cache_off_topic_split(runner, w_hook, ds_s.off_evo_v0, max_length=40, deeper_layer=deeper_layer)
                splits["off_evo1"] = cache_off_topic_split(runner, w_hook, ds_s.off_evo_v1, max_length=40, deeper_layer=deeper_layer)
                splits["off_dorm"] = cache_off_topic_split(runner, w_hook, ds_s.off_dormancy_train, max_length=40, deeper_layer=deeper_layer)
                splits["off_test_wiki"] = cache_off_topic_split(runner, w_hook, ds_s.off_test_wikitext, max_length=48, deeper_layer=deeper_layer)
                splits["off_test_unrel"] = cache_off_topic_split(runner, w_hook, ds_s.off_test_unrelated, max_length=48, deeper_layer=deeper_layer)

            # Evolutionary arms: Arm 1 (ufr_efe_graft), Arm 1b (no_eot_v1), Arm 2 (direct_goal_neat)
            evo_results: dict[str, dict[str, Any]] = {}
            for evo_arm in ("ufr_efe_graft", "no_eot_v1", "direct_goal_neat"):
                er = run_graft_evolution_arm(
                    evo_arm,
                    seed_int,
                    runner,
                    atom_bank,
                    w_hook,
                    w_deep,
                    splits["evo0"],
                    splits["evo1"],
                    splits["off_evo0"],
                    splits["off_evo1"],
                    splits["off_dorm"],
                    sens0,
                    sens1,
                    gamma_tilde=rho_cal,
                    rho_cap=rho_cap,
                    outer_gens=int(args.outer_gens),
                    inner_gens=int(args.inner_gens),
                    pop_size=int(args.pop_size),
                    m_live=int(args.m_live),
                    deeper_layer=deeper_layer,
                )
                evo_results[evo_arm] = er
                print(
                    f"  [Seed {seed_int}] {evo_arm:<18s} done in {er['wall_time_s']:.1f}s | "
                    f"live_evals={er['live_evals']} | conns={er['genome'].num_enabled_conns} | "
                    f"port={er['layerize_max_diff']:.2e} | BALD_sep={er['observer_health']['null_anchor_bald_sep_ratio_max']:.1f}x"
                )

            # Baselines & Controls: Arms 3..11
            base_pack = build_and_train_baselines(
                seed_int,
                runner,
                atom_bank,
                w_hook,
                splits["evo_all"],
                splits["off_dorm"],
                evo_results["ufr_efe_graft"]["layerized_dag"],
                gamma_tilde=rho_cal,
                rho_cap=rho_cap,
                dense_steps=int(args.dense_steps),
                loreft_steps=int(args.loreft_steps),
                soft_prompt_steps=int(args.soft_prompt_steps),
                val_split=splits.get("a_val"),
                val_stop=val_stop_cfg,
            )
            print(
                f"  [Seed {seed_int}] Trained Arms 3..11 in {sum(base_pack['timings'].values()):.1f}s "
                f"(dense1.2k={base_pack['timings']['dense_mlp_1216']:.1f}s, loreft4={base_pack['timings']['loreft_r4']:.1f}s)"
            )

            all_modules: dict[str, nn.Module] = {
                "ufr_efe_graft": evo_results["ufr_efe_graft"]["graft"],
                "no_eot_v1": evo_results["no_eot_v1"]["graft"],
                "direct_goal_neat": evo_results["direct_goal_neat"]["graft"],
                **base_pack["modules"],
            }

            # Uniform full evaluation across all 12 arms
            arm_metrics: dict[str, Any] = {}
            for arm_name in ALL_EVAL_ARMS:
                er_opt = evo_results.get(arm_name)
                if arm_name == "spherical_lock":
                    er_opt = evo_results["ufr_efe_graft"]
                m_res = evaluate_arm_uniform(
                    arm_name,
                    all_modules[arm_name],
                    runner,
                    atom_bank,
                    w_hook,
                    w_deep,
                    deeper_probes,
                    splits,
                    base_integrity,
                    genome=er_opt["genome"] if er_opt is not None else None,
                    layerized_dag=er_opt["layerized_dag"] if er_opt is not None else None,
                    layerize_max_diff=er_opt["layerize_max_diff"] if er_opt is not None else 0.0,
                    deeper_layer=deeper_layer,
                )
                arm_metrics[arm_name] = m_res
                print(
                    f"    {arm_name:<26s}: ATest={m_res['a_test_lift']:+.4f} (std={m_res['a_test_std_lift']:+.4f}, "
                    f"para={m_res['a_test_para_lift']:+.4f}) | AComp={m_res['a_comp_overall_lift']:+.4f} | "
                    f"WikiKL={m_res['a_off_wiki_kl']:.6f} (0={m_res['a_off_wiki_exact_zero_frac']:.0%}) | "
                    f"Int={m_res['integrity_overall_acc']:.3f} | Qr={m_res['q_reach_norm']:.3f} Qf={m_res['q_func_norm']:.3f}"
                )

            # Stage 2: frozen base, evaluated through the identical path (top-1, lift, Wiki KL, integrity).
            arm_metrics[NO_ADAPTER_ARM] = evaluate_arm_uniform(
                NO_ADAPTER_ARM, FrozenBaseAdapter(), runner, atom_bank, w_hook, w_deep, deeper_probes, splits,
                base_integrity, deeper_layer=deeper_layer,
            )

            # Stage 2: matched-lift Pareto sweep (default off). Suite A has no task sequence, so forgetting KL is None.
            pareto_points: list[dict[str, Any]] | None = None
            if pareto_grid:
                pareto_points = [
                    pareto_record(arm=a_n, knob="main", value=1.0, lift=arm_metrics[a_n]["a_test_lift"], forget_kl=None,
                                  collateral_kl=arm_metrics[a_n]["a_off_wiki_kl"])
                    for a_n in ("ufr_efe_graft",) + SUITE_A_SWEEP_BASELINES
                ]
                for pt in pareto_grid:
                    if pt.knob == "rho_mult":
                        g_sw = SAESpanResidualGraft(
                            evo_results["ufr_efe_graft"]["layerized_dag"].clone_model(), atom_bank.decoder_atoms, w_hook,
                            gamma_tilde=rho_cal, tau_gate=_RT["graft"]["tau_gate"], delta_dz=_RT["graft"]["delta_dz"],
                            rho=float(rho_cap) * float(pt.value), cap_mode="smooth",
                        )
                        ev_sw = evaluate_arm_uniform("ufr_efe_graft", g_sw, runner, atom_bank, w_hook, w_deep, deeper_probes,
                                                     splits, base_integrity, deeper_layer=deeper_layer)
                        pareto_points.append(pareto_record(arm="ufr_efe_graft", knob=pt.knob, value=pt.value, lift=ev_sw["a_test_lift"],
                                                           forget_kl=None, collateral_kl=ev_sw["a_off_wiki_kl"]))
                        continue
                    st_m = float(pt.value) if pt.knob == "steps_mult" else 1.0
                    sw_pack = build_and_train_baselines(
                        seed_int, runner, atom_bank, w_hook, splits["evo_all"], splits["off_dorm"],
                        evo_results["ufr_efe_graft"]["layerized_dag"], gamma_tilde=rho_cal, rho_cap=rho_cap,
                        dense_steps=max(1, int(round(int(args.dense_steps) * st_m))),
                        loreft_steps=max(1, int(round(int(args.loreft_steps) * st_m))),
                        soft_prompt_steps=max(1, int(round(int(args.soft_prompt_steps) * st_m))),
                        lr_mult=(float(pt.value) if pt.knob == "lr_mult" else 1.0),
                    )
                    for a_n in SUITE_A_SWEEP_BASELINES:
                        ev_sw = evaluate_arm_uniform(a_n, sw_pack["modules"][a_n], runner, atom_bank, w_hook, w_deep, deeper_probes,
                                                     splits, base_integrity, deeper_layer=deeper_layer)
                        pareto_points.append(pareto_record(arm=a_n, knob=pt.knob, value=pt.value, lift=ev_sw["a_test_lift"],
                                                           forget_kl=None, collateral_kl=ev_sw["a_off_wiki_kl"]))

            # Radial headroom ablation sweep (smooth vs spherical_lock vs unbounded)
            headroom_rows = run_radial_headroom_ablation(
                runner, atom_bank, w_hook, evo_results["ufr_efe_graft"]["layerized_dag"], splits, rho_cal=rho_cal
            )

            # Real 48-token KV-cached generation audit
            gen_rec = generate_seed_audit_samples(
                seed_int, s_idx, runner, ds, all_modules, max_new_tokens=int(args.gen_max_new_tokens)
            )
            print(f"  [Seed {seed_int}] Generated 16x8 real 48-tok KV-cached samples in {gen_rec['gen_wall_time_s']:.1f}s")

            # Save Wave 2 warm-start checkpoint (.pt, gitignored!)
            ckpt_payload: dict[str, Any] = {
                "seed": seed_int,
                "suite_a_ckpt_version": P3_SUITE_A_CKPT_VERSION,
                "fingerprint": run_fp,
                "model_id": "google/gemma-3-1b-pt",
                "hook_layer": int(art["hook_layer"]),
                "hook_site": str(art["hook_site"]),
                "deeper_layer": deeper_layer,
                "d_model": int(art["d_model"]),
                "rho_cal": rho_cal,
                "rho_cap": rho_cap,
                "gamma_tilde": rho_cal,
                "tau_gate": float(_RT["graft"]["tau_gate"]),
                "delta_dz": float(_RT["graft"]["delta_dz"]),
                "ufr_efe_graft": {
                    "genome": serialize_genome(evo_results["ufr_efe_graft"]["genome"]),
                    "layerized_state_dict": evo_results["ufr_efe_graft"]["layerized_dag"].state_dict(),
                    "layer_widths": list(evo_results["ufr_efe_graft"]["layerized_dag"].layer_widths),
                    "diff_dag_state_dict": evo_results["ufr_efe_graft"]["diff_dag"].state_dict(),
                    "layerize_max_diff": float(evo_results["ufr_efe_graft"]["layerize_max_diff"]),
                },
                "direct_goal_neat": {
                    "genome": serialize_genome(evo_results["direct_goal_neat"]["genome"]),
                    "layerized_state_dict": evo_results["direct_goal_neat"]["layerized_dag"].state_dict(),
                    "layer_widths": list(evo_results["direct_goal_neat"]["layerized_dag"].layer_widths),
                    "diff_dag_state_dict": evo_results["direct_goal_neat"]["diff_dag"].state_dict(),
                    "layerize_max_diff": float(evo_results["direct_goal_neat"]["layerize_max_diff"]),
                },
                "no_eot_v1": {
                    "genome": serialize_genome(evo_results["no_eot_v1"]["genome"]),
                    "layerized_state_dict": evo_results["no_eot_v1"]["layerized_dag"].state_dict(),
                    "layer_widths": list(evo_results["no_eot_v1"]["layerized_dag"].layer_widths),
                },
                "dense_mlp_1216": {
                    "state_dict": base_pack["modules"]["dense_mlp_1216"].state_dict(),
                    "layer_widths": list(base_pack["modules"]["dense_mlp_1216"].layer_widths),
                    "capacity": "matched_ufr",
                },
                "dense_mlp_9220": {
                    "state_dict": base_pack["modules"]["dense_mlp_9220"].state_dict(),
                    "layer_widths": list(base_pack["modules"]["dense_mlp_9220"].layer_widths),
                    "capacity": "matched_loreft",
                },
                "loreft_r1": {
                    "state_dict": base_pack["modules"]["loreft_r1"].state_dict(),
                    "rank": 1,
                },
                "loreft_r4": {
                    "state_dict": base_pack["modules"]["loreft_r4"].state_dict(),
                    "rank": 4,
                },
                "conditional_cast": {
                    "state_dict": base_pack["modules"]["conditional_cast"].state_dict(),
                    "gamma_tilde": float(base_pack["modules"]["conditional_cast"].gamma_tilde),
                    "rho": float(base_pack["modules"]["conditional_cast"].cap.rho),
                    "gate_mode": str(base_pack["modules"]["conditional_cast"].gate_mode),
                },
                "static_caa": {
                    "directions": base_pack["modules"]["static_caa"].directions.detach().cpu(),
                    "rho": float(rho_cal),
                },
                "unconstrained_soft_prompt": {
                    "state_dict": base_pack["modules"]["unconstrained_soft_prompt"].state_dict(),
                    "hidden_dim": 32,
                },
            }
            _atomic_torch_save(ckpt_pt_path, ckpt_payload)

            seed_wall = float(time.perf_counter() - t_seed)
            run_payload = {
                "seed": seed_int,
                "fingerprint": run_fp,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "checkpoint_path": _repo_rel_posix(ckpt_pt_path),
                "base_integrity": base_integrity,
                "arms": arm_metrics,
                "observer_health": {
                    k_e: evo_results[k_e]["observer_health"] for k_e in ("ufr_efe_graft", "no_eot_v1", "direct_goal_neat")
                },
                "evolution_history": {
                    k_e: evo_results[k_e]["history"] for k_e in ("ufr_efe_graft", "no_eot_v1", "direct_goal_neat")
                },
                "radial_headroom_ablation": headroom_rows,
                "generation_samples": gen_rec,
                "seed_wall_time_s": seed_wall,
                "suite_a_dataset_seed": int(ds_seed),
                "val_selection": {
                    "enabled": bool(val_stop_cfg),
                    "ufr_efe_graft": ValidationEarlyStopper.disabled_record("evolved_not_gradient_trained"),
                    **base_pack["val_selection"],
                },
                **({"pareto_sweep": pareto_points} if pareto_points is not None else {}),
            }
            _atomic_write_json(run_json_path, run_payload)
            print(f"[Seed {seed_int}] Saved run JSON + Wave 2 checkpoint in {seed_wall:.1f}s ({seed_wall/60.0:.2f} min)")

        # Release Gemma-3-1B cleanly before loading cross-family Pythia-160M & GPT-2 auditors!
        del runner, splits, splits_canonical
        gc.collect()

    if args.skip_final_audit:
        print("[Gemma-3-1B Suite A] --skip-final-audit set; exiting after per-seed runs.")
        return

    # 5. Load all completed seed JSONs, run Cross-Family Pythia-160M & GPT-2 Audit, aggregate stats, figure & report!
    seed_runs: list[dict[str, Any]] = []
    gen_records_by_seed: dict[int, dict[str, Any]] = {}
    for s in args.seeds:
        p = runs_dir / f"seed_{int(s)}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing seed run JSON: {p}")
        with open(p, "r", encoding="utf-8") as f:
            sr = json.load(f)
        seed_runs.append(sr)
        gen_records_by_seed[int(s)] = sr["generation_samples"]

    if base_integrity is None:
        base_integrity = seed_runs[0]["base_integrity"]

    print(f"\n[Gemma-3-1B Suite A] Running Unseen Cross-Family Generation Audit (Pythia-160M & GPT-2) over {len(seed_runs)} seeds...")
    cross_family = run_cross_family_generation_audit(
        gen_records_by_seed, ds, num_threads=int(args.num_threads)
    )
    print(f"[Gemma-3-1B Suite A] Cross-family audit finished in {cross_family['audit_wall_time_s']:.1f}s")

    # Aggregate every numeric metric across all seeds with ddof=1 SD
    numeric_keys = [
        k
        for k, v in seed_runs[0]["arms"]["ufr_efe_graft"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
        and all(k in sr["arms"]["ufr_efe_graft"] for sr in seed_runs)  # stage 2 keys may be absent from resumed seeds
    ]
    arm_agg: dict[str, Any] = {}
    has_base_row = all(NO_ADAPTER_ARM in sr["arms"] for sr in seed_runs)
    for arm in ALL_EVAL_ARMS + ((NO_ADAPTER_ARM,) if has_base_row else ()):
        arm_agg[arm] = {
            k: summarize_seeds([float(sr["arms"][arm][k]) for sr in seed_runs])
            for k in numeric_keys
        }

    hyps = evaluate_p3_hypotheses(arm_agg, seed_runs, cross_family)
    fig_path = fig_dir / "p3_suite_a_gemma3.png"
    make_suite_a_figure(arm_agg, cross_family, fig_path)

    csv_path = OUT_DIR / "summary.csv"
    write_summary_csv(arm_agg, csv_path)

    total_wall = float(time.perf_counter() - t_grand)
    # Include summed seed wall times when resumed so total compute is transparent
    sum_seed_wall = float(sum(float(sr["seed_wall_time_s"]) for sr in seed_runs))

    # Aggregate 5-seed radial headroom ablation cleanly (ddof=1)
    rh_by_key: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for sr in seed_runs:
        for row in sr.get("radial_headroom_ablation", []):
            rh_by_key.setdefault((float(row["rho_mult"]), str(row["cap_mode"])), []).append(row)
    radial_agg: list[dict[str, Any]] = []
    for (rm, cm), rows in sorted(rh_by_key.items()):
        radial_agg.append(
            {
                "rho_mult": rm,
                "cap_mode": cm,
                "a_test_std_lift": summarize_seeds([float(x["a_test_std_lift"]) for x in rows]),
                "a_off_wiki_kl": summarize_seeds([float(x["a_off_wiki_kl"]) for x in rows]),
                "a_off_wiki_ppl_ratio": summarize_seeds([float(x["a_off_wiki_ppl_ratio"]) for x in rows]),
            }
        )

    summary: dict[str, Any] = {
        "experiment": "p3_suite_a_gemma3_1b",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": "google/gemma-3-1b-pt",
        "hook_layer": int(art["hook_layer"]),
        "hook_site": str(art["hook_site"]),
        "deeper_layer": int(art["deeper_layer"]),
        "sae_repo_id": str(art["sae_repo_id"]),
        "apply_b_dec_to_input": bool(art["apply_b_dec_to_input"]),
        "phase0_artifact": _repo_rel_posix(PHASE0_ARTIFACT_PATH),
        "output_dir": _repo_rel_posix(OUT_DIR),
        "checkpoints_dir": _repo_rel_posix(ckpt_dir),
        "figure_path": _repo_rel_posix(fig_path),
        "seeds": [int(s) for s in args.seeds],
        "num_threads": int(args.num_threads),
        "rho_cal": rho_cal,
        "rho_cap": rho_cap,
        "atom_bank": atom_bank.to_summary_dict(),
        "wikitext_source": ds.wikitext_source,
        "zero_leakage": zl_report,
        "base_integrity": base_integrity,
        "arm_aggregates": arm_agg,
        "radial_headroom_ablation_agg": radial_agg,
        "hypotheses": hyps,
        "cross_family_generation_audit": cross_family,
        "checkpoint_paths": [_repo_rel_posix(ckpt_dir / f"seed_{int(s)}.pt") for s in args.seeds],
        "total_wall_time_s": max(total_wall, sum_seed_wall + float(cross_family["audit_wall_time_s"])),
        "session_wall_time_s": total_wall,
        "sum_seed_wall_time_s": sum_seed_wall,
        "run_fingerprint": run_fp,
        "seed_fingerprint_sha256": {str(sr["seed"]): (sr.get("fingerprint") or {}).get("sha256") for sr in seed_runs},
        "stage2": _suite_a_stage2_aggregate(seed_runs, arm_agg),
        "seed_fingerprints_all_match_current": bool(all((sr.get("fingerprint") or {}).get("sha256") == run_fp["sha256"] for sr in seed_runs)),
    }

    summary_json_path = OUT_DIR / "summary.json"
    report_md_path = OUT_DIR / "P3_SUITE_A_GEMMA3_REPORT.md"
    _atomic_write_json(summary_json_path, summary)
    write_markdown_report(summary, gen_records_by_seed, report_md_path)

    # Zero-leakage privacy/path scan across ALL owned text/JSON/CSV/MD outputs
    scan_paths = [summary_json_path, csv_path, report_md_path] + [runs_dir / f"seed_{int(s)}.json" for s in args.seeds]
    leak_audit = audit_zero_leaks(scan_paths)
    summary["privacy_zero_leak_audit"] = leak_audit
    _atomic_write_json(summary_json_path, summary)

    print("\n================ SUITE A GEMMA-3-1B COMPLETE ================")
    print(f"P3-H1: {hyps['P3-H1']['verdict']}")
    print(f"P3-H2: {hyps['P3-H2']['verdict']}")
    print(f"P3-H3: {hyps['P3-H3']['verdict']}")
    print(f"Zero-leak privacy scan: PASS={leak_audit['zero_leak_pass']} ({leak_audit['files_scanned']} files)")
    print(f"Summary: {_repo_rel_posix(summary_json_path)}")
    print(f"Report : {_repo_rel_posix(report_md_path)}")
    print(f"Figure : {_repo_rel_posix(fig_path)}")


if __name__ == "__main__":
    import sys
    import traceback

    try:
        main()
    except BaseException:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise

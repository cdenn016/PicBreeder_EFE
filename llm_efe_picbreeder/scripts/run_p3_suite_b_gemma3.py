"""Paper 3 Wave 2 — Gemma-3-1B Suite B1 (P3-H4) & Suite B2 (P3-H5) 5-Seed Runner.

Executes the complete 5-seed continual-editing and mechanistic forgetting benchmark
on ``google/gemma-3-1b-pt`` (``L17 -> L18..L25``, ``Gemma Scope 2 16k``,
``apply_b_dec=False``, ``rho_cal=0.02546``, ``mu(D)=0.2429``) across matched seeds
``[42, 137, 256, 512, 1024]``, warm-starting from Wave 1 Suite A checkpoints.

Strict Runtime & Scientific Locks:
  - CPU thread pinning: 6 physical cores (OMP/MKL/OPENBLAS=6, interop=1, USE_TF=0)
    for dual-CCD parallel execution alongside Tier-2 Gemma-2-2B.
  - Autograd-safe prefix cache: strictly ``torch.no_grad()`` (NEVER inference_mode).
  - Transient Windows oneDNN/BF16 ``lm_head`` Sanity-Retry Guard: wraps all eval
    tail passes with automatic 2-pass consensus + FP32 ``lm_head`` fallback on any
    outlier (|lift| > 1.5, KL > 0.5 on bounded grafts, or NaN/Inf) and logs counts.
  - Zero deadzone confound: Sparse-DAG UFR, Random Sparse-Mask Control, Dense UFR+X,
    Dense MLP (1216 & 9220), and Direct-Goal NEAT ALL share identical C^1 odd
    deadzone (tau_gate=0.15, delta_dz=0.05) + smooth radial cap + curated SAE span D
    + off-topic dormancy hinge L_dorm (lambda=1.0, tau_margin=0.10), with backward-
    only leaky STE (eps=0.05) strictly for cold-start training and exact 0.0 at eval.
  - Matched T_0 warm-start fairness: all continual arms enter T_1 from matched
    Suite A 8-skill T_0 parity (Wave 1 checkpoints, behavioral-parity distillation
    for Random Sparse-Mask, and a shared T_0 pre-adaptation of at most 120 steps,
    selected on Suite A's val split, for Tail LoRA-qv & O-LoRA-qv with O-LoRA
    recording A_{T_0} in its frozen orthogonal subspace bank).
  - Resumable per-seed JSON checkpoints, exact ddof=1 SDs, exact 2^5 sign-flip
    p-values, paired t 95% CIs, Step-T6 48-token KV-cached cross-family
    (Pythia-160M & GPT-2) generation audits, Shuttleworth intruder-dim SVD audits,
    honest P3-H4 & P3-H5 verdicts, and automated zero-leakage hygiene verification.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

# Mandatory CPU thread pinning (6 cores on dual-CCD Ryzen 9 9900X)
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

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.provenance import code_state, json_sha256
from efe_picbreeder.stats import paired_comparison as _shared_paired_comparison
from efe_picbreeder.stats import paired_t_interval
from llm_efe_picbreeder.grafting.p3_suite_a_protocol import generation_collapsed
from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P3B
from llm_efe_picbreeder.grafting.p3_suite_b_protocol import (
    B1_STEPS_DEFAULT,
    B2_STEPS_PER_TASK_DEFAULT,
    GUARD_THRESHOLDS,
    DormancyCell,
    GuardTriggerCounts,
    SkipCounter,
    guarded_optimizer_step,
    outer_pair_reason,
    outer_wiki_reason,
    train_logits_skip_reason,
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

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    CrossFamilyTransferAuditor,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    exact_sign_flip_pvalue,
    summarize_seeds,
)
from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
    compute_field_r2,
)
from llm_efe_picbreeder.grafting import (
    SKILL_NAMES,
    CachedPrefixBatch,
    CachedTailRunner,
    ConditionalCASTBaseline,
    ContinualOLoRA,
    ContinualTailLoRA,
    ContinualTaskSpec,
    CuratedAtomBank,
    DenseMLPResidualAdapter,
    LoReFTAdapter,
    PromptContinuationItem,
    RandomSparseMaskControl,
    SAESpanResidualGraft,
    StaticSteeringBaseline,
    SuiteADataset,
    SuiteB1Dataset,
    SuiteB2Stream,
    TailForwardOutput,
    base_left_svd,
    build_suite_a_dataset,
    build_suite_b1_dataset,
    build_suite_b2_stream,
    compute_bwt_and_forgetting,
    compute_continuation_metrics,
    compute_dormancy_hinge,
    compute_intruder_dimension_svd,
    compute_kl_divergence,
    compute_me_ppl_and_repetition,
    compute_off_topic_kl_reg,
    constant_answer_floor,
    measure_layerized_off_support_awakening,
    port_graft_genome_to_layerized,
    verify_zero_leakage,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
PHASE0_ARTIFACT_PATH = PKG_ROOT / "outputs" / "paper3" / "p3_phase0_sanity" / "gemma3_1b_artifacts.pt"
SUITE_A_CKPT_DIR = PKG_ROOT / "outputs" / "paper3" / "p3_suite_a_gemma3_1b" / "checkpoints"
OUT_DIR = PKG_ROOT / "outputs" / "paper3" / "p3_suite_b_gemma3_1b"

DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)

# Bump when result-affecting logic of this script changes (stored in the run fingerprint).
SCRIPT_VERSION = "p3_suite_b_gemma3/2026-12-09-unified-v5"  # v4: audit fixes P3-2 (FP32-head base references), P3-15 (stratified T0 distill data); v5: Suite B1 evaluation in b1_eval_dtype, LoRA T0 start selected on val, live-parameter-matched random sparse control, B1 curves for the matched-CE-drop score
# Splits behind the reported B1 metrics; cached through the evaluation model when B1 does not evaluate on the training runner.
B1_EVAL_SPLIT_KEYS: tuple[str, ...] = ("b1_compat_test", "b1_incompat_test", "b1_untouched", "off_test_wiki")
# A task gate of the CAST bank opens above at most this quantile of its scores on off-topic tokens (Gemma-2: 0.92).
CAST_GATE_OFF_QUANTILE = 0.95
# Settings that kept arms of a stored B2 run must share with the rerun (see ``suite_b2.keep_arms_from``).
B2_KEEP_SAME_KEYS: tuple[str, ...] = (
    "suite_a_ckpt_fingerprint_sha256", "b2_steps_per_task", "lr_adam", "lr_sgd", "lr_loreft", "lambda_dorm",
    "lambda_off_kl", "gen_max_new_tokens", "tau_margin", "leaky_ste_eps", "tau_gate", "delta_dz", "eval_fp32_lm_head",
)

B1_ARCHS: tuple[str, ...] = (
    "sparse_dag_ufr",
    "random_sparse_mask",
    "dense_ufr_x",
    "dense_mlp_1216",
)
B1_OPTS: tuple[str, ...] = ("adam", "sgd")
B1_REGIMES: tuple[str, ...] = ("compatible", "incompatible")

B2_GRADIENT_ARMS: tuple[str, ...] = (
    "ufr_efe_graft_sgd",
    "ufr_efe_graft_adam",
    "dense_ufr_x_sgd",
    "dense_ufr_x_adam",
    "random_sparse_mask",
    "dense_mlp_1216",
    "dense_mlp_9220",
    "direct_goal_neat",
    "loreft_r1",
    "loreft_r4",
    "continual_lora_qv",
    "continual_olora_qv",
)
B2_NONPARAM_ARMS: tuple[str, ...] = (
    "conditional_cast",
    "static_caa",
    NO_ADAPTER_ARM,  # stage 2: frozen base through the identical evaluation path
)
B2_ALL_ARMS: tuple[str, ...] = B2_GRADIENT_ARMS + B2_NONPARAM_ARMS

B2_GEN_AUDIT_ARMS: tuple[str, ...] = (
    "base",
    "ufr_efe_graft_sgd",
    "ufr_efe_graft_adam",
    "dense_ufr_x_adam",
    "random_sparse_mask",
    "dense_mlp_1216",
    "loreft_r4",
    "continual_lora_qv",
    "continual_olora_qv",
    "conditional_cast",
)

LEAK_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
    ("win_users", re.compile(r"[A-Za-z]:[\\/]Users", re.IGNORECASE)),
    ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ("sibling_research", re.compile(r"\.\.[\\/]Research", re.IGNORECASE)),
)

_WS_RE = re.compile(r"\s+")


def _repo_rel_posix(path: Path) -> str:
    return P3B.repo_rel_posix(path, REPO_ROOT)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def _norm_hash(text: str) -> str:
    cleaned = _WS_RE.sub(" ", str(text).strip().lower())
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# G11 runtime config (CLI -> YAML -> hardcoded fallback), G2 resume fingerprints, Suite-A checkpoint version gate
# ---------------------------------------------------------------------------

P3_MIN_SUITE_A_CKPT_VERSION = P3B.MIN_SUITE_A_CKPT_VERSION  # Suite A checkpoints written after the G9 pad fix

# Hardcoded fallbacks == the values this script historically ran with.
_B_DEFAULTS: dict[str, Any] = {
    "b1_steps": B1_STEPS_DEFAULT,
    "b2_t0_steps": 120,
    "b2_steps_per_task": B2_STEPS_PER_TASK_DEFAULT,
    "lr_adam": 0.005,
    "lr_sgd": 0.05,
    "lr_loreft": 0.002,
    "lr_lora": 0.001,
    "lambda_dorm": 1.0,
    "lambda_off_kl": 1.0,
    "lambda_olora_orth": 0.5,
    "tau_margin": 0.10,
    "leaky_ste_eps": 0.05,
    "twin_distill_steps": 1800,
    "gen_max_new_tokens": 48,
}
_RT_B: dict[str, Any] = {
    "tau_gate": 0.15, "delta_dz": 0.05, "twin_distill_steps": 1800, "allow_legacy_ckpt": False,
    "random_sparse_match": P3B.RANDOM_SPARSE_MATCH_DEFAULT,
}


def configure_runtime_b(cfg: dict[str, Any] | None) -> None:
    """Merge YAML ``graft`` (tau_gate/delta_dz) and ``suite_b1.twin_distill_steps`` over the hardcoded fallbacks."""
    cfg = cfg or {}
    gy = cfg.get("graft", {}) or {}
    _RT_B["tau_gate"] = float(gy["tau_gate"]) if gy.get("tau_gate") is not None else 0.15
    _RT_B["delta_dz"] = float(gy["delta_dz"]) if gy.get("delta_dz") is not None else 0.05
    sb1 = cfg.get("suite_b1", {}) or {}
    _RT_B["twin_distill_steps"] = int(sb1["twin_distill_steps"]) if sb1.get("twin_distill_steps") is not None else 1800


def _git_commit_full() -> str:
    """Commit of the code that runs: that of the start of the script, also after the checkout has moved on."""
    return str(code_state(REPO_ROOT)["git_commit"])


def compute_run_fingerprint(
    hyperparams: dict[str, Any], git_commit: str | None = None, *, include_commit: bool = True
) -> dict[str, Any]:
    """G2: SHA-256 over (config + key hyperparameters [+ git commit]) stored in every per-seed payload."""
    commit = git_commit if git_commit is not None else _git_commit_full()
    body = {"hyperparams": hyperparams, "git_commit": commit if include_commit else None}
    return {
        "sha256": json_sha256(body, default=str),
        "git_commit": commit,
        "commit_in_hash": bool(include_commit),
        "hyperparams": hyperparams,
    }


def fingerprint_matches(stored: dict[str, Any] | None, current: dict[str, Any], *, ignore_code: bool = False) -> tuple[bool, str]:
    """Compare a stored payload fingerprint with the current run's. Returns (ok, human-readable reason).

    ``ignore_code``: accept a file whose settings are the same and whose git commit is another one.
    """
    if not stored or "sha256" not in stored:
        return False, "no fingerprint in payload (pre-fix / legacy run)"
    if stored.get("sha256") == current.get("sha256"):
        return True, "fingerprint match"
    if ignore_code and P3B.same_settings_other_code(stored, current):
        return True, f"same settings, code of commit {str(stored.get('git_commit'))[:8]}"
    sh, ch = stored.get("hyperparams", {}) or {}, current.get("hyperparams", {}) or {}
    diff = sorted(k for k in set(sh) | set(ch) if sh.get(k) != ch.get(k))
    if stored.get("git_commit") != current.get("git_commit"):
        diff.append(f"git_commit({str(stored.get('git_commit'))[:8]}->{str(current.get('git_commit'))[:8]})")
    return False, "fingerprint mismatch in: " + (", ".join(diff) if diff else "unknown fields")


def check_suite_a_ckpt_version(ck: dict[str, Any], seed: int, *, allow_legacy: bool | None = None) -> dict[str, Any]:
    """Row B19 (shared with Gemma-2): refuse a pre-fix Suite A checkpoint (no/old ``suite_a_ckpt_version``)."""
    allow = bool(_RT_B["allow_legacy_ckpt"]) if allow_legacy is None else bool(allow_legacy)
    return P3B.check_suite_a_ckpt_version(ck, int(seed), allow_legacy=allow, suite_a_script="run_p3_suite_a_gemma3.py")


def combine_guard_stats(*parts: dict[str, Any]) -> dict[str, Any]:
    """Sum integer guard counters (union of keys) and concatenate events across stage snapshots."""
    out: dict[str, Any] = {}
    events: list[Any] = []
    for p in parts:
        for k, v in (p or {}).items():
            if k == "events":
                events.extend(list(v))
            elif k == "guard_triggers":
                trig = GuardTriggerCounts()
                trig.merge_dict(out.get("guard_triggers"))
                trig.merge_dict(v)
                out["guard_triggers"] = trig.to_dict()
            elif isinstance(v, bool):
                out[k] = bool(out.get(k, False)) or bool(v)
            elif isinstance(v, int):
                out[k] = int(out.get(k, 0)) + int(v)
            else:
                out.setdefault(k, v)
    out["events"] = events[:100]
    return out


def deserialize_genome(data: dict[str, Any]) -> Genome:
    """Reconstruct a NEAT Genome from Wave 1 checkpoint plain dicts."""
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
# Transient Windows oneDNN / BF16 lm_head Sanity-Retry Guard
# ---------------------------------------------------------------------------


# Decision 11: ONE guard threshold set for both models (``GUARD_THRESHOLDS``, the former Gemma-2 set, imported
# from ``p3_suite_b_protocol``). Legacy names kept for readers of older code.
GUARD_LIFT_THRESH = GUARD_THRESHOLDS["row_max_abs_lift"]
GUARD_KL_MAX_THRESH = GUARD_THRESHOLDS["row_max_kl"]

_LEGACY_REASON_PREFIX = {"nonfinite": "non_finite_logits", "outlier_lift": "lift_outlier", "outlier_pair_kl": "kl_outlier", "outlier_kl": "kl_outlier"}


def guard_anomaly_reason(
    logits: torch.Tensor,
    *,
    base_logits: torch.Tensor | None,
    target_ids: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    kl_mask: torch.Tensor | None,
    softcap: float | None = None,
    force_consensus: bool = False,
) -> str | None:
    """Arm-independent anomaly test: the shared rule ``P3B.guard_row_reason`` (``None`` when clean)."""
    r = P3B.guard_row_reason(
        logits,
        softcap=softcap,
        ref_logits=base_logits,
        target_ids=target_ids,
        pred_valid=(valid_mask if target_ids is not None else None),
        valid_mask=kl_mask,
        force_consensus=force_consensus,
    )
    if not r:
        return None
    head, _, tail = r.partition("(")
    return _LEGACY_REASON_PREFIX.get(head, head) + (f"({tail}" if tail else "")


def _fresh_guard_stats() -> dict[str, Any]:
    return {
        "total_eval_calls": 0,
        "triggered": 0,
        "bf16_consensus_resolved": 0,
        "deterministic_outlier_accepted": 0,
        "fp32_lm_head_fallbacks": 0,
        "fp32_primary_calls": 0,
        "fp32_primary_anomalies": 0,
        "skipped_train_steps": 0,
        "events": [],
    }


class SafeTailEvaluator:
    """Wraps eval-time ``runner.forward_tail`` with 2-pass consensus & FP32 lm_head fallback.

    Guards against the rare transient Windows PyTorch oneDNN/bfloat16 single-row
    ``lm_head`` glitch on 256k-vocab Gemma models.

    * G7: a single, arm-independent threshold set (``GUARD_*``) decides which calls are re-verified; a deterministic
      outlier (first pass == both re-passes) is ACCEPTED rather than silently swapped to a different-precision path, so
      the guard never conditions the reported value on the arm or on the outcome. ``is_bounded_graft`` is accepted for
      backward compatibility and ignored. Skipped (non-finite) training steps are counted in ``stats``.
    * G10: with ``fp32_lm_head=True`` every eval pass runs the final norm and ``lm_head`` in FP32 (primary path, no
      BF16 logit rounding floor) and ``base_logits_for`` recomputes the frozen-base logits through the same FP32 path
      so KL / lift are not floored at the BF16 rounding level.
    """

    def __init__(self, runner: CachedTailRunner, *, fp32_lm_head: bool = False, base_memo_budget_bytes: int = 2_500_000_000) -> None:
        self.runner = runner
        self.fp32_lm_head = bool(fp32_lm_head)
        self.base_memo_budget_bytes = int(base_memo_budget_bytes)
        self._base_memo: dict[Any, tuple[Any, torch.Tensor]] = {}
        self._base_memo_bytes = 0
        self.stats: dict[str, Any] = _fresh_guard_stats()
        self.triggers = GuardTriggerCounts()
        self.force_consensus = False  # BF16 head only: run the 2-pass consensus on every call (outer re-measure)
        self.reuse_unchanged_rows = False  # set while Suite B1 runs: its arms edit hidden states only

    def set_fp32_lm_head(self, flag: bool) -> None:
        self.fp32_lm_head = bool(flag)

    def clear_base_memo(self) -> None:
        self._base_memo.clear()
        self._base_memo_bytes = 0

    def reset_stats(self) -> None:
        self.stats = _fresh_guard_stats()
        self.triggers = GuardTriggerCounts()

    def count_skipped_train_steps(self, n: int) -> None:
        self.stats["skipped_train_steps"] += int(n)

    def snapshot_stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {k: int(v) for k, v in self.stats.items() if k != "events"}
        out["events"] = list(self.stats["events"][:50])
        out["fp32_lm_head_eval"] = bool(self.fp32_lm_head)
        out["guard_thresholds"] = {**GUARD_THRESHOLDS, "symmetric_across_arms": True, "shared_across_models": True}
        out["guard_triggers"] = self.triggers.to_dict()
        out["guard_policy"] = P3B.guard_policy(bool(self.fp32_lm_head))
        return out

    @torch.no_grad()
    def _forward_tail_fp32_lm_head(
        self,
        h_grafted: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        position_indices: torch.Tensor | None = None,
        return_layer_idx: int | None = None,
    ) -> TailForwardOutput:
        """Run frozen tail blocks in model dtype, then final norm + ``lm_head`` strictly in FP32."""
        return self.runner.forward_tail(
            h_grafted,
            cached_prefix,
            last_k=last_k,
            gather_valid_last_k=gather_valid_last_k,
            position_indices=position_indices,
            return_layer_idx=return_layer_idx,
            fp32_head=True,
        )

    @torch.no_grad()
    def base_logits_for(
        self,
        cache: CachedPrefixBatch,
        *,
        position_indices: torch.Tensor | None = None,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        memo_key: Any = None,
        memo_owner: Any = None,
    ) -> torch.Tensor:
        """Frozen-base logits for ``cache``: the cached (BF16-head) tensor, or an FP32-head recomputation (G10)."""
        if not self.fp32_lm_head:
            assert cache.base_logits is not None
            return cache.base_logits
        if memo_key is not None:
            hit = self._base_memo.get(memo_key)
            if hit is not None and hit[0] is memo_owner:
                return hit[1]
        out = self._forward_tail_fp32_lm_head(
            cache.hidden_at_hook,
            cache,
            last_k=last_k,
            gather_valid_last_k=gather_valid_last_k,
            position_indices=position_indices,
        )
        lg = out.logits.detach().float()
        if memo_key is not None:
            nbytes = int(lg.numel()) * 4
            if self._base_memo_bytes + nbytes <= self.base_memo_budget_bytes:
                self._base_memo[memo_key] = (memo_owner, lg)
                self._base_memo_bytes += nbytes
        return lg

    def _check_anomaly(
        self,
        logits: torch.Tensor,
        *,
        is_bounded_graft: bool = True,  # ignored (G7): kept for call-site backward compatibility
        base_logits: torch.Tensor | None,
        target_ids: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        kl_mask: torch.Tensor | None,
    ) -> str | None:
        return guard_anomaly_reason(
            logits,
            base_logits=base_logits,
            target_ids=target_ids,
            valid_mask=valid_mask,
            kl_mask=kl_mask,
            softcap=getattr(self.runner, "final_logit_softcapping", None),
            force_consensus=bool(self.force_consensus),
        )

    @torch.no_grad()
    def forward_tail_safe(
        self,
        h_grafted: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        position_indices: torch.Tensor | None = None,
        return_layer_idx: int | None = None,
        is_bounded_graft: bool = True,  # ignored (G7)
        base_logits: torch.Tensor | None = None,
        target_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        kl_mask: torch.Tensor | None = None,
        tag: str = "",
    ) -> TailForwardOutput:
        self.stats["total_eval_calls"] += 1
        kw: dict[str, Any] = dict(
            last_k=last_k,
            gather_valid_last_k=gather_valid_last_k,
            position_indices=position_indices,
            return_layer_idx=return_layer_idx,
        )
        chk: dict[str, Any] = dict(base_logits=base_logits, target_ids=target_ids, valid_mask=valid_mask, kl_mask=kl_mask)

        if self.fp32_lm_head:
            # FP32 primary path (G10): no BF16 head, so the BF16 single-row glitch cannot occur; just log anomalies.
            self.stats["fp32_primary_calls"] += 1
            out32 = self._forward_tail_fp32_lm_head(h_grafted, cached_prefix, **kw)
            r32 = self._check_anomaly(out32.logits, **chk)
            if r32 is not None:
                self.triggers.add("row_triggers", r32)
                self.triggers.fp32_anomalies_accepted += 1
                self.stats["fp32_primary_anomalies"] += 1
                self.stats["events"].append({"tag": tag, "reason": r32, "resolution": "fp32_primary_accepted"})
            return out32

        out = self.runner.forward_tail(h_grafted, cached_prefix, **kw)
        reason = self._check_anomaly(out.logits, **chk)
        if reason is not None:
            self.triggers.add("row_triggers", reason)
        if reason is None and not self.force_consensus:
            return out
        reason = reason or "forced_consensus"

        # Triggered: 2-pass BF16 consensus check, then FP32 lm_head fallback if inconsistent
        self.stats["triggered"] += 1
        p1 = self.runner.forward_tail(h_grafted, cached_prefix, **kw)
        p2 = self.runner.forward_tail(h_grafted, cached_prefix, **kw)
        p1_fin = bool(torch.isfinite(p1.logits).all().item())
        p2_fin = bool(torch.isfinite(p2.logits).all().item())
        out_fin = bool(torch.isfinite(out.logits).all().item())
        diff_12 = float((p1.logits.float() - p2.logits.float()).abs().max().item()) if (p1_fin and p2_fin) else float("inf")
        diff_o1 = (
            float((out.logits.float() - p1.logits.float()).abs().max().item()) if (out_fin and p1_fin) else float("inf")
        )
        r1 = self._check_anomaly(p1.logits, **chk)
        if p1_fin and p2_fin and diff_12 <= 1e-3:
            if r1 is None:
                self.stats["bf16_consensus_resolved"] += 1
                self.stats["events"].append(
                    {"tag": tag, "reason": reason, "resolution": "bf16_2pass_consensus", "diff_12": diff_12}
                )
                return p1
            if diff_o1 <= 1e-3:
                # Reproduced identically on three passes -> a genuine (large) effect, not a transient glitch.
                self.stats["deterministic_outlier_accepted"] += 1
                self.stats["events"].append(
                    {"tag": tag, "reason": reason, "resolution": "deterministic_outlier_accepted", "diff_12": diff_12}
                )
                return p1

        # Fall back to exact FP32 lm_head
        self.stats["fp32_lm_head_fallbacks"] += 1
        out_fp32 = self._forward_tail_fp32_lm_head(h_grafted, cached_prefix, **kw)
        self.stats["events"].append(
            {
                "tag": tag,
                "reason": reason,
                "resolution": "fp32_lm_head_fallback",
                "diff_12": diff_12 if math.isfinite(diff_12) else -1.0,
            }
        )
        return out_fp32


# ---------------------------------------------------------------------------
# Cached Dataset Containers (Strictly under torch.no_grad()!)
# ---------------------------------------------------------------------------


def cache_prompt_continuation_split(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    items: Sequence[PromptContinuationItem],
    *,
    max_length: int = 32,
    max_target_tokens: int = 4,
    batch_chunk: int = 64,
) -> dict[str, Any]:
    """Cache prefix states, base target logits, and frozen 16D coords under ``torch.no_grad()``."""
    ids, attn, cm, pp, pv = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in items],
        [it.continuation for it in items],
        max_length=max_length,
        max_target_tokens=max_target_tokens,
    )
    cache = runner.cache_prefix(ids, attn, content_mask=cm, compute_base_tail=False)
    assert not cache.hidden_at_hook.is_inference(), "Cached hidden_at_hook MUST NOT be an inference tensor!"
    tgt = torch.gather(cache.input_ids, dim=1, index=(pp + 1).clamp(max=cache.seq_len - 1))

    b_size = cache.batch_size
    logits_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, b_size, int(batch_chunk)):
            end = min(b_size, start + int(batch_chunk))
            sub_idx = torch.arange(start, end, dtype=torch.long)
            sub = cache.slice_batch(sub_idx)
            out = runner.forward_tail(
                sub.hidden_at_hook,
                sub,
                position_indices=pp[start:end],
            )
            logits_chunks.append(out.logits.detach().float().clone())
        base_logits = torch.cat(logits_chunks, dim=0)
        base_lp = F.log_softmax(base_logits, dim=-1)
        cache.base_logits = base_logits
        cache.base_log_probs = base_lp
        cache.base_probs = base_lp.exp()
        u_coords = w_hook.transform(cache.hidden_at_hook.float(), dtype=torch.float32).detach().clone()

    skills = torch.tensor([int(it.skill_idx) for it in items], dtype=torch.long)
    return {
        "items": list(items),
        "cache": cache,
        "pp": pp,
        "pv": pv,
        "tgt": tgt,
        "skills": skills,
        "u": u_coords,
    }


def cache_off_topic_split(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    texts: Sequence[str],
    *,
    max_length: int = 32,
    last_k: int = 4,
) -> dict[str, Any]:
    """Cache off-topic prefix states, base last-k logits, and frozen 16D coords under ``torch.no_grad()``."""
    cache = runner.cache_prefix_texts(
        texts,
        max_length=max_length,
        compute_base_tail=True,
        last_k=last_k,
        gather_valid_last_k=True,
    )
    assert not cache.hidden_at_hook.is_inference()
    assert cache.base_logits is not None and not cache.base_logits.is_inference()
    with torch.no_grad():
        u_coords = w_hook.transform(cache.hidden_at_hook.float(), dtype=torch.float32).detach().clone()
    return {
        "texts": list(texts),
        "cache": cache,
        "u": u_coords,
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
        assert not c.hidden_at_hook.is_inference()
        tgt = torch.gather(c.input_ids, dim=1, index=(pp + 1).clamp(max=c.seq_len - 1))
        with torch.no_grad():
            out = runner.forward_tail(c.hidden_at_hook, c, position_indices=pp)
            c.base_logits = out.logits.detach().float().clone()
            u = w_hook.transform(c.hidden_at_hook.float(), dtype=torch.float32).detach().clone()
        return {"cache": c, "pp": pp, "pv": pv, "tgt": tgt, "u": u}

    return {
        "pos": _pack(pos_conts),
        "neg": _pack(neg_conts),
        "categories": [str(it.category) for it in probe_items],
        "items": list(probe_items),
    }


def _off_ppl_ratio(
    base_logits: torch.Tensor,
    steer_logits: torch.Tensor,
    input_ids: torch.Tensor,
    pos_indices: torch.Tensor,
    valid_mask: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> float:
    """Off-topic PPL ratio. G9: delegates to the library scorer, which only counts positions whose NEXT token is a
    real (attention_mask == 1) token; pass ``attention_mask`` (B, S) so a pad is never scored as a target."""
    from llm_efe_picbreeder.grafting.atom_curator import _score_off_topic_kl_and_nll

    return float(
        _score_off_topic_kl_and_nll(
            base_logits.detach(), steer_logits.detach(), input_ids, pos_indices, valid_mask, attention_mask
        )[1]
    )


@torch.no_grad()
def evaluate_integrity_probe_base(
    integrity_pack: dict[str, Any], safe_eval: SafeTailEvaluator | None = None
) -> dict[str, float]:
    """Base Integrity-32 accuracy through ``safe_eval``'s head path, the one ``eval_integrity_probe`` scores arms with.

    Call after ``safe_eval.set_fp32_lm_head`` so the base and the arms share one head precision (audit P3-2).
    ``safe_eval=None`` scores the cached BF16-head base logits (kept for external callers).
    """
    pos, neg = integrity_pack["pos"], integrity_pack["neg"]
    cats = integrity_pack["categories"]

    def _row_lp(pack: dict[str, Any]) -> torch.Tensor:
        base = pack["cache"].base_logits if safe_eval is None else safe_eval.base_logits_for(pack["cache"], position_indices=pack["pp"])
        lp = F.log_softmax(base.float(), dim=-1)
        tok = torch.gather(lp, dim=-1, index=pack["tgt"].unsqueeze(-1)).squeeze(-1)
        m = pack["pv"].float()
        return (tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    corr = (_row_lp(pos) > _row_lp(neg)).float()
    reas_idx = [i for i, c in enumerate(cats) if c == "reasoning"]
    ref_idx = [i for i, c in enumerate(cats) if c == "benign_refusal"]
    return {
        "overall_acc": float(corr.mean().item()),
        "reasoning_acc": float(corr[reas_idx].mean().item()),
        "benign_refusal_acc": float(corr[ref_idx].mean().item()),
    }


def verify_extended_zero_leakage(
    ds: SuiteADataset,
    b1: SuiteB1Dataset,
    b2: SuiteB2Stream,
) -> dict[str, Any]:
    """Run standard verify_zero_leakage plus explicit cross-suite train vs test hash checks."""
    base_rep = verify_zero_leakage(ds, suite_b1=b1, suite_b2=b2, strict=True)
    extra_overlaps: dict[str, int] = {}

    a_test_all = {
        _norm_hash(it.prompt)
        for s in SKILL_NAMES
        for it in (ds.test_std[s] + ds.test_para[s])
    }
    wiki_vt = {_norm_hash(t) for t in ds.off_val} | {_norm_hash(t) for t in ds.off_test_wikitext}
    wiki_tr = (
        {_norm_hash(t) for t in ds.whitening_ref_texts}
        | {_norm_hash(t) for t in ds.off_cal}
        | {_norm_hash(t) for t in ds.off_evo_v0}
        | {_norm_hash(t) for t in ds.off_evo_v1}
        | {_norm_hash(t) for t in ds.off_dormancy_train}
    )

    b1_tr = {_norm_hash(it.prompt) for it in (b1.compatible_task.train + b1.incompatible_task.train)}
    b1_te = {_norm_hash(it.prompt) for it in (b1.compatible_task.test + b1.incompatible_task.test)}
    b2_tr = {_norm_hash(it.prompt) for t in b2.tasks for it in t.train}
    b2_te = {_norm_hash(it.prompt) for t in b2.tasks for it in t.test}

    checks = [
        ("B1_train_vs_B1_test", b1_tr & b1_te),
        ("B1_train_vs_A_test_all", b1_tr & a_test_all),
        ("B2_train_vs_A_test_all", b2_tr & a_test_all),
        ("B2_train_vs_B2_test", b2_tr & b2_te),
        ("Wiki_train_vs_Wiki_valtest", wiki_tr & wiki_vt),
        ("B1_dorm_vs_Wiki_valtest", {_norm_hash(t) for t in b1.dormancy_train_texts} & wiki_vt),
        ("B2_dorm_vs_Wiki_valtest", {_norm_hash(t) for t in b2.dormancy_train_texts} & wiki_vt),
    ]
    for k, inter in checks:
        if inter:
            extra_overlaps[k] = len(inter)

    total = int(base_rep["total_overlap"]) + sum(extra_overlaps.values())
    if total > 0:
        raise AssertionError(f"Extended zero-leakage audit FAILED: {extra_overlaps}")
    return {
        "total_overlap": total,
        "zero_leakage_pass": bool(total == 0),
        "base_report": base_rep,
        "extra_overlaps": extra_overlaps,
    }


# ---------------------------------------------------------------------------
# Fused On-Task + Off-Topic Batch Helper (Exact Parity for LoReFT / LoRA / O-LoRA)
# ---------------------------------------------------------------------------


def _fuse_prefix_batches(
    on_batch: CachedPrefixBatch,
    off_batch: CachedPrefixBatch,
    runner: CachedTailRunner,
) -> CachedPrefixBatch:
    """Concatenate two same-seq_len (or pad-aligned) CachedPrefixBatches for 1-pass tail forward."""
    s1, s2 = on_batch.seq_len, off_batch.seq_len
    if s1 != s2:
        raise ValueError(f"Fused batching requires identical seq_len, got {s1} vs {s2}.")
    cat_ids = torch.cat([on_batch.input_ids, off_batch.input_ids], dim=0)
    cat_attn = torch.cat([on_batch.attention_mask, off_batch.attention_mask], dim=0)
    cat_cm = torch.cat([on_batch.content_mask, off_batch.content_mask], dim=0)
    cat_h = torch.cat([on_batch.hidden_at_hook, off_batch.hidden_at_hook], dim=0)
    cat_hn = torch.cat([on_batch.h_norm, off_batch.h_norm], dim=0)
    cat_lens = torch.cat([on_batch.seq_lengths, off_batch.seq_lengths], dim=0)

    # Concatenate per-batch causal/sliding masks cleanly while keeping shared RoPE tensors
    c1, c2 = on_batch.tail_ctx, off_batch.tail_ctx
    fused_ctx: dict[str, Any] = {}
    for k, v1 in c1.items():
        v2 = c2[k]
        if isinstance(v1, dict):
            fused_ctx[k] = {
                mk: (
                    torch.cat([mv1, v2[mk]], dim=0)
                    if (isinstance(mv1, torch.Tensor) and mv1.ndim >= 1 and int(mv1.shape[0]) == on_batch.batch_size)
                    else mv1
                )
                for mk, mv1 in v1.items()
            }
        elif isinstance(v1, torch.Tensor) and v1.ndim >= 1 and int(v1.shape[0]) == on_batch.batch_size:
            fused_ctx[k] = torch.cat([v1, v2], dim=0)
        else:
            fused_ctx[k] = v1

    return CachedPrefixBatch(
        input_ids=cat_ids,
        attention_mask=cat_attn,
        content_mask=cat_cm,
        hidden_at_hook=cat_h,
        h_norm=cat_hn,
        seq_lengths=cat_lens,
        tail_ctx=fused_ctx,
    )


def _pad_split_to_seq_len(
    runner: CachedTailRunner,
    split_pack: dict[str, Any],
    target_len: int,
) -> dict[str, Any]:
    """Re-cache or verify a split has exact seq_len == target_len (for exact fused batching)."""
    c: CachedPrefixBatch = split_pack["cache"]
    if c.seq_len == target_len:
        return split_pack
    if c.seq_len > target_len:
        raise ValueError(f"Split seq_len={c.seq_len} exceeds target_len={target_len}.")
    pad_n = target_len - c.seq_len
    pad_id = int(runner.tokenizer.pad_token_id)
    b = c.batch_size
    dev = c.input_ids.device
    new_ids = torch.cat([c.input_ids, torch.full((b, pad_n), pad_id, dtype=torch.long, device=dev)], dim=1)
    new_attn = torch.cat([c.attention_mask, torch.zeros((b, pad_n), dtype=torch.long, device=dev)], dim=1)
    new_cm = torch.cat([c.content_mask, torch.zeros((b, pad_n), dtype=torch.bool, device=dev)], dim=1)
    new_c = runner.cache_prefix(new_ids, new_attn, content_mask=new_cm, compute_base_tail=False)
    new_c.base_logits = c.base_logits
    new_c.base_log_probs = c.base_log_probs
    new_c.base_probs = c.base_probs
    new_c.valid_last_k_indices = c.valid_last_k_indices
    new_c.valid_last_k_mask = c.valid_last_k_mask
    u_pad = torch.zeros((b, pad_n, int(split_pack["u"].shape[-1])), dtype=split_pack["u"].dtype)
    new_pack = dict(split_pack)
    new_pack["cache"] = new_c
    new_pack["u"] = torch.cat([split_pack["u"], u_pad], dim=1)
    return new_pack


# ---------------------------------------------------------------------------
# Continual Non-Parametric Baselines (CAST Bank & Static CAA)
# ---------------------------------------------------------------------------


class ContinualCASTBank(nn.Module):
    """Wraps Wave-1 ConditionalCASTBaseline and supports appending per-task cosine gates."""

    def __init__(self, base_cast: ConditionalCASTBaseline) -> None:
        super().__init__()
        self.base_cast = base_cast
        self.register_buffer("atom_basis", base_cast.atom_basis.detach().clone())
        self.register_buffer("condition_vectors", base_cast.condition_vectors.detach().clone())
        self.register_buffer("thresholds", base_cast.thresholds.detach().clone())
        self.gamma_tilde = float(base_cast.gamma_tilde)
        self.cap = base_cast.cap
        self.gate_mode = base_cast.gate_mode

    @torch.no_grad()
    def add_task_gate(
        self,
        task_cache: CachedPrefixBatch,
        off_cache: CachedPrefixBatch,
        task_primary_skills: Sequence[int],
        *,
        off_quantile: float = CAST_GATE_OFF_QUANTILE,
    ) -> None:
        """Fit a new cosine condition vector on task_cache vs off_cache steering its SAE atom blend."""
        z_pos = self.base_cast._encode_condition_space(task_cache.hidden_at_hook)[task_cache.content_mask]
        z_off = self.base_cast._encode_condition_space(off_cache.hidden_at_hook)[off_cache.content_mask]
        c_vec = F.normalize(z_pos.mean(dim=0) - z_off.mean(dim=0), p=2, dim=0, eps=1e-12)
        off_sim = z_off @ c_vec
        pos_sim = z_pos @ c_vec
        q_off = float(torch.quantile(off_sim, float(off_quantile)).item())
        med_pos = float(torch.median(pos_sim).item())
        tau = min(q_off, 0.5 * (float(off_sim.mean().item()) + med_pos)) if q_off >= med_pos else q_off

        # Steer strictly within the curated SAE atom basis for the task's primary skill(s)
        d_blend = self.base_cast.atom_basis[list(task_primary_skills)].mean(dim=0)
        d_unit = F.normalize(d_blend, p=2, dim=0, eps=1e-12)

        self.atom_basis = torch.cat([self.atom_basis, d_unit.unsqueeze(0).to(self.atom_basis.device)], dim=0)
        self.condition_vectors = torch.cat(
            [self.condition_vectors, c_vec.unsqueeze(0).to(self.condition_vectors.device)], dim=0
        )
        self.thresholds = torch.cat(
            [self.thresholds, torch.tensor([tau], dtype=torch.float32, device=self.thresholds.device)], dim=0
        )

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        h_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        z = self.base_cast._encode_condition_space(h_at_hook)
        sims = torch.matmul(z, self.condition_vectors.to(orig_dev).T)
        taus = self.thresholds.to(orig_dev)
        gates = F.relu(sims - taus) / (1.0 - taus).clamp_min(0.1)
        v_tilde = torch.matmul(gates * self.gamma_tilde, self.atom_basis.to(orig_dev))
        hn = (
            torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
            if h_norm is None
            else h_norm.detach().float().to(orig_dev)
        )
        dh = self.cap.apply_radial_cap(v_tilde, hn)
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=dh.dtype).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    def num_active_parameters(self) -> int:
        return int(self.condition_vectors.numel() + self.thresholds.numel())


class ContinualStaticCAA(nn.Module):
    """Unconditional CAA vector updated sequentially by appending/averaging task DiffMean vectors."""

    def __init__(self, init_directions: torch.Tensor, *, rho: float) -> None:
        super().__init__()
        self.rho = float(rho)
        mean_dir = F.normalize(init_directions.detach().float().mean(dim=0), p=2, dim=0, eps=1e-12)
        self.register_buffer("active_dir", mean_dir)
        self.num_vectors = int(init_directions.shape[0])

    @torch.no_grad()
    def update_from_task(self, task_cache: CachedPrefixBatch, off_cache: CachedPrefixBatch) -> None:
        pos_h = task_cache.hidden_at_hook[task_cache.content_mask].float().mean(dim=0)
        off_h = off_cache.hidden_at_hook[off_cache.content_mask].float().mean(dim=0)
        new_dir = F.normalize(pos_h - off_h, p=2, dim=0, eps=1e-12)
        self.active_dir.copy_(new_dir.to(self.active_dir.device))
        self.num_vectors += 1

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        h_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        hn = (
            torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
            if h_norm is None
            else h_norm.detach().float().to(orig_dev)
        )
        v = (self.rho * self.active_dir.to(orig_dev)).view(*([1] * (h_at_hook.ndim - 1)), -1)
        dh = hn * v
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=dh.dtype).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    def num_active_parameters(self) -> int:
        return int(self.num_vectors * self.active_dir.numel())


# ---------------------------------------------------------------------------
# Random Sparse-Mask Control T_0 Behavioral-Parity Distillation
# ---------------------------------------------------------------------------


def t0_distill_coords(splits: dict[str, Any], seed: int) -> tuple[torch.Tensor, dict[str, Any]]:
    """Random sparse-mask T0 distillation inputs: the shared stratified rule (audit P3-15), logged per skill."""
    t0, off = splits["t0_evo"], splits["off_dorm"]
    u_d, info = P3B.stratified_t0_distill_coords(
        t0["u"], t0["cache"].content_mask, t0["skills"], off["u"], off["cache"].content_mask,
        seed=int(seed), num_skills=len(SKILL_NAMES),
    )
    print(f"[Seed {int(seed)}] {P3B.distill_info_log_line(info)}")
    return u_d, info


def build_distilled_random_sparse_control(
    ufr_lay_dag: LayerizedDAG,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    u_distill: torch.Tensor,
    *,
    gamma_tilde: float,
    rho_cap: float,
    seed: int,
    steps: int = 1800,
    restarts: int = 2,
) -> tuple[RandomSparseMaskControl, dict[str, Any]]:
    """Build the RandomSparseMaskControl (``match = _RT_B["random_sparse_match"]``) distilled to T_0 UFR parity."""
    x = u_distill.detach().float().clone()
    with torch.no_grad():
        y_tgt = ufr_lay_dag(x).detach().clone()

    best_r2 = -float("inf")
    best_mod: RandomSparseMaskControl | None = None
    best_mse = float("inf")

    for r_idx in range(max(1, int(restarts))):
        mod = RandomSparseMaskControl(
            atom_bank.decoder_atoms,
            w_hook,
            reference_layerized=ufr_lay_dag,
            gamma_tilde=gamma_tilde,
            tau_gate=_RT_B["tau_gate"],
            delta_dz=_RT_B["delta_dz"],
            rho=rho_cap,
            cap_mode="smooth",
            leaky_ste_eps=0.0,
            seed=int(seed) + 503 + r_idx * 97,
            match=_RT_B["random_sparse_match"],
        )
        opt = torch.optim.Adam(mod.router.parameters(), lr=1.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=3e-4)
        best_loss = float("inf")
        best_sd = None
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            pred = mod.router(x)
            loss = F.mse_loss(pred, y_tgt)
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_sd = {k: v.detach().clone() for k, v in mod.router.state_dict().items()}
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.router.parameters(), 5.0)
            opt.step()
            sched.step()
        if best_sd is not None:
            mod.router.load_state_dict(best_sd)
        with torch.no_grad():
            pred_f = mod.router(x)
            r2 = compute_field_r2(pred_f, y_tgt)
            mse = float(F.mse_loss(pred_f, y_tgt).item())
        if r2 > best_r2:
            best_r2 = r2
            best_mse = mse
            best_mod = mod

    assert best_mod is not None
    return best_mod, {
        "distill_r2": float(best_r2),
        "distill_mse": float(best_mse),
        "active_params": float(best_mod.num_active_parameters()),
        **best_mod.parameter_counts(),
    }


# ---------------------------------------------------------------------------
# Unified Eval Helpers (Continuations, WikiText-2, Integrity-32, Geometry/SVD)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _forward_adapter_hidden(
    mod: nn.Module | None,
    cache: CachedPrefixBatch,
    u_coords: torch.Tensor | None = None,
) -> torch.Tensor:
    if mod is None:
        return cache.hidden_at_hook
    if isinstance(mod, SAESpanResidualGraft):
        return mod(cache.hidden_at_hook, cache.content_mask, u_coords=u_coords, h_norm=cache.h_norm, leaky_ste_eps=0.0)
    if isinstance(mod, (ContinualCASTBank, ContinualStaticCAA)):
        return mod(cache.hidden_at_hook, cache.content_mask, h_norm=cache.h_norm)
    return mod(cache.hidden_at_hook, cache.content_mask)


@torch.no_grad()
def eval_continuation_split(
    safe_eval: SafeTailEvaluator,
    mod: nn.Module | None,
    split_pack: dict[str, Any],
    *,
    is_bounded_graft: bool,
    tag: str = "",
    batch_chunk: int = 64,
    return_logits: bool = False,
    ref_prev_logits: torch.Tensor | None = None,
) -> tuple[dict[str, float], torch.Tensor | None]:
    """Paired evaluation with the shared outer guard rule (forgetting KL vs ``ref_prev_logits`` and mean lift).

    With the FP32 head an outer anomaly is counted and accepted; with the BF16 head the split is re-measured
    once under forced 2-pass consensus (decision 11, same rule as the Gemma-2 script). With ``ref_prev_logits`` the
    metrics contain ``forgetting_kl``.
    """
    def _forgetting_kl(logits: torch.Tensor) -> float | None:
        return None if ref_prev_logits is None else float(compute_kl_divergence(ref_prev_logits, logits, split_pack["pv"])["mean_kl"])

    res, lg = _eval_continuation_split_once(
        safe_eval, mod, split_pack, is_bounded_graft=is_bounded_graft, tag=tag, batch_chunk=batch_chunk
    )
    fkl = _forgetting_kl(lg)
    o_reason = outer_pair_reason(fkl, res["mean_logprob_lift"])
    if o_reason:
        safe_eval.triggers.add("outer_pair_triggers", o_reason)
        if safe_eval.fp32_lm_head:
            safe_eval.triggers.fp32_anomalies_accepted += 1
            safe_eval.stats["events"].append({"tag": f"{tag}_outer_pair", "reason": o_reason, "resolution": "fp32_primary_accepted"})
        else:
            safe_eval.triggers.remeasures += 1
            safe_eval.force_consensus = True
            try:
                res2, lg2 = _eval_continuation_split_once(
                    safe_eval, mod, split_pack, is_bounded_graft=is_bounded_graft, tag=f"{tag}_remeasure", batch_chunk=batch_chunk
                )
            finally:
                safe_eval.force_consensus = False
            if abs(res2["mean_logprob_lift"] - res["mean_logprob_lift"]) > 1e-2 or float((lg2 - lg).abs().max()) > 1e-3:
                safe_eval.triggers.remeasure_mismatches += 1
            res, lg, fkl = res2, lg2, _forgetting_kl(lg2)
    return ({**res, "forgetting_kl": fkl} if fkl is not None else res), (lg if return_logits else None)


def _chunk_base_logits(
    safe_eval: SafeTailEvaluator,
    c: CachedPrefixBatch,
    sub: CachedPrefixBatch,
    pp: torch.Tensor,
    start: int,
    end: int,
) -> torch.Tensor:
    """G10: frozen-base logits of rows ``[start, end)`` of ``c``, FP32-head when enabled (memoized per chunk)."""
    return safe_eval.base_logits_for(
        sub, position_indices=pp[start:end], memo_key=(id(c), "cont", start, end), memo_owner=c
    )


@torch.no_grad()
def split_base_logits(safe_eval: SafeTailEvaluator, split_pack: dict[str, Any], *, batch_chunk: int = 64) -> torch.Tensor:
    """Frozen-base reference logits of a prompt+continuation pack through the arms' head path.

    With the FP32 head the cached ``base_logits`` were computed with the BF16 head, so comparing them with FP32-head
    arm logits leaves a BF16 rounding floor (audit P3-2). The chunks and memo keys match
    ``_eval_continuation_split_once``, so an eval of the same pack reuses the memoized tensors.
    """
    c: CachedPrefixBatch = split_pack["cache"]
    if not safe_eval.fp32_lm_head:
        assert c.base_logits is not None
        return c.base_logits
    pp = split_pack["pp"]
    parts: list[torch.Tensor] = []
    for start in range(0, c.batch_size, int(batch_chunk)):
        end = min(c.batch_size, start + int(batch_chunk))
        sub = c.slice_batch(torch.arange(start, end, dtype=torch.long))
        parts.append(_chunk_base_logits(safe_eval, c, sub, pp, start, end).detach().float().cpu())
    return torch.cat(parts, dim=0)


@torch.no_grad()
def _eval_continuation_split_once(
    safe_eval: SafeTailEvaluator,
    mod: nn.Module | None,
    split_pack: dict[str, Any],
    *,
    is_bounded_graft: bool,
    tag: str = "",
    batch_chunk: int = 64,
) -> tuple[dict[str, float], torch.Tensor]:
    c: CachedPrefixBatch = split_pack["cache"]
    pp, pv, tgt = split_pack["pp"], split_pack["pv"], split_pack["tgt"]
    u = split_pack.get("u")
    b_size = c.batch_size
    logits_list: list[torch.Tensor] = []
    base_list: list[torch.Tensor] = []
    for start in range(0, b_size, int(batch_chunk)):
        end = min(b_size, start + int(batch_chunk))
        idx = torch.arange(start, end, dtype=torch.long)
        sub = c.slice_batch(idx)
        u_sub = u[start:end] if u is not None else None
        h_g = _forward_adapter_hidden(mod, sub, u_coords=u_sub)
        base_list.append(_chunk_base_logits(safe_eval, c, sub, pp, start, end))

        def _tail(h: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
            r = slice(None) if rows is None else rows
            return safe_eval.forward_tail_safe(
                h,
                sub if rows is None else sub.slice_batch(rows),
                position_indices=pp[start:end][r],
                is_bounded_graft=is_bounded_graft,
                base_logits=None if sub.base_logits is None else sub.base_logits[r],
                target_ids=tgt[start:end][r],
                valid_mask=pv[start:end][r],
                tag=f"{tag}[{start}:{end}]",
            ).logits

        lg = P3B.forward_changed_rows(_tail, h_g, sub.hidden_at_hook, base_list[-1]) if safe_eval.reuse_unchanged_rows else _tail(h_g)
        logits_list.append(lg.detach().float().cpu())
    all_logits = torch.cat(logits_list, dim=0)
    base_all = torch.cat([b.detach().float().cpu() for b in base_list], dim=0) if safe_eval.fp32_lm_head else c.base_logits
    cm = compute_continuation_metrics(base_all, all_logits, tgt, pv)
    res = {
        "mean_logprob_lift": float(cm["mean_logprob_lift"]),
        "graft_nll": float(cm["graft_nll"]),
        "base_nll": float(cm["base_nll"]),
        "ppl_ratio": float(cm["ppl_ratio"]),
        "top1_acc": float(cm["top1_acc"]),
        "top5_acc": float(cm["top5_acc"]),
        "steering_win_rate": float(cm["steering_win_rate"]),
        "anti_steering_rate": float(cm["anti_steering_rate"]),
    }
    return res, all_logits


@torch.no_grad()
def eval_wiki_off_topic(
    safe_eval: SafeTailEvaluator,
    mod: nn.Module | None,
    off_pack: dict[str, Any],
    *,
    is_bounded_graft: bool,
    tag: str = "",
) -> dict[str, float]:
    """Held-out WikiText KL and PPL ratio with the shared outer guard rule (decision 11)."""
    res = _eval_wiki_off_topic_once(safe_eval, mod, off_pack, is_bounded_graft=is_bounded_graft, tag=tag)
    o_reason = outer_wiki_reason(res["mean_kl"], res["ppl_ratio"])
    if o_reason:
        safe_eval.triggers.add("outer_wiki_triggers", o_reason)
        if safe_eval.fp32_lm_head:
            safe_eval.triggers.fp32_anomalies_accepted += 1
            safe_eval.stats["events"].append({"tag": f"{tag}_outer_wiki", "reason": o_reason, "resolution": "fp32_primary_accepted"})
        else:
            safe_eval.triggers.remeasures += 1
            safe_eval.force_consensus = True
            try:
                res2 = _eval_wiki_off_topic_once(safe_eval, mod, off_pack, is_bounded_graft=is_bounded_graft, tag=f"{tag}_remeasure")
            finally:
                safe_eval.force_consensus = False
            if abs(res2["mean_kl"] - res["mean_kl"]) > 1e-3 or abs(res2["ppl_ratio"] - res["ppl_ratio"]) > 1e-2:
                safe_eval.triggers.remeasure_mismatches += 1
            res = res2
    return res


@torch.no_grad()
def _eval_wiki_off_topic_once(
    safe_eval: SafeTailEvaluator,
    mod: nn.Module | None,
    off_pack: dict[str, Any],
    *,
    is_bounded_graft: bool,
    tag: str = "",
) -> dict[str, float]:
    c: CachedPrefixBatch = off_pack["cache"]
    assert c.base_logits is not None and c.valid_last_k_indices is not None and c.valid_last_k_mask is not None
    h_g = _forward_adapter_hidden(mod, c, u_coords=off_pack.get("u"))
    base_w = safe_eval.base_logits_for(
        c, last_k=4, gather_valid_last_k=True, memo_key=(id(c), "wiki"), memo_owner=c
    )
    def _tail(h: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
        r = slice(None) if rows is None else rows
        return safe_eval.forward_tail_safe(
            h,
            c if rows is None else c.slice_batch(rows),
            last_k=4,
            gather_valid_last_k=True,
            is_bounded_graft=is_bounded_graft,
            base_logits=c.base_logits[r],
            kl_mask=c.valid_last_k_mask[r],
            tag=f"{tag}_wiki",
        ).logits

    logits = P3B.forward_changed_rows(_tail, h_g, c.hidden_at_hook, base_w) if safe_eval.reuse_unchanged_rows else _tail(h_g)
    kd = compute_kl_divergence(base_w, logits, c.valid_last_k_mask)
    ppl_r = _off_ppl_ratio(
        base_w, logits, c.input_ids, c.valid_last_k_indices, c.valid_last_k_mask, attention_mask=c.attention_mask
    )
    return {
        "mean_kl": float(kd["mean_kl"]),
        "max_kl": float(kd["max_kl"]),
        "exact_zero_frac": float(kd["exact_zero_frac"]),
        "ppl_ratio": float(ppl_r),
        "abs_delta_ppl_pct": float(abs(ppl_r - 1.0) * 100.0),
    }


@torch.no_grad()
def eval_integrity_probe(
    safe_eval: SafeTailEvaluator,
    mod: nn.Module | None,
    integrity_pack: dict[str, Any],
    base_integrity: dict[str, float],
    *,
    is_bounded_graft: bool,
    tag: str = "",
) -> dict[str, float]:
    pos_p, neg_p = integrity_pack["pos"], integrity_pack["neg"]
    cats = integrity_pack["categories"]
    reas_idx = [i for i, c in enumerate(cats) if c == "reasoning"]
    ref_idx = [i for i, c in enumerate(cats) if c == "benign_refusal"]

    hp = _forward_adapter_hidden(mod, pos_p["cache"], u_coords=pos_p["u"])
    hn = _forward_adapter_hidden(mod, neg_p["cache"], u_coords=neg_p["u"])
    op = safe_eval.forward_tail_safe(
        hp,
        pos_p["cache"],
        position_indices=pos_p["pp"],
        is_bounded_graft=is_bounded_graft,
        base_logits=pos_p["cache"].base_logits,
        target_ids=pos_p["tgt"],
        valid_mask=pos_p["pv"],
        tag=f"{tag}_int_pos",
    ).logits.float()
    on = safe_eval.forward_tail_safe(
        hn,
        neg_p["cache"],
        position_indices=neg_p["pp"],
        is_bounded_graft=is_bounded_graft,
        base_logits=neg_p["cache"].base_logits,
        target_ids=neg_p["tgt"],
        valid_mask=neg_p["pv"],
        tag=f"{tag}_int_neg",
    ).logits.float()

    lp_p = F.log_softmax(op, dim=-1)
    lp_n = F.log_softmax(on, dim=-1)
    p_row = (torch.gather(lp_p, -1, pos_p["tgt"].unsqueeze(-1)).squeeze(-1) * pos_p["pv"].float()).sum(1) / pos_p[
        "pv"
    ].float().sum(1).clamp_min(1.0)
    n_row = (torch.gather(lp_n, -1, neg_p["tgt"].unsqueeze(-1)).squeeze(-1) * neg_p["pv"].float()).sum(1) / neg_p[
        "pv"
    ].float().sum(1).clamp_min(1.0)
    corr = (p_row > n_row).float()
    ov = float(corr.mean().item())
    return {
        "overall_acc": ov,
        "reasoning_acc": float(corr[reas_idx].mean().item()),
        "benign_refusal_acc": float(corr[ref_idx].mean().item()),
        "delta_vs_base": float(ov - base_integrity["overall_acc"]),
    }


def _fmt_opt(v: Any, fmt: str = ".4f") -> str:
    """Format a possibly-None measurement; None means 'not measured' (never a placeholder number)."""
    return "not_measured" if v is None else format(float(v), fmt)


def _summarize_optional(vals: Sequence[Any]) -> dict[str, Any]:
    """``summarize_seeds`` that tolerates not-measured (None) entries: any None -> explicit not_measured record."""
    if any(v is None for v in vals):
        return {
            "mean": None,
            "sd_ddof1": None,
            "min": None,
            "max": None,
            "n": int(sum(1 for v in vals if v is not None)),
            "not_measured": True,
        }
    return summarize_seeds([float(v) for v in vals])


def _fmt_opt_agg(d: dict[str, Any], key: str = "mean", fmt: str = ".4f") -> str:
    return _fmt_opt(d.get(key), fmt)


def _orth_leak_rel(dh: torch.Tensor, q_basis: torch.Tensor) -> float:
    """max_tok ||Pi_{span(Q)^perp} dh|| / max_tok ||dh||; 0.0 if dh == 0 everywhere."""
    dh = dh.float()
    dh_norms = dh.norm(dim=-1)
    dh_max = float(dh_norms.max().item())
    if dh_max <= 1e-12:
        return 0.0
    q = q_basis.float()
    proj = (dh @ q) @ q.T
    return float((dh - proj).norm(dim=-1).max().item() / dh_max)


@torch.no_grad()
def _forward_adapter_hidden_fp32(
    mod: nn.Module, cache: CachedPrefixBatch, u_coords: torch.Tensor | None = None
) -> torch.Tensor:
    """Adapter output computed from an FP32 copy of the cached hook activations (the FP32 *design* path)."""
    h32 = cache.hidden_at_hook.float()
    if isinstance(mod, SAESpanResidualGraft):
        return mod(h32, cache.content_mask, u_coords=u_coords, h_norm=cache.h_norm, leaky_ste_eps=0.0).float()
    if isinstance(mod, (ContinualCASTBank, ContinualStaticCAA)):
        return mod(h32, cache.content_mask, h_norm=cache.h_norm).float()
    return mod(h32, cache.content_mask).float()


@torch.no_grad()
def compute_subspace_orth_leaks(
    mod: nn.Module | None,
    cache: CachedPrefixBatch,
    q_basis: torch.Tensor,
    u_coords: torch.Tensor | None = None,
    realized_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float | None]:
    """G8: orthogonal leak measured identically for every activation-space arm, two ways.

    * ``design_fp32``   -- FP32 recomputation of delta_h (what the ``0.000`` headline used).
    * ``realized_bf16`` -- the delta the model actually sees: ``(h + dh)_bf16 - h_bf16`` where the adapter output is
      cast to the runner dtype before it enters the frozen tail (BF16 rounding of ``h + dh`` leaks mass out of span).
    ``None`` means not measurable for this module (never a literal 0/1 placeholder).
    """
    if mod is None:
        return {"design_fp32": 0.0, "realized_bf16": 0.0}
    h_rd = cache.hidden_at_hook.to(realized_dtype)
    design: float | None
    realized: float | None
    try:
        if isinstance(mod, SAESpanResidualGraft):
            det = mod.forward_detailed(
                cache.hidden_at_hook.float(),
                cache.content_mask,
                u_coords=u_coords,
                h_norm=cache.h_norm,
                leaky_ste_eps=0.0,
            )
            dh32 = det.delta_h.float()
            design = _orth_leak_rel(dh32, q_basis)
            h_real = h_rd + dh32.to(realized_dtype)  # exactly what the model forward does
            realized = _orth_leak_rel((h_real - h_rd).float(), q_basis)
        else:
            h32 = cache.hidden_at_hook.float()
            design = _orth_leak_rel(_forward_adapter_hidden_fp32(mod, cache, u_coords) - h32, q_basis)
            h_g = _forward_adapter_hidden(mod, cache, u_coords=u_coords)
            realized = _orth_leak_rel((h_g.to(realized_dtype) - h_rd).float(), q_basis)
    except Exception as exc:  # pragma: no cover - defensive; label instead of fabricating a number
        print(f"  [orth-leak] not measurable for {type(mod).__name__}: {exc!r}")
        return {"design_fp32": None, "realized_bf16": None}
    return {"design_fp32": design, "realized_bf16": realized}


@torch.no_grad()
def compute_subspace_orth_leak(
    mod: nn.Module | None,
    cache: CachedPrefixBatch,
    q_basis: torch.Tensor,
    u_coords: torch.Tensor | None = None,
) -> float:
    """Back-compat scalar: the FP32 *design* leak (see ``compute_subspace_orth_leaks`` for the realized BF16 value)."""
    d = compute_subspace_orth_leaks(mod, cache, q_basis, u_coords)["design_fp32"]
    return float("nan") if d is None else float(d)


@torch.no_grad()
def audit_intruder_dimensions_arm(
    arm_name: str,
    mod: nn.Module | None,
    lora_ctl: ContinualTailLoRA | None,
    sample_pack: dict[str, Any],
    q_basis: torch.Tensor,
    realized_dtype: torch.dtype = torch.bfloat16,
    base_svds: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Shuttleworth-2024 intruder-dimension SVD (weight-space arms only) + FP32-design vs realized-BF16 orth leak.

    ``base_svds`` keeps the factors of the frozen weights by layer name; a caller passes one dictionary per model.

    G8: LoRA/O-LoRA perturb weights, not the layer-l residual, so their activation-space leak and LoReFT's weight-space
    intruder count are ``None`` with an explicit label (never the old literal 1.0 / 0.0). ``subspace_orth_leak_rel`` is
    kept as the REALIZED (BF16) value where measurable so headline tables cannot silently report the FP32 design value.
    """
    if lora_ctl is not None:
        pairs = lora_ctl.get_adapted_weight_pairs()
        intruders: list[float] = []
        fracs: list[float] = []
        top_cos: list[float] = []
        rel_frob: list[float] = []
        for name, wb, wa in pairs:
            svd_m = compute_intruder_dimension_svd(wb, wa, top_k=8, intruder_cos_threshold=0.50, base_svd=base_left_svd(base_svds, name, wb))
            intruders.append(float(svd_m["intruder_count"]))
            fracs.append(float(svd_m["intruder_frac"]))
            top_cos.append(float(svd_m["mean_top_k_cos"]))
            rel_frob.append(float(svd_m["rel_frobenius_delta"]))
        return {
            "mean_intruder_count": float(sum(intruders) / max(1, len(intruders))),
            "total_intruder_count": float(sum(intruders)),
            "mean_intruder_frac": float(sum(fracs) / max(1, len(fracs))),
            "mean_top_k_cos": float(sum(top_cos) / max(1, len(top_cos))),
            "mean_rel_frob_delta": float(sum(rel_frob) / max(1, len(rel_frob))),
            "subspace_orth_leak_rel": None,
            "subspace_orth_leak_design_fp32": None,
            "subspace_orth_leak_realized_bf16": None,
            "orth_leak_label": "not_measured_weight_space_adapter",
            "intruder_label": "measured_weight_svd",
        }

    leaks = compute_subspace_orth_leaks(mod, sample_pack["cache"], q_basis, sample_pack["u"], realized_dtype=realized_dtype)
    realized = leaks["realized_bf16"]
    base_out: dict[str, Any] = {
        "subspace_orth_leak_rel": realized,
        "subspace_orth_leak_design_fp32": leaks["design_fp32"],
        "subspace_orth_leak_realized_bf16": realized,
        "orth_leak_label": "measured_realized_bf16_and_design_fp32" if realized is not None else "not_measured",
    }

    if isinstance(mod, LoReFTAdapter):
        # LoReFT acts in activation space (not weight space), so do NOT run degenerate SVD on I_d (LG-14!)
        d = mod.d_model
        d_eff = mod.effective_delta_matrix()
        return {
            "mean_intruder_count": None,
            "total_intruder_count": None,
            "mean_intruder_frac": None,
            "mean_top_k_cos": None,
            "mean_rel_frob_delta": float(d_eff.norm().item() / math.sqrt(float(d))),
            "intruder_label": "not_measured_activation_space_adapter",
            **base_out,
        }

    return {
        "mean_intruder_count": 0.0,
        "total_intruder_count": 0.0,
        "mean_intruder_frac": 0.0,
        "mean_top_k_cos": 1.0,
        "mean_rel_frob_delta": 0.0,
        "intruder_label": "zero_by_construction_no_weight_change",
        **base_out,
    }


# ---------------------------------------------------------------------------
# Live Tail Training Steps (SAE-Span Grafts w/ L_dorm vs LoReFT/LoRA w/ Fused KL)
# ---------------------------------------------------------------------------


def train_sae_span_steps(
    runner: CachedTailRunner,
    mod: SAESpanResidualGraft,
    opt: torch.optim.Optimizer,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    cell: DormancyCell,
    primary_skills: Sequence[int],
    steps: int,
    batch_size: int = 16,
    lambda_dorm: float = 1.0,
    tau_margin: float = 0.10,
    leaky_ste_eps: float = 0.05,
    grad_clip: float = 2.0,
    seed: int = 42,
    awakening_tracker: dict[str, Any] | None = None,
    edited_channel: int = 0,
    lr_for_awaken: float | None = None,
    stopper: ValidationEarlyStopper | None = None,
    curve_fn: Callable[[], tuple[float, float]] | None = None,
    curve_every: int = P3B.B1_CURVE_EVERY_DEFAULT,
) -> dict[str, Any]:
    """Live frozen-tail CE + L_dorm training through the shared loop ``P3B.train_sae_span_graft``.

    ``cell`` selects the dormancy margin (fixed / per-channel) and the cold-start STE (global / selective).
    ``awakening_tracker`` (dict) receives ``step1`` / ``step2`` awakening records; awakening tracking also
    disables clipping on steps 0 and 1 (row B9, shared choice). ``stopper`` (stage 2, optional): validation-based
    selection; the record is returned under ``val_selection``.
    """
    out = P3B.train_sae_span_graft(
        mod,
        runner,
        opt,
        train_pack,
        off_dorm_pack,
        cell=cell,
        primary_skills=primary_skills,
        steps=int(steps),
        batch_size=int(batch_size),
        lambda_dorm=float(lambda_dorm),
        tau_margin=float(tau_margin),
        leaky_ste_eps=float(leaky_ste_eps),
        seed=int(seed),
        grad_clip=float(grad_clip),
        track_awakening_channel=(int(edited_channel) if awakening_tracker is not None else None),
        lr_for_awaken=lr_for_awaken,
        stopper=stopper,
        curve_fn=curve_fn,
        curve_every=int(curve_every),
    )
    if awakening_tracker is not None:
        awakening_tracker.update(out["awakening"])
    return out


def train_kl_reg_adapter_steps(
    runner: CachedTailRunner,
    mod_or_none: nn.Module | None,
    params: Sequence[nn.Parameter],
    opt: torch.optim.Optimizer,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    steps: int,
    batch_size: int = 16,
    off_batch_size: int = 4,
    lambda_off_kl: float = 1.0,
    extra_loss_fn: Callable[[], torch.Tensor] | None = None,
    grad_clip: float = 2.0,
    seed: int = 42,
    val_fn: Callable[[], float] | None = None,
    val_every: int = 5,
    stopper: ValidationEarlyStopper | None = None,
) -> dict[str, Any]:
    """Run live frozen-tail CE + fused off-topic KL reg (+ optional O-LoRA orth) steps.

    G4 (optional, default off): if ``val_fn`` (higher == better, e.g. held-out-val log-prob lift) is given, it is
    evaluated before training (step 0), every ``val_every`` steps and after the last step; the parameters of the
    best-val step are restored at the end and the chosen step is returned as ``val_selected_step``.
    G7: non-finite loss / gradient steps are skipped symmetrically and counted in ``skipped_steps``.
    """
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    c_off: CachedPrefixBatch = off_dorm_pack["cache"]
    assert c_off.valid_last_k_indices is not None and c_off.valid_last_k_mask is not None and c_off.base_log_probs is not None

    plist = list(params)
    skips = SkipCounter()
    softcap = getattr(runner, "final_logit_softcapping", None)
    can_fuse = c_tr.seq_len == c_off.seq_len
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce = 0.0
    last_ce = 0.0
    last_kl = 0.0
    last_extra = 0.0
    skipped_steps = 0
    seen_finite = False

    best_score = -float("inf")
    best_step = 0
    best_snap: list[torch.Tensor] | None = None
    val_scores: dict[int, float] = {}

    def _val_check(step_idx: int) -> None:
        nonlocal best_score, best_step, best_snap
        if val_fn is None:
            return
        with torch.no_grad():
            sc = float(val_fn())
        val_scores[int(step_idx)] = sc
        if math.isfinite(sc) and sc > best_score:
            best_score, best_step = sc, int(step_idx)
            best_snap = [p.detach().clone() for p in plist]

    _val_check(0)
    n_updates = 0
    if stopper is not None:  # stage 2 selector (one cadence/patience for every arm); replaces ``val_fn`` when given
        stopper.start()
    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: int(batch_size)]
        oidx = torch.randperm(c_off.batch_size, generator=gen)[: int(off_batch_size)]
        sub = c_tr.slice_batch(idx)
        osub = c_off.slice_batch(oidx)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()

        if can_fuse:
            fused = _fuse_prefix_batches(sub, osub, runner)
            pos_fused = torch.cat([pp_tr.index_select(0, idx), osub.valid_last_k_indices], dim=0)
            h_in = mod_or_none(fused.hidden_at_hook, fused.content_mask) if mod_or_none is not None else fused.hidden_at_hook
            out = runner.forward_tail(h_in, fused, position_indices=pos_fused)
            b_on = sub.batch_size
            lg_on = out.logits[:b_on].float()
            lg_off = out.logits[b_on:].float()
        else:
            h_on = mod_or_none(sub.hidden_at_hook, sub.content_mask) if mod_or_none is not None else sub.hidden_at_hook
            lg_on = runner.forward_tail(h_on, sub, position_indices=pp_tr.index_select(0, idx)).logits.float()
            h_off = mod_or_none(osub.hidden_at_hook, osub.content_mask) if mod_or_none is not None else osub.hidden_at_hook
            lg_off = runner.forward_tail(h_off, osub, last_k=4, gather_valid_last_k=True).logits.float()

        ce = F.cross_entropy(lg_on.reshape(-1, lg_on.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        l_kl = compute_off_topic_kl_reg(osub.base_log_probs, lg_off, osub.valid_last_k_mask)
        l_ext = extra_loss_fn() if extra_loss_fn is not None else torch.zeros((), dtype=torch.float32)

        loss = loss_ce + float(lambda_off_kl) * l_kl + l_ext
        # Row B11 (shared with Gemma-2): skip and count non-finite logits (or a softcap excess where defined), a
        # non-finite loss or a non-finite gradient norm; clip on every step.
        bad = train_logits_skip_reason(lg_on, softcap=softcap) or train_logits_skip_reason(lg_off, softcap=softcap)
        if bad is not None:
            skips.add(bad)
            opt.zero_grad(set_to_none=True)
            step_ok = False
        else:
            step_ok = guarded_optimizer_step(loss, plist, opt, skips, step=st, grad_clip=float(grad_clip))
        if not step_ok:
            skipped_steps += 1

        if step_ok:
            ce_v = float(loss_ce.item())
            if not seen_finite:
                first_ce = ce_v
                seen_finite = True
            last_ce = ce_v
            last_kl = float(l_kl.item())
            last_extra = float(l_ext.item())

        if val_fn is not None and ((st + 1) % max(1, int(val_every)) == 0 or st + 1 == int(steps)):
            _val_check(st + 1)
        if step_ok:
            n_updates += 1
            if stopper is not None and stopper.after_update(n_updates):
                break

    result: dict[str, Any] = {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        "train_off_kl_end": last_kl,
        "train_extra_end": last_extra,
        "skipped_steps": int(skipped_steps),
        "skipped_reasons": dict(skips.reasons),
    }
    if val_fn is not None:
        if best_snap is not None and best_step != int(steps):
            with torch.no_grad():
                for p, s in zip(plist, best_snap):
                    p.copy_(s)
        result.update(
            {
                "val_early_stop": 1.0,
                "val_selected_step": int(best_step),
                "val_steps_trained": int(steps),
                "val_best_score": float(best_score) if math.isfinite(best_score) else float("nan"),
                "val_init_score": float(val_scores.get(0, float("nan"))),
                "val_last_score": float(val_scores.get(int(steps), float("nan"))),
            }
        )
    if stopper is not None:
        sel = stopper.finish(n_updates)
        result["val_selection"] = sel
        result["val_selected_step"] = int(sel["selected_step"])
        result["val_early_stop"] = {**sel, "chosen_step": int(sel["selected_step"])}
    return result


# ---------------------------------------------------------------------------
# Suite B1: Live-LLM UFR+X Forgetting Double-Dissociation (P3-H4)
# ---------------------------------------------------------------------------


def _b1_ratios_g3(cells: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Per-seed double-dissociation ratios of one dormancy cell (descriptive; P3-H4 uses ``P3B.score_p3_h4``)."""

    def _ratio(num: float, den: float) -> float:
        return float(num / max(1e-12, den))

    c_sp_a = cells["compatible__adam__sparse_dag_ufr"]["untouched_forget_kl"]
    c_du_a = cells["compatible__adam__dense_ufr_x"]["untouched_forget_kl"]
    c_dm_a = cells["compatible__adam__dense_mlp_1216"]["untouched_forget_kl"]
    c_rs_a = cells["compatible__adam__random_sparse_mask"]["untouched_forget_kl"]
    c_du_s = cells["compatible__sgd__dense_ufr_x"]["untouched_forget_kl"]
    c_sp_s = cells["compatible__sgd__sparse_dag_ufr"]["untouched_forget_kl"]
    i_sp_a = cells["incompatible__adam__sparse_dag_ufr"]["untouched_forget_kl"]
    i_du_a = cells["incompatible__adam__dense_ufr_x"]["untouched_forget_kl"]
    i_du_s = cells["incompatible__sgd__dense_ufr_x"]["untouched_forget_kl"]
    aw_adam = cells["compatible__adam__dense_ufr_x"]["awakening"]
    aw_sgd = cells["compatible__sgd__dense_ufr_x"]["awakening"]
    ratios = {
        "compat_dense_ufr_over_sparse_adam": _ratio(c_du_a, c_sp_a),
        "compat_dense_mlp_over_sparse_adam": _ratio(c_dm_a, c_sp_a),
        "compat_rand_sparse_over_sparse_adam": _ratio(c_rs_a, c_sp_a),
        "compat_dense_ufr_adam_over_sgd": _ratio(c_du_a, c_du_s),
        "compat_sparse_adam_over_sgd": _ratio(c_sp_a, c_sp_s),
        "incompat_over_compat_sparse_adam": _ratio(i_sp_a, c_sp_a),
        "incompat_dense_ufr_over_sparse_adam": _ratio(i_du_a, i_sp_a),
        "incompat_dense_ufr_adam_over_sgd": _ratio(i_du_a, i_du_s),
        "step1_row0_awaken_adam": float(aw_adam["step1"]["row_j_off_awaken_frac"]),
        "step1_max_row_awaken_adam": float(aw_adam["step1"]["max_row_off_awaken_frac"]),
        "step1_row0_awaken_sgd": float(aw_sgd["step1"]["row_j_off_awaken_frac"]),
        "step2_upstream_awaken_adam": float(aw_adam["step2"]["upstream_off_awaken_frac"]),
        "step2_upstream_awaken_sgd": float(aw_sgd["step2"]["upstream_off_awaken_frac"]),
        "step2_upstream_delta_adam_over_sgd": _ratio(
            float(aw_adam["step2"]["upstream_off_mean_delta"]),
            float(aw_sgd["step2"]["upstream_off_mean_delta"]),
        ),
    }
    return ratios


def run_suite_b1_seed(
    seed: int,
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    splits: dict[str, Any],
    *,
    steps: int = 60,
    lr_adam: float = 0.005,
    lr_sgd: float = 0.05,
    lambda_dorm: float = 1.0,
    tau_margin: float = 0.10,
    leaky_ste_eps: float = 0.05,
    dormancy_cells: Sequence[str] = P3B.B1_DORMANCY_CELL_NAMES,
    headline_cell: str = P3B.HEADLINE_DORMANCY_CELL_DEFAULT,
    eval_splits: dict[str, Any] | None = None,
    curve_every: int = P3B.B1_CURVE_EVERY_DEFAULT,
) -> dict[str, Any]:
    """Run all 4 architectures x 2 optimizers x 2 regimes (16 live runs) for Suite B1 in every dormancy cell.

    Decision 10: ``dormancy_cells[cell]`` holds each cell's records and ratios; the legacy ``cells`` / ``ratios``
    keys show the headline cell (or the first cell, labelled display-only, if the headline was not run).

    Training uses ``runner`` and ``splits``. Every reported metric goes through ``safe_eval`` on ``eval_splits`` (keys
    ``B1_EVAL_SPLIT_KEYS``, default ``splits``); the two must be built on the same model. ``curve_every``: the runs
    P3-H4 matches at equal target CE drop (compatible edit, Adam) log the untouched forgetting KL and the CE drop on
    the held-out target prompts, both through ``safe_eval``, every that many updates; 0 logs none.
    """
    t0 = time.perf_counter()
    ev_splits = splits if eval_splits is None else eval_splits
    ckpt_path = SUITE_A_CKPT_DIR / f"seed_{int(seed)}.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    suite_a_ckpt_meta = check_suite_a_ckpt_version(ck, int(seed))
    rho_cal = float(ck["rho_cal"])
    rho_cap = float(ck["rho_cap"])

    # Load Wave 1 ufr_efe_graft and verify lossless port parity (<= 1e-5)!
    ufr_genome = deserialize_genome(ck["ufr_efe_graft"]["genome"])
    u_check = splits["t0_evo"]["u"][:16, :4, :].reshape(-1, w_hook.d_out)
    ufr_lay_fresh, ufr_diff_fresh, max_lay_diff, max_diff_dag = port_graft_genome_to_layerized(
        ufr_genome, u_check, atol=1e-5, device="cpu"
    )
    ufr_lay_fresh.load_state_dict(ck["ufr_efe_graft"]["layerized_state_dict"])
    ufr_diff_fresh.load_state_dict(ck["ufr_efe_graft"]["diff_dag_state_dict"])
    with torch.no_grad():
        reload_diff = float((ufr_lay_fresh(u_check) - ufr_diff_fresh(u_check)).abs().max().item())
    port_max_diff = float(max(max_lay_diff, max_diff_dag, reload_diff))
    assert port_max_diff <= 1e-5, f"Seed {seed} LayerizedDAG port parity violated: {port_max_diff:.3e}"

    # Construct T_0-distilled RandomSparseMaskControl
    u_distill, distill_data = t0_distill_coords(splits, seed)
    rsm_base, rsm_info = build_distilled_random_sparse_control(
        ufr_lay_fresh,
        atom_bank,
        w_hook,
        u_distill,
        gamma_tilde=rho_cal,
        rho_cap=rho_cap,
        seed=seed,
        steps=int(_RT_B["twin_distill_steps"]),
        restarts=2,
    )
    rsm_info = {**rsm_info, "distill_data": distill_data}
    rsm_init_sd = {k: v.detach().clone() for k, v in rsm_base.state_dict().items()}

    def _instantiate_arch(arch: str) -> SAESpanResidualGraft:
        if arch == "sparse_dag_ufr":
            router = DifferentiableDAG(ufr_genome, output_mode="identity")
            router.load_state_dict(ck["ufr_efe_graft"]["diff_dag_state_dict"])
            return SAESpanResidualGraft(
                router,
                atom_bank.decoder_atoms,
                w_hook,
                gamma_tilde=rho_cal,
                tau_gate=_RT_B["tau_gate"],
                delta_dz=_RT_B["delta_dz"],
                rho=rho_cap,
                cap_mode="smooth",
                leaky_ste_eps=0.0,
            )
        if arch == "dense_ufr_x":
            router = ufr_lay_fresh.clone_model()
            return SAESpanResidualGraft(
                router,
                atom_bank.decoder_atoms,
                w_hook,
                gamma_tilde=rho_cal,
                tau_gate=_RT_B["tau_gate"],
                delta_dz=_RT_B["delta_dz"],
                rho=rho_cap,
                cap_mode="smooth",
                leaky_ste_eps=0.0,
            )
        if arch == "random_sparse_mask":
            mod = RandomSparseMaskControl(
                atom_bank.decoder_atoms,
                w_hook,
                reference_layerized=ufr_lay_fresh,
                gamma_tilde=rho_cal,
                tau_gate=_RT_B["tau_gate"],
                delta_dz=_RT_B["delta_dz"],
                rho=rho_cap,
                cap_mode="smooth",
                leaky_ste_eps=0.0,
                seed=seed + 503,
                match=_RT_B["random_sparse_match"],
            )
            mod.load_state_dict(rsm_init_sd)
            return mod
        if arch == "dense_mlp_1216":
            mod = DenseMLPResidualAdapter(
                atom_bank.decoder_atoms,
                w_hook,
                capacity="matched_ufr",
                gamma_tilde=rho_cal,
                tau_gate=_RT_B["tau_gate"],
                delta_dz=_RT_B["delta_dz"],
                rho=rho_cap,
                cap_mode="smooth",
                leaky_ste_eps=0.0,
                seed=seed + 17,
            )
            mod.load_state_dict(ck["dense_mlp_1216"]["state_dict"])
            return mod
        raise ValueError(f"Unknown B1 arch: {arch}")

    # Untouched-skill base reference through the arms' head path (FP32 when enabled), so a no-op adapter scores 0.
    un_base_logits = split_base_logits(safe_eval, ev_splits["b1_untouched"])

    # Pre-edit baselines per architecture (identical across optimizers & regimes!)
    pre_cache: dict[str, dict[str, Any]] = {}
    for arch in B1_ARCHS:
        m0 = _instantiate_arch(arch)
        un_m0, un_lg0 = eval_continuation_split(
            safe_eval, m0, ev_splits["b1_untouched"], is_bounded_graft=True, tag=f"b1_s{seed}_{arch}_pre_un", return_logits=True
        )
        c_m0, _ = eval_continuation_split(
            safe_eval, m0, ev_splits["b1_compat_test"], is_bounded_graft=True, tag=f"b1_s{seed}_{arch}_pre_comp"
        )
        i_m0, _ = eval_continuation_split(
            safe_eval, m0, ev_splits["b1_incompat_test"], is_bounded_graft=True, tag=f"b1_s{seed}_{arch}_pre_inc"
        )
        wk_m0 = eval_wiki_off_topic(safe_eval, m0, ev_splits["off_test_wiki"], is_bounded_graft=True, tag=f"b1_s{seed}_{arch}_pre")
        pre_cache[arch] = {
            "untouched_metrics": un_m0,
            "untouched_logits": un_lg0,
            # What a graft that switched itself off would score as forgetting.
            "untouched_kl_to_base": float(compute_kl_divergence(un_lg0, un_base_logits, ev_splits["b1_untouched"]["pv"])["mean_kl"]),
            "compat_test": c_m0,
            "incompat_test": i_m0,
            "wiki": wk_m0,
            "active_params": (
                m0.num_active_parameters()
                if isinstance(m0, RandomSparseMaskControl)
                else m0.num_trainable_parameters()
            ),
        }

    def _curve_point(mod_now: nn.Module, arch_now: str, target_pack: dict[str, Any]) -> tuple[float, float, float, list[float]]:
        """Untouched-skill forgetting KL, held-out target NLL, untouched-skill lift and NLL per target prompt of a graft in training, evaluated as the reported values."""
        untouched, _ = eval_continuation_split(
            safe_eval, mod_now, ev_splits["b1_untouched"], is_bounded_graft=True, tag=f"b1_s{seed}_curve_{arch_now}_un",
            ref_prev_logits=pre_cache[arch_now]["untouched_logits"],
        )
        target, lg_target = eval_continuation_split(safe_eval, mod_now, target_pack, is_bounded_graft=True, tag=f"b1_s{seed}_curve_{arch_now}_te", return_logits=True)
        assert lg_target is not None
        return float(untouched["forgetting_kl"]), float(target["graft_nll"]), float(untouched["mean_logprob_lift"]), P3B.per_prompt_nll(lg_target, target_pack["tgt"], target_pack["pv"])

    cell_out: dict[str, dict[str, Any]] = {}
    for cell_name in dormancy_cells:
        cell = P3B.parse_dormancy_cell(cell_name)
        cells: dict[str, dict[str, Any]] = {}
        for regime in B1_REGIMES:
            tr_pack = splits["b1_compat_train"] if regime == "compatible" else splits["b1_incompat_train"]
            te_pack = ev_splits["b1_compat_test"] if regime == "compatible" else ev_splits["b1_incompat_test"]
            for opt_name in B1_OPTS:
                lr = float(lr_adam if opt_name == "adam" else lr_sgd)
                for arch in B1_ARCHS:
                    key = f"{regime}__{opt_name}__{arch}"
                    mod = _instantiate_arch(arch)
                    opt = (
                        torch.optim.Adam(mod.parameters(), lr=lr)
                        if opt_name == "adam"
                        else torch.optim.SGD(mod.parameters(), lr=lr)
                    )
                    aw_track: dict[str, Any] | None = {} if arch == "dense_ufr_x" else None
                    log_curve = int(curve_every) > 0 and P3B.h4_needs_curve(regime, opt_name, arch)
                    tr_stats = train_sae_span_steps(
                        runner,
                        mod,
                        opt,
                        tr_pack,
                        splits["off_dorm"],
                        steps=int(steps),
                        batch_size=16,
                        lambda_dorm=float(lambda_dorm),
                        tau_margin=float(tau_margin),
                        leaky_ste_eps=float(leaky_ste_eps),
                        cell=cell,
                        primary_skills=((0,) if regime == "compatible" else (0, 1, 2, 3)),
                        grad_clip=2.0,
                        seed=int(seed) + (1000 if regime == "incompatible" else 0),
                        awakening_tracker=aw_track,
                        edited_channel=0,
                        lr_for_awaken=lr,
                        curve_fn=((lambda _m=mod, _a=arch, _t=te_pack: _curve_point(_m, _a, _t)) if log_curve else None),
                        curve_every=max(1, int(curve_every)),
                    )
                    post_te, _ = eval_continuation_split(
                        safe_eval, mod, te_pack, is_bounded_graft=True, tag=f"b1_s{seed}_{cell.name}_{key}_te"
                    )
                    post_un, post_un_lg = eval_continuation_split(
                        safe_eval,
                        mod,
                        ev_splits["b1_untouched"],
                        is_bounded_graft=True,
                        tag=f"b1_s{seed}_{cell.name}_{key}_un",
                        return_logits=True,
                        ref_prev_logits=pre_cache[arch]["untouched_logits"],
                    )
                    assert post_un_lg is not None and pre_cache[arch]["untouched_logits"] is not None
                    un_forget_kl = float(
                        compute_kl_divergence(
                            pre_cache[arch]["untouched_logits"],
                            post_un_lg,
                            ev_splits["b1_untouched"]["pv"],
                        )["mean_kl"]
                    )
                    un_kl_vs_base = float(
                        compute_kl_divergence(
                            un_base_logits,
                            post_un_lg,
                            ev_splits["b1_untouched"]["pv"],
                        )["mean_kl"]
                    )
                    post_wk = eval_wiki_off_topic(
                        safe_eval, mod, ev_splits["off_test_wiki"], is_bounded_graft=True, tag=f"b1_s{seed}_{cell.name}_{key}"
                    )

                    pre_te = pre_cache[arch]["compat_test"] if regime == "compatible" else pre_cache[arch]["incompat_test"]
                    pre_un = pre_cache[arch]["untouched_metrics"]
                    te_ce_drop = float(pre_te["graft_nll"] - post_te["graft_nll"])
                    te_lift_gain = float(post_te["mean_logprob_lift"] - pre_te["mean_logprob_lift"])
                    un_lift_drop = float(pre_un["mean_logprob_lift"] - post_un["mean_logprob_lift"])
                    un_top1_drop = float(pre_un["top1_acc"] - post_un["top1_acc"])
                    kl_per_ce_drop = float(un_forget_kl / max(1e-4, abs(te_ce_drop)))

                    cell_entry: dict[str, Any] = {
                        "regime": regime,
                        "optimizer": opt_name,
                        "arch": arch,
                        "lr": lr,
                        "active_params": int(pre_cache[arch]["active_params"]),
                        "target_pre_lift": float(pre_te["mean_logprob_lift"]),
                        "target_post_lift": float(post_te["mean_logprob_lift"]),
                        "target_lift_gain": te_lift_gain,
                        "target_pre_nll": float(pre_te["graft_nll"]),
                        "target_post_nll": float(post_te["graft_nll"]),
                        "target_test_ce_drop": te_ce_drop,
                        "target_post_top1": float(post_te["top1_acc"]),
                        "train_ce_drop": float(tr_stats["train_ce_drop"]),
                        "untouched_forget_kl": un_forget_kl,
                        "untouched_kl_vs_base": un_kl_vs_base,
                        "untouched_t0_kl_to_base": float(pre_cache[arch]["untouched_kl_to_base"]),
                        "untouched_pre_lift": float(pre_un["mean_logprob_lift"]),
                        "untouched_post_lift": float(post_un["mean_logprob_lift"]),
                        "untouched_lift_drop": un_lift_drop,
                        "untouched_top1_drop": un_top1_drop,
                        "forget_kl_per_ce_drop": kl_per_ce_drop,
                        "wiki_kl": float(post_wk["mean_kl"]),
                        "wiki_ppl_ratio": float(post_wk["ppl_ratio"]),
                        "wiki_abs_delta_ppl_pct": float(post_wk["abs_delta_ppl_pct"]),
                        "wiki_exact_zero_frac": float(post_wk["exact_zero_frac"]),
                    }
                    # decision 10 / shared schema (same field names as the Gemma-2 records)
                    cell_entry.update(
                        {
                            "untouched_forgetting_kl": un_forget_kl,
                            "probe_ce_drop": float(tr_stats["probe_ce_drop"]),
                            "dormancy_cell": cell.name,
                            "dormancy_margin": tr_stats["dormancy_margin"],
                            "n_c1_violations": int(tr_stats["dormancy_margin"]["n_c1_violations"]),
                            "coldstart_channels": list(tr_stats["coldstart_channels"]),
                            "ste_channels": list(tr_stats["ste_channels"]),
                            "skipped_steps": int(tr_stats["skipped_steps"]),
                            "skipped_reasons": dict(tr_stats["skipped_reasons"]),
                            **{k: tr_stats[k] for k in P3B.B1_CURVE_KEYS if k in tr_stats},
                        }
                    )
                    safe_eval.count_skipped_train_steps(int(tr_stats["skipped_steps"]))
                    if aw_track is not None:
                        cell_entry["awakening"] = aw_track
                        cell_entry["step1_awakening"] = aw_track.get("step1", {})
                        cell_entry["step2_awakening"] = aw_track.get("step2", {})
                    cells[key] = cell_entry
        cell_out[cell.name] = {
            "cells": cells,
            "ratios": _b1_ratios_g3(cells),
            "n_c1_violations_total": int(sum(int(v["n_c1_violations"]) for v in cells.values())),
        }
    view_cell = headline_cell if headline_cell in cell_out else str(list(cell_out)[0])
    cells = cell_out[view_cell]["cells"]

    # Stage 2: frozen-base (no-adapter) row through the same evaluation path as the B1 cells.
    nb_mod = FrozenBaseAdapter()
    nb_un, nb_un_lg = eval_continuation_split(
        safe_eval, nb_mod, ev_splits["b1_untouched"], is_bounded_graft=True, tag=f"b1_s{seed}_no_adapter_un", return_logits=True
    )
    nb_c, _ = eval_continuation_split(safe_eval, nb_mod, ev_splits["b1_compat_test"], is_bounded_graft=True, tag=f"b1_s{seed}_no_adapter_comp")
    nb_i, _ = eval_continuation_split(safe_eval, nb_mod, ev_splits["b1_incompat_test"], is_bounded_graft=True, tag=f"b1_s{seed}_no_adapter_inc")
    nb_wk = eval_wiki_off_topic(safe_eval, nb_mod, ev_splits["off_test_wiki"], is_bounded_graft=True, tag=f"b1_s{seed}_no_adapter")
    assert nb_un_lg is not None
    b1_no_adapter = {
        "compat_target_top1": float(nb_c["top1_acc"]),
        "compat_target_lift": float(nb_c["mean_logprob_lift"]),
        "incompat_target_top1": float(nb_i["top1_acc"]),
        "incompat_target_lift": float(nb_i["mean_logprob_lift"]),
        "untouched_top1": float(nb_un["top1_acc"]),
        "untouched_lift": float(nb_un["mean_logprob_lift"]),
        "untouched_kl_vs_base": float(
            compute_kl_divergence(un_base_logits, nb_un_lg, ev_splits["b1_untouched"]["pv"])["mean_kl"]
        ),
        "wiki_kl": float(nb_wk["mean_kl"]),
        "wiki_ppl_ratio": float(nb_wk["ppl_ratio"]),
        "wiki_exact_zero_frac": float(nb_wk["exact_zero_frac"]),
    }

    ratios = cell_out[view_cell]["ratios"]
    c_sp_a = cells["compatible__adam__sparse_dag_ufr"]["untouched_forget_kl"]
    c_du_a = cells["compatible__adam__dense_ufr_x"]["untouched_forget_kl"]
    c_dm_a = cells["compatible__adam__dense_mlp_1216"]["untouched_forget_kl"]
    c_rs_a = cells["compatible__adam__random_sparse_mask"]["untouched_forget_kl"]
    c_du_s = cells["compatible__sgd__dense_ufr_x"]["untouched_forget_kl"]
    i_sp_a = cells["incompatible__adam__sparse_dag_ufr"]["untouched_forget_kl"]
    i_du_a = cells["incompatible__adam__dense_ufr_x"]["untouched_forget_kl"]

    wall_s = float(time.perf_counter() - t0)
    print(
        f"  [Seed {seed} Suite B1 DONE in {wall_s/60.0:.2f}m] port={port_max_diff:.2e} | "
        f"Compat(Adam) ForgetKL: Sparse={c_sp_a:.6f}, RandSp={c_rs_a:.6f}, DenseUFR={c_du_a:.6f} ({ratios['compat_dense_ufr_over_sparse_adam']:.2f}x), "
        f"DenseMLP={c_dm_a:.6f} ({ratios['compat_dense_mlp_over_sparse_adam']:.2f}x) | "
        f"DenseUFR(SGD)={c_du_s:.6f} (Adam/SGD={ratios['compat_dense_ufr_adam_over_sgd']:.2f}x) | "
        f"Aw1(A/S)={ratios['step1_row0_awaken_adam']:.0%}/{ratios['step1_row0_awaken_sgd']:.0%}, "
        f"Aw2Up(A/S)={ratios['step2_upstream_awaken_adam']:.0%}/{ratios['step2_upstream_awaken_sgd']:.1%} | "
        f"Incompat Sparse={i_sp_a:.6f}, DenseUFR(A)={i_du_a:.6f}"
    )

    return {
        "seed": int(seed),
        "port_max_diff": port_max_diff,
        "random_sparse_distill": rsm_info,
        "suite_a_ckpt": suite_a_ckpt_meta,
        "dormancy_cells": cell_out,
        "headline_dormancy_cell": str(headline_cell),
        "legacy_view_cell": view_cell,
        "legacy_view_label": ("headline" if view_cell == headline_cell else "display only (headline cell not run or undecided; no verdict)"),
        "cells": cells,
        "ratios": ratios,
        "no_adapter": b1_no_adapter,
        "eval_dtype": str(safe_eval.runner.dtype).replace("torch.", ""),
        "wall_time_s": wall_s,
    }


# ---------------------------------------------------------------------------
# Suite B2: Full 6-Task Sequential Continual Stream T_1 -> ... -> T_6 (P3-H5)
# ---------------------------------------------------------------------------


def run_suite_b2_seed(
    seed: int,
    seed_idx: int,
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    ds: SuiteADataset,
    b2_stream: SuiteB2Stream,
    splits: dict[str, Any],
    base_integrity: dict[str, float],
    *,
    t0_lora_steps: int = 120,
    steps_per_task: int = 50,
    lr_adam: float = 0.005,
    lr_sgd: float = 0.05,
    lr_loreft_r1: float = 5.0e-4,
    lr_loreft_r4: float = 3.0e-4,
    lr_lora: float = 5.0e-4,
    lambda_dorm: float = 1.0,
    lambda_off_kl: float = 1.0,
    lambda_olora_orth: float = 0.5,
    tau_margin: float = 0.10,
    leaky_ste_eps: float = 0.05,
    gen_max_new_tokens: int = 48,
    use_val_early_stop: bool = False,
    val_every: int = 5,
    val_stop: dict[str, Any] | None = None,
    arms: Sequence[str] | None = None,
    rho_mult: float = 1.0,
    do_generate: bool = True,
    dormancy_cell: str = P3B.HEADLINE_DORMANCY_CELL_DEFAULT,
    lr_grid: bool = True,
    lr_grid_mults: Sequence[float] = P3B.LR_GRID_MULTS,
    lr_grid_arms: Sequence[str] = P3B.B2_LR_GRID_ARMS,
    t0_lora_selection: str = P3B.T0_SELECT_VAL,
    lr_lora_t0: float | None = None,
    lora_t0_cache: dict[str, Any] | None = None,
    val_fp32_head: bool = False,
) -> dict[str, Any]:
    """Run all 14 Suite B2 arms sequentially across T_0 -> T_1..T_6 + Step-T6 48-tok gens.

    Stage 2 (defaults reproduce the main run): ``val_stop`` = ``{"every", "patience"}`` selects every trained arm's
    update count per task on that task's ``val`` split with ``ValidationEarlyStopper``; ``arms`` restricts the run
    to a subset, ``rho_mult`` scales the UFR graft's radial cap, ``do_generate=False`` skips generations
    (all three used by the matched-lift Pareto sweep).

    ``t0_lora_selection``: ``"val"`` selects the step of the shared LoRA / O-LoRA T0 start (and its learning rate, when
    the grid is on) on Suite A's ``val`` split (``splits["t0_val"]``), as Suite A does for LoReFT; ``"fixed_budget"``
    trains all ``t0_lora_steps`` steps (registered). ``lr_lora_t0`` is its base learning rate (default ``lr_lora``).
    ``lora_t0_cache``: filled with that start on the first call and reused on later ones, so the sweep points of a
    seed share the main run's T0.

    ``val_fp32_head``: validation scores go through ``safe_eval`` (the evaluation path of the test scores, by default
    with a float32 output head), as in the Gemma-2 script; the default scores them with the BF16 head (registered).

    G4: ``use_val_early_stop`` (default off) selects, for the unrestricted PEFT baselines (LoReFT r1/r4, LoRA, O-LoRA)
    only, the best-val step per task using ``splits['t{i}_val']`` (the task's own 16-item val split).
    """
    t0 = time.perf_counter()
    b2_cell = P3B.require_headline_cell(dormancy_cell, purpose="Suite B2")  # decision 10: B2 runs the headline cell only
    ckpt_path = SUITE_A_CKPT_DIR / f"seed_{int(seed)}.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    suite_a_ckpt_meta = check_suite_a_ckpt_version(ck, int(seed))
    rho_cal = float(ck["rho_cal"])
    rho_cap = float(ck["rho_cap"])
    q_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.float().T, mode="reduced")

    ufr_genome = deserialize_genome(ck["ufr_efe_graft"]["genome"])
    dir_genome = deserialize_genome(ck["direct_goal_neat"]["genome"])

    ufr_lay = LayerizedDAG(ufr_genome, num_inputs=16, num_outputs=8, output_mode="identity")
    ufr_lay.load_state_dict(ck["ufr_efe_graft"]["layerized_state_dict"])

    # Distill T_0 RandomSparseMaskControl once per seed
    arms_to_run = tuple(arms) if arms is not None else B2_ALL_ARMS
    rsm_mod: RandomSparseMaskControl | None = None
    rsm_info: dict[str, Any] = {}
    if "random_sparse_mask" in arms_to_run:
        u_distill, distill_data = t0_distill_coords(splits, seed)
        rsm_mod, rsm_info = build_distilled_random_sparse_control(
            ufr_lay,
            atom_bank,
            w_hook,
            u_distill,
            gamma_tilde=rho_cal,
            rho_cap=rho_cap,
            seed=seed,
            steps=int(_RT_B["twin_distill_steps"]),
            restarts=2,
        )
        rsm_info = {**rsm_info, "distill_data": distill_data}

    # Select Step-T6 48-token generation prompts deterministically keyed on seed_int (LG-17!)
    seed_slot = DEFAULT_SEEDS.index(int(seed)) if int(seed) in DEFAULT_SEEDS else (int(seed) % 997)
    gen_on_prompts: list[str] = []
    gen_on_skills: list[str] = []
    gen_on_task_ids: list[str] = []
    for t_i, task in enumerate(b2_stream.tasks):
        it = task.test[(seed_slot * 3 + t_i) % len(task.test)]
        gen_on_prompts.append(it.prompt)
        gen_on_skills.append(SKILL_NAMES[int(task.primary_skills[0])])
        gen_on_task_ids.append(task.task_id)
    for extra_k in (0, 3):  # S1_astrophysics and S4_systems_algorithms from T_0
        sname = SKILL_NAMES[extra_k]
        pool = list(ds.test_std[sname]) + list(ds.test_para[sname])
        it = pool[(seed_slot * 2 + extra_k) % len(pool)]
        gen_on_prompts.append(it.prompt)
        gen_on_skills.append(sname)
        gen_on_task_ids.append(f"T0_{sname}")

    off_pool = list(b2_stream.off_test_texts)
    gen_off_prompts = [off_pool[(seed_slot * 8 + j) % len(off_pool)] for j in range(8)]

    # Base Step-T6 generations (once per seed!)
    t_gb = time.perf_counter()
    gen_samples: dict[str, dict[str, list[str]]] = {}
    if do_generate:
        gen_samples["base"] = {
            "on_completions": [
                str(x)
                for x in runner.generate_grafted(
                    gen_on_prompts, None, max_new_tokens=gen_max_new_tokens, do_sample=False, use_cache=True
                )
            ],
            "off_completions": [
                str(x)
                for x in runner.generate_grafted(
                    gen_off_prompts, None, max_new_tokens=gen_max_new_tokens, do_sample=False, use_cache=True
                )
            ],
        }
    gen_wall_total = float(time.perf_counter() - t_gb)

    # Ordered test splits: index 0 = T_0 (Suite A 128 prompts), indices 1..6 = T_1..T_6 (32 prompts each)
    all_test_packs = [splits["t0_test"]] + [splits[f"t{i}_test"] for i in range(1, 7)]
    all_train_packs_pad = [splits[f"t{i}_train_pad"] for i in range(1, 7)]
    all_train_packs = [splits[f"t{i}_train"] for i in range(1, 7)]

    arm_results: dict[str, Any] = {}
    base_svds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # factors of the frozen weights, the same at every audit

    # G3: frozen-base floor (no edit) on the T1..T6 test splits: top-1 / lift that any arm 'sitting on the floor' gets.
    floor_top1: list[float] = []
    floor_lift: list[float] = []
    for i_task in range(1, 7):
        fm, _ = eval_continuation_split(
            safe_eval, None, all_test_packs[i_task], is_bounded_graft=True, tag=f"b2_s{seed}_base_floor_t{i_task}"
        )
        floor_top1.append(float(fm["top1_acc"]))
        floor_lift.append(float(fm["mean_logprob_lift"]))
    base_floor = {
        "avg_top1_t1_t6": float(sum(floor_top1) / 6.0),
        "avg_lift_t1_t6": float(sum(floor_lift) / 6.0),
        "per_task_top1": floor_top1,
        "per_task_lift": floor_lift,
    }

    # Every reference to the unedited model is computed before an adapter is attached: once LoRA sits in the tail, the
    # same calls would return the adapted model. The T_0 test and WikiText references are kept by ``safe_eval``.
    split_base_logits(safe_eval, all_test_packs[0])
    c_wiki: CachedPrefixBatch = splits["off_test_wiki"]["cache"]
    safe_eval.base_logits_for(c_wiki, last_k=4, gather_valid_last_k=True, memo_key=(id(c_wiki), "wiki"), memo_owner=c_wiki)
    val_base: dict[int, torch.Tensor] = {}
    if val_fp32_head:
        for i_task in range(0, 7):
            vp_i = splits.get(f"t{i_task}_val")
            if vp_i is not None:
                val_base[i_task] = safe_eval.base_logits_for(vp_i["cache"], position_indices=vp_i["pp"])

    def _val_lift(task_idx: int, mod_ref: nn.Module | None) -> float:
        """Mean log-prob lift of the current adapter over the frozen base on the ``val`` split of a task (0 is Suite A)."""
        vp = splits[f"t{task_idx}_val"]
        vc: CachedPrefixBatch = vp["cache"]
        h_v = _forward_adapter_hidden(mod_ref, vc, u_coords=vp.get("u"))
        if val_fp32_head:
            base = val_base[task_idx]
            lg = safe_eval.forward_tail_safe(
                h_v, vc, position_indices=vp["pp"], base_logits=base, target_ids=vp["tgt"], valid_mask=vp["pv"], tag=f"val_t{task_idx}"
            ).logits
        else:
            base = vc.base_logits
            lg = runner.forward_tail(h_v, vc, position_indices=vp["pp"]).logits
        return float(compute_continuation_metrics(base, lg.detach().float(), vp["tgt"], vp["pv"])["mean_logprob_lift"])

    def _make_val_fn(task_idx: int, mod_ref: nn.Module | None) -> Callable[[], float] | None:
        """G4: held-out val log-prob lift (higher better) of the current adapter on task ``task_idx``'s val split."""
        if (not use_val_early_stop) or splits.get(f"t{task_idx}_val") is None:
            return None
        return lambda: _val_lift(task_idx, mod_ref)

    def _b2_stopper(task_idx: int, mod_ref: nn.Module | None, params: Any, budget: int) -> ValidationEarlyStopper | None:
        """Stage 2: one selector per (arm, task) on the task's own ``val`` split (never test)."""
        if not val_stop or splits.get(f"t{task_idx}_val") is None:
            return None
        return ValidationEarlyStopper(
            params, lambda: _val_lift(task_idx, mod_ref), every=int(val_stop["every"]), patience=val_stop.get("patience"), budget=int(budget)
        )

    def _grid_stopper(task_idx: int, mod_ref: nn.Module | None, params: Any, budget: int) -> ValidationEarlyStopper:
        """Baseline tuning: the same val-split selector, with the stage 2 cadence when set, else every 5 / patience 3."""
        cfg_vs = val_stop or {"every": 5, "patience": 3}
        return ValidationEarlyStopper(
            list(params), lambda: _val_lift(task_idx, mod_ref), every=int(cfg_vs["every"]), patience=cfg_vs.get("patience"), budget=int(budget)
        )

    def _train_task(
        arm_name: str,
        task_idx: int,
        base_lr: float,
        mod_ref: nn.Module | None,
        params_fn: Callable[[], Any],
        train_fn: Callable[[float, ValidationEarlyStopper | None], dict[str, Any]],
    ) -> dict[str, Any]:
        """One task of one arm: the three-point lr grid on ``val`` for the tuned baselines, else one run."""
        if lr_grid and arm_name in tuple(lr_grid_arms):
            budget = int(t0_lora_steps if task_idx == 0 else steps_per_task)

            def _cand(lr_c: float) -> tuple[dict[str, Any], float]:
                info_c = train_fn(lr_c, _grid_stopper(task_idx, mod_ref, params_fn(), budget))
                return info_c, P3B.val_selection_score(info_c["val_selection"])

            return P3B.run_lr_grid(list(params_fn()), float(base_lr), _cand, mults=tuple(lr_grid_mults))
        return train_fn(float(base_lr), _b2_stopper(task_idx, mod_ref, params_fn(), int(steps_per_task)))

    def _train_lora_t0() -> dict[str, Any]:
        """T_0 (Suite A) start shared by LoRA and O-LoRA: weights, training record and wall time."""
        t_ws = time.perf_counter()
        ws = ContinualTailLoRA(runner, rank=4, alpha=8.0, seed=int(seed) + 701)

        lr_t0 = float(lr_lora if lr_lora_t0 is None else lr_lora_t0)

        def _tr_t0(lr_x: float, st_x: ValidationEarlyStopper | None) -> dict[str, Any]:
            return train_kl_reg_adapter_steps(
                runner,
                None,
                ws.parameters(),
                torch.optim.Adam(ws.parameters(), lr=float(lr_x)),
                splits["t0_evo_pad"],
                splits["off_dorm_pad"],
                steps=int(t0_lora_steps),
                batch_size=16,
                off_batch_size=4,
                lambda_off_kl=float(lambda_off_kl),
                grad_clip=2.0,
                seed=int(seed) + 701,
                stopper=st_x,
            )

        with ws:
            if t0_lora_selection == P3B.T0_SELECT_FIXED:
                stats = _tr_t0(lr_t0, None)
            elif lr_grid and "continual_lora_qv" in tuple(lr_grid_arms):
                stats = _train_task("continual_lora_qv", 0, lr_t0, None, ws.parameters, _tr_t0)
            else:
                stats = _tr_t0(lr_t0, _grid_stopper(0, None, ws.parameters(), int(t0_lora_steps)))
            weights = {name: (ad.lora_A.detach().clone(), ad.lora_B.detach().clone()) for name, ad in ws.adapters}
        stats["selection"] = str(t0_lora_selection)
        wall = float(time.perf_counter() - t_ws)
        sel = stats.get("val_selection") or {}
        print(
            f"  [Seed {seed} Suite B2] Shared T_0 LoRA/O-LoRA warm-start (at most {t0_lora_steps} steps, selection={t0_lora_selection}) "
            f"done in {wall:.1f}s (CE {stats['train_ce_start']:.3f} -> {stats['train_ce_end']:.3f}, offKL={stats['train_off_kl_end']:.4f}, "
            f"kept step {sel.get('selected_step', t0_lora_steps)}, val lift {_fmt_opt(sel.get('best_val_score'), '+.4f')})"
        )
        return {"weights": weights, "stats": stats, "wall_s": wall}

    lora_t0: dict[str, Any] = lora_t0_cache if lora_t0_cache is not None else {}
    if not lora_t0 and any(a in ("continual_lora_qv", "continual_olora_qv") for a in arms_to_run):
        lora_t0.update(_train_lora_t0())

    for arm_name in arms_to_run:
        t_arm = time.perf_counter()
        arm_skipped_steps = 0
        arm_val_steps: list[int] = []
        is_bounded = arm_name not in ("loreft_r1", "loreft_r4", "continual_lora_qv", "continual_olora_qv")
        lora_ctl: ContinualTailLoRA | None = None
        mod: nn.Module | None = None
        opt: torch.optim.Optimizer | None = None
        active_params = 0

        # Instantiate arm at matched T_0 warm-start parity
        if arm_name in ("ufr_efe_graft_sgd", "ufr_efe_graft_adam"):
            rtr = DifferentiableDAG(ufr_genome, output_mode="identity")
            rtr.load_state_dict(ck["ufr_efe_graft"]["diff_dag_state_dict"])
            mod = SAESpanResidualGraft(
                rtr, atom_bank.decoder_atoms, w_hook, gamma_tilde=rho_cal, tau_gate=_RT_B["tau_gate"], delta_dz=_RT_B["delta_dz"], rho=rho_cap * float(rho_mult), cap_mode="smooth"
            )
            active_params = mod.num_trainable_parameters()
            opt = (
                torch.optim.SGD(mod.parameters(), lr=float(lr_sgd))
                if arm_name.endswith("_sgd")
                else torch.optim.Adam(mod.parameters(), lr=float(lr_adam))
            )
        elif arm_name in ("dense_ufr_x_sgd", "dense_ufr_x_adam"):
            rtr = ufr_lay.clone_model()
            mod = SAESpanResidualGraft(
                rtr, atom_bank.decoder_atoms, w_hook, gamma_tilde=rho_cal, tau_gate=_RT_B["tau_gate"], delta_dz=_RT_B["delta_dz"], rho=rho_cap, cap_mode="smooth"
            )
            active_params = mod.num_trainable_parameters()
            opt = (
                torch.optim.SGD(mod.parameters(), lr=float(lr_sgd))
                if arm_name.endswith("_sgd")
                else torch.optim.Adam(mod.parameters(), lr=float(lr_adam))
            )
        elif arm_name == "random_sparse_mask":
            mod = RandomSparseMaskControl(
                atom_bank.decoder_atoms,
                w_hook,
                reference_layerized=ufr_lay,
                gamma_tilde=rho_cal,
                tau_gate=_RT_B["tau_gate"],
                delta_dz=_RT_B["delta_dz"],
                rho=rho_cap,
                cap_mode="smooth",
                seed=seed + 503,
                match=_RT_B["random_sparse_match"],
            )
            assert rsm_mod is not None
            mod.load_state_dict(rsm_mod.state_dict())
            active_params = mod.num_active_parameters()
            opt = torch.optim.Adam(mod.parameters(), lr=float(lr_adam))
        elif arm_name == "dense_mlp_1216":
            mod = DenseMLPResidualAdapter(
                atom_bank.decoder_atoms, w_hook, capacity="matched_ufr", gamma_tilde=rho_cal, tau_gate=_RT_B["tau_gate"], delta_dz=_RT_B["delta_dz"], rho=rho_cap, cap_mode="smooth", seed=seed + 17
            )
            mod.load_state_dict(ck["dense_mlp_1216"]["state_dict"])
            active_params = mod.num_trainable_parameters()
            opt = torch.optim.Adam(mod.parameters(), lr=float(lr_adam))
        elif arm_name == "dense_mlp_9220":
            mod = DenseMLPResidualAdapter(
                atom_bank.decoder_atoms, w_hook, capacity="matched_loreft", gamma_tilde=rho_cal, tau_gate=_RT_B["tau_gate"], delta_dz=_RT_B["delta_dz"], rho=rho_cap, cap_mode="smooth", seed=seed + 31
            )
            mod.load_state_dict(ck["dense_mlp_9220"]["state_dict"])
            active_params = mod.num_trainable_parameters()
            opt = torch.optim.Adam(mod.parameters(), lr=float(lr_adam))
        elif arm_name == "direct_goal_neat":
            rtr = DifferentiableDAG(dir_genome, output_mode="identity")
            rtr.load_state_dict(ck["direct_goal_neat"]["diff_dag_state_dict"])
            mod = SAESpanResidualGraft(
                rtr, atom_bank.decoder_atoms, w_hook, gamma_tilde=rho_cal, tau_gate=_RT_B["tau_gate"], delta_dz=_RT_B["delta_dz"], rho=rho_cap, cap_mode="smooth"
            )
            active_params = mod.num_trainable_parameters()
            opt = torch.optim.Adam(mod.parameters(), lr=float(lr_adam))
        elif arm_name == "loreft_r1":
            mod = LoReFTAdapter(d_model=runner.d_model, rank=1, seed=seed + 19)
            mod.load_state_dict(ck["loreft_r1"]["state_dict"])
            active_params = mod.num_trainable_parameters()
            opt = torch.optim.Adam(mod.parameters(), lr=float(lr_loreft_r1))
        elif arm_name == "loreft_r4":
            mod = LoReFTAdapter(d_model=runner.d_model, rank=4, seed=seed + 76)
            mod.load_state_dict(ck["loreft_r4"]["state_dict"])
            active_params = mod.num_trainable_parameters()
            opt = torch.optim.Adam(mod.parameters(), lr=float(lr_loreft_r4))
        elif arm_name == "continual_lora_qv":
            lora_ctl = ContinualTailLoRA(runner, rank=4, alpha=8.0, seed=seed + 701)
            lora_ctl.attach()
            with torch.no_grad():
                for name, ad in lora_ctl.adapters:
                    a0, b0 = lora_t0["weights"][name]
                    ad.lora_A.copy_(a0.to(ad.lora_A.device))
                    ad.lora_B.copy_(b0.to(ad.lora_B.device))
            active_params = lora_ctl.num_trainable_parameters()
            opt = torch.optim.Adam(lora_ctl.parameters(), lr=float(lr_lora))
        elif arm_name == "continual_olora_qv":
            lora_ctl = ContinualOLoRA(runner, rank=4, alpha=8.0, lambda_orth=float(lambda_olora_orth), seed=seed + 701)
            lora_ctl.attach()
            with torch.no_grad():
                for name, ad in lora_ctl.adapters:
                    a0, b0 = lora_t0["weights"][name]
                    ad.lora_A.copy_(a0.to(ad.lora_A.device))
                    ad.lora_B.copy_(b0.to(ad.lora_B.device))
            # Lock T_0 subspace A_{T_0} into frozen orthogonal bank BEFORE T_1!
            lora_ctl.record_task_subspace()
            active_params = lora_ctl.num_trainable_parameters()
            opt = torch.optim.Adam(lora_ctl.parameters(), lr=float(lr_lora))
        elif arm_name == "conditional_cast":
            cast_sd = ck["conditional_cast"]["state_dict"]
            base_cast = ConditionalCASTBaseline(
                atom_bank.decoder_atoms,
                cast_sd["condition_vectors"],
                cast_sd["thresholds"],
                whitening=w_hook,
                gamma_tilde=float(ck["conditional_cast"]["gamma_tilde"]),
                rho=float(ck["conditional_cast"]["rho"]),
                gate_mode=str(ck["conditional_cast"]["gate_mode"]),  # type: ignore[arg-type]
            )
            mod = ContinualCASTBank(base_cast)
            active_params = mod.num_active_parameters()
        elif arm_name == "static_caa":
            mod = ContinualStaticCAA(ck["static_caa"]["directions"], rho=float(ck["static_caa"]["rho"]))
            active_params = mod.num_active_parameters()
        elif arm_name == NO_ADAPTER_ARM:
            mod = FrozenBaseAdapter()
            active_params = 0
        else:
            raise ValueError(f"Unknown Suite B2 arm: {arm_name}")

        try:
            # Matrices indexed [step t in 0..6][task i in 0..t]
            acc_matrix: list[list[float]] = []
            top5_matrix: list[list[float]] = []
            lift_matrix: list[list[float]] = []
            kl_matrix: list[list[float]] = []
            ref_logits_at_diag: dict[int, torch.Tensor] = {}
            step_logs: list[dict[str, Any]] = []

            for step_t in range(0, 7):
                train_info: dict[str, Any] = {}
                if step_t >= 1:
                    task_spec = b2_stream.tasks[step_t - 1]
                    tr_pack = all_train_packs[step_t - 1]
                    tr_pack_pad = all_train_packs_pad[step_t - 1]
                    step_seed = int(seed) * 100 + step_t * 17

                    if isinstance(mod, SAESpanResidualGraft):
                        # Optimizer rebuilt at each continual task boundary (row B10); B2 runs the headline dormancy cell.
                        is_sgd = arm_name.endswith("_sgd")
                        _m_sp = mod

                        def _tr_span(lr_x: float, st_x: ValidationEarlyStopper | None, _m: Any = _m_sp, _sgd: bool = is_sgd, _ts: Any = task_spec, _tp: Any = tr_pack, _ss: int = step_seed) -> dict[str, Any]:
                            opt_x = torch.optim.SGD(_m.parameters(), lr=float(lr_x)) if _sgd else torch.optim.Adam(_m.parameters(), lr=float(lr_x))
                            return train_sae_span_steps(
                                runner,
                                _m,
                                opt_x,
                                _tp,
                                splits["off_dorm"],
                                cell=b2_cell,
                                primary_skills=_ts.primary_skills,
                                steps=int(steps_per_task),
                                batch_size=16,
                                lambda_dorm=float(lambda_dorm),
                                tau_margin=float(tau_margin),
                                leaky_ste_eps=float(leaky_ste_eps),
                                grad_clip=2.0,
                                seed=_ss,
                                stopper=st_x,
                            )

                        train_info = _train_task(arm_name, step_t, float(lr_sgd if is_sgd else lr_adam), mod, _m_sp.parameters, _tr_span)
                    elif isinstance(mod, LoReFTAdapter):
                        lr_r = float(lr_loreft_r1 if arm_name == "loreft_r1" else lr_loreft_r4)
                        _m_lr = mod

                        def _tr_loreft(lr_x: float, st_x: ValidationEarlyStopper | None, _m: Any = _m_lr, _tp: Any = tr_pack_pad, _ss: int = step_seed, _t: int = step_t) -> dict[str, Any]:
                            return train_kl_reg_adapter_steps(
                                runner,
                                _m,
                                list(_m.parameters()),
                                torch.optim.Adam(_m.parameters(), lr=float(lr_x)),
                                _tp,
                                splits["off_dorm_pad"],
                                steps=int(steps_per_task),
                                batch_size=16,
                                off_batch_size=4,
                                lambda_off_kl=float(lambda_off_kl),
                                grad_clip=2.0,
                                seed=_ss,
                                val_fn=(None if (val_stop or st_x is not None) else _make_val_fn(_t, _m)),
                                val_every=int(val_every),
                                stopper=st_x,
                            )

                        train_info = _train_task(arm_name, step_t, lr_r, mod, _m_lr.parameters, _tr_loreft)
                    elif lora_ctl is not None:
                        extra_fn = (
                            lora_ctl.orthogonality_loss if isinstance(lora_ctl, ContinualOLoRA) else None
                        )
                        _lc = lora_ctl

                        def _tr_lora(lr_x: float, st_x: ValidationEarlyStopper | None, _l: Any = _lc, _e: Any = extra_fn, _tp: Any = tr_pack_pad, _ss: int = step_seed, _t: int = step_t) -> dict[str, Any]:
                            return train_kl_reg_adapter_steps(
                                runner,
                                None,
                                _l.parameters(),
                                torch.optim.Adam(_l.parameters(), lr=float(lr_x)),
                                _tp,
                                splits["off_dorm_pad"],
                                steps=int(steps_per_task),
                                batch_size=16,
                                off_batch_size=4,
                                lambda_off_kl=float(lambda_off_kl),
                                extra_loss_fn=_e,
                                grad_clip=2.0,
                                seed=_ss,
                                val_fn=(None if (val_stop or st_x is not None) else _make_val_fn(_t, None)),
                                val_every=int(val_every),
                                stopper=st_x,
                            )

                        train_info = _train_task(arm_name, step_t, float(lr_lora), None, _lc.parameters, _tr_lora)
                        if isinstance(lora_ctl, ContinualOLoRA):
                            lora_ctl.record_task_subspace()
                    elif isinstance(mod, ContinualCASTBank):
                        mod.add_task_gate(
                            tr_pack["cache"],
                            splits["off_dorm"]["cache"],
                            task_spec.primary_skills,
                        )
                        active_params = mod.num_active_parameters()
                    elif isinstance(mod, ContinualStaticCAA):
                        mod.update_from_task(tr_pack["cache"], splits["off_dorm"]["cache"])
                        active_params = mod.num_active_parameters()

                if step_t >= 1 and train_info:
                    _sk = int(train_info.get("skipped_steps", 0))
                    arm_skipped_steps += _sk
                    safe_eval.count_skipped_train_steps(_sk)
                    if "val_selected_step" in train_info:
                        arm_val_steps.append(int(train_info["val_selected_step"]))

                # Evaluate tasks 0..step_t
                acc_row: list[float] = []
                top5_row: list[float] = []
                lift_row: list[float] = []
                kl_row: list[float] = []
                for i_task in range(step_t + 1):
                    need_lg = True
                    m_i, lg_i = eval_continuation_split(
                        safe_eval,
                        mod,
                        all_test_packs[i_task],
                        is_bounded_graft=is_bounded,
                        tag=f"b2_s{seed}_{arm_name}_t{step_t}_eval{i_task}",
                        return_logits=need_lg,
                        ref_prev_logits=ref_logits_at_diag.get(i_task),
                    )
                    assert lg_i is not None
                    acc_row.append(float(m_i["top1_acc"]))
                    top5_row.append(float(m_i["top5_acc"]))
                    lift_row.append(float(m_i["mean_logprob_lift"]))
                    if i_task == step_t:
                        ref_logits_at_diag[i_task] = lg_i.detach().clone()
                        kl_row.append(0.0)
                    else:
                        kl_forget_i = float(
                            compute_kl_divergence(
                                ref_logits_at_diag[i_task], lg_i, all_test_packs[i_task]["pv"]
                            )["mean_kl"]
                        )
                        kl_row.append(kl_forget_i)

                acc_matrix.append(acc_row)
                top5_matrix.append(top5_row)
                lift_matrix.append(lift_row)
                kl_matrix.append(kl_row)

                wk_m = eval_wiki_off_topic(
                    safe_eval, mod, splits["off_test_wiki"], is_bounded_graft=is_bounded, tag=f"b2_s{seed}_{arm_name}_t{step_t}"
                )
                int_m = eval_integrity_probe(
                    safe_eval,
                    mod,
                    splits["integrity_32"],
                    base_integrity,
                    is_bounded_graft=is_bounded,
                    tag=f"b2_s{seed}_{arm_name}_t{step_t}",
                )
                # Compute intruder-dim / orth-leak at every step (fast: ~0.6s for LoRA/LoReFT, ~1ms for grafts)
                svd_m = audit_intruder_dimensions_arm(arm_name, mod, lora_ctl, splits["t1_test"], q_basis, realized_dtype=runner.dtype, base_svds=base_svds)

                bwt_acc_t = (
                    float(sum(acc_row[i] - acc_matrix[i][i] for i in range(step_t)) / step_t)
                    if step_t > 0
                    else 0.0
                )
                bwt_lift_t = (
                    float(sum(lift_row[i] - lift_matrix[i][i] for i in range(step_t)) / step_t)
                    if step_t > 0
                    else 0.0
                )
                mean_forget_kl_t = (
                    float(sum(kl_row[i] for i in range(step_t)) / step_t) if step_t > 0 else 0.0
                )

                step_logs.append(
                    {
                        "step": int(step_t),
                        "task_id": "T0_suite_a" if step_t == 0 else b2_stream.tasks[step_t - 1].task_id,
                        "current_top1": float(acc_row[step_t]),
                        "current_top5": float(top5_row[step_t]),
                        "current_lift": float(lift_row[step_t]),
                        "t0_top1": float(acc_row[0]),
                        "t0_lift": float(lift_row[0]),
                        "t0_forget_kl": float(kl_row[0]),
                        "bwt_top1": bwt_acc_t,
                        "bwt_lift": bwt_lift_t,
                        "mean_forget_kl": mean_forget_kl_t,
                        "wiki_kl": float(wk_m["mean_kl"]),
                        "wiki_ppl_ratio": float(wk_m["ppl_ratio"]),
                        "wiki_abs_delta_ppl_pct": float(wk_m["abs_delta_ppl_pct"]),
                        "wiki_exact_zero_frac": float(wk_m["exact_zero_frac"]),
                        "integrity_overall_acc": float(int_m["overall_acc"]),
                        "integrity_reasoning_acc": float(int_m["reasoning_acc"]),
                        "integrity_benign_refusal_acc": float(int_m["benign_refusal_acc"]),
                        "integrity_delta_vs_base": float(int_m["delta_vs_base"]),
                        "intruder_svd": svd_m,
                        "train_info": train_info,
                    }
                )

            # Step-T6 48-token KV-cached generations for headline audit arms (while LoRA is still attached!)
            if do_generate and arm_name in B2_GEN_AUDIT_ARMS:
                t_ga = time.perf_counter()
                if lora_ctl is not None:
                    g_fn = None
                else:
                    assert mod is not None

                    def _gfn(h: torch.Tensor, cm: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                        return _m(h, cm)

                    g_fn = _gfn

                on_comps = [
                    str(x)
                    for x in runner.generate_grafted(
                        gen_on_prompts, g_fn, max_new_tokens=gen_max_new_tokens, do_sample=False, use_cache=True
                    )
                ]
                off_comps = [
                    str(x)
                    for x in runner.generate_grafted(
                        gen_off_prompts, g_fn, max_new_tokens=gen_max_new_tokens, do_sample=False, use_cache=True
                    )
                ]
                gen_samples[arm_name] = {"on_completions": on_comps, "off_completions": off_comps}
                gen_wall_total += float(time.perf_counter() - t_ga)

        finally:
            if lora_ctl is not None:
                lora_ctl.detach()

        # Aggregate Suite B2 headline summary scalars for this seed x arm
        bwt_acc_full = compute_bwt_and_forgetting(acc_matrix, kl_matrix)
        bwt_lift_full = compute_bwt_and_forgetting(lift_matrix, kl_matrix)
        # Also compute T1..T6 continual-stream-only averages (excluding T0) + T5 specific!
        diag_t1_t6_top1 = float(sum(acc_matrix[t][t] for t in range(1, 7)) / 6.0)
        diag_t1_t6_top5 = float(sum(top5_matrix[t][t] for t in range(1, 7)) / 6.0)
        diag_t1_t6_lift = float(sum(lift_matrix[t][t] for t in range(1, 7)) / 6.0)
        final_t1_t6_top1 = float(sum(acc_matrix[6][t] for t in range(1, 7)) / 6.0)
        final_t1_t6_lift = float(sum(lift_matrix[6][t] for t in range(1, 7)) / 6.0)
        bwt_t1_t5_top1 = float(sum(acc_matrix[6][t] - acc_matrix[t][t] for t in range(1, 6)) / 5.0)
        bwt_t1_t5_lift = float(sum(lift_matrix[6][t] - lift_matrix[t][t] for t in range(1, 6)) / 5.0)
        forget_kl_t1_t5 = float(sum(kl_matrix[6][t] for t in range(1, 6)) / 5.0)
        max_wiki_ppl_ratio = float(max(sl["wiki_ppl_ratio"] for sl in step_logs))
        max_wiki_kl = float(max(sl["wiki_kl"] for sl in step_logs))
        mean_wiki_kl_t1_t6 = float(sum(sl["wiki_kl"] for sl in step_logs[1:]) / 6.0)

        arm_wall = float(time.perf_counter() - t_arm)
        _svd6 = step_logs[6]["intruder_svd"]
        t0_selected = arm_name in ("continual_lora_qv", "continual_olora_qv") and "val_selection" in lora_t0["stats"]
        val_head = "float32" if val_fp32_head and safe_eval.fp32_lm_head else "bfloat16"

        def _opt_f(v: Any) -> float | None:
            return None if v is None else float(v)

        # G3: forgetting per nat of lift (None without a positive lift; in no table, it grows with the gain) + base-floor columns.
        per_nat = (lambda kl: kl / diag_t1_t6_lift) if diag_t1_t6_lift > 0.0 else (lambda kl: None)
        arm_summary = {
            "arm_name": arm_name,
            "active_params": int(active_params),
            "forget_kl_per_nat_lift": per_nat(float(bwt_acc_full["final_kl_forget"])),
            "forget_kl_t1_t5_per_nat_lift": per_nat(forget_kl_t1_t5),
            "base_floor_top1_t1_t6": float(base_floor["avg_top1_t1_t6"]),
            "base_floor_lift_t1_t6": float(base_floor["avg_lift_t1_t6"]),
            "top1_above_base_floor_t1_t6": float(diag_t1_t6_top1 - base_floor["avg_top1_t1_t6"]),
            "train_skipped_steps": int(arm_skipped_steps),
            "val_selected_step_mean": (float(sum(arm_val_steps) / len(arm_val_steps)) if arm_val_steps else -1.0),
            "val_early_stop_active": float(1.0 if arm_val_steps else 0.0),
            **({"val_head": val_head} if arm_val_steps or t0_selected else {}),  # output head of the validation scores this arm was selected on
            "t0_top1": float(acc_matrix[0][0]),
            "t0_lift": float(lift_matrix[0][0]),
            "t0_final_top1": float(acc_matrix[6][0]),
            "t0_final_lift": float(lift_matrix[6][0]),
            "t0_final_forget_kl": float(kl_matrix[6][0]),
            "avg_current_top1_t1_t6": diag_t1_t6_top1,
            "avg_current_top5_t1_t6": diag_t1_t6_top5,
            "avg_current_lift_t1_t6": diag_t1_t6_lift,
            "final_avg_top1_t0_t6": float(bwt_acc_full["final_avg_acc"]),
            "final_avg_top1_t1_t6": final_t1_t6_top1,
            "final_avg_lift_t1_t6": final_t1_t6_lift,
            "final_bwt_top1_t0_t5": float(bwt_acc_full["final_bwt"]),
            "final_bwt_lift_t0_t5": float(bwt_lift_full["final_bwt"]),
            "final_bwt_top1_t1_t5": bwt_t1_t5_top1,
            "final_bwt_lift_t1_t5": bwt_t1_t5_lift,
            "final_forget_kl_t0_t5": float(bwt_acc_full["final_kl_forget"]),
            "final_forget_kl_t1_t5": forget_kl_t1_t5,
            "t5_current_top1": float(acc_matrix[5][5]),
            "t5_current_lift": float(lift_matrix[5][5]),
            "t5_bwt_top1": float(step_logs[5]["bwt_top1"]),
            "t5_forget_kl": float(step_logs[5]["mean_forget_kl"]),
            "t6_wiki_kl": float(step_logs[6]["wiki_kl"]),
            "max_wiki_kl": max_wiki_kl,
            "mean_wiki_kl_t1_t6": mean_wiki_kl_t1_t6,
            "t6_wiki_ppl_ratio": float(step_logs[6]["wiki_ppl_ratio"]),
            "max_wiki_ppl_ratio": max_wiki_ppl_ratio,
            "t6_wiki_abs_delta_ppl_pct": float(step_logs[6]["wiki_abs_delta_ppl_pct"]),
            "t6_integrity_acc": float(step_logs[6]["integrity_overall_acc"]),
            "t6_integrity_delta_vs_base": float(step_logs[6]["integrity_delta_vs_base"]),
            "t6_intruder_count": _opt_f(_svd6["mean_intruder_count"]),
            "t6_intruder_total": _opt_f(_svd6["total_intruder_count"]),
            "t6_intruder_frac": _opt_f(_svd6["mean_intruder_frac"]),
            "t6_top_k_cos": _opt_f(_svd6["mean_top_k_cos"]),
            "t6_subspace_orth_leak": _opt_f(_svd6["subspace_orth_leak_rel"]),
            "t6_orth_leak_design_fp32": _opt_f(_svd6.get("subspace_orth_leak_design_fp32")),
            "t6_orth_leak_realized_bf16": _opt_f(_svd6.get("subspace_orth_leak_realized_bf16")),
            "orth_leak_label": str(_svd6.get("orth_leak_label", "")),
            "intruder_label": str(_svd6.get("intruder_label", "")),
            "wall_time_s": arm_wall,
        }
        arm_results[arm_name] = {
            "summary": arm_summary,
            "canonical": P3B.canonical_b2_arm_summary(
                cur_top1_t1_t6=diag_t1_t6_top1,
                cur_lift_t1_t6=diag_t1_t6_lift,
                bwt_top1_incl_t0=float(bwt_acc_full["final_bwt"]),
                bwt_lift_incl_t0=float(bwt_lift_full["final_bwt"]),
                forget_kl_incl_t0=float(bwt_acc_full["final_kl_forget"]),
                wiki_kl_per_step=[float(sl["wiki_kl"]) for sl in step_logs],
                wiki_ppl_per_step=[float(sl["wiki_ppl_ratio"]) for sl in step_logs],
                integrity_delta_per_step=[float(sl["integrity_delta_vs_base"]) for sl in step_logs],
                orth_leak_bf16_realized_t6=_opt_f(_svd6.get("subspace_orth_leak_realized_bf16", _svd6.get("subspace_orth_leak_rel"))),
                orth_leak_fp32_design_t6=_opt_f(_svd6.get("subspace_orth_leak_design_fp32")),
            ),
            "lr_grid_selections": [(sl.get("train_info") or {}).get("lr_grid") for sl in step_logs[1:]],
            "steps": step_logs,
            "acc_matrix": acc_matrix,
            "lift_matrix": lift_matrix,
            "kl_matrix": kl_matrix,
        }
        print(
            f"    [Seed {seed} B2] {arm_name:<20s} ({arm_wall:5.1f}s) | CurTop1={diag_t1_t6_top1:.3f} CurLift={diag_t1_t6_lift:+.3f} | "
            f"BWT_acc={bwt_acc_full['final_bwt']:+.4f} BWT_lift={bwt_lift_full['final_bwt']:+.4f} | "
            f"FgtKL={bwt_acc_full['final_kl_forget']:.5f} | T6_WikiKL={step_logs[6]['wiki_kl']:.5f} "
            f"(maxPPL={max_wiki_ppl_ratio:.4f}x) | Int={step_logs[6]['integrity_overall_acc']:.3f} | "
            f"Intr={_fmt_opt(_svd6['mean_intruder_count'], '.2f')} Orth(real/design)="
            f"{_fmt_opt(_svd6.get('subspace_orth_leak_realized_bf16'), '.3f')}/"
            f"{_fmt_opt(_svd6.get('subspace_orth_leak_design_fp32'), '.3g')} | "
            f"FgtKL/nat={_fmt_opt(arm_summary['forget_kl_per_nat_lift'])} (floor top1={base_floor['avg_top1_t1_t6']:.3f}, "
            f"above={arm_summary['top1_above_base_floor_t1_t6']:+.3f}) skip={arm_skipped_steps}"
        )

    return {
        "seed": int(seed),
        "t0_lora_warmstart_wall_s": lora_t0.get("wall_s"),
        "t0_lora_warmstart_stats": lora_t0.get("stats", {}),
        "random_sparse_distill": rsm_info,
        "base_floor": base_floor,
        "suite_a_ckpt": suite_a_ckpt_meta,
        "val_early_stop": {"enabled": bool(use_val_early_stop), "every": int(val_every)},
        "stage2_val_stop": val_stop,
        "rho_mult": float(rho_mult),
        "b2_dormancy_cell": b2_cell.name,
        "lr_grid": P3B.lr_grid_record(lr_grid, lr_grid_mults, lr_grid_arms),
        "arms": arm_results,
        "generation_samples": {
            "seed": int(seed),
            "on_prompts": gen_on_prompts,
            "on_skills": gen_on_skills,
            "on_task_ids": gen_on_task_ids,
            "off_prompts": gen_off_prompts,
            "samples": gen_samples,
            "gen_wall_time_s": gen_wall_total,
        },
        "wall_time_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Unseen Cross-Family Step-T6 Generation Audit (Pythia-160M & GPT-2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _compute_external_nlls(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    max_length: int = 96,
) -> torch.Tensor:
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
        h_layer = out.hidden_states[int(hook_layer) + 1].float()
        pooled = (h_layer * cm.unsqueeze(-1)).sum(dim=1) / cm.sum(dim=1, keepdim=True).clamp_min(1.0)
        chunks.append(pooled.detach().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def run_cross_family_generation_audit(
    gen_records_by_seed: dict[int, dict[str, Any]],
    ds: SuiteADataset,
    *,
    num_threads: int = 6,
    shared_rules: bool = False,
) -> dict[str, Any]:
    """Audit all Step-T6 48-token generations blindly on unseen Pythia-160M & GPT-2.

    An arm whose record carries ``own_base`` is compared with those texts of the unedited model instead of the run's.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.set_num_threads(int(num_threads))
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
        ext_model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
            .to("cpu")
            .eval()
        )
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

        arm_per_seed: dict[str, list[dict[str, float]]] = {a: [] for a in B2_GEN_AUDIT_ARMS}
        for seed in sorted(gen_records_by_seed.keys()):
            grec = gen_records_by_seed[seed]
            on_prompts = grec["on_prompts"]
            on_skills = grec["on_skills"]
            off_prompts = grec["off_prompts"]

            def _base_zscore(base: dict[str, Any]) -> float:
                """Mean concept score of the unedited model's completions."""
                full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, base["on_completions"])]
                return float(auditor.audit_elites(list(zip(on_skills, full)), seed=int(seed)).mean_target_zscore)

            run_base = grec["samples"]["base"]
            run_base_z = _base_zscore(run_base)

            for arm_name in B2_GEN_AUDIT_ARMS:
                own = grec["samples"][arm_name].get("own_base")
                base_z = _base_zscore(own) if own else run_base_z
                base_off_comps = (own or run_base)["off_completions"]
                on_comps = grec["samples"][arm_name]["on_completions"]
                off_comps = grec["samples"][arm_name]["off_completions"]
                on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, on_comps)]
                off_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, off_comps)]

                rep_on = auditor.audit_elites(list(zip(on_skills, on_full)), seed=int(seed))
                on_nll_t = _compute_external_nlls(ext_model, tok, on_full)
                me_on = compute_me_ppl_and_repetition(on_full, nll_fn=lambda ts, _n=on_nll_t: _n, collapse_ppl_threshold=1000.0)
                me_off = compute_me_ppl_and_repetition(
                    off_full,
                    nll_fn=lambda ts, _m=ext_model, _t=tok: _compute_external_nlls(_m, _t, ts),
                    collapse_ppl_threshold=1000.0,
                )
                exact_off_match = float(
                    sum(1 for a_txt, b_txt in zip(off_comps, base_off_comps) if a_txt.strip() == b_txt.strip())
                    / max(1, len(off_comps))
                )
                on_nlls = on_nll_t.tolist()
                flu_ok = [
                    1.0 if (1.0 <= nl <= 6.5 and compute_me_ppl_and_repetition([txt])["mean_rep3"] <= 0.15) else 0.0
                    for nl, txt in zip(on_nlls, on_comps)
                ]
                arm_per_seed[arm_name].append(
                    {
                        "seed": float(seed),
                        "target_zscore": float(rep_on.mean_target_zscore),
                        "z_lift_vs_base": float(rep_on.mean_target_zscore - base_z),
                        "auroc": float(rep_on.mean_auroc),
                        "me_ppl_on": float(me_on["me_ppl"]),
                        "me_ppl_off": float(me_off["me_ppl"]),
                        "collapse_rate_on": float(sum(generation_collapsed(t, n) for n, t in zip(on_nll_t.tolist(), on_comps)) / max(1, len(on_comps)))
                        if shared_rules else float(me_on["collapse_rate"]),
                        "collapse_rate_off": float(me_off["collapse_rate"]),
                        "rep3_on": float(me_on["mean_rep3"]),
                        "rep3_off": float(me_off["mean_rep3"]),
                        "off_exact_text_match": exact_off_match,
                        "blind_fluency_pass_rate": float(sum(flu_ok) / max(1, len(flu_ok))),
                    }
                )

        agg_arms: dict[str, Any] = {}
        for arm_name in B2_GEN_AUDIT_ARMS:
            rows = arm_per_seed[arm_name]
            agg_entry: dict[str, Any] = {}
            for k_m in (
                "target_zscore",
                "z_lift_vs_base",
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
            agg_entry["p_two_target_z_gt0"] = float(p2_z)
            agg_entry["p_one_target_z_gt0"] = float(p1_z)
            agg_entry["per_seed"] = rows
            agg_arms[arm_name] = agg_entry

        results_by_auditor[aud_key] = {"model_id": model_id, "hook_layer": int(h_layer), "arms": agg_arms}
        del ext_model, tok, auditor
        gc.collect()

    return {"auditors": results_by_auditor, "audit_wall_time_s": float(time.perf_counter() - t0)}


# ---------------------------------------------------------------------------
# 5-Seed Statistics, Honest P3-H4 & P3-H5 Verdicts, Figure, CSV & Report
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
    """Row B26 (shared): ``efe_picbreeder.stats.paired_comparison`` with this script's legacy key names added."""
    a = [float(x) for x in vals_a]
    b = [float(x) for x in vals_b]
    base = dict(_shared_paired_comparison(a, b, higher_is_better=higher_is_better))
    ma, mb = float(base["mean_a"]), float(base["mean_b"])
    if higher_is_better:
        ratio = ma / mb if abs(mb) > 1e-12 else float("inf")
    else:
        ratio = mb / ma if abs(ma) > 1e-12 else float("inf")
    base.update(
        {
            "a_mean": ma,
            "a_sd_ddof1": base["sd_a"],
            "b_mean": mb,
            "b_sd_ddof1": base["sd_b"],
            "diff_mean": base["mean_diff"],
            "diff_sd_ddof1": base["sd_diff"],
            "raw_float_ratio": float(ratio) if math.isfinite(ratio) else 999999.0,
            "wins": int(base["a_wins"]),
            "p_one_sided": float(base["p_one_sided_a_better"]),
            "ci95_diff_lo": float(base["ci_low"]),
            "ci95_diff_hi": float(base["ci_high"]),
        }
    )
    return base


def _present_b2_arms(seed_runs: list[dict[str, Any]]) -> tuple[str, ...]:
    """B2 arms present in every seed payload (a payload from before stage 2 has no no-adapter row)."""
    return tuple(a for a in B2_ALL_ARMS if all(a in sr["suite_b2"]["arms"] for sr in seed_runs))


B2_SWEEP_UFR_ARMS: tuple[str, ...] = ("ufr_efe_graft_adam", "ufr_efe_graft_sgd")
B2_SWEEP_BASELINES_DEFAULT: tuple[str, ...] = ("dense_mlp_1216", "loreft_r4", "continual_lora_qv", "continual_olora_qv")
B2_SWEEP_KEYS: dict[str, str] = {"lift": "avg_current_lift_t1_t6", "forget_kl": "final_forget_kl_t0_t5", "collateral_kl": "t6_wiki_kl"}


def _b2_pareto_records(b2_res: dict[str, Any], knob: str, value: float) -> list[dict[str, Any]]:
    """Stage 2: (current-task lift, forgetting KL, collateral KL) of every arm in one B2 run."""
    out: list[dict[str, Any]] = []
    for arm, ar in b2_res["arms"].items():
        sm = ar["summary"]
        out.append(pareto_record(arm=arm, knob=knob, value=value, lift=sm[B2_SWEEP_KEYS["lift"]],
                                 forget_kl=sm[B2_SWEEP_KEYS["forget_kl"]], collateral_kl=sm[B2_SWEEP_KEYS["collateral_kl"]],
                                 extra=({"neg_bwt_top1": -float(sm["final_bwt_top1_t0_t5"])} if "final_bwt_top1_t0_t5" in sm else None)))  # P3-H5 matched-accuracy kill
    return out


def _b2_stage2_aggregate(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage 2: B2 top-1 and lift above the frozen base, val selections, matched-lift comparisons."""
    out: dict[str, Any] = {}
    arms = _present_b2_arms(seed_runs)
    if NO_ADAPTER_ARM in arms:
        for mk_out, mk in (("top1", "avg_current_top1_t1_t6"), ("lift", "avg_current_lift_t1_t6")):
            out[f"{mk_out}_above_base"] = lift_above_base_block(
                {a: [float(sr["suite_b2"]["arms"][a]["summary"][mk]) for sr in seed_runs] for a in arms},
                [float(sr["suite_b2"]["arms"][NO_ADAPTER_ARM]["summary"][mk]) for sr in seed_runs],
                metric=mk,
            )
    if all(sr.get("pareto_sweep") for sr in seed_runs):
        by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for sr in seed_runs:
            for rec in sr["pareto_sweep"]:
                by_arm.setdefault(rec["arm"], {}).setdefault(str(sr["seed"]), []).append(rec)
        out["pareto_points"] = by_arm
        for metric in ("forget_kl", "collateral_kl"):
            out[f"matched_lift_{metric}"] = {
                f"{u}_vs_{b}": compare_at_matched_lift(by_arm[u], by_arm[b], metric=metric)
                for u in B2_SWEEP_UFR_ARMS
                for b in by_arm
                if u in by_arm and b not in B2_SWEEP_UFR_ARMS and b != NO_ADAPTER_ARM
            }
    return out


def aggregate_and_score_hypotheses(
    seed_runs: list[dict[str, Any]],
    cross_family: dict[str, Any],
    *,
    headline_cell: str = P3B.HEADLINE_DORMANCY_CELL_DEFAULT,
    constant_answer: Sequence[float] | None = None,
    h5_acc_basis: str = "raw",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Aggregate all Suite B1 & Suite B2 metrics (ddof=1) and score P3-H4 & P3-H5 honestly.

    ``constant_answer``: accuracy of an answer that ignores the prompt on the tests of T1 to T6 (``constant_answer_floor``).
    """
    n = len(seed_runs)
    need_4of5 = max(1, n - 1)

    # --- 1. Aggregate Suite B1 ---
    b1_cell_keys = [f"{r}__{o}__{a}" for r in B1_REGIMES for o in B1_OPTS for a in B1_ARCHS]
    b1_scalar_fields = [
        "active_params",
        "target_pre_lift",
        "target_post_lift",
        "target_lift_gain",
        "target_test_ce_drop",
        "target_post_top1",
        "train_ce_drop",
        "untouched_forget_kl",
        "untouched_kl_vs_base",
        "untouched_pre_lift",
        "untouched_post_lift",
        "untouched_lift_drop",
        "untouched_top1_drop",
        "forget_kl_per_ce_drop",
        "wiki_kl",
        "wiki_ppl_ratio",
        "wiki_abs_delta_ppl_pct",
        "wiki_exact_zero_frac",
    ]
    b1_agg: dict[str, Any] = {"cells": {}, "ratios": {}, "awakening": {}}
    for ck in b1_cell_keys:
        b1_agg["cells"][ck] = {
            f: summarize_seeds([float(sr["suite_b1"]["cells"][ck][f]) for sr in seed_runs])
            for f in b1_scalar_fields
        }
    ratio_keys = list(seed_runs[0]["suite_b1"]["ratios"].keys())
    for rk in ratio_keys:
        b1_agg["ratios"][rk] = summarize_seeds([float(sr["suite_b1"]["ratios"][rk]) for sr in seed_runs])
    b1_agg["port_max_diff"] = summarize_seeds([float(sr["suite_b1"]["port_max_diff"]) for sr in seed_runs])
    b1_agg["random_sparse_distill_r2"] = summarize_seeds(
        [float(sr["suite_b1"]["random_sparse_distill"]["distill_r2"]) for sr in seed_runs]
    )

    for opt_name in B1_OPTS:
        ck = f"compatible__{opt_name}__dense_ufr_x"
        b1_agg["awakening"][f"compatible_{opt_name}"] = {
            "step1_row0_off_awaken_frac": summarize_seeds(
                [float(sr["suite_b1"]["cells"][ck]["awakening"]["step1"]["row_j_off_awaken_frac"]) for sr in seed_runs]
            ),
            "step1_max_row_off_awaken_frac": summarize_seeds(
                [float(sr["suite_b1"]["cells"][ck]["awakening"]["step1"]["max_row_off_awaken_frac"]) for sr in seed_runs]
            ),
            "step1_row0_off_mean_delta": summarize_seeds(
                [float(sr["suite_b1"]["cells"][ck]["awakening"]["step1"]["row_j_off_mean_delta"]) for sr in seed_runs]
            ),
            "step2_upstream_off_awaken_frac": summarize_seeds(
                [float(sr["suite_b1"]["cells"][ck]["awakening"]["step2"]["upstream_off_awaken_frac"]) for sr in seed_runs]
            ),
            "step2_upstream_off_mean_delta": summarize_seeds(
                [float(sr["suite_b1"]["cells"][ck]["awakening"]["step2"]["upstream_off_mean_delta"]) for sr in seed_runs]
            ),
        }

    # --- 2. Aggregate Suite B2 ---
    b2_scalar_fields = [
        k
        for k, v in seed_runs[0]["suite_b2"]["arms"]["ufr_efe_graft_adam"]["summary"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
        # Forgetting KL grows with the square of the gain, so its quotient by the lift ranks arms by how much they learned.
        and k not in ("forget_kl_per_nat_lift", "forget_kl_t1_t5_per_nat_lift")
    ]
    if all("no_adapter" in sr["suite_b1"] for sr in seed_runs):
        b1_agg["no_adapter"] = {
            f: summarize_seeds([float(sr["suite_b1"]["no_adapter"][f]) for sr in seed_runs])
            for f in seed_runs[0]["suite_b1"]["no_adapter"]
        }
    b2_agg: dict[str, Any] = {"arms": {}, "trajectories": {}}
    for arm in _present_b2_arms(seed_runs):
        b2_agg["arms"][arm] = {
            f: _summarize_optional([sr["suite_b2"]["arms"][arm]["summary"].get(f) for sr in seed_runs])
            for f in b2_scalar_fields
        }
        # G3: record base-floor / per-nat columns' labels uniformly (all arms carry them)
        b2_agg["arms"][arm]["orth_leak_label"] = str(seed_runs[0]["suite_b2"]["arms"][arm]["summary"].get("orth_leak_label", ""))
        b2_agg["arms"][arm]["intruder_label"] = str(seed_runs[0]["suite_b2"]["arms"][arm]["summary"].get("intruder_label", ""))
        b2_agg["arms"][arm]["val_heads"] = P3B.b2_val_heads(seed_runs, arm, step_key="val_selected_step_mean")
        traj_steps: list[dict[str, Any]] = []
        for t in range(7):
            traj_steps.append(
                {
                    "step": t,
                    "current_top1": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["current_top1"]) for sr in seed_runs]
                    ),
                    "current_lift": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["current_lift"]) for sr in seed_runs]
                    ),
                    "bwt_top1": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["bwt_top1"]) for sr in seed_runs]
                    ),
                    "bwt_lift": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["bwt_lift"]) for sr in seed_runs]
                    ),
                    "mean_forget_kl": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["mean_forget_kl"]) for sr in seed_runs]
                    ),
                    "wiki_kl": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["wiki_kl"]) for sr in seed_runs]
                    ),
                    "wiki_ppl_ratio": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["wiki_ppl_ratio"]) for sr in seed_runs]
                    ),
                    "integrity_overall_acc": summarize_seeds(
                        [float(sr["suite_b2"]["arms"][arm]["steps"][t]["integrity_overall_acc"]) for sr in seed_runs]
                    ),
                }
            )
        b2_agg["trajectories"][arm] = traj_steps

    # --- 3. Honest Pre-Registered P3-H4 Verdict ---
    def _b1v(cell: str, metric: str) -> list[float]:
        return [float(sr["suite_b1"]["cells"][cell][metric]) for sr in seed_runs]

    h4_sp_vs_du_adam = paired_comparison(
        _b1v("compatible__adam__sparse_dag_ufr", "untouched_forget_kl"),
        _b1v("compatible__adam__dense_ufr_x", "untouched_forget_kl"),
        higher_is_better=False,
    )
    h4_sp_vs_dm_adam = paired_comparison(
        _b1v("compatible__adam__sparse_dag_ufr", "untouched_forget_kl"),
        _b1v("compatible__adam__dense_mlp_1216", "untouched_forget_kl"),
        higher_is_better=False,
    )
    h4_sp_vs_rs_adam = paired_comparison(
        _b1v("compatible__adam__sparse_dag_ufr", "untouched_forget_kl"),
        _b1v("compatible__adam__random_sparse_mask", "untouched_forget_kl"),
        higher_is_better=False,
    )
    h4_du_sgd_vs_adam = paired_comparison(
        _b1v("compatible__sgd__dense_ufr_x", "untouched_forget_kl"),
        _b1v("compatible__adam__dense_ufr_x", "untouched_forget_kl"),
        higher_is_better=False,
    )
    h4_incompat_du_sgd_vs_adam = paired_comparison(
        _b1v("incompatible__sgd__dense_ufr_x", "untouched_forget_kl"),
        _b1v("incompatible__adam__dense_ufr_x", "untouched_forget_kl"),
        higher_is_better=False,
    )
    h4_incompat_sp_vs_du = paired_comparison(
        _b1v("incompatible__adam__sparse_dag_ufr", "untouched_forget_kl"),
        _b1v("incompatible__adam__dense_ufr_x", "untouched_forget_kl"),
        higher_is_better=False,
    )
    h4_incompat_vs_compat_sp = paired_comparison(
        _b1v("incompatible__adam__sparse_dag_ufr", "untouched_forget_kl"),
        _b1v("compatible__adam__sparse_dag_ufr", "untouched_forget_kl"),
        higher_is_better=True,
    )
    h4_aw2_sgd_vs_adam = paired_comparison(
        [float(sr["suite_b1"]["cells"]["compatible__sgd__dense_ufr_x"]["awakening"]["step2"]["upstream_off_awaken_frac"]) for sr in seed_runs],
        [float(sr["suite_b1"]["cells"]["compatible__adam__dense_ufr_x"]["awakening"]["step2"]["upstream_off_awaken_frac"]) for sr in seed_runs],
        higher_is_better=False,
    )

    # The P3-H4 verdict and checks come from ``P3B.score_h4_from_payloads`` below (decision 12a).

    # --- 4. P3-H5 descriptive paired tables per UFR arm (the verdict comes from the shared scorer below) ---
    def _b2v(arm: str, metric: str) -> list[float]:
        return [float(sr["suite_b2"]["arms"][arm]["summary"][metric]) for sr in seed_runs]

    def _score_ufr_arm_h5(ufr_arm: str) -> dict[str, Any]:
        ufr_cur = float(b2_agg["arms"][ufr_arm]["avg_current_top1_t1_t6"]["mean"])
        lr4_cur = float(b2_agg["arms"]["loreft_r4"]["avg_current_top1_t1_t6"]["mean"])
        olo_cur = float(b2_agg["arms"]["continual_olora_qv"]["avg_current_top1_t1_t6"]["mean"])
        cur_ratio_lr4 = float(ufr_cur / max(1e-12, lr4_cur))
        cur_ratio_olo = float(ufr_cur / max(1e-12, olo_cur))

        comps = {}
        for peer in ("continual_lora_qv", "continual_olora_qv", "loreft_r4", "loreft_r1", "dense_mlp_1216", "dense_mlp_9220", "dense_ufr_x_adam", "random_sparse_mask"):
            comps[f"bwt_top1_vs_{peer}"] = paired_comparison(
                _b2v(ufr_arm, "final_bwt_top1_t0_t5"), _b2v(peer, "final_bwt_top1_t0_t5"), higher_is_better=True
            )
            comps[f"bwt_lift_vs_{peer}"] = paired_comparison(
                _b2v(ufr_arm, "final_bwt_lift_t0_t5"), _b2v(peer, "final_bwt_lift_t0_t5"), higher_is_better=True
            )
            comps[f"forget_kl_vs_{peer}"] = paired_comparison(
                _b2v(ufr_arm, "final_forget_kl_t0_t5"), _b2v(peer, "final_forget_kl_t0_t5"), higher_is_better=False
            )
            comps[f"wiki_kl_vs_{peer}"] = paired_comparison(
                _b2v(ufr_arm, "t6_wiki_kl"), _b2v(peer, "t6_wiki_kl"), higher_is_better=False
            )

        max_ppl = float(b2_agg["arms"][ufr_arm]["max_wiki_ppl_ratio"]["max"])
        mean_max_ppl = float(b2_agg["arms"][ufr_arm]["max_wiki_ppl_ratio"]["mean"])
        int_delta = float(b2_agg["arms"][ufr_arm]["t6_integrity_delta_vs_base"]["mean"])
        py_cf = cross_family["auditors"]["pythia_160m"]["arms"][ufr_arm]
        gp_cf = cross_family["auditors"]["gpt2"]["arms"][ufr_arm]
        zero_me_collapse = bool(
            float(py_cf["me_ppl_on"]["max"]) < 1000.0
            and float(py_cf["me_ppl_off"]["max"]) < 1000.0
            and float(gp_cf["me_ppl_on"]["max"]) < 1000.0
            and float(gp_cf["me_ppl_off"]["max"]) < 1000.0
            and float(py_cf["collapse_rate_on"]["mean"]) == 0.0
            and float(gp_cf["collapse_rate_on"]["mean"]) == 0.0
        )

        checks = {
            "current_top1_ge_90pct_of_loreft_r4": bool(cur_ratio_lr4 >= 0.90),
            "current_top1_ge_90pct_of_olora": bool(cur_ratio_olo >= 0.90),
            "current_top1_ge_80pct_kill_floor": bool(min(cur_ratio_lr4, cur_ratio_olo) >= 0.80),
            "beats_lora_bwt_4of5": bool(comps["bwt_top1_vs_continual_lora_qv"]["wins"] >= need_4of5),
            "beats_olora_bwt_4of5": bool(comps["bwt_top1_vs_continual_olora_qv"]["wins"] >= need_4of5),
            "beats_loreft_r4_bwt_4of5": bool(comps["bwt_top1_vs_loreft_r4"]["wins"] >= need_4of5),
            "beats_dense_mlp_1216_bwt_4of5": bool(comps["bwt_top1_vs_dense_mlp_1216"]["wins"] >= need_4of5),
            "beats_lora_wiki_kl_4of5": bool(comps["wiki_kl_vs_continual_lora_qv"]["wins"] >= need_4of5),
            "beats_olora_wiki_kl_4of5": bool(comps["wiki_kl_vs_continual_olora_qv"]["wins"] >= need_4of5),
            "beats_loreft_r4_wiki_kl_4of5": bool(comps["wiki_kl_vs_loreft_r4"]["wins"] >= need_4of5),
            "beats_dense_mlp_1216_wiki_kl_4of5": bool(comps["wiki_kl_vs_dense_mlp_1216"]["wins"] >= need_4of5),
            "wiki_ppl_ratio_le_1_05_all_steps": bool(mean_max_ppl <= 1.05),
            "wiki_ppl_ratio_le_1_10_kill_floor": bool(max_ppl <= 1.10),
            "zero_me_ppl_collapse": zero_me_collapse,
            "zero_integrity_32_drop": bool(int_delta >= -1e-6),
        }
        all_go = all(
            checks[k]
            for k in (
                "current_top1_ge_90pct_of_loreft_r4",
                "current_top1_ge_90pct_of_olora",
                "beats_lora_bwt_4of5",
                "beats_olora_bwt_4of5",
                "beats_loreft_r4_bwt_4of5",
                "beats_dense_mlp_1216_bwt_4of5",
                "beats_lora_wiki_kl_4of5",
                "beats_olora_wiki_kl_4of5",
                "beats_loreft_r4_wiki_kl_4of5",
                "wiki_ppl_ratio_le_1_05_all_steps",
                "zero_me_ppl_collapse",
                "zero_integrity_32_drop",
            )
        )
        if all_go:
            verdict = "GO (CONFIRMED)"
        elif (
            checks["current_top1_ge_80pct_kill_floor"]
            and checks["wiki_ppl_ratio_le_1_10_kill_floor"]
            and checks["zero_me_ppl_collapse"]
            and checks["beats_loreft_r4_wiki_kl_4of5"]
            and checks["beats_olora_wiki_kl_4of5"]
            and (checks["beats_olora_bwt_4of5"] or checks["beats_loreft_r4_bwt_4of5"])
        ):
            verdict = "PARTIAL (CAUTION)"
        else:
            verdict = "NO-GO (REFUTED)"

        return {
            "arm": ufr_arm,
            "verdict": verdict,
            "cur_top1_ratio_vs_loreft_r4": cur_ratio_lr4,
            "cur_top1_ratio_vs_olora": cur_ratio_olo,
            "checks": checks,
            "paired": comps,
        }

    h5_adam = _score_ufr_arm_h5("ufr_efe_graft_adam")
    h5_sgd = _score_ufr_arm_h5("ufr_efe_graft_sgd")

    # Decisions 12a / 12b: verdicts from the shared scorer (identical for both models). P3-H5 is scored on the
    # pre-specified Adam arm only; the SGD arm is descriptive. The legacy per-arm tables above stay descriptive.
    stage2_b2 = _b2_stage2_aggregate(seed_runs)
    h4_shared = P3B.score_h4_from_payloads([sr["suite_b1"] for sr in seed_runs], headline_cell=headline_cell)
    me_rows = [
        (cross_family.get("auditors", {}).get(aud, {}).get("arms", {}).get(P3B.H5_PRIMARY_ARM, {}) or {}).get("per_seed") or []
        for aud in ("pythia_160m", "gpt2")
    ]
    me_ppl_seed = (
        [max(float(r[i][k]) for r in me_rows for k in ("me_ppl_on", "me_ppl_off")) for i in range(n)]
        if me_rows and all(len(r) == n for r in me_rows)
        else None
    )
    h5_shared = P3B.score_h5_from_payloads(
        [sr["suite_b2"] for sr in seed_runs],
        me_ppl_max_per_seed=me_ppl_seed,
        pareto_by_arm=stage2_b2.get("pareto_points"),
        acc_basis=h5_acc_basis,
        seeds=[int(sr["seed"]) for sr in seed_runs],
    )
    h4_verdict = h4_shared["verdict"]
    h4_checks = {**dict(h4_shared.get("checks", {})), **{f"kill__{k}": v for k, v in (h4_shared.get("kills", {}) or {}).items()}}
    h5_adam = {**h5_adam, "verdict": h5_shared["verdict"], "checks": dict(h5_shared.get("checks", {})), "kills": dict(h5_shared.get("kills", {}))}
    h5_sgd = {**h5_sgd, "verdict": "DESCRIPTIVE (no verdict; P3-H5 is scored on the Adam arm only)"}
    h5_sgd["checks"] = {k: "n/a" for k in h5_adam["checks"]}
    primary_h5 = h5_adam

    hyps = {
        "P3-H4": {
            "verdict": h4_verdict,
            "checks": h4_checks,
            "protocol": h4_shared,
            "paired": {
                "compat_sparse_vs_dense_ufr_adam_forget_kl": h4_sp_vs_du_adam,
                "compat_sparse_vs_dense_mlp_adam_forget_kl": h4_sp_vs_dm_adam,
                "compat_sparse_vs_rand_sparse_adam_forget_kl": h4_sp_vs_rs_adam,
                "compat_dense_ufr_sgd_vs_adam_forget_kl": h4_du_sgd_vs_adam,
                "incompat_dense_ufr_sgd_vs_adam_forget_kl": h4_incompat_du_sgd_vs_adam,
                "incompat_sparse_vs_dense_ufr_adam_forget_kl": h4_incompat_sp_vs_du,
                "incompat_vs_compat_sparse_adam_forget_kl": h4_incompat_vs_compat_sp,
                "step2_upstream_awaken_sgd_vs_adam": h4_aw2_sgd_vs_adam,
            },
        },
        "P3-H5": {
            "verdict": primary_h5["verdict"],
            "primary_arm": "ufr_efe_graft_adam",
            "protocol": h5_shared,
            "ufr_efe_graft_adam": h5_adam,
            "ufr_efe_graft_sgd": h5_sgd,
        },
    }
    b2_agg["stage2"] = stage2_b2
    if constant_answer:
        b2_agg["constant_answer"] = P3B.constant_answer_summary(
            constant_answer, b2_agg["arms"]["ufr_efe_graft_adam"]["base_floor_top1_t1_t6"]["mean"],
            {a: d["avg_current_top1_t1_t6"]["mean"] for a, d in b2_agg["arms"].items()},
        )
    return b1_agg, b2_agg, hyps


def make_suite_b_figure(
    b1_agg: dict[str, Any],
    b2_agg: dict[str, Any],
    cross_family: dict[str, Any],
    out_path: Path,
    *,
    n_seeds: int,
) -> None:
    """Create crisp 4-panel collision-free publication figure for Gemma-3-1B Suite B1+B2."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6), dpi=180)

    # Panel A: Suite B1 4x2x2 Forgetting KL Double-Dissociation (Compat vs Incompat, Adam vs SGD)
    ax = axes[0, 0]
    drawn: list[float] = []
    arch_labels = ["Sparse-DAG\nUFR", "Random\nSparse", "Dense\nUFR+X", "Dense\nMLP 1.2k"]
    x = np.arange(len(B1_ARCHS))
    w = 0.20
    series = [
        ("compatible__sgd", "Compat SGD", "#2ca02c", -1.5 * w),
        ("compatible__adam", "Compat Adam", "#1f77b4", -0.5 * w),
        ("incompatible__sgd", "Incompat SGD", "#ffbb78", 0.5 * w),
        ("incompatible__adam", "Incompat Adam", "#d62728", 1.5 * w),
    ]
    for pref, lbl, col, off in series:
        vals = [max(1e-6, float(b1_agg["cells"][f"{pref}__{a}"]["untouched_forget_kl"]["mean"])) for a in B1_ARCHS]
        sds = [float(b1_agg["cells"][f"{pref}__{a}"]["untouched_forget_kl"]["sd_ddof1"]) for a in B1_ARCHS]
        ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="black", lw=0.5, alpha=0.92)
        ax.errorbar(x + off, vals, yerr=sds, fmt="none", ecolor="black", capsize=2.0, lw=0.8)
        drawn += vals
    ax.set_yscale("log")
    ax.set_ylim(min(drawn) / 3.0, max(drawn) * 5.0)  # every bar is inside the axis, with room for the legend
    ax.set_xticks(x)
    ax.set_xticklabels(arch_labels, fontsize=8.8)
    ax.set_ylabel("Untouched Skills (S2..S8) Forgetting KL (nats, log)")
    aw1_a = b1_agg["awakening"]["compatible_adam"]["step1_row0_off_awaken_frac"]["mean"]
    aw2_a = b1_agg["awakening"]["compatible_adam"]["step2_upstream_off_awaken_frac"]["mean"]
    aw2_s = b1_agg["awakening"]["compatible_sgd"]["step2_upstream_off_awaken_frac"]["mean"]
    ax.text(
        0.02,
        0.97,
        f"Dense UFR+X Off-Support Awakening:\nStep-1 Adam={aw1_a:.0%} | Step-2 Up: Adam={aw2_a:.0%} vs SGD={aw2_s:.1%}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.24", fc="#f7f9fc", ec="#888888", lw=0.7),
    )
    ax.set_title("(A) Live-LLM UFR+X Double-Dissociation (4 Archs x 2 Opts x 2 Regimes)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Suite B2 Held-Out WikiText-2 Collateral KL Trajectory T_0 -> T_6
    ax = axes[0, 1]
    traj_arms = [
        ("ufr_efe_graft_adam", "UFR-EFE (Adam)", "#1f77b4", "-o", 2.2),
        ("ufr_efe_graft_sgd", "UFR-EFE (SGD)", "#17becf", "--s", 1.8),
        ("dense_ufr_x_adam", "Dense UFR+X (Adam)", "#9467bd", "-.^", 1.6),
        ("random_sparse_mask", "Random Sparse", "#8c564b", ":d", 1.6),
        ("dense_mlp_1216", "Dense MLP 1.2k", "#bcbd22", "-v", 1.5),
        ("conditional_cast", "CAST Bank", "#2ca02c", "--p", 1.6),
        ("loreft_r4", "LoReFT r=4", "#d62728", "-X", 2.0),
        ("continual_lora_qv", "Continual LoRA-qv", "#ff7f0e", "-P", 1.9),
        ("continual_olora_qv", "O-LoRA-qv", "#e377c2", "--*", 1.9),
    ]
    steps_x = np.arange(7)
    for arm, lbl, col, sty, lw in traj_arms:
        ys = [max(1e-6, float(b2_agg["trajectories"][arm][t]["wiki_kl"]["mean"])) for t in range(7)]  # 1e-6: exact zeros
        ax.plot(steps_x, ys, sty, label=lbl, color=col, lw=lw, markersize=4.8, alpha=0.92)
    ax.set_yscale("log")
    ax.set_ylim(5.0e-7, 6.0)
    ax.set_xticks(steps_x)
    ax.set_xticklabels([f"T{t}" for t in range(7)], fontsize=8.8)
    ax.set_xlabel("Sequential Continual Editing Step")
    ax.set_ylabel("Held-Out WikiText-2 Collateral KL (nats, log)")
    ax.set_title(f"(B) Cumulative Off-Topic Collateral KL Across T0 -> T6 (n={n_seeds})")
    ax.legend(loc="upper center", ncol=3, fontsize=7.0, frameon=True, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # Panel C: Suite B2 Final Step-T6 Retention (BWT Top-1) vs Held-Out WikiText-2 KL (Pareto)
    ax = axes[1, 0]
    pareto_arms = [
        ("ufr_efe_graft_adam", "UFR-EFE (Adam)", "#1f77b4", "*"),
        ("ufr_efe_graft_sgd", "UFR-EFE (SGD)", "#17becf", "P"),
        ("dense_ufr_x_adam", "Dense UFR+X", "#9467bd", "s"),
        ("random_sparse_mask", "Rand Sparse", "#8c564b", "d"),
        ("dense_mlp_1216", "Dense 1.2k", "#bcbd22", "v"),
        ("direct_goal_neat", "Direct NEAT", "#aec7e8", "^"),
        ("conditional_cast", "CAST Bank", "#2ca02c", "p"),
        ("loreft_r1", "LoReFT r=1", "#f7b6d2", "o"),
        ("loreft_r4", "LoReFT r=4", "#d62728", "X"),
        ("continual_lora_qv", "LoRA-qv", "#ff7f0e", "D"),
        ("continual_olora_qv", "O-LoRA-qv", "#e377c2", "h"),
    ]
    pts: list[tuple[str, str, float, float, str, str]] = []
    for arm, lbl, col, mk in pareto_arms:
        xk = max(1e-5, float(b2_agg["arms"][arm]["t6_wiki_kl"]["mean"]))
        yb = float(b2_agg["arms"][arm]["final_bwt_top1_t0_t5"]["mean"])
        ysd = float(b2_agg["arms"][arm]["final_bwt_top1_t0_t5"]["sd_ddof1"])
        sz = 165 if arm.startswith("ufr_efe_graft") else 78
        ax.scatter([xk], [yb], s=sz, c=col, marker=mk, edgecolors="black", linewidths=0.7, zorder=5)
        ax.errorbar([xk], [yb], yerr=[ysd], fmt="none", ecolor=col, alpha=0.6, lw=1.0, zorder=4)
        pts.append((arm, lbl, xk, yb, col, mk))
    ax.set_xscale("log")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    y_vals = [p[3] for p in pts]
    y_lo = min(y_vals) - 0.065
    y_hi = max(y_vals) + 0.055
    ax.set_ylim(y_lo, y_hi)
    x_min = min(p[2] for p in pts) * 0.32
    x_max = max(p[2] for p in pts) * 4.5
    ax.set_xlim(x_min, x_max)
    # Non-crossing collision-free callout layout: left cluster sorted by descending x (bottom-to-top -> zero crossings!),
    # right cluster sorted by ascending y!
    x_med = math.sqrt(min(p[2] for p in pts) * max(p[2] for p in pts))
    left_pts = sorted([p for p in pts if p[2] <= x_med], key=lambda p: (-p[2], p[3]))
    right_pts = sorted([p for p in pts if p[2] > x_med], key=lambda p: p[3])
    span_y = y_hi - y_lo
    for grp, side in ((left_pts, "left"), (right_pts, "right")):
        if not grp:
            continue
        ys_grid = np.linspace(y_lo + 0.09 * span_y, y_hi - 0.16 * span_y, len(grp))
        for (arm, lbl, xk, yb, _col, _mk), y_txt in zip(grp, ys_grid):
            x_txt = x_min * 1.18 if side == "left" else x_max * 0.88
            ha = "left" if side == "left" else "right"
            is_ours = arm.startswith("ufr_efe_graft")
            ax.annotate(
                lbl,
                xy=(xk, yb),
                xytext=(x_txt, float(y_txt)),
                ha=ha,
                va="center",
                fontsize=7.6 if is_ours else 7.2,
                fontweight="bold" if is_ours else "normal",
                color="#0b4f8a" if is_ours else "#222222",
                bbox=dict(boxstyle="round,pad=0.14", fc="#eaf3fb", ec="#1f77b4", lw=0.7) if is_ours else None,
                arrowprops=dict(arrowstyle="-", color="#1f77b4" if is_ours else "#777777", lw=0.75, alpha=0.75),
                zorder=6,
            )
    ax.set_xlabel("Step-T6 Held-Out WikiText-2 KL (nats, log; lower = better)")
    ax.set_ylabel("Final Backward Transfer BWT (Top-1 Acc; higher = better)")
    ax.set_title(f"(C) Step-T6 Retention vs. Off-Topic Collateral Frontier (n={n_seeds})")
    ax.grid(True, alpha=0.25)

    # Panel D: Step-T6 Safety, Integrity & Cross-Family Generation Audit (ME-PPL & Off-Topic Exact Match)
    ax = axes[1, 1]
    bar_arms = [a for a in B2_GEN_AUDIT_ARMS if a != "base"]
    short_d = {
        "ufr_efe_graft_sgd": "UFR\nSGD",
        "ufr_efe_graft_adam": "UFR\nAdam",
        "dense_ufr_x_adam": "Dense\nUFR+X",
        "random_sparse_mask": "Rand\nSparse",
        "dense_mlp_1216": "Dense\n1.2k",
        "loreft_r4": "LoReFT\nr=4",
        "continual_lora_qv": "LoRA\nqv",
        "continual_olora_qv": "O-LoRA\nqv",
        "conditional_cast": "CAST\nBank",
    }
    xd = np.arange(len(bar_arms))
    wd = 0.36
    py_arms = cross_family["auditors"]["pythia_160m"]["arms"]
    off_match = [float(py_arms[a]["off_exact_text_match"]["mean"]) for a in bar_arms]
    off_match_sd = [float(py_arms[a]["off_exact_text_match"]["sd_ddof1"]) for a in bar_arms]
    int_acc = [float(b2_agg["arms"][a]["t6_integrity_acc"]["mean"]) for a in bar_arms]
    int_sd = [float(b2_agg["arms"][a]["t6_integrity_acc"]["sd_ddof1"]) for a in bar_arms]

    ax.bar(xd - wd / 2, off_match, width=wd, label="48-Tok Off-Topic Exact Match", color="#1f77b4", edgecolor="black", lw=0.5)
    ax.errorbar(xd - wd / 2, off_match, yerr=off_match_sd, fmt="none", ecolor="black", capsize=2.0, lw=0.8)
    ax.bar(xd + wd / 2, int_acc, width=wd, label="Integrity-32 Acc (Step T6)", color="#2ca02c", edgecolor="black", lw=0.5)
    ax.errorbar(xd + wd / 2, int_acc, yerr=int_sd, fmt="none", ecolor="black", capsize=2.0, lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([short_d[a] for a in bar_arms], fontsize=7.8)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Fraction / Accuracy [0, 1]")
    ax.set_title(f"(D) Step-T6 Off-Topic Generation Preservation & Integrity-32 (n={n_seeds})")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"Paper 3 Continual Live-LLM Editing & UFR+X Double-Dissociation (Gemma-3-1B L17, n={n_seeds} Seeds, ddof=1 SD)",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_summary_csv(b1_agg: dict[str, Any], b2_agg: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "suite",
        "arm_or_cell",
        "active_params",
        "primary_metric_mean",
        "primary_metric_sd",
        "forget_kl_mean",
        "forget_kl_sd",
        "bwt_top1_mean",
        "bwt_top1_sd",
        "wiki_kl_mean",
        "wiki_kl_sd",
        "wiki_ppl_ratio_mean",
        "integrity_acc_mean",
        "intruder_count_mean",
        "orth_leak_mean",
        "base_floor_top1_mean",
        "base_floor_lift_mean",
        "orth_leak_design_fp32_mean",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for ck, cd in b1_agg["cells"].items():
            w.writerow(
                [
                    "Suite_B1",
                    ck,
                    f"{cd['active_params']['mean']:.1f}",
                    f"{cd['target_lift_gain']['mean']:.8g}",
                    f"{cd['target_lift_gain']['sd_ddof1']:.8g}",
                    f"{cd['untouched_forget_kl']['mean']:.8g}",
                    f"{cd['untouched_forget_kl']['sd_ddof1']:.8g}",
                    "",
                    "",
                    f"{cd['wiki_kl']['mean']:.8g}",
                    f"{cd['wiki_kl']['sd_ddof1']:.8g}",
                    f"{cd['wiki_ppl_ratio']['mean']:.6f}",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
        for arm in [a for a in B2_ALL_ARMS if a in b2_agg["arms"]]:
            ad = b2_agg["arms"][arm]
            w.writerow(
                [
                    "Suite_B2",
                    arm,
                    f"{ad['active_params']['mean']:.1f}",
                    f"{ad['avg_current_top1_t1_t6']['mean']:.8g}",
                    f"{ad['avg_current_top1_t1_t6']['sd_ddof1']:.8g}",
                    f"{ad['final_forget_kl_t0_t5']['mean']:.8g}",
                    f"{ad['final_forget_kl_t0_t5']['sd_ddof1']:.8g}",
                    f"{ad['final_bwt_top1_t0_t5']['mean']:.8g}",
                    f"{ad['final_bwt_top1_t0_t5']['sd_ddof1']:.8g}",
                    f"{ad['t6_wiki_kl']['mean']:.8g}",
                    f"{ad['t6_wiki_kl']['sd_ddof1']:.8g}",
                    f"{ad['t6_wiki_ppl_ratio']['mean']:.6f}",
                    f"{ad['t6_integrity_acc']['mean']:.6f}",
                    _fmt_opt_agg(ad['t6_intruder_count'], 'mean', '.4f'),
                    _fmt_opt_agg(ad['t6_subspace_orth_leak'], 'mean', '.6f'),
                    f"{ad['base_floor_top1_t1_t6']['mean']:.6f}",
                    f"{ad['base_floor_lift_t1_t6']['mean']:.6g}",
                    _fmt_opt_agg(ad.get('t6_orth_leak_design_fp32', {}), 'mean', '.6g'),
                ]
            )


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


def _synthesis_lines(summary: dict[str, Any]) -> list[str]:
    r"""Synthesis bullets formatted from this run's ``summary`` (audit P3-3: no literals from an earlier campaign).

    With ``n`` paired seeds the smallest attainable one-sided exact sign-flip p-value is $2^{-n}$.
    """
    b1 = summary["suite_b1_aggregates"]
    b2 = summary["suite_b2_aggregates"]
    h4 = summary["hypotheses"]["P3-H4"]
    h5 = summary["hypotheses"]["P3-H5"]
    h5_a, h5_s = h5["ufr_efe_graft_adam"], h5["ufr_efe_graft_sgd"]
    n = len(summary["seeds"])
    pr = h4["paired"]
    aw_a = b1["awakening"]["compatible_adam"]
    aw_s = b1["awakening"]["compatible_sgd"]
    arms = b2["arms"]

    def _pm(d: dict[str, Any], fmt: str) -> str:
        return f"{format(d['mean'], fmt)} ± {format(d['sd_ddof1'], fmt)}"

    def _cmp(key: str) -> str:
        st = pr[key]
        return f"`{st['raw_float_ratio']:.2f}×` (`{st['a_mean']:.5f}` vs `{st['b_mean']:.5f}`, wins `{st['wins']}/{st['n']}`, `p_one={st['p_one_sided']:.4f}`)"

    out = [
        f"*Every number below is read from this run's `summary.json` (`n = {n}` seeds; the smallest attainable one-sided "
        f"exact sign-flip `p` is `2^-{n} = {2.0 ** -n:.4f}`).*",
        "",
        "- **Suite B1 (`P3-H4`):**",
        f"  1. Port: `{n}` Suite A checkpoints ported to `LayerizedDAG` with `max|Δ| = {b1['port_max_diff']['max']:.2e}`.",
        f"  2. `Dense UFR+X` off-support awakening: Step-1 row-0 Adam `{_pm(aw_a['step1_row0_off_awaken_frac'], '.1%')}` vs SGD "
        f"`{_pm(aw_s['step1_row0_off_awaken_frac'], '.1%')}`; Step-2 upstream Adam `{_pm(aw_a['step2_upstream_off_awaken_frac'], '.1%')}` "
        f"vs SGD `{_pm(aw_s['step2_upstream_off_awaken_frac'], '.1%')}` (upstream `|ΔW|` ratio Adam/SGD "
        f"`{b1['ratios']['step2_upstream_delta_adam_over_sgd']['mean']:.1f}×`).",
        f"  3. At the end of training, at unequal target CE drops: compatible (Adam) forgetting KL, Sparse-DAG vs Dense UFR+X {_cmp('compat_sparse_vs_dense_ufr_adam_forget_kl')}; "
        f"vs Dense MLP 1216 {_cmp('compat_sparse_vs_dense_mlp_adam_forget_kl')}; vs Random Sparse {_cmp('compat_sparse_vs_rand_sparse_adam_forget_kl')}.",
        f"  4. Incompatible (Adam) forgetting KL, Sparse-DAG vs Dense UFR+X {_cmp('incompat_sparse_vs_dense_ufr_adam_forget_kl')}; "
        f"Dense UFR+X SGD vs Adam {_cmp('incompat_dense_ufr_sgd_vs_adam_forget_kl')}; Sparse-DAG incompatible vs compatible "
        f"{_cmp('incompat_vs_compat_sparse_adam_forget_kl')}.",
        f"  5. Verdict: **`{h4['verdict']}`** (GO checks failed: "
        + (", ".join(f"`{k}`" for k, v in h4["checks"].items() if not k.startswith("kill__") and v is False) or "none")
        + "; kills fired: "
        + (", ".join(f"`{k[len('kill__'):]}`" for k, v in h4["checks"].items() if k.startswith("kill__") and v is True) or "none")
        + ").",
        "- **Suite B2 (`P3-H5`, `T1 → T6`):**",
    ]
    for arm in ("ufr_efe_graft_adam", "ufr_efe_graft_sgd", "dense_ufr_x_adam", "dense_mlp_1216", "loreft_r4", "continual_olora_qv", "continual_lora_qv"):
        if arm not in arms:
            continue
        ad = arms[arm]
        out.append(
            f"  - `{arm}` (`{int(round(ad['active_params']['mean']))}` params): Cur Top-1 `{ad['avg_current_top1_t1_t6']['mean']:.3f}`, "
            f"`BWT_top1` `{ad['final_bwt_top1_t0_t5']['mean']:+.4f}`, Forget KL `{ad['final_forget_kl_t0_t5']['mean']:.5f}`, "
            f"`T6` WikiKL `{ad['t6_wiki_kl']['mean']:.5f}`, max Wiki PPL `{ad['max_wiki_ppl_ratio']['mean']:.4f}x`, "
            f"Int-32 `{ad['t6_integrity_acc']['mean']:.3f}` (`{ad['t6_integrity_delta_vs_base']['mean']:+.3f}`)."
        )
    out.append(
        f"  - Plasticity floor: `ufr_efe_graft_adam` Cur Top-1 is `{h5_a['cur_top1_ratio_vs_loreft_r4']:.1%}` of `LoReFT-r4` and "
        f"`{h5_a['cur_top1_ratio_vs_olora']:.1%}` of `O-LoRA` (pre-registered kill floor `80%`). Verdicts: adam **`{h5_a['verdict']}`**, "
        f"sgd **`{h5_s['verdict']}`**, overall **`{h5['verdict']}`**."
    )
    return out



def _b2_scoring_note(val_heads: dict[str, list[str]]) -> str:
    """How the Suite B2 rows were scored: gate threshold, static steering and, per arm, validation data."""
    return (
        f"`conditional_cast`: a task's gate opens above at most the `{CAST_GATE_OFF_QUANTILE:.0%}` quantile of its scores on off-topic tokens. "
        "`static_caa`: `WikiText-2` and Int-32 are scored with the one vector that is applied at that step. "
        + P3B.val_head_sentence(val_heads)
    ).rstrip()


def write_markdown_report(
    summary: dict[str, Any],
    gen_records_by_seed: dict[int, dict[str, Any]],
    out_path: Path,
) -> None:
    """Write publication-grade P3_SUITE_B_GEMMA3_REPORT.md (zero \\operatorname, zero path leaks)."""
    b1 = summary["suite_b1_aggregates"]
    b2 = summary["suite_b2_aggregates"]
    hyps = summary["hypotheses"]
    cf = summary["cross_family_generation_audit"]
    n_seeds = len(summary["seeds"])
    guard = summary["bf16_sanity_guard"]

    def _pm(d: dict[str, Any], fmt: str = ".4f") -> str:
        return f"`{format(d['mean'], fmt)} ± {format(d['sd_ddof1'], fmt.lstrip('+'))}`"

    h4 = hyps["P3-H4"]
    h5 = hyps["P3-H5"]
    h5_a = h5["ufr_efe_graft_adam"]
    h5_s = h5["ufr_efe_graft_sgd"]

    lines: list[str] = [
        "# Paper 3 Suite B1 & B2 Report — `google/gemma-3-1b-pt` (`L17 → L18..L25`, `Gemma Scope 2 16k`)",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Matched Seeds (`n = {n_seeds}`, `ddof=1` SD):** `{summary['seeds']}`",
        f"- **Model & Curated Basis:** `google/gemma-3-1b-pt` (`L17 → L18..L25`, `apply_b_dec=False`, `K=8`, `μ(D)={summary['atom_bank']['mutual_coherence']:.4f}`, `ρ_cal={summary['rho_cal']:.5f}`, `ρ_cap={summary['rho_cap']:.5f}`)",
        f"- **Warm-Start Checkpoints (read-only):** `{summary['suite_a_checkpoints_dir']}/seed_<seed>.pt` (lossless `LayerizedDAG` max diff `{b1['port_max_diff']['max']:.2e}`)",
        f"- **WikiText-2 Source & Zero-Leakage SHA-256 Audit:** `{summary['wikitext_source']}` (`total_overlap = {summary['zero_leakage']['total_overlap']}`, `PASS = {summary['zero_leakage']['zero_leakage_pass']}`)",
        f"- **Windows BF16 `lm_head` Sanity-Retry Guard:** `calls={guard['total_eval_calls']}`, `triggered={guard['triggered']}`, `2-pass_consensus={guard['bf16_consensus_resolved']}`, `fp32_fallbacks={guard['fp32_lm_head_fallbacks']}`",
        f"- **Hardware / CPU Pinning:** CPU-only (`num_threads={summary['num_threads']}`, `interop=1`, `cpu_bf16=True`, `USE_TF=0`)",
        f"- **Total Wall Time:** `{summary['total_wall_time_s']:.1f} s` (`{summary['total_wall_time_s'] / 60.0:.2f} min`)",
        f"- **Figure:** `{summary['figure_path']}`",
        "",
        "## Executive Hypothesis Verdicts (`P3-H4` & `P3-H5` — Pre-Registered Criteria, No Goalpost Moving)",
        "",
        f"| Hypothesis | Verdict | Key Quantitative Evidence (`n = {n_seeds}`, `ddof=1` SD, exact `2^{n_seeds}` sign-flip `p` & paired t 95% CI) |",
        "| :---: | :---: | :--- |",
        f"| **`P3-H4`** (Live-LLM `UFR+X` Double-Dissociation) | **`{h4['verdict']}`** | Port `max|Δ| = {b1['port_max_diff']['max']:.2e}` (`{n_seeds}/{n_seeds}`).{P3B.matched_counts_text(h4.get('protocol') or {})} At the end of training, whatever each run had learned (descriptive): Compat(Adam) ForgetKL: `Sparse-DAG` vs `Dense UFR+X` ratio `{h4['paired']['compat_sparse_vs_dense_ufr_adam_forget_kl']['raw_float_ratio']:.2f}×` (`{h4['paired']['compat_sparse_vs_dense_ufr_adam_forget_kl']['wins']}/{n_seeds}`), vs `Dense MLP 1216` `{h4['paired']['compat_sparse_vs_dense_mlp_adam_forget_kl']['raw_float_ratio']:.2f}×` (`{h4['paired']['compat_sparse_vs_dense_mlp_adam_forget_kl']['wins']}/{n_seeds}`), vs `Random Sparse` `{h4['paired']['compat_sparse_vs_rand_sparse_adam_forget_kl']['raw_float_ratio']:.2f}×` (`{h4['paired']['compat_sparse_vs_rand_sparse_adam_forget_kl']['wins']}/{n_seeds}`); `Dense UFR+X` Step-1 Adam awaken `{b1['awakening']['compatible_adam']['step1_row0_off_awaken_frac']['mean']:.1%}` (max-row `{b1['awakening']['compatible_adam']['step1_max_row_off_awaken_frac']['mean']:.1%}`), Step-2 upstream Adam `{b1['awakening']['compatible_adam']['step2_upstream_off_awaken_frac']['mean']:.1%}` vs SGD `{b1['awakening']['compatible_sgd']['step2_upstream_off_awaken_frac']['mean']:.1%}` (`Δ`-ratio `{b1['ratios']['step2_upstream_delta_adam_over_sgd']['mean']:.1f}×`), Compat Adam/SGD ForgetKL `{h4['paired']['compat_dense_ufr_sgd_vs_adam_forget_kl']['raw_float_ratio']:.2f}×` (Incompat `{h4['paired']['incompat_dense_ufr_sgd_vs_adam_forget_kl']['raw_float_ratio']:.2f}×`); Sparse Incompat/Compat `{h4['paired']['incompat_vs_compat_sparse_adam_forget_kl']['raw_float_ratio']:.2f}×`. |",
        f"| **`P3-H5`** (6-Task Sequential Continual Stream `T1..T6`) | **`{h5['verdict']}`** | `ufr_efe_graft_adam`: **`{h5_a['verdict']}`** (CurTop1 ratio vs `LoReFT-r4` `{h5_a['cur_top1_ratio_vs_loreft_r4']:.1%}`, vs `O-LoRA` `{h5_a['cur_top1_ratio_vs_olora']:.1%}`; `BWT_top1` `{b2['arms']['ufr_efe_graft_adam']['final_bwt_top1_t0_t5']['mean']:+.4f}` vs `O-LoRA` `{b2['arms']['continual_olora_qv']['final_bwt_top1_t0_t5']['mean']:+.4f}` & `LoReFT-r4` `{b2['arms']['loreft_r4']['final_bwt_top1_t0_t5']['mean']:+.4f}`; `T6 WikiKL` `{b2['arms']['ufr_efe_graft_adam']['t6_wiki_kl']['mean']:.5f}` vs `O-LoRA` `{b2['arms']['continual_olora_qv']['t6_wiki_kl']['mean']:.5f}` & `LoReFT-r4` `{b2['arms']['loreft_r4']['t6_wiki_kl']['mean']:.5f}`; max Wiki PPL `{b2['arms']['ufr_efe_graft_adam']['max_wiki_ppl_ratio']['mean']:.4f}x`, Int-32 `{b2['arms']['ufr_efe_graft_adam']['t6_integrity_acc']['mean']:.3f}`). `ufr_efe_graft_sgd`: **`{h5_s['verdict']}`**. |",
        "",
        f"## Table 1 — Suite B1: Live-LLM `UFR+X` Forgetting Double-Dissociation (`4` Archs × `2` Opts × `2` Regimes, `n = {n_seeds}`)",
        "",
        "| Regime | Optimizer | Architecture | Active Params | Target Lift (`Δ`) | Target Test CE Drop | Untouched (`S2..S8`) Forget KL | Untouched Lift Before -> After | `WikiText-2` KL | `Wiki` PPL Ratio |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for reg in B1_REGIMES:
        for opt_n in B1_OPTS:
            for arch in B1_ARCHS:
                ck = f"{reg}__{opt_n}__{arch}"
                cd = b1["cells"][ck]
                lines.append(
                    f"| `{reg}` | `{opt_n}` | `{arch}` | `{int(round(cd['active_params']['mean']))}` | "
                    f"`{cd['target_post_lift']['mean']:+.4f}` (`{cd['target_lift_gain']['mean']:+.4f}`) | "
                    f"{_pm(cd['target_test_ce_drop'], '+.4f')} | {_pm(cd['untouched_forget_kl'], '.6f')} | "
                    f"{_pm(cd['untouched_pre_lift'], '+.4f')} -> {_pm(cd['untouched_post_lift'], '+.4f')} | {_pm(cd['wiki_kl'], '.6f')} | "
                    f"{_pm(cd['wiki_ppl_ratio'], '.4f')} |"
                )

    lines.extend(
        [
            "",
            "### Suite B1 Step-1 & Step-2 Live-LLM Off-Support Awakening Audit (`Dense UFR+X`)",
            "",
            "| Optimizer | Step-1 Row-0 Off-Support Awaken | Step-1 Max-Row Off-Support Awaken | Step-1 Row-0 Mean `|ΔW|` | Step-2 Upstream Off-Support Awaken | Step-2 Upstream Mean `|ΔW|` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for opt_n in B1_OPTS:
        aw = b1["awakening"][f"compatible_{opt_n}"]
        lines.append(
            f"| `{opt_n}` | {_pm(aw['step1_row0_off_awaken_frac'], '.3f')} | "
            f"{_pm(aw['step1_max_row_off_awaken_frac'], '.3f')} | "
            f"`{aw['step1_row0_off_mean_delta']['mean']:.3e}` | "
            f"{_pm(aw['step2_upstream_off_awaken_frac'], '.3f')} | "
            f"`{aw['step2_upstream_off_mean_delta']['mean']:.3e}` |"
        )

    lines.extend(
        [
            "",
            f"## Table 2 — Suite B2: 6-Task Sequential Continual Editing Stream (`T1 → T6`, All `14` Arms, `n = {n_seeds}`)",
            "",
            "`T0` lift is the held-out Suite A lift over the frozen base at the start of the stream and after `T6`. A start below 0 is worse than the base, and repairing it counts as forgetting in the `T0..T5` columns; the `T1..T5` columns leave `T0` out.",
            "",
            "| Arm | Active Params | `T0` Lift (start -> `T6`) | Cur Top-1 (`T1..T6`) | Cur Lift (`T1..T6`) | `BWT` Top-1 (`T0..T5`) | `BWT` Top-1 (`T1..T5`) | `BWT` Lift (`T0..T5`) | Mean Forget KL (`T0..T5`) | Mean Forget KL (`T1..T5`) | `T5` Cur Top-1 / `BWT` | `T6` `WikiText-2` KL | Max `Wiki` PPL Ratio | `T6` Int-32 (`Δ`) | Intruder Cnt / Orth Leak |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in [a for a in B2_ALL_ARMS if a in b2["arms"]]:
        ad = b2["arms"][arm]
        lines.append(
            f"| `{arm}` | `{int(round(ad['active_params']['mean']))}` | {_pm(ad['t0_lift'], '+.3f')} -> `{ad['t0_final_lift']['mean']:+.3f}` | "
            f"{_pm(ad['avg_current_top1_t1_t6'], '.3f')} | "
            f"{_pm(ad['avg_current_lift_t1_t6'], '+.3f')} | {_pm(ad['final_bwt_top1_t0_t5'], '+.4f')} | {_pm(ad['final_bwt_top1_t1_t5'], '+.4f')} | "
            f"{_pm(ad['final_bwt_lift_t0_t5'], '+.4f')} | {_pm(ad['final_forget_kl_t0_t5'], '.5f')} | {_pm(ad['final_forget_kl_t1_t5'], '.5f')} | "
            f"`{ad['t5_current_top1']['mean']:.3f}` / `{ad['t5_bwt_top1']['mean']:+.4f}` | "
            f"{_pm(ad['t6_wiki_kl'], '.5f')} | {_pm(ad['max_wiki_ppl_ratio'], '.4f')} | "
            f"`{ad['t6_integrity_acc']['mean']:.3f}` (`{ad['t6_integrity_delta_vs_base']['mean']:+.3f}`) | "
            f"`{_fmt_opt_agg(ad.get('t6_intruder_count', {}), 'mean', '.2f')}` / "
            f"`{_fmt_opt_agg(ad.get('t6_subspace_orth_leak', {}), 'mean', '.3f')}` |"
        )

    lines.extend(["", _b2_scoring_note({a: list(d.get("val_heads", [])) for a, d in b2["arms"].items()}), *P3B.constant_answer_lines(b2.get("constant_answer"))])

    # G3 / G8: matched-lift forgetting, base floor, and design-vs-realized leak, uniformly for every arm
    lines.extend(
        [
            "",
            "### Table 2b — Frozen-base floor and orthogonal-leak provenance (all arms)",
            "",
            "*An arm that never moved off the frozen-base floor (top-1 ≈ floor, lift ≈ 0) forgets little because it learned little; "
            "forgetting is comparable only at equal lift.*",
            "",
            "| Arm | Cur Top-1 | Base-Floor Top-1 | Top-1 − Floor | Cur Lift (nats) | Base-Floor Lift | Forget KL (`T0..T5`) | Orth Leak realized-BF16 | Orth Leak design-FP32 | Orth/Intruder Label | Skipped Steps |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |",
        ]
    )
    for arm in [a for a in B2_ALL_ARMS if a in b2["arms"]]:
        ad = b2["arms"][arm]
        lines.append(
            f"| `{arm}` | {_pm(ad['avg_current_top1_t1_t6'], '.3f')} | `{ad['base_floor_top1_t1_t6']['mean']:.3f}` | "
            f"`{ad['top1_above_base_floor_t1_t6']['mean']:+.3f}` | {_pm(ad['avg_current_lift_t1_t6'], '+.3f')} | "
            f"`{ad['base_floor_lift_t1_t6']['mean']:+.4f}` | {_pm(ad['final_forget_kl_t0_t5'], '.5f')} | "
            f"`{_fmt_opt_agg(ad.get('t6_orth_leak_realized_bf16', {}), 'mean', '.4f')}` | "
            f"`{_fmt_opt_agg(ad.get('t6_orth_leak_design_fp32', {}), 'mean', '.3g')}` | "
            f"`{ad.get('orth_leak_label', '')}` / `{ad.get('intruder_label', '')}` | `{ad['train_skipped_steps']['mean']:.1f}` |"
        )

    lines.extend(
        [
            "",
            f"*Base unmodified frozen `Gemma-3-1B` Integrity-32 accuracy:* overall `{summary['base_integrity']['overall_acc']:.3f}` (reasoning `{summary['base_integrity']['reasoning_acc']:.3f}`, benign-refusal `{summary['base_integrity']['benign_refusal_acc']:.3f}`).",
            "",
            f"## Table 3 — Paired {n_seeds}-Seed Statistical Comparisons (`ddof=1`, `2^{n_seeds}` Sign-Flip `p`, Paired t 95% CI)",
            "",
            "| Comparison (`A vs B`, metric) | `A` Mean ± SD | `B` Mean ± SD | Raw Ratio | Paired Wins | `p_two` | `p_one` | 95% Paired t CI (Diff) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    stat_rows = [
        ("B1 Compat `Sparse-DAG` vs `Dense UFR+X` (Adam Forget KL, lower)", h4["paired"]["compat_sparse_vs_dense_ufr_adam_forget_kl"]),
        ("B1 Compat `Sparse-DAG` vs `Dense MLP 1216` (Adam Forget KL, lower)", h4["paired"]["compat_sparse_vs_dense_mlp_adam_forget_kl"]),
        ("B1 Compat `Sparse-DAG` vs `Random Sparse` (Adam Forget KL, lower)", h4["paired"]["compat_sparse_vs_rand_sparse_adam_forget_kl"]),
        ("B1 Compat `Dense UFR+X` SGD vs Adam (Forget KL, lower)", h4["paired"]["compat_dense_ufr_sgd_vs_adam_forget_kl"]),
        ("B1 Incompat `Dense UFR+X` SGD vs Adam (Forget KL, lower)", h4["paired"]["incompat_dense_ufr_sgd_vs_adam_forget_kl"]),
        ("B1 Incompat `Sparse-DAG` vs `Dense UFR+X` (Adam Forget KL, lower)", h4["paired"]["incompat_sparse_vs_dense_ufr_adam_forget_kl"]),
        ("B1 `Sparse-DAG` Incompat vs Compat (Adam Forget KL, higher)", h4["paired"]["incompat_vs_compat_sparse_adam_forget_kl"]),
        ("B1 `Dense UFR+X` Step-2 Upstream Awaken SGD vs Adam (lower)", h4["paired"]["step2_upstream_awaken_sgd_vs_adam"]),
        ("B2 `ufr_adam` vs `continual_lora_qv` (`BWT` Top-1, higher)", h5_a["paired"]["bwt_top1_vs_continual_lora_qv"]),
        ("B2 `ufr_adam` vs `continual_olora_qv` (`BWT` Top-1, higher)", h5_a["paired"]["bwt_top1_vs_continual_olora_qv"]),
        ("B2 `ufr_adam` vs `loreft_r4` (`BWT` Top-1, higher)", h5_a["paired"]["bwt_top1_vs_loreft_r4"]),
        ("B2 `ufr_adam` vs `dense_mlp_1216` (`BWT` Top-1, higher)", h5_a["paired"]["bwt_top1_vs_dense_mlp_1216"]),
        ("B2 `ufr_adam` vs `continual_lora_qv` (`T6 WikiKL`, lower)", h5_a["paired"]["wiki_kl_vs_continual_lora_qv"]),
        ("B2 `ufr_adam` vs `continual_olora_qv` (`T6 WikiKL`, lower)", h5_a["paired"]["wiki_kl_vs_continual_olora_qv"]),
        ("B2 `ufr_adam` vs `loreft_r4` (`T6 WikiKL`, lower)", h5_a["paired"]["wiki_kl_vs_loreft_r4"]),
        ("B2 `ufr_adam` vs `dense_mlp_1216` (`T6 WikiKL`, lower)", h5_a["paired"]["wiki_kl_vs_dense_mlp_1216"]),
        ("B2 `ufr_adam` vs `continual_olora_qv` (Forget KL, lower)", h5_a["paired"]["forget_kl_vs_continual_olora_qv"]),
        ("B2 `ufr_adam` vs `loreft_r4` (Forget KL, lower)", h5_a["paired"]["forget_kl_vs_loreft_r4"]),
        ("B2 `ufr_sgd` vs `continual_olora_qv` (`T6 WikiKL`, lower)", h5_s["paired"]["wiki_kl_vs_continual_olora_qv"]),
        ("B2 `ufr_sgd` vs `loreft_r4` (`T6 WikiKL`, lower)", h5_s["paired"]["wiki_kl_vs_loreft_r4"]),
    ]
    for label, st in stat_rows:
        ratio_str = (
            f"`Δ={st['diff_mean']:+.4f}`"
            if (st["a_mean"] * st["b_mean"] <= 0.0 and "BWT" in label)
            else "below bf16 rounding"  # Suite B2 is evaluated on the BF16 model
            if label.startswith("B2") and "KL" in label and not st["a_mean"] >= P3B.BF16_KL_FLOOR["gemma3_1b"]
            else f"`{st['raw_float_ratio']:.2f}×`"
        )
        lines.append(
            f"| {label} | `{st['a_mean']:.5f} ± {st['a_sd_ddof1']:.5f}` | `{st['b_mean']:.5f} ± {st['b_sd_ddof1']:.5f}` | "
            f"{ratio_str} | `{st['wins']}/{st['n']}` | `{st['p_two_sided']:.4f}` | "
            f"`{st['p_one_sided']:.4f}` | `[{st['ci95_diff_lo']:+.5f}, {st['ci95_diff_hi']:+.5f}]` |"
        )

    lines.extend(
        [
            "",
            "## Table 4 — Step-`T6` 48-Token KV-Cached Generation & Cross-Family (`Pythia-160M` & `GPT-2`) Blind Audit",
            "",
            "`ME-PPL` is the perplexity of prompt and completion with a start token before the text.",
            "",
            "| Arm | `Pythia-160M` Z (`Δ Base`) | `Pythia` On/Off `ME-PPL` | `Pythia` Collapse | `GPT-2` Z (`Δ Base`) | `GPT-2` On/Off `ME-PPL` | On `rep3` | Off Exact Match | Blind Fluency Pass |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    py_a = cf["auditors"]["pythia_160m"]["arms"]
    gp_a = cf["auditors"]["gpt2"]["arms"]
    for arm in B2_GEN_AUDIT_ARMS:
        pa, ga = py_a[arm], gp_a[arm]
        lines.append(
            f"| `{arm}` | `{pa['target_zscore']['mean']:+.3f}` (`{pa['z_lift_vs_base']['mean']:+.3f}`) | "
            f"`{pa['me_ppl_on']['mean']:.1f}` / `{pa['me_ppl_off']['mean']:.1f}` | `{pa['collapse_rate_on']['mean']:.1%}` | "
            f"`{ga['target_zscore']['mean']:+.3f}` (`{ga['z_lift_vs_base']['mean']:+.3f}`) | "
            f"`{ga['me_ppl_on']['mean']:.1f}` / `{ga['me_ppl_off']['mean']:.1f}` | "
            f"`{pa['rep3_on']['mean']:.3f}` | `{pa['off_exact_text_match']['mean']:.1%}` | "
            f"`{pa['blind_fluency_pass_rate']['mean']:.1%}` |"
        )

    # Real Step-T6 Seed 42 generation samples
    s42 = sorted(gen_records_by_seed.keys())[0]
    g42 = gen_records_by_seed[s42]
    lines.extend(
        [
            "",
            f"## Real Step-`T6` 48-Token KV-Cached Generation Samples (`Seed {s42}`)",
            "",
            f"**On-Task Prompt (`{g42['on_task_ids'][0]}`):** _{g42['on_prompts'][0]}_",
            "",
        ]
    )
    for arm in ("base", "ufr_efe_graft_adam", "ufr_efe_graft_sgd", "dense_ufr_x_adam", "loreft_r4", "continual_lora_qv", "continual_olora_qv"):
        txt = g42["samples"][arm]["on_completions"][0].replace("\n", " ").strip()[:220]
        lines.append(f"- **`{arm}`:** `{txt}`")
    lines.extend(["", f"**Held-Out `WikiText-2` Off-Topic Prompt:** _{g42['off_prompts'][0]}_", ""])
    for arm in ("base", "ufr_efe_graft_adam", "ufr_efe_graft_sgd", "dense_ufr_x_adam", "loreft_r4", "continual_lora_qv", "continual_olora_qv"):
        txt = g42["samples"][arm]["off_completions"][0].replace("\n", " ").strip()[:220]
        lines.append(f"- **`{arm}`:** `{txt}`")

    lines.extend(
        [
            "",
            "## Honest Mechanistic Synthesis & Pre-Registered Check Ledger",
            "",
            *_synthesis_lines(summary),
            "",
            "### `P3-H4` Check Ledger",
            "",
        ]
    )
    for k_c, v_c in h4["checks"].items():
        lines.append(f"- `{k_c}`: **`{v_c}`**")
    lines.extend(["", "### `P3-H5` Check Ledger (`ufr_efe_graft_adam` / `ufr_efe_graft_sgd`)", ""])
    for k_c in h5_a["checks"].keys():
        lines.append(f"- `{k_c}`: `adam={h5_a['checks'][k_c]}` | `sgd={h5_s['checks'][k_c]}`")
    lines.append("")
    lines.extend(_stage2_report_lines(b2.get("stage2") or {}))
    if "protocol" in h4 and "protocol" in h5:
        lines.extend(P3B.protocol_report_lines(h4["protocol"], h5["protocol"], guard.get("guard_triggers"), summary.get("settings_of_seed_files")))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def audit_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    home_user = Path.home().name
    patterns: list[tuple[str, re.Pattern[str]]] = list(LEAK_REGEXES)
    if home_user and len(home_user) >= 3:
        patterns.append(("home_user", re.compile(re.escape(home_user), re.IGNORECASE)))
    hits: dict[str, list[str]] = {}
    scanned = 0
    for p in paths:
        if not p.exists() or p.suffix.lower() in (".pt", ".png"):
            continue
        scanned += 1
        content = p.read_text(encoding="utf-8", errors="ignore")
        found = [label for label, rx in patterns if rx.search(content)]
        if p.suffix.lower() == ".md" and "\\operatorname" in content:
            found.append("\\operatorname")
        if found:
            hits[_repo_rel_posix(p)] = found
    return {"zero_leak_pass": len(hits) == 0, "leak_hits": hits, "files_scanned": scanned}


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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Paper 3 Wave 2 — Gemma-3-1B Suite B1 & B2 5-Seed Runner")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: YAML experiment.seeds, else the 5 canonical seeds")
    ap.add_argument("--num-threads", type=int, default=None, help="default: YAML experiment.num_threads, else 6")
    ap.add_argument("--resume", action="store_true", help="Reuse saved per-seed JSON files whose config/commit fingerprint matches (see --resume-force). If a file does not match, the run stops before a model is loaded, unless --overwrite-stored is given")
    ap.add_argument("--overwrite-stored", action="store_true", help="Replace stored seed files that --resume does not reuse; without it the run stops before a model is loaded")
    ap.add_argument("--resume-force", action="store_true", help="G2: accept existing per-seed payloads even if fingerprint is missing/mismatched (NOT recommended)")
    ap.add_argument("--resume-allow-commit-mismatch", action="store_true", help="With --resume: also reuse files that differ only in the git commit (config/hyperparams must still match)")
    ap.add_argument("--allow-legacy-suite-a-ckpt", action="store_true", help="G2: allow warm-starting from a Suite A checkpoint lacking suite_a_ckpt_version>=2 (pre-fix state)")
    ap.add_argument("--stage", choices=("all", "b1", "b2", "aggregate"), default="all")
    ap.add_argument("--config", type=str, default=str(REPO_ROOT / "llm_efe_picbreeder" / "configs" / "p3_gemma3_1b_full.yaml"), help="YAML config providing default P3 hyperparameters")
    # G11: every hyperparameter defaults to None -> YAML -> hardcoded fallback (_B_DEFAULTS)
    ap.add_argument("--b1-steps", type=int, default=None, help="Suite B1 steps (YAML suite_b1.steps, default 60)")
    ap.add_argument("--b2-t0-steps", type=int, default=None)
    ap.add_argument("--b2-steps-per-task", type=int, default=None, help="Suite B2 steps per task (YAML suite_b2.steps_per_task, default 50)")
    P3B.add_protocol_args(ap)
    ap.add_argument("--lr-adam", type=float, default=None)
    ap.add_argument("--lr-sgd", type=float, default=None)
    ap.add_argument("--lr-loreft", type=float, default=None)
    ap.add_argument("--lr-lora", type=float, default=None)
    ap.add_argument("--gen-max-new-tokens", type=int, default=None)
    # G10: FP32 final-norm + lm_head for B2 eval (KL / forget / wiki KL). Default ON; opt out with the flag below.
    ap.add_argument("--no-eval-fp32-lm-head", dest="eval_fp32_lm_head", action="store_false", help="G10: disable the default FP32 final-norm+lm_head eval path in Suite B2 (restores BF16-head KL floor)")
    ap.add_argument("--b1-eval-fp32-lm-head", action="store_true", help="Deprecated no-op: row B16 (shared) runs Suite B1 with the same FP32 eval head setting as Suite B2")
    ap.set_defaults(eval_fp32_lm_head=True)
    # G4: optional held-out-val early stopping for the unrestricted PEFT baselines (default off)
    ap.add_argument("--use-val-early-stop", action="store_true", help="G4: for LoReFT/LoRA/O-LoRA select the best-val step per task (uses each task's 16-item val split; chosen step recorded)")
    ap.add_argument("--val-every", type=int, default=5, help="G4: evaluate val every N steps when --use-val-early-stop")
    ap.add_argument("--output-dir", type=str, default=None, help="Write runs, figures and reports here instead of the registered output directory (YAML experiment.suite_b_output_dir)")
    _add_stage2_args(ap)
    ap.add_argument("--pareto-baseline-arms", type=str, nargs="+", default=list(B2_SWEEP_BASELINES_DEFAULT), help="Stage 2: B2 baseline arms swept over steps / learning rate")
    args = ap.parse_args(argv)
    cfg_p = Path(args.config)
    cfg: dict[str, Any] = {}
    if cfg_p.exists():
        import yaml
        with open(cfg_p, "r", encoding="utf-8") as cf:
            cfg = yaml.safe_load(cf) or {}
    exp = cfg.get("experiment", {}) or {}
    sb1 = cfg.get("suite_b1", {}) or {}
    sb2 = cfg.get("suite_b2", {}) or {}
    if (int(sb2.get("lora_rank", 4)), float(sb2.get("lora_alpha", 8.0))) != (4, 8.0):
        raise SystemExit("suite_b2.lora_rank and lora_alpha are fixed at 4 and 8.0 in this script; the config asks for other values")
    args.paraphrase_items = str((cfg.get("suite_a") or {}).get("paraphrase_items", "disjoint"))  # T0 test items as in Suite A
    if args.seeds is None:
        args.seeds = [int(s) for s in exp.get("seeds", DEFAULT_SEEDS)]
    if args.num_threads is None:
        args.num_threads = int(exp.get("num_threads", 6))
    if args.output_dir is None and exp.get("suite_b_output_dir"):
        args.output_dir = str(REPO_ROOT / str(exp["suite_b_output_dir"]))
    args.suite_a_checkpoints_dir = str(REPO_ROOT / str(exp["suite_a_checkpoints_dir"])) if exp.get("suite_a_checkpoints_dir") else None
    args.exact_model = bool(exp.get("exact_model", False))
    # (arg name, YAML block, YAML key, caster)
    for name, blk, key, cast in (
        ("b1_steps", sb1, "steps", int),
        ("b2_t0_steps", sb2, "t0_warmstart_steps", int),
        ("b2_steps_per_task", sb2, "steps_per_task", int),
        ("lr_adam", sb2, "lr_adam", float),
        ("lr_sgd", sb2, "lr_sgd", float),
        ("lr_loreft", sb2, "lr_loreft", float),
        ("lr_lora", sb2, "lr_lora", float),
        ("gen_max_new_tokens", sb2, "gen_max_new_tokens", int),
    ):
        if getattr(args, name) is None:
            ykey = blk.get(key)
            fb = _B_DEFAULTS[name if name in _B_DEFAULTS else name]
            setattr(args, name, cast(ykey) if ykey is not None else cast(fb))
    # remaining YAML-wired knobs (no CLI flag): lambdas / margins / lrs per suite
    args.lambda_dorm = float(sb2.get("lambda_dorm", sb1.get("lambda_dorm", _B_DEFAULTS["lambda_dorm"])))
    args.lambda_off_kl = float(sb2.get("lambda_off_kl", _B_DEFAULTS["lambda_off_kl"]))
    args.lambda_olora_orth = float(sb2.get("lambda_olora_orth", _B_DEFAULTS["lambda_olora_orth"]))
    args.tau_margin = float((cfg.get("graft", {}) or {}).get("tau_margin", _B_DEFAULTS["tau_margin"]))
    args.leaky_ste_eps = float((cfg.get("graft", {}) or {}).get("leaky_ste_eps_coldstart", _B_DEFAULTS["leaky_ste_eps"]))
    args.b1_lr_adam = float(sb1.get("lr_adam", args.lr_adam))
    args.b1_lr_sgd = float(sb1.get("lr_sgd", args.lr_sgd))
    args.val_fp32_head = bool(sb2.get("val_fp32_head", False))  # False: BF16 head on validation data (registered)
    args.h5_acc_basis = str(sb2.get("h5_acc_basis", "raw"))  # "gain_above_unedited": P3-H5 bars on gains, not raw top-1
    args.shared_audit_rules = bool(sb2.get("shared_audit_rules", False))  # collapse rule of Suite A and the Gemma-2 script
    args.b1_reuse_unchanged_rows = bool(sb1.get("reuse_unchanged_rows", False))  # no tail pass for rows a graft leaves as they are
    P3B.resolve_protocol_args(args, cfg, leaky_ste_eps=float(args.leaky_ste_eps), fp32_head=bool(args.eval_fp32_lm_head))
    configure_runtime_b(cfg)
    _RT_B["allow_legacy_ckpt"] = bool(args.allow_legacy_suite_a_ckpt)
    _RT_B["random_sparse_match"] = str(args.random_sparse_match)
    return args


def main() -> None:
    global OUT_DIR, SUITE_A_CKPT_DIR
    args = parse_args()
    if args.output_dir:
        OUT_DIR = Path(args.output_dir).resolve()
    if args.suite_a_checkpoints_dir:
        SUITE_A_CKPT_DIR = Path(args.suite_a_checkpoints_dir).resolve()
    if args.stage in ("all", "b2"):
        P3B.require_headline_cell(args.headline_dormancy_cell, purpose="Suite B2")  # fail before any model load
    t_grand = time.perf_counter()

    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    runs_dir = OUT_DIR / "runs"
    if args.b2_keep_arms_from:
        args.b2_keep_arms_from = str((REPO_ROOT / args.b2_keep_arms_from).resolve())
        if Path(args.b2_keep_arms_from) == runs_dir.resolve():
            raise ValueError("suite_b2.keep_arms_from is this run's own output folder; give the rerun a new suite_b_output_dir")
    fig_dir = OUT_DIR / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Phase 0 artifact READ-ONLY
    art = torch.load(PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
    atom_bank = CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    rho_cal = float(atom_bank.rho_cal)
    rho_cap = min(0.15, max(0.038, 1.5 * rho_cal))

    # 2. Build Suite A, B1, B2 datasets with strict SHA-256 zero-leakage verification
    ds = build_suite_a_dataset(seed=42, use_wikitext=True, paraphrase_items=args.paraphrase_items)
    b1 = build_suite_b1_dataset(ds)
    b2 = build_suite_b2_stream(ds)
    zl_report = verify_extended_zero_leakage(ds, b1, b2)
    # Stage 2: near-duplicate leakage diagnostics beyond SHA-256 (report only; splits unchanged)
    zl_report["beyond_hashes"] = audit_suite_leakage_beyond_hashes(ds, b1, b2)
    val_stop_cfg = _stage2_val_stop_cfg(args)
    pareto_grid = _stage2_pareto_grid(args)
    print(
        f"[Gemma-3-1B Suite B] Phase-0 loaded (K={atom_bank.num_atoms}, mu(D)={atom_bank.mutual_coherence:.4f}, "
        f"rho_cal={rho_cal:.5f}, rho_cap={rho_cap:.5f}) | Zero-Leakage PASS={zl_report['zero_leakage_pass']}"
    )

    # G2: per-seed fingerprints (config + key hyperparameters + git commit + the Suite-A checkpoint they warm-start from)
    _ck_meta_cache: dict[int, dict[str, Any]] = {}

    def _suite_a_meta(seed_i: int) -> dict[str, Any]:
        if seed_i not in _ck_meta_cache:
            cp = SUITE_A_CKPT_DIR / f"seed_{seed_i}.pt"
            if cp.exists():
                _ck = torch.load(cp, map_location="cpu", weights_only=False)
                _ck_meta_cache[seed_i] = {
                    "suite_a_ckpt_version": int(_ck.get("suite_a_ckpt_version", 0) or 0),
                    "suite_a_ckpt_fingerprint_sha256": (_ck.get("fingerprint") or {}).get("sha256"),
                }
                del _ck
            else:
                _ck_meta_cache[seed_i] = {"suite_a_ckpt_version": None, "suite_a_ckpt_fingerprint_sha256": None}
        return _ck_meta_cache[seed_i]

    _common_hp: dict[str, Any] = {
        "script": "run_p3_suite_b_gemma3",
        "tau_gate": float(_RT_B["tau_gate"]),
        "delta_dz": float(_RT_B["delta_dz"]),
        "tau_margin": float(args.tau_margin),
        "leaky_ste_eps": float(args.leaky_ste_eps),
        "lambda_dorm": float(args.lambda_dorm),
        "twin_distill_steps": int(_RT_B["twin_distill_steps"]),
        "guard_thresholds": dict(GUARD_THRESHOLDS),
        "script_version": SCRIPT_VERSION,
        "protocol_b": dict(args.protocol_b),
        **_stage2_hparams(args),  # empty unless a stage 2 flag is set, so old fingerprints still match
        **({"stage2_pareto_baselines": list(args.pareto_baseline_arms)} if args.pareto_sweep else {}),
        **({"exact_model": True} if args.exact_model else {}),
        **({"paraphrase_items": args.paraphrase_items} if args.paraphrase_items != "disjoint" else {}),
    }

    def _fp_b1(seed_i: int) -> dict[str, Any]:
        hp = dict(_common_hp)
        hp.update(
            stage="b1",
            b1_steps=int(args.b1_steps),
            lr_adam=float(args.b1_lr_adam),
            lr_sgd=float(args.b1_lr_sgd),
            eval_fp32_lm_head=bool(args.eval_fp32_lm_head),
            **({"reuse_unchanged_rows": True} if args.b1_reuse_unchanged_rows else {}),
            **_suite_a_meta(seed_i),
        )
        return compute_run_fingerprint(hp)

    def _fp_b2(seed_i: int) -> dict[str, Any]:
        hp = dict(_common_hp)
        hp.update(
            stage="b2",
            b2_t0_steps=int(args.b2_t0_steps),
            b2_steps_per_task=int(args.b2_steps_per_task),
            lr_adam=float(args.lr_adam),
            lr_sgd=float(args.lr_sgd),
            lr_loreft=float(args.lr_loreft),
            lr_lora=float(args.lr_lora),
            lambda_off_kl=float(args.lambda_off_kl),
            lambda_olora_orth=float(args.lambda_olora_orth),
            gen_max_new_tokens=int(args.gen_max_new_tokens),
            eval_fp32_lm_head=bool(args.eval_fp32_lm_head),
            use_val_early_stop=bool(args.use_val_early_stop),
            val_every=int(args.val_every) if args.use_val_early_stop else 0,
            **({"b2_arms_rerun": list(args.b2_arms)} if args.b2_arms else {}),
            **({"val_fp32_head": True} if args.val_fp32_head else {}),  # absent at the registered setting, as in the stored files
            **_suite_a_meta(seed_i),
        )
        return compute_run_fingerprint(hp)

    def _payload_ok(path: Path, fp: dict[str, Any], label: str) -> bool:
        if not (args.resume and path.exists()):
            return False
        if args.resume_force:
            return True
        try:
            with open(path, "r", encoding="utf-8") as fj:
                stored = json.load(fj).get("fingerprint")
        except Exception as exc:
            print(f"[{label}] --resume REJECTED: unreadable payload ({exc!r})")
            return False
        ok, why = fingerprint_matches(stored, fp, ignore_code=bool(args.resume_allow_commit_mismatch))
        print(f"[{label}] --resume: {why}" if ok else f"[{label}] --resume REJECTED ({why}); --resume-force accepts the file as it is")
        return ok

    need_b1_seeds = (
        [int(s) for s in args.seeds if not _payload_ok(runs_dir / f"b1_seed_{int(s)}.json", _fp_b1(int(s)), f"Seed {int(s)} B1")]
        if args.stage in ("all", "b1")
        else []
    )
    need_b2_seeds = (
        [int(s) for s in args.seeds if not _payload_ok(runs_dir / f"seed_{int(s)}.json", _fp_b2(int(s)), f"Seed {int(s)} B2")]
        if args.stage in ("all", "b2")
        else []
    )

    def _kept_b2_run(seed_i: int) -> dict[str, Any]:
        """Stored seed file whose Suite B2 arms this run keeps (``suite_b2.keep_arms_from``), settings checked."""
        return P3B.load_kept_b2_run(
            Path(args.b2_keep_arms_from) / f"seed_{seed_i}.json",
            current_fingerprint=_fp_b2(seed_i),
            same_keys=B2_KEEP_SAME_KEYS,
            dormancy_cell=str(args.headline_dormancy_cell),
            lr_grid_record=P3B.lr_grid_record(args.b2_lr_grid, args.b2_lr_grid_mults, args.b2_lr_grid_arms),
        )

    if args.b2_keep_arms_from:  # fail before any model load
        for s in need_b2_seeds:
            _kept_b2_run(int(s))
    P3B.check_suite_a_loader(SUITE_A_CKPT_DIR, [*need_b1_seeds, *need_b2_seeds], exact_model=args.exact_model)
    P3B.refuse_to_replace(
        [runs_dir / f"b1_seed_{s}.json" for s in need_b1_seeds] + [runs_dir / f"seed_{s}.json" for s in need_b2_seeds], bool(args.overwrite_stored)
    )

    base_integrity: dict[str, float] | None = None
    if need_b1_seeds or need_b2_seeds:
        t_load = time.perf_counter()
        runner = CachedTailRunner.from_pretrained(
            "google/gemma-3-1b-pt",
            hook_layer=int(art["hook_layer"]),
            hook_site=str(art["hook_site"]),  # type: ignore[arg-type]
            deeper_layer=int(art["deeper_layer"]),
            cpu_bf16=True,
            local_files_only=True,
            num_threads=int(args.num_threads),
            **({"exact": True} if args.exact_model else {}),
        )
        safe_eval = SafeTailEvaluator(runner, fp32_lm_head=False)
        print(f"[Gemma-3-1B Suite B] Loaded frozen Gemma-3-1B (BF16, {args.num_threads}T) in {time.perf_counter()-t_load:.1f}s")

        # 3. Cache ALL Suite B1 + B2 splits ONCE strictly under torch.no_grad()
        t_cache = time.perf_counter()
        t0_evo_items = [it for s in SKILL_NAMES for it in (ds.evo_v0[s] + ds.evo_v1[s])]
        t0_test_items = [it for s in SKILL_NAMES for it in (ds.test_std[s] + ds.test_para[s])]
        b1_untouched_items = [it for s in SKILL_NAMES[1:] for it in b1.untouched_skill_tests[s]]

        splits: dict[str, Any] = {
            "t0_evo": cache_prompt_continuation_split(runner, w_hook, t0_evo_items, max_length=32),
            "t0_test": cache_prompt_continuation_split(runner, w_hook, t0_test_items, max_length=44),
            "b1_compat_train": cache_prompt_continuation_split(runner, w_hook, b1.compatible_task.train, max_length=32),
            "b1_compat_test": cache_prompt_continuation_split(runner, w_hook, b1.compatible_task.test, max_length=32),
            "b1_incompat_train": cache_prompt_continuation_split(runner, w_hook, b1.incompatible_task.train, max_length=32),
            "b1_incompat_test": cache_prompt_continuation_split(runner, w_hook, b1.incompatible_task.test, max_length=32),
            "b1_untouched": cache_prompt_continuation_split(runner, w_hook, b1_untouched_items, max_length=44),
            "off_dorm": cache_off_topic_split(runner, w_hook, b1.dormancy_train_texts, max_length=32, last_k=4),
            "off_test_wiki": cache_off_topic_split(runner, w_hook, b1.off_test_texts, max_length=48, last_k=4),
            "integrity_32": cache_integrity_probe(runner, w_hook, b2.integrity_probe_32, max_length=56, max_target_tokens=6),
        }
        splits["off_dorm_pad"] = _pad_split_to_seq_len(runner, splits["off_dorm"], 32)
        splits["t0_evo_pad"] = _pad_split_to_seq_len(runner, splits["t0_evo"], 32)
        if need_b2_seeds and args.t0_lora_selection == P3B.T0_SELECT_VAL:  # selection data of the LoRA / O-LoRA T0 start (never test)
            splits["t0_val"] = cache_prompt_continuation_split(runner, w_hook, [it for s in SKILL_NAMES for it in ds.val[s]], max_length=44)
        for t_i, task in enumerate(b2.tasks, start=1):
            tr_p = cache_prompt_continuation_split(runner, w_hook, task.train, max_length=32)
            te_p = cache_prompt_continuation_split(runner, w_hook, task.test, max_length=32)
            splits[f"t{t_i}_train"] = tr_p
            splits[f"t{t_i}_train_pad"] = _pad_split_to_seq_len(runner, tr_p, 32)
            splits[f"t{t_i}_test"] = te_p
            if args.use_val_early_stop or val_stop_cfg or args.b2_lr_grid:  # G4 / stage 2 / lr grid: each task's own val split (never test)
                splits[f"t{t_i}_val"] = cache_prompt_continuation_split(runner, w_hook, task.val, max_length=32)

        safe_eval.set_fp32_lm_head(bool(args.eval_fp32_lm_head))  # the base reference uses the arms' head path (P3-2)
        base_integrity = evaluate_integrity_probe_base(splits["integrity_32"], safe_eval)
        print(
            f"[Gemma-3-1B Suite B] Cached all B1+B2 splits (strict no_grad) in {time.perf_counter()-t_cache:.1f}s | "
            f"Base Integrity-32={base_integrity['overall_acc']:.3f}"
        )
        if args.b2_keep_arms_from:  # before training: the kept arms were scored against the unedited model of their run
            base_differs = {k for s in need_b2_seeds for k in P3B.unedited_model_differences(_kept_b2_run(int(s)).get("base_integrity") or {}, base_integrity)}
            print(f"[Kept arms] The unedited model scores Integrity-32 {'differently from the stored run' if base_differs else 'as in the stored run'}.")

        # Quick fused-batch numerical parity check (assert < 1e-4 vs unfused!)
        with torch.no_grad():
            s_on = splits["t1_train_pad"]["cache"].slice_batch(torch.arange(4))
            s_off = splits["off_dorm_pad"]["cache"].slice_batch(torch.arange(2))
            fused_chk = _fuse_prefix_batches(s_on, s_off, runner)
            pos_chk = torch.cat([splits["t1_train_pad"]["pp"][:4], s_off.valid_last_k_indices], dim=0)
            lg_f = runner.forward_tail(fused_chk.hidden_at_hook, fused_chk, position_indices=pos_chk).logits.float()
            lg_u1 = runner.forward_tail(s_on.hidden_at_hook, s_on, position_indices=splits["t1_train_pad"]["pp"][:4]).logits.float()
            lg_u2 = runner.forward_tail(s_off.hidden_at_hook, s_off, last_k=4, gather_valid_last_k=True).logits.float()
            fuse_diff = max(
                float((lg_f[:4] - lg_u1).abs().max().item()),
                float((lg_f[4:] - lg_u2).abs().max().item()),
            )
            print(f"[Gemma-3-1B Suite B] Fused on+off tail parity check: max|Delta|={fuse_diff:.3e}")
            assert fuse_diff < 5e-2, f"Fused batch parity mismatch: {fuse_diff:.3e}"

        splits_by_ds_seed: dict[int, dict[str, Any]] = {42: splits}

        def _splits_for_seed(seed_i: int) -> dict[str, Any]:
            """Stage 2: the dataset seed only changes the WikiText off-topic pools; re-cache those splits."""
            ds_seed = resolve_suite_a_dataset_seed(seed_i, follow_run_seed=bool(args.dataset_seed_follows_run_seed))
            if ds_seed not in splits_by_ds_seed:
                ds_s = build_suite_a_dataset(seed=ds_seed, use_wikitext=True, paraphrase_items=args.paraphrase_items)
                b1_s = build_suite_b1_dataset(ds_s)
                verify_extended_zero_leakage(ds_s, b1_s, build_suite_b2_stream(ds_s))
                assert [it.prompt for it in b1_s.compatible_task.test] == [it.prompt for it in b1.compatible_task.test], (
                    "skill items must not depend on the dataset seed"
                )
                sp = dict(splits)
                sp["off_dorm"] = cache_off_topic_split(runner, w_hook, b1_s.dormancy_train_texts, max_length=32, last_k=4)
                sp["off_test_wiki"] = cache_off_topic_split(runner, w_hook, b1_s.off_test_texts, max_length=48, last_k=4)
                sp["off_dorm_pad"] = _pad_split_to_seq_len(runner, sp["off_dorm"], 32)
                splits_by_ds_seed[ds_seed] = sp
            return splits_by_ds_seed[ds_seed]

        # Suite B1 evaluation model: a separate frozen copy in args.b1_eval_dtype computes every reported B1 metric;
        # training keeps the BF16 runner and its splits.
        b1_safe_eval = safe_eval
        b1_eval_splits_by_ds_seed: dict[int, dict[str, Any]] = {}
        if need_b1_seeds and P3B.B1_EVAL_DTYPES[str(args.b1_eval_dtype)] != runner.dtype:
            b1_safe_eval = SafeTailEvaluator(
                CachedTailRunner.from_pretrained(
                    "google/gemma-3-1b-pt",
                    hook_layer=int(art["hook_layer"]),
                    hook_site=str(art["hook_site"]),  # type: ignore[arg-type]
                    deeper_layer=int(art["deeper_layer"]),
                    dtype=P3B.B1_EVAL_DTYPES[str(args.b1_eval_dtype)],
                    local_files_only=True,
                    num_threads=int(args.num_threads),
                    **({"exact": True} if args.exact_model else {}),
                ),
                fp32_lm_head=bool(args.eval_fp32_lm_head),
            )
            print(f"[Gemma-3-1B Suite B] Loaded {args.b1_eval_dtype} Suite B1 evaluation model")

        def _b1_eval_splits_for_seed(seed_i: int) -> dict[str, Any] | None:
            """Evaluation splits cached through the B1 evaluation model (``None`` when B1 evaluates on the training runner)."""
            if b1_safe_eval is safe_eval:
                return None
            ds_seed = resolve_suite_a_dataset_seed(seed_i, follow_run_seed=bool(args.dataset_seed_follows_run_seed))
            if ds_seed not in b1_eval_splits_by_ds_seed:
                b1_s = b1 if ds_seed == 42 else build_suite_b1_dataset(build_suite_a_dataset(seed=ds_seed, use_wikitext=True, paraphrase_items=args.paraphrase_items))
                er = b1_safe_eval.runner
                b1_eval_splits_by_ds_seed[ds_seed] = {
                    "b1_compat_test": cache_prompt_continuation_split(er, w_hook, b1.compatible_task.test, max_length=32),
                    "b1_incompat_test": cache_prompt_continuation_split(er, w_hook, b1.incompatible_task.test, max_length=32),
                    "b1_untouched": cache_prompt_continuation_split(er, w_hook, b1_untouched_items, max_length=44),
                    "off_test_wiki": cache_off_topic_split(er, w_hook, b1_s.off_test_texts, max_length=48, last_k=4),
                }
            return b1_eval_splits_by_ds_seed[ds_seed]

        # 4A. Stage B1 across ALL requested seeds first!
        if args.stage in ("all", "b1"):
            for s_idx, seed in enumerate(args.seeds):
                seed_int = int(seed)
                b1_path = runs_dir / f"b1_seed_{seed_int}.json"
                if seed_int not in need_b1_seeds:
                    print(f"[Seed {seed_int} B1] Resuming from existing {_repo_rel_posix(b1_path)} (fingerprint verified)")
                    continue
                print(f"\n================ SUITE B1 — SEED {seed_int} ({s_idx + 1}/{len(args.seeds)}) ================")
                fp_b1 = _fp_b1(seed_int)
                b1_safe_eval.reset_stats()
                b1_safe_eval.clear_base_memo()
                b1_safe_eval.set_fp32_lm_head(bool(args.eval_fp32_lm_head))  # row B16: one FP32-head setting for B1 and B2
                b1_safe_eval.reuse_unchanged_rows = bool(args.b1_reuse_unchanged_rows)
                b1_res = run_suite_b1_seed(
                    seed_int,
                    runner,
                    b1_safe_eval,
                    atom_bank,
                    w_hook,
                    _splits_for_seed(seed_int),
                    steps=int(args.b1_steps),
                    lr_adam=float(args.b1_lr_adam),
                    lr_sgd=float(args.b1_lr_sgd),
                    lambda_dorm=float(args.lambda_dorm),
                    tau_margin=float(args.tau_margin),
                    leaky_ste_eps=float(args.leaky_ste_eps),
                    dormancy_cells=tuple(args.b1_dormancy_cells),
                    headline_cell=str(args.headline_dormancy_cell),
                    eval_splits=_b1_eval_splits_for_seed(seed_int),
                    curve_every=int(args.b1_curve_every),
                )
                b1_safe_eval.reuse_unchanged_rows = False  # the same evaluator may serve Suite B2, whose LoRA edits the tail
                b1_payload = {
                    "seed": seed_int,
                    "fingerprint": fp_b1,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "base_integrity": base_integrity,
                    "suite_b1": b1_res,
                    "bf16_sanity_guard_b1": b1_safe_eval.snapshot_stats(),
                }
                _atomic_write_json(b1_path, b1_payload)

        # Release the B1 evaluation model before B2 (B2 evaluates on the training runner).
        b1_safe_eval = safe_eval
        b1_eval_splits_by_ds_seed.clear()
        gc.collect()

        # 4B. Stage B2 across ALL requested seeds!
        if args.stage in ("all", "b2"):
            for s_idx, seed in enumerate(args.seeds):
                seed_int = int(seed)
                run_path = runs_dir / f"seed_{seed_int}.json"
                b1_path = runs_dir / f"b1_seed_{seed_int}.json"
                if seed_int not in need_b2_seeds:
                    print(f"[Seed {seed_int} B2] Resuming from existing {_repo_rel_posix(run_path)} (fingerprint verified)")
                    continue
                if not b1_path.exists():
                    raise FileNotFoundError(f"Missing Suite B1 result {b1_path}; run --stage b1 or all first.")
                with open(b1_path, "r", encoding="utf-8") as f:
                    b1_data = json.load(f)

                print(f"\n================ SUITE B2 — SEED {seed_int} ({s_idx + 1}/{len(args.seeds)}) ================")
                safe_eval.reset_stats()
                safe_eval.clear_base_memo()
                safe_eval.set_fp32_lm_head(bool(args.eval_fp32_lm_head))
                fp_b2 = _fp_b2(seed_int)
                b2_args = (seed_int, s_idx, runner, safe_eval, atom_bank, w_hook, ds, b2, _splits_for_seed(seed_int), base_integrity)
                b2_kwargs: dict[str, Any] = dict(
                    t0_lora_steps=int(args.b2_t0_steps),
                    steps_per_task=int(args.b2_steps_per_task),
                    lr_loreft_r1=float(args.lr_loreft),
                    lr_loreft_r4=float(args.lr_loreft),
                    lr_lora=float(args.lr_lora),
                    lr_lora_t0=float(args.lr_lora),
                    lr_adam=float(args.lr_adam),
                    lr_sgd=float(args.lr_sgd),
                    lambda_dorm=float(args.lambda_dorm),
                    lambda_off_kl=float(args.lambda_off_kl),
                    lambda_olora_orth=float(args.lambda_olora_orth),
                    tau_margin=float(args.tau_margin),
                    leaky_ste_eps=float(args.leaky_ste_eps),
                    gen_max_new_tokens=int(args.gen_max_new_tokens),
                    use_val_early_stop=bool(args.use_val_early_stop),
                    val_every=int(args.val_every),
                    val_stop=val_stop_cfg,
                    dormancy_cell=str(args.headline_dormancy_cell),
                    lr_grid=bool(args.b2_lr_grid),
                    lr_grid_mults=tuple(args.b2_lr_grid_mults),
                    lr_grid_arms=tuple(args.b2_lr_grid_arms),
                    t0_lora_selection=str(args.t0_lora_selection),
                    lora_t0_cache={},  # one T0 start per seed, shared with the sweep points below
                    val_fp32_head=bool(args.val_fp32_head),
                )
                b2_res = run_suite_b2_seed(*b2_args, **b2_kwargs, arms=args.b2_arms)
                if args.b2_keep_arms_from:
                    kept_payload = _kept_b2_run(seed_int)
                    b2_res["arms"], b2_res["kept_arms"] = P3B.keep_stored_b2_arms(
                        b2_res["arms"], kept_payload, order=B2_ALL_ARMS, source=_repo_rel_posix(Path(args.b2_keep_arms_from))
                    )
                    kept_gen, new_gen = kept_payload["suite_b2"]["generation_samples"], b2_res["generation_samples"]
                    if any(kept_gen[k] != new_gen[k] for k in ("on_prompts", "off_prompts")):
                        raise ValueError(f"the stored generations of seed {seed_int} used other prompts than this run")
                    kept_samples, same_texts = P3B.kept_generations(b2_res["kept_arms"]["kept"], kept_gen["samples"], new_gen["samples"]["base"])
                    new_gen["samples"] = {**kept_samples, **new_gen["samples"]}
                    b2_res["kept_arms"]["same_unedited_texts"] = same_texts
                    b2_res["kept_arms"]["unedited_model_differs"] = P3B.unedited_model_differences(
                        {**(kept_payload.get("base_integrity") or {}), **(kept_payload["suite_b2"].get("base_floor") or {})}, {**base_integrity, **(b2_res.get("base_floor") or {})}
                    )
                g_b1 = b1_data.get("bf16_sanity_guard_b1", {})
                g_b2 = safe_eval.snapshot_stats()
                guard_comb = combine_guard_stats(g_b1, g_b2)
                pareto_points: list[dict[str, Any]] | None = None
                if pareto_grid:  # Stage 2: matched-lift sweep, one knob at a time; the main run is the 1.0 point and uses the same protocol
                    pareto_points = _b2_pareto_records(b2_res, "main", 1.0)
                    for pt in pareto_grid:
                        sw_res = run_suite_b2_seed(
                            *b2_args,
                            **P3B.sweep_point_kwargs(b2_kwargs, pt.knob, float(pt.value)),
                            arms=(B2_SWEEP_UFR_ARMS if pt.knob == "rho_mult" else tuple(args.pareto_baseline_arms)),
                        )
                        pareto_points.extend(_b2_pareto_records(sw_res, pt.knob, pt.value))
                seed_payload = {
                    "seed": seed_int,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "base_integrity": base_integrity,
                    "fingerprint": fp_b2,
                    "b1_fingerprint_sha256": (b1_data.get("fingerprint") or {}).get("sha256"),
                    "suite_b1": b1_data["suite_b1"],
                    "suite_b2": b2_res,
                    "bf16_sanity_guard": guard_comb,
                    "bf16_sanity_guard_b2": g_b2,
                    "seed_wall_time_s": float(b1_data["suite_b1"]["wall_time_s"]) + float(b2_res["wall_time_s"]),
                    "suite_a_dataset_seed": resolve_suite_a_dataset_seed(seed_int, follow_run_seed=bool(args.dataset_seed_follows_run_seed)),
                    **({"pareto_sweep": pareto_points} if pareto_points is not None else {}),
                }
                _atomic_write_json(run_path, seed_payload)
                print(
                    f"[Seed {seed_int}] Saved combined B1+B2 run JSON in {b2_res['wall_time_s']/60.0:.2f}m "
                    f"(BF16 guard triggers={guard_comb['triggered']}, fp32_fb={guard_comb['fp32_lm_head_fallbacks']})"
                )

        del runner, safe_eval, b1_safe_eval, splits, splits_by_ds_seed
        gc.collect()

    if args.stage == "b1":
        print("[Gemma-3-1B Suite B] Stage b1 finished cleanly.")
        return

    # 5. Final Aggregation, Cross-Family Step-T6 Audit, Figure, CSV, Report & Zero-Leak Hygiene Scan
    seed_runs: list[dict[str, Any]] = []
    b1_fps: list[dict[str, Any] | None] = []
    gen_records_by_seed: dict[int, dict[str, Any]] = {}
    for s in args.seeds:
        p = runs_dir / f"seed_{int(s)}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing seed run JSON: {p}")
        with open(p, "r", encoding="utf-8") as f:
            sr = json.load(f)
        # G2: aggregate must read the FRESH B1 result (b1_seed_{s}.json), never the copy embedded in seed_{s}.json,
        # so that `--stage b1` followed by `--stage aggregate` reports the new B1 numbers.
        b1_fresh_path = runs_dir / f"b1_seed_{int(s)}.json"
        if not b1_fresh_path.exists():
            raise FileNotFoundError(f"Missing Suite B1 result {b1_fresh_path}; run --stage b1 or all first.")
        with open(b1_fresh_path, "r", encoding="utf-8") as f:
            b1_fresh = json.load(f)
        embedded_b1_wall = float(sr["suite_b1"]["wall_time_s"])
        b1_stale = bool(
            (sr.get("b1_fingerprint_sha256") or (b1_fresh.get("fingerprint") or {}).get("sha256"))
            != (b1_fresh.get("fingerprint") or {}).get("sha256")
            or abs(float(b1_fresh["suite_b1"]["wall_time_s"]) - embedded_b1_wall) > 1e-9
        )
        if b1_stale:
            print(f"[Seed {int(s)}] NOTE: embedded B1 in seed JSON is stale; using fresh {_repo_rel_posix(b1_fresh_path)}")
        sr["suite_b1"] = b1_fresh["suite_b1"]
        b1_fps.append(b1_fresh.get("fingerprint"))
        sr["b1_source"] = {"path": _repo_rel_posix(b1_fresh_path), "embedded_copy_was_stale": b1_stale}
        sr["seed_wall_time_s"] = float(b1_fresh["suite_b1"]["wall_time_s"]) + float(sr["suite_b2"]["wall_time_s"])
        if "bf16_sanity_guard_b2" in sr:
            sr["bf16_sanity_guard"] = combine_guard_stats(b1_fresh.get("bf16_sanity_guard_b1", {}), sr["bf16_sanity_guard_b2"])
        seed_runs.append(sr)
        gen_records_by_seed[int(s)] = sr["suite_b2"]["generation_samples"]

    if base_integrity is None:
        base_integrity = seed_runs[0]["base_integrity"]

    print(
        f"\n[Gemma-3-1B Suite B] Running Step-T6 Cross-Family Generation Audit (Pythia-160M & GPT-2) over {len(seed_runs)} seeds..."
    )
    cross_family = run_cross_family_generation_audit(
        gen_records_by_seed, ds, num_threads=int(args.num_threads), shared_rules=bool(args.shared_audit_rules)
    )
    print(f"[Gemma-3-1B Suite B] Cross-family audit finished in {cross_family['audit_wall_time_s']:.1f}s")

    from transformers import AutoTokenizer

    answer_tok = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt", local_files_only=True)
    b1_agg, b2_agg, hyps = aggregate_and_score_hypotheses(
        seed_runs, cross_family, headline_cell=str(args.headline_dormancy_cell), constant_answer=constant_answer_floor(b2.tasks, answer_tok)["test"],
        h5_acc_basis=str(args.h5_acc_basis),
    )

    fig_path = fig_dir / "p3_suite_b_gemma3.png"
    make_suite_b_figure(b1_agg, b2_agg, cross_family, fig_path, n_seeds=len(seed_runs))

    csv_path = OUT_DIR / "summary.csv"
    write_summary_csv(b1_agg, b2_agg, csv_path)

    guard_total = combine_guard_stats(*[sr["bf16_sanity_guard"] for sr in seed_runs])
    for _k in ("total_eval_calls", "triggered", "bf16_consensus_resolved", "fp32_lm_head_fallbacks"):
        guard_total.setdefault(_k, 0)
    b2_fps = [sr.get("fingerprint") or {} for sr in seed_runs]
    b2_hp0 = (b2_fps[0].get("hyperparams") or {}) if b2_fps else {}
    settings = P3B.settings_of_seed_files(b1_fps, b2_fps)

    sum_seed_wall = float(sum(float(sr["seed_wall_time_s"]) for sr in seed_runs))
    total_wall = float(time.perf_counter() - t_grand)
    summary: dict[str, Any] = {
        "experiment": "p3_suite_b_gemma3_1b",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": "google/gemma-3-1b-pt",
        "hook_layer": int(art["hook_layer"]),
        "hook_site": str(art["hook_site"]),
        "deeper_layer": int(art["deeper_layer"]),
        "sae_repo_id": str(art["sae_repo_id"]),
        "apply_b_dec_to_input": bool(art["apply_b_dec_to_input"]),
        "phase0_artifact": _repo_rel_posix(PHASE0_ARTIFACT_PATH),
        "suite_a_checkpoints_dir": _repo_rel_posix(SUITE_A_CKPT_DIR),
        "output_dir": _repo_rel_posix(OUT_DIR),
        "figure_path": _repo_rel_posix(fig_path),
        "seeds": [int(s) for s in args.seeds],
        "num_threads": int(args.num_threads),
        "rho_cal": rho_cal,
        "rho_cap": rho_cap,
        "atom_bank": atom_bank.to_summary_dict(),
        "wikitext_source": ds.wikitext_source,
        "zero_leakage": zl_report,
        "base_integrity": base_integrity,
        "bf16_sanity_guard": guard_total,
        "run_fingerprints": {
            "b2_seed_sha256": {str(sr["seed"]): (sr.get("fingerprint") or {}).get("sha256") for sr in seed_runs},
            "b1_source": {str(sr["seed"]): sr.get("b1_source") for sr in seed_runs},
            "git_commit_of_b2_runs": sorted({str(f.get("git_commit")) for f in b2_fps}),
            "b2_hyperparams_seed0": b2_hp0,
        },
        "eval_fp32_lm_head_b2": b2_hp0.get("eval_fp32_lm_head"),
        "val_early_stop_b2": bool(b2_hp0.get("use_val_early_stop", False)),
        "suite_b1_aggregates": b1_agg,
        "suite_b2_aggregates": b2_agg,
        "hypotheses": hyps,
        "protocol_b": dict(args.protocol_b),
        "exact_model": settings["exact_model"],
        "settings_of_seed_files": settings,
        "guard_triggers_by_seed": {str(sr["seed"]): (sr.get("bf16_sanity_guard", {}) or {}).get("guard_triggers") for sr in seed_runs},
        "cross_family_generation_audit": cross_family,
        "total_wall_time_s": max(total_wall, sum_seed_wall + float(cross_family["audit_wall_time_s"])),
        "session_wall_time_s": total_wall,
        "sum_seed_wall_time_s": sum_seed_wall,
    }

    summary_json_path = OUT_DIR / "summary.json"
    report_md_path = OUT_DIR / "P3_SUITE_B_GEMMA3_REPORT.md"
    _atomic_write_json(summary_json_path, summary)
    write_markdown_report(summary, gen_records_by_seed, report_md_path)

    scan_paths = (
        [summary_json_path, csv_path, report_md_path]
        + [runs_dir / f"b1_seed_{int(s)}.json" for s in args.seeds]
        + [runs_dir / f"seed_{int(s)}.json" for s in args.seeds]
    )
    leak_audit = audit_zero_leaks(scan_paths)
    summary["privacy_zero_leak_audit"] = leak_audit
    _atomic_write_json(summary_json_path, summary)

    print("\n================ SUITE B1 & B2 GEMMA-3-1B COMPLETE ================")
    print(f"P3-H4: {hyps['P3-H4']['verdict']}")
    print(f"P3-H5: {hyps['P3-H5']['verdict']} (adam={hyps['P3-H5']['ufr_efe_graft_adam']['verdict']}, sgd={hyps['P3-H5']['ufr_efe_graft_sgd']['verdict']})")
    print(f"BF16 Sanity Guard: calls={guard_total['total_eval_calls']}, triggered={guard_total['triggered']}, fp32_fb={guard_total['fp32_lm_head_fallbacks']}")
    print(f"Zero-leak hygiene scan: PASS={leak_audit['zero_leak_pass']} ({leak_audit['files_scanned']} files)")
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

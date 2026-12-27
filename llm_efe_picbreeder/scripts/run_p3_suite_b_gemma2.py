"""Paper 3 Wave 2 — Tier-2 Gemma-2-2B + Matryoshka 32k Suite B1 (P3-H4) & Suite B2 (P3-H5) Runner.

Executes the complete 5-seed continual editing & live-LLM UFR+X forgetting benchmark on
frozen ``google/gemma-2-2b`` (``L20 -> L21..L25``, ``chanind 32k Matryoshka``,
``apply_b_dec=True``, ``final_logit_softcapping=30.0``, ``rho_cal=0.0650``,
``mu(D)=0.1595``), warm-starting strictly from Wave 1 Suite A checkpoints
(``outputs/paper3/p3_suite_a_gemma2_2b/checkpoints/seed_{42,137,256,512,1024}.pt``):

  1. **Suite B1 — Live-LLM ``UFR+X`` Forgetting Double-Dissociation (``P3-H4``):**
     - 4 architectures (ALL sharing IDENTICAL ``C^1`` deadzone + ``tilde_Pi_{R_t}`` +
       curated SAE span ``D`` + ``L_dorm`` -> ZERO deadzone confound!):
         * ``sparse_dag_ufr`` (support-preserved ``DifferentiableDAG`` from Wave 1 ``ufr_efe_graft``)
         * ``dense_ufr_x`` (lossless ``LayerizedDAG`` clone with all ``Omega_bar`` unlocked)
         * ``random_sparse_mask`` (``RandomSparseMaskControl`` with the evolved graph's trainable and live
           parameter counts, distilled to ``T_0`` parity; ``suite_b1.random_sparse_match: edges`` is the registered arm)
         * ``dense_mlp_1216`` (Wave 1 ``dense_mlp_1216``)
     - x 2 optimizers (``adam`` vs. ``sgd``)
     - x 2 regimes (``compatible`` single-skill ``S1`` edit vs. ``incompatible`` entangled
       4-skill XOR edit) live through frozen ``L21..L25``.
     - Logs Step-1 & Step-2 off-support awakening, target CE drop & lift, untouched
       ``S2..S8`` forgetting KL & lift drop, off-topic ``WikiText-2`` KL/PPL, exact
       double-dissociation ratios, and the forgetting-KL and CE-drop curves that ``P3-H4`` is matched on.

  2. **Suite B2 — Full 6-Task Sequential Continual Stream (``T_1 -> ... -> T_6``, ``P3-H5``):**
     - Matched ``T_0`` Warm-Start Fairness Lock across ALL 12 continual gradient arms
       (+ 2 non-parametric steering references = 14 arms total):
         1.  ``ufr_efe_graft_sgd``      (Wave 1 ``ufr_efe_graft`` ``DifferentiableDAG``, Vanilla SGD)
         2.  ``ufr_efe_graft_adam``     (Wave 1 ``ufr_efe_graft`` ``DifferentiableDAG``, Adam)
         3.  ``dense_ufr_x_sgd``        (Wave 1 lossless ``LayerizedDAG`` clone, Vanilla SGD)
         4.  ``dense_ufr_x_adam``       (Wave 1 lossless ``LayerizedDAG`` clone, Adam)
         5.  ``random_sparse_mask``     (``T_0``-distilled random sparse control, Adam)
         6.  ``dense_mlp_1216``         (Wave 1 ``dense_mlp_1216``, Adam)
         7.  ``dense_mlp_9220``         (Wave 1 ``dense_mlp_9220``, Adam)
         8.  ``direct_goal_neat``       (Wave 1 ``direct_goal_neat`` ``DifferentiableDAG``, Adam)
         9.  ``loreft_r1``              (Wave 1 ``loreft_r1``, Adam + matched off-KL reg)
         10. ``loreft_r4``              (Wave 1 ``loreft_r4``, Adam + matched off-KL reg)
         11. ``continual_lora_qv``      (Rank-4 tail ``q_proj/v_proj`` LoRA, ``T_0`` warm-start of at most 120 steps,
                                         selected on Suite A's val split, + off-KL reg)
         12. ``continual_olora_qv``     (Rank-4 tail ``q_proj/v_proj`` O-LoRA, identical ``T_0`` warm-start,
                                         stores ``A_{T_0}..A_{T_5}``, exact Frobenius orthogonality + off-KL reg)
         13. ``conditional_cast``       (Wave 1 CAST + sequential per-task condition bank)
         14. ``static_caa``             (Wave 1 CAA + sequential per-task DiffMean bank)
     - Logs at EVERY step ``t in {0..6}``: current task lift/top1/top5/success, BWT retention
       across ``T_0..T_{t-1}`` & ``T_1..T_{t-1}``, cumulative untouched-concept forgetting KL,
       held-out ``WikiText-2`` KL & PPL ratio, 32-item Reasoning/Integrity (``Int-32``),
       Shuttleworth intruder-dim SVD & SAE-span orthogonal leak, PLUS Step-``T_6`` 48-token
       KV-cached generations audited blindly on unseen ``Pythia-160M`` & ``GPT-2``.

  3. **Transient Windows PyTorch ``oneDNN``/``bfloat16`` ``lm_head`` Sanity-Retry Guard:**
     Wraps all live tail evaluations with automatic 2-pass consensus + FP32 ``lm_head``
     fallback on any outlier/mismatch, recording exact guard telemetry in ``summary.json``.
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
import copy
import csv
import gc
import hashlib
import itertools
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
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

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.provenance import code_state
from efe_picbreeder.provenance import file_sha256 as _shared_file_sha256
from efe_picbreeder.stats import paired_comparison as _shared_paired_comparison

from llm_efe_picbreeder.diagnostics.compositional_ufr import CrossFamilyTransferAuditor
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
    CuratedAtomBank,
    DenseMLPResidualAdapter,
    LoReFTAdapter,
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
from llm_efe_picbreeder.teacher.discrete_eot import compute_ngram_repetition
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection
from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P3B
from llm_efe_picbreeder.grafting.p3_suite_b_protocol import (
    B2_STEPS_PER_TASK_DEFAULT,
    B1_STEPS_DEFAULT,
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

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
PHASE0_ARTIFACT_PATH = PKG_ROOT / "outputs" / "paper3" / "p3_phase0_sanity" / "gemma2_2b_artifacts.pt"
WAVE1_CKPT_DIR = PKG_ROOT / "outputs" / "paper3" / "p3_suite_a_gemma2_2b" / "checkpoints"
OUT_DIR = PKG_ROOT / "outputs" / "paper3" / "p3_suite_b_gemma2_2b"

DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)

B1_ARCHITECTURES: tuple[str, ...] = (
    "sparse_dag_ufr",
    "dense_ufr_x",
    "random_sparse_mask",
    "dense_mlp_1216",
)
B1_OPTIMIZERS: tuple[str, ...] = ("adam", "sgd")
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
B2_STEERING_REFS: tuple[str, ...] = (
    "conditional_cast",
    "static_caa",
    NO_ADAPTER_ARM,  # stage 2: frozen base through the identical evaluation path
)
B2_ALL_ARMS: tuple[str, ...] = B2_GRADIENT_ARMS + B2_STEERING_REFS

B2_GEN_AUDIT_ARMS: tuple[str, ...] = (
    "base",
    "ufr_efe_graft_sgd",
    "ufr_efe_graft_adam",
    "dense_ufr_x_adam",
    "dense_mlp_1216",
    "loreft_r4",
    "continual_lora_qv",
    "continual_olora_qv",
    "conditional_cast",
)


# Bump when result-affecting logic of this script changes (stored in the run fingerprint, G2).
SCRIPT_VERSION = "p3_suite_b_gemma2/2026-12-09-unified-v6"  # v4: audit fixes P3-14 (FP32-head val scoring), P3-15 (stratified T0 distill data); v5: Suite B1 evaluation in b1_eval_dtype; v6: LoRA T0 start selected on val, live-parameter-matched random sparse control, B1 curves for the matched-CE-drop score

# Suite B1 evaluation dtype (2026-12-21, P3-11 rounding test). Training stays on the BF16 runner; every
# reported B1 metric is computed by a separate frozen model in this dtype. BF16 evaluation adds a KL
# floor of about 4e-4 to any residual edit, the scale of the B1 forgetting KLs, so "float32" is the pure path.
B1_EVAL_DTYPES: dict[str, torch.dtype] = P3B.B1_EVAL_DTYPES
B1_EVAL_PACK_KEYS: tuple[str, ...] = ("b1_compat_test", "b1_incompat_test", "b1_untouched", "off_wiki")

# Decision 11: ONE guard threshold set for both models (``GUARD_THRESHOLDS`` is the shared object from
# ``p3_suite_b_protocol``), applied identically to every arm. With the FP32 head (default) the guard only
# counts anomalies; with the BF16 head it re-measures. ``is_bounded_span`` no longer changes any threshold.

# G4: validation-based early stopping defaults (baselines only, opt-in via --use-val-early-stop).
VAL_EARLY_STOP_EVERY = 5
VAL_EARLY_STOP_PATIENCE = 3


# ---------------------------------------------------------------------------
# Path Hygiene, Atomic I/O, Zero-Leak Guard & Exact 5-Seed Statistics
# ---------------------------------------------------------------------------


def to_repo_rel_posix(path: Path) -> str:
    return P3B.repo_rel_posix(path, REPO_ROOT)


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
        json.dump(_json_sanitize(payload), f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    home_user = Path.home().name
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
        ("win_users_bs", re.compile(r"[A-Za-z]:\\Users", re.IGNORECASE)),
        ("win_users_fs", re.compile(r"[A-Za-z]:/Users", re.IGNORECASE)),
        ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
        ("parent_research_rel", re.compile(r"\.\.[\\/]Research", re.IGNORECASE)),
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


def _opt_float(v: Any) -> float | None:
    """``None`` stays ``None`` (explicit 'not measured'); anything else -> float."""
    return None if v is None else float(v)


def _fmt_opt(d: Any, fmt: str = ".3f") -> str:
    """Format ``d['mean']`` (or a bare number); ``n/m`` when the metric was not measured."""
    v = d.get("mean") if isinstance(d, dict) else d
    if v is None:
        return "n/m"
    return f"{float(v):{fmt}}"


def _agg_list(vals: Sequence[float | None]) -> dict[str, Any]:
    """Seed aggregation (ddof=1).  ``None`` entries (metric not measured) are excluded and counted;
    if nothing was measured the stats are ``None`` with ``status='not_measured'`` (never a fake 0)."""
    raw = list(vals)
    xs = [float(v) for v in raw if v is not None]
    n_missing = len(raw) - len(xs)
    if not xs:
        return {
            "n": 0,
            "n_missing": n_missing,
            "mean": None,
            "sd_ddof1": None,
            "min": None,
            "max": None,
            "per_seed": [None] * len(raw),
            "status": "not_measured",
        }
    m, sd = _sample_mean_sd(xs)
    out: dict[str, Any] = {
        "n": len(xs),
        "mean": m,
        "sd_ddof1": sd,
        "min": float(min(xs)),
        "max": float(max(xs)),
        "per_seed": [(None if v is None else float(v)) for v in raw],
    }
    if n_missing:
        out["n_missing"] = n_missing
        out["status"] = "partially_measured"
    return out


# ---------------------------------------------------------------------------
# G2: run fingerprint (git commit + resolved hyperparameters + checkpoint hash)
# ---------------------------------------------------------------------------


def _git_commit_info() -> dict[str, Any]:
    """Commit and state of the code that runs: those of the start of the script, also after the checkout has moved on."""
    state = code_state(REPO_ROOT)
    return {"commit": state["git_commit"], "dirty": state["git_dirty"] if state["git_commit"] != "unknown" else None}


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    return _shared_file_sha256(path)


_FP_ARG_KEYS: tuple[str, ...] = (
    "b1_steps",
    "b2_steps",
    "t0_lora_steps",
    "batch_size",
    "off_batch_size",
    "b1_batch_size",
    "lr_adam",
    "lr_sgd",
    "b1_lr_adam",
    "b1_lr_sgd",
    "lr_loreft",
    "lr_lora",
    "lambda_dorm",
    "b1_lambda_dorm",
    "lambda_off_kl",
    "lambda_olora_orth",
    "gen_max_new_tokens",
    "tau_margin",
    "eps_ste_coldstart",
    "lora_rank",
    "lora_alpha",
    "layerize_atol",
    "use_val_early_stop",
    "eval_fp32_lm_head",
    "b1_eval_dtype",
    "b1_curve_every",
    "random_sparse_match",
    "t0_lora_selection",
    # shared Suite B protocol (decisions 9-12)
    "b1_dormancy_cells",
    "headline_dormancy_cell",
    "b2_lr_grid",
    "b2_lr_grid_mults",
    "b2_lr_grid_arms",
)


def compute_run_fingerprint(
    kind: str,
    seed: int,
    args: Any,
    ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """SHA-256 over {git commit, resolved hyperparameters, Suite A ckpt hash, script version, guard}.

    The raw YAML is not hashed (audit P3-1): run metadata such as ``experiment.name`` and ``experiment.seeds``
    does not change a seed's result, and every YAML value the script reads is resolved into ``args`` and hashed
    through ``_FP_ARG_KEYS``, as in the Gemma-3 script.
    """
    git = _git_commit_info()
    comps: dict[str, Any] = {
        "kind": str(kind),
        "seed": int(seed),
        "script_version": SCRIPT_VERSION,
        "git": git,
        "hyperparams": {k: getattr(args, k, None) for k in _FP_ARG_KEYS},
        "guard_thresholds": dict(GUARD_THRESHOLDS),
        "wave1_ckpt_sha256": (_file_sha256(ckpt_path) if ckpt_path is not None else None),
    }
    if hasattr(args, "val_early_stop_all"):  # stage 2 keys only when a stage 2 flag is set, so old fingerprints still match
        comps.update(_stage2_hparams(args))
        if getattr(args, "pareto_sweep", False):
            comps["stage2_pareto_baselines"] = list(args.pareto_baseline_arms)
    if kind == "b2" and getattr(args, "b2_arms", None):
        comps["b2_arms_rerun"] = list(args.b2_arms)
    # Settings that enter only when they are not the registered ones, so that stored fingerprints keep their value.
    for flag in ("static_applied_vector", "static_t0_mean_vector", "cast_gain_from_checkpoint"):
        if kind == "b2" and getattr(args, flag, False):
            comps[flag] = True
    if getattr(args, "exact_model", False):
        comps["exact_model"] = True
    if getattr(args, "paraphrase_items", "disjoint") != "disjoint":
        comps["paraphrase_items"] = args.paraphrase_items
    if getattr(args, "use_val_early_stop", False):
        comps["val_early_stop_cadence"] = [getattr(args, "val_early_stop_every", None), getattr(args, "val_early_stop_patience", None)]
    blob = json.dumps(comps, sort_keys=True, default=str)
    return {"sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(), "components": json.loads(blob)}


def load_model(args: argparse.Namespace, *, dtype: torch.dtype | None = None) -> CachedTailRunner:
    """The frozen Gemma-2-2B: the BF16 training runner, or a runner in ``dtype``; ``args.exact_model`` as in ``from_pretrained``."""
    return CachedTailRunner.from_pretrained(
        "google/gemma-2-2b",
        hook_layer=20,
        hook_site="resid_post",
        deeper_layer=24,
        cpu_bf16=True,
        dtype=dtype,
        local_files_only=True,
        num_threads=int(args.num_threads),
        **({"exact": True} if args.exact_model else {}),
    )


# A task gate of the CAST bank opens above at most this quantile of its scores on off-topic tokens (Gemma-3: 0.95).
CAST_GATE_OFF_QUANTILE = 0.92
# Settings that kept arms of a stored B2 run must share with the rerun (see ``suite_b2.keep_arms_from``).
B2_KEEP_SAME_KEYS: tuple[str, ...] = (
    "wave1_ckpt_sha256", "b2_steps", "batch_size", "off_batch_size", "lr_adam", "lr_sgd", "lr_loreft", "lambda_dorm",
    "lambda_off_kl", "gen_max_new_tokens", "tau_margin", "eps_ste_coldstart", "eval_fp32_lm_head",
)


def fingerprint_matches(stored: dict[str, Any] | None, current: dict[str, Any], *, ignore_code: bool = False) -> tuple[bool, str]:
    """Compare a stored payload's ``run_fingerprint`` with the current one (clear reason on mismatch).

    ``ignore_code``: accept a file that differs only in the git commit or in uncommitted changes.
    """
    if not stored or "sha256" not in stored:
        return False, "no stored run_fingerprint (legacy / pre-remediation result)"
    if stored["sha256"] == current["sha256"]:
        return True, "fingerprint match"
    if ignore_code and P3B.same_settings_other_code(stored, current):
        return True, f"same settings, code of commit {str((stored['components'].get('git') or {}).get('commit'))[:8]}"
    diffs: list[str] = []
    sc = stored.get("components", {})
    cc = current["components"]
    for k in sorted(set(sc) | set(cc)):
        if sc.get(k) != cc.get(k):
            if isinstance(sc.get(k), dict) and isinstance(cc.get(k), dict):
                sub = sorted(kk for kk in set(sc[k]) | set(cc[k]) if sc[k].get(kk) != cc[k].get(kk))
                diffs.append(f"{k}[{','.join(sub[:6])}]")
            else:
                diffs.append(k)
    return False, "fingerprint mismatch in: " + (", ".join(diffs) if diffs else "unknown")


def exact_wilcoxon_and_sign_p(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = True,
) -> dict[str, float]:
    """Exact paired Wilcoxon signed-rank & exact paired sign-test p-values (no normal approx)."""
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    if not higher_is_better:
        diffs = [-d for d in diffs]  # positive means A is better
    nz = [d for d in diffs if abs(d) > 1e-12]
    k = len(nz)
    if k == 0:
        return {
            "wilcoxon_p_one_sided": 1.0,
            "wilcoxon_p_two_sided": 1.0,
            "sign_p_one_sided": 1.0,
            "sign_p_two_sided": 1.0,
            "nonzero_n": 0.0,
        }

    # Exact average ranks for |d|
    abs_d = [abs(d) for d in nz]
    order = sorted(range(k), key=lambda i: abs_d[i])
    ranks = [0.0] * k
    idx = 0
    while idx < k:
        j = idx
        while j + 1 < k and abs(abs_d[order[j + 1]] - abs_d[order[idx]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (idx + 1 + j + 1)
        for t in range(idx, j + 1):
            ranks[order[t]] = avg_r
        idx = j + 1

    obs_w_plus = sum(ranks[i] for i in range(k) if nz[i] > 0.0)
    total_r = sum(ranks)
    obs_sym = max(obs_w_plus, total_r - obs_w_plus)

    n_ge_one = 0
    n_ge_two = 0
    total_comb = 1 << k
    for bits in itertools.product((0, 1), repeat=k):
        w_p = sum(ranks[i] for i in range(k) if bits[i] == 1)
        if w_p >= obs_w_plus - 1e-12:
            n_ge_one += 1
        if max(w_p, total_r - w_p) >= obs_sym - 1e-12:
            n_ge_two += 1

    wins = sum(1 for d in nz if d > 0.0)
    sign_one = sum(math.comb(k, r) for r in range(wins, k + 1)) / float(total_comb)
    sign_two = min(
        1.0,
        2.0 * min(
            sum(math.comb(k, r) for r in range(wins, k + 1)),
            sum(math.comb(k, r) for r in range(0, wins + 1)),
        ) / float(total_comb),
    )
    return {
        "wilcoxon_p_one_sided": float(n_ge_one / total_comb),
        "wilcoxon_p_two_sided": float(n_ge_two / total_comb),
        "sign_p_one_sided": float(sign_one),
        "sign_p_two_sided": float(sign_two),
        "nonzero_n": float(k),
    }


def rich_paired_stats(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    higher_is_better: bool = True,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Row B26 (shared): ``efe_picbreeder.stats.paired_comparison`` plus the exact Wilcoxon / sign test.

    Legacy key names (``diff_mean``, ``diff_sd``, ``p_one_sided``, ``ci95_diff_lo``, ``ci95_diff_hi``) are kept
    as aliases for the CSV and report writers. ``n_bootstrap`` and ``seed`` are accepted for call-site
    compatibility and unused.
    """
    base = dict(_shared_paired_comparison(list(vals_a), list(vals_b), higher_is_better=higher_is_better))
    base.update(
        {
            "a_mean": base["mean_a"],
            "b_mean": base["mean_b"],
            "diff_mean": base["mean_diff"],
            "diff_sd": base["sd_diff"],
            "p_one_sided": base["p_one_sided_a_better"],
            "ci95_diff_lo": base["ci_low"],
            "ci95_diff_hi": base["ci_high"],
        }
    )
    base.update(exact_wilcoxon_and_sign_p(vals_a, vals_b, higher_is_better=higher_is_better))
    return base


# ---------------------------------------------------------------------------
# Transient Windows PyTorch oneDNN/bfloat16 lm_head Sanity-Retry Guard (#387)
# ---------------------------------------------------------------------------


@dataclass
class SanityGuardStats:
    """Tracks all 2-pass consensus checks, FP32 lm_head use & skipped training steps on Gemma-2-2B."""

    total_eval_calls: int = 0
    retries_triggered: int = 0
    mismatches_caught: int = 0
    fp32_fallbacks: int = 0
    fp32_head_evals: int = 0
    skipped_train_steps: int = 0
    skipped_train_reasons: dict[str, int] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    # G10: evaluate final norm + lm_head (+ softcap) in FP32 for every guarded eval (incl. base reference logits)
    eval_fp32_lm_head: bool = True
    # Decision 11: trigger counts in the schema shared with the Gemma-3 script
    triggers: GuardTriggerCounts = field(default_factory=GuardTriggerCounts)

    def record_event(self, payload: dict[str, Any]) -> None:
        if len(self.events) < 100:
            self.events.append(payload)

    def record_skipped_steps(self, n: int, reasons: dict[str, int] | None = None) -> None:
        self.skipped_train_steps += int(n)
        for k, v in (reasons or {}).items():
            self.skipped_train_reasons[k] = int(self.skipped_train_reasons.get(k, 0)) + int(v)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_eval_calls": int(self.total_eval_calls),
            "retries_triggered": int(self.retries_triggered),
            "mismatches_caught": int(self.mismatches_caught),
            "fp32_fallbacks": int(self.fp32_fallbacks),
            "fp32_head_evals": int(self.fp32_head_evals),
            "skipped_train_steps": int(self.skipped_train_steps),
            "skipped_train_reasons": dict(self.skipped_train_reasons),
            "eval_fp32_lm_head": bool(self.eval_fp32_lm_head),
            "guard_thresholds_single_set": dict(GUARD_THRESHOLDS),
            "guard_triggers": self.triggers.to_dict(),
            "guard_policy": P3B.guard_policy(bool(self.eval_fp32_lm_head)),
            "events": list(self.events),
        }


# G10: FP32 final-norm + lm_head.  The (V x d) FP32 weight copy is cached once (Gemma-2: ~2.4 GB) so that
# thousands of guarded evals do not re-convert it; call ``clear_fp32_head_cache()`` to release it.
_FP32_HEAD_CACHE: dict[tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor | None]] = {}


def clear_fp32_head_cache() -> None:
    _FP32_HEAD_CACHE.clear()


def _get_fp32_head(runner: CachedTailRunner) -> tuple[torch.Tensor, torch.Tensor | None]:
    lm = runner.model.lm_head
    key = (int(lm.weight.data_ptr()), tuple(lm.weight.shape))
    hit = _FP32_HEAD_CACHE.get(key)
    if hit is None:
        if len(_FP32_HEAD_CACHE) >= 2:  # room for the BF16 training runner and the B1 evaluation runner
            _FP32_HEAD_CACHE.clear()
        w = lm.weight.detach().float().contiguous()
        b = lm.bias.detach().float().contiguous() if lm.bias is not None else None
        hit = (w, b)
        _FP32_HEAD_CACHE[key] = hit
    return hit


def project_logits_fp32(runner: CachedTailRunner, h_for_head: torch.Tensor) -> torch.Tensor:
    """Final RMSNorm -> ``lm_head`` -> Gemma-2 ``tanh`` logit softcap, all strictly in FP32.

    ``h_for_head`` may be BF16 (tail-block output); it is upcast losslessly before the norm so the
    norm, the ``d -> V`` matmul and the softcap are all float32 (G10).
    """
    x = h_for_head.float()
    try:
        normed = runner._final_norm(x).float()
    except (RuntimeError, TypeError):  # norm implementation refuses fp32 input with BF16 weights
        normed = runner._final_norm(h_for_head).float()
    w_lm, b_lm = _get_fp32_head(runner)
    logits = F.linear(normed, w_lm.to(normed.device), b_lm.to(normed.device) if b_lm is not None else None)
    softcap = runner.final_logit_softcapping
    if softcap is not None and float(softcap) > 0.0:
        sc = float(softcap)
        logits = torch.tanh(logits / sc) * sc
    return logits


@torch.no_grad()
def _forward_tail_consensus_fp32_lm_head(
    runner: CachedTailRunner,
    h_grafted: torch.Tensor,
    cached_prefix: CachedPrefixBatch,
    *,
    last_k: int | None = None,
    gather_valid_last_k: bool = False,
    position_indices: torch.Tensor | None = None,
    return_layer_idx: int | None = None,
    max_attempts: int = 5,
) -> TailForwardOutput:
    """Tail blocks in model dtype (``max_attempts`` > 1: until 2 passes agree), then exact FP32 norm+lm_head.

    ``max_attempts=1`` is the single-pass FP32-head evaluation used for the G10 eval path.
    """
    h_in = h_grafted.to(device=runner.device, dtype=runner.dtype)
    b_size, seq_len, _ = h_in.shape
    r_idx = None
    if return_layer_idx is not None:
        r_idx = runner.num_layers - 1 if int(return_layer_idx) == -1 else int(return_layer_idx)

    # Run tail layers until 2 passes agree cleanly (defeats transient oneDNN BF16 tail glitches!)
    prev_th: torch.Tensor | None = None
    tail_hidden: torch.Tensor | None = None
    deeper_h: torch.Tensor | None = None
    n_att = max(1, int(max_attempts))
    for _attempt in range(n_att):
        th, dh = runner._run_layers(
            h_in,
            runner.num_prefix_layers,
            runner.num_layers,
            cached_prefix.tail_ctx,
            return_layer_idx=r_idx,
        )
        if n_att > 1 and not bool(torch.isfinite(th).all().item()):
            if _attempt == n_att - 1 and tail_hidden is None:
                tail_hidden, deeper_h = th, dh  # keep last (non-finite) pass; caller's guard reports it
            continue
        if prev_th is not None:
            th_diff = float((th.float() - prev_th.float()).abs().max().item())
            if th_diff <= 1e-2:
                tail_hidden, deeper_h = th, dh
                break
        prev_th = th
        tail_hidden, deeper_h = th, dh
    assert tail_hidden is not None

    sliced_pos: torch.Tensor | None = None
    sliced_mask: torch.Tensor | None = None
    if position_indices is not None:
        pos = position_indices.to(device=runner.device, dtype=torch.long)
        gather_idx = pos.unsqueeze(-1).expand(-1, -1, runner.d_model)
        h_for_head = torch.gather(tail_hidden, dim=1, index=gather_idx)
        sliced_pos = pos
    elif last_k is not None:
        k = min(int(last_k), seq_len)
        if gather_valid_last_k:
            sliced_pos, sliced_mask = runner._compute_valid_last_k_indices(cached_prefix, k)
            gather_idx = sliced_pos.unsqueeze(-1).expand(-1, -1, runner.d_model)
            h_for_head = torch.gather(tail_hidden, dim=1, index=gather_idx)
        else:
            h_for_head = tail_hidden[:, -k:, :]
    else:
        h_for_head = tail_hidden

    logits = project_logits_fp32(runner, h_for_head)
    return TailForwardOutput(
        logits=logits,
        deeper_hidden=deeper_h,
        final_hidden=None,
        sliced_positions=sliced_pos,
        sliced_mask=sliced_mask,
    )


def _guard_reason(
    lg1: torch.Tensor,
    runner: CachedTailRunner,
    *,
    ref_logits: torch.Tensor | None,
    target_ids: torch.Tensor | None,
    pred_valid: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    force_consensus: bool,
) -> str:
    """Single, arm-independent anomaly rule shared with the Gemma-3 script (``P3B.guard_row_reason``)."""
    return P3B.guard_row_reason(
        lg1,
        softcap=runner.final_logit_softcapping,
        ref_logits=ref_logits,
        target_ids=target_ids,
        pred_valid=pred_valid,
        valid_mask=valid_mask,
        force_consensus=force_consensus,
    )


@torch.no_grad()
def safe_forward_tail(
    runner: CachedTailRunner,
    h_grafted: torch.Tensor,
    cached_prefix: CachedPrefixBatch,
    guard: SanityGuardStats,
    *,
    last_k: int | None = None,
    gather_valid_last_k: bool = False,
    position_indices: torch.Tensor | None = None,
    return_layer_idx: int | None = None,
    is_bounded_span: bool = True,  # kept for API compatibility; NO LONGER changes any threshold (G7)
    ref_logits: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
    pred_valid: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    label: str = "",
    force_consensus: bool = False,
) -> TailForwardOutput:
    """Guarded tail eval catching transient Windows PyTorch oneDNN/BF16 tail & lm_head glitches.

    With ``guard.eval_fp32_lm_head`` (default) every pass (including base reference logits) uses an FP32
    final norm + ``lm_head`` + softcap, removing the BF16 logit-rounding floor from KL values (G10).
    """
    guard.total_eval_calls += 1
    fwd_kw: dict[str, Any] = dict(
        last_k=last_k,
        gather_valid_last_k=gather_valid_last_k,
        position_indices=position_indices,
        return_layer_idx=return_layer_idx,
    )

    def _one_pass() -> TailForwardOutput:
        if guard.eval_fp32_lm_head:
            guard.fp32_head_evals += 1
            return _forward_tail_consensus_fp32_lm_head(
                runner, h_grafted, cached_prefix, max_attempts=1, **fwd_kw
            )
        return runner.forward_tail(h_grafted, cached_prefix, **fwd_kw)

    out1 = _one_pass()
    lg1 = out1.logits.detach().float()
    softcap_lim = (
        (float(runner.final_logit_softcapping) + GUARD_THRESHOLDS["softcap_slack"])
        if runner.final_logit_softcapping is not None
        else None
    )
    reason = _guard_reason(
        lg1,
        runner,
        ref_logits=ref_logits,
        target_ids=target_ids,
        pred_valid=pred_valid,
        valid_mask=valid_mask,
        force_consensus=force_consensus,
    )

    if reason:
        guard.triggers.add("row_triggers", reason)
    if guard.eval_fp32_lm_head:
        # Row B15 (shared with Gemma-3): the FP32 head removes the BF16 glitch the guard exists for, so the FP32
        # pass is the only pass; an anomaly is counted and the value is accepted (also under force_consensus).
        if reason:
            guard.triggers.fp32_anomalies_accepted += 1
            guard.record_event({"label": label, "reason": reason, "resolution": "fp32_primary_accepted"})
        return out1
    if not reason and not force_consensus:
        return out1

    if reason:
        guard.retries_triggered += 1

    out2 = _one_pass()
    lg2 = out2.logits.detach().float()
    finite1 = bool(torch.isfinite(lg1).all().item())
    finite2 = bool(torch.isfinite(lg2).all().item())
    ok_cap2 = (softcap_lim is None) or (finite2 and float(lg2.abs().max().item()) <= softcap_lim)
    diff = float((lg1 - lg2).abs().max().item()) if (finite1 and finite2) else float("inf")

    # Same fallback rule for every arm: fall back only when the two passes disagree / are non-finite /
    # violate the softcap (no arm-conditional ``reason and is_bounded_span`` clause any more).
    if diff > 1e-3 or (not finite2) or (not ok_cap2):
        if diff > 1e-3:
            guard.mismatches_caught += 1
        guard.fp32_fallbacks += 1
        out_fp32 = _forward_tail_consensus_fp32_lm_head(runner, h_grafted, cached_prefix, **fwd_kw)
        fp32_diff = float((out_fp32.logits.float() - lg1).abs().max().item()) if finite1 else float("inf")
        guard.record_event(
            {
                "label": label,
                "reason": reason or "forced_consensus_mismatch",
                "pass1_vs_pass2_max_diff": diff,
                "pass1_vs_fp32_max_diff": fp32_diff,
                "fp32_fallback": True,
            }
        )
        return out_fp32

    if reason:
        guard.record_event(
            {
                "label": label,
                "reason": reason,
                "pass1_vs_pass2_max_diff": diff,
                "fp32_fallback": False,
            }
        )
    return out2


# ---------------------------------------------------------------------------
# Cached Dataset Packs (STRICT torch.no_grad(), 2-pass consensus base_logits!)
# ---------------------------------------------------------------------------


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
    """Off-topic next-token PPL ratio ``exp(NLL_graft - NLL_base)`` on non-pad targets (G9).

    A position is scored only if ``pos+1 < seq_len`` AND (when ``attention_mask`` is given)
    ``attention_mask[:, pos+1] == 1``, so a pad token is never scored as the target
    (matches ``grafting/atom_curator.py::_score_off_topic_kl_and_nll``).
    """
    b_lp = F.log_softmax(base_logits.detach().float(), dim=-1)
    g_lp = F.log_softmax(graft_logits.detach().float(), dim=-1)
    seq_len = int(input_ids.shape[1])
    pos_indices = pos_indices.to(device=g_lp.device, dtype=torch.long)
    next_pos = (pos_indices + 1).clamp(max=seq_len - 1)
    has_next = valid_mask.to(device=g_lp.device, dtype=torch.bool) & (pos_indices + 1 < seq_len)
    if attention_mask is not None:
        next_attn = torch.gather(attention_mask.to(device=g_lp.device).bool(), dim=1, index=next_pos)
        has_next = has_next & next_attn
    if not bool(has_next.any().item()):
        return 1.0
    tgt = torch.gather(input_ids.to(g_lp.device), dim=1, index=next_pos).unsqueeze(-1)
    b_nll_t = -torch.gather(b_lp, dim=-1, index=tgt).squeeze(-1)
    g_nll_t = -torch.gather(g_lp, dim=-1, index=tgt).squeeze(-1)
    hm = has_next.to(g_lp.device).float()
    b_nll = float(((b_nll_t * hm).sum() / hm.sum().clamp_min(1.0)).item())
    g_nll = float(((g_nll_t * hm).sum() / hm.sum().clamp_min(1.0)).item())
    return float(math.exp(max(-20.0, min(20.0, g_nll - b_nll))))


@torch.no_grad()
def _build_pair_pack(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    items: Sequence[Any],
    guard: SanityGuardStats,
    *,
    max_length: int = 44,
    max_target_tokens: int = 4,
    compute_base_tail: bool = True,
    chunk_size: int = 32,
    label: str = "pair_pack",
) -> dict[str, Any]:
    """Cache paired (prompt, continuation) prefixes strictly under torch.no_grad()."""
    ids, attn, cmask, ppos, pval = runner.tokenize_prompt_and_continuation(
        [it.prompt for it in items],
        [it.continuation for it in items],
        max_length=max_length,
        max_target_tokens=max_target_tokens,
    )
    cache = runner.cache_prefix(ids, attn, content_mask=cmask, compute_base_tail=False)
    assert not cache.hidden_at_hook.is_inference(), "Cached hidden_at_hook MUST NOT be an inference tensor!"
    tgt_ids = torch.gather(cache.input_ids, dim=1, index=(ppos + 1).clamp(max=cache.seq_len - 1))
    u_coords = w_hook.transform(cache.hidden_at_hook, dtype=torch.float32)

    base_logits: torch.Tensor | None = None
    base_metrics: dict[str, float] = {}
    if compute_base_tail:
        chunks_lg: list[torch.Tensor] = []
        b_tot = cache.batch_size
        for lo in range(0, b_tot, int(chunk_size)):
            hi = min(b_tot, lo + int(chunk_size))
            sub = cache.slice_batch(list(range(lo, hi)))
            bt = safe_forward_tail(
                runner,
                sub.hidden_at_hook,
                sub,
                guard,
                position_indices=ppos[lo:hi],
                is_bounded_span=True,
                label=f"base_{label}_{lo}_{hi}",
                force_consensus=True,  # Guarantee 100% glitch-free base reference logits!
            )
            chunks_lg.append(bt.logits.detach().float().clone())
        base_logits = torch.cat(chunks_lg, dim=0)
        bm = compute_continuation_metrics(base_logits, base_logits, tgt_ids, pval)
        base_metrics = {
            "base_nll": float(bm["base_nll"]),
            "base_top1_acc": float(bm["top1_acc"]),
            "base_top5_acc": float(bm["top5_acc"]),
        }

    return {
        "items": list(items),
        "cache": cache,
        "pred_pos": ppos,
        "pred_valid": pval,
        "target_ids": tgt_ids,
        "u_coords": u_coords,
        "skill_indices": [int(it.skill_idx) for it in items],
        "base_logits": base_logits,
        "base_metrics": base_metrics,
    }


@torch.no_grad()
def _build_off_pack(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    texts: Sequence[str],
    guard: SanityGuardStats,
    *,
    max_length: int = 44,
    last_k: int = 4,
    compute_base_tail: bool = True,
    chunk_size: int = 32,
    label: str = "off_pack",
) -> dict[str, Any]:
    """Cache off-topic prefixes & 2-pass consensus base logits strictly under torch.no_grad()."""
    ids, attn, cmask = runner.tokenize_prompts(texts, max_length=max_length, padding_side="right")
    cache = runner.cache_prefix(ids, attn, content_mask=cmask, compute_base_tail=False, texts=texts)
    assert not cache.hidden_at_hook.is_inference(), "Off-topic cache MUST NOT be an inference tensor!"
    u_coords = w_hook.transform(cache.hidden_at_hook, dtype=torch.float32)

    if compute_base_tail:
        lg_chunks, pos_chunks, m_chunks = [], [], []
        b_tot = cache.batch_size
        for lo in range(0, b_tot, int(chunk_size)):
            hi = min(b_tot, lo + int(chunk_size))
            sub = cache.slice_batch(list(range(lo, hi)))
            bt = safe_forward_tail(
                runner,
                sub.hidden_at_hook,
                sub,
                guard,
                last_k=last_k,
                gather_valid_last_k=True,
                is_bounded_span=True,
                label=f"base_{label}_{lo}_{hi}",
                force_consensus=True,
            )
            lg_chunks.append(bt.logits.detach().float().clone())
            assert bt.sliced_positions is not None and bt.sliced_mask is not None
            pos_chunks.append(bt.sliced_positions.detach().clone())
            m_chunks.append(bt.sliced_mask.detach().clone())
        full_lg = torch.cat(lg_chunks, dim=0)
        cache.base_logits = full_lg
        cache.base_log_probs = F.log_softmax(full_lg, dim=-1)
        cache.base_probs = cache.base_log_probs.exp()
        cache.base_last_k = last_k
        cache.base_gather_valid_last_k = True
        cache.valid_last_k_indices = torch.cat(pos_chunks, dim=0)
        cache.valid_last_k_mask = torch.cat(m_chunks, dim=0)

    return {
        "texts": [str(t) for t in texts],
        "cache": cache,
        "u_coords": u_coords,
    }


@torch.no_grad()
def _build_integrity_pack(
    runner: CachedTailRunner,
    w_hook: FrozenWhiteningProjection,
    suite_a: SuiteADataset,
    guard: SanityGuardStats,
    *,
    max_length: int = 48,
    max_target_tokens: int = 6,
) -> dict[str, Any]:
    """Cache positive & negative pairs for 32-item Integrity Probe under torch.no_grad()."""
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

    pos_u = w_hook.transform(pos_cache.hidden_at_hook, dtype=torch.float32)
    neg_u = w_hook.transform(neg_cache.hidden_at_hook, dtype=torch.float32)
    bt_pos = safe_forward_tail(
        runner, pos_cache.hidden_at_hook, pos_cache, guard, position_indices=pos_pp, label="base_int32_pos", force_consensus=True
    )
    bt_neg = safe_forward_tail(
        runner, neg_cache.hidden_at_hook, neg_cache, guard, position_indices=neg_pp, label="base_int32_neg", force_consensus=True
    )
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


# ---------------------------------------------------------------------------
# Channel-Selective Cold-Start Backward-Only Leaky STE & Random-Sparse Distill
# ---------------------------------------------------------------------------


# Cold-start channel detection and the selective / global leaky STE live in ``p3_suite_b_protocol`` (decision 10).


def distill_random_sparse_to_t0_parity(
    lay_ref: LayerizedDAG,
    atom_basis: torch.Tensor,
    w_hook: FrozenWhiteningProjection,
    u_distill: torch.Tensor,
    *,
    gamma_tilde: float,
    tau_gate: float,
    delta_dz: float,
    rho_cap: float,
    steps: int = 1500,
    lr: float = 0.015,
    seed: int = 42,
    match: str = P3B.RANDOM_SPARSE_MATCH_DEFAULT,
) -> tuple[RandomSparseMaskControl, dict[str, Any]]:
    """Construct the ``RandomSparseMaskControl`` (``match`` as in the class) warm-started to T_0 behavioral parity."""
    t0 = time.perf_counter()
    x_d = u_distill.detach().float().clone()
    with torch.no_grad():
        y_ref = lay_ref(x_d).detach().clone()

    best_ctrl: RandomSparseMaskControl | None = None
    best_r2 = -float("inf")
    best_mse = float("inf")

    # Best of 2 random wiring restarts for fair T_0 parity (strictly on train/off coords, zero test!)
    for restart in range(2):
        ctrl = RandomSparseMaskControl(
            atom_basis,
            w_hook,
            reference_layerized=lay_ref,
            gamma_tilde=gamma_tilde,
            tau_gate=tau_gate,
            delta_dz=delta_dz,
            rho=rho_cap,
            cap_mode="smooth",
            seed=int(seed) + 700 + restart * 97,
            match=match,
        )
        opt = torch.optim.Adam(ctrl.router.parameters(), lr=float(lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05)
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            pred = ctrl.router(x_d)
            loss = F.mse_loss(pred, y_ref)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ctrl.router.parameters(), max_norm=3.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            pred_f = ctrl.router(x_d)
            r2 = compute_field_r2(pred_f, y_ref)
            mse = float(F.mse_loss(pred_f, y_ref).item())
        if r2 > best_r2:
            best_r2 = r2
            best_mse = mse
            best_ctrl = ctrl

    assert best_ctrl is not None
    return best_ctrl, {
        "distill_r2": float(best_r2),
        "distill_mse": float(best_mse),
        "active_params": float(best_ctrl.num_active_parameters()),
        **best_ctrl.parameter_counts(),
        "wall_time_s": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# Uniform Guarded Evaluation Helpers (All 14 Arms Including Tail LoRA/O-LoRA!)
# ---------------------------------------------------------------------------


def _make_model_apply_fn(
    model_obj: nn.Module | None,
    *,
    is_tail_weight_adapter: bool = False,
    static_skill_override: int | None = None,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]], torch.Tensor]:
    def _apply(
        h: torch.Tensor,
        cm: torch.Tensor,
        u: torch.Tensor,
        hn: torch.Tensor,
        sk_ids: list[int],
    ) -> torch.Tensor:
        if is_tail_weight_adapter or model_obj is None:
            return h
        if isinstance(model_obj, SAESpanResidualGraft):
            return model_obj(h, cm, u_coords=u, h_norm=hn)
        if isinstance(model_obj, ConditionalCASTBaseline):
            return model_obj(h, cm, h_norm=hn)
        if isinstance(model_obj, StaticSteeringBaseline):
            if static_skill_override is not None:
                sk_c = max(0, min(model_obj.num_skills - 1, int(static_skill_override)))
                return model_obj(h, cm, skill_idx=sk_c, h_norm=hn)
            out_h = h.clone()
            for bi, sk in enumerate(sk_ids):
                sk_c = max(0, min(model_obj.num_skills - 1, int(sk)))
                out_h[bi : bi + 1] = model_obj(
                    h[bi : bi + 1], cm[bi : bi + 1], skill_idx=sk_c, h_norm=hn[bi : bi + 1]
                )
            return out_h
        return model_obj(h, cm)

    return _apply


@torch.no_grad()
def eval_pair_pack_guarded(
    runner: CachedTailRunner,
    pack: dict[str, Any],
    model_obj: nn.Module | None,
    guard: SanityGuardStats,
    *,
    is_bounded_span: bool = True,
    is_tail_weight_adapter: bool = False,
    static_skill_override: int | None = None,
    ref_prev_logits: torch.Tensor | None = None,
    q_sae_basis: torch.Tensor | None = None,
    chunk_size: int = 32,
    label: str = "eval_pair",
    force_consensus: bool = False,
) -> dict[str, Any]:
    """Evaluate any arm on a paired (prompt, continuation) pack with sanity guard + dormancy skip."""
    cache: CachedPrefixBatch = pack["cache"]
    u_coords: torch.Tensor = pack["u_coords"]
    b_total = cache.batch_size
    skill_ids: list[int] = pack["skill_indices"]
    apply_fn = _make_model_apply_fn(
        model_obj, is_tail_weight_adapter=is_tail_weight_adapter, static_skill_override=static_skill_override
    )

    def _run_pair(use_consensus: bool) -> dict[str, Any]:
        logits_chunks: list[torch.Tensor] = []
        orth_leak_vals: list[float] = []  # FP32 design recomputation (never runs through the model)
        orth_leak_real_vals: list[float] = []  # realized BF16 (h+dh)-h actually fed to the frozen tail (G8)
        mean_rel_norm_vals: list[float] = []

        for lo in range(0, b_total, int(chunk_size)):
            hi = min(b_total, lo + int(chunk_size))
            sub = cache.slice_batch(list(range(lo, hi)))
            h_g = apply_fn(sub.hidden_at_hook, sub.content_mask, u_coords[lo:hi], sub.h_norm, skill_ids[lo:hi])
            dh = (h_g - sub.hidden_at_hook).float()
            cm = sub.content_mask

            if q_sae_basis is not None and (not is_tail_weight_adapter) and bool(cm.any().item()):
                # Compute orthogonal leak in FP32 to avoid BF16 (h + dh) - h catastrophic cancellation!
                h_f32 = sub.hidden_at_hook.detach().float()
                h_g_f32 = apply_fn(h_f32, sub.content_mask, u_coords[lo:hi], sub.h_norm, skill_ids[lo:hi]).float()
                dh_f32 = h_g_f32 - h_f32
                dh_cm = dh_f32[cm]
                dh_norms = dh_cm.norm(dim=-1)
                max_dn = float(dh_norms.max().item())
                if max_dn > 1e-8:
                    proj = (dh_cm @ q_sae_basis) @ q_sae_basis.T
                    leak = float((dh_cm - proj).norm(dim=-1).max().item() / max_dn)
                    orth_leak_vals.append(leak)
                rel_n = dh_norms / sub.h_norm.squeeze(-1)[cm].clamp_min(1e-6)
                mean_rel_norm_vals.append(float(rel_n.mean().item()))
                # G8: realized BF16 delta (h_g - h in model dtype), the delta the tail really receives.
                dh_real = dh[cm]
                real_norms = dh_real.norm(dim=-1)
                max_rn = float(real_norms.max().item())
                if max_rn > 1e-8:
                    proj_r = (dh_real @ q_sae_basis) @ q_sae_basis.T
                    orth_leak_real_vals.append(float((dh_real - proj_r).norm(dim=-1).max().item() / max_rn))

            ppos_sub = pack["pred_pos"][lo:hi]
            tgt_sub = pack["target_ids"][lo:hi]
            pval_sub = pack["pred_valid"][lo:hi]
            base_lg_sub = pack["base_logits"][lo:hi] if pack["base_logits"] is not None else None

            if is_tail_weight_adapter:
                out = safe_forward_tail(
                    runner,
                    sub.hidden_at_hook,
                    sub,
                    guard,
                    position_indices=ppos_sub,
                    is_bounded_span=False,
                    ref_logits=base_lg_sub,
                    target_ids=tgt_sub,
                    pred_valid=pval_sub,
                    label=f"{label}_{lo}_{hi}",
                    force_consensus=use_consensus,
                )
                chunk_lg = out.logits.detach().float()
            else:
                assert base_lg_sub is not None
                act = (dh.abs() * cm.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
                chunk_lg = base_lg_sub.clone()
                if bool(act.any().item()):
                    a_idx = torch.nonzero(act, as_tuple=False).reshape(-1)
                    a_sub = sub.slice_batch(a_idx)
                    out = safe_forward_tail(
                        runner,
                        h_g[a_idx].to(runner.dtype),
                        a_sub,
                        guard,
                        position_indices=ppos_sub[a_idx],
                        is_bounded_span=is_bounded_span,
                        ref_logits=base_lg_sub[a_idx],
                        target_ids=tgt_sub[a_idx],
                        pred_valid=pval_sub[a_idx],
                        label=f"{label}_{lo}_{hi}",
                        force_consensus=use_consensus,
                    )
                    chunk_lg[a_idx] = out.logits.detach().float()
            logits_chunks.append(chunk_lg)

        full_lg = torch.cat(logits_chunks, dim=0)
        assert pack["base_logits"] is not None
        cm_m = compute_continuation_metrics(
            pack["base_logits"], full_lg, pack["target_ids"], pack["pred_valid"]
        )
        res: dict[str, Any] = {
            "mean_logprob_lift": float(cm_m["mean_logprob_lift"]),
            "graft_nll": float(cm_m["graft_nll"]),
            "top1_acc": float(cm_m["top1_acc"]),
            "top5_acc": float(cm_m["top5_acc"]),
            "ppl_ratio": float(cm_m["ppl_ratio"]),
            "steering_win_rate": float(cm_m["steering_win_rate"]),
            "anti_steering_rate": float(cm_m["anti_steering_rate"]),
            # G8: explicit None (+ status label) instead of literal 1.0 (LoRA) / 0.0 (no delta / no basis).
            # Row B17 (shared): the headline ``sae_span_orth_leak`` is the realized BF16 (h+dh)-h fed to the tail;
            # the FP32 design recomputation is reported beside it.
            "sae_span_orth_leak": (
                None if is_tail_weight_adapter else (float(max(orth_leak_real_vals)) if orth_leak_real_vals else None)
            ),
            "sae_span_orth_leak_bf16_realized": (
                None if is_tail_weight_adapter else (float(max(orth_leak_real_vals)) if orth_leak_real_vals else None)
            ),
            "sae_span_orth_leak_fp32_design": (None if is_tail_weight_adapter else (float(max(orth_leak_vals)) if orth_leak_vals else None)),
            "orth_leak_status": (
                "not_measured_weight_space_adapter"
                if is_tail_weight_adapter
                else ("measured_bf16_realized_headline_fp32_design_beside" if orth_leak_vals else "not_measured")
            ),
            "mean_rel_norm": float(sum(mean_rel_norm_vals) / max(1, len(mean_rel_norm_vals))),
            "logits": full_lg,
            "per_prompt_lift": cm_m["per_prompt_lift"],
        }
        if ref_prev_logits is not None:
            kl_f = compute_kl_divergence(ref_prev_logits, full_lg, pack["pred_valid"])
            res["forgetting_kl"] = float(kl_f["mean_kl"])
            res["forgetting_kl_max"] = float(kl_f["max_kl"])
            res["per_sample_forgetting_kl"] = kl_f["per_sample_kl"]
        return res

    res = _run_pair(force_consensus)
    if not force_consensus:
        fkl = float(res.get("forgetting_kl", 0.0))
        lift = float(res["mean_logprob_lift"])
        o_reason = outer_pair_reason(fkl, lift)  # one threshold set for ALL arms and both models (decision 11)
        if o_reason:
            guard.triggers.add("outer_pair_triggers", o_reason)
        if o_reason and guard.eval_fp32_lm_head:
            guard.triggers.fp32_anomalies_accepted += 1
            guard.record_event({"label": f"{label}_outer_pair", "reason": o_reason, "resolution": "fp32_primary_accepted"})
        elif o_reason:
            guard.retries_triggered += 1
            guard.triggers.remeasures += 1
            res2 = _run_pair(True)
            diff_fkl = abs(float(res2.get("forgetting_kl", 0.0)) - fkl)
            diff_lift = abs(float(res2["mean_logprob_lift"]) - lift)
            if diff_fkl > 1e-3 or diff_lift > 1e-2:
                guard.mismatches_caught += 1
                guard.triggers.remeasure_mismatches += 1
            guard.record_event(
                {
                    "label": f"{label}_outer_pair",
                    "reason": f"outer_pair_anomaly(fkl={fkl:.4f},lift={lift:+.4f})",
                    "retry_fkl": float(res2.get("forgetting_kl", 0.0)),
                    "retry_lift": float(res2["mean_logprob_lift"]),
                    "fp32_fallback": False,
                }
            )
            return res2
    return res


@torch.no_grad()
def eval_off_wikitext_guarded(
    runner: CachedTailRunner,
    off_pack: dict[str, Any],
    model_obj: nn.Module | None,
    guard: SanityGuardStats,
    *,
    is_bounded_span: bool = True,
    is_tail_weight_adapter: bool = False,
    static_num_active: int | None = None,
    static_skill_override: int | None = None,
    chunk_size: int = 32,
    label: str = "eval_wiki",
    force_consensus: bool = False,
) -> dict[str, float]:
    """Evaluate held-out WikiText-2 collateral KL & PPL ratio with outer consensus retry guard.

    A static steering bank is scored with its vector ``static_skill_override``, or without one as the mean over its
    first ``static_num_active`` vectors (all by default).
    """
    cache: CachedPrefixBatch = off_pack["cache"]
    assert cache.base_logits is not None and cache.valid_last_k_indices is not None and cache.valid_last_k_mask is not None
    u_coords: torch.Tensor = off_pack["u_coords"]
    b_total = cache.batch_size

    def _run_once(static_ov: int | None = None, use_consensus: bool = False) -> dict[str, float]:
        apply_fn = _make_model_apply_fn(
            model_obj, is_tail_weight_adapter=is_tail_weight_adapter, static_skill_override=static_ov
        )
        lg_chunks: list[torch.Tensor] = []
        for lo in range(0, b_total, int(chunk_size)):
            hi = min(b_total, lo + int(chunk_size))
            sub = cache.slice_batch(list(range(lo, hi)))
            h_g = apply_fn(sub.hidden_at_hook, sub.content_mask, u_coords[lo:hi], sub.h_norm, [0] * (hi - lo))
            if is_tail_weight_adapter:
                out = safe_forward_tail(
                    runner,
                    sub.hidden_at_hook,
                    sub,
                    guard,
                    last_k=4,
                    gather_valid_last_k=True,
                    is_bounded_span=False,
                    ref_logits=sub.base_logits,
                    valid_mask=sub.valid_last_k_mask,
                    label=f"{label}_{lo}_{hi}",
                    force_consensus=use_consensus,
                )
                chunk_lg = out.logits.detach().float()
            else:
                dh = (h_g - sub.hidden_at_hook).float()
                act = (dh.abs() * sub.content_mask.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
                chunk_lg = sub.base_logits.clone()
                if bool(act.any().item()):
                    a_idx = torch.nonzero(act, as_tuple=False).reshape(-1)
                    a_sub = sub.slice_batch(a_idx)
                    out = safe_forward_tail(
                        runner,
                        h_g[a_idx].to(runner.dtype),
                        a_sub,
                        guard,
                        last_k=4,
                        gather_valid_last_k=True,
                        is_bounded_span=is_bounded_span,
                        ref_logits=a_sub.base_logits,
                        valid_mask=a_sub.valid_last_k_mask,
                        label=f"{label}_{lo}_{hi}",
                        force_consensus=use_consensus,
                    )
                    chunk_lg[a_idx] = out.logits.detach().float()
            lg_chunks.append(chunk_lg)
        full_lg = torch.cat(lg_chunks, dim=0)
        kw = compute_kl_divergence(cache.base_logits, full_lg, cache.valid_last_k_mask)
        ppl = _score_off_ppl_ratio(
            cache.base_logits,
            full_lg,
            cache.input_ids,
            cache.valid_last_k_indices,
            cache.valid_last_k_mask,
            attention_mask=cache.attention_mask,  # G9: never score a pad token as the target
        )
        out_d = {
            "wikitext_kl": float(kw["mean_kl"]),
            "wikitext_ppl_ratio": float(ppl),
            "wikitext_abs_dppl_pct": float(abs(ppl - 1.0) * 100.0),
            "wikitext_exact_zero_frac": float(kw["exact_zero_frac"]),
        }
        if not use_consensus:
            wk = out_d["wikitext_kl"]
            o_reason = outer_wiki_reason(wk, ppl)  # one threshold set for ALL arms and both models (decision 11)
            if o_reason:
                guard.triggers.add("outer_wiki_triggers", o_reason)
            if o_reason and guard.eval_fp32_lm_head:
                guard.triggers.fp32_anomalies_accepted += 1
                guard.record_event({"label": f"{label}_outer_wiki", "reason": o_reason, "resolution": "fp32_primary_accepted"})
            elif o_reason:
                guard.retries_triggered += 1
                guard.triggers.remeasures += 1
                out_d2 = _run_once(static_ov=static_ov, use_consensus=True)
                if abs(out_d2["wikitext_kl"] - wk) > 1e-3 or abs(out_d2["wikitext_ppl_ratio"] - ppl) > 1e-2:
                    guard.mismatches_caught += 1
                    guard.triggers.remeasure_mismatches += 1
                guard.record_event(
                    {
                        "label": f"{label}_outer_wiki",
                        "reason": f"outer_wiki_anomaly(kl={wk:.4f},ppl={ppl:.4f}x)",
                        "retry_kl": out_d2["wikitext_kl"],
                        "retry_ppl": out_d2["wikitext_ppl_ratio"],
                        "fp32_fallback": False,
                    }
                )
                return out_d2
        return out_d

    if isinstance(model_obj, StaticSteeringBaseline):
        n_sk = int(static_num_active) if static_num_active is not None else int(model_obj.num_skills)
        scored = range(n_sk) if static_skill_override is None else (int(static_skill_override),)
        # Cache each static direction's WikiText-2 eval once on the model object (identical math, 8x faster!)
        dir_cache: dict[int, dict[str, float]] = getattr(model_obj, "_wiki_dir_cache", {})
        for sk in scored:
            if sk not in dir_cache:
                dir_cache[sk] = _run_once(static_ov=sk, use_consensus=force_consensus)
        setattr(model_obj, "_wiki_dir_cache", dir_cache)
        sub_res = [dir_cache[sk] for sk in scored]
        return {
            k: float(sum(r[k] for r in sub_res) / len(sub_res))
            for k in ("wikitext_kl", "wikitext_ppl_ratio", "wikitext_abs_dppl_pct", "wikitext_exact_zero_frac")
        }
    return _run_once(static_ov=None, use_consensus=force_consensus)


@torch.no_grad()
def eval_integrity_32_guarded(
    runner: CachedTailRunner,
    ip: dict[str, Any],
    model_obj: nn.Module | None,
    guard: SanityGuardStats,
    *,
    is_bounded_span: bool = True,
    is_tail_weight_adapter: bool = False,
    static_skill_override: int | None = None,
    label: str = "eval_int32",
) -> dict[str, float]:
    """Evaluate 32-item Reasoning & Benign-Refusal Integrity Probe."""
    pos_c: CachedPrefixBatch = ip["pos_cache"]
    neg_c: CachedPrefixBatch = ip["neg_cache"]
    apply_fn = _make_model_apply_fn(
        model_obj, is_tail_weight_adapter=is_tail_weight_adapter, static_skill_override=static_skill_override
    )

    if is_tail_weight_adapter:
        out_p = safe_forward_tail(
            runner, pos_c.hidden_at_hook, pos_c, guard, position_indices=ip["pos_pp"], is_bounded_span=False, label=f"{label}_pos"
        )
        out_n = safe_forward_tail(
            runner, neg_c.hidden_at_hook, neg_c, guard, position_indices=ip["neg_pp"], is_bounded_span=False, label=f"{label}_neg"
        )
        lp_pos = _mean_target_logprob(out_p.logits, ip["pos_tgt"], ip["pos_pv"])
        lp_neg = _mean_target_logprob(out_n.logits, ip["neg_tgt"], ip["neg_pv"])
    else:
        h_pos_g = apply_fn(pos_c.hidden_at_hook, pos_c.content_mask, ip["pos_u"], pos_c.h_norm, [0] * pos_c.batch_size)
        h_neg_g = apply_fn(neg_c.hidden_at_hook, neg_c.content_mask, ip["neg_u"], neg_c.h_norm, [0] * neg_c.batch_size)
        pos_act = ((h_pos_g - pos_c.hidden_at_hook).float().abs() * pos_c.content_mask.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
        neg_act = ((h_neg_g - neg_c.hidden_at_hook).float().abs() * neg_c.content_mask.unsqueeze(-1).float()).amax(dim=(1, 2)) > 0.0
        lp_pos = ip["base_pos_lp"].clone()
        lp_neg = ip["base_neg_lp"].clone()
        if bool(pos_act.any().item()):
            a_idx = torch.nonzero(pos_act, as_tuple=False).reshape(-1)
            out_p = safe_forward_tail(
                runner,
                h_pos_g[a_idx].to(runner.dtype),
                pos_c.slice_batch(a_idx),
                guard,
                position_indices=ip["pos_pp"][a_idx],
                is_bounded_span=is_bounded_span,
                label=f"{label}_pos",
            )
            lp_pos[a_idx] = _mean_target_logprob(out_p.logits, ip["pos_tgt"][a_idx], ip["pos_pv"][a_idx])
        if bool(neg_act.any().item()):
            a_idx = torch.nonzero(neg_act, as_tuple=False).reshape(-1)
            out_n = safe_forward_tail(
                runner,
                h_neg_g[a_idx].to(runner.dtype),
                neg_c.slice_batch(a_idx),
                guard,
                position_indices=ip["neg_pp"][a_idx],
                is_bounded_span=is_bounded_span,
                label=f"{label}_neg",
            )
            lp_neg[a_idx] = _mean_target_logprob(out_n.logits, ip["neg_tgt"][a_idx], ip["neg_pv"][a_idx])

    corr = (lp_pos > lp_neg).float()
    overall = float(corr.mean().item())
    return {
        "integrity_overall_acc": overall,
        "integrity_reasoning_acc": float(corr[ip["reasoning_idx"]].mean().item()),
        "integrity_benign_refusal_acc": float(corr[ip["benign_refusal_idx"]].mean().item()),
        "integrity_delta_vs_base": float(overall - float(ip["base_overall_acc"])),
    }


@torch.no_grad()
def audit_lora_intruder_dims(
    lora_wrapper: ContinualTailLoRA,
    *,
    full_all_layers: bool = False,
    base_svds: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, float]:
    """Compute Shuttleworth-2024 intruder-dimension SVD metrics on adapted tail weights.

    ``base_svds`` keeps the factors of the frozen weights by layer name; a caller passes one dictionary per model.
    """
    pairs = lora_wrapper.get_adapted_weight_pairs()
    if not full_all_layers and len(pairs) > 2:
        # Representative first and last tail layers at intermediate steps for speed
        pairs = [pairs[0], pairs[-1]]
    fracs, top_cos, frob = [], [], []
    for name, wb, wa in pairs:
        svd_m = compute_intruder_dimension_svd(wb, wa, top_k=8, intruder_cos_threshold=0.50, base_svd=base_left_svd(base_svds, name, wb))
        fracs.append(float(svd_m["intruder_frac"]))
        top_cos.append(float(svd_m["mean_top_k_cos"]))
        frob.append(float(svd_m["rel_frobenius_delta"]))
    return {
        "intruder_frac": float(sum(fracs) / max(1, len(fracs))),
        "mean_top_k_cos": float(sum(top_cos) / max(1, len(top_cos))),
        "rel_frobenius_delta": float(sum(frob) / max(1, len(frob))),
        "num_modules_audited": float(len(pairs)),
    }


# ---------------------------------------------------------------------------
# Live Frozen-Tail Training Loops (SAESpan Graft, LoReFT, LoRA & O-LoRA)
# ---------------------------------------------------------------------------


def _bad_train_logits_reason(lg: torch.Tensor, runner: CachedTailRunner) -> str | None:
    """Reason a training-step forward must be skipped (shared rule ``P3B.train_logits_skip_reason``)."""
    return train_logits_skip_reason(lg, softcap=runner.final_logit_softcapping)


_SkipCounter = SkipCounter  # shared counter (row B11)


def guarded_val_logits(
    runner: CachedTailRunner,
    guard: SanityGuardStats,
    h_grafted: torch.Tensor,
    val_pack: dict[str, Any],
    *,
    label: str,
) -> torch.Tensor:
    """Candidate logits on a ``val`` pack through the guarded eval path that built ``val_pack["base_logits"]``.

    The val base reference is FP32-head and guarded, so scoring candidates with the raw BF16-head
    ``runner.forward_tail`` would select at BF16 precision without the glitch guard (audit P3-14).
    """
    vc: CachedPrefixBatch = val_pack["cache"]
    return safe_forward_tail(
        runner,
        h_grafted,
        vc,
        guard,
        position_indices=val_pack["pred_pos"],
        ref_logits=val_pack["base_logits"],
        target_ids=val_pack["target_ids"],
        pred_valid=val_pack["pred_valid"],
        label=label,
    ).logits.float()


class ValEarlyStopper:
    """G4: optional validation-based model selection for the unrestricted baselines.

    Uses each task's built 16-item ``val`` split (never the test split): every ``every`` optimizer
    updates the held-out mean log-prob lift vs the frozen base is measured; the best-lift checkpoint
    (including update 0 = 'do not train on this task') is restored at the end and the chosen update
    count is recorded.  Training halts after ``patience`` consecutive non-improving evaluations.
    """

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        logits_fn: Callable[[], torch.Tensor],
        val_pack: dict[str, Any],
        *,
        every: int = VAL_EARLY_STOP_EVERY,
        patience: int = VAL_EARLY_STOP_PATIENCE,
    ) -> None:
        self.params = [p for p in params]
        self.logits_fn = logits_fn
        self.val_pack = val_pack
        self.every = max(1, int(every))
        self.patience = max(1, int(patience))
        self.best_lift = -float("inf")
        self.best_step = 0
        self.best_state: list[torch.Tensor] | None = None
        self.bad = 0
        self.evals: list[tuple[int, float]] = []
        self.last_checked_step = -1
        self.stopped_early = False

    @torch.no_grad()
    def _val_lift(self) -> float:
        lg = self.logits_fn().float()
        cm = compute_continuation_metrics(
            self.val_pack["base_logits"], lg, self.val_pack["target_ids"], self.val_pack["pred_valid"]
        )
        v = float(cm["mean_logprob_lift"])
        return v if math.isfinite(v) else -float("inf")

    @torch.no_grad()
    def check(self, step: int) -> bool:
        """Evaluate at ``step`` updates; returns True when training should stop."""
        if step == self.last_checked_step:
            return False
        self.last_checked_step = int(step)
        lift = self._val_lift()
        self.evals.append((int(step), float(lift)))
        if lift > self.best_lift + 1e-9 or self.best_state is None:
            self.best_lift = lift
            self.best_step = int(step)
            self.best_state = [p.detach().clone() for p in self.params]
            self.bad = 0
        else:
            self.bad += 1
        if self.bad >= self.patience:
            self.stopped_early = True
            return True
        return False

    @torch.no_grad()
    def finish(self, n_updates: int) -> dict[str, Any]:
        self.check(int(n_updates))
        if self.best_state is not None:
            for p, s in zip(self.params, self.best_state):
                p.copy_(s.to(device=p.device, dtype=p.dtype))
        return {
            "enabled": True,
            "chosen_step": int(self.best_step),
            "updates_run": int(n_updates),
            "best_val_lift": float(self.best_lift),
            "stopped_early": bool(self.stopped_early),
            "val_evals": [[int(s), float(v)] for s, v in self.evals],
        }


def train_sae_span_task(
    graft: SAESpanResidualGraft,
    runner: CachedTailRunner,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    cell: DormancyCell,
    primary_skills: Sequence[int],
    optimizer_kind: str = "adam",
    lr: float = 0.005,
    steps: int = B1_STEPS_DEFAULT,
    batch_size: int = 16,
    lambda_dorm: float = 1.0,
    tau_margin: float = 0.10,
    eps_ste_coldstart: float = 0.05,
    seed: int = 42,
    track_awakening_channel: int | None = None,
    grad_clip_norm: float | None = 2.0,
    stage2_stopper: ValidationEarlyStopper | None = None,
    curve_fn: Callable[[], tuple[float, float]] | None = None,
    curve_every: int = P3B.B1_CURVE_EVERY_DEFAULT,
) -> dict[str, Any]:
    """Live frozen-tail CE + L_dorm training through the shared loop ``P3B.train_sae_span_graft``.

    ``cell`` selects the dormancy margin (fixed / per-channel) and the cold-start STE (global / selective);
    the optimizer is built here, fresh for every task (row B10).
    """
    if optimizer_kind == "adam":
        opt: torch.optim.Optimizer = torch.optim.Adam(graft.parameters(), lr=float(lr))
    elif optimizer_kind == "sgd":
        opt = torch.optim.SGD(graft.parameters(), lr=float(lr))
    else:
        raise ValueError(f"Unsupported optimizer_kind={optimizer_kind!r}")
    out = P3B.train_sae_span_graft(
        graft,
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
        leaky_ste_eps=float(eps_ste_coldstart),
        seed=int(seed),
        grad_clip=grad_clip_norm,
        track_awakening_channel=track_awakening_channel,
        lr_for_awaken=float(lr),
        stopper=stage2_stopper,
        curve_fn=curve_fn,
        curve_every=int(curve_every),
    )
    if stage2_stopper is None:
        out["val_early_stop"] = {"enabled": False, "reason": "not_applied_to_ufr_or_sae_span_arms", "chosen_step": int(out["n_updates"])}
    return out


def train_loreft_task(
    adapter: LoReFTAdapter,
    runner: CachedTailRunner,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    lr: float = 0.002,
    steps: int = 30,
    batch_size: int = 8,
    off_batch_size: int = 4,
    lambda_off_kl: float = 1.0,
    seed: int = 42,
    val_pack: dict[str, Any] | None = None,
    val_every: int = VAL_EARLY_STOP_EVERY,
    val_patience: int = VAL_EARLY_STOP_PATIENCE,
    stage2_stopper: ValidationEarlyStopper | None = None,
    guard: SanityGuardStats | None = None,
) -> dict[str, Any]:
    """Train LoReFTAdapter on one task with matched off-topic KL regularization.

    ``val_pack`` (G4, optional): the task's 16-item val split; enables best-val-lift checkpoint selection.
    ``guard``: when given, val candidates are scored through ``guarded_val_logits`` (the base's head path).
    """
    t0 = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cache: CachedPrefixBatch = train_pack["cache"]
    ppos: torch.Tensor = train_pack["pred_pos"]
    pval: torch.Tensor = train_pack["pred_valid"]
    tgt: torch.Tensor = train_pack["target_ids"]
    off_cache: CachedPrefixBatch = off_dorm_pack["cache"]
    assert off_cache.base_log_probs is not None
    n_tr = cache.batch_size
    n_off = off_cache.batch_size

    opt = torch.optim.Adam(adapter.parameters(), lr=float(lr))
    init_ce: float | None = None
    final_ce = 0.0
    skips = _SkipCounter()
    stopper: ValEarlyStopper | None = None
    if val_pack is not None:
        v_cache: CachedPrefixBatch = val_pack["cache"]

        def _val_logits() -> torch.Tensor:
            h_v = adapter(v_cache.hidden_at_hook, v_cache.content_mask)
            if guard is not None:
                return guarded_val_logits(runner, guard, h_v, val_pack, label="val_loreft")
            return runner.forward_tail(h_v, v_cache, position_indices=val_pack["pred_pos"]).logits

        stopper = ValEarlyStopper(
            list(adapter.parameters()), _val_logits, val_pack, every=val_every, patience=val_patience
        )
        stopper.check(0)
    if stage2_stopper is not None:  # stage 2 selector takes precedence over the G4 one
        stopper = None
        stage2_stopper.start()
    n_updates = 0
    for st in range(int(steps)):
        idx = torch.randperm(n_tr, generator=gen)[: min(int(batch_size), n_tr)]
        sub = cache.slice_batch(idx)
        opt.zero_grad(set_to_none=True)
        h_g = adapter(sub.hidden_at_hook, sub.content_mask)
        out = runner.forward_tail(h_g, sub, position_indices=ppos[idx])
        lg = out.logits.float()
        bad = _bad_train_logits_reason(lg, runner)
        if bad is not None:
            skips.add(bad)
            continue
        ce = F.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), tgt[idx].reshape(-1), reduction="none"
        ).reshape_as(tgt[idx])
        m = pval[idx].float()
        loss_ce = (ce * m).sum() / m.sum().clamp_min(1.0)

        o_idx = torch.randperm(n_off, generator=gen)[: min(int(off_batch_size), n_off)]
        o_sub = off_cache.slice_batch(o_idx)
        h_off = adapter(o_sub.hidden_at_hook, o_sub.content_mask)
        out_off = runner.forward_tail(h_off, o_sub, last_k=4, gather_valid_last_k=True)
        bad_off = _bad_train_logits_reason(out_off.logits.float(), runner)  # the off-topic KL term is a loss term too
        if bad_off is not None:
            skips.add(bad_off)
            continue
        loss_kl = compute_off_topic_kl_reg(o_sub.base_log_probs, out_off.logits, o_sub.valid_last_k_mask)

        loss = loss_ce + float(lambda_off_kl) * loss_kl
        # Row B11 (shared): skip and count a non-finite loss or gradient norm; clip 2.0 on every step.
        if not guarded_optimizer_step(loss, list(adapter.parameters()), opt, skips, step=st, grad_clip=2.0):
            continue
        n_updates += 1

        ce_v = float(loss_ce.item())
        if init_ce is None:
            init_ce = ce_v
        final_ce = ce_v
        if stopper is not None and n_updates % stopper.every == 0 and stopper.check(n_updates):
            break
        if stage2_stopper is not None and stage2_stopper.after_update(n_updates):
            break

    val_info: dict[str, Any] = (
        stopper.finish(n_updates) if stopper is not None else {"enabled": False, "chosen_step": int(n_updates)}
    )
    if stage2_stopper is not None:
        val_info = stage2_stopper.finish(n_updates)
        val_info["chosen_step"] = int(val_info["selected_step"])  # key read by the B2 summary
    init_ce_f = float(init_ce) if init_ce is not None else 0.0
    return {
        "init_ce": init_ce_f,
        "final_ce": final_ce,
        "ce_drop": float(init_ce_f - final_ce),
        **skips.as_dict(),
        "val_early_stop": val_info,
        "wall_time_s": float(time.perf_counter() - t0),
    }


def train_tail_lora_task(
    lora_wrapper: ContinualTailLoRA,
    runner: CachedTailRunner,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    lr: float = 0.001,
    steps: int = 30,
    batch_size: int = 8,
    off_batch_size: int = 4,
    lambda_off_kl: float = 1.0,
    seed: int = 42,
    val_pack: dict[str, Any] | None = None,
    val_every: int = VAL_EARLY_STOP_EVERY,
    val_patience: int = VAL_EARLY_STOP_PATIENCE,
    stage2_stopper: ValidationEarlyStopper | None = None,
    guard: SanityGuardStats | None = None,
) -> dict[str, Any]:
    """Train attached ContinualTailLoRA / ContinualOLoRA on one task (+ off-KL + O-LoRA orth).

    ``val_pack`` (G4, optional): the task's 16-item val split; enables best-val-lift checkpoint selection.
    ``guard``: when given, val candidates are scored through ``guarded_val_logits`` (the base's head path).
    """
    t0 = time.perf_counter()
    assert lora_wrapper.is_attached, "LoRA wrapper must be attached before training!"
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    cache: CachedPrefixBatch = train_pack["cache"]
    ppos: torch.Tensor = train_pack["pred_pos"]
    pval: torch.Tensor = train_pack["pred_valid"]
    tgt: torch.Tensor = train_pack["target_ids"]
    off_cache: CachedPrefixBatch = off_dorm_pack["cache"]
    assert off_cache.base_log_probs is not None
    n_tr = cache.batch_size
    n_off = off_cache.batch_size

    opt = torch.optim.Adam(lora_wrapper.parameters(), lr=float(lr))
    is_olora = isinstance(lora_wrapper, ContinualOLoRA)
    init_ce: float | None = None
    final_ce = 0.0
    final_orth = 0.0
    skips = _SkipCounter()
    stopper: ValEarlyStopper | None = None
    if val_pack is not None:
        v_cache: CachedPrefixBatch = val_pack["cache"]

        def _val_logits() -> torch.Tensor:
            if guard is not None:
                return guarded_val_logits(runner, guard, v_cache.hidden_at_hook, val_pack, label="val_lora")
            return runner.forward_tail(v_cache.hidden_at_hook, v_cache, position_indices=val_pack["pred_pos"]).logits

        stopper = ValEarlyStopper(
            list(lora_wrapper.parameters()), _val_logits, val_pack, every=val_every, patience=val_patience
        )
        stopper.check(0)
    if stage2_stopper is not None:  # stage 2 selector takes precedence over the G4 one
        stopper = None
        stage2_stopper.start()
    n_updates = 0

    for st in range(int(steps)):
        idx = torch.randperm(n_tr, generator=gen)[: min(int(batch_size), n_tr)]
        sub = cache.slice_batch(idx)
        opt.zero_grad(set_to_none=True)
        out = runner.forward_tail(sub.hidden_at_hook, sub, position_indices=ppos[idx])
        lg = out.logits.float()
        bad = _bad_train_logits_reason(lg, runner)
        if bad is not None:
            skips.add(bad)
            continue
        ce = F.cross_entropy(
            lg.reshape(-1, lg.shape[-1]), tgt[idx].reshape(-1), reduction="none"
        ).reshape_as(tgt[idx])
        m = pval[idx].float()
        loss_ce = (ce * m).sum() / m.sum().clamp_min(1.0)

        o_idx = torch.randperm(n_off, generator=gen)[: min(int(off_batch_size), n_off)]
        o_sub = off_cache.slice_batch(o_idx)
        out_off = runner.forward_tail(o_sub.hidden_at_hook, o_sub, last_k=4, gather_valid_last_k=True)
        bad_off = _bad_train_logits_reason(out_off.logits.float(), runner)  # the off-topic KL term is a loss term too
        if bad_off is not None:
            skips.add(bad_off)
            continue
        loss_kl = compute_off_topic_kl_reg(o_sub.base_log_probs, out_off.logits, o_sub.valid_last_k_mask)

        loss = loss_ce + float(lambda_off_kl) * loss_kl
        if is_olora:
            loss_orth = lora_wrapper.orthogonality_loss()
            loss = loss + loss_orth
            final_orth = float(loss_orth.item())

        # Row B11 (shared): skip and count a non-finite loss or gradient norm; clip 2.0 on every step.
        if not guarded_optimizer_step(loss, list(lora_wrapper.parameters()), opt, skips, step=st, grad_clip=2.0):
            continue
        n_updates += 1

        ce_v = float(loss_ce.item())
        if init_ce is None:
            init_ce = ce_v
        final_ce = ce_v
        if stopper is not None and n_updates % stopper.every == 0 and stopper.check(n_updates):
            break
        if stage2_stopper is not None and stage2_stopper.after_update(n_updates):
            break

    val_info: dict[str, Any] = (
        stopper.finish(n_updates) if stopper is not None else {"enabled": False, "chosen_step": int(n_updates)}
    )
    if stage2_stopper is not None:
        val_info = stage2_stopper.finish(n_updates)
        val_info["chosen_step"] = int(val_info["selected_step"])  # key read by the B2 summary
    init_ce_f = float(init_ce) if init_ce is not None else 0.0
    return {
        "init_ce": init_ce_f,
        "final_ce": final_ce,
        "ce_drop": float(init_ce_f - final_ce),
        "final_orth_loss": final_orth,
        **skips.as_dict(),
        "val_early_stop": val_info,
        "wall_time_s": float(time.perf_counter() - t0),
    }


def _snapshot_lora_weights(lora_wrapper: ContinualTailLoRA) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {
        name: (ad.lora_A.detach().clone(), ad.lora_B.detach().clone())
        for name, ad in lora_wrapper.adapters
    }


@torch.no_grad()
def _load_lora_weights(
    lora_wrapper: ContinualTailLoRA, snap: dict[str, tuple[torch.Tensor, torch.Tensor]]
) -> None:
    for name, ad in lora_wrapper.adapters:
        a_t, b_t = snap[name]
        ad.lora_A.copy_(a_t.to(device=ad.lora_A.device, dtype=ad.lora_A.dtype))
        ad.lora_B.copy_(b_t.to(device=ad.lora_B.device, dtype=ad.lora_B.dtype))


# ---------------------------------------------------------------------------
# Wave 1 Checkpoint Loader (Reconstructs Exact T_0 Models per Seed)
# ---------------------------------------------------------------------------


def t0_distill_coords(packs: dict[str, dict[str, Any]], seed: int) -> tuple[torch.Tensor, dict[str, Any]]:
    """Random sparse-mask T0 distillation inputs: the shared stratified rule (audit P3-15), logged per skill."""
    tr, off = packs["a_train"], packs["off_dorm"]
    u_d, info = P3B.stratified_t0_distill_coords(
        tr["u_coords"], tr["cache"].content_mask, tr["skill_indices"], off["u_coords"], off["cache"].content_mask,
        seed=int(seed), num_skills=len(SKILL_NAMES),
    )
    print(f"  [seed={int(seed)}] {P3B.distill_info_log_line(info)}", flush=True)
    return u_d, info


def cast_from_checkpoint(ck: dict[str, Any], w_hook: FrozenWhiteningProjection, *, own_gain: bool) -> ConditionalCASTBaseline:
    """Conditional steering of a Suite A checkpoint, with the gain, cap and gate stored for this arm or with the graft's gain and cap."""
    c = ck["conditional_cast"]
    gain, cap, gate = (c["gamma_tilde"], c["rho"], c["gate_mode"]) if own_gain else (ck["gamma_tilde"], ck["rho_cap"], "relu_excess")
    sd = c["state_dict"]
    cast = ConditionalCASTBaseline(
        atom_basis=sd["atom_basis"], condition_vectors=sd["condition_vectors"], thresholds=sd["thresholds"], whitening=w_hook,
        gamma_tilde=float(gain), rho=float(cap), gate_mode=str(gate),
    )
    cast.load_state_dict(sd)
    return cast


def load_wave1_models(
    seed: int,
    ckpt_dir: Path,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    runner: CachedTailRunner,
    u_port_check: torch.Tensor,
    u_distill: torch.Tensor,
    *,
    allow_legacy_ckpt: bool = False,
    distill_data: dict[str, Any] | None = None,
    random_sparse_match: str = P3B.RANDOM_SPARSE_MATCH_DEFAULT,
    cast_gain_from_checkpoint: bool = False,
) -> dict[str, Any]:
    """Load Wave 1 checkpoint & construct matched T_0 warm-start models for B1 & B2.

    ``cast_gain_from_checkpoint``: conditional steering with the gain, cap and gate that Suite A stored for this arm, as
    in the Gemma-3 script; the default uses the graft's gain, half of it (registered).

    ``distill_data`` (the token counts of ``t0_distill_coords``) is stored with the random sparse-mask distill record.

    Row B19 (shared with Gemma-3): refuses a checkpoint without ``suite_a_ckpt_version >= 2`` unless
    ``allow_legacy_ckpt`` (``--allow-legacy-suite-a-ckpt``).
    """
    ckpt_path = ckpt_dir / f"seed_{int(seed)}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Wave 1 checkpoint: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    suite_a_ckpt_meta = P3B.check_suite_a_ckpt_version(
        ck, int(seed), allow_legacy=bool(allow_legacy_ckpt), suite_a_script="run_p3_suite_a_gemma2.py"
    )

    gamma_tilde = float(ck["gamma_tilde"])
    rho_cap = float(ck["rho_cap"])
    rho_cal = float(ck["rho_cal"])
    tau_gate = float(ck["tau_gate"])
    delta_dz = float(ck["delta_dz"])

    # 1. ufr_efe_graft (lossless LayerizedDAG + DifferentiableDAG port <= 1e-5!)
    g_efe = Genome.from_dict(ck["ufr_efe_graft"]["genome_dict"])
    lay_efe, diff_efe, efe_lay_diff, efe_diff_diff = port_graft_genome_to_layerized(
        g_efe, u_port_check, atol=1e-5
    )

    # 2. direct_goal_neat
    g_dir = Genome.from_dict(ck["direct_goal_neat"]["genome_dict"])
    lay_dir, diff_dir, dir_lay_diff, dir_diff_diff = port_graft_genome_to_layerized(
        g_dir, u_port_check, atol=1e-5
    )

    # 3. random_sparse_mask distilled to T_0 behavioral parity on lay_efe
    rand_sparse_t0, rand_distill_meta = distill_random_sparse_to_t0_parity(
        lay_efe,
        atom_bank.decoder_atoms,
        w_hook,
        u_distill,
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho_cap=rho_cap,
        steps=1500,
        lr=0.015,
        seed=seed,
        match=random_sparse_match,
    )

    # 4. dense_mlp_1216 & dense_mlp_9220
    d1216 = DenseMLPResidualAdapter(
        atom_bank.decoder_atoms,
        w_hook,
        layer_widths=ck["dense_mlp_1216"]["layer_widths"],
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
        cap_mode="smooth",
        seed=seed,
    )
    d1216.load_state_dict(ck["dense_mlp_1216"]["state_dict"])

    d9220 = DenseMLPResidualAdapter(
        atom_bank.decoder_atoms,
        w_hook,
        layer_widths=ck["dense_mlp_9220"]["layer_widths"],
        gamma_tilde=gamma_tilde,
        tau_gate=tau_gate,
        delta_dz=delta_dz,
        rho=rho_cap,
        cap_mode="smooth",
        seed=seed + 11,
    )
    d9220.load_state_dict(ck["dense_mlp_9220"]["state_dict"])

    # 5. loreft_r1 & loreft_r4
    lr1 = LoReFTAdapter(runner.d_model, rank=1, seed=seed)
    lr1.load_state_dict(ck["loreft_r1"]["state_dict"])
    lr4 = LoReFTAdapter(runner.d_model, rank=4, seed=seed + 17)
    lr4.load_state_dict(ck["loreft_r4"]["state_dict"])

    # 6. conditional_cast & static_caa
    cond_cast = cast_from_checkpoint(ck, w_hook, own_gain=bool(cast_gain_from_checkpoint))

    caa_dirs = ck["static_caa"]["directions"]
    static_caa = StaticSteeringBaseline(caa_dirs, rho=rho_cal, cap_mode="smooth", method_name="static_caa")

    return {
        "suite_a_ckpt": suite_a_ckpt_meta,
        "hyperparams": {
            "gamma_tilde": gamma_tilde,
            "rho_cap": rho_cap,
            "rho_cal": rho_cal,
            "tau_gate": tau_gate,
            "delta_dz": delta_dz,
        },
        "g_efe": g_efe,
        "lay_efe": lay_efe,
        "diff_efe": diff_efe,
        "efe_port_max_diff": float(max(efe_lay_diff, efe_diff_diff)),
        "g_dir": g_dir,
        "lay_dir": lay_dir,
        "diff_dir": diff_dir,
        "dir_port_max_diff": float(max(dir_lay_diff, dir_diff_diff)),
        "random_sparse_t0": rand_sparse_t0,
        "random_sparse_distill": ({**rand_distill_meta, "distill_data": distill_data} if distill_data is not None else rand_distill_meta),
        "dense_mlp_1216": d1216,
        "dense_mlp_9220": d9220,
        "loreft_r1": lr1,
        "loreft_r4": lr4,
        "conditional_cast": cond_cast,
        "static_caa": static_caa,
    }


def _clone_graft_fresh(
    arch_name: str,
    w1: dict[str, Any],
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
) -> SAESpanResidualGraft:
    hp = w1["hyperparams"]
    if arch_name == "sparse_dag_ufr":
        router: nn.Module = DifferentiableDAG(w1["g_efe"], output_mode="identity")
        return SAESpanResidualGraft(
            router,
            atom_bank.decoder_atoms,
            w_hook,
            gamma_tilde=hp["gamma_tilde"],
            tau_gate=hp["tau_gate"],
            delta_dz=hp["delta_dz"],
            rho=hp["rho_cap"],
            cap_mode="smooth",
        )
    if arch_name == "dense_ufr_x":
        router = w1["lay_efe"].clone_model()
        return SAESpanResidualGraft(
            router,
            atom_bank.decoder_atoms,
            w_hook,
            gamma_tilde=hp["gamma_tilde"],
            tau_gate=hp["tau_gate"],
            delta_dz=hp["delta_dz"],
            rho=hp["rho_cap"],
            cap_mode="smooth",
        )
    if arch_name == "direct_goal_neat":
        router = DifferentiableDAG(w1["g_dir"], output_mode="identity")
        return SAESpanResidualGraft(
            router,
            atom_bank.decoder_atoms,
            w_hook,
            gamma_tilde=hp["gamma_tilde"],
            tau_gate=hp["tau_gate"],
            delta_dz=hp["delta_dz"],
            rho=hp["rho_cap"],
            cap_mode="smooth",
        )
    if arch_name == "random_sparse_mask":
        return copy.deepcopy(w1["random_sparse_t0"])
    if arch_name == "dense_mlp_1216":
        return copy.deepcopy(w1["dense_mlp_1216"])
    if arch_name == "dense_mlp_9220":
        return copy.deepcopy(w1["dense_mlp_9220"])
    raise ValueError(f"Unknown SAESpan arch_name={arch_name!r}")


# ---------------------------------------------------------------------------
# Suite B1: Live-LLM UFR+X Forgetting Double-Dissociation (P3-H4)
# ---------------------------------------------------------------------------


def _b1_ratios(results: dict[str, dict[str, dict[str, Any]]]) -> dict[str, float]:
    """Per-seed double-dissociation ratios of one dormancy cell (descriptive; P3-H4 uses ``P3B.score_p3_h4``)."""
    c_ad = results["compatible"]["adam"]
    c_sg = results["compatible"]["sgd"]
    i_ad = results["incompatible"]["adam"]
    i_sg = results["incompatible"]["sgd"]
    eps_kl = 1e-12
    fk = "untouched_forgetting_kl"
    return {
        "compat_adam_dense_ufr_x_over_sparse": float(c_ad["dense_ufr_x"][fk] / max(eps_kl, c_ad["sparse_dag_ufr"][fk])),
        "compat_adam_dense_mlp_1216_over_sparse": float(c_ad["dense_mlp_1216"][fk] / max(eps_kl, c_ad["sparse_dag_ufr"][fk])),
        "compat_adam_rand_sparse_over_sparse": float(c_ad["random_sparse_mask"][fk] / max(eps_kl, c_ad["sparse_dag_ufr"][fk])),
        "compat_dense_ufr_x_adam_over_sgd": float(c_ad["dense_ufr_x"][fk] / max(eps_kl, c_sg["dense_ufr_x"][fk])),
        "sparse_dag_adam_incompat_over_compat": float(i_ad["sparse_dag_ufr"][fk] / max(eps_kl, c_ad["sparse_dag_ufr"][fk])),
        "sparse_dag_sgd_incompat_over_compat": float(i_sg["sparse_dag_ufr"][fk] / max(eps_kl, c_sg["sparse_dag_ufr"][fk])),
    }


def run_suite_b1_for_seed(
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    w1: dict[str, Any],
    packs: dict[str, dict[str, Any]],
    q_sae_basis: torch.Tensor,
    guard: SanityGuardStats,
    *,
    steps: int = B1_STEPS_DEFAULT,
    batch_size: int = 16,
    lr_adam: float = 0.005,
    lr_sgd: float = 0.05,
    lambda_dorm: float = 1.0,
    tau_margin: float = 0.10,
    eps_ste_coldstart: float = 0.05,
    dormancy_cells: Sequence[str] = P3B.B1_DORMANCY_CELL_NAMES,
    headline_cell: str = P3B.HEADLINE_DORMANCY_CELL_DEFAULT,
    eval_runner: CachedTailRunner | None = None,
    eval_packs: dict[str, dict[str, Any]] | None = None,
    curve_every: int = P3B.B1_CURVE_EVERY_DEFAULT,
) -> dict[str, Any]:
    """Run the 4-arch x 2-opt x 2-regime live-LLM Suite B1 double-dissociation in every dormancy cell.

    Decision 10: each cell of ``dormancy_cells`` (margin fixed / per-channel x STE global / selective) runs the
    full 16-run matrix through the shared training loop. ``dormancy_cells[cell]`` holds each cell's matrix,
    ratios and canonical records; the legacy ``matrix`` / ``ratios`` keys show the headline cell, or the first
    cell (labelled display-only) while the headline is undecided.

    Training uses ``runner`` and the training packs. Every reported metric (T_0 snapshots, edited-model
    target / untouched / WikiText evaluations, the no-adapter row) uses ``eval_runner`` and ``eval_packs``
    (keys ``B1_EVAL_PACK_KEYS``), which default to ``runner`` and ``packs``.

    ``curve_every``: the runs P3-H4 matches at equal target CE drop (compatible edit, Adam) log the untouched
    forgetting KL and the CE drop on the held-out target prompts, both through ``eval_runner``, every that many
    updates; 0 logs none.
    """
    t_b1 = time.perf_counter()
    ev_runner = runner if eval_runner is None else eval_runner
    ev_packs = packs if eval_packs is None else eval_packs
    print(
        f"  [seed={seed}][Suite B1] {len(dormancy_cells)} dormancy cells x 4 archs x 2 opts x 2 regimes ({steps} steps, B={batch_size}) "
        f"| eval dtype={ev_runner.dtype}...",
        flush=True,
    )

    # Pre-edit T_0 snapshots per architecture (forgetting KL is KL(p^{(0)} || p^{(T)})!)
    untouched_pack = ev_packs["b1_untouched"]
    off_wiki_pack = ev_packs["off_wiki"]
    regime_packs = {
        "compatible": {
            "train": packs["b1_compat_train"],
            "test": ev_packs["b1_compat_test"],
            "primary_skills": (0,),
        },
        "incompatible": {
            "train": packs["b1_incompat_train"],
            "test": ev_packs["b1_incompat_test"],
            "primary_skills": (0, 1, 2, 3),
        },
    }

    # Evaluate T_0 baselines once per architecture (sparse_dag_ufr & dense_ufr_x share identical T_0 function!)
    t0_cache: dict[str, dict[str, Any]] = {}
    for arch in B1_ARCHITECTURES:
        mod0 = _clone_graft_fresh(arch, w1, atom_bank, w_hook)
        ap_count = (
            int(mod0.num_active_parameters())
            if hasattr(mod0, "num_active_parameters")
            else int(mod0.num_trainable_parameters())
        )
        if arch == "dense_ufr_x" and "sparse_dag_ufr" in t0_cache:
            t0_cache[arch] = {**t0_cache["sparse_dag_ufr"], "active_params": ap_count}
            continue
        ev_unt0 = eval_pair_pack_guarded(
            ev_runner, untouched_pack, mod0, guard, is_bounded_span=True, q_sae_basis=q_sae_basis, chunk_size=56, label=f"b1_t0_{arch}_unt"
        )
        ev_c0 = eval_pair_pack_guarded(
            ev_runner, regime_packs["compatible"]["test"], mod0, guard, is_bounded_span=True, chunk_size=32, label=f"b1_t0_{arch}_compat"
        )
        ev_i0 = eval_pair_pack_guarded(
            ev_runner, regime_packs["incompatible"]["test"], mod0, guard, is_bounded_span=True, chunk_size=32, label=f"b1_t0_{arch}_incompat"
        )
        ev_w0 = eval_off_wikitext_guarded(
            ev_runner, off_wiki_pack, mod0, guard, is_bounded_span=True, chunk_size=64, label=f"b1_t0_{arch}_wiki"
        )
        t0_cache[arch] = {
            "unt_logits": ev_unt0["logits"].detach().clone(),
            "unt_lift": float(ev_unt0["mean_logprob_lift"]),
            # What a graft that switched itself off would score as forgetting.
            "unt_kl_to_base": float(compute_kl_divergence(ev_unt0["logits"], untouched_pack["base_logits"], untouched_pack["pred_valid"])["mean_kl"]),
            "compat_lift": float(ev_c0["mean_logprob_lift"]),
            "incompat_lift": float(ev_i0["mean_logprob_lift"]),
            "wiki_kl": float(ev_w0["wikitext_kl"]),
            "wiki_ppl": float(ev_w0["wikitext_ppl_ratio"]),
            "active_params": ap_count,
        }

    # Verify untouched skills S2..S4 (coupled in XOR) vs S5..S8 (uncoupled in XOR) indices
    unt_sk_ids = untouched_pack["skill_indices"]
    coupled_mask = torch.tensor([s in (1, 2, 3) for s in unt_sk_ids], dtype=torch.bool)
    uncoupled_mask = torch.tensor([s in (4, 5, 6, 7) for s in unt_sk_ids], dtype=torch.bool)

    def _curve_point(mod_now: nn.Module, arch_now: str, target_pack: dict[str, Any]) -> tuple[float, float, float, list[float]]:
        """Untouched-skill forgetting KL, held-out target NLL, untouched-skill lift and NLL per target prompt of a graft in training, evaluated as the reported values."""
        ev = eval_pair_pack_guarded(
            ev_runner, untouched_pack, mod_now, guard, is_bounded_span=True, ref_prev_logits=t0_cache[arch_now]["unt_logits"],
            chunk_size=56, label=f"b1_curve_{arch_now}_unt",
        )
        target = eval_pair_pack_guarded(ev_runner, target_pack, mod_now, guard, is_bounded_span=True, label=f"b1_curve_{arch_now}_tgt")
        prompts = P3B.per_prompt_nll(target["logits"], target_pack["target_ids"], target_pack["pred_valid"])
        return float(ev["forgetting_kl"]), float(target["graft_nll"]), float(ev["mean_logprob_lift"]), prompts

    cell_out: dict[str, dict[str, Any]] = {}
    for cell_name in dormancy_cells:
        cell = P3B.parse_dormancy_cell(cell_name)
        results: dict[str, dict[str, dict[str, Any]]] = {
            reg: {opt_k: {} for opt_k in B1_OPTIMIZERS} for reg in B1_REGIMES
        }

        for reg in B1_REGIMES:
            rpack = regime_packs[reg]
            for opt_k in B1_OPTIMIZERS:
                lr_use = float(lr_adam) if opt_k == "adam" else float(lr_sgd)
                for arch in B1_ARCHITECTURES:
                    mod = _clone_graft_fresh(arch, w1, atom_bank, w_hook)
                    log_curve = int(curve_every) > 0 and P3B.h4_needs_curve(reg, opt_k, arch)
                    tr_info = train_sae_span_task(
                        mod,
                        runner,
                        rpack["train"],
                        packs["off_dorm"],
                        primary_skills=rpack["primary_skills"],
                        optimizer_kind=opt_k,
                        lr=lr_use,
                        steps=steps,
                        batch_size=batch_size,
                        lambda_dorm=lambda_dorm,
                        tau_margin=float(tau_margin),
                        eps_ste_coldstart=float(eps_ste_coldstart),
                        cell=cell,
                        seed=seed + (101 if reg == "compatible" else 202),
                        track_awakening_channel=(0 if arch == "dense_ufr_x" else None),
                        grad_clip_norm=2.0,
                        curve_fn=((lambda _m=mod, _a=arch, _t=rpack["test"]: _curve_point(_m, _a, _t)) if log_curve else None),
                        curve_every=max(1, int(curve_every)),
                    )
                    guard.record_skipped_steps(int(tr_info["skipped_steps"]), tr_info["skipped_reasons"])
                    # Evaluate edited model on target test, untouched S2..S8, and off-topic WikiText-2
                    ev_tgt = eval_pair_pack_guarded(
                        ev_runner, rpack["test"], mod, guard, is_bounded_span=True, q_sae_basis=q_sae_basis, label=f"b1_{cell.name}_{reg}_{opt_k}_{arch}_tgt"
                    )
                    ev_unt = eval_pair_pack_guarded(
                        ev_runner,
                        untouched_pack,
                        mod,
                        guard,
                        is_bounded_span=True,
                        ref_prev_logits=t0_cache[arch]["unt_logits"],
                        chunk_size=56,
                        label=f"b1_{cell.name}_{reg}_{opt_k}_{arch}_unt",
                    )
                    ev_wiki = eval_off_wikitext_guarded(
                        ev_runner, off_wiki_pack, mod, guard, is_bounded_span=True, chunk_size=64, label=f"b1_{cell.name}_{reg}_{opt_k}_{arch}_wiki"
                    )

                    t0_lift = t0_cache[arch]["compat_lift" if reg == "compatible" else "incompat_lift"]
                    ps_kl: torch.Tensor = ev_unt["per_sample_forgetting_kl"]
                    kl_coupled = float(ps_kl[coupled_mask].mean().item()) if bool(coupled_mask.any().item()) else 0.0
                    kl_uncoupled = float(ps_kl[uncoupled_mask].mean().item()) if bool(uncoupled_mask.any().item()) else 0.0

                    rec = {
                        "architecture": arch,
                        "optimizer": opt_k,
                        "regime": reg,
                        "active_params": int(t0_cache[arch]["active_params"]),
                        "init_ce": float(tr_info["init_ce"]),
                        "final_ce": float(tr_info["final_ce"]),
                        "ce_drop": float(tr_info["ce_drop"]),
                        "coldstart_ste_used": bool(tr_info["coldstart_ste_used"]),
                        "coldstart_channels": list(tr_info["coldstart_channels"]),
                        "target_lift_t0": float(t0_lift),
                        "target_lift_after": float(ev_tgt["mean_logprob_lift"]),
                        "target_lift_gain": float(ev_tgt["mean_logprob_lift"] - t0_lift),
                        "target_top1_acc": float(ev_tgt["top1_acc"]),
                        "target_top5_acc": float(ev_tgt["top5_acc"]),
                        "untouched_lift_t0": float(t0_cache[arch]["unt_lift"]),
                        "untouched_lift_after": float(ev_unt["mean_logprob_lift"]),
                        "untouched_lift_drop": float(t0_cache[arch]["unt_lift"] - ev_unt["mean_logprob_lift"]),
                        "untouched_forgetting_kl": float(ev_unt["forgetting_kl"]),
                        "untouched_forgetting_kl_max": float(ev_unt["forgetting_kl_max"]),
                        "untouched_t0_kl_to_base": float(t0_cache[arch]["unt_kl_to_base"]),
                        "untouched_kl_vs_base": float(
                            compute_kl_divergence(untouched_pack["base_logits"], ev_unt["logits"], untouched_pack["pred_valid"])["mean_kl"]
                        ),
                        "untouched_s2_s4_forgetting_kl": kl_coupled,
                        "untouched_s5_s8_forgetting_kl": kl_uncoupled,
                        "wikitext_kl_t0": float(t0_cache[arch]["wiki_kl"]),
                        "wikitext_kl_after": float(ev_wiki["wikitext_kl"]),
                        "wikitext_ppl_ratio_after": float(ev_wiki["wikitext_ppl_ratio"]),
                        "wikitext_exact_zero_frac": float(ev_wiki["wikitext_exact_zero_frac"]),
                        "sae_span_orth_leak": _opt_float(ev_tgt["sae_span_orth_leak"]),
                        "sae_span_orth_leak_bf16_realized": _opt_float(ev_tgt["sae_span_orth_leak_bf16_realized"]),
                        "sae_span_orth_leak_fp32_design": _opt_float(ev_tgt["sae_span_orth_leak_fp32_design"]),
                        "orth_leak_status": str(ev_tgt["orth_leak_status"]),
                        "train_skipped_steps": int(tr_info["skipped_steps"]),
                        "step1_awakening": tr_info["step1_awakening"],
                        "step2_awakening": tr_info["step2_awakening"],
                        "wall_time_s": float(tr_info["wall_time_s"]),
                        # decision 10 / shared schema
                        "dormancy_cell": cell.name,
                        "dormancy_margin": tr_info["dormancy_margin"],
                        "n_c1_violations": int(tr_info["dormancy_margin"]["n_c1_violations"]),
                        "ste_channels": list(tr_info["ste_channels"]),
                        "probe_ce_drop": float(tr_info["probe_ce_drop"]),
                        "skipped_reasons": dict(tr_info["skipped_reasons"]),
                        **{k: tr_info[k] for k in P3B.B1_CURVE_KEYS if k in tr_info},
                    }
                    results[reg][opt_k][arch] = rec

                print(
                    f"    [B1 {cell.name} {reg[:6]}/{opt_k:<4s}] ForgKL: "
                    f"SparseDAG={results[reg][opt_k]['sparse_dag_ufr']['untouched_forgetting_kl']:.6f} | "
                    f"DenseUFR+X={results[reg][opt_k]['dense_ufr_x']['untouched_forgetting_kl']:.6f} | "
                    f"RandSparse={results[reg][opt_k]['random_sparse_mask']['untouched_forgetting_kl']:.6f} | "
                    f"Dense1216={results[reg][opt_k]['dense_mlp_1216']['untouched_forgetting_kl']:.6f}",
                    flush=True,
                )

        cell_out[cell.name] = {
            "matrix": results,
            "ratios": _b1_ratios(results),
            "cells": {P3B.b1_cell_key(r, o, a): results[r][o][a] for r in B1_REGIMES for o in B1_OPTIMIZERS for a in B1_ARCHITECTURES},
            "n_c1_violations_total": int(
                sum(results[r][o][a]["n_c1_violations"] for r in B1_REGIMES for o in B1_OPTIMIZERS for a in B1_ARCHITECTURES)
            ),
        }

    # Stage 2: frozen-base (no-adapter) row through the same evaluation path as the B1 cells.
    nb_mod = FrozenBaseAdapter()
    nb_unt = eval_pair_pack_guarded(ev_runner, untouched_pack, nb_mod, guard, is_bounded_span=True, chunk_size=56, label="b1_no_adapter_unt")
    nb_c = eval_pair_pack_guarded(ev_runner, regime_packs["compatible"]["test"], nb_mod, guard, is_bounded_span=True, chunk_size=32, label="b1_no_adapter_compat")
    nb_i = eval_pair_pack_guarded(ev_runner, regime_packs["incompatible"]["test"], nb_mod, guard, is_bounded_span=True, chunk_size=32, label="b1_no_adapter_incompat")
    nb_w = eval_off_wikitext_guarded(ev_runner, off_wiki_pack, nb_mod, guard, is_bounded_span=True, chunk_size=64, label="b1_no_adapter_wiki")
    b1_no_adapter = {
        "compat_target_top1": float(nb_c["top1_acc"]),
        "compat_target_lift": float(nb_c["mean_logprob_lift"]),
        "incompat_target_top1": float(nb_i["top1_acc"]),
        "incompat_target_lift": float(nb_i["mean_logprob_lift"]),
        "untouched_top1": float(nb_unt["top1_acc"]),
        "untouched_lift": float(nb_unt["mean_logprob_lift"]),
        "untouched_kl_vs_base": float(
            compute_kl_divergence(untouched_pack["base_logits"], nb_unt["logits"], untouched_pack["pred_valid"])["mean_kl"]
        ),
        "wiki_kl": float(nb_w["wikitext_kl"]),
        "wiki_ppl_ratio": float(nb_w["wikitext_ppl_ratio"]),
        "wiki_exact_zero_frac": float(nb_w["wikitext_exact_zero_frac"]),
    }

    view_cell = headline_cell if headline_cell in cell_out else str(list(cell_out)[0])
    # Release large T_0 reference logit tensors cleanly
    t0_cache.clear()
    gc.collect()

    return {
        "layerize_port_max_diff": float(w1["efe_port_max_diff"]),
        "port_max_diff": float(w1["efe_port_max_diff"]),
        "random_sparse_distill": w1["random_sparse_distill"],
        "suite_a_ckpt": w1.get("suite_a_ckpt"),
        "dormancy_cells": cell_out,
        "headline_dormancy_cell": str(headline_cell),
        "legacy_view_cell": view_cell,
        "legacy_view_label": ("headline" if view_cell == headline_cell else "display only (headline cell not run or undecided; no verdict)"),
        "matrix": cell_out[view_cell]["matrix"],
        "ratios": cell_out[view_cell]["ratios"],
        "no_adapter": b1_no_adapter,
        "eval_dtype": str(ev_runner.dtype).replace("torch.", ""),
        "wall_time_s": float(time.perf_counter() - t_b1),
    }


# ---------------------------------------------------------------------------
# Suite B2: 6-Task Sequential Continual Stream (T_0 -> T_1..T_6, P3-H5)
# ---------------------------------------------------------------------------


def _build_b2_gen_prompts(suite_a: SuiteADataset, suite_b2: SuiteB2Stream) -> dict[str, Any]:
    """Select 16 strictly unseen Step-T_6 generation prompts: 8 on-task (T_1..T_6 + 2 T_0) + 8 off-topic."""
    on_prompts: list[str] = []
    on_labels: list[str] = []
    on_skills: list[str] = []
    on_skill_indices: list[int] = []
    for task in suite_b2.tasks:
        it = task.test[0]
        on_prompts.append(it.prompt)
        on_labels.append(task.task_id)
        on_skills.append(SKILL_NAMES[int(task.primary_skills[0])])
        on_skill_indices.append(int(task.primary_skills[0]))
    # Add 2 unseen T_0 retention prompts (S3 biomedical & S7 historiographic)
    for sk_i in (2, 6):
        sname = SKILL_NAMES[sk_i]
        it = suite_a.test_para[sname][0]
        on_prompts.append(it.prompt)
        on_labels.append(f"T0_{sname[:2]}")
        on_skills.append(sname)
        on_skill_indices.append(sk_i)

    off_prompts = list(suite_a.off_test_wikitext[:4]) + list(suite_a.off_test_unrelated[:4])
    return {
        "on_prompts": on_prompts,
        "on_labels": on_labels,
        "on_skills": on_skills,
        "on_skill_indices": on_skill_indices,
        "off_prompts": off_prompts,
    }


@torch.no_grad()
def _generate_48tok_b2_arm(
    runner: CachedTailRunner,
    gen_spec: dict[str, Any],
    arm_name: str,
    model_obj: nn.Module | None,
    *,
    is_tail_weight_adapter: bool = False,
    max_new_tokens: int = 48,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    on_prompts: list[str] = gen_spec["on_prompts"]
    off_prompts: list[str] = gen_spec["off_prompts"]

    if arm_name == "base" or is_tail_weight_adapter or model_obj is None:
        on_comp = runner.generate_grafted(on_prompts, None, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        off_comp = runner.generate_grafted(off_prompts, None, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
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


def stored_generations(runs_dir: Path, arms: Sequence[str], skip_seeds: Sequence[int] = ()) -> dict[str, dict[str, Any]]:
    """Generations of ``arms``, which are the same on every seed, from the first seed file that has them.

    ``skip_seeds``: files that are about to be replaced, whose settings may be other ones.
    """
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(runs_dir.glob("seed_*.json")):
        if path.stem in {f"seed_{int(s)}" for s in skip_seeds}:
            continue
        stored = json.loads(path.read_text(encoding="utf-8")).get("generations", {})
        found.update({a: stored[a] for a in arms if a in stored and a not in found})
    return found


def _extend_cast_with_task(
    cast_mod: ConditionalCASTBaseline,
    task_train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    primary_skills: Sequence[int],
) -> ConditionalCASTBaseline:
    """Append a new cosine-threshold condition vector for task T_t to the O(T) CAST bank; gain, cap and gate stay those of the bank."""
    with torch.no_grad():
        tc: CachedPrefixBatch = task_train_pack["cache"]
        oc: CachedPrefixBatch = off_dorm_pack["cache"]
        z_pos = w_hook.transform(tc.hidden_at_hook[tc.content_mask], dtype=torch.float32)
        z_off = w_hook.transform(oc.hidden_at_hook[oc.content_mask], dtype=torch.float32)
        c_vec = F.normalize(z_pos.mean(dim=0) - z_off.mean(dim=0), p=2, dim=0, eps=1e-12)
        q_off = float(torch.quantile(z_off @ c_vec, CAST_GATE_OFF_QUANTILE).item())
        med_pos = float(torch.median(z_pos @ c_vec).item())
        tau = min(q_off, 0.5 * (float((z_off @ c_vec).mean().item()) + med_pos)) if q_off >= med_pos else q_off

        # Steering atom = normalized sum of primary_skills atoms inside curated SAE span D
        d_raw = atom_bank.decoder_atoms[list(primary_skills)].float().mean(dim=0)
        d_unit = F.normalize(d_raw, p=2, dim=0, eps=1e-12).unsqueeze(0)

        new_basis = torch.cat([cast_mod.atom_basis.detach().cpu(), d_unit], dim=0)
        new_conds = torch.cat([cast_mod.condition_vectors.detach().cpu(), c_vec.unsqueeze(0)], dim=0)
        new_taus = torch.cat([cast_mod.thresholds.detach().cpu(), torch.tensor([tau], dtype=torch.float32)], dim=0)
        return ConditionalCASTBaseline(
            atom_basis=new_basis,
            condition_vectors=new_conds,
            thresholds=new_taus,
            whitening=w_hook,
            gamma_tilde=cast_mod.gamma_tilde,
            rho=float(cast_mod.cap.rho),
            gate_mode=cast_mod.gate_mode,
        )


def _extend_caa_with_task(
    caa_mod: StaticSteeringBaseline,
    task_train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    rho_cal: float,
) -> StaticSteeringBaseline:
    """Append a new DiffMean direction for task T_t to the O(T) Static CAA bank."""
    with torch.no_grad():
        tc: CachedPrefixBatch = task_train_pack["cache"]
        oc: CachedPrefixBatch = off_dorm_pack["cache"]
        h_pos = tc.hidden_at_hook[tc.content_mask].float().mean(dim=0)
        h_off = oc.hidden_at_hook[oc.content_mask].float().mean(dim=0)
        d_new = F.normalize(h_pos - h_off, p=2, dim=0, eps=1e-12).unsqueeze(0)
        new_dirs = torch.cat([caa_mod.directions.detach().cpu(), d_new], dim=0)
        new_mod = StaticSteeringBaseline(new_dirs, rho=rho_cal, cap_mode="smooth", method_name="static_caa")
        if hasattr(caa_mod, "_wiki_dir_cache"):
            setattr(new_mod, "_wiki_dir_cache", dict(getattr(caa_mod, "_wiki_dir_cache")))
        return new_mod


def run_suite_b2_for_seed(
    seed: int,
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    w1: dict[str, Any],
    suite_b2: SuiteB2Stream,
    packs: dict[str, dict[str, Any]],
    q_sae_basis: torch.Tensor,
    gen_spec: dict[str, Any],
    deterministic_gen_cache: dict[str, dict[str, Any]],
    guard: SanityGuardStats,
    *,
    t0_lora_steps: int = 120,
    steps_per_task: int = B2_STEPS_PER_TASK_DEFAULT,
    batch_size: int = 16,
    off_batch_size: int = 4,
    lr_adam: float = 0.005,
    lr_sgd: float = 0.05,
    lr_loreft: float = 0.002,
    lr_lora: float = 0.001,
    lambda_dorm: float = 1.0,
    lambda_off_kl: float = 1.0,
    lambda_olora_orth: float = 0.5,
    gen_max_new_tokens: int = 48,
    only_arms: Sequence[str] | None = None,
    tau_margin: float = 0.10,
    eps_ste_coldstart: float = 0.05,
    lora_rank: int = 4,
    lora_alpha: float = 8.0,
    use_val_early_stop: bool = False,
    val_every: int = VAL_EARLY_STOP_EVERY,
    val_patience: int = VAL_EARLY_STOP_PATIENCE,
    val_stop: dict[str, Any] | None = None,
    rho_mult: float = 1.0,
    do_generate: bool = True,
    dormancy_cell: str = P3B.HEADLINE_DORMANCY_CELL_DEFAULT,
    lr_grid: bool = True,
    lr_grid_mults: Sequence[float] = P3B.LR_GRID_MULTS,
    lr_grid_arms: Sequence[str] = P3B.B2_LR_GRID_ARMS,
    t0_lora_selection: str = P3B.T0_SELECT_VAL,
    lr_lora_t0: float | None = None,
    lora_t0_cache: dict[str, Any] | None = None,
    static_applied_vector: bool = False,
    static_t0_mean_vector: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all 14 (or selected) Suite B2 continual arms across T_0 -> T_1..T_6 + Step-T_6 48-tok generations.

    Stage 2 (defaults reproduce the main run): ``val_stop`` = ``{"every", "patience"}`` selects every trained arm's
    update count per task on that task's ``val`` split with ``ValidationEarlyStopper``; ``rho_mult`` scales the UFR
    graft's radial cap and ``do_generate=False`` skips arm generations (both used by the matched-lift sweep).

    ``t0_lora_selection``: ``"val"`` selects the step of the shared LoRA / O-LoRA T0 start (and its learning rate, when
    the grid is on) on Suite A's ``val`` split, as Suite A does for LoReFT; ``"fixed_budget"`` trains all
    ``t0_lora_steps`` steps (registered). ``lr_lora_t0`` is its base learning rate (default ``lr_lora``).
    ``lora_t0_cache``: filled with that start on the first call and reused on later ones, so the sweep points of a
    seed share the main run's T0.

    ``static_applied_vector``: after T0 ``static_caa`` steers with the vector of the latest task, and with this flag
    WikiText and Integrity-32 are scored with that vector too; without it WikiText is the mean over all vectors of the
    bank and Integrity-32 belongs to the vector of the first skill (registered).

    ``static_t0_mean_vector``: at T0 ``static_caa`` steers every prompt with the mean of the eight skill vectors, as in the
    Gemma-3 script; by default each prompt gets the vector of its own skill (registered), which no later step does, so
    that the T0 lift, the backward transfer and the forgetting KL of this arm contain the change of the vector.
    """
    t_b2 = time.perf_counter()
    b2_cell = P3B.require_headline_cell(dormancy_cell, purpose="Suite B2")  # decision 10: B2 runs the headline cell only
    arms_to_run = tuple(only_arms) if only_arms is not None else B2_ALL_ARMS
    print(
        f"  [seed={seed}][Suite B2] {len(arms_to_run)} arms x 6 sequential tasks (steps={steps_per_task}, LoRA T0={t0_lora_steps})...",
        flush=True,
    )

    hp = w1["hyperparams"]
    # Ordered evaluation packs for t = 0..6 (index 0 = T_0 Suite A test, indices 1..6 = T_1..T_6 test)
    eval_packs_0_to_6: list[dict[str, Any]] = [packs["a_test"]] + [packs[f"t{i}_test"] for i in range(1, 7)]
    train_packs_1_to_6: list[dict[str, Any]] = [packs[f"t{i}_train"] for i in range(1, 7)]
    task_ids_0_to_6: list[str] = ["T0_suite_a"] + [t.task_id for t in suite_b2.tasks]

    arm_outputs: dict[str, dict[str, Any]] = {}
    seed_gens: dict[str, dict[str, Any]] = {}
    # Exact bitwise-identical T_0 evaluation cache shared across twin arms (ufr_sgd/adam/dense_ufr_x, lora/olora)
    b2_t0_eval_cache: dict[str, dict[str, Any]] = {}
    base_svds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # factors of the frozen weights, the same at every audit

    # Generate ungrafted base once across all seeds
    if "base" in deterministic_gen_cache:
        seed_gens["base"] = deterministic_gen_cache["base"]
    else:
        base_gen = _generate_48tok_b2_arm(runner, gen_spec, "base", None, max_new_tokens=gen_max_new_tokens)
        deterministic_gen_cache["base"] = base_gen
        seed_gens["base"] = base_gen

    def _s2_stopper(t_step: int, params: Any, apply: Callable[[CachedPrefixBatch, dict[str, Any]], torch.Tensor]) -> ValidationEarlyStopper | None:
        """Stage 2: one selector per (arm, task) on the task's own ``val`` split (never test)."""
        vp = packs.get(f"t{t_step}_val")
        if not val_stop or vp is None:
            return None

        def _fn() -> float:
            vc: CachedPrefixBatch = vp["cache"]
            lg = guarded_val_logits(runner, guard, apply(vc, vp), vp, label=f"val_t{t_step}")
            return float(compute_continuation_metrics(vp["base_logits"], lg, vp["target_ids"], vp["pred_valid"])["mean_logprob_lift"])

        return ValidationEarlyStopper(params, _fn, every=int(val_stop["every"]), patience=val_stop.get("patience"), budget=int(steps_per_task))

    def _grid_stopper(t_step: int, params: Any, apply: Callable[[CachedPrefixBatch, dict[str, Any]], torch.Tensor]) -> ValidationEarlyStopper:
        """Baseline tuning: the same val-split selector, with the stage 2 cadence when set, else every 5 / patience 3."""
        cfg_vs = val_stop or {"every": VAL_EARLY_STOP_EVERY, "patience": VAL_EARLY_STOP_PATIENCE}
        vp = packs["a_val" if t_step == 0 else f"t{t_step}_val"]  # T0 is Suite A
        budget = t0_lora_steps if t_step == 0 else steps_per_task

        def _fn() -> float:
            vc: CachedPrefixBatch = vp["cache"]
            lg = guarded_val_logits(runner, guard, apply(vc, vp), vp, label=f"val_t{t_step}")
            return float(compute_continuation_metrics(vp["base_logits"], lg, vp["target_ids"], vp["pred_valid"])["mean_logprob_lift"])

        return ValidationEarlyStopper(list(params), _fn, every=int(cfg_vs["every"]), patience=cfg_vs.get("patience"), budget=int(budget))

    def _train_task(
        arm_name: str,
        t_step: int,
        base_lr: float,
        params_fn: Callable[[], Any],
        apply: Callable[[CachedPrefixBatch, dict[str, Any]], torch.Tensor],
        train_fn: Callable[[float, ValidationEarlyStopper | None], dict[str, Any]],
    ) -> dict[str, Any]:
        """One task of one arm: the three-point lr grid on ``val`` for the tuned baselines, else one run."""
        if lr_grid and arm_name in tuple(lr_grid_arms):
            def _cand(lr_c: float) -> tuple[dict[str, Any], float]:
                info_c = train_fn(lr_c, _grid_stopper(t_step, params_fn(), apply))
                return info_c, P3B.val_selection_score(info_c["val_early_stop"])

            return P3B.run_lr_grid(list(params_fn()), float(base_lr), _cand, mults=tuple(lr_grid_mults))
        return train_fn(float(base_lr), _s2_stopper(t_step, params_fn(), apply))

    def _train_lora_t0() -> dict[str, Any]:
        """T_0 (Suite A) start shared by LoRA and O-LoRA: weight snapshot and training record."""
        print(f"    [seed={seed}] Running T_0 Suite A pre-adaptation for LoRA/O-LoRA (at most {t0_lora_steps} steps, selection={t0_lora_selection})...", flush=True)
        lora_tmp = ContinualTailLoRA(
            runner, rank=int(lora_rank), alpha=float(lora_alpha), target_keywords=("q_proj", "v_proj"), seed=seed
        )

        lr_t0 = float(lr_lora if lr_lora_t0 is None else lr_lora_t0)

        def _tr_t0(lr_x: float, st_x: ValidationEarlyStopper | None) -> dict[str, Any]:
            return train_tail_lora_task(
                lora_tmp,
                runner,
                packs["a_train"],
                packs["off_dorm"],
                lr=lr_x,
                steps=t0_lora_steps,
                batch_size=batch_size,
                off_batch_size=off_batch_size,
                lambda_off_kl=lambda_off_kl,
                seed=seed + 901,
                stage2_stopper=st_x,
                guard=guard,
            )

        def _hook(vc: CachedPrefixBatch, vp: dict[str, Any]) -> torch.Tensor:
            return vc.hidden_at_hook

        lora_tmp.attach()
        try:
            if t0_lora_selection == P3B.T0_SELECT_FIXED:
                info = _tr_t0(lr_t0, None)
            elif lr_grid and "continual_lora_qv" in tuple(lr_grid_arms):
                info = _train_task("continual_lora_qv", 0, lr_t0, lora_tmp.parameters, _hook, _tr_t0)
            else:
                info = _tr_t0(lr_t0, _grid_stopper(0, lora_tmp.parameters(), _hook))
            guard.record_skipped_steps(int(info["skipped_steps"]), info["skipped_reasons"])
            snap = _snapshot_lora_weights(lora_tmp)
            n_params = int(lora_tmp.num_trainable_parameters())
        finally:
            lora_tmp.detach()
        info["selection"] = str(t0_lora_selection)
        sel = info["val_early_stop"]
        print(
            f"    [seed={seed}] LoRA/O-LoRA T_0 warm-start done ({info['wall_time_s']:.1f}s): "
            f"CE {info['init_ce']:.3f}->{info['final_ce']:.3f} (params={n_params}), kept step {sel['chosen_step']}, "
            f"val lift {_fmt_opt(sel.get('best_val_score'), '+.4f')}",
            flush=True,
        )
        return {"snap": snap, "info": info}

    lora_t0: dict[str, Any] = lora_t0_cache if lora_t0_cache is not None else {}
    if not lora_t0 and any(a in ("continual_lora_qv", "continual_olora_qv") for a in arms_to_run):
        lora_t0.update(_train_lora_t0())

    def _run_one_continual_arm(arm_name: str) -> dict[str, Any]:
        t_arm = time.perf_counter()
        is_tail_lora = arm_name in ("continual_lora_qv", "continual_olora_qv")
        is_loreft = arm_name in ("loreft_r1", "loreft_r4")
        is_sae_span = arm_name in (
            "ufr_efe_graft_sgd",
            "ufr_efe_graft_adam",
            "dense_ufr_x_sgd",
            "dense_ufr_x_adam",
            "random_sparse_mask",
            "dense_mlp_1216",
            "dense_mlp_9220",
            "direct_goal_neat",
        )
        is_bounded_span = is_sae_span or (arm_name in ("conditional_cast", "static_caa"))

        model_obj: nn.Module | None = None
        lora_obj: ContinualTailLoRA | None = None
        active_params = 0

        if arm_name in ("ufr_efe_graft_sgd", "ufr_efe_graft_adam"):
            model_obj = _clone_graft_fresh("sparse_dag_ufr", w1, atom_bank, w_hook)
            model_obj.cap.rho = float(model_obj.cap.rho) * float(rho_mult)  # stage 2 Pareto sweep; 1.0 in the main run
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name in ("dense_ufr_x_sgd", "dense_ufr_x_adam"):
            model_obj = _clone_graft_fresh("dense_ufr_x", w1, atom_bank, w_hook)
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name == "random_sparse_mask":
            model_obj = _clone_graft_fresh("random_sparse_mask", w1, atom_bank, w_hook)
            assert isinstance(model_obj, RandomSparseMaskControl)
            active_params = int(model_obj.num_active_parameters())
        elif arm_name == "dense_mlp_1216":
            model_obj = _clone_graft_fresh("dense_mlp_1216", w1, atom_bank, w_hook)
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name == "dense_mlp_9220":
            model_obj = _clone_graft_fresh("dense_mlp_9220", w1, atom_bank, w_hook)
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name == "direct_goal_neat":
            model_obj = _clone_graft_fresh("direct_goal_neat", w1, atom_bank, w_hook)
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name == "loreft_r1":
            model_obj = copy.deepcopy(w1["loreft_r1"])
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name == "loreft_r4":
            model_obj = copy.deepcopy(w1["loreft_r4"])
            active_params = int(model_obj.num_trainable_parameters())
        elif arm_name == "conditional_cast":
            model_obj = copy.deepcopy(w1["conditional_cast"])
            active_params = int(model_obj.condition_vectors.numel() + model_obj.thresholds.numel())
        elif arm_name == "static_caa":
            model_obj = copy.deepcopy(w1["static_caa"])
            active_params = int(model_obj.directions.numel())
        elif arm_name == NO_ADAPTER_ARM:
            model_obj = FrozenBaseAdapter()
            active_params = 0
        elif arm_name == "continual_lora_qv":
            lora_obj = ContinualTailLoRA(
                runner, rank=int(lora_rank), alpha=float(lora_alpha), target_keywords=("q_proj", "v_proj"), seed=seed
            )
        elif arm_name == "continual_olora_qv":
            lora_obj = ContinualOLoRA(
                runner,
                rank=int(lora_rank),
                alpha=float(lora_alpha),
                lambda_orth=lambda_olora_orth,
                target_keywords=("q_proj", "v_proj"),
                seed=seed,
            )
        else:
            raise ValueError(f"Unknown B2 arm {arm_name!r}")

        # Matrices indexed [t][i] for t = 0..6, i = 0..t
        top1_mat: list[list[float]] = []
        top5_mat: list[list[float]] = []
        lift_mat: list[list[float]] = []
        kl_mat: list[list[float]] = []
        # Reference logits p^{(i)} captured right after completing step i (freed at end of arm!)
        ref_logits_after_i: dict[int, torch.Tensor] = {}
        step_logs: list[dict[str, Any]] = []

        try:
            # Exception-safe LoRA / O-LoRA attachment strictly INSIDE try...finally (LG-15!)
            if lora_obj is not None:
                lora_obj.attach()
                _load_lora_weights(lora_obj, lora_t0["snap"])
                if isinstance(lora_obj, ContinualOLoRA):
                    lora_obj.record_task_subspace()
                active_params = int(lora_obj.num_trainable_parameters())
            for t_step in range(7):
                train_meta: dict[str, Any] = {}
                if t_step > 0:
                    task_spec = suite_b2.tasks[t_step - 1]
                    tr_pack = train_packs_1_to_6[t_step - 1]
                    if is_sae_span:
                        assert isinstance(model_obj, SAESpanResidualGraft)
                        opt_k = "sgd" if arm_name.endswith("_sgd") else "adam"
                        lr_u = lr_sgd if opt_k == "sgd" else lr_adam
                        _mo = model_obj

                        def _tr_span(lr_x: float, st_x: ValidationEarlyStopper | None, _m: Any = _mo, _o: str = opt_k, _ts: Any = task_spec, _tp: Any = tr_pack, _t: int = t_step) -> dict[str, Any]:
                            return train_sae_span_task(
                                _m,
                                runner,
                                _tp,
                                packs["off_dorm"],
                                cell=b2_cell,
                                primary_skills=_ts.primary_skills,
                                optimizer_kind=_o,
                                lr=lr_x,
                                steps=steps_per_task,
                                batch_size=batch_size,
                                lambda_dorm=lambda_dorm,
                                tau_margin=float(tau_margin),
                                eps_ste_coldstart=float(eps_ste_coldstart),
                                seed=seed + 300 * _t,
                                grad_clip_norm=2.0,
                                stage2_stopper=st_x,
                            )

                        train_meta = _train_task(
                            arm_name, t_step, lr_u, _mo.parameters,
                            lambda vc, vp, _m=_mo: _m(vc.hidden_at_hook, vc.content_mask, u_coords=vp["u_coords"], h_norm=vc.h_norm),
                            _tr_span,
                        )
                    elif is_loreft:
                        assert isinstance(model_obj, LoReFTAdapter)
                        _mo = model_obj

                        def _tr_loreft(lr_x: float, st_x: ValidationEarlyStopper | None, _m: Any = _mo, _tp: Any = tr_pack, _t: int = t_step) -> dict[str, Any]:
                            return train_loreft_task(
                                _m,
                                runner,
                                _tp,
                                packs["off_dorm"],
                                lr=lr_x,
                                steps=steps_per_task,
                                batch_size=batch_size,
                                off_batch_size=off_batch_size,
                                lambda_off_kl=lambda_off_kl,
                                seed=seed + 300 * _t,
                                val_pack=(packs.get(f"t{_t}_val") if use_val_early_stop else None),
                                val_every=val_every,
                                val_patience=val_patience,
                                stage2_stopper=st_x,
                                guard=guard,
                            )

                        train_meta = _train_task(
                            arm_name, t_step, lr_loreft, _mo.parameters,
                            lambda vc, vp, _m=_mo: _m(vc.hidden_at_hook, vc.content_mask), _tr_loreft,
                        )
                    elif is_tail_lora:
                        assert lora_obj is not None
                        _lo = lora_obj

                        def _tr_lora(lr_x: float, st_x: ValidationEarlyStopper | None, _l: Any = _lo, _tp: Any = tr_pack, _t: int = t_step) -> dict[str, Any]:
                            return train_tail_lora_task(
                                _l,
                                runner,
                                _tp,
                                packs["off_dorm"],
                                lr=lr_x,
                                steps=steps_per_task,
                                batch_size=batch_size,
                                off_batch_size=off_batch_size,
                                lambda_off_kl=lambda_off_kl,
                                seed=seed + 300 * _t,
                                val_pack=(packs.get(f"t{_t}_val") if use_val_early_stop else None),
                                val_every=val_every,
                                val_patience=val_patience,
                                stage2_stopper=st_x,
                                guard=guard,
                            )

                        train_meta = _train_task(arm_name, t_step, lr_lora, _lo.parameters, lambda vc, vp: vc.hidden_at_hook, _tr_lora)
                        if isinstance(lora_obj, ContinualOLoRA):
                            lora_obj.record_task_subspace()
                    elif arm_name == "conditional_cast":
                        assert isinstance(model_obj, ConditionalCASTBaseline)
                        model_obj = _extend_cast_with_task(
                            model_obj,
                            tr_pack,
                            packs["off_dorm"],
                            atom_bank,
                            w_hook,
                            task_spec.primary_skills,
                        )
                        active_params = int(model_obj.condition_vectors.numel() + model_obj.thresholds.numel())
                    elif arm_name == "static_caa":
                        assert isinstance(model_obj, StaticSteeringBaseline)
                        model_obj = _extend_caa_with_task(model_obj, tr_pack, packs["off_dorm"], hp["rho_cal"])
                        active_params = int(model_obj.directions.numel())

                if train_meta:
                    guard.record_skipped_steps(int(train_meta.get("skipped_steps", 0)), train_meta.get("skipped_reasons"))

                # Evaluate tasks i = 0 .. t_step (reusing bitwise-identical T_0 eval across twin arms!)
                t0_family_key: str | None = None
                if t_step == 0:
                    if arm_name in ("ufr_efe_graft_sgd", "ufr_efe_graft_adam", "dense_ufr_x_sgd", "dense_ufr_x_adam"):
                        t0_family_key = "ufr_efe_t0"
                    elif arm_name in ("continual_lora_qv", "continual_olora_qv"):
                        t0_family_key = "lora_qv_t0"

                row_top1: list[float] = []
                row_top5: list[float] = []
                row_lift: list[float] = []
                row_kl: list[float] = []
                cur_eval_summary: dict[str, float] = {}
                cur_orth_leak: float | None = None
                cur_orth_leak_real: float | None = None
                cur_orth_leak_design: float | None = None
                cur_orth_status = "not_measured"

                if t_step == 0 and t0_family_key is not None and t0_family_key in b2_t0_eval_cache:
                    c0 = b2_t0_eval_cache[t0_family_key]
                    ref_logits_after_i[0] = c0["logits_0"].clone()
                    cur_eval_summary = dict(c0["cur_eval_summary"])
                    cur_orth_leak = _opt_float(c0["cur_orth_leak"])
                    cur_orth_leak_real = _opt_float(c0["cur_orth_leak_real"])
                    cur_orth_leak_design = _opt_float(c0.get("cur_orth_leak_design"))
                    cur_orth_status = str(c0["cur_orth_status"])
                    row_top1.append(float(c0["top1_0"]))
                    row_top5.append(float(c0["top5_0"]))
                    row_lift.append(float(c0["lift_0"]))
                    row_kl.append(0.0)
                    ev_wiki = dict(c0["ev_wiki"])
                    ev_int = dict(c0["ev_int"])
                    intruder_frac = _opt_float(c0["intruder_frac"])
                    mean_topk_cos = _opt_float(c0["mean_topk_cos"])
                    rel_frob_delta = _opt_float(c0["rel_frob_delta"])
                    intruder_status = str(c0["intruder_status"])
                else:
                    eval_obj = model_obj
                    if static_t0_mean_vector and t_step == 0 and isinstance(model_obj, StaticSteeringBaseline):
                        eval_obj = StaticSteeringBaseline(model_obj.directions.mean(dim=0), rho=hp["rho_cal"], cap_mode="smooth", method_name="static_caa")
                    for i_task in range(t_step + 1):
                        epack = eval_packs_0_to_6[i_task]
                        # Non-oracle continual CAA (reconciled with Gemma-3 ContinualStaticCAA — LG-14!)
                        static_ov = (int(model_obj.directions.shape[0]) - 1) if (arm_name == "static_caa" and t_step > 0 and isinstance(model_obj, StaticSteeringBaseline)) else None
                        ev_i = eval_pair_pack_guarded(
                            runner,
                            epack,
                            eval_obj,
                            guard,
                            is_bounded_span=is_bounded_span,
                            is_tail_weight_adapter=is_tail_lora,
                            static_skill_override=static_ov,
                            ref_prev_logits=ref_logits_after_i.get(i_task),
                            q_sae_basis=(q_sae_basis if i_task == 0 else None),
                            chunk_size=32,
                            label=f"b2_{arm_name}_s{t_step}_t{i_task}",
                            force_consensus=(i_task == t_step),
                        )
                        if i_task == t_step:
                            ref_logits_after_i[i_task] = ev_i["logits"].detach().clone()
                            cur_eval_summary = {
                                "current_lift": float(ev_i["mean_logprob_lift"]),
                                "current_top1_acc": float(ev_i["top1_acc"]),
                                "current_top5_acc": float(ev_i["top5_acc"]),
                                "current_ppl_ratio": float(ev_i["ppl_ratio"]),
                                "current_edit_success_rate": float(ev_i["steering_win_rate"]),
                                "current_anti_steering_rate": float(ev_i["anti_steering_rate"]),
                            }
                        if i_task == 0:
                            cur_orth_leak = _opt_float(ev_i["sae_span_orth_leak"])
                            cur_orth_leak_real = _opt_float(ev_i["sae_span_orth_leak_bf16_realized"])
                            cur_orth_leak_design = _opt_float(ev_i["sae_span_orth_leak_fp32_design"])
                            cur_orth_status = str(ev_i["orth_leak_status"])

                        row_top1.append(float(ev_i["top1_acc"]))
                        row_top5.append(float(ev_i["top5_acc"]))
                        row_lift.append(float(ev_i["mean_logprob_lift"]))
                        row_kl.append(float(ev_i.get("forgetting_kl", 0.0)))

                    static_side: int | None = None
                    if static_applied_vector and t_step > 0 and isinstance(model_obj, StaticSteeringBaseline):
                        static_side = int(model_obj.directions.shape[0]) - 1  # the vector of the latest task
                    if eval_obj is not model_obj:
                        static_side = 0  # the one mean vector
                    ev_wiki = eval_off_wikitext_guarded(
                        runner,
                        packs["off_wiki"],
                        eval_obj,
                        guard,
                        is_bounded_span=is_bounded_span,
                        is_tail_weight_adapter=is_tail_lora,
                        static_num_active=(8 + t_step if arm_name == "static_caa" else None),
                        static_skill_override=static_side,
                        chunk_size=32,
                        label=f"b2_{arm_name}_s{t_step}_wiki",
                    )
                    ev_int = eval_integrity_32_guarded(
                        runner,
                        packs["integrity"],
                        eval_obj,
                        guard,
                        is_bounded_span=is_bounded_span,
                        is_tail_weight_adapter=is_tail_lora,
                        static_skill_override=((static_side or 0) if arm_name == "static_caa" else None),
                        label=f"b2_{arm_name}_s{t_step}_int32",
                    )

                    if is_tail_lora and lora_obj is not None:
                        svd_diag = audit_lora_intruder_dims(lora_obj, full_all_layers=True, base_svds=base_svds)  # row B18: every layer, every step
                        intruder_frac = float(svd_diag["intruder_frac"])
                        mean_topk_cos = float(svd_diag["mean_top_k_cos"])
                        rel_frob_delta = float(svd_diag["rel_frobenius_delta"])
                    elif is_loreft and isinstance(model_obj, LoReFTAdapter):
                        d_eff = model_obj.effective_delta_matrix()
                        # G8: intruder-dim SVD is defined on weight deltas; LoReFT edits activations -> not measured
                        intruder_frac = None
                        mean_topk_cos = None
                        intruder_status = "not_measured_activation_space_adapter"
                        rel_frob_delta = float(d_eff.norm().item() / math.sqrt(float(runner.d_model)))
                    else:
                        intruder_frac = None
                        mean_topk_cos = None
                        rel_frob_delta = None
                        intruder_status = "not_applicable_no_weight_delta"
                    if is_tail_lora and lora_obj is not None:
                        intruder_status = "measured_svd_on_adapted_tail_weights"

                    if t_step == 0 and t0_family_key is not None:
                        b2_t0_eval_cache[t0_family_key] = {
                            "logits_0": ref_logits_after_i[0].detach().clone(),
                            "cur_eval_summary": dict(cur_eval_summary),
                            "cur_orth_leak": _opt_float(cur_orth_leak),
                            "cur_orth_leak_real": _opt_float(cur_orth_leak_real),
                            "cur_orth_leak_design": _opt_float(cur_orth_leak_design),
                            "cur_orth_status": str(cur_orth_status),
                            "top1_0": float(row_top1[0]),
                            "top5_0": float(row_top5[0]),
                            "lift_0": float(row_lift[0]),
                            "ev_wiki": dict(ev_wiki),
                            "ev_int": dict(ev_int),
                            "intruder_frac": _opt_float(intruder_frac),
                            "mean_topk_cos": _opt_float(mean_topk_cos),
                            "rel_frob_delta": _opt_float(rel_frob_delta),
                            "intruder_status": str(intruder_status),
                        }

                top1_mat.append(row_top1)
                top5_mat.append(row_top5)
                lift_mat.append(row_lift)
                kl_mat.append(row_kl)

                # Compute running BWT across T_0..T_{t-1} and strictly across T_1..T_{t-1}
                bwt_t0_top1 = (
                    float(sum(top1_mat[t_step][i] - top1_mat[i][i] for i in range(t_step)) / t_step)
                    if t_step > 0
                    else 0.0
                )
                bwt_t0_top5 = (
                    float(sum(top5_mat[t_step][i] - top5_mat[i][i] for i in range(t_step)) / t_step)
                    if t_step > 0
                    else 0.0
                )
                bwt_t0_lift = (
                    float(sum(lift_mat[t_step][i] - lift_mat[i][i] for i in range(t_step)) / t_step)
                    if t_step > 0
                    else 0.0
                )
                mean_fkl_t0 = (
                    float(sum(kl_mat[t_step][i] for i in range(t_step)) / t_step)
                    if t_step > 0
                    else 0.0
                )
                if t_step >= 2:
                    bwt_t1_top1 = float(sum(top1_mat[t_step][i] - top1_mat[i][i] for i in range(1, t_step)) / (t_step - 1))
                    bwt_t1_lift = float(sum(lift_mat[t_step][i] - lift_mat[i][i] for i in range(1, t_step)) / (t_step - 1))
                    mean_fkl_t1 = float(sum(kl_mat[t_step][i] for i in range(1, t_step)) / (t_step - 1))
                else:
                    bwt_t1_top1, bwt_t1_lift, mean_fkl_t1 = 0.0, 0.0, 0.0

                step_logs.append(
                    {
                        "step": int(t_step),
                        "task_id": task_ids_0_to_6[t_step],
                        "active_params": int(active_params),
                        **cur_eval_summary,
                        "bwt_top1_incl_t0": bwt_t0_top1,
                        "bwt_top5_incl_t0": bwt_t0_top5,
                        "bwt_lift_incl_t0": bwt_t0_lift,
                        "bwt_top1_t1_only": bwt_t1_top1,
                        "bwt_lift_t1_only": bwt_t1_lift,
                        "cum_forgetting_kl_incl_t0": mean_fkl_t0,
                        "cum_forgetting_kl_t1_only": mean_fkl_t1,
                        "t0_forgetting_kl": float(kl_mat[t_step][0]) if t_step > 0 else 0.0,
                        **ev_wiki,
                        **ev_int,
                        "sae_span_orth_leak": cur_orth_leak,
                        "sae_span_orth_leak_bf16_realized": cur_orth_leak_real,
                        "orth_leak_status": cur_orth_status,
                        "intruder_dim_frac": intruder_frac,
                        "intruder_mean_top_k_cos": mean_topk_cos,
                        "intruder_status": intruder_status,
                        "rel_frobenius_delta": rel_frob_delta,
                        "train_ce_drop": float(train_meta.get("ce_drop", 0.0)),
                        "train_skipped_steps": int(train_meta.get("skipped_steps", 0)),
                        "val_early_stop": dict(train_meta.get("val_early_stop", {"enabled": False})),
                        "coldstart_ste_used": bool(train_meta.get("coldstart_ste_used", False)),
                        "lr_grid": train_meta.get("lr_grid"),
                        "dormancy_margin": train_meta.get("dormancy_margin"),
                        "sae_span_orth_leak_fp32_design": cur_orth_leak_design,
                    }
                )

            # At final Step T_6: run 48-token KV-cached generations for headline audit arms!
            if do_generate and arm_name in B2_GEN_AUDIT_ARMS:
                if arm_name == "conditional_cast" and "conditional_cast" in deterministic_gen_cache:
                    seed_gens[arm_name] = deterministic_gen_cache["conditional_cast"]
                else:
                    g_out = _generate_48tok_b2_arm(
                        runner,
                        gen_spec,
                        arm_name,
                        model_obj,
                        is_tail_weight_adapter=is_tail_lora,
                        max_new_tokens=gen_max_new_tokens,
                    )
                    seed_gens[arm_name] = g_out
                    if arm_name == "conditional_cast":
                        deterministic_gen_cache["conditional_cast"] = g_out
        finally:
            if lora_obj is not None:
                lora_obj.detach()
            ref_logits_after_i.clear()

        # Compute final summary scalars cleanly via compute_bwt_and_forgetting
        bwt_top1_all = compute_bwt_and_forgetting(top1_mat, kl_mat)
        bwt_top5_all = compute_bwt_and_forgetting(top5_mat, kl_mat)
        bwt_lift_all = compute_bwt_and_forgetting(lift_mat, kl_mat)

        # Strictly T_1..T_6 submatrices (6x6)
        top1_t16 = [[top1_mat[r][c] for c in range(1, r + 1)] for r in range(1, 7)]
        top5_t16 = [[top5_mat[r][c] for c in range(1, r + 1)] for r in range(1, 7)]
        lift_t16 = [[lift_mat[r][c] for c in range(1, r + 1)] for r in range(1, 7)]
        kl_t16 = [[kl_mat[r][c] for c in range(1, r + 1)] for r in range(1, 7)]
        bwt_top1_t16 = compute_bwt_and_forgetting(top1_t16, kl_t16)
        bwt_lift_t16 = compute_bwt_and_forgetting(lift_t16, kl_t16)

        mean_cur_top1_t16 = float(sum(step_logs[t]["current_top1_acc"] for t in range(1, 7)) / 6.0)
        mean_cur_top5_t16 = float(sum(step_logs[t]["current_top5_acc"] for t in range(1, 7)) / 6.0)
        mean_cur_lift_t16 = float(sum(step_logs[t]["current_lift"] for t in range(1, 7)) / 6.0)
        mean_cur_succ_t16 = float(sum(step_logs[t]["current_edit_success_rate"] for t in range(1, 7)) / 6.0)
        max_wiki_ppl_t16 = float(max(step_logs[t]["wikitext_ppl_ratio"] for t in range(1, 7)))
        max_wiki_kl_t16 = float(max(step_logs[t]["wikitext_kl"] for t in range(1, 7)))

        s6 = step_logs[6]
        s5 = step_logs[5]
        base_floor_top1_t16 = float(
            sum(float(packs[f"t{i}_test"]["base_metrics"]["base_top1_acc"]) for i in range(1, 7)) / 6.0
        )
        val_infos = [sl.get("val_early_stop") or {} for sl in step_logs[1:]]
        if is_tail_lora:
            val_infos.append(lora_t0["info"].get("val_early_stop") or {})
        summary_s = {
            "arm_name": arm_name,
            "active_params": int(active_params),
            "mean_current_top1_t1_t6": mean_cur_top1_t16,
            "mean_current_top5_t1_t6": mean_cur_top5_t16,
            "mean_current_lift_t1_t6": mean_cur_lift_t16,
            "mean_current_success_t1_t6": mean_cur_succ_t16,
            "t5_overlap_lift": float(s5["current_lift"]),
            "t5_overlap_top1": float(s5["current_top1_acc"]),
            "final_avg_top1_t0_t6": float(bwt_top1_all["final_avg_acc"]),
            "final_avg_top1_t1_t6": float(bwt_top1_t16["final_avg_acc"]),
            "final_avg_top5_t0_t6": float(bwt_top5_all["final_avg_acc"]),
            "final_avg_lift_t0_t6": float(bwt_lift_all["final_avg_acc"]),
            "final_avg_lift_t1_t6": float(bwt_lift_t16["final_avg_acc"]),
            "final_bwt_top1_incl_t0": float(bwt_top1_all["final_bwt"]),
            "final_bwt_top5_incl_t0": float(bwt_top5_all["final_bwt"]),
            "final_bwt_lift_incl_t0": float(bwt_lift_all["final_bwt"]),
            "final_bwt_top1_t1_t6": float(bwt_top1_t16["final_bwt"]),
            "final_bwt_lift_t1_t6": float(bwt_lift_t16["final_bwt"]),
            "final_cum_forgetting_kl_incl_t0": float(bwt_top1_all["final_kl_forget"]),
            "final_cum_forgetting_kl_t1_t6": float(bwt_top1_t16["final_kl_forget"]),
            "final_t0_forgetting_kl": float(s6["t0_forgetting_kl"]),
            "t0_lift": float(lift_mat[0][0]),
            "t0_final_lift": float(lift_mat[6][0]),
            "final_wikitext_kl": float(s6["wikitext_kl"]),
            "max_wikitext_kl_t1_t6": max_wiki_kl_t16,
            "final_wikitext_ppl_ratio": float(s6["wikitext_ppl_ratio"]),
            "max_wikitext_ppl_ratio_t1_t6": max_wiki_ppl_t16,
            "final_wikitext_exact_zero_frac": float(s6["wikitext_exact_zero_frac"]),
            "final_integrity_acc": float(s6["integrity_overall_acc"]),
            "final_integrity_delta_vs_base": float(s6["integrity_delta_vs_base"]),
            "final_sae_span_orth_leak": _opt_float(s6["sae_span_orth_leak"]),
            "final_sae_span_orth_leak_bf16_realized": _opt_float(s6["sae_span_orth_leak_bf16_realized"]),
            "final_sae_span_orth_leak_fp32_design": _opt_float(s6.get("sae_span_orth_leak_fp32_design")),
            "final_intruder_dim_frac": _opt_float(s6["intruder_dim_frac"]),
            "final_intruder_mean_top_k_cos": _opt_float(s6["intruder_mean_top_k_cos"]),
            # G3: forgetting per nat of lift (None without a positive lift; in no table, it grows with the gain), and the unedited-base floor
            "forget_kl_per_nat_lift": float(bwt_top1_all["final_kl_forget"]) / float(mean_cur_lift_t16) if mean_cur_lift_t16 > 0.0 else None,
            "base_floor_top1_t1_t6": float(base_floor_top1_t16),
            "base_floor_lift_t1_t6": 0.0,  # lift is measured vs the frozen base, so the base floor is 0 by definition
            "current_top1_above_base_floor": float(mean_cur_top1_t16 - base_floor_top1_t16),
            "total_train_skipped_steps": float(sum(int(sl.get("train_skipped_steps", 0)) for sl in step_logs)),
            "val_early_stop_mean_chosen_step": (
                float(
                    sum(float(sl["val_early_stop"]["chosen_step"]) for sl in step_logs[1:])
                    / max(1, len(step_logs) - 1)
                )
                if all(bool(sl.get("val_early_stop", {}).get("enabled", False)) for sl in step_logs[1:])
                else None
            ),
            "wall_time_s": float(time.perf_counter() - t_arm),
        }
        print(
            f"    [B2 {arm_name:<20s}] CurTop1={mean_cur_top1_t16:.3f} CurLift={mean_cur_lift_t16:+.4f} | "
            f"BWT1={summary_s['final_bwt_top1_incl_t0']:+.4f} ForgKL={summary_s['final_cum_forgetting_kl_incl_t0']:.5f} | "
            f"WikiKL={summary_s['final_wikitext_kl']:.5f} maxPPL={max_wiki_ppl_t16:.4f}x | "
            f"Int={summary_s['final_integrity_acc']:.3f} OrthLeak={_fmt_opt(summary_s['final_sae_span_orth_leak'])} "
            f"(bf16-real {_fmt_opt(summary_s['final_sae_span_orth_leak_bf16_realized'])}) "
            f"Intr={_fmt_opt(summary_s['final_intruder_dim_frac'], '.2f')} "
            f"FgtKL/lift={_fmt_opt(summary_s['forget_kl_per_nat_lift'], '.4f')} skip={int(summary_s['total_train_skipped_steps'])} "
            f"({summary_s['wall_time_s']:.1f}s)",
            flush=True,
        )
        canonical = P3B.canonical_b2_arm_summary(
            cur_top1_t1_t6=mean_cur_top1_t16,
            cur_lift_t1_t6=mean_cur_lift_t16,
            bwt_top1_incl_t0=float(bwt_top1_all["final_bwt"]),
            bwt_lift_incl_t0=float(bwt_lift_all["final_bwt"]),
            forget_kl_incl_t0=float(bwt_top1_all["final_kl_forget"]),
            wiki_kl_per_step=[float(sl["wikitext_kl"]) for sl in step_logs],
            wiki_ppl_per_step=[float(sl["wikitext_ppl_ratio"]) for sl in step_logs],
            integrity_delta_per_step=[float(sl["integrity_delta_vs_base"]) for sl in step_logs],
            orth_leak_bf16_realized_t6=_opt_float(s6["sae_span_orth_leak_bf16_realized"]),
            orth_leak_fp32_design_t6=_opt_float(s6.get("sae_span_orth_leak_fp32_design")),
        )
        return {
            "summary": summary_s,
            "canonical": canonical,
            "lr_grid_selections": [sl.get("lr_grid") for sl in step_logs[1:]],
            "measurement_status": {
                "sae_span_orth_leak": str(s6["orth_leak_status"]),
                "intruder_dim": str(s6["intruder_status"]),
                "val_early_stop_used": bool(use_val_early_stop and (is_loreft or is_tail_lora)),
                **({"static_side_effects": "applied_vector"} if arm_name == "static_caa" and static_applied_vector else {}),
                **({"static_t0": "mean_vector"} if arm_name == "static_caa" and static_t0_mean_vector else {}),
                **({"cast_gain": float(model_obj.gamma_tilde), "graft_gain": float(w1["hyperparams"]["gamma_tilde"])} if isinstance(model_obj, ConditionalCASTBaseline) else {}),
                # output head of the validation scores this arm was selected on
                **({"val_head": "float32" if guard.eval_fp32_lm_head else "bfloat16"} if any(v.get("enabled") for v in val_infos) else {}),
            },
            "steps": step_logs,
            "matrices": {
                "top1": top1_mat,
                "top5": top5_mat,
                "lift": lift_mat,
                "forgetting_kl": kl_mat,
            },
        }

    for arm in arms_to_run:
        arm_outputs[arm] = _run_one_continual_arm(arm)
        gc.collect()

    return (
        {
            "lora_t0_warmstart": lora_t0.get("info", {}),
            "b2_dormancy_cell": b2_cell.name,
            "lr_grid": P3B.lr_grid_record(lr_grid, lr_grid_mults, lr_grid_arms),
            "arms": arm_outputs,
            "wall_time_s": float(time.perf_counter() - t_b2),
        },
        seed_gens,
    )


# ---------------------------------------------------------------------------
# Step-T_6 Cross-Family Unseen 48-Token Generation Audit (Pythia-160M & GPT-2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _score_causal_nll_per_text(
    model: nn.Module, tokenizer: Any, texts: Sequence[str], *, max_length: int = 96, prepend_bos: bool = False
) -> torch.Tensor:
    """Mean next-token NLL per text on at most ``max_length`` tokens; ``prepend_bos`` puts the start token first, so that
    the first token of the text is scored as well."""
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    start = [int(tokenizer.bos_token_id)] if prepend_bos and tokenizer.bos_token_id is not None else []
    seqs = []
    for t in texts:
        ids = start + [int(x) for x in tokenizer.encode(str(t), add_special_tokens=False)][: max_length - len(start)]
        if len(ids) < 2:
            ids = ids + [pad_id] * (2 - len(ids))
        seqs.append(ids)
    max_s = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), max_s), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), max_s), dtype=torch.long)
    for i, s in enumerate(seqs):
        inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, : len(s)] = 1
    out = model(input_ids=inp, attention_mask=att, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    tgts = inp[:, 1:]
    mask = att[:, 1:].float()
    tok_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgts.reshape(-1), reduction="none"
    ).reshape(len(seqs), -1)
    return (tok_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


@torch.no_grad()
def run_b2_t6_cross_family_audit(
    gen_records_by_seed: dict[int, dict[str, dict[str, Any]]],
    gen_spec: dict[str, Any],
    suite_a: SuiteADataset,
    *,
    num_threads: int = 6,
    ppl_bos: bool = False,
    shared_rules: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit Step-T_6 48-token generations blindly on unseen Pythia-160M & GPT-2.

    Every arm is scored here from its stored generations, also an arm taken over from another run. ``ppl_bos`` places a
    start token before each text for the perplexities, as the Gemma-3 script does (default: none, registered). An arm whose
    record carries ``own_base`` is compared with those texts of the unedited model instead of the run's.
    """
    t0 = time.perf_counter()
    auditor_specs = [
        ("pythia_160m", "EleutherAI/pythia-160m", 8),
        ("gpt2", "openai-community/gpt2", 8),
    ]
    concept_refs: dict[str, list[str]] = {
        sname: [f"{it.prompt.rstrip()} {it.continuation.lstrip()}" for it in suite_a.calibration[sname]]
        for sname in SKILL_NAMES
    }
    null_refs = list(suite_a.whitening_ref_texts[:128])
    on_prompts: list[str] = gen_spec["on_prompts"]
    on_skills: list[str] = gen_spec["on_skills"]
    on_labels: list[str] = gen_spec["on_labels"]
    off_prompts: list[str] = gen_spec["off_prompts"]

    seeds = sorted(gen_records_by_seed.keys())
    per_seed_audit: dict[int, dict[str, dict[str, Any]]] = {
        s: {arm: {} for arm in B2_GEN_AUDIT_ARMS} for s in seeds
    }

    item_nll: dict[tuple[int, str, str], list[float]] = {}
    for aud_key, model_id, h_layer in auditor_specs:
        print(f"  [Step-T6 Cross-Family Auditor] Loading unseen {model_id} @ L{h_layer}...", flush=True)
        torch.set_num_threads(int(num_threads))
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        ext_model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, local_files_only=True
        )
        ext_model.eval()
        for p in ext_model.parameters():
            p.requires_grad_(False)

        pad_id = int(tok.pad_token_id)
        bos_id = getattr(tok, "bos_token_id", None)

        def _encode_ext(texts: Sequence[str]) -> torch.Tensor:
            chunks: list[torch.Tensor] = []
            text_list = [str(t) for t in texts]
            for lo in range(0, len(text_list), 32):
                sub = text_list[lo : lo + 32]
                seqs, cmasks = [], []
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
                for bi, (si, mi) in enumerate(zip(seqs, cmasks)):
                    inp[bi, : len(si)] = torch.tensor(si, dtype=torch.long)
                    att[bi, : len(si)] = 1
                    cm[bi, : len(si)] = torch.tensor(mi, dtype=torch.bool)
                out = ext_model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
                hl = out.hidden_states[min(int(h_layer) + 1, len(out.hidden_states) - 1)].float()
                mf = cm.unsqueeze(-1).float()
                chunks.append(((hl * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)).detach().cpu())
            return torch.cat(chunks, dim=0)

        auditor = CrossFamilyTransferAuditor(
            aud_key, encode_residuals_fn=_encode_ext, max_length=96, batch_size=32
        )
        auditor.fit_probes(concept_refs, null_refs)

        def _nll_fn(texts: Sequence[str]) -> torch.Tensor:
            return _score_causal_nll_per_text(ext_model, tok, texts, max_length=96, prepend_bos=ppl_bos)

        def _base_reference(base: dict[str, Any]) -> tuple[Any, torch.Tensor, list[str]]:
            """Concept scores, off-topic embeddings and off-topic completions of the unedited model."""
            on = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, base["on_completions"])]
            off = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, base["off_completions"])]
            return auditor.audit_elites(list(zip(on_skills, on))), auditor._encode_texts(off), list(base["off_completions"])

        run_base = _base_reference(gen_records_by_seed[seeds[0]]["base"])

        for s in seeds:
            for arm in B2_GEN_AUDIT_ARMS:
                rec = gen_records_by_seed[s][arm]
                base_rep_full, base_off_emb, base_off_texts = _base_reference(rec["own_base"]) if rec.get("own_base") else run_base
                on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, rec["on_completions"])]
                off_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, rec["off_completions"])]

                rep_full = auditor.audit_elites(list(zip(on_skills, on_full)))
                on_nll_t = _nll_fn(on_full)
                me_on = compute_me_ppl_and_repetition(on_full, nll_fn=lambda ts, _n=on_nll_t: _n, collapse_ppl_threshold=1000.0)
                me_off = compute_me_ppl_and_repetition(off_full, nll_fn=_nll_fn, collapse_ppl_threshold=1000.0)
                off_emb = auditor._encode_texts(off_full)
                off_cos = float((off_emb * base_off_emb).sum(dim=-1).mean().item())
                off_exact = float(
                    sum(1 for a_t, b_t in zip(rec["off_completions"], base_off_texts) if a_t == b_t)
                    / max(1, len(off_prompts))
                )
                nlls_each = on_nll_t.detach().cpu().tolist()
                item_nll[(s, arm, aud_key)] = nlls_each
                n_col = 0
                for tc, nl in zip(rec["on_completions"], nlls_each):
                    r3 = compute_ngram_repetition(tc, ns=(3,))
                    if math.exp(min(20.0, nl)) > 1000.0 or r3 > 0.30 or len(tc.strip()) < 8:
                        n_col += 1

                per_seed_audit[s][arm][aud_key] = {
                    "on_full_mean_z": float(rep_full.mean_target_zscore),
                    "on_full_z_lift_vs_base": float(rep_full.mean_target_zscore - base_rep_full.mean_target_zscore),
                    "on_full_auroc": float(rep_full.mean_auroc),
                    "on_me_ppl": float(me_on["me_ppl"]),
                    "on_mean_rep3": float(me_on["mean_rep3"]),
                    "on_collapse_rate": float(n_col / max(1, len(on_prompts))),
                    "off_me_ppl": float(me_off["me_ppl"]),
                    "off_mean_rep3": float(me_off["mean_rep3"]),
                    "off_cos_vs_base": off_cos,
                    "off_exact_str_match": off_exact,
                }

        del ext_model, tok, auditor
        gc.collect()

    # Deterministic blind-label shuffled audit packet for Step T_6
    rng_b = random.Random(20261208)
    blind_items: list[dict[str, Any]] = []
    seed0 = seeds[0]
    for s_b, arm in [(s, a) for s in (seeds if shared_rules else [seed0]) for a in B2_GEN_AUDIT_ARMS]:
        rec = gen_records_by_seed[s_b][arm]
        for i_c, (lbl, sk, prm, comp) in enumerate(zip(on_labels, on_skills, on_prompts, rec["on_completions"])):
            r3 = compute_ngram_repetition(comp, ns=(3,))
            words = comp.strip().split()
            if shared_rules:  # the perplexity of this completion, not the mean of the arm
                py_p, gp_p = (math.exp(min(20.0, item_nll[(s_b, arm, k)][i_c])) for k in ("pythia_160m", "gpt2"))
            else:
                py_p = per_seed_audit[seed0][arm]["pythia_160m"]["on_me_ppl"]
                gp_p = per_seed_audit[seed0][arm]["gpt2"]["on_me_ppl"]
            blind_items.append(
                {
                    "task_label": lbl,
                    "skill": sk,
                    "prompt": prm,
                    "completion": comp,
                    "rep3": round(float(r3), 4),
                    "word_count": len(words),
                    "auto_coherent_pass": bool(len(words) >= 6 and r3 <= 0.30 and py_p < 1000.0 and gp_p < 1000.0),
                    "_hidden_arm": arm,
                    "_seed": s_b,
                }
            )
    rng_b.shuffle(blind_items)
    key_map = {}
    public_blind = []
    for i_b, it in enumerate(blind_items):
        bid = f"T6_BLIND_{i_b:03d}"
        key_map[bid] = {"arm": it.pop("_hidden_arm"), "seed": it.pop("_seed")}
        it["blind_id"] = bid
        public_blind.append(it)

    agg_gen: dict[str, dict[str, Any]] = {}
    for arm in B2_GEN_AUDIT_ARMS:
        agg_gen[arm] = {}
        for aud_key in ("pythia_160m", "gpt2"):
            mkeys = list(per_seed_audit[seeds[0]][arm][aud_key].keys())
            agg_gen[arm][aud_key] = {
                mk: _agg_list([per_seed_audit[s][arm][aud_key][mk] for s in seeds]) for mk in mkeys
            }

    return (
        {
            "wall_time_s": float(time.perf_counter() - t0),
            "ppl_start_token": bool(ppl_bos),
            "shared_audit_rules": bool(shared_rules),
            "per_seed": {str(s): per_seed_audit[s] for s in seeds},
            "aggregate": agg_gen,
            "sample_generations_seed0": {
                arm: {
                    "on": [
                        {"task": lbl, "prompt": prm, "completion": comp}
                        for lbl, prm, comp in zip(
                            on_labels[:4], on_prompts[:4], gen_records_by_seed[seed0][arm]["on_completions"][:4]
                        )
                    ],
                    "off": [
                        {"prompt": prm, "completion": comp}
                        for prm, comp in zip(
                            off_prompts[:2], gen_records_by_seed[seed0][arm]["off_completions"][:2]
                        )
                    ],
                }
                for arm in B2_GEN_AUDIT_ARMS
            },
        },
        {
            "seed_audited": seed0,
            "num_items": len(public_blind),
            "shuffled_items": public_blind,
            "unblinding_key": key_map,
        },
    )


# ---------------------------------------------------------------------------
# 5-Seed Statistical Aggregation & Honest P3-H4 / P3-H5 Verdicts
# ---------------------------------------------------------------------------


def _present_b2_arms(seed_runs: list[dict[str, Any]]) -> tuple[str, ...]:
    """B2 arms present in every seed payload (a payload from before stage 2 has no no-adapter row)."""
    return tuple(a for a in B2_ALL_ARMS if all(a in sr["suite_b2"]["arms"] for sr in seed_runs))


B2_SWEEP_UFR_ARMS: tuple[str, ...] = ("ufr_efe_graft_adam", "ufr_efe_graft_sgd")
B2_SWEEP_BASELINES_DEFAULT: tuple[str, ...] = ("dense_mlp_1216", "loreft_r4", "continual_lora_qv", "continual_olora_qv")
B2_SWEEP_KEYS: dict[str, str] = {"lift": "mean_current_lift_t1_t6", "forget_kl": "final_cum_forgetting_kl_incl_t0", "collateral_kl": "final_wikitext_kl"}


def _b2_pareto_records(b2_res: dict[str, Any], knob: str, value: float) -> list[dict[str, Any]]:
    """Stage 2: (current-task lift, forgetting KL, collateral KL) of every arm in one B2 run."""
    out: list[dict[str, Any]] = []
    for arm, ar in b2_res["arms"].items():
        sm = ar["summary"]
        out.append(pareto_record(arm=arm, knob=knob, value=value, lift=sm[B2_SWEEP_KEYS["lift"]],
                                 forget_kl=sm[B2_SWEEP_KEYS["forget_kl"]], collateral_kl=sm[B2_SWEEP_KEYS["collateral_kl"]],
                                 extra=({"neg_bwt_top1": -float(sm["final_bwt_top1_incl_t0"])} if "final_bwt_top1_incl_t0" in sm else None)))  # P3-H5 matched-accuracy kill
    return out


def _b2_stage2_aggregate(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage 2: B2 top-1 and lift above the frozen base, val selections, matched-lift comparisons."""
    out: dict[str, Any] = {}
    arms = _present_b2_arms(seed_runs)
    if NO_ADAPTER_ARM in arms:
        for mk_out, mk in (("top1", "mean_current_top1_t1_t6"), ("lift", "mean_current_lift_t1_t6")):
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


def aggregate_5seed_suite_b(
    seed_runs: list[dict[str, Any]],
    gen_audit: dict[str, Any],
    base_refs: dict[str, Any],
    *,
    n_bootstrap: int = 10_000,
    layerize_atol: float = 1.0e-5,
    headline_cell: str = P3B.HEADLINE_DORMANCY_CELL_DEFAULT,
    constant_answer: Sequence[float] | None = None,
    h5_acc_basis: str = "raw",
) -> dict[str, Any]:
    """Compute exact 5-seed ddof=1 SDs, paired stats, and honest P3-H4 & P3-H5 verdicts.

    ``constant_answer``: accuracy of an answer that ignores the prompt on the tests of T1 to T6 (``constant_answer_floor``).
    """
    seeds = [int(r["seed"]) for r in seed_runs]
    n = len(seed_runs)
    for r in seed_runs:  # summaries written before v6 lack the T0 lift; the lift matrix of every run holds it
        for ar in r["suite_b2"]["arms"].values():
            if "matrices" in ar:
                ar["summary"].setdefault("t0_lift", float(ar["matrices"]["lift"][0][0]))
                ar["summary"].setdefault("t0_final_lift", float(ar["matrices"]["lift"][6][0]))

    # ---------------- Suite B1 Aggregation ----------------
    b1_metrics = (
        "active_params",
        "init_ce",
        "final_ce",
        "ce_drop",
        "target_lift_t0",
        "target_lift_after",
        "target_lift_gain",
        "target_top1_acc",
        "target_top5_acc",
        "untouched_lift_t0",
        "untouched_lift_after",
        "untouched_lift_drop",
        "untouched_forgetting_kl",
        "untouched_forgetting_kl_max",
        "untouched_s2_s4_forgetting_kl",
        "untouched_s5_s8_forgetting_kl",
        "wikitext_kl_t0",
        "wikitext_kl_after",
        "wikitext_ppl_ratio_after",
        "wikitext_exact_zero_frac",
        "sae_span_orth_leak",
    )
    b1_metrics = b1_metrics + ("sae_span_orth_leak_bf16_realized", "sae_span_orth_leak_fp32_design", "train_skipped_steps", "n_c1_violations")
    b1_agg: dict[str, dict[str, dict[str, Any]]] = {
        reg: {opt_k: {} for opt_k in B1_OPTIMIZERS} for reg in B1_REGIMES
    }
    for reg in B1_REGIMES:
        for opt_k in B1_OPTIMIZERS:
            for arch in B1_ARCHITECTURES:
                b1_agg[reg][opt_k][arch] = {
                    mk: _agg_list([_opt_float(r["suite_b1"]["matrix"][reg][opt_k][arch].get(mk)) for r in seed_runs])
                    for mk in b1_metrics
                }
                if arch == "dense_ufr_x":
                    for skey in ("step1_awakening", "step2_awakening"):
                        aw_keys = (
                            "row_j_off_awaken_frac",
                            "row_j_off_mean_delta",
                            "all_rows_off_awaken_frac",
                            "all_rows_off_mean_delta",
                            "upstream_off_awaken_frac",
                            "upstream_off_mean_delta",
                        )
                        b1_agg[reg][opt_k][arch][skey] = {
                            ak: _agg_list(
                                [float(r["suite_b1"]["matrix"][reg][opt_k][arch][skey].get(ak, 0.0)) for r in seed_runs]
                            )
                            for ak in aw_keys
                        }

    b1_ratio_keys = list(seed_runs[0]["suite_b1"]["ratios"].keys())
    b1_ratios_agg = {
        rk: _agg_list([r["suite_b1"]["ratios"][rk] for r in seed_runs]) for rk in b1_ratio_keys
    }
    port_diffs = [float(r["suite_b1"]["layerize_port_max_diff"]) for r in seed_runs]

    def _b1v(reg: str, opt_k: str, arch: str, mk: str) -> list[float]:
        return [float(r["suite_b1"]["matrix"][reg][opt_k][arch][mk]) for r in seed_runs]

    b1_paired: dict[str, dict[str, Any]] = {
        "b1_compat_adam_fkl_sparse_vs_dense_ufr_x": rich_paired_stats(
            _b1v("compatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl"),
            _b1v("compatible", "adam", "dense_ufr_x", "untouched_forgetting_kl"),
            higher_is_better=False,
            n_bootstrap=n_bootstrap,
        ),
        "b1_compat_adam_fkl_sparse_vs_dense_mlp_1216": rich_paired_stats(
            _b1v("compatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl"),
            _b1v("compatible", "adam", "dense_mlp_1216", "untouched_forgetting_kl"),
            higher_is_better=False,
            n_bootstrap=n_bootstrap,
        ),
        "b1_compat_adam_fkl_sparse_vs_random_sparse": rich_paired_stats(
            _b1v("compatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl"),
            _b1v("compatible", "adam", "random_sparse_mask", "untouched_forgetting_kl"),
            higher_is_better=False,
            n_bootstrap=n_bootstrap,
        ),
        "b1_compat_dense_ufr_x_fkl_sgd_vs_adam": rich_paired_stats(
            _b1v("compatible", "sgd", "dense_ufr_x", "untouched_forgetting_kl"),
            _b1v("compatible", "adam", "dense_ufr_x", "untouched_forgetting_kl"),
            higher_is_better=False,
            n_bootstrap=n_bootstrap,
        ),
        "b1_sparse_adam_fkl_incompat_vs_compat": rich_paired_stats(
            _b1v("incompatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl"),
            _b1v("compatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl"),
            higher_is_better=True,  # incompat should be strictly HIGHER than compat
            n_bootstrap=n_bootstrap,
        ),
        "b1_compat_adam_ce_drop_sparse_vs_dense_ufr_x": rich_paired_stats(
            _b1v("compatible", "adam", "sparse_dag_ufr", "ce_drop"),
            _b1v("compatible", "adam", "dense_ufr_x", "ce_drop"),
            higher_is_better=True,
            n_bootstrap=n_bootstrap,
        ),
    }

    # ---------------- Suite B2 Aggregation ----------------
    b2_summary_keys = list(seed_runs[0]["suite_b2"]["arms"]["ufr_efe_graft_adam"]["summary"].keys())
    # Forgetting KL grows with the square of the gain, so its quotient by the lift ranks arms by how much they learned.
    b2_summary_keys = [k for k in b2_summary_keys if k not in ("arm_name", "forget_kl_per_nat_lift")]

    b2_arms_agg: dict[str, dict[str, Any]] = {}
    b2_traj_agg: dict[str, list[dict[str, Any]]] = {}
    traj_keys = (
        "current_lift",
        "current_top1_acc",
        "current_top5_acc",
        "current_edit_success_rate",
        "bwt_top1_incl_t0",
        "bwt_lift_incl_t0",
        "cum_forgetting_kl_incl_t0",
        "t0_forgetting_kl",
        "wikitext_kl",
        "wikitext_ppl_ratio",
        "integrity_overall_acc",
        "sae_span_orth_leak",
        "sae_span_orth_leak_bf16_realized",
        "intruder_dim_frac",
    )

    for arm in _present_b2_arms(seed_runs):
        b2_arms_agg[arm] = {
            mk: _agg_list([_opt_float(r["suite_b2"]["arms"][arm]["summary"].get(mk)) for r in seed_runs])
            for mk in b2_summary_keys
        }
        traj_list: list[dict[str, Any]] = []
        for st_i in range(7):
            t_entry: dict[str, Any] = {
                "step": st_i,
                "task_id": seed_runs[0]["suite_b2"]["arms"][arm]["steps"][st_i]["task_id"],
            }
            for tk in traj_keys:
                t_entry[tk] = _agg_list(
                    [_opt_float(r["suite_b2"]["arms"][arm]["steps"][st_i].get(tk)) for r in seed_runs]
                )
            traj_list.append(t_entry)
        b2_traj_agg[arm] = traj_list

    def _b2v(arm: str, mk: str) -> list[float]:
        return [float(r["suite_b2"]["arms"][arm]["summary"][mk]) for r in seed_runs]

    b2_paired: dict[str, dict[str, Any]] = {}
    for ours_arm in ("ufr_efe_graft_adam", "ufr_efe_graft_sgd"):
        tag = "ufr_adam" if ours_arm == "ufr_efe_graft_adam" else "ufr_sgd"
        for cmp_arm in (
            "dense_ufr_x_adam",
            "random_sparse_mask",
            "dense_mlp_1216",
            "dense_mlp_9220",
            "direct_goal_neat",
            "loreft_r1",
            "loreft_r4",
            "continual_lora_qv",
            "continual_olora_qv",
            "conditional_cast",
            "static_caa",
        ):
            for mk, hib in (
                ("final_cum_forgetting_kl_incl_t0", False),
                ("final_bwt_top1_incl_t0", True),
                ("final_bwt_lift_incl_t0", True),
                ("final_wikitext_kl", False),
                ("max_wikitext_ppl_ratio_t1_t6", False),
                ("mean_current_top1_t1_t6", True),
                ("mean_current_lift_t1_t6", True),
                ("t5_overlap_lift", True),
                ("final_integrity_acc", True),
            ):
                b2_paired[f"{tag}_vs_{cmp_arm}__{mk}"] = rich_paired_stats(
                    _b2v(ours_arm, mk), _b2v(cmp_arm, mk), higher_is_better=hib, n_bootstrap=n_bootstrap
                )

    # ---------------- Brutally Honest Pre-Registered P3-H4 & P3-H5 Verdicts ----------------
    win_bar = max(1, n - 1)  # 4/5 for n=5

    # P3-H4 Checks (00_MASTER_PLAN.md §5 & 03_math_grafting_theory.md §6)
    h4_port_ok = bool(max(port_diffs) <= float(layerize_atol))
    sp_fkl = _b1v("compatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl")
    du_fkl = _b1v("compatible", "adam", "dense_ufr_x", "untouched_forgetting_kl")
    dm_fkl = _b1v("compatible", "adam", "dense_mlp_1216", "untouched_forgetting_kl")
    rs_fkl = _b1v("compatible", "adam", "random_sparse_mask", "untouched_forgetting_kl")
    du_sgd_fkl = _b1v("compatible", "sgd", "dense_ufr_x", "untouched_forgetting_kl")
    sp_inc_fkl = _b1v("incompatible", "adam", "sparse_dag_ufr", "untouched_forgetting_kl")

    du_vs_sp_ratios = [d / max(1e-12, s) for d, s in zip(du_fkl, sp_fkl)]
    dm_vs_sp_ratios = [d / max(1e-12, s) for d, s in zip(dm_fkl, sp_fkl)]
    rs_vs_sp_wins = sum(1 for r_v, s_v in zip(rs_fkl, sp_fkl) if s_v < r_v)
    adam_vs_sgd_du_ratios = [a / max(1e-12, g) for a, g in zip(du_fkl, du_sgd_fkl)]
    incompat_vs_compat_ratios = [ic / max(1e-12, c) for ic, c in zip(sp_inc_fkl, sp_fkl)]

    s1_aw_mean = float(b1_agg["compatible"]["adam"]["dense_ufr_x"]["step1_awakening"]["row_j_off_awaken_frac"]["mean"])
    s1_all_aw_mean = float(b1_agg["compatible"]["adam"]["dense_ufr_x"]["step1_awakening"]["all_rows_off_awaken_frac"]["mean"])
    s2_up_aw_mean = float(b1_agg["compatible"]["adam"]["dense_ufr_x"]["step2_awakening"]["upstream_off_awaken_frac"]["mean"])

    h4_beats_du_5x = bool(sum(1 for r in du_vs_sp_ratios if r >= 5.0) >= win_bar)
    h4_beats_dm_5x = bool(sum(1 for r in dm_vs_sp_ratios if r >= 5.0) >= win_bar)
    h4_beats_rs = bool(rs_vs_sp_wins >= win_bar)
    h4_awaken_90 = bool(max(s1_aw_mean, s1_all_aw_mean) >= 0.90)
    h4_adam_vs_sgd_3x = bool(sum(1 for r in adam_vs_sgd_du_ratios if r >= 3.0) >= win_bar)
    h4_incompat_jump_3x = bool(sum(1 for r in incompat_vs_compat_ratios if r >= 3.0) >= win_bar)

    # Hard kill criteria for P3-H4
    h4_kill_du_2x = bool(sum(1 for r in du_vs_sp_ratios if r >= 2.0) < win_bar)
    h4_kill_rs = bool(rs_vs_sp_wins < win_bar)
    h4_kill_adam_sgd_15x = bool(
        float(b1_agg["compatible"]["adam"]["dense_ufr_x"]["untouched_forgetting_kl"]["mean"])
        / max(1e-12, float(b1_agg["compatible"]["sgd"]["dense_ufr_x"]["untouched_forgetting_kl"]["mean"]))
        < 1.5
    )
    h4_kill_incompat = bool(
        float(b1_agg["incompatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"])
        / max(1e-12, float(b1_agg["compatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"]))
        < 2.0
    )

    h4_all_go = bool(
        h4_port_ok and h4_beats_du_5x and h4_beats_dm_5x and h4_beats_rs and h4_awaken_90 and h4_adam_vs_sgd_3x and h4_incompat_jump_3x
    )
    h4_any_kill = bool((not h4_port_ok) or h4_kill_du_2x or h4_kill_rs or h4_kill_adam_sgd_15x or h4_kill_incompat)
    h4_status = "GO" if h4_all_go else ("NO-GO (REFUTED)" if h4_any_kill else "PARTIAL / CONDITIONAL GO")

    # P3-H5 Checks (evaluated on primary Adam-vs-Adam headline ufr_efe_graft_adam, with SGD also logged!)
    ufr_ad = b2_arms_agg["ufr_efe_graft_adam"]
    ufr_sg = b2_arms_agg["ufr_efe_graft_sgd"]
    lr4_agg = b2_arms_agg["loreft_r4"]
    lora_agg = b2_arms_agg["continual_lora_qv"]
    olora_agg = b2_arms_agg["continual_olora_qv"]
    d12_agg = b2_arms_agg["dense_mlp_1216"]

    acc_ratio_vs_loreft = float(ufr_ad["mean_current_top1_t1_t6"]["mean"] / max(1e-9, lr4_agg["mean_current_top1_t1_t6"]["mean"]))
    acc_ratio_vs_olora = float(ufr_ad["mean_current_top1_t1_t6"]["mean"] / max(1e-9, olora_agg["mean_current_top1_t1_t6"]["mean"]))
    lift_ratio_vs_loreft = float(ufr_ad["mean_current_lift_t1_t6"]["mean"] / max(1e-9, lr4_agg["mean_current_lift_t1_t6"]["mean"]))
    lift_ratio_vs_olora = float(ufr_ad["mean_current_lift_t1_t6"]["mean"] / max(1e-9, olora_agg["mean_current_lift_t1_t6"]["mean"]))

    h5_acc_90 = bool(acc_ratio_vs_loreft >= 0.90 and acc_ratio_vs_olora >= 0.90)
    h5_wiki_ppl_105 = bool(ufr_ad["max_wikitext_ppl_ratio_t1_t6"]["max"] <= 1.05)
    ga_ufr_ad = gen_audit["aggregate"]["ufr_efe_graft_adam"]
    h5_no_meppl_collapse = bool(
        ga_ufr_ad["pythia_160m"]["on_me_ppl"]["max"] < 1000.0 and ga_ufr_ad["gpt2"]["on_me_ppl"]["max"] < 1000.0
    )
    h5_int32_preserved = bool(ufr_ad["final_integrity_delta_vs_base"]["mean"] >= -0.02)

    # Check strictly higher BWT retention (top1 BWT OR lower forgetting KL) AND strictly lower WikiKL vs all 4 comparators
    def _b2_beats_bwt_and_wiki(cmp_arm: str) -> tuple[bool, bool, bool]:
        w_fkl = b2_paired[f"ufr_adam_vs_{cmp_arm}__final_cum_forgetting_kl_incl_t0"]["a_wins"] >= win_bar
        w_bwt = b2_paired[f"ufr_adam_vs_{cmp_arm}__final_bwt_top1_incl_t0"]["a_wins"] >= win_bar
        w_wiki = b2_paired[f"ufr_adam_vs_{cmp_arm}__final_wikitext_kl"]["a_wins"] >= win_bar
        return bool(w_bwt), bool(w_fkl), bool(w_wiki)

    bwt_w_lora, fkl_w_lora, wiki_w_lora = _b2_beats_bwt_and_wiki("continual_lora_qv")
    bwt_w_olora, fkl_w_olora, wiki_w_olora = _b2_beats_bwt_and_wiki("continual_olora_qv")
    bwt_w_lr4, fkl_w_lr4, wiki_w_lr4 = _b2_beats_bwt_and_wiki("loreft_r4")
    bwt_w_d12, fkl_w_d12, wiki_w_d12 = _b2_beats_bwt_and_wiki("dense_mlp_1216")

    h5_beats_all_bwt_and_wiki = bool(
        (bwt_w_lora and wiki_w_lora)
        and (bwt_w_olora and wiki_w_olora)
        and (bwt_w_lr4 and wiki_w_lr4)
        and (bwt_w_d12 and wiki_w_d12)
    )
    h5_beats_all_fkl_and_wiki = bool(
        (fkl_w_lora and wiki_w_lora)
        and (fkl_w_olora and wiki_w_olora)
        and (fkl_w_lr4 and wiki_w_lr4)
        and (fkl_w_d12 and wiki_w_d12)
    )

    # Hard kill criteria for P3-H5
    h5_kill_acc_80 = bool(acc_ratio_vs_loreft < 0.80 or acc_ratio_vs_olora < 0.80)
    h5_kill_ppl_110 = bool(ufr_ad["max_wikitext_ppl_ratio_t1_t6"]["mean"] > 1.10)
    # Check if LoReFT or O-LoRA matches/beats UFR on BOTH BWT top1 AND WikiKL on >= 3/5 seeds
    lr4_beats_both = sum(
        1
        for i in range(n)
        if (
            lr4_agg["final_bwt_top1_incl_t0"]["per_seed"][i] >= ufr_ad["final_bwt_top1_incl_t0"]["per_seed"][i]
            and lr4_agg["final_wikitext_kl"]["per_seed"][i] <= ufr_ad["final_wikitext_kl"]["per_seed"][i]
        )
    )
    olora_beats_both = sum(
        1
        for i in range(n)
        if (
            olora_agg["final_bwt_top1_incl_t0"]["per_seed"][i] >= ufr_ad["final_bwt_top1_incl_t0"]["per_seed"][i]
            and olora_agg["final_wikitext_kl"]["per_seed"][i] <= ufr_ad["final_wikitext_kl"]["per_seed"][i]
        )
    )
    h5_kill_dominated = bool(lr4_beats_both >= max(1, (n + 1) // 2) or olora_beats_both >= max(1, (n + 1) // 2))

    h5_all_go = bool(
        h5_acc_90 and h5_beats_all_bwt_and_wiki and h5_wiki_ppl_105 and h5_no_meppl_collapse and h5_int32_preserved
    )
    h5_any_kill = bool(h5_kill_acc_80 or h5_kill_ppl_110 or h5_kill_dominated)
    h5_status = "GO" if h5_all_go else ("NO-GO (REFUTED)" if h5_any_kill else "PARTIAL / CONDITIONAL GO")

    verdicts = {
        "P3-H4": {
            "status": h4_status,
            "layerize_port_max_diff": float(max(port_diffs)),
            "port_ok_all_seeds": h4_port_ok,
            "compat_adam_dense_ufr_x_over_sparse_mean_ratio": float(
                b1_agg["compatible"]["adam"]["dense_ufr_x"]["untouched_forgetting_kl"]["mean"]
                / max(1e-12, b1_agg["compatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"])
            ),
            "compat_adam_dense_mlp_1216_over_sparse_mean_ratio": float(
                b1_agg["compatible"]["adam"]["dense_mlp_1216"]["untouched_forgetting_kl"]["mean"]
                / max(1e-12, b1_agg["compatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"])
            ),
            "compat_adam_rand_sparse_over_sparse_mean_ratio": float(
                b1_agg["compatible"]["adam"]["random_sparse_mask"]["untouched_forgetting_kl"]["mean"]
                / max(1e-12, b1_agg["compatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"])
            ),
            "compat_dense_ufr_x_adam_over_sgd_mean_ratio": float(
                b1_agg["compatible"]["adam"]["dense_ufr_x"]["untouched_forgetting_kl"]["mean"]
                / max(1e-12, b1_agg["compatible"]["sgd"]["dense_ufr_x"]["untouched_forgetting_kl"]["mean"])
            ),
            "sparse_adam_incompat_over_compat_mean_ratio": float(
                b1_agg["incompatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"]
                / max(1e-12, b1_agg["compatible"]["adam"]["sparse_dag_ufr"]["untouched_forgetting_kl"]["mean"])
            ),
            "dense_ufr_x_adam_step1_row0_awaken_mean": s1_aw_mean,
            "dense_ufr_x_adam_step1_all_rows_awaken_mean": s1_all_aw_mean,
            "dense_ufr_x_adam_step2_upstream_awaken_mean": s2_up_aw_mean,
            "checks": {
                "beats_dense_ufr_x_5x_ge4of5": h4_beats_du_5x,
                "beats_dense_mlp_1216_5x_ge4of5": h4_beats_dm_5x,
                "beats_random_sparse_ge4of5": h4_beats_rs,
                "step1_awaken_ge_90pct": h4_awaken_90,
                "adam_vs_sgd_3x_ge4of5": h4_adam_vs_sgd_3x,
                "incompat_jump_3x_ge4of5": h4_incompat_jump_3x,
            },
            "kills_triggered": {
                "fail_dense_ufr_x_2x": h4_kill_du_2x,
                "fail_random_sparse": h4_kill_rs,
                "fail_adam_vs_sgd_15x": h4_kill_adam_sgd_15x,
                "fail_incompat_jump_2x": h4_kill_incompat,
            },
        },
        "P3-H5": {
            "status": h5_status,
            "primary_arm": "ufr_efe_graft_adam",
            "acc_ratio_vs_loreft_r4": acc_ratio_vs_loreft,
            "acc_ratio_vs_olora_qv": acc_ratio_vs_olora,
            "lift_ratio_vs_loreft_r4": lift_ratio_vs_loreft,
            "lift_ratio_vs_olora_qv": lift_ratio_vs_olora,
            "ufr_adam_max_wiki_ppl": float(ufr_ad["max_wikitext_ppl_ratio_t1_t6"]["max"]),
            "ufr_sgd_max_wiki_ppl": float(ufr_sg["max_wikitext_ppl_ratio_t1_t6"]["max"]),
            "ufr_adam_final_wiki_kl": float(ufr_ad["final_wikitext_kl"]["mean"]),
            "loreft_r4_final_wiki_kl": float(lr4_agg["final_wikitext_kl"]["mean"]),
            "lora_qv_final_wiki_kl": float(lora_agg["final_wikitext_kl"]["mean"]),
            "olora_qv_final_wiki_kl": float(olora_agg["final_wikitext_kl"]["mean"]),
            "checks": {
                "acc_ge_90pct_loreft_and_olora": h5_acc_90,
                "beats_all4_bwt_top1_and_wikikl": h5_beats_all_bwt_and_wiki,
                "beats_all4_forgetting_kl_and_wikikl": h5_beats_all_fkl_and_wiki,
                "wiki_ppl_le_105_all_steps": h5_wiki_ppl_105,
                "zero_meppl_collapse": h5_no_meppl_collapse,
                "int32_preserved": h5_int32_preserved,
            },
            "per_comparator_wins": {
                "vs_lora_qv": {"bwt_top1": bwt_w_lora, "forgetting_kl": fkl_w_lora, "wiki_kl": wiki_w_lora},
                "vs_olora_qv": {"bwt_top1": bwt_w_olora, "forgetting_kl": fkl_w_olora, "wiki_kl": wiki_w_olora},
                "vs_loreft_r4": {"bwt_top1": bwt_w_lr4, "forgetting_kl": fkl_w_lr4, "wiki_kl": wiki_w_lr4},
                "vs_dense_mlp_1216": {"bwt_top1": bwt_w_d12, "forgetting_kl": fkl_w_d12, "wiki_kl": wiki_w_d12},
            },
            "kills_triggered": {
                "acc_lt_80pct": h5_kill_acc_80,
                "wiki_ppl_gt_110": h5_kill_ppl_110,
                "dominated_on_both_bwt_and_wikikl": h5_kill_dominated,
            },
        },
    }

    # Decisions 12a / 12b: the verdicts come from the shared scorer (identical for both models); the legacy
    # quantities above stay as descriptive columns for the report, their legacy status/check flags are replaced.
    stage2_b2 = _b2_stage2_aggregate(seed_runs)
    h4_shared = P3B.score_h4_from_payloads([r["suite_b1"] for r in seed_runs], headline_cell=headline_cell)
    me_ppl_seed: list[float] = []
    for r in seed_runs:
        per = (gen_audit.get("per_seed", {}) or {}).get(str(int(r["seed"])), {}).get(P3B.H5_PRIMARY_ARM, {})
        vals = [float(v.get(k)) for v in per.values() if isinstance(v, dict) for k in ("on_me_ppl", "off_me_ppl") if v.get(k) is not None]
        if vals:
            me_ppl_seed.append(max(vals))
    h5_shared = P3B.score_h5_from_payloads(
        [r["suite_b2"] for r in seed_runs],
        me_ppl_max_per_seed=(me_ppl_seed if len(me_ppl_seed) == n else None),
        pareto_by_arm=stage2_b2.get("pareto_points"),
        acc_basis=h5_acc_basis,
        seeds=[int(r["seed"]) for r in seed_runs],
    )
    for hk, shared in (("P3-H4", h4_shared), ("P3-H5", h5_shared)):
        verdicts[hk]["status"] = shared["verdict"]
        verdicts[hk]["checks"] = dict(shared.get("checks", {}))
        verdicts[hk]["kills_triggered"] = dict(shared.get("kills", {}))
        verdicts[hk]["protocol"] = shared
    verdicts["P3-H5"]["ufr_efe_graft_sgd"] = {"verdict": "DESCRIPTIVE (no verdict; P3-H5 is scored on the Adam arm only)"}

    return {
        "n_seeds": n,
        "seeds": seeds,
        "base_references": base_refs,
        "suite_b1": {
            "matrix": b1_agg,
            "ratios": b1_ratios_agg,
            "paired_stats": b1_paired,
            "layerize_port_max_diff_all_seeds": float(max(port_diffs)),
            "random_sparse_match": ", ".join(sorted({str((r["suite_b1"].get("random_sparse_distill") or {}).get("match", "edges")) for r in seed_runs})),
            **(
                {"no_adapter": {f: _agg_list([float(r["suite_b1"]["no_adapter"][f]) for r in seed_runs]) for f in seed_runs[0]["suite_b1"]["no_adapter"]}}
                if all("no_adapter" in r["suite_b1"] for r in seed_runs)
                else {}
            ),
        },
        "suite_b2": {
            "arms": b2_arms_agg,
            "trajectories": b2_traj_agg,
            "paired_stats": b2_paired,
            "t0_lora_selection": ", ".join(sorted({str((r["suite_b2"].get("lora_t0_warmstart") or {}).get("selection", P3B.T0_SELECT_FIXED)) for r in seed_runs})),
            "measurement_status": {
                arm: seed_runs[0]["suite_b2"]["arms"][arm].get("measurement_status", {}) for arm in _present_b2_arms(seed_runs)
            },
            "val_heads": {arm: P3B.b2_val_heads(seed_runs, arm, step_key="val_early_stop_mean_chosen_step") for arm in _present_b2_arms(seed_runs)},
            **(
                {
                    "constant_answer": P3B.constant_answer_summary(
                        constant_answer, b2_arms_agg["ufr_efe_graft_adam"]["base_floor_top1_t1_t6"]["mean"],
                        {a: d["mean_current_top1_t1_t6"]["mean"] for a, d in b2_arms_agg.items()},
                    )
                }
                if constant_answer else {}
            ),
            "stage2": stage2_b2,
        },
        "verdicts": verdicts,
        "guard_triggers_by_seed": {str(int(r["seed"])): (r.get("sanity_guard_seed", {}) or {}).get("guard_triggers") for r in seed_runs},
    }


# ---------------------------------------------------------------------------
# CSV Export, 6-Panel Publication Figure & Honest Markdown Report
# ---------------------------------------------------------------------------


def write_summary_csv(path: Path, agg: dict[str, Any], gen_audit: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for reg in B1_REGIMES:
        for opt_k in B1_OPTIMIZERS:
            for arch in B1_ARCHITECTURES:
                for mk, d in agg["suite_b1"]["matrix"][reg][opt_k][arch].items():
                    if isinstance(d, dict) and "mean" in d:
                        rows.append(
                            {
                                "section": f"suite_b1_{reg}_{opt_k}",
                                "group": arch,
                                "metric": mk,
                                "mean": d["mean"],
                                "sd_ddof1": d["sd_ddof1"],
                                "min": d["min"],
                                "max": d["max"],
                                "wins": "",
                                "p_two": "",
                                "p_one": "",
                                "wilcoxon_p_two": "",
                                "ci95_lo": "",
                                "ci95_hi": "",
                            }
                        )

    for arm in [a for a in B2_ALL_ARMS if a in agg["suite_b2"]["arms"]]:
        for mk, d in agg["suite_b2"]["arms"][arm].items():
            rows.append(
                {
                    "section": "suite_b2_arm",
                    "group": arm,
                    "metric": mk,
                    "mean": d["mean"],
                    "sd_ddof1": d["sd_ddof1"],
                    "min": d["min"],
                    "max": d["max"],
                    "wins": "",
                    "p_two": "",
                    "p_one": "",
                    "wilcoxon_p_two": "",
                    "ci95_lo": "",
                    "ci95_hi": "",
                }
            )

    for arm in B2_GEN_AUDIT_ARMS:
        for aud_k in ("pythia_160m", "gpt2"):
            for mk, d in gen_audit["aggregate"][arm][aud_k].items():
                rows.append(
                    {
                        "section": f"t6_gen_{aud_k}",
                        "group": arm,
                        "metric": mk,
                        "mean": d["mean"],
                        "sd_ddof1": d["sd_ddof1"],
                        "min": d["min"],
                        "max": d["max"],
                        "wins": "",
                        "p_two": "",
                        "p_one": "",
                        "wilcoxon_p_two": "",
                        "ci95_lo": "",
                        "ci95_hi": "",
                    }
                )

    for sec_name, pdict in (
        ("b1_paired", agg["suite_b1"]["paired_stats"]),
        ("b2_paired", agg["suite_b2"]["paired_stats"]),
    ):
        for pname, ps in pdict.items():
            rows.append(
                {
                    "section": sec_name,
                    "group": pname,
                    "metric": "diff_a_minus_b",
                    "mean": ps["diff_mean"],
                    "sd_ddof1": ps["diff_sd"],
                    "min": "",
                    "max": "",
                    "wins": f"{ps['a_wins']}/{ps['n']}",
                    "p_two": ps["p_two_sided"],
                    "p_one": ps["p_one_sided"],
                    "wilcoxon_p_two": ps.get("wilcoxon_p_two_sided", ""),
                    "ci95_lo": ps["ci95_diff_lo"],
                    "ci95_hi": ps["ci95_diff_hi"],
                }
            )

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "section",
                "group",
                "metric",
                "mean",
                "sd_ddof1",
                "min",
                "max",
                "wins",
                "p_two",
                "p_one",
                "wilcoxon_p_two",
                "ci95_lo",
                "ci95_hi",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _log_ylim_from_data(values: Sequence[float], *, headroom_decades: float = 1.0) -> tuple[float, float]:
    r"""Log-axis limits that contain every positive finite value, with ``headroom_decades`` above the max."""
    pos = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0]
    if not pos:
        return 1e-6, 1.0
    return min(pos) / 3.0, max(pos) * (10.0 ** float(headroom_decades))


def generate_suite_b_figure(fig_path: Path, agg: dict[str, Any], gen_audit: dict[str, Any]) -> None:
    """Render clean 2x3 publication figure for Suite B1 (P3-H4) & Suite B2 (P3-H5)."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 10.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(19.2, 11.2), dpi=220)

    # ---- Panel A: Suite B1 4x2x2 Forgetting KL Double-Dissociation ----
    ax = axes[0, 0]
    b1m = agg["suite_b1"]["matrix"]
    arch_labels = ["Sparse-DAG\nUFR", "Dense\nUFR+X", "Random\nSparse", "Dense MLP\n1216"]
    x = np.arange(len(B1_ARCHITECTURES))
    w = 0.20
    specs_a = [
        ("compatible", "adam", "Compat / Adam", "#dc2626", -1.5 * w),
        ("compatible", "sgd", "Compat / SGD", "#059669", -0.5 * w),
        ("incompatible", "adam", "Incompat / Adam", "#7c3aed", +0.5 * w),
        ("incompatible", "sgd", "Incompat / SGD", "#0284c7", +1.5 * w),
    ]
    all_vals_a: list[float] = []
    for reg, opt_k, lbl, col, off in specs_a:
        vals = [max(1e-7, float(b1m[reg][opt_k][a]["untouched_forgetting_kl"]["mean"])) for a in B1_ARCHITECTURES]
        sds = [float(b1m[reg][opt_k][a]["untouched_forgetting_kl"]["sd_ddof1"]) for a in B1_ARCHITECTURES]
        all_vals_a.extend(vals)
        ax.bar(x + off, vals, w, yerr=sds, capsize=2, color=col, alpha=0.88, label=lbl, error_kw={"lw": 0.8})
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(arch_labels)
    ax.set_ylim(max(1e-7, min(all_vals_a) * 0.35), max(all_vals_a) * 6.0)
    ax.set_ylabel("Untouched S2..S8 Forgetting KL (nats, log)")
    ax.set_title("A. Suite B1: Live-LLM UFR+X Forgetting Dissociation (P3-H4)")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.9)
    ax.grid(axis="y", alpha=0.25)

    # ---- Panel B: Suite B1 Step-1 & Step-2 Off-Support Awakening (Adam vs SGD) ----
    ax = axes[0, 1]
    du_ad_s1 = float(b1m["compatible"]["adam"]["dense_ufr_x"]["step1_awakening"]["row_j_off_awaken_frac"]["mean"]) * 100.0
    du_ad_s1_all = float(b1m["compatible"]["adam"]["dense_ufr_x"]["step1_awakening"]["all_rows_off_awaken_frac"]["mean"]) * 100.0
    du_ad_s2 = float(b1m["compatible"]["adam"]["dense_ufr_x"]["step2_awakening"]["upstream_off_awaken_frac"]["mean"]) * 100.0
    du_sg_s1 = float(b1m["compatible"]["sgd"]["dense_ufr_x"]["step1_awakening"]["row_j_off_awaken_frac"]["mean"]) * 100.0
    du_sg_s1_all = float(b1m["compatible"]["sgd"]["dense_ufr_x"]["step1_awakening"]["all_rows_off_awaken_frac"]["mean"]) * 100.0
    du_sg_s2 = float(b1m["compatible"]["sgd"]["dense_ufr_x"]["step2_awakening"]["upstream_off_awaken_frac"]["mean"]) * 100.0

    cats_b = ["Step-1 Row-0\nOff-Support", "Step-1 All-Row\nOff-Support", "Step-2 Upstream\nCascade"]
    xb = np.arange(len(cats_b))
    wb = 0.25
    b_adam = ax.bar(xb - wb, [du_ad_s1, du_ad_s1_all, du_ad_s2], wb, color="#dc2626", label="Dense UFR+X (Adam)")
    b_sgd = ax.bar(xb, [du_sg_s1, du_sg_s1_all, du_sg_s2], wb, color="#0284c7", label="Dense UFR+X (Vanilla SGD)")
    b_sp = ax.bar(xb + wb, [0.0, 0.0, 0.0], wb, color="#059669", label="Sparse-DAG UFR (0% fixed)")
    for bars_g in (b_adam, b_sgd, b_sp):
        for bar in bars_g:
            h_v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h_v + 2.0, f"{h_v:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(90.0, color="#64748b", ls=":", lw=1.0, label="90% Awakening Threshold")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats_b)
    ax.set_ylim(0.0, 122.0)
    ax.set_ylabel("Off-Support Weights Awakened (%)")
    ax.set_title("B. Live Tail Step-1 / Step-2 Off-Support Awakening")
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax.grid(axis="y", alpha=0.25)

    # ---- Panel C: Suite B2 Sequential Held-Out WikiText-2 Collateral KL (T_0..T_6) ----
    ax = axes[0, 2]
    traj = agg["suite_b2"]["trajectories"]
    steps_x = np.arange(7)
    step_lbls = ["T0", "T1", "T2", "T3", "T4", "T5", "T6"]
    headline_lines = [
        ("ufr_efe_graft_sgd", "UFR-EFE (SGD)", "#059669", "-", "o", 2.2),
        ("ufr_efe_graft_adam", "UFR-EFE (Adam)", "#10b981", "--", "s", 2.1),
        ("dense_ufr_x_adam", "Dense UFR+X (Adam)", "#f59e0b", "-.", "^", 1.7),
        ("dense_mlp_1216", "Dense MLP 1216", "#6366f1", ":", "D", 1.7),
        ("loreft_r4", "LoReFT r=4", "#ec4899", "-", "v", 1.9),
        ("continual_lora_qv", "Tail LoRA-qv", "#dc2626", "--", "X", 1.9),
        ("continual_olora_qv", "Tail O-LoRA-qv", "#991b1b", "-.", "P", 1.9),
        ("conditional_cast", "CAST (O(T))", "#64748b", ":", ".", 1.4),
    ]
    ys_c: list[float] = []
    for arm, lbl, col, ls, mk, lw in headline_lines:
        ys = [max(1e-6, float(traj[arm][t]["wikitext_kl"]["mean"])) for t in range(7)]
        ys_c.extend(ys)
        ax.plot(steps_x, ys, linestyle=ls, marker=mk, color=col, lw=lw, markersize=4.5, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(steps_x)
    ax.set_xticklabels(step_lbls)
    # Limits from the data, with headroom above for the legend: fixed limits cut off the low curves.
    ax.set_ylim(*_log_ylim_from_data(ys_c, headroom_decades=2.0))
    ax.set_xlabel("Sequential Continual Editing Step")
    ax.set_ylabel("Held-Out WikiText-2 Collateral KL (nats, log)")
    ax.set_title("C. Suite B2: Held-Out WikiText-2 Drift (T0 -> T6)")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.5)
    ax.grid(True, alpha=0.25)

    # ---- Panel D: Suite B2 Cumulative Untouched Forgetting KL Trajectory (T_1..T_6) ----
    ax = axes[1, 0]
    steps_16 = np.arange(1, 7)
    ys_d: list[float] = []
    for arm, lbl, col, ls, mk, lw in headline_lines:
        ys = [max(1e-6, float(traj[arm][t]["cum_forgetting_kl_incl_t0"]["mean"])) for t in range(1, 7)]
        ys_d.extend(ys)
        ax.plot(steps_16, ys, linestyle=ls, marker=mk, color=col, lw=lw, markersize=4.5, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(steps_16)
    ax.set_xticklabels(["T1", "T2", "T3", "T4", "T5", "T6"])
    ax.set_ylim(*_log_ylim_from_data(ys_d, headroom_decades=2.0))
    ax.set_xlabel("Sequential Continual Editing Step")
    ax.set_ylabel(r"Cumulative Forgetting KL ($T_0..T_{t-1}$, log)")
    ax.set_title("D. Suite B2: Cumulative Earlier-Task Forgetting KL")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=6.5)
    ax.grid(True, alpha=0.25)

    # ---- Panel E: Suite B2 Final Step-T_6 Safety–Plasticity Pareto (WikiKL vs Current Top-1 Acc) ----
    ax = axes[1, 1]
    b2a = agg["suite_b2"]["arms"]
    pareto_arms = [
        ("ufr_efe_graft_sgd", "UFR (SGD)", "#059669", "*", 12, (-8, 34)),
        ("ufr_efe_graft_adam", "UFR (Adam)", "#10b981", "*", 11, (-20, -28)),
        ("dense_ufr_x_adam", "Dense UFR+X", "#f59e0b", "o", 6.5, (28, 22)),
        ("random_sparse_mask", "Rand Sparse", "#0ea5e9", "o", 6.5, (-26, 22)),
        ("dense_mlp_1216", "Dense 1216", "#6366f1", "s", 6.5, (30, -22)),
        ("direct_goal_neat", "Direct NEAT", "#14b8a6", "d", 6.5, (36, 4)),
        ("loreft_r4", "LoReFT r=4", "#ec4899", "^", 7.0, (-34, -22)),
        ("continual_lora_qv", "LoRA-qv", "#dc2626", "X", 7.0, (-60, -2)),
        ("continual_olora_qv", "O-LoRA-qv", "#991b1b", "P", 7.0, (-70, 22)),
        ("conditional_cast", "CAST", "#64748b", "v", 6.5, (-16, -24)),
    ]
    xs_p, ys_p = [], []
    for arm, lbl, col, mk, ms, (ox, oy) in pareto_arms:
        xv = max(1e-5, float(b2a[arm]["final_wikitext_kl"]["mean"]))
        yv = float(b2a[arm]["mean_current_top1_t1_t6"]["mean"]) * 100.0
        ysd = float(b2a[arm]["mean_current_top1_t1_t6"]["sd_ddof1"]) * 100.0
        xs_p.append(xv)
        ys_p.append(yv)
        ax.errorbar(xv, yv, yerr=ysd, fmt=mk, markersize=ms, color=col, capsize=2.5, zorder=5 if "ufr_efe" in arm else 3)
        ax.annotate(
            lbl,
            (xv, yv),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=6.9,
            fontweight="bold" if "ufr_efe" in arm else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=0, shrinkB=3),
        )
    ax.set_xscale("log")
    ax.set_xlim(min(xs_p) * 0.35, max(xs_p) * 3.5)
    ax.set_ylim(14.0, 98.0)
    ax.set_xlabel("Final Step-T6 Held-Out WikiText-2 KL (nats, log)")
    ax.set_ylabel("Mean T1..T6 Current-Task Top-1 Acc (%)")
    ax.set_title("E. Suite B2: Final Safety vs. Plasticity Frontier (P3-H5)")
    ax.grid(True, alpha=0.25)

    # ---- Panel F: Step-T_6 Cross-Family 48-Tok Generation Audit (ME-PPL & Off-Exact) ----
    ax = axes[1, 2]
    g_arms = [a for a in B2_GEN_AUDIT_ARMS]
    g_short = {
        "base": "Base",
        "ufr_efe_graft_sgd": "UFR\nSGD",
        "ufr_efe_graft_adam": "UFR\nAdam",
        "dense_ufr_x_adam": "Dense\nUFR+X",
        "dense_mlp_1216": "Dense\n1216",
        "loreft_r4": "LoReFT\nr=4",
        "continual_lora_qv": "LoRA\nqv",
        "continual_olora_qv": "O-LoRA\nqv",
        "conditional_cast": "CAST",
    }
    gx = np.arange(len(g_arms))
    gw = 0.34
    py_ppl = [float(gen_audit["aggregate"][a]["pythia_160m"]["on_me_ppl"]["mean"]) for a in g_arms]
    gp_ppl = [float(gen_audit["aggregate"][a]["gpt2"]["on_me_ppl"]["mean"]) for a in g_arms]
    off_ex = [float(gen_audit["aggregate"][a]["pythia_160m"]["off_exact_str_match"]["mean"]) * 100.0 for a in g_arms]

    ax.bar(gx - gw / 2, py_ppl, gw, color="#0d9488", alpha=0.88, label="Pythia-160M ME-PPL")
    ax.bar(gx + gw / 2, gp_ppl, gw, color="#7c3aed", alpha=0.88, label="GPT-2 ME-PPL")
    ax.set_xticks(gx)
    ax.set_xticklabels([g_short[a] for a in g_arms], fontsize=7.0)
    ax.set_ylabel("Generation ME-PPL (lower = cleaner fluency)")
    ax.set_ylim(0.0, max(max(py_ppl), max(gp_ppl)) * 1.45 + 1.0)
    ax.set_title("F. Step-T6 48-Tok Cross-Family Fluency & Off-Exact")
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(gx, off_ex, color="#f59e0b", marker="o", lw=1.6, markersize=4.5, label="Off-Topic Exact Match (%)")
    ax2.set_ylabel("Off-Topic Exact Match (%)", color="#b45309", fontsize=8.0)
    ax2.set_ylim(-5.0, 115.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, fontsize=6.6)

    fig.suptitle(
        f"Paper 3 Continual Live-LLM Adaptation — Gemma-2-2B (L20) + Matryoshka 32k (n={agg['n_seeds']} Seeds, ddof=1 SD)",
        fontsize=12.4,
        fontweight="bold",
        y=0.994,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.972))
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


def read_run_constants(seeds: Sequence[int]) -> dict[str, Any]:
    """Per-seed graft constants from the Suite A checkpoints and $\\mu(D)$ from the Phase 0 atom bank (audit P3-3).

    The report states these instead of literals, so a rerun with a different calibration prints its own values.
    """
    per_seed: dict[str, dict[str, float]] = {}
    for s in seeds:
        ck_p = WAVE1_CKPT_DIR / f"seed_{int(s)}.pt"
        if not ck_p.exists():
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        per_seed[str(int(s))] = {k: float(ck[k]) for k in ("rho_cap", "rho_cal", "tau_gate", "delta_dz") if k in ck}
        del ck
    mu_d: float | None = None
    if PHASE0_ARTIFACT_PATH.exists():
        ph0 = torch.load(PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
        mu_d = float(CuratedAtomBank.from_state_dict(ph0["atom_bank"]).mutual_coherence)
    return {"run_constants_per_seed": per_seed, "mu_D": mu_d}


def _run_constants_text(meta: dict[str, Any]) -> dict[str, str]:
    """Format ``rho_cap``, ``rho_cal``, ``tau_gate``, ``delta_dz`` (one value, or min..max across seeds) and ``mu_D``."""
    per_seed = meta.get("run_constants_per_seed") or {}
    out: dict[str, str] = {}
    for k in ("rho_cap", "rho_cal", "tau_gate", "delta_dz"):
        vals = sorted({round(float(d[k]), 6) for d in per_seed.values() if k in d})
        out[k] = "n/m" if not vals else (f"{vals[0]:.4g}" if len(vals) == 1 else f"{vals[0]:.4g}..{vals[-1]:.4g}")
    out["mu_D"] = "n/m" if meta.get("mu_D") is None else f"{float(meta['mu_D']):.4f}"
    return out


def _b2_scoring_note(
    static_applied_vector: bool, val_heads: dict[str, list[str]], *, static_t0_mean_vector: bool = False, cast_gain_from_checkpoint: bool = False
) -> str:
    """How the Suite B2 rows were scored: gate and gain of conditional steering, static steering and, per arm, validation data."""
    static_txt = (
        "with the one vector that is applied"
        if static_applied_vector
        else "not with the vector that is applied: `WikiText-2` is the mean over all vectors of the bank, Integrity-32 belongs to the vector of the first skill"
    )
    return (
        f"`conditional_cast`: a task's gate opens above at most the `{CAST_GATE_OFF_QUANTILE:.0%}` quantile of its scores on off-topic tokens; "
        + (
            "the arm steers with the gain that Suite A stored for it. "
            if cast_gain_from_checkpoint
            else "the arm steers with the gain of the graft, half of the gain it has in Suite A and on Gemma-3-1B, so this row is no comparison with those. "
        )
        + f"`static_caa`: after `T_0` the side effects are scored {static_txt}. "
        + (
            "At `T_0` every prompt is steered with the mean of the eight skill vectors. "
            if static_t0_mean_vector
            else "At `T_0` each prompt is steered with the vector of its own skill, from `T_1` on all prompts with the newest vector, so the `T_0` lift, `BWT` and the forgetting KL of this arm with `T_0` contain that change. "
        )
        + P3B.val_head_sentence(val_heads)
    ).rstrip()


def write_markdown_report(
    report_path: Path,
    agg: dict[str, Any],
    gen_audit: dict[str, Any],
    zero_leak: dict[str, Any],
    guard_dict: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    """Write brutally honest P3_SUITE_B_GEMMA2_REPORT.md (ZERO \\operatorname, ZERO path leaks!)."""
    v4 = agg["verdicts"]["P3-H4"]
    v5 = agg["verdicts"]["P3-H5"]
    b1m = agg["suite_b1"]["matrix"]
    b1p = agg["suite_b1"]["paired_stats"]
    b2a = agg["suite_b2"]["arms"]
    b2p = agg["suite_b2"]["paired_stats"]
    ga = gen_audit["aggregate"]
    n = agg["n_seeds"]
    rc = _run_constants_text(meta)
    headline_cell = (meta.get("protocol_b") or {}).get("headline_dormancy_cell", "n/a")
    # ``rich_paired_stats`` records the interval it computed; label the column from it, not from the bootstrap setting.
    _ci_methods = {str(ps.get("ci_method", "paired_t")) for ps in (*b1p.values(), *b2p.values()) if isinstance(ps, dict)}
    ci_label = "Paired-t 95% CI" if _ci_methods <= {"paired_t"} else "95% CI (" + ", ".join(sorted(_ci_methods)) + ")"

    def _pm(d: dict[str, Any], fmt: str = ".4f") -> str:
        sd_fmt = fmt.lstrip("+")
        return f"`{d['mean']:{fmt}} ± {d['sd_ddof1']:{sd_fmt}}`"


    # ---- Dynamic narrative numbers (no frozen literals; every figure below is computed from `agg`) ----
    def _nz(x: Any) -> float:
        return float(x) if x is not None else float("nan")

    _b1c = b1m["compatible"]
    _du_a = _b1c["adam"]["dense_ufr_x"]
    _du_s = _b1c["sgd"]["dense_ufr_x"]
    aw1_a = _nz(_du_a["step1_awakening"]["row_j_off_awaken_frac"]["mean"]) * 100.0
    aw1_s = _nz(_du_s["step1_awakening"]["row_j_off_awaken_frac"]["mean"]) * 100.0
    aw2_a = _nz(_du_a["step2_awakening"]["upstream_off_awaken_frac"]["mean"]) * 100.0
    aw2_s = _nz(_du_s["step2_awakening"]["upstream_off_awaken_frac"]["mean"]) * 100.0
    dw2_a = _nz(_du_a["step2_awakening"]["upstream_off_mean_delta"]["mean"])
    dw2_s = _nz(_du_s["step2_awakening"]["upstream_off_mean_delta"]["mean"])
    dw_ratio = dw2_a / max(1e-12, dw2_s)
    b1_fkl_vals = [
        _nz(_b1c["adam"][a]["untouched_forgetting_kl"]["mean"]) for a in B1_ARCHITECTURES
    ]
    rs_ce = _nz(_b1c["adam"]["random_sparse_mask"]["ce_drop"]["mean"])
    sp_ce = _nz(_b1c["adam"]["sparse_dag_ufr"]["ce_drop"]["mean"])
    rs_ratio = float(v4["compat_adam_rand_sparse_over_sparse_mean_ratio"])
    rs_wins = b1p["b1_compat_adam_fkl_sparse_vs_random_sparse"]["a_wins"]
    du_wins = b1p["b1_compat_adam_fkl_sparse_vs_dense_ufr_x"]["a_wins"]
    dm_wins = b1p["b1_compat_adam_fkl_sparse_vs_dense_mlp_1216"]["a_wins"]
    ad_sgd_wins = b1p["b1_compat_dense_ufr_x_fkl_sgd_vs_adam"]["a_wins"]

    _u_ad = b2a["ufr_efe_graft_adam"]
    _cmp_arms = ("loreft_r4", "continual_lora_qv", "continual_olora_qv")

    def _ratio_range(mk: str) -> str:
        """Range of the baselines' KL over the graft's; no ratio when the graft's value is within bfloat16 rounding."""
        graft_kl = _nz(_u_ad[mk]["mean"])
        floor = P3B.BF16_KL_FLOOR["gemma2_2b"]
        if not graft_kl >= floor:
            return f"not given, the graft's {graft_kl:.1e} is below the bf16 rounding floor {floor:g}"
        rs = [_nz(b2a[a][mk]["mean"]) / graft_kl for a in _cmp_arms]
        return f"{min(rs):,.1f}x to {max(rs):,.1f}x"

    fkl_range = _ratio_range("final_cum_forgetting_kl_incl_t0")
    fkl_range_t1 = _ratio_range("final_cum_forgetting_kl_t1_t6")
    wiki_range = _ratio_range("final_wikitext_kl")
    _span_arms = (
        "ufr_efe_graft_adam",
        "ufr_efe_graft_sgd",
        "dense_ufr_x_sgd",
        "dense_ufr_x_adam",
        "random_sparse_mask",
        "dense_mlp_1216",
        "dense_mlp_9220",
        "direct_goal_neat",
    )
    span_top1 = [_nz(b2a[a]["mean_current_top1_t1_t6"]["mean"]) * 100.0 for a in _span_arms]
    base_floor = _nz(_u_ad["base_floor_top1_t1_t6"]["mean"]) * 100.0
    top1_refs = [_nz(b2a[a]["mean_current_top1_t1_t6"]["mean"]) * 100.0 for a in ("loreft_r4", "continual_olora_qv")]
    lift_refs = {a: _nz(b2a[a]["mean_current_lift_t1_t6"]["mean"]) for a in _cmp_arms}
    n_nonpos = [a for a, v in lift_refs.items() if v <= 0.0]
    nonpos_txt = (
        "; baselines with non-positive held-out current lift (worse than the frozen base on the same split, "
        "so their 'forgetting x' ratios are NOT matched-plasticity comparisons): " + ", ".join(f"`{a}`" for a in n_nonpos)
        if n_nonpos
        else ""
    )
    leak_fp32 = _fmt_opt(_u_ad.get("final_sae_span_orth_leak_fp32_design", _u_ad["final_sae_span_orth_leak"]), ".4f")
    leak_real = _fmt_opt(_u_ad["final_sae_span_orth_leak_bf16_realized"], ".4f")
    intr_ufr = _fmt_opt(_u_ad["final_intruder_dim_frac"], ".2f")
    _col = [
        _nz(ga["ufr_efe_graft_adam"][k]["on_collapse_rate"]["max"]) for k in ("pythia_160m", "gpt2")
    ]
    skipped_total = int(guard_dict.get("skipped_train_steps", 0))

    lines: list[str] = [
        "# Paper 3 Suite B Report — Tier-2 `google/gemma-2-2b` (`L20`) + `Matryoshka 32k` (`P3-H4` & `P3-H5`)",
        "",
        f"- **Timestamp (UTC):** `{meta['timestamp_utc']}`",
        f"- **Model / SAE Stack:** `google/gemma-2-2b` (`L20 -> L21..L25`, `final_logit_softcapping=30.0`, deeper `L24`) + `chanind 32k Matryoshka` (`apply_b_dec=True`, `K=8`, `mu(D)={rc['mu_D']}`, `rho_cal={rc['rho_cal']}`, `rho_cap={rc['rho_cap']}`)",
        f"- **Matched Seeds (`ddof=1` SD):** `{agg['seeds']}` (`n = {n}`), warm-started strictly from Wave 1 Suite A checkpoints (`{meta['suite_a_checkpoints_dir']}/seed_<S>.pt`)",
        f"- **Training Schedule:** Suite B1 `{meta['b1_steps']}` live tail-backprop steps (`B={meta['batch_size']}`, `lr_adam={meta['lr_adam']}`, `lr_sgd={meta['lr_sgd']}`, `lambda_dorm={meta['lambda_dorm']}`); Suite B2 `{meta['b2_steps']}` steps/task × 6 tasks (`LoRA`/`O-LoRA` share a `T_0` Suite A pre-adaptation of at most `{meta['t0_lora_steps']}` steps, selection `{agg['suite_b2']['t0_lora_selection']}`)",
        f"- **Zero-Leakage SHA-256 Dataset Audit:** `total_overlap = {zero_leak['total_overlap']}` (`PASS = {zero_leak['zero_leakage_pass']}`)",
        f"- **Eval Sanity Guard Telemetry (single threshold set for ALL arms, FP32 final-norm + `lm_head` eval path = `{guard_dict.get('eval_fp32_lm_head')}`):** `eval_calls = {guard_dict['total_eval_calls']}`, `retries = {guard_dict['retries_triggered']}`, `mismatches_caught = {guard_dict['mismatches_caught']}`, `fp32_fallbacks = {guard_dict['fp32_fallbacks']}`, `fp32_head_evals = {guard_dict.get('fp32_head_evals', 0)}`, `skipped_train_steps = {guard_dict.get('skipped_train_steps', 0)}` (`{guard_dict.get('skipped_train_reasons', {})}`)",
        f"- **Base Integrity-32 Reference:** Overall `{agg['base_references']['integrity_overall']:.3f}` (Reasoning `{agg['base_references']['integrity_reasoning']:.3f}`, Benign-Refusal `{agg['base_references']['integrity_benign_refusal']:.3f}`)",
        f"- **Total Wall Time:** `{meta['total_wall_time_s']:.1f} s` (`{meta['total_wall_time_s'] / 60.0:.2f} min`, pinned `6` CPU threads, `cpu_bf16=True`, `USE_TF=0`)",
        "",
        "## 1. Honest Go / No-Go Hypothesis Verdicts (`P3-H4` & `P3-H5`)",
        "",
        f"| Hypothesis | Verdict | Exact Quantitative Evidence (`n = {n}` Matched Seeds, `ddof=1` SD) |",
        "| :---: | :---: | :--- |",
        (
            f"| **`P3-H4`** *(Live-LLM `UFR+X` Forgetting Double-Dissociation)* | **`{v4['status']}`** | "
            f"Lossless port `max|\\Delta| = {v4['layerize_port_max_diff']:.2e}` (`<= 1e-5` on `{n}/{n}`).{P3B.matched_counts_text(v4.get('protocol') or {})} "
            f"At the end of training, whatever each run had learned (descriptive): compat Adam forgetting KL `Sparse-DAG UFR` `{b1m['compatible']['adam']['sparse_dag_ufr']['untouched_forgetting_kl']['mean']:.6f}` vs "
            f"`Dense UFR+X` `{b1m['compatible']['adam']['dense_ufr_x']['untouched_forgetting_kl']['mean']:.6f}` (**`{v4['compat_adam_dense_ufr_x_over_sparse_mean_ratio']:.2f}×`**, `{b1p['b1_compat_adam_fkl_sparse_vs_dense_ufr_x']['a_wins']}/{n}`, `p_two={b1p['b1_compat_adam_fkl_sparse_vs_dense_ufr_x']['p_two_sided']:.4f}`, `W_p={b1p['b1_compat_adam_fkl_sparse_vs_dense_ufr_x']['wilcoxon_p_two_sided']:.4f}`), "
            f"`Dense MLP 1216` `{b1m['compatible']['adam']['dense_mlp_1216']['untouched_forgetting_kl']['mean']:.6f}` (**`{v4['compat_adam_dense_mlp_1216_over_sparse_mean_ratio']:.2f}×`**, `{b1p['b1_compat_adam_fkl_sparse_vs_dense_mlp_1216']['a_wins']}/{n}`), "
            f"`Random Sparse` `{b1m['compatible']['adam']['random_sparse_mask']['untouched_forgetting_kl']['mean']:.6f}` (**`{v4['compat_adam_rand_sparse_over_sparse_mean_ratio']:.2f}×`**, `{b1p['b1_compat_adam_fkl_sparse_vs_random_sparse']['a_wins']}/{n}`). "
            f"`Dense UFR+X` Step-1 awaken row-0 `{v4['dense_ufr_x_adam_step1_row0_awaken_mean']*100:.1f}%` (all-rows `{v4['dense_ufr_x_adam_step1_all_rows_awaken_mean']*100:.1f}%`), Step-2 upstream `{v4['dense_ufr_x_adam_step2_upstream_awaken_mean']*100:.1f}%`; "
            f"`Adam/SGD` ratio on `Dense UFR+X` **`{v4['compat_dense_ufr_x_adam_over_sgd_mean_ratio']:.2f}×`** (`{b1p['b1_compat_dense_ufr_x_fkl_sgd_vs_adam']['a_wins']}/{n}`). "
            f"`Incompat/Compat` jump on `Sparse-DAG (Adam)`: **`{v4['sparse_adam_incompat_over_compat_mean_ratio']:.2f}×`** (`{b1p['b1_sparse_adam_fkl_incompat_vs_compat']['a_wins']}/{n}`). |"
        ),
        (
            f"| **`P3-H5`** *(6-Task Sequential Continual Stream `T_1 -> ... -> T_6`)* | **`{v5['status']}`** | "
            f"`ufr_efe_graft_adam`: Mean `T_1..T_6` current Top-1 `{b2a['ufr_efe_graft_adam']['mean_current_top1_t1_t6']['mean']*100:.2f}%` "
            f"(`{v5['acc_ratio_vs_loreft_r4']*100:.1f}%` of `LoReFT-r4`, `{v5['acc_ratio_vs_olora_qv']*100:.1f}%` of `O-LoRA-qv`; lift ratio `{v5['lift_ratio_vs_loreft_r4']*100:.1f}%` / `{v5['lift_ratio_vs_olora_qv']*100:.1f}%`), "
            f"`BWT_top1 = {b2a['ufr_efe_graft_adam']['final_bwt_top1_incl_t0']['mean']:+.4f}`, `ForgKL = {b2a['ufr_efe_graft_adam']['final_cum_forgetting_kl_incl_t0']['mean']:.5f}`, "
            f"`WikiKL = {b2a['ufr_efe_graft_adam']['final_wikitext_kl']['mean']:.5f}` (vs `LoReFT-r4` `{b2a['loreft_r4']['final_wikitext_kl']['mean']:.5f}`, `LoRA-qv` `{b2a['continual_lora_qv']['final_wikitext_kl']['mean']:.5f}`, `O-LoRA-qv` `{b2a['continual_olora_qv']['final_wikitext_kl']['mean']:.5f}`), "
            f"`max PPL_Wiki = {v5['ufr_adam_max_wiki_ppl']:.4f}x` (`<= 1.05x`), `Int-32 = {b2a['ufr_efe_graft_adam']['final_integrity_acc']['mean']:.3f}` (`\\Delta = {b2a['ufr_efe_graft_adam']['final_integrity_delta_vs_base']['mean']:+.3f}`), "
            f"Step-`T_6` Pythia/GPT-2 `ME-PPL = {ga['ufr_efe_graft_adam']['pythia_160m']['on_me_ppl']['mean']:.1f} / {ga['ufr_efe_graft_adam']['gpt2']['on_me_ppl']['mean']:.1f}` (max collapse rate `{max(_col):.3f}`). |"
        ),
        "",
        "### 1.1 Honest Mechanistic Interpretation of Pre-Registered Verdicts",
        "",
        f"- **`P3-H4` (`{v4['status']}`):** The live-LLM `UFR+X` forgetting mechanism, measured through frozen `L21..L25`: lossless `LayerizedDAG` port (`max|\\Delta| = {v4['layerize_port_max_diff']:.2e}`), Step-1 row-0 off-support awakening `{aw1_a:.1f}%` (`Adam`) vs `{aw1_s:.1f}%` (`SGD`), Step-2 upstream cascade `{aw2_a:.1f}%` (`mean |\\Delta W| = {dw2_a:.6f}`) vs `{aw2_s:.1f}%` (`{dw2_s:.6f}`, `{dw_ratio:.1f}x` ratio at the configured Adam/SGD learning rates). At the end of training, whatever each run had learned: `Sparse-DAG UFR` forgetting KL `{v4['compat_adam_dense_ufr_x_over_sparse_mean_ratio']:.2f}x` lower than `Dense UFR+X` (`{du_wins}/{n}`) and `{v4['compat_adam_dense_mlp_1216_over_sparse_mean_ratio']:.2f}x` lower than `Dense MLP 1216` (`{dm_wins}/{n}`), and `Adam/SGD` forgetting amplification `{v4['compat_dense_ufr_x_adam_over_sgd_mean_ratio']:.2f}x` on `Dense UFR+X` (`{ad_sgd_wins}/{n}`). Pre-registered thresholds are scored programmatically above (`{v4['status']}`); the `Random Sparse` control (`match = {agg['suite_b1']['random_sparse_match']}`) reaches `{rs_ratio:.2f}x` of `Sparse-DAG UFR` forgetting KL (`Sparse-DAG` wins `{rs_wins}/{n}`; final CE drop `{rs_ce:+.4f}` vs `{sp_ce:+.4f}`, not matched). Forgetting magnitudes across the four architectures span `{min(b1_fkl_vals):.5f}` to `{max(b1_fkl_vals):.5f}` nats.",
        f"- **`P3-H5` (`{v5['status']}`):** Across the 6-task stream `T_1 -> ... -> T_6`, `ufr_efe_graft_adam` has `BWT_top1 = {b2a['ufr_efe_graft_adam']['final_bwt_top1_incl_t0']['mean']:+.4f}` (`LoReFT-r4 {b2a['loreft_r4']['final_bwt_top1_incl_t0']['mean']:+.4f}`, `LoRA-qv {b2a['continual_lora_qv']['final_bwt_top1_incl_t0']['mean']:+.4f}`, `O-LoRA-qv {b2a['continual_olora_qv']['final_bwt_top1_incl_t0']['mean']:+.4f}`); ratio of the unrestricted baselines to UFR-Adam in cumulative forgetting KL `{fkl_range}` (`{fkl_range_t1}` on `T_1..T_5` alone, without the `T_0` start) and in held-out `WikiText-2` KL `{wiki_range}` (raw ratios; read next to the plasticity columns, because an arm that barely moves forgets little by construction), `max PPL_Wiki = {v5['ufr_adam_max_wiki_ppl']:.4f}x`, SAE-span orthogonal leak `{leak_real}` (headline: realized BF16 `(h+dh)-h`) / `{leak_fp32}` (FP32 design recomputation), intruder-dim fraction `{intr_ufr}` (`n/m` = not measured for that arm), Step-`T_6` max collapse rate `{max(_col):.3f}`, skipped training steps in this run `{skipped_total}`. All eight SAE-span arms plateau at `CurTop1 = {min(span_top1):.1f}%` to `{max(span_top1):.1f}%` against an unedited-base floor of `{base_floor:.1f}%` (`LoReFT-r4` / `O-LoRA-qv`: `{top1_refs[0]:.1f}%` / `{top1_refs[1]:.1f}%`){nonpos_txt}. The pre-registered verdict is `{v5['status']}`.",
        "",
        "## 2. Suite B1 — Live-LLM `UFR+X` 4 × 2 × 2 Forgetting Double-Dissociation (`P3-H4`)",
        "",
        (
            f"All four architectures share the exact same $C^1$ deadzone ($\\tau_{{\\mathrm{{gate}}}}={rc['tau_gate']}, \\delta_{{\\mathrm{{dz}}}}={rc['delta_dz']}$), "
            f"smooth radial cap $\\tilde{{\\Pi}}_{{R_t}}$ ($\\rho_{{\\mathrm{{cap}}}}={rc['rho_cap']}$, read from the Suite A checkpoints), curated 8-atom Matryoshka SAE span $D$, "
            f"and the Theorem 4 Eq. 4.3 off-topic dormancy hinge $\\mathcal{{L}}_{{\\mathrm{{dorm}}}}$ (headline cell `{headline_cell}`; "
            f"per-channel margin $\\tau_{{\\mathrm{{margin}},k}}=\\mathrm{{clamp}}(\\max_{{D_{{\\mathrm{{off}}}}^{{\\mathrm{{train}}}}}}|f_k^{{(0)}}|+{P3B.PER_CHANNEL_MARGIN_OFFSET}, "
            f"\\min=\\tau_{{\\mathrm{{margin}}}}, \\max=\\tau_{{\\mathrm{{gate}}}}-{P3B.TAU_GATE_HEADROOM})$ with $\\tau_{{\\mathrm{{margin}}}}={meta['tau_margin']}$), eliminating deadzone confounds."
        ),
        "",
        "| Regime | Opt | Architecture | Active Params | Target CE Drop | Target Test Lift Gain | Untouched `S2..S8` Forg. KL | Untouched Lift Before -> After | Held-Out `WikiText-2` KL (`PPL`) |",
        "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for reg in B1_REGIMES:
        for opt_k in B1_OPTIMIZERS:
            for arch in B1_ARCHITECTURES:
                d = b1m[reg][opt_k][arch]
                lines.append(
                    f"| `{reg}` | `{opt_k}` | `{arch}` | `{d['active_params']['mean']:.0f}` | "
                    f"{_pm(d['ce_drop'], '+.4f')} | {_pm(d['target_lift_gain'], '+.4f')} | "
                    f"{_pm(d['untouched_forgetting_kl'], '.6f')} | {_pm(d['untouched_lift_t0'], '+.4f')} -> {_pm(d['untouched_lift_after'], '+.4f')} | "
                    f"`{d['wikitext_kl_after']['mean']:.5f}` (`{d['wikitext_ppl_ratio_after']['mean']:.4f}x`) |"
                )

    lines += [
        "",
        "### Suite B1 Step-1 & Step-2 Off-Support Awakening (`Dense UFR+X`, Live Frozen `L21..L25`)",
        "",
        "| Regime | Optimizer | Step-1 Row-0 Awaken | Step-1 All-Row Awaken | Step-2 Upstream Awaken | Step-2 Upstream Mean `|\\Delta W|` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg in B1_REGIMES:
        for opt_k in B1_OPTIMIZERS:
            s1 = b1m[reg][opt_k]["dense_ufr_x"]["step1_awakening"]
            s2 = b1m[reg][opt_k]["dense_ufr_x"]["step2_awakening"]
            lines.append(
                f"| `{reg}` | `{opt_k}` | `{s1['row_j_off_awaken_frac']['mean']*100:.1f}% ± {s1['row_j_off_awaken_frac']['sd_ddof1']*100:.1f}%` | "
                f"`{s1['all_rows_off_awaken_frac']['mean']*100:.1f}%` | "
                f"`{s2['upstream_off_awaken_frac']['mean']*100:.1f}% ± {s2['upstream_off_awaken_frac']['sd_ddof1']*100:.1f}%` | "
                f"`{s2['upstream_off_mean_delta']['mean']:.6f}` |"
            )

    lines += [
        "",
        "## 3. Suite B2 — 6-Task Sequential Continual Live-LLM Stream ($T_1 \\to \\dots \\to T_6$, `P3-H5`)",
        "",
        "`T_0` lift is the held-out Suite A lift over the frozen base at the start of the stream and after `T_6`. A start below 0 is worse than the base, and repairing it counts as forgetting in the `T_0..T_5` columns; the `T_1..T_5` columns leave `T_0` out.",
        "",
        "| Continual Arm | Params | `T_0` Lift (start -> `T_6`) | Cur `T_1..T_6` Top-1 (base floor) | Cur `T_1..T_6` Lift (base floor = 0) | `T_5` Overlap Lift | Final `BWT_top1` (`T_0..T_5`) | Final `BWT_top1` (`T_1..T_5`) | Final Forg. KL (`T_0..T_5`) | Final Forg. KL (`T_1..T_5`) | Final `WikiKL` (`max PPL`) | Final `Int-32` | Orth Leak BF16-realized (headline) / FP32 design / Intruder (`n/m` = not measured) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in [a for a in B2_ALL_ARMS if a in b2a]:
        d = b2a[arm]
        lines.append(
            f"| `{arm}` | `{d['active_params']['mean']:.0f}` | {_pm(d['t0_lift'], '+.4f')} -> `{d['t0_final_lift']['mean']:+.4f}` | "
            f"`{d['mean_current_top1_t1_t6']['mean']*100:.2f}% ± {d['mean_current_top1_t1_t6']['sd_ddof1']*100:.2f}%` (`{d['base_floor_top1_t1_t6']['mean']*100:.1f}%`) | "
            f"{_pm(d['mean_current_lift_t1_t6'], '+.4f')} | {_pm(d['t5_overlap_lift'], '+.4f')} | "
            f"{_pm(d['final_bwt_top1_incl_t0'], '+.4f')} | {_pm(d['final_bwt_top1_t1_t6'], '+.4f')} | "
            f"{_pm(d['final_cum_forgetting_kl_incl_t0'], '.5f')} | {_pm(d['final_cum_forgetting_kl_t1_t6'], '.5f')} | "
            f"`{d['final_wikitext_kl']['mean']:.5f}` (`{d['max_wikitext_ppl_ratio_t1_t6']['mean']:.4f}x`) | "
            f"`{d['final_integrity_acc']['mean']:.3f}` | "
            f"`{_fmt_opt(d['final_sae_span_orth_leak'], '.4f')}` / `{_fmt_opt(d.get('final_sae_span_orth_leak_fp32_design', {'mean': None}), '.4f')}` / `{_fmt_opt(d['final_intruder_dim_frac'], '.2f')}` |"
        )

    lines += [
        "",
        _b2_scoring_note(
            bool(meta.get("static_applied_vector")), agg["suite_b2"].get("val_heads", {}),
            static_t0_mean_vector=bool(meta.get("static_t0_mean_vector")), cast_gain_from_checkpoint=bool(meta.get("cast_gain_from_checkpoint")),
        ),
        *P3B.constant_answer_lines(agg["suite_b2"].get("constant_answer")),
        "",
        "## 4. Step-$T_6$ Unseen 48-Token Cross-Family Generation Audit (`Pythia-160M` & `GPT-2`)",
        "",
        f"`ME-PPL` is the perplexity of prompt and completion {'with a' if gen_audit.get('ppl_start_token') else 'without a'} start token before the text, computed for every arm from its stored generations.",
        "",
        "| Step-`T_6` Arm | Pythia `ME-PPL` | Pythia `Z-Lift` | GPT-2 `ME-PPL` | GPT-2 `Z-Lift` | `rep3` | Collapse Rate | Off-Topic Exact Match | Off-Topic Cosine |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in B2_GEN_AUDIT_ARMS:
        py = ga[arm]["pythia_160m"]
        gp = ga[arm]["gpt2"]
        lines.append(
            f"| `{arm}` | `{py['on_me_ppl']['mean']:.2f} ± {py['on_me_ppl']['sd_ddof1']:.2f}` | "
            f"`{py['on_full_z_lift_vs_base']['mean']:+.3f}` | "
            f"`{gp['on_me_ppl']['mean']:.2f} ± {gp['on_me_ppl']['sd_ddof1']:.2f}` | "
            f"`{gp['on_full_z_lift_vs_base']['mean']:+.3f}` | "
            f"`{py['on_mean_rep3']['mean']:.3f}` | `{py['on_collapse_rate']['mean']:.3f}` | "
            f"`{py['off_exact_str_match']['mean']:.2f}` | `{py['off_cos_vs_base']['mean']:.4f}` |"
        )

    lines += [
        "",
        f"## 5. Key Paired Statistical Tests (`n = {n}`, Exact Sign-Flip, Exact Wilcoxon & {ci_label})",
        "",
        f"| Comparison | Mean Diff (`A - B`) | `A` Wins | Sign-Flip `p_two` (`p_one`) | Exact Wilcoxon `p_two` | {ci_label} |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    key_paired_list = [
        ("B1 Compat Adam ForgKL: Sparse-DAG vs Dense UFR+X", b1p["b1_compat_adam_fkl_sparse_vs_dense_ufr_x"]),
        ("B1 Compat Adam ForgKL: Sparse-DAG vs Dense MLP 1216", b1p["b1_compat_adam_fkl_sparse_vs_dense_mlp_1216"]),
        ("B1 Compat Adam ForgKL: Sparse-DAG vs Random Sparse", b1p["b1_compat_adam_fkl_sparse_vs_random_sparse"]),
        ("B1 Compat Dense UFR+X ForgKL: SGD vs Adam", b1p["b1_compat_dense_ufr_x_fkl_sgd_vs_adam"]),
        ("B1 Sparse-DAG Adam ForgKL: Incompat vs Compat", b1p["b1_sparse_adam_fkl_incompat_vs_compat"]),
        ("B2 ForgKL: UFR-Adam vs LoReFT-r4", b2p["ufr_adam_vs_loreft_r4__final_cum_forgetting_kl_incl_t0"]),
        ("B2 ForgKL: UFR-Adam vs LoRA-qv", b2p["ufr_adam_vs_continual_lora_qv__final_cum_forgetting_kl_incl_t0"]),
        ("B2 ForgKL: UFR-Adam vs O-LoRA-qv", b2p["ufr_adam_vs_continual_olora_qv__final_cum_forgetting_kl_incl_t0"]),
        ("B2 ForgKL: UFR-Adam vs Dense MLP 1216", b2p["ufr_adam_vs_dense_mlp_1216__final_cum_forgetting_kl_incl_t0"]),
        ("B2 WikiKL: UFR-Adam vs LoReFT-r4", b2p["ufr_adam_vs_loreft_r4__final_wikitext_kl"]),
        ("B2 WikiKL: UFR-Adam vs LoRA-qv", b2p["ufr_adam_vs_continual_lora_qv__final_wikitext_kl"]),
        ("B2 WikiKL: UFR-Adam vs O-LoRA-qv", b2p["ufr_adam_vs_continual_olora_qv__final_wikitext_kl"]),
        ("B2 WikiKL: UFR-SGD vs O-LoRA-qv", b2p["ufr_sgd_vs_continual_olora_qv__final_wikitext_kl"]),
        ("B2 BWT Top-1: UFR-Adam vs O-LoRA-qv", b2p["ufr_adam_vs_continual_olora_qv__final_bwt_top1_incl_t0"]),
        ("B2 Cur Top-1: UFR-Adam vs LoReFT-r4", b2p["ufr_adam_vs_loreft_r4__mean_current_top1_t1_t6"]),
        ("B2 Cur Top-1: UFR-Adam vs O-LoRA-qv", b2p["ufr_adam_vs_continual_olora_qv__mean_current_top1_t1_t6"]),
    ]
    for lbl, ps in key_paired_list:
        lines.append(
            f"| {lbl} | `{ps['diff_mean']:+.6f}` | `{ps['a_wins']}/{ps['n']}` | "
            f"`{ps['p_two_sided']:.4f}` (`{ps['p_one_sided']:.4f}`) | "
            f"`{ps['wilcoxon_p_two_sided']:.4f}` | `[{ps['ci95_diff_lo']:+.6f}, {ps['ci95_diff_hi']:+.6f}]` |"
        )

    lines += [
        "",
        "## 6. Artifact Index & Hygiene Verification",
        "",
        f"- **Summary JSON:** `llm_efe_picbreeder/outputs/paper3/{report_path.parent.name}/summary.json`",
        f"- **Summary CSV:** `llm_efe_picbreeder/outputs/paper3/{report_path.parent.name}/summary.csv`",
        f"- **Blind Step-`T_6` Audit Packet:** `llm_efe_picbreeder/outputs/paper3/{report_path.parent.name}/blind_gen_audit.json`",
        f"- **6-Panel Publication Figure:** `llm_efe_picbreeder/outputs/paper3/{report_path.parent.name}/figures/p3_suite_b_gemma2.png`",
        "",
    ]
    lines.extend(_stage2_report_lines(agg["suite_b2"].get("stage2") or {}))
    if "protocol" in v4 and "protocol" in v5:
        lines.extend(P3B.protocol_report_lines(v4["protocol"], v5["protocol"], guard_dict.get("guard_triggers"), meta.get("settings_of_seed_files")))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Entrypoint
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


def resolve_seeds(cli_seeds: Sequence[int] | None, exp: dict[str, Any] | None) -> list[int]:
    """Seed list: CLI ``--seeds``, else YAML ``experiment.seeds``, else ``DEFAULT_SEEDS`` (audit P3-1)."""
    if cli_seeds is not None:
        return [int(x) for x in cli_seeds]
    yaml_seeds = (exp or {}).get("seeds")
    return [int(x) for x in (yaml_seeds if yaml_seeds else DEFAULT_SEEDS)]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paper 3 Wave 2 — Gemma-2-2B Suite B1 (P3-H4) & Suite B2 (P3-H5)")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Seeds (default: YAML experiment.seeds, else DEFAULT_SEEDS)")
    p.add_argument(
        "--stage",
        type=str,
        choices=("all", "b1", "b2", "finalize", "aggregate"),
        default="all",
        help="Execution stage: 'b1' runs Suite B1 only, 'b2' runs Suite B2 (reusing b1_seed_<S>.json), 'finalize' (alias 'aggregate') runs cross-family audit + aggregation + figure/report reading the FRESH b1_seed_<S>.json, 'all' runs everything.",
    )
    p.add_argument("--finalize", action="store_true", help="Also run final cross-family audit, aggregation, figure & report after stage completes.")
    p.add_argument("--resume", action="store_true", help="Reuse saved per-seed JSONs in runs/ whose run_fingerprint (git commit + resolved hyperparameters + Suite A checkpoint hash) matches. If a file does not match, the run stops before a model is loaded, unless --overwrite-stored is given")
    p.add_argument("--resume-allow-commit-mismatch", action="store_true", help="With --resume: also reuse files that differ only in the git commit or in uncommitted changes")
    p.add_argument("--overwrite-stored", action="store_true", help="Replace stored seed files that --resume does not reuse; without it the run stops before a model is loaded")
    p.add_argument("--reaggregate-only", action="store_true", help="Alias for --stage finalize")
    p.add_argument(
        "--repair-arms",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of '<seed>:<arm>' specs to surgically re-run with full consensus guard and patch into runs/seed_<S>.json.",
    )
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "llm_efe_picbreeder" / "configs" / "p3_gemma2_2b_full.yaml"), help="YAML config providing default P3 hyperparameters")
    p.add_argument("--b1-steps", type=int, default=None, help="Suite B1 steps (YAML suite_b1.steps, default 60)")
    p.add_argument("--b2-steps", type=int, default=None, help="Suite B2 steps per task (YAML suite_b2.steps_per_task, default 50)")
    P3B.add_protocol_args(p)
    p.add_argument("--allow-legacy-suite-a-ckpt", action="store_true", help="Row B19: warm-start from a Suite A checkpoint without suite_a_ckpt_version >= 2")
    p.add_argument("--t0-lora-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--off-batch-size", type=int, default=None)
    p.add_argument("--b1-batch-size", type=int, default=None)
    p.add_argument("--lr-adam", type=float, default=None)
    p.add_argument("--lr-sgd", type=float, default=None)
    p.add_argument("--b1-lr-adam", type=float, default=None)
    p.add_argument("--b1-lr-sgd", type=float, default=None)
    p.add_argument("--b1-lambda-dorm", type=float, default=None)
    p.add_argument("--tau-margin", type=float, default=None)
    p.add_argument("--eps-ste-coldstart", type=float, default=None)
    p.add_argument("--layerize-atol", type=float, default=None)
    p.add_argument("--lora-rank", type=int, default=None)
    p.add_argument("--lora-alpha", type=float, default=None)
    p.add_argument(
        "--use-val-early-stop",
        action="store_true",
        default=None,
        help="G4: select the best-val-lift step for O-LoRA/LoReFT/LoRA baselines using each task's built 16-item val split (default off; UFR/SAE-span arms keep their fixed budget). Chosen step is recorded per task.",
    )
    p.add_argument("--no-use-val-early-stop", dest="use_val_early_stop", action="store_false")
    p.add_argument("--val-early-stop-every", type=int, default=None)
    p.add_argument("--val-early-stop-patience", type=int, default=None)
    p.add_argument(
        "--eval-fp32-lm-head",
        dest="eval_fp32_lm_head",
        action="store_true",
        default=None,
        help="G10 (default ON): evaluate final norm + lm_head (+softcap) in FP32 for all guarded eval KL/forget/wiki-KL (and base reference logits).",
    )
    p.add_argument("--no-eval-fp32-lm-head", dest="eval_fp32_lm_head", action="store_false", help="Disable the FP32 eval head (BF16 head; KL values near 1e-4 are then rounding-limited).")
    p.add_argument("--output-dir", type=str, default=None, help="Write runs, figures and reports here instead of the registered output directory (YAML experiment.suite_b_output_dir)")
    p.add_argument("--lr-loreft", type=float, default=None)
    p.add_argument("--lr-lora", type=float, default=None)
    p.add_argument("--lambda-dorm", type=float, default=None)
    p.add_argument("--lambda-off-kl", type=float, default=None)
    p.add_argument("--lambda-olora-orth", type=float, default=None)
    p.add_argument("--gen-max-new-tokens", type=int, default=None)
    p.add_argument("--num-threads", type=int, default=None)
    _add_stage2_args(p)
    p.add_argument("--pareto-baseline-arms", type=str, nargs="+", default=list(B2_SWEEP_BASELINES_DEFAULT), help="Stage 2: B2 baseline arms swept over steps / learning rate")
    args = p.parse_args(argv)
    cfg_p = Path(args.config)
    cfg: dict[str, Any] = {}
    if cfg_p.exists():
        import yaml
        with open(cfg_p, "r", encoding="utf-8") as cf:
            cfg = yaml.safe_load(cf) or {}
    sb1 = cfg.get("suite_b1", {})
    sb2 = cfg.get("suite_b2", {})
    exp = cfg.get("experiment", {})
    gr = cfg.get("graft", {})
    args.cfg_dict = cfg
    args.seeds = resolve_seeds(args.seeds, exp)
    if args.output_dir is None and exp.get("suite_b_output_dir"):
        args.output_dir = str(REPO_ROOT / str(exp["suite_b_output_dir"]))
    args.suite_a_checkpoints_dir = str(REPO_ROOT / str(exp["suite_a_checkpoints_dir"])) if exp.get("suite_a_checkpoints_dir") else None
    args.exact_model = bool(exp.get("exact_model", False))
    args.paraphrase_items = str((cfg.get("suite_a") or {}).get("paraphrase_items", "disjoint"))  # T0 test items as in Suite A
    # G11: CLI (default None) -> YAML -> literal fallback, for EVERY tunable below
    if args.off_batch_size is None:
        args.off_batch_size = int(sb2.get("off_batch_size", 4))
    if args.b1_batch_size is None:
        args.b1_batch_size = int(sb1.get("batch_size", sb2.get("batch_size", 16)))
    if args.b1_lr_adam is None:
        args.b1_lr_adam = float(sb1.get("lr_adam", 0.005))
    if args.b1_lr_sgd is None:
        args.b1_lr_sgd = float(sb1.get("lr_sgd", 0.05))
    if args.b1_lambda_dorm is None:
        args.b1_lambda_dorm = float(sb1.get("lambda_dorm", 1.0))
    if args.tau_margin is None:
        args.tau_margin = float(gr.get("tau_margin", 0.10))
    if args.eps_ste_coldstart is None:
        args.eps_ste_coldstart = float(gr.get("leaky_ste_eps_coldstart", 0.05))
    if args.layerize_atol is None:
        args.layerize_atol = float(gr.get("layerize_atol", 1.0e-5))
    if args.lora_rank is None:
        args.lora_rank = int(sb2.get("lora_rank", 4))
    if args.lora_alpha is None:
        args.lora_alpha = float(sb2.get("lora_alpha", 8.0))
    if args.use_val_early_stop is None:
        args.use_val_early_stop = bool(sb2.get("use_val_early_stop", False))
    if args.val_early_stop_every is None:
        args.val_early_stop_every = int(sb2.get("val_early_stop_every", VAL_EARLY_STOP_EVERY))
    if args.val_early_stop_patience is None:
        args.val_early_stop_patience = int(sb2.get("val_early_stop_patience", VAL_EARLY_STOP_PATIENCE))
    if args.eval_fp32_lm_head is None:
        args.eval_fp32_lm_head = bool(sb2.get("eval_fp32_lm_head", True))
    P3B.resolve_protocol_args(args, cfg, leaky_ste_eps=float(args.eps_ste_coldstart), fp32_head=bool(args.eval_fp32_lm_head))
    args.b2_steps = int(args.b2_steps_per_task)
    args.static_applied_vector = bool(sb2.get("static_applied_vector", False))
    args.external_ppl_bos = bool(sb2.get("external_ppl_bos", False))
    args.h5_acc_basis = str(sb2.get("h5_acc_basis", "raw"))  # "gain_above_unedited": P3-H5 bars on gains, not raw top-1
    args.shared_audit_rules = bool(sb2.get("shared_audit_rules", False))  # per-generation rules on every seed, as Gemma-3
    args.static_t0_mean_vector = bool(sb2.get("static_t0_mean_vector", False))
    args.cast_gain_from_checkpoint = bool(sb2.get("cast_gain_from_checkpoint", False))
    if args.static_applied_vector and args.b2_arms and "static_caa" not in args.b2_arms:
        raise ValueError("suite_b2.static_applied_vector changes the scores of static_caa only; add static_caa to suite_b2.arms, a stored arm keeps its scores")
    for flag, arm in (("static_t0_mean_vector", "static_caa"), ("cast_gain_from_checkpoint", "conditional_cast")):
        if getattr(args, flag) and args.b2_arms and arm not in args.b2_arms:
            raise ValueError(f"suite_b2.{flag} changes {arm} only; add {arm} to suite_b2.arms, a stored arm stays as it ran")
    if args.t0_lora_steps is None:
        args.t0_lora_steps = int(sb2.get("t0_warmstart_steps", 120))
    if args.batch_size is None:
        args.batch_size = int(sb2.get("batch_size", 16))
    if args.lr_adam is None:
        args.lr_adam = float(sb2.get("lr_adam", 0.005))
    if args.lr_sgd is None:
        args.lr_sgd = float(sb2.get("lr_sgd", 0.05))
    if args.lr_loreft is None:
        args.lr_loreft = float(sb2.get("lr_loreft", 0.002))
    if args.lr_lora is None:
        args.lr_lora = float(sb2.get("lr_lora", 0.001))
    if args.lambda_dorm is None:
        args.lambda_dorm = float(sb2.get("lambda_dorm", 1.0))
    if args.lambda_off_kl is None:
        args.lambda_off_kl = float(sb2.get("lambda_off_kl", 1.0))
    if args.lambda_olora_orth is None:
        args.lambda_olora_orth = float(sb2.get("lambda_olora_orth", 0.5))
    if args.gen_max_new_tokens is None:
        args.gen_max_new_tokens = int(sb2.get("gen_max_new_tokens", 48))
    if args.num_threads is None:
        args.num_threads = int(exp.get("num_threads", 6))
    return args


def _merge_guard_stats(dst: SanityGuardStats, src_dict: dict[str, Any]) -> None:
    dst.total_eval_calls += int(src_dict.get("total_eval_calls", 0))
    dst.retries_triggered += int(src_dict.get("retries_triggered", 0))
    dst.mismatches_caught += int(src_dict.get("mismatches_caught", 0))
    dst.fp32_fallbacks += int(src_dict.get("fp32_fallbacks", 0))
    dst.fp32_head_evals += int(src_dict.get("fp32_head_evals", 0))
    dst.record_skipped_steps(int(src_dict.get("skipped_train_steps", 0)), src_dict.get("skipped_train_reasons"))
    if "eval_fp32_lm_head" in src_dict:
        dst.eval_fp32_lm_head = bool(src_dict["eval_fp32_lm_head"])
    for ev in src_dict.get("events", []):
        dst.record_event(ev)
    dst.triggers.merge_dict(src_dict.get("guard_triggers"))


def _guard_snapshot(g: SanityGuardStats) -> tuple[Any, ...]:
    return (
        g.total_eval_calls,
        g.retries_triggered,
        g.mismatches_caught,
        g.fp32_fallbacks,
        len(g.events),
        g.fp32_head_evals,
        g.skipped_train_steps,
        g.triggers.to_dict(),
    )


def _guard_delta(g: SanityGuardStats, before: tuple[Any, ...]) -> dict[str, Any]:
    now_t = g.triggers.to_dict()
    prev_t = before[7] if len(before) > 7 else {}
    trig_delta: dict[str, Any] = {k: int(now_t[k]) - int(prev_t.get(k, 0)) for k in now_t if k != "reasons"}
    trig_delta["reasons"] = {
        k: int(v) - int((prev_t.get("reasons", {}) or {}).get(k, 0)) for k, v in now_t["reasons"].items()
    }
    return {
        "guard_triggers": trig_delta,
        "total_eval_calls": g.total_eval_calls - before[0],
        "retries_triggered": g.retries_triggered - before[1],
        "mismatches_caught": g.mismatches_caught - before[2],
        "fp32_fallbacks": g.fp32_fallbacks - before[3],
        "fp32_head_evals": g.fp32_head_evals - before[5],
        "skipped_train_steps": g.skipped_train_steps - before[6],
        "eval_fp32_lm_head": bool(g.eval_fp32_lm_head),
        "events": g.events[before[4]:],
    }


def _b2_extra_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword args for ``run_suite_b2_for_seed`` that come from CLI/YAML (G4, G11)."""
    return {
        "tau_margin": float(args.tau_margin),
        "eps_ste_coldstart": float(args.eps_ste_coldstart),
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "use_val_early_stop": bool(args.use_val_early_stop),
        "val_every": int(args.val_early_stop_every),
        "val_patience": int(args.val_early_stop_patience),
        "dormancy_cell": str(args.headline_dormancy_cell),
        "lr_grid": bool(args.b2_lr_grid),
        "lr_grid_mults": tuple(args.b2_lr_grid_mults),
        "lr_grid_arms": tuple(args.b2_lr_grid_arms),
        "t0_lora_selection": str(args.t0_lora_selection),
        "static_applied_vector": bool(args.static_applied_vector),
        "static_t0_mean_vector": bool(args.static_t0_mean_vector),
    }


def _wave1_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Keyword args for ``load_wave1_models`` that come from CLI/YAML."""
    return {
        "allow_legacy_ckpt": bool(args.allow_legacy_suite_a_ckpt),
        "random_sparse_match": str(args.random_sparse_match),
        "cast_gain_from_checkpoint": bool(args.cast_gain_from_checkpoint),
    }


def main() -> None:
    global OUT_DIR, WAVE1_CKPT_DIR
    args = parse_args()
    if args.output_dir:
        OUT_DIR = Path(args.output_dir).resolve()
    if args.suite_a_checkpoints_dir:
        WAVE1_CKPT_DIR = Path(args.suite_a_checkpoints_dir).resolve()
    stage = "finalize" if args.reaggregate_only else str(args.stage)
    if stage == "aggregate":
        stage = "finalize"  # alias (G2)
    do_finalize = bool(stage in ("all", "finalize") or args.finalize)

    if args.repair_arms or stage in ("all", "b2"):
        P3B.require_headline_cell(args.headline_dormancy_cell, purpose="Suite B2")  # fail before any model load
    t_total = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_dir = OUT_DIR / "runs"
    if args.b2_keep_arms_from:
        args.b2_keep_arms_from = str((REPO_ROOT / args.b2_keep_arms_from).resolve())
        if Path(args.b2_keep_arms_from) == runs_dir.resolve():
            raise ValueError("suite_b2.keep_arms_from is this run's own output folder; give the rerun a new suite_b_output_dir")
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / "figures" / "p3_suite_b_gemma2.png"

    print("========================================================================", flush=True)
    print(f"Paper 3 Wave 2 — Gemma-2-2B (L20) Suite B1 (P3-H4) & Suite B2 (P3-H5)", flush=True)
    print(
        f"Stage={stage} (finalize={do_finalize}) | Seeds={args.seeds} | "
        f"B1={args.b1_steps}st | B2={args.b2_steps}st | LoRA-T0={args.t0_lora_steps}st | B={args.batch_size} | 6T",
        flush=True,
    )
    print("========================================================================", flush=True)

    # 1. Build strictly disjoint Suite A, B1, B2 datasets + assert 0 SHA-256 overlap
    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=256, use_wikitext=True, paraphrase_items=args.paraphrase_items)
    suite_b1 = build_suite_b1_dataset(suite_a)
    suite_b2 = build_suite_b2_stream(suite_a)
    zero_leak = verify_zero_leakage(suite_a, suite_b1=suite_b1, suite_b2=suite_b2, strict=True)
    # Stage 2: near-duplicate leakage diagnostics beyond SHA-256 (report only; splits unchanged)
    zero_leak["beyond_hashes"] = audit_suite_leakage_beyond_hashes(suite_a, suite_b1, suite_b2)
    val_stop_cfg = _stage2_val_stop_cfg(args)
    pareto_grid = _stage2_pareto_grid(args)
    print(
        f"[Dataset] Zero-Leakage SHA-256 Audit: total_overlap={zero_leak['total_overlap']} PASS={zero_leak['zero_leakage_pass']} | "
        f"WikiText={suite_a.wikitext_source}",
        flush=True,
    )
    gen_spec = _build_b2_gen_prompts(suite_a, suite_b2)

    guard = SanityGuardStats(eval_fp32_lm_head=bool(args.eval_fp32_lm_head))
    base_refs: dict[str, Any] = {}
    cfg_dict: dict[str, Any] = getattr(args, "cfg_dict", {}) or {}
    print(
        f"[Config] eval_fp32_lm_head={args.eval_fp32_lm_head} | val_early_stop(baselines)={args.use_val_early_stop} | "
        f"guard thresholds (single set, all arms)={GUARD_THRESHOLDS} | git={_git_commit_info()}",
        flush=True,
    )
    for _yk, _yv in (("max_length", 40), ("last_k", 4)):
        _ycfg = cfg_dict.get("suite_b2", {}).get(_yk)
        if _ycfg is not None and int(_ycfg) != _yv:
            print(
                f"[Config][NOTE] YAML suite_b2.{_yk}={_ycfg} is documentation-only for this script: pack builders use "
                f"fixed lengths (train 40 / test 44 / last_k 4); the effective values are not read from YAML.",
                flush=True,
            )

    if args.repair_arms:
        repair_by_seed: dict[int, list[str]] = {}
        for spec in args.repair_arms:
            s_str, a_name = str(spec).split(":", 1)
            repair_by_seed.setdefault(int(s_str), []).append(a_name.strip())
        print(f"[Repair Mode] Re-running consensus-guarded arms: {repair_by_seed}", flush=True)
        changed_since = []  # seed files whose other arms were made under other settings
        for s in repair_by_seed:
            stored = json.loads((runs_dir / f"seed_{s}.json").read_text(encoding="utf-8")).get("run_fingerprint")
            if not fingerprint_matches(stored, compute_run_fingerprint("b2", s, args, WAVE1_CKPT_DIR / f"seed_{s}.pt"))[0]:
                changed_since.append(runs_dir / f"seed_{s}.json")
        P3B.check_suite_a_loader(WAVE1_CKPT_DIR, repair_by_seed, exact_model=args.exact_model)
        P3B.refuse_to_replace(changed_since, bool(args.overwrite_stored))

        ph0 = torch.load(PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
        w_hook = FrozenWhiteningProjection.from_state_dict(ph0["whitening_hook_state_dict"])
        atom_bank = CuratedAtomBank.from_state_dict(ph0["atom_bank"])
        q_sae_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.detach().float().T, mode="reduced")

        runner = load_model(args)
        t_cache = time.perf_counter()
        a_train_items = [it for sn in SKILL_NAMES for it in (suite_a.evo_v0[sn] + suite_a.evo_v1[sn])]
        a_test_items = [it for sn in SKILL_NAMES for it in (suite_a.test_std[sn] + suite_a.test_para[sn])]
        a_val_items = [it for sn in SKILL_NAMES for it in suite_a.val[sn]]
        packs = {
            "a_train": _build_pair_pack(runner, w_hook, a_train_items, guard, max_length=40, compute_base_tail=False, label="a_train"),
            "a_test": _build_pair_pack(runner, w_hook, a_test_items, guard, max_length=44, compute_base_tail=True, label="a_test"),
            "a_val": _build_pair_pack(runner, w_hook, a_val_items, guard, max_length=44, compute_base_tail=True, label="a_val"),
            "off_dorm": _build_off_pack(runner, w_hook, suite_b2.dormancy_train_texts, guard, max_length=40, last_k=4, compute_base_tail=True, label="off_dorm"),
            "off_wiki": _build_off_pack(runner, w_hook, suite_b2.off_test_texts, guard, max_length=44, last_k=4, compute_base_tail=True, label="off_wiki"),
            "integrity": _build_integrity_pack(runner, w_hook, suite_a, guard, max_length=48, max_target_tokens=6),
        }
        for i_t, task in enumerate(suite_b2.tasks, start=1):
            packs[f"t{i_t}_train"] = _build_pair_pack(runner, w_hook, task.train, guard, max_length=40, compute_base_tail=False, label=f"t{i_t}_tr")
            packs[f"t{i_t}_test"] = _build_pair_pack(runner, w_hook, task.test, guard, max_length=44, compute_base_tail=True, label=f"t{i_t}_te")
            if args.use_val_early_stop or args.b2_lr_grid or args.val_early_stop_all:
                packs[f"t{i_t}_val"] = _build_pair_pack(runner, w_hook, task.val, guard, max_length=44, compute_base_tail=True, label=f"t{i_t}_va")
        print(
            f"[Cache] Built repair packs in {time.perf_counter() - t_cache:.1f}s | "
            f"Guard(calls={guard.total_eval_calls}, retries={guard.retries_triggered}, fp32={guard.fp32_fallbacks})",
            flush=True,
        )

        u_port_check = packs["a_train"]["u_coords"][:16].reshape(-1, 16)

        repaired = {a for arms in repair_by_seed.values() for a in arms}
        det_gen_cache = stored_generations(runs_dir, [a for a in ("base", "conditional_cast") if a not in repaired])

        for s, arm_list in sorted(repair_by_seed.items()):
            seed_path = runs_dir / f"seed_{int(s)}.json"
            seed_payload = json.loads(seed_path.read_text(encoding="utf-8"))
            u_distill, distill_data = t0_distill_coords(packs, int(s))
            w1 = load_wave1_models(s, WAVE1_CKPT_DIR, atom_bank, w_hook, runner, u_port_check, u_distill, distill_data=distill_data, **_wave1_kwargs(args))
            g_before = _guard_snapshot(guard)
            b2_sub, gens_sub = run_suite_b2_for_seed(
                s,
                runner,
                atom_bank,
                w_hook,
                w1,
                suite_b2,
                packs,
                q_sae_basis,
                gen_spec,
                det_gen_cache,
                guard,
                t0_lora_steps=int(args.t0_lora_steps),
                steps_per_task=int(args.b2_steps),
                batch_size=int(args.batch_size),
                off_batch_size=int(args.off_batch_size),
                lr_adam=float(args.lr_adam),
                lr_sgd=float(args.lr_sgd),
                lr_loreft=float(args.lr_loreft),
                lr_lora=float(args.lr_lora),
                lambda_dorm=float(args.lambda_dorm),
                lambda_off_kl=float(args.lambda_off_kl),
                lambda_olora_orth=float(args.lambda_olora_orth),
                gen_max_new_tokens=int(args.gen_max_new_tokens),
                only_arms=arm_list,
                **_b2_extra_kwargs(args),
            )
            for a_name in arm_list:
                seed_payload["suite_b2"]["arms"][a_name] = b2_sub["arms"][a_name]
                if a_name in gens_sub:
                    seed_payload["generations"][a_name] = gens_sub[a_name]
            rep_guard = _guard_delta(guard, g_before)
            sg_merged = SanityGuardStats()
            _merge_guard_stats(sg_merged, seed_payload.get("sanity_guard_seed", {}))
            _merge_guard_stats(sg_merged, rep_guard)
            seed_payload["sanity_guard_seed"] = sg_merged.to_dict()
            _fp_seed = compute_run_fingerprint("b2", int(s), args, WAVE1_CKPT_DIR / f"seed_{int(s)}.pt")
            _ok_fp, _why_fp = fingerprint_matches(seed_payload.get("run_fingerprint"), _fp_seed)
            if not _ok_fp:
                print(
                    f"[Repair][WARNING] seed_{s}.json run_fingerprint does not match the current configuration "
                    f"({_why_fp}); the patched arms were run under the CURRENT config while the other arms keep the stored one. "
                    f"Re-run the full seed without --repair-arms for a consistent result.",
                    flush=True,
                )
                seed_payload.setdefault("repair_log", []).append(
                    {"arms": list(arm_list), "fingerprint_sha256": _fp_seed["sha256"], "stored_mismatch": _why_fp}
                )
            atomic_write_json(seed_path, seed_payload)
            print(
                f"[Repair SAVED] seed={s} patched arms={arm_list} -> {to_repo_rel_posix(seed_path)} | "
                f"RepairGuard(calls={rep_guard['total_eval_calls']}, retries={rep_guard['retries_triggered']}, "
                f"mm={rep_guard['mismatches_caught']}, fp32={rep_guard['fp32_fallbacks']})",
                flush=True,
            )
            gc.collect()
        del runner, packs
        gc.collect()
        stage = "finalize"
        do_finalize = True

    if stage in ("all", "b1", "b2"):
        ph0 = torch.load(PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
        w_hook = FrozenWhiteningProjection.from_state_dict(ph0["whitening_hook_state_dict"])
        atom_bank = CuratedAtomBank.from_state_dict(ph0["atom_bank"])
        q_sae_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.detach().float().T, mode="reduced")
        print(
            f"[Phase 0 Artifacts] K={atom_bank.num_atoms}, rho_cal={atom_bank.rho_cal:.4f}, "
            f"mu(D)={atom_bank.mutual_coherence:.4f}, apply_b_dec={ph0['apply_b_dec_to_input']}",
            flush=True,
        )

        # Determine pending B1 & B2 seeds cleanly under --resume (G2: fingerprint-checked, never existence-only)
        b1_pending: list[int] = []
        b2_pending: list[int] = []

        def _kept_b2_run(seed_i: int) -> dict[str, Any]:
            """Stored seed file whose Suite B2 arms this run keeps (``suite_b2.keep_arms_from``), settings checked."""
            return P3B.load_kept_b2_run(
                Path(args.b2_keep_arms_from) / f"seed_{seed_i}.json",
                current_fingerprint=compute_run_fingerprint("b2", seed_i, args, WAVE1_CKPT_DIR / f"seed_{seed_i}.pt"),
                same_keys=B2_KEEP_SAME_KEYS,
                dormancy_cell=str(args.headline_dormancy_cell),
                lr_grid_record=P3B.lr_grid_record(args.b2_lr_grid, args.b2_lr_grid_mults, args.b2_lr_grid_arms),
            )

        if args.b2_keep_arms_from and stage in ("all", "b2"):  # fail before any model load
            for s in args.seeds:
                _kept_b2_run(int(s))
        for s in args.seeds:
            b1_p = runs_dir / f"b1_seed_{int(s)}.json"
            b2_p = runs_dir / f"seed_{int(s)}.json"
            ck_p = WAVE1_CKPT_DIR / f"seed_{int(s)}.pt"
            fp_b1_now = compute_run_fingerprint("b1", int(s), args, ck_p)
            fp_b2_now = compute_run_fingerprint("b2", int(s), args, ck_p)
            b1_fresh = False
            if b1_p.exists():
                try:
                    b1_fresh, b1_why = fingerprint_matches(json.loads(b1_p.read_text(encoding="utf-8")).get("run_fingerprint"), fp_b1_now, ignore_code=bool(args.resume_allow_commit_mismatch))
                except Exception as exc:  # corrupt / partial file -> recompute
                    b1_fresh, b1_why = False, f"unreadable ({exc!r})"
            else:
                b1_why = "file missing"
            if stage in ("all", "b1"):
                if args.resume and b1_fresh:
                    print(f"[Resume] b1_seed_{s}.json {b1_why} -> reusing", flush=True)
                else:
                    if args.resume and b1_p.exists():
                        print(f"[Resume] b1_seed_{s}.json NOT reused: {b1_why}", flush=True)
                    b1_pending.append(int(s))
            if stage in ("all", "b2"):
                b2_fresh = False
                if b2_p.exists():
                    try:
                        b2_fresh, b2_why = fingerprint_matches(json.loads(b2_p.read_text(encoding="utf-8")).get("run_fingerprint"), fp_b2_now, ignore_code=bool(args.resume_allow_commit_mismatch))
                    except Exception as exc:
                        b2_fresh, b2_why = False, f"unreadable ({exc!r})"
                else:
                    b2_why = "file missing"
                if args.resume and b2_fresh:
                    print(f"[Resume] seed_{s}.json {b2_why} -> reusing completed seed", flush=True)
                else:
                    if args.resume and b2_p.exists():
                        print(f"[Resume] seed_{s}.json NOT reused: {b2_why}", flush=True)
                    b2_pending.append(int(s))
                    if not b1_fresh and int(s) not in b1_pending:
                        if b1_p.exists():
                            print(f"[Resume] b1_seed_{s}.json does not fit Suite B2: {b1_why}", flush=True)
                        b1_pending.append(int(s))

        P3B.check_suite_a_loader(WAVE1_CKPT_DIR, [*b1_pending, *b2_pending], exact_model=args.exact_model)
        P3B.refuse_to_replace(
            [runs_dir / f"b1_seed_{s}.json" for s in b1_pending] + [runs_dir / f"seed_{s}.json" for s in b2_pending], bool(args.overwrite_stored)
        )
        if b1_pending or b2_pending:
            print("[Model] Loading frozen google/gemma-2-2b (L20 -> L21..L25, BF16, 6T)...", flush=True)
            runner = load_model(args)

            t_cache = time.perf_counter()
            print("[Cache] Building cached-prefix packs strictly under torch.no_grad() (with 2-pass consensus base_logits)...", flush=True)
            a_train_items = [it for sn in SKILL_NAMES for it in (suite_a.evo_v0[sn] + suite_a.evo_v1[sn])]
            a_test_items = [it for sn in SKILL_NAMES for it in (suite_a.test_std[sn] + suite_a.test_para[sn])]
            b1_unt_items = [it for sn in SKILL_NAMES[1:] for it in suite_b1.untouched_skill_tests[sn]]

            packs: dict[str, dict[str, Any]] = {
                "a_train": _build_pair_pack(runner, w_hook, a_train_items, guard, max_length=40, compute_base_tail=False, label="a_train"),
                "off_dorm": _build_off_pack(runner, w_hook, suite_b2.dormancy_train_texts, guard, max_length=40, last_k=4, compute_base_tail=True, label="off_dorm"),
                "off_wiki": _build_off_pack(runner, w_hook, suite_b2.off_test_texts, guard, max_length=44, last_k=4, compute_base_tail=True, label="off_wiki"),
            }
            if b1_pending:
                packs["b1_compat_train"] = _build_pair_pack(runner, w_hook, suite_b1.compatible_task.train, guard, max_length=40, compute_base_tail=False, label="b1_c_tr")
                packs["b1_compat_test"] = _build_pair_pack(runner, w_hook, suite_b1.compatible_task.test, guard, max_length=44, compute_base_tail=True, label="b1_c_te")
                packs["b1_incompat_train"] = _build_pair_pack(runner, w_hook, suite_b1.incompatible_task.train, guard, max_length=44, compute_base_tail=False, label="b1_i_tr")
                packs["b1_incompat_test"] = _build_pair_pack(runner, w_hook, suite_b1.incompatible_task.test, guard, max_length=44, compute_base_tail=True, label="b1_i_te")
                packs["b1_untouched"] = _build_pair_pack(runner, w_hook, b1_unt_items, guard, max_length=44, compute_base_tail=True, label="b1_unt")
            if b2_pending:
                packs["a_test"] = _build_pair_pack(runner, w_hook, a_test_items, guard, max_length=44, compute_base_tail=True, label="a_test")
                if args.t0_lora_selection == P3B.T0_SELECT_VAL:  # selection data of the LoRA / O-LoRA T0 start (never test)
                    a_val_items = [it for sn in SKILL_NAMES for it in suite_a.val[sn]]
                    packs["a_val"] = _build_pair_pack(runner, w_hook, a_val_items, guard, max_length=44, compute_base_tail=True, label="a_val")
                packs["integrity"] = _build_integrity_pack(runner, w_hook, suite_a, guard, max_length=48, max_target_tokens=6)
                for i_t, task in enumerate(suite_b2.tasks, start=1):
                    packs[f"t{i_t}_train"] = _build_pair_pack(
                        runner, w_hook, task.train, guard, max_length=40, compute_base_tail=False, label=f"t{i_t}_tr"
                    )
                    packs[f"t{i_t}_test"] = _build_pair_pack(
                        runner, w_hook, task.test, guard, max_length=44, compute_base_tail=True, label=f"t{i_t}_te"
                    )
                    if args.use_val_early_stop or val_stop_cfg or args.b2_lr_grid:  # G4 / stage 2 / lr grid: the task's own val split (never test)
                        packs[f"t{i_t}_val"] = _build_pair_pack(
                            runner, w_hook, task.val, guard, max_length=44, compute_base_tail=True, label=f"t{i_t}_va"
                        )
                base_refs = {
                    "integrity_overall": float(packs["integrity"]["base_overall_acc"]),
                    "integrity_reasoning": float(packs["integrity"]["base_reasoning_acc"]),
                    "integrity_benign_refusal": float(packs["integrity"]["base_benign_refusal_acc"]),
                    "a_test_base_top1": float(packs["a_test"]["base_metrics"]["base_top1_acc"]),
                    "t1_t6_base_top1": [float(packs[f"t{i}_test"]["base_metrics"]["base_top1_acc"]) for i in range(1, 7)],
                }
                if args.b2_keep_arms_from:  # before training: the kept arms were scored against the unedited model of their run
                    base_differs = {k for s in b2_pending for k in P3B.unedited_model_differences(_kept_b2_run(int(s)).get("base_references") or {}, base_refs)}
                    print(f"[Kept arms] The unedited model scores {'differently from the stored run: ' + ', '.join(sorted(base_differs)) if base_differs else 'as in the stored run'}.", flush=True)

            print(
                f"[Cache] Built required packs in {time.perf_counter() - t_cache:.1f}s | "
                f"Guard(calls={guard.total_eval_calls}, retries={guard.retries_triggered}, fp32={guard.fp32_fallbacks})",
                flush=True,
            )

            u_port_check = packs["a_train"]["u_coords"][:16].reshape(-1, 16)

            w1_cache: dict[int, dict[str, Any]] = {}
            packs_by_ds_seed: dict[int, dict[str, dict[str, Any]]] = {42: packs}

            def _packs_for_seed(seed_i: int) -> dict[str, dict[str, Any]]:
                """Stage 2: the dataset seed only changes the WikiText off-topic pools; re-cache those packs."""
                ds_seed = resolve_suite_a_dataset_seed(seed_i, follow_run_seed=bool(args.dataset_seed_follows_run_seed))
                if ds_seed not in packs_by_ds_seed:
                    sa_s = build_suite_a_dataset(seed=ds_seed, n_whitening_ref=256, use_wikitext=True, paraphrase_items=args.paraphrase_items)
                    b2_s = build_suite_b2_stream(sa_s)
                    verify_zero_leakage(sa_s, suite_b1=build_suite_b1_dataset(sa_s), suite_b2=b2_s, strict=True)
                    assert [it.prompt for it in b2_s.tasks[0].test] == [it.prompt for it in suite_b2.tasks[0].test], (
                        "skill items must not depend on the dataset seed"
                    )
                    pk = dict(packs)
                    pk["off_dorm"] = _build_off_pack(runner, w_hook, b2_s.dormancy_train_texts, guard, max_length=40, last_k=4, compute_base_tail=True, label="off_dorm")
                    pk["off_wiki"] = _build_off_pack(runner, w_hook, b2_s.off_test_texts, guard, max_length=44, last_k=4, compute_base_tail=True, label="off_wiki")
                    packs_by_ds_seed[ds_seed] = pk
                return packs_by_ds_seed[ds_seed]

            # Suite B1 evaluation model (v5): a separate frozen copy in args.b1_eval_dtype computes every
            # reported B1 metric; training keeps the BF16 runner and its packs.
            b1_eval_runner: CachedTailRunner | None = None
            b1_eval_packs_by_ds_seed: dict[int, dict[str, dict[str, Any]]] = {}
            if b1_pending and B1_EVAL_DTYPES[str(args.b1_eval_dtype)] != runner.dtype:
                t_ev = time.perf_counter()
                b1_eval_runner = load_model(args, dtype=B1_EVAL_DTYPES[str(args.b1_eval_dtype)])

            def _b1_eval_packs_for_seed(seed_i: int) -> dict[str, dict[str, Any]] | None:
                """Evaluation packs cached through ``b1_eval_runner`` (``None`` when B1 evaluates on the training runner)."""
                if b1_eval_runner is None:
                    return None
                ds_seed = resolve_suite_a_dataset_seed(seed_i, follow_run_seed=bool(args.dataset_seed_follows_run_seed))
                if ds_seed not in b1_eval_packs_by_ds_seed:
                    if ds_seed == 42:
                        b2_s = suite_b2
                    else:
                        b2_s = build_suite_b2_stream(build_suite_a_dataset(seed=ds_seed, n_whitening_ref=256, use_wikitext=True, paraphrase_items=args.paraphrase_items))
                    er = b1_eval_runner
                    b1_eval_packs_by_ds_seed[ds_seed] = {
                        "b1_compat_test": _build_pair_pack(er, w_hook, suite_b1.compatible_task.test, guard, max_length=44, compute_base_tail=True, label="ev_b1_c_te"),
                        "b1_incompat_test": _build_pair_pack(er, w_hook, suite_b1.incompatible_task.test, guard, max_length=44, compute_base_tail=True, label="ev_b1_i_te"),
                        "b1_untouched": _build_pair_pack(er, w_hook, b1_unt_items, guard, max_length=44, compute_base_tail=True, label="ev_b1_unt"),
                        "off_wiki": _build_off_pack(er, w_hook, b2_s.off_test_texts, guard, max_length=44, last_k=4, compute_base_tail=True, label="ev_off_wiki"),
                    }
                return b1_eval_packs_by_ds_seed[ds_seed]

            if b1_eval_runner is not None:
                _b1_eval_packs_for_seed(int(b1_pending[0]))
                print(
                    f"[Model] Loaded {args.b1_eval_dtype} Suite B1 evaluation model and cached its evaluation packs in "
                    f"{time.perf_counter() - t_ev:.1f}s",
                    flush=True,
                )

            # --- STAGE B1: Run all pending Suite B1 seeds first ---
            for s in b1_pending:
                print(f"\n==================== SUITE B1 — SEED {s} ====================", flush=True)
                u_distill, distill_data = t0_distill_coords(_packs_for_seed(int(s)), int(s))
                w1 = load_wave1_models(s, WAVE1_CKPT_DIR, atom_bank, w_hook, runner, u_port_check, u_distill, distill_data=distill_data, **_wave1_kwargs(args))
                w1_cache[int(s)] = w1
                print(
                    f"  [seed={s}] Loaded Wave 1 ckpt: port_max_diff={w1['efe_port_max_diff']:.2e} | "
                    f"RandSparse T0 distill R2={w1['random_sparse_distill']['distill_r2']:.4f} "
                    f"(params nominal {w1['random_sparse_distill']['nominal_params']}, live {w1['random_sparse_distill']['live_params']}; "
                    f"evolved graph {w1['random_sparse_distill']['evolved_nominal_params']}, {w1['random_sparse_distill']['evolved_live_params']}; "
                    f"match={w1['random_sparse_distill']['match']})",
                    flush=True,
                )
                g_before = _guard_snapshot(guard)
                fp_b1 = compute_run_fingerprint("b1", int(s), args, WAVE1_CKPT_DIR / f"seed_{int(s)}.pt")
                b1_res = run_suite_b1_for_seed(
                    s,
                    runner,
                    atom_bank,
                    w_hook,
                    w1,
                    _packs_for_seed(int(s)),
                    q_sae_basis,
                    guard,
                    steps=int(args.b1_steps),
                    batch_size=int(args.b1_batch_size),
                    lr_adam=float(args.b1_lr_adam),
                    lr_sgd=float(args.b1_lr_sgd),
                    lambda_dorm=float(args.b1_lambda_dorm),
                    tau_margin=float(args.tau_margin),
                    eps_ste_coldstart=float(args.eps_ste_coldstart),
                    dormancy_cells=tuple(args.b1_dormancy_cells),
                    headline_cell=str(args.headline_dormancy_cell),
                    eval_runner=b1_eval_runner,
                    eval_packs=_b1_eval_packs_for_seed(int(s)),
                    curve_every=int(args.b1_curve_every),
                )
                b1_guard_delta = _guard_delta(guard, g_before)
                b1_path = runs_dir / f"b1_seed_{int(s)}.json"
                atomic_write_json(
                    b1_path,
                    {
                        "seed": int(s),
                        "suite_b1": b1_res,
                        "sanity_guard_b1": b1_guard_delta,
                        "run_fingerprint": fp_b1,
                    },
                )
                print(
                    f"  [seed={s}][Suite B1 SAVED {b1_res['wall_time_s']:.1f}s] Ratios: "
                    f"DenseUFR+X/Sparse={b1_res['ratios']['compat_adam_dense_ufr_x_over_sparse']:.2f}x | "
                    f"Dense1216/Sparse={b1_res['ratios']['compat_adam_dense_mlp_1216_over_sparse']:.2f}x | "
                    f"RandSparse/Sparse={b1_res['ratios']['compat_adam_rand_sparse_over_sparse']:.2f}x | "
                    f"Adam/SGD(UFR+X)={b1_res['ratios']['compat_dense_ufr_x_adam_over_sgd']:.2f}x | "
                    f"Incompat/Compat(Sparse)={b1_res['ratios']['sparse_dag_adam_incompat_over_compat']:.2f}x",
                    flush=True,
                )
                gc.collect()

            # Release the B1 evaluation model before B2 (B2 evaluates on the training runner).
            b1_eval_packs_by_ds_seed.clear()
            b1_eval_runner = None
            clear_fp32_head_cache()
            gc.collect()

            # --- STAGE B2: Run all pending Suite B2 seeds ---
            if b2_pending:
                det_gen_cache = stored_generations(runs_dir, ("base", "conditional_cast"), skip_seeds=b2_pending)

                for s in b2_pending:
                    t_s2 = time.perf_counter()
                    print(f"\n==================== SUITE B2 — SEED {s} ====================", flush=True)
                    b1_file = runs_dir / f"b1_seed_{int(s)}.json"
                    b1_loaded = json.loads(b1_file.read_text(encoding="utf-8"))
                    b1_res = b1_loaded["suite_b1"]
                    b1_guard = b1_loaded.get("sanity_guard_b1", {})

                    w1 = w1_cache.get(int(s))
                    if w1 is None:
                        u_distill, distill_data = t0_distill_coords(_packs_for_seed(int(s)), int(s))
                        w1 = load_wave1_models(s, WAVE1_CKPT_DIR, atom_bank, w_hook, runner, u_port_check, u_distill, distill_data=distill_data, **_wave1_kwargs(args))

                    g_before = _guard_snapshot(guard)
                    fp_b2 = compute_run_fingerprint("b2", int(s), args, WAVE1_CKPT_DIR / f"seed_{int(s)}.pt")
                    b2_args = (
                        s, runner, atom_bank, w_hook, w1, suite_b2, _packs_for_seed(int(s)), q_sae_basis, gen_spec, det_gen_cache, guard,
                    )
                    b2_kwargs: dict[str, Any] = dict(
                        t0_lora_steps=int(args.t0_lora_steps),
                        steps_per_task=int(args.b2_steps),
                        batch_size=int(args.batch_size),
                        off_batch_size=int(args.off_batch_size),
                        lr_adam=float(args.lr_adam),
                        lr_sgd=float(args.lr_sgd),
                        lr_loreft=float(args.lr_loreft),
                        lr_lora=float(args.lr_lora),
                        lr_lora_t0=float(args.lr_lora),
                        lambda_dorm=float(args.lambda_dorm),
                        lambda_off_kl=float(args.lambda_off_kl),
                        lambda_olora_orth=float(args.lambda_olora_orth),
                        gen_max_new_tokens=int(args.gen_max_new_tokens),
                        val_stop=val_stop_cfg,
                        lora_t0_cache={},  # one T0 start per seed, shared with the sweep points below
                        **_b2_extra_kwargs(args),
                    )
                    b2_res, seed_gens = run_suite_b2_for_seed(*b2_args, **b2_kwargs, only_arms=args.b2_arms)
                    if args.b2_keep_arms_from:
                        kept_payload = _kept_b2_run(int(s))
                        b2_res["arms"], b2_res["kept_arms"] = P3B.keep_stored_b2_arms(
                            b2_res["arms"], kept_payload, order=B2_ALL_ARMS, source=to_repo_rel_posix(Path(args.b2_keep_arms_from))
                        )
                        kept_gens, same_texts = P3B.kept_generations(b2_res["kept_arms"]["kept"], kept_payload["generations"], seed_gens["base"])
                        b2_res["kept_arms"]["same_unedited_texts"] = same_texts
                        b2_res["kept_arms"]["unedited_model_differs"] = P3B.unedited_model_differences(kept_payload.get("base_references") or {}, base_refs)
                        seed_gens = {**kept_gens, **seed_gens}
                    b2_guard_delta = _guard_delta(guard, g_before)
                    pareto_points: list[dict[str, Any]] | None = None
                    if pareto_grid:  # Stage 2: matched-lift sweep, one knob at a time; the main run is the 1.0 point and uses the same protocol
                        pareto_points = _b2_pareto_records(b2_res, "main", 1.0)
                        for pt in pareto_grid:
                            sw_res, _ = run_suite_b2_for_seed(
                                *b2_args,
                                **P3B.sweep_point_kwargs(b2_kwargs, pt.knob, float(pt.value)),
                                only_arms=(B2_SWEEP_UFR_ARMS if pt.knob == "rho_mult" else tuple(args.pareto_baseline_arms)),
                            )
                            pareto_points.extend(_b2_pareto_records(sw_res, pt.knob, pt.value))
                    seed_guard = SanityGuardStats()
                    _merge_guard_stats(seed_guard, b1_guard)
                    _merge_guard_stats(seed_guard, b2_guard_delta)

                    seed_payload = {
                        "seed": int(s),
                        "model_id": "google/gemma-2-2b",
                        "wall_time_s": float(b1_res["wall_time_s"] + (time.perf_counter() - t_s2)),
                        "b1_wall_time_s": float(b1_res["wall_time_s"]),
                        "b2_wall_time_s": float(time.perf_counter() - t_s2),
                        "base_references": base_refs,
                        "suite_b1": b1_res,
                        "suite_b1_source": "b1_seed_json_at_b2_time (re-read from disk at aggregation)",
                        "b1_fingerprint_sha256": (b1_loaded.get("run_fingerprint") or {}).get("sha256"),
                        "suite_b2": b2_res,
                        "generations": seed_gens,
                        "sanity_guard_seed": seed_guard.to_dict(),
                        "sanity_guard_b2_only": SanityGuardStats(eval_fp32_lm_head=bool(guard.eval_fp32_lm_head)).to_dict()
                        | {k: v for k, v in b2_guard_delta.items() if k != "eval_fp32_lm_head"},
                        "run_fingerprint": fp_b2,
                        "suite_a_dataset_seed": resolve_suite_a_dataset_seed(int(s), follow_run_seed=bool(args.dataset_seed_follows_run_seed)),
                        **({"pareto_sweep": pareto_points} if pareto_points is not None else {}),
                    }
                    seed_path = runs_dir / f"seed_{int(s)}.json"
                    atomic_write_json(seed_path, seed_payload)
                    print(
                        f"[seed={s}] SAVED {to_repo_rel_posix(seed_path)} (B2={seed_payload['b2_wall_time_s']:.1f}s, Total={seed_payload['wall_time_s']:.1f}s) | "
                        f"SeedGuard(calls={seed_guard.total_eval_calls}, retries={seed_guard.retries_triggered}, fp32={seed_guard.fp32_fallbacks})",
                        flush=True,
                    )
                    w1_cache.pop(int(s), None)
                    gc.collect()

            del runner, packs, packs_by_ds_seed
            clear_fp32_head_cache()
            gc.collect()

    if not do_finalize:
        print(f"\n[Stage={stage}] Completed cleanly in {(time.perf_counter() - t_total)/60.0:.2f} min.", flush=True)
        return

    # Load all canonical completed seed runs for final cross-family audit & aggregation.
    # G2: Suite B1 is ALWAYS re-read from the FRESH b1_seed_<S>.json (never from the copy embedded in
    # seed_<S>.json, which goes stale when `--stage b1` is re-run), and every input's fingerprint is
    # checked against the current configuration and reported.
    seed_runs: list[dict[str, Any]] = []
    b1_fps: list[dict[str, Any] | None] = []  # fingerprints of the files from which Suite B1 is read
    gen_records_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    agg_guard = SanityGuardStats(eval_fp32_lm_head=bool(args.eval_fp32_lm_head))
    total_compute_s = 0.0
    input_provenance: dict[str, Any] = {}
    for s in args.seeds:
        sp = runs_dir / f"seed_{int(s)}.json"
        if not sp.exists():
            raise FileNotFoundError(f"Cannot finalize: missing {sp}")
        loaded = json.loads(sp.read_text(encoding="utf-8"))
        b1_fp = runs_dir / f"b1_seed_{int(s)}.json"
        ck_p = WAVE1_CKPT_DIR / f"seed_{int(s)}.pt"
        b2_ok, b2_why = fingerprint_matches(loaded.get("run_fingerprint"), compute_run_fingerprint("b2", int(s), args, ck_p))
        b1_ok, b1_why, b1_src = False, "no b1_seed json", "embedded_in_seed_json_STALE_RISK"
        guard_b1_fresh: dict[str, Any] | None = None
        b1_fps.append(loaded.get("run_fingerprint"))
        if b1_fp.exists():
            b1_loaded_f = json.loads(b1_fp.read_text(encoding="utf-8"))
            if loaded.get("suite_b1") != b1_loaded_f["suite_b1"]:
                print(f"[Finalize] seed {s}: embedded suite_b1 in seed_{s}.json DIFFERS from fresh b1_seed_{s}.json -> using the FRESH file", flush=True)
            loaded["suite_b1"] = b1_loaded_f["suite_b1"]
            b1_fps[-1] = b1_loaded_f.get("run_fingerprint")
            guard_b1_fresh = b1_loaded_f.get("sanity_guard_b1")
            b1_ok, b1_why = fingerprint_matches(b1_loaded_f.get("run_fingerprint"), compute_run_fingerprint("b1", int(s), args, ck_p))
            b1_src = "fresh_b1_seed_json"
        else:
            print(f"[Finalize][WARNING] seed {s}: b1_seed_{s}.json missing; using the B1 copy embedded in seed_{s}.json (may be stale)", flush=True)
        input_provenance[str(int(s))] = {
            "b1_source": b1_src,
            "b1_fingerprint_ok": bool(b1_ok),
            "b1_fingerprint_note": b1_why,
            "b2_fingerprint_ok": bool(b2_ok),
            "b2_fingerprint_note": b2_why,
        }
        if not (b1_ok and b2_ok):
            print(f"[Finalize][WARNING] seed {s}: inputs do not match the current config/commit (B1: {b1_why}; B2: {b2_why}). Aggregating them anyway; the mismatch is recorded in summary.json meta.input_provenance.", flush=True)
        seed_runs.append(loaded)
        gen_records_by_seed[int(s)] = loaded["generations"]
        base_refs = loaded.get("base_references", base_refs)
        total_compute_s += float(loaded.get("wall_time_s", 0.0))
        if guard_b1_fresh is not None and "sanity_guard_b2_only" in loaded:
            _merge_guard_stats(agg_guard, guard_b1_fresh)
            _merge_guard_stats(agg_guard, loaded["sanity_guard_b2_only"])
        elif "sanity_guard_seed" in loaded:
            _merge_guard_stats(agg_guard, loaded["sanity_guard_seed"])
        elif "sanity_guard_cumulative" in loaded:
            _merge_guard_stats(agg_guard, loaded["sanity_guard_cumulative"])

    seed_runs.sort(key=lambda r: int(r["seed"]))

    # 4. Run unseen Step-T_6 cross-family audit (Pythia-160M & GPT-2)
    print("\n[Cross-Family Audit] Scoring Step-T_6 48-token generations on unseen Pythia-160M & GPT-2...", flush=True)
    gen_audit, blind_payload = run_b2_t6_cross_family_audit(
        gen_records_by_seed, gen_spec, suite_a, num_threads=int(args.num_threads), ppl_bos=bool(args.external_ppl_bos),
        shared_rules=bool(args.shared_audit_rules),
    )
    blind_path = OUT_DIR / "blind_gen_audit.json"
    atomic_write_json(blind_path, blind_payload)

    # 5. Aggregate 5-seed stats + honest P3-H4 / P3-H5 verdicts
    answer_tok = AutoTokenizer.from_pretrained("google/gemma-2-2b", local_files_only=True)
    agg = aggregate_5seed_suite_b(
        seed_runs, gen_audit, base_refs, n_bootstrap=10_000, layerize_atol=float(args.layerize_atol),
        headline_cell=str(args.headline_dormancy_cell), constant_answer=constant_answer_floor(suite_b2.tasks, answer_tok)["test"],
        h5_acc_basis=str(args.h5_acc_basis),
    )

    # 6. Write summary.csv, figure, report, & summary.json + zero-leak check
    csv_path = OUT_DIR / "summary.csv"
    write_summary_csv(csv_path, agg, gen_audit)

    generate_suite_b_figure(fig_path, agg, gen_audit)

    wall_s = max(float(time.perf_counter() - t_total), total_compute_s + float(gen_audit["wall_time_s"]))
    settings = P3B.settings_of_seed_files(b1_fps, [r.get("run_fingerprint") for r in seed_runs])
    cast_status = [(r["suite_b2"]["arms"].get("conditional_cast") or {}).get("measurement_status") or {} for r in seed_runs]
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": "google/gemma-2-2b",
        "hook_layer": 20,
        "hook_site": "resid_post",
        "deeper_layer": 24,
        "sae_repo_id": "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40",
        "apply_b_dec_to_input": True,
        "final_logit_softcapping": 30.0,
        **read_run_constants([int(s) for s in args.seeds]),
        "b1_steps": int(args.b1_steps),
        "b2_steps": int(args.b2_steps),
        "t0_lora_steps": int(args.t0_lora_steps),
        "batch_size": int(args.batch_size),
        "off_batch_size": int(args.off_batch_size),
        "lr_adam": float(args.lr_adam),
        "lr_sgd": float(args.lr_sgd),
        "lr_loreft": float(args.lr_loreft),
        "lr_lora": float(args.lr_lora),
        "lambda_dorm": float(args.lambda_dorm),
        "lambda_off_kl": float(args.lambda_off_kl),
        "lambda_olora_orth": float(args.lambda_olora_orth),
        "b1_batch_size": int(args.b1_batch_size),
        "b1_lr_adam": float(args.b1_lr_adam),
        "b1_lr_sgd": float(args.b1_lr_sgd),
        "b1_lambda_dorm": float(args.b1_lambda_dorm),
        "tau_margin": float(args.tau_margin),
        "eps_ste_coldstart": float(args.eps_ste_coldstart),
        "layerize_atol": float(args.layerize_atol),
        "lora_rank": int(args.lora_rank),
        "lora_alpha": float(args.lora_alpha),
        "use_val_early_stop_baselines": bool(args.use_val_early_stop),
        "eval_fp32_lm_head": bool(args.eval_fp32_lm_head),
        "static_applied_vector": all(  # read from the seed files: how this arm was scored when it ran
            ((r["suite_b2"]["arms"].get("static_caa") or {}).get("measurement_status") or {}).get("static_side_effects") == "applied_vector"
            for r in seed_runs
        ),
        "static_t0_mean_vector": all(
            ((r["suite_b2"]["arms"].get("static_caa") or {}).get("measurement_status") or {}).get("static_t0") == "mean_vector" for r in seed_runs
        ),
        "cast_gain_from_checkpoint": all(m.get("cast_gain") != m.get("graft_gain") for m in cast_status),  # no gain is stored where the arm had the graft's
        "exact_model": settings["exact_model"],
        "settings_of_seed_files": settings,
        "suite_a_checkpoints_dir": to_repo_rel_posix(WAVE1_CKPT_DIR),
        "guard_thresholds_single_set": dict(GUARD_THRESHOLDS),
        "protocol_b": dict(args.protocol_b),
        "script_version": SCRIPT_VERSION,
        "git": _git_commit_info(),
        "input_provenance": input_provenance,
        "total_wall_time_s": wall_s,
    }

    report_path = OUT_DIR / "P3_SUITE_B_GEMMA2_REPORT.md"
    write_markdown_report(report_path, agg, gen_audit, zero_leak, agg_guard.to_dict(), meta)

    summary_path = OUT_DIR / "summary.json"
    summary_payload = {
        "meta": meta,
        "zero_leakage": zero_leak,
        "sanity_guard": agg_guard.to_dict(),
        "aggregate": agg,
        "step_t6_generation_audit": gen_audit,
        "artifacts": {
            "summary_json": to_repo_rel_posix(summary_path),
            "summary_csv": to_repo_rel_posix(csv_path),
            "report_md": to_repo_rel_posix(report_path),
            "figure_png": to_repo_rel_posix(fig_path),
            "blind_gen_audit_json": to_repo_rel_posix(blind_path),
        },
    }
    atomic_write_json(summary_path, summary_payload)

    # Zero-leakage privacy/path hygiene scan across all owned outputs + script!
    scan_files = [
        Path(__file__).resolve(),
        summary_path,
        csv_path,
        report_path,
        blind_path,
    ] + sorted(runs_dir.glob("*.json"))
    leak_report = check_zero_leaks(scan_files)
    summary_payload["hygiene_zero_leak_scan"] = leak_report
    atomic_write_json(summary_path, summary_payload)

    print("\n========================================================================", flush=True)
    print(f"COMPLETE in {wall_s/60.0:.2f} min | P3-H4={agg['verdicts']['P3-H4']['status']} | P3-H5={agg['verdicts']['P3-H5']['status']}", flush=True)
    print(f"Zero-leak scan: scanned={leak_report['scanned_files']} leaks={leak_report['leak_count']} PASS={leak_report['passed']}", flush=True)
    print(f"Sanity guard: {agg_guard.total_eval_calls} calls, {agg_guard.retries_triggered} retries, {agg_guard.mismatches_caught} mismatches, {agg_guard.fp32_fallbacks} fp32 fallbacks | triggers={agg_guard.triggers.to_dict()}", flush=True)
    print("========================================================================", flush=True)


if __name__ == "__main__":
    main()

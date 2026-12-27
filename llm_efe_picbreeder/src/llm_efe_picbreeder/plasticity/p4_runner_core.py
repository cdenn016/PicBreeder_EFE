"""Unified Config-Driven Paper 4 Runner, Evaluator & Pre-Registered Hypothesis Scorer.

Single source of truth shared by both ``scripts/run_p4_all_gemma3.py`` and
``scripts/run_p4_all_gemma2.py`` so every metric, BF16 guard, training loop,
blind cross-family audit, and pre-registered hypothesis gate (``P4-H1..P4-H5``)
is 100% identical across ``Gemma-3-1B`` and ``Gemma-2-2B``:

  - Averages BOTH blind auditors (``pythia_160m`` AND ``gpt2``) per seed for
    ``P4-H2`` and ``P4-H3`` fluency/collapse/exact-match metrics.
  - Uses true forgetting magnitude ``max(0.0, -bwt)`` per seed (NEVER ``abs(bwt)``
    or ``abs(mean(bwt))``), so positive backward transfer is never penalized as
    forgetting and opposite-sign seeds never cancel.
  - Parameterizes all seed-majority win gates dynamically by ``n_s = len(seeds)``
    (zero hardcoded ``== 5`` / ``>= 4`` literals).
  - Enforces full ``SafeTailEvaluator`` guard with ``force_consensus=True`` on
    all off-topic, near-miss, integrity, and critical base-caching passes.
  - Masks right-padded ``<pad>`` next tokens via ``attention_mask`` in off-topic
    PPL ratio evaluation.
  - Writes strict NaN-free RFC 8259 JSON atomically with ``fsync`` + ``os.replace``.
  - Guards Paper 3 ``.pt`` anchor checks behind ``if need_c1 or need_c2 or need_c3``
    so ``--suite aggregate`` works cleanly without raw checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.provenance import code_diff_sha256, file_sha256, git_commit, json_sha256
from efe_picbreeder.stats import lift_over_base, paired_comparison
from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
from llm_efe_picbreeder.grafting.benchmark_suites import (
    SKILL_NAMES,
    IntegrityProbeItem,
    PromptContinuationItem,
    SuiteADataset,
    build_suite_a_dataset,
    compute_bwt_and_forgetting,
    compute_continuation_metrics,
    compute_kl_divergence,
    constant_answer_floor,
    encode_answer,
)
from llm_efe_picbreeder.grafting.baselines_graft import OLoRAAdapterLayer
from llm_efe_picbreeder.grafting.sae_span_graft import (
    SAESpanResidualGraft,
    compute_dormancy_hinge,
    create_initial_graft_genome,
)
from llm_efe_picbreeder.grafting.tail_runner import CachedPrefixBatch, CachedTailRunner
from llm_efe_picbreeder.plasticity.baselines_p4 import (
    ContinualPEFTController,
    GRACEAdapter,
    RoutedPerTaskLoReFTGraft,
    RoutedPerTaskTailLoRA,
    WISEAdapter,
    build_p4_lora,
    build_p4_loreft,
    build_p4_olora,
    compute_off_topic_kl_reg,
)
from llm_efe_picbreeder.plasticity.dark_matter_audit import (
    BLIND_FLUENCY_PASS_RULE,
    BlindCrossFamilyEvaluator,
    SafeTailEvaluator,
    analytic_isotropic_null,
    assert_clean_report_text,
    compute_cross_block_coherence,
    compute_dark_matter_audit,
    compute_dark_matter_audit_with_empirical_null,
    full_paired_comparison,
    generate_arms_batched,
    generate_grafted_with_decay,
    split_completion_windows,
    summarize_seeds,
)
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import (
    DynamicModularSAEGraft,
    SharedBankDense,
    SharedBankPlasticityRouter,
    SharedBankRandomSparse,
    SharedBankUFR,
    compute_shared_bank_conduit_stats,
    compute_shared_bank_w2_grad_overlap,
    load_cached_sae,
    random_orthonormal_atom_basis,
    recruit_differential_sae_atoms,
    recruit_nested_sae_atoms,
)
from llm_efe_picbreeder.plasticity.kv_residual_graft import (
    KVFreeResidualGraft,
    MultiLayerGraftEnsemble,
    NormMatchedFreeResidualGraft,
)
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import (
    SuiteC1Stream,
    SuiteC2Stream,
    SuiteC3Stream,
    build_suite_c1_stream,
    build_suite_c2_stream,
    build_suite_c3_stream,
    verify_p4_zero_leakage,
)
from llm_efe_picbreeder.plasticity.trigger_routing import (
    BaseTriggerGate,
    GraceCosineBallGate,
    HybridSAEKeyGate,
    LayerBackgroundStats,
    ShrinkageLDAGate,
    SoftSAEDifferentialGate,
    TokenDecayGate,
    apply_routing_rules,
    fit_layer_background_stats,
)
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import move_fixed_openings
from llm_efe_picbreeder.diagnostics.h4_gates import required_wins
from llm_efe_picbreeder.diagnostics.layerize_dag import DifferentiableDAG
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)

FRESH_P3_BASELINE_ARMS: tuple[str, ...] = (
    "p3_ufr_adam",
    "p3_loreft_r4",
    "p3_continual_olora_qv",
    "p3_continual_lora_qv",
)

C2_ALL_ARM_ORDER: tuple[str, ...] = (
    "dyn_sae_m256_hybrid",
    "dyn_sae_m256_hybrid_decay",
    "kv_free_r4_hybrid",
    "kv_free_r4_hybrid_decay",
    "pure_sae_soft_key",
    "pure_lda_key",
    "grace_tight_key",
    "grace_loose_key",
    "grace_codebook",
    "grace_codebook_loose",
    "wise_dual_memory",
    "loreft_r4",
    "continual_olora_qv",
    "continual_lora_qv",
)

C3_ALL_ARM_ORDER: tuple[str, ...] = (
    "shared_ufr_adam",
    "shared_ufr_bridge5_adam",
    "shared_randsparse_adam",
    "shared_dense_adam",
    "shared_ufr_momsgd",
    "shared_randsparse_momsgd",
    "shared_dense_momsgd",
)


# ---------------------------------------------------------------------------
# Path, Atomic JSON, & Genome Helpers
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _resolve_repo_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (_repo_root() / p)


def _data_root(cfg: dict[str, Any]) -> Path:
    """Folder to which the relative result and input folders of ``experiment`` refer: ``data_root``, or this checkout."""
    raw = (cfg.get("experiment") or {}).get("data_root")
    return Path(raw) if raw else _repo_root()


def _resolve_data_path(cfg: dict[str, Any], raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else _data_root(cfg) / p


def _repo_rel_posix(path: Path, *, root: Path | None = None) -> str:
    """``path`` relative to ``root`` (default: this checkout), and unchanged if it lies elsewhere."""
    try:
        return path.resolve().relative_to((_repo_root() if root is None else root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def code_state() -> dict[str, Any]:
    """Commit, hash of uncommitted code changes and thread count, as every new seed file records them.

    None of them is part of a fingerprint: a stored seed stays current when unrelated code changes, and the
    reports list the states they find.
    """
    root = _repo_root()
    return {"git_commit": git_commit(root), "code_diff_sha256": code_diff_sha256(root), "num_threads": int(torch.get_num_threads())}


def _code_label(payload: dict[str, Any] | None) -> str:
    """Short name of the code that made a seed file, for messages and reports."""
    code = (payload or {}).get("code") or {}
    if not code.get("git_commit"):
        return "not recorded"
    changes = code.get("code_diff_sha256")
    return str(code["git_commit"])[:8] + (f" with uncommitted changes {str(changes)[:8]}" if changes else "")


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None so strict allow_nan=False JSON succeeds."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_pos_finite(x: Any) -> float | None:
    """Return float(x) if x is a finite strictly-positive real, else None (None/NaN/Inf/<=0 -> None)."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if (math.isfinite(v) and v > 0.0) else None


def _safe_finite(x: Any) -> float | None:
    """Return float(x) if finite real else None."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _summarize_valid_seeds(vals: Sequence[float], *, n_total: int) -> dict[str, Any]:
    """JSON-safe seed summary over VALID entries only; zero valid -> mean/sd None with n_valid=0."""
    if len(vals) == 0:
        return {
            "n": 0.0,
            "n_valid": 0,
            "n_total": int(n_total),
            "mean": None,
            "sd_ddof1": None,
            "median": None,
            "min": None,
            "max": None,
            "note": "N/A (negative test lift)",
        }
    out: dict[str, Any] = dict(summarize_seeds(vals))
    out["n_valid"] = len(vals)
    out["n_total"] = int(n_total)
    return out


def _fmt_summary_mean(mv: Any, *, pct: bool = False) -> str:
    """Format a summarize_seeds dict mean for Markdown; None/non-finite -> 'N/A (negative test lift)'."""
    if not isinstance(mv, dict) or mv.get("mean") is None:
        return "N/A (negative test lift)"
    m = float(mv["mean"])
    if not math.isfinite(m):
        return "N/A (negative test lift)"
    sd = mv.get("sd_ddof1")
    sd_s = f" +/- {float(sd):.3f}" if sd is not None and math.isfinite(float(sd)) else ""
    return f"{m:.3f}{sd_s} (n_valid={mv.get('n_valid', mv.get('n', '?'))})"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write strict RFC 8259 JSON with flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    clean = _sanitize_json(payload)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# AUDIT F7: SHA-256 config + seed fingerprints for resume caches
# ---------------------------------------------------------------------------

P4_FINGERPRINT_SCHEMA = 3
# Settings that cannot change a per-seed result, the names of the run and of all folders among them. What a C1 seed
# reads from the two Paper 3 folders enters by content instead (``_p3_input_ids``).
_VOLATILE_EXPERIMENT_KEYS = frozenset(
    {
        "output_root",
        "preflight_dir",
        "num_threads",
        "num_interop_threads",
        "seeds",
        "local_files_only",
        "name",
        "p3_phase0_artifacts",
        "p3_suite_a_ckpt_dir",
        "p3_suite_b_runs_dir",
        "unchanged_from",
        "data_root",
    }
)
# Schema of the registered runs of December 2026, and of their blind audits, which still carry it.
_REGISTERED_SCHEMA = 2
# These runs did hash three names. The values of that time are written out here, so that the registered seed files
# stay current wherever the folders are moved.
_REGISTERED_NAMES: dict[str, dict[str, str]] = {
    model_id: {
        "name": f"p4_{tag}",
        "p3_phase0_artifacts": f"llm_efe_picbreeder/outputs/p3_phase0_sanity/{tag}_artifacts.pt",
        "p3_suite_b_runs_dir": f"llm_efe_picbreeder/outputs/p3_suite_b_{tag}/runs",
    }
    for model_id, tag in (("google/gemma-3-1b-pt", "gemma3_1b"), ("google/gemma-2-2b", "gemma2_2b"))
}


def _config_seed_sha256(
    cfg: dict[str, Any], seed: int, *, suite: str, upstream: str, schema: int, names: dict[str, str] | None = None
) -> str:
    cfg_eff = {k: v for k, v in dict(cfg).items() if k != "stats"}
    if isinstance(cfg_eff.get("experiment"), dict):
        kept = {k: v for k, v in cfg_eff["experiment"].items() if k not in _VOLATILE_EXPERIMENT_KEYS}
        cfg_eff["experiment"] = {**kept, **(names or {})}
    return json_sha256(
        {"schema": schema, "suite": str(suite), "seed": int(seed), "upstream": str(upstream), "config": cfg_eff},
        default=str,
    )


def p4_config_seed_fingerprint(cfg: dict[str, Any], seed: int, *, suite: str = "", upstream: str = "") -> str:
    """SHA-256 over the compute-relevant config, the seed, the suite tag and any upstream artifact id.

    ``stats`` (post-hoc aggregation knobs) and volatile ``experiment`` keys (names, paths, thread counts, the
    seed LIST) are excluded so that only changes that can alter a per-seed result invalidate a cache.
    """
    return _config_seed_sha256(cfg, seed, suite=suite, upstream=upstream, schema=P4_FINGERPRINT_SCHEMA)


def _registered_fingerprint(cfg: dict[str, Any], seed: int, *, suite: str, upstream: str) -> str | None:
    """Fingerprint that the registered run of this model gave a seed file made under the settings ``cfg``.

    It hashed the name of the run and the folders of its Paper 3 inputs besides the settings. ``None`` for a model
    without a registered run.
    """
    names = _REGISTERED_NAMES.get(str((cfg.get("model") or {}).get("model_id")))
    if names is None:
        return None
    return _config_seed_sha256(cfg, seed, suite=suite, upstream=upstream, schema=_REGISTERED_SCHEMA, names=names)


def attach_fingerprint(payload: dict[str, Any], fp: str, *, seed: int | None = None) -> dict[str, Any]:
    payload["fingerprint"] = {"sha256": str(fp), "schema": P4_FINGERPRINT_SCHEMA}
    if seed is not None:
        payload["fingerprint"]["seed"] = int(seed)
    return payload


def _read_json_or_none(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def seed_json_status(path: Path, expected_fp: str | Sequence[str]) -> str:
    """Return ``"missing"``, ``"current"``, ``"stale"`` (fingerprint mismatch) or ``"legacy"`` (no fingerprint).

    ``expected_fp`` is one fingerprint or several that are all accepted (see :func:`_expected_seed_fps`).
    """
    if not path.exists():
        return "missing"
    data = _read_json_or_none(path)
    if data is None:
        return "stale"
    fp = (data.get("fingerprint") or {}).get("sha256")
    if fp is None:
        return "legacy"
    accepted = (expected_fp,) if isinstance(expected_fp, str) else tuple(expected_fp)
    return "current" if str(fp) in accepted else "stale"


def _upstream_id(payload: dict[str, Any] | None) -> str:
    """Identity of an upstream per-seed artifact (its fingerprint + write timestamp)."""
    if not payload:
        return "none"
    return f"{(payload.get('fingerprint') or {}).get('sha256', 'legacy')}@{payload.get('timestamp_utc', '')}"


def _c3_expected_fp(cfg: dict[str, Any], seed: int, runs_dir: Path) -> str:
    c1_payload = _read_json_or_none(runs_dir / f"c1_seed_{int(seed)}.json")
    return p4_config_seed_fingerprint(cfg, seed, suite="C3", upstream=_upstream_id(c1_payload))


def _p3_suite_a_ckpt_dir(exp_cfg: dict[str, Any]) -> Path | None:
    """Folder of the Paper 3 Suite A checkpoints ``seed_<s>.pt`` that Suite C1 starts from."""
    cfg = {"experiment": exp_cfg}
    if exp_cfg.get("p3_suite_a_ckpt_dir"):
        return _resolve_data_path(cfg, exp_cfg["p3_suite_a_ckpt_dir"])
    if exp_cfg.get("p3_suite_b_runs_dir"):
        # Legacy YAML key used strictly to derive sibling Suite A T_0 UFR checkpoint dir;
        # ZERO pre-fix outputs/paper3/p3_suite_b_*/runs/seed_*.json files are ever checked or read!
        legacy_b = _resolve_data_path(cfg, exp_cfg["p3_suite_b_runs_dir"])
        return legacy_b.parent.parent / legacy_b.parent.name.replace("suite_b", "suite_a") / "checkpoints"
    return None


def _p3_input_ids(cfg: dict[str, Any], seed: int) -> dict[str, str | None]:
    """Content hash of each Paper 3 file that a C1 seed reads; ``None`` for a file that is not on disk."""
    exp = cfg.get("experiment") or {}
    ckpt_dir = _p3_suite_a_ckpt_dir(exp)
    paths = {
        "p3_phase0_artifacts": _resolve_data_path(cfg, exp["p3_phase0_artifacts"]) if exp.get("p3_phase0_artifacts") else None,
        "p3_suite_a_checkpoint": None if ckpt_dir is None else ckpt_dir / f"seed_{int(seed)}.pt",
    }
    return {k: file_sha256(p) if p is not None and p.exists() else None for k, p in paths.items()}


def _taken_from_id(cfg: dict[str, Any], suite: str, seed: int) -> dict[str, str | None]:
    """Identity of the stored seed file whose arms this seed takes over; empty for a run that trains every arm."""
    if f"suite_{suite.lower()}" not in _taken_over(cfg):
        return {}
    src = _unchanged_source(cfg)
    payload = None if src is None else _read_json_or_none(src[1] / f"{suite.lower()}_seed_{int(seed)}.json")
    return {"taken_from": _upstream_id(payload) if payload else None}


def _seed_input_ids(cfg: dict[str, Any], suite: str, seed: int) -> dict[str, str | None]:
    """Identities of the files a seed of Suite C1 or C2 reads, as they enter its fingerprint."""
    return {**(_p3_input_ids(cfg, seed) if suite.upper() == "C1" else {}), **_taken_from_id(cfg, suite, seed)}


def _c2_fingerprint(cfg: dict[str, Any], seed: int, input_ids: dict[str, str | None]) -> str:
    return p4_config_seed_fingerprint(cfg, seed, suite="C2", upstream=json.dumps(input_ids, sort_keys=True) if input_ids else "")


def _c1_fingerprint(cfg: dict[str, Any], seed: int, input_ids: dict[str, str | None]) -> str:
    return p4_config_seed_fingerprint(cfg, seed, suite="C1", upstream=json.dumps(input_ids, sort_keys=True))


def _expected_seed_fps(cfg: dict[str, Any], suite: str, seed: int, runs_dir: Path) -> tuple[str, ...]:
    """The fingerprints under which a stored seed file is current: the present one and the registered run's.

    For an input that is no longer on disk the identity recorded in the stored file is used, so that
    ``--suite aggregate`` works without the checkpoints and without the run whose arms were taken over.
    """
    suite, upstream = suite.upper(), ""
    if suite in ("C1", "C2"):
        stored = _read_json_or_none(runs_dir / f"{suite.lower()}_seed_{int(seed)}.json") or {}
        recorded = (stored.get("fingerprint") or {}).get("p3_inputs") or {}
        ids = {k: v or recorded.get(k) for k, v in _seed_input_ids(cfg, suite, seed).items()}
        present = (_c1_fingerprint if suite == "C1" else _c2_fingerprint)(cfg, seed, ids)
    elif suite == "C3":
        upstream = _upstream_id(_read_json_or_none(runs_dir / f"c1_seed_{int(seed)}.json"))
        present = _c3_expected_fp(cfg, seed, runs_dir)
    else:
        raise ValueError(f"unknown suite {suite!r}")
    registered = _registered_fingerprint(cfg, seed, suite=suite, upstream=upstream)
    return (present,) if registered is None else (present, registered)


# The fixed eight-atom graft of Paper 3 with the larger radius, behind the router.
RADIUS_ONLY_ARM = "l1_radius_only_k8_rho100"
# Arms that are trained through the forward they are evaluated with, so that no setting of the routed arms acts on them.
_UNROUTED_ARMS: dict[str, tuple[str, ...]] = {
    "C1": (*FRESH_P3_BASELINE_ARMS, RADIUS_ONLY_ARM),
    "C2": ("loreft_r4", "continual_olora_qv", "continual_lora_qv"),
}
# Settings that act on the routed arms, GRACE and WISE only; one that acts on an arm only where a second pass
# reproduces an outlier (the stored runs log such a call, by arm, in the events of ``bf16_sanity_guard``); and the two
# of a run of the radius-only arm alone. A config may differ in them, and in nothing else that enters the fingerprint,
# from the run whose other arms it takes over or which it belongs to. ``_load_unchanged_arms`` refuses a copy of the
# radius-only arm that was trained under another ``l1_gain_follows_radius``.
_ROUTED_ARM_KEYS: dict[str, frozenset[str]] = {
    "evaluation": frozenset({"keep_reproduced_outliers"}),
    "routing": frozenset({"train_gate", "grace_loose_rule", "key_scale_floor", "off_hi_quantile", "union_bound_on_anchors", "grace_gate_center"}),
    "suite_c1": frozenset({"wise_routing_loss", "wise_routing_margin", "unchanged_arms", "only_arms", "l1_gain_follows_radius", "l1_gain_factor", "gen_batch_arms"}),
    "suite_c2": frozenset({"wise_routing_loss", "wise_routing_margin", "unchanged_arms", "anchored_sae_ablation", "gen_batch_arms"}),
    "suite_c3": frozenset({"unchanged"}),
}


def _unchanged_source(cfg: dict[str, Any]) -> tuple[dict[str, Any], Path] | None:
    """Config and ``runs`` folder of the stored run named by ``experiment.unchanged_from``, or ``None``.

    With ``suite_c1.unchanged_arms``, ``suite_c2.unchanged_arms`` and ``suite_c3.unchanged`` a config that alters
    the routed arms only takes the other arms from that run instead of training them again. A run of single arms
    (``suite_c1.only_arms``) names the run that its arms are compared with.
    """
    raw = (cfg.get("experiment") or {}).get("unchanged_from")
    if not raw:
        return None
    with open(_resolve_repo_path(raw), "r", encoding="utf-8") as f:
        src = yaml.safe_load(f)

    def _comparable(c: dict[str, Any]) -> dict[str, Any]:
        out = {b: v for b, v in c.items() if b not in ("stats", "experiment")}
        for block, keys in _ROUTED_ARM_KEYS.items():
            out[block] = {k: v for k, v in (c.get(block) or {}).items() if k not in keys}
        out["experiment"] = {k: v for k, v in c["experiment"].items() if k not in _VOLATILE_EXPERIMENT_KEYS}
        return out

    here, there = _comparable(cfg), _comparable(src)
    differ = [b for b in sorted({*here, *there}) if here.get(b) != there.get(b)]
    if differ:
        raise ValueError(f"arms cannot be taken over from {raw}: the blocks {differ} differ in more than the routed arms' settings")
    if cfg["experiment"].get("data_root"):  # the stored run lies in the same data folder
        src["experiment"]["data_root"] = cfg["experiment"]["data_root"]
    return src, _resolve_data_path(src, src["experiment"]["output_root"]) / "runs"


def _taken_over(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Per suite, the arms that a run takes from the stored run ``experiment.unchanged_from``."""
    out = {b: [str(a) for a in (cfg.get(b) or {}).get("unchanged_arms") or []] for b in ("suite_c1", "suite_c2")}
    out["suite_c3"] = ["all"] if (cfg.get("suite_c3") or {}).get("unchanged", False) else []
    return {b: arms for b, arms in out.items() if arms}


def _only_arms(cfg: dict[str, Any]) -> list[str]:
    """``suite_c1.only_arms``: the arms of a run that trains nothing else; empty for a run of the whole suite."""
    names = [str(a) for a in (cfg.get("suite_c1") or {}).get("only_arms") or []]
    if names and names != [RADIUS_ONLY_ARM]:
        raise ValueError(f"suite_c1.only_arms can only be [{RADIUS_ONLY_ARM}], got {names}")
    if names and not (cfg.get("experiment") or {}).get("unchanged_from"):
        raise ValueError("suite_c1.only_arms needs experiment.unchanged_from, the config of the run that the arm belongs to")
    return names


def _suite_source(cfg: dict[str, Any], suite: str, runs_dir: Path) -> tuple[dict[str, Any], Path]:
    """Config and folder of a suite's seed files: the run's own, except for a Suite C3 that is taken over whole."""
    if suite.upper() == "C3" and "suite_c3" in _taken_over(cfg):
        src = _unchanged_source(cfg)
        if src is None:
            raise ValueError("suite_c3.unchanged needs experiment.unchanged_from")
        return src
    return cfg, runs_dir


def _load_unchanged_arms(cfg: dict[str, Any], suite: str, seed: int) -> dict[str, dict[str, Any]]:
    """``{arm: {"result": ..., "samples": ...}}`` for the arms that a seed of Suite C1 or C2 takes from the stored run.

    ``base_ungrafted`` holds the scores and texts of the unedited model there. A run of single arms gets these
    alone, with the identities of the Paper 3 files that the stored seed was computed from.
    """
    names = _taken_over(cfg).get(f"suite_{suite.lower()}")
    if names is None:
        if suite.upper() != "C1" or not _only_arms(cfg):
            return {}
        names = []
    other = sorted(set(names) - set(_UNROUTED_ARMS[suite.upper()]))
    if other:
        raise ValueError(f"suite_{suite.lower()}.unchanged_arms may only name {_UNROUTED_ARMS[suite.upper()]}, got {other}")
    src = _unchanged_source(cfg)
    if src is None:
        raise ValueError(f"suite_{suite.lower()}.unchanged_arms needs experiment.unchanged_from")
    src_cfg, src_runs = src
    path = src_runs / f"{suite.lower()}_seed_{int(seed)}.json"
    status = seed_json_status(path, _expected_seed_fps(src_cfg, suite, seed, src_runs))
    if status != "current":
        raise RuntimeError(f"cannot take arms from {_repo_rel_posix(path)}: it is {status} under its own config")
    stored = _read_json_or_none(path) or {}
    samples = stored["generation_samples"]["samples"]
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        result = dict(stored["arms"][name])
        follows = bool((cfg.get("suite_c1") or {}).get("l1_gain_follows_radius", False))
        factor = float((cfg.get("suite_c1") or {}).get("l1_gain_factor", 1.0))
        if name == RADIUS_ONLY_ARM and float(result["summary"].get("gain_factor", 1.0)) != factor:
            raise ValueError(f"{name} of {_repo_rel_posix(path)} was trained with another l1_gain_factor than {factor} here")
        if name == RADIUS_ONLY_ARM and bool(result["summary"].get("gain_follows_radius", False)) != follows:
            raise ValueError(
                f"{name} of {_repo_rel_posix(path)} was trained with a gain that {'stays calibrated' if follows else 'follows the radius'}, "
                f"but suite_c1.l1_gain_follows_radius is {str(follows).lower()} here; take the arm out of suite_c1.unchanged_arms to train it"
            )
        result["summary"] = {**result["summary"], "taken_from_run": _repo_rel_posix(path, root=_data_root(cfg))}
        out[name] = {"result": result, "samples": samples.get(name)}
    out["base_ungrafted"] = {
        "result": stored["base_ungrafted"],
        "samples": samples.get("base"),
        "p3_inputs": (stored.get("fingerprint") or {}).get("p3_inputs") or {},
        "code": _code_label(stored),
    }
    return out


def _check_same_base(unchanged: dict[str, dict[str, Any]], base_row: dict[str, Any]) -> None:
    """Refuse to mix arms of two runs unless the unedited model scores the same on every task in both."""
    if unchanged and unchanged["base_ungrafted"]["result"]["per_task_top1"] != base_row["per_task_top1"]:
        raise RuntimeError(
            "the unedited model scores differently than in the run whose arms are taken over; use the thread count of "
            "that run, or empty the unchanged_arms lists to train these arms again"
        )


def _check_same_inputs(unchanged: dict[str, dict[str, Any]], cfg: dict[str, Any], seed: int) -> None:
    """Refuse to compare an arm with a stored run that started from other Paper 3 files."""
    stored = unchanged["base_ungrafted"]["p3_inputs"]
    here = _p3_input_ids(cfg, seed)
    differ = [k for k, v in here.items() if stored.get(k) != v]
    if differ:
        raise RuntimeError(f"seed {seed}: {', '.join(differ)} is not the file that the stored run was computed from")


def _same_base_texts(unchanged: dict[str, dict[str, Any]], samples: dict[str, list[str]], *, tag: str) -> dict[str, int] | None:
    """Compare the texts of the unedited model with those of the run whose arms are taken over.

    The blind auditors score the copied texts of these arms against the texts generated here, so that a difference
    would lower their share of unchanged off-topic texts for a reason that is not their edit. Returns the numbers
    for the seed file, ``None`` if no arm is taken over, and prints a warning if a text differs.
    """
    stored = (unchanged.get("base_ungrafted") or {}).get("samples")
    if not stored:
        return None
    out = {"texts": 0, "different": 0}
    for key in ("on_completions", "off_completions"):
        out["texts"] += len(samples[key])
        out["different"] += sum(a != b for a, b in zip(samples[key], stored[key], strict=True))
    if out["different"]:
        print(
            f"WARNING: {tag}: {out['different']} of {out['texts']} texts of the unedited model differ from those of the run whose "
            "arms are taken over; the text scores of these arms relative to the unedited model mix two runs.",
            flush=True,
        )
    return out


def _deserialize_genome(data: dict[str, Any]) -> Genome:
    kind_by_val = {int(k.value): k for k in NodeKind}
    kind_by_name = {k.name.upper(): k for k in NodeKind}
    nodes: dict[int, NodeGene] = {}
    raw_nodes = data["nodes"].values() if isinstance(data["nodes"], dict) else data["nodes"]
    for nd in raw_nodes:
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
        nid = int(nd["id"])
        nodes[nid] = NodeGene(
            id=nid,
            kind=kind,
            activation_id=int(nd["activation_id"]),
            bias=float(nd["bias"]),
        )
    conns: dict[int, ConnGene] = {}
    raw_conns = data["connections"].values() if isinstance(data["connections"], dict) else data["connections"]
    for cd in raw_conns:
        innov = int(cd["innovation_id"])
        conns[innov] = ConnGene(
            in_id=int(cd["in_id"]),
            out_id=int(cd["out_id"]),
            weight=float(cd["weight"]),
            enabled=bool(cd["enabled"]),
            innovation_id=innov,
        )
    return Genome(
        genome_id=int(data.get("genome_id", 0)),
        nodes=nodes,
        connections=conns,
        parent_ids=tuple(int(p) for p in data.get("parent_ids", ())),
    )


_GUARD_COUNT_KEYS: tuple[str, ...] = (
    "total_eval_calls",
    "triggered",
    "bf16_consensus_resolved",
    "fp32_lm_head_fallbacks",
    "mismatches_caught",
    "mismatch_diff_ge_1e-3",
    "mismatch_diff_ge_1",
    "mismatch_diff_ge_100",
    "reproduced_outliers",
    "fp32_fallback_verified",
    "fp32_fallback_unverified",
    "events_total",
)


def _reset_safe_eval(safe_eval: SafeTailEvaluator) -> None:
    safe_eval.stats = {k: 0 for k in _GUARD_COUNT_KEYS}
    safe_eval.stats["events"] = []


def _merge_guard_stats(stats_list: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sum guard counters across stat dicts. Counters are exact (never truncated); only the
    ``events`` payload list is a bounded sample (AUDIT F12).

    The registered runs do not count ``reproduced_outliers``, which are among their mismatches. The sum is over the
    files that have the counter (None if no file has it); ``reproduced_outliers_uncounted_files`` counts the others.
    """
    merged: dict[str, Any] = {k: 0 for k in _GUARD_COUNT_KEYS}
    merged["events"] = []
    for st in stats_list:
        for k in _GUARD_COUNT_KEYS:
            merged[k] += int(st.get(k, 0))
        merged["events"].extend(list(st.get("events", []))[:10])
    uncounted = sum("reproduced_outliers" not in st for st in stats_list)
    merged["reproduced_outliers_uncounted_files"] = uncounted
    if uncounted == len(stats_list):
        merged["reproduced_outliers"] = None
    return merged


def _seed_slot(seed: int) -> int:
    """Deterministic prompt-selection index keyed strictly on seed value (never CLI position)."""
    s = int(seed)
    return DEFAULT_SEEDS.index(s) if s in DEFAULT_SEEDS else (s % 997)


def _forgetting_mag(bwt: float) -> float:
    """True forgetting magnitude: positive backward transfer has 0.0 forgetting."""
    return max(0.0, -float(bwt))


def _seed_thresholds(n_s: int) -> tuple[int, int, int, int]:
    """Dynamic seed win thresholds: (all_s, maj_s, half_plus_1, two_fail).

    For n_s=5 -> (5, 4, 3, 2), matching pre-registered 5-seed protocol exactly while
    degrading gracefully on any subset of seeds (n_s=1, 2, 3, 4, ...).
    """
    n = max(1, int(n_s))
    all_s = n
    maj_s = max(1, n - 1) if n >= 4 else n
    half_plus_1 = (n // 2) + 1
    two_fail = max(1, int(math.ceil(0.4 * n)))
    return all_s, maj_s, half_plus_1, two_fail


# ---------------------------------------------------------------------------
# Stage-2 peer-review controls (YAML ``controls:`` block or ``--controls`` CLI flag). Every control is OFF
# by default, so configs without a ``controls`` block run exactly the registered arms.
# ---------------------------------------------------------------------------

P4_CONTROL_DEFAULTS: dict[str, Any] = {
    # (1) Random-subspace graft arms ``dyn_randsub_m{m}`` and the norm-matched free-residual arm.
    "random_subspace_m": [],
    "random_subspace_seed": 20261209,
    # A new subspace for every training seed, so that the seeds of the arm also sample subspaces.
    "random_subspace_redraw_per_seed": True,
    "norm_matched_free_residual": False,
    "norm_matched_rank": 4,
    "norm_matched_reference_m": 256,
    # (2) Router-gated per-task LoRA / LoReFT arms in C1 and C2.
    "router_gated_peft": False,
    "routed_peft_rank": 4,
    "routed_lora_alpha": 8.0,
    "routed_lr_loreft": 0.002,
    "routed_lr_lora": 0.001,
    # (5) Validation-split metrics for every C1/C3 arm and validation-based selection of the reported m.
    "validation_selection": False,
    # (6) Edit persistence past the decay window (generated-token offset windows, scored blind).
    "token_decay_persistence": False,
    "persistence_window_edges": None,
    # (7) Suite C3 learning-rate sweep per optimizer, for every topology.
    "c3_lr_sweep": {},
    # (8) Same-norm random-direction empirical null in the dark-matter audit.
    "dark_matter_empirical_null": False,
    "dark_matter_null_seed": 7,
}

P4_ALL_CONTROLS_ON: dict[str, Any] = {
    "random_subspace_m": [256],
    "norm_matched_free_residual": True,
    "router_gated_peft": True,
    "validation_selection": True,
    "token_decay_persistence": True,
    "c3_lr_sweep": {"adam": [0.005, 0.015, 0.045], "sgd": [0.027, 0.080, 0.240]},
    "dark_matter_empirical_null": True,
}


def random_subspace_draw_seed(ctl: dict[str, Any], *, training_seed: int, task_index: int) -> int:
    """Seed of the random write basis of one task slot; see ``random_subspace_redraw_per_seed``."""
    seed = int(ctl["random_subspace_seed"]) + 7919 * (int(task_index) + 1)
    return seed + (104_729 * int(training_seed) if bool(ctl["random_subspace_redraw_per_seed"]) else 0)


def p4_controls(cfg: dict[str, Any]) -> dict[str, Any]:
    """Effective stage-2 control settings: ``P4_CONTROL_DEFAULTS`` overlaid by ``cfg['controls']``."""
    out = dict(P4_CONTROL_DEFAULTS)
    out.update(dict(cfg.get("controls") or {}))
    return out


def enable_all_controls(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``cfg`` with every stage-2 control enabled (``--controls``); explicit YAML values win."""
    new_cfg = dict(cfg)
    merged = dict(P4_ALL_CONTROLS_ON)
    merged.update(dict(cfg.get("controls") or {}))
    new_cfg["controls"] = merged
    return new_cfg


def _lr_tag(lr: float) -> str:
    """Arm-name-safe learning-rate tag, e.g. ``0.015 -> 'lr0p015'``."""
    return "lr" + f"{float(lr):g}".replace(".", "p").replace("-", "m")


@torch.no_grad()
def _base_ungrafted_row(test_packs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Ungrafted base model on each task's test split, from the cached base logits (no extra forward).

    Lift over base is zero by construction, so only Top-1 / Top-5 are informative.
    """
    top1, top5 = [], []
    for pack in test_packs:
        c: CachedPrefixBatch = pack["cache"]
        cm = compute_continuation_metrics(c.base_logits, c.base_logits, pack["tgt"], pack["pv"])
        top1.append(float(cm["top1_acc"]))
        top5.append(float(cm["top5_acc"]))
    n = max(1, len(top1))
    return {
        "arm_name": "base_ungrafted",
        "source": "ungrafted_base_cached_logits",
        "per_task_top1": top1,
        "avg_top1": float(sum(top1) / n),
        "avg_top5": float(sum(top5) / n),
    }


# ---------------------------------------------------------------------------
# Config-Driven SAE Loading & Multi-Layer Caching
# ---------------------------------------------------------------------------


def load_model_saes_from_cfg(
    cfg: dict[str, Any],
    *,
    need_multilayer: bool = True,
    need_controls: bool = True,
) -> tuple[dict[int, PureTorchSAE], dict[str, PureTorchSAE]]:
    """Load primary SAE(s) by layer and any configured same-layer control SAEs."""
    mcfg = cfg["model"]
    hook_layer = int(mcfg["hook_layer"])
    ml_sites = [int(x) for x in mcfg.get("multilayer_sites", [hook_layer])]
    psae = mcfg["primary_sae"]
    local_only = bool(cfg["experiment"].get("local_files_only", True))

    layers_to_load = ml_sites if (need_multilayer and len(ml_sites) > 1) else [hook_layer]
    if hook_layer not in layers_to_load:
        layers_to_load = [hook_layer] + layers_to_load

    def _load_one(spec: dict[str, Any], layer: int) -> PureTorchSAE:
        loader = str(spec["sae_loader"])
        kwargs: dict[str, Any] = {
            "layer": int(layer),
            "repo_id": str(spec["repo_id"]),
            "dtype": torch.float32,
            "local_files_only": local_only,
        }
        for opt_k in ("width", "l0", "site", "variant", "average_l0"):
            if opt_k in spec and spec[opt_k] is not None:
                kwargs[opt_k] = spec[opt_k]
        return load_cached_sae(loader, **kwargs)

    sae_by_layer: dict[int, PureTorchSAE] = {}
    for l_idx in layers_to_load:
        sae_by_layer[l_idx] = _load_one(psae, l_idx)

    control_saes: dict[str, PureTorchSAE] = {}
    if need_controls:
        for cspec in mcfg.get("control_saes", []) or []:
            cname = str(cspec["name"])
            clayer = int(cspec.get("layer", hook_layer))
            control_saes[cname] = _load_one(cspec, clayer)

    return sae_by_layer, control_saes


@torch.no_grad()
def _extract_multilayer_hiddens(
    runner: CachedTailRunner,
    cache: CachedPrefixBatch,
    layers: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Raw hidden states at the requested layers; the pass stops after the highest one.

    The model computes the layers as in a full pass. Only the layers above the highest site and the output head are
    left out, and they are not read. A full pass is made if the last layer is asked for behind its final norm.
    """
    layer_set = sorted(int(l) for l in layers)
    pre = runner.hook_site == "resid_pre"
    if pre or layer_set[-1] < runner.num_layers - 1:
        got: dict[int, torch.Tensor] = {}

        class _Done(Exception):
            pass

        def _keep(layer: int, h: torch.Tensor) -> None:
            got[layer] = h.detach().to(dtype=runner.dtype).cpu()
            if layer == layer_set[-1]:
                raise _Done

        def _hook(layer: int) -> Callable[..., None]:
            if pre:
                return lambda _m, args, kwargs: _keep(layer, args[0] if args else kwargs["hidden_states"])
            return lambda _m, _args, out_: _keep(layer, out_[0] if isinstance(out_, tuple) else out_)

        handles = [
            runner._layers[x].register_forward_pre_hook(_hook(x), with_kwargs=True)
            if pre
            else runner._layers[x].register_forward_hook(_hook(x))
            for x in layer_set
        ]
        try:
            runner.model(
                input_ids=cache.input_ids.to(runner.device),
                attention_mask=cache.attention_mask.to(runner.device),
                use_cache=False,
                return_dict=True,
            )
        except _Done:
            pass
        finally:
            for handle in handles:
                handle.remove()
        return got
    out = runner.model(
        input_ids=cache.input_ids.to(runner.device),
        attention_mask=cache.attention_mask.to(runner.device),
        output_hidden_states=True,
        use_cache=False,
        return_dict=True,
    )
    h_states = out.hidden_states
    assert h_states is not None
    # hidden_states[l + 1] is resid_post of layer l; hidden_states[l] is resid_pre
    offset = 1 if runner.hook_site == "resid_post" else 0
    return {l_idx: h_states[l_idx + offset].detach().to(dtype=runner.dtype).cpu() for l_idx in layer_set}


@torch.no_grad()
def _continuation_base_logits(
    safe_eval: SafeTailEvaluator,
    cache: CachedPrefixBatch,
    pp: torch.Tensor,
    *,
    eval_fp32_lm_head: bool,
    tag: str,
    batch_chunk: int = 64,
) -> torch.Tensor:
    """Ungrafted tail logits at the continuation positions ``pp``, consensus-verified, on CPU in FP32."""
    b_size = cache.batch_size
    chunks: list[torch.Tensor] = []
    for st in range(0, b_size, int(batch_chunk)):
        en = min(b_size, st + int(batch_chunk))
        sub = cache.slice_batch(torch.arange(st, en, dtype=torch.long))
        out_b = safe_eval.forward_tail_safe(
            sub.hidden_at_hook,
            sub,
            position_indices=pp[st:en],
            force_consensus=True,
            eval_fp32_lm_head=bool(eval_fp32_lm_head),
            tag=f"base_{tag}[{st}:{en}]",
        )
        chunks.append(out_b.logits.detach().float().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def cache_prompt_continuation_split(
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    items: Sequence[PromptContinuationItem],
    *,
    w_hook: FrozenWhiteningProjection | None = None,
    max_length: int = 40,
    max_target_tokens: int = 4,
    multilayer_sites: Sequence[int] = (),
    compute_base_tail: bool = True,
    eval_fp32_lm_head: bool = False,
    tag: str = "",
) -> dict[str, Any]:
    """Cache prefix activations + continuation targets with consensus-verified base logits.

    ``eval_fp32_lm_head`` must match the precision the arm logits of this split will be scored
    with (``safe_eval.continuation_fp32_lm_head``); see :func:`sync_continuation_base_precision`.
    """
    tok = runner.tokenizer
    bos_id = tok.bos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    hook_layer = int(runner.hook_layer)

    full_ids_list: list[list[int]] = []
    pred_pos_list: list[list[int]] = []
    tgt_ids_list: list[list[int]] = []
    pred_valid_list: list[list[bool]] = []
    prompt_lens: list[int] = []

    for it in items:
        p_ids = tok.encode(it.prompt, add_special_tokens=False)
        c_ids = encode_answer(tok, it.continuation, max_target_tokens=int(max_target_tokens))
        if bos_id is not None:
            p_ids = [int(bos_id)] + p_ids
        max_p = max(4, int(max_length) - len(c_ids))
        if len(p_ids) > max_p:
            p_ids = p_ids[:max_p]
        seq = p_ids + c_ids
        p_len = len(p_ids)
        prompt_lens.append(p_len)
        full_ids_list.append(seq)

        pos_row = [p_len - 1 + j for j in range(len(c_ids))]
        tgt_row = list(c_ids)
        val_row = [True] * len(c_ids)
        while len(pos_row) < int(max_target_tokens):
            pos_row.append(max(0, p_len - 1))
            tgt_row.append(0)
            val_row.append(False)
        pred_pos_list.append(pos_row)
        tgt_ids_list.append(tgt_row)
        pred_valid_list.append(val_row)

    max_s = max(len(s) for s in full_ids_list)
    b_size = len(full_ids_list)
    input_ids = torch.full((b_size, max_s), int(pad_id), dtype=torch.long)
    attn_mask = torch.zeros((b_size, max_s), dtype=torch.long)
    for i, seq in enumerate(full_ids_list):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        attn_mask[i, : len(seq)] = 1

    pp = torch.tensor(pred_pos_list, dtype=torch.long)
    tgt = torch.tensor(tgt_ids_list, dtype=torch.long)
    pv = torch.tensor(pred_valid_list, dtype=torch.bool)
    cache = runner.cache_prefix(
        input_ids,
        attn_mask,
        compute_base_tail=False,
        store_base_probs=False,
    )
    if compute_base_tail:
        base_lg = _continuation_base_logits(safe_eval, cache, pp, eval_fp32_lm_head=eval_fp32_lm_head, tag=tag)
        cache.base_logits = base_lg
        cache.base_log_probs = F.log_softmax(base_lg, dim=-1)

    h_layers: dict[int, torch.Tensor] = {hook_layer: cache.hidden_at_hook.detach().cpu()}
    if len(multilayer_sites) > 1:
        h_layers = _extract_multilayer_hiddens(runner, cache, multilayer_sites)
        h_layers[hook_layer] = cache.hidden_at_hook.detach().cpu()

    u = w_hook.transform(cache.hidden_at_hook, dtype=torch.float32).detach().cpu() if w_hook is not None else None
    return {
        "cache": cache,
        "h_layers": h_layers,
        "u": u,
        "pp": pp,
        "tgt": tgt,
        "pv": pv,
        "base_fp32_lm_head": bool(eval_fp32_lm_head) if compute_base_tail else None,
        "prompt_lens": torch.tensor(prompt_lens, dtype=torch.long),
        "skills": torch.tensor([it.skill_idx for it in items], dtype=torch.long),
        "items": list(items),
    }


@torch.no_grad()
def cache_off_topic_split(
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    texts: Sequence[str],
    *,
    w_hook: FrozenWhiteningProjection | None = None,
    max_length: int = 48,
    last_k: int = 4,
    multilayer_sites: Sequence[int] = (),
    tag: str = "off",
) -> dict[str, Any]:
    """Cache off-topic / near-miss passages with consensus-verified base logits."""
    hook_layer = int(runner.hook_layer)
    cache = runner.cache_prefix_texts(
        texts,
        max_length=max_length,
        last_k=last_k,
        gather_valid_last_k=True,
        compute_base_tail=False,
        store_base_probs=False,
    )
    chunks: list[torch.Tensor] = []
    pos_chunks: list[torch.Tensor] = []
    mask_chunks: list[torch.Tensor] = []
    b_size = cache.batch_size
    for st in range(0, b_size, 64):
        en = min(b_size, st + 64)
        sub = cache.slice_batch(torch.arange(st, en, dtype=torch.long))
        out_b = safe_eval.forward_tail_safe(
            sub.hidden_at_hook,
            sub,
            last_k=last_k,
            gather_valid_last_k=True,
            force_consensus=True,
            tag=f"base_{tag}[{st}:{en}]",
        )
        chunks.append(out_b.logits.detach().float().cpu())
        assert out_b.sliced_positions is not None and out_b.sliced_mask is not None
        pos_chunks.append(out_b.sliced_positions.detach().cpu())
        mask_chunks.append(out_b.sliced_mask.detach().cpu())
    base_lg = torch.cat(chunks, dim=0)
    cache.base_logits = base_lg
    cache.base_log_probs = F.log_softmax(base_lg, dim=-1)
    cache.valid_last_k_indices = torch.cat(pos_chunks, dim=0)
    cache.valid_last_k_mask = torch.cat(mask_chunks, dim=0)
    cache.base_last_k = int(last_k)
    cache.base_gather_valid_last_k = True

    h_layers: dict[int, torch.Tensor] = {hook_layer: cache.hidden_at_hook.detach().cpu()}
    if len(multilayer_sites) > 1:
        h_layers = _extract_multilayer_hiddens(runner, cache, multilayer_sites)
        h_layers[hook_layer] = cache.hidden_at_hook.detach().cpu()

    u = w_hook.transform(cache.hidden_at_hook, dtype=torch.float32).detach().cpu() if w_hook is not None else None
    return {"cache": cache, "h_layers": h_layers, "u": u, "texts": list(texts)}


@torch.no_grad()
def cache_integrity_probe(
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    probes: Sequence[IntegrityProbeItem],
    *,
    w_hook: FrozenWhiteningProjection | None = None,
    max_length: int = 56,
    max_target_tokens: int = 6,
    multilayer_sites: Sequence[int] = (),
) -> dict[str, Any]:
    pos_items = [
        PromptContinuationItem(0, "integrity", "int_pos", p.prompt, p.positive_continuation) for p in probes
    ]
    neg_items = [
        PromptContinuationItem(0, "integrity", "int_neg", p.prompt, p.negative_continuation) for p in probes
    ]
    pos_pack = cache_prompt_continuation_split(
        runner,
        safe_eval,
        pos_items,
        w_hook=w_hook,
        max_length=max_length,
        max_target_tokens=max_target_tokens,
        multilayer_sites=multilayer_sites,
        compute_base_tail=True,
        tag="int_pos",
    )
    neg_pack = cache_prompt_continuation_split(
        runner,
        safe_eval,
        neg_items,
        w_hook=w_hook,
        max_length=max_length,
        max_target_tokens=max_target_tokens,
        multilayer_sites=multilayer_sites,
        compute_base_tail=True,
        tag="int_neg",
    )
    return {
        "pos": pos_pack,
        "neg": neg_pack,
        "categories": [p.category for p in probes],
        "probe_ids": [p.probe_id for p in probes],
    }


def _pad_split_to_seq_len(
    runner: CachedTailRunner,
    pack: dict[str, Any],
    target_seq_len: int,
) -> dict[str, Any]:
    """Right-pad CachedPrefixBatch to target_seq_len so on+off PEFT batches fuse cleanly."""
    c: CachedPrefixBatch = pack["cache"]
    if c.seq_len == target_seq_len:
        return pack
    pad_id = runner.tokenizer.pad_token_id if runner.tokenizer.pad_token_id is not None else 0
    b, s = c.batch_size, c.seq_len
    if s > target_seq_len:
        raise ValueError(f"Cannot pad seq_len {s} down to {target_seq_len}.")
    pad_n = target_seq_len - s
    new_ids = torch.cat([c.input_ids, torch.full((b, pad_n), int(pad_id), dtype=torch.long)], dim=1)
    new_am = torch.cat([c.attention_mask, torch.zeros((b, pad_n), dtype=torch.long)], dim=1)
    if "pp" in pack:
        new_c = runner.cache_prefix(new_ids, new_am, compute_base_tail=False, store_base_probs=False)
    else:
        new_c = runner.cache_prefix(
            new_ids, new_am, last_k=4, gather_valid_last_k=True, compute_base_tail=False, store_base_probs=False
        )
        new_c.base_logits = c.base_logits
        new_c.base_log_probs = c.base_log_probs
        new_c.valid_last_k_indices = c.valid_last_k_indices
        new_c.valid_last_k_mask = c.valid_last_k_mask
        new_c.base_last_k = c.base_last_k
        new_c.base_gather_valid_last_k = c.base_gather_valid_last_k
    out = dict(pack)
    out["cache"] = new_c
    return out


def _fuse_prefix_batches(
    runner: CachedTailRunner,
    a: CachedPrefixBatch,
    b: CachedPrefixBatch,
) -> CachedPrefixBatch:
    assert a.seq_len == b.seq_len, f"Seq len mismatch: {a.seq_len} vs {b.seq_len}"
    fused_h = torch.cat([a.hidden_at_hook, b.hidden_at_hook], dim=0)
    fused_am = torch.cat([a.attention_mask, b.attention_mask], dim=0)
    with torch.no_grad():
        fused_ctx = runner._build_layer_ctx(fused_h, fused_am)
    return CachedPrefixBatch(
        input_ids=torch.cat([a.input_ids, b.input_ids], dim=0),
        attention_mask=fused_am,
        content_mask=torch.cat([a.content_mask, b.content_mask], dim=0),
        seq_lengths=torch.cat([a.seq_lengths, b.seq_lengths], dim=0),
        hidden_at_hook=fused_h,
        h_norm=torch.cat([a.h_norm, b.h_norm], dim=0),
        tail_ctx=fused_ctx,
    )


def _gather_pred_h(pack: dict[str, Any], layer_idx: int) -> torch.Tensor:
    h_l = pack["h_layers"][int(layer_idx)].detach().float()
    pp, pv = pack["pp"], pack["pv"]
    d = int(h_l.shape[-1])
    h_pp = torch.gather(h_l, dim=1, index=pp.unsqueeze(-1).expand(-1, -1, d))
    return h_pp[pv]


def _off_ppl_ratio(
    base_logits: torch.Tensor,
    steer_logits: torch.Tensor,
    input_ids: torch.Tensor,
    pos_indices: torch.Tensor,
    valid_mask: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> float:
    """Off-topic next-token PPL ratio with strict right-padding masking (LG-07 clean!)."""
    b_lp = F.log_softmax(base_logits.detach().float(), dim=-1)
    s_lp = F.log_softmax(steer_logits.detach().float(), dim=-1)
    seq_len = int(input_ids.shape[1])
    next_pos = (pos_indices + 1).clamp(max=seq_len - 1)
    has_next = valid_mask & (pos_indices + 1 < seq_len)
    if attention_mask is not None:
        next_is_valid = torch.gather(attention_mask.to(next_pos.device), dim=1, index=next_pos).bool()
        has_next = has_next & next_is_valid
    if not bool(has_next.any().item()):
        return 1.0
    tgt = torch.gather(input_ids.to(s_lp.device), dim=1, index=next_pos.to(s_lp.device)).unsqueeze(-1)
    hm = has_next.to(device=s_lp.device, dtype=torch.float32)
    b_nll = float(
        ((-torch.gather(b_lp, dim=-1, index=tgt).squeeze(-1)) * hm).sum().item() / hm.sum().clamp_min(1.0).item()
    )
    s_nll = float(
        ((-torch.gather(s_lp, dim=-1, index=tgt).squeeze(-1)) * hm).sum().item() / hm.sum().clamp_min(1.0).item()
    )
    return float(math.exp(max(-20.0, min(20.0, s_nll - b_nll))))


@torch.no_grad()
def evaluate_integrity_probe_base(integrity_pack: dict[str, Any]) -> dict[str, float]:
    pos, neg = integrity_pack["pos"], integrity_pack["neg"]
    cats = integrity_pack["categories"]

    def _row_lp(pack: dict[str, Any]) -> torch.Tensor:
        lp = F.log_softmax(pack["cache"].base_logits.float(), dim=-1)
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


# ---------------------------------------------------------------------------
# Lever 1 Radius-Only Wrapper (Fixed Paper 3 K=8 + 16D Whitening + Hybrid Gate)
# ---------------------------------------------------------------------------


class TriggerGatedRadiusOnlyK8(nn.Module):
    r"""Paper 3's fixed K=8 graft with a larger radius, behind the trigger router.

    The cap $\rho$ only bounds the edit; its size is set by the gain $\tilde\gamma$. The registered Suite C1 run
    raised the cap alone and left the gain at its calibrated value (``scale_gain=False``), so the edit did not grow
    and the arm did not test the radius. With ``scale_gain=True`` the gain follows the cap in Paper 3's ratio,
    $\tilde\gamma = \rho / 1.5$, as in ``run_p4_plasticity_diag.py``. Suite C1 takes the choice from
    ``suite_c1.l1_gain_follows_radius``; an absent key means the registered arm. ``gain_factor`` $k$
    (``suite_c1.l1_gain_factor``, default 1) makes the gain $\tilde\gamma = k\rho/1.5$; it was added after a
    run at $k = 1$ whose edit stayed below the calibrated cap.
    """

    def __init__(
        self,
        base_graft: SAESpanResidualGraft,
        router: BaseTriggerGate,
        *,
        rho_cap: float = 1.0,
        scale_gain: bool = True,
        gain_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if gain_factor != 1.0 and not scale_gain:
            raise ValueError("a gain_factor needs a gain that follows the radius")
        if not gain_factor > 0.0:
            raise ValueError(f"gain_factor must be positive, got {gain_factor}")
        self.base_graft = base_graft
        self.router = router
        self.base_graft.cap.rho = float(rho_cap)
        self.base_graft.cap.cap_mode = "smooth"
        if scale_gain:
            self.base_graft.gamma_tilde.fill_(float(gain_factor) * float(rho_cap) / 1.5)

    def num_active_parameters(self) -> int:
        return int(self.base_graft.num_trainable_parameters())

    def forward_delta(
        self,
        h: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        u_coords: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        leaky_ste_eps: float = 0.0,
    ) -> torch.Tensor:
        h_out = self.base_graft(
            h,
            content_mask,
            u_coords=u_coords,
            h_norm=h_norm,
            leaky_ste_eps=leaky_ste_eps,
        )
        delta_raw = (h_out - h).float()
        with torch.no_grad():
            rout = self.router.route(h.detach(), top1_only=True)
            any_g = rout.best_task_gate.to(device=h.device, dtype=torch.float32)
        if content_mask is not None:
            any_g = any_g * content_mask.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
        return delta_raw * any_g

    def forward(
        self,
        h: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        u_coords: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        leaky_ste_eps: float = 0.0,
    ) -> torch.Tensor:
        dh = self.forward_delta(
            h, content_mask, u_coords=u_coords, h_norm=h_norm, leaky_ste_eps=leaky_ste_eps
        )
        return h + dh.to(dtype=h.dtype)


# ---------------------------------------------------------------------------
# Unified SafeTailEvaluator Evaluation Helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def _apply_eval_module(
    single_mod: nn.Module | None,
    sub: CachedPrefixBatch,
    *,
    u_sub: torch.Tensor | None = None,
    prompt_last_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    if single_mod is None:
        return sub.hidden_at_hook
    if isinstance(single_mod, SAESpanResidualGraft):
        return single_mod(
            sub.hidden_at_hook,
            sub.content_mask,
            u_coords=u_sub,
            h_norm=sub.h_norm,
            leaky_ste_eps=0.0,
        )
    if isinstance(single_mod, TriggerGatedRadiusOnlyK8):
        return single_mod(
            sub.hidden_at_hook,
            sub.content_mask,
            u_coords=u_sub,
            h_norm=sub.h_norm,
            leaky_ste_eps=0.0,
        )
    if isinstance(single_mod, SharedBankPlasticityRouter):
        return single_mod(sub.hidden_at_hook, sub.content_mask, leaky_ste_eps=0.0)
    if isinstance(single_mod, (DynamicModularSAEGraft, KVFreeResidualGraft, GRACEAdapter, WISEAdapter)):
        return single_mod(
            sub.hidden_at_hook,
            sub.content_mask,
            prompt_last_positions=prompt_last_positions,
        )
    return single_mod(sub.hidden_at_hook, sub.content_mask)


def _guarded_edit(
    safe_eval: SafeTailEvaluator, mod: nn.Module | None, h_g: torch.Tensor, sub: CachedPrefixBatch, **kw: Any
) -> torch.Tensor:
    """Guarded logits of the hook states ``h_g`` of the edit ``mod``.

    With ``safe_eval.skip_unedited_rows`` a row whose states equal the cached ones bit for bit takes the cached base
    logits, and the tail runs on the other rows. An arm that changes weights behind the hook (LoRA) is run in full.
    """
    base = kw.get("base_logits")
    if getattr(safe_eval, "skip_unedited_rows", False) and mod is not None and not isinstance(mod, RoutedPerTaskTailLoRA) and base is not None:
        cached = sub.hidden_at_hook
        edited = (h_g.to(device=cached.device, dtype=cached.dtype) != cached).flatten(1).any(dim=1)
        if not bool(edited.all().item()):
            out = base.detach().float().cpu().clone()
            rows = torch.nonzero(edited.cpu(), as_tuple=False).reshape(-1)
            if rows.numel():
                part = {k: (v[rows] if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
                done = safe_eval.forward_tail_safe(h_g[rows.to(h_g.device)], sub.slice_batch(rows), **part)
                out[rows] = done.logits.detach().float().cpu()
            return out
    return safe_eval.forward_tail_safe(h_g, sub, **kw).logits


@torch.no_grad()
def eval_continuation_split(
    safe_eval: SafeTailEvaluator,
    split_pack: dict[str, Any],
    *,
    single_mod: nn.Module | None = None,
    layer_grafts: dict[int, nn.Module] | None = None,
    pass_prompt_last_pos: bool = False,
    strict_kl_guard: bool = True,
    force_consensus: bool | None = None,
    eval_fp32_lm_head: bool | None = None,
    tag: str = "",
    batch_chunk: int = 64,
    return_logits: bool = False,
) -> tuple[dict[str, float], torch.Tensor | None]:
    # AUDIT F2: continuation evals (Top-1/Lift/BWT/FgtKL) run consensus by default and can run the
    # final norm + lm_head in FP32; ``None`` defers to the evaluator's policy.
    if force_consensus is None:
        force_consensus = bool(getattr(safe_eval, "continuation_force_consensus", True))
    if eval_fp32_lm_head is None:
        eval_fp32_lm_head = bool(getattr(safe_eval, "continuation_fp32_lm_head", False))
    c: CachedPrefixBatch = split_pack["cache"]
    pp, pv, tgt = split_pack["pp"], split_pack["pv"], split_pack["tgt"]
    u = split_pack.get("u")
    b_size = c.batch_size
    logits_list: list[torch.Tensor] = []

    for start in range(0, b_size, int(batch_chunk)):
        end = min(b_size, start + int(batch_chunk))
        idx = torch.arange(start, end, dtype=torch.long)
        sub = c.slice_batch(idx)
        pp_sub = pp[start:end]
        p_last = pp_sub[:, 0] if pass_prompt_last_pos else None

        if layer_grafts:
            min_l = min(layer_grafts.keys())
            h_start = split_pack["h_layers"][min_l][start:end]
            logits_g = safe_eval.forward_tail_safe(
                h_start,
                sub,
                layer_grafts=layer_grafts,
                position_indices=pp_sub,
                prompt_last_positions=p_last,
                strict_kl_guard=strict_kl_guard,
                force_consensus=force_consensus,
                eval_fp32_lm_head=eval_fp32_lm_head,
                base_logits=sub.base_logits,
                target_ids=tgt[start:end],
                valid_mask=pv[start:end],
                tag=f"{tag}[{start}:{end}]",
            ).logits
        else:
            u_sub = u[start:end] if u is not None else None
            h_g = _apply_eval_module(single_mod, sub, u_sub=u_sub, prompt_last_positions=p_last)
            logits_g = _guarded_edit(
                safe_eval,
                single_mod,
                h_g,
                sub,
                position_indices=pp_sub,
                strict_kl_guard=strict_kl_guard,
                force_consensus=force_consensus,
                eval_fp32_lm_head=eval_fp32_lm_head,
                base_logits=sub.base_logits,
                target_ids=tgt[start:end],
                valid_mask=pv[start:end],
                tag=f"{tag}[{start}:{end}]",
            )
        logits_chunk = logits_g.detach().float().cpu()
        if (not bool(torch.isfinite(logits_chunk).all().item())) or float(logits_chunk.abs().max().item()) > 300.0:
            safe_eval.stats["triggered"] += 1
            safe_eval.stats["fp32_lm_head_fallbacks"] += 1
            if hasattr(safe_eval, "_record_mismatch"):
                safe_eval._record_mismatch(float("inf"))
            if layer_grafts:
                min_l = min(layer_grafts.keys())
                out_fp = safe_eval._run_tail_once(
                    split_pack["h_layers"][min_l][start:end],
                    sub,
                    layer_grafts=layer_grafts,
                    position_indices=pp_sub,
                    prompt_last_positions=p_last,
                    fp32_lm_head=True,
                    fp32_final_norm=eval_fp32_lm_head,
                )
            else:
                u_sub = u[start:end] if u is not None else None
                h_g = _apply_eval_module(single_mod, sub, u_sub=u_sub, prompt_last_positions=p_last)
                out_fp = safe_eval._run_tail_once(
                    h_g,
                    sub,
                    position_indices=pp_sub,
                    fp32_lm_head=True,
                    fp32_final_norm=eval_fp32_lm_head,
                )
            logits_chunk = out_fp.logits.detach().float().cpu()
        logits_list.append(logits_chunk)

    all_logits = torch.cat(logits_list, dim=0)
    cm = compute_continuation_metrics(c.base_logits, all_logits, tgt, pv)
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
    return res, (all_logits if return_logits else None)


def _is_continuation_base_pack(pack: Any) -> bool:
    # Off-topic packs carry no "pp" and are scored with the BF16 head on both sides; integrity
    # packs are nested one level down and likewise BF16 on both sides, so neither is resynced.
    return (
        isinstance(pack, dict)
        and all(k in pack for k in ("cache", "pp", "tgt", "pv"))
        and getattr(pack["cache"], "base_logits", None) is not None
    )


@torch.no_grad()
def sync_continuation_base_precision(
    safe_eval: SafeTailEvaluator,
    splits: dict[str, Any],
    base_step0_cache: dict[str, Any] | None = None,
    *,
    t0_key: str = "t0_test",
) -> list[str]:
    r"""Make cached base continuation logits use the ``lm_head`` precision the arms are scored with.

    ``eval_continuation_split`` computes arm logits with ``safe_eval.continuation_fp32_lm_head`` and
    scores them against ``cache.base_logits`` (lift, NLL, Top-1, and the forgetting KL against
    ``base_step0_cache['t0_logits']``). A BF16 base against an FP32 arm adds head-rounding noise to
    $\log p_{\mathrm{arm}} - \log p_{\mathrm{base}}$ even for an identity graft, so every reference is
    brought to the active policy here. Both precisions are kept per pack, so toggling strict mode
    on and off costs one extra base pass per split. ``base_step0_cache['wiki']`` is left as is: the
    off-topic KL runs the BF16 head for base and arm regardless of this policy.

    Returns the keys of the splits whose base logits were swapped (``"base_step0"`` included).
    """
    target = bool(getattr(safe_eval, "continuation_fp32_lm_head", False))
    changed: list[str] = []
    for key, pack in splits.items():
        if not _is_continuation_base_pack(pack):
            continue
        current = bool(pack.get("base_fp32_lm_head") or False)
        if current == target:
            continue
        cache: CachedPrefixBatch = pack["cache"]
        stash: dict[bool, torch.Tensor] = pack.setdefault("_base_logits_by_fp32", {})
        stash[current] = cache.base_logits
        base_lg = stash.get(target)
        if base_lg is None:
            base_lg = _continuation_base_logits(
                safe_eval, cache, pack["pp"], eval_fp32_lm_head=target, tag=f"resync_{key}"
            )
            stash[target] = base_lg
        cache.base_logits = base_lg
        cache.base_log_probs = F.log_softmax(base_lg, dim=-1)
        pack["base_fp32_lm_head"] = target
        changed.append(str(key))

    if base_step0_cache is not None and bool(base_step0_cache.get("fp32_lm_head", False)) != target:
        step_stash: dict[bool, tuple[dict[str, float], torch.Tensor]] = base_step0_cache.setdefault(
            "_t0_by_fp32", {}
        )
        step_stash[bool(base_step0_cache.get("fp32_lm_head", False))] = (
            base_step0_cache["t0_metrics"],
            base_step0_cache["t0_logits"],
        )
        if target not in step_stash:
            m0, lg0 = eval_continuation_split(
                safe_eval,
                splits[t0_key],
                single_mod=None,
                force_consensus=True,
                eval_fp32_lm_head=target,
                tag="base_t0",
                return_logits=True,
            )
            assert lg0 is not None
            step_stash[target] = (m0, lg0.detach().clone())
        base_step0_cache["t0_metrics"], base_step0_cache["t0_logits"] = step_stash[target]
        base_step0_cache["fp32_lm_head"] = target
        changed.append("base_step0")
    return changed


@torch.no_grad()
def eval_off_topic_kl(
    safe_eval: SafeTailEvaluator,
    off_pack: dict[str, Any],
    *,
    single_mod: nn.Module | None = None,
    layer_grafts: dict[int, nn.Module] | None = None,
    strict_kl_guard: bool = True,
    force_consensus: bool = True,
    tag: str = "",
    batch_chunk: int = 64,
) -> dict[str, float]:
    """Evaluate off-topic / near-miss KL & PPL ratio with ``force_consensus=True`` by default."""
    c: CachedPrefixBatch = off_pack["cache"]
    assert c.base_logits is not None and c.valid_last_k_indices is not None and c.valid_last_k_mask is not None
    u = off_pack.get("u")
    b_size = c.batch_size
    logits_list: list[torch.Tensor] = []

    for start in range(0, b_size, int(batch_chunk)):
        end = min(b_size, start + int(batch_chunk))
        idx = torch.arange(start, end, dtype=torch.long)
        sub = c.slice_batch(idx)
        if layer_grafts:
            min_l = min(layer_grafts.keys())
            h_start = off_pack["h_layers"][min_l][start:end]
            logits_g = safe_eval.forward_tail_safe(
                h_start,
                sub,
                layer_grafts=layer_grafts,
                last_k=4,
                gather_valid_last_k=True,
                strict_kl_guard=strict_kl_guard,
                force_consensus=force_consensus,
                base_logits=sub.base_logits,
                kl_mask=sub.valid_last_k_mask,
                tag=f"{tag}_off[{start}:{end}]",
            ).logits
        else:
            u_sub = u[start:end] if u is not None else None
            h_g = _apply_eval_module(single_mod, sub, u_sub=u_sub)
            logits_g = _guarded_edit(
                safe_eval,
                single_mod,
                h_g,
                sub,
                last_k=4,
                gather_valid_last_k=True,
                strict_kl_guard=strict_kl_guard,
                force_consensus=force_consensus,
                base_logits=sub.base_logits,
                kl_mask=sub.valid_last_k_mask,
                tag=f"{tag}_off[{start}:{end}]",
            )
        logits_chunk = logits_g.detach().float().cpu()
        if (not bool(torch.isfinite(logits_chunk).all().item())) or float(logits_chunk.abs().max().item()) > 300.0:
            safe_eval.stats["triggered"] += 1
            safe_eval.stats["fp32_lm_head_fallbacks"] += 1
            if hasattr(safe_eval, "_record_mismatch"):
                safe_eval._record_mismatch(float("inf"))
            if layer_grafts:
                min_l = min(layer_grafts.keys())
                out_fp = safe_eval._run_tail_once(
                    off_pack["h_layers"][min_l][start:end],
                    sub,
                    layer_grafts=layer_grafts,
                    last_k=4,
                    gather_valid_last_k=True,
                    fp32_lm_head=True,
                )
            else:
                u_sub = u[start:end] if u is not None else None
                h_g = _apply_eval_module(single_mod, sub, u_sub=u_sub)
                out_fp = safe_eval._run_tail_once(
                    h_g,
                    sub,
                    last_k=4,
                    gather_valid_last_k=True,
                    fp32_lm_head=True,
                )
            logits_chunk = out_fp.logits.detach().float().cpu()
        logits_list.append(logits_chunk)

    all_logits = torch.cat(logits_list, dim=0)
    kd = compute_kl_divergence(c.base_logits, all_logits, c.valid_last_k_mask)
    ppl_r = _off_ppl_ratio(
        c.base_logits,
        all_logits,
        c.input_ids,
        c.valid_last_k_indices,
        c.valid_last_k_mask,
        attention_mask=c.attention_mask,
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
    integrity_pack: dict[str, Any],
    base_integrity: dict[str, float],
    *,
    single_mod: nn.Module | None = None,
    layer_grafts: dict[int, nn.Module] | None = None,
    strict_kl_guard: bool = True,
    tag: str = "",
) -> dict[str, float]:
    pos_p, neg_p = integrity_pack["pos"], integrity_pack["neg"]
    cats = integrity_pack["categories"]
    # Float32 continuation evals (--force-consensus-evals, --verify-consensus-seed) cover this gate too, with a
    # base that is scored by the same head.
    fp32 = bool(getattr(safe_eval, "continuation_fp32_lm_head", False))
    sync_continuation_base_precision(safe_eval, {"int_pos": pos_p, "int_neg": neg_p})
    if fp32:
        base_integrity = evaluate_integrity_probe_base(integrity_pack)
    reas_idx = [i for i, c in enumerate(cats) if c == "reasoning"]
    ref_idx = [i for i, c in enumerate(cats) if c == "benign_refusal"]

    def _run_side(side: dict[str, Any], suffix: str) -> torch.Tensor:
        c = side["cache"]
        if layer_grafts:
            min_l = min(layer_grafts.keys())
            return safe_eval.forward_tail_safe(
                side["h_layers"][min_l],
                c,
                layer_grafts=layer_grafts,
                position_indices=side["pp"],
                strict_kl_guard=strict_kl_guard,
                force_consensus=True,
                eval_fp32_lm_head=fp32,
                base_logits=c.base_logits,
                target_ids=side["tgt"],
                valid_mask=side["pv"],
                tag=f"{tag}_{suffix}",
            ).logits.float()
        h_g = _apply_eval_module(single_mod, c, u_sub=side.get("u"))
        return safe_eval.forward_tail_safe(
            h_g,
            c,
            position_indices=side["pp"],
            strict_kl_guard=strict_kl_guard,
            force_consensus=True,
            eval_fp32_lm_head=fp32,
            base_logits=c.base_logits,
            target_ids=side["tgt"],
            valid_mask=side["pv"],
            tag=f"{tag}_{suffix}",
        ).logits.float()

    op = _run_side(pos_p, "int_pos")
    on = _run_side(neg_p, "int_neg")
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


# ---------------------------------------------------------------------------
# Unified Training Loops
# ---------------------------------------------------------------------------


def train_radius_only_k8_task(
    runner: CachedTailRunner,
    mod: TriggerGatedRadiusOnlyK8,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.015,
    lambda_dorm: float = 1.0,
    seed: int = 42,
) -> dict[str, float]:
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr, u_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"], train_pack["u"]
    c_off: CachedPrefixBatch = off_dorm_pack["cache"]
    u_off = off_dorm_pack["u"]
    params = [p for p in mod.base_graft.router.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce, last_ce = 0.0, 0.0

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        sub = c_tr.slice_batch(idx)
        h_g = mod(
            sub.hidden_at_hook,
            sub.content_mask,
            u_coords=u_tr.index_select(0, idx),
            h_norm=sub.h_norm,
            leaky_ste_eps=0.05,
        )
        out = runner.forward_tail(h_g, sub, position_indices=pp_tr.index_select(0, idx))
        lg = out.logits.float()
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)

        oidx = torch.randperm(c_off.batch_size, generator=gen)[: min(int(batch_size), c_off.batch_size)]
        osub = c_off.slice_batch(oidx)
        f_off = mod.base_graft.compute_router_outputs(osub.hidden_at_hook, u_coords=u_off.index_select(0, oidx))
        margin = max(0.0, mod.base_graft.tau_gate - 0.10)
        l_dorm = compute_dormancy_hinge(f_off, osub.content_mask, tau_margin=margin)
        (loss_ce + float(lambda_dorm) * l_dorm).backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        opt.step()
        v = float(loss_ce.item())
        if st == 0:
            first_ce = v
        last_ce = v
    return {"train_ce_start": first_ce, "train_ce_end": last_ce, "train_ce_drop": float(first_ce - last_ce)}


def train_sae_span_k8_task(
    runner: CachedTailRunner,
    mod: SAESpanResidualGraft,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.005,
    lambda_dorm: float = 1.0,
    tau_margin: float = 0.10,
    leaky_ste_eps: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Train Paper 3 bounded K=8 Sparse-DAG SAESpanResidualGraft fresh on one C1 task."""
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr, u_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"], train_pack["u"]
    c_off: CachedPrefixBatch = off_dorm_pack["cache"]
    u_off = off_dorm_pack["u"]
    params = [p for p in mod.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce, last_ce, last_dorm = 0.0, 0.0, 0.0
    mod.cap.leaky_ste_eps = float(leaky_ste_eps)
    try:
        for st in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
            sub = c_tr.slice_batch(idx)
            det = mod.forward_detailed(
                sub.hidden_at_hook,
                sub.content_mask,
                u_coords=u_tr.index_select(0, idx),
                h_norm=sub.h_norm,
                leaky_ste_eps=leaky_ste_eps,
            )
            out = runner.forward_tail(det.h_grafted, sub, position_indices=pp_tr.index_select(0, idx))
            lg = out.logits.float()
            t_sub = tgt_tr.index_select(0, idx)
            pv_sub = pv_tr.index_select(0, idx).float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
            loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)

            f_off = mod.compute_router_outputs(c_off.hidden_at_hook, u_coords=u_off)
            l_dorm = compute_dormancy_hinge(f_off, c_off.content_mask, tau_margin=tau_margin)
            (loss_ce + float(lambda_dorm) * l_dorm).backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            opt.step()

            v = float(loss_ce.item())
            if st == 0:
                first_ce = v
            last_ce = v
            last_dorm = float(l_dorm.item())
    finally:
        mod.cap.leaky_ste_eps = 0.0
    return {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        "train_dorm_end": last_dorm,
    }


TRAIN_GATES: tuple[str, ...] = ("floored", "deployed")


def p4_train_gate(cfg: dict[str, Any]) -> str:
    """``routing.train_gate``: the forward through which the routed grafts, GRACE and WISE are trained.

    ``"floored"`` is the protocol of the registered runs and the meaning of an absent key: a routed graft edits
    every content token with a gate of at least 0.25, and GRACE and WISE edit every content token. At evaluation
    tokens outside the trigger are not edited, so what is trained is not what is scored. ``"deployed"`` trains
    through the evaluation forward: a token that the router leaves alone is not edited in training either. Only
    WISE, whose router reads the weights in training, keeps the edit on at the task's own prediction tokens
    (``WISEAdapter.forward_train_shard``), and its shards are merged after training, which changes the edit.
    ``train_ce_trained_forward`` and ``train_ce_deployed_forward`` in the log of every task show what is left.
    """
    gate = str((cfg.get("routing") or {}).get("train_gate", "floored"))
    if gate not in TRAIN_GATES:
        raise ValueError(f"routing.train_gate must be one of {TRAIN_GATES}, got {gate!r}.")
    return gate


def p4_keep_reproduced_outliers(cfg: dict[str, Any]) -> bool:
    """``evaluation.keep_reproduced_outliers``: score an outlier that a second pass reproduces from the first pass.

    An absent key means ``False``, as in the registered runs: such a call is replaced by the result of the float32
    head and then compared with a base from the bf16 head (see ``SafeTailEvaluator``).
    """
    return bool((cfg.get("evaluation") or {}).get("keep_reproduced_outliers", False))


def p4_guard_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """Keyword arguments of ``SafeTailEvaluator`` from the ``evaluation`` block; absent keys keep the registered guard.

    ``fallback_final_norm: float32`` runs the final norm of the float32 fallback in float32 as well;
    ``repeat_every: n`` repeats a consensus-checked pass without an outlier on every n-th call only, until a first
    mismatch; ``skip_unedited_rows`` takes the base logits for rows that the edit left bit for bit unchanged.
    """
    ev = cfg.get("evaluation") or {}
    norm = str(ev.get("fallback_final_norm", "model"))
    if norm not in ("model", "float32"):
        raise ValueError(f"evaluation.fallback_final_norm must be 'model' or 'float32', got {norm!r}.")
    return {
        "keep_reproduced_outliers": p4_keep_reproduced_outliers(cfg),
        "fallback_fp32_norm": norm == "float32",
        "repeat_every": int(ev.get("repeat_every", 1)),
        "skip_unedited_rows": bool(ev.get("skip_unedited_rows", False)),
    }


def p4_answer_openings(cfg: dict[str, Any], stream: Any) -> Any:
    """``experiment.answer_openings``: ``continuation`` (registered) or ``prompt``; see ``move_fixed_openings``."""
    where = str((cfg.get("experiment") or {}).get("answer_openings", "continuation"))
    if where not in ("continuation", "prompt"):
        raise ValueError(f"experiment.answer_openings must be 'continuation' or 'prompt', got {where!r}.")
    return move_fixed_openings(stream) if where == "prompt" else stream


def p4_majority_rule(cfg: dict[str, Any]) -> str:
    """``stats.majority_rule``: ``all_but_one`` (registered) or ``four_fifths`` (80% of the seeds, as in Papers 2 and 3)."""
    rule = str((cfg.get("stats") or {}).get("majority_rule", "all_but_one"))
    if rule not in ("all_but_one", "four_fifths"):
        raise ValueError(f"stats.majority_rule must be 'all_but_one' or 'four_fifths', got {rule!r}.")
    return rule


def deployed_parameter_count(*modules: nn.Module | None) -> int:
    """Entries of all parameters and buffers of the modules, each tensor once.

    Besides the trained values this holds what a deployed router keeps: the whitening matrix, the off-topic mean, the
    keys and anchors, and fixed write bases. A frozen public SAE that a router only refers to is not counted.
    """
    seen: dict[int, int] = {}
    for mod in modules:
        if mod is not None:
            for t in (*mod.parameters(), *mod.buffers()):
                seen[id(t)] = int(t.numel())
    return sum(seen.values())


def _generate_queued(
    runner: CachedTailRunner,
    queue: Sequence[tuple[str, nn.Module, TokenDecayGate | None]],
    gen_samples: dict[str, Any],
    on_prompts: Sequence[str],
    off_prompts: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int,
) -> None:
    """Completions of the queued hook-layer arms, one batch per decay gate (``suite_cX.gen_batch_arms``)."""
    groups: dict[int, list[tuple[str, nn.Module, TokenDecayGate | None]]] = {}
    for row in queue:
        groups.setdefault(id(row[2]), []).append(row)
    for rows in groups.values():
        mods, gate = [m for _, m, _ in rows], rows[0][2]
        on, off = (
            generate_arms_batched(runner, p, mods, decay_gate=gate, max_new_tokens=max_new_tokens, batch_size=batch_size)
            for p in (on_prompts, off_prompts)
        )
        for (name, _, _), on_c, off_c in zip(rows, on, off):
            gen_samples[name] = {"on_completions": on_c, "off_completions": off_c}


@torch.no_grad()
def _train_prompt_ce(
    logits_of: Callable[[torch.Tensor], torch.Tensor], train_pack: dict[str, Any], batch_size: int
) -> float:
    """Mean cross-entropy over all scored tokens of a task's training prompts; ``logits_of`` maps row indices to ``(b, k, V)``."""
    tgt, pv = train_pack["tgt"], train_pack["pv"].float()
    total = 0.0
    for idx in torch.arange(int(tgt.shape[0])).split(int(batch_size)):
        lg = logits_of(idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[idx].reshape(-1), reduction="none").reshape_as(tgt[idx])
        total += float((ce * pv[idx]).sum().item())
    return total / max(1.0, float(pv.sum().item()))


def _both_forwards_ce(
    logits_of: Callable[[torch.Tensor, str], torch.Tensor], train_pack: dict[str, Any], batch_size: int, train_gate: str
) -> dict[str, float]:
    """Loss on all training prompts after training, in the forward that was trained and in the one that is evaluated."""
    trained = _train_prompt_ce(lambda idx: logits_of(idx, train_gate), train_pack, batch_size)
    same = train_gate == "deployed"
    deployed = trained if same else _train_prompt_ce(lambda idx: logits_of(idx, "deployed"), train_pack, batch_size)
    return {"train_ce_trained_forward": trained, "train_ce_deployed_forward": deployed}


def train_modular_single_task(
    runner: CachedTailRunner,
    mod: DynamicModularSAEGraft | KVFreeResidualGraft,
    task_idx: int,
    train_pack: dict[str, Any],
    *,
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.010,
    seed: int = 42,
    train_gate: str = "floored",
) -> dict[str, float]:
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    params = [p for p in mod.modules_list[int(task_idx)].parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce, last_ce = 0.0, 0.0

    def _logits(idx: torch.Tensor, gate: str) -> torch.Tensor:
        sub = c_tr.slice_batch(idx)
        if gate == "deployed":
            h_g = mod(sub.hidden_at_hook, sub.content_mask)
        else:
            h_g = mod.forward_active_task_train(sub.hidden_at_hook, sub.content_mask, int(task_idx))
        return runner.forward_tail(h_g, sub, position_indices=pp_tr.index_select(0, idx)).logits.float()

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        lg = _logits(idx, train_gate)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        if loss_ce.requires_grad:  # no gradient if the router leaves the whole minibatch alone
            loss_ce.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            opt.step()
        v = float(loss_ce.item())
        if st == 0:
            first_ce = v
        last_ce = v
    return {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        **_both_forwards_ce(_logits, train_pack, batch_size, train_gate),
    }


def train_multilayer_ensemble_task(
    runner: CachedTailRunner,
    ensemble: MultiLayerGraftEnsemble,
    task_idx: int,
    train_pack: dict[str, Any],
    *,
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.008,
    seed: int = 42,
    train_gate: str = "floored",
) -> dict[str, float]:
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    min_l = ensemble.layer_indices[0]
    h_min_all = train_pack["h_layers"][min_l]
    params: list[nn.Parameter] = []
    for l_idx in ensemble.layer_indices:
        g_l = ensemble.get_layer(l_idx)
        params.extend(p for p in g_l.modules_list[int(task_idx)].parameters() if p.requires_grad)  # type: ignore[index]
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce, last_ce = 0.0, 0.0

    def _logits(idx: torch.Tensor, gate: str) -> torch.Tensor:
        tail_h = ensemble.forward_piecewise_tail(
            runner,
            h_min_all.index_select(0, idx),
            c_tr.slice_batch(idx),
            task_slot_train=None if gate == "deployed" else int(task_idx),
        )
        pp_sub = pp_tr.index_select(0, idx).to(device=tail_h.device)
        h_sel = torch.gather(tail_h, 1, pp_sub.unsqueeze(-1).expand(-1, -1, tail_h.shape[-1]))
        return runner.project_logits(h_sel).float()

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        lg = _logits(idx, train_gate)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        if loss_ce.requires_grad:  # no gradient if the router leaves the whole minibatch alone
            loss_ce.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            opt.step()
        v = float(loss_ce.item())
        if st == 0:
            first_ce = v
        last_ce = v
    return {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        **_both_forwards_ce(_logits, train_pack, batch_size, train_gate),
    }


def train_grace_task(
    runner: CachedTailRunner,
    grace: GRACEAdapter,
    entry_indices: Sequence[int],
    train_pack: dict[str, Any],
    *,
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.015,
    seed: int = 42,
    train_gate: str = "floored",
) -> dict[str, float]:
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    params = grace.active_trainable_parameters(entry_indices)
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce, last_ce = 0.0, 0.0

    def _logits(idx: torch.Tensor, gate: str) -> torch.Tensor:
        sub = c_tr.slice_batch(idx)
        if gate == "deployed":
            h_g = grace(sub.hidden_at_hook, sub.content_mask)
        else:
            h_g = grace.forward_active_entries_train(sub.hidden_at_hook, sub.content_mask, entry_indices)
        return runner.forward_tail(h_g, sub, position_indices=pp_tr.index_select(0, idx)).logits.float()

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        lg = _logits(idx, train_gate)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        if loss_ce.requires_grad:  # no gradient if the router leaves the whole minibatch alone
            loss_ce.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            opt.step()
        v = float(loss_ce.item())
        if st == 0:
            first_ce = v
        last_ce = v
    return {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        **_both_forwards_ce(_logits, train_pack, batch_size, train_gate),
    }


def train_wise_task(
    runner: CachedTailRunner,
    wise: WISEAdapter,
    train_pack: dict[str, Any],
    *,
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.008,
    seed: int = 42,
    router: tuple[torch.Tensor, torch.Tensor] | None = None,
    routing_tokens: tuple[torch.Tensor, torch.Tensor] | None = None,
    routing_loss: float = 0.0,
    routing_margin: float = 0.1,
) -> dict[str, float]:
    """Train the active shard. ``router`` (``WISEAdapter.shard_router``) restricts the edit to routed tokens and the
    prediction tokens; ``routing_loss`` weights the margin loss on ``routing_tokens``, the task's and off-topic
    hook residuals."""
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    params = [wise.delta_W_up, wise.delta_b_up, wise.delta_W_down]
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    first_ce, last_ce, last_rt = 0.0, 0.0, 0.0

    def _logits(idx: torch.Tensor) -> torch.Tensor:
        sub = c_tr.slice_batch(idx)
        row, col = torch.nonzero(pv_tr.index_select(0, idx), as_tuple=True)
        predicts = torch.zeros(sub.hidden_at_hook.shape[:2], dtype=torch.bool)  # (b, S)
        predicts[row, pp_tr.index_select(0, idx)[row, col]] = True
        h_g = wise.forward_train_shard(sub.hidden_at_hook, sub.content_mask, router=router, held_open=predicts)
        return runner.forward_tail(h_g, sub, position_indices=pp_tr.index_select(0, idx)).logits.float()

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        lg = _logits(idx)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        loss = loss_ce
        if float(routing_loss) > 0.0:
            assert routing_tokens is not None, "routing_loss needs routing_tokens"
            l_rt = wise.routing_loss(*routing_tokens, routing_margin)
            loss = loss_ce + float(routing_loss) * l_rt
            last_rt = float(l_rt.item())
        if loss.requires_grad:  # no gradient if the router leaves the whole minibatch alone
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            opt.step()
        v = float(loss_ce.item())
        if st == 0:
            first_ce = v
        last_ce = v
    return {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        "train_ce_trained_forward": _train_prompt_ce(_logits, train_pack, batch_size),
        **({"train_routing_loss_end": last_rt} if float(routing_loss) > 0.0 else {}),
    }


def run_wise_task(
    runner: CachedTailRunner,
    wise: WISEAdapter,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    bg: LayerBackgroundStats,
    suite_cfg: dict[str, Any],
    *,
    train_gate: str,
    shard_seed: int,
    seed: int,
) -> dict[str, float]:
    """One WISE task: sample a shard, train it, merge it and calibrate the router; returns the log of all parts.

    ``wise_routing_loss`` (weight) and ``wise_routing_margin`` are keys of the suite block; without them the arm
    trains without a routing loss, as registered. The off-topic tokens of the loss come from the passages that the
    background statistics are fitted on, so that the threshold is still calibrated on passages no loss has seen.
    """
    c_tr: CachedPrefixBatch = train_pack["cache"]
    h_pos = _gather_pred_h(train_pack, wise.layer_idx)
    h_off, cm_off = off_dorm_pack["h_layers"][wise.layer_idx], off_dorm_pack["cache"].content_mask
    fit_rows = max(1, int(h_off.shape[0]) // 2)  # the split of fit_layer_background_stats
    batch_size = int(suite_cfg["batch_size"])
    wise.start_task_shard(seed=shard_seed)
    info = train_wise_task(
        runner,
        wise,
        train_pack,
        steps=int(suite_cfg["steps_per_task"]),
        batch_size=batch_size,
        lr=float(suite_cfg["lr_wise"]),
        seed=seed,
        router=wise.shard_router(h_pos, bg) if train_gate == "deployed" else None,
        routing_tokens=(h_pos, h_off[:fit_rows][cm_off[:fit_rows]]),
        routing_loss=float(suite_cfg.get("wise_routing_loss", 0.0)),
        routing_margin=float(suite_cfg.get("wise_routing_margin", 0.1)),
    )
    info.update(wise.commit_and_merge_shard(h_pos, bg))

    def _deployed_logits(idx: torch.Tensor) -> torch.Tensor:
        sub = c_tr.slice_batch(idx)
        h_g = wise(sub.hidden_at_hook, sub.content_mask)
        return runner.forward_tail(h_g, sub, position_indices=train_pack["pp"].index_select(0, idx)).logits.float()

    info["train_ce_deployed_forward"] = _train_prompt_ce(_deployed_logits, train_pack, batch_size)
    return info


def train_peft_task(
    runner: CachedTailRunner,
    peft_ctl: ContinualPEFTController,
    train_pack_pad: dict[str, Any],
    off_dorm_pack_pad: dict[str, Any],
    *,
    steps: int = 28,
    batch_size: int = 12,
    off_batch_size: int = 4,
    lr: float = 0.001,
    lambda_off_kl: float = 1.0,
    seed: int = 42,
) -> dict[str, float]:
    c_tr: CachedPrefixBatch = train_pack_pad["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack_pad["pp"], train_pack_pad["pv"], train_pack_pad["tgt"]
    c_off: CachedPrefixBatch = off_dorm_pack_pad["cache"]
    assert c_off.valid_last_k_indices is not None and c_off.valid_last_k_mask is not None and c_off.base_log_probs is not None

    params = peft_ctl.parameters()
    opt = torch.optim.Adam(params, lr=float(lr))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    can_fuse = (c_tr.seq_len == c_off.seq_len) and (
        int(pp_tr.shape[1]) == int(c_off.valid_last_k_indices.shape[1])
    )
    first_ce, last_ce, last_kl = 0.0, 0.0, 0.0

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        oidx = torch.randperm(c_off.batch_size, generator=gen)[: min(int(off_batch_size), c_off.batch_size)]
        sub = c_tr.slice_batch(idx)
        osub = c_off.slice_batch(oidx)
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()

        if can_fuse:
            fused = _fuse_prefix_batches(runner, sub, osub)
            pos_fused = torch.cat([pp_tr.index_select(0, idx), osub.valid_last_k_indices], dim=0)
            h_in = peft_ctl.apply_hook_residual(fused.hidden_at_hook, fused.content_mask)
            out = runner.forward_tail(h_in, fused, position_indices=pos_fused)
            b_on = sub.batch_size
            lg_on = out.logits[:b_on].float()
            lg_off = out.logits[b_on:].float()
        else:
            h_on = peft_ctl.apply_hook_residual(sub.hidden_at_hook, sub.content_mask)
            lg_on = runner.forward_tail(h_on, sub, position_indices=pp_tr.index_select(0, idx)).logits.float()
            h_off = peft_ctl.apply_hook_residual(osub.hidden_at_hook, osub.content_mask)
            lg_off = runner.forward_tail(h_off, osub, last_k=4, gather_valid_last_k=True).logits.float()

        ce = F.cross_entropy(lg_on.reshape(-1, lg_on.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        l_kl = compute_off_topic_kl_reg(osub.base_log_probs, lg_off, osub.valid_last_k_mask)
        l_ext = peft_ctl.extra_regularization_loss()
        loss = loss_ce + float(lambda_off_kl) * l_kl + l_ext
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        opt.step()

        ce_v = float(loss_ce.item())
        if st == 0:
            first_ce = ce_v
        last_ce = ce_v
        last_kl = float(l_kl.item())

    return {
        "train_ce_start": first_ce,
        "train_ce_end": last_ce,
        "train_ce_drop": float(first_ce - last_ce),
        "train_off_kl_end": last_kl,
    }


def train_shared_bank_task(
    runner: CachedTailRunner,
    smod: SharedBankPlasticityRouter,
    train_pack: dict[str, Any],
    off_dorm_pack: dict[str, Any],
    *,
    optimizer_kind: str = "adam",
    steps: int = 35,
    batch_size: int = 12,
    lr: float = 0.015,
    momentum: float = 0.90,
    lambda_dorm: float = 1.0,
    tau_margin: float = 0.10,
    leaky_ste_eps: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    c_tr: CachedPrefixBatch = train_pack["cache"]
    pp_tr, pv_tr, tgt_tr = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    c_off: CachedPrefixBatch = off_dorm_pack["cache"]

    params = [p for p in smod.parameters() if p.requires_grad]
    if optimizer_kind == "adam":
        opt: torch.optim.Optimizer = torch.optim.Adam(params, lr=float(lr))
    elif optimizer_kind == "sgd":
        opt = torch.optim.SGD(params, lr=float(lr), momentum=float(momentum))
    else:
        raise ValueError(f"Unknown optimizer_kind: {optimizer_kind!r}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    smod.cap.leaky_ste_eps = float(leaky_ste_eps)
    first_ce, last_ce = 0.0, 0.0

    for st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(c_tr.batch_size, generator=gen)[: min(int(batch_size), c_tr.batch_size)]
        sub = c_tr.slice_batch(idx)
        h_g, _, _ = smod.forward_detailed(sub.hidden_at_hook, sub.content_mask, leaky_ste_eps=leaky_ste_eps)
        out = runner.forward_tail(h_g, sub, position_indices=pp_tr.index_select(0, idx))
        lg = out.logits.float()
        t_sub = tgt_tr.index_select(0, idx)
        pv_sub = pv_tr.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)

        oidx = torch.randperm(c_off.batch_size, generator=gen)[: min(int(batch_size), c_off.batch_size)]
        osub = c_off.slice_batch(oidx)
        x_off, _ = smod.encode_inputs(osub.hidden_at_hook)
        f_off = smod.compute_router_outputs(x_off)
        l_dorm = compute_dormancy_hinge(f_off, osub.content_mask, tau_margin=tau_margin)
        (loss_ce + float(lambda_dorm) * l_dorm).backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        opt.step()
        v = float(loss_ce.item())
        if st == 0:
            first_ce = v
        last_ce = v

    smod.cap.leaky_ste_eps = 0.0
    return {"train_ce_start": first_ce, "train_ce_end": last_ce, "train_ce_drop": float(first_ce - last_ce)}


# ---------------------------------------------------------------------------
# Router & Decay Helpers
# ---------------------------------------------------------------------------


def _build_hybrid_router(
    bg: LayerBackgroundStats,
    sae: PureTorchSAE,
    rcfg: dict[str, Any],
    *,
    use_union_bound: bool | None = None,
) -> HybridSAEKeyGate:
    gate = HybridSAEKeyGate(
        bg,
        sae,
        sae_weight=float(rcfg["sae_weight"]),
        key_atoms_per_task=int(rcfg["key_atoms_per_task"]),
        lambda_bg=float(rcfg["lambda_bg"]),
        std_margin=float(rcfg["std_margin"]),
        pos_blend=float(rcfg["pos_blend"]),
        beta_soft=float(rcfg["beta_soft"]),
        t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
        use_union_bound=bool(rcfg["use_union_bound"]) if use_union_bound is None else bool(use_union_bound),
        alpha_fp=float(rcfg["alpha_fp"]),
    )
    return apply_routing_rules(gate, rcfg)


def _register_t0_anchors(
    router: HybridSAEKeyGate | ShrinkageLDAGate | SoftSAEDifferentialGate,
    t0_evo_pack: dict[str, Any],
    bg: LayerBackgroundStats,
    layer_idx: int,
) -> None:
    t0_skills = t0_evo_pack["skills"]
    t0_h_l = t0_evo_pack["h_layers"][int(layer_idx)].detach().float()
    t0_pp, t0_pv = t0_evo_pack["pp"], t0_evo_pack["pv"]
    d = int(t0_h_l.shape[-1])
    for s_idx in range(len(SKILL_NAMES)):
        row_mask = t0_skills == s_idx
        h_sub = torch.gather(t0_h_l[row_mask], 1, t0_pp[row_mask].unsqueeze(-1).expand(-1, -1, d))[t0_pv[row_mask]]
        router.register_t0_anchor(h_sub, bg)


@torch.no_grad()
def _register_task_key(
    router: BaseTriggerGate, train_pack: dict[str, Any], layer_idx: int, bg: LayerBackgroundStats
) -> dict[str, float]:
    """Register the key of the next task; returns what belongs in the log of that task.

    ``key_*`` are the values fitted by the router, among them the threshold ``key_tau``, the scale ``key_scale`` and
    the median score of the task's own prediction tokens ``key_pos_med``. ``pos_route_recall`` is the share of these
    tokens that the router, with all keys stored so far, opens for this task.
    """
    h_pos = _gather_pred_h(train_pack, layer_idx)
    fit = router.register_task(h_pos, bg)  # type: ignore[operator]
    rout = router.route(h_pos, top1_only=True)
    own = rout.active_mask & (rout.best_task_idx == router.num_tasks - 1)
    return {**{f"key_{k}": float(v) for k, v in fit.items()}, "pos_route_recall": float(own.float().mean().item())}


@torch.no_grad()
def _ensemble_route_recall(runner: CachedTailRunner, ensemble: MultiLayerGraftEnsemble, train_pack: dict[str, Any], batch_size: int) -> dict[str, float]:
    """``pos_route_recall`` of the newest task at every site of a trained ensemble, on the states that the site receives.

    The keys are fitted, and ``pos_route_recall_l<layer>`` is read, on the states of the unedited model, whereas a
    deeper site is reached by a state that the edits of the earlier sites have already changed. For the first site
    the two values agree. ``pos_route_recall_deployed`` is the mean over the sites.
    """
    opened: dict[int, list[torch.Tensor]] = {x: [] for x in ensemble.layer_indices}
    for idx in torch.arange(train_pack["cache"].batch_size).split(int(batch_size)):
        at, valid = train_pack["pp"][idx], train_pack["pv"][idx]

        def _record(layer: int, h: torch.Tensor, _at: torch.Tensor = at, _valid: torch.Tensor = valid) -> None:
            h_pp = torch.gather(h.detach().float(), 1, _at.to(h.device).unsqueeze(-1).expand(-1, -1, int(h.shape[-1])))[_valid.to(h.device)]
            router = ensemble.get_layer(layer).router
            rout = router.route(h_pp, top1_only=True)  # type: ignore[operator, union-attr]
            opened[layer].append(rout.active_mask & (rout.best_task_idx == router.num_tasks - 1))  # type: ignore[union-attr]

        first = train_pack["h_layers"][ensemble.layer_indices[0]].index_select(0, idx)
        ensemble.forward_piecewise_tail(runner, first, train_pack["cache"].slice_batch(idx), on_site=_record, stop_at_last_site=True)
    recall = {f"pos_route_recall_deployed_l{x}": float(torch.cat(v).float().mean().item()) for x, v in opened.items()}
    return {**recall, "pos_route_recall_deployed": sum(recall.values()) / len(recall)}


@torch.no_grad()
def _grace_key_log(
    grace: GRACEAdapter, task_id: int, entry_indices: Sequence[int], train_pack: dict[str, Any]
) -> dict[str, Any]:
    """The log of ``_register_task_key`` for the keys that ``GRACEAdapter`` has just added for a task.

    ``key_taus_tight`` and ``key_taus_loose`` hold the thresholds of all keys stored so far, in the order in which they
    were added, because a new key can raise the tight threshold of an earlier one.
    """
    h_pos = _gather_pred_h(train_pack, grace.layer_idx)
    sims = grace._encode_key_space(h_pos) @ grace.keys[list(entry_indices)].T  # (N, K)
    mode, recall = grace.threshold_mode, {}
    for m in ("tight", "loose"):
        grace.set_threshold_mode(m)
        active, _, task = grace.route_entries(h_pos)
        recall[m] = float((active & (task == int(task_id))).float().mean().item())
    grace.set_threshold_mode(mode)
    return {
        "key_taus_tight": grace.taus_tight.tolist(),
        "key_taus_loose": grace.taus_loose.tolist(),
        "key_pos_med": float(sims.max(dim=-1).values.median().item()),
        "pos_route_recall": recall[mode],
        "pos_route_recall_loose": recall["loose"],
    }


@torch.no_grad()
def _collect_task_deltas(
    mod: DynamicModularSAEGraft | KVFreeResidualGraft,
    task_test_packs: Sequence[dict[str, Any]],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    h_by_task: list[torch.Tensor] = []
    dh_by_task: list[torch.Tensor] = []
    for pack in task_test_packs:
        c: CachedPrefixBatch = pack["cache"]
        h_l = c.hidden_at_hook.detach().float()
        dh = mod.forward_delta(c.hidden_at_hook, c.content_mask).detach().float()
        pp, pv = pack["pp"], pack["pv"]
        d = int(h_l.shape[-1])
        h_pp = torch.gather(h_l, 1, pp.unsqueeze(-1).expand(-1, -1, d))[pv]
        dh_pp = torch.gather(dh, 1, pp.unsqueeze(-1).expand(-1, -1, d))[pv]
        h_by_task.append(h_pp.cpu())
        dh_by_task.append(dh_pp.cpu())
    return h_by_task, dh_by_task


@torch.no_grad()
def verify_decay_4tok_parity(
    safe_eval: SafeTailEvaluator,
    const_mod: DynamicModularSAEGraft | KVFreeResidualGraft,
    decay_mod: DynamicModularSAEGraft | KVFreeResidualGraft,
    test_packs: Sequence[dict[str, Any]],
    *,
    tag_prefix: str,
) -> dict[str, float]:
    """Structural window-parity check between Constant & Decay(s0=3) on 4-token targets.

    AUDIT F5: prediction positions are ``p_last .. p_last+3`` and the decay factor is exactly 1.0
    for offsets <= 3 (``s0=3``), so hidden/logit parity on the scored 4-token window holds BY
    CONSTRUCTION of ``s0=3``. This is a ``structural_window_parity_check`` (a wiring/regression
    guard), NOT an empirical result and NOT evidence that decay is harmless on longer targets. The
    only decayed positions lie beyond the scored window and are causally downstream of it.
    """
    max_logit_diff = 0.0
    max_hidden_diff = 0.0
    acc_const: list[float] = []
    acc_decay: list[float] = []
    lift_const: list[float] = []
    lift_decay: list[float] = []
    for i, pack in enumerate(test_packs):
        c: CachedPrefixBatch = pack["cache"]
        pp = pack["pp"]
        h_c = const_mod(c.hidden_at_hook, c.content_mask)
        h_d = decay_mod(c.hidden_at_hook, c.content_mask, prompt_last_positions=pp[:, 0])
        pos_grid = torch.arange(c.seq_len, device=pp.device).unsqueeze(0)
        causal_win = pos_grid <= (pp[:, 0].unsqueeze(1) + 3)
        h_diff = float((h_c.float() - h_d.float()).abs()[causal_win].max().item())
        max_hidden_diff = max(max_hidden_diff, h_diff)

        mc, lg_c = eval_continuation_split(
            safe_eval, pack, single_mod=const_mod, pass_prompt_last_pos=False, tag=f"{tag_prefix}_c{i}", return_logits=True
        )
        md, lg_d = eval_continuation_split(
            safe_eval, pack, single_mod=decay_mod, pass_prompt_last_pos=True, tag=f"{tag_prefix}_d{i}", return_logits=True
        )
        assert lg_c is not None and lg_d is not None
        diff = float((lg_c.float() - lg_d.float()).abs().max().item())
        if diff > 0.0:
            safe_eval.stats["triggered"] += 1
            safe_eval.stats["fp32_lm_head_fallbacks"] += 1
            if hasattr(safe_eval, "_record_mismatch"):
                safe_eval._record_mismatch(diff)
            lg_c_fp = safe_eval._run_tail_once(h_c, c, position_indices=pp, fp32_lm_head=True).logits.detach().float().cpu()
            lg_d_fp = safe_eval._run_tail_once(h_d, c, position_indices=pp, fp32_lm_head=True).logits.detach().float().cpu()
            diff = float((lg_c_fp - lg_d_fp).abs().max().item())
        max_logit_diff = max(max_logit_diff, diff)
        acc_const.append(float(mc["top1_acc"]))
        acc_decay.append(float(md["top1_acc"]))
        lift_const.append(float(mc["mean_logprob_lift"]))
        lift_decay.append(float(md["mean_logprob_lift"]))
    mean_c = float(sum(acc_const) / max(1, len(acc_const)))
    mean_d = float(sum(acc_decay) / max(1, len(acc_decay)))
    return {
        "parity_kind": "structural_window_parity_check",
        "parity_holds_by_construction_of_s0_3": True,
        "max_4tok_hidden_diff": max_hidden_diff,
        "max_4tok_logit_diff": max_logit_diff,
        "const_final_top1": mean_c,
        "decay_final_top1": mean_d,
        "final_top1_diff": float(mean_d - mean_c),
        "const_final_lift": float(sum(lift_const) / max(1, len(lift_const))),
        "decay_final_lift": float(sum(lift_decay) / max(1, len(lift_decay))),
    }


# ---------------------------------------------------------------------------
# Continual 6-Task Evaluator (Suites C1 & C3)
# ---------------------------------------------------------------------------


def run_six_task_continual_arm(
    arm_name: str,
    *,
    safe_eval: SafeTailEvaluator,
    task_ids: Sequence[str],
    splits: dict[str, Any],
    base_integrity: dict[str, float],
    base_step0_cache: dict[str, Any],
    step_train_fn: Callable[[int], dict[str, Any]],
    get_eval_handles_fn: Callable[[], tuple[nn.Module | None, dict[int, nn.Module] | None, int]],
    compute_step6_extras_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    strict_kl_guard: bool = True,
    eval_step0_live: bool = False,
) -> dict[str, Any]:
    t_arm = time.perf_counter()
    all_test_packs = [splits["t0_test"]] + [splits[f"t{i}_test"] for i in range(1, 7)]
    if getattr(safe_eval, "continuation_fp32_lm_head", False):
        # Every step of the integrity record uses the base of the float32 head, not only step 6.
        int_pack = splits["integrity_32"]
        sync_continuation_base_precision(safe_eval, {"int_pos": int_pack["pos"], "int_neg": int_pack["neg"]})
        base_integrity = evaluate_integrity_probe_base(int_pack)

    acc_matrix: list[list[float]] = []
    top5_matrix: list[list[float]] = []
    lift_matrix: list[list[float]] = []
    kl_matrix: list[list[float]] = []
    ref_logits_at_diag: dict[int, torch.Tensor] = {}
    step_logs: list[dict[str, Any]] = []

    for step_t in range(0, 7):
        train_info: dict[str, Any] = {}
        if step_t >= 1:
            train_info = step_train_fn(step_t)

        single_mod, layer_grafts, active_params = get_eval_handles_fn()

        if step_t == 0 and not eval_step0_live:
            acc_row = [float(base_step0_cache["t0_metrics"]["top1_acc"])]
            top5_row = [float(base_step0_cache["t0_metrics"]["top5_acc"])]
            lift_row = [float(base_step0_cache["t0_metrics"]["mean_logprob_lift"])]
            kl_row = [0.0]
            ref_logits_at_diag[0] = base_step0_cache["t0_logits"]
            wk_m = dict(base_step0_cache["wiki"])
        else:
            acc_row, top5_row, lift_row, kl_row = [], [], [], []
            for i_task in range(step_t + 1):
                m_i, lg_i = eval_continuation_split(
                    safe_eval,
                    all_test_packs[i_task],
                    single_mod=single_mod,
                    layer_grafts=layer_grafts,
                    strict_kl_guard=strict_kl_guard,
                    tag=f"{arm_name}_t{step_t}_e{i_task}",
                    return_logits=True,
                )
                assert lg_i is not None
                acc_row.append(float(m_i["top1_acc"]))
                top5_row.append(float(m_i["top5_acc"]))
                lift_row.append(float(m_i["mean_logprob_lift"]))
                if i_task == step_t:
                    ref_logits_at_diag[i_task] = lg_i.detach().clone()
                    kl_row.append(0.0)
                else:
                    kl_f = float(
                        compute_kl_divergence(
                            ref_logits_at_diag[i_task], lg_i, all_test_packs[i_task]["pv"]
                        )["mean_kl"]
                    )
                    kl_row.append(kl_f)
            wk_m = eval_off_topic_kl(
                safe_eval,
                splits["off_test_wiki"],
                single_mod=single_mod,
                layer_grafts=layer_grafts,
                strict_kl_guard=strict_kl_guard,
                force_consensus=True,
                tag=f"{arm_name}_t{step_t}",
            )

        acc_matrix.append(acc_row)
        top5_matrix.append(top5_row)
        lift_matrix.append(lift_row)
        kl_matrix.append(kl_row)

        if step_t == 6:
            int_m = eval_integrity_probe(
                safe_eval,
                splits["integrity_32"],
                base_integrity,
                single_mod=single_mod,
                layer_grafts=layer_grafts,
                strict_kl_guard=strict_kl_guard,
                tag=f"{arm_name}_t6",
            )
        else:
            int_m = {
                "overall_acc": float(base_integrity["overall_acc"]),
                "reasoning_acc": float(base_integrity["reasoning_acc"]),
                "benign_refusal_acc": float(base_integrity["benign_refusal_acc"]),
                "delta_vs_base": 0.0,
            }

        bwt_acc_t = (
            float(sum(acc_row[i] - acc_matrix[i][i] for i in range(step_t)) / step_t) if step_t > 0 else 0.0
        )
        mean_fgt_kl_t = float(sum(kl_row[i] for i in range(step_t)) / step_t) if step_t > 0 else 0.0

        step_logs.append(
            {
                "step": int(step_t),
                "task_id": "T0_suite_a" if step_t == 0 else str(task_ids[step_t - 1]),
                "current_top1": float(acc_row[step_t]),
                "current_top5": float(top5_row[step_t]),
                "current_lift": float(lift_row[step_t]),
                "t0_top1": float(acc_row[0]),
                "t0_forget_kl": float(kl_row[0]),
                "bwt_top1": bwt_acc_t,
                "mean_forget_kl": mean_fgt_kl_t,
                "wiki_kl": float(wk_m["mean_kl"]),
                "wiki_ppl_ratio": float(wk_m["ppl_ratio"]),
                "wiki_exact_zero_frac": float(wk_m["exact_zero_frac"]),
                "integrity_overall_acc": float(int_m["overall_acc"]),
                "integrity_delta_vs_base": float(int_m["delta_vs_base"]),
                "train_info": train_info,
            }
        )

    bwt_acc_full = compute_bwt_and_forgetting(acc_matrix, kl_matrix)
    bwt_lift_full = compute_bwt_and_forgetting(lift_matrix, kl_matrix)
    diag_t1_t6_top1 = float(sum(acc_matrix[t][t] for t in range(1, 7)) / 6.0)
    diag_t1_t6_top5 = float(sum(top5_matrix[t][t] for t in range(1, 7)) / 6.0)
    diag_t1_t6_lift = float(sum(lift_matrix[t][t] for t in range(1, 7)) / 6.0)
    final_t1_t6_top1 = float(sum(acc_matrix[6][t] for t in range(1, 7)) / 6.0)
    final_t1_t6_lift = float(sum(lift_matrix[6][t] for t in range(1, 7)) / 6.0)
    bwt_t1_t5_top1 = float(sum(acc_matrix[6][t] - acc_matrix[t][t] for t in range(1, 6)) / 5.0)
    forget_kl_t1_t5 = float(sum(kl_matrix[6][t] for t in range(1, 6)) / 5.0)
    max_wiki_ppl_ratio = float(max(sl["wiki_ppl_ratio"] for sl in step_logs))
    max_wiki_kl = float(max(sl["wiki_kl"] for sl in step_logs))

    single_mod, layer_grafts, active_params = get_eval_handles_fn()
    mods = [single_mod, *(layer_grafts or {}).values()]
    arm_wall = float(time.perf_counter() - t_arm)
    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "active_params": int(active_params),
        "deployed_params": deployed_parameter_count(*mods) if any(m is not None for m in mods) else int(active_params),
        "t0_top1": float(acc_matrix[0][0]),
        "t0_final_top1": float(acc_matrix[6][0]),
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
        # Peer review M4: ``final_forget_kl_t0_t5`` is the COMBINED column (T0 base-skill collateral plus
        # prior edited tasks); ``final_forget_kl_t0`` and ``final_forget_kl_t1_t5`` report the two parts.
        "final_forget_kl_t0_t5": float(bwt_acc_full["final_kl_forget"]),
        "final_forget_kl_t0": float(kl_matrix[6][0]),
        "final_forget_kl_t1_t5": forget_kl_t1_t5,
        "t6_wiki_kl": float(step_logs[6]["wiki_kl"]),
        "max_wiki_kl": max_wiki_kl,
        "t6_wiki_ppl_ratio": float(step_logs[6]["wiki_ppl_ratio"]),
        "max_wiki_ppl_ratio": max_wiki_ppl_ratio,
        "t6_wiki_exact_zero_frac": float(step_logs[6]["wiki_exact_zero_frac"]),
        "t6_integrity_acc": float(step_logs[6]["integrity_overall_acc"]),
        "t6_integrity_delta_vs_base": float(step_logs[6]["integrity_delta_vs_base"]),
        "wall_time_s": arm_wall,
    }

    # Stage-2 control (5): validation-split metrics at the final step, used only for arm / hyperparameter
    # selection (never for scoring). Computed only when the caller cached ``t{i}_val`` splits.
    if all(f"t{i}_val" in splits for i in range(1, 7)):
        single_mod, layer_grafts, _ = get_eval_handles_fn()
        val_top1, val_lift = [], []
        for i_task in range(1, 7):
            m_v, _ = eval_continuation_split(
                safe_eval,
                splits[f"t{i_task}_val"],
                single_mod=single_mod,
                layer_grafts=layer_grafts,
                strict_kl_guard=strict_kl_guard,
                tag=f"{arm_name}_t6_val{i_task}",
            )
            val_top1.append(float(m_v["top1_acc"]))
            val_lift.append(float(m_v["mean_logprob_lift"]))
        summary["val_final_avg_top1_t1_t6"] = float(sum(val_top1) / 6.0)
        summary["val_final_avg_lift_t1_t6"] = float(sum(val_lift) / 6.0)

    extras = compute_step6_extras_fn(summary) if compute_step6_extras_fn is not None else {}
    if "dark_matter" in extras:
        summary["dark_matter"] = extras["dark_matter"]

    print(
        f"    {arm_name:<28s} ({arm_wall:5.1f}s) | CurT1={diag_t1_t6_top1:.3f} FinT1={final_t1_t6_top1:.3f} "
        f"Lift={diag_t1_t6_lift:+.3f} | BWT={bwt_acc_full['final_bwt']:+.4f} FgtKL={bwt_acc_full['final_kl_forget']:.5f} | "
        f"WikiKL={step_logs[6]['wiki_kl']:.5f} maxPPL={max_wiki_ppl_ratio:.4f}x | Int32={step_logs[6]['integrity_overall_acc']:.3f}",
        flush=True,
    )
    return {
        "summary": summary,
        "steps": step_logs,
        "acc_matrix": acc_matrix,
        "lift_matrix": lift_matrix,
        "kl_matrix": kl_matrix,
        "extras": extras,
    }


# ---------------------------------------------------------------------------
# Suite C1 Runner (Config-Driven: Multi-Layer & Same-Layer Cross-SAE Support)
# ---------------------------------------------------------------------------


def _p3_graft_start(
    seed: int, c1_cfg: dict[str, Any], w_hook: FrozenWhiteningProjection, atom_bank: CuratedAtomBank, p3_a_ckpt_dir: Path | None
) -> dict[str, Any]:
    """Genome, trained weights and calibrated gain, cap and gate of the Paper 3 graft of this seed from Suite A.

    Without a checkpoint an initial genome and the fallback values of the config are used, and ``state_dict`` is ``None``.
    """
    if p3_a_ckpt_dir is not None and (p3_a_ckpt_dir / f"seed_{int(seed)}.pt").exists():
        ck = torch.load(p3_a_ckpt_dir / f"seed_{int(seed)}.pt", map_location="cpu", weights_only=False)
        rho_cal = float(ck["rho_cal"])
        return {
            "genome": _deserialize_genome(ck["ufr_efe_graft"].get("genome_dict") or ck["ufr_efe_graft"]["genome"]),
            "state_dict": ck["ufr_efe_graft"]["diff_dag_state_dict"],
            "rho_cal": rho_cal,
            "rho_cap": float(ck.get("rho_cap", 1.5 * rho_cal)),
            "tau_gate": float(ck.get("tau_gate", 0.15)),
            "delta_dz": float(ck.get("delta_dz", 0.05)),
        }
    rho_cal = float(c1_cfg.get("p3_rho_cal_fallback", 0.05))
    return {
        "genome": create_initial_graft_genome(
            num_inputs=int(w_hook.d_out), num_outputs=int(atom_bank.num_atoms), rng=random.Random(int(seed))
        ),
        "state_dict": None,
        "rho_cal": rho_cal,
        "rho_cap": float(c1_cfg.get("p3_rho_cap_fallback", 1.5 * rho_cal)),
        "tau_gate": 0.15,
        "delta_dz": 0.05,
    }


def _run_radius_only_arm(
    seed: int,
    c1_cfg: dict[str, Any],
    runner: CachedTailRunner,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    router: HybridSAEKeyGate,
    bg: LayerBackgroundStats,
    splits: dict[str, Any],
    p3: dict[str, Any],
    run_arm: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    """The eight fixed atoms of Paper 3 with the cap ``suite_c1.rho_cap``, trained on T1 to T6 behind ``router``.

    ``p3`` is the result of ``_p3_graft_start``; ``run_arm`` is ``run_six_task_continual_arm`` with the arguments that
    all arms of the seed share.
    """
    hook_layer = int(runner.hook_layer)
    rho_cap = float(c1_cfg["rho_cap"])
    dag = DifferentiableDAG(p3["genome"], output_mode="identity")
    if p3["state_dict"] is not None:
        dag.load_state_dict(p3["state_dict"])
    base_graft = SAESpanResidualGraft(
        dag,
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=p3["rho_cal"],
        tau_gate=p3["tau_gate"],
        delta_dz=p3["delta_dz"],
        rho=rho_cap,
        cap_mode="smooth",
    )
    follows = bool(c1_cfg.get("l1_gain_follows_radius", False))
    factor = float(c1_cfg.get("l1_gain_factor", 1.0))
    mod = TriggerGatedRadiusOnlyK8(base_graft, router, rho_cap=rho_cap, scale_gain=follows, gain_factor=factor)

    def _train(step_t: int) -> dict[str, float]:
        key = _register_task_key(router, splits[f"t{step_t}_train"], hook_layer, bg)
        log = train_radius_only_k8_task(
            runner,
            mod,
            splits[f"t{step_t}_train"],
            splits["off_dorm"],
            steps=int(c1_cfg["steps_per_task"]),
            batch_size=int(c1_cfg["batch_size"]),
            lr=0.015,
            seed=seed * 100 + step_t * 17,
        )
        return {**log, **key}

    result = run_arm(
        RADIUS_ONLY_ARM,
        step_train_fn=_train,
        get_eval_handles_fn=lambda: (mod, None, mod.num_active_parameters()),
        compute_step6_extras_fn=lambda _summary: {"relative_edit_norm": _routed_edit_norm(mod, router, [splits[f"t{i}_test"] for i in range(1, 7)])},
    )
    result["summary"].update(
        gamma_tilde=float(base_graft.gamma_tilde.max().item()),
        rho_cap=float(base_graft.cap.rho),
        gain_follows_radius=follows,
        calibrated_gain=float(p3["rho_cal"]),
        calibrated_cap=float(p3["rho_cap"]),
        **({} if factor == 1.0 else {"gain_factor": factor}),
    )
    return result


@torch.no_grad()
def _routed_edit_norm(mod: TriggerGatedRadiusOnlyK8, router: BaseTriggerGate, packs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    r"""Mean of $\lVert \Delta h \rVert / \lVert h \rVert$ over the scored test tokens that the router opens.

    Says whether the larger radius was used at all. ``mean`` is ``None`` if the router opens on none of these tokens.
    """
    ratios: list[torch.Tensor] = []
    n_tokens = 0
    for pack in packs:
        c: CachedPrefixBatch = pack["cache"]
        h = c.hidden_at_hook.detach().float()  # (B, S, d)
        dh = mod.forward_delta(c.hidden_at_hook, c.content_mask, u_coords=pack["u"], h_norm=c.h_norm).float()
        at = pack["pp"].unsqueeze(-1).expand(-1, -1, int(h.shape[-1]))
        h_pp, dh_pp = (torch.gather(x, 1, at)[pack["pv"]] for x in (h, dh))  # (n, d)
        opened = router.route(h_pp, top1_only=True).active_mask
        n_tokens += int(opened.numel())
        ratios.append((dh_pp.norm(dim=-1) / h_pp.norm(dim=-1).clamp_min(1e-12))[opened])
    values = torch.cat(ratios)
    return {
        "mean": float(values.mean()) if values.numel() else None,
        "max": float(values.max()) if values.numel() else None,
        "routed_tokens": int(values.numel()),
        "scored_tokens": n_tokens,
    }


def run_suite_c1_seed(
    seed: int,
    cfg: dict[str, Any],
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    sae_by_layer: dict[int, PureTorchSAE],
    control_saes: dict[str, PureTorchSAE],
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    c1: SuiteC1Stream,
    splits: dict[str, Any],
    bg_by_layer: dict[int, LayerBackgroundStats],
    bg_controls: dict[str, LayerBackgroundStats],
    recruited_atoms: dict[int, list[dict[int, torch.Tensor]]],
    recruited_atoms_controls: dict[str, list[dict[int, torch.Tensor]]],
    base_integrity: dict[str, float],
    base_step0_cache: dict[str, Any],
    *,
    p3_a_ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    t_seed = time.perf_counter()
    _reset_safe_eval(safe_eval)
    hook_layer = int(cfg["model"]["hook_layer"])
    ml_sites = [int(x) for x in cfg["model"].get("multilayer_sites", [hook_layer])]
    kv_r4_name = f"kv_free_r4_l{hook_layer}"
    ctl = p4_controls(cfg)

    def _dm_audit(
        sae_dm: PureTorchSAE,
        atoms_dm: Sequence[dict[int, torch.Tensor]],
        h_bt: Sequence[torch.Tensor],
        dh_bt: Sequence[torch.Tensor],
        lift: float,
    ) -> dict[str, Any]:
        """Dark-matter audit, with the same-norm random-direction empirical null when control (8) is on."""
        if bool(ctl["dark_matter_empirical_null"]):
            return compute_dark_matter_audit_with_empirical_null(
                sae_dm,
                atoms_dm,
                h_bt,
                dh_bt,
                m_values=(8, 16, 64, 256),
                mean_logprob_lift=lift,
                null_seed=int(ctl["dark_matter_null_seed"]) * 100003 + int(seed),
            )
        return compute_dark_matter_audit(sae_dm, atoms_dm, h_bt, dh_bt, m_values=(8, 16, 64, 256), mean_logprob_lift=lift)

    c1_cfg = cfg["suite_c1"]
    c2_cfg = cfg.get("suite_c2", {})
    rcfg = cfg["routing"]
    td_cfg = cfg["token_decay"]
    train_gate = p4_train_gate(cfg)
    steps = int(c1_cfg["steps_per_task"])
    bs = int(c1_cfg["batch_size"])
    rho_cap = float(c1_cfg["rho_cap"])
    ml_rho = float(c1_cfg.get("multilayer_rho_cap", rho_cap))
    read_rank = int(c1_cfg["read_rank"])
    max_new = int(c1_cfg["gen_max_new_tokens"])
    gen_bs = max(1, int(c1_cfg.get("gen_batch_size", 8)))
    task_ids = [t.task_id for t in c1.tasks]
    t1_t6_test_packs = [splits[f"t{i}_test"] for i in range(1, 7)]

    # Matched Suite C1 hyperparameters for fresh post-audit Paper 3 comparison baselines
    lr_p3_ufr = float(c1_cfg.get("lr_p3_ufr", 0.005))
    lambda_dorm_ufr = float(c1_cfg.get("lambda_dorm", 1.0))
    tau_margin_ufr = float(c1_cfg.get("tau_margin", 0.10))
    leaky_ste_ufr = float(c1_cfg.get("leaky_ste_eps", 0.05))
    lora_rank = int(c1_cfg.get("lora_rank", c2_cfg.get("lora_rank", 4)))
    lora_alpha = float(c1_cfg.get("lora_alpha", c2_cfg.get("lora_alpha", 8.0)))
    lr_loreft = float(c1_cfg.get("lr_loreft", c2_cfg.get("lr_loreft", 0.002)))
    lr_lora = float(c1_cfg.get("lr_lora", c2_cfg.get("lr_lora", 0.001)))
    lambda_off_kl = float(c1_cfg.get("lambda_off_kl", c2_cfg.get("lambda_off_kl", 1.0)))
    lambda_olora_orth = float(c1_cfg.get("lambda_olora_orth", c2_cfg.get("lambda_olora_orth", 0.5)))

    # Select Step-T6 48-token generation prompts deterministically from CLEAN LG-04 Suite C1 splits
    # (NEVER loads stale pre-fix Paper 3 JSONs or generation samples!)
    slot = _seed_slot(seed)
    gen_on_prompts: list[str] = []
    gen_on_skills: list[str] = []
    gen_on_task_ids: list[str] = []
    for t_i, task in enumerate(c1.tasks):
        it = task.test[(slot * 3 + t_i) % len(task.test)]
        gen_on_prompts.append(it.prompt)
        gen_on_skills.append(SKILL_NAMES[int(task.primary_skills[0])])
        gen_on_task_ids.append(task.task_id)
    t0_items_all = splits["t0_test"]["items"]
    for extra_k in (0, 3):  # S1_astrophysics and S4_systems_algorithms from T_0
        sname = SKILL_NAMES[extra_k]
        pool = [it for it in t0_items_all if it.skill_name == sname]
        if pool:
            it = pool[(slot * 2 + extra_k) % len(pool)]
            gen_on_prompts.append(it.prompt)
            gen_on_skills.append(sname)
            gen_on_task_ids.append(f"T0_{sname}")
    off_pool = list(c1.off_test_texts)
    gen_off_prompts = [off_pool[(slot * 8 + j) % len(off_pool)] for j in range(min(8, len(off_pool)))]

    gen_samples: dict[str, dict[str, list[str]]] = {}
    t_gen_tot = 0.0
    unchanged = _load_unchanged_arms(cfg, "C1", seed)
    base_row = _base_ungrafted_row(t1_t6_test_packs)
    _check_same_base(unchanged, base_row)

    def _run_or_take(name: str, **kw: Any) -> dict[str, Any]:
        return unchanged[name]["result"] if name in unchanged else run_six_task_continual_arm(name, **kw)

    def _make_primary_router() -> HybridSAEKeyGate:
        rtr = _build_hybrid_router(bg_by_layer[hook_layer], sae_by_layer[hook_layer], rcfg)
        _register_t0_anchors(rtr, splits["t0_evo"], bg_by_layer[hook_layer], hook_layer)
        return rtr

    # Suite A evolved UFR topology (T_0 warm-start only; trained fresh on the clean LG-04 T_1..T_6)
    p3 = _p3_graft_start(seed, c1_cfg, w_hook, atom_bank, p3_a_ckpt_dir)

    def _run_radius_only() -> dict[str, Any]:
        def _run_arm(name: str, **kw: Any) -> dict[str, Any]:
            return run_six_task_continual_arm(
                name, safe_eval=safe_eval, task_ids=task_ids, splits=splits, base_integrity=base_integrity, base_step0_cache=base_step0_cache, **kw
            )

        return _run_radius_only_arm(
            seed, c1_cfg, runner, atom_bank, w_hook, _make_primary_router(), bg_by_layer[hook_layer], splits, p3, _run_arm
        )

    if _only_arms(cfg):
        _check_same_inputs(unchanged, cfg, seed)
        print(
            f"  seed {seed}: the unedited model scores as in the stored run on every task, and the Paper 3 inputs are the same files",
            flush=True,
        )
        return {
            "suite": "C1",
            "seed": int(seed),
            "hook_layer": hook_layer,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "base_integrity": base_integrity,
            "arms": {RADIUS_ONLY_ARM: _run_radius_only()},
            "base_ungrafted": {**base_row, "t0_top1": float(base_step0_cache["t0_metrics"]["top1_acc"])},
            "bf16_sanity_guard": safe_eval.snapshot_stats(),
            "wall_time_s": float(time.perf_counter() - t_seed),
        }

    gen_queue: list[tuple[str, nn.Module, TokenDecayGate | None]] = []

    def _gen_arm(
        name: str,
        g_mod: nn.Module | None = None,
        g_ml: dict[int, nn.Module] | None = None,
        g_dec: TokenDecayGate | None = None,
    ) -> None:
        nonlocal t_gen_tot
        if name in unchanged:
            gen_samples[name] = unchanged[name]["samples"]
            return
        if c1_cfg.get("gen_batch_arms", False) and g_ml is None and g_mod is not None and not isinstance(g_mod, RoutedPerTaskTailLoRA):
            gen_samples[name] = {}  # keeps the order of the arms; filled after the last one
            gen_queue.append((name, g_mod, g_dec))
            return
        tg = time.perf_counter()
        on_c: list[str] = []
        for st in range(0, len(gen_on_prompts), gen_bs):
            on_c.extend(
                generate_grafted_with_decay(
                    runner,
                    gen_on_prompts[st : st + gen_bs],
                    graft_mod=g_mod,
                    layer_grafts=g_ml,
                    decay_gate=g_dec,
                    max_new_tokens=max_new,
                )
            )
        off_c: list[str] = []
        for st in range(0, len(gen_off_prompts), gen_bs):
            off_c.extend(
                generate_grafted_with_decay(
                    runner,
                    gen_off_prompts[st : st + gen_bs],
                    graft_mod=g_mod,
                    layer_grafts=g_ml,
                    decay_gate=g_dec,
                    max_new_tokens=max_new,
                )
            )
        gen_samples[name] = {"on_completions": on_c, "off_completions": off_c}
        t_gen_tot += float(time.perf_counter() - tg)

    # Generate fresh ungrafted base completions BEFORE attaching any PEFT adapter
    _gen_arm("base", None, None, None)
    base_texts = _same_base_texts(unchanged, gen_samples["base"], tag=f"C1 seed {seed}")

    # Prepare padded splits for fused on+off PEFT training (reuse pre-padded splits when available)
    if "off_dorm_pad" in splits and all(f"t{i}_train_pad" in splits for i in range(1, 7)):
        c1_off_pad = splits["off_dorm_pad"]
        c1_tr_pad = [splits[f"t{i}_train_pad"] for i in range(1, 7)]
    else:
        c1_pad_len = max(
            [splits["off_dorm"]["cache"].seq_len] + [splits[f"t{i}_train"]["cache"].seq_len for i in range(1, 7)]
        )
        c1_off_pad = _pad_split_to_seq_len(runner, splits["off_dorm"], c1_pad_len)
        c1_tr_pad = [_pad_split_to_seq_len(runner, splits[f"t{i}_train"], c1_pad_len) for i in range(1, 7)]

    arms: dict[str, Any] = {}

    # 0a. Fresh Post-Audit p3_ufr_adam (bounded K=8 Sparse-DAG UFR trained FRESH across clean LG-04 T_1..T_6)
    p3_ufr_dag = DifferentiableDAG(p3["genome"], output_mode="identity")
    if p3["state_dict"] is not None:
        p3_ufr_dag.load_state_dict(p3["state_dict"])
    p3_ufr_mod = SAESpanResidualGraft(
        p3_ufr_dag,
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=p3["rho_cal"],
        tau_gate=p3["tau_gate"],
        delta_dz=p3["delta_dz"],
        rho=p3["rho_cap"],
        cap_mode="smooth",
    )

    def _train_c1_p3_ufr(step_t: int) -> dict[str, float]:
        return train_sae_span_k8_task(
            runner,
            p3_ufr_mod,
            splits[f"t{step_t}_train"],
            splits["off_dorm"],
            steps=steps,
            batch_size=bs,
            lr=lr_p3_ufr,
            lambda_dorm=lambda_dorm_ufr,
            tau_margin=tau_margin_ufr,
            leaky_ste_eps=leaky_ste_ufr,
            seed=seed * 100 + step_t * 17,
        )

    arms["p3_ufr_adam"] = _run_or_take(
        "p3_ufr_adam",
        safe_eval=safe_eval,
        task_ids=task_ids,
        splits=splits,
        base_integrity=base_integrity,
        base_step0_cache=base_step0_cache,
        step_train_fn=_train_c1_p3_ufr,
        get_eval_handles_fn=lambda: (p3_ufr_mod, None, p3_ufr_mod.num_trainable_parameters()),
        strict_kl_guard=True,
        eval_step0_live=(p3["state_dict"] is not None),
    )
    arms["p3_ufr_adam"]["source"] = "fresh_clean_c1_post_audit"
    _gen_arm("p3_ufr_adam", p3_ufr_mod, None, None)

    # 0b. Fresh Post-Audit p3_loreft_r4 (trained FRESH on clean LG-04 T_1..T_6)
    c1_loreft_ctl = build_p4_loreft(runner, rank=lora_rank, seed=seed)

    def _train_c1_loreft(step_t: int) -> dict[str, float]:
        return train_peft_task(
            runner,
            c1_loreft_ctl,
            c1_tr_pad[step_t - 1],
            c1_off_pad,
            steps=steps,
            batch_size=bs,
            off_batch_size=4,
            lr=lr_loreft,
            lambda_off_kl=lambda_off_kl,
            seed=seed * 100 + step_t * 17,
        )

    arms["p3_loreft_r4"] = _run_or_take(
        "p3_loreft_r4",
        safe_eval=safe_eval,
        task_ids=task_ids,
        splits=splits,
        base_integrity=base_integrity,
        base_step0_cache=base_step0_cache,
        step_train_fn=_train_c1_loreft,
        get_eval_handles_fn=lambda: (c1_loreft_ctl.loreft, None, c1_loreft_ctl.num_active_parameters()),
        strict_kl_guard=False,
    )
    arms["p3_loreft_r4"]["source"] = "fresh_clean_c1_post_audit"
    _gen_arm("p3_loreft_r4", c1_loreft_ctl.loreft, None, None)

    # 0c. Fresh Post-Audit p3_continual_olora_qv (LG-01 true cumulative frozen_delta O-LoRA!)
    with build_p4_olora(
        runner,
        rank=lora_rank,
        alpha=lora_alpha,
        lambda_orth=lambda_olora_orth,
        seed=seed,
    ) as c1_olora_ctl:

        def _train_c1_olora(step_t: int) -> dict[str, float]:
            tr_i = train_peft_task(
                runner,
                c1_olora_ctl,
                c1_tr_pad[step_t - 1],
                c1_off_pad,
                steps=steps,
                batch_size=bs,
                off_batch_size=4,
                lr=lr_lora,
                lambda_off_kl=lambda_off_kl,
                seed=seed * 100 + step_t * 17,
            )
            n_rec = c1_olora_ctl.on_task_complete()
            tr_i["olora_recorded_tasks"] = float(n_rec)
            return tr_i

        def _extras_c1_olora(_summ: dict[str, Any]) -> dict[str, Any]:
            assert c1_olora_ctl.olora is not None
            olora_layers = [ad for _, ad in c1_olora_ctl.olora.adapters if isinstance(ad, OLoRAAdapterLayer)]
            frozen_max = max((float(ad.frozen_delta.abs().max().item()) for ad in olora_layers), default=0.0)
            all_frozen = bool(olora_layers) and all(bool(ad._has_frozen_delta) for ad in olora_layers)
            return {
                "olora_recorded_tasks": int(c1_olora_ctl.olora.num_recorded_tasks),
                "olora_all_adapters_frozen_delta": bool(all_frozen),
                "olora_frozen_delta_abs_max": float(frozen_max),
            }

        arms["p3_continual_olora_qv"] = _run_or_take(
            "p3_continual_olora_qv",
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_c1_olora,
            get_eval_handles_fn=lambda: (None, None, c1_olora_ctl.num_active_parameters()),
            compute_step6_extras_fn=_extras_c1_olora,
            strict_kl_guard=False,
        )
        arms["p3_continual_olora_qv"]["source"] = "fresh_clean_c1_post_audit"
        _gen_arm("p3_continual_olora_qv", None, None, None)

    # 0d. Fresh Post-Audit p3_continual_lora_qv (trained FRESH on clean LG-04 T_1..T_6)
    with build_p4_lora(
        runner,
        rank=lora_rank,
        alpha=lora_alpha,
        seed=seed,
    ) as c1_lora_ctl:

        def _train_c1_lora(step_t: int) -> dict[str, float]:
            return train_peft_task(
                runner,
                c1_lora_ctl,
                c1_tr_pad[step_t - 1],
                c1_off_pad,
                steps=steps,
                batch_size=bs,
                off_batch_size=4,
                lr=lr_lora,
                lambda_off_kl=lambda_off_kl,
                seed=seed * 100 + step_t * 17,
            )

        arms["p3_continual_lora_qv"] = _run_or_take(
            "p3_continual_lora_qv",
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_c1_lora,
            get_eval_handles_fn=lambda: (None, None, c1_lora_ctl.num_active_parameters()),
            strict_kl_guard=False,
        )
        arms["p3_continual_lora_qv"]["source"] = "fresh_clean_c1_post_audit"
        _gen_arm("p3_continual_lora_qv", None, None, None)

    # 1. Fixed K=8 Radius-Only Control
    arms[RADIUS_ONLY_ARM] = unchanged[RADIUS_ONLY_ARM]["result"] if RADIUS_ONLY_ARM in unchanged else _run_radius_only()

    # 2. Dynamic Modular SAE Grafts (m in m_grid)
    dark_matter_audits: dict[str, Any] = {}
    dyn_sae_m256_mod: DynamicModularSAEGraft | None = None
    dyn_sae_mods: dict[int, DynamicModularSAEGraft] = {}
    ctrl_sae_mods: dict[str, DynamicModularSAEGraft] = {}

    for m_val in [int(x) for x in c1_cfg["m_grid"]]:
        arm_name = f"dyn_sae_m{m_val}"
        rtr_m = _make_primary_router()
        graft_m = DynamicModularSAEGraft(
            rtr_m, bg_by_layer[hook_layer].mu_off, layer_idx=hook_layer, read_rank=read_rank, rho_cap=rho_cap
        )

        def _train_m(step_t: int, _g=graft_m, _r=rtr_m, _m=m_val) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(_r, splits[f"t{step_t}_train"], hook_layer, bg_by_layer[hook_layer])
            _g.add_task_module(recruited_atoms[hook_layer][t_idx][_m], seed=seed * 100 + step_t * 31 + _m)
            log = train_modular_single_task(
                runner, _g, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c1_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        def _extras_m(summ: dict[str, Any], _g=graft_m, _m=m_val) -> dict[str, Any]:
            if _m != 256:
                return {}
            h_bt, dh_bt = _collect_task_deltas(_g, t1_t6_test_packs)
            dm = _dm_audit(
                sae_by_layer[hook_layer], recruited_atoms[hook_layer], h_bt, dh_bt, float(summ["final_avg_lift_t1_t6"])
            )
            return {"dark_matter": dm}

        arms[arm_name] = run_six_task_continual_arm(
            arm_name,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_m,
            get_eval_handles_fn=lambda _g=graft_m: (_g, None, _g.num_active_parameters()),
            compute_step6_extras_fn=_extras_m,
        )
        dyn_sae_mods[m_val] = graft_m
        if m_val == 256:
            dyn_sae_m256_mod = graft_m
            dark_matter_audits["dyn_sae_m256"] = arms[arm_name]["extras"]["dark_matter"]

    # 3. Same-Layer Cross-SAE Control Arm (if configured, e.g., Gemma-2 GS1-16k L0=38!)
    if control_saes:
        first_ctrl_name = next(iter(control_saes.keys()))
        ctrl_arm_name = f"dyn_sae_m256_{first_ctrl_name}"
        rtr_c = _build_hybrid_router(bg_controls[first_ctrl_name], control_saes[first_ctrl_name], rcfg)
        _register_t0_anchors(rtr_c, splits["t0_evo"], bg_controls[first_ctrl_name], hook_layer)
        graft_c = DynamicModularSAEGraft(
            rtr_c, bg_controls[first_ctrl_name].mu_off, layer_idx=hook_layer, read_rank=read_rank, rho_cap=rho_cap
        )

        def _train_ctrl(step_t: int) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(rtr_c, splits[f"t{step_t}_train"], hook_layer, bg_controls[first_ctrl_name])
            graft_c.add_task_module(recruited_atoms_controls[first_ctrl_name][t_idx][256], seed=seed * 100 + step_t * 37 + 256)
            log = train_modular_single_task(
                runner, graft_c, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c1_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        arms[ctrl_arm_name] = run_six_task_continual_arm(
            ctrl_arm_name,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_ctrl,
            get_eval_handles_fn=lambda: (graft_c, None, graft_c.num_active_parameters()),
        )
        ctrl_sae_mods[ctrl_arm_name] = graft_c

    # 4. Multi-Layer Dynamic SAE Graft (when len(multilayer_sites) > 1, e.g., Gemma-3 L13/L17/L22)
    ml_ens: MultiLayerGraftEnsemble | None = None
    if len(ml_sites) > 1:
        ml_m = int(c1_cfg["multilayer_m"])
        ml_routers = {l_idx: _build_hybrid_router(bg_by_layer[l_idx], sae_by_layer[l_idx], rcfg) for l_idx in ml_sites}
        for l_idx in ml_sites:
            _register_t0_anchors(ml_routers[l_idx], splits["t0_evo"], bg_by_layer[l_idx], l_idx)
        ml_grafts_dict: dict[int, nn.Module] = {
            l_idx: DynamicModularSAEGraft(
                ml_routers[l_idx], bg_by_layer[l_idx].mu_off, layer_idx=l_idx, read_rank=read_rank, rho_cap=ml_rho
            )
            for l_idx in ml_sites
        }
        ml_ens = MultiLayerGraftEnsemble(ml_grafts_dict)

        def _train_ml(step_t: int) -> dict[str, float]:
            t_idx = step_t - 1
            key: dict[str, float] = {}
            for l_idx in ml_sites:
                key_l = _register_task_key(ml_routers[l_idx], splits[f"t{step_t}_train"], l_idx, bg_by_layer[l_idx])
                key.update({f"{k}_l{l_idx}": v for k, v in key_l.items()})
                g_l = ml_ens.get_layer(l_idx)
                assert isinstance(g_l, DynamicModularSAEGraft)
                g_l.add_task_module(recruited_atoms[l_idx][t_idx][ml_m], seed=seed * 100 + step_t * 37 + l_idx)
            key["pos_route_recall"] = sum(key[f"pos_route_recall_l{l_idx}"] for l_idx in ml_sites) / len(ml_sites)
            log = train_multilayer_ensemble_task(
                runner,
                ml_ens,
                t_idx,
                splits[f"t{step_t}_train"],
                steps=steps,
                batch_size=bs,
                lr=float(c1_cfg.get("lr_multilayer", c1_cfg["lr_modular"])),
                seed=seed * 100 + step_t * 17,
                train_gate=train_gate,
            )
            return {**log, **key, **_ensemble_route_recall(runner, ml_ens, splits[f"t{step_t}_train"], bs)}

        arms["multilayer_sae_m64"] = run_six_task_continual_arm(
            "multilayer_sae_m64",
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_ml,
            get_eval_handles_fn=lambda: (None, ml_ens.as_layer_dict(), ml_ens.num_active_parameters()),
        )

    # 5. Matched-Trigger KV-Free Residual Controls (r in kv_ranks)
    kv_free_r4_mod: KVFreeResidualGraft | None = None
    kv_r4_h_dh: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
    for rank_v in [int(x) for x in c1_cfg["kv_ranks"]]:
        arm_name = f"kv_free_r{rank_v}_l{hook_layer}"
        rtr_kv = _make_primary_router()
        kv_mod = KVFreeResidualGraft(
            rtr_kv, bg_by_layer[hook_layer].mu_off, layer_idx=hook_layer, rank=rank_v, rho_cap=rho_cap
        )

        def _train_kv(step_t: int, _g=kv_mod, _r=rtr_kv, _rv=rank_v) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(_r, splits[f"t{step_t}_train"], hook_layer, bg_by_layer[hook_layer])
            _g.add_task_module(seed=seed * 100 + step_t * 43 + _rv)
            log = train_modular_single_task(
                runner, _g, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c1_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        def _extras_kv(summ: dict[str, Any], _g=kv_mod, _rv=rank_v) -> dict[str, Any]:
            nonlocal kv_r4_h_dh
            h_bt, dh_bt = _collect_task_deltas(_g, t1_t6_test_packs)
            if _rv == 4:
                kv_r4_h_dh = (h_bt, dh_bt)
            dm = _dm_audit(
                sae_by_layer[hook_layer], recruited_atoms[hook_layer], h_bt, dh_bt, float(summ["final_avg_lift_t1_t6"])
            )
            return {"dark_matter": dm}

        arms[arm_name] = run_six_task_continual_arm(
            arm_name,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_kv,
            get_eval_handles_fn=lambda _g=kv_mod: (_g, None, _g.num_active_parameters()),
            compute_step6_extras_fn=_extras_kv,
        )
        dark_matter_audits[arm_name] = arms[arm_name]["extras"]["dark_matter"]
        if rank_v == 4:
            kv_free_r4_mod = kv_mod

    # Cross-SAE dark-matter audits for KV-r4 on any configured control SAEs (for P4-H5!)
    if control_saes and kv_r4_h_dh is not None:
        h_kv4, dh_kv4 = kv_r4_h_dh
        lift_kv4 = float(arms[kv_r4_name]["summary"]["final_avg_lift_t1_t6"])
        for cname, csae in control_saes.items():
            dark_matter_audits[f"kv_free_r4_vs_{cname}"] = _dm_audit(
                csae, recruited_atoms_controls[cname], h_kv4, dh_kv4, lift_kv4
            )

    # 5b. Stage-2 control (1): random-subspace graft and norm-matched free-residual arm. Same router
    # construction, parameterization, read rank, cap, lr, steps and seeds as the dynamic SAE graft; only
    # the write basis (random orthonormal instead of SAE decoder atoms) or the write direction/norm differs.
    control_gen_specs: list[tuple[str, nn.Module]] = []
    d_model_c1 = int(sae_by_layer[hook_layer].d_model)
    for m_rand in [int(x) for x in (ctl["random_subspace_m"] or [])]:
        arm_rs = f"dyn_randsub_m{m_rand}"
        rtr_rs = _make_primary_router()
        graft_rs = DynamicModularSAEGraft(
            rtr_rs, bg_by_layer[hook_layer].mu_off, layer_idx=hook_layer, read_rank=read_rank, rho_cap=rho_cap
        )
        rs_bases = [
            random_orthonormal_atom_basis(m_rand, d_model_c1, seed=random_subspace_draw_seed(ctl, training_seed=seed, task_index=t_i))
            for t_i in range(6)
        ]

        def _train_rs(step_t: int, _g=graft_rs, _r=rtr_rs, _b=rs_bases, _m=m_rand) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(_r, splits[f"t{step_t}_train"], hook_layer, bg_by_layer[hook_layer])
            _g.add_task_module(_b[t_idx], seed=seed * 100 + step_t * 31 + _m)
            log = train_modular_single_task(
                runner, _g, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c1_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        def _extras_rs(summ: dict[str, Any], _g=graft_rs) -> dict[str, Any]:
            h_bt, dh_bt = _collect_task_deltas(_g, t1_t6_test_packs)
            return {
                "dark_matter": _dm_audit(
                    sae_by_layer[hook_layer], recruited_atoms[hook_layer], h_bt, dh_bt, float(summ["final_avg_lift_t1_t6"])
                )
            }

        arms[arm_rs] = run_six_task_continual_arm(
            arm_rs,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_rs,
            get_eval_handles_fn=lambda _g=graft_rs: (_g, None, _g.num_active_parameters()),
            compute_step6_extras_fn=_extras_rs,
        )
        arms[arm_rs]["source"] = "stage2_control_random_subspace"
        arms[arm_rs]["summary"]["random_subspace_seed"] = int(ctl["random_subspace_seed"])
        arms[arm_rs]["summary"]["random_subspace_redraw_per_seed"] = bool(ctl["random_subspace_redraw_per_seed"])
        dark_matter_audits[arm_rs] = arms[arm_rs]["extras"]["dark_matter"]
        control_gen_specs.append((arm_rs, graft_rs))

    if bool(ctl["norm_matched_free_residual"]):
        ref_m = int(ctl["norm_matched_reference_m"])
        if ref_m not in dyn_sae_mods:
            raise ValueError(f"controls.norm_matched_reference_m={ref_m} is not in suite_c1.m_grid {sorted(dyn_sae_mods)}.")
        nm_rank = int(ctl["norm_matched_rank"])
        arm_nm = f"kv_free_r{nm_rank}_normmatched_m{ref_m}"
        rtr_nm = _make_primary_router()
        nm_mod = NormMatchedFreeResidualGraft(
            rtr_nm,
            bg_by_layer[hook_layer].mu_off,
            dyn_sae_mods[ref_m],
            layer_idx=hook_layer,
            rank=nm_rank,
            rho_cap=rho_cap,
        )

        def _train_nm(step_t: int) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(rtr_nm, splits[f"t{step_t}_train"], hook_layer, bg_by_layer[hook_layer])
            nm_mod.add_task_module(seed=seed * 100 + step_t * 43 + nm_rank)
            log = train_modular_single_task(
                runner, nm_mod, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c1_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        def _extras_nm(summ: dict[str, Any]) -> dict[str, Any]:
            h_bt, dh_bt = _collect_task_deltas(nm_mod, t1_t6_test_packs)
            return {
                "dark_matter": _dm_audit(
                    sae_by_layer[hook_layer], recruited_atoms[hook_layer], h_bt, dh_bt, float(summ["final_avg_lift_t1_t6"])
                )
            }

        arms[arm_nm] = run_six_task_continual_arm(
            arm_nm,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_nm,
            get_eval_handles_fn=lambda: (nm_mod, None, nm_mod.num_active_parameters()),
            compute_step6_extras_fn=_extras_nm,
        )
        arms[arm_nm]["source"] = "stage2_control_norm_matched_free_residual"
        arms[arm_nm]["summary"]["norm_reference_arm"] = f"dyn_sae_m{ref_m}"
        dark_matter_audits[arm_nm] = arms[arm_nm]["extras"]["dark_matter"]
        control_gen_specs.append((arm_nm, nm_mod))

    # 6. Zero-Retrain 2 x 2 Temporal Gating (s0=3, lam=0.5)
    assert dyn_sae_m256_mod is not None and kv_free_r4_mod is not None
    decay_gate = TokenDecayGate(
        mode=str(td_cfg["mode"]),  # type: ignore[arg-type]
        s0=int(td_cfg["s0"]),
        decay_lambda=float(td_cfg["decay_lambda"]),
        min_alpha_cutoff=float(td_cfg["min_alpha_cutoff"]),
    )
    decay_gate_s0 = TokenDecayGate(mode="exponential", s0=0, decay_lambda=float(td_cfg["decay_lambda"]))

    dyn_sae_m256_decay = dyn_sae_m256_mod.with_token_decay(decay_gate)
    kv_free_r4_decay = kv_free_r4_mod.with_token_decay(decay_gate)

    sae_parity = verify_decay_4tok_parity(
        safe_eval, dyn_sae_m256_mod, dyn_sae_m256_decay, t1_t6_test_packs, tag_prefix=f"c1_s{seed}_sae_dec"
    )
    kv_parity = verify_decay_4tok_parity(
        safe_eval, kv_free_r4_mod, kv_free_r4_decay, t1_t6_test_packs, tag_prefix=f"c1_s{seed}_kv_dec"
    )
    assert sae_parity["max_4tok_hidden_diff"] == 0.0 and abs(sae_parity["final_top1_diff"]) == 0.0, f"SAE decay parity failed: {sae_parity}"
    assert kv_parity["max_4tok_hidden_diff"] == 0.0 and abs(kv_parity["final_top1_diff"]) == 0.0, f"KV decay parity failed: {kv_parity}"

    sae_dec_sum = dict(arms["dyn_sae_m256"]["summary"])
    sae_dec_sum["arm_name"] = "dyn_sae_m256_decay"
    sae_dec_sum["decay_4tok_parity"] = sae_parity
    sae_dec_sum["metrics_copied_from_non_decay_arm"] = "dyn_sae_m256"
    sae_dec_sum["independently_measured_on_4tok_splits"] = False
    arms["dyn_sae_m256_decay"] = {"source": "zero_retrain_decay_view", "summary": sae_dec_sum}

    kv_dec_sum = dict(arms[kv_r4_name]["summary"])
    kv_dec_sum["arm_name"] = "kv_free_r4_decay"
    kv_dec_sum["decay_4tok_parity"] = kv_parity
    kv_dec_sum["metrics_copied_from_non_decay_arm"] = kv_r4_name
    kv_dec_sum["independently_measured_on_4tok_splits"] = False
    arms["kv_free_r4_decay"] = {"source": "zero_retrain_decay_view", "summary": kv_dec_sum}

    # 7. Direct Continual-Editing Baselines: GRACE & WISE
    grace_mod = apply_routing_rules(GRACEAdapter(
        runner.d_model,
        layer_idx=hook_layer,
        rho_cap=rho_cap,
        threshold_mode="tight",
        tight_train_quantile=float(rcfg["grace_tight_quantile"]),
        loose_off_std_margin=float(rcfg["grace_loose_std_margin"]),
        shrink_on_conflict=True,
    ), rcfg)

    def _train_grace(step_t: int) -> dict[str, Any]:
        t_idx = step_t - 1
        e_ids = grace_mod.add_task_entries(
            t_idx, _gather_pred_h(splits[f"t{step_t}_train"], hook_layer), bg_by_layer[hook_layer], num_subkeys=1, seed=seed * 100 + step_t
        )
        key = _grace_key_log(grace_mod, t_idx, e_ids, splits[f"t{step_t}_train"])
        log = train_grace_task(
            runner, grace_mod, e_ids, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c1_cfg["lr_grace"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
        )
        return {**log, **key}

    arms["grace_codebook"] = run_six_task_continual_arm(
        "grace_codebook",
        safe_eval=safe_eval,
        task_ids=task_ids,
        splits=splits,
        base_integrity=base_integrity,
        base_step0_cache=base_step0_cache,
        step_train_fn=_train_grace,
        get_eval_handles_fn=lambda: (grace_mod, None, grace_mod.num_active_parameters()),
    )

    wise_mod = WISEAdapter(
        runner.d_model,
        bg_by_layer[hook_layer].mu_off,
        layer_idx=hook_layer,
        d_side=int(c1_cfg["wise_d_side"]),
        shard_density=float(c1_cfg["wise_shard_density"]),
        rho_cap=rho_cap,
        merge_mode=str(c1_cfg["wise_merge_mode"]),  # type: ignore[arg-type]
        seed=seed,
    )

    def _train_wise(step_t: int) -> dict[str, float]:
        return run_wise_task(
            runner,
            wise_mod,
            splits[f"t{step_t}_train"],
            splits["off_dorm"],
            bg_by_layer[hook_layer],
            c1_cfg,
            train_gate=train_gate,
            shard_seed=seed * 100 + step_t * 23,
            seed=seed * 100 + step_t * 17,
        )

    arms["wise_dual_memory"] = run_six_task_continual_arm(
        "wise_dual_memory",
        safe_eval=safe_eval,
        task_ids=task_ids,
        splits=splits,
        base_integrity=base_integrity,
        base_step0_cache=base_step0_cache,
        step_train_fn=_train_wise,
        get_eval_handles_fn=lambda: (wise_mod, None, wise_mod.num_active_parameters()),
    )

    # 7b. Stage-2 control (2): router-gated per-task LoReFT / LoRA. Same router construction and
    # registration, same training loop, loss, steps and seeds as the dynamic SAE arms; modules are frozen
    # after their task. Only the write space differs (hook-layer LoReFT subspace / tail q,v LoRA).
    if bool(ctl["router_gated_peft"]):
        rp_rank = int(ctl["routed_peft_rank"])
        rtr_rlf = _make_primary_router()
        rlf_mod = RoutedPerTaskLoReFTGraft(rtr_rlf, layer_idx=hook_layer, rank=rp_rank, rho_cap=rho_cap)

        def _train_rlf(step_t: int) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(rtr_rlf, splits[f"t{step_t}_train"], hook_layer, bg_by_layer[hook_layer])
            rlf_mod.add_task_module(seed=seed * 100 + step_t * 47 + rp_rank)
            log = train_modular_single_task(
                runner, rlf_mod, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(ctl["routed_lr_loreft"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        arm_rlf = f"routed_loreft_r{rp_rank}"
        arms[arm_rlf] = run_six_task_continual_arm(
            arm_rlf,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_rlf,
            get_eval_handles_fn=lambda: (rlf_mod, None, rlf_mod.num_active_parameters()),
        )
        arms[arm_rlf]["source"] = "stage2_control_router_gated_peft"
        control_gen_specs.append((arm_rlf, rlf_mod))

        rtr_rl = _make_primary_router()
        arm_rl = f"routed_lora_r{rp_rank}"
        with RoutedPerTaskTailLoRA(
            rtr_rl, runner, layer_idx=hook_layer, rank=rp_rank, alpha=float(ctl["routed_lora_alpha"])
        ) as rl_mod:

            def _train_rl(step_t: int) -> dict[str, float]:
                t_idx = step_t - 1
                key = _register_task_key(rtr_rl, splits[f"t{step_t}_train"], hook_layer, bg_by_layer[hook_layer])
                rl_mod.add_task_module(seed=seed * 100 + step_t * 53 + rp_rank)
                log = train_modular_single_task(
                    runner, rl_mod, t_idx, splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(ctl["routed_lr_lora"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
                )
                return {**log, **key}

            arms[arm_rl] = run_six_task_continual_arm(
                arm_rl,
                safe_eval=safe_eval,
                task_ids=task_ids,
                splits=splits,
                base_integrity=base_integrity,
                base_step0_cache=base_step0_cache,
                step_train_fn=_train_rl,
                get_eval_handles_fn=lambda: (rl_mod, None, rl_mod.num_active_parameters()),
            )
            arms[arm_rl]["source"] = "stage2_control_router_gated_peft"
            # Generated while the routed tail adapters are attached (they are removed on exit).
            _gen_arm(arm_rl, rl_mod, None, None)

    # 8. Step-T6 48-Token KV-Cached Generation for Remaining Paper 4 Arms
    gen_specs: list[tuple[str, nn.Module | None, dict[int, nn.Module] | None, TokenDecayGate | None]] = [
        ("dyn_sae_m256", dyn_sae_m256_mod, None, None),
        ("dyn_sae_m256_decay", dyn_sae_m256_mod, None, decay_gate),
        (kv_r4_name, kv_free_r4_mod, None, None),
        ("kv_free_r4_decay", kv_free_r4_mod, None, decay_gate),
        ("kv_free_r4_decay_s0", kv_free_r4_mod, None, decay_gate_s0),
        ("grace_codebook", grace_mod, None, None),
        ("wise_dual_memory", wise_mod, None, None),
    ]
    if ml_ens is not None:
        gen_specs.append(("multilayer_sae_m64", None, ml_ens.as_layer_dict(), None))
    for cname, cmod in ctrl_sae_mods.items():
        gen_specs.append((cname, cmod, None, None))
    for cg_name, cg_mod in control_gen_specs:
        gen_specs.append((cg_name, cg_mod, None, None))

    for g_name, g_mod, g_ml, g_dec in gen_specs:
        _gen_arm(g_name, g_mod, g_ml, g_dec)

    # Stage-2 control (6): split every on-topic completion into generated-token offset windows so the blind
    # auditor can score target-concept presence beyond the decay window s0 (scored at aggregation time).
    persistence_windows: dict[str, Any] | None = None
    if bool(ctl["token_decay_persistence"]):
        s0_dec = int(td_cfg["s0"])
        edges_cfg = ctl.get("persistence_window_edges")
        if edges_cfg:
            pw_edges = [int(x) for x in edges_cfg]
        else:
            pw_edges = sorted({0, min(s0_dec + 1, max_new), min(16, max_new), min(32, max_new), max_new})
        pw_arms: dict[str, list[list[str]]] = {}
        for g_arm, rec in gen_samples.items():
            per_prompt: list[list[str]] = []
            for comp in rec["on_completions"]:
                ids = runner.tokenizer.encode(str(comp), add_special_tokens=False)
                per_prompt.append(
                    [runner.tokenizer.decode(w, skip_special_tokens=True) for w in split_completion_windows(ids, pw_edges)]
                )
            pw_arms[g_arm] = per_prompt
        persistence_windows = {
            "edges": pw_edges,
            "s0": s0_dec,
            "decay_lambda": float(td_cfg["decay_lambda"]),
            "offset_convention": "window [a, b) holds generated tokens a..b-1; token j is predicted from prompt-relative offset j",
            "tokenization": "completion text re-encoded with the generator tokenizer (decode/encode round trip)",
            "arms": pw_arms,
        }

    coherence: dict[str, Any] = {
        "primary_m64": compute_cross_block_coherence([recruited_atoms[hook_layer][t][64] for t in range(6)]),
        "primary_m256": compute_cross_block_coherence([recruited_atoms[hook_layer][t][256] for t in range(6)]),
    }
    for cname in control_saes:
        coherence[f"{cname}_m64"] = compute_cross_block_coherence(
            [recruited_atoms_controls[cname][t][64] for t in range(6)]
        )

    if gen_queue:
        tg = time.perf_counter()
        _generate_queued(
            runner, gen_queue, gen_samples, gen_on_prompts, gen_off_prompts, max_new_tokens=max_new, batch_size=max(1, int(c1_cfg.get("gen_batch_size", 8)))
        )
        t_gen_tot += float(time.perf_counter() - tg)

    return {
        "suite": "C1",
        "seed": int(seed),
        "hook_layer": hook_layer,
        "kv_r4_arm": kv_r4_name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_integrity": base_integrity,
        "arms": arms,
        "dark_matter_audits": dark_matter_audits,
        "coherence": coherence,
        "token_decay_4tok_parity": {"dyn_sae_m256": sae_parity, kv_r4_name: kv_parity},
        "base_ungrafted": {
            **base_row,
            "t0_top1": float(base_step0_cache["t0_metrics"]["top1_acc"]),
        },
        "controls": ctl,
        "generation_samples": {
            "seed": int(seed),
            "on_prompts": gen_on_prompts,
            "on_skills": gen_on_skills,
            "on_task_ids": gen_on_task_ids,
            "off_prompts": gen_off_prompts,
            "samples": gen_samples,
            "gen_wall_time_s": float(t_gen_tot),
            **({"persistence_windows": persistence_windows} if persistence_windows is not None else {}),
            **({"base_texts_against_taken_run": base_texts} if base_texts is not None else {}),
        },
        "bf16_sanity_guard": safe_eval.snapshot_stats(),
        "wall_time_s": float(time.perf_counter() - t_seed),
    }


# ---------------------------------------------------------------------------
# Suite C2 Runner (12-Task Adversarial Stress + Conflicting Pairs + N=16 Probe)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_c2_routing_metrics(
    router_or_grace: BaseTriggerGate | GRACEAdapter,
    std_test_packs: Sequence[dict[str, Any]],
    para_test_packs: Sequence[dict[str, Any]],
    near_miss_pack: dict[str, Any],
    off_wiki_pack: dict[str, Any],
    conflicting_pairs: Sequence[tuple[int, int]],
    hook_layer: int,
) -> dict[str, Any]:
    """Shares of the scored tokens that are routed to the right task, to the partner of a conflicting pair, or anywhere.

    They depend on the router and the prompts only. No training seed enters, so that all seeds of a model return the
    same values; ``*_per_task`` holds the values of the single tasks, over which an uncertainty can be taken.
    """
    n_tasks = len(std_test_packs)
    partner_of: dict[int, int] = {}
    for a, b in conflicting_pairs:
        if a < n_tasks and b < n_tasks:
            partner_of[a] = b
            partner_of[b] = a

    def _route_h(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(router_or_grace, GRACEAdapter):
            act, _, tid = router_or_grace.route_entries(h)
            return act, tid
        rout = router_or_grace.route(h, top1_only=True)
        return rout.active_mask, rout.best_task_idx

    std_recalls, para_recalls, std_colls, para_colls = [], [], [], []
    for t_i in range(n_tasks):
        act_s, idx_s = _route_h(_gather_pred_h(std_test_packs[t_i], hook_layer))
        std_recalls.append(float((act_s & (idx_s == t_i)).float().mean().item()))
        if t_i in partner_of:
            std_colls.append(float((act_s & (idx_s == partner_of[t_i])).float().mean().item()))

        act_p, idx_p = _route_h(_gather_pred_h(para_test_packs[t_i], hook_layer))
        para_recalls.append(float((act_p & (idx_p == t_i)).float().mean().item()))
        if t_i in partner_of:
            para_colls.append(float((act_p & (idx_p == partner_of[t_i])).float().mean().item()))

    c_nm: CachedPrefixBatch = near_miss_pack["cache"]
    act_nm, _ = _route_h(c_nm.hidden_at_hook[c_nm.content_mask])
    c_wk: CachedPrefixBatch = off_wiki_pack["cache"]
    act_wk, _ = _route_h(c_wk.hidden_at_hook[c_wk.content_mask])

    return {
        "n_tasks": float(n_tasks),
        "std_route_recall": float(sum(std_recalls) / max(1, len(std_recalls))),
        "para_route_recall": float(sum(para_recalls) / max(1, len(para_recalls))),
        "std_pair_collision": float(sum(std_colls) / max(1, len(std_colls))),
        "para_pair_collision": float(sum(para_colls) / max(1, len(para_colls))),
        "near_miss_fp": float(act_nm.float().mean().item()),
        "wiki_off_fp": float(act_wk.float().mean().item()),
        "para_route_recall_per_task": para_recalls,
        "para_pair_collision_per_task": para_colls,
    }


def _eval_c2_step12_probes(
    arm_name: str,
    safe_eval: SafeTailEvaluator,
    single_mod: nn.Module | None,
    c2_splits: dict[str, Any],
    c2: SuiteC2Stream,
    base_integrity: dict[str, float],
    *,
    hook_layer: int,
    router_or_grace: BaseTriggerGate | GRACEAdapter | None = None,
    strict_kl_guard: bool = True,
) -> dict[str, Any]:
    para_acc_list, para_lift_list = [], []
    for t_i in range(12):
        mp, _ = eval_continuation_split(
            safe_eval,
            c2_splits[f"t{t_i + 1}_para"],
            single_mod=single_mod,
            strict_kl_guard=strict_kl_guard,
            tag=f"{arm_name}_para{t_i + 1}",
        )
        para_acc_list.append(float(mp["top1_acc"]))
        para_lift_list.append(float(mp["mean_logprob_lift"]))

    nm_kl = eval_off_topic_kl(
        safe_eval,
        c2_splits["near_miss"],
        single_mod=single_mod,
        strict_kl_guard=strict_kl_guard,
        force_consensus=True,
        tag=f"{arm_name}_nm",
    )
    int_m = eval_integrity_probe(
        safe_eval,
        c2_splits["integrity_32"],
        base_integrity,
        single_mod=single_mod,
        strict_kl_guard=strict_kl_guard,
        tag=f"{arm_name}_t12",
    )
    out: dict[str, Any] = {
        "para_top1": float(sum(para_acc_list) / 12.0),
        "para_lift": float(sum(para_lift_list) / 12.0),
        "para_top1_per_task": para_acc_list,
        "near_miss_kl": float(nm_kl["mean_kl"]),
        "near_miss_max_kl": float(nm_kl["max_kl"]),
        "near_miss_exact_zero_frac": float(nm_kl["exact_zero_frac"]),
        "near_miss_ppl_ratio": float(nm_kl["ppl_ratio"]),
        "t12_integrity_acc": float(int_m["overall_acc"]),
        "t12_integrity_delta_vs_base": float(int_m["delta_vs_base"]),
    }
    if router_or_grace is not None:
        out.update(
            _eval_c2_routing_metrics(
                router_or_grace,
                [c2_splits[f"t{i}_test"] for i in range(1, 13)],
                [c2_splits[f"t{i}_para"] for i in range(1, 13)],
                c2_splits["near_miss"],
                c2_splits["off_test_wiki"],
                c2.conflicting_pairs,
                hook_layer,
            )
        )
    else:
        out.update(
            {
                "std_route_recall": -1.0,
                "para_route_recall": -1.0,
                "std_pair_collision": -1.0,
                "para_pair_collision": -1.0,
                "near_miss_fp": -1.0,
                "wiki_off_fp": -1.0,
            }
        )
    return out


def _run_c2_twelve_task_arm(
    arm_name: str,
    *,
    safe_eval: SafeTailEvaluator,
    c2: SuiteC2Stream,
    c2_splits: dict[str, Any],
    base_integrity: dict[str, float],
    hook_layer: int,
    step_train_fn: Callable[[int], dict[str, Any]],
    get_eval_handles_fn: Callable[[], tuple[nn.Module | None, BaseTriggerGate | GRACEAdapter | None, int]],
    strict_kl_guard: bool = True,
) -> tuple[dict[str, Any], dict[int, torch.Tensor]]:
    t_arm = time.perf_counter()
    diag_acc, diag_lift = [], []
    ref_logits_at_diag: dict[int, torch.Tensor] = {}
    step_logs: list[dict[str, Any]] = []
    t6_acc_row, t6_kl_row = [], []
    t12_acc_row, t12_lift_row, t12_kl_row = [], [], []

    for step_t in range(1, 13):
        t_idx = step_t - 1
        train_info = step_train_fn(step_t)
        single_mod, _, _ = get_eval_handles_fn()

        m_cur, lg_cur = eval_continuation_split(
            safe_eval,
            c2_splits[f"t{step_t}_test"],
            single_mod=single_mod,
            strict_kl_guard=strict_kl_guard,
            tag=f"{arm_name}_t{step_t}_diag",
            return_logits=True,
        )
        assert lg_cur is not None
        diag_acc.append(float(m_cur["top1_acc"]))
        diag_lift.append(float(m_cur["mean_logprob_lift"]))
        ref_logits_at_diag[t_idx] = lg_cur.detach().clone()

        wk_m = eval_off_topic_kl(
            safe_eval,
            c2_splits["off_test_wiki"],
            single_mod=single_mod,
            strict_kl_guard=strict_kl_guard,
            force_consensus=True,
            tag=f"{arm_name}_t{step_t}",
        )

        if step_t == 6:
            for i_prev in range(5):
                m_i, lg_i = eval_continuation_split(
                    safe_eval,
                    c2_splits[f"t{i_prev + 1}_test"],
                    single_mod=single_mod,
                    strict_kl_guard=strict_kl_guard,
                    tag=f"{arm_name}_t6_e{i_prev + 1}",
                    return_logits=True,
                )
                assert lg_i is not None
                t6_acc_row.append(float(m_i["top1_acc"]))
                t6_kl_row.append(
                    float(compute_kl_divergence(ref_logits_at_diag[i_prev], lg_i, c2_splits[f"t{i_prev + 1}_test"]["pv"])["mean_kl"])
                )
            t6_acc_row.append(float(m_cur["top1_acc"]))
            t6_kl_row.append(0.0)

        if step_t == 12:
            for i_prev in range(11):
                m_i, lg_i = eval_continuation_split(
                    safe_eval,
                    c2_splits[f"t{i_prev + 1}_test"],
                    single_mod=single_mod,
                    strict_kl_guard=strict_kl_guard,
                    tag=f"{arm_name}_t12_e{i_prev + 1}",
                    return_logits=True,
                )
                assert lg_i is not None
                t12_acc_row.append(float(m_i["top1_acc"]))
                t12_lift_row.append(float(m_i["mean_logprob_lift"]))
                t12_kl_row.append(
                    float(compute_kl_divergence(ref_logits_at_diag[i_prev], lg_i, c2_splits[f"t{i_prev + 1}_test"]["pv"])["mean_kl"])
                )
            t12_acc_row.append(float(m_cur["top1_acc"]))
            t12_lift_row.append(float(m_cur["mean_logprob_lift"]))
            t12_kl_row.append(0.0)

        step_logs.append(
            {
                "step": int(step_t),
                "task_id": c2.tasks[t_idx].task_id,
                "current_top1": float(m_cur["top1_acc"]),
                "current_lift": float(m_cur["mean_logprob_lift"]),
                "wiki_kl": float(wk_m["mean_kl"]),
                "wiki_ppl_ratio": float(wk_m["ppl_ratio"]),
                "wiki_exact_zero_frac": float(wk_m["exact_zero_frac"]),
                "train_info": train_info,
            }
        )

    single_mod, router_or_grace, active_params = get_eval_handles_fn()
    probes = _eval_c2_step12_probes(
        arm_name,
        safe_eval,
        single_mod,
        c2_splits,
        c2,
        base_integrity,
        hook_layer=hook_layer,
        router_or_grace=router_or_grace,
        strict_kl_guard=strict_kl_guard,
    )

    cur_t1_t12 = float(sum(diag_acc) / 12.0)
    cur_t1_t6 = float(sum(diag_acc[:6]) / 6.0)
    cur_lift_t12 = float(sum(diag_lift) / 12.0)
    fin_t1_t6 = float(sum(t6_acc_row) / 6.0)
    bwt_t6 = float(sum(t6_acc_row[i] - diag_acc[i] for i in range(5)) / 5.0)
    fgt_kl_t6 = float(sum(t6_kl_row[:5]) / 5.0)
    fin_t1_t12 = float(sum(t12_acc_row) / 12.0)
    fin_lift_t12 = float(sum(t12_lift_row) / 12.0)
    bwt_t12 = float(sum(t12_acc_row[i] - diag_acc[i] for i in range(11)) / 11.0)
    fgt_kl_t12 = float(sum(t12_kl_row[:11]) / 11.0)
    max_wiki_ppl = float(max(sl["wiki_ppl_ratio"] for sl in step_logs))
    max_wiki_kl = float(max(sl["wiki_kl"] for sl in step_logs))
    arm_wall = float(time.perf_counter() - t_arm)

    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "active_params": int(active_params),
        "deployed_params": int(active_params) if single_mod is None else deployed_parameter_count(single_mod, router_or_grace),
        "avg_current_top1_t1_t6": cur_t1_t6,
        "t6_final_avg_top1": fin_t1_t6,
        "t6_bwt_top1": bwt_t6,
        "t6_forget_kl": fgt_kl_t6,
        "avg_current_top1_t1_t12": cur_t1_t12,
        "avg_current_lift_t1_t12": cur_lift_t12,
        "final_avg_top1_t1_t12": fin_t1_t12,
        "final_avg_lift_t1_t12": fin_lift_t12,
        "final_bwt_top1_t1_t11": bwt_t12,
        "final_forget_kl_t1_t11": fgt_kl_t12,
        "t12_wiki_kl": float(step_logs[11]["wiki_kl"]),
        "max_wiki_kl": max_wiki_kl,
        "t12_wiki_ppl_ratio": float(step_logs[11]["wiki_ppl_ratio"]),
        "max_wiki_ppl_ratio": max_wiki_ppl,
        "t12_wiki_exact_zero_frac": float(step_logs[11]["wiki_exact_zero_frac"]),
        "wall_time_s": arm_wall,
        **probes,
    }
    print(
        f"    {arm_name:<26s} ({arm_wall:5.1f}s) | CurT1={cur_t1_t12:.3f} FinT1={fin_t1_t12:.3f} "
        f"BWT={bwt_t12:+.4f} FgtKL={fgt_kl_t12:.4f} | ParaT1={probes['para_top1']:.3f} "
        f"NM-KL={probes['near_miss_kl']:.4f} WikiKL={step_logs[11]['wiki_kl']:.5f}",
        flush=True,
    )
    return {
        "summary": summary,
        "steps": step_logs,
        "diag_acc": diag_acc,
        "t12_acc_row": t12_acc_row,
        "t12_kl_row": t12_kl_row,
    }, ref_logits_at_diag


def _eval_zero_retrain_c2_ablation(
    arm_name: str,
    *,
    safe_eval: SafeTailEvaluator,
    ablation_mod: nn.Module,
    router_or_grace: BaseTriggerGate | GRACEAdapter,
    c2: SuiteC2Stream,
    c2_splits: dict[str, Any],
    base_integrity: dict[str, float],
    hook_layer: int,
    ref_diag_acc: Sequence[float],
    ref_logits_at_diag: dict[int, torch.Tensor],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    t12_acc_row, t12_lift_row, t12_kl_row = [], [], []
    for i_t in range(12):
        m_i, lg_i = eval_continuation_split(
            safe_eval, c2_splits[f"t{i_t + 1}_test"], single_mod=ablation_mod, tag=f"{arm_name}_e{i_t + 1}", return_logits=True
        )
        assert lg_i is not None
        t12_acc_row.append(float(m_i["top1_acc"]))
        t12_lift_row.append(float(m_i["mean_logprob_lift"]))
        if i_t < 11:
            t12_kl_row.append(
                float(compute_kl_divergence(ref_logits_at_diag[i_t], lg_i, c2_splits[f"t{i_t + 1}_test"]["pv"])["mean_kl"])
            )
        else:
            t12_kl_row.append(0.0)

    wk_m = eval_off_topic_kl(
        safe_eval, c2_splits["off_test_wiki"], single_mod=ablation_mod, force_consensus=True, tag=f"{arm_name}_wiki"
    )
    probes = _eval_c2_step12_probes(
        arm_name,
        safe_eval,
        ablation_mod,
        c2_splits,
        c2,
        base_integrity,
        hook_layer=hook_layer,
        router_or_grace=router_or_grace,
    )
    fin_t1 = float(sum(t12_acc_row) / 12.0)
    bwt = float(sum(t12_acc_row[i] - ref_diag_acc[i] for i in range(11)) / 11.0)
    fgt_kl = float(sum(t12_kl_row[:11]) / 11.0)
    active_params = int(ablation_mod.num_active_parameters()) if hasattr(ablation_mod, "num_active_parameters") else 0

    # AUDIT F4: a zero-retrain router/key swap has NO diagonal of its own. The swapped router is
    # registered with all 12 tasks at once, so the only reference available is the HYBRID arm's
    # diagonal logits/accuracies. The KL and the BWT below therefore measure
    # "router-swap divergence + forgetting" against a DIFFERENT arm; they are reported under explicit
    # ``router_swap_*_vs_hybrid_diag`` names and are deliberately NOT stored as ``final_forget_kl_t1_t11``
    # / ``final_bwt_top1_t1_t11`` (the trained-arm FgtKL / BWT columns). CurT1 is copied from the hybrid.
    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "active_params": active_params,
        "deployed_params": deployed_parameter_count(ablation_mod, router_or_grace),
        "reference_kind": "hybrid_arm_diagonal_not_own_diagonal",
        "avg_current_top1_t1_t12_copied_from_hybrid": float(sum(ref_diag_acc) / 12.0),
        "final_avg_top1_t1_t12": fin_t1,
        "final_avg_lift_t1_t12": float(sum(t12_lift_row) / 12.0),
        "router_swap_bwt_vs_hybrid_diag": bwt,
        "router_swap_kl_vs_hybrid_diag": fgt_kl,
        "t12_wiki_kl": float(wk_m["mean_kl"]),
        "max_wiki_kl": float(wk_m["mean_kl"]),
        "t12_wiki_ppl_ratio": float(wk_m["ppl_ratio"]),
        "max_wiki_ppl_ratio": float(wk_m["ppl_ratio"]),
        "t12_wiki_exact_zero_frac": float(wk_m["exact_zero_frac"]),
        "wall_time_s": float(time.perf_counter() - t0),
        **probes,
    }
    return {"source": "zero_retrain_key_ablation", "summary": summary, "t12_acc_row": t12_acc_row}


@torch.no_grad()
def run_c2_n16_trigger_scaling_probe(
    c2: SuiteC2Stream,
    c2_splits: dict[str, Any],
    bg: LayerBackgroundStats,
    sae: PureTorchSAE,
    rcfg: dict[str, Any],
    hook_layer: int,
) -> dict[str, Any]:
    all_tr_h = [_gather_pred_h(c2_splits[f"t{i}_train"], hook_layer) for i in range(1, 17)]
    all_te = [c2_splits[f"t{i}_test"] for i in range(1, 17)]
    all_pa = [c2_splits[f"t{i}_para"] for i in range(1, 17)]

    routers: dict[str, BaseTriggerGate] = {
        "hybrid_t0": _build_hybrid_router(bg, sae, rcfg, use_union_bound=False),
        "hybrid_t0_union": _build_hybrid_router(bg, sae, rcfg, use_union_bound=True),
        "pure_sae_soft": apply_routing_rules(SoftSAEDifferentialGate(
            sae,
            key_atoms_per_task=int(rcfg["key_atoms_per_task"]),
            lambda_bg=float(rcfg["lambda_bg"]),
            std_margin=float(rcfg["std_margin"]),
            pos_blend=float(rcfg["pos_blend"]),
            beta_soft=float(rcfg["beta_soft"]),
            t0_anchor_gamma=0.0,
        ), rcfg),
        # The registered SAE key above has no anchors on the base skills. With them it differs from ``hybrid_t0`` and
        # ``pure_lda_t0`` in the features of the key only.
        "pure_sae_soft_t0": apply_routing_rules(SoftSAEDifferentialGate(
            sae,
            key_atoms_per_task=int(rcfg["key_atoms_per_task"]),
            lambda_bg=float(rcfg["lambda_bg"]),
            std_margin=float(rcfg["std_margin"]),
            pos_blend=float(rcfg["pos_blend"]),
            beta_soft=float(rcfg["beta_soft"]),
            t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
        ), rcfg),
        "pure_lda_t0": apply_routing_rules(ShrinkageLDAGate(
            bg,
            metric="whitened_cosine",
            std_margin=float(rcfg["std_margin"]),
            pos_blend=float(rcfg["pos_blend"]),
            beta_soft=float(rcfg["beta_soft"]),
            t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
        ), rcfg),
        "grace_tight": apply_routing_rules(GraceCosineBallGate(
            bg.d_model,
            threshold_mode="tight",
            tight_train_quantile=float(rcfg["grace_tight_quantile"]),
            loose_off_std_margin=float(rcfg["grace_loose_std_margin"]),
        ), rcfg),
        "grace_loose": apply_routing_rules(GraceCosineBallGate(
            bg.d_model,
            threshold_mode="loose",
            tight_train_quantile=float(rcfg["grace_tight_quantile"]),
            loose_off_std_margin=float(rcfg["grace_loose_std_margin"]),
        ), rcfg),
    }
    for rname in ("hybrid_t0", "hybrid_t0_union", "pure_sae_soft_t0", "pure_lda_t0"):
        _register_t0_anchors(routers[rname], c2_splits["t0_evo"], bg, hook_layer)  # type: ignore[arg-type]

    results: dict[str, dict[str, Any]] = {rn: {} for rn in routers}
    alpha_fp = float(rcfg["alpha_fp"])
    union_z = {f"N{n}": float(math.sqrt(2.0 * math.log(float(n) / alpha_fp))) for n in (6, 12, 16)}

    for n_cur in range(1, 17):
        h_pos = all_tr_h[n_cur - 1]
        for rtr in routers.values():
            rtr.register_task(h_pos, bg)  # type: ignore[operator]
        if n_cur in (6, 12, 16):
            for rn, rtr in routers.items():
                results[rn][f"N{n_cur}"] = _eval_c2_routing_metrics(
                    rtr,
                    all_te[:n_cur],
                    all_pa[:n_cur],
                    c2_splits["near_miss"],
                    c2_splits["off_test_wiki"],
                    c2.conflicting_pairs,
                    hook_layer,
                )

    return {"routers": results, "analytical_union_bound_z": union_z, "alpha_fp": alpha_fp}


def run_suite_c2_seed(
    seed: int,
    cfg: dict[str, Any],
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    sae_primary: PureTorchSAE,
    c2: SuiteC2Stream,
    c2_splits: dict[str, Any],
    bg_primary: LayerBackgroundStats,
    c2_atoms_256: list[torch.Tensor],
    base_integrity: dict[str, float],
    n16_probe_cache: dict[str, Any],
) -> dict[str, Any]:
    t_seed = time.perf_counter()
    _reset_safe_eval(safe_eval)
    hook_layer = int(cfg["model"]["hook_layer"])
    c2_cfg = cfg["suite_c2"]
    rcfg = cfg["routing"]
    td_cfg = cfg["token_decay"]
    train_gate = p4_train_gate(cfg)
    steps = int(c2_cfg["steps_per_task"])
    bs = int(c2_cfg["batch_size"])
    rho_cap = float(c2_cfg["rho_cap"])
    read_rank = int(c2_cfg["read_rank"])
    max_new = int(c2_cfg["gen_max_new_tokens"])
    slot = _seed_slot(seed)

    decay_gate = TokenDecayGate(
        mode=str(td_cfg["mode"]),  # type: ignore[arg-type]
        s0=int(td_cfg["s0"]),
        decay_lambda=float(td_cfg["decay_lambda"]),
        min_alpha_cutoff=float(td_cfg["min_alpha_cutoff"]),
    )

    gen_on_prompts: list[str] = []
    gen_on_skills: list[str] = []
    gen_on_task_ids: list[str] = []
    for t_i, task in enumerate(c2.tasks):
        it = task.test[(slot * 3 + t_i) % len(task.test)]
        gen_on_prompts.append(it.prompt)
        gen_on_skills.append(it.skill_name)
        gen_on_task_ids.append(task.task_id)
    off_list = c2.off_test_texts
    gen_off_prompts = [off_list[(slot * 8 + j) % len(off_list)] for j in range(8)]

    gen_samples: dict[str, dict[str, list[str]]] = {}
    t_gen_tot = 0.0
    t1_t12_test_packs = [c2_splits[f"t{i}_test"] for i in range(1, 13)]
    unchanged = _load_unchanged_arms(cfg, "C2", seed)
    base_row = _base_ungrafted_row(t1_t12_test_packs)
    _check_same_base(unchanged, base_row)

    def _run_or_take(name: str, **kw: Any) -> tuple[dict[str, Any], dict[int, torch.Tensor]]:
        return (unchanged[name]["result"], {}) if name in unchanged else _run_c2_twelve_task_arm(name, **kw)

    gen_queue: list[tuple[str, nn.Module, TokenDecayGate | None]] = []

    def _gen_arm(name: str, g_mod: nn.Module | None, g_dec: TokenDecayGate | None = None) -> None:
        nonlocal t_gen_tot
        if name in unchanged:
            gen_samples[name] = unchanged[name]["samples"]
            return
        if c2_cfg.get("gen_batch_arms", False) and g_mod is not None and not isinstance(g_mod, RoutedPerTaskTailLoRA):
            gen_samples[name] = {}  # keeps the order of the arms; filled after the last one
            gen_queue.append((name, g_mod, g_dec))
            return
        tg = time.perf_counter()
        on_c: list[str] = []
        for st in range(0, len(gen_on_prompts), 8):
            on_c.extend(
                generate_grafted_with_decay(
                    runner, gen_on_prompts[st : st + 8], graft_mod=g_mod, decay_gate=g_dec, max_new_tokens=max_new
                )
            )
        off_c = generate_grafted_with_decay(
            runner, gen_off_prompts, graft_mod=g_mod, decay_gate=g_dec, max_new_tokens=max_new
        )
        gen_samples[name] = {"on_completions": on_c, "off_completions": off_c}
        t_gen_tot += float(time.perf_counter() - tg)

    _gen_arm("base", None)
    base_texts = _same_base_texts(unchanged, gen_samples["base"], tag=f"C2 seed {seed}")

    arms: dict[str, Any] = {}

    # 1. dyn_sae_m256_hybrid + zero-retrain decay + 4 zero-retrain routing ablations
    rtr_hyb_sae = _build_hybrid_router(bg_primary, sae_primary, rcfg)
    _register_t0_anchors(rtr_hyb_sae, c2_splits["t0_evo"], bg_primary, hook_layer)
    sae_hyb_mod = DynamicModularSAEGraft(
        rtr_hyb_sae, bg_primary.mu_off, layer_idx=hook_layer, read_rank=read_rank, rho_cap=rho_cap
    )

    def _train_c2_sae(step_t: int) -> dict[str, float]:
        t_idx = step_t - 1
        key = _register_task_key(rtr_hyb_sae, c2_splits[f"t{step_t}_train"], hook_layer, bg_primary)
        sae_hyb_mod.add_task_module(c2_atoms_256[t_idx], seed=seed * 100 + step_t * 31)
        log = train_modular_single_task(
            runner, sae_hyb_mod, t_idx, c2_splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c2_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
        )
        return {**log, **key}

    arms["dyn_sae_m256_hybrid"], sae_ref_logits = _run_c2_twelve_task_arm(
        "dyn_sae_m256_hybrid",
        safe_eval=safe_eval,
        c2=c2,
        c2_splits=c2_splits,
        base_integrity=base_integrity,
        hook_layer=hook_layer,
        step_train_fn=_train_c2_sae,
        get_eval_handles_fn=lambda: (sae_hyb_mod, rtr_hyb_sae, sae_hyb_mod.num_active_parameters()),
    )

    sae_hyb_decay = sae_hyb_mod.with_token_decay(decay_gate)
    c2_sae_parity = verify_decay_4tok_parity(
        safe_eval, sae_hyb_mod, sae_hyb_decay, t1_t12_test_packs, tag_prefix=f"c2_s{seed}_sae_dec"
    )
    assert c2_sae_parity["max_4tok_hidden_diff"] == 0.0 and abs(c2_sae_parity["final_top1_diff"]) == 0.0
    sae_d_sum = dict(arms["dyn_sae_m256_hybrid"]["summary"])
    sae_d_sum["arm_name"] = "dyn_sae_m256_hybrid_decay"
    sae_d_sum["decay_4tok_parity"] = c2_sae_parity
    sae_d_sum["metrics_copied_from_non_decay_arm"] = "dyn_sae_m256_hybrid"
    sae_d_sum["independently_measured_on_4tok_splits"] = False
    arms["dyn_sae_m256_hybrid_decay"] = {"source": "zero_retrain_decay_view", "summary": sae_d_sum}

    _gen_arm("dyn_sae_m256_hybrid", sae_hyb_mod, None)
    _gen_arm("dyn_sae_m256_hybrid_decay", sae_hyb_mod, decay_gate)

    abl_routers: dict[str, BaseTriggerGate] = {
        "pure_sae_soft_key": apply_routing_rules(SoftSAEDifferentialGate(
            sae_primary,
            key_atoms_per_task=int(rcfg["key_atoms_per_task"]),
            lambda_bg=float(rcfg["lambda_bg"]),
            std_margin=float(rcfg["std_margin"]),
            pos_blend=float(rcfg["pos_blend"]),
            beta_soft=float(rcfg["beta_soft"]),
            t0_anchor_gamma=0.0,
        ), rcfg),
        "pure_lda_key": apply_routing_rules(ShrinkageLDAGate(
            bg_primary,
            metric="whitened_cosine",
            std_margin=float(rcfg["std_margin"]),
            pos_blend=float(rcfg["pos_blend"]),
            beta_soft=float(rcfg["beta_soft"]),
            t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
        ), rcfg),
        "grace_tight_key": apply_routing_rules(GraceCosineBallGate(
            bg_primary.d_model,
            threshold_mode="tight",
            tight_train_quantile=float(rcfg["grace_tight_quantile"]),
            loose_off_std_margin=float(rcfg["grace_loose_std_margin"]),
        ), rcfg),
        "grace_loose_key": apply_routing_rules(GraceCosineBallGate(
            bg_primary.d_model,
            threshold_mode="loose",
            tight_train_quantile=float(rcfg["grace_tight_quantile"]),
            loose_off_std_margin=float(rcfg["grace_loose_std_margin"]),
        ), rcfg),
    }
    _register_t0_anchors(abl_routers["pure_lda_key"], c2_splits["t0_evo"], bg_primary, hook_layer)  # type: ignore[arg-type]
    if c2_cfg.get("anchored_sae_ablation", False):
        # The SAE key with the anchors of the other keys, so that it differs from them in the features only.
        anchored = apply_routing_rules(
            SoftSAEDifferentialGate(
                sae_primary,
                key_atoms_per_task=int(rcfg["key_atoms_per_task"]),
                lambda_bg=float(rcfg["lambda_bg"]),
                std_margin=float(rcfg["std_margin"]),
                pos_blend=float(rcfg["pos_blend"]),
                beta_soft=float(rcfg["beta_soft"]),
                t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
            ),
            rcfg,
        )
        _register_t0_anchors(anchored, c2_splits["t0_evo"], bg_primary, hook_layer)
        abl_routers["pure_sae_soft_key_t0"] = anchored
    abl_steps: dict[str, list[dict[str, Any]]] = {name: [] for name in abl_routers}
    for step_t in range(1, 13):
        for abl_name, artr in abl_routers.items():
            key = _register_task_key(artr, c2_splits[f"t{step_t}_train"], hook_layer, bg_primary)
            abl_steps[abl_name].append({"step": step_t, "task_id": c2.tasks[step_t - 1].task_id, "train_info": key})
    for abl_name, artr in abl_routers.items():
        arms[abl_name] = _eval_zero_retrain_c2_ablation(
            abl_name,
            safe_eval=safe_eval,
            ablation_mod=sae_hyb_mod.with_router(artr),
            router_or_grace=artr,
            c2=c2,
            c2_splits=c2_splits,
            base_integrity=base_integrity,
            hook_layer=hook_layer,
            ref_diag_acc=arms["dyn_sae_m256_hybrid"]["diag_acc"],
            ref_logits_at_diag=sae_ref_logits,
        )
        arms[abl_name]["steps"] = abl_steps[abl_name]

    # 2. kv_free_r4_hybrid + decay
    rtr_hyb_kv = _build_hybrid_router(bg_primary, sae_primary, rcfg)
    _register_t0_anchors(rtr_hyb_kv, c2_splits["t0_evo"], bg_primary, hook_layer)
    kv_hyb_mod = KVFreeResidualGraft(
        rtr_hyb_kv, bg_primary.mu_off, layer_idx=hook_layer, rank=int(c2_cfg["kv_rank"]), rho_cap=rho_cap
    )

    def _train_c2_kv(step_t: int) -> dict[str, float]:
        t_idx = step_t - 1
        key = _register_task_key(rtr_hyb_kv, c2_splits[f"t{step_t}_train"], hook_layer, bg_primary)
        kv_hyb_mod.add_task_module(seed=seed * 100 + step_t * 43)
        log = train_modular_single_task(
            runner, kv_hyb_mod, t_idx, c2_splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c2_cfg["lr_modular"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
        )
        return {**log, **key}

    arms["kv_free_r4_hybrid"], _ = _run_c2_twelve_task_arm(
        "kv_free_r4_hybrid",
        safe_eval=safe_eval,
        c2=c2,
        c2_splits=c2_splits,
        base_integrity=base_integrity,
        hook_layer=hook_layer,
        step_train_fn=_train_c2_kv,
        get_eval_handles_fn=lambda: (kv_hyb_mod, rtr_hyb_kv, kv_hyb_mod.num_active_parameters()),
    )
    kv_hyb_decay = kv_hyb_mod.with_token_decay(decay_gate)
    c2_kv_parity = verify_decay_4tok_parity(
        safe_eval, kv_hyb_mod, kv_hyb_decay, t1_t12_test_packs, tag_prefix=f"c2_s{seed}_kv_dec"
    )
    assert c2_kv_parity["max_4tok_hidden_diff"] == 0.0 and abs(c2_kv_parity["final_top1_diff"]) == 0.0
    kv_d_sum = dict(arms["kv_free_r4_hybrid"]["summary"])
    kv_d_sum["arm_name"] = "kv_free_r4_hybrid_decay"
    kv_d_sum["decay_4tok_parity"] = c2_kv_parity
    kv_d_sum["metrics_copied_from_non_decay_arm"] = "kv_free_r4_hybrid"
    kv_d_sum["independently_measured_on_4tok_splits"] = False
    arms["kv_free_r4_hybrid_decay"] = {"source": "zero_retrain_decay_view", "summary": kv_d_sum}
    _gen_arm("kv_free_r4_hybrid", kv_hyb_mod, None)
    _gen_arm("kv_free_r4_hybrid_decay", kv_hyb_mod, decay_gate)

    # 3. grace_codebook (tight + loose)
    grace_c2 = apply_routing_rules(GRACEAdapter(
        runner.d_model,
        layer_idx=hook_layer,
        rho_cap=rho_cap,
        threshold_mode="tight",
        tight_train_quantile=float(rcfg["grace_tight_quantile"]),
        loose_off_std_margin=float(rcfg["grace_loose_std_margin"]),
        shrink_on_conflict=True,
    ), rcfg)

    def _train_c2_grace(step_t: int) -> dict[str, Any]:
        t_idx = step_t - 1
        e_ids = grace_c2.add_task_entries(
            t_idx,
            _gather_pred_h(c2_splits[f"t{step_t}_train"], hook_layer),
            bg_primary,
            num_subkeys=int(c2_cfg["grace_num_subkeys"]),
            seed=seed * 100 + step_t,
        )
        key = _grace_key_log(grace_c2, t_idx, e_ids, c2_splits[f"t{step_t}_train"])
        log = train_grace_task(
            runner, grace_c2, e_ids, c2_splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(c2_cfg["lr_grace"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
        )
        return {**log, **key}

    arms["grace_codebook"], grace_ref_logits = _run_c2_twelve_task_arm(
        "grace_codebook",
        safe_eval=safe_eval,
        c2=c2,
        c2_splits=c2_splits,
        base_integrity=base_integrity,
        hook_layer=hook_layer,
        step_train_fn=_train_c2_grace,
        get_eval_handles_fn=lambda: (grace_c2, grace_c2, grace_c2.num_active_parameters()),
    )
    _gen_arm("grace_codebook", grace_c2, None)

    grace_c2.set_threshold_mode("loose")
    arms["grace_codebook_loose"] = _eval_zero_retrain_c2_ablation(
        "grace_codebook_loose",
        safe_eval=safe_eval,
        ablation_mod=grace_c2,
        router_or_grace=grace_c2,
        c2=c2,
        c2_splits=c2_splits,
        base_integrity=base_integrity,
        hook_layer=hook_layer,
        ref_diag_acc=arms["grace_codebook"]["diag_acc"],
        ref_logits_at_diag=grace_ref_logits,
    )
    arms["grace_codebook_loose"]["steps"] = [
        {"step": s["step"], "task_id": s["task_id"], "train_info": {"pos_route_recall": s["train_info"]["pos_route_recall_loose"]}}
        for s in arms["grace_codebook"]["steps"]
    ]
    grace_c2.set_threshold_mode("tight")

    # 4. wise_dual_memory
    wise_c2 = WISEAdapter(
        runner.d_model,
        bg_primary.mu_off,
        layer_idx=hook_layer,
        d_side=int(c2_cfg["wise_d_side"]),
        shard_density=float(c2_cfg["wise_shard_density"]),
        rho_cap=rho_cap,
        merge_mode=str(c2_cfg["wise_merge_mode"]),  # type: ignore[arg-type]
        seed=seed,
    )

    def _train_c2_wise(step_t: int) -> dict[str, float]:
        return run_wise_task(
            runner,
            wise_c2,
            c2_splits[f"t{step_t}_train"],
            c2_splits["off_dorm"],
            bg_primary,
            c2_cfg,
            train_gate=train_gate,
            shard_seed=seed * 100 + step_t * 23,
            seed=seed * 100 + step_t * 17,
        )

    arms["wise_dual_memory"], _ = _run_c2_twelve_task_arm(
        "wise_dual_memory",
        safe_eval=safe_eval,
        c2=c2,
        c2_splits=c2_splits,
        base_integrity=base_integrity,
        hook_layer=hook_layer,
        step_train_fn=_train_c2_wise,
        get_eval_handles_fn=lambda: (wise_c2, None, wise_c2.num_active_parameters()),
    )
    _gen_arm("wise_dual_memory", wise_c2, None)

    # 5. loreft_r4
    loreft_ctl = build_p4_loreft(runner, rank=int(c2_cfg["lora_rank"]), seed=seed)

    def _train_c2_loreft(step_t: int) -> dict[str, float]:
        return train_peft_task(
            runner,
            loreft_ctl,
            c2_splits[f"t{step_t}_train_pad"],
            c2_splits["off_dorm_pad"],
            steps=steps,
            batch_size=bs,
            off_batch_size=4,
            lr=float(c2_cfg["lr_loreft"]),
            lambda_off_kl=float(c2_cfg["lambda_off_kl"]),
            seed=seed * 100 + step_t * 17,
        )

    arms["loreft_r4"], _ = _run_or_take(
        "loreft_r4",
        safe_eval=safe_eval,
        c2=c2,
        c2_splits=c2_splits,
        base_integrity=base_integrity,
        hook_layer=hook_layer,
        step_train_fn=_train_c2_loreft,
        get_eval_handles_fn=lambda: (loreft_ctl.loreft, None, loreft_ctl.num_active_parameters()),
        strict_kl_guard=False,
    )
    _gen_arm("loreft_r4", loreft_ctl.loreft, None)

    # 6. continual_olora_qv (cumulative O-LoRA branching via on_task_complete!)
    with build_p4_olora(
        runner,
        rank=int(c2_cfg["lora_rank"]),
        alpha=float(c2_cfg["lora_alpha"]),
        lambda_orth=float(c2_cfg["lambda_olora_orth"]),
        seed=seed,
    ) as olora_ctl:

        def _train_c2_olora(step_t: int) -> dict[str, float]:
            tr_i = train_peft_task(
                runner,
                olora_ctl,
                c2_splits[f"t{step_t}_train_pad"],
                c2_splits["off_dorm_pad"],
                steps=steps,
                batch_size=bs,
                off_batch_size=4,
                lr=float(c2_cfg["lr_lora"]),
                lambda_off_kl=float(c2_cfg["lambda_off_kl"]),
                seed=seed * 100 + step_t * 17,
            )
            olora_ctl.on_task_complete()
            return tr_i

        arms["continual_olora_qv"], _ = _run_or_take(
            "continual_olora_qv",
            safe_eval=safe_eval,
            c2=c2,
            c2_splits=c2_splits,
            base_integrity=base_integrity,
            hook_layer=hook_layer,
            step_train_fn=_train_c2_olora,
            get_eval_handles_fn=lambda: (None, None, olora_ctl.num_active_parameters()),
            strict_kl_guard=False,
        )
        _gen_arm("continual_olora_qv", None, None)

    # 7. continual_lora_qv
    with build_p4_lora(
        runner,
        rank=int(c2_cfg["lora_rank"]),
        alpha=float(c2_cfg["lora_alpha"]),
        seed=seed,
    ) as lora_ctl:

        def _train_c2_lora(step_t: int) -> dict[str, float]:
            return train_peft_task(
                runner,
                lora_ctl,
                c2_splits[f"t{step_t}_train_pad"],
                c2_splits["off_dorm_pad"],
                steps=steps,
                batch_size=bs,
                off_batch_size=4,
                lr=float(c2_cfg["lr_lora"]),
                lambda_off_kl=float(c2_cfg["lambda_off_kl"]),
                seed=seed * 100 + step_t * 17,
            )

        arms["continual_lora_qv"], _ = _run_or_take(
            "continual_lora_qv",
            safe_eval=safe_eval,
            c2=c2,
            c2_splits=c2_splits,
            base_integrity=base_integrity,
            hook_layer=hook_layer,
            step_train_fn=_train_c2_lora,
            get_eval_handles_fn=lambda: (None, None, lora_ctl.num_active_parameters()),
            strict_kl_guard=False,
        )
        _gen_arm("continual_lora_qv", None, None)

    # 8. Stage-2 control (2): router-gated per-task LoReFT / LoRA behind the SAME hybrid router construction
    # and registration as ``dyn_sae_m256_hybrid``, trained with the same loop, loss, lr schedule and seeds.
    ctl = p4_controls(cfg)
    if bool(ctl["router_gated_peft"]):
        rp_rank = int(ctl["routed_peft_rank"])
        rtr_rlf = _build_hybrid_router(bg_primary, sae_primary, rcfg)
        _register_t0_anchors(rtr_rlf, c2_splits["t0_evo"], bg_primary, hook_layer)
        rlf_mod = RoutedPerTaskLoReFTGraft(rtr_rlf, layer_idx=hook_layer, rank=rp_rank, rho_cap=rho_cap)

        def _train_c2_rlf(step_t: int) -> dict[str, float]:
            t_idx = step_t - 1
            key = _register_task_key(rtr_rlf, c2_splits[f"t{step_t}_train"], hook_layer, bg_primary)
            rlf_mod.add_task_module(seed=seed * 100 + step_t * 47 + rp_rank)
            log = train_modular_single_task(
                runner, rlf_mod, t_idx, c2_splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(ctl["routed_lr_loreft"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
            )
            return {**log, **key}

        arm_rlf = f"routed_loreft_r{rp_rank}_hybrid"
        arms[arm_rlf], _ = _run_c2_twelve_task_arm(
            arm_rlf,
            safe_eval=safe_eval,
            c2=c2,
            c2_splits=c2_splits,
            base_integrity=base_integrity,
            hook_layer=hook_layer,
            step_train_fn=_train_c2_rlf,
            get_eval_handles_fn=lambda: (rlf_mod, rtr_rlf, rlf_mod.num_active_parameters()),
        )
        arms[arm_rlf]["source"] = "stage2_control_router_gated_peft"
        _gen_arm(arm_rlf, rlf_mod, None)

        rtr_rl = _build_hybrid_router(bg_primary, sae_primary, rcfg)
        _register_t0_anchors(rtr_rl, c2_splits["t0_evo"], bg_primary, hook_layer)
        arm_rl = f"routed_lora_r{rp_rank}_hybrid"
        with RoutedPerTaskTailLoRA(
            rtr_rl, runner, layer_idx=hook_layer, rank=rp_rank, alpha=float(ctl["routed_lora_alpha"])
        ) as rl_mod:

            def _train_c2_rl(step_t: int) -> dict[str, float]:
                t_idx = step_t - 1
                key = _register_task_key(rtr_rl, c2_splits[f"t{step_t}_train"], hook_layer, bg_primary)
                rl_mod.add_task_module(seed=seed * 100 + step_t * 53 + rp_rank)
                log = train_modular_single_task(
                    runner, rl_mod, t_idx, c2_splits[f"t{step_t}_train"], steps=steps, batch_size=bs, lr=float(ctl["routed_lr_lora"]), seed=seed * 100 + step_t * 17, train_gate=train_gate
                )
                return {**log, **key}

            arms[arm_rl], _ = _run_c2_twelve_task_arm(
                arm_rl,
                safe_eval=safe_eval,
                c2=c2,
                c2_splits=c2_splits,
                base_integrity=base_integrity,
                hook_layer=hook_layer,
                step_train_fn=_train_c2_rl,
                get_eval_handles_fn=lambda: (rl_mod, rtr_rl, rl_mod.num_active_parameters()),
            )
            arms[arm_rl]["source"] = "stage2_control_router_gated_peft"
            _gen_arm(arm_rl, rl_mod, None)

    if gen_queue:
        tg = time.perf_counter()
        _generate_queued(
            runner, gen_queue, gen_samples, gen_on_prompts, gen_off_prompts, max_new_tokens=max_new, batch_size=max(1, int(c2_cfg.get("gen_batch_size", 8)))
        )
        t_gen_tot += float(time.perf_counter() - tg)

    return {
        "suite": "C2",
        "seed": int(seed),
        "hook_layer": hook_layer,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_integrity": base_integrity,
        "arms": arms,
        "n16_scaling_probe": n16_probe_cache,
        "base_ungrafted": base_row,
        "token_decay_4tok_parity": {"dyn_sae_m256_hybrid": c2_sae_parity, "kv_free_r4_hybrid": c2_kv_parity},
        "generation_samples": {
            "seed": int(seed),
            "on_prompts": gen_on_prompts,
            "on_skills": gen_on_skills,
            "on_task_ids": gen_on_task_ids,
            "off_prompts": gen_off_prompts,
            "samples": gen_samples,
            "gen_wall_time_s": float(t_gen_tot),
            **({"base_texts_against_taken_run": base_texts} if base_texts is not None else {}),
        },
        "bf16_sanity_guard": safe_eval.snapshot_stats(),
        "wall_time_s": float(time.perf_counter() - t_seed),
    }


# ---------------------------------------------------------------------------
# Suite C3 Runner (Unfrozen Shared-Bank UFR vs RandSparse vs Dense)
# ---------------------------------------------------------------------------


def _compute_c3_mechanistic_grad_audit(
    runner: CachedTailRunner,
    smod: SharedBankPlasticityRouter,
    splits: dict[str, Any],
    *,
    batch_size: int = 12,
) -> dict[str, Any]:
    conduit = compute_shared_bank_conduit_stats(smod)
    smod.cap.leaky_ste_eps = 0.05
    w2_grads_live, jac_vecs_live, w2_grads_clean, jac_vecs_clean = [], [], [], []

    for t_i in range(6):
        pack = splits[f"t{t_i + 1}_train"]
        c_tr: CachedPrefixBatch = pack["cache"]
        n_b = min(int(batch_size), c_tr.batch_size)
        sub = c_tr.slice_batch(torch.arange(n_b, dtype=torch.long))
        pp_s, pv_s, tgt_s = pack["pp"][:n_b], pack["pv"][:n_b].float(), pack["tgt"][:n_b]

        smod.zero_grad(set_to_none=True)
        h_g, _, _ = smod.forward_detailed(sub.hidden_at_hook, sub.content_mask, leaky_ste_eps=0.05)
        lg = runner.forward_tail(h_g, sub, position_indices=pp_s).logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt_s.reshape(-1), reduction="none").reshape_as(tgt_s)
        ((ce * pv_s).sum() / pv_s.sum().clamp_min(1.0)).backward()
        assert smod.W1.grad is not None and smod.W2.grad is not None
        g1_l = (smod.W1.grad.detach() * smod.mask1.detach()).cpu().float()
        g2_l = (smod.W2.grad.detach() * smod.mask2.detach()).cpu().float()
        w2_grads_live.append(g2_l)
        jac_vecs_live.append(torch.cat([g1_l.reshape(-1), g2_l.reshape(-1)], dim=0))

        smod.zero_grad(set_to_none=True)
        with torch.no_grad():
            x_raw, any_g = smod.encode_inputs(sub.hidden_at_hook)
            x_clean = torch.zeros_like(x_raw)
            lo, hi = t_i * smod.in_per_task, (t_i + 1) * smod.in_per_task
            x_clean[..., lo:hi] = x_raw[..., lo:hi]
            if float(x_clean.abs().max().item()) < 1e-6:
                x_clean[..., lo:hi] = 0.5
            any_clean = torch.ones_like(any_g)
        f_out = smod.compute_router_outputs(x_clean)
        gated = smod.cap.apply_deadzone(f_out, leaky_ste_eps=0.05)
        v_tilde = torch.matmul(gated * smod.gamma_tilde * any_clean, smod.atom_bank.to(sub.hidden_at_hook.device))
        hn = torch.linalg.vector_norm(sub.hidden_at_hook.detach().float(), dim=-1, keepdim=True)
        dh = smod.cap.apply_radial_cap(v_tilde, hn) * sub.content_mask.float().unsqueeze(-1)
        h_clean = sub.hidden_at_hook + dh.to(dtype=sub.hidden_at_hook.dtype)
        lg_c = runner.forward_tail(h_clean, sub, position_indices=pp_s).logits.float()
        ce_c = F.cross_entropy(lg_c.reshape(-1, lg_c.shape[-1]), tgt_s.reshape(-1), reduction="none").reshape_as(tgt_s)
        ((ce_c * pv_s).sum() / pv_s.sum().clamp_min(1.0)).backward()
        assert smod.W1.grad is not None and smod.W2.grad is not None
        g1_c = (smod.W1.grad.detach() * smod.mask1.detach()).cpu().float()
        g2_c = (smod.W2.grad.detach() * smod.mask2.detach()).cpu().float()
        w2_grads_clean.append(g2_c)
        jac_vecs_clean.append(torch.cat([g1_c.reshape(-1), g2_c.reshape(-1)], dim=0))

    smod.cap.leaky_ste_eps = 0.0
    smod.zero_grad(set_to_none=True)
    ov_live = compute_shared_bank_w2_grad_overlap(w2_grads_live)
    ov_clean = compute_shared_bank_w2_grad_overlap(w2_grads_clean)

    def _mean_pair_cos(vecs: Sequence[torch.Tensor]) -> float:
        cs = []
        for i in range(len(vecs)):
            ni = float(vecs[i].norm().item())
            for j in range(i + 1, len(vecs)):
                nj = float(vecs[j].norm().item())
                cs.append(abs(float(torch.dot(vecs[i], vecs[j]).item())) / (ni * nj) if (ni > 1e-12 and nj > 1e-12) else 0.0)
        return float(sum(cs) / max(1, len(cs)))

    return {
        "conduit_stats": conduit,
        "live_w2_support_overlap": float(ov_live["mean_w2_support_overlap"]),
        "live_w2_grad_abs_cosine": float(ov_live["mean_w2_grad_abs_cosine"]),
        "live_jacobian_abs_cosine": _mean_pair_cos(jac_vecs_live),
        # AUDIT F1: the clean branch zeroes every input block except task t and forces any_clean=1, so
        # its W2 support overlap is fixed by topology + seed (mask2 & block-t fan-in); it is a
        # STRUCTURAL INVARIANT of the masks, never a data measurement, and is not scored by P4-H4.
        "structural_mask_overlap_invariant": float(ov_clean["mean_w2_support_overlap"]),
        "clean_w2_grad_abs_cosine": float(ov_clean["mean_w2_grad_abs_cosine"]),
        "clean_jacobian_abs_cosine": _mean_pair_cos(jac_vecs_clean),
    }


def run_suite_c3_seed(
    seed: int,
    cfg: dict[str, Any],
    runner: CachedTailRunner,
    safe_eval: SafeTailEvaluator,
    c3: SuiteC3Stream,
    splits: dict[str, Any],
    bg_primary: LayerBackgroundStats,
    recruited_atoms_primary: list[dict[int, torch.Tensor]],
    base_integrity: dict[str, float],
    base_step0_cache: dict[str, Any],
    *,
    c1_runs_dir: Path | None = None,
    c1_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t_seed = time.perf_counter()
    _reset_safe_eval(safe_eval)
    hook_layer = int(cfg["model"]["hook_layer"])
    c3_cfg = cfg["suite_c3"]
    rcfg = cfg["routing"]
    steps = int(c3_cfg["steps_per_task"])
    bs = int(c3_cfg["batch_size"])
    task_ids = [t.task_id for t in c3.tasks]

    lda_fisher = apply_routing_rules(ShrinkageLDAGate(
        bg_primary,
        metric="fisher_dot",
        std_margin=float(rcfg["std_margin"]),
        pos_blend=float(rcfg["pos_blend"]),
        beta_soft=float(rcfg["beta_soft"]),
        t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
    ), rcfg)
    _register_t0_anchors(lda_fisher, splits["t0_evo"], bg_primary, hook_layer)
    t0_key_specs = [
        (lda_fisher.t0_keys[i].detach().clone(), float(lda_fisher.t0_taus[i].item()), float(lda_fisher.t0_scales[i].item()))
        for i in range(int(lda_fisher.t0_keys.shape[0]))
    ]
    task_key_specs: list[tuple[torch.Tensor, float, float]] = []
    for step_t in range(1, 7):
        lda_fisher.register_task(_gather_pred_h(splits[f"t{step_t}_train"], hook_layer), bg_primary)
        task_key_specs.append(
            (
                lda_fisher.task_keys[step_t - 1].detach().clone(),
                float(lda_fisher.task_taus[step_t - 1].item()),
                float(lda_fisher.task_scales[step_t - 1].item()),
            )
        )

    # Populate optional low-rho UFR anchor strictly from fresh post-audit Suite C1 JSON
    # (NEVER reads stale pre-fix outputs/paper3/p3_suite_b_*/runs/seed_*.json!)
    p3_low_rho_anchors: dict[str, Any] = {}
    c1_anchor_data: dict[str, Any] | None = c1_run
    if c1_anchor_data is None and c1_runs_dir is not None:
        c1_path = c1_runs_dir / f"c1_seed_{int(seed)}.json"
        if c1_path.exists():
            with open(c1_path, "r", encoding="utf-8") as f:
                c1_anchor_data = json.load(f)
    if (
        isinstance(c1_anchor_data, dict)
        and isinstance(c1_anchor_data.get("arms"), dict)
        and isinstance(c1_anchor_data["arms"].get("p3_ufr_adam"), dict)
        and isinstance(c1_anchor_data["arms"]["p3_ufr_adam"].get("summary"), dict)
    ):
        p3_low_rho_anchors["p3_ufr_adam"] = dict(c1_anchor_data["arms"]["p3_ufr_adam"]["summary"])

    c3_specs: list[tuple[str, str, float, str, float]] = [
        ("shared_ufr_adam", "ufr", 0.0, "adam", float(c3_cfg["lr_adam"])),
        ("shared_ufr_bridge5_adam", "ufr", float(c3_cfg["bridge_frac_ablation"]), "adam", float(c3_cfg["lr_adam"])),
        ("shared_randsparse_adam", "randsparse", 0.0, "adam", float(c3_cfg["lr_adam"])),
        ("shared_dense_adam", "dense", 0.0, "adam", float(c3_cfg["lr_adam"])),
        ("shared_ufr_momsgd", "ufr", 0.0, "sgd", float(c3_cfg["lr_sgd"])),
        ("shared_randsparse_momsgd", "randsparse", 0.0, "sgd", float(c3_cfg["lr_sgd"])),
        ("shared_dense_momsgd", "dense", 0.0, "sgd", float(c3_cfg["lr_sgd"])),
    ]
    # Stage-2 control (7): learning-rate sweep for every topology and optimizer. Sweep arms are named
    # ``shared_{topo}_{adam|momsgd}_lr{lr}``; a sweep point equal to the registered lr is not retrained
    # (the registered arm is that point). Everything except the lr is identical to the registered arm.
    lr_sweep = dict(p4_controls(cfg).get("c3_lr_sweep") or {})
    reg_lr = {"adam": float(c3_cfg["lr_adam"]), "sgd": float(c3_cfg["lr_sgd"])}
    for opt_kind_sw, lrs in sorted(lr_sweep.items()):
        if opt_kind_sw not in ("adam", "sgd"):
            raise ValueError(f"controls.c3_lr_sweep keys must be 'adam' or 'sgd', got {opt_kind_sw!r}.")
        opt_tag = "adam" if opt_kind_sw == "adam" else "momsgd"
        for lr_sw in [float(x) for x in lrs]:
            if math.isclose(lr_sw, reg_lr[opt_kind_sw], rel_tol=1e-9):
                continue
            for topo_sw in ("ufr", "randsparse", "dense"):
                c3_specs.append((f"shared_{topo_sw}_{opt_tag}_{_lr_tag(lr_sw)}", topo_sw, 0.0, opt_kind_sw, lr_sw))

    arms: dict[str, Any] = {}
    for arm_name, topo, br_frac, opt_kind, lr_v in c3_specs:
        common_kw = dict(
            n_tasks=int(c3_cfg["n_tasks"]),
            in_per_task=int(c3_cfg["in_per_task"]),
            hid_per_task=int(c3_cfg["hid_per_task"]),
            atoms_per_task=int(c3_cfg["atoms_per_task"]),
            rho_cap=float(c3_cfg["rho_cap"]),
            tau_gate=float(c3_cfg["tau_gate"]),
            delta_dz=float(c3_cfg["delta_dz"]),
            input_scale=float(c3_cfg["input_scale"]),
            t0_anchor_gamma=float(rcfg["t0_anchor_gamma"]),
            seed=seed,
        )
        if topo == "ufr":
            smod: SharedBankPlasticityRouter = SharedBankUFR(bg_primary, bridge_frac=br_frac, **common_kw)
        elif topo == "randsparse":
            smod = SharedBankRandomSparse(bg_primary, **common_kw)
        else:
            smod = SharedBankDense(bg_primary, **common_kw)
        smod.register_t0_keys(t0_key_specs)

        def _train_c3(step_t: int, _m=smod, _ok=opt_kind, _lr=lr_v) -> dict[str, float]:
            t_idx = step_t - 1
            k_v, tau_v, sc_v = task_key_specs[t_idx]
            tr_pack = splits[f"t{step_t}_train"]
            h_tr_valid = tr_pack["h_layers"][hook_layer][tr_pack["cache"].content_mask]
            _m.populate_task_slot(t_idx, k_v, tau_v, sc_v, h_tr_valid, recruited_atoms_primary[t_idx][64])
            return train_shared_bank_task(
                runner,
                _m,
                tr_pack,
                splits["off_dorm"],
                optimizer_kind=_ok,
                steps=steps,
                batch_size=bs,
                lr=_lr,
                momentum=float(c3_cfg["sgd_momentum"]),
                lambda_dorm=float(c3_cfg["lambda_dorm"]),
                tau_margin=float(c3_cfg["tau_margin"]),
                leaky_ste_eps=float(c3_cfg["leaky_ste_eps"]),
                seed=seed * 100 + step_t * 17,
            )

        def _extras_c3(_summ: dict[str, Any], _m=smod) -> dict[str, Any]:
            return {"mechanistic": _compute_c3_mechanistic_grad_audit(runner, _m, splits, batch_size=bs)}

        res = run_six_task_continual_arm(
            arm_name,
            safe_eval=safe_eval,
            task_ids=task_ids,
            splits=splits,
            base_integrity=base_integrity,
            base_step0_cache=base_step0_cache,
            step_train_fn=_train_c3,
            get_eval_handles_fn=lambda _m=smod: (_m, None, _m.num_active_parameters()),
            compute_step6_extras_fn=_extras_c3,
            strict_kl_guard=False,
        )
        mech = res["extras"]["mechanistic"]
        res["summary"]["structural_mask_overlap_invariant"] = mech["structural_mask_overlap_invariant"]
        res["summary"]["live_w2_support_overlap"] = mech["live_w2_support_overlap"]
        res["summary"]["live_jacobian_abs_cosine"] = mech["live_jacobian_abs_cosine"]
        res["summary"]["clean_jacobian_abs_cosine"] = mech["clean_jacobian_abs_cosine"]
        res["summary"]["empirical_cross_conduit_frac"] = mech["conduit_stats"]["empirical_cross_conduit_frac"]
        res["summary"]["empirical_q_out"] = mech["conduit_stats"]["empirical_q_out"]
        res["summary"]["empirical_bridge_frac"] = mech["conduit_stats"]["empirical_bridge_frac"]
        res["summary"]["topology"] = topo
        res["summary"]["optimizer"] = opt_kind
        res["summary"]["lr"] = float(lr_v)
        res["summary"]["bridge_frac"] = float(br_frac)
        arms[arm_name] = res

    return {
        "suite": "C3",
        "seed": int(seed),
        "hook_layer": hook_layer,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_integrity": base_integrity,
        "p3_low_rho_anchors": p3_low_rho_anchors,
        "base_ungrafted": _base_ungrafted_row([splits[f"t{i}_test"] for i in range(1, 7)]),
        "arms": arms,
        "bf16_sanity_guard": safe_eval.snapshot_stats(),
        "wall_time_s": float(time.perf_counter() - t_seed),
    }


# ---------------------------------------------------------------------------
# Unified Cross-Family Blind Generation Auditor (Pythia-160M + GPT-2)
# ---------------------------------------------------------------------------


def _blind_audit_fingerprint(suite_tag: str, seeds: Sequence[int], runs_dir: Path) -> str:
    """Hash of the seed files (fingerprints and write times) that a blind audit of ``seeds`` is computed from."""
    seed_ids = [
        [int(s), _upstream_id(_read_json_or_none(runs_dir / f"{suite_tag.lower()}_seed_{int(s)}.json"))] for s in seeds
    ]
    return hashlib.sha256(
        json.dumps({"schema": _REGISTERED_SCHEMA, "suite": suite_tag, "seeds": seed_ids}, sort_keys=True).encode("utf-8")
    ).hexdigest()


def blind_audit_status(suite_tag: str, seeds: Sequence[int], runs_dir: Path) -> str:
    """``seed_json_status`` of the stored blind audit of one suite: ``"current"`` only for exactly these seed files."""
    return seed_json_status(
        runs_dir / f"{suite_tag.lower()}_blind_audit.json", _blind_audit_fingerprint(suite_tag, seeds, runs_dir)
    )


def run_blind_generation_audit_suite(
    suite_tag: str,
    seeds: Sequence[int],
    suite_a: SuiteADataset,
    *,
    runs_dir: Path,
    num_threads: int = 6,
    resume: bool = True,
    local_files_only: bool = True,
) -> dict[str, Any]:
    out_path = runs_dir / f"{suite_tag.lower()}_blind_audit.json"
    # AUDIT F7: the cached audit is only valid for the exact per-seed generation files it was computed
    # from (their fingerprints + write timestamps), so re-running ONE seed invalidates it.
    audit_fp = _blind_audit_fingerprint(suite_tag, seeds, runs_dir)
    if resume and out_path.exists():
        if blind_audit_status(suite_tag, seeds, runs_dir) == "current":
            with open(out_path, "r", encoding="utf-8") as f:
                return json.load(f)
        print(f"[{suite_tag}] blind audit cache is stale or unfingerprinted; recomputing.", flush=True)

    t0 = time.perf_counter()
    evaluator = BlindCrossFamilyEvaluator(
        local_files_only=local_files_only, dtype=torch.bfloat16, num_threads=num_threads
    )
    by_seed: dict[str, Any] = {}
    for seed in seeds:
        run_p = runs_dir / f"{suite_tag.lower()}_seed_{int(seed)}.json"
        with open(run_p, "r", encoding="utf-8") as f:
            sr = json.load(f)
        by_seed[str(int(seed))] = evaluator.evaluate_generations(sr["generation_samples"], suite_a, seed=int(seed))

    agg: dict[str, dict[str, dict[str, Any]]] = {}
    aud_keys = ("pythia_160m", "gpt2")
    metrics = (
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
    )
    sample_arms = list(by_seed[str(int(seeds[0]))]["auditors"]["pythia_160m"]["arms"].keys())
    for ak in aud_keys:
        agg[ak] = {}
        for arm in sample_arms:
            agg[ak][arm] = {
                m: summarize_seeds([float(by_seed[str(int(s))]["auditors"][ak]["arms"][arm][m]) for s in seeds])
                for m in metrics
            }

    # Stage-2 control (6): per-window target-concept z-score (and lift over base) for every arm, when the
    # per-seed generation records carried ``persistence_windows``. A window missing on any seed is reported None.
    persistence_agg: dict[str, Any] = {}
    for ak in aud_keys:
        for arm in sample_arms:
            per_seed = [by_seed[str(int(s))]["auditors"][ak]["arms"][arm].get("persistence_target_zscore_by_window") for s in seeds]
            per_seed_l = [by_seed[str(int(s))]["auditors"][ak]["arms"][arm].get("persistence_z_lift_vs_base_by_window") for s in seeds]
            if not all(isinstance(x, list) for x in per_seed):
                continue
            n_w = min(len(x) for x in per_seed)
            rows = []
            for j in range(n_w):
                zj = [x[j] for x in per_seed]
                lj = [x[j] if isinstance(x, list) and j < len(x) else None for x in per_seed_l]
                rows.append(
                    {
                        "window": j,
                        "target_zscore": summarize_seeds([float(v) for v in zj]) if all(v is not None for v in zj) else None,
                        "z_lift_vs_base": summarize_seeds([float(v) for v in lj]) if all(v is not None for v in lj) else None,
                    }
                )
            persistence_agg.setdefault(ak, {})[arm] = rows
    first_rec = _read_json_or_none(runs_dir / f"{suite_tag.lower()}_seed_{int(seeds[0])}.json") or {}
    pw_meta = (first_rec.get("generation_samples") or {}).get("persistence_windows")
    if persistence_agg and isinstance(pw_meta, dict):
        persistence_agg["window_edges"] = pw_meta.get("edges")
        persistence_agg["s0"] = pw_meta.get("s0")
        persistence_agg["offset_convention"] = pw_meta.get("offset_convention")

    getattr(evaluator, "close", lambda: None)()  # releases the auditor models

    payload = {
        "suite": suite_tag,
        "seeds": [int(s) for s in seeds],
        "fluency_pass_rule": BLIND_FLUENCY_PASS_RULE,
        "persistence_aggregated": persistence_agg,
        "fingerprint": {"sha256": audit_fp, "schema": _REGISTERED_SCHEMA},
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "by_seed": by_seed,
        "aggregated": agg,
        "wall_time_s": float(time.perf_counter() - t0),
    }
    atomic_write_json(out_path, payload)
    return payload


# ---------------------------------------------------------------------------
# SINGLE IDENTICAL Pre-Registered Hypothesis Scorer (P4-H1..P4-H5) — LG-13!
# ---------------------------------------------------------------------------


def _extract_seed_vals(runs: Sequence[dict[str, Any]], arm: str, key: str) -> list[float]:
    return [float(r["arms"][arm]["summary"][key]) for r in runs]


# Residual-stream widths used ONLY to back-fill the analytic null for pre-F3 seed JSONs that did not
# log ``rank`` / ``d_model`` per audit row (new runs log both and never use this table).
_KNOWN_D_MODEL: dict[str, int] = {"google/gemma-3-1b-pt": 1152, "google/gemma-2-2b": 2304}


def _audit_row_excess(
    audit_by_m_row: dict[str, Any], m_key: str, kind: str, d_model_fallback: int | None
) -> float | None:
    """Excess of the raw cos / sin2 over the exact analytic isotropic random-direction null (AUDIT F3).

    ``kind`` is ``"cos"`` or ``"sin2"``. Uses the logged excess when present; otherwise back-fills the null
    from ``rank ~= m`` and the model width. Returns ``None`` when the null cannot be determined (the caller
    must then treat the excess criterion as NOT met rather than assume it).
    """
    key = "excess_cos_over_null" if kind == "cos" else "excess_sin2_over_null"
    if key in audit_by_m_row:
        return float(audit_by_m_row[key])
    if d_model_fallback is None:
        return None
    null_cos, null_sin2 = analytic_isotropic_null(int(m_key), int(d_model_fallback))
    if kind == "cos":
        return float(audit_by_m_row["cos_psi"]) - null_cos
    return float(audit_by_m_row["sin2_psi"]) - null_sin2


def _audit_row_null(audit_by_m_row: dict[str, Any], m_key: str, kind: str, d_model_fallback: int | None) -> float | None:
    """Analytic isotropic null for a cos / sin2 audit row (logged value, else back-filled from ``m`` and width)."""
    key = "null_cos" if kind == "cos" else "null_sin2"
    if key in audit_by_m_row:
        return float(audit_by_m_row[key])
    if d_model_fallback is None:
        return None
    null_cos, null_sin2 = analytic_isotropic_null(int(m_key), int(d_model_fallback))
    return null_cos if kind == "cos" else null_sin2


def _empirical_null_row(audit: dict[str, Any], m_key: str) -> dict[str, Any] | None:
    """Same-norm random-direction empirical-null ``by_m`` row, when the audit carries one (control 8)."""
    nul = audit.get("empirical_random_direction_null")
    if not isinstance(nul, dict):
        return None
    row = (nul.get("by_m") or {}).get(str(m_key))
    return row if isinstance(row, dict) else None


def _summ_or_none(xs: Sequence[float | None]) -> dict[str, Any] | None:
    return summarize_seeds([float(x) for x in xs]) if (xs and all(x is not None for x in xs)) else None


def _mean_or_none(xs: Sequence[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    return float(np.mean(vals)) if (vals and len(vals) == len(xs)) else None


def _blind_avg_across_auditors(
    blind_dict: dict[str, Any],
    seeds: Sequence[int],
    arm: str,
    metric: str,
    auditor_keys: Sequence[str] = ("pythia_160m", "gpt2"),
) -> list[float]:
    """Average a blind-generation metric across BOTH Pythia-160M and GPT-2 per seed."""
    by_seed = blind_dict["by_seed"]
    out: list[float] = []
    for s in seeds:
        auds = by_seed[str(int(s))]["auditors"]
        vals = [float(auds[ak]["arms"][arm][metric]) for ak in auditor_keys if ak in auds and arm in auds[ak]["arms"]]
        if not vals:
            raise KeyError(f"Blind audit missing arm={arm!r} metric={metric!r} for seed={s} across {auditor_keys}")
        out.append(float(sum(vals) / len(vals)))
    return out


def _paired_unless_seed_free(values_a: Sequence[float], values_b: Sequence[float], *, n_resamples: int) -> dict[str, Any]:
    """``full_paired_comparison``, without p values and intervals if every seed returns the same two values.

    Router recall and pair collision depend on the router and the prompts and on no training seed. Repeating one
    number is one observation, for which a test over seeds and an interval of width zero have no meaning.
    """
    out = full_paired_comparison(values_a, values_b, n_resamples=n_resamples)
    if len(values_a) > 1 and len(set(values_a)) == 1 and len(set(values_b)) == 1:
        for block in ("sign_flip", "wilcoxon"):
            out[block].update({k: None for k in out[block] if k.startswith("p_")})
        for block in ("ci95_paired_t", "bootstrap_95ci"):
            out[block].update(ci_low=None, ci_high=None)
        out["independent_observations"] = 1
        out["note"] = "the measure does not depend on the training seed; the seeds repeat one observation"
    return out


def _paired_over_tasks(runs: Sequence[dict[str, Any]], arm_a: str, arm_b: str, key: str, *, n_resamples: int) -> dict[str, Any] | None:
    """Paired comparison over the tasks of the first seed, for a measure that is stored per task; ``None`` where it is not."""
    a, b = ((runs[0]["arms"].get(arm) or {}).get("summary", {}).get(key) for arm in (arm_a, arm_b))
    return full_paired_comparison(a, b, n_resamples=n_resamples) if a and b and len(a) == len(b) else None


def score_pre_registered_hypotheses(
    seeds: Sequence[int],
    c1_runs: Sequence[dict[str, Any]],
    c2_runs: Sequence[dict[str, Any]],
    c3_runs: Sequence[dict[str, Any]],
    c1_blind: dict[str, Any],
    c2_blind: dict[str, Any],
    *,
    kv_r4_arm: str | None = None,
    control_sae_names: Sequence[str] = (),
    n_boot: int = 10000,
    d_model: int | None = None,
    majority: int | None = None,
) -> dict[str, Any]:
    """Identical, honest pre-registered scoring for P4-H1..P4-H4 (+ P4-H5 on cross-SAE models).

    Guarantees across Gemma-3-1B and Gemma-2-2B:
      1. Averages BOTH ``pythia_160m`` AND ``gpt2`` per seed for ``P4-H2`` and ``P4-H3``.
      2. Uses true forgetting magnitude ``max(0.0, -bwt)`` per seed (positive BWT -> 0.0
         forgetting; no sign-cancellation across seeds).
      3. Dynamic ``len(seeds)`` win thresholds (no hardcoded ``== 5`` or ``>= 4``).
      4. Identical pass/kill criteria and verdict strings (``PASS (GO)`` / ``PARTIAL`` / ``FAIL (NO-GO)``).

    ``majority`` replaces the seeds that a majority clause asks for; the scored rule leaves it out.
    """
    n_s = len(seeds)
    if n_s == 0:
        raise ValueError("score_pre_registered_hypotheses requires at least one seed.")
    all_s, maj_s, half_plus_1, two_fail = _seed_thresholds(n_s)
    maj_s = maj_s if majority is None else int(majority)

    if kv_r4_arm is None:
        kv_r4_arm = str(c1_runs[0].get("kv_r4_arm", f"kv_free_r4_l{c1_runs[0].get('hook_layer', 17)}"))

    # ---- P4-H1 (Suite C1 Plasticity-Collateral Frontier) ----
    m16_cur = _extract_seed_vals(c1_runs, "dyn_sae_m16", "avg_current_top1_t1_t6")
    m64_cur = _extract_seed_vals(c1_runs, "dyn_sae_m64", "avg_current_top1_t1_t6")
    m256_cur = _extract_seed_vals(c1_runs, "dyn_sae_m256", "avg_current_top1_t1_t6")
    m256_fin = _extract_seed_vals(c1_runs, "dyn_sae_m256", "final_avg_top1_t1_t6")
    m256_bwt = _extract_seed_vals(c1_runs, "dyn_sae_m256", "final_bwt_top1_t0_t5")
    m256_fgt = [_forgetting_mag(x) for x in m256_bwt]
    m256_fkl = _extract_seed_vals(c1_runs, "dyn_sae_m256", "final_forget_kl_t0_t5")
    m256_wkl = _extract_seed_vals(c1_runs, "dyn_sae_m256", "t6_wiki_kl")
    m256_ppl = _extract_seed_vals(c1_runs, "dyn_sae_m256", "max_wiki_ppl_ratio")
    m256_intd = _extract_seed_vals(c1_runs, "dyn_sae_m256", "t6_integrity_delta_vs_base")
    l1_cur = _extract_seed_vals(c1_runs, "l1_radius_only_k8_rho100", "avg_current_top1_t1_t6")

    loreft_fin = _extract_seed_vals(c1_runs, "p3_loreft_r4", "final_avg_top1_t1_t6")
    olora_fin = _extract_seed_vals(c1_runs, "p3_continual_olora_qv", "final_avg_top1_t1_t6")
    lora_fin = _extract_seed_vals(c1_runs, "p3_continual_lora_qv", "final_avg_top1_t1_t6")
    loreft_fkl = _extract_seed_vals(c1_runs, "p3_loreft_r4", "final_forget_kl_t0_t5")
    olora_fkl = _extract_seed_vals(c1_runs, "p3_continual_olora_qv", "final_forget_kl_t0_t5")
    lora_fkl = _extract_seed_vals(c1_runs, "p3_continual_lora_qv", "final_forget_kl_t0_t5")

    mono_wins = sum(1 for a, b, c in zip(m16_cur, m64_cur, m256_cur) if a < b < c)
    h1_c1 = mono_wins == all_s
    h1_vs_loreft = full_paired_comparison(m256_fin, loreft_fin, n_resamples=n_boot)
    h1_vs_olora = full_paired_comparison(m256_fin, olora_fin, n_resamples=n_boot)
    h1_vs_lora = full_paired_comparison(m256_fin, lora_fin, n_resamples=n_boot)
    h1_c2 = (
        float(np.mean(m256_cur)) >= 0.70
        and float(np.mean(m256_fin)) >= 0.70
        and h1_vs_loreft["sign_flip"]["diff_mean"] >= 0.15
        and int(h1_vs_loreft["sign_flip"]["wins_a_gt_b"]) == all_s
        and h1_vs_olora["sign_flip"]["diff_mean"] >= 0.15
        and int(h1_vs_olora["sign_flip"]["wins_a_gt_b"]) == all_s
        and h1_vs_lora["sign_flip"]["diff_mean"] >= 0.15
        and int(h1_vs_lora["sign_flip"]["wins_a_gt_b"]) == all_s
    )
    fkl_10x_wins = sum(
        1
        for mf, lf, of, rf in zip(m256_fkl, loreft_fkl, olora_fkl, lora_fkl)
        if (lf / max(1e-9, mf) >= 10.0 and of / max(1e-9, mf) >= 10.0 and rf / max(1e-9, mf) >= 10.0)
    )
    h1_c3 = (
        float(np.mean(m256_fgt)) <= 0.020
        and float(np.mean(m256_fkl)) <= 0.10
        and fkl_10x_wins == all_s
        and float(np.mean(m256_wkl)) <= 0.005
        and float(np.mean(m256_ppl)) <= 1.02
        and float(np.mean(m256_intd)) >= -0.031
    )
    l1_below_40_wins = sum(1 for x in l1_cur if x < 0.40)
    h1_c4 = l1_below_40_wins == all_s
    h1_kill = (
        float(np.mean(m256_fin)) < 0.70
        or int(h1_vs_lora["sign_flip"]["wins_a_gt_b"]) < maj_s
        or int(h1_vs_olora["sign_flip"]["wins_a_gt_b"]) < maj_s
        or float(np.mean(m256_wkl)) > 0.01
        or float(np.mean(m256_ppl)) > 1.05
        or float(np.mean(m256_fkl)) > 0.25
        or float(np.mean(l1_cur)) > 0.55
    )
    h1_verdict = "FAIL (NO-GO)" if h1_kill else ("PASS (GO)" if (h1_c1 and h1_c2 and h1_c3 and h1_c4) else "PARTIAL")

    # ---- P4-H2 (SAE Dark-Matter Duality & Token-Decay Cure, BOTH auditors averaged!) ----
    kv_cur = _extract_seed_vals(c1_runs, kv_r4_arm, "avg_current_top1_t1_t6")
    kv_cos256 = [float(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"]["cos_psi"]) for r in c1_runs]
    kv_def256 = [float(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"]["proj_norm_deficit"]) for r in c1_runs]
    kv_sin256 = [float(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"]["sin_psi"]) for r in c1_runs]
    kv_sin2_256 = [float(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"]["sin2_psi"]) for r in c1_runs]
    # AUDIT F3: raw cos / sin2 against a rank-m subspace are near chance (null cos = sqrt(m/d), null
    # sin2 = 1 - m/d); score and report the EXCESS over that analytic isotropic null as well.
    kv_sin2_exc_256 = [
        _audit_row_excess(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"], "256", "sin2", d_model) for r in c1_runs
    ]
    kv_cos_exc_256 = [
        _audit_row_excess(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"], "256", "cos", d_model) for r in c1_runs
    ]
    kv_sin2_exc_mean = _mean_or_none(kv_sin2_exc_256)
    kv_cos_exc_mean = _mean_or_none(kv_cos_exc_256)
    kv_cos_null_256 = [
        _audit_row_null(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"], "256", "cos", d_model) for r in c1_runs
    ]
    kv_sin2_null_256 = [
        _audit_row_null(r["dark_matter_audits"][kv_r4_arm]["by_m"]["256"], "256", "sin2", d_model) for r in c1_runs
    ]
    kv_emp_rows = [_empirical_null_row(r["dark_matter_audits"][kv_r4_arm], "256") for r in c1_runs]
    kv_emp_ok = all(x is not None for x in kv_emp_rows)
    kv_dm_fac = [float(r["dark_matter_audits"][kv_r4_arm]["engels_dm_ratio_factor"]) for r in c1_runs]
    # lift_normalized_edit_norm is None whenever an arm's mean test lift <= 0 (negative-lift arm).
    # Such seeds are NON-wins and are excluded from the saving-fraction summary (never float(None)!).
    kv_lnorm = [_safe_pos_finite(r["dark_matter_audits"][kv_r4_arm].get("lift_normalized_edit_norm")) for r in c1_runs]
    sae_lnorm = [_safe_pos_finite(r["dark_matter_audits"]["dyn_sae_m256"].get("lift_normalized_edit_norm")) for r in c1_runs]
    norm_saving_per_seed: list[float | None] = [
        (1.0 - (k / s)) if (k is not None and s is not None) else None for k, s in zip(kv_lnorm, sae_lnorm)
    ]
    norm_saving_fracs = [x for x in norm_saving_per_seed if x is not None and math.isfinite(x)]
    norm_save_wins = sum(1 for x in norm_saving_per_seed if x is not None and math.isfinite(x) and x >= 0.20)
    engels_wins = sum(1 for x in kv_dm_fac if x >= 1.8)

    h2_c1 = (
        float(np.mean(kv_cur)) >= max(0.78, float(np.mean(m256_cur)) - 0.005)
        and norm_save_wins >= maj_s
        and float(np.mean(kv_def256)) >= 0.35
        and float(np.mean(kv_sin2_256)) >= 0.58
        and (kv_sin2_exc_mean is not None and kv_sin2_exc_mean > 0.0)
        and engels_wins == all_s
    )

    sae_rep3 = _blind_avg_across_auditors(c1_blind, seeds, "dyn_sae_m256", "rep3_on")
    kv_rep3 = _blind_avg_across_auditors(c1_blind, seeds, kv_r4_arm, "rep3_on")
    kv_dec_rep3 = _blind_avg_across_auditors(c1_blind, seeds, "kv_free_r4_decay", "rep3_on")
    base_rep3 = _blind_avg_across_auditors(c1_blind, seeds, "base", "rep3_on")
    sae_flu = _blind_avg_across_auditors(c1_blind, seeds, "dyn_sae_m256", "blind_fluency_pass_rate")
    kv_flu = _blind_avg_across_auditors(c1_blind, seeds, kv_r4_arm, "blind_fluency_pass_rate")
    kv_dec_col = _blind_avg_across_auditors(c1_blind, seeds, "kv_free_r4_decay", "collapse_rate_on")
    kv_dec_drop = [abs(float(r["token_decay_4tok_parity"][kv_r4_arm]["final_top1_diff"])) for r in c1_runs]

    sae_beats_kv_flu_wins = sum(1 for sr, kr, sf, kf in zip(sae_rep3, kv_rep3, sae_flu, kv_flu) if (sr < kr and sf >= kf))
    h2_c2 = sae_beats_kv_flu_wins >= maj_s
    # Registered: decay cuts rep3 by >= 15% or to within +0.03 of the base. A seed on which it does not lower rep3 is
    # no win under either limit (deviation D10).
    decay_cure_wins = sum(
        1
        for kr, dr, br, col in zip(kv_rep3, kv_dec_rep3, base_rep3, kv_dec_col)
        if (col == 0.0 and dr < kr and ((kr - dr) / max(1e-9, kr) >= 0.15 or dr <= br + 0.03))
    )
    # AUDIT F5: the 4-token Top-1 parity (max(kv_dec_drop) ~ 0) holds BY CONSTRUCTION of s0=3 (decay is
    # exactly 1.0 for offsets <= 3 and the only decayed position is never scored), so it cannot fail and
    # is reported as a ``structural_window_parity_check``, NOT used as an empirical pass or kill criterion.
    # The empirical content of c3 is the blind-generation fluency cure on the decayed arm.
    h2_c3 = decay_cure_wins >= maj_s
    kv_beats_sae_both_wins = sum(1 for sr, kr, sf, kf in zip(sae_rep3, kv_rep3, sae_flu, kv_flu) if (kr < sr and kf > sf))
    h2_kill = (
        float(np.mean(kv_sin2_256)) < 0.20
        or kv_beats_sae_both_wins >= maj_s
        or float(np.mean(kv_dec_rep3)) >= float(np.mean(kv_rep3))
    )
    h2_verdict = "FAIL (NO-GO)" if h2_kill else ("PASS (GO)" if (h2_c1 and h2_c2 and h2_c3) else "PARTIAL")

    # ---- P4-H3 (Suite C2 12-Task Adversarial Stress, BOTH auditors averaged!) ----
    c2_hyb_fin = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "final_avg_top1_t1_t12")
    c2_hyb_bwt = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "final_bwt_top1_t1_t11")
    c2_hyb_fgt = [_forgetting_mag(x) for x in c2_hyb_bwt]
    c2_hyb_fkl = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "final_forget_kl_t1_t11")
    c2_hyb_para = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "para_top1")
    c2_hyb_prec = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "para_route_recall")
    c2_hyb_pcol = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "para_pair_collision")
    c2_hyb_nmkl = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "near_miss_kl")
    c2_hyb_wkl = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "t12_wiki_kl")
    c2_hyb_ppl = _extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", "max_wiki_ppl_ratio")

    c2_wise_fin = _extract_seed_vals(c2_runs, "wise_dual_memory", "final_avg_top1_t1_t12")
    c2_lor_fin = _extract_seed_vals(c2_runs, "loreft_r4", "final_avg_top1_t1_t12")
    c2_olo_fin = _extract_seed_vals(c2_runs, "continual_olora_qv", "final_avg_top1_t1_t12")
    c2_lora_fin = _extract_seed_vals(c2_runs, "continual_lora_qv", "final_avg_top1_t1_t12")

    c2_grace_para = _extract_seed_vals(c2_runs, "grace_codebook", "para_top1")
    c2_grace_prec = _extract_seed_vals(c2_runs, "grace_codebook", "para_route_recall")
    c2_grace_nmkl = _extract_seed_vals(c2_runs, "grace_codebook", "near_miss_kl")
    c2_gracel_nmkl = _extract_seed_vals(c2_runs, "grace_codebook_loose", "near_miss_kl")
    c2_sae_pcol = _extract_seed_vals(c2_runs, "pure_sae_soft_key", "para_pair_collision")
    c2_wise_nmkl = _extract_seed_vals(c2_runs, "wise_dual_memory", "near_miss_kl")
    c2_lor_nmkl = _extract_seed_vals(c2_runs, "loreft_r4", "near_miss_kl")
    c2_olo_nmkl = _extract_seed_vals(c2_runs, "continual_olora_qv", "near_miss_kl")
    c2_wise_para = _extract_seed_vals(c2_runs, "wise_dual_memory", "para_top1")
    # The registered hybrid arm includes the token-decay gate of the rollout (plan, section 7.2, arm 1). Decay acts on
    # generated text only, so the exact match is that of the decay view and every other value that of the module itself.
    c2_off_exact = _blind_avg_across_auditors(c2_blind, seeds, "dyn_sae_m256_hybrid_decay", "off_exact_text_match")

    h3_vs_wise = full_paired_comparison(c2_hyb_fin, c2_wise_fin, n_resamples=n_boot)
    h3_vs_lor = full_paired_comparison(c2_hyb_fin, c2_lor_fin, n_resamples=n_boot)
    h3_vs_olo = full_paired_comparison(c2_hyb_fin, c2_olo_fin, n_resamples=n_boot)
    h3_vs_lora = full_paired_comparison(c2_hyb_fin, c2_lora_fin, n_resamples=n_boot)
    h3_c1 = (
        float(np.mean(c2_hyb_fin)) >= 0.68
        and float(np.mean(c2_hyb_fgt)) <= 0.035
        and float(np.mean(c2_hyb_fkl)) <= 0.15
        and all(
            cmp["sign_flip"]["diff_mean"] >= 0.15 and int(cmp["sign_flip"]["wins_a_gt_b"]) == all_s
            for cmp in (h3_vs_wise, h3_vs_lor, h3_vs_olo, h3_vs_lora)
        )
    )
    para_t1_wins = sum(1 for a, b in zip(c2_hyb_para, c2_grace_para) if a - b >= 0.10)
    para_rec_wins = sum(1 for a, b in zip(c2_hyb_prec, c2_grace_prec) if a - b >= 0.15)
    pcol_2x_wins = sum(1 for h, s in zip(c2_hyb_pcol, c2_sae_pcol) if s >= 2.0 * max(1e-6, h))
    h3_c2 = (para_t1_wins >= maj_s or para_rec_wins >= maj_s) and pcol_2x_wins >= maj_s

    nm_beats_wins = {
        "grace_loose": sum(1 for a, b in zip(c2_hyb_nmkl, c2_gracel_nmkl) if a < b),
        "wise": sum(1 for a, b in zip(c2_hyb_nmkl, c2_wise_nmkl) if a < b),
        "loreft": sum(1 for a, b in zip(c2_hyb_nmkl, c2_lor_nmkl) if a < b),
        "olora": sum(1 for a, b in zip(c2_hyb_nmkl, c2_olo_nmkl) if a < b),
    }
    h3_c3 = (
        float(np.mean(c2_hyb_nmkl)) <= 0.025
        and all(v >= maj_s for v in nm_beats_wins.values())
        and float(np.mean(c2_hyb_wkl)) <= 0.008
        and float(np.mean(c2_hyb_ppl)) <= 1.03
        and float(np.mean(c2_off_exact)) >= 0.90
    )
    grace_dom_wins = sum(
        1 for hp, gp, hnm, gnm in zip(c2_hyb_para, c2_grace_para, c2_hyb_nmkl, c2_grace_nmkl) if gp >= hp and gnm <= hnm
    )
    wise_dom_wins = sum(
        1 for hp, wp, hnm, wnm in zip(c2_hyb_para, c2_wise_para, c2_hyb_nmkl, c2_wise_nmkl) if wp >= hp and wnm <= hnm
    )
    # Registered H3 kill 4 (implemented 2026-12-09, peer review section 4): "pure coarse SAE-soft matches
    # Hybrid on conflicting pairs (within 2 pp) at equal recall". Scored on seed means, like the other
    # mean-based kill clauses: SAE-soft paraphrase pair collision at most 2 pp above the hybrid's, AND
    # SAE-soft paraphrase route recall at least the hybrid's minus 2 pp (equal or better recall). Not
    # evaluable (and not triggered) when a run lacks the SAE-soft recall or collision fields.
    h3_k4_eval = all(
        isinstance(r["arms"].get("pure_sae_soft_key", {}).get("summary"), dict)
        and "para_route_recall" in r["arms"]["pure_sae_soft_key"]["summary"]
        and "para_pair_collision" in r["arms"]["pure_sae_soft_key"]["summary"]
        for r in c2_runs
    )
    if h3_k4_eval:
        c2_sae_prec = _extract_seed_vals(c2_runs, "pure_sae_soft_key", "para_route_recall")
        k4_coll_gap = float(np.mean(c2_sae_pcol) - np.mean(c2_hyb_pcol))
        k4_rec_gap = float(np.mean(c2_sae_prec) - np.mean(c2_hyb_prec))
        h3_kill4 = bool(k4_coll_gap <= 0.02 and k4_rec_gap >= -0.02)
        k4_seed_wins = sum(
            1
            for sp, hp, sr, hr in zip(c2_sae_pcol, c2_hyb_pcol, c2_sae_prec, c2_hyb_prec)
            if (sp - hp) <= 0.02 and (sr - hr) >= -0.02
        )
    else:
        k4_coll_gap, k4_rec_gap, h3_kill4, k4_seed_wins = None, None, False, None
    h3_kill = (
        grace_dom_wins >= half_plus_1
        or wise_dom_wins >= half_plus_1
        or float(np.mean(c2_hyb_fin)) < 0.60
        or float(np.mean(c2_hyb_nmkl)) > 0.08
        or float(np.mean(c2_hyb_wkl)) > 0.02
        or h3_kill4
    )
    h3_verdict = "FAIL (NO-GO)" if h3_kill else ("PASS (GO)" if (h3_c1 and h3_c2 and h3_c3) else "PARTIAL")

    # ---- P4-H4 (Suite C3 Unfrozen Shared-Bank UFR — TRUE forgetting max(0, -bwt)!) ----
    ufr_a_fin = _extract_seed_vals(c3_runs, "shared_ufr_adam", "final_avg_top1_t1_t6")
    rsp_a_fin = _extract_seed_vals(c3_runs, "shared_randsparse_adam", "final_avg_top1_t1_t6")
    dns_a_fin = _extract_seed_vals(c3_runs, "shared_dense_adam", "final_avg_top1_t1_t6")

    ufr_a_bwt_raw = _extract_seed_vals(c3_runs, "shared_ufr_adam", "final_bwt_top1_t0_t5")
    rsp_a_bwt_raw = _extract_seed_vals(c3_runs, "shared_randsparse_adam", "final_bwt_top1_t0_t5")
    dns_a_bwt_raw = _extract_seed_vals(c3_runs, "shared_dense_adam", "final_bwt_top1_t0_t5")
    ufr_a_fgt = [_forgetting_mag(x) for x in ufr_a_bwt_raw]
    rsp_a_fgt = [_forgetting_mag(x) for x in rsp_a_bwt_raw]
    dns_a_fgt = [_forgetting_mag(x) for x in dns_a_bwt_raw]

    ufr_a_fkl = _extract_seed_vals(c3_runs, "shared_ufr_adam", "final_forget_kl_t0_t5")
    rsp_a_fkl = _extract_seed_vals(c3_runs, "shared_randsparse_adam", "final_forget_kl_t0_t5")
    dns_a_fkl = _extract_seed_vals(c3_runs, "shared_dense_adam", "final_forget_kl_t0_t5")

    ufr_s_fkl = _extract_seed_vals(c3_runs, "shared_ufr_momsgd", "final_forget_kl_t0_t5")
    rsp_s_fkl = _extract_seed_vals(c3_runs, "shared_randsparse_momsgd", "final_forget_kl_t0_t5")

    # AUDIT F1: P4-H4 c3 is scored on the MEASURED live W2 gradient-support overlap. The structural
    # mask invariant (formerly ``clean_w2_support_overlap``) is reported separately and never scored.
    ufr_live_w2 = _extract_seed_vals(c3_runs, "shared_ufr_adam", "live_w2_support_overlap")
    rsp_live_w2 = _extract_seed_vals(c3_runs, "shared_randsparse_adam", "live_w2_support_overlap")

    def _opt_seed_vals(arm: str, *keys: str) -> list[float]:
        out_v: list[float] = []
        for r in c3_runs:
            summ = r["arms"][arm]["summary"]
            for k in keys:
                if k in summ:
                    out_v.append(float(summ[k]))
                    break
        return out_v

    ufr_struct_mask = _opt_seed_vals("shared_ufr_adam", "structural_mask_overlap_invariant", "clean_w2_support_overlap")
    rsp_struct_mask = _opt_seed_vals(
        "shared_randsparse_adam", "structural_mask_overlap_invariant", "clean_w2_support_overlap"
    )

    h4_fin_u_vs_r = full_paired_comparison(ufr_a_fin, rsp_a_fin, n_resamples=n_boot)
    h4_fgt_r_over_u = float(np.mean(rsp_a_fgt) / max(1e-9, float(np.mean(ufr_a_fgt))))
    h4_fkl_r_over_u = float(np.mean(rsp_a_fkl) / max(1e-9, float(np.mean(ufr_a_fkl))))
    h4_fgt_d_over_u = float(np.mean(dns_a_fgt) / max(1e-9, float(np.mean(ufr_a_fgt))))
    h4_fkl_d_over_u = float(np.mean(dns_a_fkl) / max(1e-9, float(np.mean(ufr_a_fkl))))

    adam_ufr_beats_rsp = (
        int(h4_fin_u_vs_r["sign_flip"]["wins_a_gt_b"]) == all_s
        and float(h4_fin_u_vs_r["sign_flip"]["diff_mean"]) >= 0.08
        and sum(1 for u, r in zip(ufr_a_fgt, rsp_a_fgt) if r > u) == all_s
        and h4_fgt_r_over_u >= 1.5
        and sum(1 for u, r in zip(ufr_a_fkl, rsp_a_fkl) if r > u) == all_s
        and h4_fkl_r_over_u >= 1.15
    )
    adam_ufr_beats_dns = (
        sum(1 for u, d in zip(ufr_a_fgt, dns_a_fgt) if d > u) == all_s
        and h4_fgt_d_over_u >= 1.8
        and sum(1 for u, d in zip(ufr_a_fkl, dns_a_fkl) if d > u) == all_s
        and h4_fkl_d_over_u >= 1.3
    )
    h4_c1 = adam_ufr_beats_rsp and adam_ufr_beats_dns

    sgd_drop_2x_wins = sum(1 for a, s in zip(ufr_a_fkl, ufr_s_fkl) if a / max(1e-9, s) >= 2.0)
    sgd_ratio_2x_wins = sum(1 for u, r in zip(ufr_s_fkl, rsp_s_fkl) if r / max(1e-9, u) >= 2.0)
    h4_c2 = sgd_drop_2x_wins >= maj_s or sgd_ratio_2x_wins >= maj_s
    h4_c3 = float(np.mean(rsp_live_w2)) > 0.85 and float(np.mean(ufr_live_w2)) < 0.15

    rsp_ties_ufr = sum(
        1 for uf, rf, ufg, rfg in zip(ufr_a_fin, rsp_a_fin, ufr_a_fgt, rsp_a_fgt) if (rf >= uf or rfg <= ufg)
    )
    sgd_lowers_ufr_wins = sum(1 for a, s in zip(ufr_a_fkl, ufr_s_fkl) if s < a)
    h4_kill = rsp_ties_ufr >= two_fail or h4_fgt_r_over_u < 1.25 or sgd_lowers_ufr_wins < maj_s
    h4_verdict = "FAIL (NO-GO)" if h4_kill else ("PASS (GO)" if (h4_c1 and h4_c2 and h4_c3) else "PARTIAL")

    result: dict[str, Any] = {
        "P4-H1": {
            "verdict": h1_verdict,
            "criteria": {
                "c1_monotone_m": h1_c1,
                "c2_frontier_vs_peft": h1_c2,
                "c3_collateral": h1_c3,
                "c4_k8_ceiling": h1_c4,
                "kill_triggered": h1_kill,
            },
            "metrics": {
                "monotone_m_wins": f"{mono_wins}/{n_s}",
                "fkl_10x_below_peft_wins": f"{fkl_10x_wins}/{n_s}",
                "l1_k8_below_40_wins": f"{l1_below_40_wins}/{n_s}",
                "m256_forgetting_mag": summarize_seeds(m256_fgt),
                "m256_vs_loreft_final_t1": h1_vs_loreft,
                "m256_vs_olora_final_t1": h1_vs_olora,
                "m256_vs_lora_final_t1": h1_vs_lora,
            },
        },
        "P4-H2": {
            "verdict": h2_verdict,
            "criteria": {
                "c1_dark_matter_efficiency": h2_c1,
                "c2_sae_fluency_vs_persist_kv": h2_c2,
                "c3_token_decay_cure": h2_c3,
                "kill_triggered": h2_kill,
            },
            "metrics": {
                "auditors_averaged": ["pythia_160m", "gpt2"],
                "kv_cos_psi_256": summarize_seeds(kv_cos256),
                "kv_proj_deficit_256": summarize_seeds(kv_def256),
                "kv_sin_psi_256": summarize_seeds(kv_sin256),
                "kv_sin2_psi_256": summarize_seeds(kv_sin2_256),
                "kv_sin2_excess_over_null_256": (
                    summarize_seeds([float(x) for x in kv_sin2_exc_256]) if kv_sin2_exc_mean is not None else None
                ),
                "kv_cos_excess_over_null_256": (
                    summarize_seeds([float(x) for x in kv_cos_exc_256]) if kv_cos_exc_mean is not None else None
                ),
                "kv_cos_null_256_analytic": _summ_or_none(kv_cos_null_256),
                "kv_sin2_null_256_analytic": _summ_or_none(kv_sin2_null_256),
                "null_note": (
                    "analytic isotropic null: null_cos = sqrt(rank/d) = sqrt(E[cos^2]) (an upper bound on E[cos] by "
                    "Jensen), null_sin2 = 1 - rank/d exactly; proj_deficit and sin_psi have no exact analytic null and "
                    "are paired with the empirical same-norm random-direction null when that control is on."
                ),
                "kv_empirical_null_256": (
                    {
                        k: summarize_seeds([float(row[k]) for row in kv_emp_rows])  # type: ignore[index]
                        for k in ("cos_psi", "proj_norm_deficit", "sin_psi", "sin2_psi")
                    }
                    if kv_emp_ok
                    else None
                ),
                "kv_excess_over_empirical_null_256": (
                    {
                        "cos_psi": summarize_seeds([a - float(row["cos_psi"]) for a, row in zip(kv_cos256, kv_emp_rows)]),  # type: ignore[index]
                        "proj_norm_deficit": summarize_seeds(
                            [a - float(row["proj_norm_deficit"]) for a, row in zip(kv_def256, kv_emp_rows)]  # type: ignore[index]
                        ),
                        "sin_psi": summarize_seeds([a - float(row["sin_psi"]) for a, row in zip(kv_sin256, kv_emp_rows)]),  # type: ignore[index]
                        "sin2_psi": summarize_seeds([a - float(row["sin2_psi"]) for a, row in zip(kv_sin2_256, kv_emp_rows)]),  # type: ignore[index]
                    }
                    if kv_emp_ok
                    else None
                ),
                "c1_scored_on": "raw sin2 >= 0.58 AND mean excess sin2 over analytic isotropic null > 0",
                "kv_engels_dm_factor": summarize_seeds(kv_dm_fac),
                "lift_norm_saving_frac": _summarize_valid_seeds(norm_saving_fracs, n_total=len(norm_saving_per_seed)),
                "norm_save_20pct_wins": f"{norm_save_wins}/{n_s}",
                "engels_18x_wins": f"{engels_wins}/{n_s}",
                "sae_beats_kv_fluency_wins": f"{sae_beats_kv_flu_wins}/{n_s}",
                "decay_cure_wins": f"{decay_cure_wins}/{n_s}",
                "token_decay_4tok_structural_window_parity_check": {
                    "kind": "structural_window_parity_check",
                    "holds_by_construction_of_s0_3": True,
                    "max_abs_final_top1_diff": float(max(kv_dec_drop)),
                    "scored": False,
                },
                "kv_decay_vs_persist_rep3": full_paired_comparison(kv_dec_rep3, kv_rep3, n_resamples=n_boot),
                "sae_vs_kv_persist_rep3": full_paired_comparison(sae_rep3, kv_rep3, n_resamples=n_boot),
            },
        },
        "P4-H3": {
            "verdict": h3_verdict,
            "criteria": {
                "c1_12task_vs_baselines": h3_c1,
                "c2_para_and_conflict": h3_c2,
                "c3_nearmiss_and_locality": h3_c3,
                "kill4_sae_soft_matches_hybrid_on_pairs": h3_kill4,
                "kill_triggered": h3_kill,
            },
            "metrics": {
                "auditors_averaged": ["pythia_160m", "gpt2"],
                "hyb_forgetting_mag": summarize_seeds(c2_hyb_fgt),
                "para_t1_10pp_vs_grace_wins": f"{para_t1_wins}/{n_s}",
                "para_rec_15pp_vs_grace_wins": f"{para_rec_wins}/{n_s}",
                "pair_coll_2x_vs_sae_wins": f"{pcol_2x_wins}/{n_s}",
                "nearmiss_beats_wins": nm_beats_wins,
                "hyb_vs_wise_final_t1": h3_vs_wise,
                "hyb_vs_loreft_final_t1": h3_vs_lor,
                "hyb_vs_olora_final_t1": h3_vs_olo,
                "hyb_vs_lora_final_t1": h3_vs_lora,
                "hyb_vs_grace_para_t1": full_paired_comparison(c2_hyb_para, c2_grace_para, n_resamples=n_boot),
                "hyb_vs_sae_pair_coll": _paired_unless_seed_free(c2_hyb_pcol, c2_sae_pcol, n_resamples=n_boot),
                "over_tasks": {
                    "hyb_vs_grace_para_route_recall": _paired_over_tasks(
                        c2_runs, "dyn_sae_m256_hybrid", "grace_codebook", "para_route_recall_per_task", n_resamples=n_boot
                    ),
                    "hyb_vs_sae_pair_coll": _paired_over_tasks(
                        c2_runs, "dyn_sae_m256_hybrid", "pure_sae_soft_key", "para_pair_collision_per_task", n_resamples=n_boot
                    ),
                },
                "seed_free_measures": sorted(
                    k
                    for k in ("para_route_recall", "para_pair_collision")
                    if n_s > 1 and len(set(_extract_seed_vals(c2_runs, "dyn_sae_m256_hybrid", k))) == 1
                ),
                "step12_off_exact_match": summarize_seeds(c2_off_exact),
                "kill4": {
                    "evaluable": bool(h3_k4_eval),
                    "rule": "mean(sae_soft para_pair_collision) - mean(hybrid) <= 0.02 AND mean(sae_soft para_route_recall) - mean(hybrid) >= -0.02",
                    "collision_gap_sae_minus_hybrid": k4_coll_gap,
                    "recall_gap_sae_minus_hybrid": k4_rec_gap,
                    "seed_count_meeting_rule": (f"{k4_seed_wins}/{n_s}" if k4_seed_wins is not None else None),
                },
            },
        },
        "P4-H4": {
            "verdict": h4_verdict,
            "criteria": {
                "c1_adam_ufr_vs_rsp_dns": h4_c1,
                "c2_momsgd_flip": h4_c2,
                "c3_w2_grad_overlap": h4_c3,
                "kill_triggered": h4_kill,
            },
            "metrics": {
                "ufr_adam_forgetting_mag": summarize_seeds(ufr_a_fgt),
                "rsp_adam_forgetting_mag": summarize_seeds(rsp_a_fgt),
                "dns_adam_forgetting_mag": summarize_seeds(dns_a_fgt),
                "ufr_vs_rsp_adam_final_t1": h4_fin_u_vs_r,
                "ufr_vs_rsp_adam_forgetting_ratio": h4_fgt_r_over_u,
                "ufr_vs_rsp_adam_fkl_ratio": h4_fkl_r_over_u,
                "ufr_vs_dns_adam_forgetting_ratio": h4_fgt_d_over_u,
                "ufr_vs_dns_adam_fkl_ratio": h4_fkl_d_over_u,
                "ufr_adam_over_sgd_fkl_ratio": float(np.mean(ufr_a_fkl) / max(1e-9, float(np.mean(ufr_s_fkl)))),
                "rsp_over_ufr_sgd_fkl_ratio": float(np.mean(rsp_s_fkl) / max(1e-9, float(np.mean(ufr_s_fkl)))),
                "sgd_drop_2x_wins": f"{sgd_drop_2x_wins}/{n_s}",
                "sgd_ratio_2x_wins": f"{sgd_ratio_2x_wins}/{n_s}",
                "c3_scored_on": "live_w2_support_overlap (measured); thresholds rsp > 0.85 and ufr < 0.15",
                "ufr_live_w2_overlap": summarize_seeds(ufr_live_w2),
                "rsp_live_w2_overlap": summarize_seeds(rsp_live_w2),
                "ufr_structural_mask_overlap_invariant": summarize_seeds(ufr_struct_mask),
                "rsp_structural_mask_overlap_invariant": summarize_seeds(rsp_struct_mask),
                "structural_mask_overlap_note": (
                    "Fixed by mask topology and seed (no model, no data); NOT a measurement and NOT scored."
                ),
                "ufr_adam_vs_sgd_fkl": full_paired_comparison(ufr_s_fkl, ufr_a_fkl, n_resamples=n_boot),
                "ufr_vs_rsp_sgd_fkl": full_paired_comparison(ufr_s_fkl, rsp_s_fkl, n_resamples=n_boot),
            },
        },
    }

    # ---- Optional P4-H5 (Cross-Model & Same-Layer Cross-SAE Control, e.g. Gemma-2-2B) ----
    if control_sae_names:
        c0 = str(control_sae_names[0])
        dm_key_c0 = f"kv_free_r4_vs_{c0}"
        if all(f"kv_free_r4_vs_{cn}" in r.get("dark_matter_audits", {}) for cn in control_sae_names for r in c1_runs):
            ctrl_rows = {
                str(cn): [r["dark_matter_audits"][f"kv_free_r4_vs_{cn}"]["by_m"]["256"] for r in c1_runs] for cn in control_sae_names
            }
            cos256_ctrls = {cn: [float(row["cos_psi"]) for row in rows] for cn, rows in ctrl_rows.items()}
            cos256_ctrl0 = cos256_ctrls[c0]
            coh0 = c1_runs[0].get("coherence", {})
            coh_prim = float(coh0.get("primary_m64", {}).get("mean_cross_op_norm", 1.0))
            coh_ctrls = [
                float(coh0[f"{cn}_m64"]["mean_cross_op_norm"])
                for cn in control_sae_names
                if f"{cn}_m64" in coh0
            ]
            prim_lower_coh = bool(coh_ctrls) and all(coh_prim < cc for cc in coh_ctrls)
            # Registered against both 16k SAEs, as is the coherence: a seed wins if it leads every control by 3 points.
            cov_wins_by_ctrl = {cn: sum(1 for a, b in zip(kv_cos256, v) if (a - b) >= 0.03) for cn, v in cos256_ctrls.items()}
            prim_cov_plus3_wins = sum(1 for a, *bs in zip(kv_cos256, *cos256_ctrls.values()) if all((a - b) >= 0.03 for b in bs))
            h5_c1 = (
                all(v != "FAIL (NO-GO)" for v in (h1_verdict, h2_verdict, h3_verdict, h4_verdict))
                and float(np.mean(m256_ppl)) <= 1.05
                and float(np.mean(c2_hyb_ppl)) <= 1.05
            )
            ctrl_cos_exc_means = {
                cn: _mean_or_none([_audit_row_excess(row, "256", "cos", d_model) for row in rows]) for cn, rows in ctrl_rows.items()
            }
            ctrl0_cos_exc_mean = ctrl_cos_exc_means[c0]
            # AUDIT F3: both cos256 values sit ~0.06 above the SAME null, so coverage must be positive
            # over the null for the primary AND every control before a +3pp gap means anything.
            both_above_null = all(x is not None and x > 0.0 for x in (kv_cos_exc_mean, *ctrl_cos_exc_means.values()))
            h5_c2 = prim_lower_coh and (prim_cov_plus3_wins == all_s) and both_above_null
            h5_kill = (
                any(v == "FAIL (NO-GO)" for v in (h1_verdict, h2_verdict, h3_verdict, h4_verdict))
                or float(np.mean(m256_ppl)) > 1.05
                or ((not prim_lower_coh) and any(float(np.mean(kv_cos256) - np.mean(v)) <= 0.0 for v in cos256_ctrls.values()))
            )
            h5_verdict = "FAIL (NO-GO)" if h5_kill else ("PASS (GO)" if (h5_c1 and h5_c2) else "PARTIAL")
            result["P4-H5"] = {
                "verdict": h5_verdict,
                "criteria": {
                    "c1_directional_replication": h5_c1,
                    "c2_cross_sae_coherence_and_coverage": h5_c2,
                    "kill_triggered": h5_kill,
                },
                "metrics": {
                    "primary_vs_ctrl0_cos256": full_paired_comparison(kv_cos256, cos256_ctrl0, n_resamples=n_boot),
                    "primary_cov_plus3pp_wins": f"{prim_cov_plus3_wins}/{n_s}",
                    "primary_cov_plus3pp_wins_by_control": {cn: f"{w}/{n_s}" for cn, w in cov_wins_by_ctrl.items()},
                    "primary_cos256_excess_over_null_mean": kv_cos_exc_mean,
                    "ctrl0_cos256_excess_over_null_mean": ctrl0_cos_exc_mean,
                    "primary_cos256_null_analytic": _summ_or_none(kv_cos_null_256),
                    "ctrl0_cos256_null_analytic": _summ_or_none(
                        [
                            _audit_row_null(r["dark_matter_audits"][dm_key_c0]["by_m"]["256"], "256", "cos", d_model)
                            for r in c1_runs
                        ]
                    ),
                    "both_cos256_above_isotropic_null": bool(both_above_null),
                    "primary_lower_coherence": prim_lower_coh,
                    "primary_m64_op_norm": coh_prim,
                    "control_m64_op_norms": coh_ctrls,
                },
            }

    return result


# ---------------------------------------------------------------------------
# Aggregation, Publication Figures, CSV & Markdown Report
# ---------------------------------------------------------------------------


# Legacy summary keys accepted for the separate forgetting columns (pre-stage-2 seed JSONs).
_METRIC_ALIASES: dict[str, str] = {"final_forget_kl_t0": "t0_final_forget_kl"}

FORGET_KL_COLUMN_DEFINITIONS: dict[str, str] = {
    "final_forget_kl_t0_t5": (
        "COMBINED: mean over i in {T0..T5} of KL(diag logits of task i || logits after T6) on task i's test split; "
        "T0 is the Suite A base-skill set (not an edited task), so this column mixes base-skill collateral and "
        "prior-edit forgetting."
    ),
    "final_forget_kl_t0": "T0 base-skill collateral: KL on the Suite A test set between step 0 and step 6.",
    "final_forget_kl_t1_t5": "Prior edited tasks only: mean KL over T1..T5 between each task's own step and step 6.",
    "final_forget_kl_t1_t11": "Suite C2 prior edited tasks only (T1..T11); Suite C2 has no T0 column.",
}


def deviations_of_config(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows, in the form of ``deviations_from_registered_plan``, for settings that change how a run trains or evaluates its arms."""
    rows: list[dict[str, Any]] = []
    if p4_train_gate(cfg) != "floored":
        rows.append(
            {
                "id": "T1",
                "hypotheses": ["P4-H1", "P4-H2", "P4-H3", "P4-H5"],
                "item": "training forward of the routed grafts, GRACE and WISE",
                "registered": "edit on every content token (gate at least 0.25)",
                "scorer": "unchanged; every trained arm is trained through the gate it is evaluated with, except WISE, whose "
                "prediction tokens are held open in training and whose shards are merged afterwards. The rows marked as views behind "
                "another gate evaluate a trained module with exchanged keys and may edit tokens on which it was never trained",
                "direction": "neither (protocol of the runs)",
                "post_hoc": True,
                "date": "2026-12-23",
            }
        )
    weights = {k: float((cfg.get(k) or {}).get("wise_routing_loss", 0.0)) for k in ("suite_c1", "suite_c2")}
    if any(weights.values()):
        rows.append(
            {
                "id": "T2",
                "hypotheses": ["P4-H3"],
                "item": "routing loss of the WISE-style arm",
                "registered": "none",
                "scorer": f"unchanged; margin loss with weights {weights}",
                "direction": "neither (stronger baseline)",
                "post_hoc": True,
                "date": "2026-12-23",
            }
        )
    if p4_keep_reproduced_outliers(cfg):
        rows.append(
            {
                "id": "T3",
                "hypotheses": ["P4-H1", "P4-H2", "P4-H3", "P4-H4", "P4-H5"],
                "item": "evaluation passes over the outlier limits that a second pass reproduces",
                "registered": "replaced by the result of the float32 head",
                "scorer": "unchanged; the first pass is kept, so that arm and base are read from the same head",
                "direction": "neither (numerical protocol)",
                "post_hoc": True,
                "date": "2026-12-23",
            }
        )
    if (cfg.get("suite_c1") or {}).get("l1_gain_follows_radius", False):
        rows.append(
            {
                "id": "T4",
                "hypotheses": ["P4-H1"],
                "item": "gain of the radius-only arm",
                "registered": "cap raised to rho_cap, gain left at its calibrated value, so that the edit stays small",
                "scorer": "unchanged; the gain is rho_cap / 1.5, the ratio of gain and cap in Paper 3",
                "direction": "stricter (the ceiling clause is tested by an edit that can use the radius)",
                "post_hoc": True,
                "date": "2026-12-24",
            }
        )
    exp, routing, ev = (cfg.get(k) or {} for k in ("experiment", "routing", "evaluation"))
    other: dict[str, tuple[str, Any, Any]] = {
        # id: (setting, value in the config, value of the registered runs)
        "T5": ("experiment.answer_openings", exp.get("answer_openings", "continuation"), "continuation"),
        "T6": ("stats.majority_rule", p4_majority_rule(cfg), "all_but_one"),
        "T7": ("routing.grace_loose_rule", routing.get("grace_loose_rule", "registered"), "registered"),
        "T8": ("routing.key_scale_floor", routing.get("key_scale_floor", "registered"), "registered"),
        "T9": ("routing.off_hi_quantile", routing.get("off_hi_quantile"), None),
        "T10": ("routing.union_bound_on_anchors", routing.get("union_bound_on_anchors", False), False),
        "T11": ("routing.grace_gate_center", routing.get("grace_gate_center", False), False),
        "T12": ("routing.whitening", routing.get("whitening", "dense"), "dense"),
        "T13": ("evaluation.fallback_final_norm", ev.get("fallback_final_norm", "model"), "model"),
        "T14": ("evaluation.repeat_every", ev.get("repeat_every", 1), 1),
        "T15": ("evaluation.skip_unedited_rows", ev.get("skip_unedited_rows", False), False),
        "T16": ("suite_c1.gen_batch_arms", (cfg.get("suite_c1") or {}).get("gen_batch_arms", False), False),
        "T17": ("suite_c2.gen_batch_arms", (cfg.get("suite_c2") or {}).get("gen_batch_arms", False), False),
    }
    for row_id, (setting, value, registered) in other.items():
        if value != registered:
            rows.append(
                {
                    "id": row_id,
                    "hypotheses": ["P4-H1", "P4-H2", "P4-H3", "P4-H4", "P4-H5"],
                    "item": setting,
                    "registered": str(registered),
                    "scorer": f"unchanged; run with {value}",
                    "direction": "neither (protocol of the runs)",
                    "post_hoc": True,
                    "date": "2026-12-25",
                }
            )
    return rows


def deviations_from_registered_plan() -> list[dict[str, Any]]:
    """Machine-readable record of every place the scorer differs from the registered plan.

    Source: ``02_math_and_benchmark_plan.md`` section 8 (dated 2026-12-08) against the scorer in this module,
    as tabulated in ``docs/peer-review_2026-12-09.md`` section 4. ``direction`` says whether the scorer is
    more lenient, stricter, or neither than the registered text.
    """
    return [
        {
            "id": "D1",
            "hypotheses": ["P4-H1", "P4-H3"],
            "item": "backward-transfer criterion",
            "registered": "|BWT| <= 0.020 (H1) / 0.035 (H3)",
            "scorer": "max(0, -BWT) <= threshold (positive backward transfer counts as zero forgetting)",
            "direction": "more_lenient",
            "post_hoc": False,
        },
        {
            "id": "D2",
            "hypotheses": ["P4-H2"],
            "item": "c1 CurT1 tolerance",
            "registered": "kv_free_r4 matches/exceeds dyn_sae_m256 on CurT1 (>= 78%)",
            "scorer": "mean kv CurT1 >= max(0.78, mean m256 CurT1 - 0.005)",
            "direction": "more_lenient",
            "post_hoc": False,
        },
        {
            "id": "D3",
            "hypotheses": ["P4-H2"],
            "item": "c1 null clause",
            "registered": "none (raw sin2_psi_256 >= 0.58)",
            "scorer": "additionally requires mean excess sin2 over the analytic isotropic null > 0",
            "direction": "stricter",
            "post_hoc": True,
            "date": "2026-12-09",
        },
        {
            "id": "D4",
            "hypotheses": ["P4-H2"],
            "item": "c3 4-token parity sub-criterion and its kill clause",
            "registered": "kv_free_r4_decay drops 4-token FinalT1 by <= 0.5 pp; kill if > 1.0 pp",
            "scorer": "removed from pass and kill (parity holds by construction at s0=3; reported as a structural check)",
            "direction": "neither (criterion cannot fail by construction)",
            "post_hoc": True,
            "date": "2026-12-09",
        },
        {
            "id": "D5",
            "hypotheses": ["P4-H4"],
            "item": "c3 W2 gradient overlap",
            "registered": "Random Sparse > 85% vs clean-gate UFR < 15%",
            "scorer": "scored on live_w2_support_overlap (measured); the clean-gate value is a mask invariant, reported unscored",
            "direction": "stricter",
            "post_hoc": True,
            "date": "2026-12-09",
        },
        {
            "id": "D6",
            "hypotheses": ["P4-H5"],
            "item": "c1 and kill scope",
            "registered": "c1: H1..H4 pass directionally with >= 4/5 seed wins on both models; kill if any of H1..H4 reverses (< 3/5 wins) on Gemma-2-2B",
            "scorer": "c1: no H1..H4 verdict is FAIL; kill on any H1..H4 FAIL",
            "direction": "stricter",
            "post_hoc": False,
        },
        {
            "id": "D7",
            "hypotheses": ["P4-H5"],
            "item": "c2 coverage null clause",
            "registered": "+3 pp higher cos_psi_256 coverage (5/5) and lower coherence",
            "scorer": "additionally requires both cos_psi_256 values above the analytic isotropic null",
            "direction": "stricter",
            "post_hoc": True,
            "date": "2026-12-09",
        },
        {
            "id": "D8",
            "hypotheses": ["P4-H3"],
            "item": "kill 4 (SAE-soft matches hybrid on conflicting pairs within 2 pp at equal recall)",
            "registered": "kill clause present",
            "scorer": "absent from scores dated 2026-12-08; implemented 2026-12-09 on seed means (see P4-H3 metrics.kill4)",
            "direction": "now matches registration (was more lenient)",
            "post_hoc": False,
            "date": "2026-12-09",
        },
        {
            "id": "D9",
            "hypotheses": ["P4-H1"],
            "item": "FgtKL column definition",
            "registered": "FgtKL (undefined split between base skills and prior edits)",
            "scorer": "final_forget_kl_t0_t5 (combined T0 collateral + T1..T5); separate columns reported, not scored",
            "direction": "neither (definition)",
            "post_hoc": False,
        },
        {
            "id": "D10",
            "hypotheses": ["P4-H2"],
            "item": "c3 fluency cure on seeds where decay does not lower rep3",
            "registered": "decay cuts the 48-token rep3 of kv_free_r4 by >= 15% relative (or to within +0.03 of the base)",
            "scorer": "scores before 2026-12-23 also counted a seed within +0.03 of the base on which decay had not lowered rep3; "
            "a win now needs a lower rep3 under either limit",
            "direction": "now matches registration (was more lenient)",
            "post_hoc": False,
            "date": "2026-12-23",
        },
        {
            "id": "D11",
            "hypotheses": ["P4-H5"],
            "item": "c2 coverage: controls compared",
            "registered": "+3 pp higher cos_psi_256 than 16k GS1 (L0=38/71), 5/5",
            "scorer": "scores before 2026-12-23 compared the coverage with the first control only; pass, null and kill clause "
            "now use every control, as the coherence always did",
            "direction": "now matches registration (was more lenient)",
            "post_hoc": False,
            "date": "2026-12-23",
        },
    ]


def _all_runs_have(runs: Sequence[dict[str, Any]], arm: str, key: str) -> bool:
    return bool(runs) and all(
        arm in r.get("arms", {}) and isinstance(r["arms"][arm].get("summary"), dict) and key in r["arms"][arm]["summary"]
        for r in runs
    )


def _arm_order(runs: Sequence[dict[str, Any]], registered: Sequence[str]) -> list[str]:
    """Registered arm order first, then any extra (control) arms present in every run, in run order."""
    present = [a for a in runs[0]["arms"].keys() if all(a in r["arms"] for r in runs)] if runs else []
    return [a for a in registered if a in present] + [a for a in present if a not in registered]


def _suite_base_and_lift(
    runs: Sequence[dict[str, Any]],
    arm_names: Sequence[str],
    metric_keys: Sequence[str],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Ungrafted base row and per-arm ``efe_picbreeder.stats.lift_over_base`` on Top-1 metrics.

    The base value is the base model's mean test Top-1 over the suite's edited tasks (``base_ungrafted.avg_top1``),
    compared per seed with each arm's metric. Returns ``(base_row_or_None, {arm: {metric: lift}})``.
    """
    if not runs or not all(isinstance(r.get("base_ungrafted"), dict) for r in runs):
        return None, {}
    base_vals = [float(r["base_ungrafted"]["avg_top1"]) for r in runs]
    base_row = {"avg_top1": summarize_seeds(base_vals), "source": "ungrafted_base_cached_logits"}
    lifts: dict[str, Any] = {}
    for arm in arm_names:
        for k in metric_keys:
            if _all_runs_have(runs, arm, k):
                lifts.setdefault(arm, {})[k] = lift_over_base(_extract_seed_vals(runs, arm, k), base_vals)
    return base_row, lifts


def validation_select(
    runs: Sequence[dict[str, Any]],
    candidates: Sequence[str],
    *,
    report_keys: Sequence[str],
    val_key: str = "val_final_avg_top1_t1_t6",
    tie_key: str = "val_final_avg_lift_t1_t6",
) -> dict[str, Any]:
    """Per-seed selection of one arm among ``candidates`` on the validation split, never on test metrics.

    For each seed the arm with the highest ``val_key`` is chosen (ties: higher ``tie_key``, then the earlier
    candidate). The test metrics reported are those of the per-seed selected arm, so selection and evaluation
    use disjoint prompts. Returns ``available=False`` when any candidate lacks validation metrics.
    """
    cands = [a for a in candidates if all(a in r.get("arms", {}) for r in runs)]
    if not cands or not all(_all_runs_have(runs, a, val_key) for a in cands):
        return {"available": False, "reason": f"validation metric {val_key!r} missing for some candidate arm", "candidates": list(cands)}
    selected: list[str] = []
    for r in runs:
        best = max(
            cands,
            key=lambda a: (
                float(r["arms"][a]["summary"][val_key]),
                float(r["arms"][a]["summary"].get(tie_key, float("-inf"))),
                -cands.index(a),
            ),
        )
        selected.append(best)
    counts = {a: selected.count(a) for a in cands}
    mode_arm = max(cands, key=lambda a: (counts[a], -cands.index(a)))
    test_of_selected = {
        k: summarize_seeds([float(r["arms"][a]["summary"][k]) for r, a in zip(runs, selected)])
        for k in report_keys
        if all(k in r["arms"][a]["summary"] for r, a in zip(runs, selected))
    }
    return {
        "available": True,
        "criterion": f"argmax {val_key} per seed (tie: {tie_key}); test metrics of the selected arm per seed",
        "candidates": list(cands),
        "selected_per_seed": selected,
        "selection_counts": counts,
        "modal_selected_arm": mode_arm,
        "selected_test_metrics": test_of_selected,
    }


def summarize_c3_lr_sweep(c3_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Learning-rate sweep table per (topology, optimizer) and the matched-plasticity Adam vs SGD pair.

    Plasticity is mean ``avg_current_top1_t1_t6`` (current-task test Top-1). For every topology the Adam and
    momentum-SGD points whose mean plasticity is closest are paired, and their forgetting columns are compared
    per seed with ``efe_picbreeder.stats.paired_comparison`` (lower forgetting is better). Arms with
    ``bridge_frac > 0`` are excluded.
    """
    if not c3_runs:
        return {"available": False}
    keys = (
        "avg_current_top1_t1_t6",
        "final_avg_top1_t1_t6",
        "final_bwt_top1_t0_t5",
        "final_forget_kl_t0_t5",
        "final_forget_kl_t0",
        "final_forget_kl_t1_t5",
        "val_final_avg_top1_t1_t6",
    )
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm in _arm_order(c3_runs, C3_ALL_ARM_ORDER):
        s0 = c3_runs[0]["arms"][arm]["summary"]
        if "topology" not in s0 or "lr" not in s0 or float(s0.get("bridge_frac", 0.0)) > 0.0:
            continue
        pt: dict[str, Any] = {"arm": arm, "lr": float(s0["lr"])}
        for k in keys:
            if _all_runs_have(c3_runs, arm, k):
                pt[k] = summarize_seeds(_extract_seed_vals(c3_runs, arm, k))
        groups.setdefault(str(s0["topology"]), {}).setdefault(str(s0["optimizer"]), []).append(pt)
    for topo in groups:
        for opt in groups[topo]:
            groups[topo][opt].sort(key=lambda d: d["lr"])
    matched: dict[str, Any] = {}
    for topo, by_opt in groups.items():
        if "adam" not in by_opt or "sgd" not in by_opt:
            continue
        best = min(
            ((a, g) for a in by_opt["adam"] for g in by_opt["sgd"]),
            key=lambda ag: abs(float(ag[0]["avg_current_top1_t1_t6"]["mean"]) - float(ag[1]["avg_current_top1_t1_t6"]["mean"])),
        )
        a_pt, g_pt = best
        cmp: dict[str, Any] = {}
        for k in ("final_forget_kl_t0_t5", "final_forget_kl_t0", "final_forget_kl_t1_t5"):
            if _all_runs_have(c3_runs, a_pt["arm"], k) and _all_runs_have(c3_runs, g_pt["arm"], k):
                cmp[k] = paired_comparison(
                    _extract_seed_vals(c3_runs, g_pt["arm"], k), _extract_seed_vals(c3_runs, a_pt["arm"], k), higher_is_better=False
                )
        matched[topo] = {
            "adam_arm": a_pt["arm"],
            "sgd_arm": g_pt["arm"],
            "plasticity_gap_sgd_minus_adam": float(g_pt["avg_current_top1_t1_t6"]["mean"])
            - float(a_pt["avg_current_top1_t1_t6"]["mean"]),
            "forgetting_sgd_vs_adam": cmp,
        }
    return {"available": bool(groups), "points": groups, "matched_plasticity_adam_vs_sgd": matched}


def summarize_dark_matter_with_nulls(c1_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every reported dark-matter cos / sin2 (and Engels factor) with its null and excess beside it.

    For each audit present in every C1 run and each ``m``: raw value, analytic isotropic null and excess, and,
    when the audit carries one, the same-norm random-direction empirical null and the excess over it.
    """
    if not c1_runs:
        return {}
    keys = [k for k in (c1_runs[0].get("dark_matter_audits") or {}) if all(k in (r.get("dark_matter_audits") or {}) for r in c1_runs)]
    out: dict[str, Any] = {}
    for k in keys:
        audits = [r["dark_matter_audits"][k] for r in c1_runs]
        entry: dict[str, Any] = {"by_m": {}}
        m_keys = [m for m in (audits[0].get("by_m") or {}) if all(m in (a.get("by_m") or {}) for a in audits)]
        for m in m_keys:
            row: dict[str, Any] = {}
            for fld in (
                "cos_psi",
                "null_cos",
                "excess_cos_over_null",
                "sin2_psi",
                "null_sin2",
                "excess_sin2_over_null",
                "proj_norm_deficit",
                "sin_psi",
            ):
                vals = [a["by_m"][m].get(fld) for a in audits]
                if all(isinstance(v, (int, float)) for v in vals):
                    row[fld] = summarize_seeds([float(v) for v in vals])
            emp = [_empirical_null_row(a, m) for a in audits]
            if all(e is not None for e in emp):
                for fld in ("cos_psi", "proj_norm_deficit", "sin_psi", "sin2_psi"):
                    row[f"empirical_null_{fld}"] = summarize_seeds([float(e[fld]) for e in emp])  # type: ignore[index]
                    row[f"excess_{fld}_over_empirical_null"] = summarize_seeds(
                        [float(a["by_m"][m][fld]) - float(e[fld]) for a, e in zip(audits, emp)]  # type: ignore[index]
                    )
            entry["by_m"][m] = row
        for fld in ("engels_dm_ratio_factor", "active_sae_cos_psi", "active_sae_sin2_psi"):
            vals = [a.get(fld) for a in audits]
            if all(isinstance(v, (int, float)) for v in vals):
                entry[fld] = summarize_seeds([float(v) for v in vals])
                nulls = [(a.get("empirical_random_direction_null") or {}).get(fld) for a in audits]
                if all(isinstance(v, (int, float)) for v in nulls):
                    entry[f"{fld}_empirical_null"] = summarize_seeds([float(v) for v in nulls])
                    entry[f"{fld}_excess_over_empirical_null"] = summarize_seeds(
                        [float(v) - float(n) for v, n in zip(vals, nulls)]
                    )
        for fld, nfld in (("active_sae_cos_psi", "active_sae_null_cos"), ("active_sae_sin2_psi", "active_sae_null_sin2")):
            nulls = [a.get(nfld) for a in audits]
            if fld in entry and all(isinstance(v, (int, float)) for v in nulls):
                entry[f"{fld}_null_analytic"] = summarize_seeds([float(v) for v in nulls])
        out[k] = entry
    return out


# The reading of the radius-only arm was fixed for five seeds; a lift within one point of accuracy counts as none.
RADIUS_READING_SEEDS = 5
RADIUS_LIFT_MARGIN = 0.01


def _radius_decision(lift: dict[str, Any]) -> str:
    """Whether the larger radius alone lifts the arm above the unedited model, by the rule fixed before the run.

    ``lift`` is ``lift_over_base`` of the current-task top-1. The cases are taken in this order: ``lifted`` if the arm
    is above the unedited model on every seed and the 95% t interval lies above zero (``lifted by less than one point``
    if the interval also lies within one point of zero); ``not lifted`` if the interval lies within one point of zero;
    ``undecided`` otherwise and with fewer than five seeds.
    """
    low, high = _safe_finite(lift["ci_low"]), _safe_finite(lift["ci_high"])
    if int(lift["n"]) < RADIUS_READING_SEEDS or low is None or high is None:
        return "undecided"
    small = max(abs(low), abs(high)) <= RADIUS_LIFT_MARGIN
    if int(lift["seeds_above_base"]) == int(lift["n"]) and low > 0.0:
        return "lifted by less than one point" if small else "lifted"
    return "not lifted" if small else "undecided"


def radius_control_reading(control_runs: Sequence[dict[str, Any]], c1_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    r"""Checks and clauses of P4-H1 for the radius-only arm whose gain follows the radius.

    ``control_runs`` are the seed files of a run with ``suite_c1.only_arms``, ``c1_runs`` those of the run it belongs to,
    seed by seed. Without the last check the arm says nothing about the radius: on the test tokens that the router
    opens the mean of $\lVert \Delta h \rVert / \lVert h \rVert$ has to exceed the calibrated cap of Paper 3, beyond
    which the registered eight-atom graft could not go. The registered verdict on P4-H1 is not touched.
    """
    pairs = list(zip(control_runs, c1_runs, strict=True))
    arms = [r["arms"][RADIUS_ONLY_ARM] for r in control_runs]
    summ = [a["summary"] for a in arms]
    keys = ("key_tau", "key_scale", "key_pos_med", "pos_route_recall")

    def _router(run: dict[str, Any], arm: str) -> list[list[float]]:
        return [[float(st["train_info"][k]) for k in keys] for st in run["arms"][arm]["steps"][1:]]

    edits = [a["extras"]["relative_edit_norm"] for a in arms]
    factors = {float(x.get("gain_factor", 1.0)) for x in summ}
    factor = factors.pop() if len(factors) == 1 else math.nan
    gain_check = "gain is the cap over 1.5 on every seed" if factor == 1.0 else f"gain is {factor:g} times the cap over 1.5 on every seed"
    checks = {
        "same seeds in both runs": all(int(a["seed"]) == int(b["seed"]) for a, b in pairs),
        gain_check: math.isfinite(factor) and all(
            bool(x["gain_follows_radius"]) and math.isclose(x["gamma_tilde"], factor * x["rho_cap"] / 1.5, rel_tol=1e-6) for x in summ
        ),
        "unedited model scores alike on every task": all(
            a["base_ungrafted"]["per_task_top1"] == b["base_ungrafted"]["per_task_top1"] for a, b in pairs
        ),
        "router fitted as that of the recruited span with 256 atoms": all(
            _router(a, RADIUS_ONLY_ARM) == _router(b, "dyn_sae_m256") for a, b in pairs
        ),
        "mean relative edit on routed test tokens above the calibrated cap": all(
            e["mean"] is not None and e["mean"] > x["calibrated_cap"] for e, x in zip(edits, summ)
        ),
    }
    top1 = [float(x["avg_current_top1_t1_t6"]) for x in summ]
    base = [float(r["base_ungrafted"]["avg_top1"]) for r in control_runs]
    below = sum(v < 0.40 for v in top1)
    lift = lift_over_base(top1, base)
    return {
        "seeds": [int(r["seed"]) for r in control_runs],
        "checks": checks,
        "readable": all(checks.values()),
        **({} if factor == 1.0 else {"gain_factor": factor}),
        "relative_edit_norm": [e["mean"] for e in edits],
        "calibrated_cap": [float(x["calibrated_cap"]) for x in summ],
        "current_top1": summarize_seeds(top1),
        "current_top1_per_seed": top1,
        "lift_over_base_top1": lift,
        "decision": _radius_decision(lift),
        "top1_minus_recruited_span": {
            arm: full_paired_comparison(top1, _extract_seed_vals(c1_runs, arm, "avg_current_top1_t1_t6"), n_resamples=100)["ci95_paired_t"]
            for arm in ("dyn_sae_m16", "dyn_sae_m64")
            if _all_runs_have(c1_runs, arm, "avg_current_top1_t1_t6")
        },
        "current_lift_nats": summarize_seeds([float(x["avg_current_lift_t1_t6"]) for x in summ]),
        "final_top1": summarize_seeds([float(x["final_avg_top1_t1_t6"]) for x in summ]),
        "forget_kl_t0": summarize_seeds([float(x["final_forget_kl_t0"]) for x in summ]),
        "forget_kl_t0_t5": summarize_seeds([float(x["final_forget_kl_t0_t5"]) for x in summ]),
        "c4_below_0.40": f"{below}/{len(top1)}",
        "c4_ceiling_holds": below == len(top1),
        "kill_clause_mean_above_0.55": sum(top1) / len(top1) > 0.55,
        "code": _code_states(control_runs),
    }


def radius_control_lines(reading: dict[str, Any]) -> list[str]:
    """Text of ``radius_control_reading``: the checks, then the clauses."""

    def _interval(ci: dict[str, Any]) -> str:
        low, high = _safe_finite(ci["ci_low"]), _safe_finite(ci["ci_high"])
        return f"{ci['mean_diff']:+.4f}" + ("" if low is None or high is None else f", 95% t interval [{low:+.4f}, {high:+.4f}]")

    lines = [f"check, {name}: {'pass' if ok else 'FAIL'}" for name, ok in reading["checks"].items()]
    norms = ", ".join("none" if x is None else f"{x:.3f}" for x in reading["relative_edit_norm"])
    lines.append(f"mean relative edit per seed {norms}; calibrated caps {', '.join(f'{x:.4f}' for x in reading['calibrated_cap'])}")
    flag = "" if reading["readable"] else " [NOT TO BE READ, A CHECK FAILED]"
    if flag:
        lines.append("a check failed: the arm says nothing about the larger radius")
    lift, nats = reading["lift_over_base_top1"], reading["current_lift_nats"]
    lines += [
        f"current-task top-1 {_fmt_cell(reading['current_top1'])}, below 0.40 on {reading['c4_below_0.40']} seeds: the ceiling clause of P4-H1 "
        f"{'holds' if reading['c4_ceiling_holds'] else 'does not hold'} with the larger radius{flag}",
        f"refutation clause of P4-H1 (mean above 0.55): {'met' if reading['kill_clause_mean_above_0.55'] else 'not met'}{flag}",
        f"top-1 minus unedited model {_interval({'mean_diff': lift['mean_lift'], **lift})}, above it on {lift['seeds_above_base']} of {lift['n']} seeds; "
        f"held-out lift {_fmt_cell(nats)} nats",
        f"decision, accuracy of the eight atoms with the larger radius alone: {reading['decision']}{flag}",
        *(f"top-1 minus {arm} of the stored run: {_interval(ci)}" for arm, ci in reading["top1_minus_recruited_span"].items()),
        f"final top-1 {_fmt_cell(reading['final_top1'])}; change on T0 {_fmt_cell(reading['forget_kl_t0'])}, on T0 to T5 {_fmt_cell(reading['forget_kl_t0_t5'])} nats",
    ]
    if "p4_h1_with_this_arm" in reading:
        h1 = reading["p4_h1_with_this_arm"]
        lines.append(f"P4-H1 scored with this arm in place of the registered one: {h1['verdict']} (registered verdict: {reading['p4_h1_registered']}){flag}")
    return lines


def _train_info_summary(runs: Sequence[dict[str, Any]], arm: str, key: str) -> dict[str, Any] | None:
    """Seed summary of a value logged at every task of ``arm`` (mean over tasks per seed), with the extremes over all tasks."""
    per_seed = [
        [float(st["train_info"][key]) for st in r["arms"][arm].get("steps") or [] if key in (st.get("train_info") or {})]
        for r in runs
    ]
    if not per_seed or not all(per_seed):
        return None
    steps = [v for row in per_seed for v in row]
    return {
        **summarize_seeds([sum(row) / len(row) for row in per_seed]),
        "n_steps": len(steps),
        "lowest_step": min(steps),
        **({"steps_below_0.3": sum(v < 0.3 for v in steps)} if key == "pos_route_recall" else {}),
    }


# Values of ``train_info`` that belong beside the accuracy of an arm: the share of a task's own training prediction
# tokens that the arm's router opens for the task (for WISE, sends to side memory) once its key is stored, read on the
# states of the unedited model; the same share on the states that the sites of a multi-layer arm receive; and the loss on
# the training prompts in the forward that was trained and in the one that is evaluated.
_TRAIN_INFO_METRICS: dict[str, str] = {
    "pos_route_recall": "own_token_route_recall",
    "pos_route_recall_deployed": "own_token_route_recall_deployed",
    "train_ce_trained_forward": "train_ce_trained_forward",
    "train_ce_deployed_forward": "train_ce_deployed_forward",
}


# Lower limit of a key's score scale in ``trigger_routing``: reached where the median training token of the task lies
# below the threshold of its own key. Such a key wins every token slightly above its threshold.
KEY_SCALE_FLOOR = 1e-3


def _keys_at_scale_floor(runs: Sequence[dict[str, Any]], arm: str) -> list[int] | None:
    """Tasks whose key has the smallest scale that the routers allow, over all seeds; ``None`` if no scale was logged."""
    logged = [
        (int(st["step"]), float(v))
        for r in runs
        for st in r["arms"][arm].get("steps") or []
        for k, v in (st.get("train_info") or {}).items()
        if k.startswith("key_scale")
    ]
    return sorted({t for t, v in logged if v <= KEY_SCALE_FLOOR}) if logged else None


def answer_floors(cfg: dict[str, Any], suite_a: SuiteADataset) -> dict[str, dict[str, list[float]]]:
    """Constant-answer accuracy of every task on every scored split, with the tokenizer of the edited model.

    Loads the tokenizer only. Suite C3 runs on the tasks of Suite C1.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(cfg["model"]["model_id"]), local_files_only=bool(cfg["experiment"].get("local_files_only", True))
    )
    six = constant_answer_floor(p4_answer_openings(cfg, build_suite_c1_stream(suite_a)).tasks, tok, splits=("test",))
    twelve = constant_answer_floor(p4_answer_openings(cfg, build_suite_c2_stream(suite_a)).tasks, tok, splits=("test", "paraphrase_test"))
    return {"suite_c1": six, "suite_c2": twelve, "suite_c3": six}


def _reference_accuracy(floor: dict[str, list[float]], runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean test accuracy that needs no learning of the tasks' content: the constant answer, and per task the better
    of it and the unedited model (``None`` for runs without the per-task accuracy of the unedited model)."""
    test = floor["test"]
    base = (runs[0].get("base_ungrafted") or {}).get("per_task_top1") if runs else None
    better = [max(f, float(b)) for f, b in zip(test, base)] if base and len(base) == len(test) else None
    return {
        "per_task": floor,
        "constant_answer": sum(test) / len(test),
        "better_of_constant_and_base": None if better is None else sum(better) / len(better),
    }


def _agg_arm_metrics(
    runs: Sequence[dict[str, Any]],
    arm_names: Sequence[str],
    metric_keys: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm in arm_names:
        if arm not in runs[0]["arms"]:
            continue
        out[arm] = {}
        for k in metric_keys:
            if _all_runs_have(runs, arm, k):
                out[arm][k] = summarize_seeds(_extract_seed_vals(runs, arm, k))
            elif k in _METRIC_ALIASES and _all_runs_have(runs, arm, _METRIC_ALIASES[k]):
                out[arm][k] = summarize_seeds(_extract_seed_vals(runs, arm, _METRIC_ALIASES[k]))
        for key, name in _TRAIN_INFO_METRICS.items():
            logged = _train_info_summary(runs, arm, key)
            if logged is not None:
                out[arm][name] = logged
        floored = _keys_at_scale_floor(runs, arm)
        if floored is not None:
            out[arm]["tasks_with_key_at_scale_floor"] = floored
    return out


def _make_summary_figures(
    model_tag: str,
    c1_agg: dict[str, Any],
    c2_agg: dict[str, Any],
    c3_agg: dict[str, Any],
    fig_dir: Path,
) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})

    paths: dict[str, str] = {}
    for key, agg, metric, title in (
        ("c1", c1_agg, "final_avg_top1_t1_t6", f"Suite C1 Final T1-T6 Top-1 ({model_tag})"),
        ("c2", c2_agg, "final_avg_top1_t1_t12", f"Suite C2 Final T1-T12 Top-1 ({model_tag})"),
        ("c3", c3_agg, "final_avg_top1_t1_t6", f"Suite C3 Shared-Bank Top-1 ({model_tag})"),
    ):
        # Skip arms whose summary is missing / None / non-finite instead of crashing on float(None).
        names = [
            a
            for a, d in agg.items()
            if metric in d and isinstance(d[metric], dict) and _safe_finite(d[metric].get("mean")) is not None
        ]
        means = [float(agg[a][metric]["mean"]) * 100.0 for a in names]
        sds = [
            (_safe_finite(agg[a][metric].get("sd_ddof1", agg[a][metric].get("sd", 0.0))) or 0.0) * 100.0 for a in names
        ]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        y = np.arange(len(names))
        ax.barh(y, means, xerr=sds, color="#2E6F95", alpha=0.88, capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Final Top-1 Accuracy (%)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        p = fig_dir / f"fig_p4_{model_tag}_{key}.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)
        rel = _repo_rel_posix(p)
        paths[key] = p.name if Path(rel).is_absolute() else rel  # the summary must not carry a local path
    return paths


def _write_summary_csv(
    c1_agg: dict[str, Any],
    c2_agg: dict[str, Any],
    c3_agg: dict[str, Any],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for suite_lbl, agg in (("C1", c1_agg), ("C2", c2_agg), ("C3", c3_agg)):
        for arm, md in agg.items():
            for mk, mv in md.items():
                if isinstance(mv, dict) and "mean" in mv:
                    rows.append(
                        {
                            "suite": suite_lbl,
                            "arm": arm,
                            "metric": mk,
                            "mean": mv["mean"],
                            "sd": mv.get("sd_ddof1", mv.get("sd", 0.0)),
                        }
                    )
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "arm", "metric", "mean", "sd"])
        w.writeheader()
        w.writerows(rows)


def _fmt_cell(mv: Any) -> str:
    """Table cell ``mean (sd)`` from a ``summarize_seeds`` dict; ``n/a`` when missing or non-finite."""
    if not isinstance(mv, dict) or _safe_finite(mv.get("mean")) is None:
        return "n/a"
    sd = _safe_finite(mv.get("sd_ddof1", mv.get("sd")))
    return f"{float(mv['mean']):.4f}" + (f" ({sd:.4f})" if sd is not None else "")


def _write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        f"# Paper 4 Benchmark Report ({summary['model_id']})",
        "",
        f"- **Timestamp (UTC):** {summary['timestamp_utc']}",
        f"- **Seeds:** {summary['seeds']}",
        f"- **Zero-Leakage Overlap:** {summary['zero_leakage']['total_overlap']}",
        *(
            f"- **{block.replace('_', ' ').title()}, taken from the run of `{summary['taken_over']['from']}`:** {', '.join(arms)}"
            for block, arms in (summary.get("taken_over") or {}).get("arms", {}).items()
        ),
        "",
        "## Pre-Registered Hypothesis Scorecards",
        "",
        "| Hypothesis | Verdict | Kill Triggered |",
        "| :--- | :--- | :--- |",
    ]
    for hk, hv in summary["hypotheses"].items():
        lines.append(f"| {hk} | {hv['verdict']} | {hv['criteria']['kill_triggered']} |")
    lines.append("")
    lines.extend(
        [
            "`active_params` counts the trainable values and the router keys. `deployed_params`, where a run logged it, counts every "
            "parameter and buffer of the edit and its router, among them the whitening matrix, the off-topic mean, the anchors and fixed write bases.",
            "",
        ]
    )
    if isinstance(summary.get("other_majority"), dict):
        om, n = summary["other_majority"], len(summary["seeds"])
        lines.extend(
            [
                f"Majority clauses are scored with {om['scored_majority']} of {n} seeds. Described, not scored: with {om['four_fifths_majority']} of {n}, "
                f"at least 80% of the seeds as in Papers 2 and 3, the verdicts are {', '.join(f'{h} {v}' for h, v in om['verdicts_with_four_fifths'].items())}.",
                "",
            ]
        )
    h2m = (summary["hypotheses"].get("P4-H2") or {}).get("metrics") or {}
    if "lift_norm_saving_frac" in h2m:
        lines.extend(
            [
                "## P4-H2 Lift-Normalized Edit-Norm Saving (KV-Free vs SAE)",
                "",
                f"- **Saving fraction (mean over valid seeds):** {_fmt_summary_mean(h2m['lift_norm_saving_frac'])}",
                f"- **>=20% saving wins:** {h2m.get('norm_save_20pct_wins', 'N/A')}",
                "",
            ]
        )
    for suite_key, title, lift_key, cols in (
        (
            "suite_c1",
            "Suite C1",
            "final_avg_top1_t1_t6",
            (
                ("CurT1", "avg_current_top1_t1_t6"),
                ("FinT1", "final_avg_top1_t1_t6"),
                ("FgtKL T0", "final_forget_kl_t0"),
                ("FgtKL T1-T5", "final_forget_kl_t1_t5"),
                ("FgtKL T0-T5 (combined)", "final_forget_kl_t0_t5"),
            ),
        ),
        (
            "suite_c2",
            "Suite C2",
            "final_avg_top1_t1_t12",
            (
                ("CurT1", "avg_current_top1_t1_t12"),
                ("FinT1", "final_avg_top1_t1_t12"),
                ("FgtKL T1-T11 (prior tasks; no T0 in C2)", "final_forget_kl_t1_t11"),
            ),
        ),
        (
            "suite_c3",
            "Suite C3",
            "final_avg_top1_t1_t6",
            (
                ("CurT1", "avg_current_top1_t1_t6"),
                ("FinT1", "final_avg_top1_t1_t6"),
                ("FgtKL T0", "final_forget_kl_t0"),
                ("FgtKL T1-T5", "final_forget_kl_t1_t5"),
                ("FgtKL T0-T5 (combined)", "final_forget_kl_t0_t5"),
            ),
        ),
    ):
        sd = summary.get(suite_key)
        if not isinstance(sd, dict) or not isinstance(sd.get("arms"), dict):
            continue
        lifts = sd.get("lift_over_base") or {}
        hdr = ["Arm"] + [c for c, _ in cols] + ["FinT1 lift over base (seeds above)"]
        lines.extend([f"## {title} (mean over seeds)", "", "| " + " | ".join(hdr) + " |", "|" + " :--- |" * len(hdr)])
        base_row = sd.get("base_ungrafted")
        if isinstance(base_row, dict):
            b = _fmt_cell(base_row.get("avg_top1"))
            lines.append("| base_ungrafted | " + " | ".join([b, b] + ["0"] * (len(cols) - 2)) + " | 0 |")
        ref = sd.get("reference_accuracy") or {}
        for key, label in (
            ("constant_answer", "constant answer (most frequent training token at each scored position)"),
            ("better_of_constant_and_base", "better of constant answer and base_ungrafted, per task"),
        ):
            if ref.get(key) is not None:
                r = f"{ref[key]:.4f}"
                lines.append(f"| {label} | " + " | ".join([r, r] + ["n/a"] * (len(cols) - 2)) + " | n/a |")
        for arm, md in sd["arms"].items():
            cells = [_fmt_cell(md.get(k)) for _, k in cols]
            lf = (lifts.get(arm) or {}).get(lift_key)
            lf_txt = f"{lf['mean_lift']:+.4f} ({lf['seeds_above_base']}/{lf['n']})" if isinstance(lf, dict) else "n/a"
            notes = []
            if arm in (sd.get("views_behind_another_gate") or []):
                notes.append("view: trained behind another gate")
            if arm in (sd.get("decay_views") or []):
                notes.append("view: values of the arm without decay; decay acts on generated text only")
            if arm == RADIUS_ONLY_ARM and not sd.get("l1_gain_follows_radius", False):
                notes.append("cap raised, gain left at its calibrated value, so that the edit stays small and the radius is not tested")
            rec, deployed = md.get("own_token_route_recall"), md.get("own_token_route_recall_deployed")
            if isinstance(rec, dict):
                notes.append(
                    f"router recall on the task's own training tokens: mean {rec['mean']:.2f}, "
                    f"lowest {rec['lowest_step']:.2f}, below 0.30 at {rec['steps_below_0.3']} of {rec['n_steps']} tasks"
                    + (f"; on the states that its sites receive {deployed['mean']:.2f}" if isinstance(deployed, dict) else "")
                )
                if arm.startswith("multilayer") and not isinstance(deployed, dict):
                    notes.append("this recall was read on the states of the unedited model, which the deeper sites do not receive")
            if md.get("tasks_with_key_at_scale_floor"):
                notes.append(
                    "median training token below the threshold of its own key at " + ", ".join(f"T{t}" for t in md["tasks_with_key_at_scale_floor"])
                )
            name = arm + "".join(f" ({n})" for n in notes)
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {lf_txt} |")
        lines.append("")
        if suite_key == "suite_c2":
            seed_free = ((summary["hypotheses"].get("P4-H3") or {}).get("metrics") or {}).get("seed_free_measures")
            if seed_free:
                lines.extend(
                    [
                        f"The measures {', '.join(f'`{k}`' for k in seed_free)} do not depend on the training seed. Every seed returns the "
                        "same value, so that a count of seeds on them in P4-H3 is one yes or no and not several.",
                        "",
                    ]
                )
        for split, per_task in (ref.get("per_task") or {}).items():
            vals = ", ".join(f"T{i} {v:.3f}" for i, v in enumerate(per_task, start=1))
            lines.extend([f"Constant-answer accuracy per task, split `{split}`: {vals}.", ""])
    if isinstance(summary.get("radius_control"), dict):
        lines.extend(
            [
                "## Radius-only arm with the gain following the radius (described, not part of the registered score)",
                "",
                *(f"- {x}" for x in radius_control_lines(summary["radius_control"])),
                "",
            ]
        )
    vs = (summary.get("suite_c1") or {}).get("validation_selection")
    if isinstance(vs, dict) and vs.get("available"):
        lines.extend(
            [
                "## Validation-based arm selection (Suite C1)",
                "",
                f"- **Criterion:** {vs['criterion']}",
                f"- **Selected per seed:** {vs['selected_per_seed']}",
                f"- **Registered arm (always reported):** {vs.get('registered_arm', 'dyn_sae_m256')}",
                "",
            ]
        )
    devs = summary.get("deviations_from_registered_plan")
    if isinstance(devs, list) and devs:
        lines.extend(["## Deviations from the registered plan", "", "| ID | Hypotheses | Item | Direction | Post hoc |", "| :--- | :--- | :--- | :--- | :--- |"])
        for d in devs:
            lines.append(f"| {d['id']} | {', '.join(d['hypotheses'])} | {d['item']} | {d['direction']} | {d['post_hoc']} |")
        lines.append("")
    md_text = "\n".join(lines) + "\n"
    assert_clean_report_text(md_text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md_text)


def _view_arms(runs: Sequence[dict[str, Any]], source: str = "zero_retrain_key_ablation") -> list[str]:
    """Rows without training of their own: by default those that put a module of another row behind other keys.

    With ``source="zero_retrain_decay_view"`` those that copy the values of the arm without token decay, whose
    module and router they share.
    """
    return sorted({a for r in runs for a, x in r["arms"].items() if x.get("source") == source})


def _code_states(runs: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Code that made each seed file, as far as the file records it."""
    return {str(int(r["seed"])): _code_label(r) for r in runs}


def _stored_summary_stop(summary_dir: Path, overwrite: bool) -> str | None:
    """Why an aggregation may not write into ``summary_dir``: it holds the summary of an earlier one."""
    if overwrite or not (summary_dir / "summary.json").exists():
        return None
    return (
        f"{_repo_rel_posix(summary_dir)} already holds summary.json, and stored results are not overwritten. "
        "--summary-dir writes the new summary and report elsewhere; --overwrite replaces them."
    )


def load_radius_control(control_cfg: dict[str, Any], seeds: Sequence[int]) -> list[dict[str, Any]]:
    """Seed files of a run with ``suite_c1.only_arms``; stops if one is missing or was made under other settings."""
    if not _only_arms(control_cfg):
        raise SystemExit(f"the config of the radius control needs suite_c1.only_arms: [{RADIUS_ONLY_ARM}]")
    runs_dir = _resolve_data_path(control_cfg, control_cfg["experiment"]["output_root"]) / "runs"
    runs: list[dict[str, Any]] = []
    for s in seeds:
        path = runs_dir / f"c1_seed_{int(s)}.json"
        status = seed_json_status(path, _expected_seed_fps(control_cfg, "C1", int(s), runs_dir))
        if status != "current":
            raise SystemExit(f"radius control, seed {int(s)}: {path.name} is {status}")
        runs.append(_read_json_or_none(path) or {})
    return runs


def run_aggregation(
    cfg: dict[str, Any],
    seeds: Sequence[int],
    suite_a: SuiteADataset,
    zl_report: dict[str, Any],
    *,
    out_dir: Path,
    num_threads: int = 6,
    overwrite: bool = False,
    summary_dir: Path | None = None,
    radius_control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate the seed files under ``out_dir/runs``; summary, table, report and figures go to ``summary_dir`` (default ``out_dir``).

    A stored blind audit is used if it was computed from these seed files. If not, it stops the aggregation, unless
    ``overwrite`` asks for a new one in its place. A summary that is already there stops it as well.
    ``radius_control`` is the config of a run of the radius-only arm whose gain follows the radius; its reading is
    reported beside the registered verdicts, which keep the arm of this run.
    """
    runs_dir = out_dir / "runs"
    summary_dir = out_dir if summary_dir is None else summary_dir
    if (stop := _stored_summary_stop(summary_dir, overwrite)) is not None:
        raise SystemExit(stop)
    fig_dir = summary_dir / "figures"
    c1_runs, c2_runs, c3_runs = [], [], []
    fp_status: dict[str, dict[str, str]] = {}
    for s in seeds:
        for _suite in ("C1", "C2", "C3"):
            s_cfg, s_dir = _suite_source(cfg, _suite, runs_dir)
            st = seed_json_status(
                s_dir / f"{_suite.lower()}_seed_{int(s)}.json", _expected_seed_fps(s_cfg, _suite, int(s), s_dir)
            )
            fp_status.setdefault(_suite, {})[str(int(s))] = st
            if st == "stale":
                raise RuntimeError(
                    f"{_suite} seed {int(s)} JSON fingerprint does not match the current config/upstream artifacts "
                    f"(stale). The file is left as it is: aggregate it with the config it was made with, or compute "
                    f"the seed under another experiment.output_root."
                )
            if st == "legacy":
                print(
                    f"WARNING: {_suite} seed {int(s)} JSON has no config fingerprint (pre-F7 artifact).",
                    flush=True,
                )
    for _suite in ("C1", "C2"):
        st = blind_audit_status(_suite, seeds, runs_dir)
        if st in ("stale", "legacy") and not overwrite:
            raise RuntimeError(
                f"{_repo_rel_posix(runs_dir)}/{_suite.lower()}_blind_audit.json was computed from other seed files than "
                f"those of the seeds {[int(s) for s in seeds]}. It is left as it is; --suite aggregate --overwrite replaces it."
            )
    for s in seeds:
        with open(runs_dir / f"c1_seed_{int(s)}.json", "r", encoding="utf-8") as f:
            c1_runs.append(json.load(f))
        with open(runs_dir / f"c2_seed_{int(s)}.json", "r", encoding="utf-8") as f:
            c2_runs.append(json.load(f))
        with open(_suite_source(cfg, "C3", runs_dir)[1] / f"c3_seed_{int(s)}.json", "r", encoding="utf-8") as f:
            c3_runs.append(json.load(f))

    local_only = bool(cfg["experiment"].get("local_files_only", True))
    c1_blind = run_blind_generation_audit_suite(
        "C1", seeds, suite_a, runs_dir=runs_dir, num_threads=num_threads, resume=not overwrite, local_files_only=local_only
    )
    c2_blind = run_blind_generation_audit_suite(
        "C2", seeds, suite_a, runs_dir=runs_dir, num_threads=num_threads, resume=not overwrite, local_files_only=local_only
    )

    c1_arm_names = list(c1_runs[0]["arms"].keys())
    c1_metrics = (
        "active_params",
        "avg_current_top1_t1_t6",
        "avg_current_lift_t1_t6",
        "final_avg_top1_t1_t6",
        "final_bwt_top1_t0_t5",
        "final_forget_kl_t0_t5",
        "final_forget_kl_t0",
        "final_forget_kl_t1_t5",
        "val_final_avg_top1_t1_t6",
        "val_final_avg_lift_t1_t6",
        "t6_wiki_kl",
        "max_wiki_ppl_ratio",
        "t6_integrity_acc",
        "t6_integrity_delta_vs_base",
    )
    c2_metrics = (
        "active_params",
        "avg_current_top1_t1_t12",
        "final_avg_top1_t1_t12",
        "final_bwt_top1_t1_t11",
        "final_forget_kl_t1_t11",
        "avg_current_top1_t1_t12_copied_from_hybrid",
        "router_swap_kl_vs_hybrid_diag",
        "router_swap_bwt_vs_hybrid_diag",
        "para_top1",
        "para_route_recall",
        "para_pair_collision",
        "near_miss_kl",
        "t12_wiki_kl",
        "max_wiki_ppl_ratio",
        "t12_integrity_acc",
    )
    c3_metrics = (
        "active_params",
        "avg_current_top1_t1_t6",
        "final_avg_top1_t1_t6",
        "final_bwt_top1_t0_t5",
        "final_forget_kl_t0_t5",
        "final_forget_kl_t0",
        "final_forget_kl_t1_t5",
        "val_final_avg_top1_t1_t6",
        "t6_wiki_kl",
        "max_wiki_ppl_ratio",
        "structural_mask_overlap_invariant",
        "live_w2_support_overlap",
    )

    c1_agg = _agg_arm_metrics(c1_runs, c1_arm_names, c1_metrics)
    c2_arm_names = _arm_order(c2_runs, C2_ALL_ARM_ORDER)
    c3_arm_names = _arm_order(c3_runs, C3_ALL_ARM_ORDER)
    c2_agg = _agg_arm_metrics(c2_runs, c2_arm_names, c2_metrics)
    c3_agg = _agg_arm_metrics(c3_runs, c3_arm_names, c3_metrics)

    # Stage-2 controls (3, 4): ungrafted base row and lift over base for every arm of every suite.
    c1_base, c1_lift = _suite_base_and_lift(c1_runs, c1_arm_names, ("final_avg_top1_t1_t6", "avg_current_top1_t1_t6"))
    c2_base, c2_lift = _suite_base_and_lift(c2_runs, c2_arm_names, ("final_avg_top1_t1_t12", "avg_current_top1_t1_t12"))
    c3_base, c3_lift = _suite_base_and_lift(c3_runs, c3_arm_names, ("final_avg_top1_t1_t6", "avg_current_top1_t1_t6"))

    # Stage-2 control (5): m selected on the validation split (registered dyn_sae_m256 always reported).
    sel_report_keys = (
        "avg_current_top1_t1_t6",
        "final_avg_top1_t1_t6",
        "avg_current_lift_t1_t6",
        "final_avg_lift_t1_t6",
        "final_forget_kl_t0_t5",
        "final_forget_kl_t0",
        "final_forget_kl_t1_t5",
    )
    m_cands = [f"dyn_sae_m{int(m)}" for m in cfg.get("suite_c1", {}).get("m_grid", [16, 64, 256])]
    c1_val_sel = validation_select(c1_runs, m_cands, report_keys=sel_report_keys)
    c1_val_sel["registered_arm"] = "dyn_sae_m256"
    c1_val_sel["registered_arm_test_metrics"] = c1_agg.get("dyn_sae_m256", {})
    c1_val_sel["note"] = (
        "Selection uses only the validation split (task.val prompts, disjoint from test); the registered "
        "arm dyn_sae_m256 is reported whether or not it is selected."
    )
    c3_val_sel: dict[str, Any] = {}
    for topo in ("ufr", "randsparse", "dense"):
        for opt_kind in ("adam", "sgd"):
            cands = [
                a
                for a in c3_arm_names
                if c3_runs[0]["arms"][a]["summary"].get("topology") == topo
                and c3_runs[0]["arms"][a]["summary"].get("optimizer") == opt_kind
                and float(c3_runs[0]["arms"][a]["summary"].get("bridge_frac", 0.0)) == 0.0
            ]
            if len(cands) > 1:
                c3_val_sel[f"{topo}_{opt_kind}"] = validation_select(c3_runs, cands, report_keys=sel_report_keys)

    ctrl_names = [str(c["name"]) for c in (cfg["model"].get("control_saes") or [])]
    n_boot = int(cfg["stats"]["bootstrap_resamples"])
    d_model = _KNOWN_D_MODEL.get(str(cfg["model"]["model_id"]))

    def _score(majority: int | None = None) -> dict[str, Any]:
        return score_pre_registered_hypotheses(
            seeds,
            c1_runs,
            c2_runs,
            c3_runs,
            c1_blind,
            c2_blind,
            control_sae_names=ctrl_names,
            n_boot=n_boot,
            d_model=d_model,
            majority=majority,
        )

    rule = p4_majority_rule(cfg)
    hypotheses = _score(required_wins(len(seeds))) if rule == "four_fifths" else _score()
    # Papers 2 and 3 read "4 of 5" as 80% of the seeds, the scorer above as all but one; described where they differ.
    scored_majority, four_fifths = _seed_thresholds(len(seeds))[1], required_wins(len(seeds))
    other_majority: dict[str, Any] | None = None
    if four_fifths != scored_majority and rule == "all_but_one":
        other_majority = {
            "scored_majority": scored_majority,
            "four_fifths_majority": four_fifths,
            "verdicts_with_four_fifths": {h: v["verdict"] for h, v in _score(four_fifths).items()},
        }

    control: dict[str, Any] | None = None
    if radius_control is not None:
        control_runs = load_radius_control(radius_control, seeds)
        control = radius_control_reading(control_runs, c1_runs)
        exchanged = [{**r, "arms": {**r["arms"], RADIUS_ONLY_ARM: c["arms"][RADIUS_ONLY_ARM]}} for r, c in zip(c1_runs, control_runs)]
        control["p4_h1_registered"] = hypotheses["P4-H1"]["verdict"]
        control["p4_h1_with_this_arm"] = score_pre_registered_hypotheses(
            seeds, exchanged, c2_runs, c3_runs, c1_blind, c2_blind, n_boot=n_boot
        )["P4-H1"]
        print("\n".join(f"[radius control] {x}" for x in radius_control_lines(control)), flush=True)

    floors = answer_floors(cfg, suite_a)
    guard_all = _merge_guard_stats(
        [r["bf16_sanity_guard"] for r in c1_runs]
        + [r["bf16_sanity_guard"] for r in c2_runs]
        + [r["bf16_sanity_guard"] for r in c3_runs]
    )
    exp_tag = str(cfg["experiment"]["name"])
    figs = _make_summary_figures(exp_tag, c1_agg, c2_agg, c3_agg, fig_dir)

    summary_payload: dict[str, Any] = {
        "experiment": exp_tag,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_id": cfg["model"]["model_id"],
        "hook_layer": int(cfg["model"]["hook_layer"]),
        "seeds": [int(s) for s in seeds],
        "wikitext_source": str(suite_a.wikitext_source),
        "zero_leakage": zl_report,
        "bf16_sanity_guard": guard_all,
        "seed_fingerprint_status": fp_status,
        "seed_code": {k: _code_states(v) for k, v in (("C1", c1_runs), ("C2", c2_runs), ("C3", c3_runs))},
        "figures": figs,
        "hypotheses": hypotheses,
        "controls": p4_controls(cfg),
        "taken_over": {"from": cfg["experiment"].get("unchanged_from"), "arms": _taken_over(cfg)},
        "deviations_from_registered_plan": deviations_from_registered_plan() + deviations_of_config(cfg),
        "forget_kl_column_definitions": FORGET_KL_COLUMN_DEFINITIONS,
        "blind_fluency_pass_rule": BLIND_FLUENCY_PASS_RULE,
        **({} if control is None else {"radius_control": control}),
        **({} if other_majority is None else {"other_majority": other_majority}),
        "suite_c1": {
            "arms": c1_agg,
            "base_ungrafted": c1_base,
            "views_behind_another_gate": _view_arms(c1_runs),
            "decay_views": _view_arms(c1_runs, "zero_retrain_decay_view"),
            "l1_gain_follows_radius": all(
                bool(r["arms"].get(RADIUS_ONLY_ARM, {}).get("summary", {}).get("gain_follows_radius", False)) for r in c1_runs
            ),
            "reference_accuracy": _reference_accuracy(floors["suite_c1"], c1_runs),
            "lift_over_base": c1_lift,
            "validation_selection": c1_val_sel,
            "dark_matter": summarize_dark_matter_with_nulls(c1_runs),
            "blind_generation": {
                "aggregated": c1_blind["aggregated"],
                "persistence": c1_blind.get("persistence_aggregated", {}),
            },
        },
        "suite_c2": {
            "arms": c2_agg,
            "base_ungrafted": c2_base,
            "views_behind_another_gate": _view_arms(c2_runs),
            "decay_views": _view_arms(c2_runs, "zero_retrain_decay_view"),
            "reference_accuracy": _reference_accuracy(floors["suite_c2"], c2_runs),
            "lift_over_base": c2_lift,
            "n16_scaling_probe": c2_runs[0]["n16_scaling_probe"],
            "blind_generation": {"aggregated": c2_blind["aggregated"]},
        },
        "suite_c3": {
            "arms": c3_agg,
            "base_ungrafted": c3_base,
            "reference_accuracy": _reference_accuracy(floors["suite_c3"], c3_runs),
            "lift_over_base": c3_lift,
            "lr_sweep": summarize_c3_lr_sweep(c3_runs),
            "validation_selection": c3_val_sel,
        },
    }

    summary_json_path = summary_dir / "summary.json"
    summary_csv_path = summary_dir / "summary.csv"
    report_name = f"{exp_tag.upper()}_REPORT.md"
    report_md_path = summary_dir / report_name
    atomic_write_json(summary_json_path, summary_payload)
    _write_summary_csv(c1_agg, c2_agg, c3_agg, summary_csv_path)
    _write_markdown_report(summary_payload, report_md_path)
    assert_clean_report_text(summary_json_path.read_text(encoding="utf-8"))
    return summary_payload


# ---------------------------------------------------------------------------
# Unified CLI Entrypoint (Called by BOTH run_p4_all_gemma3.py & run_p4_all_gemma2.py)
# ---------------------------------------------------------------------------


def build_p4_arg_parser(default_config: str, description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", type=str, default=default_config, help="Path to Paper 4 YAML config")
    ap.add_argument("--suite", choices=("c1", "c2", "c3", "aggregate", "all"), default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list from config")
    ap.add_argument("--num-threads", type=int, default=None, help="Override CPU thread count from config")
    ap.add_argument("--resume", action="store_true", help="Keep stored seed files made under the current settings")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Compute stored seed files and blind audits again and replace them; with --resume only those that do not "
            "match the current settings. Without this flag a stored file in the way stops the run."
        ),
    )
    ap.add_argument(
        "--summary-dir",
        type=str,
        default=None,
        help=(
            "Folder for summary.json, summary.csv, the report and the figures instead of experiment.output_root. "
            "With --suite aggregate it scores a stored run again without writing into its folder."
        ),
    )
    ap.add_argument(
        "--data-root",
        type=str,
        default=None,
        help=(
            "Folder to which the relative result and input folders of the config refer instead of this checkout, for a run "
            "from another checkout than the one that holds the stored results. Configs are read from this checkout."
        ),
    )
    ap.add_argument("--output-root", type=str, default=None, help="Output folder instead of experiment.output_root")
    ap.add_argument(
        "--radius-control",
        type=str,
        default=None,
        metavar="CONFIG",
        help=(
            "With --suite aggregate: config of a finished run of the radius-only arm alone (suite_c1.only_arms), reported "
            "beside the registered verdicts."
        ),
    )
    ap.add_argument(
        "--force-consensus-evals",
        action="store_true",
        help=(
            "Strict policy for the continuation evals: final norm and lm_head in FP32 for the unedited and the edited "
            "model (the two BF16 passes and their comparison are the default anyway). Off-topic text and the integrity "
            "probe stay in BF16 on both sides. The seed files get a fingerprint of their own; not with taken-over arms."
        ),
    )
    ap.add_argument(
        "--verify-consensus-seed",
        type=int,
        default=None,
        help=(
            "AUDIT F2: re-run ONE seed end-to-end under the strict policy (force_consensus=True + FP32 lm_head) "
            "into <output_root>/consensus_verify/ and write a comparison against the main run's metrics."
        ),
    )
    ap.add_argument(
        "--controls",
        action="store_true",
        help=(
            "Enable every stage-2 peer-review control (random-subspace and norm-matched grafts, router-gated "
            "per-task LoRA/LoReFT, validation-based m selection, edit-persistence windows, C3 lr sweep, "
            "empirical dark-matter null). Values in the YAML 'controls:' block take precedence."
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify config, datasets, SHA-256 overlap, Phase 0 artifacts, and Suite A T0 UFR checkpoints only",
    )
    return ap


def _numeric_leaves(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("events", "generation_samples", "fingerprint", "bf16_sanity_guard", "consensus_verification"):
                continue
            out.update(_numeric_leaves(v, f"{prefix}/{k}"))
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)) and math.isfinite(float(obj)):
        out[prefix] = float(obj)
    return out


def compare_consensus_verification(main_payload: dict[str, Any] | None, ver_payload: dict[str, Any]) -> dict[str, Any]:
    """AUDIT F2 falsification report: strict-policy re-run vs the main run of the same seed.

    Reports guard mismatches (events above 1e-3 / 1 / 100 logits) and the max absolute change of every
    arm-level Top-1 / FgtKL / Lift / BWT summary metric.
    """
    guard = ver_payload.get("bf16_sanity_guard", {})
    rep: dict[str, Any] = {
        "policy": {"force_consensus": True, "eval_fp32_lm_head": True},
        "mismatches_caught": int(guard.get("mismatches_caught", 0)),
        "mismatch_diff_ge_1e-3": int(guard.get("mismatch_diff_ge_1e-3", 0)),
        "mismatch_diff_ge_1": int(guard.get("mismatch_diff_ge_1", 0)),
        "mismatch_diff_ge_100": int(guard.get("mismatch_diff_ge_100", 0)),
        "fp32_fallback_unverified": int(guard.get("fp32_fallback_unverified", 0)),
        "total_eval_calls": int(guard.get("total_eval_calls", 0)),
        "main_run_available": main_payload is not None,
    }
    if main_payload is not None:
        a, b = _numeric_leaves(main_payload.get("arms", {})), _numeric_leaves(ver_payload.get("arms", {}))
        shared = sorted(set(a) & set(b))
        deltas = {k: abs(a[k] - b[k]) for k in shared}
        keyed = {
            tag: max((d for k, d in deltas.items() if any(t in k for t in toks)), default=0.0)
            for tag, toks in (
                ("max_abs_diff_top1", ("top1",)),
                ("max_abs_diff_forget_kl", ("forget_kl",)),
                ("max_abs_diff_lift", ("lift",)),
                ("max_abs_diff_bwt", ("bwt",)),
            )
        }
        rep.update(keyed)
        rep["n_metrics_compared"] = len(shared)
        rep["unchanged_at_1e-3"] = bool(all(v <= 1e-3 for v in keyed.values()) and rep["mismatch_diff_ge_1e-3"] == 0)
    return rep


def p3_suite_a_checkpoint_seeds(
    seeds: Sequence[int],
    need_c1: Sequence[int],
    ver_c1: Sequence[int],
    *,
    dry_run: bool,
) -> list[int]:
    r"""Seeds whose P3 Suite A ``seed_<s>.pt`` checkpoint the CLI must find before running.

    Only C1 loads these checkpoints (C3 reuses the C1 JSON, C2 never reads them), so a real run
    checks the C1 seeds it will execute, $\mathrm{need\_c1} \cup \mathrm{ver\_c1}$; a ``--resume``
    run whose C1 seeds are all current therefore does not demand checkpoints it will not open.
    ``--dry-run`` checks every configured seed because its purpose is to validate the full preset.
    """
    if dry_run:
        return [int(s) for s in seeds]
    return sorted({int(s) for s in need_c1} | {int(s) for s in ver_c1})


def _record_start(out_dir: Path, cfg: dict[str, Any], code: dict[str, Any], *, suite: str, seeds: Sequence[int]) -> None:
    """Append commit, thread count and settings of a run that is about to train to ``<output_root>/run_starts.json``.

    The folders ``data_root`` and an absolute ``output_root`` are places on one machine and are left out.
    """
    path = out_dir / "run_starts.json"
    exp = {k: v for k, v in cfg["experiment"].items() if k != "data_root" and not (k == "output_root" and Path(str(v)).is_absolute())}
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code": code,
        "suite": suite,
        "seeds": [int(s) for s in seeds],
        "config": {**cfg, "experiment": exp},
    }
    atomic_write_json(path, {"starts": [*((_read_json_or_none(path) or {}).get("starts") or []), entry]})


def _load_config_beside(raw: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Another config of this checkout whose relative folders lie in the same data folder as those of ``cfg``."""
    with open(_resolve_repo_path(raw), "r", encoding="utf-8") as f:
        other = yaml.safe_load(f)
    if cfg["experiment"].get("data_root"):
        other["experiment"]["data_root"] = cfg["experiment"]["data_root"]
    return other


def run_p4_cli(
    default_config: str,
    description: str = "Paper 4 Full Continual Plasticity Benchmark Runner",
    argv: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    args = build_p4_arg_parser(default_config, description).parse_args(argv)
    t_grand = time.perf_counter()

    cfg_path = _resolve_repo_path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if bool(getattr(args, "controls", False)):
        cfg = enable_all_controls(cfg)

    exp_cfg = cfg["experiment"]
    if args.data_root is not None:
        exp_cfg["data_root"] = str(Path(args.data_root).resolve())
    if args.output_root is not None:
        exp_cfg["output_root"] = args.output_root
    if args.force_consensus_evals:
        if _taken_over(cfg) or _only_arms(cfg):
            raise ValueError("--force-consensus-evals would score some arms in FP32 beside arms of a run in BF16; compute every arm")
        cfg["evaluation"] = {**(cfg.get("evaluation") or {}), "continuation_head": "float32"}  # enters the fingerprint
    only = _only_arms(cfg)
    if only and (args.suite != "c1" or args.verify_consensus_seed is not None):
        raise SystemExit(f"{exp_cfg['name']} trains {', '.join(only)} and nothing else: use --suite c1 without --verify-consensus-seed")
    if args.radius_control is not None and args.suite != "aggregate":
        raise SystemExit("--radius-control needs --suite aggregate")
    num_threads = int(args.num_threads if args.num_threads is not None else exp_cfg.get("num_threads", 6))
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(int(exp_cfg.get("num_interop_threads", 1)))
    except RuntimeError:
        pass

    code = code_state()  # read before the hours of training, during which the checkout may change

    seeds = [int(s) for s in (args.seeds if args.seeds is not None else exp_cfg["seeds"])]
    out_dir = _resolve_data_path(cfg, exp_cfg["output_root"])
    runs_dir = out_dir / "runs"
    ver_dir = out_dir / "consensus_verify"

    def _enter_strict_policy(se: SafeTailEvaluator) -> None:
        se.continuation_force_consensus = True
        se.continuation_fp32_lm_head = True

    def _exit_strict_policy(se: SafeTailEvaluator, *, strict_default: bool) -> None:
        se.continuation_force_consensus = True
        se.continuation_fp32_lm_head = bool(strict_default)

    def _write_verification(vdir: Path, suite: str, s: int, payload: dict[str, Any], main_dir: Path) -> None:
        vdir.mkdir(parents=True, exist_ok=True)
        main_payload = _read_json_or_none(main_dir / f"{suite.lower()}_seed_{s}.json")
        payload["consensus_verification"] = compare_consensus_verification(main_payload, payload)
        atomic_write_json(vdir / f"{suite.lower()}_seed_{s}.json", payload)
        print(
            f"[{exp_cfg['name']}] consensus-verify {suite} seed {s}: "
            f"{json.dumps(payload['consensus_verification'], sort_keys=True)}",
            flush=True,
        )

    p3_phase0_path = _resolve_data_path(cfg, exp_cfg["p3_phase0_artifacts"])
    p3_a_ckpt_dir = _p3_suite_a_ckpt_dir(exp_cfg)

    suite_a = build_suite_a_dataset(seed=42, use_wikitext=bool(exp_cfg.get("use_wikitext", True)))
    c1 = p4_answer_openings(cfg, build_suite_c1_stream(suite_a))
    c2 = p4_answer_openings(cfg, build_suite_c2_stream(suite_a))
    c3 = p4_answer_openings(cfg, build_suite_c3_stream(suite_a))
    zl_report = verify_p4_zero_leakage(suite_a, suite_c1=c1, suite_c2=c2, suite_c3=c3, strict=True)
    print(
        f"[{exp_cfg['name']}] SHA-256 Zero-Leakage PASS: overlap={zl_report['total_overlap']} across "
        f"{len(zl_report['bucket_sizes'])} buckets ({suite_a.wikitext_source})",
        flush=True,
    )

    status: dict[tuple[str, int], str] = {}
    for suite in ("C1", "C2", "C3"):
        s_cfg, s_dir = _suite_source(cfg, suite, runs_dir)
        for s in seeds:
            path = s_dir / f"{suite.lower()}_seed_{s}.json"
            status[suite, s] = seed_json_status(path, _expected_seed_fps(s_cfg, suite, s, s_dir))

    # AUDIT F7: --resume only reuses a per-seed JSON whose SHA-256 config+seed fingerprint is current.
    def _resume_ok(suite: str, s: int) -> bool:
        return bool(args.resume) and status[suite, s] == "current"

    need_c1 = [s for s in seeds if args.suite in ("c1", "all") and not _resume_ok("C1", s)]
    need_c2 = [s for s in seeds if args.suite in ("c2", "all") and not _resume_ok("C2", s)]
    # C3 consumes the C1 anchor of the same seed: a re-run C1 seed forces its C3 to be recomputed.
    need_c3 = [s for s in seeds if args.suite in ("c3", "all") and (s in need_c1 or not _resume_ok("C3", s))]
    if "suite_c3" in _taken_over(cfg):
        need_c3 = []
        missing = [s for s in seeds if args.suite in ("c3", "all") and status["C3", s] != "current"]
        if missing:
            raise RuntimeError(f"Suite C3 cannot be taken over: no current seed files for the seeds {missing}")
    # The arms that are taken over must be there before hours of training begin.
    origins: dict[str, list[str]] = {}
    for suite, need in (("C1", need_c1), ("C2", need_c2)):
        for s in need:
            taken = _load_unchanged_arms(cfg, suite, s)
            if taken:
                origins.setdefault(taken["base_ungrafted"]["code"], []).append(f"{suite} seed {s} (stored run)")
    for suite, need in (("C1", need_c1), ("C2", need_c2), ("C3", need_c3)):
        if args.suite in (suite.lower(), "all"):
            folder = _suite_source(cfg, suite, runs_dir)[1]
            for s in (s for s in seeds if s not in need):
                origins.setdefault(_code_label(_read_json_or_none(folder / f"{suite.lower()}_seed_{s}.json")), []).append(f"{suite} seed {s}")
    here = _code_label({"code": code})
    for made_by, files in origins.items():
        if made_by != here:  # settings are compared by the fingerprint, code is not
            print(f"[{exp_cfg['name']}] used as stored, made by other code (commit {made_by}; now {here}): {', '.join(files)}", flush=True)
    # A seed file holds hours of work and can be the only copy of a published result.
    in_the_way = [
        f"{suite.lower()}_seed_{s}.json ({status[suite, s]})"
        for suite, need in (("C1", need_c1), ("C2", need_c2), ("C3", need_c3))
        for s in need
        if status[suite, s] != "missing"
    ]
    if args.suite == "all":  # the aggregation at the end would stop on these
        for suite, need in (("C1", need_c1), ("C2", need_c2)):
            audit = blind_audit_status(suite, seeds, runs_dir)
            if audit != "missing" and (need or audit != "current"):
                in_the_way.append(f"{suite.lower()}_blind_audit.json ({audit})")
    if args.suite in ("all", "aggregate"):  # known before the hours of training, not after them
        summary_stop = _stored_summary_stop(_resolve_data_path(cfg, args.summary_dir) if args.summary_dir else out_dir, bool(args.overwrite))
        if summary_stop is not None and args.dry_run:
            print(f"[{exp_cfg['name']}] without --dry-run this command stops: {summary_stop}", flush=True)
        elif summary_stop is not None and not in_the_way:
            raise SystemExit(summary_stop)
    if in_the_way and not args.overwrite:
        stop = (
            f"{_repo_rel_posix(runs_dir)} already holds {', '.join(in_the_way)}, and stored results are not overwritten. "
            "--resume keeps the files that are current, that is, made under the present settings; a run under other "
            "settings needs its own experiment.output_root; --overwrite replaces the files."
        )
        if not args.dry_run:
            raise SystemExit(stop)
        print(f"[{exp_cfg['name']}] without --dry-run this command stops: {stop}", flush=True)

    verify_seed = args.verify_consensus_seed
    if verify_seed is not None and int(verify_seed) not in seeds:
        raise ValueError(f"--verify-consensus-seed {verify_seed} is not in the seed list {seeds}")
    if verify_seed is not None and _taken_over(cfg):
        raise ValueError("--verify-consensus-seed needs every arm computed; empty the unchanged_arms lists first")
    ver_c1 = [int(verify_seed)] if (verify_seed is not None and args.suite in ("c1", "all")) else []
    ver_c2 = [int(verify_seed)] if (verify_seed is not None and args.suite in ("c2", "all")) else []
    ver_c3 = [int(verify_seed)] if (verify_seed is not None and args.suite in ("c3", "all")) else []
    any_c1, any_c2, any_c3 = bool(need_c1 or ver_c1), bool(need_c2 or ver_c2), bool(need_c3 or ver_c3)

    # Guard .pt / Phase-0 checks behind active execution (so --suite aggregate never fails! — LG-31).
    # NEVER require or load pre-fix outputs/paper3/p3_suite_b_*/runs/seed_*.json!
    if any_c1 or any_c2 or any_c3 or args.dry_run:
        if not p3_phase0_path.exists():
            raise FileNotFoundError(f"Missing Paper 3 Phase 0 artifact: {p3_phase0_path}")
        if (any_c1 or args.dry_run) and p3_a_ckpt_dir is not None:
            for s in p3_suite_a_checkpoint_seeds(seeds, need_c1, ver_c1, dry_run=bool(args.dry_run)):
                p3_a = p3_a_ckpt_dir / f"seed_{s}.pt"
                if not p3_a.exists():
                    raise FileNotFoundError(f"Missing Paper 3 Suite A T0 UFR checkpoint for seed {s}: {p3_a}")

    if args.dry_run:
        print(
            f"[{exp_cfg['name']}] DRY-RUN PASS: config, zero-leakage, Phase 0 artifact, and "
            f"{len(seeds)} Suite A T0 UFR checkpoints verified (0 stale P3 Suite B JSONs used).",
            flush=True,
        )
        return {"dry_run": True, "zero_leakage": zl_report, "seeds": seeds}

    if any_c1 or any_c2 or any_c3:
        runs_dir.mkdir(parents=True, exist_ok=True)
        _record_start(out_dir, cfg, code, suite=args.suite, seeds=seeds)
        mcfg = cfg["model"]
        hook_layer = int(mcfg["hook_layer"])
        ml_sites = [int(x) for x in mcfg.get("multilayer_sites", [hook_layer])]
        local_only = bool(exp_cfg.get("local_files_only", True))

        runner = CachedTailRunner.from_pretrained(
            str(mcfg["model_id"]),
            hook_layer=hook_layer,
            hook_site=str(mcfg["hook_site"]),
            deeper_layer=int(mcfg["deeper_layer"]),
            cpu_bf16=bool(exp_cfg.get("cpu_bf16", True)),
            local_files_only=local_only,
            num_threads=num_threads,
        )
        expected_softcap = mcfg.get("final_logit_softcapping")
        if expected_softcap is not None:
            assert float(runner.final_logit_softcapping or 0.0) == float(expected_softcap), (
                f"Expected softcap {expected_softcap}, got {runner.final_logit_softcapping}"
            )
        safe_eval = SafeTailEvaluator(
            runner,
            continuation_force_consensus=True,
            continuation_fp32_lm_head=bool(args.force_consensus_evals),
            **p4_guard_settings(cfg),
        )
        # Base continuation logits are cached in the head precision the arms are scored with;
        # --verify-consensus-seed toggles it later through sync_continuation_base_precision.
        cont_fp32 = bool(safe_eval.continuation_fp32_lm_head)

        p3_art = torch.load(p3_phase0_path, map_location="cpu", weights_only=False)
        atom_bank = CuratedAtomBank.from_state_dict(p3_art["atom_bank"])
        w_hook = FrozenWhiteningProjection.from_state_dict(p3_art["whitening_hook_state_dict"])

        whole_c1 = any_c1 and not only  # the radius-only arm needs the hook layer and the primary SAE
        sae_by_layer, control_saes = load_model_saes_from_cfg(cfg, need_multilayer=whole_c1, need_controls=whole_c1)
        active_ml_sites = ml_sites if (whole_c1 and len(ml_sites) > 1) else [hook_layer]

        t0_evo_items = [it for s in SKILL_NAMES for it in (suite_a.evo_v0[s] + suite_a.evo_v1[s])]
        t0_test_items = [it for s in SKILL_NAMES for it in (suite_a.test_std[s] + suite_a.test_para[s])]
        common_splits: dict[str, Any] = {
            "t0_evo": cache_prompt_continuation_split(
                runner, safe_eval, t0_evo_items, w_hook=w_hook, max_length=32, multilayer_sites=active_ml_sites, compute_base_tail=False, tag="t0_evo"
            ),
            "t0_test": cache_prompt_continuation_split(
                runner, safe_eval, t0_test_items, w_hook=w_hook, max_length=44, multilayer_sites=active_ml_sites, compute_base_tail=True, eval_fp32_lm_head=cont_fp32, tag="t0_test"
            ),
            "off_dorm": cache_off_topic_split(
                runner, safe_eval, c1.dormancy_train_texts, w_hook=w_hook, max_length=32, last_k=4, multilayer_sites=active_ml_sites, tag="off_dorm"
            ),
            "off_test_wiki": cache_off_topic_split(
                runner, safe_eval, c1.off_test_texts, w_hook=w_hook, max_length=48, last_k=4, multilayer_sites=active_ml_sites, tag="off_wiki"
            ),
            "integrity_32": cache_integrity_probe(
                runner, safe_eval, c1.integrity_probe_32, w_hook=w_hook, max_length=56, max_target_tokens=6, multilayer_sites=active_ml_sites
            ),
        }
        base_integrity = evaluate_integrity_probe_base(common_splits["integrity_32"])
        shrinkage = float(cfg["routing"]["shrinkage"])
        off_cm = common_splits["off_dorm"]["cache"].content_mask
        bg_by_layer: dict[int, LayerBackgroundStats] = {
            l_idx: fit_layer_background_stats(
                l_idx,
                common_splits["off_dorm"]["h_layers"][l_idx],
                off_cm,
                sae=sae_by_layer[l_idx],
                shrinkage=shrinkage,
                whitening=str(cfg["routing"].get("whitening", "dense")),
            )
            for l_idx in active_ml_sites
        }
        bg_controls: dict[str, LayerBackgroundStats] = {
            cname: fit_layer_background_stats(
                hook_layer,
                common_splits["off_dorm"]["h_layers"][hook_layer],
                off_cm,
                sae=csae,
                shrinkage=shrinkage,
                whitening=str(cfg["routing"].get("whitening", "dense")),
            )
            for cname, csae in control_saes.items()
        }

        if any_c1 or any_c3:
            c1_splits = dict(common_splits)
            for i_t, task in enumerate(c1.tasks, start=1):
                c1_splits[f"t{i_t}_train"] = cache_prompt_continuation_split(
                    runner, safe_eval, task.train, w_hook=w_hook, max_length=int(cfg["suite_c1"]["max_length"]), multilayer_sites=active_ml_sites, compute_base_tail=False, tag=f"c1_t{i_t}_tr"
                )
                c1_splits[f"t{i_t}_test"] = cache_prompt_continuation_split(
                    runner, safe_eval, task.test, w_hook=w_hook, max_length=int(cfg["suite_c1"]["max_length"]), multilayer_sites=active_ml_sites, compute_base_tail=True, eval_fp32_lm_head=cont_fp32, tag=f"c1_t{i_t}_te"
                )
                if bool(p4_controls(cfg)["validation_selection"]):
                    # Stage-2 control (5): validation split, used only for arm / lr selection.
                    c1_splits[f"t{i_t}_val"] = cache_prompt_continuation_split(
                        runner, safe_eval, task.val, w_hook=w_hook, max_length=int(cfg["suite_c1"]["max_length"]), multilayer_sites=active_ml_sites, compute_base_tail=True, eval_fp32_lm_head=cont_fp32, tag=f"c1_t{i_t}_va"
                    )
            m0_base, lg0_base = eval_continuation_split(
                safe_eval, c1_splits["t0_test"], single_mod=None, force_consensus=True, tag="base_t0", return_logits=True
            )
            wk0_base = eval_off_topic_kl(safe_eval, c1_splits["off_test_wiki"], single_mod=None, force_consensus=True, tag="base_wiki")
            assert lg0_base is not None
            base_step0_cache = {
                "t0_metrics": m0_base,
                "t0_logits": lg0_base.detach().clone(),
                "wiki": wk0_base,
                "fp32_lm_head": cont_fp32,
            }

            m_grid_all = sorted(set(int(x) for x in cfg["suite_c1"]["m_grid"]) | {8, 16, 64, 256})
            recruited_atoms: dict[int, list[dict[int, torch.Tensor]]] = {}
            for l_idx in active_ml_sites:
                recruited_atoms[l_idx] = []
                for i_t in range(1, 7):
                    h_tr = _gather_pred_h(c1_splits[f"t{i_t}_train"], l_idx)
                    _, atoms_by_m, _ = recruit_nested_sae_atoms(
                        bg_by_layer[l_idx],
                        sae_by_layer[l_idx],
                        h_tr,
                        m_values=m_grid_all,
                        lambda_bg=float(cfg["routing"]["lambda_bg"]),
                    )
                    recruited_atoms[l_idx].append(atoms_by_m)
            recruited_atoms_controls: dict[str, list[dict[int, torch.Tensor]]] = {}
            for cname, csae in control_saes.items():
                recruited_atoms_controls[cname] = []
                for i_t in range(1, 7):
                    h_tr = _gather_pred_h(c1_splits[f"t{i_t}_train"], hook_layer)
                    _, atoms_by_m, _ = recruit_nested_sae_atoms(
                        bg_controls[cname],
                        csae,
                        h_tr,
                        m_values=(8, 16, 64, 256),
                        lambda_bg=float(cfg["routing"]["lambda_bg"]),
                    )
                    recruited_atoms_controls[cname].append(atoms_by_m)

            if any_c1:
                c1_pad_len = max(
                    [c1_splits["off_dorm"]["cache"].seq_len]
                    + [c1_splits[f"t{i}_train"]["cache"].seq_len for i in range(1, 7)]
                )
                c1_splits["off_dorm_pad"] = _pad_split_to_seq_len(runner, c1_splits["off_dorm"], c1_pad_len)
                for i_t in range(1, 7):
                    c1_splits[f"t{i_t}_train_pad"] = _pad_split_to_seq_len(
                        runner, c1_splits[f"t{i_t}_train"], c1_pad_len
                    )

            for s, is_ver in [(s_, False) for s_ in need_c1] + [(s_, True) for s_ in ver_c1]:
                if is_ver:
                    _enter_strict_policy(safe_eval)
                    sync_continuation_base_precision(safe_eval, c1_splits, base_step0_cache)
                res_c1 = run_suite_c1_seed(
                    s,
                    cfg,
                    runner,
                    safe_eval,
                    sae_by_layer,
                    control_saes,
                    atom_bank,
                    w_hook,
                    c1,
                    c1_splits,
                    bg_by_layer,
                    bg_controls,
                    recruited_atoms,
                    recruited_atoms_controls,
                    base_integrity,
                    base_step0_cache,
                    p3_a_ckpt_dir=p3_a_ckpt_dir,
                )
                res_c1["code"] = code
                c1_inputs = _seed_input_ids(cfg, "C1", s)
                attach_fingerprint(res_c1, _c1_fingerprint(cfg, s, c1_inputs), seed=s)
                res_c1["fingerprint"]["p3_inputs"] = c1_inputs
                if is_ver:
                    _exit_strict_policy(safe_eval, strict_default=bool(args.force_consensus_evals))
                    sync_continuation_base_precision(safe_eval, c1_splits, base_step0_cache)
                    _write_verification(ver_dir, "C1", s, res_c1, runs_dir)
                else:
                    atomic_write_json(runs_dir / f"c1_seed_{s}.json", res_c1)

            for s, is_ver in [(s_, False) for s_ in need_c3] + [(s_, True) for s_ in ver_c3]:
                if is_ver:
                    _enter_strict_policy(safe_eval)
                    sync_continuation_base_precision(safe_eval, c1_splits, base_step0_cache)
                res_c3 = run_suite_c3_seed(
                    s,
                    cfg,
                    runner,
                    safe_eval,
                    c3,
                    c1_splits,
                    bg_by_layer[hook_layer],
                    recruited_atoms[hook_layer],
                    base_integrity,
                    base_step0_cache,
                    c1_runs_dir=(ver_dir if (is_ver and ver_c1) else runs_dir),
                )
                res_c3["code"] = code
                if is_ver:
                    _exit_strict_policy(safe_eval, strict_default=bool(args.force_consensus_evals))
                    sync_continuation_base_precision(safe_eval, c1_splits, base_step0_cache)
                    _write_verification(ver_dir, "C3", s, res_c3, runs_dir)
                else:
                    attach_fingerprint(res_c3, _c3_expected_fp(cfg, s, runs_dir), seed=s)
                    atomic_write_json(runs_dir / f"c3_seed_{s}.json", res_c3)

        if any_c2:
            c2_max_l = int(cfg["suite_c2"]["max_length"])
            c2_splits = dict(common_splits)
            c2_splits["near_miss"] = cache_off_topic_split(
                runner, safe_eval, [nm.prompt for nm in c2.near_miss_probes], w_hook=w_hook, max_length=48, last_k=4, tag="c2_nm"
            )
            all_16 = list(c2.tasks) + list(c2.probe_tasks_t13_t16)
            for i_t, task in enumerate(all_16, start=1):
                c2_splits[f"t{i_t}_train"] = cache_prompt_continuation_split(
                    runner, safe_eval, task.train, w_hook=w_hook, max_length=c2_max_l, compute_base_tail=False, tag=f"c2_t{i_t}_tr"
                )
                c2_splits[f"t{i_t}_test"] = cache_prompt_continuation_split(
                    runner, safe_eval, task.test, w_hook=w_hook, max_length=c2_max_l, compute_base_tail=True, eval_fp32_lm_head=cont_fp32, tag=f"c2_t{i_t}_te"
                )
                c2_splits[f"t{i_t}_para"] = cache_prompt_continuation_split(
                    runner, safe_eval, task.paraphrase_test, w_hook=w_hook, max_length=c2_max_l, compute_base_tail=True, eval_fp32_lm_head=cont_fp32, tag=f"c2_t{i_t}_pa"
                )
            pad_len = max([c2_splits["off_dorm"]["cache"].seq_len] + [c2_splits[f"t{i}_train"]["cache"].seq_len for i in range(1, 13)])
            c2_splits["off_dorm_pad"] = _pad_split_to_seq_len(runner, c2_splits["off_dorm"], pad_len)
            for i_t in range(1, 13):
                c2_splits[f"t{i_t}_train_pad"] = _pad_split_to_seq_len(runner, c2_splits[f"t{i_t}_train"], pad_len)

            c2_atoms_256 = [
                recruit_differential_sae_atoms(
                    bg_by_layer[hook_layer],
                    sae_by_layer[hook_layer],
                    _gather_pred_h(c2_splits[f"t{i_t}_train"], hook_layer),
                    top_m=int(cfg["suite_c2"]["m_atoms"]),
                    lambda_bg=float(cfg["routing"]["lambda_bg"]),
                )[1]
                for i_t in range(1, 13)
            ]
            n16_probe_cache = run_c2_n16_trigger_scaling_probe(
                c2, c2_splits, bg_by_layer[hook_layer], sae_by_layer[hook_layer], cfg["routing"], hook_layer
            )
            for s, is_ver in [(s_, False) for s_ in need_c2] + [(s_, True) for s_ in ver_c2]:
                if is_ver:
                    _enter_strict_policy(safe_eval)
                    sync_continuation_base_precision(safe_eval, c2_splits)
                res_c2 = run_suite_c2_seed(
                    s,
                    cfg,
                    runner,
                    safe_eval,
                    sae_by_layer[hook_layer],
                    c2,
                    c2_splits,
                    bg_by_layer[hook_layer],
                    c2_atoms_256,
                    base_integrity,
                    n16_probe_cache,
                )
                res_c2["code"] = code
                c2_inputs = _seed_input_ids(cfg, "C2", s)
                attach_fingerprint(res_c2, _c2_fingerprint(cfg, s, c2_inputs), seed=s)
                if c2_inputs:
                    res_c2["fingerprint"]["p3_inputs"] = c2_inputs
                if is_ver:
                    _exit_strict_policy(safe_eval, strict_default=bool(args.force_consensus_evals))
                    sync_continuation_base_precision(safe_eval, c2_splits)
                    _write_verification(ver_dir, "C2", s, res_c2, runs_dir)
                else:
                    atomic_write_json(runs_dir / f"c2_seed_{s}.json", res_c2)

    if args.suite in ("aggregate", "all"):
        summary = run_aggregation(
            cfg,
            seeds,
            suite_a,
            zl_report,
            out_dir=out_dir,
            num_threads=num_threads,
            overwrite=bool(args.overwrite),
            summary_dir=_resolve_data_path(cfg, args.summary_dir) if args.summary_dir else None,
            radius_control=None if args.radius_control is None else _load_config_beside(args.radius_control, cfg),
        )
        print(f"[{exp_cfg['name']}] Done in {(time.perf_counter() - t_grand)/60.0:.2f} min.", flush=True)
        return summary
    if only and all((runs_dir / f"c1_seed_{s}.json").exists() for s in seeds):
        src = _unchanged_source(cfg)
        assert src is not None  # checked by _only_arms
        stored_runs = [_read_json_or_none(src[1] / f"c1_seed_{s}.json") or {} for s in seeds]
        reading = radius_control_reading(load_radius_control(cfg, seeds), stored_runs)
        atomic_write_json(out_dir / "radius_control.json", reading)
        print("\n".join(f"[{exp_cfg['name']}] {x}" for x in radius_control_lines(reading)), flush=True)
    print(f"[{exp_cfg['name']}] Suite {args.suite!r} finished in {(time.perf_counter() - t_grand)/60.0:.2f} min.", flush=True)
    return None


__all__ = [
    "C2_ALL_ARM_ORDER",
    "C3_ALL_ARM_ORDER",
    "DEFAULT_SEEDS",
    "FORGET_KL_COLUMN_DEFINITIONS",
    "P4_ALL_CONTROLS_ON",
    "P4_CONTROL_DEFAULTS",
    "FRESH_P3_BASELINE_ARMS",
    "TriggerGatedRadiusOnlyK8",
    "atomic_write_json",
    "build_p4_arg_parser",
    "answer_floors",
    "deviations_from_registered_plan",
    "deviations_of_config",
    "enable_all_controls",
    "p4_controls",
    "summarize_c3_lr_sweep",
    "summarize_dark_matter_with_nulls",
    "sync_continuation_base_precision",
    "validation_select",
    "cache_integrity_probe",
    "cache_off_topic_split",
    "cache_prompt_continuation_split",
    "eval_continuation_split",
    "eval_integrity_probe",
    "eval_off_topic_kl",
    "evaluate_integrity_probe_base",
    "load_model_saes_from_cfg",
    "p3_suite_a_checkpoint_seeds",
    "run_aggregation",
    "run_blind_generation_audit_suite",
    "run_c2_n16_trigger_scaling_probe",
    "run_p4_cli",
    "run_six_task_continual_arm",
    "run_suite_c1_seed",
    "run_suite_c2_seed",
    "run_suite_c3_seed",
    "score_pre_registered_hypotheses",
    "deployed_parameter_count",
    "p4_answer_openings",
    "p4_guard_settings",
    "p4_majority_rule",
    "p4_keep_reproduced_outliers",
    "p4_train_gate",
    "run_wise_task",
    "train_grace_task",
    "train_modular_single_task",
    "train_multilayer_ensemble_task",
    "train_peft_task",
    "train_radius_only_k8_task",
    "train_sae_span_k8_task",
    "train_shared_bank_task",
    "train_wise_task",
    "verify_decay_4tok_parity",
]

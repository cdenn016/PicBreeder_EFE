r"""Paper 3 Suite A (P3-H1..H3): one shared protocol for every model, parameterized by a model spec.

The two Suite A entry points (``scripts/run_p3_suite_a_gemma3.py`` and ``scripts/run_p3_suite_a_gemma2.py``) are
thin wrappers over :func:`run_suite_a`. Everything that determines a result lives here and is identical for both
models; the per-model :class:`SuiteAModelSpec` carries only category (i) items of
``docs/p3-protocol-differences.md``: the model id, the Phase 0 artifact (hook layer, deeper verification layer,
SAE and its ``apply_b_dec`` convention, whitening, probes; the Gemma-2 logit softcap is applied by
``CachedTailRunner`` from the model config), and output names.

The protocol implements the author's decisions of ``docs/stage2-decisions_2026-12-09.md``:

1. Evolution budget $P = 24$ (NEAT population size) and $G = 60$ (outer, live-selected generations) from the YAML
   ``suite_a`` block of either model. Each outer generation runs ``inner_generations`` surrogate-guided NEAT steps
   on the same population of size $P$ and then evaluates ``m_live`` candidates live through the frozen tail; the
   observer update, BALD selection, Loewner check and the lag-10 revisit history all advance once per outer
   generation, so $G$ counts the generations of the registered EFE loop.
2. One evolution algorithm (the live-sensitivity search with its NEAT operators, initial genomes, seed-rotated
   recruitment and annealed dormancy weighting). The Taylor surrogate is retired.
3. One ``observer`` block read from the YAML.
4. $\rho = \mathrm{clamp}(1.5\,\rho_{\mathrm{cal}}, 0.038, 0.15)$ and $\tilde\gamma = \rho_{\mathrm{cal}}$.
5/6. One training recipe per baseline family, a three-point learning-rate grid per arm (soft prompt also two init
   scales), selection on ``val`` with :class:`ValidationEarlyStopper` inside one budget per family.
7. P3-H1 on the fluency-gated lift. 8a. P3-H2 at matched lift against strength-swept static CAA and SAE clamping.
8b. Full P3-H3 including the ``no_eot_v1`` arm. 13. Fixed generation-audit prompts.

Scoring convention used by all three hypothesis scorers (``score_p3_h1``, ``score_p3_h2``, ``score_p3_h3``): the
verdict is ``GO (CONFIRMED)`` when every confirmation clause holds and no kill clause fires, ``NO-GO (REFUTED)``
when any kill clause fires, and ``PARTIAL (CAUTION)`` otherwise. Where the registered plan states a threshold
without a seed count, a confirmation clause must hold on every seed and a kill clause fires when it holds on a
strict majority of seeds.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.config import NEATConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind
from efe_picbreeder.cppn.neat import Speciator
from efe_picbreeder.provenance import code_state, json_sha256
from efe_picbreeder.stats import exact_sign_flip_test
from efe_picbreeder.stats import paired_comparison as _stats_paired_comparison
from efe_picbreeder.stats import paired_t_interval

from llm_efe_picbreeder.diagnostics.compositional_ufr import CrossFamilyTransferAuditor
from llm_efe_picbreeder.diagnostics.diversity_metrics import lag_revisit_rate, summarize_seeds
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
from llm_efe_picbreeder.grafting.baselines_graft import (
    ConditionalCASTBaseline,
    DenseMLPResidualAdapter,
    LoReFTAdapter,
    SphericalLockControl,
    StaticSteeringBaseline,
    UnconstrainedSoftPromptControl,
    compute_off_topic_kl_reg,
)
from llm_efe_picbreeder.grafting.benchmark_suites import (
    SKILL_NAMES,
    PromptContinuationItem,
    SuiteADataset,
    build_suite_a_dataset,
    compute_continuation_metrics,
    compute_kl_divergence,
    compute_me_ppl_and_repetition,
    verify_zero_leakage,
)
from llm_efe_picbreeder.grafting.null_anchor_efe import (
    GraftPragmaticConfig,
    NullAnchorGraftObserver,
    compute_bounded_on_trigger_lift,
    compute_graft_p_nat,
    compute_graft_pragmatic_utility,
    compute_split_prompt_eot,
)
from llm_efe_picbreeder.grafting.p3_suite_b_protocol import refuse_to_replace, repo_rel_posix, same_settings_other_code
from llm_efe_picbreeder.grafting.sae_span_graft import (
    SAESpanResidualGraft,
    SmoothDeadzoneCap,
    compute_dormancy_hinge,
    create_initial_graft_genome,
    port_graft_genome_to_layerized,
    smooth_odd_deadzone,
)
from llm_efe_picbreeder.grafting.stage2_controls import (
    NO_ADAPTER_ARM,
    FrozenBaseAdapter,
    ValidationEarlyStopper,
    audit_suite_leakage_beyond_hashes,
    build_pareto_grid,
    compare_at_matched_lift,
    interpolate_at_lift,
    lift_above_base_block,
    pareto_frontier,
    pareto_record,
    resolve_suite_a_dataset_seed,
)
from llm_efe_picbreeder.grafting.tail_runner import EXACT_MODEL_NOTE, CachedPrefixBatch, CachedTailRunner
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    Track1CircuitEvaluator,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import (
    _reproduce_shared_population,
    analyze_router_modularity_and_maps,
)
from llm_efe_picbreeder.teacher.concept_curator import DiffMeanProbeBank
from llm_efe_picbreeder.teacher.discrete_eot import compute_ngram_repetition
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

# This file lives at <repo>/llm_efe_picbreeder/src/llm_efe_picbreeder/grafting/; outputs stay repo-relative.
REPO_ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = REPO_ROOT / "llm_efe_picbreeder"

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
# Amendment 2026-12-15 (audit P3-12): ``no_eot_pooled_v2`` is a data-matched control for the EoT operator.
# It evolves on both splits (evo0 and evo1), exactly as UFR does, but scores a candidate by the mean of the
# two split scores instead of the EoT aggregate, so it differs from UFR only in the operator. ``no_eot_v1``
# (V=1) remains the registered P3-H3 comparison; the pooled arm is reported beside it.
NO_EOT_POOLED_ARM = "no_eot_pooled_v2"
EVOLVED_ARMS: tuple[str, ...] = ("ufr_efe_graft", "no_eot_v1", NO_EOT_POOLED_ARM, "direct_goal_neat")
ALL_EVAL_ARMS: tuple[str, ...] = HEADLINE_ARMS + ("no_eot_v1", NO_EOT_POOLED_ARM)
# Arms whose on-topic training data is evo0 alone (V=1); every other trained arm uses evo0 + evo1.
TRAIN_EVO0_ONLY_ARMS: frozenset[str] = frozenset({"no_eot_v1"})
TRAINED_BASELINE_ARMS: tuple[str, ...] = (
    "dense_mlp_1216",
    "dense_mlp_9220",
    "loreft_r1",
    "loreft_r4",
    "unconstrained_soft_prompt",
)
SUITE_A_SWEEP_BASELINES = TRAINED_BASELINE_ARMS  # stage 2 --pareto-sweep arms
STATIC_SWEEP_ARMS: tuple[str, ...] = ("static_caa", "static_sae_clamp")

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
AUDITOR_SPECS: tuple[tuple[str, str, int], ...] = (
    ("pythia_160m", "EleutherAI/pythia-160m", 8),
    ("gpt2", "openai-community/gpt2", 8),
)

LEAK_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
    ("win_users", re.compile(r"[A-Za-z]:[\\/]Users", re.IGNORECASE)),
    ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ("sibling_research", re.compile(r"\.\.[\\/]Research", re.IGNORECASE)),
)

# A33: one set of sequence lengths for both models. Prompt+continuation packs are padded only to the longest row,
# so a generous cap costs nothing; ``assert_no_prompt_truncation`` checks that no prompt is cut. Off-topic packs are
# WikiText paragraphs truncated by design to one common length.
MAX_LEN_PROMPT_PACK = 64
MAX_LEN_OFF_PACK = 48
MAX_LEN_INTEGRITY = 64
MAX_TARGET_TOKENS = 4
INTEGRITY_TARGET_TOKENS = 6

# P3-H1 fluency gate (registered: P_nat = 0 and on-topic PPL rise at most 15%). A27: the strict A2 tolerance.
P_NAT_ZERO_TOL = 1e-9
ON_TOPIC_PPL_MAX = 1.15

VERDICT_GO = "GO (CONFIRMED)"
VERDICT_PARTIAL = "PARTIAL (CAUTION)"
VERDICT_NOGO = "NO-GO (REFUTED)"


def _repo_rel_posix(path: Path) -> str:
    return repo_rel_posix(path, REPO_ROOT)


def _nan_from_none(obj: Any) -> Any:
    """Inverse of ``_json_safe`` on numeric payloads: ``None`` becomes NaN recursively, so reloaded metrics stay floats."""
    if obj is None:
        return math.nan
    if isinstance(obj, dict):
        return {k: _nan_from_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_from_none(v) for v in obj]
    return obj


# Seed-JSON blocks that hold only numeric metrics (plus labels); elsewhere ``None`` can be a real sentinel.
_SEED_NUMERIC_BLOCKS = ("arms", "static_strength_sweep", "static_identity_floor", "radial_headroom_ablation", "observer_health", "pareto_sweep")


def _reload_seed_run(sr: dict[str, Any]) -> dict[str, Any]:
    """Map the ``None`` that ``_json_safe`` wrote for non-finite metrics back to NaN in the numeric blocks."""
    for key in _SEED_NUMERIC_BLOCKS:
        if key in sr:
            sr[key] = _nan_from_none(sr[key])
    return sr


def _json_safe(obj: Any) -> Any:
    """Replace non-finite floats by ``None`` (strict JSON) recursively; tensors become lists."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return _json_safe(obj.detach().cpu().tolist())
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    return obj


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, allow_nan=False)
    tmp.replace(path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Versions, model specs and the shared protocol configuration
# ---------------------------------------------------------------------------

# Bump on any change that alters per-seed results; it enters every run fingerprint.
# Bumped for the 2026-12-15 audit fixes (No-EoT off_dorm, own-split gaps, valid-token modularity rows), so the
# run fingerprint rejects seed JSONs produced under the old protocol on resume.
P3_SUITE_A_PROTOCOL_VERSION = "p3_suite_a_protocol/2026-12-20-audit-v5"  # v4: extended static sweep, adaptive halving, identity floor; v5: float32 evaluation
# Static matched-lift sweep (design note docs/p3-11-matched-lift-design_2026-12-20.md)
STATIC_SWEEP_MIN_MULT = 2.0 ** -12
STATIC_IDENTITY_RHO_FRAC = 1e-12
AT_FLOOR_FACTOR = 2.0
# 3: unified protocol (both models). Suite B Gemma-3 requires >= 2; checkpoints written here carry the union of the
# keys both Suite B scripts read (``genome`` and ``genome_dict``, layerized and differentiable DAG states, ...).
P3_SUITE_A_CKPT_VERSION = 3


@dataclass(frozen=True)
class SuiteAModelSpec:
    """Category (i) items only: everything here is fixed by the model, its SAE or the output layout.

    Hook layer, deeper verification layer, SAE identity and ``apply_b_dec`` are read from the Phase 0 artifact at
    run time and checked against ``expected_hook_layer`` / ``expected_deeper_layer``.
    """

    key: str
    model_id: str
    display_name: str
    sae_label: str
    phase0_artifact_rel: str  # relative to PKG_ROOT
    output_dir_rel: str  # relative to PKG_ROOT
    default_config_rel: str  # relative to PKG_ROOT
    report_filename: str
    figure_filename: str
    expected_hook_layer: int
    expected_deeper_layer: int
    final_logit_softcapping: float | None
    script_name: str
    script_version: str

    @property
    def phase0_artifact_path(self) -> Path:
        return PKG_ROOT / self.phase0_artifact_rel

    @property
    def output_dir(self) -> Path:
        return PKG_ROOT / self.output_dir_rel

    @property
    def default_config_path(self) -> Path:
        return PKG_ROOT / self.default_config_rel

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


GEMMA3_1B_SPEC = SuiteAModelSpec(
    key="gemma3_1b",
    model_id="google/gemma-3-1b-pt",
    display_name="Gemma-3-1B",
    sae_label="Gemma Scope 2 16k",
    phase0_artifact_rel="outputs/paper3/p3_phase0_sanity/gemma3_1b_artifacts.pt",
    output_dir_rel="outputs/paper3/p3_suite_a_gemma3_1b",
    default_config_rel="configs/p3_gemma3_1b_full.yaml",
    report_filename="P3_SUITE_A_GEMMA3_REPORT.md",
    figure_filename="p3_suite_a_gemma3.png",
    expected_hook_layer=17,
    expected_deeper_layer=22,
    final_logit_softcapping=None,
    script_name="run_p3_suite_a_gemma3",
    script_version="unset",
)
GEMMA2_2B_SPEC = SuiteAModelSpec(
    key="gemma2_2b",
    model_id="google/gemma-2-2b",
    display_name="Gemma-2-2B",
    sae_label="Matryoshka 32k",
    phase0_artifact_rel="outputs/paper3/p3_phase0_sanity/gemma2_2b_artifacts.pt",
    output_dir_rel="outputs/paper3/p3_suite_a_gemma2_2b",
    default_config_rel="configs/p3_gemma2_2b_full.yaml",
    report_filename="P3_SUITE_A_GEMMA2_REPORT.md",
    figure_filename="p3_suite_a_gemma2.png",
    expected_hook_layer=20,
    expected_deeper_layer=24,
    final_logit_softcapping=30.0,
    script_name="run_p3_suite_a_gemma2",
    script_version="unset",
)

# Baseline training recipes: one per arm family, shared by both models (decisions 5 and 6). The structural items
# below are fixed in code; the learning-rate centers, the grid, the batch size and the step budget are read from
# the YAML ``suite_a.baselines`` block. Choices per hyperparameter (A2 = old Gemma-2 script, A3 = old Gemma-3):
#   schedule        constant for every family (decision 5; A2's cosine decay is dropped, A3 already constant).
#   batch           32 prompts (A3) for every family: the train pool is 128 prompts, and the lr grid absorbs the
#                   change in gradient noise relative to A2's 16.
#   grad clip       2.0 for every family (A3; A2 used 5.0 for the soft prompt only, an outlier among the arms).
#   non-finite      skip the step and count it (A2 behavior, A23) for every family.
#   dense MLP       cold-start leaky STE 0.25 during training and exactly 0.0 at evaluation (A3); last router layer
#                   scaled x3 at init (A3); dormancy hinge margin 0.08, tail threshold 0.10, weights 1.0 and 0.5
#                   (A3), so the dense twins see the same off-topic pressure scale as the evolved graft's surrogate.
#   LoReFT          off-topic KL batch 16 (A3) with weight 1.0 (both scripts).
#   soft prompt     pure CE, hidden width 32 (both scripts); init scale is searched over {0.1, 0.5} (A2, A3).
#   lr centers      the geometric mean of the A2 and A3 values, so that the x1/3..x3 grid brackets both previous
#                   settings: dense sqrt(0.025*0.02)=0.022; LoReFT r1 sqrt(3e-3*5e-4)=1.2e-3, r4 sqrt(3e-3*3e-4)
#                   =9.5e-4; soft prompt sqrt(0.08*0.15)=0.11.
BASELINE_RECIPES: dict[str, dict[str, Any]] = {
    "dense_mlp": {
        "optimizer": "adam",
        "schedule": "constant",
        "grad_clip": 2.0,
        "leaky_ste_eps_train": 0.25,
        "last_layer_init_mult": 3.0,
        "dorm_margin": 0.08,
        "dorm_tail_threshold": 0.10,
        "lambda_dorm": 1.0,
        "lambda_tail": 0.5,
    },
    "loreft": {
        "optimizer": "adam",
        "schedule": "constant",
        "grad_clip": 2.0,
        "off_batch_size": 16,
        "lambda_off_kl": 1.0,
    },
    "soft_prompt": {
        "optimizer": "adam",
        "schedule": "constant",
        "grad_clip": 2.0,
        "hidden_dim": 32,
    },
}
ARM_FAMILY: dict[str, str] = {
    "dense_mlp_1216": "dense_mlp",
    "dense_mlp_9220": "dense_mlp",
    "loreft_r1": "loreft",
    "loreft_r4": "loreft",
    "unconstrained_soft_prompt": "soft_prompt",
}


@dataclass(frozen=True)
class BaselineSearchConfig:
    """Learning-rate grid, step budget and batch size for one trained arm (read from YAML)."""

    arm: str
    family: str
    lr_center: float
    lr_grid_mults: tuple[float, ...]
    budget: int
    batch_size: int
    init_scales: tuple[float, ...] = ()

    def candidates(self) -> list[dict[str, float]]:
        """Grid points in a fixed order (lr ascending, then init scale as listed)."""
        out: list[dict[str, float]] = []
        for m in self.lr_grid_mults:
            lr = float(self.lr_center) * float(m)
            if self.init_scales:
                out.extend({"lr": lr, "lr_mult": float(m), "init_scale": float(s)} for s in self.init_scales)
            else:
                out.append({"lr": lr, "lr_mult": float(m)})
        return out


@dataclass(frozen=True)
class SuiteAProtocolConfig:
    """Every protocol setting that is shared by both models. Built only by :func:`build_protocol_config`."""

    seeds: tuple[int, ...]
    num_threads: int
    population_size: int  # P (registered)
    outer_generations: int  # G (registered)
    inner_generations: int
    m_live: int
    live_parents: int
    rho_cap_scale: float
    rho_cap_min: float
    rho_cap_max: float
    tau_gate: float
    delta_dz: float
    observer: dict[str, Any]
    static_strength_mults: tuple[float, ...]
    val_criterion: str
    val_stop_every: int
    val_stop_patience: int | None
    baselines: dict[str, BaselineSearchConfig]
    gen_max_new_tokens: int
    # P3-11 rounding test (2026-12-20): every reported metric is computed by a separate frozen model in this dtype.
    # BF16 evaluation adds a KL floor of about 4e-4 to any residual edit, so "float32" is the pure path.
    eval_dtype: str = "float32"
    # Residuals of the evolution prompts to which the static CAA vectors and the CAST conditions are fitted:
    # "continuation" (registered) takes the last four tokens, i.e. the reference continuation; "content" takes every
    # content token, prompt included, on which the arms act (as the task vectors of Suite B2).
    steering_fit_tokens: str = "continuation"
    # Whether the functional modularity of the evolved graph counts output nodes that lie in a hidden layer of the
    # layered form as hidden units (registered).
    count_output_nodes_as_hidden: bool = True
    # Tokens (start token included) that the generation audit keeps of a prompt. The auditors score the whole prompt with
    # the completion, and one of the 16 prompts has 67 tokens, so at 64 (registered) its last three are never generated from.
    gen_max_prompt_length: int = 64
    # The released model instead of the loader of the stored runs (``CachedTailRunner.from_pretrained(exact=True)``).
    exact_model: bool = False
    # Corrections of the registered measurements and scoring rules; the first value of each is the registered one.
    paraphrase_items: str = "disjoint"  # "same_as_test_std": test_para rewords the items of test_std
    ppl_pooling: str = "split_mean"  # "pooled": on-topic PPL ratio from the pooled NLL difference of the test halves
    p_nat_unit: str = "pack"  # "prompt": P_nat per prompt, then averaged, so that a collapsed subset is not averaged away
    h1_fluency_source: str = "target_tokens"  # "off_topic": the P3-H1 gate reads the WikiText perplexity ratio
    h1_collapse_rule: str = "absolute"  # "excess_over_base": the 15% limit applies to the rate above the unedited model's
    collapse_nll_scope: str = "prompt_and_completion"  # "completion": auditor NLL of the generated tokens only
    h3_win_needs_positive_para_lift: bool = False  # a zero paraphrase gap without a positive lift is no win
    extra: dict[str, Any] = field(default_factory=dict)

    def rho_cap(self, rho_cal: float) -> float:
        r"""Radial cap $\rho = \mathrm{clamp}(s\,\rho_{\mathrm{cal}}, \rho_{\min}, \rho_{\max})$ (decision 4)."""
        return compute_rho_cap(rho_cal, scale=self.rho_cap_scale, lo=self.rho_cap_min, hi=self.rho_cap_max)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["baselines"] = {k: asdict(v) for k, v in self.baselines.items()}
        return d

    def fingerprint_dict(self) -> dict[str, Any]:
        """Everything that changes per-seed results (seeds and thread count excluded).

        ``steering_fit_tokens``, ``count_output_nodes_as_hidden``, ``gen_max_prompt_length`` and ``exact_model`` enter only
        when they are not the registered settings, so that stored fingerprints still match.
        """
        d = self.to_dict()
        d.pop("seeds")
        d.pop("num_threads")
        if d["steering_fit_tokens"] == STEERING_FIT_TOKENS[0]:
            d.pop("steering_fit_tokens")
        if d["count_output_nodes_as_hidden"]:
            d.pop("count_output_nodes_as_hidden")
        if d["gen_max_prompt_length"] == 64:
            d.pop("gen_max_prompt_length")
        if not d["exact_model"]:
            d.pop("exact_model")
        for key in ("paraphrase_items", "ppl_pooling", "p_nat_unit", "h1_fluency_source"):
            if d[key] == CORRECTABLE_SETTINGS[key][0]:
                d.pop(key)
        for key in ("h1_collapse_rule", "collapse_nll_scope", "h3_win_needs_positive_para_lift"):
            d.pop(key)  # read only when the stored per-seed results are scored
        return d


def compute_rho_cap(rho_cal: float, *, scale: float = 1.5, lo: float = 0.038, hi: float = 0.15) -> float:
    r"""$\rho = \min(\rho_{\max}, \max(\rho_{\min}, s\,\rho_{\mathrm{cal}}))$; the steering gain is $\tilde\gamma = \rho_{\mathrm{cal}}$."""
    return float(min(float(hi), max(float(lo), float(scale) * float(rho_cal))))


def compute_gamma_tilde(rho_cal: float) -> float:
    r"""Steering gain $\tilde\gamma = \rho_{\mathrm{cal}}$ (decision 4, both models)."""
    return float(rho_cal)


_REQUIRED_OBSERVER_KEYS: tuple[str, ...] = (
    "delta_0", "n_null", "num_features", "lengthscales", "prior_precision", "sigma0_sq", "alpha_jit",
    "lambda_kl", "lambda_conn", "s_lift", "min_floor_weight", "lambda_epi_start", "lambda_epi_end", "boltzmann_beta",
)


def _req(block: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in block or block[key] is None:
        raise KeyError(f"P3 Suite A config: required key '{where}.{key}' is missing (the YAML is authoritative)")
    return block[key]


def build_protocol_config(cfg: Mapping[str, Any], *, overrides: Mapping[str, Any] | None = None) -> SuiteAProtocolConfig:
    """Read the shared Suite A protocol from a P3 YAML dict. Every protocol key is required (no silent fallback).

    ``overrides`` (CLI) may set ``seeds``, ``num_threads``, ``outer_generations``, ``inner_generations``,
    ``population_size``, ``m_live``, ``gen_max_new_tokens``, ``val_stop_every`` and ``val_stop_patience``.
    """
    ov = {k: v for k, v in (overrides or {}).items() if v is not None}
    exp = cfg.get("experiment", {}) or {}
    sa = _req(cfg, "suite_a", "<root>")
    gr = _req(cfg, "graft", "<root>")
    ob = _req(cfg, "observer", "<root>")
    observer: dict[str, Any] = {}
    for k in _REQUIRED_OBSERVER_KEYS:
        v = _req(ob, k, "observer")
        if k == "lengthscales":
            observer[k] = [float(x) for x in v]
        elif k in ("n_null", "num_features"):
            observer[k] = int(v)
        else:
            observer[k] = float(v)
    bl = _req(sa, "baselines", "suite_a")
    grid = tuple(float(x) for x in _req(bl, "lr_grid_mults", "suite_a.baselines"))
    bsz = int(_req(bl, "batch_size", "suite_a.baselines"))
    dense = _req(bl, "dense_mlp", "suite_a.baselines")
    lore = _req(bl, "loreft", "suite_a.baselines")
    spb = _req(bl, "soft_prompt", "suite_a.baselines")
    baselines = {
        "dense_mlp_1216": BaselineSearchConfig("dense_mlp_1216", "dense_mlp", float(_req(dense, "lr_center", "suite_a.baselines.dense_mlp")), grid, int(_req(dense, "budget", "suite_a.baselines.dense_mlp")), bsz),
        "dense_mlp_9220": BaselineSearchConfig("dense_mlp_9220", "dense_mlp", float(dense["lr_center"]), grid, int(dense["budget"]), bsz),
        "loreft_r1": BaselineSearchConfig("loreft_r1", "loreft", float(_req(lore, "lr_center_r1", "suite_a.baselines.loreft")), grid, int(_req(lore, "budget", "suite_a.baselines.loreft")), bsz),
        "loreft_r4": BaselineSearchConfig("loreft_r4", "loreft", float(_req(lore, "lr_center_r4", "suite_a.baselines.loreft")), grid, int(lore["budget"]), bsz),
        "unconstrained_soft_prompt": BaselineSearchConfig(
            "unconstrained_soft_prompt", "soft_prompt", float(_req(spb, "lr_center", "suite_a.baselines.soft_prompt")), grid,
            int(_req(spb, "budget", "suite_a.baselines.soft_prompt")), bsz,
            init_scales=tuple(float(x) for x in _req(spb, "init_scales", "suite_a.baselines.soft_prompt")),
        ),
    }
    crit = str(_req(sa, "val_criterion", "suite_a"))
    if crit not in ("gated_lift", "lift"):
        raise ValueError(f"suite_a.val_criterion must be 'gated_lift' or 'lift', got {crit!r}")
    pat_raw = ov.get("val_stop_patience", _req(sa, "val_stop_patience", "suite_a"))
    patience = int(pat_raw) if int(pat_raw) > 0 else None
    proto = SuiteAProtocolConfig(
        seeds=tuple(int(s) for s in ov.get("seeds", exp.get("seeds", DEFAULT_SEEDS))),
        num_threads=int(ov.get("num_threads", exp.get("num_threads", 6))),
        population_size=int(ov.get("population_size", _req(sa, "population_size", "suite_a"))),
        outer_generations=int(ov.get("outer_generations", _req(sa, "outer_generations", "suite_a"))),
        inner_generations=int(ov.get("inner_generations", _req(sa, "inner_generations", "suite_a"))),
        m_live=int(ov.get("m_live", _req(sa, "m_live", "suite_a"))),
        live_parents=int(_req(sa, "live_parents", "suite_a")),
        rho_cap_scale=float(_req(sa, "rho_cap_scale", "suite_a")),
        rho_cap_min=float(_req(sa, "rho_cap_min", "suite_a")),
        rho_cap_max=float(_req(sa, "rho_cap_max", "suite_a")),
        tau_gate=float(_req(gr, "tau_gate", "graft")),
        delta_dz=float(_req(gr, "delta_dz", "graft")),
        observer=observer,
        static_strength_mults=tuple(float(x) for x in _req(sa, "static_strength_mults", "suite_a")),
        val_criterion=crit,
        val_stop_every=int(ov.get("val_stop_every", _req(sa, "val_stop_every", "suite_a"))),
        val_stop_patience=patience,
        baselines=baselines,
        gen_max_new_tokens=int(ov.get("gen_max_new_tokens", _req(sa, "gen_max_new_tokens", "suite_a"))),
        eval_dtype=str(sa.get("eval_dtype", "float32")),
        steering_fit_tokens=str(sa.get("steering_fit_tokens", STEERING_FIT_TOKENS[0])),
        count_output_nodes_as_hidden=bool(sa.get("count_output_nodes_as_hidden", True)),
        gen_max_prompt_length=int(sa.get("gen_max_prompt_length", 64)),
        exact_model=bool(exp.get("exact_model", False)),
        h3_win_needs_positive_para_lift=bool(sa.get("h3_win_needs_positive_para_lift", False)),
        **{k: str(sa.get(k, v[0])) for k, v in CORRECTABLE_SETTINGS.items()},
    )
    for key, allowed in CORRECTABLE_SETTINGS.items():
        if getattr(proto, key) not in allowed:
            raise ValueError(f"suite_a.{key} must be one of {allowed}, got {getattr(proto, key)!r}")
    if proto.eval_dtype not in EVAL_DTYPES:
        raise ValueError(f"suite_a.eval_dtype must be one of {sorted(EVAL_DTYPES)}, got {proto.eval_dtype!r}")
    if proto.steering_fit_tokens not in STEERING_FIT_TOKENS:
        raise ValueError(f"suite_a.steering_fit_tokens must be one of {STEERING_FIT_TOKENS}, got {proto.steering_fit_tokens!r}")
    if proto.outer_generations < 1 or proto.population_size < 2 or proto.inner_generations < 1 or proto.m_live < 1:
        raise ValueError("suite_a evolution budget must be positive (population_size >= 2)")
    if any(not (math.isfinite(m) and m > 0.0) for m in proto.static_strength_mults):
        raise ValueError("suite_a.static_strength_mults must be finite and positive")
    return proto


# Splits read by the evaluation functions (evaluate_arm_uniform, the static sweep and identity floor, the radial headroom
# ablation). Under ``eval_dtype="float32"`` these are re-cached by the float32 evaluation model; the training splits
# (off_evo*, off_dorm, evo_all, a_val) stay with the BF16 model that runs evolution and baseline training.
EVAL_DTYPES: dict[str, torch.dtype] = {"float32": torch.float32, "bfloat16": torch.bfloat16}
STEERING_FIT_TOKENS: tuple[str, ...] = ("continuation", "content")  # the first is the registered setting
CORRECTABLE_SETTINGS: dict[str, tuple[str, str]] = {  # (registered, corrected)
    "paraphrase_items": ("disjoint", "same_as_test_std"),
    "ppl_pooling": ("split_mean", "pooled"),
    "p_nat_unit": ("pack", "prompt"),
    "h1_fluency_source": ("target_tokens", "off_topic"),
    "h1_collapse_rule": ("absolute", "excess_over_base"),
    "collapse_nll_scope": ("prompt_and_completion", "completion"),
}
EVAL_PC_SPLITS: tuple[str, ...] = ("evo0", "evo1", "test_std", "test_para", "comp_dual", "comp_decoy")
EVAL_OFF_SPLITS: tuple[str, ...] = ("off_test_wiki", "off_test_unrel")


# Mutable runtime view (graft thresholds and observer weights) consumed by the pipeline functions below; set once
# per run by ``configure_runtime`` from the protocol config.
_RT: dict[str, Any] = {"graft": {"tau_gate": 0.15, "delta_dz": 0.05}, "observer": {}}


def configure_runtime(proto: SuiteAProtocolConfig) -> dict[str, Any]:
    """Install the protocol's graft thresholds and observer weights into the module runtime view."""
    _RT["graft"] = {"tau_gate": float(proto.tau_gate), "delta_dz": float(proto.delta_dz)}
    _RT["observer"] = dict(proto.observer)
    return {"graft": dict(_RT["graft"]), "observer": dict(_RT["observer"])}


def _git_commit_short() -> str:
    """Commit of the code that runs: that of the start of the script, also after the checkout has moved on."""
    return str(code_state(REPO_ROOT)["git_commit"])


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


def fingerprint_matches(stored: dict[str, Any] | None, current: dict[str, Any], *, ignore_code: bool = False) -> tuple[bool, str]:
    """Compare a stored payload fingerprint against the current run's. Returns (ok, human-readable reason).

    ``ignore_code``: accept a file whose settings are the same and whose git commit is another one.
    """
    if not stored or "sha256" not in stored:
        return False, "no fingerprint in payload (pre-fix / legacy run)"
    if stored.get("sha256") == current.get("sha256"):
        return True, "fingerprint match"
    if ignore_code and same_settings_other_code(stored, current):
        return True, f"same settings, code of commit {str(stored.get('git_commit'))[:8]}"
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
    deeper_layer: int,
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
    deeper_layer: int,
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
    deeper_layer: int,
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
        b_lp_ev = sub_ev.base_log_probs
        if b_lp_ev is None:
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
            g_lp = F.log_softmax(out_act.logits.float(), dim=-1)
            m_act = compute_continuation_metrics(
                sub_act.base_logits,
                out_act.logits,
                tgt_ev.index_select(0, act_ev_idx),
                pv_ev.index_select(0, act_ev_idx),
                log_probs=(b_lp_ev.index_select(0, act_ev_idx), g_lp),
            )
            lifts_on[act_ev_idx] = m_act["per_prompt_lift"].float()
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
            lps = None if sub_ov.base_log_probs is None else (sub_ov.base_log_probs, F.log_softmax(out_ov.logits.detach().float(), dim=-1))
            kl_dict = compute_kl_divergence(sub_ov.base_logits, out_ov.logits, sub_ov.valid_last_k_mask, log_probs=lps)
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
        # (equals exact 1.0 once all K=8 skills are active, so there is zero dilution at skill-recruiting steps!)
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
    outer_gens: int,
    inner_gens: int,
    pop_size: int,
    m_live: int,
    num_parents: int,
    deeper_layer: int,
) -> dict[str, Any]:
    r"""Run closed-loop live frozen-tail NEAT evolution for ``ufr_efe_graft``, ``no_eot_v1`` or ``direct_goal_neat``.

    One algorithm for every model (decision 2). The budget is $P$ = ``pop_size`` genomes and $G$ = ``outer_gens``
    live-selected generations; each outer generation first runs ``inner_gens`` NEAT steps scored by the
    live-tail-measured causal sensitivities (``score_inner_population_causal``) on the same population of size $P$,
    then evaluates ``m_live`` candidates live through the frozen tail and selects ``num_parents`` of them (BALD for
    the EFE arms, elitist for Direct NEAT). Observer weights come from the YAML ``observer`` block via ``_RT``.
    """
    t0 = time.perf_counter()
    is_efe = arm_name in ("ufr_efe_graft", "no_eot_v1", NO_EOT_POOLED_ARM)
    use_eot = arm_name == "ufr_efe_graft"  # the pooled arm sees two splits but averages them (no EoT)
    ocfg_rt = _RT["observer"]
    tau_gate_rt = float(_RT["graft"]["tau_gate"])
    delta_dz_rt = float(_RT["graft"]["delta_dz"])
    lambda_conn = float(ocfg_rt["lambda_conn"]) if is_efe else 0.0
    lambda_epi_start = float(ocfg_rt["lambda_epi_start"]) if is_efe else 0.0
    lambda_epi_end = float(ocfg_rt["lambda_epi_end"]) if is_efe else 0.0
    s_lift_rt = float(ocfg_rt["s_lift"])
    min_floor_rt = float(ocfg_rt["min_floor_weight"])

    evo_splits = [evo0, evo1] if arm_name != "no_eot_v1" else [evo0]
    off_splits = [off_evo0, off_evo1] if arm_name != "no_eot_v1" else [off_evo0]
    sens_splits = [sens0, sens1] if arm_name != "no_eot_v1" else [sens0]
    # V=1 halves the on-topic evolution data by definition; the off-topic dormancy pool is not part of that
    # definition, so No-EoT keeps it and differs from UFR only in the EoT operator and the on-topic split.
    extra_off_for_inner = off_dorm

    k_atoms = atom_bank.num_atoms
    r_in = int(w_hook.d_out)
    rng_offset = {"ufr_efe_graft": 101, "direct_goal_neat": 202, NO_EOT_POOLED_ARM: 404}.get(arm_name, 303)
    rng = random.Random(int(seed) + rng_offset)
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

    ocfg = ocfg_rt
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
                tau_gate=tau_gate_rt,
                delta_dz=delta_dz_rt,
                s_lift=s_lift_rt,
                min_floor_weight=min_floor_rt,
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
            tau_gate=tau_gate_rt,
            delta_dz=delta_dz_rt,
            s_lift=s_lift_rt,
            min_floor_weight=min_floor_rt,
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
                tau_gate=tau_gate_rt,
                delta_dz=delta_dz_rt,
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
                beta=float(ocfg["boltzmann_beta"]),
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
        tau_gate=tau_gate_rt,
        delta_dz=delta_dz_rt,
        s_lift=s_lift_rt,
        min_floor_weight=min_floor_rt,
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
            tau_gate=tau_gate_rt,
            delta_dz=delta_dz_rt,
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
# Baseline Builders & Trainers (Arms 3..11): one recipe per family, lr grid selected on val (decisions 5, 6)
# ---------------------------------------------------------------------------


def gated_lift(lift: float, p_nat: float, ppl_ratio: float) -> float:
    r"""P3-H1 statistic (decision 7): $\Delta\ell$ if $P_{\mathrm{nat}} = 0$ and $\mathrm{PPL}_{\mathrm{on}}$ ratio $\le 1.15$, else 0.

    $P_{\mathrm{nat}} = 0$ is tested as $P_{\mathrm{nat}} \le 10^{-9}$ (A27). Any non-finite input gives 0.
    """
    vals = (float(lift), float(p_nat), float(ppl_ratio))
    if not all(math.isfinite(v) for v in vals):
        return 0.0
    return float(lift) if (float(p_nat) <= P_NAT_ZERO_TOL and float(ppl_ratio) <= ON_TOPIC_PPL_MAX) else 0.0


def _pack_p_nat(logits: torch.Tensor, pv: torch.Tensor, graft_nll: float) -> float:
    r"""$P_{\mathrm{nat}}$ of a scored pack from its mean graft NLL and mean next-token entropy on valid targets."""
    g_lp = F.log_softmax(logits.float(), dim=-1)
    g_ent = -(g_lp.exp() * g_lp).sum(dim=-1)  # (B, k)
    pv_f = pv.float()
    mean_ent = float(((g_ent * pv_f).sum() / pv_f.sum().clamp_min(1.0)).item())
    return float(
        compute_graft_p_nat(
            nll_graft=torch.tensor([float(graft_nll)]),
            next_token_entropy=torch.tensor([mean_ent]),
            config=GraftPragmaticConfig(nu_hi=8.0),
        ).item()
    )


def prompt_p_nat(logits: torch.Tensor, target_ids: torch.Tensor, pv: torch.Tensor) -> float:
    r"""Mean over prompts of $P_{\mathrm{nat}}$ of each prompt's own NLL and next-token entropy (positive if any breaches)."""
    g_lp = F.log_softmax(logits.float(), dim=-1)  # (B, k, V)
    m = pv.float()
    n = m.sum(dim=1).clamp_min(1.0)
    nll = -(torch.gather(g_lp, -1, target_ids.unsqueeze(-1)).squeeze(-1) * m).sum(dim=1) / n  # (B,)
    ent = (-(g_lp.exp() * g_lp).sum(dim=-1) * m).sum(dim=1) / n  # (B,)
    return float(compute_graft_p_nat(nll_graft=nll, next_token_entropy=ent, config=GraftPragmaticConfig(nu_hi=8.0)).mean().item())


def pooled_ppl_ratio(packs: Sequence[tuple[float, float, int]]) -> float:
    r"""$\exp$ of the token-weighted mean NLL difference of ``(base_nll, graft_nll, n_tokens)`` packs."""
    diff = sum((g - b) * n for b, g, n in packs) / max(1, sum(n for _, _, n in packs))
    return float(math.exp(max(-20.0, min(20.0, diff))))


def _module_forward(module: nn.Module, cache: Any) -> torch.Tensor:
    """Grafted hidden state of any trained arm on a cached batch (dense adapters use the detailed path with h_norm)."""
    if isinstance(module, DenseMLPResidualAdapter):
        return module.forward_detailed(cache.hidden_at_hook, cache.content_mask, h_norm=cache.h_norm).h_grafted
    return module(cache.hidden_at_hook, cache.content_mask)


def _suite_a_val_score_fn(
    runner: Any, val_split: dict[str, Any], module: nn.Module, *, criterion: str = "gated_lift"
) -> Callable[[], float]:
    r"""Held-out ``val`` score used for every trained arm's step and hyperparameter selection (never test).

    ``lift``: mean log-prob lift $\overline{\Delta\ell}$ over the frozen base. ``gated_lift`` (YAML default): the
    same lift when the P3-H1 fluency gate holds on ``val``, else 0, so each arm (the soft-prompt control included)
    is tuned for the statistic the hypotheses judge it on.
    """

    @torch.no_grad()
    def _fn() -> float:
        c = val_split["cache"]
        lg = runner.forward_tail(_module_forward(module, c), c, position_indices=val_split["pp"]).logits.float()
        base_lg = c.base_logits if getattr(c, "base_logits", None) is not None else val_split["base_logits"]
        cm = compute_continuation_metrics(base_lg, lg, val_split["tgt"], val_split["pv"])
        lift = float(cm["mean_logprob_lift"])
        if criterion == "lift":
            return lift
        return gated_lift(lift, _pack_p_nat(lg, val_split["pv"], float(cm["graft_nll"])), float(cm["ppl_ratio"]))

    return _fn


def _arm_seed_offsets(arm: str) -> tuple[int, int]:
    """(module init seed offset, minibatch generator seed offset); the A3 offsets, identical across grid points."""
    return {
        "dense_mlp_1216": (17, 101),
        "dense_mlp_9220": (31, 202),
        "loreft_r1": (19, 401),
        "loreft_r4": (76, 404),
        "unconstrained_soft_prompt": (777, 777),
    }[arm]


def train_baseline_arm(
    arm: str,
    module: nn.Module,
    runner: Any,
    train_pack: dict[str, Any],
    off_pack: dict[str, Any] | None,
    *,
    lr: float,
    steps: int,
    batch_size: int,
    seed: int,
    stopper: ValidationEarlyStopper | None = None,
) -> dict[str, Any]:
    r"""Train one baseline arm with its family recipe (``BASELINE_RECIPES``) on the Suite A training split.

    Loss: masked continuation CE, plus for dense MLPs $\lambda_d L_{\mathrm{dorm}} + \lambda_t L_{\mathrm{tail}}$ on
    the off-topic dormancy pool and for LoReFT $\lambda_{\mathrm{off}}\,\mathrm{KL}(p_{\mathrm{base}} \| p_{\mathrm{adapter}})$
    on an off-topic minibatch. Adam with a constant learning rate, gradient clip, and a skipped (counted) step when
    the loss or the clipped gradient norm is non-finite (A23). With ``stopper`` the update count is selected on
    ``val`` and the best parameters are restored; without it the arm trains exactly ``steps`` updates.
    """
    family = ARM_FAMILY[arm]
    rec = BASELINE_RECIPES[family]
    t0 = time.perf_counter()
    _, gen_off = _arm_seed_offsets(arm)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + gen_off)
    c_evo = train_pack["cache"]
    pp_evo, pv_evo, tgt_evo = train_pack["pp"], train_pack["pv"], train_pack["tgt"]
    c_off = off_pack["cache"] if off_pack is not None else None
    if family == "dense_mlp":
        module.cap.leaky_ste_eps = float(rec["leaky_ste_eps_train"])  # cold-start STE during training only
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(lr))
    skipped = 0
    n_upd = 0
    init_ce: float | None = None
    final_ce: float | None = None
    if stopper is not None:
        stopper.start()
    for _st in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        idx = torch.randperm(int(c_evo.batch_size), generator=gen)[: int(batch_size)]
        sub = c_evo.slice_batch(idx)
        out = runner.forward_tail(_module_forward(module, sub), sub, position_indices=pp_evo.index_select(0, idx))
        lg = out.logits.float()
        t_sub = tgt_evo.index_select(0, idx)
        pv_sub = pv_evo.index_select(0, idx).float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t_sub.reshape(-1), reduction="none").reshape_as(t_sub)
        loss_ce = (ce * pv_sub).sum() / pv_sub.sum().clamp_min(1.0)
        loss = loss_ce
        if family == "dense_mlp":
            assert c_off is not None
            f_off = module.compute_router_outputs(c_off.hidden_at_hook)
            l_dorm = compute_dormancy_hinge(f_off, c_off.content_mask, tau_margin=float(rec["dorm_margin"]))
            off_exc = F.relu(f_off.abs() - float(rec["dorm_tail_threshold"])) * c_off.content_mask.unsqueeze(-1).float()
            l_tail = (off_exc.amax(dim=(0, 1)) ** 2).mean()
            loss = loss + float(rec["lambda_dorm"]) * l_dorm + float(rec["lambda_tail"]) * l_tail
        elif family == "loreft":
            assert c_off is not None
            oidx = torch.randperm(int(c_off.batch_size), generator=gen)[: int(rec["off_batch_size"])]
            osub = c_off.slice_batch(oidx)
            o_out = runner.forward_tail(module(osub.hidden_at_hook, osub.content_mask), osub, last_k=4, gather_valid_last_k=True)
            loss = loss + float(rec["lambda_off_kl"]) * compute_off_topic_kl_reg(osub.base_log_probs, o_out.logits, osub.valid_last_k_mask)
        if not bool(torch.isfinite(loss.detach()).all().item()):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm=float(rec["grad_clip"]))
        if not bool(torch.isfinite(torch.as_tensor(gnorm)).all().item()):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        n_upd += 1
        ce_v = float(loss_ce.detach().item())
        init_ce = ce_v if init_ce is None else init_ce
        final_ce = ce_v
        if stopper is not None and stopper.after_update(n_upd):
            break
    sel = stopper.finish(n_upd) if stopper is not None else ValidationEarlyStopper.disabled_record("fixed_steps")
    if family == "dense_mlp":
        module.cap.leaky_ste_eps = 0.0  # exact Theorem 2 C^1 deadzone at evaluation
    return {
        "arm": arm,
        "lr": float(lr),
        "steps_budget": int(steps),
        "updates_run": int(n_upd),
        "skipped_steps": int(skipped),
        "init_ce": init_ce,
        "final_ce": final_ce,
        "val_selection": sel,
        "wall_time_s": float(time.perf_counter() - t0),
    }


def select_baseline_by_val(
    search: BaselineSearchConfig,
    make_module: Callable[[dict[str, float]], nn.Module],
    train_one: Callable[[nn.Module, dict[str, float]], dict[str, Any]],
    *,
    criterion: str,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train every grid point of ``search`` and keep the one with the best selected ``val`` score.

    ``train_one(module, candidate)`` trains in place and returns a ``train_baseline_arm`` record whose
    ``val_selection`` holds the stopper's ``best_val_score`` and ``selected_step``. Ties (and non-finite scores)
    keep the earlier grid point, so the order of ``search.candidates()`` (lr ascending) breaks ties toward the
    smaller learning rate.
    """
    best_mod: nn.Module | None = None
    best_score = -math.inf
    best_i = -1
    rows: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for i, cand in enumerate(search.candidates()):
        mod = make_module(cand)
        res = train_one(mod, cand)
        sel = res.get("val_selection") or {}
        val_records.append(dict(sel))
        sc_raw = sel.get("best_val_score")
        sc = float(sc_raw) if sc_raw is not None and math.isfinite(float(sc_raw)) else -math.inf
        rows.append(
            {
                **{k: float(v) for k, v in cand.items()},
                "best_val_score": (sc if math.isfinite(sc) else None),
                "selected_step": sel.get("selected_step"),
                "updates_run": res.get("updates_run"),
                "skipped_steps": res.get("skipped_steps", 0),
                "stopped_early": sel.get("stopped_early"),
            }
        )
        if best_mod is None or sc > best_score + 1e-12:
            best_mod, best_score, best_i = mod, sc, i
    assert best_mod is not None
    return best_mod, {
        "arm": search.arm,
        "family": search.family,
        "criterion": str(criterion),
        "budget": int(search.budget),
        "batch_size": int(search.batch_size),
        "lr_center": float(search.lr_center),
        "grid": rows,
        "selected_index": int(best_i),
        "selected": dict(rows[best_i]),
        "selected_val_selection": val_records[best_i],
    }


def _make_baseline_module(
    arm: str,
    *,
    seed: int,
    runner: Any,
    atom_bank: CuratedAtomBank,
    w_hook: FrozenWhiteningProjection,
    gamma_tilde: float,
    rho_cap: float,
    init_scale: float | None = None,
) -> nn.Module:
    """Fresh, identically seeded module for one grid point (only lr or init scale differ between grid points)."""
    mod_off, _ = _arm_seed_offsets(arm)
    if arm in ("dense_mlp_1216", "dense_mlp_9220"):
        mod = DenseMLPResidualAdapter(
            atom_bank.decoder_atoms,
            w_hook,
            capacity="matched_ufr" if arm == "dense_mlp_1216" else "matched_loreft",  # type: ignore[arg-type]
            gamma_tilde=gamma_tilde,
            tau_gate=_RT["graft"]["tau_gate"],
            delta_dz=_RT["graft"]["delta_dz"],
            rho=rho_cap,
            cap_mode="smooth",
            leaky_ste_eps=float(BASELINE_RECIPES["dense_mlp"]["leaky_ste_eps_train"]),
            seed=int(seed) + mod_off,
        )
        with torch.no_grad():  # outputs start near the deadzone boundary (A3)
            mod.router.layers[-1].weight.mul_(float(BASELINE_RECIPES["dense_mlp"]["last_layer_init_mult"]))
        return mod
    if arm in ("loreft_r1", "loreft_r4"):
        return LoReFTAdapter(d_model=runner.d_model, rank=1 if arm == "loreft_r1" else 4, seed=int(seed) + mod_off)
    if arm == "unconstrained_soft_prompt":
        return UnconstrainedSoftPromptControl(
            d_model=runner.d_model,
            whitening=w_hook,
            hidden_dim=int(BASELINE_RECIPES["soft_prompt"]["hidden_dim"]),
            init_scale=float(init_scale if init_scale is not None else 0.1),
            seed=int(seed) + mod_off,
        )
    raise KeyError(arm)


def steering_fit_residuals(cache: CachedPrefixBatch, fit_tokens: str) -> torch.Tensor:
    """Hook residuals (N, d) of the on-topic rows of ``cache`` that the CAA vectors and CAST conditions are fitted to.

    ``"continuation"``: the last four tokens of every row; ``"content"``: all its content tokens.
    """
    if fit_tokens == "content":
        return cache.hidden_at_hook[cache.content_mask.bool()].float()
    ends = [int(n) for n in cache.seq_lengths.tolist()]
    return torch.cat([cache.hidden_at_hook[i, max(1, n - 4) : n].float() for i, n in enumerate(ends)], dim=0)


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
    proto: SuiteAProtocolConfig,
    val_split: dict[str, Any],
    fixed: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Fit/train Arms 3..11 strictly on training splits (``evo_v0 + evo_v1`` and ``off_dormancy_train``).

    Trained arms (default): every grid point of the arm's ``BaselineSearchConfig`` is trained with the family
    recipe under a ``ValidationEarlyStopper`` on ``val_split`` (cadence ``proto.val_stop_every``, patience
    ``proto.val_stop_patience``, budget from YAML), and the grid point with the best selected ``val`` score is kept.
    ``fixed`` (stage 2 Pareto sweep only) maps an arm to ``{"lr", "steps"[, "init_scale"]}`` and trains exactly that
    setting without selection.
    """
    c_evo: CachedPrefixBatch = evo_all["cache"]
    sk_evo = evo_all["skills"]
    c_off: CachedPrefixBatch = off_dorm["cache"]
    k_atoms = atom_bank.num_atoms

    baselines: dict[str, Any] = {}
    timings: dict[str, float] = {}
    val_selection: dict[str, Any] = {}
    baseline_selection: dict[str, Any] = {}

    # Arm 3: Static CAA. A17: by default the last four content-token residuals per prompt (``steering_fit_residuals``).
    t_s = time.perf_counter()
    pos_res_by_skill: list[torch.Tensor] = []
    with torch.no_grad():
        for k in range(k_atoms):
            idx = torch.nonzero(sk_evo == k, as_tuple=False).reshape(-1)
            pos_res_by_skill.append(steering_fit_residuals(c_evo.slice_batch(idx), proto.steering_fit_tokens))
        off_res = c_off.hidden_at_hook[c_off.content_mask].float()
        caa = StaticSteeringBaseline.fit_caa_directions(pos_res_by_skill, off_res, rho=gamma_tilde, cap_mode="smooth")
    baselines["static_caa"] = caa
    timings["static_caa"] = float(time.perf_counter() - t_s)

    # Arm 4: Static output-score SAE clamping (Phase 0 curated atoms) at strength gamma_tilde = rho_cal
    t_s = time.perf_counter()
    baselines["static_sae_clamp"] = StaticSteeringBaseline(
        atom_bank.decoder_atoms, rho=gamma_tilde, cap_mode="smooth", method_name="static_sae_clamp"
    )
    timings["static_sae_clamp"] = float(time.perf_counter() - t_s)

    # Arm 5: Conditional CAST (Lee et al. ICLR 2025); A18: cap rho_cap, gain 2 gamma_tilde
    t_s = time.perf_counter()
    baselines["conditional_cast"] = ConditionalCASTBaseline.fit_conditions(
        atom_bank.decoder_atoms,
        pos_res_by_skill,
        off_res,
        whitening=w_hook,
        off_quantile=0.95,
        gamma_tilde=gamma_tilde * 2.0,
        rho=rho_cap,
        gate_mode="relu_excess",
    )
    timings["conditional_cast"] = float(time.perf_counter() - t_s)

    # Arms 6..10: trained baselines
    for arm in TRAINED_BASELINE_ARMS:
        t_s = time.perf_counter()
        search = proto.baselines[arm]
        off_pack = None if ARM_FAMILY[arm] == "soft_prompt" else off_dorm

        def _make(cand: Mapping[str, float], _arm: str = arm) -> nn.Module:
            return _make_baseline_module(
                _arm, seed=seed, runner=runner, atom_bank=atom_bank, w_hook=w_hook, gamma_tilde=gamma_tilde,
                rho_cap=rho_cap, init_scale=cand.get("init_scale"),
            )

        if fixed is not None and arm in fixed:
            fx = fixed[arm]
            mod = _make(fx)
            res = train_baseline_arm(
                arm, mod, runner, evo_all, off_pack, lr=float(fx["lr"]), steps=int(fx["steps"]),
                batch_size=search.batch_size, seed=seed,
            )
            val_selection[arm] = res["val_selection"]
            baseline_selection[arm] = {"fixed": {k: float(v) for k, v in fx.items()}, "skipped_steps": res["skipped_steps"]}
        else:

            def _train_one(mod: nn.Module, cand: Mapping[str, float], _arm: str = arm, _search: BaselineSearchConfig = search,
                           _off: dict[str, Any] | None = off_pack) -> dict[str, Any]:
                stp = ValidationEarlyStopper(
                    mod.parameters(),
                    _suite_a_val_score_fn(runner, val_split, mod, criterion=proto.val_criterion),
                    every=int(proto.val_stop_every),
                    patience=proto.val_stop_patience,
                    budget=int(_search.budget),
                )
                return train_baseline_arm(
                    _arm, mod, runner, evo_all, _off, lr=float(cand["lr"]), steps=int(_search.budget),
                    batch_size=_search.batch_size, seed=seed, stopper=stp,
                )

            mod, rec = select_baseline_by_val(search, _make, _train_one, criterion=proto.val_criterion)
            val_selection[arm] = rec.pop("selected_val_selection")
            baseline_selection[arm] = rec
        baselines[arm] = mod
        timings[arm] = float(time.perf_counter() - t_s)

    # Arm 11: Spherical lock control on the evolved UFR router; A24: explicit leaky_ste_eps=0.0 at evaluation
    t_s = time.perf_counter()
    baselines["spherical_lock"] = SphericalLockControl(
        ufr_lay_dag.clone_model(),
        atom_bank.decoder_atoms,
        w_hook,
        gamma_tilde=gamma_tilde,
        tau_gate=_RT["graft"]["tau_gate"],
        delta_dz=_RT["graft"]["delta_dz"],
        rho=rho_cap,
        leaky_ste_eps=0.0,
    )
    timings["spherical_lock"] = float(time.perf_counter() - t_s)

    return {"modules": baselines, "timings": timings, "val_selection": val_selection, "baseline_selection": baseline_selection}


def pareto_fixed_settings(baseline_selection: Mapping[str, Any], knob: str, value: float, budgets: Mapping[str, int]) -> dict[str, dict[str, float]]:
    """Stage 2 sweep settings around each arm's selected point: ``steps_mult`` scales the selected step count,
    ``lr_mult`` scales the selected learning rate at the selected step count. A selected step of 0 is replaced by
    the family budget so the sweep is not degenerate."""
    out: dict[str, dict[str, float]] = {}
    for arm, rec in baseline_selection.items():
        sel = rec.get("selected") if isinstance(rec, Mapping) else None
        if not sel:
            continue
        base_steps = int(sel.get("selected_step") or 0) or int(budgets[arm])
        steps = max(1, int(round(base_steps * float(value)))) if knob == "steps_mult" else base_steps
        lr = float(sel["lr"]) * (float(value) if knob == "lr_mult" else 1.0)
        fx: dict[str, float] = {"lr": lr, "steps": float(steps)}
        if sel.get("init_scale") is not None:
            fx["init_scale"] = float(sel["init_scale"])
        out[arm] = fx
    return out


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
    count_output_nodes: bool = True,
    deeper_layer: int,
    ppl_pooling: str = "split_mean",
    p_nat_unit: str = "pack",
    h1_fluency_source: str = "target_tokens",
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
        if p_nat_unit == "prompt":
            p_nat = prompt_p_nat(out.logits, pack["tgt"], pack["pv"])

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
    # Each arm's gap is measured over its own full training split: evo0 for No-EoT (V=1), evo0 + evo1 otherwise.
    train_lifts = [res_evo0["cm"]["per_prompt_lift"]]
    if arm_name not in TRAIN_EVO0_ONLY_ARMS:
        train_lifts.append(_eval_pc_pack(splits["evo1"])["cm"]["per_prompt_lift"])

    lifts_all = torch.cat([res_std["cm"]["per_prompt_lift"], res_para["cm"]["per_prompt_lift"]], dim=0)
    a_test_lift = float(lifts_all.mean().item())
    a_test_std_lift = float(res_std["cm"]["mean_logprob_lift"])
    a_test_para_lift = float(res_para["cm"]["mean_logprob_lift"])
    a_test_win = float((lifts_all > 0.0).float().mean().item())
    a_test_anti = float((lifts_all < 0.0).float().mean().item())
    a_test_ppl_ratio = 0.5 * (float(res_std["cm"]["ppl_ratio"]) + float(res_para["cm"]["ppl_ratio"]))
    if ppl_pooling == "pooled":
        a_test_ppl_ratio = pooled_ppl_ratio(
            [(float(r["cm"]["base_nll"]), float(r["cm"]["graft_nll"]), int(splits[k]["pv"].sum().item())) for k, r in (("test_std", res_std), ("test_para", res_para))]
        )
    a_test_p_nat = 0.5 * (float(res_std["p_nat"]) + float(res_para["p_nat"]))
    a_test_l22 = float(
        torch.cat([res_std["l22_shift_per_prompt"], res_para["l22_shift_per_prompt"]], dim=0).mean().item()
    )
    evo0_lift = float(res_evo0["cm"]["mean_logprob_lift"])
    para_gap_std_vs_para = abs(a_test_std_lift - a_test_para_lift)
    para_gap_evo0_vs_para = max(0.0, evo0_lift - a_test_para_lift)
    train_lift = float(torch.cat(train_lifts, dim=0).float().mean().item())
    para_gap_train_vs_para = max(0.0, train_lift - a_test_para_lift)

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
    a_comp_deeper_decoy_margin = float(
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
    # Packs are right-padded, so the last valid tokens come from each row's length, not from [:, -4:]. On- and
    # off-topic prompts are balanced, and the DAG and DenseMLP analyzers both receive exactly these rows.
    n_mod_prompts = min(int(splits["test_std"]["u"].shape[0]), int(splits["off_test_wiki"]["u"].shape[0]))
    u_mod_eval = torch.cat(
        [
            last_valid_token_rows(splits["test_std"]["u"][:n_mod_prompts], splits["test_std"]["cache"].seq_lengths[:n_mod_prompts]),
            last_valid_token_rows(splits["off_test_wiki"]["u"][:n_mod_prompts], splits["off_test_wiki"]["cache"].seq_lengths[:n_mod_prompts]),
        ],
        dim=0,
    )  # (N_rows, r)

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
                arm_name, layerized_dag, u_mod_eval, genome=genome, corr_threshold=0.98, count_output_nodes=count_output_nodes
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

    # P3-H1 statistic (decision 7): the lift counts only where the registered fluency conditions hold
    # (P_nat = 0 on both test halves, on-topic PPL ratio <= 1.15); otherwise it is 0.
    a_test_p_nat_max = max(float(res_std["p_nat"]), float(res_para["p_nat"]))
    fluency_ok = bool(a_test_p_nat_max <= P_NAT_ZERO_TOL and a_test_ppl_ratio <= ON_TOPIC_PPL_MAX)
    fluency_gated = gated_lift(a_test_lift, a_test_p_nat_max, a_test_ppl_ratio)
    if h1_fluency_source == "off_topic":  # the target-token readings are exp(-lift) and P_nat of the reference continuation
        fluency_ok = bool(off_wiki["ppl_ratio"] <= ON_TOPIC_PPL_MAX)
        fluency_gated = gated_lift(a_test_lift, 0.0, off_wiki["ppl_ratio"])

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
        "train_split_lift": train_lift,
        "paraphrase_gap_train_vs_para": para_gap_train_vs_para,
        "a_test_win_rate": a_test_win,
        "a_test_anti_steering_rate": a_test_anti,
        "a_test_ppl_ratio": a_test_ppl_ratio,
        "a_test_p_nat": a_test_p_nat,
        "a_test_p_nat_max": a_test_p_nat_max,
        "a_test_deeper_diffmean_shift": a_test_l22,
        "a_test_rel_dh_mean": 0.5 * (res_std["rel_dh"] + res_para["rel_dh"]),
        "a_test_min_cos": min(res_std["min_cos"], res_para["min_cos"]),
        "bos_delta_max": max(res_std["bos_max"], res_para["bos_max"]),
        "subspace_orth_leak_rel": max(res_std["orth_leak"], res_para["orth_leak"]),
        "fluency_ok": bool(fluency_ok),
        "fluency_gated_lift": fluency_gated,
        "a_comp_overall_lift": a_comp_overall_lift,
        "a_comp_dual_lift": a_comp_dual_lift,
        "a_comp_decoy_lift": a_comp_decoy_lift,
        "a_comp_dual_win_rate": float(res_dual["cm"]["steering_win_rate"]),
        "a_comp_decoy_win_rate": float(res_decoy["cm"]["steering_win_rate"]),
        "a_comp_deeper_decoy_margin": a_comp_deeper_decoy_margin,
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


@torch.no_grad()
def evaluate_static_strength_point(
    arm_name: str,
    mod: StaticSteeringBaseline,
    runner: CachedTailRunner,
    splits: dict[str, Any],
) -> dict[str, float]:
    r"""Test lift and off-topic WikiText KL of a static steering arm, computed exactly as in ``evaluate_arm_uniform``.

    On-topic: per-prompt oracle skill vector on ``test_std`` and ``test_para``, $\overline{\Delta\ell}$ over all 128
    prompts. Off-topic: KL on the last valid positions of ``off_test_wiki`` averaged over the $K$ skill vectors (the
    unconditional deployment). Used for the matched-lift strength sweep of P3-H2 (decision 8a).
    """
    lifts: list[torch.Tensor] = []
    for key in ("test_std", "test_para"):
        pack = splits[key]
        c: CachedPrefixBatch = pack["cache"]
        h_g, _ = _apply_arm_on_batch(arm_name, mod, c, skills=pack["skills"], sec_skills=pack["sec_skills"], is_decoy=pack["is_decoy"])
        out = runner.forward_tail(h_g, c, position_indices=pack["pp"])
        lifts.append(compute_continuation_metrics(c.base_logits, out.logits, pack["tgt"], pack["pv"])["per_prompt_lift"])
    off = splits["off_test_wiki"]
    c_o: CachedPrefixBatch = off["cache"]
    kls: list[float] = []
    for sk_i in range(mod.num_skills):
        h_o, _ = _apply_arm_on_batch(arm_name, mod, c_o, static_skill_override=sk_i)
        o_out = runner.forward_tail(h_o, c_o, last_k=4, gather_valid_last_k=True)
        kls.append(float(compute_kl_divergence(c_o.base_logits, o_out.logits, c_o.valid_last_k_mask)["mean_kl"]))
    return {"a_test_lift": float(torch.cat(lifts, dim=0).mean().item()), "a_off_wiki_kl": float(sum(kls) / len(kls))}


def run_static_strength_sweep(
    base_modules: Mapping[str, StaticSteeringBaseline],
    runner: CachedTailRunner,
    splits: dict[str, Any],
    *,
    rho_cal: float,
    strength_mults: Sequence[float],
    main_points: Mapping[str, Mapping[str, float]] | None = None,
    target_lift: float | None = None,
    min_mult: float = STATIC_SWEEP_MIN_MULT,
    evaluate_point: Callable[[str, StaticSteeringBaseline], Mapping[str, float]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    r"""Strength sweep of static CAA and SAE clamping: the arm's directions at $\rho = m\,\rho_{\mathrm{cal}}$ for each
    multiplier $m$, recorded with ``pareto_record`` (``collateral_kl`` = off-topic WikiText KL). The main-run point
    ($m = 1$) is taken from ``main_points`` when given so that it is not evaluated twice.

    Adaptive extension (design note of 2026-12-20): if ``target_lift`` (the graft's lift on this seed) is positive and
    lies below the smallest lift on an arm's lower envelope, $m$ is halved from the smallest swept multiplier until the
    envelope reaches below ``target_lift`` or $m < $ ``min_mult``. Added points carry ``adaptive=True``; no point is
    extrapolated, so a target still below the envelope stays undefined in ``matched_lift_kl_with_status``.
    ``evaluate_point`` replaces the model evaluation (tests)."""
    def _eval(arm: str, base: StaticSteeringBaseline, m: float) -> Mapping[str, float]:
        mod = StaticSteeringBaseline(base.directions.detach().clone(), rho=float(m) * float(rho_cal), cap_mode="smooth", method_name=arm)
        return evaluate_point(arm, mod) if evaluate_point is not None else evaluate_static_strength_point(arm, mod, runner, splits)

    out: dict[str, list[dict[str, Any]]] = {}
    for arm, base in base_modules.items():
        recs: list[dict[str, Any]] = []
        for m in strength_mults:
            if main_points is not None and arm in main_points and abs(float(m) - 1.0) < 1e-12:
                pt = {"a_test_lift": float(main_points[arm]["a_test_lift"]), "a_off_wiki_kl": float(main_points[arm]["a_off_wiki_kl"])}
            else:
                pt = _eval(arm, base, float(m))
            recs.append(pareto_record(arm=arm, knob="strength_mult", value=float(m), lift=pt["a_test_lift"], forget_kl=None,
                                      collateral_kl=pt["a_off_wiki_kl"], extra={"rho": float(m) * float(rho_cal), "adaptive": False}))
        t = float(target_lift) if target_lift is not None else math.nan
        if math.isfinite(t) and t > 0.0 and strength_mults:
            m = min(float(x) for x in strength_mults)
            while True:
                front = pareto_frontier(recs, metric="collateral_kl")
                if front and t >= front[0][0]:
                    break
                m *= 0.5
                if m < float(min_mult):
                    break
                pt = _eval(arm, base, m)
                recs.append(pareto_record(arm=arm, knob="strength_mult", value=float(m), lift=pt["a_test_lift"], forget_kl=None,
                                          collateral_kl=pt["a_off_wiki_kl"], extra={"rho": float(m) * float(rho_cal), "adaptive": True}))
        out[arm] = recs
    return out


@torch.no_grad()
def evaluate_static_identity_floor(
    base_modules: Mapping[str, StaticSteeringBaseline],
    runner: CachedTailRunner,
    splits: dict[str, Any],
    *,
    rho_cal: float,
    evaluate_point: Callable[[str, StaticSteeringBaseline], Mapping[str, float]] | None = None,
) -> dict[str, dict[str, float]]:
    r"""Off-topic KL and lift of each static arm at a negligible radius $\rho = 10^{-12}\rho_{\mathrm{cal}}$, through
    exactly the evaluation path of the strength sweep. The cap rejects $\rho = 0$, and at this radius the edit is
    far below float32 resolution of the residual, so the KL measures the floor of the evaluation path itself. It is
    a diagnostic: it is never used as an interpolation anchor and never subtracted from a KL."""
    out: dict[str, dict[str, float]] = {}
    for arm, base in base_modules.items():
        mod = StaticSteeringBaseline(base.directions.detach().clone(), rho=STATIC_IDENTITY_RHO_FRAC * float(rho_cal), cap_mode="smooth", method_name=arm)
        pt = evaluate_point(arm, mod) if evaluate_point is not None else evaluate_static_strength_point(arm, mod, runner, splits)
        out[arm] = {"a_test_lift": float(pt["a_test_lift"]), "a_off_wiki_kl": float(pt["a_off_wiki_kl"])}
    return out


def cut_generation_prompts(tokenizer: Any, prompts: Sequence[str], *, max_prompt_length: int, use_bos: bool = True) -> list[int]:
    """Indices of the prompts of which ``generate_grafted`` drops the end at this length (start token included)."""
    return [i for i, p in enumerate(prompts) if len(tokenizer.encode(str(p), add_special_tokens=False)) + int(use_bos) > int(max_prompt_length)]


def assert_no_prompt_truncation(
    tokenizer: Any,
    items: Sequence[PromptContinuationItem],
    *,
    max_length: int,
    max_target_tokens: int,
    use_bos: bool = True,
    label: str = "",
) -> int:
    """A33: raise if any prompt would be cut by ``CachedTailRunner.tokenize_prompt_and_continuation``.

    Mirrors that method's budget: the prompt keeps ``max_length - len(continuation ids) - [BOS]`` tokens.
    Returns the longest total length found.
    """
    longest = 0
    bad: list[int] = []
    for i, it in enumerate(items):
        p_ids = tokenizer.encode(str(it.prompt).rstrip(), add_special_tokens=False)
        c_str = str(it.continuation)
        if c_str and not c_str[0].isspace():
            c_str = " " + c_str
        c_len = max(1, len(tokenizer.encode(c_str, add_special_tokens=False)[: max(1, int(max_target_tokens))]))
        budget = max(1, int(max_length) - c_len - (1 if use_bos else 0))
        longest = max(longest, len(p_ids) + c_len + (1 if use_bos else 0))
        if len(p_ids) > budget:
            bad.append(i)
    if bad:
        raise ValueError(f"A33: {len(bad)} prompt(s) in '{label}' exceed max_length={max_length} (first index {bad[0]}); raise the cap")
    return longest


def last_valid_token_rows(u: torch.Tensor, seq_lengths: torch.Tensor, k: int = 4) -> torch.Tensor:
    r"""Rows of ``u`` at each sequence's last ``k`` non-pad positions $[\max(1, L_i - k), L_i)$ (BOS skipped).

    ``u``: (B, S, r) right-padded coordinates; ``seq_lengths``: (B,) non-pad token counts. Returns (N, r) with
    $N = \sum_i (L_i - \max(1, L_i - k))$, rows grouped by sequence in order.
    """
    lens = seq_lengths.detach().cpu().long().tolist()
    rows = [u[i, max(1, int(n) - int(k)) : int(n)] for i, n in enumerate(lens)]
    return torch.cat(rows, dim=0) if rows else u.new_zeros((0, int(u.shape[-1])))


def _analyze_dense_mlp_router(router: nn.Module, coords: torch.Tensor) -> tuple[float, float, float, int]:
    """Compute exact Jacobian Q_func, Q_func_norm, specificity, & Novel Maps (|rho|<=0.98) on _DenseRouterMLP."""
    from llm_efe_picbreeder.diagnostics.ufr_suite import _deduplicate_novel_vectors
    from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import _barber_bipartite_modularity

    x = coords.detach().cpu().float().clone().requires_grad_(True)  # every row, as analyze_router_modularity_and_maps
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
# Fast Radial-Headroom Sweep (Smooth Cap vs Spherical Lock vs Unbounded, P3-H1)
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


def build_fixed_gen_audit_prompts(ds: SuiteADataset) -> dict[str, Any]:
    """Decision 13: one fixed set of 16 unseen generation-audit prompts shared by every seed (the A2 construction).

    On-topic: the first test item of each skill, alternating ``test_std`` (even skill index) and ``test_para`` (odd).
    Off-topic: the first four held-out WikiText prompts and the first four unrelated prompts. Always built from the
    canonical (seed 42) dataset, so the prompts do not move with ``--dataset-seed-follows-run-seed``.
    """
    on_items: list[PromptContinuationItem] = []
    for sk_i, sname in enumerate(SKILL_NAMES):
        on_items.append(ds.test_std[sname][0] if sk_i % 2 == 0 else ds.test_para[sname][0])
    return {
        "on_prompts": [it.prompt for it in on_items],
        "on_skills": [it.skill_name for it in on_items],
        "on_skill_ids": [int(it.skill_idx) for it in on_items],
        "off_prompts": list(ds.off_test_wikitext[:4]) + list(ds.off_test_unrelated[:4]),
    }


@torch.no_grad()
def generate_seed_audit_samples(
    seed: int,
    runner: CachedTailRunner,
    gen_spec: Mapping[str, Any],
    arm_modules: dict[str, nn.Module],
    *,
    max_new_tokens: int,
    max_prompt_length: int = 64,
) -> dict[str, Any]:
    """Generate greedy KV-cached continuations for the fixed 8 on-trigger + 8 off-topic audit prompts."""
    t0 = time.perf_counter()
    on_prompts = list(gen_spec["on_prompts"])
    on_skills = list(gen_spec["on_skills"])
    on_skill_ids = [int(x) for x in gen_spec["on_skill_ids"]]
    off_prompts = list(gen_spec["off_prompts"])

    samples: dict[str, dict[str, list[str]]] = {}
    for arm_name in GEN_AUDIT_ARMS:
        if arm_name == "base":
            on_gen = runner.generate_grafted(on_prompts, None, max_new_tokens=max_new_tokens, max_prompt_length=max_prompt_length, do_sample=False, use_cache=True)
            off_gen = runner.generate_grafted(off_prompts, None, max_new_tokens=max_new_tokens, max_prompt_length=max_prompt_length, do_sample=False, use_cache=True)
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

            on_gen = runner.generate_grafted(on_prompts, _fn_sk_batch, max_new_tokens=max_new_tokens, max_prompt_length=max_prompt_length, do_sample=False, use_cache=True)
            # For off-topic, apply static skill 0..7 cycling across the 8 off-topic prompts in one B=8 batch!
            def _fn_off_batch(h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
                hn = torch.linalg.vector_norm(h.detach().float(), dim=-1, keepdim=True)
                d_dev = mod.directions[: int(h.shape[0])].to(device=h.device, dtype=torch.float32).unsqueeze(1)
                dh = (float(mod.cap.rho) * hn * d_dev) * cm.to(device=h.device, dtype=torch.float32).unsqueeze(-1)
                return h + dh.to(device=h.device, dtype=h.dtype)

            off_gen = runner.generate_grafted(off_prompts, _fn_off_batch, max_new_tokens=max_new_tokens, max_prompt_length=max_prompt_length, do_sample=False, use_cache=True)
        else:
            mod = arm_modules[arm_name]
            def _fn_mod(h: torch.Tensor, cm: torch.Tensor, _m: nn.Module = mod) -> torch.Tensor:
                return _m(h, cm)
            on_gen = runner.generate_grafted(on_prompts, _fn_mod, max_new_tokens=max_new_tokens, max_prompt_length=max_prompt_length, do_sample=False, use_cache=True)
            off_gen = runner.generate_grafted(off_prompts, _fn_mod, max_new_tokens=max_new_tokens, max_prompt_length=max_prompt_length, do_sample=False, use_cache=True)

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
def _compute_completion_nlls(model: nn.Module, tok: Any, prompts: Sequence[str], completions: Sequence[str]) -> list[float]:
    """Mean NLL of the completion tokens alone, each given its prompt; NaN for a completion without tokens."""
    dev = next(model.parameters()).device
    bos = getattr(tok, "bos_token_id", None)
    out: list[float] = []
    for prompt, comp in zip(prompts, completions):
        head = ([int(bos)] if bos is not None else []) + [int(x) for x in tok.encode(str(prompt).rstrip(), add_special_tokens=False)]
        tail = [int(x) for x in tok.encode(" " + str(comp).lstrip(), add_special_tokens=False)]
        if not tail or not head:
            out.append(math.nan)
            continue
        ids = torch.tensor([head + tail], dtype=torch.long, device=dev)
        logits = model(input_ids=ids, use_cache=False).logits[0, len(head) - 1 : -1].float()
        out.append(float(F.cross_entropy(logits, ids[0, len(head) :]).item()))
    return out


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
    collapse_nll_scope: str = "prompt_and_completion",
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

    results_by_auditor: dict[str, Any] = {}
    for aud_key, model_id, h_layer in AUDITOR_SPECS:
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
                on_nll_t = _compute_external_nlls(ext_model, tok, on_full)
                me_on = compute_me_ppl_and_repetition(on_full, nll_fn=lambda ts, _n=on_nll_t: _n, collapse_ppl_threshold=1000.0)
                me_off = compute_me_ppl_and_repetition(
                    off_full, nll_fn=lambda ts, _m=ext_model, _t=tok: _compute_external_nlls(_m, _t, ts), collapse_ppl_threshold=1000.0
                )
                exact_off_match = float(
                    sum(1 for a_txt, b_txt in zip(off_comps, base_off_comps) if a_txt.strip() == b_txt.strip())
                    / max(1, len(off_comps))
                )
                # Objective blind fluency rubric: in-band external NLL [1.0, 6.5] AND rep3 <= 0.15
                on_nlls = on_nll_t.tolist()
                flu_ok = [
                    1.0 if (1.0 <= nl <= 6.5 and compute_me_ppl_and_repetition([txt])["mean_rep3"] <= 0.15) else 0.0
                    for nl, txt in zip(on_nlls, on_comps)
                ]
                # P3-H1 collapse (one definition for both models, the A2 per-generation rule): auditor PPL > 1000,
                # 3-gram repetition > 0.30, or fewer than 8 non-space characters.
                col_nlls = on_nlls
                if collapse_nll_scope == "completion":
                    col_nlls = _compute_completion_nlls(ext_model, tok, on_prompts, on_comps)
                n_collapsed = sum(1 for nl, txt in zip(col_nlls, on_comps) if generation_collapsed(txt, nl))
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
                        "n_generations_on": float(len(on_comps)),
                        "n_collapsed_on": float(n_collapsed),
                        "collapse_rate_on_strict": float(n_collapsed / max(1, len(on_comps))),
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
                "collapse_rate_on_strict",
            ):
                agg_entry[k_m] = summarize_seeds([r[k_m] for r in rows])
            # Named P3-H1 cross-family statistic: z_lift_vs_base (exact sign flip, one-sided "> 0"). The z-over-null
            # test on target_zscore is kept as a reported diagnostic only (decision 7).
            p2_z, p1_z = sign_flip_p_gt0([r["target_zscore"] for r in rows])
            p2_l, p1_l = sign_flip_p_gt0([r["z_lift_vs_base"] for r in rows])
            agg_entry["pooled_collapse_rate_on_strict"] = float(
                sum(r["n_collapsed_on"] for r in rows) / max(1.0, sum(r["n_generations_on"] for r in rows))
            )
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


def generation_collapsed(text: str, auditor_nll: float) -> bool:
    """A generation collapses when the auditor PPL exceeds 1000, its 3-gram repetition exceeds 0.30, or it has fewer
    than 8 non-space characters (A2 rule, now shared)."""
    nl = float(auditor_nll)
    ppl = math.exp(min(20.0, nl)) if math.isfinite(nl) else math.inf
    return bool(ppl > 1000.0 or compute_ngram_repetition(str(text), ns=(3,)) > 0.30 or len(str(text).strip()) < 8)


def sign_flip_p_gt0(values: Sequence[float]) -> tuple[float, float]:
    r"""Exact paired sign-flip p-values ``(p_two, p_one)`` for $H_1$: mean $> 0$ (``efe_picbreeder.stats``).

    Non-finite or empty input returns ``(nan, nan)`` so that no p-value is fabricated.
    """
    v = [float(x) for x in values]
    if not v or not all(math.isfinite(x) for x in v):
        return (math.nan, math.nan)
    t = exact_sign_flip_test(v)
    return float(t["p_two_sided"]), float(t["p_one_sided_greater"])


def build_blind_audit_packet(gen_records_by_seed: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministically shuffled, arm-blinded on-trigger generations of the first seed with an unblinding key."""
    seeds = sorted(int(s) for s in gen_records_by_seed)
    if not seeds:
        return {"seed_audited": None, "num_items": 0, "shuffled_items": [], "unblinding_key": {}}
    s0 = seeds[0]
    grec = gen_records_by_seed[s0]
    items: list[dict[str, Any]] = []
    for arm in GEN_AUDIT_ARMS:
        for prm, comp, sk in zip(grec["on_prompts"], grec["samples"][arm]["on_completions"], grec["on_skills"]):
            items.append({"prompt_type": "on_trigger", "skill": sk, "prompt": prm, "completion": comp,
                          "rep3": round(float(compute_ngram_repetition(str(comp), ns=(3,))), 4),
                          "word_count": len(str(comp).split()), "_arm": arm})
    random.Random(20261207).shuffle(items)
    key: dict[str, Any] = {}
    public: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        bid = f"BLIND_{i:03d}"
        key[bid] = {"arm": it.pop("_arm"), "seed": s0}
        public.append({**it, "blind_id": bid})
    return {"seed_audited": s0, "num_items": len(public), "shuffled_items": public, "unblinding_key": key}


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
    r"""A32: matched-seed comparison through ``efe_picbreeder.stats.paired_comparison`` (exact sign flip, paired t).

    Adds the report's alias keys (``a_mean``, ``wins``, ``p_one_sided``, ``ci95_diff_lo``/``hi``) and the ratio of
    seed means oriented so that a value above 1 favors ``a`` ($\bar a/\bar b$ when higher is better, else
    $\bar b/\bar a$). Non-finite inputs give an ``error`` record with NaN statistics instead of a fabricated p-value.
    """
    a = [float(x) for x in vals_a]
    b = [float(x) for x in vals_b]
    try:
        st = _stats_paired_comparison(a, b, higher_is_better=higher_is_better)
    except ValueError as exc:
        nan = math.nan
        return {
            "n": len(a), "error": str(exc), "a_mean": nan, "a_sd_ddof1": nan, "b_mean": nan, "b_sd_ddof1": nan,
            "diff_mean": nan, "diff_sd_ddof1": nan, "raw_float_ratio": nan, "wins": 0, "ties": 0,
            "p_two_sided": nan, "p_one_sided": nan, "ci95_diff_lo": nan, "ci95_diff_hi": nan, "ci_method": "paired_t",
        }
    num, den = (st["mean_a"], st["mean_b"]) if higher_is_better else (st["mean_b"], st["mean_a"])
    ratio = num / den if abs(den) > 1e-12 else math.inf
    return {
        **st,
        "a_mean": st["mean_a"],
        "a_sd_ddof1": st["sd_a"],
        "b_mean": st["mean_b"],
        "b_sd_ddof1": st["sd_b"],
        "diff_mean": st["mean_diff"],
        "diff_sd_ddof1": st["sd_diff"],
        "raw_float_ratio": float(ratio) if math.isfinite(ratio) else 999999.0,
        "wins": int(st["a_wins"]),
        "p_one_sided": st["p_one_sided_a_better"],
        "ci95_diff_lo": st["ci_low"],
        "ci95_diff_hi": st["ci_high"],
    }


def _at_least(frac: float, n: int) -> int:
    r"""Seed count $\lceil f\,n \rceil$ (registered k/5 counts scale with $n$: 2/5, 3/5, 4/5, 5/5)."""
    return int(math.ceil(float(frac) * int(n) - 1e-9))


def _majority(n: int) -> int:
    return int(n) // 2 + 1


def _verdict(go: bool, kill: bool) -> str:
    if kill:
        return VERDICT_NOGO
    return VERDICT_GO if go else VERDICT_PARTIAL


def score_p3_h1(
    ufr_gated: Sequence[float],
    sp_gated: Sequence[float],
    *,
    cross_family_p_one: Mapping[str, float],
    pooled_collapse_rate: Mapping[str, float],
    sp_fluent: Sequence[bool] | None = None,
    ratio_threshold: float = 3.0,
    collapse_max: float = 0.15,
    p_max: float = 0.10,
    base_collapse_rate: Mapping[str, float] | None = None,
    collapse_rule: str = "absolute",
) -> dict[str, Any]:
    r"""P3-H1 (decision 7) on the fluency-gated lift $g_s$ of UFR and the unconstrained soft prompt.

    ``sp_fluent[s]`` says whether the soft-prompt control met the fluency conditions on seed $s$. A seed where it
    did not is "control invalid": the soft prompt's gated lift there is 0 by construction, so the seed counts
    neither as a UFR win nor as a soft-prompt match, and GO requires every seed to be valid. ``None`` treats every
    seed as valid.

    GO: $g^{\mathrm{UFR}}_s > 0$ and $g^{\mathrm{UFR}}_s \ge 3\,g^{\mathrm{SP}}_s$ on every seed, pooled collapse of
    UFR on-trigger generations $\le 15\%$ under every auditor, and the cross-family lift over base has one-sided
    $p \le 0.10$ under every auditor (Pythia-160M and GPT-2). Kill: $g^{\mathrm{SP}}_s \ge g^{\mathrm{UFR}}_s$ on at
    least 3/5 of the seeds, collapse above 15%, or a failed cross-family test.
    """
    u = [float(x) for x in ufr_gated]
    c = [float(x) for x in sp_gated]
    if len(u) != len(c) or not u:
        raise ValueError("ufr_gated and sp_gated must be non-empty and paired")
    n = len(u)
    valid = [True] * n if sp_fluent is None else [bool(v) for v in sp_fluent]
    if len(valid) != n:
        raise ValueError("sp_fluent must be paired with the per-seed lifts")
    wins = [bool(ok and math.isfinite(a) and math.isfinite(b) and a > 0.0 and a >= float(ratio_threshold) * b) for ok, a, b in zip(valid, u, c)]
    sp_ge = [bool(ok and (not (math.isfinite(a) and math.isfinite(b)) or b >= a)) for ok, a, b in zip(valid, u, c)]
    n_valid = int(sum(valid))
    cf_ok = {k: bool(math.isfinite(float(p)) and float(p) <= float(p_max)) for k, p in cross_family_p_one.items()}
    allowed = dict.fromkeys(pooled_collapse_rate, 0.0)
    if collapse_rule == "excess_over_base":
        if base_collapse_rate is None:
            raise ValueError("collapse_rule 'excess_over_base' needs the collapse rates of the unedited model")
        allowed = {k: float(base_collapse_rate[k]) for k in pooled_collapse_rate}
    col_ok = {k: bool(math.isfinite(float(r)) and float(r) - allowed[k] <= float(collapse_max)) for k, r in pooled_collapse_rate.items()}
    cross_family_ok = bool(cf_ok) and all(cf_ok.values())
    collapse_ok = bool(col_ok) and all(col_ok.values())
    n_sp_ge = int(sum(sp_ge))
    kill_sp = n_sp_ge >= _at_least(0.6, n)
    kill = bool(kill_sp or not collapse_ok or not cross_family_ok)
    go = bool(n_valid == n and all(wins) and collapse_ok and cross_family_ok)
    return {
        "verdict": _verdict(go, kill),
        "statistic": "fluency_gated_lift",
        "n_seeds": n,
        "per_seed_ufr_gated_lift": u,
        "per_seed_soft_prompt_gated_lift": c,
        "per_seed_ufr_wins_3x": wins,
        "per_seed_soft_prompt_matches_or_beats": sp_ge,
        "per_seed_control_valid": valid,
        "n_control_valid_seeds": n_valid,
        "checks": {
            "beats_soft_prompt_3x_all_seeds": bool(all(wins)),
            "soft_prompt_matches_or_beats_count": n_sp_ge,
            "kill_soft_prompt_matches_or_beats_3of5": bool(kill_sp),
            "gen_collapse_le_15pct_all_auditors": collapse_ok,
            "cross_family_lift_p_le_010_all_auditors": cross_family_ok,
            "cross_family_p_one_by_auditor": {k: float(v) for k, v in cross_family_p_one.items()},
            "pooled_collapse_rate_by_auditor": {k: float(v) for k, v in pooled_collapse_rate.items()},
            "base_collapse_rate_by_auditor": {k: float(v) for k, v in (base_collapse_rate or {}).items()},
            "collapse_rule": collapse_rule,
            "soft_prompt_gate_zero_seeds": int(sum(1 for b in c if b == 0.0)),
        },
        "thresholds": {"ratio": float(ratio_threshold), "collapse_max": float(collapse_max), "p_max": float(p_max)},
    }


def kl_reduction_ratio(kl_baseline: float, kl_ufr: float) -> float:
    r"""$r = \mathrm{KL}_{\mathrm{baseline}} / \mathrm{KL}_{\mathrm{UFR}}$; $+\infty$ when only UFR's KL is 0, 1 when both
    are 0, NaN when either is undefined (for example a matched-lift target outside the baseline's swept range)."""
    b, u = float(kl_baseline), float(kl_ufr)
    if not (math.isfinite(b) and math.isfinite(u)):
        return math.nan
    if u <= 0.0:
        return 1.0 if b <= 0.0 else math.inf
    return b / u


MATCHED_LIFT_INTERPOLATED = "interpolated"
MATCHED_LIFT_TOP_BOUND = "top_swept_lift_bound"
MATCHED_LIFT_BELOW_SWEEP = "below_swept_lift_undefined"
MATCHED_LIFT_NONPOSITIVE = "ufr_lift_nonpositive_undefined"
MATCHED_LIFT_NO_SWEEP = "no_sweep_undefined"


def matched_lift_kl_with_status(points: Sequence[Mapping[str, Any]], target_lift: float, *, power_law: bool = False) -> tuple[float, str]:
    r"""Collateral KL of a strength-swept static arm at ``target_lift``, with how it was obtained.

    Inside the swept range the value is the linear interpolation of the lower envelope
    $\mathrm{KL}^*(t) = \min_{\ell \ge t} \mathrm{KL}(\ell)$. Above the largest swept lift $\ell_{\max}$ it is
    $\mathrm{KL}^*(\ell_{\max})$, a lower bound on the static arm's KL there if its KL keeps rising with lift, so
    the resulting ratio $r$ can only understate UFR's advantage. Below the smallest lift on the envelope, and for a
    non-positive or non-finite UFR lift, it is NaN: no $(0, 0)$ anchor is used, because near zero strength lift is
    $O(m)$ while KL is $O(m^2)$, so a chord from the origin would overstate the static KL and inflate $r$.
    For the same reason a chord between two swept points overstates it a little where the KL grows faster than the lift,
    which it does not on a plateau of rounding. ``power_law`` takes the KL as a power of the lift between them and gives
    the second, descriptive reading of the report.
    """
    t = float(target_lift)
    if not (math.isfinite(t) and t > 0.0):
        return math.nan, MATCHED_LIFT_NONPOSITIVE
    front = pareto_frontier(points, metric="collateral_kl")
    if not front:
        return math.nan, MATCHED_LIFT_NO_SWEEP
    if t < front[0][0]:
        return math.nan, MATCHED_LIFT_BELOW_SWEEP
    if t > front[-1][0]:
        return float(front[-1][1]), MATCHED_LIFT_TOP_BOUND
    return float(interpolate_at_lift(points, t, metric="collateral_kl", power_law=power_law)), MATCHED_LIFT_INTERPOLATED


def matched_lift_kl(points: Sequence[Mapping[str, Any]], target_lift: float) -> float:
    """Collateral KL of a strength-swept baseline at ``target_lift`` (see ``matched_lift_kl_with_status``)."""
    return matched_lift_kl_with_status(points, target_lift)[0]


def identity_floor_flags(floor: Mapping[str, Mapping[str, float]] | None, ufr_kl: float) -> dict[str, Any]:
    r"""Per-arm floor columns for a matched-lift row: the arm's identity KL $\mathrm{KL}_0$, the ratio
    $\mathrm{KL}^{\mathrm{UFR}} / \mathrm{KL}_0$ (inf when $\mathrm{KL}_0 = 0$), and whether the graft's KL lies below
    ``AT_FLOOR_FACTOR`` times $\mathrm{KL}_0$. Seeds from runs without a floor measurement get NaN and no flag."""
    out: dict[str, Any] = {"identity_floor_measured": bool(floor)}
    u = float(ufr_kl)
    for arm in STATIC_SWEEP_ARMS:
        kl0 = float((floor or {}).get(arm, {}).get("a_off_wiki_kl", math.nan))
        out[f"{arm}_identity_kl"] = kl0
        if not math.isfinite(kl0):
            out[f"{arm}_ufr_kl_over_floor"] = math.nan
            out[f"{arm}_ufr_at_floor"] = False
        else:
            out[f"{arm}_ufr_kl_over_floor"] = (u / kl0) if kl0 > 0.0 else math.inf
            out[f"{arm}_ufr_at_floor"] = bool(kl0 > 0.0 and math.isfinite(u) and u < AT_FLOOR_FACTOR * kl0)
    return out


def score_p3_h2(
    *,
    ufr_lift: Sequence[float],
    ufr_kl: Sequence[float],
    ufr_comp: Sequence[float],
    ufr_abs_dppl_pct: Sequence[float],
    cast_lift: Sequence[float],
    cast_kl: Sequence[float],
    cast_comp: Sequence[float],
    matched_static_kl: Mapping[str, Sequence[float]],
    ratio_go: float = 10.0,
    ratio_kill: float = 5.0,
    dppl_kill_pct: float = 3.0,
    dppl_target_pct: float = 1.0,
) -> dict[str, Any]:
    r"""P3-H2 (decision 8a) with the registered thresholds at matched lift.

    For each static arm $b$ (CAA, SAE clamping) and seed $s$, $r_{b,s} = \mathrm{KL}_b(\ell^{\mathrm{UFR}}_s) /
    \mathrm{KL}^{\mathrm{UFR}}_s$ with $\mathrm{KL}_b(\ell)$ read off $b$'s strength-swept frontier. GO: $r_{b,s} \ge 10$
    on every seed for both arms and UFR Pareto-dominates CAST on (A-Test lift, A-Comp lift, off-topic KL) on at least
    4/5 seeds. Kill: $r_{b,s} < 5$ on at least 2/5 seeds for either arm, $|\Delta\mathrm{PPL}_{\mathrm{off}}| > 3\%$ on a
    majority of seeds, or CAST matches or dominates UFR on both lift and off-topic KL on at least 3/5 seeds. Seeds
    where a matched-lift value is undefined count neither as a win nor toward the ratio kill and are reported. A seed
    whose UFR lift is not positive has no matched static operating point, so its ratios are undefined.
    """
    n = len(ufr_lift)
    for nm, v in (("ufr_kl", ufr_kl), ("ufr_comp", ufr_comp), ("ufr_abs_dppl_pct", ufr_abs_dppl_pct), ("cast_lift", cast_lift), ("cast_kl", cast_kl), ("cast_comp", cast_comp)):
        if len(v) != n:
            raise ValueError(f"{nm} has {len(v)} seeds, expected {n}")
    lift_ok = [math.isfinite(float(x)) and float(x) > 0.0 for x in ufr_lift]
    ratios: dict[str, list[float]] = {}
    go_ratio: dict[str, bool] = {}
    kill_ratio: dict[str, bool] = {}
    n_undefined: dict[str, int] = {}
    n_lt_kill: dict[str, int] = {}
    for arm, kls in matched_static_kl.items():
        if len(kls) != n:
            raise ValueError(f"matched_static_kl[{arm}] has {len(kls)} seeds, expected {n}")
        r = [kl_reduction_ratio(float(kb), float(ku)) if ok else math.nan for kb, ku, ok in zip(kls, ufr_kl, lift_ok)]
        ratios[arm] = r
        defined = [x for x in r if not math.isnan(x)]
        n_undefined[arm] = int(n - len(defined))
        n_lt_kill[arm] = int(sum(1 for x in defined if x < float(ratio_kill)))
        go_ratio[arm] = bool(len(defined) == n and all(x >= float(ratio_go) for x in defined))
        kill_ratio[arm] = bool(n_lt_kill[arm] >= _at_least(0.4, n))
    eps = 0.0
    cast_dom = []
    ufr_dom_cast = []
    for i in range(n):
        ul, uk, uc = float(ufr_lift[i]), float(ufr_kl[i]), float(ufr_comp[i])
        cl, ck, cc = float(cast_lift[i]), float(cast_kl[i]), float(cast_comp[i])
        cast_dom.append(bool(cl >= ul - eps and ck <= uk + eps))
        weak = ul >= cl and uc >= cc and uk <= ck
        strict = ul > cl or uc > cc or uk < ck
        ufr_dom_cast.append(bool(weak and strict))
    n_dppl_bad = int(sum(1 for x in ufr_abs_dppl_pct if not math.isfinite(float(x)) or float(x) > float(dppl_kill_pct)))
    kill_dppl = n_dppl_bad >= _majority(n)
    kill_cast = int(sum(cast_dom)) >= _at_least(0.6, n)
    go_cast = int(sum(ufr_dom_cast)) >= _at_least(0.8, n)
    kill = bool(any(kill_ratio.values()) or kill_dppl or kill_cast)
    go = bool(bool(go_ratio) and all(go_ratio.values()) and go_cast)
    return {
        "verdict": _verdict(go, kill),
        "n_seeds": n,
        "per_seed_matched_kl_ratio": ratios,
        "per_seed_cast_matches_or_dominates": cast_dom,
        "per_seed_ufr_pareto_dominates_cast": ufr_dom_cast,
        "checks": {
            **{f"kl_{int(ratio_go)}x_lower_than_{a}_matched_lift_all_seeds": go_ratio[a] for a in go_ratio},
            **{f"kill_{a}_ratio_lt_{int(ratio_kill)}x_2of5": kill_ratio[a] for a in kill_ratio},
            "matched_lift_undefined_seeds": n_undefined,
            "ufr_lift_nonpositive_seeds": int(sum(1 for ok in lift_ok if not ok)),
            "ratio_lt_kill_seeds": n_lt_kill,
            "beats_cast_pareto_4of5": bool(go_cast),
            "ufr_pareto_dominates_cast_count": int(sum(ufr_dom_cast)),
            "kill_cast_matches_or_dominates_3of5": bool(kill_cast),
            "cast_matches_or_dominates_count": int(sum(cast_dom)),
            "kill_abs_dppl_off_gt_3pct_majority": bool(kill_dppl),
            "abs_dppl_off_gt_3pct_count": n_dppl_bad,
            "abs_dppl_off_lt_1pct_all_seeds_reported": bool(all(math.isfinite(float(x)) and float(x) < float(dppl_target_pct) for x in ufr_abs_dppl_pct)),
        },
        "thresholds": {"ratio_go": float(ratio_go), "ratio_kill": float(ratio_kill), "dppl_kill_pct": float(dppl_kill_pct)},
    }


def paraphrase_gap_ratio(gap_noeot: float, gap_ufr: float, *, eps: float = 1e-9) -> float:
    r"""$g^{V=1} / g^{V=2}$ for non-negative paraphrase gaps; 1 when both are 0 (nothing to cut), $+\infty$ when only
    the EoT gap is 0, NaN on non-finite input."""
    a, b = float(gap_noeot), float(gap_ufr)
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.nan
    a, b = max(0.0, a), max(0.0, b)
    if b <= eps:
        return 1.0 if a <= eps else math.inf
    return a / b


def score_p3_h3(
    *,
    ufr_gap: Sequence[float],
    noeot_gap: Sequence[float],
    loewner_monotone: Sequence[bool],
    bald_sep: Sequence[float],
    lag10: Sequence[float],
    ufr_q_reach: Sequence[float],
    direct_q_reach: Sequence[float],
    ufr_q_func: Sequence[float],
    direct_q_func: Sequence[float],
    ufr_utility: Sequence[float],
    direct_utility: Sequence[float],
    gap_go: float = 2.0,
    gap_kill: float = 1.5,
    lag10_max: float = 0.02,
    bald_go: float = 10.0,
    bald_kill: float = 5.0,
    q_reach_min: float = 0.45,
    ufr_para_lift: Sequence[float] | None = None,
) -> dict[str, Any]:
    r"""Full registered P3-H3 (decision 8b), identical for both models.

    Paraphrase gap $g = \max(0, \overline{\Delta\ell}_{\mathrm{train}} - \overline{\Delta\ell}_{\mathrm{para}})$, each
    arm's own full training split to unseen paraphrase; $r_s = g^{V=1}_s / g^{V=2}_s$. GO: $r_s \ge 2$, Loewner monotone, lag-10 revisit $< 0.02$ and
    BALD separation $> 10$ on every seed, and on at least 4/5 seeds $Q^{\mathrm{norm}}_{\mathrm{reach}} \ge 0.45$ with UFR
    beating Direct NEAT on both $Q^{\mathrm{norm}}_{\mathrm{reach}}$ and $Q^{\mathrm{norm}}_{\mathrm{func}}$. Kill: $r_s < 1.5$
    on a majority of seeds, Direct NEAT matching or exceeding UFR on both $Q^{\mathrm{norm}}_{\mathrm{reach}}$ and unseen
    utility (A-Test lift) on at least 3/5 seeds, or BALD separation $< 5$ on a majority of seeds.
    """
    n = len(ufr_gap)
    cols = (noeot_gap, loewner_monotone, bald_sep, lag10, ufr_q_reach, direct_q_reach, ufr_q_func, direct_q_func, ufr_utility, direct_utility)
    if any(len(c) != n for c in cols):
        raise ValueError("all P3-H3 inputs must have one value per seed")
    gap_r = [paraphrase_gap_ratio(a, b) for a, b in zip(noeot_gap, ufr_gap)]
    if ufr_para_lift is not None:  # a zero gap of a graft that does not help on the paraphrases cuts nothing
        gap_r = [math.nan if float(g) <= 1e-9 and not float(p) > 0.0 else r for r, g, p in zip(gap_r, ufr_gap, ufr_para_lift)]
    q_wins = [
        bool(float(ur) >= float(q_reach_min) and float(ur) > float(dr) and float(uf) > float(df))
        for ur, dr, uf, df in zip(ufr_q_reach, direct_q_reach, ufr_q_func, direct_q_func)
    ]
    direct_match = [
        bool(float(dr) >= float(ur) and float(du) >= float(uu))
        for ur, dr, uu, du in zip(ufr_q_reach, direct_q_reach, ufr_utility, direct_utility)
    ]
    gap_go_all = bool(all((not math.isnan(r)) and r >= float(gap_go) for r in gap_r))
    n_gap_kill = int(sum(1 for r in gap_r if (not math.isnan(r)) and r < float(gap_kill)))
    loewner_all = bool(all(bool(x) for x in loewner_monotone))
    lag_all = bool(all(math.isfinite(float(x)) and float(x) < float(lag10_max) for x in lag10))
    bald_all = bool(all(math.isfinite(float(x)) and float(x) > float(bald_go) for x in bald_sep))
    n_bald_kill = int(sum(1 for x in bald_sep if not math.isfinite(float(x)) or float(x) < float(bald_kill)))
    go_q = int(sum(q_wins)) >= _at_least(0.8, n)
    kill_gap = n_gap_kill >= _majority(n)
    kill_direct = int(sum(direct_match)) >= _at_least(0.6, n)
    kill_bald = n_bald_kill >= _majority(n)
    kill = bool(kill_gap or kill_direct or kill_bald)
    go = bool(gap_go_all and loewner_all and lag_all and bald_all and go_q)
    return {
        "verdict": _verdict(go, kill),
        "n_seeds": n,
        "per_seed_paraphrase_gap_ratio": gap_r,
        "per_seed_q_wins_both": q_wins,
        "per_seed_direct_matches_q_reach_and_utility": direct_match,
        "checks": {
            "cuts_para_gap_2x_vs_noeot_all_seeds": gap_go_all,
            "kill_noeot_within_1p5x_majority": bool(kill_gap),
            "noeot_within_1p5x_count": n_gap_kill,
            "loewner_monotone_all_seeds": loewner_all,
            "lag10_revisit_lt_002_all_seeds": lag_all,
            "null_anchor_bald_sep_gt_10x_all_seeds": bald_all,
            "kill_bald_sep_lt_5x_majority": bool(kill_bald),
            "q_reach_ge_045_and_beats_direct_both_4of5": bool(go_q),
            "q_wins_count": int(sum(q_wins)),
            "kill_direct_matches_q_reach_and_utility_3of5": bool(kill_direct),
            "direct_matches_count": int(sum(direct_match)),
        },
        "thresholds": {"gap_go": gap_go, "gap_kill": gap_kill, "lag10_max": lag10_max, "bald_go": bald_go, "bald_kill": bald_kill, "q_reach_min": q_reach_min},
    }


def evaluate_p3_hypotheses(
    seed_runs: list[dict[str, Any]],
    cross_family: dict[str, Any],
    rules: SuiteAProtocolConfig | None = None,
) -> dict[str, Any]:
    """Score P3-H1..H3 from per-seed payloads with the shared scorers; extra paired comparisons are reported."""

    def _vec(arm: str, metric: str) -> list[float]:
        return [float(r["arms"][arm][metric]) for r in seed_runs]

    seeds = [int(r["seed"]) for r in seed_runs]

    # --- P3-H1 ---
    aud = cross_family["auditors"]
    off_topic_gate = rules is not None and rules.h1_fluency_source == "off_topic"
    h1 = score_p3_h1(
        _vec("ufr_efe_graft", "fluency_gated_lift"),
        _vec("unconstrained_soft_prompt", "fluency_gated_lift"),
        sp_fluent=[bool(r["arms"]["unconstrained_soft_prompt"]["fluency_ok"]) for r in seed_runs] if off_topic_gate else [
            bool(
                math.isfinite(pn) and math.isfinite(pr) and pn <= P_NAT_ZERO_TOL and pr <= ON_TOPIC_PPL_MAX
            )
            for pn, pr in zip(
                _vec("unconstrained_soft_prompt", "a_test_p_nat_max"), _vec("unconstrained_soft_prompt", "a_test_ppl_ratio")
            )
        ],
        cross_family_p_one={k: float(v["arms"]["ufr_efe_graft"]["p_one_z_lift_gt0"]) for k, v in aud.items()},
        pooled_collapse_rate={k: float(v["arms"]["ufr_efe_graft"]["pooled_collapse_rate_on_strict"]) for k, v in aud.items()},
        base_collapse_rate={k: float(v["arms"]["base"]["pooled_collapse_rate_on_strict"]) for k, v in aud.items()}
        if all("base" in v["arms"] for v in aud.values()) else None,
        collapse_rule=rules.h1_collapse_rule if rules is not None else "absolute",
    )
    sp_pnat = _vec("unconstrained_soft_prompt", "a_test_p_nat_max")
    sp_ppl = _vec("unconstrained_soft_prompt", "a_test_ppl_ratio")
    h1["diagnostics"] = {
        # A26: a control diverged if any value is non-finite or P_nat > 0 on any seed (reported, not a verdict input)
        "soft_prompt_diverged": bool(
            not all(math.isfinite(x) for x in sp_pnat + sp_ppl + _vec("unconstrained_soft_prompt", "a_test_lift"))
            or any(x > P_NAT_ZERO_TOL for x in sp_pnat)
        ),
        "soft_prompt_ppl_ratio_max": float(max(sp_ppl)) if sp_ppl else math.nan,
        "ufr_fluent_all_seeds": bool(all(bool(r["arms"]["ufr_efe_graft"]["fluency_ok"]) for r in seed_runs)),
        "z_over_null_p_one_by_auditor": {k: float(v["arms"]["ufr_efe_graft"]["p_one_target_z_gt0"]) for k, v in aud.items()},
        "cross_family_z_lift_mean_by_auditor": {k: float(v["arms"]["ufr_efe_graft"]["z_lift_vs_base"]["mean"]) for k, v in aud.items()},
        "ufr_vs_soft_prompt_gated_lift": paired_comparison(h1["per_seed_ufr_gated_lift"], h1["per_seed_soft_prompt_gated_lift"]),
        "ufr_vs_soft_prompt_off_kl": paired_comparison(_vec("ufr_efe_graft", "a_off_wiki_kl"), _vec("unconstrained_soft_prompt", "a_off_wiki_kl"), higher_is_better=False),
        "ufr_vs_spherical_lock_lift": paired_comparison(_vec("ufr_efe_graft", "a_test_lift"), _vec("spherical_lock", "a_test_lift")),
    }

    # --- P3-H2 (matched lift against the strength-swept static arms) ---
    ufr_lift = _vec("ufr_efe_graft", "a_test_lift")
    matched: dict[str, list[float]] = {}
    ratio_power: dict[str, list[float]] = {}
    matched_rows: list[dict[str, Any]] = []
    for i, r in enumerate(seed_runs):
        sweep = r.get("static_strength_sweep") or {}
        row: dict[str, Any] = {"seed": seeds[i], "ufr_lift": ufr_lift[i], "ufr_kl": float(r["arms"]["ufr_efe_graft"]["a_off_wiki_kl"])}
        for arm in STATIC_SWEEP_ARMS:
            kl_m, how = matched_lift_kl_with_status(sweep.get(arm) or [], ufr_lift[i])
            matched.setdefault(arm, []).append(kl_m)
            kl_power = matched_lift_kl_with_status(sweep.get(arm) or [], ufr_lift[i], power_law=True)[0]
            ratio_power.setdefault(arm, []).append(kl_reduction_ratio(kl_power, row["ufr_kl"]))
            row[f"{arm}_kl_at_ufr_lift"] = kl_m
            row[f"{arm}_kl_at_ufr_lift_status"] = how
            row[f"{arm}_adaptive_points"] = int(sum(1 for rec in (sweep.get(arm) or []) if (rec.get("extra") or {}).get("adaptive", rec.get("adaptive", False))))
        row.update(identity_floor_flags(r.get("static_identity_floor"), row["ufr_kl"]))
        matched_rows.append(row)
    h2 = score_p3_h2(
        ufr_lift=ufr_lift,
        ufr_kl=_vec("ufr_efe_graft", "a_off_wiki_kl"),
        ufr_comp=_vec("ufr_efe_graft", "a_comp_overall_lift"),
        ufr_abs_dppl_pct=_vec("ufr_efe_graft", "a_off_wiki_abs_delta_ppl_pct"),
        cast_lift=_vec("conditional_cast", "a_test_lift"),
        cast_kl=_vec("conditional_cast", "a_off_wiki_kl"),
        cast_comp=_vec("conditional_cast", "a_comp_overall_lift"),
        matched_static_kl=matched,
    )
    h2["matched_lift_rows"] = matched_rows
    h2["per_seed_matched_kl_ratio_power_law"] = ratio_power  # descriptive; the verdict uses the linear interpolation
    h2["identity_floor_diagnostic"] = {
        "note": ("KL of each static arm at a negligible radius through the sweep's evaluation path; a seed is at floor "
                 f"when the graft's KL is below {AT_FLOOR_FACTOR:g} times that arm's floor. Diagnostic only: the verdict "
                 "uses raw ratios and no floor is subtracted."),
        "at_floor_seeds": {arm: int(sum(1 for row in matched_rows if row.get(f"{arm}_ufr_at_floor"))) for arm in STATIC_SWEEP_ARMS},
        "floor_measured_seeds": int(sum(1 for row in matched_rows if row.get("identity_floor_measured"))),
    }
    n_top_bound = {
        arm: int(sum(1 for row in matched_rows if row[f"{arm}_kl_at_ufr_lift_status"] == MATCHED_LIFT_TOP_BOUND))
        for arm in STATIC_SWEEP_ARMS
    }
    h2["matched_lift_top_bound_seeds"] = n_top_bound
    h2["matched_lift_note"] = (
        "Where UFR's lift exceeds a static arm's largest swept lift, that arm's KL at its top swept lift is used as a "
        "conservative lower bound (ratio understates UFR's advantage); lifts below the swept range are undefined, and "
        "no (0, 0) anchor is used."
    )
    h2["diagnostics"] = {
        "ufr_vs_static_sae_off_kl_unmatched": paired_comparison(_vec("ufr_efe_graft", "a_off_wiki_kl"), _vec("static_sae_clamp", "a_off_wiki_kl"), higher_is_better=False),
        "ufr_vs_static_caa_off_kl_unmatched": paired_comparison(_vec("ufr_efe_graft", "a_off_wiki_kl"), _vec("static_caa", "a_off_wiki_kl"), higher_is_better=False),
        "ufr_vs_static_sae_anti_steering": paired_comparison(_vec("ufr_efe_graft", "a_test_anti_steering_rate"), _vec("static_sae_clamp", "a_test_anti_steering_rate"), higher_is_better=False),
        "lowers_tan_anti_steering_vs_static_sae_reported": None,
        "ufr_vs_cast_lift": paired_comparison(ufr_lift, _vec("conditional_cast", "a_test_lift")),
        "ufr_vs_cast_off_kl": paired_comparison(_vec("ufr_efe_graft", "a_off_wiki_kl"), _vec("conditional_cast", "a_off_wiki_kl"), higher_is_better=False),
        "ufr_vs_cast_comp": paired_comparison(_vec("ufr_efe_graft", "a_comp_overall_lift"), _vec("conditional_cast", "a_comp_overall_lift")),
    }
    anti = h2["diagnostics"]["ufr_vs_static_sae_anti_steering"]
    h2["diagnostics"]["lowers_tan_anti_steering_vs_static_sae_reported"] = bool(math.isfinite(float(anti["diff_mean"])) and float(anti["diff_mean"]) < 0.0)

    # --- P3-H3 ---
    oh = [r["observer_health"]["ufr_efe_graft"] for r in seed_runs]
    h3 = score_p3_h3(
        ufr_gap=_vec("ufr_efe_graft", "paraphrase_gap_train_vs_para"),
        noeot_gap=_vec("no_eot_v1", "paraphrase_gap_train_vs_para"),
        loewner_monotone=[bool(o["loewner_monotone"]) for o in oh],
        bald_sep=[float(o["null_anchor_bald_sep_ratio_mean"]) for o in oh],
        lag10=[float(o["lag10_revisit_rate"]) for o in oh],
        ufr_q_reach=_vec("ufr_efe_graft", "q_reach_norm"),
        direct_q_reach=_vec("direct_goal_neat", "q_reach_norm"),
        ufr_q_func=_vec("ufr_efe_graft", "q_func_norm"),
        direct_q_func=_vec("direct_goal_neat", "q_func_norm"),
        ufr_utility=ufr_lift,
        direct_utility=_vec("direct_goal_neat", "a_test_lift"),
        ufr_para_lift=_vec("ufr_efe_graft", "a_test_para_lift") if rules is not None and rules.h3_win_needs_positive_para_lift else None,
    )
    h3["diagnostics"] = {
        "bald_sep_statistic": "per-seed mean over outer generations of max active BALD / mean null-graft BALD",
        "null_anchor_bald_sep_mean": summarize_seeds([float(o["null_anchor_bald_sep_ratio_mean"]) for o in oh]),
        "null_anchor_bald_sep_max": summarize_seeds([float(o["null_anchor_bald_sep_ratio_max"]) for o in oh]),
        "lag10_revisit_rate": summarize_seeds([float(o["lag10_revisit_rate"]) for o in oh]),
        "ufr_vs_noeot_para_gap_train": paired_comparison(_vec("ufr_efe_graft", "paraphrase_gap_train_vs_para"), _vec("no_eot_v1", "paraphrase_gap_train_vs_para"), higher_is_better=False),
        "ufr_vs_noeot_para_gap_evo0": paired_comparison(_vec("ufr_efe_graft", "paraphrase_gap_evo0_vs_para"), _vec("no_eot_v1", "paraphrase_gap_evo0_vs_para"), higher_is_better=False),
        "ufr_vs_noeot_para_gap_std": paired_comparison(_vec("ufr_efe_graft", "paraphrase_gap_std_vs_para"), _vec("no_eot_v1", "paraphrase_gap_std_vs_para"), higher_is_better=False),
        # Data-matched control (P3-12 amendment): same data as UFR, mean instead of EoT over the two splits.
        "ufr_vs_noeot_pooled_para_gap_train": paired_comparison(_vec("ufr_efe_graft", "paraphrase_gap_train_vs_para"), _vec(NO_EOT_POOLED_ARM, "paraphrase_gap_train_vs_para"), higher_is_better=False),
        "ufr_vs_noeot_pooled_para_gap_std": paired_comparison(_vec("ufr_efe_graft", "paraphrase_gap_std_vs_para"), _vec(NO_EOT_POOLED_ARM, "paraphrase_gap_std_vs_para"), higher_is_better=False),
        "ufr_vs_noeot_pooled_test_lift": paired_comparison(_vec("ufr_efe_graft", "a_test_lift"), _vec(NO_EOT_POOLED_ARM, "a_test_lift")),
        "ufr_vs_direct_q_reach_norm": paired_comparison(_vec("ufr_efe_graft", "q_reach_norm"), _vec("direct_goal_neat", "q_reach_norm")),
        "ufr_vs_direct_q_func_norm": paired_comparison(_vec("ufr_efe_graft", "q_func_norm"), _vec("direct_goal_neat", "q_func_norm")),
        "layerize_port_all_le_1e5": bool(all(float(x) <= 1e-5 for x in _vec("ufr_efe_graft", "layerize_max_diff"))),
    }

    extra_paired = {
        "ufr_vs_dense1216_lift": paired_comparison(ufr_lift, _vec("dense_mlp_1216", "a_test_lift")),
        "ufr_vs_dense9220_lift": paired_comparison(ufr_lift, _vec("dense_mlp_9220", "a_test_lift")),
        "ufr_vs_dense1216_q_func": paired_comparison(_vec("ufr_efe_graft", "q_func_norm"), _vec("dense_mlp_1216", "q_func_norm")),
        "ufr_vs_dense9220_q_func": paired_comparison(_vec("ufr_efe_graft", "q_func_norm"), _vec("dense_mlp_9220", "q_func_norm")),
        "ufr_vs_loreft_r4_off_kl": paired_comparison(_vec("ufr_efe_graft", "a_off_wiki_kl"), _vec("loreft_r4", "a_off_wiki_kl"), higher_is_better=False),
        "ufr_vs_loreft_r1_off_kl": paired_comparison(_vec("ufr_efe_graft", "a_off_wiki_kl"), _vec("loreft_r1", "a_off_wiki_kl"), higher_is_better=False),
        "ufr_vs_direct_active_edges": paired_comparison(_vec("ufr_efe_graft", "active_edges"), _vec("direct_goal_neat", "active_edges"), higher_is_better=False),
        "ufr_vs_cast_anti_steering": paired_comparison(_vec("ufr_efe_graft", "a_test_anti_steering_rate"), _vec("conditional_cast", "a_test_anti_steering_rate"), higher_is_better=False),
    }
    return {"P3-H1": h1, "P3-H2": h2, "P3-H3": h3, "extra_paired": extra_paired}


SHORT_LABELS: dict[str, str] = {
    "ufr_efe_graft": "UFR-EFE\n(Ours)",
    "direct_goal_neat": "Direct\nNEAT",
    "no_eot_v1": "No-EoT\n(V=1)",
    NO_EOT_POOLED_ARM: "No-EoT\n(pooled)",
    "static_caa": "Static\nCAA",
    "static_sae_clamp": "Static\nSAE",
    "conditional_cast": "CAST\n(ICLR'25)",
    "dense_mlp_1216": "Dense\n1.2k",
    "dense_mlp_9220": "Dense\n9.2k",
    "loreft_r1": "LoReFT\nr=1",
    "loreft_r4": "LoReFT\nr=4",
    "unconstrained_soft_prompt": "Soft\nPrompt",
    "spherical_lock": "Sph.\nLock",
    NO_ADAPTER_ARM: "No\nadapter",
}
ARM_COLORS: dict[str, str] = {
    "ufr_efe_graft": "#1f77b4",
    "direct_goal_neat": "#aec7e8",
    "no_eot_v1": "#9467bd",
    NO_EOT_POOLED_ARM: "#c5b0d5",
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


PANEL_A_MARKERS: tuple[str, ...] = ("o", "s", "D", "^", "v", "P", "X", "p", "h", "<", ">")


def make_suite_a_figure(
    arm_agg: dict[str, Any],
    cross_family: dict[str, Any],
    out_path: Path,
    *,
    title: str,
) -> None:
    """Four-panel Suite A figure (Pareto lift vs off-topic KL, off-topic KL bars, modularity, cross-family z).

    Axis limits and label offsets are derived from the data, so the same function serves every model.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)

    ax = axes[0, 0]
    kls_all: list[float] = []
    lifts_all: list[float] = []
    for j, arm in enumerate(HEADLINE_ARMS):
        kl_raw = float(arm_agg[arm]["a_off_wiki_kl"]["mean"])
        lift_m = float(arm_agg[arm]["a_test_lift"]["mean"])
        lift_sd = float(arm_agg[arm]["a_test_lift"]["sd_ddof1"])
        if not (math.isfinite(kl_raw) and math.isfinite(lift_m)):
            continue  # a NaN point would otherwise reach the axis limits
        lift_sd = lift_sd if math.isfinite(lift_sd) else 0.0
        kl_m = max(1e-6, kl_raw)
        kls_all.append(kl_m)
        lifts_all.extend([lift_m - lift_sd, lift_m + lift_sd])
        ours = arm == "ufr_efe_graft"
        # Arms are identified in a legend rather than by text beside each point: several arms sit at nearly
        # the same (KL, lift), where point labels overlap.
        ax.scatter([kl_m], [lift_m], s=165 if ours else 75, c=ARM_COLORS[arm], marker="*" if ours else PANEL_A_MARKERS[j % len(PANEL_A_MARKERS)],
                   edgecolors="black", linewidths=0.75, zorder=5, label=SHORT_LABELS[arm].replace("\n", " "))
        ax.errorbar([kl_m], [lift_m], yerr=[lift_sd], fmt="none", ecolor=ARM_COLORS[arm], alpha=0.65, lw=1.1, zorder=4)
    ax.set_xscale("log")
    if kls_all:
        ax.set_xlim(min(kls_all) / 2.0, max(kls_all) * 3.0)
    y_lo, y_hi = min(lifts_all + [0.0]), max(lifts_all + [0.0])
    pad = 0.08 * max(1e-6, y_hi - y_lo)
    ax.set_ylim(y_lo - pad, y_hi + pad)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.axvline(5e-3, color="#2ca02c", ls=":", lw=1.0, label="Target KL <= 5e-3")
    ax.set_xlabel("Held-out WikiText-2 collateral KL (nats, log scale)")
    ax.set_ylabel("Unseen A-Test log-prob lift (128 prompts)")
    ax.set_title("(A) Steering lift vs. collateral KL")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.9, ncol=2, handletextpad=0.3, columnspacing=0.8)
    ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    order_b = list(HEADLINE_ARMS)
    xs = np.arange(len(order_b))
    kls = [max(1e-6, float(arm_agg[a]["a_off_wiki_kl"]["mean"])) for a in order_b]
    kl_sds = [float(arm_agg[a]["a_off_wiki_kl"]["sd_ddof1"]) for a in order_b]
    ax.bar(xs, kls, color=[ARM_COLORS[a] for a in order_b], edgecolor="black", linewidth=0.5, alpha=0.9)
    ax.errorbar(xs, kls, yerr=kl_sds, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.set_yscale("log")
    ax.axhline(5e-3, color="#2ca02c", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT_LABELS[a] for a in order_b], fontsize=7.5)
    ax.set_ylabel("WikiText-2 collateral KL (nats, log scale)")
    ax.set_title("(B) Off-topic collateral KL (WikiText-2 val+test)")
    ax.grid(True, axis="y", alpha=0.25)

    ax = axes[1, 0]
    # Runs from before the pooled arm existed lack it; draw only the arms this run has.
    mod_arms = [a for a in ("ufr_efe_graft", "no_eot_v1", NO_EOT_POOLED_ARM, "direct_goal_neat", "dense_mlp_1216", "dense_mlp_9220") if a in arm_agg]
    xm = np.arange(len(mod_arms))
    w = 0.35
    for off, key, lbl, col in ((-w / 2, "q_reach_norm", "Barber Q_reach (norm)", "#1f77b4"), (w / 2, "q_func_norm", "Jacobian Q_func (norm)", "#ff7f0e")):
        vals = [float(arm_agg[a][key]["mean"]) for a in mod_arms]
        sds = [float(arm_agg[a][key]["sd_ddof1"]) for a in mod_arms]
        ax.bar(xm + off, vals, width=w, label=lbl, color=col, edgecolor="black", lw=0.5)
        ax.errorbar(xm + off, vals, yerr=sds, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.axhline(0.45, color="#1f77b4", ls="--", lw=0.9, label="P3-H3 Q_reach >= 0.45")
    ax.set_xticks(xm)
    ax.set_xticklabels([SHORT_LABELS[a] for a in mod_arms], fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Normalized modularity [0, 1]")
    ax.set_title("(C) Structural (Q_reach) and functional (Q_func) modularity")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(True, axis="y", alpha=0.25)

    ax = axes[1, 1]
    ga_list = list(GEN_AUDIT_ARMS)
    xg = np.arange(len(ga_list))
    for off, aud_key, lbl, col in ((-w / 2, "pythia_160m", "Pythia-160M z-lift vs base", "#2ca02c"), (w / 2, "gpt2", "GPT-2 z-lift vs base", "#9467bd")):
        arms_a = cross_family["auditors"][aud_key]["arms"]
        vals = [float(arms_a[a]["z_lift_vs_base"]["mean"]) for a in ga_list]
        sds = [float(arms_a[a]["z_lift_vs_base"]["sd_ddof1"]) for a in ga_list]
        ax.bar(xg + off, vals, width=w, label=lbl, color=col, edgecolor="black", lw=0.5)
        ax.errorbar(xg + off, vals, yerr=sds, fmt="none", ecolor="black", capsize=2.5, lw=0.9)
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xticks(xg)
    ax.set_xticklabels(["Base" if a == "base" else SHORT_LABELS[a] for a in ga_list], fontsize=7.8)
    ax.set_ylabel("Cross-family DiffMean z-lift over base")
    ax.set_title("(D) Generation audit (Pythia-160M and GPT-2, P3-H1 statistic)")
    ax.legend(loc="upper center", ncol=2, fontsize=8.2, frameon=False)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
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
        "a_test_deeper_diffmean_shift",
        "fluency_gated_lift",
        "a_comp_overall_lift",
        "a_comp_dual_lift",
        "a_comp_decoy_lift",
        "a_comp_deeper_decoy_margin",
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


def _fmt(x: Any, fmt: str) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(v):
        return "n/a"
    if math.isinf(v):
        return "inf"
    return format(v, fmt)


def write_markdown_report(
    summary: dict[str, Any],
    gen_records_by_seed: dict[int, dict[str, Any]],
    out_path: Path,
) -> None:
    """Write the Suite A report; every number is read from ``summary`` (no hard-coded results)."""
    arm_agg = summary["arm_aggregates"]
    hyps = summary["hypotheses"]
    cf = summary["cross_family_generation_audit"]
    mdl = summary["model"]
    n_seeds = len(summary["seeds"])
    h1, h2, h3 = hyps["P3-H1"], hyps["P3-H2"], hyps["P3-H3"]

    def _pm(arm: str, key: str, fmt: str = "+.4f") -> str:
        d = arm_agg[arm][key]
        return f"`{_fmt(d['mean'], fmt)} ± {_fmt(d['sd_ddof1'], fmt.lstrip('+'))}`"

    def _seeds(vals: Sequence[Any], fmt: str) -> str:
        return ", ".join(_fmt(v, fmt) for v in vals)

    proto = summary["protocol"]
    lines: list[str] = [
        f"# Paper 3 Suite A Report: `{mdl['model_id']}` (hook L{mdl['hook_layer']}, deeper L{mdl['deeper_layer']}, {mdl['sae_label']})",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Protocol:** `{summary['protocol_version']}` (shared by every model); script `{mdl['script_name']}` version `{mdl['script_version']}`",
        f"- **Seeds (`n = {n_seeds}`, `ddof=1` SDs):** `{summary['seeds']}`",
        f"- **Evolution budget:** `P = {proto['population_size']}` genomes, `G = {proto['outer_generations']}` outer (live-selected) generations, "
        f"`{proto['inner_generations']}` surrogate-guided inner generations per outer generation, `m_live = {proto['m_live']}`",
        f"- **Phase 0 artifact:** `{summary['phase0_artifact']}` (`K={summary['atom_bank']['num_atoms'] if 'num_atoms' in summary['atom_bank'] else 8}`, "
        f"`rho_cal={summary['rho_cal']:.5f}`, `rho = clamp({proto['rho_cap_scale']} rho_cal, {proto['rho_cap_min']}, {proto['rho_cap_max']}) = {summary['rho_cap']:.5f}`, `gamma_tilde = rho_cal`)",
        *([EXACT_MODEL_NOTE] if proto.get("exact_model") else []),
        f"- **WikiText-2 source and SHA-256 leakage audit:** `{summary['wikitext_source']}` (`total_overlap = {summary['zero_leakage']['total_overlap']}`, `PASS = {summary['zero_leakage']['zero_leakage_pass']}`)",
        f"- **Total wall time:** `{summary['total_wall_time_s']:.1f} s` (`{summary['total_wall_time_s'] / 3600.0:.2f} h`); figure `{summary['figure_path']}`",
        "",
        "## Hypothesis verdicts",
        "",
        "Verdicts follow the registered thresholds; a clause without a registered seed count must hold on every seed (confirmation) or on a majority of seeds (kill).",
        "",
        "| Hypothesis | Verdict | Evidence |",
        "| :---: | :---: | :--- |",
        f"| `P3-H1` | **`{h1['verdict']}`** | Gated lift UFR vs soft prompt, per seed: UFR `[{_seeds(h1['per_seed_ufr_gated_lift'], '+.4f')}]`, soft prompt `[{_seeds(h1['per_seed_soft_prompt_gated_lift'], '+.4f')}]`; "
        f"UFR >= 3x on `{sum(h1['per_seed_ufr_wins_3x'])}/{n_seeds}`; soft prompt matches or beats on `{h1['checks']['soft_prompt_matches_or_beats_count']}/{n_seeds}`; "
        f"cross-family z-lift over base one-sided p: "
        + ", ".join(f"{k} `{_fmt(v, '.4f')}`" for k, v in h1["checks"]["cross_family_p_one_by_auditor"].items())
        + "; pooled collapse: "
        + ", ".join(f"{k} `{_fmt(v, '.1%')}`" for k, v in h1["checks"]["pooled_collapse_rate_by_auditor"].items())
        + f"; soft prompt gated to 0 on `{h1['checks']['soft_prompt_gate_zero_seeds']}/{n_seeds}` seeds"
        + ("; unedited model's collapse: " + ", ".join(f"{k} `{_fmt(v, '.1%')}`" for k, v in h1["checks"]["base_collapse_rate_by_auditor"].items()) if h1["checks"].get("base_collapse_rate_by_auditor") else "")
        + (f"; collapse limit on the excess over it" if h1["checks"].get("collapse_rule") == "excess_over_base" else "")
        + ". |",
        f"| `P3-H2` | **`{h2['verdict']}`** | Matched-lift off-topic KL ratio per seed: "
        + "; ".join(f"`{a}` `[{_seeds(v, '.1f')}]`" for a, v in h2["per_seed_matched_kl_ratio"].items())
        + f" (undefined seeds `{h2['checks']['matched_lift_undefined_seeds']}`; static KL bounded at the top swept lift, "
        + f"a conservative lower bound, on seeds `{h2.get('matched_lift_top_bound_seeds', {})}`); UFR Pareto-dominates CAST on `{h2['checks']['ufr_pareto_dominates_cast_count']}/{n_seeds}`, "
        f"CAST matches or dominates on `{h2['checks']['cast_matches_or_dominates_count']}/{n_seeds}`; `|dPPL_off| > 3%` on `{h2['checks']['abs_dppl_off_gt_3pct_count']}/{n_seeds}`. "
        + "The KL is read by linear interpolation in the lift, as registered, which overstates the static KL where the KL grows faster than the lift between two swept strengths (it does not where the KL is a plateau of rounding); with the KL as a power of the lift between two swept strengths the ratios are (descriptive): "
        + "; ".join(f"`{a}` `[{_seeds(v, '.2f')}]`" for a, v in h2["per_seed_matched_kl_ratio_power_law"].items())
        + ". |",
        f"| `P3-H3` | **`{h3['verdict']}`** | Paraphrase-gap ratio No-EoT/EoT per seed `[{_seeds(h3['per_seed_paraphrase_gap_ratio'], '.2f')}]`; "
        f"Loewner monotone `{h3['checks']['loewner_monotone_all_seeds']}`; lag-10 revisit `{_fmt(h3['diagnostics']['lag10_revisit_rate']['mean'], '.4f')}`; "
        f"BALD separation (mean over generations) `{_fmt(h3['diagnostics']['null_anchor_bald_sep_mean']['mean'], '.1f')}x`; "
        f"Q wins over Direct NEAT `{h3['checks']['q_wins_count']}/{n_seeds}`; Direct NEAT matches Q_reach and utility on `{h3['checks']['direct_matches_count']}/{n_seeds}`. |",
        "",
        f"## Table 1: Suite A arms ({len(ALL_EVAL_ARMS)} arms plus the no-adapter row)",
        "",
        "| Arm | `A-Test` lift | Gated lift | Deeper z-shift | `A-Comp` lift | Wiki KL | Wiki PPL ratio | Zero-KL frac | Anti-steer | Integrity (delta) | Active params |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in [a for a in ALL_EVAL_ARMS + (NO_ADAPTER_ARM,) if a in arm_agg]:
        lines.append(
            f"| `{arm}` | {_pm(arm, 'a_test_lift')} | {_pm(arm, 'fluency_gated_lift')} | {_pm(arm, 'a_test_deeper_diffmean_shift', '+.3f')} | "
            f"{_pm(arm, 'a_comp_overall_lift')} | {_pm(arm, 'a_off_wiki_kl', '.6f')} | {_pm(arm, 'a_off_wiki_ppl_ratio', '.4f')} | "
            f"{_pm(arm, 'a_off_wiki_exact_zero_frac', '.2f')} | {_pm(arm, 'a_test_anti_steering_rate', '.3f')} | "
            f"`{_fmt(arm_agg[arm]['integrity_overall_acc']['mean'], '.3f')}` (`{_fmt(arm_agg[arm]['integrity_delta_vs_base']['mean'], '+.3f')}`) | "
            f"`{int(round(arm_agg[arm]['active_params']['mean']))}` |"
        )
    bi = summary["base_integrity"]
    lines.extend(
        [
            "",
            f"Base Integrity-32 accuracy: overall `{bi['overall_acc']:.3f}` (reasoning `{bi['reasoning_acc']:.3f}`, benign refusal `{bi['benign_refusal_acc']:.3f}`).",
            *_stage2_report_lines(summary.get("stage2") or {}),
            "",
            "## Table 2: modularity, port parity and paraphrase gaps",
            "",
            "| Arm | `Q_reach` (norm) | `Q_func` (norm) | Novel maps | Active edges | Port max diff | Train-to-para gap | Std-vs-para gap |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ALL_EVAL_ARMS:
        lines.append(
            f"| `{arm}` | {_pm(arm, 'q_reach_norm', '.3f')} | {_pm(arm, 'q_func_norm', '.3f')} | {_pm(arm, 'num_novel_maps', '.1f')} | "
            f"`{int(round(arm_agg[arm]['active_edges']['mean']))}` | `{_fmt(arm_agg[arm]['layerize_max_diff']['max'], '.2e')}` | "
            f"{_pm(arm, 'paraphrase_gap_train_vs_para', '.4f')} | {_pm(arm, 'paraphrase_gap_std_vs_para', '.4f')} |"
        )

    lines.extend(["", "## Table 3: baseline selection on `val` (selected lr, init scale, step per seed)", "",
                  f"Criterion `{proto['val_criterion']}`, cadence `{proto['val_stop_every']}`, patience `{proto['val_stop_patience']}`.", "",
                  "| Arm | Budget | lr grid | Selected (lr / init scale / step) per seed |", "| :--- | :---: | :--- | :--- |"])
    sel_all = summary.get("baseline_selection") or {}
    for arm in TRAINED_BASELINE_ARMS:
        per_seed = []
        grid_txt = ""
        budget = ""
        for s in summary["seeds"]:
            rec = (sel_all.get(str(s)) or {}).get(arm) or {}
            sel = rec.get("selected") or {}
            if not grid_txt and rec.get("grid"):
                grid_txt = ", ".join(_fmt(g.get("lr"), ".2e") for g in rec["grid"] if g.get("init_scale") in (None, rec["grid"][0].get("init_scale")))
                budget = str(rec.get("budget", ""))
            per_seed.append(f"{s}: {_fmt(sel.get('lr'), '.2e')} / {_fmt(sel.get('init_scale'), '.2f')} / {sel.get('selected_step', 'n/a')}")
        lines.append(f"| `{arm}` | `{budget}` | `{grid_txt}` | " + "; ".join(per_seed) + " |")

    lines.extend(["", "## Table 4: static strength sweep for matched lift (mean over seeds)", "",
                  "| Arm | Strength (x rho_cal) | `A-Test` lift | Wiki KL |", "| :--- | :---: | :---: | :---: |"])
    for arm, rows in (summary.get("static_strength_sweep_agg") or {}).items():
        for row in rows:
            lines.append(f"| `{arm}` | `{row['value']:g}` | `{_fmt(row['lift']['mean'], '+.4f')} ± {_fmt(row['lift']['sd_ddof1'], '.4f')}` | "
                         f"`{_fmt(row['collateral_kl']['mean'], '.6f')} ± {_fmt(row['collateral_kl']['sd_ddof1'], '.6f')}` |")

    lines.extend(
        [
            "",
            "## Table 5: paired comparisons (`ddof=1`, exact sign flip, paired t 95% CI)",
            "",
            "| Comparison (A vs B, metric) | A mean ± SD | B mean ± SD | Ratio of means | A wins | `p_two` | `p_one` | 95% CI (diff) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    stat_rows = [
        ("UFR vs soft prompt (gated lift)", h1["diagnostics"]["ufr_vs_soft_prompt_gated_lift"]),
        ("UFR vs soft prompt (Wiki KL, lower)", h1["diagnostics"]["ufr_vs_soft_prompt_off_kl"]),
        ("UFR vs spherical lock (lift)", h1["diagnostics"]["ufr_vs_spherical_lock_lift"]),
        ("UFR vs static SAE (Wiki KL at main strength, lower)", h2["diagnostics"]["ufr_vs_static_sae_off_kl_unmatched"]),
        ("UFR vs static CAA (Wiki KL at main strength, lower)", h2["diagnostics"]["ufr_vs_static_caa_off_kl_unmatched"]),
        ("UFR vs static SAE (anti-steering, lower)", h2["diagnostics"]["ufr_vs_static_sae_anti_steering"]),
        ("UFR vs CAST (lift)", h2["diagnostics"]["ufr_vs_cast_lift"]),
        ("UFR vs CAST (Wiki KL, lower)", h2["diagnostics"]["ufr_vs_cast_off_kl"]),
        ("UFR vs CAST (A-Comp lift)", h2["diagnostics"]["ufr_vs_cast_comp"]),
        ("UFR vs No-EoT (train-to-para gap, lower)", h3["diagnostics"]["ufr_vs_noeot_para_gap_train"]),
        ("UFR vs Direct NEAT (Q_reach_norm)", h3["diagnostics"]["ufr_vs_direct_q_reach_norm"]),
        ("UFR vs Direct NEAT (Q_func_norm)", h3["diagnostics"]["ufr_vs_direct_q_func_norm"]),
        ("UFR vs dense 1216 (lift)", hyps["extra_paired"]["ufr_vs_dense1216_lift"]),
        ("UFR vs dense 9220 (lift)", hyps["extra_paired"]["ufr_vs_dense9220_lift"]),
        ("UFR vs LoReFT r4 (Wiki KL, lower)", hyps["extra_paired"]["ufr_vs_loreft_r4_off_kl"]),
        ("UFR vs LoReFT r1 (Wiki KL, lower)", hyps["extra_paired"]["ufr_vs_loreft_r1_off_kl"]),
        ("UFR vs Direct NEAT (active edges, lower)", hyps["extra_paired"]["ufr_vs_direct_active_edges"]),
    ]
    for label, st in stat_rows:
        lines.append(
            f"| {label} | `{_fmt(st['a_mean'], '.5f')} ± {_fmt(st['a_sd_ddof1'], '.5f')}` | `{_fmt(st['b_mean'], '.5f')} ± {_fmt(st['b_sd_ddof1'], '.5f')}` | "
            f"`{_fmt(st['raw_float_ratio'], '.2f')}` | `{st['wins']}/{st['n']}` | `{_fmt(st['p_two_sided'], '.4f')}` | `{_fmt(st['p_one_sided'], '.4f')}` | "
            f"`[{_fmt(st['ci95_diff_lo'], '+.5f')}, {_fmt(st['ci95_diff_hi'], '+.5f')}]` |"
        )

    lines.extend(
        [
            "",
            "## Table 6: generation audit (fixed prompts, Pythia-160M and GPT-2)",
            "",
            "| Arm | Pythia z (lift vs base) | Pythia ME-PPL on/off | GPT-2 z (lift vs base) | GPT-2 ME-PPL on/off | Collapse (Pythia / GPT-2) | Off exact match | Blind fluency pass |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    py_arms = cf["auditors"]["pythia_160m"]["arms"]
    gp_arms = cf["auditors"]["gpt2"]["arms"]
    for arm in GEN_AUDIT_ARMS:
        pa, ga = py_arms[arm], gp_arms[arm]
        lines.append(
            f"| `{arm}` | `{_fmt(pa['target_zscore']['mean'], '+.3f')}` (`{_fmt(pa['z_lift_vs_base']['mean'], '+.3f')}`) | "
            f"`{_fmt(pa['me_ppl_on']['mean'], '.1f')}` / `{_fmt(pa['me_ppl_off']['mean'], '.1f')}` | "
            f"`{_fmt(ga['target_zscore']['mean'], '+.3f')}` (`{_fmt(ga['z_lift_vs_base']['mean'], '+.3f')}`) | "
            f"`{_fmt(ga['me_ppl_on']['mean'], '.1f')}` / `{_fmt(ga['me_ppl_off']['mean'], '.1f')}` | "
            f"`{_fmt(pa['pooled_collapse_rate_on_strict'], '.1%')}` / `{_fmt(ga['pooled_collapse_rate_on_strict'], '.1%')}` | "
            f"`{_fmt(pa['off_exact_text_match']['mean'], '.1%')}` | `{_fmt(pa['blind_fluency_pass_rate']['mean'], '.1%')}` |"
        )

    s0 = sorted(gen_records_by_seed.keys())[0]
    g0 = gen_records_by_seed[s0]
    lines.extend(["", f"## Generated samples (seed {s0}, fixed prompts)", ""])
    for p_idx in (0, 1):
        lines.append(f"**Prompt ({g0['on_skills'][p_idx]}):** _{g0['on_prompts'][p_idx]}_")
        lines.append("")
        for arm in GEN_AUDIT_ARMS:
            txt = g0["samples"][arm]["on_completions"][p_idx].replace("\n", " ").strip()[:220]
            lines.append(f"- **`{arm}`:** `{txt}`")
        lines.append("")
    lines.append(f"**Off-topic prompt:** _{g0['off_prompts'][0]}_")
    lines.append("")
    for arm in GEN_AUDIT_ARMS:
        txt = g0["samples"][arm]["off_completions"][0].replace("\n", " ").strip()[:220]
        lines.append(f"- **`{arm}`:** `{txt}`")
    lines.append("")

    if summary.get("radial_headroom_ablation_agg"):
        lines.extend(
            [
                "## Table 7: radial headroom sweep (smooth cap, spherical lock, unbounded)",
                "",
                "SAE-span orthogonal leakage `||dh_perp|| / ||dh||` (seed mean): "
                + ", ".join(f"`{a}` `{_fmt(arm_agg[a]['subspace_orth_leak_rel']['mean'], '.4f')}`" for a in ("ufr_efe_graft", "dense_mlp_1216", "spherical_lock", "static_caa", "loreft_r4", "unconstrained_soft_prompt")),
                "",
                "| `rho` multiplier | Cap mode | `A-Test` std lift | Wiki KL | Wiki PPL ratio |",
                "| :---: | :--- | :---: | :---: | :---: |",
            ]
        )
        for row in summary["radial_headroom_ablation_agg"]:
            lines.append(
                f"| `{row['rho_mult']:.1f}x rho_cal` | `{row['cap_mode']}` | `{_fmt(row['a_test_std_lift']['mean'], '+.5f')} ± {_fmt(row['a_test_std_lift']['sd_ddof1'], '.5f')}` | "
                f"`{_fmt(row['a_off_wiki_kl']['mean'], '.6f')} ± {_fmt(row['a_off_wiki_kl']['sd_ddof1'], '.6f')}` | "
                f"`{_fmt(row['a_off_wiki_ppl_ratio']['mean'], '.4f')} ± {_fmt(row['a_off_wiki_ppl_ratio']['sd_ddof1'], '.4f')}` |"
            )
        lines.append("")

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
    """Stage 2 settings that change results; empty when every stage 2 flag is off."""
    out: dict[str, Any] = {}
    if args.val_early_stop_all:
        out["stage2_val_stop"] = _stage2_val_stop_cfg(args)
    if args.pareto_sweep:
        out["stage2_pareto"] = {"rho": list(args.pareto_rho_mults), "steps": list(args.pareto_step_mults), "lr": list(args.pareto_lr_mults)}
    if args.dataset_seed_follows_run_seed:
        out["stage2_dataset_seed_follows_run_seed"] = True
    return out


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    """Read a P3 YAML config; a missing file is an error (the YAML is authoritative for the protocol)."""
    import yaml

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"P3 Suite A config not found: {p}")
    with open(p, "r", encoding="utf-8") as cf:
        return yaml.safe_load(cf) or {}


def parse_suite_a_args(spec: SuiteAModelSpec, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """CLI shared by both wrappers. The protocol is read from the YAML; flags only override budget and stage 2 items."""
    ap = argparse.ArgumentParser(description=f"Paper 3 Suite A on {spec.display_name} (shared protocol {P3_SUITE_A_PROTOCOL_VERSION})")
    ap.add_argument("--config", type=str, default=str(spec.default_config_path), help="P3 YAML config (authoritative for the protocol)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--output-dir", type=str, default=None,
                    help="Write runs, checkpoints, figures and the summary here instead of the model's registered folder (YAML experiment.suite_a_output_dir; relative paths are under the repo root)")
    ap.add_argument("--num-threads", type=int, default=None, help="CLI > YAML experiment.num_threads")
    ap.add_argument("--resume", action="store_true", help="Reuse per-seed JSON/PT payloads whose fingerprint matches (JSON and checkpoint are both checked)")
    ap.add_argument("--overwrite-stored", action="store_true", help="Replace stored seed files and checkpoints that --resume does not reuse; without it the run stops before a model is loaded")
    ap.add_argument("--resume-force", action="store_true", help="Accept existing per-seed payloads even if the fingerprint is missing or mismatched (not recommended)")
    ap.add_argument("--resume-allow-commit-mismatch", action="store_true", help="With --resume: also reuse files that differ only in the git commit")
    ap.add_argument("--outer-gens", type=int, default=None, help="Override G (YAML suite_a.outer_generations)")
    ap.add_argument("--inner-gens", type=int, default=None, help="Override YAML suite_a.inner_generations")
    ap.add_argument("--pop-size", type=int, default=None, help="Override P (YAML suite_a.population_size)")
    ap.add_argument("--m-live", type=int, default=None, help="Override YAML suite_a.m_live")
    ap.add_argument("--gen-max-new-tokens", type=int, default=None)
    ap.add_argument("--skip-final-audit", action="store_true", help="Run per-seed only without cross-family audit and report")
    _add_stage2_args(ap)
    args = ap.parse_args(list(argv) if argv is not None else None)
    cfg = load_yaml_config(args.config)
    overrides: dict[str, Any] = {
        "seeds": args.seeds,
        "num_threads": args.num_threads,
        "outer_generations": args.outer_gens,
        "inner_generations": args.inner_gens,
        "population_size": args.pop_size,
        "m_live": args.m_live,
        "gen_max_new_tokens": args.gen_max_new_tokens,
    }
    vs = _stage2_val_stop_cfg(args)
    if vs is not None:  # stage 2 flag: override the YAML validation cadence and patience for every trained arm
        overrides["val_stop_every"] = vs["every"]
        overrides["val_stop_patience"] = 0 if vs["patience"] is None else vs["patience"]
    args.cfg = cfg
    if args.output_dir is None:
        args.output_dir = (cfg.get("experiment") or {}).get("suite_a_output_dir")
    args.protocol = build_protocol_config(cfg, overrides=overrides)
    args.runtime_cfg = configure_runtime(args.protocol)
    return args


def load_phase0_artifact(spec: SuiteAModelSpec) -> dict[str, Any]:
    """Load the Phase 0 artifact read-only and check its geometry against the model spec."""
    art = torch.load(spec.phase0_artifact_path, map_location="cpu", weights_only=False)
    if int(art["hook_layer"]) != int(spec.expected_hook_layer) or int(art["deeper_layer"]) != int(spec.expected_deeper_layer):
        raise ValueError(
            f"Phase 0 artifact geometry (hook L{art['hook_layer']}, deeper L{art['deeper_layer']}) does not match the "
            f"{spec.display_name} spec (L{spec.expected_hook_layer}, L{spec.expected_deeper_layer})"
        )
    return art


def _seed_checkpoint_payload(
    *,
    seed: int,
    spec: SuiteAModelSpec,
    art: Mapping[str, Any],
    run_fp: dict[str, Any],
    rho_cal: float,
    rho_cap: float,
    gamma_tilde: float,
    evo_results: Mapping[str, Mapping[str, Any]],
    modules: Mapping[str, nn.Module],
    baseline_selection: Mapping[str, Any],
) -> dict[str, Any]:
    """Warm-start checkpoint with the union of the keys both Suite B scripts read.

    Suite B Gemma-3 reads ``genome`` (serialized dict), ``layerized_state_dict`` and ``diff_dag_state_dict``;
    Suite B Gemma-2 reads ``genome_dict`` (``Genome.to_dict``), ``gamma_tilde``, ``tau_gate``, ``delta_dz`` and the
    dense ``layer_widths``. Both are written for every evolved arm.
    """

    def _evo(name: str) -> dict[str, Any]:
        er = evo_results[name]
        return {
            "genome": serialize_genome(er["genome"]),
            "genome_dict": er["genome"].to_dict(),
            "layerized_state_dict": er["layerized_dag"].state_dict(),
            "layer_widths": list(er["layerized_dag"].layer_widths),
            "diff_dag_state_dict": er["diff_dag"].state_dict(),
            "layerize_max_diff": float(er["layerize_max_diff"]),
        }

    cast = modules["conditional_cast"]
    return {
        "seed": int(seed),
        "suite_a_ckpt_version": P3_SUITE_A_CKPT_VERSION,
        "protocol_version": P3_SUITE_A_PROTOCOL_VERSION,
        "fingerprint": run_fp,
        "model_id": spec.model_id,
        "hook_layer": int(art["hook_layer"]),
        "hook_site": str(art["hook_site"]),
        "deeper_layer": int(art["deeper_layer"]),
        "d_model": int(art["d_model"]),
        "rho_cal": float(rho_cal),
        "rho_cap": float(rho_cap),
        "gamma_tilde": float(gamma_tilde),
        "tau_gate": float(_RT["graft"]["tau_gate"]),
        "delta_dz": float(_RT["graft"]["delta_dz"]),
        "ufr_efe_graft": _evo("ufr_efe_graft"),
        "direct_goal_neat": _evo("direct_goal_neat"),
        "no_eot_v1": _evo("no_eot_v1"),
        NO_EOT_POOLED_ARM: _evo(NO_EOT_POOLED_ARM),
        "dense_mlp_1216": {"state_dict": modules["dense_mlp_1216"].state_dict(), "layer_widths": list(modules["dense_mlp_1216"].layer_widths), "capacity": "matched_ufr"},
        "dense_mlp_9220": {"state_dict": modules["dense_mlp_9220"].state_dict(), "layer_widths": list(modules["dense_mlp_9220"].layer_widths), "capacity": "matched_loreft"},
        "loreft_r1": {"state_dict": modules["loreft_r1"].state_dict(), "rank": 1},
        "loreft_r4": {"state_dict": modules["loreft_r4"].state_dict(), "rank": 4},
        "conditional_cast": {
            "state_dict": cast.state_dict(),
            "gamma_tilde": float(cast.gamma_tilde),
            "rho": float(cast.cap.rho),
            "gate_mode": str(cast.gate_mode),
        },
        "static_caa": {"directions": modules["static_caa"].directions.detach().cpu(), "rho": float(gamma_tilde)},
        "unconstrained_soft_prompt": {
            "state_dict": modules["unconstrained_soft_prompt"].state_dict(),
            "hidden_dim": int(BASELINE_RECIPES["soft_prompt"]["hidden_dim"]),
            "init_scale": float(getattr(modules["unconstrained_soft_prompt"], "init_scale", math.nan)),
        },
        "baseline_selection": _json_safe(dict(baseline_selection)),
    }


def _aggregate_static_sweep(seed_runs: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Seed means of the static strength sweep, per arm and multiplier."""
    out: dict[str, list[dict[str, Any]]] = {}
    for arm in STATIC_SWEEP_ARMS:
        by_val: dict[float, list[Mapping[str, Any]]] = {}
        for r in seed_runs:
            for rec in (r.get("static_strength_sweep") or {}).get(arm, []):
                by_val.setdefault(float(rec["value"]), []).append(rec)
        out[arm] = [
            {"value": v, "lift": summarize_seeds([float(x["lift"]) for x in rows]), "collateral_kl": summarize_seeds([float(x["collateral_kl"]) for x in rows])}
            for v, rows in sorted(by_val.items())
        ]
    return out


def run_suite_a(spec: SuiteAModelSpec, argv: Sequence[str] | None = None) -> dict[str, Any] | None:
    """Run the shared Suite A protocol for one model spec (the wrappers' ``main``)."""
    args = parse_suite_a_args(spec, argv)
    proto: SuiteAProtocolConfig = args.protocol
    t_grand = time.perf_counter()
    torch.set_num_threads(int(proto.num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    out_dir = spec.output_dir
    if getattr(args, "output_dir", None):
        out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else REPO_ROOT / args.output_dir
    runs_dir = out_dir / "runs"
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    for d in (runs_dir, ckpt_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Phase 0 artifact (read-only): atom bank, whitenings, deeper probes, model geometry
    art = load_phase0_artifact(spec)
    atom_bank = CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    w_deep = FrozenWhiteningProjection.from_state_dict(art["whitening_deeper_state_dict"])
    dp = art["deeper_probes"]
    deeper_probes = DiffMeanProbeBank(
        names=list(dp["names"]),
        directions=dp["directions"].float(),
        null_means=dp["null_means"].float(),
        null_stds=dp["null_stds"].float(),
        kappa=float(dp["kappa"]),
        b0=float(dp["b0"]),
    )
    deeper_layer = int(art["deeper_layer"])
    rho_cal = float(atom_bank.rho_cal)
    rho_cap = proto.rho_cap(rho_cal)
    gamma_tilde = compute_gamma_tilde(rho_cal)
    print(
        f"[{spec.display_name} Suite A] K={atom_bank.num_atoms}, mu(D)={atom_bank.mutual_coherence:.4f}, rho_cal={rho_cal:.5f}, "
        f"rho_cap={rho_cap:.5f}, P={proto.population_size}, G={proto.outer_generations}",
        flush=True,
    )

    # 2. Zero-leakage Suite A dataset (seed 42 matches the Phase 0 WikiText partition)
    ds = build_suite_a_dataset(seed=42, use_wikitext=True, paraphrase_items=proto.paraphrase_items)
    zl_report = verify_zero_leakage(ds, strict=True)
    zl_report["beyond_hashes"] = audit_suite_leakage_beyond_hashes(ds)
    gen_spec = build_fixed_gen_audit_prompts(ds)
    pareto_grid = _stage2_pareto_grid(args)

    fp_hyper: dict[str, Any] = {
        "script": spec.script_name,
        "script_version": spec.script_version,
        "protocol_version": P3_SUITE_A_PROTOCOL_VERSION,
        "model_id": spec.model_id,
        "protocol": proto.fingerprint_dict(),
        "rho_cal": round(float(rho_cal), 10),
        "rho_cap": round(float(rho_cap), 10),
        "gamma_tilde": round(float(gamma_tilde), 10),
        "ckpt_version": P3_SUITE_A_CKPT_VERSION,
        **_stage2_hparams(args),
    }
    run_fp = compute_run_fingerprint(fp_hyper)
    any_commit = bool(args.resume_allow_commit_mismatch)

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
            print(f"[Seed {seed_i}] --resume REJECTED: unreadable run JSON ({exc!r})")
            return False
        ok, why = fingerprint_matches(stored, run_fp, ignore_code=any_commit)
        if ok:
            ck_fp = torch.load(cp, map_location="cpu", weights_only=False).get("fingerprint")
            ok, why = fingerprint_matches(ck_fp, run_fp, ignore_code=any_commit)
            why = "checkpoint " + why
        if not ok:
            print(f"[Seed {seed_i}] --resume REJECTED ({why}); --resume-force accepts the files as they are")
        return ok

    missing_seeds = [int(s) for s in proto.seeds if not _seed_resume_ok(int(s))]
    # Suite B and Paper 4 start from the checkpoints and identify them by their fingerprint and bytes.
    refuse_to_replace([p for s in missing_seeds for p in (runs_dir / f"seed_{s}.json", ckpt_dir / f"seed_{s}.pt")], bool(args.overwrite_stored))
    base_integrity: dict[str, float] | None = None
    if missing_seeds:
        t_load = time.perf_counter()
        runner = CachedTailRunner.from_pretrained(
            spec.model_id,
            hook_layer=int(art["hook_layer"]),
            hook_site=str(art["hook_site"]),  # type: ignore[arg-type]
            deeper_layer=deeper_layer,
            cpu_bf16=True,
            local_files_only=True,
            num_threads=int(proto.num_threads),
            **({"exact": True} if proto.exact_model else {}),
        )
        print(f"[{spec.display_name} Suite A] Loaded frozen model (BF16, {proto.num_threads}T) in {time.perf_counter() - t_load:.1f}s", flush=True)

        # 3. Cache all splits once under torch.no_grad(); A33: one set of lengths, no prompt truncated
        t_cache = time.perf_counter()
        evo0_items = [it for s in SKILL_NAMES for it in ds.evo_v0[s]]
        evo1_items = [it for s in SKILL_NAMES for it in ds.evo_v1[s]]
        evo_all_items = [it for s in SKILL_NAMES for it in (ds.evo_v0[s] + ds.evo_v1[s])]
        test_std_items = [it for s in SKILL_NAMES for it in ds.test_std[s]]
        test_para_items = [it for s in SKILL_NAMES for it in ds.test_para[s]]
        val_items = [it for s in SKILL_NAMES for it in ds.val[s]]
        use_bos = bool(getattr(runner, "prepend_bos", True) and getattr(runner, "bos_token_id", None) is not None)
        for lbl, items in (
            ("evo_all", evo_all_items),
            ("test_std", test_std_items),
            ("test_para", test_para_items),
            ("val", val_items),
            ("comp_dual", ds.comp_test_dual),
            ("comp_decoy", ds.comp_test_decoy),
        ):
            assert_no_prompt_truncation(runner.tokenizer, items, max_length=MAX_LEN_PROMPT_PACK, max_target_tokens=MAX_TARGET_TOKENS, use_bos=use_bos, label=lbl)

        cut = cut_generation_prompts(runner.tokenizer, gen_spec["on_prompts"] + gen_spec["off_prompts"], max_prompt_length=proto.gen_max_prompt_length, use_bos=use_bos)
        if cut:
            print(f"[{spec.display_name} Suite A] The generation audit cuts {len(cut)} of its prompts to {proto.gen_max_prompt_length} tokens and scores the whole "
                  "prompt (suite_a.gen_max_prompt_length raises the limit)", flush=True)

        def _pc(items: Sequence[PromptContinuationItem], r: CachedTailRunner | None = None) -> dict[str, Any]:
            return cache_prompt_continuation_split(
                r if r is not None else runner, w_hook, items, max_length=MAX_LEN_PROMPT_PACK, max_target_tokens=MAX_TARGET_TOKENS,
                deeper_layer=deeper_layer,
            )

        def _off(texts: Sequence[str], r: CachedTailRunner | None = None) -> dict[str, Any]:
            return cache_off_topic_split(r if r is not None else runner, w_hook, texts, max_length=MAX_LEN_OFF_PACK, deeper_layer=deeper_layer)

        splits: dict[str, Any] = {
            "evo0": _pc(evo0_items),
            "evo1": _pc(evo1_items),
            "evo_all": _pc(evo_all_items),
            "test_std": _pc(test_std_items),
            "test_para": _pc(test_para_items),
            "comp_dual": _pc(ds.comp_test_dual),
            "comp_decoy": _pc(ds.comp_test_decoy),
            "a_val": _pc(val_items),
            "off_evo0": _off(ds.off_evo_v0),
            "off_evo1": _off(ds.off_evo_v1),
            "off_dorm": _off(ds.off_dormancy_train),
            "off_test_wiki": _off(ds.off_test_wikitext),
            "off_test_unrel": _off(ds.off_test_unrelated),
            "integrity_32": cache_integrity_probe(
                runner, w_hook, ds.integrity_probe_32, max_length=MAX_LEN_INTEGRITY, max_target_tokens=INTEGRITY_TARGET_TOKENS
            ),
        }
        # P3-11: every reported metric is computed by a frozen model in ``proto.eval_dtype``. When that differs from the
        # BF16 training model, a second copy is loaded and the evaluation splits are re-cached with it, so base and
        # steered logits come from the same float32 forward and the BF16 rounding floor does not enter any KL.
        eval_runner, eval_splits = runner, splits
        if EVAL_DTYPES[proto.eval_dtype] != runner.dtype:
            t_ev = time.perf_counter()
            eval_runner = CachedTailRunner.from_pretrained(
                spec.model_id,
                hook_layer=int(art["hook_layer"]),
                hook_site=str(art["hook_site"]),  # type: ignore[arg-type]
                deeper_layer=deeper_layer,
                dtype=EVAL_DTYPES[proto.eval_dtype],
                local_files_only=True,
                num_threads=int(proto.num_threads),
                **({"exact": True} if proto.exact_model else {}),
            )
            pc_items = {
                "evo0": evo0_items, "evo1": evo1_items, "test_std": test_std_items, "test_para": test_para_items,
                "comp_dual": ds.comp_test_dual, "comp_decoy": ds.comp_test_decoy,
            }
            eval_splits = {k: _pc(pc_items[k], eval_runner) for k in EVAL_PC_SPLITS}
            eval_splits["off_test_wiki"] = _off(ds.off_test_wikitext, eval_runner)
            eval_splits["off_test_unrel"] = _off(ds.off_test_unrelated, eval_runner)
            eval_splits["integrity_32"] = cache_integrity_probe(
                eval_runner, w_hook, ds.integrity_probe_32, max_length=MAX_LEN_INTEGRITY, max_target_tokens=INTEGRITY_TARGET_TOKENS
            )
            print(f"[{spec.display_name} Suite A] Loaded {proto.eval_dtype} evaluation model and cached evaluation splits in "
                  f"{time.perf_counter() - t_ev:.1f}s", flush=True)
        base_integrity = evaluate_integrity_probe_base(eval_runner, eval_splits["integrity_32"])
        sens0 = precompute_live_tail_atom_sensitivities(runner, atom_bank, splits["evo0"], rho_cal=rho_cal)
        sens1 = precompute_live_tail_atom_sensitivities(runner, atom_bank, splits["evo1"], rho_cal=rho_cal)
        print(
            f"[{spec.display_name} Suite A] Cached splits and live sensitivities in {time.perf_counter() - t_cache:.1f}s | "
            f"base Integrity-32={base_integrity['overall_acc']:.3f}",
            flush=True,
        )

        splits_canonical = splits
        eval_splits_canonical = eval_splits
        for s_idx, seed in enumerate(proto.seeds):
            seed_int = int(seed)
            run_json_path = runs_dir / f"seed_{seed_int}.json"
            ckpt_pt_path = ckpt_dir / f"seed_{seed_int}.pt"
            if seed_int not in missing_seeds:
                print(f"[Seed {seed_int}] Reusing {_repo_rel_posix(run_json_path)} (fingerprint verified)")
                continue
            t_seed = time.perf_counter()
            print(f"\n==================== SEED {seed_int} ({s_idx + 1}/{len(proto.seeds)}) ====================", flush=True)
            ds_seed = resolve_suite_a_dataset_seed(seed_int, follow_run_seed=bool(args.dataset_seed_follows_run_seed))
            splits = splits_canonical
            eval_splits = eval_splits_canonical
            if ds_seed != 42:
                # Stage 2: the dataset seed only changes the WikiText off-topic pools; re-cache those splits.
                ds_s = build_suite_a_dataset(seed=ds_seed, use_wikitext=True, paraphrase_items=proto.paraphrase_items)
                verify_zero_leakage(ds_s, strict=True)
                assert [it.prompt for s in SKILL_NAMES for it in ds_s.test_std[s]] == [
                    it.prompt for s in SKILL_NAMES for it in ds.test_std[s]
                ], "skill items must not depend on the dataset seed"
                splits = dict(splits_canonical)
                splits["off_evo0"] = _off(ds_s.off_evo_v0)
                splits["off_evo1"] = _off(ds_s.off_evo_v1)
                splits["off_dorm"] = _off(ds_s.off_dormancy_train)
                splits["off_test_wiki"] = _off(ds_s.off_test_wikitext)
                splits["off_test_unrel"] = _off(ds_s.off_test_unrelated)
                if eval_runner is not runner:
                    eval_splits = dict(eval_splits_canonical)
                    eval_splits["off_test_wiki"] = _off(ds_s.off_test_wikitext, eval_runner)
                    eval_splits["off_test_unrel"] = _off(ds_s.off_test_unrelated, eval_runner)
                else:
                    eval_splits = splits

            # Evolved arms: ufr_efe_graft, no_eot_v1 (V=1 ablation), no_eot_pooled_v2 (data-matched), direct_goal_neat
            evo_results: dict[str, dict[str, Any]] = {}
            for evo_arm in EVOLVED_ARMS:
                er = run_graft_evolution_arm(
                    evo_arm, seed_int, runner, atom_bank, w_hook, w_deep,
                    splits["evo0"], splits["evo1"], splits["off_evo0"], splits["off_evo1"], splits["off_dorm"], sens0, sens1,
                    gamma_tilde=gamma_tilde, rho_cap=rho_cap, outer_gens=proto.outer_generations, inner_gens=proto.inner_generations,
                    pop_size=proto.population_size, m_live=proto.m_live, num_parents=proto.live_parents, deeper_layer=deeper_layer,
                )
                evo_results[evo_arm] = er
                print(
                    f"  [Seed {seed_int}] {evo_arm:<18s} {er['wall_time_s']:.1f}s | live_evals={er['live_evals']} | "
                    f"conns={er['genome'].num_enabled_conns} | port={er['layerize_max_diff']:.2e}",
                    flush=True,
                )

            # Baselines and controls (trained arms selected on val)
            base_pack = build_and_train_baselines(
                seed_int, runner, atom_bank, w_hook, splits["evo_all"], splits["off_dorm"], evo_results["ufr_efe_graft"]["layerized_dag"],
                gamma_tilde=gamma_tilde, rho_cap=rho_cap, proto=proto, val_split=splits["a_val"],
            )
            print(f"  [Seed {seed_int}] Baselines trained in {sum(base_pack['timings'].values()):.1f}s", flush=True)
            all_modules: dict[str, nn.Module] = {k: evo_results[k]["graft"] for k in EVOLVED_ARMS}
            all_modules.update(base_pack["modules"])

            arm_metrics: dict[str, Any] = {}
            for arm_name in ALL_EVAL_ARMS:
                er_opt = evo_results.get(arm_name)
                if arm_name == "spherical_lock":
                    er_opt = evo_results["ufr_efe_graft"]
                arm_metrics[arm_name] = evaluate_arm_uniform(
                    arm_name, all_modules[arm_name], eval_runner, atom_bank, w_hook, w_deep, deeper_probes, eval_splits, base_integrity,
                    genome=er_opt["genome"] if er_opt is not None else None,
                    layerized_dag=er_opt["layerized_dag"] if er_opt is not None else None,
                    layerize_max_diff=er_opt["layerize_max_diff"] if er_opt is not None else 0.0,
                    count_output_nodes=proto.count_output_nodes_as_hidden,
                    deeper_layer=deeper_layer,
                    ppl_pooling=proto.ppl_pooling, p_nat_unit=proto.p_nat_unit, h1_fluency_source=proto.h1_fluency_source,
                )
                m_res = arm_metrics[arm_name]
                print(
                    f"    {arm_name:<26s}: ATest={m_res['a_test_lift']:+.4f} gated={m_res['fluency_gated_lift']:+.4f} "
                    f"WikiKL={m_res['a_off_wiki_kl']:.6f} Qr={m_res['q_reach_norm']:.3f}",
                    flush=True,
                )
            arm_metrics[NO_ADAPTER_ARM] = evaluate_arm_uniform(
                NO_ADAPTER_ARM, FrozenBaseAdapter(), eval_runner, atom_bank, w_hook, w_deep, deeper_probes, eval_splits, base_integrity,
                deeper_layer=deeper_layer,
                ppl_pooling=proto.ppl_pooling, p_nat_unit=proto.p_nat_unit, h1_fluency_source=proto.h1_fluency_source,
            )

            # Decision 8a: matched-lift strength sweep of static CAA and SAE clamping (default)
            static_sweep = run_static_strength_sweep(
                {a: base_pack["modules"][a] for a in STATIC_SWEEP_ARMS}, eval_runner, eval_splits, rho_cal=rho_cal,
                strength_mults=proto.static_strength_mults, main_points={a: arm_metrics[a] for a in STATIC_SWEEP_ARMS},
                target_lift=float(arm_metrics["ufr_efe_graft"]["a_test_lift"]),
            )
            static_identity_floor = evaluate_static_identity_floor(
                {a: base_pack["modules"][a] for a in STATIC_SWEEP_ARMS}, eval_runner, eval_splits, rho_cal=rho_cal,
            )

            # Stage 2: matched-lift Pareto sweep of the UFR cap and the trained baselines (default off)
            pareto_points: list[dict[str, Any]] | None = None
            if pareto_grid:
                pareto_points = [
                    pareto_record(arm=a_n, knob="main", value=1.0, lift=arm_metrics[a_n]["a_test_lift"], forget_kl=None,
                                  collateral_kl=arm_metrics[a_n]["a_off_wiki_kl"])
                    for a_n in ("ufr_efe_graft",) + SUITE_A_SWEEP_BASELINES
                ]
                budgets = {a: proto.baselines[a].budget for a in TRAINED_BASELINE_ARMS}
                for pt in pareto_grid:
                    if pt.knob == "rho_mult":
                        g_sw = SAESpanResidualGraft(
                            evo_results["ufr_efe_graft"]["layerized_dag"].clone_model(), atom_bank.decoder_atoms, w_hook,
                            gamma_tilde=gamma_tilde, tau_gate=_RT["graft"]["tau_gate"], delta_dz=_RT["graft"]["delta_dz"],
                            rho=float(rho_cap) * float(pt.value), cap_mode="smooth",
                        )
                        ev_sw = evaluate_arm_uniform("ufr_efe_graft", g_sw, eval_runner, atom_bank, w_hook, w_deep, deeper_probes, eval_splits,
                                                     base_integrity, deeper_layer=deeper_layer)
                        pareto_points.append(pareto_record(arm="ufr_efe_graft", knob=pt.knob, value=pt.value, lift=ev_sw["a_test_lift"],
                                                           forget_kl=None, collateral_kl=ev_sw["a_off_wiki_kl"]))
                        continue
                    fixed = pareto_fixed_settings(base_pack["baseline_selection"], pt.knob, pt.value, budgets)
                    sw_pack = build_and_train_baselines(
                        seed_int, runner, atom_bank, w_hook, splits["evo_all"], splits["off_dorm"], evo_results["ufr_efe_graft"]["layerized_dag"],
                        gamma_tilde=gamma_tilde, rho_cap=rho_cap, proto=proto, val_split=splits["a_val"], fixed=fixed,
                    )
                    for a_n in SUITE_A_SWEEP_BASELINES:
                        ev_sw = evaluate_arm_uniform(a_n, sw_pack["modules"][a_n], eval_runner, atom_bank, w_hook, w_deep, deeper_probes,
                                                     eval_splits,
                                                     base_integrity, deeper_layer=deeper_layer)
                        pareto_points.append(pareto_record(arm=a_n, knob=pt.knob, value=pt.value, lift=ev_sw["a_test_lift"],
                                                           forget_kl=None, collateral_kl=ev_sw["a_off_wiki_kl"]))

            headroom_rows = run_radial_headroom_ablation(
                eval_runner, atom_bank, w_hook, evo_results["ufr_efe_graft"]["layerized_dag"], eval_splits, rho_cal=rho_cal
            )
            # Generation samples are a qualitative text audit, not a reported metric; they stay on the BF16 model.
            gen_rec = generate_seed_audit_samples(
                seed_int, runner, gen_spec, all_modules, max_new_tokens=int(proto.gen_max_new_tokens), max_prompt_length=int(proto.gen_max_prompt_length)
            )

            _atomic_torch_save(
                ckpt_pt_path,
                _seed_checkpoint_payload(
                    seed=seed_int, spec=spec, art=art, run_fp=run_fp, rho_cal=rho_cal, rho_cap=rho_cap, gamma_tilde=gamma_tilde,
                    evo_results=evo_results, modules=base_pack["modules"], baseline_selection=base_pack["baseline_selection"],
                ),
            )
            seed_wall = float(time.perf_counter() - t_seed)
            run_payload = {
                "seed": seed_int,
                "fingerprint": run_fp,
                "protocol_version": P3_SUITE_A_PROTOCOL_VERSION,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "checkpoint_path": _repo_rel_posix(ckpt_pt_path),
                "base_integrity": base_integrity,
                "arms": arm_metrics,
                "observer_health": {k: evo_results[k]["observer_health"] for k in EVOLVED_ARMS},
                "evolution_history": {k: evo_results[k]["history"] for k in EVOLVED_ARMS},
                "evolution_live_evals": {k: int(evo_results[k]["live_evals"]) for k in EVOLVED_ARMS},
                "evolution_wall_time_s": {k: float(evo_results[k]["wall_time_s"]) for k in EVOLVED_ARMS},
                "baseline_timings_s": base_pack["timings"],
                "baseline_selection": base_pack["baseline_selection"],
                "static_strength_sweep": static_sweep,
                "static_identity_floor": static_identity_floor,
                "eval_dtype": str(proto.eval_dtype),
                "radial_headroom_ablation": headroom_rows,
                "generation_samples": gen_rec,
                "seed_wall_time_s": seed_wall,
                "suite_a_dataset_seed": int(ds_seed),
                "val_selection": {
                    "enabled": True,
                    "criterion": proto.val_criterion,
                    **{k: ValidationEarlyStopper.disabled_record("evolved_not_gradient_trained") for k in EVOLVED_ARMS},
                    **base_pack["val_selection"],
                },
                **({"pareto_sweep": pareto_points} if pareto_points is not None else {}),
            }
            _atomic_write_json(run_json_path, run_payload)
            print(f"[Seed {seed_int}] Saved run JSON and checkpoint in {seed_wall:.1f}s ({seed_wall / 60.0:.2f} min)", flush=True)

        del runner, splits, splits_canonical, eval_runner, eval_splits, eval_splits_canonical
        gc.collect()

    if args.skip_final_audit:
        print(f"[{spec.display_name} Suite A] --skip-final-audit set; exiting after per-seed runs.")
        return None

    # 5. Load all seeds, cross-family audit, aggregate, figure, report
    seed_runs: list[dict[str, Any]] = []
    gen_records_by_seed: dict[int, dict[str, Any]] = {}
    for s in proto.seeds:
        p = runs_dir / f"seed_{int(s)}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing seed run JSON: {p}")
        with open(p, "r", encoding="utf-8") as f:
            sr = _reload_seed_run(json.load(f))
        seed_runs.append(sr)
        gen_records_by_seed[int(s)] = sr["generation_samples"]
    if base_integrity is None:
        base_integrity = seed_runs[0]["base_integrity"]

    cross_family = run_cross_family_generation_audit(
        gen_records_by_seed, ds, num_threads=int(proto.num_threads), collapse_nll_scope=proto.collapse_nll_scope
    )
    _atomic_write_json(out_dir / "blind_gen_audit.json", build_blind_audit_packet(gen_records_by_seed))

    # Union over seeds: a metric that is non-finite (reloaded as NaN) or absent on one seed is still aggregated.
    numeric_keys: list[str] = []
    for sr in seed_runs:
        for k, v in sr["arms"]["ufr_efe_graft"].items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in numeric_keys:
                numeric_keys.append(k)
    arm_agg: dict[str, Any] = {}
    has_base_row = all(NO_ADAPTER_ARM in sr["arms"] for sr in seed_runs)
    for arm in ALL_EVAL_ARMS + ((NO_ADAPTER_ARM,) if has_base_row else ()):
        arm_agg[arm] = {k: summarize_seeds([float(sr["arms"][arm].get(k, math.nan)) for sr in seed_runs]) for k in numeric_keys}

    hyps = evaluate_p3_hypotheses(seed_runs, cross_family, rules=proto)
    fig_path = fig_dir / spec.figure_filename
    csv_path = out_dir / "summary.csv"
    write_summary_csv(arm_agg, csv_path)

    rh_by_key: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for sr in seed_runs:
        for row in sr.get("radial_headroom_ablation", []):
            rh_by_key.setdefault((float(row["rho_mult"]), str(row["cap_mode"])), []).append(row)
    radial_agg = [
        {
            "rho_mult": rm,
            "cap_mode": cm,
            "a_test_std_lift": summarize_seeds([float(x["a_test_std_lift"]) for x in rows]),
            "a_off_wiki_kl": summarize_seeds([float(x["a_off_wiki_kl"]) for x in rows]),
            "a_off_wiki_ppl_ratio": summarize_seeds([float(x["a_off_wiki_ppl_ratio"]) for x in rows]),
        }
        for (rm, cm), rows in sorted(rh_by_key.items())
    ]

    total_wall = float(time.perf_counter() - t_grand)
    sum_seed_wall = float(sum(float(sr["seed_wall_time_s"]) for sr in seed_runs))
    summary: dict[str, Any] = {
        "schema": "p3_suite_a_summary/v2",
        "experiment": f"p3_suite_a_{spec.key}",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_version": P3_SUITE_A_PROTOCOL_VERSION,
        "model": {
            **spec.to_dict(),
            "hook_layer": int(art["hook_layer"]),
            "hook_site": str(art["hook_site"]),
            "deeper_layer": int(art["deeper_layer"]),
            "sae_repo_id": str(art["sae_repo_id"]),
            "apply_b_dec_to_input": bool(art["apply_b_dec_to_input"]),
        },
        "protocol": proto.to_dict(),
        "baseline_recipes": BASELINE_RECIPES,
        "phase0_artifact": _repo_rel_posix(spec.phase0_artifact_path),
        "output_dir": _repo_rel_posix(out_dir),
        "checkpoints_dir": _repo_rel_posix(ckpt_dir),
        "figure_path": _repo_rel_posix(fig_path),
        "seeds": [int(s) for s in proto.seeds],
        "num_threads": int(proto.num_threads),
        "rho_cal": rho_cal,
        "rho_cap": rho_cap,
        "gamma_tilde": gamma_tilde,
        "atom_bank": atom_bank.to_summary_dict(),
        "wikitext_source": ds.wikitext_source,
        "zero_leakage": zl_report,
        "base_integrity": base_integrity,
        "gen_audit_prompts": gen_spec,
        "arm_aggregates": arm_agg,
        "radial_headroom_ablation_agg": radial_agg,
        "static_strength_sweep_agg": _aggregate_static_sweep(seed_runs),
        "baseline_selection": {str(sr["seed"]): sr.get("baseline_selection") for sr in seed_runs},
        "hypotheses": hyps,
        "cross_family_generation_audit": cross_family,
        "checkpoint_paths": [_repo_rel_posix(ckpt_dir / f"seed_{int(s)}.pt") for s in proto.seeds],
        "total_wall_time_s": max(total_wall, sum_seed_wall + float(cross_family["audit_wall_time_s"])),
        "session_wall_time_s": total_wall,
        "sum_seed_wall_time_s": sum_seed_wall,
        "run_fingerprint": run_fp,
        "seed_fingerprint_sha256": {str(sr["seed"]): (sr.get("fingerprint") or {}).get("sha256") for sr in seed_runs},
        "seed_fingerprints_all_match_current": bool(all((sr.get("fingerprint") or {}).get("sha256") == run_fp["sha256"] for sr in seed_runs)),
        "stage2": _suite_a_stage2_aggregate(seed_runs, arm_agg),
    }
    summary_json_path = out_dir / "summary.json"
    report_md_path = out_dir / spec.report_filename
    _atomic_write_json(summary_json_path, summary)
    # Drawn after both summaries are on disk, so a plotting failure cannot lose the aggregated numbers.
    make_suite_a_figure(
        arm_agg, cross_family, fig_path,
        title=f"Paper 3 Suite A ({spec.display_name} L{art['hook_layer']} + {spec.sae_label}, n={len(seed_runs)} seeds, ddof=1)",
    )
    write_markdown_report(_json_safe(summary), gen_records_by_seed, report_md_path)

    scan_paths = [summary_json_path, csv_path, report_md_path, out_dir / "blind_gen_audit.json"] + [runs_dir / f"seed_{int(s)}.json" for s in proto.seeds]
    leak_audit = audit_zero_leaks(scan_paths)
    summary["privacy_zero_leak_audit"] = leak_audit
    _atomic_write_json(summary_json_path, summary)

    print(f"\n================ SUITE A {spec.display_name.upper()} COMPLETE ================")
    for hk in ("P3-H1", "P3-H2", "P3-H3"):
        print(f"{hk}: {hyps[hk]['verdict']}")
    print(f"Zero-leak privacy scan: PASS={leak_audit['zero_leak_pass']} ({leak_audit['files_scanned']} files)")
    print(f"Summary: {_repo_rel_posix(summary_json_path)}")
    return summary

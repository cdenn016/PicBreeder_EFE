"""Phase 2 (Track 2 — Table 2 / Hypothesis H1): Epistemic Observer & Anisotropy Ablation.

Benchmarks ALL 5 epistemic observer regimes across 5 matched seeds
``[42, 137, 256, 512, 1024]`` x 150 generations (``pop=48, M_par=12``,
7,200 evals/run; 180,000 total evals across 25 runs) on the frozen Tier-1
``google/gemma-3-1b-pt`` (L17, Trunc 18L, BF16, KV-cached V=2 EoT +
Tail-Continuation Top-16 exact bandpass NLL) + ``google/gemma-scope-2-1b-pt``
(16k JumpReLU, ``apply_b_dec_to_input=False``) teacher and strictly disjoint
Track-2 ``ConceptDAG`` substrate:

1. ``full_frozen_batchbald`` — Frozen-Whitened Multi-Scale RFF-BLR + Sequential Woodbury BatchBALD/DPP
2. ``raw_unwhitened_rff``    — RawUnwhitenedRffObserver (no whitening; raw L2-normalized residuals)
3. ``online_whitened_rff``   — OnlineWhitenedRffObserver (periodic PCA/shrinkage refit every 15 gens without transporting Lambda_t)
4. ``whitened_asal_knn``     — WhitenedAsalKnnObserver (frozen-whitened k=5 cosine k-NN novelty)
5. ``llm_as_judge``          — LlmAsJudgeObserver (VLM-Picbreeder / QDAIF analog via frozen teacher log-prob rubric)

Strict Engineering & Scientific Guards:
- Dual-CCD CPU pinning (6 physical cores: OMP/MKL/OPENBLAS=6, torch threads=6, interop=1, cpu_bf16=True, USE_TF=0).
- Reuses verified read-only ``whitening_and_concepts.pt`` artifact from Phase 0.
- Strictly screens ``AtomicLexicon.default()`` disjoint from target SAE trigger lemmas (asserts ``verify_disjoint() == True``).
- Resumable atomic per-(regime, seed) JSON checkpoints under ``outputs/paper2/phase2_observer/runs/`` (``--resume``).
- Zero privacy/machine-path leaks verified across all JSON, CSV, and Markdown artifacts.
"""

from __future__ import annotations

import os

# Mandatory CPU thread pinning & TF suppression BEFORE importing torch/numpy/transformers
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import argparse
import csv
import gc
import hashlib
import inspect
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.observer.base import ObserverScores
from efe_picbreeder.observer.semantic_efe import zscore_1d

from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    compare_archives_at_equal_size,
    compute_diversity_suite,
    effective_rank,
    equal_size_markdown,
    koleo_entropy,
    lag_revisit_rate,
    paired_seed_stats,
    rbf_gram_effective_rank,
    semantic_entropy_details,
    summarize_seeds,
    vendi_score,
)
from llm_efe_picbreeder.diagnostics.run_records import (
    code_line,
    code_record,
    group_by_code,
    load_archive_vectors,
    save_archive_vectors,
)
from llm_efe_picbreeder.engine.cascading_exaptation import (
    FrozenTeacherEoTAdapter,
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2RunResult,
    Track2SubstrateHooks,
)
from llm_efe_picbreeder.observer.baselines import (
    LlmAsJudgeObserver,
    OnlineWhitenedRffObserver,
    RawUnwhitenedRffObserver,
    WhitenedAsalKnnObserver,
)
from llm_efe_picbreeder.observer.rff_blr_batch import (
    BatchSelectionResult,
    WhitenedBatchRffBlrObserver,
)
from llm_efe_picbreeder.substrates.track2_concept_dag import (
    AtomicLexicon,
    ConceptDAG,
    ConceptDAGConfig,
    ConceptInnovationTracker,
    ConceptSpeciator,
    DeterministicRealizer,
    ScreenedLexicon,
    collect_trigger_tokens_from_bank,
    create_initial_dag,
    mutate_dag,
    reproduce_population,
    screen_lexicon_against_targets,
    validate_dag_invariants,
)
from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    DiffMeanProbeBank,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_rkhs_eot_variance,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder, encoder_options
from llm_efe_picbreeder.teacher.pure_sae import load_gemma_scope2_sae
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PKG_ROOT / "configs" / "phase2_observer_ablation.yaml"

REGIME_ORDER: tuple[str, ...] = (
    "full_frozen_batchbald",
    "raw_unwhitened_rff",
    "online_whitened_rff",
    "whitened_asal_knn",
    "llm_as_judge",
)

REGIME_LABELS: dict[str, str] = {
    "full_frozen_batchbald": "Full Frozen BatchBALD",
    "raw_unwhitened_rff": "Raw Unwhitened RFF",
    "online_whitened_rff": "Online-Whitened RFF",
    "whitened_asal_knn": "Whitened ASAL k-NN",
    "llm_as_judge": "LLM-as-Judge (Rubric)",
}

REGIME_SHORT: dict[str, str] = {
    "full_frozen_batchbald": "Frozen\nBatchBALD",
    "raw_unwhitened_rff": "Raw\nUnwhitened",
    "online_whitened_rff": "Online\nWhitened",
    "whitened_asal_knn": "ASAL\nk-NN",
    "llm_as_judge": "LLM\nJudge",
}

# Colorblind-safe Okabe-Ito palette
REGIME_COLORS: dict[str, str] = {
    "full_frozen_batchbald": "#0072B2",  # Blue (primary)
    "raw_unwhitened_rff": "#D55E00",     # Vermillion
    "online_whitened_rff": "#E69F00",    # Orange/Amber
    "whitened_asal_knn": "#009E73",      # Bluish Green
    "llm_as_judge": "#CC79A7",           # Reddish Purple
}

# Direction of improvement for every Table 2 metric (True = higher is better, False = lower is better)
METRIC_SPECS: list[tuple[str, str, bool, int]] = [
    ("archive_cov_erank", "Whitened Archive eRank", True, 2),
    ("archive_rbf_gram_erank", "RBF Gram eRank", True, 2),
    ("archive_vendi_score", "Vendi Score (q=1)", True, 2),
    ("archive_koleo_entropy", "KoLeo Entropy", True, 4),
    ("archive_semantic_entropy", "Semantic Entropy", True, 4),
    ("lag10_revisit_rate", "Lag-10 Revisit Rate", False, 5),
    ("mean_v_eot", "Mean EoT Jitter V_EoT", False, 5),
    ("occupied_valid_niches", "Occupied Valid Niches", True, 2),
    ("max_u_detail_eot", "Max u_detail_EoT", True, 4),
    ("top8_mean_u_detail_eot", "Top-8 Mean u_detail_EoT", True, 4),
    ("final_mean_dag_nodes", "Final Mean DAG Nodes", True, 2),
    ("final_mean_dag_depth", "Final Mean DAG Depth", True, 2),
    ("wall_time_s", "Wall Time / Run (s)", False, 1),
]

COMPANION_METRIC_SPECS: list[tuple[str, str, bool, int]] = [
    ("winner_cov_erank", "Winner History eRank", True, 2),
    ("winner_rbf_gram_erank", "Winner RBF Gram eRank", True, 2),
    ("winner_vendi_score", "Winner Vendi Score (q=1)", True, 2),
    ("winner_koleo_entropy", "Winner KoLeo Entropy", True, 4),
    ("winner_semantic_entropy", "Winner Semantic Entropy", True, 4),
    ("archive_mean_v_eot", "Archive Elites V_EoT", False, 5),
    ("pop_mean_v_eot", "Pop Mean V_EoT", False, 5),
    ("archive_mean_dag_nodes", "Archive Mean DAG Nodes", True, 2),
    ("archive_mean_dag_depth", "Archive Mean DAG Depth", True, 2),
    ("total_niche_elites", "Total Niche Elites", True, 1),
    ("mean_pairwise_cos_selected", "Mean Selected Pairwise Cos", False, 4),
]

def _get_banned_leak_tokens() -> tuple[str, ...]:
    """Build machine-specific & absolute-path leak patterns dynamically without literal PII."""
    home_name = Path.home().name.strip().lower()
    tokens = [
        "file:" + "///",
        "c:\\" + "users",
        "c:/" + "users",
        "c:\\" + "anaconda",
        "c:/" + "anaconda",
        "\\users\\",
    ]
    if home_name and len(home_name) >= 3:
        tokens.append(home_name)
    return tuple(dict.fromkeys(tokens))


def _repo_rel_posix(path: Path) -> str:
    """Return strictly repo-relative POSIX path (zero machine/user path leaks)."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.name


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _assert_zero_path_leaks(out_dir: Path) -> dict[str, Any]:
    """Scan all generated JSON, CSV, and MD outputs for privacy or absolute-path leaks."""
    scanned = 0
    hits: list[dict[str, str]] = []
    banned_tokens = _get_banned_leak_tokens()
    for ext in ("*.json", "*.csv", "*.md"):
        for p in sorted(out_dir.rglob(ext)):
            scanned += 1
            text_low = p.read_text(encoding="utf-8", errors="ignore").lower()
            for tok in banned_tokens:
                if tok in text_low:
                    hits.append({"file": _repo_rel_posix(p), "token": tok})
    if hits:
        raise RuntimeError(f"Privacy/path leak detected in outputs: {hits}")
    return {"passed": True, "files_scanned": scanned, "leak_hits": 0}


# ---------------------------------------------------------------------------
# Artifact Loading & Teacher Setup (Read-Only Reuse of Verified Phase-0 Artifact)
# ---------------------------------------------------------------------------


def load_frozen_whitening_and_bank(
    artifact_path: Path,
) -> tuple[FrozenWhiteningProjection, CuratedConceptBank, dict[str, Any]]:
    """Reconstruct frozen whitening + curated concept bank strictly read-only from Phase-0 artifact."""
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Verified Tier-1 artifact not found at {_repo_rel_posix(artifact_path)}."
        )
    ckpt = torch.load(artifact_path, map_location="cpu", weights_only=False)
    whitening = FrozenWhiteningProjection.from_state_dict(ckpt["whitening_state_dict"])
    cb = ckpt["concept_bank"]
    npb_raw = cb.get("neg_diffmean_probes")
    neg_probes: DiffMeanProbeBank | None = None
    if npb_raw is not None:
        neg_probes = DiffMeanProbeBank(
            names=tuple(str(n) for n in npb_raw["names"]),
            directions=npb_raw["directions"].detach().cpu().float(),
            null_means=npb_raw["null_means"].detach().cpu().float(),
            null_stds=npb_raw["null_stds"].detach().cpu().float(),
            kappa=float(npb_raw["kappa"]),
            b0=float(npb_raw["b0"]),
        )
    concept_bank = CuratedConceptBank(
        pos_sae_indices=cb["pos_sae_indices"].detach().cpu().long(),
        pos_scales=cb["pos_scales"].detach().cpu().float(),
        pos_frequencies=cb["pos_frequencies"].detach().cpu().float(),
        pos_top_tokens=[list(toks) for toks in cb["pos_top_tokens"]],
        neg_sae_indices=cb["neg_sae_indices"].detach().cpu().long(),
        neg_scales=cb["neg_scales"].detach().cpu().float(),
        pos_diffmean_probes=None,
        neg_diffmean_probes=neg_probes,
        stage_stats=dict(cb.get("stage_stats", {})),
    )
    meta = {
        "tier_name": str(ckpt.get("tier_name", "")),
        "model_id": str(ckpt.get("model_id", "")),
        "hook_layer": int(ckpt["hook_layer"]),
        "hook_site": str(ckpt["hook_site"]),
        "num_layers": int(ckpt["num_layers"]),
        "d_model": int(ckpt["d_model"]),
        "d_sae": int(ckpt["d_sae"]),
        "sae_kind": str(ckpt["sae_kind"]),
        "apply_b_dec_to_input": bool(ckpt["apply_b_dec_to_input"]),
        "center_input_mean": bool(ckpt["center_input_mean"]),
        "artifact_seed": int(ckpt.get("seed", 42)),
        "d_white": int(whitening.d_out),
        "r_rogue": int(whitening.r_rogue),
        "eta_shrinkage": float(whitening.eta_shrinkage),
        "chordal_quantiles": [float(q) for q in whitening.chordal_quantiles],
        "num_pos_sae": int(concept_bank.num_pos_sae),
        "num_neg_sae": int(concept_bank.num_neg_sae),
        "total_neg_controls": int(concept_bank.total_neg_controls),
    }
    return whitening, concept_bank, meta


def build_teacher_stack(
    cfg: dict[str, Any],
    whitening: FrozenWhiteningProjection,
    concept_bank: CuratedConceptBank,
) -> tuple[LLMTeacherSAEEncoder, MultiWrapperDiscreteEoT, FrozenTeacherEoTAdapter]:
    """Load frozen Gemma-3-1B (Trunc 18L, BF16, 6T) + Gemma Scope 2 16k JumpReLU + V=2 KV EoT."""
    exp_cfg = cfg["experiment"]
    t_cfg = cfg["teacher"]
    n_cfg = cfg["naturalness"]

    num_threads = int(exp_cfg["num_threads"])
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(int(exp_cfg.get("num_interop_threads", 1)))
    except RuntimeError:
        pass

    cpu_bf16 = bool(exp_cfg.get("cpu_bf16", True))
    sae_dtype = torch.bfloat16 if cpu_bf16 else torch.float32

    sae = load_gemma_scope2_sae(
        repo_id=str(t_cfg["sae_repo_id"]),
        layer=int(t_cfg["hook_layer"]),
        width=str(t_cfg["width"]),
        l0=str(t_cfg["l0"]),
        site=str(t_cfg["hook_site"]),
        dtype=sae_dtype,
        device="cpu",
    )
    if sae.apply_b_dec_to_input != bool(t_cfg["apply_b_dec_to_input"]):
        raise AssertionError(
            f"Expected apply_b_dec_to_input={t_cfg['apply_b_dec_to_input']}, got {sae.apply_b_dec_to_input}"
        )

    encoder = LLMTeacherSAEEncoder.from_pretrained(
        str(t_cfg["model_id"]),
        sae=sae,
        hook_layer=int(t_cfg["hook_layer"]),
        hook_site=str(t_cfg["hook_site"]),
        prepend_bos=True,
        device="cpu",
        cpu_bf16=cpu_bf16,
        num_threads=num_threads,
        **encoder_options(t_cfg),
    )
    encoder.tail_nll_block_rows = t_cfg.get("tail_nll_block_rows")  # absent in the stored runs

    nat_cfg = NaturalnessConfig(
        nu_lo=float(n_cfg["nu_lo"]),
        nu_hi=float(n_cfg["nu_hi"]),
        eta_hi=float(n_cfg["eta_hi"]),
        eta_lo=float(n_cfg["eta_lo"]),
        r_0=float(n_cfg["r_0"]),
        eta_rep=float(n_cfg["eta_rep"]),
        len_min=int(n_cfg["len_min"]),
        len_max=int(n_cfg["len_max"]),
        eta_len=float(n_cfg["eta_len"]),
        tau_dm=float(n_cfg["tau_dm"]),
        eta_dm=float(n_cfg["eta_dm"]),
    )

    eot = MultiWrapperDiscreteEoT(
        encoder=encoder,
        wrappers=DEFAULT_EOT_WRAPPERS_V2,
        naturalness_config=nat_cfg,
    )
    adapter = FrozenTeacherEoTAdapter(
        eot=eot,
        concept_bank=concept_bank,
        whitening=whitening,
        tau=float(t_cfg["tau"]),
        top_q=float(t_cfg["top_q"]),
        max_length=int(t_cfg["max_length"]),
        naturalness_config=nat_cfg,
        encode_distinct_texts=bool(t_cfg.get("encode_distinct_texts", False)),  # absent in the stored runs
    )
    return encoder, eot, adapter


# ---------------------------------------------------------------------------
# Track-2 Concept-DAG Substrate Hooks (Disjoint Screened Lexicon)
# ---------------------------------------------------------------------------


def build_concept_dag_hooks(
    screened_lexicon: ScreenedLexicon,
    sub_cfg: dict[str, Any],
    run_state: dict[str, Any],
) -> tuple[Track2SubstrateHooks, ConceptDAGConfig, DeterministicRealizer]:
    """Construct Track2SubstrateHooks backed by Track-2 ConceptDAG + DeterministicRealizer."""
    dag_cfg = ConceptDAGConfig(
        max_nodes=int(sub_cfg["max_nodes"]),
        max_depth=int(sub_cfg["max_depth"]),
        salience_threshold=float(sub_cfg["salience_threshold"]),
        neutral_weight=float(sub_cfg["neutral_weight"]),
        swap_primitive_rate=float(sub_cfg["swap_primitive_rate"]),
        salience_mutate_rate=float(sub_cfg["salience_mutate_rate"]),
        salience_sigma=float(sub_cfg["salience_sigma"]),
        split_edge_rate=float(sub_cfg["split_edge_rate"]),
        add_branch_rate=float(sub_cfg["add_branch_rate"]),
        insert_macro_rate=0.0,
        toggle_or_prune_rate=float(sub_cfg["toggle_or_prune_rate"]),
        crossover_rate=float(sub_cfg["crossover_rate"]),
        elitism=2,
        target_species=int(sub_cfg["target_species"]),
        # A configuration without the key is one of the stored runs and keeps their operators.
        legacy_operators=bool(sub_cfg.get("legacy_operators", True)),
    )
    tracker = ConceptInnovationTracker()
    speciator = ConceptSpeciator(dag_cfg)
    realizer = DeterministicRealizer(
        screened_lexicon,
        macro_library=None,
        salience_threshold=dag_cfg.salience_threshold,
        max_words=int(sub_cfg["max_words"]),
    )

    def init_population(pop_size: int, rng: random.Random) -> list[ConceptDAG]:
        pop = [
            create_initial_dag(
                screened_lexicon,
                tracker,
                rng,
                generation=0,
                max_nodes=dag_cfg.max_nodes,
                max_depth=dag_cfg.max_depth,
            )
            for _ in range(int(pop_size))
        ]
        speciator.speciate(pop, rng)
        return pop

    def realize_batch(population: Sequence[ConceptDAG]) -> list[str]:
        run_state["last_population"] = list(population)
        return realizer.realize_batch(population, constrained=True)

    def reproduce(
        parents: Sequence[ConceptDAG],
        parent_scores: Sequence[float],
        target_size: int,
        rng: random.Random,
        *,
        generation: int,
        elitism: int = 0,
        branch_parents: Sequence[ConceptDAG] | None = None,
        injected_genomes: Sequence[ConceptDAG] | None = None,
    ) -> list[ConceptDAG]:
        tracker.reset_generation()
        parent_list = list(parents)
        score_list = [float(s) for s in parent_scores]
        speciator.speciate(parent_list, rng)

        next_pop: list[ConceptDAG] = []

        # 1. Explicit injected genomes (unused in Phase 2 flat_branching, kept clean)
        if injected_genomes:
            for g in injected_genomes:
                if len(next_pop) < target_size:
                    next_pop.append(g.clone())

        # 2. Outer elitism from selected parents
        order = sorted(range(len(parent_list)), key=lambda i: score_list[i], reverse=True)
        n_elites = min(int(elitism), len(order), target_size - len(next_pop))
        for idx in order[:n_elites]:
            p = parent_list[idx]
            next_pop.append(
                p.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parents=(p.genome_id,),
                    generation=int(generation),
                    is_burst_refined=False,
                )
            )

        # 3. Picbreeder under-explored niche branching (1 mutated child per branch parent + crossover pool)
        breeding_pop = list(parent_list)
        breeding_scores = list(score_list)
        if branch_parents:
            top_score = max(score_list) if score_list else 0.0
            tie_step = max(1e-3, abs(top_score) * 1e-6)
            active_sp = {g.species_id for g in parent_list if g.species_id >= 0}
            for idx_b, bp in enumerate(branch_parents):
                if len(next_pop) < target_size:
                    b_child = bp.clone(
                        new_genome_id=tracker.next_genome_id(),
                        parents=(bp.genome_id,),
                        generation=int(generation),
                        is_burst_refined=False,
                    )
                    mutate_dag(b_child, rng, tracker, screened_lexicon, config=dag_cfg)
                    next_pop.append(b_child)
                bp_pool = bp.clone()
                if bp_pool.species_id < 0 or bp_pool.species_id not in active_sp:
                    bp_pool.species_id = -(idx_b + 1)
                breeding_pop.append(bp_pool)
                breeding_scores.append(top_score - (idx_b + 1) * tie_step)

        # 4. Fill remaining slots via NEAT intra-species crossover + mutation
        remaining = int(target_size) - len(next_pop)
        if remaining > 0:
            fill_cfg = ConceptDAGConfig(**{**dag_cfg.__dict__, "elitism": 0})
            children = reproduce_population(
                population=breeding_pop,
                scores=breeding_scores,
                parent_indices=list(range(len(breeding_pop))),
                pop_size=remaining,
                tracker=tracker,
                lexicon=screened_lexicon,
                rng=rng,
                macro_library=None,
                config=fill_cfg,
                generation=int(generation),
                reset_tracker=False,
            )
            next_pop.extend(children)

        return next_pop

    def mutate_burst(
        source: ConceptDAG,
        pop_size: int,
        rng: random.Random,
        *,
        generation: int,
        burst_id: int = 0,
    ) -> list[ConceptDAG]:
        clade: list[ConceptDAG] = [source.clone()]
        while len(clade) < pop_size:
            child = source.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(source.genome_id,),
                generation=int(generation),
                is_burst_refined=False,
            )
            mutate_dag(child, rng, tracker, screened_lexicon, config=dag_cfg)
            clade.append(child)
        return clade

    hooks = Track2SubstrateHooks(
        init_population=init_population,
        reproduce=reproduce,
        realize_batch=realize_batch,
        mutate_burst=mutate_burst,
    )
    return hooks, dag_cfg, realizer


# ---------------------------------------------------------------------------
# Common-Space Telemetry Eval Wrapper & Exact-Memoizing Observer Proxy
# ---------------------------------------------------------------------------


def _collect_archive_z_and_meta(
    archive: Any,
) -> tuple[torch.Tensor, str, list[Any]]:
    """Return unit-normalized frozen-whitened archive elite embeddings ``(N, d_white)``."""
    niche_entries = [
        e for bucket in archive.niches.values() for e in bucket if e.z_white is not None
    ]
    if len(niche_entries) >= 2:
        z = torch.stack([e.z_white.detach().cpu().float() for e in niche_entries], dim=0)
        return F.normalize(z, p=2, dim=-1, eps=1e-12), "niche_elites", niche_entries
    frontier_entries = [e for e in archive.frontier_pool if e.z_white is not None]
    if len(frontier_entries) >= 2:
        z = torch.stack([e.z_white.detach().cpu().float() for e in frontier_entries], dim=0)
        return F.normalize(z, p=2, dim=-1, eps=1e-12), "frontier_fallback", frontier_entries
    if niche_entries:
        z = torch.stack([e.z_white.detach().cpu().float() for e in niche_entries], dim=0)
        return F.normalize(z, p=2, dim=-1, eps=1e-12), "niche_single", niche_entries
    return torch.empty((0, 128), dtype=torch.float32), "empty", []


class _CommonSpaceTelemetryEval:
    """Thin wrapper around FrozenTeacherEoTAdapter computing canonical frozen-whitened V_EoT."""

    def __init__(
        self,
        adapter: FrozenTeacherEoTAdapter,
        ref_rff: WhitenedBatchRffBlrObserver,
        run_state: dict[str, Any],
    ) -> None:
        self.adapter = adapter
        self.ref_rff = ref_rff
        self.run_state = run_state

    @torch.inference_mode()
    def __call__(
        self,
        texts: Sequence[str],
        *,
        eot_views: int | None = None,
        target_concept_idx: int | None = None,
    ) -> Track2BatchEval:
        b_eval = self.adapter(
            texts,
            eot_views=eot_views,
            target_concept_idx=target_concept_idx,
        )
        # Canonical common-space RKHS EoT jitter V_EoT (Eq. M7) via fixed frozen-whitened RFF map
        z_views = b_eval.z_white.detach().cpu().to(dtype=torch.float64)  # (B, V, d_white)
        psi_views = self.ref_rff.rff_features(z_views)  # (B, V, p)
        v_eot_rkhs = compute_rkhs_eot_variance(psi_views)  # (B,) float64
        z_unit = F.normalize(z_views, p=2, dim=-1, eps=1e-12)
        z_mean = z_unit.mean(dim=1, keepdim=True)
        v_eot_z = (z_unit - z_mean).pow(2).sum(dim=-1).mean(dim=1).clamp_min(0.0)
        z_mean_unit = F.normalize(z_views.mean(dim=1), p=2, dim=-1, eps=1e-12).float()

        self.run_state["cur_v_eot_rkhs"] = v_eot_rkhs
        self.run_state["cur_v_eot_z"] = v_eot_z
        self.run_state["cur_z_mean_unit"] = z_mean_unit
        self.run_state["pop_v_eot_history"].append(float(v_eot_rkhs.mean().item()))
        self.run_state["pop_v_eot_z_history"].append(float(v_eot_z.mean().item()))
        return b_eval


class _ObserverTelemetryProxy:
    """Zero-math-change wrapper recording per-gen trajectories + exact memoization for LlmAsJudge.

    Why exact memoization for ``LlmAsJudgeObserver``:
    ``Track2CascadingRunner`` invokes ``observer.score`` twice and ``observer.select_batch_parents``
    once inside the same generation BEFORE ``observer.update`` mutates ``history_texts``.
    Because ``LlmAsJudgeObserver.score_texts`` is deterministic and evaluates each candidate
    independently against the same KV-cached prefix, memoizing per ``(history_key, text)``
    eliminates 2 redundant 26-layer forward passes per generation while preserving exact
    log-probability rubric margins and exact Boltzmann/Gumbel-1 parent draws.
    """

    def __init__(
        self,
        inner: Any,
        *,
        regime: str,
        whitening: FrozenWhiteningProjection,
        run_state: dict[str, Any],
        trajectory_stride: int = 10,
        outer_gens: int = 150,
        lag_revisit: int = 10,
        cos_threshold_revisit: float = 0.95,
        cos_threshold_semantic: float = 0.80,
    ) -> None:
        self.inner = inner
        self.regime = str(regime)
        self.whitening = whitening
        self.run_state = run_state
        self.trajectory_stride = max(1, int(trajectory_stride))
        self.outer_gens = int(outer_gens)
        self.lag_revisit = int(lag_revisit)
        self.cos_threshold_revisit = float(cos_threshold_revisit)
        self.cos_threshold_semantic = float(cos_threshold_semantic)
        self.runner: Track2CascadingRunner | None = None

        # Exact per-generation text-score cache for LlmAsJudgeObserver
        self._is_llm_judge = isinstance(inner, LlmAsJudgeObserver)
        self.scores_embeddings = not self._is_llm_judge
        self._judge_cache_history_key: tuple[str, ...] | None = None
        self._judge_cache_map: dict[str, tuple[float, float, float]] = {}

    def _get_llm_judge_scores_cached(self, texts: Sequence[str]) -> ObserverScores:
        assert isinstance(self.inner, LlmAsJudgeObserver)
        hist_key = tuple(self.inner.history_texts)
        if self._judge_cache_history_key != hist_key:
            self._judge_cache_history_key = hist_key
            self._judge_cache_map = {}

        text_list = [str(t) for t in texts]
        missing = [t for t in dict.fromkeys(text_list) if t not in self._judge_cache_map]
        if missing:
            obs_miss = self.inner.score_texts(missing)
            sc = obs_miss.score.detach().cpu().tolist()
            ep = obs_miss.epistemic.detach().cpu().tolist()
            al = obs_miss.aleatoric.detach().cpu().tolist()
            for t_str, s_v, e_v, a_v in zip(missing, sc, ep, al):
                self._judge_cache_map[t_str] = (float(s_v), float(e_v), float(a_v))

        dev = self.inner.device
        sc_t = torch.tensor(
            [self._judge_cache_map[t][0] for t in text_list], dtype=torch.float64, device=dev
        )
        ep_t = torch.tensor(
            [self._judge_cache_map[t][1] for t in text_list], dtype=torch.float64, device=dev
        )
        al_t = torch.tensor(
            [self._judge_cache_map[t][2] for t in text_list], dtype=torch.float64, device=dev
        )
        return ObserverScores(score=sc_t, epistemic=ep_t, aleatoric=al_t)

    @staticmethod
    def _filter_inner_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        sig = inspect.signature(fn)
        for p in sig.parameters.values():
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                return kwargs
        return {k: v for k, v in kwargs.items() if k in sig.parameters}

    def score(self, raw_or_whitened: torch.Tensor, **kwargs: Any) -> ObserverScores:
        if self._is_llm_judge:
            texts = kwargs.get("texts")
            if texts is None:
                raise ValueError("LlmAsJudgeObserver requires texts=Sequence[str].")
            return self._get_llm_judge_scores_cached(texts)
        return self.inner.score(
            raw_or_whitened, **self._filter_inner_kwargs(self.inner.score, kwargs)
        )

    def select_batch_parents(
        self,
        raw_or_whitened: torch.Tensor,
        m_parents: int,
        **kwargs: Any,
    ) -> BatchSelectionResult:
        if self._is_llm_judge:
            assert isinstance(self.inner, LlmAsJudgeObserver)
            texts = kwargs.get("texts")
            if texts is None:
                raise ValueError("LlmAsJudgeObserver requires texts=Sequence[str].")
            t0 = time.perf_counter()
            obs = self._get_llm_judge_scores_cached(texts)
            judge_s = obs.score.to(device=self.inner.device, dtype=torch.float64)
            n_cand = int(judge_s.shape[0])
            k_pick = min(int(m_parents), n_cand)
            if k_pick <= 0:
                return BatchSelectionResult([], [], 0.0, 0.0, 0.0)

            prag_scores = kwargs.get("pragmatic_scores")
            lambda_epi = float(kwargs.get("lambda_epi", 1.0))
            lambda_prag = float(kwargs.get("lambda_prag", 1.0))
            beta = float(kwargs.get("beta", 2.0))
            stochastic = bool(kwargs.get("stochastic", False))
            seed = kwargs.get("seed")
            already_whitened = bool(kwargs.get("already_whitened", False))

            if prag_scores is not None:
                prag = prag_scores.to(device=self.inner.device, dtype=torch.float64).reshape(n_cand)
                combined = lambda_epi * zscore_1d(judge_s).double() + lambda_prag * zscore_1d(prag).double()
            else:
                combined = zscore_1d(judge_s).double() if stochastic else judge_s

            if stochastic and n_cand > 1:
                gen = torch.Generator(device=self.inner.device)
                if seed is not None:
                    gen.manual_seed(int(seed))
                logits = beta * combined
                u = torch.rand(
                    logits.shape, generator=gen, device=self.inner.device, dtype=torch.float64
                ).clamp(1e-12, 1.0 - 1e-12)
                gumbel = -torch.log(-torch.log(u))
                order = torch.argsort(logits + gumbel, descending=True)
            else:
                order = torch.argsort(combined, descending=True)

            selected = [int(i) for i in order[:k_pick].tolist()]
            gains = [float(judge_s[i].item()) for i in selected]

            mean_cos = 0.0
            if raw_or_whitened is not None and k_pick >= 2:
                if already_whitened or self.inner.whitening is None:
                    z = raw_or_whitened.to(device=self.inner.device, dtype=torch.float32)
                else:
                    z = self.inner.whitening.transform(raw_or_whitened, dtype=torch.float32).to(
                        self.inner.device
                    )
                if z.ndim == 3:
                    z = z.mean(dim=1)
                z_unit = F.normalize(z, p=2, dim=-1, eps=1e-12)
                sel_t = torch.tensor(selected, dtype=torch.long, device=self.inner.device)
                z_sel = z_unit.index_select(0, sel_t)
                sim = z_sel @ z_sel.T
                off = ~torch.eye(k_pick, dtype=torch.bool, device=self.inner.device)
                mean_cos = float(sim[off].mean().item())

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return BatchSelectionResult(
                selected_indices=selected,
                step_bald_gains=gains,
                joint_batch_mi=float(sum(gains)),
                mean_pairwise_cos=mean_cos,
                elapsed_ms=elapsed_ms,
            )

        return self.inner.select_batch_parents(
            raw_or_whitened,
            m_parents,
            **self._filter_inner_kwargs(self.inner.select_batch_parents, kwargs),
        )

    def update(self, raw_or_whitened: torch.Tensor, **kwargs: Any) -> dict[str, float]:
        stats = self.inner.update(
            raw_or_whitened, **self._filter_inner_kwargs(self.inner.update, kwargs)
        )
        if self._is_llm_judge:
            # Invalidate exact memo cache whenever history may have updated
            self._judge_cache_history_key = None
            self._judge_cache_map = {}

        gen = int(kwargs.get("generation", 0))
        sel_indices = kwargs.get("selected_indices")
        if sel_indices is not None and "cur_v_eot_rkhs" in self.run_state:
            idx_t = torch.tensor(list(sel_indices), dtype=torch.long)
            v_win = self.run_state["cur_v_eot_rkhs"].index_select(0, idx_t)
            vz_win = self.run_state["cur_v_eot_z"].index_select(0, idx_t)
            z_win = self.run_state["cur_z_mean_unit"].index_select(0, idx_t)
            self.run_state["winner_v_eot_history"].append(float(v_win.mean().item()))
            self.run_state["winner_v_eot_z_history"].append(float(vz_win.mean().item()))
            self.run_state["winner_z_snapshots"].append(z_win.clone())

        # Record live per-generation trajectory snapshot on stride boundaries & final gen
        is_snap = (
            gen == 0
            or ((gen + 1) % self.trajectory_stride == 0)
            or (gen == self.outer_gens - 1)
        )
        if is_snap and self.runner is not None:
            arch = self.runner.archive
            arch_sum = arch.summary()
            z_arch, _, _ = _collect_archive_z_and_meta(arch)
            if int(z_arch.shape[0]) >= 2:
                ls = self.whitening.chordal_quantiles
                a_cov = effective_rank(z_arch)
                a_rbf = rbf_gram_effective_rank(z_arch, lengthscales=ls)
                a_ven = vendi_score(z_arch, q=1.0, kernel="cosine")
                a_kol = koleo_entropy(z_arch)
                a_sem = float(
                    semantic_entropy_details(z_arch, cos_threshold=self.cos_threshold_semantic)[
                        "semantic_entropy"
                    ]
                )
            else:
                a_cov, a_rbf, a_ven, a_kol, a_sem = 1.0, 1.0, 1.0, 0.0, 0.0

            win_hist = self.run_state["winner_z_snapshots"]
            lag_rev = (
                lag_revisit_rate(
                    win_hist, lag=self.lag_revisit, cos_threshold=self.cos_threshold_revisit
                )
                if len(win_hist) > self.lag_revisit
                else 0.0
            )
            pop = self.run_state.get("last_population", [])
            mean_nodes = (
                float(sum(g.num_nodes for g in pop) / len(pop)) if pop else 0.0
            )
            mean_depth = (
                float(sum(g.max_depth for g in pop) / len(pop)) if pop else 0.0
            )
            w_veot_hist = self.run_state["winner_v_eot_history"]
            self.run_state["trajectory"].append(
                {
                    "gen": int(gen),
                    "evals": int(self.runner.outer_evals),
                    "occupied_valid_niches": int(arch.num_niches),
                    "total_niche_elites": int(arch.total_niche_elites),
                    "archive_cov_erank": float(a_cov),
                    "archive_rbf_gram_erank": float(a_rbf),
                    "archive_vendi_score": float(a_ven),
                    "archive_koleo_entropy": float(a_kol),
                    "archive_semantic_entropy": float(a_sem),
                    "lag10_revisit_rate": float(lag_rev),
                    "mean_v_eot_cum": float(sum(w_veot_hist) / max(1, len(w_veot_hist))),
                    "gen_winner_v_eot": float(w_veot_hist[-1]) if w_veot_hist else 0.0,
                    "max_u_detail_eot": float(arch_sum["max_u_detail_eot"]),
                    "top8_mean_u_detail_eot": float(arch_sum["top8_mean_u_detail_eot"]),
                    "mean_dag_nodes": float(mean_nodes),
                    "mean_dag_depth": float(mean_depth),
                }
            )

        return stats

    def state_dict(self) -> dict[str, Any]:
        return self.inner.state_dict()


# ---------------------------------------------------------------------------
# Observer Factory for All 5 Phase-2 Regimes
# ---------------------------------------------------------------------------


def build_observer_for_regime(
    regime: str,
    *,
    whitening: FrozenWhiteningProjection,
    encoder: LLMTeacherSAEEncoder,
    obs_cfg: dict[str, Any],
    seed: int,
) -> Any:
    """Construct the exact epistemic observer for a Phase-2 regime."""
    num_features = int(obs_cfg["rff_num_features"])
    prior_prec = float(obs_cfg["rff_prior_precision"])
    sigma0_sq = float(obs_cfg["rff_sigma0_sq"])
    alpha_jit = float(obs_cfg["rff_alpha_jit"])
    chol_int = int(obs_cfg["rff_cholesky_refresh_interval"])
    ls = whitening.chordal_quantiles

    if regime == "full_frozen_batchbald":
        return WhitenedBatchRffBlrObserver(
            whitening=whitening,
            num_features=num_features,
            lengthscales=ls,
            prior_precision=prior_prec,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=chol_int,
            seed=seed,
            device="cpu",
        )
    if regime == "raw_unwhitened_rff":
        return RawUnwhitenedRffObserver(
            embed_dim=whitening.d_in,
            num_features=num_features,
            lengthscales=ls,
            prior_precision=prior_prec,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=chol_int,
            seed=seed,
            device="cpu",
        )
    if regime == "online_whitened_rff":
        return OnlineWhitenedRffObserver(
            initial_whitening=whitening,
            initial_corpus_residuals=None,
            refit_every=int(obs_cfg["online_refit_every"]),
            max_archive_residuals=int(obs_cfg["online_max_archive_residuals"]),
            num_features=num_features,
            lengthscales=ls,
            prior_precision=prior_prec,
            sigma0_sq=sigma0_sq,
            alpha_jit=alpha_jit,
            cholesky_refresh_interval=chol_int,
            seed=seed,
            device="cpu",
        )
    if regime == "whitened_asal_knn":
        return WhitenedAsalKnnObserver(
            whitening=whitening,
            k=int(obs_cfg["asal_knn_k"]),
            max_archive_size=int(obs_cfg["asal_knn_max_archive"]),
            device="cpu",
        )
    if regime == "llm_as_judge":
        return LlmAsJudgeObserver(
            teacher=encoder,
            whitening=whitening,
            max_history_items=int(obs_cfg["llm_judge_max_history_items"]),
            max_history_tokens=int(obs_cfg["llm_judge_max_history_tokens"]),
            max_candidate_tokens=int(obs_cfg["llm_judge_max_candidate_tokens"]),
            device="cpu",
            # A configuration without the next two keys is one of the stored runs.
            whole_history_items=bool(obs_cfg.get("llm_judge_whole_history_items", False)),
            project_last_position=bool(obs_cfg.get("llm_judge_project_last_position", False)),
        )
    raise ValueError(f"Unknown Phase-2 regime: {regime!r}")


# ---------------------------------------------------------------------------
# Single (Regime, Seed) Run Execution & Complete Telemetry Packaging
# ---------------------------------------------------------------------------


def run_single_regime_seed(
    *,
    regime: str,
    seed: int,
    cfg: dict[str, Any],
    encoder: LLMTeacherSAEEncoder,
    eot: MultiWrapperDiscreteEoT,
    adapter: FrozenTeacherEoTAdapter,
    whitening: FrozenWhiteningProjection,
    screened_lexicon: ScreenedLexicon,
    outer_gens_override: int | None = None,
) -> dict[str, Any]:
    """Run one complete (regime, seed) evolutionary trajectory and return full JSON-safe payload."""
    evo = cfg["evolution"]
    obs_cfg = cfg["observers"]
    diag_cfg = cfg["diagnostics"]
    sub_cfg = cfg["substrate"]

    outer_gens = int(outer_gens_override) if outer_gens_override is not None else int(evo["outer_gens"])
    outer_pop = int(evo["outer_pop"])

    # Deterministic per-(regime, seed) RNGs (identical initial population for matched seeds!)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    random.seed(int(seed))

    run_state: dict[str, Any] = {
        "last_population": [],
        "pop_v_eot_history": [],
        "pop_v_eot_z_history": [],
        "winner_v_eot_history": [],
        "winner_v_eot_z_history": [],
        "winner_z_snapshots": [],
        "trajectory": [],
    }

    # Fixed, NEVER-updated reference RFF feature map strictly for apples-to-apples V_EoT measurement
    ref_rff = WhitenedBatchRffBlrObserver(
        whitening=whitening,
        num_features=int(obs_cfg["rff_num_features"]),
        lengthscales=whitening.chordal_quantiles,
        prior_precision=float(obs_cfg["rff_prior_precision"]),
        sigma0_sq=float(obs_cfg["rff_sigma0_sq"]),
        alpha_jit=float(obs_cfg["rff_alpha_jit"]),
        seed=int(seed),
        device="cpu",
    )

    hooks, dag_cfg, realizer = build_concept_dag_hooks(screened_lexicon, sub_cfg, run_state)
    eval_wrapper = _CommonSpaceTelemetryEval(adapter=adapter, ref_rff=ref_rff, run_state=run_state)
    inner_observer = build_observer_for_regime(
        regime=regime,
        whitening=whitening,
        encoder=encoder,
        obs_cfg=obs_cfg,
        seed=int(seed),
    )

    proxy_observer = _ObserverTelemetryProxy(
        inner_observer,
        regime=regime,
        whitening=whitening,
        run_state=run_state,
        trajectory_stride=int(diag_cfg["trajectory_stride"]),
        outer_gens=outer_gens,
        lag_revisit=int(diag_cfg["lag_revisit"]),
        cos_threshold_revisit=float(diag_cfg["cos_threshold_revisit"]),
        cos_threshold_semantic=float(diag_cfg["cos_threshold_semantic"]),
    )

    runner_cfg = Track2CascadingConfig(
        mode="flat_branching",
        seed=int(seed),
        outer_gens=outer_gens,
        outer_pop=outer_pop,
        outer_parents=int(evo["outer_parents"]),
        outer_elitism=int(evo["outer_elitism"]),
        lambda_epi=float(evo["lambda_epi"]),
        lambda_prag=float(evo["lambda_prag"]),
        boltzmann_beta=float(evo["boltzmann_beta"]),
        stochastic_selection=bool(evo["stochastic_selection"]),
        alpha_nat=float(evo["alpha_nat"]),
        branch_interval=int(evo["branch_interval"]),
        branch_inject_count=int(evo["branch_inject_count"]),
        outer_eot_views=int(evo["outer_eot_views"]),
        burst_eot_views=int(evo["burst_eot_views"]),
        enforce_eot_view_parity=bool(evo["enforce_eot_view_parity"]),
        tail_nll_top_k=int(evo["tail_nll_top_k"]),
        tail_nll_gate_enabled=bool(evo["tail_nll_gate_enabled"]),
        strict_nll_parent_mask=bool(evo["strict_nll_parent_mask"]),
        nll_gate_block_penalty=float(evo["nll_gate_block_penalty"]),
        max_bursts=0,
        # A configuration without the key is one of the stored runs.
        rescore_frontier_from_mean=bool(evo.get("rescore_frontier_from_mean", True)),
        slots_per_niche=int(evo["slots_per_niche"]),
        margin_threshold=float(evo["margin_threshold"]),
        max_frontier_size=int(evo["max_frontier_size"]),
        rank_by=str(evo["rank_by"]),
        tau_dup=float(evo["tau_dup"]),
        clone_cos_threshold=float(evo["clone_cos_threshold"]),
        clone_deadband=float(evo["clone_deadband"]),
        min_r_nat=float(evo["min_r_nat"]),
    )

    runner = Track2CascadingRunner(
        config=runner_cfg,
        hooks=hooks,
        evaluate_batch=eval_wrapper,
        observer=proxy_observer,
    )
    proxy_observer.runner = runner

    print(
        f"[Phase 2] Starting regime={regime} seed={seed} gens={outer_gens} pop={outer_pop}...",
        flush=True,
    )
    t0 = time.perf_counter()
    res: Track2RunResult = runner.run()
    wall_s = float(time.perf_counter() - t0)

    # Validate final population DAG invariants (structural hygiene verification)
    final_pop: list[ConceptDAG] = run_state["last_population"]
    for g in final_pop:
        validate_dag_invariants(
            g, max_nodes=dag_cfg.max_nodes, max_depth=dag_cfg.max_depth, require_heads=not dag_cfg.legacy_operators
        )

    # 1. Final Archive Diversity Suite in common frozen whitened S^{127}
    ls = whitening.chordal_quantiles
    z_arch, z_arch_source, arch_entries = _collect_archive_z_and_meta(res.archive)
    lag_l = int(diag_cfg["lag_revisit"])
    cos_rev = float(diag_cfg["cos_threshold_revisit"])
    cos_sem = float(diag_cfg["cos_threshold_semantic"])

    if int(z_arch.shape[0]) >= 2:
        arch_div = compute_diversity_suite(
            z_arch,
            history_embeddings=res.winner_history_z,
            lag=lag_l,
            cos_threshold_revisit=cos_rev,
            cos_threshold_semantic=cos_sem,
            vendi_q=float(diag_cfg["vendi_q"]),
            vendi_kernel=str(diag_cfg["vendi_kernel"]),
            lengthscales=ls,
        )
        arch_vendi_rbf = vendi_score(z_arch, q=1.0, kernel="rbf", lengthscales=ls)
    else:
        arch_div = {
            "cov_erank": 1.0,
            "rbf_gram_erank": 1.0,
            "vendi_score": 1.0,
            "koleo_entropy": 0.0,
            "semantic_entropy": 0.0,
            "semantic_clusters": float(int(z_arch.shape[0])),
            "lag_revisit_rate": lag_revisit_rate(
                res.winner_history_z, lag=lag_l, cos_threshold=cos_rev
            ),
        }
        arch_vendi_rbf = 1.0

    # 2. Companion Winner-History Diversity Suite across all (outer_gens * M_par) selected winners
    all_win_z = (
        torch.cat(res.winner_history_z, dim=0)
        if res.winner_history_z
        else torch.empty((0, whitening.d_out), dtype=torch.float32)
    )
    if int(all_win_z.shape[0]) >= 2:
        win_div = compute_diversity_suite(
            all_win_z,
            history_embeddings=res.winner_history_z,
            lag=lag_l,
            cos_threshold_revisit=cos_rev,
            cos_threshold_semantic=cos_sem,
            vendi_q=float(diag_cfg["vendi_q"]),
            vendi_kernel=str(diag_cfg["vendi_kernel"]),
            lengthscales=ls,
        )
    else:
        win_div = {
            "cov_erank": 1.0,
            "rbf_gram_erank": 1.0,
            "vendi_score": 1.0,
            "koleo_entropy": 0.0,
            "semantic_entropy": 0.0,
            "semantic_clusters": 0.0,
            "lag_revisit_rate": 0.0,
        }

    # 3. Canonical Archive-Elite EoT Jitter V_EoT (post-hoc common-space re-check on final elites)
    archive_mean_v_eot = 0.0
    if arch_entries:
        elite_texts = [str(e.text) for e in arch_entries]
        v_chunks: list[torch.Tensor] = []
        for s_i in range(0, len(elite_texts), 48):
            chunk_txt = elite_texts[s_i : s_i + 48]
            mv = eot.encode_views(
                chunk_txt,
                concept_idx=None,
                top_q=float(cfg["teacher"]["top_q"]),
                max_length=int(cfg["teacher"]["max_length"]),
                return_hidden_at_hook_v0=False,
                return_dark_matter=False,
            )
            zw_e = whitening.transform(mv.pooled_residuals, dtype=torch.float64)
            psi_e = ref_rff.rff_features(zw_e)
            v_chunks.append(compute_rkhs_eot_variance(psi_e))
        archive_mean_v_eot = float(torch.cat(v_chunks, dim=0).mean().item())

    # 4. Complexity & Archive Summary Metrics
    arch_sum = res.archive.summary()
    final_mean_dag_nodes = (
        float(sum(g.num_nodes for g in final_pop) / len(final_pop)) if final_pop else 0.0
    )
    final_mean_dag_depth = (
        float(sum(g.max_depth for g in final_pop) / len(final_pop)) if final_pop else 0.0
    )
    archive_mean_dag_nodes = (
        float(sum(e.genome.num_nodes for e in arch_entries) / len(arch_entries))
        if arch_entries
        else 0.0
    )
    archive_mean_dag_depth = (
        float(sum(e.genome.max_depth for e in arch_entries) / len(arch_entries))
        if arch_entries
        else 0.0
    )
    mean_v_eot_winners = float(
        sum(run_state["winner_v_eot_history"]) / max(1, len(run_state["winner_v_eot_history"]))
    )
    mean_v_eot_pop = float(
        sum(run_state["pop_v_eot_history"]) / max(1, len(run_state["pop_v_eot_history"]))
    )
    mean_v_eot_z_winners = float(
        sum(run_state["winner_v_eot_z_history"]) / max(1, len(run_state["winner_v_eot_z_history"]))
    )
    mean_pair_cos_native = float(
        sum(float(gl["mean_pairwise_cos_selected"]) for gl in res.generation_logs)
        / max(1, len(res.generation_logs))
    )
    # Apples-to-apples within-gen selected pairwise cosine strictly in common frozen S^{127}
    per_gen_pair_cos: list[float] = []
    for wz in res.winner_history_z:
        k_w = int(wz.shape[0])
        if k_w >= 2:
            zu = F.normalize(wz.detach().cpu().float(), p=2, dim=-1, eps=1e-12)
            sim = zu @ zu.T
            off = ~torch.eye(k_w, dtype=torch.bool)
            per_gen_pair_cos.append(float(sim[off].mean().item()))
    mean_pair_cos_sel = (
        float(sum(per_gen_pair_cos) / len(per_gen_pair_cos)) if per_gen_pair_cos else 0.0
    )

    # 5. Regime-specific diagnostics
    regime_diag: dict[str, Any] = {}
    if isinstance(inner_observer, OnlineWhitenedRffObserver):
        regime_diag["online_num_refits"] = int(inner_observer.num_refits)
        regime_diag["online_refit_log"] = list(inner_observer.refit_log)
    elif isinstance(inner_observer, LlmAsJudgeObserver):
        regime_diag["judge_history_size"] = len(inner_observer.history_texts)
        regime_diag["judge_total_batches"] = int(inner_observer.total_judge_batches)
        regime_diag["judge_last_mean_margin"] = float(inner_observer.last_mean_margin)
        regime_diag["judge_cached_prefix_tokens"] = int(inner_observer._cached_prefix_len)
        regime_diag["judge_prompt_contents"] = inner_observer.prompt_contents()
    elif isinstance(inner_observer, WhitenedAsalKnnObserver):
        regime_diag["knn_archive_size"] = int(inner_observer.archive_size)
    elif isinstance(inner_observer, (WhitenedBatchRffBlrObserver, RawUnwhitenedRffObserver)):
        regime_diag["rff_trace_cov"] = float(torch.trace(inner_observer.covariance).item())
        regime_diag["rff_num_updates"] = int(inner_observer.rff.num_updates)
        regime_diag["rff_num_observations"] = int(inner_observer.rff.num_observations)

    # 6. Top-10 Sample Evolved Propositions (human-readable audit trail)
    top_elites_out: list[dict[str, Any]] = []
    for rank_i, entry in enumerate(res.archive.top_elites(10), start=1):
        g = entry.genome
        top_elites_out.append(
            {
                "rank": int(rank_i),
                "genome_id": int(entry.genome_id),
                "concept_idx": int(entry.concept_idx),
                "concept_label": str(entry.concept_label),
                "u_detail_eot": float(entry.u_detail_eot),
                "margin_eot": float(entry.margin_eot),
                "u_eot_sd": float(entry.u_eot_sd),
                "r_nat": float(entry.r_nat),
                "generation": int(entry.generation),
                "num_nodes": int(g.num_nodes),
                "max_depth": int(g.max_depth),
                "text": str(entry.text),
            }
        )

    metrics: dict[str, float] = {
        "archive_cov_erank": float(arch_div["cov_erank"]),
        "archive_rbf_gram_erank": float(arch_div["rbf_gram_erank"]),
        "archive_vendi_score": float(arch_div["vendi_score"]),
        "archive_vendi_score_rbf": float(arch_vendi_rbf),
        "archive_koleo_entropy": float(arch_div["koleo_entropy"]),
        "archive_semantic_entropy": float(arch_div["semantic_entropy"]),
        "archive_semantic_clusters": float(arch_div["semantic_clusters"]),
        "lag10_revisit_rate": float(arch_div["lag_revisit_rate"]),
        "mean_v_eot": float(mean_v_eot_winners),
        "mean_v_eot_z": float(mean_v_eot_z_winners),
        "pop_mean_v_eot": float(mean_v_eot_pop),
        "archive_mean_v_eot": float(archive_mean_v_eot),
        "occupied_valid_niches": float(res.archive.num_niches),
        "total_niche_elites": float(res.archive.total_niche_elites),
        "max_u_detail_eot": float(arch_sum["max_u_detail_eot"]),
        "top8_mean_u_detail_eot": float(arch_sum["top8_mean_u_detail_eot"]),
        "top16_mean_u_detail_eot": float(arch_sum["top16_mean_u_detail_eot"]),
        "final_mean_dag_nodes": float(final_mean_dag_nodes),
        "final_mean_dag_depth": float(final_mean_dag_depth),
        "archive_mean_dag_nodes": float(archive_mean_dag_nodes),
        "archive_mean_dag_depth": float(archive_mean_dag_depth),
        "wall_time_s": float(wall_s),
        "sec_per_gen": float(wall_s / max(1, outer_gens)),
        "mean_pairwise_cos_selected": float(mean_pair_cos_sel),
        "mean_pairwise_cos_selected_native": float(mean_pair_cos_native),
        "winner_cov_erank": float(win_div["cov_erank"]),
        "winner_rbf_gram_erank": float(win_div["rbf_gram_erank"]),
        "winner_vendi_score": float(win_div["vendi_score"]),
        "winner_koleo_entropy": float(win_div["koleo_entropy"]),
        "winner_semantic_entropy": float(win_div["semantic_entropy"]),
    }

    print(
        f"[Phase 2] DONE regime={regime} seed={seed} | "
        f"{wall_s:.1f}s ({wall_s / max(1, outer_gens):.2f} s/gen) | "
        f"niches={int(res.archive.num_niches)} elites={int(res.archive.total_niche_elites)} | "
        f"eRank={metrics['archive_cov_erank']:.2f} rbf_eRank={metrics['archive_rbf_gram_erank']:.2f} "
        f"Vendi={metrics['archive_vendi_score']:.2f} KoLeo={metrics['archive_koleo_entropy']:.4f} "
        f"SemEnt={metrics['archive_semantic_entropy']:.3f} | "
        f"Lag10={metrics['lag10_revisit_rate']:.5f} V_EoT={metrics['mean_v_eot']:.5f} | "
        f"MaxDet={metrics['max_u_detail_eot']:.3f} Top8={metrics['top8_mean_u_detail_eot']:.3f} | "
        f"Nodes={final_mean_dag_nodes:.1f} Depth={final_mean_dag_depth:.2f}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "regime": str(regime),
        "seed": int(seed),
        "outer_gens": int(outer_gens),
        "outer_pop": int(outer_pop),
        "outer_parents": int(evo["outer_parents"]),
        "total_evals": int(res.total_evals),
        "total_view_forward_passes": int(res.total_view_forward_passes),
        "tail_nll_total_evaluated": int(res.tail_nll_total_evaluated),
        "tail_nll_total_blocked": int(res.tail_nll_total_blocked),
        "archive_z_source": str(z_arch_source),
        "archive_z_count": int(z_arch.shape[0]),
        "metrics": metrics,
        "regime_diagnostics": regime_diag,
        "trajectory": run_state["trajectory"],
        "top_elites": top_elites_out,
        # The caller stores these beside the run file.
        "archive_vectors": {
            "z_white": z_arch,
            "concept_idx": torch.tensor([int(e.concept_idx) for e in arch_entries], dtype=torch.long),
            "generation": torch.tensor([int(e.generation) for e in arch_entries], dtype=torch.long),
            "texts": [str(e.text) for e in arch_entries],
        },
    }
    gc.collect()
    return payload


# ---------------------------------------------------------------------------
# Aggregation Over Seeds, Paired Statistics & Hypothesis H1 Go/No-Go Verdict
# ---------------------------------------------------------------------------


def aggregate_phase2_results(
    runs_by_regime: dict[str, dict[int, dict[str, Any]]],
    *,
    seeds: Sequence[int],
    regimes: Sequence[str],
    cfg: dict[str, Any],
    artifact_meta: dict[str, Any],
    lexicon_summary: dict[str, Any],
    out_dir: Path,
    config_path: Path | None = None,
    archives: dict[str, dict[int, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Aggregate ddof=1 means/SDs over the seeds, exact paired stats, Seed-42 elites, and H1 Go/No-Go.

    ``config_path`` is the configuration that was given to the script. ``archives[regime][seed]`` holds the vectors of
    the archived texts where they were stored; they serve the comparison at equal archive size.
    """
    n_boot = int(cfg["diagnostics"]["bootstrap_resamples"])
    boot_seed = int(cfg["diagnostics"]["bootstrap_seed"])
    all_metric_specs = METRIC_SPECS + COMPANION_METRIC_SPECS

    regime_summary: dict[str, dict[str, Any]] = {}
    for reg in regimes:
        seed_runs = [runs_by_regime[reg][int(s)] for s in seeds]
        m_stats: dict[str, Any] = {}
        for m_key, _, _, _ in all_metric_specs:
            vals = [float(r["metrics"][m_key]) for r in seed_runs]
            s_dict = summarize_seeds(vals)
            s_dict["per_seed"] = {str(s): float(v) for s, v in zip(seeds, vals)}
            m_stats[m_key] = s_dict

        # Aggregate trajectory curves (mean ± ddof=1 SD across seeds at each snapshot gen)
        traj_gens = [int(pt["gen"]) for pt in seed_runs[0]["trajectory"]]
        traj_agg: list[dict[str, Any]] = []
        traj_keys = (
            "occupied_valid_niches",
            "archive_cov_erank",
            "archive_rbf_gram_erank",
            "archive_vendi_score",
            "archive_koleo_entropy",
            "archive_semantic_entropy",
            "lag10_revisit_rate",
            "mean_v_eot_cum",
            "gen_winner_v_eot",
            "max_u_detail_eot",
            "top8_mean_u_detail_eot",
            "mean_dag_nodes",
            "mean_dag_depth",
        )
        for idx_g, g_val in enumerate(traj_gens):
            row: dict[str, Any] = {"gen": int(g_val), "evals": int(seed_runs[0]["trajectory"][idx_g]["evals"])}
            for tk in traj_keys:
                vs = [float(r["trajectory"][idx_g][tk]) for r in seed_runs]
                st = summarize_seeds(vs)
                row[f"{tk}_mean"] = st["mean"]
                row[f"{tk}_sd"] = st["sd_ddof1"]
            traj_agg.append(row)

        total_evals_sum = sum(int(r["total_evals"]) for r in seed_runs)
        total_wall_sum = sum(float(r["metrics"]["wall_time_s"]) for r in seed_runs)
        nll_eval_sum = sum(int(r["tail_nll_total_evaluated"]) for r in seed_runs)
        nll_blk_sum = sum(int(r["tail_nll_total_blocked"]) for r in seed_runs)

        # Regime-specific aggregates
        extra_agg: dict[str, Any] = {}
        if reg == "online_whitened_rff":
            refits = [int(r["regime_diagnostics"].get("online_num_refits", 0)) for r in seed_runs]
            extra_agg["online_num_refits_per_seed"] = refits
            extra_agg["online_num_refits_mean"] = float(sum(refits) / max(1, len(refits)))
        elif reg == "llm_as_judge":
            margins = [float(r["regime_diagnostics"].get("judge_last_mean_margin", 0.0)) for r in seed_runs]
            ctx_toks = [int(r["regime_diagnostics"].get("judge_cached_prefix_tokens", 0)) for r in seed_runs]
            extra_agg["judge_last_mean_margin_stats"] = summarize_seeds(margins)
            extra_agg["judge_cached_prefix_tokens_per_seed"] = ctx_toks
            extra_agg["judge_prompt_contents_per_seed"] = [r["regime_diagnostics"].get("judge_prompt_contents") for r in seed_runs]

        regime_summary[reg] = {
            "label": REGIME_LABELS[reg],
            "num_seeds": len(seeds),
            "total_evals_all_seeds": int(total_evals_sum),
            "total_wall_time_s_all_seeds": float(total_wall_sum),
            "tail_nll_total_evaluated_all_seeds": int(nll_eval_sum),
            "tail_nll_total_blocked_all_seeds": int(nll_blk_sum),
            "metrics": m_stats,
            "trajectory": traj_agg,
            "extra_diagnostics": extra_agg,
        }

    # Paired comparisons: full_frozen_batchbald vs each of the 4 baselines
    paired_comparisons: dict[str, dict[str, Any]] = {}
    primary = "full_frozen_batchbald"
    if primary in runs_by_regime:
        for base_reg in regimes:
            if base_reg == primary:
                continue
            comp_key = f"{primary}_vs_{base_reg}"
            comp_metrics: dict[str, Any] = {}
            for m_key, _, higher_better, _ in all_metric_specs:
                vals_a = [float(runs_by_regime[primary][int(s)]["metrics"][m_key]) for s in seeds]
                vals_b = [float(runs_by_regime[base_reg][int(s)]["metrics"][m_key]) for s in seeds]
                ps = paired_seed_stats(
                    vals_a,
                    vals_b,
                    higher_is_better=higher_better,
                    n_bootstrap=n_boot,
                    seed=boot_seed,
                )
                d = ps.to_dict()
                d["higher_is_better"] = bool(higher_better)
                comp_metrics[m_key] = d
            paired_comparisons[comp_key] = comp_metrics

    # Seed-42 Top-5 sample evolved propositions per regime
    sample_seed = 42 if 42 in [int(s) for s in seeds] else int(seeds[0])
    top_k_samples = int(cfg["diagnostics"].get("sample_elites_top_k", 5))
    seed42_samples: dict[str, list[dict[str, Any]]] = {}
    for reg in regimes:
        seed42_samples[reg] = runs_by_regime[reg][sample_seed]["top_elites"][:top_k_samples]

    # Brutally honest Hypothesis H1 / Phase 2 Go/No-Go verdict against 00_MASTER_RESEARCH_PLAN.md §5.2–5.3
    verdict = _evaluate_h1_verdict(
        regime_summary=regime_summary,
        paired_comparisons=paired_comparisons,
        runs_by_regime=runs_by_regime,
        seeds=seeds,
    )

    total_evals_grand = sum(
        int(regime_summary[r]["total_evals_all_seeds"]) for r in regimes
    )
    total_wall_grand = sum(
        float(regime_summary[r]["total_wall_time_s_all_seeds"]) for r in regimes
    )

    return {
        "experiment": str(cfg["experiment"]["name"]),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seeds": [int(s) for s in seeds],
        "regimes": list(regimes),
        "outer_gens": int(runs_by_regime[regimes[0]][int(seeds[0])]["outer_gens"]),
        "outer_pop": int(cfg["evolution"]["outer_pop"]),
        "outer_parents": int(cfg["evolution"]["outer_parents"]),
        "total_evals_grand": int(total_evals_grand),
        "total_wall_time_s_grand": float(total_wall_grand),
        "teacher_artifact": artifact_meta,
        "lexicon_screening": lexicon_summary,
        "lexicon_verify_disjoint": True,
        "config": cfg,
        "regime_summary": regime_summary,
        "paired_comparisons": paired_comparisons,
        "archives_at_equal_size": compare_archives_at_equal_size(archives or {}, primary, lengthscales=artifact_meta["chordal_quantiles"]),
        "code_of_runs": group_by_code(runs_by_regime),
        "seed42_sample_elites": {
            "seed": int(sample_seed),
            "top_k": int(top_k_samples),
            "by_regime": seed42_samples,
        },
        "h1_verdict": verdict,
        "artifacts": {
            "config_yaml": _repo_rel_posix(config_path) if config_path is not None else None,
            "summary_json": _repo_rel_posix(out_dir / "summary.json"),
            "summary_csv": _repo_rel_posix(out_dir / "summary.csv"),
            "report_md": _repo_rel_posix(out_dir / "PHASE2_OBSERVER_REPORT.md"),
            "figure_png": _repo_rel_posix(out_dir / "figures" / "phase2_observer_ablation.png"),
            "runs_dir": _repo_rel_posix(out_dir / "runs"),
            "phase0_artifact_pt": _repo_rel_posix(REPO_ROOT / cfg["teacher"]["artifact_pt"]),
        },
    }


H1_GATES: tuple[str, ...] = (
    "g1_lag10_revisit_lt_001_all_seeds",
    "g2_beats_raw_unwhitened_koleo_and_gram_erank",
    "g3_beats_online_whitened_koleo_and_gram_erank",
    "g4_beats_asal_knn_koleo_and_jitter",
    "g5_beats_llm_as_judge_anti_stalling",
)


def _evaluate_h1_verdict(
    *,
    regime_summary: dict[str, dict[str, Any]],
    paired_comparisons: dict[str, dict[str, Any]],
    runs_by_regime: dict[str, dict[int, dict[str, Any]]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Evaluate exact Hypothesis H1 / Phase 2 Go/No-Go criteria from 00_MASTER_RESEARCH_PLAN.md §5.2–5.3.

    A gate whose baseline was not run is missing. The hypothesis can then be refuted by the gates that were evaluated,
    but not confirmed.
    """
    n_s = len(seeds)
    req_maj = max(1, int(math.ceil(0.8 * n_s)))  # 4/5 at n=5
    primary = "full_frozen_batchbald"
    gates: dict[str, Any] = {}
    kill_triggers: list[str] = []
    notes: list[str] = []

    # Gate 1: Full Frozen BatchBALD Lag-10 revisit < 0.01 on 5/5 seeds (Kill if > 0.02)
    full_lags = [float(runs_by_regime[primary][int(s)]["metrics"]["lag10_revisit_rate"]) for s in seeds]
    full_lag_mean = float(regime_summary[primary]["metrics"]["lag10_revisit_rate"]["mean"])
    n_lag_lt_001 = sum(1 for x in full_lags if x < 0.01)
    g1_pass = bool(n_lag_lt_001 == n_s)
    if full_lag_mean > 0.02 or any(x > 0.02 for x in full_lags):
        kill_triggers.append(
            f"Kill check (H1 lag-10 revisit > 0.02): full_frozen_batchbald mean={full_lag_mean:.5f}, max={max(full_lags):.5f}"
        )
    gates["g1_lag10_revisit_lt_001_all_seeds"] = {
        "passed": g1_pass,
        "count_lt_001": int(n_lag_lt_001),
        "n_seeds": int(n_s),
        "mean": float(full_lag_mean),
        "max": float(max(full_lags)),
        "per_seed": full_lags,
    }
    notes.append(
        f"G1 (Lag-10 Revisit < 0.01 on {n_s}/{n_s}): passed={g1_pass} "
        f"({n_lag_lt_001}/{n_s} seeds < 0.01; mean={full_lag_mean:.5f}, max={max(full_lags):.5f})."
    )

    # Gate 2: Strictly beats Raw Unwhitened on Archive KoLeo + Gram eRank (>= 4/5 seeds)
    c_raw = paired_comparisons.get(f"{primary}_vs_raw_unwhitened_rff", {})
    if c_raw:
        w_raw_kol = int(c_raw["archive_koleo_entropy"]["a_wins"])
        w_raw_rbf = int(c_raw["archive_rbf_gram_erank"]["a_wins"])
        w_raw_cov = int(c_raw["archive_cov_erank"]["a_wins"])
        g2_pass = bool(w_raw_kol >= req_maj and w_raw_rbf >= req_maj)
        if not g2_pass:
            kill_triggers.append(
                f"Kill check (H1 vs Raw Unwhitened): KoLeo wins={w_raw_kol}/{n_s}, RBF Gram eRank wins={w_raw_rbf}/{n_s}, Cov eRank wins={w_raw_cov}/{n_s} (required >={req_maj}/{n_s})."
            )
        gates["g2_beats_raw_unwhitened_koleo_and_gram_erank"] = {
            "passed": g2_pass,
            "koleo_wins": w_raw_kol,
            "rbf_gram_erank_wins": w_raw_rbf,
            "cov_erank_wins": w_raw_cov,
            "winner_koleo_wins": int(c_raw["winner_koleo_entropy"]["a_wins"]),
            "winner_rbf_erank_wins": int(c_raw["winner_rbf_gram_erank"]["a_wins"]),
            "required_wins": req_maj,
        }
        notes.append(
            f"G2 (Beats Raw Unwhitened on KoLeo & Gram eRank >= {req_maj}/{n_s}): passed={g2_pass} "
            f"(Archive KoLeo {w_raw_kol}/{n_s}, RBF Gram eRank {w_raw_rbf}/{n_s}, Cov eRank {w_raw_cov}/{n_s}; "
            f"Winner KoLeo {c_raw['winner_koleo_entropy']['a_wins']}/{n_s}, Winner RBF eRank {c_raw['winner_rbf_gram_erank']['a_wins']}/{n_s})."
        )

    # Gate 3: Strictly beats Online-Whitened on Archive KoLeo + Gram eRank (>= 4/5);
    # Kill if Online matches/beats Frozen on revisit AND KoLeo (>= 3/5)
    c_onl = paired_comparisons.get(f"{primary}_vs_online_whitened_rff", {})
    if c_onl:
        w_onl_kol = int(c_onl["archive_koleo_entropy"]["a_wins"])
        w_onl_rbf = int(c_onl["archive_rbf_gram_erank"]["a_wins"])
        w_onl_rev = int(c_onl["lag10_revisit_rate"]["a_wins"])
        g3_pass = bool(w_onl_kol >= req_maj and w_onl_rbf >= req_maj)
        # Check exact H1 kill criterion: online matches/beats frozen on BOTH revisit AND KoLeo on >= 3/5 seeds
        onl_ge_both = 0
        for s in seeds:
            m_f = runs_by_regime[primary][int(s)]["metrics"]
            m_o = runs_by_regime["online_whitened_rff"][int(s)]["metrics"]
            if (
                float(m_o["lag10_revisit_rate"]) <= float(m_f["lag10_revisit_rate"]) + 1e-12
                and float(m_o["archive_koleo_entropy"]) >= float(m_f["archive_koleo_entropy"]) - 1e-12
            ):
                onl_ge_both += 1
        if onl_ge_both >= max(1, (n_s + 1) // 2):  # >= 3/5
            kill_triggers.append(
                f"Kill check (H1 Online vs Frozen): Online-Whitened matched/beat Frozen on BOTH lag-10 revisit AND Archive KoLeo on {onl_ge_both}/{n_s} seeds."
            )
        gates["g3_beats_online_whitened_koleo_and_gram_erank"] = {
            "passed": g3_pass,
            "koleo_wins": w_onl_kol,
            "rbf_gram_erank_wins": w_onl_rbf,
            "lag10_revisit_wins": w_onl_rev,
            "online_matches_or_beats_both_seeds": int(onl_ge_both),
            "winner_koleo_wins": int(c_onl["winner_koleo_entropy"]["a_wins"]),
            "required_wins": req_maj,
        }
        notes.append(
            f"G3 (Beats Online-Whitened on KoLeo & Gram eRank >= {req_maj}/{n_s}): passed={g3_pass} "
            f"(Archive KoLeo {w_onl_kol}/{n_s}, RBF Gram eRank {w_onl_rbf}/{n_s}, Lag-10 Revisit {w_onl_rev}/{n_s}; "
            f"Online>=Frozen on both={onl_ge_both}/{n_s}; Winner KoLeo {c_onl['winner_koleo_entropy']['a_wins']}/{n_s})."
        )

    # Gate 4: Beats ASAL k-NN on Archive KoLeo + EoT Jitter V_EoT (>= 4/5 seeds)
    c_knn = paired_comparisons.get(f"{primary}_vs_whitened_asal_knn", {})
    if c_knn:
        w_knn_kol = int(c_knn["archive_koleo_entropy"]["a_wins"])
        w_knn_jit = int(c_knn["mean_v_eot"]["a_wins"])
        g4_pass = bool(w_knn_kol >= req_maj and w_knn_jit >= req_maj)
        gates["g4_beats_asal_knn_koleo_and_jitter"] = {
            "passed": g4_pass,
            "koleo_wins": w_knn_kol,
            "v_eot_wins": w_knn_jit,
            "archive_v_eot_wins": int(c_knn["archive_mean_v_eot"]["a_wins"]),
            "winner_koleo_wins": int(c_knn["winner_koleo_entropy"]["a_wins"]),
            "required_wins": req_maj,
        }
        notes.append(
            f"G4 (Beats ASAL k-NN on KoLeo & EoT Jitter V_EoT >= {req_maj}/{n_s}): passed={g4_pass} "
            f"(Archive KoLeo {w_knn_kol}/{n_s}, Winner V_EoT {w_knn_jit}/{n_s}, Archive V_EoT {c_knn['archive_mean_v_eot']['a_wins']}/{n_s}; "
            f"Winner KoLeo {c_knn['winner_koleo_entropy']['a_wins']}/{n_s})."
        )

    # Gate 5: Avoids LLM-as-Judge stalling / sycophancy collapse (beats llm_as_judge on diversity/revisit/niches >= 4/5)
    c_llm = paired_comparisons.get(f"{primary}_vs_llm_as_judge", {})
    if c_llm:
        w_llm_kol = int(c_llm["archive_koleo_entropy"]["a_wins"])
        w_llm_rbf = int(c_llm["archive_rbf_gram_erank"]["a_wins"])
        w_llm_ven = int(c_llm["archive_vendi_score"]["a_wins"])
        w_llm_rev = int(c_llm["lag10_revisit_rate"]["a_wins"])
        w_llm_nic = int(c_llm["occupied_valid_niches"]["a_wins"])
        g5_pass = bool(
            w_llm_kol >= req_maj
            and w_llm_rbf >= req_maj
            and (w_llm_rev >= req_maj or w_llm_nic >= req_maj)
        )
        gates["g5_beats_llm_as_judge_anti_stalling"] = {
            "passed": g5_pass,
            "koleo_wins": w_llm_kol,
            "rbf_gram_erank_wins": w_llm_rbf,
            "vendi_wins": w_llm_ven,
            "lag10_revisit_wins": w_llm_rev,
            "occupied_niches_wins": w_llm_nic,
            "required_wins": req_maj,
        }
        notes.append(
            f"G5 (Beats LLM-as-Judge anti-stalling >= {req_maj}/{n_s}): passed={g5_pass} "
            f"(Archive KoLeo {w_llm_kol}/{n_s}, RBF Gram eRank {w_llm_rbf}/{n_s}, "
            f"Vendi {w_llm_ven}/{n_s}, Lag-10 Revisit {w_llm_rev}/{n_s}, Niches {w_llm_nic}/{n_s})."
        )

    passed_count = sum(1 for g in gates.values() if g["passed"])
    total_gates = len(gates)
    missing_gates = [g for g in H1_GATES if g not in gates]
    all_pass = bool(passed_count == total_gates and not missing_gates and len(kill_triggers) == 0)

    if all_pass:
        status = "GO (HYPOTHESIS H1 CONFIRMED)"
        headline = (
            f"All {total_gates}/{total_gates} mandatory Phase 2 / Hypothesis H1 gates passed with 0 kill criteria triggered."
        )
    elif len(kill_triggers) > 0:
        status = "NO-GO / PARTIAL (H1 KILL CRITERION TRIGGERED — MIXED RESULTS)"
        headline = (
            f"{passed_count}/{total_gates} Phase 2 gates passed, but {len(kill_triggers)} hard H1 kill criterion(a) fired "
            "(strictly per 00_MASTER_RESEARCH_PLAN.md §5.3; report all raw numbers and mechanistic divergence candidly)."
        )
    elif missing_gates:
        status = f"INCOMPLETE ({total_gates} OF {len(H1_GATES)} GATES EVALUATED)"
        headline = f"{passed_count}/{total_gates} evaluated gates passed; not evaluated, because the baseline was not run: {', '.join(missing_gates)}."
    else:
        status = "PARTIAL / CONDITIONAL GO (MIXED SUB-GATES — INSPECT DIAGNOSTICS)"
        headline = (
            f"{passed_count}/{total_gates} Phase 2 gates passed with 0 hard kill triggers; "
            "report full raw numbers transparently without post-hoc retuning."
        )

    return {
        "status": status,
        "headline": headline,
        "passed_gates": int(passed_count),
        "total_gates": int(total_gates),
        "missing_gates": missing_gates,
        "all_gates_passed": bool(all_pass),
        "kill_triggers": kill_triggers,
        "gates": gates,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# CSV Export, Publication Figure & Markdown Report Generation
# ---------------------------------------------------------------------------


def write_summary_csv(summary: dict[str, Any], csv_path: Path) -> None:
    """Write clean flat CSV containing exact raw-float ddof=1 means and SDs over the seeds, and per-seed rows."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = summary["regimes"]
    seeds = summary["seeds"]
    all_specs = METRIC_SPECS + COMPANION_METRIC_SPECS

    fieldnames = [
        "regime",
        "label",
        "seed",
        "row_type",
    ] + [m_key for m_key, _, _, _ in all_specs]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for reg in regimes:
            rs = summary["regime_summary"][reg]
            # Per-seed raw float rows
            for s in seeds:
                row: dict[str, Any] = {
                    "regime": reg,
                    "label": rs["label"],
                    "seed": int(s),
                    "row_type": "per_seed",
                }
                for m_key, _, _, _ in all_specs:
                    row[m_key] = repr(float(rs["metrics"][m_key]["per_seed"][str(s)]))
                writer.writerow(row)
            # Summary mean & ddof=1 SD rows
            row_m: dict[str, Any] = {
                "regime": reg,
                "label": rs["label"],
                "seed": "mean",
                "row_type": "mean",
            }
            row_sd: dict[str, Any] = {
                "regime": reg,
                "label": rs["label"],
                "seed": "sd_ddof1",
                "row_type": "sd_ddof1",
            }
            for m_key, _, _, _ in all_specs:
                row_m[m_key] = repr(float(rs["metrics"][m_key]["mean"]))
                row_sd[m_key] = repr(float(rs["metrics"][m_key]["sd_ddof1"]))
            writer.writerow(row_m)
            writer.writerow(row_sd)


def generate_phase2_figure(summary: dict[str, Any], fig_path: Path) -> None:
    """Generate publication-grade 2x3 multi-panel Phase-2 ablation figure (mean +/- 1 SD ddof=1 + seed dots)."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = summary["regimes"]
    seeds = summary["seeds"]
    n_seeds = len(seeds)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8), dpi=220)
    fig.subplots_adjust(
        left=0.06, right=0.985, top=0.865, bottom=0.09, wspace=0.28, hspace=0.38
    )

    # Row 1: 3 Trajectory Panels (mean +/- 1 SD ddof=1 across the matched seeds)
    traj_panels = [
        (axes[0, 0], "archive_rbf_gram_erank", "(A) Archive RBF Gram eRank (↑)", "RBF Gram eRank"),
        (axes[0, 1], "archive_koleo_entropy", "(B) Archive KoLeo Entropy (↑)", "KoLeo Entropy (nats)"),
        (axes[0, 2], "lag10_revisit_rate", "(C) Lag-10 Revisit Rate (↓, cos > 0.95)", "Lag-10 Revisit Rate"),
    ]
    for ax, metric_prefix, title, ylabel in traj_panels:
        for reg in regimes:
            traj = summary["regime_summary"][reg]["trajectory"]
            xs = np.array([pt["gen"] + 1 for pt in traj], dtype=float)
            ym = np.array([pt[f"{metric_prefix}_mean"] for pt in traj], dtype=float)
            ys = np.array([pt[f"{metric_prefix}_sd"] for pt in traj], dtype=float)
            color = REGIME_COLORS[reg]
            lw = 2.4 if reg == "full_frozen_batchbald" else 1.65
            zord = 5 if reg == "full_frozen_batchbald" else 3
            ax.plot(xs, ym, label=REGIME_LABELS[reg], color=color, linewidth=lw, zorder=zord)
            ax.fill_between(
                xs,
                ym - ys,
                ym + ys,
                color=color,
                alpha=0.14 if reg == "full_frozen_batchbald" else 0.09,
                linewidth=0.0,
                zorder=zord - 1,
            )
        if metric_prefix == "lag10_revisit_rate":
            ax.axhline(0.01, color="#444444", linestyle="--", linewidth=1.0, alpha=0.85, label="H1 Gate (< 0.01)")
            # Zoomed inset in lower-right empty whitespace (zero overlap with LLM-as-Judge curve!)
            ax_ins = ax.inset_axes([0.46, 0.14, 0.50, 0.42])
            for reg in regimes:
                if reg == "llm_as_judge":
                    continue
                traj = summary["regime_summary"][reg]["trajectory"]
                xs_i = np.array([pt["gen"] + 1 for pt in traj], dtype=float)
                ym_i = np.array([pt[f"{metric_prefix}_mean"] for pt in traj], dtype=float)
                color_i = REGIME_COLORS[reg]
                lw_i = 2.0 if reg == "full_frozen_batchbald" else 1.35
                ax_ins.plot(xs_i, ym_i, color=color_i, linewidth=lw_i)
            ax_ins.axhline(0.01, color="#444444", linestyle="--", linewidth=0.9, alpha=0.85)
            ax_ins.set_ylim(-0.002, 0.045)
            ax_ins.set_title("Zoom (4 non-LLM arms)", fontsize=7.5, pad=3)
            ax_ins.tick_params(labelsize=7.0)
            ax_ins.grid(True, linestyle=":", alpha=0.35)
        ax.set_title(title, pad=8)
        ax.set_xlabel("Outer Generation")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.35)

    # Row 2: 3 Final-Metric Paired Summary Bars (mean +/- 1 SD ddof=1) + Individual Seed Dots
    bar_panels = [
        (
            axes[1, 0],
            "archive_vendi_score",
            "(D) Final Archive Vendi Score (q=1) (↑)",
            "Vendi Score (cosine)",
        ),
        (
            axes[1, 1],
            "mean_v_eot",
            "(E) Mean Selected EoT Jitter V_EoT (↓)",
            "RKHS V_EoT (Frozen Space)",
        ),
        (
            axes[1, 2],
            "occupied_valid_niches",
            "(F) Occupied Valid Concept Niches (↑)",
            "Valid Niches (M=256 Bank)",
        ),
    ]
    x_pos = np.arange(len(regimes), dtype=float)
    dot_offsets = np.linspace(-0.16, 0.16, max(1, n_seeds))

    for ax, m_key, title, ylabel in bar_panels:
        means = [float(summary["regime_summary"][r]["metrics"][m_key]["mean"]) for r in regimes]
        sds = [float(summary["regime_summary"][r]["metrics"][m_key]["sd_ddof1"]) for r in regimes]
        colors = [REGIME_COLORS[r] for r in regimes]

        bars = ax.bar(
            x_pos,
            means,
            yerr=sds,
            width=0.60,
            color=colors,
            alpha=0.80,
            edgecolor="#222222",
            linewidth=0.8,
            capsize=4,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222", "capthick": 1.0},
            zorder=2,
        )
        # Overlay individual matched-seed dots
        for r_idx, reg in enumerate(regimes):
            per_s = [float(summary["regime_summary"][reg]["metrics"][m_key]["per_seed"][str(s)]) for s in seeds]
            ax.scatter(
                x_pos[r_idx] + dot_offsets[: len(per_s)],
                per_s,
                s=22,
                color="#111111",
                facecolor="white",
                edgecolor="#111111",
                linewidth=0.9,
                zorder=4,
            )

        # Clean non-overlapping numeric annotations above error bars
        y_vals_top = [m + s for m, s in zip(means, sds)]
        all_dots = [
            float(summary["regime_summary"][r]["metrics"][m_key]["per_seed"][str(s)])
            for r in regimes
            for s in seeds
        ]
        ymax = max(max(y_vals_top, default=1.0), max(all_dots, default=1.0))
        ymin = min(0.0, min(all_dots, default=0.0))
        yrange = max(1e-6, ymax - ymin)
        ax.set_ylim(ymin, ymax + 0.19 * yrange)

        for r_idx, (bar, m_val, sd_val) in enumerate(zip(bars, means, sds)):
            top_pt = max(
                m_val + sd_val,
                max(
                    float(summary["regime_summary"][regimes[r_idx]]["metrics"][m_key]["per_seed"][str(s)])
                    for s in seeds
                ),
            )
            fmt = f"{m_val:.4f}" if m_key == "mean_v_eot" else f"{m_val:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_pt + 0.03 * yrange,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold" if r_idx == 0 else "normal",
                color="#111111",
            )

        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([REGIME_SHORT[r] for r in regimes])
        ax.grid(True, axis="y", linestyle=":", alpha=0.35)

    # Single shared top legend (zero overlap with subplot titles!)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=len(regimes),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        columnspacing=1.2,
    )

    fig.suptitle(
        f"Phase 2 (Table 2 / H1): Epistemic Observer & Anisotropy Ablation — Tier-1 Gemma-3-1B + Gemma Scope 2 "
        f"({n_seeds} Matched Seeds, {summary['outer_gens']} Gens, Mean ± 1 SD ddof=1)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def write_phase2_report(summary: dict[str, Any], report_path: Path) -> None:
    """Write complete publication-grade Markdown report dynamically derived from summary.json."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = summary["regimes"]
    seeds = summary["seeds"]
    n_s = len(seeds)
    ta = summary["teacher_artifact"]
    lex = summary["lexicon_screening"]
    verdict = summary["h1_verdict"]

    def _pm(m_dict: dict[str, Any], dec: int) -> str:
        return f"{float(m_dict['mean']):.{dec}f} ± {float(m_dict['sd_ddof1']):.{dec}f}"

    lines: list[str] = [
        "# Phase 2 Report (Table 2 / Hypothesis H1): Epistemic Observer & Anisotropy Ablation",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Frozen Teacher:** `{ta['model_id']}` (`L{ta['hook_layer']}`, `{ta['hook_site']}`, Trunc `{ta['hook_layer'] + 1}L`, BF16, KV-cached `V=2` EoT + Tail-Continuation Top-16 exact bandpass NLL) + `{summary['config']['teacher']['sae_repo_id']}` (`16k` `{ta['sae_kind']}`, `apply_b_dec_to_input={ta['apply_b_dec_to_input']}`, `M={ta['num_pos_sae']}` curated pos / `A={ta['total_neg_controls']}` neg controls)",
        f"- **Reused Phase-0 Artifact (Read-Only):** `{summary['artifacts']['phase0_artifact_pt']}` (`d_white={ta['d_white']}`, `r_rogue={ta['r_rogue']}`, `eta={ta['eta_shrinkage']}`, chordal quantiles=`{[round(q, 4) for q in ta['chordal_quantiles']]}`)",
        f"- **Track-2 Substrate & Disjoint Lexicon:** `ConceptDAG` (`max_nodes={summary['config']['substrate']['max_nodes']}`, `max_depth={summary['config']['substrate']['max_depth']}`); `AtomicLexicon.default()` screened strictly disjoint against `{lex['num_target_triggers']}` target SAE trigger tokens -> **`{lex['total_retained']}/{lex['total_original']}` retained** (`{lex['total_removed']}` removed: exact=`{lex['removed_reason_counts']['exact']}`, stem=`{lex['removed_reason_counts']['stem']}`, prefix=`{lex['removed_reason_counts']['prefix']}`; `verify_disjoint() == {summary['lexicon_verify_disjoint']}`)",
        f"- **Protocol:** `{n_s}` matched seeds `{seeds}` × `{summary['outer_gens']}` gens (`pop={summary['outer_pop']}`, `M_par={summary['outer_parents']}`, `mode=flat_branching`, `rank_by=u_detail_eot`, `tau_dup=0.995`) = **`{summary['total_evals_grand']:,}` total evals** across `{len(regimes) * n_s}` runs (`{summary['total_wall_time_s_grand'] / 60.0:.2f} min` cumulative CPU wall time on 6 pinned threads).",
        f"- **Hypothesis H1 / Phase 2 Verdict:** **`{verdict['status']}`**",
        code_line(summary["code_of_runs"]),
        "",
        "---",
        "",
        f"## 1. Table 2 — {n_s}-Seed Epistemic Observer & Anisotropy Ablation (`Mean ± 1 SD`, `ddof=1`)",
        "",
        "`eRank`, `Vendi`, `KoLeo` and `Sem. Entropy` are taken over the archived texts and depend on their number, given in the first column; Section 1b compares the archives at equal size.",
        "",
        "| Epistemic Regime | Archive Texts | Archive `eRank` (↑) | RBF Gram `eRank` (↑) | `Vendi (q=1)` (↑) | `KoLeo` (↑) | `Sem. Entropy` (↑) | Lag-10 Revisit (↓) | Mean `V_EoT` (↓) | Valid Niches (↑) | Max `u_detail` (↑) | Top-8 `u_detail` (↑) | DAG Nodes / Depth | Wall / Run (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for reg in regimes:
        ms = summary["regime_summary"][reg]["metrics"]
        lines.append(
            f"| **{REGIME_LABELS[reg]}** (`{reg}`) "
            f"| `{_pm(ms['total_niche_elites'], 1)}` "
            f"| `{_pm(ms['archive_cov_erank'], 2)}` "
            f"| `{_pm(ms['archive_rbf_gram_erank'], 2)}` "
            f"| `{_pm(ms['archive_vendi_score'], 2)}` "
            f"| `{_pm(ms['archive_koleo_entropy'], 4)}` "
            f"| `{_pm(ms['archive_semantic_entropy'], 4)}` "
            f"| `{_pm(ms['lag10_revisit_rate'], 5)}` "
            f"| `{_pm(ms['mean_v_eot'], 5)}` "
            f"| `{_pm(ms['occupied_valid_niches'], 2)}` "
            f"| `{_pm(ms['max_u_detail_eot'], 4)}` "
            f"| `{_pm(ms['top8_mean_u_detail_eot'], 4)}` "
            f"| `{_pm(ms['final_mean_dag_nodes'], 1)}` / `{_pm(ms['final_mean_dag_depth'], 2)}` "
            f"| `{_pm(ms['wall_time_s'], 1)}` |"
        )

    # Companion Winner-Trajectory & Archive-V_EoT table (full fixed-N geometry cross-check)
    n_winners_per_run = int(summary["outer_gens"]) * int(summary["outer_parents"])
    lines.extend(
        [
            "",
            f"### Companion Fixed-Sample Winner-Trajectory Diagnostics (`N = {n_winners_per_run:,}` Selected Parents/Run in Common Frozen `S^{{127}}`)",
            "",
            "| Epistemic Regime | Winner `eRank` (↑) | Winner RBF `eRank` (↑) | Winner `Vendi` (↑) | Winner `KoLeo` (↑) | Winner `Sem. Ent.` (↑) | Archive Elites `V_EoT` (↓) | Mean Sel. Pairwise `cos` (↓) | Total Niche Elites |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for reg in regimes:
        ms = summary["regime_summary"][reg]["metrics"]
        lines.append(
            f"| `{reg}` "
            f"| `{_pm(ms['winner_cov_erank'], 2)}` "
            f"| `{_pm(ms['winner_rbf_gram_erank'], 2)}` "
            f"| `{_pm(ms['winner_vendi_score'], 2)}` "
            f"| `{_pm(ms['winner_koleo_entropy'], 4)}` "
            f"| `{_pm(ms['winner_semantic_entropy'], 4)}` "
            f"| `{_pm(ms['archive_mean_v_eot'], 5)}` "
            f"| `{_pm(ms['mean_pairwise_cos_selected'], 4)}` "
            f"| `{_pm(ms['total_niche_elites'], 1)}` |"
        )

    lines.extend(["", "## 1b. Archives at Equal Size", ""])
    lines.extend(equal_size_markdown(summary["archives_at_equal_size"], REGIME_LABELS))

    # Section 2: Paired comparisons
    lines.extend(
        [
            "",
            "---",
            "",
            f"## 2. Paired {n_s}-Seed Statistical Comparisons (`full_frozen_batchbald` vs. Each Baseline)",
            "",
            f"Exact `k/{n_s}` paired win/tie counts, exact `2^{n_s} = {2**n_s}` two-sided/one-sided sign-flip permutation `p`-values, paired-t 95% intervals on `(Full - Baseline)`, and exact raw-float ratios.",
            "",
        ]
    )

    key_paired_metrics = [
        ("archive_cov_erank", "Archive eRank (↑)", 3),
        ("archive_rbf_gram_erank", "RBF Gram eRank (↑)", 3),
        ("archive_vendi_score", "Vendi Score (↑)", 3),
        ("archive_koleo_entropy", "Archive KoLeo (↑)", 4),
        ("archive_semantic_entropy", "Semantic Entropy (↑)", 4),
        ("lag10_revisit_rate", "Lag-10 Revisit (↓)", 5),
        ("mean_v_eot", "Mean V_EoT (↓)", 5),
        ("occupied_valid_niches", "Occupied Niches (↑)", 2),
        ("max_u_detail_eot", "Max u_detail (↑)", 4),
        ("top8_mean_u_detail_eot", "Top-8 u_detail (↑)", 4),
        ("winner_koleo_entropy", "Winner KoLeo (↑)", 4),
        ("winner_rbf_gram_erank", "Winner RBF eRank (↑)", 3),
    ]

    for base_reg in regimes:
        if base_reg == "full_frozen_batchbald":
            continue
        comp_key = f"full_frozen_batchbald_vs_{base_reg}"
        cd = summary["paired_comparisons"][comp_key]
        lines.extend(
            [
                f"### `full_frozen_batchbald` vs. `{base_reg}` ({REGIME_LABELS[base_reg]})",
                "",
                "| Metric | Full Mean ± SD | Baseline Mean ± SD | Mean Diff (`Full - Base`) | Wins / Ties | Raw Ratio (`Full/Base`) | Exact `p_two` / `p_one` | Paired-t 95% CI (`Full - Base`) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mk, mlbl, dec in key_paired_metrics:
            st = cd[mk]
            ratio_s = f"{st['ratio_a_over_b']:.4f}×" if math.isfinite(st["ratio_a_over_b"]) else "inf"
            lines.append(
                f"| {mlbl} "
                f"| `{st['a_mean']:.{dec}f} ± {st['a_sd']:.{dec}f}` "
                f"| `{st['b_mean']:.{dec}f} ± {st['b_sd']:.{dec}f}` "
                f"| `{st['diff_mean']:+.{dec}f}` "
                f"| `{st['a_wins']}/{st['n']}` (`{st['ties']}` ties) "
                f"| `{ratio_s}` "
                f"| `{st['p_two_sided']:.4f}` / `{st['p_one_sided']:.4f}` "
                f"| `[{st['ci95_diff_lo']:.{dec}f}, {st['ci95_diff_hi']:.{dec}f}]` |"
            )
        lines.append("")

    # Section 3: Brutally Honest Hypothesis H1 / Phase 2 Go/No-Go Verdict
    lines.extend(
        [
            "---",
            "",
            "## 3. Brutally Honest Hypothesis H1 / Phase 2 Go/No-Go Verdict",
            "",
            f"- **Status:** **`{verdict['status']}`**",
            f"- **Headline:** {verdict['headline']}",
            "",
            "### Gate-by-Gate Audit (`00_MASTER_RESEARCH_PLAN.md` §5.2–5.3)",
        ]
    )
    for note in verdict["notes"]:
        lines.append(f"- {note}")
    if verdict["kill_triggers"]:
        lines.extend(["", "### Kill-Criterion Checks Fired"])
        for kt in verdict["kill_triggers"]:
            lines.append(f"- **TRIGGERED:** {kt}")
    else:
        lines.append("- **Kill Criteria Fired:** `0` (all H1 refutation triggers clear).")

    # Regime-specific mechanistic notes
    onl_extra = summary["regime_summary"].get("online_whitened_rff", {}).get("extra_diagnostics", {})
    llm_extra = summary["regime_summary"].get("llm_as_judge", {}).get("extra_diagnostics", {})
    lines.extend(["", "### Mechanistic Diagnostics"])
    if onl_extra:
        lines.append(
            f"- **Online-Whitened RFF (`online_whitened_rff`):** Executed `{onl_extra.get('online_num_refits_mean', 0.0):.1f}` PCA/shrinkage refits per run (every 15 gens without transporting `Lambda_t`; per-seed refits: `{onl_extra.get('online_num_refits_per_seed', [])}`)."
        )
    if llm_extra:
        m_st = llm_extra.get("judge_last_mean_margin_stats", {})
        lines.append(
            f"- **LLM-as-Judge (`llm_as_judge`):** Final rolling-window log-prob rubric margin `mean ± SD = {m_st.get('mean', 0.0):.4f} ± {m_st.get('sd_ddof1', 0.0):.4f}`, final cached prompt prefix tokens per seed: `{llm_extra.get('judge_cached_prefix_tokens_per_seed', [])}`."
        )
        contents = llm_extra.get("judge_prompt_contents_per_seed", [])
        if contents and all(contents):
            lines.append(
                f"- **Judge prompt at the end of the run:** whole history items `{[c['whole_items_in_prompt'] for c in contents]}` of `{[c['history_items'] for c in contents]}`; rubric still in the prompt: `{[c['rubric_in_prompt'] for c in contents]}`."
            )
    lines.append(
        f"- **Lexicon Disjointness Screening:** Removed `{lex['total_removed']}` overlapping primitives (`{', '.join(lex['removed_symbol_ids'][:12])}`"
        + (f", ... +{len(lex['removed_symbol_ids']) - 12} more" if len(lex["removed_symbol_ids"]) > 12 else "")
        + f"), retaining `{lex['total_retained']}` primitives across slots `{lex['retained_by_slot']}` with `verify_disjoint() == True`."
    )

    # Dynamic mechanistic interpretation of what passed vs. what failed
    c_raw = summary["paired_comparisons"].get("full_frozen_batchbald_vs_raw_unwhitened_rff", {})
    c_onl = summary["paired_comparisons"].get("full_frozen_batchbald_vs_online_whitened_rff", {})
    c_knn = summary["paired_comparisons"].get("full_frozen_batchbald_vs_whitened_asal_knn", {})
    c_llm = summary["paired_comparisons"].get("full_frozen_batchbald_vs_llm_as_judge", {})
    if c_raw and c_onl and c_knn and c_llm:
        def _w(comp: dict[str, Any], key: str) -> str:
            return f"{comp[key]['a_wins']}/{comp[key]['n']}"

        def _fold(comp: dict[str, Any], key: str, dec: int = 2) -> str:
            """How many times lower, or higher, the full observer is than the baseline."""
            r = comp[key]["ratio_b_over_a"]
            return f"`{r:.{dec}f}x` lower" if r >= 1.0 else f"`{comp[key]['ratio_a_over_b']:.{dec}f}x` higher"

        def _p1(comp: dict[str, Any], key: str) -> str:
            d = comp.get(key, {})
            pv = d.get("sign_flip_p_one", d.get("p_one_sided"))
            return f"{pv:.4f}" if pv is not None else "N/A"

        lines.extend(
            [
                "",
                "### Candid Mechanistic Diagnosis (Computed Dynamically)",
                (
                    f"- **Lag-10 Revisit & EoT Jitter:** "
                    f"`full_frozen_batchbald` Lag-10 revisit = `{c_raw['lag10_revisit_rate']['a_mean']:.5f}` vs. "
                    f"Raw `{c_raw['lag10_revisit_rate']['b_mean']:.5f}` ({_fold(c_raw, 'lag10_revisit_rate')}, `{_w(c_raw, 'lag10_revisit_rate')}`), "
                    f"Online `{c_onl['lag10_revisit_rate']['b_mean']:.5f}` ({_fold(c_onl, 'lag10_revisit_rate')}, `{_w(c_onl, 'lag10_revisit_rate')}`), "
                    f"ASAL k-NN `{c_knn['lag10_revisit_rate']['b_mean']:.5f}` ({_fold(c_knn, 'lag10_revisit_rate')}, `{_w(c_knn, 'lag10_revisit_rate')}`), "
                    f"LLM-as-Judge `{c_llm['lag10_revisit_rate']['b_mean']:.5f}` ({_fold(c_llm, 'lag10_revisit_rate', 1)}, `{_w(c_llm, 'lag10_revisit_rate')}`). "
                    f"Vs. `online_whitened_rff`: Archive RBF Gram eRank `{c_onl['archive_rbf_gram_erank']['ratio_a_over_b']:.2f}x` (`{_w(c_onl, 'archive_rbf_gram_erank')}`), "
                    f"Vendi `{c_onl['archive_vendi_score']['ratio_a_over_b']:.2f}x` (`{_w(c_onl, 'archive_vendi_score')}`), "
                    f"Archive KoLeo (`{_w(c_onl, 'archive_koleo_entropy')}`). "
                    f"EoT jitter `V_EoT` vs. Raw: `{c_raw['mean_v_eot']['ratio_b_over_a']:.2f}x` (`{_w(c_raw, 'mean_v_eot')}`), vs. ASAL k-NN: `{c_knn['mean_v_eot']['ratio_b_over_a']:.2f}x` (`{_w(c_knn, 'mean_v_eot')}`)."
                ),
                (
                    f"- **Archive Breadth vs. `raw_unwhitened_rff`:** "
                    f"Winner-Trajectory KoLeo diff `{c_raw['winner_koleo_entropy']['diff_mean']:+.2f}` nats (`{_w(c_raw, 'winner_koleo_entropy')}`, `p_one={_p1(c_raw, 'winner_koleo_entropy')}`), "
                    f"Archive RBF Gram eRank `{c_raw['archive_rbf_gram_erank']['a_mean']:.2f}` vs `{c_raw['archive_rbf_gram_erank']['b_mean']:.2f}` (`{_w(c_raw, 'archive_rbf_gram_erank')}`), "
                    f"Archive Vendi `{c_raw['archive_vendi_score']['a_mean']:.2f}` vs `{c_raw['archive_vendi_score']['b_mean']:.2f}` (`{_w(c_raw, 'archive_vendi_score')}`), "
                    f"Occupied Valid Niches `{c_raw['occupied_valid_niches']['a_mean']:.1f}` vs `{c_raw['occupied_valid_niches']['b_mean']:.1f}` (`{_w(c_raw, 'occupied_valid_niches')}`), "
                    f"Archive KoLeo (`{_w(c_raw, 'archive_koleo_entropy')}`)."
                ),
                (
                    f"- **Archive vs. Winner KoLeo (`whitened_asal_knn`):** "
                    f"Winner KoLeo diff `{c_knn['winner_koleo_entropy']['diff_mean']:+.2f}` nats (`{_w(c_knn, 'winner_koleo_entropy')}`, `p_one={_p1(c_knn, 'winner_koleo_entropy')}`), "
                    f"Archive KoLeo `{c_knn['archive_koleo_entropy']['a_mean']:.4f}` vs `{c_knn['archive_koleo_entropy']['b_mean']:.4f}` (`{_w(c_knn, 'archive_koleo_entropy')}`)."
                ),
            ]
        )

    # Section 4: Sample Evolved Propositions (Seed 42 Top-5 per Regime)
    s42 = summary["seed42_sample_elites"]
    lines.extend(
        [
            "",
            "---",
            "",
            f"## 4. Sample Realized Top-{s42['top_k']} Elite Propositions (Seed `{s42['seed']}`)",
            "",
        ]
    )
    for reg in regimes:
        elites = s42["by_regime"].get(reg, [])
        lines.append(f"### {REGIME_LABELS[reg]} (`{reg}`)")
        if not elites:
            lines.append("- *(No valid niche elites archived.)*")
        else:
            for e in elites:
                lines.append(
                    f"{e['rank']}. **[{e['concept_label']}]** "
                    f"(`u_detail={e['u_detail_eot']:.4f}`, `margin={e['margin_eot']:.4f}`, "
                    f"`r_nat={e['r_nat']:.3f}`, gen `{e['generation']}`, "
                    f"`{e['num_nodes']}N/{e['max_depth']}D`): \"{e['text']}\""
                )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 5. Artifacts (Repo-Relative POSIX Paths, Zero Privacy Leaks)",
            f"- Config: `{summary['artifacts']['config_yaml']}`",
            f"- Summary JSON: `{summary['artifacts']['summary_json']}`",
            f"- Summary CSV: `{summary['artifacts']['summary_csv']}`",
            f"- Publication Figure: `{summary['artifacts']['figure_png']}`",
            f"- Per-Run Checkpoints: `{summary['artifacts']['runs_dir']}/`",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 (Table 2 / H1) Epistemic Observer & Anisotropy Ablation Runner."
    )
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--resume", action="store_true", help="Resume from saved per-(regime, seed) checkpoints.")
    parser.add_argument("--report-only", action="store_true", help="Skip evolution and regenerate summary/CSV/figure/report from checkpoints.")
    parser.add_argument("--report-dir", type=str, default=None, help="With --report-only: write the summary, figure and report into this folder and leave the folder of the runs as it is.")
    parser.add_argument("--skip-figure", action="store_true", help="Skip matplotlib figure rendering.")
    parser.add_argument("--probe", action="store_true", help="Run a quick 5-gen Seed-42 timing & sanity probe into outputs/paper2/phase2_observer/probe/ without touching main runs/.")
    parser.add_argument("--gens", type=int, default=None, help="Override outer_gens.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list.")
    parser.add_argument("--regimes", type=str, nargs="+", default=None, help="Override regime list.")
    args = parser.parse_args()
    if args.report_dir is not None and not args.report_only:
        parser.error("--report-dir needs --report-only")
    return args


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = REPO_ROOT / str(cfg["experiment"]["output_dir"])
    if args.probe:
        out_dir = out_dir / "probe"
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (args.seeds if args.seeds is not None else ([42] if args.probe else cfg["experiment"]["seeds"]))]
    regimes = [str(r) for r in (args.regimes if args.regimes is not None else cfg["experiment"]["regimes"])]
    target_gens = int(args.gens) if args.gens is not None else (5 if args.probe else int(cfg["evolution"]["outer_gens"]))
    target_pop = int(cfg["evolution"]["outer_pop"])

    # 1. Load verified Phase-0 Tier-1 whitening & curated concept bank (strictly read-only!)
    artifact_path = REPO_ROOT / str(cfg["teacher"]["artifact_pt"])
    whitening, concept_bank, artifact_meta = load_frozen_whitening_and_bank(artifact_path)
    record = code_record(REPO_ROOT, artifact_path)

    # 2. Screen AtomicLexicon.default() strictly disjoint from target SAE trigger lemmas
    triggers = collect_trigger_tokens_from_bank(concept_bank.pos_top_tokens)
    screened_lexicon = screen_lexicon_against_targets(
        AtomicLexicon.default(),
        triggers,
        min_prefix_len=int(cfg["substrate"]["min_prefix_len"]),
    )
    if not screened_lexicon.verify_disjoint():
        raise AssertionError("FATAL: Screened lexicon failed verify_disjoint() check!")
    lex_summary = screened_lexicon.screening_summary()
    print(
        f"[Phase 2] Loaded Tier-1 artifact ({artifact_meta['model_id']}, d_white={artifact_meta['d_white']}, "
        f"M={artifact_meta['num_pos_sae']}, A={artifact_meta['total_neg_controls']}) | "
        f"Screened lexicon: {lex_summary['total_retained']}/{lex_summary['total_original']} retained "
        f"({lex_summary['total_removed']} removed, verify_disjoint=True)",
        flush=True,
    )

    # 3. Check existing checkpoints and execute missing (regime, seed) runs (fingerprint-gated, A2)
    def _p2_run_fp(reg_name: str, seed_val: int) -> str:
        raw = json.dumps(
            {
                "regime": str(reg_name),
                "seed": int(seed_val),
                "outer_gens": int(target_gens),
                "outer_pop": int(target_pop),
                "cfg": cfg,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    runs_by_regime: dict[str, dict[int, dict[str, Any]]] = {r: {} for r in regimes}
    pending_jobs: list[tuple[str, int, Path]] = []

    for reg in regimes:
        for s in seeds:
            ckpt_p = runs_dir / f"{reg}_seed{s}.json"
            if (args.resume or args.report_only) and ckpt_p.exists():
                with open(ckpt_p, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                fp_ok = (
                    True
                    if args.report_only
                    else (loaded.get("config_fingerprint") == _p2_run_fp(reg, int(s)))
                )
                if (
                    fp_ok
                    and loaded.get("status") == "completed"
                    and loaded.get("regime") == reg
                    and int(loaded.get("seed", -1)) == int(s)
                    and int(loaded.get("outer_gens", -1)) == int(target_gens)
                    and int(loaded.get("outer_pop", -1)) == int(target_pop)
                ):
                    runs_by_regime[reg][int(s)] = loaded
                    print(
                        f"[Phase 2] RESUMED cached checkpoint: {reg}_seed{s}.json "
                        f"({loaded['metrics']['wall_time_s']:.1f}s)",
                        flush=True,
                    )
                    continue
            pending_jobs.append((reg, int(s), ckpt_p))

    if args.report_only and pending_jobs:
        missing_str = ", ".join(f"{r}:seed{s}" for r, s, _ in pending_jobs)
        raise RuntimeError(f"--report-only requested, but checkpoints missing: {missing_str}")

    if pending_jobs:
        t_load = time.perf_counter()
        encoder, eot, adapter = build_teacher_stack(cfg, whitening, concept_bank)
        print(
            f"[Phase 2] Teacher stack loaded in {time.perf_counter() - t_load:.2f}s "
            f"(threads={torch.get_num_threads()}, interop={torch.get_num_interop_threads()}, "
            f"dtype={encoder.dtype}, pending_runs={len(pending_jobs)})",
            flush=True,
        )
        for job_idx, (reg, s, ckpt_p) in enumerate(pending_jobs, start=1):
            print(
                f"\n--- [Phase 2 Job {job_idx}/{len(pending_jobs)}] regime={reg}, seed={s} ---",
                flush=True,
            )
            payload = run_single_regime_seed(
                regime=reg,
                seed=s,
                cfg=cfg,
                encoder=encoder,
                eot=eot,
                adapter=adapter,
                whitening=whitening,
                screened_lexicon=screened_lexicon,
                outer_gens_override=target_gens,
            )
            payload["config_fingerprint"] = _p2_run_fp(reg, int(s))
            payload["code_record"] = record
            payload["archive_vectors_file"] = save_archive_vectors(ckpt_p, payload.pop("archive_vectors"))
            _atomic_write_json(ckpt_p, payload)
            runs_by_regime[reg][int(s)] = payload

    if args.report_dir is not None:
        out_dir = (REPO_ROOT / args.report_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

    # 4. Aggregate the seeds, write CSV/JSON/Figure/Report, and verify zero path leaks
    summary = aggregate_phase2_results(
        runs_by_regime=runs_by_regime,
        seeds=seeds,
        regimes=regimes,
        cfg=cfg,
        artifact_meta=artifact_meta,
        lexicon_summary=lex_summary,
        out_dir=out_dir,
        config_path=cfg_path,
        archives=load_archive_vectors(runs_dir, runs_by_regime),
    )
    if len(summary["code_of_runs"]) > 1:
        print(f"[Phase 2] {code_line(summary['code_of_runs'])}", flush=True)
    summary["artifacts"]["runs_dir"] = _repo_rel_posix(runs_dir)  # with --report-dir not below out_dir

    if not args.skip_figure:
        fig_path = out_dir / "figures" / "phase2_observer_ablation.png"
        generate_phase2_figure(summary, fig_path)
        print(f"[Phase 2] Saved publication figure: {_repo_rel_posix(fig_path)}", flush=True)

    summary_csv_path = out_dir / "summary.csv"
    write_summary_csv(summary, summary_csv_path)

    report_path = out_dir / "PHASE2_OBSERVER_REPORT.md"
    write_phase2_report(summary, report_path)

    summary_json_path = out_dir / "summary.json"
    _atomic_write_json(summary_json_path, summary)

    # Final strict zero-leak verification over all output files
    leak_audit = _assert_zero_path_leaks(out_dir)
    summary["zero_leak_audit"] = leak_audit
    _atomic_write_json(summary_json_path, summary)
    _assert_zero_path_leaks(out_dir)

    print(
        f"\n[Phase 2] COMPLETE | Verdict: {summary['h1_verdict']['status']} | "
        f"Total evals={summary['total_evals_grand']:,} | "
        f"Cumulative wall={summary['total_wall_time_s_grand']:.1f}s | "
        f"Zero-leak audit={leak_audit}",
        flush=True,
    )


if __name__ == "__main__":
    main()

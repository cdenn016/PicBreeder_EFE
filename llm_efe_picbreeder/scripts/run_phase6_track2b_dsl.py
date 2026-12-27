"""Phase 6 / Track 2B (Substrate B2): Zero-Template Executable Program AST-DAG Benchmark.

Runs the full 5-seed (`[42, 137, 256, 512, 1024]`) 4-arm comparative study on frozen
`Gemma-3-1B (L17)` + `Gemma Scope 2 (16k JumpReLU)` reusing
`outputs/shared/phase0_sanity_gemma3_1b/whitening_and_concepts.pt` read-only:
  1. `cascading_ast_stitch` — Two-Timescale Cascading Exaptation + `Stitch` sub-AST macros
  2. `flat_ast_branching`   — Flat Branching EFE (0 bursts, 100% exact eval & V=2 parity)
  3. `direct_goal_ast`      — Fixed-Goal Direct AST Evolution (lambda_epi=0, paired target)
  4. `random_ast_null`      — Matched-node/depth random executable ASTs (zero evolution)

Includes:
  - Strict 6-thread Zen 5 CCD pinning (`OMP/MKL/OPENBLAS=6`, `interop=1`, `USE_TF=0`, BF16);
  - Mandatory AST alpha-renaming + commutative operand flip + execution seed-jitter EoT
    (`V=2` exact parity evolution, `V_audit=5` out-of-sample audit, `trace_only` verification);
  - Continuous parameter `theta_const` sweeps (`S=11` steps, Top-3 elites/seed = 15 elites/arm)
    measuring smoothness, curvature, RKHS jitter, and Eq. (M9) `Fact(r)`;
  - 5-step decoder-grounded ISTA sparse-coding admission check;
  - Held-out cross-family DiffMean transfer audit onto cached `EleutherAI/pythia-160m` and
    `openai-community/gpt2`;
  - Atomic resumable per-run JSON checkpoints (`--resume`), publication figure, `summary.json`,
    `summary.csv`, `PHASE6_TRACK2B_DSL_REPORT.md`, and zero privacy/path leaks.
"""

from __future__ import annotations

import os

# CRITICAL: Pin strictly to 6 physical cores (shared Ryzen 9 9900X) & suppress TF BEFORE torch import
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    CrossFamilyTransferAuditor,
    split_null_reference_texts,
    ista_sparse_code_check,
)
from llm_efe_picbreeder.diagnostics.h4_gates import null_pass_rate, required_wins
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    compute_diversity_suite,
    lag_revisit_rate,
    multi_view_fp_report,
    paired_seed_stats,
    summarize_seeds,
)
from llm_efe_picbreeder.diagnostics.run_records import code_line, code_record, group_by_code
from llm_efe_picbreeder.diagnostics.ufr_suite import compute_fact_r
from llm_efe_picbreeder.engine.branching_archive import SymmetricConceptArchive
from llm_efe_picbreeder.engine.cascading_exaptation import (
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2SubstrateHooks,
    compute_matched_flat_generations,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2b_dsl import (
    ASTMacroLibrary,
    DEFAULT_SEED_SHIFTS_V5,
    ExecValidityConfig,
    ProgramAST,
    ProgramASTConfig,
    ProgramInnovationTracker,
    ProgramSpeciator,
    Track2BAlphaEoTEvaluator,
    check_zero_english_and_literals,
    compute_ast_mdl_stats,
    create_initial_program_ast,
    create_random_matched_program_ast,
    execute_program_ast,
    extract_ast_macros,
    make_clean_concept_labels,
    mutate_program_ast,
    rebase_ast_to_tracker,
    render_program_phenotype,
    reproduce_program_population,
    rewrite_ast_with_macros,
    structural_view_seed,
    validate_program_ast,
)
from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    DiffMeanProbeBank,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    compute_rkhs_eot_variance,
    compute_u_eot_sd,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder, encoder_options
from llm_efe_picbreeder.teacher.pure_sae import load_gemma_scope2_sae
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PKG_ROOT / "configs" / "phase6_track2b_dsl.yaml"

ALL_ARMS: tuple[str, ...] = (
    "cascading_ast_stitch",
    "flat_ast_branching",
    "direct_goal_ast",
    "random_ast_null",
)

ARM_DISPLAY: dict[str, str] = {
    "cascading_ast_stitch": "Cascading AST + Stitch",
    "flat_ast_branching": "Flat Branching AST",
    "direct_goal_ast": "Direct-Goal AST",
    "random_ast_null": "Random AST Null",
}


# ---------------------------------------------------------------------------
# Repo-Relative Path Hygiene, Atomic I/O & Zero-Leak Scanner
# ---------------------------------------------------------------------------


def to_repo_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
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
        if p.suffix.lower() not in (".json", ".csv", ".md", ".yaml", ".yml", ".txt"):
            continue
        scanned += 1
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in patterns:
            if pat.search(txt):
                hits.append({"file": to_repo_rel_posix(p), "pattern": label})
    return {
        "scanned_files": scanned,
        "leak_count": len(hits),
        "hits": hits,
        "passed": len(hits) == 0,
    }


# ---------------------------------------------------------------------------
# Phase-0 Artifact Loading (Read-Only) & Clean Subword Filter
# ---------------------------------------------------------------------------


def load_phase0_whitening_and_bank(
    pt_path: Path,
) -> tuple[FrozenWhiteningProjection, CuratedConceptBank, dict[str, Any]]:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    whitening = FrozenWhiteningProjection.from_state_dict(ckpt["whitening_state_dict"])
    cb_d = ckpt["concept_bank"]

    neg_dm_d = cb_d.get("neg_diffmean_probes")
    neg_dm = (
        DiffMeanProbeBank(
            names=tuple(neg_dm_d["names"]),
            directions=neg_dm_d["directions"].detach().cpu().float(),
            null_means=neg_dm_d["null_means"].detach().cpu().float(),
            null_stds=neg_dm_d["null_stds"].detach().cpu().float(),
            kappa=float(neg_dm_d["kappa"]),
            b0=float(neg_dm_d["b0"]),
        )
        if neg_dm_d is not None
        else None
    )
    pos_dm_d = cb_d.get("pos_diffmean_probes")
    pos_dm = (
        DiffMeanProbeBank(
            names=tuple(pos_dm_d["names"]),
            directions=pos_dm_d["directions"].detach().cpu().float(),
            null_means=pos_dm_d["null_means"].detach().cpu().float(),
            null_stds=pos_dm_d["null_stds"].detach().cpu().float(),
            kappa=float(pos_dm_d["kappa"]),
            b0=float(pos_dm_d["b0"]),
        )
        if pos_dm_d is not None
        else None
    )
    bank = CuratedConceptBank(
        pos_sae_indices=cb_d["pos_sae_indices"].detach().cpu().long(),
        pos_scales=cb_d["pos_scales"].detach().cpu().float(),
        pos_frequencies=cb_d["pos_frequencies"].detach().cpu().float(),
        pos_top_tokens=[list(t) for t in cb_d["pos_top_tokens"]],
        neg_sae_indices=cb_d["neg_sae_indices"].detach().cpu().long(),
        neg_scales=cb_d["neg_scales"].detach().cpu().float(),
        pos_diffmean_probes=pos_dm,
        neg_diffmean_probes=neg_dm,
        stage_stats=dict(cb_d.get("stage_stats", {})),
    )
    meta = {
        "tier_name": str(ckpt.get("tier_name", "Tier 1 (Gemma-3-1B L17 + Gemma Scope 2 16k)")),
        "model_id": str(ckpt.get("model_id", "google/gemma-3-1b-pt")),
        "hook_layer": int(ckpt.get("hook_layer", 17)),
        "hook_site": str(ckpt.get("hook_site", "resid_post")),
        "raw_pos_concepts": int(bank.total_pos_concepts),
        "neg_sae_controls": int(bank.num_neg_sae),
        "whitening_d_out": int(whitening.d_out),
    }
    return whitening, bank, meta


@torch.inference_mode()
def filter_subword_concepts(
    bank: CuratedConceptBank,
    encoder: LLMTeacherSAEEncoder,
) -> tuple[CuratedConceptBank, dict[str, Any]]:
    """Filter obvious BPE suffix/fragment/char-spam SAE features cleanly in-script."""
    assert encoder.sae is not None and encoder.sae.W_dec is not None
    dec = encoder.sae.W_dec.detach().cpu().index_select(0, bank.pos_sae_indices)
    top_ids, _ = encoder.logit_lens_top_tokens(dec, top_k=5, batch_size=256)

    keep_indices: list[int] = []
    dropped_examples: list[dict[str, Any]] = []
    for i in range(bank.num_pos_sae):
        pieces = [encoder.tokenizer.convert_ids_to_tokens(int(tid)) for tid in top_ids[i].tolist()]
        word_init = sum(
            1
            for p in pieces
            if p
            and (p.startswith("\u2581") or p.startswith(" "))
            and len(p.strip("\u2581 ")) >= 3
            and p.strip("\u2581 ").isalpha()
        )
        has_spam = any(
            len(p) >= 6 and len(set(p.strip("\u2581 ").lower())) <= 2 for p in pieces if p
        )
        if word_init >= 3 and not has_spam:
            keep_indices.append(i)
        else:
            dropped_examples.append(
                {
                    "orig_idx": int(i),
                    "sae_id": int(bank.pos_sae_indices[i].item()),
                    "top_tokens": list(bank.pos_top_tokens[i][:4]),
                }
            )

    km = torch.tensor(keep_indices, dtype=torch.long)
    filtered = CuratedConceptBank(
        pos_sae_indices=bank.pos_sae_indices.index_select(0, km),
        pos_scales=bank.pos_scales.index_select(0, km),
        pos_frequencies=bank.pos_frequencies.index_select(0, km),
        pos_top_tokens=[list(bank.pos_top_tokens[i]) for i in keep_indices],
        neg_sae_indices=bank.neg_sae_indices,
        neg_scales=bank.neg_scales,
        pos_diffmean_probes=bank.pos_diffmean_probes,
        neg_diffmean_probes=bank.neg_diffmean_probes,
        stage_stats=dict(bank.stage_stats),
    )
    info = {
        "raw_pos_concepts": int(bank.num_pos_sae),
        "filtered_pos_concepts": int(filtered.num_pos_sae),
        "dropped_count": len(dropped_examples),
        "dropped_features": dropped_examples,
    }
    return filtered, info


def load_reference_corpus(n_ref: int = 320, seed: int = 42) -> tuple[list[str], str]:
    clean_re = re.compile(r"\s+")
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        download_mode="reuse_dataset_if_exists",
    )
    candidates: list[str] = []
    seen: set[str] = set()
    for row in ds:
        txt = row["text"].strip()
        if not txt or txt.startswith("="):
            continue
        txt = txt.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        txt = clean_re.sub(" ", txt).strip()
        if 90 <= len(txt) <= 340 and sum(c.isalpha() for c in txt) / max(1, len(txt)) > 0.72:
            key = txt[:60].lower()
            if key not in seen:
                seen.add(key)
                candidates.append(txt)
    if len(candidates) >= n_ref:
        rng = random.Random(seed)
        return rng.sample(candidates, n_ref), "Salesforce/wikitext:wikitext-2-raw-v1 (cached)"
    raise RuntimeError(f"WikiText-2 gives {len(candidates)} passages, but {n_ref} are needed")


# ---------------------------------------------------------------------------
# Decoupled Track-2B ProgramAST Substrate Hooks (with Stitch Macro Extraction)
# ---------------------------------------------------------------------------


def build_program_ast_hooks(
    evaluator: Track2BAlphaEoTEvaluator,
    ast_cfg: ProgramASTConfig,
    *,
    enable_stitch: bool,
    stitch_max_new: int = 3,
    stitch_min_support: int = 2,
    stitch_min_nodes: int = 2,
    stitch_max_macro_nodes: int = 8,
    last_population_holder: list[ProgramAST] | None = None,
    configured_burst_operators: bool = False,
) -> tuple[Track2SubstrateHooks, ASTMacroLibrary, dict[str, Any]]:
    """Build decoupled ``Track2SubstrateHooks`` for Track-2B ``ProgramAST`` evolution.

    With ``configured_burst_operators`` a burst reproduces with its own mutation rates and its own
    species in every generation and carries each elite over once, and the hybrids that it adds to the
    next generation mutate at the rates of ``ast_cfg``. ``False`` keeps the registered behavior: the
    burst rates act on the first burst generation only, the later ones reproduce as the outer search
    does and hold every elite twice, and the hybrids use the default rates of the edge weights.
    """
    tracker = ProgramInnovationTracker()
    speciator = ProgramSpeciator(ast_cfg)
    macro_lib = ASTMacroLibrary()
    # Inside bursts emphasize smooth continuous theta_const refinement + controlled structural tweaks
    burst_cfg = dataclasses.replace(
        ast_cfg,
        const_mutate_rate=0.75,
        const_sigma=0.35,
        op_mutate_rate=0.35,
        split_edge_rate=0.20,
        add_branch_rate=0.25,
        insert_macro_rate=0.25 if enable_stitch else 0.0,
        toggle_or_prune_rate=0.15,
        crossover_rate=0.50,
        elitism=2,
    )
    burst_species: list[ProgramSpeciator] = []  # that of the running burst
    stitch_log: dict[str, Any] = {
        "extractions": [],
        "lossless_checks_passed": 0,
        "lossless_checks_total": 0,
    }

    def init_population(pop_size: int, rng: random.Random) -> list[ProgramAST]:
        pop = [
            create_initial_program_ast(
                tracker, rng, generation=0, max_nodes=ast_cfg.max_nodes, max_depth=ast_cfg.max_depth
            )
            for _ in range(pop_size)
        ]
        speciator.speciate(pop, rng)
        if last_population_holder is not None:
            last_population_holder[:] = [g.clone() for g in pop]
        return pop

    def _safe_rewrite(ast: ProgramAST) -> ProgramAST:
        if not enable_stitch or len(macro_lib) == 0:
            return ast
        rw = rewrite_ast_with_macros(ast, macro_lib, tracker=tracker, max_macro_nodes=stitch_max_macro_nodes)
        # Verify exact lossless execution parity before accepting rewrite
        ex_a = execute_program_ast(ast, macro_library=macro_lib, delta_s=0)
        ex_b = execute_program_ast(rw, macro_library=macro_lib, delta_s=0)
        stitch_log["lossless_checks_total"] += 1
        if np.allclose(ex_a.seq_16, ex_b.seq_16, atol=1e-12) and np.allclose(
            ex_a.grid_8x8, ex_b.grid_8x8, atol=1e-12
        ):
            stitch_log["lossless_checks_passed"] += 1
            return rw
        return ast

    def _next_population(
        parents: Sequence[ProgramAST],
        parent_scores: Sequence[float],
        pop_size: int,
        rng: random.Random,
        *,
        cfg: ProgramASTConfig,
        species: ProgramSpeciator,
        generation: int,
        elitism: int,
        branch_parents: Sequence[ProgramAST] | None,
        injected_genomes: Sequence[ProgramAST] | None,
    ) -> list[ProgramAST]:
        pool = list(parents)
        scores = [float(s) for s in parent_scores]
        elite_idxs = list(range(len(parents)))
        injected: list[ProgramAST] = []
        active_lib = macro_lib if enable_stitch else None

        if injected_genomes:
            for g in injected_genomes:
                c = g.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parents=(g.genome_id,),
                    generation=generation,
                    is_burst_refined=False,
                )
                setattr(c, "_is_elitism_clone", True)  # an unmutated copy, for the lineage tracker of the engine
                injected.append(c)

        if branch_parents:
            min_s = min(scores) if scores else 0.0
            for bp in branch_parents:
                c = bp.clone(
                    new_genome_id=tracker.next_genome_id(),
                    parents=(bp.genome_id,),
                    generation=generation,
                    is_burst_refined=False,
                )
                mutate_program_ast(c, rng, tracker, macro_library=active_lib, config=cfg)
                injected.append(c)
                pool.append(bp)
                scores.append(min_s)

        rem = max(0, int(pop_size) - len(injected))
        lcfg = dataclasses.replace(
            cfg, insert_macro_rate=cfg.insert_macro_rate if enable_stitch else 0.0, elitism=min(int(elitism), rem)
        )
        offspring = (
            reproduce_program_population(
                pool,
                scores,
                list(range(len(pool))),
                rem,
                tracker,
                rng,
                macro_library=active_lib,
                config=lcfg,
                generation=generation,
                elite_pool_indices=elite_idxs,
            )
            if rem > 0
            else []
        )
        next_pop = (injected + offspring)[:pop_size]
        species.speciate(next_pop, rng)
        return next_pop

    def reproduce(
        parents: Sequence[ProgramAST],
        parent_scores: Sequence[float],
        pop_size: int,
        rng: random.Random,
        *,
        generation: int = 1,
        elitism: int = 2,
        branch_parents: Sequence[ProgramAST] | None = None,
        injected_genomes: Sequence[ProgramAST] | None = None,
    ) -> list[ProgramAST]:
        next_pop = _next_population(
            parents, parent_scores, pop_size, rng, cfg=ast_cfg, species=speciator, generation=generation,
            elitism=elitism, branch_parents=branch_parents, injected_genomes=injected_genomes,
        )
        if last_population_holder is not None:
            last_population_holder[:] = [g.clone() for g in next_pop]
        return next_pop

    def reproduce_burst(
        parents: Sequence[ProgramAST],
        parent_scores: Sequence[float],
        pop_size: int,
        rng: random.Random,
        *,
        generation: int = 1,
        elitism: int = 2,
        branch_parents: Sequence[ProgramAST] | None = None,
        injected_genomes: Sequence[ProgramAST] | None = None,
    ) -> list[ProgramAST]:
        # The engine passes the elites as injected genomes and their number as ``elitism``.
        return _next_population(
            parents, parent_scores, pop_size, rng, cfg=burst_cfg, species=burst_species[0], generation=generation,
            elitism=0 if injected_genomes else elitism, branch_parents=branch_parents, injected_genomes=injected_genomes,
        )

    def mutate_burst(
        src: ProgramAST,
        n: int,
        rng: random.Random,
        *,
        generation: int = 0,
        burst_id: int = 0,
    ) -> list[ProgramAST]:
        active_lib = macro_lib if enable_stitch else None
        burst_species[:] = [ProgramSpeciator(burst_cfg)]
        out = [
            src.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(src.genome_id,),
                generation=generation,
            )
        ]
        for _ in range(max(0, n - 1)):
            c = src.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(src.genome_id,),
                generation=generation,
            )
            mutate_program_ast(c, rng, tracker, macro_library=active_lib, config=burst_cfg)
            out.append(c)
        return out

    def rebase_burst_elite(
        best_genome: ProgramAST,
        source_genome: ProgramAST,
        *,
        generation: int = 0,
        burst_id: int = 0,
    ) -> ProgramAST:
        rebased = rebase_ast_to_tracker(best_genome, tracker)
        rebased.parents = (source_genome.genome_id,)
        rebased.generation = int(generation)
        rebased.is_burst_refined = True
        return rebased

    def extract_macros_hook(elites: Sequence[ProgramAST], burst_id: int) -> dict[str, Any]:
        if not enable_stitch:
            return {"new_macros": 0, "library_size": 0}
        _, added = extract_ast_macros(
            elites,
            macro_library=macro_lib,
            max_new_macros=stitch_max_new,
            min_support=stitch_min_support,
            min_nodes=stitch_min_nodes,
            max_macro_nodes=stitch_max_macro_nodes,
            origin_generation=int(burst_id),
        )
        # Verify lossless rewrite parity on elites immediately
        for e in elites[:4]:
            _safe_rewrite(e)
        rec = {
            "burst_id": int(burst_id),
            "new_macros": len(added),
            "new_macro_ids": [m.macro_id for m in added],
            "library_size": len(macro_lib),
        }
        stitch_log["extractions"].append(rec)
        return rec

    def make_burst_feedback(
        rebased_elite: ProgramAST,
        outer_winners: Sequence[ProgramAST],
        rng: random.Random,
        *,
        n_children: int = 4,
        n_crossovers: int = 2,
        include_exact: bool = True,
        generation: int = 1,
    ) -> list[ProgramAST]:
        active_lib = macro_lib if enable_stitch else None
        # Compress elite with newly extracted Stitch macros (losslessly!) for outer feedback children
        base_for_children = _safe_rewrite(rebased_elite) if enable_stitch else rebased_elite
        injected: list[ProgramAST] = []
        if include_exact:
            injected.append(rebased_elite.clone())
        for _ in range(n_children):
            c = base_for_children.clone(
                new_genome_id=tracker.next_genome_id(),
                parents=(rebased_elite.genome_id,),
                generation=generation,
                is_burst_refined=False,
            )
            mutate_program_ast(c, rng, tracker, macro_library=active_lib, config=ast_cfg)
            injected.append(c)
        if n_crossovers > 0 and outer_winners:
            pool = [base_for_children] + list(outer_winners)
            scores = [1.0] * len(pool)
            hybrid = {"elitism": 0, "crossover_rate": 0.90, "insert_macro_rate": 0.35 if enable_stitch else 0.0}
            hybrid_cfg = (
                dataclasses.replace(ast_cfg, **hybrid)
                if configured_burst_operators
                else ProgramASTConfig(
                    max_nodes=ast_cfg.max_nodes,
                    max_depth=ast_cfg.max_depth,
                    crossover_keeps_fitter_inputs=ast_cfg.crossover_keeps_fitter_inputs,
                    guard_operands=ast_cfg.guard_operands,
                    **hybrid,
                )
            )
            hyb = reproduce_program_population(
                pool,
                scores,
                list(range(len(pool))),
                n_crossovers,
                tracker,
                rng,
                macro_library=active_lib,
                config=hybrid_cfg,
                generation=generation,
                reset_tracker=False,
            )
            # Parents are drawn from the whole pool, so a hybrid names the elite only if it was drawn; the others descend
            # from outer winners alone and must not carry the tag of this burst.
            injected.extend(hyb)
        return injected

    hooks = Track2SubstrateHooks(
        init_population=init_population,
        reproduce=reproduce,
        reproduce_burst=reproduce_burst if configured_burst_operators else None,
        realize_batch=lambda pop: evaluator.register_and_realize_batch(
            pop, macro_library=macro_lib if enable_stitch else None
        ),
        mutate_burst=mutate_burst,
        rebase_burst_elite=rebase_burst_elite,
        make_burst_feedback=make_burst_feedback,
        extract_macros=extract_macros_hook if enable_stitch else None,
    )
    return hooks, macro_lib, stitch_log


def make_direct_goal_evaluator(
    base_eval: Track2BAlphaEoTEvaluator,
    target_concept_idx: int,
) -> Any:
    """Wrap Track2BAlphaEoTEvaluator to optimize strictly one paired target SAE concept."""
    c_tgt = int(target_concept_idx)

    @torch.inference_mode()
    def _eval(
        texts: Sequence[str],
        *,
        eot_views: int | None = None,
        target_concept_idx: int | None = None,
    ) -> Track2BatchEval:
        b_ev = base_eval(texts, eot_views=eot_views, target_concept_idx=None)
        b_sz = len(b_ev.texts)
        tgt_views = b_ev.u_detail_views[:, :, c_tgt]  # (B, V)
        return Track2BatchEval(
            texts=b_ev.texts,
            raw_residuals=b_ev.raw_residuals,
            z_white=b_ev.z_white,
            s_pos=b_ev.s_pos,
            s_neg=b_ev.s_neg,
            u_broad_views=tgt_views,
            margin_views=tgt_views,
            u_detail_views=b_ev.u_detail_views,
            best_concept_idx=torch.full((b_sz,), c_tgt, dtype=torch.long),
            concept_labels=b_ev.concept_labels,
            r_nat_pre_nll=b_ev.r_nat_pre_nll,
            num_views=b_ev.num_views,
            content_lengths=b_ev.content_lengths,
            dark_matter=b_ev.dark_matter,
            tail_nll_fn=None,
            naturalness_config=b_ev.naturalness_config,
        )

    return _eval


# ---------------------------------------------------------------------------
# Continuous Parameter theta_const Sweep Smoothness & Eq. (M9) Fact(r) Audit
# ---------------------------------------------------------------------------


def constant_sweeps(
    ast: ProgramAST, deltas: Sequence[float], *, max_params: int, macro_library: ASTMacroLibrary | None = None
) -> Iterator[tuple[Any, list[ProgramAST], list[float], list[Any], bool]]:
    """Sweeps of one program: swept constant, programs and values at all steps, their executions, and whether the output changes.

    Constants come before edge weights. A sweep whose output does not change is inactive and is not scored.
    """
    params = ast.active_const_params(include_edge_weights=True)
    const_first = [p for p in params if p.kind == "const_node"]
    weight_rest = [p for p in params if p.kind != "const_node"]
    for p_ref in (const_first + weight_rest)[: int(max_params)]:
        step_asts = [ast.with_param_value(p_ref, float(p_ref.value) + float(d)) for d in deltas]
        step_vals = [
            round(float(p.nodes[p_ref.target_id].const_val if p_ref.kind == "const_node" else p.edges[p_ref.target_id].weight), 3)
            for p in step_asts
        ]
        step_execs = [execute_program_ast(p, macro_library=macro_library, delta_s=0) for p in step_asts]
        # Strictly active-filtered: verify executed output actually varies across sweep
        seq_mat = np.stack([ex.seq_16 for ex in step_execs], axis=0)
        grid_mat = np.stack([ex.grid_8x8.reshape(-1) for ex in step_execs], axis=0)
        change = max(float(np.max(np.abs(seq_mat - seq_mat[0:1]))), float(np.max(np.abs(grid_mat - grid_mat[0:1]))))
        yield p_ref, step_asts, step_vals, step_execs, not change <= 1e-4


@torch.inference_mode()
def run_theta_const_sweeps(
    elites: Sequence[ProgramAST],
    evaluator: Track2BAlphaEoTEvaluator,
    *,
    macro_library: ASTMacroLibrary | None = None,
    max_params_per_elite: int = 2,
    num_steps: int = 11,
    delta_radius: float = 1.5,
    capture_example_trajectory: bool = False,
    fixed_view_names: bool = True,
) -> dict[str, Any]:
    """Sweep active continuous parameters ``theta_j in theta_const`` across ``S=11`` steps.

    Computes active-only Eq. (M9) ``Fact(r)``, Hoyer sparsity, monotonicity, valid
    sweep fraction, whitened path straightness, local curvature, and V=2 RKHS jitter.

    A sweep counts as 0 in ``mean_fact_r`` if one of its steps has ``R_exec`` below -0.05. With the length
    counted before the cut, two printed tokens above ``len_max`` are enough, whatever the program
    computes. ``mean_fact_r_by_execution`` therefore reads the same sweeps without the length term, and
    ``per_sweep`` names the reason for every zero.

    With ``fixed_view_names`` all steps of a sweep use the register names and operand order of the
    unswept program, so that only the swept constant and the trace change between steps. ``False``
    draws new names and flips at every step (registered behavior).
    """
    deltas = np.linspace(-float(delta_radius), float(delta_radius), int(num_steps))

    # Fixed frozen RFF map in whitened S^{d'-1} for RKHS mid-sweep EoT jitter V_jit
    d_white = int(evaluator.whitening.d_out)
    p_rff = 256
    gen_rff = torch.Generator(device="cpu").manual_seed(1337)
    omega = torch.randn((d_white, p_rff), generator=gen_rff, dtype=torch.float64) / 0.8
    phase = torch.rand((p_rff,), generator=gen_rff, dtype=torch.float64) * (2.0 * math.pi)
    scale_rff = math.sqrt(2.0 / p_rff)

    total_sweeps = 0
    active_sweeps = 0
    valid_fact_count = 0
    facts: list[float] = []
    records: list[dict[str, Any]] = []
    hoyers: list[float] = []
    monos: list[float] = []
    straights: list[float] = []
    curvs: list[float] = []
    ranges: list[float] = []
    jits: list[float] = []
    best_trajectory: dict[str, Any] | None = None

    for e_idx, ast in enumerate(elites):
        view_seed = structural_view_seed(ast) if fixed_view_names else None

        for p_ref, step_asts, step_vals, step_execs, active in constant_sweeps(
            ast, deltas, max_params=max_params_per_elite, macro_library=macro_library
        ):
            total_sweeps += 1
            if not active:
                continue

            active_sweeps += 1
            ev = evaluator.evaluate_asts(
                step_asts,
                num_views=2,
                macro_library=macro_library,
                compute_dark_matter=False,
                use_cache=False,
                view_seed=view_seed,
            )
            sae_traj = ev["s_pos"].mean(dim=1).cpu()  # (S, M)
            r_exec_traj = ev["r_nat_pre_nll"].cpu()  # (S,)

            fact_r, hoyer, mono, is_val = compute_fact_r(
                sae_traj, r_exec_traj, eps_nat=0.05, eps_sae=1e-3
            )
            if is_val:
                valid_fact_count += 1
            run_traj = ev["r_exec_without_length"].cpu()  # (S,)
            fact_run, _, _, run_val = compute_fact_r(sae_traj, run_traj, eps_nat=0.05, eps_sae=1e-3)
            records.append(
                {
                    "elite_index": int(e_idx),
                    "genome_id": int(ast.genome_id),
                    "param_kind": p_ref.kind,
                    "param_target_id": int(p_ref.target_id),
                    "fact_r": float(fact_r),
                    "fact_r_by_execution": float(fact_run),
                    "zero_because": None if is_val else "length" if run_val else "execution" if float(run_traj.min()) < -0.05 else "no change of the scores",
                    "max_tokens": int(ev["content_lengths"].max().item()),
                }
            )

            z_mean = F.normalize(ev["z_white"].mean(dim=1).cpu().float(), p=2, dim=-1, eps=1e-12)
            chord = float(torch.linalg.vector_norm(z_mean[-1] - z_mean[0]).item())
            step_vecs = z_mean[1:] - z_mean[:-1]
            step_norms = torch.linalg.vector_norm(step_vecs, dim=-1)
            arc = float(step_norms.sum().item())
            straight = chord / max(arc, 1e-8)

            if int(z_mean.shape[0]) >= 3:
                sec = torch.linalg.vector_norm(z_mean[2:] - 2.0 * z_mean[1:-1] + z_mean[:-2], dim=-1)
                curv = float((sec / (step_norms[1:] + step_norms[:-1] + 1e-8)).mean().item())
            else:
                curv = 0.0

            zv = ev["z_white"].detach().cpu().double()  # (S, 2, d_white)
            psi_v = scale_rff * torch.cos(torch.matmul(zv, omega) + phase)
            v_jit = float(compute_rkhs_eot_variance(psi_v).mean().item())

            facts.append(fact_r)
            hoyers.append(hoyer)
            monos.append(mono)
            straights.append(straight)
            curvs.append(curv)
            ranges.append(chord)
            jits.append(v_jit)

            if capture_example_trajectory and is_val:
                delta_sae = (sae_traj[-1] - sae_traj[0]).abs()
                dom_k = int(torch.argmax(delta_sae).item())
                cand_traj = {
                    "elite_index": int(e_idx),
                    "genome_id": int(ast.genome_id),
                    "param_kind": p_ref.kind,
                    "param_target_id": int(p_ref.target_id),
                    "base_value": float(p_ref.value),
                    "dominant_concept_idx": dom_k,
                    "dominant_concept_label": evaluator.concept_labels[dom_k],
                    "fact_r": float(fact_r),
                    "hoyer_sparsity": float(hoyer),
                    "monotonicity": float(mono),
                    "path_straightness": float(straight),
                    "local_curvature": float(curv),
                    "rkhs_jitter": float(v_jit),
                    "steps": [
                        {
                            "step": int(si),
                            "delta": round(float(deltas[si]), 3),
                            "param_value": float(step_vals[si]),
                            "dominant_sae_score": round(float(sae_traj[si, dom_k].item()), 4),
                            "r_exec": round(float(r_exec_traj[si].item()), 4),
                            "seq_quant_8": list(step_execs[si].seq_quant[::2]),
                            "rendered_text": ev["texts"][si],
                        }
                        for si in range(len(step_asts))
                    ],
                }
                if best_trajectory is None or cand_traj["fact_r"] > best_trajectory["fact_r"]:
                    best_trajectory = cand_traj

    def _avg(xs: list[float]) -> float:
        return float(sum(xs) / len(xs)) if xs else 0.0

    return {
        "num_elites_swept": len(elites),
        "total_sweeps": total_sweeps,
        "active_sweeps": active_sweeps,
        "valid_fact_fraction": float(valid_fact_count / max(1, active_sweeps)),
        "mean_fact_r": _avg(facts),
        "mean_hoyer_sparsity": _avg(hoyers),
        "mean_monotonicity": _avg(monos),
        "mean_path_straightness": _avg(straights),
        "mean_local_curvature": _avg(curvs),
        "mean_semantic_range": _avg(ranges),
        "mean_rkhs_jitter": _avg(jits),
        "per_sweep_fact_r": [float(x) for x in facts],
        "mean_fact_r_by_execution": _avg([r["fact_r_by_execution"] for r in records]),
        "mean_fact_r_valid_sweeps": _avg([f for f, r in zip(facts, records) if r["zero_because"] is None]),
        "sweeps_zero_for_length": sum(r["zero_because"] == "length" for r in records),
        "per_sweep": records,
        "example_trajectory": best_trajectory,
    }


# ---------------------------------------------------------------------------
# Uniform Per-Run Post-Hoc Audit (V_audit=5, trace_only, ISTA, Diversity, Sweeps)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def audit_single_run(
    *,
    arm: str,
    seed: int,
    archive: SymmetricConceptArchive,
    final_population: Sequence[ProgramAST],
    winner_history_z: Sequence[torch.Tensor],
    evaluator: Track2BAlphaEoTEvaluator,
    macro_library: ASTMacroLibrary | None,
    cfg: dict[str, Any],
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    """Uniformly audit one (arm, seed) run with V_audit=5, trace-only, sweeps & 5-step ISTA."""
    # Collect #1 elite per occupied archive niche
    top1_entries = [archive.niches[c][0] for c in archive.occupied_niches() if archive.niches[c]]
    top1_asts = [e.genome for e in top1_entries]

    # 1. Final population degeneracy rate (unfiltered live population health)
    pop_execs = [execute_program_ast(a, macro_library=macro_library, delta_s=0) for a in final_population]
    pop_degen_rate = float(sum(1 for ex in pop_execs if ex.is_degenerate) / max(1, len(pop_execs)))
    # The archive refuses a program that is degenerate at any of the five audit shifts; the same rule here.
    pop_degen_5 = sum(
        any(execute_program_ast(a, macro_library=macro_library, delta_s=int(ds)).is_degenerate for ds in DEFAULT_SEED_SHIFTS_V5)
        for a in final_population
    ) / max(1, len(final_population))

    # Zero-template / zero-English-word check across all #1 archive elites
    zero_english_pass = True
    for e in top1_entries:
        ok, _ = check_zero_english_and_literals(e.text)
        if not ok:
            zero_english_pass = False
            break

    # 2. Out-of-sample V_audit=5 AST alpha-renaming + seed-jitter verification (ast_and_trace)
    niche_concepts = [int(e.concept_idx) for e in top1_entries]
    v5_full = evaluator.audit_multiview_v5(
        top1_asts, render_mode="ast_and_trace", macro_library=macro_library, concept_idx=niche_concepts
    )
    # 3. Execution-trace-ONLY V_audit=5 verification (AST stripped completely!)
    v5_trace = evaluator.audit_multiview_v5(
        top1_asts, render_mode="trace_only", macro_library=macro_library, concept_idx=niche_concepts
    )

    valid_niche_indices = [
        i
        for i in range(len(top1_asts))
        if (not v5_full["is_degenerate"][i])
        and (v5_full["v5_margins"][i] > 0.0)
        and (v5_full["r_exec"][i] >= -1e-6)
    ]
    valid_v5_details = sorted([v5_full["v5_u_detail"][i] for i in valid_niche_indices], reverse=True)
    trace_valid_count = sum(
        1
        for i in range(len(top1_asts))
        if (not v5_trace["is_degenerate"][i]) and (v5_trace["v5_margins"][i] > 0.0)
    )
    trace_v5_details = sorted(
        [v5_trace["v5_u_detail"][i] for i in range(len(top1_asts)) if not v5_trace["is_degenerate"][i]],
        reverse=True,
    )

    fp_rep = multi_view_fp_report(v5_full["v1_margins"], v5_full["v5_margins"], threshold=0.0)

    def _top_k(xs: list[float], k: int) -> float:
        return float(sum(xs[: min(k, len(xs))]) / max(1, min(k, len(xs)))) if xs else 0.0

    def _niche_count(audit: dict[str, Any]) -> int:
        """Niche heads whose score on the concept of their niche stays positive at five views."""
        return sum(1 for d, u in zip(audit.get("is_degenerate", []), audit["v5_u_detail_of_concept"]) if not d and u > 0.0)

    # 4. Whitened Diversity Suite on final #1 elites + Lag-10 revisit over winner history
    if top1_asts:
        z_elites = v5_full["z_white"]
        div_suite = compute_diversity_suite(
            z_elites,
            history_embeddings=winner_history_z if winner_history_z else None,
            lag=10,
            cos_threshold_revisit=0.95,
        )
        if not winner_history_z:
            div_suite["lag_revisit_rate"] = 0.0
    else:
        div_suite = {
            "cov_erank": 1.0,
            "rbf_gram_erank": 1.0,
            "vendi_score": 1.0,
            "koleo_entropy": 0.0,
            "semantic_entropy": 0.0,
            "semantic_clusters": 0.0,
            "lag_revisit_rate": lag_revisit_rate(winner_history_z, lag=10) if winner_history_z else 0.0,
        }

    # 5. Stitch sub-AST macro reuse & MDL statistics (live + lossless post-hoc compressed)
    lib_use = macro_library if macro_library is not None else ASTMacroLibrary()
    mdl_live = compute_ast_mdl_stats(top1_asts, lib_use, num_occupied_niches=max(1, len(valid_niche_indices)))
    compressed_top1 = [
        rewrite_ast_with_macros(a, lib_use, max_macro_nodes=int(cfg["evolution"]["stitch_max_macro_nodes"]))
        for a in top1_asts
    ] if len(lib_use) > 0 else list(top1_asts)
    mdl_compressed = compute_ast_mdl_stats(
        compressed_top1, lib_use, num_occupied_niches=max(1, len(valid_niche_indices))
    )

    # 6. Continuous Parameter theta_const Sweep Smoothness & Fact(r) (Top-3 elites/seed!)
    top_k_sw = int(cfg["audits"]["sweep_top_k_elites_per_seed"])
    # For direct_goal_ast or sparse archives, fall back cleanly to archive.top_elites(top_k_sw)
    sweep_entries = archive.top_elites(top_k_sw)
    sweep_asts = [e.genome for e in sweep_entries]
    if len(sweep_asts) < top_k_sw and final_population:
        seen_ids = {a.genome_id for a in sweep_asts}
        for a in final_population:
            if a.genome_id not in seen_ids:
                sweep_asts.append(a)
                seen_ids.add(a.genome_id)
            if len(sweep_asts) >= top_k_sw:
                break

    sweep_report = run_theta_const_sweeps(
        sweep_asts[:top_k_sw],
        evaluator,
        macro_library=macro_library,
        max_params_per_elite=int(cfg["audits"]["sweep_max_params_per_elite"]),
        num_steps=int(cfg["audits"]["sweep_steps"]),
        delta_radius=float(cfg["audits"]["sweep_delta_radius"]),
        capture_example_trajectory=(seed == int(cfg["experiment"]["seeds"][0])),
        fixed_view_names=bool(cfg["audits"].get("sweep_fixed_view_names", False)),
    )

    # 7. 5-Step ISTA Sparse-Coding Admission Check on #1 elites' peak concept-activating token
    #    residuals (avoiding Trap 1B: JumpReLU evaluated per token, never on mean-pooled residuals!)
    if top1_asts and evaluator.encoder.sae is not None:
        h_peak = v5_full["peak_token_residuals_v0"]
        ista_res = ista_sparse_code_check(
            h_peak,
            evaluator.encoder.sae,
            n_steps=int(cfg["audits"]["ista_n_steps"]),
            lr=float(cfg["audits"]["ista_lr"]),
            concept_idx=evaluator.concept_bank.pos_sae_indices,
        )
        ista_summary = ista_res.to_summary_dict()
    else:
        ista_summary = {
            "n_samples": 0.0,
            "recon_improvement_frac": 0.0,
            "mean_code_cosine_agreement": 0.0,
            "top1_preserved_rate": 0.0,
            "mean_target_retention_ratio": 0.0,
            "verified_concept_rate": 0.0,
        }

    # Serialize top-1 elites cleanly (including full 16-step sequence & 8x8 grid for report inspection!)
    serialized_elites: list[dict[str, Any]] = []
    for i, entry in enumerate(top1_entries):
        ex_full = execute_program_ast(entry.genome, macro_library=macro_library, delta_s=0)
        full_text, _ = render_program_phenotype(
            entry.genome,
            macro_library=macro_library,
            delta_s=0,
            render_mode="ast_and_trace",
            include_grid=True,
            compact_grid=False,
            exec_result=ex_full,
        )
        serialized_elites.append(
            {
                "genome_id": int(entry.genome_id),
                "concept_idx": int(entry.concept_idx),
                "concept_label": str(entry.concept_label),
                "generation": int(entry.generation),
                "num_nodes": int(entry.num_nodes),
                "num_edges": int(entry.num_edges),
                "archive_u_detail_eot": float(entry.u_detail_eot),
                "archive_margin_eot": float(entry.margin_eot),
                "archive_u_eot_sd": float(entry.u_eot_sd),
                "v5_u_detail": float(v5_full["v5_u_detail"][i]),
                "v5_margin": float(v5_full["v5_margins"][i]),
                "v5_trace_only_u_detail": float(v5_trace["v5_u_detail"][i]),
                "v5_trace_only_margin": float(v5_trace["v5_margins"][i]),
                # The two margins above belong to the concept that is highest in the audit; these, to the niche.
                "v5_audited_concept_idx": int(v5_full["best_concept_idx"][i]),
                "v5_trace_only_audited_concept_idx": int(v5_trace["best_concept_idx"][i]),
                "v5_u_detail_niche_concept": float(v5_full["v5_u_detail_of_concept"][i]),
                "v5_trace_only_u_detail_niche_concept": float(v5_trace["v5_u_detail_of_concept"][i]),
                "v5_r_exec": float(v5_full["r_exec"][i]),
                "dark_matter": float(v5_full["dark_matter"][i]),
                "is_degenerate": bool(v5_full["is_degenerate"][i]),
                "input_tokens": int(v5_full["input_tokens"][i]),
                "input_truncated": bool(v5_full["input_truncated"][i]),
                "text_compact": str(entry.text),
                "text_full": str(full_text),
                "seq_quant_16": list(ex_full.seq_quant),
                "grid_8x8_rows": list(ex_full.grid_rows),
                "ast_dict": entry.genome.to_dict(),
            }
        )

    arch_sum = archive.summary()
    metrics = {
        "raw_occupied_niches": int(arch_sum["num_niches"]),
        "valid_occupied_niches_v5": len(valid_niche_indices),
        "trace_only_valid_niches_v5": int(trace_valid_count),
        "archive_max_u_detail_eot": float(arch_sum["max_u_detail_eot"]),
        "archive_top8_u_detail_eot": float(arch_sum["top8_mean_u_detail_eot"]),
        "v5_max_u_detail_eot": float(valid_v5_details[0]) if valid_v5_details else 0.0,
        "v5_top8_u_detail_eot": _top_k(valid_v5_details, 8),
        "v5_trace_only_max_u_detail": float(trace_v5_details[0]) if trace_v5_details else 0.0,
        "v5_trace_only_top8_u_detail": _top_k(trace_v5_details, 8),
        "v5_fp_rate": float(fp_rep["fp_rate"]),
        "v5_mean_margin_drop": float(fp_rep["mean_margin_drop"]),
        "archive_degenerate_rate": float(v5_full["degenerate_rate"]),
        "final_pop_degenerate_rate": float(pop_degen_rate),
        "final_pop_degenerate_rate_five_shifts": float(pop_degen_5),
        "valid_niches_on_niche_concept": _niche_count(v5_full),
        "trace_only_niches_on_niche_concept": _niche_count(v5_trace),
        "mean_dark_matter": float(sum(v5_full["dark_matter"]) / max(1, len(v5_full["dark_matter"]))),
        "zero_english_and_literals_pass": bool(zero_english_pass),
        "mean_active_nodes": float(
            sum(len(a.active_node_ids()) for a in top1_asts) / max(1, len(top1_asts))
        ),
        "cov_erank": float(div_suite["cov_erank"]),
        "rbf_gram_erank": float(div_suite["rbf_gram_erank"]),
        "vendi_score": float(div_suite["vendi_score"]),
        "koleo_entropy": float(div_suite["koleo_entropy"]),
        "semantic_entropy": float(div_suite["semantic_entropy"]),
        "lag10_revisit_rate": float(div_suite.get("lag_revisit_rate", 0.0)),
        "theta_sweep_fact_r": float(sweep_report["mean_fact_r"]),
        "theta_sweep_hoyer": float(sweep_report["mean_hoyer_sparsity"]),
        "theta_sweep_monotonicity": float(sweep_report["mean_monotonicity"]),
        "theta_sweep_valid_frac": float(sweep_report["valid_fact_fraction"]),
        "theta_sweep_fact_r_by_execution": float(sweep_report["mean_fact_r_by_execution"]),
        "theta_sweeps_zero_for_length": float(sweep_report["sweeps_zero_for_length"]),
        "theta_sweep_straightness": float(sweep_report["mean_path_straightness"]),
        "theta_sweep_curvature": float(sweep_report["mean_local_curvature"]),
        "theta_sweep_rkhs_jitter": float(sweep_report["mean_rkhs_jitter"]),
        "ista_verified_rate": float(ista_summary["verified_concept_rate"]),
        "ista_top1_preserved_rate": float(ista_summary["top1_preserved_rate"]),
        "ista_code_cosine": float(ista_summary["mean_code_cosine_agreement"]),
        "ista_recon_improv": float(ista_summary["recon_improvement_frac"]),
        "stitch_library_size": float(mdl_live["library_size"]),
        "stitch_live_mean_macro_calls": float(mdl_live["mean_macro_calls"]),
        "stitch_live_unique_macros": float(mdl_live["unique_macros_used"]),
        "stitch_live_compression_ratio": float(mdl_live["compression_ratio"]),
        "stitch_compressed_mean_macro_calls": float(mdl_compressed["mean_macro_calls"]),
        "stitch_compressed_compression_ratio": float(mdl_compressed["compression_ratio"]),
        "stitch_mdl_bits_per_niche": float(mdl_compressed["mdl_bits_per_niche"]),
        "stitch_mdl_savings_bits": float(mdl_compressed["mdl_savings_bits"]),
    }

    return {
        "arm": arm,
        "seed": int(seed),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "metrics": metrics,
        "fp_report": fp_rep,
        "diversity": div_suite,
        "theta_sweeps": sweep_report,
        "ista": ista_summary,
        "mdl_live": mdl_live,
        "mdl_compressed": mdl_compressed,
        "macro_library": lib_use.to_dict(),
        "input_lengths": {
            "max_length": int(evaluator.max_length),
            "len_max": int(evaluator.exec_cfg.len_max),
            "length_before_truncation": bool(evaluator.length_before_truncation),
            "elites_truncated": sum(1 for e in serialized_elites if e["input_truncated"]),
            **evaluator.input_stats,
        },
        "top1_elites": serialized_elites,
        "swept_programs_json": [json.dumps(a.to_dict(), separators=(",", ":")) for a in sweep_asts[:top_k_sw]],
        "final_population_json": [json.dumps(a.to_dict(), separators=(",", ":")) for a in final_population],
        **extra_meta,
    }


# ---------------------------------------------------------------------------
# Held-Out Cross-Family External Model Transfer Audit (Pythia-160M & GPT-2)
# ---------------------------------------------------------------------------


def _make_external_hf_encoder_fn(
    model_name: str,
    *,
    hook_layer: int,
    hook_site: str,
    local_files_only: bool = True,
    max_length: int = 128,
) -> Any:
    """Build a clean frozen residual encoder fn supporting GPTNeoX (Pythia) & GPT-2."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        local_files_only=local_files_only,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hs_idx = int(hook_layer) if hook_site == "resid_pre" else int(hook_layer) + 1
    bos_id = tokenizer.bos_token_id
    pad_id = int(tokenizer.pad_token_id)

    @torch.inference_mode()
    def _encode(texts: Sequence[str]) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        bs = 32
        for st in range(0, len(texts), bs):
            sub = [str(t) for t in texts[st : st + bs]]
            seqs: list[list[int]] = []
            cmasks: list[list[bool]] = []
            for s in sub:
                ids = [int(t) for t in tokenizer.encode(s, add_special_tokens=False)][: max_length - 1]
                if not ids:
                    ids = [pad_id]
                if bos_id is not None:
                    seqs.append([int(bos_id)] + ids)
                    cmasks.append([False] + [True] * len(ids))
                else:
                    seqs.append(ids)
                    cmasks.append([True] * len(ids))
            max_s = max(len(x) for x in seqs)
            inp = torch.full((len(seqs), max_s), pad_id, dtype=torch.long)
            att = torch.zeros((len(seqs), max_s), dtype=torch.long)
            cm = torch.zeros((len(seqs), max_s), dtype=torch.bool)
            for i, (ids_i, cm_i) in enumerate(zip(seqs, cmasks)):
                n_i = len(ids_i)
                inp[i, :n_i] = torch.tensor(ids_i, dtype=torch.long)
                att[i, :n_i] = 1
                cm[i, :n_i] = torch.tensor(cm_i, dtype=torch.bool)
            out = model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[min(hs_idx, len(out.hidden_states) - 1)].float()
            mf = cm.unsqueeze(-1).float()
            pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
            chunks.append(pooled.cpu())
        return torch.cat(chunks, dim=0)

    return _encode


@torch.inference_mode()
def run_cross_family_transfer_audits(
    all_runs: dict[str, list[dict[str, Any]]],
    encoder: LLMTeacherSAEEncoder,
    clean_bank: CuratedConceptBank,
    concept_labels: tuple[str, ...],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit natural-language DiffMean probes on unseen Pythia-160M & GPT-2 and audit Track-2B elites."""
    n_ref = int(cfg["audits"]["cross_family_ref_docs"])
    top_k_ref = int(cfg["audits"]["cross_family_top_k_ref"])
    ref_texts, corpus_src = load_reference_corpus(n_ref=n_ref, seed=42)

    # Identify all concept labels occupied by elites across arms
    occupied_labels: set[str] = set()
    arm_elites: dict[str, list[tuple[str, str]]] = {}
    for arm, runs in all_runs.items():
        pairs: list[tuple[str, str]] = []
        for r in runs:
            for e in r.get("top1_elites", []):
                if not e.get("is_degenerate", False) and float(e.get("v5_margin", -1.0)) > 0.0:
                    lbl = str(e["concept_label"])
                    occupied_labels.add(lbl)
                    pairs.append((lbl, str(e["text_compact"])))
        arm_elites[arm] = pairs

    # Score natural-language reference corpus on Gemma-3-1B to identify top-K positive passages/concept
    sae_chunks: list[torch.Tensor] = []
    for st in range(0, len(ref_texts), 32):
        sub = ref_texts[st : st + 32]
        enc = encoder.encode_batch(
            sub,
            prefix_kv=None,
            concept_idx=clean_bank.all_sae_indices,
            top_q=float(cfg["teacher"]["top_q"]),
            max_length=96,
            return_hidden_at_hook=False,
            return_dark_matter=False,
        )
        assert enc.sae_pooled is not None
        sae_chunks.append(enc.sae_pooled.detach().cpu().float())
    ref_sae = torch.cat(sae_chunks, dim=0)
    cal_ref = clean_bank.score_calibrated(ref_sae, tau=float(cfg["teacher"]["tau"]))
    ref_s_pos = cal_ref["s_pos"]  # (N_ref, M)

    label_to_idx = {lbl: idx for idx, lbl in enumerate(concept_labels)}
    concept_ref_texts: dict[str, list[str]] = {}
    used_pos_indices: set[int] = set()
    for lbl in sorted(occupied_labels):
        c_idx = label_to_idx.get(lbl)
        if c_idx is None:
            continue
        col = ref_s_pos[:, c_idx]
        top_rows = torch.argsort(col, descending=True)[:top_k_ref].tolist()
        concept_ref_texts[lbl] = [ref_texts[ri] for ri in top_rows]
        used_pos_indices.update(int(ri) for ri in top_rows)

    # Strictly exclude ALL positive probe passages from null_ref_texts (zero probe leakage)
    null_ref_texts = [ref_texts[i] for i in range(len(ref_texts)) if i not in used_pos_indices][:512]
    if len(null_ref_texts) < 128 and len(ref_texts) >= 256:
        half = len(ref_texts) // 2
        concept_ref_texts = {}
        used_pos_indices = set()
        for lbl in sorted(occupied_labels):
            c_idx = label_to_idx.get(lbl)
            if c_idx is None:
                continue
            col = ref_s_pos[:half, c_idx]
            top_rows = torch.argsort(col, descending=True)[:top_k_ref].tolist()
            concept_ref_texts[lbl] = [ref_texts[ri] for ri in top_rows]
            used_pos_indices.update(int(ri) for ri in top_rows)
        null_ref_texts = ref_texts[half : half + 512]

    out_models: dict[str, Any] = {}
    for m_spec in cfg["audits"]["cross_family_models"]:
        m_name = str(m_spec["name"])
        h_layer = int(m_spec["hook_layer"])
        h_site = str(m_spec["hook_site"])
        t0 = time.perf_counter()
        try:
            enc_fn = _make_external_hf_encoder_fn(
                m_name,
                hook_layer=h_layer,
                hook_site=h_site,
                local_files_only=bool(cfg["experiment"].get("local_files_only", True)),
                max_length=int(cfg["teacher"]["max_length"]),
            )
            # Fit consistent frozen whitening on disjoint null_ref_texts (matching Phases 3B & 5B)
            # Fit on the same half of the null texts the probes are fit on (audit L8 amendment).
            null_raw = enc_fn(split_null_reference_texts(null_ref_texts)[0])
            ext_white: FrozenWhiteningProjection | None = None
            n_null, d_ext = int(null_raw.shape[0]), int(null_raw.shape[-1])
            d_white = min(128, d_ext // 2, max(0, n_null - 6))
            if d_white >= 8 and n_null > d_white + 4:
                ext_white = FrozenWhiteningProjection(
                    r_rogue=4, d_out=d_white, eta_shrinkage=0.10
                ).fit(null_raw)
            auditor = CrossFamilyTransferAuditor(
                external_model_name=m_name,
                encode_residuals_fn=enc_fn,
                whitening=ext_white,
            )
            auditor.fit_probes(concept_ref_texts, null_ref_texts)

            per_arm_res: dict[str, Any] = {}
            for arm, pairs in arm_elites.items():
                rep = auditor.audit_elites(pairs, seed=42, zscore_null=str(cfg["audits"].get("cross_family_zscore_null", "fit")))
                per_arm_res[arm] = {
                    "num_elites": rep.num_elites,
                    "num_concepts_tested": rep.num_concepts_tested,
                    "mean_target_zscore": rep.mean_target_zscore,
                    "sd_target_zscore": rep.sd_target_zscore,
                    "positive_z_fraction": rep.positive_z_fraction,
                    "mean_auroc": rep.mean_auroc,
                    "p_value_two_sided": rep.p_value_two_sided,
                    "p_value_one_sided_gt0": rep.p_value_one_sided_gt0,
                    "zscore_null": rep.zscore_null,
                    "zscore_by_null": rep.zscore_by_null,
                }
            out_models[m_name] = {
                "status": "ok",
                "hook_layer": h_layer,
                "hook_site": h_site,
                "num_probes_fitted": len(concept_ref_texts),
                "wall_time_s": round(time.perf_counter() - t0, 2),
                "by_arm": per_arm_res,
            }
        except Exception as exc:
            out_models[m_name] = {"status": f"error: {type(exc).__name__}: {exc}"}

    return {
        "corpus_source": corpus_src,
        "num_reference_docs": len(ref_texts),
        "num_concepts_probed": len(concept_ref_texts),
        "models": out_models,
    }


# ---------------------------------------------------------------------------
# Aggregation, Publication Figure, Summary CSV/JSON & Phase 6 Report
# ---------------------------------------------------------------------------


# Descriptive readings beside the registered metrics. Runs written before they were recorded lack them.
OPTIONAL_METRICS: tuple[str, ...] = (
    "final_pop_degenerate_rate_five_shifts",
    "valid_niches_on_niche_concept",
    "trace_only_niches_on_niche_concept",
    "theta_sweep_fact_r_by_execution",
    "theta_sweeps_zero_for_length",
)


def derived_run_metrics(run: dict[str, Any]) -> dict[str, float]:
    """Readings that every stored run file contains but does not list among its metrics."""
    heads = max(1, len(run.get("top1_elites", [])))
    return {
        "programs_in_top8_mean": float(min(8, int(run["metrics"]["valid_occupied_niches_v5"]))),
        "mean_expanded_nodes": float(run.get("mdl_live", {}).get("raw_total_nodes", float("nan"))) / heads,
    }


def aggregate_benchmark(
    all_runs: dict[str, list[dict[str, Any]]],
    cross_family: dict[str, Any],
    bank_info: dict[str, Any],
    cfg: dict[str, Any],
    total_wall_s: float,
) -> dict[str, Any]:
    """Compute exact ddof=1 means/SDs over the seeds, paired comparisons, and Phase 6 Go/No-Go verdict."""
    metric_keys = [
        "valid_occupied_niches_v5",
        "trace_only_valid_niches_v5",
        "raw_occupied_niches",
        "archive_max_u_detail_eot",
        "archive_top8_u_detail_eot",
        "v5_max_u_detail_eot",
        "v5_top8_u_detail_eot",
        "v5_trace_only_max_u_detail",
        "v5_trace_only_top8_u_detail",
        "v5_fp_rate",
        "archive_degenerate_rate",
        "final_pop_degenerate_rate",
        "mean_dark_matter",
        "mean_active_nodes",
        "cov_erank",
        "rbf_gram_erank",
        "vendi_score",
        "koleo_entropy",
        "semantic_entropy",
        "lag10_revisit_rate",
        "theta_sweep_fact_r",
        "theta_sweep_hoyer",
        "theta_sweep_monotonicity",
        "theta_sweep_valid_frac",
        "theta_sweep_straightness",
        "theta_sweep_curvature",
        "theta_sweep_rkhs_jitter",
        "ista_verified_rate",
        "ista_top1_preserved_rate",
        "ista_code_cosine",
        "stitch_library_size",
        "stitch_live_mean_macro_calls",
        "stitch_live_compression_ratio",
        "stitch_compressed_mean_macro_calls",
        "stitch_compressed_compression_ratio",
        "stitch_mdl_bits_per_niche",
        "stitch_mdl_savings_bits",
    ]

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in ALL_ARMS:
        runs = sorted(all_runs.get(arm, []), key=lambda r: int(r["seed"]))
        stats_map: dict[str, dict[str, float]] = {}
        for k in metric_keys:
            vals = [float(r["metrics"][k]) for r in runs]
            stats_map[k] = summarize_seeds(vals)
        for k in OPTIONAL_METRICS:
            if runs and all(k in r["metrics"] for r in runs):
                stats_map[k] = summarize_seeds([float(r["metrics"][k]) for r in runs])
        derived = [derived_run_metrics(r) for r in runs]
        for k in derived[0] if derived else ():
            if all(math.isfinite(d[k]) for d in derived):
                stats_map[k] = summarize_seeds([d[k] for d in derived])

        # Extra cascading telemetry
        casc_extra: dict[str, Any] = {}
        if arm == "cascading_ast_stitch" and runs:
            ret_vals = [float(r["cascades"]["burst_top1_retention"]["burst_top1_retention"]) for r in runs]
            outer_top1 = [float(r["cascades"]["outer_cross_concept_cascades"]["num_final_top1_niches"]) for r in runs]
            outer_all = [float(r["cascades"]["outer_cross_concept_cascades"]["num_all_time_niches"]) for r in runs]
            outer_ev = [float(r["cascades"]["outer_cross_concept_cascades"]["total_events"]) for r in runs]
            in_burst = [float(r["cascades"]["in_burst_concept_shifts"]["num_events"]) for r in runs]
            chains = [float(r["cascades"]["burst_to_burst_chains"]["num_chains"]) for r in runs]
            n_bursts = [float(r.get("num_bursts", 0)) for r in runs]
            casc_extra = {
                "num_bursts": summarize_seeds(n_bursts),
                "burst_top1_retention": summarize_seeds(ret_vals),
                "outer_cascades_final_top1": summarize_seeds(outer_top1),
                "outer_cascades_all_time": summarize_seeds(outer_all),
                "outer_cascades_total_events": summarize_seeds(outer_ev),
                "in_burst_shifts_events": summarize_seeds(in_burst),
                "burst_to_burst_chains": summarize_seeds(chains),
            }
            refined = [r["cascades"]["outer_cross_concept_cascades"].get("num_final_top1_niches_refined_in_place") for r in runs]
            if None not in refined:
                casc_extra["outer_cascades_final_top1_refined_in_place"] = summarize_seeds([float(x) for x in refined])

        arm_summaries[arm] = {
            "display_name": ARM_DISPLAY[arm],
            "num_seeds": len(runs),
            "seeds": [int(r["seed"]) for r in runs],
            "total_evals_per_seed": [int(r.get("total_evals", 0)) for r in runs],
            "total_view_forward_passes_per_seed": [int(r.get("total_view_forward_passes", 0)) for r in runs],
            "mean_wall_time_s": summarize_seeds([float(r.get("wall_time_s", 0.0)) for r in runs]),
            "zero_english_all_seeds_pass": all(bool(r["metrics"]["zero_english_and_literals_pass"]) for r in runs),
            "input_lengths_per_seed": [r.get("input_lengths") for r in runs],
            "metrics": stats_map,
            "cascading_telemetry": casc_extra,
        }

    # Exact eval & forward-pass parity check across seeds
    casc_runs = sorted(all_runs.get("cascading_ast_stitch", []), key=lambda r: int(r["seed"]))
    flat_runs = sorted(all_runs.get("flat_ast_branching", []), key=lambda r: int(r["seed"]))
    direct_runs = sorted(all_runs.get("direct_goal_ast", []), key=lambda r: int(r["seed"]))
    null_runs = sorted(all_runs.get("random_ast_null", []), key=lambda r: int(r["seed"]))

    parity_checks = []
    for rc, rf, rd in zip(casc_runs, flat_runs, direct_runs):
        parity_checks.append(
            {
                "seed": int(rc["seed"]),
                "casc_evals": int(rc["total_evals"]),
                "flat_evals": int(rf["total_evals"]),
                "direct_evals": int(rd["total_evals"]),
                "casc_fwd": int(rc["total_view_forward_passes"]),
                "flat_fwd": int(rf["total_view_forward_passes"]),
                "direct_fwd": int(rd["total_view_forward_passes"]),
                "exact_eval_parity": int(rc["total_evals"]) == int(rf["total_evals"]) == int(rd["total_evals"]),
                "exact_fwd_parity": int(rc["total_view_forward_passes"]) == int(rf["total_view_forward_passes"]) == int(rd["total_view_forward_passes"]),
            }
        )

    # Paired statistical comparisons over the n seeds (ddof=1, k/n wins, exact 2^n sign-flip p, paired-t 95% CI)
    def _pair(runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], key: str, higher: bool = True) -> dict[str, Any]:
        va = [float(r["metrics"][key]) for r in runs_a]
        vb = [float(r["metrics"][key]) for r in runs_b]
        st = paired_seed_stats(va, vb, higher_is_better=higher, seed=42)
        return st.to_dict()

    paired_comparisons = {
        "casc_vs_flat": {
            "valid_occupied_niches_v5": _pair(casc_runs, flat_runs, "valid_occupied_niches_v5", True),
            "v5_max_u_detail_eot": _pair(casc_runs, flat_runs, "v5_max_u_detail_eot", True),
            "v5_top8_u_detail_eot": _pair(casc_runs, flat_runs, "v5_top8_u_detail_eot", True),
            "archive_max_u_detail_eot": _pair(casc_runs, flat_runs, "archive_max_u_detail_eot", True),
            "archive_top8_u_detail_eot": _pair(casc_runs, flat_runs, "archive_top8_u_detail_eot", True),
            "theta_sweep_fact_r": _pair(casc_runs, flat_runs, "theta_sweep_fact_r", True),
            "vendi_score": _pair(casc_runs, flat_runs, "vendi_score", True),
            "koleo_entropy": _pair(casc_runs, flat_runs, "koleo_entropy", True),
        },
        "casc_vs_direct": {
            "valid_occupied_niches_v5": _pair(casc_runs, direct_runs, "valid_occupied_niches_v5", True),
            "v5_max_u_detail_eot": _pair(casc_runs, direct_runs, "v5_max_u_detail_eot", True),
            "v5_top8_u_detail_eot": _pair(casc_runs, direct_runs, "v5_top8_u_detail_eot", True),
            "theta_sweep_fact_r": _pair(casc_runs, direct_runs, "theta_sweep_fact_r", True),
            "theta_sweep_straightness": _pair(casc_runs, direct_runs, "theta_sweep_straightness", True),
            "vendi_score": _pair(casc_runs, direct_runs, "vendi_score", True),
            "lag10_revisit_rate": _pair(casc_runs, direct_runs, "lag10_revisit_rate", False),
        },
        "casc_vs_null": {
            "valid_occupied_niches_v5": _pair(casc_runs, null_runs, "valid_occupied_niches_v5", True),
            "v5_max_u_detail_eot": _pair(casc_runs, null_runs, "v5_max_u_detail_eot", True),
            "v5_top8_u_detail_eot": _pair(casc_runs, null_runs, "v5_top8_u_detail_eot", True),
            "v5_trace_only_top8_u_detail": _pair(casc_runs, null_runs, "v5_trace_only_top8_u_detail", True),
            "theta_sweep_fact_r": _pair(casc_runs, null_runs, "theta_sweep_fact_r", True),
            "archive_degenerate_rate": _pair(casc_runs, null_runs, "archive_degenerate_rate", False),
        },
    }
    for comp, runs_b in (("casc_vs_flat", flat_runs), ("casc_vs_direct", direct_runs), ("casc_vs_null", null_runs)):
        if all("theta_sweep_fact_r_by_execution" in r["metrics"] for r in (*casc_runs, *runs_b)):
            paired_comparisons[comp]["theta_sweep_fact_r_by_execution"] = _pair(
                casc_runs, runs_b, "theta_sweep_fact_r_by_execution", True
            )

    # Phase 6 Go/No-Go Gate Evaluation (00_MASTER_RESEARCH_PLAN.md §5.2 Phase 6):
    # GO iff:
    #   1. Positive concept emergence under AST alpha-renaming + seed-jitter EoT (both full & trace-only)
    #      exceeding Random AST Null;
    #   2. Degenerate / constant-loop rate < 10% (checked on archive elites & final population);
    #   3. Smooth continuous theta_const trajectories with Fact(r) strictly exceeding random & direct AST;
    #   4. Zero English words / string literals / comments across all evolved programs.
    max_degen_gate = float(cfg["audits"]["go_nogo_max_degenerate_rate"])
    casc_m = arm_summaries["cascading_ast_stitch"]["metrics"]
    direct_m = arm_summaries["direct_goal_ast"]["metrics"]
    null_m = arm_summaries["random_ast_null"]["metrics"]

    g_positive_emergence = (
        casc_m["valid_occupied_niches_v5"]["mean"] > null_m["valid_occupied_niches_v5"]["mean"]
        and casc_m["v5_top8_u_detail_eot"]["mean"] > null_m["v5_top8_u_detail_eot"]["mean"]
        and casc_m["trace_only_valid_niches_v5"]["mean"] > 0.0
    )
    g_degen_under_10pct = (
        casc_m["archive_degenerate_rate"]["mean"] < max_degen_gate
        and casc_m["final_pop_degenerate_rate"]["mean"] < max_degen_gate
    )
    g_fact_r_gt_null = casc_m["theta_sweep_fact_r"]["mean"] > null_m["theta_sweep_fact_r"]["mean"]
    g_fact_r_gt_direct = casc_m["theta_sweep_fact_r"]["mean"] > direct_m["theta_sweep_fact_r"]["mean"]
    g_zero_english = bool(arm_summaries["cascading_ast_stitch"]["zero_english_all_seeds_pass"])
    g_exact_parity = all(p["exact_eval_parity"] and p["exact_fwd_parity"] for p in parity_checks)

    all_go = bool(
        g_positive_emergence
        and g_degen_under_10pct
        and g_fact_r_gt_null
        and g_fact_r_gt_direct
        and g_zero_english
        and g_exact_parity
    )
    if all_go:
        verdict = "GO"
    elif g_positive_emergence and g_degen_under_10pct and g_zero_english and (g_fact_r_gt_null or g_fact_r_gt_direct):
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "NO_GO"

    evals = {a: arm_summaries[a]["total_evals_per_seed"] for a in ("cascading_ast_stitch", "random_ast_null")}
    go_nogo = {
        "verdict": verdict,
        # GO needs every gate; CONDITIONAL_GO accepts either of the two Fact(r) gates and is not in the plan.
        "all_registered_clauses_met": all_go,
        "random_null_has_equal_budget": evals["cascading_ast_stitch"] == evals["random_ast_null"],
        "gates": {
            "positive_alpha_eot_emergence_gt_null": bool(g_positive_emergence),
            "degenerate_loop_rate_under_10pct": bool(g_degen_under_10pct),
            "fact_r_strictly_exceeds_random_ast": bool(g_fact_r_gt_null),
            "fact_r_strictly_exceeds_direct_ast": bool(g_fact_r_gt_direct),
            "zero_english_and_literals_verified": bool(g_zero_english),
            "exact_eval_and_v2_forward_parity": bool(g_exact_parity),
        },
        "observed": {
            "casc_valid_niches_v5": casc_m["valid_occupied_niches_v5"]["mean"],
            "null_valid_niches_v5": null_m["valid_occupied_niches_v5"]["mean"],
            "casc_trace_only_niches_v5": casc_m["trace_only_valid_niches_v5"]["mean"],
            "casc_archive_degen_rate": casc_m["archive_degenerate_rate"]["mean"],
            "casc_final_pop_degen_rate": casc_m["final_pop_degenerate_rate"]["mean"],
            "casc_fact_r": casc_m["theta_sweep_fact_r"]["mean"],
            "direct_fact_r": direct_m["theta_sweep_fact_r"]["mean"],
            "null_fact_r": null_m["theta_sweep_fact_r"]["mean"],
        },
    }

    return {
        "experiment": str(cfg["experiment"]["name"]),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_wall_time_s": round(float(total_wall_s), 2),
        "concept_bank_filter": bank_info,
        "parity_checks": parity_checks,
        "arms": arm_summaries,
        "paired_comparisons": paired_comparisons,
        "cross_family_transfer": cross_family,
        "go_nogo": {**go_nogo, "failed_gates": [g for g, ok in go_nogo["gates"].items() if not ok]},
    }


def write_summary_csv(summary: dict[str, Any], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "arm",
        "display_name",
        "valid_niches_v5_mean",
        "valid_niches_v5_sd",
        "trace_only_niches_v5_mean",
        "v5_max_u_detail_mean",
        "v5_max_u_detail_sd",
        "v5_top8_u_detail_mean",
        "v5_top8_u_detail_sd",
        "v5_fp_rate_mean",
        "archive_degen_rate_mean",
        "final_pop_degen_rate_mean",
        "cov_erank_mean",
        "vendi_score_mean",
        "koleo_entropy_mean",
        "lag10_revisit_mean",
        "theta_fact_r_mean",
        "theta_fact_r_sd",
        "theta_straightness_mean",
        "ista_verified_rate_mean",
        "stitch_library_size_mean",
        "stitch_compressed_compression_ratio_mean",
        "evals_per_seed_mean",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for arm in ALL_ARMS:
            a = summary["arms"][arm]
            m = a["metrics"]
            w.writerow(
                {
                    "arm": arm,
                    "display_name": a["display_name"],
                    "valid_niches_v5_mean": round(m["valid_occupied_niches_v5"]["mean"], 4),
                    "valid_niches_v5_sd": round(m["valid_occupied_niches_v5"]["sd_ddof1"], 4),
                    "trace_only_niches_v5_mean": round(m["trace_only_valid_niches_v5"]["mean"], 4),
                    "v5_max_u_detail_mean": round(m["v5_max_u_detail_eot"]["mean"], 4),
                    "v5_max_u_detail_sd": round(m["v5_max_u_detail_eot"]["sd_ddof1"], 4),
                    "v5_top8_u_detail_mean": round(m["v5_top8_u_detail_eot"]["mean"], 4),
                    "v5_top8_u_detail_sd": round(m["v5_top8_u_detail_eot"]["sd_ddof1"], 4),
                    "v5_fp_rate_mean": round(m["v5_fp_rate"]["mean"], 4),
                    "archive_degen_rate_mean": round(m["archive_degenerate_rate"]["mean"], 4),
                    "final_pop_degen_rate_mean": round(m["final_pop_degenerate_rate"]["mean"], 4),
                    "cov_erank_mean": round(m["cov_erank"]["mean"], 4),
                    "vendi_score_mean": round(m["vendi_score"]["mean"], 4),
                    "koleo_entropy_mean": round(m["koleo_entropy"]["mean"], 4),
                    "lag10_revisit_mean": round(m["lag10_revisit_rate"]["mean"], 4),
                    "theta_fact_r_mean": round(m["theta_sweep_fact_r"]["mean"], 4),
                    "theta_fact_r_sd": round(m["theta_sweep_fact_r"]["sd_ddof1"], 4),
                    "theta_straightness_mean": round(m["theta_sweep_straightness"]["mean"], 4),
                    "ista_verified_rate_mean": round(m["ista_verified_rate"]["mean"], 4),
                    "stitch_library_size_mean": round(m["stitch_library_size"]["mean"], 4),
                    "stitch_compressed_compression_ratio_mean": round(
                        m["stitch_compressed_compression_ratio"]["mean"], 4
                    ),
                    "evals_per_seed_mean": round(float(np.mean(a["total_evals_per_seed"])), 1),
                }
            )


def generate_publication_figure(
    summary: dict[str, Any],
    all_runs: dict[str, list[dict[str, Any]]],
    fig_path: Path,
) -> None:
    """Create crisp 4-panel publication-ready figure for Appendix Table A2 / Phase 6."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = {
        "cascading_ast_stitch": "#1b7837",
        "flat_ast_branching": "#2166ac",
        "direct_goal_ast": "#d95f02",
        "random_ast_null": "#737373",
    }
    short_labels = ["Cascading\n+Stitch", "Flat\nBranching", "Direct-Goal\nAST", "Random\nAST Null"]
    x_pos = np.arange(len(ALL_ARMS))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    fig.suptitle(
        "Phase 6 / Track 2B (Substrate B2): Zero-Template Executable Program AST-DAG in Gemma-3-1B + SAE Space "
        f"({summary['arms']['cascading_ast_stitch']['num_seeds']} Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Valid Occupied Niches (V_audit=5) & Top-8 Mean u_detail_eot
    ax = axes[0, 0]
    w = 0.36
    niches_m = [summary["arms"][a]["metrics"]["valid_occupied_niches_v5"]["mean"] for a in ALL_ARMS]
    niches_sd = [summary["arms"][a]["metrics"]["valid_occupied_niches_v5"]["sd_ddof1"] for a in ALL_ARMS]
    bars1 = ax.bar(
        x_pos - w / 2,
        niches_m,
        w,
        yerr=niches_sd,
        capsize=4,
        color=[colors[a] for a in ALL_ARMS],
        alpha=0.90,
        label="Valid Niches (V_audit=5)",
    )
    ax.set_ylabel("Valid Occupied Niches (V_audit=5)", color="#111111")
    ax.set_ylim(0.0, max(niches_m) + max(niches_sd) + 3.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels)
    ax.set_title("A. Open-Ended Concept Discovery & Quality")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    top8_m = [summary["arms"][a]["metrics"]["v5_top8_u_detail_eot"]["mean"] for a in ALL_ARMS]
    top8_sd = [summary["arms"][a]["metrics"]["v5_top8_u_detail_eot"]["sd_ddof1"] for a in ALL_ARMS]
    ax2.errorbar(
        x_pos + w / 2,
        top8_m,
        yerr=top8_sd,
        fmt="o-",
        color="#8c1515",
        linewidth=2.0,
        markersize=6,
        capsize=4,
        label="Top-8 u_detail (V_audit=5)",
    )
    ax2.set_ylim(0.42, 1.12)
    ax2.set_ylabel("Top-8 Mean u_detail_EoT (V_audit=5)", color="#8c1515")
    ax2.tick_params(axis="y", labelcolor="#8c1515")
    for b, val, sd in zip(bars1, niches_m, niches_sd):
        ax.text(
            b.get_x() + b.get_width() / 2,
            val + sd + 0.25,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, frameon=True, framealpha=0.92)

    # Panel B: Degenerate/Constant-Loop Rate (%) vs 10% Go/No-Go Gate + V_audit=5 FP Rate (%)
    ax = axes[0, 1]
    degen_arch = [100.0 * summary["arms"][a]["metrics"]["archive_degenerate_rate"]["mean"] for a in ALL_ARMS]
    degen_pop = [100.0 * summary["arms"][a]["metrics"]["final_pop_degenerate_rate"]["mean"] for a in ALL_ARMS]
    fp_pct = [100.0 * summary["arms"][a]["metrics"]["v5_fp_rate"]["mean"] for a in ALL_ARMS]
    w3 = 0.25
    ax.bar(x_pos - w3, degen_arch, w3, color="#2b83ba", label="Archive Degenerate (%)")
    bars_pop = ax.bar(x_pos, degen_pop, w3, color="#abdda4", edgecolor="#1b7837", label="Final Pop Degenerate (%)")
    ax.bar(x_pos + w3, fp_pct, w3, color="#fdae61", edgecolor="#d95f02", label="V_audit=5 FP Rate (%)")
    for bp, val in zip(bars_pop, degen_pop):
        ax.text(
            bp.get_x() + bp.get_width() / 2,
            val + 0.35,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1b7837",
        )
    ax.axhline(10.0, color="#d7191c", linestyle="--", linewidth=1.6, label="Phase 6 <10% Degenerate Gate")
    ax.set_ylim(0.0, max(16.0, max(degen_pop) + 4.5))
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel("Rate (%)")
    ax.set_title("B. Degenerate Programs and V_audit=5 FP Rate")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.92)

    # Panel C: Continuous theta_const Sweep Fact(r) (Eq. M9) + Seed-42 Smooth Trajectory
    ax = axes[1, 0]
    fact_m = [summary["arms"][a]["metrics"]["theta_sweep_fact_r"]["mean"] for a in ALL_ARMS]
    fact_sd = [summary["arms"][a]["metrics"]["theta_sweep_fact_r"]["sd_ddof1"] for a in ALL_ARMS]
    bars_f = ax.bar(
        x_pos,
        fact_m,
        0.52,
        yerr=fact_sd,
        capsize=4,
        color=[colors[a] for a in ALL_ARMS],
        alpha=0.90,
    )
    # Overlay individual seed dots
    max_y_per_arm = []
    for i, a in enumerate(ALL_ARMS):
        s_vals = [float(r["metrics"]["theta_sweep_fact_r"]) for r in all_runs.get(a, [])]
        jitter = np.linspace(-0.10, 0.10, max(1, len(s_vals)))
        ax.scatter(np.full(len(s_vals), i) + jitter, s_vals, color="#111111", s=22, zorder=5, alpha=0.8)
        max_y_per_arm.append(max(fact_m[i] + fact_sd[i], max(s_vals) if s_vals else 0.0))
    for b, val, top_y in zip(bars_f, fact_m, max_y_per_arm):
        ax.text(
            b.get_x() + b.get_width() / 2,
            top_y + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0.0, max(0.50, max(max_y_per_arm) + 0.09))
    ax.set_ylabel("Eq. (M9) Fact(r)  [15 Elites/Arm, S=11]")
    ax.set_title("C. Continuous theta_const Sweep Axis Sparsity Fact(r)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel D: Seed-42 Smooth theta_const Trajectory OR Cross-Family Held-Out AUROC
    ax = axes[1, 1]
    seed42_casc = next((r for r in all_runs.get("cascading_ast_stitch", []) if int(r["seed"]) == 42), None)
    ex_traj = seed42_casc["theta_sweeps"].get("example_trajectory") if seed42_casc else None

    cf_models = summary.get("cross_family_transfer", {}).get("models", {})
    ok_models = [(mn, md) for mn, md in cf_models.items() if md.get("status") == "ok"]

    if ex_traj and ex_traj.get("steps"):
        steps = ex_traj["steps"]
        xs = [s["param_value"] for s in steps]
        ys = [s["dominant_sae_score"] for s in steps]
        ax.plot(xs, ys, "o-", color="#1b7837", linewidth=2.2, markersize=6, label=f"Dominant SAE: {ex_traj['dominant_concept_label']}")
        ax.fill_between(xs, min(ys) * 0.95, ys, color="#1b7837", alpha=0.12)
        ax.set_xlabel(f"Continuous Parameter ({ex_traj['param_kind']} #{ex_traj['param_target_id']})")
        ax.set_ylabel("Calibrated SAE Activation s_k+(theta)")
        ax.set_title(
            f"D. Seed-42 Smooth theta_const Trajectory (Fact={ex_traj['fact_r']:.3f}, Mono={ex_traj['monotonicity']:.2f})"
        )
        ax.grid(True, alpha=0.25, linestyle="--")
        # Add clean annotation box with Cross-Family AUROC summary
        cf_lines = []
        for mn, md in ok_models:
            c_arm = md.get("by_arm", {}).get("cascading_ast_stitch", {})
            short_m = mn.split("/")[-1]
            cf_lines.append(
                f"{short_m}: z={c_arm.get('mean_target_zscore', 0.0):+.2f}, AUROC={c_arm.get('mean_auroc', 0.5):.3f}"
            )
        if cf_lines:
            ax.text(
                0.03,
                0.05,
                "Held-Out Cross-Family Transfer:\n" + "\n".join(cf_lines),
                transform=ax.transAxes,
                fontsize=8,
                verticalalignment="bottom",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#cccccc"),
            )
        ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    else:
        # Fallback bar chart of cross-family AUROCs
        m_names = [mn.split("/")[-1] for mn, _ in ok_models]
        aurocs = [md["by_arm"].get("cascading_ast_stitch", {}).get("mean_auroc", 0.5) for _, md in ok_models]
        ax.bar(np.arange(len(m_names)), aurocs, color="#2166ac", width=0.45)
        ax.axhline(0.5, color="#737373", linestyle="--", label="Chance (0.50)")
        ax.set_xticks(np.arange(len(m_names)))
        ax.set_xticklabels(m_names)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Cross-Family Transfer AUROC")
        ax.set_title("D. Held-Out Cross-Family Transfer Audit")
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def input_length_report_lines(summary: dict[str, Any]) -> list[str]:
    """Report lines on programs cut at the teacher's input limit; empty for runs that did not record it."""
    out: list[str] = []
    for arm in ALL_ARMS:
        recs = [x for x in summary["arms"][arm].get("input_lengths_per_seed", []) if x]
        if recs:
            out.append(
                f"- `{arm}`: programs cut `{sum(x['programs_truncated'] for x in recs)}/{sum(x['programs_encoded'] for x in recs)}`, "
                f"elites cut `{sum(x['elites_truncated'] for x in recs)}`, longest `{max(x['max_tokens'] for x in recs)}` tokens "
                f"(`max_length={recs[0]['max_length']}`, `len_max={recs[0]['len_max']}`)"
            )
    if not out:
        return []
    return ["**Teacher input length** (tokens of the longest view, before the cut at `max_length`):", "", *out, ""]


def gate_evidence(summary: dict[str, Any], comparison: str, metric: str) -> str:
    """Wins, exact p and interval behind a gate that compares two means; the gate itself tests none of them."""
    st = summary["paired_comparisons"][comparison][metric]
    return (
        f"ahead on `{st['a_wins']}/{st['n']}` seeds, two-sided `p={st['p_two_sided']:.4f}`, "
        f"difference `{st['diff_mean']:+.4f}` `[{st['ci95_diff_lo']:+.4f}, {st['ci95_diff_hi']:+.4f}]`"
    )


def descriptive_gate_lines(summary: dict[str, Any]) -> list[str]:
    """Readings beside the registered gates; they decide nothing. A line is left out where the runs lack its data."""
    go = summary["go_nogo"]
    arms = summary["arms"]
    casc, null = arms["cascading_ast_stitch"], arms["random_ast_null"]
    n = int(casc["num_seeds"])
    out: list[str] = []
    if go["failed_gates"]:
        out.append(
            f"- The plan asks for every gate. Not met: {', '.join(f'`{g}`' for g in go['failed_gates'])}. "
            "`CONDITIONAL_GO` accepts either of the two `Fact(r)` gates and is not part of the plan."
        )
    out.append(
        f"- The gates that compare two arms compare bare means. A lead on at least {required_wins(n)} of {n} seeds, which none of them asks "
        f"for, is itself reached in {100 * null_pass_rate(n):.0f}% of comparisons without a difference."
    )
    if not go["random_null_has_equal_budget"]:
        out.append(
            f"- The random null evaluated `{null['total_evals_per_seed'][0]}` programs per seed and Cascading `{casc['total_evals_per_seed'][0]}`. "
            "The number of niches and the Top-8 margins grow with the number of programs drawn, so the emergence gate and every row against the "
            "null compare samples of unequal size."
        )
    if "theta_sweep_fact_r_by_execution" in casc["metrics"]:
        for comp, name in (("casc_vs_null", "random null"), ("casc_vs_direct", "Direct-Goal")):
            st = summary["paired_comparisons"][comp].get("theta_sweep_fact_r_by_execution")
            if st:
                out.append(
                    f"- `Fact(r)` with sweeps judged by execution only, not by the length of the text: Cascading `{st['a_mean']:.4f}` against "
                    f"{name} `{st['b_mean']:.4f}` ({gate_evidence(summary, comp, 'theta_sweep_fact_r_by_execution')})."
                )
        out.append(
            "- Sweeps that count as zero for their length alone, per seed: "
            + ", ".join(f"`{a}` `{arms[a]['metrics']['theta_sweeps_zero_for_length']['mean']:.1f}`" for a in ALL_ARMS if "theta_sweeps_zero_for_length" in arms[a]["metrics"])
            + "."
        )
    if "final_pop_degenerate_rate_five_shifts" in casc["metrics"]:
        out.append(
            "- Final population degenerate at any of the five shifts at which the archive screens (the gate uses one shift): "
            + ", ".join(f"`{a}` `{100 * arms[a]['metrics']['final_pop_degenerate_rate_five_shifts']['mean']:.1f}%`" for a in ALL_ARMS if "final_pop_degenerate_rate_five_shifts" in arms[a]["metrics"])
            + "."
        )
    if "trace_only_niches_on_niche_concept" in casc["metrics"]:
        out.append(
            "- The margins of the audit belong to whichever concept is highest. Niches whose own concept stays positive, on source and trace / on "
            "the trace alone: "
            + ", ".join(
                f"`{a}` `{arms[a]['metrics']['valid_niches_on_niche_concept']['mean']:.1f}` / `{arms[a]['metrics']['trace_only_niches_on_niche_concept']['mean']:.1f}`"
                for a in ALL_ARMS if "trace_only_niches_on_niche_concept" in arms[a]["metrics"]
            )
            + "."
        )
    return ["**Beside the gates (descriptive):**", "", *out, ""]


def write_phase6_report(
    summary: dict[str, Any],
    all_runs: dict[str, list[dict[str, Any]]],
    report_path: Path,
    fig_path: Path,
) -> None:
    """Write comprehensive Phase 6 / Track 2B Markdown report with concrete Seed-42 programs."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    go = summary["go_nogo"]
    b_info = summary["concept_bank_filter"]
    n_s = int(summary["arms"]["cascading_ast_stitch"]["num_seeds"])
    parity = summary["parity_checks"]
    n_parity = sum(p["exact_eval_parity"] and p["exact_fwd_parity"] for p in parity)

    def _pm(arm: str, key: str, fmt: str = ".3f") -> str:
        st = summary["arms"][arm]["metrics"].get(key)
        return f"{st['mean']:{fmt}} ± {st['sd_ddof1']:{fmt}}" if st else "—"

    def _row(label: str, key: str, fmt: str) -> list[str]:
        """Table row of a reading that older runs may lack; no row if no arm has it."""
        cells = [_pm(a, key, fmt) for a in ALL_ARMS]
        return [f"| **{label}** | {' | '.join(cells)} |"] if set(cells) != {"—"} else []

    lines: list[str] = [
        "# Phase 6 / Track 2B (`Substrate B2`) Report: Zero-Template Executable Program AST-DAG in Frozen LLM+SAE Space",
        "",
        f"**Timestamp (UTC):** `{summary['timestamp_utc']}`  ",
        f"**Frozen Teacher:** `google/gemma-3-1b-pt` (`L17`, Trunc 18L, BF16, 6 physical CPU threads) + `google/gemma-scope-2-1b-pt` (`16k` JumpReLU, `apply_b_dec_to_input=False`)  ",
        f"**Read-Only Phase-0 Artifact:** `llm_efe_picbreeder/outputs/shared/phase0_sanity_gemma3_1b/whitening_and_concepts.pt`  ",
        f"**Concept Bank Filtering (in-script):** `{b_info['raw_pos_concepts']} -> {b_info['filtered_pos_concepts']}` semantic concepts (`{b_info['dropped_count']}` BPE suffix/fragment features filtered; `12` SAE negative controls retained)  ",
        *([f"**Config:** `{summary['config_path']}`  ", code_line(summary["code_of_runs"])[2:] + "  "] if "code_of_runs" in summary else []),
        f"**Matched Seeds:** `{sorted({int(x) for a_s in summary['arms'].values() for x in a_s.get('seeds', [])})}` (`ddof=1` across seeds; `ddof=0` inside `u_EoT^sd`)  ",
        f"**Total Wall-Clock Time:** `{summary['total_wall_time_s']:.1f} s` (`{summary['total_wall_time_s'] / 60.0:.2f} min`)  ",
        f"**Phase 6 Go / No-Go Verdict:** **`{go['verdict']}`**",
        "",
        "---",
        "",
        "## 1. Phase 6 Go / No-Go Gate Evaluation",
        "",
        "| Gate Criterion | Status | Observed Value |",
        "| :--- | :---: | :--- |",
        f"| Zero natural-language string literals / English words / comments | **{'PASS' if go['gates']['zero_english_and_literals_verified'] else 'FAIL'}** | {'every niche head' if go['gates']['zero_english_and_literals_verified'] else 'not every niche head'} passed `check_zero_english_and_literals` |",
        f"| Exact Eval & `V=2` Forward-Pass Parity (`Cascading == Flat == Direct`) | **{'PASS' if go['gates']['exact_eval_and_v2_forward_parity'] else 'FAIL'}** | `{n_parity}/{len(parity)}` seeds exact match (`{parity[0]['casc_evals']}` evals / `{parity[0]['casc_fwd']}` passes) |",
        f"| Positive Concept Emergence under `V_audit=5` AST $\\alpha$-Renaming + Seed-Jitter EoT (`> Random Null`) | **{'PASS' if go['gates']['positive_alpha_eot_emergence_gt_null'] else 'FAIL'}** | Cascading `{go['observed']['casc_valid_niches_v5']:.2f}` vs. Null `{go['observed']['null_valid_niches_v5']:.2f}` valid niches (Trace-Only: `{go['observed']['casc_trace_only_niches_v5']:.2f}`); {gate_evidence(summary, 'casc_vs_null', 'valid_occupied_niches_v5')}; "
        f"evaluations per seed `{summary['arms']['cascading_ast_stitch']['total_evals_per_seed'][0]}` against `{summary['arms']['random_ast_null']['total_evals_per_seed'][0]}` |",
        f"| Degenerate / Constant-Loop Rate `< 10%` | **{'PASS' if go['gates']['degenerate_loop_rate_under_10pct'] else 'FAIL'}** | Archive `{100*go['observed']['casc_archive_degen_rate']:.2f}%`, Final Pop `{100*go['observed']['casc_final_pop_degen_rate']:.2f}%` |",
        f"| Smooth Continuous $\\theta_{{\\text{{const}}}}$ $\\mathrm{{Fact}}(r)$ > Random AST Null | **{'PASS' if go['gates']['fact_r_strictly_exceeds_random_ast'] else 'FAIL'}** | Cascading `{go['observed']['casc_fact_r']:.4f}` vs. Random Null `{go['observed']['null_fact_r']:.4f}`; {gate_evidence(summary, 'casc_vs_null', 'theta_sweep_fact_r')} |",
        f"| Smooth Continuous $\\theta_{{\\text{{const}}}}$ $\\mathrm{{Fact}}(r)$ > Direct-Goal AST | **{'PASS' if go['gates']['fact_r_strictly_exceeds_direct_ast'] else 'FAIL'}** | Cascading `{go['observed']['casc_fact_r']:.4f}` vs. Direct-Goal `{go['observed']['direct_fact_r']:.4f}`; {gate_evidence(summary, 'casc_vs_direct', 'theta_sweep_fact_r')} |",
        "",
        *descriptive_gate_lines(summary),
        f"![Phase 6 Track 2B Overview](figures/{fig_path.name})",
        "",
        "---",
        "",
        f"## 2. Appendix Table A2: {n_s}-Seed Track-2B Benchmark (`mean ± SD`, `ddof=1`)",
        "",
        "| Metric | Cascading AST + Stitch | Flat Branching AST | Direct-Goal AST | Random AST Null |",
        "| :--- | :---: | :---: | :---: | :---: |",
        "| **Evaluations per seed** | " + " | ".join(", ".join(str(x) for x in sorted(set(summary["arms"][a]["total_evals_per_seed"]))) for a in ALL_ARMS) + " |",
        f"| **Valid Occupied Niches (`V_audit=5`)** | **{_pm('cascading_ast_stitch', 'valid_occupied_niches_v5', '.2f')}** | {_pm('flat_ast_branching', 'valid_occupied_niches_v5', '.2f')} | {_pm('direct_goal_ast', 'valid_occupied_niches_v5', '.2f')} | {_pm('random_ast_null', 'valid_occupied_niches_v5', '.2f')} |",
        f"| **Execution-Trace-Only Valid Niches (`V_audit=5`)** | **{_pm('cascading_ast_stitch', 'trace_only_valid_niches_v5', '.2f')}** | {_pm('flat_ast_branching', 'trace_only_valid_niches_v5', '.2f')} | {_pm('direct_goal_ast', 'trace_only_valid_niches_v5', '.2f')} | {_pm('random_ast_null', 'trace_only_valid_niches_v5', '.2f')} |",
        f"| **Archive Max $u_{{\\text{{detail,EoT}}}}$ (`V=2`)** | **{_pm('cascading_ast_stitch', 'archive_max_u_detail_eot')}** | {_pm('flat_ast_branching', 'archive_max_u_detail_eot')} | {_pm('direct_goal_ast', 'archive_max_u_detail_eot')} | {_pm('random_ast_null', 'archive_max_u_detail_eot')} |",
        f"| **Archive Top-8 $u_{{\\text{{detail,EoT}}}}$ (`V=2`)** | **{_pm('cascading_ast_stitch', 'archive_top8_u_detail_eot')}** | {_pm('flat_ast_branching', 'archive_top8_u_detail_eot')} | {_pm('direct_goal_ast', 'archive_top8_u_detail_eot')} | {_pm('random_ast_null', 'archive_top8_u_detail_eot')} |",
        f"| **Verified Max $u_{{\\text{{detail,EoT}}}}$ (`V_audit=5`)** | **{_pm('cascading_ast_stitch', 'v5_max_u_detail_eot')}** | {_pm('flat_ast_branching', 'v5_max_u_detail_eot')} | {_pm('direct_goal_ast', 'v5_max_u_detail_eot')} | {_pm('random_ast_null', 'v5_max_u_detail_eot')} |",
        f"| **Verified Top-8 $u_{{\\text{{detail,EoT}}}}$ (`V_audit=5`)** | **{_pm('cascading_ast_stitch', 'v5_top8_u_detail_eot')}** | {_pm('flat_ast_branching', 'v5_top8_u_detail_eot')} | {_pm('direct_goal_ast', 'v5_top8_u_detail_eot')} | {_pm('random_ast_null', 'v5_top8_u_detail_eot')} |",
        f"| **Trace-Only Top-8 $u_{{\\text{{detail}}}}$ (`V_audit=5`)** | **{_pm('cascading_ast_stitch', 'v5_trace_only_top8_u_detail')}** | {_pm('flat_ast_branching', 'v5_trace_only_top8_u_detail')} | {_pm('direct_goal_ast', 'v5_trace_only_top8_u_detail')} | {_pm('random_ast_null', 'v5_trace_only_top8_u_detail')} |",
        *_row("Programs behind each Top-8 mean", "programs_in_top8_mean", ".1f"),
        *_row("Nodes per niche head, as printed", "mean_active_nodes", ".1f"),
        *_row("Nodes per niche head, macros expanded", "mean_expanded_nodes", ".1f"),
        f"| **Multi-View `V_audit=5` FP Rate** | {_pm('cascading_ast_stitch', 'v5_fp_rate')} | {_pm('flat_ast_branching', 'v5_fp_rate')} | {_pm('direct_goal_ast', 'v5_fp_rate')} | {_pm('random_ast_null', 'v5_fp_rate')} |",
        f"| **Archive Degenerate/Constant-Loop Rate** | **{_pm('cascading_ast_stitch', 'archive_degenerate_rate')}** | {_pm('flat_ast_branching', 'archive_degenerate_rate')} | {_pm('direct_goal_ast', 'archive_degenerate_rate')} | {_pm('random_ast_null', 'archive_degenerate_rate')} |",
        f"| **Final Pop Degenerate/Constant-Loop Rate** | **{_pm('cascading_ast_stitch', 'final_pop_degenerate_rate')}** | {_pm('flat_ast_branching', 'final_pop_degenerate_rate')} | {_pm('direct_goal_ast', 'final_pop_degenerate_rate')} | {_pm('random_ast_null', 'final_pop_degenerate_rate')} |",
        f"| **Whitened Covariance `eRank`** | {_pm('cascading_ast_stitch', 'cov_erank', '.2f')} | {_pm('flat_ast_branching', 'cov_erank', '.2f')} | {_pm('direct_goal_ast', 'cov_erank', '.2f')} | {_pm('random_ast_null', 'cov_erank', '.2f')} |",
        f"| **Vendi Score (`qVS`)** | {_pm('cascading_ast_stitch', 'vendi_score', '.2f')} | {_pm('flat_ast_branching', 'vendi_score', '.2f')} | {_pm('direct_goal_ast', 'vendi_score', '.2f')} | {_pm('random_ast_null', 'vendi_score', '.2f')} |",
        f"| **KoLeo Entropy** | {_pm('cascading_ast_stitch', 'koleo_entropy')} | {_pm('flat_ast_branching', 'koleo_entropy')} | {_pm('direct_goal_ast', 'koleo_entropy')} | {_pm('random_ast_null', 'koleo_entropy')} |",
        f"| **Lag-10 Revisit Rate** | {_pm('cascading_ast_stitch', 'lag10_revisit_rate')} | {_pm('flat_ast_branching', 'lag10_revisit_rate')} | {_pm('direct_goal_ast', 'lag10_revisit_rate')} | {_pm('random_ast_null', 'lag10_revisit_rate')} |",
        f"| **Continuous $\\theta_{{\\text{{const}}}}$ $\\mathrm{{Fact}}(r)$ (Eq. M9)** | **{_pm('cascading_ast_stitch', 'theta_sweep_fact_r', '.4f')}** | {_pm('flat_ast_branching', 'theta_sweep_fact_r', '.4f')} | {_pm('direct_goal_ast', 'theta_sweep_fact_r', '.4f')} | {_pm('random_ast_null', 'theta_sweep_fact_r', '.4f')} |",
        *_row("$\\mathrm{Fact}(r)$, sweeps judged by execution only", "theta_sweep_fact_r_by_execution", ".4f"),
        f"| **$\\theta_{{\\text{{const}}}}$ Path Straightness** | {_pm('cascading_ast_stitch', 'theta_sweep_straightness')} | {_pm('flat_ast_branching', 'theta_sweep_straightness')} | {_pm('direct_goal_ast', 'theta_sweep_straightness')} | {_pm('random_ast_null', 'theta_sweep_straightness')} |",
        f"| **$\\theta_{{\\text{{const}}}}$ Valid Sweep Fraction** | {_pm('cascading_ast_stitch', 'theta_sweep_valid_frac')} | {_pm('flat_ast_branching', 'theta_sweep_valid_frac')} | {_pm('direct_goal_ast', 'theta_sweep_valid_frac')} | {_pm('random_ast_null', 'theta_sweep_valid_frac')} |",
        f"| **5-Step ISTA Verified Concept Rate** | {_pm('cascading_ast_stitch', 'ista_verified_rate')} | {_pm('flat_ast_branching', 'ista_verified_rate')} | {_pm('direct_goal_ast', 'ista_verified_rate')} | {_pm('random_ast_null', 'ista_verified_rate')} |",
        f"| **5-Step ISTA Code Cosine Agreement** | {_pm('cascading_ast_stitch', 'ista_code_cosine')} | {_pm('flat_ast_branching', 'ista_code_cosine')} | {_pm('direct_goal_ast', 'ista_code_cosine')} | {_pm('random_ast_null', 'ista_code_cosine')} |",
        "",
        *input_length_report_lines(summary),
        f"### Paired {n_s}-Seed Statistical Comparisons (Exact $2^{{{n_s}}}$ Sign-Flip & Paired-t 95% CI)",
        "",
        "| Comparison | Metric | Mean Diff (`A - B`) | Paired Wins | Exact $p_{\\text{two}}$ | Exact $p_{\\text{one}}$ | Paired-t 95% CI |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for comp_name, cmap in summary["paired_comparisons"].items():
        for m_key, st in cmap.items():
            lines.append(
                f"| `{comp_name}` | `{m_key}` | `{st['diff_mean']:+.4f}` | `{st['a_wins']}/{st['n']}` | `{st['p_two_sided']:.4f}` | `{st['p_one_sided']:.4f}` | `[{st['ci95_diff_lo']:+.4f}, {st['ci95_diff_hi']:+.4f}]` |"
            )

    # Cascading & Stitch macro telemetry
    ct = summary["arms"]["cascading_ast_stitch"]["cascading_telemetry"]
    cm = summary["arms"]["cascading_ast_stitch"]["metrics"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Two-Timescale Cascading Exaptation & `Stitch` Sub-AST Macro Reuse",
            "",
            f"- **Bursts Executed / Seed:** `{ct['num_bursts']['mean']:.2f} ± {ct['num_bursts']['sd_ddof1']:.2f}`",
            f"- **Burst `#1` Retention:** `{100.0 * ct['burst_top1_retention']['mean']:.1f}% ± {100.0 * ct['burst_top1_retention']['sd_ddof1']:.1f}%`",
            f"- **True Outer-Only Cross-Concept Cascades:** `{ct['outer_cascades_final_top1']['mean']:.2f} ± {ct['outer_cascades_final_top1']['sd_ddof1']:.2f}` final `#1` niches (`{ct['outer_cascades_all_time']['mean']:.2f}` all-time niches, `{ct['outer_cascades_total_events']['mean']:.1f}` total events)"
            + (
                f"; `{ct['outer_cascades_final_top1_refined_in_place']['mean']:.2f}` further final `#1` niches were won by an outer cascade and then refined in place by a burst"
                if "outer_cascades_final_top1_refined_in_place" in ct
                else ""
            ),
            f"- **In-Burst Concept Shifts (Cleanly Separated):** `{ct['in_burst_shifts_events']['mean']:.2f} ± {ct['in_burst_shifts_events']['sd_ddof1']:.2f}` events",
            f"- **Multi-Hop Burst-to-Burst Chains:** `{ct['burst_to_burst_chains']['mean']:.2f} ± {ct['burst_to_burst_chains']['sd_ddof1']:.2f}`",
            f"- **`Stitch` Macro Library Size:** `{cm['stitch_library_size']['mean']:.2f} ± {cm['stitch_library_size']['sd_ddof1']:.2f}` extracted sub-AST macros/seed",
            f"- **`Stitch` Live Macro Calls / Elite:** `{cm['stitch_live_mean_macro_calls']['mean']:.3f}` (live compression `{cm['stitch_live_compression_ratio']['mean']:.3f}×`); **Lossless Compressed:** `{cm['stitch_compressed_mean_macro_calls']['mean']:.3f}` calls/elite (`{cm['stitch_compressed_compression_ratio']['mean']:.3f}×` compression, `{cm['stitch_mdl_savings_bits']['mean']:.1f}` MDL bits saved/seed)",
            "",
            "---",
            "",
            "## 4. Cross-Family Held-Out Transfer Audit (`Pythia-160M` & `GPT-2` DiffMean Probes)",
            "",
            "| External Model Family | Arm | Elites Audited | Concepts | Mean Target z-Score | Positive-z % | Mean AUROC | $p_{\\text{one}} (z>0)$ |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for mn, md in summary.get("cross_family_transfer", {}).get("models", {}).items():
        if md.get("status") != "ok":
            lines.append(f"| `{mn}` | — | — | — | `{md.get('status')}` | — | — | — |")
            continue
        for arm in ALL_ARMS:
            ar = md.get("by_arm", {}).get(arm, {})
            lines.append(
                f"| `{mn}` | `{arm}` | {ar.get('num_elites', 0)} | {ar.get('num_concepts_tested', 0)} | `{ar.get('mean_target_zscore', 0.0):+.3f} ± {ar.get('sd_target_zscore', 0.0):.3f}` | `{100.0 * ar.get('positive_z_fraction', 0.0):.1f}%` | `{ar.get('mean_auroc', 0.5):.3f}` | `{ar.get('p_value_one_sided_gt0', 1.0):.4f}` |"
            )

    # Concrete Seed-42 Evolved Programs & Smooth Continuous theta_const Sweep Trajectory
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Concrete Seed-42 Evolved Zero-Template Executable Programs & $\\theta_{\\text{const}}$ Trajectory",
            "",
        ]
    )

    s42 = next((r for r in all_runs.get("cascading_ast_stitch", []) if int(r["seed"]) == 42), None)
    if s42 is not None:
        elites_s42 = sorted(
            [e for e in s42.get("top1_elites", []) if not e.get("is_degenerate", False)],
            key=lambda e: float(e.get("v5_u_detail", 0.0)),
            reverse=True,
        )[:5]
        lines.append("### Top-5 Seed-42 `cascading_ast_stitch` Elites (Zero English Words / Zero Templates)")
        lines.append("")
        for rank_i, el in enumerate(elites_s42, start=1):
            lines.append(
                f"#### Elite #{rank_i} — Concept `{el['concept_label']}` "
                f"(`V_audit=5 u_detail={el['v5_u_detail']:.3f}`, `margin={el['v5_margin']:.3f}`, "
                f"`Trace-Only u_detail={el['v5_trace_only_u_detail']:.3f}`, "
                f"`nodes={el['num_nodes']}`, `gen={el['generation']}`)"
            )
            lines.append("```text")
            lines.append(f"AST + Trace: {el['text_full']}")
            lines.append("8x8 Executed Cellular Grid:")
            for gr in el["grid_8x8_rows"]:
                lines.append(f"  {gr}")
            lines.append("```")
            lines.append("")

        traj = s42.get("theta_sweeps", {}).get("example_trajectory")
        if traj and traj.get("steps"):
            lines.append(
                f"### Seed-42 Continuous $\\theta_{{\\text{{const}}}}$ Sweep Trajectory "
                f"(Genome `#{traj['genome_id']}`, `{traj['param_kind']} #{traj['param_target_id']}`, "
                f"Dominant SAE Concept `{traj['dominant_concept_label']}`, "
                f"`Fact(r) = {traj['fact_r']:.4f}`, `Hoyer = {traj['hoyer_sparsity']:.3f}`, "
                f"`Mono = {traj['monotonicity']:.3f}`, `Straightness = {traj['path_straightness']:.3f}`)"
            )
            lines.append("")
            lines.append("| Step | $\\Delta$ | $\\theta_j$ | Calibrated SAE Score | $R_{\\text{exec}}$ | Executed Sequence (`t=0,2..14`) |")
            lines.append("| :---: | :---: | :---: | :---: | :---: | :--- |")
            for st in traj["steps"]:
                lines.append(
                    f"| {st['step']} | `{st['delta']:+.2f}` | `{st['param_value']:.3f}` | `{st['dominant_sae_score']:.4f}` | `{st['r_exec']:.2f}` | `{st['seq_quant_8']}` |"
                )
            lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 6. Scientific Diagnosis (Computed Dynamically)",
            "",
            f"- **Overall Phase 6 Verdict:** `{go['verdict']}` (`{sum(go['gates'].values())}/{len(go['gates'])}` gates passed)"
            + (f"; not met: {', '.join(f'`{g}`' for g in go['failed_gates'])}" if go["failed_gates"] else "")
            + ".",
            f"- **Zero-Template Niche Discovery (`V_audit=5`):** `cascading_ast_stitch` = `{_pm('cascading_ast_stitch', 'valid_occupied_niches_v5', '.2f')}` "
            f"vs. `flat_ast_branching` = `{_pm('flat_ast_branching', 'valid_occupied_niches_v5', '.2f')}`, "
            f"`direct_goal_ast` = `{_pm('direct_goal_ast', 'valid_occupied_niches_v5', '.2f')}`, "
            f"`random_ast_null` = `{_pm('random_ast_null', 'valid_occupied_niches_v5', '.2f')}`.",
            f"- **Continuous `theta_const` Sweep `Fact(r)`:** `cascading_ast_stitch` = `{_pm('cascading_ast_stitch', 'theta_sweep_fact_r', '.4f')}`, "
            f"`flat_ast_branching` = `{_pm('flat_ast_branching', 'theta_sweep_fact_r', '.4f')}`, "
            f"`direct_goal_ast` = `{_pm('direct_goal_ast', 'theta_sweep_fact_r', '.4f')}`, "
            f"`random_ast_null` = `{_pm('random_ast_null', 'theta_sweep_fact_r', '.4f')}`.",
            f"- **Top-8 `u_detail_eot` (`V_audit=5`):** `cascading_ast_stitch` = `{_pm('cascading_ast_stitch', 'v5_top8_u_detail_eot', '.3f')}` "
            f"vs. `flat_ast_branching` = `{_pm('flat_ast_branching', 'v5_top8_u_detail_eot', '.3f')}`.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def load_evaluator(cfg: dict[str, Any], phase0_path: Path) -> tuple[Track2BAlphaEoTEvaluator, CuratedConceptBank, dict[str, Any]]:
    """Load the frozen language model, its SAE, the whitening and the concept bank; return the evaluator, the bank it reads and its filter record."""
    n_threads = int(cfg["experiment"].get("num_threads", 6))
    local_only = bool(cfg["experiment"].get("local_files_only", True))
    whitening, raw_bank, _ = load_phase0_whitening_and_bank(phase0_path)

    t_load = time.perf_counter()
    sae = load_gemma_scope2_sae(
        str(cfg["teacher"]["sae_repo_id"]),
        layer=int(cfg["teacher"]["sae_layer"]),
        width=str(cfg["teacher"]["sae_width"]),
        l0=str(cfg["teacher"]["sae_l0"]),
        site=str(cfg["teacher"]["sae_site"]),
        local_files_only=local_only,
    )
    encoder = LLMTeacherSAEEncoder.from_pretrained(
        str(cfg["teacher"]["model_id"]),
        sae=sae,
        hook_layer=int(cfg["teacher"]["hook_layer"]),
        hook_site=str(cfg["teacher"]["hook_site"]),
        cpu_bf16=bool(cfg["experiment"].get("cpu_bf16", True)),
        local_files_only=local_only,
        num_threads=n_threads,
        **encoder_options(cfg["teacher"]),
    )
    print(f"[Phase 6] Loaded Gemma-3-1B + Gemma Scope 2 16k in {time.perf_counter() - t_load:.2f}s", flush=True)

    if bool(cfg["teacher"].get("filter_subword_concepts", True)):
        clean_bank, bank_info = filter_subword_concepts(raw_bank, encoder)
    else:
        clean_bank = raw_bank
        bank_info = {
            "raw_pos_concepts": int(raw_bank.num_pos_sae),
            "filtered_pos_concepts": int(raw_bank.num_pos_sae),
            "dropped_count": 0,
            "dropped_features": [],
        }
    print(
        f"[Phase 6] Concept bank ready: {bank_info['filtered_pos_concepts']}/{bank_info['raw_pos_concepts']} "
        f"semantic concepts (+ {clean_bank.num_neg_sae} SAE neg controls)",
        flush=True,
    )

    evaluator = Track2BAlphaEoTEvaluator(
        encoder,
        clean_bank,
        whitening,
        render_mode=str(cfg["substrate"]["render_mode"]),  # type: ignore[arg-type]
        include_grid=bool(cfg["substrate"]["include_grid"]),
        tau=float(cfg["teacher"]["tau"]),
        top_q=float(cfg["teacher"]["top_q"]),
        max_length=int(cfg["teacher"]["max_length"]),
        # Configurations without the next two entries keep the registered protocol: length counted
        # after the cut at max_length, and the default execution-validity limits.
        length_before_truncation=bool(cfg["teacher"].get("length_before_truncation", False)),
        exec_validity_config=ExecValidityConfig(**(cfg.get("exec_validity") or {})),
        concept_labels=make_clean_concept_labels(clean_bank),
        use_neg_diffmean=bool(cfg["teacher"].get("use_neg_diffmean", False)),
    )
    return evaluator, clean_bank, bank_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 / Track 2B Executable Program AST-DAG Benchmark")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--resume", action="store_true", help="Resume from completed per-run JSON checkpoints")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Optional subset of seeds")
    parser.add_argument("--arms", type=str, nargs="*", default=None, help="Optional subset of arms")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    n_threads = int(cfg["experiment"].get("num_threads", 6))
    n_interop = int(cfg["experiment"].get("num_interop_threads", 1))
    torch.set_num_threads(n_threads)
    torch.set_num_interop_threads(n_interop)

    out_dir = PKG_ROOT / str(cfg["experiment"]["output_dir"])
    runs_dir = out_dir / "runs"
    fig_dir = out_dir / "figures"
    runs_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (args.seeds if args.seeds else cfg["experiment"]["seeds"])]
    arms = [str(a) for a in (args.arms if args.arms else ALL_ARMS)]

    t_global = time.perf_counter()
    print(
        f"[Phase 6 Track 2B] Starting benchmark: seeds={seeds}, arms={arms}, "
        f"threads={n_threads}, resume={args.resume}",
        flush=True,
    )

    # 1. Load read-only Phase-0 whitening & concept bank + frozen Gemma-3-1B & Gemma Scope 2
    artifact_path = PKG_ROOT / str(cfg["experiment"]["phase0_artifact"])
    record = code_record(REPO_ROOT, artifact_path)
    evaluator, clean_bank, bank_info = load_evaluator(cfg, artifact_path)
    encoder, whitening, concept_labels = evaluator.encoder, evaluator.whitening, evaluator.concept_labels

    sub_c = cfg["substrate"]
    ast_cfg = ProgramASTConfig(
        max_nodes=int(sub_c["max_nodes"]),
        max_depth=int(sub_c["max_depth"]),
        const_mutate_rate=float(sub_c["const_mutate_rate"]),
        const_sigma=float(sub_c["const_sigma"]),
        weight_mutate_rate=float(sub_c["weight_mutate_rate"]),
        weight_sigma=float(sub_c["weight_sigma"]),
        op_mutate_rate=float(sub_c["op_mutate_rate"]),
        split_edge_rate=float(sub_c["split_edge_rate"]),
        add_branch_rate=float(sub_c["add_branch_rate"]),
        insert_macro_rate=float(sub_c["insert_macro_rate"]),
        toggle_or_prune_rate=float(sub_c["toggle_or_prune_rate"]),
        crossover_rate=float(sub_c["crossover_rate"]),
        target_species=int(sub_c["target_species"]),
        crossover_keeps_fitter_inputs=bool(sub_c.get("crossover_keeps_fitter_inputs", False)),
        guard_operands=bool(sub_c.get("guard_operands", False)),
    )

    ev_c = cfg["evolution"]
    all_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in ALL_ARMS}

    # Deterministic fallback target concepts if direct_goal_ast runs standalone
    fallback_targets = [i for i, lbl in enumerate(concept_labels) if any(k in lbl.lower() for k in ("zero", "error", "arithmetic", "unicode", "value"))]
    if len(fallback_targets) < len(seeds):
        fallback_targets.extend(list(range(len(seeds))))

    def _p6_run_fp(arm_name: str, seed_val: int) -> str:
        raw = json.dumps({"arm": str(arm_name), "seed": int(seed_val), "cfg": cfg}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    # Always run cascading_ast_stitch before dependent arms regardless of --arms CLI order (A6)
    ordered_arms = (["cascading_ast_stitch"] if "cascading_ast_stitch" in arms else []) + [
        a for a in arms if a != "cascading_ast_stitch"
    ]
    any_run_executed = False

    for seed in seeds:
        # Key direct target strictly on seed (NOT enumerate position, A6) and pre-load cascading pairing from disk if available
        paired_matched_gens = int(ev_c["flat_matched_gens"])
        paired_target_idx = int(fallback_targets[abs(int(seed)) % len(fallback_targets)])
        paired_mean_nodes = 13

        casc_cp = runs_dir / f"cascading_ast_stitch_seed{seed}.json"
        if "cascading_ast_stitch" not in ordered_arms and casc_cp.exists():
            try:
                with open(casc_cp, "r", encoding="utf-8") as f:
                    casc_loaded = json.load(f)
                paired_matched_gens = compute_matched_flat_generations(
                    int(ev_c["cascading_outer_gens"]),
                    int(ev_c["outer_pop"]),
                    int(casc_loaded.get("num_bursts", int(ev_c["max_bursts"]))),
                    int(ev_c["burst_gens"]),
                    int(ev_c["burst_pop"]),
                )
                if casc_loaded.get("bursts"):
                    b_list = casc_loaded["bursts"]
                    paired_target_idx = int(b_list[abs(int(seed)) % len(b_list)]["target_concept_idx"])
                elif casc_loaded.get("top1_elites"):
                    paired_target_idx = int(casc_loaded["top1_elites"][0]["concept_idx"])
                paired_mean_nodes = max(10, int(round(casc_loaded["metrics"].get("mean_active_nodes", 13))))
            except Exception:
                pass

        for arm in ordered_arms:
            ckpt_path = runs_dir / f"{arm}_seed{seed}.json"
            expected_fp = _p6_run_fp(arm, int(seed))
            if args.resume and ckpt_path.exists():
                with open(ckpt_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if loaded.get("config_fingerprint") == expected_fp:
                    all_runs[arm].append(loaded)
                    if arm == "cascading_ast_stitch":
                        paired_matched_gens = compute_matched_flat_generations(
                            int(ev_c["cascading_outer_gens"]),
                            int(ev_c["outer_pop"]),
                            int(loaded.get("num_bursts", int(ev_c["max_bursts"]))),
                            int(ev_c["burst_gens"]),
                            int(ev_c["burst_pop"]),
                        )
                        if loaded.get("bursts"):
                            b_list = loaded["bursts"]
                            paired_target_idx = int(b_list[abs(int(seed)) % len(b_list)]["target_concept_idx"])
                        elif loaded.get("top1_elites"):
                            paired_target_idx = int(loaded["top1_elites"][0]["concept_idx"])
                        paired_mean_nodes = max(10, int(round(loaded["metrics"].get("mean_active_nodes", 13))))
                    print(
                        f"  [RESUME] {arm:22s} seed={seed:4d} | valid_niches={loaded['metrics']['valid_occupied_niches_v5']} | "
                        f"v5_top8={loaded['metrics']['v5_top8_u_detail_eot']:.3f} | fact_r={loaded['metrics']['theta_sweep_fact_r']:.4f}",
                        flush=True,
                    )
                    continue
                print(f"  [STALE-CKPT] {arm:22s} seed={seed:4d} fingerprint mismatch; re-running.", flush=True)

            evaluator.clear_caches()
            evaluator.macro_library = None
            t_run = time.perf_counter()
            print(f"  [RUN]    {arm:22s} seed={seed:4d} ...", flush=True)

            if arm == "random_ast_null":
                rng = random.Random(seed * 7919 + 31)
                tracker = ProgramInnovationTracker()
                n_null = int(ev_c["random_null_samples_per_seed"])
                null_asts = [
                    create_random_matched_program_ast(
                        tracker,
                        rng,
                        target_nodes=paired_mean_nodes,
                        max_nodes=ast_cfg.max_nodes,
                        max_depth=ast_cfg.max_depth,
                    )
                    for _ in range(n_null)
                ]
                archive = SymmetricConceptArchive(
                    slots_per_niche=int(ev_c["slots_per_niche"]),
                    margin_threshold=float(ev_c["margin_threshold"]),
                    max_frontier_size=int(ev_c["max_frontier_size"]),
                    rank_by=str(ev_c["rank_by"]),  # type: ignore[arg-type]
                    tau_dup=float(ev_c["tau_dup"]),
                    clone_cos_threshold=float(ev_c["clone_cos_threshold"]),
                    clone_deadband=float(ev_c["clone_deadband"]),
                    min_r_nat=float(ev_c["min_r_nat"]),
                )
                bs = int(ev_c["outer_pop"])
                for st in range(0, len(null_asts), bs):
                    chunk = null_asts[st : st + bs]
                    ev_b = evaluator.evaluate_asts(chunk, num_views=2, compute_dark_matter=False, use_cache=True)
                    r_exec = ev_b["r_nat_pre_nll"]
                    u_eot = compute_u_eot_sd(ev_b["u_broad_views"], r_nat=r_exec)["u_eot"]
                    m_eot = compute_u_eot_sd(ev_b["margin_views"], r_nat=r_exec)["u_eot"]
                    best_c = ev_b["best_concept_idx"]
                    rows = torch.arange(len(chunk), dtype=torch.long)
                    det_v = ev_b["u_detail_views"][rows, :, best_c]
                    u_det = compute_u_eot_sd(det_v, r_nat=r_exec)["u_eot"]
                    z_mean = F.normalize(ev_b["z_white"].mean(dim=1).float(), p=2, dim=-1, eps=1e-12)
                    for i, a in enumerate(chunk):
                        ci = int(best_c[i].item())
                        archive.insert(
                            a,
                            concept_idx=ci,
                            concept_label=concept_labels[ci],
                            u_detail_eot=float(u_det[i].item()),
                            margin_eot=float(m_eot[i].item()),
                            u_eot_sd=float(u_eot[i].item()),
                            bald_score=0.0,
                            generation=0,
                            z_white=z_mean[i],
                            text=ev_b["texts"][i],
                            r_nat=float(r_exec[i].item()),
                            sae_scores=ev_b["s_pos"][i].mean(dim=0).cpu(),
                        )
                run_wall = time.perf_counter() - t_run
                payload = audit_single_run(
                    arm=arm,
                    seed=seed,
                    archive=archive,
                    final_population=null_asts[-int(ev_c["outer_pop"]) :],
                    winner_history_z=[],
                    evaluator=evaluator,
                    macro_library=None,
                    cfg=cfg,
                    extra_meta={
                        "total_evals": n_null,
                        "total_view_forward_passes": n_null * 2,
                        "wall_time_s": round(run_wall, 2),
                        "target_nodes_matched": paired_mean_nodes,
                    },
                )
            else:
                enable_stitch = arm == "cascading_ast_stitch"
                last_pop: list[ProgramAST] = []
                hooks, macro_lib, stitch_log = build_program_ast_hooks(
                    evaluator,
                    ast_cfg,
                    enable_stitch=enable_stitch,
                    stitch_max_new=int(ev_c["stitch_max_new_macros_per_burst"]),
                    stitch_min_support=int(ev_c["stitch_min_support"]),
                    stitch_min_nodes=int(ev_c["stitch_min_nodes"]),
                    stitch_max_macro_nodes=int(ev_c["stitch_max_macro_nodes"]),
                    last_population_holder=last_pop,
                    configured_burst_operators=bool(ev_c.get("configured_burst_operators", False)),
                )
                evaluator.macro_library = macro_lib if enable_stitch else None
                observer = WhitenedBatchRffBlrObserver(whitening=whitening, seed=seed)

                if arm == "cascading_ast_stitch":
                    run_cfg = Track2CascadingConfig(
                        mode="cascading_efe",
                        # A configuration without the next three keys is one of the stored runs.
                        rebase_unimproved_bursts=bool(ev_c.get("rebase_unimproved_bursts", True)),
                        rescore_frontier_from_mean=bool(ev_c.get("rescore_frontier_from_mean", True)),
                        register_burst_feedback=bool(ev_c.get("register_burst_feedback", False)),
                        seed=seed,
                        outer_gens=int(ev_c["cascading_outer_gens"]),
                        outer_pop=int(ev_c["outer_pop"]),
                        outer_parents=int(ev_c["outer_parents"]),
                        outer_elitism=int(ev_c["outer_elitism"]),
                        lambda_epi=float(ev_c["lambda_epi"]),
                        lambda_prag=float(ev_c["lambda_prag"]),
                        boltzmann_beta=float(ev_c["boltzmann_beta"]),
                        stochastic_selection=bool(ev_c["stochastic_selection"]),
                        alpha_nat=float(ev_c["alpha_nat"]),
                        branch_interval=int(ev_c["branch_interval"]),
                        branch_inject_count=int(ev_c["branch_inject_count"]),
                        outer_eot_views=int(ev_c["outer_eot_views"]),
                        burst_eot_views=int(ev_c["burst_eot_views"]),
                        enforce_eot_view_parity=True,
                        tail_nll_gate_enabled=False,
                        max_bursts=int(ev_c["max_bursts"]),
                        min_burst_gen=int(ev_c["min_burst_gen"]),
                        burst_cooldown=int(ev_c["burst_cooldown"]),
                        burst_trigger_threshold=float(ev_c["burst_trigger_threshold"]),
                        burst_trigger_metric=str(ev_c["burst_trigger_metric"]),  # type: ignore[arg-type]
                        burst_gens=int(ev_c["burst_gens"]),
                        burst_pop=int(ev_c["burst_pop"]),
                        burst_parents=int(ev_c["burst_parents"]),
                        burst_elitism=int(ev_c["burst_elitism"]),
                        burst_elite_once=bool(ev_c.get("burst_elite_once", False)),
                        burst_lambda_prag=float(ev_c["burst_lambda_prag"]),
                        burst_lambda_epi=float(ev_c["burst_lambda_epi"]),
                        burst_boltzmann_beta=float(ev_c["burst_boltzmann_beta"]),
                        burst_inject_exact=bool(ev_c["burst_inject_exact"]),
                        burst_inject_children=int(ev_c["burst_inject_children"]),
                        burst_inject_crossovers=int(ev_c["burst_inject_crossovers"]),
                        slots_per_niche=int(ev_c["slots_per_niche"]),
                        margin_threshold=float(ev_c["margin_threshold"]),
                        max_frontier_size=int(ev_c["max_frontier_size"]),
                        rank_by=str(ev_c["rank_by"]),  # type: ignore[arg-type]
                        tau_dup=float(ev_c["tau_dup"]),
                        clone_cos_threshold=float(ev_c["clone_cos_threshold"]),
                        clone_deadband=float(ev_c["clone_deadband"]),
                        min_r_nat=float(ev_c["min_r_nat"]),
                    )
                    eval_fn: Any = evaluator
                elif arm == "flat_ast_branching":
                    run_cfg = Track2CascadingConfig(
                        mode="flat_branching",
                        rescore_frontier_from_mean=bool(ev_c.get("rescore_frontier_from_mean", True)),
                        seed=seed,
                        outer_gens=paired_matched_gens,
                        outer_pop=int(ev_c["outer_pop"]),
                        outer_parents=int(ev_c["outer_parents"]),
                        outer_elitism=int(ev_c["outer_elitism"]),
                        lambda_epi=float(ev_c["lambda_epi"]),
                        lambda_prag=float(ev_c["lambda_prag"]),
                        boltzmann_beta=float(ev_c["boltzmann_beta"]),
                        stochastic_selection=bool(ev_c["stochastic_selection"]),
                        alpha_nat=float(ev_c["alpha_nat"]),
                        branch_interval=int(ev_c["branch_interval"]),
                        branch_inject_count=int(ev_c["branch_inject_count"]),
                        outer_eot_views=int(ev_c["outer_eot_views"]),
                        burst_eot_views=int(ev_c["burst_eot_views"]),
                        enforce_eot_view_parity=True,
                        tail_nll_gate_enabled=False,
                        max_bursts=0,
                        slots_per_niche=int(ev_c["slots_per_niche"]),
                        margin_threshold=float(ev_c["margin_threshold"]),
                        max_frontier_size=int(ev_c["max_frontier_size"]),
                        rank_by=str(ev_c["rank_by"]),  # type: ignore[arg-type]
                        tau_dup=float(ev_c["tau_dup"]),
                        clone_cos_threshold=float(ev_c["clone_cos_threshold"]),
                        clone_deadband=float(ev_c["clone_deadband"]),
                        min_r_nat=float(ev_c["min_r_nat"]),
                    )
                    eval_fn = evaluator
                elif arm == "direct_goal_ast":
                    run_cfg = Track2CascadingConfig(
                        mode="flat_branching",
                        rescore_frontier_from_mean=bool(ev_c.get("rescore_frontier_from_mean", True)),
                        seed=seed,
                        outer_gens=paired_matched_gens,
                        outer_pop=int(ev_c["outer_pop"]),
                        outer_parents=int(ev_c["outer_parents"]),
                        outer_elitism=int(ev_c["outer_elitism"]),
                        lambda_epi=0.0,
                        lambda_prag=1.0,
                        boltzmann_beta=float(ev_c["boltzmann_beta"]),
                        stochastic_selection=bool(ev_c["stochastic_selection"]),
                        alpha_nat=float(ev_c["alpha_nat"]),
                        branch_interval=0,
                        branch_inject_count=0,
                        outer_eot_views=int(ev_c["outer_eot_views"]),
                        burst_eot_views=int(ev_c["burst_eot_views"]),
                        enforce_eot_view_parity=True,
                        tail_nll_gate_enabled=False,
                        max_bursts=0,
                        slots_per_niche=int(ev_c["slots_per_niche"]),
                        margin_threshold=float(ev_c["margin_threshold"]),
                        max_frontier_size=int(ev_c["max_frontier_size"]),
                        rank_by=str(ev_c["rank_by"]),  # type: ignore[arg-type]
                        tau_dup=float(ev_c["tau_dup"]),
                        clone_cos_threshold=float(ev_c["clone_cos_threshold"]),
                        clone_deadband=float(ev_c["clone_deadband"]),
                        min_r_nat=float(ev_c["min_r_nat"]),
                    )
                    eval_fn = make_direct_goal_evaluator(evaluator, paired_target_idx)
                else:
                    raise ValueError(f"Unknown arm: {arm!r}")

                runner = Track2CascadingRunner(run_cfg, hooks, eval_fn, observer)
                res = runner.run()
                run_wall = time.perf_counter() - t_run

                extra_meta = {
                    "outer_gens": int(run_cfg.outer_gens),
                    "num_bursts": len(res.burst_records),
                    "outer_evals": int(res.outer_evals),
                    "burst_evals": int(res.burst_evals),
                    "total_evals": int(res.total_evals),
                    "total_view_forward_passes": int(res.total_view_forward_passes),
                    "wall_time_s": round(run_wall, 2),
                    "paired_target_concept_idx": int(paired_target_idx) if arm == "direct_goal_ast" else None,
                    "paired_target_concept_label": concept_labels[paired_target_idx] if arm == "direct_goal_ast" else None,
                    "cascades": res.cascade_summary,
                    "bursts": [b.to_dict() for b in res.burst_records],
                    "stitch_log": stitch_log,
                }
                payload = audit_single_run(
                    arm=arm,
                    seed=seed,
                    archive=res.archive,
                    final_population=last_pop,
                    winner_history_z=res.winner_history_z,
                    evaluator=evaluator,
                    macro_library=macro_lib if enable_stitch else None,
                    cfg=cfg,
                    extra_meta=extra_meta,
                )

                if arm == "cascading_ast_stitch":
                    paired_matched_gens = compute_matched_flat_generations(
                        int(ev_c["cascading_outer_gens"]),
                        int(ev_c["outer_pop"]),
                        len(res.burst_records),
                        int(ev_c["burst_gens"]),
                        int(ev_c["burst_pop"]),
                    )
                    if res.burst_records:
                        paired_target_idx = int(
                            res.burst_records[abs(int(seed)) % len(res.burst_records)].target_concept_idx
                        )
                    elif payload["top1_elites"]:
                        paired_target_idx = int(payload["top1_elites"][0]["concept_idx"])
                    paired_mean_nodes = max(10, int(round(payload["metrics"]["mean_active_nodes"])))

            payload["config_fingerprint"] = expected_fp
            payload["code_record"] = record
            any_run_executed = True
            atomic_write_json(ckpt_path, payload)
            all_runs[arm].append(payload)
            m = payload["metrics"]
            print(
                f"  [DONE]   {arm:22s} seed={seed:4d} ({payload['wall_time_s']:.1f}s) | "
                f"niches_v5={m['valid_occupied_niches_v5']:2d} (trace={m['trace_only_valid_niches_v5']:2d}) | "
                f"v5_max={m['v5_max_u_detail_eot']:.3f} top8={m['v5_top8_u_detail_eot']:.3f} | "
                f"degen={100*m['archive_degenerate_rate']:.1f}%/{100*m['final_pop_degenerate_rate']:.1f}% | "
                f"fact_r={m['theta_sweep_fact_r']:.4f} | ista={100*m['ista_verified_rate']:.0f}% | "
                f"cache={evaluator.cache_hits}/{evaluator.cache_misses}",
                flush=True,
            )

    missing_arms = [a for a in ALL_ARMS if not all_runs[a]]
    if missing_arms:
        print(f"[Phase 6] Run files written; no summary, because it compares all arms and {missing_arms} were not run.", flush=True)
        return

    # Cross-family held-out transfer audit (Pythia-160M + GPT-2)
    cf_path = out_dir / "cross_family_audit.json"
    cf_fp = hashlib.sha256(
        json.dumps({"seeds": seeds, "arms": ordered_arms, "cfg": cfg}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:24]
    cf_resumed = False
    if args.resume and (not any_run_executed) and cf_path.exists():
        with open(cf_path, "r", encoding="utf-8") as f:
            cf_cand = json.load(f)
        if cf_cand.get("config_fingerprint") == cf_fp:
            cross_family = cf_cand
            cf_resumed = True
            print("[Phase 6] Resumed fingerprint-matched cached cross_family_audit.json", flush=True)
    if not cf_resumed:
        print("[Phase 6] Running held-out cross-family transfer audit (Pythia-160M & GPT-2) ...", flush=True)
        cross_family = run_cross_family_transfer_audits(
            all_runs, encoder, clean_bank, concept_labels, cfg
        )
        cross_family["config_fingerprint"] = cf_fp
        atomic_write_json(cf_path, cross_family)

    run_wall_sum = sum(
        float(r.get("wall_time_s", 0.0))
        for runs in all_runs.values()
        for r in runs
    )
    cf_wall_sum = sum(
        float(md.get("wall_time_s", 0.0))
        for md in cross_family.get("models", {}).values()
        if isinstance(md, dict)
    )
    total_wall = max(time.perf_counter() - t_global, run_wall_sum + cf_wall_sum)
    summary = aggregate_benchmark(all_runs, cross_family, bank_info, cfg, total_wall)
    config_file = Path(args.config).resolve()
    summary["config_path"] = to_repo_rel_posix(config_file) if config_file.is_relative_to(REPO_ROOT.resolve()) else config_file.name
    summary["config"] = cfg
    summary["code_of_runs"] = group_by_code({arm: {int(r["seed"]): r for r in runs} for arm, runs in all_runs.items()})
    print(f"[Phase 6] {code_line(summary['code_of_runs'])}", flush=True)

    summary_json_path = out_dir / "summary.json"
    summary_csv_path = out_dir / "summary.csv"
    fig_path = fig_dir / "phase6_track2b_dsl.png"
    report_path = out_dir / "PHASE6_TRACK2B_DSL_REPORT.md"

    atomic_write_json(summary_json_path, summary)
    write_summary_csv(summary, summary_csv_path)
    generate_publication_figure(summary, all_runs, fig_path)
    write_phase6_report(summary, all_runs, report_path, fig_path)

    # Zero-leak audit across ALL generated files!
    all_out_files = list(out_dir.rglob("*"))
    leak_report = check_zero_leaks(all_out_files)
    summary["zero_leak_audit"] = leak_report
    atomic_write_json(summary_json_path, summary)

    print(
        f"\n[Phase 6 COMPLETE] Wall={total_wall/60.0:.2f} min | Verdict={summary['go_nogo']['verdict']} | "
        f"Zero-Leak={leak_report['passed']} ({leak_report['leak_count']} hits / {leak_report['scanned_files']} files)",
        flush=True,
    )


if __name__ == "__main__":
    main()

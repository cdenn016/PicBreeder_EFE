"""Phase 12C Experiment: 5-Seed Closed-Loop Cascading Exaptation vs. Matched-Budget Flat Branching.

Runs a strict matched-evaluation-budget head-to-head comparison across 5 seeds
([42, 137, 256, 512, 1024], ViT-B/32, 112x112, HSV, cpu_bf16=True, jitter_views=1,
pop_size=48, M=12, pinned CPU threads=3):

  1. Treatment (``cascading_efe``):
     - 250 outer generations (12,000 evals) + up to 6 automatic 40-gen isolated
       ExaptationBurstRunner bursts (6 * 40 * 24 = 5,760 evals) = 17,760 total evals.
     - Automatic trigger whenever an unbursted niche crosses ``eot_margin >= 0.022``
       after warmup (gen >= 20), spaced by 20 outer gens cooldown.
     - Feeds polished burst elite back into BOTH global archive and next outer
       breeding population, tracking exact post-fix outer cross-concept cascades
       separately from in-burst concept shifts.

  2. Matched-Budget Control (``flat_branching``):
     - Exact same outer ``BranchingEvolutionRunner`` for ``casc_total_evals // pop_size``
       outer generations (370 * 48 = 17,760 total evals when 6 bursts trigger, 0 bursts).

  3. Uniform Evaluation, Paired Statistics & Publication Visuals:
     - Evaluates BOTH final archives uniformly under the same 2-view EoT broad-64
       evaluator (plus 5-view EoT stress check on all unique niche elites) AND
       ``DetailAwareEoTCritic`` (ViT-B/32, 2-view EoT) + matched-N DINOv2/CLIP
       archive & niche-elite eRank + Kumar-exact ``LayerizedCPPN`` UFR audit on
       Top-3 elites per seed (15 elites per arm).
     - Computes exact paired 5-seed statistics from raw floats: mean +/- std,
       paired seed win counts, exact two-sided sign-flip permutation p-values
       (2^5 = 32), and paired Student-t 95% intervals on the mean difference.
     - Renders:
       * ``outputs/paper1/phase12_cascading_5seed/cascading_vs_flat_512.png``
       * ``outputs/paper1/phase12_cascading_5seed/cascading_lineage_graph.png``
       * ``outputs/paper1/phase12_cascading_5seed/summary.json``
       * ``outputs/paper1/phase12_cascading_5seed/summary.csv``

Usage:
    python scripts/run_cascading_exaptation.py --seeds 42 137 256 512 1024 \
        --output-dir outputs/paper1/phase12_cascading_5seed --num-threads 3
"""

from __future__ import annotations

import argparse
import os
import sys


def _preparse_num_threads(argv: list[str]) -> int:
    """Parse --num-threads / --threads before importing NumPy/PyTorch so BLAS/OpenMP pin cleanly."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--num-threads", "--threads", dest="num_threads", type=int, default=3)
    known, _ = pre.parse_known_args(argv)
    return max(1, int(known.num_threads))


_PINNED_THREADS = _preparse_num_threads(sys.argv[1:])
for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_var] = str(_PINNED_THREADS)

import csv
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import (
    CPPNConfig,
    DiagnosticsConfig,
    EncoderConfig,
    EvolutionConfig,
    ExperimentConfig,
    NEATConfig,
    ObserverConfig,
    SelectionConfig,
    resolve_device,
    seed_everything,
)
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import effective_rank, koleo_entropy
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.provenance import build_provenance, json_sha256, read_provenance, write_provenance
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds
from efe_picbreeder.stats import holm_adjust, paired_comparison, paired_t_interval, sign_flip_pvalues
from efe_picbreeder.diagnostics.heldout_critic import HeldOutDetailCritic, evaluate_archive_heldout
from efe_picbreeder.engine.matched_injection import MatchedInjectionFlatRunner
from efe_picbreeder.diagnostics.semantic_emergence import (
    audit_genome_kumar_ufr,
    summarize_ufr_audits,
)
from efe_picbreeder.encoder import MultiBackboneEncoder
from efe_picbreeder.engine.branching_archive import (
    BranchingEvolutionRunner,
    MultiNicheBranchingArchive,
    NicheEntry,
)
from efe_picbreeder.engine.cascading_exaptation import (
    CascadingConfig,
    CascadingExaptationRunner,
)
from efe_picbreeder.engine.exaptation import (
    CLIPTextEncoderCache,
    DetailAwareEoTCritic,
    MultiConceptDetailScorer,
)
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticEfeObserver,
    _extract_clip_view_embeddings,
    compute_eot_pragmatic_utility,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = Path("outputs/paper1/phase12_cascading_5seed")
DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)
DINOV2_MODEL = "facebook/dinov2-small"
CLIP_MODEL = "openai/clip-vit-base-patch32"
SEED_SUMMARY_SCHEMA_VERSION = 2


# ---------------------------------------------------------------------------
# Path Normalization & Hygiene Helpers (Repo-Relative POSIX Paths Only)
# ---------------------------------------------------------------------------


def _resolve_repo_path(path: Path | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _to_repo_rel_posix(path: Path | str | None) -> str | None:
    """Convert any local path inside the repository to a clean repo-relative POSIX path."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _sanitize_json_paths(obj: Any) -> Any:
    """Recursively normalize any repo path strings in a nested JSON object to repo-relative POSIX."""
    repo_root_str = str(REPO_ROOT.resolve())
    repo_root_posix = REPO_ROOT.resolve().as_posix()
    if isinstance(obj, dict):
        return {k: _sanitize_json_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_paths(v) for v in obj]
    if isinstance(obj, str):
        if repo_root_str in obj or repo_root_posix in obj:
            rel = _to_repo_rel_posix(obj)
            return rel if rel is not None else obj
        if "\\" in obj and (obj.startswith("outputs\\") or obj.startswith("scripts\\")):
            return obj.replace("\\", "/")
    return obj


def _sanitize_sub_run_files(run_dir: Path) -> None:
    """Normalize saved path strings inside runner summary.json / config.json to repo-relative POSIX."""
    for fname in ("summary.json", "config.json"):
        fpath = run_dir / fname
        if fpath.exists():
            try:
                data = json.loads(fpath.read_text(encoding="utf-8"))
                cleaned = _sanitize_json_paths(data)
                fpath.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Genome & Config Helpers
# ---------------------------------------------------------------------------


def _canonicalize_for_renderer(genome: Genome) -> Genome:
    """Merge duplicate enabled (in_id, out_id) edges additively to match CPPNRenderer and LayerizedCPPN."""
    g = genome.clone()
    sum_weight_for_pair: dict[tuple[int, int], float] = {}
    last_innov_for_pair: dict[tuple[int, int], int] = {}
    for innov_id, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            sum_weight_for_pair[pair] = sum_weight_for_pair.get(pair, 0.0) + float(conn.weight)
            last_innov_for_pair[pair] = innov_id
    for innov_id, conn in g.connections.items():
        if conn.enabled:
            pair = (conn.in_id, conn.out_id)
            if last_innov_for_pair.get(pair) == innov_id:
                conn.weight = sum_weight_for_pair[pair]
            else:
                conn.enabled = False
    return g


def _build_experiment_config(
    generations: int,
    pop_size: int = 48,
    num_parents: int = 12,
    seed: int = 42,
    output_dir: str = "outputs/paper1/phase12_cascading_5seed",
    exp_name: str = "run",
    grid_interval: int = 50,
    checkpoint_interval: int = 100,
    device: str = "auto",
) -> ExperimentConfig:
    return ExperimentConfig(
        evolution=EvolutionConfig(
            pop_size=pop_size,
            generations=generations,
            seed=seed,
            device=str(device),
        ),
        cppn=CPPNConfig(
            render_size=112,
            color_mode="hsv",
            init_hidden_nodes=2,
        ),
        neat=NEATConfig(elitism=2),
        selection=SelectionConfig(
            mode="boltzmann",
            num_parents=num_parents,
            beta=2.0,
            adaptive_beta=False,
        ),
        encoder=EncoderConfig(
            backend="dinov2_clip",
            model_name=f"{DINOV2_MODEL}+{CLIP_MODEL}",
            dinov2_pool="cls",
            use_amp_bf16=True,
            cpu_bf16=True,
            alpha_jit=2.0,
            jitter_views=1,
            jitter_max_shift_px=1.0,
        ),
        observer=ObserverConfig(
            kind="eot_semantic_efe",
            rff_dim=1024,
            rff_lengthscales=(0.4, 0.8, 1.4),
            prior_precision=1.0,
            cholesky_refresh_interval=50,
            preseed_trivial=True,
            sigma0_sq=0.05,
            lambda_prag=1.0,
            tau=20.0,
            gamma_amb=50.0,
        ),
        diagnostics=DiagnosticsConfig(
            output_dir=output_dir,
            exp_name=exp_name,
            grid_interval=grid_interval,
            checkpoint_interval=checkpoint_interval,
            revisit_min_gen_gap=10,
            revisit_cos_threshold=0.95,
        ),
    )


def _make_fresh_outer_observer(
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    dino_dim: int,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> EoTSemanticEfeObserver:
    return EoTSemanticEfeObserver(
        object_text_embeds=obj_embeds.clone(),
        abstract_text_embeds=abs_embeds.clone(),
        concept_labels=CONCRETE_CONCEPT_LABELS_64,
        abstract_labels=ABSTRACT_CONTROL_LABELS_10,
        dino_dim=dino_dim,
        lambda_prag=1.0,
        lambda_epi=1.0,
        tau=20.0,
        gamma_amb=50.0,
        use_eot=True,
        num_features=1024,
        lengthscales=(0.4, 0.8, 1.4),
        prior_precision=1.0,
        sigma0_sq=0.05,
        alpha_jit=2.0,
        cholesky_refresh_interval=50,
        seed=seed,
        device=device,
    )


def _get_runner_archive_tensors(runner: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract DINOv2 and CLIP archive tensors from either IncrementalArchiveStats or legacy lists."""
    if hasattr(runner, "_dino_archive") and hasattr(runner, "_clip_archive"):
        return (
            runner._dino_archive.archive_tensor().detach().float().cpu().clone(),
            runner._clip_archive.archive_tensor().detach().float().cpu().clone(),
        )
    return (
        torch.cat(runner._archive_dino_embeddings, dim=0).detach().float().cpu().clone(),
        torch.cat(runner._archive_clip_embeddings, dim=0).detach().float().cpu().clone(),
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# Uniform Archive Evaluation & Post-Fix Cascade Accounting
# ---------------------------------------------------------------------------


@torch.no_grad()
def _uniform_clip_eot_eval_all_elites(
    genomes: Sequence[Genome],
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    jitter_views: int = 1,
    max_shift_px: float = 1.0,
    tau: float = 20.0,
    gamma_amb: float = 50.0,
    batch_size: int = 32,
) -> dict[str, float]:
    """Evaluate all unique archived niche elites under uniform EoT to measure survival & subpixel drop."""
    if not genomes:
        return {
            "count": 0,
            "positive_frac": 0.0,
            "mean_eot_margin": 0.0,
            "mean_single_margin": 0.0,
            "mean_subpixel_drop": 0.0,
            "mean_u_var": 0.0,
        }
    eot_margins: list[float] = []
    single_margins: list[float] = []
    u_vars: list[float] = []

    for start in range(0, len(genomes), batch_size):
        chunk = list(genomes[start : start + batch_size])
        imgs = renderer.render_batch(chunk, render_size=112)
        enc_clip = encoder.clip.encode_with_jitter(
            imgs,
            num_views=jitter_views,
            max_shift_px=max_shift_px,
        )
        views = enc_clip.view_embeddings
        if views is None:
            views = enc_clip.embeddings.unsqueeze(1)
        views = F.normalize(views.float(), p=2, dim=-1, eps=1e-12)
        eot = compute_eot_pragmatic_utility(
            clip_view_embeds=views,
            object_text_embeds=obj_embeds,
            abstract_text_embeds=abs_embeds,
            tau=tau,
            gamma_amb=gamma_amb,
        )
        eot_margins.extend(eot["eot_margin"].detach().float().cpu().tolist())
        single_margins.extend(eot["margin_views"][:, 0].detach().float().cpu().tolist())
        u_vars.extend(eot["u_var"].detach().float().cpu().tolist())

    eot_arr = np.asarray(eot_margins, dtype=np.float64)
    single_arr = np.asarray(single_margins, dtype=np.float64)
    uvar_arr = np.asarray(u_vars, dtype=np.float64)
    drops = single_arr - eot_arr
    return {
        "count": int(eot_arr.size),
        "positive_frac": float((eot_arr > 0.0).mean()),
        "mean_eot_margin": float(eot_arr.mean()),
        "mean_single_margin": float(single_arr.mean()),
        "mean_subpixel_drop": float(drops.mean()),
        "mean_u_var": float(uvar_arr.mean()),
    }


@torch.no_grad()
def evaluate_archive_uniformly(
    archive: MultiNicheBranchingArchive,
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    broad_observer: EoTSemanticEfeObserver,
    text_cache: CLIPTextEncoderCache,
    critics_cache: dict[str, DetailAwareEoTCritic],
    lineage_map: dict[str, dict[str, Any]] | None = None,
    eval_seed: int = 999,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Uniformly evaluate every niche's #1 elite + all unique niche elites under 2v/5v EoT & DetailAwareEoTCritic."""
    seed_everything(eval_seed)

    concepts = sorted(archive.niches.keys())
    if not concepts:
        return {
            "num_niches_raw": 0,
            "num_niches_2v_positive": 0,
            "num_niches_detail_positive": 0,
            "eot_2v_survival_top1_frac": 0.0,
            "eot_2v_survival_all_elites_frac": 0.0,
            "subpixel_drop_top1_mean": 0.0,
            "subpixel_drop_all_elites_mean": 0.0,
            "eot_5v_survival_all_elites_frac": 0.0,
            "subpixel_drop_5v_all_elites_mean": 0.0,
            "archive_max_eot_margin": 0.0,
            "archive_mean_eot_margin": 0.0,
            "archive_mean_u_var": 0.0,
            "archive_max_u_detail_eot": 0.0,
            "archive_mean_u_detail_eot": 0.0,
            "archive_mean_raw_detail_margin": 0.0,
            "top8_by_detail_mean_u_detail_eot": 0.0,
            "top8_by_detail_mean_raw_detail_margin": 0.0,
            "top8_by_detail_mean_eot_margin": 0.0,
            "top16_by_detail_mean_u_detail_eot": 0.0,
            "top16_by_detail_mean_raw_detail_margin": 0.0,
            "top16_by_detail_mean_eot_margin": 0.0,
            "top8_by_broad_mean_eot_margin": 0.0,
            "top8_by_broad_mean_u_detail_eot": 0.0,
            "top16_by_broad_mean_eot_margin": 0.0,
            "top16_by_broad_mean_u_detail_eot": 0.0,
            "niche_dino_erank": 0.0,
            "niche_dino_koleo": 0.0,
            "niche_clip_erank": 0.0,
            "niche_clip_koleo": 0.0,
            "per_niche": [],
            "top8_by_detail": [],
            "top16_by_detail": [],
            "top8_by_broad": [],
            "top16_by_broad": [],
        }

    top_entries: list[NicheEntry] = [archive.niches[c][0] for c in concepts if archive.niches[c]]
    genomes = [e.genome for e in top_entries]

    # Batch render and 2-view EoT encode with deterministic jitter
    images = renderer.render_batch(genomes, render_size=112)
    encoded = encoder.encode_with_jitter(images, num_views=1, max_shift_px=1.0)
    broad_det = broad_observer.score_detailed(encoded)
    clip_views = _extract_clip_view_embeddings(encoded, encoder.dino_dim, encoder.clip_dim)

    eot_views_out = compute_eot_pragmatic_utility(
        clip_view_embeds=clip_views,
        object_text_embeds=broad_observer.object_text_embeds,
        abstract_text_embeds=broad_observer.abstract_text_embeds,
        tau=broad_observer.tau,
        gamma_amb=broad_observer.gamma_amb,
    )
    single_margins_top1 = eot_views_out["margin_views"][:, 0].detach().float().cpu()

    dino_embs = broad_det.dino_embeddings.detach().float().cpu()
    clip_embs = broad_det.clip_embeddings.detach().float().cpu()

    per_niche: list[dict[str, Any]] = []
    for idx, entry in enumerate(top_entries):
        concept = entry.concept_label
        if concept not in critics_cache:
            critics_cache[concept] = DetailAwareEoTCritic.from_clip(
                target_concept=concept,
                model_name=CLIP_MODEL,
                device=device,
                text_cache=text_cache,
                gamma_amb=50.0,
                brightness_reg_weight=0.15,
                min_brightness=0.08,
                min_contrast=0.05,
            )
        critic = critics_cache[concept]
        c_out = critic.score_clip_views(clip_views[idx : idx + 1], images=images[idx : idx + 1])

        neg_idx = int(c_out.hardest_neg_idx[0].item())
        hardest_neg = (
            critic.neg_prompts[neg_idx]
            if 0 <= neg_idx < len(critic.neg_prompts)
            else f"neg_{neg_idx}"
        )

        broad_eot_margin = float(broad_det.eot_margin[idx].item())
        single_margin = float(single_margins_top1[idx].item())
        subpixel_drop = float(single_margin - broad_eot_margin)
        broad_u_eot = float(broad_det.u_eot[idx].item())
        broad_u_var = float(broad_det.u_var[idx].item())
        broad_best_label = str(broad_det.best_concept_labels[idx])

        lin = (lineage_map or {}).get(concept, {})
        is_burst_refined = bool(lin.get("top_is_burst_refined", False))
        cascade_source = lin.get("top_cascade_source_concept", None)
        ancestry_tags = list(lin.get("top_ancestry_burst_tags", []))
        cross_sources = list(lin.get("top_cross_concept_sources", []))
        was_burst_target = bool(lin.get("was_burst_target", False))

        per_niche.append(
            {
                "concept_label": concept,
                "genome_id": int(entry.genome.genome_id),
                "generation": int(entry.generation),
                "num_nodes": int(len(entry.genome.nodes)),
                "num_hidden_nodes": int(len(entry.genome.hidden_ids())),
                "num_conns": int(len(entry.genome.enabled_connections())),
                "max_depth": int(entry.genome.max_depth),
                "archive_eot_margin": float(entry.eot_margin),
                "uniform_single_margin": single_margin,
                "uniform_eot_margin": broad_eot_margin,
                "subpixel_drop_2view": subpixel_drop,
                "uniform_u_eot": broad_u_eot,
                "uniform_u_var": broad_u_var,
                "uniform_best_concept": broad_best_label,
                "u_detail_eot": float(c_out.u_detail_eot[0].item()),
                "raw_detail_margin": float(c_out.raw_detail_margin[0].item()),
                "detail_u_var": float(c_out.u_var[0].item()),
                "visibility_reg": float(c_out.visibility_reg[0].item()),
                "detail_pos_sim": float(c_out.pos_sim_mean[0].item()),
                "detail_neg_max": float(c_out.neg_sim_max[0].item()),
                "hardest_neg_prompt": hardest_neg,
                "is_burst_refined": is_burst_refined,
                "cascade_source_concept": cascade_source,
                "ancestry_burst_tags": ancestry_tags,
                "cross_concept_sources": cross_sources,
                "was_burst_target": was_burst_target,
            }
        )

    # All unique archived niche elites: exact 2-view & 5-view EoT survival and subpixel drop
    all_unique_niche_genomes: list[Genome] = []
    seen_gids: set[int] = set()
    for c in concepts:
        for entry in archive.niches[c]:
            gid = int(entry.genome.genome_id)
            if gid not in seen_gids:
                seen_gids.add(gid)
                all_unique_niche_genomes.append(entry.genome)

    seed_everything(eval_seed + 1)
    all_elites_2v = _uniform_clip_eot_eval_all_elites(
        genomes=all_unique_niche_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=broad_observer.object_text_embeds,
        abs_embeds=broad_observer.abstract_text_embeds,
        jitter_views=1,
        max_shift_px=1.0,
        tau=broad_observer.tau,
        gamma_amb=broad_observer.gamma_amb,
    )
    seed_everything(eval_seed + 2)
    all_elites_5v = _uniform_clip_eot_eval_all_elites(
        genomes=all_unique_niche_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=broad_observer.object_text_embeds,
        abs_embeds=broad_observer.abstract_text_embeds,
        jitter_views=5,
        max_shift_px=1.0,
        tau=broad_observer.tau,
        gamma_amb=broad_observer.gamma_amb,
    )

    by_detail = sorted(
        per_niche,
        key=lambda d: (d["u_detail_eot"], d["uniform_eot_margin"]),
        reverse=True,
    )
    by_broad = sorted(
        per_niche,
        key=lambda d: (d["uniform_eot_margin"], d["u_detail_eot"]),
        reverse=True,
    )

    u_det_all = np.array([d["u_detail_eot"] for d in per_niche], dtype=np.float64)
    raw_det_all = np.array([d["raw_detail_margin"] for d in per_niche], dtype=np.float64)
    broad_m_all = np.array([d["uniform_eot_margin"] for d in per_niche], dtype=np.float64)
    broad_var_all = np.array([d["uniform_u_var"] for d in per_niche], dtype=np.float64)
    drops_top1_all = np.array([d["subpixel_drop_2view"] for d in per_niche], dtype=np.float64)

    top8_det = by_detail[:8]
    top16_det = by_detail[:16]
    top8_broad = by_broad[:8]
    top16_broad = by_broad[:16]
    num_pos_2v = int((broad_m_all > 0.0).sum())

    return {
        "num_niches_raw": len(per_niche),
        "num_niches_2v_positive": num_pos_2v,
        "num_niches_detail_positive": int((u_det_all > 0.0).sum()),
        "eot_2v_survival_top1_frac": float(num_pos_2v / max(1, len(per_niche))),
        "eot_2v_survival_all_elites_frac": float(all_elites_2v["positive_frac"]),
        "subpixel_drop_top1_mean": float(drops_top1_all.mean()),
        "subpixel_drop_all_elites_mean": float(all_elites_2v["mean_subpixel_drop"]),
        "u_var_all_elites_mean": float(all_elites_2v["mean_u_var"]),
        "all_unique_niche_elites_count": int(all_elites_2v["count"]),
        "eot_5v_survival_all_elites_frac": float(all_elites_5v["positive_frac"]),
        "subpixel_drop_5v_all_elites_mean": float(all_elites_5v["mean_subpixel_drop"]),
        "archive_mean_eot_margin": float(broad_m_all.mean()),
        "archive_max_eot_margin": float(broad_m_all.max()),
        "archive_mean_u_var": float(broad_var_all.mean()),
        "archive_mean_u_detail_eot": float(u_det_all.mean()),
        "archive_max_u_detail_eot": float(u_det_all.max()),
        "archive_mean_raw_detail_margin": float(raw_det_all.mean()),
        "top8_by_detail_mean_u_detail_eot": float(np.mean([d["u_detail_eot"] for d in top8_det])),
        "top8_by_detail_mean_raw_detail_margin": float(np.mean([d["raw_detail_margin"] for d in top8_det])),
        "top8_by_detail_mean_eot_margin": float(np.mean([d["uniform_eot_margin"] for d in top8_det])),
        "top16_by_detail_mean_u_detail_eot": float(np.mean([d["u_detail_eot"] for d in top16_det])),
        "top16_by_detail_mean_raw_detail_margin": float(np.mean([d["raw_detail_margin"] for d in top16_det])),
        "top16_by_detail_mean_eot_margin": float(np.mean([d["uniform_eot_margin"] for d in top16_det])),
        "top8_by_broad_mean_eot_margin": float(np.mean([d["uniform_eot_margin"] for d in top8_broad])),
        "top8_by_broad_mean_u_detail_eot": float(np.mean([d["u_detail_eot"] for d in top8_broad])),
        "top16_by_broad_mean_eot_margin": float(np.mean([d["uniform_eot_margin"] for d in top16_broad])),
        "top16_by_broad_mean_u_detail_eot": float(np.mean([d["u_detail_eot"] for d in top16_broad])),
        "niche_dino_erank": float(effective_rank(dino_embs)),
        "niche_dino_koleo": float(koleo_entropy(dino_embs)),
        "niche_clip_erank": float(effective_rank(clip_embs)),
        "niche_clip_koleo": float(koleo_entropy(clip_embs)),
        "per_niche": per_niche,
        "top8_by_detail": top8_det,
        "top16_by_detail": top16_det,
        "top8_by_broad": top8_broad,
        "top16_by_broad": top16_broad,
    }


def _extract_cascade_accounting(casc_summary: dict[str, Any]) -> dict[str, Any]:
    """Extract clean post-fix outer cross-concept cascades separately from in-burst shifts."""
    burst_events = list(casc_summary.get("burst_events", []))
    ca = dict(casc_summary.get("cascade_analysis", {}))
    edges = list(ca.get("cross_concept_edges", []))
    top_cross = dict(ca.get("final_top_cross_concept_niches", {}))
    niche_lin = dict(ca.get("niche_lineage_map", {}))

    burst_triggered_count = int(
        casc_summary.get("eval_budget", {}).get("num_bursts_triggered", len(burst_events))
    )
    burst_reinjected_archive_count = sum(1 for ev in burst_events if bool(ev.get("injected_into_archive", False)))
    burst_reinjected_pop_bursts = sum(1 for ev in burst_events if int(ev.get("injected_pop_count", 0)) > 0)
    burst_reinjected_pop_genomes = sum(int(ev.get("injected_pop_count", 0)) for ev in burst_events)

    # In-burst concept shifts (when a burst's refined elite switched outer argmax inside the burst itself)
    in_burst_shift_records: list[dict[str, Any]] = []
    for ev in burst_events:
        tgt = str(ev.get("target_concept", ""))
        best_c = str(ev.get("refined_outer_best_concept", tgt))
        if best_c != tgt:
            in_burst_shift_records.append(
                {
                    "burst_id": int(ev.get("burst_id", 0)),
                    "outer_gen": int(ev.get("outer_gen", 0)),
                    "target_concept": tgt,
                    "refined_outer_best_concept": best_c,
                    "refined_outer_eot_margin": float(ev.get("refined_outer_eot_margin", 0.0)),
                }
            )
    in_burst_concept_shifts = len(in_burst_shift_records)
    in_burst_positive_margin_shifts = sum(
        1 for r in in_burst_shift_records if r["refined_outer_eot_margin"] > 0.0
    )

    in_burst_shift_edges = sum(1 for e in edges if int(e.get("in_burst_shift_count", 0)) > 0)
    in_burst_shift_event_total = sum(int(e.get("in_burst_shift_count", 0)) for e in edges)
    outer_cross_concept_edges = sum(1 for e in edges if int(e.get("outer_descendant_count", 0)) > 0)
    outer_cross_concept_event_total = sum(int(e.get("outer_descendant_count", 0)) for e in edges)

    num_all_time_cross = int(ca.get("num_all_time_cross_concept_niches", 0))
    num_all_time_outer = int(ca.get("num_all_time_outer_cross_concept_niches", 0))
    in_burst_only_target_niches = max(0, num_all_time_cross - num_all_time_outer)

    # Separate final #1 elites that are pure in-burst shifts vs genuine outer cross-concept cascades
    final_top_outer_concepts: list[str] = []
    final_top_in_burst_shift_concepts: list[str] = []
    b1_concept = str(burst_events[0]["target_concept"]) if burst_events else None
    late_b4_b6_concepts = {str(ev["target_concept"]) for ev in burst_events[3:]}
    final_top_non_b1_outer: list[str] = []
    final_top_late_b4_b6_outer: list[str] = []

    for concept, info in sorted(top_cross.items()):
        lin = niche_lin.get(concept, {})
        top_is_burst = bool(info.get("top_is_burst_refined", lin.get("top_is_burst_refined", False)))
        top_src = lin.get("top_cascade_source_concept", None)
        sources = list(info.get("sources", []))
        is_pure_in_burst_shift = top_is_burst and (top_src is not None) and (top_src != concept)
        if is_pure_in_burst_shift:
            final_top_in_burst_shift_concepts.append(concept)
        else:
            final_top_outer_concepts.append(concept)
            if any(s != b1_concept for s in sources):
                final_top_non_b1_outer.append(concept)
            if any(s in late_b4_b6_concepts for s in sources):
                final_top_late_b4_b6_outer.append(concept)

    gains = [float(ev.get("u_detail_eot_gain", 0.0)) for ev in burst_events]
    burst_top1_exact_retained = 0
    burst_top1_lineage_retained = 0
    burst_positive_top1_lineage_retained = 0
    for ev in burst_events:
        tgt = str(ev.get("target_concept", ""))
        rgid = int(ev.get("refined_genome_id", -1))
        lin = niche_lin.get(tgt, {})
        top_gid = int(lin.get("top_genome_id", -2))
        top_tags = list(lin.get("top_ancestry_burst_tags", []))
        is_exact = top_gid == rgid
        is_lin = is_exact or (tgt in top_tags)
        if is_exact:
            burst_top1_exact_retained += 1
        if is_lin:
            burst_top1_lineage_retained += 1
            if float(ev.get("u_detail_eot_gain", 0.0)) > 0.0:
                burst_positive_top1_lineage_retained += 1

    return {
        "burst_triggered_count": burst_triggered_count,
        "burst_reinjected_count": burst_reinjected_archive_count,
        "burst_reinjected_archive_count": burst_reinjected_archive_count,
        "burst_top1_exact_retained": burst_top1_exact_retained,
        "burst_top1_lineage_retained": burst_top1_lineage_retained,
        "burst_positive_top1_lineage_retained": burst_positive_top1_lineage_retained,
        "burst_reinjected_pop_bursts": burst_reinjected_pop_bursts,
        "burst_reinjected_pop_genomes": burst_reinjected_pop_genomes,
        "outer_cross_concept_cascades": num_all_time_outer,
        "final_top_outer_cross_concept_cascades": len(final_top_outer_concepts),
        "final_top_in_burst_shift_niches": len(final_top_in_burst_shift_concepts),
        "final_top_cross_concept_niches": int(ca.get("num_final_top_cross_concept_niches", 0)),
        "final_any_cross_concept_niches": int(ca.get("num_final_any_cross_concept_niches", 0)),
        "all_time_cross_concept_niches": num_all_time_cross,
        "in_burst_concept_shifts": in_burst_concept_shifts,
        "in_burst_positive_margin_shifts": in_burst_positive_margin_shifts,
        "in_burst_shift_edges": in_burst_shift_edges,
        "in_burst_shift_event_total": in_burst_shift_event_total,
        "in_burst_only_target_niches": in_burst_only_target_niches,
        "outer_cross_concept_edges": outer_cross_concept_edges,
        "outer_cross_concept_event_total": outer_cross_concept_event_total,
        "burst_to_burst_chains": int(ca.get("num_burst_to_burst_chains", 0)),
        "final_top_non_b1_outer_cascades": len(final_top_non_b1_outer),
        "final_top_late_b4_b6_outer_cascades": len(final_top_late_b4_b6_outer),
        "mean_burst_u_detail_gain": float(np.mean(gains)) if gains else 0.0,
        "positive_gain_bursts_count": sum(1 for g in gains if g > 0.0),
        "in_burst_shift_records": in_burst_shift_records,
        "final_top_outer_concepts": final_top_outer_concepts,
        "final_top_non_b1_outer_concepts": final_top_non_b1_outer,
        "final_top_late_b4_b6_outer_concepts": final_top_late_b4_b6_outer,
    }


def _audit_top3_ufr(
    archive: MultiNicheBranchingArchive,
    ranked_items: Sequence[dict[str, Any]],
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    seed: int = 42,
    arm_name: str = "flat_branching",
    arm_seed_offset: int = 100,
) -> dict[str, Any]:
    """Run Kumar-exact LayerizedCPPN UFR audit on Top-3 diverse elites (ranked by u_detail_eot)."""
    # Prefer elites with >= 1 hidden node so LayerizedCPPN audits internal hidden layers
    candidates = [it for it in ranked_items if int(it.get("num_hidden_nodes", 1)) >= 1]
    if len(candidates) < 3:
        for it in ranked_items:
            if it not in candidates:
                candidates.append(it)
    chosen = candidates[:3]

    audits = []
    per_elite: list[dict[str, Any]] = []
    for rank, item in enumerate(chosen, start=1):
        concept = item["concept_label"]
        genome = _canonicalize_for_renderer(archive.niches[concept][0].genome)
        audit = audit_genome_kumar_ufr(
            genome=genome,
            renderer=renderer,
            dinov2_encoder=encoder.dinov2,
            render_size=112,
            num_sweeps=16,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            seed=int(seed) * 10 + int(arm_seed_offset) + rank,
        )
        audits.append(audit)
        d = audit.to_dict()
        # Add exact symmetry preservation & active sweep metrics directly from sweep_report
        sr = audit.sweep_report
        d["symmetry_preservation"] = float(sr.active_mean_sym_preservation)
        d["mean_sym_preservation"] = float(sr.mean_sym_preservation)
        d["active_mean_sweep_sym_energy"] = float(sr.active_mean_sweep_sym_energy)
        d["active_mean_min_id_retention"] = float(sr.active_mean_min_identity_retention)
        d["mean_semantic_range"] = float(sr.mean_semantic_range)
        # Explicit aliases matching Table 6 UFR schema
        d["novel_fraction"] = float(audit.novel_map_fraction)
        d["straightness"] = float(audit.col_sweep_active_straightness)
        d["depth"] = int(audit.max_depth)
        d["active_connections"] = int(audit.num_enabled_conns)
        d["hidden_nodes"] = int(audit.num_hidden_nodes)
        d["arm"] = arm_name
        d["seed"] = int(seed)
        d["rank"] = int(rank)
        d["concept_label"] = concept
        d["u_detail_eot"] = float(item["u_detail_eot"])
        d["uniform_eot_margin"] = float(item["uniform_eot_margin"])
        d["is_burst_refined"] = bool(item.get("is_burst_refined", False))
        d["cross_concept_sources"] = list(item.get("cross_concept_sources", []))
        per_elite.append(d)

    # Seed-level mean across the Top-3 elites
    seed_ufr_means: dict[str, float] = {}
    ufr_metric_keys = (
        "novel_fraction",
        "num_novel_maps",
        "straightness",
        "col_sweep_straightness",
        "symmetry_preservation",
        "mean_sym_preservation",
        "col_sweep_sym_energy",
        "active_mean_sweep_sym_energy",
        "raw_active_hidden_sym_energy",
        "pca_active_hidden_sym_energy",
        "output_sym_energy",
        "col_sweep_active_mid_jitter",
        "col_sweep_min_id_retention",
        "active_mean_min_id_retention",
        "mean_semantic_range",
        "depth",
        "active_connections",
        "hidden_nodes",
        "num_nodes",
        "dense_num_parameters",
    )
    for k in ufr_metric_keys:
        vals = [float(e[k]) for e in per_elite]
        seed_ufr_means[k] = float(np.mean(vals)) if vals else 0.0
    seed_ufr_means["layerize_max_abs_diff"] = max(
        (float(e["layerize_max_abs_diff"]) for e in per_elite), default=0.0
    )

    return {
        "per_elite": per_elite,
        "seed_means": seed_ufr_means,
        "aggregate": summarize_ufr_audits(audits),
        "worst_layerize_max_abs_diff": float(seed_ufr_means["layerize_max_abs_diff"]),
    }


# ---------------------------------------------------------------------------
# Exact 5-Seed Paired Statistical Testing (Raw Floats)
# ---------------------------------------------------------------------------


def _exact_sign_flip_p_value(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n sign assignments.

    C5: Returns ``float('nan')`` if any input is non-finite (never silently p=0.0).
    """
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(d.size)
    if n == 0:
        return 1.0
    if not np.all(np.isfinite(d)):
        return float("nan")
    if np.all(np.abs(d) <= 1e-12):
        return 1.0
    return sign_flip_pvalues(d)[0]


def _paired_t_ci95(diffs: np.ndarray) -> list[float]:
    """Paired Student-t 95% interval on mean(casc - flat); ``[nan, nan]`` if any diff is non-finite."""
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    if d.size == 0 or not np.all(np.isfinite(d)):
        return [float("nan"), float("nan")]
    lo, hi = paired_t_interval(d, confidence=0.95)
    return [float(lo), float(hi)]


def _summarize_array(vals: Sequence[float], seeds: Sequence[int]) -> dict[str, Any]:
    raw_arr = np.asarray(vals, dtype=np.float64)
    arr = raw_arr[np.isfinite(raw_arr)]
    sample_sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": sample_sd,
        "std_sample": sample_sd,
        "std_ddof0": float(arr.std(ddof=0)) if arr.size else 0.0,
        "median": float(np.median(arr)) if arr.size else float("nan"),
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
        "n_valid": int(arr.size),
        "n_total": int(raw_arr.size),
        "per_seed": {str(int(s)): float(v) for s, v in zip(seeds, vals)},
        "values": [float(v) for v in vals],
    }


def _paired_metric_stats(
    casc_vals: Sequence[float],
    flat_vals: Sequence[float],
    seeds: Sequence[int],
    higher_is_better: bool | None = True,
) -> dict[str, Any]:
    """Compute exact raw-float paired statistics comparing cascading_efe vs. flat_branching."""
    c_arr = np.asarray(casc_vals, dtype=np.float64)
    f_arr = np.asarray(flat_vals, dtype=np.float64)
    diffs = c_arr - f_arr

    c_mean = float(c_arr.mean())
    f_mean = float(f_arr.mean())
    mean_diff = float(diffs.mean())
    pct_delta = (
        float(100.0 * (c_mean - f_mean) / abs(f_mean))
        if abs(f_mean) > 1e-15
        else None
    )
    ratio = float(c_mean / f_mean) if abs(f_mean) > 1e-15 else None

    tol = 1e-12
    casc_gt = int(np.sum(diffs > tol))
    flat_gt = int(np.sum(diffs < -tol))
    ties = int(len(diffs) - casc_gt - flat_gt)

    if higher_is_better is True:
        dir_casc_wins, dir_flat_wins = casc_gt, flat_gt
    elif higher_is_better is False:
        dir_casc_wins, dir_flat_wins = flat_gt, casc_gt
    else:
        dir_casc_wins, dir_flat_wins = casc_gt, flat_gt

    p_val = _exact_sign_flip_p_value(diffs)
    ci95 = _paired_t_ci95(diffs)

    return {
        "higher_is_better": higher_is_better,
        "flat_branching": _summarize_array(flat_vals, seeds),
        "cascading_efe": _summarize_array(casc_vals, seeds),
        "mean_diff": mean_diff,
        "std_diff": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
        "std_diff_sample": float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0,
        "std_diff_ddof0": float(diffs.std(ddof=0)) if diffs.size else 0.0,
        "diffs_per_seed": {str(int(s)): float(v) for s, v in zip(seeds, diffs)},
        "pct_delta": pct_delta,
        "ratio": ratio,
        "casc_gt_flat": casc_gt,
        "flat_gt_casc": flat_gt,
        "ties": ties,
        "directional_casc_wins": dir_casc_wins,
        "directional_flat_wins": dir_flat_wins,
        "directional_ties": ties,
        "total_seeds": int(len(seeds)),
        "win_str": f"{dir_casc_wins}/{len(seeds)}",
        "sign_flip_p_value": p_val,
        "ci95_diff": ci95,
        "ci_method": "paired_t",
    }


# ---------------------------------------------------------------------------
# Publication Figures (Seed 42 512px Comparison + 5-Seed Lineage/Paired Summary)
# ---------------------------------------------------------------------------


@torch.no_grad()
def render_cascading_vs_flat_poster(
    flat_archive: MultiNicheBranchingArchive,
    casc_archive: MultiNicheBranchingArchive,
    flat_top8: Sequence[dict[str, Any]],
    casc_top8: Sequence[dict[str, Any]],
    flat_eval: dict[str, Any],
    casc_eval: dict[str, Any],
    agg_paired: dict[str, Any] | None,
    renderer: CPPNRenderer,
    save_path: Path,
    seed_label: int = 42,
    tile_size: int = 512,
    num_seeds: int = 5,
    total_evals: int = 17760,
    outer_gens: int = 250,
    flat_gens: int = 370,
    num_bursts: int = 6,
) -> Path:
    """Render clean Seed 42 side-by-side 512px Top-8 elites comparison of Flat vs. Cascading."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    hi_renderer = CPPNRenderer(renderer.cfg, device=renderer.device)

    def _render_list(arch: MultiNicheBranchingArchive, items: Sequence[dict[str, Any]]) -> list[np.ndarray]:
        imgs: list[np.ndarray] = []
        for it in items:
            g = arch.niches[it["concept_label"]][0].genome
            t = hi_renderer.render_batch([g], render_size=tile_size)[0]
            imgs.append(t.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy())
        return imgs

    flat_imgs = _render_list(flat_archive, flat_top8)
    casc_imgs = _render_list(casc_archive, casc_top8)

    fig = plt.figure(figsize=(16.0, 18.6), dpi=160, facecolor="#0d1117")
    gs = fig.add_gridspec(
        nrows=5,
        ncols=4,
        height_ratios=[1.0, 1.0, 0.28, 1.0, 1.0],
        hspace=0.38,
        wspace=0.14,
        left=0.03,
        right=0.97,
        top=0.870,
        bottom=0.025,
    )

    subtitle_5s = ""
    if agg_paired and "top8_by_detail_mean_u_detail_eot" in agg_paired:
        p_t8 = agg_paired["top8_by_detail_mean_u_detail_eot"]
        p_mx = agg_paired["archive_max_u_detail_eot"]
        subtitle_5s = (
            f"  ·  {num_seeds}-Seed Means: Top-8 {p_t8['cascading_efe']['mean']:+.4f} vs "
            f"{p_t8['flat_branching']['mean']:+.4f} ({p_t8['win_str']}) · "
            f"Max {p_mx['cascading_efe']['mean']:+.4f} vs {p_mx['flat_branching']['mean']:+.4f} ({p_mx['win_str']})"
        )

    fig.suptitle(
        f"Phase 12C: Matched-Budget ({total_evals:,} Evals, ViT-B/32, Seed {seed_label}) — Top-8 Elites ({tile_size}×{tile_size})\n"
        f"Ranked Uniformly by u_detail_eot{subtitle_5s}",
        fontsize=12.4,
        color="#f0f6fc",
        fontweight="bold",
        y=0.968,
    )

    # Top block banner: Flat Branching Control
    fig.text(
        0.50,
        0.912,
        f"CONTROL: Flat Branching ({flat_gens} outer gens, 0 bursts, {total_evals:,} evals)  |  "
        f"Seed {seed_label}: Niches={flat_eval['num_niches_2v_positive']}  ·  "
        f"Max u_det={flat_eval['archive_max_u_detail_eot']:+.4f}  ·  "
        f"Top-8 u_det={flat_eval['top8_by_detail_mean_u_detail_eot']:+.4f}  ·  "
        f"Top-16 u_det={flat_eval['top16_by_detail_mean_u_detail_eot']:+.4f}",
        ha="center",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color="#cbd5e1",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor="#64748b", linewidth=1.2),
    )

    # Bottom block banner: Cascading Exaptation Treatment
    fig.text(
        0.50,
        0.456,
        f"TREATMENT: Closed-Loop Cascading EFE ({outer_gens} outer + {num_bursts} auto-bursts, {total_evals:,} evals)  |  "
        f"Seed {seed_label}: Niches={casc_eval['num_niches_2v_positive']}  ·  "
        f"Max u_det={casc_eval['archive_max_u_detail_eot']:+.4f}  ·  "
        f"Top-8 u_det={casc_eval['top8_by_detail_mean_u_detail_eot']:+.4f}  ·  "
        f"Top-16 u_det={casc_eval['top16_by_detail_mean_u_detail_eot']:+.4f}",
        ha="center",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color="#ecfeff",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f2937", edgecolor="#38bdf8", linewidth=1.4),
    )

    for c in range(4):
        ax_sp = fig.add_subplot(gs[2, c])
        ax_sp.axis("off")

    def _draw_tile(ax: plt.Axes, img: np.ndarray, item: dict[str, Any], rank: int, is_casc: bool) -> None:
        ax.set_facecolor("#0d1117")
        ax.imshow(img, interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])

        concept = item["concept_label"]
        u_det = item["u_detail_eot"]
        b_m = item["uniform_eot_margin"]
        gen = item["generation"]
        nn = item["num_nodes"]
        ne = item["num_conns"]

        badge_text = "FLAT"
        badge_bg = "#1e293b"
        badge_fg = "#94a3b8"
        border_col = "#475569"
        border_lw = 1.4

        if is_casc:
            cross_srcs = item.get("cross_concept_sources", [])
            is_br = item.get("is_burst_refined", False)
            anc = item.get("ancestry_burst_tags", [])
            casc_src = item.get("cascade_source_concept", None)
            if is_br:
                if casc_src is not None and casc_src != concept:
                    badge_text = f"IN-BURST SHIFT<-{casc_src}"
                    badge_bg = "#78350f"
                    border_col = "#f59e0b"
                elif cross_srcs:
                    badge_text = f"BURST + CASC<-{','.join(cross_srcs[:2])}"
                    badge_bg = "#065f46"
                    border_col = "#10b981"
                else:
                    badge_text = "BURST REFINED"
                    badge_bg = "#0369a1"
                    border_col = "#38bdf8"
                badge_fg = "#f8fafc"
                border_lw = 2.4
            elif cross_srcs:
                src_lbl = ",".join(cross_srcs[:2]) + ("+" if len(cross_srcs) > 2 else "")
                badge_text = f"OUTER CASC <- {src_lbl}"
                badge_bg = "#065f46"
                badge_fg = "#d1fae5"
                border_col = "#34d399"
                border_lw = 2.2
            elif concept in anc:
                badge_text = "BURST DESCENDANT"
                badge_bg = "#1e3a8a"
                badge_fg = "#dbeafe"
                border_col = "#60a5fa"
                border_lw = 2.0
            else:
                badge_text = "OUTER"
                badge_bg = "#1f2937"
                badge_fg = "#94a3b8"
                border_col = "#475569"
                border_lw = 1.4

        ax.set_title(
            f"#{rank} {concept}  |  u_det={u_det:+.4f}\n"
            f"broad={b_m:+.4f} · g{gen} · {nn}N/{ne}E",
            fontsize=9.2,
            color="#f1f5f9",
            fontweight="bold",
            pad=5,
        )
        ax.text(
            0.03,
            0.96,
            badge_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.3,
            fontweight="bold",
            color=badge_fg,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor=border_col, alpha=0.92, lw=1.0),
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(border_lw)

    for idx in range(min(8, len(flat_top8))):
        r = idx // 4
        c = idx % 4
        ax = fig.add_subplot(gs[r, c])
        _draw_tile(ax, flat_imgs[idx], flat_top8[idx], idx + 1, is_casc=False)

    for idx in range(min(8, len(casc_top8))):
        r = 3 + (idx // 4)
        c = idx % 4
        ax = fig.add_subplot(gs[r, c])
        _draw_tile(ax, casc_imgs[idx], casc_top8[idx], idx + 1, is_casc=True)

    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


def render_cascading_lineage_graph_5seed(
    seed42_summary: dict[str, Any],
    seed_summaries: dict[int, dict[str, Any]],
    trajectories: dict[int, dict[str, list[dict[str, Any]]]],
    paired_stats: dict[str, Any],
    cascade_only_stats: dict[str, Any],
    seeds: Sequence[int],
    save_path: Path,
    pop_size: int = 48,
) -> Path:
    """Render 4-panel 5-seed publication figure: Seed 42 lineage graph + 5-seed paired deltas & dynamics."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(19.2, 12.6), dpi=160, facecolor="#0d1117")
    outer_gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.18, 1.0],
        height_ratios=[1.28, 1.0],
        wspace=0.18,
        hspace=0.32,
        left=0.035,
        right=0.965,
        top=0.885,
        bottom=0.055,
    )

    n_seeds = len(seeds)
    sd_key = "std_sample" if n_seeds > 1 else "std"
    outer_casc_mean = cascade_only_stats["outer_cross_concept_cascades"]["mean"]
    outer_casc_std = cascade_only_stats["outer_cross_concept_cascades"][sd_key]
    fin_top_outer_mean = cascade_only_stats["final_top_outer_cross_concept_cascades"]["mean"]
    fin_top_outer_std = cascade_only_stats["final_top_outer_cross_concept_cascades"][sd_key]
    in_burst_mean = cascade_only_stats["in_burst_concept_shifts"]["mean"]
    chains_mean = cascade_only_stats["burst_to_burst_chains"]["mean"]
    bursts_mean = cascade_only_stats["burst_triggered_count"]["mean"]

    fig.suptitle(
        f"Phase 12C ({n_seeds}-Seed Matched-Budget, Symmetric Archive): Lineage Graph & Paired Delta Summary\n"
        f"{bursts_mean:.1f} Bursts/Seed  ·  {outer_casc_mean:.1f}±{outer_casc_std:.1f} All-Time Outer Cascades  ·  "
        f"{fin_top_outer_mean:.1f}±{fin_top_outer_std:.1f} Final #1 Outer Cascades  ·  "
        f"{chains_mean:.1f} Burst-to-Burst Chains  ·  {in_burst_mean:.1f} In-Burst Shifts/Seed",
        fontsize=13.2,
        color="#f0f6fc",
        fontweight="bold",
        y=0.968,
    )

    # ------------------------------------------------------------------
    # Panel A (Top Left): Seed 42 Burst -> Outer Cross-Concept Lineage Graph
    # ------------------------------------------------------------------
    ax_g = fig.add_subplot(outer_gs[0, 0])
    ax_g.set_facecolor("#111827")
    s42_bursts = seed42_summary.get("burst_events", [])
    s42_ca = seed42_summary.get("cascade_analysis", {})
    s42_acc = seed42_summary.get("cascade_accounting", {})
    ax_g.set_title(
        f"A. Seed {seed42_summary['seed']} Burst Hubs → Final #1 Outer Cross-Concept Cascades "
        f"({s42_acc.get('final_top_outer_cross_concept_cascades', 0)} #1 Outer / "
        f"{s42_acc.get('in_burst_concept_shifts', 0)} In-Burst Shifts)",
        fontsize=10.6,
        color="#e2e8f0",
        fontweight="bold",
        pad=8,
    )

    by_src = s42_ca.get("by_burst_source", {})
    top_cross_map = s42_ca.get("final_top_cross_concept_niches", {})
    niche_lin_map = s42_ca.get("niche_lineage_map", {})
    chains = s42_ca.get("burst_to_burst_chains", [])

    # Show top outer cross-concept #1 niches (up to 24 highest-margin so text never crowds!)
    outer_top_concepts = []
    for c, info in top_cross_map.items():
        lin = niche_lin_map.get(c, {})
        is_shift = bool(info.get("top_is_burst_refined", False)) and lin.get("top_cascade_source_concept") not in (None, c)
        if not is_shift:
            outer_top_concepts.append(c)
    outer_top_concepts.sort(
        key=lambda c: (-float(top_cross_map[c].get("top_eot_margin", 0.0)), c)
    )
    shown_concepts = outer_top_concepts[:24]
    extra_hidden = max(0, len(outer_top_concepts) - len(shown_concepts))

    ax_g.set_xlim(-0.16, 1.20)
    ax_g.set_ylim(-0.08, 1.06)
    ax_g.axis("off")

    burst_pos: dict[str, tuple[float, float]] = {}
    if s42_bursts:
        ys = np.linspace(0.92, 0.10, len(s42_bursts)) if len(s42_bursts) > 1 else [0.5]
        for idx, ev in enumerate(s42_bursts):
            c = ev["target_concept"]
            x, y = 0.14, float(ys[idx])
            burst_pos[c] = (x, y)
            gain = float(ev["u_detail_eot_gain"])
            n_top_c = int(by_src.get(c, {}).get("num_final_top_cross", 0))
            src_tags = ev.get("source_ancestry_burst_tags", [])
            box_edge = "#f59e0b" if src_tags else "#38bdf8"
            ax_g.text(
                x,
                y,
                f"B{ev['burst_id']} @g{ev['outer_gen']}: {c}\n"
                f"Δu={gain:+.3f} · {n_top_c} #1 casc",
                ha="center",
                va="center",
                fontsize=7.8,
                color="#f8fafc",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="#1e293b", edgecolor=box_edge, linewidth=1.8),
                zorder=5,
            )

    for ch in chains:
        s_c = ch["source_burst_concept"]
        t_c = ch["target_burst_concept"]
        if s_c in burst_pos and t_c in burst_pos:
            x1, y1 = burst_pos[s_c]
            x2, y2 = burst_pos[t_c]
            ax_g.annotate(
                "",
                xy=(x2 - 0.16, y2),
                xytext=(x1 - 0.16, y1),
                arrowprops=dict(arrowstyle="-|>", color="#f59e0b", lw=1.9, connectionstyle="arc3,rad=0.30"),
                zorder=6,
            )

    if shown_concepts:
        mid = math.ceil(len(shown_concepts) / 2)
        cols = [shown_concepts[:mid], shown_concepts[mid:]] if len(shown_concepts) > 12 else [shown_concepts]
        col_xs = [0.68, 1.02] if len(cols) == 2 else [0.85]
        b1_c = s42_bursts[0]["target_concept"] if s42_bursts else None
        dst_pos: dict[str, tuple[float, float]] = {}
        for col_idx, col_items in enumerate(cols):
            cx = col_xs[col_idx]
            ys_d = np.linspace(0.95, 0.08, len(col_items)) if len(col_items) > 1 else [0.5]
            for j, dst in enumerate(col_items):
                dst_pos[dst] = (cx, float(ys_d[j]))
                srcs = top_cross_map[dst].get("sources", [])
                has_late = any(s != b1_c for s in srcs)
                m_val = float(top_cross_map[dst]["top_eot_margin"])
                edge_c = "#34d399" if has_late else "#38bdf8"
                face_c = "#064e3b" if has_late else "#0f2937"
                star = "★ " if has_late else "· "
                ax_g.text(
                    cx,
                    float(ys_d[j]),
                    f"{star}{dst} ({m_val:+.3f})",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color="#ecfdf5" if has_late else "#e0f2fe",
                    fontweight="bold" if has_late else "normal",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=face_c, edgecolor=edge_c, linewidth=1.1),
                    zorder=5,
                )

        palette = ["#38bdf8", "#a78bfa", "#f472b6", "#fb923c", "#4ade80", "#facc15"]
        src_color = {ev["target_concept"]: palette[i % len(palette)] for i, ev in enumerate(s42_bursts)}
        for dst in shown_concepts:
            dx, dy = dst_pos[dst]
            for src in top_cross_map[dst].get("sources", []):
                if src not in burst_pos:
                    continue
                sx, sy = burst_pos[src]
                is_late_src = src != b1_c
                ax_g.annotate(
                    "",
                    xy=(dx - 0.115, dy),
                    xytext=(sx + 0.165, sy),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=src_color.get(src, "#34d399"),
                        lw=1.3 if is_late_src else 0.75,
                        alpha=0.80 if is_late_src else 0.30,
                        connectionstyle="arc3,rad=0.05",
                    ),
                    zorder=3,
                )

        if extra_hidden > 0:
            ax_g.text(
                0.85,
                -0.02,
                f"+ {extra_hidden} additional lower-margin #1 outer cascades (showing top {len(shown_concepts)})",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#94a3b8",
                style="italic",
            )
    else:
        ax_g.text(0.75, 0.5, "No outer cross-concept cascades", ha="center", va="center", color="#94a3b8")

    legend_a = [
        mpatches.Patch(facecolor="#1e293b", edgecolor="#38bdf8", lw=1.6, label="Burst Hub (Root)"),
        mpatches.Patch(facecolor="#1e293b", edgecolor="#f59e0b", lw=1.6, label="Burst Hub (Chained)"),
        mpatches.Patch(facecolor="#064e3b", edgecolor="#34d399", lw=1.2, label="★ Late-Burst Cascade (B2–B6)"),
        mpatches.Patch(facecolor="#0f2937", edgecolor="#38bdf8", lw=1.0, label="· B1-Only Outer Cascade"),
    ]
    ax_g.legend(
        handles=legend_a,
        loc="lower center",
        bbox_to_anchor=(0.48, -0.095),
        ncol=2,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=7.4,
    )

    # ------------------------------------------------------------------
    # Panel B (Top Right): 2x2 Paired 5-Seed Slopegraphs (Flat vs Cascading)
    # ------------------------------------------------------------------
    sub_b = outer_gs[0, 1].subgridspec(
        3,
        2,
        height_ratios=[0.24, 1.0, 1.0],
        wspace=0.34,
        hspace=0.72,
    )
    slope_specs = [
        ("archive_max_u_detail_eot", "Max u_detail_eot ↑", "{:+.4f}"),
        ("top8_by_detail_mean_u_detail_eot", "Top-8 Mean u_detail_eot ↑", "{:+.4f}"),
        ("top16_by_detail_mean_u_detail_eot", "Top-16 Mean u_detail_eot ↑", "{:+.4f}"),
        ("num_niches_2v_positive", "2v-Positive Niches (of 64)", "{:.1f}"),
    ]
    seed_palette = ["#38bdf8", "#a78bfa", "#34d399", "#fb923c", "#f472b6"]

    eval_counts = [
        int(seed_summaries[s]["matched_eval_budget"]["cascading_efe_evals"]) for s in seeds
    ]
    if len(set(eval_counts)) == 1:
        budget_lbl = f"Matched {eval_counts[0]:,} Evals"
    else:
        e_arr = np.asarray(eval_counts, dtype=np.float64)
        e_sd = float(e_arr.std(ddof=1)) if e_arr.size > 1 else 0.0
        budget_lbl = f"Matched {e_arr.mean():,.0f}±{e_sd:.0f} Evals ({n_seeds}/{n_seeds} Exact)"

    ax_bh = fig.add_subplot(sub_b[0, :])
    ax_bh.set_facecolor("#0d1117")
    ax_bh.axis("off")
    ax_bh.text(
        0.50,
        0.84,
        f"B. {n_seeds}-Seed Paired Head-to-Head Comparisons ({budget_lbl})",
        ha="center",
        va="center",
        fontsize=10.1,
        color="#e2e8f0",
        fontweight="bold",
        transform=ax_bh.transAxes,
    )
    seed_handles = [
        plt.Line2D([0], [0], color=seed_palette[i % len(seed_palette)], lw=2.0, marker="o", markersize=4.5, label=f"S{s}")
        for i, s in enumerate(seeds)
    ]
    ax_bh.legend(
        handles=seed_handles,
        loc="lower center",
        bbox_to_anchor=(0.50, -0.05),
        ncol=len(seeds),
        frameon=False,
        labelcolor="#cbd5e1",
        fontsize=7.8,
        handlelength=1.4,
        columnspacing=1.0,
    )

    for idx_s, (mkey, mtitle, mfmt) in enumerate(slope_specs):
        ax_s = fig.add_subplot(sub_b[1 + idx_s // 2, idx_s % 2])
        ax_s.set_facecolor("#111827")
        ps = paired_stats[mkey]
        f_vals = ps["flat_branching"]["values"]
        c_vals = ps["cascading_efe"]["values"]
        f_m, f_sd = ps["flat_branching"]["mean"], ps["flat_branching"][sd_key]
        c_m, c_sd = ps["cascading_efe"]["mean"], ps["cascading_efe"][sd_key]

        for si, (fv, cv) in enumerate(zip(f_vals, c_vals)):
            col = seed_palette[si % len(seed_palette)]
            ax_s.plot([0, 1], [fv, cv], color=col, lw=1.6, alpha=0.82, marker="o", markersize=5.0, zorder=4)

        ax_s.errorbar(
            [-0.14],
            [f_m],
            yerr=[f_sd],
            fmt="D",
            color="#cbd5e1",
            ecolor="#94a3b8",
            capsize=4,
            markersize=5.2,
            lw=1.8,
            zorder=5,
        )
        ax_s.errorbar(
            [1.14],
            [c_m],
            yerr=[c_sd],
            fmt="D",
            color="#38bdf8",
            ecolor="#38bdf8",
            capsize=4,
            markersize=5.2,
            lw=1.8,
            zorder=5,
        )
        pct = ps["pct_delta"]
        pct_str = f"{pct:+.1f}%" if pct is not None else "n/a"
        ax_s.set_title(
            f"{mtitle}\n{pct_str} · {ps['win_str']} wins (p={ps['sign_flip_p_value']:.4f})",
            fontsize=8.3,
            color="#e2e8f0",
            fontweight="bold",
            pad=5,
        )
        ax_s.set_xticks([0, 1])
        ax_s.set_xticklabels(
            [f"Flat\n{mfmt.format(f_m)}", f"Casc\n{mfmt.format(c_m)}"],
            fontsize=7.9,
            color="#cbd5e1",
        )
        ax_s.set_xlim(-0.35, 1.35)
        ax_s.tick_params(axis="y", colors="#cbd5e1", labelsize=7.7)
        ax_s.grid(axis="y", color="#1f2937", ls="--", alpha=0.7)
        for spine in ax_s.spines.values():
            spine.set_edgecolor("#334155")

    # ------------------------------------------------------------------
    # Panel C (Bottom Left): Per-Seed Post-Fix Cascade vs In-Burst Accounting
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer_gs[1, 0])
    ax_c.set_facecolor("#111827")
    ax_c.set_title(
        "C. Per-Seed Post-Fix Cascade Accounting: Outer Cross-Concept Cascades vs. In-Burst Shifts",
        fontsize=10.4,
        color="#e2e8f0",
        fontweight="bold",
        pad=8,
    )
    x = np.arange(len(seeds))
    w = 0.16
    vals_all_outer = [seed_summaries[s]["cascade_accounting"]["outer_cross_concept_cascades"] for s in seeds]
    vals_top_outer = [seed_summaries[s]["cascade_accounting"]["final_top_outer_cross_concept_cascades"] for s in seeds]
    vals_non_b1 = [seed_summaries[s]["cascade_accounting"]["final_top_non_b1_outer_cascades"] for s in seeds]
    vals_chains = [seed_summaries[s]["cascade_accounting"]["burst_to_burst_chains"] for s in seeds]
    vals_in_burst = [seed_summaries[s]["cascade_accounting"]["in_burst_concept_shifts"] for s in seeds]

    bars_spec = [
        (-2 * w, vals_all_outer, "#38bdf8", "All-Time Outer Cascades"),
        (-1 * w, vals_top_outer, "#34d399", "Final #1 Outer Cascades"),
        (0.0, vals_non_b1, "#a78bfa", "Late-Burst (B2–B6) #1"),
        (1 * w, vals_chains, "#f59e0b", "Burst→Burst Chains"),
        (2 * w, vals_in_burst, "#ef4444", "In-Burst Shifts"),
    ]
    for offset, vals, col, lbl in bars_spec:
        rects = ax_c.bar(x + offset, vals, width=w * 0.92, color=col, label=lbl, alpha=0.92)
        for rect, v in zip(rects, vals):
            ax_c.text(
                rect.get_x() + rect.get_width() / 2.0,
                v + 0.6,
                str(int(v)),
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=col,
                fontweight="bold",
            )

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(
        [
            f"Seed {s}\n({seed_summaries[s]['cascade_accounting']['burst_triggered_count']}B)"
            for s in seeds
        ],
        fontsize=8.5,
        color="#cbd5e1",
    )
    ax_c.set_ylabel("Count (Niches / Chains / Shifts)", fontsize=9.0, color="#cbd5e1")
    ymax_c = max(max(vals_all_outer, default=1), max(vals_top_outer, default=1), 10)
    ax_c.set_ylim(0, ymax_c * 1.25)
    ax_c.tick_params(axis="y", colors="#cbd5e1", labelsize=8.4)
    ax_c.grid(axis="y", color="#1f2937", ls="--", alpha=0.7)
    ax_c.legend(
        loc="upper right",
        ncol=2,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=7.6,
    )
    for spine in ax_c.spines.values():
        spine.set_edgecolor("#334155")

    # ------------------------------------------------------------------
    # Panel D (Bottom Right): 5-Seed Matched-Budget Trajectory (Mean ± 1 Std)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer_gs[1, 1])
    ax_d.set_facecolor("#111827")
    ax_d.set_title(
        f"D. {n_seeds}-Seed Matched-Evaluation Trajectory (Mean ± 1 Std): Niches & Burst Descendants",
        fontsize=10.4,
        color="#e2e8f0",
        fontweight="bold",
        pad=8,
    )

    max_eval = max(
        (
            max(
                (int(m.get("total_evals", 0)) for m in trajectories[s]["cascading_efe"]),
                default=0,
            )
            for s in seeds
        ),
        default=17760,
    )
    eval_grid = np.linspace(float(pop_size), float(max(max_eval, pop_size)), num=120)

    flat_curves = []
    casc_curves = []
    desc_curves = []
    for s in seeds:
        fm = trajectories[s]["flat_branching"]
        cm = trajectories[s]["cascading_efe"]
        if fm:
            fx = np.array([(int(m["gen"]) + 1) * int(pop_size) for m in fm], dtype=np.float64)
            fy = np.array([float(m["num_niches"]) for m in fm], dtype=np.float64)
            flat_curves.append(np.interp(eval_grid, fx, fy))
        if cm:
            cx = np.array([float(m["total_evals"]) for m in cm], dtype=np.float64)
            cy = np.array([float(m["num_niches"]) for m in cm], dtype=np.float64)
            cd = np.array([100.0 * float(m.get("pop_burst_descendant_frac", 0.0)) for m in cm], dtype=np.float64)
            casc_curves.append(np.interp(eval_grid, cx, cy))
            desc_curves.append(np.interp(eval_grid, cx, cd))

    traj_ddof = 1 if n_seeds > 1 else 0
    if flat_curves:
        f_arr = np.vstack(flat_curves)
        f_mu, f_sd = f_arr.mean(axis=0), f_arr.std(axis=0, ddof=traj_ddof)
        ax_d.plot(eval_grid, f_mu, color="#94a3b8", lw=2.1, ls="--", label="Flat Branching Niches")
        ax_d.fill_between(eval_grid, f_mu - f_sd, f_mu + f_sd, color="#94a3b8", alpha=0.18)
    if casc_curves:
        c_arr = np.vstack(casc_curves)
        c_mu, c_sd = c_arr.mean(axis=0), c_arr.std(axis=0, ddof=traj_ddof)
        ax_d.plot(eval_grid, c_mu, color="#38bdf8", lw=2.3, label="Cascading EFE Niches")
        ax_d.fill_between(eval_grid, c_mu - c_sd, c_mu + c_sd, color="#38bdf8", alpha=0.20)

    ax_d.set_xlabel("Cumulative CPPN Evaluations (Exact Matched Budget)", fontsize=9.0, color="#cbd5e1")
    ax_d.set_ylabel("Occupied Positive Niches (of 64)", fontsize=9.0, color="#38bdf8")
    ax_d.tick_params(colors="#cbd5e1", labelsize=8.4)
    ax_d.grid(color="#1f2937", ls="--", alpha=0.7)

    ax_d2 = ax_d.twinx()
    if desc_curves:
        d_arr = np.vstack(desc_curves)
        d_mu, d_sd = d_arr.mean(axis=0), d_arr.std(axis=0, ddof=traj_ddof)
        ax_d2.plot(eval_grid, d_mu, color="#34d399", lw=1.9, alpha=0.90, label="Pop Burst Descendants (%)")
        ax_d2.fill_between(
            eval_grid,
            np.clip(d_mu - d_sd, 0.0, 100.0),
            np.clip(d_mu + d_sd, 0.0, 100.0),
            color="#34d399",
            alpha=0.16,
        )
    ax_d2.set_ylabel("Outer Pop Burst Descendants (%)", fontsize=9.0, color="#34d399")
    ax_d2.set_ylim(-3, 106)
    ax_d2.tick_params(axis="y", colors="#34d399", labelsize=8.4)

    l1, lb1 = ax_d.get_legend_handles_labels()
    l2, lb2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(
        l1 + l2,
        lb1 + lb2,
        loc="lower right",
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=7.8,
    )
    for spine in ax_d.spines.values():
        spine.set_edgecolor("#334155")
    for spine in ax_d2.spines.values():
        spine.set_edgecolor("#334155")

    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Per-Seed Execution & Resume Support
# ---------------------------------------------------------------------------


def _compute_seed_fingerprint(args: argparse.Namespace, seed: int) -> str:
    """Canonical SHA-256 fingerprint of Phase 12C hyperparameters for cache validation."""
    payload = {
        "schema_version": SEED_SUMMARY_SCHEMA_VERSION,
        "seed": int(seed),
        "outer_gens": int(args.outer_gens),
        "pop_size": int(args.pop_size),
        "num_parents": int(args.num_parents),
        "max_bursts": int(args.max_bursts),
        "burst_gens": int(args.burst_gens),
        "burst_pop": int(args.burst_pop),
        "burst_parents": int(args.burst_parents),
        "burst_threshold": float(args.burst_threshold),
        "min_burst_gen": int(args.min_burst_gen),
        "burst_cooldown": int(args.burst_cooldown),
        "archive_rank_by": str(args.archive_rank_by),
        "archive_dedup_cos": float(args.archive_dedup_cos),
    }
    # Stage 2 controls enter the fingerprint only when enabled, so existing caches keep their value.
    if getattr(args, "flat_matched_injection", False):
        payload["flat_matched_injection"] = True
    if getattr(args, "heldout_critic_model", None):
        payload["heldout_critic"] = {
            "model": str(args.heldout_critic_model),
            "views": int(args.heldout_critic_views),
            "view_seed": int(args.heldout_critic_view_seed),
        }
    return json_sha256(payload, compact=True)


def _arm_fingerprints(args: argparse.Namespace, seed: int) -> tuple[str, set[str]]:
    """Fingerprint of the evolution of an arm, and every fingerprint that a stored arm may carry.

    The stage 2 controls do not change how an arm evolves, so the first value leaves them out. Runs
    made before the two were told apart, finished or interrupted, carry the fingerprint of the seed
    with its controls.
    """
    def _with(injection: bool, critic: str | None) -> str:
        changed = {**vars(args), "flat_matched_injection": injection, "heldout_critic_model": critic}
        return _compute_seed_fingerprint(argparse.Namespace(**changed), seed)

    critics = {None, getattr(args, "heldout_critic_model", None)}
    return _with(False, None), {_with(injection, critic) for injection in (False, True) for critic in critics}


def _stamp_summary_fingerprint(summary_path: Path, config_fingerprint: str) -> None:
    if not summary_path.exists():
        return
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if data.get("config_fingerprint") != config_fingerprint:
            data["config_fingerprint"] = config_fingerprint
            summary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_archive_from_ckpt(ckpt_path: Path) -> tuple[MultiNicheBranchingArchive, torch.Tensor, torch.Tensor]:
    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])
    dino = ckpt["archive_dino_embeddings"].detach().float().cpu()
    clip = ckpt["archive_clip_embeddings"].detach().float().cpu()
    return archive, dino, clip


def run_single_seed(
    seed: int,
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    encoder: MultiBackboneEncoder,
    text_cache: CLIPTextEncoderCache,
    obj_text_embeds: torch.Tensor,
    abs_text_embeds: torch.Tensor,
    critics_cache: dict[str, DetailAwareEoTCritic],
    detail_scorer: MultiConceptDetailScorer | None = None,
    heldout_critic: HeldOutDetailCritic | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Run (or resume) BOTH arms for a single seed, uniformly evaluate, UFR-audit, and save seed_summary.json.

    Stage 2 controls (``seed_summary["stage2_controls"]``): with ``args.flat_matched_injection`` a
    third arm (:class:`MatchedInjectionFlatRunner`) gets the flat arm's generations and the cascading
    arm's injection events without refinement; with ``heldout_critic`` every arm's archive is also
    scored by a critic that no burst optimizes.
    """
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    casc_dir = seed_dir / "cascading_efe"
    flat_dir = seed_dir / "flat_branching"
    seed_summary_path = seed_dir / "seed_summary.json"
    expected_fp = _compute_seed_fingerprint(args, seed)
    arm_fp, arm_fps = _arm_fingerprints(args, seed)
    allow_resume = bool(getattr(args, "resume", False))

    if (
        allow_resume
        and not args.force
        and not args.eval_only
        and seed_summary_path.exists()
    ):
        try:
            cached = json.loads(seed_summary_path.read_text(encoding="utf-8"))
            if (
                int(cached.get("schema_version", 0)) == SEED_SUMMARY_SCHEMA_VERSION
                and cached.get("config_fingerprint") == expected_fp
            ):
                print(f"[Phase 12C] Reusing completed seed_{seed} from {_to_repo_rel_posix(seed_summary_path)}", flush=True)
                trajs = {
                    "cascading_efe": _load_jsonl(casc_dir / "metrics.jsonl"),
                    "flat_branching": _load_jsonl(flat_dir / "metrics.jsonl"),
                }
                return cached, trajs
            print(
                f"[Phase 12C] Stale seed_{seed} cache fingerprint mismatch "
                f"(cached={cached.get('config_fingerprint')!r} != expected={expected_fp!r}); recomputing.",
                flush=True,
            )
        except Exception:
            pass

    t_seed = time.perf_counter()
    print(
        f"\n{'=' * 78}\n"
        f"[Phase 12C] SEED {seed} — Matched-Budget Cascading EFE vs. Flat Branching "
        f"(threads={args.num_threads}, device={device}, cpu_bf16=True)\n"
        f"{'=' * 78}",
        flush=True,
    )

    # 1. Treatment: Cascading Exaptation
    casc_summary_path = casc_dir / "summary.json"
    casc_ckpt_path = casc_dir / "checkpoints" / f"gen_{args.outer_gens - 1:04d}.pt"
    can_load_casc = False
    if (allow_resume or args.eval_only) and (not args.force) and casc_summary_path.exists() and casc_ckpt_path.exists():
        if args.eval_only:
            can_load_casc = True
        else:
            try:
                _cs = json.loads(casc_summary_path.read_text(encoding="utf-8"))
                can_load_casc = _cs.get("config_fingerprint") in arm_fps
            except Exception:
                can_load_casc = False

    if can_load_casc:
        print(f"[Seed {seed}] Loading completed cascading_efe from {_to_repo_rel_posix(casc_dir)}", flush=True)
        casc_summary = json.loads(casc_summary_path.read_text(encoding="utf-8"))
        casc_archive, casc_full_dino, casc_full_clip = _load_archive_from_ckpt(casc_ckpt_path)
        casc_metrics = _load_jsonl(casc_dir / "metrics.jsonl")
    else:
        if args.eval_only:
            raise FileNotFoundError(f"--eval-only specified but missing cascading outputs in {casc_dir}")
        print(
            f"[Seed {seed}] === ARM 1/2: Treatment cascading_efe ({args.outer_gens} outer gens + "
            f"up to {args.max_bursts} auto {args.burst_gens}-gen bursts) ===",
            flush=True,
        )
        casc_exp_cfg = _build_experiment_config(
            generations=args.outer_gens,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            seed=seed,
            output_dir=_to_repo_rel_posix(seed_dir) or str(seed_dir),
            exp_name="cascading_efe",
            grid_interval=50,
            checkpoint_interval=min(100, args.outer_gens),
            device=str(device),
        )
        casc_cfg = CascadingConfig(
            burst_threshold=args.burst_threshold,
            burst_trigger_metric="eot_margin",
            max_bursts=args.max_bursts,
            min_burst_gen=args.min_burst_gen,
            burst_cooldown=args.burst_cooldown,
            burst_generations=args.burst_gens,
            burst_pop_size=args.burst_pop,
            burst_num_parents=args.burst_parents,
            burst_elitism=2,
            burst_lambda_prag=3.0,
            burst_lambda_epi=0.4,
            burst_gamma_amb=50.0,
            burst_brightness_reg_weight=0.15,
            burst_inject_exact=True,
            burst_inject_children=5,
            burst_inject_crossovers=2,
        )
        casc_obs = _make_fresh_outer_observer(
            obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=seed, device=device
        )
        dedup_cos = (
            float(args.archive_dedup_cos)
            if args.archive_dedup_cos is not None and float(args.archive_dedup_cos) > 0.0
            else None
        )
        casc_runner = CascadingExaptationRunner(
            cfg=casc_exp_cfg,
            output_dir=casc_dir,
            cascading_cfg=casc_cfg,
            encoder=encoder,
            observer=casc_obs,
            text_cache=text_cache,
            detail_scorer=detail_scorer,
            archive_rank_by=args.archive_rank_by,
            archive_dedup_cos_threshold=dedup_cos,
        )
        casc_summary = casc_runner.run(verbose=True, render_showcase=True, showcase_tile_size=256)
        casc_archive = casc_runner.archive
        casc_full_dino, casc_full_clip = _get_runner_archive_tensors(casc_runner)
        casc_metrics = casc_runner.logger.load_metrics()
        _sanitize_sub_run_files(casc_dir)
        _stamp_summary_fingerprint(casc_summary_path, arm_fp)
        casc_summary = json.loads(casc_summary_path.read_text(encoding="utf-8"))

    casc_total_evals = int(casc_summary["eval_budget"]["total_evals"])
    matched_flat_gens = casc_total_evals // int(args.pop_size)
    if matched_flat_gens * int(args.pop_size) != casc_total_evals:
        raise ValueError(
            f"Seed {seed} budget mismatch: casc_total_evals={casc_total_evals} "
            f"not divisible by pop_size={args.pop_size}"
        )
    print(
        f"[Seed {seed}] cascading_efe total_evals={casc_total_evals} "
        f"(bursts={casc_summary['eval_budget']['num_bursts_triggered']}) -> "
        f"flat_branching matched to EXACTLY {matched_flat_gens} gens ({matched_flat_gens * args.pop_size} evals)",
        flush=True,
    )

    # 2. Matched-Budget Control: Flat Branching
    flat_summary_path = flat_dir / "summary.json"
    flat_ckpt_path = flat_dir / "checkpoints" / f"gen_{matched_flat_gens - 1:04d}.pt"
    can_load_flat = False
    if (allow_resume or args.eval_only) and (not args.force) and flat_summary_path.exists() and flat_ckpt_path.exists():
        if args.eval_only:
            can_load_flat = True
        else:
            try:
                _fs = json.loads(flat_summary_path.read_text(encoding="utf-8"))
                can_load_flat = _fs.get("config_fingerprint") in arm_fps
            except Exception:
                can_load_flat = False

    if can_load_flat:
        print(f"[Seed {seed}] Loading completed flat_branching from {_to_repo_rel_posix(flat_dir)}", flush=True)
        flat_summary = json.loads(flat_summary_path.read_text(encoding="utf-8"))
        flat_archive, flat_full_dino, flat_full_clip = _load_archive_from_ckpt(flat_ckpt_path)
        flat_metrics = _load_jsonl(flat_dir / "metrics.jsonl")
    else:
        if args.eval_only:
            raise FileNotFoundError(f"--eval-only specified but missing flat outputs in {flat_dir}")
        print(
            f"[Seed {seed}] === ARM 2/2: Matched-Budget Control flat_branching "
            f"({matched_flat_gens} gens, {matched_flat_gens * args.pop_size} evals, 0 bursts) ===",
            flush=True,
        )
        flat_exp_cfg = _build_experiment_config(
            generations=matched_flat_gens,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            seed=seed,
            output_dir=_to_repo_rel_posix(seed_dir) or str(seed_dir),
            exp_name="flat_branching",
            grid_interval=50,
            checkpoint_interval=min(100, matched_flat_gens),
            device=str(device),
        )
        flat_obs = _make_fresh_outer_observer(
            obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=seed, device=device
        )
        dedup_cos = (
            float(args.archive_dedup_cos)
            if args.archive_dedup_cos is not None and float(args.archive_dedup_cos) > 0.0
            else None
        )
        # C4: Refuse to resume from stale checkpoints on config_fingerprint mismatch
        flat_fp_mismatch = False
        if flat_summary_path.exists():
            try:
                _old_flat_fp = json.loads(flat_summary_path.read_text(encoding="utf-8")).get(
                    "config_fingerprint"
                )
                if _old_flat_fp not in arm_fps:
                    flat_fp_mismatch = True
            except Exception:
                flat_fp_mismatch = True
        flat_runner = BranchingEvolutionRunner(
            cfg=flat_exp_cfg,
            output_dir=flat_dir,
            encoder=encoder,
            observer=flat_obs,
            detail_scorer=detail_scorer,
            archive_rank_by=args.archive_rank_by,
            archive_dedup_cos_threshold=dedup_cos,
            resume=bool(allow_resume and not args.force and not flat_fp_mismatch),
            config_fingerprint=arm_fp,
            resume_fingerprints=arm_fps,  # checkpoints of an arm interrupted before it had its own fingerprint
        )
        flat_summary = flat_runner.run(verbose=True, render_showcase=True, showcase_tile_size=256)
        flat_archive = flat_runner.archive
        flat_full_dino, flat_full_clip = _get_runner_archive_tensors(flat_runner)
        flat_metrics = flat_runner.logger.load_metrics()
        _sanitize_sub_run_files(flat_dir)
        _stamp_summary_fingerprint(flat_summary_path, arm_fp)
        flat_summary = json.loads(flat_summary_path.read_text(encoding="utf-8"))

    # 3. Uniform Evaluation of BOTH Final Archives
    print(f"[Seed {seed}] Running uniform 2v/5v EoT + DetailAwareEoTCritic archive evaluation...", flush=True)
    eval_renderer = CPPNRenderer(CPPNConfig(render_size=112, color_mode="hsv"), device=device)
    eval_broad_obs = _make_fresh_outer_observer(
        obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=999, device=device
    )
    niche_lineage_map = casc_summary.get("cascade_analysis", {}).get("niche_lineage_map", {})

    flat_eval = evaluate_archive_uniformly(
        archive=flat_archive,
        renderer=eval_renderer,
        encoder=encoder,
        broad_observer=eval_broad_obs,
        text_cache=text_cache,
        critics_cache=critics_cache,
        lineage_map=None,
        eval_seed=999,
        device=device,
    )
    casc_eval = evaluate_archive_uniformly(
        archive=casc_archive,
        renderer=eval_renderer,
        encoder=encoder,
        broad_observer=eval_broad_obs,
        text_cache=text_cache,
        critics_cache=critics_cache,
        lineage_map=niche_lineage_map,
        eval_seed=999,
        device=device,
    )

    # Matched-sample-size eRank (striding flat winners to exact cascading winner count, e.g. 3,000)
    n_casc_winners = int(casc_full_dino.shape[0])
    if n_casc_winners > 0:
        casc_matched_dino_erank = float(effective_rank(casc_full_dino))
        casc_matched_clip_erank = float(effective_rank(casc_full_clip))
    else:
        casc_matched_dino_erank = 0.0
        casc_matched_clip_erank = 0.0
    if n_casc_winners > 0 and flat_full_dino.shape[0] > 0:
        flat_stride_idx = (
            torch.linspace(0, flat_full_dino.shape[0] - 1, steps=n_casc_winners).round().long()
        )
        flat_matched_dino_erank = float(effective_rank(flat_full_dino[flat_stride_idx]))
        flat_matched_clip_erank = float(effective_rank(flat_full_clip[flat_stride_idx]))
    else:
        flat_matched_dino_erank = 0.0
        flat_matched_clip_erank = 0.0

    # Paired concept comparison on burst-targeted concepts
    flat_by_c = {d["concept_label"]: d for d in flat_eval["per_niche"]}
    casc_by_c = {d["concept_label"]: d for d in casc_eval["per_niche"]}
    burst_concepts = [ev["target_concept"] for ev in casc_summary.get("burst_events", [])]
    paired_burst_concepts: list[dict[str, Any]] = []
    for c in burst_concepts:
        c_row = casc_by_c.get(c)
        f_row = flat_by_c.get(c)
        paired_burst_concepts.append(
            {
                "concept": c,
                "casc_u_detail_eot": float(c_row["u_detail_eot"]) if c_row else None,
                "flat_u_detail_eot": float(f_row["u_detail_eot"]) if f_row else None,
                "delta_u_detail_eot": (
                    float(c_row["u_detail_eot"] - f_row["u_detail_eot"])
                    if (c_row and f_row)
                    else None
                ),
                "casc_broad_margin": float(c_row["uniform_eot_margin"]) if c_row else None,
                "flat_broad_margin": float(f_row["uniform_eot_margin"]) if f_row else None,
            }
        )

    # Post-fix cascade accounting
    cascade_accounting = _extract_cascade_accounting(casc_summary)

    # 4. Kumar-Exact LayerizedCPPN UFR Audit on Top-3 Elites of Both Arms
    print(f"[Seed {seed}] Running Kumar-exact LayerizedCPPN UFR audit on Top-3 elites/arm...", flush=True)
    flat_ufr = _audit_top3_ufr(
        flat_archive,
        flat_eval["top16_by_detail"],
        eval_renderer,
        encoder,
        seed=seed,
        arm_name="flat_branching",
        arm_seed_offset=100,
    )
    casc_ufr = _audit_top3_ufr(
        casc_archive,
        casc_eval["top16_by_detail"],
        eval_renderer,
        encoder,
        seed=seed,
        arm_name="cascading_efe",
        arm_seed_offset=200,
    )

    # 5. Stage 2 controls: matched-injection flat arm and held-out critic
    stage2: dict[str, Any] = {}
    archives_for_heldout: dict[str, Any] = {"flat_branching": flat_archive, "cascading_efe": casc_archive}
    evals_for_heldout: dict[str, dict[str, Any]] = {"flat_branching": flat_eval, "cascading_efe": casc_eval}
    if getattr(args, "flat_matched_injection", False):
        inj_dir = seed_dir / "flat_matched_injection"
        schedule = [int(ev["outer_gen"]) for ev in casc_summary.get("burst_events", [])]
        inj_summary_path = inj_dir / "summary.json"
        inj_ckpt_path = inj_dir / "checkpoints" / f"gen_{matched_flat_gens - 1:04d}.pt"
        inj_stored = (read_provenance(inj_dir) or {}).get("config") or {}
        can_load_inj = (
            (allow_resume or args.eval_only)
            and not args.force
            and inj_summary_path.exists()
            and inj_ckpt_path.exists()
            and (args.eval_only or (inj_stored.get("fingerprint") in arm_fps and inj_stored.get("schedule") == schedule))
        )
        if can_load_inj:
            print(f"[Seed {seed}] Loading completed flat_matched_injection from {_to_repo_rel_posix(inj_dir)}", flush=True)
            inj_summary = json.loads(inj_summary_path.read_text(encoding="utf-8"))
            inj_archive, _, _ = _load_archive_from_ckpt(inj_ckpt_path)
        elif args.eval_only:
            raise FileNotFoundError(f"--eval-only specified but missing injection outputs in {inj_dir}")
        else:
            print(
                f"[Seed {seed}] === Stage 2: flat_matched_injection ({matched_flat_gens} gens, "
                f"injections at {schedule}, no refinement) ===",
                flush=True,
            )
            inj_exp_cfg = _build_experiment_config(
                generations=matched_flat_gens,
                pop_size=args.pop_size,
                num_parents=args.num_parents,
                seed=seed,
                output_dir=_to_repo_rel_posix(seed_dir) or str(seed_dir),
                exp_name="flat_matched_injection",
                grid_interval=50,
                checkpoint_interval=min(100, matched_flat_gens),
                device=str(device),
            )
            inj_casc_cfg = CascadingConfig(
                burst_threshold=args.burst_threshold,
                burst_trigger_metric="eot_margin",
                max_bursts=max(1, len(schedule)),
                min_burst_gen=0,
                burst_cooldown=0,
                burst_generations=args.burst_gens,
                burst_pop_size=args.burst_pop,
                burst_num_parents=args.burst_parents,
                burst_elitism=2,
                burst_inject_exact=True,
                burst_inject_children=5,
                burst_inject_crossovers=2,
            )
            inj_dedup = (
                float(args.archive_dedup_cos)
                if args.archive_dedup_cos is not None and float(args.archive_dedup_cos) > 0.0
                else None
            )
            inj_runner = MatchedInjectionFlatRunner(
                cfg=inj_exp_cfg,
                output_dir=inj_dir,
                cascading_cfg=inj_casc_cfg,
                encoder=encoder,
                observer=_make_fresh_outer_observer(
                    obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=seed, device=device
                ),
                text_cache=text_cache,
                detail_scorer=detail_scorer,
                archive_rank_by=args.archive_rank_by,
                archive_dedup_cos_threshold=inj_dedup,
                injection_schedule=schedule,
            )
            inj_summary = inj_runner.run(verbose=True, render_showcase=False)
            _sanitize_sub_run_files(inj_dir)
            inj_archive = inj_runner.archive
            write_provenance(
                inj_dir,
                build_provenance(
                    {"fingerprint": arm_fp, "schedule": schedule, "cfg": inj_exp_cfg.to_dict()},
                    repo_root=REPO_ROOT,
                ),
            )
        inj_eval = evaluate_archive_uniformly(
            archive=inj_archive,
            renderer=eval_renderer,
            encoder=encoder,
            broad_observer=eval_broad_obs,
            text_cache=text_cache,
            critics_cache=critics_cache,
            lineage_map=None,
            eval_seed=999,
            device=device,
        )
        archives_for_heldout["flat_matched_injection"] = inj_archive
        evals_for_heldout["flat_matched_injection"] = inj_eval
        stage2["flat_matched_injection"] = {
            "injection_schedule": schedule,
            "num_injection_events": int(inj_summary["eval_budget"]["num_bursts_triggered"]),
            "injected_pop_counts": [int(e["injected_pop_count"]) for e in inj_summary.get("burst_events", [])],
            "cascading_injected_pop_counts": [
                int(e["injected_pop_count"]) for e in casc_summary.get("burst_events", [])
            ],
            "total_evals": int(inj_summary["eval_budget"]["total_evals"]),
            "head": {k: inj_eval[k] for k in STAGE2_HEAD_KEYS},
            "uniform_eval_top8_by_detail": inj_eval["top8_by_detail"],
        }
    if heldout_critic is not None:
        print(f"[Seed {seed}] Scoring archives with held-out critic {heldout_critic.model_name}...", flush=True)
        ho: dict[str, Any] = {}
        for arm_name, arch in archives_for_heldout.items():
            ev = evals_for_heldout[arm_name]
            ho[arm_name] = evaluate_archive_heldout(
                arch,
                eval_renderer,
                heldout_critic,
                treatment_ranking={
                    "top8_by_detail": ev["top8_by_detail"],
                    "top16_by_detail": ev["top16_by_detail"],
                },
            )
        stage2["heldout_critic"] = ho

    flat_total_evals = int(matched_flat_gens * int(args.pop_size))
    seed_wall_s = float(time.perf_counter() - t_seed)

    flat_head = {
        "total_evals": flat_total_evals,
        "wall_time_s": float(flat_summary["total_wall_time_s"]),
        "num_niches_raw": int(flat_eval["num_niches_raw"]),
        "num_niches_2v_positive": int(flat_eval["num_niches_2v_positive"]),
        "num_niches_detail_positive": int(flat_eval["num_niches_detail_positive"]),
        "eot_2v_survival_top1_frac": float(flat_eval["eot_2v_survival_top1_frac"]),
        "eot_2v_survival_all_elites_frac": float(flat_eval["eot_2v_survival_all_elites_frac"]),
        "subpixel_drop_top1_mean": float(flat_eval["subpixel_drop_top1_mean"]),
        "subpixel_drop_all_elites_mean": float(flat_eval["subpixel_drop_all_elites_mean"]),
        "eot_5v_survival_all_elites_frac": float(flat_eval["eot_5v_survival_all_elites_frac"]),
        "subpixel_drop_5v_all_elites_mean": float(flat_eval["subpixel_drop_5v_all_elites_mean"]),
        "archive_max_eot_margin": float(flat_eval["archive_max_eot_margin"]),
        "archive_mean_eot_margin": float(flat_eval["archive_mean_eot_margin"]),
        "archive_mean_u_var": float(flat_eval["archive_mean_u_var"]),
        "archive_max_u_detail_eot": float(flat_eval["archive_max_u_detail_eot"]),
        "archive_mean_u_detail_eot": float(flat_eval["archive_mean_u_detail_eot"]),
        "top8_by_detail_mean_u_detail_eot": float(flat_eval["top8_by_detail_mean_u_detail_eot"]),
        "top8_by_detail_mean_raw_detail_margin": float(flat_eval["top8_by_detail_mean_raw_detail_margin"]),
        "top8_by_detail_mean_eot_margin": float(flat_eval["top8_by_detail_mean_eot_margin"]),
        "top16_by_detail_mean_u_detail_eot": float(flat_eval["top16_by_detail_mean_u_detail_eot"]),
        "top16_by_detail_mean_raw_detail_margin": float(flat_eval["top16_by_detail_mean_raw_detail_margin"]),
        "top16_by_detail_mean_eot_margin": float(flat_eval["top16_by_detail_mean_eot_margin"]),
        "top8_by_broad_mean_eot_margin": float(flat_eval["top8_by_broad_mean_eot_margin"]),
        "top8_by_broad_mean_u_detail_eot": float(flat_eval["top8_by_broad_mean_u_detail_eot"]),
        "top16_by_broad_mean_eot_margin": float(flat_eval["top16_by_broad_mean_eot_margin"]),
        "top16_by_broad_mean_u_detail_eot": float(flat_eval["top16_by_broad_mean_u_detail_eot"]),
        "final_dino_erank_all_winners": float(flat_summary["diversity_stats"]["final_dino_erank"]),
        "final_clip_erank_all_winners": float(flat_summary["diversity_stats"]["final_clip_erank"]),
        "matched_3000_dino_erank": float(flat_matched_dino_erank),
        "matched_3000_clip_erank": float(flat_matched_clip_erank),
        "niche_dino_erank": float(flat_eval["niche_dino_erank"]),
        "niche_clip_erank": float(flat_eval["niche_clip_erank"]),
        "mean_late_revisit_rate": float(flat_summary["diversity_stats"]["mean_late_revisit_rate"]),
        "final_mean_nodes": float(flat_summary["complexity_stats"]["final_mean_nodes"]),
        "final_mean_conns": float(flat_summary["complexity_stats"]["final_mean_conns"]),
        "final_mean_depth": float(flat_summary["complexity_stats"]["final_mean_depth"]),
        "burst_triggered_count": 0,
        "burst_reinjected_count": 0,
        "outer_cross_concept_cascades": 0,
        "final_top_outer_cross_concept_cascades": 0,
        "in_burst_concept_shifts": 0,
    }

    casc_head = {
        "total_evals": casc_total_evals,
        "wall_time_s": float(casc_summary["total_wall_time_s"]),
        "num_niches_raw": int(casc_eval["num_niches_raw"]),
        "num_niches_2v_positive": int(casc_eval["num_niches_2v_positive"]),
        "num_niches_detail_positive": int(casc_eval["num_niches_detail_positive"]),
        "eot_2v_survival_top1_frac": float(casc_eval["eot_2v_survival_top1_frac"]),
        "eot_2v_survival_all_elites_frac": float(casc_eval["eot_2v_survival_all_elites_frac"]),
        "subpixel_drop_top1_mean": float(casc_eval["subpixel_drop_top1_mean"]),
        "subpixel_drop_all_elites_mean": float(casc_eval["subpixel_drop_all_elites_mean"]),
        "eot_5v_survival_all_elites_frac": float(casc_eval["eot_5v_survival_all_elites_frac"]),
        "subpixel_drop_5v_all_elites_mean": float(casc_eval["subpixel_drop_5v_all_elites_mean"]),
        "archive_max_eot_margin": float(casc_eval["archive_max_eot_margin"]),
        "archive_mean_eot_margin": float(casc_eval["archive_mean_eot_margin"]),
        "archive_mean_u_var": float(casc_eval["archive_mean_u_var"]),
        "archive_max_u_detail_eot": float(casc_eval["archive_max_u_detail_eot"]),
        "archive_mean_u_detail_eot": float(casc_eval["archive_mean_u_detail_eot"]),
        "top8_by_detail_mean_u_detail_eot": float(casc_eval["top8_by_detail_mean_u_detail_eot"]),
        "top8_by_detail_mean_raw_detail_margin": float(casc_eval["top8_by_detail_mean_raw_detail_margin"]),
        "top8_by_detail_mean_eot_margin": float(casc_eval["top8_by_detail_mean_eot_margin"]),
        "top16_by_detail_mean_u_detail_eot": float(casc_eval["top16_by_detail_mean_u_detail_eot"]),
        "top16_by_detail_mean_raw_detail_margin": float(casc_eval["top16_by_detail_mean_raw_detail_margin"]),
        "top16_by_detail_mean_eot_margin": float(casc_eval["top16_by_detail_mean_eot_margin"]),
        "top8_by_broad_mean_eot_margin": float(casc_eval["top8_by_broad_mean_eot_margin"]),
        "top8_by_broad_mean_u_detail_eot": float(casc_eval["top8_by_broad_mean_u_detail_eot"]),
        "top16_by_broad_mean_eot_margin": float(casc_eval["top16_by_broad_mean_eot_margin"]),
        "top16_by_broad_mean_u_detail_eot": float(casc_eval["top16_by_broad_mean_u_detail_eot"]),
        "final_dino_erank_all_winners": float(casc_summary["diversity_stats"]["final_dino_erank"]),
        "final_clip_erank_all_winners": float(casc_summary["diversity_stats"]["final_clip_erank"]),
        "matched_3000_dino_erank": float(casc_matched_dino_erank),
        "matched_3000_clip_erank": float(casc_matched_clip_erank),
        "niche_dino_erank": float(casc_eval["niche_dino_erank"]),
        "niche_clip_erank": float(casc_eval["niche_clip_erank"]),
        "mean_late_revisit_rate": float(casc_summary["diversity_stats"]["mean_late_revisit_rate"]),
        "final_mean_nodes": float(casc_summary["complexity_stats"]["final_mean_nodes"]),
        "final_mean_conns": float(casc_summary["complexity_stats"]["final_mean_conns"]),
        "final_mean_depth": float(casc_summary["complexity_stats"]["final_mean_depth"]),
        "burst_triggered_count": int(cascade_accounting["burst_triggered_count"]),
        "burst_reinjected_count": int(cascade_accounting["burst_reinjected_count"]),
        "outer_cross_concept_cascades": int(cascade_accounting["outer_cross_concept_cascades"]),
        "final_top_outer_cross_concept_cascades": int(
            cascade_accounting["final_top_outer_cross_concept_cascades"]
        ),
        "in_burst_concept_shifts": int(cascade_accounting["in_burst_concept_shifts"]),
    }

    seed_result: dict[str, Any] = {
        "schema_version": SEED_SUMMARY_SCHEMA_VERSION,
        "config_fingerprint": expected_fp,
        "seed": int(seed),
        "seed_wall_time_s": seed_wall_s,
        "stage2_controls": stage2,
        "matched_eval_budget": {
            "flat_branching_evals": flat_total_evals,
            "flat_branching_outer_gens": int(matched_flat_gens),
            "cascading_efe_evals": casc_total_evals,
            "cascading_efe_outer_gens": int(args.outer_gens),
            "cascading_efe_outer_evals": int(casc_summary["eval_budget"]["outer_evals"]),
            "cascading_efe_burst_evals": int(casc_summary["eval_budget"]["burst_evals"]),
            "cascading_efe_num_bursts": int(casc_summary["eval_budget"]["num_bursts_triggered"]),
            "exact_budget_match": bool(flat_total_evals == casc_total_evals),
        },
        "head_to_head": {
            "flat_branching": flat_head,
            "cascading_efe": casc_head,
        },
        "cascade_accounting": cascade_accounting,
        "burst_events": casc_summary.get("burst_events", []),
        "cascade_analysis": casc_summary.get("cascade_analysis", {}),
        "paired_burst_concepts": paired_burst_concepts,
        "uniform_eval": {
            "flat_branching": flat_eval,
            "cascading_efe": casc_eval,
        },
        "ufr_top3_audit": {
            "flat_branching": flat_ufr,
            "cascading_efe": casc_ufr,
        },
        "artifacts": {
            "cascading_summary": _to_repo_rel_posix(casc_summary_path),
            "flat_summary": _to_repo_rel_posix(flat_summary_path),
            "cascading_ckpt": _to_repo_rel_posix(casc_ckpt_path),
            "flat_ckpt": _to_repo_rel_posix(flat_ckpt_path),
        },
    }

    seed_summary_path.write_text(json.dumps(seed_result, indent=2), encoding="utf-8")
    print(
        f"[Seed {seed} DONE in {seed_wall_s:.1f}s] "
        f"Evals={casc_total_evals} (match={flat_total_evals == casc_total_evals}) | "
        f"Max u_det: Casc {casc_head['archive_max_u_detail_eot']:+.4f} vs Flat {flat_head['archive_max_u_detail_eot']:+.4f} | "
        f"Top8 u_det: {casc_head['top8_by_detail_mean_u_detail_eot']:+.4f} vs {flat_head['top8_by_detail_mean_u_detail_eot']:+.4f} | "
        f"Top16 u_det: {casc_head['top16_by_detail_mean_u_detail_eot']:+.4f} vs {flat_head['top16_by_detail_mean_u_detail_eot']:+.4f} | "
        f"Niches(2v+): {casc_head['num_niches_2v_positive']} vs {flat_head['num_niches_2v_positive']} | "
        f"OuterCasc={cascade_accounting['outer_cross_concept_cascades']} (#1={cascade_accounting['final_top_outer_cross_concept_cascades']}) "
        f"InBurstShift={cascade_accounting['in_burst_concept_shifts']}",
        flush=True,
    )

    gc.collect()
    return seed_result, {"cascading_efe": casc_metrics, "flat_branching": flat_metrics}


# ---------------------------------------------------------------------------
# Multi-Seed Aggregation & CSV Export
# ---------------------------------------------------------------------------

HEAD_METRICS_DIRECTION: dict[str, bool | None] = {
    "archive_max_u_detail_eot": True,
    "top8_by_detail_mean_u_detail_eot": True,
    "top16_by_detail_mean_u_detail_eot": True,
    "archive_mean_u_detail_eot": True,
    "top8_by_detail_mean_raw_detail_margin": True,
    "top16_by_detail_mean_raw_detail_margin": True,
    "top8_by_detail_mean_eot_margin": True,
    "top16_by_detail_mean_eot_margin": True,
    "archive_max_eot_margin": True,
    "archive_mean_eot_margin": True,
    "top8_by_broad_mean_eot_margin": True,
    "top16_by_broad_mean_eot_margin": True,
    "top8_by_broad_mean_u_detail_eot": True,
    "top16_by_broad_mean_u_detail_eot": True,
    "num_niches_raw": True,
    "num_niches_2v_positive": True,
    "num_niches_detail_positive": True,
    "eot_2v_survival_top1_frac": True,
    "eot_2v_survival_all_elites_frac": True,
    "subpixel_drop_top1_mean": False,
    "subpixel_drop_all_elites_mean": False,
    "eot_5v_survival_all_elites_frac": True,
    "subpixel_drop_5v_all_elites_mean": False,
    "archive_mean_u_var": False,
    "matched_3000_dino_erank": True,
    "matched_3000_clip_erank": True,
    "final_dino_erank_all_winners": True,
    "final_clip_erank_all_winners": True,
    "niche_dino_erank": True,
    "niche_clip_erank": True,
    "mean_late_revisit_rate": False,
    "matched_late_revisit_rate": False,  # the same over the generations both arms have
    "final_mean_nodes": None,
    "final_mean_conns": None,
    "final_mean_depth": None,
    "wall_time_s": False,
    "total_evals": None,
}

UFR_METRICS_DIRECTION: dict[str, bool | None] = {
    "novel_fraction": True,
    "num_novel_maps": True,
    "straightness": True,
    "col_sweep_straightness": True,
    "symmetry_preservation": True,
    "mean_sym_preservation": True,
    "col_sweep_sym_energy": False,
    "active_mean_sweep_sym_energy": False,
    "raw_active_hidden_sym_energy": False,
    "pca_active_hidden_sym_energy": False,
    "output_sym_energy": False,
    "col_sweep_active_mid_jitter": False,
    "col_sweep_min_id_retention": True,
    "active_mean_min_id_retention": True,
    "mean_semantic_range": None,
    "depth": None,
    "active_connections": None,
    "hidden_nodes": None,
    "num_nodes": None,
    "dense_num_parameters": None,
    "layerize_max_abs_diff": False,
}

CASCADE_ONLY_KEYS: tuple[str, ...] = (
    "burst_triggered_count",
    "burst_reinjected_count",
    "burst_reinjected_archive_count",
    "burst_top1_exact_retained",
    "burst_top1_lineage_retained",
    "burst_positive_top1_lineage_retained",
    "burst_reinjected_pop_bursts",
    "burst_reinjected_pop_genomes",
    "outer_cross_concept_cascades",
    "final_top_outer_cross_concept_cascades",
    "final_top_in_burst_shift_niches",
    "final_top_cross_concept_niches",
    "final_any_cross_concept_niches",
    "all_time_cross_concept_niches",
    "in_burst_concept_shifts",
    "in_burst_positive_margin_shifts",
    "in_burst_shift_edges",
    "in_burst_shift_event_total",
    "in_burst_only_target_niches",
    "outer_cross_concept_edges",
    "outer_cross_concept_event_total",
    "burst_to_burst_chains",
    "final_top_non_b1_outer_cascades",
    "final_top_late_b4_b6_outer_cascades",
    "mean_burst_u_detail_gain",
    "positive_gain_bursts_count",
)


def _write_summary_csv(
    csv_path: Path,
    seeds: Sequence[int],
    paired_stats: dict[str, dict[str, Any]],
    ufr_paired_stats: dict[str, dict[str, Any]],
    cascade_only_stats: dict[str, dict[str, Any]],
) -> None:
    seed_cols_flat = [f"flat_s{s}" for s in seeds]
    seed_cols_casc = [f"casc_s{s}" for s in seeds]
    fieldnames = [
        "section",
        "metric",
        "higher_is_better",
        "flat_mean",
        "flat_std",
        "flat_std_sample",
        "flat_min",
        "flat_max",
        "casc_mean",
        "casc_std",
        "casc_std_sample",
        "casc_min",
        "casc_max",
        "mean_diff",
        "std_diff_sample",
        "pct_delta",
        "ratio",
        "casc_wins",
        "total_seeds",
        "sign_flip_p_value",
        "ci95_diff_low",
        "ci95_diff_high",
        *seed_cols_flat,
        *seed_cols_casc,
    ]
    rows: list[dict[str, Any]] = []

    def _append_paired(section: str, stats_map: dict[str, dict[str, Any]]) -> None:
        for metric, st in stats_map.items():
            f_s = st["flat_branching"]
            c_s = st["cascading_efe"]
            row: dict[str, Any] = {
                "section": section,
                "metric": metric,
                "higher_is_better": st["higher_is_better"],
                "flat_mean": f_s["mean"],
                "flat_std": f_s["std"],
                "flat_std_sample": f_s.get("std_sample", f_s["std"]),
                "flat_min": f_s["min"],
                "flat_max": f_s["max"],
                "casc_mean": c_s["mean"],
                "casc_std": c_s["std"],
                "casc_std_sample": c_s.get("std_sample", c_s["std"]),
                "casc_min": c_s["min"],
                "casc_max": c_s["max"],
                "mean_diff": st["mean_diff"],
                "std_diff_sample": st.get("std_diff_sample", st.get("std_diff", 0.0)),
                "pct_delta": "" if st["pct_delta"] is None else st["pct_delta"],
                "ratio": "" if st["ratio"] is None else st["ratio"],
                "casc_wins": st["directional_casc_wins"],
                "total_seeds": st["total_seeds"],
                "sign_flip_p_value": st["sign_flip_p_value"],
                "ci95_diff_low": st["ci95_diff"][0],
                "ci95_diff_high": st["ci95_diff"][1],
            }
            for s in seeds:
                row[f"flat_s{s}"] = f_s["per_seed"][str(s)]
                row[f"casc_s{s}"] = c_s["per_seed"][str(s)]
            rows.append(row)

    _append_paired("head_to_head", paired_stats)
    _append_paired("ufr_seed_paired", ufr_paired_stats)

    for metric, st in cascade_only_stats.items():
        row = {
            "section": "cascading_only",
            "metric": metric,
            "higher_is_better": "",
            "flat_mean": 0.0,
            "flat_std": 0.0,
            "flat_std_sample": 0.0,
            "flat_min": 0.0,
            "flat_max": 0.0,
            "casc_mean": st["mean"],
            "casc_std": st["std"],
            "casc_std_sample": st.get("std_sample", st["std"]),
            "casc_min": st["min"],
            "casc_max": st["max"],
            "mean_diff": st["mean"],
            "std_diff_sample": st.get("std_sample", st["std"]),
            "pct_delta": "",
            "ratio": "",
            "casc_wins": "",
            "total_seeds": len(seeds),
            "sign_flip_p_value": "",
            "ci95_diff_low": "",
            "ci95_diff_high": "",
        }
        for s in seeds:
            row[f"flat_s{s}"] = 0.0
            row[f"casc_s{s}"] = st["per_seed"][str(s)]
        rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_matched_late_revisits(seed_summary: dict[str, Any], trajectories: dict[str, list[dict[str, Any]]], start_gen: int = 10) -> None:
    """Add ``matched_late_revisit_rate`` to both arms: the mean late revisit rate over the cascading arm's generations.

    A winner is compared with all winners at least ten generations older, so the rate grows with the
    length of a run, and flat branching runs more outer generations than cascading.
    """
    end_gen = int(seed_summary["matched_eval_budget"]["cascading_efe_outer_gens"])
    for arm, head in seed_summary["head_to_head"].items():
        rates = [float(r["revisit_rate"]) for r in trajectories[arm] if start_gen <= int(r["gen"]) < end_gen]
        head["matched_late_revisit_rate"] = float(np.mean(rates)) if rates else 0.0


def leader_ranks_at_equal_count(
    leaders: dict[str, list[dict[str, torch.Tensor]]], draws: int = 200, seed: int = 0
) -> dict[str, dict[str, Any]]:
    """Effective rank of the niche leaders after the arm with more niches is drawn down to the other's number.

    ``leaders[arm][i]`` holds the ``dino`` and ``clip`` embeddings, one row per niche, of the i-th seed. The
    rank of a set of rows grows with their number, so ``niche_dino_erank`` and ``niche_clip_erank`` partly
    repeat the niche count. For each seed and pair of arms the larger set is subsampled ``draws`` times to the
    size of the smaller one and its mean rank is taken. The tests are descriptive and not corrected.
    """
    def _rank(z: torch.Tensor, count: int, generator: torch.Generator) -> float:
        if int(z.shape[0]) == count:
            return float(effective_rank(z))
        picks = (torch.randperm(int(z.shape[0]), generator=generator)[:count] for _ in range(draws))
        return float(np.mean([effective_rank(z[idx]) for idx in picks]))

    out: dict[str, dict[str, Any]] = {}
    for a, b in STAGE2_ARM_PAIRS:
        if a not in leaders or b not in leaders:
            continue
        res: dict[str, Any] = {}
        for space in ("dino", "clip"):
            generator = torch.Generator().manual_seed(seed)
            ranks: tuple[list[float], list[float]] = ([], [])
            for za, zb in zip((m[space] for m in leaders[a]), (m[space] for m in leaders[b])):
                count = min(int(za.shape[0]), int(zb.shape[0]))
                ranks[0].append(_rank(za, count, generator))
                ranks[1].append(_rank(zb, count, generator))
            res[f"niche_{space}_erank"] = paired_comparison(ranks[0], ranks[1], higher_is_better=True)
        out[f"{a}_vs_{b}"] = res
    return out


def _leader_embeddings(archive: MultiNicheBranchingArchive) -> dict[str, torch.Tensor] | None:
    """Stored DINOv2 and CLIP embeddings of the leader of each niche, or ``None`` if one is missing."""
    top = [archive.niches[c][0] for c in sorted(archive.niches) if archive.niches[c]]
    if not top or any(e.dino_embedding is None or e.clip_embedding is None for e in top):
        return None
    return {"dino": torch.stack([e.dino_embedding for e in top]), "clip": torch.stack([e.clip_embedding for e in top])}


def leader_ranks_of_runs(out_dir: Path, seeds: Sequence[int], seed_summaries: dict[int, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """:func:`leader_ranks_at_equal_count` from the final checkpoints of the arms that every seed has."""
    leaders: dict[str, list[dict[str, torch.Tensor]]] = {}
    for arm, gens_key in (("cascading_efe", "cascading_efe_outer_gens"), ("flat_branching", "flat_branching_outer_gens"),
                          ("flat_matched_injection", "flat_branching_outer_gens")):
        rows: list[dict[str, torch.Tensor]] = []
        for s in seeds:
            last_gen = int(seed_summaries[s]["matched_eval_budget"][gens_key]) - 1
            path = out_dir / f"seed_{s}" / arm / "checkpoints" / f"gen_{last_gen:04d}.pt"
            z = _leader_embeddings(_load_archive_from_ckpt(path)[0]) if path.exists() else None
            if z is not None:
                rows.append(z)
        if len(rows) == len(seeds):
            leaders[arm] = rows
    return leader_ranks_at_equal_count(leaders)


def aggregate_5seed_results(
    seeds: Sequence[int],
    seed_summaries: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact 5-seed paired statistics, 15-elite pooled UFR stats, and cascade accounting."""
    paired_stats: dict[str, dict[str, Any]] = {}
    for mkey, hib in HEAD_METRICS_DIRECTION.items():
        c_vals = [float(seed_summaries[s]["head_to_head"]["cascading_efe"][mkey]) for s in seeds]
        f_vals = [float(seed_summaries[s]["head_to_head"]["flat_branching"][mkey]) for s in seeds]
        paired_stats[mkey] = _paired_metric_stats(
            casc_vals=c_vals,
            flat_vals=f_vals,
            seeds=seeds,
            higher_is_better=hib,
        )

    # Seed-level paired UFR stats (5 paired observations, each = mean of Top-3 elites)
    ufr_paired_stats: dict[str, dict[str, Any]] = {}
    for ukey, hib in UFR_METRICS_DIRECTION.items():
        c_vals = [
            float(seed_summaries[s]["ufr_top3_audit"]["cascading_efe"]["seed_means"][ukey])
            for s in seeds
        ]
        f_vals = [
            float(seed_summaries[s]["ufr_top3_audit"]["flat_branching"]["seed_means"][ukey])
            for s in seeds
        ]
        ufr_paired_stats[ukey] = _paired_metric_stats(
            casc_vals=c_vals,
            flat_vals=f_vals,
            seeds=seeds,
            higher_is_better=hib,
        )

    # Pooled 15-elite UFR stats (3 elites/seed x 5 seeds = 15 elites per arm)
    pooled_ufr: dict[str, dict[str, Any]] = {}
    for arm in ("flat_branching", "cascading_efe"):
        elites: list[dict[str, Any]] = []
        for s in seeds:
            elites.extend(seed_summaries[s]["ufr_top3_audit"][arm]["per_elite"])
        arm_summary: dict[str, Any] = {"num_elites": len(elites), "metrics": {}}
        for ukey in UFR_METRICS_DIRECTION.keys():
            raw_vals = np.asarray([float(e[ukey]) for e in elites], dtype=np.float64)
            vals = raw_vals[np.isfinite(raw_vals)]
            u_sd = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            arm_summary["metrics"][ukey] = {
                "mean": float(vals.mean()) if vals.size else float("nan"),
                "std": u_sd,
                "std_sample": u_sd,
                "std_ddof0": float(vals.std(ddof=0)) if vals.size else 0.0,
                "min": float(vals.min()) if vals.size else float("nan"),
                "max": float(vals.max()) if vals.size else float("nan"),
            }
        arm_summary["worst_layerize_max_abs_diff"] = max(
            (float(e["layerize_max_abs_diff"]) for e in elites), default=0.0
        )
        pooled_ufr[arm] = arm_summary

    # Cascading-only accounting stats across all 5 seeds
    cascade_only_stats: dict[str, dict[str, Any]] = {}
    for ckey in CASCADE_ONLY_KEYS:
        vals = [float(seed_summaries[s]["cascade_accounting"].get(ckey, 0.0)) for s in seeds]
        cascade_only_stats[ckey] = _summarize_array(vals, seeds)

    # Paired burst-concept wins aggregated across all bursts of all seeds
    total_paired_bursts = 0
    casc_burst_concept_wins = 0
    casc_burst_concept_deltas: list[float] = []
    for s in seeds:
        for row in seed_summaries[s].get("paired_burst_concepts", []):
            delta = row.get("delta_u_detail_eot")
            if delta is not None:
                total_paired_bursts += 1
                casc_burst_concept_deltas.append(float(delta))
                if float(delta) > 0.0:
                    casc_burst_concept_wins += 1

    # Aggregate burst #1 retention across all seeds (exact #1, improved descendant #1, or zero-gain tie preserved)
    total_bursts_all = 0
    total_pos_bursts_all = 0
    total_top1_exact = 0
    total_top1_lineage = 0
    total_top1_effective = 0
    total_pos_top1_lineage = 0
    for s in seeds:
        s_lin = seed_summaries[s].get("cascade_analysis", {}).get("niche_lineage_map", {})
        for ev in seed_summaries[s].get("burst_events", []):
            total_bursts_all += 1
            tgt = str(ev.get("target_concept", ""))
            rgid = int(ev.get("refined_genome_id", -1))
            sgid = int(ev.get("source_genome_id", -1))
            gain = float(ev.get("u_detail_eot_gain", 0.0))
            lin = s_lin.get(tgt, {})
            top_gid = int(lin.get("top_genome_id", -2))
            top_tags = list(lin.get("top_ancestry_burst_tags", []))
            is_exact = top_gid == rgid
            is_lin = is_exact or (tgt in top_tags)
            is_zero_tie = (gain <= 0.0) and (top_gid == sgid)
            if gain > 0.0:
                total_pos_bursts_all += 1
                if is_lin:
                    total_pos_top1_lineage += 1
            if is_exact:
                total_top1_exact += 1
            if is_lin:
                total_top1_lineage += 1
            if is_lin or is_zero_tie:
                total_top1_effective += 1

    budget_check = {
        "all_exact_budget_match": all(
            bool(seed_summaries[s]["matched_eval_budget"]["exact_budget_match"]) for s in seeds
        ),
        "total_evals_all_runs": int(
            sum(
                int(seed_summaries[s]["matched_eval_budget"]["flat_branching_evals"])
                + int(seed_summaries[s]["matched_eval_budget"]["cascading_efe_evals"])
                for s in seeds
            )
        ),
        "per_seed": {
            str(s): seed_summaries[s]["matched_eval_budget"] for s in seeds
        },
    }

    return {
        "budget_verification": budget_check,
        "paired_stats": paired_stats,
        "ufr_paired_stats": ufr_paired_stats,
        "ufr_pooled_elites": pooled_ufr,
        "cascade_only_stats": cascade_only_stats,
        "burst_retention_aggregate": {
            "total_bursts": total_bursts_all,
            "positive_gain_bursts": total_pos_bursts_all,
            "top1_exact_retained": total_top1_exact,
            "top1_lineage_retained": total_top1_lineage,
            "top1_effective_retained": total_top1_effective,
            "top1_effective_retention_rate": (
                float(total_top1_effective / total_bursts_all) if total_bursts_all > 0 else 0.0
            ),
            "positive_top1_lineage_retained": total_pos_top1_lineage,
            "positive_top1_retention_rate": (
                float(total_pos_top1_lineage / total_pos_bursts_all)
                if total_pos_bursts_all > 0
                else 0.0
            ),
        },
        "paired_burst_concepts_aggregate": {
            "total_compared_burst_concepts": total_paired_bursts,
            "casc_wins": casc_burst_concept_wins,
            "win_rate": (
                float(casc_burst_concept_wins / total_paired_bursts)
                if total_paired_bursts > 0
                else 0.0
            ),
            "mean_delta_u_detail_eot": (
                float(np.mean(casc_burst_concept_deltas)) if casc_burst_concept_deltas else 0.0
            ),
            "std_delta_u_detail_eot": (
                float(np.std(casc_burst_concept_deltas, ddof=1))
                if len(casc_burst_concept_deltas) > 1
                else 0.0
            ),
        },
    }


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


STAGE2_HEAD_KEYS: tuple[str, ...] = (
    "archive_max_u_detail_eot",
    "top8_by_detail_mean_u_detail_eot",
    "top16_by_detail_mean_u_detail_eot",
    "archive_max_eot_margin",
    "num_niches_raw",
    "num_niches_2v_positive",
    "eot_2v_survival_all_elites_frac",
    "niche_dino_erank",
    "niche_clip_erank",
)
# Two members of the family carry no outcome of their own: the raw niche count equals the two-view count in
# cascading and flat branching, and the two-view survival rechecks the admission rule on the same two views.
STAGE2_REPEATED_KEYS: tuple[str, ...] = ("num_niches_raw", "eot_2v_survival_all_elites_frac")
STAGE2_ARM_PAIRS: tuple[tuple[str, str], ...] = (
    ("cascading_efe", "flat_branching"),
    ("cascading_efe", "flat_matched_injection"),
    ("flat_matched_injection", "flat_branching"),
)
HELDOUT_HEAD_KEYS: tuple[str, ...] = (
    "archive_mean_heldout_margin",
    "archive_max_heldout_margin",
    "top8_by_heldout_mean_heldout_margin",
    "top8_by_detail_mean_heldout_margin",
    "top16_by_detail_mean_heldout_margin",
    "num_niches_heldout_positive",
)


def aggregate_stage2_controls(seeds: Sequence[int], seed_summaries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Paired seed-level comparisons for the stage 2 cascading controls (via :mod:`efe_picbreeder.stats`).

    Arms: ``cascading_efe``, ``flat_branching`` and, when run, ``flat_matched_injection``. Each
    comparison family (one arm pair, one metric group) gets Holm-adjusted p-values across its metrics
    (``p_holm``). ``p_holm_without_repeats`` is descriptive: the correction over the archive metrics
    without ``STAGE2_REPEATED_KEYS``.
    """
    s2 = {s: seed_summaries[s].get("stage2_controls") or {} for s in seeds}
    values: dict[str, dict[str, list[float]]] = {}

    def _put(arm: str, key: str, val: float) -> None:
        values.setdefault(arm, {}).setdefault(key, []).append(float(val))

    for s in seeds:
        for arm in ("cascading_efe", "flat_branching"):
            ue = seed_summaries[s]["uniform_eval"][arm]
            for k in STAGE2_HEAD_KEYS:
                if k in ue:
                    _put(arm, k, ue[k])
        inj = s2[s].get("flat_matched_injection")
        if inj:
            for k in STAGE2_HEAD_KEYS:
                _put("flat_matched_injection", k, inj["head"][k])
        for arm, ho in (s2[s].get("heldout_critic") or {}).items():
            for k in HELDOUT_HEAD_KEYS:
                if k in ho:
                    _put(arm, k, ho[k])

    n = len(seeds)
    complete = {arm: {k: v for k, v in kv.items() if len(v) == n} for arm, kv in values.items()}
    out: dict[str, Any] = {"seeds": [int(s) for s in seeds], "comparisons": {}}
    for a, b in STAGE2_ARM_PAIRS:
        if a not in complete or b not in complete:
            continue
        for group, keys in (("archive_metrics", STAGE2_HEAD_KEYS), ("heldout_critic", HELDOUT_HEAD_KEYS)):
            fam: dict[str, Any] = {}
            for k in keys:
                if k in complete[a] and k in complete[b]:
                    fam[k] = paired_comparison(complete[a][k], complete[b][k], higher_is_better=True)
            if not fam:
                continue
            for k, p_h in holm_adjust({k: v["p_two_sided"] for k, v in fam.items()}).items():
                fam[k]["p_holm"] = p_h
            if group == "archive_metrics":
                own = {k: v["p_two_sided"] for k, v in fam.items() if k not in STAGE2_REPEATED_KEYS}
                for k, p_h in holm_adjust(own).items():
                    fam[k]["p_holm_without_repeats"] = p_h
            out["comparisons"][f"{a}_vs_{b}__{group}"] = fam
    out["notes"] = {
        "u_detail_eot": "treatment objective: scored by the critic the bursts optimize",
        "heldout": "critic, templates, negatives and views never used by any burst",
        "p_holm_without_repeats": f"descriptive: Holm over the archive metrics without {', '.join(STAGE2_REPEATED_KEYS)}",
        "niche_eranks": "taken over one leader per niche, so they fall with the number of niches; see leader_rank_at_equal_count",
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 12C 5-Seed Matched-Budget Cascading Exaptation vs. Flat Branching Experiment"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    add_seed_preset_argument(parser)
    parser.add_argument(
        "--flat-matched-injection",
        action="store_true",
        help="Stage 2: add a flat arm that receives the cascading arm's injection events without refinement.",
    )
    parser.add_argument(
        "--heldout-critic-model",
        type=str,
        default=None,
        help="Stage 2: CLIP checkpoint for a held-out detail critic (must differ from the burst critic's).",
    )
    parser.add_argument("--heldout-critic-views", type=int, default=4)
    parser.add_argument("--heldout-critic-view-seed", type=int, default=8819)
    parser.add_argument("--seed", type=int, default=None, help="Backward-compatible single-seed flag.")
    parser.add_argument("--outer-gens", type=int, default=250)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--max-bursts", type=int, default=6)
    parser.add_argument("--burst-gens", type=int, default=40)
    parser.add_argument("--burst-pop", type=int, default=24)
    parser.add_argument("--burst-parents", type=int, default=6)
    parser.add_argument("--burst-threshold", type=float, default=0.022)
    parser.add_argument("--min-burst-gen", type=int, default=20)
    parser.add_argument("--burst-cooldown", type=int, default=20)
    parser.add_argument(
        "--archive-rank-by",
        type=str,
        choices=("u_detail_eot", "eot_margin"),
        default="u_detail_eot",
        help="Symmetric niche archive ranking metric used by BOTH flat_branching and cascading_efe.",
    )
    parser.add_argument(
        "--archive-dedup-cos",
        type=float,
        default=0.995,
        help="Symmetric intra-niche CLIP cosine deduplication threshold for BOTH arms (<=0 disables).",
    )
    parser.add_argument("--num-threads", "--threads", dest="num_threads", type=int, default=3)
    parser.add_argument("--poster-seed", type=int, default=42)
    parser.add_argument("--poster-tile-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--replot-only", action="store_true", help="Reload saved seed_summary.json files, re-aggregate stats, and re-render figures.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed seed_summary.json files without re-running finished seeds.")
    parser.add_argument("--force", action="store_true", help="Ignore cached per-seed results and re-run.")
    args = parser.parse_args()

    if args.seed_preset:
        seeds = resolve_seeds(args.seeds, args.seed_preset, DEFAULT_SEEDS)
    elif args.seeds is not None:
        seeds = [int(s) for s in args.seeds]
    elif args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = list(DEFAULT_SEEDS)
    if args.heldout_critic_model and str(args.heldout_critic_model) == CLIP_MODEL:
        raise ValueError(
            f"--heldout-critic-model must differ from the burst critic checkpoint {CLIP_MODEL!r}"
        )

    # Validate matched-evaluation-budget divisibility BEFORE running expensive evolution
    per_burst_evals = int(args.burst_gens) * int(args.burst_pop)
    if args.max_bursts > 0 and per_burst_evals % int(args.pop_size) != 0:
        raise ValueError(
            f"Budget mismatch: each burst uses burst_gens * burst_pop = {per_burst_evals} evals, "
            f"which is not divisible by pop_size={args.pop_size} for exact matched-budget flat control."
        )

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(int(args.num_threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    out_dir = _resolve_repo_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(
        f"[Phase 12C 5-Seed] Starting Matched-Budget Cascading Exaptation Benchmark\n"
        f"  seeds={seeds} | output_dir={_to_repo_rel_posix(out_dir)} | "
        f"device={device} | num_threads={args.num_threads} (torch={torch.get_num_threads()}) | "
        f"cpu_bf16=True | ViT-B/32",
        flush=True,
    )

    # Load shared MultiBackboneEncoder & CLIP text embeddings ONCE across all seeds (skip in --replot-only)
    seed_summaries: dict[int, dict[str, Any]] = {}
    trajectories: dict[int, dict[str, list[dict[str, Any]]]] = {}

    def _is_seed_cache_valid(seed_val: int) -> bool:
        p = out_dir / f"seed_{seed_val}" / "seed_summary.json"
        if not p.exists():
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return (
                int(data.get("schema_version", 0)) == SEED_SUMMARY_SCHEMA_VERSION
                and data.get("config_fingerprint") == _compute_seed_fingerprint(args, seed_val)
            )
        except Exception:
            return False

    all_cached_ready = (
        not args.force
        and not args.eval_only
        and all(_is_seed_cache_valid(s) for s in seeds)
    )

    if args.replot_only or (args.resume and all_cached_ready):
        for seed in seeds:
            seed_dir = out_dir / f"seed_{seed}"
            seed_summary_path = seed_dir / "seed_summary.json"
            if not seed_summary_path.exists():
                raise FileNotFoundError(f"--replot-only/--resume missing {seed_summary_path}")
            print(f"[Phase 12C] Reusing completed seed_{seed} from {_to_repo_rel_posix(seed_summary_path)}", flush=True)
            seed_summaries[seed] = json.loads(seed_summary_path.read_text(encoding="utf-8"))
            trajectories[seed] = {
                "cascading_efe": _load_jsonl(seed_dir / "cascading_efe" / "metrics.jsonl"),
                "flat_branching": _load_jsonl(seed_dir / "flat_branching" / "metrics.jsonl"),
            }
    else:
        encoder = MultiBackboneEncoder(
            dinov2_model_name=DINOV2_MODEL,
            clip_model_name=CLIP_MODEL,
            device=device,
            dinov2_pooling="cls",
            use_amp_bf16=True,
            cpu_bf16=True,
        )
        text_cache = CLIPTextEncoderCache(model_name=CLIP_MODEL, device=device)
        obj_text_embeds = text_cache.encode_texts(CONCRETE_CONCEPT_PROMPTS_64)
        abs_text_embeds = text_cache.encode_texts(ABSTRACT_CONTROL_PROMPTS_10)
        detail_scorer: MultiConceptDetailScorer | None = None
        if args.archive_rank_by == "u_detail_eot":
            detail_scorer = MultiConceptDetailScorer.from_clip_cache(
                concept_labels=CONCRETE_CONCEPT_LABELS_64,
                model_name=CLIP_MODEL,
                device=device,
                text_cache=text_cache,
                gamma_amb=50.0,
                brightness_reg_weight=0.15,
                min_brightness=0.08,
                min_contrast=0.05,
            )
        critics_cache: dict[str, DetailAwareEoTCritic] = {}
        heldout_critic: HeldOutDetailCritic | None = None
        if args.heldout_critic_model:
            heldout_critic = HeldOutDetailCritic.from_clip(
                str(args.heldout_critic_model),
                device=device,
                num_views=int(args.heldout_critic_views),
                view_seed=int(args.heldout_critic_view_seed),
            )

        for seed in seeds:
            s_res, s_traj = run_single_seed(
                seed=seed,
                args=args,
                out_dir=out_dir,
                device=device,
                encoder=encoder,
                text_cache=text_cache,
                obj_text_embeds=obj_text_embeds,
                abs_text_embeds=abs_text_embeds,
                critics_cache=critics_cache,
                detail_scorer=detail_scorer,
                heldout_critic=heldout_critic,
            )
            seed_summaries[seed] = s_res
            trajectories[seed] = s_traj

    for seed in seeds:
        add_matched_late_revisits(seed_summaries[seed], trajectories[seed])

    # Aggregate 5-seed statistics from raw floats
    print("\n[Phase 12C 5-Seed] Aggregating paired statistics & 15-elite UFR summaries...", flush=True)
    agg = aggregate_5seed_results(seeds=seeds, seed_summaries=seed_summaries)

    # Render Publication Figures (Seed 42 512px Poster + 5-Seed Lineage & Paired Summary)
    poster_seed = args.poster_seed if args.poster_seed in seed_summaries else seeds[0]
    p_sum = seed_summaries[poster_seed]
    p_flat_ckpt = _resolve_repo_path(p_sum["artifacts"]["flat_ckpt"])
    p_casc_ckpt = _resolve_repo_path(p_sum["artifacts"]["cascading_ckpt"])
    p_flat_arch, _, _ = _load_archive_from_ckpt(p_flat_ckpt)
    p_casc_arch, _, _ = _load_archive_from_ckpt(p_casc_ckpt)

    eval_renderer = CPPNRenderer(CPPNConfig(render_size=112, color_mode="hsv"), device=device)
    poster_path = out_dir / "cascading_vs_flat_512.png"
    lineage_path = out_dir / "cascading_lineage_graph.png"

    print(
        f"[Phase 12C 5-Seed] Rendering publication visuals "
        f"(poster seed={poster_seed} @ {args.poster_tile_size}px)...",
        flush=True,
    )
    render_cascading_vs_flat_poster(
        flat_archive=p_flat_arch,
        casc_archive=p_casc_arch,
        flat_top8=p_sum["uniform_eval"]["flat_branching"]["top8_by_detail"],
        casc_top8=p_sum["uniform_eval"]["cascading_efe"]["top8_by_detail"],
        flat_eval=p_sum["uniform_eval"]["flat_branching"],
        casc_eval=p_sum["uniform_eval"]["cascading_efe"],
        agg_paired=agg["paired_stats"],
        renderer=eval_renderer,
        save_path=poster_path,
        seed_label=poster_seed,
        tile_size=int(args.poster_tile_size),
        num_seeds=len(seeds),
        total_evals=int(p_sum["matched_eval_budget"]["cascading_efe_evals"]),
        outer_gens=int(p_sum["matched_eval_budget"]["cascading_efe_outer_gens"]),
        flat_gens=int(p_sum["matched_eval_budget"]["flat_branching_outer_gens"]),
        num_bursts=int(p_sum["matched_eval_budget"]["cascading_efe_num_bursts"]),
    )

    render_cascading_lineage_graph_5seed(
        seed42_summary=p_sum,
        seed_summaries=seed_summaries,
        trajectories=trajectories,
        paired_stats=agg["paired_stats"],
        cascade_only_stats=agg["cascade_only_stats"],
        seeds=seeds,
        save_path=lineage_path,
        pop_size=int(args.pop_size),
    )

    # Save summary.csv and summary.json (strictly repo-relative POSIX paths!)
    csv_path = out_dir / "summary.csv"
    _write_summary_csv(
        csv_path=csv_path,
        seeds=seeds,
        paired_stats=agg["paired_stats"],
        ufr_paired_stats=agg["ufr_paired_stats"],
        cascade_only_stats=agg["cascade_only_stats"],
    )

    total_wall = float(time.perf_counter() - t_all)
    cum_seed_wall = float(sum(float(seed_summaries[s].get("seed_wall_time_s", 0.0)) for s in seeds))
    cum_evo_wall = float(
        sum(
            float(seed_summaries[s]["head_to_head"]["flat_branching"]["wall_time_s"])
            + float(seed_summaries[s]["head_to_head"]["cascading_efe"]["wall_time_s"])
            for s in seeds
        )
    )
    combined_summary: dict[str, Any] = {
        "experiment": "phase12c_cascading_exaptation_5seed",
        "schema_version": SEED_SUMMARY_SCHEMA_VERSION,
        "seeds": [int(s) for s in seeds],
        "num_seeds": int(len(seeds)),
        "clip_model": CLIP_MODEL,
        "dinov2_model": DINOV2_MODEL,
        "render_size": 112,
        "color_mode": "hsv",
        "cpu_bf16": True,
        "torch_num_threads": int(args.num_threads),
        "protocol": {
            "outer_gens": int(args.outer_gens),
            "pop_size": int(args.pop_size),
            "num_parents": int(args.num_parents),
            "max_bursts": int(args.max_bursts),
            "burst_gens": int(args.burst_gens),
            "burst_pop": int(args.burst_pop),
            "burst_parents": int(args.burst_parents),
            "burst_threshold": float(args.burst_threshold),
            "min_burst_gen": int(args.min_burst_gen),
            "burst_cooldown": int(args.burst_cooldown),
            "archive_rank_by": str(args.archive_rank_by),
            "archive_dedup_cos": (
                float(args.archive_dedup_cos)
                if args.archive_dedup_cos is not None and float(args.archive_dedup_cos) > 0.0
                else None
            ),
        },
        "total_wall_time_s": cum_seed_wall,
        "cumulative_seed_wall_time_s": cum_seed_wall,
        "cumulative_evo_wall_time_s": cum_evo_wall,
        "last_invocation_wall_time_s": total_wall,
        "budget_verification": agg["budget_verification"],
        "paired_stats": agg["paired_stats"],
        "ufr_paired_stats": agg["ufr_paired_stats"],
        "ufr_pooled_elites": agg["ufr_pooled_elites"],
        "cascade_only_stats": agg["cascade_only_stats"],
        "burst_retention_aggregate": agg["burst_retention_aggregate"],
        "paired_burst_concepts_aggregate": agg["paired_burst_concepts_aggregate"],
        "per_seed": {
            str(s): {
                "seed": int(s),
                "matched_eval_budget": seed_summaries[s]["matched_eval_budget"],
                "head_to_head": seed_summaries[s]["head_to_head"],
                "cascade_accounting": seed_summaries[s]["cascade_accounting"],
                "burst_events": seed_summaries[s]["burst_events"],
                "paired_burst_concepts": seed_summaries[s]["paired_burst_concepts"],
                "top8_by_detail": {
                    "flat_branching": seed_summaries[s]["uniform_eval"]["flat_branching"]["top8_by_detail"],
                    "cascading_efe": seed_summaries[s]["uniform_eval"]["cascading_efe"]["top8_by_detail"],
                },
                "ufr_top3_seed_means": {
                    "flat_branching": seed_summaries[s]["ufr_top3_audit"]["flat_branching"]["seed_means"],
                    "cascading_efe": seed_summaries[s]["ufr_top3_audit"]["cascading_efe"]["seed_means"],
                },
                "ufr_top3_per_elite": {
                    "flat_branching": seed_summaries[s]["ufr_top3_audit"]["flat_branching"]["per_elite"],
                    "cascading_efe": seed_summaries[s]["ufr_top3_audit"]["cascading_efe"]["per_elite"],
                },
                "seed_summary_path": _to_repo_rel_posix(out_dir / f"seed_{s}" / "seed_summary.json"),
            }
            for s in seeds
        },
        "artifacts": {
            "output_dir": _to_repo_rel_posix(out_dir),
            "summary_json": _to_repo_rel_posix(out_dir / "summary.json"),
            "summary_csv": _to_repo_rel_posix(csv_path),
            "poster": _to_repo_rel_posix(poster_path),
            "lineage_graph": _to_repo_rel_posix(lineage_path),
        },
    }

    combined_summary["leader_rank_at_equal_count"] = leader_ranks_of_runs(out_dir, seeds, seed_summaries)
    has_stage2 = any(seed_summaries[s].get("stage2_controls") for s in seeds)
    if has_stage2:
        combined_summary["stage2_controls"] = aggregate_stage2_controls(seeds, seed_summaries)

    summary_out = out_dir / "summary.json"
    summary_out.write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")

    if has_stage2:
        stage2_path = out_dir / "stage2_controls_summary.json"
        stage2_path.write_text(
            json.dumps({**combined_summary["stage2_controls"], "leader_rank_at_equal_count": combined_summary["leader_rank_at_equal_count"]}, indent=2),
            encoding="utf-8",
        )
        write_provenance(
            stage2_path,
            build_provenance(
                {"seed_fingerprints": {str(s): _compute_seed_fingerprint(args, s) for s in seeds}},
                repo_root=REPO_ROOT,
            ),
        )
        print(f"  Saved: {_to_repo_rel_posix(stage2_path)}")

    # Crisp final scoreboard (sample ddof=1 SD when n_seeds > 1)
    ps = agg["paired_stats"]
    cs = agg["cascade_only_stats"]
    br = agg["burst_retention_aggregate"]
    sd_k = "std_sample" if len(seeds) > 1 else "std"
    print("\n" + "=" * 86)
    print(f"PHASE 12C {len(seeds)}-SEED MATCHED-BUDGET HEAD-TO-HEAD SUMMARY (ddof={'1' if len(seeds) > 1 else '0'})")
    print("=" * 86)
    for mkey, label in (
        ("archive_max_u_detail_eot", "Max u_detail_eot"),
        ("top8_by_detail_mean_u_detail_eot", "Top-8 Mean u_detail_eot"),
        ("top16_by_detail_mean_u_detail_eot", "Top-16 Mean u_detail_eot"),
        ("archive_max_eot_margin", "Archive Max Broad EoT"),
        ("num_niches_2v_positive", "2v-Positive Niches"),
        ("eot_2v_survival_all_elites_frac", "2v EoT Survival (All)"),
        ("subpixel_drop_all_elites_mean", "Subpixel Drop (All)"),
        ("matched_3000_dino_erank", "Matched DINOv2 eRank"),
        ("matched_3000_clip_erank", "Matched CLIP eRank"),
        ("mean_late_revisit_rate", "Late Revisit (whole run)"),
        ("matched_late_revisit_rate", "Late Revisit (same gens)"),
    ):
        st = ps[mkey]
        fm, fsd = st["flat_branching"]["mean"], st["flat_branching"][sd_k]
        cm, csd = st["cascading_efe"]["mean"], st["cascading_efe"][sd_k]
        pct = f"{st['pct_delta']:+.1f}%" if st["pct_delta"] is not None else "n/a"
        print(
            f"  {label:25s}: Casc {cm:+.4f}±{csd:.4f} vs Flat {fm:+.4f}±{fsd:.4f} "
            f"| {pct:>7s} | wins={st['win_str']} | p={st['sign_flip_p_value']:.4f}"
        )
    print("-" * 86)
    print(
        f"  Bursts Triggered={cs['burst_triggered_count']['mean']:.2f}±{cs['burst_triggered_count'][sd_k]:.2f} | "
        f"Burst #1 Retained={br['top1_effective_retained']}/{br['total_bursts']} ({br['top1_effective_retention_rate']*100:.1f}%) | "
        f"Outer Cascades (All-Time)={cs['outer_cross_concept_cascades']['mean']:.1f}±{cs['outer_cross_concept_cascades'][sd_k]:.1f} | "
        f"Final #1 Outer={cs['final_top_outer_cross_concept_cascades']['mean']:.1f}±{cs['final_top_outer_cross_concept_cascades'][sd_k]:.1f} | "
        f"In-Burst Shifts={cs['in_burst_concept_shifts']['mean']:.2f}±{cs['in_burst_concept_shifts'][sd_k]:.2f} | "
        f"Chains={cs['burst_to_burst_chains']['mean']:.1f}±{cs['burst_to_burst_chains'][sd_k]:.1f}"
    )
    print(f"  Exact Budget Match All Seeds: {agg['budget_verification']['all_exact_budget_match']}")
    print(f"  Saved: {_to_repo_rel_posix(summary_out)}")
    print(f"  Saved: {_to_repo_rel_posix(csv_path)}")
    print(f"  Saved: {_to_repo_rel_posix(poster_path)}")
    print(f"  Saved: {_to_repo_rel_posix(lineage_path)}")
    print(f"  Total elapsed: {total_wall:.1f}s ({total_wall / 60.0:.1f} min)")


if __name__ == "__main__":
    main()

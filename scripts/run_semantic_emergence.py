"""Phase 9: Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER Experiment.

Supports both the original single-seed workflow (``--seed 42``) and the
multi-seed 5-seed statistical protocol (``--seeds 42 137 256 512 1024``):

  1. Optional Stage 1: Audits pre-existing Pure-Epistemic EFE archives on disk
     with frozen ``openai/clip-vit-base-patch32`` against 24 concrete object
     prompts vs. 6 abstract control prompts (skippable via ``--skip-stage1``).
  2. Stage 2: Runs the controlled 3-regime 100-generation live experiment
     (``pop_size=48, M=12, render_size=112, HSV, cpu_bf16=True, jitter_views=1``)
     across all requested seeds:
       - R1 (``pure_epistemic``): Pure Epistemic EFE (``lambda_prag = 0``, DINOv2 RFF-BLR)
       - R2 (``broad_semantic_efe``): Broad Goal-Free Semantic EFE (``lambda_prag = 1.0,
         tau = 20.0``, DINOv2 BALD + target-free 24-object vs. 6-abstract CLIP log-sum-exp)
       - R3 (``fixed_goal_skull``): Fixed-Goal Objective Search ("Seek a Skull",
         ``lambda_epistemic = 0``, CLIP cosine similarity to "a drawing of a skull")
  3. Stage 3: Runs Kumar-exact Phase 8 ``LayerizedCPPN`` internal UFR vs. FER
     audits (NEAT complexity, Novel Latent Maps ``|rho|<=0.98``, PCA Hidden Symmetry
     Energy, Layer-Column Sweep Straightness & Mid-Sweep Spatial Jitter) plus
     direct sub-pixel spatial-jitter / shift-drop audits on every seed & regime.
  4. Stage 4: Computes exact paired multi-seed statistics from raw floats
     (``mean ± std``, exact paired win counts ``k/N``, exact two-sided sign-flip
     permutation p-value across ``2^N`` flips, and paired Student-t 95% interval
     on the mean difference), exports ``summary.json`` and ``summary.csv`` with strictly
     repo-relative POSIX paths, and renders publication-ready figures:
       - ``three_regimes_gallery.png``
       - ``ufr_vs_goal_comparison.png``
"""

from __future__ import annotations

import os
import sys


def _preparse_num_threads(argv: list[str]) -> int | None:
    """Parse ``--num-threads`` / ``--threads`` before importing NumPy/PyTorch."""
    for idx, tok in enumerate(argv):
        if tok in ("--num-threads", "--threads") and idx + 1 < len(argv):
            try:
                val = int(argv[idx + 1])
                return val if val > 0 else None
            except ValueError:
                return None
        if tok.startswith("--num-threads=") or tok.startswith("--threads="):
            try:
                val = int(tok.split("=", 1)[1])
                return val if val > 0 else None
            except ValueError:
                return None
    return None


_EARLY_THREADS = _preparse_num_threads(sys.argv[1:])
if _EARLY_THREADS is not None:
    for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env_key] = str(_EARLY_THREADS)

import argparse
import csv
import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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
)
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.gallery import load_run_genomes
from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
from efe_picbreeder.provenance import json_sha256
from efe_picbreeder.seeds import add_seed_preset_argument, load_seed_presets
from efe_picbreeder.stats import paired_t_interval, sign_flip_pvalues
from efe_picbreeder.diagnostics.metrics import (
    effective_rank,
    koleo_entropy,
    late_revisit_rate_single_space,
    mean_pairwise_cosine_distance,
    repeated_rows,
)
from efe_picbreeder.diagnostics.semantic_emergence import (
    ABSTRACT_PROMPTS,
    OBJECT_PROMPTS,
    OBJECT_SHORT_LABELS,
    SKULL_PROMPT,
    BroadSemanticEfeObserver,
    CLIPSemanticScorer,
    FixedGoalClipObserver,
    GenomeUFRAudit,
    SemanticScoreBatch,
    audit_genome_kumar_ufr,
    summarize_ufr_audits,
)
from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
from efe_picbreeder.encoder.multi import MultiBackboneEncoder
from efe_picbreeder.engine.runner import EvolutionRunner, make_trivial_stimuli
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG, CloneBarredObserver
from efe_picbreeder.observer.rff_blr import RffBlrObserver

REGIME_ORDER: tuple[str, ...] = (
    "pure_epistemic",
    "broad_semantic_efe",
    "fixed_goal_skull",
)

REGIME_COLORS: dict[str, str] = {
    "pure_epistemic": "#1b9e77",
    "broad_semantic_efe": "#2b6cb0",
    "fixed_goal_skull": "#c0392b",
}

REGIME_SHORT_NAMES: dict[str, str] = {
    "pure_epistemic": "R1: Pure Epistemic\nEFE (λ=0)",
    "broad_semantic_efe": "R2: Broad Goal-Free\nSemantic EFE",
    "fixed_goal_skull": 'R3: Fixed-Goal\n"Seek Skull"',
}

REGIME_LINE_NAMES: dict[str, str] = {
    "pure_epistemic": "R1: Pure Epistemic EFE (λ=0)",
    "broad_semantic_efe": "R2: Broad Goal-Free Semantic EFE (λ=1)",
    "fixed_goal_skull": 'R3: Fixed-Goal "Seek a Skull"',
}


def _repo_rel_posix(path: Path) -> str:
    """Convert ``path`` to a strictly repo-relative POSIX string when inside ``ROOT``."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def tensor_to_uint8(img_chw: torch.Tensor) -> np.ndarray:
    arr = img_chw.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _cppn_cfg_from_dict(cfg_dict: dict[str, Any]) -> CPPNConfig:
    raw = cfg_dict.get("cppn", {}) if isinstance(cfg_dict, dict) else {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    return CPPNConfig(**{k: v for k, v in raw.items() if k in valid})


def _select_diverse_indices(
    ranked_indices: Sequence[int],
    embeddings: torch.Tensor,
    k: int,
    max_cos: float = 0.92,
) -> list[int]:
    """Greedily pick up to ``k`` top-ranked indices avoiding near-duplicate CLIP embeddings."""
    if not ranked_indices or k <= 0:
        return []
    z = F.normalize(embeddings.detach().float().cpu(), p=2, dim=-1, eps=1e-12)
    selected: list[int] = []
    for idx in ranked_indices:
        if len(selected) >= k:
            break
        if selected:
            sims = z[selected] @ z[idx]
            if float(sims.max().item()) >= max_cos:
                continue
        selected.append(int(idx))
    if len(selected) < k:
        seen = set(selected)
        for idx in ranked_indices:
            if len(selected) >= k:
                break
            if int(idx) not in seen:
                selected.append(int(idx))
                seen.add(int(idx))
    return selected


# ---------------------------------------------------------------------------
# Stage 1: Audit Existing Pure-Epistemic EFE Archives on Disk (Optional)
# ---------------------------------------------------------------------------


@dataclass
class ArchivedCandidate:
    source: str
    gen: int
    genome_id: int
    genome: Genome
    cppn_cfg: CPPNConfig
    bald_score: float


def _load_checkpoint_population(
    ckpt_path: Path,
    source_label: str,
) -> list[ArchivedCandidate]:
    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    gen = int(ckpt.get("generation", -1))
    cppn_cfg = _cppn_cfg_from_dict(ckpt.get("config", {}))
    pop: list[Genome] = ckpt.get("population", [])
    out: list[ArchivedCandidate] = []
    for g in pop:
        out.append(
            ArchivedCandidate(
                source=source_label,
                gen=gen,
                genome_id=int(g.genome_id),
                genome=g,
                cppn_cfg=cppn_cfg,
                bald_score=0.0,
            )
        )
    return out


def audit_existing_pure_efe_archives(
    clip_scorer: CLIPSemanticScorer,
    device: torch.device,
    render_size: int = 112,
    out_dir: Path = ROOT / "outputs" / "paper1" / "semantic_emergence",
) -> dict[str, Any]:
    """Audit all existing Pure-Epistemic EFE checkpoints and winner archives with CLIP."""
    print("[Stage 1] Auditing existing Pure-Epistemic EFE archives with frozen CLIP...", flush=True)
    t0 = time.perf_counter()

    archive_specs: list[tuple[str, str, Path]] = [
        ("hero_winner_archive_200g", "winner_archive", ROOT / "outputs" / "paper1" / "hero_run"),
        ("hero_ckpt_gen0049", "checkpoint", ROOT / "outputs" / "paper1" / "hero_run" / "checkpoints" / "gen_0049.pt"),
        ("hero_ckpt_gen0099", "checkpoint", ROOT / "outputs" / "paper1" / "hero_run" / "checkpoints" / "gen_0099.pt"),
        ("hero_ckpt_gen0149", "checkpoint", ROOT / "outputs" / "paper1" / "hero_run" / "checkpoints" / "gen_0149.pt"),
        ("hero_ckpt_gen0199", "checkpoint", ROOT / "outputs" / "paper1" / "hero_run" / "checkpoints" / "gen_0199.pt"),
        (
            "phase4_rgb_rff_seed42_gen0099",
            "checkpoint",
            ROOT / "outputs" / "paper1" / "ablations" / "runs" / "full_rff_blr_seed42" / "checkpoints" / "gen_0099.pt",
        ),
        (
            "hsv_rff_seed137_gen0149",
            "checkpoint",
            ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed137" / "checkpoints" / "gen_0149.pt",
        ),
        (
            "hsv_rff_seed256_gen0149",
            "checkpoint",
            ROOT / "outputs" / "paper1" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed256" / "checkpoints" / "gen_0149.pt",
        ),
    ]

    per_source_summaries: dict[str, Any] = {}
    all_candidates: list[ArchivedCandidate] = []
    all_clip_embs: list[torch.Tensor] = []

    renderer_cache: dict[tuple[str, str, float], CPPNRenderer] = {}

    def _get_renderer(cfg: CPPNConfig) -> CPPNRenderer:
        key = (cfg.color_mode, cfg.activation_preset, float(cfg.radial_scale))
        if key not in renderer_cache:
            cfg_copy = dataclasses.replace(cfg, render_size=render_size)
            renderer_cache[key] = CPPNRenderer(cfg_copy, device=device)
        return renderer_cache[key]

    for label, kind, path in archive_specs:
        if not path.exists():
            print(f"  [skip] Missing {_repo_rel_posix(path)}", flush=True)
            continue
        cands: list[ArchivedCandidate] = []
        if kind == "winner_archive":
            cppn_cfg, records, _ = load_run_genomes(path)
            for rec in records:
                cands.append(
                    ArchivedCandidate(
                        source=label,
                        gen=rec.gen,
                        genome_id=rec.genome_id,
                        genome=rec.genome,
                        cppn_cfg=cppn_cfg,
                        bald_score=rec.bald_score,
                    )
                )
        else:
            cands = _load_checkpoint_population(path, label)

        if not cands:
            continue

        renderer = _get_renderer(cands[0].cppn_cfg)
        embs_chunks: list[torch.Tensor] = []
        batch_sz = 64
        for start in range(0, len(cands), batch_sz):
            chunk_g = [c.genome for c in cands[start : start + batch_sz]]
            imgs = renderer.render_batch(chunk_g, render_size=render_size)
            embs_chunks.append(clip_scorer.encode(imgs).detach().cpu())
        z_clip = torch.cat(embs_chunks, dim=0)
        sem = clip_scorer.score_embeddings(z_clip)
        summary = sem.summarize()
        summary["clip_effective_rank"] = effective_rank(z_clip)
        summary["color_mode"] = cands[0].cppn_cfg.color_mode

        best_m_idx = int(sem.objectness_margin.argmax().item())
        best_s_idx = int(sem.skull_sim.argmax().item())
        summary["best_margin_item"] = {
            "gen": cands[best_m_idx].gen,
            "genome_id": cands[best_m_idx].genome_id,
            "margin": float(sem.objectness_margin[best_m_idx].item()),
            "best_obj": sem.best_obj_short_labels[best_m_idx],
            "max_obj_sim": float(sem.max_obj_sim[best_m_idx].item()),
            "best_abs": sem.best_abs_prompts[best_m_idx],
            "max_abs_sim": float(sem.max_abs_sim[best_m_idx].item()),
            "skull_sim": float(sem.skull_sim[best_m_idx].item()),
            "num_nodes": cands[best_m_idx].genome.num_nodes,
            "num_conns": cands[best_m_idx].genome.num_enabled_conns,
        }
        summary["best_skull_item"] = {
            "gen": cands[best_s_idx].gen,
            "genome_id": cands[best_s_idx].genome_id,
            "skull_sim": float(sem.skull_sim[best_s_idx].item()),
            "margin": float(sem.objectness_margin[best_s_idx].item()),
            "best_obj": sem.best_obj_short_labels[best_s_idx],
            "num_nodes": cands[best_s_idx].genome.num_nodes,
            "num_conns": cands[best_s_idx].genome.num_enabled_conns,
        }
        per_source_summaries[label] = summary

        print(
            f"  {label:32s} | N={len(cands):4d} | mean_margin={summary['mean_margin']:+.4f} "
            f"max_margin={summary['max_margin']:+.4f} | pos={summary['positive_margin_frac']*100:5.1f}% | "
            f"max_skull={summary['max_skull_sim']:.4f} | top_match={summary['best_margin_item']['best_obj']}",
            flush=True,
        )

        all_candidates.extend(cands)
        all_clip_embs.append(z_clip)

    if not all_clip_embs:
        elapsed = time.perf_counter() - t0
        print(
            "  [Stage 1] No local pure-epistemic archives found under outputs/; "
            "skipping archive audit cleanly (fresh-clone mode).",
            flush=True,
        )
        return {
            "wall_time_s": float(elapsed),
            "status": "skipped_no_local_archives",
            "pooled_summary": None,
            "per_source": per_source_summaries,
            "top_margin_gallery": [],
            "top_skull_gallery": [],
        }

    pooled_z = torch.cat(all_clip_embs, dim=0)
    pooled_sem = clip_scorer.score_embeddings(pooled_z)
    pooled_summary = pooled_sem.summarize()
    pooled_summary["clip_effective_rank"] = effective_rank(pooled_z)

    margin_order = torch.argsort(pooled_sem.objectness_margin, descending=True).tolist()
    top_margin_idxs = _select_diverse_indices(margin_order, pooled_z, k=8, max_cos=0.92)

    skull_order = torch.argsort(pooled_sem.skull_sim, descending=True).tolist()
    top_skull_idxs = _select_diverse_indices(skull_order, pooled_z, k=4, max_cos=0.92)

    save_current_efe_audit_figure(
        candidates=all_candidates,
        sem=pooled_sem,
        top_margin_idxs=top_margin_idxs,
        top_skull_idxs=top_skull_idxs,
        pooled_summary=pooled_summary,
        hero_summary=per_source_summaries.get("hero_winner_archive_200g", pooled_summary),
        device=device,
        save_path=out_dir / "current_efe_semantic_audit.png",
    )

    def _describe(idx: int) -> dict[str, Any]:
        c = all_candidates[idx]
        return {
            "source": c.source,
            "gen": c.gen,
            "genome_id": c.genome_id,
            "color_mode": c.cppn_cfg.color_mode,
            "num_nodes": c.genome.num_nodes,
            "num_conns": c.genome.num_enabled_conns,
            "best_obj": pooled_sem.best_obj_short_labels[idx],
            "best_obj_prompt": pooled_sem.best_obj_prompts[idx],
            "max_obj_sim": float(pooled_sem.max_obj_sim[idx].item()),
            "best_abs_prompt": pooled_sem.best_abs_prompts[idx],
            "max_abs_sim": float(pooled_sem.max_abs_sim[idx].item()),
            "objectness_margin": float(pooled_sem.objectness_margin[idx].item()),
            "skull_sim": float(pooled_sem.skull_sim[idx].item()),
        }

    elapsed = time.perf_counter() - t0
    print(f"[Stage 1] Pure-Epistemic Archive Audit finished in {elapsed:.1f}s.", flush=True)
    return {
        "wall_time_s": float(elapsed),
        "pooled_summary": pooled_summary,
        "per_source": per_source_summaries,
        "top_margin_gallery": [_describe(i) for i in top_margin_idxs],
        "top_skull_gallery": [_describe(i) for i in top_skull_idxs],
    }


def save_current_efe_audit_figure(
    candidates: list[ArchivedCandidate],
    sem: SemanticScoreBatch,
    top_margin_idxs: list[int],
    top_skull_idxs: list[int],
    pooled_summary: dict[str, Any],
    hero_summary: dict[str, Any],
    device: torch.device,
    save_path: Path,
    render_size: int = 256,
) -> None:
    """Render 3x4 visual audit grid of current Pure-Epistemic EFE archives (256x256)."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 13.6), dpi=150)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "Current Pure-Epistemic EFE Archive Audit (Frozen CLIP ViT-B/32: 24 Concrete Objects vs. 6 Abstract Controls)\n"
        f"Hero 200-Gen Archive (N={hero_summary['count']}): Mean Margin = {hero_summary['mean_margin']:+.4f}, "
        f"Positive Margin = {hero_summary['positive_margin_frac']*100:.1f}%, "
        f"Max Skull Cos = {hero_summary['max_skull_sim']:.3f}  |  "
        f"All Pooled Archives (N={pooled_summary['count']}): Max Margin = {pooled_summary['max_margin']:+.4f}",
        fontsize=12.0,
        fontweight="bold",
        color="#111111",
        y=0.975,
    )

    renderer_cache: dict[tuple[str, str, float], CPPNRenderer] = {}

    def _render_hi(cand: ArchivedCandidate) -> np.ndarray:
        key = (cand.cppn_cfg.color_mode, cand.cppn_cfg.activation_preset, float(cand.cppn_cfg.radial_scale))
        if key not in renderer_cache:
            cfg_hi = dataclasses.replace(cand.cppn_cfg, render_size=render_size)
            renderer_cache[key] = CPPNRenderer(cfg_hi, device=device)
        img = renderer_cache[key].render_batch([cand.genome], render_size=render_size)[0]
        return tensor_to_uint8(img)

    row_groups = [
        (0, top_margin_idxs[:4], "Top Objectness Margin #1–4", "#1b9e77"),
        (1, top_margin_idxs[4:8], "Top Objectness Margin #5–8", "#1b9e77"),
        (2, top_skull_idxs[:4], 'Top "a drawing of a skull" Match #1–4', "#c0392b"),
    ]

    for r_idx, idxs, row_tag, accent in row_groups:
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            if c_idx >= len(idxs):
                ax.axis("off")
                continue
            idx = idxs[c_idx]
            cand = candidates[idx]
            rgb = _render_hi(cand)
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(2.0)

            src_short = (
                cand.source.replace("hero_winner_archive_200g", "Hero200")
                .replace("hero_ckpt_", "Hero:")
                .replace("phase4_rgb_rff_seed42_", "Ph4RGB:")
                .replace("hsv_rff_", "HSV-")
            )
            margin_v = float(sem.objectness_margin[idx].item())
            obj_lbl = sem.best_obj_short_labels[idx]
            obj_sim = float(sem.max_obj_sim[idx].item())
            skull_v = float(sem.skull_sim[idx].item())
            rank_num = (r_idx * 4 + c_idx + 1) if r_idx < 2 else (c_idx + 1)
            prefix = f"#{rank_num}" if r_idx < 2 else f"Skull #{rank_num}"
            ax.set_title(
                f"{prefix}: \"{obj_lbl}\" ({obj_sim:.3f}) | Margin {margin_v:+.3f}\n"
                f"Skull={skull_v:.3f} | {src_short} g{cand.gen} | {cand.genome.num_nodes}N/{cand.genome.num_enabled_conns}E",
                fontsize=8.6,
                fontweight="bold",
                color="#111111",
                pad=5,
            )
            if c_idx == 0:
                ax.set_ylabel(
                    row_tag,
                    fontsize=9.5,
                    fontweight="bold",
                    color=accent,
                    labelpad=8,
                )

    fig.text(
        0.5,
        0.012,
        "Objectness Margin = max_k cos(z_clip, t_obj_k) - max_a cos(z_clip, t_abs_a).  "
        "Deduplicated greedily at CLIP cosine < 0.92 across Hero 200-gen archive + checkpoints + Phase 4 RGB + HSV seeds 137/256.",
        ha="center",
        fontsize=8.8,
        color="#444444",
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.042, wspace=0.10, hspace=0.28)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage 2: Controlled 3-Regime Live Evolution Experiment
# ---------------------------------------------------------------------------


def build_base_config(
    exp_name: str,
    out_dir: Path,
    seed: int = 42,
    pop_size: int = 48,
    num_parents: int = 12,
    generations: int = 100,
    render_size: int = 112,
    jitter_views: int = 1,
    device: str = "auto",
) -> ExperimentConfig:
    """Shared controlled configuration across all 3 regimes (repo-relative output_dir)."""
    return ExperimentConfig(
        evolution=EvolutionConfig(
            pop_size=pop_size,
            generations=generations,
            seed=seed,
            device=str(device),
        ),
        cppn=CPPNConfig(
            render_size=render_size,
            color_mode="hsv",
            init_hidden_nodes=2,
        ),
        neat=NEATConfig(),
        selection=SelectionConfig(
            mode="boltzmann",
            num_parents=num_parents,
            beta=2.0,
            adaptive_beta=False,
        ),
        encoder=EncoderConfig(
            backend="dinov2",
            model_name="facebook/dinov2-small",
            dinov2_pool="cls",
            use_amp_bf16=True,
            cpu_bf16=True,
            alpha_jit=2.0,
            jitter_views=jitter_views,
            jitter_max_shift_px=1.0,
        ),
        observer=ObserverConfig(
            kind="rff_blr",
            rff_dim=1024,
            rff_lengthscales=[0.4, 0.8, 1.4],
            prior_precision=1.0,
            cholesky_refresh_interval=50,
            preseed_trivial=True,
            sigma0_sq=0.05,
        ),
        diagnostics=DiagnosticsConfig(
            output_dir=_repo_rel_posix(out_dir / "runs"),
            exp_name=exp_name,
            grid_interval=50,
            checkpoint_interval=100,
            revisit_min_gen_gap=20,
            revisit_cos_threshold=0.95,
        ),
    )


@dataclass
class RegimeRunOutput:
    key: str
    title: str
    run_dir: Path
    wall_time_s: float
    gen_curves: list[dict[str, Any]]
    winner_genomes: list[Genome]
    winner_gens: list[int]
    winner_scores: list[float]
    winner_dino_embs: torch.Tensor
    winner_clip_embs: torch.Tensor
    winner_sem: SemanticScoreBatch
    final_population: list[Genome]
    final_winner_indices: list[int]
    final_scores: torch.Tensor
    final_sem: SemanticScoreBatch
    summary: dict[str, Any]


def run_single_regime(
    regime_key: str,
    title: str,
    cfg: ExperimentConfig,
    encoder: Any,
    observer: Any,
    dinov2_encoder: DINOv2Encoder,
    clip_scorer: CLIPSemanticScorer,
    out_dir: Path,
    preseed_broad: bool = False,
    bar_elite_copies: bool = False,
) -> RegimeRunOutput:
    """Execute one evolutionary regime and capture full semantic + embedding telemetry.

    With ``bar_elite_copies`` NEAT's unmutated elite copies stay in the population but are neither scored
    nor selectable (:class:`CloneBarredObserver`), in every regime alike.
    """
    print(f"\n[Stage 2 | seed={cfg.evolution.seed}] Running {title} ({regime_key})...", flush=True)
    run_dir = out_dir / "runs" / f"{regime_key}_seed{cfg.evolution.seed}"

    barred = CloneBarredObserver(observer) if bar_elite_copies else None
    runner = EvolutionRunner(
        cfg=cfg,
        encoder=encoder,
        observer=observer if barred is None else barred,
        run_dir=run_dir,
    )
    if barred is not None:
        barred.bind(lambda: runner.population)
    # Post-Wave 2/3 EvolutionRunner already pre-seeds any observer with `.preseed()`
    # once using `encoder.dinov2`. Only fall back here if not yet pre-seeded.
    if (
        preseed_broad
        and isinstance(observer, BroadSemanticEfeObserver)
        and observer.rff_observer.num_observations == 0
    ):
        trivial_imgs = make_trivial_stimuli(
            render_size=cfg.cppn.render_size,
            device=runner.device,
            seed=cfg.evolution.seed,
        )
        trivial_batch = runner._encode_images(trivial_imgs)
        observer.preseed(trivial_batch)

    gen_curves: list[dict[str, Any]] = []
    winner_genomes: list[Genome] = []
    winner_gens: list[int] = []
    winner_scores: list[float] = []
    winner_dino_list: list[torch.Tensor] = []
    winner_clip_list: list[torch.Tensor] = []
    seen_concepts_all: set[str] = set()
    seen_concepts_pos: set[str] = set()

    final_state: dict[str, Any] = {}
    elite_copy_winners = 0

    @torch.no_grad()
    def _on_gen_end(
        *,
        gen: int,
        population: list[Genome],
        winner_idx: list[int],
        scores: Any,
        images: torch.Tensor,
        record: dict[str, Any],
    ) -> None:
        nonlocal elite_copy_winners
        elite_copy_winners += sum(bool(getattr(population[i], ELITISM_CLONE_FLAG, False)) for i in winner_idx)
        win_imgs = images[winner_idx]
        z_dino_w = dinov2_encoder.encode(win_imgs).detach().cpu()
        z_clip_w = clip_scorer.encode(win_imgs).detach().cpu()
        sem_w = clip_scorer.score_embeddings(z_clip_w)

        s_vec = scores.score.detach().float().cpu()
        s_scored = s_vec[torch.isfinite(s_vec)]  # a barred copy has the score -inf
        for local_i, pop_i in enumerate(winner_idx):
            winner_genomes.append(population[pop_i].clone())
            winner_gens.append(int(gen))
            winner_scores.append(float(s_vec[pop_i].item()))
            lbl = sem_w.best_obj_short_labels[local_i]
            seen_concepts_all.add(lbl)
            if float(sem_w.objectness_margin[local_i].item()) > 0.0:
                seen_concepts_pos.add(lbl)

        winner_dino_list.append(z_dino_w)
        winner_clip_list.append(z_clip_w)

        w_nodes = [population[i].num_nodes for i in winner_idx]
        w_conns = [population[i].num_enabled_conns for i in winner_idx]
        w_depths = [population[i].max_depth for i in winner_idx]

        gen_curves.append(
            {
                "gen": int(gen),
                "score_mean": float(s_scored.mean().item()),
                "score_max": float(s_scored.max().item()),
                "winner_margin_mean": float(sem_w.objectness_margin.mean().item()),
                "winner_margin_max": float(sem_w.objectness_margin.max().item()),
                "winner_pos_frac": float((sem_w.objectness_margin > 0.0).float().mean().item()),
                "winner_skull_mean": float(sem_w.skull_sim.mean().item()),
                "winner_skull_max": float(sem_w.skull_sim.max().item()),
                "winner_u_broad_mean": float(sem_w.u_broad.mean().item()),
                "cum_distinct_concepts_all": len(seen_concepts_all),
                "cum_distinct_concepts_pos": len(seen_concepts_pos),
                "pop_mean_nodes": float(record["mean_nodes"]),
                "pop_max_nodes": int(record["max_nodes"]),
                "pop_mean_conns": float(record["mean_conns"]),
                "pop_mean_depth": float(record["mean_depth"]),
                "winner_mean_nodes": float(sum(w_nodes) / len(w_nodes)),
                "winner_mean_conns": float(sum(w_conns) / len(w_conns)),
                "winner_mean_depth": float(sum(w_depths) / len(w_depths)),
                "revisit_rate": float(record["revisit_rate"]),
                "active_species": int(record["active_species"]),
                "aleatoric_mean": float(record["aleatoric_mean"]),
            }
        )

        if gen == cfg.evolution.generations - 1:
            z_clip_pop = clip_scorer.encode(images).detach().cpu()
            final_state["population"] = [g.clone() for g in population]
            final_state["winner_idx"] = list(winner_idx)
            final_state["scores"] = s_vec.clone()
            final_state["sem"] = clip_scorer.score_embeddings(z_clip_pop)

        if gen in (0, 24, 49, 74, cfg.evolution.generations - 1):
            c = gen_curves[-1]
            print(
                f"  [s{cfg.evolution.seed:4d} {regime_key:18s} g{gen:02d}] "
                f"margin={c['winner_margin_mean']:+.4f} (max={c['winner_margin_max']:+.4f}, "
                f"pos={c['winner_pos_frac']*100:4.0f}%) | skull_max={c['winner_skull_max']:.3f} | "
                f"concepts+={c['cum_distinct_concepts_pos']:2d} | "
                f"nodes={c['pop_mean_nodes']:.1f} conns={c['pop_mean_conns']:.1f} rev={c['revisit_rate']:.2f}",
                flush=True,
            )

    t0 = time.perf_counter()
    runner.run(verbose=False, on_generation_end=_on_gen_end)
    wall_s = time.perf_counter() - t0

    all_dino = torch.cat(winner_dino_list, dim=0)
    all_clip = torch.cat(winner_clip_list, dim=0)
    all_sem = clip_scorer.score_embeddings(all_clip)

    final_win_idx = final_state["winner_idx"]
    final_sem: SemanticScoreBatch = final_state["sem"]
    final_win_clip = final_sem.clip_embeddings[final_win_idx]
    final_win_sem = clip_scorer.score_embeddings(final_win_clip)

    sem_sum = all_sem.summarize()
    final_sum = final_win_sem.summarize()
    last_curve = gen_curves[-1]

    summary = {
        "seed": int(cfg.evolution.seed),
        "regime_key": regime_key,
        "title": title,
        "run_dir": _repo_rel_posix(run_dir),
        "wall_time_s": float(wall_s),
        "generations": cfg.evolution.generations,
        "total_winners": len(winner_genomes),
        "all_winners_semantic": sem_sum,
        "final_gen_winners_semantic": final_sum,
        "dinov2_archive_effective_rank": effective_rank(all_dino),
        "clip_archive_effective_rank": effective_rank(all_clip),
        "dinov2_archive_koleo": koleo_entropy(all_dino),
        "clip_archive_koleo": koleo_entropy(all_clip),
        "dinov2_pairwise_cos_dist": mean_pairwise_cosine_distance(all_dino),
        "clip_pairwise_cos_dist": mean_pairwise_cosine_distance(all_clip),
        # Native rate: measured in this regime's own observer space, so NOT comparable across regimes.
        "mean_revisit_rate_late": float(
            sum(c["revisit_rate"] for c in gen_curves[20:]) / max(1, len(gen_curves[20:]))
        ),
        # C7: the same quantity in one common space (DINOv2) for every regime; use this for comparisons.
        "uniform_dinov2_revisit_rate_late": late_revisit_rate_single_space(
            all_dino, winner_gens, start_gen=20, min_gen_gap=20, cos_threshold=0.95
        ),
        "final_pop_mean_nodes": last_curve["pop_mean_nodes"],
        "final_pop_max_nodes": last_curve["pop_max_nodes"],
        "final_pop_mean_conns": last_curve["pop_mean_conns"],
        "final_pop_mean_depth": last_curve["pop_mean_depth"],
        "final_pop_mean_aleatoric": last_curve["aleatoric_mean"],
        "final_winner_mean_nodes": last_curve["winner_mean_nodes"],
        "final_winner_mean_conns": last_curve["winner_mean_conns"],
        "final_winner_mean_depth": last_curve["winner_mean_depth"],
    }
    if barred is not None:
        # Only in barred runs, so that the summaries of stored runs keep their keys.
        repeated = repeated_rows(all_dino)  # (N,)
        summary.update(
            {
                "bar_elite_copies": True,
                "elite_copies_barred_total": int(barred.total_barred),
                "elite_copy_winners_total": int(elite_copy_winners),
                "dinov2_repeated_rows": int(repeated.sum().item()),
                "dinov2_archive_effective_rank_without_repeats": effective_rank(all_dino[~repeated]),
                "clip_archive_effective_rank_without_repeats": effective_rank(all_clip[~repeated]),
                "dinov2_archive_koleo_without_repeats": koleo_entropy(all_dino[~repeated]),
                "clip_archive_koleo_without_repeats": koleo_entropy(all_clip[~repeated]),
            }
        )
    print(
        f"  -> [s{cfg.evolution.seed}] {title} DONE in {wall_s:.1f}s | "
        f"MeanMargin={sem_sum['mean_margin']:+.4f} (Max={sem_sum['max_margin']:+.4f}, "
        f"Pos={sem_sum['positive_margin_frac']*100:.1f}%) | "
        f"Concepts+={sem_sum['distinct_concepts_positive']} | MaxSkull={sem_sum['max_skull_sim']:.4f} | "
        f"eRank(DINO/CLIP)={summary['dinov2_archive_effective_rank']:.1f}/{summary['clip_archive_effective_rank']:.1f} | "
        f"Rev={summary['mean_revisit_rate_late']:.3f}",
        flush=True,
    )

    return RegimeRunOutput(
        key=regime_key,
        title=title,
        run_dir=run_dir,
        wall_time_s=wall_s,
        gen_curves=gen_curves,
        winner_genomes=winner_genomes,
        winner_gens=winner_gens,
        winner_scores=winner_scores,
        winner_dino_embs=all_dino,
        winner_clip_embs=all_clip,
        winner_sem=all_sem,
        final_population=final_state["population"],
        final_winner_indices=final_win_idx,
        final_scores=final_state["scores"],
        final_sem=final_sem,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Stage 3: Kumar-Exact UFR vs. FER & Direct Sub-Pixel Jitter / Texture Audit
# ---------------------------------------------------------------------------


@torch.no_grad()
def audit_raw_jitter_and_shift(
    run: RegimeRunOutput,
    top1_pop_idx: int,
    peak_arch_idx: int,
    renderer: CPPNRenderer,
    dinov2_encoder: DINOv2Encoder,
    clip_scorer: CLIPSemanticScorer,
    render_size: int = 112,
    num_shift_views: int = 5,
    max_shift_px: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure direct 5-view sub-pixel spatial-jitter sensitivity & CLIP shift-drop (texture-exploit audit)."""
    win_genomes = [run.final_population[i] for i in run.final_winner_indices]
    top1_local = run.final_winner_indices.index(top1_pop_idx)
    peak_genome = run.winner_genomes[peak_arch_idx]

    # Deterministic 5-view sub-pixel shifts: base + 4 diagonal (+/-0.5 px) offsets
    batch_genomes = list(win_genomes) + [peak_genome]
    imgs = renderer.render_batch(batch_genomes, render_size=render_size)

    dino_enc = dinov2_encoder.encode_with_jitter(
        imgs, num_views=num_shift_views, max_shift_px=max_shift_px
    )
    clip_enc = clip_scorer.encode_with_jitter(
        imgs, num_views=num_shift_views, max_shift_px=max_shift_px
    )

    dino_jvar = dino_enc.jitter_var.detach().float().cpu()  # (M+1,)
    clip_jvar = clip_enc.jitter_var.detach().float().cpu()  # (M+1,)
    clip_views = clip_enc.view_embeddings.detach().float().cpu()  # (M+1, V+1, 512)
    b_cnt, v_cnt, d_clip = clip_views.shape

    sem_flat = clip_scorer.score_embeddings(clip_views.reshape(b_cnt * v_cnt, d_clip))
    margins_bv = sem_flat.objectness_margin.reshape(b_cnt, v_cnt)
    skulls_bv = sem_flat.skull_sim.reshape(b_cnt, v_cnt)

    unshifted_m = margins_bv[:, 0]
    eot_m = margins_bv.mean(dim=1)
    drop_m = unshifted_m - eot_m
    abs_diff_m = (margins_bv[:, 1:] - unshifted_m.unsqueeze(1)).abs().mean(dim=1)

    unshifted_s = skulls_bv[:, 0]
    eot_s = skulls_bv.mean(dim=1)
    drop_s = unshifted_s - eot_s

    m_cnt = len(win_genomes)
    win_unshifted_pos = unshifted_m[:m_cnt] > 0.0
    win_eot_pos = eot_m[:m_cnt] > 0.0
    n_pos_unshifted = int(win_unshifted_pos.sum().item())
    n_pos_survived = int((win_unshifted_pos & win_eot_pos).sum().item())
    survival_frac = float(n_pos_survived / n_pos_unshifted) if n_pos_unshifted > 0 else float("nan")

    def _entry(idx: int) -> dict[str, float | bool]:
        return {
            "raw_dinov2_jitter_var": float(dino_jvar[idx].item()),
            "raw_clip_jitter_var": float(clip_jvar[idx].item()),
            "clip_margin_unshifted": float(unshifted_m[idx].item()),
            "clip_margin_eot_mean": float(eot_m[idx].item()),
            "clip_margin_shift_drop": float(drop_m[idx].item()),
            "clip_margin_shift_abs_diff": float(abs_diff_m[idx].item()),
            "clip_skull_unshifted": float(unshifted_s[idx].item()),
            "clip_skull_eot_mean": float(eot_s[idx].item()),
            "clip_skull_shift_drop": float(drop_s[idx].item()),
            "margin_pos_unshifted": bool(unshifted_m[idx].item() > 0.0),
            "margin_pos_eot_mean": bool(eot_m[idx].item() > 0.0),
        }

    return {
        "num_shift_views": int(num_shift_views),
        "max_shift_px": float(max_shift_px),
        "top1_final": _entry(top1_local),
        "peak_archive": _entry(m_cnt),
        "final_winners_mean_dinov2_jitter_var": float(dino_jvar[:m_cnt].mean().item()),
        "final_winners_mean_clip_jitter_var": float(clip_jvar[:m_cnt].mean().item()),
        "final_winners_mean_margin_shift_drop": float(drop_m[:m_cnt].mean().item()),
        "final_winners_mean_skull_shift_drop": float(drop_s[:m_cnt].mean().item()),
        "final_winners_pos_unshifted_count": n_pos_unshifted,
        "final_winners_pos_eot_survived_count": n_pos_survived,
        "final_winners_eot_survival_frac": None if math.isnan(survival_frac) else survival_frac,
    }


def audit_regime_ufr(
    run: RegimeRunOutput,
    renderer: CPPNRenderer,
    dinov2_encoder: DINOv2Encoder,
    top_k_final: int = 5,
    render_size: int = 112,
    num_sweeps: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit Top-1 Final-Gen Winner, Top-K Final-Gen Winners Mean±Std, and Peak-Archive Genome."""
    sorted_win_idx = sorted(
        run.final_winner_indices,
        key=lambda i: float(run.final_scores[i].item()),
        reverse=True,
    )
    top1_pop_idx = sorted_win_idx[0]
    top1_genome = run.final_population[top1_pop_idx]

    print(
        f"  [UFR Audit | s{seed}] {run.key}: Top-1 final winner gid={top1_genome.genome_id} "
        f"({top1_genome.num_nodes}N/{top1_genome.num_enabled_conns}E/D={top1_genome.max_depth})...",
        flush=True,
    )
    top1_audit = audit_genome_kumar_ufr(
        genome=top1_genome,
        renderer=renderer,
        dinov2_encoder=dinov2_encoder,
        render_size=render_size,
        num_sweeps=num_sweeps,
        seed=seed,
    )

    final_win_embs = run.final_sem.clip_embeddings
    diverse_top_pop = _select_diverse_indices(
        sorted_win_idx, final_win_embs, k=min(top_k_final, len(sorted_win_idx)), max_cos=0.98
    )
    top5_audits: list[GenomeUFRAudit] = [top1_audit]
    for rank_i, pop_idx in enumerate(diverse_top_pop):
        if pop_idx == top1_pop_idx:
            continue
        aud = audit_genome_kumar_ufr(
            genome=run.final_population[pop_idx],
            renderer=renderer,
            dinov2_encoder=dinov2_encoder,
            render_size=render_size,
            num_sweeps=num_sweeps,
            seed=seed + rank_i * 17,
        )
        top5_audits.append(aud)

    if run.key == "fixed_goal_skull":
        peak_arch_idx = int(run.winner_sem.skull_sim.argmax().item())
    else:
        peak_arch_idx = int(run.winner_sem.objectness_margin.argmax().item())
    peak_genome = run.winner_genomes[peak_arch_idx]
    peak_audit = audit_genome_kumar_ufr(
        genome=peak_genome,
        renderer=renderer,
        dinov2_encoder=dinov2_encoder,
        render_size=render_size,
        num_sweeps=num_sweeps,
        seed=seed + 1000,
    )

    top1_sem_meta = {
        "pop_idx": int(top1_pop_idx),
        "gen": run.gen_curves[-1]["gen"],
        "selection_score": float(run.final_scores[top1_pop_idx].item()),
        "best_obj": run.final_sem.best_obj_short_labels[top1_pop_idx],
        "max_obj_sim": float(run.final_sem.max_obj_sim[top1_pop_idx].item()),
        "objectness_margin": float(run.final_sem.objectness_margin[top1_pop_idx].item()),
        "skull_sim": float(run.final_sem.skull_sim[top1_pop_idx].item()),
    }
    peak_sem_meta = {
        "archive_idx": int(peak_arch_idx),
        "gen": int(run.winner_gens[peak_arch_idx]),
        "best_obj": run.winner_sem.best_obj_short_labels[peak_arch_idx],
        "max_obj_sim": float(run.winner_sem.max_obj_sim[peak_arch_idx].item()),
        "objectness_margin": float(run.winner_sem.objectness_margin[peak_arch_idx].item()),
        "skull_sim": float(run.winner_sem.skull_sim[peak_arch_idx].item()),
    }

    top5_summary = summarize_ufr_audits(top5_audits)
    print(
        f"    Top-1: NovelMaps={top1_audit.num_novel_maps}/{top1_audit.total_hidden_neurons} "
        f"({top1_audit.novel_map_fraction*100:.1f}%) | PCA_Sym={top1_audit.pca_active_hidden_sym_energy:.3f} "
        f"| ColStr={top1_audit.col_sweep_straightness:.3f} | ColJit={top1_audit.col_sweep_mid_jitter:.4f} "
        f"| active sweeps only ({top1_audit.col_sweep_num_active}): ColStr={top1_audit.col_sweep_active_straightness:.3f}",
        flush=True,
    )
    print(
        f"    Top-{len(top5_audits)} Mean: Nodes={top5_summary['num_nodes']['mean']:.1f}, "
        f"Conns={top5_summary['num_enabled_conns']['mean']:.1f}, "
        f"NovelMaps={top5_summary['num_novel_maps']['mean']:.1f} "
        f"({top5_summary['novel_map_fraction']['mean']*100:.1f}%), "
        f"PCA_Sym={top5_summary['pca_active_hidden_sym_energy']['mean']:.3f}, "
        f"ColStr={top5_summary['col_sweep_straightness']['mean']:.3f}, "
        f"ColJit={top5_summary['col_sweep_mid_jitter']['mean']:.4f}",
        flush=True,
    )

    return {
        "top_k_final_audited": len(top5_audits),
        "top1_final_winner": {
            "semantic": top1_sem_meta,
            "ufr": top1_audit.to_dict(),
        },
        "top5_final_winners_summary": top5_summary,
        "top5_final_winners_per_genome": [a.to_dict() for a in top5_audits],
        "peak_archive_winner": {
            "semantic": peak_sem_meta,
            "ufr": peak_audit.to_dict(),
        },
    }


def _select_gallery_items_for_run(
    run: RegimeRunOutput,
    ufr: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[Genome]]:
    """Select Top-1 Final Winner + 4 diverse archive discoveries + explicit Peak-Archive genome."""
    top1_pop_idx = ufr["top1_final_winner"]["semantic"]["pop_idx"]
    top1_genome = run.final_population[top1_pop_idx]

    items_meta: list[dict[str, Any]] = [
        {
            "role": "Final Top-1",
            "gen": int(run.gen_curves[-1]["gen"]),
            "genome_id": int(top1_genome.genome_id),
            "best_obj": run.final_sem.best_obj_short_labels[top1_pop_idx],
            "max_obj_sim": float(run.final_sem.max_obj_sim[top1_pop_idx].item()),
            "margin": float(run.final_sem.objectness_margin[top1_pop_idx].item()),
            "skull_sim": float(run.final_sem.skull_sim[top1_pop_idx].item()),
            "num_nodes": int(top1_genome.num_nodes),
            "num_conns": int(top1_genome.num_enabled_conns),
            "max_depth": int(top1_genome.max_depth),
        }
    ]
    genomes: list[Genome] = [top1_genome.clone()]

    if run.key == "fixed_goal_skull":
        rank_order = torch.argsort(run.winner_sem.skull_sim, descending=True).tolist()
        div_thresh = 0.94
    elif run.key == "broad_semantic_efe":
        rank_order = torch.argsort(run.winner_sem.objectness_margin, descending=True).tolist()
        div_thresh = 0.90
    else:
        rank_order = torch.argsort(run.winner_sem.objectness_margin, descending=True).tolist()
        div_thresh = 0.91

    chosen_arch: list[int] = []
    used_embs: list[torch.Tensor] = [
        F.normalize(run.final_sem.clip_embeddings[top1_pop_idx].float(), p=2, dim=-1, eps=1e-12)
    ]
    used_concepts: set[str] = {items_meta[0]["best_obj"]}

    if run.key == "broad_semantic_efe":
        for idx in rank_order:
            if len(chosen_arch) >= 4:
                break
            lbl = run.winner_sem.best_obj_short_labels[idx]
            z_cand = F.normalize(run.winner_clip_embs[idx].float(), p=2, dim=-1, eps=1e-12)
            max_sim = max(float((z_cand @ u).item()) for u in used_embs)
            if lbl not in used_concepts and max_sim < div_thresh:
                chosen_arch.append(idx)
                used_embs.append(z_cand)
                used_concepts.add(lbl)

    for idx in rank_order:
        if len(chosen_arch) >= 4:
            break
        if idx in chosen_arch:
            continue
        z_cand = F.normalize(run.winner_clip_embs[idx].float(), p=2, dim=-1, eps=1e-12)
        max_sim = max(float((z_cand @ u).item()) for u in used_embs)
        if max_sim < div_thresh:
            chosen_arch.append(idx)
            used_embs.append(z_cand)

    for idx in rank_order:
        if len(chosen_arch) >= 4:
            break
        if idx not in chosen_arch:
            chosen_arch.append(idx)

    for rank_i, a_idx in enumerate(chosen_arch):
        g = run.winner_genomes[a_idx]
        items_meta.append(
            {
                "role": f"Peak #{rank_i + 1}",
                "gen": int(run.winner_gens[a_idx]),
                "genome_id": int(g.genome_id),
                "best_obj": run.winner_sem.best_obj_short_labels[a_idx],
                "max_obj_sim": float(run.winner_sem.max_obj_sim[a_idx].item()),
                "margin": float(run.winner_sem.objectness_margin[a_idx].item()),
                "skull_sim": float(run.winner_sem.skull_sim[a_idx].item()),
                "num_nodes": int(g.num_nodes),
                "num_conns": int(g.num_enabled_conns),
                "max_depth": int(g.max_depth),
            }
        )
        genomes.append(g.clone())

    return items_meta, genomes


# ---------------------------------------------------------------------------
# Multi-Seed Statistical Aggregation & Exact Paired Tests (From Raw Floats)
# ---------------------------------------------------------------------------


def _extract_regime_metrics(rec: dict[str, Any]) -> dict[str, float]:
    """Extract flat raw-float Table A5 metric dictionary from one (seed, regime) record."""
    s = rec["summary"]
    sem_all = s["all_winners_semantic"]
    sem_fin = s["final_gen_winners_semantic"]
    ufr = rec["ufr_audit"]
    t1 = ufr["top1_final_winner"]["ufr"]
    t5 = ufr["top5_final_winners_summary"]
    pk = ufr["peak_archive_winner"]["ufr"]
    rj = rec["raw_jitter_audit"]

    return {
        # Semantic / Objectness
        "mean_margin": float(sem_all["mean_margin"]),
        "median_margin": float(sem_all["median_margin"]),
        "max_margin": float(sem_all["max_margin"]),
        "positive_margin_pct": float(sem_all["positive_margin_frac"]) * 100.0,
        "final_mean_margin": float(sem_fin["mean_margin"]),
        "final_positive_margin_pct": float(sem_fin["positive_margin_frac"]) * 100.0,
        "distinct_concepts_positive": float(sem_all["distinct_concepts_positive"]),
        "distinct_concepts_all": float(sem_all["distinct_concepts_all"]),
        "final_distinct_concepts_positive": float(sem_fin["distinct_concepts_positive"]),
        "mean_skull_sim": float(sem_all["mean_skull_sim"]),
        "max_skull_sim": float(sem_all["max_skull_sim"]),
        "mean_u_broad": float(sem_all["mean_u_broad"]),
        "mean_max_obj_sim": float(sem_all["mean_max_obj_sim"]),
        "mean_max_abs_sim": float(sem_all["mean_max_abs_sim"]),
        # Archive Diversity & Collapse
        "dinov2_archive_effective_rank": float(s["dinov2_archive_effective_rank"]),
        "clip_archive_effective_rank": float(s["clip_archive_effective_rank"]),
        "dinov2_archive_koleo": float(s["dinov2_archive_koleo"]),
        "clip_archive_koleo": float(s["clip_archive_koleo"]),
        "dinov2_pairwise_cos_dist": float(s["dinov2_pairwise_cos_dist"]),
        "clip_pairwise_cos_dist": float(s["clip_pairwise_cos_dist"]),
        "mean_revisit_rate_late": float(s["mean_revisit_rate_late"]),
        "uniform_dinov2_revisit_rate_late": float(
            s.get("uniform_dinov2_revisit_rate_late", float("nan"))
        ),
        # NEAT Complexity
        "final_pop_mean_nodes": float(s["final_pop_mean_nodes"]),
        "final_pop_max_nodes": float(s["final_pop_max_nodes"]),
        "final_pop_mean_conns": float(s["final_pop_mean_conns"]),
        "final_pop_mean_depth": float(s["final_pop_mean_depth"]),
        # Raw Top-1 Sub-Pixel Jitter & Shift-Drop (Texture-Exploit Audit)
        "top1_raw_dinov2_jitter_var": float(rj["top1_final"]["raw_dinov2_jitter_var"]),
        "top1_raw_clip_jitter_var": float(rj["top1_final"]["raw_clip_jitter_var"]),
        "top1_clip_margin_shift_drop": float(rj["top1_final"]["clip_margin_shift_drop"]),
        "top1_clip_margin_shift_abs_diff": float(rj["top1_final"]["clip_margin_shift_abs_diff"]),
        "top1_clip_skull_shift_drop": float(rj["top1_final"]["clip_skull_shift_drop"]),
        "final_winners_mean_dinov2_jitter_var": float(rj["final_winners_mean_dinov2_jitter_var"]),
        "final_winners_mean_clip_jitter_var": float(rj["final_winners_mean_clip_jitter_var"]),
        # Kumar LayerizedCPPN UFR: Top-1 Final Winner per seed (N=5/regime)
        "ufr_top1_num_nodes": float(t1["num_nodes"]),
        "ufr_top1_num_conns": float(t1["num_enabled_conns"]),
        "ufr_top1_max_depth": float(t1["max_depth"]),
        "ufr_top1_dense_params": float(t1["dense_num_parameters"]),
        "ufr_top1_num_novel_maps": float(t1["num_novel_maps"]),
        "ufr_top1_novel_map_pct": float(t1["novel_map_fraction"]) * 100.0,
        "ufr_top1_pca_sym_energy": float(t1["pca_active_hidden_sym_energy"]),
        "ufr_top1_col_straightness": float(t1["col_sweep_straightness"]),
        "ufr_top1_col_mid_jitter": float(t1["col_sweep_mid_jitter"]),
        "ufr_top1_col_min_id_ret": float(t1["col_sweep_min_id_retention"]),
        "ufr_top1_col_sym_energy": float(t1["col_sweep_sym_energy"]),
        # Kumar LayerizedCPPN UFR: Top-5 Diverse Final Winners per seed (N=25/regime)
        "ufr_top5_num_nodes": float(t5["num_nodes"]["mean"]),
        "ufr_top5_num_conns": float(t5["num_enabled_conns"]["mean"]),
        "ufr_top5_max_depth": float(t5["max_depth"]["mean"]),
        "ufr_top5_dense_params": float(t5["dense_num_parameters"]["mean"]),
        "ufr_top5_num_novel_maps": float(t5["num_novel_maps"]["mean"]),
        "ufr_top5_novel_map_pct": float(t5["novel_map_fraction"]["mean"]) * 100.0,
        "ufr_top5_pca_sym_energy": float(t5["pca_active_hidden_sym_energy"]["mean"]),
        "ufr_top5_col_straightness": float(t5["col_sweep_straightness"]["mean"]),
        "ufr_top5_col_mid_jitter": float(t5["col_sweep_mid_jitter"]["mean"]),
        "ufr_top5_col_min_id_ret": float(t5["col_sweep_min_id_retention"]["mean"]),
        "ufr_top5_col_sym_energy": float(t5["col_sweep_sym_energy"]["mean"]),
        # Kumar LayerizedCPPN UFR: Peak-Archive Winner per seed (N=5/regime)
        "ufr_peak_num_nodes": float(pk["num_nodes"]),
        "ufr_peak_num_conns": float(pk["num_enabled_conns"]),
        "ufr_peak_novel_map_pct": float(pk["novel_map_fraction"]) * 100.0,
        "ufr_peak_pca_sym_energy": float(pk["pca_active_hidden_sym_energy"]),
        "ufr_peak_col_straightness": float(pk["col_sweep_straightness"]),
        "ufr_peak_col_mid_jitter": float(pk["col_sweep_mid_jitter"]),
        # Compute
        "wall_time_s": float(s["wall_time_s"]),
    }


METRIC_SPECS: list[tuple[str, str, bool | None]] = [
    ("mean_margin", "Mean Objectness Margin (all 1,200)", True),
    ("median_margin", "Median Objectness Margin (all 1,200)", True),
    ("max_margin", "Max Objectness Margin (all 1,200)", True),
    ("positive_margin_pct", "Positive Objectness % (all 1,200)", True),
    ("final_mean_margin", "Final-Gen Mean Objectness Margin", True),
    ("final_positive_margin_pct", "Final-Gen Positive Objectness %", True),
    ("distinct_concepts_positive", "Distinct Concepts (margin > 0)", True),
    ("distinct_concepts_all", "Distinct Matched Concepts (all)", True),
    ("final_distinct_concepts_positive", "Final-Gen Distinct Concepts (m > 0)", True),
    ("mean_skull_sim", 'Mean "Skull" CLIP Cosine', True),
    ("max_skull_sim", 'Max "Skull" CLIP Cosine', True),
    ("mean_u_broad", "Mean Broad Pragmatic Utility u_broad", True),
    ("mean_max_obj_sim", "Mean Max Object Cosine", True),
    ("mean_max_abs_sim", "Mean Max Abstract Control Cosine", False),
    ("dinov2_archive_effective_rank", "DINOv2 Archive Effective Rank", True),
    ("clip_archive_effective_rank", "CLIP Archive Effective Rank", True),
    ("dinov2_archive_koleo", "DINOv2 Archive KoLeo Entropy", True),
    ("clip_archive_koleo", "CLIP Archive KoLeo Entropy", True),
    ("dinov2_pairwise_cos_dist", "DINOv2 Mean Pairwise Cosine Dist", True),
    ("clip_pairwise_cos_dist", "CLIP Mean Pairwise Cosine Dist", True),
    ("mean_revisit_rate_late", "Late Revisit Rate, native observer space (Gens 20-99)", False),
    ("uniform_dinov2_revisit_rate_late", "Late Revisit Rate, uniform DINOv2 space (Gens 20-99)", False),
    ("final_pop_mean_nodes", "Final Pop Mean Nodes", True),
    ("final_pop_max_nodes", "Final Pop Max Nodes", True),
    ("final_pop_mean_conns", "Final Pop Mean Connections", True),
    ("final_pop_mean_depth", "Final Pop Mean Depth", True),
    ("top1_raw_dinov2_jitter_var", "Top-1 Raw DINOv2 Jitter Var", False),
    ("top1_raw_clip_jitter_var", "Top-1 Raw CLIP Jitter Var", False),
    ("top1_clip_margin_shift_drop", "Top-1 CLIP Margin Shift Drop", False),
    ("top1_clip_margin_shift_abs_diff", "Top-1 CLIP Margin Shift Abs Diff", False),
    ("top1_clip_skull_shift_drop", 'Top-1 CLIP "Skull" Shift Drop', False),
    ("final_winners_mean_dinov2_jitter_var", "Final-Gen Mean DINOv2 Jitter Var", False),
    ("final_winners_mean_clip_jitter_var", "Final-Gen Mean CLIP Jitter Var", False),
    ("ufr_top1_num_nodes", "UFR Top-1 NEAT Nodes", None),
    ("ufr_top1_num_conns", "UFR Top-1 NEAT Connections", None),
    ("ufr_top1_max_depth", "UFR Top-1 Max Depth", None),
    ("ufr_top1_dense_params", "UFR Top-1 Dense Parameters", None),
    ("ufr_top1_num_novel_maps", "UFR Top-1 Novel Latent Maps", False),
    ("ufr_top1_novel_map_pct", "UFR Top-1 Novel Map Fraction %", False),
    ("ufr_top1_pca_sym_energy", "UFR Top-1 PCA Hidden Sym Energy", False),
    ("ufr_top1_col_straightness", "UFR Top-1 Sweep Straightness", True),
    ("ufr_top1_col_mid_jitter", "UFR Top-1 Mid-Sweep Jitter", False),
    ("ufr_top1_col_min_id_ret", "UFR Top-1 Min Identity Retention", True),
    ("ufr_top1_col_sym_energy", "UFR Top-1 Sweep Sym Energy", False),
    ("ufr_top5_num_nodes", "UFR Top-5 Mean NEAT Nodes", None),
    ("ufr_top5_num_conns", "UFR Top-5 Mean NEAT Connections", None),
    ("ufr_top5_max_depth", "UFR Top-5 Mean Max Depth", None),
    ("ufr_top5_dense_params", "UFR Top-5 Mean Dense Parameters", None),
    ("ufr_top5_num_novel_maps", "UFR Top-5 Mean Novel Latent Maps", False),
    ("ufr_top5_novel_map_pct", "UFR Top-5 Mean Novel Map Fraction %", False),
    ("ufr_top5_pca_sym_energy", "UFR Top-5 Mean PCA Hidden Sym Energy", False),
    ("ufr_top5_col_straightness", "UFR Top-5 Mean Sweep Straightness", True),
    ("ufr_top5_col_mid_jitter", "UFR Top-5 Mean Mid-Sweep Jitter", False),
    ("ufr_top5_col_min_id_ret", "UFR Top-5 Mean Min Identity Retention", True),
    ("ufr_top5_col_sym_energy", "UFR Top-5 Mean Sweep Sym Energy", False),
    ("ufr_peak_num_nodes", "UFR Peak-Archive NEAT Nodes", None),
    ("ufr_peak_num_conns", "UFR Peak-Archive NEAT Connections", None),
    ("ufr_peak_novel_map_pct", "UFR Peak-Archive Novel Map Fraction %", False),
    ("ufr_peak_pca_sym_energy", "UFR Peak-Archive PCA Hidden Sym Energy", False),
    ("ufr_peak_col_straightness", "UFR Peak-Archive Sweep Straightness", True),
    ("ufr_peak_col_mid_jitter", "UFR Peak-Archive Mid-Sweep Jitter", False),
    ("wall_time_s", "Evolution Wall Time (s)", False),
]


def summarize_scalar_array(vals: Sequence[float], seeds: Sequence[int]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "std_pop": float(np.std(arr, ddof=0)) if n > 0 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in vals],
        "per_seed": {str(s): float(v) for s, v in zip(seeds, vals)},
    }


def compute_paired_stats(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    seeds: Sequence[int],
    higher_is_better: bool | None,
    perm_seed: int = 20260505,
) -> dict[str, Any]:
    """Compute exact paired statistics from raw floats (A minus B)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = int(d.size)
    finite_mask = np.isfinite(d)
    n_valid = int(finite_mask.sum())

    if n == 0 or n_valid < n:
        # C5: Non-finite diffs must return NaN p-values (never p=0.0) and report n_valid.
        return {
            "n_seeds": n,
            "n_valid": n_valid,
            "mean_a": float(np.nanmean(a)) if np.any(np.isfinite(a)) else float("nan"),
            "mean_b": float(np.nanmean(b)) if np.any(np.isfinite(b)) else float("nan"),
            "mean_diff": float("nan"),
            "std_diff": float("nan"),
            "ratio_of_means": None,
            "wins_a_gt_b": int(np.sum(d[finite_mask] > 1e-12)),
            "wins_b_gt_a": int(np.sum(d[finite_mask] < -1e-12)),
            "ties": int(np.sum(np.abs(d[finite_mask]) <= 1e-12)),
            "preferred_wins_a": None,
            "perm_p_two_sided": float("nan"),
            "perm_p_one_sided": float("nan"),
            "ci95_diff": [float("nan"), float("nan")],
            "ci_method": "paired_t",
            "cohens_dz": None,
            "per_seed_diffs": {str(s): float(v) for s, v in zip(seeds, d.tolist())},
        }

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(d))
    std_diff = float(np.std(d, ddof=1)) if n > 1 else 0.0
    ratio_of_means = float(mean_a / mean_b) if abs(mean_b) > 1e-12 else None

    tol = 1e-12
    wins_a_gt_b = int(np.sum(d > tol))
    wins_b_gt_a = int(np.sum(d < -tol))
    ties = int(n - wins_a_gt_b - wins_b_gt_a)
    if higher_is_better is True:
        preferred_wins_a = wins_a_gt_b
    elif higher_is_better is False:
        preferred_wins_a = wins_b_gt_a
    else:
        preferred_wins_a = None

    # Exact paired sign-flip permutation p-value across all 2^n flips
    obs_abs = abs(mean_diff)
    if n <= 16:
        perm_p_two_sided, _p_gt, _p_lt = sign_flip_pvalues(d)
        perm_p_one_sided = _p_gt if mean_diff >= 0.0 else _p_lt
    else:
        rng_p = np.random.default_rng(perm_seed + 1)
        flips = rng_p.choice([-1.0, 1.0], size=(65536, n))
        perm_means = (flips @ d) / float(n)
        perm_p_two_sided = float(np.mean(np.abs(perm_means) >= obs_abs - 1e-15))
        if mean_diff >= 0.0:
            perm_p_one_sided = float(np.mean(perm_means >= mean_diff - 1e-15))
        else:
            perm_p_one_sided = float(np.mean(perm_means <= mean_diff + 1e-15))

    # Paired Student-t 95% interval on the mean difference
    ci_lo, ci_hi = paired_t_interval(d, confidence=0.95)

    cohens_dz = float(mean_diff / std_diff) if std_diff > 1e-12 else None

    return {
        "n_seeds": n,
        "n_valid": n_valid,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ratio_of_means": ratio_of_means,
        "wins_a_gt_b": wins_a_gt_b,
        "wins_b_gt_a": wins_b_gt_a,
        "ties": ties,
        "preferred_wins_a": preferred_wins_a,
        "perm_p_two_sided": perm_p_two_sided,
        "perm_p_one_sided": perm_p_one_sided,
        "ci95_diff": [float(ci_lo), float(ci_hi)],
        "ci_method": "paired_t",
        "cohens_dz": cohens_dz,
        "per_seed_diffs": {str(s): float(v) for s, v in zip(seeds, d.tolist())},
    }


def compute_multiseed_statistics(
    per_seed_records: dict[int, dict[str, dict[str, Any]]],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Compute complete multi-seed summaries, pooled UFR elite stats, and paired tests."""
    # Extract flat metric arrays per regime across seeds
    flat: dict[str, dict[str, list[float]]] = {r: {} for r in REGIME_ORDER}
    for r in REGIME_ORDER:
        extracted_per_seed = [_extract_regime_metrics(per_seed_records[s][r]) for s in seeds]
        for key, _, _ in METRIC_SPECS:
            flat[r][key] = [ep[key] for ep in extracted_per_seed]

    per_regime_stats: dict[str, dict[str, Any]] = {}
    for r in REGIME_ORDER:
        per_regime_stats[r] = {
            key: summarize_scalar_array(flat[r][key], seeds) for key, _, _ in METRIC_SPECS
        }

    # Paired comparisons: R2 vs R1, R2 vs R3, R1 vs R3
    pair_defs: list[tuple[str, str, str]] = [
        ("broad_vs_pure", "broad_semantic_efe", "pure_epistemic"),
        ("broad_vs_fixed", "broad_semantic_efe", "fixed_goal_skull"),
        ("pure_vs_fixed", "pure_epistemic", "fixed_goal_skull"),
    ]
    paired_comparisons: dict[str, dict[str, Any]] = {}
    for pair_idx, (pair_key, reg_a, reg_b) in enumerate(pair_defs):
        paired_comparisons[pair_key] = {
            "regime_a": reg_a,
            "regime_b": reg_b,
            "metrics": {
                key: compute_paired_stats(
                    vals_a=flat[reg_a][key],
                    vals_b=flat[reg_b][key],
                    seeds=seeds,
                    higher_is_better=hib,
                    perm_seed=20260505 + pair_idx * 1000 + m_idx,
                )
                for m_idx, (key, _, hib) in enumerate(METRIC_SPECS)
            },
        }

    # Pooled elite-level Kumar UFR statistics across all seeds (exact N elites audited!)
    ufr_keys = (
        "num_nodes",
        "num_hidden_nodes",
        "num_enabled_conns",
        "max_depth",
        "total_hidden_neurons",
        "dense_num_parameters",
        "layerize_max_abs_diff",
        "num_novel_maps",
        "novel_map_fraction",
        "pca_active_hidden_sym_energy",
        "col_sweep_straightness",
        "col_sweep_mid_jitter",
        "col_sweep_min_id_retention",
        "col_sweep_sym_energy",
    )
    # The sweeps that change the picture, reported beside the all-sweep values. They enter no paired test.
    active_keys = (
        "col_sweep_num_active",
        "col_sweep_active_straightness",
        "col_sweep_active_mid_jitter",
        "col_sweep_active_min_id_retention",
        "col_sweep_active_sym_preservation",
    )
    pooled_ufr_elites: dict[str, Any] = {}
    for r in REGIME_ORDER:
        top5_all: list[dict[str, Any]] = []
        top1_all: list[dict[str, Any]] = []
        peak_all: list[dict[str, Any]] = []
        for s in seeds:
            ufr = per_seed_records[s][r]["ufr_audit"]
            top5_all.extend(ufr["top5_final_winners_per_genome"])
            top1_all.append(ufr["top1_final_winner"]["ufr"])
            peak_all.append(ufr["peak_archive_winner"]["ufr"])

        def _pool_summary(dicts: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(dicts)
            out: dict[str, Any] = {"n_elites": n}
            for uk in ufr_keys:
                arr = np.asarray([float(d[uk]) for d in dicts], dtype=np.float64)
                out[uk] = {
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
                    "std_pop": float(np.std(arr, ddof=0)) if n > 0 else 0.0,
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                }
            for uk in active_keys:
                arr = np.asarray([float(d.get(uk, float("nan"))) for d in dicts], dtype=np.float64)
                arr = arr[np.isfinite(arr)]  # an elite without an active sweep has no value
                out[uk] = {
                    "mean": float(np.mean(arr)) if arr.size else float("nan"),
                    "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                    "n": int(arr.size),
                }
            return out

        pooled_ufr_elites[r] = {
            "top5_final_elites": _pool_summary(top5_all),
            "top1_final_elites": _pool_summary(top1_all),
            "peak_archive_elites": _pool_summary(peak_all),
        }

    # Aggregate 100-generation curves (mean ± SD across seeds)
    curve_keys = (
        "winner_margin_mean",
        "winner_margin_max",
        "winner_pos_frac",
        "winner_skull_mean",
        "winner_skull_max",
        "cum_distinct_concepts_pos",
        "cum_distinct_concepts_all",
        "pop_mean_nodes",
        "pop_mean_conns",
        "pop_mean_depth",
        "revisit_rate",
        "aleatoric_mean",
    )
    mean_curves: dict[str, dict[str, Any]] = {}
    for r in REGIME_ORDER:
        n_gens = len(per_seed_records[seeds[0]][r]["curves"])
        gens = [int(per_seed_records[seeds[0]][r]["curves"][g]["gen"]) for g in range(n_gens)]
        reg_curves: dict[str, Any] = {"gens": gens}
        for ck in curve_keys:
            mat = np.asarray(
                [[float(per_seed_records[s][r]["curves"][g][ck]) for g in range(n_gens)] for s in seeds],
                dtype=np.float64,
            )
            reg_curves[ck] = {
                "mean": mat.mean(axis=0).tolist(),
                "std": (mat.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(n_gens)).tolist(),
            }
        mean_curves[r] = reg_curves

    # Key raw-float texture-exploit / jitter ratios across regimes
    key_ratios: dict[str, Any] = {}
    for metric_key in (
        "ufr_top1_col_mid_jitter",
        "ufr_top5_col_mid_jitter",
        "ufr_peak_col_mid_jitter",
        "top1_raw_dinov2_jitter_var",
        "top1_raw_clip_jitter_var",
        "positive_margin_pct",
        "dinov2_archive_effective_rank",
        "final_pop_mean_nodes",
        "final_pop_mean_conns",
    ):
        m_r1 = per_regime_stats["pure_epistemic"][metric_key]["mean"]
        m_r2 = per_regime_stats["broad_semantic_efe"][metric_key]["mean"]
        m_r3 = per_regime_stats["fixed_goal_skull"][metric_key]["mean"]
        key_ratios[metric_key] = {
            "r2_over_r1": float(m_r2 / m_r1) if abs(m_r1) > 1e-12 else None,
            "r3_over_r1": float(m_r3 / m_r1) if abs(m_r1) > 1e-12 else None,
            "r3_over_r2": float(m_r3 / m_r2) if abs(m_r2) > 1e-12 else None,
            "r2_over_r3": float(m_r2 / m_r3) if abs(m_r3) > 1e-12 else None,
        }

    return {
        "seeds": list(seeds),
        "std_convention": "sample_ddof_1",
        "per_regime": per_regime_stats,
        "paired_comparisons": paired_comparisons,
        "pooled_ufr_elites": pooled_ufr_elites,
        "mean_curves": mean_curves,
        "key_raw_float_ratios": key_ratios,
    }


def save_multiseed_csv(stats: dict[str, Any], csv_path: Path) -> None:
    """Write complete 5-seed summary table and paired tests to CSV (exact raw floats)."""
    seeds = stats["seeds"]
    per_reg = stats["per_regime"]
    paired = stats["paired_comparisons"]

    headers = ["metric", "display_name", "higher_is_better"]
    for r in REGIME_ORDER:
        tag = {"pure_epistemic": "R1", "broad_semantic_efe": "R2", "fixed_goal_skull": "R3"}[r]
        headers.extend([f"{tag}_mean", f"{tag}_std", f"{tag}_min", f"{tag}_max"])
        for s in seeds:
            headers.append(f"{tag}_s{s}")
    for pkey, ptag in (
        ("broad_vs_pure", "R2_vs_R1"),
        ("broad_vs_fixed", "R2_vs_R3"),
        ("pure_vs_fixed", "R1_vs_R3"),
    ):
        headers.extend(
            [
                f"{ptag}_mean_diff",
                f"{ptag}_ratio",
                f"{ptag}_wins_a_gt_b",
                f"{ptag}_wins_b_gt_a",
                f"{ptag}_ties",
                f"{ptag}_perm_p_2s",
                f"{ptag}_ci95_diff_lo",
                f"{ptag}_ci95_diff_hi",
            ]
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for key, display, hib in METRIC_SPECS:
            row: list[Any] = [
                key,
                display,
                "" if hib is None else ("higher" if hib else "lower"),
            ]
            for r in REGIME_ORDER:
                st = per_reg[r][key]
                row.extend([st["mean"], st["std"], st["min"], st["max"]])
                for s in seeds:
                    row.append(st["per_seed"][str(s)])
            for pkey in ("broad_vs_pure", "broad_vs_fixed", "pure_vs_fixed"):
                ps = paired[pkey]["metrics"][key]
                row.extend(
                    [
                        ps["mean_diff"],
                        "" if ps["ratio_of_means"] is None else ps["ratio_of_means"],
                        ps["wins_a_gt_b"],
                        ps["wins_b_gt_a"],
                        ps["ties"],
                        ps["perm_p_two_sided"],
                        ps["ci95_diff"][0],
                        ps["ci95_diff"][1],
                    ]
                )
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Stage 4: Publication Figures (Single-Seed & 5-Seed Modes)
# ---------------------------------------------------------------------------


def save_three_regimes_gallery(
    runs: list[RegimeRunOutput],
    ufr_results: dict[str, dict[str, Any]],
    device: torch.device,
    save_path: Path,
    render_size: int = 256,
) -> dict[str, list[dict[str, Any]]]:
    """Create crisp 3x5 high-res (256x256) gallery comparing all 3 regimes for a single seed."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    cfg_hi = CPPNConfig(render_size=render_size, color_mode="hsv")
    renderer_hi = CPPNRenderer(cfg_hi, device=device)

    seed_val = runs[0].summary.get("seed", 42)
    fig, axes = plt.subplots(3, 5, figsize=(20.5, 13.5), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Phase 9 Controlled 3-Regime Comparison (Seed {seed_val}, 100 Gens, HSV CPPN-NEAT, {render_size}×{render_size} Renders)\n"
        "Col 1 = Final-Gen Top Winner (Kumar-Exact UFR Audited)  |  Cols 2–5 = Top Diverse Discoveries Across Run",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=0.975,
    )

    gallery_manifest: dict[str, list[dict[str, Any]]] = {}

    for r_idx, run in enumerate(runs):
        accent = REGIME_COLORS.get(run.key, "#333333")
        ufr = ufr_results[run.key]
        items_meta, item_genomes = _select_gallery_items_for_run(run, ufr)
        imgs = renderer_hi.render_batch(item_genomes, render_size=render_size)

        for c_idx, (it, g) in enumerate(zip(items_meta, item_genomes)):
            ax = axes[r_idx, c_idx]
            ax.imshow(tensor_to_uint8(imgs[c_idx]))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent if c_idx == 0 else "#999999")
                sp.set_linewidth(3.0 if c_idx == 0 else 1.2)

            ax.set_title(
                f"{it['role']} (g{it['gen']}) | \"{it['best_obj']}\" ({it['max_obj_sim']:.3f})\n"
                f"Margin {it['margin']:+.3f} | Skull={it['skull_sim']:.3f} | {g.num_nodes}N/{g.num_enabled_conns}E/D{g.max_depth}",
                fontsize=8.5,
                fontweight="bold" if c_idx == 0 else "normal",
                color=accent if c_idx == 0 else "#111111",
                pad=5,
            )
            if c_idx == 0:
                ax.set_ylabel(
                    run.title.replace(" (", "\n("),
                    fontsize=9.6,
                    fontweight="bold",
                    color=accent,
                    labelpad=8,
                )
        gallery_manifest[run.key] = items_meta

    fig.text(
        0.5,
        0.012,
        f"All three regimes share identical Gen-0 HSV CPPN population (seed={seed_val}, pop=48, M=12, 100 gens, jitter_views=1).  "
        "Thick colored border highlights the Final-Gen Top-1 Winner audited by Phase 8 LayerizedCPPN.",
        ha="center",
        fontsize=9.0,
        color="#444444",
    )
    fig.subplots_adjust(left=0.065, right=0.988, top=0.905, bottom=0.042, wspace=0.09, hspace=0.28)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="white")
    plt.close(fig)
    return gallery_manifest


def semantic_gallery_title(seeds: Sequence[int], render_size: int, generations: int) -> str:
    """Title of the multi-seed three-regime gallery, built from the seeds actually shown."""
    seed_str = ", ".join(str(s) for s in seeds)
    return (
        f"Phase 9 ({len(seeds)} Seeds): Peak-Archive Elites Across All 3 Regimes ({seed_str})\n"
        f"{generations} Gens, HSV CPPN-NEAT, {render_size}×{render_size} Renders  |  "
        'R1 & R2 = Peak Objectness Margin per Seed  |  R3 = Peak "Skull" CLIP Cosine per Seed'
    )


def save_multiseed_three_regimes_gallery(
    per_seed_records: dict[int, dict[str, dict[str, Any]]],
    per_seed_genomes: dict[int, dict[str, dict[str, Any]]],
    seeds: Sequence[int],
    device: torch.device,
    save_path: Path,
    render_size: int = 384,
    generations: int = 100,
) -> dict[str, list[dict[str, Any]]]:
    """Create crisp 3×N high-res best-per-seed gallery across all seeds for R1/R2/R3."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    cfg_hi = CPPNConfig(render_size=render_size, color_mode="hsv")
    renderer_hi = CPPNRenderer(cfg_hi, device=device)

    n_cols = len(seeds)
    fig, axes = plt.subplots(3, n_cols, figsize=(4.15 * n_cols + 1.2, 13.8), dpi=160)
    if n_cols == 1:
        axes = np.asarray(axes).reshape(3, 1)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        semantic_gallery_title(seeds, render_size, generations),
        fontsize=12.8,
        fontweight="bold",
        color="#111111",
        y=0.978,
    )

    row_labels = {
        "pure_epistemic": "R1: Pure Epistemic\nEFE (λ_prag = 0)",
        "broad_semantic_efe": "R2: Broad Goal-Free\nSemantic EFE (λ = 1.0)",
        "fixed_goal_skull": 'R3: Fixed-Goal\n"Seek a Skull" (λ_epi = 0)',
    }

    manifest: dict[str, list[dict[str, Any]]] = {}

    for r_idx, reg_key in enumerate(REGIME_ORDER):
        accent = REGIME_COLORS[reg_key]
        row_genomes = [per_seed_genomes[s][reg_key]["peak_archive"] for s in seeds]
        imgs = renderer_hi.render_batch(row_genomes, render_size=render_size)
        manifest_row: list[dict[str, Any]] = []

        for c_idx, seed_val in enumerate(seeds):
            ax = axes[r_idx, c_idx]
            ax.imshow(tensor_to_uint8(imgs[c_idx]))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(2.4)

            rec = per_seed_records[seed_val][reg_key]
            pk_sem = rec["ufr_audit"]["peak_archive_winner"]["semantic"]
            pk_ufr = rec["ufr_audit"]["peak_archive_winner"]["ufr"]
            rev = float(rec["summary"]["mean_revisit_rate_late"])

            ax.set_title(
                f"Seed {seed_val} (g{pk_sem['gen']}) | \"{pk_sem['best_obj']}\" ({pk_sem['max_obj_sim']:.3f})\n"
                f"Margin {pk_sem['objectness_margin']:+.3f} | Skull={pk_sem['skull_sim']:.3f} | "
                f"{pk_ufr['num_nodes']}N/{pk_ufr['num_enabled_conns']}E | Rev={rev*100:.0f}%",
                fontsize=8.3,
                fontweight="bold",
                color="#111111",
                pad=6,
            )
            if c_idx == 0:
                ax.set_ylabel(
                    row_labels[reg_key],
                    fontsize=10.0,
                    fontweight="bold",
                    color=accent,
                    labelpad=10,
                )

            manifest_row.append(
                {
                    "seed": int(seed_val),
                    "gen": int(pk_sem["gen"]),
                    "genome_id": int(pk_ufr["genome_id"]),
                    "best_obj": str(pk_sem["best_obj"]),
                    "max_obj_sim": float(pk_sem["max_obj_sim"]),
                    "objectness_margin": float(pk_sem["objectness_margin"]),
                    "skull_sim": float(pk_sem["skull_sim"]),
                    "num_nodes": int(pk_ufr["num_nodes"]),
                    "num_conns": int(pk_ufr["num_enabled_conns"]),
                    "max_depth": int(pk_ufr["max_depth"]),
                    "late_revisit_rate": rev,
                }
            )
        manifest[reg_key] = manifest_row

    fig.text(
        0.5,
        0.011,
        f"Each column shares an identical Gen-0 HSV CPPN population (pop=48, M=12, {generations} gens, jitter_views=1, cpu_bf16=True).  "
        'Rev = mean late revisit rate (Gens 20–99). Showing each seed\'s highest-"skull" genome in Row 3 tests fixed-goal recognizability without cherry-picking.',
        ha="center",
        fontsize=8.8,
        color="#444444",
    )
    fig.subplots_adjust(left=0.070, right=0.988, top=0.902, bottom=0.040, wspace=0.10, hspace=0.28)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor="white")
    plt.close(fig)
    return manifest


def save_ufr_vs_goal_comparison_figure(
    runs: list[RegimeRunOutput],
    ufr_results: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Create 2x4 publication figure for single-seed mode (backward compatible)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    seed_val = runs[0].summary.get("seed", 42)
    fig, axes = plt.subplots(2, 4, figsize=(20.2, 10.2), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Phase 9: Semantic Emergence vs. Kumar-Exact UFR/FER Internals Across 3 Active Inference Regimes (Seed {seed_val}, 100 Gens)",
        fontsize=14.0,
        fontweight="bold",
        color="#111111",
        y=0.97,
    )

    def _style_ax(ax: plt.Axes, title: str, ylabel: str, xlabel: str = "") -> None:
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8, color="#111111")
        ax.set_ylabel(ylabel, fontsize=8.6)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax = axes[0, 0]
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, zorder=1)
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        mean_m = [c["winner_margin_mean"] for c in run.gen_curves]
        max_m = [c["winner_margin_max"] for c in run.gen_curves]
        col = REGIME_COLORS[run.key]
        ax.plot(gens, mean_m, color=col, linewidth=2.0, label=REGIME_LINE_NAMES[run.key])
        ax.plot(gens, max_m, color=col, linewidth=1.0, linestyle="--", alpha=0.55)
    _style_ax(ax, "(a) Winner Objectness Margin (↑)", "Mean (solid) / Max (dashed)", "Generation")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, framealpha=0.9)

    ax = axes[0, 1]
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        pos_c = [c["cum_distinct_concepts_pos"] for c in run.gen_curves]
        all_c = [c["cum_distinct_concepts_all"] for c in run.gen_curves]
        col = REGIME_COLORS[run.key]
        ax.plot(gens, pos_c, color=col, linewidth=2.1, label=f"{REGIME_LINE_NAMES[run.key]} (m>0)")
        ax.plot(gens, all_c, color=col, linewidth=1.0, linestyle=":", alpha=0.6)
    ax.set_ylim(0, len(OBJECT_PROMPTS) + 1)
    _style_ax(ax, "(b) Distinct Concepts Discovered (↑)", "Cum. Concepts (solid: margin>0)", "Generation")

    ax = axes[0, 2]
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        s_max = [c["winner_skull_max"] for c in run.gen_curves]
        s_mean = [c["winner_skull_mean"] for c in run.gen_curves]
        col = REGIME_COLORS[run.key]
        ax.plot(gens, s_max, color=col, linewidth=2.0, label=REGIME_LINE_NAMES[run.key])
        ax.plot(gens, s_mean, color=col, linewidth=1.0, linestyle="--", alpha=0.55)
    _style_ax(ax, '(c) "Skull" CLIP Cosine Similarity', "Max (solid) / Mean (dashed)", "Generation")

    ax = axes[0, 3]
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        nodes = [c["pop_mean_nodes"] for c in run.gen_curves]
        conns = [c["pop_mean_conns"] for c in run.gen_curves]
        col = REGIME_COLORS[run.key]
        ax.plot(gens, nodes, color=col, linewidth=2.0, label=f"{REGIME_LINE_NAMES[run.key]} (nodes)")
        ax.plot(gens, conns, color=col, linewidth=1.1, linestyle="--", alpha=0.6)
    _style_ax(ax, "(d) NEAT Complexity (Nodes / Edges)", "Nodes (solid) / Edges (dashed)", "Generation")

    xs = np.arange(len(runs), dtype=np.float64)
    xlabels = [REGIME_SHORT_NAMES[r.key] for r in runs]
    bar_cols = [REGIME_COLORS[r.key] for r in runs]

    def _draw_ufr_bars(
        ax: plt.Axes,
        metric_key: str,
        title: str,
        ylabel: str,
        fmt: str,
        ylim_top: float | None = None,
    ) -> None:
        means = [float(ufr_results[r.key]["top5_final_winners_summary"][metric_key]["mean"]) for r in runs]
        stds = [float(ufr_results[r.key]["top5_final_winners_summary"][metric_key]["std"]) for r in runs]
        top1s = [float(ufr_results[r.key]["top1_final_winner"]["ufr"][metric_key]) for r in runs]

        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=4,
            width=0.55,
            color=bar_cols,
            alpha=0.86,
            edgecolor="#222222",
            linewidth=0.9,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
        ax.scatter(
            xs,
            top1s,
            marker="D",
            s=46,
            color="white",
            edgecolor="#111111",
            linewidth=1.2,
            zorder=6,
            label="Top-1 Final Winner",
        )
        top_v = max([m + s for m, s in zip(means, stds)] + top1s + [1e-6])
        y_hi = ylim_top if ylim_top is not None else top_v * 1.34
        ax.set_ylim(0.0, y_hi)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8.3, fontweight="bold")
        _style_ax(ax, title, ylabel)
        for bar, m_v, s_v, t1 in zip(bars, means, stds, top1s):
            lbl_y = max(m_v + s_v, t1) + y_hi * 0.03
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                lbl_y,
                f"{fmt.format(m_v)}\n(T1:{fmt.format(t1)})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#111111",
            )

    _draw_ufr_bars(axes[1, 0], "num_novel_maps", "(e) Layerized Novel Latent Maps (|ρ|≤0.98)", "Unique Non-Constant Maps", "{:.1f}")
    _draw_ufr_bars(axes[1, 1], "pca_active_hidden_sym_energy", "(f) PCA Hidden Symmetry Energy L_sym (↓)", "Variance-Norm. Asymmetry", "{:.3f}")
    _draw_ufr_bars(axes[1, 2], "col_sweep_straightness", "(g) Layer-Column Sweep Straightness (↑)", "DINOv2 Geodesic Efficiency", "{:.3f}", ylim_top=0.60)
    _draw_ufr_bars(axes[1, 3], "col_sweep_mid_jitter", "(h) Layer-Column Mid-Sweep Jitter (↓)", "Spatial Jitter Var. (DINOv2)", "{:.4f}")
    axes[1, 0].legend(fontsize=7.6, loc="upper left", frameon=True)

    fig.text(
        0.5,
        0.012,
        "Bottom row bars = Top-5 diverse Final-Gen winners Mean ± Std (Phase 8 LayerizedCPPN exact port, R=16 basis-agnostic column sweeps in [-1.5, +1.5]); "
        "◆ = Top-1 Final-Gen winner.",
        ha="center",
        fontsize=8.9,
        color="#444444",
    )
    fig.subplots_adjust(left=0.052, right=0.985, top=0.895, bottom=0.09, wspace=0.27, hspace=0.35)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor="white")
    plt.close(fig)


def save_multiseed_ufr_vs_goal_figure(
    stats: dict[str, Any],
    save_path: Path,
) -> None:
    """Create 3×4 publication figure for 5-seed benchmark (trajectories + bars ± 1 SD + seed dots)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    seeds = stats["seeds"]
    n_seeds = len(seeds)
    per_reg = stats["per_regime"]
    curves = stats["mean_curves"]
    pooled = stats["pooled_ufr_elites"]
    n_ufr_elites = int(pooled["pure_epistemic"]["top5_final_elites"]["n_elites"])

    fig, axes = plt.subplots(3, 4, figsize=(21.2, 14.4), dpi=160)
    fig.patch.set_facecolor("white")
    seed_str = ", ".join(str(s) for s in seeds)
    fig.suptitle(
        f"Phase 9 ({n_seeds}-Seed Benchmark): Semantic Emergence, Diversity & Kumar-Exact UFR/FER Across 3 Active Inference Regimes\n"
        f"Seeds [{seed_str}] × 100 Gens (pop=48, M=12, HSV 112×112, cpu_bf16=True)  |  Shading & Error Bars = ±1 SD (ddof=1), Circles = Individual Seeds",
        fontsize=13.2,
        fontweight="bold",
        color="#111111",
        y=0.978,
    )

    def _style_ax(ax: plt.Axes, title: str, ylabel: str, xlabel: str = "") -> None:
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8, color="#111111")
        ax.set_ylabel(ylabel, fontsize=8.6)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- Row 1: 100-Generation 5-Seed Mean ± 1 SD Trajectories ----
    ax = axes[0, 0]
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, zorder=1)
    for r in REGIME_ORDER:
        g = np.asarray(curves[r]["gens"], dtype=np.float64)
        mu = np.asarray(curves[r]["winner_margin_mean"]["mean"], dtype=np.float64)
        sd = np.asarray(curves[r]["winner_margin_mean"]["std"], dtype=np.float64)
        col = REGIME_COLORS[r]
        ax.plot(g, mu, color=col, linewidth=2.1, label=REGIME_LINE_NAMES[r])
        ax.fill_between(g, mu - sd, mu + sd, color=col, alpha=0.16)
    _style_ax(ax, "(a) Winner Objectness Margin (↑)", "Mean Margin (±1 SD)", "Generation")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, framealpha=0.92)

    ax = axes[0, 1]
    for r in REGIME_ORDER:
        g = np.asarray(curves[r]["gens"], dtype=np.float64)
        mu = np.asarray(curves[r]["cum_distinct_concepts_pos"]["mean"], dtype=np.float64)
        sd = np.asarray(curves[r]["cum_distinct_concepts_pos"]["std"], dtype=np.float64)
        col = REGIME_COLORS[r]
        ax.plot(g, mu, color=col, linewidth=2.1, label=REGIME_LINE_NAMES[r])
        ax.fill_between(g, np.maximum(0.0, mu - sd), mu + sd, color=col, alpha=0.16)
    ax.set_ylim(0, len(OBJECT_PROMPTS) + 1)
    _style_ax(ax, "(b) Cum. Positive-Margin Concepts (↑)", "Distinct Concepts (m > 0)", "Generation")

    ax = axes[0, 2]
    for r in REGIME_ORDER:
        g = np.asarray(curves[r]["gens"], dtype=np.float64)
        mu = np.asarray(curves[r]["winner_skull_max"]["mean"], dtype=np.float64)
        sd = np.asarray(curves[r]["winner_skull_max"]["std"], dtype=np.float64)
        col = REGIME_COLORS[r]
        ax.plot(g, mu, color=col, linewidth=2.1, label=REGIME_LINE_NAMES[r])
        ax.fill_between(g, mu - sd, mu + sd, color=col, alpha=0.16)
    _style_ax(ax, '(c) Peak "Skull" CLIP Cosine per Gen', 'Max cos(z_clip, "skull")', "Generation")

    ax = axes[0, 3]
    for r in REGIME_ORDER:
        g = np.asarray(curves[r]["gens"], dtype=np.float64)
        n_mu = np.asarray(curves[r]["pop_mean_nodes"]["mean"], dtype=np.float64)
        n_sd = np.asarray(curves[r]["pop_mean_nodes"]["std"], dtype=np.float64)
        e_mu = np.asarray(curves[r]["pop_mean_conns"]["mean"], dtype=np.float64)
        col = REGIME_COLORS[r]
        ax.plot(g, n_mu, color=col, linewidth=2.1, label=f"{REGIME_LINE_NAMES[r]}")
        ax.fill_between(g, n_mu - n_sd, n_mu + n_sd, color=col, alpha=0.15)
        ax.plot(g, e_mu, color=col, linewidth=1.2, linestyle="--", alpha=0.68)
    _style_ax(ax, "(d) NEAT Complexification (Nodes / Edges)", "Nodes (solid) / Edges (dashed)", "Generation")

    # ---- Rows 2 & 3: 5-Seed Summary Bars ± 1 SD + Individual Seed Markers ----
    xs = np.arange(len(REGIME_ORDER), dtype=np.float64)
    xlabels = [REGIME_SHORT_NAMES[r] for r in REGIME_ORDER]
    bar_cols = [REGIME_COLORS[r] for r in REGIME_ORDER]
    seed_offsets = np.linspace(-0.14, 0.14, num=max(1, n_seeds)) if n_seeds > 1 else np.array([0.0])

    def _draw_5seed_bars(
        ax: plt.Axes,
        metric_key: str,
        title: str,
        ylabel: str,
        fmt: str,
        overlay_top1_key: str | None = None,
        ylim_bottom: float = 0.0,
        ylim_top: float | None = None,
        suffix: str = "",
    ) -> None:
        means = [float(per_reg[r][metric_key]["mean"]) for r in REGIME_ORDER]
        stds = [float(per_reg[r][metric_key]["std"]) for r in REGIME_ORDER]
        vals_per_reg = [list(per_reg[r][metric_key]["values"]) for r in REGIME_ORDER]

        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=4.5,
            width=0.56,
            color=bar_cols,
            alpha=0.82,
            edgecolor="#222222",
            linewidth=0.95,
            error_kw={"elinewidth": 1.2, "ecolor": "#111111", "capthick": 1.1},
            zorder=3,
        )

        all_highs = [m + s for m, s in zip(means, stds)]
        for i, vals in enumerate(vals_per_reg):
            ax.scatter(
                xs[i] + seed_offsets,
                vals,
                s=34,
                color="white",
                edgecolor="#111111",
                linewidth=1.1,
                zorder=5,
                label="Individual Seed" if i == 0 else None,
            )
            all_highs.append(max(vals))

        top1_means: list[float] | None = None
        if overlay_top1_key is not None:
            top1_means = [float(per_reg[r][overlay_top1_key]["mean"]) for r in REGIME_ORDER]
            ax.scatter(
                xs,
                top1_means,
                marker="D",
                s=52,
                color="#f6c90e",
                edgecolor="#111111",
                linewidth=1.2,
                zorder=6,
                label="Top-1 Seed Mean",
            )
            all_highs.extend(top1_means)

        top_v = max(all_highs + [1e-6])
        y_hi = ylim_top if ylim_top is not None else top_v * 1.38
        ax.set_ylim(ylim_bottom, y_hi)
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8.1, fontweight="bold")
        _style_ax(ax, title, ylabel)

        for idx_b, (bar, m_v, s_v, vals) in enumerate(zip(bars, means, stds, vals_per_reg)):
            local_hi = max(m_v + s_v, max(vals))
            if top1_means is not None:
                local_hi = max(local_hi, top1_means[idx_b])
            lbl_y = local_hi + (y_hi - ylim_bottom) * 0.035
            if top1_means is not None:
                txt = f"{fmt.format(m_v)}{suffix}±{fmt.format(s_v)}\n(T1:{fmt.format(top1_means[idx_b])})"
            else:
                txt = f"{fmt.format(m_v)}{suffix}\n±{fmt.format(s_v)}{suffix}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                lbl_y,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#111111",
            )

    # Row 2: Semantic & Open-Ended Diversity (5 seeds)
    _draw_5seed_bars(
        axes[1, 0],
        "positive_margin_pct",
        "(e) Positive Objectness Yield (↑)",
        "% Winners with Margin > 0",
        "{:.1f}",
        suffix="%",
    )
    _draw_5seed_bars(
        axes[1, 1],
        "dinov2_archive_effective_rank",
        "(f) DINOv2 Archive Effective Rank (↑)",
        "Effective Rank (1,200 winners)",
        "{:.1f}",
    )
    _draw_5seed_bars(
        axes[1, 2],
        "clip_archive_effective_rank",
        "(g) CLIP Archive Effective Rank (↑)",
        "Effective Rank (1,200 winners)",
        "{:.1f}",
    )
    _draw_5seed_bars(
        axes[1, 3],
        "mean_revisit_rate_late",
        "(h) Late Revisit Rate, Gens 20–99 (↓)",
        "Fraction Revisited (cos ≥ 0.95)",
        "{:.3f}",
        ylim_top=1.18,
    )
    axes[1, 0].legend(fontsize=7.6, loc="upper right", frameon=True)

    # Row 3: Kumar LayerizedCPPN Internal UFR Audit (Top-5/seed -> N=25 elites/regime)
    _draw_5seed_bars(
        axes[2, 0],
        "ufr_top5_novel_map_pct",
        f"(i) Layerized Novel Map Fraction (↓, N={n_ufr_elites})",
        "% Unique Non-Constant Maps (|ρ|≤0.98)",
        "{:.1f}",
        suffix="%",
    )
    _draw_5seed_bars(
        axes[2, 1],
        "ufr_top5_pca_sym_energy",
        f"(j) PCA Hidden Symmetry Energy L_sym (↓, N={n_ufr_elites})",
        "Variance-Norm. Asymmetry",
        "{:.3f}",
    )
    _draw_5seed_bars(
        axes[2, 2],
        "ufr_top5_col_straightness",
        f"(k) Layer-Col Sweep Straightness (↑, N={n_ufr_elites})",
        "DINOv2 Geodesic Efficiency",
        "{:.3f}",
        ylim_top=0.52,
    )
    _draw_5seed_bars(
        axes[2, 3],
        "ufr_top5_col_mid_jitter",
        f"(l) Layer-Col Mid-Sweep Jitter (↓, N={n_ufr_elites})",
        "Spatial Jitter Var. (DINOv2)",
        "{:.4f}",
        overlay_top1_key="ufr_top1_col_mid_jitter",
    )
    axes[2, 3].legend(fontsize=7.2, loc="upper left", frameon=True)

    fig.text(
        0.5,
        0.010,
        f"Bars show {n_seeds}-seed Mean ± 1 SD (ddof=1); white circles show per-seed values ({seed_str}).  "
        f"Bottom row audits Kumar-exact LayerizedCPPN (R=16 basis-agnostic random column sweeps in [-1.5, +1.5]) across Top-5 diverse Final-Gen winners per seed (N={n_ufr_elites} elites/regime); gold ◆ in (l) = Top-1 seed mean.",
        ha="center",
        fontsize=8.7,
        color="#444444",
    )
    fig.subplots_adjust(left=0.048, right=0.988, top=0.912, bottom=0.068, wspace=0.25, hspace=0.38)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-Seed / Per-Regime Persistence & Resume
# ---------------------------------------------------------------------------


def _build_regime_components(
    regime_key: str,
    seed: int,
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    dinov2_encoder: DINOv2Encoder,
    clip_scorer: CLIPSemanticScorer,
    multi_encoder: MultiBackboneEncoder,
) -> tuple[str, ExperimentConfig, Any, Any, bool]:
    """Instantiate exact config, encoder, and observer for one (seed, regime_key)."""
    if regime_key == "pure_epistemic":
        cfg = build_base_config(
            exp_name="regime1_pure_epistemic",
            out_dir=out_dir,
            seed=seed,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            generations=args.generations,
            render_size=args.render_size,
            jitter_views=args.jitter_views,
            device=str(device),
        )
        obs = RffBlrObserver(
            embed_dim=dinov2_encoder.dim,
            num_features=cfg.observer.rff_dim,
            lengthscales=cfg.observer.rff_lengthscales,
            prior_precision=cfg.observer.prior_precision,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
            cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
            seed=seed,
            device=device,
        )
        return "Regime 1: Pure Epistemic EFE (λ_prag = 0)", cfg, dinov2_encoder, obs, False

    if regime_key == "broad_semantic_efe":
        cfg = build_base_config(
            exp_name="regime2_broad_semantic_efe",
            out_dir=out_dir,
            seed=seed,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            generations=args.generations,
            render_size=args.render_size,
            jitter_views=args.jitter_views,
            device=str(device),
        )
        obs = BroadSemanticEfeObserver(
            object_text_embeds=clip_scorer.object_text_embeds,
            abstract_text_embeds=clip_scorer.abstract_text_embeds,
            dino_dim=dinov2_encoder.dim,
            clip_dim=clip_scorer.dim,
            lambda_prag=args.lambda_prag,
            tau=args.tau,
            num_features=cfg.observer.rff_dim,
            lengthscales=cfg.observer.rff_lengthscales,
            prior_precision=cfg.observer.prior_precision,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
            cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
            seed=seed,
            device=device,
        )
        return (
            f"Regime 2: Broad Goal-Free Semantic EFE (λ_prag = {args.lambda_prag:.1f})",
            cfg,
            multi_encoder,
            obs,
            True,
        )

    if regime_key == "fixed_goal_skull":
        cfg = build_base_config(
            exp_name="regime3_fixed_goal_skull",
            out_dir=out_dir,
            seed=seed,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            generations=args.generations,
            render_size=args.render_size,
            jitter_views=args.jitter_views,
            device=str(device),
        )
        obs = FixedGoalClipObserver(
            target_text_embed=clip_scorer.skull_text_embed,
            target_label=SKULL_PROMPT,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
            device=device,
        )
        return (
            'Regime 3: Fixed-Goal Objective Search ("Seek a Skull")',
            cfg,
            clip_scorer,
            obs,
            False,
        )

    raise ValueError(f"Unknown regime_key: {regime_key!r}")


def _compute_run_fingerprint(args: argparse.Namespace, seed: int, regime_key: str) -> str:
    """Canonical SHA-256 fingerprint of effective hyperparameters for cache validation."""
    payload = {
        "seed": int(seed),
        "regime_key": str(regime_key),
        "pop_size": int(args.pop_size),
        "num_parents": int(args.num_parents),
        "generations": int(args.generations),
        "render_size": int(args.render_size),
        "jitter_views": int(args.jitter_views),
        "lambda_prag": float(args.lambda_prag),
        "tau": float(args.tau),
        "top_k_ufr": int(args.top_k_ufr),
        "ufr_sweeps": int(args.ufr_sweeps),
    }
    if getattr(args, "bar_elite_copies", False):  # only when set, so the fingerprints of stored runs do not change
        payload["bar_elite_copies"] = True
    return json_sha256(payload, compact=True)


def check_output_dir(output_dir: Path, bar_elite_copies: bool) -> None:
    """Refuse to mix runs with and without the elite-copy bar in one folder, since stale runs are overwritten."""
    for path in sorted((output_dir / "per_seed").glob("seed_*.json")):
        stored = bool(json.loads(path.read_text(encoding="utf-8")).get("run_config", {}).get("bar_elite_copies", False))
        if stored != bool(bar_elite_copies):
            raise SystemExit(
                f"{output_dir} holds runs with bar_elite_copies={stored}; choose another --output-dir for "
                f"bar_elite_copies={bool(bar_elite_copies)}."
            )


def save_winner_embeddings(run: RegimeRunOutput, path: Path) -> None:
    """Store the winners' DINOv2 and CLIP embeddings and generations, in archive order."""
    torch.save({"dinov2": run.winner_dino_embs, "clip": run.winner_clip_embs, "gens": list(run.winner_gens)}, path)


def _deserialize_saved_genomes(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize saved genome dicts/instances into live ``Genome`` objects."""
    def _to_genome(item: Any) -> Genome:
        return item if isinstance(item, Genome) else Genome.from_dict(item)

    return {
        "top1_final": _to_genome(raw["top1_final"]),
        "peak_archive": _to_genome(raw["peak_archive"]),
        "gallery_5": [_to_genome(g) for g in raw.get("gallery_5", [])],
    }


def _run_or_resume_seed_regime(
    seed: int,
    regime_key: str,
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    dinov2_encoder: DINOv2Encoder | None,
    clip_scorer: CLIPSemanticScorer | None,
    multi_encoder: MultiBackboneEncoder | None,
    ufr_renderer: CPPNRenderer | None,
) -> tuple[dict[str, Any], dict[str, Any], RegimeRunOutput | None]:
    """Execute or resume a single ``(seed, regime_key)`` run + UFR + raw jitter audit."""
    cache_dir = out_dir / "per_seed"
    cache_dir.mkdir(parents=True, exist_ok=True)
    json_cache = cache_dir / f"seed_{seed}_{regime_key}.json"
    pt_cache = cache_dir / f"seed_{seed}_{regime_key}_genomes.pt"
    expected_fp = _compute_run_fingerprint(args, seed, regime_key)
    allow_cache = bool(getattr(args, "resume", False) or getattr(args, "replot_only", False))

    if allow_cache and (not args.force) and json_cache.exists() and pt_cache.exists():
        rec = json.loads(json_cache.read_text(encoding="utf-8"))
        cached_fp = rec.get("config_fingerprint")
        if args.replot_only or cached_fp == expected_fp:
            print(
                f"[Resume] Loaded saved seed={seed} regime={regime_key} from {_repo_rel_posix(json_cache)}",
                flush=True,
            )
            saved_genomes = _deserialize_saved_genomes(
                safe_load_checkpoint(pt_cache, map_location="cpu")
            )
            return rec, saved_genomes, None
        print(
            f"[Cache Mismatch] Ignoring stale cache for seed={seed} regime={regime_key} "
            f"(cached_fp={cached_fp!r} != expected_fp={expected_fp!r}); recomputing.",
            flush=True,
        )

    if args.replot_only:
        raise FileNotFoundError(
            f"--replot-only requested, but cached result missing: {_repo_rel_posix(json_cache)}"
        )

    assert dinov2_encoder is not None
    assert clip_scorer is not None
    assert multi_encoder is not None
    assert ufr_renderer is not None

    title, cfg, encoder, observer, preseed_broad = _build_regime_components(
        regime_key=regime_key,
        seed=seed,
        args=args,
        out_dir=out_dir,
        device=device,
        dinov2_encoder=dinov2_encoder,
        clip_scorer=clip_scorer,
        multi_encoder=multi_encoder,
    )

    run = run_single_regime(
        regime_key=regime_key,
        title=title,
        cfg=cfg,
        encoder=encoder,
        observer=observer,
        dinov2_encoder=dinov2_encoder,
        clip_scorer=clip_scorer,
        out_dir=out_dir,
        preseed_broad=preseed_broad,
        bar_elite_copies=args.bar_elite_copies,
    )

    ufr = audit_regime_ufr(
        run=run,
        renderer=ufr_renderer,
        dinov2_encoder=dinov2_encoder,
        top_k_final=args.top_k_ufr,
        render_size=args.render_size,
        num_sweeps=args.ufr_sweeps,
        seed=seed,
    )

    top1_pop_idx = ufr["top1_final_winner"]["semantic"]["pop_idx"]
    peak_arch_idx = ufr["peak_archive_winner"]["semantic"]["archive_idx"]
    raw_jitter = audit_raw_jitter_and_shift(
        run=run,
        top1_pop_idx=top1_pop_idx,
        peak_arch_idx=peak_arch_idx,
        renderer=ufr_renderer,
        dinov2_encoder=dinov2_encoder,
        clip_scorer=clip_scorer,
        render_size=args.render_size,
        num_shift_views=5,
        max_shift_px=1.0,
        seed=seed,
    )
    print(
        f"    Raw Jitter (5-view ±0.5px): Top1 DINO={raw_jitter['top1_final']['raw_dinov2_jitter_var']:.5f}, "
        f"CLIP={raw_jitter['top1_final']['raw_clip_jitter_var']:.5f}, "
        f"MarginDrop={raw_jitter['top1_final']['clip_margin_shift_drop']:+.5f}",
        flush=True,
    )

    gallery_items, gallery_genomes = _select_gallery_items_for_run(run, ufr)

    rec = {
        "seed": int(seed),
        "regime_key": regime_key,
        "config_fingerprint": expected_fp,
        "run_config": {
            "pop_size": int(args.pop_size),
            "num_parents": int(args.num_parents),
            "generations": int(args.generations),
            "render_size": int(args.render_size),
            "jitter_views": int(args.jitter_views),
            "lambda_prag": float(args.lambda_prag),
            "tau": float(args.tau),
            "top_k_ufr": int(args.top_k_ufr),
            "ufr_sweeps": int(args.ufr_sweeps),
            "bar_elite_copies": bool(args.bar_elite_copies),
        },
        "summary": run.summary,
        "ufr_audit": ufr,
        "raw_jitter_audit": raw_jitter,
        "gallery_items": gallery_items,
        "curves": run.gen_curves,
    }
    saved_genomes = {
        "top1_final": run.final_population[top1_pop_idx].clone(),
        "peak_archive": run.winner_genomes[peak_arch_idx].clone(),
        "gallery_5": [g.clone() for g in gallery_genomes],
    }
    saved_genomes_serialized = {
        "top1_final": saved_genomes["top1_final"].to_dict(),
        "peak_archive": saved_genomes["peak_archive"].to_dict(),
        "gallery_5": [g.to_dict() for g in saved_genomes["gallery_5"]],
    }

    if args.bar_elite_copies:
        save_winner_embeddings(run, cache_dir / f"seed_{seed}_{regime_key}_winner_embeddings.pt")
    json_cache.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    torch.save(saved_genomes_serialized, pt_cache)
    print(
        f"  [Saved] {_repo_rel_posix(json_cache)} + {_repo_rel_posix(pt_cache)}",
        flush=True,
    )
    return rec, saved_genomes, run


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 9 Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER Experiment"
    )
    parser.add_argument("--seed", type=int, default=42, help="Single seed (when --seeds is omitted).")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Multi-seed list (e.g., --seeds 42 137 256 512 1024).",
    )
    add_seed_preset_argument(parser)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--gallery-render-size", type=int, default=384)
    parser.add_argument("--jitter-views", type=int, default=1)
    parser.add_argument("--lambda-prag", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--top-k-ufr", type=int, default=5, help="Diverse final-gen elites UFR-audited per seed/regime.")
    parser.add_argument("--ufr-sweeps", type=int, default=16, help="Random column sweeps per UFR-audited genome.")
    parser.add_argument(
        "--num-threads",
        "--threads",
        dest="num_threads",
        type=int,
        default=3,
        help="CPU intra-op thread count (sets OMP/MKL/OPENBLAS + torch.set_num_threads, interop=1).",
    )
    parser.add_argument(
        "--bar-elite-copies",
        action="store_true",
        help="Keep NEAT's unmutated elite copies out of scoring and selection in all three regimes.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=str,
        default=str(ROOT / "outputs" / "paper1" / "semantic_emergence"),
        help="Output directory (repo-relative or absolute).",
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="Skip Stage 1 audit of pre-existing outputs/paper1/hero_run archives.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse cached per_seed outputs whose hyperparameter fingerprint matches the current CLI args.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run seeds/regimes even if cached per_seed outputs already exist.",
    )
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Recompute stats/CSV/JSON and re-render figures from saved per_seed caches without re-running.",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    if device.type == "cpu":
        n_threads = max(1, int(args.num_threads))
        for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[env_key] = str(n_threads)
        torch.set_num_threads(n_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    check_output_dir(out_dir, args.bar_elite_copies)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.seed_preset:
        if args.seeds:
            raise ValueError("Pass either --seeds or --seed-preset, not both")
        presets = load_seed_presets()
        if args.seed_preset not in presets:
            raise ValueError(f"Unknown seed preset {args.seed_preset!r}; available: {sorted(presets)}")
        args.seeds = list(presets[args.seed_preset])
    seeds: list[int] = [int(s) for s in args.seeds] if args.seeds else [int(args.seed)]
    multi_seed_mode = args.seeds is not None or len(seeds) > 1

    t_all = time.perf_counter()
    print(
        f"[Phase 9] Starting {'multi-seed' if multi_seed_mode else 'single-seed'} run "
        f"(device={device}, threads={args.num_threads}, interop=1, cpu_bf16=True, "
        f"seeds={seeds}, pop={args.pop_size}, M={args.num_parents}, gens={args.generations}, "
        f"out={_repo_rel_posix(out_dir)})...",
        flush=True,
    )

    dinov2_encoder: DINOv2Encoder | None = None
    clip_scorer: CLIPSemanticScorer | None = None
    multi_encoder: MultiBackboneEncoder | None = None
    ufr_renderer: CPPNRenderer | None = None

    if not args.replot_only:
        dinov2_encoder = DINOv2Encoder(
            model_name="facebook/dinov2-small",
            device=device,
            pooling="cls",
            use_amp_bf16=True,
            cpu_bf16=True,
        )
        clip_scorer = CLIPSemanticScorer(
            model_name="openai/clip-vit-base-patch32",
            device=device,
            use_amp_bf16=True,
            cpu_bf16=True,
            tau=args.tau,
        )
        multi_encoder = MultiBackboneEncoder(
            device=device,
            use_amp_bf16=True,
            cpu_bf16=True,
            dinov2_encoder=dinov2_encoder,
            clip_encoder=clip_scorer,
        )
        ufr_renderer = CPPNRenderer(
            CPPNConfig(render_size=args.render_size, color_mode="hsv"),
            device=device,
        )

    # Optional Stage 1 archive audit (default on for single-seed unless --skip-stage1; skipped in --replot-only)
    archive_audit: dict[str, Any] | None = None
    if (not args.skip_stage1) and (not args.replot_only) and (not multi_seed_mode):
        assert clip_scorer is not None
        archive_audit = audit_existing_pure_efe_archives(
            clip_scorer=clip_scorer,
            device=device,
            render_size=args.render_size,
            out_dir=out_dir,
        )

    # Run (or resume) all seeds × 3 regimes
    per_seed_records: dict[int, dict[str, dict[str, Any]]] = {}
    per_seed_genomes: dict[int, dict[str, dict[str, Any]]] = {}
    single_seed_runs: list[RegimeRunOutput] = []

    for s_idx, seed_val in enumerate(seeds):
        print(
            f"\n==================== SEED {seed_val} ({s_idx + 1}/{len(seeds)}) ====================",
            flush=True,
        )
        per_seed_records[seed_val] = {}
        per_seed_genomes[seed_val] = {}
        for reg_key in REGIME_ORDER:
            rec, saved_g, run_obj = _run_or_resume_seed_regime(
                seed=seed_val,
                regime_key=reg_key,
                args=args,
                out_dir=out_dir,
                device=device,
                dinov2_encoder=dinov2_encoder,
                clip_scorer=clip_scorer,
                multi_encoder=multi_encoder,
                ufr_renderer=ufr_renderer,
            )
            per_seed_records[seed_val][reg_key] = rec
            per_seed_genomes[seed_val][reg_key] = saved_g
            if run_obj is not None and not multi_seed_mode:
                single_seed_runs.append(run_obj)

    # Stage 4: Figures, Statistics, CSV, JSON
    gallery_path = out_dir / "three_regimes_gallery.png"
    comparison_path = out_dir / "ufr_vs_goal_comparison.png"
    summary_path = out_dir / "summary.json"
    csv_path = out_dir / "summary.csv"

    if multi_seed_mode:
        print("\n[Stage 4] Computing 5-seed statistics, paired tests, CSV, and publication figures...", flush=True)
        stats = compute_multiseed_statistics(per_seed_records, seeds)
        save_multiseed_csv(stats, csv_path)

        gallery_manifest = save_multiseed_three_regimes_gallery(
            per_seed_records=per_seed_records,
            per_seed_genomes=per_seed_genomes,
            seeds=seeds,
            device=device,
            save_path=gallery_path,
            render_size=args.gallery_render_size,
            generations=args.generations,
        )
        save_multiseed_ufr_vs_goal_figure(
            stats=stats,
            save_path=comparison_path,
        )

        # Sum actual evolution wall times across all seeds/regimes + current script wall time
        sum_evo_wall_s = float(
            sum(
                per_seed_records[s][r]["summary"]["wall_time_s"]
                for s in seeds
                for r in REGIME_ORDER
            )
        )
        total_wall_s = time.perf_counter() - t_all

        # Build compact repo-relative payload (all raw floats preserved!)
        per_seed_payload = {
            str(s): {
                r: {
                    "summary": per_seed_records[s][r]["summary"],
                    "ufr_audit": per_seed_records[s][r]["ufr_audit"],
                    "raw_jitter_audit": per_seed_records[s][r]["raw_jitter_audit"],
                    "gallery_items": per_seed_records[s][r]["gallery_items"],
                    "curves": per_seed_records[s][r]["curves"],
                }
                for r in REGIME_ORDER
            }
            for s in seeds
        }

        # C10: Under --replot-only, preserve existing saved summary config if present
        # instead of overwriting with current CLI defaults.
        existing_summary_path = out_dir / "summary.json"
        saved_cfg_block: dict[str, Any] | None = None
        if args.replot_only and existing_summary_path.exists():
            try:
                saved_cfg_block = json.loads(
                    existing_summary_path.read_text(encoding="utf-8")
                ).get("config")
            except Exception:
                saved_cfg_block = None

        payload: dict[str, Any] = {
            "experiment": "Phase 9 Multi-Seed Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER",
            "config": saved_cfg_block if isinstance(saved_cfg_block, dict) else {
                "seeds": seeds,
                "num_seeds": len(seeds),
                "pop_size": args.pop_size,
                "num_parents": args.num_parents,
                "generations": args.generations,
                "render_size": args.render_size,
                "gallery_render_size": args.gallery_render_size,
                "color_mode": "hsv",
                "cpu_bf16": True,
                "jitter_views": args.jitter_views,
                "lambda_prag": args.lambda_prag,
                "tau": args.tau,
                "bar_elite_copies": bool(args.bar_elite_copies),
                "top_k_ufr_per_seed": args.top_k_ufr,
                "ufr_elites_per_regime_total": args.top_k_ufr * len(seeds),
                "ufr_sweeps": args.ufr_sweeps,
                "num_threads": args.num_threads,
                "interop_threads": 1,
                "output_dir": _repo_rel_posix(out_dir),
                "object_prompts": list(OBJECT_PROMPTS),
                "object_short_labels": list(OBJECT_SHORT_LABELS),
                "abstract_prompts": list(ABSTRACT_PROMPTS),
                "skull_prompt": SKULL_PROMPT,
            },
            "artifacts": {
                "summary_json": _repo_rel_posix(summary_path),
                "summary_csv": _repo_rel_posix(csv_path),
                "three_regimes_gallery": _repo_rel_posix(gallery_path),
                "ufr_vs_goal_comparison": _repo_rel_posix(comparison_path),
            },
            "total_script_wall_time_s": float(total_wall_s),
            "sum_evolution_wall_time_s": sum_evo_wall_s,
            "aggregate_stats": stats,
            "gallery_manifest": gallery_manifest,
            "per_seed": per_seed_payload,
        }
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # Concise console summary of headline Table A5 metrics
        pr = stats["per_regime"]
        print("\n[Phase 9 Multi-Seed Summary]", flush=True)
        for key in (
            "mean_margin",
            "positive_margin_pct",
            "distinct_concepts_positive",
            "max_skull_sim",
            "dinov2_archive_effective_rank",
            "clip_archive_effective_rank",
            "mean_revisit_rate_late",
            "final_pop_mean_nodes",
            "final_pop_mean_conns",
            "ufr_top5_novel_map_pct",
            "ufr_top5_col_straightness",
            "ufr_top5_col_mid_jitter",
            "ufr_top1_col_mid_jitter",
        ):
            r1 = pr["pure_epistemic"][key]
            r2 = pr["broad_semantic_efe"][key]
            r3 = pr["fixed_goal_skull"][key]
            print(
                f"  {key:32s} | R1={r1['mean']:8.4f}±{r1['std']:6.4f} | "
                f"R2={r2['mean']:8.4f}±{r2['std']:6.4f} | R3={r3['mean']:8.4f}±{r3['std']:6.4f}",
                flush=True,
            )
        print(
            f"\n[Phase 9] ALL DONE in {total_wall_s:.1f}s (evo sum {sum_evo_wall_s:.1f}s)! "
            f"Saved {_repo_rel_posix(summary_path)} & {_repo_rel_posix(csv_path)}",
            flush=True,
        )
    else:
        # Backward-compatible single-seed path
        seed_val = seeds[0]
        print("\n[Stage 4] Rendering single-seed publication figures & saving summary.json...", flush=True)
        if len(single_seed_runs) == 3:
            ufr_map = {r: per_seed_records[seed_val][r]["ufr_audit"] for r in REGIME_ORDER}
            gallery_manifest = save_three_regimes_gallery(
                runs=single_seed_runs,
                ufr_results=ufr_map,
                device=device,
                save_path=gallery_path,
                render_size=256,
            )
            save_ufr_vs_goal_comparison_figure(
                runs=single_seed_runs,
                ufr_results=ufr_map,
                save_path=comparison_path,
            )
        else:
            gallery_manifest = {
                r: per_seed_records[seed_val][r]["gallery_items"] for r in REGIME_ORDER
            }
            stats = compute_multiseed_statistics(per_seed_records, seeds)
            save_multiseed_three_regimes_gallery(
                per_seed_records=per_seed_records,
                per_seed_genomes=per_seed_genomes,
                seeds=seeds,
                device=device,
                save_path=gallery_path,
                render_size=256,
                generations=args.generations,
            )
            save_multiseed_ufr_vs_goal_figure(stats=stats, save_path=comparison_path)

        total_wall_s = time.perf_counter() - t_all
        payload = {
            "experiment": "Phase 9 Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER",
            "config": {
                "seed": seed_val,
                "pop_size": args.pop_size,
                "num_parents": args.num_parents,
                "generations": args.generations,
                "render_size": args.render_size,
                "color_mode": "hsv",
                "cpu_bf16": True,
                "jitter_views": args.jitter_views,
                "lambda_prag": args.lambda_prag,
                "tau": args.tau,
                "bar_elite_copies": bool(args.bar_elite_copies),
                "threads": args.num_threads,
                "output_dir": _repo_rel_posix(out_dir),
                "object_prompts": list(OBJECT_PROMPTS),
                "object_short_labels": list(OBJECT_SHORT_LABELS),
                "abstract_prompts": list(ABSTRACT_PROMPTS),
                "skull_prompt": SKULL_PROMPT,
            },
            "artifacts": {
                "summary_json": _repo_rel_posix(summary_path),
                "three_regimes_gallery": _repo_rel_posix(gallery_path),
                "ufr_vs_goal_comparison": _repo_rel_posix(comparison_path),
            },
            "total_wall_time_s": float(total_wall_s),
            "current_pure_efe_archive_audit": archive_audit,
            "regimes": {
                r: {
                    "summary": per_seed_records[seed_val][r]["summary"],
                    "ufr_audit": per_seed_records[seed_val][r]["ufr_audit"],
                    "raw_jitter_audit": per_seed_records[seed_val][r]["raw_jitter_audit"],
                    "gallery_items": gallery_manifest[r],
                    "curves": per_seed_records[seed_val][r]["curves"],
                }
                for r in REGIME_ORDER
            },
        }
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"\n[Phase 9] ALL DONE in {total_wall_s:.1f}s! Summary saved to {_repo_rel_posix(summary_path)}",
            flush=True,
        )


if __name__ == "__main__":
    main()

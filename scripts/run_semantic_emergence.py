"""Phase 9: Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER Experiment.

Executes all four empirical stages:
  1. Audits existing Pure-Epistemic EFE archives on disk (Hero 200-gen winner archive
     + checkpoints gen_0049/0099/0149/0199, Phase 4 RGB `full_rff_blr_seed42`, and
     Phase 7A HSV seeds 137 & 256) with frozen `openai/clip-vit-base-patch32`
     against 24 concrete object prompts vs. 6 abstract control prompts.
  2. Runs a controlled 3-regime 100-generation live experiment (seed=42, pop_size=48,
     M=12, render_size=112, HSV, cpu_bf16=True, jitter_views=1):
       - Regime 1: Pure Epistemic EFE (lambda_prag = 0, DINOv2 RFF-BLR)
       - Regime 2: Broad Goal-Free Semantic EFE (lambda_prag = 1.0, tau = 20.0,
                   DINOv2 BALD + target-free 24-object vs. 6-abstract CLIP log-sum-exp)
       - Regime 3: Fixed-Goal Objective Search ("Seek a Skull", lambda_epistemic = 0,
                   CLIP cosine similarity to "a drawing of a skull")
  3. Runs Kumar-exact Phase 8 `LayerizedCPPN` internal UFR vs. FER audits
     (NEAT complexity, Novel Latent Maps |rho|<=0.98, PCA Hidden Symmetry Energy,
     Layer-Column Sweep Straightness & Mid-Sweep Spatial Jitter) on the top evolved
     genome (and top-5 final-gen winners mean ± std) of all 3 regimes.
  4. Saves publication-quality visual artifacts and JSON summary in
     `outputs/semantic_emergence/`:
       - `current_efe_semantic_audit.png`
       - `three_regimes_gallery.png`
       - `ufr_vs_goal_comparison.png`
       - `summary.json`
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
from efe_picbreeder.diagnostics.metrics import (
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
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
from efe_picbreeder.observer.rff_blr import RffBlrObserver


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
    # Backfill if strict deduplication returned fewer than k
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
# Stage 1: Audit Existing Pure-Epistemic EFE Archives on Disk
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
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    out_dir: Path = ROOT / "outputs" / "semantic_emergence",
) -> dict[str, Any]:
    """Audit all existing Pure-Epistemic EFE checkpoints and winner archives with CLIP."""
    print("[Stage 1] Auditing existing Pure-Epistemic EFE archives with frozen CLIP...")
    t0 = time.perf_counter()

    archive_specs: list[tuple[str, str, Path]] = [
        ("hero_winner_archive_200g", "winner_archive", ROOT / "outputs" / "hero_run"),
        ("hero_ckpt_gen0049", "checkpoint", ROOT / "outputs" / "hero_run" / "checkpoints" / "gen_0049.pt"),
        ("hero_ckpt_gen0099", "checkpoint", ROOT / "outputs" / "hero_run" / "checkpoints" / "gen_0099.pt"),
        ("hero_ckpt_gen0149", "checkpoint", ROOT / "outputs" / "hero_run" / "checkpoints" / "gen_0149.pt"),
        ("hero_ckpt_gen0199", "checkpoint", ROOT / "outputs" / "hero_run" / "checkpoints" / "gen_0199.pt"),
        (
            "phase4_rgb_rff_seed42_gen0099",
            "checkpoint",
            ROOT / "outputs" / "ablations" / "runs" / "full_rff_blr_seed42" / "checkpoints" / "gen_0099.pt",
        ),
        (
            "hsv_rff_seed137_gen0149",
            "checkpoint",
            ROOT / "outputs" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed137" / "checkpoints" / "gen_0149.pt",
        ),
        (
            "hsv_rff_seed256_gen0149",
            "checkpoint",
            ROOT / "outputs" / "ufr_forgetting" / "runs" / "full_rff_blr_hsv_seed256" / "checkpoints" / "gen_0149.pt",
        ),
    ]

    per_source_summaries: dict[str, Any] = {}
    all_candidates: list[ArchivedCandidate] = []
    all_clip_embs: list[torch.Tensor] = []

    # Cache renderers by (color_mode, activation_preset, radial_scale)
    renderer_cache: dict[tuple[str, str, float], CPPNRenderer] = {}

    def _get_renderer(cfg: CPPNConfig) -> CPPNRenderer:
        key = (cfg.color_mode, cfg.activation_preset, float(cfg.radial_scale))
        if key not in renderer_cache:
            cfg_copy = dataclasses.replace(cfg, render_size=render_size)
            renderer_cache[key] = CPPNRenderer(cfg_copy, device=device)
        return renderer_cache[key]

    for label, kind, path in archive_specs:
        if not path.exists():
            print(f"  [skip] Missing {path}")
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

        # Best item in this source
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
            f"max_skull={summary['max_skull_sim']:.4f} | top_match={summary['best_margin_item']['best_obj']}"
        )

        # Pool deduplicated candidates (avoid double-counting hero_ckpt_* with winner_archive by source tag,
        # keep all so the global visual audit sees the very best pure-EFE images across every run)
        all_candidates.extend(cands)
        all_clip_embs.append(z_clip)

    if not all_clip_embs:
        elapsed = time.perf_counter() - t0
        print(
            "  [Stage 1] No local pure-epistemic archives found under outputs/; "
            "skipping archive audit cleanly (fresh-clone mode)."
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

    # Pick Top-8 diverse highest Objectness Margin + Top-4 diverse highest Skull similarity
    margin_order = torch.argsort(pooled_sem.objectness_margin, descending=True).tolist()
    top_margin_idxs = _select_diverse_indices(margin_order, pooled_z, k=8, max_cos=0.92)

    skull_order = torch.argsort(pooled_sem.skull_sim, descending=True).tolist()
    top_skull_idxs = _select_diverse_indices(skull_order, pooled_z, k=4, max_cos=0.92)

    # Save visual audit grid at crisp 256x256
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
    print(f"[Stage 1] Pure-Epistemic Archive Audit finished in {elapsed:.1f}s.")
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
    """Shared controlled configuration across all 3 regimes."""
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
            sigma0_sq=0.05,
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
            output_dir=str(out_dir / "runs"),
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
) -> RegimeRunOutput:
    """Execute one 100-generation evolutionary regime and capture full semantic + embedding telemetry."""
    print(f"\n[Stage 2] Running {title} ({regime_key})...")
    run_dir = out_dir / "runs" / f"{regime_key}_seed{cfg.evolution.seed}"

    # Pre-seed custom BroadSemanticEfeObserver with exact same trivial stimuli as RffBlrObserver
    runner = EvolutionRunner(
        cfg=cfg,
        encoder=encoder,
        observer=observer,
        run_dir=run_dir,
    )
    if preseed_broad and isinstance(observer, BroadSemanticEfeObserver):
        trivial_imgs = make_trivial_stimuli(
            render_size=cfg.cppn.render_size,
            device=runner.device,
            seed=cfg.evolution.seed,
        )
        trivial_batch = runner._encode_images(trivial_imgs)
        observer.preseed(trivial_batch)

    # Telemetry accumulators across all generations
    gen_curves: list[dict[str, Any]] = []
    winner_genomes: list[Genome] = []
    winner_gens: list[int] = []
    winner_scores: list[float] = []
    winner_dino_list: list[torch.Tensor] = []
    winner_clip_list: list[torch.Tensor] = []
    seen_concepts_all: set[str] = set()
    seen_concepts_pos: set[str] = set()

    final_state: dict[str, Any] = {}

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
        win_imgs = images[winner_idx]
        # Compute both DINOv2 and CLIP embeddings on the M=12 winners (fast ~40ms/gen)
        z_dino_w = dinov2_encoder.encode(win_imgs).detach().cpu()
        z_clip_w = clip_scorer.encode(win_imgs).detach().cpu()
        sem_w = clip_scorer.score_embeddings(z_clip_w)

        s_vec = scores.score.detach().float().cpu()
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
                "score_mean": float(s_vec.mean().item()),
                "score_max": float(s_vec.max().item()),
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
                f"  [{regime_key:16s} g{gen:02d}] margin={c['winner_margin_mean']:+.4f} "
                f"(max={c['winner_margin_max']:+.4f}, pos={c['winner_pos_frac']*100:4.0f}%) | "
                f"skull_max={c['winner_skull_max']:.3f} | concepts+={c['cum_distinct_concepts_pos']:2d} | "
                f"nodes={c['pop_mean_nodes']:.1f} conns={c['pop_mean_conns']:.1f}"
            )

    t0 = time.perf_counter()
    runner.run(verbose=False, on_generation_end=_on_gen_end)
    wall_s = time.perf_counter() - t0

    all_dino = torch.cat(winner_dino_list, dim=0)
    all_clip = torch.cat(winner_clip_list, dim=0)
    all_sem = clip_scorer.score_embeddings(all_clip)

    # Final-generation winner semantic stats
    final_win_idx = final_state["winner_idx"]
    final_sem: SemanticScoreBatch = final_state["sem"]
    final_win_clip = final_sem.clip_embeddings[final_win_idx]
    final_win_sem = clip_scorer.score_embeddings(final_win_clip)

    sem_sum = all_sem.summarize()
    final_sum = final_win_sem.summarize()
    last_curve = gen_curves[-1]

    summary = {
        "regime_key": regime_key,
        "title": title,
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
        "mean_revisit_rate_late": float(
            sum(c["revisit_rate"] for c in gen_curves[20:]) / max(1, len(gen_curves[20:]))
        ),
        "final_pop_mean_nodes": last_curve["pop_mean_nodes"],
        "final_pop_max_nodes": last_curve["pop_max_nodes"],
        "final_pop_mean_conns": last_curve["pop_mean_conns"],
        "final_pop_mean_depth": last_curve["pop_mean_depth"],
        "final_winner_mean_nodes": last_curve["winner_mean_nodes"],
        "final_winner_mean_conns": last_curve["winner_mean_conns"],
        "final_winner_mean_depth": last_curve["winner_mean_depth"],
    }
    print(
        f"  -> {title} DONE in {wall_s:.1f}s | MeanMargin={sem_sum['mean_margin']:+.4f} "
        f"(Max={sem_sum['max_margin']:+.4f}, Pos={sem_sum['positive_margin_frac']*100:.1f}%) | "
        f"Concepts+={sem_sum['distinct_concepts_positive']} | MaxSkull={sem_sum['max_skull_sim']:.4f} | "
        f"eRank(DINO/CLIP)={summary['dinov2_archive_effective_rank']:.1f}/{summary['clip_archive_effective_rank']:.1f}"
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
# Stage 3: Kumar-Exact UFR vs. FER Internal Representation Audit
# ---------------------------------------------------------------------------


def audit_regime_ufr(
    run: RegimeRunOutput,
    renderer: CPPNRenderer,
    dinov2_encoder: DINOv2Encoder,
    top_k_final: int = 5,
    render_size: int = 112,
    num_sweeps: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit Top-1 Final-Gen Winner, Top-5 Final-Gen Winners Mean±Std, and Peak-Archive Genome."""
    # Sort final-generation winners by the regime's own selection score (descending)
    sorted_win_idx = sorted(
        run.final_winner_indices,
        key=lambda i: float(run.final_scores[i].item()),
        reverse=True,
    )
    top1_pop_idx = sorted_win_idx[0]
    top1_genome = run.final_population[top1_pop_idx]

    print(
        f"  [UFR Audit] {run.key}: Top-1 final winner gid={top1_genome.genome_id} "
        f"({top1_genome.num_nodes}N/{top1_genome.num_enabled_conns}E/D={top1_genome.max_depth})..."
    )
    top1_audit = audit_genome_kumar_ufr(
        genome=top1_genome,
        renderer=renderer,
        dinov2_encoder=dinov2_encoder,
        render_size=render_size,
        num_sweeps=num_sweeps,
        seed=seed,
    )

    # Deduplicated Top-5 final-gen winners for robust mean ± std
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

    # Also audit the peak semantic genome across the entire 100-gen archive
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
        f"| PCA_Sym={top1_audit.pca_active_hidden_sym_energy:.3f} "
        f"| ColStr={top1_audit.col_sweep_straightness:.3f} "
        f"| ColJit={top1_audit.col_sweep_mid_jitter:.4f}"
    )
    print(
        f"    Top-{len(top5_audits)} Mean: Nodes={top5_summary['num_nodes']['mean']:.1f}, "
        f"Conns={top5_summary['num_enabled_conns']['mean']:.1f}, "
        f"NovelMaps={top5_summary['num_novel_maps']['mean']:.1f}, "
        f"PCA_Sym={top5_summary['pca_active_hidden_sym_energy']['mean']:.3f}, "
        f"ColStr={top5_summary['col_sweep_straightness']['mean']:.3f}, "
        f"ColJit={top5_summary['col_sweep_mid_jitter']['mean']:.4f}"
    )

    return {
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


# ---------------------------------------------------------------------------
# Stage 4: Publication Figures (Gallery + Curves/UFR Comparison)
# ---------------------------------------------------------------------------


def save_three_regimes_gallery(
    runs: list[RegimeRunOutput],
    ufr_results: dict[str, dict[str, Any]],
    device: torch.device,
    save_path: Path,
    render_size: int = 256,
) -> dict[str, list[dict[str, Any]]]:
    """Create crisp 3x5 high-res (256x256) gallery comparing all 3 regimes."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    cfg_hi = CPPNConfig(render_size=render_size, color_mode="hsv")
    renderer_hi = CPPNRenderer(cfg_hi, device=device)

    accents = {
        "pure_epistemic": "#1b9e77",
        "broad_semantic_efe": "#2b6cb0",
        "fixed_goal_skull": "#c0392b",
    }

    fig, axes = plt.subplots(3, 5, figsize=(20.5, 13.5), dpi=150)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Phase 9 Controlled 3-Regime Comparison (Seed 42, 100 Gens, HSV CPPN-NEAT, 256×256 Renders)\n"
        "Col 1 = Final-Gen Top Winner (Kumar-Exact UFR Audited)  |  Cols 2–5 = Top Diverse Discoveries Across Run",
        fontsize=13.5,
        fontweight="bold",
        color="#111111",
        y=0.975,
    )

    gallery_manifest: dict[str, list[dict[str, Any]]] = {}

    for r_idx, run in enumerate(runs):
        accent = accents.get(run.key, "#333333")
        ufr = ufr_results[run.key]
        top1_pop_idx = ufr["top1_final_winner"]["semantic"]["pop_idx"]
        top1_genome = run.final_population[top1_pop_idx]

        # Build list of 5 items: [Top-1 Final Winner] + [4 diverse archive discoveries]
        items: list[dict[str, Any]] = [
            {
                "role": "Final Top-1",
                "genome": top1_genome,
                "gen": run.gen_curves[-1]["gen"],
                "best_obj": run.final_sem.best_obj_short_labels[top1_pop_idx],
                "max_obj_sim": float(run.final_sem.max_obj_sim[top1_pop_idx].item()),
                "margin": float(run.final_sem.objectness_margin[top1_pop_idx].item()),
                "skull_sim": float(run.final_sem.skull_sim[top1_pop_idx].item()),
                "clip_emb": run.final_sem.clip_embeddings[top1_pop_idx],
            }
        ]

        if run.key == "fixed_goal_skull":
            rank_order = torch.argsort(run.winner_sem.skull_sim, descending=True).tolist()
            div_thresh = 0.94
        elif run.key == "broad_semantic_efe":
            # Prefer distinct object concepts with highest margin
            rank_order = torch.argsort(run.winner_sem.objectness_margin, descending=True).tolist()
            div_thresh = 0.90
        else:
            rank_order = torch.argsort(run.winner_sem.objectness_margin, descending=True).tolist()
            div_thresh = 0.91

        chosen_arch: list[int] = []
        used_embs: list[torch.Tensor] = [
            F.normalize(items[0]["clip_emb"].float(), p=2, dim=-1, eps=1e-12)
        ]
        used_concepts: set[str] = {items[0]["best_obj"]}

        # For Regime 2, first try picking distinct concepts with high margin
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

        # Fill remaining slots by visual diversity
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

        # Fallback if needed
        for idx in rank_order:
            if len(chosen_arch) >= 4:
                break
            if idx not in chosen_arch:
                chosen_arch.append(idx)

        for rank_i, a_idx in enumerate(chosen_arch):
            items.append(
                {
                    "role": f"Peak #{rank_i + 1}",
                    "genome": run.winner_genomes[a_idx],
                    "gen": int(run.winner_gens[a_idx]),
                    "best_obj": run.winner_sem.best_obj_short_labels[a_idx],
                    "max_obj_sim": float(run.winner_sem.max_obj_sim[a_idx].item()),
                    "margin": float(run.winner_sem.objectness_margin[a_idx].item()),
                    "skull_sim": float(run.winner_sem.skull_sim[a_idx].item()),
                }
            )

        manifest_row: list[dict[str, Any]] = []
        imgs = renderer_hi.render_batch([it["genome"] for it in items], render_size=render_size)
        for c_idx, it in enumerate(items):
            ax = axes[r_idx, c_idx]
            ax.imshow(tensor_to_uint8(imgs[c_idx]))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent if c_idx == 0 else "#999999")
                sp.set_linewidth(3.0 if c_idx == 0 else 1.2)

            g: Genome = it["genome"]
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
            manifest_row.append(
                {
                    "role": it["role"],
                    "gen": it["gen"],
                    "genome_id": int(g.genome_id),
                    "best_obj": it["best_obj"],
                    "max_obj_sim": it["max_obj_sim"],
                    "margin": it["margin"],
                    "skull_sim": it["skull_sim"],
                    "num_nodes": g.num_nodes,
                    "num_conns": g.num_enabled_conns,
                    "max_depth": g.max_depth,
                }
            )
        gallery_manifest[run.key] = manifest_row

    fig.text(
        0.5,
        0.012,
        "All three regimes share identical Gen-0 HSV CPPN population (seed=42, pop=48, M=12, 100 gens, jitter_views=1).  "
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


def save_ufr_vs_goal_comparison_figure(
    runs: list[RegimeRunOutput],
    ufr_results: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Create 2x4 publication figure: 100-gen evolutionary curves + Kumar-exact UFR bar charts."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
        }
    )

    colors = {
        "pure_epistemic": "#1b9e77",
        "broad_semantic_efe": "#2b6cb0",
        "fixed_goal_skull": "#c0392b",
    }
    short_names = {
        "pure_epistemic": "Pure Epistemic\nEFE (λ=0)",
        "broad_semantic_efe": "Broad Goal-Free\nSemantic EFE",
        "fixed_goal_skull": 'Fixed-Goal\n"Seek Skull"',
    }
    line_names = {
        "pure_epistemic": "Pure Epistemic EFE (λ=0)",
        "broad_semantic_efe": "Broad Goal-Free Semantic EFE (λ=1)",
        "fixed_goal_skull": 'Fixed-Goal "Seek a Skull"',
    }

    fig, axes = plt.subplots(2, 4, figsize=(20.2, 10.2), dpi=160)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Phase 9: Semantic Emergence vs. Kumar-Exact UFR/FER Internals Across 3 Active Inference Regimes (Seed 42, 100 Gens)",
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

    # ---- Top Row: 100-Generation Trajectories ----
    # (a) Winner Objectness Margin
    ax = axes[0, 0]
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=1.1, zorder=1)
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        mean_m = [c["winner_margin_mean"] for c in run.gen_curves]
        max_m = [c["winner_margin_max"] for c in run.gen_curves]
        col = colors[run.key]
        ax.plot(gens, mean_m, color=col, linewidth=2.0, label=line_names[run.key])
        ax.plot(gens, max_m, color=col, linewidth=1.0, linestyle="--", alpha=0.55)
    _style_ax(ax, "(a) Winner Objectness Margin (↑)", "Mean (solid) / Max (dashed)", "Generation")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, framealpha=0.9)

    # (b) Cumulative Distinct Concepts Discovered
    ax = axes[0, 1]
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        pos_c = [c["cum_distinct_concepts_pos"] for c in run.gen_curves]
        all_c = [c["cum_distinct_concepts_all"] for c in run.gen_curves]
        col = colors[run.key]
        ax.plot(gens, pos_c, color=col, linewidth=2.1, label=f"{line_names[run.key]} (m>0)")
        ax.plot(gens, all_c, color=col, linewidth=1.0, linestyle=":", alpha=0.6)
    ax.set_ylim(0, len(OBJECT_PROMPTS) + 1)
    _style_ax(ax, "(b) Distinct Concepts Discovered (↑)", "Cum. Concepts (solid: margin>0)", "Generation")

    # (c) "a drawing of a skull" Similarity
    ax = axes[0, 2]
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        s_max = [c["winner_skull_max"] for c in run.gen_curves]
        s_mean = [c["winner_skull_mean"] for c in run.gen_curves]
        col = colors[run.key]
        ax.plot(gens, s_max, color=col, linewidth=2.0, label=line_names[run.key])
        ax.plot(gens, s_mean, color=col, linewidth=1.0, linestyle="--", alpha=0.55)
    _style_ax(ax, '(c) "Skull" CLIP Cosine Similarity', "Max (solid) / Mean (dashed)", "Generation")

    # (d) NEAT Complexity (Nodes & Connections)
    ax = axes[0, 3]
    for run in runs:
        gens = [c["gen"] for c in run.gen_curves]
        nodes = [c["pop_mean_nodes"] for c in run.gen_curves]
        conns = [c["pop_mean_conns"] for c in run.gen_curves]
        col = colors[run.key]
        ax.plot(gens, nodes, color=col, linewidth=2.0, label=f"{line_names[run.key]} (nodes)")
        ax.plot(gens, conns, color=col, linewidth=1.1, linestyle="--", alpha=0.6)
    _style_ax(ax, "(d) NEAT Complexity (Nodes / Edges)", "Nodes (solid) / Edges (dashed)", "Generation")

    # ---- Bottom Row: Kumar-Exact LayerizedCPPN UFR Bar Charts ----
    # Each bar shows Top-5 Final-Gen Winners Mean ± Std, with a white diamond for Top-1 Final Winner!
    xs = np.arange(len(runs), dtype=np.float64)
    xlabels = [short_names[r.key] for r in runs]
    bar_cols = [colors[r.key] for r in runs]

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

    _draw_ufr_bars(
        axes[1, 0],
        "num_novel_maps",
        "(e) Layerized Novel Latent Maps (|ρ|≤0.98)",
        "Unique Non-Constant Maps",
        "{:.1f}",
    )
    _draw_ufr_bars(
        axes[1, 1],
        "pca_active_hidden_sym_energy",
        "(f) PCA Hidden Symmetry Energy L_sym (↓)",
        "Variance-Norm. Asymmetry",
        "{:.3f}",
    )
    _draw_ufr_bars(
        axes[1, 2],
        "col_sweep_straightness",
        "(g) Layer-Column Sweep Straightness (↑)",
        "DINOv2 Geodesic Efficiency",
        "{:.3f}",
        ylim_top=0.60,
    )
    _draw_ufr_bars(
        axes[1, 3],
        "col_sweep_mid_jitter",
        "(h) Layer-Column Mid-Sweep Jitter (↓)",
        "Spatial Jitter Var. (DINOv2)",
        "{:.4f}",
    )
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


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 9 Semantic Emergence & UFR/FER Experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--jitter-views", type=int, default=1)
    parser.add_argument("--lambda-prag", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=20.0)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "semantic_emergence"))
    args = parser.parse_args()

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(int(args.threads))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(
        f"[Phase 9] Initializing frozen encoders (device={device}, threads={args.threads}, cpu_bf16=True, "
        f"seed={args.seed}, pop={args.pop_size}, M={args.num_parents}, gens={args.generations})..."
    )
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

    # 1. Audit existing pure-epistemic archives on disk
    archive_audit = audit_existing_pure_efe_archives(
        clip_scorer=clip_scorer,
        device=device,
        render_size=args.render_size,
        out_dir=out_dir,
    )

    # 2. Run controlled 3-regime live experiment
    cfg1 = build_base_config(
        exp_name="regime1_pure_epistemic",
        out_dir=out_dir,
        seed=args.seed,
        pop_size=args.pop_size,
        num_parents=args.num_parents,
        generations=args.generations,
        render_size=args.render_size,
        jitter_views=args.jitter_views,
        device=str(device),
    )
    obs1 = RffBlrObserver(
        embed_dim=dinov2_encoder.dim,
        num_features=cfg1.observer.rff_dim,
        lengthscales=cfg1.observer.rff_lengthscales,
        prior_precision=cfg1.observer.prior_precision,
        sigma0_sq=cfg1.observer.sigma0_sq,
        alpha_jit=cfg1.encoder.alpha_jit,
        cholesky_refresh_interval=cfg1.observer.cholesky_refresh_interval,
        seed=args.seed,
        device=device,
    )
    run1 = run_single_regime(
        regime_key="pure_epistemic",
        title="Regime 1: Pure Epistemic EFE (λ_prag = 0)",
        cfg=cfg1,
        encoder=dinov2_encoder,
        observer=obs1,
        dinov2_encoder=dinov2_encoder,
        clip_scorer=clip_scorer,
        out_dir=out_dir,
        preseed_broad=False,
    )

    cfg2 = build_base_config(
        exp_name="regime2_broad_semantic_efe",
        out_dir=out_dir,
        seed=args.seed,
        pop_size=args.pop_size,
        num_parents=args.num_parents,
        generations=args.generations,
        render_size=args.render_size,
        jitter_views=args.jitter_views,
        device=str(device),
    )
    obs2 = BroadSemanticEfeObserver(
        object_text_embeds=clip_scorer.object_text_embeds,
        abstract_text_embeds=clip_scorer.abstract_text_embeds,
        dino_dim=dinov2_encoder.dim,
        clip_dim=clip_scorer.dim,
        lambda_prag=args.lambda_prag,
        tau=args.tau,
        num_features=cfg2.observer.rff_dim,
        lengthscales=cfg2.observer.rff_lengthscales,
        prior_precision=cfg2.observer.prior_precision,
        sigma0_sq=cfg2.observer.sigma0_sq,
        alpha_jit=cfg2.encoder.alpha_jit,
        cholesky_refresh_interval=cfg2.observer.cholesky_refresh_interval,
        seed=args.seed,
        device=device,
    )
    run2 = run_single_regime(
        regime_key="broad_semantic_efe",
        title=f"Regime 2: Broad Goal-Free Semantic EFE (λ_prag = {args.lambda_prag:.1f})",
        cfg=cfg2,
        encoder=multi_encoder,
        observer=obs2,
        dinov2_encoder=dinov2_encoder,
        clip_scorer=clip_scorer,
        out_dir=out_dir,
        preseed_broad=True,
    )

    cfg3 = build_base_config(
        exp_name="regime3_fixed_goal_skull",
        out_dir=out_dir,
        seed=args.seed,
        pop_size=args.pop_size,
        num_parents=args.num_parents,
        generations=args.generations,
        render_size=args.render_size,
        jitter_views=args.jitter_views,
        device=str(device),
    )
    obs3 = FixedGoalClipObserver(
        target_text_embed=clip_scorer.skull_text_embed,
        target_label=SKULL_PROMPT,
        sigma0_sq=cfg3.observer.sigma0_sq,
        alpha_jit=cfg3.encoder.alpha_jit,
        device=device,
    )
    run3 = run_single_regime(
        regime_key="fixed_goal_skull",
        title='Regime 3: Fixed-Goal Objective Search ("Seek a Skull")',
        cfg=cfg3,
        encoder=clip_scorer,
        observer=obs3,
        dinov2_encoder=dinov2_encoder,
        clip_scorer=clip_scorer,
        out_dir=out_dir,
        preseed_broad=False,
    )

    runs = [run1, run2, run3]

    # 3. Kumar-Exact Phase 8 LayerizedCPPN Internal UFR Audit across all 3 regimes
    print("\n[Stage 3] Running Kumar-exact LayerizedCPPN internal UFR audits across all 3 regimes...")
    ufr_renderer = CPPNRenderer(
        CPPNConfig(render_size=args.render_size, color_mode="hsv"),
        device=device,
    )
    ufr_results: dict[str, dict[str, Any]] = {}
    for run in runs:
        ufr_results[run.key] = audit_regime_ufr(
            run=run,
            renderer=ufr_renderer,
            dinov2_encoder=dinov2_encoder,
            top_k_final=5,
            render_size=args.render_size,
            num_sweeps=16,
            seed=args.seed,
        )

    # 4. Generate publication figures & summary.json
    print("\n[Stage 4] Rendering publication figures & saving summary.json...")
    gallery_manifest = save_three_regimes_gallery(
        runs=runs,
        ufr_results=ufr_results,
        device=device,
        save_path=out_dir / "three_regimes_gallery.png",
        render_size=256,
    )
    save_ufr_vs_goal_comparison_figure(
        runs=runs,
        ufr_results=ufr_results,
        save_path=out_dir / "ufr_vs_goal_comparison.png",
    )

    total_wall_s = time.perf_counter() - t_all
    payload: dict[str, Any] = {
        "experiment": "Phase 9 Semantic Emergence & Goal-Free vs. Fixed-Goal UFR/FER",
        "config": {
            "seed": args.seed,
            "pop_size": args.pop_size,
            "num_parents": args.num_parents,
            "generations": args.generations,
            "render_size": args.render_size,
            "color_mode": "hsv",
            "cpu_bf16": True,
            "jitter_views": args.jitter_views,
            "lambda_prag": args.lambda_prag,
            "tau": args.tau,
            "threads": args.threads,
            "object_prompts": list(OBJECT_PROMPTS),
            "object_short_labels": list(OBJECT_SHORT_LABELS),
            "abstract_prompts": list(ABSTRACT_PROMPTS),
            "skull_prompt": SKULL_PROMPT,
        },
        "total_wall_time_s": float(total_wall_s),
        "current_pure_efe_archive_audit": archive_audit,
        "regimes": {
            run.key: {
                "summary": run.summary,
                "ufr_audit": ufr_results[run.key],
                "gallery_items": gallery_manifest[run.key],
                "curves": run.gen_curves,
            }
            for run in runs
        },
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Phase 9] ALL DONE in {total_wall_s:.1f}s! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()

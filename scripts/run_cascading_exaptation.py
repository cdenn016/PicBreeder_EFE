"""Phase 12C Experiment: Closed-Loop Cascading Exaptation vs. Matched-Budget Flat Branching.

Runs a strict matched-evaluation-budget head-to-head comparison (seed=42, ViT-B/32,
112x112, HSV, cpu_bf16=True, jitter_views=1, pop_size=48, M=12, torch threads=4):

  1. Treatment (``cascading_efe``):
     - 250 outer generations (12,000 evals) + up to 6 automatic 40-gen isolated
       ExaptationBurstRunner bursts (6 * 40 * 24 = 5,760 evals) = 17,760 total evals!
     - Automatic trigger whenever an unbursted niche crosses ``eot_margin >= 0.022``
       after warmup (gen >= 20), spaced by 20 outer gens cooldown.
     - Feeds polished burst elite back into BOTH global archive and next outer
       breeding population, tracking exact cross-concept ``ancestry_burst_tags``.

  2. Matched-Budget Control (``flat_branching``):
     - Exact same outer ``BranchingEvolutionRunner`` for 370 outer generations
       (370 * 48 = 17,760 total evals, 0 automatic bursts).

  3. Uniform Evaluation & Publication Visuals:
     - Evaluates BOTH final archives uniformly under the same 2-view EoT broad-64
       evaluator AND ``DetailAwareEoTCritic`` (ViT-B/32, 2-view EoT) + DINOv2/CLIP
       archive & niche-elite eRank + Kumar-exact ``LayerizedCPPN`` UFR audit on
       Top-3 elites of each run.
     - Renders:
       * ``outputs/phase12_cascading/cascading_vs_flat_512.png``
       * ``outputs/phase12_cascading/cascading_lineage_graph.png``
       * ``outputs/phase12_cascading/summary.json``

Usage:
    python scripts/run_cascading_exaptation.py
"""

from __future__ import annotations

import argparse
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
)
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticEfeObserver,
    _extract_clip_view_embeddings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "phase12_cascading"
DINOV2_MODEL = "facebook/dinov2-small"
CLIP_MODEL = "openai/clip-vit-base-patch32"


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
    output_dir: str = "outputs/phase12_cascading",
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
            sigma0_sq=0.05,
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
) -> dict[str, Any]:
    """Uniformly evaluate every niche's #1 elite under 2-view EoT broad-64 + DetailAwareEoTCritic."""
    seed_everything(eval_seed)

    concepts = sorted(archive.niches.keys())
    if not concepts:
        return {
            "num_niches_raw": 0,
            "num_niches_2v_positive": 0,
            "num_niches_detail_positive": 0,
            "per_niche": [],
            "top8_by_detail": [],
            "top8_by_broad": [],
            "niche_dino_erank": 0.0,
            "niche_clip_erank": 0.0,
        }

    top_entries: list[NicheEntry] = [archive.niches[c][0] for c in concepts if archive.niches[c]]
    genomes = [e.genome for e in top_entries]

    # Batch render and 2-view EoT encode with deterministic jitter
    images = renderer.render_batch(genomes, render_size=112)
    encoded = encoder.encode_with_jitter(images, num_views=1, max_shift_px=1.0)
    broad_det = broad_observer.score_detailed(encoded)
    clip_views = _extract_clip_view_embeddings(encoded, encoder.dino_dim, encoder.clip_dim)

    dino_embs = broad_det.dino_embeddings.detach().float().cpu()
    clip_embs = broad_det.clip_embeddings.detach().float().cpu()

    per_niche: list[dict[str, Any]] = []
    for idx, entry in enumerate(top_entries):
        concept = entry.concept_label
        if concept not in critics_cache:
            critics_cache[concept] = DetailAwareEoTCritic.from_clip(
                target_concept=concept,
                model_name=CLIP_MODEL,
                device="cpu",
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

        # Concept-specific margin on this niche's concept under broad-64
        broad_eot_margin = float(broad_det.eot_margin[idx].item())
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
                "num_conns": int(len(entry.genome.enabled_connections())),
                "max_depth": int(entry.genome.max_depth),
                "archive_eot_margin": float(entry.eot_margin),
                "uniform_eot_margin": broad_eot_margin,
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

    by_detail = sorted(per_niche, key=lambda d: (d["u_detail_eot"], d["uniform_eot_margin"]), reverse=True)
    by_broad = sorted(per_niche, key=lambda d: (d["uniform_eot_margin"], d["u_detail_eot"]), reverse=True)

    u_det_all = np.array([d["u_detail_eot"] for d in per_niche], dtype=np.float64)
    raw_det_all = np.array([d["raw_detail_margin"] for d in per_niche], dtype=np.float64)
    broad_m_all = np.array([d["uniform_eot_margin"] for d in per_niche], dtype=np.float64)
    broad_var_all = np.array([d["uniform_u_var"] for d in per_niche], dtype=np.float64)

    top8_det = by_detail[:8]
    top8_broad = by_broad[:8]

    return {
        "num_niches_raw": len(per_niche),
        "num_niches_2v_positive": int((broad_m_all > 0.0).sum()),
        "num_niches_detail_positive": int((u_det_all > 0.0).sum()),
        "archive_mean_eot_margin": float(broad_m_all.mean()),
        "archive_max_eot_margin": float(broad_m_all.max()),
        "archive_mean_u_var": float(broad_var_all.mean()),
        "archive_mean_u_detail_eot": float(u_det_all.mean()),
        "archive_max_u_detail_eot": float(u_det_all.max()),
        "archive_mean_raw_detail_margin": float(raw_det_all.mean()),
        "top8_by_detail_mean_u_detail_eot": float(np.mean([d["u_detail_eot"] for d in top8_det])),
        "top8_by_detail_mean_raw_detail_margin": float(np.mean([d["raw_detail_margin"] for d in top8_det])),
        "top8_by_detail_mean_eot_margin": float(np.mean([d["uniform_eot_margin"] for d in top8_det])),
        "top8_by_broad_mean_eot_margin": float(np.mean([d["uniform_eot_margin"] for d in top8_broad])),
        "top8_by_broad_mean_u_detail_eot": float(np.mean([d["u_detail_eot"] for d in top8_broad])),
        "niche_dino_erank": float(effective_rank(dino_embs)),
        "niche_dino_koleo": float(koleo_entropy(dino_embs)),
        "niche_clip_erank": float(effective_rank(clip_embs)),
        "niche_clip_koleo": float(koleo_entropy(clip_embs)),
        "per_niche": per_niche,
        "top8_by_detail": top8_det,
        "top8_by_broad": top8_broad,
    }


def _audit_top3_ufr(
    archive: MultiNicheBranchingArchive,
    top_items: Sequence[dict[str, Any]],
    renderer: CPPNRenderer,
    encoder: MultiBackboneEncoder,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Kumar-exact LayerizedCPPN UFR audit on Top-3 diverse elites."""
    audits = []
    per_elite: list[dict[str, Any]] = []
    for rank, item in enumerate(top_items[:3], start=1):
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
            seed=seed + rank,
        )
        audits.append(audit)
        d = audit.to_dict()
        d["rank"] = rank
        d["concept_label"] = concept
        d["u_detail_eot"] = float(item["u_detail_eot"])
        d["uniform_eot_margin"] = float(item["uniform_eot_margin"])
        d["is_burst_refined"] = bool(item.get("is_burst_refined", False))
        d["cross_concept_sources"] = list(item.get("cross_concept_sources", []))
        per_elite.append(d)

    return {
        "per_elite": per_elite,
        "aggregate": summarize_ufr_audits(audits),
        "worst_layerize_max_abs_diff": max(
            (float(a.layerize_max_abs_diff) for a in audits), default=0.0
        ),
    }


@torch.no_grad()
def render_cascading_vs_flat_poster(
    flat_archive: MultiNicheBranchingArchive,
    casc_archive: MultiNicheBranchingArchive,
    flat_top8: Sequence[dict[str, Any]],
    casc_top8: Sequence[dict[str, Any]],
    flat_eval: dict[str, Any],
    casc_eval: dict[str, Any],
    renderer: CPPNRenderer,
    save_path: Path,
    tile_size: int = 256,
) -> Path:
    """Render side-by-side Top-8 256x256 elites of flat_branching vs. cascading_efe."""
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

    fig = plt.figure(figsize=(15.5, 17.8), dpi=150, facecolor="#0d1117")
    gs = fig.add_gridspec(
        nrows=5,
        ncols=4,
        height_ratios=[1.0, 1.0, 0.24, 1.0, 1.0],
        hspace=0.36,
        wspace=0.14,
        left=0.03,
        right=0.97,
        top=0.875,
        bottom=0.03,
    )

    fig.suptitle(
        "Phase 12C: Matched-Budget (17,760 Evals, ViT-B/32, Seed 42) — Top-8 Elites (256×256)\n"
        "Ranked Uniformly by Anti-Silhouette Detail-Aware EoT Margin (u_detail_eot)",
        fontsize=14.5,
        color="#f0f6fc",
        fontweight="bold",
        y=0.972,
    )

    # Top block banner: Flat Branching Control
    fig.text(
        0.50,
        0.916,
        f"CONTROL: Flat Branching (370 outer gens, 0 bursts, 17,760 evals)  |  "
        f"Niches={flat_eval['num_niches_2v_positive']}  ·  "
        f"Top-8 Mean u_detail={flat_eval['top8_by_detail_mean_u_detail_eot']:+.4f}  ·  "
        f"Top-8 Broad EoT={flat_eval['top8_by_detail_mean_eot_margin']:+.4f}",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color="#cbd5e1",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e293b", edgecolor="#64748b", linewidth=1.2),
    )

    # Bottom block banner: Cascading Exaptation Treatment
    fig.text(
        0.50,
        0.464,
        f"TREATMENT: Closed-Loop Cascading EFE (250 outer + 6 auto-bursts, 17,760 evals)  |  "
        f"Niches={casc_eval['num_niches_2v_positive']}  ·  "
        f"Top-8 Mean u_detail={casc_eval['top8_by_detail_mean_u_detail_eot']:+.4f}  ·  "
        f"Top-8 Broad EoT={casc_eval['top8_by_detail_mean_eot_margin']:+.4f}",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color="#ecfeff",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f2937", edgecolor="#38bdf8", linewidth=1.4),
    )

    # Hide spacer row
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

        badge_text = ""
        badge_bg = "#334155"
        badge_fg = "#e2e8f0"
        border_col = "#475569"
        border_lw = 1.4

        if is_casc:
            cross_srcs = item.get("cross_concept_sources", [])
            is_br = item.get("is_burst_refined", False)
            anc = item.get("ancestry_burst_tags", [])
            if is_br:
                if cross_srcs:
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
                badge_text = f"CASCADE <- {src_lbl}"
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
        else:
            badge_text = "FLAT"
            badge_bg = "#1e293b"
            badge_fg = "#94a3b8"
            border_col = "#475569"

        ax.set_title(
            f"#{rank} {concept}  |  u_det={u_det:+.4f}\n"
            f"broad={b_m:+.4f} · g{gen} · {nn}N/{ne}E",
            fontsize=9.3,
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
            fontsize=7.6,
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

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


def render_cascading_lineage_graph(
    burst_events: Sequence[dict[str, Any]],
    cascade_analysis: dict[str, Any],
    flat_metrics: Sequence[dict[str, Any]],
    casc_metrics: Sequence[dict[str, Any]],
    save_path: Path,
    pop_size: int = 48,
) -> Path:
    """Render cascading lineage graph (bursts -> cross-concept niches) + matched-budget dynamics."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(17.0, 9.6), dpi=150, facecolor="#0d1117")
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.35, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.20,
        hspace=0.30,
        left=0.04,
        right=0.97,
        top=0.89,
        bottom=0.07,
    )

    n_bursts = len(burst_events)
    n_top_cross = int(cascade_analysis.get("num_final_top_cross_concept_niches", 0))
    n_any_cross = int(cascade_analysis.get("num_final_any_cross_concept_niches", 0))
    n_all_cross = int(cascade_analysis.get("num_all_time_cross_concept_niches", 0))
    n_chains = int(cascade_analysis.get("num_burst_to_burst_chains", 0))

    fig.suptitle(
        f"Phase 12C: Closed-Loop Cascading Exaptation Lineage Graph & Matched-Budget Dynamics\n"
        f"{n_bursts} Automatic Bursts  ·  {n_top_cross} Final #1-Elite Cross-Concept Niches  "
        f"({n_any_cross} Any-Archive / {n_all_cross} All-Time)  ·  {n_chains} Burst-to-Burst Chains",
        fontsize=13.5,
        color="#f0f6fc",
        fontweight="bold",
        y=0.965,
    )

    # ------------------------------------------------------------------
    # Panel A (Left, spans both rows): Burst -> Cross-Concept Lineage Graph
    # ------------------------------------------------------------------
    ax_g = fig.add_subplot(gs[:, 0])
    ax_g.set_facecolor("#111827")
    ax_g.set_title(
        "A. Automatic Exaptation Bursts & Downstream Cross-Concept Cascading Niches",
        fontsize=11.0,
        color="#e2e8f0",
        fontweight="bold",
        pad=10,
    )

    by_src = cascade_analysis.get("by_burst_source", {})
    top_cross_map = cascade_analysis.get("final_top_cross_concept_niches", {})
    any_cross_map = cascade_analysis.get("final_any_cross_concept_niches", {})
    chains = cascade_analysis.get("burst_to_burst_chains", [])

    # Collect all downstream niches shown on right column (all final any-elite cross-concept niches)
    downstream_concepts = sorted(
        any_cross_map.keys(),
        key=lambda c: (
            not any_cross_map[c].get("top_has_cross_lineage", False),
            -float(any_cross_map[c].get("top_eot_margin", 0.0)),
            c,
        ),
    )

    ax_g.set_xlim(-0.14, 1.18)
    ax_g.set_ylim(-0.06, 1.06)
    ax_g.axis("off")

    burst_pos: dict[str, tuple[float, float]] = {}
    if burst_events:
        ys = np.linspace(0.92, 0.08, len(burst_events)) if len(burst_events) > 1 else [0.5]
        for idx, ev in enumerate(burst_events):
            c = ev["target_concept"]
            x, y = 0.14, float(ys[idx])
            burst_pos[c] = (x, y)

            gain = float(ev["u_detail_eot_gain"])
            gain_str = f"{ev['before_u_detail_eot']:+.3f}→{ev['after_u_detail_eot']:+.3f}"
            n_top_c = int(by_src.get(c, {}).get("num_final_top_cross", 0))
            n_any_c = int(by_src.get(c, {}).get("num_final_any_cross", 0))
            src_tags = ev.get("source_ancestry_burst_tags", [])
            box_edge = "#f59e0b" if src_tags else "#38bdf8"
            box_face = "#1e293b"

            ax_g.text(
                x,
                y,
                f"B{ev['burst_id']} @ g{ev['outer_gen']}: {c}\n"
                f"u_det {gain_str} ({gain:+.3f})\n"
                f"cascades: {n_top_c} top / {n_any_c} arch",
                ha="center",
                va="center",
                fontsize=8.3,
                color="#f8fafc",
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.38",
                    facecolor=box_face,
                    edgecolor=box_edge,
                    linewidth=2.0,
                ),
                zorder=5,
            )

    # Draw burst-to-burst multi-hop chain arrows on the left arc
    for ch in chains:
        s_c = ch["source_burst_concept"]
        t_c = ch["target_burst_concept"]
        if s_c in burst_pos and t_c in burst_pos:
            x1, y1 = burst_pos[s_c]
            x2, y2 = burst_pos[t_c]
            ax_g.annotate(
                "",
                xy=(x2 - 0.165, y2),
                xytext=(x1 - 0.165, y1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#f59e0b",
                    lw=2.1,
                    connectionstyle="arc3,rad=0.32",
                ),
                zorder=6,
            )

    # Position downstream cascaded niches cleanly in 1 or 2 right-side columns
    if downstream_concepts:
        max_per_col = 20
        if len(downstream_concepts) <= max_per_col:
            cols = [downstream_concepts]
            col_xs = [0.84]
        else:
            mid = math.ceil(len(downstream_concepts) / 2)
            cols = [downstream_concepts[:mid], downstream_concepts[mid:]]
            col_xs = [0.66, 0.99]

        dst_pos: dict[str, tuple[float, float]] = {}
        for col_idx, col_items in enumerate(cols):
            cx = col_xs[col_idx]
            ys_d = np.linspace(0.95, 0.05, len(col_items)) if len(col_items) > 1 else [0.5]
            for j, dst in enumerate(col_items):
                dst_pos[dst] = (cx, float(ys_d[j]))
                is_top = dst in top_cross_map
                m_val = float(any_cross_map[dst]["top_eot_margin"])
                edge_c = "#34d399" if is_top else "#0d9488"
                face_c = "#064e3b" if is_top else "#134e4a"
                txt_c = "#ecfdf5" if is_top else "#ccfbf1"
                star = "★ " if is_top else "· "
                ax_g.text(
                    cx,
                    float(ys_d[j]),
                    f"{star}{dst} ({m_val:+.3f})",
                    ha="center",
                    va="center",
                    fontsize=7.6 if len(downstream_concepts) > 16 else 8.4,
                    color=txt_c,
                    fontweight="bold" if is_top else "normal",
                    bbox=dict(
                        boxstyle="round,pad=0.22",
                        facecolor=face_c,
                        edgecolor=edge_c,
                        linewidth=1.3 if is_top else 0.9,
                    ),
                    zorder=5,
                )

        # Connect burst hubs -> downstream niches
        palette = ["#38bdf8", "#a78bfa", "#f472b6", "#fb923c", "#4ade80", "#facc15"]
        src_color = {ev["target_concept"]: palette[i % len(palette)] for i, ev in enumerate(burst_events)}
        for dst, info in any_cross_map.items():
            if dst not in dst_pos:
                continue
            dx, dy = dst_pos[dst]
            top_srcs = set(top_cross_map.get(dst, {}).get("sources", []))
            for src in info.get("sources", []):
                if src not in burst_pos:
                    continue
                sx, sy = burst_pos[src]
                is_top_edge = src in top_srcs
                col = src_color.get(src, "#34d399")
                ax_g.annotate(
                    "",
                    xy=(dx - 0.11, dy),
                    xytext=(sx + 0.16, sy),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=col,
                        lw=1.35 if is_top_edge else 0.8,
                        ls="-" if is_top_edge else "--",
                        alpha=0.78 if is_top_edge else 0.35,
                        connectionstyle="arc3,rad=0.06",
                    ),
                    zorder=3,
                )
    else:
        ax_g.text(
            0.75,
            0.5,
            "No cross-concept cascading niches\ndescended from burst elites.",
            ha="center",
            va="center",
            fontsize=10.5,
            color="#94a3b8",
            style="italic",
        )

    # Legend inside Panel A
    legend_handles = [
        mpatches.Patch(facecolor="#1e293b", edgecolor="#38bdf8", lw=1.8, label="Auto-Burst Hub (Root)"),
        mpatches.Patch(facecolor="#1e293b", edgecolor="#f59e0b", lw=1.8, label="Auto-Burst Hub (Chained)"),
        mpatches.Patch(facecolor="#064e3b", edgecolor="#34d399", lw=1.4, label="★ Final #1-Elite Cascade"),
        mpatches.Patch(facecolor="#134e4a", edgecolor="#0d9488", lw=1.0, label="· Runner-Up Archive Cascade"),
    ]
    ax_g.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.055),
        ncol=2,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8.0,
    )

    # ------------------------------------------------------------------
    # Panel B (Top Right): Per-Burst Detail-Aware Refinement Gains
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_facecolor("#111827")
    ax_b.set_title(
        "B. Automatic 40-Gen Burst Detail Refinement (Before → After u_detail_eot)",
        fontsize=10.3,
        color="#e2e8f0",
        fontweight="bold",
        pad=8,
    )
    if burst_events:
        labels_b = [f"B{ev['burst_id']}: {ev['target_concept']}\n(g{ev['outer_gen']})" for ev in burst_events]
        before_vals = [float(ev["before_u_detail_eot"]) for ev in burst_events]
        after_vals = [float(ev["after_u_detail_eot"]) for ev in burst_events]
        x = np.arange(len(burst_events))
        w = 0.36
        ax_b.bar(x - w / 2, before_vals, width=w, color="#64748b", label="Before Burst (Stepping Stone)")
        ax_b.bar(x + w / 2, after_vals, width=w, color="#38bdf8", label="After 40-Gen Burst (Refined)")
        ax_b.axhline(0.0, color="#94a3b8", lw=0.9, ls="--", alpha=0.6)
        for i, (bv, av) in enumerate(zip(before_vals, after_vals)):
            ax_b.text(
                i + w / 2,
                av + (0.002 if av >= 0 else -0.004),
                f"{av - bv:+.3f}",
                ha="center",
                va="bottom" if av >= 0 else "top",
                fontsize=7.8,
                color="#7dd3fc",
                fontweight="bold",
            )
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(labels_b, fontsize=8.0, color="#cbd5e1")
        ax_b.set_ylabel("u_detail_eot (ViT-B/32)", fontsize=9.0, color="#cbd5e1")
        ax_b.tick_params(axis="y", colors="#cbd5e1", labelsize=8.5)
        ax_b.grid(axis="y", color="#1f2937", linestyle="--", alpha=0.7)
        ax_b.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.0)
    else:
        ax_b.text(0.5, 0.5, "No bursts triggered", ha="center", va="center", color="#94a3b8")

    for spine in ax_b.spines.values():
        spine.set_edgecolor("#334155")

    # ------------------------------------------------------------------
    # Panel C (Bottom Right): Matched Cumulative Evaluations Trajectory
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.set_facecolor("#111827")
    ax_c.set_title(
        "C. Matched-Evaluation Trajectory: Niches & Burst-Descendant Spread",
        fontsize=10.3,
        color="#e2e8f0",
        fontweight="bold",
        pad=8,
    )

    flat_evals_x = [(int(m["gen"]) + 1) * int(pop_size) for m in flat_metrics]
    flat_niches_y = [int(m["num_niches"]) for m in flat_metrics]

    casc_evals_x = [int(m["total_evals"]) for m in casc_metrics]
    casc_niches_y = [int(m["num_niches"]) for m in casc_metrics]
    casc_desc_y = [100.0 * float(m.get("pop_burst_descendant_frac", 0.0)) for m in casc_metrics]

    ax_c.plot(flat_evals_x, flat_niches_y, color="#94a3b8", lw=2.0, ls="--", label="Flat Branching Niches")
    ax_c.plot(casc_evals_x, casc_niches_y, color="#38bdf8", lw=2.2, label="Cascading EFE Niches")
    ax_c.set_xlabel("Cumulative CPPN Evaluations (Matched Budget)", fontsize=9.0, color="#cbd5e1")
    ax_c.set_ylabel("Distinct Positive Niches (of 64)", fontsize=9.0, color="#38bdf8")
    ax_c.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax_c.grid(color="#1f2937", linestyle="--", alpha=0.7)

    # Mark burst trigger points on cumulative eval axis
    for ev in burst_events:
        g_ev = int(ev["outer_gen"])
        if 0 <= g_ev < len(casc_evals_x):
            ax_c.axvline(casc_evals_x[g_ev], color="#f59e0b", lw=1.0, ls=":", alpha=0.75)

    ax_c2 = ax_c.twinx()
    ax_c2.plot(
        casc_evals_x,
        casc_desc_y,
        color="#34d399",
        lw=1.7,
        alpha=0.85,
        label="Pop Burst-Descendant %",
    )
    ax_c2.set_ylabel("Outer Pop Burst Descendants (%)", fontsize=9.0, color="#34d399")
    ax_c2.set_ylim(-3, 105)
    ax_c2.tick_params(axis="y", colors="#34d399", labelsize=8.5)

    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="lower right",
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=7.8,
    )
    for spine in ax_c.spines.values():
        spine.set_edgecolor("#334155")
    for spine in ax_c2.spines.values():
        spine.set_edgecolor("#334155")

    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 12C Matched-Budget Cascading Exaptation Experiment")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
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
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    # Validate matched-evaluation-budget divisibility BEFORE running expensive evolution
    per_burst_evals = int(args.burst_gens) * int(args.burst_pop)
    if args.max_bursts > 0 and per_burst_evals % int(args.pop_size) != 0:
        raise ValueError(
            f"Budget mismatch: each burst uses burst_gens * burst_pop = {per_burst_evals} evals, "
            f"which is not divisible by pop_size={args.pop_size} for exact matched-budget flat control."
        )

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(int(args.threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    casc_dir = out_dir / "cascading_efe"
    flat_dir = out_dir / "flat_branching"

    t_all = time.perf_counter()
    print(
        f"[Phase 12C] Starting Matched-Budget Cascading Exaptation Experiment "
        f"(seed={args.seed}, device={device}, threads={args.threads}, cpu_bf16=True, ViT-B/32)",
        flush=True,
    )

    # Load shared MultiBackboneEncoder & CLIP text embeddings ONCE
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

    # ------------------------------------------------------------------
    # 1. Treatment: Closed-Loop Cascading Exaptation (250 outer + 6x40 bursts)
    # ------------------------------------------------------------------
    casc_summary_path = casc_dir / "summary.json"
    casc_ckpt_path = casc_dir / "checkpoints" / f"gen_{args.outer_gens - 1:04d}.pt"

    if args.eval_only and casc_summary_path.exists() and casc_ckpt_path.exists():
        print(f"[Phase 12C] Loading cached cascading_efe from {casc_dir}", flush=True)
        casc_summary = json.loads(casc_summary_path.read_text(encoding="utf-8"))
        casc_ckpt = torch.load(casc_ckpt_path, map_location="cpu", weights_only=False)
        casc_archive = MultiNicheBranchingArchive()
        casc_archive.load_state_dict(casc_ckpt["archive"])
        casc_full_dino = casc_ckpt["archive_dino_embeddings"]
        casc_full_clip = casc_ckpt["archive_clip_embeddings"]
        casc_metrics = [
            json.loads(line)
            for line in (casc_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        print(
            f"\n[Phase 12C] === RUN 1/2: Treatment (cascading_efe: {args.outer_gens} outer gens + "
            f"up to {args.max_bursts} auto {args.burst_gens}-gen bursts) ===",
            flush=True,
        )
        casc_exp_cfg = _build_experiment_config(
            generations=args.outer_gens,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            seed=args.seed,
            output_dir=str(out_dir),
            exp_name="cascading_efe",
            grid_interval=50,
            checkpoint_interval=args.outer_gens,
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
            obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=args.seed, device=device
        )
        casc_runner = CascadingExaptationRunner(
            cfg=casc_exp_cfg,
            output_dir=casc_dir,
            cascading_cfg=casc_cfg,
            encoder=encoder,
            observer=casc_obs,
            text_cache=text_cache,
        )
        casc_summary = casc_runner.run(verbose=True, render_showcase=True, showcase_tile_size=256)
        casc_archive = casc_runner.archive
        casc_full_dino = torch.cat(casc_runner._archive_dino_embeddings, dim=0)
        casc_full_clip = torch.cat(casc_runner._archive_clip_embeddings, dim=0)
        casc_metrics = casc_runner.logger.load_metrics()

    casc_total_evals = int(casc_summary["eval_budget"]["total_evals"])
    matched_flat_gens = casc_total_evals // args.pop_size
    assert matched_flat_gens * args.pop_size == casc_total_evals, (
        f"Budget mismatch: {casc_total_evals} not divisible by pop_size={args.pop_size}"
    )
    print(
        f"\n[Phase 12C] cascading_efe finished: total_evals={casc_total_evals} "
        f"(bursts={casc_summary['eval_budget']['num_bursts_triggered']}) -> "
        f"Setting matched flat_branching control to EXACTLY {matched_flat_gens} gens "
        f"({matched_flat_gens * args.pop_size} evals)!",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Control: Matched-Budget Flat Branching (370 outer gens, 0 bursts)
    # ------------------------------------------------------------------
    flat_summary_path = flat_dir / "summary.json"
    flat_ckpt_path = flat_dir / "checkpoints" / f"gen_{matched_flat_gens - 1:04d}.pt"

    if args.eval_only and flat_summary_path.exists() and flat_ckpt_path.exists():
        print(f"[Phase 12C] Loading cached flat_branching from {flat_dir}", flush=True)
        flat_summary = json.loads(flat_summary_path.read_text(encoding="utf-8"))
        flat_ckpt = torch.load(flat_ckpt_path, map_location="cpu", weights_only=False)
        flat_archive = MultiNicheBranchingArchive()
        flat_archive.load_state_dict(flat_ckpt["archive"])
        flat_full_dino = flat_ckpt["archive_dino_embeddings"]
        flat_full_clip = flat_ckpt["archive_clip_embeddings"]
        flat_metrics = [
            json.loads(line)
            for line in (flat_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        print(
            f"\n[Phase 12C] === RUN 2/2: Matched-Budget Control (flat_branching: {matched_flat_gens} gens, "
            f"{matched_flat_gens * args.pop_size} evals, 0 bursts) ===",
            flush=True,
        )
        flat_exp_cfg = _build_experiment_config(
            generations=matched_flat_gens,
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            seed=args.seed,
            output_dir=str(out_dir),
            exp_name="flat_branching",
            grid_interval=50,
            checkpoint_interval=matched_flat_gens,
            device=str(device),
        )
        flat_obs = _make_fresh_outer_observer(
            obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=args.seed, device=device
        )
        flat_runner = BranchingEvolutionRunner(
            cfg=flat_exp_cfg,
            output_dir=flat_dir,
            encoder=encoder,
            observer=flat_obs,
            resume=False,
        )
        flat_summary = flat_runner.run(verbose=True, render_showcase=True, showcase_tile_size=256)
        flat_archive = flat_runner.archive
        flat_full_dino = torch.cat(flat_runner._archive_dino_embeddings, dim=0)
        flat_full_clip = torch.cat(flat_runner._archive_clip_embeddings, dim=0)
        flat_metrics = flat_runner.logger.load_metrics()

    # ------------------------------------------------------------------
    # 3. Uniform Evaluation of BOTH Final Archives
    # ------------------------------------------------------------------
    print("\n[Phase 12C] Running uniform 2-view EoT + DetailAwareEoTCritic archive evaluation...", flush=True)
    eval_renderer = CPPNRenderer(CPPNConfig(render_size=112, color_mode="hsv"), device=device)
    eval_broad_obs = _make_fresh_outer_observer(
        obj_text_embeds, abs_text_embeds, encoder.dino_dim, seed=999, device=device
    )
    critics_cache: dict[str, DetailAwareEoTCritic] = {}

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
    )

    # Matched-sample-size eRank (controlled by cascading winner count)
    n_casc_winners = int(casc_full_dino.shape[0])
    if n_casc_winners > 0 and flat_full_dino.shape[0] > 0:
        flat_stride_idx = torch.linspace(0, flat_full_dino.shape[0] - 1, steps=n_casc_winners).round().long()
        flat_matched_dino_erank = float(effective_rank(flat_full_dino[flat_stride_idx]))
        flat_matched_clip_erank = float(effective_rank(flat_full_clip[flat_stride_idx]))
    else:
        flat_matched_dino_erank = 0.0
        flat_matched_clip_erank = 0.0

    # Paired concept comparison on burst-refined concepts & cascaded vs non-cascaded niches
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

    # Compare cascaded cross-concept niches vs non-cascaded non-burst niches inside cascading_efe
    casc_cross_rows = [
        d for d in casc_eval["per_niche"] if d["cross_concept_sources"] and not d["is_burst_refined"]
    ]
    casc_non_burst_rows = [
        d for d in casc_eval["per_niche"] if not d["ancestry_burst_tags"]
    ]
    casc_subgroup_stats = {
        "cross_concept_descendant_niches_count": len(casc_cross_rows),
        "cross_concept_mean_u_detail_eot": (
            float(np.mean([d["u_detail_eot"] for d in casc_cross_rows])) if casc_cross_rows else 0.0
        ),
        "cross_concept_mean_eot_margin": (
            float(np.mean([d["uniform_eot_margin"] for d in casc_cross_rows])) if casc_cross_rows else 0.0
        ),
        "non_burst_niches_count": len(casc_non_burst_rows),
        "non_burst_mean_u_detail_eot": (
            float(np.mean([d["u_detail_eot"] for d in casc_non_burst_rows])) if casc_non_burst_rows else 0.0
        ),
        "non_burst_mean_eot_margin": (
            float(np.mean([d["uniform_eot_margin"] for d in casc_non_burst_rows])) if casc_non_burst_rows else 0.0
        ),
    }

    # ------------------------------------------------------------------
    # 4. Kumar-Exact LayerizedCPPN UFR Audit on Top-3 Elites of Both Runs
    # ------------------------------------------------------------------
    print("\n[Phase 12C] Running Kumar-exact LayerizedCPPN UFR audits on Top-3 elites of both runs...", flush=True)
    flat_ufr = _audit_top3_ufr(flat_archive, flat_eval["top8_by_detail"], eval_renderer, encoder, seed=100)
    casc_ufr = _audit_top3_ufr(casc_archive, casc_eval["top8_by_detail"], eval_renderer, encoder, seed=200)

    # ------------------------------------------------------------------
    # 5. Render Publication Visuals
    # ------------------------------------------------------------------
    print("\n[Phase 12C] Rendering publication visuals...", flush=True)
    poster_path = render_cascading_vs_flat_poster(
        flat_archive=flat_archive,
        casc_archive=casc_archive,
        flat_top8=flat_eval["top8_by_detail"],
        casc_top8=casc_eval["top8_by_detail"],
        flat_eval=flat_eval,
        casc_eval=casc_eval,
        renderer=eval_renderer,
        save_path=out_dir / "cascading_vs_flat_512.png",
        tile_size=256,
    )
    lineage_path = render_cascading_lineage_graph(
        burst_events=casc_summary.get("burst_events", []),
        cascade_analysis=casc_summary.get("cascade_analysis", {}),
        flat_metrics=flat_metrics,
        casc_metrics=casc_metrics,
        save_path=out_dir / "cascading_lineage_graph.png",
        pop_size=args.pop_size,
    )

    # ------------------------------------------------------------------
    # 6. Save Unified summary.json
    # ------------------------------------------------------------------
    total_wall = time.perf_counter() - t_all
    combined_summary: dict[str, Any] = {
        "experiment": "phase12c_cascading_exaptation",
        "seed": int(args.seed),
        "clip_model": CLIP_MODEL,
        "dinov2_model": DINOV2_MODEL,
        "render_size": 112,
        "color_mode": "hsv",
        "cpu_bf16": True,
        "torch_num_threads": int(args.threads),
        "total_wall_time_s": float(total_wall),
        "matched_eval_budget": {
            "flat_branching_evals": int(matched_flat_gens * args.pop_size),
            "flat_branching_outer_gens": int(matched_flat_gens),
            "cascading_efe_evals": int(casc_total_evals),
            "cascading_efe_outer_gens": int(args.outer_gens),
            "cascading_efe_outer_evals": int(casc_summary["eval_budget"]["outer_evals"]),
            "cascading_efe_burst_evals": int(casc_summary["eval_budget"]["burst_evals"]),
            "cascading_efe_num_bursts": int(casc_summary["eval_budget"]["num_bursts_triggered"]),
            "exact_budget_match": bool(matched_flat_gens * args.pop_size == casc_total_evals),
        },
        "head_to_head": {
            "flat_branching": {
                "wall_time_s": float(flat_summary["total_wall_time_s"]),
                "num_niches_2v_positive": flat_eval["num_niches_2v_positive"],
                "num_niches_detail_positive": flat_eval["num_niches_detail_positive"],
                "archive_max_eot_margin": flat_eval["archive_max_eot_margin"],
                "archive_mean_eot_margin": flat_eval["archive_mean_eot_margin"],
                "archive_max_u_detail_eot": flat_eval["archive_max_u_detail_eot"],
                "archive_mean_u_detail_eot": flat_eval["archive_mean_u_detail_eot"],
                "top8_by_detail_mean_u_detail_eot": flat_eval["top8_by_detail_mean_u_detail_eot"],
                "top8_by_detail_mean_raw_detail_margin": flat_eval["top8_by_detail_mean_raw_detail_margin"],
                "top8_by_detail_mean_eot_margin": flat_eval["top8_by_detail_mean_eot_margin"],
                "top8_by_broad_mean_eot_margin": flat_eval["top8_by_broad_mean_eot_margin"],
                "top8_by_broad_mean_u_detail_eot": flat_eval["top8_by_broad_mean_u_detail_eot"],
                "final_dino_erank_all_winners": float(flat_summary["diversity_stats"]["final_dino_erank"]),
                "final_clip_erank_all_winners": float(flat_summary["diversity_stats"]["final_clip_erank"]),
                "matched_3000_dino_erank": flat_matched_dino_erank,
                "matched_3000_clip_erank": flat_matched_clip_erank,
                "niche_dino_erank": flat_eval["niche_dino_erank"],
                "niche_clip_erank": flat_eval["niche_clip_erank"],
                "mean_late_revisit_rate": float(flat_summary["diversity_stats"]["mean_late_revisit_rate"]),
                "final_mean_nodes": float(flat_summary["complexity_stats"]["final_mean_nodes"]),
                "final_mean_conns": float(flat_summary["complexity_stats"]["final_mean_conns"]),
                "final_mean_depth": float(flat_summary["complexity_stats"]["final_mean_depth"]),
            },
            "cascading_efe": {
                "wall_time_s": float(casc_summary["total_wall_time_s"]),
                "num_niches_2v_positive": casc_eval["num_niches_2v_positive"],
                "num_niches_detail_positive": casc_eval["num_niches_detail_positive"],
                "archive_max_eot_margin": casc_eval["archive_max_eot_margin"],
                "archive_mean_eot_margin": casc_eval["archive_mean_eot_margin"],
                "archive_max_u_detail_eot": casc_eval["archive_max_u_detail_eot"],
                "archive_mean_u_detail_eot": casc_eval["archive_mean_u_detail_eot"],
                "top8_by_detail_mean_u_detail_eot": casc_eval["top8_by_detail_mean_u_detail_eot"],
                "top8_by_detail_mean_raw_detail_margin": casc_eval["top8_by_detail_mean_raw_detail_margin"],
                "top8_by_detail_mean_eot_margin": casc_eval["top8_by_detail_mean_eot_margin"],
                "top8_by_broad_mean_eot_margin": casc_eval["top8_by_broad_mean_eot_margin"],
                "top8_by_broad_mean_u_detail_eot": casc_eval["top8_by_broad_mean_u_detail_eot"],
                "final_dino_erank_all_winners": float(casc_summary["diversity_stats"]["final_dino_erank"]),
                "final_clip_erank_all_winners": float(casc_summary["diversity_stats"]["final_clip_erank"]),
                "matched_3000_dino_erank": float(casc_summary["diversity_stats"]["final_dino_erank"]),
                "matched_3000_clip_erank": float(casc_summary["diversity_stats"]["final_clip_erank"]),
                "niche_dino_erank": casc_eval["niche_dino_erank"],
                "niche_clip_erank": casc_eval["niche_clip_erank"],
                "mean_late_revisit_rate": float(casc_summary["diversity_stats"]["mean_late_revisit_rate"]),
                "final_mean_nodes": float(casc_summary["complexity_stats"]["final_mean_nodes"]),
                "final_mean_conns": float(casc_summary["complexity_stats"]["final_mean_conns"]),
                "final_mean_depth": float(casc_summary["complexity_stats"]["final_mean_depth"]),
            },
        },
        "burst_events": casc_summary.get("burst_events", []),
        "cascade_analysis": casc_summary.get("cascade_analysis", {}),
        "paired_burst_concepts": paired_burst_concepts,
        "cascading_subgroup_stats": casc_subgroup_stats,
        "uniform_eval": {
            "flat_branching": flat_eval,
            "cascading_efe": casc_eval,
        },
        "ufr_top3_audit": {
            "flat_branching": flat_ufr,
            "cascading_efe": casc_ufr,
        },
        "artifacts": {
            "poster": str(poster_path),
            "lineage_graph": str(lineage_path),
            "cascading_summary": str(casc_summary_path),
            "flat_summary": str(flat_summary_path),
        },
    }

    summary_out = out_dir / "summary.json"
    summary_out.write_text(json.dumps(combined_summary, indent=2), encoding="utf-8")

    # Print crisp final scoreboard
    f_h = combined_summary["head_to_head"]["flat_branching"]
    c_h = combined_summary["head_to_head"]["cascading_efe"]
    ca = combined_summary["cascade_analysis"]
    print("\n" + "=" * 78)
    print("PHASE 12C MATCHED-BUDGET HEAD-TO-HEAD SUMMARY (17,760 EVALS EACH)")
    print("=" * 78)
    print(f"Flat Branching (370g): Niches={f_h['num_niches_2v_positive']} | "
          f"Detail+={f_h['num_niches_detail_positive']} | "
          f"Max u_det={f_h['archive_max_u_detail_eot']:+.4f} | "
          f"Top8 u_det={f_h['top8_by_detail_mean_u_detail_eot']:+.4f} | "
          f"Top8 Broad={f_h['top8_by_broad_mean_eot_margin']:+.4f} | "
          f"DINO eRank(3k)={f_h['matched_3000_dino_erank']:.1f}")
    print(f"Cascading EFE (250+6B): Niches={c_h['num_niches_2v_positive']} | "
          f"Detail+={c_h['num_niches_detail_positive']} | "
          f"Max u_det={c_h['archive_max_u_detail_eot']:+.4f} | "
          f"Top8 u_det={c_h['top8_by_detail_mean_u_detail_eot']:+.4f} | "
          f"Top8 Broad={c_h['top8_by_broad_mean_eot_margin']:+.4f} | "
          f"DINO eRank(3k)={c_h['matched_3000_dino_erank']:.1f}")
    print(f"Cross-Concept Cascades: {ca.get('num_final_top_cross_concept_niches', 0)} final #1-elite niches / "
          f"{ca.get('num_final_any_cross_concept_niches', 0)} any-archive / "
          f"{ca.get('num_all_time_cross_concept_niches', 0)} all-time | "
          f"Burst-to-Burst Chains={ca.get('num_burst_to_burst_chains', 0)}")
    print(f"Saved: {summary_out}")
    print(f"Saved: {poster_path}")
    print(f"Saved: {lineage_path}")
    print(f"Total elapsed: {total_wall:.1f}s ({total_wall / 60.0:.1f} min)")


if __name__ == "__main__":
    main()

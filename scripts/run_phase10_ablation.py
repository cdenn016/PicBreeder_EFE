"""Phase 10E Controlled 3-Seed Ablation: Isolating BALD Epistemic Value & EoT Pragmatic Hardening.

Runs a matched 3-regime x 3-seed ([42, 137, 256]) x 200-generation controlled
ablation on CPU (ViT-B/32, 112x112, pop_size=48, M=12, HSV, cpu_bf16=True,
jitter_views=1, 12 physical CPU threads) on the exact same 64-concept
MultiNicheBranchingArchive:

  1. control_a_no_bald : lambda_epi=0.0, lambda_prag=1.0, use_eot=True,  gamma_amb=50.0
     (64-concept Innovation-Engines / MAP-Elites branching baseline without BALD)
  2. control_b_no_eot  : lambda_epi=1.0, lambda_prag=1.0, use_eot=False, gamma_amb=0.0
     (BALD + 64-concept branching without EoT pragmatic hardening)
  3. full_eot_efe      : lambda_epi=1.0, lambda_prag=1.0, use_eot=True,  gamma_amb=50.0
     (Full Phase 10 EoT-Hardened Semantic EFE + Multi-Niche Branching)

All 3 regimes are evaluated uniformly at completion using:
  - The exact same 2-view EoT evaluator (and 5-view EoT jitter stress test)
  - DINOv2 & CLIP archive eRank / KoLeo, late revisit rate, and CPPN complexity
  - Kumar-exact Phase 8 LayerizedCPPN UFR audit on Top-3 diverse elites per run
    (9 elites per regime, 27 total)

Outputs saved into outputs/phase10_ablation/:
  - <regime>/seed_<seed>/ (checkpoints, metrics.jsonl, summary.json, uniform_eval.json)
  - summary.json & summary.csv (per-run + 3-seed mean +/- std + paired seed win counts)
  - phase10_ablation_curves.png (4-panel publication figure)
  - phase10_ablation_showcases_seed42.png (3-row x 8-col 256x256 elite comparison)

Usage:
    python scripts/run_phase10_ablation.py --resume
"""

from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import json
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

from efe_picbreeder.config import CPPNConfig, ExperimentConfig, load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics import effective_rank
from efe_picbreeder.diagnostics.semantic_emergence import (
    audit_genome_kumar_ufr,
)
from efe_picbreeder.encoder import MultiBackboneEncoder
from efe_picbreeder.engine.branching_archive import (
    BranchingEvolutionRunner,
    MultiNicheBranchingArchive,
    NicheEntry,
)
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticEfeObserver,
    compute_eot_pragmatic_utility,
    encode_clip_text_prototypes,
)


@dataclass(frozen=True)
class AblationRegime:
    key: str
    short_label: str
    display_label: str
    lambda_epi: float
    lambda_prag: float
    use_eot: bool
    gamma_amb: float
    color: str
    marker: str


REGIMES: tuple[AblationRegime, ...] = (
    AblationRegime(
        key="control_a_no_bald",
        short_label="Control A (No BALD)",
        display_label="Control A: No BALD (MAP-Elites + EoT)",
        lambda_epi=0.0,
        lambda_prag=1.0,
        use_eot=True,
        gamma_amb=50.0,
        color="#d97706",  # amber
        marker="s",
    ),
    AblationRegime(
        key="control_b_no_eot",
        short_label="Control B (No EoT)",
        display_label="Control B: No EoT (BALD + Single-View)",
        lambda_epi=1.0,
        lambda_prag=1.0,
        use_eot=False,
        gamma_amb=0.0,
        color="#2563eb",  # blue
        marker="^",
    ),
    AblationRegime(
        key="full_eot_efe",
        short_label="Full EoT-EFE",
        display_label="Full EoT-EFE (BALD + EoT + Branching)",
        lambda_epi=1.0,
        lambda_prag=1.0,
        use_eot=True,
        gamma_amb=50.0,
        color="#059669",  # emerald
        marker="o",
    ),
)

REGIME_BY_KEY: dict[str, AblationRegime] = {r.key: r for r in REGIMES}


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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _find_latest_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted((run_dir / "checkpoints").glob("gen_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {run_dir / 'checkpoints'}")
    return ckpts[-1]


def _is_run_complete(run_dir: Path, target_generations: int) -> bool:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        final_gen = int(summary.get("final_metrics", {}).get("gen", -1))
        return int(summary.get("generations", 0)) >= target_generations and final_gen >= target_generations - 1
    except Exception:
        return False


REPO_ROOT = Path(__file__).resolve().parents[1]


def _cppn_cfg_from_ckpt(ckpt: dict[str, Any], **overrides: Any) -> CPPNConfig:
    raw = ckpt.get("config", {}).get("cppn", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid}
    if "color_mode" not in filtered:
        filtered["color_mode"] = "hsv"
    if "init_hidden_nodes" not in filtered:
        filtered["init_hidden_nodes"] = 2
    filtered.update(overrides)
    return CPPNConfig(**filtered)


def _build_run_config(
    base_cfg: ExperimentConfig,
    generations: int,
    seed: int,
    device: str = "auto",
) -> ExperimentConfig:
    cfg = copy.deepcopy(base_cfg)
    cfg.evolution.generations = int(generations)
    cfg.evolution.pop_size = 48
    cfg.evolution.seed = int(seed)
    cfg.evolution.device = str(device)
    cfg.cppn.render_size = 112
    cfg.cppn.color_mode = "hsv"
    cfg.cppn.init_hidden_nodes = 2
    cfg.selection.mode = "boltzmann"
    cfg.selection.num_parents = 12
    cfg.selection.beta = 2.0
    cfg.selection.adaptive_beta = False
    cfg.encoder.backend = "dinov2_clip"
    cfg.encoder.model_name = "facebook/dinov2-small+openai/clip-vit-base-patch32"
    cfg.encoder.dinov2_pool = "cls"
    cfg.encoder.use_amp_bf16 = True
    cfg.encoder.cpu_bf16 = True
    cfg.encoder.jitter_views = 1
    cfg.encoder.jitter_max_shift_px = 1.0
    cfg.diagnostics.grid_interval = 50
    cfg.diagnostics.checkpoint_interval = 50
    return cfg


@torch.no_grad()
def _uniform_clip_eot_eval(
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
) -> dict[str, Any]:
    """Evaluate a list of genomes uniformly under exact CLIP EoT (and single-view view-0)."""
    if not genomes:
        return {
            "eot_margin": [],
            "single_margin": [],
            "u_eot": [],
            "u_mean": [],
            "u_var": [],
            "best_concept_idx": [],
            "best_concept_labels": [],
            "clip_embeds": torch.empty((0, encoder.clip_dim)),
        }

    eot_margins: list[float] = []
    single_margins: list[float] = []
    u_eots: list[float] = []
    u_means: list[float] = []
    u_vars: list[float] = []
    best_idxs: list[int] = []
    clip_embs_list: list[torch.Tensor] = []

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
        u_eots.extend(eot["u_eot"].detach().float().cpu().tolist())
        u_means.extend(eot["u_mean"].detach().float().cpu().tolist())
        u_vars.extend(eot["u_var"].detach().float().cpu().tolist())
        best_idxs.extend([int(i) for i in eot["best_obj_idx"].detach().cpu().tolist()])
        clip_embs_list.append(views[:, 0, :].detach().float().cpu())

    labels = [CONCRETE_CONCEPT_LABELS_64[i] for i in best_idxs]
    return {
        "eot_margin": eot_margins,
        "single_margin": single_margins,
        "u_eot": u_eots,
        "u_mean": u_means,
        "u_var": u_vars,
        "best_concept_idx": best_idxs,
        "best_concept_labels": labels,
        "clip_embeds": torch.cat(clip_embs_list, dim=0),
    }


@torch.no_grad()
def evaluate_run_uniformly(
    regime: AblationRegime,
    seed: int,
    run_dir: Path,
    encoder: MultiBackboneEncoder,
    obj_embeds: torch.Tensor,
    abs_embeds: torch.Tensor,
    ufr_sweeps: int = 16,
    force_reval: bool = False,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run uniform 2-view EoT, 5-view EoT stress test, and Top-3 Kumar UFR audit on one run."""
    eval_path = run_dir / "uniform_eval.json"
    if eval_path.exists() and not force_reval:
        try:
            cached = json.loads(eval_path.read_text(encoding="utf-8"))
            if cached.get("schema_version") == 1 and len(cached.get("top3_ufr_audits", [])) >= 1:
                print(f"  [cached uniform eval] {regime.key} seed={seed}", flush=True)
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    ckpt_path = _find_latest_checkpoint(run_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])

    cppn_cfg = _cppn_cfg_from_ckpt(ckpt, render_size=112)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    # 1. Collect all unique archived niche elites (+ frontier fallback for Top-8/Top-3 if sparse)
    niche_entries: list[NicheEntry] = []
    seen_niche_ids: set[int] = set()
    for bucket in archive.niches.values():
        for entry in bucket:
            if entry.genome.genome_id not in seen_niche_ids:
                niche_entries.append(entry)
                seen_niche_ids.add(entry.genome.genome_id)

    frontier_entries: list[NicheEntry] = [
        e for e in archive.frontier_pool if e.genome.genome_id not in seen_niche_ids
    ]

    all_eval_entries = niche_entries + frontier_entries
    all_eval_genomes = [e.genome for e in all_eval_entries]

    # Uniform 2-view EoT evaluation (identical to Phase 10 standard EoT: jitter_views=1, gamma_amb=50)
    ev2 = _uniform_clip_eot_eval(
        genomes=all_eval_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        jitter_views=1,
        max_shift_px=1.0,
        tau=20.0,
        gamma_amb=50.0,
    )
    # Uniform 5-view EoT stress test (base + 4 diagonal subpixel shifts, gamma_amb=50)
    ev5 = _uniform_clip_eot_eval(
        genomes=all_eval_genomes,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        jitter_views=5,
        max_shift_px=1.0,
        tau=20.0,
        gamma_amb=50.0,
    )

    n_niche = len(niche_entries)
    evaluated_items: list[dict[str, Any]] = []
    for idx, entry in enumerate(all_eval_entries):
        g = entry.genome
        evaluated_items.append(
            {
                "idx": idx,
                "genome_id": int(g.genome_id),
                "source": "niche" if idx < n_niche else "frontier",
                "raw_concept_label": str(entry.concept_label),
                "raw_margin": float(entry.eot_margin),
                "generation": int(entry.generation),
                "num_nodes": int(len(g.nodes)),
                "num_hidden_nodes": int(len(g.hidden_ids())),
                "num_conns": int(len(g.enabled_connections())),
                "max_depth": int(g.max_depth),
                "uniform_concept_label": ev2["best_concept_labels"][idx],
                "uniform_eot_margin": float(ev2["eot_margin"][idx]),
                "uniform_single_margin": float(ev2["single_margin"][idx]),
                "uniform_u_eot": float(ev2["u_eot"][idx]),
                "uniform_u_mean": float(ev2["u_mean"][idx]),
                "uniform_u_var": float(ev2["u_var"][idx]),
                "margin_drop_2view": float(ev2["single_margin"][idx] - ev2["eot_margin"][idx]),
                "stress_5view_eot_margin": float(ev5["eot_margin"][idx]),
                "stress_5view_u_eot": float(ev5["u_eot"][idx]),
                "stress_5view_u_var": float(ev5["u_var"][idx]),
                "stress_5view_concept_label": ev5["best_concept_labels"][idx],
                "stress_5view_margin_drop": float(ev2["single_margin"][idx] - ev5["eot_margin"][idx]),
            }
        )

    niche_items = evaluated_items[:n_niche]

    # Build uniform EoT-verified niche map (best elite per concept with uniform_eot_margin > 0)
    uniform_niches_2v: dict[str, dict[str, Any]] = {}
    uniform_niches_5v: dict[str, dict[str, Any]] = {}
    for item in evaluated_items:
        if item["uniform_eot_margin"] > 0.0:
            c = item["uniform_concept_label"]
            if c not in uniform_niches_2v or (
                item["uniform_eot_margin"],
                item["uniform_u_eot"],
            ) > (
                uniform_niches_2v[c]["uniform_eot_margin"],
                uniform_niches_2v[c]["uniform_u_eot"],
            ):
                uniform_niches_2v[c] = item
        if item["stress_5view_eot_margin"] > 0.0:
            c5 = item["stress_5view_concept_label"]
            if c5 not in uniform_niches_5v or (
                item["stress_5view_eot_margin"],
                item["stress_5view_u_eot"],
            ) > (
                uniform_niches_5v[c5]["stress_5view_eot_margin"],
                uniform_niches_5v[c5]["stress_5view_u_eot"],
            ):
                uniform_niches_5v[c5] = item

    # Select Top-8 diverse elites ranked strictly by uniform 2-view EoT margin (distinct concepts first)
    top_diverse: list[dict[str, Any]] = []
    used_gids: set[int] = set()
    for item in sorted(
        uniform_niches_2v.values(),
        key=lambda d: (d["uniform_eot_margin"], d["uniform_u_eot"]),
        reverse=True,
    ):
        top_diverse.append(item)
        used_gids.add(item["genome_id"])
    # Supplement if fewer than 8 positive niches
    if len(top_diverse) < 8:
        for item in sorted(
            evaluated_items,
            key=lambda d: (d["uniform_eot_margin"], d["uniform_u_eot"]),
            reverse=True,
        ):
            if len(top_diverse) >= 8:
                break
            if item["genome_id"] not in used_gids:
                top_diverse.append(item)
                used_gids.add(item["genome_id"])

    top8_items = top_diverse[:8]

    # Select Top-3 diverse elites for Kumar-exact LayerizedCPPN UFR audit
    # Prefer distinct concepts with >=1 hidden node so LayerizedCPPN has hidden layers to audit
    top3_candidates = [d for d in top_diverse if d["num_hidden_nodes"] >= 1]
    if len(top3_candidates) < 3:
        for d in top_diverse:
            if d not in top3_candidates:
                top3_candidates.append(d)
    top3_items = top3_candidates[:3]

    # Niche-elite DINOv2 & CLIP eRank across top-1 elite of each uniform-EoT niche
    niche_top_idxs = [d["idx"] for d in uniform_niches_2v.values()]
    if len(niche_top_idxs) >= 2:
        niche_top_genomes = [all_eval_genomes[i] for i in niche_top_idxs]
        niche_top_imgs = renderer.render_batch(niche_top_genomes, render_size=112)
        niche_top_dino = encoder.dinov2.encode(niche_top_imgs).detach().float().cpu()
        niche_top_clip = ev2["clip_embeds"][niche_top_idxs]
        niche_elites_dino_erank = float(effective_rank(niche_top_dino))
        niche_elites_clip_erank = float(effective_rank(niche_top_clip))
    else:
        niche_elites_dino_erank = 0.0
        niche_elites_clip_erank = 0.0

    # 2. Uniform 2-view EoT evaluation of the final population (48 genomes)
    final_pop: list[Genome] = ckpt.get("population", [])
    pop_ev2 = _uniform_clip_eot_eval(
        genomes=final_pop,
        renderer=renderer,
        encoder=encoder,
        obj_embeds=obj_embeds,
        abs_embeds=abs_embeds,
        jitter_views=1,
        max_shift_px=1.0,
        tau=20.0,
        gamma_amb=50.0,
    )
    pop_margins = np.asarray(pop_ev2["eot_margin"], dtype=np.float64)
    pop_uvars = np.asarray(pop_ev2["u_var"], dtype=np.float64)

    # 3. Kumar-exact LayerizedCPPN UFR audit on Top-3 diverse elites
    ufr_records: list[dict[str, Any]] = []
    for rank, item in enumerate(top3_items, start=1):
        genome = all_eval_genomes[item["idx"]]
        audit_genome = _canonicalize_for_renderer(genome)
        audit = audit_genome_kumar_ufr(
            genome=audit_genome,
            renderer=renderer,
            dinov2_encoder=encoder.dinov2,
            render_size=112,
            num_sweeps=ufr_sweeps,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            seed=seed * 10 + rank,
        )
        rec = audit.to_dict()
        rec["regime"] = regime.key
        rec["seed"] = int(seed)
        rec["rank"] = int(rank)
        rec["concept_label"] = item["uniform_concept_label"]
        rec["uniform_eot_margin"] = float(item["uniform_eot_margin"])
        rec["uniform_u_eot"] = float(item["uniform_u_eot"])
        rec["uniform_u_var"] = float(item["uniform_u_var"])
        rec["generation"] = int(item["generation"])
        ufr_records.append(rec)

    def _safe_mean(vals: Sequence[float]) -> float:
        return float(np.mean(vals)) if len(vals) > 0 else 0.0

    def _safe_max(vals: Sequence[float]) -> float:
        return float(np.max(vals)) if len(vals) > 0 else 0.0

    niche_top_margins_2v = [d["uniform_eot_margin"] for d in uniform_niches_2v.values()]
    niche_top_u_eots_2v = [d["uniform_u_eot"] for d in uniform_niches_2v.values()]
    niche_all_uvars_2v = [d["uniform_u_var"] for d in niche_items]
    niche_all_drops_2v = [d["margin_drop_2view"] for d in niche_items]
    niche_all_pos_2v = [1.0 if d["uniform_eot_margin"] > 0.0 else 0.0 for d in niche_items]
    niche_all_pos_5v = [1.0 if d["stress_5view_eot_margin"] > 0.0 else 0.0 for d in niche_items]
    niche_all_uvars_5v = [d["stress_5view_u_var"] for d in niche_items]
    niche_all_margins_5v = [d["stress_5view_eot_margin"] for d in niche_items]
    niche_all_drops_5v = [d["stress_5view_margin_drop"] for d in niche_items]

    ufr_mean: dict[str, float] = {}
    for k in (
        "layerize_max_abs_diff",
        "num_nodes",
        "num_hidden_nodes",
        "num_enabled_conns",
        "max_depth",
        "num_novel_maps",
        "novel_map_fraction",
        "raw_active_hidden_sym_energy",
        "pca_active_hidden_sym_energy",
        "output_sym_energy",
        "col_sweep_straightness",
        "col_sweep_active_straightness",
        "col_sweep_mid_jitter",
        "col_sweep_active_mid_jitter",
        "col_sweep_min_id_retention",
        "col_sweep_sym_energy",
    ):
        vals = [float(r[k]) for r in ufr_records]
        ufr_mean[k] = float(max(vals)) if k == "layerize_max_abs_diff" else _safe_mean(vals)

    arch_sum = summary["archive_summary"]
    div_sum = summary["diversity_stats"]
    comp_sum = summary["complexity_stats"]

    result = {
        "schema_version": 1,
        "regime": regime.key,
        "seed": int(seed),
        "wall_time_s": float(summary["total_wall_time_s"]),
        "eval_time_s": float(time.perf_counter() - t0),
        "metrics": {
            # Archive niche discovery (raw & uniform EoT-verified)
            "raw_num_niches": int(arch_sum["num_niches"]),
            "raw_total_niche_elites": int(arch_sum["total_niche_elites"]),
            "total_branches": int(arch_sum["total_branches"]),
            "uniform_eot_num_niches": int(len(uniform_niches_2v)),
            "uniform_eot_positive_elite_frac": _safe_mean(niche_all_pos_2v),
            "uniform_archive_max_eot_margin": _safe_max([d["uniform_eot_margin"] for d in evaluated_items]),
            "uniform_archive_mean_top_niche_eot_margin": _safe_mean(niche_top_margins_2v),
            "uniform_archive_top8_mean_eot_margin": _safe_mean([d["uniform_eot_margin"] for d in top8_items]),
            "uniform_archive_mean_u_eot": _safe_mean(niche_top_u_eots_2v),
            "uniform_archive_mean_u_var": _safe_mean(niche_all_uvars_2v),
            "uniform_archive_max_u_var": _safe_max(niche_all_uvars_2v),
            "uniform_archive_margin_drop_2view": _safe_mean(niche_all_drops_2v),
            # 5-view EoT jitter stress test
            "stress_5view_num_niches": int(len(uniform_niches_5v)),
            "stress_5view_pos_elite_frac": _safe_mean(niche_all_pos_5v),
            "stress_5view_mean_eot_margin": _safe_mean(niche_all_margins_5v),
            "stress_5view_top8_mean_eot_margin": _safe_mean([d["stress_5view_eot_margin"] for d in top8_items]),
            "stress_5view_mean_u_var": _safe_mean(niche_all_uvars_5v),
            "stress_5view_margin_drop": _safe_mean(niche_all_drops_5v),
            # Uniform final-population EoT quality
            "uniform_final_pop_eot_margin_mean": float(pop_margins.mean()) if pop_margins.size else 0.0,
            "uniform_final_pop_pos_frac": float((pop_margins > 0.0).mean()) if pop_margins.size else 0.0,
            "uniform_final_pop_u_var_mean": float(pop_uvars.mean()) if pop_uvars.size else 0.0,
            # Representation diversity & exploration (all uniform view-0 embeddings)
            "final_dino_erank": float(div_sum["final_dino_erank"]),
            "final_dino_koleo": float(div_sum["final_dino_koleo"]),
            "final_clip_erank": float(div_sum["final_clip_erank"]),
            "final_clip_koleo": float(div_sum["final_clip_koleo"]),
            "niche_elites_dino_erank": float(niche_elites_dino_erank),
            "niche_elites_clip_erank": float(niche_elites_clip_erank),
            "mean_late_revisit_rate": float(div_sum["mean_late_revisit_rate"]),
            # CPPN complexity
            "final_mean_nodes": float(comp_sum["final_mean_nodes"]),
            "final_max_nodes": int(comp_sum["final_max_nodes"]),
            "final_mean_conns": float(comp_sum["final_mean_conns"]),
            "final_max_conns": int(comp_sum["final_max_conns"]),
            "final_mean_depth": float(comp_sum["final_mean_depth"]),
            "final_active_species": int(comp_sum["final_active_species"]),
            # Per-run Top-3 Kumar UFR summary
            "ufr_max_abs_diff": float(ufr_mean["layerize_max_abs_diff"]),
            "ufr_novel_map_fraction": float(ufr_mean["novel_map_fraction"]),
            "ufr_num_novel_maps": float(ufr_mean["num_novel_maps"]),
            "ufr_raw_hidden_sym": float(ufr_mean["raw_active_hidden_sym_energy"]),
            "ufr_pca_hidden_sym": float(ufr_mean["pca_active_hidden_sym_energy"]),
            "ufr_output_sym": float(ufr_mean["output_sym_energy"]),
            "ufr_col_sweep_active_straightness": float(ufr_mean["col_sweep_active_straightness"]),
            "ufr_col_sweep_active_mid_jitter": float(ufr_mean["col_sweep_active_mid_jitter"]),
            "ufr_col_sweep_min_id_retention": float(ufr_mean["col_sweep_min_id_retention"]),
            "ufr_col_sweep_sym_energy": float(ufr_mean["col_sweep_sym_energy"]),
        },
        "uniform_discovered_concepts": sorted(uniform_niches_2v.keys()),
        "top8_diverse_elites": top8_items,
        "top3_ufr_audits": ufr_records,
    }

    eval_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"  [uniform eval done in {result['eval_time_s']:.1f}s] {regime.key} seed={seed}: "
        f"niches={result['metrics']['uniform_eot_num_niches']} (raw={result['metrics']['raw_num_niches']}), "
        f"top8_EoT={result['metrics']['uniform_archive_top8_mean_eot_margin']:+.4f}, "
        f"uVar2v={result['metrics']['uniform_archive_mean_u_var']:.2e}, "
        f"DINO_eRank={result['metrics']['final_dino_erank']:.1f}, "
        f"CLIP_eRank={result['metrics']['final_clip_erank']:.1f}, "
        f"rev={result['metrics']['mean_late_revisit_rate']:.4f}, "
        f"UFR_id={result['metrics']['ufr_col_sweep_min_id_retention']:.3f}, "
        f"UFR_jit={result['metrics']['ufr_col_sweep_active_mid_jitter']:.4f}",
        flush=True,
    )
    return result


# Higher-is-better directionality for paired win counts (True = higher better, False = lower better)
METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "raw_num_niches": True,
    "uniform_eot_num_niches": True,
    "uniform_eot_positive_elite_frac": True,
    "uniform_archive_max_eot_margin": True,
    "uniform_archive_mean_top_niche_eot_margin": True,
    "uniform_archive_top8_mean_eot_margin": True,
    "uniform_archive_mean_u_eot": True,
    "uniform_archive_mean_u_var": False,
    "uniform_archive_max_u_var": False,
    "uniform_archive_margin_drop_2view": False,
    "stress_5view_num_niches": True,
    "stress_5view_pos_elite_frac": True,
    "stress_5view_mean_eot_margin": True,
    "stress_5view_top8_mean_eot_margin": True,
    "stress_5view_mean_u_var": False,
    "stress_5view_margin_drop": False,
    "uniform_final_pop_eot_margin_mean": True,
    "uniform_final_pop_pos_frac": True,
    "uniform_final_pop_u_var_mean": False,
    "final_dino_erank": True,
    "final_dino_koleo": True,
    "final_clip_erank": True,
    "final_clip_koleo": True,
    "niche_elites_dino_erank": True,
    "niche_elites_clip_erank": True,
    "mean_late_revisit_rate": False,
    "final_mean_nodes": True,
    "final_mean_conns": True,
    "final_mean_depth": True,
    "ufr_novel_map_fraction": True,
    "ufr_num_novel_maps": True,
    "ufr_col_sweep_active_straightness": True,
    "ufr_col_sweep_active_mid_jitter": False,
    "ufr_col_sweep_min_id_retention": True,
}


def aggregate_results(
    eval_results: dict[tuple[str, int], dict[str, Any]],
    trajectories: dict[tuple[str, int], list[dict[str, Any]]],
    seeds: Sequence[int],
    generations: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Aggregate per-run metrics into 3-seed mean +/- std, paired win counts, JSON & CSV."""
    sample_metrics = next(iter(eval_results.values()))["metrics"]
    metric_keys = list(sample_metrics.keys())

    regime_agg: dict[str, dict[str, Any]] = {}
    for regime in REGIMES:
        per_metric: dict[str, dict[str, Any]] = {}
        for k in metric_keys:
            vals = [float(eval_results[(regime.key, s)]["metrics"][k]) for s in seeds]
            arr = np.asarray(vals, dtype=np.float64)
            per_metric[k] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=0)),
                "std_sample": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
                "per_seed": {str(s): float(v) for s, v in zip(seeds, vals)},
            }

        # Aggregate all 9 UFR elites directly across the 3 seeds (3 elites/seed x 3 seeds = 9 elites)
        all_ufr_elites: list[dict[str, Any]] = []
        for s in seeds:
            all_ufr_elites.extend(eval_results[(regime.key, s)]["top3_ufr_audits"])
        ufr_9elite_agg: dict[str, dict[str, float]] = {}
        ufr_keys = (
            "layerize_max_abs_diff",
            "num_nodes",
            "num_hidden_nodes",
            "num_enabled_conns",
            "max_depth",
            "num_novel_maps",
            "novel_map_fraction",
            "raw_active_hidden_sym_energy",
            "pca_active_hidden_sym_energy",
            "output_sym_energy",
            "col_sweep_straightness",
            "col_sweep_active_straightness",
            "col_sweep_mid_jitter",
            "col_sweep_active_mid_jitter",
            "col_sweep_min_id_retention",
            "col_sweep_sym_energy",
        )
        for uk in ufr_keys:
            uvals = np.asarray([float(e[uk]) for e in all_ufr_elites], dtype=np.float64)
            ufr_9elite_agg[uk] = {
                "mean": float(uvals.mean()) if uvals.size else 0.0,
                "std": float(uvals.std(ddof=0)) if uvals.size else 0.0,
                "max": float(uvals.max()) if uvals.size else 0.0,
                "min": float(uvals.min()) if uvals.size else 0.0,
            }

        regime_agg[regime.key] = {
            "short_label": regime.short_label,
            "display_label": regime.display_label,
            "config": {
                "lambda_epi": regime.lambda_epi,
                "lambda_prag": regime.lambda_prag,
                "use_eot": regime.use_eot,
                "gamma_amb": regime.gamma_amb,
            },
            "metrics": per_metric,
            "ufr_9elite_summary": ufr_9elite_agg,
            "ufr_9elites": all_ufr_elites,
        }

    # Paired seed win counts: Full EoT-EFE vs Control A, Full EoT-EFE vs Control B, Control B vs Control A
    paired: dict[str, dict[str, Any]] = {}
    comparisons = (
        ("full_vs_control_a", "full_eot_efe", "control_a_no_bald"),
        ("full_vs_control_b", "full_eot_efe", "control_b_no_eot"),
        ("control_b_vs_control_a", "control_b_no_eot", "control_a_no_bald"),
    )
    for comp_name, lhs_key, rhs_key in comparisons:
        comp_dict: dict[str, Any] = {}
        for k, higher_better in METRIC_HIGHER_IS_BETTER.items():
            if k not in sample_metrics:
                continue
            wins = 0
            ties = 0
            deltas: list[float] = []
            for s in seeds:
                lv = float(eval_results[(lhs_key, s)]["metrics"][k])
                rv = float(eval_results[(rhs_key, s)]["metrics"][k])
                deltas.append(lv - rv)
                if abs(lv - rv) <= 1e-12:
                    ties += 1
                elif (lv > rv) if higher_better else (lv < rv):
                    wins += 1
            d_arr = np.asarray(deltas, dtype=np.float64)
            comp_dict[k] = {
                "wins": int(wins),
                "ties": int(ties),
                "total_seeds": len(seeds),
                "higher_is_better": higher_better,
                "mean_delta": float(d_arr.mean()),
                "std_delta": float(d_arr.std(ddof=0)),
                "per_seed_delta": {str(s): float(d) for s, d in zip(seeds, deltas)},
            }
        paired[comp_name] = comp_dict

    # Trajectory mean +/- std arrays per regime
    traj_agg: dict[str, dict[str, Any]] = {}
    traj_fields = (
        "num_niches",
        "effective_rank",
        "clip_effective_rank",
        "revisit_rate",
        "mean_nodes",
        "mean_conns",
        "mean_depth",
    )
    for regime in REGIMES:
        traj_agg[regime.key] = {}
        for field in traj_fields:
            mat = np.zeros((len(seeds), generations), dtype=np.float64)
            for s_idx, s in enumerate(seeds):
                recs = trajectories[(regime.key, s)]
                by_gen = {int(r["gen"]): float(r.get(field, 0.0)) for r in recs}
                last_v = 0.0
                for g in range(generations):
                    if g in by_gen:
                        last_v = by_gen[g]
                    mat[s_idx, g] = last_v
            traj_agg[regime.key][field] = {
                "mean": mat.mean(axis=0).tolist(),
                "std": mat.std(axis=0, ddof=0).tolist(),
            }

    full_summary = {
        "experiment": "phase10e_controlled_ablation",
        "generations": int(generations),
        "seeds": list(seeds),
        "regimes": regime_agg,
        "paired_comparisons": paired,
        "per_run": {
            f"{r.key}_seed{s}": eval_results[(r.key, s)]
            for r in REGIMES
            for s in seeds
        },
        "trajectories": traj_agg,
    }

    summary_json_path = output_dir / "summary.json"
    summary_json_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    # Write flat summary.csv (per-run rows + mean/std aggregate rows)
    csv_path = output_dir / "summary.csv"
    fieldnames = ["row_type", "regime", "seed", "wall_time_s"] + metric_keys
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for regime in REGIMES:
            for s in seeds:
                ev = eval_results[(regime.key, s)]
                row: dict[str, Any] = {
                    "row_type": "run",
                    "regime": regime.key,
                    "seed": s,
                    "wall_time_s": round(float(ev["wall_time_s"]), 2),
                }
                for k in metric_keys:
                    row[k] = ev["metrics"][k]
                writer.writerow(row)
        for regime in REGIMES:
            mean_row: dict[str, Any] = {
                "row_type": "mean",
                "regime": regime.key,
                "seed": "all",
                "wall_time_s": round(
                    float(np.mean([eval_results[(regime.key, s)]["wall_time_s"] for s in seeds])), 2
                ),
            }
            std_row: dict[str, Any] = {
                "row_type": "std",
                "regime": regime.key,
                "seed": "all",
                "wall_time_s": round(
                    float(np.std([eval_results[(regime.key, s)]["wall_time_s"] for s in seeds], ddof=0)), 2
                ),
            }
            for k in metric_keys:
                mean_row[k] = regime_agg[regime.key]["metrics"][k]["mean"]
                std_row[k] = regime_agg[regime.key]["metrics"][k]["std"]
            writer.writerow(mean_row)
            writer.writerow(std_row)

    return full_summary


def generate_ablation_curves_figure(
    summary: dict[str, Any],
    save_path: Path,
) -> Path:
    """Generate publication-grade 4-panel Phase 10E ablation figure with 3-seed mean +/- std."""
    gens = np.arange(int(summary["generations"]))
    trajs = summary["trajectories"]
    regimes_data = summary["regimes"]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=180, facecolor="white")
    ax_niche, ax_erank, ax_rev, ax_ufr = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Positive Niches Discovered over Generations ---
    for r in REGIMES:
        m = np.asarray(trajs[r.key]["num_niches"]["mean"])
        s = np.asarray(trajs[r.key]["num_niches"]["std"])
        u_final = regimes_data[r.key]["metrics"]["uniform_eot_num_niches"]["mean"]
        u_std = regimes_data[r.key]["metrics"]["uniform_eot_num_niches"]["std"]
        label = f"{r.short_label} (EoT-verified: {u_final:.1f}±{u_std:.1f})"
        ax_niche.plot(gens, m, color=r.color, lw=2.3, label=label)
        ax_niche.fill_between(gens, np.maximum(0.0, m - s), m + s, color=r.color, alpha=0.18)
        # Mark uniform EoT-verified final niche count at gen 199
        ax_niche.scatter(
            [gens[-1]],
            [u_final],
            color=r.color,
            marker=r.marker,
            s=58,
            edgecolor="black",
            linewidth=0.9,
            zorder=5,
        )
    ax_niche.set_title("A. Positive Concept Niches Discovered (of 64)")
    ax_niche.set_xlabel("Generation")
    ax_niche.set_ylabel("Distinct Positive Niches")
    ax_niche.set_xlim(0, gens[-1] + 5)
    ax_niche.grid(True, alpha=0.28, linestyle="--")
    ax_niche.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax_niche.text(
        0.98,
        0.04,
        "Markers at gen 199 = uniform 2-view EoT-verified niches",
        transform=ax_niche.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#475569",
    )

    # --- Panel B: Archive DINOv2 & CLIP Effective Rank ---
    for r in REGIMES:
        dm = np.asarray(trajs[r.key]["effective_rank"]["mean"])
        ds = np.asarray(trajs[r.key]["effective_rank"]["std"])
        cm = np.asarray(trajs[r.key]["clip_effective_rank"]["mean"])
        cs = np.asarray(trajs[r.key]["clip_effective_rank"]["std"])
        ax_erank.plot(gens, dm, color=r.color, lw=2.3, linestyle="-", label=f"{r.short_label} — DINOv2 ({dm[-1]:.1f})")
        ax_erank.fill_between(gens, dm - ds, dm + ds, color=r.color, alpha=0.16)
        ax_erank.plot(gens, cm, color=r.color, lw=1.8, linestyle="--", label=f"{r.short_label} — CLIP ({cm[-1]:.1f})")
        ax_erank.fill_between(gens, cm - cs, cm + cs, color=r.color, alpha=0.09)
    ax_erank.set_title("B. Archive Representation Diversity (DINOv2 & CLIP eRank)")
    ax_erank.set_xlabel("Generation")
    ax_erank.set_ylabel("Effective Rank (higher = broader exploration)")
    ax_erank.set_xlim(0, gens[-1])
    ax_erank.grid(True, alpha=0.28, linestyle="--")
    ax_erank.legend(loc="lower right", ncol=1, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    # --- Panel C: Late Revisit Rate & CPPN Complexity (Mean Nodes) ---
    ax_rev_r = ax_rev.twinx()
    for r in REGIMES:
        # Smooth revisit rate with 10-gen rolling window (from gen >= 10) for readability
        rm = np.asarray(trajs[r.key]["revisit_rate"]["mean"])
        rs = np.asarray(trajs[r.key]["revisit_rate"]["std"])
        late_mean = regimes_data[r.key]["metrics"]["mean_late_revisit_rate"]["mean"]
        late_std = regimes_data[r.key]["metrics"]["mean_late_revisit_rate"]["std"]
        kernel = np.ones(9) / 9.0
        rm_smooth = np.convolve(rm, kernel, mode="same")
        rs_smooth = np.convolve(rs, kernel, mode="same")
        ax_rev.plot(
            gens[10:],
            rm_smooth[10:],
            color=r.color,
            lw=2.3,
            linestyle="-",
            label=f"{r.short_label} Revisit ({late_mean:.3f}±{late_std:.3f})",
        )
        ax_rev.fill_between(
            gens[10:],
            np.maximum(0.0, rm_smooth[10:] - rs_smooth[10:]),
            rm_smooth[10:] + rs_smooth[10:],
            color=r.color,
            alpha=0.16,
        )

        nm = np.asarray(trajs[r.key]["mean_nodes"]["mean"])
        ns = np.asarray(trajs[r.key]["mean_nodes"]["std"])
        ax_rev_r.plot(
            gens,
            nm,
            color=r.color,
            lw=1.7,
            linestyle=":",
            label=f"{r.short_label} Nodes ({nm[-1]:.1f})",
        )
        ax_rev_r.fill_between(gens, nm - ns, nm + ns, color=r.color, alpha=0.07)

    ax_rev.set_title("C. Late Revisit Rate (solid) & CPPN Nodes (dotted)")
    ax_rev.set_xlabel("Generation")
    ax_rev.set_ylabel("DINOv2 Revisit Rate (lower = less mode collapse)")
    ax_rev_r.set_ylabel("Mean CPPN Nodes (dotted)")
    ax_rev.set_xlim(0, gens[-1])
    max_rev_y = max(
        0.15,
        max(float(np.max(trajs[r.key]["revisit_rate"]["mean"][10:])) * 1.35 for r in REGIMES),
    )
    ax_rev.set_ylim(0.0, min(1.05, max_rev_y))
    ax_rev.grid(True, alpha=0.28, linestyle="--")

    # Combine legends cleanly outside/top of Panel C
    h1, l1 = ax_rev.get_legend_handles_labels()
    h2, l2 = ax_rev_r.get_legend_handles_labels()
    ax_rev.legend(
        h1 + h2,
        l1 + l2,
        loc="upper left",
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        ncol=1,
    )

    # --- Panel D: LayerizedCPPN Kumar-Exact UFR Bar Comparison (9 elites/regime) ---
    ufr_specs = [
        ("novel_map_fraction", "Novel Maps\n(frac)", 1.0),
        ("col_sweep_active_straightness", "Col-Sweep\nStraightness", 1.0),
        ("col_sweep_min_id_retention", "Min ID\nRetention", 1.0),
        ("col_sweep_active_mid_jitter", "Mid-Sweep\nJitter (×100)", 100.0),
    ]
    x = np.arange(len(ufr_specs))
    width = 0.25
    for idx, r in enumerate(REGIMES):
        u9 = regimes_data[r.key]["ufr_9elite_summary"]
        means = [u9[k]["mean"] * scale for k, _, scale in ufr_specs]
        stds = [u9[k]["std"] * scale for k, _, scale in ufr_specs]
        offset = (idx - 1) * width
        bars = ax_ufr.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=3.5,
            color=r.color,
            alpha=0.88,
            edgecolor="#1e293b",
            linewidth=0.7,
            label=r.short_label,
        )
        for bar, val, err in zip(bars, means, stds):
            ax_ufr.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + err + 0.025,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#0f172a",
                fontweight="bold",
            )

    ax_ufr.set_title("D. LayerizedCPPN UFR Audit (Top-3 × 3 Seeds = 9 Elites)")
    ax_ufr.set_xticks(x)
    ax_ufr.set_xticklabels([lbl for _, lbl, _ in ufr_specs])
    ax_ufr.set_ylabel("Metric Value (mean ± std across 9 elites)")
    ax_ufr.set_ylim(0.0, max(1.25, ax_ufr.get_ylim()[1] * 1.15))
    ax_ufr.grid(True, axis="y", alpha=0.28, linestyle="--")
    ax_ufr.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Phase 10E Controlled 3-Seed Ablation (200 Gens, ViT-B/32, 64-Concept Multi-Niche Archive)\n"
        "Isolating BALD Epistemic Value (Control A) and EoT Pragmatic Hardening (Control B)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, facecolor="white")
    plt.close(fig)
    return save_path


@torch.no_grad()
def generate_seed42_showcase_figure(
    output_dir: Path,
    eval_results: dict[tuple[str, int], dict[str, Any]],
    save_path: Path,
    seed: int = 42,
    tile_size: int = 256,
    top_k: int = 8,
    device: torch.device | str = "cpu",
) -> Path:
    """Render 3-row x 8-col 256x256 side-by-side comparison of Seed 42 Top-8 elites."""
    fig, axes = plt.subplots(
        len(REGIMES),
        top_k,
        figsize=(top_k * 2.55 + 0.9, len(REGIMES) * 3.15 + 1.0),
        dpi=150,
        facecolor="#0f1117",
        squeeze=False,
    )

    for row_idx, r in enumerate(REGIMES):
        run_dir = output_dir / r.key / f"seed_{seed}"
        ckpt = torch.load(_find_latest_checkpoint(run_dir), map_location="cpu", weights_only=False)
        cppn_cfg = _cppn_cfg_from_ckpt(ckpt, render_size=112)
        renderer = CPPNRenderer(cppn_cfg, device=device)
        archive = MultiNicheBranchingArchive()
        archive.load_state_dict(ckpt["archive"])

        # Index all genomes in archive by genome_id
        genome_map: dict[int, Genome] = {}
        for bucket in archive.niches.values():
            for e in bucket:
                genome_map[int(e.genome.genome_id)] = e.genome
        for e in archive.frontier_pool:
            genome_map.setdefault(int(e.genome.genome_id), e.genome)

        ev = eval_results[(r.key, seed)]
        top_items = ev["top8_diverse_elites"][:top_k]
        m = ev["metrics"]

        for col_idx in range(top_k):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#0f1117")
            if col_idx < len(top_items):
                item = top_items[col_idx]
                gid = int(item["genome_id"])
                genome = genome_map[gid]
                img = renderer.render_batch([genome], render_size=tile_size)[0]
                img_np = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                ax.imshow(img_np, interpolation="bilinear")
                margin = float(item["uniform_eot_margin"])
                sign = "+" if margin >= 0 else ""
                ax.set_title(
                    f"#{col_idx + 1} {item['uniform_concept_label']}\n"
                    f"EoT {sign}{margin:.3f} | g{item['generation']} | {item['num_nodes']}N/{item['num_conns']}E",
                    fontsize=8.2,
                    color="#f1f5f9",
                    fontweight="bold" if margin > 0 else "normal",
                    pad=4,
                )
                edge_col = "#22c55e" if margin > 0 else "#64748b"
                for spine in ax.spines.values():
                    spine.set_edgecolor(edge_col)
                    spine.set_linewidth(1.5 if margin > 0 else 0.9)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])

            if col_idx == 0:
                ax.set_ylabel(
                    f"{r.short_label}\n"
                    f"EoT niches: {m['uniform_eot_num_niches']}\n"
                    f"DINO eRank: {m['final_dino_erank']:.1f}\n"
                    f"Rev: {m['mean_late_revisit_rate']:.3f}",
                    color="#f8fafc",
                    fontsize=9.2,
                    fontweight="bold",
                    labelpad=8,
                )

    fig.suptitle(
        f"Phase 10E Controlled Ablation — Seed {seed} Top-{top_k} Diverse Elites ({tile_size}×{tile_size}, Uniform 2-View EoT Margin)",
        fontsize=13.5,
        color="#f8fafc",
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.955))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 10E 3-seed x 3-regime 200-gen controlled ablation."
    )
    parser.add_argument("--config", type=str, default="configs/semantic_branching_efe.yaml")
    parser.add_argument("--output-dir", type=str, default="outputs/phase10_ablation")
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--seeds", type=str, default="42,137,256")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--ufr-sweeps", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume completed/partial runs.")
    parser.add_argument("--eval-only", action="store_true", help="Skip evolution; re-run evaluation & plots.")
    parser.add_argument("--force-reval", action="store_true", help="Recompute cached uniform_eval.json files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if device.type == "cpu" and args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = REPO_ROOT / cfg_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    base_cfg = load_config(cfg_path)

    t_all = time.perf_counter()
    print(
        f"=== Phase 10E Controlled Ablation ===\n"
        f"Output dir  : {output_dir}\n"
        f"Device      : {device}\n"
        f"Generations : {args.generations}\n"
        f"Seeds       : {seeds}\n"
        f"Threads     : {torch.get_num_threads()}\n"
        f"Regimes     : {[r.key for r in REGIMES]}",
        flush=True,
    )

    # Load shared frozen MultiBackboneEncoder + CLIP text prototypes ONCE
    print(f"Loading shared MultiBackboneEncoder on {device} (DINOv2-S/14 + CLIP ViT-B/32)...", flush=True)
    shared_encoder = MultiBackboneEncoder(
        dinov2_model_name="facebook/dinov2-small",
        clip_model_name="openai/clip-vit-base-patch32",
        device=device,
        dinov2_pooling="cls",
        use_amp_bf16=True,
        cpu_bf16=True,
    )
    print("Encoding shared 64 concrete & 10 abstract CLIP text prototypes...", flush=True)
    obj_embeds = encode_clip_text_prototypes(
        CONCRETE_CONCEPT_PROMPTS_64,
        model_name="openai/clip-vit-base-patch32",
        device=device,
    )
    abs_embeds = encode_clip_text_prototypes(
        ABSTRACT_CONTROL_PROMPTS_10,
        model_name="openai/clip-vit-base-patch32",
        device=device,
    )

    # Execute all 3 regimes x 3 seeds (interleaved by seed so Seed 42 finishes early across all 3 regimes)
    total_runs = len(seeds) * len(REGIMES)
    completed_count = 0
    eval_results: dict[tuple[str, int], dict[str, Any]] = {}
    trajectories: dict[tuple[str, int], list[dict[str, Any]]] = {}

    for seed in seeds:
        for regime in REGIMES:
            completed_count += 1
            run_dir = output_dir / regime.key / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            if not args.eval_only:
                if args.resume and _is_run_complete(run_dir, args.generations):
                    print(
                        f"\n[{completed_count}/{total_runs}] SKIP already complete: {regime.key} seed={seed}",
                        flush=True,
                    )
                else:
                    print(
                        f"\n[{completed_count}/{total_runs}] RUN {regime.key} seed={seed} "
                        f"(lambda_epi={regime.lambda_epi}, lambda_prag={regime.lambda_prag}, "
                        f"use_eot={regime.use_eot}, gamma_amb={regime.gamma_amb})",
                        flush=True,
                    )
                    cfg = _build_run_config(
                        base_cfg,
                        generations=args.generations,
                        seed=seed,
                        device=str(device),
                    )
                    cfg.observer.lambda_prag = regime.lambda_prag
                    cfg.observer.gamma_amb = regime.gamma_amb

                    observer = EoTSemanticEfeObserver(
                        object_text_embeds=obj_embeds,
                        abstract_text_embeds=abs_embeds,
                        concept_labels=CONCRETE_CONCEPT_LABELS_64,
                        abstract_labels=ABSTRACT_CONTROL_LABELS_10,
                        dino_dim=shared_encoder.dino_dim,
                        clip_dim=shared_encoder.clip_dim,
                        lambda_epi=regime.lambda_epi,
                        lambda_prag=regime.lambda_prag,
                        use_eot=regime.use_eot,
                        tau=cfg.observer.tau,
                        gamma_amb=regime.gamma_amb,
                        num_features=cfg.observer.rff_dim,
                        lengthscales=cfg.observer.rff_lengthscales,
                        prior_precision=cfg.observer.prior_precision,
                        sigma0_sq=cfg.observer.sigma0_sq,
                        alpha_jit=cfg.encoder.alpha_jit,
                        cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
                        seed=seed,
                        device=device,
                    )

                    runner = BranchingEvolutionRunner(
                        cfg=cfg,
                        output_dir=run_dir,
                        lambda_prag=regime.lambda_prag,
                        tau=cfg.observer.tau,
                        gamma_amb=regime.gamma_amb,
                        margin_threshold=cfg.branching.margin_threshold,
                        elites_per_niche=cfg.branching.elites_per_niche,
                        max_frontier_size=cfg.branching.max_frontier_size,
                        branch_interval=cfg.branching.branch_interval,
                        branch_inject_count=cfg.branching.branch_inject_count,
                        branch_children_per_parent=cfg.branching.branch_children_per_parent,
                        encoder=shared_encoder,
                        observer=observer,
                        resume=bool(args.resume),
                    )
                    runner.run(
                        verbose=True,
                        render_showcase=False,
                    )

            # Immediately run uniform EoT + Kumar UFR audit for this run
            eval_results[(regime.key, seed)] = evaluate_run_uniformly(
                regime=regime,
                seed=seed,
                run_dir=run_dir,
                encoder=shared_encoder,
                obj_embeds=obj_embeds,
                abs_embeds=abs_embeds,
                ufr_sweeps=args.ufr_sweeps,
                force_reval=args.force_reval,
                device=device,
            )
            trajectories[(regime.key, seed)] = _load_jsonl(run_dir / "metrics.jsonl")

    # Aggregate results -> summary.json & summary.csv
    print("\nAggregating 3-seed x 3-regime results -> summary.json & summary.csv...", flush=True)
    full_summary = aggregate_results(
        eval_results=eval_results,
        trajectories=trajectories,
        seeds=seeds,
        generations=args.generations,
        output_dir=output_dir,
    )

    # Generate publication-grade figures
    curves_path = output_dir / "phase10_ablation_curves.png"
    print(f"Generating 4-panel ablation curves -> {curves_path}", flush=True)
    generate_ablation_curves_figure(full_summary, curves_path)

    showcase_seed = 42 if 42 in seeds else seeds[0]
    showcase_path = output_dir / f"phase10_ablation_showcases_seed{showcase_seed}.png"
    print(f"Generating Seed {showcase_seed} Top-8 256x256 showcase -> {showcase_path}", flush=True)
    generate_seed42_showcase_figure(
        output_dir=output_dir,
        eval_results=eval_results,
        save_path=showcase_path,
        seed=showcase_seed,
        tile_size=256,
        top_k=8,
        device=device,
    )

    total_elapsed = time.perf_counter() - t_all
    print(f"\n=== Phase 10E Controlled Ablation Complete in {total_elapsed / 60.0:.2f} min ===", flush=True)
    print(f"Summary JSON : {output_dir / 'summary.json'}", flush=True)
    print(f"Summary CSV  : {output_dir / 'summary.csv'}", flush=True)
    print(f"Curves PNG   : {curves_path}", flush=True)
    print(f"Showcase PNG : {showcase_path}", flush=True)


if __name__ == "__main__":
    main()

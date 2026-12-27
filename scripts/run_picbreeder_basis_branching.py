"""Phase 12B: Picbreeder-Exact [-1, 1] Basis + EoT Branching + Exaptation Experiment.

Tests Kumar et al. (2025) App. A.1-A.2 Picbreeder-exact zero-centered basis
(activation_preset="picbreeder", activations=["gaussian","sin","cos","tanh","sigmoid","identity"],
radial_scale=1.4, color_mode="picbreeder_hsv") under Phase 10D EoT-Hardened Semantic EFE
with Multi-Niche Branching (ViT-B/16, lambda_prag=1.5, 300 gens), compared apples-to-apples
against the existing Default [0, 1] HSV ViT-B/16 run at Gen 300.

Pipeline:
1. Run 300 generations of BranchingEvolutionRunner with the Picbreeder-exact [-1, 1] basis
   into outputs/paper1/phase12_picbreeder_basis/ (with torch.set_num_threads(4) and checkpointing).
2. Compare directly against outputs/paper1/phase10_branching_vitb16_1000/ at Gen 300 (gen_0299.pt +
   metrics.jsonl[0:300]) on positive niches, EoT margins, DINOv2 & CLIP eRank, archive mean
   bilateral symmetry energy L_sym,out, HSV hue-wrap / rainbow banding rate, late revisit rate,
   and complexity.
3. Select top 2 bilateral / iconic niches discovered by the Picbreeder-exact basis (preferring
   butterfly, skull, mask, face, eye, apple) and run 80-gen ExaptationBurstRunner bursts
   preserving activation_preset="picbreeder", radial_scale=1.4, color_mode="picbreeder_hsv",
   and the 6-activation Picbreeder set (no 'abs').
4. Audit Before & After genomes with Kumar-exact LayerizedCPPN UFR metrics and quantitative
   HSV hue-wrap / rainbow corona banding diagnostics across top-4 sensitive weight sweeps.
5. Render publication visuals:
   - outputs/paper1/phase12_picbreeder_basis/picbreeder_basis_showcase_512.png (Top-12 512x512 elites)
   - outputs/paper1/phase12_picbreeder_basis/picbreeder_basis_exapted_512.png (Before -> After + 2x2 weight sweep)
   - outputs/paper1/phase12_picbreeder_basis/summary.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import CPPNConfig, ExperimentConfig, load_config, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.diagnostics.layerize import (
    LayerizedCPPN,
    _rgb_bilateral_symmetry_energy,
)
from efe_picbreeder.diagnostics.semantic_emergence import audit_genome_kumar_ufr
from efe_picbreeder.encoder import MultiBackboneEncoder
from efe_picbreeder.engine.branching_archive import (
    BranchingEvolutionRunner,
    MultiNicheBranchingArchive,
    NicheEntry,
)
from efe_picbreeder.engine.exaptation import (
    CLIPTextEncoderCache,
    DetailAwareEoTCritic,
    ExaptationBurstConfig,
    ExaptationBurstResult,
    ExaptationBurstRunner,
)

from efe_picbreeder.provenance import build_provenance, run_is_reusable, write_provenance

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIVATION_ID_TO_NAME = {v: k for k, v in ACTIVATION_NAME_TO_ID.items()}

PICBREEDER_ACTIVATIONS: tuple[str, ...] = (
    "gaussian",
    "sin",
    "cos",
    "tanh",
    "sigmoid",
    "identity",
)

# Priority order for selecting top 2 bilateral / iconic niches for exaptation
PRIMARY_BILATERAL_ICONIC: tuple[str, ...] = (
    "butterfly",
    "skull",
    "mask",
    "human face",
    "alien face",
    "cat face",
    "fox face",
    "lion face",
    "wolf face",
    "robot face",
    "eye",
    "apple",
)

SECONDARY_BILATERAL_ICONIC: tuple[str, ...] = (
    "moth",
    "owl",
    "heart",
    "bat",
    "ghost",
    "spider",
    "frog",
    "crown",
    "flower",
    "beetle",
    "dragonfly",
)

ALL_BILATERAL_ICONIC_SET: frozenset[str] = frozenset(
    PRIMARY_BILATERAL_ICONIC + SECONDARY_BILATERAL_ICONIC
)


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


def _verify_no_abs_nodes(genomes: Sequence[Genome], context: str) -> None:
    """Ensure 'abs' activation never entered Picbreeder-exact evolved genomes."""
    abs_id = ACTIVATION_NAME_TO_ID["abs"]
    for g in genomes:
        for node in g.nodes.values():
            if node.activation_id == abs_id:
                raise AssertionError(
                    f"Unexpected 'abs' activation found in genome {g.genome_id} during {context}!"
                )


def _mean_std_med(vals: Sequence[float]) -> dict[str, float]:
    raw = np.asarray(vals, dtype=np.float64)
    arr = raw[np.isfinite(raw)]
    if arr.size == 0:
        return {"mean": float("nan"), "std": 0.0, "median": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


@torch.no_grad()
def _analyze_genome_optics_with_raw(
    genome: Genome,
    renderer: CPPNRenderer,
    render_size: int = 112,
) -> tuple[dict[str, Any], torch.Tensor]:
    """Compute bilateral symmetry L_sym,out, HSV hue-wrap diagnostics, and raw_out in one forward pass."""
    canon = _canonicalize_for_renderer(genome)
    layerized = LayerizedCPPN(canon, renderer)
    _, raw_out, rgb_batch = layerized.forward_with_activations(render_size=render_size)
    rgb = rgb_batch[0].detach().float().cpu().clamp(0.0, 1.0)  # (3, H, W)
    raw = raw_out.detach().float().cpu()  # (3, H, W)

    l_sym_out, l_sym_raw_mse = _rgb_bilateral_symmetry_energy(rgb)

    raw_h = raw[0]
    raw_s = raw[1]
    raw_v = raw[2]
    mode = renderer.cfg.color_mode
    if mode == "hsv":
        h_eff = raw_h % 1.0
        s_eff = torch.sigmoid(raw_s)
        v_eff = torch.sigmoid(raw_v)
    elif mode == "picbreeder_hsv":
        h_eff = raw_h % 1.0
        s_eff = raw_s.clamp(0.0, 1.0)
        v_eff = raw_v.abs().clamp(0.0, 1.0)
    else:
        # Fallback for RGB mode (not expected here)
        h_eff = raw_h % 1.0
        s_eff = torch.zeros_like(raw_s)
        v_eff = rgb.max(dim=0).values

    chromatic_mask = (s_eff > 0.25) & (v_eff > 0.15)
    chromatic_frac = float(chromatic_mask.float().mean().item())
    achromatic_frac = float((s_eff < 0.05).float().mean().item())
    raw_h_span = float((raw_h.max() - raw_h.min()).item())

    num_chrom = int(chromatic_mask.sum().item())
    if num_chrom >= 10:
        chrom_h = raw_h[chromatic_mask]
        chromatic_raw_h_span = float((chrom_h.max() - chrom_h.min()).item())
        h_bins = torch.clamp((h_eff[chromatic_mask] * 6.0).floor().long(), 0, 5)
        counts = torch.bincount(h_bins, minlength=6).float() / float(raw_h.numel())
        hue_sectors_covered = int((counts >= 0.01).sum().item())
    else:
        chromatic_raw_h_span = 0.0
        hue_sectors_covered = 0

    # Mean step of the unwrapped raw hue over the neighboring pixel pairs that are both visibly chromatic (0 without any)
    dh_x = (raw_h[:, 1:] - raw_h[:, :-1]).abs()
    dh_y = (raw_h[1:, :] - raw_h[:-1, :]).abs()
    mx = chromatic_mask[:, 1:] & chromatic_mask[:, :-1]
    my = chromatic_mask[1:, :] & chromatic_mask[:-1, :]
    num_pairs = int(mx.sum().item()) + int(my.sum().item())
    chromatic_hue_tv = float((dh_x[mx].sum() + dh_y[my].sum()).item()) / max(1, num_pairs)

    has_hue_wrap = bool(chromatic_raw_h_span >= 1.0)
    rainbow_corona = bool(chromatic_raw_h_span >= 0.85 and hue_sectors_covered >= 4)

    metrics = {
        "l_sym_out": float(l_sym_out),
        "l_sym_raw_mse": float(l_sym_raw_mse),
        "raw_h_span": float(raw_h_span),
        "chromatic_raw_h_span": float(chromatic_raw_h_span),
        "chromatic_frac": float(chromatic_frac),
        "achromatic_frac": float(achromatic_frac),
        "hue_sectors_covered": int(hue_sectors_covered),
        "chromatic_hue_tv": float(chromatic_hue_tv),
        "has_hue_wrap": has_hue_wrap,
        "rainbow_corona": rainbow_corona,
    }
    return metrics, raw


@torch.no_grad()
def analyze_genome_optics(
    genome: Genome,
    renderer: CPPNRenderer,
    render_size: int = 112,
) -> dict[str, Any]:
    """Compute bilateral symmetry L_sym,out and HSV hue-wrap / rainbow-corona diagnostics."""
    metrics, _ = _analyze_genome_optics_with_raw(genome, renderer, render_size=render_size)
    return metrics


def _build_cppn_cfg_from_dict(cppn_dict: dict[str, Any]) -> CPPNConfig:
    if not isinstance(cppn_dict, dict):
        cppn_dict = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    filtered = {k: v for k, v in cppn_dict.items() if k in valid}
    if "color_mode" not in filtered:
        filtered["color_mode"] = "hsv"
    return CPPNConfig(**filtered)


@torch.no_grad()
def evaluate_gen300_snapshot(
    label: str,
    metrics_path: Path,
    checkpoint_path: Path,
    target_gen: int = 299,
    revisit_min_gen_gap: int = 10,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Compute apples-to-apples Gen-300 (gen=299) stats from metrics.jsonl and gen_0299.pt."""
    records: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if int(rec["gen"]) <= target_gen:
                records.append(rec)
    if not records:
        raise RuntimeError(f"No metrics found up to gen {target_gen} in {metrics_path}")
    records.sort(key=lambda r: int(r["gen"]))
    final_rec = records[-1]

    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    ckpt = safe_load_checkpoint(checkpoint_path, map_location="cpu")
    cppn_cfg = _build_cppn_cfg_from_dict(ckpt["config"]["cppn"])
    renderer = CPPNRenderer(cppn_cfg, device=device)

    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])
    niches: dict[str, list[NicheEntry]] = archive.niches

    # Winner statistics across all 300 gens (3,600 winners)
    margins_arr = np.asarray(ckpt.get("all_winner_margins", []), dtype=np.float64)
    u_eot_arr = np.asarray(ckpt.get("all_winner_u_eot", []), dtype=np.float64)
    u_var_arr = np.asarray(ckpt.get("all_winner_u_var", []), dtype=np.float64)
    late_revisits = [
        float(r["revisit_rate"]) for r in records if int(r["gen"]) >= revisit_min_gen_gap
    ]

    # Per-niche top-1 elite and all-elite optical & symmetry audit
    top1_entries: list[NicheEntry] = []
    all_entries: list[NicheEntry] = []
    per_niche_details: dict[str, dict[str, Any]] = {}

    for concept, bucket in sorted(
        niches.items(),
        key=lambda kv: (-kv[1][0].eot_margin if kv[1] else 0.0, kv[0]),
    ):
        if not bucket:
            continue
        top = bucket[0]
        top1_entries.append(top)
        all_entries.extend(bucket)

    top1_optics: list[dict[str, Any]] = []
    for entry in top1_entries:
        opt = analyze_genome_optics(entry.genome, renderer, render_size=cppn_cfg.render_size)
        top1_optics.append(opt)
        per_niche_details[entry.concept_label] = {
            "genome_id": int(entry.genome.genome_id),
            "eot_margin": float(entry.eot_margin),
            "u_eot": float(entry.u_eot),
            "generation": int(entry.generation),
            "num_nodes": int(len(entry.genome.nodes)),
            "num_conns": int(len(entry.genome.enabled_connections())),
            "max_depth": int(entry.genome.max_depth),
            "count": len(niches[entry.concept_label]),
            **opt,
        }

    all_optics = [
        analyze_genome_optics(entry.genome, renderer, render_size=cppn_cfg.render_size)
        for entry in all_entries
    ]

    discovered_concepts = list(per_niche_details.keys())
    primary_found = [c for c in PRIMARY_BILATERAL_ICONIC if c in per_niche_details]
    bilateral_found = [c for c in discovered_concepts if c in ALL_BILATERAL_ICONIC_SET]

    top1_lsym = [o["l_sym_out"] for o in top1_optics]
    all_lsym = [o["l_sym_out"] for o in all_optics]
    top1_margins = [float(e.eot_margin) for e in top1_entries]

    return {
        "label": label,
        "checkpoint_gen": int(ckpt["generation"]),
        "num_generations": len(records),
        "cppn_config": {
            "activation_preset": cppn_cfg.activation_preset,
            "radial_scale": cppn_cfg.radial_scale,
            "color_mode": cppn_cfg.color_mode,
            "activations": list(cppn_cfg.activations),
            "render_size": cppn_cfg.render_size,
        },
        "wall_time_s": float(final_rec.get("wall_time_s", 0.0)),
        "num_niches": len(niches),
        "total_niche_elites": len(all_entries),
        "discovered_concepts": discovered_concepts,
        "primary_iconic_concepts_found": primary_found,
        "num_primary_iconic_found": len(primary_found),
        "bilateral_iconic_concepts_found": bilateral_found,
        "num_bilateral_iconic_found": len(bilateral_found),
        "winner_stats": {
            "total_winners": int(margins_arr.size),
            "mean_eot_margin": float(margins_arr.mean()) if margins_arr.size else 0.0,
            "median_eot_margin": float(np.median(margins_arr)) if margins_arr.size else 0.0,
            "max_eot_margin": float(margins_arr.max()) if margins_arr.size else 0.0,
            "positive_margin_frac": float((margins_arr > 0.0).mean()) if margins_arr.size else 0.0,
            "mean_u_eot": float(u_eot_arr.mean()) if u_eot_arr.size else 0.0,
            "mean_u_var": float(u_var_arr.mean()) if u_var_arr.size else 0.0,
        },
        "archive_niche_top1_margin": _mean_std_med(top1_margins),
        "diversity_stats": {
            "final_dino_erank": float(final_rec.get("effective_rank", 0.0)),
            "final_dino_koleo": float(final_rec.get("koleo_entropy", 0.0)),
            "final_clip_erank": float(final_rec.get("clip_effective_rank", 0.0)),
            "final_clip_koleo": float(final_rec.get("clip_koleo_entropy", 0.0)),
            "mean_late_revisit_rate": float(np.mean(late_revisits)) if late_revisits else 0.0,
        },
        "complexity_stats": {
            "final_mean_nodes": float(final_rec.get("mean_nodes", 0.0)),
            "final_max_nodes": int(final_rec.get("max_nodes", 0)),
            "final_mean_conns": float(final_rec.get("mean_conns", 0.0)),
            "final_max_conns": int(final_rec.get("max_conns", 0)),
            "final_mean_depth": float(final_rec.get("mean_depth", 0.0)),
            "final_active_species": int(final_rec.get("active_species", 0)),
            "archive_top1_mean_nodes": float(
                np.mean([len(e.genome.nodes) for e in top1_entries]) if top1_entries else 0.0
            ),
            "archive_top1_mean_conns": float(
                np.mean([len(e.genome.enabled_connections()) for e in top1_entries])
                if top1_entries
                else 0.0
            ),
            "archive_top1_mean_depth": float(
                np.mean([e.genome.max_depth for e in top1_entries]) if top1_entries else 0.0
            ),
        },
        "symmetry_stats": {
            "top1_l_sym_out": _mean_std_med(top1_lsym),
            "all_elites_l_sym_out": _mean_std_med(all_lsym),
            "top1_strong_sym_frac_lt_0_25": float(
                np.mean([v < 0.25 for v in top1_lsym]) if top1_lsym else 0.0
            ),
            "top1_moderate_sym_frac_lt_0_50": float(
                np.mean([v < 0.50 for v in top1_lsym]) if top1_lsym else 0.0
            ),
            "all_strong_sym_frac_lt_0_25": float(
                np.mean([v < 0.25 for v in all_lsym]) if all_lsym else 0.0
            ),
        },
        "hue_wrap_stats": {
            "top1_mean_raw_h_span": float(
                np.mean([o["raw_h_span"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "top1_mean_chromatic_raw_h_span": float(
                np.mean([o["chromatic_raw_h_span"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "top1_hue_wrap_frac": float(
                np.mean([o["has_hue_wrap"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "top1_rainbow_corona_frac": float(
                np.mean([o["rainbow_corona"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "top1_mean_hue_sectors": float(
                np.mean([o["hue_sectors_covered"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "top1_mean_chromatic_hue_tv": float(
                np.mean([o["chromatic_hue_tv"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "top1_mean_achromatic_frac": float(
                np.mean([o["achromatic_frac"] for o in top1_optics]) if top1_optics else 0.0
            ),
            "all_hue_wrap_frac": float(
                np.mean([o["has_hue_wrap"] for o in all_optics]) if all_optics else 0.0
            ),
            "all_rainbow_corona_frac": float(
                np.mean([o["rainbow_corona"] for o in all_optics]) if all_optics else 0.0
            ),
            "all_mean_chromatic_raw_h_span": float(
                np.mean([o["chromatic_raw_h_span"] for o in all_optics]) if all_optics else 0.0
            ),
            "all_mean_achromatic_frac": float(
                np.mean([o["achromatic_frac"] for o in all_optics]) if all_optics else 0.0
            ),
        },
        "per_niche": per_niche_details,
    }


def select_top2_bilateral_niches(
    niches: dict[str, list[NicheEntry]],
    per_niche_optics: dict[str, dict[str, Any]],
    override_concepts: Sequence[str] | None = None,
) -> list[tuple[str, NicheEntry]]:
    """Pick the top 2 bilateral / iconic niches discovered by the Picbreeder-exact run."""
    if override_concepts:
        chosen: list[tuple[str, NicheEntry]] = []
        for c in override_concepts:
            if c not in niches or not niches[c]:
                raise KeyError(
                    f"Requested override concept '{c}' not found in archive. Available: {sorted(niches.keys())}"
                )
            chosen.append((c, niches[c][0]))
        return chosen[:2]

    # Tier 1: Primary bilateral / iconic concepts (butterfly, skull, mask, *face, eye, apple)
    tier1 = [c for c in PRIMARY_BILATERAL_ICONIC if c in niches and niches[c]]
    # Rank by EoT margin (with mild symmetry preference only for close ties)
    tier1.sort(
        key=lambda c: (
            float(niches[c][0].eot_margin),
            -float(per_niche_optics.get(c, {}).get("l_sym_out", 2.0)),
        ),
        reverse=True,
    )

    selected: list[str] = []
    # Avoid picking two redundant "* face" concepts if another strong non-face primary icon exists
    for c in tier1:
        if len(selected) >= 2:
            break
        if selected and selected[0].endswith("face") and c.endswith("face"):
            non_face_remaining = [x for x in tier1 if not x.endswith("face") and x not in selected]
            if non_face_remaining:
                continue
        selected.append(c)

    # If still < 2, allow remaining Tier 1 (e.g. second face)
    for c in tier1:
        if len(selected) >= 2:
            break
        if c not in selected:
            selected.append(c)

    # Tier 2 fallback: secondary bilateral concepts
    if len(selected) < 2:
        tier2 = [
            c for c in SECONDARY_BILATERAL_ICONIC if c in niches and niches[c] and c not in selected
        ]
        tier2.sort(key=lambda c: float(niches[c][0].eot_margin), reverse=True)
        for c in tier2:
            if len(selected) >= 2:
                break
            selected.append(c)

    # Final fallback: any discovered niche sorted by EoT margin
    if len(selected) < 2:
        others = [c for c in niches if niches[c] and c not in selected]
        others.sort(key=lambda c: float(niches[c][0].eot_margin), reverse=True)
        for c in others:
            if len(selected) >= 2:
                break
            selected.append(c)

    return [(c, niches[c][0]) for c in selected[:2]]


@torch.no_grad()
def find_top_sensitive_weights(
    genome: Genome,
    renderer: CPPNRenderer,
    top_k: int = 4,
    probe_delta: float = 1.0,
    probe_size: int = 112,
) -> list[dict[str, Any]]:
    """Rank enabled connections by visual pixel sensitivity under +/- probe_delta."""
    canon = _canonicalize_for_renderer(genome)
    base_img = renderer.render_batch([canon], render_size=probe_size)[0]
    enabled = canon.enabled_connections()
    ranked: list[dict[str, Any]] = []

    for conn in enabled:
        g_plus = canon.clone()
        g_minus = canon.clone()
        g_plus.connections[conn.innovation_id].weight = float(conn.weight + probe_delta)
        g_minus.connections[conn.innovation_id].weight = float(conn.weight - probe_delta)

        imgs = renderer.render_batch([g_plus, g_minus], render_size=probe_size)
        diff_plus = float(torch.mean((imgs[0] - base_img) ** 2).sqrt().item())
        diff_minus = float(torch.mean((imgs[1] - base_img) ** 2).sqrt().item())
        diff_span = float(torch.mean((imgs[0] - imgs[1]) ** 2).sqrt().item())
        sensitivity = 0.5 * (diff_plus + diff_minus) + 0.5 * diff_span

        out_act = ACTIVATION_ID_TO_NAME.get(
            canon.nodes[conn.out_id].activation_id,
            f"act{canon.nodes[conn.out_id].activation_id}",
        )
        ranked.append(
            {
                "innovation": int(conn.innovation_id),
                "in_node": int(conn.in_id),
                "out_node": int(conn.out_id),
                "out_activation": str(out_act),
                "base_weight": float(conn.weight),
                "sensitivity_rmse": float(sensitivity),
                "span_rmse": float(diff_span),
            }
        )

    ranked.sort(key=lambda d: d["sensitivity_rmse"], reverse=True)
    return ranked[:top_k]


@torch.no_grad()
def audit_weight_sweep_hue_banding(
    genome: Genome,
    renderer: CPPNRenderer,
    top_k: int = 4,
    delta_max: float = 1.2,
    n_steps: int = 9,
    render_size: int = 112,
) -> dict[str, Any]:
    """Sweep the top-K sensitive weights across [-delta_max, +delta_max] and measure rainbow banding."""
    canon = _canonicalize_for_renderer(genome)
    top_weights = find_top_sensitive_weights(
        canon, renderer, top_k=top_k, probe_delta=1.0, probe_size=render_size
    )
    deltas = np.linspace(-float(delta_max), float(delta_max), num=int(n_steps)).tolist()

    weight_reports: list[dict[str, Any]] = []
    all_corona_flags: list[bool] = []
    all_wrap_flags: list[bool] = []
    all_h_spans: list[float] = []
    all_l_syms: list[float] = []
    all_achrom: list[float] = []

    for w_info in top_weights:
        step_h_spans: list[float] = []
        step_sectors: list[int] = []
        step_corona: list[bool] = []
        step_wrap: list[bool] = []
        step_lsym: list[float] = []
        step_achrom: list[float] = []
        raw_h_stack: list[torch.Tensor] = []
        chrom_union: torch.Tensor | None = None

        for d in deltas:
            g_mod = canon.clone()
            g_mod.connections[w_info["innovation"]].weight = float(w_info["base_weight"] + d)
            opt, raw_out = _analyze_genome_optics_with_raw(g_mod, renderer, render_size=render_size)
            step_h_spans.append(opt["chromatic_raw_h_span"])
            step_sectors.append(opt["hue_sectors_covered"])
            step_corona.append(opt["rainbow_corona"])
            step_wrap.append(opt["has_hue_wrap"])
            step_lsym.append(opt["l_sym_out"])
            step_achrom.append(opt["achromatic_frac"])

            # Track raw_h temporal shift across sweep (reusing single forward pass)
            raw_h_stack.append(raw_out[0])
            if renderer.cfg.color_mode == "hsv":
                s_e = torch.sigmoid(raw_out[1])
                v_e = torch.sigmoid(raw_out[2])
            else:
                s_e = raw_out[1].clamp(0.0, 1.0)
                v_e = raw_out[2].abs().clamp(0.0, 1.0)
            cmask = (s_e > 0.25) & (v_e > 0.15)
            chrom_union = cmask if chrom_union is None else (chrom_union | cmask)

        h_stack = torch.stack(raw_h_stack, dim=0)  # (T, H, W)
        temporal_h_range_map = h_stack.max(dim=0).values - h_stack.min(dim=0).values
        if chrom_union is not None and int(chrom_union.sum().item()) >= 10:
            mean_temporal_h_shift = float(temporal_h_range_map[chrom_union].mean().item())
            max_temporal_h_shift = float(temporal_h_range_map[chrom_union].max().item())
        else:
            mean_temporal_h_shift = 0.0
            max_temporal_h_shift = 0.0

        all_corona_flags.extend(step_corona)
        all_wrap_flags.extend(step_wrap)
        all_h_spans.extend(step_h_spans)
        all_l_syms.extend(step_lsym)
        all_achrom.extend(step_achrom)

        weight_reports.append(
            {
                **w_info,
                "max_chromatic_raw_h_span": float(max(step_h_spans)),
                "mean_chromatic_raw_h_span": float(np.mean(step_h_spans)),
                "max_hue_sectors": int(max(step_sectors)),
                "hue_wrap_frame_frac": float(np.mean(step_wrap)),
                "rainbow_corona_frame_frac": float(np.mean(step_corona)),
                "mean_temporal_h_shift": float(mean_temporal_h_shift),
                "max_temporal_h_shift": float(max_temporal_h_shift),
                "mean_sweep_l_sym_out": float(np.mean(step_lsym)),
                "mean_achromatic_frac": float(np.mean(step_achrom)),
            }
        )

    return {
        "delta_max": float(delta_max),
        "n_steps": int(n_steps),
        "top_weights": weight_reports,
        "summary": {
            "mean_chromatic_raw_h_span": float(np.mean(all_h_spans)) if all_h_spans else 0.0,
            "max_chromatic_raw_h_span": float(max(all_h_spans)) if all_h_spans else 0.0,
            "hue_wrap_frame_frac": float(np.mean(all_wrap_flags)) if all_wrap_flags else 0.0,
            "rainbow_corona_frame_frac": float(np.mean(all_corona_flags)) if all_corona_flags else 0.0,
            "mean_sweep_l_sym_out": float(np.mean(all_l_syms)) if all_l_syms else 0.0,
            "mean_achromatic_frac": float(np.mean(all_achrom)) if all_achrom else 0.0,
        },
    }


@torch.no_grad()
def render_top12_showcase(
    entries: Sequence[NicheEntry],
    per_niche_optics: dict[str, dict[str, Any]],
    renderer: CPPNRenderer,
    save_path: Path,
    tile_size: int = 512,
) -> Path:
    """Render Top-12 512x512 elites with concept labels, EoT margins, and L_sym,out."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(entries)[:12]
    nrows, ncols = 3, 4

    hi_renderer = CPPNRenderer(renderer.cfg, device=renderer.device)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.55, nrows * 4.0 + 0.8),
        dpi=160,
        facecolor="#0f1117",
    )
    axes_flat = list(np.asarray(axes).ravel())

    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#0f1117")
        if idx < len(items):
            entry = items[idx]
            img = hi_renderer.render_batch([entry.genome], render_size=tile_size)[0]
            img_np = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            ax.imshow(img_np, interpolation="bilinear")

            opt = per_niche_optics.get(entry.concept_label)
            if opt is None:
                opt = analyze_genome_optics(entry.genome, renderer, render_size=renderer.cfg.render_size)
            l_sym = float(opt["l_sym_out"])
            h_span = float(opt["chromatic_raw_h_span"])
            sign = "+" if entry.eot_margin >= 0 else ""

            ax.set_title(
                f"#{idx + 1} {entry.concept_label}  (EoT {sign}{entry.eot_margin:.3f})\n"
                f"L_sym={l_sym:.3f} · Hspan={h_span:.2f} · g{entry.generation} · "
                f"{len(entry.genome.nodes)}N/{len(entry.genome.enabled_connections())}E",
                fontsize=8.8,
                color="#f1f5f9",
                fontweight="bold" if entry.eot_margin > 0 else "normal",
                pad=5,
            )
            border = "#22c55e" if l_sym < 0.25 else "#38bdf8" if l_sym < 0.60 else "#64748b"
            for spine in ax.spines.values():
                spine.set_edgecolor(border)
                spine.set_linewidth(1.8)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    fig.suptitle(
        "Phase 12B: Picbreeder-Exact [-1, 1] Basis (picbreeder_hsv, r=1.4) — Top-12 Discovered Elites (512×512, Gen 300)",
        fontsize=12.5,
        color="#f8fafc",
        fontweight="bold",
        y=0.988,
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return save_path


@torch.no_grad()
def render_exaptation_and_sweep_poster(
    burst_bundles: Sequence[dict[str, Any]],
    renderer: CPPNRenderer,
    save_path: Path,
    tile_size: int = 512,
    sweep_delta: float = 1.2,
) -> Path:
    """Render Before -> After 80-gen exaptation + 2x2 weight-sweep check for top 2 elites."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    hi_renderer = CPPNRenderer(renderer.cfg, device=renderer.device)
    sweep_tile_size = max(256, tile_size // 2)

    n_items = len(burst_bundles)
    fig = plt.figure(
        figsize=(15.2, 6.9 * n_items + 1.0),
        dpi=160,
        facecolor="#0f1117",
    )
    outer = gridspec.GridSpec(
        n_items,
        1,
        figure=fig,
        hspace=0.22,
        top=0.93,
        bottom=0.03,
        left=0.02,
        right=0.98,
    )

    for b_idx, bundle in enumerate(burst_bundles):
        concept = bundle["concept"]
        before_snap = bundle["result"].before_snapshot
        after_snap = bundle["result"].final_snapshot
        before_ufr = bundle["before_ufr"]
        after_ufr = bundle["after_ufr"]
        before_opt = bundle["before_optics"]
        after_opt = bundle["after_optics"]
        sweep_info = bundle["sweep_audit"]

        inner = gridspec.GridSpecFromSubplotSpec(
            2,
            4,
            subplot_spec=outer[b_idx],
            width_ratios=[1.35, 1.35, 0.85, 0.85],
            wspace=0.14,
            hspace=0.24,
        )

        # 1. Before (Gen 0 Stepping Stone) at 512x512
        ax_b = fig.add_subplot(inner[:, 0])
        ax_b.set_facecolor("#0f1117")
        img_b = hi_renderer.render_batch([before_snap.genome], render_size=tile_size)[0]
        ax_b.imshow(img_b.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy())
        ax_b.set_title(
            f"#{b_idx + 1} {concept} — BEFORE (Gen 0 Stone)\n"
            f"u_detail={before_snap.u_detail_eot:+.4f} · L_sym={before_opt['l_sym_out']:.3f} · Hspan={before_opt['chromatic_raw_h_span']:.2f}\n"
            f"N={before_ufr['num_nodes']} E={before_ufr['num_enabled_conns']} D={before_ufr['max_depth']} · NovMaps={before_ufr['num_novel_maps']}",
            color="#e2e8f0",
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_b.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(1.6)
        ax_b.set_xticks([])
        ax_b.set_yticks([])

        # 2. After (80-gen Exapted) at 512x512
        ax_a = fig.add_subplot(inner[:, 1])
        ax_a.set_facecolor("#0f1117")
        canon_after = _canonicalize_for_renderer(after_snap.genome)
        img_a = hi_renderer.render_batch([canon_after], render_size=tile_size)[0]
        ax_a.imshow(img_a.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy())
        gain = after_snap.u_detail_eot - before_snap.u_detail_eot
        ax_a.set_title(
            f"#{b_idx + 1} {concept} — AFTER 80-Gen Exaptation ({gain:+.4f})\n"
            f"u_detail={after_snap.u_detail_eot:+.4f} · L_sym={after_opt['l_sym_out']:.3f} · Hspan={after_opt['chromatic_raw_h_span']:.2f}\n"
            f"N={after_ufr['num_nodes']} E={after_ufr['num_enabled_conns']} D={after_ufr['max_depth']} · "
            f"NovMaps={after_ufr['num_novel_maps']} · Str={after_ufr['col_sweep_active_straightness']:.3f}",
            color="#f8fafc",
            fontsize=9.3,
            fontweight="bold",
            pad=6,
        )
        for sp in ax_a.spines.values():
            sp.set_edgecolor("#38bdf8")
            sp.set_linewidth(2.2)
        ax_a.set_xticks([])
        ax_a.set_yticks([])

        # 3. 2x2 Weight-Sweep Check: Top-2 sensitive weights at dw = -sweep_delta and +sweep_delta
        top_w = sweep_info["top_weights"][:2]
        for w_row in range(2):
            for col_i, delta in enumerate((-sweep_delta, +sweep_delta)):
                ax_s = fig.add_subplot(inner[w_row, 2 + col_i])
                ax_s.set_facecolor("#0f1117")
                if w_row < len(top_w):
                    wi = top_w[w_row]
                    g_mod = canon_after.clone()
                    g_mod.connections[wi["innovation"]].weight = float(wi["base_weight"] + delta)
                    img_s = hi_renderer.render_batch([g_mod], render_size=sweep_tile_size)[0]
                    opt_s = analyze_genome_optics(g_mod, renderer, render_size=renderer.cfg.render_size)
                    ax_s.imshow(
                        img_s.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
                    )
                    tag = "CORONA!" if opt_s["rainbow_corona"] else "clean"
                    ax_s.set_title(
                        f"W{w_row + 1} n{wi['in_node']}->n{wi['out_node']}({wi['out_activation']}) "
                        f"dw={delta:+.1f}\n"
                        f"L_sym={opt_s['l_sym_out']:.2f} · Hspan={opt_s['chromatic_raw_h_span']:.2f} "
                        f"({opt_s['hue_sectors_covered']}/6, {tag})",
                        color="#fde68a" if opt_s["rainbow_corona"] else "#cbd5e1",
                        fontsize=7.8,
                        fontweight="bold",
                        pad=4,
                    )
                    edge_c = "#f59e0b" if opt_s["rainbow_corona"] else "#22c55e"
                    for sp in ax_s.spines.values():
                        sp.set_edgecolor(edge_c)
                        sp.set_linewidth(1.4)
                    ax_s.set_xticks([])
                    ax_s.set_yticks([])
                else:
                    ax_s.axis("off")

    fig.suptitle(
        "Phase 12B: Picbreeder-Exact [-1, 1] Basis — Before → After 80-Gen Exaptation + 2×2 Weight-Sweep Check (512×512)",
        color="#f8fafc",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(save_path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 12B: Picbreeder-Exact [-1, 1] Basis + EoT Branching + 80-Gen Exaptation."
    )
    parser.add_argument("--generations", type=int, default=300)
    parser.add_argument("--burst-generations", type=int, default=80)
    parser.add_argument("--pop-size", type=int, default=48)
    parser.add_argument("--num-parents", type=int, default=12)
    parser.add_argument("--burst-pop-size", type=int, default=32)
    parser.add_argument("--burst-num-parents", type=int, default=8)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "paper1" / "phase12_picbreeder_basis",
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "paper1" / "phase10_branching_vitb16_1000",
    )
    parser.add_argument(
        "--exapt-concepts",
        nargs=2,
        default=None,
        help="Optional override of the 2 concept labels for 80-gen exaptation bursts.",
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    return parser.parse_args()


def build_picbreeder_branching_config(
    args: argparse.Namespace,
    device: torch.device | str = "auto",
) -> ExperimentConfig:
    """Build exact Phase 10D ViT-B/16 config switched strictly to the Picbreeder-exact [-1, 1] basis."""
    cfg = load_config(REPO_ROOT / "configs" / "semantic_branching_efe.yaml")
    cfg.evolution.generations = int(args.generations)
    cfg.evolution.pop_size = int(args.pop_size)
    cfg.evolution.seed = int(args.seed)
    cfg.evolution.device = str(device)

    cfg.selection.mode = "boltzmann"
    cfg.selection.num_parents = int(args.num_parents)
    cfg.selection.beta = 2.0
    cfg.selection.adaptive_beta = False

    # Picbreeder-exact [-1, 1] basis (Kumar et al. App. A.1-A.2)
    cfg.cppn.render_size = int(args.render_size)
    cfg.cppn.activation_preset = "picbreeder"
    cfg.cppn.activations = list(PICBREEDER_ACTIVATIONS)
    cfg.cppn.radial_scale = 1.4
    cfg.cppn.color_mode = "picbreeder_hsv"
    cfg.cppn.init_hidden_nodes = 2

    # Matched ViT-B/16 + DINOv2-small CPU BF16 encoder & EoT observer
    cfg.encoder.backend = "dinov2_clip"
    cfg.encoder.model_name = "facebook/dinov2-small+openai/clip-vit-base-patch16"
    cfg.encoder.dinov2_pool = "cls"
    cfg.encoder.use_amp_bf16 = True
    cfg.encoder.cpu_bf16 = True
    cfg.encoder.jitter_views = 1
    cfg.encoder.jitter_max_shift_px = 1.0

    cfg.observer.lambda_prag = 1.5
    cfg.observer.tau = 20.0
    cfg.observer.gamma_amb = 50.0
    cfg.observer.preseed_trivial = True

    cfg.branching.margin_threshold = 0.0
    cfg.branching.elites_per_niche = 3
    cfg.branching.max_frontier_size = 64
    cfg.branching.branch_interval = 5
    cfg.branching.branch_inject_count = 3
    cfg.branching.branch_children_per_parent = 2
    cfg.branching.showcase_tile_size = int(args.tile_size)
    cfg.branching.showcase_max_items = 12

    cfg.diagnostics.output_dir = str(args.output_dir)
    cfg.diagnostics.exp_name = "picbreeder_basis_vitb16"
    cfg.diagnostics.grid_interval = 50
    cfg.diagnostics.checkpoint_interval = 50
    cfg.diagnostics.revisit_min_gen_gap = 10
    cfg.diagnostics.revisit_cos_threshold = 0.95
    return cfg


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(int(args.threads))
    t_total0 = time.perf_counter()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bursts_dir = out_dir / "bursts"
    bursts_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_picbreeder_branching_config(args, device=device)
    target_gen = int(args.generations) - 1
    pb_ckpt_path = out_dir / "checkpoints" / f"gen_{target_gen:04d}.pt"
    pb_metrics_path = out_dir / "metrics.jsonl"

    print(
        f"[Phase 12B] Starting Picbreeder-Exact [-1, 1] Basis Experiment | "
        f"device={device}, threads={args.threads}, gens={args.generations}, burst_gens={args.burst_generations}, "
        f"preset={cfg.cppn.activation_preset}, r={cfg.cppn.radial_scale}, mode={cfg.cppn.color_mode}",
        flush=True,
    )

    # Load shared MultiBackboneEncoder ONCE (DINOv2-small + CLIP ViT-B/16)
    encoder = MultiBackboneEncoder(
        dinov2_model_name="facebook/dinov2-small",
        clip_model_name="openai/clip-vit-base-patch16",
        device=device,
        dinov2_pooling="cls",
        use_amp_bf16=True,
        cpu_bf16=True,
    )

    # ------------------------------------------------------------------
    # Stage 1: 300-Gen Picbreeder-Exact Branching Evolution
    # ------------------------------------------------------------------
    branching_summary: dict[str, Any] | None = None
    # Stage 1 is reused or resumed only if the stored provenance matches this config and commit.
    pb_prov = build_provenance({"cfg": cfg.to_dict(), "generations": int(args.generations)}, repo_root=REPO_ROOT)
    pb_prov_ok, pb_prov_reason = run_is_reusable(out_dir, pb_prov)
    stage1_resume = (not args.no_resume) and pb_prov_ok
    if not pb_prov_ok and not args.no_resume:
        print(f"[Phase 12B] Stage 1 on disk is not reusable ({pb_prov_reason})", flush=True)
        if args.eval_only:
            print(
                "[Phase 12B] WARNING: --eval-only evaluates it anyway; results are not from this config/commit.",
                flush=True,
            )
    if not args.eval_only and (not stage1_resume or not pb_ckpt_path.exists()):
        write_provenance(out_dir, pb_prov)
        print(
            f"[Phase 12B] Stage 1: Running {args.generations}-gen Picbreeder-Exact BranchingEvolutionRunner...",
            flush=True,
        )
        runner = BranchingEvolutionRunner(
            cfg=cfg,
            output_dir=out_dir,
            lambda_prag=cfg.observer.lambda_prag,
            tau=cfg.observer.tau,
            gamma_amb=cfg.observer.gamma_amb,
            margin_threshold=cfg.branching.margin_threshold,
            elites_per_niche=cfg.branching.elites_per_niche,
            max_frontier_size=cfg.branching.max_frontier_size,
            branch_interval=cfg.branching.branch_interval,
            branch_inject_count=cfg.branching.branch_inject_count,
            branch_children_per_parent=cfg.branching.branch_children_per_parent,
            encoder=encoder,
            resume=stage1_resume,
        )
        branching_summary = runner.run(
            verbose=True,
            render_showcase=False,
            showcase_tile_size=int(args.tile_size),
            showcase_max_items=12,
        )
        _verify_no_abs_nodes(runner.population, "300-gen Picbreeder-exact final population")
    else:
        print(f"[Phase 12B] Stage 1: Reusing completed checkpoint {pb_ckpt_path}", flush=True)
        if not pb_ckpt_path.exists():
            raise FileNotFoundError(f"Missing Picbreeder-exact checkpoint: {pb_ckpt_path}")

    # Load final Picbreeder-exact checkpoint and verify preset integrity
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    pb_ckpt = safe_load_checkpoint(pb_ckpt_path, map_location="cpu")
    pb_cppn_cfg = _build_cppn_cfg_from_dict(pb_ckpt["config"]["cppn"])
    assert pb_cppn_cfg.activation_preset == "picbreeder"
    assert abs(pb_cppn_cfg.radial_scale - 1.4) < 1e-6
    assert pb_cppn_cfg.color_mode == "picbreeder_hsv"
    assert "abs" not in pb_cppn_cfg.activations
    pb_renderer = CPPNRenderer(pb_cppn_cfg, device=device)

    pb_archive = MultiNicheBranchingArchive()
    pb_archive.load_state_dict(pb_ckpt["archive"])
    _verify_no_abs_nodes(
        [e.genome for bucket in pb_archive.niches.values() for e in bucket],
        "300-gen Picbreeder-exact archive elites",
    )

    # ------------------------------------------------------------------
    # Stage 2: Apples-to-Apples Gen-300 Comparison vs Default [0, 1] HSV
    # ------------------------------------------------------------------
    print("[Phase 12B] Stage 2: Computing apples-to-apples Gen-300 comparison (Default HSV vs Picbreeder-Exact)...", flush=True)
    pb_gen300 = evaluate_gen300_snapshot(
        label="Picbreeder-Exact [-1, 1] (picbreeder_hsv, r=1.4)",
        metrics_path=pb_metrics_path,
        checkpoint_path=pb_ckpt_path,
        target_gen=target_gen,
        revisit_min_gen_gap=cfg.diagnostics.revisit_min_gen_gap,
        device=device,
    )

    baseline_ckpt = args.baseline_dir / "checkpoints" / f"gen_{target_gen:04d}.pt"
    baseline_metrics = args.baseline_dir / "metrics.jsonl"
    default_gen300 = evaluate_gen300_snapshot(
        label="Default [0, 1] HSV (ViT-B/16, r=1.0)",
        metrics_path=baseline_metrics,
        checkpoint_path=baseline_ckpt,
        target_gen=target_gen,
        revisit_min_gen_gap=10,
        device=device,
    )

    print(
        f"  Default [0,1] HSV @ g{target_gen}: niches={default_gen300['num_niches']} "
        f"(elites={default_gen300['total_niche_elites']}), "
        f"winner_margin={default_gen300['winner_stats']['mean_eot_margin']:+.4f} "
        f"(max={default_gen300['winner_stats']['max_eot_margin']:+.4f}), "
        f"L_sym={default_gen300['symmetry_stats']['top1_l_sym_out']['mean']:.3f}, "
        f"corona={100.0 * default_gen300['hue_wrap_stats']['top1_rainbow_corona_frac']:.1f}%",
        flush=True,
    )
    print(
        f"  Picbreeder [-1,1] @ g{target_gen}: niches={pb_gen300['num_niches']} "
        f"(elites={pb_gen300['total_niche_elites']}), "
        f"winner_margin={pb_gen300['winner_stats']['mean_eot_margin']:+.4f} "
        f"(max={pb_gen300['winner_stats']['max_eot_margin']:+.4f}), "
        f"L_sym={pb_gen300['symmetry_stats']['top1_l_sym_out']['mean']:.3f}, "
        f"corona={100.0 * pb_gen300['hue_wrap_stats']['top1_rainbow_corona_frac']:.1f}%",
        flush=True,
    )

    # Render Top-12 512x512 Picbreeder-Exact Showcase Grid
    top12_entries = pb_archive.get_top_diverse_elites(max_items=12)
    showcase_path = render_top12_showcase(
        entries=top12_entries,
        per_niche_optics=pb_gen300["per_niche"],
        renderer=pb_renderer,
        save_path=out_dir / "picbreeder_basis_showcase_512.png",
        tile_size=int(args.tile_size),
    )
    print(f"[Phase 12B] Rendered Top-12 512x512 showcase -> {showcase_path}", flush=True)

    # ------------------------------------------------------------------
    # Stage 3: Top-2 Bilateral / Iconic Niches -> 80-Gen Exaptation Bursts
    # ------------------------------------------------------------------
    selected_pair = select_top2_bilateral_niches(
        niches=pb_archive.niches,
        per_niche_optics=pb_gen300["per_niche"],
        override_concepts=args.exapt_concepts,
    )
    print(
        "[Phase 12B] Stage 3: Selected top-2 bilateral/iconic niches for 80-gen exaptation: "
        + ", ".join(f"{c} (m={e.eot_margin:+.4f}, g{e.generation})" for c, e in selected_pair),
        flush=True,
    )

    text_cache: CLIPTextEncoderCache | None = None
    if not args.eval_only:
        text_cache = CLIPTextEncoderCache(model_name="openai/clip-vit-base-patch16", device=device)

    burst_bundles: list[dict[str, Any]] = []
    burst_snap_gens = (0, 25, 50, max(0, int(args.burst_generations) - 1))
    burst_cfg_fields = {f.name for f in dataclasses.fields(ExaptationBurstConfig)}

    for b_idx, (concept, entry) in enumerate(selected_pair, start=1):
        safe_name = concept.replace(" ", "_")
        burst_pt = bursts_dir / f"burst_{b_idx}_{safe_name}.pt"
        burst_prov = build_provenance(
            {
                "concept": concept,
                "burst_index": int(b_idx),
                "pop_size": int(args.burst_pop_size),
                "num_parents": int(args.burst_num_parents),
                "generations": int(args.burst_generations),
                "render_size": int(args.render_size),
            },
            repo_root=REPO_ROOT,
            upstream={"stage1": pb_prov["sha256"]},
        )
        burst_prov_ok, burst_prov_reason = run_is_reusable(burst_pt, burst_prov)
        if burst_pt.exists() and not burst_prov_ok:
            print(f"  [Burst {b_idx}/2] Cached burst is not reusable ({burst_prov_reason})", flush=True)

        if burst_pt.exists() and (args.eval_only or (not args.no_resume and burst_prov_ok)):
            print(f"  [Burst {b_idx}/2] Loading cached burst: {burst_pt}", flush=True)
            burst_res: ExaptationBurstResult = torch.load(burst_pt, map_location="cpu", weights_only=False)
        else:
            if args.eval_only:
                raise FileNotFoundError(f"--eval-only specified but missing {burst_pt}")

            burst_kwargs: dict[str, Any] = dict(
                target_concept=concept,
                source_concept=concept,
                pop_size=int(args.burst_pop_size),
                num_parents=int(args.burst_num_parents),
                elitism=2,
                generations=int(args.burst_generations),
                render_size=int(args.render_size),
                color_mode="picbreeder_hsv",
                jitter_views=1,
                jitter_max_shift_px=1.0,
                lambda_prag=3.0,
                lambda_epi=0.4,
                gamma_amb=50.0,
                brightness_reg_weight=0.15,
                min_brightness=0.08,
                min_contrast=0.05,
                boltzmann_beta=2.5,
                snapshot_gens=burst_snap_gens,
                dinov2_model_name="facebook/dinov2-small",
                clip_model_name="openai/clip-vit-base-patch16",
                cpu_bf16=True,
                device=str(device),
                seed=100 + b_idx,
            )
            if "activation_preset" in burst_cfg_fields:
                burst_kwargs["activation_preset"] = "picbreeder"
            if "radial_scale" in burst_cfg_fields:
                burst_kwargs["radial_scale"] = 1.4
            if "activations" in burst_cfg_fields:
                burst_kwargs["activations"] = list(PICBREEDER_ACTIVATIONS)
            burst_cfg = ExaptationBurstConfig(**burst_kwargs)
            assert text_cache is not None
            critic = DetailAwareEoTCritic.from_clip(
                target_concept=concept,
                model_name="openai/clip-vit-base-patch16",
                device=device,
                text_cache=text_cache,
                gamma_amb=50.0,
                brightness_reg_weight=0.15,
                min_brightness=0.08,
                min_contrast=0.05,
            )
            burst_runner = ExaptationBurstRunner(
                config=burst_cfg,
                encoder=encoder,
                critic=critic,
            )
            # Explicit assertion that Picbreeder-exact basis is preserved inside ExaptationBurstRunner
            assert burst_runner.cppn_cfg.activation_preset == "picbreeder"
            assert abs(burst_runner.cppn_cfg.radial_scale - 1.4) < 1e-6
            assert burst_runner.cppn_cfg.color_mode == "picbreeder_hsv"
            assert "abs" not in burst_runner.cppn_cfg.activations

            print(
                f"  [Burst {b_idx}/2] Running {args.burst_generations}-gen ExaptationBurstRunner for '{concept}' "
                f"(stone g{entry.generation}, EoT={entry.eot_margin:+.4f})...",
                flush=True,
            )

            def _cb(gen: int, rec: Any, _name: str = concept) -> None:
                if gen == 0 or (gen + 1) % 20 == 0 or gen == int(args.burst_generations) - 1:
                    print(
                        f"    [{_name} g{gen:3d}/{int(args.burst_generations) - 1}] "
                        f"best_u={rec.best_u_detail_eot:+.4f} (raw={rec.best_raw_detail_margin:+.4f}) "
                        f"bald={rec.mean_clade_bald:.3f} N={rec.best_nodes} E={rec.best_conns}",
                        flush=True,
                    )

            burst_res = burst_runner.run(
                stepping_stone=entry.genome.clone(),
                run_name=f"picbreeder_{safe_name}",
                progress_callback=_cb,
            )
            _verify_no_abs_nodes(
                [burst_res.before_snapshot.genome, burst_res.final_snapshot.genome],
                f"80-gen exaptation burst ({concept})",
            )
            torch.save(burst_res, burst_pt)
            write_provenance(burst_pt, burst_prov)

        # Save individual 512x512 Before & After PNGs
        refined_dir = out_dir / "refined_512"
        refined_dir.mkdir(parents=True, exist_ok=True)
        for tag, snap in (("before", burst_res.before_snapshot), ("after", burst_res.final_snapshot)):
            img_hi = pb_renderer.render_batch([snap.genome], render_size=int(args.tile_size))[0]
            u8 = (
                img_hi.detach().float().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
                .permute(1, 2, 0).numpy()
            )
            Image.fromarray(u8, mode="RGB").save(refined_dir / f"{safe_name}_{tag}_512.png")

        # Stage 4: Kumar-exact LayerizedCPPN UFR audit + Weight-sweep hue-banding audit
        print(f"  [Audit {b_idx}/2] Running LayerizedCPPN UFR & weight-sweep banding audit for '{concept}'...", flush=True)
        before_canon = _canonicalize_for_renderer(burst_res.before_snapshot.genome)
        after_canon = _canonicalize_for_renderer(burst_res.final_snapshot.genome)

        before_ufr_obj = audit_genome_kumar_ufr(
            genome=before_canon,
            renderer=pb_renderer,
            dinov2_encoder=encoder.dinov2,
            render_size=int(args.render_size),
            num_sweeps=16,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            seed=42 + b_idx,
        )
        after_ufr_obj = audit_genome_kumar_ufr(
            genome=after_canon,
            renderer=pb_renderer,
            dinov2_encoder=encoder.dinov2,
            render_size=int(args.render_size),
            num_sweeps=16,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            seed=142 + b_idx,
        )
        before_opt = analyze_genome_optics(before_canon, pb_renderer, render_size=int(args.render_size))
        after_opt = analyze_genome_optics(after_canon, pb_renderer, render_size=int(args.render_size))
        sweep_audit = audit_weight_sweep_hue_banding(
            genome=after_canon,
            renderer=pb_renderer,
            top_k=4,
            delta_max=1.2,
            n_steps=9,
            render_size=int(args.render_size),
        )

        burst_bundles.append(
            {
                "concept": concept,
                "stepping_stone_meta": entry.to_meta_dict(),
                "result": burst_res,
                "before_ufr": before_ufr_obj.to_dict(),
                "after_ufr": after_ufr_obj.to_dict(),
                "before_optics": before_opt,
                "after_optics": after_opt,
                "sweep_audit": sweep_audit,
            }
        )

    if text_cache is not None:
        del text_cache

    # Optional reference: measure weight-sweep hue-banding on Phase 11 Default-HSV refined elites
    phase11_ref_sweeps: dict[str, Any] = {}
    default_hsv_renderer = CPPNRenderer(
        CPPNConfig(
            render_size=int(args.render_size),
            color_mode="hsv",
            activation_preset="default",
            radial_scale=1.0,
        ),
        device=device,
    )
    for ref_name in ("eye", "apple", "butterfly", "mushroom"):
        ref_pt = REPO_ROOT / "outputs" / "paper1" / "phase11_exaptation" / "bursts" / f"{ref_name}.pt"
        if ref_pt.exists():
            ref_res: ExaptationBurstResult = torch.load(ref_pt, map_location="cpu", weights_only=False)
            ref_canon = _canonicalize_for_renderer(ref_res.final_snapshot.genome)
            phase11_ref_sweeps[ref_name] = {
                "final_optics": analyze_genome_optics(
                    ref_canon, default_hsv_renderer, render_size=int(args.render_size)
                ),
                "sweep_audit": audit_weight_sweep_hue_banding(
                    genome=ref_canon,
                    renderer=default_hsv_renderer,
                    top_k=4,
                    delta_max=1.2,
                    n_steps=9,
                    render_size=int(args.render_size),
                ),
            }

    # Render Exaptation Before -> After + 2x2 Weight-Sweep Check Poster (512x512)
    exapted_poster_path = render_exaptation_and_sweep_poster(
        burst_bundles=burst_bundles,
        renderer=pb_renderer,
        save_path=out_dir / "picbreeder_basis_exapted_512.png",
        tile_size=int(args.tile_size),
        sweep_delta=1.2,
    )
    print(f"[Phase 12B] Rendered exaptation + 2x2 weight-sweep poster -> {exapted_poster_path}", flush=True)

    # ------------------------------------------------------------------
    # Stage 5: Save Comprehensive summary.json
    # ------------------------------------------------------------------
    total_wall_s = float(time.perf_counter() - t_total0)
    summary_payload: dict[str, Any] = {
        "experiment": "Phase 12B: Picbreeder-Exact [-1, 1] Basis + EoT Branching + Exaptation",
        "output_dir": str(out_dir),
        "total_script_wall_time_s": total_wall_s,
        "threads": int(args.threads),
        "picbreeder_exact_config": cfg.to_dict(),
        "gen300_comparison": {
            "default_hsv_gen300": default_gen300,
            "picbreeder_exact_gen300": pb_gen300,
            "deltas_picbreeder_minus_default": {
                "num_niches": int(pb_gen300["num_niches"] - default_gen300["num_niches"]),
                "total_niche_elites": int(
                    pb_gen300["total_niche_elites"] - default_gen300["total_niche_elites"]
                ),
                "num_primary_iconic_found": int(
                    pb_gen300["num_primary_iconic_found"] - default_gen300["num_primary_iconic_found"]
                ),
                "winner_mean_eot_margin": float(
                    pb_gen300["winner_stats"]["mean_eot_margin"]
                    - default_gen300["winner_stats"]["mean_eot_margin"]
                ),
                "winner_max_eot_margin": float(
                    pb_gen300["winner_stats"]["max_eot_margin"]
                    - default_gen300["winner_stats"]["max_eot_margin"]
                ),
                "dino_erank": float(
                    pb_gen300["diversity_stats"]["final_dino_erank"]
                    - default_gen300["diversity_stats"]["final_dino_erank"]
                ),
                "clip_erank": float(
                    pb_gen300["diversity_stats"]["final_clip_erank"]
                    - default_gen300["diversity_stats"]["final_clip_erank"]
                ),
                "top1_mean_l_sym_out": float(
                    pb_gen300["symmetry_stats"]["top1_l_sym_out"]["mean"]
                    - default_gen300["symmetry_stats"]["top1_l_sym_out"]["mean"]
                ),
                "all_elites_mean_l_sym_out": float(
                    pb_gen300["symmetry_stats"]["all_elites_l_sym_out"]["mean"]
                    - default_gen300["symmetry_stats"]["all_elites_l_sym_out"]["mean"]
                ),
                "top1_hue_wrap_frac": float(
                    pb_gen300["hue_wrap_stats"]["top1_hue_wrap_frac"]
                    - default_gen300["hue_wrap_stats"]["top1_hue_wrap_frac"]
                ),
                "top1_rainbow_corona_frac": float(
                    pb_gen300["hue_wrap_stats"]["top1_rainbow_corona_frac"]
                    - default_gen300["hue_wrap_stats"]["top1_rainbow_corona_frac"]
                ),
                "mean_late_revisit_rate": float(
                    pb_gen300["diversity_stats"]["mean_late_revisit_rate"]
                    - default_gen300["diversity_stats"]["mean_late_revisit_rate"]
                ),
                "final_mean_nodes": float(
                    pb_gen300["complexity_stats"]["final_mean_nodes"]
                    - default_gen300["complexity_stats"]["final_mean_nodes"]
                ),
                "final_mean_conns": float(
                    pb_gen300["complexity_stats"]["final_mean_conns"]
                    - default_gen300["complexity_stats"]["final_mean_conns"]
                ),
            },
        },
        "top12_showcase_elites": [
            {
                **e.to_meta_dict(),
                **pb_gen300["per_niche"].get(e.concept_label, {}),
            }
            for e in top12_entries
        ],
        "exaptation_bursts": [
            {
                "concept": b["concept"],
                "stepping_stone_meta": b["stepping_stone_meta"],
                "burst_summary": b["result"].to_summary_dict(),
                "before_ufr": b["before_ufr"],
                "after_ufr": b["after_ufr"],
                "before_optics": b["before_optics"],
                "after_optics": b["after_optics"],
                "weight_sweep_hue_banding": b["sweep_audit"],
            }
            for b in burst_bundles
        ],
        "phase11_default_hsv_sweep_reference": phase11_ref_sweeps,
        "artifacts": {
            "showcase_512": str(showcase_path),
            "exapted_512": str(exapted_poster_path),
            "checkpoint_gen299": str(pb_ckpt_path),
            "metrics_jsonl": str(pb_metrics_path),
        },
    }
    if branching_summary is not None:
        summary_payload["branching_runner_wall_time_s"] = float(
            branching_summary.get("total_wall_time_s", 0.0)
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n[Phase 12B] COMPLETE in {total_wall_s:.1f}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()

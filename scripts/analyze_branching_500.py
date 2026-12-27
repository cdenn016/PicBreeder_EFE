"""Phase 10B CPU Scale-Up Analysis Script (120-gen vs 500-gen).

Performs:
1. 120-gen (outputs/paper1/phase10_branching) vs 500-gen (outputs/paper1/phase10_branching_500)
   quantitative scaling comparison & trajectory milestones.
2. Phase 8 LayerizedCPPN UFR audit (extract_layer_maps_and_pca +
   run_layer_column_sweeps via audit_genome_kumar_ufr) on the top 3 highest-margin
   diverse multi-part elites from the 500-gen archive.
3. 256x256 2x2 Animated Weight-Articulation GIF sweeping the top 4 most sensitive
   individual weights of the #1 highest-margin 500-gen multi-part elite.
4. 512x512 Top-12 Multi-Part Showcase Poster with concept label, EoT margin,
   generation discovered, and node/edge/depth counts.
5. Readings of the winner archive that runs of different length can be compared on
   (:func:`archive_readings`), also alone with --archive-readings-only, which needs no encoder.

Usage:
    python scripts/analyze_branching_500.py
    python scripts/analyze_branching_500.py --input-dir outputs/paper1/phase10_branching_vitb16_2000 --archive-readings-only
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.config import CPPNConfig, resolve_device
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.diagnostics.metrics import effective_rank, late_revisit_rate_single_space, repeated_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIVATION_ID_TO_NAME = {v: k for k, v in ACTIVATION_NAME_TO_ID.items()}


def _cppn_cfg_from_ckpt(ckpt: dict[str, Any]) -> CPPNConfig:
    raw = ckpt.get("config", {}).get("cppn", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid}
    if "color_mode" not in filtered:
        filtered["color_mode"] = "hsv"
    if "init_hidden_nodes" not in filtered:
        filtered["init_hidden_nodes"] = 2
    return CPPNConfig(**filtered)
from efe_picbreeder.diagnostics.semantic_emergence import (
    audit_genome_kumar_ufr,
    summarize_ufr_audits,
)
from efe_picbreeder.encoder import DINOv2Encoder
from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive, NicheEntry


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def find_latest_checkpoint(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("gen_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
    return ckpts[-1]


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


def select_diverse_multipart_elites(
    archive: MultiNicheBranchingArchive,
    max_items: int = 12,
    min_hidden_nodes: int = 2,
) -> list[NicheEntry]:
    """Select top diverse concept-niche elites prioritizing multi-part complexity."""
    all_diverse = archive.get_top_diverse_elites(max_items=max(64, max_items * 2))
    multipart = [
        e for e in all_diverse if len(e.genome.hidden_ids()) >= min_hidden_nodes
    ]
    if len(multipart) >= max_items:
        return multipart[:max_items]
    seen = {e.genome.genome_id for e in multipart}
    for e in all_diverse:
        if len(multipart) >= max_items:
            break
        if e.genome.genome_id not in seen:
            multipart.append(e)
            seen.add(e.genome.genome_id)
    return multipart[:max_items]


@torch.no_grad()
def render_top12_multipart_poster(
    entries: Sequence[NicheEntry],
    renderer: CPPNRenderer,
    save_path: Path,
    tile_size: int = 512,
    title: str = "Phase 10B (500 Gen CPU BF16): Top-12 Diverse Multi-Part Elites (512×512)",
) -> Path:
    """Render a crisp 3x4 512x512 Top-12 Multi-Part Showcase Poster."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    items = list(entries)[:12]
    n = len(items)
    ncols = 4
    nrows = math.ceil(max(1, n) / ncols)

    hi_renderer = CPPNRenderer(renderer.cfg, device=renderer.device)
    rendered_imgs: list[np.ndarray] = []
    for entry in items:
        img = hi_renderer.render_batch([entry.genome], render_size=tile_size)[0]
        img_np = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        rendered_imgs.append(img_np)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.6, nrows * 4.1 + 0.8),
        dpi=160,
        facecolor="#0f1117",
    )
    axes_flat = list(np.asarray(axes).ravel())

    for idx, ax in enumerate(axes_flat):
        ax.set_facecolor("#0f1117")
        if idx < n:
            entry = items[idx]
            g = entry.genome
            n_nodes = len(g.nodes)
            n_conns = len(g.enabled_connections())
            depth = g.max_depth
            ax.imshow(rendered_imgs[idx], interpolation="bilinear")
            ax.set_title(
                f"#{idx + 1}  {entry.concept_label}\n"
                f"EoT margin {entry.eot_margin:+.4f}  |  gen {entry.generation}\n"
                f"N={n_nodes}  E={n_conns}  D={depth}",
                color="#f1f5f9",
                fontsize=9.5,
                fontweight="bold",
                pad=6,
            )
            for spine in ax.spines.values():
                spine.set_edgecolor("#334155")
                spine.set_linewidth(1.0)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis("off")

    fig.suptitle(
        title,
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return save_path


@torch.no_grad()
def find_top_sensitive_weights(
    genome: Genome,
    renderer: CPPNRenderer,
    top_k: int = 4,
    probe_delta: float = 1.0,
    probe_size: int = 112,
) -> list[dict[str, Any]]:
    """Rank enabled connections by visual pixel sensitivity under +/- probe_delta."""
    base_img = renderer.render_batch([genome], render_size=probe_size)[0]
    enabled = genome.enabled_connections()
    ranked: list[dict[str, Any]] = []

    for conn in enabled:
        g_plus = genome.clone()
        g_minus = genome.clone()
        g_plus.connections[conn.innovation_id].weight = float(conn.weight + probe_delta)
        g_minus.connections[conn.innovation_id].weight = float(conn.weight - probe_delta)

        imgs = renderer.render_batch([g_plus, g_minus], render_size=probe_size)
        diff_plus = float(torch.mean((imgs[0] - base_img) ** 2).sqrt().item())
        diff_minus = float(torch.mean((imgs[1] - base_img) ** 2).sqrt().item())
        diff_span = float(torch.mean((imgs[0] - imgs[1]) ** 2).sqrt().item())
        sensitivity = 0.5 * (diff_plus + diff_minus) + 0.5 * diff_span

        out_act = ACTIVATION_ID_TO_NAME.get(
            genome.nodes[conn.out_id].activation_id,
            f"act{genome.nodes[conn.out_id].activation_id}",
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
def render_weight_articulation_gif(
    entry: NicheEntry,
    renderer: CPPNRenderer,
    save_path: Path,
    tile_size: int = 256,
    n_frames: int = 32,
    delta_max: float = 1.5,
    frame_duration_ms: int = 90,
) -> tuple[Path, list[dict[str, Any]]]:
    """Render a 256x256 2x2 Animated Weight-Articulation GIF for the top 4 weights."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    genome = entry.genome
    top_weights = find_top_sensitive_weights(genome, renderer, top_k=4, probe_delta=1.0, probe_size=112)

    pad = 8
    header_h = 34
    sub_h = 22
    grid_w = 2 * tile_size + 3 * pad
    grid_h = header_h + 2 * (tile_size + sub_h) + 3 * pad

    try:
        font_title = ImageFont.truetype("arial.ttf", 14)
        font_sub = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    hi_renderer = CPPNRenderer(renderer.cfg, device=renderer.device)
    frames: list[Image.Image] = []

    for f_idx in range(n_frames):
        phase = 2.0 * math.pi * f_idx / float(n_frames)
        delta = float(delta_max * math.sin(phase))

        batch_genomes: list[Genome] = []
        for w_info in top_weights:
            g_mod = genome.clone()
            g_mod.connections[w_info["innovation"]].weight = float(w_info["base_weight"] + delta)
            batch_genomes.append(g_mod)

        imgs = hi_renderer.render_batch(batch_genomes, render_size=tile_size)
        imgs_u8 = (
            imgs.detach()
            .float()
            .cpu()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .numpy()
        )

        canvas = Image.new("RGB", (grid_w, grid_h), (15, 17, 23))
        draw = ImageDraw.Draw(canvas)
        title_str = (
            f"Top Elite: {entry.concept_label} (margin {entry.eot_margin:+.4f}, gen {entry.generation})  |  "
            f"dw = {delta:+.2f}"
        )
        draw.text((pad, 9), title_str, fill=(241, 245, 249), font=font_title)

        for q_idx, w_info in enumerate(top_weights):
            r = q_idx // 2
            c = q_idx % 2
            x0 = pad + c * (tile_size + pad)
            y0 = header_h + pad + r * (tile_size + sub_h + pad)

            sub_str = (
                f"W{q_idx + 1}: n{w_info['in_node']}->n{w_info['out_node']}({w_info['out_activation']}) "
                f"w={w_info['base_weight'] + delta:+.2f}"
            )
            draw.text((x0 + 2, y0 + 4), sub_str, fill=(203, 213, 225), font=font_sub)

            tile_img = Image.fromarray(imgs_u8[q_idx], mode="RGB")
            canvas.paste(tile_img, (x0, y0 + sub_h))

        frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=True,
    )
    return save_path, top_weights


def build_comparison(sum120: dict[str, Any], sum500: dict[str, Any]) -> dict[str, Any]:
    a120, a500 = sum120["archive_summary"], sum500["archive_summary"]
    w120, w500 = sum120["winner_stats"], sum500["winner_stats"]
    d120, d500 = sum120["diversity_stats"], sum500["diversity_stats"]
    c120, c500 = sum120["complexity_stats"], sum500["complexity_stats"]

    niche_margins_120 = [v["top_eot_margin"] for v in a120["niches"].values()]
    niche_margins_500 = [v["top_eot_margin"] for v in a500["niches"].values()]

    return {
        "generations": {"gen_120": sum120["generations"], "gen_500": sum500["generations"]},
        "total_evals": {
            "gen_120": sum120["generations"] * sum120["pop_size"],
            "gen_500": sum500["generations"] * sum500["pop_size"],
        },
        "wall_time_s": {
            "gen_120": float(sum120["total_wall_time_s"]),
            "gen_500": float(sum500["total_wall_time_s"]),
        },
        "num_niches": {"gen_120": int(a120["num_niches"]), "gen_500": int(a500["num_niches"])},
        "total_niche_elites": {
            "gen_120": int(a120["total_niche_elites"]),
            "gen_500": int(a500["total_niche_elites"]),
        },
        "total_branches": {
            "gen_120": int(a120["total_branches"]),
            "gen_500": int(a500["total_branches"]),
        },
        "archive_max_eot_margin": {
            "gen_120": float(max(niche_margins_120)) if niche_margins_120 else 0.0,
            "gen_500": float(max(niche_margins_500)) if niche_margins_500 else 0.0,
        },
        "archive_mean_niche_top_margin": {
            "gen_120": float(np.mean(niche_margins_120)) if niche_margins_120 else 0.0,
            "gen_500": float(np.mean(niche_margins_500)) if niche_margins_500 else 0.0,
        },
        "winner_max_eot_margin": {
            "gen_120": float(w120["max_eot_margin"]),
            "gen_500": float(w500["max_eot_margin"]),
        },
        "winner_mean_eot_margin": {
            "gen_120": float(w120["mean_eot_margin"]),
            "gen_500": float(w500["mean_eot_margin"]),
        },
        "winner_positive_margin_frac": {
            "gen_120": float(w120["positive_margin_frac"]),
            "gen_500": float(w500["positive_margin_frac"]),
        },
        "final_dino_erank": {
            "gen_120": float(d120["final_dino_erank"]),
            "gen_500": float(d500["final_dino_erank"]),
        },
        "final_dino_koleo": {
            "gen_120": float(d120["final_dino_koleo"]),
            "gen_500": float(d500["final_dino_koleo"]),
        },
        "final_clip_erank": {
            "gen_120": float(d120["final_clip_erank"]),
            "gen_500": float(d500["final_clip_erank"]),
        },
        "final_clip_koleo": {
            "gen_120": float(d120["final_clip_koleo"]),
            "gen_500": float(d500["final_clip_koleo"]),
        },
        "mean_late_revisit_rate": {
            "gen_120": float(d120["mean_late_revisit_rate"]),
            "gen_500": float(d500["mean_late_revisit_rate"]),
        },
        "final_mean_nodes": {
            "gen_120": float(c120["final_mean_nodes"]),
            "gen_500": float(c500["final_mean_nodes"]),
        },
        "final_max_nodes": {
            "gen_120": int(c120["final_max_nodes"]),
            "gen_500": int(c500["final_max_nodes"]),
        },
        "final_mean_conns": {
            "gen_120": float(c120["final_mean_conns"]),
            "gen_500": float(c500["final_mean_conns"]),
        },
        "final_max_conns": {
            "gen_120": int(c120["final_max_conns"]),
            "gen_500": int(c500["final_max_conns"]),
        },
        "final_mean_depth": {
            "gen_120": float(c120["final_mean_depth"]),
            "gen_500": float(c500["final_mean_depth"]),
        },
    }


def extract_milestones(records: Sequence[dict[str, Any]], gens: Sequence[int]) -> list[dict[str, Any]]:
    by_gen = {int(r["gen"]): r for r in records}
    out: list[dict[str, Any]] = []
    for g in gens:
        if g in by_gen:
            r = by_gen[g]
            out.append(
                {
                    "gen": g,
                    "num_niches": int(r.get("num_niches", 0)),
                    "total_niche_elites": int(r.get("total_niche_elites", 0)),
                    "winner_eot_margin_mean": float(r.get("winner_eot_margin_mean", 0.0)),
                    "winner_eot_margin_max": float(r.get("winner_eot_margin_max", 0.0)),
                    "winner_positive_margin_frac": float(r.get("winner_positive_margin_frac", 0.0)),
                    "effective_rank": float(r.get("effective_rank", 0.0)),
                    "clip_effective_rank": float(r.get("clip_effective_rank", 0.0)),
                    "revisit_rate": float(r.get("revisit_rate", 0.0)),
                    "mean_nodes": float(r.get("mean_nodes", 0.0)),
                    "mean_conns": float(r.get("mean_conns", 0.0)),
                    "mean_depth": float(r.get("mean_depth", 0.0)),
                }
            )
    return out


def archive_readings(
    ckpt: dict[str, Any], lookbacks: Sequence[int] = (200, 400), sizes: Sequence[int] = (6000, 12000)
) -> dict[str, Any]:
    """Winner-archive quantities that do not grow with the length of the run, beside those that do.

    The late revisit rate compares a winner with all older ones, whose number grows; with a look-back it
    compares only with those at most so many generations older. The effective rank grows with the number of
    winners; ``effective_rank_at`` takes evenly spaced winners of a common number. A winner is repeated if
    its stored DINOv2 embedding equals that of an earlier one, as that of a selected elite copy does.
    """
    dino, clip = ckpt["archive_dino_embeddings"].float(), ckpt["archive_clip_embeddings"].float()  # (N, d) each
    gens = [int(g) for g in ckpt["archive_gens"]]
    margins = np.asarray(ckpt["all_winner_margins"], dtype=np.float64)  # (N,)
    gap = int(ckpt["config"]["diagnostics"]["revisit_min_gen_gap"])
    repeated = repeated_rows(dino)
    n = int(dino.shape[0])

    def _rate(max_gap: int | None) -> float:
        return late_revisit_rate_single_space(dino, gens, start_gen=gap, min_gen_gap=gap, max_gen_gap=max_gap)

    ranks = {}
    for size in sizes:
        if size <= n:
            idx = torch.linspace(0, n - 1, steps=int(size)).round().long()
            ranks[str(size)] = {"dino": float(effective_rank(dino[idx])), "clip": float(effective_rank(clip[idx]))}
    return {
        "num_winners": n,
        "repeated_winners": int(repeated.sum()),
        "repeated_winner_share": float(repeated.double().mean()),
        "positive_margin_frac": float((margins > 0.0).mean()),
        "positive_margin_frac_without_repeats": float((margins[~repeated.numpy()] > 0.0).mean()),
        "late_revisit_rate": _rate(None),
        "late_revisit_rate_by_lookback": {str(k): _rate(int(k)) for k in lookbacks},
        "effective_rank_at": ranks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 10B/10C CPU Scale-Up.")
    parser.add_argument("--dir-120", type=str, default=str(REPO_ROOT / "outputs" / "paper1" / "phase10_branching"))
    parser.add_argument("--dir-500", type=str, default=str(REPO_ROOT / "outputs" / "paper1" / "phase10_branching_500"))
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Target run directory to analyze (defaults to --dir-500).",
    )
    parser.add_argument(
        "--out-json-name",
        type=str,
        default=None,
        help="Output JSON filename inside target dir (defaults to analysis_500.json or analysis_1000.json).",
    )
    parser.add_argument(
        "--poster-title",
        type=str,
        default=None,
        help="Optional title for top12_multipart_512.png.",
    )
    parser.add_argument("--archive-readings-only", action="store_true",
                        help="Only write archive_readings.json into the target directory; no rendering, no encoder.")
    parser.add_argument("--ufr-sweeps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    args = parser.parse_args()

    device = resolve_device(args.device)
    dir_120 = Path(args.dir_120)
    dir_500 = Path(args.dir_500)
    target_dir = Path(args.input_dir) if args.input_dir is not None else dir_500

    if args.archive_readings_only:
        from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

        readings = archive_readings(safe_load_checkpoint(find_latest_checkpoint(target_dir), map_location="cpu"))
        (target_dir / "archive_readings.json").write_text(json.dumps(readings, indent=2), encoding="utf-8")
        print(json.dumps(readings, indent=2))
        return

    sum_target = load_json(target_dir / "summary.json")
    sum120 = load_json(dir_120 / "summary.json") if (dir_120 / "summary.json").exists() else None
    sum500 = load_json(dir_500 / "summary.json") if (dir_500 / "summary.json").exists() else None
    metrics_target = load_jsonl(target_dir / "metrics.jsonl")

    comparison = build_comparison(sum120, sum_target) if sum120 is not None else {}
    comparison_vs_500 = (
        build_comparison(sum500, sum_target)
        if (sum500 is not None and target_dir != dir_500)
        else None
    )
    target_gens = int(sum_target.get("generations", 500))
    milestone_gens = [0, 50, 119, 200, 300, 400, 499]
    if target_gens > 500:
        milestone_gens.extend([600, 700, 800, 900, target_gens - 1])
    milestones = extract_milestones(metrics_target, milestone_gens)

    # Load final checkpoint & reconstruct archive
    ckpt_path = find_latest_checkpoint(target_dir)
    print(f"Loading checkpoint: {ckpt_path}")
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")

    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])

    cppn_cfg = _cppn_cfg_from_ckpt(ckpt)
    renderer = CPPNRenderer(cppn_cfg, device=device)

    # Select top-12 diverse multi-part elites
    top12 = select_diverse_multipart_elites(archive, max_items=12, min_hidden_nodes=2)
    top3 = top12[:3]

    poster_path = target_dir / "top12_multipart_512.png"
    gif_path = target_dir / "top_elite_articulation.gif"
    top_weights: list[dict[str, Any]] = []

    if top12:
        # 1. Render 512x512 Top-12 Multi-Part Showcase Poster
        poster_title = args.poster_title or (
            f"Phase 10C ({target_gens} Gen ViT-B/16): Top-12 Diverse Multi-Part Elites (512×512)"
            if target_gens >= 1000
            else f"Phase 10B ({target_gens} Gen): Top-12 Diverse Multi-Part Elites (512×512)"
        )
        print(f"Rendering Top-12 512x512 poster -> {poster_path}")
        render_top12_multipart_poster(top12, renderer, poster_path, tile_size=512, title=poster_title)
    else:
        print("Warning: Archive has 0 multi-part elites; skipping Top-12 poster and articulation GIF.")

    if top3:
        # 2. Render 256x256 2x2 Animated Weight-Articulation GIF for #1 elite
        print(f"Rendering 256x256 2x2 weight-articulation GIF for #{1} ({top3[0].concept_label}) -> {gif_path}")
        _, top_weights = render_weight_articulation_gif(
            entry=top3[0],
            renderer=renderer,
            save_path=gif_path,
            tile_size=256,
            n_frames=32,
            delta_max=1.5,
            frame_duration_ms=90,
        )

    # 3. Run Phase 8 LayerizedCPPN UFR audit on Top 3 diverse multi-part elites
    ufr_audits = []
    ufr_audit_records: list[dict[str, Any]] = []
    if top3:
        print(f"Loading DINOv2 encoder on {device} for Phase 8 LayerizedCPPN UFR audit...")
        dinov2 = DINOv2Encoder(
            model_name="facebook/dinov2-small",
            device=device,
            pooling="cls",
            use_amp_bf16=True,
            cpu_bf16=True,
        )
        for rank, entry in enumerate(top3, start=1):
            print(
                f"Auditing Top-{rank} elite: {entry.concept_label!r} "
                f"(margin={entry.eot_margin:+.4f}, gen={entry.generation}, "
                f"N={len(entry.genome.nodes)}, E={len(entry.genome.enabled_connections())}, "
                f"D={entry.genome.max_depth})"
            )
            audit_genome = _canonicalize_for_renderer(entry.genome)
            audit = audit_genome_kumar_ufr(
                genome=audit_genome,
                renderer=renderer,
                dinov2_encoder=dinov2,
                render_size=112,
                num_sweeps=args.ufr_sweeps,
                sweep_steps=17,
                delta_max=1.5,
                jitter_views=1,
                jitter_max_shift_px=1.0,
                seed=args.seed + rank,
            )
            ufr_audits.append(audit)
            rec = audit.to_dict()
            rec["rank"] = rank
            rec["concept_label"] = entry.concept_label
            rec["eot_margin"] = float(entry.eot_margin)
            rec["u_eot"] = float(entry.u_eot)
            rec["generation"] = int(entry.generation)
            ufr_audit_records.append(rec)

    ufr_summary = summarize_ufr_audits(ufr_audits) if ufr_audits else {}

    # Collect Top-12 metadata
    top12_meta = []
    for idx, entry in enumerate(top12, start=1):
        g = entry.genome
        top12_meta.append(
            {
                "rank": idx,
                "concept_label": entry.concept_label,
                "eot_margin": float(entry.eot_margin),
                "u_eot": float(entry.u_eot),
                "generation": int(entry.generation),
                "num_nodes": len(g.nodes),
                "num_hidden_nodes": len(g.hidden_ids()),
                "num_enabled_conns": len(g.enabled_connections()),
                "max_depth": int(g.max_depth),
                "genome_id": int(g.genome_id),
            }
        )

    # New concepts discovered after gen 120 / gen 500
    c120_set = set(sum120["archive_summary"]["discovered_concepts"]) if sum120 is not None else set()
    c500_set = set(sum500["archive_summary"]["discovered_concepts"]) if sum500 is not None else set()
    ctarget_set = set(sum_target["archive_summary"]["discovered_concepts"])
    new_concepts = sorted(ctarget_set - c120_set) if sum120 is not None else []
    new_concepts_beyond_500 = sorted(ctarget_set - c500_set) if sum500 is not None else []

    analysis = {
        "checkpoint_used": str(ckpt_path),
        "comparison_120_vs_target": comparison,
        "comparison_500_vs_target": comparison_vs_500,
        "milestones": milestones,
        "archive_readings": archive_readings(ckpt),
        "new_concepts_beyond_120": new_concepts,
        "new_concepts_beyond_500": new_concepts_beyond_500,
        "top12_multipart_elites": top12_meta,
        "top3_ufr_audits": ufr_audit_records,
        "top3_ufr_summary": ufr_summary,
        "top1_articulation_weights": top_weights,
        "artifacts": {
            "top12_poster": str(poster_path),
            "articulation_gif": str(gif_path),
            "branching_showcase": str(target_dir / "branching_showcase_512.png"),
        },
    }

    out_json_name = args.out_json_name or (f"analysis_{target_gens}.json")
    out_json = target_dir / out_json_name
    out_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print(f"\nSaved analysis JSON -> {out_json}")

    # Concise stdout summary
    print("\n=== 120-Gen vs 500-Gen Comparison ===")
    for k, v in comparison.items():
        print(f"  {k:32s}: 120g={v['gen_120']}  ->  500g={v['gen_500']}")

    print("\n=== Top-3 Diverse Multi-Part Elites: Phase 8 LayerizedCPPN UFR Audit ===")
    for r in ufr_audit_records:
        print(
            f"  #{r['rank']} {r['concept_label']:14s} (margin={r['eot_margin']:+.4f}, gen={r['generation']:3d}, "
            f"N={r['num_nodes']}, E={r['num_enabled_conns']}, D={r['max_depth']}): "
            f"max_diff={r['layerize_max_abs_diff']:.2e} | "
            f"novel={r['num_novel_maps']}/{r['total_hidden_neurons']} ({100*r['novel_map_fraction']:.1f}%) | "
            f"PCA_sym={r['pca_active_hidden_sym_energy']:.4f} | "
            f"straight={r['col_sweep_active_straightness']:.4f} | "
            f"jitter={r['col_sweep_active_mid_jitter']:.4f}"
        )


if __name__ == "__main__":
    main()

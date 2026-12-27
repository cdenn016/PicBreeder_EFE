"""Phase 11: Two-Timescale Active Inference ("Opportunistic Exaptation Bursts") Experiment.

Runs:
1. 6 isolated 120-gen Exaptation Refinement Bursts forked from clean Phase 10D
   (2,000-gen ViT-B/16) UFR stepping stones:
   - dragonfly        (dragonfly -> dragonfly)
   - eye              (eye -> eye)
   - apple            (apple -> apple)
   - butterfly        (butterfly -> butterfly)
   - skull_exapted    (human face -> skull, classic Picbreeder exaptation!)
   - mushroom         (mushroom -> mushroom)
2. 2 matched Gen-0 From-Scratch Controls (same 120-gen ExaptationBurstRunner,
   same ViT-B/16 detail-aware critic, same budget, random minimal Gen-0 CPPNs):
   - from_scratch_skull
   - from_scratch_butterfly
3. Kumar-exact LayerizedCPPN UFR audit on all 6 Before stepping stones, all 6
   After refined genomes, and both From-Scratch controls -> ``summary.json``.
4. Crisp 512x512 progression poster ``exaptation_before_after_512.png`` showing
   ``Gen 0 -> Burst g40 -> Burst g80 -> Burst g120`` for all 8 runs.
5. 256x256 2x2 Animated Weight-Articulation GIFs (``refined_1_articulation.gif``
   and ``refined_2_articulation.gif``) for the top 2 refined objects.

6. Optional budget-matched controls (``--budget-matched-controls``, stage 2): for every exaptation
   spec and every seed in ``--control-seeds`` / ``--seed-preset`` (at least 5 recommended), the
   treatment burst and a from-scratch control are run with the SAME seed; the control gets the
   upstream evaluation budget that produced the stepping stone plus the burst budget. Results go to
   ``<output-dir>/budget_matched/summary.json`` with provenance and paired statistics.

Usage:
    python scripts/run_exaptation_bursts.py
    python scripts/run_exaptation_bursts.py --budget-matched-controls --seed-preset dev5
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import dataclass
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
from efe_picbreeder.diagnostics.semantic_emergence import (
    audit_genome_kumar_ufr,
    summarize_ufr_audits,
)
from efe_picbreeder.encoder import MultiBackboneEncoder
from efe_picbreeder.provenance import build_provenance, file_sha256, run_is_reusable, write_provenance
from efe_picbreeder.seeds import add_seed_preset_argument, resolve_seeds
from efe_picbreeder.stats import holm_adjust, paired_comparison
from efe_picbreeder.engine.exaptation import (
    CLIPTextEncoderCache,
    DetailAwareEoTCritic,
    ExaptationBurstConfig,
    ExaptationBurstResult,
    ExaptationBurstRunner,
    load_niche_stepping_stone,
)

ACTIVATION_ID_TO_NAME = {v: k for k, v in ACTIVATION_NAME_TO_ID.items()}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / "outputs" / "paper1" / "phase10_branching_vitb16_2000" / "checkpoints" / "gen_1999.pt"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "paper1" / "phase11_exaptation"
DEFAULT_CONTROL_SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)


def _cppn_cfg_from_dict(cfg_dict: Any, **overrides: Any) -> CPPNConfig:
    raw = cfg_dict.get("cppn", {}) if isinstance(cfg_dict, dict) else {}
    if not isinstance(raw, dict):
        raw = {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid}
    filtered.update(overrides)
    return CPPNConfig(**filtered)


def _compute_milestone_gens(generations: int) -> tuple[int, ...]:
    g = max(1, int(generations))
    if g == 1:
        return (0,)
    if g <= 4:
        return tuple(range(g))
    return tuple(sorted({0, g // 3, (2 * g) // 3, g - 1}))


@dataclass(frozen=True)
class BurstSpec:
    run_name: str
    display_label: str
    target_concept: str
    source_concept: str | None  # None -> Gen-0 From-Scratch control
    seed: int


BURST_SPECS: tuple[BurstSpec, ...] = (
    BurstSpec(
        run_name="dragonfly",
        display_label="dragonfly",
        target_concept="dragonfly",
        source_concept="dragonfly",
        seed=101,
    ),
    BurstSpec(
        run_name="eye",
        display_label="eye",
        target_concept="eye",
        source_concept="eye",
        seed=102,
    ),
    BurstSpec(
        run_name="apple",
        display_label="apple",
        target_concept="apple",
        source_concept="apple",
        seed=103,
    ),
    BurstSpec(
        run_name="butterfly",
        display_label="butterfly",
        target_concept="butterfly",
        source_concept="butterfly",
        seed=104,
    ),
    BurstSpec(
        run_name="skull_exapted",
        display_label="human face -> skull",
        target_concept="skull",
        source_concept="human face",
        seed=105,
    ),
    BurstSpec(
        run_name="mushroom",
        display_label="mushroom",
        target_concept="mushroom",
        source_concept="mushroom",
        seed=106,
    ),
    BurstSpec(
        run_name="from_scratch_skull",
        display_label="Gen-0 -> skull (ctrl)",
        target_concept="skull",
        source_concept=None,
        seed=205,
    ),
    BurstSpec(
        run_name="from_scratch_butterfly",
        display_label="Gen-0 -> butterfly (ctrl)",
        target_concept="butterfly",
        source_concept=None,
        seed=204,
    ),
)


def archive_niches(checkpoint: Any) -> dict[str, Any] | None:
    """The ``archive.niches`` mapping of a loaded upstream checkpoint, or ``None`` when it has none."""
    if not isinstance(checkpoint, dict):
        return None
    archive = checkpoint.get("archive")
    if not isinstance(archive, dict) or not isinstance(archive.get("niches"), dict):
        return None
    return archive["niches"]


def partition_specs_by_archive(
    specs: Sequence[BurstSpec],
    niches: dict[str, Any] | None,
) -> tuple[list[BurstSpec], list[dict[str, Any]]]:
    """Split ``specs`` into those whose source niche exists in the archive and skip records for the rest.

    From-scratch controls (``source_concept is None``) never need a niche and are always kept. A spec
    whose ``source_concept`` is absent from ``niches`` (or present with an empty bucket) is skipped,
    never replaced by another concept. ``niches=None`` (archive unknown) keeps every spec, so the
    stepping-stone loader reports a missing checkpoint as before.
    """
    if niches is None:
        return list(specs), []
    available = sorted(k for k, v in niches.items() if v)
    kept: list[BurstSpec] = []
    skipped: list[dict[str, Any]] = []
    for s in specs:
        if s.source_concept is None or niches.get(s.source_concept):
            kept.append(s)
            continue
        skipped.append(
            {
                "run_name": s.run_name,
                "source_concept": s.source_concept,
                "target_concept": s.target_concept,
                "reason": f"source niche {s.source_concept!r} is absent from the upstream archive "
                f"({len(available)} niches); the spec is skipped, not substituted",
                "available_niches": available,
            }
        )
    return kept, skipped


def _report_skipped(skipped: Sequence[dict[str, Any]], tag: str) -> None:
    for rec in skipped:
        print(
            f"{tag} SKIPPED spec {rec['run_name']}: {rec['reason']}. Available: {rec['available_niches']}",
            flush=True,
        )


def _matched_comparison(per_run_summary: dict[str, Any], exapted: str, scratch: str) -> dict[str, Any]:
    """Exapted vs. from-scratch final ``u_detail_eot``; a skipped run leaves the comparison marked skipped."""
    missing = [n for n in (exapted, scratch) if n not in per_run_summary]
    if missing:
        return {"skipped": f"runs not available: {missing}"}
    u_exapted = per_run_summary[exapted]["final"]["u_detail_eot"]
    u_scratch = per_run_summary[scratch]["final"]["u_detail_eot"]
    return {
        "exapted_u_detail_eot": u_exapted,
        "from_scratch_u_detail_eot": u_scratch,
        "delta_u_detail_eot": (u_exapted - u_scratch),
    }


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
    genome: Genome,
    label: str,
    u_detail_eot: float,
    renderer: CPPNRenderer,
    save_path: Path,
    tile_size: int = 256,
    n_frames: int = 32,
    delta_max: float = 1.5,
    frame_duration_ms: int = 90,
) -> tuple[Path, list[dict[str, Any]]]:
    """Render a 256x256 2x2 Animated Weight-Articulation GIF for the top 4 sensitive weights."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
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
            f"Phase 11 Refined: {label} (u_detail {u_detail_eot:+.4f}, "
            f"N={len(genome.nodes)} E={len(genome.enabled_connections())}) | dw={delta:+.2f}"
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


@torch.no_grad()
def render_progression_poster(
    results: Sequence[tuple[BurstSpec, ExaptationBurstResult]],
    renderer: CPPNRenderer,
    save_path: Path,
    refined_dir: Path,
    tile_size: int = 512,
    milestone_gens: tuple[int, ...] = (0, 40, 80, 119),
) -> Path:
    """Render 512x512 progression poster (Gen 0 -> g40 -> g80 -> g120) for all 8 runs."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    refined_dir.mkdir(parents=True, exist_ok=True)

    nrows = len(results)
    ncols = len(milestone_gens)
    hi_renderer = CPPNRenderer(renderer.cfg, device=renderer.device)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 3.5 + 0.6, nrows * 3.8 + 1.0),
        dpi=160,
        facecolor="#0f1117",
        squeeze=False,
    )

    col_headers: list[str] = []
    for idx_m, g_m in enumerate(milestone_gens):
        if idx_m == 0:
            col_headers.append("Gen 0 (Stepping Stone / Init)")
        elif idx_m == ncols - 1:
            col_headers.append(f"Burst Gen {g_m + 1} (Refined)")
        else:
            col_headers.append(f"Burst Gen {g_m}")

    for r_idx, (spec, res) in enumerate(results):
        avail_gens = sorted(res.snapshots.keys())
        for c_idx, target_g in enumerate(milestone_gens):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("#0f1117")
            # Match closest available milestone if generations != 120
            snap_g = target_g if target_g in res.snapshots else avail_gens[min(c_idx, len(avail_gens) - 1)]
            snap = res.snapshots[snap_g]

            img = hi_renderer.render_batch([snap.genome], render_size=tile_size)[0]
            img_np = img.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            ax.imshow(img_np, interpolation="bilinear")

            # Also save individual 512x512 final refined PNG
            if c_idx == ncols - 1:
                u8 = np.clip(np.round(img_np * 255.0), 0, 255).astype(np.uint8)
                Image.fromarray(u8, mode="RGB").save(refined_dir / f"{spec.run_name}_512.png")

            tag = f"{spec.display_label}" if c_idx == 0 else f"g{snap.generation + 1 if snap.generation > 0 else 0}"
            title_color = "#fde68a" if spec.source_concept is None else "#f1f5f9"
            ax.set_title(
                f"{tag}  |  u={snap.u_detail_eot:+.4f} (m={snap.raw_detail_margin:+.4f})\n"
                f"N={snap.num_nodes}  E={snap.num_conns}  D={snap.max_depth}",
                color=title_color,
                fontsize=8.8,
                fontweight="bold",
                pad=4,
            )

            border_color = "#f59e0b" if spec.source_concept is None else "#38bdf8" if c_idx == ncols - 1 else "#334155"
            border_width = 1.8 if c_idx == ncols - 1 else 1.0
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(border_width)
            ax.set_xticks([])
            ax.set_yticks([])

            if r_idx == 0:
                ax.text(
                    0.5,
                    1.22,
                    col_headers[c_idx],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    color="#94a3b8",
                    fontsize=10.5,
                    fontweight="bold",
                )

    fig.suptitle(
        "Phase 11: Two-Timescale Active Inference — Exaptation Bursts vs. Gen-0 From-Scratch Controls (512×512)",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    fig.savefig(save_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return save_path


def upstream_evals_for_stone(stone_generation: int, upstream_pop_size: int) -> int:
    r"""Evaluations the upstream run spent up to and including the stone's generation, $(g + 1) P$.

    The Phase 10 branching runner evaluates exactly ``pop_size`` genomes per generation (branch
    offspring replace population slots), so this is the budget that produced the stepping stone.
    """
    if stone_generation < 0 or upstream_pop_size <= 0:
        raise ValueError(f"invalid upstream budget inputs: gen={stone_generation}, pop={upstream_pop_size}")
    return int((int(stone_generation) + 1) * int(upstream_pop_size))


def budget_matched_control_generations(upstream_evals: int, burst_generations: int, pop_size: int) -> int:
    r"""Generations a from-scratch control needs to receive upstream plus burst evaluations.

    $G_{\mathrm{ctrl}} = G_{\mathrm{burst}} + \lceil E_{\mathrm{up}} / P \rceil$, so the control's budget
    $G_{\mathrm{ctrl}} P$ is at least $E_{\mathrm{up}} + G_{\mathrm{burst}} P$ and exceeds it by less than $P$.
    """
    if pop_size <= 0 or burst_generations < 0 or upstream_evals < 0:
        raise ValueError("pop_size must be positive and budgets non-negative")
    return int(burst_generations) + int(math.ceil(int(upstream_evals) / int(pop_size)))


def run_budget_matched_controls(
    args: argparse.Namespace,
    encoder: MultiBackboneEncoder,
    device: torch.device,
    ckpt_cppn_cfg: CPPNConfig,
) -> dict[str, Any]:
    """Treatment bursts and budget-matched from-scratch controls on shared seeds (stage 2 control 6)."""
    seeds = resolve_seeds(args.control_seeds, args.seed_preset, DEFAULT_CONTROL_SEEDS)
    if len(seeds) < 5:
        print(f"[budget-matched] WARNING: {len(seeds)} seeds per concept; the review asks for at least 5.", flush=True)
    specs = [s for s in BURST_SPECS if s.source_concept is not None]
    if args.control_specs:
        wanted = set(args.control_specs)
        specs = [s for s in specs if s.run_name in wanted]

    ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    upstream_pop = int(((ckpt_meta.get("config") or {}).get("evolution") or {}).get("pop_size", 0))
    specs, skipped_specs = partition_specs_by_archive(specs, archive_niches(ckpt_meta))
    del ckpt_meta
    _report_skipped(skipped_specs, "[budget-matched]")
    if not specs:
        raise ValueError(
            "no exaptation specs selected for --budget-matched-controls"
            + (f" (skipped for missing source niches: {[r['run_name'] for r in skipped_specs]})" if skipped_specs else "")
        )

    out_dir: Path = args.output_dir / "budget_matched"
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_sha = file_sha256(args.checkpoint)

    text_cache = CLIPTextEncoderCache(model_name="openai/clip-vit-base-patch16", device=device)
    critics: dict[str, DetailAwareEoTCritic] = {}
    for spec in specs:
        if spec.target_concept not in critics:
            critics[spec.target_concept] = DetailAwareEoTCritic.from_clip(
                target_concept=spec.target_concept,
                model_name="openai/clip-vit-base-patch16",
                device=device,
                text_cache=text_cache,
                gamma_amb=50.0,
                brightness_reg_weight=0.15,
                min_brightness=0.08,
                min_contrast=0.05,
            )
    burst_cfg_fields = {f.name for f in dataclasses.fields(ExaptationBurstConfig)}

    def _cfg(spec: BurstSpec, seed: int, generations: int, scratch: bool) -> ExaptationBurstConfig:
        kw: dict[str, Any] = dict(
            target_concept=spec.target_concept,
            source_concept="from_scratch" if scratch else str(spec.source_concept),
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            elitism=args.elitism,
            generations=int(generations),
            render_size=args.render_size,
            color_mode=ckpt_cppn_cfg.color_mode,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            lambda_prag=3.0,
            lambda_epi=0.4,
            gamma_amb=50.0,
            brightness_reg_weight=0.15,
            min_brightness=0.08,
            min_contrast=0.05,
            snapshot_gens=_compute_milestone_gens(int(generations)),
            cpu_bf16=True,
            device=str(device),
            seed=int(seed),
        )
        if "activation_preset" in burst_cfg_fields:
            kw["activation_preset"] = ckpt_cppn_cfg.activation_preset
        if "radial_scale" in burst_cfg_fields:
            kw["radial_scale"] = float(ckpt_cppn_cfg.radial_scale)
        if "activations" in burst_cfg_fields:
            kw["activations"] = list(ckpt_cppn_cfg.activations)
        return ExaptationBurstConfig(**kw)

    def _run(name: str, cfg: ExaptationBurstConfig, stone: Genome | None, upstream: dict[str, Any]) -> ExaptationBurstResult:
        save_pt = runs_dir / f"{name}.pt"
        settings = dataclasses.asdict(cfg)
        if settings["tie_inherits_both"]:  # newer than the stored bursts, which had the value True
            del settings["tie_inherits_both"]
        prov = build_provenance(
            {"burst_cfg": settings, "stone_from": upstream},
            repo_root=REPO_ROOT,
            upstream={"checkpoint_sha256": ckpt_sha},
        )
        if save_pt.exists() and not args.no_resume and run_is_reusable(save_pt, prov)[0]:
            print(f"[budget-matched] reuse {name}", flush=True)
            return torch.load(save_pt, map_location="cpu", weights_only=False)
        print(f"[budget-matched] run {name} ({cfg.generations} gens x {cfg.pop_size})", flush=True)
        runner = ExaptationBurstRunner(config=cfg, encoder=encoder, critic=critics[cfg.target_concept])
        res = runner.run(stepping_stone=stone, run_name=name)
        torch.save(res, save_pt)
        write_provenance(save_pt, prov)
        return res

    rows: list[dict[str, Any]] = []
    for spec in specs:
        stone, meta = load_niche_stepping_stone(args.checkpoint, spec.source_concept, rank=0)
        stone_gen = int(meta.get("generation", 0))
        if args.upstream_evals is not None:
            upstream_evals = int(args.upstream_evals)
        else:
            if upstream_pop <= 0:
                raise ValueError("checkpoint config has no evolution.pop_size; pass --upstream-evals")
            upstream_evals = upstream_evals_for_stone(stone_gen, upstream_pop)
        ctrl_gens = budget_matched_control_generations(upstream_evals, args.generations, args.pop_size)
        for seed in seeds:
            up = {"spec": spec.run_name, "source": spec.source_concept, "stone_generation": stone_gen}
            treat = _run(f"{spec.run_name}_seed{seed}", _cfg(spec, seed, args.generations, False), stone, up)
            ctrl = _run(
                f"{spec.run_name}_scratch_matched_seed{seed}",
                _cfg(spec, seed, ctrl_gens, True),
                None,
                {**up, "upstream_evals": upstream_evals},
            )
            rows.append(
                {
                    "spec": spec.run_name,
                    "target_concept": spec.target_concept,
                    "seed": int(seed),
                    "stone_generation": stone_gen,
                    "upstream_evals": upstream_evals,
                    "treatment_burst_evals": int(args.generations) * int(args.pop_size),
                    "treatment_total_evals": upstream_evals + int(args.generations) * int(args.pop_size),
                    "control_generations": ctrl_gens,
                    "control_total_evals": ctrl_gens * int(args.pop_size),
                    "treatment_before_u_detail_eot": float(treat.before_snapshot.u_detail_eot),
                    "treatment_final_u_detail_eot": float(treat.final_snapshot.u_detail_eot),
                    "control_final_u_detail_eot": float(ctrl.final_snapshot.u_detail_eot),
                    "treatment_gain": float(treat.u_detail_eot_gain),
                    "control_gain": float(ctrl.u_detail_eot_gain),
                }
            )

    per_spec: dict[str, Any] = {}
    p_vals: dict[str, float] = {}
    for spec in specs:
        r = sorted((x for x in rows if x["spec"] == spec.run_name), key=lambda x: x["seed"])
        cmp_final = paired_comparison(
            [x["treatment_final_u_detail_eot"] for x in r],
            [x["control_final_u_detail_eot"] for x in r],
            higher_is_better=True,
        )
        per_spec[spec.run_name] = {"final_u_detail_eot": cmp_final}
        p_vals[spec.run_name] = cmp_final["p_two_sided"]
    for name, p in holm_adjust(p_vals).items():
        per_spec[name]["final_u_detail_eot"]["p_holm"] = p
    pooled_t = [float(np.mean([x["treatment_final_u_detail_eot"] for x in rows if x["seed"] == s])) for s in seeds]
    pooled_c = [float(np.mean([x["control_final_u_detail_eot"] for x in rows if x["seed"] == s])) for s in seeds]
    summary = {
        "experiment": "phase11_budget_matched_controls",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "seeds": [int(s) for s in seeds],
        "burst_generations": int(args.generations),
        "pop_size": int(args.pop_size),
        "budget_rule": "control gens = burst gens + ceil(upstream evals / pop); upstream evals = (stone gen + 1) * upstream pop",
        "rows": rows,
        "gain_reference": "treatment_gain counts from the stepping stone, which the upstream search produced; control_gain from the "
                          "best of the control's first random genomes. The two are not tested against each other.",
        "skipped_specs": skipped_specs,
        "per_spec": per_spec,
        "pooled_over_specs_by_seed": paired_comparison(pooled_t, pooled_c, higher_is_better=True),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_provenance(
        summary_path,
        build_provenance(
            {"seeds": summary["seeds"], "specs": [s.run_name for s in specs], "rows": rows},
            repo_root=REPO_ROOT,
            upstream={"checkpoint_sha256": ckpt_sha},
        ),
    )
    print(f"[budget-matched] wrote {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 11 Exaptation Bursts Experiment")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--generations", type=int, default=120)
    parser.add_argument("--pop-size", type=int, default=32)
    parser.add_argument("--num-parents", type=int, default=8)
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--render-size", type=int, default=112)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if burst_result.pt exists")
    parser.add_argument("--eval-only", action="store_true", help="Skip evolution; audit & render from saved burst_result.pt")
    parser.add_argument(
        "--gif-runs",
        nargs=2,
        default=None,
        help="Optional two run_names to render as refined_1_articulation.gif and refined_2_articulation.gif",
    )
    parser.add_argument(
        "--budget-matched-controls",
        action="store_true",
        help="Stage 2: run treatment bursts and upstream-plus-burst budget-matched from-scratch controls on shared seeds.",
    )
    parser.add_argument(
        "--control-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_CONTROL_SEEDS),
        help="Seeds shared by treatment and control in --budget-matched-controls (default 5 seeds).",
    )
    add_seed_preset_argument(parser)
    parser.add_argument(
        "--control-specs",
        nargs="+",
        default=None,
        help="Subset of exaptation run_names for --budget-matched-controls (default: all six).",
    )
    parser.add_argument(
        "--upstream-evals",
        type=int,
        default=None,
        help="Override the upstream evaluation budget (default: (stone generation + 1) * checkpoint pop_size).",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bursts_dir = out_dir / "bursts"
    bursts_dir.mkdir(parents=True, exist_ok=True)

    t_start_all = time.perf_counter()

    # Load CPPN config from source checkpoint if available (preserves color_mode / activation_preset / radial_scale)
    ckpt_cppn_cfg = CPPNConfig(render_size=args.render_size, color_mode="hsv")
    upstream_niches: dict[str, Any] | None = None
    if args.checkpoint.exists():
        ckpt_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(ckpt_meta, dict) and isinstance(ckpt_meta.get("config"), dict):
            ckpt_cppn_cfg = _cppn_cfg_from_dict(ckpt_meta["config"], render_size=args.render_size)
        niches = archive_niches(ckpt_meta)
        upstream_niches = {k: bool(v) for k, v in niches.items()} if niches is not None else None
        del ckpt_meta

    # Load shared MultiBackboneEncoder (DINOv2-small + CLIP ViT-B/16) ONCE
    print(f"[Phase 11] Loading shared MultiBackboneEncoder on {device} (DINOv2-small + CLIP ViT-B/16)...", flush=True)
    encoder = MultiBackboneEncoder(
        dinov2_model_name="facebook/dinov2-small",
        clip_model_name="openai/clip-vit-base-patch16",
        device=device,
        cpu_bf16=True,
    )
    if args.budget_matched_controls:
        run_budget_matched_controls(args, encoder, device, ckpt_cppn_cfg)
        return

    # Specs whose source niche is absent from the upstream archive are skipped (never substituted).
    active_specs, skipped_specs = partition_specs_by_archive(BURST_SPECS, upstream_niches)
    _report_skipped(skipped_specs, "[Phase 11]")

    # Determine which bursts actually need to run before instantiating CLIP text critics
    specs_to_run = (
        []
        if args.eval_only
        else [
            s
            for s in active_specs
            if args.no_resume or not (bursts_dir / f"{s.run_name}.pt").exists()
        ]
    )

    # Detail-aware positive & anti-silhouette negative text prototypes, built on first use. A spec whose
    # .pt exists but whose fingerprint no longer matches is rerun in the loop below, so the critics must
    # not be limited to ``specs_to_run``.
    critics: dict[str, DetailAwareEoTCritic] = {}
    _text_cache: list[CLIPTextEncoderCache] = []

    def _critic(concept: str) -> DetailAwareEoTCritic:
        if concept not in critics:
            if not _text_cache:
                print("[Phase 11] Encoding CLIP ViT-B/16 detail-aware & anti-silhouette text prototypes...", flush=True)
                _text_cache.append(CLIPTextEncoderCache(model_name="openai/clip-vit-base-patch16", device=device))
            critics[concept] = DetailAwareEoTCritic.from_clip(
                target_concept=concept,
                model_name="openai/clip-vit-base-patch16",
                device=device,
                text_cache=_text_cache[0],
                gamma_amb=50.0,
                brightness_reg_weight=0.15,
                min_brightness=0.08,
                min_contrast=0.05,
            )
        return critics[concept]

    results: list[tuple[BurstSpec, ExaptationBurstResult]] = []
    snap_gens = _compute_milestone_gens(args.generations)
    log_gens = {0, max(0, args.generations // 3 - 1), max(0, (2 * args.generations) // 3 - 1), max(0, args.generations - 1)}
    burst_cfg_fields = {f.name for f in dataclasses.fields(ExaptationBurstConfig)}

    for idx, spec in enumerate(active_specs, start=1):
        save_pt = bursts_dir / f"{spec.run_name}.pt"
        fp_path = bursts_dir / f"{spec.run_name}.fp.json"
        import hashlib as _hashlib

        burst_fp = _hashlib.sha256(
            json.dumps(
                {
                    "run_name": spec.run_name,
                    "source_concept": spec.source_concept,
                    "target_concept": spec.target_concept,
                    "seed": int(spec.seed),
                    "pop_size": int(args.pop_size),
                    "num_parents": int(args.num_parents),
                    "elitism": int(args.elitism),
                    "generations": int(args.generations),
                    "render_size": int(args.render_size),
                    "checkpoint": str(args.checkpoint),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        fp_ok = False
        if fp_path.exists():
            try:
                fp_ok = json.loads(fp_path.read_text(encoding="utf-8")).get("config_fingerprint") == burst_fp
            except Exception:
                fp_ok = False
        if save_pt.exists() and (args.eval_only or (not args.no_resume and fp_ok)):
            print(f"[{idx}/{len(active_specs)}] Loading cached burst: {spec.run_name} ({save_pt})", flush=True)
            res: ExaptationBurstResult = torch.load(save_pt, map_location="cpu", weights_only=False)
            results.append((spec, res))
            continue
        if args.eval_only:
            raise FileNotFoundError(f"--eval-only specified but missing {save_pt}")

        if spec.source_concept is not None:
            stone, meta = load_niche_stepping_stone(args.checkpoint, spec.source_concept, rank=0)
            print(
                f"\n[{idx}/{len(active_specs)}] Starting Exaptation Burst: {spec.run_name} "
                f"({spec.source_concept} -> {spec.target_concept} | Gen {meta.get('generation')} "
                f"N={len(stone.nodes)} E={len(stone.enabled_connections())} D={stone.max_depth})",
                flush=True,
            )
        else:
            stone = None
            print(
                f"\n[{idx}/{len(active_specs)}] Starting Gen-0 From-Scratch Control: {spec.run_name} "
                f"(target={spec.target_concept})",
                flush=True,
            )

        cfg_kwargs: dict[str, Any] = dict(
            target_concept=spec.target_concept,
            source_concept=spec.source_concept or "from_scratch",
            pop_size=args.pop_size,
            num_parents=args.num_parents,
            elitism=args.elitism,
            generations=args.generations,
            render_size=args.render_size,
            color_mode=ckpt_cppn_cfg.color_mode,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            lambda_prag=3.0,
            lambda_epi=0.4,
            gamma_amb=50.0,
            brightness_reg_weight=0.15,
            min_brightness=0.08,
            min_contrast=0.05,
            snapshot_gens=snap_gens,
            cpu_bf16=True,
            device=str(device),
            seed=spec.seed,
        )
        if "activation_preset" in burst_cfg_fields:
            cfg_kwargs["activation_preset"] = ckpt_cppn_cfg.activation_preset
        if "radial_scale" in burst_cfg_fields:
            cfg_kwargs["radial_scale"] = float(ckpt_cppn_cfg.radial_scale)
        if "activations" in burst_cfg_fields:
            cfg_kwargs["activations"] = list(ckpt_cppn_cfg.activations)
        cfg = ExaptationBurstConfig(**cfg_kwargs)

        runner = ExaptationBurstRunner(
            config=cfg,
            encoder=encoder,
            critic=_critic(spec.target_concept),
        )

        def _log_cb(gen: int, rec: Any, _name: str = spec.run_name) -> None:
            if gen in log_gens:
                print(
                    f"  [{_name}] gen {gen + 1:3d}/{args.generations}: "
                    f"best_u={rec.best_u_detail_eot:+.4f} (raw_m={rec.best_raw_detail_margin:+.4f}) "
                    f"mean_u={rec.mean_u_detail_eot:+.4f} BALD={rec.mean_clade_bald:.4f} "
                    f"N={rec.best_nodes} E={rec.best_conns} D={rec.best_depth}",
                    flush=True,
                )

        res = runner.run(stepping_stone=stone, run_name=spec.run_name, progress_callback=_log_cb)
        torch.save(res, save_pt)
        fp_path.write_text(json.dumps({"config_fingerprint": burst_fp}, indent=2), encoding="utf-8")
        print(
            f"  -> Completed {spec.run_name} in {res.wall_time_s:.1f}s | "
            f"u_detail_eot: {res.before_snapshot.u_detail_eot:+.4f} -> {res.final_snapshot.u_detail_eot:+.4f} "
            f"(gain {res.u_detail_eot_gain:+.4f})",
            flush=True,
        )
        results.append((spec, res))

    # -----------------------------------------------------------------------
    # Kumar-Exact LayerizedCPPN UFR Audit (Before vs. After vs. From-Scratch)
    # -----------------------------------------------------------------------
    print("\n[Phase 11] Running Kumar-exact LayerizedCPPN UFR audit on Before / After / From-Scratch...", flush=True)
    if results:
        first_cfg = results[0][1].config
        audit_cppn_cfg = CPPNConfig(
            render_size=args.render_size,
            color_mode=str(getattr(first_cfg, "color_mode", ckpt_cppn_cfg.color_mode)),
            activation_preset=str(getattr(first_cfg, "activation_preset", ckpt_cppn_cfg.activation_preset)),
            radial_scale=float(getattr(first_cfg, "radial_scale", ckpt_cppn_cfg.radial_scale)),
            activations=list(getattr(first_cfg, "activations", ckpt_cppn_cfg.activations)),
        )
    else:
        audit_cppn_cfg = ckpt_cppn_cfg
    renderer = CPPNRenderer(audit_cppn_cfg, device=device)
    dinov2_encoder = encoder.dinov2

    ufr_before_exapt = []
    ufr_after_exapt = []
    ufr_after_scratch = []
    per_run_summary: dict[str, Any] = {}

    for spec, res in results:
        g_before = _canonicalize_for_renderer(res.before_snapshot.genome)
        g_after = _canonicalize_for_renderer(res.final_snapshot.genome)

        audit_before = audit_genome_kumar_ufr(
            genome=g_before,
            renderer=renderer,
            dinov2_encoder=dinov2_encoder,
            render_size=args.render_size,
            num_sweeps=16,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            seed=spec.seed,
        )
        audit_after = audit_genome_kumar_ufr(
            genome=g_after,
            renderer=renderer,
            dinov2_encoder=dinov2_encoder,
            render_size=args.render_size,
            num_sweeps=16,
            sweep_steps=17,
            delta_max=1.5,
            jitter_views=1,
            jitter_max_shift_px=1.0,
            seed=spec.seed + 1000,
        )

        if res.is_from_scratch:
            ufr_after_scratch.append(audit_after)
        else:
            ufr_before_exapt.append(audit_before)
            ufr_after_exapt.append(audit_after)

        run_entry = res.to_summary_dict()
        run_entry["display_label"] = spec.display_label
        run_entry["ufr_before"] = audit_before.to_dict()
        run_entry["ufr_after"] = audit_after.to_dict()
        per_run_summary[spec.run_name] = run_entry
        print(
            f"  [UFR] {spec.run_name:22s} | "
            f"Before: N={audit_before.num_nodes:2d} E={audit_before.num_enabled_conns:3d} "
            f"D={audit_before.max_depth:2d} Nov={audit_before.num_novel_maps:2d} "
            f"Str={audit_before.col_sweep_active_straightness:.3f} Sym={audit_before.raw_active_hidden_sym_energy:.3f} | "
            f"After: N={audit_after.num_nodes:2d} E={audit_after.num_enabled_conns:3d} "
            f"D={audit_after.max_depth:2d} Nov={audit_after.num_novel_maps:2d} "
            f"Str={audit_after.col_sweep_active_straightness:.3f} Sym={audit_after.raw_active_hidden_sym_energy:.3f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Render 512x512 Progression Poster
    # -----------------------------------------------------------------------
    poster_path = out_dir / "exaptation_before_after_512.png"
    refined_dir = out_dir / "refined_512"
    print(f"\n[Phase 11] Rendering 512x512 progression poster -> {poster_path}...", flush=True)
    render_progression_poster(
        results=results,
        renderer=renderer,
        save_path=poster_path,
        refined_dir=refined_dir,
        tile_size=args.tile_size,
        milestone_gens=snap_gens,
    )

    # -----------------------------------------------------------------------
    # Render Top-2 256x256 2x2 Animated Weight-Articulation GIFs
    # -----------------------------------------------------------------------
    exapt_results = [(s, r) for (s, r) in results if not r.is_from_scratch]
    by_name = {s.run_name: (s, r) for (s, r) in results}
    if args.gif_runs is not None:
        gif_picks = [by_name[name] for name in args.gif_runs]
    else:
        gif_picks = sorted(
            exapt_results,
            key=lambda sr: sr[1].final_snapshot.u_detail_eot,
            reverse=True,
        )[:2]

    gif_records: list[dict[str, Any]] = []
    for gif_idx, (g_spec, g_res) in enumerate(gif_picks, start=1):
        gif_path = out_dir / f"refined_{gif_idx}_articulation.gif"
        print(f"[Phase 11] Rendering 256x256 2x2 articulation GIF #{gif_idx} ({g_spec.run_name}) -> {gif_path}...", flush=True)
        _, top_w = render_weight_articulation_gif(
            genome=g_res.final_snapshot.genome,
            label=g_spec.display_label,
            u_detail_eot=g_res.final_snapshot.u_detail_eot,
            renderer=renderer,
            save_path=gif_path,
            tile_size=256,
            n_frames=32,
            delta_max=1.5,
            frame_duration_ms=90,
        )
        gif_records.append(
            {
                "gif_file": str(gif_path.name),
                "run_name": g_spec.run_name,
                "display_label": g_spec.display_label,
                "u_detail_eot": g_res.final_snapshot.u_detail_eot,
                "top_weights": top_w,
            }
        )

    # -----------------------------------------------------------------------
    # Save summary.json
    # -----------------------------------------------------------------------
    total_wall_s = time.perf_counter() - t_start_all
    exapt_before_u = [r.before_snapshot.u_detail_eot for _, r in exapt_results]
    exapt_after_u = [r.final_snapshot.u_detail_eot for _, r in exapt_results]
    scratch_results = [(s, r) for (s, r) in results if r.is_from_scratch]
    scratch_after_u = [r.final_snapshot.u_detail_eot for _, r in scratch_results]

    summary = {
        "checkpoint": str(args.checkpoint),
        "total_wall_time_s": float(total_wall_s),
        "generations": int(args.generations),
        "pop_size": int(args.pop_size),
        "num_parents": int(args.num_parents),
        "elitism": int(args.elitism),
        "render_size": int(args.render_size),
        "aggregate": {
            "exaptation_before_mean_u_detail_eot": float(np.mean(exapt_before_u)),
            "exaptation_after_mean_u_detail_eot": float(np.mean(exapt_after_u)),
            "exaptation_mean_u_detail_gain": float(np.mean(np.array(exapt_after_u) - np.array(exapt_before_u))),
            "from_scratch_after_mean_u_detail_eot": float(np.mean(scratch_after_u)) if scratch_after_u else 0.0,
            "ufr_before_exaptation": summarize_ufr_audits(ufr_before_exapt),
            "ufr_after_exaptation": summarize_ufr_audits(ufr_after_exapt),
            "ufr_after_from_scratch": summarize_ufr_audits(ufr_after_scratch),
        },
        "matched_comparisons": {
            label: _matched_comparison(per_run_summary, exapted, scratch)
            for label, exapted, scratch in (
                ("skull", "skull_exapted", "from_scratch_skull"),
                ("butterfly", "butterfly", "from_scratch_butterfly"),
            )
        },
        "gifs": gif_records,
        "runs": per_run_summary,
        "skipped_specs": skipped_specs,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Phase 11] Saved full summary -> {summary_path} (total wall time {total_wall_s:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

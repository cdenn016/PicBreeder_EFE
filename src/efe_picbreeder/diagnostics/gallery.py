"""High-resolution CPPN gallery rendering, phylogenetic tree visualization, and evolution timelapse.

Because CPPNs are continuous coordinate networks ``f(x, y, d, b) -> (c1, c2, c3)``,
any evolved genome can be rendered post-hoc at arbitrary spatial resolution (e.g., 512x512).

This module provides:
- ``WinnerArchiveCollector``: lightweight ``on_generation_end`` hook that records every
  generation's selected winner genomes and telemetry for full phylogenetic reconstruction.
- ``load_run_genomes``: loads winner genomes from ``winner_archive.pt`` (or falls back to
  ``checkpoints/gen_*.pt`` + ``lineage.json`` for any standard EFE-Picbreeder run).
- ``render_genomes_highres``: memory-safe batched rendering via ``CPPNRenderer``.
- ``trace_best_phylogenetic_chain``: extracts the richest Gen 0 -> final-gen ancestry chain.
- ``render_stepping_stones_poster``: crisp 512x512 stepping-stone poster with arrows & metadata.
- ``render_phylogeny_tree``: ``networkx`` branching phylogeny with collision-free embedded thumbnails.
- ``render_evolution_timelapse``: animated 256x256 GIF of the top winner per generation.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage, TextArea, VPacker
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import CPPNRenderer, Genome


# ---------------------------------------------------------------------------
# Data structures & collection
# ---------------------------------------------------------------------------


@dataclass
class GenomeRecord:
    """Evolved CPPN genome paired with its generation and selection metadata."""

    genome: Genome
    gen: int
    genome_id: int
    parent_ids: tuple[int, ...]
    species_id: int
    bald_score: float
    epistemic: float
    aleatoric: float
    num_nodes: int
    num_conns: int
    is_top_winner: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "gen": self.gen,
            "genome_id": self.genome_id,
            "parent_ids": list(self.parent_ids),
            "species_id": self.species_id,
            "bald_score": self.bald_score,
            "epistemic": self.epistemic,
            "aleatoric": self.aleatoric,
            "num_nodes": self.num_nodes,
            "num_conns": self.num_conns,
            "is_top_winner": self.is_top_winner,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenomeRecord:
        genome = Genome.from_dict(data["genome"])
        return cls(
            genome=genome,
            gen=int(data["gen"]),
            genome_id=int(data["genome_id"]),
            parent_ids=tuple(int(p) for p in data.get("parent_ids", ())),
            species_id=int(data.get("species_id", -1)),
            bald_score=float(data.get("bald_score", 0.0)),
            epistemic=float(data.get("epistemic", 0.0)),
            aleatoric=float(data.get("aleatoric", 0.0)),
            num_nodes=int(data.get("num_nodes", genome.num_nodes)),
            num_conns=int(data.get("num_conns", genome.num_enabled_conns)),
            is_top_winner=bool(data.get("is_top_winner", False)),
        )


class WinnerArchiveCollector:
    """``on_generation_end`` callback that archives every generation's selected winner genomes."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def __call__(
        self,
        *,
        gen: int,
        population: list[Genome],
        winner_idx: list[int],
        scores: Any,
        images: torch.Tensor,
        record: dict[str, Any],
    ) -> None:
        del images, record
        bald_t = scores.score.detach().float().cpu()
        epi_t = scores.epistemic.detach().float().cpu()
        alea_t = scores.aleatoric.detach().float().cpu()

        top_idx = max(winner_idx, key=lambda idx: float(bald_t[idx].item())) if winner_idx else -1
        for i in winner_idx:
            g = population[i]
            rec = GenomeRecord(
                genome=g.clone(),
                gen=int(gen),
                genome_id=int(g.genome_id),
                parent_ids=tuple(int(p) for p in g.parent_ids),
                species_id=int(g.species_id),
                bald_score=float(bald_t[i].item()),
                epistemic=float(epi_t[i].item()),
                aleatoric=float(alea_t[i].item()),
                num_nodes=g.num_nodes,
                num_conns=g.num_enabled_conns,
                is_top_winner=(i == top_idx),
            )
            self.records.append(rec.to_dict())

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"version": 1, "records": self.records}, out)
        return out

    def to_genome_records(self) -> list[GenomeRecord]:
        return [GenomeRecord.from_dict(r) for r in self.records]


# ---------------------------------------------------------------------------
# Loading helpers (winner_archive.pt OR checkpoints + lineage.json)
# ---------------------------------------------------------------------------


def _cppn_config_from_dict(cfg_dict: dict[str, Any]) -> CPPNConfig:
    cppn_raw = cfg_dict.get("cppn", {}) if isinstance(cfg_dict, dict) else {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    filtered = {k: v for k, v in cppn_raw.items() if k in valid}
    return CPPNConfig(**filtered)


def load_run_genomes(run_dir: str | Path) -> tuple[CPPNConfig, list[GenomeRecord], dict[str, Any]]:
    """Load CPPNConfig, archived winner GenomeRecords, and config dict from a run directory.

    Prefers ``winner_archive.pt`` (full per-generation winner genomes). If absent, falls back
    to loading ``checkpoints/gen_*.pt`` combined with ``lineage.json``.
    """
    run_path = Path(run_dir)
    cfg_path = run_path / "config.json"
    cfg_dict: dict[str, Any] = {}
    if cfg_path.exists():
        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    cppn_cfg = _cppn_config_from_dict(cfg_dict)

    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    archive_path = run_path / "winner_archive.pt"
    if archive_path.exists():
        payload = safe_load_checkpoint(archive_path, deserialize_genomes=False)
        raw_records = payload.get("records", payload) if isinstance(payload, dict) else payload
        records = [GenomeRecord.from_dict(r) for r in raw_records]
        return cppn_cfg, records, cfg_dict

    # Fallback: recover genomes from checkpoints/gen_*.pt + lineage.json
    lineage_by_id: dict[int, dict[str, Any]] = {}
    lineage_path = run_path / "lineage.json"
    if lineage_path.exists():
        for entry in json.loads(lineage_path.read_text(encoding="utf-8")):
            lineage_by_id[int(entry["genome_id"])] = entry

    ckpt_dir = run_path / "checkpoints"

    def _ckpt_gen_key(p: Path) -> tuple[int, str]:
        stem = p.stem
        digits = stem.split("_")[-1]
        return (int(digits) if digits.isdigit() else -1, stem)

    ckpt_files = sorted(ckpt_dir.glob("gen_*.pt"), key=_ckpt_gen_key) if ckpt_dir.exists() else []
    records = []
    seen_ids: set[int] = set()
    for ckpt_file in ckpt_files:
        ckpt = safe_load_checkpoint(ckpt_file)
        saved_gen = int(ckpt.get("generation", 0))
        is_reproduced = bool(ckpt.get("is_reproduced", False))
        gen = saved_gen + 1 if is_reproduced else saved_gen
        last_scores = ckpt.get("last_scores") if not is_reproduced else None
        if not cfg_dict and "config" in ckpt:
            cfg_dict = ckpt["config"]
            cppn_cfg = _cppn_config_from_dict(cfg_dict)
        pop: list[Genome] = ckpt.get("population", [])
        gen_records: list[GenomeRecord] = []
        for idx, g in enumerate(pop):
            gid = int(g.genome_id)
            if gid in seen_ids:
                continue
            seen_ids.add(gid)
            meta = lineage_by_id.get(gid, {})
            fallback_score = (
                float(last_scores[idx])
                if isinstance(last_scores, (list, tuple)) and idx < len(last_scores)
                else 0.0
            )
            gen_records.append(
                GenomeRecord(
                    genome=g,
                    gen=int(meta.get("gen", gen)),
                    genome_id=gid,
                    parent_ids=tuple(int(p) for p in g.parent_ids),
                    species_id=int(meta.get("species_id", g.species_id)),
                    bald_score=float(meta.get("bald_score", fallback_score)),
                    epistemic=float(meta.get("epistemic", 0.0)),
                    aleatoric=float(meta.get("aleatoric", 0.0)),
                    num_nodes=g.num_nodes,
                    num_conns=g.num_enabled_conns,
                    is_top_winner=False,
                )
            )
        if gen_records:
            best_r = max(gen_records, key=lambda r: r.bald_score)
            best_r.is_top_winner = True
            records.extend(gen_records)

    return cppn_cfg, records, cfg_dict


# ---------------------------------------------------------------------------
# High-resolution CPPN rendering
# ---------------------------------------------------------------------------


@torch.no_grad()
def render_genomes_highres(
    genomes: Sequence[Genome],
    cppn_cfg: CPPNConfig,
    render_size: int = 512,
    device: torch.device | str = "cpu",
    batch_size: int = 4,
) -> torch.Tensor:
    """Render a sequence of CPPN genomes at arbitrary resolution via ``CPPNRenderer``.

    Returns:
        Float32 tensor of shape ``(N, 3, render_size, render_size)`` in ``[0, 1]`` on CPU.
    """
    if not genomes:
        raise ValueError("genomes must be non-empty.")

    dev = torch.device(device)
    renderer = CPPNRenderer(cppn_cfg, device=dev)
    chunks: list[torch.Tensor] = []
    step = max(1, int(batch_size))
    for start in range(0, len(genomes), step):
        batch = list(genomes[start : start + step])
        imgs = renderer.render_batch(batch, render_size=render_size)
        chunks.append(imgs.detach().cpu().clamp(0.0, 1.0))
    return torch.cat(chunks, dim=0)


def tensor_to_hwc(img: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` float tensor in ``[0, 1]`` to ``(H, W, 3)`` float32 array."""
    return img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy().astype(np.float32)


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    """Convert ``(3, H, W)`` float tensor in ``[0, 1]`` to an 8-bit RGB ``PIL.Image``."""
    arr = np.clip(np.round(tensor_to_hwc(img) * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# Phylogenetic chain tracing
# ---------------------------------------------------------------------------


def trace_best_phylogenetic_chain(
    records: Sequence[GenomeRecord],
    num_stones: int = 10,
) -> tuple[list[GenomeRecord], list[GenomeRecord]]:
    """Trace the richest Gen 0 -> final-gen phylogenetic chain and subsample stepping stones.

    Returns:
        ``(sampled_stones, full_chain)`` where ``full_chain`` is ordered from earliest ancestor
        to final descendant, and ``sampled_stones`` contains ``num_stones`` milestone stepping
        stones evenly spanning the full chain (always including root and final descendant).
    """
    if not records:
        return [], []

    by_id: dict[int, GenomeRecord] = {}
    for rec in records:
        if rec.genome_id not in by_id or rec.bald_score > by_id[rec.genome_id].bald_score:
            by_id[rec.genome_id] = rec

    # Iterative longest-ancestry-chain DP over the DAG (parent_id -> child_id)
    # B3: Processes nodes in ascending generation order with O(N) backpointers (no RecursionError).
    chain_len: dict[int, int] = {}
    best_parent: dict[int, int | None] = {}
    root_of: dict[int, int] = {}
    ordered_gids = sorted(by_id.keys(), key=lambda g: (by_id[g].gen, g))
    for gid in ordered_gids:
        rec = by_id[gid]
        best_pid: int | None = None
        best_key: tuple[int, float] = (-1, -1e9)
        for pid in rec.parent_ids:
            if pid in chain_len and by_id[pid].gen < rec.gen:
                key = (chain_len[pid], by_id[pid].bald_score + 0.02 * by_id[pid].num_nodes)
                if key > best_key:
                    best_key = key
                    best_pid = pid
        if best_pid is None:
            chain_len[gid] = 1
            best_parent[gid] = None
            root_of[gid] = gid
        else:
            chain_len[gid] = chain_len[best_pid] + 1
            best_parent[gid] = best_pid
            root_of[gid] = root_of[best_pid]

    def _best_chain_to(gid: int) -> list[int]:
        path: list[int] = []
        cur: int | None = gid
        while cur is not None:
            path.append(cur)
            cur = best_parent.get(cur)
        path.reverse()
        return path

    max_gen = max(r.gen for r in by_id.values())
    # Evaluate all late-generation candidates (prefer final generation, fall back to near-final)
    candidates = [r for r in by_id.values() if r.gen >= max_gen - 2]
    if not candidates:
        candidates = list(by_id.values())

    best_cand_id: int | None = None
    best_score: tuple[int, int, float] = (-1, -1, -1e9)
    for cand in candidates:
        root = by_id[root_of[cand.genome_id]]
        span = cand.gen - root.gen
        # Prefer chains that reach Gen 0 & final gen, with strong structural growth & BALD
        reaches_both = int(root.gen == 0 and cand.gen == max_gen)
        complexity_gain = (cand.num_nodes - root.num_nodes) + 0.25 * (cand.num_conns - root.num_conns)
        quality = complexity_gain + 12.0 * cand.bald_score + 0.05 * chain_len[cand.genome_id]
        score = (reaches_both, span, quality)
        if score > best_score:
            best_score = score
            best_cand_id = cand.genome_id
    best_chain_ids: list[int] = _best_chain_to(best_cand_id) if best_cand_id is not None else []

    full_chain = [by_id[gid] for gid in best_chain_ids]
    if len(full_chain) <= num_stones:
        return full_chain, full_chain

    # Subsample to num_stones evenly spaced in generation, nudging within +/-3 gens toward
    # structural jumps or high BALD stepping stones
    start_gen = full_chain[0].gen
    end_gen = full_chain[-1].gen
    chosen_indices: list[int] = [0]

    for k in range(1, num_stones - 1):
        target_gen = start_gen + k * (end_gen - start_gen) / float(num_stones - 1)
        prev_idx = chosen_indices[-1]
        remaining_slots = (num_stones - 1) - k
        max_allowed_idx = len(full_chain) - 1 - remaining_slots

        # Find closest index to target_gen
        valid_range = range(prev_idx + 1, max_allowed_idx + 1)
        closest_idx = min(valid_range, key=lambda idx: abs(full_chain[idx].gen - target_gen))

        # Look in a small window around closest_idx for a crisp structural jump or high BALD
        lo = max(prev_idx + 1, closest_idx - 3)
        hi = min(max_allowed_idx, closest_idx + 3)
        best_idx = closest_idx
        best_val = -1e9
        for idx in range(lo, hi + 1):
            curr = full_chain[idx]
            prev = full_chain[idx - 1]
            node_jump = max(0, curr.num_nodes - prev.num_nodes)
            conn_jump = max(0, curr.num_conns - prev.num_conns)
            dist_pen = 0.05 * abs(curr.gen - target_gen)
            val = curr.bald_score + 0.35 * node_jump + 0.10 * conn_jump - dist_pen
            if val > best_val:
                best_val = val
                best_idx = idx
        chosen_indices.append(best_idx)

    chosen_indices.append(len(full_chain) - 1)
    sampled = [full_chain[i] for i in chosen_indices]
    return sampled, full_chain


# ---------------------------------------------------------------------------
# Artifact 1: High-Res Stepping-Stone Poster (512x512 panels)
# ---------------------------------------------------------------------------


def render_stepping_stones_poster(
    chain_records: Sequence[GenomeRecord],
    cppn_cfg: CPPNConfig,
    save_path: str | Path,
    render_size: int = 512,
    device: torch.device | str = "cpu",
    title: str | None = None,
    subtitle: str | None = None,
) -> Path:
    """Render a publication-grade high-resolution (512x512) stepping-stone poster."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(chain_records)
    if n == 0:
        raise ValueError("chain_records must be non-empty.")

    images = render_genomes_highres(
        [r.genome for r in chain_records],
        cppn_cfg=cppn_cfg,
        render_size=render_size,
        device=device,
        batch_size=4,
    )

    rows = 2 if n > 6 else 1
    cols = math.ceil(n / rows)

    bg_color = "#0D1117"
    panel_border = "#30363D"
    accent_color = "#58A6FF"
    text_primary = "#F0F6FC"
    text_muted = "#8B949E"

    # Size each panel at ~2.65 in * 200 dpi = 530 px so 512x512 renders pixel-crisp
    fig_w = cols * 2.95 + 0.8
    fig_h = rows * 3.45 + 1.35
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200, facecolor=bg_color)

    gs = gridspec.GridSpec(
        rows,
        cols,
        figure=fig,
        left=0.035,
        right=0.965,
        top=0.84,
        bottom=0.07,
        wspace=0.22,
        hspace=0.34,
    )

    axes_grid: list[list[Any]] = []
    for r in range(rows):
        row_axes = []
        for c in range(cols):
            idx = r * cols + c
            ax = fig.add_subplot(gs[r, c], facecolor=bg_color)
            row_axes.append(ax)
            if idx < n:
                rec = chain_records[idx]
                ax.imshow(tensor_to_hwc(images[idx]), interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor(accent_color if idx in (0, n - 1) else panel_border)
                    spine.set_linewidth(1.8 if idx in (0, n - 1) else 1.0)

                role = "  (Root)" if idx == 0 else ("  (Final)" if idx == n - 1 else "")
                ax.set_title(
                    f"Gen {rec.gen}{role}",
                    color=accent_color if idx in (0, n - 1) else text_primary,
                    fontsize=11.5,
                    fontweight="bold",
                    pad=7,
                )
                ax.text(
                    0.5,
                    -0.065,
                    f"N={rec.num_nodes}  |  E={rec.num_conns}  |  BALD={rec.bald_score:.3f}",
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    color=text_muted,
                    fontsize=9.2,
                    family="monospace",
                )
            else:
                ax.axis("off")
        axes_grid.append(row_axes)

    # Draw clean directional progression arrows between consecutive panels in each row
    fig.canvas.draw()
    for r in range(rows):
        for c in range(cols - 1):
            idx_next = r * cols + (c + 1)
            if idx_next >= n:
                continue
            b0 = axes_grid[r][c].get_position()
            b1 = axes_grid[r][c + 1].get_position()
            x_mid = 0.5 * (b0.x1 + b1.x0)
            y_mid = 0.5 * (b0.y0 + b0.y1)
            fig.text(
                x_mid,
                y_mid,
                "→",
                ha="center",
                va="center",
                color=accent_color,
                fontsize=16,
                fontweight="bold",
            )

    if rows == 2 and n > cols:
        b_end = axes_grid[0][cols - 1].get_position()
        b_next = axes_grid[1][0].get_position()
        y_gap = 0.5 * (b_end.y0 + b_next.y1) - 0.012
        fig.text(
            0.5,
            y_gap,
            "──  phylogenetic lineage continues  ↓  ──",
            ha="center",
            va="center",
            color="#484F58",
            fontsize=8.5,
            style="italic",
        )

    g0 = chain_records[0].gen
    g1 = chain_records[-1].gen
    main_title = (
        title
        if title is not None
        else f"EFE-Picbreeder: High-Resolution ({render_size}×{render_size}) Phylogenetic Stepping Stones (Gen {g0} → Gen {g1})"
    )
    sub_text = (
        subtitle
        if subtitle is not None
        else (
            f"True ancestral lineage ({len(chain_records)} milestones)  ·  "
            f"Complexity: N={chain_records[0].num_nodes}→{chain_records[-1].num_nodes} nodes, "
            f"E={chain_records[0].num_conns}→{chain_records[-1].num_conns} edges"
        )
    )
    fig.text(0.5, 0.945, main_title, ha="center", va="center", color=text_primary, fontsize=15.5, fontweight="bold")
    fig.text(0.5, 0.902, sub_text, ha="center", va="center", color=text_muted, fontsize=10.5)

    fig.savefig(save_path, dpi=200, facecolor=bg_color)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Artifact 2: Picbreeder Phylogenetic Tree with Embedded Thumbnails
# ---------------------------------------------------------------------------


def _compute_tree_y_layout(
    records_by_id: dict[int, GenomeRecord],
) -> tuple[nx.DiGraph, nx.DiGraph, dict[int, tuple[float, float]]]:
    """Build full DAG + primary-parent spanning forest and compute clean dendrogram y-positions."""
    full_dag = nx.DiGraph()
    tree = nx.DiGraph()

    for gid, rec in records_by_id.items():
        full_dag.add_node(gid, gen=rec.gen, bald=rec.bald_score, nodes=rec.num_nodes)
        tree.add_node(gid, gen=rec.gen, bald=rec.bald_score, nodes=rec.num_nodes)

    for gid, rec in records_by_id.items():
        valid_parents = [p for p in rec.parent_ids if p in records_by_id and records_by_id[p].gen < rec.gen]
        for pid in valid_parents:
            full_dag.add_edge(pid, gid)
        if valid_parents:
            # Primary parent defines clean non-crossing tree backbone
            tree.add_edge(valid_parents[0], gid)

    # Sort roots by subtree size (largest clades near center/well-distributed)
    # B3: Iterative post-order traversal (no RecursionError at depth > 1000).
    roots = [n for n in tree.nodes if tree.in_degree(n) == 0]
    subtree_size: dict[int, int] = {}

    for r in roots:
        stack: list[tuple[int, bool]] = [(r, False)]
        while stack:
            u, expanded = stack.pop()
            if expanded:
                children = list(tree.successors(u))
                if not children:
                    subtree_size[u] = 1
                else:
                    subtree_size[u] = max(1, sum(subtree_size[c] for c in children))
            else:
                stack.append((u, True))
                for c in tree.successors(u):
                    stack.append((c, False))

    # Order roots so large surviving clades are centered and smaller ones alternate around them
    roots.sort(key=lambda r: (-subtree_size[r], records_by_id[r].gen, r))

    def _alternate_order(items: list[int]) -> list[int]:
        """Place largest item in center and alternate remaining items above/below."""
        if len(items) <= 2:
            return items
        left: list[int] = []
        right: list[int] = []
        for i, item in enumerate(items[1:]):
            if i % 2 == 0:
                left.append(item)
            else:
                right.append(item)
        return list(reversed(left)) + [items[0]] + right

    ordered_roots = _alternate_order(roots)

    y_pos: dict[int, float] = {}
    leaf_cursor = 0.0

    # B3: Iterative post-order y-coordinate assignment preserving exact left-to-right leaf order.
    for r in ordered_roots:
        stack_y: list[tuple[int, list[int] | None]] = [(r, None)]
        while stack_y:
            u, balanced_children = stack_y.pop()
            if balanced_children is not None:
                child_ys = [y_pos[c] for c in balanced_children]
                y_pos[u] = 0.5 * (min(child_ys) + max(child_ys))
            else:
                children = sorted(
                    tree.successors(u),
                    key=lambda c: (-subtree_size[c], records_by_id[c].species_id, c),
                )
                if not children:
                    y_pos[u] = leaf_cursor
                    leaf_cursor += 1.0
                else:
                    balanced = _alternate_order(children)
                    stack_y.append((u, balanced))
                    for c in reversed(balanced):
                        stack_y.append((c, None))

    min_y = min(y_pos.values(), default=0.0)
    max_y = max(y_pos.values(), default=1.0)
    span_y = max(max_y - min_y, 1.0)
    # Map tree vertically into [0.28, 0.72] so top and bottom thumbnail rails have generous room
    pos = {
        gid: (float(records_by_id[gid].gen), 0.28 + 0.44 * float((y_pos[gid] - min_y) / span_y))
        for gid in tree.nodes
    }
    return full_dag, tree, pos


def render_phylogeny_tree(
    records: Sequence[GenomeRecord],
    cppn_cfg: CPPNConfig,
    save_path: str | Path,
    hero_chain_ids: Sequence[int] | None = None,
    thumb_size: int = 128,
    max_thumbs: int = 16,
    device: torch.device | str = "cpu",
    subtitle: str | None = None,
) -> Path:
    """Render a ``networkx`` Picbreeder phylogenetic tree with embedded image thumbnails.

    Places the balanced branching phylogeny in the central band and embeds rendered CPPN
    thumbnails along spacious upper and lower rails connected via crisp leader lines to
    their exact branching/milestone nodes — guaranteeing zero overlap.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise ValueError("records must be non-empty.")

    by_id: dict[int, GenomeRecord] = {}
    for rec in records:
        if rec.genome_id not in by_id or rec.bald_score > by_id[rec.genome_id].bald_score:
            by_id[rec.genome_id] = rec

    full_dag, tree, pos = _compute_tree_y_layout(by_id)
    max_gen = max(r.gen for r in by_id.values())
    gen_span = max(float(max_gen), 1.0)

    hero_set = set(hero_chain_ids) if hero_chain_ids else set()
    out_deg = dict(tree.out_degree())

    # Select up to `max_thumbs` (default 16: 8 top rail + 8 bottom rail) diverse key nodes
    # evenly spanning generations 0..max_gen: hero milestones, branching forks, and top clades.
    n_target = max(4, min(max_thumbs, 16))
    n_top = n_target // 2
    n_bot = n_target - n_top

    # Divide generation range into bins and pick the best node per bin
    # Top rail: major branching forks & high-BALD side-clade winners
    # Bottom rail: hero stepping-stone lineage milestones (Gen 0 -> Gen 199)
    hero_ordered = [gid for gid in (hero_chain_ids or []) if gid in by_id and gid in pos]

    def _pick_spaced_from_pool(
        pool: list[int],
        count: int,
        exclude: set[int],
        prefer_hero: bool = False,
    ) -> list[int]:
        if count <= 0 or not pool:
            return []
        chosen: list[int] = []
        used = set(exclude)
        for k in range(count):
            target_g = k * max_gen / float(max(count - 1, 1))
            window = max(6.0, 0.55 * max_gen / float(max(count, 1)))
            cands = [g for g in pool if g not in used and abs(by_id[g].gen - target_g) <= window]
            if not cands:
                cands = [g for g in pool if g not in used]
            if not cands:
                break

            def _score(gid: int) -> float:
                r = by_id[gid]
                dist_pen = 0.04 * abs(r.gen - target_g)
                branch_bonus = 0.25 * min(out_deg.get(gid, 0), 4)
                hero_bonus = 0.5 if (prefer_hero and gid in hero_set) else 0.0
                return r.bald_score + branch_bonus + hero_bonus - dist_pen

            best = max(cands, key=_score)
            chosen.append(best)
            used.add(best)
        chosen.sort(key=lambda g: by_id[g].gen)
        return chosen

    # Bottom rail: milestones along the hero lineage (always anchored at Gen 0 and Gen max_gen)
    bot_gids = _pick_spaced_from_pool(
        hero_ordered if hero_ordered else list(by_id.keys()),
        n_bot,
        exclude=set(),
        prefer_hero=True,
    )
    # Top rail: major branching forks & diverse non-hero side-clade winners
    non_hero_branch_pool = [
        gid
        for gid in by_id
        if gid not in set(bot_gids) and (out_deg.get(gid, 0) >= 2 or by_id[gid].is_top_winner)
    ]
    if len(non_hero_branch_pool) < n_top:
        non_hero_branch_pool = [gid for gid in by_id if gid not in set(bot_gids)]
    top_gids = _pick_spaced_from_pool(
        non_hero_branch_pool,
        n_top,
        exclude=set(bot_gids),
        prefer_hero=False,
    )

    selected_gids = top_gids + bot_gids
    thumb_imgs = render_genomes_highres(
        [by_id[gid].genome for gid in selected_gids],
        cppn_cfg=cppn_cfg,
        render_size=thumb_size,
        device=device,
        batch_size=8,
    )

    # Plot figure
    bg_color = "#0D1117"
    ax_bg = "#11161F"
    text_primary = "#F0F6FC"
    text_muted = "#8B949E"
    tick_color = "#C9D1D9"
    hero_color = "#FFA657"

    fig, ax = plt.subplots(figsize=(20.0, 11.5), dpi=180, facecolor=bg_color)
    ax.set_facecolor(ax_bg)

    # 1. Faint secondary crossover edges
    tree_edges = set(tree.edges())
    cross_edges = [e for e in full_dag.edges() if e not in tree_edges]
    if cross_edges:
        nx.draw_networkx_edges(
            full_dag,
            pos,
            edgelist=cross_edges,
            ax=ax,
            edge_color="#30363D",
            alpha=0.14,
            width=0.45,
            arrows=False,
        )

    # 2. Primary phylogenetic tree edges
    nx.draw_networkx_edges(
        tree,
        pos,
        ax=ax,
        edge_color="#58A6FF",
        alpha=0.34,
        width=0.95,
        arrows=False,
    )

    # 3. Highlight hero stepping-stone chain backbone
    if hero_chain_ids and len(hero_chain_ids) >= 2:
        hero_edges = [
            (hero_chain_ids[i], hero_chain_ids[i + 1])
            for i in range(len(hero_chain_ids) - 1)
            if hero_chain_ids[i] in pos and hero_chain_ids[i + 1] in pos
        ]
        if hero_edges:
            nx.draw_networkx_edges(
                full_dag,
                pos,
                edgelist=hero_edges,
                ax=ax,
                edge_color=hero_color,
                alpha=0.95,
                width=2.6,
                arrows=False,
            )

    # 4. All winner nodes colored by BALD score
    all_nodes = list(tree.nodes())
    bald_vals = np.array([by_id[n].bald_score for n in all_nodes], dtype=np.float32)
    vmin = float(np.percentile(bald_vals, 5)) if len(bald_vals) > 1 else 0.0
    vmax = float(np.percentile(bald_vals, 98)) if len(bald_vals) > 1 else 1.0
    if vmax <= vmin:
        vmax = vmin + 1e-3
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = matplotlib.colormaps["plasma"]

    xs = [pos[n][0] for n in all_nodes]
    ys = [pos[n][1] for n in all_nodes]
    sc = ax.scatter(
        xs,
        ys,
        c=bald_vals,
        cmap=cmap,
        norm=norm,
        s=15,
        alpha=0.78,
        linewidths=0.0,
        zorder=3,
    )

    # 5. Embed thumbnails along evenly spaced top & bottom rails with crisp leader lines
    top_xs = np.linspace(0.03 * gen_span, 0.97 * gen_span, max(len(top_gids), 1))
    bot_xs = np.linspace(0.03 * gen_span, 0.97 * gen_span, max(len(bot_gids), 1))

    rail_placements: list[tuple[int, int, float, float]] = []
    for i, gid in enumerate(top_gids):
        rail_placements.append((i, gid, float(top_xs[i]), 0.91))
    for i, gid in enumerate(bot_gids):
        rail_placements.append((len(top_gids) + i, gid, float(bot_xs[i]), 0.09))

    for img_idx, gid, box_x, box_y in rail_placements:
        rec = by_id[gid]
        gx, gy = pos[gid]
        img_arr = tensor_to_hwc(thumb_imgs[img_idx])
        is_hero = gid in hero_set
        border_col = hero_color if is_hero else mcolors.to_hex(cmap(norm(rec.bald_score)))

        # Highlight anchor dot on the actual phylogenetic node
        ax.scatter(
            [gx],
            [gy],
            s=65,
            c=[border_col],
            edgecolors="#FFFFFF",
            linewidths=1.2,
            zorder=8,
        )

        img_box = OffsetImage(img_arr, zoom=0.62, interpolation="bilinear")
        caption = TextArea(
            f"g{rec.gen} · N={rec.num_nodes} · I={rec.bald_score:.2f}",
            textprops={
                "color": hero_color if is_hero else text_primary,
                "fontsize": 8.0,
                "fontweight": "bold" if is_hero else "normal",
                "family": "monospace",
            },
        )
        packed = VPacker(children=[img_box, caption], align="center", pad=1.5, sep=2.5)
        ab = AnnotationBbox(
            packed,
            xy=(gx, gy),
            xybox=(box_x, box_y),
            xycoords="data",
            boxcoords="data",
            frameon=True,
            pad=0.22,
            bboxprops={
                "facecolor": "#161B22",
                "edgecolor": border_col,
                "linewidth": 2.0 if is_hero else 1.4,
                "boxstyle": "round,pad=0.22,rounding_size=0.08",
            },
            arrowprops={
                "arrowstyle": "-",
                "color": border_col,
                "lw": 1.25 if is_hero else 1.0,
                "alpha": 0.78,
                "ls": "-" if is_hero else "--",
            },
            zorder=10 + img_idx,
        )
        ax.add_artist(ab)

    # Subtle rail section labels on the left margin
    pad_x = max(12.0, 0.065 * gen_span)
    ax.set_xlim(-pad_x, max_gen + pad_x)
    ax.set_ylim(-0.04, 1.04)

    # Explicit crisp generation ticks
    tick_step = 25 if max_gen >= 100 else max(5, max_gen // 5)
    xticks = list(range(0, max_gen, tick_step))
    if not xticks or xticks[-1] != max_gen:
        xticks.append(max_gen)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks], color=tick_color, fontsize=10.5)

    ax.set_xlabel("Generation", color=text_primary, fontsize=12.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Phylogenetic Clades (Balanced Branch Order)", color=text_primary, fontsize=12.0, fontweight="bold", labelpad=8)
    ax.tick_params(axis="x", which="both", bottom=True, top=False, labelbottom=True, colors=tick_color, labelsize=10.5)
    ax.set_yticks([])
    ax.grid(axis="x", color="#21262D", linestyle="--", linewidth=0.8, alpha=0.85)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363D")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.022, pad=0.015)
    cbar.set_label("Observer BALD Score (Epistemic Information Gain)", color=text_primary, fontsize=10.5)
    cbar.ax.yaxis.set_tick_params(color=tick_color, labelcolor=tick_color)
    cbar.outline.set_edgecolor("#30363D")

    main_title = f"EFE-Picbreeder: Phylogenetic Branching Tree ({len(all_nodes)} Selected Winners, Gen 0 → Gen {max_gen})"
    sub_text = (
        subtitle
        if subtitle is not None
        else (
            f"Top rail: {len(top_gids)} branching-clade winners  ·  "
            f"Bottom rail (orange): {len(bot_gids)} traced hero lineage milestones"
        )
    )
    fig.text(0.49, 0.955, main_title, ha="center", va="center", color=text_primary, fontsize=15.5, fontweight="bold")
    fig.text(0.49, 0.918, sub_text, ha="center", va="center", color=text_muted, fontsize=10.5)

    plt.subplots_adjust(left=0.045, right=0.91, top=0.88, bottom=0.085)
    fig.savefig(save_path, dpi=180, facecolor=bg_color)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Artifact 3: Evolution Timelapse GIF (256x256 top winner per generation)
# ---------------------------------------------------------------------------


def _load_font(size: int = 13) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_name in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_evolution_timelapse(
    records: Sequence[GenomeRecord],
    cppn_cfg: CPPNConfig,
    save_path: str | Path,
    frame_size: int = 256,
    fps: int = 10,
    device: torch.device | str = "cpu",
) -> Path:
    """Render an animated GIF of the top BALD winner per generation at ``frame_size x frame_size``."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not records:
        raise ValueError("records must be non-empty.")

    # Pick the single top winner per generation
    by_gen: dict[int, GenomeRecord] = {}
    for rec in records:
        prev = by_gen.get(rec.gen)
        if prev is None:
            by_gen[rec.gen] = rec
        elif rec.is_top_winner and not prev.is_top_winner:
            by_gen[rec.gen] = rec
        elif rec.is_top_winner == prev.is_top_winner and rec.bald_score > prev.bald_score:
            by_gen[rec.gen] = rec

    ordered = [by_gen[g] for g in sorted(by_gen.keys())]
    max_gen = ordered[-1].gen
    imgs = render_genomes_highres(
        [r.genome for r in ordered],
        cppn_cfg=cppn_cfg,
        render_size=frame_size,
        device=device,
        batch_size=16,
    )

    hud_h = 36
    font = _load_font(size=12)
    frames: list[Image.Image] = []
    n_frames = len(ordered)

    for idx, rec in enumerate(ordered):
        art = tensor_to_pil(imgs[idx])
        canvas = Image.new("RGB", (frame_size, frame_size + hud_h), color=(15, 19, 26))
        canvas.paste(art, (0, 0))
        draw = ImageDraw.Draw(canvas)

        # Subtle separator line
        draw.line([(0, frame_size), (frame_size, frame_size)], fill=(48, 54, 61), width=1)

        label = f"Gen {rec.gen:03d}/{max_gen:03d} | I={rec.bald_score:.3f} | N={rec.num_nodes} E={rec.num_conns}"
        draw.text((8, frame_size + 9), label, fill=(230, 237, 243), font=font)

        # Bottom progress bar
        prog = (idx + 1) / float(max(n_frames, 1))
        bar_w = int(round(prog * frame_size))
        draw.rectangle([(0, frame_size + hud_h - 4), (frame_size, frame_size + hud_h)], fill=(33, 38, 45))
        draw.rectangle([(0, frame_size + hud_h - 4), (bar_w, frame_size + hud_h)], fill=(88, 166, 255))

        frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    frame_ms = max(20, int(round(1000.0 / max(fps, 1))))
    durations = [frame_ms] * len(frames)
    if durations:
        durations[-1] = 1500  # Pause 1.5s on final generation

    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return save_path

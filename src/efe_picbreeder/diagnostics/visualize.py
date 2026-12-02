"""Visualization utilities: generation grids, summary dashboards, and lineage trees.

Uses the non-interactive Matplotlib ``Agg`` backend so plots render cleanly on
headless servers and Windows terminals without GUI popups.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch


def _to_hwc_numpy(img: torch.Tensor) -> np.ndarray:
    """Convert ``(3, H, W)`` tensor in ``[0, 1]`` to ``(H, W, 3)`` float32 array."""
    arr = img.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return arr.astype(np.float32)


def save_generation_grid(
    winner_images: torch.Tensor,
    winner_meta: Sequence[dict[str, Any]],
    sample_images: torch.Tensor | None,
    save_path: str | Path,
    generation: int,
) -> Path:
    """Render top-M selected winners (annotated) and optional random population sample.

    Args:
        winner_images: ``(M, 3, H, W)`` float tensor in ``[0, 1]``.
        winner_meta: Length-``M`` list of dicts with keys ``bald``, ``epistemic``,
            ``num_nodes``, ``num_conns``.
        sample_images: Optional ``(S, 3, H, W)`` tensor of random non-winner samples.
        save_path: Output PNG path.
        generation: Generation index for title.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    m = int(winner_images.shape[0])
    s = int(sample_images.shape[0]) if sample_images is not None else 0
    cols = max(m, s, 1)
    rows = 2 if s > 0 else 1

    fig, axes = plt.subplots(rows, cols, figsize=(2.1 * cols, 2.35 * rows), dpi=130)
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[None, :]
    elif cols == 1:
        axes = axes[:, None]

    for c in range(cols):
        ax = axes[0, c]
        ax.axis("off")
        if c < m:
            ax.imshow(_to_hwc_numpy(winner_images[c]))
            meta = winner_meta[c] if c < len(winner_meta) else {}
            bald = float(meta.get("bald", 0.0))
            epi = float(meta.get("epistemic", 0.0))
            nn = int(meta.get("num_nodes", 0))
            nc = int(meta.get("num_conns", 0))
            ax.set_title(f"I={bald:.3f} | e={epi:.3f}\nN={nn} E={nc}", fontsize=7.5)

    if rows == 2 and sample_images is not None:
        for c in range(cols):
            ax = axes[1, c]
            ax.axis("off")
            if c < s:
                ax.imshow(_to_hwc_numpy(sample_images[c]))
                if c == 0:
                    ax.set_title("Random sample", fontsize=7.5)

    fig.suptitle(f"Generation {generation} — Top-{m} BALD Winners (top) & Sample (bottom)", fontsize=10)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_summary_dashboard(metrics: Sequence[dict[str, Any]], save_path: str | Path) -> Path:
    """Render 4-panel training dashboard from per-generation ``metrics.jsonl`` records."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not metrics:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No metrics recorded", ha="center", va="center")
        fig.savefig(save_path)
        plt.close(fig)
        return save_path

    gens = [m.get("gen", i) for i, m in enumerate(metrics)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=140)

    # Panel 1: CPPN Complexity
    ax = axes[0, 0]
    ax.plot(gens, [m.get("mean_nodes", 0.0) for m in metrics], label="Mean Nodes")
    ax.plot(gens, [m.get("max_nodes", 0.0) for m in metrics], label="Max Nodes", linestyle="--")
    ax.plot(gens, [m.get("mean_conns", 0.0) for m in metrics], label="Mean Conns")
    ax.set_title("CPPN Structural Complexification")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Count")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: BALD / Epistemic / Aleatoric
    ax = axes[0, 1]
    ax.plot(gens, [m.get("bald_mean", 0.0) for m in metrics], label="BALD Mean")
    ax.plot(gens, [m.get("bald_max", 0.0) for m in metrics], label="BALD Max", linestyle="--")
    ax.plot(gens, [m.get("epistemic_mean", 0.0) for m in metrics], label="Epistemic Mean")
    ax.plot(gens, [m.get("aleatoric_mean", 0.0) for m in metrics], label="Aleatoric Mean")
    ax.set_title("Epistemic vs. Aleatoric Trajectories")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Embedding Coverage & Effective Rank
    ax = axes[1, 0]
    ax.plot(gens, [m.get("effective_rank", 1.0) for m in metrics], label="Effective Rank", color="tab:purple")
    ax.set_title("Embedding-Space Coverage")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Effective Rank", color="tab:purple")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(gens, [m.get("koleo_entropy", 0.0) for m in metrics], label="KoLeo Entropy", color="tab:green", linestyle="--")
    ax2.set_ylabel("KoLeo Entropy", color="tab:green")

    # Panel 4: Revisit Rate & Effective Parent Count
    ax = axes[1, 1]
    ax.plot(gens, [m.get("revisit_rate", 0.0) for m in metrics], label="Revisit Rate (>20 gen, cos>0.95)", color="tab:red")
    ax.set_title("Limit-Cycle Revisit Rate & Selection Diversity")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Revisit Rate", color="tab:red")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax3 = ax.twinx()
    ax3.plot(gens, [m.get("n_eff", 0.0) for m in metrics], label="N_eff (parents)", color="tab:blue", linestyle="--")
    ax3.set_ylabel("Effective Parents N_eff", color="tab:blue")

    fig.suptitle("EFE-Picbreeder Run Diagnostics", fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path


def save_lineage_tree(
    lineage: Sequence[dict[str, Any]],
    save_path: str | Path,
    max_nodes: int = 400,
) -> Path:
    """Plot phylogenetic branching tree of selected winners using ``networkx``."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    records = list(lineage[:max_nodes])
    if not records:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No lineage recorded", ha="center", va="center")
        fig.savefig(save_path)
        plt.close(fig)
        return save_path

    g = nx.DiGraph()
    by_gen: dict[int, list[Any]] = {}
    for rec in records:
        gid = rec["genome_id"]
        gen = int(rec.get("gen", 0))
        g.add_node(gid, gen=gen, bald=float(rec.get("bald_score", 0.0)))
        by_gen.setdefault(gen, []).append(gid)

    for rec in records:
        gid = rec["genome_id"]
        for pid in rec.get("parent_ids", []):
            if pid in g:
                g.add_edge(pid, gid)

    pos: dict[Any, tuple[float, float]] = {}
    for gen, gids in sorted(by_gen.items()):
        count = len(gids)
        for idx, gid in enumerate(gids):
            y = idx - 0.5 * (count - 1)
            pos[gid] = (float(gen), float(y))

    colors = [g.nodes[n].get("bald", 0.0) for n in g.nodes]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=140)
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.35, arrows=False, width=0.8)
    nodes = nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_size=35,
        node_color=colors,
        cmap="viridis",
    )
    plt.colorbar(nodes, ax=ax, label="BALD Score")
    ax.set_title("Selected Winner Phylogenetic Lineage")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Clade Spread")
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    return save_path

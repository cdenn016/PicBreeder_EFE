"""Redraw Paper 1 figures from completed run outputs, without rerunning any search.

Three figures are rewritten in the folder of their experiment, which ``--output-dir`` names:

* ``ablation``: the Table 1 trajectory figure, ``<output-dir>/figures/ablation_curves.png``,
  from the run folders under ``<output-dir>/runs`` and the seeds, generations and regimes
  recorded in ``<output-dir>/summary.json``.
* ``semantic-gallery``: the three-regime peak-archive gallery,
  ``<output-dir>/three_regimes_gallery.png``, from the cached per-seed records and genomes
  under ``<output-dir>/per_seed``.
* ``selector-curves``: the seven selectors with elite copies barred,
  ``<output-dir>/figures/selector_curves_clonebarred_10seed.png``, from the winner archives of
  ``run_knn_clone_control.py`` and its ``analysis.json`` (about a minute on four threads).

Nine figures are drawn at print size, on white, from the stored results under ``outputs/paper1``.
They go to ``outputs/paper1/manuscript_figures`` unless ``--output-dir`` names another folder:

* ``three-regimes``: one archive peak per seed under novelty only, novelty with broad objectness and a fixed goal.
* ``ablation-gallery``: the eight best niche leaders of the three ablation arms on seed 42.
* ``ablation-curves``: trajectories and circuit measures of the three ablation arms.
* ``cascading-gallery``: the eight genomes with the highest detail utility, flat branching and cascading, seed 42.
* ``burst-ancestry``: bursts against final niche leaders, paired comparisons, counts and trajectories.
* ``long-run-gallery``: the sixteen best niche leaders of the 2,000-generation run.
* ``burst-progression``: isolated bursts at generations 0, 40, 80 and 120.
* ``picbreeder-basis-gallery``: the twelve best niche leaders on the Picbreeder-exact basis.
* ``hero-lineage``: ten ancestors of the seed-42 hero genome.
* ``older-figures``: all nine.

Only the PNG is written; ``summary.json``, ``summary.csv`` and every other output are left as they
are. The galleries evaluate the saved CPPN genomes once on the CPU, and no encoder is loaded.

Usage::

    python scripts/replot_paper1_figures.py ablation --output-dir outputs/paper1/ablations_10seed
    python scripts/replot_paper1_figures.py semantic-gallery --output-dir outputs/paper1/semantic_emergence_10seed
    python scripts/replot_paper1_figures.py selector-curves --output-dir outputs/paper1/knn_clone_control_10seed
    python scripts/replot_paper1_figures.py cascading-gallery
    python scripts/replot_paper1_figures.py older-figures
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

if TYPE_CHECKING:
    import numpy as np
    import torch
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.text import Text

    from efe_picbreeder.config import CPPNConfig
    from efe_picbreeder.cppn import Genome

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

PAPER1 = REPO_ROOT / "outputs" / "paper1"
MANUSCRIPT_FIGURES = PAPER1 / "manuscript_figures"
TEXT_WIDTH = 6.94  # inches; the text width of the manuscript, so that point sizes are those on paper

INK, MUTED, GRID, HAIRLINE = "#191919", "#666666", "#e4e4e4", "#b5b5b5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

HOUSE_STYLE: dict[str, Any] = {"font.size": 8, "axes.titlesize": 8.6, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "axes.edgecolor": "#666666", "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7.2, "legend.frameon": False, "savefig.dpi": 300}


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else REPO_ROOT / path


def replot_ablation(output_dir: Path) -> Path:
    """Redraw ``figures/ablation_curves.png`` of a completed ``run_ablations.py`` output folder."""
    import run_ablations

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in summary["budget"]["seeds"]]
    generations = int(summary["budget"]["generations"])
    regimes = list(summary["aggregated"].keys())
    curves, evals, active = run_ablations.load_ablation_runs_for_plot(
        output_dir / "runs", regimes=regimes, seeds=seeds, generations=generations
    )
    save_path = output_dir / "figures" / "ablation_curves.png"
    return run_ablations.save_ablation_curves(
        per_regime_curves=curves,
        per_regime_eval=evals,
        save_path=save_path,
        seeds=seeds,
        generations=generations,
        active_regimes=active,
    )


def load_semantic_runs(output_dir: Path) -> tuple[dict[str, Any], dict[int, dict[str, dict]], dict[int, dict[str, dict]]]:
    """Config, per-seed records and per-seed genomes of a completed multi-seed ``run_semantic_emergence.py`` folder."""
    import run_semantic_emergence as rse
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    config = summary["config"]
    seeds = [int(s) for s in config["seeds"]]
    per_seed_records: dict[int, dict[str, dict]] = {s: {} for s in seeds}
    per_seed_genomes: dict[int, dict[str, dict]] = {s: {} for s in seeds}
    cache_dir = output_dir / "per_seed"
    for seed in seeds:
        for regime in rse.REGIME_ORDER:
            json_path = cache_dir / f"seed_{seed}_{regime}.json"
            pt_path = cache_dir / f"seed_{seed}_{regime}_genomes.pt"
            if not json_path.exists() or not pt_path.exists():
                raise FileNotFoundError(f"missing cached result for seed {seed}, regime {regime} in {cache_dir}")
            per_seed_records[seed][regime] = json.loads(json_path.read_text(encoding="utf-8"))
            per_seed_genomes[seed][regime] = rse._deserialize_saved_genomes(
                safe_load_checkpoint(pt_path, map_location="cpu")
            )
    return config, per_seed_records, per_seed_genomes


def replot_semantic_gallery(output_dir: Path) -> Path:
    """Redraw ``three_regimes_gallery.png`` of a completed multi-seed ``run_semantic_emergence.py`` folder."""
    import torch

    import run_semantic_emergence as rse

    config, per_seed_records, per_seed_genomes = load_semantic_runs(output_dir)
    save_path = output_dir / "three_regimes_gallery.png"
    with torch.no_grad():
        rse.save_multiseed_three_regimes_gallery(
            per_seed_records=per_seed_records,
            per_seed_genomes=per_seed_genomes,
            seeds=list(per_seed_records),
            device=torch.device("cpu"),
            save_path=save_path,
            render_size=int(config.get("gallery_render_size", 384)),
            generations=int(config["generations"]),
        )
    return save_path


# arm, label, color; the order is fixed so that a selector keeps its color
SELECTOR_ARMS: tuple[tuple[str, str, str], ...] = (
    ("rff_blr_clones_barred", "RFF-BLR (ours)", "#257de0"),
    ("knn_k15_clones_barred", "nearest neighbor", "#f47230"),
    ("exact_gp_clones_barred", "exact GP", "#00b894"),
    ("knn_k15_jitter_clones_barred", "nearest neighbor + penalty", "#f2a600"),
    ("rnd_replay_clones_barred", "RND + replay", "#ee7fac"),
    ("rnd_no_replay_clones_barred", "RND, no replay", "#008a17"),
    ("pixel_surprisal_clones_barred", "pixel surprisal", "#6a4ce2"),
)


def archive_trajectory(embeddings: "torch.Tensor", gens: list[int], checkpoints: list[int]) -> dict[str, list[float]]:
    r"""Spacing, effective rank and cumulative late returns of one winner archive ``(N, d)`` over time.

    Spacing at generation $t$ is $\exp\big(\frac{1}{S}\sum_i \log(\min_{j\ne i}\|z_i-z_j\| + 10^{-6})\big)$ over the
    winners chosen up to $t$ (at most 2,048 of them, as in the table), and a late return is a winner whose cosine
    similarity to a winner at least ten generations older exceeds 0.95.
    """
    import torch
    import torch.nn.functional as F

    from analyze_knn_clone_control import _nn_dist
    from efe_picbreeder.diagnostics import effective_rank

    gens_t = torch.tensor(gens)
    z = F.normalize(embeddings.double(), p=2, dim=-1, eps=1e-12)  # (N, d)
    z32 = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
    old = gens_t.unsqueeze(0) <= (gens_t.unsqueeze(1) - 10)  # [i, j]: j is at least ten generations older
    late = ((z32 @ z32.T > 0.95) & old).any(dim=1) & (gens_t >= 10)
    out: dict[str, list[float]] = {"spacing": [], "rank": [], "late": []}
    for t in checkpoints:
        n = int((gens_t <= t).sum())
        idx = torch.linspace(0, n - 1, steps=2048).long() if n > 2048 else torch.arange(n)
        out["spacing"].append(float(torch.log(_nn_dist(z[:n].index_select(0, idx)) + 1e-6).mean()))
        out["rank"].append(float(effective_rank(embeddings[:n])))
        out["late"].append(float(late[:n].sum()))
    return out


def replot_selector_curves(output_dir: Path) -> Path:
    """Draw archive spacing, rank and late returns over time, and final shift sensitivity, with copies barred."""
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyze_knn_clone_control import SEEDS, STORED_ARMS, _load_archive

    analysis = json.loads((output_dir / "analysis.json").read_text(encoding="utf-8"))
    generations = int(analysis["generations"])
    checkpoints = [4] + list(range(9, generations, 10))
    stored_runs = REPO_ROOT / "outputs" / "paper1" / "ablations_10seed" / "runs"

    def curves(folder: Path, name: str) -> dict[str, list[list[float]]]:
        runs = [archive_trajectory(*_load_archive(folder / f"{name}_seed{seed}", generations), checkpoints) for seed in SEEDS]
        return {key: [run[key] for run in runs] for key in runs[0]}

    data = {arm: curves(output_dir / "runs", arm) for arm, _, _ in SELECTOR_ARMS}
    eligible = {
        "rff_blr_clones_barred": curves(stored_runs, STORED_ARMS["rff_blr_stored"]),
        "knn_k15_clones_barred": curves(output_dir / "runs", "knn_k15_clones_eligible"),
    }
    for arm, _, _ in SELECTOR_ARMS:  # the last checkpoint must be the value printed in the table
        for seed, series in zip(SEEDS, data[arm]["spacing"]):
            stored = float(analysis["per_run"][arm][str(seed)]["koleo_raw"])
            if abs(series[-1] - stored) > 1e-6:
                raise ValueError(f"{arm} seed {seed}: spacing {series[-1]} differs from the stored {stored}")

    def mean(rows: list[list[float]]) -> list[float]:
        return [sum(col) / len(col) for col in zip(*rows)]

    plt.rcParams.update(HOUSE_STYLE)
    fig = plt.figure(figsize=(7.3, 5.4))
    boxes = (((0.075, 0.55, 0.40, 0.32), (0.575, 0.55, 0.40, 0.32)), ((0.075, 0.08, 0.36, 0.32), (0.695, 0.08, 0.28, 0.32)))
    axes = {(i, j): fig.add_axes(boxes[i][j]) for i in range(2) for j in range(2)}
    x = [t + 1 for t in checkpoints]
    for arm, label, color in SELECTOR_ARMS:
        lw = 2.2 if arm.startswith("rff") else 1.4
        axes[0, 0].plot(x, [math.exp(v) for v in mean(data[arm]["spacing"])], color=color, lw=lw, label=label)
        axes[0, 1].plot(x, mean(data[arm]["rank"]), color=color, lw=lw)
        axes[1, 0].plot(x, [sum(col) for col in zip(*data[arm]["late"])], color=color, lw=lw)
    for arm, rows in eligible.items():
        color = next(c for a, _, c in SELECTOR_ARMS if a == arm)
        axes[0, 0].plot(x, [math.exp(v) for v in mean(rows["spacing"])], color=color, lw=1.2, ls=(0, (3, 2)))
    axes[0, 0].plot([], [], color="#666666", lw=1.2, ls=(0, (3, 2)), label="same color, copies eligible")
    axes[0, 0].set_title("(a) Archive spacing")
    axes[0, 0].set_ylabel("nearest-neighbor distance")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_title("(b) Archive effective rank")
    axes[0, 1].set_ylabel("effective rank, DINOv2")
    axes[0, 1].set_ylim(bottom=0)
    axes[1, 0].set_title("(c) Late returns, total of ten seeds")
    axes[1, 0].set_ylabel("late winners that repeat an old one")
    axes[1, 0].set_yscale("symlog", linthresh=10)
    axes[1, 0].set_ylim(bottom=0)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("generation")
        ax.set_xlim(0, generations)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
        ax.set_axisbelow(True)
    ax = axes[1, 1]
    order = sorted(SELECTOR_ARMS, key=lambda a: sum(analysis["per_run"][a[0]][str(s)]["final_pop_shift_sens"] for s in SEEDS))
    for i, (arm, label, color) in enumerate(order):
        values = [1e3 * float(analysis["per_run"][arm][str(s)]["final_pop_shift_sens"]) for s in SEEDS]
        ax.scatter(values, [i + 0.05 * (k - 4.5) for k in range(len(values))], s=11, color=color, alpha=0.75, linewidths=0, zorder=3)
        ax.plot([sum(values) / len(values)] * 2, [i - 0.32, i + 0.32], color="#191919", lw=1.6, zorder=4)
    ax.set_yticks(range(len(order)), [label for _, label, _ in order])
    ax.set_xlim(left=0)
    ax.set_title("(d) Final shift sensitivity")
    ax.set_xlabel(r"spread over the two views ($\times 10^{-3}$)")
    ax.grid(axis="x", color="#e4e4e4", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4, handlelength=1.8)
    save_path = output_dir / "figures" / "selector_curves_clonebarred_10seed.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


# ---------------------------------------------------------------------------
# Manuscript figures drawn at print size
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tile:
    """One genome of a gallery: its picture, its label, the numbers under the label and the colors of its frames."""

    image: np.ndarray  # (H, W, 3), uint8
    label: str
    notes: tuple[str, ...] = ()
    frames: tuple[str, ...] = ()


def signed(value: float) -> str:
    """The value with its sign, ``+0.052``, and with a typographic minus sign where it is negative."""
    return f"{value:+.3f}".replace("-", "\N{MINUS SIGN}")


def save_rgb(fig: Figure, save_path: Path, dpi: float) -> Path:
    """Save as an RGB PNG: pdfTeX copies such a file, while it splits off and recompresses an alpha channel."""
    import matplotlib.pyplot as plt
    from PIL import Image

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(buffer) as image:
        image.convert("RGB").save(save_path, optimize=True, dpi=(dpi, dpi))
    return save_path


def render_pictures(genomes: Sequence[Genome], cppn_cfg: CPPNConfig, render_size: int, tile_px: int) -> list[np.ndarray]:
    """Evaluate stored genomes at ``render_size``, the size of the first version of a gallery, and reduce to ``tile_px``."""
    import numpy as np
    import torch
    from PIL import Image

    from efe_picbreeder.cppn import CPPNRenderer

    renderer = CPPNRenderer(cppn_cfg, device=torch.device("cpu"))
    pictures: list[np.ndarray] = []
    for genome in genomes:
        img = renderer.render_batch([genome], render_size=render_size)[0]  # (3, H, W) in [0, 1]
        pixels = np.round(img.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        picture = Image.fromarray(pixels)
        if render_size != tile_px:
            picture = picture.resize((tile_px, tile_px), Image.Resampling.LANCZOS)
        pictures.append(np.asarray(picture))
    return pictures


def draw_gallery(
    rows: Sequence[Sequence[Tile]],
    save_path: Path,
    gap: float = 0.045,
    row_names: Sequence[str] = (),
    column_names: Sequence[str] = (),
    column_groups: Sequence[tuple[str, int]] = (),
    corner: str = "",
    legend: Sequence[tuple[str, str]] = (),
) -> Path:
    """Draw rows of square tiles across the text width, one image pixel per file pixel.

    The resolution follows from the size of the tiles in pixels and has to reach 300 dpi. ``gap`` is in inches on
    paper, ``column_groups`` are headings with the number of columns that each spans, ``corner`` names the columns
    at the left, and ``legend`` explains the frame colors in a line under the tiles.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    tiles = [tile for row in rows for tile in row]
    n_cols = max(len(row) for row in rows)
    tile_px = tiles[0].image.shape[0]
    n_frames = max(len(tile.frames) for tile in tiles)
    rim = (1.2 * n_frames + 0.5 * (n_frames - 1)) / 72 if n_frames else 0.004  # inches that the frames need around a tile
    name_width = 0.68 if row_names else rim
    dpi = tile_px * n_cols / (TEXT_WIDTH - name_width - rim - (n_cols - 1) * gap)
    left, gap_px, rim_px = round(name_width * dpi), round(gap * dpi), math.ceil(rim * dpi)
    w_px = left + n_cols * tile_px + (n_cols - 1) * gap_px + rim_px
    dpi = w_px / TEXT_WIDTH  # after rounding to whole pixels
    if dpi < 300:
        raise ValueError(f"{save_path.name}: {tile_px}-pixel tiles give only {dpi:.0f} dpi")

    def px(inches: float) -> int:
        return round(inches * dpi)

    label_size = 7.0 if tile_px / dpi > 0.6 else 6.5  # ten tiles in a row leave less room
    line = 8.6 / 72
    pad = 0.035 + rim  # between a tile and the last line above it
    head = px(pad + line * (max(len(tile.notes) + bool(tile.label) for tile in tiles) - 1) + 0.095)
    group_height = px(0.2) if column_groups else 0
    top = group_height + (px(0.2 if corner else 0.16) if column_names else 0)
    row_gap = px(0.09 + rim)
    foot = px(rim + 0.24) if legend else px(rim + 0.01)
    h_px = top + len(rows) * (head + tile_px) + (len(rows) - 1) * row_gap + foot
    fig = plt.figure(figsize=((w_px + 0.01) / dpi, (h_px + 0.01) / dpi), dpi=dpi)

    def column(c: int) -> int:
        return left + c * (tile_px + gap_px)

    def text(x: float, y: float, content: str, size: float = 7.5, color: str = INK, **style: Any) -> Text:
        return fig.text(x / w_px, 1.0 - y / h_px, content, fontsize=size, color=color, **{"va": "baseline", **style})

    def frame(x: float, y: float, side: float, color: str, lw: float) -> None:
        fig.add_artist(Rectangle((x / w_px, 1.0 - (y + side) / h_px), side / w_px, side / h_px, fill=False, ec=color, lw=lw, joinstyle="miter"))

    def rule(x0: float, x1: float) -> None:
        fig.add_artist(Line2D([x0 / w_px, x1 / w_px], [1.0 - px(0.16) / h_px] * 2, color=MUTED, lw=0.6))

    c = 0
    for name, span in column_groups:
        x0, x1 = column(c), column(c + span - 1) + tile_px
        text((x0 + x1) / 2, px(0.105), name, ha="center")
        rule(x0, x1)
        c += span
    for c, name in enumerate(column_names):
        text(column(c) + tile_px / 2, group_height + px(0.105), name, ha="center")
    if corner:
        text(0, px(0.105), corner, ha="left")
        rule(0, w_px)
    y = top
    for r, row in enumerate(rows):
        y += head
        if row_names:
            text(0, y + tile_px / 2, row_names[r], ha="left", va="center", linespacing=1.25)
        for c, tile in enumerate(row):
            x = column(c)
            fig.figimage(tile.image, xo=x, yo=h_px - y - tile_px, origin="upper")
            if not tile.frames:
                frame(x, y, tile_px, HAIRLINE, 0.4)
            for k, color in enumerate(tile.frames):
                out = (0.6 + 1.7 * k) / 72 * dpi
                frame(x - out, y - out, tile_px + 2 * out, color, 1.2)
            for k, note in enumerate(reversed(tile.notes)):
                text(x + tile_px / 2, y - px(pad + k * line), note, size=6.5, color=MUTED, ha="center")
            text(x + tile_px / 2, y - px(pad + len(tile.notes) * line), tile.label, size=label_size, ha="center")
        y += tile_px + row_gap
    x = left
    for color, meaning in legend:
        side = px(0.085)
        frame(x, h_px - px(0.07) - side / 2, side, color, 1.2)
        handle = text(x + side + px(0.06), h_px - px(0.07), meaning, size=7, ha="left", va="center")
        x = handle.get_window_extent(fig.canvas.get_renderer()).x1 + px(0.3)
    return save_rgb(fig, save_path, dpi)


def draw_three_regimes(out_dir: Path) -> Path:
    """One archive peak per seed: highest objectness margin in the first two rows, most skull-like winner in the third."""
    from efe_picbreeder.config import CPPNConfig

    config, records, genomes = load_semantic_runs(PAPER1 / "semantic_emergence_10seed_f64")
    cppn_cfg = CPPNConfig(color_mode="hsv")
    size = int(config["gallery_render_size"])
    names = {"pure_epistemic": "novelty\nonly", "broad_semantic_efe": "novelty\nand broad\nobjectness", "fixed_goal_skull": "fixed goal:\nskull"}
    rows: list[list[Tile]] = []
    for regime in names:
        pictures = render_pictures([genomes[s][regime]["peak_archive"] for s in records], cppn_cfg, size, 256)
        peaks = [records[s][regime]["ufr_audit"]["peak_archive_winner"]["semantic"] for s in records]
        rows.append([Tile(img, peak["best_obj"], (signed(peak["objectness_margin"]),)) for img, peak in zip(pictures, peaks)])
    return draw_gallery(
        rows,
        out_dir / "three_regimes_10seed.png",
        gap=0.035,
        row_names=list(names.values()),
        column_names=[str(s) for s in records],
        corner="seed",
    )


def draw_ablation_gallery(out_dir: Path) -> Path:
    """The eight niche leaders with the highest two-view margins in each arm of the ablation, seed 42."""
    import run_phase10_ablation as rpa
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive

    names = {"control_a_no_bald": "without\nthe score", "control_b_no_eot": "one-view\nobjectness", "full_eot_efe": "full\nsystem"}
    rows: list[list[Tile]] = []
    for arm in names:
        run_dir = PAPER1 / "phase10_ablation_10seed" / arm / "seed_42"
        ckpt = safe_load_checkpoint(rpa._find_latest_checkpoint(run_dir), map_location="cpu")
        archive = MultiNicheBranchingArchive()
        archive.load_state_dict(ckpt["archive"])
        entries = [entry for bucket in archive.niches.values() for entry in bucket] + archive.frontier_pool
        by_id = {int(entry.genome.genome_id): entry.genome for entry in reversed(entries)}
        items = json.loads((run_dir / "uniform_eval.json").read_text(encoding="utf-8"))["top8_diverse_elites"]
        pictures = render_pictures([by_id[int(it["genome_id"])] for it in items], rpa._cppn_cfg_from_ckpt(ckpt), 256, 256)
        rows.append([Tile(img, it["uniform_concept_label"], (signed(it["uniform_eot_margin"]),)) for img, it in zip(pictures, items)])
    return draw_gallery(rows, out_dir / "ablation_gallery_seed42.png", row_names=list(names.values()))


def draw_cascading_gallery(out_dir: Path) -> Path:
    """The eight genomes with the highest detail utility on seed 42, flat branching above and cascading below."""
    import run_cascading_exaptation as rce
    from efe_picbreeder.config import CPPNConfig

    seed_dir = PAPER1 / "phase12_cascading_10seed" / "seed_42"
    evaluation = json.loads((seed_dir / "seed_summary.json").read_text(encoding="utf-8"))["uniform_eval"]
    names = {"flat_branching": "flat\nbranching", "cascading_efe": "cascading"}
    rows: list[list[Tile]] = []
    for arm in names:
        archive, _, _ = rce._load_archive_from_ckpt(max((seed_dir / arm / "checkpoints").glob("gen_*.pt")))
        items = evaluation[arm]["top8_by_detail"]
        genomes = [archive.niches[it["concept_label"]][0].genome for it in items]
        row = []
        for img, it in zip(render_pictures(genomes, CPPNConfig(color_mode="hsv"), 512, 256), items):
            frames = ((ORANGE,) if it["is_burst_refined"] else ()) + ((BLUE,) if it["cross_concept_sources"] else ())
            row.append(Tile(img, it["concept_label"], (signed(it["u_detail_eot"]),), frames))
        rows.append(row)
    return draw_gallery(
        rows,
        out_dir / "cascading_gallery_seed42.png",
        gap=0.1,
        row_names=list(names.values()),
        legend=((ORANGE, "refined in a burst"), (BLUE, "burst for another concept in its ancestry")),
    )


def draw_long_run_gallery(out_dir: Path) -> Path:
    """The sixteen concept niches with the highest margin after 2,000 generations, seed 42."""
    import run_phase10_ablation as rpa
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive

    ckpt = safe_load_checkpoint(rpa._find_latest_checkpoint(PAPER1 / "phase10_branching_vitb16_2000"), map_location="cpu")
    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])
    entries = archive.get_top_diverse_elites(max_items=16)
    pictures = render_pictures([entry.genome for entry in entries], rpa._cppn_cfg_from_ckpt(ckpt), 512, 288)
    tiles = [Tile(img, e.concept_label, (signed(e.eot_margin), f"generation {e.generation:,}")) for img, e in zip(pictures, entries)]
    return draw_gallery([tiles[:8], tiles[8:]], out_dir / "long_run_gallery.png", gap=0.05)


def draw_burst_progression(out_dir: Path) -> Path:
    """Best genome of each isolated burst, and of each search from generation 0, at generations 0, 40, 80 and 120."""
    import torch

    import run_exaptation_bursts as reb
    from efe_picbreeder.config import CPPNConfig

    folder = PAPER1 / "phase11_exaptation" / "bursts"
    columns: list[list[Tile]] = []
    names: list[str] = []
    n_bursts = 0
    for spec in reb.BURST_SPECS:
        path = folder / f"{spec.run_name}.pt"
        if not path.exists():  # the dragonfly stone is absent from the archive, so that burst was never run
            continue
        result = torch.load(path, map_location="cpu", weights_only=False)
        cfg = result.config
        cppn_cfg = CPPNConfig(color_mode=cfg.color_mode, activation_preset=cfg.activation_preset, radial_scale=float(cfg.radial_scale), activations=list(cfg.activations))
        snapshots = [result.snapshots[g] for g in sorted(result.snapshots)]
        pictures = render_pictures([snap.genome for snap in snapshots], cppn_cfg, 512, 288)
        columns.append([Tile(img, "", (signed(snap.u_detail_eot),)) for img, snap in zip(pictures, snapshots)])
        jump = spec.source_concept not in (None, spec.target_concept)
        names.append(f"{spec.source_concept} \N{RIGHTWARDS ARROW} {spec.target_concept}" if jump else spec.target_concept)
        n_bursts += spec.source_concept is not None  # the specs list the bursts first
    return draw_gallery(
        [list(row) for row in zip(*columns)],
        out_dir / "burst_progression.png",
        row_names=[f"generation\n{g}" for g in (0, 40, 80, 120)],  # the last snapshot, 119, closes 120 generations
        column_names=names,
        column_groups=(("bursts from a stepping stone", n_bursts), ("searches from generation 0", len(names) - n_bursts)),
    )


def draw_picbreeder_basis_gallery(out_dir: Path) -> Path:
    """The twelve niche leaders with the highest margin on the Picbreeder-exact basis at generation 300."""
    import run_phase10_ablation as rpa
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive

    ckpt = safe_load_checkpoint(rpa._find_latest_checkpoint(PAPER1 / "phase12_picbreeder_basis"), map_location="cpu")
    archive = MultiNicheBranchingArchive()
    archive.load_state_dict(ckpt["archive"])
    entries = archive.get_top_diverse_elites(max_items=12)
    pictures = render_pictures([entry.genome for entry in entries], rpa._cppn_cfg_from_ckpt(ckpt), 512, 352)
    tiles = [Tile(img, f"{e.concept_label}, {signed(e.eot_margin)}") for img, e in zip(pictures, entries)]
    return draw_gallery([tiles[:6], tiles[6:]], out_dir / "picbreeder_basis_gallery.png", gap=0.07)


def draw_hero_lineage(out_dir: Path) -> Path:
    """Ten ancestors of the seed-42 hero genome, from generation 0 to generation 199."""
    from efe_picbreeder.diagnostics.gallery import load_run_genomes, trace_best_phylogenetic_chain

    cppn_cfg, records, _ = load_run_genomes(PAPER1 / "hero_run")
    stones, _ = trace_best_phylogenetic_chain(records, num_stones=10)
    pictures = render_pictures([stone.genome for stone in stones], cppn_cfg, 512, 256)
    tiles = [Tile(img, f"gen. {stone.gen}") for img, stone in zip(pictures, stones)]
    return draw_gallery([tiles], out_dir / "hero_lineage.png", gap=0.06)


# arm, name, color; the full system keeps the color of our selector in the selector curves
ABLATION_ARMS: tuple[tuple[str, str, str], ...] = (
    ("full_eot_efe", "full system", BLUE),
    ("control_a_no_bald", "without the score", ORANGE),
    ("control_b_no_eot", "one-view objectness", AQUA),
)


def read_metric(run_dir: Path, *keys: str) -> list[np.ndarray]:
    """Columns ``keys`` of the ``metrics.jsonl`` of one run, one value per generation."""
    import numpy as np

    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [np.array([float(row[key]) for row in lines]) for key in keys]


def mean_band(ax: Axes, x: np.ndarray, rows: np.ndarray, color: str, high: float = float("inf"), **line: Any) -> None:
    """Plot the mean over seeds of ``rows`` (S, T) with a band of one sample SD, cut at zero and at ``high``."""
    import numpy as np

    mean, sd = rows.mean(axis=0), rows.std(axis=0, ddof=1)
    ax.fill_between(x, np.clip(mean - sd, 0.0, high), np.clip(mean + sd, 0.0, high), color=color, alpha=0.14, linewidth=0)
    ax.plot(x, mean, color=color, **{"lw": 1.5, **line})


def new_chart(height: float) -> tuple[Figure, Callable[..., Axes]]:
    """An empty figure of the text width in the house style, and a function that adds axes by inches from the top left."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", **HOUSE_STYLE})
    fig = plt.figure(figsize=(TEXT_WIDTH, height))

    def add_axes(x: float, y: float, w: float, h: float, grid: str = "y") -> Axes:
        ax = fig.add_axes((x / TEXT_WIDTH, 1.0 - (y + h) / height, w / TEXT_WIDTH, h / height))
        if grid:
            ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        return ax

    return fig, add_axes


def draw_ablation_curves(out_dir: Path) -> Path:
    """Concepts, archive rank and late revisits of the three ablation arms over time, and the measures of their circuits."""
    import numpy as np
    from matplotlib.lines import Line2D

    folder = PAPER1 / "phase10_ablation_10seed"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    gens = np.arange(int(summary["generations"]))
    fig, add_axes = new_chart(4.85)
    ax_n, ax_r = add_axes(0.52, 0.5, 2.75, 1.6), add_axes(4.08, 0.5, 2.75, 1.6)
    ax_l, ax_c = add_axes(0.52, 2.84, 2.75, 1.6), add_axes(4.58, 2.84, 2.25, 1.6, grid="x")
    late = gens >= 10  # a late revisit needs a winner at least ten generations older
    window = np.ones(9)
    weight = np.convolve(np.ones(late.sum()), window, mode="same")  # shorter windows at both ends
    for arm, _, color in ABLATION_ARMS:
        runs = [read_metric(folder / arm / f"seed_{seed}", "num_niches", "effective_rank", "clip_effective_rank", "revisit_rate") for seed in summary["seeds"]]
        concepts, dino, clip, revisit = (np.stack(rows) for rows in zip(*runs))  # each (S, T)
        lw = 2.0 if arm == "full_eot_efe" else 1.5
        mean_band(ax_n, gens + 1, concepts, color, lw=lw)
        mean_band(ax_r, gens + 1, dino, color, lw=lw)
        mean_band(ax_r, gens + 1, clip, color, lw=lw * 0.8, ls=(0, (3.5, 1.8)))
        smooth = np.stack([np.convolve(row[late], window, mode="same") / weight for row in revisit])
        mean_band(ax_l, gens[late] + 1, smooth, color, lw=lw)
    ax_n.set(title="(a) Concepts with a positive margin", ylabel="concepts (of 64)", ylim=(0, None))
    ax_r.set(title="(b) Archive effective rank", ylabel="effective rank", ylim=(0, None))
    ax_l.set(title="(c) Late revisit rate", ylabel="share of the winners", ylim=(0, None))
    for ax in (ax_n, ax_r, ax_l):
        ax.set(xlim=(0, len(gens)), xlabel="generation")
    ax_r.legend(
        handles=[Line2D([], [], color=MUTED, lw=1.5, label="DINOv2"), Line2D([], [], color=MUTED, lw=1.2, ls=(0, (3.5, 1.8)), label="CLIP")],
        loc="lower right", bbox_to_anchor=(1.0, 0.0), ncol=2, handlelength=2.0, columnspacing=1.2, borderaxespad=0.2,
    )
    ax_l.text(200, 0.36, "mean below 0.003 in the two\narms that keep the score", ha="right", va="top", fontsize=6.8, color=MUTED, linespacing=1.25, bbox={"fc": "white", "ec": "none", "pad": 1.0})

    measures = (
        ("ufr_novel_map_fraction", "novel maps\nper hidden unit", 1.0),
        ("ufr_col_sweep_sym_preservation", "symmetry kept\nalong sweeps", 1.0),
        ("ufr_col_sweep_active_straightness", "straightness\nof sweeps", 1.0),
        ("ufr_col_sweep_active_mid_jitter", "mid-sweep jitter\n(\N{MULTIPLICATION SIGN} 100)", 100.0),
    )
    for k, (arm, _, color) in enumerate(ABLATION_ARMS):
        metrics = summary["regimes"][arm]["metrics"]
        x = [scale * metrics[key]["mean"] for key, _, scale in measures]
        sd = [scale * metrics[key]["std_sample"] for key, _, scale in measures]
        ax_c.errorbar(x, np.arange(len(measures)) + 0.23 * (k - 1), xerr=sd, fmt="o", ms=4.2, color=color, elinewidth=1.2, capsize=0)
    ax_c.set_yticks(range(len(measures)), [label for _, label, _ in measures])
    ax_c.set(xlabel="mean and SD over seeds", xlim=(0, 1), ylim=(len(measures) - 0.5, -0.5))
    ax_c.set_title("(d) Circuits of the three best genomes", x=-0.22)
    ax_c.tick_params(axis="y", length=0)
    fig.legend(
        handles=[Line2D([], [], color=color, lw=2.2, label=name) for _, name, color in ABLATION_ARMS],
        loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), columnspacing=2.2, handlelength=1.8, borderaxespad=0.2, fontsize=8,
    )
    return save_rgb(fig, out_dir / "ablation_curves_10seed.png", 300)


def draw_burst_ancestry(out_dir: Path) -> Path:
    """Bursts against final niche leaders on seed 42, and flat branching against cascading over ten seeds."""
    import numpy as np
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MultipleLocator

    folder = PAPER1 / "phase12_cascading_10seed"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in summary["seeds"]]
    seed_42 = json.loads((folder / "seed_42" / "seed_summary.json").read_text(encoding="utf-8"))
    height = 6.42
    fig, add_axes = new_chart(height)
    pale, light = "#e6e6e6", "#9dc8f7"
    key = {"handlelength": 0.9, "handleheight": 0.9, "handletextpad": 0.5, "columnspacing": 1.6, "borderaxespad": 0.0}

    # (a) one row per burst of seed 42, one column per final niche leader in order of birth
    bursts = seed_42["burst_events"]
    leaders = sorted(seed_42["cascade_analysis"]["niche_lineage_map"].items(), key=lambda kv: (kv[1]["top_generation"], kv[0]))
    left, width = 1.18, 5.0
    ax = add_axes(left, 0.47, width, width / len(leaders) * len(bursts), grid="")
    ax.set(xlim=(0, len(leaders)), ylim=(len(bursts), 0))
    ax.set_title("(a) Bursts in the ancestry of the final niche leaders, seed 42", x=-left / width, pad=21)
    for i, burst in enumerate(bursts):
        blue = 0
        for j, (concept, leader) in enumerate(leaders):
            if burst["target_concept"] in leader["top_ancestry_burst_tags"]:
                color = ORANGE if concept == burst["target_concept"] else BLUE
                blue += color == BLUE
            elif leader["top_generation"] > burst["outer_gen"]:
                color = pale
            else:
                continue
            ax.add_patch(Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fc=color, lw=0))
        ax.text(len(leaders) + 1.0, i + 0.5, str(blue), ha="left", va="center", fontsize=7.2)
    for j, (_, leader) in enumerate(leaders):
        ax.text(j + 0.5, -0.15, str(leader["top_generation"]), rotation=90, ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.text(-0.35, -0.15, "born in generation", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    ax.text(len(leaders) + 1.0, -0.15, "other\nleaders", ha="left", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_yticks(np.arange(len(bursts)) + 0.5, [f"{b['target_concept']}, gen. {b['outer_gen']}" for b in bursts])
    ax.set_xticks(np.arange(len(leaders)) + 0.5, [concept for concept, _ in leaders], rotation=90, fontsize=6.5)
    ax.tick_params(length=0, pad=2)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.legend(
        handles=[Patch(color=ORANGE, label="burst for this concept"), Patch(color=BLUE, label="burst for another concept"), Patch(color=pale, label="earlier burst, not in the ancestry")],
        loc="upper left", bbox_to_anchor=(0.0, -0.78), ncol=3, **key,
    )

    # (b) one line per seed, blue where cascading ends higher
    pairs = (
        ("archive_max_u_detail_eot", "highest detail utility", 0.01),
        ("top8_by_detail_mean_u_detail_eot", "detail utility, best 8", 0.005),
        ("top16_by_detail_mean_u_detail_eot", "detail utility, best 16", 0.005),
        ("num_niches_2v_positive", "concepts, margin > 0", 5),
    )
    top = 2.7
    fig.text(0.0, 1.0 - (top - 0.34) / height, "(b) Flat branching against cascading, one line per seed", fontsize=8.6, fontweight="bold")
    for k, (metric, name, tick) in enumerate(pairs):
        ax = add_axes(0.42 + 1.77 * k, top, 1.17, 0.95)
        stats = summary["paired_stats"][metric]
        flat, cascading = stats["flat_branching"], stats["cascading_efe"]
        for a, b in zip(flat["values"], cascading["values"]):
            ax.plot([0, 1], [a, b], color=BLUE if b > a else "#9a9a9a", lw=1.0, marker="o", ms=2.6, zorder=3)
        ax.plot([-0.22, -0.06], [flat["mean"]] * 2, color=INK, lw=1.8, zorder=4)
        ax.plot([1.06, 1.22], [cascading["mean"]] * 2, color=INK, lw=1.8, zorder=4)
        ax.set_xticks([0, 1], ["flat", "cascading"])
        ax.set_xlim(-0.35, 1.35)
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.set_title(name, fontsize=7.6, fontweight="normal", pad=13)
        ties = f" ({stats['directional_ties']} ties)" if stats["directional_ties"] else ""
        ax.text(0.0, 1.045, f"{stats['win_str']}{ties}, p = {stats['sign_flip_p_value']:.2g}", transform=ax.transAxes, fontsize=6.8, color=MUTED)

    # (c) the same count as in (a) for every seed
    top, title_pad = 4.41, 17
    ax = add_axes(0.42, top, 2.25, 1.62, grid="x")
    accounts = [summary["per_seed"][str(s)]["cascade_accounting"] for s in seeds]
    later = np.array([a["final_top_non_b1_outer_cascades"] for a in accounts])
    descended = np.array([a["final_top_outer_cross_concept_cascades"] for a in accounts])
    total = np.array(summary["paired_stats"]["num_niches_2v_positive"]["cascading_efe"]["values"], dtype=int)
    y = np.arange(len(seeds))
    ax.barh(y, later, height=0.68, color=BLUE, label="a later burst")
    ax.barh(y, descended - later, left=later, height=0.68, color=light, label="the first burst only")
    ax.barh(y, total - descended, left=descended, height=0.68, color=pale, label="none")
    for i in y:
        ax.text(48.5, i, f"{descended[i]} of {total[i]}", va="center", fontsize=6.5, color=MUTED)
    ax.set_yticks(y, [str(s) for s in seeds])
    ax.set(xlim=(0, 47), ylim=(len(seeds) - 0.5, -0.5), xlabel="final niche leaders")
    ax.set_title("(c) Leaders with a burst for another concept", x=-0.42 / 2.25, pad=title_pad)
    ax.annotate("seed", (0, 1), (-3.5, 6.5), xycoords="axes fraction", textcoords="offset points", ha="right", fontsize=6.5, color=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, **{**key, "columnspacing": 1.1})

    # (d) number of concepts, and share of the population that descends from a burst, against evaluations
    ax_n, ax_s = add_axes(4.12, top, 2.68, 0.76), add_axes(4.12, top + 0.86, 2.68, 0.76)
    pop, budget = int(summary["protocol"]["pop_size"]), int(summary["per_seed"]["42"]["matched_eval_budget"]["cascading_efe_evals"])
    grid = np.linspace(pop, budget, 370)
    flat_concepts, concepts, shares = [], [], []
    for s in seeds:
        gen, flat_count = read_metric(folder / f"seed_{s}" / "flat_branching", "gen", "num_niches")
        evals, count, share = read_metric(folder / f"seed_{s}" / "cascading_efe", "total_evals", "num_niches", "pop_burst_descendant_frac")
        flat_concepts.append(np.interp(grid, (gen + 1) * pop, flat_count))
        concepts.append(np.interp(grid, evals, count))
        shares.append(np.interp(grid, evals, 100.0 * share))
    mean_band(ax_n, grid, np.stack(flat_concepts), MUTED, label="flat branching")
    mean_band(ax_n, grid, np.stack(concepts), BLUE, lw=2.0, label="cascading")
    mean_band(ax_s, grid, np.stack(shares), BLUE, high=100.0, lw=2.0)
    ax_n.set_title("(d) Concepts and descendants of bursts", x=-0.56 / 2.68, pad=title_pad)
    ax_n.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=1.6, columnspacing=1.6, borderaxespad=0.0)
    ax_n.set(ylabel="concepts", ylim=(0, 55), yticks=[0, 20, 40])
    ax_s.set(ylabel="burst in the\nancestry (%)", ylim=(0, 105), yticks=[0, 50, 100], xlabel="evaluations")
    for ax in (ax_n, ax_s):
        ax.set(xlim=(0, budget), xticks=[0, 5000, 10000, 15000])
    ax_n.tick_params(labelbottom=False)
    ax_s.xaxis.set_major_formatter("{x:,.0f}")
    return save_rgb(fig, out_dir / "burst_ancestry_10seed.png", 300)


MANUSCRIPT_DRAWERS: dict[str, Callable[[Path], Path]] = {
    "three-regimes": draw_three_regimes,
    "ablation-gallery": draw_ablation_gallery,
    "ablation-curves": draw_ablation_curves,
    "cascading-gallery": draw_cascading_gallery,
    "burst-ancestry": draw_burst_ancestry,
    "long-run-gallery": draw_long_run_gallery,
    "burst-progression": draw_burst_progression,
    "picbreeder-basis-gallery": draw_picbreeder_basis_gallery,
    "hero-lineage": draw_hero_lineage,
}


def main() -> None:
    in_place = {"ablation": replot_ablation, "semantic-gallery": replot_semantic_gallery, "selector-curves": replot_selector_curves}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure", choices=[*in_place, *MANUSCRIPT_DRAWERS, "older-figures"])
    parser.add_argument("--output-dir", help="the experiment folder for the first three figures, where it is required; the folder to write to for the others")
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()
    if args.figure in in_place and args.output_dir is None:
        parser.error(f"{args.figure} needs --output-dir, the completed output folder of the experiment")

    threads = max(1, args.num_threads)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, str(threads))
    import torch

    torch.set_num_threads(threads)
    if args.figure in in_place:
        paths = [in_place[args.figure](_resolve(args.output_dir))]
    else:
        out_dir = _resolve(args.output_dir) if args.output_dir else MANUSCRIPT_FIGURES
        names = list(MANUSCRIPT_DRAWERS) if args.figure == "older-figures" else [args.figure]
        paths = [MANUSCRIPT_DRAWERS[name](out_dir) for name in names]
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

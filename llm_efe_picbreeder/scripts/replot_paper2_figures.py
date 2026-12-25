"""Draw the figures of Paper 2 from stored results.

Reads the ten-seed Track 1 summary and the per-seed files of the Track 2A, Track 2B, scale-up and
corrected Track 3 runs. No experiment is rerun and no model is loaded. Unless an axis says otherwise,
each point is one seed and each short bar is the mean over the seeds shown, so the panels carry the
same numbers as the tables.

Usage::

    python llm_efe_picbreeder/scripts/replot_paper2_figures.py
    python llm_efe_picbreeder/scripts/replot_paper2_figures.py --only track2b track3 --output-dir <folder>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt

PKG_ROOT = Path(__file__).resolve().parent.parent
PAPER2 = PKG_ROOT / "outputs" / "paper2"

TEACHERS: tuple[tuple[str, str], ...] = (
    ("gemma3_1b_l17", "Gemma-3-1B"),
    ("gemma2_2b_l20_matryoshka", "Gemma-2-2B"),
    ("algo_mod_p17", "Torus"),
)
ARMS: tuple[tuple[str, str], ...] = (
    ("cascading_efe", "Cascading"),
    ("flat_efe", "Flat"),
    ("fixed_goal", "Fixed-Goal"),
)
ROUTERS: tuple[tuple[str, str], ...] = (
    ("efe_sparse_dag", "evolved,\nnovelty"),
    ("direct_neat_sparse", "evolved,\nobjective"),
    ("dense_ufr_plus_x", "dense\nport"),
    ("dense_sgd_twin", "dense\nSGD twin"),
    ("dense_lora_twin", "LoRA\ntwin"),
)

# Validated for all pairs on white: sparse evolved, SGD-trained, and a third class.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW, MAGENTA = "#f2a600", "#ee7fac"  # fourth and fifth series of the observer figure only
SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)
OBSERVERS: tuple[tuple[str, str, str], ...] = (
    ("full_frozen_batchbald", "frozen whitening", BLUE),
    ("raw_unwhitened_rff", "raw", ORANGE),
    ("online_whitened_rff", "online whitening", AQUA),
    ("whitened_asal_knn", "whitened k-NN", YELLOW),
    ("llm_as_judge", "rubric judge", MAGENTA),
)
SCORES: tuple[tuple[str, str], ...] = (
    ("full_curated_sae_eot", "curated, two wrappers"),
    ("no_eot_single_view", "curated, one wrapper"),
    ("no_bald_pragmatic_only", "no novelty term"),
    ("naive_zscore_sae", "corpus z-score"),
    ("naive_all_sae_lse", "LogSumExp, all features"),
    ("pure_epistemic", "novelty only"),
    ("fixed_single_concept", "single target concept"),
    ("random_madlibs_null", "random templates"),
)
GENERATORS: tuple[tuple[str, str], ...] = (
    ("madlibs_loose_ref", "templates,\nloose"),
    ("madlibs_tight_nll", "templates,\ntight"),
    ("llm_mut_flat_efe", "mutator,\nflat"),
    ("llm_mut_cascading_efe", "mutator,\ncascading"),
)
PROGRAMS: tuple[tuple[str, str], ...] = (
    ("cascading_ast_stitch", "Cascading"),
    ("flat_ast_branching", "Flat"),
    ("direct_goal_ast", "Direct-Goal"),
    ("random_ast_null", "Random null"),
)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 8.0,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "legend.frameon": False,
            "savefig.dpi": 300,
        }
    )


def _finite(values: Sequence[Any]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def _column(ax: plt.Axes, x: float, values: Sequence[Any], color: str, *, marker: str = "o", filled: bool = True, half: float = 0.30) -> float:
    """One category: every seed as a point (small horizontal spread) and the mean as a bar."""
    ys = _finite(values)
    n = len(ys)
    xs = [x + (0.0 if n < 2 else (i / (n - 1) - 0.5) * 1.15 * half) for i in range(n)]
    ax.scatter(xs, ys, s=11, marker=marker, facecolors=color if filled else "white", edgecolors=color, linewidths=0.8, alpha=0.75, zorder=3)
    mean = fmean(ys)
    ax.plot([x - half, x + half], [mean, mean], color=INK, lw=1.6, zorder=4, solid_capstyle="butt")
    return mean


def _grid(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


def _handle(color: str, label: str, *, marker: str = "o", filled: bool = True) -> mlines.Line2D:
    return mlines.Line2D([], [], linestyle="none", marker=marker, markersize=4.5, markerfacecolor=color if filled else "white", markeredgecolor=color, label=label)


MEAN_HANDLE = mlines.Line2D([], [], color=INK, lw=1.6, label="mean")


def load_track1(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["teachers"]


def seed_values(teacher: dict[str, Any], arm: str, key: str) -> list[Any]:
    """Per-seed values of one field, in the stored seed order."""
    return [row.get(key) for row in teacher["per_seed"][arm]]


def plot_signature(teachers: dict[str, Any], out: Path) -> Path:
    """Novel-map fraction, PCA symmetry energy, sweep factorization and archive score."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 6.0))
    kinds = (("efe", "evolved network", BLUE, "o", True), ("sgd", "its dense SGD twin", ORANGE, "o", True), ("relu", "its dense ReLU twin", AQUA, "s", False))
    panels = (
        (axes[0, 0], "{}_novel_frac", "A. Novel internal maps", "fraction of hidden units"),
        (axes[0, 1], "{}_pca_sym", "B. PCA symmetry energy", "energy (low: symmetric)"),
        (axes[1, 0], "{}_fact_r", "C. Sweep factorization", "Fact(r) (high: sparse)"),
    )
    for ax, field, title, ylabel in panels:
        ticks, labels = [], []
        for t, (tkey, tname) in enumerate(TEACHERS):
            for a, (akey, aname) in enumerate(ARMS):
                left = t * 12.4 + a * 3.5
                for k, (prefix, _, color, marker, filled) in enumerate(kinds):
                    _column(ax, left + k * 0.95, seed_values(teachers[tkey], akey, field.format(prefix)), color, marker=marker, filled=filled, half=0.36)
                ticks.append(left + 0.95)
                labels.append(aname)
            ax.text(t * 12.4 + 4.45, -0.275, tname, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.8, color=INK)
        ax.set_xticks(ticks, labels, rotation=38, ha="right", rotation_mode="anchor")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        _grid(ax)
    ax = axes[1, 1]
    ticks, labels = [], []
    for t, (tkey, tname) in enumerate(TEACHERS):
        for a, (akey, aname) in enumerate(ARMS):
            x = t * 4.0 + a
            _column(ax, x, [row["evolution"]["max_u_detail_eot"] for row in teachers[tkey]["per_seed"][akey]], BLUE, half=0.34)
            ticks.append(x)
            labels.append(aname)
        ax.text(t * 4.0 + 1, -0.275, tname, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.8, color=INK)
    ax.set_xticks(ticks, labels, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_title("D. Highest archive score")
    ax.set_ylabel("score of the best elite")
    ax.set_ylim(bottom=0)
    _grid(ax)
    handles = [_handle(c, lab, marker=m, filled=f) for _, lab, c, m, f in kinds] + [MEAN_HANDLE]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.8, w_pad=1.6)
    fig.savefig(out)
    plt.close(fig)
    return out


def matched_levels(teacher: dict[str, Any], condition: str = "compat_concept_adam") -> dict[str, dict[str, list[Any]]]:
    """Forgetting per seed when 25, 50 and 75% of the edit error has been removed."""
    block = teacher["stage2_controls"]["matched_adaptation"]["conditions"][condition]["comparison"]
    out: dict[str, dict[str, list[Any]]] = {}
    for level in ("0.25", "0.5", "0.75"):
        per_seed = block["levels"][level]["interference_per_seed"]
        out[level] = {k: (v if isinstance(v, list) else [v.get(str(s)) for s in block["seeds"]]) for k, v in per_seed.items()}
    return out


def plot_forgetting(teachers: dict[str, Any], out: Path) -> Path:
    """Forgetting after a fixed number of steps, what was learned, and forgetting at equal adaptation."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.8))
    nets = (("sparse", "evolved", BLUE, "o", True), ("ufrx", "dense port", ORANGE, "o", False), ("sgdtwin", "SGD twin", ORANGE, "o", True), ("relutwin", "ReLU twin", AQUA, "s", False))
    for ax, suffix, title, ylabel, log in (
        (axes[0, 0], "mse", "A. Forgetting after 120 Adam steps", "MSE outside the edited region", True),
        (axes[0, 1], "adapt", "B. Edit error left after the same steps", "share of the initial edit error", False),
    ):
        ticks, labels = [], []
        for t, (tkey, tname) in enumerate(TEACHERS):
            col = 0
            for name, label, color, marker, filled in nets:
                key = f"compat_adam_{name}_{suffix}"
                values = seed_values(teachers[tkey], "cascading_efe", key)
                if not _finite(values):
                    continue
                x = t * 4.9 + col
                _column(ax, x, values, color, marker=marker, filled=filled, half=0.34)
                ticks.append(x)
                labels.append(label)
                col += 1
            ax.text(t * 4.9 + (col - 1) / 2, -0.265, tname, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.8, color=INK)
        ax.set_xticks(ticks, labels, rotation=38, ha="right", rotation_mode="anchor")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        _grid(ax)
    arms = (("cascading_efe/sparse_dag", "evolved, Cascading", BLUE, "o", True), ("fixed_goal/sparse_dag", "evolved, Fixed-Goal", AQUA, "s", True), ("cascading_efe/dense_ufr_x", "dense port", ORANGE, "o", False), ("cascading_efe/dense_sgd_twin", "dense SGD twin", ORANGE, "o", True))
    for ax, (tkey, tname), letter in ((axes[1, 0], TEACHERS[0], "C"), (axes[1, 1], TEACHERS[1], "D")):
        levels = matched_levels(teachers[tkey])
        ticks, labels = [], []
        for lv, (level, values) in enumerate(levels.items()):
            for k, (key, _, color, marker, filled) in enumerate(arms):
                _column(ax, lv * 4.9 + k, values[key], color, marker=marker, filled=filled, half=0.34)
            ticks.append(lv * 4.9 + 1.5)
            labels.append(f"{100 * float(level):.0f}%")
        ax.set_xticks(ticks, labels)
        ax.set_xlabel("share of the edit error removed")
        ax.set_yscale("log")
        ax.set_title(f"{letter}. At equal adaptation, {tname}")
        ax.set_ylabel("MSE outside the edited region")
        _grid(ax)
    handles = [_handle(c, lab, marker=m, filled=f) for _, lab, c, m, f in arms] + [_handle(AQUA, "dense ReLU twin", marker="s", filled=False), MEAN_HANDLE]
    fig.legend(handles=handles, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.6, w_pad=1.6)
    fig.savefig(out)
    plt.close(fig)
    return out


def load_track3(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("seed*.json"), key=lambda p: int(p.stem[4:]))]


def edit_values(runs: Sequence[dict[str, Any]], kind: str, optimizer: str, router: str, field: str) -> list[float]:
    """One stored field of one continual-edit cell, per seed."""
    return [run["forgetting"]["results"][f"{kind}_{optimizer}_{router}"][field] for run in runs]


def plot_track3(runs: Sequence[dict[str, Any]], out: Path) -> Path:
    """Structure, fit, and the three continual-edit tests of the shared-weight router."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.3))
    maps = {"efe_sparse_dag": "efe_modular_router", "direct_neat_sparse": "direct_multitask_neat", "dense_sgd_twin": "dense_sgd_twin", "dense_lora_twin": "dense_lora_twin"}
    static = [r for r in ROUTERS if r[0] in maps]

    def pair(ax: plt.Axes, routers: Sequence[tuple[str, str]], series: Sequence[tuple[Any, str, str]], title: str, ylabel: str, *, zero: bool = True) -> None:
        for i, (key, _) in enumerate(routers):
            for j, (getter, _, color) in enumerate(series):
                _column(ax, i * 2.6 + j, getter(key), color, marker="o" if j == 0 else "s", filled=j == 0, half=0.36)
        ax.set_xticks([i * 2.6 + 0.5 for i in range(len(routers))], [lab for _, lab in routers], rotation=50, ha="right", rotation_mode="anchor", fontsize=6.6, linespacing=0.9)
        ax.set_ylabel(ylabel)
        if zero:
            ax.set_ylim(bottom=0)
        ax.legend(handles=[_handle(c, lab, marker="o" if j == 0 else "s", filled=j == 0) for j, (_, lab, c) in enumerate(series)], loc="lower left", bbox_to_anchor=(-0.02, 0.985), ncol=2, handletextpad=0.2, columnspacing=0.8, borderpad=0.0, fontsize=6.6)
        ax.set_title(title, pad=17)
        _grid(ax)

    def struct(field: str) -> Any:
        return lambda key: [run["modularity_and_maps"][maps[key]][field] for run in runs]

    def fit(field: str) -> Any:
        return lambda key: [run["real_generalization"][maps[key]][field] for run in runs]

    def edit(kind: str, optimizer: str, field: str) -> Any:
        return lambda key: edit_values(runs, kind, optimizer, key, field)

    pair(axes[0, 0], static, ((struct("q_reach_norm"), "structural", BLUE), (struct("q_func_norm"), "functional", ORANGE)), "A. Modularity (normalized)", "Q")
    pair(axes[0, 1], static, ((struct("novel_map_fraction"), "novel maps", BLUE), (struct("active_edge_density"), "edge density", ORANGE)), "B. Maps and edges", "fraction")
    pair(axes[0, 2], static, ((fit("train_r2_mean"), "training", BLUE), (fit("val_r2_mean"), "held-out", ORANGE)), "C. Fit to the teacher", "mean $R^2$, eight concepts")
    pair(axes[1, 0], ROUTERS, ((edit("compat_single", "adam", "other_channels_forgetting_mse"), "Adam", BLUE), (edit("compat_single", "sgd", "other_channels_forgetting_mse"), "SGD", ORANGE)), "D. Seven other concepts, one edit", "MSE")
    pair(axes[1, 1], ROUTERS, ((edit("compat_seq3", "adam", "cumulative_untouched5_mse"), "untouched five", BLUE), (edit("compat_seq3", "adam", "prev_edited_forgetting_mse"), "edited earlier", ORANGE)), "E. Three successive edits, Adam", "MSE")
    pair(axes[1, 2], ROUTERS, ((edit("compat_single", "adam", "target_adapt_ratio"), "single edit", BLUE), (edit("incompat_entangled", "adam", "target_adapt_ratio"), "XOR edit", ORANGE)), "F. Edit error left, Adam", "share of the initial error")
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    fig.savefig(out)
    plt.close(fig)
    return out


def load_seeds(folder: Path, arm: str) -> list[dict[str, Any]]:
    """The per-seed files of one arm, in the registered seed order."""
    return [json.loads((folder / f"{arm}_seed{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]


def metric(folder: Path, arm: str, key: str) -> list[float]:
    return [float(run["metrics"][key]) for run in load_seeds(folder, arm)]


def _band(ax: plt.Axes, x: Sequence[float], per_seed: Sequence[Sequence[float]], color: str, *, dashed: bool = False) -> None:
    """Mean over seeds as a line, one standard deviation as a band."""
    columns = list(zip(*per_seed))
    mean = [fmean(c) for c in columns]
    sd = [stdev(c) for c in columns]
    ax.plot(x, mean, color=color, lw=1.7, ls=(0, (4, 2)) if dashed else "-", zorder=3)
    if not dashed:
        ax.fill_between(x, [m - d for m, d in zip(mean, sd)], [m + d for m, d in zip(mean, sd)], color=color, alpha=0.16, lw=0, zorder=2)


def _names(ax: plt.Axes, ticks: Sequence[float], labels: Sequence[str], *, size: float = 7.0) -> None:
    ax.set_xticks(ticks, labels, rotation=38, ha="right", rotation_mode="anchor", fontsize=size, linespacing=0.9)


def plot_observers(folder: Path, out: Path) -> Path:
    """Archive spread, revisits, jitter and niches under five novelty observers."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.0))
    runs = {key: load_seeds(folder, key) for key, _, _ in OBSERVERS}
    for ax, field, title, ylabel in (
        (axes[0, 0], "archive_rbf_gram_erank", "A. Effective rank", "effective rank"),
        (axes[0, 1], "archive_koleo_entropy", "B. Archive KoLeo", "KoLeo (high: spread out)"),
        (axes[0, 2], "lag10_revisit_rate", "C. Revisits at lag ten", "share of winners"),
    ):
        for key, _, color in OBSERVERS:
            x = [row["gen"] for row in runs[key][0]["trajectory"]]
            _band(ax, x, [[row[field] for row in run["trajectory"]] for run in runs[key]], color)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("generation")
        ax.set_xlim(0, 150)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 2].set_yscale("symlog", linthresh=0.02)
    axes[0, 2].set_ylim(0, 1.0)
    axes[0, 2].set_yticks([0, 0.01, 0.02, 0.1, 1.0], ["0", "0.01", "0.02", "0.1", "1"])
    axes[0, 2].axhline(0.01, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=4)
    for ax, field, title, ylabel in (
        (axes[1, 0], "archive_vendi_score", "D. Vendi score", "Vendi score"),
        (axes[1, 1], "mean_v_eot", "E. Jitter of the winners", "variance over wrappers"),
        (axes[1, 2], "occupied_valid_niches", "F. Valid niches", "niches (of 256)"),
    ):
        for i, (key, _, color) in enumerate(OBSERVERS):
            _column(ax, i, [run["metrics"][field] for run in runs[key]], color, half=0.32)
        _names(ax, range(len(OBSERVERS)), [name for _, name, _ in OBSERVERS])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        _grid(ax)
    handles = [mlines.Line2D([], [], color=c, lw=1.9, label=name) for _, name, c in OBSERVERS]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0), handletextpad=0.5, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.5, w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_scores(folder: Path, out: Path) -> Path:
    """Six measures of the final archives under eight scores, one row per arm."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.9), sharey=True)
    panels: tuple[tuple[str, str, float | None], ...] = (
        ("valid_niches_v5", "A. Valid niches", None),
        ("positive_yield_eval_v5_pct", "B. Texts that pass (%)", None),
        ("delta_comp_v2_mean", "C. Gain from composition", 0.15),
        ("fp_rate_v5_vs_v1_raw_pct", "D. False positives (%)", None),
        ("top8_u_detail_v5", "E. Top-8 margin", None),
        ("rbf_gram_erank", "F. Effective rank", None),
    )
    rows = [len(SCORES) - 1 - i for i in range(len(SCORES))]
    for ax, (field, title, limit) in zip(axes.flat, panels):
        for y, (key, _) in zip(rows, SCORES):
            values = metric(folder, key, field)
            color = BLUE if key == "full_curated_sae_eot" else (ORANGE if key == "random_madlibs_null" else MUTED)
            offsets = [(i / (len(values) - 1) - 0.5) * 0.34 for i in range(len(values))]
            ax.scatter(values, [y + o for o in offsets], s=11, facecolors=color, edgecolors=color, linewidths=0.8, alpha=0.75, zorder=3)
            mean = fmean(values)
            ax.plot([mean, mean], [y - 0.32, y + 0.32], color=INK, lw=1.6, zorder=4, solid_capstyle="butt")
        if limit is not None:
            ax.axvline(limit, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
        ax.set_title(title)
        ax.set_yticks(rows, [name for _, name in SCORES])
        ax.set_xlim(left=min(0.0, ax.get_xlim()[0]))
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    fig.savefig(out)
    plt.close(fig)
    return out


def average_token_pools(audits: dict[str, Any], draws: Path) -> dict[str, Any]:
    """Put the mean over all pools of tokens in ``draws`` in place of the one pool of the audit, step by step.

    The files are ``pool<shuffle seed>_seed<seed>.json``; every seed needs the same pools. ``audits`` is changed and returned.
    """
    pools: set[tuple[str, ...]] = set()
    for seed in SEEDS:
        files = sorted(draws.glob(f"pool*_seed{seed}.json"))
        pools.add(tuple(f.name.split("_")[0] for f in files))
        runs = [json.loads(f.read_text(encoding="utf-8"))["method"]["steps"] for f in files]
        for i, step in enumerate(audits["continual_edit"]["per_seed"][str(seed)]["gcg_discrete_swap"]["steps"]):
            for key in ("delta_target", "delta_unrel_mean"):
                step[key] = fmean(float(run[i][key]) for run in runs)
    if len(pools) != 1:
        raise ValueError(f"the seeds have different pools of tokens in {draws}")
    return audits


def edit_effects(audits: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    r"""Per-seed means of the continual-edit runs, with the two kinds of drift kept apart.

    ``own`` is the change of the edited text's scores on the other concepts and ``other`` the change of other
    concepts on their own texts. A method that lacks one of the two has no entry for it.
    """
    out: dict[str, dict[str, list[float]]] = {}
    for name in ("track2_concept_dag", "continual_lora_sft", "gcg_discrete_swap", "direct_objective_evolution"):
        cells: dict[str, list[float]] = {"gain": [], "own": [], "other": []}
        for seed in SEEDS:
            steps = audits["continual_edit"]["per_seed"][str(seed)][name]["steps"]
            cells["gain"].append(fmean(float(st["delta_target"]) for st in steps))
            if name == "track2_concept_dag":
                cells["own"].append(fmean(float(st["extra"]["artifact_offdiag_unrel_mean"]) for st in steps))
                cells["other"].append(fmean(float(st["extra"]["library_other_niche_drift_mean"]) for st in steps))
            else:
                cells["other" if name == "continual_lora_sft" else "own"].append(fmean(float(st["delta_unrel_mean"]) for st in steps))
        out[name] = {k: v for k, v in cells.items() if v}
    return out


def shared_concept_aurocs(audits: dict[str, Any], model: str, arm: str = "llm_mut_cascading_efe", null: str = "madlibs_loose_ref") -> list[tuple[float, float]]:
    """AUROC of the template arm and of a language-model arm on every concept that both contain."""
    arms = audits["cross_family"]["models"][model]["arms"]
    ours, theirs = arms[arm]["per_concept_summary"], arms[null]["per_concept_summary"]
    return [(float(theirs[c]["auroc"]), float(ours[c]["auroc"])) for c in sorted(set(ours) & set(theirs))]


def plot_generators(folder: Path, out: Path, token_pools: Path | None = None) -> Path:
    """Templates against the language-model mutator, continual edits, and transfer on shared concepts.

    With ``token_pools`` the token swaps are averaged over the pools of tokens stored there.
    """
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.3))
    audits = json.loads((folder / "phase5_audits.json").read_text(encoding="utf-8"))
    if token_pools is not None:
        audits = average_token_pools(audits, token_pools)
    ticks, labels = list(range(len(GENERATORS))), [name for _, name in GENERATORS]
    ax = axes[0, 0]
    for i, (key, _) in enumerate(GENERATORS):
        _column(ax, i, metric(folder, key, "eval_mean_nll"), BLUE, half=0.32)
    ax.axhline(4.2, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax.text(3.45, 4.27, "tight cap", ha="right", va="bottom", fontsize=6.6, color=MUTED)
    ax.axhline(6.5, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=2)
    ax.text(3.45, 6.57, "loose cap", ha="right", va="bottom", fontsize=6.6, color=MUTED)
    ax.set_ylim(2.8, 7.4)
    ax.set_title("A. Likelihood of evaluated texts")
    ax.set_ylabel("mean NLL per token (nats)")
    ax = axes[0, 1]
    for i, (key, _) in enumerate(GENERATORS):
        _column(ax, i - 0.2, metric(folder, key, "valid_niches_v5_tight42"), BLUE, half=0.18)
        _column(ax, i + 0.2, metric(folder, key, "valid_niches_v5_loose65"), ORANGE, marker="s", filled=False, half=0.18)
    ax.legend(handles=[_handle(BLUE, "tight cap"), _handle(ORANGE, "loose cap", marker="s", filled=False)], loc="upper left", handletextpad=0.2, fontsize=6.8)
    ax.set_title("B. Valid niches (of 125)")
    ax.set_ylabel("niches")
    ax.set_ylim(0, 80)
    ax = axes[0, 2]
    for i, (key, _) in enumerate(GENERATORS):
        niches = metric(folder, key, "num_archive_niches_raw")
        values = [v for v, n in zip(metric(folder, key, "top8_u_detail_v5_raw"), niches) if n > 0]  # seeds with an archive
        if values:
            _column(ax, i, values, BLUE, half=0.32)
        if len(values) < len(niches):
            note = f"{len(values)} of {len(niches)}\nseeds" if values else "archive\nempty"
            ax.text(i, 0.03, note, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    ax.set_ylim(0, 1.02)
    ax.set_title("C. Top-8 margin")
    ax.set_ylabel("margin, before the filter")
    for ax in axes[0]:
        _names(ax, ticks, labels, size=6.8)
        _grid(ax)
    methods = (("track2_concept_dag", "library\nof texts"), ("continual_lora_sft", "LoRA fine-\ntuning"), ("gcg_discrete_swap", "token\nswaps"), ("direct_objective_evolution", "direct\nevolution"))
    effects = edit_effects(audits)
    ax = axes[1, 0]
    for i, (key, _) in enumerate(methods):
        _column(ax, i, effects[key]["gain"], BLUE, half=0.32)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    ax.set_title("D. Edits: gain on the target")
    ax.set_ylabel("change of activation")
    ax = axes[1, 1]
    for i, (key, _) in enumerate(methods):
        for shift, part, color, marker, filled in ((-0.2, "own", BLUE, "o", True), (0.2, "other", ORANGE, "s", False)):
            if part in effects[key]:
                _column(ax, i + shift, effects[key][part], color, marker=marker, filled=filled, half=0.18)
    ax.legend(handles=[_handle(BLUE, "in the edited text"), _handle(ORANGE, "in other texts", marker="s", filled=False)], loc="upper right", handletextpad=0.2, fontsize=6.8)
    ax.set_ylim(0, 0.175)
    ax.set_title("E. Edits: other concepts")
    ax.set_ylabel("absolute change of activation")
    for ax in axes[1, :2]:
        _names(ax, range(len(methods)), [name for _, name in methods], size=6.8)
        _grid(ax)
    ax = axes[1, 2]
    for model, name, color, marker, filled in (("pythia-160m", "Pythia-160M", BLUE, "o", True), ("gpt2-small", "GPT-2", ORANGE, "s", False)):
        pairs = shared_concept_aurocs(audits, model)
        ax.scatter([a for a, _ in pairs], [b for _, b in pairs], s=15, marker=marker, facecolors=color if filled else "white", edgecolors=color, linewidths=0.9, alpha=0.8, zorder=3, label=name)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0.2, 1.03)
    ax.set_ylim(0.2, 1.03)
    ax.set_xlabel("AUROC, template texts")
    ax.set_ylabel("AUROC, mutator (cascading)")
    ax.set_title("F. Transfer, shared concepts")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, -0.025), ncol=2, handletextpad=0.1, columnspacing=0.9, fontsize=6.6)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    fig.savefig(out)
    plt.close(fig)
    return out


def _interpolated_niches(run: dict[str, Any], grid: Sequence[float]) -> list[float]:
    """Occupied niches at given numbers of evaluations, linear between generations."""
    xs = [float(row["cum_evals"]) for row in run["generation_curve"]]
    ys = [float(row["num_niches"]) for row in run["generation_curve"]]
    out = []
    for g in grid:
        k = max(1, next((i for i, x in enumerate(xs) if x >= g), len(xs) - 1))
        w = min(1.0, max(0.0, (g - xs[k - 1]) / (xs[k] - xs[k - 1])))
        out.append(ys[k - 1] + w * (ys[k] - ys[k - 1]))
    return out


def containment_ratios(runs: dict[str, Sequence[dict[str, Any]]]) -> tuple[dict[str, list[float]], bool]:
    """Mean containment of co-firing features per seed, relative to chance.

    The divisor is the expectation under independent firing when every run stores it. Older runs do not;
    their containment is divided by the mean firing rate of the features, which independent features of
    unequal rates exceed as well, so 1 is no reference value there. The flag tells which one was used.
    """
    exact = {key: [run["metrics"].get("evolved_containment_over_independence") for run in runs[key]] for key in runs}
    if all(v is not None for values in exact.values() for v in values):
        return exact, True
    rate = {key: [run["metrics"]["evolved_active_niches_per_elite"] / len(run["discovered_v5_concept_indices"]) for run in runs[key]] for key in runs}
    return {key: [run["metrics"]["evolved_asym_containment_mean"] / r for run, r in zip(runs[key], rate[key])] for key in runs}, False


def plot_scaleup(short: Path, long: Path, out: Path) -> Path:
    """The longer run and the comparison of two dictionaries."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.0))
    arms = (("cascading", "Cascading", BLUE, "o", True), ("flat", "Flat", ORANGE, "s", False))
    grid = list(range(100, 3601, 100))
    ax = axes[0, 0]
    for key, name, color, _, _ in arms:
        _band(ax, grid, [_interpolated_niches(run, grid) for run in load_seeds(long, f"llm_mut_{key}_3600")], color)
        ax.text(3560, {"cascading": 64.0, "flat": 99.0}[key], name, ha="right", va="center", fontsize=7.2, color=INK)
    ax.set_xlim(0, 3600)
    ax.set_xticks([0, 1200, 2400, 3600], ["0", "1,200", "2,400", "3,600"])
    ax.set_ylim(0, 105)
    ax.set_xlabel("evaluations")
    ax.set_ylabel("occupied niches (of 125)")
    ax.set_title("A. Niches during the longer run")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for ax, fields, title, ylabel in (
        (axes[0, 1], ("valid_niches_v5_tight42", "valid_niches_v5_tight"), "B. Valid niches", "niches (of 125)"),
        (axes[0, 2], ("top8_u_detail_v5_tight42", "top8_u_detail_v5_tight"), "C. Top-8 margin", "margin"),
    ):
        for i, (folder, suffix, field) in enumerate(((short, "efe", fields[0]), (long, "3600", fields[1]))):
            for shift, (key, _, color, marker, filled) in zip((-0.2, 0.2), arms):
                _column(ax, i + shift, metric(folder, f"llm_mut_{key}_{suffix}", field), color, marker=marker, filled=filled, half=0.17)
        ax.set_xticks([0, 1], ["1,200", "3,600"])
        ax.set_xlabel("evaluations per run")
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        _grid(ax)
    axes[0, 1].set_ylim(0, 105)
    axes[0, 2].set_ylim(0.8, 1.0)
    axes[0, 1].legend(handles=[_handle(c, n, marker=m, filled=f) for _, n, c, m, f in arms], loc="lower right", handletextpad=0.2)
    dictionaries = (("gemma2_2b_matryoshka_32k", "Matryoshka", BLUE), ("gemma2_2b_jumprelu_16k", "JumpReLU", ORANGE))
    runs = {key: load_seeds(long, key) for key, _, _ in dictionaries}
    ratios, over_independence = containment_ratios(runs)
    ax = axes[1, 0]
    for i, (key, _, color) in enumerate(dictionaries):
        _column(ax, i, [run["metrics"]["valid_niches_v5_tight"] for run in runs[key]], color, half=0.26)
    ax.set_title("D. Two dictionaries, valid niches")
    ax.set_ylabel("niches (of 128)")
    ax.set_ylim(0, 70)
    ax = axes[1, 1]
    for i, (key, _, color) in enumerate(dictionaries):
        _column(ax, i, ratios[key], color, half=0.26)
    ax.set_title("E. Containment over chance" if over_independence else "E. Containment over base rate")
    ax.set_ylabel("ratio")
    if not over_independence:
        ax.set_ylim(1.0, 1.5)
    for ax in axes[1, :2]:
        ax.set_xticks([0, 1], [name for _, name, _ in dictionaries])
        ax.set_xlim(-0.6, 1.6)
        _grid(ax)
    ax = axes[1, 2]
    models = json.loads((long / "cross_family_audits.json").read_text(encoding="utf-8"))["models"]
    rows = (("llm_mut_cascading_3600", "Cascading"), ("llm_mut_flat_3600", "Flat"), ("gemma2_2b_matryoshka_32k", "Matryoshka"), ("gemma2_2b_jumprelu_16k", "JumpReLU"))
    for i, (key, _) in enumerate(rows):
        for shift, model, color, marker, filled in ((-0.13, "pythia-160m", BLUE, "o", True), (0.13, "gpt2-small", ORANGE, "s", False)):
            ax.scatter([i + shift], [models[model]["arms"][key]["mean_auroc"]], s=26, marker=marker, facecolors=color if filled else "white", edgecolors=color, linewidths=1.0, zorder=3)
    _names(ax, range(len(rows)), [name for _, name in rows])
    ax.legend(handles=[_handle(BLUE, "Pythia-160M"), _handle(ORANGE, "GPT-2", marker="s", filled=False)], loc="lower left", handletextpad=0.2, fontsize=6.8)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("F. Transfer, seeds pooled")
    ax.set_ylabel("AUROC")
    _grid(ax)
    fig.tight_layout(h_pad=1.4, w_pad=1.0)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_programs(folder: Path, out: Path, null_folder: Path | None = None) -> Path:
    """Evolved programs and the random null, which is read from ``null_folder`` if one is given."""
    _style()
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.75))
    ticks, labels = list(range(len(PROGRAMS))), [name for _, name in PROGRAMS]
    source = {key: null_folder if null_folder is not None and key == "random_ast_null" else folder for key, _ in PROGRAMS}
    single = ((axes[0], "valid_occupied_niches_v5", "A. Valid niches", 1.0), (axes[2], "theta_sweep_fact_r", "C. Fact(r) of sweeps", 1.0), (axes[3], "final_pop_degenerate_rate", "D. Degenerate (%)", 100.0))
    for ax, field, title, scale in single:
        for i, (key, _) in enumerate(PROGRAMS):
            _column(ax, i, [scale * v for v in metric(source[key], key, field)], BLUE, half=0.32)
        ax.set_title(title)
        ax.set_ylim(bottom=0)
    axes[3].axhline(10.0, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    ax = axes[1]
    for i, (key, _) in enumerate(PROGRAMS):
        _column(ax, i - 0.2, metric(source[key], key, "v5_top8_u_detail_eot"), BLUE, half=0.18)
        _column(ax, i + 0.2, metric(source[key], key, "v5_trace_only_top8_u_detail"), ORANGE, marker="s", filled=False, half=0.18)
    ax.set_ylim(0, 1.16)
    ax.set_title("B. Top-8 margin")
    ax.legend(handles=[_handle(BLUE, "source and trace"), _handle(ORANGE, "trace alone", marker="s", filled=False)], loc="upper left", bbox_to_anchor=(-0.03, 1.02), handletextpad=0.1, fontsize=6.4, labelspacing=0.2)
    for ax in axes:
        _names(ax, ticks, labels, size=6.8)
        _grid(ax)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    figures: dict[str, tuple[str, Callable[[Path], Path]]] = {
        "track1-signature": ("track1_signature_10seed.png", lambda out: plot_signature(load_track1(PAPER2 / "phase1_track1_10seed" / "summary.json"), out)),
        "track1-forgetting": ("track1_forgetting_10seed.png", lambda out: plot_forgetting(load_track1(PAPER2 / "phase1_track1_10seed" / "summary.json"), out)),
        "observers": ("track2a_observers.png", lambda out: plot_observers(PAPER2 / "phase2_observer_corrected" / "runs", out)),
        "scores": ("track2a_scores.png", lambda out: plot_scores(PAPER2 / "phase3_sae_eot_corrected" / "runs", out)),
        "generators": ("track2a_generators.png", lambda out: plot_generators(PAPER2 / "phase3b_templates_corrected" / "runs", out, PAPER2 / "token_swap_pools" / "draws")),
        "scaleup": ("track2a_scaleup.png", lambda out: plot_scaleup(PAPER2 / "phase3b_deepity_cure_l8" / "runs", PAPER2 / "phase5b_tier2_and_horizon_l8" / "runs", out)),
        "track2b": ("track2b_programs.png", lambda out: plot_programs(PAPER2 / "phase6_track2b_dsl_full_input" / "runs", out, PAPER2 / "phase6_track2b_dsl_random_full_budget" / "runs")),
        "track3": ("track3_rerun.png", lambda out: plot_track3(load_track3(PAPER2 / "phase7_shared_bridge_equal_learning" / "runs"), out)),
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(figures), default=None, help="draw these figures only")
    parser.add_argument("--output-dir", type=Path, default=PAPER2 / "manuscript_figures")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only or figures:
        filename, draw = figures[name]
        print(draw(args.output_dir / filename))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

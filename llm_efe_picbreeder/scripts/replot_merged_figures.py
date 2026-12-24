"""Draw three figures of the merged draft (Papers 3 and 4) from stored results.

Reads the per-seed files of Suites A, B2 and C1 on both models. No experiment is rerun and no model is
loaded. The other figures of the task-adaptive suites are drawn by ``replot_paper4_figures.py``.

Usage::

    python llm_efe_picbreeder/scripts/replot_merged_figures.py
    python llm_efe_picbreeder/scripts/replot_merged_figures.py --only suite-b2 --output-dir <folder>
    python llm_efe_picbreeder/scripts/replot_merged_figures.py --only suite-b2 \\
        --suite-b-runs gemma3_1b=p3_suite_b_gemma3_1b_v5 gemma2_2b=p3_suite_b_gemma2_2b_v6
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any, Callable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt

PKG_ROOT = Path(__file__).resolve().parent.parent
PAPER3 = PKG_ROOT / "outputs" / "paper3"
PAPER4 = PKG_ROOT / "outputs" / "paper4"
SEEDS: tuple[int, ...] = (42, 137, 256, 512, 1024)
MODELS: tuple[tuple[str, str], ...] = (("gemma3_1b", "Gemma-3-1B"), ("gemma2_2b", "Gemma-2-2B"))
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
ROUNDING_FLOOR = 1e-3  # nats; below it a bfloat16 KL mostly reflects the rounding of the unedited pass

SUITE_A_ARMS: tuple[tuple[str, str, str], ...] = (
    ("ufr_efe_graft", "fixed-span graft", BLUE),
    ("direct_goal_neat", "direct-goal NEAT", BLUE),
    ("dense_mlp_1216", "dense MLP, 1,208", ORANGE),
    ("dense_mlp_9220", "dense MLP, 9,230", ORANGE),
    ("static_caa", "static CAA, true skill", AQUA),
    ("static_sae_clamp", "static SAE, true skill", AQUA),
    ("conditional_cast", "conditional steering", AQUA),
    ("loreft_r1", "LoReFT-style, rank 1", MUTED),
    ("loreft_r4", "LoReFT-style, rank 4", MUTED),
    ("unconstrained_soft_prompt", "residual MLP", MUTED),
)
SUITE_B2_ARMS: tuple[tuple[str, str, str, str], ...] = (
    ("ufr_efe_graft_adam", "fixed-span graft", BLUE, "-"),
    ("dense_ufr_x_adam", "its dense port", ORANGE, "-"),
    ("dense_mlp_1216", "dense MLP, same span", AQUA, "-"),
    ("conditional_cast", "conditional steering", YELLOW, "-"),
    ("loreft_r4", "LoReFT-style", MUTED, "-"),
    ("continual_olora_qv", "O-LoRA", MUTED, "--"),
    ("continual_lora_qv", "LoRA", MUTED, ":"),
)

C1_ARMS: tuple[tuple[str, str, str, str], ...] = (
    ("dyn_sae_m16", "16", BLUE, "o"),
    ("dyn_sae_m64", "64", BLUE, "o"),
    ("dyn_sae_m256", "256 atoms", BLUE, "o"),
    ("kv_free_r1_l{layer}", "rank 1", ORANGE, "s"),
    ("kv_free_r4_l{layer}", "rank 4", ORANGE, "s"),
)
C1_LAYERS: dict[str, int] = {"gemma3_1b": 17, "gemma2_2b": 20}
C1_LABEL_OFFSETS: dict[tuple[str, str], tuple[float, float, str, str]] = {  # points; horizontal and vertical alignment
    ("gemma3_1b", "256 atoms"): (-6, 6, "right", "bottom"),
    ("gemma3_1b", "rank 1"): (0, -9, "center", "top"),
    ("gemma3_1b", "rank 4"): (0, 9, "center", "bottom"),
    ("gemma2_2b", "rank 1"): (0, -9, "center", "top"),
    ("gemma2_2b", "rank 4"): (6, -7, "left", "top"),
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans", "font.size": 8.0, "axes.titlesize": 8.4, "axes.titleweight": "bold",
            "axes.titlelocation": "left", "axes.labelsize": 8.0, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
            "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2, "legend.fontsize": 7.2, "legend.frameon": False, "savefig.dpi": 300,
        }
    )


def load_seeds(folder: Path) -> list[dict[str, Any]]:
    return [json.loads((folder / "runs" / f"seed_{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]


def generation_lift(folder: Path, auditor: str, arm: str) -> tuple[float, float]:
    """Mean and sample SD over seeds of the concept lift of one arm under one external model."""
    audit = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["cross_family_generation_audit"]["auditors"]
    cell = audit[auditor]["arms"][arm]["z_lift_vs_base"]
    return float(cell["mean"]), float(cell["sd_ddof1"])


def _row(ax: plt.Axes, y: float, values: Sequence[float], color: str) -> None:
    n = len(values)
    offsets = [0.0 if n < 2 else (i / (n - 1) - 0.5) * 0.34 for i in range(n)]
    ax.scatter(values, [y + o for o in offsets], s=11, facecolors=color, edgecolors=color, linewidths=0.8, alpha=0.75, zorder=3)
    mean = fmean(values)
    ax.plot([mean, mean], [y - 0.33, y + 0.33], color=INK, lw=1.6, zorder=4, solid_capstyle="butt")


def plot_suite_a(root: Path, out: Path) -> Path:
    """Lift, off-topic KL and concept lift of generated text for every arm of Suite A, both models."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 5.6), sharey=True)
    rows = [len(SUITE_A_ARMS) - 1 - i for i in range(len(SUITE_A_ARMS))]
    for r, (model, name) in enumerate(MODELS):
        folder = root / f"p3_suite_a_{model}"
        runs = load_seeds(folder)
        for y, (arm, _, color) in zip(rows, SUITE_A_ARMS):
            _row(axes[r, 0], y, [run["arms"][arm]["a_test_lift"] for run in runs], color)
            _row(axes[r, 1], y, [run["arms"][arm]["a_off_wiki_kl"] for run in runs], color)
            for shift, auditor, marker, fill in ((0.16, "pythia_160m", "o", color), (-0.16, "gpt2", "s", "white")):
                try:
                    mean, sd = generation_lift(folder, auditor, arm)
                except KeyError:
                    continue
                axes[r, 2].errorbar([mean], [y + shift], xerr=[sd], fmt=marker, ms=3.6, mfc=fill, mec=color, ecolor=color, elinewidth=0.9, zorder=3)
        axes[r, 0].set_yticks(rows, [label for _, label, _ in SUITE_A_ARMS])
        axes[r, 0].set_ylabel(name, fontsize=9.0, fontweight="bold")
        axes[r, 1].set_xscale("log")
        axes[r, 1].axvspan(axes[r, 1].get_xlim()[0], ROUNDING_FLOOR, color=GRID, alpha=0.6, lw=0, zorder=0)
        axes[r, 2].axvline(0, color=MUTED, lw=0.8, zorder=1)
        for ax in axes[r]:
            ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
        axes[r, 0].set_xlim(left=-0.03)
        axes[r, 0].set_xlabel("lift on unseen prompts (nats)")
        axes[r, 1].set_xlabel("KL on WikiText-2 (nats)")
        axes[r, 2].set_xlabel("concept lift of generated text")
    for ax, title in zip(axes[0], ("A. Gain on the target skill", "B. Change of unrelated text", "C. External models")):
        ax.set_title(title)
    axes[0, 2].legend(
        handles=[mlines.Line2D([], [], ls="none", marker="o", ms=4, mfc=MUTED, mec=MUTED, label="Pythia-160M"), mlines.Line2D([], [], ls="none", marker="s", ms=4, mfc="white", mec=MUTED, label="GPT-2")],
        loc="upper right", handletextpad=0.1, fontsize=6.8,
    )
    fig.tight_layout(h_pad=1.2, w_pad=0.9)
    fig.savefig(out)
    plt.close(fig)
    return out


def b2_series(run: dict[str, Any], arm: str) -> dict[str, list[float]]:
    r"""Per step of Suite B2: mean KL on the earlier skills ($T_1$ to $T_6$) and KL on WikiText-2 ($T_0$ to $T_6$).

    The two models were run by different scripts, which store the same quantities under different names.
    """
    cell = run["suite_b2"]["arms"][arm]
    kl = cell["matrices"]["forgetting_kl"] if "matrices" in cell else cell["kl_matrix"]
    wiki_key = "wikitext_kl" if "matrices" in cell else "wiki_kl"
    return {"forget": [fmean(float(v) for v in row[:-1]) for row in kl[1:]], "wiki": [float(step[wiki_key]) for step in cell["steps"]]}


def script_version(run: dict[str, Any]) -> str:
    """Version of the Suite B script that wrote a seed file, from the fingerprint layout of either script."""
    stored = run.get("run_fingerprint", {}).get("components") or run.get("fingerprint", {}).get("hyperparams") or {}
    return str(stored.get("script_version", "not recorded"))


def plot_suite_b2(root: Path, out: Path, folders: Mapping[str, str] | None = None) -> Path:
    """The course of Suite B2: change of the output on earlier skills and on unrelated text.

    ``folders`` names the run folder of a model; the default is that of the registered run, ``p3_suite_b_<model>``.
    """
    _style()
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.75))
    letters = iter("ABCD")
    for r, (model, name) in enumerate(MODELS):
        folder = root / (folders or {}).get(model, f"p3_suite_b_{model}")
        runs = load_seeds(folder)
        print(f"{name}: {folder.name}, script version {', '.join(sorted({script_version(r) for r in runs}))}")
        for ax, key, first, what in ((axes[2 * r], "forget", 1, "earlier skills"), (axes[2 * r + 1], "wiki", 0, "WikiText-2")):
            for arm, _, color, style in SUITE_B2_ARMS:
                columns = list(zip(*(b2_series(run, arm)[key] for run in runs)))
                mean = [max(fmean(c), 1e-6) for c in columns]
                ax.plot([first + i for i in range(len(mean))], mean, color=color, ls=style, lw=1.6, marker="o", ms=2.6, zorder=3)
            ax.set_yscale("log")
            low = ax.get_ylim()[0]
            ax.axhspan(low, ROUNDING_FLOOR, color=GRID, alpha=0.55, lw=0, zorder=0)
            ax.set_ylim(bottom=low)
            ax.set_xticks(range(7), [f"$T_{i}$" for i in range(7)])
            ax.set_xlim(-0.3, 6.3)
            ax.set_xlabel("after task")
            ax.set_title(f"{next(letters)}. {name},\n{what}", fontsize=7.8)
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
    axes[0].set_ylabel("KL to the earlier output (nats)")
    axes[1].set_ylabel("KL to the unedited model (nats)")
    handles = [mlines.Line2D([], [], color=c, ls=s, lw=1.8, label=label) for _, label, c, s in SUITE_B2_ARMS]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.01), handletextpad=0.4, columnspacing=1.0, handlelength=1.8, fontsize=6.7)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=0.7)
    fig.savefig(out)
    plt.close(fig)
    return out


def c1_fit_and_change(root: Path, model: str, task: int) -> list[tuple[str, str, str, list[float], list[float]]]:
    r"""For each Suite C1 arm: label, color, marker, and per seed the training loss reached on task $T_t$ and the KL that $T_t$ adds on $T_0$."""
    runs = [json.loads((root / f"p4_{model}" / "runs" / f"c1_seed_{seed}.json").read_text(encoding="utf-8"))["arms"] for seed in SEEDS]
    rows = []
    for key, label, color, marker in C1_ARMS:
        steps = [run[key.format(layer=C1_LAYERS[model])]["steps"] for run in runs]
        loss = [float(s[task]["train_info"]["train_ce_end"]) for s in steps]
        added = [float(s[task]["t0_forget_kl"]) - float(s[task - 1]["t0_forget_kl"]) for s in steps]
        rows.append((label, color, marker, loss, added))
    return rows


def plot_c1_fit(root: Path, out: Path) -> Path:
    """Suite C1: the change on the base skills against the training loss that each arm reached, for the two tasks that carry it."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.05), sharey=True)
    for ax, letter, (model, name) in zip(axes, "AB", MODELS):
        for task, style, hollow in ((5, "-", False), (6, (0, (3, 2)), True)):
            rows = c1_fit_and_change(root, model, task)
            ax.plot([fmean(r[3]) for r in rows], [fmean(r[4]) for r in rows], color=MUTED, ls=style, lw=1.0, zorder=2)
            for label, color, marker, loss, added in rows:
                ax.scatter(loss, [max(v, 1e-4) for v in added], s=5, color=color, alpha=0.35, lw=0, zorder=3)
                x, y = fmean(loss), fmean(added)
                ax.plot([x], [y], marker=marker, ms=6.2, mfc="white" if hollow else color, mec=color, mew=1.3, ls="none", zorder=4)
                if not hollow:
                    dx, dy, ha, va = C1_LABEL_OFFSETS.get((model, label), (0, 9, "center", "bottom"))
                    ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.0, color=INK)
        ax.set_yscale("log")
        ax.set_xlim(7.6, -0.75)
        ax.set_ylim(3e-3, 2.0)
        ax.set_xlabel("training loss reached on the task (nats)")
        ax.set_title(f"({letter.lower()}) {name}")
        ax.grid(color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("KL added on $T_0$ (nats)")
    handles = [
        mlines.Line2D([], [], ls="none", marker="o", ms=5.5, color=BLUE, label="confined to recruited atoms"),
        mlines.Line2D([], [], ls="none", marker="s", ms=5.5, color=ORANGE, label="unconfined"),
        mlines.Line2D([], [], ls="-", lw=1.0, marker="o", ms=5, color=MUTED, label="$T_5$"),
        mlines.Line2D([], [], ls=(0, (3, 2)), lw=1.0, marker="o", ms=5, mfc="white", color=MUTED, label="$T_6$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01), columnspacing=1.8, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=1.6)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    figures: dict[str, tuple[str, Callable[[Path, Path], Path], Path]] = {
        "suite-a": ("suite_a_both_models.png", plot_suite_a, PAPER3),
        "suite-b2": ("suite_b2_course.png", plot_suite_b2, PAPER3),
        "c1-fit": ("c1_fit_and_change.png", plot_c1_fit, PAPER4),
    }
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(figures), default=None)
    parser.add_argument("--results", type=Path, default=None, help="folder with the run folders, in place of the figure's own default")
    parser.add_argument("--output-dir", type=Path, default=PAPER3 / "manuscript_figures")
    parser.add_argument("--suite-b-runs", nargs="+", default=(), metavar="MODEL=FOLDER", help="run folder of Suite B for a model, e.g. of a rerun; the default is the registered run")
    args = parser.parse_args(argv)
    if wrong := [item for item in args.suite_b_runs if "=" not in item]:
        parser.error(f"--suite-b-runs: {', '.join(wrong)} is not of the form MODEL=FOLDER")
    folders = dict(item.split("=", 1) for item in args.suite_b_runs)
    if unknown := set(folders) - {m for m, _ in MODELS}:
        parser.error(f"--suite-b-runs: unknown model {', '.join(sorted(unknown))}")
    figures["suite-b2"] = (figures["suite-b2"][0], partial(plot_suite_b2, folders=folders), PAPER3)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only or figures:
        filename, draw, results = figures[name]
        print(draw(args.results or results, args.output_dir / filename))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

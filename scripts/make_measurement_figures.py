"""Figures of the measurement paper, drawn from the stored analysis files.

The recounted composite over neutral growths is read from ``run_threshold_sensitivity.py`` at the stored threshold.

Usage: python -I make_measurement_figures.py <outputs/paper1> <figures folder>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GREEN = "#1a9e77"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "pdf.fonttype": 42,
})


def load(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def leads(root: Path, out: Path) -> None:
    m1 = load(root, "m1_selector_searches/analysis.json")
    m2 = load(root, "m2_degree_rewirings/analysis.json")
    m6 = load(root, "m6_picture_matched_rewirings/analysis.json")
    m8 = load(root, "m8_random_selection/analysis.json")
    growths = load(root, "threshold_sensitivity/analysis.json")["by_threshold"]["0.98"]["bred over growths"]["composite"]
    rows = [  # (label, mean, low, high, group)
        ("bred by people (150): rewirings", m2["lead_over_unrestricted"], "bred"),
        ("bred by people (150): degree-preserving rewirings", m2["primary"], "bred"),
        ("bred by people (150): picture-matched rewirings", m6["primary"], "bred"),
        ("bred by people (150): neutral growths", growths, "bred"),
        ("bred at random (150): rewirings", m8["primary"], "random"),
        ("bred at random (150): neutral growths", m8["growths"], "random"),
        ("searched (50): rewirings", m1["primary"], "searched"),
        ("searched (50): neutral growths", m1["growths"], "searched"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ys = [8.0, 7.0, 6.0, 5.0, 3.5, 2.5, 1.0, 0.0]
    styles = {"bred": (BLUE, "o"), "random": (GREEN, "D"), "searched": (ORANGE, "s")}
    for y, (label, r, group) in zip(ys, rows):
        colour, marker = styles[group]
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.plot([r["mean"]], [y], marker=marker, color=colour, ms=7, mec="white", mew=1.2, ls="none")
        ax.text(0.66, y, rf"${r['mean']:.2f}$  $[{r['ci_low']:.2f},\ {r['ci_high']:.2f}]$", va="center", ha="left",
                color=INK, fontsize=8, clip_on=False)
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.axvline(0.2, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.1, 0.65)
    ax.set_ylim(-0.6, 8.6)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("lead of the network over its own graphs (standard deviations of one measure)")
    fig.savefig(out / "fig_leads.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_leads.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def rules(root: Path, out: Path) -> None:
    a = load(root, "m3_one_count_rule_after_outcome/analysis.json")
    keys = [("own_live_1e-3", "own units, live"), ("own_all_1e-3", "own units, all"),
            ("norelay_live_1e-3", "own units, live, no relays"), ("slots_live_1e-3", "all positions, live"),
            ("slots_all_1e-3", "all positions")]
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    for i, (key, _) in enumerate(keys):
        y = len(keys) - 1 - i
        for offset, block, colour, marker, name in ((0.16, a["images"]["layerized_sgd"], BLUE, "o", "image networks"),
                                                    (-0.16, a["text"]["sgd"], ORANGE, "s", "concept networks")):
            gap = block[key]["gap"]
            ax.plot(gap["ci95"], [y + offset] * 2, color=colour, lw=2, solid_capstyle="round")
            ax.plot([gap["mean"]], [y + offset], marker=marker, color=colour, ms=7, mec="white", mew=1.2, ls="none",
                    label=name if i == 0 else None)
    ax.axvline(0.0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(keys)), [k[1] for k in keys][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.05, 0.86)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("share of distinct maps, dense twin minus evolved network")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=2, frameon=False, fontsize=8)
    fig.savefig(out / "fig_rules.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_rules.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    leads(root, out)
    rules(root, out)

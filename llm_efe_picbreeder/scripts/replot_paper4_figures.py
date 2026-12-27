"""Regenerate the five Paper 4 manuscript figures from stored rerun summaries.

Reads the completed Gemma-3-1B and Gemma-2-2B ``summary.json`` files and draws all five
cross-model manuscript figures (``fig_c1_frontier.png``, ``fig_c1_darkmatter.png``,
``fig_c2_stress.png``, ``fig_c3_sharedbank.png``, and ``fig_cross_model.png``) directly
from the registered rerun aggregates without rerunning any experiment.

Usage::

    python llm_efe_picbreeder/scripts/replot_paper4_figures.py
    python llm_efe_picbreeder/scripts/replot_paper4_figures.py --output-dir llm_efe_picbreeder/outputs/paper4/manuscript_figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_ROOT = SCRIPT_DIR.parent

G3_COLOR = "#1F4E79"
G2_COLOR = "#B84040"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "savefig.dpi": 300,
        }
    )


def load_summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"No summary.json in {run_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def _stat_pair(arm: dict[str, Any], key: str, scale: float = 1.0) -> tuple[float, float]:
    block = arm[key]
    mean = float(block["mean"]) * scale
    sd = float(block.get("sd_ddof1", 0.0) or 0.0) * scale
    return mean, sd


def _blind_avg(summary: dict[str, Any], arm_key: str, metric: str) -> float:
    agg = summary["suite_c1"]["blind_generation"]["aggregated"]
    p_val = float(agg["pythia_160m"][arm_key][metric]["mean"])
    g_val = float(agg["gpt2"][arm_key][metric]["mean"])
    return 0.5 * (p_val + g_val)


def _limits(low: float, high: float, values: Iterable[float], *, log: bool = False) -> tuple[float, float]:
    """Axis limits ``low`` and ``high``, moved outward where a plotted value would lie outside them.

    The limits were chosen for the registered runs. A value beyond one of them gets a margin of 5% of the range.
    """
    to, back = (math.log10, lambda x: 10.0**x) if log else (float, float)
    seen = [to(v) for v in values]
    a, b = to(low), to(high)
    lo, hi = min([a, *seen]), max([b, *seen])
    pad = 0.05 * (hi - lo)
    return (low if lo == a else back(lo - pad)), (high if hi == b else back(hi + pad))


def _ends(means: Iterable[float], sds: Iterable[float]) -> list[float]:
    """Ends of the error bars."""
    return [m + sign * s for m, s in zip(means, sds) for sign in (-1.0, 1.0)]


def plot_fig_c1_frontier(g3: dict[str, Any], g2: dict[str, Any], out_path: Path) -> Path:
    """Three-panel Suite C1 frontier: atom budget, retention-forgetting Pareto, held-out lift."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    a3 = g3["suite_c1"]["arms"]
    a2 = g2["suite_c1"]["arms"]

    # Panel A: Atom budget curve
    ax = axes[0]
    budget_keys = ["l1_radius_only_k8_rho100", "dyn_sae_m16", "dyn_sae_m64", "dyn_sae_m256"]
    budget_labels = ["8 fixed,\nlarger cap", "m=16", "m=64", "m=256"]
    xs = np.arange(len(budget_keys), dtype=float)
    g3_m, g3_s = zip(*(_stat_pair(a3[k], "final_avg_top1_t1_t6", 100.0) for k in budget_keys))
    g2_m, g2_s = zip(*(_stat_pair(a2[k], "final_avg_top1_t1_t6", 100.0) for k in budget_keys))

    ax.errorbar(
        xs - 0.05, g3_m, yerr=g3_s, fmt="-o", color=G3_COLOR, lw=1.7, ms=6.2,
        capsize=3.0, label="Gemma-3-1B",
    )
    ax.errorbar(
        xs + 0.05, g2_m, yerr=g2_s, fmt="-s", color=G2_COLOR, mfc="white", mew=1.6, lw=1.7, ms=6.2,
        capsize=3.0, label="Gemma-2-2B",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(budget_labels)
    ax.set_ylabel("Final top-1 accuracy, T1 to T6 (%)")
    ax.set_ylim(*_limits(18.0, 46.0, _ends(g3_m, g3_s) + _ends(g2_m, g2_s)))
    ax.set_title("(A) Atom budget", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Retention-forgetting Pareto frontier
    ax = axes[1]
    pareto_specs = [
        ("p3_ufr_adam", "p3_ufr_adam", "fixed span, 8 atoms", "#7F7F7F"),
        ("dyn_sae_m16", "dyn_sae_m16", "recruited span, m=16", "#9ECAE1"),
        ("dyn_sae_m64", "dyn_sae_m64", "recruited span, m=64", "#3182BD"),
        ("dyn_sae_m256", "dyn_sae_m256", "recruited span, m=256", "#08306B"),
        ("kv_free_r1_l17", "kv_free_r1_l20", "unconfined, rank 1", "#FDAE6B"),
        ("kv_free_r4_l17", "kv_free_r4_l20", "unconfined, rank 4", "#E6550D"),
        ("grace_codebook", "grace_codebook", "GRACE-style", "#31A354"),
        ("wise_dual_memory", "wise_dual_memory", "WISE-style", "#A1D99B"),
        ("p3_loreft_r4", "p3_loreft_r4", "LoReFT-style", "#756BB1"),
        ("p3_continual_olora_qv", "p3_continual_olora_qv", "O-LoRA", "#DE2D26"),
        ("p3_continual_lora_qv", "p3_continual_lora_qv", "LoRA", "#8C510A"),
    ]
    all_x: list[float] = []
    all_y: list[float] = []
    for k3, k2, _lbl, col in pareto_specs:
        x3 = max(1e-5, float(a3[k3]["final_forget_kl_t0_t5"]["mean"]))
        y3 = float(a3[k3]["final_avg_top1_t1_t6"]["mean"]) * 100.0
        x2 = max(1e-5, float(a2[k2]["final_forget_kl_t0_t5"]["mean"]))
        y2 = float(a2[k2]["final_avg_top1_t1_t6"]["mean"]) * 100.0
        all_x.extend([x3, x2])
        all_y.extend([y3, y2])
        ax.scatter([x3], [y3], s=68, marker="o", color=col, edgecolors=col, linewidths=1.1, zorder=4)
        ax.scatter([x2], [y2], s=68, marker="s", facecolors="white", edgecolors=col, linewidths=1.7, zorder=4)

    ax.set_xscale("log")
    xmin = 10 ** (math.floor(math.log10(min(all_x))) - 0.35)
    xmax = 10 ** (math.ceil(math.log10(max(all_x))) + 0.05)
    ax.set_xlim(xmin, max(xmax, 6.0))
    ax.set_ylim(*_limits(14.5, 45.5, all_y))
    ax.set_xlabel("Output change on T0 to T5 (KL, nats, log)")
    ax.set_ylabel("Final top-1 accuracy (%)")
    ax.set_title("(B) Retained accuracy and output change", loc="left", pad=8)

    # Panel C: Held-out test log-prob lift
    ax = axes[2]
    lift_specs = [
        ("dyn_sae_m16", "dyn_sae_m16", "span m=16"),
        ("dyn_sae_m64", "dyn_sae_m64", "span m=64"),
        ("dyn_sae_m256", "dyn_sae_m256", "span m=256"),
        ("kv_free_r1_l17", "kv_free_r1_l20", "unconf. r=1"),
        ("kv_free_r4_l17", "kv_free_r4_l20", "unconf. r=4"),
        ("grace_codebook", "grace_codebook", "GRACE-st."),
        ("wise_dual_memory", "wise_dual_memory", "WISE-st."),
        ("p3_loreft_r4", "p3_loreft_r4", "LoReFT-st."),
        ("p3_continual_olora_qv", "p3_continual_olora_qv", "O-LoRA"),
        ("p3_continual_lora_qv", "p3_continual_lora_qv", "LoRA"),
    ]
    lx = np.arange(len(lift_specs), dtype=float)
    w = 0.38
    l3_m, l3_s = zip(*(_stat_pair(a3[k3], "avg_current_lift_t1_t6") for k3, _, _ in lift_specs))
    l2_m, l2_s = zip(*(_stat_pair(a2[k2], "avg_current_lift_t1_t6") for _, k2, _ in lift_specs))

    ax.bar(
        lx - w / 2, l3_m, width=w, yerr=l3_s, color=G3_COLOR, edgecolor=G3_COLOR,
        capsize=2.2, error_kw={"lw": 0.9}, label="Gemma-3-1B",
    )
    ax.bar(
        lx + w / 2, l2_m, width=w, yerr=l2_s, color="white", edgecolor=G2_COLOR, linewidth=1.2,
        capsize=2.2, error_kw={"lw": 0.9}, label="Gemma-2-2B",
    )
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(lx)
    ax.set_xticklabels([lbl for _, _, lbl in lift_specs], rotation=52, ha="right")
    ax.set_ylabel("Test log-prob lift over base (nats)")
    ymin = min(min(m - s for m, s in zip(l3_m, l3_s)), min(m - s for m, s in zip(l2_m, l2_s))) - 0.3
    ymax = max(max(m + s for m, s in zip(l3_m, l3_s)), max(m + s for m, s in zip(l2_m, l2_s))) + 0.65
    ax.set_ylim(min(ymin, -3.2), max(ymax, 2.05))
    ax.set_title("(C) Held-out lift", loc="left", pad=8)
    ax.legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.02, 1.02))

    # Shared bottom legend for Panel B
    handles = [
        mlines.Line2D([], [], color="none", marker="o", ms=7, mfc=col, mec=col, label=lbl)
        for _, _, lbl, col in pareto_specs
    ]
    handles.append(mlines.Line2D([], [], color="none", marker="o", ms=7, mfc="black", mec="black", label="filled: Gemma-3-1B"))
    handles.append(mlines.Line2D([], [], color="none", marker="s", ms=7, mfc="white", mec="black", mew=1.5, label="hollow: Gemma-2-2B"))

    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.31, wspace=0.30)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.01), ncol=7, frameon=False, columnspacing=1.0, handletextpad=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig_c1_darkmatter(g3: dict[str, Any], g2: dict[str, Any], out_path: Path) -> Path:
    """Three-panel Suite C1 dark-matter geometry and 2x2 fluency factorial."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))
    dm3 = g3["suite_c1"]["dark_matter"]
    dm2 = g2["suite_c1"]["dark_matter"]

    # Panel A: Span alignment cos psi_m vs m
    ax = axes[0]
    ms = [8, 16, 64, 256]
    xs = np.array([math.log2(m) for m in ms])

    def _dm_series(dm_dict: dict[str, Any], arm: str) -> tuple[list[float], list[float], list[float]]:
        by_m = dm_dict[arm]["by_m"]
        means = [float(by_m[str(m)]["cos_psi"]["mean"]) for m in ms]
        sds = [float(by_m[str(m)]["cos_psi"].get("sd_ddof1", 0.0) or 0.0) for m in ms]
        nulls = [float(by_m[str(m)]["null_cos"]["mean"]) for m in ms]
        return means, sds, nulls

    sae3_m, sae3_s, null3 = _dm_series(dm3, "dyn_sae_m256")
    free3_m, free3_s, _ = _dm_series(dm3, "kv_free_r4_l17")
    sae2_m, sae2_s, null2 = _dm_series(dm2, "dyn_sae_m256")
    free2_m, free2_s, _ = _dm_series(dm2, "kv_free_r4_l20")
    gs38_m, gs38_s, _ = _dm_series(dm2, "kv_free_r4_vs_gs1_16k_l0_38")
    gs71_m, gs71_s, _ = _dm_series(dm2, "kv_free_r4_vs_gs1_16k_l0_71")

    l_null3, = ax.plot(xs, null3, ":", color=G3_COLOR, lw=1.1, label=r"isotropic $\sqrt{m/d}$, $d=1152$")
    l_null2, = ax.plot(xs, null2, ":", color=G2_COLOR, lw=1.1, label=r"isotropic $\sqrt{m/d}$, $d=2304$")
    l_f3 = ax.errorbar(xs, free3_m, yerr=free3_s, fmt="-o", color=G3_COLOR, lw=1.6, ms=5.5, capsize=2.5, label="unconfined r=4, Gemma-3-1B (16k JumpReLU)")
    l_f2 = ax.errorbar(xs, free2_m, yerr=free2_s, fmt="-s", color=G2_COLOR, mfc="white", mew=1.4, lw=1.5, ms=5.5, capsize=2.5, label="unconfined r=4, Gemma-2-2B (32k Matryoshka)")
    l_g38 = ax.errorbar(xs, gs38_m, yerr=gs38_s, fmt="--^", color="#E69597", mfc="white", mew=1.3, lw=1.3, ms=5.3, capsize=2.2, label="unconfined r=4, Gemma-2-2B (16k, L0=38)")
    l_g71 = ax.errorbar(xs, gs71_m, yerr=gs71_s, fmt=":v", color="#8B1E24", mfc="white", mew=1.3, lw=1.3, ms=5.3, capsize=2.2, label="unconfined r=4, Gemma-2-2B (16k, L0=71)")
    l_s3 = ax.errorbar(xs, sae3_m, yerr=sae3_s, fmt="-D", color="#0F3557", lw=1.7, ms=5.5, capsize=2.5, label="recruited span m=256, Gemma-3-1B")
    l_s2 = ax.errorbar(xs, sae2_m, yerr=sae2_s, fmt="--D", color="#7A1C1C", mfc="white", mew=1.4, lw=1.6, ms=5.5, capsize=2.5, label="recruited span m=256, Gemma-2-2B")

    ax.set_xticks(xs)
    ax.set_xticklabels([str(m) for m in ms])
    ax.set_xlabel("Number of recruited atoms m")
    ax.set_ylabel(r"Edit alignment $\cos\psi_m$")
    ax.set_ylim(0.0, 1.06)
    ax.set_title("(A) Share of the edit in the span", loc="left", pad=8)

    # Panel B & C: 48-token repetition and blind fluency pass
    arm_specs = [
        ("dyn_sae_m256", "dyn_sae_m256", "span"),
        ("dyn_sae_m256_decay", "dyn_sae_m256_decay", "span,\ndecay"),
        ("kv_free_r4_l17", "kv_free_r4_l20", "unconfined"),
        ("kv_free_r4_decay", "kv_free_r4_decay", "unconfined,\ndecay"),
    ]
    bx = np.arange(len(arm_specs), dtype=float)
    w = 0.36

    ax_b = axes[1]
    rep3_g3 = [_blind_avg(g3, k3, "rep3_on") for k3, _, _ in arm_specs]
    rep3_g2 = [_blind_avg(g2, k2, "rep3_on") for _, k2, _ in arm_specs]
    base_rep3_g3 = _blind_avg(g3, "base", "rep3_on")
    base_rep3_g2 = _blind_avg(g2, "base", "rep3_on")

    ax_b.bar(bx - w / 2, rep3_g3, width=w, color=G3_COLOR, edgecolor=G3_COLOR, label="Gemma-3-1B")
    ax_b.bar(bx + w / 2, rep3_g2, width=w, color="white", edgecolor=G2_COLOR, linewidth=1.3, label="Gemma-2-2B")
    ax_b.axhline(base_rep3_g3, color=G3_COLOR, ls="--", lw=1.1)
    ax_b.axhline(base_rep3_g2, color=G2_COLOR, ls="--", lw=1.1)
    ax_b.set_xticks(bx)
    ax_b.set_xticklabels([lbl for _, _, lbl in arm_specs])
    ax_b.set_ylabel("On-topic repeated trigram rate")
    ax_b.set_ylim(0.0, max(max(rep3_g3), max(rep3_g2)) * 1.22)
    ax_b.set_title("(B) 48-token repetition", loc="left", pad=8)
    ax_b.legend(frameon=False, loc="upper left")

    ax_c = axes[2]
    pass_g3 = [_blind_avg(g3, k3, "blind_fluency_pass_rate") * 100.0 for k3, _, _ in arm_specs]
    pass_g2 = [_blind_avg(g2, k2, "blind_fluency_pass_rate") * 100.0 for _, k2, _ in arm_specs]
    base_pass_g3 = _blind_avg(g3, "base", "blind_fluency_pass_rate") * 100.0
    base_pass_g2 = _blind_avg(g2, "base", "blind_fluency_pass_rate") * 100.0

    ax_c.bar(bx - w / 2, pass_g3, width=w, color=G3_COLOR, edgecolor=G3_COLOR)
    ax_c.bar(bx + w / 2, pass_g2, width=w, color="white", edgecolor=G2_COLOR, linewidth=1.3)
    ax_c.axhline(base_pass_g3, color=G3_COLOR, ls="--", lw=1.1)
    ax_c.axhline(base_pass_g2, color=G2_COLOR, ls="--", lw=1.1)
    ax_c.text(0.03, 0.96, "dashed: unedited model", transform=ax_c.transAxes, va="top", fontsize=8.5)
    ax_c.set_xticks(bx)
    ax_c.set_xticklabels([lbl for _, _, lbl in arm_specs])
    ax_c.set_ylabel("Completions that pass (%)")
    ax_c.set_ylim(*_limits(0.0, 94.0, [*pass_g3, *pass_g2]))
    ax_c.set_title("(C) Fluency check", loc="left", pad=8)

    handles_a = [l_null3, l_null2, l_f3, l_f2, l_g38, l_g71, l_s3, l_s2]
    labels_a = [h.get_label() for h in handles_a]
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.29, wspace=0.28)
    fig.legend(handles_a, labels_a, loc="lower center", bbox_to_anchor=(0.50, 0.01), ncol=4, frameon=False, columnspacing=1.1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig_c2_stress(g3: dict[str, Any], g2: dict[str, Any], out_path: Path) -> Path:
    """Four-panel Suite C2 twelve-task adversarial stress & N=6->12->16 scaling probe."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6))
    a3 = g3["suite_c2"]["arms"]
    a2 = g2["suite_c2"]["arms"]

    # Panel A: Twelve-task retention horizontal bars
    ax = axes[0, 0]
    c2_bar_specs = [
        ("dyn_sae_m256_hybrid", "span m=256, hybrid key"),
        ("pure_lda_key", "same values, LDA key"),
        ("pure_sae_soft_key", "same values, SAE key"),
        ("grace_tight_key", "same values, tight ball key"),
        ("grace_loose_key", "same values, loose ball key"),
        ("kv_free_r4_hybrid", "unconfined r=4, hybrid key"),
        ("grace_codebook", "GRACE-style memory, tight"),
        ("grace_codebook_loose", "GRACE-style memory, loose"),
        ("wise_dual_memory", "WISE-style memory"),
        ("loreft_r4", "LoReFT-style, rank 4"),
        ("continual_olora_qv", "O-LoRA"),
        ("continual_lora_qv", "LoRA"),
    ]
    ys = np.arange(len(c2_bar_specs), dtype=float)
    h = 0.37
    t3_m, t3_s = zip(*(_stat_pair(a3[k], "final_avg_top1_t1_t12", 100.0) for k, _ in c2_bar_specs))
    t2_m, t2_s = zip(*(_stat_pair(a2[k], "final_avg_top1_t1_t12", 100.0) for k, _ in c2_bar_specs))

    ax.barh(ys - h / 2, t3_m, height=h, xerr=t3_s, color=G3_COLOR, edgecolor=G3_COLOR, capsize=2.0, error_kw={"lw": 0.9}, label="Gemma-3-1B")
    ax.barh(ys + h / 2, t2_m, height=h, xerr=t2_s, color="white", edgecolor=G2_COLOR, linewidth=1.1, capsize=2.0, error_kw={"lw": 0.9}, label="Gemma-2-2B")
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl in c2_bar_specs], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(*_limits(10.0, 35.5, _ends(t3_m, t3_s) + _ends(t2_m, t2_s)))
    ax.set_xlabel("Step-T12 final top-1 accuracy, T1 to T12 (%)")
    ax.set_title("(A) Twelve-task retention", loc="left", pad=8)
    ax.legend(frameon=False, loc="lower right")

    # Panel B: Paraphrase transfer versus near-miss KL
    ax = axes[0, 1]
    scatter_specs = [
        ("dyn_sae_m256_hybrid", "span m=256, hybrid", "#08306B"),
        ("pure_lda_key", "LDA key", "#6BAED6"),
        ("pure_sae_soft_key", "SAE key", "#9E6BBF"),
        ("grace_loose_key", "loose ball key", "#74C476"),
        ("grace_codebook_loose", "GRACE-style, loose", "#238B45"),
        ("kv_free_r4_hybrid", "unconfined, hybrid", "#E6550D"),
        ("wise_dual_memory", "WISE-style", "#A1D99B"),
        ("loreft_r4", "LoReFT-style", "#756BB1"),
        ("continual_olora_qv", "O-LoRA", "#DE2D26"),
        ("continual_lora_qv", "LoRA", "#8C510A"),
    ]
    shown: list[tuple[float, float]] = []
    for k, lbl, col in scatter_specs:
        x3 = float(a3[k]["near_miss_kl"]["mean"])
        y3 = float(a3[k]["para_top1"]["mean"]) * 100.0
        x2 = float(a2[k]["near_miss_kl"]["mean"])
        y2 = float(a2[k]["para_top1"]["mean"]) * 100.0
        shown += [xy for xy in ((x3, y3), (x2, y2)) if xy[0] > 0]
        if x3 > 0:
            ax.scatter([x3], [y3], s=58, marker="o", color=col, edgecolors=col, linewidths=1.0, zorder=4)
        if x2 > 0:
            ax.scatter([x2], [y2], s=58, marker="s", facecolors="white", edgecolors=col, linewidths=1.6, zorder=4)

    ax.axvline(0.025, color="black", ls="--", lw=1.0)
    ax.text(0.027, 13.7, "registered\nnear-miss KL target", fontsize=8.0, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(*_limits(0.020, 2.7, [x for x, _ in shown], log=True))
    ax.set_ylim(*_limits(13.0, 29.0, [y for _, y in shown]))
    ax.set_xlabel("KL on 96 near-miss prompts (nats, log)")
    ax.set_ylabel("Unseen-paraphrase top-1 (%)")
    ax.set_title("(B) Paraphrases and near-misses", loc="left", pad=8)
    leg_b = [
        mlines.Line2D([], [], color="none", marker="o", ms=6, mfc=col, mec=col, label=lbl)
        for _, lbl, col in scatter_specs
    ]
    ax.legend(handles=leg_b, frameon=False, ncol=2, loc="upper right", fontsize=7.6, handletextpad=0.3, columnspacing=0.8)

    # Panel C & D: N=6 -> 12 -> 16 scaling probe
    r3 = g3["suite_c2"]["n16_scaling_probe"]["routers"]
    r2 = g2["suite_c2"]["n16_scaling_probe"]["routers"]
    router_specs = [
        ("hybrid_t0", "hybrid key", "#08306B"),
        ("pure_sae_soft", "SAE key", "#9E6BBF"),
        ("pure_lda_t0", "LDA key", "#6BAED6"),
        ("grace_tight", "tight ball key", "#74C476"),
        ("grace_loose", "loose ball key", "#238B45"),
    ]
    ns = [6, 12, 16]
    n_keys = ["N6", "N12", "N16"]

    ax_c = axes[1, 0]
    ax_d = axes[1, 1]
    for rk, lbl, col in router_specs:
        rec3 = [float(r3[rk][nk]["para_route_recall"]) for nk in n_keys]
        rec2 = [float(r2[rk][nk]["para_route_recall"]) for nk in n_keys]
        fp3 = [float(r3[rk][nk]["near_miss_fp"]) for nk in n_keys]
        fp2 = [float(r2[rk][nk]["near_miss_fp"]) for nk in n_keys]

        ax_c.plot(ns, rec3, "-o", color=col, lw=1.5, ms=5.0)
        ax_c.plot(ns, rec2, "--s", color=col, mfc="white", mew=1.3, lw=1.4, ms=5.0)
        ax_d.plot(ns, fp3, "-o", color=col, lw=1.5, ms=5.0)
        ax_d.plot(ns, fp2, "--s", color=col, mfc="white", mew=1.3, lw=1.4, ms=5.0)

    ax_c.set_xticks(ns)
    ax_c.set_xlabel("Number of stored task keys N")
    ax_c.set_ylabel("Paraphrase route recall")
    probe = [r[rk][nk] for r in (r3, r2) for rk, _, _ in router_specs for nk in n_keys]
    ax_c.set_ylim(*_limits(0.35, 0.80, [float(p["para_route_recall"]) for p in probe]))
    ax_c.set_title("(C) Router recall as N grows", loc="left", pad=8)

    ax_d.set_xticks(ns)
    ax_d.set_xlabel("Number of stored task keys N")
    ax_d.set_ylabel("Near-miss false-trigger rate")
    ax_d.set_ylim(*_limits(0.0, 0.30, [float(p["near_miss_fp"]) for p in probe]))
    ax_d.set_title("(D) Near-miss false triggers", loc="left", pad=8)
    leg_d = [mlines.Line2D([], [], color=col, lw=1.8, label=lbl) for _, lbl, col in router_specs]
    leg_d.append(mlines.Line2D([], [], color="black", ls="-", marker="o", ms=5, lw=1.5, label="Gemma-3-1B"))
    leg_d.append(mlines.Line2D([], [], color="black", ls="--", marker="s", mfc="white", mew=1.3, ms=5, lw=1.5, label="Gemma-2-2B"))
    ax_d.legend(handles=leg_d, frameon=False, ncol=2, loc="upper left", fontsize=8.0, columnspacing=0.9)

    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_fig_c3_sharedbank(g3: dict[str, Any], g2: dict[str, Any], out_path: Path) -> Path:
    """Three-panel Suite C3 unfrozen shared-bank comparison across topologies and optimizers."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    a3 = g3["suite_c3"]["arms"]
    a2 = g2["suite_c3"]["arms"]

    specs = [
        ("shared_ufr_adam", "Block\nAdam"),
        ("shared_ufr_momsgd", "Block\nSGD-m"),
        ("shared_randsparse_adam", "Rand.\nAdam"),
        ("shared_randsparse_momsgd", "Rand.\nSGD-m"),
        ("shared_dense_adam", "Dense\nAdam"),
        ("shared_dense_momsgd", "Dense\nSGD-m"),
    ]
    xs = np.arange(len(specs), dtype=float)
    w = 0.37

    # Panel A: Retained accuracy
    ax = axes[0]
    m3, s3 = zip(*(_stat_pair(a3[k], "final_avg_top1_t1_t6", 100.0) for k, _ in specs))
    m2, s2 = zip(*(_stat_pair(a2[k], "final_avg_top1_t1_t6", 100.0) for k, _ in specs))
    ax.bar(xs - w / 2, m3, width=w, yerr=s3, color=G3_COLOR, edgecolor=G3_COLOR, capsize=2.3, error_kw={"lw": 0.9}, label="Gemma-3-1B")
    ax.bar(xs + w / 2, m2, width=w, yerr=s2, color="white", edgecolor=G2_COLOR, linewidth=1.2, capsize=2.3, error_kw={"lw": 0.9}, label="Gemma-2-2B")
    for sep in (1.5, 3.5):
        ax.axvline(sep, color="#D0D0D0", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in specs])
    ax.set_ylabel("Final top-1, T1 to T6 (%)")
    ax.set_ylim(*_limits(0.0, 46.0, _ends(m3, s3) + _ends(m2, s2)))
    ax.set_title("(A) Retained accuracy", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Forgetting KL (log scale)
    ax = axes[1]
    f3, fs3 = zip(*(_stat_pair(a3[k], "final_forget_kl_t0_t5") for k, _ in specs))
    f2, fs2 = zip(*(_stat_pair(a2[k], "final_forget_kl_t0_t5") for k, _ in specs))
    # Clamp lower errorbar above log-floor so symmetric SD bars never cross 0
    low_floor = 0.25
    err3_lo = [min(sd, max(0.0, val - low_floor * 1.02)) for val, sd in zip(f3, fs3)]
    err2_lo = [min(sd, max(0.0, val - low_floor * 1.02)) for val, sd in zip(f2, fs2)]
    ax.bar(xs - w / 2, f3, width=w, yerr=[err3_lo, fs3], color=G3_COLOR, edgecolor=G3_COLOR, capsize=2.3, error_kw={"lw": 0.9})
    ax.bar(xs + w / 2, f2, width=w, yerr=[err2_lo, fs2], color="white", edgecolor=G2_COLOR, linewidth=1.2, capsize=2.3, error_kw={"lw": 0.9})
    for sep in (1.5, 3.5):
        ax.axvline(sep, color="#D0D0D0", lw=0.8)
    ax.set_yscale("log")
    lowest = min(*f3, *f2)
    ax.set_ylim(low_floor if lowest > low_floor else 0.8 * lowest, max(*(v + s for v, s in zip(f3 + f2, fs3 + fs2)), 7.2) * 1.15)
    ax.set_yticks([0.3, 0.5, 1.0, 2.0, 5.0])
    ax.set_yticklabels(["0.3", "0.5", "1", "2", "5"])
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in specs])
    ax.set_ylabel("Output change, T0 to T5 (KL, nats, log)")
    ax.set_title("(B) Output change on earlier skills", loc="left", pad=8)

    # Panel C: Backward transfer
    ax = axes[2]
    b3, bs3 = zip(*(_stat_pair(a3[k], "final_bwt_top1_t0_t5") for k, _ in specs))
    b2, bs2 = zip(*(_stat_pair(a2[k], "final_bwt_top1_t0_t5") for k, _ in specs))
    ax.bar(xs - w / 2, b3, width=w, yerr=bs3, color=G3_COLOR, edgecolor=G3_COLOR, capsize=2.3, error_kw={"lw": 0.9})
    ax.bar(xs + w / 2, b2, width=w, yerr=bs2, color="white", edgecolor=G2_COLOR, linewidth=1.2, capsize=2.3, error_kw={"lw": 0.9})
    ax.axhline(0.0, color="black", lw=0.8)
    for sep in (1.5, 3.5):
        ax.axvline(sep, color="#D0D0D0", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in specs])
    ax.set_ylabel("Backward transfer, top-1")
    ax.set_ylim(*_limits(-0.28, 0.008, _ends(b3, bs3) + _ends(b2, bs2)))
    ax.set_title("(C) Backward transfer", loc="left", pad=8)

    fig.tight_layout(w_pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def collect_cross_model_arms(
    g3: dict[str, Any], g2: dict[str, Any]
) -> list[dict[str, Any]]:
    """Collect the 31 matched non-decay arms spanning Suites C1, C2, and C3.

    ``exchanged`` marks the five arms of Suite C2 whose keys were exchanged after training. Their KL is the
    divergence from the arm with the original key, not from the arm's own output after each task.
    """
    rows: list[dict[str, Any]] = []
    for k3 in g3["suite_c1"]["arms"]:
        if k3.endswith("_decay"):
            continue
        k2 = k3.replace("_l17", "_l20")
        if k2 not in g2["suite_c1"]["arms"]:
            continue
        s3 = g3["suite_c1"]["arms"][k3]
        s2 = g2["suite_c1"]["arms"][k2]
        rows.append(
            {
                "suite": "c1",
                "arm_g3": k3,
                "arm_g2": k2,
                "acc_g3": float(s3["final_avg_top1_t1_t6"]["mean"]) * 100.0,
                "acc_g2": float(s2["final_avg_top1_t1_t6"]["mean"]) * 100.0,
                "fkl_g3": float(s3["final_forget_kl_t0_t5"]["mean"]),
                "fkl_g2": float(s2["final_forget_kl_t0_t5"]["mean"]),
            }
        )
    for k in g3["suite_c2"]["arms"]:
        if k.endswith("_decay") or k not in g2["suite_c2"]["arms"]:
            continue
        s3 = g3["suite_c2"]["arms"][k]
        s2 = g2["suite_c2"]["arms"][k]
        f3 = s3.get("final_forget_kl_t1_t11", s3.get("router_swap_kl_vs_hybrid_diag"))
        f2 = s2.get("final_forget_kl_t1_t11", s2.get("router_swap_kl_vs_hybrid_diag"))
        rows.append(
            {
                "suite": "c2",
                "arm_g3": k,
                "arm_g2": k,
                "acc_g3": float(s3["final_avg_top1_t1_t12"]["mean"]) * 100.0,
                "acc_g2": float(s2["final_avg_top1_t1_t12"]["mean"]) * 100.0,
                "fkl_g3": float(f3["mean"]),
                "fkl_g2": float(f2["mean"]),
                "exchanged": "final_forget_kl_t1_t11" not in s3,
            }
        )
    for k in g3["suite_c3"]["arms"]:
        if k not in g2["suite_c3"]["arms"]:
            continue
        s3 = g3["suite_c3"]["arms"][k]
        s2 = g2["suite_c3"]["arms"][k]
        rows.append(
            {
                "suite": "c3",
                "arm_g3": k,
                "arm_g2": k,
                "acc_g3": float(s3["final_avg_top1_t1_t6"]["mean"]) * 100.0,
                "acc_g2": float(s2["final_avg_top1_t1_t6"]["mean"]) * 100.0,
                "fkl_g3": float(s3["final_forget_kl_t0_t5"]["mean"]),
                "fkl_g2": float(s2["final_forget_kl_t0_t5"]["mean"]),
            }
        )
    return rows


def _rank_correlations(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Spearman correlation between the models of final accuracy and of output change over the given arms.

    Without p values: the arms are not independent, since several are variants of one method or share trained values.
    """
    return {
        f"{name}_spearman_rho": float(spearmanr([r[f"{name}_g3"] for r in rows], [r[f"{name}_g2"] for r in rows]).statistic)
        for name in ("acc", "fkl")
    }


def plot_fig_cross_model(
    g3: dict[str, Any], g2: dict[str, Any], out_path: Path
) -> tuple[Path, dict[str, float]]:
    """Two-panel cross-model arm-level replication scatter across all 31 matched arms."""
    _apply_style()
    rows = collect_cross_model_arms(g3, g2)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    suite_styles = [
        ("c1", "Six-task frontier", "#1F77B4"),
        ("c2", "Twelve-task stress", "#FF7F0E"),
        ("c3", "Shared bank", "#2CA02C"),
    ]

    def _scatter(ax: plt.Axes, xy: Any) -> None:
        """One marker per arm at ``xy(row)``: filled, or hollow if the keys were exchanged after training."""
        for sk, lbl, col in suite_styles:
            sub = [r for r in rows if r["suite"] == sk]
            filled = [xy(r) for r in sub if not r.get("exchanged")]
            hollow = [xy(r) for r in sub if r.get("exchanged")]
            ax.scatter(*zip(*filled), s=46, color=col, edgecolors="white", linewidths=0.7, label=lbl, zorder=4)
            if hollow:
                ax.scatter(
                    *zip(*hollow), s=36, facecolors="white", edgecolors=col, linewidths=1.5, label=f"{lbl}, keys exchanged", zorder=5
                )

    # Panel A: Final accuracy
    ax = axes[0]
    _scatter(ax, lambda r: (r["acc_g3"], r["acc_g2"]))
    ends = _limits(12.0, 45.0, [r[k] for r in rows for k in ("acc_g3", "acc_g2")])
    ax.plot(ends, ends, "--", color="#7F7F7F", lw=1.0, zorder=2)
    ax.set_xlim(*ends)
    ax.set_ylim(*ends)
    ax.set_xlabel("Gemma-3-1B: Final top-1 accuracy (%)")
    ax.set_ylabel("Gemma-2-2B: Final top-1 accuracy (%)")
    ax.set_title("(A) Final accuracy per arm", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Forgetting KL (log-log)
    ax = axes[1]
    _scatter(ax, lambda r: (max(1e-5, r["fkl_g3"]), max(1e-5, r["fkl_g2"])))
    ends = _limits(1e-5, 12.0, [max(1e-5, r[k]) for r in rows for k in ("fkl_g3", "fkl_g2")], log=True)
    ax.plot([1e-5, 10.0], [1e-5, 10.0], "--", color="#7F7F7F", lw=1.0, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*ends)
    ax.set_ylim(*ends)
    ax.set_xlabel("Gemma-3-1B: output change (KL, nats)")
    ax.set_ylabel("Gemma-2-2B: output change (KL, nats)")
    ax.set_title("(B) Output change per arm (log)", loc="left", pad=8)

    stats = {"n_arms": float(len(rows)), **_rank_correlations(rows)}
    own = [r for r in rows if not r.get("exchanged")]
    stats["n_arms_own_kl"] = float(len(own))
    stats.update({f"{k}_own_kl": v for k, v in _rank_correlations(own).items()})
    # Suites C1 and C3 report the same quantity (T0 to T5); Suite C2 reports another one (T1 to T11).
    for sk, kinds in (("c1", ("c1",)), ("c2", ("c2",)), ("c3", ("c3",)), ("c1c3", ("c1", "c3"))):
        sub = [r for r in own if r["suite"] in kinds]
        stats[f"n_arms_{sk}"] = float(len(sub))
        stats.update({f"{k}_{sk}": v for k, v in _rank_correlations(sub).items()})

    fig.tight_layout(w_pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, stats


def replot_all(gemma3_dir: Path, gemma2_dir: Path, out_dir: Path) -> tuple[list[Path], dict[str, float]]:
    g3 = load_summary(gemma3_dir)
    g2 = load_summary(gemma2_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_fig_c1_frontier(g3, g2, out_dir / "fig_c1_frontier.png"),
        plot_fig_c1_darkmatter(g3, g2, out_dir / "fig_c1_darkmatter.png"),
        plot_fig_c2_stress(g3, g2, out_dir / "fig_c2_stress.png"),
        plot_fig_c3_sharedbank(g3, g2, out_dir / "fig_c3_sharedbank.png"),
    ]
    cross_path, stats = plot_fig_cross_model(g3, g2, out_dir / "fig_cross_model.png")
    paths.append(cross_path)
    return paths, stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--gemma3-dir",
        type=Path,
        default=PKG_ROOT / "outputs/paper4/p4_gemma3_1b",
        help="Completed Gemma-3-1B Paper 4 run directory holding summary.json.",
    )
    p.add_argument(
        "--gemma2-dir",
        type=Path,
        default=PKG_ROOT / "outputs/paper4/p4_gemma2_2b",
        help="Completed Gemma-2-2B Paper 4 run directory holding summary.json.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=PKG_ROOT / "outputs/paper4/manuscript_figures",
        help="Destination folder for the five manuscript PNGs.",
    )
    args = p.parse_args(argv)
    paths, stats = replot_all(args.gemma3_dir, args.gemma2_dir, args.output_dir)
    for path in paths:
        print(f"wrote {path}")
    print("Spearman correlation between the models (descriptive; the arms are not independent):")
    for label, n_key, tail in (
        ("all arms, five of which repeat trained values behind exchanged keys", "n_arms", ""),
        ("arms whose output change is their own (two KL quantities pooled)", "n_arms_own_kl", "_own_kl"),
        ("of these, six-task suite and shared bank (T0 to T5)", "n_arms_c1c3", "_c1c3"),
        ("of these, six-task suite", "n_arms_c1", "_c1"),
        ("of these, twelve-task suite", "n_arms_c2", "_c2"),
        ("of these, shared bank", "n_arms_c3", "_c3"),
    ):
        acc, fkl = (stats[f"{k}_spearman_rho{tail}"] for k in ("acc", "fkl"))
        print(f"  {label} (n={int(stats[n_key])}): final accuracy {acc:.3f}, output change {fkl:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

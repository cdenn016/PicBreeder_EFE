r"""The measurement paper's figure of what is compared: pictures and wirings of one network and of its comparison graphs.

The bred network is the one of the 150 whose composite over its rewirings lies nearest the median of the 150, and the
searched network the one of the 50 nearest the median of the searches, so that neither was chosen by eye. Its rewiring
and neutral growth are the first stored draw of each, its degree-preserving rewiring the first of run M2, and its
picture-matched rewiring the first of run M6. Weights are not drawn. Under each picture stands the share of distinct
maps per live unit of the graph's own, as the paper counts it.

The stored genomes are networks of the human archive, which is not redistributed; this script reads them from the
result folders and writes only pictures and wirings.

Usage: python make_network_figure.py --out <figures folder> [--root <checkout that holds outputs/>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "scripts", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID  # noqa: E402
from efe_picbreeder.cppn.genome import NodeKind  # noqa: E402
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN  # noqa: E402
from efe_picbreeder.diagnostics.one_count_rule import count_maps, image_maps, shares  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer  # noqa: E402

PAPER1 = Path("outputs") / "paper1"
INK, MUTED, EDGE = "#191919", "#666666", "#9a9a9a"
# Okabe-Ito colors, with the marker shape as the second code.
STYLE: dict[str, tuple[str, str, str]] = {
    "gaussian": ("Gaussian", "#0072B2", "o"),
    "sin": ("sine", "#D55E00", "s"),
    "cos": ("cosine", "#E69F00", "D"),
    "tanh": ("tanh", "#009E73", "^"),
    "sigmoid": ("sigmoid", "#CC79A7", "v"),
    "abs": ("absolute value", "#56B4E9", "P"),
    "identity": ("identity", "#ffffff", "o"),
}
NAME_OF = {i: name for name, i in ACTIVATION_NAME_TO_ID.items()}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def nearest_median(values: Mapping[str, float]) -> str:
    median = float(np.median(list(values.values())))
    return min(sorted(values), key=lambda k: abs(values[k] - median))


def _composite(entry: Any) -> float:
    return float(entry["rewirings"] if isinstance(entry, Mapping) else entry)


def layout(genome: Genome) -> tuple[dict[int, tuple[float, float]], list[tuple[int, int]]]:
    """Node positions by longest path from the inputs, inputs at the bottom and outputs on top, and the enabled edges."""
    edges = [(c.in_id, c.out_id) for c in genome.enabled_connections()]
    before: dict[int, list[int]] = {n: [] for n in genome.nodes}
    for a, b in edges:
        before[b].append(a)
    depth: dict[int, int] = {}

    def _depth(n: int) -> int:
        if n not in depth:
            depth[n] = 0 if genome.nodes[n].kind == NodeKind.INPUT or not before[n] else 1 + max(_depth(a) for a in before[n])
        return depth[n]

    for n in genome.nodes:
        _depth(n)
    # Hidden units that neither receive nor send a connection are not part of the wiring.
    used = {n for e in edges for n in e} | {n for n, g in genome.nodes.items() if g.kind != NodeKind.HIDDEN}
    top = 1 + max(depth[n] for n in used if genome.nodes[n].kind != NodeKind.OUTPUT)
    for n in used:
        if genome.nodes[n].kind == NodeKind.OUTPUT:
            depth[n] = max(top, depth[n])
    top = max(depth[n] for n in used)
    levels: dict[int, list[int]] = {}
    for n in sorted(used):
        levels.setdefault(depth[n], []).append(n)
    x: dict[int, float] = {}
    for level in sorted(levels):
        nodes = levels[level]
        if level > 0:  # order by the mean position of the sources, which keeps most edges short
            nodes = sorted(nodes, key=lambda n: (np.mean([x[a] for a in before[n] if a in x]) if before[n] else 0.5, n))
        for i, n in enumerate(nodes):
            x[n] = (i + 0.5) / len(nodes)
    return {n: (x[n], depth[n] / top) for n in used}, [(a, b) for a, b in edges if a in used and b in used]


def draw_wiring(ax: Any, genome: Genome) -> None:
    pos, edges = layout(genome)
    for a, b in edges:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=EDGE, lw=0.35, alpha=0.7, zorder=1)
    for n, (px, py) in pos.items():
        node = genome.nodes[n]
        if node.kind == NodeKind.INPUT:
            ax.plot(px, py, "s", ms=3.4, color=MUTED, mec="none", zorder=2)
            continue
        _, color, marker = STYLE[NAME_OF[node.activation_id]]
        edge = INK if node.kind == NodeKind.OUTPUT else (MUTED if color == "#ffffff" else "white")
        ax.plot(px, py, marker, ms=4.0, color=color, mec=edge, mew=0.7 if node.kind == NodeKind.OUTPUT else 0.45, zorder=3)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")


def picture_and_share(genome: Genome, renderer: CPPNRenderer) -> tuple[np.ndarray, float]:
    canonical = canonicalize_for_renderer(genome)
    image = renderer.render_batch([canonical], render_size=224)[0].float().clamp(0, 1).permute(1, 2, 0).numpy()
    model = LayerizedCPPN(canonical, renderer)
    counts = count_maps(image_maps(model, renderer, canonical, render_size=112))
    return image, shares(counts)["own_live_1e-3"]


def _renderer(sample: Mapping[str, Any]) -> CPPNRenderer:
    return CPPNRenderer(CPPNConfig(**{**sample["settings"]["cppn"], "render_size": 112}), device="cpu")


def _searched_renderer() -> CPPNRenderer:
    import run_knn_clone_control as knn
    import run_searched_network_control as m1

    cfg = knn.build_cfg(knn.ALL_ARMS[m1.ARM], 30001, exp_name=m1.ARM, **m1.RULE_BUDGET).cppn
    return CPPNRenderer(cfg, device="cpu")


def panels(root: Path) -> list[tuple[str, Genome, CPPNRenderer]]:
    bred_dir = root / PAPER1 / "human_bred_control"
    sample = _json(bred_dir / "sample.json")
    composite = {k: _composite(v) for k, v in _json(bred_dir / "analysis.json")["composite_by_network"].items()}
    chosen = nearest_median(composite)
    net = next(n for n in sample["networks"] if n["id"] == chosen)
    degree = next(n for n in _json(root / PAPER1 / "m2_degree_rewirings" / "degrees.json")["networks"] if n["id"] == chosen)
    matched = next(n for n in _json(root / PAPER1 / "m6_picture_matched_rewirings" / "matched.json")["networks"] if n["id"] == chosen)
    m1 = root / PAPER1 / "m1_selector_searches"
    searched = nearest_median({k: _composite(v) for k, v in _json(m1 / "analysis.json")["composite_by_network"].items()})
    found = next(n for n in _json(m1 / "sample.json")["networks"] if n["id"] == searched)
    bred_renderer = _renderer(sample)
    print(f"bred network {chosen}, composite {composite[chosen]:+.3f}; searched network {searched}")
    return [
        ("bred by people", Genome.from_dict(net["genome"]), bred_renderer),
        ("rewiring", Genome.from_dict(net["rewirings"][0]), bred_renderer),
        ("degree-preserving\nrewiring", Genome.from_dict(degree["rewirings"][0]), bred_renderer),
        ("picture-matched\nrewiring", Genome.from_dict(matched["matched"][0]), bred_renderer),
        ("neutral growth", Genome.from_dict(net["growths"][0]), bred_renderer),
        ("from a search", Genome.from_dict(found["genome"]), _searched_renderer()),
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    torch.set_num_threads(2)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 8, "pdf.fonttype": 42})
    found = panels(args.root)
    fig, axes = plt.subplots(2, len(found), figsize=(6.5, 3.0), gridspec_kw={"height_ratios": [1.0, 1.25]})
    for k, (title, genome, renderer) in enumerate(found):
        image, share = picture_and_share(genome, renderer)
        top, bottom = axes[0][k], axes[1][k]
        top.imshow(image, interpolation="antialiased")
        top.set_xticks([])
        top.set_yticks([])
        for side in top.spines.values():
            side.set_linewidth(0.5)
            side.set_color(MUTED)
        top.set_title(title, fontsize=7.6, color=INK, linespacing=1.0)
        top.set_xlabel(f"share ${share:.2f}$", fontsize=7.2, color=INK, labelpad=2)
        draw_wiring(bottom, genome)
    handles = [matplotlib.lines.Line2D([], [], ls="none", marker=marker, ms=4.4, color=color,
                                       mec=MUTED if color == "#ffffff" else "white", mew=0.5, label=label)
               for label, color, marker in STYLE.values()]
    handles.append(matplotlib.lines.Line2D([], [], ls="none", marker="s", ms=3.6, color=MUTED, mec="none", label="input"))
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=6.6, handletextpad=0.1, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.5, h_pad=1.1)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "fig_networks.pdf", dpi=300)
    fig.savefig(args.out / "fig_networks.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()

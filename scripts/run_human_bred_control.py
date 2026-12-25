r"""Human-bred networks against rewirings and neutral growths of their own parts (Paper 1, protocol 8, stage 1).

Specification: section 8 of ``docs/hypotheses_2026-12-21_protocols.md`` with the paragraph "Fixed on 22 December".

Stage ``sample`` imports the archive (:mod:`efe_picbreeder.cppn.picbreeder_archive`), draws one network per founding
root with 10 to 40 hidden nodes and gives each three rewirings (:func:`matched_marginal_random_genome` with shuffled
biases and the edge-swap fallback), three neutral growths (:func:`neutral_growth_genome`) and three graphs of the
paper's random generator (cell ``r1`` of the stored positive control). It renders pictures and measures depths, and
writes ``sample.json``, which stage 2 of the protocol (``run_cyclic_forgetting.py``) reads as well.

Stage ``audit`` measures the five proxies of the stored control on all of them, without twins. Stage ``analyze``
prints the checks and then the outcome. For proxy vector $m$, signed toward reuse, network $i$ and null draws $r_{ij}$,

$$ z_i = \frac{m_i - \bar r_i}{s}, \qquad s^2 = \frac{\sum_{ij} (r_{ij} - \bar r_i)^2}{\sum_i (J_i - 1)}, $$

taken per component, and the composite is the mean of $z_i$ over four components: the mean of the two novel-map shares,
symmetry energy, straightness and jitter. Refuted if the upper 95% limit of the composite against rewirings lies below
+0.20, else supported if the lower limit lies above zero. "Registers breeding" also needs a lower limit above zero
against the growths; otherwise the lead is reported as "registers growth".

Every network is one file under ``<output-dir>/units``. ``--resume`` reuses files whose fingerprint matches, so that
``--n 300 --resume`` extends a finished run of 150, whose networks are the first 150 of the larger sample. Units also
state how they count live units (``LIVE_UNIT_RULE``); those of the stored run of 22 December do not and used an earlier
rule, so that they can be analyzed again, but no new units are added to them.
``--dry-run`` checks the inputs and prints the plan. A failed check 1, 2 or 3 stops the run before the audit of the
sample unless ``--go-on`` is given; the verdict line then names it.

``sample.json`` holds networks of the archive, whose license forbids redistribution. The script therefore writes a
``.gitignore`` for it into the output folder.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def _early_threads(argv: list[str], default: int = 8) -> int:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(_early_threads(sys.argv[1:]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

_threads = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
from analyze_picbreeder_positive_control import PRIMARY  # noqa: E402
from run_picbreeder_positive_control import BASE_CONFIG, GENOMES, LEVEL_AUDIT, SWEEP_SEED, _audit  # noqa: E402

for _var, _value in _threads.items():  # the stored script sets them at import
    if _value is None:
        os.environ.pop(_var, None)
    else:
        os.environ[_var] = _value

from efe_picbreeder.config import CPPNConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker  # noqa: E402
from efe_picbreeder.cppn.picbreeder_archive import (  # noqa: E402
    founding_root,
    graph_to_entry,
    import_entry,
    read_genomes,
    read_parents,
    wiring_signature,
)
from efe_picbreeder.cppn.picbreeder_import import (  # noqa: E402
    load_picbreeder_zip,
    matched_marginal_random_genome,
    picbreeder_graph_to_genome,
)
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, float32_render_sensitivity  # noqa: E402
from efe_picbreeder.diagnostics.selection_growth_factorial import random_sparse_dag  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import (  # noqa: E402
    LAYERIZE_FP32_SENSITIVITY_MAX,
    LAYERIZE_ROUNDOFF_FACTOR,
    canonicalize_for_renderer,
)
from efe_picbreeder.diagnostics.weight_space import neutral_growth_genome  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_t_interval, sample_sd  # noqa: E402

EXPERIMENT = "human_bred_control"
# How the audits count the novel-map share over live units. Units without this entry used one variance threshold for the
# novel maps and another for the live units.
LIVE_UNIT_RULE = "novel maps and live units by one variance threshold"
STAGES: tuple[str, ...] = ("sample", "audit", "analyze")
PROXIES: tuple[str, ...] = tuple(m for m, _ in PRIMARY)  # two novel-map shares, symmetry energy, straightness, jitter
SIGNS = np.array([-1.0 if lower else 1.0 for _, lower in PRIMARY])  # toward reuse
COMPONENTS: tuple[str, ...] = ("novel-map shares", *PROXIES[2:])
AUDIT: dict[str, Any] = {k: v for k, v in LEVEL_AUDIT.items() if k != "forget_steps"}
ARMS: dict[str, str] = {"rewirings": "own rewirings", "growths": "own growths", "random_graphs": "the paper's random generator"}

# Fixed by the protocol.
SEED = 20_261_222
PROTOCOL = {"n": 150, "rewirings": 3, "growths": 3, "forget_steps": 1}
LARGER_N = 300
MIN_HIDDEN, MAX_HIDDEN = 10, 40
MAX_PER_ROOT = 3
FIRST_NETWORKS, SPREAD_LIMIT = 50, 1.5
DEPTH_TOLERANCE = 0.20
THUMBNAIL_CORRELATION, WEBP_QUALITY = 0.95, 80  # the encoder's default; the stored sheets correspond to about 88
REFUTE_BELOW = 0.20
SIGN_DRAWS = 1_000_000
ALPHA = 0.05

SHEET_CELLS, CELL_PX, SHEET_SIDE = 400, 128, 20
ARCHIVE_SIZE = 9375  # networks of the archive, in the order of the thumbnail sheets
GRAY_SHEETS = 8  # the first sheets, which hold grayscale networks almost only
GRAY_LEVEL = 1.0 / 255.0
MAX_DRAWS = 100  # per graph
# Relative tolerance of check 1 for the proxies that are not ratios of counts. Repeated audits of made-up networks on one
# and on two threads agreed to all digits, so that a larger change points to the importer or the code.
PROXY_TOLERANCE = 1e-3
SECONDS_PER_AUDIT = 5.5  # made-up networks of 12 to 38 hidden nodes on two threads, beside other runs


# --- statistics -----------------------------------------------------------------------------------------------------

def proxies_toward_reuse(audit: Mapping[str, Any]) -> np.ndarray:
    """The five proxies, signed so that a larger value means more reuse, shape ``(5,)``."""
    return SIGNS * np.array([math.nan if audit.get(m) is None else float(audit[m]) for m in PROXIES])


def components(audit: Mapping[str, Any]) -> np.ndarray:
    """The four components of the composite, the two novel-map shares averaged into one, shape ``(4,)``."""
    p = proxies_toward_reuse(audit)
    return np.concatenate([[p[:2].mean()], p[2:]])


def pooled_sd(nulls: np.ndarray) -> np.ndarray:
    r"""$s = \sqrt{\sum_{ij} (r_{ij} - \bar r_i)^2 / (n (J - 1))}$ of ``nulls`` with shape ``(n, J, ...)``."""
    return np.sqrt(nulls.var(axis=1, ddof=1).mean(axis=0))


def excess(own: np.ndarray, nulls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``own`` ``(n, k)`` minus the mean of its null ``(n, J, k)`` in units of the pooled SD ``(k,)``, and that SD."""
    sd = pooled_sd(nulls)
    return (own - nulls.mean(axis=1)) / sd, sd


def spread_ratio(score: np.ndarray, null_composite: np.ndarray) -> float:
    r"""SD of the networks about their nulls' means over the SD of the rewirings.

    With $D_i = c_i - \bar r_i$, $J$ rewirings per network and their pooled SD $s$, networks that vary $k$ times as much
    as rewirings give $\mathrm{Var}(D) = s^2 (k^2 + 1/J)$, hence $k = \sqrt{\mathrm{Var}(D)/s^2 - 1/J}$. This is the
    relation behind the protocol's pair SDs of 0.72 ($k = 1$) and 1.29 ($k = 2$).
    """
    s2 = float(pooled_sd(null_composite)) ** 2
    return math.sqrt(max(0.0, sample_sd(score) ** 2 / s2 - 1.0 / null_composite.shape[1]))


def sample_rule(ratio: float | None, n: int) -> tuple[bool, str | None]:
    """Whether the protocol asks for a larger sample than ``n``, and the sample size it asks for."""
    if ratio is None:
        return False, None
    wanted = LARGER_N if ratio > SPREAD_LIMIT else PROTOCOL["n"]
    return wanted > n, f"{wanted} networks"


def root_means(values: np.ndarray, roots: Sequence[str]) -> np.ndarray:
    """Mean of ``values`` ``(n, k)`` over the networks of each founding root, shape ``(number of roots, k)``."""
    names = list(dict.fromkeys(roots))
    index = np.array([names.index(r) for r in roots])
    return np.stack([values[index == i].mean(axis=0) for i in range(len(names))])


def random_sign_flip(diffs: np.ndarray, *, draws: int, seed: int, block: int = 20_000) -> np.ndarray:
    r"""Two-sided sign-flip p-values of the columns of ``diffs`` ``(n, k)`` with random sign vectors.

    $p = (1 + \#\{b : |S_b| \ge |S_{\mathrm{obs}}|\}) / (1 + B)$ with $S_b = \sum_i \epsilon_{bi} d_i$; ties count as in
    :func:`efe_picbreeder.stats.sign_flip_pvalues`. All columns share the sign vectors.
    """
    d = torch.tensor(np.asarray(diffs, dtype=np.float64))  # (n, k)
    if not torch.isfinite(d).all():
        raise ValueError("diffs has non-finite entries")
    bar = d.sum(dim=0).abs() - 1e-12 * d.abs().sum(dim=0)  # (k,)
    rng, hits = np.random.default_rng(seed), torch.zeros(d.shape[1], dtype=torch.int64)
    for start in range(0, draws, block):
        signs = rng.integers(0, 2, size=(min(block, draws - start), d.shape[0]), dtype=np.int8)
        # In torch: NumPy's own MKL starts a second OpenMP runtime in this interpreter, which aborts the process.
        sums = (2.0 * torch.from_numpy(signs).double() - 1.0) @ d  # (block, k)
        hits += (sums.abs() >= bar).sum(dim=0)
    return (1.0 + hits.numpy()) / (1.0 + draws)


def decide(rewirings: Sequence[float], growths: Sequence[float]) -> tuple[str, str | None]:
    """Verdict on the 95% interval against rewirings, and what a lead may be called given that against growths."""
    if rewirings[1] < REFUTE_BELOW:
        return "refuted", None  # also if the lower limit lies above zero
    if rewirings[0] > 0.0:
        return "supported", "registers breeding" if growths[0] > 0.0 else "registers growth"
    return "undecided", None


# --- sample ---------------------------------------------------------------------------------------------------------

def draw_order(members: Mapping[str, Sequence[str]], seed: int) -> list[tuple[str, str]]:
    """Pairs ``(root, network)`` in the order in which a sample of any size takes them.

    First one random network of every root, the roots in random order, then a second and a third of the roots that have
    them, so that a root gives more than one network only if the roots do not suffice.
    """
    rng = random.Random(seed)
    roots = sorted(members)
    rng.shuffle(roots)
    picks = {r: rng.sample(sorted(members[r]), min(MAX_PER_ROOT, len(members[r]))) for r in roots}
    return [(r, picks[r][k]) for k in range(MAX_PER_ROOT) for r in roots if k < len(picks[r])]


def picture_problem(genome: Genome, renderer: CPPNRenderer, size: int) -> str | None:
    """``"constant"``, ``"roundoff"`` (the audit or the stored control would refuse the network) or ``None``.

    A picture is constant if no color channel spans one of 255 gray levels. The second test repeats the two conditions of
    :func:`audit_genome_against_twins` and of the stored control, which drew random graphs again until their render was
    determined in float32.
    """
    image = renderer.render_batch([genome], render_size=size)[0]  # (3, H, W)
    if float((image.amax(dim=(1, 2)) - image.amin(dim=(1, 2))).max()) < GRAY_LEVEL:
        return "constant"
    g = canonicalize_for_renderer(genome)
    sensitivity = float32_render_sensitivity(g, renderer, render_size=size)
    gap = LayerizedCPPN(g, renderer).verify_equivalence(g, render_size=size, strict=False)
    determined = math.isfinite(sensitivity) and sensitivity <= LAYERIZE_FP32_SENSITIVITY_MAX
    return None if determined and gap < max(1e-4, LAYERIZE_ROUNDOFF_FACTOR * sensitivity) else "roundoff"


def draw_usable(make: Callable[[dict[str, Any]], Genome], renderer: CPPNRenderer, size: int) -> tuple[Genome | None, dict[str, Any]]:
    """Draw until a graph has a usable picture; returns it with the counts of what was drawn again."""
    record: dict[str, Any] = {"constant": 0, "roundoff": 0, "not_placed": 0}
    for _ in range(MAX_DRAWS):
        info: dict[str, Any] = {}
        try:
            graph = make(info)
        except ValueError:  # the links of a dense, small network may find no room
            record["not_placed"] += 1
            continue
        problem = picture_problem(graph, renderer, size)
        if problem is None:
            return graph, {**record, **info}
        record[problem] += 1
    return None, record


def draw_nulls(name: str, genome: Genome, counts: Mapping[str, int], renderer: CPPNRenderer) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """The null graphs of one network by arm, and the records of their draws. Independent of the rest of the sample."""
    cfg, size = renderer.cfg, int(AUDIT["render_size"])
    n_hidden, n_conns = len(genome.hidden_ids()), len(genome.enabled_connections())
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    least = 2 * n_hidden + int(cfg.num_outputs) - 1  # as in the stored control
    graphs: dict[str, list[dict[str, Any]]] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for arm, count in counts.items():
        rng = random.Random(f"{EXPERIMENT}|{SEED}|{arm}|{name}")
        makers: dict[str, Callable[[dict[str, Any]], Genome]] = {
            "rewirings": lambda info: matched_marginal_random_genome(genome, cfg, rng, shuffle_biases=True, swap_fallback=True, info=info),
            "growths": lambda info: neutral_growth_genome(genome, rng),
            "random_graphs": lambda info: random_sparse_dag(cfg, tracker, rng, num_hidden=n_hidden, num_conns=max(n_conns, least)),
        }
        drawn = [draw_usable(makers[arm], renderer, size) for _ in range(count)]
        graphs[arm] = [g.to_dict() for g, _ in drawn if g is not None]
        records[arm] = [r for _, r in drawn]
    return graphs, records


def same_parts(a: Genome, b: Genome) -> bool:
    """Equal numbers of nodes, hidden activations, output activations and biases, and weights."""
    def parts(g: Genome) -> tuple[Any, ...]:
        hidden = [g.nodes[h] for h in g.hidden_ids()]
        return (len(g.nodes), sorted(n.activation_id for n in hidden), sorted(n.bias for n in hidden),
                [(g.nodes[o].activation_id, g.nodes[o].bias) for o in g.output_ids()], sorted(c.weight for c in g.enabled_connections()))

    return parts(a) == parts(b)


def sheet_cell(sheet: np.ndarray, k: int) -> np.ndarray:
    """Cell ``k`` of a thumbnail sheet ``(2560, 2560, 3)`` as an image ``(3, 128, 128)`` in $[0, 1]$."""
    r, c = (CELL_PX * i for i in divmod(k, SHEET_SIDE))
    return sheet[r:r + CELL_PX, c:c + CELL_PX].astype(np.float64).transpose(2, 0, 1) / 255.0


def thumbnail_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation over pixels and channels; for a constant picture 1 if the two agree within two gray levels, else 0."""
    x, y = a.ravel() - a.mean(), b.ravel() - b.mean()
    if min(x.std(), y.std()) < GRAY_LEVEL:
        return float(np.abs(a - b).mean() < 2 * GRAY_LEVEL)
    return float((x * y).sum() / math.sqrt(float((x * x).sum()) * float((y * y).sum())))


def lossy(sheet: np.ndarray) -> np.ndarray:
    """A sheet ``(H, W, 3)`` in ``[0, 1]`` as bytes after lossy WebP coding, the kind of coding in which the archive stores its sheets."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray((np.clip(sheet, 0.0, 1.0) * 255).round().astype(np.uint8)).save(buffer, "webp", quality=WEBP_QUALITY)
    return np.asarray(Image.open(buffer).convert("RGB"))


def compare_sheet(sheet_path: Path, archive: Mapping[str, Genome], names: Sequence[str], renderer: CPPNRenderer) -> dict[str, float]:
    """Correlation of every network of a sheet with its published thumbnail.

    The redrawn sheet passes through a lossy coding too, which halves the resolution of the colors: without it fine
    colored patterns fall below the limit although the import is right.
    """
    from PIL import Image

    with Image.open(sheet_path) as im:
        sheet = np.asarray(im.convert("RGB"))
    side = CELL_PX * SHEET_SIDE
    if sheet.shape != (side, side, 3):
        raise SystemExit(f"{sheet_path.name} is {sheet.shape[1]} x {sheet.shape[0]} pixels, {side} x {side} expected.")
    first = SHEET_CELLS * int(sheet_path.stem.split("_")[1])
    shown = names[first:first + SHEET_CELLS]
    redrawn = np.zeros((side, side, 3))
    for k, name in enumerate(shown):
        row, col = (CELL_PX * v for v in divmod(k, SHEET_SIDE))
        image = renderer.render_batch([archive[name]], render_size=CELL_PX)[0]  # (3, 128, 128)
        redrawn[row:row + CELL_PX, col:col + CELL_PX] = image.double().permute(1, 2, 0).numpy()
    coded = lossy(redrawn)
    return {name: thumbnail_correlation(sheet_cell(coded, k), sheet_cell(sheet, k)) for k, name in enumerate(shown)}


def check_thumbnails(sheets: Sequence[Path], archive: Mapping[str, Genome], grayscale: set[str], renderer: CPPNRenderer) -> dict[str, Any]:
    """Check 2: all networks of the drawn sheets redraw their published thumbnails."""
    values = {p.name: compare_sheet(p, archive, list(archive), renderer) for p in sheets}
    passed = all(v and min(v.values()) >= THUMBNAIL_CORRELATION for v in values.values())
    parts = [f"{sum(x >= THUMBNAIL_CORRELATION for x in v.values())} of {len(v)} networks of {name} ({len(grayscale & set(v))} grayscale), "
             f"lowest {min(v.values(), default=math.nan):.4f}" for name, v in values.items()]
    return {"correlations": values, "pass": passed,
            "text": f"networks that redraw their thumbnails with a correlation of at least {THUMBNAIL_CORRELATION}: " + "; ".join(parts)}


def check_depth(networks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check 3: mean depth of the growths against that of their originals. Uses the wiring only."""
    depth = {"network": [n["max_depth"] for n in networks]}
    for arm in ARMS:
        depth[arm] = [Genome.from_dict(g).max_depth for n in networks for g in n[arm]]
    mean = {k: float(np.mean(v)) for k, v in depth.items() if v}
    ratio = mean["growths"] / mean["network"]
    return {"mean": mean, "ratio": ratio, "pass": abs(ratio - 1.0) <= DEPTH_TOLERANCE,
            "text": f"mean depth of the growths {mean['growths']:.2f}, of the originals {mean['network']:.2f}, ratio {ratio:.3f} "
                    f"(within {DEPTH_TOLERANCE:.0%}); rewirings {mean['rewirings']:.2f}, random generator {mean['random_graphs']:.2f}"}


def load_archive(args: argparse.Namespace, cfg: CPPNConfig) -> dict[str, Any]:
    """Import every network and list those that qualify by founding root; no picture is drawn."""
    entries = read_genomes(args.genomes)
    archive, infos = {}, {}
    for i, (name, entry) in enumerate(entries.items(), start=1):
        archive[name], infos[name] = import_entry(entry, cfg, genome_id=i)
    released = {}
    for name in GENOMES:
        genome, _ = picbreeder_graph_to_genome(load_picbreeder_zip(args.released_dir / f"{name}.zip"), cfg)
        signature, size = wiring_signature(genome), (len(genome.nodes), len(genome.connections))
        found = [k for k, g in archive.items() if (len(g.nodes), len(g.connections)) == size and wiring_signature(g) == signature]
        if found:
            released[name] = found
    fits = [k for k, info in infos.items() if MIN_HIDDEN <= info["num_hidden"] <= MAX_HIDDEN]
    excluded = {k for found in released.values() for k in found}
    out = {"archive": archive, "released": released, "grayscale": {k for k, info in infos.items() if info["grayscale"]},
           "counts": {"networks": len(archive), "with a size of the protocol": len(fits), "grayscale": sum(i["grayscale"] for i in infos.values()),
                      "released networks left out": len(excluded & set(fits))}}
    if args.metadata.exists():
        parents = read_parents(args.metadata)
        absent = [k for k in entries if k not in parents]
        if absent:
            raise SystemExit(f"{len(absent)} networks have no entry in {args.metadata.name}, for example {absent[:3]}")
        members: dict[str, list[str]] = {}
        for k in fits:
            if k not in excluded:
                members.setdefault(founding_root(k, parents), []).append(k)
        out["members"] = members
        out["counts"]["founding roots"] = len({founding_root(k, parents) for k in entries})
        out["counts"]["founding roots with a qualified network"] = len(members)
    return out


def sample_settings(args: argparse.Namespace, cfg: CPPNConfig, sheets: Sequence[Path]) -> dict[str, Any]:
    return {"experiment": EXPERIMENT, "seed": SEED, "n": args.n, "rewirings": args.rewirings, "growths": args.growths,
            "random_graphs": args.rewirings, "hidden_nodes": [MIN_HIDDEN, MAX_HIDDEN], "max_per_root": MAX_PER_ROOT,
            "render_size": AUDIT["render_size"], "cppn": dict(cfg.__dict__),
            "inputs": {p.name: file_sha256(p) for p in (args.genomes, args.metadata, *sheets)}}


def _without_n(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in settings.items() if k != "n"}


def make_sample(args: argparse.Namespace, settings: dict[str, Any], sheets: Sequence[Path], renderer: CPPNRenderer) -> dict[str, Any]:
    """Draw the networks and their null graphs, and run checks 2 and 3."""
    t0 = time.perf_counter()
    data = load_archive(args, renderer.cfg)
    counts = {arm: int(settings[arm]) for arm in ARMS}
    networks: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for root, name in draw_order(data["members"], SEED):
        if len(networks) == args.n:
            break
        genome = data["archive"][name]
        problem = picture_problem(genome, renderer, int(AUDIT["render_size"]))
        if problem is None:
            graphs, draws = draw_nulls(name, genome, counts, renderer)
            short = [arm for arm, c in counts.items() if len(graphs[arm]) < c]
            problem = f"no usable {short[0]} in {MAX_DRAWS} draws" if short else None
        if problem is not None:
            skipped[name] = problem
            continue
        networks.append({"id": name, "root": root, "num_hidden": len(genome.hidden_ids()), "tier_one_task": None,
                         "genome": genome.to_dict(), **graphs, "max_depth": genome.max_depth, "draws": draws})
        if len(networks) % 25 == 0:
            print(f"[sample] {len(networks)} of {args.n} networks, {time.perf_counter() - t0:.0f} s", flush=True)
    if len(networks) < 2:
        raise SystemExit(f"only {len(networks)} networks qualify.")
    totals = {arm: {k: sum(int(bool(r.get(k)) if k in ("from_fallback", "wiring_kept") else r.get(k, 0)) for n in networks for r in n["draws"][arm])
                    for k in ("constant", "roundoff", "not_placed", "from_fallback", "wiring_kept")} for arm in ARMS}
    unequal = [n["id"] for n in networks for arm in ("rewirings", "growths") for g in n[arm]
               if not same_parts(Genome.from_dict(n["genome"]), Genome.from_dict(g))]
    return {"settings": settings, "networks": networks, "report": {
        "counts": data["counts"], "released_in_archive": data["released"], "skipped": skipped, "draws": totals, "unequal_parts": unequal,
        "thumbnails": check_thumbnails(sheets, data["archive"], data["grayscale"], renderer), "depth": check_depth(networks)}}


# --- audit ----------------------------------------------------------------------------------------------------------

def load_encoder() -> Any:
    """The encoder of the stored control, from the local cache."""
    from efe_picbreeder.encoder import DINOv2Encoder

    return DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", pooling="cls", cpu_bf16=True)


class Auditor:
    """Audits without twins under the settings of the stored control; the encoder is loaded at first use.

    With ``stored_only`` nothing is computed: a unit that would need an audit ends the script.
    """

    def __init__(self, renderer: CPPNRenderer, forget_steps: int, stored_only: bool = False) -> None:
        self.renderer, self.encoder, self.stored_only = renderer, None, stored_only
        self.settings = {**AUDIT, "forget_steps": int(forget_steps)}

    def fingerprint(self, genomes: Any) -> str:
        return config_hash({"audit": self.settings, "sweep_seed": SWEEP_SEED, "cppn": dict(self.renderer.cfg.__dict__), "genomes": genomes})

    def __call__(self, genome: dict[str, Any]) -> dict[str, Any]:
        if self.stored_only:
            raise SystemExit("no analysis: units are missing or were made under other settings; run --stage audit first.")
        if self.encoder is None:
            self.encoder = load_encoder()
        out = _audit(Genome.from_dict(genome), self.renderer, self.encoder, self.settings)
        if "failed" in out:
            return {"failed": out["failed"]}
        return {**{m: out["evolved"][m] for m in PROXIES}, "layer_widths": out["layer_widths"], "wall_s": out["wall_s"]}


def _unit(path: Path, fingerprint: str, make: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    """The stored unit, or a new one if there is none, and whether it was made now. A unit of other settings is not replaced."""
    if path.exists():
        record = _json(path)
        if record.get("fingerprint") != fingerprint:
            raise SystemExit(f"{path} was made under other settings; choose another folder.")
        return record, False
    write_json_atomic(path, {"fingerprint": fingerprint, **make()})
    return _json(path), True


def refuse_mixed_rules(unit_dir: Path, wanted: Sequence[str]) -> None:
    """Stop before new units join stored ones that count live units by the earlier rule."""
    stored = {name: _json(unit_dir / f"{name}.json") for name in wanted if (unit_dir / f"{name}.json").exists()}
    earlier = [name for name, unit in stored.items() if unit.get("live_unit_rule") != LIVE_UNIT_RULE]
    if earlier and len(stored) < len(wanted):
        raise SystemExit(f"{len(earlier)} units in {unit_dir} count live units by an earlier rule, and {len(wanted) - len(stored)} are to be added; "
                         "choose another --output-dir, so that one rule holds for the whole sample.")


def released_unit(args: argparse.Namespace, auditor: Auditor, unit_dir: Path, found: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Check 1: the released networks pass the importer and return their stored proxies.

    Written in the archive's format and read back they test the audit, but not the scaling, which the writer inverts.
    The scaling is tested by the archive's own copies: they must equal the released files in weights and wiring.
    """
    genomes = {n: import_entry(graph_to_entry(load_picbreeder_zip(args.released_dir / f"{n}.zip")), auditor.renderer.cfg)[0].to_dict() for n in GENOMES}
    unit, _ = _unit(unit_dir / "released.json", auditor.fingerprint(genomes), lambda: {"audits": {n: auditor(g) for n, g in genomes.items()}})
    parts, passed = [], all(found.get(name) for name in GENOMES)
    for name in GENOMES:
        stored, new = _json(args.control_dir / "units" / name / "picbreeder_levels.json")["audit"]["evolved"], unit["audits"][name]
        old, now = (np.array([math.nan if a.get(m) is None else a[m] for m in PROXIES], dtype=np.float64) for a in (stored, new))
        gap = np.abs(now - old) / np.maximum(np.abs(old), 1e-12)
        passed &= bool((gap[:2] < 1e-6).all() and (gap[2:] < PROXY_TOLERANCE).all())  # a NaN fails
        parts.append(f"{name} {gap.max():.1e}")
    return {"pass": passed, "text": "largest relative change of a stored proxy of the released networks: " + ", ".join(parts)
            + f" (allowed {PROXY_TOLERANCE}, none for the novel-map shares); equal to a network of the archive in weights and wiring: "
            + ", ".join(f"{name} {'/'.join(found.get(name) or ['none'])}" for name in GENOMES)}


def network_unit(network: Mapping[str, Any], auditor: Auditor, unit_dir: Path) -> tuple[dict[str, Any], bool]:
    genomes = {"network": [network["genome"]], **{arm: network[arm] for arm in ARMS}}
    return _unit(unit_dir / f"{network['id']}.json", auditor.fingerprint(genomes),
                 lambda: {"id": network["id"], "live_unit_rule": LIVE_UNIT_RULE, "audits": {arm: [auditor(g) for g in graphs] for arm, graphs in genomes.items()}})


def arrays(units: Sequence[Mapping[str, Any]], measure: Callable[[Mapping[str, Any]], np.ndarray]) -> dict[str, np.ndarray]:
    """Values of the networks ``(n, k)`` and of each arm ``(n, J, k)``."""
    out = {arm: np.array([[measure(a) for a in u["audits"][arm]] for u in units]) for arm in ("network", *ARMS)}
    return {**out, "network": out["network"][:, 0]}


def is_complete(unit: Mapping[str, Any]) -> bool:
    return all(np.isfinite(components(a)).all() for audits in unit["audits"].values() for a in audits)


def first_networks_ratio(units: Sequence[Mapping[str, Any]]) -> float | None:
    """Spread of the first 50 networks over that of their rewirings, ``None`` with fewer networks."""
    if len(units) < FIRST_NETWORKS:
        return None
    x = arrays([u for u in units[:FIRST_NETWORKS] if is_complete(u)], components)
    score, sd = excess(x["network"], x["rewirings"])
    return spread_ratio(score.mean(axis=1), (x["rewirings"] / sd).mean(axis=2))


def rule_text(ratio: float | None, n: int) -> str:
    more, wanted = sample_rule(ratio, n)
    if ratio is None:
        return f"SAMPLE RULE not applied: fewer than {FIRST_NETWORKS} networks"
    return (f"SAMPLE RULE after {FIRST_NETWORKS} networks: they vary {ratio:.2f} times as much as their rewirings (limit {SPREAD_LIMIT}); "
            f"the protocol asks for {wanted}" + (f": run again with --n {LARGER_N} --resume" if more else ""))


# --- analysis -------------------------------------------------------------------------------------------------------

def analyze(sample: Mapping[str, Any], units: Sequence[Mapping[str, Any]], check1: Mapping[str, Any], requested_n: int, forget_steps: int) -> tuple[dict[str, Any], list[str]]:
    """All checks, then the outcome; returns the JSON report and the printed lines."""
    lines: list[str] = []

    def _say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    checks: dict[str, dict[str, Any]] = {}

    def _check(name: str, passed: bool, text: str) -> None:
        checks[name] = {"pass": bool(passed), "text": text}
        _say(f"CHECK {name} [{'PASS' if passed else 'FAIL'}] {text}")

    settings, report = sample["settings"], sample["report"]
    kept = [(n, u) for n, u in zip(sample["networks"], units, strict=True) if is_complete(u)]
    lost = [u["id"] for u in units if not is_complete(u)]
    if len(kept) < 2:
        raise SystemExit("fewer than two networks with complete audits; no analysis.")
    roots = [n["root"] for n, _ in kept]
    five, four = arrays([u for _, u in kept], proxies_toward_reuse), arrays([u for _, u in kept], components)
    scores = {arm: excess(four["network"], four[arm])[0] for arm in ARMS}  # each (n, 4)
    sd4 = pooled_sd(four["rewirings"])
    null_composite = (four["rewirings"] / sd4).mean(axis=2)  # (n, J)
    ratio = first_networks_ratio(units)

    _check("1", check1["pass"], check1["text"])
    _check("2", report["thumbnails"]["pass"], report["thumbnails"]["text"])
    _check("3", report["depth"]["pass"], report["depth"]["text"])
    left_out = root_means((null_composite[:, 0] - null_composite[:, 1:].mean(axis=1))[:, None], roots)[:, 0]
    lo, hi = paired_t_interval(left_out)
    _check("4", lo <= 0.0 <= hi, f"first rewiring scored against the others: {left_out.mean():+.3f} SD [{lo:+.3f}, {hi:+.3f}], zero expected")
    _check("parts", not report["unequal_parts"], f"{len(report['unequal_parts'])} rewirings or growths differ from their network in nodes, activations, biases or weights")
    _check("audits", not lost, f"{len(lost)} of {len(units)} networks left out because an audit failed or a proxy is not finite {lost or ''}".rstrip())
    failed = [f"CHECK {k}" for k, c in checks.items() if not c["pass"]]
    _say(rule_text(ratio, requested_n))
    if sample_rule(ratio, requested_n)[0]:
        raise SystemExit("no analysis: the sample size is not the one that the protocol fixes.")

    departs = [f"{k} {v}" for k, v in {**{k: settings[k] for k in ("rewirings", "growths")}, "forget_steps": forget_steps}.items() if v != PROTOCOL[k]]
    wanted = LARGER_N if ratio is not None and ratio > SPREAD_LIMIT else PROTOCOL["n"]
    if len(units) != wanted:
        departs.append(f"{len(units)} networks instead of {wanted}")
    mark = (f" [NOT VALID AS IT STANDS: {', '.join(failed)} failed]" if failed else "") + (f" [NOT THE PROTOCOL: {'; '.join(departs)}]" if departs else "")

    # Every comparison is one column; the unit is the founding root.
    columns = {arm: scores[arm].mean(axis=1) for arm in ARMS}
    alone = excess(five["network"], five["rewirings"])[0]  # (n, 5)
    columns.update({m: alone[:, k] for k, m in enumerate(PROXIES)})
    columns["without symmetry energy"] = np.delete(scores["rewirings"], COMPONENTS.index(PROXIES[2]), axis=1).mean(axis=1)
    values = root_means(np.stack(list(columns.values()), axis=1), roots)  # (roots, comparisons)
    p = random_sign_flip(values, draws=SIGN_DRAWS, seed=SEED)
    result = {}
    for k, name in enumerate(columns):
        lo, hi = paired_t_interval(values[:, k])
        result[name] = {"n": len(values), "mean": float(values[:, k].mean()), "sd": sample_sd(values[:, k]), "ci_low": lo, "ci_high": hi,
                        "p_two_sided": float(p[k]), "positive": int((values[:, k] > 0).sum())}

    def _text(r: Mapping[str, Any]) -> str:
        return f"{r['mean']:+.3f} SD [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], SD {r['sd']:.3f}, positive {r['positive']}/{r['n']}, sign-flip p = {r['p_two_sided']:.2g}"

    primary, growth = result["rewirings"], result["growths"]
    gates = [primary["p_two_sided"] < ALPHA, primary["p_two_sided"] < ALPHA and growth["p_two_sided"] < ALPHA]
    note = ["" if g else " [described only: an earlier test of the fixed order did not reach 0.05]" for g in gates]
    verdict, wording = decide((primary["ci_low"], primary["ci_high"]), (growth["ci_low"], growth["ci_high"]))
    units_text = f"{len(kept)} networks, {len(values)} founding roots"
    _say(f"PRIMARY composite over own rewirings: {_text(primary)}; {units_text}; pooled SD of the composite within rewirings {float(pooled_sd(null_composite)):.3f}{mark}")
    _say(f"SECOND composite over own growths: {_text(growth)}{note[0]}{mark}")
    both = "; both criteria are met, the refutation counts" if verdict == "refuted" and primary["ci_low"] > 0 else ""
    _say(f"VERDICT: {verdict}{f', {wording}' if wording else ''}; {primary['mean']:+.3f} SD [{primary['ci_low']:+.3f}, {primary['ci_high']:+.3f}] "
         f"against rewirings, {growth['mean']:+.3f} [{growth['ci_low']:+.3f}, {growth['ci_high']:+.3f}] against growths{both}{mark}")
    holm = holm_adjust({m: result[m]["p_two_sided"] for m in PROXIES})
    for m in PROXIES:
        _say(f"Proxy alone, over rewirings, signed toward reuse, {m}: {_text(result[m])}, Holm over five {holm[m]:.2g}{note[1]}")
    _say(f"Composite without symmetry energy, over rewirings: {_text(result['without symmetry energy'])}{note[1]}")
    _say(f"Composite over the paper's random generator (cell r1 of the stored control): {_text(result['random_graphs'])}{note[1]}; "
         "the sign of the composite depends on the null")
    draws = report["draws"]
    _say("Drawn again: " + "; ".join(f"{ARMS[a]} {d['constant']} constant, {d['roundoff']} not determined in float32, {d['not_placed']} without room" for a, d in draws.items())
         + f". Rewirings from edge swaps {draws['rewirings']['from_fallback']}, with the wiring of their source {draws['rewirings']['wiring_kept']}. "
         f"Networks passed over {len(report['skipped'])}")
    return {"experiment": EXPERIMENT, "checks": checks, "failed_checks": failed, "departures": departs, "spread_ratio_first_networks": ratio,
            "primary": primary, "growths": growth, "verdict": verdict, "wording": wording, "gates": {"after_rewirings": gates[0], "after_growths": gates[1]},
            "proxies": {m: result[m] for m in PROXIES}, "holm_p": holm, "without_symmetry_energy": result["without symmetry energy"],
            "random_generator": result["random_graphs"], "networks_left_out": lost, "sign_draws": SIGN_DRAWS,
            "composite_by_network": {n["id"]: {arm: float(columns[arm][i]) for arm in ARMS} for i, (n, _) in enumerate(kept)},
            "component_means": {arm: dict(zip(COMPONENTS, scores[arm].mean(axis=0).tolist())) for arm in ARMS}, "sample": report}, lines


# --- command line ---------------------------------------------------------------------------------------------------

def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _path(text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else REPO_ROOT / p


def find_sheets(folder: Path) -> tuple[list[Path], list[str]]:
    """The thumbnail sheets that the seed draws, one of all and one of the grayscale ones, and what is missing of them."""
    numbers = random.Random(SEED).randrange(math.ceil(ARCHIVE_SIZE / SHEET_CELLS)), random.Random(SEED + 1).randrange(GRAY_SHEETS)
    drawn = [folder / f"sheet_{k:03d}.webp" for k in dict.fromkeys(numbers)]
    return drawn, [f"missing: {p}, a thumbnail sheet that the seed draws" for p in drawn if not p.exists()]


def find_problems(args: argparse.Namespace, sheet_problems: Sequence[str]) -> list[str]:
    needed = [args.genomes, args.metadata, *(args.released_dir / f"{n}.zip" for n in GENOMES),
              *(args.control_dir / "units" / n / "picbreeder_levels.json" for n in GENOMES)]
    return [f"missing: {p}" for p in needed if not p.exists()] + list(sheet_problems)


def check_output_dir(out: Path, inputs: Sequence[Path]) -> None:
    """Refuse a folder that lies in an input folder or holds files of something else."""
    if any(out.resolve().is_relative_to(d.resolve()) for d in inputs):
        raise SystemExit(f"{out} belongs to the stored inputs; choose another folder.")
    marker = out / "manifest.json"
    if out.exists() and any(out.iterdir()) and not (marker.exists() and _json(marker).get("experiment") == EXPERIMENT):
        raise SystemExit(f"{out} holds results of something else; choose another folder.")


def print_plan(args: argparse.Namespace, cfg: CPPNConfig, sheets: Sequence[Path], problems: Sequence[str]) -> None:
    audits = args.n * (1 + 2 * args.rewirings + args.growths)
    print(f"plan of {EXPERIMENT}: {args.n} networks, each with {args.rewirings} rewirings, {args.growths} growths and {args.rewirings} graphs of the "
          f"random generator; {audits} audits and 3 of the released networks, {AUDIT['render_size']} px, forget_steps {args.forget_steps}")
    departs = [f"{k} {getattr(args, k)} (protocol {v})" for k, v in PROTOCOL.items() if getattr(args, k) != v and not (k == "n" and args.n == LARGER_N)]
    if departs:
        print("  NOT THE PROTOCOL: " + ", ".join(departs))
    if args.genomes.exists() and all((args.released_dir / f"{n}.zip").exists() for n in GENOMES):
        data = load_archive(args, cfg)
        print("  archive: " + ", ".join(f"{k} {v}" for k, v in data["counts"].items()))
        print("  released networks in it, by weights and wiring: " + (", ".join(f"{k} as {', '.join(v)}" for k, v in data["released"].items()) or "none"))
        if "members" in data and len(data["members"]) < args.n:
            print(f"  fewer roots than networks: up to {MAX_PER_ROOT} per root, signs flipped by root; {len(draw_order(data['members'], SEED))} networks available")
    print(f"  hidden nodes {MIN_HIDDEN} to {MAX_HIDDEN} after pruning; seed {SEED}; thumbnails of {' and '.join(p.name for p in sheets)}; {SIGN_DRAWS} sign vectors; "
          f"refuted below {REFUTE_BELOW:+.2f} SD")
    print(f"  about {audits * SECONDS_PER_AUDIT / 3600:.1f} h of audits at {SECONDS_PER_AUDIT:.1f} s each, measured on two threads")
    print(f"  output folder {args.output_dir}: {'exists' if args.output_dir.exists() else 'new'}; threads {args.num_threads}")
    for text in problems:
        print(f"  problem: {text}")
    print(f"READY: {'no, ' + str(len(problems)) + ' problems' if problems else 'yes'}")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--genomes", type=_path, default="data/picbreeder_human_archive/genomes.json.gz")
    p.add_argument("--metadata", type=_path, default=None, help="Default: archive_metadata.json beside the genomes.")
    p.add_argument("--released-dir", type=_path, default="data/external/kumar2025_fer_picbreeder_genomes")
    p.add_argument("--control-dir", type=_path, default="outputs/paper1/picbreeder_positive_control")
    p.add_argument("--output-dir", type=_path, default="outputs/paper1/human_bred_control")
    p.add_argument("--n", type=int, default=PROTOCOL["n"], help=f"{LARGER_N} extends a finished run if the protocol asks for it.")
    p.add_argument("--rewirings", type=int, default=PROTOCOL["rewirings"], help="Also the number of graphs of the random generator.")
    p.add_argument("--growths", type=int, default=PROTOCOL["growths"])
    p.add_argument("--forget-steps", type=int, default=PROTOCOL["forget_steps"])
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Reuse the units whose fingerprint matches.")
    p.add_argument("--go-on", action="store_true", help="Go on after a failed check 1, 2 or 3; the verdict names it.")
    p.add_argument("--dry-run", action="store_true", help="Check the inputs and print the plan; load no model and write nothing.")
    args = p.parse_args(argv)
    args.metadata = args.metadata or args.genomes.with_name("archive_metadata.json")
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine.")
    if min(args.n, args.rewirings, args.growths) < 2:
        raise SystemExit("--n, --rewirings and --growths must be at least 2.")
    torch.set_num_threads(int(args.num_threads))
    out: Path = args.output_dir
    check_output_dir(out, [args.genomes.parent, args.released_dir, args.control_dir])
    cfg = load_config(REPO_ROOT / BASE_CONFIG).cppn
    cfg.render_size = int(AUDIT["render_size"])
    sheets, sheet_problems = find_sheets(args.genomes.parent)
    problems = find_problems(args, sheet_problems)
    if args.dry_run:
        print_plan(args, cfg, sheets, problems)
        return
    if problems:
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))
    stages = STAGES if args.stage == "all" else (args.stage,)
    unit_dir = out / "units"
    if "audit" in stages and unit_dir.exists() and any(unit_dir.glob("*.json")) and not args.resume:
        raise SystemExit(f"{unit_dir} holds finished units; pass --resume or choose another folder.")

    renderer = CPPNRenderer(cfg, device="cpu")
    settings = json.loads(json.dumps(sample_settings(args, cfg, sheets)))
    path = out / "sample.json"
    stored = _json(path) if path.exists() else None
    if "sample" in stages and (stored is None or stored["settings"] != settings):
        if stored is not None and _without_n(stored["settings"]) != _without_n(settings) and unit_dir.exists() and any(unit_dir.glob("*.json")):
            raise SystemExit(f"{path} was drawn under other settings and has finished units; choose another folder.")
        sample = json.loads(json.dumps(make_sample(args, settings, sheets, renderer)))
        if stored is not None and _without_n(stored["settings"]) == _without_n(settings):
            common = min(len(stored["networks"]), len(sample["networks"]))
            if stored["networks"][:common] != sample["networks"][:common]:
                raise SystemExit("the first networks of the new sample differ from those of the stored one; nothing written.")
        write_json_atomic(out / "manifest.json", {"experiment": EXPERIMENT, "settings": settings})
        (out / ".gitignore").write_text("# Networks of the human archive: its license forbids redistribution.\nsample.json\nsample.json.tmp\n", encoding="utf-8")
        write_json_atomic(path, sample)
        stored = sample
    if stored is None or stored["settings"] != settings:
        raise SystemExit(f"{path} is missing or was drawn under other settings; run --stage sample first.")
    sample = stored
    report = sample["report"]
    print(f"[sample] {len(sample['networks'])} networks of {len({n['root'] for n in sample['networks']})} founding roots; "
          + ", ".join(f"{k} {v}" for k, v in report["counts"].items()), flush=True)

    def _gate(number: int, check: Mapping[str, Any]) -> None:
        """Print a check before the audit of the sample and stop there if it fails."""
        text = f"CHECK {number} [{'PASS' if check['pass'] else 'FAIL'}] {check['text']}"
        if not check["pass"] and not args.go_on:
            raise SystemExit(f"{text}\nstopped before the audit of the sample; --go-on overrides, and the verdict then names the check.")
        print(f"before the audit: {text}", flush=True)

    if stages == ("sample",):
        for number, name in ((2, "thumbnails"), (3, "depth")):
            print(f"CHECK {number} [{'PASS' if report[name]['pass'] else 'FAIL'}] {report[name]['text']}", flush=True)
        return
    auditor = Auditor(renderer, args.forget_steps)
    if "audit" in stages:
        _gate(2, report["thumbnails"])
        _gate(3, report["depth"])
        refuse_mixed_rules(unit_dir, [n["id"] for n in sample["networks"]])
        _gate(1, released_unit(args, auditor, unit_dir, report["released_in_archive"]))
        t0, made, units = time.perf_counter(), 0, []
        for i, network in enumerate(sample["networks"], start=1):
            unit, new = network_unit(network, auditor, unit_dir)
            units.append(unit)
            made += new
            if new:
                print(f"[audit] {i}/{len(sample['networks'])} {network['id']}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            if i == FIRST_NETWORKS:
                print(rule_text(first_networks_ratio(units), args.n), flush=True)
        print(f"[audit] {made} units computed, {len(units) - made} reused", flush=True)
    if "analyze" not in stages:
        return

    auditor = Auditor(renderer, args.forget_steps, stored_only=True)
    check1 = released_unit(args, auditor, unit_dir, report["released_in_archive"])
    units = [network_unit(n, auditor, unit_dir)[0] for n in sample["networks"]]
    result, lines = analyze(sample, units, check1, args.n, args.forget_steps)
    target = out / "analysis.json"
    write_json_atomic(target, result)
    write_provenance(target, build_provenance({"settings": settings, "audit": auditor.settings, "sweep_seed": SWEEP_SEED, "sign_draws": SIGN_DRAWS},
                                              repo_root=REPO_ROOT, upstream={u["id"]: u["fingerprint"] for u in units}))
    first = next(i for i, text in enumerate(lines) if text.startswith("PRIMARY"))
    body = ["# Human-bred networks against rewirings and growths of their own parts", "", "## Checks", "", *(f"{t}\n" for t in lines[:first]),
            "## Outcome", "", *(f"{t}\n" for t in lines[first:])]
    (out / "REPORT.md").write_text("\n".join(body), encoding="utf-8")
    print(f"wrote {target} and {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()

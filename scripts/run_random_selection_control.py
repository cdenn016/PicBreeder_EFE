r"""Networks bred under random choice against rewirings and neutral growths of their own parts (experiment M8).

The reading rule is ``docs/reading-rules_2026-12-30_m8.md``. The networks are those of the three random-selection runs
of the picbreeder-vlm archive of Earle et al. (:mod:`efe_picbreeder.cppn.picbreeder_vlm_archive`). Sampling, nulls,
audit and composite are those of the human-bred control (``run_human_bred_control.py``) with these differences: a
founding family is a family of one run; rewirings and growths are drawn from the network without ``outAct`` and are
then given the network's ``outAct``; a graph in which a sine or cosine node goes beyond the engine's clamp is not used;
there is no arm of the paper's random generator.

Stage ``sample`` imports the runs, checks the reader against one thumbnail sheet per run, draws the sample and its null
graphs and checks the depths. Stage ``audit`` measures the five proxies. Stage ``analyze`` prints the checks and then
the outcome: the composite of the networks over their own rewirings, refuted if the upper 95% limit lies below +0.20,
else supported if the lower limit lies above zero, else undecided.

``sample.json`` holds networks of an archive under CC BY-NC 4.0 and is kept out of the repository.
"""

from __future__ import annotations

import argparse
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

import run_human_bred_control as human  # noqa: E402

from efe_picbreeder.config import load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.cppn.picbreeder_archive import (  # noqa: E402
    founding_root,
    graph_to_entry,
    read_genomes,
    read_parents,
)
from efe_picbreeder.cppn.picbreeder_archive import import_entry as import_human_entry  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import (  # noqa: E402
    load_picbreeder_zip,
    matched_marginal_random_genome,
)
from efe_picbreeder.cppn.picbreeder_vlm_archive import (  # noqa: E402
    ENGINE_CLAMP,
    apply_out_act,
    import_entry,
    max_periodic_input,
)
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.weight_space import neutral_growth_genome  # noqa: E402
from efe_picbreeder.provenance import build_provenance, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_t_interval, sample_sd, welch_interval  # noqa: E402

EXPERIMENT = "random_selection_control"
SEED = 20_261_230
RUNS: tuple[int, ...] = (3, 4, 5)
ARMS: dict[str, str] = {"rewirings": "own rewirings", "growths": "own growths"}
PROTOCOL = {"n": 150, "rewirings": 3, "growths": 3, "forget_steps": 1}
THUMBNAIL_GAP = 3.0 / 255.0  # a picture with a smaller mean gap agrees even if it is too flat for a correlation


def decide(ci95: Sequence[float]) -> str:
    """The primary reading of the composite against rewirings."""
    if ci95[1] < human.REFUTE_BELOW:
        return "refuted"  # also if the lower limit lies above zero
    return "supported" if ci95[0] > 0.0 else "undecided"


# --- the runs -------------------------------------------------------------------------------------------------------

def run_files(folder: Path, run: int) -> dict[str, Path]:
    return {"genomes": folder / f"random_s{run}_genomes.json.gz", "metadata": folder / f"s{run}" / "archive_metadata.json",
            "sheet": folder / f"s{run}" / "sheet_000.webp"}


def load_runs(folder: Path, cfg: Any) -> dict[str, Any]:
    """Every network of the three runs without its ``outAct``, its ``outAct``, and the families of qualified networks."""
    networks: dict[str, tuple[Genome, list[str], bool]] = {}
    members: dict[str, list[str]] = {}
    order: dict[int, list[str]] = {}
    families: set[str] = set()
    for run in RUNS:
        files = run_files(folder, run)
        entries = read_genomes(files["genomes"])
        color = {e["id"]: bool(e["color_enabled"]) for e in json.loads(files["metadata"].read_text(encoding="utf-8"))["entries"]}
        parents = read_parents(files["metadata"])
        if list(entries) != list(color):
            raise SystemExit(f"run s{run}: the networks and their records differ")
        order[run] = []
        for i, (name, entry) in enumerate(entries.items(), start=1):
            key = f"s{run}_{name}"
            base, info = import_entry({**entry, "outAct": None}, color[name], cfg, genome_id=run * 100_000 + i)
            networks[key] = (base, list(entry.get("outAct") or ["identity"] * 3), color[name])
            order[run].append(key)
            root = f"s{run}:{founding_root(name, parents)}"
            families.add(root)
            if human.MIN_HIDDEN <= info["num_hidden"] <= human.MAX_HIDDEN:
                members.setdefault(root, []).append(key)
    return {"networks": networks, "members": members, "order": order,
            "counts": {"networks": len(networks), "grayscale": sum(not c for _, _, c in networks.values()),
                       "with a size of the protocol": sum(len(v) for v in members.values()), "founding families": len(families),
                       "founding families with a qualified network": len(members)}}


def finished(record: tuple[Genome, list[str], bool]) -> Genome:
    base, out_act, color = record
    return apply_out_act(base, out_act, color)


# --- sample ---------------------------------------------------------------------------------------------------------

def picture_problem(genome: Genome, renderer: CPPNRenderer, size: int) -> str | None:
    """The problems of the human-bred control, and ``"clamp"`` where the renderer would not draw as the engine does."""
    problem = human.picture_problem(genome, renderer, size)
    if problem is None and max_periodic_input(genome, renderer.cfg, size) > ENGINE_CLAMP:
        return "clamp"
    return problem


def draw_usable(make: Callable[[], Genome], renderer: CPPNRenderer, size: int) -> tuple[Genome | None, dict[str, int]]:
    """Draw until a graph has a usable picture; returns it with the counts of what was drawn again."""
    record = {"constant": 0, "roundoff": 0, "clamp": 0, "not_placed": 0}
    for _ in range(human.MAX_DRAWS):
        try:
            graph = make()
        except ValueError:  # the links of a dense, small network may find no room
            record["not_placed"] += 1
            continue
        problem = picture_problem(graph, renderer, size)
        if problem is None:
            return graph, record
        record[problem] += 1
    return None, record


def draw_nulls(name: str, record: tuple[Genome, list[str], bool], counts: Mapping[str, int], renderer: CPPNRenderer) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, int]]]]:
    """Rewirings and growths of the network without ``outAct``, each then given the network's ``outAct``."""
    base, out_act, color = record
    cfg, size = renderer.cfg, int(human.AUDIT["render_size"])
    graphs: dict[str, list[dict[str, Any]]] = {}
    records: dict[str, list[dict[str, int]]] = {}
    for arm, count in counts.items():
        rng = random.Random(f"{EXPERIMENT}|{SEED}|{arm}|{name}")
        makers: dict[str, Callable[[], Genome]] = {
            "rewirings": lambda: matched_marginal_random_genome(base, cfg, rng, shuffle_biases=True, swap_fallback=True),
            "growths": lambda: neutral_growth_genome(base, rng),
        }
        make = makers[arm]
        drawn = [draw_usable(lambda: apply_out_act(make(), out_act, color), renderer, size) for _ in range(count)]
        graphs[arm] = [g.to_dict() for g, _ in drawn if g is not None]
        records[arm] = [r for _, r in drawn]
    return graphs, records


def check_thumbnails(folder: Path, data: Mapping[str, Any], renderer: CPPNRenderer) -> dict[str, Any]:
    """Check 2: the networks of the first sheet of each run that stay within the clamp redraw their thumbnails."""
    from PIL import Image

    side = human.CELL_PX * human.SHEET_SIDE
    parts, passed, values = [], True, {}
    for run in RUNS:
        names = data["order"][run][:human.SHEET_CELLS]
        with Image.open(run_files(folder, run)["sheet"]) as im:
            sheet = np.asarray(im.convert("RGB"))
        redrawn = np.zeros((side, side, 3))
        beyond: set[str] = set()
        for k, name in enumerate(names):
            genome = finished(data["networks"][name])
            if max_periodic_input(genome, renderer.cfg, human.CELL_PX) > ENGINE_CLAMP:
                beyond.add(name)
            row, col = (human.CELL_PX * v for v in divmod(k, human.SHEET_SIDE))
            redrawn[row:row + human.CELL_PX, col:col + human.CELL_PX] = renderer.render_batch(
                [genome], render_size=human.CELL_PX)[0].double().permute(1, 2, 0).numpy()
        coded = human.lossy(redrawn)
        agree = 0
        for k, name in enumerate(names):
            ours, theirs = human.sheet_cell(coded, k), human.sheet_cell(sheet, k)
            corr, gap = human.thumbnail_correlation(ours, theirs), float(np.abs(ours - theirs).mean())
            values[name] = {"correlation": corr, "mean_gap": gap, "beyond_clamp": name in beyond}
            if name not in beyond:
                ok = corr >= human.THUMBNAIL_CORRELATION or gap < THUMBNAIL_GAP
                agree += ok
                passed &= ok
        parts.append(f"run s{run}: {agree} of {len(names) - len(beyond)} within the clamp ({len(beyond)} beyond it)")
    return {"values": values, "pass": bool(passed),
            "text": f"networks of the first sheet that redraw their thumbnails (correlation at least {human.THUMBNAIL_CORRELATION} "
                    f"or a mean gap below {THUMBNAIL_GAP * 255:.0f} gray levels): " + "; ".join(parts)}


def check_depth(networks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check 3: mean depth of the growths against that of their originals. Uses the wiring only."""
    depth = {"network": [n["max_depth"] for n in networks], **{arm: [Genome.from_dict(g).max_depth for n in networks for g in n[arm]] for arm in ARMS}}
    mean = {k: float(np.mean(v)) for k, v in depth.items()}
    ratio = mean["growths"] / mean["network"]
    return {"mean": mean, "ratio": ratio, "pass": abs(ratio - 1.0) <= human.DEPTH_TOLERANCE,
            "text": f"mean depth of the growths {mean['growths']:.2f}, of the originals {mean['network']:.2f}, ratio {ratio:.3f} "
                    f"(within {human.DEPTH_TOLERANCE:.0%}); rewirings {mean['rewirings']:.2f}"}


def sample_settings(args: argparse.Namespace, cfg: Any) -> dict[str, Any]:
    return {"experiment": EXPERIMENT, "seed": SEED, "n": args.n, "rewirings": args.rewirings, "growths": args.growths,
            "runs": list(RUNS), "hidden_nodes": [human.MIN_HIDDEN, human.MAX_HIDDEN], "max_per_root": human.MAX_PER_ROOT,
            "render_size": human.AUDIT["render_size"], "cppn": dict(cfg.__dict__),
            "inputs": {f"s{run}/{p.name}": file_sha256(p) for run in RUNS for p in run_files(args.archive_dir, run).values()}}


def make_sample(args: argparse.Namespace, settings: dict[str, Any], renderer: CPPNRenderer) -> dict[str, Any]:
    """Draw the networks and their null graphs, and run checks 2 and 3."""
    t0 = time.perf_counter()
    data = load_runs(args.archive_dir, renderer.cfg)
    counts = {arm: int(settings[arm]) for arm in ARMS}
    networks: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for root, name in human.draw_order(data["members"], SEED):
        if len(networks) == args.n:
            break
        record = data["networks"][name]
        genome = finished(record)
        problem = picture_problem(genome, renderer, int(human.AUDIT["render_size"]))
        if problem is None:
            graphs, draws = draw_nulls(name, record, counts, renderer)
            short = [arm for arm, c in counts.items() if len(graphs[arm]) < c]
            problem = f"no usable {short[0]} in {human.MAX_DRAWS} draws" if short else None
        if problem is not None:
            skipped[name] = problem
            continue
        networks.append({"id": name, "root": root, "num_hidden": len(record[0].hidden_ids()), "color": record[2], "out_act": record[1],
                         "genome": genome.to_dict(), **graphs, "max_depth": genome.max_depth, "draws": draws})
        if len(networks) % 25 == 0:
            print(f"[sample] {len(networks)} of {args.n} networks, {time.perf_counter() - t0:.0f} s", flush=True)
    if len(networks) < 2:
        raise SystemExit(f"only {len(networks)} networks qualify.")
    totals = {arm: {k: sum(r[k] for n in networks for r in n["draws"][arm]) for k in ("constant", "roundoff", "clamp", "not_placed")} for arm in ARMS}
    unequal = [n["id"] for n in networks for arm in ARMS for g in n[arm]
               if not human.same_parts(Genome.from_dict(n["genome"]), Genome.from_dict(g))]
    return {"settings": settings, "networks": networks, "report": {
        "counts": data["counts"], "skipped": skipped, "draws": totals, "unequal_parts": unequal,
        "thumbnails": check_thumbnails(args.archive_dir, data, renderer), "depth": check_depth(networks)}}


# --- audit ----------------------------------------------------------------------------------------------------------

def released_unit(args: argparse.Namespace, auditor: human.Auditor, unit_dir: Path) -> dict[str, Any]:
    """Check 1: the released networks return their stored proxies through this audit."""
    genomes = {n: import_human_entry(graph_to_entry(load_picbreeder_zip(args.released_dir / f"{n}.zip")), auditor.renderer.cfg)[0].to_dict()
               for n in human.GENOMES}
    unit, _ = human._unit(unit_dir / "released.json", auditor.fingerprint(genomes), lambda: {"audits": {n: auditor(g) for n, g in genomes.items()}})
    parts, passed = [], True
    for name in human.GENOMES:
        stored = human._json(args.control_dir / "units" / name / "picbreeder_levels.json")["audit"]["evolved"]
        old, now = (np.array([math.nan if a.get(m) is None else a[m] for m in human.PROXIES], dtype=np.float64)
                    for a in (stored, unit["audits"][name]))
        gap = np.abs(now - old) / np.maximum(np.abs(old), 1e-12)
        passed &= bool((gap[:2] < 1e-6).all() and (gap[2:] < human.PROXY_TOLERANCE).all())  # a NaN fails
        parts.append(f"{name} {gap.max():.1e}")
    return {"pass": passed, "text": "largest relative change of a stored proxy of the released networks: " + ", ".join(parts)
            + f" (allowed {human.PROXY_TOLERANCE}, none for the novel-map shares)"}


def network_unit(network: Mapping[str, Any], auditor: human.Auditor, unit_dir: Path) -> tuple[dict[str, Any], bool]:
    genomes = {"network": [network["genome"]], **{arm: network[arm] for arm in ARMS}}
    return human._unit(unit_dir / f"{network['id']}.json", auditor.fingerprint(genomes),
                       lambda: {"id": network["id"], "live_unit_rule": human.LIVE_UNIT_RULE,
                                "audits": {arm: [auditor(g) for g in graphs] for arm, graphs in genomes.items()}})


def arrays(units: Sequence[Mapping[str, Any]], measure: Callable[[Mapping[str, Any]], np.ndarray]) -> dict[str, np.ndarray]:
    """Values of the networks ``(n, k)`` and of each arm ``(n, J, k)``."""
    out = {arm: np.array([[measure(a) for a in u["audits"][arm]] for u in units]) for arm in ("network", *ARMS)}
    return {**out, "network": out["network"][:, 0]}


def first_networks_ratio(units: Sequence[Mapping[str, Any]]) -> float | None:
    """Spread of the first 50 networks over that of their rewirings, ``None`` with fewer networks."""
    if len(units) < human.FIRST_NETWORKS:
        return None
    x = arrays([u for u in units[:human.FIRST_NETWORKS] if human.is_complete(u)], human.components)
    score, sd = human.excess(x["network"], x["rewirings"])
    return human.spread_ratio(score.mean(axis=1), (x["rewirings"] / sd).mean(axis=2))


# --- beside the human-bred networks, described ------------------------------------------------------------------------

def beside_human(human_dir: Path, lead: np.ndarray, own: np.ndarray, rewirings: np.ndarray, roots: Sequence[str]) -> dict[str, Any]:
    r"""The stored lead of the human-bred networks over their rewirings, and this lead in their unit.

    ``lead`` is the family means of this sample in its own unit. ``own`` $(n, 4)$ and ``rewirings`` $(n, J, 4)$ are its
    components, read a second time in units of the human-bred sample's pooled SD.
    """
    sample = human._json(human_dir / "sample.json")
    units = [human._json(human_dir / "units" / f"{n['id']}.json") for n in sample["networks"]]
    kept = [(n, u) for n, u in zip(sample["networks"], units) if human.is_complete(u)]
    theirs = arrays([u for _, u in kept], human.components)
    sd = human.pooled_sd(theirs["rewirings"])
    their_lead = human.root_means(((theirs["network"] - theirs["rewirings"].mean(axis=1)) / sd).mean(axis=1)[:, None],
                                  [n["root"] for n, _ in kept])[:, 0]
    ours = human.root_means(((own - rewirings.mean(axis=1)) / sd).mean(axis=1)[:, None], roots)[:, 0]
    return {"human_lead": float(their_lead.mean()), "families": [len(their_lead), len(lead)],
            "difference_each_in_its_unit": [float(their_lead.mean() - lead.mean()), *welch_interval(their_lead, lead)],
            "this_lead_in_the_human_unit": [float(ours.mean()), *paired_t_interval(ours)],
            "difference_in_the_human_unit": [float(their_lead.mean() - ours.mean()), *welch_interval(their_lead, ours)]}


# --- analysis -------------------------------------------------------------------------------------------------------

def analyze(sample: Mapping[str, Any], units: Sequence[Mapping[str, Any]], check1: Mapping[str, Any], requested_n: int,
            forget_steps: int, human_dir: Path | None) -> tuple[dict[str, Any], list[str]]:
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
    kept = [(n, u) for n, u in zip(sample["networks"], units, strict=True) if human.is_complete(u)]
    lost = [u["id"] for u in units if not human.is_complete(u)]
    if len(kept) < 2:
        raise SystemExit("fewer than two networks with complete audits; no analysis.")
    roots = [n["root"] for n, _ in kept]
    five, four = arrays([u for _, u in kept], human.proxies_toward_reuse), arrays([u for _, u in kept], human.components)
    scores = {arm: human.excess(four["network"], four[arm])[0] for arm in ARMS}  # each (n, 4)
    sd4 = human.pooled_sd(four["rewirings"])
    null_composite = (four["rewirings"] / sd4).mean(axis=2)  # (n, J)
    ratio = first_networks_ratio(units)

    _check("1", check1["pass"], check1["text"])
    _check("2", report["thumbnails"]["pass"], report["thumbnails"]["text"])
    _check("3", report["depth"]["pass"], report["depth"]["text"])
    left_out = human.root_means((null_composite[:, 0] - null_composite[:, 1:].mean(axis=1))[:, None], roots)[:, 0]
    lo, hi = paired_t_interval(left_out)
    _check("4", lo <= 0.0 <= hi, f"first rewiring scored against the others: {left_out.mean():+.3f} SD [{lo:+.3f}, {hi:+.3f}], zero expected")
    _check("parts", not report["unequal_parts"], f"{len(report['unequal_parts'])} rewirings or growths differ from their network in nodes, activations, biases or weights")
    _check("audits", not lost, f"{len(lost)} of {len(units)} networks left out because an audit failed or a proxy is not finite {lost or ''}".rstrip())
    failed = [f"CHECK {k}" for k, c in checks.items() if not c["pass"]]
    _say(human.rule_text(ratio, requested_n))
    if human.sample_rule(ratio, requested_n)[0]:
        raise SystemExit("no analysis: the sample size is not the one that the rule fixes.")

    departs = [f"{k} {v}" for k, v in {**{k: settings[k] for k in ("rewirings", "growths")}, "forget_steps": forget_steps}.items() if v != PROTOCOL[k]]
    wanted = human.LARGER_N if ratio is not None and ratio > human.SPREAD_LIMIT else PROTOCOL["n"]
    if len(units) != wanted:
        departs.append(f"{len(units)} networks instead of {wanted}")
    mark = (f" [NOT VALID AS IT STANDS: {', '.join(failed)} failed]" if failed else "") + (f" [NOT THE RULE: {'; '.join(departs)}]" if departs else "")

    columns = {arm: scores[arm].mean(axis=1) for arm in ARMS}  # every comparison is one column; the unit is the family
    alone = human.excess(five["network"], five["rewirings"])[0]  # (n, 5)
    columns.update({m: alone[:, k] for k, m in enumerate(human.PROXIES)})
    columns["without symmetry energy"] = np.delete(scores["rewirings"], human.COMPONENTS.index(human.PROXIES[2]), axis=1).mean(axis=1)
    values = human.root_means(np.stack(list(columns.values()), axis=1), roots)  # (families, comparisons)
    p = human.random_sign_flip(values, draws=human.SIGN_DRAWS, seed=SEED)
    result = {}
    for k, name in enumerate(columns):
        lo, hi = paired_t_interval(values[:, k])
        result[name] = {"n": len(values), "mean": float(values[:, k].mean()), "sd": sample_sd(values[:, k]), "ci_low": lo, "ci_high": hi,
                        "p_two_sided": float(p[k]), "positive": int((values[:, k] > 0).sum())}

    def _text(r: Mapping[str, Any]) -> str:
        return f"{r['mean']:+.3f} SD [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], SD {r['sd']:.3f}, positive {r['positive']}/{r['n']}, sign-flip p = {r['p_two_sided']:.2g}"

    primary, growth = result["rewirings"], result["growths"]
    verdict = decide((primary["ci_low"], primary["ci_high"]))
    both = "; both criteria are met, the refutation counts" if verdict == "refuted" and primary["ci_low"] > 0 else ""
    _say(f"PRIMARY composite over own rewirings: {_text(primary)}; {len(kept)} networks, {len(values)} families; "
         f"pooled SD of the composite within rewirings {float(human.pooled_sd(null_composite)):.3f}{mark}")
    _say(f"VERDICT, networks bred under random choice lead their own rewirings: {verdict}{both}{mark}")
    _say(f"SECOND composite over own growths: {_text(growth)}{mark}")
    holm = holm_adjust({m: result[m]["p_two_sided"] for m in human.PROXIES})
    for m in human.PROXIES:
        _say(f"Proxy alone, over rewirings, signed toward reuse, {m}: {_text(result[m])}, Holm over five {holm[m]:.2g}")
    _say(f"Composite without symmetry energy, over rewirings: {_text(result['without symmetry energy'])}")
    beside = None
    if human_dir is not None:
        beside = beside_human(human_dir, values[:, list(columns).index("rewirings")], four["network"], four["rewirings"], roots)
        _say("Beside the human-bred networks, described; the two were bred by different engines: their stored lead over their "
             f"rewirings {beside['human_lead']:+.3f} SD; difference, each in its own unit, "
             + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*beside["difference_each_in_its_unit"])
             + "; this lead in the unit of the human-bred sample " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*beside["this_lead_in_the_human_unit"])
             + "; difference in that unit " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*beside["difference_in_the_human_unit"]))
    _say("Drawn again: " + "; ".join(f"{ARMS[a]} {d['constant']} constant, {d['roundoff']} not determined in float32, "
                                     f"{d['clamp']} beyond the clamp, {d['not_placed']} without room" for a, d in report["draws"].items())
         + f". Networks passed over {len(report['skipped'])}, of them beyond the clamp {sum(v == 'clamp' for v in report['skipped'].values())}")
    return {"experiment": EXPERIMENT, "checks": checks, "failed_checks": failed, "departures": departs, "spread_ratio_first_networks": ratio,
            "primary": primary, "growths": growth, "verdict": verdict, "proxies": {m: result[m] for m in human.PROXIES}, "holm_p": holm,
            "without_symmetry_energy": result["without symmetry energy"], "beside_human": beside, "networks_left_out": lost,
            "composite_by_network": {n["id"]: {arm: float(columns[arm][i]) for arm in ARMS} for i, (n, _) in enumerate(kept)},
            "component_means": {arm: dict(zip(human.COMPONENTS, scores[arm].mean(axis=0).tolist())) for arm in ARMS},
            "sample": {**report, "thumbnails": {k: v for k, v in report["thumbnails"].items() if k != "values"}}}, lines


# --- command line ---------------------------------------------------------------------------------------------------

def find_problems(args: argparse.Namespace) -> list[str]:
    needed = [*(p for run in RUNS for p in run_files(args.archive_dir, run).values()),
              *(args.released_dir / f"{n}.zip" for n in human.GENOMES),
              *(args.control_dir / "units" / n / "picbreeder_levels.json" for n in human.GENOMES),
              args.human_dir / "sample.json"]
    return [f"missing: {p}" for p in needed if not p.exists()]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("all", *human.STAGES), default="all")
    p.add_argument("--archive-dir", type=human._path, default="data/picbreeder_vlm_random")
    p.add_argument("--released-dir", type=human._path, default="data/external/kumar2025_fer_picbreeder_genomes")
    p.add_argument("--control-dir", type=human._path, default="outputs/paper1/picbreeder_positive_control")
    p.add_argument("--human-dir", type=human._path, default="outputs/paper1/human_bred_control")
    p.add_argument("--output-dir", type=human._path, default="outputs/paper1/m8_random_selection")
    p.add_argument("--n", type=int, default=PROTOCOL["n"], help=f"{human.LARGER_N} extends a finished run if the rule asks for it.")
    p.add_argument("--rewirings", type=int, default=PROTOCOL["rewirings"])
    p.add_argument("--growths", type=int, default=PROTOCOL["growths"])
    p.add_argument("--forget-steps", type=int, default=PROTOCOL["forget_steps"])
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Reuse the units whose fingerprint matches.")
    p.add_argument("--go-on", action="store_true", help="Go on after a failed check 1, 2 or 3; the verdict names it.")
    p.add_argument("--dry-run", action="store_true", help="Check the inputs and print the plan; load nothing and write nothing.")
    args = p.parse_args(argv)
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine.")
    if min(args.n, args.rewirings, args.growths) < 2:
        raise SystemExit("--n, --rewirings and --growths must be at least 2.")
    torch.set_num_threads(int(args.num_threads))
    out: Path = args.output_dir
    problems = find_problems(args)
    if args.dry_run:
        audits = args.n * (1 + args.rewirings + args.growths)
        print(f"plan of {EXPERIMENT}: {args.n} networks, each with {args.rewirings} rewirings and {args.growths} growths; {audits} audits and "
              f"{len(human.GENOMES)} of the released networks; output folder {out} ({'exists' if out.exists() else 'new'}); threads {args.num_threads}")
        for text in problems:
            print(f"  problem: {text}")
        print(f"READY: {'no, ' + str(len(problems)) + ' problems' if problems else 'yes'}")
        return
    if problems:
        raise SystemExit("cannot start:\n  " + "\n  ".join(problems))
    marker = out / "manifest.json"
    if out.exists() and any(out.iterdir()) and not (marker.exists() and human._json(marker).get("experiment") == EXPERIMENT):
        raise SystemExit(f"{out} holds results of something else; choose another folder.")
    cfg = load_config(REPO_ROOT / human.BASE_CONFIG).cppn
    cfg.render_size = int(human.AUDIT["render_size"])
    stages = human.STAGES if args.stage == "all" else (args.stage,)
    unit_dir = out / "units"
    if "audit" in stages and unit_dir.exists() and any(unit_dir.glob("*.json")) and not args.resume:
        raise SystemExit(f"{unit_dir} holds finished units; pass --resume or choose another folder.")

    renderer = CPPNRenderer(cfg, device="cpu")
    settings = json.loads(json.dumps(sample_settings(args, cfg)))
    path = out / "sample.json"
    stored = human._json(path) if path.exists() else None
    if "sample" in stages and (stored is None or stored["settings"] != settings):
        if stored is not None and human._without_n(stored["settings"]) != human._without_n(settings) and unit_dir.exists() and any(unit_dir.glob("*.json")):
            raise SystemExit(f"{path} was drawn under other settings and has finished units; choose another folder.")
        sample = json.loads(json.dumps(make_sample(args, settings, renderer)))
        if stored is not None and human._without_n(stored["settings"]) == human._without_n(settings):
            common = min(len(stored["networks"]), len(sample["networks"]))
            if stored["networks"][:common] != sample["networks"][:common]:
                raise SystemExit("the first networks of the new sample differ from those of the stored one; nothing written.")
        write_json_atomic(marker, {"experiment": EXPERIMENT, "settings": settings})
        (out / ".gitignore").write_text("# Networks of the picbreeder-vlm archive (CC BY-NC 4.0).\nsample.json\nsample.json.tmp\n", encoding="utf-8")
        write_json_atomic(path, sample)
        stored = sample
    if stored is None or stored["settings"] != settings:
        raise SystemExit(f"{path} is missing or was drawn under other settings; run --stage sample first.")
    sample = stored
    report = sample["report"]
    print(f"[sample] {len(sample['networks'])} networks of {len({n['root'] for n in sample['networks']})} families; "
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
    auditor = human.Auditor(renderer, args.forget_steps)
    if "audit" in stages:
        _gate(2, report["thumbnails"])
        _gate(3, report["depth"])
        _gate(1, released_unit(args, auditor, unit_dir))
        t0, made, units = time.perf_counter(), 0, []
        for i, network in enumerate(sample["networks"], start=1):
            unit, new = network_unit(network, auditor, unit_dir)
            units.append(unit)
            made += new
            if new:
                print(f"[audit] {i}/{len(sample['networks'])} {network['id']}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
            if i == human.FIRST_NETWORKS:
                print(human.rule_text(first_networks_ratio(units), args.n), flush=True)
        print(f"[audit] {made} units computed, {len(units) - made} reused", flush=True)
    if "analyze" not in stages:
        return

    auditor = human.Auditor(renderer, args.forget_steps, stored_only=True)
    check1 = released_unit(args, auditor, unit_dir)
    units = [network_unit(n, auditor, unit_dir)[0] for n in sample["networks"]]
    result, lines = analyze(sample, units, check1, args.n, args.forget_steps, args.human_dir)
    target = out / "analysis.json"
    write_json_atomic(target, result)
    write_provenance(target, build_provenance({"settings": settings, "audit": auditor.settings, "sweep_seed": human.SWEEP_SEED, "sign_draws": human.SIGN_DRAWS},
                                              repo_root=REPO_ROOT, upstream={u["id"]: u["fingerprint"] for u in units}))
    first = next(i for i, text in enumerate(lines) if text.startswith("PRIMARY"))
    body = ["# Networks bred under random choice against rewirings and growths of their own parts (M8)", "", "## Checks", "",
            *(f"{t}\n" for t in lines[:first]), "## Outcome", "", *(f"{t}\n" for t in lines[first:])]
    (out / "REPORT.md").write_text("\n".join(body), encoding="utf-8")
    print(f"wrote {target} and {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()

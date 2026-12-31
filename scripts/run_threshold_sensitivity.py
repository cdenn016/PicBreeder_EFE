r"""The measurement paper's counts of distinct maps at other correlation thresholds.

A map is distinct when $|\rho(h, m)| \le \theta_\rho$ against every input map and every distinct map counted before it.
Every study used $\theta_\rho = 0.98$. This script counts the stored graphs again at the thresholds of ``CORRELATIONS``
and reads the composite leads and the gaps from dense twins at each. It was written on 30 December 2026, after the
outcomes of all the studies were known, and what it reports is described: no claim or verdict rests on it. The
thresholds were fixed in this file before it was run.

The composite of ``run_human_bred_control.py`` depends on the threshold only through its two map shares, so the other
three measures are read from the stored audits. At $\theta_\rho = 0.98$ every graph must return its stored shares and
every lead its stored value; a graph or lead that does not is reported.

Stage ``count`` writes one file per set under ``<output-dir>``; stage ``analyze`` writes ``analysis.json``. The twins
of the concept networks were not stored and are trained again with their stored seeds, as in run M3.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _early_threads(argv: list[str], default: str = "6") -> str:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--num-threads="):
            return tok.split("=", 1)[1]
    return default


if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = _early_threads(sys.argv[1:])
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "llm_efe_picbreeder" / "scripts", REPO_ROOT / "scripts", REPO_ROOT / "llm_efe_picbreeder" / "src", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_one_count_rule as m3  # noqa: E402
from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, _deduplicate_novel_maps  # noqa: E402
from efe_picbreeder.diagnostics.one_count_rule import THRESHOLDS, GraphMaps, image_maps, shares  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer  # noqa: E402
from efe_picbreeder.stats import paired_t_interval  # noqa: E402

CORRELATIONS: tuple[float, ...] = (0.90, 0.95, 0.98, 0.99, 0.999)
STORED = "0.98"
PAPER1 = Path("outputs") / "paper1"
SETS: tuple[str, ...] = ("bred", "degree", "matched", "random_bred", "searched", "heroes", "text_nulls", "text")
_count_maps_098 = m3.count_maps


def key_of(t: float) -> str:
    return f"{t:g}"


def count_at_all(graph: GraphMaps) -> dict[str, Any]:
    """The counts of ``count_maps`` with, under ``at``, the distinct maps at every correlation threshold."""
    counts: dict[str, Any] = _count_maps_098(graph)
    own = [layer[mask] for layer, mask in zip(graph.layers, graph.own)]
    counts["at"] = {
        key_of(t): {label: _deduplicate_novel_maps(own, graph.inputs, t, theta)[0] for label, theta in THRESHOLDS.items()}
        for t in CORRELATIONS
    }
    return counts


def at(counts: Mapping[str, Any], t: str) -> dict[str, int]:
    """``counts`` with the distinct maps of threshold ``t``."""
    return {**counts, **{f"distinct_{label}": counts["at"][t][label] for label in THRESHOLDS}}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --- counting --------------------------------------------------------------------------------------------------------


def _image_counts(raw: Mapping[str, Any], renderer: CPPNRenderer) -> dict[str, Any]:
    canonical = canonicalize_for_renderer(Genome.from_dict(dict(raw)))
    model = LayerizedCPPN(canonical, renderer)
    return count_at_all(image_maps(model, renderer, canonical, render_size=m3.RENDER_SIZE))


def _renderer(sample: Mapping[str, Any]) -> CPPNRenderer:
    return CPPNRenderer(CPPNConfig(**{**sample["settings"]["cppn"], "render_size": m3.RENDER_SIZE}), device="cpu")


def _searched_renderer() -> CPPNRenderer:
    import run_knn_clone_control as knn
    import run_searched_network_control as m1

    cfg = knn.build_cfg(knn.ALL_ARMS[m1.ARM], 30001, exp_name=m1.ARM, **m1.RULE_BUDGET).cppn
    return CPPNRenderer(cfg, device="cpu")


def count_graphs(root: Path, name: str) -> dict[str, Any]:
    """Counts of every graph of one image set, keyed ``unit|arm|draw``; graphs whose audit failed are skipped."""
    folder, file, arms = {
        "bred": ("human_bred_control", "sample.json", ("rewirings", "growths", "random_graphs")),
        "degree": ("m2_degree_rewirings", "degrees.json", ("rewirings",)),
        "matched": ("m6_picture_matched_rewirings", "matched.json", ("matched",)),
        "random_bred": ("m8_random_selection", "sample.json", ("rewirings", "growths")),
        "searched": ("m1_selector_searches", "sample.json", ("rewirings", "growths")),
    }[name]
    sample = _json(root / PAPER1 / folder / file)
    renderer = _searched_renderer() if name == "searched" else _renderer(sample)
    out: dict[str, Any] = {}
    for i, net in enumerate(sample["networks"]):
        audits = _json(root / PAPER1 / folder / "units" / f"{net['id']}.json")["audits"]
        for arm in ("network", *arms):
            genomes = [net["genome"]] if arm == "network" else net[arm]
            for k, (raw, audit) in enumerate(zip(genomes, audits[arm], strict=True)):
                if "failed" not in audit:
                    out[f"{net['id']}|{arm}|{k}"] = _image_counts(raw, renderer)
        if (i + 1) % 25 == 0:
            print(f"  {name}: {i + 1}/{len(sample['networks'])} networks", flush=True)
    return out


def count_rows(root: Path, name: str, out_dir: Path) -> list[dict[str, Any]]:
    """Rows of run M3 for the twin comparisons, each with the counts at every threshold."""
    m3.count_maps = count_at_all
    if name == "heroes":
        return m3.count_heroes(root, 0)
    if name == "text_nulls":
        return m3.count_text_nulls(root, 0)
    cfg = m3._track1_config(root)
    datasets: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for path in sorted((root / m3.TRACK1 / "units" / "twins").glob("*.json")):
        target = out_dir / "text_units" / path.name
        if target.exists():
            rows.extend(_json(target))
            continue
        t0 = time.perf_counter()
        unit = _json(path)
        datasets.setdefault(unit["teacher"], m3._load_dataset(cfg, unit["teacher"]))
        found = m3.text_unit(cfg, unit, datasets[unit["teacher"]])
        write_json_atomic(target, found)
        rows.extend(found)
        print(f"  text {path.stem}: {time.perf_counter() - t0:.1f} s", flush=True)
    return rows


# --- analysis --------------------------------------------------------------------------------------------------------


def _with_shares(audit: Mapping[str, Any], counts: Mapping[str, Any], t: str) -> dict[str, Any]:
    s = shares(at(counts, t))
    return {**audit, "novel_map_fraction": s["own_all_1e-4"], "novel_map_fraction_active": s["own_live_1e-3"]}


def _audits(root: Path, folder: str, counts: Mapping[str, Any], t: str, arms: Sequence[str], name: str) -> dict[str, Any]:
    units = _json(root / PAPER1 / folder / name)["networks"]
    out = {}
    for net in units:
        stored = _json(root / PAPER1 / folder / "units" / f"{net['id']}.json")["audits"]
        out[net["id"]] = {
            arm: [a if "failed" in a else _with_shares(a, counts[f"{net['id']}|{arm}|{k}"], t) for k, a in enumerate(stored[arm])]
            for arm in ("network", *arms)
        }
    return out


def stored_mismatches(root: Path, folder: str, counts: Mapping[str, Any]) -> list[str]:
    """Graphs whose recount at 0.98 differs from a stored share. The bred live shares are those recounted."""
    recount = root / PAPER1 / "live_unit_recount" / "rows.json"
    live = {r["name"] + "|" + r["group"]: float(r["fraction"]) for r in _json(recount) if r["source"] == "human_bred"}
    wrong = []
    for name, c in counts.items():
        unit, arm, k = name.split("|")
        audit = _json(root / PAPER1 / folder / "units" / f"{unit}.json")["audits"][arm][int(k)]
        s = shares(at(c, STORED))
        want_live = audit.get("novel_map_fraction_active")
        if folder == "human_bred_control":
            want_live = live.get(f"{unit}/{k}|{arm}", want_live)
        for got, want in ((s["own_all_1e-4"], audit.get("novel_map_fraction")), (s["own_live_1e-3"], want_live)):
            if want is not None and math.isfinite(want) and not math.isclose(got, want, abs_tol=1e-9):
                wrong.append(name)
                break
    return wrong


def _summary(values: np.ndarray) -> dict[str, Any]:
    low, high = paired_t_interval(values)
    return {"n": int(values.size), "mean": float(values.mean()), "ci_low": low, "ci_high": high}


def _leads(own: list[dict[str, Any]], nulls: list[list[dict[str, Any]]], scale_from: list[list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Composite and share component of the networks over the mean of their graphs, in the pooled SD of ``scale_from``."""
    import run_human_bred_control as hb

    keep = [
        i for i in range(len(own))
        if all("failed" not in a and np.isfinite(hb.components(a)).all() for a in (own[i], *nulls[i], *(scale_from or nulls)[i]))
    ]
    o = np.array([hb.components(own[i]) for i in keep])  # (n, 4)
    r = np.array([[hb.components(a) for a in nulls[i]] for i in keep])  # (n, J, 4)
    scale = hb.pooled_sd(np.array([[hb.components(a) for a in (scale_from or nulls)[i]] for i in keep]))
    z = (o - r.mean(axis=1)) / scale
    return {"composite": _summary(z.mean(axis=1)), "shares": _summary(z[:, 0])}


def leads(root: Path, counts: Mapping[str, Mapping[str, Any]], t: str) -> dict[str, Any]:
    """The composite leads of the paper at one threshold."""
    bred = _audits(root, "human_bred_control", counts["bred"], t, ("rewirings", "growths", "random_graphs"), "sample.json")
    degree = _audits(root, "m2_degree_rewirings", counts["degree"], t, ("rewirings",), "degrees.json")
    matched = _audits(root, "m6_picture_matched_rewirings", counts["matched"], t, ("matched",), "matched.json")
    random_bred = _audits(root, "m8_random_selection", counts["random_bred"], t, ("rewirings", "growths"), "sample.json")
    searched = _audits(root, "m1_selector_searches", counts["searched"], t, ("rewirings", "growths"), "sample.json")
    out: dict[str, Any] = {}

    def _pairs(table: Mapping[str, Any], arm: str, ids: Sequence[str]) -> tuple[list[Any], list[Any]]:
        return [table[i]["network"][0] for i in ids], [table[i][arm] for i in ids]

    for arm in ("rewirings", "growths", "random_graphs"):
        out[f"bred over {arm}"] = _leads(*_pairs(bred, arm, list(bred)))
    released = {n["id"] for n in _json(root / PAPER1 / "m2_degree_rewirings" / "degrees.json")["networks"] if n["released"]}
    ids = [i for i in degree if i not in released]
    out["bred over degree-preserving"] = _leads(*_pairs(degree, "rewirings", ids))
    ids = [i for i in matched if i not in released]
    own, nulls = _pairs(matched, "matched", ids)
    out["bred over picture-matched"] = _leads(own, nulls, scale_from=[bred[i]["rewirings"] for i in ids])
    for label, table in (("random-bred", random_bred), ("searched", searched)):
        for arm in ("rewirings", "growths"):
            out[f"{label} over {arm}"] = _leads(*_pairs(table, arm, list(table)))
    return out


def gaps(rows: Mapping[str, list[dict[str, Any]]], t: str) -> dict[str, Any]:
    """The gaps from dense twins and from rewirings at one threshold."""
    swapped = {name: [{**r, "counts": at(r["counts"], t)} for r in found] for name, found in rows.items()}
    out: dict[str, Any] = {}
    for rule in ("own_live_1e-3", "norelay_live_1e-3", "slots_all_1e-3"):
        g = m3.image_twin_gaps(swapped["heroes"], "layerized_sgd", rule)
        out[f"image twin gap, {rule}"] = {"network": g["network"], "other": g["twin"], "gap": g["gap"]["mean"], "ci95": g["gap"]["ci95"]}
        c = m3.text_twin_gaps(swapped["text"], "sgd", rule, m3.LLM_TEACHERS)
        out[f"concept twin gap, {rule}"] = {"network": c["network"], "other": c["twin"], "gap": c["gap"]["mean"], "ci95": c["gap"]["ci95"]}
        out[f"concept D, {rule}"] = {"gap": c["D"]["mean"], "ci95": c["D"]["ci95"]}
        n = m3.text_null_gaps(swapped["text_nulls"], rule, "rewired", m3.LLM_TEACHERS)
        out[f"concept minus rewirings, {rule}"] = {"network": n["network"], "other": n["null"], "gap": n["difference"]["mean"], "ci95": n["difference"]["ci95"]}
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--stage", choices=("count", "analyze", "all"), default="all")
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.num_threads)
    out_dir = args.output_dir or args.root / PAPER1 / "threshold_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("count", "all"):
        for name in args.sets:
            target = out_dir / f"counts_{name}.json"
            if target.exists():
                print(f"[count] {name}: stored", flush=True)
                continue
            t0 = time.perf_counter()
            found = count_rows(args.root, name, out_dir) if name in ("heroes", "text", "text_nulls") else count_graphs(args.root, name)
            write_json_atomic(target, found)
            print(f"[count] {name}: {len(found)} graphs, {time.perf_counter() - t0:.0f} s", flush=True)
    if args.stage == "count":
        return

    folders = {"bred": "human_bred_control", "degree": "m2_degree_rewirings", "matched": "m6_picture_matched_rewirings",
               "random_bred": "m8_random_selection", "searched": "m1_selector_searches"}
    counts = {name: _json(out_dir / f"counts_{name}.json") for name in SETS}
    mismatches: dict[str, Any] = {name: stored_mismatches(args.root, folder, counts[name]) for name, folder in folders.items()}
    rows = {name: counts[name] for name in ("heroes", "text", "text_nulls")}
    for name, found in rows.items():
        stored = [{**r, "counts": at(r["counts"], STORED)} for r in found]
        mismatches[name] = [f"{r['unit']}/{r['group']}" for r in stored if not m3._returned(r, True)]
    result: dict[str, Any] = {"correlations": [key_of(t) for t in CORRELATIONS], "mismatches_at_0.98": mismatches, "by_threshold": {}}
    for t in result["correlations"]:
        result["by_threshold"][t] = {**leads(args.root, counts, t), **gaps(rows, t)}
    write_json_atomic(out_dir / "analysis.json", result)
    for name, wrong in mismatches.items():
        print(f"[check] {name}: {len(wrong)} graphs differ from their stored shares at 0.98 {wrong[:3]}")
    for label in result["by_threshold"][STORED]:
        cells = []
        for t in result["correlations"]:
            r = result["by_threshold"][t][label]
            if "composite" in r:
                c = r["composite"]
                cells.append(f"{t}: {c['mean']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]")
            else:
                cells.append(f"{t}: {r['gap']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
        print(f"{label:45s} " + "  ".join(cells))


if __name__ == "__main__":
    main()

r"""Distinct activation maps of both sets of networks and their dense twins under one counting rule (run M3).

Reading rule: ``docs/reading-rules_2026-12-29_m3.md``. Nothing is searched. Stored networks and stored image twins
are counted again. The twins of the concept networks were not stored and are trained again with the stored seeds.

Sets: ``heroes`` (ten image networks and their stored SGD, ReLU and wide ReLU twins), ``bred`` (the 150 human-bred
networks with their rewirings, growths and random graphs), ``released`` (the three released Picbreeder networks with
their rewirings and random graphs), ``text`` (Track 1 networks and one rewiring each, twins trained again) and
``text_nulls`` (Track 1 networks against 20 rewirings and 20 redrawn graphs, 100 seeds).

``--stage count`` writes ``rows_<set>.json`` (the set ``text`` also one file per unit), ``--stage analyze`` reads
them and writes ``analysis.json`` and ``M3_REPORT.md``; with ``--empty-graphs-return-zero`` (added after the outcome
of the first run) it reads a stored 0 of a graph without a hidden unit as returned. ``--root`` is the checkout that holds the stored results;
the output folder is read and written there. The code is that of the checkout this script lies in.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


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

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "llm_efe_picbreeder" / "scripts", REPO_ROOT / "scripts", REPO_ROOT / "llm_efe_picbreeder" / "src", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from efe_picbreeder.config import CPPNConfig, load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, ReLUCPPN  # noqa: E402
from efe_picbreeder.diagnostics.one_count_rule import (  # noqa: E402
    PRIMARY_RULE,
    RULES,
    count_maps,
    field_maps,
    image_maps,
    shares,
)
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer, render_is_fp32_determined  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import exact_sign_flip_test, paired_t_interval, sample_sd  # noqa: E402

EXPERIMENT = "m3_one_count_rule"
SCHEMA = 1
SETS: tuple[str, ...] = ("heroes", "bred", "released", "text", "text_nulls")
RENDER_SIZE = 112
SIGN_DRAWS, SIGN_SEED = 1_000_000, 20_261_229
FIT_R2, FIT_PSNR = 0.99, 38.0
RETRAINED_SHARE = 0.95  # check 2: twins that must return their stored share under the stored rule
HERO_TWINS: tuple[str, ...] = ("layerized_sgd", "relu_mlp", "relu_mlp_w2", "relu_mlp_w4")
TEXT_TWINS: tuple[str, ...] = ("sgd", "relu")
PAPER1 = Path("outputs") / "paper1"
TRACK1 = Path("llm_efe_picbreeder") / "outputs" / "paper2" / "phase1_track1_random_graphs"
STORED_TWIN_RUNS: dict[str, Path] = {
    "selector control": PAPER1 / "selector_ablated_ufr_dense_v2",
    "random graphs": PAPER1 / "rconstruct_twins",
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def row(set_name: str, unit: str, group: str, counts: dict[str, int], stored: dict[str, float], **extra: Any) -> dict[str, Any]:
    """One counted graph. ``stored`` holds the values of the rules its study already recorded; null reads as NaN."""
    values = shares(counts)
    stored = {rule: math.nan if value is None else float(value) for rule, value in stored.items()}
    same = all(
        (math.isnan(values[rule]) and not math.isfinite(value)) or math.isclose(values[rule], value, abs_tol=1e-9)
        for rule, value in stored.items()
    )
    return {"set": set_name, "unit": unit, "group": group, "counts": counts, "stored": stored, "reproduced": same, **extra}


def _image_counts(genome: Genome, renderer: CPPNRenderer) -> tuple[dict[str, int], LayerizedCPPN, Genome]:
    canonical = canonicalize_for_renderer(genome)
    model = LayerizedCPPN(canonical, renderer)
    return count_maps(image_maps(model, renderer, canonical, render_size=RENDER_SIZE)), model, canonical


# --- the image sets ------------------------------------------------------------------------------------------------


def count_heroes(root: Path, limit: int) -> list[dict[str, Any]]:
    import run_kumar_alignment as rka

    rka.ROOT = root
    rka.UFR_RUNS_DIR = root / PAPER1 / "ufr_forgetting_10seed" / "runs"
    rka.HERO_CHECKPOINTS = {42: (root / PAPER1 / "hero_run", rka.MATCHED_CKPT_NAME)}
    kumar = root / PAPER1 / "kumar_alignment_10seed"
    summary = _json(kumar / "summary.json")
    fitted = _json(root / PAPER1 / "twin_fit_2026_12_24" / "summary.json")["heroes"]["genomes"]
    rows: list[dict[str, Any]] = []
    for seed in summary["seeds"][: limit or None]:
        genome, renderer, meta = rka.load_hero_checkpoint(int(seed), torch.device("cpu"))
        if meta["genome_id"] != summary["per_seed"][str(seed)]["meta"]["genome_id"]:
            raise RuntimeError(f"seed {seed}: checkpoint winner {meta['genome_id']} is not the audited genome")
        recorded = fitted[str(seed)]

        def _stored(name: str) -> dict[str, float]:
            return {"own_all_1e-4": recorded[name]["novel_map_fraction"], "own_live_1e-3": recorded[name]["novel_map_fraction_active"]}

        oracle = LayerizedCPPN(genome, renderer)
        counts = count_maps(image_maps(oracle, renderer, genome, render_size=RENDER_SIZE))
        rows.append(row("heroes", str(seed), "network", counts, _stored("evolved")))
        for twin in HERO_TWINS:
            ckpt = torch.load(kumar / "models" / f"seed_{seed}_{twin}.pt", map_location="cpu", weights_only=False)
            if twin == "layerized_sgd":
                model: Any = oracle.clone_model()
                model.load_state_dict(ckpt["state_dict"])
                model.mark_all_hidden_units_trained()
            else:
                model = ReLUCPPN(layer_widths=ckpt["layer_widths"], renderer=renderer)
                model.load_state_dict(ckpt["state_dict"])
            counts = count_maps(image_maps(model, renderer, render_size=RENDER_SIZE))
            rows.append(row("heroes", str(seed), twin, counts, _stored(twin), fit={k: recorded[twin][k] for k in ("r2", "psnr")}))
        print(f"  heroes seed {seed}", flush=True)
    return rows


def _recounted_live(root: Path, source: str) -> dict[tuple[str, str], float]:
    """Live-unit fractions that ``recount_live_units.py`` recounted, by (group, name); empty without its file."""
    path = root / PAPER1 / "live_unit_recount" / "rows.json"
    if not path.exists():
        return {}
    return {(r["group"], r["name"]): float(r["fraction"]) for r in _json(path) if r["source"] == source}


def _stored_image(audit: dict[str, Any], live: float | None) -> dict[str, float]:
    stored = {"own_all_1e-4": float(audit["novel_map_fraction"])}
    if live is not None:
        stored["own_live_1e-3"] = live
    return stored


def count_bred(root: Path, limit: int) -> list[dict[str, Any]]:
    folder = root / PAPER1 / "human_bred_control"
    sample = _json(folder / "sample.json")
    renderer = CPPNRenderer(CPPNConfig(**{**sample["settings"]["cppn"], "render_size": RENDER_SIZE}), device="cpu")
    live = _recounted_live(root, "human_bred")
    rows: list[dict[str, Any]] = []
    for net in sample["networks"][: limit or None]:
        audits = _json(folder / "units" / f"{net['id']}.json")["audits"]
        for arm, group in (("network", "network"), ("rewirings", "rewirings"), ("growths", "growths"), ("random_graphs", "random_graphs")):
            genomes = [net["genome"]] if arm == "network" else net[arm]
            for k, (raw, audit) in enumerate(zip(genomes, audits[arm], strict=True)):
                if "failed" in audit:
                    continue
                counts, _, _ = _image_counts(Genome.from_dict(raw), renderer)
                stored = _stored_image(audit, live.get((arm, f"{net['id']}/{k}")))
                rows.append(row("bred", str(net["id"]), group, counts, stored, draw=k))
    return rows


def count_released(root: Path, limit: int) -> list[dict[str, Any]]:
    cfg = load_config(REPO_ROOT / "configs" / "picbreeder_exact_rff.yaml").cppn
    renderer = CPPNRenderer(CPPNConfig(**{**cfg.__dict__, "render_size": RENDER_SIZE}), device="cpu")
    live = _recounted_live(root, "positive_control")
    groups = {"picbreeder": "network", "r1": "random_graphs", "r2": "rewirings"}  # the stored control's cells
    rows: list[dict[str, Any]] = []
    for path in sorted((root / PAPER1 / "picbreeder_positive_control" / "units").glob("*/*.json"))[: limit or None]:
        record = _json(path)
        if "genome" not in record or "failed" in record["audit"] or not render_is_fp32_determined(record["audit"]):
            continue
        counts, _, _ = _image_counts(Genome.from_dict(record["genome"]), renderer)
        name = f"{path.parent.name}/{path.stem}"
        stored = _stored_image(record["audit"]["evolved"], live.get((record["cell"], name)))
        rows.append(row("released", path.parent.name, groups[record["cell"]], counts, stored, draw=path.stem))
    return rows


# --- the concept sets ----------------------------------------------------------------------------------------------


def _track1_config(root: Path) -> dict[str, Any]:
    import run_track1_random_graphs as rg

    cfg = rg.load_config(rg.DEFAULT_CONFIG)
    cfg["experiment"]["output_dir"] = str(root / TRACK1)  # read only: its corpus files and units
    return cfg


def text_unit(cfg: dict[str, Any], unit: dict[str, Any], dataset: Any) -> list[dict[str, Any]]:
    """One stored unit of stage 1: its networks and their twins, trained as ``_audit_single_elite`` trains them."""
    from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG, train_dense_sgd_twin, train_relu_sgd_twin
    from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import Track1CircuitEvaluator

    evaluator = Track1CircuitEvaluator(num_inputs=dataset.num_inputs, num_outputs=1, output_mode="sigmoid", device="cpu")
    audit = cfg["audit"]
    settings = {
        "steps": int(audit.get("twin_steps", 2500)),
        "lr": float(audit.get("twin_lr", 8e-3)),
        "target_psnr": float(audit.get("twin_target_psnr", 38.5)),
        "target_r2": float(audit.get("twin_target_r2", 0.992)),
        "max_restarts": int(audit.get("twin_max_restarts", 4)),
        "polish_steps": int(audit.get("twin_polish_steps", 1200)),
    }
    rows: list[dict[str, Any]] = []
    for elite in unit["elites"]:
        seed = int(unit["seed"]) * 100 + int(elite["elite"]) * 13  # the audit seed of the stored run
        for kind in ("evolved", "rewired"):
            node = elite[kind]
            if node is None:
                continue
            genome = Genome.from_dict(node["genome"])
            port = LayerizedDAG(genome, num_inputs=evaluator.num_inputs, num_outputs=1, output_mode="sigmoid", device="cpu")
            extra = {"teacher": unit["teacher"], "seed": int(unit["seed"]), "elite": int(elite["elite"]), "kind": kind}
            name = f"{unit['teacher']}__s{unit['seed']}__e{elite['elite']}__{kind}"
            stored = {"slots_all_1e-4": node["counts"]["share"], "own_all_1e-4": node["counts"]["share_without_pass_through"]}
            rows.append(row("text", name, "network", count_maps(field_maps(port, dataset.coords, genome)), stored, **extra))
            sgd, sgd_info = train_dense_sgd_twin(genome, evaluator, dataset.coords, seed=seed, **settings)
            relu, relu_info = train_relu_sgd_twin(
                genome, evaluator, dataset.coords, layer_widths=port.layer_widths, seed=seed + 17, **settings
            )
            for twin, model, info in (("sgd", sgd, sgd_info), ("relu", relu, relu_info)):
                stored = {"slots_all_1e-4": node["audit"][f"maps_{twin}"]["novel_map_fraction"]}
                fit = {k: float(info[k]) for k in ("r2", "psnr")}
                rows.append(row("text", name, twin, count_maps(field_maps(model, dataset.coords)), stored, fit=fit, **extra))
    return rows


def _load_dataset(cfg: dict[str, Any], teacher: str) -> Any:
    import run_track1_random_graphs as rg

    return rg.load_teacher(cfg, teacher)[0]


def count_text(root: Path, limit: int, out: Path, resume: bool) -> list[dict[str, Any]]:
    cfg = _track1_config(root)
    paths = sorted((root / TRACK1 / "units" / "twins").glob("*.json"))[: limit or None]
    datasets: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for path in paths:
        unit = _json(path)
        target = out / "units" / path.name
        fingerprint = config_hash({"schema": SCHEMA, "source": unit["fingerprint"], "audit": cfg["audit"]})
        if resume and target.exists() and _json(target).get("fingerprint") == fingerprint:
            rows.extend(_json(target)["rows"])
            continue
        t0 = time.perf_counter()
        teacher = unit["teacher"]
        datasets.setdefault(teacher, _load_dataset(cfg, teacher))
        found = text_unit(cfg, unit, datasets[teacher])
        write_json_atomic(target, {"fingerprint": fingerprint, "num_threads": torch.get_num_threads(), "rows": found})
        rows.extend(found)
        print(f"  text {path.stem}: {time.perf_counter() - t0:.1f} s", flush=True)
    return rows


def count_text_nulls(root: Path, limit: int) -> list[dict[str, Any]]:
    from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG

    cfg = _track1_config(root)
    datasets: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for path in sorted((root / TRACK1 / "units" / "nulls").glob("*.json"))[: limit or None]:
        unit = _json(path)
        teacher = unit["teacher"]
        datasets.setdefault(teacher, _load_dataset(cfg, teacher))
        coords = datasets[teacher].coords
        for elite in unit["elites"]:
            nodes = [("evolved", 0, elite["evolved"])]
            nodes += [(kind, k, d) for kind in ("rewired", "redrawn") for k, d in enumerate(elite[kind])]
            for kind, k, node in nodes:
                if node["genome"] is None:
                    continue
                genome = Genome.from_dict(node["genome"])
                port = LayerizedDAG(genome, num_inputs=int(coords.shape[1]), num_outputs=1, output_mode="sigmoid", device="cpu")
                stored = {"slots_all_1e-4": node["counts"]["share"], "own_all_1e-4": node["counts"]["share_without_pass_through"]}
                rows.append(row("text_nulls", path.stem, kind, count_maps(field_maps(port, coords, genome)), stored,
                                teacher=teacher, seed=int(unit["seed"]), elite=int(elite["elite"]), draw=k))
    return rows


# --- analysis ------------------------------------------------------------------------------------------------------


def _mean(values: Iterable[float]) -> float:
    """Mean of the finite values; NaN without one."""
    finite = [v for v in values if math.isfinite(v)]
    return float(sum(finite) / len(finite)) if finite else math.nan


def one_sample(values: Sequence[float]) -> dict[str, Any]:
    """Mean, SD, 95% t interval and two-sided sign-flip test against 0 over the finite values."""
    d = [float(v) for v in values if math.isfinite(v)]
    out: dict[str, Any] = {"n": len(d), "left_out": len(values) - len(d), "mean": _mean(d)}
    if len(d) < 2:
        return {**out, "sd": math.nan, "ci95": [math.nan, math.nan], "p_two_sided": math.nan, "positive": sum(v > 0 for v in d)}
    if len(d) <= 20:
        p = exact_sign_flip_test(d)["p_two_sided"]
    else:
        from run_human_bred_control import random_sign_flip

        p = float(random_sign_flip(np.array(d)[:, None], draws=SIGN_DRAWS, seed=SIGN_SEED)[0])
    return {**out, "sd": sample_sd(d), "ci95": list(paired_t_interval(d)), "p_two_sided": p, "positive": sum(v > 0 for v in d)}


def _fitted(r: dict[str, Any]) -> bool:
    fit = r.get("fit")
    if fit is None:
        return True
    return fit["r2"] is not None and fit["psnr"] is not None and fit["r2"] >= FIT_R2 and fit["psnr"] >= FIT_PSNR


def image_twin_gaps(rows: Sequence[dict[str, Any]], twin: str, rule: str, *, fitted_only: bool = False) -> dict[str, Any]:
    r"""$s_{\mathrm{twin}} - s_{\mathrm{network}}$ by image network under one rule."""
    by = {(r["unit"], r["group"]): r for r in rows}
    units = [u for u in dict.fromkeys(r["unit"] for r in rows) if (u, "network") in by and (u, twin) in by]
    kept = [u for u in units if not fitted_only or _fitted(by[u, twin])]
    net = [shares(by[u, "network"]["counts"])[rule] for u in kept]
    other = [shares(by[u, twin]["counts"])[rule] for u in kept]
    return {"units": kept, "excluded_by_fit": len(units) - len(kept), "network": _mean(net), "twin": _mean(other),
            "gap": one_sample([b - a for a, b in zip(net, other)])}


def text_twin_gaps(
    rows: Sequence[dict[str, Any]], twin: str, rule: str, teachers: Sequence[str], *, fitted_only: bool = False
) -> dict[str, Any]:
    r"""Gaps $g = s_{\mathrm{twin}} - s_{\mathrm{network}}$ of the evolved networks by seed, and
    $D = g_{\mathrm{rewired}} - \tfrac12 g_{\mathrm{evolved}}$ over the networks that have a rewiring.

    A gap is averaged over the elites of a seed and teacher, then over teachers. A seed needs every teacher.
    """
    by = {(r["unit"], r["group"]): r for r in rows}
    evolved: dict[tuple[str, int], list[tuple[float, float]]] = {}
    paired: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for (name, group), r in by.items():
        if group != "network" or r["kind"] != "evolved" or r["teacher"] not in teachers or (name, twin) not in by:
            continue
        if fitted_only and not _fitted(by[name, twin]):
            continue
        key = (r["teacher"], r["seed"])
        net, dense = shares(r["counts"])[rule], shares(by[name, twin]["counts"])[rule]
        evolved.setdefault(key, []).append((net, dense))
        other = name.rsplit("__", 1)[0] + "__rewired"
        if (other, "network") in by and (other, twin) in by and (not fitted_only or _fitted(by[other, twin])):
            rewired = shares(by[other, twin]["counts"])[rule] - shares(by[other, "network"]["counts"])[rule]
            if math.isfinite(rewired) and math.isfinite(dense - net):
                paired.setdefault(key, []).append((dense - net, rewired))

    def _by_seed(table: dict[tuple[str, int], list[Any]], value: Callable[[list[Any]], float]) -> dict[int, float]:
        out: dict[int, float] = {}
        for seed in sorted({seed for _, seed in table}):
            values = [value(table[t, seed]) for t in teachers if (t, seed) in table]
            if len(values) == len(teachers) and all(math.isfinite(v) for v in values):
                out[seed] = _mean(values)
        return out

    net = _by_seed(evolved, lambda items: _mean([a for a, b in items if math.isfinite(b - a)]))
    dense = _by_seed(evolved, lambda items: _mean([b for a, b in items if math.isfinite(b - a)]))
    gap = _by_seed(evolved, lambda items: _mean([b - a for a, b in items]))
    g_evolved = _by_seed(paired, lambda items: _mean([a for a, _ in items]))
    g_rewired = _by_seed(paired, lambda items: _mean([b for _, b in items]))
    seeds = sorted(set(g_evolved) & set(g_rewired))
    d = [g_rewired[s] - 0.5 * g_evolved[s] for s in seeds]
    total = _mean([g_evolved[s] for s in seeds])
    return {
        "seeds": sorted(gap), "network": _mean(net.values()), "twin": _mean(dense.values()), "gap": one_sample(list(gap.values())),
        "gap_evolved_with_rewiring": total, "gap_rewired": _mean([g_rewired[s] for s in seeds]),
        "share_of_gap": _mean([g_rewired[s] for s in seeds]) / total if total else math.nan, "D": one_sample(d),
    }


def text_null_gaps(rows: Sequence[dict[str, Any]], rule: str, kind: str, teachers: Sequence[str]) -> dict[str, Any]:
    """Evolved share minus the mean share of the graphs of ``kind``, by seed."""
    nets: dict[tuple[str, int, int], float] = {}
    nulls: dict[tuple[str, int, int], list[float]] = {}
    for r in rows:
        key = (r["teacher"], r["seed"], r["elite"])
        value = shares(r["counts"])[rule]
        if r["group"] == "evolved":
            nets[key] = value
        elif r["group"] == kind:
            nulls.setdefault(key, []).append(value)
    by_seed: dict[tuple[str, int], list[float]] = {}
    for key, value in nets.items():
        diff = value - _mean(nulls.get(key, []))
        if math.isfinite(diff):
            by_seed.setdefault(key[:2], []).append(diff)
    seeds = sorted({s for _, s in by_seed})
    d = [_mean([_mean(by_seed[t, s]) for t in teachers]) for s in seeds if all((t, s) in by_seed for t in teachers)]
    return {"difference": one_sample(d), "network": _mean(nets.values()), "null": _mean([_mean(v) for v in nulls.values()])}


def graph_null_gaps(rows: Sequence[dict[str, Any]], rule: str, kind: str) -> dict[str, Any]:
    """Share of each image network minus the mean share of its own graphs of ``kind``."""
    nets = {r["unit"]: shares(r["counts"])[rule] for r in rows if r["group"] == "network"}
    nulls: dict[str, list[float]] = {}
    for r in rows:
        if r["group"] == kind:
            nulls.setdefault(r["unit"], []).append(shares(r["counts"])[rule])
    diffs = {u: v - _mean(nulls[u]) for u, v in nets.items() if u in nulls}
    return {"difference": one_sample(list(diffs.values())), "network": _mean(nets.values()),
            "null": _mean([_mean(v) for v in nulls.values()]), "by_unit": diffs}


def stored_twins(root: Path) -> dict[str, Any]:
    """Twins that were not saved: their stored shares, which are those of rule ``own_all_1e-4`` only."""
    out: dict[str, Any] = {}
    for label, folder in STORED_TWIN_RUNS.items():
        path = root / folder / "summary.json"
        if not path.exists():
            continue
        for arm, records in _json(path)["records"].items():
            by_seed: dict[int, list[tuple[float, float]]] = {}
            for r in records:
                dense = _mean([math.nan if t["novel_map_fraction"] is None else float(t["novel_map_fraction"]) for t in r["audit"]["twins"]])
                evolved = r["audit"]["evolved"]["novel_map_fraction"]
                by_seed.setdefault(int(r["seed"]), []).append((math.nan if evolved is None else float(evolved), dense))
            net = [_mean([a for a, _ in v]) for v in by_seed.values()]
            dense = [_mean([b for _, b in v]) for v in by_seed.values()]
            out[f"{label}: {arm}"] = {"network": _mean(net), "twin": _mean(dense), "gap": one_sample([b - a for a, b in zip(net, dense)])}
    return out


def twin_reading(checks_pass: bool, gap: dict[str, Any], fitted: dict[str, Any]) -> str:
    """Primary reading of one set of networks against their dense twins, cases in the order of the rule."""
    if not checks_pass:
        return "not read: a check failed"
    if not gap["ci95"][0] > 0.0:
        return "not shown: the paper does not say that these networks have fewer distinct maps than their twins"
    if not fitted["mean"] > 0.0:
        return "not shown for fitted twins: the gap is stated as one that depends on the fit of the twins"
    return "shown: these networks have fewer distinct maps per live unit than their dense twins"


def rewiring_reading(checks_pass: bool, d: dict[str, Any]) -> str:
    low, high = d["ci95"]
    if not checks_pass or not math.isfinite(low):
        return "not read"
    return "refuted" if high < 0.0 else "supported" if low > 0.0 else "undecided"


def _returned(r: dict[str, Any], empty_graphs_return_zero: bool) -> bool:
    """Whether a row returns its stored values.

    A graph without a hidden slot has no share, and the concept study stored 0 for it (``novel / max(1, slots)``).
    With ``empty_graphs_return_zero`` such a stored 0 counts as returned; no other difference does.
    """
    if r["reproduced"]:
        return True
    return empty_graphs_return_zero and r["counts"]["slots"] == 0 and all(value == 0.0 for value in r["stored"].values())


def checks(rows: dict[str, list[dict[str, Any]]], empty_graphs_return_zero: bool = False) -> list[dict[str, Any]]:
    """Check 1 per set: recounts return the stored values. Check 2: the retrained twins return the stored shares."""
    out = []
    for name, found in rows.items():
        stored = [r for r in found if r["group"] not in TEXT_TWINS or name != "text"]
        wrong = [f"{r['unit']}/{r['group']}" for r in stored if not _returned(r, empty_graphs_return_zero)]
        out.append({"id": f"1 {name}", "passed": not wrong and bool(found), "graphs": len(stored), "differ": len(wrong), "first": wrong[:10]})
    if "text" in rows:
        twins = [r for r in rows["text"] if r["group"] in TEXT_TWINS]
        wrong = [f"{r['unit']}/{r['group']}" for r in twins if not _returned(r, empty_graphs_return_zero)]
        out.append({"id": "2 retrained twins", "passed": bool(twins) and len(twins) - len(wrong) >= RETRAINED_SHARE * len(twins),
                    "graphs": len(twins), "differ": len(wrong), "first": wrong[:10]})
    return out


LLM_TEACHERS: tuple[str, ...] = ("primary_gemma3_1b", "crosscheck_gemma2_2b")
TORUS = "algo_companion"


def without_a_share(rows: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    """Graphs without a share under the primary rule, by set and group; the means leave them out."""
    out: dict[str, dict[str, int]] = {}
    for name, found in rows.items():
        for r in found:
            if math.isnan(shares(r["counts"])[PRIMARY_RULE]):
                groups = out.setdefault(name, {})
                groups[r["group"]] = groups.get(r["group"], 0) + 1
    return out


def analyze(
    root: Path, rows: dict[str, list[dict[str, Any]]], limit: int = 0, empty_graphs_return_zero: bool = False
) -> dict[str, Any]:
    found = checks(rows, empty_graphs_return_zero)
    passed = {c["id"]: c["passed"] for c in found}
    out: dict[str, Any] = {"primary_rule": PRIMARY_RULE, "checks": found, "sets_counted": sorted(rows), "limit": limit,
                           "empty_graphs_return_zero": empty_graphs_return_zero, "without_a_share": without_a_share(rows)}
    if "heroes" in rows:
        h = rows["heroes"]
        out["images"] = {twin: {rule: image_twin_gaps(h, twin, rule) for rule in RULES} for twin in HERO_TWINS}
        out["images_fitted"] = {twin: {rule: image_twin_gaps(h, twin, rule, fitted_only=True) for rule in RULES} for twin in HERO_TWINS}
        out["reading_images"] = twin_reading(
            passed["1 heroes"], out["images"]["layerized_sgd"][PRIMARY_RULE]["gap"],
            out["images_fitted"]["layerized_sgd"][PRIMARY_RULE]["gap"])
    if "text" in rows:
        t = rows["text"]
        out["text"] = {twin: {rule: text_twin_gaps(t, twin, rule, LLM_TEACHERS) for rule in RULES} for twin in TEXT_TWINS}
        out["text_fitted"] = {
            twin: {rule: text_twin_gaps(t, twin, rule, LLM_TEACHERS, fitted_only=True) for rule in RULES} for twin in TEXT_TWINS}
        out["text_by_teacher"] = {
            teacher: {twin: {rule: text_twin_gaps(t, twin, rule, (teacher,)) for rule in RULES} for twin in TEXT_TWINS}
            for teacher in (*LLM_TEACHERS, TORUS) if any(r["teacher"] == teacher for r in t)}
        ok = passed["1 text"] and passed["2 retrained twins"]
        main = out["text"]["sgd"][PRIMARY_RULE]
        out["reading_text"] = twin_reading(ok, main["gap"], out["text_fitted"]["sgd"][PRIMARY_RULE]["gap"])
        out["reading_rewirings"] = rewiring_reading(ok, main["D"])
    if "text_nulls" in rows:
        out["text_nulls"] = {kind: {rule: text_null_gaps(rows["text_nulls"], rule, kind, LLM_TEACHERS) for rule in RULES}
                             for kind in ("rewired", "redrawn")}
    for name in ("bred", "released"):
        if name in rows:
            kinds = sorted({r["group"] for r in rows[name]} - {"network"})
            out[name] = {kind: {rule: graph_null_gaps(rows[name], rule, kind) for rule in RULES} for kind in kinds}
    out["stored_twins_own_all_1e-4"] = stored_twins(root)
    return out


def _cell(x: float) -> str:
    return "n/a" if not math.isfinite(x) else f"{x:.3f}"


def _interval(test: dict[str, Any]) -> str:
    return f"{_cell(test['mean'])} [{_cell(test['ci95'][0])}, {_cell(test['ci95'][1])}]"


def report(analysis: dict[str, Any]) -> str:
    lines = ["# M3: distinct maps under one counting rule", "", f"Primary rule: `{analysis['primary_rule']}`.", ""]
    if analysis["limit"]:
        lines += [f"Only {analysis['limit']} units per set were read. This is a trial of the script and not the run.", ""]
    lines += ["## Checks", "", "| check | passed | graphs | differ |", "| --- | --- | --- | --- |"]
    lines += [f"| {c['id']} | {c['passed']} | {c['graphs']} | {c['differ']} |" for c in analysis["checks"]]
    if analysis["empty_graphs_return_zero"]:
        lines += ["", "Checks 1 and 2 read a stored 0 of a graph without a hidden unit as returned. This was added after the "
                      "outcome of the first run, and the registered result stands as read without it."]
    if analysis["without_a_share"]:
        left = "; ".join(f"{name} {group} {n}" for name, groups in analysis["without_a_share"].items() for group, n in groups.items())
        lines += ["", f"Graphs without a share under the primary rule, left out of the means: {left}."]
    for key, label in (("reading_images", "Images"), ("reading_text", "Concept networks"), ("reading_rewirings", "Rewirings (D)")):
        if key in analysis:
            lines += ["", f"{label}: {analysis[key]}."]
    lines += ["", "## Networks and their SGD twins under every rule", "",
              "| rule | images: network | twin | gap [95%] | concept networks: network | twin | gap [95%] | D [95%] |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for rule in RULES:
        cells = [rule]
        if "images" in analysis:
            g = analysis["images"]["layerized_sgd"][rule]
            cells += [_cell(g["network"]), _cell(g["twin"]), _interval(g["gap"])]
        else:
            cells += ["not run"] * 3
        if "text" in analysis:
            g = analysis["text"]["sgd"][rule]
            cells += [_cell(g["network"]), _cell(g["twin"]), _interval(g["gap"]), _interval(g["D"])]
        else:
            cells += ["not run"] * 4
        lines.append("| " + " | ".join(cells) + " |")
    for key, label in (("bred", "Human-bred networks against their own graphs"), ("released", "Released networks"),
                       ("text_nulls", "Concept networks against their own graphs")):
        if key in analysis:
            lines += ["", f"## {label}", "", "| graphs | rule | network | graphs' mean | difference [95%] | n |", "| --- | --- | --- | --- | --- | --- |"]
            for kind, table in analysis[key].items():
                g = table[analysis["primary_rule"]]
                lines.append(f"| {kind} | {analysis['primary_rule']} | {_cell(g['network'])} | {_cell(g['null'])} | "
                             f"{_interval(g['difference'])} | {g['difference']['n']} |")
    lines += ["", "## Twins that were not saved, under own_all_1e-4 only", "", "| study | network | twin | gap [95%] |", "| --- | --- | --- | --- |"]
    lines += [f"| {k} | {_cell(v['network'])} | {_cell(v['twin'])} | {_interval(v['gap'])} |"
              for k, v in analysis["stored_twins_own_all_1e-4"].items()]
    return "\n".join(lines) + "\n"


# --- command line --------------------------------------------------------------------------------------------------


def inputs(root: Path, sets: Sequence[str]) -> list[Path]:
    """Stored files and folders the chosen sets read."""
    need: dict[str, list[Path]] = {
        "heroes": [PAPER1 / "kumar_alignment_10seed" / "summary.json", PAPER1 / "kumar_alignment_10seed" / "models",
                   PAPER1 / "twin_fit_2026_12_24" / "summary.json", PAPER1 / "hero_run" / "checkpoints",
                   PAPER1 / "ufr_forgetting_10seed" / "runs"],
        "bred": [PAPER1 / "human_bred_control" / "sample.json", PAPER1 / "human_bred_control" / "units"],
        "released": [PAPER1 / "picbreeder_positive_control" / "units"],
        "text": [TRACK1 / "units" / "twins", TRACK1 / "cache"],
        "text_nulls": [TRACK1 / "units" / "nulls", TRACK1 / "cache"],
    }
    return [root / p for name in sets for p in need[name]]


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--root", type=str, default=str(REPO_ROOT), help="Checkout that holds the stored results.")
    p.add_argument("--output-dir", type=str, default=str(PAPER1 / "m3_one_count_rule"), help="Relative to --root.")
    p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    p.add_argument("--stage", choices=("count", "analyze", "all"), default="all")
    p.add_argument("--num-threads", type=int, default=6, help="The stored concept twins were trained on 6.")
    p.add_argument("--resume", action="store_true", help="Reuse the files already in the output folder.")
    p.add_argument("--empty-graphs-return-zero", action="store_true",
                   help="Read a stored 0 of a graph without a hidden unit as returned (added after the outcome).")
    p.add_argument("--dry-run", action="store_true", help="List the inputs and stop.")
    p.add_argument("--limit", type=int, default=0, help="Read only this many units per set (a smoke test).")
    args = p.parse_args(argv)
    if not 1 <= args.num_threads <= 8:
        raise SystemExit("--num-threads must lie in 1..8")
    torch.set_num_threads(args.num_threads)
    root = Path(args.root).resolve()
    out = root / args.output_dir
    missing = [path for path in inputs(root, args.sets) if not path.exists()]
    for path in inputs(root, args.sets):
        print(("missing " if path in missing else "found   ") + str(path))
    if args.dry_run:
        return
    if args.stage != "analyze":
        if missing:
            raise SystemExit("stored inputs are missing; see the list above")
        if out.exists() and any(out.iterdir()) and not args.resume:
            raise SystemExit(f"{out} holds files; pass --resume or choose another --output-dir")
        out.mkdir(parents=True, exist_ok=True)
        write_provenance(out, build_provenance({"experiment": EXPERIMENT, "sets": list(args.sets), "rules": list(RULES),
                                                "primary_rule": PRIMARY_RULE, "limit": args.limit}, repo_root=REPO_ROOT))
        counters: dict[str, Callable[[], list[dict[str, Any]]]] = {
            "heroes": lambda: count_heroes(root, args.limit),
            "bred": lambda: count_bred(root, args.limit),
            "released": lambda: count_released(root, args.limit),
            "text": lambda: count_text(root, args.limit, out, args.resume),
            "text_nulls": lambda: count_text_nulls(root, args.limit),
        }
        for name in args.sets:
            target = out / f"rows_{name}.json"
            if args.resume and target.exists() and _json(target).get("limit") == args.limit:
                print(f"{name}: reused {target.name}")
                continue
            t0 = time.perf_counter()
            found = counters[name]()
            write_json_atomic(target, {"schema": SCHEMA, "limit": args.limit, "rows": found})
            print(f"{name}: {len(found)} graphs in {time.perf_counter() - t0:.1f} s", flush=True)
    if args.stage != "count":
        stored = {name: _json(out / f"rows_{name}.json") for name in SETS if (out / f"rows_{name}.json").exists()}
        if not stored:
            raise SystemExit(f"no rows in {out}")
        rows = {name: payload["rows"] for name, payload in stored.items()}
        earlier = out / "analysis.json"
        if earlier.exists() and bool(_json(earlier).get("empty_graphs_return_zero")) != args.empty_graphs_return_zero:
            raise SystemExit(f"{out} holds an analysis that reads empty graphs the other way; choose another --output-dir")
        if not (out / "provenance.json").exists():  # rows copied from another run: record what is read, and by what code
            write_provenance(out, build_provenance({
                "experiment": EXPERIMENT, "stage": "analyze", "primary_rule": PRIMARY_RULE,
                "empty_graphs_return_zero": args.empty_graphs_return_zero,
                "rows_sha256": {name: file_sha256(out / f"rows_{name}.json") for name in stored}}, repo_root=REPO_ROOT))
        analysis = analyze(root, rows, max(int(payload.get("limit", 0)) for payload in stored.values()),
                           args.empty_graphs_return_zero)
        write_json_atomic(out / "analysis.json", analysis)
        (out / "M3_REPORT.md").write_text(report(analysis), encoding="utf-8")
        for key in ("reading_images", "reading_text", "reading_rewirings"):
            if key in analysis:
                print(f"{key}: {analysis[key]}")
        print(f"report: {out / 'M3_REPORT.md'}")


if __name__ == "__main__":
    main()

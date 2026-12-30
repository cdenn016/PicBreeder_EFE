r"""Networks from searches without people against rewirings and neutral growths of their own parts (run M1).

Reading rule: ``docs/reading-rules_2026-12-28_m1-m2.md``. Stage ``search`` runs 50 searches with the selector of
Paper 1 and the elite copies barred (arm ``rff_blr_clones_barred`` of ``run_knn_clone_control.py``) and keeps the
winners of the last 50 generations. Stage ``sample`` draws one network per search among those with 10 to 40 hidden
nodes and gives it three rewirings and three growths, drawn as in protocol 8. Stage ``audit`` measures the five
proxies of protocol 8. Stage ``analyze`` prints the checks and then the outcome, with the composite of
``run_human_bred_control.py``. The unit is the search.

``--root`` is the checkout that holds the stored results and takes the output; the code is that of the checkout this
script lies in.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _early_threads(argv: list[str], default: str = "8") -> str:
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
for _p in (REPO_ROOT / "scripts", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_threads = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
import run_knn_clone_control as knn  # noqa: E402

for _var, _value in _threads.items():  # the search script sets them at import
    if _value is None:
        os.environ.pop(_var, None)
    else:
        os.environ[_var] = _value

import run_degree_preserving_control as m2  # noqa: E402
import run_human_bred_control as hb  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer  # noqa: E402
from efe_picbreeder.encoder import DINOv2Encoder  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_t_interval, sample_sd, welch_interval  # noqa: E402

EXPERIMENT = "m1_selector_searches"
ARM = "rff_blr_clones_barred"
FIRST_SEED, NUM_SEARCHES = 30_001, 50
LATE_GENERATIONS = 50  # the winners of generations 151 to 200
MIN_COMPLETE = 45
NULL_COUNTS = {"rewirings": 3, "growths": 3}
FORGET_STEPS = 1  # of protocol 8
RULE_BUDGET = {"pop_size": 48, "num_parents": 12, "generations": 200, "render_size": 112}
PAPER1 = Path("outputs") / "paper1"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_search_encoder() -> Any:
    """The encoder the searches score with, from the local cache (as ``run_knn_clone_control.py`` loads it)."""
    return DINOv2Encoder(model_name="facebook/dinov2-small", device=torch.device("cpu"), cpu_bf16=True)


def prune_to_outputs(genome: Genome) -> Genome:
    """The genome without the nodes from which no output is reached, as the archive import prunes a network.

    Duplicate connections are merged first and disabled ones dropped; the picture is unchanged.
    """
    g = canonicalize_for_renderer(genome)
    conns = g.enabled_connections()
    kept = set(g.output_ids())
    while True:
        more = {c.in_id for c in conns if c.out_id in kept} - kept
        if not more:
            break
        kept |= more
    kept |= set(g.input_ids())
    g.nodes = {i: n for i, n in g.nodes.items() if i in kept}
    g.connections = {k: c for k, c in g.connections.items() if c.enabled and c.in_id in kept and c.out_id in kept}
    return g


def run_dir(out: Path, seed: int) -> Path:
    return out / "runs" / f"{ARM}_seed{seed}"


# --- search ---------------------------------------------------------------------------------------------------------


def search(out: Path, seeds: Sequence[int], budget: Mapping[str, int]) -> None:
    """One search per seed; the winners of the last generations are written when the search ends."""
    encoder: Any = None
    for i, seed in enumerate(seeds, start=1):
        folder = run_dir(out, seed)
        summary, winners_path = folder / "run_summary.json", folder / "late_winners.json"
        if summary.exists() and winners_path.exists():
            if not knn.is_same_run(_json(summary), ARM, **budget):
                raise SystemExit(f"{folder} holds a search of other settings; choose another --output-dir")
            continue
        encoder = encoder or load_search_encoder()
        first = budget["generations"] - LATE_GENERATIONS
        winners: list[dict[str, Any]] = []

        def _keep(gen: int, population: list[Genome], winner_idx: list[int]) -> None:
            if gen >= first:
                winners.extend({"gen": gen, "genome": population[k].to_dict()} for k in winner_idx)
            if gen == budget["generations"] - 1:
                write_json_atomic(winners_path, {"winners": winners})

        t0 = time.perf_counter()
        knn.run_one(knn.ALL_ARMS[ARM], seed, encoder, None, out, resume=False, on_generation=_keep, **budget)
        print(f"[search] {i}/{len(seeds)} seed {seed}: {time.perf_counter() - t0:.0f} s, {len(winners)} late winners", flush=True)


# --- sample ---------------------------------------------------------------------------------------------------------


def draw_network(seed: int, winners: Sequence[Mapping[str, Any]], renderer: CPPNRenderer) -> tuple[dict[str, Any] | None, str]:
    """One winner of the right size drawn uniformly with the search's seed, with its rewirings and growths.

    A network whose picture protocol 8 would refuse, or for which a graph cannot be drawn, is passed over for the next
    in the same random order. Returns ``(None, reason)`` if there is none.
    """
    candidates = []
    for winner in winners:
        genome = prune_to_outputs(Genome.from_dict(winner["genome"]))
        if hb.MIN_HIDDEN <= len(genome.hidden_ids()) <= hb.MAX_HIDDEN:
            candidates.append((int(winner["gen"]), genome))
    if not candidates:
        return None, f"no late winner with {hb.MIN_HIDDEN} to {hb.MAX_HIDDEN} hidden nodes"
    order = list(range(len(candidates)))
    random.Random(f"{EXPERIMENT}|{seed}").shuffle(order)
    name = f"m1_seed{seed}"
    for passed_over, i in enumerate(order):
        gen, genome = candidates[i]
        if hb.picture_problem(genome, renderer, renderer.cfg.render_size) is not None:
            continue
        graphs, draws = hb.draw_nulls(name, genome, NULL_COUNTS, renderer)
        if any(len(graphs[arm]) < count for arm, count in NULL_COUNTS.items()):
            continue
        network = {"id": name, "seed": int(seed), "gen": gen, "genome": genome.to_dict(), "num_hidden": len(genome.hidden_ids()),
                   **graphs, "draws": draws, "candidates": len(candidates), "passed_over": passed_over}
        return network, ""
    return None, "no candidate with a usable picture and all graphs"


def sample(out: Path, seeds: Sequence[int], renderer: CPPNRenderer) -> dict[str, Any]:
    networks, left_out = [], {}
    for seed in seeds:
        winners_path = run_dir(out, seed) / "late_winners.json"
        if not winners_path.exists():
            raise SystemExit(f"{winners_path} is missing; run --stage search first")
        network, reason = draw_network(seed, _json(winners_path)["winners"], renderer)
        if network is None:
            left_out[str(seed)] = reason
        else:
            networks.append(network)
        print(f"[sample] seed {seed}: {reason or 'drawn'}", flush=True)
    return {"networks": networks, "left_out": left_out}


# --- audit ----------------------------------------------------------------------------------------------------------


def audit(drawn: Mapping[str, Any], auditor: hb.Auditor, unit_dir: Path) -> list[dict[str, Any]]:
    units = []
    t0 = time.perf_counter()
    for i, net in enumerate(drawn["networks"], start=1):
        genomes = {"network": [net["genome"]], **{arm: net[arm] for arm in NULL_COUNTS}}
        unit, new = hb._unit(
            unit_dir / f"{net['id']}.json",
            auditor.fingerprint(genomes),
            lambda: {"id": net["id"], "live_unit_rule": hb.LIVE_UNIT_RULE,
                     "audits": {arm: [auditor(g) for g in graphs] for arm, graphs in genomes.items()}},
        )
        units.append(unit)
        if new:
            print(f"[audit] {i}/{len(drawn['networks'])} {net['id']}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return units


# --- analysis -------------------------------------------------------------------------------------------------------


def _arrays(audits: Sequence[Mapping[str, Any]], arm: str, measure: Any) -> tuple[np.ndarray, np.ndarray]:
    """Values of the networks ``(n, k)`` and of the graphs of one arm ``(n, J, k)``."""
    own = np.array([measure(a["network"][0]) for a in audits])
    return own, np.array([[measure(g) for g in a[arm]] for a in audits])


def _test(values: np.ndarray, p: float) -> dict[str, Any]:
    low, high = paired_t_interval(values)
    return {"n": int(values.size), "mean": float(values.mean()), "sd": sample_sd(values), "ci_low": low, "ci_high": high,
            "p_two_sided": float(p), "positive": int((values > 0).sum())}


def bred_leads(bred_dir: Path, recount_path: Path) -> dict[str, list[float]]:
    """The 150 bred networks' composite over rewirings: as protocol 8 stored it, and with live shares recounted."""
    out: dict[str, list[float]] = {}
    path = bred_dir / "analysis.json"
    if path.exists():
        out["stored"] = [float(v["rewirings"]) for v in _json(path)["composite_by_network"].values()]
    if recount_path.exists() and (bred_dir / "sample.json").exists():
        names = [str(n["id"]) for n in _json(bred_dir / "sample.json")["networks"]]
        audits = [a for a in m2.stored_audits(bred_dir, recount_path, names).values() if m2._complete(a)]
        own, null = _arrays(audits, "rewirings", hb.components)
        out["recounted"] = hb.excess(own, null)[0].mean(axis=1).tolist()
    return out


def analyze(drawn: Mapping[str, Any], units: Sequence[Mapping[str, Any]], bred: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    nets = drawn["networks"]
    unequal = [n["id"] for n in nets for arm in NULL_COUNTS for g in n[arm]
               if not hb.same_parts(Genome.from_dict(n["genome"]), Genome.from_dict(g))]
    kept = [(n, u) for n, u in zip(nets, units, strict=True) if m2._complete(u["audits"])]
    lost = [n["id"] for n in nets if n["id"] not in {k["id"] for k, _ in kept}]
    if len(kept) < 2:
        raise SystemExit("fewer than two networks with complete audits; no analysis.")
    audits = [u["audits"] for _, u in kept]
    own4, rew4 = _arrays(audits, "rewirings", hb.components)
    _, grow4 = _arrays(audits, "growths", hb.components)
    over_rewirings, sd4 = hb.excess(own4, rew4)  # (n, 4), (4,)
    over_growths = hb.excess(own4, grow4)[0]
    own5, rew5 = _arrays(audits, "rewirings", hb.proxies_toward_reuse)
    alone = hb.excess(own5, rew5)[0]  # (n, 5)
    null_composite = (rew4 / sd4).mean(axis=2)  # (n, J)
    control = null_composite[:, 0] - null_composite[:, 1:].mean(axis=1)

    low, high = paired_t_interval(control)
    checks = {
        "1": {"pass": not unequal, "text": f"{len(unequal)} rewirings or growths differ from their network in nodes, activations, biases or weights"},
        "2": {"pass": bool(low <= 0.0 <= high),
              "text": f"first rewiring scored against the others: {control.mean():+.3f} SD [{low:+.3f}, {high:+.3f}], zero expected"},
        "3": {"pass": len(kept) >= MIN_COMPLETE, "text": f"{len(kept)} networks with complete audits; at least {MIN_COMPLETE} are needed"},
    }
    columns = {"rewirings": over_rewirings.mean(axis=1), "growths": over_growths.mean(axis=1),
               "without symmetry energy": np.delete(over_rewirings, hb.COMPONENTS.index(hb.PROXIES[2]), axis=1).mean(axis=1),
               **{m: alone[:, k] for k, m in enumerate(hb.PROXIES)}}
    p = hb.random_sign_flip(np.stack(list(columns.values()), axis=1), draws=hb.SIGN_DRAWS, seed=FIRST_SEED)
    result = {name: _test(values, p[k]) for k, (name, values) in enumerate(columns.items())}

    primary, growth = result["rewirings"], result["growths"]
    wording = None
    if not checks["1"]["pass"] or not checks["2"]["pass"]:
        verdict = "not read: check 1 or 2 failed"
    elif not checks["3"]["pass"]:
        verdict = "undecided: check 3 failed"
    else:
        verdict = m2.decide(primary["ci_low"], primary["ci_high"])
        if verdict == "supported":
            wording = "selection put it there" if growth["ci_low"] > 0.0 else "a lead that growth also shows"
    differences = {}
    for label, values in bred.items():
        lo, hi = welch_interval(columns["rewirings"], values)
        differences[label] = {"bred_mean": float(np.mean(values)), "bred_n": len(values),
                              "difference": float(columns["rewirings"].mean() - np.mean(values)), "welch_ci95": [lo, hi]}
    return {"experiment": EXPERIMENT, "checks": checks, "failed_checks": [f"check {k}" for k, c in checks.items() if not c["pass"]],
            "verdict": verdict, "wording": wording, "primary": primary, "growths": growth,
            "without_symmetry_energy": result["without symmetry energy"], "proxies": {m: result[m] for m in hb.PROXIES},
            "holm_p": holm_adjust({m: result[m]["p_two_sided"] for m in hb.PROXIES}), "difference_from_bred": differences,
            "left_out": dict(drawn["left_out"]), "lost_audits": lost,
            "composite_by_network": {n["id"]: {"rewirings": float(columns["rewirings"][i]), "growths": float(columns["growths"][i])}
                                     for i, (n, _) in enumerate(kept)}}


def report(a: Mapping[str, Any]) -> str:
    def _t(r: Mapping[str, Any]) -> str:
        return (f"{r['mean']:+.3f} SD [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], SD {r['sd']:.3f}, positive {r['positive']}/{r['n']}, "
                f"sign-flip p = {r['p_two_sided']:.2g}")

    lines = ["# M1: networks from searches without people against their own rewirings and growths", ""]
    if a.get("departures"):
        lines += ["Not the run of the rule: " + "; ".join(a["departures"]) + ".", ""]
    lines += ["## Checks", ""]
    lines += [f"Check {k} [{'PASS' if c['pass'] else 'FAIL'}] {c['text']}." + "\n" for k, c in a["checks"].items()]
    lines += ["## Outcome", "", f"Primary, the composite over own rewirings: {_t(a['primary'])}.", "",
              f"Verdict: {a['verdict']}" + (f", {a['wording']}" if a["wording"] else "") + ".", "",
              f"Composite over own growths: {_t(a['growths'])}.", "",
              f"Composite over rewirings without the symmetry energy: {_t(a['without_symmetry_energy'])}.", "",
              "Each proxy alone over rewirings, signed toward reuse:", ""]
    lines += [f"{m}: {_t(r)}, Holm over five {a['holm_p'][m]:.2g}." + "\n" for m, r in a["proxies"].items()]
    for label, d in a["difference_from_bred"].items():
        lines += [f"Difference from the {d['bred_n']} bred networks ({label} values, mean {d['bred_mean']:+.3f}): "
                  f"{d['difference']:+.3f} SD, Welch 95% [{d['welch_ci95'][0]:+.3f}, {d['welch_ci95'][1]:+.3f}].", ""]
    lines += [f"Searches left out: {len(a['left_out'])}. Networks lost to a failed audit: {len(a['lost_audits'])}."]
    return "\n".join(lines) + "\n"


# --- command line ---------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--root", type=str, default=str(REPO_ROOT), help="Checkout that holds the stored results.")
    p.add_argument("--output-dir", type=str, default=str(PAPER1 / EXPERIMENT), help="Relative to --root, as all paths.")
    p.add_argument("--bred-dir", type=str, default=str(PAPER1 / "human_bred_control"))
    p.add_argument("--recount", type=str, default=str(PAPER1 / "live_unit_recount" / "rows.json"))
    p.add_argument("--stage", choices=("all", "search", "sample", "audit", "analyze"), default="all")
    p.add_argument("--searches", type=int, default=NUM_SEARCHES, help=f"Seeds {FIRST_SEED} and following.")
    for name, value in RULE_BUDGET.items():
        p.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Reuse the searches and units already in the output folder.")
    p.add_argument("--dry-run", action="store_true", help="Print the plan and stop.")
    args = p.parse_args(argv)
    if not 1 <= args.num_threads <= 8:
        raise SystemExit("--num-threads must lie in 1..8")
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(1)  # as the stored searches
    except RuntimeError:
        pass
    root = Path(args.root).resolve()
    out, bred_dir, recount_path = (root / v for v in (args.output_dir, args.bred_dir, args.recount))
    budget = {name: int(getattr(args, name)) for name in RULE_BUDGET}
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.searches))
    departures = [f"{k} {v} (rule {RULE_BUDGET[k]})" for k, v in budget.items() if v != RULE_BUDGET[k]]
    if args.searches != NUM_SEARCHES:
        departures.append(f"{args.searches} searches (rule {NUM_SEARCHES})")
    print(f"{EXPERIMENT}: {len(seeds)} searches, seeds {seeds[0]} to {seeds[-1]}, arm {ARM}, {budget}; output {out}")
    if departures:
        print("NOT THE RULE: " + "; ".join(departures))
    if args.dry_run:
        return
    if args.stage in ("all", "search") and out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"{out} holds files; pass --resume or choose another --output-dir")

    settings = {"experiment": EXPERIMENT, "arm": ARM, "seeds": seeds, "late_generations": LATE_GENERATIONS, **budget}
    if args.stage in ("all", "search"):
        out.mkdir(parents=True, exist_ok=True)
        search(out, seeds, budget)
    if args.stage == "search":
        return
    cppn = knn.build_cfg(knn.ALL_ARMS[ARM], seeds[0], exp_name=ARM, **budget).cppn
    renderer = CPPNRenderer(cppn, device="cpu")
    key = config_hash({**settings, "cppn": dict(cppn.__dict__)})
    drawn_path = out / "sample.json"
    if drawn_path.exists():
        drawn = _json(drawn_path)
        if drawn["key"] != key:
            raise SystemExit(f"{drawn_path} was drawn under other settings; choose another --output-dir")
    elif args.stage in ("all", "sample"):
        write_json_atomic(drawn_path, {"key": key, "settings": settings, **sample(out, seeds, renderer)})
        drawn = _json(drawn_path)
    else:
        raise SystemExit(f"{drawn_path} is missing; run --stage sample first")
    if args.stage == "sample":
        return

    auditor = hb.Auditor(renderer, FORGET_STEPS, stored_only=args.stage == "analyze")
    units = audit(drawn, auditor, out / "units")
    if args.stage == "audit":
        return
    result = analyze(drawn, units, bred_leads(bred_dir, recount_path))
    result["departures"] = departures
    write_json_atomic(out / "analysis.json", result)
    (out / "M1_REPORT.md").write_text(report(result), encoding="utf-8")
    write_provenance(out, build_provenance({"settings": settings, "audit": auditor.settings, "sign_draws": hb.SIGN_DRAWS}, repo_root=REPO_ROOT))
    print(f"verdict: {result['verdict']}" + (f", {result['wording']}" if result["wording"] else ""))
    print(f"report: {out / 'M1_REPORT.md'}")


if __name__ == "__main__":
    main()

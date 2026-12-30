r"""Pictures bred through many published sessions against founding pictures (run M7).

Reading rule: ``docs/reading-rules_2026-12-30_m7.md``. The depth of a network of the human archive is the number of
parents between it and the founding picture of its family. Stage ``sample`` imports the archive, draws one network of
depth at least ``DEEP`` from each of many families, pairs each with a founding picture (depth 0) of another family
with the same number of hidden nodes (else one more or less), and gives every network three rewirings of the kind of
protocol 8. Stage ``audit`` measures the five proxies of protocol 8 on all of them. Stage ``analyze`` prints the
checks and then the outcome. With the composite lead $z$ of a network over its own rewirings, in units of the pooled
standard deviation within the rewirings of both groups, the primary quantity is the mean over pairs of

$$ z_{\mathrm{deep}} - z_{\mathrm{founder}}. $$

``--root`` is the checkout that holds the data and the stored results; the code is that of the checkout this script
lies in. ``lineage.json`` in the output folder holds networks of the archive, whose license forbids redistribution, so
the script writes a ``.gitignore`` for it.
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

import run_degree_preserving_control as m2  # noqa: E402
import run_human_bred_control as hb  # noqa: E402
from efe_picbreeder.config import load_config  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.cppn.picbreeder_archive import read_parents  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import matched_marginal_random_genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_t_interval  # noqa: E402

EXPERIMENT = "m7_lineage_depth"
SEED = 20_261_231
DEEP = 2
LONG = 5  # a second reading
PAIRS = 200
MIN_PAIRS = 120
REWIRINGS = 3
SIZE_TOLERANCE = 1
GROUPS: tuple[str, ...] = ("deep", "founder")
PAPER1 = Path("outputs") / "paper1"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --- sample ---------------------------------------------------------------------------------------------------------


def depth(network: str, parents: Mapping[str, str | None]) -> int:
    """The number of parents between ``network`` and the founding picture of its family."""
    seen = {network}
    steps = 0
    while (parent := parents.get(network)) is not None:
        if parent in seen:
            raise ValueError(f"the parents of {network} form a cycle")
        seen.add(parent)
        network, steps = parent, steps + 1
    return steps


def split_families(members: Mapping[str, Sequence[str]], depths: Mapping[str, int]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Per family root, its eligible networks of depth at least ``DEEP``, and its founding picture if that is eligible."""
    deep = {r: sorted(n for n in names if depths[n] >= DEEP) for r, names in members.items()}
    founders = {r: n for r, names in members.items() for n in names if depths[n] == 0}
    return {r: v for r, v in deep.items() if v}, founders


def size_partners(want: int, pool: Mapping[str, str], hidden: Mapping[str, int], used: set[str], rng: random.Random) -> list[str]:
    """Family roots of ``pool`` not in ``used`` whose network has ``want`` hidden nodes, else within ``SIZE_TOLERANCE``,
    in random order, the exact matches first."""
    out: list[str] = []
    for gap in range(SIZE_TOLERANCE + 1):
        found = sorted(r for r, n in pool.items() if r not in used and abs(hidden[n] - want) == gap)
        rng.shuffle(found)
        out += found
    return out


def member(name: str, root: str, genome: Genome, depths: Mapping[str, int], renderer: CPPNRenderer) -> dict[str, Any] | str:
    """A network with its rewirings, or why it cannot be used."""
    genome = canonicalize_for_renderer(genome)
    size = renderer.cfg.render_size
    problem = hb.picture_problem(genome, renderer, size)
    if problem is not None:
        return problem
    rng = random.Random(f"{EXPERIMENT}|{SEED}|{name}")
    drawn = [
        hb.draw_usable(lambda info: matched_marginal_random_genome(genome, renderer.cfg, rng, shuffle_biases=True, swap_fallback=True, info=info),
                       renderer, size)
        for _ in range(REWIRINGS)
    ]
    if any(graph is None for graph, _ in drawn):
        return f"no usable rewiring in {hb.MAX_DRAWS} draws"
    return {"id": name, "root": root, "depth": depths[name], "num_hidden": len(genome.hidden_ids()), "genome": genome.to_dict(),
            "rewirings": [g.to_dict() for g, _ in drawn], "draws": [r for _, r in drawn]}


def make_sample(data: Mapping[str, Any], parents: Mapping[str, str | None], renderer: CPPNRenderer, pairs: int) -> dict[str, Any]:
    archive: Mapping[str, Genome] = data["archive"]
    members: Mapping[str, Sequence[str]] = data["members"]
    depths = {n: depth(n, parents) for names in members.values() for n in names}
    hidden = {n: len(archive[n].hidden_ids()) for n in depths}
    deep, founders = split_families(members, depths)
    rng = random.Random(f"{EXPERIMENT}|{SEED}")
    order = sorted(deep)
    rng.shuffle(order)
    picks = {r: rng.choice(deep[r]) for r in order}

    found: list[dict[str, Any]] = []
    used: set[str] = set()
    skipped: dict[str, str] = {}
    t0 = time.perf_counter()
    for root in order:
        if len(found) == pairs:
            break
        if root in used:
            continue
        name = picks[root]
        partners = [r for r in size_partners(hidden[name], founders, hidden, used | {root}, rng)]
        if not partners:
            continue
        first = member(name, root, archive[name], depths, renderer)
        if isinstance(first, str):
            skipped[name] = first
            continue
        for other in partners:
            second = member(founders[other], other, archive[founders[other]], depths, renderer)
            if isinstance(second, str):
                skipped[founders[other]] = second
                continue
            found.append({"deep": first, "founder": second})
            used |= {root, other}
            if len(found) % 25 == 0:
                print(f"[sample] {len(found)} pairs, {time.perf_counter() - t0:.0f} s", flush=True)
            break
    return {"pairs": found, "skipped": skipped,
            "counts": {"families with a deep network": len(deep), "families with an eligible founder": len(founders),
                       **data["counts"]}}


# --- audit ----------------------------------------------------------------------------------------------------------


def audit(sample: Mapping[str, Any], auditor: hb.Auditor, unit_dir: Path) -> dict[str, dict[str, Any]]:
    networks = [pair[g] for pair in sample["pairs"] for g in GROUPS]
    units: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for i, net in enumerate(networks, start=1):
        genomes = {"network": [net["genome"]], "rewirings": net["rewirings"]}
        unit, new = hb._unit(
            unit_dir / f"{net['id']}.json",
            auditor.fingerprint(genomes),
            lambda: {"id": net["id"], "live_unit_rule": hb.LIVE_UNIT_RULE,
                     "audits": {arm: [auditor(g) for g in graphs] for arm, graphs in genomes.items()}},
        )
        units[net["id"]] = unit
        if new:
            print(f"[audit] {i}/{len(networks)} {net['id']}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return units


def released_units(control_dir: Path, auditor: hb.Auditor, unit_dir: Path) -> dict[str, dict[str, Any]]:
    """The three released networks audited in this run, for the check that they return their stored proxies."""
    out = {}
    for name in m2.RELEASED:
        stored = _json(control_dir / "units" / name / "picbreeder_levels.json")["genome"]
        genome = canonicalize_for_renderer(Genome.from_dict(stored)).to_dict()
        out[name], _ = hb._unit(unit_dir / f"{name}.json", auditor.fingerprint({"network": [genome]}),
                                lambda: {"id": name, "live_unit_rule": hb.LIVE_UNIT_RULE, "audits": {"network": [auditor(genome)]}})
    return out


# --- analysis -------------------------------------------------------------------------------------------------------


def ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 1 with ties given their mean rank."""
    order = np.argsort(values, kind="stable")
    out = np.empty(values.size)
    out[order] = np.arange(1, values.size + 1)
    for v in np.unique(values):
        out[values == v] = out[values == v].mean()
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """The correlation of the ranks, summed here: a BLAS call of NumPy can abort this interpreter beside torch."""
    a, b = (r - r.mean() for r in (ranks(x), ranks(y)))
    return float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum())))


def analyze(sample: Mapping[str, Any], units: Mapping[str, Mapping[str, Any]], released: Mapping[str, Mapping[str, Any]],
            control_dir: Path) -> dict[str, Any]:
    networks = [pair[g] for pair in sample["pairs"] for g in GROUPS]
    unequal = [n["id"] for n in networks for g in n["rewirings"] if not hb.same_parts(Genome.from_dict(n["genome"]), Genome.from_dict(g))]
    pairs = [p for p in sample["pairs"] if all(m2._complete(units[p[g]["id"]]["audits"]) for g in GROUPS)]
    lost = [p["deep"]["id"] for p in sample["pairs"] if p not in pairs]
    if len(pairs) < 2:
        raise SystemExit("fewer than two pairs with complete audits; no analysis.")
    n = len(pairs)
    audits = [units[p[g]["id"]]["audits"] for g in GROUPS for p in pairs]  # all deep, then all founders
    own4, null4 = m2._arrays(audits, hb.components)
    scores, sd4 = hb.excess(own4, null4)  # (2n, 4), (4,)
    own5, null5 = m2._arrays(audits, hb.proxies_toward_reuse)
    alone = hb.excess(own5, null5)[0]  # (2n, 5)
    composite = scores.mean(axis=1)

    def _paired(column: np.ndarray) -> np.ndarray:
        return column[:n] - column[n:]

    columns = {"difference": _paired(composite), "deep": composite[:n], "founder": composite[n:],
               "without symmetry energy": _paired(np.delete(scores, hb.COMPONENTS.index(hb.PROXIES[2]), axis=1).mean(axis=1)),
               **{m: _paired(alone[:, k]) for k, m in enumerate(hb.PROXIES)}}
    values = np.stack(list(columns.values()), axis=1)  # (n pairs, comparisons); the families of a pair are its own
    p = hb.random_sign_flip(values, draws=hb.SIGN_DRAWS, seed=SEED)
    result = {name: m2._test(values[:, k], p[k]) for k, name in enumerate(columns)}
    far = [i for i, q in enumerate(pairs) if q["deep"]["depth"] >= LONG]
    longest = None
    if len(far) >= 2:
        part = columns["difference"][far][:, None]
        longest = m2._test(part[:, 0], hb.random_sign_flip(part, draws=hb.SIGN_DRAWS, seed=SEED)[0])

    null_composite = (null4 / sd4).mean(axis=2)  # (2n, J)
    left = null_composite[:, 0] - null_composite[:, 1:].mean(axis=1)
    low, high = paired_t_interval(left)
    gaps = [abs(q["deep"]["num_hidden"] - q["founder"]["num_hidden"]) for q in pairs]
    checks = {
        "1": {"pass": not unequal, "text": f"{len(unequal)} rewirings differ from their network in nodes, activations, biases or weights"},
        "2": {"pass": n >= MIN_PAIRS, "text": f"{n} pairs with complete audits; at least {MIN_PAIRS} are needed"},
        "3": {"pass": bool(low <= 0.0 <= high), "text": f"first rewiring scored against the others: {left.mean():+.3f} SD "
                                                        f"[{low:+.3f}, {high:+.3f}], zero expected"},
        "4": m2.released_check(released, control_dir),
    }
    primary = result["difference"]
    failed = [f"check {k}" for k, c in checks.items() if not c["pass"]]
    if not (checks["1"]["pass"] and checks["3"]["pass"] and checks["4"]["pass"]):
        verdict = f"not read: {', '.join(failed)} failed"
    elif not checks["2"]["pass"]:
        verdict = "undecided: check 2 failed"
    else:
        verdict = m2.decide(primary["ci_low"], primary["ci_high"])
    deep_depth = np.array([q["deep"]["depth"] for q in pairs], dtype=np.float64)
    return {"experiment": EXPERIMENT, "checks": checks, "failed_checks": failed, "verdict": verdict, "primary": primary,
            "deep": result["deep"], "founder": result["founder"], "without_symmetry_energy": result["without symmetry energy"],
            "long_lineages": longest, "proxies": {m: result[m] for m in hb.PROXIES}, "holm_p": holm_adjust({m: result[m]["p_two_sided"] for m in hb.PROXIES}),
            "spearman_depth_lead": spearman(deep_depth, composite[:n]) if np.ptp(deep_depth) > 0 else math.nan,
            "depth": {"median": float(np.median(deep_depth)), "max": float(deep_depth.max())},
            "hidden": {"deep": float(np.mean([q["deep"]["num_hidden"] for q in pairs])),
                       "founder": float(np.mean([q["founder"]["num_hidden"] for q in pairs])),
                       "largest_gap": int(max(gaps))},
            "counts": dict(sample["counts"]), "skipped": len(sample["skipped"]), "lost_pairs": lost,
            "composite_by_network": {q[g]["id"]: float(composite[i + (n if g == "founder" else 0)])
                                     for i, q in enumerate(pairs) for g in GROUPS}}


def report(a: Mapping[str, Any]) -> str:
    def _t(r: Mapping[str, Any]) -> str:
        return (f"{r['mean']:+.3f} SD [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], SD {r['sd']:.3f}, positive {r['positive']}/{r['n']}, "
                f"sign-flip p = {r['p_two_sided']:.2g}")

    lines = ["# M7: pictures of long lineages against founding pictures", "", "## Checks", ""]
    lines += [f"Check {k} [{'PASS' if c['pass'] else 'FAIL'}] {c['text']}." + "\n" for k, c in a["checks"].items()]
    lines += ["## Outcome", "", f"Primary, the lead over own rewirings of the deep network minus that of its founder: {_t(a['primary'])}.", "",
              f"Verdict: {a['verdict']}.", "", f"Lead of the deep networks: {_t(a['deep'])}.", "",
              f"Lead of the founding pictures: {_t(a['founder'])}.", "",
              f"The primary difference without the symmetry energy: {_t(a['without_symmetry_energy'])}.", "",
              *([f"The primary difference in the pairs whose deep network has depth {LONG} or more: {_t(a['long_lineages'])}.", ""]
                if a["long_lineages"] else []),
              f"Spearman correlation between depth and lead among the deep networks: {a['spearman_depth_lead']:+.3f} "
              f"(depth: median {a['depth']['median']:.0f}, largest {a['depth']['max']:.0f}).", "",
              "The primary difference for each proxy alone, signed toward reuse:", ""]
    lines += [f"{m}: {_t(r)}, Holm over five {a['holm_p'][m]:.2g}." + "\n" for m, r in a["proxies"].items()]
    lines += [f"Mean hidden nodes: deep {a['hidden']['deep']:.1f}, founders {a['hidden']['founder']:.1f}, largest gap within a pair "
              f"{a['hidden']['largest_gap']}. Networks passed over: {a['skipped']}. Pairs lost to a failed audit: {len(a['lost_pairs'])}."]
    return "\n".join(lines) + "\n"


# --- command line ---------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--root", type=str, default=str(REPO_ROOT), help="Checkout that holds the data and stored results.")
    p.add_argument("--genomes", type=str, default="data/picbreeder_human_archive/genomes.json.gz", help="Relative to --root, as all paths.")
    p.add_argument("--released-dir", type=str, default="data/external/kumar2025_fer_picbreeder_genomes")
    p.add_argument("--control-dir", type=str, default=str(PAPER1 / "picbreeder_positive_control"))
    p.add_argument("--output-dir", type=str, default=str(PAPER1 / EXPERIMENT))
    p.add_argument("--stage", choices=("all", "sample", "audit", "analyze"), default="all")
    p.add_argument("--pairs", type=int, default=PAIRS)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Reuse the files already in the output folder.")
    p.add_argument("--dry-run", action="store_true", help="Count what is eligible, draw nothing and write nothing.")
    args = p.parse_args(argv)
    if not 1 <= args.num_threads <= 8:
        raise SystemExit("--num-threads must lie in 1..8")
    torch.set_num_threads(args.num_threads)
    root = Path(args.root).resolve()
    genomes, released_dir, control_dir, out = (root / v for v in (args.genomes, args.released_dir, args.control_dir, args.output_dir))
    metadata = genomes.with_name("archive_metadata.json")
    needed = [genomes, metadata, released_dir, *(control_dir / "units" / n / "picbreeder_levels.json" for n in m2.RELEASED)]
    missing = [path for path in needed if not path.exists()]
    for path in needed:
        print(("missing " if path in missing else "found   ") + str(path))
    if missing:
        raise SystemExit("stored inputs are missing; see the list above")
    if not args.dry_run and args.stage != "analyze" and out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"{out} holds files; pass --resume or choose another --output-dir")

    cfg = load_config(REPO_ROOT / hb.BASE_CONFIG).cppn
    cfg.render_size = int(hb.AUDIT["render_size"])
    renderer = CPPNRenderer(cfg, device="cpu")
    settings = {"experiment": EXPERIMENT, "seed": SEED, "deep": DEEP, "pairs": args.pairs, "rewirings": REWIRINGS,
                "cppn": dict(cfg.__dict__), "genomes_sha256": file_sha256(genomes), "metadata_sha256": file_sha256(metadata)}
    key = config_hash(settings)
    drawn = out / "lineage.json"

    def _load_data() -> tuple[dict[str, Any], dict[str, str | None]]:
        inputs = argparse.Namespace(genomes=genomes, metadata=metadata, released_dir=released_dir)
        return hb.load_archive(inputs, cfg), read_parents(metadata)

    if args.dry_run:
        data, parents = _load_data()
        depths = {n: depth(n, parents) for names in data["members"].values() for n in names}
        deep, founders = split_families(data["members"], depths)
        print(f"families with a network of depth at least {DEEP}: {len(deep)}; families with an eligible founding picture: {len(founders)}")
        return
    if drawn.exists():
        sample = _json(drawn)
        if sample["key"] != key:
            raise SystemExit(f"{drawn} was drawn under other settings; choose another --output-dir")
    elif args.stage in ("all", "sample"):
        data, parents = _load_data()
        out.mkdir(parents=True, exist_ok=True)
        (out / ".gitignore").write_text("# Networks of the human archive: its license forbids redistribution.\nlineage.json\nlineage.json.tmp\n",
                                        encoding="utf-8")
        write_json_atomic(drawn, {"key": key, "settings": settings, **make_sample(data, parents, renderer, args.pairs)})
        sample = _json(drawn)
    else:
        raise SystemExit(f"{drawn} is missing; run --stage sample first")
    print(f"[sample] {len(sample['pairs'])} pairs; passed over {len(sample['skipped'])}", flush=True)
    if args.stage == "sample":
        return

    auditor = hb.Auditor(renderer, m2.FORGET_STEPS, stored_only=args.stage == "analyze")
    released = released_units(control_dir, auditor, out / "units")
    units = audit(sample, auditor, out / "units")
    if args.stage == "audit":
        return
    result = analyze(sample, units, released, control_dir)
    write_json_atomic(out / "analysis.json", result)
    (out / "M7_REPORT.md").write_text(report(result), encoding="utf-8")
    write_provenance(out, build_provenance({"settings": settings, "audit": auditor.settings, "sign_draws": hb.SIGN_DRAWS}, repo_root=REPO_ROOT))
    print(f"verdict: {result['verdict']}")
    print(f"report: {out / 'M7_REPORT.md'}")


if __name__ == "__main__":
    main()

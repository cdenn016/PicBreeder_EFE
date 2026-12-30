r"""Human-bred networks against rewirings that keep every node's degree (run M2).

Reading rule: ``docs/reading-rules_2026-12-28_m1-m2.md``. The networks are those of ``sample.json`` of the stored
human-bred control and the three released networks. Stage ``draw`` gives each three rewirings by double edge swaps
(:func:`degree_preserving_rewiring`), drawn again like the graphs of protocol 8 while a picture is constant or not
determined in float32. Stage ``audit`` measures the five proxies of protocol 8 on each network and its rewirings.
Stage ``analyze`` prints the checks and then the outcome, with the composite of ``run_human_bred_control.py``.

``--root`` is the checkout that holds the stored results; the code is that of the checkout this script lies in.
``degrees.json`` in the output folder holds networks of the archive, whose license forbids redistribution, so the
script writes a ``.gitignore`` for it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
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

import run_human_bred_control as hb  # noqa: E402
from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import degree_preserving_rewiring  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_t_interval, sample_sd  # noqa: E402

EXPERIMENT = "m2_degree_rewirings"
SEED = 20_261_229
REWIRINGS = 3
FORGET_STEPS = 1  # of protocol 8
MIN_WITH_SWAP = 120
RELEASED: tuple[str, ...] = ("skull", "butterfly", "apple")
PAPER1 = Path("outputs") / "paper1"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def degrees(genome: Genome) -> tuple[Counter, Counter]:
    """Out- and in-degree of every node over the enabled connections."""
    conns = genome.enabled_connections()
    return Counter(c.in_id for c in conns), Counter(c.out_id for c in conns)


def keeps_parts_and_degrees(source: Genome, graph: Genome) -> bool:
    return set(source.nodes) == set(graph.nodes) and hb.same_parts(source, graph) and degrees(source) == degrees(graph)


# --- draw -----------------------------------------------------------------------------------------------------------


def load_networks(sample: Mapping[str, Any], control_dir: Path, limit: int) -> list[dict[str, Any]]:
    """The bred networks of the sample, then the three released ones, each with duplicate connections merged."""
    bred = [{"id": str(n["id"]), "root": str(n["root"]), "released": False, "genome": n["genome"]}
            for n in sample["networks"][: limit or None]]
    released = [{"id": name, "root": name, "released": True,
                 "genome": _json(control_dir / "units" / name / "picbreeder_levels.json")["genome"]} for name in RELEASED]
    for net in bred + released:
        net["genome"] = canonicalize_for_renderer(Genome.from_dict(net["genome"])).to_dict()
    return bred + released


def draw(networks: Sequence[dict[str, Any]], renderer: CPPNRenderer) -> dict[str, Any]:
    """Three rewirings per network. A network in which no swap is possible is left out."""
    size = renderer.cfg.render_size
    kept: list[dict[str, Any]] = []
    left_out: dict[str, str] = {}
    for net in networks:
        source = Genome.from_dict(net["genome"])
        probe: dict[str, Any] = {}
        degree_preserving_rewiring(source, random.Random(f"{EXPERIMENT}|probe|{net['id']}"), info=probe)
        if not probe["swap_possible"]:
            left_out[net["id"]] = "no swap possible"
            continue
        rng = random.Random(f"{EXPERIMENT}|{SEED}|{net['id']}")
        drawn = [
            hb.draw_usable(lambda info: degree_preserving_rewiring(source, rng, info=info), renderer, size)
            for _ in range(REWIRINGS)
        ]
        if any(graph is None for graph, _ in drawn):
            left_out[net["id"]] = f"no usable picture in {hb.MAX_DRAWS} draws"
            continue
        kept.append({**net, "rewirings": [g.to_dict() for g, _ in drawn], "draws": [r for _, r in drawn]})
    return {"networks": kept, "left_out": left_out}


# --- audit ----------------------------------------------------------------------------------------------------------


def audit(sample: Mapping[str, Any], auditor: hb.Auditor, unit_dir: Path) -> list[dict[str, Any]]:
    units = []
    t0 = time.perf_counter()
    for i, net in enumerate(sample["networks"], start=1):
        genomes = {"network": [net["genome"]], "rewirings": net["rewirings"]}
        unit, new = hb._unit(
            unit_dir / f"{net['id']}.json",
            auditor.fingerprint(genomes),
            lambda: {"id": net["id"], "live_unit_rule": hb.LIVE_UNIT_RULE,
                     "audits": {arm: [auditor(g) for g in graphs] for arm, graphs in genomes.items()}},
        )
        units.append(unit)
        if new:
            print(f"[audit] {i}/{len(sample['networks'])} {net['id']}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return units


# --- analysis -------------------------------------------------------------------------------------------------------


def released_check(units: Mapping[str, Mapping[str, Any]], control_dir: Path) -> dict[str, Any]:
    """Check 2: the released networks return their stored proxies (tolerances of protocol 8's check 1)."""
    parts, passed = [], True
    for name in RELEASED:
        if name not in units:
            parts.append(f"{name} not audited")
            passed = False
            continue
        stored = _json(control_dir / "units" / name / "picbreeder_levels.json")["audit"]["evolved"]
        new = units[name]["audits"]["network"][0]
        old, now = (np.array([math.nan if a.get(m) is None else a[m] for m in hb.PROXIES], dtype=np.float64) for a in (stored, new))
        gap = np.abs(now - old) / np.maximum(np.abs(old), 1e-12)
        passed &= bool((gap[:2] < 1e-6).all() and (gap[2:] < hb.PROXY_TOLERANCE).all())  # a NaN fails
        parts.append(f"{name} {gap.max():.1e}")
    return {"pass": bool(passed), "text": "largest relative change of a stored proxy of the released networks: " + ", ".join(parts)}


def stored_audits(sample_dir: Path, recount_path: Path, names: Sequence[str]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Protocol 8's audits of each network and its unrestricted rewirings, with the live share recounted."""
    live = {(r["group"], r["name"]): float(r["fraction"]) for r in _json(recount_path) if r["source"] == "human_bred"}
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for name in names:
        path = sample_dir / "units" / f"{name}.json"
        if not path.exists():
            continue
        audits = _json(path)["audits"]
        out[name] = {
            arm: [a if "failed" in a else {**a, "novel_map_fraction_active": live[arm, f"{name}/{k}"]}
                  for k, a in enumerate(audits[arm])]
            for arm in ("network", "rewirings")
        }
    return out


def _arrays(audits: Sequence[Mapping[str, Any]], measure: Any) -> tuple[np.ndarray, np.ndarray]:
    """Values of the networks ``(n, k)`` and of their rewirings ``(n, J, k)``."""
    own = np.array([measure(a["network"][0]) for a in audits])
    return own, np.array([[measure(r) for r in a["rewirings"]] for a in audits])


def _complete(audits: Mapping[str, Any]) -> bool:
    return all("failed" not in a and np.isfinite(hb.components(a)).all() for arm in audits.values() for a in arm)


def _test(values: np.ndarray, p: float) -> dict[str, Any]:
    low, high = paired_t_interval(values)
    return {"n": int(values.size), "mean": float(values.mean()), "sd": sample_sd(values), "ci_low": low, "ci_high": high,
            "p_two_sided": float(p), "positive": int((values > 0).sum())}


def decide(low: float, high: float) -> str:
    """The primary reading in its order: refuted below the margin, else supported above zero, else undecided."""
    return "refuted" if high < hb.REFUTE_BELOW else "supported" if low > 0.0 else "undecided"


def analyze(sample: Mapping[str, Any], units: Sequence[Mapping[str, Any]], control_dir: Path,
            stored: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    by_id = {u["id"]: u for u in units}
    unequal = [n["id"] for n in sample["networks"] for g in n["rewirings"]
               if not keeps_parts_and_degrees(Genome.from_dict(n["genome"]), Genome.from_dict(g))]
    bred = [n for n in sample["networks"] if not n["released"]]
    checks = {
        "1": {"pass": not unequal, "text": f"{len(unequal)} rewirings differ from their network in parts or degrees"},
        "2": released_check(by_id, control_dir),
        "3": {"pass": len(bred) >= MIN_WITH_SWAP,
              "text": f"{len(bred)} bred networks admit a swap and have usable pictures; at least {MIN_WITH_SWAP} are needed"},
    }
    kept = [n for n in bred if _complete(by_id[n["id"]]["audits"])]
    lost = [n["id"] for n in bred if n not in kept]
    if len(kept) < 2:
        raise SystemExit("fewer than two networks with complete audits; no analysis.")
    roots = [n["root"] for n in kept]
    audits = [by_id[n["id"]]["audits"] for n in kept]
    own4, null4 = _arrays(audits, hb.components)
    scores, sd4 = hb.excess(own4, null4)  # (n, 4), (4,)
    own5, null5 = _arrays(audits, hb.proxies_toward_reuse)
    alone = hb.excess(own5, null5)[0]  # (n, 5)

    columns = {"composite": scores.mean(axis=1), **{m: alone[:, k] for k, m in enumerate(hb.PROXIES)}}
    before = [n for n in kept if n["id"] in stored and _complete(stored[n["id"]])]
    if len(before) >= 2:
        s_own, s_null = _arrays([stored[n["id"]] for n in before], hb.components)
        earlier = hb.excess(s_own, s_null)[0].mean(axis=1)
        here = np.array([columns["composite"][kept.index(n)] for n in before])
    values = hb.root_means(np.stack(list(columns.values()), axis=1), roots)  # (roots, comparisons)
    p = hb.random_sign_flip(values, draws=hb.SIGN_DRAWS, seed=SEED)
    result = {name: _test(values[:, k], p[k]) for k, name in enumerate(columns)}
    second: dict[str, Any] = {}
    if len(before) >= 2:
        pair = hb.root_means(np.stack([here - earlier, earlier], axis=1), [n["root"] for n in before])
        q = hb.random_sign_flip(pair, draws=hb.SIGN_DRAWS, seed=SEED)
        second = {"difference_from_unrestricted": _test(pair[:, 0], q[0]), "lead_over_unrestricted": _test(pair[:, 1], q[1])}

    released = {}
    for net in sample["networks"]:
        if net["released"] and _complete(by_id[net["id"]]["audits"]):
            own, null = _arrays([by_id[net["id"]]["audits"]], hb.components)
            released[net["id"]] = float(((own - null.mean(axis=1)) / sd4).mean())
    accepted = [d["accepted_swaps"] / d["free_connections"] for n in bred for d in n["draws"]]

    primary = result["composite"]
    failed = [f"check {k}" for k, c in checks.items() if not c["pass"]]
    if not checks["1"]["pass"] or not checks["2"]["pass"]:
        verdict = "not read: check 1 or 2 failed"
    elif not checks["3"]["pass"]:
        verdict = "undecided: check 3 failed"
    else:
        verdict = decide(primary["ci_low"], primary["ci_high"])
    return {"experiment": EXPERIMENT, "checks": checks, "failed_checks": failed, "verdict": verdict, "primary": primary,
            "proxies": {m: result[m] for m in hb.PROXIES}, "holm_p": holm_adjust({m: result[m]["p_two_sided"] for m in hb.PROXIES}),
            **second, "released": released, "swaps_accepted_per_link": float(np.mean(accepted)),
            "left_out": dict(sample["left_out"]), "lost_audits": lost,
            "composite_by_network": {n["id"]: float(columns["composite"][i]) for i, n in enumerate(kept)}}


def report(a: Mapping[str, Any]) -> str:
    def _t(r: Mapping[str, Any]) -> str:
        return (f"{r['mean']:+.3f} SD [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], SD {r['sd']:.3f}, positive {r['positive']}/{r['n']}, "
                f"sign-flip p = {r['p_two_sided']:.2g}")

    lines = ["# M2: bred networks against rewirings that keep every node's degree", "", "## Checks", ""]
    lines += [f"Check {k} [{'PASS' if c['pass'] else 'FAIL'}] {c['text']}." + "\n" for k, c in a["checks"].items()]
    lines += ["## Outcome", "", f"Primary, the composite over degree-preserving rewirings: {_t(a['primary'])}.", "",
              f"Verdict: {a['verdict']}.", ""]
    if "difference_from_unrestricted" in a:
        lines += [f"Lead over the unrestricted rewirings of protocol 8, live shares recounted: {_t(a['lead_over_unrestricted'])}.", "",
                  f"This lead minus that one, paired: {_t(a['difference_from_unrestricted'])}.", ""]
    lines += ["Each proxy alone, signed toward reuse:", ""]
    lines += [f"{m}: {_t(r)}, Holm over five {a['holm_p'][m]:.2g}." + "\n" for m, r in a["proxies"].items()]
    lines += ["Released networks one by one, composite in the units of the bred networks' rewirings: "
              + ", ".join(f"{k} {v:+.3f}" for k, v in a["released"].items()) + ".", "",
              f"Accepted swaps per link: {a['swaps_accepted_per_link']:.2f}. Left out before the audit: {len(a['left_out'])}. "
              f"Lost to a failed audit: {len(a['lost_audits'])}."]
    return "\n".join(lines) + "\n"


# --- command line ---------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--root", type=str, default=str(REPO_ROOT), help="Checkout that holds the stored results.")
    p.add_argument("--sample-dir", type=str, default=str(PAPER1 / "human_bred_control"), help="Relative to --root, as all paths.")
    p.add_argument("--control-dir", type=str, default=str(PAPER1 / "picbreeder_positive_control"))
    p.add_argument("--recount", type=str, default=str(PAPER1 / "live_unit_recount" / "rows.json"))
    p.add_argument("--output-dir", type=str, default=str(PAPER1 / EXPERIMENT))
    p.add_argument("--stage", choices=("all", "draw", "audit", "analyze"), default="all")
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--resume", action="store_true", help="Reuse the files already in the output folder.")
    p.add_argument("--dry-run", action="store_true", help="List the inputs and stop.")
    p.add_argument("--limit", type=int, default=0, help="Read only this many bred networks (a trial).")
    args = p.parse_args(argv)
    if not 1 <= args.num_threads <= 8:
        raise SystemExit("--num-threads must lie in 1..8")
    torch.set_num_threads(args.num_threads)
    root = Path(args.root).resolve()
    sample_dir, control_dir, recount_path, out = (root / v for v in (args.sample_dir, args.control_dir, args.recount, args.output_dir))
    needed = [sample_dir / "sample.json", sample_dir / "units", recount_path,
              *(control_dir / "units" / n / "picbreeder_levels.json" for n in RELEASED)]
    missing = [path for path in needed if not path.exists()]
    for path in needed:
        print(("missing " if path in missing else "found   ") + str(path))
    if args.dry_run:
        return
    if missing:
        raise SystemExit("stored inputs are missing; see the list above")
    if args.stage != "analyze" and out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f"{out} holds files; pass --resume or choose another --output-dir")

    sample_file = _json(sample_dir / "sample.json")
    renderer = CPPNRenderer(CPPNConfig(**{**sample_file["settings"]["cppn"], "render_size": hb.AUDIT["render_size"]}), device="cpu")
    settings = {"experiment": EXPERIMENT, "seed": SEED, "rewirings": REWIRINGS, "limit": args.limit,
                "cppn": dict(renderer.cfg.__dict__), "sample_sha256": file_sha256(sample_dir / "sample.json")}
    key = config_hash(settings)
    drawn = out / "degrees.json"
    if drawn.exists():
        sample = _json(drawn)
        if sample["key"] != key:
            raise SystemExit(f"{drawn} was drawn under other settings; choose another --output-dir")
    elif args.stage in ("all", "draw"):
        out.mkdir(parents=True, exist_ok=True)
        (out / ".gitignore").write_text("# Networks of the human archive: its license forbids redistribution.\ndegrees.json\ndegrees.json.tmp\n",
                                        encoding="utf-8")
        write_json_atomic(drawn, {"key": key, "settings": settings, **draw(load_networks(sample_file, control_dir, args.limit), renderer)})
        sample = _json(drawn)
    else:
        raise SystemExit(f"{drawn} is missing; run --stage draw first")
    print(f"[draw] {len(sample['networks'])} networks with {REWIRINGS} rewirings each; left out {len(sample['left_out'])}", flush=True)
    if args.stage == "draw":
        return

    auditor = hb.Auditor(renderer, FORGET_STEPS, stored_only=args.stage == "analyze")
    units = audit(sample, auditor, out / "units")
    if args.stage == "audit":
        return
    result = analyze(sample, units, control_dir, stored_audits(sample_dir, recount_path, [n["id"] for n in sample["networks"]]))
    if args.limit:
        result["verdict"] = f"trial of {args.limit} networks, not the run: {result['verdict']}"
    write_json_atomic(out / "analysis.json", result)
    (out / "M2_REPORT.md").write_text(report(result), encoding="utf-8")
    write_provenance(out, build_provenance({"settings": settings, "audit": auditor.settings, "sign_draws": hb.SIGN_DRAWS}, repo_root=REPO_ROOT))
    print(f"verdict: {result['verdict']}")
    print(f"report: {out / 'M2_REPORT.md'}")


if __name__ == "__main__":
    main()

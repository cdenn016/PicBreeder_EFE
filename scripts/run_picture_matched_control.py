r"""Human-bred networks against rewirings that draw much the same picture (run M6).

Reading rule: ``docs/reading-rules_2026-12-30_m6.md``. The networks are those of ``sample.json`` of the stored
human-bred control and the three released networks. Stage ``draw`` gives each network many rewirings of the kind of
protocol 8 and keeps the three whose picture lies nearest to its own in DINOv2 space, and, for a second reading, the
three nearest in three statistics of the picture. Stage ``audit`` measures the five proxies of protocol 8 on each
network and on the rewirings it keeps. Stage ``analyze`` prints the checks and then the outcome. The composite is that
of ``run_human_bred_control.py`` in the units of the stored, unmatched rewirings of protocol 8, so that the lead over
matched rewirings and the lead of 0.25 are on one scale:

$$ z_i = \frac{m_i - \bar r^{\mathrm{matched}}_i}{s^{\mathrm{stored}}}. $$

``--root`` is the checkout that holds the stored results; the code is that of the checkout this script lies in.
``matched.json`` in the output folder holds networks of the archive, whose license forbids redistribution, so the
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
from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import matched_marginal_random_genome  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer  # noqa: E402
from efe_picbreeder.provenance import build_provenance, config_hash, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust  # noqa: E402

EXPERIMENT = "m6_picture_matched_rewirings"
SEED = 20_261_230
CANDIDATES = 1000
CHOSEN = 3
BATCH = 50
MIN_NETWORKS = 120
CLOSENESS = 0.4  # check 2
STATISTICS: tuple[str, ...] = ("mirror asymmetry", "fine detail", "contrast")
SELECTIONS: tuple[str, ...] = ("matched", "stats_matched")
PAPER1 = Path("outputs") / "paper1"


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --- pictures -------------------------------------------------------------------------------------------------------


def picture_statistics(images: torch.Tensor) -> np.ndarray:
    r"""Mirror asymmetry, fine detail and contrast of the luminance $L$ of ``images`` ``(B, 3, H, W)``, shape ``(B, 3)``.

    With $v = \mathrm{Var}(L)$: asymmetry $\langle (L - L^{\mathrm{mirrored}})^2 \rangle / v$, fine detail
    $(\langle (\Delta_x L)^2 \rangle + \langle (\Delta_y L)^2 \rangle) / v$ and contrast $\sqrt{v}$. A flat picture has
    zero for all three.
    """
    lum = images.double().mean(dim=1)  # (B, H, W)
    var = lum.var(dim=(1, 2), unbiased=False)  # (B,)
    safe = torch.where(var > 1e-12, var, torch.ones_like(var))
    asym = (lum - lum.flip(2)).pow(2).mean(dim=(1, 2)) / safe
    detail = (lum.diff(dim=2).pow(2).mean(dim=(1, 2)) + lum.diff(dim=1).pow(2).mean(dim=(1, 2))) / safe
    flat = var <= 1e-12
    asym, detail = asym.masked_fill(flat, 0.0), detail.masked_fill(flat, 0.0)
    return torch.stack([asym, detail, var.sqrt()], dim=1).numpy()


def look(genomes: Sequence[Genome], renderer: CPPNRenderer, encoder: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embeddings ``(B, d)``, statistics ``(B, 3)`` and whether each picture is not constant ``(B,)``."""
    size = renderer.cfg.render_size
    embeddings, statistics, varies = [], [], []
    for start in range(0, len(genomes), BATCH):
        images = renderer.render_batch(list(genomes[start:start + BATCH]), render_size=size).float()  # (b, 3, H, W)
        span = (images.amax(dim=(2, 3)) - images.amin(dim=(2, 3))).amax(dim=1)  # (b,)
        varies.append((span >= hb.GRAY_LEVEL).numpy())
        embeddings.append(encoder.encode(images).double().numpy())
        statistics.append(picture_statistics(images))
    return np.concatenate(embeddings), np.concatenate(statistics), np.concatenate(varies)


def first_usable(order: Sequence[int], graphs: Sequence[Genome], renderer: CPPNRenderer, count: int) -> tuple[list[int], int]:
    """The first ``count`` graphs of ``order`` whose picture the audit accepts, and how many it refused on the way."""
    kept: list[int] = []
    refused = 0
    for i in order:
        if len(kept) == count:
            break
        if hb.picture_problem(graphs[i], renderer, renderer.cfg.render_size) is None:
            kept.append(int(i))
        else:
            refused += 1
    return kept, refused


def statistic_distances(statistics: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Euclidean distance of each row of ``statistics`` ``(n, 3)`` from ``own`` ``(3,)``, each in SDs over the rows."""
    scale = statistics.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return np.sqrt((((statistics - own) / scale) ** 2).sum(axis=1))


# --- draw -----------------------------------------------------------------------------------------------------------


def draw_one(net: Mapping[str, Any], stored: Sequence[Mapping[str, Any]], renderer: CPPNRenderer, encoder: Any,
             candidates: int) -> dict[str, Any] | str:
    """The rewirings kept for one network, or why it is left out."""
    source = Genome.from_dict(net["genome"])
    rng = random.Random(f"{EXPERIMENT}|{SEED}|{net['id']}")
    graphs: list[Genome] = []
    not_placed = 0
    for _ in range(candidates):
        try:
            graph = matched_marginal_random_genome(source, renderer.cfg, rng, shuffle_biases=True, swap_fallback=True)
        except ValueError:  # the links of a dense, small network may find no room
            not_placed += 1
            continue
        graphs.append(canonicalize_for_renderer(graph))
    if not graphs:
        return "no rewiring could be drawn"
    own_e, own_s, _ = look([source], renderer, encoder)
    e, s, varies = look(graphs, renderer, encoder)
    index = np.flatnonzero(varies)
    cosine = e @ own_e[0]  # (n,)
    orders = {"matched": index[np.argsort(-cosine[index], kind="stable")]}
    orders["stats_matched"] = index[np.argsort(statistic_distances(s[index], own_s[0]), kind="stable")] if index.size else index
    record: dict[str, Any] = {"draws": {"constant": int((~varies).sum()), "not_placed": not_placed, "candidates": len(graphs)}}
    similarity: dict[str, float] = {}
    statistics: dict[str, list[float]] = {"network": own_s[0].tolist()}
    for name, order in orders.items():
        kept, refused = first_usable(order, graphs, renderer, CHOSEN)
        if len(kept) < CHOSEN:
            return f"fewer than {CHOSEN} usable rewirings among {len(graphs)}"
        record[name] = [graphs[i].to_dict() for i in kept]
        record["draws"][f"refused_{name}"] = refused
        similarity[name] = float(cosine[kept].mean())
        statistics[name] = s[kept].mean(axis=0).tolist()
    if stored:
        se, ss, _ = look([canonicalize_for_renderer(Genome.from_dict(g)) for g in stored], renderer, encoder)
        similarity["stored"] = float((se @ own_e[0]).mean())
        statistics["stored"] = ss.mean(axis=0).tolist()
    return {**record, "similarity": similarity, "statistics": statistics}


def draw(networks: Sequence[Mapping[str, Any]], stored: Mapping[str, Sequence[Mapping[str, Any]]], renderer: CPPNRenderer,
         encoder: Any, candidates: int) -> dict[str, Any]:
    kept: list[dict[str, Any]] = []
    left_out: dict[str, str] = {}
    t0 = time.perf_counter()
    for i, net in enumerate(networks, start=1):
        record = draw_one(net, stored.get(net["id"], []), renderer, encoder, candidates)
        if isinstance(record, str):
            left_out[net["id"]] = record
        else:
            kept.append({**net, **record})
        if i % 10 == 0 or i == len(networks):
            print(f"[draw] {i}/{len(networks)} networks, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return {"networks": kept, "left_out": left_out}


# --- audit ----------------------------------------------------------------------------------------------------------


def audit(sample: Mapping[str, Any], auditor: hb.Auditor, unit_dir: Path) -> list[dict[str, Any]]:
    units = []
    t0 = time.perf_counter()
    for i, net in enumerate(sample["networks"], start=1):
        genomes = {"network": [net["genome"]], **{name: net[name] for name in SELECTIONS}}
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


def closeness(similarity: Mapping[str, float]) -> float:
    r"""$(c_{\mathrm{matched}} - c_{\mathrm{stored}}) / (1 - c_{\mathrm{stored}})$: the share of the distance in cosine
    from the stored rewirings to the network's own picture that matching closes."""
    return (similarity["matched"] - similarity["stored"]) / max(1.0 - similarity["stored"], 1e-12)


def analyze(sample: Mapping[str, Any], units: Sequence[Mapping[str, Any]], control_dir: Path,
            stored: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    by_id = {u["id"]: u for u in units}
    unequal = [n["id"] for n in sample["networks"] for name in SELECTIONS for g in n[name]
               if not hb.same_parts(Genome.from_dict(n["genome"]), Genome.from_dict(g))]
    bred = [n for n in sample["networks"] if not n["released"]]
    closed = np.array([closeness(n["similarity"]) for n in bred])
    checks = {
        "1": {"pass": not unequal, "text": f"{len(unequal)} rewirings differ from their network in nodes, activations, biases or weights"},
        "2": {"pass": bool(closed.size and np.median(closed) >= CLOSENESS),
              "text": f"matching closes a median share of {np.median(closed):.2f} of the cosine distance between a network's "
                      f"picture and those of its stored rewirings; at least {CLOSENESS} is needed"},
        "3": m2.released_check(by_id, control_dir),
        "4": {"pass": len(bred) >= MIN_NETWORKS,
              "text": f"{len(bred)} bred networks have {CHOSEN} usable matched rewirings; at least {MIN_NETWORKS} are needed"},
    }
    complete = [n for n in bred if m2._complete(by_id[n["id"]]["audits"]) and n["id"] in stored and m2._complete(stored[n["id"]])]
    lost = [n["id"] for n in bred if n not in complete]
    if len(complete) < 2:
        raise SystemExit("fewer than two networks with complete audits; no analysis.")
    roots = [n["root"] for n in complete]
    before = [stored[n["id"]] for n in complete]
    after = [by_id[n["id"]]["audits"] for n in complete]

    columns: dict[str, np.ndarray] = {}
    alone: dict[str, np.ndarray] = {}
    sd4 = sd5 = None
    for measure, width in ((hb.components, 4), (hb.proxies_toward_reuse, 5)):
        s_own, s_null = m2._arrays(before, measure)
        scale = hb.pooled_sd(s_null)  # (k,), the units of protocol 8
        own = np.array([measure(a["network"][0]) for a in after])  # (n, k)
        leads = {name: (own - np.array([[measure(g) for g in a[name]] for a in after]).mean(axis=1)) / scale for name in SELECTIONS}
        if width == 4:
            sd4 = scale
            columns = {name: leads[name].mean(axis=1) for name in SELECTIONS}
            columns["stored"] = ((s_own - s_null.mean(axis=1)) / scale).mean(axis=1)
            columns["matched minus stored"] = columns["matched"] - columns["stored"]
        else:
            sd5 = scale
            alone = {m: leads["matched"][:, k] for k, m in enumerate(hb.PROXIES)}
    columns.update(alone)
    values = hb.root_means(np.stack(list(columns.values()), axis=1), roots)
    p = hb.random_sign_flip(values, draws=hb.SIGN_DRAWS, seed=SEED)
    result = {name: m2._test(values[:, k], p[k]) for k, name in enumerate(columns)}

    released = {}
    for net in sample["networks"]:
        if net["released"] and m2._complete(by_id[net["id"]]["audits"]):
            a = by_id[net["id"]]["audits"]
            own = hb.components(a["network"][0])
            released[net["id"]] = float(((own - np.mean([hb.components(g) for g in a["matched"]], axis=0)) / sd4).mean())

    quality = {
        "median_similarity": {k: float(np.median([n["similarity"][k] for n in bred])) for k in (*SELECTIONS, "stored")},
        "median_absolute_difference": {
            name: {k: float(np.median([abs(n["statistics"]["network"][i] - n["statistics"][k][i]) for n in bred]))
                   for k in (*SELECTIONS, "stored")}
            for i, name in enumerate(STATISTICS)},
    }
    by_match = sorted(range(len(complete)), key=lambda i: (-complete[i]["similarity"]["matched"], complete[i]["id"]))
    third = by_match[: max(2, len(complete) // 3)]
    near = hb.root_means(columns["matched"][third][:, None], [roots[i] for i in third])
    closest = m2._test(near[:, 0], hb.random_sign_flip(near, draws=hb.SIGN_DRAWS, seed=SEED)[0])
    primary = result["matched"]
    failed = [f"check {k}" for k, c in checks.items() if not c["pass"]]
    if not checks["1"]["pass"] or not checks["3"]["pass"]:
        verdict = "not read: check 1 or 3 failed"
    elif failed:
        verdict = f"undecided: {', '.join(failed)} failed"
    else:
        verdict = m2.decide(primary["ci_low"], primary["ci_high"])
    return {"experiment": EXPERIMENT, "checks": checks, "failed_checks": failed, "verdict": verdict, "primary": primary,
            "stats_matched": result["stats_matched"], "stored": result["stored"], "matched_minus_stored": result["matched minus stored"],
            "proxies": {m: result[m] for m in hb.PROXIES}, "holm_p": holm_adjust({m: result[m]["p_two_sided"] for m in hb.PROXIES}),
            "released": released, "closest_third": closest, "match_quality": quality, "left_out": dict(sample["left_out"]), "lost_audits": lost,
            "composite_by_network": {n["id"]: float(columns["matched"][i]) for i, n in enumerate(complete)}}


def report(a: Mapping[str, Any]) -> str:
    def _t(r: Mapping[str, Any]) -> str:
        return (f"{r['mean']:+.3f} SD [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], SD {r['sd']:.3f}, positive {r['positive']}/{r['n']}, "
                f"sign-flip p = {r['p_two_sided']:.2g}")

    q = a["match_quality"]
    lines = ["# M6: bred networks against rewirings that draw much the same picture", "", "## Checks", ""]
    lines += [f"Check {k} [{'PASS' if c['pass'] else 'FAIL'}] {c['text']}." + "\n" for k, c in a["checks"].items()]
    lines += ["## Outcome", "", f"Primary, the composite over the rewirings nearest in DINOv2 space: {_t(a['primary'])}.", "",
              f"Verdict: {a['verdict']}.", "",
              f"Lead over the stored rewirings of protocol 8 on the same networks and in the same units: {_t(a['stored'])}.", "",
              f"Matched lead minus stored lead, paired: {_t(a['matched_minus_stored'])}.", "",
              f"Composite over the rewirings nearest in three picture statistics: {_t(a['stats_matched'])}.", "",
              f"Primary composite in the third of the networks whose matches lie nearest: {_t(a['closest_third'])}.", "",
              "Each proxy alone over the DINOv2-matched rewirings, signed toward reuse:", ""]
    lines += [f"{m}: {_t(r)}, Holm over five {a['holm_p'][m]:.2g}." + "\n" for m, r in a["proxies"].items()]
    lines += ["## How well the pictures were matched", "",
              "Median cosine similarity to the network's picture: "
              + ", ".join(f"{k} {v:.3f}" for k, v in q["median_similarity"].items()) + ".", "",
              "| statistic | matched | stats_matched | stored |", "| --- | --- | --- | --- |",
              *(f"| {name} | {d['matched']:.3g} | {d['stats_matched']:.3g} | {d['stored']:.3g} |"
                for name, d in q["median_absolute_difference"].items()),
              "", "The table holds median absolute differences between a network and the mean of the rewirings of each kind.", "",
              "Released networks one by one, composite over matched rewirings: "
              + ", ".join(f"{k} {v:+.3f}" for k, v in a["released"].items()) + ".", "",
              f"Left out before the audit: {len(a['left_out'])}. Lost to a failed audit: {len(a['lost_audits'])}."]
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
    p.add_argument("--candidates", type=int, default=CANDIDATES, help="Rewirings drawn per network before matching.")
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
              *(control_dir / "units" / n / "picbreeder_levels.json" for n in m2.RELEASED)]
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
    settings = {"experiment": EXPERIMENT, "seed": SEED, "candidates": args.candidates, "chosen": CHOSEN, "limit": args.limit,
                "cppn": dict(renderer.cfg.__dict__), "sample_sha256": file_sha256(sample_dir / "sample.json")}
    key = config_hash(settings)
    drawn = out / "matched.json"
    if drawn.exists():
        sample = _json(drawn)
        if sample["key"] != key:
            raise SystemExit(f"{drawn} was drawn under other settings; choose another --output-dir")
    elif args.stage in ("all", "draw"):
        out.mkdir(parents=True, exist_ok=True)
        (out / ".gitignore").write_text("# Networks of the human archive: its license forbids redistribution.\nmatched.json\nmatched.json.tmp\n",
                                        encoding="utf-8")
        stored_graphs = {str(n["id"]): n["rewirings"] for n in sample_file["networks"] if "rewirings" in n}
        found = draw(m2.load_networks(sample_file, control_dir, args.limit), stored_graphs, renderer, hb.load_encoder(), args.candidates)
        write_json_atomic(drawn, {"key": key, "settings": settings, **found})
        sample = _json(drawn)
    else:
        raise SystemExit(f"{drawn} is missing; run --stage draw first")
    print(f"[draw] {len(sample['networks'])} networks; left out {len(sample['left_out'])}", flush=True)
    if args.stage == "draw":
        return

    auditor = hb.Auditor(renderer, m2.FORGET_STEPS, stored_only=args.stage == "analyze")
    units = audit(sample, auditor, out / "units")
    if args.stage == "audit":
        return
    result = analyze(sample, units, control_dir, m2.stored_audits(sample_dir, recount_path, [n["id"] for n in sample["networks"]]))
    if args.limit:
        result["verdict"] = f"trial of {args.limit} networks, not the run: {result['verdict']}"
    write_json_atomic(out / "analysis.json", result)
    (out / "M6_REPORT.md").write_text(report(result), encoding="utf-8")
    write_provenance(out, build_provenance({"settings": settings, "audit": auditor.settings, "sign_draws": hb.SIGN_DRAWS}, repo_root=REPO_ROOT))
    print(f"verdict: {result['verdict']}")
    print(f"report: {out / 'M6_REPORT.md'}")


if __name__ == "__main__":
    main()

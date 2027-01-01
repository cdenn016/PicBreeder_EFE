r"""Summaries of stored results of the measurement study that no stored file held. No encoder and no model is run.

Each summary is written to ``<out>/<name>/summary.json``. It holds aggregated values only, with no genome and no
identifier of a single network of the bred archive. Run from the repository root::

    python scripts/summarize_measurement_readings.py --out outputs/paper1

Stored files read, by summary (paths under ``outputs/paper1/`` unless they start with ``llm_efe_picbreeder/``):

- ``recounted_leads``: ``live_unit_recount/rows.json``; ``human_bred_control/sample.json`` and ``units/``;
  ``m2_degree_rewirings/degrees.json`` and ``units/``; ``m6_picture_matched_rewirings/matched.json`` and ``units/``.
- ``sample_sizes``: ``human_bred_control/sample.json``, ``m8_random_selection/sample.json``,
  ``m6_picture_matched_rewirings/matched.json``.
- ``forgetting_side_readings``: ``cyclic_forgetting_human_bred/analysis.json`` and ``units/forget/``;
  ``cyclic_forgetting_live_tasks/analysis.json``.
- ``concept_features``: ``llm_efe_picbreeder/outputs/paper2/phase1_track1_random_graphs/units/twins/`` and ``nulls/``.
- ``twin_side_readings``: ``rconstruct_twins/summary.json``, ``live_unit_recount/rows.json``,
  ``kumar_alignment_10seed/summary.json``, ``phase12_object_ufr/summary.json``, ``ufr_forgetting_10seed/summary.json``.

``recounted_leads``, ``sample_sizes``, ``forgetting_side_readings`` and ``concept_features`` read genomes or
per-network files, which this repository does not track.

The composite of a network and its comparison graphs $r_1, \dots, r_K$ is the mean over four terms of
$s_j (v_j - \bar r_j) / \sigma_j$, where $s_j$ orients the measure toward reuse, the first term is the mean of the two
shares of distinct maps and $\sigma_j$ is the square root of the mean over networks of the sample variance between the
graphs of one network.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import statistics as st
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
P1 = REPO_ROOT / "outputs" / "paper1"
P2 = REPO_ROOT / "llm_efe_picbreeder" / "outputs" / "paper2"
PROXIES: tuple[str, ...] = ("novel_map_fraction", "novel_map_fraction_active", "pca_active_hidden_sym_energy",
                            "col_sweep_straightness", "col_sweep_mid_jitter")
NAMES: tuple[str, ...] = ("distinct_maps_own_units", "distinct_maps_live_units", "symmetry_energy", "sweep_straightness", "sweep_jitter")
SIGN = np.array([-1.0, -1.0, -1.0, 1.0, -1.0])
ARMS: tuple[str, ...] = ("network", "rewirings", "growths", "random_graphs")

Audits = dict[str, dict[str, list[dict[str, Any]]]]


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def measures(audit: dict[str, Any]) -> np.ndarray:
    """The five measures of one graph, oriented toward reuse, ``(5,)``."""
    return SIGN * np.array([float(audit[m]) if audit.get(m) is not None else np.nan for m in PROXIES])


def components(audit: dict[str, Any]) -> np.ndarray:
    """The four terms of the composite, the two shares averaged, ``(4,)``."""
    p = measures(audit)
    return np.concatenate([[p[:2].mean()], p[2:]])


def interval(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    r"""Mean with its 95% interval $\bar x \pm t_{n-1} s / \sqrt n$."""
    v = np.asarray(values, float)
    n, mean, sd = len(v), float(v.mean()), float(v.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"mean": mean, "ci95": [mean - half, mean + half], "sd_between_networks": sd, "n": n}


def sign_flip(differences: Sequence[float]) -> float:
    """Exact two-sided sign-flip p-value of the sum of paired differences."""
    observed = abs(sum(differences))
    signs = itertools.product((1, -1), repeat=len(differences))
    return sum(abs(sum(s * d for s, d in zip(sg, differences))) >= observed - 1e-12 for sg in signs) / 2 ** len(differences)


def units(folder: str, ids: Sequence[str]) -> Audits:
    return {i: load(P1 / folder / "units" / f"{i}.json")["audits"] for i in ids}


def bred_audits(ids: Sequence[str], recounted: dict[tuple[str, str], float]) -> Audits:
    """Stored audits of the bred networks and their graphs, with the recounted live-unit share where one is given."""
    stored = units("human_bred_control", ids)
    out: Audits = {}
    for i in ids:
        out[i] = {}
        for arm in ARMS:
            listed = []
            for k, audit in enumerate(stored[i][arm]):
                audit = dict(audit)
                if (arm, f"{i}/{k}") in recounted:
                    audit["novel_map_fraction_active"] = recounted[arm, f"{i}/{k}"]
                listed.append(audit)
            out[i][arm] = listed
    return out


def scores(audits: Audits, ids: Sequence[str], arm: str, scale: Audits | None = None,
           scale_arm: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    r"""Composite ``(n,)``, per-measure leads ``(n, 5)``, terms ``(n, 4)`` and the networks kept.

    ``scale`` and ``scale_arm`` name other graphs whose spread gives the units $\sigma_j$.
    """
    spread_from, spread_arm = scale or audits, scale_arm or arm
    keep = [i for i in ids if all("failed" not in a and np.isfinite(components(a)).all()
                                  for a in (audits[i]["network"][0], *audits[i][arm], *spread_from[i][spread_arm]))]

    def leads(measure: Callable[[dict[str, Any]], np.ndarray]) -> np.ndarray:
        own = np.array([measure(audits[i]["network"][0]) for i in keep])
        graphs = np.array([[measure(a) for a in audits[i][arm]] for i in keep])
        spread = np.array([[measure(a) for a in spread_from[i][spread_arm]] for i in keep])
        return (own - graphs.mean(axis=1)) / np.sqrt(spread.var(axis=1, ddof=1).mean(axis=0))

    terms = leads(components)
    return terms.mean(axis=1), leads(measures), terms, keep


def lead_row(audits: Audits, ids: Sequence[str], arm: str, scale: Audits | None = None,
             scale_arm: str | None = None) -> dict[str, Any]:
    composite, per_measure, terms, _ = scores(audits, ids, arm, scale, scale_arm)
    out: dict[str, Any] = {"composite": interval(composite), "networks_ahead": int((composite > 0).sum())}
    for k, name in enumerate(NAMES):
        out[name] = interval(per_measure[:, k])
    out["composite_without_symmetry_energy"] = interval(np.delete(terms, 1, axis=1).mean(axis=1))
    return out


def movable_zero_link(genome: dict[str, Any]) -> bool:
    """Whether a rewiring can move a connection of weight zero (all but those that only hold a dead output)."""
    kind = {node["id"]: node["kind"] for node in genome["nodes"]}
    links = [c for c in genome["connections"] if c.get("enabled", True)]
    zero = [c for c in links if c["weight"] == 0.0]
    fixed: list[dict[str, Any]] = []
    for node_id, node_kind in kind.items():
        if node_kind == 2:
            into = [c for c in links if c["out_id"] == node_id]
            if into and all(c["weight"] == 0.0 and kind[c["in_id"]] == 0 for c in into):
                fixed += into
    return any(c not in fixed for c in zero)


def recounted_leads(bred_sample: list[dict[str, Any]], recount_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Table 3 (bred networks), Section 5.1 (percentiles) and Section 5.2."""
    ids = [n["id"] for n in bred_sample]
    live = {(r["group"], r["name"]): float(r["fraction"]) for r in recount_rows if r["source"] == "human_bred"}
    bred, before = bred_audits(ids, live), bred_audits(ids, {})
    out: dict[str, Any] = {
        "about": "Table 3, columns of the bred networks, and Section 5.2, with live-unit shares counted by one threshold "
                 "(paper1/live_unit_recount). 'before_recount' gives the same readings from the shares that the run itself stored.",
        "rewirings": lead_row(bred, ids, "rewirings"), "neutral_growths": lead_row(bred, ids, "growths"),
        "random_graphs": lead_row(bred, ids, "random_graphs"),
        "before_recount": {"rewirings": lead_row(before, ids, "rewirings"), "neutral_growths": lead_row(before, ids, "growths"),
                           "random_graphs": lead_row(before, ids, "random_graphs")}}
    degree = [n["id"] for n in load(P1 / "m2_degree_rewirings" / "degrees.json")["networks"] if not n["released"]]
    out["degree_preserving_rewirings"] = lead_row(units("m2_degree_rewirings", degree), degree, "rewirings")
    matched = [n["id"] for n in load(P1 / "m6_picture_matched_rewirings" / "matched.json")["networks"] if not n["released"]]
    out["picture_matched_rewirings_in_units_of_unmatched"] = lead_row(
        units("m6_picture_matched_rewirings", matched), matched, "matched", bred, "rewirings")

    composite, _, _, keep = scores(bred, ids, "rewirings")
    grown = np.array([[components(a) for a in bred[i]["growths"]] for i in keep]).mean(axis=1)
    rewired = np.array([[components(a) for a in bred[i]["rewirings"]] for i in keep])
    out["growths_over_rewirings"] = interval(
        ((grown - rewired.mean(axis=1)) / np.sqrt(rewired.var(axis=1, ddof=1).mean(axis=0))).mean(axis=1))
    out["lead_sd_between_families"] = float(composite.std(ddof=1))
    out["lead_sd_over_lead"] = float(composite.std(ddof=1) / composite.mean())
    out["networks_below_the_mean_of_their_rewirings"] = int((composite < 0).sum())
    out["share_of_distinct_maps_over_live_units"] = {
        arm: float(np.mean([np.mean([a["novel_map_fraction_active"] for a in bred[i][arm]]) for i in ids])) for arm in ARMS}

    movable = [n["id"] for n in bred_sample if movable_zero_link(n["genome"])]
    others = [i for i in ids if i not in set(movable)]
    out["zero_weight_split"] = {
        "networks_with_movable_zero_weight": len(movable), "lead": interval(scores(bred, movable, "rewirings")[0]),
        "other_networks": len(others), "lead_others": interval(scores(bred, others, "rewirings")[0])}

    control = [r for r in recount_rows if r["source"] == "positive_control"]
    released: dict[str, Any] = {}
    for net in ("skull", "butterfly", "apple"):
        value = next(r["fraction"] for r in control if r["group"] == "picbreeder" and r["name"].startswith(net))
        released[net] = {}
        for group, label in (("r2", "rewirings"), ("r1", "random_graphs")):
            draws = [r["fraction"] for r in control if r["group"] == group and r["name"].startswith(net)]
            below = sum(d < value for d in draws) + 0.5 * sum(d == value for d in draws)
            released[net][label] = {"draws": len(draws), "percentile": 100.0 * below / len(draws)}
    out["released_networks_percentiles_live_units"] = released
    return out


def sample_sizes(bred_sample: list[dict[str, Any]]) -> dict[str, Any]:
    """Section 3.1 (hidden units) and Section 5.3 (candidates per network)."""
    random_bred = load(P1 / "m8_random_selection" / "sample.json")["networks"]
    out: dict[str, Any] = {"about": "Section 3.1: hidden units of the 150 sampled networks of each set. Section 5.3: candidates "
                                    "drawn per network for the picture-matched rewirings."}
    for label, sample in (("bred_by_people", bred_sample), ("bred_at_random", random_bred)):
        out[label] = {"networks": len(sample), "median_hidden_units": st.median(n["num_hidden"] for n in sample)}
    settings = load(P1 / "m6_picture_matched_rewirings" / "matched.json")["settings"]
    out["picture_matched_rewirings"] = {"candidates_per_network": settings["candidates"], "kept_per_network": settings["chosen"]}
    return out


def released_forgetting() -> dict[str, Any]:
    r"""Released networks against their rewirings, with and without the two rewirings whose twins collapsed.

    The factor is $10^{\bar x}$ of the log ratios $x$ and the p-value permutes the labels of the released networks.
    """
    part = load(P1 / "cyclic_forgetting_live_tasks" / "analysis.json")["part_b"]
    genomes, collapsed = part["genomes"], set(part["post_hoc"]["collapsed_twins"])
    released = [g["log_ratio_mse"] for k, g in genomes.items() if k.startswith("picbreeder/")]
    rewired = [k for k in genomes if k.startswith("rewired/")]
    out: dict[str, Any] = {}
    for label, keys in (("all_nine_rewirings", rewired), ("without_the_two_collapsed", [k for k in rewired if k not in collapsed])):
        values = [genomes[k]["log_ratio_mse"] for k in keys]
        mean, se = st.mean(values), st.stdev(values) / math.sqrt(len(values))
        t = float(stats.t.ppf(0.975, len(values) - 1))
        pool, observed, hits, total = released + values, abs(st.mean(released) - mean), 0, 0
        for chosen in itertools.combinations(range(len(pool)), len(released)):
            inside = [pool[i] for i in chosen]
            outside = [pool[i] for i in range(len(pool)) if i not in chosen]
            total += 1
            hits += abs(st.mean(inside) - st.mean(outside)) >= observed - 1e-12
        out[label] = {"rewirings": len(values), "factor": 10 ** mean, "ci95": [10 ** (mean - t * se), 10 ** (mean + t * se)],
                      "permutation_p_released_against_rewirings": hits / total}
    out["released_factors"] = {k.split("/")[1]: 10 ** g["log_ratio_mse"] for k, g in genomes.items() if k.startswith("picbreeder/")}
    return out


def forgetting_side_readings() -> dict[str, Any]:
    """Section 7: the side readings of the forgetting tests."""
    base = P1 / "cyclic_forgetting_human_bred"
    primary: dict[str, float] = load(base / "analysis.json")["differences"]["rewirings"]
    rewired: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for path in sorted((base / "units" / "forget" / "rewired").glob("*.json")):
        unit = load(path)
        rewired[unit.get("parent") or unit["name"].rsplit("_", 1)[0]].append(unit)
    own = {u["name"]: u for u in (load(p) for p in sorted((base / "units" / "forget" / "human_bred").glob("*.json")))}

    def per_target(runs: list[dict[str, Any]], key: str) -> float:
        return sum(u["report"][key] for u in runs) / sum(u["report"]["steps_total"] for u in runs)

    bred = [own[n] for n in primary]
    nulls = [u for n in primary for u in rewired[n]]
    strict = interval([d for n, d in primary.items() if all(u["tier"] == 1 for u in rewired[n])])
    return {
        "about": "Section 7. The 45 networks of the primary outcome and their two rewirings.",
        "networks": len(bred), "rewiring_runs": len(nulls),
        "share_of_targets_reached": {"bred": per_target(bred, "steps_reaching_threshold"), "rewirings": per_target(nulls, "steps_reaching_threshold")},
        "optimization_steps_per_target": {"bred": per_target(bred, "iterations_total"), "rewirings": per_target(nulls, "iterations_total")},
        "rewiring_tasks_of_the_second_tier": sum(u["tier"] == 2 for u in nulls),
        "networks_whose_rewirings_both_have_a_first_tier_task": {
            "n": strict["n"], "bred_forget_times_as_much": 10 ** strict["mean"], "ci95": [10 ** strict["ci95"][0], 10 ** strict["ci95"][1]]},
        "released_networks": released_forgetting()}


def concept_features() -> dict[str, Any]:
    """Sections 3.1 and 8: concept networks per target feature of the two language models."""
    track = P2 / "phase1_track1_random_graphs" / "units"

    def features(paths: list[Path]) -> dict[str, dict[str, int]]:
        count: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        for path in paths:
            unit = load(path)
            if unit["teacher"] == "algo_companion":  # a synthetic teacher, not one of the two language models
                continue
            for elite in unit["elites"]:
                count[unit["teacher"]][elite["concept_label"]] += 1
        return {teacher: dict(found) for teacher, found in count.items()}

    twins = {p.name for p in (track / "twins").glob("*.json")}
    nulls = sorted((track / "nulls").glob("*.json"))
    return {"about": "Sections 3.1 and 8: networks per target feature.",
            "seeds_of_the_twin_comparison": features([p for p in nulls if p.name in twins]),
            "seeds_of_the_rewiring_comparison": features(nulls)}


def twin_side_readings(recount_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Section 4.2 (random graphs against twins, Spearman correlations) and Section 4.1 (sweeps against sparse twins)."""
    graphs = load(P1 / "rconstruct_twins" / "summary.json")["records"]["r_construct"]
    share = {r["name"]: float(r["fraction"]) for r in recount_rows if r["group"] == "R-CONSTRUCT"}
    random_graphs: dict[str, Any] = {}
    filters: tuple[tuple[str, Callable[[dict[str, Any]], bool]], ...] = (
        ("all_graphs", lambda x: True),
        ("graphs_whose_three_twins_reach_r2_0.95", lambda x: all(q["dense_twin_r2"] >= 0.95 for q in x["audit"]["twins"])))
    for label, keep in filters:
        by_seed: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
        for x in graphs:
            if keep(x):
                twin = st.mean(q["novel_map_fraction_active"] for q in x["audit"]["twins"])
                by_seed[x["seed"]].append((share[f"seed{x['seed']}/{x['rank']}"], twin))
        random_graphs[label] = {
            "graphs": sum(len(v) for v in by_seed.values()),
            "graph_share_per_live_unit": st.mean(st.mean(a for a, _ in v) for v in by_seed.values()),
            "twin_share_per_live_unit": st.mean(st.mean(c for _, c in v) for v in by_seed.values()),
            "seeds_on_which_the_graphs_have_the_lower_share": sum(st.mean(c - a for a, c in v) > 0 for v in by_seed.values()),
            "seeds": len(by_seed)}

    heroes = load(P1 / "kumar_alignment_10seed" / "summary.json")
    objects = load(P1 / "phase12_object_ufr" / "summary.json")["per_object"]
    fits = [(heroes["per_seed"][str(s)]["layerized_sgd"]["train_info"], heroes["per_seed"][str(s)]["layerized_efe"]["maps_pca"])
            for s in heroes["seeds"]]
    fits += [(objects[o]["layerized_sgd"]["train_info"], objects[o]["layerized_efe"]["maps_pca"]) for o in ("eye", "apple", "mushroom")]
    for label, rows, measure in (("share_13_networks", fits, "novel_map_fraction"), ("count_10_heroes", fits[:10], "num_novel_maps")):
        rho = stats.spearmanr([twin["mse"] for twin, _ in rows], [maps[measure] for _, maps in rows]).statistic
        random_graphs[f"spearman_rho_difficulty_against_{label}"] = float(rho)
    random_graphs["difficulty"] = "the pixel error of the dense twin; it ranks the networks as its PSNR does"

    per_seed = load(P1 / "ufr_forgetting_10seed" / "summary.json")["per_seed"]
    sweeps: dict[str, Any] = {}
    for probe, label in (("probe1_random_dir", "random_directions"), ("coord_sweep", "single_connections_eight_most_active")):
        d = [per_seed[s]["efe_hero"][probe]["mean_path_straightness"] - per_seed[s]["sgd_twin"][probe]["mean_path_straightness"]
             for s in per_seed]
        sweeps[label] = {"networks_straighter_than_sparse_twin": sum(x > 0 for x in d), "of": len(d), "sign_flip_p": sign_flip(d)}
    return {"random_graphs_section_4_2": random_graphs, "sparse_twin_sweeps_section_4_1": sweeps}


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--out", type=str, default="outputs/paper1")
    args = parser.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    recount_rows = load(P1 / "live_unit_recount" / "rows.json")
    bred_sample = load(P1 / "human_bred_control" / "sample.json")["networks"]
    summaries: dict[str, dict[str, Any]] = {
        "recounted_leads": recounted_leads(bred_sample, recount_rows),
        "sample_sizes": sample_sizes(bred_sample),
        "forgetting_side_readings": forgetting_side_readings(),
        "concept_features": concept_features(),
        "twin_side_readings": twin_side_readings(recount_rows)}
    for name, value in summaries.items():
        target = out / name / "summary.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, indent=1), encoding="utf-8")
        print(f"wrote {name}/summary.json")


if __name__ == "__main__":
    main()

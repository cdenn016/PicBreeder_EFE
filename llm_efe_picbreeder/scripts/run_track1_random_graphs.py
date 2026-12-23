r"""Rewired random graphs against the evolved networks of Track 1 (protocol 4 of docs/hypotheses_2026-12-21_protocols.md).

Question: do random sparse graphs made of the evolved networks' own parts show at least half of the
gap in the share of novel internal maps that the evolved networks show against their dense twins?

Stage ``twins`` (decides): 20 seeds, Cascading arm, two elites per seed, both language-model teachers
and, described only, the torus teacher. Every evolved network and one rewiring of it are audited by
``_audit_single_elite`` of ``run_phase1_track1_ufr.py`` with the same audit seed, each against dense SGD
and ReLU twins of its own layer widths. With $s$ the share of novel maps among the hidden units,

$$ g = s_{\mathrm{SGD\,twin}} - s_{\mathrm{network}}, \qquad
   D = g_{\mathrm{rewired}} - \tfrac{1}{2}\, g_{\mathrm{evolved}}, $$

$g$ averaged over the two elites and $D$ over the two teachers. Refuted if the 95% t interval of $D$ over
seeds lies below 0, supported if it lies above 0, undecided otherwise.

Stage ``nulls``: these 20 seeds and 80 more without twins. The evolved network's share is compared with
the mean of 20 rewirings (equivalence margin 0.10 on the 90% interval) and, described only, with the mean
of 20 graphs that keep the wiring and redraw weights and biases.

Stage ``analyze`` prints the checks first and then the outcome, and refuses an incomplete run.
``--stage all`` (default) runs the three in this order.

A graph whose output has a standard deviation below the floor of the search (0.04 on either half of the
corpus, ``Track1FieldScorer.compute_r_nat``) is redrawn and counted, and so is one whose layered port
differs from the graph by more than ``audit.layerize_atol``, which the audit would refuse.

No language model is loaded: the two corpus files are copied from the stored ten-seed run, and the script
stops if they are missing. Outputs under ``experiment.output_dir``: ``units/<stage>/<teacher>__s<seed>.json``
with every genome, ``analysis.json`` and ``TRACK1_RANDOM_GRAPHS_REPORT.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence


def _early_threads(argv: list[str], default: str = "6") -> str:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--num-threads="):
            return tok.split("=", 1)[1]
    return default


if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = _early_threads(sys.argv)

import torch  # noqa: E402
import yaml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
for _p in (PKG_ROOT / "scripts", PKG_ROOT / "src", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_phase1_track1_ufr as phase1  # noqa: E402
from efe_picbreeder.config import CPPNConfig  # noqa: E402
from efe_picbreeder.cppn.genome import Genome, NodeKind  # noqa: E402
from efe_picbreeder.cppn.picbreeder_import import matched_marginal_random_genome  # noqa: E402
from efe_picbreeder.provenance import (  # noqa: E402
    build_provenance,
    config_hash,
    json_sha256,
    read_provenance,
    write_provenance,
)
from efe_picbreeder.stats import exact_sign_flip_test, holm_adjust, paired_t_interval, sample_sd  # noqa: E402
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG  # noqa: E402
from llm_efe_picbreeder.diagnostics.ufr_suite import _deduplicate_novel_vectors  # noqa: E402
from llm_efe_picbreeder.substrates.track1_circuit.algo_symbol_circuit import build_algo_symbol_dataset  # noqa: E402
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (  # noqa: E402
    TeacherConceptDataset,
    Track1CircuitEvaluator,
    Track1EvolutionConfig,
    Track1FieldScorer,
    run_track1_evolution,
)

EXPERIMENT = "track1_random_graphs"
REPORT_NAME = "TRACK1_RANDOM_GRAPHS_REPORT.md"
DEFAULT_CONFIG = PKG_ROOT / "configs" / "track1_random_graphs.yaml"
LLM_TEACHERS: tuple[str, ...] = ("primary_gemma3_1b", "crosscheck_gemma2_2b")
TORUS = "algo_companion"
STAGES: tuple[str, ...] = ("twins", "nulls")
UNIT_SCHEMA = 1
MAX_THREADS = 8

# The decision rule of the protocol.
GAP_FRACTION = 0.5
EQUIVALENCE_MARGIN = 0.10
STORED_SHARES = {"primary_gemma3_1b": 0.229, "crosscheck_gemma2_2b": 0.190}
SHARE_TOL = 1e-6  # shares are ratios of small integers, so that any changed count exceeds this

# Sensitivity line that keeps a network only together with its rewiring; the line of the protocol admits each by itself.
PAIRWISE_ADMISSION = "pairs of which both networks meet the fit rule (added after the run)"

# Seconds per Cascading run (mean over the stored ten-seed run) and per audited network without the
# learning-rate sweep (wall time of the stored five-seed run minus its evolution, over its 30 networks).
SECONDS = {"primary_gemma3_1b": (19.3, 15.1), "crosscheck_gemma2_2b": (16.7, 21.5), TORUS: (4.6, 14.1)}
SECONDS_PER_DRAW = 0.012  # measured on synthetic data of the corpus size with stand-in genomes of 14 hidden nodes


# ---------------------------------------------------------------------------
# Configuration, folders, corpus files
# ---------------------------------------------------------------------------


def load_config(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _config_dir(cfg: dict[str, Any], key: str) -> Path:
    p = Path(str(cfg["experiment"][key]))
    return p if p.is_absolute() else REPO_ROOT / p


def output_dir(cfg: dict[str, Any]) -> Path:
    return _config_dir(cfg, "output_dir")


def stored_dir(cfg: dict[str, Any]) -> Path:
    return _config_dir(cfg, "stored_run_dir")


def stage_seeds(cfg: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Seeds of stage 1 and of stage 2; the latter begin with those of stage 1."""
    first = [int(s) for s in cfg["experiment"]["seeds"]]
    return first, first + [int(s) for s in cfg["experiment"]["stage2_seeds"]]


def evolution_config(cfg: dict[str, Any], teacher: str) -> Track1EvolutionConfig:
    """The evolution settings of the stored run; those of the torus teacher are literals of its script."""
    if teacher == TORUS:
        return Track1EvolutionConfig(
            total_eval_budget=int(cfg["teachers"][TORUS]["total_eval_budget"]), pop_size=48, num_parents=12, max_bursts=3,
            min_burst_gen=15, burst_cooldown=15, burst_threshold=0.04, burst_generations=30, burst_pop_size=24, rff_dim=256,
        )
    names = {f.name for f in dataclasses.fields(Track1EvolutionConfig)}
    return Track1EvolutionConfig(**{k: v for k, v in cfg["evolution"].items() if k in names})


def _differences(a: Any, b: Any, prefix: str) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _differences(a.get(k), b.get(k), f"{prefix}.{k}")]
    return [] if a == b else [prefix]


def config_problems(cfg: dict[str, Any]) -> list[str]:
    """Departures from the protocol: seeds, and settings that differ from those of the stored run."""
    first, second = stage_seeds(cfg)
    problems = []
    if len(first) != 20 or len(second) != 100 or len(set(second)) != len(second):
        problems.append(f"expected 20 and 100 distinct seeds, found {len(first)} and {len(second)}")
    if int(cfg["null_graphs"]["draws_per_kind"]) != 20:
        problems.append("the protocol fixes 20 graphs of each kind per network")
    path = stored_dir(cfg) / "summary.json"
    if not path.exists():
        return problems + [f"stored run {_rel(path)} is missing; check (1) needs it"]
    stored = json.loads(path.read_text(encoding="utf-8"))
    absent = [s for s in stored["seeds"] if s not in first]
    if absent:
        problems.append(f"registered seeds missing from experiment.seeds: {absent}")
    old = json.loads(json.dumps(stored["provenance"]["config"]["cfg"]))
    old["audit"]["matched_adaptation"]["enabled"] = False  # the sweep follows the audit and changes none of its shares
    for block in ("corpus", "teachers", "evolution", "audit"):
        problems += [f"differs from the stored run: {d}" for d in _differences(cfg[block], old[block], block)]
    return problems


def folder_problem(cfg: dict[str, Any]) -> str | None:
    """Reason not to write into the output folder, or ``None``. A folder with only ``cache`` in it is free."""
    out = output_dir(cfg)
    if out.resolve() == stored_dir(cfg).resolve():
        return f"{_rel(out)} is the folder of the stored run"
    if not out.exists() or all(p.name == "cache" for p in out.iterdir()):
        return None
    experiment = ((read_provenance(out) or {}).get("config") or {}).get("experiment") or {}
    return None if experiment.get("name") == EXPERIMENT else f"{_rel(out)} holds results of something else"


def corpus_fingerprint(cfg: dict[str, Any], teacher: str) -> str:
    """Fingerprint that ``run_phase1_track1_ufr._load_or_extract_teacher`` stores beside a corpus file."""
    payload = {"teacher_key": teacher, "corpus": cfg["corpus"], "teacher": cfg["teachers"][teacher],
               "cpu_bf16": bool(cfg["experiment"]["cpu_bf16"])}
    return json_sha256(payload, default=str)[:24]


def _corpus_names(teacher: str) -> tuple[str, str]:
    return f"{teacher}_corpus_dataset.pt", f"{teacher}_corpus_dataset.meta.json"


def corpus_status(cfg: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """``"present"`` or ``"copy"`` for each language-model teacher, and the problems found."""
    states: dict[str, str] = {}
    problems: list[str] = []
    new, old = output_dir(cfg) / "cache", stored_dir(cfg) / "cache"
    for teacher in LLM_TEACHERS:
        names = _corpus_names(teacher)
        source = {n: next((d for d in (new, old) if (d / n).exists()), None) for n in names}
        absent = [n for n, d in source.items() if d is None]
        if absent:
            problems.append(f"{', '.join(absent)}: neither in {_rel(new)} nor in {_rel(old)}")
            continue
        meta = json.loads((source[names[1]] / names[1]).read_text(encoding="utf-8"))
        if meta.get("cache_fingerprint") != corpus_fingerprint(cfg, teacher):
            problems.append(f"{names[1]} in {_rel(source[names[1]])} belongs to another configuration")
            continue
        states[teacher] = "present" if all(d == new for d in source.values()) else "copy"
    return states, problems


def copy_corpus_files(cfg: dict[str, Any]) -> None:
    """Copy corpus files that the new folder lacks from the stored run; nothing is written to the latter."""
    new, old = output_dir(cfg) / "cache", stored_dir(cfg) / "cache"
    new.mkdir(parents=True, exist_ok=True)
    for name in (n for t in LLM_TEACHERS for n in _corpus_names(t)):
        if not (new / name).exists():
            tmp = new / (name + ".tmp")
            shutil.copyfile(old / name, tmp)
            os.replace(tmp, new / name)
            print(f"copied {name} from {_rel(old)}")


def load_teacher(cfg: dict[str, Any], teacher: str) -> tuple[TeacherConceptDataset, list[torch.Tensor] | None]:
    """The corpus dataset and, for the torus, its symmetry permutations. Never extracts from a model."""
    if teacher == TORUS:
        block = cfg["teachers"][TORUS]
        dataset, perms = build_algo_symbol_dataset(modulus=int(block["modulus"]), d_epi=int(block["d_epi"]), seed=42)
        return dataset, perms.as_list()
    return TeacherConceptDataset.load(str(output_dir(cfg) / "cache" / _corpus_names(teacher)[0])), None


# ---------------------------------------------------------------------------
# Networks: evolution, random graphs, counts
# ---------------------------------------------------------------------------


def evolve(dataset: TeacherConceptDataset, evo: Track1EvolutionConfig, seed: int, top_k: int) -> list[Any]:
    """Top elites of the Cascading arm, called as in the stored run.

    Every random draw in ``run_track1_evolution`` comes from generators seeded with ``seed``, so that the
    arms which ran before it in the stored run do not matter.
    """
    result = run_track1_evolution(dataset, arm="cascading_efe", seed=int(seed), config=evo, top_k_elites=top_k)
    return result.top_elites[:top_k]


def redraw_weights(source: Genome, rng: random.Random, genome_id: int = 0) -> Genome:
    r"""Same wiring and activations with $w \sim N(0, \overline{w^2})$ and $b \sim N(0, \overline{b^2})$.

    The mean squares run over the enabled connections and over the hidden and output nodes of ``source``.
    """
    g = source.clone(new_genome_id=genome_id)
    conns = sorted(g.enabled_connections(), key=lambda c: c.innovation_id)
    nodes = [g.nodes[n] for n in sorted(g.nodes) if g.nodes[n].kind != NodeKind.INPUT]
    rms_w = math.sqrt(sum(c.weight**2 for c in conns) / len(conns))
    rms_b = math.sqrt(sum(n.bias**2 for n in nodes) / len(nodes))
    for c in conns:
        c.weight = rng.gauss(0.0, rms_w)
    for n in nodes:
        n.bias = rng.gauss(0.0, rms_b)
    return g


def _port(genome: Genome, evaluator: Track1CircuitEvaluator) -> LayerizedDAG:
    return LayerizedDAG(genome, num_inputs=evaluator.num_inputs, num_outputs=1, output_mode="sigmoid", device="cpu")


def draw_graph(
    kind: str,
    source: Genome,
    rng: random.Random,
    evaluator: Track1CircuitEvaluator,
    scorer: Track1FieldScorer,
    *,
    atol: float,
    max_draws: int,
) -> tuple[Genome | None, dict[str, Any]]:
    """One random graph of ``kind`` (``"rewired"`` or ``"redrawn"``) with a varying output and a lossless port.

    Returns ``None`` for the graph if ``max_draws`` tries give none.
    """
    cppn_cfg = CPPNConfig(num_inputs=evaluator.num_inputs, num_outputs=1)
    record: dict[str, Any] = {"redrawn_flat_output": 0, "redrawn_port_error": 0}
    for _ in range(int(max_draws)):
        info: dict[str, Any] = {}
        if kind == "rewired":
            graph = matched_marginal_random_genome(source, cppn_cfg, rng, shuffle_biases=True, swap_fallback=True, info=info)
        else:
            graph = redraw_weights(source, rng)
        field = evaluator.evaluate_batch([graph], scorer.dataset.coords)  # (1, N, 1)
        if float(scorer.compute_r_nat(field)[0]) < 0.0:
            record["redrawn_flat_output"] += 1
        elif _port(graph, evaluator).verify_equivalence(graph, evaluator, scorer.dataset.coords, strict=False) > atol:
            record["redrawn_port_error"] += 1
        else:
            return graph, {**record, **info}
    return None, record


@torch.no_grad()
def port_counts(lay: LayerizedDAG, coords: torch.Tensor) -> dict[str, Any]:
    r"""Counts over the hidden units of a layered port, with the novel maps counted as in the audit.

    ``pass_through_units`` are the slots that the port adds to carry a value to a later layer (its
    ``is_novel`` mask is false there); they repeat an earlier map and are never novel. ``live_units``
    vary over the corpus ($\mathrm{var} > 10^{-6}$, the audit's rule), pass-through units included. A dense
    twin has no pass-through unit, so that its share is the same with and without them.
    """
    layers = [h.detach().cpu().float() for h in lay.forward_with_activations(coords)[0]]  # each (N, w_l)
    novel, _ = _deduplicate_novel_vectors(layers, coords.detach().cpu().float())
    hidden = sum(int(h.shape[1]) for h in layers)
    carried = sum(int((~m).sum()) for m in lay.hidden_is_novel_masks)
    return {
        "depth": int(lay.num_layers),
        "hidden_units": hidden,
        "live_units": sum(int((h.var(dim=0, unbiased=False) > 1e-6).sum()) for h in layers),
        "pass_through_units": carried,
        "novel_maps": int(novel),
        "share": float(novel / max(1, hidden)),
        "share_without_pass_through": float(novel / max(1, hidden - carried)),
    }


def same_parts(a: Genome, b: Genome) -> bool:
    """Equal numbers of nodes and edges, hidden activations, weights, hidden biases and output bias."""
    def parts(g: Genome) -> tuple[Any, ...]:
        hidden = [g.nodes[h] for h in g.hidden_ids()]
        outputs = [(g.nodes[o].activation_id, g.nodes[o].bias) for o in g.output_ids()]
        return (len(g.nodes), sorted(n.activation_id for n in hidden), sorted(n.bias for n in hidden), outputs,
                sorted(c.weight for c in g.enabled_connections()))

    return parts(a) == parts(b)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def stage_units(cfg: dict[str, Any], stage: str) -> list[tuple[str, int]]:
    first, second = stage_seeds(cfg)
    if stage == "twins":
        return [(t, s) for t in (*LLM_TEACHERS, TORUS) for s in first]
    return [(t, s) for t in LLM_TEACHERS for s in second]


def unit_path(cfg: dict[str, Any], stage: str, teacher: str, seed: int) -> Path:
    return output_dir(cfg) / "units" / stage / f"{teacher}__s{seed}.json"


def unit_fingerprint(cfg: dict[str, Any], stage: str, teacher: str, seed: int) -> str:
    settings = {
        "schema": UNIT_SCHEMA,
        "stage": stage,
        "seed": int(seed),
        "teacher": cfg["teachers"][teacher],
        "corpus": None if teacher == TORUS else corpus_fingerprint(cfg, teacher),
        "evolution": evolution_config(cfg, teacher),
        "top_k_elites": int(cfg["evolution"]["top_k_elites"]),
        "max_draws": int(cfg["null_graphs"]["max_draws"]),
        "audit": cfg["audit"] if stage == "twins" else {"layerize_atol": cfg["audit"]["layerize_atol"]},
        "draws_per_kind": None if stage == "twins" else int(cfg["null_graphs"]["draws_per_kind"]),
    }
    return config_hash(settings)


def read_unit(cfg: dict[str, Any], stage: str, teacher: str, seed: int) -> dict[str, Any] | None:
    """The stored unit if it was made under this configuration, else ``None``."""
    path = unit_path(cfg, stage, teacher, seed)
    if not path.exists():
        return None
    unit = json.loads(path.read_text(encoding="utf-8"))
    return unit if unit.get("fingerprint") == unit_fingerprint(cfg, stage, teacher, seed) else None


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _rng(*parts: Any) -> random.Random:
    return random.Random("|".join([EXPERIMENT, *map(str, parts)]))  # string seeds do not depend on the process


def run_twins_unit(cfg: dict[str, Any], teacher: str, seed: int, dataset: TeacherConceptDataset, perms: Any) -> list[dict[str, Any]]:
    """Stage 1: every elite and one rewiring of it, each audited against its own twins with the same audit seed."""
    evaluator = Track1CircuitEvaluator(num_inputs=dataset.num_inputs, num_outputs=1, output_mode="sigmoid", device="cpu")
    scorer = Track1FieldScorer(dataset, device="cpu")
    atol = float(cfg["audit"]["layerize_atol"])
    elites = []
    for e_idx, entry in enumerate(evolve(dataset, evolution_config(cfg, teacher), seed, int(cfg["evolution"]["top_k_elites"]))):
        def _audited(genome: Genome) -> dict[str, Any]:
            audit = phase1._audit_single_elite(
                genome, entry.concept_label, dataset, evaluator, scorer,
                symmetry_perms=perms, audit_cfg=cfg["audit"], seed=int(seed) * 100 + e_idx * 13,
            )
            counts = port_counts(_port(genome, evaluator), dataset.coords)
            if counts["share"] != audit["maps_efe"]["novel_map_fraction"]:
                raise RuntimeError(f"{teacher} seed {seed}: two counts of the novel maps of one network differ")
            return {"genome": genome.to_dict(), "audit": audit, "counts": counts}

        rewired, draw = draw_graph("rewired", entry.genome, _rng("twins", teacher, seed, e_idx), evaluator, scorer,
                                   atol=atol, max_draws=int(cfg["null_graphs"]["max_draws"]))
        elites.append({
            "elite": e_idx,
            "concept_label": entry.concept_label,
            "evolved": _audited(entry.genome),
            "rewired": None if rewired is None else _audited(rewired),
            "draw": draw,
        })
    return elites


def run_nulls_unit(cfg: dict[str, Any], teacher: str, seed: int, dataset: TeacherConceptDataset, perms: Any) -> list[dict[str, Any]]:
    """Stage 2: every elite, rewirings and graphs with redrawn weights, without twins."""
    evaluator = Track1CircuitEvaluator(num_inputs=dataset.num_inputs, num_outputs=1, output_mode="sigmoid", device="cpu")
    scorer = Track1FieldScorer(dataset, device="cpu")
    earlier = read_unit(cfg, "twins", teacher, seed)
    if earlier is not None:  # the same evolution was run in stage 1
        networks = [(e["concept_label"], Genome.from_dict(e["evolved"]["genome"])) for e in earlier["elites"]]
    else:
        found = evolve(dataset, evolution_config(cfg, teacher), seed, int(cfg["evolution"]["top_k_elites"]))
        networks = [(e.concept_label, e.genome) for e in found]
    elites = []
    for e_idx, (label, genome) in enumerate(networks):
        item: dict[str, Any] = {"elite": e_idx, "concept_label": label,
                                "evolved": {"genome": genome.to_dict(), "counts": port_counts(_port(genome, evaluator), dataset.coords)}}
        for kind in ("rewired", "redrawn"):
            rng = _rng("nulls", kind, teacher, seed, e_idx)
            item[kind] = []
            for _ in range(int(cfg["null_graphs"]["draws_per_kind"])):
                g, draw = draw_graph(kind, genome, rng, evaluator, scorer, atol=float(cfg["audit"]["layerize_atol"]),
                                     max_draws=int(cfg["null_graphs"]["max_draws"]))
                item[kind].append({"genome": None if g is None else g.to_dict(), "draw": draw,
                                   "counts": None if g is None else port_counts(_port(g, evaluator), dataset.coords)})
        elites.append(item)
    return elites


def run_stage(cfg: dict[str, Any], stage: str, provenance: dict[str, Any]) -> None:
    runner = run_twins_unit if stage == "twins" else run_nulls_unit
    units = stage_units(cfg, stage)
    todo = [u for u in units if read_unit(cfg, stage, *u) is None]
    print(f"[{stage}] {len(units)} units, {len(units) - len(todo)} reused, {len(todo)} to run", flush=True)
    for teacher in dict.fromkeys(t for t, _ in todo):
        dataset, perms = load_teacher(cfg, teacher)
        for seed in (s for t, s in todo if t == teacher):
            t0 = time.perf_counter()
            elites = runner(cfg, teacher, seed, dataset, perms)
            unit = {
                "fingerprint": unit_fingerprint(cfg, stage, teacher, seed), "stage": stage, "teacher": teacher, "seed": seed,
                "git_commit": provenance["git_commit"], "code_diff_sha256": provenance["code_diff_sha256"],
                "num_threads": torch.get_num_threads(), "wall_time_s": round(time.perf_counter() - t0, 2), "elites": elites,
            }
            _write_text(unit_path(cfg, stage, teacher, seed), json.dumps(unit))
            print(f"  [{stage}] {teacher} seed {seed}: {len(elites)} networks, {unit['wall_time_s']:.1f} s", flush=True)


# ---------------------------------------------------------------------------
# Analysis. Fixed before the run.
# ---------------------------------------------------------------------------


def decide(low: float, high: float) -> str:
    """Decision rule on the 95% interval of D. The refutation comes first, as for every protocol."""
    return "refuted" if high < 0.0 else "supported" if low > 0.0 else "undecided"


def equivalence(low: float, high: float, margin: float) -> str:
    """``"equivalent"`` if the interval lies inside the margin, ``"different"`` if wholly outside it."""
    if -margin < low and high < margin:
        return "equivalent"
    return "different" if low > margin or high < -margin else "undecided"


def verdict_line(name: str, verdict: str, checks: Sequence[dict[str, Any]]) -> str:
    failed = [c["id"] for c in checks if not c["passed"]]
    return f"{name}: {verdict}" + (f" [FAILED CHECKS: {', '.join(failed)}]" if failed else "")


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values))


def one_sample(values: Sequence[float]) -> dict[str, Any]:
    """Mean, SD, 95% t interval and exact two-sided sign-flip test against 0."""
    test = exact_sign_flip_test(values)
    return {"n": test["n"], "mean": test["mean_diff"], "sd": sample_sd(values), "ci95": list(paired_t_interval(values)),
            "p_two_sided": test["p_two_sided"], "positive_seeds": test["positive"]}


def gap_comparison(
    rows: Sequence[dict[str, Any]],
    teachers: Sequence[str],
    seeds: Sequence[int],
    *,
    value: str = "share",
    keep: Callable[[dict[str, Any], str], bool] = lambda row, kind: True,
) -> dict[str, Any]:
    r"""$D = g_{\mathrm{rewired}} - \frac{1}{2} g_{\mathrm{evolved}}$ by seed, $g$ = share in the SGD twin minus ``value`` in the network.

    ``keep(row, kind)`` selects networks. A network without a rewiring leaves both sides. A seed is dropped,
    and listed, if a teacher has no evolved or no rewired network left.
    """
    gaps: dict[tuple[str, int, str], list[float]] = {}
    for row in rows:
        for kind in ("evolved", "rewired"):
            if row["rewired"] is not None and keep(row, kind):
                gaps.setdefault((row["teacher"], row["seed"], kind), []).append(row[kind]["sgd_share"] - row[kind][value])
    kept = [s for s in seeds if all((t, s, k) in gaps for t in teachers for k in ("evolved", "rewired"))]
    out: dict[str, Any] = {"seeds": kept, "seeds_dropped": [s for s in seeds if s not in kept],
                           "networks": sum(len(v) for (t, s, _), v in gaps.items() if t in teachers and s in kept), "by_teacher": {}}
    for t in teachers:
        g = {k: [_mean(gaps[t, s, k]) for s in kept] for k in ("evolved", "rewired")}
        d = [r - GAP_FRACTION * e for e, r in zip(g["evolved"], g["rewired"])]
        out["by_teacher"][t] = {"gap_evolved": g["evolved"], "gap_rewired": g["rewired"], "D": d,
                                "test": one_sample(d) if len(d) > 1 else None}
    blocks = list(out["by_teacher"].values())
    out["D"] = [_mean(ds) for ds in zip(*(b["D"] for b in blocks))]
    out["test"] = one_sample(out["D"]) if len(kept) > 1 else None
    if kept:
        out["mean_gap_evolved"] = _mean([x for b in blocks for x in b["gap_evolved"]])
        out["mean_gap_rewired"] = _mean([x for b in blocks for x in b["gap_rewired"]])
        out["share_of_gap"] = out["mean_gap_rewired"] / out["mean_gap_evolved"] if out["mean_gap_evolved"] else None
    return out


def share_comparison(rows: Sequence[dict[str, Any]], teachers: Sequence[str], seeds: Sequence[int], kind: str) -> dict[str, Any]:
    """Evolved share minus the mean share of the graphs of ``kind``, averaged over networks and then teachers."""
    diffs: dict[tuple[str, int], list[float]] = {}
    for row in rows:
        if row[kind]:
            diffs.setdefault((row["teacher"], row["seed"]), []).append(row["evolved"][0]["share"] - _mean([n["share"] for n in row[kind]]))
    kept = [s for s in seeds if all((t, s) in diffs for t in teachers)]
    d = [_mean([_mean(diffs[t, s]) for t in teachers]) for s in kept]
    return {"seeds_dropped": [s for s in seeds if s not in kept], "difference": d, "n": len(d), "mean": _mean(d) if d else None,
            "sd": sample_sd(d) if d else None, "ci90": list(paired_t_interval(d, confidence=0.90)) if d else None}


COUNT_KEYS = ("share", "share_without_pass_through", "depth", "hidden_units", "live_units", "pass_through_units")


def describe(nets: Sequence[dict[str, Any]]) -> dict[str, float]:
    return {"networks": len(nets), **({k: _mean([n[k] for n in nets]) for k in COUNT_KEYS} if nets else {})}


def _twins_row(teacher: str, seed: int, elite: dict[str, Any]) -> dict[str, Any]:
    def net(node: dict[str, Any]) -> dict[str, Any]:
        return {**node["counts"], "sgd_share": node["audit"]["maps_sgd"]["novel_map_fraction"], "port_ok": node["audit"]["port_parity"]["port_ok"]}

    return {"teacher": teacher, "seed": seed, "elite": elite["elite"], "evolved": net(elite["evolved"]), "draw": elite["draw"],
            "rewired": None if elite["rewired"] is None else {**net(elite["rewired"]), **elite["draw"]},
            "same_parts": elite["rewired"] is None or same_parts(*(Genome.from_dict(elite[k]["genome"]) for k in ("evolved", "rewired")))}


def _nulls_row(teacher: str, seed: int, elite: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"teacher": teacher, "seed": seed, "elite": elite["elite"], "evolved": [elite["evolved"]["counts"]]}
    for kind in ("rewired", "redrawn"):
        row[kind] = [d["counts"] for d in elite[kind] if d["counts"] is not None]
        row[f"{kind}_draws"] = [{**d["draw"], "failed": d["counts"] is None} for d in elite[kind]]
    return row


def _draw_totals(draws: Sequence[dict[str, Any]]) -> dict[str, int]:
    fallback = [d for d in draws if d.get("from_fallback")]
    return {
        "graphs": len(draws),
        "redrawn_flat_output": sum(d["redrawn_flat_output"] for d in draws),
        "redrawn_port_error": sum(d["redrawn_port_error"] for d in draws),
        "given_up": sum(bool(d.get("failed")) for d in draws),
        "from_fallback": len(fallback),
        "fallback_no_swap_possible": sum(not d["swap_possible"] for d in fallback),
        "fallback_same_wiring_by_chance": sum(bool(d["swap_possible"] and d["wiring_kept"]) for d in fallback),
    }


def reproduction_check(cfg: dict[str, Any], rows: Sequence[dict[str, Any]], teacher: str, stored: dict[str, Any]) -> dict[str, Any]:
    """Shares of the evolved networks and of their SGD twins against the stored per-seed values."""
    name = "algo_mod_p17" if teacher == TORUS else cfg["teachers"][teacher]["teacher_name"]
    out: dict[str, Any] = {"seeds": 0, "network_seeds_off": [], "twin_seeds_off": [], "network_shares": []}
    for rec in stored["teachers"][name]["per_seed"]["cascading_efe"]:
        nets = [r["evolved"] for r in rows if r["teacher"] == teacher and r["seed"] == rec["seed"]]
        out["seeds"] += 1
        out["network_shares"].append(_mean([n["share"] for n in nets]))
        for mine, theirs, key in (("share", "efe_novel_frac", "network_seeds_off"), ("sgd_share", "sgd_novel_frac", "twin_seeds_off")):
            if abs(_mean([n[mine] for n in nets]) - rec[theirs]) > SHARE_TOL:
                out[key].append(rec["seed"])
    return out


def run_checks(cfg: dict[str, Any], rows1: list[dict[str, Any]], rows2: list[dict[str, Any]], stored: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The checks that the protocol asks for, in its order, and the reproduction of the torus teacher."""
    checks = []
    repro = {t: reproduction_check(cfg, rows1, t, stored) for t in (*LLM_TEACHERS, TORUS)}
    for ident, key, what in (("1", "network_seeds_off", "evolved networks"), ("1b", "twin_seeds_off", "SGD twins")):
        parts = []
        for t in LLM_TEACHERS:
            mean = f", mean {_mean(repro[t]['network_shares']):.3f} (protocol {STORED_SHARES[t]:.3f})" if ident == "1" else ""
            parts.append(f"{t}: {len(repro[t][key])} of {repro[t]['seeds']} seeds differ {repro[t][key] or ''}".rstrip() + mean)
        checks.append({"id": ident, "name": f"stored per-seed shares of novel maps, {what}", "passed": not any(repro[t][key] for t in LLM_TEACHERS),
                       "detail": "; ".join(parts)})

    stage1 = [r for r in rows1 if r["teacher"] in LLM_TEACHERS]
    draws = {
        "stage 1 rewired": _draw_totals([{**r["draw"], "failed": r["rewired"] is None} for r in stage1]),
        "stage 1 rewired, torus": _draw_totals([{**r["draw"], "failed": r["rewired"] is None} for r in rows1 if r["teacher"] == TORUS]),
        **{f"stage 2 {k}": _draw_totals([d for r in rows2 for d in r[f"{k}_draws"]]) for k in ("rewired", "redrawn")},
    }
    checks.append({"id": "2", "name": "flat outputs redrawn, no graph given up", "passed": not any(d["given_up"] for d in draws.values()),
                   "detail": "; ".join(f"{k}: {d['redrawn_flat_output']} redrawn for SD < 0.04, {d['redrawn_port_error']} for the port, "
                                       f"{d['given_up']} of {d['graphs']} given up" for k, d in draws.items())})
    kinds = {k: [r[k] for r in stage1 if r["rewired"] is not None] for k in ("evolved", "rewired")}
    table = {k: describe(v) for k, v in kinds.items()}
    checks.append({"id": "3", "name": "depth, live and pass-through units reported", "passed": all(kinds.values()),
                   "detail": "; ".join(f"{k}: depth {d['depth']:.2f}, live {d['live_units']:.2f}, pass-through {d['pass_through_units']:.2f} "
                                       f"of {d['hidden_units']:.2f} hidden units" for k, d in table.items() if d["networks"])})
    want = int(cfg["evolution"]["top_k_elites"])
    counts = {(stage, *u): sum((r["teacher"], r["seed"]) == u for r in rows) for stage, rows in (("twins", rows1), ("nulls", rows2)) for u in stage_units(cfg, stage)}
    short = [u for u, n in counts.items() if n != want]
    checks.append({"id": "networks", "name": f"{want} networks per teacher and seed", "passed": not short,
                   "detail": f"{len(short)} of {len(counts)} units differ {short or ''}".rstrip()})
    unequal = [(r["teacher"], r["seed"], r["elite"]) for r in rows1 if not r["same_parts"]]
    checks.append({"id": "held equal", "name": "rewirings have the nodes, edges, activations, weights and biases of their source",
                   "passed": not unequal, "detail": f"{len(unequal)} of {len(rows1)} differ {unequal or ''}".rstrip()})
    return checks, {"reproduction": repro, "draws": draws, "stage1_networks": table}


def _test_text(block: dict[str, Any]) -> str:
    t = block["test"]
    if t is None:
        return f"{len(block.get('seeds', block['D']))} seeds left, no test"
    return f"D = {t['mean']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}], SD {t['sd']:.3f}, p = {t['p_two_sided']:.2g}, n = {t['n']}"


def analyze(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read every unit, print checks and outcome, and write ``analysis.json`` and the report."""
    units: dict[str, list[dict[str, Any]]] = {}
    missing = []
    for stage in STAGES:
        found = {u: read_unit(cfg, stage, *u) for u in stage_units(cfg, stage)}
        missing += [f"{stage}/{t}__s{s}" for (t, s), unit in found.items() if unit is None]
        units[stage] = [u for u in found.values() if u is not None]
    if missing:
        raise SystemExit(f"no analysis: {len(missing)} units missing or made under another configuration, for example {missing[:3]}")
    rows1 = [_twins_row(u["teacher"], u["seed"], e) for u in units["twins"] for e in u["elites"]]
    rows2 = [_nulls_row(u["teacher"], u["seed"], e) for u in units["nulls"] for e in u["elites"]]
    stored = json.loads((stored_dir(cfg) / "summary.json").read_text(encoding="utf-8"))
    seeds1, seeds2 = stage_seeds(cfg)
    checks, described = run_checks(cfg, rows1, rows2, stored)
    versions = sorted({f"{str(u['git_commit'])[:8]}/{str(u['code_diff_sha256'])[:8]}/{u['num_threads']} threads" for us in units.values() for u in us})

    primary = gap_comparison(rows1, LLM_TEACHERS, seeds1)
    if primary["test"] is None:
        raise SystemExit("no analysis: fewer than two seeds have a rewired network for both teachers")
    primary["verdict"] = decide(*primary["test"]["ci95"])
    primary["holm_p"] = holm_adjust({t: b["test"]["p_two_sided"] for t, b in primary["by_teacher"].items()})
    sensitivity = {
        "twins that meet the fit rule only": gap_comparison(rows1, LLM_TEACHERS, seeds1, keep=lambda r, k: r[k]["port_ok"]),
        PAIRWISE_ADMISSION: gap_comparison(
            rows1, LLM_TEACHERS, seeds1, keep=lambda r, k: r["evolved"]["port_ok"] and r["rewired"]["port_ok"]),
        "without the pass-through units": gap_comparison(rows1, LLM_TEACHERS, seeds1, value="share_without_pass_through"),
        "without graphs from the edge-swap fallback": gap_comparison(rows1, LLM_TEACHERS, seeds1, keep=lambda r, k: not r["rewired"]["from_fallback"]),
        "without fallback graphs that kept their wiring": gap_comparison(
            rows1, LLM_TEACHERS, seeds1, keep=lambda r, k: not (r["rewired"]["from_fallback"] and r["rewired"]["wiring_kept"])),
    }
    torus = gap_comparison(rows1, (TORUS,), seeds1)
    stage2 = {k: share_comparison(rows2, LLM_TEACHERS, seeds2, k) for k in ("rewired", "redrawn")}
    stage2["rewired"]["verdict"] = equivalence(*(stage2["rewired"]["ci90"] or (-math.inf, math.inf)), EQUIVALENCE_MARGIN)
    networks2 = {k: describe([n for r in rows2 for n in r[k]]) for k in ("evolved", "rewired", "redrawn")}

    lines = ["# Rewired random graphs in Track 1 (protocol 4)", "", "## Checks", ""]
    lines += [f"- {'PASS' if c['passed'] else 'FAIL'} ({c['id']}) {c['name']}. {c['detail']}" for c in checks]
    lines += [f"- Fallback, {k}: {d['from_fallback']} of {d['graphs']} graphs from edge swaps, {d['fallback_no_swap_possible']} kept their wiring "
              f"because no swap is possible, {d['fallback_same_wiring_by_chance']} returned to it by chance" for k, d in described["draws"].items() if k != "stage 2 redrawn"]
    lines += [f"- Code versions of the units: {', '.join(versions)}", "", "## Stage 1", ""]
    share = primary["share_of_gap"]
    lines += [
        verdict_line("Primary outcome", primary["verdict"], checks), "",
        f"- Rule: {_test_text(primary)}. Refuted below 0, supported above 0.",
        f"- Gap {primary['mean_gap_evolved']:.3f} evolved, {primary['mean_gap_rewired']:.3f} rewired"
        + (f"; the rewired graphs show {100 * share:.0f}% of the gap." if share is not None else "."),
        f"- Seeds dropped: {primary['seeds_dropped'] or 'none'}",
    ]
    lines += [f"- Second family, {t}: {_test_text(b)}, Holm p = {primary['holm_p'][t]:.2g}" for t, b in primary["by_teacher"].items()]
    lines += [f"- Sensitivity, {name}: {_test_text(s)}"
              + (f", gap {s['mean_gap_evolved']:.3f} evolved and {s['mean_gap_rewired']:.3f} rewired" if s["seeds"] else "")
              + f", {s['networks']} networks, seeds dropped {s['seeds_dropped'] or 'none'}" for name, s in sensitivity.items()]
    if torus["seeds"]:
        rep = described["reproduction"][TORUS]
        lines.append(f"- Torus teacher, described and not tested: gap {torus['mean_gap_evolved']:.3f} evolved, {torus['mean_gap_rewired']:.3f} rewired; "
                     f"{len(rep['network_seeds_off'])} of {rep['seeds']} stored seeds differ")
    lines += ["", "## Stage 2", "", verdict_line(f"Evolved against rewired share, margin {EQUIVALENCE_MARGIN:.2f}", stage2["rewired"]["verdict"], checks), ""]
    for kind, s in stage2.items():
        if s["n"]:
            lines.append(f"- Evolved minus {kind}: {s['mean']:+.3f}, 90% interval [{s['ci90'][0]:+.3f}, {s['ci90'][1]:+.3f}], SD {s['sd']:.3f}, n = {s['n']}"
                         + ("" if kind == "rewired" else " (described; the wiring fixes the pass-through units)"))
    lines += ["", "| networks | n | " + " | ".join(k.replace("_", " ") for k in COUNT_KEYS) + " |", "|---" * (len(COUNT_KEYS) + 2) + "|"]
    for stage, table in (("stage 1", described["stage1_networks"]), ("stage 2", networks2)):
        lines += [f"| {stage}, {k} | {d['networks']} | " + " | ".join(f"{d[c]:.3f}" for c in COUNT_KEYS) + " |" for k, d in table.items() if d["networks"]]

    result = {"experiment": EXPERIMENT, "checks": checks, "described": described, "code_versions": versions, "primary": primary,
              "sensitivity": sensitivity, "torus": torus, "stage2": stage2, "stage2_networks": networks2, "stage1_rows": rows1}
    _write_text(output_dir(cfg) / "analysis.json", json.dumps(result, indent=2))
    _write_text(output_dir(cfg) / REPORT_NAME, "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {_rel(output_dir(cfg) / 'analysis.json')} and {_rel(output_dir(cfg) / REPORT_NAME)}")
    return result


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def print_plan(cfg: dict[str, Any], stages: Sequence[str], num_threads: int, corpus: dict[str, str]) -> None:
    first, second = stage_seeds(cfg)
    per_kind = int(cfg["null_graphs"]["draws_per_kind"])
    k = int(cfg["evolution"]["top_k_elites"])
    print(f"Dry run of {EXPERIMENT}: no model is loaded and nothing is written.")
    print(f"  output folder   {_rel(output_dir(cfg))}")
    print(f"  stored run      {_rel(stored_dir(cfg))} (read only)")
    print(f"  threads         {num_threads}")
    for t, state in corpus.items():
        print(f"  corpus file     {t}: {'present' if state == 'present' else 'will be copied from the stored run'}, fingerprint {corpus_fingerprint(cfg, t)}")
    hours = 0.0
    if "twins" in stages:
        n = len(stage_units(cfg, "twins"))
        seconds = sum(len(first) * (SECONDS[t][0] + 2 * k * SECONDS[t][1]) for t in (*LLM_TEACHERS, TORUS))
        hours += seconds / 3600
        print(f"  stage twins     {n} units = {len(first)} seeds x {{{', '.join((*LLM_TEACHERS, TORUS))}}}; per unit {k} evolved networks and one "
              f"rewiring of each: {2 * k * n} audited networks, {4 * k * n} twins; about {seconds / 3600:.2f} h")
        print(f"    seeds         {first}")
    if "nulls" in stages:
        n = len(stage_units(cfg, "nulls"))
        seconds = sum((len(second) - len(first)) * SECONDS[t][0] + len(second) * 2 * k * per_kind * SECONDS_PER_DRAW for t in LLM_TEACHERS)
        hours += seconds / 3600
        print(f"  stage nulls     {n} units = {len(second)} seeds x {{{', '.join(LLM_TEACHERS)}}}; per network {per_kind} rewirings and {per_kind} graphs "
              f"with redrawn weights: {2 * per_kind * k * n} graphs, no twins; about {seconds / 3600:.2f} h")
        print(f"    seeds         those of stage twins and {second[len(first)]} to {second[-1]}")
    for stage in stages:
        units = stage_units(cfg, stage)
        done = sum(read_unit(cfg, stage, *u) is not None for u in units)
        on_disk = sum(unit_path(cfg, stage, *u).exists() for u in units)
        print(f"  on disk         {stage}: {done} of {len(units)} units reusable, {on_disk - done} of another configuration")
    print(f"  estimate        {hours:.1f} h, from the times of the stored runs")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rewired random graphs against evolved networks in Track 1 (protocol 4).")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--stage", choices=["all", *STAGES, "analyze"], default="all")
    parser.add_argument("--num-threads", type=int, default=6)
    parser.add_argument("--resume", action="store_true", help="Reuse units whose configuration fingerprint matches and run the rest.")
    parser.add_argument("--dry-run", action="store_true", help="Check configuration, inputs, folder and units, print the plan and stop.")
    args = parser.parse_args(argv)
    if not 1 <= args.num_threads <= MAX_THREADS:
        parser.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already fixed in this process

    cfg = load_config(args.config)
    stages = [s for s in STAGES if args.stage in ("all", s)]
    corpus, problems = corpus_status(cfg)
    problems = config_problems(cfg) + problems
    folder = folder_problem(cfg)
    if folder:
        problems.append(folder)
    elif not args.resume:
        found = [s for s in stages if any(unit_path(cfg, s, *u).exists() for u in stage_units(cfg, s))]
        if found:
            problems.append(f"units of stage {' and '.join(found)} exist; pass --resume to continue")
    if args.dry_run:
        print_plan(cfg, stages, args.num_threads, corpus)
        print("  checks          " + ("all passed" if not problems else "FAILED: " + "; ".join(problems)))
    if problems:
        raise SystemExit("; ".join(problems))
    if args.dry_run:
        return
    if stages:
        provenance = build_provenance(cfg, repo_root=REPO_ROOT)
        output_dir(cfg).mkdir(parents=True, exist_ok=True)
        write_provenance(output_dir(cfg), provenance)
        copy_corpus_files(cfg)
        for stage in stages:
            run_stage(cfg, stage, provenance)
    if args.stage in ("all", "analyze"):
        analyze(cfg)


if __name__ == "__main__":
    main()

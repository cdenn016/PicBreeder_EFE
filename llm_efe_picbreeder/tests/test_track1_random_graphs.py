"""Tests for ``scripts/run_track1_random_graphs.py`` (protocol 4 of docs/hypotheses_2026-12-21_protocols.md).

Hand-built genomes, synthetic concept fields and made-up shares only. No language model, SAE or stored
corpus file is loaded, and no value of the experiment is computed.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.stats import paired_t_interval
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.diagnostics.ufr_suite import analyze_hidden_maps_and_pca
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    Track1CircuitEvaluator,
    Track1EvolutionConfig,
    Track1FieldScorer,
    make_synthetic_teacher_dataset,
)

torch.set_num_threads(4)
PKG_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PKG_ROOT / "configs" / "track1_random_graphs.yaml"
A, B, TORUS = "primary_gemma3_1b", "crosscheck_gemma2_2b", "algo_companion"
TANH, IDENTITY = 3, 6


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_run_track1_random_graphs", PKG_ROOT / "scripts" / "run_track1_random_graphs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load_script()


def _genome(hidden: dict[int, tuple[int, float]], edges: list[tuple[int, int, float]], out_bias: float = 0.0) -> Genome:
    """Six inputs (0 to 5), output 6 and the hidden nodes ``id -> (activation, bias)``."""
    nodes = {i: NodeGene(id=i, kind=NodeKind.INPUT, activation_id=IDENTITY) for i in range(6)}
    nodes[6] = NodeGene(id=6, kind=NodeKind.OUTPUT, activation_id=IDENTITY, bias=out_bias)
    for h, (act, bias) in hidden.items():
        nodes[h] = NodeGene(id=h, kind=NodeKind.HIDDEN, activation_id=act, bias=bias)
    conns = {k: ConnGene(in_id=u, out_id=v, weight=w, enabled=True, innovation_id=k) for k, (u, v, w) in enumerate(edges)}
    return Genome(genome_id=0, nodes=nodes, connections=conns)


def _skip_genome() -> Genome:
    # 0 -> 7 -> 8 -> 6 and 7 -> 6 and 1 -> 6: depth 3; slots are layer 1 {7, 1}, layer 2 {8, 7, 1}
    return _genome({7: (TANH, 0.2), 8: (0, -0.1)}, [(0, 7, 1.5), (7, 8, 2.0), (8, 6, 1.0), (7, 6, 0.7), (1, 6, 0.5)], out_bias=0.3)


@pytest.fixture(scope="module")
def dataset() -> Any:
    return make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3)


def test_counts_of_the_layered_port_match_the_hand_count_and_the_audit(dataset: Any) -> None:
    lay = LayerizedDAG(_skip_genome(), num_inputs=6, num_outputs=1)
    counts = mod.port_counts(lay, dataset.coords)
    # Two nodes; input 1 is carried through two layers and node 7 through one.
    assert (counts["depth"], counts["hidden_units"], counts["pass_through_units"]) == (3, 5, 3)
    assert counts["live_units"] == 5
    assert counts["novel_maps"] == 2 and counts["share"] == pytest.approx(2 / 5)
    assert counts["share_without_pass_through"] == pytest.approx(1.0)
    audit = analyze_hidden_maps_and_pca(lay, dataset.coords)
    assert counts["share"] == audit.novel_map_fraction and counts["live_units"] == audit.num_active_hidden_neurons


def test_redrawn_weights_keep_wiring_and_activations_and_use_the_root_mean_squares() -> None:
    source = _skip_genome()
    draws = [mod.redraw_weights(source, random.Random(s), genome_id=s) for s in range(400)]
    for g in draws[:5]:
        assert [(c.in_id, c.out_id) for c in g.enabled_connections()] == [(c.in_id, c.out_id) for c in source.enabled_connections()]
        assert {n: x.activation_id for n, x in g.nodes.items()} == {n: x.activation_id for n, x in source.nodes.items()}
        assert all(g.nodes[i].bias == 0.0 for i in range(6))
    w = np.array([[c.weight for c in g.enabled_connections()] for g in draws])
    b = np.array([[g.nodes[n].bias for n in (6, 7, 8)] for g in draws])
    assert np.sqrt(np.mean(w**2)) == pytest.approx(np.sqrt((1.5**2 + 2**2 + 1 + 0.7**2 + 0.5**2) / 5), rel=0.06)
    assert np.sqrt(np.mean(b**2)) == pytest.approx(np.sqrt((0.2**2 + 0.1**2 + 0.3**2) / 3), rel=0.06)
    assert abs(w.mean()) < 0.1 and source.to_dict() == _skip_genome().to_dict()


def test_flat_outputs_are_redrawn_and_counted_by_the_rule_of_the_search(dataset: Any) -> None:
    scorer = Track1FieldScorer(dataset)
    evaluator = Track1CircuitEvaluator(num_inputs=6, num_outputs=1)
    assert scorer.min_field_std == 0.04  # the value of the protocol is the scorer's own floor
    # The output varies only if the single large weight lands on an edge from an input that varies.
    source = _genome({7: (IDENTITY, 0.0)}, [(0, 7, 1e-3), (1, 7, 1e-3), (7, 6, 1.0), (5, 6, 3.0)])
    records = []
    for seed in range(12):
        g, rec = mod.draw_graph("rewired", source, random.Random(seed), evaluator, scorer, atol=1e-5, max_draws=200)
        assert g is not None
        field = evaluator.evaluate_batch([g], dataset.coords)[0, :, 0]
        assert min(float(field[i].std(unbiased=False)) for i in dataset.split_indices) >= 0.04
        records.append(rec)
    assert sum(r["redrawn_flat_output"] for r in records) > 0
    dead = _genome({7: (IDENTITY, 0.0)}, [(0, 7, 1e-6), (1, 7, 1e-6), (7, 6, 1e-6), (5, 6, 1e-6)])
    g, rec = mod.draw_graph("rewired", dead, random.Random(0), evaluator, scorer, atol=1e-5, max_draws=7)
    assert g is None and rec["redrawn_flat_output"] == 7


def test_evolution_ignores_the_global_random_state(dataset: Any) -> None:
    cfg = _tiny_evolution()
    found = []
    for state in (0, 12345):
        random.seed(state)
        np.random.seed(state)
        torch.manual_seed(state)
        found.append([(e.concept_label, e.genome.to_dict()) for e in mod.evolve(dataset, cfg, seed=5, top_k=2)])
    assert found[0] == found[1] and len(found[0]) == 2


def _tiny_evolution() -> Track1EvolutionConfig:
    return Track1EvolutionConfig(total_eval_budget=120, pop_size=8, num_parents=4, rff_dim=16, max_bursts=1, min_burst_gen=2,
                                 burst_cooldown=2, burst_generations=2, burst_pop_size=8, burst_num_parents=3)


def test_both_networks_are_audited_with_the_seed_of_the_stored_run(dataset: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, str]] = []

    def fake_audit(genome: Genome, label: str, data: Any, evaluator: Any, scorer: Any, *, symmetry_perms: Any, audit_cfg: Any, seed: int) -> dict[str, Any]:
        calls.append((seed, label))
        lay = LayerizedDAG(genome, num_inputs=6, num_outputs=1)
        return {"maps_efe": analyze_hidden_maps_and_pca(lay, data.coords).to_dict()}

    monkeypatch.setattr(mod.phase1, "_audit_single_elite", fake_audit)
    monkeypatch.setattr(mod, "evolution_config", lambda c, t: _tiny_evolution())
    elites = mod.run_twins_unit(mod.load_config(CONFIG), A, 7, dataset, None)
    assert [s for s, _ in calls] == [700, 700, 713, 713]  # evolved and rewired, elite 0 and elite 1
    assert calls[0][1] == calls[1][1] == elites[0]["concept_label"]


def test_fallback_graphs_are_counted_and_left_out_as_pairs() -> None:
    # Node 8 has no connection, so that the path cover needs three connections and finds two.
    source = _genome({7: (TANH, 0.2), 8: (0, -0.1)}, [(0, 7, 1.5), (7, 6, 2.0)], out_bias=0.3)
    data = make_synthetic_teacher_dataset(n_points=64, m_concepts=6, d_epi=8, seed=3)
    g, rec = mod.draw_graph("rewired", source, random.Random(0), Track1CircuitEvaluator(num_inputs=6, num_outputs=1),
                            Track1FieldScorer(data), atol=1e-5, max_draws=100)
    assert g is not None and rec["from_fallback"] and rec["swap_possible"] is False and mod.same_parts(source, g)
    base = {"redrawn_flat_output": 1, "redrawn_port_error": 0, "from_fallback": False, "swap_possible": None, "wiring_kept": False}
    swapped = {**base, "from_fallback": True, "swap_possible": True}
    totals = mod._draw_totals([base, rec, swapped, {**swapped, "wiring_kept": True}, {**base, "failed": True}])
    assert (totals["graphs"], totals["from_fallback"], totals["fallback_no_swap_possible"], totals["fallback_same_wiring_by_chance"], totals["given_up"]) == (5, 3, 1, 1, 1)
    rows = [_row(t, s, e, _net(0.1, 0.9), _net(0.1, 0.9)) for t in (A, B) for s in (1, 2) for e in (0, 1)]
    rows[0]["rewired"].update(from_fallback=True, share=0.9)
    rows[0]["evolved"]["share"] = 0.5
    out = mod.gap_comparison(rows, (A, B), [1, 2], keep=lambda row, kind: not row["rewired"]["from_fallback"])
    assert out["D"] == pytest.approx([0.4, 0.4]) and out["networks"] == 14


# --- configuration, corpus files, output folder -------------------------------------------------


STORED = mod.stored_dir(mod.load_config(CONFIG))
needs_stored_run = pytest.mark.skipif(not (STORED / "summary.json").exists(), reason="stored ten-seed run not here")
needs_stored_cache = pytest.mark.skipif(
    not all((STORED / "cache" / f"{t}_corpus_dataset.meta.json").exists() for t in (A, B)), reason="stored corpus files not here")


@needs_stored_run
def test_configuration_equals_the_stored_run_outside_the_seeds() -> None:
    cfg = mod.load_config(CONFIG)
    assert mod.config_problems(cfg) == []
    stage1, stage2 = mod.stage_seeds(cfg)
    assert len(stage1) == 20 and len(stage2) == 100 and stage2[:20] == stage1 and stage2[20:] == list(range(20001, 20081))
    evo = mod.evolution_config(cfg, A)
    assert (evo.total_eval_budget, evo.burst_lambda_prag, evo.max_conns) == (12480, 3.0, 48)
    assert mod.evolution_config(cfg, TORUS).total_eval_budget == 7200
    changed = json.loads(json.dumps(cfg))
    changed["evolution"]["pop_size"] = 47
    changed["experiment"]["seeds"][0] = 43
    changed["null_graphs"]["draws_per_kind"] = 5
    problems = " ".join(mod.config_problems(changed))
    assert "evolution.pop_size" in problems and "42" in problems and "20 graphs of each kind" in problems


@needs_stored_cache
def test_corpus_fingerprint_is_the_one_the_stored_files_carry() -> None:
    cfg = mod.load_config(CONFIG)
    for teacher in (A, B):
        meta = json.loads((mod.stored_dir(cfg) / "cache" / f"{teacher}_corpus_dataset.meta.json").read_text(encoding="utf-8"))
        assert meta["cache_fingerprint"] == mod.corpus_fingerprint(cfg, teacher)


def _corpus_cfg(tmp_path: Path) -> dict[str, Any]:
    cfg = mod.load_config(CONFIG)
    cfg["experiment"]["output_dir"] = str(tmp_path / "new")
    cfg["experiment"]["stored_run_dir"] = str(tmp_path / "stored")
    return cfg


def test_corpus_files_are_copied_once_and_only_into_the_new_folder(tmp_path: Path) -> None:
    cfg = _corpus_cfg(tmp_path)
    states, problems = mod.corpus_status(cfg)
    assert len(problems) == 2 and "neither" in problems[0]  # missing in both places: refused, never extracted
    cache = tmp_path / "stored" / "cache"
    cache.mkdir(parents=True)
    for t in (A, B):
        (cache / f"{t}_corpus_dataset.pt").write_bytes(b"tensor " + t.encode())
        (cache / f"{t}_corpus_dataset.meta.json").write_text(json.dumps({"cache_fingerprint": mod.corpus_fingerprint(cfg, t)}))
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    states, problems = mod.corpus_status(cfg)
    assert problems == [] and states == {A: "copy", B: "copy"} and not (tmp_path / "new").exists()
    mod.copy_corpus_files(cfg)
    assert mod.corpus_status(cfg) == ({A: "present", B: "present"}, [])
    assert {p.name: p.read_bytes() for p in (tmp_path / "new" / "cache").iterdir()} == before
    # A file of the new folder is never written back, and another configuration is noticed.
    (tmp_path / "new" / "cache" / f"{A}_corpus_dataset.pt").write_bytes(b"other")
    mod.copy_corpus_files(cfg)
    assert {p.name: p.read_bytes() for p in cache.iterdir()} == before
    cfg["corpus"]["n_docs"] = 7
    assert len(mod.corpus_status(cfg)[1]) == 2


def test_output_folder_guard(tmp_path: Path) -> None:
    cfg = _corpus_cfg(tmp_path)
    out = tmp_path / "new"
    assert mod.folder_problem(cfg) is None
    (out / "cache").mkdir(parents=True)
    assert mod.folder_problem(cfg) is None  # the corpus files may be copied by hand first
    (out / "summary.json").write_text("{}")
    assert "something else" in mod.folder_problem(cfg)
    (out / "provenance.json").write_text(json.dumps({"config": {"experiment": {"name": "phase1_track1_ufr_showdown"}}}))
    assert "something else" in mod.folder_problem(cfg)
    (out / "provenance.json").write_text(json.dumps({"config": {"experiment": {"name": "track1_random_graphs"}}}))
    assert mod.folder_problem(cfg) is None
    cfg["experiment"]["output_dir"] = cfg["experiment"]["stored_run_dir"]
    assert "stored run" in mod.folder_problem(cfg)
    real = mod.load_config(CONFIG)
    real["experiment"]["output_dir"] = "llm_efe_picbreeder/outputs/paper2/phase1_track1"
    if mod.output_dir(real).exists():
        assert "something else" in mod.folder_problem(real)


def test_more_than_eight_threads_are_refused() -> None:
    with pytest.raises(SystemExit):
        mod.main(["--config", str(CONFIG), "--num-threads", "9", "--dry-run"])


# --- analysis on made-up shares -------------------------------------------------------------------


def _net(share: float, sgd: float, **extra: Any) -> dict[str, Any]:
    return {"share": share, "sgd_share": sgd, "share_without_pass_through": 2 * share, "port_ok": True, "depth": 4, "hidden_units": 10,
            "live_units": 9, "pass_through_units": 5, "from_fallback": False, "swap_possible": None, "wiring_kept": False, **extra}


def _row(teacher: str, seed: int, elite: int, evolved: dict[str, Any], rewired: dict[str, Any] | None) -> dict[str, Any]:
    return {"teacher": teacher, "seed": seed, "elite": elite, "evolved": evolved, "rewired": rewired}


def test_primary_outcome_on_hand_values() -> None:
    rows = []
    for seed in (1, 2):
        # teacher A: evolved gaps 0.6 and 0.8 (mean 0.7), rewired gaps 0.5 and 0.7 (mean 0.6): D = 0.25
        rows += [_row(A, seed, 0, _net(0.2, 0.8), _net(0.3, 0.8)), _row(A, seed, 1, _net(0.1, 0.9), _net(0.2, 0.9))]
        # teacher B: evolved gap 0.8, rewired gap 0.4 at seed 1 and 0.6 at seed 2: D = 0 and 0.2
        g = 0.4 if seed == 1 else 0.6
        rows += [_row(B, seed, e, _net(0.1, 0.9), _net(0.9 - g, 0.9)) for e in (0, 1)]
    out = mod.gap_comparison(rows, (A, B), [1, 2])
    assert out["by_teacher"][A]["D"] == pytest.approx([0.25, 0.25]) and out["by_teacher"][B]["D"] == pytest.approx([0.0, 0.2])
    assert out["D"] == pytest.approx([0.125, 0.225])
    assert out["test"]["mean"] == pytest.approx(0.175) and out["test"]["p_two_sided"] == pytest.approx(0.5)
    half = 12.7062047 * 0.05  # t(0.975, 1 df) times SD / sqrt(2)
    assert out["test"]["ci95"] == pytest.approx([0.175 - half, 0.175 + half])
    assert out["share_of_gap"] == pytest.approx(((0.6 + 0.5) / 2) / ((0.7 + 0.8) / 2))
    # without the pass-through units the network's own share doubles and the twin's stays
    alt = mod.gap_comparison(rows, (A, B), [1, 2], value="share_without_pass_through")
    assert alt["by_teacher"][B]["D"][0] == pytest.approx((0.9 - 1.0) - 0.5 * (0.9 - 0.2))


def test_a_filter_drops_networks_and_lists_the_seeds_it_empties() -> None:
    rows = [_row(t, s, e, _net(0.1, 0.9), _net(0.1, 0.9)) for t in (A, B) for s in (1, 2, 3) for e in (0, 1)]
    rows[0]["evolved"].update(port_ok=False, share=0.9)  # A, seed 1, elite 0: the other elite remains
    for r in rows[2:4]:  # A, seed 2: no rewired network with a fitting twin
        r["rewired"]["port_ok"] = False
    out = mod.gap_comparison(rows, (A, B), [1, 2, 3], keep=lambda row, kind: row[kind]["port_ok"])
    assert out["seeds"] == [1, 3] and out["seeds_dropped"] == [2]
    assert out["D"] == pytest.approx([0.4, 0.4])
    rows[5]["rewired"] = None  # a network without a rewiring leaves both sides
    assert mod.gap_comparison(rows, (A, B), [1, 2, 3])["D"][2] == pytest.approx(0.4)


def test_decision_rule_and_verdict_line() -> None:
    assert mod.decide(0.01, 0.2) == "supported"
    assert mod.decide(-0.2, -0.01) == "refuted"
    assert mod.decide(-0.01, 0.2) == "undecided" and mod.decide(0.0, 0.2) == "undecided"
    assert mod.equivalence(-0.09, 0.09, 0.10) == "equivalent"
    assert mod.equivalence(-0.3, -0.11, 0.10) == "different"
    assert mod.equivalence(-0.11, 0.05, 0.10) == "undecided"
    checks = [{"id": "1", "passed": True}, {"id": "2", "passed": False}]
    line = mod.verdict_line("Primary outcome", "supported", checks)
    assert "supported" in line and "FAILED CHECKS: 2" in line and "\n" not in line
    assert "FAILED" not in mod.verdict_line("Primary outcome", "supported", checks[:1])


def test_power_of_the_rule_on_known_effects_and_on_the_null() -> None:
    rng = np.random.default_rng(0)

    def rate(mean: float, sd: float, n: int, confidence: float, verdict: Any) -> dict[str, float]:
        got = [verdict(*paired_t_interval(rng.normal(mean, sd, n), confidence=confidence)) for _ in range(1500)]
        return {v: got.count(v) / len(got) for v in set(got)}

    null = rate(0.0, 0.125, 20, 0.95, mod.decide)  # exactly half the gap
    assert null["supported"] == pytest.approx(0.025, abs=0.015) and null["refuted"] == pytest.approx(0.025, abs=0.015)
    assert rate(0.073, 0.125, 20, 0.95, mod.decide)["supported"] == pytest.approx(0.70, abs=0.06)  # 60% of the gap
    assert rate(-0.146, 0.125, 20, 0.95, mod.decide)["refuted"] > 0.98  # 30% of the gap
    margin = lambda lo, hi: mod.equivalence(lo, hi, 0.10)
    assert rate(0.0, 0.2, 100, 0.90, margin)["equivalent"] > 0.98
    assert rate(-0.06, 0.2, 100, 0.90, margin)["equivalent"] == pytest.approx(0.64, abs=0.06)


def test_exact_test_reaches_the_floor_of_the_protocol_at_twenty_seeds() -> None:
    test = mod.one_sample([0.3 + 0.001 * i for i in range(20)])
    assert test["n"] == 20 and test["p_two_sided"] == pytest.approx(2 / 2**20)


def test_stage_two_averages_draws_then_networks_then_teachers() -> None:
    def row(t: str, s: int, evolved: float, rewired: list[float], redrawn: list[float]) -> dict[str, Any]:
        return {"teacher": t, "seed": s, "elite": 0, "evolved": [_net(evolved, 0.0)], "rewired": [_net(x, 0.0) for x in rewired],
                "redrawn": [_net(x, 0.0) for x in redrawn]}

    rows = [row(A, 1, 0.4, [0.2, 0.4], [0.4, 0.4]), row(B, 1, 0.2, [0.3, 0.3], [0.1, 0.1]),
            row(A, 2, 0.3, [0.3, 0.3], [0.3, 0.3]), row(B, 2, 0.3, [0.3, 0.3], [0.3, 0.3])]
    out = mod.share_comparison(rows, (A, B), [1, 2], "rewired")
    assert out["difference"] == pytest.approx([0.0, 0.0])
    assert mod.share_comparison(rows, (A, B), [1, 2], "redrawn")["difference"] == pytest.approx([0.05, 0.0])


# --- the whole script on a synthetic teacher ------------------------------------------------------


@pytest.fixture()
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: Any) -> Path:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["experiment"].update(seeds=[1, 2], stage2_seeds=[3], output_dir=str(tmp_path / "new"), stored_run_dir=str(tmp_path / "stored"))
    cfg["audit"].update(twin_steps=4, twin_polish_steps=2, twin_max_restarts=1, sweep_num_sweeps=2, sweep_num_steps=5, forgetting_steps=2)
    cfg["null_graphs"].update(draws_per_kind=2)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(mod, "load_teacher", lambda c, t: (dataset, None))
    monkeypatch.setattr(mod, "evolution_config", lambda c, t: _tiny_evolution())
    monkeypatch.setattr(mod, "config_problems", lambda c: [])
    monkeypatch.setattr(mod, "corpus_status", lambda c: ({}, []))
    monkeypatch.setattr(mod, "copy_corpus_files", lambda c: None)
    return path


def _fake_stored(tmp_path: Path, cfg: dict[str, Any], offset: float = 0.0) -> None:
    """A stored summary that repeats the shares of the unit files, shifted by ``offset`` at one seed."""
    teachers: dict[str, Any] = {}
    for t in (A, B, TORUS):
        recs = []
        for s in (1, 2):
            unit = json.loads(mod.unit_path(cfg, "twins", t, s).read_text(encoding="utf-8"))
            maps = [e["evolved"]["audit"] for e in unit["elites"]]
            recs.append({"seed": s, "efe_novel_frac": np.mean([m["maps_efe"]["novel_map_fraction"] for m in maps]) + offset * (s == 2),
                         "sgd_novel_frac": np.mean([m["maps_sgd"]["novel_map_fraction"] for m in maps])})
        teachers[cfg["teachers"][t]["teacher_name"] if t != TORUS else "algo_mod_p17"] = {"per_seed": {"cascading_efe": recs}}
    (tmp_path / "stored").mkdir(exist_ok=True)
    (tmp_path / "stored" / "summary.json").write_text(json.dumps({"seeds": [1, 2], "teachers": teachers}), encoding="utf-8")


def test_run_resume_and_analysis_on_a_synthetic_teacher(tiny: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--config", str(tiny), "--num-threads", "4"]
    mod.main([*args, "--dry-run"])
    assert not (tmp_path / "new").exists() and "dry run" in capsys.readouterr().out.lower()
    with pytest.raises(SystemExit, match="missing"):  # no outcome from an incomplete run
        mod.main([*args, "--stage", "analyze"])
    mod.main([*args, "--stage", "twins"])
    assert "share" not in capsys.readouterr().out  # progress lines do not show the outcome
    cfg = mod.load_config(tiny)
    units = sorted((tmp_path / "new" / "units" / "twins").glob("*.json"))
    assert len(units) == 6 and not list((tmp_path / "new").rglob("*.tmp"))
    unit = json.loads(units[0].read_text(encoding="utf-8"))
    for elite in unit["elites"]:
        evolved, rewired = (Genome.from_dict(elite[k]["genome"]) for k in ("evolved", "rewired"))
        assert mod.same_parts(evolved, rewired)
        assert elite["rewired"]["audit"]["adaptation_sweep"] is None

    with pytest.raises(SystemExit, match="--resume"):
        mod.main([*args, "--stage", "twins"])
    # one unit is lost and one belongs to another configuration: both are run again, the other four are reused
    units[0].unlink()
    broken = json.loads(units[1].read_text(encoding="utf-8"))
    broken["fingerprint"] = "other"
    units[1].write_text(json.dumps(broken), encoding="utf-8")
    stamps = {p: p.stat().st_mtime_ns for p in units[2:]}
    mod.main([*args, "--stage", "twins", "--resume"])
    assert stamps == {p: p.stat().st_mtime_ns for p in units[2:]} and units[0].exists()
    assert json.loads(units[1].read_text(encoding="utf-8"))["fingerprint"] == unit_fingerprint(cfg, units[1])
    again = json.loads(units[0].read_text(encoding="utf-8"))
    assert [e["rewired"]["genome"] for e in again["elites"]] == [e["rewired"]["genome"] for e in unit["elites"]]

    mod.main([*args, "--stage", "nulls"])
    unit2 = json.loads(mod.unit_path(cfg, "nulls", A, 1).read_text(encoding="utf-8"))
    first = json.loads(mod.unit_path(cfg, "twins", A, 1).read_text(encoding="utf-8"))
    assert unit2["elites"][0]["evolved"]["genome"] == first["elites"][0]["evolved"]["genome"]
    assert len(unit2["elites"][0]["rewired"]) == len(unit2["elites"][0]["redrawn"]) == 2
    assert unit2["elites"][0]["rewired"][0]["genome"] != unit2["elites"][0]["rewired"][1]["genome"]

    _fake_stored(tmp_path, cfg)
    capsys.readouterr()
    mod.main([*args, "--stage", "analyze"])
    text = capsys.readouterr().out
    assert text.index("PASS") < text.index("Primary outcome") and "FAILED CHECKS" not in text
    result = json.loads((tmp_path / "new" / "analysis.json").read_text(encoding="utf-8"))
    assert result["primary"]["verdict"] in ("supported", "refuted", "undecided")
    assert set(result["primary"]["holm_p"]) == {A, B} and (tmp_path / "new" / mod.REPORT_NAME).exists()
    _fake_stored(tmp_path, cfg, offset=0.1)  # one seed off: the verdict line has to say so
    mod.main([*args, "--stage", "analyze"])
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("Primary outcome"))
    assert "FAILED CHECKS: 1" in line
    path = mod.unit_path(cfg, "nulls", A, 3)  # one network of a unit is lost: the verdict line names that too
    short = json.loads(path.read_text(encoding="utf-8"))
    short["elites"] = short["elites"][:1]
    path.write_text(json.dumps(short), encoding="utf-8")
    mod.main([*args, "--stage", "analyze"])
    text = capsys.readouterr().out
    assert "gap" in next(x for x in text.splitlines() if "without the pass-through units" in x)
    assert "networks" in next(x for x in text.splitlines() if x.startswith("Primary outcome")).split("FAILED CHECKS")[1]


def unit_fingerprint(cfg: dict[str, Any], path: Path) -> str:
    teacher, seed = path.stem.split("__s")
    return mod.unit_fingerprint(cfg, "twins", teacher, int(seed))

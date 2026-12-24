"""Tests of the factored-representation factorial (``efe_picbreeder.diagnostics.factorial_ufr``).

Tiny networks only: 12-pixel renders, a few generations or Adam steps, genomes with a handful of
hidden nodes.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig, SelectionConfig
from efe_picbreeder.cppn.genome import InnovationTracker, create_initial_genome
from efe_picbreeder.cppn.neat import Speciator, mutate_genome, reproduce_population
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics import factorial_ufr as fu
from efe_picbreeder.observer.base import ObserverScores

SIZE = 12


def _tiny(seed: int = 3, mutations: int = 6) -> tuple[CPPNRenderer, Any]:
    cfg = CPPNConfig(render_size=SIZE, color_mode="hsv", init_hidden_nodes=2)
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    g = create_initial_genome(cfg, tracker, rng)
    ncfg = NEATConfig(add_node_rate=0.7, add_conn_rate=0.7)
    for _ in range(mutations):
        mutate_genome(g, ncfg, cfg, tracker, rng)
    return renderer, g


def _target(renderer: CPPNRenderer, genome: Any) -> torch.Tensor:
    with torch.no_grad():
        return renderer.render_batch([genome], render_size=SIZE)


# ---------------------------------------------------------------------------
# Cells and budgets
# ---------------------------------------------------------------------------


def test_cells_cover_the_registered_design() -> None:
    names = [c.name for c in fu.CELLS]
    assert len(names) == len(set(names)) == 10
    fixed = [c for c in fu.CELLS if c.objective == "fixed_target"]
    assert len(fixed) == 8
    assert {(c.optimizer, c.growth, c.cost) for c in fixed} == {
        (o, g, k) for o in ("neat", "sgd") for g in ("incremental", "fixed") for k in (False, True)}
    opened = [c for c in fu.CELLS if c.objective == "open_ended_efe"]
    assert {c.cost for c in opened} == {False, True} and all(c.optimizer == "neat" for c in opened)
    assert all(c.fit_filter_applies for c in fixed) and not any(c.fit_filter_applies for c in opened)
    ref = fu.CELLS_BY_NAME[fu.REFERENCE_NEAT_CELL]
    assert (ref.optimizer, ref.growth, ref.cost, ref.objective) == ("neat", "incremental", False, "fixed_target")
    h1 = fu.CELLS_BY_NAME[fu.H1_SGD_CELL]
    assert (h1.optimizer, h1.growth, h1.cost) == ("sgd", "incremental", True)
    assert len(fu.SGD_CELLS) == 4
    assert fu.unit_kind(fu.CELLS_BY_NAME[fu.OPEN_NOCOST_CELL]) == "hero"
    b = fu.FactorialBudget()
    assert (b.generations, b.neat_generations, b.pop_size, b.sgd_steps, b.sgd_inits, b.neat_seeds) == (150, 2000, 48, 6000, 3, 3)
    s = b.scaled(0.02)
    assert (s.generations, s.neat_generations, s.sgd_steps, s.pop_size) == (3, 40, 120, 48)
    assert b.scaled(1.0) is b


def test_enabled_subgraph_drops_disabled_edges_and_isolated_hidden_nodes() -> None:
    renderer, g = _tiny()
    some = next(iter(g.connections.values()))
    some.enabled = False
    t = fu.enabled_subgraph(g)
    assert all(c.enabled for c in t.connections.values())
    touched = {c.in_id for c in t.connections.values()} | {c.out_id for c in t.connections.values()}
    assert set(t.hidden_ids()) <= touched
    assert torch.equal(_target(renderer, g), _target(renderer, t))  # the image is unchanged


# ---------------------------------------------------------------------------
# SGD growth
# ---------------------------------------------------------------------------


def test_sgd_growth_insertion_is_function_preserving() -> None:
    renderer, g = _tiny(seed=5, mutations=8)
    template = fu.enabled_subgraph(g)
    assert len(template.hidden_ids()) >= 2
    model = fu.GrowingCPPN(template, renderer)
    model.randomize_parameters(seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    target = _target(renderer, g)
    for _ in range(len(template.hidden_ids())):
        for _ in range(3):  # train a little so the weights are not at their initial values
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(SIZE), target).backward()
            opt.step()
        with torch.no_grad():
            before = model(SIZE).clone()
            nid = model.insert_next()
            after = model(SIZE)
        assert torch.equal(before, after), nid
        # The new node's outgoing edges exist (unmasked) and are zero right after insertion.
        out_idx = [i for i, c in enumerate(model.enabled_conns) if c.in_id == nid]
        assert all(float(model.edge_weights[i].detach()) == 0.0 for i in out_idx)
    assert model.fully_grown
    exported = model.to_genome(template)
    with torch.no_grad():
        assert torch.allclose(model(SIZE), renderer.render_batch([exported], render_size=SIZE), atol=1e-5)


def test_growth_schedule_and_sgd_runner_end_at_the_target_topology() -> None:
    assert fu.growth_insertion_steps(3, 100) == [25, 50, 75]
    assert fu.growth_insertion_steps(0, 100) == []
    renderer, g = _tiny(seed=7)
    template = fu.enabled_subgraph(g)
    target = _target(renderer, g)
    for growth in (False, True):
        genome, info = fu.run_sgd_fixed_target(target, template, renderer, growth=growth, l1=1e-3, steps=24, lr=0.01, seed=0)
        assert fu.topology_signature(genome) == fu.topology_signature(template)
        assert math.isfinite(info["psnr"]) and info["objective"] == pytest.approx(info["mse"] + 1e-3 * info["l1_weight_sum"])
    assert fu.growth_order(template) == sorted(template.hidden_ids())


# ---------------------------------------------------------------------------
# NEAT
# ---------------------------------------------------------------------------


def test_growth_off_neat_never_adds_nodes_or_edges_but_can_toggle() -> None:
    renderer, g = _tiny(seed=11, mutations=8)
    template = fu.enabled_subgraph(g)
    sig = fu.structure_signature(template)
    cfg = renderer.cfg
    rng = random.Random(0)
    tracker = InnovationTracker(initial_node_id=max(template.nodes) + 1)
    ncfg = fu.static_neat_config(fu.NeatOperators(0.3, 0.1).apply(NEATConfig(toggle_conn_rate=0.5, add_conn_rate=0.9,
                                                                               add_node_rate=0.9)))
    assert (ncfg.add_conn_rate, ncfg.add_node_rate, ncfg.activation_mutate_rate, ncfg.toggle_conn_rate) == (0.0, 0.0, 0.0, 0.5)
    pop = [fu.reinitialize_weights(template, rng, cfg, tracker.next_genome_id()) for _ in range(10)]
    speciator = Speciator(ncfg)
    toggled = False
    for _ in range(8):
        scores = [rng.random() for _ in pop]
        speciator.speciate(pop, rng)
        pop = reproduce_population(pop, scores, list(range(5)), 10, ncfg, cfg, tracker, rng)
        assert all(fu.structure_signature(q) == sig for q in pop)
        toggled = toggled or any(q.num_enabled_conns != template.num_enabled_conns for q in pop)
    assert toggled
    target = _target(renderer, g)
    best, info = fu.run_neat_fixed_target(target, template, renderer, NEATConfig(), SelectionConfig(num_parents=4),
                                          growth=False, edge_cost=0.0, generations=4, pop_size=10, num_parents=4, seed=1,
                                          operators=fu.NeatOperators(0.1, 0.05))
    assert fu.structure_signature(best) == sig and info["operators"]["perturb_prob"] == 0.1


def test_edge_cost_changes_selection_in_static_cells() -> None:
    renderer, g = _tiny(seed=11, mutations=8)
    a = fu.enabled_subgraph(g)
    innov = sorted(a.connections)[0]
    a.connections[innov].weight = 0.0  # the edge contributes nothing to the image
    b = a.clone()
    b.connections[innov].enabled = False  # b differs from a only by this disabled edge
    with torch.no_grad():
        imgs = renderer.render_batch([a, b], render_size=SIZE)
    assert torch.equal(imgs[0], imgs[1])
    target = _target(renderer, g)
    f0 = fu.fixed_target_fitness(imgs, target, [a, b], 0.0)
    f1 = fu.fixed_target_fitness(imgs, target, [a, b], 1e-5)
    assert float(f0[0]) == float(f0[1])
    assert float(f1[1]) > float(f1[0]) and float(f1[1] - f1[0]) == pytest.approx(1e-5)


def test_neat_operators_and_tuning_selection_rule() -> None:
    cfg = fu.NeatOperators(0.3, 0.05).apply(NEATConfig())
    assert (cfg.weight_mutate_rate, cfg.weight_mutate_power, cfg.weight_replace_rate) == (0.3, 0.05, 0.0)
    assert (cfg.bias_mutate_rate, cfg.bias_mutate_power, cfg.bias_replace_rate, cfg.elitism) == (0.3, 0.05, 0.0, 4)
    assert cfg.activation_mutate_rate == NEATConfig().activation_mutate_rate  # growth cells keep it
    assert {(o.perturb_prob, o.perturb_std) for o in fu.TUNING_GRID} == {(0.1, 0.05), (0.1, 0.1), (0.3, 0.05), (0.3, 0.1)}

    def e(p: float, sd: float, psnr: float) -> dict[str, float]:
        return {"perturb_prob": p, "perturb_std": sd, "best_psnr": psnr}

    assert fu.select_tuning_point([e(0.1, 0.05, 20.0), e(0.3, 0.1, 25.0), e(0.1, 0.1, 24.0)]) == e(0.3, 0.1, 25.0)
    tie = [e(0.3, 0.1, 25.0), e(0.3, 0.05, 25.0), e(0.1, 0.1, 25.0)]
    assert fu.select_tuning_point(tie) == e(0.3, 0.05, 25.0)  # smaller std first
    tie2 = [e(0.3, 0.05, 25.0), e(0.1, 0.05, 25.0)]
    assert fu.select_tuning_point(tie2) == e(0.1, 0.05, 25.0)  # then smaller probability
    assert fu.select_tuning_point([e(0.1, 0.05, float("nan")), e(0.3, 0.1, 10.0)])["perturb_prob"] == 0.3


def test_growth_on_neat_never_exceeds_the_target_edge_count() -> None:
    renderer, g = _tiny(seed=13, mutations=8)
    template = fu.enabled_subgraph(g)
    target = _target(renderer, g)
    cap = template.num_enabled_conns
    h = len(template.hidden_ids())
    best, info = fu.run_neat_fixed_target(target, template, renderer,
                                          NEATConfig(add_conn_rate=1.0, toggle_conn_rate=0.5, crossover_rate=0.9),
                                          SelectionConfig(num_parents=4), growth=True, edge_cost=0.0,
                                          generations=30, pop_size=10, num_parents=4, seed=4,
                                          operators=fu.NeatOperators(0.3, 0.1))
    assert info["edge_cap"] == cap and info["max_enabled_conns_seen"] <= cap
    assert info["max_enabled_conns_seen"] == cap  # add-connection at rate 1 reaches the cap
    assert best.num_enabled_conns <= cap and len(best.hidden_ids()) == h
    rng = random.Random(0)
    big = g.clone()
    n = fu.enforce_edge_cap(big, 5, rng, protect=sorted(big.connections)[:2])
    assert big.num_enabled_conns == 5 and n == g.num_enabled_conns - 5
    assert all(big.connections[k].enabled for k in sorted(big.connections)[:2] if g.connections[k].enabled)


def test_scheduled_neat_growth_ends_at_the_target_hidden_count() -> None:
    assert fu.neat_growth_generations(3, 12) == [3, 6, 9]
    assert fu.neat_growth_generations(3, 2000) == [500, 1000, 1500]
    assert fu.neat_growth_generations(4, 2) == [0, 1, 1, 1]  # clamped to the last generation
    renderer, g = _tiny(seed=13, mutations=8)
    template = fu.enabled_subgraph(g)
    h = len(template.hidden_ids())
    assert h >= 3
    gens = 4 * (h + 1)
    target = _target(renderer, g)
    best, info = fu.run_neat_fixed_target(target, template, renderer, NEATConfig(add_node_rate=0.9),
                                          SelectionConfig(num_parents=4), growth=True, edge_cost=1e-3,
                                          generations=gens, pop_size=10, num_parents=4, seed=2)
    schedule = fu.neat_growth_generations(h, gens)
    assert info["insertion_generations"] == schedule == [4 * k for k in range(1, h + 1)]
    assert len(best.hidden_ids()) == info["num_hidden_nodes"] == info["target_hidden_nodes"] == h
    # Every genome holds exactly the scheduled count in every generation: k nodes from generation t_k on.
    trace = info["hidden_count_trace"]
    assert trace[0] == [0, 0, 0]
    assert [t[0] for t in trace[1:]] == schedule
    for k, (gen, lo, hi) in enumerate(trace[1:], 1):
        assert lo == hi == k, (gen, lo, hi)
    assert info["objective"] == pytest.approx(info["mse"] + 1e-3 * best.num_enabled_conns)
    assert info["max_enabled_conns_seen"] <= info["edge_cap"] == template.num_enabled_conns


def test_fit_bar_filter_and_pilot_rule() -> None:
    assert fu.passes_fit_filter(31.0, 0.5, bar_db=31.0) and not fu.passes_fit_filter(30.99, 1.0, bar_db=31.0)
    assert not fu.passes_fit_filter(None, 1.0, bar_db=30.0)
    cells = {"a": {"137": 33.7, "256": 35.2}, "b": {"137": 31.9, "256": 40.0}}  # medians 34.45, 35.95
    r = fu.pilot_bar_rule(cells, 112)
    assert (r["bar_db"], r["verdict"], r["limiting_cell"]) == (34.0, "use_bar", "a")
    assert fu.pilot_bar_rule({"a": {"1": 45.0, "2": 41.0}}, 112)["bar_db"] == 38.0  # capped at 38
    low = {"a": {"1": 20.3, "2": 25.0}, "b": {"1": 33.0, "2": 34.0}}
    assert fu.pilot_bar_rule(low, 112)["verdict"] == "fallback_32px"
    assert fu.pilot_bar_rule(low, 32)["verdict"] == "not_comparable"
    assert fu.pilot_bar_rule({"a": {"1": 29.5, "2": 30.6}}, 32)["bar_db"] == 30.0  # median 30.05 -> 30, kept


def _load_script() -> Any:
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_factorial_script", root / "scripts" / "run_factorial_ufr.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pilot_computes_no_factoredness_metric(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_script()

    def _forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError("the pilot must not compute factoredness metrics")

    monkeypatch.setattr(fu, "network_metrics", _forbidden)
    renderer, g = _tiny(seed=19)
    template = fu.enabled_subgraph(g)
    targets = {256: {"genome": g, "renderer": renderer, "meta": {}, "template": template, "render_size": SIZE,
                     "cppn": {"render_size": SIZE, "color_mode": "hsv"}, "genome_hash": "x"}}
    budget = fu.FactorialBudget(neat_generations=3, pop_size=8, num_parents=4, sgd_steps=12, neat_seeds=2, sgd_inits=2)
    cells = [fu.CELLS_BY_NAME[n] for n in ("neat_fixed_growth_nocost", "sgd_static_cost", fu.OPEN_NOCOST_CELL)]
    with pytest.raises(SystemExit, match="neat-tuning-json"):
        script.run_pilot(cells, targets, budget, fu.CostCoefficients(), tmp_path / "x", resolution=SIZE, workers=1,
                         threads=2, resume=False, commit="c")
    ops = {"incremental": fu.NeatOperators(0.3, 0.1), "fixed": fu.NeatOperators(0.1, 0.05)}
    pilot = script.run_pilot(cells, targets, budget, fu.CostCoefficients(), tmp_path, resolution=SIZE, workers=1,
                             threads=2, resume=False, commit="c", neat_ops=ops, tuning_record={"chosen": "x"})
    unit = json.loads(fu.unit_path(tmp_path, "neat_fixed_growth_nocost", 256, 0).read_text(encoding="utf-8"))
    assert unit["provenance"]["config"]["operators"] == ops["incremental"].to_dict()
    on_disk = json.loads((tmp_path / "pilot.json").read_text(encoding="utf-8"))
    assert (tmp_path / f"pilot_{SIZE}px.json").exists() and not (tmp_path / "runs").exists()
    assert set(on_disk["per_cell"]) == {"neat_fixed_growth_nocost", "sgd_static_cost"}  # open-ended cell skipped
    for per in on_disk["per_cell"].values():
        rec = per["256"]
        assert set(rec) >= {"psnr", "r2", "kept_rep", "rep_psnr"} and len(rec["rep_psnr"]) == 2
        assert "novel_map_fraction" not in rec
    assert pilot["bar_rule"]["verdict"] in ("use_bar", "fallback_32px")
    with pytest.raises(SystemExit, match="exactly one"):
        script.resolve_fit_bar(None, None, None)
    for verdict, bar, res in (("use_bar", 34.0, 112), ("fallback_32px", 25.0, 112), ("not_comparable", 22.0, 32)):
        pj = tmp_path / f"{verdict}.json"
        pj.write_text(json.dumps({"bar_rule": {"verdict": verdict, "bar_db": bar, "resolution": res}}), encoding="utf-8")
        if verdict == "use_bar":
            assert script.resolve_fit_bar(str(pj), None, None)[:2] == (34.0, 112)
            with pytest.raises(SystemExit, match="differs"):
                script.resolve_fit_bar(str(pj), None, 32)
        else:
            with pytest.raises(SystemExit, match="REFUSED"):
                script.resolve_fit_bar(str(pj), None, None)
    with pytest.raises(SystemExit, match="exactly one"):
        script.resolve_fit_bar(str(tmp_path / "use_bar.json"), 30.0, None)
    assert script.resolve_fit_bar(None, 33.0, None)[:2] == (33.0, 112)


def test_connection_cost_changes_fitness_by_coefficient_times_edges() -> None:
    renderer, g = _tiny()
    rng = random.Random(1)
    tracker = InnovationTracker(initial_node_id=7)
    pop = [create_initial_genome(renderer.cfg, tracker, rng) for _ in range(5)] + [g]
    with torch.no_grad():
        imgs = renderer.render_batch(pop, render_size=SIZE)
    target = _target(renderer, g)
    c = 0.0123
    f0 = fu.fixed_target_fitness(imgs, target, pop, 0.0)
    f1 = fu.fixed_target_fitness(imgs, target, pop, c)
    edges = torch.tensor([p.num_enabled_conns for p in pop], dtype=torch.float64)
    assert torch.allclose(f0 - f1, c * edges, atol=1e-15, rtol=0)
    assert float(f0[-1]) == 0.0  # exact fit, no cost
    assert fu.connection_cost(g, c) == pytest.approx(c * g.num_enabled_conns)

    class _Base:
        def score(self, batch: Any) -> ObserverScores:
            return ObserverScores(score=torch.arange(len(pop), dtype=torch.float32),
                                  epistemic=torch.zeros(len(pop)), aleatoric=torch.zeros(len(pop)))

        def other(self) -> str:
            return "delegated"

    obs = fu.EdgeCostObserver(_Base(), lambda: pop, 0.5)
    s = obs.score(None)
    assert torch.allclose(s.score, torch.arange(len(pop), dtype=torch.float32) - 0.5 * edges.float())
    assert obs.other() == "delegated"


# ---------------------------------------------------------------------------
# Fit filter, not-comparable rule, equivalence, Holm
# ---------------------------------------------------------------------------


def _records(values: dict[str, list[tuple[float, float]]], fit_ok: dict[str, list[bool]] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cell, vals in values.items():
        oks = (fit_ok or {}).get(cell, [True] * len(vals))
        out[cell] = {str(i): {"fit_ok": ok, "metrics": {"novel_map_fraction": a, "pca_symmetry_energy": b}}
                     for i, ((a, b), ok) in enumerate(zip(vals, oks))}
    return out


def test_fit_filter_and_not_comparable_rule() -> None:
    assert fu.passes_fit_filter(38.0, 0.99) and not fu.passes_fit_filter(37.99, 0.999)
    assert not fu.passes_fit_filter(45.0, 0.989) and not fu.passes_fit_filter(None, 0.995)
    vals = [(0.3, 0.2)] * 10
    half = _records({fu.REFERENCE_NEAT_CELL: vals}, {fu.REFERENCE_NEAT_CELL: [False] * 5 + [True] * 5})
    s = fu.cell_filter_summary(fu.REFERENCE_NEAT_CELL, half[fu.REFERENCE_NEAT_CELL])
    assert (s["n"], s["n_excluded"], s["not_comparable"]) == (10, 5, False)
    more = _records({fu.REFERENCE_NEAT_CELL: vals, fu.H1_SGD_CELL: vals},
                    {fu.REFERENCE_NEAT_CELL: [True] * 10, fu.H1_SGD_CELL: [False] * 6 + [True] * 4})
    s = fu.cell_filter_summary(fu.H1_SGD_CELL, more[fu.H1_SGD_CELL])
    assert (s["n_excluded"], s["not_comparable"]) == (6, True)
    cmp = fu.compare_cells(more, fu.H1_SGD_CELL, fu.REFERENCE_NEAT_CELL, "novel_map_fraction")
    assert cmp["status"] == "not_comparable" and cmp["not_comparable_cells"] == [fu.H1_SGD_CELL]
    assert not fu.analyze_h1(more)["supported"]
    # Open-ended cells are never filtered.
    opened = _records({fu.OPEN_NOCOST_CELL: vals}, {fu.OPEN_NOCOST_CELL: [False] * 10})
    assert not fu.cell_filter_summary(fu.OPEN_NOCOST_CELL, opened[fu.OPEN_NOCOST_CELL])["not_comparable"]
    # Excluded images drop out of the pairing.
    some = _records({fu.REFERENCE_NEAT_CELL: vals, fu.H1_SGD_CELL: vals},
                    {fu.REFERENCE_NEAT_CELL: [True] * 10, fu.H1_SGD_CELL: [False] * 3 + [True] * 7})
    assert fu.compare_cells(some, fu.H1_SGD_CELL, fu.REFERENCE_NEAT_CELL, "novel_map_fraction")["n"] == 7


def test_equivalence_test_on_synthetic_data_with_known_interval() -> None:
    neat = [(0.30 + 0.01 * i, 0.50) for i in range(10)]
    d = np.array([0.01, -0.02, 0.03, 0.0, 0.02, -0.01, 0.01, 0.02, -0.03, 0.02])
    sgd = [(a + di, b + 0.001 * di) for (a, b), di in zip(neat, d)]
    rec = _records({fu.REFERENCE_NEAT_CELL: neat, fu.H1_SGD_CELL: sgd})
    h1 = fu.analyze_h1(rec)
    c = h1["comparisons"]["novel_map_fraction"]
    from scipy import stats

    half = stats.t.ppf(0.95, 9) * d.std(ddof=1) / math.sqrt(10)
    assert c["ci90_low"] == pytest.approx(d.mean() - half) and c["ci90_high"] == pytest.approx(d.mean() + half)
    assert h1["margins"]["novel_map_fraction"] == 0.10
    assert h1["margins"]["pca_symmetry_energy"] == pytest.approx(0.10 * 0.50)
    assert h1["supported"]
    shifted = _records({fu.REFERENCE_NEAT_CELL: neat, fu.H1_SGD_CELL: [(a + 0.3, b) for a, b in sgd]})
    assert not fu.analyze_h1(shifted)["supported"]
    # A PCA difference of 12% of the NEAT mean fails the 10% margin.
    pca_off = _records({fu.REFERENCE_NEAT_CELL: neat, fu.H1_SGD_CELL: [(a, 0.56 + 0.001 * di) for (a, _), di in zip(neat, d)]})
    r = fu.analyze_h1(pca_off)
    assert r["comparisons"]["novel_map_fraction"]["within_margin"] and not r["comparisons"]["pca_symmetry_energy"]["within_margin"]
    assert not r["supported"]
    # H3 uses the same rule on the open-ended cell.
    rec3 = _records({fu.REFERENCE_NEAT_CELL: neat, fu.OPEN_NOCOST_CELL: sgd})
    assert fu.analyze_h3(rec3)["supported"]


def test_h2_holm_on_synthetic_data_with_known_answers() -> None:
    def build(n: int) -> dict[str, Any]:
        neat = [(0.2 + 0.001 * i, 0.3 + 0.001 * i) for i in range(n)]
        vals = {fu.REFERENCE_NEAT_CELL: neat}
        for k, cell in enumerate(fu.SGD_CELLS):
            vals[cell] = [(a + 0.4 + 0.01 * k + 0.001 * i, b + 0.2 + 0.001 * i) for i, (a, b) in enumerate(neat)]
        return _records(vals)

    h2 = fu.analyze_h2(build(10))
    assert h2["family_size"] == 8 and h2["all_comparable"]
    for cmp in h2["comparisons"].values():
        assert cmp["p_two_sided"] == pytest.approx(2 / 1024)
        assert cmp["p_holm"] == pytest.approx(8 * 2 / 1024)  # equal p-values: all adjusted to m * p
    assert h2["supported"]
    h2_small = fu.analyze_h2(build(6))
    assert all(c["p_holm"] == pytest.approx(min(1.0, 8 * 2 / 64)) for c in h2_small["comparisons"].values())
    assert not h2_small["supported"]
    assert fu.h1_h2_verdict({"supported": False}, h2, 10) == "H2 supported"
    assert fu.h1_h2_verdict({"supported": False}, h2_small, 6).startswith("neither")
    assert fu.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_analyze_all_runs_on_a_complete_synthetic_factorial() -> None:
    rng = np.random.default_rng(0)
    vals = {c.name: [(float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9))) for _ in range(5)] for c in fu.CELLS}
    rec = _records(vals)
    out = fu.analyze_all(rec)
    assert set(out["cells"]) == {c.name for c in fu.CELLS}
    assert out["factorial"]["neat"]["status"] == "ok" and out["factorial"]["sgd"]["status"] == "ok"
    eff = out["factorial"]["sgd"]["effects"]["novel_map_fraction"]["interaction"]
    y = {c: [v[0] for v in vals[c]] for c in vals}
    expect = np.mean([(y["sgd_growth_cost"][i] - y["sgd_static_cost"][i]) - (y["sgd_growth_nocost"][i] - y["sgd_static_nocost"][i])
                      for i in range(5)])
    assert eff["mean"] == pytest.approx(expect)
    md = fu.render_report({"analysis": out, "budget_scale": 1.0, "git_commit": "x"})
    assert "H1 versus H2" in md and fu.H1_SGD_CELL in md


# ---------------------------------------------------------------------------
# H4
# ---------------------------------------------------------------------------


def test_h4_permutation_test_on_synthetic_monotone_data() -> None:
    x = np.arange(5, dtype=float)
    exact = fu.spearman_permutation_test(x, -2.0 * x + 1.0)
    assert exact["exact"] and exact["rho"] == pytest.approx(-1.0)
    assert exact["p_less"] == pytest.approx(1 / 120) and exact["p_two_sided"] == pytest.approx(2 / 120)
    x10 = np.arange(10, dtype=float)
    mc = fu.spearman_permutation_test(x10, np.exp(-x10), num_permutations=4000, seed=1)
    assert not mc["exact"] and mc["rho"] == pytest.approx(-1.0) and mc["p_less"] == pytest.approx(1 / 4001)
    pts = [{"fit_gap_db": float(g), "novel_map_fraction": 0.5 - 0.03 * g} for g in range(10)]
    h4 = fu.analyze_h4(pts, num_permutations=2000)
    assert h4["supported"] and h4["status"] == "ok"
    h4_up = fu.analyze_h4([{"fit_gap_db": float(g), "novel_map_fraction": 0.1 + 0.03 * g} for g in range(10)],
                          num_permutations=2000)
    assert not h4_up["supported"]
    assert fu.analyze_h4(pts[:2])["status"] == "insufficient"


def test_h4_points_from_summaries_with_dedupe(tmp_path: Path) -> None:
    def summary(labels: list[str], psnr: float) -> dict[str, Any]:
        return {"fit_gap": {"per_genome": {l: {"layerized_sgd": {"best_psnr": psnr + i}} for i, l in enumerate(labels)}},
                "per_seed": {l: {"layerized_efe": {"maps_pca": {"novel_map_fraction": 0.1 * (i + 1)}}} for i, l in enumerate(labels)}}

    (tmp_path / "ten.json").write_text(json.dumps(summary(["42", "137"], 20.0)), encoding="utf-8")
    (tmp_path / "five.json").write_text(json.dumps(summary(["42", "9"], 30.0)), encoding="utf-8")
    srcs = [fu.H4Source("ten", "ten.json"), fu.H4Source("five", "five.json"), fu.H4Source("obj", "missing.json")]
    pts, missing = fu.gather_h4_points(srcs, root=tmp_path, dedupe_groups={"five": "ten"})
    assert missing == ["missing.json"]
    assert sorted((p["group"], p["label"]) for p in pts) == [("five", "9"), ("ten", "137"), ("ten", "42")]
    p42 = next(p for p in pts if p["label"] == "42")
    assert p42["fit_gap_db"] == pytest.approx(80.0) and p42["novel_map_fraction"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Units, resume, best rep
# ---------------------------------------------------------------------------


def _unit(tmp_path: Path, seed: int = 5) -> dict[str, Any]:
    renderer, g = _tiny()
    return {"kind": "sgd", "cell": "sgd_static_nocost", "image_seed": 256, "rep": 0, "seed": seed,
            "render_size": SIZE, "cppn": {"render_size": SIZE, "color_mode": "hsv"}, "target_genome": g.to_dict(),
            "template_genome": fu.enabled_subgraph(g).to_dict(), "growth": False, "l1": 0.0,
            "budget": fu.FactorialBudget(sgd_steps=20).to_dict(),
            "out_path": str(fu.unit_path(tmp_path, "sgd_static_nocost", 256, 0))}


def test_resume_skips_a_fingerprint_matched_run_and_reruns_a_mismatched_one(tmp_path: Path) -> None:
    u = _unit(tmp_path)
    to_run, reused = fu.pending_units([u], resume=True, commit="c1")
    assert len(to_run) == 1 and not reused
    res = fu.execute_unit(to_run[0])
    assert Path(u["out_path"]).exists() and res["provenance"]["sha256"] == to_run[0]["provenance"]["sha256"]
    assert "genome" in res and math.isfinite(res["info"]["psnr"])
    to_run, reused = fu.pending_units([u], resume=True, commit="c1")
    assert not to_run and len(reused) == 1
    to_run, _ = fu.pending_units([u], resume=True, commit="c2")  # another commit
    assert len(to_run) == 1
    to_run, _ = fu.pending_units([_unit(tmp_path, seed=6)], resume=True, commit="c1")  # another config
    assert len(to_run) == 1
    to_run, _ = fu.pending_units([u], resume=False, commit="c1")  # no --resume: always rerun
    assert len(to_run) == 1
    # The output path and the record extras are not part of the fingerprint.
    moved = {**u, "out_path": str(tmp_path / "elsewhere.json"), "record_extra": {"x": 1}}
    assert fu.unit_provenance(moved, commit="c1")["sha256"] == fu.unit_provenance(u, commit="c1")["sha256"]


def test_select_best_rep_uses_the_objective() -> None:
    reps = [{"rep": 0, "info": {"objective": 0.3}}, {"rep": 1, "info": {"objective": 0.1}},
            {"rep": 2, "info": {"objective": 0.1}}, {"rep": 3, "info": {"objective": float("nan")}}]
    assert fu.select_best_rep(reps)["rep"] == 1
    assert fu.unit_seed("neat_fixed", 256, 0) == 256 + 100003 and fu.unit_seed("sgd", 256, 2) == 256 + 2 * 997
    assert fu.unit_seed("efe_open", 256, 0) == 256


def test_network_metrics_on_a_tiny_genome() -> None:
    from efe_picbreeder.encoder.pixel import PixelEncoder

    renderer, g = _tiny(seed=17)
    m = fu.network_metrics(g, renderer, PixelEncoder(target_size=8), target_img=_target(renderer, g), image_seed=1)
    for k in ("novel_map_fraction", "pca_symmetry_energy", "sweep_straightness", "sweep_jitter",
              "forget_held_out_mse", "forget_dinov2_drift", "psnr", "r2"):
        assert k in m and m[k] is not None
    assert 0.0 <= m["novel_map_fraction"] <= 1.0 and m["r2"] == pytest.approx(1.0)
    assert m["layerization_max_abs_diff"] < 1e-4
    assert isinstance(m["num_active_sweeps"], int) and m["num_active_sweeps"] > 0
    assert 0.0 <= m["active_sweep_straightness"] <= 1.0 and math.isfinite(m["active_sweep_jitter"])


def test_tuning_run_and_refusal_without_tuning_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _load_script()

    def _forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError("the tuning run must not compute factoredness metrics")

    monkeypatch.setattr(fu, "network_metrics", _forbidden)
    renderer, g = _tiny(seed=23)
    budget = fu.FactorialBudget(neat_generations=3, pop_size=8, num_parents=4)
    tuning = script.run_tuning(g, renderer, {"object": "tiny"}, budget, tmp_path, workers=1, threads=2,
                               resume=False, commit="c", resolution=SIZE)
    on_disk = json.loads((tmp_path / "tuning.json").read_text(encoding="utf-8"))
    assert on_disk["chosen"] == tuning["chosen"] and set(on_disk["chosen"]) == {"incremental", "fixed"}
    for growth in ("incremental", "fixed"):
        pts = on_disk["points"][growth]
        assert len(pts) == 4 and all(len(p["psnr_per_seed"]) == 2 for p in pts)
        best = fu.select_tuning_point(pts)
        assert {k: best[k] for k in ("perturb_prob", "perturb_std")} == \
            {k: on_disk["chosen"][growth][k] for k in ("perturb_prob", "perturb_std")}
    ops, rec = script.load_neat_tuning(str(tmp_path / "tuning.json"))
    assert ops["fixed"] == fu.NeatOperators.from_dict(on_disk["chosen"]["fixed"]) and rec["source"]
    for missing in (None, str(tmp_path / "absent.json")):
        with pytest.raises(SystemExit, match="REFUSED"):
            script.load_neat_tuning(missing)
    with pytest.raises(SystemExit, match="neat-tuning-json"):
        script.main(["--seeds", "256", "--fit-bar-db", "30", "--output-dir", str(tmp_path / "reg")])

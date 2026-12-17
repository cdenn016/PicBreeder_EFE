"""Selection-versus-growth factorial pieces: random DAG, fixed topology, fixed-goal prompt."""

from __future__ import annotations

import random

import pytest

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn import InnovationTracker, NodeKind
from efe_picbreeder.cppn.neat import reproduce_population
from efe_picbreeder.diagnostics.selection_growth_factorial import (
    fixed_goal_prompt,
    fixed_topology_neat,
    population_from_base,
    random_sparse_dag,
    topology_signature,
)


def _tracker(cfg: CPPNConfig) -> InnovationTracker:
    return InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)


def _reachable(adj: dict[int, list[int]], starts: list[int]) -> set[int]:
    seen, stack = set(starts), list(starts)
    while stack:
        u = stack.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


@pytest.mark.parametrize("n,e", [(1, 4), (5, 14), (23, 74)])
def test_random_dag_size_acyclic_and_path_coverage(n: int, e: int) -> None:
    cfg = CPPNConfig()
    for s in range(5):
        g = random_sparse_dag(cfg, _tracker(cfg), random.Random(s), num_hidden=n, num_conns=e)
        assert len(g.hidden_ids()) == n
        assert len(g.enabled_connections()) == e
        fwd: dict[int, list[int]] = {}
        bwd: dict[int, list[int]] = {}
        for c in g.enabled_connections():
            fwd.setdefault(c.in_id, []).append(c.out_id)
            bwd.setdefault(c.out_id, []).append(c.in_id)
            assert g.nodes[c.in_id].kind != NodeKind.OUTPUT and g.nodes[c.out_id].kind != NodeKind.INPUT
        hid = set(g.hidden_ids())
        assert hid <= _reachable(fwd, g.input_ids())  # every hidden node is fed from an input
        assert hid <= _reachable(bwd, g.output_ids())  # every hidden node reaches an output
        for o in g.output_ids():
            assert o in bwd


def test_random_dag_rejects_infeasible_edge_counts() -> None:
    cfg = CPPNConfig()
    with pytest.raises(ValueError):
        random_sparse_dag(cfg, _tracker(cfg), random.Random(0), num_hidden=10, num_conns=21)


def test_fixed_topology_survives_reproduction_with_crossover() -> None:
    cfg, neat = CPPNConfig(), fixed_topology_neat(NEATConfig())
    neat.crossover_rate = 1.0
    tracker, rng = _tracker(cfg), random.Random(3)
    base = random_sparse_dag(cfg, tracker, rng, num_hidden=8, num_conns=26)
    sig = topology_signature(base)
    pop = population_from_base(base, 16, cfg, tracker, rng)
    assert len({tuple(n.activation_id for n in g.nodes.values()) for g in pop}) > 1  # parameters differ
    for _ in range(30):
        scores = [rng.random() for _ in pop]
        parents = sorted(range(len(pop)), key=lambda i: -scores[i])[:6]
        pop = reproduce_population(pop, scores, parents, 16, neat, cfg, tracker, rng)
        assert all(topology_signature(g) == sig for g in pop)


def test_default_neat_does_change_topology() -> None:
    cfg, neat = CPPNConfig(), NEATConfig()
    tracker, rng = _tracker(cfg), random.Random(4)
    base = random_sparse_dag(cfg, tracker, rng, num_hidden=8, num_conns=26)
    sig = topology_signature(base)
    pop = population_from_base(base, 16, cfg, tracker, rng)
    for _ in range(30):
        scores = [rng.random() for _ in pop]
        pop = reproduce_population(pop, scores, list(range(6)), 16, neat, cfg, tracker, rng)
    assert any(topology_signature(g) != sig for g in pop)


def test_fixed_goal_prompt_is_deterministic_per_seed() -> None:
    prompts = [f"p{i}" for i in range(64)]
    assert fixed_goal_prompt(42, prompts) == fixed_goal_prompt(42, prompts)
    assert len({fixed_goal_prompt(s, prompts) for s in range(40)}) > 5


def test_selection_prefers_latest_generation_on_size_ties() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "run_sgf", Path(__file__).resolve().parents[1] / "scripts" / "run_selection_growth_factorial.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    cfg = CPPNConfig()
    tracker, rng = _tracker(cfg), random.Random(9)
    base = random_sparse_dag(cfg, tracker, rng, num_hidden=6, num_conns=20)
    pop = population_from_base(base, 30, cfg, tracker, rng)
    # Early genomes carry the highest selector score; the latest generation must still win.
    pool = [(g, 100.0 - i, i) for i, g in enumerate(pop)]
    picked, rep = mod.select_genomes("F-EFE", pool, 3, 6, last_gen_start=25)
    assert rep["primary"]["generations"] == [29, 28, 27]


def _load_analysis():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_selection_growth_factorial.py"
    spec = importlib.util.spec_from_file_location("analyze_sgf", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_analysis_fp32_bar_matches_selector_table() -> None:
    from efe_picbreeder.diagnostics.selector_ufr import LAYERIZE_FP32_SENSITIVITY_MAX

    mod = _load_analysis()
    assert mod.LAYERIZE_FP32_SENSITIVITY_MAX == LAYERIZE_FP32_SENSITIVITY_MAX


def test_analysis_splits_r_matched_by_source_cell() -> None:
    mod = _load_analysis()
    rec = {
        "matched_to": [{"cell": "G-EFE", "genome_id": 1}, {"cell": "G-DRIFT", "genome_id": 2}, {"cell": "G-EFE", "genome_id": 3}],
        "audits": [{"genome_id": 0}, {"genome_id": 1}, {"genome_id": 2}],
    }
    out = mod.split_r_matched(rec)
    assert [a["genome_id"] for a in out["R-MATCHED[G-EFE]"]] == [0, 2]
    assert [a["genome_id"] for a in out["R-MATCHED[G-DRIFT]"]] == [1]


def test_analysis_equivalence_interval_rule() -> None:
    mod = _load_analysis()
    base = [0.50, 0.52, 0.48, 0.51, 0.49, 0.50, 0.53, 0.47, 0.50, 0.51]
    near = [b + 0.01 for b in base]
    far = [b + 0.30 for b in base]
    assert mod.equivalence(near, base, 0.10)["equivalent"]
    assert not mod.equivalence(far, base, 0.10)["equivalent"]


def _load_rconstruct_twins():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_rconstruct_twins.py"
    spec = importlib.util.spec_from_file_location("rconstruct_twins", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_rconstruct_regeneration_is_deterministic() -> None:
    from efe_picbreeder.config import CPPNConfig

    mod = _load_rconstruct_twins()
    cfg = CPPNConfig()
    a = mod.regenerate_r_construct(cfg, 42, 5, 14, 2)
    b = mod.regenerate_r_construct(cfg, 42, 5, 14, 2)
    sig = lambda g: (sorted((c.in_id, c.out_id, round(c.weight, 12), c.enabled) for c in g.connections.values()),
                     sorted((n.id, n.activation_id, round(n.bias, 12)) for n in g.nodes.values()))
    assert [sig(g) for g in a] == [sig(g) for g in b]
    assert sig(a[0]) != sig(a[1])
    assert all(len(g.hidden_ids()) == 5 for g in a)


def test_rconstruct_identity_check() -> None:
    mod = _load_rconstruct_twins()
    stored = {"num_hidden_nodes": 23, "num_enabled_conns": 74,
              "evolved": {"num_novel_maps": 15.0, "num_structural_novel": 23.0, "raw_hidden_sym_energy": 1.25}}
    same = {"num_hidden_nodes": 23, "num_enabled_conns": 74,
            "evolved": {"num_novel_maps": 15.0, "num_structural_novel": 23.0, "raw_hidden_sym_energy": 1.25 + 1e-9}}
    other = {"num_hidden_nodes": 23, "num_enabled_conns": 74,
             "evolved": {"num_novel_maps": 14.0, "num_structural_novel": 23.0, "raw_hidden_sym_energy": 1.25}}
    assert mod.matches_factorial_audit(same, stored)
    assert not mod.matches_factorial_audit(other, stored)

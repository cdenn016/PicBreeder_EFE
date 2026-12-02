"""Unit tests for NEAT genome operations, speciation, Boltzmann selection, and config I/O."""

from __future__ import annotations

import random
from pathlib import Path

import torch

from efe_picbreeder.config import (
    CPPNConfig,
    ExperimentConfig,
    NEATConfig,
    SelectionConfig,
    load_config,
    resolve_device,
    save_config,
)
from efe_picbreeder.cppn import (
    Genome,
    InnovationTracker,
    Speciator,
    boltzmann_select,
    compatibility_distance,
    create_initial_genome,
    crossover,
    mutate_genome,
    reproduce_population,
)


def test_config_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    cfg.evolution.pop_size = 32
    cfg.cppn.color_mode = "hsv"
    cfg.selection.beta = 3.0
    yaml_path = tmp_path / "test_cfg.yaml"
    save_config(cfg, yaml_path)
    loaded = load_config(yaml_path)
    assert loaded.evolution.pop_size == 32
    assert loaded.cppn.color_mode == "hsv"
    assert loaded.selection.beta == 3.0
    assert resolve_device("auto").type in ("cpu", "cuda")


def test_dag_invariant_under_heavy_mutation_and_crossover() -> None:
    rng = random.Random(123)
    cppn_cfg = CPPNConfig(init_hidden_nodes=2)
    neat_cfg = NEATConfig(
        add_node_rate=0.6,
        add_conn_rate=0.7,
        toggle_conn_rate=0.3,
        max_nodes=32,
        max_conns=128,
    )
    tracker = InnovationTracker()
    pop = [create_initial_genome(cppn_cfg, tracker, rng) for _ in range(16)]

    for _gen in range(25):
        tracker.reset_generation()
        new_pop = []
        for i in range(16):
            p1 = pop[i]
            p2 = pop[(i + 3) % 16]
            child = crossover(p1, p2, float(i), float((i + 3) % 16), tracker, rng)
            mutate_genome(child, neat_cfg, cppn_cfg, tracker, rng)
            # Must compute topological depths without raising cycle error
            depths = child.topological_depths()
            assert len(depths) == child.num_nodes
            assert child.num_nodes <= neat_cfg.max_nodes
            assert len(child.connections) <= neat_cfg.max_conns
            new_pop.append(child)
        pop = new_pop

    # Verify complexification actually occurred
    assert max(g.num_nodes for g in pop) > 9


def test_innovation_deduplication_and_serialization() -> None:
    tracker = InnovationTracker()
    i1 = tracker.get_conn_innovation(0, 5)
    i2 = tracker.get_conn_innovation(0, 5)
    assert i1 == i2

    split1 = tracker.get_split_innovation(i1)
    split2 = tracker.get_split_innovation(i1)
    assert split1 == split2

    tracker.reset_generation()
    i3 = tracker.get_conn_innovation(0, 5)
    assert i3 != i1

    # Genome dict round-trip
    rng = random.Random(9)
    g = create_initial_genome(CPPNConfig(), tracker, rng)
    g2 = Genome.from_dict(g.to_dict())
    assert g2.genome_id == g.genome_id
    assert g2.num_nodes == g.num_nodes
    assert g2.num_enabled_conns == g.num_enabled_conns


def test_speciation_and_reproduction() -> None:
    rng = random.Random(77)
    cppn_cfg = CPPNConfig(init_hidden_nodes=2)
    neat_cfg = NEATConfig(target_species=4, elitism=2, compat_threshold=1.0)
    tracker = InnovationTracker()

    pop = [create_initial_genome(cppn_cfg, tracker, rng) for _ in range(24)]
    for g in pop:
        for _ in range(3):
            mutate_genome(g, neat_cfg, cppn_cfg, tracker, rng)

    assert compatibility_distance(pop[0], pop[0], neat_cfg) == 0.0
    d01 = compatibility_distance(pop[0], pop[1], neat_cfg)
    d10 = compatibility_distance(pop[1], pop[0], neat_cfg)
    assert abs(d01 - d10) < 1e-12
    assert d01 >= 0.0

    speciator = Speciator(neat_cfg)
    species = speciator.speciate(pop, rng)
    assert len(species) >= 1
    assert sum(len(sp.member_indices) for sp in species) == len(pop)
    assert all(g.species_id >= 0 for g in pop)

    scores = [float(i) for i in range(len(pop))]
    parents = [18, 19, 20, 21, 22, 23]
    next_pop = reproduce_population(
        pop, scores, parents, pop_size=24, neat_cfg=neat_cfg, cppn_cfg=cppn_cfg, tracker=tracker, rng=rng
    )
    assert len(next_pop) == 24
    # Every child has non-empty parent_ids pointing into previous generation
    prev_ids = {g.genome_id for g in pop}
    for child in next_pop:
        assert len(child.parent_ids) in (1, 2)
        assert all(pid in prev_ids for pid in child.parent_ids)


def test_boltzmann_selection_scale_invariance_and_adaptive_beta() -> None:
    raw_scores = torch.linspace(0.0, 1.0, steps=64)
    shrunk_scores = raw_scores * 1e-4  # simulates late-generation posterior contraction

    cfg = SelectionConfig(mode="boltzmann", num_parents=8, beta=2.0, adaptive_beta=False)
    res1 = boltzmann_select(raw_scores, cfg, generator=torch.Generator().manual_seed(0))
    res2 = boltzmann_select(shrunk_scores, cfg, generator=torch.Generator().manual_seed(0))

    assert len(res1.parent_indices) == 8
    assert len(set(res1.parent_indices)) == 8  # without replacement
    assert torch.allclose(res1.probabilities, res2.probabilities, atol=1e-4)
    assert res1.parent_indices == res2.parent_indices

    # Adaptive beta should match effective parent count N_eff ~= M
    cfg_adapt = SelectionConfig(mode="boltzmann", num_parents=8, adaptive_beta=True)
    res_adapt = boltzmann_select(raw_scores, cfg_adapt, generator=torch.Generator().manual_seed(1))
    assert abs(res_adapt.n_eff - 8.0) < 0.25

    # Uniform mode
    cfg_uni = SelectionConfig(mode="uniform", num_parents=8)
    res_uni = boltzmann_select(raw_scores, cfg_uni, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(res_uni.probabilities, torch.full((64,), 1.0 / 64.0), atol=1e-6)
    assert len(set(res_uni.parent_indices)) == 8

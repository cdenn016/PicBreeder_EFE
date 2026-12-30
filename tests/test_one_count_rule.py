"""The single counting rule of run M3, checked on hand-made maps and against the two stored rules."""

from __future__ import annotations

import math
import random

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
    create_initial_genome,
)
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, ReLUCPPN, extract_layer_maps_and_pca
from efe_picbreeder.diagnostics.one_count_rule import (
    GraphMaps,
    PRIMARY_RULE,
    count_maps,
    field_maps,
    image_maps,
    shares,
)

torch.set_num_threads(4)

X = torch.linspace(-1.0, 1.0, 64).repeat(64)  # (P,) = (4096,)
Y = torch.linspace(-1.0, 1.0, 64).repeat_interleave(64)


def _graph(maps: list[torch.Tensor], own: list[bool] | None = None, relay: list[bool] | None = None) -> GraphMaps:
    """One hidden layer over the two inputs ``x`` and ``y``."""
    w = len(maps)
    return GraphMaps(
        layers=[torch.stack(maps)],
        own=[torch.tensor(own if own is not None else [True] * w)],
        relay=[torch.tensor(relay if relay is not None else [False] * w)],
        inputs=torch.stack([X, Y]),
    )


def test_a_constant_map_and_a_rescaled_copy_of_an_input_are_not_distinct() -> None:
    graph = _graph([torch.full_like(X, 0.3), X.clone(), 1.0 - 2.0 * X, X * Y])
    counts = count_maps(graph)
    assert counts["distinct_1e-3"] == 1
    assert (counts["slots"], counts["own"], counts["live_own_1e-3"]) == (4, 4, 3)
    assert shares(counts)[PRIMARY_RULE] == pytest.approx(1 / 3)


def test_the_threshold_separates_a_faint_map() -> None:
    faint = 5e-4 * (X * Y) / (X * Y).std(unbiased=False)
    counts = count_maps(_graph([faint, torch.sin(3.0 * X)]))
    assert (counts["distinct_1e-4"], counts["distinct_1e-3"]) == (2, 1)
    assert (counts["live_own_1e-4"], counts["live_own_1e-3"]) == (2, 1)
    assert shares(counts)["own_all_1e-4"] == pytest.approx(1.0)
    assert shares(counts)["own_all_1e-3"] == pytest.approx(0.5)


def test_a_pass_through_slot_counts_among_the_slots_but_not_among_the_units() -> None:
    carried = torch.sin(3.0 * X)
    counts = count_maps(_graph([carried, carried.clone(), X * Y], own=[True, False, True]))
    assert (counts["slots"], counts["own"], counts["live_slots_1e-3"], counts["live_own_1e-3"]) == (3, 2, 3, 2)
    values = shares(counts)
    assert values["own_live_1e-3"] == pytest.approx(1.0)
    assert values["slots_all_1e-3"] == pytest.approx(2 / 3)


def test_a_relay_unit_leaves_the_denominator_of_the_relay_free_share() -> None:
    wave = torch.sin(3.0 * X)
    counts = count_maps(_graph([wave, -0.5 * wave], relay=[False, True]))
    assert (counts["relay"], counts["live_relay_1e-3"], counts["distinct_1e-3"]) == (1, 1, 1)
    assert shares(counts)["own_live_1e-3"] == pytest.approx(0.5)
    assert shares(counts)["norelay_live_1e-3"] == pytest.approx(1.0)


def test_a_graph_without_a_live_unit_has_no_live_share() -> None:
    counts = count_maps(_graph([torch.zeros_like(X)]))
    values = shares(counts)
    assert math.isnan(values[PRIMARY_RULE])
    assert values["own_all_1e-3"] == 0.0


def _evolved(seed: int) -> tuple[CPPNRenderer, Genome]:
    cfg = CPPNConfig(render_size=32, init_hidden_nodes=3, color_mode="hsv")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(cfg, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=0.8, add_conn_rate=0.9)
    for _ in range(14):
        mutate_genome(genome, neat_cfg, cfg, tracker, rng)
    return renderer, genome


@pytest.mark.parametrize("seed", [17, 101, 202])
def test_counts_of_an_image_graph_reproduce_both_stored_fractions(seed: int) -> None:
    renderer, genome = _evolved(seed)
    model = LayerizedCPPN(genome, renderer)
    report = extract_layer_maps_and_pca(model, renderer)
    values = shares(count_maps(image_maps(model, renderer, genome)))
    assert values["own_all_1e-4"] == pytest.approx(report.novel_map_fraction, abs=1e-12)
    assert values["own_live_1e-3"] == pytest.approx(report.novel_map_fraction_active, abs=1e-12)


def test_every_slot_of_a_relu_twin_is_a_unit_of_its_own() -> None:
    renderer, genome = _evolved(17)
    widths = LayerizedCPPN(genome, renderer).layer_widths
    twin = ReLUCPPN(widths, renderer, seed=5)
    counts = count_maps(image_maps(twin, renderer))
    assert counts["own"] == counts["slots"] == sum(widths[1:-1])
    assert counts["relay"] == 0
    report = extract_layer_maps_and_pca(twin, renderer)
    assert shares(counts)["own_live_1e-3"] == pytest.approx(report.novel_map_fraction_active, abs=1e-12)


def test_relay_units_are_read_from_the_genome() -> None:
    cfg = CPPNConfig(render_size=32, color_mode="hsv")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    identity, sine = ACTIVATION_NAME_TO_ID["identity"], ACTIVATION_NAME_TO_ID["sin"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity, 0.0) for i in range(4)}
    nodes.update({i: NodeGene(i, NodeKind.OUTPUT, identity, 0.0) for i in (4, 5, 6)})
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, sine, 0.1)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, identity, 0.2)  # one input: an affine copy of node 7
    wiring = [(0, 7, 2.0), (7, 8, -1.5), (8, 4, 1.0), (7, 5, 1.0), (1, 6, 1.0)]
    conns = {k + 1: ConnGene(u, v, w, True, k + 1) for k, (u, v, w) in enumerate(wiring)}
    genome = Genome(genome_id=0, nodes=nodes, connections=conns)
    counts = count_maps(image_maps(LayerizedCPPN(genome, renderer), renderer, genome))
    assert (counts["own"], counts["relay"]) == (2, 1)
    assert counts["distinct_1e-3"] == 1


def test_counts_of_a_concept_graph_reproduce_both_stored_shares() -> None:
    from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
    from llm_efe_picbreeder.diagnostics.ufr_suite import analyze_hidden_maps_and_pca

    identity, tanh = 6, 3
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity) for i in range(6)}
    nodes[6] = NodeGene(6, NodeKind.OUTPUT, identity, bias=0.3)
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, tanh, bias=0.2)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, 0, bias=-0.1)
    wiring = [(0, 7, 5.0), (7, 8, 2.0), (8, 6, 1.0), (7, 6, 0.7), (1, 6, 0.5)]
    conns = {k: ConnGene(u, v, w, True, k) for k, (u, v, w) in enumerate(wiring)}
    genome = Genome(genome_id=0, nodes=nodes, connections=conns)
    model = LayerizedDAG(genome, num_inputs=6, num_outputs=1)
    coords = torch.rand((200, 6), generator=torch.Generator().manual_seed(1)) * 2.0 - 1.0
    audit = analyze_hidden_maps_and_pca(model, coords)
    values = shares(count_maps(field_maps(model, coords, genome)))
    assert values["slots_all_1e-4"] == pytest.approx(audit.novel_map_fraction, abs=1e-12)
    assert values["own_all_1e-4"] == pytest.approx(audit.novel_map_fraction_no_pass_through, abs=1e-12)
    assert values["slots_all_1e-4"] == pytest.approx(2 / 5)


def test_without_a_genome_every_slot_of_a_dense_twin_is_its_own_unit() -> None:
    from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG

    identity, tanh = 6, 3
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity) for i in range(6)}
    nodes[6] = NodeGene(6, NodeKind.OUTPUT, identity)
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, tanh)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, tanh)
    wiring = [(0, 7, 5.0), (7, 8, 2.0), (8, 6, 1.0), (7, 6, 0.7), (1, 6, 0.5)]
    conns = {k: ConnGene(u, v, w, True, k) for k, (u, v, w) in enumerate(wiring)}
    port = LayerizedDAG(Genome(genome_id=0, nodes=nodes, connections=conns), num_inputs=6, num_outputs=1)
    twin = port.clone_model()  # as the trainer builds it: the masks are still those of the graph
    twin.reinitialize_lecun(seed=3)
    coords = torch.rand((200, 6), generator=torch.Generator().manual_seed(1)) * 2.0 - 1.0
    counts = count_maps(field_maps(twin, coords))
    assert counts["own"] == counts["slots"] == 5

"""Track 3: sparse networks that were not evolved, their edits, and the rule by which they are read."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import yaml
from test_track3_learned_channels import C, _dataset, _router

from efe_picbreeder.cppn.genome import ConnGene, Genome
from llm_efe_picbreeder.diagnostics.layerize_dag import DifferentiableDAG, LayerizedDAG
from llm_efe_picbreeder.substrates.track3_shared_bridge import shared_concept_router as scr

PKG_ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1, 2, 3, 4, 5]


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    name = "_run_track3_unevolved_sparse"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / "run_track3_unevolved_sparse.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _configs(runner: ModuleType) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = yaml.safe_load(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    base = yaml.safe_load((runner.DEFAULT_CONFIG.parent / cfg["inputs"]["equal_learning_config"]).read_text(encoding="utf-8"))
    return cfg, base


def _outputs(genome: Genome, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return DifferentiableDAG(genome, output_mode="sigmoid", device="cpu")(x)


# --- Networks -----------------------------------------------------------------------------------------------------------


def test_edges_off_the_paths_are_not_counted(runner: ModuleType) -> None:
    g = _router(set())
    n = len(g.connections)
    g.connections[n] = ConnGene(0, 2 * C + 1, 0.5, False, n)  # disabled
    dead = g.nodes[2 * C].clone()
    dead.id = 99
    g.nodes[99] = dead
    g.connections[n + 1] = ConnGene(0, 99, 0.5, True, n + 1)  # leads to no output
    assert len(runner.genome_edges(g)) == 2 * C
    assert runner.active_hidden(g) == [2 * C + c for c in range(C)]


@pytest.mark.parametrize("count", [3, 7, 12])
def test_pruning_keeps_connections_on_paths_and_the_genome_computes_the_same(runner: ModuleType, count: int) -> None:
    x = _dataset().x_train
    net = runner.PrunableDAG(C, [3, 1, 3, 2], [0] * C, seed=count)
    assert int(net.mask.sum()) == 4 * C + 6 + C * (C + 4)  # every connection that the order allows
    net.prune(count, x)
    edges = net.edges()
    assert 0 < len(edges) <= count
    assert runner.on_path_edges(edges, range(C), range(C + 4, 2 * C + 4)) == edges
    g = net.to_genome(list(range(C)), list(range(C, 2 * C)))
    assert len(runner.genome_edges(g)) == len(edges)
    with torch.no_grad():
        assert torch.allclose(net(x), _outputs(g, x), atol=1e-6)


def test_pruning_takes_the_strongest_connections(runner: ModuleType) -> None:
    x = _dataset().x_train
    net = runner.PrunableDAG(C, [], [0] * C, seed=0)
    with torch.no_grad():
        net.weights.fill_(0.01)
        for c in range(C):
            net.weights[c, c] = 1.0 + c
    net.prune(4, x)
    assert net.edges() == [(c, C + c) for c in range(2, C)]


def test_a_pruned_network_has_no_more_parts_than_the_router(runner: ModuleType) -> None:
    ds, g = _dataset(), _router(set())
    p = {"lr": 0.01, "dense_steps": 3, "rounds": 2, "steps_per_round": 2}
    target = _outputs(g, ds.x_train)
    a, b, other = (runner.pruned_genome(g, ds.x_train, target, s, p) for s in (5, 5, 6))
    assert a.to_dict() == b.to_dict() and a.to_dict() != other.to_dict()  # the seed fixes the network
    assert 0 < len(runner.genome_edges(a)) <= len(runner.genome_edges(g))
    assert len(runner.active_hidden(a)) <= len(runner.active_hidden(g))


def test_same_wiring_keeps_the_graph_and_returns_the_trained_weights(runner: ModuleType) -> None:
    ds, g = _dataset(), _router(set())
    target = _outputs(g, ds.x_train)
    cfg = {"training": {"steps": 3, "lr": 0.01, "max_restarts": 2, "polish_steps": 0}}
    new, parity = runner.make_network(runner.SAME_WIRING, g, ds.x_train, target, 7, cfg)
    assert runner.genome_edges(new) == runner.genome_edges(g)
    assert [c.weight for c in new.connections.values()] != [c.weight for c in g.connections.values()]
    assert g.to_dict() == _router(set()).to_dict()  # the router itself is not changed
    r2 = scr.compute_per_concept_r2(_outputs(new, ds.x_train), target).tolist()
    assert r2 == pytest.approx(parity["per_concept_r2"], abs=1e-5)


# --- Edits --------------------------------------------------------------------------------------------------------------


def test_a_concept_without_a_shared_unit_cannot_change(runner: ModuleType) -> None:
    ds, g = _dataset(), _router(set(), skip=True)
    lay = LayerizedDAG(g, num_inputs=C, num_outputs=C, output_mode="sigmoid")
    edits = scr.prepare_shared_bridge_edits(g, lay, ds, seed=0)
    others = [c for c in edits.learned if c not in edits.edit3_slots]
    assert others and runner.shared_units(g, edits.edit3_slots, others) == {c: 0 for c in others}
    points = runner.sweep(g, ds, edits, {"lrs_adam": [0.02], "steps": [3]})
    assert points[0]["interference_learned"] == 0.0 and points[0]["adaptation"] > 0.0

    n = len(g.connections)
    g.connections[n] = ConnGene(2 * C + edits.edit3_slots[0], C + others[0], 0.5, True, n)  # one unit feeds both
    assert runner.shared_units(g, edits.edit3_slots, others)[others[0]] == 1
    assert runner.sweep(g, ds, edits, {"lrs_adam": [0.02], "steps": [3]})[0]["interference_learned"] > 0.0


def test_a_unit_without_an_input_is_shared_too(runner: ModuleType) -> None:
    ds, g = _dataset(), _router(set())
    lay = LayerizedDAG(g, num_inputs=C, num_outputs=C, output_mode="sigmoid")
    edits = scr.prepare_shared_bridge_edits(g, lay, ds, seed=0)
    other = next(c for c in edits.learned if c not in edits.edit3_slots)
    bias = g.nodes[2 * C].clone()
    bias.id, bias.bias = 99, 1.0
    g.nodes[99] = bias
    for out in (edits.edit3_slots[0], other):
        n = len(g.connections)
        g.connections[n] = ConnGene(99, C + out, 0.1, True, n)
    assert len(runner.genome_edges(g)) == 2 * C and len(runner.genome_edges(g, "reaching_output")) == 2 * C + 2
    assert 99 in runner.active_hidden(g, "reaching_output") and 99 not in runner.active_hidden(g)
    assert runner.shared_units(g, edits.edit3_slots, [other]) == {other: 1}
    assert runner.sweep(g, ds, edits, {"lrs_adam": [0.02], "steps": [3]})[0]["interference_learned"] > 0.0
    with pytest.raises(ValueError, match="unknown count"):
        runner.genome_edges(g, "all")


def _stored(runner: ModuleType, ds: Any, base: dict[str, Any], seed: int) -> dict[str, Any]:
    """A run in the form of the equal-learning script, with its sweep made by the shared functions."""
    router, direct = _router({0}), _router({1})
    lay = LayerizedDAG(router, num_inputs=C, num_outputs=C, output_mode="sigmoid")
    lora = scr.SharedDenseMLPTwin([C, 5, C], activation="tanh", output_mode="sigmoid", seed=0)
    ma = base["audit"]["matched_adaptation"]
    out = scr.run_shared_bridge_adaptation_sweep(
        router, direct, lay, lay.clone_model(), lora, ds, lrs_adam=ma["lrs_adam"], lrs_sgd=[], step_grid=ma["steps"], lora_rank=2, seed=seed,
        xor_on_learned_channels=True, edits={"compat_seq3": ["adam"]},
    )
    fg = {"learned_r2_min": out["learned_r2_min"], "learned_slots_both_arms": out["learned_slots_both_arms"], "seq3_slots": out["seq3_slots"]}
    return {"seed": seed, "genomes": {"efe_modular_router": router.to_dict(), "direct_multitask_neat": direct.to_dict()}, "forgetting": fg, "adaptation_sweep": out}


def test_one_seed_from_the_networks_to_the_report(runner: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _dataset()
    monkeypatch.setattr(runner.scr, "build_seed_bridge_dataset", lambda *a, **k: ds)
    cfg, base = runner.dry_run_config(*_configs(runner))
    stored = json.loads(json.dumps(_stored(runner, ds, base, 1)))
    run = runner.run_seed(1, cfg, base, stored, {}, Path("."))
    assert [n["kind"] for n in run["networks"]] == [runner.ROUTER, runner.PRUNED, runner.SAME_WIRING]
    assert all(ok for _, ok, _ in runner.check_router(run, stored))
    for n in run["networks"][1:]:
        assert n["admitted"] == (not n["unlearned"])
        assert bool(n["points"]) == n["admitted"]  # a network that has not learned the concepts is not edited

    result = runner.analyze([run], {1: stored})
    assert result["all_checks_hold"] and result["conclusion"].startswith("open")  # one seed decides nothing
    assert "genome" not in result["networks"][1]
    assert "Networks" in runner.report(json.loads(json.dumps(runner.equal.phase7._json_sanitize(result))))

    off = copy.deepcopy(run)
    off["networks"][0]["points"][0]["adaptation"] += 0.1
    withheld = runner.analyze([off], {1: stored})
    assert not withheld["all_checks_hold"] and "conclusion" not in withheld
    assert "no result is read" in runner.report(withheld)


def test_a_network_that_has_learned_the_concepts_is_edited(runner: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _dataset()
    monkeypatch.setattr(runner.scr, "build_seed_bridge_dataset", lambda *a, **k: ds)
    cfg, base = runner.dry_run_config(*_configs(runner))
    cfg["networks"]["admit_r2"] = 0.5
    cfg["pruning"].update(lr=0.03, dense_steps=150, steps_per_round=50)
    cfg["training"].update(lr=0.03, steps=300)
    run = runner.run_seed(1, cfg, base, _stored(runner, ds, base, 1), {}, Path("."))
    pruned = run["networks"][1]
    assert pruned["admitted"] and pruned["r2_to_router_learned"] >= 0.5
    assert [(p["lr"], p["steps"]) for p in pruned["points"]] == [(0.005, 1), (0.005, 2)]
    assert all(math.isfinite(p["interference_learned"]) and p["adaptation"] > 0.0 for p in pruned["points"])


# --- Reading rule -------------------------------------------------------------------------------------------------------


def test_ratios_are_averaged_over_networks_and_floored(runner: ModuleType) -> None:
    low = {s: [0.0] for s in SEEDS}
    high = {s: [1e-4, 1e-2] for s in SEEDS}
    high[5] = [1e-3, math.nan]  # a network that never learns the share is left out
    out = runner.compare(low, high)
    assert out["log10_ratio"] == pytest.approx({str(s): 3.0 for s in SEEDS})  # 1e-3 against the floor of 1e-6
    assert out["lower_shown"] and not out["higher_shown"]
    assert runner.compare(high, low)["higher_shown"]


def test_a_difference_needs_every_seed_and_five_of_them(runner: ModuleType) -> None:
    low, high = {s: [1e-4] for s in SEEDS}, {s: [1e-3 * s] for s in SEEDS}
    assert runner.compare(low, high)["lower_shown"]
    assert not runner.compare(low, {**high, 3: [1e-4]})["lower_shown"]  # a tie
    assert not runner.compare({s: low[s] for s in SEEDS[:4]}, high)["lower_shown"]
    assert runner.compare(low, {**high, 3: []})["n"] == 4
    assert runner.compare({1: [1e-4]}, high)["n"] == 1


@pytest.mark.parametrize(
    ("router_lower", "pruned_lower", "expected"),
    [(True, True, "the router changes less"), (False, True, "sparse networks that were not evolved change less"), (False, False, "open")],
)
def test_the_conclusion_follows_the_two_comparisons(runner: ModuleType, router_lower: bool, pruned_lower: bool, expected: str) -> None:
    def both(shown: bool) -> dict[str, dict[str, bool]]:
        return {r: {"lower_shown": shown} for r in runner.RULES}

    assert runner.conclusion(both(router_lower), both(pruned_lower)).startswith(expected)
    if router_lower:  # one interpolation rule alone is not enough
        assert not runner.conclusion({"power": {"lower_shown": True}, "linear": {"lower_shown": False}}, both(pruned_lower)).startswith("the router")


def test_the_config_trains_like_the_dense_twin(runner: ModuleType) -> None:
    cfg, base = _configs(runner)
    audit, t = base["audit"], cfg["training"]
    assert (t["steps"], t["lr"], t["max_restarts"], t["polish_steps"]) == (audit["twin_steps"], audit["twin_lr"], audit["twin_max_restarts"], audit["twin_polish_steps"])
    assert cfg["experiment"]["workers"] * cfg["experiment"]["threads_per_worker"] <= 8
    assert cfg["experiment"]["output_dir"] != base["experiment"]["output_dir"]
    variant = yaml.safe_load(runner.DEFAULT_CONFIG.with_name("track3_unevolved_sparse_all_connections.yaml").read_text(encoding="utf-8"))
    assert variant["pruning"].pop("count") == "reaching_output"
    assert {k for k in cfg if cfg[k] != variant[k]} == {"experiment", "networks"}
    assert variant["experiment"]["output_dir"] != cfg["experiment"]["output_dir"]

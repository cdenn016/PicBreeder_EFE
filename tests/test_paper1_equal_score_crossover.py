"""Crossover of parents with equal scores: the two rules, the runs that select them, and the replay without pictures.

Populations have at most ten genomes and pictures 16 pixels; a pixel encoder stands in for the image model.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, ExperimentConfig, NEATConfig, load_config, save_config
from efe_picbreeder.cppn import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind, create_initial_genome, reproduce_population
from efe_picbreeder.cppn.neat import crossover
from efe_picbreeder.diagnostics.selection_growth_factorial import population_from_base, random_sparse_dag
from efe_picbreeder.diagnostics.selector_ufr import parse_args_with_config
from efe_picbreeder.encoder import PixelEncoder

ROOT = Path(__file__).resolve().parents[1]
RERUNS = ROOT / "configs" / "reruns"


def _load(name: str) -> ModuleType:
    """Import a script without letting it set more than two threads."""
    argv, sys.argv = sys.argv, [name, "--num-threads", "2"]
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    torch.set_num_threads(2)
    return module


# --- the operator ----------------------------------------------------------------------------------------------------

def _parent(genome_id: int, hidden: int, first_gene: int) -> Genome:
    """Inputs 0 to 3 and outputs 4 to 6, the matching gene 0 -> 4, and one hidden node of its own with two genes."""
    nodes = {i: NodeGene(id=i, kind=NodeKind.INPUT if i < 4 else NodeKind.OUTPUT, activation_id=0) for i in range(7)}
    nodes[hidden] = NodeGene(id=hidden, kind=NodeKind.HIDDEN, activation_id=0)
    links = {0: (0, 4), first_gene: (1, hidden), first_gene + 1: (hidden, 5)}
    return Genome(genome_id=genome_id, nodes=nodes, connections={k: ConnGene(a, b, 1.0 + genome_id, True, k) for k, (a, b) in links.items()})


ONE, TWO = _parent(1, hidden=7, first_gene=1), _parent(2, hidden=8, first_gene=3)


def _signature(g: Genome) -> tuple[Any, ...]:
    return (sorted((n.id, n.activation_id, n.bias) for n in g.nodes.values()),
            sorted((k, c.in_id, c.out_id, c.weight, c.enabled) for k, c in g.connections.items()))


def test_one_random_parent_supplies_the_unmatched_genes_of_equal_parents() -> None:
    rng, tracker = random.Random(0), InnovationTracker(initial_node_id=9)
    from_one = 0
    for _ in range(400):
        child = crossover(ONE, TWO, 0.0, 0.0, tracker, rng, tie_inherits_both=False)
        assert set(child.connections) in ({0, 1, 2}, {0, 3, 4})
        from_one += set(child.connections) == {0, 1, 2}
    assert 150 < from_one < 250  # either parent, with probability one half
    union = crossover(ONE, TWO, 0.0, 0.0, tracker, rng)
    assert set(union.connections) == {0, 1, 2, 3, 4} and {7, 8} <= set(union.nodes)


def test_the_one_parent_rule_is_the_operator_of_unequal_scores_after_one_draw() -> None:
    for seed in range(20):
        rng, reference = random.Random(seed), random.Random(seed)
        child = crossover(ONE, TWO, 0.5, 0.5, InnovationTracker(9), rng, tie_inherits_both=False)
        winner_is_one = reference.random() < 0.5
        expected = crossover(ONE, TWO, float(winner_is_one), float(not winner_is_one), InnovationTracker(9), reference)
        assert _signature(child) == _signature(expected) and rng.random() == reference.random()


@pytest.mark.parametrize("scores", [(1.0, 0.0), (0.0, 1.0)])
def test_the_rule_does_not_act_on_unequal_scores(scores: tuple[float, float]) -> None:
    children = [crossover(ONE, TWO, *scores, InnovationTracker(9), random.Random(3), tie_inherits_both=rule) for rule in (True, False)]
    assert _signature(children[0]) == _signature(children[1])


# --- the configuration -----------------------------------------------------------------------------------------------

def test_the_default_is_the_stored_rule_and_the_option_survives_a_file(tmp_path: Path) -> None:
    cfg = ExperimentConfig()
    assert cfg.neat.tie_inherits_both is True
    cfg.neat.tie_inherits_both = False
    save_config(cfg, tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml").neat.tie_inherits_both is False


def test_new_fields_enter_a_stored_config_only_with_a_new_value() -> None:
    """The fingerprints of stored runs hash the whole config, so a new field must not appear with their value."""
    from efe_picbreeder.config import _LATER_FIELDS

    cfg = ExperimentConfig()
    full, written = asdict(cfg), cfg.to_dict()
    for section, name, stored in _LATER_FIELDS:
        assert name not in written[section] and full[section].pop(name) == stored
    assert written == full
    phase10 = _load("run_phase10_ablation")
    regime = phase10.REGIMES[0]
    before = phase10._compute_run_config_fingerprint(cfg, regime)
    for section, name, stored in _LATER_FIELDS:
        changed = ExperimentConfig()
        setattr(getattr(changed, section), name, not stored)
        assert changed.to_dict()[section][name] is (not stored)
        # the fingerprint of a run leaves out the diagnostics, which change no part of the evolution
        assert (phase10._compute_run_config_fingerprint(changed, regime) != before) is (section != "diagnostics")


def _grow(rule: bool, seed: int, generations: int = 60) -> float:
    """Mean nodes after a few generations of equal scores."""
    cppn, neat = CPPNConfig(), NEATConfig(tie_inherits_both=rule)
    rng, tracker = random.Random(seed), InnovationTracker(initial_node_id=7)
    population = [create_initial_genome(cppn, tracker, rng) for _ in range(10)]
    for _ in range(generations):
        population = reproduce_population(population, [0.0] * 10, rng.sample(range(10), 4), 10, neat, cppn, tracker, rng)
    return sum(len(g.nodes) for g in population) / 10


def test_reproduction_follows_the_config() -> None:
    both, one = (sum(_grow(rule, s) for s in range(4)) / 4 for rule in (True, False))
    assert both > 1.5 * one


# --- the factorial ---------------------------------------------------------------------------------------------------

def test_only_the_growing_cell_with_random_parents_takes_the_rule() -> None:
    mod = _load("run_selection_growth_factorial")
    base = mod.base_config("rgb")
    cells = [c for c in mod.CELLS if not c.startswith("R-")]
    for argv, changed in ([], set()), (["--drift-crossover", "one_parent"], {"G-DRIFT"}):
        args = mod.build_parser().parse_args(argv)
        assert {c for c in cells if not mod.cell_config(c, base, args, 1).neat.tie_inherits_both} == changed
    assert base.neat.tie_inherits_both


def _evolve_one_topology(neat: NEATConfig) -> list[Genome]:
    """Eight genomes that start from one random graph, after five generations of equal scores."""
    cppn, rng, tracker = CPPNConfig(), random.Random(2), InnovationTracker(initial_node_id=7)
    population = population_from_base(random_sparse_dag(cppn, tracker, rng, num_hidden=4, num_conns=14), 8, cppn, tracker, rng)
    for _ in range(5):
        population = reproduce_population(population, [0.0] * 8, [0, 1, 2], 8, neat, cppn, tracker, rng)
    return population


def test_the_option_leaves_the_networks_of_the_fixed_topology_cell_as_they_were() -> None:
    mod = _load("run_selection_growth_factorial")
    base = mod.base_config("rgb")
    neat = [mod.cell_config("F-DRIFT", base, mod.build_parser().parse_args(["--drift-crossover", rule]), 2).neat for rule in ("both", "one_parent")]
    both, one = ([_signature(g) for g in _evolve_one_topology(n)] for n in neat)
    assert both == one  # weights, biases and activations included
    neat[1].tie_inherits_both = False
    other = _evolve_one_topology(neat[1])
    assert [_signature(g) for g in other] != both  # the rule itself would draw other weights
    assert len({tuple(sorted(g.connections)) for g in other}) == 1  # and no gene belongs to only one genome


def test_matched_graphs_with_another_connection_count_are_named() -> None:
    mod = _load("run_selection_growth_factorial")
    genome = lambda i, conns: {"genome_id": i, "num_enabled_conns": conns}
    cells = {"G-FG": {"audits": [genome(5, 13), genome(6, 20)]}, "G-DRIFT": {"audits": [genome(5, 30)]},
             "R-MATCHED": {"matched_to": [{"cell": "G-FG", "genome_id": 5}, {"cell": "G-FG", "genome_id": 6}, {"cell": "G-DRIFT", "genome_id": 5}],
                           "audits": [genome(0, 14), genome(1, 20), genome(2, 30)]}}
    assert mod.other_connection_counts(cells) == [{"cell": "G-FG", "genome_id": 5, "genome_connections": 13, "graph_connections": 14}]
    assert mod.other_connection_counts({"G-FG": cells["G-FG"]}) == []


def _factorial_args(name: str) -> Any:
    mod = _load("run_selection_growth_factorial")
    return mod, parse_args_with_config(mod.build_parser(), ["--config", str(RERUNS / f"{name}.yaml")])


def test_the_factorial_reruns_select_the_intended_rule_and_their_own_folders() -> None:
    mod, new = _factorial_args("selection_growth_factorial_rgb_one_parent")
    stored = mod.build_parser().parse_args(["--seed-preset", "dev5_plus_fresh5"])
    _, slow = _factorial_args("selection_growth_factorial_rgb_lr1e-4")
    changed = {k for k, v in vars(new).items() if k != "config" and v != getattr(slow, k)}
    assert changed == {"output_dir", "cells", "drift_crossover"}  # every other setting is that of the run it is compared with
    assert new.cells == ["G-DRIFT", "R-MATCHED"] and new.drift_crossover == "one_parent"
    _, hsv = _factorial_args("selection_growth_factorial_hsv")
    assert (hsv.drift_crossover, hsv.color_mode, slow.drift_crossover) == ("one_parent", "hsv", "both")
    assert set(hsv.cells) == set(mod.CELLS)
    assert len({a.output_dir for a in (new, hsv, slow, stored)}) == 4


SMALL = ("--generations", "4", "--pop-size", "6", "--num-parents", "3")


def test_the_drift_rerun_starts_reaches_the_rule_and_equals_its_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load("run_selection_growth_factorial")
    monkeypatch.setattr("efe_picbreeder.encoder.DINOv2Encoder", lambda **kw: PixelEncoder(target_size=8))
    out = tmp_path / "selection_growth_factorial_rgb_one_parent"
    argv = ["--config", str(RERUNS / "selection_growth_factorial_rgb_one_parent.yaml"), "--output-dir", str(out), "--seed-preset", "dev5",
            "--pilot", *SMALL, "--render-size", "16", "--genomes-per-cell", "2", "--num-sweeps", "2", "--forget-steps", "1", "--num-threads", "2"]
    mod.main(argv)
    stored = json.loads((out / "pilot.json").read_text(encoding="utf-8"))
    run = out / "runs" / "G-DRIFT_seed42"
    assert json.loads((run / "config.json").read_text(encoding="utf-8"))["neat"]["tie_inherits_both"] is False
    assert stored["protocol"]["drift_crossover"] == "one_parent" and set(stored["records"]["42"]) == {"G-DRIFT", "R-MATCHED"}
    assert stored["matched_graphs"]["graphs"] == len(stored["records"]["42"]["R-MATCHED"]["audits"]) == 2
    assert "matched random graphs have another connection count" in capsys.readouterr().out
    for cell in stored["records"]["42"].values():  # each audited network is stored, so that a probe can be repeated on it
        for a in cell["audits"]:
            assert len(Genome.from_dict(a["genome"]).hidden_ids()) == a["num_hidden_nodes"]
    with pytest.raises(SystemExit, match="holds a finished run"):
        mod.main(argv)

    replay = _load("replay_random_parents")
    table = replay.main(["--seeds", "42", "--copies", "eligible", "--rules", "one_parent", *SMALL, "--genomes-per-seed", "2", "--stored-dir", str(tmp_path)])
    row = table["rows"][0]
    assert row["runs_compared"] == 1 and row["largest_difference_from_runs"] == 0.0
    assert row["per_seed"][0]["matched_genome_ids"] == [a["genome_id"] for a in stored["records"]["42"]["G-DRIFT"]["audits"]]


def test_the_color_mode_does_not_enter_the_evolution_under_random_parents() -> None:
    mod, replay = _load("run_selection_growth_factorial"), _load("replay_random_parents")
    args = mod.build_parser().parse_args(["--drift-crossover", "one_parent", *SMALL])
    runs = [replay.replay(mod.cell_config("G-DRIFT", mod.base_config(mode), args, 5), False) for mode in ("rgb", "hsv")]
    assert runs[0][0] == runs[1][0]
    assert [_signature(g) for g, _, _ in runs[0][1]] == [_signature(g) for g, _, _ in runs[1][1]]


def _summary(offset: float, cells: tuple[str, ...]) -> dict[str, Any]:
    """Two seeds with one audit per cell; ``R-MATCHED`` holds one graph for each growth cell present."""
    def audit(i: int, value: float) -> dict[str, Any]:
        return {"genome_id": i, "num_hidden_nodes": 5, "num_enabled_conns": 14, "layerize_fp32_sensitivity": 0.0,
                "evolved": {m: value for m in ("novel_map_fraction_active", "pca_active_hidden_sym_energy", "novel_map_fraction", "num_novel_maps",
                                               "raw_hidden_sym_energy", "raw_active_hidden_sym_energy", "col_sweep_sym_preservation", "dense_forget_held_out_mse")}}
    records = {}
    for s in (1, 2):
        row: dict[str, Any] = {c: {"audits": [audit(i, offset + 0.1 * i + 0.01 * s)]} for i, c in enumerate(cells)}
        growth = [c for c in cells if c.startswith("G-")]
        row["R-MATCHED"] = {"matched_to": [{"cell": c, "genome_id": 0} for c in growth], "audits": [audit(i, offset + 0.5 + 0.1 * i) for i, _ in enumerate(growth)]}
        records[str(s)] = row
    return {"records": records}


def test_the_analysis_takes_single_cells_from_a_second_run(tmp_path: Path) -> None:
    mod = _load("analyze_selection_growth_factorial")
    whole = _summary(0.0, ("G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT"))
    drift = _summary(3.0, ("G-DRIFT",))
    before, after = mod.analyze(whole), mod.analyze(whole, drift)
    metric = "novel_map_fraction_active"
    moved = {c for c, v in after["cell_means"][metric].items() if v != before["cell_means"][metric][c]}
    assert moved == {"G-DRIFT", "R-MATCHED[G-DRIFT]"} == set(after["replaced_cells"])
    assert after["cell_means"][metric]["G-DRIFT"] == pytest.approx(3.015) and "replaced_cells" not in before
    del drift["records"]["2"]
    with pytest.raises(ValueError, match="different seeds"):
        mod.analyze(whole, drift)
    with pytest.raises(SystemExit):  # the default output holds the analysis of the registered run
        mod.main(["--replace-cells", str(tmp_path / "x.json")])


def _with_paths(summary: dict[str, Any], cells: dict[str, tuple[float, float]], steps: int = 150) -> dict[str, Any]:
    """Give every audit the errors of a run that learns at a rate and forgets a cost per learned share, both by cell."""
    for row in summary["records"].values():
        audits = [(c, a) for c, rec in row.items() for a in rec["audits"]]
        for cell, a in audits:
            rate, cost = cells.get(cell, (1.0, 0.004))
            left = [max(0.0, 1.0 - rate * t / steps) for t in range(steps + 1)]
            a["evolved"] |= {"dense_forget_in_mask_mse_path": [0.01 * v for v in left], "dense_forget_held_out_mse_path": [cost * (1.0 - v) for v in left],
                             "dense_forget_held_out_mse": cost * (1.0 - left[-1]), "dense_forget_in_mask_adaptation_ratio": left[-1]}
    return summary


def test_the_analysis_script_prints_the_whole_result_of_a_run_with_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load("analyze_selection_growth_factorial")
    cells = ("G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT")
    src = tmp_path / "summary.json"
    printed = []
    for summary in (_summary(0.0, cells), _with_paths(_summary(0.0, cells), {"F-DRIFT": (0.1, 0.004)})):
        src.write_text(json.dumps(summary), encoding="utf-8")
        mod.main(["--summary", str(src), "--output", str(tmp_path / "analysis.json")])
        printed.append(capsys.readouterr().out)
    for out in printed:  # both equivalence verdicts, whether the errors of every step are stored or not
        assert all(any(ln.startswith(f"verdict {s}") for ln in out.splitlines()) for s in ("S3", "S4"))
    assert "networks whose in-mask error fell to" not in printed[0] and printed[1].count("networks whose in-mask error fell to") == 3
    assert "fewer than two seeds with networks of both cells there; missing ranked last: lower 2" in printed[1]


def test_networks_that_learned_less_do_not_count_as_forgetting_less() -> None:
    mod = _load("analyze_selection_growth_factorial")
    cells = ("G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT")
    plain = mod.analyze(_summary(0.0, cells))
    assert "matched_forgetting" not in plain and set(plain["secondary"]) == set(mod.SECONDARY_METRICS)
    out = mod.analyze(_with_paths(_summary(0.0, cells), {"G-EFE": (0.3, 0.004), "F-DRIFT": (0.1, 0.004)}))
    s1 = "S1: G-EFE < G-DRIFT"
    assert out["secondary"]["dense_forget_held_out_mse"][s1]["mean_diff"] == pytest.approx(0.004 * (0.3 - 1.0))  # looks like less forgetting
    at = out["secondary"]["dense_forget_held_out_mse_at_0.75"][s1]
    assert at["mean_diff"] == pytest.approx(0.0, abs=0.004 / 150)  # the same forgetting for the same edit
    block = out["matched_forgetting"]["0.75"]
    assert block["reached_per_cell"]["F-DRIFT"] == {"networks": 2, "reached": 0} and block["reached_per_cell"]["G-EFE"]["reached"] == 2
    last = block["contrasts_missing_ranked_last"]["S2: G-DRIFT < F-DRIFT"]
    assert (last["wins"], last["losses"], last["ties"], last["p_sign_two_sided"]) == (2, 0, 0, 0.5)
    assert out["primary_metrics"] == plain["primary_metrics"] and out["superiority"] == plain["superiority"]


def test_cells_of_runs_with_other_settings_or_without_paths_are_not_mixed() -> None:
    mod = _load("analyze_selection_growth_factorial")
    cells = ("G-EFE", "G-FG", "G-DRIFT", "F-EFE", "F-FG", "F-DRIFT", "R-CONSTRUCT")
    whole, drift = _summary(0.0, cells), _summary(3.0, ("G-DRIFT",))
    whole["protocol"], drift["protocol"] = {"forget_lr": 1e-4, "cells": list(cells)}, {"forget_lr": 1e-4, "cells": ["G-DRIFT"], "drift_crossover": "one_parent"}
    mod.analyze(whole, drift)
    drift["protocol"]["forget_lr"] = 3e-3
    with pytest.raises(ValueError, match="forget_lr"):
        mod.analyze(whole, drift)
    drift["protocol"]["forget_lr"] = 1e-4
    with pytest.raises(ValueError, match="only some audits"):
        mod.analyze(_with_paths(whole, {}), drift)


# --- the barred random runs ------------------------------------------------------------------------------------------

def test_the_barred_rerun_changes_the_rule_alone_and_equals_its_replay(tmp_path: Path) -> None:
    shift = _load("run_shift_penalty_control")
    args = parse_args_with_config(shift.build_parser(), ["--config", str(RERUNS / "uniform_random_barred_one_parent.yaml")])
    assert args.arms == ["uniform_random_barred_one_parent"] and args.seeds == shift.DEFAULT_SEEDS
    assert args.output_dir == "outputs/paper1/uniform_random_barred_one_parent_10seed"
    size = dict(pop_size=8, num_parents=3, generations=5, render_size=16)
    old, new = (asdict(shift.build_cfg(shift.ARMS[a], 3, **size)) for a in ("uniform_random_barred", args.arms[0]))
    assert (old["neat"].pop("tie_inherits_both"), new["neat"].pop("tie_inherits_both")) == (True, False)
    assert new["diagnostics"].pop("exp_name") != old["diagnostics"].pop("exp_name") and old == new

    out = tmp_path / "uniform_random_barred_one_parent_10seed"
    run = dict(size, render_size=112, resume=False, aa_chunk_size=4)
    shift.run_one(shift.ARMS[args.arms[0]], 3, PixelEncoder(target_size=2, normalize=True), out, **run)
    replay = _load("replay_random_parents")
    table = replay.main(["--seeds", "3", "--copies", "barred", "--rules", "one_parent", "--generations", "5", "--pop-size", "8", "--num-parents", "3",
                         "--genomes-per-seed", "2", "--stored-dir", str(tmp_path), "--output", str(tmp_path / "table.json")])
    assert table["rows"][0]["runs_compared"] == 1 and table["rows"][0]["largest_difference_from_runs"] == 0.0
    assert json.loads((tmp_path / "table.json").read_text(encoding="utf-8"))["rows"][0]["rule"] == "one_parent"
    with pytest.raises(SystemExit, match="exists"):
        replay.main(["--output", str(tmp_path / "table.json")])


def test_the_shift_script_needs_an_arm(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    shift = _load("run_shift_penalty_control")
    monkeypatch.setattr(sys, "argv", ["run", "--num-threads", "2"])
    with pytest.raises(SystemExit):
        shift.main()
    assert "name the arms" in capsys.readouterr().err

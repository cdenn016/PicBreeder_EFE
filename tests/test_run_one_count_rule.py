"""The script of run M3 on made-up networks: readings, gaps, the checks and one small run from stored files.

No archive network, no checkpoint and no model is loaded.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, InnovationTracker, NodeGene, NodeKind, create_initial_genome
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, extract_layer_maps_and_pca

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_run_one_count_rule", ROOT / "scripts" / "run_one_count_rule.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load()


def _counts(distinct: int, live: int) -> dict[str, int]:
    """Counts of a graph whose units are all its own, with the same numbers at both thresholds."""
    out = {"slots": live, "own": live, "relay": 0}
    for label in ("1e-4", "1e-3"):
        out.update({f"distinct_{label}": distinct, f"live_slots_{label}": live, f"live_own_{label}": live, f"live_relay_{label}": 0})
    return out


def test_a_row_says_whether_the_recount_returns_the_stored_values() -> None:
    assert mod.row("bred", "a", "network", _counts(1, 4), {"own_all_1e-4": 0.25})["reproduced"]
    assert not mod.row("bred", "a", "network", _counts(1, 4), {"own_all_1e-4": 0.5})["reproduced"]
    assert mod.row("bred", "a", "network", _counts(0, 0), {"own_live_1e-3": None})["reproduced"]


def test_the_twin_reading_takes_its_cases_in_order() -> None:
    above, across = {"ci95": [0.1, 0.3], "mean": 0.2}, {"ci95": [-0.1, 0.3], "mean": 0.1}
    assert mod.twin_reading(False, above, above).startswith("not read")
    assert mod.twin_reading(True, across, above).startswith("not shown: ")
    assert mod.twin_reading(True, above, {"mean": -0.01}).startswith("not shown for fitted twins")
    assert mod.twin_reading(True, above, above).startswith("shown")


def test_the_rewiring_reading() -> None:
    assert mod.rewiring_reading(True, {"ci95": [-0.2, -0.1]}) == "refuted"
    assert mod.rewiring_reading(True, {"ci95": [0.1, 0.2]}) == "supported"
    assert mod.rewiring_reading(True, {"ci95": [-0.1, 0.2]}) == "undecided"
    assert mod.rewiring_reading(False, {"ci95": [0.1, 0.2]}) == "not read"


def _text_rows(teacher: str, seed: int, shares_of: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
    """Network, SGD and ReLU rows of one elite: distinct maps out of ten live units."""
    rows = []
    for kind in ("evolved", "rewired"):
        net, twin = shares_of[kind]
        for group, distinct in (("network", net), ("sgd", twin), ("relu", twin)):
            rows.append(mod.row("text", f"{teacher}__s{seed}__e0__{kind}", group, _counts(distinct, 10), {},
                                teacher=teacher, seed=seed, elite=0, kind=kind, fit={"r2": 0.999, "psnr": 40.0}))
    return rows


def test_text_gaps_average_over_teachers_and_take_half_the_evolved_gap() -> None:
    teachers = ("a", "b")
    rows = []
    for seed, extra in ((1, 0), (2, 1)):
        rows += _text_rows("a", seed, {"evolved": (2, 8), "rewired": (4, 8 + extra)})  # gaps 0.6 and 0.4 (0.5)
        rows += _text_rows("b", seed, {"evolved": (4, 8), "rewired": (5, 8)})  # gaps 0.4 and 0.3
    out = mod.text_twin_gaps(rows, "sgd", "own_live_1e-3", teachers)
    assert out["seeds"] == [1, 2]
    assert out["gap"]["mean"] == pytest.approx(0.5)
    assert out["gap_rewired"] == pytest.approx((0.35 + 0.40) / 2)
    assert out["share_of_gap"] == pytest.approx(0.375 / 0.5)
    assert out["D"]["mean"] == pytest.approx(0.375 - 0.25)
    assert out["network"] == pytest.approx(0.3) and out["twin"] == pytest.approx(0.8)


def test_a_seed_without_one_teacher_is_left_out() -> None:
    rows = _text_rows("a", 1, {"evolved": (2, 8), "rewired": (4, 8)})
    rows += _text_rows("b", 1, {"evolved": (2, 8), "rewired": (4, 8)})
    rows += _text_rows("a", 2, {"evolved": (2, 8), "rewired": (4, 8)})
    assert mod.text_twin_gaps(rows, "sgd", "own_live_1e-3", ("a", "b"))["seeds"] == [1]


def test_check_2_allows_a_few_retrained_twins_to_differ() -> None:
    def twin(same: bool) -> dict[str, Any]:
        return mod.row("text", "u", "sgd", _counts(1, 2), {"slots_all_1e-4": 0.5 if same else 1.0})

    network = mod.row("text", "u", "network", _counts(1, 2), {"slots_all_1e-4": 0.5})
    found = {c["id"]: c for c in mod.checks({"text": [network] + [twin(True)] * 19 + [twin(False)]})}
    assert found["1 text"]["passed"] and found["2 retrained twins"]["passed"]
    found = {c["id"]: c for c in mod.checks({"text": [network] + [twin(True)] * 8 + [twin(False)] * 2})}
    assert not found["2 retrained twins"]["passed"]


def test_a_graph_without_a_hidden_unit_stored_as_zero_is_returned_only_when_asked() -> None:
    stored = {"slots_all_1e-4": 0.0, "own_all_1e-4": 0.0}
    empty = mod.row("text_nulls", "u", "redrawn", _counts(0, 0), stored)
    with_slots = mod.row("bred", "v", "network", {**_counts(0, 0), "slots": 3, "own": 3}, {"own_live_1e-3": 0.0})
    not_zero = mod.row("text_nulls", "w", "redrawn", _counts(0, 0), {"slots_all_1e-4": 0.5})
    assert not mod.checks({"text_nulls": [empty]})[0]["passed"]
    assert mod.checks({"text_nulls": [empty]}, empty_graphs_return_zero=True)[0]["passed"]
    for row in (with_slots, not_zero):
        assert not mod.checks({"text_nulls": [row]}, empty_graphs_return_zero=True)[0]["passed"]


def test_stored_rows_are_read_again_without_a_recount(tmp_path: Path) -> None:
    rows = [mod.row("bred", "a", "network", _counts(1, 4), {"own_all_1e-4": 0.25}),
            mod.row("bred", "a", "rewirings", _counts(0, 0), {"own_all_1e-4": 0.0})]
    out = tmp_path / "again"
    out.mkdir()
    (out / "rows_bred.json").write_text(json.dumps({"schema": mod.SCHEMA, "limit": 0, "rows": rows}), encoding="utf-8")
    argv = ["--root", str(tmp_path), "--output-dir", "again", "--stage", "analyze"]

    mod.main(argv)
    as_registered = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert not as_registered["checks"][0]["passed"] and not as_registered["empty_graphs_return_zero"]
    assert as_registered["without_a_share"] == {"bred": {"rewirings": 1}}
    assert "after the outcome" not in (out / "M3_REPORT.md").read_text(encoding="utf-8")
    record = json.loads((out / "provenance.json").read_text(encoding="utf-8"))["config"]
    assert record["stage"] == "analyze" and list(record["rows_sha256"]) == ["bred"]

    with pytest.raises(SystemExit, match="another --output-dir"):
        mod.main(argv + ["--empty-graphs-return-zero"])  # the registered reading is not written over

    other = tmp_path / "after"
    other.mkdir()
    (other / "rows_bred.json").write_bytes((out / "rows_bred.json").read_bytes())
    mod.main(["--root", str(tmp_path), "--output-dir", "after", "--stage", "analyze", "--empty-graphs-return-zero"])
    after = json.loads((other / "analysis.json").read_text(encoding="utf-8"))
    assert after["checks"][0]["passed"] and after["empty_graphs_return_zero"]
    assert json.loads((other / "provenance.json").read_text(encoding="utf-8"))["config"]["empty_graphs_return_zero"]
    text = (other / "M3_REPORT.md").read_text(encoding="utf-8")
    assert "after the outcome" in text and "bred rewirings 1" in text


def _made_up(seed: int, cfg: CPPNConfig) -> Genome:
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(cfg, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=0.8, add_conn_rate=0.9)
    for _ in range(12):
        mutate_genome(genome, neat_cfg, cfg, tracker, rng)
    return genome


def _write_bred(root: Path) -> None:
    """A sample of two made-up networks with one graph per arm and the audits their study would have stored."""
    cfg = CPPNConfig(render_size=112, init_hidden_nodes=3, color_mode="hsv")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    folder = root / "outputs" / "paper1" / "human_bred_control"
    (folder / "units").mkdir(parents=True)
    networks = []
    for n in range(2):
        genomes = {arm: _made_up(10 * n + k, cfg) for k, arm in enumerate(("network", "rewirings", "growths", "random_graphs"))}
        networks.append({"id": f"net_{n}", "genome": genomes["network"].to_dict(),
                         **{arm: [genomes[arm].to_dict()] for arm in ("rewirings", "growths", "random_graphs")}})
        audits = {}
        for arm, genome in genomes.items():
            report = extract_layer_maps_and_pca(LayerizedCPPN(genome, renderer), renderer)
            audits[arm] = [{"novel_map_fraction": report.novel_map_fraction}]
        (folder / "units" / f"net_{n}.json").write_text(json.dumps({"audits": audits}), encoding="utf-8")
    settings = {"cppn": dataclasses.asdict(cfg)}
    (folder / "sample.json").write_text(json.dumps({"settings": settings, "networks": networks}), encoding="utf-8")


def test_counts_and_analyzes_stored_networks_and_keeps_an_old_folder(tmp_path: Path) -> None:
    _write_bred(tmp_path)
    argv = ["--root", str(tmp_path), "--sets", "bred", "--num-threads", "4"]
    mod.main(argv)
    out = tmp_path / "outputs" / "paper1" / "m3_one_count_rule"
    rows = json.loads((out / "rows_bred.json").read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 8 and all(r["reproduced"] for r in rows)
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["checks"] == [{"id": "1 bred", "passed": True, "graphs": 8, "differ": 0, "first": []}]
    assert analysis["bred"]["growths"]["own_live_1e-3"]["difference"]["n"] == 2
    assert "own_live_1e-3" in (out / "M3_REPORT.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="--resume"):
        mod.main(argv)
    mod.main(argv + ["--resume"])


def test_a_text_unit_counts_each_network_and_the_twins_it_trains() -> None:
    from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
    from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import make_synthetic_teacher_dataset

    identity, tanh = 6, 3
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity) for i in range(6)}
    nodes[6] = NodeGene(6, NodeKind.OUTPUT, identity, bias=0.3)
    nodes[7] = NodeGene(7, NodeKind.HIDDEN, tanh, bias=0.2)
    nodes[8] = NodeGene(8, NodeKind.HIDDEN, 0, bias=-0.1)
    wiring = [(0, 7, 5.0), (7, 8, 2.0), (8, 6, 1.0), (7, 6, 0.7), (1, 6, 0.5)]
    conns = {k: ConnGene(u, v, w, True, k) for k, (u, v, w) in enumerate(wiring)}
    genome = Genome(genome_id=0, nodes=nodes, connections=conns)
    dataset = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3)
    port = LayerizedDAG(genome, num_inputs=6, num_outputs=1)
    counts = mod.count_maps(mod.field_maps(port, dataset.coords, genome))
    values = mod.shares(counts)
    node = {"genome": genome.to_dict(),
            "counts": {"share": values["slots_all_1e-4"], "share_without_pass_through": values["own_all_1e-4"]},
            "audit": {"maps_sgd": {"novel_map_fraction": -1.0}, "maps_relu": {"novel_map_fraction": -1.0}}}
    unit = {"teacher": "t", "seed": 7, "elites": [{"elite": 0, "evolved": node, "rewired": None}]}
    cfg = {"audit": {"twin_steps": 5, "twin_max_restarts": 0, "twin_polish_steps": 0}}
    rows = mod.text_unit(cfg, unit, dataset)
    assert [r["group"] for r in rows] == ["network", "sgd", "relu"]
    assert rows[0]["reproduced"] and rows[0]["counts"] == counts
    assert rows[1]["counts"]["own"] == rows[1]["counts"]["slots"] == counts["slots"]
    assert all(math.isfinite(rows[k]["fit"]["r2"]) for k in (1, 2))

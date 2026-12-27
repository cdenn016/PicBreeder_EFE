"""Corrections to the measurements and reports of Track 1 (phase 1) and Track 3 (phase 7).

Hand-built genomes, synthetic data and made-up values only. No language model, SAE or stored run is read.
"""

from __future__ import annotations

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

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from llm_efe_picbreeder.diagnostics.h4_gates import score_h4_gates
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.diagnostics.ufr_suite import analyze_hidden_maps_and_pca
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
    Track1CircuitEvaluator,
    Track1EvolutionConfig,
    Track1FieldScorer,
    make_synthetic_teacher_dataset,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import (
    SharedDenseMLPTwin,
    analyze_router_modularity_and_maps,
    build_behavioral_parity_twins,
    compute_functional_jacobian_modularity,
    make_synthetic_bridge_dataset,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import shared_concept_router as scr

PKG_ROOT = Path(__file__).resolve().parents[1]
IDENTITY, TANH, SIGMOID = (TRACK1_ACTIVATION_NAME_TO_ID[a] for a in ("identity", "tanh", "sigmoid"))
NAN = float("nan")


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_corrections_{name}", PKG_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def phase1() -> ModuleType:
    return _load_script("run_phase1_track1_ufr")


@pytest.fixture(scope="module")
def phase7() -> ModuleType:
    return _load_script("run_phase7_shared_bridge")


def _genome(num_in: int, num_out: int, hidden: dict[int, int], edges: list[tuple[int, int, float]], out_bias: float = 0.0) -> Genome:
    """Inputs ``0 .. num_in - 1``, then identity outputs, then hidden nodes ``id -> activation``."""
    nodes = {i: NodeGene(i, NodeKind.INPUT, IDENTITY, 0.0) for i in range(num_in)}
    nodes.update({num_in + o: NodeGene(num_in + o, NodeKind.OUTPUT, IDENTITY, out_bias) for o in range(num_out)})
    nodes.update({h: NodeGene(h, NodeKind.HIDDEN, a, 0.0) for h, a in hidden.items()})
    return Genome(0, nodes, {k: ConnGene(u, v, w, True, k) for k, (u, v, w) in enumerate(edges)})


# --- functional modularity: which hidden units count ----------------------------------------------


def _router() -> Genome:
    """Outputs 3 and 5 at depth 2 and output 4 at depth 3; node 6 feeds two outputs."""
    edges = [(0, 6, 1.0), (1, 7, 1.2), (7, 8, 0.9), (2, 9, 1.1), (6, 3, 0.8), (6, 5, 0.7), (8, 4, 1.0), (9, 5, 0.6)]
    return _genome(3, 3, {6: TANH, 7: TANH, 8: TANH, 9: TANH}, edges)


def _counted_rows(monkeypatch: pytest.MonkeyPatch, model: Any, x: torch.Tensor, **kwargs: Any) -> int:
    """Number of hidden units that enter the functional modularity of ``model``."""
    seen: list[int] = []
    original = scr._barber_bipartite_modularity

    def spy(adj: torch.Tensor, assign: torch.Tensor) -> tuple[float, float]:
        seen.append(int(adj.shape[0]))
        return original(adj, assign)

    with monkeypatch.context() as m:
        m.setattr(scr, "_barber_bipartite_modularity", spy)
        compute_functional_jacobian_modularity(model, x, **kwargs)
    return seen[-1]


def test_output_nodes_in_hidden_layers_can_be_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = make_synthetic_bridge_dataset(n_train=96, n_val=32, num_concepts=3, d_epi=6, seed=3)
    genome = _router()
    lay = LayerizedDAG(genome, num_inputs=3, num_outputs=3, output_mode="sigmoid")
    outputs = set(genome.output_ids())
    marked = [s.neat_node_id for specs in lay.layer_specs[1:-1] for s in specs if s.is_novel]
    assert sorted(marked) == [3, 5, 6, 7, 8, 9]  # outputs 3 and 5 lie in the second hidden layer
    assert _counted_rows(monkeypatch, lay, ds.x_train) == 6
    assert _counted_rows(monkeypatch, lay, ds.x_train, count_output_nodes=False) == len([n for n in marked if n not in outputs]) == 4

    stored = analyze_router_modularity_and_maps("router", lay, ds.x_train, genome=genome).to_dict()
    corrected = analyze_router_modularity_and_maps("router", lay, ds.x_train, genome=genome, count_output_nodes=False).to_dict()
    changed = {k for k in stored if stored[k] != corrected[k]}
    assert changed == {"q_func", "q_func_norm", "func_concept_specificity"}
    # The nodes left out act on their own concept only, so that they raise the modularity.
    assert corrected["q_func_norm"] < stored["q_func_norm"]
    # By hand: of the four hidden nodes, three act on one concept and node 6 on two.
    x = ds.x_train
    h6, h9 = torch.tanh(x[:, 0]), torch.tanh(1.1 * x[:, 2])
    slope = lambda raw: torch.sigmoid(raw) * (1.0 - torch.sigmoid(raw))
    s_3, s_5 = 0.8 * slope(0.8 * h6).mean(), 0.7 * slope(0.7 * h6 + 0.6 * h9).mean()
    assert corrected["func_concept_specificity"] == pytest.approx((3.0 + float(max(s_3, s_5) / (s_3 + s_5))) / 4.0, abs=1e-5)


def test_one_rule_counts_router_and_twins(monkeypatch: pytest.MonkeyPatch) -> None:
    ds = make_synthetic_bridge_dataset(n_train=96, n_val=32, num_concepts=3, d_epi=6, seed=3)

    def twin(count_all: bool) -> Any:
        tw = build_behavioral_parity_twins(_router(), ds, twin_steps=2, twin_polish_steps=0, max_restarts=1, lora_min_hidden_width=4,
                                           count_all_twin_units=count_all)
        return tw["dense_sgd_twin"]

    every, same_positions = twin(True), twin(False)
    hidden_units = sum(every.layer_widths[1:-1])
    # Trained from scratch, the twin has neither relay units nor output nodes in its hidden layers.
    assert _counted_rows(monkeypatch, every, ds.x_train, count_output_nodes=False) == hidden_units
    assert _counted_rows(monkeypatch, every, ds.x_train) == hidden_units
    assert _counted_rows(monkeypatch, every.clone_model(), ds.x_train, count_output_nodes=False) == hidden_units
    # A twin counted at the positions of the port follows the router under either setting.
    assert _counted_rows(monkeypatch, same_positions, ds.x_train) == 6
    assert _counted_rows(monkeypatch, same_positions, ds.x_train, count_output_nodes=False) == 4
    mlp = SharedDenseMLPTwin([3, 5, 3], activation="tanh", output_mode="sigmoid", seed=0)
    assert _counted_rows(monkeypatch, mlp, ds.x_train, count_output_nodes=False) == 5


# --- phase 7: configuration key, aggregation of old files, report ----------------------------------


def _tiny_phase7(phase7: ModuleType, monkeypatch: pytest.MonkeyPatch, seed: int, **audit: Any) -> dict[str, Any]:
    ds = make_synthetic_bridge_dataset(n_train=96, n_val=32, num_concepts=6, d_epi=6, seed=seed)
    monkeypatch.setattr(phase7, "build_seed_bridge_dataset", lambda *a, **k: ds)
    cfg = {
        "teacher": {},
        "evolution": {"pop_size": 8, "num_generations": 4, "num_parents": 4, "elitism": 1, "max_nodes": 24, "max_conns": 40,
                      "recruit_interval": 1, "rff_dim": 16},
        "audit": {"twin_steps": 4, "twin_polish_steps": 0, "twin_max_restarts": 1, "lora_min_hidden_width": 4, "lora_rank": 2,
                  "forgetting_steps_single": 2, "forgetting_steps_seq3": 2, **audit},
    }
    return phase7.run_single_seed(seed, {}, cfg, phase3b_runs_dir=Path("unused"))


@pytest.fixture(scope="module")
def seed_runs(phase7: ModuleType) -> list[dict[str, Any]]:
    with pytest.MonkeyPatch.context() as m:
        return [_tiny_phase7(phase7, m, s) for s in (1, 2, 3)]


def test_phase7_reads_the_key_and_keeps_the_stored_rule_without_it(
    phase7: ModuleType, seed_runs: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = seed_runs[0]
    corrected = _tiny_phase7(phase7, monkeypatch, 1, count_output_nodes_as_hidden=False, count_all_twin_units=True)
    ds = make_synthetic_bridge_dataset(n_train=96, n_val=32, num_concepts=6, d_epi=6, seed=1)
    differs = []
    for arm in ("efe_modular_router", "direct_multitask_neat"):
        assert stored["genomes"][arm] == corrected["genomes"][arm]
        genome = Genome.from_dict(stored["genomes"][arm])
        lay = LayerizedDAG(genome, num_inputs=6, num_outputs=6, output_mode="sigmoid")
        for run, keep in ((stored, True), (corrected, False)):
            q = analyze_router_modularity_and_maps(arm, lay, ds.x_train, genome=genome, count_output_nodes=keep).q_func
            assert run["modularity_and_maps"][arm]["q_func"] == pytest.approx(q, abs=1e-9)
        differs.append(stored["modularity_and_maps"][arm]["q_func"] != corrected["modularity_and_maps"][arm]["q_func"])
    assert any(differs)
    assert stored["functional_modularity_units"] == {"count_output_nodes_as_hidden": True, "count_all_twin_units": False}
    assert corrected["functional_modularity_units"] == {"count_output_nodes_as_hidden": False, "count_all_twin_units": True}
    assert corrected["forgetting"] == stored["forgetting"]  # the rule touches no edit


def _phase7_report(phase7: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runs: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    monkeypatch.setattr(phase7, "REPO_ROOT", tmp_path)
    agg = phase7.aggregate_5seed_results(runs)
    path = tmp_path / "report.md"
    phase7.write_markdown_report(path, agg, runs, total_wall_time_s=1.0, extraction_wall_time_s=0.0,
                                 leak_report={"passed": True, "leak_count": 0, "scanned_files": 0}, out_dir=tmp_path)
    return path.read_text(encoding="utf-8"), agg


def _table(text: str, header_part: str) -> list[dict[str, str]]:
    """Rows of the Markdown table whose header contains ``header_part``, as ``column -> cell``."""
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("|") and header_part in line)
    cells = lambda line: [c.strip() for c in line.strip().strip("|").split(" | ")]
    head, rows = cells(lines[at]), []
    for line in lines[at + 2:]:
        if not line.startswith("|"):
            break
        rows.append(dict(zip(head, cells(line), strict=True)))
    return rows


def test_phase7_report_names_what_it_prints(
    phase7: ModuleType, seed_runs: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text, agg = _phase7_report(phase7, monkeypatch, tmp_path, seed_runs)
    fg = agg["forgetting_summary"]

    # The change of the outputs that were not edited, and that of the edited ones outside the mask.
    row = _table(text, "Untouched-4 MSE")[2]
    sgd_twin = fg["incompat_entangled_adam_dense_sgd_twin"]
    for column, field in (("Incompat XOR Adam: Untouched-4 MSE", "other_channels_forgetting_mse"),
                          ("Incompat XOR Adam: Outside-Mask MSE of the 4 Edited Outputs", "same_channel_outside_mse")):
        assert f"{sgd_twin[field]['mean']:.5f}" in row[column] or f"{sgd_twin[field]['mean']:.2e}" in row[column]
    assert sgd_twin["other_channels_forgetting_mse"]["mean"] != sgd_twin["same_channel_outside_mse"]["mean"]

    # Gradient support beside displacement, for both optimizers.
    adam, sgd = (fg[f"compat_single_{o}_dense_ufr_plus_x"] for o in ("adam", "sgd"))
    rows = _table(text, "Nonzero gradient (Adam / SGD)")
    fields = (("step1_wL_row_awaken_frac", "step1_wL_row_grad_support_frac"), ("step1_active_grad_awaken_frac", "step1_active_grad_support_frac"),
              ("step2_cascade_awaken_frac", "step2_cascade_grad_support_frac"))
    for row, (moved, support) in zip(rows, fields, strict=True):
        for column, field in (("Moved by more than `η/2` (Adam / SGD)", moved), ("Nonzero gradient (Adam / SGD)", support)):
            assert row[column] == f"`{100 * adam[field]['mean']:.1f}%` / `{100 * sgd[field]['mean']:.1f}%`"
    gate = next(line for line in text.splitlines() if "`prop6_adam_vs_sgd_awakening_confirmed`" in line)
    assert gate.endswith("(holds by construction for nonzero clipped gradients up to one half)")
    assert ("PASS" in gate) == agg["gates"]["prop6_adam_vs_sgd_awakening_confirmed"]

    # Intervals and the number of seeds.
    assert "bootstrap" not in text.lower() and text.count("paired-t 95%") + text.count("Paired-t 95%") >= 3
    assert "## 4. Exact 3-Seed Paired Statistical Tests (`2^3 = 8`" in text and "2^5" not in text
    assert "are counted; the dense SGD twin is counted at the positions" in text


def test_phase7_report_reads_files_without_the_new_fields(
    phase7: ModuleType, seed_runs: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old = json.loads(json.dumps(seed_runs))
    for run in old:
        del run["functional_modularity_units"]
        for res in run["forgetting"]["results"].values():
            for key in [k for k in res if k.endswith("grad_support_frac")]:
                del res[key]
    text, agg = _phase7_report(phase7, monkeypatch, tmp_path, old)
    assert [r["Nonzero gradient (Adam / SGD)"] for r in _table(text, "Nonzero gradient (Adam / SGD)")] == ["—"] * 3
    assert "are counted; the dense SGD twin is counted at the positions" in text
    full = phase7.aggregate_5seed_results(seed_runs)
    assert (agg["gates"], agg["verdict"], agg["paired_stats"]) == (full["gates"], full["verdict"], full["paired_stats"])

    new = json.loads(json.dumps(seed_runs))
    for run in new:
        run["functional_modularity_units"] = {"count_output_nodes_as_hidden": False, "count_all_twin_units": True}
    text, _ = _phase7_report(phase7, monkeypatch, tmp_path, new)
    assert "are left out; the dense SGD twin is counted over all of its hidden units" in text


def test_only_the_corrected_configuration_sets_the_key() -> None:
    for path in sorted((PKG_ROOT / "configs").glob("phase7*.yaml")):
        audit = yaml.safe_load(path.read_text(encoding="utf-8"))["audit"]
        expected = False if path.stem.endswith(("_learned_edits", "_learned_edits_repeat", "_equal_learning", "_10seed")) else None
        assert audit.get("count_output_nodes_as_hidden") is expected, path.name
    for name in ("tier1_gemma3_1b_track1", "tier1_gemma3_1b_track1_10seed", "track1_random_graphs"):
        audit = yaml.safe_load((PKG_ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))["audit"]
        assert "center_symmetry_even_part" not in audit


# --- H4 gates: means over the seeds that both sides share -----------------------------------------


def _h4_values() -> dict[str, dict[str, list[float]]]:
    """Equal novel maps in both arms, and an equal Sparse-DAG advantage on both edits."""
    flat = lambda v: [v + 0.001 * i for i in range(5)]
    sgd = "cascading_efe:sgd_twin"
    return {
        "novel_map_fraction": {"cascading_efe": flat(0.2), "fixed_goal": flat(0.2), sgd: flat(0.8)},
        "pca_active_sym_energy": {"cascading_efe": flat(0.1), "fixed_goal": flat(0.2), sgd: flat(0.3)},
        "forgetting_compat_concept_adam": {"cascading_efe": flat(0.01), sgd: flat(0.02)},
        "forgetting_incompat_xor_adam": {"cascading_efe": flat(0.01), sgd: flat(0.02)},
        "adapt_ratio_compat_concept_adam": {"cascading_efe": flat(0.1)},
        "adapt_ratio_incompat_xor_adam": {"cascading_efe": flat(0.1), sgd: flat(0.3)},
    }


def _clause(values: dict[str, dict[str, list[float]]], cid: str) -> dict[str, Any]:
    res = score_h4_gates(values, [1, 2, 3, 4, 5], max_layerize_diff=0.0)
    return next(c for c in res["clauses"] if c["id"] == cid)


def test_match_clause_compares_means_over_the_seeds_of_its_test() -> None:
    mv = _h4_values()
    # On the four shared seeds the control is worse each time; only the reference has the fifth, a bad one.
    mv["pca_active_sym_energy"]["cascading_efe"] = [0.10, 0.10, 0.10, 0.10, 0.90]
    mv["pca_active_sym_energy"]["fixed_goal"] = [0.12, 0.11, 0.13, 0.12, NAN]
    clause = _clause(mv, "R4_fixed_goal_matches")
    assert clause["inputs"]["pca"]["seeds_dropped"] == [5] and clause["inputs"]["pca"]["p_two_sided"] == pytest.approx(0.125)
    assert clause["inputs"]["pca_part"] is False and clause["status"] == "clear"
    # A control that is better on the shared seeds matches, whatever the p-value.
    mv["pca_active_sym_energy"]["cascading_efe"] = [0.12, 0.11, 0.13, 0.12, 0.00]
    mv["pca_active_sym_energy"]["fixed_goal"] = [0.10, 0.10, 0.10, 0.10, NAN]
    assert _clause(mv, "R4_fixed_goal_matches")["status"] == "fires"


def test_dissociation_means_run_over_common_seeds() -> None:
    mv = _h4_values()
    assert _clause(mv, "C5_incompatible_dissociation")["status"] == "fail"
    mv["adapt_ratio_compat_concept_adam"]["cascading_efe"] = [0.1, 0.1, 0.1, 0.1, 2.0]
    mv["adapt_ratio_incompat_xor_adam"]["cascading_efe"] = [0.3, 0.3, 0.3, 0.3, NAN]
    mv["adapt_ratio_incompat_xor_adam"]["cascading_efe:sgd_twin"] = [0.2, 0.2, 0.2, 0.2, 0.2]
    clause = _clause(mv, "C5_incompatible_dissociation")
    assert clause["inputs"]["adapt_sparse_compat"] == pytest.approx(0.1)
    assert clause["inputs"]["adapt_seeds"] == {"seeds_used": [1, 2, 3, 4], "seeds_dropped": [5]}
    assert clause["inputs"]["ratio_part"] is False and clause["status"] == "pass"
    mv["adapt_ratio_compat_concept_adam"]["cascading_efe"] = [NAN] * 4 + [2.0]  # no seed is left
    clause = _clause(mv, "C5_incompatible_dissociation")
    assert clause["status"] == "undetermined" and math.isnan(clause["inputs"]["adapt_sparse_compat"])


def test_dissociation_without_paired_adaptation_ratios_is_decided_by_forgetting_alone() -> None:
    mv = _h4_values()
    mv["adapt_ratio_incompat_xor_adam"]["cascading_efe"] = [0.1] * 4  # one value fewer than there are seeds
    clause = _clause(mv, "C5_incompatible_dissociation")
    assert clause["inputs"]["adapt_seeds"] == {"status": "unpaired"} and clause["inputs"]["adapt_part"] is None
    assert clause["inputs"]["ratio_part"] is False and clause["status"] == "undetermined"
    mv["forgetting_compat_concept_adam"]["cascading_efe:sgd_twin"] = [0.05] * 5  # a larger advantage on compatible edits
    assert _clause(mv, "C5_incompatible_dissociation")["status"] == "pass"


# --- symmetry energies of maps that are odd about a constant --------------------------------------


def _odd_network() -> Genome:
    """Two sigmoid units of input 0, each odd about 1/2 under its reflection, and an output odd about 1/2."""
    return _genome(6, 1, {7: SIGMOID, 8: SIGMOID}, [(0, 7, 2.0), (0, 8, -1.0), (7, 6, 1.5), (8, 6, 0.5)], out_bias=-1.0)


def test_symmetry_energy_of_raw_units_and_output_ignores_a_constant() -> None:
    x = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3).coords
    lay = LayerizedDAG(_odd_network(), num_inputs=6, num_outputs=1, output_mode="sigmoid")
    new = analyze_hidden_maps_and_pca(lay, x, symmetry_flip_axes=(0,))
    assert new.raw_active_sym_energy == pytest.approx(0.0, abs=1e-6) and new.output_sym_energy == pytest.approx(0.0, abs=1e-6)
    old = analyze_hidden_maps_and_pca(lay, x, symmetry_flip_axes=(0,), center_even_part=False)
    assert old.raw_active_sym_energy > 1.0 and old.output_sym_energy > 1.0
    a, b = old.to_dict(), new.to_dict()
    # repr, because the concept purity is undefined without concept fields and NaN does not equal itself
    assert {k for k in a if repr(a[k]) != repr(b[k])} == {"raw_active_sym_energy", "output_sym_energy"}
    assert new.pca_active_sym_energy == pytest.approx(0.0, abs=1e-6)


def test_phase1_audit_keeps_the_stored_energies_without_the_key(phase1: ModuleType) -> None:
    ds = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3)
    genome = _odd_network()
    audit_cfg = {"twin_steps": 2, "twin_polish_steps": 1, "twin_max_restarts": 1, "sweep_num_sweeps": 2, "sweep_num_steps": 5, "forgetting_steps": 2}
    lay = LayerizedDAG(genome, num_inputs=6, num_outputs=1, output_mode="sigmoid")

    def audit(**extra: Any) -> dict[str, Any]:
        return phase1._audit_single_elite(genome, ds.concept_labels[0], ds, Track1CircuitEvaluator(num_inputs=6, num_outputs=1), Track1FieldScorer(ds),
                                          symmetry_perms=None, audit_cfg={**audit_cfg, **extra}, seed=1)

    for extra, center in (({}, False), ({"center_symmetry_even_part": True}, True)):
        expected = analyze_hidden_maps_and_pca(lay, ds.coords, concept_fields=ds.concept_fields, symmetry_flip_axes=ds.symmetry_flip_axes, center_even_part=center)
        assert audit(**extra)["maps_efe"] == expected.to_dict()


# --- phase 1 report -------------------------------------------------------------------------------


def test_phase1_report_gives_interval_and_number_of_seeds(phase1: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    ds = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3)
    evo = Track1EvolutionConfig(total_eval_budget=120, pop_size=8, num_parents=4, rff_dim=16, max_bursts=1, min_burst_gen=2,
                                burst_cooldown=2, burst_generations=2, burst_pop_size=8, burst_num_parents=3)
    audit_cfg = {"twin_steps": 2, "twin_polish_steps": 1, "twin_max_restarts": 1, "sweep_num_sweeps": 2, "sweep_num_steps": 5, "forgetting_steps": 2}
    seeds = [1, 2, 3]
    results = {"gemma3_1b_l17": phase1.run_benchmark_for_dataset(ds, seeds=seeds, evo_cfg=evo, audit_cfg=audit_cfg, top_k_elites=1)}
    assert "3-Seed Track-1 Benchmark" in capsys.readouterr().out
    monkeypatch.setattr(phase1, "REPO_ROOT", tmp_path)
    figure_titles: list[str] = []
    monkeypatch.setattr(phase1.plt.Figure, "suptitle", lambda self, text, **kwargs: figure_titles.append(text))
    monkeypatch.setattr(phase1.plt.Figure, "savefig", lambda self, *args, **kwargs: None)
    figures = phase1._plot_figures(results, tmp_path)
    assert any(t.endswith("(3 Seeds)") for t in figure_titles) and not any("5 Seeds" in t for t in figure_titles)
    summary = {"teachers": results, "figures": figures, "h4_verdict": phase1._build_h4_verdict(results), "timestamp_utc": "t", "mode": "full",
               "seeds": seeds, "total_wall_time_s": 1.0, "artifacts": {"summary_json": "s.json", "summary_csv": "s.csv"}}
    phase1._write_markdown_report(summary, tmp_path / "report.md")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "exact 3-seed means" in text and "`k/3`" in text and "`2^3 = 8`" in text
    assert "(`2^3` Sign-Flip & Paired-t 95% Intervals)" in text and "| Paired-t 95% CI (`A - B`) |" in text
    assert "bootstrap" not in text.lower() and "2^5" not in text


# --- random graphs: admission by pairs ------------------------------------------------------------


def test_report_has_the_pairwise_admission_beside_the_stored_rule(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    graphs = _load_script("run_track1_random_graphs")
    seeds = [1, 2, 3]

    def net(share: float, ok: bool) -> dict[str, Any]:
        return {**dict.fromkeys(graphs.COUNT_KEYS, 1.0), "share": share, "share_without_pass_through": share, "sgd_share": 0.9, "port_ok": ok,
                "from_fallback": False, "wiring_kept": False}

    # Elite 0 is admitted on both sides, elite 1 only as an evolved network.
    rows = [{"teacher": t, "seed": s, "elite": e, "evolved": net(0.1 if e == 0 else 0.5, True), "rewired": net(0.2 if e == 0 else 0.8, e == 0)}
            for t in graphs.LLM_TEACHERS for s in seeds for e in (0, 1)]
    rows[-2]["rewired"]["port_ok"] = False  # last teacher, seed 3: no pair is left
    unit = {"git_commit": "c", "code_diff_sha256": None, "num_threads": 1, "teacher": "t", "seed": 0}
    monkeypatch.setattr(graphs, "stage_units", lambda cfg, stage: [("t", 0)])
    monkeypatch.setattr(graphs, "read_unit", lambda cfg, stage, teacher, seed: {**unit, "elites": rows})
    monkeypatch.setattr(graphs, "stage_seeds", lambda cfg: (seeds, seeds))
    monkeypatch.setattr(graphs, "_twins_row", lambda teacher, seed, elite: elite)
    monkeypatch.setattr(graphs, "_nulls_row", lambda teacher, seed, elite: {
        **elite, "evolved": [elite["evolved"]], "rewired": [elite["rewired"]], "redrawn": [elite["rewired"]]})
    monkeypatch.setattr(graphs, "run_checks", lambda *args: ([], {"draws": {}, "stage1_networks": {}}))
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    result = graphs.analyze({"experiment": {"output_dir": str(tmp_path / "out"), "stored_run_dir": str(tmp_path)}})

    # Separately the evolved gap is (0.8 + 0.4) / 2 = 0.6 and the rewired gap 0.7; by pairs they are 0.8 and 0.7.
    stored = result["sensitivity"]["twins that meet the fit rule only"]
    assert stored["D"] == pytest.approx([0.4, 0.4]) and stored["networks"] == 2 * 2 * 3
    pairs = result["sensitivity"][graphs.PAIRWISE_ADMISSION]
    assert pairs["D"] == pytest.approx([0.3, 0.3]) and pairs["networks"] == 2 * 2 * 2
    assert pairs["seeds"] == [1, 2] and pairs["seeds_dropped"] == [3]
    text = (tmp_path / "out" / graphs.REPORT_NAME).read_text(encoding="utf-8")
    assert "Sensitivity, pairs of which both networks meet the fit rule (added after the run): D = +0.300" in text

"""Interference at equal adaptation under two rules, undefined map statistics, rating sheets, the Track 1 report, and the target draw."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import yaml

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from llm_efe_picbreeder.diagnostics import stage2_controls as s2
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.diagnostics.ufr_suite import analyze_hidden_maps_and_pca, run_active_column_sweeps
from llm_efe_picbreeder.substrates.track1_circuit import concept_routing_dag as crd
from llm_efe_picbreeder.substrates.track1_circuit import Track1EvolutionConfig, make_synthetic_teacher_dataset

PKG_ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_equal_adaptation_{name}", PKG_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def phase1() -> ModuleType:
    return _script("run_phase1_track1_ufr")


# --- Interference at equal adaptation ---------------------------------------------------------------------------------------


def test_the_power_rule_reads_a_square_law_exactly_and_the_chord_above_it() -> None:
    curve = [(0.4, 2e-3 * 0.16), (0.8, 2e-3 * 0.64)]
    for level in (0.1, 0.25, 0.4, 0.6):
        assert s2.interference_at_adaptation(curve, level, rule="power") == pytest.approx(2e-3 * level**2)
    assert s2.interference_at_adaptation(curve, 0.1) == pytest.approx(4 * 2e-3 * 0.01)  # straight line from the origin
    assert math.isnan(s2.interference_at_adaptation(curve, 0.9, rule="power"))
    assert s2.read_below_first_point(curve, 0.1) and not s2.read_below_first_point(curve, 0.4)
    with pytest.raises(ValueError):
        s2.interference_at_adaptation(curve, 0.1, rule="cubic")  # type: ignore[arg-type]


def test_common_ports_compare_the_same_networks() -> None:
    """Port 1 forgets ten times more than port 0 in both arms, and the control reaches the level on port 0 only."""
    def curves(first: float, reach: float) -> list[list[tuple[float, float]]]:
        return [[(0.5, first), (0.9, 2 * first)], [(0.5 * reach, 10 * first), (0.9 * reach, 20 * first)]]

    by_arm = {"a": {1: curves(1e-3, 1.0), 2: curves(1e-3, 1.0)}, "b": {1: curves(2e-3, 0.4), 2: curves(2e-3, 0.4)}}
    out = s2.matched_adaptation_comparison(by_arm, reference="a", controls=["b"], levels=[0.5], seeds=[1, 2], same_port_controls=("b",))
    level = out["levels"]["0.5"]
    assert level["interference_per_seed"]["a"] == pytest.approx([5.5e-3] * 2) and level["interference_per_seed"]["b"] == pytest.approx([2e-3] * 2)
    common = level["vs_common_ports"]["b"]
    assert common["mean_a"] == pytest.approx(1e-3) and common["mean_b"] == pytest.approx(2e-3) and common["ports_per_seed"] == [1, 1]
    assert "Below first point" in "\n".join(s2.render_matched_adaptation_markdown(out, title="t"))


def test_stored_curves_are_read_again_without_a_run(phase1: ModuleType, tmp_path: Path) -> None:
    curve = lambda k: {str(s): [[[0.4, k * 0.16 * (1 + 0.1 * s)], [0.9, k * 0.81 * (1 + 0.1 * s)]]] for s in (1, 2, 3)}  # noqa: E731
    arms = {f"cascading_efe/{k}": curve(v) for k, v in (("sparse_dag", 1e-3), ("dense_ufr_x", 2e-3), ("dense_sgd_twin", 1e-3), ("dense_relu_twin", 1e-3))}
    conditions = {f"compat_concept_{opt}": {"common_level": 0.8, "curves": arms} for opt in ("adam", "sgd")}
    stored = {"seeds": [1, 2, 3], "provenance": {"config": {"cfg": {"audit": {"matched_adaptation": {"levels": [0.25, 0.5]}}}}},
              "teachers": {"t": {"seeds": [1, 2, 3], "stage2_controls": {"matched_adaptation": {"include_origin": True, "conditions": conditions}}}}}
    levels = phase1.matched_adaptation_readings({c: arms for c in conditions}, [1, 2, 3], {"levels": [0.25, 0.5]})
    for cond in conditions:
        assert levels["conditions"][cond]["comparison"]["rule"] == "linear" and levels["conditions"][cond]["comparison_power"]["rule"] == "power"
        r = levels["conditions"][cond]["comparison_power"]["levels"]["0.25"]["vs"]["cascading_efe/dense_ufr_x"]
        assert r["mean_b"] / r["mean_a"] == pytest.approx(2.0)
    assert "adam_vs_sgd_dense_port" in levels
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(stored), encoding="utf-8")
    out = tmp_path / "again"
    phase1.reread_stored_curves(path, out)
    with pytest.raises(SystemExit):
        phase1.reread_stored_curves(path, out)  # an earlier reading is not replaced


# --- Undefined statistics ----------------------------------------------------------------------------------------------------


def _constant_network() -> LayerizedDAG:
    """One hidden unit without a slope in its input: no map is active, and no sweep changes anything."""
    sig, ident = crd.TRACK1_ACTIVATION_NAME_TO_ID["sigmoid"], crd.TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, ident, 0.0) for i in range(6)}
    nodes[6], nodes[7] = NodeGene(6, NodeKind.OUTPUT, ident, 0.0), NodeGene(7, NodeKind.HIDDEN, sig, 0.0)
    g = Genome(0, nodes, {0: ConnGene(0, 7, 0.0, True, 0), 1: ConnGene(7, 6, 0.0, True, 1)})
    return LayerizedDAG(g, num_inputs=6, num_outputs=1, output_mode="sigmoid")


def test_a_network_without_active_units_has_no_symmetry_energy() -> None:
    x = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3).coords
    lay = _constant_network()
    new = analyze_hidden_maps_and_pca(lay, x, symmetry_flip_axes=(0,))
    old = analyze_hidden_maps_and_pca(lay, x, symmetry_flip_axes=(0,), undefined_as_nan=False)
    assert new.num_active_pca_components == 0 and math.isnan(new.pca_active_sym_energy)
    assert old.pca_active_sym_energy == 0.0  # as in the stored runs


def test_sweeps_that_change_nothing_have_no_jitter() -> None:
    ds = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3)
    kwargs: dict[str, Any] = {"num_sweeps": 2, "num_steps": 5, "active_field_eps": 1e9}  # no change is large enough to count
    new = run_active_column_sweeps(_constant_network(), ds, **kwargs)
    old = run_active_column_sweeps(_constant_network(), ds, undefined_as_nan=False, **kwargs)
    assert math.isnan(new.active_mid_sweep_jitter) and old.active_mid_sweep_jitter == 0.0


def test_stored_configurations_keep_zero_for_undefined_values() -> None:
    for name in ("tier1_gemma3_1b_track1", "tier1_gemma3_1b_track1_10seed", "track1_random_graphs"):
        audit = yaml.safe_load((PKG_ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))["audit"]
        assert "undefined_as_nan" not in audit


# --- Rating sheets -----------------------------------------------------------------------------------------------------------------


def test_a_rating_sheet_from_a_spreadsheet_is_read(tmp_path: Path) -> None:
    text = "item_id,fluency,concept_match\nx1,1,0\nx2,0,\n"
    plain, marked = tmp_path / "plain.csv", tmp_path / "marked.csv"
    plain.write_text(text, encoding="utf-8")
    marked.write_text(text, encoding="utf-8-sig")
    assert len(s2._read_rating_csv(marked)) == 2 and s2._read_rating_csv(marked) == s2._read_rating_csv(plain)
    for bad in ("item_id,fluency\nx1,1\n", "item_id,fluency,concept_match\n"):
        plain.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            s2._read_rating_csv(plain)


# --- Track 1: controls, retention, report ----------------------------------------------------------------------------------------------


def test_missing_syntax_latents_are_reported() -> None:
    concepts = torch.rand((16, 3), generator=torch.Generator().manual_seed(0))
    with pytest.warns(UserWarning, match="no syntax latent"):  # asked for, none found
        found_none = crd._build_neg_control_fields(concepts, torch.empty(16, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        not_asked = crd._build_neg_control_fields(concepts, None)
        assert crd._build_neg_control_fields(concepts, concepts[:, :2]).shape == (16, 9)
    assert torch.equal(found_none, not_asked) and not_asked.shape == (16, 7)


def test_track1_report_counts_instead_of_claiming(phase1: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = make_synthetic_teacher_dataset(n_points=96, m_concepts=6, d_epi=8, seed=3)
    evo = Track1EvolutionConfig(total_eval_budget=120, pop_size=8, num_parents=4, rff_dim=16, max_bursts=1, min_burst_gen=2,
                                burst_cooldown=2, burst_generations=2, burst_pop_size=8, burst_num_parents=3)
    audit_cfg = {"twin_steps": 2, "twin_polish_steps": 1, "twin_max_restarts": 1, "sweep_num_sweeps": 2, "sweep_num_steps": 5, "forgetting_steps": 2,
                 "forgetting_lr_adam": 0.007}
    seeds = [1, 2, 3]
    results = {"gemma3_1b_l17": phase1.run_benchmark_for_dataset(ds, seeds=seeds, evo_cfg=evo, audit_cfg=audit_cfg, top_k_elites=1)}
    arm = results["gemma3_1b_l17"]["arm_summary"]["cascading_efe"]
    assert arm["burst_retention_mean_sd"][0] == 1.0  # by construction, whoever holds the niche
    assert 0.0 <= arm["burst_descent_retention_mean_sd"][0] <= 1.0
    monkeypatch.setattr(phase1, "REPO_ROOT", tmp_path)
    titles: list[str] = []
    monkeypatch.setattr(phase1.plt.Figure, "suptitle", lambda self, text, **kwargs: titles.append(text))
    monkeypatch.setattr(phase1.plt.Figure, "savefig", lambda self, *args, **kwargs: None)
    figures = phase1._plot_figures(results, tmp_path)
    assert not any("5 Matched Seeds" in t for t in titles) and any("3 Matched Seeds" in t for t in titles)
    stats = results["gemma3_1b_l17"]["paired_stats"]
    stats["casc_efe_vs_sgd_novel_frac"]["diff_mean"] = 0.3  # the twin has fewer novel maps
    summary = {"teachers": results, "figures": figures, "h4_verdict": phase1._build_h4_verdict(results), "timestamp_utc": "t", "mode": "full",
               "seeds": seeds, "total_wall_time_s": 1.0, "artifacts": {"summary_json": "s.json", "summary_csv": "s.csv"},
               "provenance": {"config": {"cfg": {"audit": audit_cfg}}}}
    phase1._write_markdown_report(summary, tmp_path / "report.md")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "lower mean novel-map fraction on 0 of 1 teachers" in text and "achieves leaner" not in text and "beats" not in text
    assert "`Adam lr=0.007` vs `Vanilla SGD lr=0.08`" in text and "Burst #1 Retention" not in text
    del arm["burst_descent_retention_mean_sd"]  # summaries stored before the quantity was recorded
    phase1._write_markdown_report(summary, tmp_path / "report.md")
    assert "not recorded" in (tmp_path / "report.md").read_text(encoding="utf-8")


# --- Drawn targets of Phase 3 ---------------------------------------------------------------------------------------------------------------


def test_the_registered_target_draw_is_checked_without_the_bank_it_was_made_on(capsys: pytest.CaptureFixture[str]) -> None:
    draw = _script("draw_phase3_targets")
    assert draw.main(["--check"]) == 0 and "positions {2048: 33" in capsys.readouterr().out
    features = {s: f for s, (_, f) in draw.REGISTERED_POSITIONS.items()}
    original = (42, 137, 256, 512, 1024)
    assert draw.check_registered_draw(features, original) == []
    assert len(draw.check_registered_draw({**features, 7777: 1}, original)) == 1
    assert draw.check_registered_draw(features, original, rng_seed=1)  # another draw

"""Live-unit fraction, inactive column sweeps, fine-tuning that learned nothing, and the options of the corrected reruns.

Every network is made by hand with at most three hidden units and rendered at 16 pixels; no model is loaded.
"""

from __future__ import annotations

import argparse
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

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import ConnGene, CPPNRenderer, Genome, NodeGene, NodeKind
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.diagnostics import selector_ufr
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, extract_layer_maps_and_pca, run_layer_column_sweeps
from efe_picbreeder.diagnostics.selector_ufr import (
    UFR_METRICS,
    WARM_SHIFT_MAX_INITIAL_MSE,
    aggregate_selector_ufr,
    audit_edit_learned,
    audit_genome_against_twins,
    edit_learned,
    held_out_mse_at_share,
    matched_forgetting_readings,
    parse_args_with_config,
    twin_spread_summary,
)
from efe_picbreeder.diagnostics.ufr_tests import make_masked_target_edit
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.encoder.base import EncodedBatch

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16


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


def _genome(hidden: dict[int, str], links: list[tuple[int, int, float]]) -> Genome:
    """Inputs 0 to 3 are x, y, radius and bias; 4 to 6 are the outputs; ``hidden`` maps ids from 7 on to activations."""
    kinds = {**{i: (NodeKind.INPUT, "identity") for i in range(4)}, **{o: (NodeKind.OUTPUT, "identity") for o in (4, 5, 6)},
             **{h: (NodeKind.HIDDEN, act) for h, act in hidden.items()}}
    nodes = {i: NodeGene(i, kind, ACTIVATION_NAME_TO_ID[act], 0.0) for i, (kind, act) in kinds.items()}
    conns = {k: ConnGene(a, b, w, True, k) for k, (a, b, w) in enumerate(links, start=1)}
    return Genome(genome_id=1, nodes=nodes, connections=conns)


def _renderer(color_mode: str = "rgb") -> CPPNRenderer:
    return CPPNRenderer(CPPNConfig(render_size=SIZE, color_mode=color_mode), device="cpu")


# --- one liveness rule ------------------------------------------------------------------------------------------------

# Unit 7 draws a picture. Unit 8, a Gaussian of 0.02 x, varies by 1e-4 to 1e-3 (standard deviation): the threshold
# of the novel-map count admits it, that of the live units does not.
ONE_LIVE_UNIT = _genome({7: "cos", 8: "gaussian"}, [(1, 7, 2.0), (0, 8, 0.02), (7, 4, 1.0), (8, 5, 1.0), (7, 6, 0.5)])


def test_live_unit_fraction_counts_both_parts_by_one_rule() -> None:
    model = LayerizedCPPN(ONE_LIVE_UNIT, _renderer())
    rep = extract_layer_maps_and_pca(model, _renderer(), render_size=SIZE)
    assert (rep.num_novel_maps, rep.num_active_hidden_neurons) == (2, 1)  # their ratio was the stored fraction
    assert rep.num_novel_live_maps == 1 and rep.novel_map_fraction_active == 1.0
    assert rep.novel_map_fraction == 1.0  # over all units, unchanged
    assert rep.to_dict()["num_novel_live_maps"] == 1


def test_live_unit_fraction_is_undefined_without_a_live_unit() -> None:
    genome = _genome({7: "gaussian"}, [(0, 7, 0.02), (7, 4, 1.0), (0, 5, 1.0), (1, 6, 1.0)])
    rep = extract_layer_maps_and_pca(LayerizedCPPN(genome, _renderer()), _renderer(), render_size=SIZE)
    assert rep.num_active_hidden_neurons == 0 and rep.num_novel_maps == 1
    assert math.isnan(rep.novel_map_fraction_active)


# --- inactive sweeps --------------------------------------------------------------------------------------------------

# A grayscale network: hue and saturation, outputs 4 and 5, hold one link of weight zero each and are carried as zero columns.
GRAYSCALE = _genome({7: "cos", 8: "sin"}, [(1, 7, 2.0), (7, 8, 1.5), (8, 6, 1.0), (0, 4, 0.0), (0, 5, 0.0)])


class RoundingEncoder(PixelEncoder):
    """Adds to every embedding a change of the size of a rounding error, as the bf16 encoder does."""

    def encode_with_jitter(self, images: torch.Tensor, num_views: int = 2, max_shift_px: float = 1.0) -> EncodedBatch:
        out = super().encode_with_jitter(images, num_views=num_views, max_shift_px=max_shift_px)
        noise = torch.randn(out.embeddings.shape, generator=torch.Generator().manual_seed(3))
        return EncodedBatch(embeddings=out.embeddings + 1e-5 * noise, jitter_var=out.jitter_var)


def _zero_column(model: LayerizedCPPN) -> tuple[int, int]:
    """Layer and index of a column that reads a unit fixed at zero."""
    grid = model.renderer._get_grid(SIZE)[:, : model.num_inputs]
    hidden = model._apply_layer_activation(0, model.layers[0](grid)).detach()  # (P, width of layer 1)
    return 1, int((hidden.abs().amax(dim=0) == 0.0).nonzero()[0].item())


def test_a_sweep_that_moves_nothing_has_no_straightness_and_leaves_the_active_mean() -> None:
    renderer = _renderer("picbreeder_hsv")
    model = LayerizedCPPN(GRAYSCALE, renderer)
    layer, col = _zero_column(model)
    specs = [(layer, col, torch.ones(model.layer_widths[layer + 1])), (0, 1, torch.ones(model.layer_widths[1]))]
    deltas = torch.linspace(-1.5, 1.5, steps=5)
    rep = run_layer_column_sweeps(model, renderer, RoundingEncoder(target_size=8), deltas=deltas, render_size=SIZE, specs=specs)
    still, moving = rep.per_sweep
    assert not still.is_active and moving.is_active and rep.num_active_sweeps == 1
    assert 0.0 < still.path_length < 1e-2  # rounding errors, whose ratio is no straightness
    assert math.isnan(still.path_straightness)
    assert rep.active_mean_path_straightness == moving.path_straightness > 0.0
    # The mean over all sweeps keeps the definition of the stored runs.
    ratio = still.semantic_range / still.path_length
    assert rep.mean_path_straightness == pytest.approx((ratio + moving.path_straightness) / 2)
    json.dumps(rep.to_dict())


def _tiny_audit(genome: Genome, forget_lr: float, forget_steps: int = 25, **kwargs: Any) -> dict[str, Any]:
    settings = {"num_twins": 0, "include_sparse": False, "render_size": SIZE, "num_sweeps": 6, "sweep_steps": 3, **kwargs}
    torch.manual_seed(0)
    return audit_genome_against_twins(genome, _renderer("picbreeder_hsv"), PixelEncoder(target_size=8), forget_lr=forget_lr, forget_steps=forget_steps, **settings)


def test_the_audit_stores_the_active_sweeps_beside_the_means_over_all() -> None:
    evolved = _tiny_audit(GRAYSCALE, 1e-4, forget_steps=1, num_sweeps=9)["evolved"]
    assert 0 < evolved["col_sweep_num_active"] < 9
    for name in ("straightness", "mid_jitter", "min_id_retention", "sym_preservation"):
        assert math.isfinite(evolved[f"col_sweep_active_{name}"]) and f"col_sweep_active_{name}" in UFR_METRICS
    # Inactive sweeps of bit-identical frames enter the mean over all sweeps as zeros.
    assert evolved["col_sweep_straightness"] == pytest.approx(evolved["col_sweep_active_straightness"] * evolved["col_sweep_num_active"] / 9)


# --- fine-tuning that learned nothing ---------------------------------------------------------------------------------


def test_the_audit_flags_fine_tuning_that_diverged() -> None:
    slow = _tiny_audit(GRAYSCALE, 1e-3, num_twins=1, include_sparse=True, dense_twin_steps=2, dense_twin_max_restarts=1,
                       sparse_twin_steps=2, sparse_twin_max_restarts=1)
    fast = _tiny_audit(GRAYSCALE, 3.0)
    for fam in ("dense", "sparse"):
        for run in (slow["evolved"], *slow["twins"]):
            ratio = run[f"{fam}_forget_in_mask_mse_final"] / run[f"{fam}_forget_in_mask_mse_initial"]
            assert run[f"{fam}_forget_in_mask_adaptation_ratio"] == pytest.approx(ratio)
    assert slow["edit_learned"]["dense"]["evolved"] is True and len(slow["edit_learned"]["dense"]["twins"]) == 1
    assert slow["twin_spread"]["sparse_forget_in_mask_adaptation_ratio"]["num_twins"] == 1
    assert fast["evolved"]["dense_forget_in_mask_adaptation_ratio"] > 1.0
    assert fast["edit_learned"] == {"dense": {"evolved": False, "twins": []}, "sparse": None}


def test_no_picture_starts_above_the_largest_initial_error_of_the_edit() -> None:
    mask = torch.ones(1, 1, 4, 4)
    blue = torch.tensor([0.0, 0.0, 1.0]).view(1, 3, 1, 1).expand(1, 3, 4, 4)
    pictures = [blue, *torch.rand(20, 1, 3, 4, 4, generator=torch.Generator().manual_seed(0)), torch.zeros(1, 3, 4, 4), torch.ones(1, 3, 4, 4)]
    errors = [float(((make_masked_target_edit(p, mask) - p) ** 2).mean()) for p in pictures]
    assert max(errors) == errors[0] == pytest.approx(WARM_SHIFT_MAX_INITIAL_MSE, rel=1e-6)


def test_older_records_are_flagged_only_where_the_final_error_decides() -> None:
    key = "dense_forget_in_mask_mse_final"
    assert edit_learned({key: 0.07}, "dense") is False
    assert edit_learned({key: 0.01}, "dense") is None and edit_learned({}, "dense") is None
    assert edit_learned({key: 0.07, "dense_forget_in_mask_adaptation_ratio": 0.9}, "dense") is True
    assert edit_learned({"dense_forget_in_mask_adaptation_ratio": math.nan}, "dense") is False
    assert audit_edit_learned({"evolved": {key: 0.07}, "twins": [{key: 0.01}]}) == {"dense": {"evolved": False, "twins": [None]}, "sparse": None}


def test_forgetting_is_read_where_a_share_of_the_edit_is_learned() -> None:
    run = {"dense_forget_in_mask_mse_path": [0.02, 0.018, 0.015, 0.011, 0.012], "dense_forget_held_out_mse_path": [0.0, 1e-4, 2e-4, 3e-4, 4e-4]}
    assert held_out_mse_at_share(run, 0.75) == 2e-4 and held_out_mse_at_share(run, 0.55) == 3e-4
    assert math.isnan(held_out_mse_at_share(run, 0.5)) and math.isnan(held_out_mse_at_share({}, 0.75))
    assert matched_forgetting_readings({"dense_forget_held_out_mse": 0.1}) == {}
    audit = _tiny_audit(GRAYSCALE, 1e-3)
    paths = [audit["evolved"][f"dense_forget_{k}_mse_path"] for k in ("in_mask", "held_out")]
    assert [len(p) for p in paths] == [26, 26] and paths[0][-1] == audit["evolved"]["dense_forget_in_mask_mse_final"]
    assert set(matched_forgetting_readings(audit["evolved"])) == {f"dense_forget_held_out_mse_at_{s}" for s in ("0.75", "0.5", "0.25")}
    json.dumps(audit)


def _record(seed: int, evolved: float, final: float, twin_final: float) -> dict[str, Any]:
    """An audit as stored before the initial error was kept."""
    key = "dense_forget_in_mask_mse_final"
    twins = [{"twin_index": k, "dense_twin_r2": 0.99, "dense_twin_psnr": 40.0, key: twin_final} for k in range(2)]
    spread = {"dense_forget_held_out_mse": twin_spread_summary(evolved, [0.01, 0.01])}
    return {"seed": seed, "audit": {"genome_id": seed, "evolved": {key: final}, "twins": twins, "twin_spread": spread}}


def test_forgetting_is_compared_again_without_the_runs_that_did_not_learn() -> None:
    seeds = [1, 2, 3, 4]
    records = {
        "efe_rff_blr": [_record(s, 0.02, 0.001, 0.001) for s in seeds],
        "uniform_random": [_record(1, 0.9, 0.15, 0.001), _record(2, 0.03, 0.001, 0.001), _record(3, 0.03, 0.001, 0.2), _record(4, 0.05, 0.001, 0.001)],
    }
    agg = aggregate_selector_ufr(records, seeds)
    block = agg["edit_learned"]
    assert block["per_arm"]["efe_rff_blr"]["dense"] == {"num_runs": 12, "num_not_learned": 0, "num_unknown": 12, "num_genomes_kept": 4}
    assert block["per_arm"]["uniform_random"]["dense"] == {"num_runs": 12, "num_not_learned": 3, "num_unknown": 9, "num_genomes_kept": 2}
    assert [(e["seed"], e["runs"]) for e in block["not_learned"]] == [(1, ["evolved"]), (3, ["twin 0", "twin 1"])]
    metric = "dense_forget_held_out_mse"
    before = agg["per_arm"]["uniform_random"][metric]["evolved_vs_twin"]
    after = block["comparisons"]["dense"]["per_arm"]["uniform_random"][metric]["evolved_vs_twin"]
    assert before["n"] == 4 and after["n"] == 2
    assert after["mean_diff"] == pytest.approx(0.03)  # seeds 2 and 4: 0.02 and 0.04 above their twins
    assert block["comparisons"]["dense"]["reference_vs_arm"][metric]["uniform_random"]["evolved"]["n"] == 2
    assert "sparse" not in block["comparisons"]


# --- options and folders of the reruns --------------------------------------------------------------------------------

RERUNS = {
    "selector_ablated_ufr_lr1e-4": "run_selector_ablated_ufr", "selection_growth_factorial_hsv": "run_selection_growth_factorial",
    "selection_growth_factorial_rgb_lr1e-4": "run_selection_growth_factorial", "cyclic_forgetting_live_tasks": "run_cyclic_forgetting",
}


@pytest.mark.parametrize("name,script", RERUNS.items())
def test_every_rerun_has_its_own_folder_and_known_options(name: str, script: str) -> None:
    path = ROOT / "configs" / "reruns" / f"{name}.yaml"
    build = _load(script).build_parser
    default, args = build().parse_args([]), selector_ufr.parse_args_with_config(build(), ["--config", str(path)])
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert all(getattr(args, k) == v for k, v in values.items())
    assert args.output_dir not in (default.output_dir, "outputs/paper1/selector_ablated_ufr_dense_v2")
    if script != "run_cyclic_forgetting":
        assert args.forget_lr == 1e-4 and default.forget_lr == 3e-3  # the default stays that of the stored run


def test_the_command_line_wins_over_the_file_and_unknown_options_are_refused(tmp_path: Path) -> None:
    build = _load("run_selection_growth_factorial").build_parser
    path = tmp_path / "c.yaml"
    path.write_text("forget_lr: 1e-4\ncolor_mode: hsv\n", encoding="utf-8")  # YAML reads 1e-4 as text
    args = selector_ufr.parse_args_with_config(build(), ["--config", str(path), "--color-mode", "rgb"])
    assert args.forget_lr == 1e-4 and args.color_mode == "rgb"
    path.write_text("forget_rate: 1.0e-4\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        selector_ufr.parse_args_with_config(build(), ["--config", str(path)])


def test_the_factorial_runs_every_cell_in_the_chosen_color_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("run_selection_growth_factorial")
    args = mod.build_parser().parse_args(["--color-mode", "hsv", "--generations", "2", "--pop-size", "4", "--num-parents", "2", "--render-size", str(SIZE)])
    for mode in ("rgb", "hsv"):
        cells = [mod.cell_config(c, mod.base_config(mode), args, 1) for c in mod.CELLS if not c.startswith("R-")]
        assert len(cells) == 6 and {c.cppn.color_mode for c in cells} == {mode}
    assert mod.build_parser().parse_args([]).color_mode == mod.load_config(ROOT / mod.BASE_CONFIG).cppn.color_mode == "rgb"

    modes: list[str] = []
    real = mod.audit_genome_against_twins
    monkeypatch.setattr(mod, "audit_genome_against_twins", lambda g, renderer, enc, **kw: (modes.append(renderer.cfg.color_mode), real(g, renderer, enc, **kw))[1])
    monkeypatch.setattr("efe_picbreeder.encoder.DINOv2Encoder", lambda **kw: PixelEncoder(target_size=8))
    argv = ["--config", str(ROOT / "configs/reruns/selection_growth_factorial_hsv.yaml"), "--output-dir", str(tmp_path / "out"), "--seed-preset", "dev5",
            "--pilot", "--cells", "R-CONSTRUCT", "--n-hidden", "3", "--n-conns", "9", "--genomes-per-cell", "2", "--num-sweeps", "2", "--forget-steps", "1",
            "--render-size", str(SIZE), "--num-threads", "2"]
    mod.main(argv)
    stored = json.loads((tmp_path / "out" / "pilot.json").read_text(encoding="utf-8"))
    assert modes == ["hsv", "hsv"] and stored["protocol"]["color_mode"] == "hsv" and stored["protocol"]["forget_lr"] == 1e-4
    with pytest.raises(SystemExit, match="holds a finished run"):
        mod.main(argv)


def test_the_selector_audit_refuses_a_folder_with_a_finished_run(tmp_path: Path) -> None:
    mod = _load("run_selector_ablated_ufr")
    stored = mod.build_parser().parse_args(["--output-dir", str(tmp_path)])
    text = json.dumps({"protocol": {"audit": mod._audit_kwargs(stored)}})
    (tmp_path / "summary.json").write_text(text, encoding="utf-8")
    encoders = {"dinov2": PixelEncoder(target_size=8), "pixel": PixelEncoder(target_size=8)}
    for more, reason in ((["--forget-lr", "1e-4", "--resume"], "other audit settings"), ([], "--resume")):
        args = mod.build_parser().parse_args(["--output-dir", str(tmp_path), *more])
        with pytest.raises(SystemExit, match=reason):
            mod.run_selector_ablated_ufr(args, evolution_encoders=encoders)
    assert (tmp_path / "summary.json").read_text(encoding="utf-8") == text


def test_the_positive_control_takes_the_learning_rate_and_replaces_no_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("run_picbreeder_positive_control")
    rates: list[float] = []
    folders: list[Path | None] = []

    def _fake_audit(genome: Genome, renderer: Any, encoder: Any, **settings: Any) -> dict[str, Any]:
        rates.append(settings["forget_lr"])
        folders.append(settings.get("twin_dir"))
        return {"evolved": {"novel_map_fraction": 0.5, "novel_map_fraction_active": 0.5, "pca_active_hidden_sym_energy": 1.0},
                "layerize_fp32_determined": True}

    monkeypatch.setattr(mod, "audit_genome_against_twins", _fake_audit)
    monkeypatch.setattr(mod, "load_picbreeder_zip", lambda path: None)
    monkeypatch.setattr(mod, "_sha256", lambda path: "")
    monkeypatch.setattr(mod, "picbreeder_graph_to_genome", lambda graph, cfg, genome_id: (GRAYSCALE, {"num_hidden": 2, "num_conns": 5}))
    monkeypatch.setattr(mod, "reference_forward", lambda graph, render_size, radial_scale: {"rgb": 0.0})
    monkeypatch.setattr("efe_picbreeder.encoder.DINOv2Encoder", lambda **kw: None)

    def _run(*argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["run", "--genomes", "skull", "--num-random", "1", "--num-threads", "2", *argv])
        mod.main()

    rerun = ("--config", str(ROOT / "configs/reruns/picbreeder_positive_control_lr1e-4.yaml"))
    assert yaml.safe_load(Path(rerun[1]).read_text(encoding="utf-8"))["output_dir"] != "outputs/paper1/picbreeder_positive_control"
    _run("--output-dir", str(tmp_path / "stored"))
    _run(*rerun, "--output-dir", str(tmp_path / "new"))
    assert rates == [3e-3] * 3 + [1e-4] * 3
    unit = tmp_path / "stored" / "units" / "skull" / "picbreeder_levels.json"
    # The key of the stored run does not depend on the new option.
    assert json.loads(unit.read_text(encoding="utf-8"))["settings_key"] == mod._settings_key({"audit": mod.LEVEL_AUDIT, "genome": GRAYSCALE.to_dict()})
    before = unit.read_bytes()
    with pytest.raises(SystemExit, match="other settings"):
        _run(*rerun, "--output-dir", str(tmp_path / "stored"), "--resume")
    with pytest.raises(SystemExit, match="--resume"):
        _run("--output-dir", str(tmp_path / "stored"))
    _run("--output-dir", str(tmp_path / "stored"), "--resume")
    assert unit.read_bytes() == before and len(rates) == 6
    # Only the twins have weights to keep, in a folder beside their unit.
    _run("--stage", "twins", "--output-dir", str(tmp_path / "twins"))
    assert folders == [None] * 6 + [tmp_path / "twins" / "units" / "skull" / "picbreeder_twins"]


# --- recount of stored genomes ----------------------------------------------------------------------------------------


def test_the_recount_corrects_a_stored_fraction_and_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load("recount_live_units")
    folder = tmp_path / "outputs" / "paper1" / "picbreeder_positive_control" / "units" / "toy"
    folder.mkdir(parents=True)
    stored = {"novel_map_fraction": 1.0, "novel_map_fraction_active": 2.0, "col_sweep_straightness": 0.25}
    unit = {"cell": "r1", "genome": ONE_LIVE_UNIT.to_dict(), "audit": {"evolved": stored, "layerize_fp32_sensitivity": 0.0}}
    (folder / "r1_0000.json").write_text(json.dumps(unit), encoding="utf-8")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    mod.main(["--root", str(tmp_path), "--no-sweeps"])
    text = capsys.readouterr().out
    assert "1 reproduced; live-unit fraction changed in 1, largest stored 2.000, mean 2.0000 stored, 1.0000 recounted" in text
    assert "human_bred" in text and "skipped" in text
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before


def test_the_recount_finds_the_active_sweeps_of_the_audit() -> None:
    mod = _load("recount_live_units")
    audit = _tiny_audit(GRAYSCALE, 1e-4, forget_steps=1, num_sweeps=mod.NUM_SWEEPS, sweep_steps=17, sweep_seed=5)["evolved"]
    row = mod.recount(GRAYSCALE, _renderer("picbreeder_hsv").cfg, 5, audit, render_size=SIZE)
    assert row["num_active_sweeps"] == audit["col_sweep_num_active"] < mod.NUM_SWEEPS and row["inactive_not_identical"] == 0
    assert row["active_straightness_low"] == row["active_straightness_high"] == pytest.approx(audit["col_sweep_active_straightness"])


def test_the_selector_audit_replaces_no_pool_made_by_other_code(tmp_path: Path) -> None:
    mod = _load("run_selector_ablated_ufr")
    args = mod.build_parser().parse_args(["--output-dir", str(tmp_path), "--resume", "--arms", "efe_rff_blr", "--seeds", "42"])
    (tmp_path / "summary.json").write_text(json.dumps({"protocol": {"audit": mod._audit_kwargs(args)}}), encoding="utf-8")
    pool = tmp_path / "runs" / "efe_rff_blr_seed42" / "winner_pool.json"
    pool.parent.mkdir(parents=True)
    pool.write_text("{}", encoding="utf-8")
    encoders = {"dinov2": PixelEncoder(target_size=8), "pixel": PixelEncoder(target_size=8)}
    with pytest.raises(SystemExit, match="winner_pool.json exists and is not reused"):
        mod.run_selector_ablated_ufr(args, evolution_encoders=encoders)
    assert pool.read_text(encoding="utf-8") == "{}"


def test_new_statistics_keep_the_fit_rule_of_the_stored_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load("run_selector_ablated_ufr")
    summary = {"records": {mod.REFERENCE_ARM: []}, "seeds": [42], "arms": [mod.REFERENCE_ARM], "protocol": {"twin_parity": {"r2_min": 0.99, "psnr_min_db": 38.0}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    seen: dict[str, Any] = {}
    monkeypatch.setattr(mod, "aggregate_selector_ufr", lambda *a, **k: seen.update(k) or {"fp32_ill_conditioned": {"genomes": []}})
    mod.reaggregate_summary(tmp_path)
    assert (seen["r2_min"], seen["psnr_min"]) == (0.99, 38.0)


def test_finished_forgetting_units_of_the_stored_rule_are_kept(tmp_path: Path) -> None:
    mod = _load("run_cyclic_forgetting")
    unit = tmp_path / "units" / "forget" / "heroes" / "a.json"
    unit.parent.mkdir(parents=True)
    unit.write_text(json.dumps({"settings_key": "k"}), encoding="utf-8")
    args = argparse.Namespace(group=None, stage="forget", allow_zero_weight_tasks=True, graph_only=False, resume=False)
    assert "holds finished forget units" in mod.folder_problem(args, tmp_path, "k")
    args.resume = True
    assert mod.folder_problem(args, tmp_path, "k") is None and "other settings" in mod.folder_problem(args, tmp_path, "other")


@pytest.mark.parametrize("line", ["mode: hsl", "count: many", "count: [1, 2]", "names: a", "flag: 3"])
def test_values_of_a_configuration_file_are_checked_like_flags(line: str, tmp_path: Path) -> None:
    def _parser() -> argparse.ArgumentParser:
        p = argparse.ArgumentParser()
        p.add_argument("--mode", choices=("rgb", "hsv"), default="rgb")
        p.add_argument("--count", type=int, default=1)
        p.add_argument("--names", nargs="+", default=["a"])
        p.add_argument("--flag", action="store_true")
        return p

    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text("mode: hsv\ncount: 3\nnames: [b, c]\nflag: true\n", encoding="utf-8")
    args = parse_args_with_config(_parser(), ["--config", str(good), "--count", "4"])
    assert (args.mode, args.count, args.names, args.flag) == ("hsv", 4, ["b", "c"], True)
    bad.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_args_with_config(_parser(), ["--config", str(bad)])

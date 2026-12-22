"""Twin fit gap and the wide SGD control (stage 2 addendum of 2026-12-10): tiny genomes, 8 to 16 px."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.genome import InnovationTracker, create_initial_genome
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import (
    LayerizedCPPN,
    ReLUCPPN,
    extract_layer_maps_and_pca,
    run_layerized_masked_forgetting,
    train_relu_sgd_twin,
)
from efe_picbreeder.diagnostics.twin_parity import PSNR_MIN, R2_MIN
from efe_picbreeder.diagnostics.wide_control import (
    DEFAULT_WIDE_FACTORS,
    fit_gap_block,
    wide_control_block,
    wide_factor_from_name,
    wide_relu_widths,
    wide_twin_name,
)
from efe_picbreeder.encoder.pixel import PixelEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]

torch.set_num_threads(min(4, torch.get_num_threads()))


def _load_script(name: str) -> Any:
    path = REPO_ROOT / "scripts" / name
    mod_name = f"_wide_control_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_genome(seed: int = 23, size: int = 12) -> tuple[CPPNRenderer, Any]:
    cfg = CPPNConfig(render_size=size, init_hidden_nodes=3, color_mode="hsv")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(cfg, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=1.0, add_conn_rate=0.8)
    for _ in range(2):
        mutate_genome(genome, neat_cfg, cfg, tracker, rng)
    return renderer, genome


# ---------------------------------------------------------------------------
# Wide widths
# ---------------------------------------------------------------------------


def test_wide_relu_widths_scale_hidden_layers_only() -> None:
    assert wide_relu_widths([4, 10, 14, 3], 2) == [4, 20, 28, 3]
    assert wide_relu_widths([4, 10, 14, 3], 4) == [4, 40, 56, 3]
    assert wide_relu_widths([4, 10, 14, 3], 1) == [4, 10, 14, 3]
    assert wide_relu_widths([4, 3], 4) == [4, 3]  # no hidden layer: nothing to widen
    for bad in (0, -2, 1.5):
        with pytest.raises(ValueError):
            wide_relu_widths([4, 10, 3], bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wide_relu_widths([4], 2)
    assert DEFAULT_WIDE_FACTORS == (2, 4)
    assert wide_twin_name(2) == "relu_mlp_w2" and wide_factor_from_name("relu_mlp_w4") == 4
    assert wide_factor_from_name("relu_mlp") is None and wide_factor_from_name("layerized_sgd") is None


def test_wide_relu_twin_from_layerized_widths_trains_and_runs_diagnostics() -> None:
    renderer, genome = _tiny_genome()
    oracle = LayerizedCPPN(genome, renderer)
    w2 = wide_relu_widths(oracle.layer_widths, 2)
    assert len(w2) == len(oracle.layer_widths)
    assert w2[0] == oracle.layer_widths[0] and w2[-1] == oracle.layer_widths[-1]
    assert w2[1:-1] == [2 * w for w in oracle.layer_widths[1:-1]]

    model, info = train_relu_sgd_twin(
        genome=genome, renderer=renderer, layer_widths=w2, steps=5, lr=1e-2, render_size=8, seed=3, max_restarts=1
    )
    assert isinstance(model, ReLUCPPN) and model.layer_widths == w2 and info["layer_widths"] == w2
    assert model.num_parameters() > ReLUCPPN(oracle.layer_widths, renderer).num_parameters()
    assert math.isfinite(info["psnr"]) and math.isfinite(info["r2"])

    maps = extract_layer_maps_and_pca(model, renderer, render_size=8)
    assert maps.total_hidden_neurons == sum(w2[1:-1])
    assert 0.0 <= maps.novel_map_fraction <= 1.0
    fg = run_layerized_masked_forgetting(
        model=model, renderer=renderer, encoder=PixelEncoder(target_size=8, device="cpu"), steps=3, render_size=8
    )
    block = wide_control_block(
        {
            "g": {
                "layerized_efe": {"maps_pca": maps.to_dict(), "masked_forgetting": fg.to_dict()},
                "relu_mlp_w2": {"train_info": info, "maps_pca": maps.to_dict(), "masked_forgetting": fg.to_dict()},
            }
        },
        factors=[2],
    )
    json.dumps(block)  # JSON-ready
    assert block["per_genome"]["g"]["relu_mlp_w2"]["layer_widths"] == w2


# ---------------------------------------------------------------------------
# wide_control aggregate
# ---------------------------------------------------------------------------


def _cond(frac: float, mse: float, drift: float, *, psnr: float | None = None, r2: float | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "maps_pca": {"novel_map_fraction": frac},
        "masked_forgetting": {"held_out_mse": mse, "dinov2_cosine_drift": drift},
    }
    if psnr is not None:
        out["train_info"] = {"psnr": psnr, "r2": r2}
    return out


GOOD = {"psnr": 40.0, "r2": R2_MIN + 0.005}
BAD_FIT = {"psnr": 24.0, "r2": R2_MIN - 0.10}
BAD_R2 = {"psnr": 45.0, "r2": R2_MIN - 0.01}  # a high PSNR does not rescue a low R^2


def _synthetic_genomes() -> dict[str, dict[str, Any]]:
    return {
        "42": {
            "layerized_efe": _cond(0.2, 0.01, 0.05),
            "relu_mlp_w2": _cond(0.5, 0.03, 0.10, **GOOD),
            "relu_mlp_w4": _cond(0.6, 0.04, 0.20, **BAD_FIT),
        },
        "137": {
            "layerized_efe": _cond(0.3, 0.02, 0.07),
            "relu_mlp_w2": _cond(0.7, 0.05, 0.11, **GOOD),
            "relu_mlp_w4": _cond(0.9, 0.06, 0.30, **GOOD),
        },
        "256": {
            "layerized_efe": _cond(0.1, 0.09, 0.50),
            "relu_mlp_w2": _cond(0.0, 0.00, 0.00, **BAD_R2),  # would flip every sign if it entered
            "relu_mlp_w4": _cond(0.8, 0.07, 0.40, **GOOD),
        },
    }


def test_wide_control_aggregate_uses_only_genomes_whose_wide_twin_is_at_parity() -> None:
    block = wide_control_block(_synthetic_genomes(), factors=[2, 4])
    assert block["enabled"] is True and block["parameter_matched"] is False
    assert "not parameter-matched" in block["note"]
    w2, w4 = block["aggregate"]["relu_mlp_w2"], block["aggregate"]["relu_mlp_w4"]
    assert w2["n_genomes"] == 3 and w2["n_at_parity"] == 2
    assert w2["included_genomes"] == ["42", "137"] and w2["excluded_genomes"] == ["256"]
    assert w4["included_genomes"] == ["137", "256"] and w4["excluded_genomes"] == ["42"]

    c = w2["comparisons"]["novel_map_fraction"]
    assert c["status"] == "ok" and c["n"] == 2 and c["genomes_used"] == ["42", "137"]
    assert c["mean_diff"] == pytest.approx(((0.2 - 0.5) + (0.3 - 0.7)) / 2)
    assert c["a_wins"] == 2  # lower fraction is better; EFE lower on both
    assert c["p_two_sided"] == pytest.approx(0.5)  # exact sign-flip floor at n = 2
    assert math.isfinite(c["ci_low"]) and math.isfinite(c["ci_high"])
    assert w2["efe"]["forget_held_out_mse"]["mean"] == pytest.approx(0.015)
    assert w2["wide"]["forget_held_out_mse"]["mean"] == pytest.approx(0.04)

    c4 = w4["comparisons"]["forget_dinov2_cosine_drift"]
    assert c4["mean_diff"] == pytest.approx(((0.07 - 0.30) + (0.50 - 0.40)) / 2)

    # Per-genome entries are reported for every genome, with their parity flags.
    assert block["per_genome"]["256"]["relu_mlp_w2"]["meets_parity"] is False
    assert block["per_genome"]["42"]["relu_mlp_w4"]["meets_parity"] is False
    assert block["per_genome"]["137"]["efe"]["novel_map_fraction"] == pytest.approx(0.3)
    json.dumps(block)


def test_wide_control_without_a_limit_uses_every_genome() -> None:
    block = wide_control_block(_synthetic_genomes(), factors=[2, 4], r2_min=None)
    for name in ("relu_mlp_w2", "relu_mlp_w4"):
        agg = block["aggregate"][name]
        assert agg["n_at_parity"] == agg["n_genomes"] == 3 and agg["excluded_genomes"] == []
    assert block["criterion"]["r2_min"] is None and block["per_genome"]["256"]["relu_mlp_w2"]["r2"] == BAD_R2["r2"]


def test_wide_control_with_no_parity_genome_and_nonfinite_metric() -> None:
    genomes = _synthetic_genomes()
    for g in genomes.values():
        g["relu_mlp_w4"]["train_info"] = dict(BAD_R2)
    genomes["137"]["layerized_efe"]["masked_forgetting"]["held_out_mse"] = float("nan")
    block = wide_control_block(genomes, factors=[2, 4])
    w4 = block["aggregate"]["relu_mlp_w4"]
    assert w4["n_at_parity"] == 0
    assert all(c["status"] == "no_valid_pairs" for c in w4["comparisons"].values())
    mse2 = block["aggregate"]["relu_mlp_w2"]["comparisons"]["forget_held_out_mse"]
    assert mse2["n"] == 1 and mse2["genomes_used"] == ["42"] and mse2["genomes_dropped"] == ["137"]
    # A genome missing the wide record for a width is skipped for that width.
    del genomes["42"]["relu_mlp_w2"]
    assert wide_control_block(genomes, factors=[2])["aggregate"]["relu_mlp_w2"]["n_genomes"] == 2


# ---------------------------------------------------------------------------
# fit_gap
# ---------------------------------------------------------------------------


def test_fit_gap_counts_and_best_values() -> None:
    per_genome = {
        "42": {"layerized_sgd": GOOD, "relu_mlp": GOOD, "relu_mlp_w2": GOOD},
        "137": {"layerized_sgd": {"psnr": 27.3, "r2": 0.92}, "relu_mlp": BAD_FIT, "relu_mlp_w2": GOOD},
        "256": {"layerized_sgd": BAD_R2, "relu_mlp": {"psnr": None}, "relu_mlp_w2": BAD_FIT},
        "1024": {"layerized_sgd": GOOD, "relu_mlp": BAD_R2},  # no wide record
    }
    fg = fit_gap_block(per_genome, required_families=["layerized_sgd", "relu_mlp"], twin_kind="dense")
    assert fg["families"] == ["layerized_sgd", "relu_mlp", "relu_mlp_w2"]
    assert fg["required_families"] == ["layerized_sgd", "relu_mlp"]
    counts = fg["counts"]
    assert counts["num_genomes"] == 4
    assert counts["num_with_required_twins_at_parity"] == 1  # only 42
    assert counts["num_with_any_twin_at_parity"] == 3  # 42, 137 (wide), 1024 (layerized_sgd)
    pf = counts["per_family"]
    assert pf["layerized_sgd"]["n"] == 4 and pf["layerized_sgd"]["n_at_parity"] == 2
    assert pf["layerized_sgd"]["genomes_at_parity"] == ["42", "1024"]
    assert pf["relu_mlp"]["n_at_parity"] == 1
    assert pf["relu_mlp_w2"]["n"] == 3 and pf["relu_mlp_w2"]["n_at_parity"] == 2
    assert pf["layerized_sgd"]["best_psnr_max"] == pytest.approx(45.0)
    g137 = fg["per_genome"]["137"]
    assert g137["layerized_sgd"] == {"best_psnr": 27.3, "best_r2": 0.92, "meets_parity": False}
    assert g137["any_twin_at_parity"] is True and g137["required_twins_at_parity"] is False
    assert math.isnan(fg["per_genome"]["256"]["relu_mlp"]["best_r2"])
    assert fg["per_genome"]["256"]["relu_mlp"]["meets_parity"] is False
    assert fg["criterion"]["r2_min"] == R2_MIN and fg["criterion"]["psnr_min_db"] == PSNR_MIN
    json.dumps(fg)


# ---------------------------------------------------------------------------
# Scripts: pre-specified comparison unchanged, wide control on by default
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("script", ["run_kumar_alignment.py", "run_object_ufr_showdown.py"])
def test_dense_scripts_keep_required_twins_and_default_the_wide_control_on(script: str) -> None:
    mod = _load_script(script)
    assert mod.PARITY_REQUIRED_TWINS == ("layerized_sgd", "relu_mlp")
    assert not any(wide_factor_from_name(t) is not None for t in mod.PARITY_REQUIRED_TWINS)
    parser = mod.build_parser()
    a = parser.parse_args([])
    assert a.wide_control is True and a.wide_factors == [2, 4]
    b = parser.parse_args(["--no-wide-control"])
    assert b.wide_control is False
    c = parser.parse_args(["--wide-factors", "3"])
    assert c.wide_factors == [3]


@pytest.mark.parametrize("script", ["run_ufr_forgetting.py", "run_weight_space_experiment.py"])
def test_sparse_scripts_import_fit_gap(script: str) -> None:
    mod = _load_script(script)
    assert mod.fit_gap_block is fit_gap_block

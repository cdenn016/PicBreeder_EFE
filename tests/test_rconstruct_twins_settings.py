"""Twins of the factorial's random networks: which settings are compared, which audits are reused, and what is stored.

Networks have three hidden units, twins train for two steps and pictures have 16 pixels; a pixel encoder stands in for the
image model.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN
from efe_picbreeder.diagnostics.selector_ufr import audit_genome_against_twins, canonicalize_for_renderer
from efe_picbreeder.encoder import PixelEncoder

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16
SEEDS = ("42", "137")


def _load(name: str) -> ModuleType:
    """Import a script without letting it set more than one thread."""
    argv, sys.argv = sys.argv, [name, "--num-threads", "1"]
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    torch.set_num_threads(1)
    return module


def _renderer() -> CPPNRenderer:
    cfg = load_config(ROOT / "configs/default_rff_dinov2.yaml").cppn
    cfg.render_size = SIZE
    return CPPNRenderer(cfg, device="cpu")


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A factorial with one random network per seed at two learning rates, and a selector table at the first rate."""
    monkeypatch.setattr("efe_picbreeder.encoder.DINOv2Encoder", lambda **kw: PixelEncoder(target_size=8))
    factorial = _load("run_selection_growth_factorial")
    paths = {}
    for name, rate in (("factorial", "3e-3"), ("slow", "1e-4")):
        factorial.main(["--seeds", *SEEDS, "--cells", "R-CONSTRUCT", "--render-size", str(SIZE), "--genomes-per-cell", "1", "--n-hidden", "3",
                        "--n-conns", "10", "--num-sweeps", "2", "--forget-steps", "2", "--forget-lr", rate, "--num-threads", "1",
                        "--output-dir", str(tmp_path / name)])
        paths[name] = tmp_path / name / "summary.json"
    audit = {"num_twins": 1, "render_size": SIZE, "num_sweeps": 2, "forget_steps": 2, "forget_lr": 3e-3, "dense_twin_steps": 2, "dense_twin_lr": 3e-3,
             "dense_twin_target_psnr": 40.0, "dense_twin_max_restarts": 1, "include_sparse": False}
    cells = json.loads(paths["factorial"].read_text(encoding="utf-8"))["records"]
    records = [{"seed": int(s), "rank": 0, "audit": audit_genome_against_twins(Genome.from_dict(cells[s]["R-CONSTRUCT"]["audits"][0]["genome"]),
                                                                              _renderer(), PixelEncoder(target_size=8), **audit)} for s in SEEDS]
    paths["selector"] = tmp_path / "selector.json"
    paths["selector"].write_text(json.dumps({"protocol": {"audit": audit}, "records": {"efe_rff_blr": records}}), encoding="utf-8")
    return paths


def _argv(inputs: dict[str, Path], out: Path, factorial: str = "factorial", *more: str) -> list[str]:
    return ["--seeds", *SEEDS, "--num-twins", "1", "--twin-steps", "2", "--twin-max-restarts", "1", "--num-threads", "1",
            "--factorial-summary", str(inputs[factorial]), "--selector-summary", str(inputs["selector"]), "--output-dir", str(out), *more]


def test_audits_at_another_learning_rate_are_neither_compared_nor_reused(inputs: dict[str, Path], tmp_path: Path) -> None:
    mod, out = _load("run_rconstruct_twins"), tmp_path / "twins"
    with pytest.raises(SystemExit, match="forget_lr=0.0001 differs from the selector table"):
        mod.main(_argv(inputs, tmp_path / "slow_twins", "slow"))
    mod.main(_argv(inputs, out))
    first = (out / "summary.json").read_bytes()
    with pytest.raises(SystemExit, match="--resume"):
        mod.main(_argv(inputs, out))
    # A selector table at the slow rate lets the comparison pass, but the stored audits belong to the other rate.
    table = json.loads(inputs["selector"].read_text(encoding="utf-8"))
    table["protocol"]["audit"]["forget_lr"] = 1e-4
    inputs["selector"].write_text(json.dumps(table), encoding="utf-8")
    with pytest.raises(SystemExit, match="other audit settings"):
        mod.main(_argv(inputs, out, "slow", "--resume"))
    assert (out / "summary.json").read_bytes() == first
    (out / "summary.json").unlink()
    with pytest.raises(SystemExit, match="_g0.json was made with other settings"):
        mod.main(_argv(inputs, out, "slow", "--resume"))


def test_a_second_summary_keeps_the_fit_rule_of_the_first(inputs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod, out = _load("run_rconstruct_twins"), tmp_path / "twins"
    mod.main(_argv(inputs, out))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["statistics"]["parity"]["r2_min"] == mod.R2_MIN
    summary["statistics"]["parity"].update(r2_min=0.99, psnr_min_db=38.0)
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    monkeypatch.setattr(mod, "audit_genome_against_twins", lambda *a, **k: pytest.fail("audited again"))
    mod.main(_argv(inputs, out, "factorial", "--resume"))
    parity = json.loads((out / "summary.json").read_text(encoding="utf-8"))["statistics"]["parity"]
    assert (parity["r2_min"], parity["psnr_min_db"]) == (0.99, 38.0)


def test_the_stored_weights_give_the_twin_again(inputs: dict[str, Path], tmp_path: Path) -> None:
    mod, out = _load("run_rconstruct_twins"), tmp_path / "twins"
    mod.main(_argv(inputs, out))
    unit = json.loads((out / "audits" / "r_construct_seed42_g0.json").read_text(encoding="utf-8"))
    stored: dict[str, Any] = torch.load(out / "audits" / "r_construct_seed42_g0" / "dense_twin_0.pt", weights_only=True)
    cell = json.loads(inputs["factorial"].read_text(encoding="utf-8"))["records"]["42"]["R-CONSTRUCT"]
    renderer = _renderer()
    genome = canonicalize_for_renderer(Genome.from_dict(cell["audits"][0]["genome"]))
    twin = LayerizedCPPN(genome, renderer).clone_model()
    twin.load_state_dict(stored["state_dict"])
    target = renderer.render_batch([genome], render_size=SIZE)
    with torch.no_grad():
        error = float(((twin(render_size=SIZE) - target) ** 2).mean())
    assert stored["dense_twin_r2"] == unit["twins"][0]["dense_twin_r2"]
    assert 1.0 - error / float(target.var(unbiased=False)) == pytest.approx(stored["dense_twin_r2"], abs=1e-3)

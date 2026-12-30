"""The script of run M2 from made-up stored files to its verdict.

Every network is made up and tiny and the encoder is a pixel thumbnail; no archive network and no model is loaded.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, load_config
from efe_picbreeder.cppn import CPPNRenderer
from efe_picbreeder.cppn.picbreeder_import import matched_marginal_random_genome, picbreeder_graph_to_genome
from efe_picbreeder.encoder import PixelEncoder
from test_human_bred_control import _graph

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def _load(name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hb = _load("run_human_bred_control")
m2 = _load("run_degree_preserving_control")


def _stage(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Four bred and three released made-up networks with the files the stored studies would have left."""
    monkeypatch.setattr(hb, "AUDIT", {**hb.AUDIT, "render_size": 16, "num_sweeps": 3})
    monkeypatch.setattr(hb, "SIGN_DRAWS", 2_000)
    monkeypatch.setattr(hb, "load_encoder", lambda: PixelEncoder(target_size=8))
    monkeypatch.setattr(m2, "MIN_WITH_SWAP", 2)
    cfg = load_config(ROOT / "configs/picbreeder_exact_rff.yaml").cppn
    renderer = CPPNRenderer(CPPNConfig(**{**cfg.__dict__, "render_size": 16}), device="cpu")
    auditor = hb.Auditor(renderer, m2.FORGET_STEPS)
    folder = root / "outputs" / "paper1" / "human_bred_control"
    (folder / "units").mkdir(parents=True)
    networks, recount = [], []
    for n in range(4):
        genome = picbreeder_graph_to_genome(_graph(hidden=8 + n, seed=200 + n), cfg)[0]
        rng = random.Random(n)
        rewirings = [matched_marginal_random_genome(genome, cfg, rng, shuffle_biases=True, swap_fallback=True) for _ in range(3)]
        name = f"img_{n}"
        networks.append({"id": name, "root": name, "genome": genome.to_dict()})
        audits = {"network": [auditor(genome.to_dict())], "rewirings": [auditor(g.to_dict()) for g in rewirings]}
        (folder / "units" / f"{name}.json").write_text(json.dumps({"audits": audits}), encoding="utf-8")
        recount += [{"source": "human_bred", "group": arm, "name": f"{name}/{k}", "fraction": a["novel_map_fraction_active"]}
                    for arm, found in audits.items() for k, a in enumerate(found)]
    (folder / "sample.json").write_text(json.dumps({"settings": {"cppn": dict(cfg.__dict__)}, "networks": networks}), encoding="utf-8")
    (root / "outputs" / "paper1" / "live_unit_recount").mkdir()
    (root / "outputs" / "paper1" / "live_unit_recount" / "rows.json").write_text(json.dumps(recount), encoding="utf-8")
    for n, name in enumerate(m2.RELEASED):
        genome = picbreeder_graph_to_genome(_graph(hidden=7 + n, seed=60 + n), cfg)[0]
        audit: dict[str, Any] = hb._audit(genome, renderer, PixelEncoder(target_size=8), {**hb.AUDIT, "forget_steps": m2.FORGET_STEPS})
        path = root / "outputs" / "paper1" / "picbreeder_positive_control" / "units" / name / "picbreeder_levels.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"genome": genome.to_dict(), "audit": audit}), encoding="utf-8")


def test_run_from_the_stored_sample_to_the_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _stage(monkeypatch, tmp_path)
    argv = ["--root", str(tmp_path), "--num-threads", "2"]
    out = tmp_path / "outputs" / "paper1" / "m2_degree_rewirings"
    m2.main([*argv, "--dry-run"])
    assert not out.exists()

    m2.main(argv)
    drawn = json.loads((out / "degrees.json").read_text(encoding="utf-8"))
    assert "degrees.json" in (out / ".gitignore").read_text(encoding="utf-8")
    assert len(drawn["networks"]) == 7 and all(len(n["rewirings"]) == 3 for n in drawn["networks"])
    result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert result["checks"]["1"]["pass"] and result["checks"]["2"]["pass"] and result["checks"]["3"]["pass"]
    assert result["primary"]["n"] == 4 and set(result["released"]) == set(m2.RELEASED)
    assert result["difference_from_unrestricted"]["n"] == 4 and set(result["holm_p"]) == set(hb.PROXIES)
    assert result["verdict"] in ("refuted", "supported", "undecided")
    assert "Verdict" in (out / "M2_REPORT.md").read_text(encoding="utf-8") and (out / "provenance.json").exists()

    with pytest.raises(SystemExit, match="--resume"):
        m2.main(argv)
    monkeypatch.setattr(hb, "load_encoder", lambda: pytest.fail("the analysis needs no encoder"))
    m2.main([*argv, "--stage", "analyze"])
    again = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert again["primary"] == result["primary"]


@pytest.mark.parametrize("low, high, verdict", [(0.05, 0.19, "refuted"), (0.01, 0.4, "supported"), (-0.1, 0.4, "undecided")])
def test_the_primary_reading_takes_its_cases_in_order(low: float, high: float, verdict: str) -> None:
    assert m2.decide(low, high) == verdict

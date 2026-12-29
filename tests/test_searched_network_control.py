"""The script of run M1 on tiny searches with a pixel encoder, from the search to the verdict.

No model is loaded; the searches have a handful of generations of six networks at 16 pixels.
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

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.encoder import PixelEncoder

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
_load("run_degree_preserving_control")
m1 = _load("run_searched_network_control")


def test_pruning_drops_what_reaches_no_output_and_keeps_the_picture() -> None:
    identity, sine = 6, 1
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity) for i in range(4)}
    nodes.update({i: NodeGene(i, NodeKind.OUTPUT, identity) for i in (4, 5, 6)})
    nodes.update({7: NodeGene(7, NodeKind.HIDDEN, sine, 0.1), 8: NodeGene(8, NodeKind.HIDDEN, sine, 0.3),
                  9: NodeGene(9, NodeKind.HIDDEN, sine, 0.5)})
    wiring = [(0, 7, 2.0, True), (7, 4, 1.0, True), (1, 5, 1.0, True), (2, 6, 1.0, True),
              (0, 8, 1.0, True), (8, 4, 3.0, False), (9, 5, 0.5, True)]  # 8 reaches no output; 9 has no input
    conns = {k: ConnGene(u, v, w, on, k) for k, (u, v, w, on) in enumerate(wiring)}
    genome = Genome(genome_id=0, nodes=nodes, connections=conns)
    pruned = m1.prune_to_outputs(genome)
    assert pruned.hidden_ids() == [7, 9] and len(pruned.connections) == 5
    renderer = CPPNRenderer(CPPNConfig(render_size=16), device="cpu")
    torch.testing.assert_close(renderer.render_batch([pruned]), renderer.render_batch([genome]))


def _stage(monkeypatch: pytest.MonkeyPatch, root: Path) -> list[str]:
    build = m1.knn.build_cfg

    def _small(*args: Any, **kwargs: Any) -> Any:
        cfg = build(*args, **kwargs)
        cfg.observer.rff_dim, cfg.observer.preseed_trivial = 16, False
        return cfg

    monkeypatch.setattr(m1.knn, "build_cfg", _small)
    monkeypatch.setattr(m1, "load_search_encoder", lambda: PixelEncoder(target_size=4, normalize=True))
    monkeypatch.setattr(m1, "LATE_GENERATIONS", 2)
    monkeypatch.setattr(m1, "MIN_COMPLETE", 2)
    monkeypatch.setattr(hb, "MIN_HIDDEN", 1)
    monkeypatch.setattr(hb, "AUDIT", {**hb.AUDIT, "render_size": 16, "num_sweeps": 3})
    monkeypatch.setattr(hb, "SIGN_DRAWS", 2_000)
    monkeypatch.setattr(hb, "load_encoder", lambda: PixelEncoder(target_size=8))
    bred = root / "outputs" / "paper1" / "human_bred_control"
    bred.mkdir(parents=True)
    rng = random.Random(0)
    stored = {f"img_{i}": {"rewirings": rng.gauss(0.25, 0.6)} for i in range(20)}
    (bred / "analysis.json").write_text(json.dumps({"composite_by_network": stored}), encoding="utf-8")
    return ["--root", str(root), "--searches", "3", "--generations", "4", "--pop-size", "6", "--num-parents", "2",
            "--render-size", "16", "--num-threads", "2"]


def test_run_from_the_searches_to_the_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path)
    out = tmp_path / "outputs" / "paper1" / "m1_selector_searches"
    m1.main([*argv, "--dry-run"])
    assert not out.exists()

    m1.main(argv)
    for seed in (30_001, 30_002, 30_003):
        winners = json.loads((m1.run_dir(out, seed) / "late_winners.json").read_text(encoding="utf-8"))["winners"]
        assert sorted({w["gen"] for w in winners}) == [2, 3] and len(winners) == 4
    drawn = json.loads((out / "sample.json").read_text(encoding="utf-8"))
    for net in drawn["networks"]:
        assert net["gen"] in (2, 3) and len(net["rewirings"]) == len(net["growths"]) == 3
    result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert result["checks"]["1"]["pass"] and result["checks"]["3"]["pass"]
    assert result["primary"]["n"] == len(drawn["networks"]) == 3
    assert set(result["difference_from_bred"]) == {"stored"} and result["difference_from_bred"]["stored"]["bred_n"] == 20
    assert any("3 searches" in d for d in result["departures"])
    assert "Not the run of the rule" in (out / "M1_REPORT.md").read_text(encoding="utf-8")

    with pytest.raises(SystemExit, match="--resume"):
        m1.main(argv)
    monkeypatch.setattr(m1, "load_search_encoder", lambda: pytest.fail("finished searches are not repeated"))
    m1.main([*argv, "--resume"])
    assert json.loads((out / "analysis.json").read_text(encoding="utf-8"))["primary"] == result["primary"]


def test_bred_lead_is_also_given_with_the_live_shares_recounted(tmp_path: Path) -> None:
    audit = {**{m: 0.5 for m in hb.PROXIES}, "layer_widths": [1]}
    names, rows = ["a", "b", "c"], []
    (tmp_path / "units").mkdir()
    for k, name in enumerate(names):
        rewirings = [{**audit, **{m: 0.1 * (j + 1) + k for m in hb.PROXIES[2:]}} for j in range(3)]
        unit = {"audits": {"network": [audit], "rewirings": rewirings}}
        (tmp_path / "units" / f"{name}.json").write_text(json.dumps(unit), encoding="utf-8")
        for arm, count in (("network", 1), ("rewirings", 3)):
            rows += [{"source": "human_bred", "group": arm, "name": f"{name}/{j}", "fraction": 0.1 * j + 0.2 * k}
                     for j in range(count)]
    (tmp_path / "sample.json").write_text(json.dumps({"networks": [{"id": n} for n in names]}), encoding="utf-8")
    (tmp_path / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    leads = m1.bred_leads(tmp_path, tmp_path / "rows.json")
    assert set(leads) == {"recounted"} and len(leads["recounted"]) == 3

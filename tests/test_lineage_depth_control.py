"""The script of run M7 on a made-up archive, from the sample to the verdict.

Every network is made up and tiny and the encoder is a pixel thumbnail; no archive network and no model is loaded.
"""

from __future__ import annotations

import gzip
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from efe_picbreeder.cppn import CPPNRenderer
from efe_picbreeder.cppn.picbreeder_archive import graph_to_entry
from efe_picbreeder.cppn.picbreeder_import import picbreeder_graph_to_genome
from efe_picbreeder.encoder import PixelEncoder
from test_degree_preserving_control import _load
from test_human_bred_control import CFG, _graph

torch.set_num_threads(2)

hb = _load("run_human_bred_control")
m2 = _load("run_degree_preserving_control")
m7 = _load("run_lineage_depth_control")


def test_depth_counts_the_parents_up_to_the_founder() -> None:
    parents = {"a": None, "b": "a", "c": "b"}
    assert [m7.depth(n, parents) for n in "abc"] == [0, 1, 2]


def test_partners_of_the_same_size_come_first_and_used_families_are_left_out() -> None:
    hidden = {"f1": 12, "f2": 11, "f3": 12, "f4": 15}
    pool = {name: name for name in hidden}
    found = m7.size_partners(12, pool, hidden, {"f1"}, random.Random(0))
    assert found == ["f3", "f2"]


def test_ranks_give_ties_their_mean() -> None:
    assert m7.ranks(np.array([3.0, 1.0, 3.0])).tolist() == [2.5, 1.0, 2.5]
    assert m7.spearman(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) == pytest.approx(1.0)


def _stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Twelve made-up families: six founders alone, six with a descendant two steps down."""
    monkeypatch.setattr(hb, "AUDIT", {**hb.AUDIT, "render_size": 16, "num_sweeps": 3})
    monkeypatch.setattr(hb, "MIN_HIDDEN", 8)
    monkeypatch.setattr(hb, "SIGN_DRAWS", 2_000)
    monkeypatch.setattr(hb, "load_encoder", lambda: PixelEncoder(target_size=8))
    monkeypatch.setattr(m7, "MIN_PAIRS", 2)
    archive = tmp_path / "data" / "picbreeder_human_archive"
    archive.mkdir(parents=True)
    released = [_graph(hidden=6 + i, seed=50 + i, color=i > 0) for i in range(3)]
    entries, parent = {}, {}
    number = 0

    def _add(graph, source=None) -> str:
        nonlocal number
        number += 1
        name = f"img_{number:06d}"
        entries[name] = graph_to_entry(graph)
        if source:
            parent[name] = source
        return name

    for i in range(6):
        _add(_graph(hidden=10, seed=300 + i))
    for i in range(6):
        root = _add(_graph(hidden=30, seed=400 + i))  # too large to pair with: the founders above are used
        child = _add(_graph(hidden=30, seed=500 + i), root)
        _add(_graph(hidden=10, seed=600 + i), child)
    for g in released:
        _add(g)
    with gzip.open(archive / "genomes.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(entries, fh)
    meta = {"entries": [{"id": k, "source_entry_ids": [parent[k]] if k in parent else []} for k in entries]}
    (archive / "archive_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    names = dict(zip(hb.GENOMES, released))
    monkeypatch.setattr(hb, "load_picbreeder_zip", lambda path: names[Path(path).stem])
    monkeypatch.setattr(hb, "MAX_HIDDEN", 20)
    zips = tmp_path / "data" / "external" / "kumar2025_fer_picbreeder_genomes"
    zips.mkdir(parents=True)
    renderer = CPPNRenderer(CFG, device="cpu")
    control = tmp_path / "outputs" / "paper1" / "picbreeder_positive_control"
    for name, g in names.items():
        zipfile.ZipFile(zips / f"{name}.zip", "w").close()
        genome = picbreeder_graph_to_genome(g, CFG)[0]
        audit = hb._audit(genome, renderer, PixelEncoder(target_size=8), {**hb.AUDIT, "forget_steps": m2.FORGET_STEPS})
        path = control / "units" / name / "picbreeder_levels.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"genome": genome.to_dict(), "audit": audit}), encoding="utf-8")
    monkeypatch.setattr(m7, "REPO_ROOT", Path(__file__).resolve().parents[1])
    return ["--root", str(tmp_path), "--num-threads", "2"]


def test_run_from_the_archive_to_the_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path)
    out = tmp_path / "outputs" / "paper1" / "m7_lineage_depth"
    m7.main([*argv, "--dry-run"])
    assert not out.exists()

    m7.main(argv)
    drawn = json.loads((out / "lineage.json").read_text(encoding="utf-8"))
    assert "lineage.json" in (out / ".gitignore").read_text(encoding="utf-8")
    roots = [p[g]["root"] for p in drawn["pairs"] for g in m7.GROUPS]
    assert len(roots) == len(set(roots))
    assert all(p["deep"]["depth"] >= m7.DEEP and p["founder"]["depth"] == 0 for p in drawn["pairs"])
    assert all(abs(p["deep"]["num_hidden"] - p["founder"]["num_hidden"]) <= m7.SIZE_TOLERANCE for p in drawn["pairs"])
    result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert result["checks"]["1"]["pass"] and result["checks"]["2"]["pass"] and result["checks"]["4"]["pass"]
    assert result["primary"]["n"] == len(drawn["pairs"]) and set(result["holm_p"]) == set(hb.PROXIES)
    assert "Verdict" in (out / "M7_REPORT.md").read_text(encoding="utf-8") and (out / "provenance.json").exists()

    with pytest.raises(SystemExit, match="--resume"):
        m7.main(argv)
    monkeypatch.setattr(hb, "load_encoder", lambda: pytest.fail("the analysis needs no encoder"))
    m7.main([*argv, "--stage", "analyze"])
    again = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert again["primary"] == result["primary"]

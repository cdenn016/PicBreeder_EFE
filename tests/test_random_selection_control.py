r"""Experiment M8 on made-up runs: sample, nulls with the network's ``outAct``, audit and verdict."""

from __future__ import annotations

import gzip
import importlib.util
import json
import random
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image

from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.picbreeder_import import (
    INPUT_LABELS,
    PicbreederGraph,
    PicbreederLink,
    PicbreederNode,
    picbreeder_graph_to_genome,
)
from efe_picbreeder.encoder import PixelEncoder

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("sin", "sigmoid", "gaussian", "cos")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rs = _load("run_random_selection_control")


def _entry(seed: int, hidden: int = 12, weight: float = 2.0) -> dict[str, Any]:
    """A made-up network in the format of a run: every node is evaluated, two outputs pass through ``outAct``."""
    rng = random.Random(seed)
    keys = list(range(3, 3 + hidden))
    nodes = [{"key": k, "activation": "identity"} for k in (-1, -2, -3, -4)]
    nodes += [{"key": k, "activation": rng.choice(NAMES)} for k in (0, 1, 2, *keys)]
    links = []
    for i, key in enumerate(keys):
        sources = rng.sample([-1, -2, -3, -4], 2) + ([keys[i - 1]] if i else [])
        links += [{"from": s, "to": key, "weight": rng.gauss(0.0, weight), "enabled": True} for s in sources]
    for output in (0, 1, 2):
        links += [{"from": s, "to": output, "weight": rng.gauss(0.0, weight), "enabled": True} for s in (keys[-1], keys[output], -1)]
    return {"nodes": nodes, "connections": links, "outAct": ["identity", rng.choice(NAMES), rng.choice(NAMES)]}


def _released(seed: int, color: bool) -> PicbreederGraph:
    rng = random.Random(seed)
    nodes = {label: PicbreederNode(label, label, "in", "identity", 0.0) for label in INPUT_LABELS}
    links: list[PicbreederLink] = []
    previous = "x"
    for i in range(6):
        key = f"h{i}"
        nodes[key] = PicbreederNode(key, "", "hidden", rng.choice(NAMES), 0.0)
        links += [PicbreederLink(s, key, rng.gauss(0.0, 1.5)) for s in (previous, "d")]
        previous = key
    outputs: dict[str, str | None] = {"h": None, "s": None, "v": "v"}
    for key in ("v", "hue", "sat") if color else ("v",):
        nodes[key] = PicbreederNode(key, "", "out", "gaussian", 0.0)
        links += [PicbreederLink(s, key, rng.gauss(0.0, 1.5)) for s in (previous, "y")]
    if color:
        outputs = {"h": "hue", "s": "sat", "v": "v"}
    return PicbreederGraph(nodes=nodes, links=tuple(links), inputs={k: k for k in INPUT_LABELS}, outputs=outputs, grayscale=not color)


def _stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Three made-up runs with thumbnails, released files, a stored control and a stored human-bred sample."""
    monkeypatch.setattr(rs.human, "AUDIT", {**rs.human.AUDIT, "render_size": 16, "num_sweeps": 3})
    monkeypatch.setattr(rs.human, "SIGN_DRAWS", 2_000)
    monkeypatch.setattr(rs.human, "load_encoder", lambda: PixelEncoder(target_size=8))
    released = [_released(50 + i, color=i > 0) for i in range(3)]
    names = dict(zip(rs.human.GENOMES, released))
    monkeypatch.setattr(rs, "load_picbreeder_zip", lambda path: names[Path(path).stem])
    cfg = rs.load_config(ROOT / rs.human.BASE_CONFIG).cppn
    renderer = CPPNRenderer(cfg, device="cpu")

    archive = tmp_path / "archive"
    for run in rs.RUNS:
        entries = {f"img_{i + 1:06d}": _entry(100 * run + i) for i in range(4)}
        entries["img_000005"] = _entry(100 * run + 4, weight=300.0)  # beyond the engine's clamp
        folder = archive / f"s{run}"
        folder.mkdir(parents=True)
        with gzip.open(archive / f"random_s{run}_genomes.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(entries, fh)
        records = [{"id": k, "source_entry_ids": ["img_000001"] if k == "img_000002" else [], "color_enabled": k != "img_000003"}
                   for k in entries]
        (folder / "archive_metadata.json").write_text(json.dumps({"entries": records}), encoding="utf-8")
        sheet = np.zeros((2560, 2560, 3), dtype=np.uint8)
        for i, (name, entry) in enumerate(entries.items()):
            color = name != "img_000003"
            base, _ = rs.import_entry({**entry, "outAct": None}, color, cfg)
            image = renderer.render_batch([rs.apply_out_act(base, entry["outAct"], color)], render_size=128)[0]
            sheet[:128, 128 * i:128 * (i + 1)] = (image.double().permute(1, 2, 0).numpy() * 255).round()
        Image.fromarray(sheet).save(folder / "sheet_000.webp", lossless=True)

    control, zips, humans = tmp_path / "control", tmp_path / "zips", tmp_path / "human"
    zips.mkdir()
    for name, graph in names.items():
        zipfile.ZipFile(zips / f"{name}.zip", "w").close()
        genome = picbreeder_graph_to_genome(graph, cfg)[0]
        audit = rs.human._audit(genome, renderer, PixelEncoder(target_size=8), {**rs.human.AUDIT, "forget_steps": 2})
        path = control / "units" / name / "picbreeder_levels.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"genome": genome.to_dict(), "audit": audit}), encoding="utf-8")
    (humans / "units").mkdir(parents=True)
    rng = random.Random(0)
    (humans / "sample.json").write_text(json.dumps({"networks": [{"id": f"h{i}", "root": f"r{i}"} for i in range(5)]}), encoding="utf-8")
    for i in range(5):
        audits = {arm: [{m: rng.random() for m in rs.human.PROXIES} for _ in range(1 if arm == "network" else 3)]
                  for arm in ("network", *rs.ARMS)}
        (humans / "units" / f"h{i}.json").write_text(json.dumps({"id": f"h{i}", "audits": audits}), encoding="utf-8")
    return ["--archive-dir", str(archive), "--output-dir", str(tmp_path / "out"), "--control-dir", str(control),
            "--released-dir", str(zips), "--human-dir", str(humans), "--num-threads", "2"]


@pytest.mark.parametrize("ci95, expected", [((0.21, 0.4), "supported"), ((0.01, 0.19), "refuted"), ((-0.1, 0.3), "undecided"),
                                            ((-0.2, 0.1), "refuted"), ((0.05, 0.3), "supported")])
def test_the_primary_reading(ci95: tuple[float, float], expected: str) -> None:
    assert rs.decide(ci95) == expected


def test_run_from_sample_to_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv, out = _stage(monkeypatch, tmp_path), tmp_path / "out"
    rs.main([*argv, "--n", "5", "--dry-run"])
    assert "READY: yes" in capsys.readouterr().out and not out.exists()

    rs.main([*argv, "--n", "5", "--stage", "sample"])
    sample = json.loads((out / "sample.json").read_text(encoding="utf-8"))
    assert "sample.json" in (out / ".gitignore").read_text(encoding="utf-8")
    assert sample["report"]["thumbnails"]["pass"]
    assert len(sample["networks"]) == 5 and len({n["root"] for n in sample["networks"]}) == 5
    for net in sample["networks"]:
        assert not net["id"].endswith("img_000005") and len(net["rewirings"]) == len(net["growths"]) == 3
        outputs = lambda g: [Genome.from_dict(g).nodes[o].activation_id for o in Genome.from_dict(g).output_ids()]  # noqa: E731
        given = [(k, ACTIVATION_NAME_TO_ID[g]) for k, g in enumerate(net["out_act"]) if g != "identity" and (net["color"] or k == 2)]
        for graph in (net["genome"], *net["rewirings"], *net["growths"]):
            own = outputs(graph)
            assert [own[k] for k, _ in given] == [g for _, g in given]
            assert own == outputs(net["genome"]) and rs.human.same_parts(Genome.from_dict(net["genome"]), Genome.from_dict(graph))

    rs.main([*argv, "--n", "5", "--resume", "--go-on"])
    text = capsys.readouterr().out.split("reused", 1)[1]  # what the analysis prints
    order = [text.index(k) for k in ("CHECK 1", "CHECK 2", "CHECK 3", "CHECK 4", "PRIMARY", "VERDICT")]
    assert order == sorted(order) and "CHECK 1 [PASS]" in text and "CHECK 2 [PASS]" in text
    assert "NOT THE RULE" in next(line for line in text.splitlines() if line.startswith("VERDICT"))
    report = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert report["primary"]["n"] == 5 and report["verdict"] in ("refuted", "supported", "undecided")
    assert report["beside_human"]["families"] == [5, 5]
    assert (out / "REPORT.md").exists() and (out / "analysis.json.provenance.json").exists()

"""Archive importer, neutral growth and stage 1 of the human-bred control (protocol 8).

Every network here is made up and tiny, and the encoder is a pixel thumbnail; no archive network and no model is loaded.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from efe_picbreeder.config import load_config
from efe_picbreeder.cppn import CPPNRenderer, Genome
from efe_picbreeder.cppn.picbreeder_archive import (
    WEIGHT_SCALE,
    entry_to_graph,
    founding_root,
    graph_to_entry,
    import_entry,
    read_genomes,
    read_parents,
    wiring_signature,
)
from efe_picbreeder.cppn.picbreeder_import import (
    INPUT_LABELS,
    PicbreederGraph,
    PicbreederLink,
    PicbreederNode,
    picbreeder_graph_to_genome,
    reference_forward,
)
from efe_picbreeder.diagnostics.weight_space import neutral_growth_genome
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.stats import exact_sign_flip_test

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hb = _load("run_human_bred_control")
CFG = load_config(ROOT / "configs/picbreeder_exact_rff.yaml").cppn


def _graph(hidden: int = 5, seed: int = 0, color: bool = True, dead: bool = False) -> PicbreederGraph:
    """Feedforward network in the form of the released files; with ``color`` its brightness feeds hue."""
    rng = random.Random(seed)
    nodes = {label: PicbreederNode(label, label, "in", "identity", 0.0) for label in INPUT_LABELS}
    links: list[PicbreederLink] = []

    def _add(key: str, activation: str, kind: str, sources: list[str]) -> None:
        nodes[key] = PicbreederNode(key, "", kind, activation, 0.0)
        links.extend(PicbreederLink(s, key, rng.gauss(0.0, 1.5)) for s in sources)

    earlier: list[str] = []
    for i in range(hidden):
        own = [earlier[-1]] if earlier else []
        _add(f"h{i}", rng.choice(["gaussian", "sin", "cos", "sigmoid"]), "hidden", own + rng.sample(list(INPUT_LABELS), 2))
        earlier.append(f"h{i}")
    if dead:
        _add("dead", "sin", "hidden", ["x"])
    _add("v", "gaussian", "out", [earlier[-1], earlier[0], "d"])
    outputs: dict[str, str | None] = {"h": None, "s": None, "v": "v"}
    if color:
        _add("hue", "sin", "out", ["v", earlier[0]])
        _add("sat", "sigmoid", "out", [earlier[-1], "x"])
        outputs = {"h": "hue", "s": "sat", "v": "v"}
    return PicbreederGraph(nodes=nodes, links=tuple(links), inputs={k: k for k in INPUT_LABELS}, outputs=outputs, grayscale=not color)


def _genome(**kwargs: Any) -> Genome:
    return picbreeder_graph_to_genome(_graph(**kwargs), CFG)[0]


# --- importer -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("color", [True, False])
def test_archive_format_and_back_gives_the_same_genome(color: bool) -> None:
    graph = _graph(color=color, dead=True)
    entry = graph_to_entry(graph)
    direct, info = picbreeder_graph_to_genome(graph, CFG)
    back, info_back = import_entry(entry, CFG)
    assert info["pruned_nodes"] == 1 and info_back["grayscale"] is (not color)
    assert info_back["split_outputs"] == info["split_outputs"] == (["v"] if color else [])
    assert [vars(n) for n in back.nodes.values()] == [vars(n) for n in direct.nodes.values()]
    for a, b in zip(back.connections.values(), direct.connections.values(), strict=True):
        assert (a.in_id, a.out_id) == (b.in_id, b.out_id) and a.weight == pytest.approx(b.weight, rel=1e-15)
    assert wiring_signature(back) == wiring_signature(direct)


def test_scaling_of_the_web_viewer() -> None:
    graph = _graph(seed=3)
    entry = graph_to_entry(graph)
    assert WEIGHT_SCALE == {-1: 128 / 127, -2: 128 / 127, -3: 128 / 127 * 1.4 / math.sqrt(2)}
    keys = {"x": -1, "y": -2, "d": -3, "bias": -4}
    for link, conn in zip(graph.links, entry["connections"]):
        factor = {"x": 128 / 127, "y": 128 / 127, "d": 128 / 127 * 1.4 / math.sqrt(2)}.get(link.source, 1.0)
        assert conn["weight"] == pytest.approx(link.weight * factor, rel=1e-15)
        assert link.source not in keys or conn["from"] == keys[link.source]
    # The viewer's coordinates undo the factors: x runs over linspace(-1, 1, R) * 127 / 128 and d = sqrt(2) * hypot(x, y).
    x, y = 0.3, -0.8
    assert WEIGHT_SCALE[-3] * math.sqrt(2) * math.hypot(x * 127 / 128, y * 127 / 128) == pytest.approx(1.4 * math.hypot(x, y))


def test_render_equals_the_original_renderer() -> None:
    for color in (True, False):
        graph = _graph(seed=5, color=color)
        genome, _ = import_entry(graph_to_entry(graph), CFG)
        image = CPPNRenderer(CFG, device="cpu").render_batch([genome], render_size=24)[0].double().numpy()  # (3, 24, 24)
        assert image.std() > 0.01
        assert np.abs(image - reference_forward(graph, 24)["rgb"]).max() < 1e-4


def test_unknown_content_is_refused() -> None:
    entry = graph_to_entry(_graph())
    entry["nodes"][-1] = {**entry["nodes"][-1], "activation": "relu"}
    with pytest.raises(ValueError, match="relu"):
        entry_to_graph(entry)


def test_signature_ignores_names_and_order_but_not_weights_or_wiring() -> None:
    entry = graph_to_entry(_graph(seed=2))
    hidden = [n["key"] for n in entry["nodes"] if n["key"] >= 3]
    rename = dict(zip(hidden, random.Random(1).sample(hidden, len(hidden))))
    renamed = {"nodes": [{**n, "key": rename.get(n["key"], n["key"])} for n in entry["nodes"]][::-1],
               "connections": [{**c, "from": rename.get(c["from"], c["from"]), "to": rename.get(c["to"], c["to"])} for c in entry["connections"]][::-1]}
    changed = json.loads(json.dumps(entry))
    changed["connections"][0]["weight"] *= 1.001
    own = wiring_signature(import_entry(entry, CFG)[0])
    assert wiring_signature(import_entry(renamed, CFG)[0]) == own
    assert wiring_signature(import_entry(changed, CFG)[0]) != own


def test_founding_roots() -> None:
    parents = {"a": None, "b": "a", "c": "b", "d": "gone", "e": "gone", "p": "q", "q": "p"}
    assert [founding_root(k, parents) for k in ("a", "b", "c", "d", "e")] == ["a", "a", "a", "gone", "gone"]
    with pytest.raises(ValueError, match="cycle"):
        founding_root("p", parents)


# --- neutral growth -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("color", [True, False])
def test_growth_has_the_parts_of_its_source(color: bool) -> None:
    source = _genome(hidden=9, seed=4, color=color)
    seen = set()
    for seed in range(8):
        g = neutral_growth_genome(source, random.Random(seed))
        assert hb.same_parts(source, g)
        g.topological_depths()  # raises on a cycle
        links = [(c.in_id, c.out_id) for c in g.enabled_connections()]
        assert len(set(links)) == len(links) == len(source.enabled_connections())
        from efe_picbreeder.cppn.picbreeder_import import _reachable
        assert set(g.hidden_ids()) <= _reachable(g.input_ids(), set(links)) & _reachable(g.output_ids(), {(v, u) for u, v in links})
        if not color:  # hue and saturation are not in use and keep their link of weight zero
            assert [(c.in_id, c.weight) for o in g.output_ids()[:2] for c in g.enabled_connections() if c.out_id == o] == [(3, 0.0), (3, 0.0)]
        seen.add(wiring_signature(g))
    assert len(seen) == 8
    assert wiring_signature(neutral_growth_genome(source, random.Random(0))) in seen


def test_growth_by_splits_alone_is_a_chain() -> None:
    """With one link per node and output nothing but splits is left, so that every node has one input."""
    source = _genome(hidden=6, seed=0, color=False)
    first: dict[int, int] = {}
    for k, c in source.connections.items():
        first.setdefault(c.out_id, k)
    source.connections = {k: source.connections[k] for k in first.values()}
    g = neutral_growth_genome(source, random.Random(3))
    assert sorted(c.out_id for c in g.enabled_connections()) == sorted([*g.output_ids(), *g.hidden_ids()])
    assert g.max_depth == 7


def test_growth_without_room_is_refused() -> None:
    source = _genome(hidden=2, seed=0, color=False)
    n = max(source.connections)
    template = source.connections[n]
    for i in range(40):  # more links than any graph on two hidden nodes can hold
        extra = template.clone()
        extra.innovation_id = n + 1 + i
        source.connections[extra.innovation_id] = extra
    with pytest.raises(ValueError, match="no room"):
        neutral_growth_genome(source, random.Random(0))


# --- statistics -----------------------------------------------------------------------------------------------------

def test_random_sign_flip_agrees_with_the_enumeration() -> None:
    rng = np.random.default_rng(0)
    d = np.stack([rng.normal(0.5, 1.0, 12), rng.normal(0.0, 1.0, 12), np.zeros(12)], axis=1)  # (12, 3)
    p = hb.random_sign_flip(d, draws=100_000, seed=1, block=7_000)
    for k in range(3):
        assert p[k] == pytest.approx(exact_sign_flip_test(d[:, k])["p_two_sided"], abs=0.006)
    assert np.array_equal(p, hb.random_sign_flip(d, draws=100_000, seed=1, block=7_000))


def _proxies(novel: float = 0.8, live: float = 0.8, sym: float = 0.5, straight: float = 0.2, jitter: float = 0.02) -> dict[str, float]:
    return dict(zip(hb.PROXIES, (novel, live, sym, straight, jitter)))


def test_components_are_signed_toward_reuse_and_count_the_shares_once() -> None:
    base = hb.components(_proxies())
    assert base.shape == (4,)
    better = hb.components(_proxies(novel=0.6, live=0.7, sym=0.4, straight=0.3, jitter=0.01))
    assert (better > base).all()
    assert (better - base)[0] == pytest.approx(0.15)


def test_excess_is_in_units_of_the_pooled_sd_within_nulls() -> None:
    nulls = np.array([[[0.0], [1.0], [2.0]], [[10.0], [12.0], [14.0]]])  # (networks, draws, values); SDs 1 and 2
    own = np.array([[1.0], [15.0]])
    score, sd = hb.excess(own, nulls)
    assert sd[0] == pytest.approx(math.sqrt(2.5))
    assert score[:, 0] == pytest.approx([0.0, 3.0 / math.sqrt(2.5)])


def test_spread_ratio_recovers_the_spread_of_the_networks() -> None:
    rng = np.random.default_rng(3)
    for k in (1.0, 2.0):
        nulls = rng.normal(0.0, 0.6, (20_000, 3))
        own = rng.normal(0.3, 0.6 * k, 20_000)
        assert hb.spread_ratio(own - nulls.mean(axis=1), nulls) == pytest.approx(k, abs=0.04)


def test_roots_are_the_units() -> None:
    values = np.array([[1.0], [3.0], [5.0]])
    assert hb.root_means(values, ["r", "s", "r"])[:, 0].tolist() == [3.0, 3.0]


@pytest.mark.parametrize("rewirings, growths, expected", [
    ((-0.1, 0.19), (0.1, 0.3), ("refuted", None)),
    ((0.05, 0.19), (0.1, 0.3), ("refuted", None)),  # both criteria: the refutation counts
    ((0.05, 0.40), (0.1, 0.3), ("supported", "registers breeding")),
    ((0.05, 0.40), (-0.1, 0.3), ("supported", "registers growth")),
    ((-0.05, 0.40), (0.1, 0.3), ("undecided", None)),
    ((0.0, 0.40), (0.1, 0.3), ("undecided", None)),
])
def test_decision_rule(rewirings: tuple[float, float], growths: tuple[float, float], expected: tuple[str, str | None]) -> None:
    assert hb.decide(rewirings, growths) == expected


# --- sample ---------------------------------------------------------------------------------------------------------

def test_order_of_the_draw_is_stable_and_takes_one_network_per_root_first() -> None:
    members = {f"r{i:02d}": [f"n{i:02d}_{k}" for k in range(1 + i % 5)] for i in range(20)}
    order = hb.draw_order(members, seed=1)
    assert order == hb.draw_order({k: members[k][::-1] for k in reversed(members)}, seed=1)
    assert len({r for r, _ in order[:20]}) == 20
    counts = {r: sum(q == r for q, _ in order) for r in members}
    assert counts == {r: min(3, len(m)) for r, m in members.items()}


def test_constant_pictures_are_drawn_again_and_counted() -> None:
    renderer = CPPNRenderer(CFG, device="cpu")
    good, flat = _genome(seed=1), _genome(seed=1)
    for c in flat.connections.values():
        c.weight = 0.0
    queue = [flat, flat, good]
    graph, record = hb.draw_usable(lambda info: queue.pop(0), renderer, size=16)
    assert graph is good and record["constant"] == 2 and record["roundoff"] == 0


def test_thumbnail_correlation_and_cell() -> None:
    sheet = np.zeros((2560, 2560, 3), dtype=np.uint8)
    sheet[128:256, 256:384] = 200  # row 1, column 2
    assert hb.sheet_cell(sheet, 22).min() == pytest.approx(200 / 255) and hb.sheet_cell(sheet, 21).max() == 0.0
    a = np.random.default_rng(0).random((3, 8, 8))
    assert hb.thumbnail_correlation(a, a) == pytest.approx(1.0)
    assert hb.thumbnail_correlation(a, 1.0 - a) == pytest.approx(-1.0)
    flat = np.full((3, 8, 8), 0.5)
    assert hb.thumbnail_correlation(flat, flat + 0.001) == 1.0 and hb.thumbnail_correlation(a, flat) == 0.0


# --- the script on a made-up archive --------------------------------------------------------------------------------

def _stage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, networks: int = 14) -> list[str]:
    """A made-up archive, thumbnails, released files and stored control, and small settings."""
    graphs = [_graph(hidden=10 + i % 3, seed=100 + i, color=i % 2 == 0) for i in range(networks)]
    released = [_graph(hidden=6 + i, seed=50 + i, color=i > 0) for i in range(3)]
    archive = tmp_path / "archive"
    archive.mkdir()
    shown = [*graphs, released[1], released[0], released[2]]
    entries = {f"img_{i + 1:06d}": graph_to_entry(g) for i, g in enumerate(shown)}
    with gzip.open(archive / "genomes.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(entries, fh)
    parent = {"img_000002": "img_000001"}
    meta = {"n": len(entries), "source": "made up", "entries": [
        {"id": k, "source_entry_ids": [parent[k]] if k in parent else [], "agent_id": "human"} for k in entries]}
    (archive / "archive_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    sheet = np.zeros((2560, 2560, 3), dtype=np.uint8)
    for i, g in enumerate(shown):
        r, c = divmod(i, 20)
        sheet[128 * r:128 * (r + 1), 128 * c:128 * (c + 1)] = (reference_forward(g, 128)["rgb"].transpose(1, 2, 0) * 255).round()
    Image.fromarray(sheet).save(archive / "sheet_000.webp", lossless=True)

    monkeypatch.setattr(hb, "AUDIT", {**hb.AUDIT, "render_size": 16, "num_sweeps": 3})
    monkeypatch.setattr(hb, "MIN_HIDDEN", 8)
    monkeypatch.setattr(hb, "ARCHIVE_SIZE", len(shown))
    monkeypatch.setattr(hb, "GRAY_SHEETS", 1)
    monkeypatch.setattr(hb, "SIGN_DRAWS", 2_000)
    monkeypatch.setattr(hb, "load_encoder", lambda: PixelEncoder(target_size=8))
    names = dict(zip(hb.GENOMES, released))
    monkeypatch.setattr(hb, "load_picbreeder_zip", lambda path: names[Path(path).stem])
    control, zips = tmp_path / "control", tmp_path / "zips"
    zips.mkdir()
    renderer = CPPNRenderer(CFG, device="cpu")
    for name, g in names.items():
        zipfile.ZipFile(zips / f"{name}.zip", "w").close()
        genome = picbreeder_graph_to_genome(g, CFG)[0]
        audit = hb._audit(genome, renderer, PixelEncoder(target_size=8), {**hb.AUDIT, "forget_steps": 2})
        path = control / "units" / name / "picbreeder_levels.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"genome": genome.to_dict(), "audit": audit}), encoding="utf-8")
    return ["--genomes", str(archive / "genomes.json.gz"), "--output-dir", str(tmp_path / "out"), "--control-dir", str(control),
            "--released-dir", str(zips), "--num-threads", "2"]


def test_run_from_sample_to_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv, out = _stage(monkeypatch, tmp_path), tmp_path / "out"
    hb.main([*argv, "--n", "4", "--dry-run"])
    text = capsys.readouterr().out
    assert "READY: yes" in text and not out.exists()

    hb.main([*argv, "--n", "4", "--stage", "sample"])
    sample = json.loads((out / "sample.json").read_text(encoding="utf-8"))
    assert "sample.json" in (out / ".gitignore").read_text(encoding="utf-8")
    assert len(sample["networks"]) == 4 and len({n["root"] for n in sample["networks"]}) == 4
    for net in sample["networks"]:
        assert {"id", "root", "num_hidden", "tier_one_task", "genome", "rewirings", "growths"} <= set(net)
        assert net["tier_one_task"] is None and len(net["rewirings"]) == len(net["growths"]) == 3
        assert net["id"] not in ("img_000015", "img_000016", "img_000017")  # the released networks, found by content
        assert all(hb.same_parts(Genome.from_dict(net["genome"]), Genome.from_dict(g)) for g in [*net["rewirings"], *net["growths"]])
    assert sample["report"]["released_in_archive"] == {"skull": ["img_000016"], "butterfly": ["img_000015"], "apple": ["img_000017"]}
    assert sample["report"]["thumbnails"]["pass"] and sample["report"]["depth"]["ratio"] > 0

    hb.main([*argv, "--n", "4", "--resume", "--go-on"])
    text = capsys.readouterr().out.split("reused", 1)[1]  # what the analysis prints
    order = [text.index(k) for k in ("CHECK 1", "CHECK 2", "CHECK 3", "CHECK 4", "PRIMARY", "VERDICT")]
    assert order == sorted(order) and "CHECK 1 [PASS]" in text and "CHECK 2 [PASS]" in text
    verdict = next(line for line in text.splitlines() if line.startswith("VERDICT"))
    assert "NOT THE PROTOCOL" in verdict
    report = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert set(report["holm_p"]) == set(hb.PROXIES) and report["primary"]["n"] == 4
    assert (out / "REPORT.md").exists() and (out / "analysis.json.provenance.json").exists()

    # A larger sample keeps the first networks and their finished units.
    units = {p.name: p.stat().st_mtime_ns for p in (out / "units").glob("img_*.json")}
    hb.main([*argv, "--n", "6", "--resume", "--go-on"])
    larger = json.loads((out / "sample.json").read_text(encoding="utf-8"))
    assert larger["networks"][:4] == sample["networks"] and len(larger["networks"]) == 6
    assert {p.name: p.stat().st_mtime_ns for p in (out / "units").glob("img_*.json") if p.name in units} == units
    with pytest.raises(SystemExit, match="--resume"):
        hb.main([*argv, "--n", "6"])


def test_run_refuses_to_start_without_metadata_or_sheet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = _stage(monkeypatch, tmp_path, networks=6)
    (tmp_path / "archive" / "archive_metadata.json").unlink()
    (tmp_path / "archive" / "sheet_000.webp").unlink()
    hb.main([*argv, "--dry-run"])
    text = capsys.readouterr().out
    assert "archive_metadata.json" in text and hb.find_sheets(tmp_path / "archive")[0][0].name in text and "READY: no" in text
    with pytest.raises(SystemExit, match="cannot start"):
        hb.main(argv)
    assert not (tmp_path / "out").exists()


def test_failed_depth_check_stops_before_the_audit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path)
    monkeypatch.setattr(hb, "DEPTH_TOLERANCE", -1.0)
    with pytest.raises(SystemExit, match="CHECK 3"):
        hb.main([*argv, "--n", "3"])
    assert not (tmp_path / "out" / "units").exists()


def test_thumbnails_are_compared_after_lossy_coding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    graphs = [_graph(hidden=8, seed=i) for i in range(8)]
    sheet = np.zeros((2560, 2560, 3))
    for i, g in enumerate(graphs):
        sheet[:128, 128 * i:128 * (i + 1)] = reference_forward(g, 128)["rgb"].transpose(1, 2, 0)
    Image.fromarray((sheet * 255).round().astype(np.uint8)).save(tmp_path / "sheet_000.webp", quality=80)
    renderer, names = CPPNRenderer(CFG, device="cpu"), [str(i) for i in range(8)]
    right = {n: picbreeder_graph_to_genome(g, CFG)[0] for n, g in zip(names, graphs)}
    check = hb.check_thumbnails([tmp_path / "sheet_000.webp"], right, {"1"}, renderer)
    coded = check["correlations"]["sheet_000.webp"]
    assert check["pass"] and len(coded) == 8 and min(coded.values()) > 0.999 and "8 of 8 networks of sheet_000.webp (1 grayscale)" in check["text"]
    with monkeypatch.context() as m:
        m.setattr(hb, "lossy", lambda s: (np.clip(s, 0.0, 1.0) * 255).round().astype(np.uint8))
        assert max(hb.compare_sheet(tmp_path / "sheet_000.webp", right, names, renderer).values()) < min(coded.values())
    swapped = {**right, "0": right["1"], "1": right["0"]}
    assert not hb.check_thumbnails([tmp_path / "sheet_000.webp"], swapped, set(), renderer)["pass"]


@pytest.mark.parametrize("key", [-1, -3])
def test_a_wrong_scaling_fails_check_one(key: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path)  # the archive is written with the right scaling
    monkeypatch.setitem(WEIGHT_SCALE, key, 1.0)
    monkeypatch.setattr(hb, "DEPTH_TOLERANCE", 9.0)
    monkeypatch.setattr(hb, "THUMBNAIL_CORRELATION", -1.0)
    with pytest.raises(SystemExit, match="CHECK 1 .FAIL.*skull none"):
        hb.main([*argv, "--n", "3"])


def test_finished_units_are_not_replaced_under_other_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path)
    hb.main([*argv, "--n", "3", "--go-on"])
    before = {p: p.read_bytes() for p in (tmp_path / "out" / "units").glob("*.json")}
    with pytest.raises(SystemExit, match="other settings"):
        hb.main([*argv, "--n", "3", "--go-on", "--resume", "--forget-steps", "2"])
    with pytest.raises(SystemExit, match="other settings"):
        hb.main([*argv, "--n", "3", "--go-on", "--resume", "--growths", "2"])
    assert {p: p.read_bytes() for p in before} == before


def test_no_unit_is_added_to_units_with_the_earlier_count_of_live_units(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path)
    hb.main([*argv, "--n", "3", "--go-on"])
    units = sorted((tmp_path / "out" / "units").glob("img_*.json"))
    for path in units:  # as the units of the stored run
        unit = json.loads(path.read_text(encoding="utf-8"))
        assert unit.pop("live_unit_rule") == hb.LIVE_UNIT_RULE
        path.write_text(json.dumps(unit), encoding="utf-8")
    before = {p: p.read_bytes() for p in units}
    hb.main([*argv, "--n", "3", "--go-on", "--resume"])  # the finished run can be analyzed again
    with pytest.raises(SystemExit, match="earlier rule, and 1 are to be added"):
        hb.main([*argv, "--n", "4", "--go-on", "--resume"])
    assert {p: p.read_bytes() for p in (tmp_path / "out" / "units").glob("img_*.json")} == before


def test_only_the_drawn_sheets_are_accepted_and_the_import_leaves_the_threads_alone(tmp_path: Path) -> None:
    (tmp_path / "sheet_003.webp").touch()
    sheets, problems = hb.find_sheets(tmp_path)
    assert [p.name for p in sheets] == ["sheet_015.webp", "sheet_001.webp"] and len(problems) == 2
    (tmp_path / "sheet_015.webp").touch()
    assert len(hb.find_sheets(tmp_path)[1]) == 1 and "sheet_001.webp" in hb.find_sheets(tmp_path)[1][0]
    (tmp_path / "sheet_001.webp").touch()
    assert hb.find_sheets(tmp_path)[1] == []
    code = f"import os, runpy; runpy.run_path({str(ROOT / 'scripts' / 'run_human_bred_control.py')!r}); print(os.environ['OMP_NUM_THREADS'], os.environ.get('NUMEXPR_NUM_THREADS'))"
    env = {**{k: v for k, v in os.environ.items() if k != "NUMEXPR_NUM_THREADS"}, "OMP_NUM_THREADS": "2"}
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split() == ["2", "None"]


def test_foreign_folder_and_threads_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    argv = _stage(monkeypatch, tmp_path, networks=4)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "something.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="something else"):
        hb.main(argv)
    with pytest.raises(SystemExit, match="8"):
        hb.main([*argv, "--num-threads", "9"])


def test_analysis_is_withheld_when_the_protocol_asks_for_more_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hb.sample_rule(1.6, 150) == (True, "300 networks") and hb.sample_rule(1.4, 150) == (False, "150 networks")
    assert hb.sample_rule(1.6, 300) == (False, "300 networks") and hb.sample_rule(None, 40) == (False, None)


# --- the real file, read only ---------------------------------------------------------------------------------------

def test_real_archive_imports() -> None:
    path = ROOT / "data/picbreeder_human_archive/genomes.json.gz"
    if not path.exists():
        pytest.skip("the archive is not in this checkout")
    entries = read_genomes(path)
    assert len(entries) == 9375
    for name in list(entries)[::500]:
        genome, info = import_entry(entries[name], CFG)
        assert info["num_hidden"] == len(genome.hidden_ids()) > 0
    metadata = path.with_name("archive_metadata.json")
    if metadata.exists():
        assert set(read_parents(metadata)) == set(entries)

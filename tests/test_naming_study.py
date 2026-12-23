"""The naming study (protocol 10): sample, pages, names and score, on made-up networks, pictures and answers only."""

from __future__ import annotations

import base64
import gzip
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence

import numpy as np
import pytest
import torch
from PIL import Image
from test_forced_choice import genome_with
from test_human_bred_control import _graph

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import CPPNRenderer
from efe_picbreeder.cppn.picbreeder_archive import graph_to_entry
from efe_picbreeder.engine.branching_archive import NicheEntry

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ns = _load("build_naming_study")
CONTACT = "the study office <office@example.org>"


# --- names ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("plural, singular", [
    ("birds", "bird"), ("eyes", "eye"), ("faces", "face"), ("horses", "horse"), ("houses", "house"), ("waves", "wave"),
    ("butterflies", "butterfly"), ("flies", "fly"), ("pies", "pie"), ("cookies", "cookie"), ("boxes", "box"), ("fishes", "fish"),
    ("leaves", "leaf"), ("wolves", "wolf"), ("men", "man"), ("feet", "foot"), ("people", "person"), ("tomatoes", "tomato"), ("shoes", "shoe"),
    ("buses", "bus"), ("octopuses", "octopus"), ("lenses", "lens"), ("grasses", "grass"),
    *((w, w) for w in ("glasses", "bus", "octopus", "grass", "cactus", "iris", "lens", "gas", "scissors", "dress", "eye", "bird", "ufo", "series")),
])
def test_plural_to_singular(plural: str, singular: str) -> None:
    assert ns.singular(plural) == singular
    assert ns.singular(singular) == singular


@pytest.mark.parametrize("raw, clean", [
    ("  A Red  Bird! ", "red bird"), ("the cat's eyes", "cat eye"), ("The Cat’s eye", "cat eye"), ("jack-o-lantern", "jack o lantern"),
    ("an Owl.", "owl"), ("letter A", "letter a"), ("Käfer", "käfer"), ("GLASSES", "glasses"), ("two birds", "two bird"), ("a", "a"), ("?!", ""),
])
def test_clean_up_of_names(raw: str, clean: str) -> None:
    assert ns.clean_name(raw) == clean and ns.clean_name(clean) == clean


def test_a_clean_name_stays_as_it_is_when_cleaned_again() -> None:
    """The exported names are cleaned a second time when the list comes back, misspelled plurals included."""
    assert [ns.clean_name(t) for t in ("womens face", "Children's drawing", "childrens drawing", "mens")] == ["woman face", "child drawing", "child drawing", "man"]
    words = [w + end for w in (*ns.IRREGULAR, *ns.IRREGULAR.values(), *ns.UNCHANGED, *ns.ARTICLES, "bird", "bus", "fly", "box") for end in ("", "s", "es", "ies", "ss")]
    for text in (t for w in words for t in (w, f"{w} face", f"red {w}")):
        assert ns.clean_name(ns.clean_name(text)) == ns.clean_name(text), text


def test_groups_are_read_from_lines_and_nothing_is_no_name() -> None:
    groups = ns.read_groups("# a rule\n\nbird = Duck = the birds\nabstract = nothing\ncat\n")
    assert ns.group_of("Ducks", groups) == ns.group_of("a bird", groups) == "bird"
    assert ns.group_of("cat", groups) == "cat" and ns.group_of("dogs", groups) == "dog"
    assert ns.group_of(None, groups) is ns.group_of("Nothing!", groups) is ns.group_of("abstract", groups) is None
    with pytest.raises(SystemExit, match="bird"):
        ns.read_groups("bird = duck\nbird = owl\n")


# --- statistics -----------------------------------------------------------------------------------------------------

def test_agreement_counts_pairs_and_nothing_agrees_with_nothing() -> None:
    table = [["a", "a", "a", "b", None], [None] * 5, ["a", "a", "b", "b", None], ["a"] * 5, list("abcde")]
    assert ns.pair_agreement(table).tolist() == [0.3, 0.0, 0.2, 1.0, 0.0]
    assert ns.majority(table).tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]


def test_chance_level_is_the_shuffled_expectation() -> None:
    rng = np.random.default_rng(1)
    table = [[str(rng.integers(3)) if rng.random() < 0.7 else None for _ in range(5)] for _ in range(40)]
    share = {g: [sum(row[r] == g for row in table) / 40 for r in range(5)] for g in "012"}
    expected = np.mean([sum(share[g][r] * share[g][s] for g in "012") for r in range(5) for s in range(r)])
    out = ns.chance_agreement(table, draws=1000)
    assert out["mean"] == pytest.approx(expected, abs=0.004) and out == ns.chance_agreement(table, draws=1000)
    assert ns.chance_agreement([[None] * 5] * 4, draws=10)["mean"] == 0.0


@pytest.mark.parametrize("interval, verdict", [((-0.1, 0.1), "refuted"), ((0.05, 0.14), "refuted"), ((0.05, 0.4), "supported"), ((-0.1, 0.3), "undecided")])
def test_decision_rule(interval: tuple[float, float], verdict: str) -> None:
    assert ns.decide(*interval) == verdict


def _key(human: int = 100, evolved: int = 100, rewired: int = 30) -> list[dict[str, Any]]:
    rows = [("human", i % 10) for i in range(human)] + [("evolved", i % 10) for i in range(evolved)] + [("rewired", None)] * rewired
    return [{"code": f"c{i:03d}", "set": "main", "source": s, "block": b} for i, (s, b) in enumerate(rows)]


def _answers(rows: Sequence[dict[str, Any]], rate: dict[str, float], raters: int = 5, seed: int = 0) -> list[dict[str, Any]]:
    """Every rater names a picture's own subject with the given probability, else something of the rater's own or nothing."""
    rng = np.random.default_rng(seed)
    return [{"rater": r, "answers": [
        {"code": k["code"], "keep": bool(rng.random() < 0.5), "seconds": 5.0,
         "name": f"thing{chr(97 + i // 26)}{chr(97 + i % 26)}" if rng.random() < rate[k["source"]] else None if rng.random() < 0.5 else f"own{chr(97 + r)}{i}"}
        for i, k in enumerate(rows)]} for r in range(1, raters + 1)]


def test_planted_difference_and_none() -> None:
    rows = _key()
    result, lines = ns.analyze(rows, _answers(rows, {"human": 0.7, "evolved": 0.35, "rewired": 0.1}), {}, {})
    assert result["verdict"] == "supported" and result["primary"]["num_splits"] == 184_756
    common = lambda q: sum(math.comb(5, k) * q**k * (1 - q) ** (5 - k) for k in (3, 4, 5))  # noqa: E731
    assert result["primary"]["mean_diff"] == pytest.approx(common(0.7) - common(0.35), abs=0.12)
    assert result["second"]["mean_diff"] == pytest.approx(0.7**2 - 0.35**2, abs=0.08)
    assert [t.split()[0] for t in lines[:3]] == ["CHECK", "CHECK", "PRIMARY"]
    result, _ = ns.analyze(rows, _answers(rows, {"human": 0.7, "evolved": 0.7, "rewired": 0.1}), {}, {})
    assert result["verdict"] == "refuted" and result["primary"]["ci_low"] < 0 < result["primary"]["ci_high"]


@pytest.mark.parametrize("rate", [{"human": 0.2, "evolved": 0.1, "rewired": 0.0}, {"human": 0.9, "evolved": 0.1, "rewired": 0.6}])
def test_a_failed_gate_voids_the_study(rate: dict[str, float]) -> None:
    rows = _key()
    result, lines = ns.analyze(rows, _answers(rows, rate), {}, {})
    text = "\n".join(lines)
    assert result["verdict"] == "void" and "CHECK 2 [FAIL]" in text
    assert "ci_low" not in json.dumps(result) and "p_two_sided" not in json.dumps(result)
    assert not re.search(r"supported|refuted|undecided|p = ", text)


def test_the_closed_list_decides_and_the_pilot_list_stands_beside_it() -> None:
    rows = _key()
    answers = _answers(rows, {"human": 0.0, "evolved": 0.0, "rewired": 0.0})
    for doc in answers:  # two words for one thing on every human-bred picture
        for k, a in zip(rows, doc["answers"]):
            a["name"] = ("duck" if doc["rater"] % 2 else "drake") if k["source"] == "human" else None
    result, lines = ns.analyze(rows, answers, ns.read_groups("duck = drake"), {})
    assert result["primary"]["mean_a"] == 1.0 and result["pilot_list"]["primary"]["mean_a"] == 1.0  # three of five say duck
    assert result["second"]["mean_a"] == 1.0 and result["pilot_list"]["second"]["mean_a"] == pytest.approx(0.4)
    assert any(t.startswith("WITH THE PILOT'S LIST ALONE") for t in lines)
    assert result["described"]["evolved"]["nothing"] == 1.0


def test_words_for_patterns_count_as_nothing_and_are_listed() -> None:
    rows = _key()
    answers = _answers(rows, {"human": 0.0, "evolved": 0.0, "rewired": 0.0})
    for doc in answers:
        for k, a in zip(rows, doc["answers"]):
            a["name"] = {"human": "owl" if doc["rater"] < 3 else "bird", "evolved": "stripes", "rewired": "Nothing recognizable"}[k["source"]]
    result, lines = ns.analyze(rows, answers, ns.read_groups("owl = bird\nstripes = nothing recognizable"), {})
    assert result["primary"]["mean_a"] == 1.0 and result["primary"]["mean_b"] == 0.0 and result["gate"] == {"human": 1.0, "rewired": 0.0, "pass": True}
    assert result["counted_as_nothing"] == ["stripe"] and "COUNTED AS NOTHING: stripe" in lines
    assert result["pilot_list"]["primary"]["mean_b"] == 1.0  # the pilot's list does not know the word
    # Without the list the word is a name like any other; with only its line for nothing it is none.
    assert result["without_merging"]["mean_a"] == 1.0 and result["without_merging"]["mean_b"] == 1.0
    assert result["without_merging_but_nothing"]["mean_a"] == 1.0 and result["without_merging_but_nothing"]["mean_b"] == 0.0
    clean_up_only, nothing_kept = (t for t in lines if t.startswith("WITHOUT ANY MERGING"))
    assert "only the clean-up applied: human-bred 1.000" in clean_up_only and "evolved 1.000" in clean_up_only
    assert "still count as nothing: human-bred 1.000" in nothing_kept and "evolved 0.000" in nothing_kept


@pytest.mark.parametrize("raters, mark", [(5, ""), (3, " [NOT THE PROTOCOL: 3 raters instead of 5]")])
def test_the_outcome_names_a_departure_from_the_protocol(raters: int, mark: str) -> None:
    rows = _key()
    for rate in ({"human": 0.9, "evolved": 0.1, "rewired": 0.0}, {"human": 0.0, "evolved": 0.0, "rewired": 0.0}):  # tested, and void
        result, lines = ns.analyze(rows, _answers(rows, rate, raters=raters), {}, {})
        assert result["departures"] == (["3 raters instead of 5"] if mark else [])
        for start in ("PRIMARY", "VERDICT", "SECOND", "CHECK 1"):
            line, = (t for t in lines if t.startswith(start))
            assert line.endswith(mark) and ("NOT THE PROTOCOL" in line) == bool(mark)


@pytest.mark.parametrize("human, rewired, passed", [(0.20, 0.10, True), (0.19, 0.0, False), (0.40, 0.20, True), (0.40, 0.24, False)])
def test_the_gate_compares_the_rewired_with_the_human_bred_pictures(human: float, rewired: float, passed: bool) -> None:
    rows = _key()
    seen: dict[str, int] = {}
    named = {}
    for k in rows:
        i = seen[k["source"]] = seen.get(k["source"], -1) + 1
        named[k["code"]] = i < round({"human": 100 * human, "rewired": 30 * rewired, "evolved": 0}[k["source"]])
    answers = _answers(rows, {"human": 0.0, "evolved": 0.0, "rewired": 0.0})
    for doc in answers:
        for a in doc["answers"]:
            a["name"] = "duck" if named[a["code"]] else None
    assert ns.analyze(rows, answers, {}, {})[0]["gate"]["pass"] is passed


# --- sample ---------------------------------------------------------------------------------------------------------

def _inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """A made-up archive with two networks of the released files, two checkpoints, and a small plan."""
    folder = tmp_path / "archive"
    folder.mkdir()
    graphs = [_graph(hidden=4 + i % 4, seed=i, color=i % 3 > 0) for i in range(24)]
    names = [f"img_{i + 1:06d}" for i in range(24)]
    entries = {n: graph_to_entry(g) for n, g in zip(names, graphs)}
    for c in entries[names[5]]["connections"]:  # a constant picture
        c["weight"] = 0.0
    with gzip.open(folder / "genomes.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(entries, fh)
    meta = [{"id": n, "source_entry_ids": [names[0]] if n == names[1] else []} for n in names]
    (folder / "archive_metadata.json").write_text(json.dumps({"entries": meta}), encoding="utf-8")
    released = dict(zip(ns.hb.GENOMES, (graphs[7], graphs[8], _graph(seed=99))))
    monkeypatch.setattr(ns.hb, "load_picbreeder_zip", lambda path: released[Path(path).stem])
    zips = tmp_path / "zips"
    zips.mkdir()
    for n in released:
        (zips / f"{n}.zip").write_bytes(b"")
    for seed in (1, 2):
        arm = tmp_path / "runs" / f"seed_{seed}" / "cascading_efe"
        (arm / "checkpoints").mkdir(parents=True)
        cfg = CPPNConfig(color_mode="hsv")
        genomes = [genome_with(2, 100 * seed + i) for i in (0, 0, 1, 2, 3, 4)]  # the first two draw the same picture
        niches = {f"n{i}": [NicheEntry(g, f"n{i}", 0.1, 0.0, 0.0, 0).to_dict()] for i, g in enumerate(genomes)}
        torch.save({"archive": {"niches": niches}}, arm / "checkpoints" / "gen_0001.pt")
        (arm / "config.json").write_text(json.dumps({"cppn": dict(cfg.__dict__)}), encoding="utf-8")
    monkeypatch.setattr(ns, "SEEDS", (1, 2))
    monkeypatch.setattr(ns, "SIZE", 24)
    monkeypatch.setattr(ns, "BLOCKS", 2)
    monkeypatch.setattr(ns, "SETS", {"main": {"human": 6, "evolved": 6, "rewired": 3}, "pilot": {"human": 2, "evolved": 2, "rewired": 1}})
    return ["--genomes", str(folder / "genomes.json.gz"), "--released-dir", str(zips), "--run-dir", str(tmp_path / "runs"), "--output-dir", str(tmp_path / "out")]


def test_sample(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv, out = [*_inputs(monkeypatch, tmp_path), "--stage", "sample"], tmp_path / "out"
    ns.main([*argv, "--dry-run"])
    assert "READY: yes" in capsys.readouterr().out and not out.exists()
    ns.main(argv)
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    rows = key["pictures"]
    count = {(s, k): sum(r["set"] == s and r["source"] == k for r in rows) for s in ns.SETS for k in ns.SOURCES}
    assert count == {(s, k): n for s, plan in ns.SETS.items() for k, n in plan.items()}
    assert len({r["code"] for r in rows}) == 20 and [r["code"] for r in rows] == sorted(r["code"] for r in rows)
    assert not re.search("connections|weight|genome", json.dumps(key))

    bred = [r for r in rows if r["source"] != "evolved"]
    assert len({r["root"] for r in bred}) == len(bred) == 12  # no root twice, so no network beside its rewiring
    assert not {"img_000006", "img_000008", "img_000009"} & {r["network"] for r in bred}  # constant, released
    main = [r for r in rows if r["set"] == "main"]
    assert sorted(r["block"] for r in main if r["source"] == "human") == [0, 0, 0, 1, 1, 1]
    evolved = [r for r in rows if r["source"] == "evolved"]
    assert sorted(r["block"] for r in evolved if r["set"] == "main") == [1, 1, 1, 2, 2, 2] and all(r["block"] == r["run"] for r in evolved if r["set"] == "main")
    assert len({(r["run"], r["niche"]) for r in evolved}) == 8 and not any({"n0", "n1"} <= {r["niche"] for r in evolved if r["run"] == s} for s in (1, 2))

    files = sorted((out / "pictures").iterdir())
    assert [p.stem for p in files] == [r["code"] for r in rows]
    assert len({p.read_bytes() for p in files}) == 20
    for p in files:
        with Image.open(p) as im:
            assert (im.format, im.size, im.mode) == ("WEBP", (24, 24), "RGB") and not im.getexif() and "exif" not in im.info and "xmp" not in im.info
    manifest = (out / "manifest.json").read_text(encoding="utf-8")
    assert not re.search("img_0|" + "|".join(r["code"] for r in rows), manifest) and str(tmp_path) not in manifest and tmp_path.as_posix() not in manifest
    assert set(json.loads(manifest)) >= {"experiment", "settings", "inputs", "provenance"}
    ignored = (out / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ignored[1:] == ["*", "!.gitignore", "!manifest.json", "!analysis.json", "!analysis.json.provenance.json", "!REPORT.md"]

    # No page exists yet, so the sample may be drawn again. It is the same, but its codes are new: they must not follow
    # from the seed in this public script, since a rater could then read the source of every picture.
    plain = lambda pictures: sorted(json.dumps({k: v for k, v in r.items() if k != "code"}, sort_keys=True) for r in pictures)  # noqa: E731
    ns.main(argv)
    again = json.loads((out / "key.json").read_text(encoding="utf-8"))["pictures"]
    assert plain(again) == plain(rows) and not {r["code"] for r in again} & {r["code"] for r in rows}
    ns.main(["--stage", "pages", "--output-dir", str(out), "--contact", CONTACT])
    for page in (out / "send").glob("*.html"):  # sent and moved away
        page.unlink()
    with pytest.raises(SystemExit, match="pages"):
        ns.main(argv)


def test_an_evolved_picture_is_drawn_in_the_colors_of_its_run() -> None:
    genome = genome_with(3, 5)
    want = CPPNRenderer(CPPNConfig(color_mode="hsv"), device="cpu").render_batch([genome], render_size=16)[0]
    assert np.array_equal(ns.draw_pixels(genome, CPPNRenderer(CPPNConfig(color_mode="hsv"), device="cpu"), 16),
                          (want * 255).round().byte().permute(1, 2, 0).numpy())


def test_a_folder_of_something_else_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    for stage in ns.STAGES:
        with pytest.raises(SystemExit, match="something else"):
            ns.main(["--stage", stage, "--output-dir", str(tmp_path), "--contact", CONTACT, "--dry-run"])


# --- pages, names and score on made-up pictures ---------------------------------------------------------------------

PLAN = {"main": {"human": 6, "evolved": 6, "rewired": 3}, "pilot": {"human": 2, "evolved": 2, "rewired": 1}}


def _study(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *options: str) -> Path:
    """A folder with made-up pictures of eight pixels and its pages."""
    monkeypatch.setattr(ns, "SIZE", 8)
    monkeypatch.setattr(ns, "SETS", PLAN)
    rng, out = np.random.default_rng(0), tmp_path / "study"
    pictures = [{"set": s, "source": k, "block": i % 2 if s == "main" and k != "rewired" else None, "origin": f"{s}{k}{i}",
                 "pixels": rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)} for s, plan in PLAN.items() for k, n in plan.items() for i in range(n)]
    ns.write_sample(out, pictures, {"made_up": True}, {})
    ns.main(["--stage", "pages", "--output-dir", str(out), "--contact", CONTACT, *options])
    return out


def _page_data(path: Path) -> dict[str, Any]:
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', path.read_text(encoding="utf-8"), re.S)[1])


def _answer_all(out: Path, kind: str, name: Callable[[dict[str, Any], int], str | None]) -> None:
    key = {r["code"]: r for r in json.loads((out / "key.json").read_text(encoding="utf-8"))["pictures"]}
    (out / "answers").mkdir(exist_ok=True)
    for page in sorted((out / "send").glob(f"{kind}_*.html")):
        data = _page_data(page)
        doc = {"study": data["study"], "kind": kind, "rater": data["rater"], "complete": True, "open_seconds": 0, "answers": [
            {"code": p["code"], "name": name(key[p["code"]], data["rater"]), "keep": True, "seconds": 2.5} for p in data["pictures"]]}
        (out / "answers" / f"naming_study_{kind}_{data['rater']}.json").write_text(json.dumps(doc), encoding="utf-8")


def test_pages_are_self_contained_in_an_order_of_their_own_and_tell_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out = _study(monkeypatch, tmp_path)
    pages = sorted(p.name for p in (out / "send").iterdir())
    assert pages == [f"pilot_{i}.html" for i in (1, 2, 3)] + [f"rater_{i}.html" for i in (1, 2, 3, 4, 5)]
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))["pictures"]
    orders = []
    for name in pages:
        text, data = (out / "send" / name).read_text(encoding="utf-8"), _page_data(out / "send" / name)
        codes = [p["code"] for p in data["pictures"]]
        assert sorted(codes) == [r["code"] for r in key if r["set"] == ("pilot" if name.startswith("pilot") else "main")]
        assert set(data) == {"study", "kind", "rater", "pictures"} and all(set(p) == {"code", "data"} for p in data["pictures"])
        assert base64.b64decode(data["pictures"][0]["data"]) == (out / "pictures" / f"{codes[0]}.webp").read_bytes()
        bare = re.sub(r'"data": ?"[^"]*"', "", text)
        assert not re.search(r"https?:|//[a-z]|\bsrc=|<link|@import|fetch\(|XMLHttp|cookie", bare)
        assert not re.search(r"picbreeder|human|evolv|rewir|bred|breed|archive|network|cppn|genome|selection|machine|\bAI\b|\befe\b|agree on", bare, re.I)
        assert "the study office &lt;office@example.org&gt;" in text and not re.search(r"\{\{|\}\}", bare)
        assert "about 40 minutes" in text if len(codes) == 230 else "about 5 minutes" in text
        orders.append(tuple(codes))
    assert len(set(orders)) == 8
    first = (out / "send" / "rater_1.html").read_bytes()
    ns.main(["--stage", "pages", "--output-dir", str(out), "--contact", CONTACT])
    assert (out / "send" / "rater_1.html").read_bytes() == first


def test_information_of_a_board_replaces_the_text_and_is_escaped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    note = tmp_path / "board.txt"
    note.write_text("Approved <b>text</b> & {{DATA}}.\n\nSecond part.", encoding="utf-8")
    out = _study(monkeypatch, tmp_path, "--information", str(note), "--raters", "3", "--pilot-raters", "2")
    text = (out / "send" / "rater_2.html").read_text(encoding="utf-8")
    assert "<p>Approved &lt;b&gt;text&lt;/b&gt; &amp; {{DATA}}.</p>" in text and "<p>Second part.</p>" in text and "office@example.org" in text
    assert "Taking part is voluntary" not in text and len(list((out / "send").iterdir())) == 5
    with pytest.raises(SystemExit, match="--contact"):
        ns.main(["--stage", "pages", "--output-dir", str(out)])


def test_from_answers_to_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = _study(monkeypatch, tmp_path)
    run = lambda *argv: ns.main([*argv, "--output-dir", str(out)])  # noqa: E731
    with pytest.raises(SystemExit, match="pilot"):
        run("--stage", "names")
    _answer_all(out, "pilot", lambda k, r: ["A Duck!", "birds", "the abstract"][r - 1] if k["source"] == "human" else None)
    run("--stage", "names")
    exported = (out / "names_to_merge.txt").read_text(encoding="utf-8")
    assert [t for t in exported.splitlines() if not t.startswith("#")] == ["abstract", "bird", "duck"]
    with pytest.raises(SystemExit, match="once"):
        run("--stage", "names")
    with pytest.raises(SystemExit, match="synonyms_pilot"):
        run("--stage", "score", "--pilot")
    (out / "synonyms_pilot.txt").write_text(exported.replace("abstract", "abstract = nothing").replace("bird\nduck", "bird = duck"), encoding="utf-8")
    capsys.readouterr()
    run("--stage", "score", "--pilot")
    text = capsys.readouterr().out
    assert "2.5 seconds" in text and "human" in text and "PRIMARY" not in text and not (out / "analysis.json").exists()

    with pytest.raises(SystemExit, match="rater 1"):
        run("--stage", "names")
    names = ["ducks", "a bird", "Owl", "eagle", "fish"]
    _answer_all(out, "rater", lambda k, r: names[r - 1] if k["source"] == "human" else None)
    run("--stage", "names", "--dry-run")
    assert (out / "names_to_merge.txt").read_text(encoding="utf-8") == exported
    run("--stage", "names")
    lines = [t for t in (out / "names_to_merge.txt").read_text(encoding="utf-8").splitlines() if not t.startswith("#")]
    assert lines == ["bird = duck", "eagle", "fish", "owl"]
    with pytest.raises(SystemExit, match="synonyms_main"):
        run("--stage", "score")
    (out / "synonyms_main.txt").write_text("bird = duck = eagle\nfish\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="owl"):
        run("--stage", "score")
    (out / "synonyms_main.txt").write_text("bird = duck = eagle = owl\nfish\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="closed"):
        run("--stage", "names")
    capsys.readouterr()
    run("--stage", "score", "--dry-run")
    assert "PRIMARY" not in capsys.readouterr().out
    run("--stage", "score")
    printed = capsys.readouterr().out
    assert printed.index("CHECK 1") < printed.index("CHECK 2") < printed.index("PRIMARY")
    result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert result["primary"]["mean_a"] == 1.0 and result["pilot_list"]["primary"]["mean_a"] == 0.0  # four birds of five, or two
    assert result["second"]["mean_a"] == pytest.approx(0.6) and result["pilot_list"]["second"]["mean_a"] == pytest.approx(0.1)
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert report.index("## Checks") < report.index("## Outcome") < report.index("PRIMARY") and (out / "analysis.json.provenance.json").exists()

    path = out / "answers" / "naming_study_rater_4.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**doc, "answers": doc["answers"][:-1], "complete": False}), encoding="utf-8")
    with pytest.raises(SystemExit, match="rater 4"):
        run("--stage", "score")
    path.write_text(json.dumps({**doc, "study": "other"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="another study"):
        run("--stage", "score")
    path.write_text(json.dumps({**doc, "rater": 3}), encoding="utf-8")
    with pytest.raises(SystemExit, match="two files"):
        run("--stage", "score")


def test_a_list_that_comes_back_unchanged_reaches_the_score(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = _study(monkeypatch, tmp_path)
    run = lambda *argv: ns.main([*argv, "--output-dir", str(out)])  # noqa: E731
    exported = out / "names_to_merge.txt"
    _answer_all(out, "pilot", lambda k, r: "childrens drawing" if k["source"] == "human" else None)
    run("--stage", "names")
    (out / "synonyms_pilot.txt").write_bytes(exported.read_bytes())
    names = ["womens face", "woman face", "a woman's face", "childrens drawing", "teeths"]
    _answer_all(out, "rater", lambda k, r: names[r - 1] if k["source"] == "human" else None)
    run("--stage", "names")
    assert [t for t in exported.read_text(encoding="utf-8").splitlines() if not t.startswith("#")] == ["child drawing", "tooth", "woman face"]
    (out / "synonyms_main.txt").write_bytes(exported.read_bytes())
    capsys.readouterr()
    run("--stage", "score")
    assert "PRIMARY" in capsys.readouterr().out and json.loads((out / "analysis.json").read_text(encoding="utf-8"))["primary"]["mean_a"] == 1.0


# --- the page's script ----------------------------------------------------------------------------------------------

NODE = shutil.which("node")
# As much of a browser as the page uses; elements exist only if the page has their id. Every open() is a tab of its own with
# the storage in common; use(tab) goes to a tab, and the others hear of a write only if `events` is set.
FAKE_BROWSER = r"""
const fs = require("fs"), html = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...html.matchAll(/<script(?: id="(\w+)")?>([\s\S]*?)<\/script>/g)].map((m) => m[2]);
let focused = null, saved = [], clock = 0, store = {}, blocked = false, full = false, events = false, tabs = [];
class Element {
  constructor(id) { Object.assign(this, { id, hidden: false, value: "", checked: false, textContent: "", attributes: {}, handlers: {} }); }
  addEventListener(t, f) { this.handlers[t] = f; }
  fire(t, more = {}) { return this.handlers[t]?.({ target: this, preventDefault() {}, ...more }); }
  click() { if (this.download) saved.push([this.download, this.href]); else return this.fire("click"); }
  setAttribute(k, v) { this.attributes[k] = v; }
  getAttribute(k) { return this.attributes[k]; }
  focus() { focused = this; }
  remove() {}
  append() {}
}
let elements;
function use(tab) { elements = tab.elements; globalThis.document = tab.document; globalThis.window = tab.window; }
function look(hidden) { document.hidden = hidden; document.fire("visibilitychange"); }
function open() {
  elements = Object.fromEntries([...html.matchAll(/<[^>]*\sid="([\w-]+)"[^>]*>/g)].map((m) =>
    [m[1], Object.assign(new Element(m[1]), { hidden: / hidden>$/.test(m[0]) })]));
  const own = elements;
  own.data.textContent = html.match(/id="data">([\s\S]*?)<\/script>/)[1];
  globalThis.document = Object.assign(new Element("document"), { hidden: false, body: new Element("body"), createElement: (t) => new Element(t),
    getElementById: (id) => { if (!own[id]) throw new Error("no element " + id); return own[id]; } });
  globalThis.window = Object.assign(new Element("window"), { confirm: () => true, scrollTo() {} });
  Object.defineProperty(globalThis, "localStorage", { configurable: true, get() {
    if (blocked) throw new Error("denied");
    return { getItem: (k) => store[k] ?? null, removeItem: (k) => { delete store[k]; }, setItem: (k, v) => {
      if (full) throw new Error("full");
      store[k] = String(v);
      if (events) for (const t of tabs) if (t.window !== window) t.window.fire("storage", { key: k });
    } }; } });
  Object.defineProperty(globalThis, "performance", { configurable: true, value: { now: () => clock } });
  globalThis.Blob = class { constructor(parts) { this.text = parts.join(""); } };
  globalThis.URL = { createObjectURL: (b) => b.text, revokeObjectURL() {} };
  globalThis.setTimeout = () => 0;
  const tab = { elements, document, window };
  tabs.push(tab);
  new Function("document", "window", scripts.join("\n"))(document, window);
  return tab;
}
const $ = (id) => elements[id];
const start = () => { $("agree").checked = true; $("start").click(); };
const answer = (name, keep, ms = 1000) => {
  clock += ms;
  if (name === null) $("nothing").click(); else { $("name").value = name; $("name").fire("input"); }
  $("keep-yes").checked = keep === true; $("keep-no").checked = keep === false;
  $("answer").fire("submit");
};
const equal = (a, b, what) => { if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${what}: ${JSON.stringify(a)} is not ${JSON.stringify(b)}`); };
"""


def _node(tmp_path: Path, page: Path, code: str) -> None:
    if NODE is None:
        pytest.skip("node is not installed")
    script = tmp_path / "check.js"
    script.write_text(FAKE_BROWSER + code, encoding="utf-8")
    done = subprocess.run([NODE, str(script), str(page)], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert done.returncode == 0, done.stderr


def test_input_is_trimmed_and_more_than_three_words_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    page = _study(monkeypatch, tmp_path) / "send" / "pilot_1.html"
    _node(tmp_path, page, r"""
const { checkName } = new Function(scripts[0] + "; return { checkName };")();
equal(checkName("  a \t red   bird "), { name: "a red bird", problem: null }, "trimmed");
equal(checkName("jack-o-lantern").problem, null, "hyphens");
equal(checkName("cat\u200b\u0007s eye").name, "cat s eye", "control characters");
for (const empty of ["", "   ", "?!", "\u200b"]) if (!checkName(empty).problem) throw new Error("empty accepted");
for (const long of ["one two three four", "bird/tree/sun/car"]) if (!/three words/.test(checkName(long).problem)) throw new Error("long accepted");
""")


def test_a_rater_goes_through_the_page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    page = _study(monkeypatch, tmp_path) / "send" / "pilot_2.html"
    _node(tmp_path, page, r"""
open();
$("start").click();
equal([$("task").hidden, $("intro").hidden], [true, false], "the box to agree comes first");
start();
equal([$("task").hidden, $("progress").textContent, focused.id, $("back").disabled], [false, "1 of 5", "name", true], "first picture");
answer("bird", null); equal($("progress").textContent, "1 of 5", "the second answer is needed");
if (!$("problem").textContent) throw new Error("no message");
answer("", true); equal($("progress").textContent, "1 of 5", "the first answer is needed");
answer("one two three four", true); equal($("progress").textContent, "1 of 5", "three words");
answer("  <img src=x> ", true); equal($("progress").textContent, "2 of 5", "next");
equal([$("name").value, $("keep-yes").checked, $("keep-no").checked, $("nothing").getAttribute("aria-pressed")], ["", false, false, "false"], "fresh picture");
clock += 100; $("answer").fire("submit"); equal([$("progress").textContent, $("problem").textContent], ["2 of 5", ""], "the second half of a double click");
$("name").value = "draft"; clock += 400;
$("back").click();
equal([$("progress").textContent, $("name").value, $("keep-yes").checked, $("back").disabled], ["1 of 5", "<img src=x>", true, true], "one step back");
answer("duck", false, 450);
equal([$("progress").textContent, $("name").value], ["2 of 5", "draft"], "back to the open picture");
clock += 100; $("pause").click(); clock += 60000;
equal([$("task").hidden, $("paused").hidden], [true, false], "pause");
$("resume").click(); clock += 400;
document.hidden = true; document.fire("visibilitychange"); clock += 60000; document.hidden = false; document.fire("visibilitychange");
answer(null, true, 1000);
equal($("back").disabled, false, "back is open again"); $("back").click(); equal([$("back").disabled, $("nothing").getAttribute("aria-pressed")], [true, "true"], "only one step");
answer(null, true, 500);
$("save").click();
const older = saved[0][1];
let doc = JSON.parse(older);
equal([saved[0][0], doc.complete, doc.answers.length], ["naming_study_pilot_2.json", false, 2], "unfinished file");
equal(doc.answers.map((a) => [a.name, a.keep, a.seconds]), [["duck", false, 4.5], [null, true, 2.5]], "answers");
equal(Object.keys(doc).sort(), ["answers", "complete", "kind", "open_seconds", "rater", "study"], "nothing else is stored");

open();  // the file is opened again
equal([$("intro").hidden, $("found").hidden], [false, false], "the state is offered");
$("continue").click(); equal($("progress").textContent, "3 of 5", "go on");
answer("x", true); answer("y", true); equal($("next").textContent, "Finish", "last picture");
equal($("credit").textContent, "", "no credit before the end");
answer("z", false);
equal([$("end").hidden, $("task").hidden], [false, true], "end");
if (!/original Picbreeder archive/.test($("credit").textContent)) throw new Error("no credit");
$("save-end").click(); doc = JSON.parse(saved.at(-1)[1]);
equal([doc.complete, doc.answers.length], [true, 5], "finished file");
open(); $("restart").click(); equal([$("found").hidden, Object.keys(store).length], [true, 0], "start again");

start(); full = true; answer("a", true); equal([$("no-storage").hidden, $("progress").textContent], [false, "2 of 5"], "storage is full, and the page says so during the task");
full = false; answer("b", true); equal([$("no-storage").hidden, JSON.parse(Object.values(store)[0]).answers.length], [true, 2], "it stores again as soon as it can");

store = {}; blocked = true; open();  // no local storage
equal($("no-storage").hidden, false, "the page says so");
start(); answer("bird", true); $("save").click();
open();
const load = async (text) => { $("file").files = [{ text: async () => text }]; await $("file").fire("change"); };
(async () => {
  await load("{}"); if (!$("file-problem").textContent) throw new Error("a wrong file is accepted");
  await load(saved.at(-1)[1]); equal([$("found").hidden, $("file-problem").textContent], [false, ""], "file loaded");
  $("continue").click(); equal($("progress").textContent, "2 of 5", "go on from the file");
  blocked = false; store = {}; open(); start(); answer("a", true); answer("b", true); answer("c", true); const kept = JSON.stringify(store);
  open(); await load(older);
  equal([JSON.stringify(store) === kept, /not loaded/.test($("file-problem").textContent), $("found-text").textContent.includes("3 of 5")], [true, true, true], "an older file does not replace a longer state");
})().catch((e) => { console.error(e); process.exit(1); });
""")


def test_a_second_tab_never_loses_answers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    page = _study(monkeypatch, tmp_path) / "send" / "rater_1.html"
    _node(tmp_path, page, r"""
const kept = () => JSON.parse(Object.values(store)[0]).answers.map((a) => a.name);
const stopped = (n, what) => equal([$("task").hidden, $("intro").hidden, $("found").hidden, $("found-text").textContent.includes(`${n} of 15`), /another window or tab/.test($("found-text").textContent)],
  [true, false, false, true, true], what);

// The first tab stays open on a picture while a second one goes on and is closed.
const first = open(); start(); answer("a", true); answer("b", true); look(true);
open(); equal(/another window/.test($("found-text").textContent), false, "opened again, no other tab has gone on");
$("continue").click(); for (const n of ["c", "d", "e"]) answer(n, true); look(true);
use(first); look(false); stopped(5, "the first tab is looked at"); equal(focused.id, "continue", "the next step has the focus");
look(true); equal(kept(), ["a", "b", "c", "d", "e"], "and left again");
look(false); $("continue").click(); equal([$("progress").textContent, $("name").value], ["6 of 15", ""], "it goes on where the second one was");
answer("f", false); equal(kept(), ["a", "b", "c", "d", "e", "f"], "one answer more");

// Two windows side by side, so that neither is hidden: the first answer to a picture counts.
store = {}; const left = open(); start(); answer("a", true); $("name").value = "draft";
const right = open(); $("continue").click(); answer("b", true);
use(left); answer("later", true); stopped(2, "an answer in the window that was left behind"); equal(kept(), ["a", "b"], "it is not kept");
$("continue").click(); equal([$("progress").textContent, $("name").value], ["3 of 15", ""], "no draft of an earlier picture"); answer("c", true);
use(right); $("pause").click(); stopped(3, "pause"); $("continue").click(); $("pause").click();
use(left); answer("d", true); use(right); $("resume").click(); stopped(4, "after a pause"); equal(kept(), ["a", "b", "c", "d"], "all are kept");

// Tabs that still show the first screen.
store = {}; const early = open(), late = open(); start(); answer("a", true);
use(early); start(); stopped(1, "start in a tab that was opened before the first answer");
use(late); answer("b", true); use(early);
let asked = 0; window.confirm = () => { asked += 1; return true; };
$("restart").click(); stopped(2, "more answers than were offered"); equal([asked, kept()], [0, ["a", "b"]], "nothing is deleted unseen");
$("restart").click(); equal([asked, Object.keys(store).length], [1, 0], "deleted when asked");
start(); answer("new", true); use(late); look(true); look(false); stopped(1, "the other tab does not bring the deleted answers back"); equal(kept(), ["new"], "the new start stays");

// Only the time spent differs: nobody is stopped.
store = {}; const slow = open(); start(); answer("a", true); look(true);
open(); $("continue").click(); clock += 5000; look(true);
use(slow); look(false); equal($("task").hidden, false, "no new answer elsewhere"); answer("b", true); equal(kept(), ["a", "b"], "the tab goes on");

// Where the browser reports a write to the other tabs, they stop at once; a finished page stays.
events = true; store = {}; const one = open(); start(); answer("a", true);
const two = open(); $("continue").click(); answer("b", true); use(one); stopped(2, "told at once");
$("continue").click(); for (let i = 3; i <= 15; i++) answer("x", true); equal($("end").hidden, false, "finished");
use(two); stopped(15, "the other one is told"); $("restart").click(); start(); answer("again", true);
use(one); equal($("end").hidden, false, "the end stays on the screen");
""")


def test_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    page = _study(monkeypatch, tmp_path) / "send" / "rater_1.html"
    _node(tmp_path, page, r"""
open(); start();
const press = (id, key) => $("answer").fire("keydown", { target: $(id), key });
$("name").value = "bird"; press("name", "Enter"); equal([focused.id, $("progress").textContent], ["keep-yes", "1 of 15"], "Enter goes to the question");
press("keep-yes", "n"); equal([$("keep-no").checked, $("keep-yes").checked], [true, false], "N answers no");
press("keep-no", "Enter"); equal($("progress").textContent, "2 of 15", "Enter goes on");
press("name", "y"); equal($("keep-yes").checked, false, "a letter in the text field stays a letter");
let stopped = false; $("answer").fire("keydown", { target: $("name"), key: "Enter", repeat: true, preventDefault: () => { stopped = true; } });
equal([stopped, $("progress").textContent, $("problem").textContent], [true, "2 of 15", ""], "Enter held down");
""")

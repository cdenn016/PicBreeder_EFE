"""The three described readings of protocol 8 on made-up runs with planted values."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_human_bred_control import _load, hb
from test_human_bred_forgetting import _analyze, fake_run, fake_stored

from efe_picbreeder.stats import paired_t_interval

extras = _load("describe_human_bred_extras")
H = 0.01  # step between the rewirings of a network, hence the SD within them
OWN = [0.9, -0.2, 0.5, -0.7, 1.4, 0.1, 0.3, 0.6]  # lead of a bred network over its rewirings, in SDs
GROWN = [0.3, 0.7, 0.4, 0.6, 0.5, 0.1, 0.9, 0.5]  # the same for its growths


STEPS = (1.0, 3.0, 0.5, 2.0, 0.1)  # scale of each proxy; the two novel-map shares are averaged, which gives a step of 2
SHIFTS = (1.0, 1.0, 1.6, 0.2, 0.7)  # each component has a lead of its own; the mean over the four


def _audit(level: float, lead: float = 0.0) -> dict[str, float]:
    """Proxies at ``level`` toward reuse, and beyond it by ``lead`` times the share of the proxy in ``SHIFTS``."""
    return {m: 0.5 + float(s) * k * (level + lead * w) for m, s, k, w in zip(hb.PROXIES, hb.SIGNS, STEPS, SHIFTS)}


MEAN_SHIFT = (1.0 + 1.6 + 0.2 + 0.7) / 4  # the composite of a lead of one


def _stage_one(folder: Path, monkeypatch: pytest.MonkeyPatch, own: list[float] = OWN, roots: list[int] | None = None, broken: int | None = None) -> Path:
    """Finished units and the analysis that the script of stage 1 makes of them."""
    monkeypatch.setattr(hb, "SIGN_DRAWS", 1_000)
    monkeypatch.setattr(extras.control, "SIGN_DRAWS", 1_000)
    (folder / "units").mkdir(parents=True)
    networks, units = [], []
    for i, (o, g) in enumerate(zip(own, GROWN)):
        base, steps = 0.002 * i, np.roll([-H, 0.0, H], i)  # another rewiring comes first each time, for check 4
        audits = {"network": [_audit(base, o * H)], "rewirings": [_audit(base + s) for s in steps],
                  "growths": [_audit(base + 2 * s, g * H) for s in steps], "random_graphs": [_audit(base + 3 * s) for s in steps]}
        if i == broken:
            audits["growths"][1][hb.PROXIES[3]] = None  # type: ignore[assignment]
        units.append({"id": f"img_{i:06d}", "audits": audits})
        networks.append({"id": f"img_{i:06d}", "root": f"r{i if roots is None else roots[i]}"})
        (folder / "units" / f"img_{i:06d}.json").write_text(json.dumps(units[-1]), encoding="utf-8")
    ok = {"pass": True, "text": "made up"}
    draws = {arm: dict.fromkeys(("constant", "roundoff", "not_placed", "from_fallback", "wiring_kept"), 0) for arm in hb.ARMS}
    sample = {"settings": {"rewirings": 3, "growths": 3}, "networks": networks,
              "report": {"thumbnails": ok, "depth": ok, "unequal_parts": [], "draws": draws, "skipped": {}}}
    (folder / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    result, _ = hb.analyze(sample, units, ok, 150, 1)
    (folder / "analysis.json").write_text(json.dumps(result), encoding="utf-8")
    return folder


def _read(tmp_path: Path, **folders: Path) -> dict[str, Any]:
    out = tmp_path / "extra" / "extra_readings.json"
    missing = tmp_path / "missing"
    extras.main(["--control-dir", str(folders.get("one", missing)), "--forgetting-dir", str(folders.get("two", missing)), "--output", str(out)])
    assert out.with_name(out.name + ".provenance.json").exists()
    return json.loads(out.read_text(encoding="utf-8"))


def test_growths_over_rewirings_and_the_number_below(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _stage_one(tmp_path / "one", monkeypatch)
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    capsys.readouterr()
    got = _read(tmp_path, one=folder)
    a, b = got["control"]["growths_over_rewirings"], got["control"]["below_own_rewirings"]
    grown, own = MEAN_SHIFT * np.array(GROWN), MEAN_SHIFT * np.array(OWN)
    assert (a["mean"], a["ci_low"], a["ci_high"]) == pytest.approx((grown.mean(), *paired_t_interval(grown))) and a["roots"] == a["networks"] == 8
    assert (b["networks"], b["of"]) == (2, 8) and b["lead"]["mean"] == pytest.approx(own.mean()) and b["lead"]["sd"] == pytest.approx(own.std(ddof=1))
    assert got["forgetting"] is None
    text = capsys.readouterr().out
    assert "2 of 8" in text and "STAGE 2 not read" in text and "NOT THE PROTOCOL" in text  # 8 networks instead of 150
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


def test_the_founding_root_is_the_unit_of_the_interval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _stage_one(tmp_path / "one", monkeypatch, roots=[0, 0, 1, 1, 2, 2, 3, 3])
    got = _read(tmp_path, one=folder)["control"]
    a, lead = got["growths_over_rewirings"], got["below_own_rewirings"]["lead"]
    pairs, own = (MEAN_SHIFT * np.reshape(v, (4, 2)).mean(axis=1) for v in (GROWN, OWN))
    assert lead["roots"] == 4 and lead["sd"] == pytest.approx(own.std(ddof=1)) and got["below_own_rewirings"]["of"] == 8
    assert (a["networks"], a["roots"]) == (8, 4) and (a["ci_low"], a["ci_high"]) == pytest.approx(paired_t_interval(pairs))


def test_a_network_that_the_analysis_left_out_is_left_out_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _stage_one(tmp_path / "one", monkeypatch, broken=1)
    capsys.readouterr()
    got = _read(tmp_path, one=folder)["control"]
    assert "STAGE 1, [NOT VALID AS IT STANDS: CHECK audits failed]" in capsys.readouterr().out
    assert got["failed_checks"] == ["CHECK audits"]
    assert got["below_own_rewirings"]["of"] == 7 and got["below_own_rewirings"]["networks"] == 1
    assert got["growths_over_rewirings"]["mean"] == pytest.approx(MEAN_SHIFT * np.mean(np.delete(GROWN, 1)))


def test_units_of_another_run_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _stage_one(tmp_path / "one", monkeypatch)
    path = folder / "units" / "img_000003.json"
    unit = json.loads(path.read_text(encoding="utf-8"))
    unit["audits"]["network"] = [_audit(0.4)]
    path.write_text(json.dumps(unit), encoding="utf-8")
    with pytest.raises(SystemExit, match="stage 1"):
        _read(tmp_path, one=folder)


def _stage_two(tmp_path: Path, second_tier: tuple[int, ...], per_root: int = 1, stored: bool = True) -> Path:
    """Leads of 0.2 to 0.6 decades; the networks in ``second_tier`` have a rewiring with such a task and a lead of 2 decades more."""
    out = tmp_path / "two"
    own = [-1.0] * 12
    lead = [0.2 + 0.1 * (i % 5) + (2.0 if i in second_tier else 0.0) for i in range(12)]
    rewired: list[list[float | None]] = [[-1.0 + v - 0.3, -1.0 + v + 0.3] for v in lead]
    rewired[11][0] = None  # one rewiring without a task: not in the primary outcome
    fake_run(out, own, rewired, [None] * 12, per_root=per_root)
    for i in second_tier:
        path = next((out / "units/forget/rewired").glob(f"img_{i:06d}_r1*"))
        path.write_text(json.dumps({**json.loads(path.read_text()), "tier": 2}))
    _analyze(out, fake_stored(tmp_path / "stored") if stored else tmp_path / "absent")
    return out


def test_only_networks_whose_rewirings_all_have_a_first_tier_task_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    got = _read(tmp_path, two=_stage_two(tmp_path, (2, 7)))
    c = got["forgetting"]["first_tier_rewirings"]
    left = [0.2 + 0.1 * (i % 5) for i in range(11) if i not in (2, 7)]
    assert (got["forgetting"]["first_tier_networks"], got["forgetting"]["networks_with_both_rewirings"]) == (9, 11)
    assert c["mean"] == pytest.approx(np.mean(left)) and (c["ci_low"], c["ci_high"]) == pytest.approx(paired_t_interval(left))
    assert f"factor {10 ** np.mean(left):.2f}" in capsys.readouterr().out and got["control"] is None


def test_roots_are_the_units_of_stage_two_and_its_failed_check_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = _stage_two(tmp_path, (3,), per_root=2, stored=False)
    capsys.readouterr()
    c = _read(tmp_path, two=folder)["forgetting"]["first_tier_rewirings"]
    lead = {i: 0.2 + 0.1 * (i % 5) for i in range(11) if i != 3}
    roots = [np.mean([lead[i] for i in (2 * k, 2 * k + 1) if i in lead]) for k in range(6)]
    assert (c["networks"], c["roots"]) == (10, 6) and (c["ci_low"], c["ci_high"]) == pytest.approx(paired_t_interval(roots))
    assert "STAGE 2, [NOT VALID AS IT STANDS: CHECK 2 failed]" in capsys.readouterr().out


def test_too_few_networks_are_said_and_not_computed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    got = _read(tmp_path, two=_stage_two(tmp_path, tuple(range(1, 11))))
    assert got["forgetting"]["first_tier_rewirings"] is None and got["forgetting"]["first_tier_networks"] == 1
    assert "not computed" in capsys.readouterr().out


def test_nothing_is_read_without_an_analysis_or_written_into_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="analyses first"):
        _read(tmp_path)
    folder = _stage_one(tmp_path / "one", monkeypatch)
    with pytest.raises(SystemExit, match="another place"):
        extras.main(["--control-dir", str(folder), "--forgetting-dir", str(tmp_path / "missing"), "--output", str(folder / "x.json")])
    assert not (folder / "x.json").exists()

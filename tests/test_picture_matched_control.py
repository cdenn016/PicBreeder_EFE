"""The script of run M6 from made-up stored files to its verdict.

Every network is made up and tiny and the encoder is a pixel thumbnail; no archive network and no model is loaded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from efe_picbreeder.encoder import PixelEncoder
from test_degree_preserving_control import _load, _stage

torch.set_num_threads(2)

hb = _load("run_human_bred_control")
m2 = _load("run_degree_preserving_control")
m6 = _load("run_picture_matched_control")


def test_picture_statistics_of_a_mirrored_and_a_flat_picture() -> None:
    ramp = torch.linspace(0.0, 1.0, 8)
    mirrored = torch.minimum(ramp, ramp.flip(0)).expand(3, 8, 8)
    flat = torch.full((3, 8, 8), 0.5)
    statistics = m6.picture_statistics(torch.stack([mirrored, ramp.expand(3, 8, 8), flat]))
    assert statistics[0, 0] == pytest.approx(0.0, abs=1e-12) and statistics[1, 0] > 0.5
    assert np.all(statistics[2] == 0.0)


def test_distances_are_in_standard_deviations_over_the_candidates() -> None:
    candidates = np.array([[0.0, 5.0, 1.0], [2.0, 5.0, 1.0]])
    distance = m6.statistic_distances(candidates, np.array([2.0, 5.0, 1.0]))
    assert distance.tolist() == pytest.approx([2.0, 0.0])


def test_closeness_is_the_share_of_the_gap_in_cosine() -> None:
    assert m6.closeness({"matched": 0.8, "stored": 0.6}) == pytest.approx(0.5)


def test_run_from_the_stored_sample_to_the_verdict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _stage(monkeypatch, tmp_path)
    monkeypatch.setattr(m6, "MIN_NETWORKS", 2)
    monkeypatch.setattr(m6, "BATCH", 4)
    sample_path = tmp_path / "outputs" / "paper1" / "human_bred_control" / "sample.json"
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    for net in sample["networks"]:  # protocol 8 keeps its rewirings in the sample
        net["rewirings"] = [net["genome"]] * 3
    sample_path.write_text(json.dumps(sample), encoding="utf-8")
    argv = ["--root", str(tmp_path), "--num-threads", "2", "--candidates", "12"]
    out = tmp_path / "outputs" / "paper1" / "m6_picture_matched_rewirings"
    m6.main([*argv, "--dry-run"])
    assert not out.exists()

    m6.main(argv)
    drawn = json.loads((out / "matched.json").read_text(encoding="utf-8"))
    assert "matched.json" in (out / ".gitignore").read_text(encoding="utf-8")
    assert len(drawn["networks"]) == 7 and all(len(n[k]) == 3 for n in drawn["networks"] for k in m6.SELECTIONS)
    result = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert result["checks"]["1"]["pass"] and result["checks"]["3"]["pass"] and result["checks"]["4"]["pass"]
    assert result["primary"]["n"] == 4 and set(result["released"]) == set(m2.RELEASED)
    assert result["matched_minus_stored"]["n"] == 4 and set(result["holm_p"]) == set(hb.PROXIES)
    assert result["closest_third"]["n"] == 2
    assert "Verdict" in (out / "M6_REPORT.md").read_text(encoding="utf-8") and (out / "provenance.json").exists()

    with pytest.raises(SystemExit, match="--resume"):
        m6.main(argv)
    monkeypatch.setattr(hb, "load_encoder", lambda: pytest.fail("the analysis needs no encoder"))
    m6.main([*argv, "--stage", "analyze"])
    again = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert again["primary"] == result["primary"]


def test_nearest_rewirings_are_the_ones_kept() -> None:
    encoder = PixelEncoder(target_size=8)
    images = torch.stack([torch.linspace(0, 1, 8).expand(3, 8, 8), torch.linspace(1, 0, 8).expand(3, 8, 8)])
    e = encoder.encode(images).double().numpy()
    assert (e @ e[0]).argmax() == 0

"""Tests of the repeated transfer audit and of the token swaps with several pools. No model is loaded."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "scripts"))

import remeasure_paper2_audits as rem  # noqa: E402

torch.set_num_threads(1)
SEEDS = (42, 137, 256, 512, 1024)


@pytest.fixture(autouse=True)
def _keep_module_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rem.p3b, "CrossFamilyTransferAuditor", rem.p3b.CrossFamilyTransferAuditor)
    monkeypatch.setattr(rem.RecordingAuditor, "unseen", ())
    monkeypatch.setattr(rem.torch, "set_num_threads", lambda n: None)


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


# --- Transfer ---------------------------------------------------------------------------------------


def _embed(texts: Sequence[str]) -> torch.Tensor:
    """Noise per text; a text with ``#k`` also carries concept ``k``."""
    z = torch.stack([torch.randn(24, generator=torch.Generator().manual_seed(sum(ord(c) * 131**i for i, c in enumerate(t)) % 2**31)) for t in texts])
    for i, t in enumerate(texts):
        if "#" in t:
            z[i, int(t.split("#")[1].split()[0])] += 8.0
    return z


def _audit(arms: dict[str, list[tuple[str, str]]], highest: float = math.inf) -> dict[str, dict[str, Any]]:
    """What a runner does: one auditor per scorer model, one report per arm. Null passages above ``highest`` on a concept are left out."""
    out = {}
    for model in ("small", "large"):
        auditor = rem.p3b.CrossFamilyTransferAuditor(model, encode_residuals_fn=_embed)
        null = [t for t in (f"{model} null {i}" for i in range(600)) if float(_embed([t])[0, :8].max()) < highest]
        auditor.fit_probes({f"c{k}": [f"{model} #{k} passage {i}" for i in range(6)] for k in range(8)}, null[:120])
        out[model] = {arm: auditor.audit_elites(pairs, seed=42).to_dict() for arm, pairs in arms.items()}
    return out


ARMS = {"with": [(f"c{i % 8}", f"text {i} #{i % 8}") for i in range(32)], "without": [(f"c{i % 8}", f"text {i}") for i in range(32)]}


def _transfer(
    root: Path, monkeypatch: pytest.MonkeyPatch, change: float = 0.0, arms: dict[str, list[tuple[str, str]]] = ARMS, highest: float = math.inf
) -> list[int]:
    """Stored values of the table of phase 3b, and a stand-in for its runner; returns the list of its calls."""
    stored = _audit(arms, highest)
    stored["small"]["with"]["mean_target_zscore"] += change
    _write(root / rem.PAPER2 / rem.TABLES["phase3b"][1] / "runs" / "phase5_audits.json", {"cross_family": {"models": {m: {"arms": a} for m, a in stored.items()}}})
    calls: list[int] = []

    def runner(cfg: dict[str, Any], folder: Path, stored_root: Path, num_threads: int) -> dict[str, dict[str, Any]]:
        calls.append(num_threads)
        rem.RecordingAuditor.unseen = [f"unseen {i}" for i in range(rem.UNSEEN_PASSAGES)]
        rem.p3b.CrossFamilyTransferAuditor = rem.RecordingAuditor
        return _audit(arms, highest)

    monkeypatch.setattr(rem, "transfer_phase3b", runner)
    return calls


def test_transfer_is_read_against_the_heldout_null_and_resumed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls = _transfer(tmp_path, monkeypatch)
    argv = ["transfer", "--stored-root", str(tmp_path), "--tables", "phase3b", "--num-threads", "1"]
    out = tmp_path / rem.PAPER2 / "transfer_heldout_null"
    rem.main([*argv, "--dry-run"])
    assert not out.exists() and not calls and "4 rows" in capsys.readouterr().out
    rem.main(argv)
    text = capsys.readouterr().out
    assert text.index("## Checks") < text.index("- all checks passed") < text.index("## Results")
    result = json.loads((out / "transfer.json").read_text(encoding="utf-8"))
    rows = {(r["model"], r["arm"]): r for r in result["rows"]}
    assert result["failed_checks"] == [] and len(rows) == 4
    for model in ("small", "large"):
        assert rows[model, "with"]["above_null"] and rows[model, "with"]["concept_specific"]
        assert not rows[model, "without"]["above_null"] and not rows[model, "without"]["concept_specific"]
    record = json.loads((out / "phase3b.json").read_text(encoding="utf-8"))
    unseen = record["models"]["small"]["unseen_passages"]
    assert abs(unseen["heldout"]) < 3 * unseen["heldout_se"] and unseen["fit"] == rows["small", "with"]["offset_of_null"]
    mean, sd = unseen["mean_and_sd_by_probe"]["c0"]
    summary = record["models"]["small"]["arms"]["with"]["per_concept_summary"]
    assert len(unseen["mean_and_sd_by_probe"]) == 8 and rows["small", "with"]["unseen"]["concepts"]["mean"] == pytest.approx(
        sum((s["mean_target_zscore_heldout_null"] - m) / d for s, (m, d) in zip(summary.values(), unseen["mean_and_sd_by_probe"].values())) / 8)
    assert abs(mean) < 0.5 < sd < 2.0
    assert len(record["models"]["small"]["arms"]["with"]["per_elite_results"]) == 32
    assert json.loads((out / "settings.json").read_text(encoding="utf-8"))["provenance"]["git_commit"]
    rem.main(argv)
    assert calls == [1]
    with pytest.raises(SystemExit, match="other settings"):
        rem.main([*argv[:-1], "2"])


def test_a_value_that_is_not_repeated_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _transfer(tmp_path, monkeypatch, change=0.2)
    rem.main(["transfer", "--stored-root", str(tmp_path), "--tables", "phase3b", "--num-threads", "1", "--out-dir", str(tmp_path / "new")])
    text = capsys.readouterr().out
    assert "FAILED: phase3b, small, with: mean_target_zscore differs by 0.2" in text
    assert "not read because a check failed: phase3b" in text and "| phase3b |" not in text


def _rows(root: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Rows by model and arm, and the record of the table."""
    out = root / rem.PAPER2 / "transfer_heldout_null"
    result, record = (json.loads((out / name).read_text(encoding="utf-8")) for name in ("transfer.json", "phase3b.json"))
    assert result["failed_checks"] == [] and all(r["read"] for r in result["rows"])
    return {(r["model"], r["arm"]): r for r in result["rows"]}, record


def test_ordinary_texts_do_not_pass_when_the_null_passages_are_selected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    arms = {"with": ARMS["with"], "without": [(f"c{i % 8}", f"text {i}") for i in range(320)]}
    _transfer(tmp_path, monkeypatch, arms=arms, highest=1.0)  # as in the runners, the passages highest on a concept are no null passages
    rem.main(["transfer", "--stored-root", str(tmp_path), "--tables", "phase3b", "--num-threads", "1"])
    rows, record = _rows(tmp_path)
    for model in ("small", "large"):
        unseen, plain = record["models"][model]["unseen_passages"], rows[model, "without"]
        assert unseen["heldout"] > 3 * unseen["heldout_se"]  # the table is read all the same
        assert plain["heldout"]["concepts"]["ci95_lo"] > 0 and plain["heldout"]["concepts"]["p_value_one_sided_gt0"] < 0.01
        assert not plain["above_null"] and abs(plain["unseen"]["concepts"]["mean"]) < 0.5 * plain["heldout"]["concepts"]["mean"]
        assert rows[model, "with"]["above_null"] and rows[model, "with"]["concept_specific"]
    text = capsys.readouterr().out
    assert "- all checks passed" in text and "## Offset of unseen passages" in text and "above ordinary passages: 2 of 4 testable rows" in text


def test_rows_with_too_few_concepts_are_no_part_of_the_correction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _transfer(tmp_path, monkeypatch, arms={**ARMS, "few": [(f"c{i % 2}", f"text {i} #{i % 2}") for i in range(6)]})
    rem.main(["transfer", "--stored-root", str(tmp_path), "--tables", "phase3b", "--num-threads", "1"])
    rows, _ = _rows(tmp_path)
    assert len(rows) == 6 and rows["small", "few"]["heldout"]["concepts"]["n"] == 2
    assert not {"above_null", "holm_p_above_null", "concept_specific", "holm_p_concept_specific"} & set(rows["small", "few"])
    assert rows["small", "with"]["holm_p_above_null"] == pytest.approx(4 / 2**8)  # four rows of eight concepts, not six
    text = capsys.readouterr().out
    assert text.count("| not testable |") == 4 and "above the arm's other texts: 2 of 4 testable rows" in text


def test_a_folder_with_other_files_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _transfer(tmp_path, monkeypatch)
    _write(tmp_path / "used" / "summary.json", {})
    with pytest.raises(SystemExit, match="holds other files"):
        rem.main(["transfer", "--stored-root", str(tmp_path), "--tables", "phase3b", "--out-dir", str(tmp_path / "used")])


# --- Token swaps ------------------------------------------------------------------------------------


class _Tokenizer:
    bos_token_id = eos_token_id = pad_token_id = unk_token_id = None
    words = [f"\u2581{a}{b}{c}{d}" for a in "abcdefgh" for b in "ijklmnop" for c in "qrstuvwx" for d in "abcdefgh"]

    def __init__(self) -> None:
        self.items = list(enumerate(self.words))
        random.shuffle(self.items)  # another order in every process

    def get_vocab(self) -> dict[str, int]:
        return {w: i for i, w in self.items}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.words.index(f"\u2581{w}") if f"\u2581{w}" in self.words else sum(map(ord, w)) for w in text.split()]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self.words[i][1:] for i in ids)


def _swaps(root: Path, monkeypatch: pytest.MonkeyPatch, change: float = 0.0) -> None:
    """Stored cascading runs with their edits, scored by a stand-in teacher."""
    encoder = SimpleNamespace(tokenizer=_Tokenizer(), model=SimpleNamespace(config=SimpleNamespace(vocab_size=4096)),
                              encode_batch=lambda texts, **_: texts, compute_tail_nll=lambda texts: torch.tensor([float(len(t)) for t in texts]))
    monkeypatch.setattr(rem, "load_gemma3", lambda *a: (encoder, None, None))
    monkeypatch.setattr(rem.p3b, "make_concept_labels", lambda bank: tuple(f"c{i}" for i in range(24)))
    monkeypatch.setattr(rem.p3b, "edit_activations", lambda enc, bank, white, texts, *, tau: torch.sigmoid(_embed(texts)))
    monkeypatch.setattr(rem.p3b, "load_reference_corpus", lambda **_: ([], ["held out"], "corpus"))
    cfg = rem.load_config(rem.TABLES["phase3b"][0])
    runs = {"llm_mut_cascading_efe": {s: {"top_elites": [{"concept_idx": i, "realized_text": f"text {i}"} for i in range(6)]} for s in SEEDS}}
    for name, pool in zip(rem.STORED_SWAP_FOLDERS, (301, 302)):
        audit = rem.p3b.run_continual_edit_audit(encoder, None, None, None, runs, ["held out"], SEEDS, cfg["phase5_validation"], tau=1.0,
                                                 methods=(rem.SWAP,), swap_pool_seed=pool)
        audit["per_seed"]["42"][rem.SWAP]["steps"][0]["delta_target"] += change
        for row in audit["per_seed"].values():
            row["direct_objective_evolution"] = {"mean_delta_target": 0.9}
        folder = root / rem.PAPER2 / name / "runs"
        _write(folder / "phase5_audits.json", rem.p3b._json_sanitize({"continual_edit": audit}))
        for s in SEEDS:
            _write(folder / f"llm_mut_cascading_efe_seed{s}.json", runs["llm_mut_cascading_efe"][s])


def test_token_swaps_are_repeated_with_several_pools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _swaps(tmp_path, monkeypatch)
    argv = ["token-swaps", "--stored-root", str(tmp_path), "--num-threads", "1", "--draws", "3"]
    out = tmp_path / rem.PAPER2 / "token_swap_pools"
    rem.main([*argv, "--dry-run"])
    assert not out.exists()
    rem.main(argv)
    assert "- all checks passed" in capsys.readouterr().out
    result = json.loads((out / "token_swaps.json").read_text(encoding="utf-8"))
    gain = result["metrics"]["mean_delta_target"]
    assert result["pools"] == [42, 1, 2] and len(gain["mean_by_pool"]) == 3 and gain["min_over_pools"] < gain["max_over_pools"]
    assert gain["mean"] == pytest.approx(sum(gain["mean_by_pool"]) / 3) and gain["first_pool"]["mean"] == gain["mean_by_pool"][0]
    assert set(gain["stored"]) == set(rem.STORED_SWAP_FOLDERS)
    assert result["gain_minus_direct_evolution"]["mean"] == pytest.approx(gain["mean"] - 0.9)
    files = {p: p.stat().st_mtime_ns for p in (out / "draws").iterdir()}
    (out / "draws" / "pool002_seed42.json").unlink()
    rem.main([*argv[:-1], "4"])  # the missing file and a further pool
    after = {p: p.stat().st_mtime_ns for p in (out / "draws").iterdir()}
    assert len(after) == 20 and sum(files[p] != after[p] for p in files) == 1


def test_stored_edits_that_are_not_repeated_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _swaps(tmp_path, monkeypatch, change=0.1)
    rem.main(["token-swaps", "--stored-root", str(tmp_path), "--num-threads", "1", "--draws", "2"])
    text = capsys.readouterr().out
    assert "FAILED: the stored texts do not repeat their stored gains" in text and "## Results" not in text

"""Accuracy of an answer that ignores the prompt, and its rows in the Paper 4 tables. Toy tokenizer, no model."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("USE_TF", "0")

import pytest
import torch
import transformers

from llm_efe_picbreeder.grafting.benchmark_suites import (
    PromptContinuationItem,
    build_suite_a_dataset,
    compute_continuation_metrics,
    constant_answer_accuracy,
    constant_answer_floor,
    encode_answer,
)
from llm_efe_picbreeder.plasticity import p4_runner_core as core

torch.set_num_threads(2)


class _Words:
    """One token per word, numbered in the order of appearance."""

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.ids.setdefault(w, len(self.ids)) for w in text.split()]


def _items(*answers: str) -> list[PromptContinuationItem]:
    return [PromptContinuationItem(0, "skill", "p", f"prompt {i}", a) for i, a in enumerate(answers)]


def test_floor_is_the_most_frequent_training_token_at_each_position() -> None:
    task = SimpleNamespace(
        train=_items("QED: so a", "QED: so b", "QED: thus c"),
        test=_items("QED: so x", "QED: thus x", "no so x", "QED:"),
    )
    # Position 1: 'QED:', 3 of 4. Position 2: 'so', 2 of 3. Position 3: a, b and c are tied and never right, 0 of 3.
    floor = constant_answer_floor([task, task], _Words(), splits=("test", "train"))
    assert floor["test"] == [pytest.approx(5 / 10)] * 2
    # On the training answers themselves a tied token is right in 1 of 3 cases: 3 + 2 + 1 of 9.
    assert floor["train"][0] == pytest.approx(6 / 9)


def test_ties_are_averaged_whatever_the_order_of_the_answers() -> None:
    a, b = [1, 5], [2, 5]
    for train in ([a, b], [b, a]):
        assert constant_answer_accuracy(train, [a]) == pytest.approx(1.5 / 2)
        assert constant_answer_accuracy(train, [a, a, a, b]) == pytest.approx((2 + 4) / 8)
    # Positions that no training answer reaches are scored and never right.
    assert constant_answer_accuracy([[1]], [[1, 2, 3]]) == pytest.approx(1 / 3)
    assert constant_answer_accuracy([[1]], []) == 0.0


def test_floor_scores_the_same_tokens_as_the_accuracy_of_an_arm() -> None:
    """A model that always gives the constant answer gets the floor as its top-1 accuracy."""
    train, test = [[1, 2, 3], [1, 2, 4], [1, 5, 3]], [[1, 2, 3], [1, 5], [6, 2, 3]]
    tgt, valid = torch.zeros(3, 3, dtype=torch.long), torch.zeros(3, 3, dtype=torch.bool)
    for i, ids in enumerate(test):
        tgt[i, : len(ids)], valid[i, : len(ids)] = torch.tensor(ids), True
    logits = torch.zeros(3, 3, 8)
    logits[:, torch.arange(3), torch.tensor([1, 2, 3])] = 5.0
    assert compute_continuation_metrics(logits, logits, tgt, valid)["top1_acc"] == pytest.approx(constant_answer_accuracy(train, test))


def test_only_the_scored_tokens_count() -> None:
    tok = _Words()
    assert encode_answer(tok, "  a b c d e f") == tok.encode("a b c d")
    assert encode_answer(tok, "a b c", max_target_tokens=2) == tok.encode("a b")


def test_floors_of_the_suites_cover_every_task_and_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Words())
    suite_a = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    floors = core.answer_floors({"model": {"model_id": "toy"}, "experiment": {}}, suite_a)
    assert {s: {k: len(v) for k, v in f.items()} for s, f in floors.items()} == {
        "suite_c1": {"test": 6}, "suite_c2": {"test": 12, "paraphrase_test": 12}, "suite_c3": {"test": 6},
    }  # fmt: skip
    # The answers of T3 in C1 and of T9 in C2 open with the same words, which a constant answer gets right.
    assert max(range(6), key=floors["suite_c1"]["test"].__getitem__) == 2
    assert max(range(12), key=floors["suite_c2"]["test"].__getitem__) == 8


def _seed(recalls: list[float]) -> dict[str, Any]:
    steps = [{"train_info": {}}] + [{"train_info": {"pos_route_recall": r, "train_ce_deployed_forward": 1.0}} for r in recalls]
    metrics = {"avg_current_top1_t1_t6": 0.4, "final_avg_top1_t1_t6": 0.3}
    return {
        "base_ungrafted": {"avg_top1": 0.2, "per_task_top1": [0.1, 0.3]},
        "arms": {"wise_dual_memory": {"summary": metrics, "steps": steps}, "span": {"summary": metrics, "steps": [{"train_info": {}}]}},
    }


def test_report_prints_the_floor_and_the_recall_of_the_router_beside_the_accuracies(tmp_path: Path) -> None:
    runs = [_seed([0.9, 0.1]), _seed([1.0, 0.0])]
    arms = core._agg_arm_metrics(runs, ["wise_dual_memory", "span"], ("avg_current_top1_t1_t6", "final_avg_top1_t1_t6"))
    recall = arms["wise_dual_memory"]["own_token_route_recall"]
    assert recall["mean"] == pytest.approx(0.5) and recall["lowest_step"] == 0.0
    assert (recall["steps_below_0.3"], recall["n_steps"]) == (2, 4) and "own_token_route_recall" not in arms["span"]
    ref = core._reference_accuracy({"test": [0.5, 0.2]}, runs)
    assert ref["constant_answer"] == pytest.approx(0.35) and ref["better_of_constant_and_base"] == pytest.approx(0.4)
    assert core._reference_accuracy({"test": [0.5, 0.2]}, [{"arms": {}}])["better_of_constant_and_base"] is None
    summary = {
        "model_id": "toy", "timestamp_utc": "t", "seeds": [1, 2], "zero_leakage": {"total_overlap": 0}, "hypotheses": {},
        "taken_over": {"from": "configs/old.yaml", "arms": {"suite_c1": ["span"]}},
        "suite_c1": {"arms": arms, "base_ungrafted": {"avg_top1": {"mean": 0.2}}, "reference_accuracy": ref},
    }  # fmt: skip
    core._write_markdown_report(summary, tmp_path / "report.md")
    lines = (tmp_path / "report.md").read_text(encoding="utf-8").splitlines()
    row = {ln.split("|")[1].strip().split(" (")[0]: ln for ln in lines if ln.startswith("| ")}
    assert "0.3500 | 0.3500" in row["constant answer"] and "0.4000 | 0.4000" in row["better of constant answer and base_ungrafted, per task"]
    assert "mean 0.50, lowest 0.00, below 0.30 at 2 of 4 tasks" in row["wise_dual_memory"] and "recall" not in row["span"]
    assert any("T1 0.500, T2 0.200" in ln for ln in lines) and any("`configs/old.yaml`:** span" in ln for ln in lines)

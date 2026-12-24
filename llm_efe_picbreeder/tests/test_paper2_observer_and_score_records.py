"""Tests of the search engine, the teacher, the judge, and the run records and reports of Phases 2 and 3 of Paper 2.

Covered are the labels of niches that a burst refined in place, texts encoded once, the copy of the caller's SAE, blocks
in the tail likelihood, the prompt of the language-model judge, archive measures at equal size, the code and vectors
stored with a run, and the verdicts of both reports. No language model is loaded.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import pytest
import torch
from test_paper2_track2_corrections import (
    LEXICON,
    REALIZER,
    SEEDS,
    WHITENING,
    _config,
    _Genome,
    _phase2_summary,
    _phase3_cfg,
    _phase3_run,
    _RecordingAuditor,
    _script,
    _TextCache,
)
from test_track2_engine import _make_tiny_gpt2_teacher
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from llm_efe_picbreeder.diagnostics import diversity_metrics as dm
from llm_efe_picbreeder.diagnostics.run_records import code_line, code_record, group_by_code, load_archive_vectors, save_archive_vectors
from llm_efe_picbreeder.engine.branching_archive import SymmetricConceptArchive
from llm_efe_picbreeder.engine.cascading_exaptation import (
    FrozenTeacherEoTAdapter,
    Track2CascadeLineageTracker,
)
from llm_efe_picbreeder.observer.baselines import LlmAsJudgeObserver
from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank
from llm_efe_picbreeder.teacher.discrete_eot import MultiWrapperDiscreteEoT, NaturalnessConfig
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(1)
TEXTS = ["crystal orbit lattice", "pulse bridge", "crystal orbit lattice", "prism flux current river stone", "pulse bridge"]


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def _insert(archive: SymmetricConceptArchive, genome: _Genome, label: str, detail: float) -> None:
    archive.insert(genome, concept_idx=ord(label) - ord("a"), concept_label=label, u_detail_eot=detail, margin_eot=detail, u_eot_sd=detail, bald_score=0.0,
                   generation=1)


def _copy(genome: _Genome) -> _Genome:
    genome._is_elitism_clone = True  # type: ignore[attr-defined]
    return genome


def test_a_cascade_refined_in_place_is_not_an_in_burst_shift() -> None:
    lineage, archive = Track2CascadeLineageTracker(), SymmetricConceptArchive()
    lineage.register_initial([_Genome(1, 0, 0.5)])
    lineage.register_burst_elite(_Genome(2, 0, 0.6), source_genome_id=1, target_concept="a", burst_id=0, generation=1)
    lineage.register_offspring([_Genome(3, 1, 0.5, (2,))], 2)  # an outer descendant, which wins niche b
    lineage.register_burst_elite(_Genome(4, 1, 0.7), source_genome_id=3, target_concept="b", burst_id=1, generation=3)  # refined in b
    lineage.register_burst_elite(_Genome(5, 2, 0.7), source_genome_id=1, target_concept="a", burst_id=2, generation=4)  # a burst on a that ended in c
    lineage.register_offspring([_Genome(6, 3, 0.5, (2,))], 5)
    for genome, label in ((_Genome(4, 1, 0.7), "b"), (_Genome(5, 2, 0.7), "c"), (_Genome(6, 3, 0.5), "d")):
        _insert(archive, genome, label, genome.strength)
    summary = lineage.analyze_final_archive(archive, [])
    outer = summary["outer_cross_concept_cascades"]
    assert (list(outer["final_top1_niches"]), list(outer["final_top1_niches_refined_in_place"])) == (["d"], ["b"])
    assert (outer["num_final_top1_niches"], outer["num_final_top1_niches_refined_in_place"]) == (1, 1)
    assert list(summary["in_burst_concept_shifts"]["final_top1_niches"]) == ["c"]


@pytest.mark.parametrize("copied", [False, True])
def test_a_burst_on_a_niche_that_a_shift_opened_is_not_a_refined_cascade(copied: bool) -> None:
    """The leader of ``c`` came from the elite of a burst on ``a``, or from its unmutated copy, and not from an outer descendant."""
    lineage, archive = Track2CascadeLineageTracker(), SymmetricConceptArchive()
    lineage.register_initial([_Genome(1, 0, 0.5)])
    lineage.register_burst_elite(_Genome(2, 2, 0.6), source_genome_id=1, target_concept="a", burst_id=0, generation=1)  # ended in c
    lineage.register_offspring([_copy(_Genome(3, 2, 0.6, (2,)))], 2)
    lineage.register_burst_elite(_Genome(4, 2, 0.7), source_genome_id=3 if copied else 2, target_concept="c", burst_id=1, generation=3)
    lineage.register_offspring([_copy(_Genome(5, 2, 0.7, (4,)))], 4)
    _insert(archive, _Genome(5 if copied else 4, 2, 0.7), "c", 0.7)
    # In b, an outer descendant of the first burst was refined in place, and the leader is that text or its copy.
    lineage.register_offspring([_Genome(6, 1, 0.5, (2,))], 4)
    lineage.register_burst_elite(_Genome(7, 1, 0.7), source_genome_id=6, target_concept="b", burst_id=2, generation=5)
    lineage.register_offspring([_copy(_Genome(8, 1, 0.7, (7,)))], 6)
    _insert(archive, _Genome(8 if copied else 7, 1, 0.7), "b", 0.7)
    summary = lineage.analyze_final_archive(archive, [])
    outer = summary["outer_cross_concept_cascades"]
    assert list(outer["final_top1_niches_refined_in_place"]) == ["b"] and outer["num_final_top1_niches"] == 0
    assert list(summary["in_burst_concept_shifts"]["final_top1_niches"]) == ["c"]


def _tiny_adapter(**kw: Any) -> FrozenTeacherEoTAdapter:
    teacher = _make_tiny_gpt2_teacher(d_model=32, d_sae=64, vocab_size=64, seed=61)
    eot = MultiWrapperDiscreteEoT(teacher, wrappers=("Analyze the structure:", "Evaluate this concept:"),
                                  naturalness_config=NaturalnessConfig(nu_lo=0.0, nu_hi=20.0, len_min=1, len_max=64, tau_dm=10.0))
    whitening = FrozenWhiteningProjection(r_rogue=2, d_out=8, eta_shrinkage=0.10)
    whitening.fit(teacher.encode_batch([f"alpha beta topic{i} item{i % 7}" for i in range(40)], max_length=32).pooled_residual)
    bank = CuratedConceptBank(pos_sae_indices=torch.arange(4), pos_scales=torch.ones(4), pos_frequencies=torch.full((4,), 0.05),
                              pos_top_tokens=[["c0"], ["c1"], ["c2"], ["c3"]], neg_sae_indices=torch.tensor([4, 5]), neg_scales=torch.ones(2))
    return FrozenTeacherEoTAdapter(eot=eot, concept_bank=bank, whitening=whitening, max_length=32, **kw)


def test_a_repeated_text_passes_the_teacher_once_on_request(monkeypatch: pytest.MonkeyPatch) -> None:
    every, distinct = _tiny_adapter(), _tiny_adapter(encode_distinct_texts=True)
    seen: list[int] = []
    encode = distinct.eot.encode_views
    monkeypatch.setattr(distinct.eot, "encode_views", lambda texts, **kw: seen.append(len(texts)) or encode(texts, **kw))
    a, b = every(TEXTS), distinct(TEXTS)
    assert seen == [3] and b.texts == TEXTS
    for name in ("raw_residuals", "z_white", "s_pos", "s_neg", "u_broad_views", "margin_views", "u_detail_views", "r_nat_pre_nll"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-4), name
    assert torch.equal(a.best_concept_idx, b.best_concept_idx) and torch.equal(a.content_lengths, b.content_lengths)
    order = [4, 2, 0, 1]
    assert torch.allclose(a.tail_nll_fn(order), b.tail_nll_fn(order), atol=1e-5)
    assert distinct(TEXTS[:2]).texts == TEXTS[:2] and seen == [3, 2]


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------


def test_the_sae_of_the_caller_keeps_its_dtype() -> None:
    source = _make_tiny_gpt2_teacher(seed=5)
    sae, model = source.sae, source.model
    weights = sae.W_enc.clone()
    encoder = LLMTeacherSAEEncoder(model, source.tokenizer, sae, hook_layer=1, hook_site="resid_post", dtype=torch.bfloat16)
    assert encoder.sae.W_enc.dtype == torch.bfloat16
    assert sae.W_enc.dtype == torch.float32 and torch.equal(sae.W_enc, weights)
    model.float()
    assert LLMTeacherSAEEncoder(model, source.tokenizer, sae, hook_layer=1, hook_site="resid_post", dtype=torch.float32).sae is sae


@pytest.mark.parametrize("wrapped", [True, False])
def test_the_tail_likelihood_does_not_depend_on_the_block_size(wrapped: bool) -> None:
    teacher = _make_tiny_gpt2_teacher(seed=9)
    prefix = teacher.precompute_prefix_kv("Analyze the structure:") if wrapped else None
    batch = teacher.encode_batch(TEXTS, prefix_kv=prefix, max_length=32, return_hidden_at_hook=True)
    assert teacher.tail_nll_block_rows is None  # the stored runs
    together = teacher.compute_tail_nll(batch)
    rows: list[int] = []
    project = teacher._project_logits
    teacher._project_logits = lambda h: rows.append(len(h)) or project(h)  # type: ignore[method-assign]
    teacher.tail_nll_block_rows = 2
    assert torch.allclose(teacher.compute_tail_nll(batch), together, atol=1e-5)
    assert len(rows) > 1 and max(rows) == 2


def test_a_late_request_for_a_likelihood_does_not_encode_the_whole_dictionary(monkeypatch: pytest.MonkeyPatch) -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    adapter = _tiny_adapter()
    cache = p3.SharedCuratedTeacherCache(adapter.eot, adapter.concept_bank, adapter.whitening, max_length=32)
    first = cache.evaluate_curated(TEXTS, need_tail_nll=False, compute_dark_matter=False)
    assert first["tail_nll_fn"] is None
    encode, encoder = adapter.eot.encoder.encode_batch, adapter.eot.encoder
    asked: list[Any] = []
    monkeypatch.setattr(encoder, "encode_batch", lambda texts, **kw: asked.append(kw["concept_idx"]) or encode(texts, **kw))
    late = cache.evaluate_curated(TEXTS)["tail_nll_fn"](range(len(TEXTS)))
    assert len(asked) == 1 and torch.equal(asked[0], adapter.concept_bank.all_sae_indices)  # None would be the whole dictionary
    batch = encode(TEXTS, prefix_kv=adapter.eot.prefix_caches[0], concept_idx=None, max_length=32, return_hidden_at_hook=True)
    assert torch.allclose(late, encoder.compute_tail_nll(batch), atol=1e-5)


# ---------------------------------------------------------------------------
# Language-model judge
# ---------------------------------------------------------------------------


class _WordTokenizer:
    """One token per word, with a decoder."""

    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def __init__(self) -> None:
        self.words: list[str] = ["<pad>", "<bos>", "<eos>"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        for w in text.split():
            if w not in self.words:
                self.words.append(w)
        return [self.words.index(w) for w in text.split()]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self.words[i] for i in ids if i > 2 or not skip_special_tokens)


def _tiny_judge(**kw: Any) -> LlmAsJudgeObserver:
    torch.manual_seed(3)
    cfg = Gemma3TextConfig(vocab_size=256, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                           sliding_window=64, final_logit_softcapping=5.0, attn_implementation="eager")
    return LlmAsJudgeObserver(model=Gemma3ForCausalLM(cfg).eval(), tokenizer=_WordTokenizer(), max_history_items=6, max_history_tokens=64, **kw)


def test_the_judge_keeps_its_rubric_and_whole_items_on_request() -> None:
    history = [f"Idea {i} joins a lattice to a slow and heavy tide." for i in range(6)]
    cut, whole = _tiny_judge(), _tiny_judge(whole_history_items=True)
    for judge in (cut, whole):
        judge.history_texts = list(history[:1])
        assert judge.prompt_contents() == {"history_items": 1, "whole_items_in_prompt": 1, "rubric_in_prompt": True}
        judge.history_texts = list(history)
    # 25 words of rubric and heading, 12 of the question and 11 per item, of which the first form cuts from the front.
    assert cut.prompt_contents() == {"history_items": 6, "whole_items_in_prompt": 4, "rubric_in_prompt": False}
    assert len(cut._history_prefix_ids()) == 65
    kept = whole.prompt_contents()
    assert kept["rubric_in_prompt"] and 0 < kept["whole_items_in_prompt"] < 4 and len(whole._history_prefix_ids()) <= 65
    prompt = whole.tokenizer.decode(whole._history_prefix_ids())
    assert history[-1] in prompt and history[0] not in prompt and prompt.endswith("Answer Yes or No.")


def test_the_judge_reads_the_same_margin_from_the_last_position_alone() -> None:
    every, last = _tiny_judge(), _tiny_judge(project_last_position=True)
    every.history_texts, last.history_texts = ["A first idea."], ["A first idea."]
    expected = every.score_texts(TEXTS).score
    rows: list[int] = []
    last._get_history_prefix_kv()  # the prefix still passes the whole model
    last.model.lm_head.register_forward_pre_hook(lambda _, args: rows.append(args[0].reshape(-1, args[0].shape[-1]).shape[0]))
    assert torch.allclose(last.score_texts(TEXTS).score, expected, atol=1e-5) and expected.std() > 0
    assert rows == [len(TEXTS)]


# ---------------------------------------------------------------------------
# Archives of different size
# ---------------------------------------------------------------------------


def _unit(n: int, seed: int, d: int = 8) -> torch.Tensor:
    return torch.nn.functional.normalize(torch.randn((n, d), generator=torch.Generator().manual_seed(seed)), dim=-1)


def test_diversity_at_a_common_size() -> None:
    z = _unit(60, 0)
    out = dm.diversity_at_size(z, 20, draws=10, seed=1)
    assert set(out) == set(dm.SIZE_DEPENDENT_METRICS)
    for name, row in out.items():
        assert (row["n"], row["n_common"]) == (60, 20) and row["sd_over_draws"] > 0
        assert row["value_as_stored"] == dm.compute_diversity_suite(z)[name]
    assert out["rbf_gram_erank"]["value_at_n_common"] < out["rbf_gram_erank"]["value_as_stored"]
    assert out == dm.diversity_at_size(z, 20, draws=10, seed=1)
    whole = dm.diversity_at_size(z, 60)
    assert all(r["value_at_n_common"] == r["value_as_stored"] and r["sd_over_draws"] == 0.0 for r in whole.values())
    with pytest.raises(ValueError, match="n_common"):
        dm.diversity_at_size(z, 61)


def test_a_larger_archive_of_the_same_texts_has_no_lead_at_equal_size() -> None:
    large = {s: _unit(80, s) for s in SEEDS}
    small = {s: z[:20] for s, z in large.items()}
    result = dm.compare_archives_at_equal_size({"full": small, "other": large}, "full", draws=30)
    assert result is not None and result["n_common"] == {str(s): 20 for s in sorted(SEEDS)}
    erank = result["arms"]["other"]["rbf_gram_erank"]
    stored = sum(dm.rbf_gram_effective_rank(z) for z in large.values()) / len(SEEDS)
    at_n = result["arms"]["full"]["rbf_gram_erank"]["mean"]
    assert stored > 1.5 * at_n and erank["mean"] == pytest.approx(at_n, rel=0.1)
    text = "\n".join(dm.equal_size_markdown(result, {"full": "Full", "other": "Other"}))
    assert "| Other | `80.0 ± 0.0` |" in text and "not a gate" in text
    assert dm.compare_archives_at_equal_size({"full": {}, "other": large}, "full") is None
    assert "not stored" in dm.equal_size_markdown(None, {})[0]


# ---------------------------------------------------------------------------
# Code and vectors stored with a run
# ---------------------------------------------------------------------------


def test_run_files_name_their_code_and_their_vectors(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.pt"
    artifact.write_bytes(b"x")
    record = code_record(tmp_path, artifact)
    assert set(record) == {"git_commit", "code_diff_sha256", "artifact_sha256"}
    clean = {"git_commit": "a" * 40, "code_diff_sha256": None, "artifact_sha256": "b" * 64}
    same = {"full": {1: {"code_record": clean}, 2: {"code_record": dict(clean)}}}
    assert code_line(group_by_code(same)) == "- **Code of the runs:** commit aaaaaaaa, artifact bbbbbbbb."
    mixed = {**same, "raw": {1: {"code_record": {**clean, "code_diff_sha256": "c"}}, 2: {}}}
    assert re.search(r"WARNING.*aaaaaaaa, artifact bbbbbbbb: 2 runs; .*uncommitted changes.*: 1 runs; not recorded: 1 runs", code_line(group_by_code(mixed)))

    run_file = tmp_path / "full_seed1.json"
    name = save_archive_vectors(run_file, {"z_white": _unit(3, 0), "texts": ["a", "b", "c"]})
    vectors = load_archive_vectors(tmp_path, {"full": {1: {"archive_vectors_file": name}, 2: {}}})
    assert list(vectors["full"]) == [1] and torch.equal(vectors["full"][1], _unit(3, 0))
    assert not run_file.exists() and not list(tmp_path.glob("*.tmp"))


def test_a_run_file_without_its_vectors_is_left_out_of_the_comparison(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    runs = {arm: {s: {"archive_vectors_file": f"{arm}_seed{s}_archive.pt"} for s in (1, 2)} for arm in ("full", "other")}
    for arm, by_seed in runs.items():
        for s in by_seed:
            if (arm, s) != ("full", 2):  # copied without its vectors
                save_archive_vectors(tmp_path / f"{arm}_seed{s}.json", {"z_white": _unit(12, s)})
    vectors = load_archive_vectors(tmp_path, runs)
    assert {arm: list(by_seed) for arm, by_seed in vectors.items()} == {"full": [1], "other": [1, 2]}
    assert "full_seed2_archive.pt is not in the runs folder" in capsys.readouterr().out
    comparison = dm.compare_archives_at_equal_size(vectors, "full", draws=2)
    assert comparison is not None and list(comparison["n_common"]) == ["1"]
    assert dm.compare_archives_at_equal_size(load_archive_vectors(tmp_path / "elsewhere", runs), "full") is None


# ---------------------------------------------------------------------------
# Phase 2: verdict and report
# ---------------------------------------------------------------------------


def _aggregate_phase2(regimes: Sequence[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> dict[str, Any]:
    """The synthetic runs of ``_phase2_summary``, with a low revisit rate, for some regimes and with further arguments."""
    p2 = _script("run_phase2_observer_ablation")
    aggregate = p2.aggregate_phase2_results

    def changed(runs: dict[str, Any], **arguments: Any) -> dict[str, Any]:
        kept = {r: runs[r] for r in regimes}
        for run in (run for by_seed in kept.values() for run in by_seed.values()):
            run["metrics"]["lag10_revisit_rate"] = 0.001
        return aggregate(kept, **{**arguments, "regimes": tuple(regimes), **kw})

    with monkeypatch.context() as patch:
        patch.setattr(p2, "aggregate_phase2_results", changed)
        return _phase2_summary(tmp_path)


def test_a_subset_of_the_baselines_cannot_confirm_the_hypothesis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p2 = _script("run_phase2_observer_ablation")
    verdict = _aggregate_phase2(["full_frozen_batchbald"], tmp_path, monkeypatch)["h1_verdict"]
    assert verdict["passed_gates"] == verdict["total_gates"] == 1  # every gate that could be evaluated passed
    assert verdict["status"] == "INCOMPLETE (1 OF 5 GATES EVALUATED)" and not verdict["all_gates_passed"]
    assert verdict["missing_gates"] == list(p2.H1_GATES[1:])
    complete = _phase2_summary(tmp_path)["h1_verdict"]
    assert set(complete["gates"]) == set(p2.H1_GATES) and complete["missing_gates"] == []


def test_the_report_of_phase_2_names_its_configuration_and_the_archive_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p2 = _script("run_phase2_observer_ablation")
    config = p2.PKG_ROOT / "configs" / "phase2_observer_ablation_corrected.yaml"
    archives = {r: {s: _unit(12 + 6 * i, s) for s in SEEDS} for i, r in enumerate(p2.REGIME_ORDER)}
    summary = _aggregate_phase2(p2.REGIME_ORDER, tmp_path, monkeypatch, config_path=config, archives=archives)
    assert summary["artifacts"]["config_yaml"] == "llm_efe_picbreeder/configs/phase2_observer_ablation_corrected.yaml"
    json.dumps(summary)
    p2.write_phase2_report(summary, tmp_path / "report.md")
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "- Config: `llm_efe_picbreeder/configs/phase2_observer_ablation_corrected.yaml`" in text
    assert "| Epistemic Regime | Archive Texts |" in text and "Code of the runs:** not recorded" in text
    section = text.split("## 1b. Archives at Equal Size")[1].split("## 2.")[0]
    assert "`12.0 ± 0.0`" in section and "`36.0 ± 0.0`" in section
    for table in re.findall(r"(?:^\|.*\n)+", text, flags=re.M):  # every row has as many cells as its header
        assert len({line.count("|") for line in table.splitlines() if "u_detail" not in line or "Regime" in line}) == 1


def test_optional_settings_of_phase_2_are_off_in_every_stored_configuration() -> None:
    source = (_script("run_phase2_observer_ablation").PKG_ROOT / "scripts" / "run_phase2_observer_ablation.py").read_text(encoding="utf-8")
    keys = {"teacher": ("tail_nll_block_rows", "encode_distinct_texts"), "observers": ("llm_judge_whole_history_items", "llm_judge_project_last_position")}
    for name in ("phase2_observer_ablation", "phase2_observer_ablation_l8", "phase2_observer_ablation_corrected"):
        cfg = _config(name)
        for section, names in keys.items():
            assert all(f'"{k}"' in source and k not in cfg[section] for k in names)


# ---------------------------------------------------------------------------
# Phase 3: gates and verdict
# ---------------------------------------------------------------------------


def _phase3_runs(arms: dict[str, dict[str, float]], metas: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[int, dict[str, Any]]]:
    """Synthetic runs with 1.0 for every metric that is not given; the same values on every seed."""
    p3 = _script("run_phase3_sae_eot_ablation")
    names = [m for m, _ in p3.PRIMARY_METRICS] + ["num_archive_elites", "mean_nodes", "mean_depth", "mean_words", "lemma_unique_pct", "archive_r_nat_zero_pct"]
    return {arm: {s: {"metrics": {**dict.fromkeys(names, 1.0), **values}, "extra_meta": (metas or {}).get(arm, {})} for s in SEEDS} for arm, values in arms.items()}


def _phase3_gates(arms: dict[str, dict[str, float]], *, common: bool) -> dict[str, Any]:
    p3 = _script("run_phase3_sae_eot_ablation")
    cfg = _config("phase3_sae_eot_ablation_corrected" if common else "phase3_sae_eot_ablation_native_archives")
    return p3.evaluate_h2_quantitative_gates(*p3.compute_5seed_summary(_phase3_runs(arms), SEEDS), cfg)


FULL, ONE_VIEW = "full_curated_sae_eot", "no_eot_single_view"
FP, NATIVE_FP = "fp_rate_v5_vs_v1_raw_pct", "native_fp_rate_v5_vs_v1_raw_pct"


def test_a_rate_of_zero_passes_the_false_positive_gate() -> None:
    gate = _phase3_gates({FULL: {FP: 0.0}, ONE_VIEW: {FP: 12.0}}, common=False)["gate3_multiview_fp_vs_no_eot"]
    assert gate["v5_reduction_ratio"] is None and gate["passed"] and gate["tested"]
    assert not _phase3_gates({FULL: {FP: 0.0}, ONE_VIEW: {FP: 0.0}}, common=False)["gate3_multiview_fp_vs_no_eot"]["passed"]
    assert not _phase3_gates({FULL: {FP: 5.0}, ONE_VIEW: {FP: 12.0}}, common=False)["gate3_multiview_fp_vs_no_eot"]["passed"]
    yields = _phase3_gates({FULL: {"valid_niches_v5": 9.0}, "pure_epistemic": {"valid_niches_v5": 0.0}}, common=False)["gate1_yield_vs_pure_epistemic"]
    assert yields["valid_niches_v5_ratio"] is None and yields["passed_valid_niches_3x"] and not yields["passed_strict_eval_yield"]


def test_the_common_archive_does_not_decide_the_false_positive_gate() -> None:
    arms = {FULL: {FP: 1.0}, ONE_VIEW: {FP: 9.0}}
    gates = _phase3_gates(arms, common=True)
    gate = gates["gate3_multiview_fp_vs_no_eot"]
    assert gate["tested"] is False and gate["passed"] is None and gate["v5_reduction_ratio"] == 9.0  # the rates alone would pass
    verdict = _script("run_phase3_sae_eot_ablation").build_h2_verdict_summary(gates, _elites())
    assert verdict["subgate_pass_summary"]["gate3_multiview_fp_cut_vs_no_eot_ge_2p5x"] is False and "gate3_multiview_fp" in verdict["not_tested_gates"]
    more = {"native_num_archive_elites": 5.0, "native_positive_yield_archive_v5_pct": 50.0, "native_fp_rate_ho3_vs_v1_raw_pct": 1.0}
    native = {FULL: {**arms[FULL], **more, NATIVE_FP: 4.0}, ONE_VIEW: {**arms[ONE_VIEW], **more, NATIVE_FP: 5.0}}
    gate = _phase3_gates(native, common=True)["gate3_multiview_fp_vs_no_eot"]
    assert gate["tested"] and not gate["passed"] and (gate["full_fp_v5_pct"], gate["no_eot_fp_v5_pct"]) == (4.0, 5.0)


def test_one_of_the_two_uncurated_scores_does_not_decide_its_gate() -> None:
    name, arms = "gate4_beats_naive_sae_traps", {FULL: {"valid_niches_v5": 9.0}, "naive_all_sae_lse": {"valid_niches_v5": 2.0}}
    one = _phase3_gates(arms, common=False)[name]
    assert one["tested"] is False and one["passed"] is None and one["detail"]["naive_all_sae_lse"]["passed"]
    assert _phase3_gates({**arms, "naive_zscore_sae": {}}, common=False)[name]["passed"] is True
    assert _phase3_gates({FULL: {}, "naive_all_sae_lse": {"valid_niches_v5": 2.0}}, common=False)[name] == {
        "tested": True, "passed": False, "detail": {"naive_all_sae_lse": {"full_valid_niches_v5": 1.0, "ctrl_valid_niches_v5": 2.0, "ratio": 0.5, "wins": "0/5", "passed": False}}}


def _elites() -> list[dict[str, Any]]:
    return [{"rank": i + 1, "concept_idx": i, "sae_feature_id": i, "top_trigger_tokens": [], "u_detail_v2": 0.8, "u_detail_v5": 0.8, "v5_pass": True,
             "delta_comp_v2": 0.4, "delta_comp_v5": 0.4, "nll": 3.0, "realized_text": f"Text {i}."} for i in range(16)]


def test_the_verdict_separates_failed_gates_from_gates_without_a_measurement() -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    passed: dict[str, Any] = {k: {"passed": True} for k in ("gate2_super_additive_vs_madlibs_null", "gate3_multiview_fp_vs_no_eot", "gate4_beats_naive_sae_traps",
                                                            "gate5_beats_fixed_single_concept", "gate6_beats_no_bald_pragmatic")}
    passed["gate1_yield_vs_pure_epistemic"] = {"passed_strict_eval_yield": True}
    records = [{"seed": 42, "realized_text": e["realized_text"], "verdict": "PASS"} for e in _elites()]

    def verdict(gates: dict[str, Any], audit: list[dict[str, Any]] | None = None) -> str:
        out = p3.build_h2_verdict_summary(gates, _elites(), blind_audit_records=audit)
        assert out["overall_go"] is (out["overall_h2_verdict"] == "GO")
        return out["overall_h2_verdict"]

    assert verdict(passed, records) == "GO"
    assert verdict(passed) == "PENDING_BLIND_INSPECTION (quantitative gates: 6/6)"
    assert verdict({**passed, "gate2_super_additive_vs_madlibs_null": {"passed": False}}) == (
        "NO-GO (FAILED: gate2_delta_comp_vs_null; NOT TESTED: gate7_blind_audit_unaudited)")
    assert verdict({**passed, "gate2_super_additive_vs_madlibs_null": {"passed": False}}, records) == "NO-GO (FAILED: gate2_delta_comp_vs_null)"
    failing = [{**r, "verdict": "FAIL"} for r in records]
    assert verdict(passed, failing) == "NO-GO (FAILED: gate7_blind_audit)"
    two_arms = _phase3_gates({FULL: {FP: 1.0}, ONE_VIEW: {FP: 9.0}}, common=False)
    assert verdict(two_arms) == ("INCOMPLETE (NOT TESTED: gate1_eval_yield, gate2_delta_comp_vs_null, gate4_naive_sae_traps, gate5_fixed_single_concept, "
                                 "gate6_no_bald_pragmatic, gate7_blind_audit_unaudited)")


# ---------------------------------------------------------------------------
# Phase 3: what a run records
# ---------------------------------------------------------------------------


class _CountingAuditor(_RecordingAuditor):
    """Gives the number of texts as their false-positive rate."""

    def read_archive(self, texts: Sequence[str], seed: int) -> dict[str, float]:
        return {**super().read_archive(texts, seed), "fp_rate_v5_vs_v1_raw_pct": float(len(texts))}


def test_a_run_on_the_common_archive_also_reads_the_archive_that_the_arm_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[_phase3_run.__module__], "_RecordingAuditor", _CountingAuditor)
    run = _phase3_run("pure_epistemic", _phase3_cfg(True))
    assert run["metrics"][NATIVE_FP] == 4.0 < len(run["texts"])  # the novelty pool holds four texts
    assert NATIVE_FP not in _phase3_run("pure_epistemic", _phase3_cfg(False))["metrics"]
    assert set(run["metrics"]) >= {m for m, _ in _script("run_phase3_sae_eot_ablation").NATIVE_METRICS}


def test_the_null_records_its_distinct_texts_and_a_reading_at_those_of_the_search() -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    full = {"archive_dag_specs": [{"num_nodes": 11, "max_depth": 4, "num_words": 18}], "traj_sample_count": 3,
            "extra_meta": {"total_evals": 60, "distinct_texts_evaluated": 12}, "metrics": {"mean_nodes": 10.0, "mean_depth": 3.5, "mean_words": 16.0}}

    def null(common: bool) -> dict[str, Any]:
        return p3.run_random_madlibs_null_seed(seed=42, full_checkpoint=full, cfg_yaml=_phase3_cfg(common), screened_lex=LEXICON, realizer=REALIZER,
                                               auditor=_RecordingAuditor(), shared_cache=_TextCache())

    run = null(True)
    meta = run["extra_meta"]
    assert 12 < meta["distinct_texts_evaluated"] <= meta["total_evals"] == 60
    assert meta["at_distinct_texts_of_full"]["distinct_texts"] == 12 and 0 < meta["at_distinct_texts_of_full"]["valid_niches_v5"] < len(run["texts"])
    assert null(False)["extra_meta"]["at_distinct_texts_of_full"] is None


def _auditor(p3: Any) -> Any:
    """The auditor of phase 3 with constant scores in place of the teacher."""
    auditor = object.__new__(p3.UniformPhase3Auditor)
    auditor.words_from_text, auditor.realizer, auditor.whitening = True, REALIZER, WHITENING
    auditor.bank = SimpleNamespace(pos_sae_indices=torch.tensor([7]), pos_top_tokens=[["x"]])
    auditor.concept_labels, auditor.delta_comp_threshold = ("c000_x",), 0.15
    auditor.revisit_lag, auditor.revisit_cos_threshold, auditor.semantic_cos_threshold = 10, 0.95, 0.8
    auditor._leaf_cache_v2, auditor._leaf_cache_v5, auditor._leaf_cache_det5 = {}, {}, {}

    def cache(missing: Sequence[str]) -> None:
        for store in (auditor._leaf_cache_v2, auditor._leaf_cache_v5, auditor._leaf_cache_det5):
            store.update({w: torch.zeros(1) for w in missing})

    def score(texts: Sequence[str], **_: Any) -> dict[str, torch.Tensor]:
        ones = {k: torch.ones(len(texts)) for k in ("s_pos_best_v2", "s_pos_best_v5", "u_detail_v1_raw", "u_detail_v1", "u_detail_v2", "u_detail_ho3", "u_detail_v5",
                                                    "u_eot_sd_v2", "nll", "dark_matter")}
        ones["u_detail_v5"][0] = -1.0  # the first text passes behind the first wrapper only
        return {**ones, "best_concept_idx": torch.zeros(len(texts), dtype=torch.long), "r_nat": torch.zeros(len(texts)), "z_white": _unit(len(texts), 0, 6)}

    auditor._ensure_leaves_cached, auditor.score_texts_full_audit = cache, score
    return auditor


def test_the_audit_counts_repeated_lemmas_words_and_active_nodes() -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    tracker = p3.ConceptInnovationTracker()
    rng = random.Random(0)
    dags = [p3.create_initial_dag(LEXICON, tracker, rng) for _ in range(2)]
    texts = ["A magnet stabilizes a magnet.", "A porous magnet stabilizes a current."]
    auditor = _auditor(p3)
    run = auditor.audit_regime_run(regime=FULL, seed=1, archive_dags=dags, archive_texts=texts, archive_gens=[0, 3], winner_history_z=[])
    m = run["metrics"]
    assert m["lemma_unique_pct"] == 50.0
    assert {e["realized_text"]: e["lemma_unique"] for e in run["top_elites"]} == {texts[0]: False, texts[1]: True}
    assert (m["mean_content_words"], m["delta_comp_mean_words"]) == (3.0, 3.0)
    assert m["mean_active_nodes"] == sum(len(d.active_node_ids()) for d in dags) / 2
    assert run["archive_vectors"]["z_white"].shape == (2, 6) and run["archive_vectors"]["generation"].tolist() == [0, 3]
    assert run["archive_vectors"]["texts"] == texts
    reading = auditor.read_archive(texts, 1)
    assert reading["fp_rate_v5_vs_v1_raw_pct"] == m[FP] == 50.0 and reading["valid_niches_v5"] == m["valid_niches_v5"] == 1
    assert reading["positive_yield_archive_v5_pct"] == m["positive_yield_archive_v5_pct"] and reading["fp_rate_ho3_vs_v1_raw_pct"] == 0.0


# ---------------------------------------------------------------------------
# Phase 3: reference moments
# ---------------------------------------------------------------------------


def _moments(path: Path, teacher: dict[str, Any], calls: list[int], monkeypatch: pytest.MonkeyPatch) -> Any:
    p3 = _script("run_phase3_sae_eot_ablation")
    monkeypatch.setattr(p3, "load_reference_corpus", lambda **_: ([f"text {i}" for i in range(4)], "test"))

    def encode_batch(texts: Sequence[str], **_: Any) -> SimpleNamespace:
        calls.append(len(texts))
        return SimpleNamespace(sae_pooled=torch.arange(len(texts) * 3.0).reshape(-1, 3))

    encoder = SimpleNamespace(hook_layer=1, hook_site="resid_post", sae=SimpleNamespace(d_sae=3), encode_batch=encode_batch)
    return p3.load_or_fit_naive_zscore_scorer(encoder, path, teacher=teacher, n_ref=4, n_val=0)


def test_the_moments_of_another_teacher_are_not_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    teacher = {"model_id": "model-a", "sae_repo_id": "sae-a", "width": "16k", "l0": "medium"}
    path, calls = tmp_path / "moments.pt", []
    _moments(path, teacher, calls, monkeypatch)
    _moments(path, teacher, calls, monkeypatch)
    assert calls == [4]
    _moments(path, {**teacher, "model_id": "model-b"}, calls, monkeypatch)
    _moments(path, {**teacher, "l0": "small"}, calls, monkeypatch)
    assert calls == [4, 4, 4] and "does not name" not in capsys.readouterr().out
    # The caches of the stored runs hold an empty name and none of the SAE; they are read and not overwritten.
    saved = torch.load(path, weights_only=False)
    saved["cache_config"] = {k: v for k, v in saved["cache_config"].items() if k not in ("sae_repo_id", "width", "l0")} | {"model_id": ""}
    torch.save(saved, path)
    before = path.read_bytes()
    _moments(path, teacher, calls, monkeypatch)
    assert calls == [4, 4, 4] and path.read_bytes() == before and "does not name the teacher" in capsys.readouterr().out


def test_a_missing_reference_corpus_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: [{"text": "A short line."}]))
    with pytest.raises(RuntimeError, match="0 passages"):
        p3.load_reference_corpus(n_ref=2, n_val=1)


# ---------------------------------------------------------------------------
# Phase 3: report
# ---------------------------------------------------------------------------


def _phase3_report(arms: dict[str, dict[str, float]], metas: dict[str, dict[str, Any]] | None = None, **summary: Any) -> str:
    p3 = _script("run_phase3_sae_eot_ablation")
    common = summary.get("audited_archive") == "common"
    runs = _phase3_runs(arms, metas)
    regime_summaries, paired = p3.compute_5seed_summary(runs, SEEDS)
    gates = p3.evaluate_h2_quantitative_gates(regime_summaries, paired, _config("phase3_sae_eot_ablation_corrected" if common else "phase3_sae_eot_ablation"))
    return p3.render_phase3_markdown_report({
        "timestamp_utc": "t", "seeds": list(SEEDS), "outer_gens": 150, "outer_pop": 48, "outer_parents": 12, "cumulative_run_wall_time_sec": 1.0,
        "whitening_and_concepts_pt": "w.pt",
        "teacher_meta": {"model_id": "m", "hook_layer": 17, "hook_site": "resid_post", "apply_b_dec_to_input": False, "num_pos_concepts": 256, "num_neg_controls": 12,
                         "whitening_d_out": 128},
        "lexicon_screening": {"total_original": 2, "total_retained": 1, "total_removed": 1, "removed_reason_counts": {"exact": 1, "stem": 0, "prefix": 0},
                              "verify_disjoint": True},
        "regimes_executed": list(arms), "regime_summaries": regime_summaries, "paired_vs_full": paired, "h2_quantitative_gates": gates,
        "h2_verdict": p3.build_h2_verdict_summary(gates, _elites()), "output_files": {"figure_png": "f.png"}, "text_counts": p3.count_texts(runs),
        "code_of_runs": group_by_code(runs), **summary})


def _row(text: str, start: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(start))


def test_the_report_of_two_arms_marks_the_other_gates_as_not_tested() -> None:
    text = _phase3_report({FULL: {FP: 0.0, "num_archive_elites": 104.0}, ONE_VIEW: {FP: 5.0}}, audited_archive="native")
    gate3 = _row(text, "| **3. ")
    assert "`inf`" in gate3 and gate3.endswith("**PASS** |")
    assert all(_row(text, f"| **{k}. ").endswith("**NOT TESTED** |") for k in ("1a", "1b", "2", "4", "5", "6"))
    assert "across 2 evolved regimes = `72,000` evolved evals" in text
    assert "| Regime | Archived Texts |" in text and "| `104.0 ± 0.0` " in text
    assert "each arm is audited on what it kept itself" not in text  # both arms keep niches of the same kind
    assert "INCOMPLETE (NOT TESTED: gate1" in text and "UNAUDITED (FAIL)" not in text


def test_the_report_says_which_archives_are_compared() -> None:
    arms = {FULL: {FP: 1.0}, ONE_VIEW: {FP: 9.0}, "pure_epistemic": {}, "random_madlibs_null": {"mean_content_words": 24.6}}
    metas = {FULL: {"total_evals": 7200, "distinct_texts_evaluated": 5193}, "random_madlibs_null": {"total_evals": 7200, "distinct_texts_evaluated": 7200}}
    native = _phase3_report(arms, metas, audited_archive="native")
    assert "Pure Epistemic (BALD Only): its novelty pool" in native and "one random text per archived text" in native
    common = _phase3_report(arms, metas, audited_archive="common", null_at_distinct_texts_of_full={"distinct_texts": [5301], "valid_niches_v5": [37]})
    gate3 = _row(common, "| **3. ")
    assert gate3.endswith("**NOT TESTED** |") and "on the common archive" in gate3
    assert "| Random Mad-Libs Null | `7,200.0` | `7,200.0` | `1.0` | n/a | `1.0` | `24.6` | n/a |" in common
    assert "| `5,193.0` |" in common.replace("| Full (Curated SAE + EoT + BALD) | `7,200.0` ", "") and "the null has `[37]` valid niches" in common


def test_the_report_shows_the_yield_of_the_archive_that_each_arm_kept() -> None:
    names = [m for m, _ in _script("run_phase3_sae_eot_ablation").NATIVE_METRICS]
    kept = {arm: {"positive_yield_archive_v5_pct": common, **dict.fromkeys(names, 1.0), "native_positive_yield_archive_v5_pct": own}
            for arm, common, own in ((FULL, 98.0, 98.0), ("pure_epistemic", 89.0, 49.0))}
    text = _phase3_report(kept, audited_archive="common")
    row = _row(text, "| **1b. ")
    assert "Arch `98.0 ± 0.0%` vs `89.0 ± 0.0%` (**`1.10x`**" in row
    assert "Arch as kept by the arms themselves `98.0 ± 0.0%` vs `49.0 ± 0.0%` (`2.00x`, `5/5`, descriptive)" in row
    assert "bounds the ratio of the archive yields in row 1b" in text and row.count("|") == 5
    without = {arm: {"positive_yield_archive_v5_pct": values["positive_yield_archive_v5_pct"]} for arm, values in kept.items()}
    assert "as kept by the arms" not in _phase3_report(without, audited_archive="common")


def test_the_report_does_not_call_the_height_of_the_z_scores_a_confirmation() -> None:
    trap = {"peak_mean": 1148.0, "peak_min": 698.0, "peak_max": 1338.0, "curated_overlap_mean_pct": 0.0, "top1_dominance_mean_pct": 70.0, "top1_sae_ids": [12397]}
    text = _phase3_report({FULL: {}, "naive_zscore_sae": {}}, naive_sae_trap_summary={"naive_zscore_sae": trap}, naive_zscore_n_ref=1024)
    assert "Live Empirical Verification" not in text and "What the Two Uncurated Scores Select" in text
    assert "one of the `1024` reference passages scores `32.0`" in text
    # The stated bound is the score of a feature that fires once, computed by the scorer itself.
    p3 = _script("run_phase3_sae_eot_ablation")
    ref = torch.zeros((1024, 1))
    ref[0] = 11.4
    assert float(p3.NaiveZScoreSaeScorer().fit(ref).z_scores(ref[:1])) == pytest.approx(math.sqrt(1023))


# ---------------------------------------------------------------------------
# Both scripts from the command line, with stand-ins for the runs
# ---------------------------------------------------------------------------

CODE = {"git_commit": "a" * 40, "code_diff_sha256": None, "artifact_sha256": "b" * 64}


def _quiet(module: Any, monkeypatch: pytest.MonkeyPatch, arguments: list[str]) -> None:
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(module, "code_record", lambda root, artifact: dict(CODE))
    monkeypatch.setattr("sys.argv", ["script", *arguments])


def test_phase_3_stores_the_code_and_the_vectors_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    p3 = _script("run_phase3_sae_eot_ablation")
    bank = SimpleNamespace(pos_top_tokens=[["river"]], pos_sae_indices=torch.tensor([7]), pos_diffmean_probes=None)
    meta = {"model_id": "m", "hook_layer": 17, "hook_site": "resid_post", "apply_b_dec_to_input": False, "num_pos_concepts": 1, "num_neg_controls": 1, "whitening_d_out": 6}
    calls: list[tuple[str, int]] = []

    def run(*, regime: str, seed: int, **_: Any) -> tuple[dict[str, Any], list[Any], list[str]]:
        calls.append((regime, seed))
        n = 12 if regime == FULL else 20
        record = _phase3_runs({regime: {FP: 1.0 if regime == FULL else 5.0, "valid_niches_v5": n, "num_archive_elites": n}})[regime][42]
        return {**record, "top_elites": [], "total_wall_time_s": 1.0, "archive_vectors": {"z_white": _unit(n, seed, 6)}}, [], []

    for name, value in {
        "load_phase0_whitening_and_bank": lambda path: (WHITENING, bank, meta), "load_gemma_scope2_sae": lambda **_: SimpleNamespace(apply_b_dec_to_input=False),
        "LLMTeacherSAEEncoder": SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace()), "MultiWrapperDiscreteEoT": lambda *a, **k: None,
        "SharedCuratedTeacherCache": lambda *a, **k: None, "UniformPhase3Auditor": lambda *a, **k: None, "run_single_evolved_regime_seed": run,
        "check_zero_leaks": lambda paths: {"passed": True, "scanned_files": 0, "leak_count": 0, "hits": []},
    }.items():
        monkeypatch.setattr(p3, name, value)
    config = p3.PKG_ROOT / "configs" / "phase3_sae_eot_ablation_native_archives.yaml"
    _quiet(p3, monkeypatch, ["--config", str(config), "--out-dir", str(tmp_path), "--seeds", "42", "137", "--resume"])
    p3.main()
    assert len(calls) == 4
    run_file = json.loads((tmp_path / "runs" / f"{FULL}_seed42.json").read_text(encoding="utf-8"))
    assert run_file["code_record"] == CODE and run_file["archive_vectors_file"] == f"{FULL}_seed42_archive.pt" and "archive_vectors" not in run_file
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["archives_at_equal_size"]["n_common"] == {"42": 12, "137": 12}
    assert summary["code_of_runs"] == [{"code_record": CODE, "runs": [f"{r}_seed{s}" for r in (FULL, ONE_VIEW) for s in (42, 137)]}]
    assert summary["h2_quantitative_gates"]["gate3_multiview_fp_vs_no_eot"]["passed"]

    # A run file of other code is still resumed, and named in the report.
    (tmp_path / "runs" / f"{FULL}_seed42.json").write_text(json.dumps({**run_file, "code_record": {**CODE, "git_commit": "c" * 40}}), encoding="utf-8")
    capsys.readouterr()
    p3.main()
    assert len(calls) == 4 and "WARNING: the runs were made by different code" in capsys.readouterr().out
    assert "WARNING" in (tmp_path / "PHASE3_SAE_EOT_REPORT.md").read_text(encoding="utf-8")


def test_phase_2_stores_the_code_and_the_vectors_and_names_its_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p2 = _script("run_phase2_observer_ablation")
    bank = SimpleNamespace(pos_top_tokens=[["river"]])
    synthetic: dict[str, Any] = {}
    artifact: dict[str, Any] = {}
    with monkeypatch.context() as patch:
        patch.setattr(p2, "aggregate_phase2_results", lambda runs, **kw: synthetic.update(runs) or artifact.update(kw["artifact_meta"]))
        _phase2_summary(tmp_path)

    def run(*, regime: str, seed: int, cfg: dict[str, Any], **_: Any) -> dict[str, Any]:
        n = 10 + 5 * p2.REGIME_ORDER.index(regime)
        return {**synthetic[regime][seed], "status": "completed", "regime": regime, "seed": seed, "outer_gens": 5, "outer_pop": cfg["evolution"]["outer_pop"],
                "archive_vectors": {"z_white": _unit(n, seed)}}

    settings = _config("phase2_observer_ablation_judge_whole_prompt")
    settings["experiment"]["output_dir"] = tmp_path.as_posix()
    settings["diagnostics"]["bootstrap_resamples"] = 10
    config = tmp_path / "judge.yaml"
    config.write_text(json.dumps(settings), encoding="utf-8")
    for name, value in {
        "load_frozen_whitening_and_bank": lambda path: (WHITENING, bank, artifact), "build_teacher_stack": lambda *a: (SimpleNamespace(dtype="x"), None, None),
        "run_single_regime_seed": run, "generate_phase2_figure": lambda *a: None, "_assert_zero_path_leaks": lambda out: {},
    }.items():
        monkeypatch.setattr(p2, name, value)
    _quiet(p2, monkeypatch, ["--config", str(config), "--gens", "5"])
    p2.main()
    run_file = json.loads((tmp_path / "runs" / "llm_as_judge_seed42.json").read_text(encoding="utf-8"))
    assert run_file["code_record"] == CODE and (tmp_path / "runs" / run_file["archive_vectors_file"]).exists() and "archive_vectors" not in run_file
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["artifacts"]["config_yaml"] == "judge.yaml" and set(summary["archives_at_equal_size"]["n_common"].values()) == {10}
    assert summary["h1_verdict"]["missing_gates"] == list(p2.H1_GATES[1:4])  # the baselines of these gates were not run


def test_the_judge_receives_its_settings_from_the_configuration() -> None:
    p2 = _script("run_phase2_observer_ablation")
    tiny = _tiny_judge()
    teacher = SimpleNamespace(model=tiny.model, tokenizer=tiny.tokenizer, device=torch.device("cpu"))

    def judge(name: str, **changes: Any) -> LlmAsJudgeObserver:
        return p2.build_observer_for_regime("llm_as_judge", whitening=WHITENING, encoder=teacher, obs_cfg={**_config(name)["observers"], **changes}, seed=1)

    stored = judge("phase2_observer_ablation_corrected")
    assert (stored.whole_history_items, stored.project_last_position, stored.max_history_tokens) == (False, False, 384)
    assert judge("phase2_observer_ablation_judge_whole_prompt").whole_history_items is True
    assert judge("phase2_observer_ablation_corrected", llm_judge_project_last_position=True).project_last_position is True

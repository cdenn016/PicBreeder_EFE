"""Tests of the transfer audit against held-out null texts and of the reports of phases 3b and 5b. No model is loaded."""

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
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "scripts"))

import run_phase3b_deepity_cure as p3b  # noqa: E402
import run_phase5b_tier2_and_horizon as p5b  # noqa: E402
from llm_efe_picbreeder.diagnostics.compositional_ufr import CrossFamilyTransferAuditor, split_null_reference_texts  # noqa: E402

torch.set_num_threads(1)
CASC, FLAT, TIGHT, LOOSE = "llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_tight_nll", "madlibs_loose_ref"
SEEDS = (0, 1)


# --- Null texts of the transfer audit ---------------------------------------------------------------


def _noise(texts: Sequence[str]) -> torch.Tensor:
    """One Gaussian vector per text; no text carries a concept."""
    return torch.stack([torch.randn(48, generator=torch.Generator().manual_seed(sum(ord(c) * 131**i for i, c in enumerate(t)) % 2**31)) for t in texts])


def _auditor(heldout: float = 0.5) -> tuple[CrossFamilyTransferAuditor, list[tuple[str, str]], list[str]]:
    null = [f"null {i}" for i in range(80)]
    auditor = CrossFamilyTransferAuditor("noise", encode_residuals_fn=_noise)
    auditor.fit_probes({f"c{k}": [f"concept {k} {i}" for i in range(4)] for k in range(12)}, null, heldout_null_fraction=heldout)
    return auditor, [(f"c{i % 12}", f"text {i}") for i in range(240)], null


def test_texts_without_a_concept_score_zero_against_the_heldout_null_only() -> None:
    auditor, texts, _ = _auditor()
    report = auditor.audit_elites(texts)
    fit, held = report.zscore_by_null["fit"], report.zscore_by_null["heldout"]
    assert fit["mean_target_zscore"] > 0.15 and fit["p_value_one_sided_gt0"] < 0.01
    assert abs(held["mean_target_zscore"]) < 0.12 and held["concepts"]["p_value_one_sided_gt0"] > 0.05
    assert held["disjoint_from_fit"] and held["num_null_texts"] == 40
    assert held["mean_offset_in_fit_units"] == pytest.approx(fit["mean_target_zscore"], abs=0.12)
    assert held["concepts"]["n"] == 12 and abs(held["concepts_minus_other_texts"]["mean"]) < 0.2


def test_the_main_fields_keep_the_stored_protocol_unless_the_heldout_null_is_chosen() -> None:
    auditor, texts, null = _auditor()
    stored, chosen = auditor.audit_elites(texts), auditor.audit_elites(texts, zscore_null="heldout")
    bank, unit = auditor.probe_bank, torch.nn.functional.normalize(auditor._encode_texts([t for _, t in texts]), dim=-1)
    by_hand = [float((unit[i] @ bank.directions[k] - bank.null_means[k]) / bank.null_stds[k]) for i, k in enumerate(int(c[1:]) for c, _ in texts)]
    assert stored.zscore_null == "fit" and stored.mean_target_zscore == pytest.approx(sum(by_hand) / len(by_hand), abs=1e-5)
    assert [r["target_zscore"] for r in stored.per_elite_results] == pytest.approx(by_hand, abs=1e-4)
    assert chosen.mean_target_zscore == stored.zscore_by_null["heldout"]["mean_target_zscore"]
    assert chosen.mean_auroc == stored.mean_auroc and chosen.zscore_by_null == stored.zscore_by_null
    held = auditor.zscores_by_null(split_null_reference_texts(null)[1])["heldout"]
    assert torch.allclose(held.mean(dim=0), torch.zeros(12), atol=1e-5) and torch.allclose(held.std(dim=0), torch.ones(12), atol=1e-4)
    with pytest.raises(ValueError, match="fit"):
        auditor.audit_elites(texts, zscore_null="other")
    in_sample, texts, _ = _auditor(heldout=0.0)
    with pytest.raises(ValueError, match="held out"):
        in_sample.audit_elites(texts, zscore_null="heldout")


def test_the_excess_over_other_texts_ignores_what_all_texts_of_an_arm_share() -> None:
    def encode(texts: Sequence[str]) -> torch.Tensor:
        z = _noise(texts)
        for i, t in enumerate(texts):
            z[i, 0] += 12.0 * t.startswith(("text", "concept"))  # the style of the arm lies in every probe direction
        return z

    auditor = CrossFamilyTransferAuditor("style", encode_residuals_fn=encode)
    auditor.fit_probes({f"c{k}": [f"concept {k} {i}" for i in range(4)] for k in range(8)}, [f"null {i}" for i in range(80)])
    held = auditor.audit_elites([(f"c{i % 8}", f"text {i}") for i in range(80)]).zscore_by_null["heldout"]
    assert held["concepts"]["ci95_lo"] > 1.0
    assert held["concepts_minus_other_texts"]["ci95_lo"] < 0.0 < held["concepts_minus_other_texts"]["ci95_hi"]


def test_phase_5b_passes_the_choice_of_the_null_on(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = SimpleNamespace(pad_token_id=0, eos_token="", eval=lambda: None)
    for name in ("AutoTokenizer", "AutoModelForCausalLM"):
        monkeypatch.setattr(p5b, name, SimpleNamespace(from_pretrained=lambda *a, **k: stub))
    monkeypatch.setattr(p5b, "_encode_generic_hf_residuals", lambda model, tok, texts, **_: _noise(texts))
    args = ({"c0": ["a", "b", "c"], "c1": ["d", "e", "f"]}, {"arm": [("c0", "one"), ("c1", "two"), ("c1", "three")]}, [f"null {i}" for i in range(60)],
            [{"name": "stub", "model_id": "stub", "hook_layer": 0}])
    stored = p5b.evaluate_cross_family_models(*args)["models"]["stub"]["arms"]["arm"]
    chosen = p5b.evaluate_cross_family_models(*args, zscore_null="heldout")["models"]["stub"]["arms"]["arm"]
    assert stored["zscore_null"] == "fit" and chosen["zscore_null"] == "heldout" and stored["mean_auroc"] == chosen["mean_auroc"]
    assert chosen["mean_target_zscore"] == round(stored["zscore_by_null"]["heldout"]["mean_target_zscore"], 4) != stored["mean_target_zscore"]


def test_phase_3b_reserves_null_passages_outside_the_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    rng = random.Random(0)
    rows = [{"text": "".join(rng.choice("abcdefghijklmnop ") for _ in range(120)) + "end"} for _ in range(400)]
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: rows)
    ref, val, source = p3b.load_reference_corpus(n_ref=100, n_val=40)
    null = p3b.reserve_null_passages(60, [*ref, *val], source)
    assert len(set(null)) == 60 and not set(null) & {*ref, *val}
    with pytest.raises(RuntimeError, match="passages, but 1140 are needed"):
        p3b.reserve_null_passages(1000, [*ref, *val], source)


# --- Token swaps ------------------------------------------------------------------------------------


class _Tokenizer:
    """Words of a small vocabulary, handed out in a given order."""

    bos_token_id = eos_token_id = pad_token_id = unk_token_id = None

    def __init__(self, order_seed: int) -> None:
        self.words = [f"\u2581{a}{b}{c}{d}" for a in "abcd" for b in "efgh" for c in "ijkl" for d in "mnop"]
        self.items = list(enumerate(self.words))
        random.Random(order_seed).shuffle(self.items)

    def get_vocab(self) -> dict[str, int]:
        return {w: i for i, w in self.items}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [sum(map(ord, w)) % len(self.words) for w in text.split()]

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self.words[i][1:] for i in ids)


def _swap_audit(order_seed: int, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> dict[str, Any]:
    encoder = SimpleNamespace(tokenizer=_Tokenizer(order_seed), model=SimpleNamespace(config=SimpleNamespace(vocab_size=256)),
                              encode_batch=lambda texts, **_: texts, compute_tail_nll=lambda texts: torch.tensor([float(len(t)) for t in texts]))
    monkeypatch.setattr(p3b, "make_concept_labels", lambda bank: tuple(f"c{i}" for i in range(8)))
    monkeypatch.setattr(p3b, "edit_activations", lambda enc, bank, white, texts, *, tau: torch.sigmoid(_noise(texts)[:, :8]))
    runs = {CASC: {0: {"top_elites": [{"concept_idx": i, "realized_text": f"elite {i}"} for i in range(6)]}}}
    cfg = {"continual_edit_num_edits": 2, "continual_edit_gcg_steps": 3, "continual_edit_gcg_candidates": 4}
    return p3b.run_continual_edit_audit(encoder, None, None, None, runs, ["held out"], [0], cfg, tau=1.0, methods=("gcg_discrete_swap",), **kwargs)


def test_token_swaps_do_not_depend_on_the_order_of_the_vocabulary(monkeypatch: pytest.MonkeyPatch) -> None:
    assert p3b.token_swap_pool(_Tokenizer(1), size=20) == p3b.token_swap_pool(_Tokenizer(2), size=20)
    assert p3b.token_swap_pool(_Tokenizer(1), size=20, shuffle_seed=3) != p3b.token_swap_pool(_Tokenizer(1), size=20)
    a, b = _swap_audit(1, monkeypatch), _swap_audit(2, monkeypatch)
    other = _swap_audit(1, monkeypatch, swap_pool_seed=7)
    texts = [[s["extra"]["edited_text"] for s in r["per_seed"]["0"]["gcg_discrete_swap"]["steps"]] for r in (a, b, other)]
    assert texts[0] == texts[1] != texts[2] and a["token_swap_pool"] == b["token_swap_pool"] != other["token_swap_pool"]
    assert list(a["summary_5seed"]) == ["gcg_discrete_swap"] and a["paired_vs_track2"] == {}
    step = a["per_seed"]["0"]["gcg_discrete_swap"]["steps"][0]
    assert step["extra"]["target_score_after"] - step["extra"]["target_score_before"] == pytest.approx(step["delta_target"], abs=1e-6)


def test_methods_that_rewrite_texts_need_the_mutator() -> None:
    with pytest.raises(ValueError, match="mutator"):
        p3b.run_continual_edit_audit(SimpleNamespace(), None, None, None, {}, [], [], {}, tau=1.0)
    with pytest.raises(ValueError, match="unknown"):
        p3b.run_continual_edit_audit(SimpleNamespace(), None, None, None, {}, [], [], {}, tau=1.0, methods=("gradient",))


class _Mutator:
    """Marks every new text with its parent and counts the texts that were asked for."""

    def __init__(self) -> None:
        self.parents: list[str] = []

    def apply_batch_mutations(self, reqs: Sequence[Any], tracker: Any, rng: random.Random, *, generation: int = 1) -> list[Any]:
        self.parents += [parent.text for _, parent, _ in reqs]
        return [p3b.PropositionGenome(genome_id=tracker.next_genome_id(), text=f"{parent.text}|{rng.random():.6f}") for _, parent, _ in reqs]


def _rewrite_audit(monkeypatch: pytest.MonkeyPatch, method: str, **keys: Any) -> tuple[list[dict[str, Any]], _Mutator]:
    encoder = SimpleNamespace(tokenizer=_Tokenizer(1), encode_batch=lambda texts, **_: texts,
                              compute_tail_nll=lambda texts: torch.tensor([float(len(t)) for t in texts]))
    monkeypatch.setattr(p3b, "make_concept_labels", lambda bank: tuple(f"c{i}" for i in range(8)))
    monkeypatch.setattr(p3b, "edit_activations", lambda enc, bank, white, texts, *, tau: torch.sigmoid(_noise(texts)[:, :8]))
    runs = {CASC: {3: {"top_elites": [{"concept_idx": i, "realized_text": f"elite {i}"} for i in range(6)]}}}
    mutator = _Mutator()
    out = p3b.run_continual_edit_audit(encoder, None, None, mutator, runs, ["held out"], [3], {"continual_edit_num_edits": 3, **keys},
                                       tau=1.0, methods=(method,))
    return out["per_seed"]["3"][method]["steps"], mutator


def test_both_methods_can_start_every_edit_from_the_same_sentence_with_equal_tries(monkeypatch: pytest.MonkeyPatch) -> None:
    neutral = [p3b.DEFAULT_NEUTRAL_SEEDS[(3 + i) % len(p3b.DEFAULT_NEUTRAL_SEEDS)] for i in range(3)]
    library, lib = _rewrite_audit(monkeypatch, "track2_concept_dag", continual_edit_cold_start=True, continual_edit_track2_candidates=36)
    restarted, direct = _rewrite_audit(monkeypatch, "direct_objective_evolution", continual_edit_direct_restart=True)
    stored, _ = _rewrite_audit(monkeypatch, "direct_objective_evolution")
    assert len(lib.parents) == len(direct.parents) == 3 * 35
    for steps in (library, restarted):
        assert [s["step"] for s in steps] == [0, 1, 2]
        assert [s["extra"]["edited_text"].split("|")[0] for s in steps] == neutral
        assert all(s["prev_edited_forgetting_mean"] == 0.0 for s in steps)
    before = [[s["extra"]["target_score_before"] for s in steps] for steps in (library, restarted)]
    assert before[0] == pytest.approx(before[1])
    assert {s["extra"]["edited_text"].split("|")[0] for s in stored} == {neutral[0]}  # one text through all edits


# --- Reports ----------------------------------------------------------------------------------------


def _run(seed: int, *, archived: int, nll: float, top8: float = 0.8, kept: Sequence[bool] = (), **metrics: float) -> dict[str, Any]:
    """Run file with ``kept`` bursts; a burst that is not kept raised nothing and its source still heads the niche."""
    records = [{"burst_id": i, "u_detail_eot_gain": 0.1 * k, "source_genome_id": i} for i, k in enumerate(kept)]
    per_burst = [{"burst_id": i, "final_top1_genome_id": i, "retained": k} for i, k in enumerate(kept)]
    return {
        "metrics": {"num_archive_elites_raw": archived, "used_archive_elites": archived > 0, "mean_nll": nll, "rbf_gram_erank": 5.0 + seed,
                    "top8_u_detail_v5_tight42": top8, "total_evals": 1200, "total_view_forward_passes": 2400, "num_bursts": len(kept),
                    "burst_top1_retention": sum(kept) / len(kept) if kept else 0.0, "outer_cascades_all_time": 3 * bool(kept), **metrics},
        "burst_records": records, "cascade_summary": {"burst_top1_retention": {"per_burst": per_burst}}, "top_elites": [],
    }


def _runs() -> dict[str, dict[int, dict[str, Any]]]:
    runs = {
        CASC: {s: _run(s, archived=40, nll=3.3, top8=0.70, kept=(True, False), valid_niches_v5_tight42=50.0) for s in SEEDS},
        FLAT: {s: _run(s, archived=60, nll=3.4, top8=0.75 + 0.01 * s, valid_niches_v5_tight42=60.0) for s in SEEDS},
        TIGHT: {0: _run(0, archived=2, nll=4.0, valid_niches_v5_loose65=1), 1: _run(1, archived=0, nll=6.0, valid_niches_v5_loose65=4)},
    }
    p3b.add_recounted_retention(runs)
    return runs


PARITY = {"all_seeds_eval_match": True, "all_seeds_fwd_match": True}


def test_archive_columns_leave_out_seeds_without_an_archive() -> None:
    arms, paired = p3b.compute_5seed_statistics(_runs(), SEEDS)
    tight = arms[TIGHT]
    assert tight["mean_nll"]["mean"] == 5.0 and tight["mean_nll"]["archive_seeds_only"]["values"] == [4.0]
    assert tight["rbf_gram_erank"]["archive_seeds_only"] is None  # two archived texts do not give a rank
    assert tight["valid_niches_v5_loose65"]["values"] == [1.0, 4.0] and tight["valid_niches_v5_loose65_archive"]["values"] == [1.0, 0.0]
    assert "archive_seeds_only" not in arms[CASC]["mean_nll"] and "archive_seeds_only" not in tight["valid_niches_v5_tight42"]
    against = paired[f"{CASC}__vs__{TIGHT}"]
    assert against["mean_nll"]["n"] == 2 and against["mean_nll"]["archive_seeds_only"]["n"] == 1 and against["rbf_gram_erank"]["archive_seeds_only"] is None


def test_the_verdict_on_cascading_follows_the_measurement() -> None:
    runs = _runs()
    arms, paired = p3b.compute_5seed_statistics(runs, SEEDS)
    text = p3b.evaluate_verdicts(arms, paired, {}, None, PARITY)["h3_cascading_verdict"]
    assert text.startswith("MIXED / PARTIAL (EVALS AND V=2 PASSES MATCHED, RETENTION=100% recounted, 50% as stored [limit of 80% applied to the stored count; MIXED")
    assert "difference -0.055 [0/2 seeds" in text and "TIED" not in text and "NICHES -10.0 AT 1,200 vs 1,200 EVALS" in text
    unmatched = p3b.evaluate_verdicts(arms, paired, {}, None, {**PARITY, "all_seeds_eval_match": False})["h3_cascading_verdict"]
    assert "BUDGETS NOT MATCHED" in unmatched
    for s in SEEDS:
        runs[CASC][s]["metrics"]["top8_u_detail_v5_tight42"] = 0.95
    arms, paired = p3b.compute_5seed_statistics(runs, SEEDS)
    text = p3b.evaluate_verdicts(arms, paired, {}, None, PARITY)["h3_cascading_verdict"]
    assert "[2/2 seeds" in text and text.startswith("MIXED / PARTIAL") and "applied to the stored count; GO with the recount]" in text
    for s in SEEDS:
        runs[CASC][s]["metrics"]["burst_top1_retention"] = 1.0  # a run whose stored count is the corrected one
    arms, paired = p3b.compute_5seed_statistics(runs, SEEDS)
    text = p3b.evaluate_verdicts(arms, paired, {}, None, PARITY)["h3_cascading_verdict"]
    assert text.startswith("GO (EVALS AND V=2 PASSES MATCHED, RETENTION=100%, OUTER CASCADES=3.0/seed, ")
    arms, paired = p3b.compute_5seed_statistics({FLAT: runs[FLAT]}, SEEDS)
    assert p3b.evaluate_verdicts(arms, paired, {}, None, PARITY)["h3_cascading_verdict"].startswith("NOT RUN")


@pytest.mark.parametrize("differs_in, marked", [
    ({"evolution.register_burst_feedback": ["unset", True]}, True), ({"evolution.rebase_unimproved_bursts": ["unset", False]}, True), (None, True),
    ({"phase5_validation.cross_family_ref_n": [512, 1024]}, False),
])
def test_cascades_counted_under_other_burst_settings_are_marked(differs_in: dict[str, Any] | None, marked: bool) -> None:
    summary = _summary()
    row = {"arm": CASC, "config": "other.yaml", "seeds": [0], "git_commits": ["not recorded"], **({} if differs_in is None else {"differs_in": differs_in})}
    summary["runs_of_other_configurations"] = [row]
    mark = " as stored" if marked else ""
    report = p3b.render_markdown_report(summary)
    assert f"/ `3.0{mark}` |" in report and ("the stored count under the burst settings there" in report) is marked
    args = (summary["arm_summaries"], summary["paired_comparisons"], {}, None, PARITY)
    assert f"OUTER CASCADES=3.0/seed{mark}, " in p3b.evaluate_verdicts(*args, foreign_runs=[row])["h3_cascading_verdict"]
    summary["runs_of_other_configurations"] = [{**row, "arm": FLAT}]  # an arm without bursts
    assert "OUTER CASCADES=3.0/seed, " in p3b.evaluate_verdicts(*args, foreign_runs=summary["runs_of_other_configurations"])["h3_cascading_verdict"]
    assert "the stored count under the burst settings there" not in p3b.render_markdown_report(summary)


def _edits() -> dict[str, Any]:
    """Two edits by two methods; the ratio of the first has no value, as for a library of separate texts."""

    def method(gain: float, corpus: Sequence[float], ratio: float) -> dict[str, Any]:
        steps = [{"extra": {"corpus_held_out_nll_before": corpus[i], "corpus_held_out_nll_after": corpus[i + 1], "edited_artifact_nll_before": 4.0,
                            "edited_artifact_nll_after": 2.0}} for i in range(2)]
        return {"steps": steps, "mean_delta_target": gain, "mean_delta_unrel": 0.0, "max_delta_unrel": 0.0, "mean_prev_edited_forgetting": 0.0,
                "mean_held_out_nll_drift": -0.9, "selectivity_ratio": ratio}

    rows = {"track2_concept_dag": method(0.7, (3.0, 3.0, 3.0), math.nan), "continual_lora_sft": method(0.0, (3.0, 3.1, 3.5), 1.5)}
    keys = [k for k in rows["continual_lora_sft"] if k != "steps"]
    return {"per_seed": {str(s): rows for s in SEEDS}, "unrelated_drift_testable": False, "paired_vs_track2": {},
            "summary_5seed": {m: {k: p3b.summarize_seeds([r[k]] * len(SEEDS)) for k in keys} for m, r in rows.items()}}


def _transfer() -> dict[str, Any]:
    def arm(shift: float) -> dict[str, Any]:
        return {"num_elites": 9, "num_concepts_tested": 3, "mean_target_zscore": 1.0, "sd_target_zscore": 0.5, "positive_z_fraction": 1.0, "mean_auroc": 0.8,
                "p_value_two_sided": 0.01, "p_value_one_sided_gt0": 0.005, "per_concept_summary": {f"c{i}": {"auroc": 0.7 + shift * i} for i in range(3)}}

    return {"models": {"m": {"model_id": "scorer", "hook_layer": 8, "arms": {CASC: arm(0.1), LOOSE: arm(0.0)}}}}


def _summary() -> dict[str, Any]:
    arms, paired = p3b.compute_5seed_statistics(_runs(), SEEDS)
    audits = {"continual_edit": _edits(), "cross_family": _transfer(), "wall_time_s": 1.0}
    return {
        "arms_executed": list(arms), "arm_summaries": arms, "paired_comparisons": paired, "phase5_audits": audits, "seeds": list(SEEDS), "timestamp_utc": "",
        "sae_scrub_summary": {"original_m": 9, "clean_m": 7, "scrubbed_count": 2, "reason_counts": {}}, "teacher_meta": {"model_id": "t"}, "mutator_model_id": "m",
        "parity_audit": PARITY, "verdicts": p3b.evaluate_verdicts(arms, paired, audits, None, PARITY),
        "output_files": {"figure_png": "", "summary_json": "", "summary_csv": ""},
        "runs_of_other_configurations": [{"arm": CASC, "config": "other.yaml", "output_dir": "folder", "seeds": [0], "git_commits": ["not recorded"],
                                          "differs_in": {"evolution.rebase_unimproved_bursts": ["unset", False]}}],
    }


def _row(report: str, start: str) -> list[str]:
    return [c.strip() for c in next(line for line in report.splitlines() if line.startswith(start)).split("|")[1:-1]]


def test_the_report_of_phase_3b_can_be_written_from_the_stored_summary() -> None:
    summary = _summary()
    stored = json.loads(json.dumps(p3b._json_sanitize(summary)))
    assert stored["phase5_audits"]["continual_edit"]["summary_5seed"]["track2_concept_dag"]["selectivity_ratio"]["mean"] is None
    report = p3b.render_markdown_report(stored)
    assert report == p3b.render_markdown_report(summary)
    library, lora = _row(report, "| **Track-2A Modular"), _row(report, "| Continual Rank-4 LoRA-SFT")
    assert library[-1] == "n/a" and lora[-1] == "`1.5 ± 0.0`"
    assert library[5] == "`+0.0000 ± 0.0000`" and lora[5] == "`+0.5000 ± 0.0000`"  # the corpus, not its mean with the edited text
    assert lora[6] == "`-2.0000 ± 0.0000`" and "one draw" in report


def test_the_report_of_phase_3b_marks_what_the_cells_hold() -> None:
    report = p3b.render_markdown_report(_summary())
    tight = _row(report, "| **Mad-Libs Tight (nu_hi=4.2, M_clean=7)**")
    assert tight[3] == "`0.5 ± 0.7`" and tight[4] == "`2, 0`" and tight[6] == "`4.00 ± 0.00` (1/2 seeds)" and tight[8] == "n/a (0/2 seeds)"
    assert "`100% recounted, 50% as stored`" in report and "gives `2.5 ± 2.1` in place of" in report
    assert "made with `other.yaml`" in report and "evolution.rebase_unimproved_bursts: unset -> False" in report
    revisit = _row(report, f"| `{CASC} vs {FLAT}` | Lag-10 Revisit")
    assert revisit[2:5] == ["`0.000`", "`0.000`", "n/a"]
    assert report.count(p3b.NULL_SELECTION_NOTE) == 1
    assert "templates by the same rule 1/1" in report and "`+0.100` `[-0.148, +0.348]` over `3` concepts" in report


def test_runs_of_another_configuration_are_named() -> None:
    paths = sorted((PKG_ROOT / "configs").glob("phase3b*.yaml"))
    ours, theirs = (yaml.safe_load((PKG_ROOT / "configs" / n).read_text(encoding="utf-8")) for n in ("phase3b_templates_corrected.yaml", "phase3b_deepity_cure_l8.yaml"))
    runs = {
        CASC: {42: {"config_fingerprint": p3b.run_fingerprint(CASC, 42, 30, theirs)}},
        LOOSE: {42: {"config_fingerprint": p3b.run_fingerprint(LOOSE, 42, 30, ours)}},
        FLAT: {42: {"config_fingerprint": "of a file that is gone"}},
    }
    named = {r["arm"]: r for r in p3b.runs_of_other_configurations(runs, ours, 30, paths)}
    assert set(named) == {CASC, FLAT} and named[FLAT]["config"] == "unknown"
    assert named[CASC]["config"] == "phase3b_deepity_cure_l8.yaml" and named[CASC]["git_commits"] == ["not recorded"]
    assert named[CASC]["differs_in"]["evolution.rebase_unimproved_bursts"] == ["unset", False]
    assert not p3b.runs_of_other_configurations({CASC: runs[CASC]}, theirs, 30, paths)


def test_the_fingerprints_of_the_stored_runs_are_unchanged() -> None:
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "phase3b_deepity_cure_l8.yaml").read_text(encoding="utf-8"))
    assert p3b.run_fingerprint(CASC, 42, 30, cfg) == "449d3c1b82210ebc06c6465a"


def test_phase_5b_states_the_recounted_retention() -> None:
    runs = {a: {s: _run(s, archived=9, nll=3.0, kept=(True, False)) for s in SEEDS} for a in p5b.EXP_A_ARMS}
    p3b.add_recounted_retention(runs)
    arms, paired = p5b.compute_5seed_statistics(runs, SEEDS, [p5b.EXP_A_ARMS])
    text = p5b.evaluate_verdicts(arms, paired, {}, {}, None, {"exp_a": {"all_seeds_exact_match": True}})["exp_a_horizon_verdict"]
    assert "Ret=100% recounted, 50% as stored" in text

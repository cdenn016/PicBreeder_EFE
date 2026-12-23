"""Tests for protocol 6 of docs/hypotheses_2026-12-21_protocols.md (what selection adds to sampling the mutator).

A scripted mutator, synthetic concept scores and made-up run records only: no language model, SAE or concept
bank is loaded, and no value of the experiment is computed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import pytest
import torch
import yaml
from scipy import stats as sps

from llm_efe_picbreeder.engine import cascading_exaptation as engine
from llm_efe_picbreeder.engine.cascading_exaptation import Track2BatchEval, Track2CascadingConfig, Track2CascadingRunner
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_llm_mutator import BaseLLMMutator, LLMMutatorConfig, build_llm_mutator_hooks
from llm_efe_picbreeder.teacher.discrete_eot import NaturalnessConfig
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(2)
PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
CONFIGS = PKG_ROOT / "configs"
sys.path.insert(0, str(PKG_ROOT / "scripts"))

import analyze_selection_null as ana  # noqa: E402
import run_phase3b_deepity_cure as p3b  # noqa: E402
import score_corpus_null as corpus  # noqa: E402

# ---------------------------------------------------------------------------
# Stand-in for the mutator and the teacher
# ---------------------------------------------------------------------------

NUM_CONCEPTS = 6
WORDS = ("amber birch cedar delta ember fjord grove heron inlet juniper kestrel lagoon meadow nectar orchard pebble "
         "quarry river summit timber upland valley willow yarrow").split()


def _mutator() -> BaseLLMMutator:
    """The real mutator class around a scripted generator: random sentences, and now and then one it must reject."""

    def generate(op_name: str, suffixes: Sequence[str], rng: random.Random) -> list[str]:
        return ["broken" if rng.random() < 0.3 else f"The {' '.join(rng.sample(WORDS, rng.randint(11, 18)))}." for _ in suffixes]

    return BaseLLMMutator(config=LLMMutatorConfig(use_prefix_kv_cache=False), generate_fn=generate)


def _whitening() -> FrozenWhiteningProjection:
    ref = torch.randn((80, 16), generator=torch.Generator().manual_seed(19), dtype=torch.float64)
    return FrozenWhiteningProjection(r_rogue=2, d_out=8, eta_shrinkage=0.10).fit(ref)


WHITENING = _whitening()


def _evaluate(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
    """Scores that depend on the text alone, through a hash."""
    b, v = len(texts), int(eot_views)
    raw = torch.zeros((b, v, 16))  # (B, V, d)
    s_pos, s_neg = torch.full((b, v, NUM_CONCEPTS), 0.05), torch.full((b, v, 2), 0.40)
    nll = torch.zeros(b)
    for i, text in enumerate(texts):
        g = torch.Generator().manual_seed(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16))
        u = torch.rand(3, generator=g)
        c = int(u[0] * NUM_CONCEPTS)
        for k in range(v):
            raw[i, k] = torch.randn(16, generator=g) * 0.05 + 2.0 * float(u[1])
            raw[i, k, c] += 3.0
            s_pos[i, k, c] = 0.2 + 0.7 * u[1] - 0.01 * k
        nll[i] = 3.0 + 1.8 * u[2]  # a third lies above the cap of 4.2
    best = s_pos.mean(dim=1).argmax(dim=-1)
    max_neg = s_neg.max(dim=-1).values
    margin = s_pos.max(dim=-1).values - max_neg
    return Track2BatchEval(
        texts=list(texts), raw_residuals=raw, z_white=WHITENING.transform(raw, dtype=torch.float32), s_pos=s_pos, s_neg=s_neg,
        u_broad_views=margin, margin_views=margin, u_detail_views=s_pos - max_neg.unsqueeze(-1), best_concept_idx=best,
        concept_labels=tuple(f"c{i:03d}" for i in range(NUM_CONCEPTS)), r_nat_pre_nll=torch.zeros(b), num_views=v,
        tail_nll_fn=lambda idx: nll[torch.tensor(list(idx), dtype=torch.long)], naturalness_config=NaturalnessConfig(nu_lo=1.6, nu_hi=4.2),
    )


def _build(
    runner_cls: type[Track2CascadingRunner] = Track2CascadingRunner,
    observer_cls: type[WhitenedBatchRffBlrObserver] = WhitenedBatchRffBlrObserver,
    **overrides: Any,
) -> tuple[Track2CascadingRunner, BaseLLMMutator, list[Any]]:
    """A runner of the stand-in, its mutator, and the list that will hold every population."""
    settings: dict[str, Any] = dict(mode="flat_branching", seed=42, outer_gens=30, outer_pop=12, outer_parents=4, outer_elitism=2,
                                    branch_interval=4, branch_inject_count=3, tail_nll_top_k=6)
    settings.update(overrides)
    mutator = _mutator()
    hooks, _ = build_llm_mutator_hooks(mutator)
    populations: list[Any] = []
    realize = hooks.realize_batch
    hooks.realize_batch = lambda genomes: (populations.append(list(genomes)), realize(genomes))[1]
    observer = observer_cls(whitening=WHITENING, num_features=64, seed=int(settings["seed"]))
    return runner_cls(Track2CascadingConfig(**settings), hooks, _evaluate, observer), mutator, populations


def _digest(runner: Track2CascadingRunner, populations: list[Any]) -> str:
    """Hash of every genome and text in order, of the archive and of the state of the generator after the run."""
    result = runner.run()
    state = {
        "populations": [[(g.genome_id, list(g.parents), g.generation, g.operator, g.text) for g in pop] for pop in populations],
        "archive": {c: [(e.genome_id, e.text, e.generation) for e in bucket] for c, bucket in result.archive.niches.items()},
        "rng": repr(runner.rng.getstate()),
    }
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

CASCADING = dict(mode="cascading_efe", max_bursts=2, min_burst_gen=3, burst_cooldown=4, burst_gens=4, burst_pop=8, burst_parents=3)
ARM_B = dict(lambda_epi=0.0, lambda_prag=0.0, branch_inject_count=0, strict_nll_parent_mask=False, nll_gate_block_penalty=0.0, random_parent_scores=True)

# Computed on 22 December 2026 with the engine of commit 3783349, before the flags existed. That engine rebased every burst.
BEFORE = {"flat": "948c206c1d2b9918e48e820cce268c02047d7a85758109a18d85039af8631bed",
          "cascading": "87692aeb8cbb4529517eab53f7aa7e16b7cdf60881ce3ecae22daac46cdef773"}


@pytest.mark.parametrize("name, settings", [("flat", {}), ("cascading", {**CASCADING, "rebase_unimproved_bursts": True})])
def test_the_engine_is_unchanged_with_the_flags_off(name: str, settings: dict[str, Any]) -> None:
    runner, _, populations = _build(**settings)
    assert _digest(runner, populations) == BEFORE[name]
    explicit, _, populations = _build(**settings, random_parent_scores=False, uniform_niche_parents=False)
    assert _digest(explicit, populations) == BEFORE[name]


def _pooled(rows: Sequence[Sequence[float]]) -> list[float]:
    return [x for row in rows for x in row]


def _recorded(observer_cls: type[WhitenedBatchRffBlrObserver] = WhitenedBatchRffBlrObserver, **settings: Any) -> dict[str, Any]:
    runner, mutator, populations = _build(p3b.RecordingRunner, observer_cls, **settings)
    result = runner.run()
    return {"record": runner.selection_record(), "result": result, "mutator": mutator, "populations": populations}


def test_random_parents_are_uniform_and_blind_to_the_utility() -> None:
    record = _recorded(outer_gens=700, **ARM_B)["record"]
    utility, children = record["utility"], record["children"]  # each 699 generations of 12
    by_place, by_rank = Counter(), Counter()
    for u, c in zip(utility, children):
        order = sorted(range(12), key=lambda i: u[i])
        for i, k in enumerate(c):
            by_place[i] += k > 0
            by_rank[order.index(i)] += k > 0
    for counts in (by_place, by_rank):
        assert sps.chisquare([counts[i] for i in range(12)]).pvalue > 1e-3
    assert abs(sps.spearmanr(_pooled(utility), _pooled(children)).statistic) < 0.035  # about three standard errors
    # The same measure sees the selection of arm A.
    selected = _recorded(outer_gens=100)["record"]
    assert sps.spearmanr(_pooled(selected["utility"]), _pooled(selected["children"])).statistic > 0.15


def test_zero_weights_alone_leave_the_elites_to_the_utility() -> None:
    def copied(**settings: Any) -> list[tuple[list[float], list[int]]]:
        """For every generation: the utilities of its four parents in falling order, and the places of the two copied."""
        run = _recorded(outer_gens=300, **{**ARM_B, **settings})
        out = []
        for before, after, utility in zip(run["populations"], run["populations"][1:], run["record"]["utility"]):
            score = {g.genome_id: u for g, u in zip(before, utility)}
            parents = sorted({p for g in after for p in g.parents if p in score}, key=lambda p: -score[p])
            if len(parents) == 4:
                out.append(([score[p] for p in parents], [parents.index(g.parents[0]) for g in after[:2]]))
        return out

    assert all(min(u[i] for i in places) == u[1] for u, places in copied(random_parent_scores=False))  # copies of one text tie
    places = Counter(i for _, two in copied() for i in two)
    assert sps.chisquare([places[i] for i in range(4)]).pvalue > 1e-3


def test_arms_write_equal_numbers_of_new_texts_and_the_record_changes_no_draw() -> None:
    expected = 12 + 29 * 10  # the start and, in 29 generations, twelve places less two elite copies
    for settings in ({}, ARM_B, dict(uniform_niche_parents=True, branch_inject_count=0)):
        run = _recorded(**settings)
        record = run["record"]
        assert record["new_texts"] == len(record["new_text_words"]) == expected
        assert run["mutator"].total_generated + 12 == expected
        assert record["fallback_copies"] == run["mutator"].total_fallbacks > 0
        assert run["result"].total_evals == 360
    runner, _, populations = _build(p3b.RecordingRunner)
    assert _digest(runner, populations) == BEFORE["flat"]


def test_random_novelty_replaces_the_novelty_term_and_nothing_else() -> None:
    batch = _evaluate([f"text number {i}" for i in range(24)])
    utility = batch.u_broad_views.mean(dim=1)
    call = dict(pragmatic_scores=utility, lambda_epi=1.0, lambda_prag=1.0, beta=2.0)
    base = WhitenedBatchRffBlrObserver(whitening=WHITENING, num_features=64, seed=1)
    control = engine.RandomNoveltyObserver(whitening=WHITENING, num_features=64, seed=1)
    base.update(batch.raw_residuals, selected_indices=[0, 1, 2])
    control.update(batch.raw_residuals, selected_indices=[0, 1, 2])
    novelty = base.score(batch.raw_residuals).score
    assert torch.equal(control.score(batch.raw_residuals).score, novelty)
    # With the novelty itself in place of the random numbers the first parent is that of the frozen observer.
    drawn = control.select_batch_parents(batch.raw_residuals, 8, stochastic=True, seed=3, **call)
    assert len(set(drawn.selected_indices)) == 8
    control.random_numbers = lambda n, generator: novelty  # type: ignore[method-assign]
    first = [o.select_batch_parents(batch.raw_residuals, 1, stochastic=False, **call) for o in (base, control)]
    assert first[0].selected_indices == first[1].selected_indices
    assert drawn.mean_pairwise_cos == pytest.approx(_mean_cos(base, batch, drawn.selected_indices), abs=1e-9)


def _mean_cos(observer: WhitenedBatchRffBlrObserver, batch: Track2BatchEval, chosen: list[int]) -> float:
    z = torch.nn.functional.normalize(observer.project(batch.raw_residuals).mean(dim=1), dim=-1)[chosen]
    return float((z @ z.T)[~torch.eye(len(chosen), dtype=torch.bool)].mean())


def test_random_novelty_draw_follows_the_utility_and_not_the_novelty() -> None:
    record = _recorded(engine.RandomNoveltyObserver, outer_gens=300, branch_inject_count=0)["record"]
    children = _pooled(record["children"])
    assert sps.spearmanr(_pooled(record["utility"]), children).statistic > 0.15
    blind = _recorded(engine.RandomNoveltyObserver, outer_gens=500, **{**ARM_B, "lambda_epi": 1.0})["record"]
    for key in ("utility", "novelty"):
        assert abs(sps.spearmanr(_pooled(blind[key]), _pooled(blind["children"])).statistic) < 0.045


def test_uniform_niche_parents_draw_a_niche_and_then_an_elite() -> None:
    runner, _, _ = _build(uniform_niche_parents=True, branch_inject_count=0)
    seen: list[Any] = []
    reproduce = runner.hooks.reproduce

    def spy(parents: Sequence[Any], scores: Sequence[float], *args: Any, **kwargs: Any) -> list[Any]:
        elites = {e.genome_id: e for bucket in runner.archive.niches.values() for e in bucket}
        assert all(p.genome_id in elites and s == elites[p.genome_id].u_eot_sd for p, s in zip(parents, scores))
        assert kwargs["branch_parents"] is None
        seen.append(len(parents))
        return reproduce(parents, scores, *args, **kwargs)

    runner.hooks.reproduce = spy
    runner.run()
    assert seen == [4] * 29
    draws = runner._draw_uniform_niche_parents(12000)
    niches = Counter(e.concept_label for e in draws)
    assert sps.chisquare([niches[c] for c in runner.archive.niches]).pvalue > 1e-3
    bucket = max(runner.archive.niches.values(), key=len)
    assert len(bucket) == 3
    inside = Counter(e.genome_id for e in draws if e.concept_label == bucket[0].concept_label)
    assert sps.chisquare([inside[e.genome_id] for e in bucket]).pvalue > 1e-3


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["A", "B", "D1", "D2"])
def test_each_configuration_differs_from_the_stored_one_only_as_the_protocol_says(arm: str) -> None:
    assert ana.departures(arm) == []
    cfg = ana.load_config(arm)
    assert cfg["experiment"]["seeds"] == list(ana.SEEDS) and len(ana.SEEDS) == 10
    assert cfg["experiment"]["output_dir"].endswith(f"paper2/phase3b_selection_null/{arm}")


def test_a_changed_configuration_is_marked(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = copy.deepcopy(ana.load_config("B"))
    cfg["evolution"]["lambda_prag"] = 1.0
    monkeypatch.setattr(ana, "load_config", lambda arm: cfg)
    assert ana.departures("B") == ["B: evolution.lambda_prag is 1.0, expected 0.0"]


def test_fingerprint_is_that_of_the_runner() -> None:
    main_checkout = REPO_ROOT.parents[2] if REPO_ROOT.parent.name == "worktrees" else REPO_ROOT
    stored = main_checkout / "llm_efe_picbreeder/outputs/paper2/phase3b_deepity_cure_l8/runs/llm_mut_flat_efe_seed42.json"
    if not stored.exists():
        pytest.skip("stored run absent")
    cfg = yaml.safe_load((CONFIGS / "phase3b_deepity_cure_l8.yaml").read_text(encoding="utf-8"))
    assert ana.run_fingerprint(cfg, 42) == json.loads(stored.read_text(encoding="utf-8"))["config_fingerprint"]


# ---------------------------------------------------------------------------
# Archive texts and arm C
# ---------------------------------------------------------------------------


def _auditor() -> Any:
    """The auditor of the script with a scripted ``score_texts`` in place of the model."""
    auditor = object.__new__(p3b.UniformPhase3BAuditor)
    auditor.concept_labels = tuple(f"c{i:03d}" for i in range(NUM_CONCEPTS))
    auditor.clean_bank = type("Bank", (), {"pos_sae_indices": torch.arange(100, 100 + NUM_CONCEPTS), "pos_top_tokens": [["w"]] * NUM_CONCEPTS})()
    auditor.whitening = WHITENING
    auditor.revisit_lag, auditor.revisit_cos_threshold, auditor.semantic_cos_threshold = 10, 0.95, 0.80

    def score_texts(texts: Sequence[str], *, audit_seed_offset: int = 0) -> dict[str, torch.Tensor]:
        batch = _evaluate(texts)
        v2 = batch.margin_views.min(dim=1).values
        v5 = v2 - torch.tensor([0.02 * (len(t) % 9) for t in texts])
        nll = batch.tail_nll_fn(range(len(texts)))
        r_nat = -(nll - 4.2).clamp_min(0.0)
        out = {k: v5 for k in ("u_detail_v5_raw", "u_detail_v5_tight", "u_detail_v5_loose", "u_detail_ho3_tight", "margin_v5_tight")}
        out |= {k: v2 for k in ("u_detail_v1_raw", "u_detail_v2_raw", "u_detail_v2_tight", "u_detail_v2_loose", "margin_v2_tight")}
        return out | {"best_concept_idx": batch.best_concept_idx, "nll": nll, "dark_matter": torch.zeros(len(texts)), "r_nat_tight": r_nat,
                      "r_nat_loose": r_nat, "z_white": batch.z_white.mean(dim=1)}

    auditor.score_texts = score_texts
    return auditor


ARCHIVE_KEYS = {"text", "concept_idx", "concept_label", "archive_concept_label", "sae_feature_id", "u_detail_v2_tight", "u_detail_v5_tight",
                "margin_v2_tight", "margin_v5_tight", "nll", "r_nat_tight", "v5_tight_pass", "num_words", "genome_id", "generation", "operator"}


def test_every_archive_text_is_saved_with_its_audit() -> None:
    runner, _, _ = _build()
    result = runner.run()
    record = _auditor().audit_run(arm="llm_mut_flat_efe", seed=42, run_res=result, late_pop_texts=["The amber birch."])
    texts = record["archive_texts"]
    assert len(texts) == record["metrics"]["num_archive_elites_raw"] == result.archive.total_niche_elites > 0
    assert sorted(t["text"] for t in texts) == sorted(e.text for b in result.archive.niches.values() for e in b)
    assert all(ARCHIVE_KEYS <= set(t) for t in texts)
    assert len({t["concept_idx"] for t in texts if t["v5_tight_pass"]}) == record["metrics"]["valid_niches_v5_tight42"]


def test_sentences_come_from_passages_outside_the_curation() -> None:
    held_out = "The first ship left the old harbor on a cold day in March with twelve men . It sank . Another one , the @-@ last , followed it across the wide bay before the winter storms had even begun ."
    curated = "The amber fjord lies between two high ridges and has been a harbor for ships since the year 1200 . " * 2
    pool = corpus.sentence_pool([held_out, held_out, curated, " = Heading = ", ""], {corpus.clean_passage(curated)})
    found = sorted(s for bucket in pool.values() for s in bucket)
    assert found == ["Another one , the-last , followed it across the wide bay before the winter storms had even begun .",
                     "The first ship left the old harbor on a cold day in March with twelve men ."]
    assert all(corpus.count_proposition_words(s) == n for n, bucket in pool.items() for s in bucket)


def test_word_quota_and_disjoint_draws() -> None:
    counts = [15] * 50 + [16] * 25 + [20] * 25 + [9] * 40  # texts below twelve words have no counterpart
    quota = ana.word_quota(counts, total=30)
    assert quota == {15: 15, 16: 8, 20: 7}  # 7.5 each: the tie goes to the shorter length
    pool = {n: [f"{n} words, sentence {i}" for i in range(200)] for n in (12, 15, 16, 20)}
    draws = corpus.draw_sentences(pool, quota, 10)
    assert draws == corpus.draw_sentences(pool, quota, 10)
    assert len({s for d in draws for s in d}) == 300
    assert all(Counter(int(s.split()[0]) for s in d) == quota for d in draws)
    with pytest.raises(SystemExit, match="15 words"):
        corpus.draw_sentences({**pool, 15: pool[15][:149]}, quota, 10)


def _tiny_config() -> dict[str, Any]:
    cfg = copy.deepcopy(ana.load_config("A"))
    cfg["evolution"].update(outer_pop=12, outer_parents=4, tail_nll_top_k=6, rff_dim=64)
    return cfg


class _Cache:
    """Stand-in for ``SharedBankTeacherCache``."""

    @staticmethod
    def evaluate_batch(texts: Sequence[str], *, nat_cfg: NaturalnessConfig, eot_views: int, target_concept_idx: int | None = None) -> Track2BatchEval:
        batch = _evaluate(texts, eot_views=eot_views)
        batch.naturalness_config = nat_cfg
        return batch


def test_a_corpus_draw_is_filed_by_the_engine_without_a_search() -> None:
    rng = random.Random(0)
    sentences = [f"The {' '.join(rng.sample(WORDS, 12))} ." for _ in range(120)]
    record = corpus.score_draw(_tiny_config(), sentences, 42, _Cache(), _auditor(), WHITENING)
    assert record["metrics"]["total_evals"] == 120 and record["sentences"] == sentences
    nll = _evaluate(sentences).tail_nll_fn(range(120))
    assert record["passed_filter"] == [bool(x <= 4.2) for x in nll]
    assert record["mean_nll"] == pytest.approx(float(nll.mean()), abs=1e-5)
    # The archive holds what the archive rule keeps of these sentences, and nothing else.
    kept = {t["text"] for t in record["archive_texts"]}
    assert kept and kept <= {s for s, ok in zip(sentences, record["passed_filter"]) if ok}
    margins = _evaluate(sentences).margin_views.min(dim=1).values
    concepts = {int(c) for c, m, x in zip(_evaluate(sentences).best_concept_idx, margins, nll) if m > 0 and x <= 4.2}
    assert record["metrics"]["num_archive_niches_raw"] == len(concepts)


# ---------------------------------------------------------------------------
# Analysis on made-up records
# ---------------------------------------------------------------------------


def _write(root: Path, niches: dict[str, list[int]], *, new_texts: dict[str, int] | None = None, rho: float = 0.0) -> None:
    rng = random.Random(1)
    words = [15] * 600 + [18] * 502
    quota = ana.word_quota(words * 10, 1200)
    for arm, values in niches.items():
        for k, (seed, value) in enumerate(zip(ana.SEEDS, values)):
            record: dict[str, Any] = {
                "metrics": {ana.OUTCOME: value, "num_archive_elites_raw": 1, "total_evals": 1200, "mean_nll": 3.3, "archive_yield_v5_tight42_pct": 95.0,
                            "valid_text_clusters_v5_tight42": value},
                "archive_texts": [{"text": "x"}], "code_version": {"code_sha256": "s", "git_commit": "abcdef0123"}, "total_wall_time_s": 1.0,
            }
            if arm == "C":
                record |= {"fingerprint": ana.corpus_fingerprint(ana.load_config("A"), seed, quota), "word_quota": {str(n): q for n, q in quota.items()},
                           "sentences": [f"{k} {i}" for i in range(1200)], "passed_filter": [True] * 900 + [False] * 300, "mean_nll": 3.4}
            else:
                n = (new_texts or {}).get(arm, 1102)
                utility = [[rng.random() for _ in range(24)] for _ in range(49)]
                children = [[(1 - rho) * rng.random() + rho * u for u in row] for row in utility]
                record |= {"config_fingerprint": ana.run_fingerprint(ana.load_config(arm), seed),
                           "engine": ana.engine_settings("A" if arm == "C" else arm), "selection_record": {"new_texts": n, "mutator_calls": n - 24, "fallback_copies": 50, "distinct_new_texts": n - 60,
                                                "new_text_words": words, "utility": utility, "novelty": utility, "children": children}}
            path = ana.run_path(root, arm, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record), encoding="utf-8")


A = [68, 70, 66, 71, 69, 67, 70, 68, 72, 69]  # mean 69


def _minus(values: list[int], d: int) -> list[int]:
    return [v - d for v in reversed(values)]


@pytest.mark.parametrize("settings, expected", [({}, (True, False)), ({"rescore_frontier_from_mean": False, "register_burst_feedback": True}, (False, True))])
def test_a_corpus_draw_keeps_the_stored_behavior_unless_the_config_says_otherwise(
    monkeypatch: pytest.MonkeyPatch, settings: dict[str, bool], expected: tuple[bool, bool]
) -> None:
    class Stop(Exception):
        pass

    def _runner(run_cfg: Track2CascadingConfig, *_: Any) -> None:
        raise Stop(run_cfg.rescore_frontier_from_mean, run_cfg.register_burst_feedback)

    monkeypatch.setattr(corpus, "Track2CascadingRunner", _runner)
    cfg = _tiny_config()
    cfg["evolution"].update(settings)
    with pytest.raises(Stop) as stop:
        corpus.score_draw(cfg, ["one sentence."] * 48, 42, _Cache(), _auditor(), WHITENING)
    assert stop.value.args == expected


@pytest.mark.parametrize("ci90_high, ci95_low, mean, verdict", [(4.9, 0.5, 3.0, "refuted"), (4.9, -1.0, 2.0, "refuted"), (8.0, 0.1, 5.0, "supported"),
                                                                (8.0, 0.1, 4.9, "undecided"), (9.0, -0.1, 5.0, "undecided"), (5.0, 0.1, 4.0, "undecided")])
def test_decision_rule(ci90_high: float, ci95_low: float, mean: float, verdict: str) -> None:
    assert ana.decide(ci90_high=ci90_high, ci95_low=ci95_low, mean_reached=mean >= 5) == verdict


def test_a_lead_of_exactly_five_niches_counts_as_five(tmp_path: Path) -> None:
    """686/10 minus 636/10 is 4.999999999999993 in floating point; the rule is applied to the integer sums."""
    a, b = [66, 70, 68, 71, 69, 70, 70, 66, 68, 68], [64, 66, 63, 65, 67, 64, 62, 62, 62, 61]
    _write(tmp_path, {"A": a, "B": b, "C": a})
    primary = ana.analyze(tmp_path)["primary"]
    assert primary["ci_low"] > 0 and primary["mean_diff"] < 5 and primary["verdict"] == "supported"


def test_an_arm_that_did_not_run_as_configured_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, {"A": A, "B": _minus(A, 8), "C": A})
    path = ana.run_path(tmp_path, "B", ana.SEEDS[3])
    run = json.loads(path.read_text(encoding="utf-8"))
    run["engine"]["random_parent_scores"] = False
    path.write_text(json.dumps(run), encoding="utf-8")
    ana.analyze(tmp_path)
    verdict = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("Primary outcome"))
    assert "FAILED CHECKS: engine" in verdict


def test_analysis_prints_checks_before_the_outcome(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, {"A": A, "B": _minus(A, 8), "C": _minus(A, -2)})
    result = ana.analyze(tmp_path)
    text = capsys.readouterr().out
    assert result["primary"]["verdict"] == "supported" and result["primary"]["mean_diff"] == pytest.approx(8.0)
    assert result["primary"]["num_splits"] == math.comb(20, 10)
    assert result["holm_p"]["A minus B"] == pytest.approx(2 * result["primary"]["p_two_sided"])
    assert all(c["passed"] for c in result["checks"])
    assert text.index("PASS (4)") < text.index("Primary outcome: supported") and "FAILED" not in text
    assert "75.0%" in text  # share of the corpus sentences that pass the filter
    assert "D1 and D2 are due and have not been run" in text
    assert json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))["primary"]["verdict"] == "supported"
    assert (tmp_path / ana.REPORT_NAME).read_text(encoding="utf-8").strip() in text


def test_failed_checks_and_departures_stand_in_the_verdict_line(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    low = [v - 10 for v in A]
    _write(tmp_path, {"A": low, "B": low, "C": low}, new_texts={"B": 1101}, rho=0.3)
    monkeypatch.setattr(ana, "departures", lambda arm: ["B: something else"] if arm == "B" else [])
    ana.analyze(tmp_path)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("Primary outcome"))
    assert "refuted" in line and "[FAILED CHECKS: 1, 2a, 2b]" in line and "[NOT THE PROTOCOL: B: something else]" in line


def test_locating_arms_are_described_and_not_tested(tmp_path: Path) -> None:
    _write(tmp_path, {"A": A, "B": _minus(A, 8), "C": A, "D1": _minus(A, 1), "D2": _minus(A, 6)})
    located = ana.analyze(tmp_path)["locating_arms"]
    assert located["D1 minus A"]["mean_diff"] == pytest.approx(-1.0) and located["D2 minus B"]["mean_diff"] == pytest.approx(2.0)
    assert not any("p_two_sided" in block for block in located.values())


def test_incomplete_or_foreign_runs_stop_the_analysis(tmp_path: Path) -> None:
    _write(tmp_path, {"A": A, "B": A, "C": A})
    path = ana.run_path(tmp_path, "B", 7777)
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "config_fingerprint": "other"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="B/runs/llm_mut_flat_efe_seed7777"):
        ana.analyze(tmp_path)


@pytest.mark.parametrize("lead, answer", [(4, "yes"), (3, "no")])
def test_gate_prints_checks_and_yes_or_no_only(tmp_path: Path, capsys: pytest.CaptureFixture[str], lead: int, answer: str) -> None:
    _write(tmp_path, {"A": A, "B": _minus(A, lead)})  # arm C is not needed
    ana.main(["--root", str(tmp_path), "--gate"])
    lines = [x for x in capsys.readouterr().out.splitlines() if x]
    assert lines[-1].startswith(f"Mean of A exceeds mean of B by at least 4 niches: {answer}")
    assert all(x.startswith(("- PASS", "- FAIL")) for x in lines[:-1]) and len(lines) > 4
    assert not any("mean of B" in x for x in lines[:-1]) and not (tmp_path / "analysis.json").exists()


@pytest.mark.parametrize("option", [["--gate"], []])
def test_the_script_runs_in_a_process_of_its_own(tmp_path: Path, option: list[str]) -> None:
    """NumPy's matrix product starts a second OpenMP runtime beside that of torch and aborts such a process."""
    _write(tmp_path, {"A": [70, 68, 69, 71, 70, 66, 68, 72, 70, 69], "B": [60, 62, 61, 59, 60, 63, 61, 60, 62, 58], "C": [50, 52, 51, 53, 50, 49, 52, 51, 50, 54]})
    done = subprocess.run([sys.executable, str(Path(ana.__file__)), "--root", str(tmp_path), *option], capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}, timeout=120)
    assert done.returncode == 0, done.stderr[-500:]
    assert ("yes, run D1 and D2" if option else "Primary outcome: supported") in done.stdout


def test_the_rank_correlation_is_that_of_scipy() -> None:
    rng = random.Random(4)
    x = [rng.gauss(0.0, 1.0) for _ in range(300)]
    y = [rng.randrange(4) + (v > 0.5) for v in x]  # many ties, as in the numbers of children
    assert ana._rank_correlation(x, y) == pytest.approx(float(sps.spearmanr(x, y).statistic), abs=1e-12)


def test_folder_guard_and_threads(tmp_path: Path) -> None:
    stored = tmp_path / "phase3b_deepity_cure_l8"
    (stored / "runs").mkdir(parents=True)
    (stored / "runs" / "llm_mut_flat_efe_seed42.json").write_text("{}", encoding="utf-8")
    assert "holds results of something else" in corpus.folder_problem(stored)
    assert corpus.folder_problem(tmp_path / "new") is None
    with pytest.raises(SystemExit):
        corpus.main(["--num-threads", "9", "--dry-run"])


# ---------------------------------------------------------------------------
# The whole chain with stand-ins for every model
# ---------------------------------------------------------------------------


def test_the_scripts_run_in_order_on_stand_ins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    configs = {}
    for arm in ana.CHANGES:
        cfg = copy.deepcopy(ana.load_config(arm))
        cfg["evolution"].update(outer_gens_cascading=3, outer_pop=12, outer_parents=4, tail_nll_top_k=6, rff_dim=64, burst_gens=2, burst_pop=6)
        cfg["experiment"]["num_threads"] = 2
        configs[arm] = cfg
        (tmp_path / f"{arm}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(ana, "load_config", lambda arm: configs[arm])
    monkeypatch.setattr(ana, "departures", lambda arm: [])
    monkeypatch.setattr(ana, "SEEDS", (42, 137, 256))
    monkeypatch.setattr(ana, "EVALUATIONS", 84)  # seven generations of twelve

    auditor = _auditor()
    counts = {"original_m": 6, "clean_m": 6, "scrubbed_count": 0, "reason_counts": {}}
    report = type("Report", (), {**counts, "to_dict": lambda self, **_: counts})()
    built: list[str] = []

    def observer(cls: type) -> Any:
        return lambda **kwargs: (built.append(cls.__name__), cls(**kwargs))[1]

    monkeypatch.setattr(p3b, "load_phase0_bank_readonly", lambda path: (WHITENING, auditor.clean_bank, {"model_id": "stand-in"}))
    monkeypatch.setattr(p3b, "load_gemma_scope2_sae", lambda **_: type("Sae", (), {"apply_b_dec_to_input": False})())
    monkeypatch.setattr(p3b.LLMTeacherSAEEncoder, "from_pretrained", lambda *_, **__: None)
    monkeypatch.setattr(p3b, "scrub_concept_bank", lambda *_, **__: (auditor.clean_bank, report))
    monkeypatch.setattr(p3b.BaseLLMMutator, "from_pretrained", lambda *_: _mutator())
    monkeypatch.setattr(p3b, "MultiWrapperDiscreteEoT", lambda *_, **__: None)
    monkeypatch.setattr(p3b, "SharedBankTeacherCache", lambda *_, **__: _Cache())
    monkeypatch.setattr(p3b, "UniformPhase3BAuditor", lambda *_, **__: auditor)
    monkeypatch.setattr(p3b, "check_zero_leaks", lambda paths: {"passed": True, "scanned_files": 0, "leak_count": 0, "hits": []})
    for name in ("WhitenedBatchRffBlrObserver", "RandomNoveltyObserver"):
        monkeypatch.setattr(p3b, name, observer(getattr(p3b, name)))

    root = tmp_path / "phase3b_selection_null"
    for arm in ana.CHANGES:
        monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / f"{arm}.yaml"), "--out-dir", str(root / arm), "--arms", "llm_mut_flat_efe",
                                          "--skip-phase5", "--no-resume", "--seeds", *map(str, ana.SEEDS)])
        p3b.main()
    assert built == ["WhitenedBatchRffBlrObserver"] * 6 + ["RandomNoveltyObserver"] * 3 + ["WhitenedBatchRffBlrObserver"] * 3
    arms = {arm: ana.read_runs(root, arm) for arm in ana.CHANGES}
    assert all(len(runs) == 3 and not missing for runs, missing in arms.values())
    assert {r["selection_record"]["new_texts"] for runs, _ in arms.values() for r in runs} == {12 + 6 * 10}
    assert all(r["engine"] == ana.engine_settings(arm) for arm, (runs, _) in arms.items() for r in runs)
    flags = {arm: (e["random_parent_scores"], e["uniform_niche_parents"], e["random_novelty"]) for arm, (runs, _) in arms.items() for e in [runs[0]["engine"]]}
    assert flags == {"A": (False,) * 3, "B": (True, False, False), "D1": (False, False, True), "D2": (False, True, False)}

    rng = random.Random(5)
    pool = {n: [f"The {' '.join(rng.sample(WORDS, n - 1))} ." for _ in range(300)] for n in range(12, 25)}
    monkeypatch.setattr(corpus, "load_pool", lambda cfg: (pool, 0))
    threads = torch.get_num_threads()
    corpus.main(["--root", str(root), "--num-threads", "2"])
    with pytest.raises(SystemExit, match="--resume"):
        corpus.main(["--root", str(root), "--num-threads", "2"])
    capsys.readouterr()
    corpus.main(["--root", str(root), "--num-threads", "2", "--resume"])
    assert "3 draws reused, 0 to score" in capsys.readouterr().out
    monkeypatch.setattr(corpus, "load_models", None)
    corpus.main(["--root", str(root), "--resume", "--dry-run"])
    assert "3 of 3 draws reusable" in capsys.readouterr().out
    torch.set_num_threads(threads)

    ana.main(["--root", str(root), "--gate"])
    result = ana.analyze(root)
    assert set(result["arms"]) == {"A", "B", "C", "D1", "D2"}
    assert {c["id"] for c in result["checks"] if c["passed"]} >= {"2b", "3", "4", "budget", "code", "corpus"}

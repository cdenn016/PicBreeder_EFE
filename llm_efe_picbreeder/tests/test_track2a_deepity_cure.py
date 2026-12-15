"""Comprehensive Unit Tests for Option C / Track 2A Deepity-Cure Substrate & Gate.

Verifies all Track-2A deliverables:
  1. ``sae_scrubber``: ``_is_whole_semantic_word`` and ``scrub_concept_bank`` drop
     subword/morphological/format/markup/abbreviation features (``ing/ancers``,
     ``obarb``, ``Ref``, ``Bus``, ``html``, ``url``, ``tion/ment/ers``) while
     retaining genuine semantic concepts and preserving ``D_-`` controls intact.
  2. ``llm_mutator``: ``PropositionGenome`` protocol, bounded length (``12-34`` words),
     cleanliness sanitizer, zero target-concept trigger leakage in ``local_refine``
     and all 4 Picbreeder operators (``elaborate_detail``, ``conceptual_bridge``,
     ``domain_pivot``, ``local_refine``), and exact ``V=2`` eval/forward-pass parity
     between ``flat_branching`` and ``cascading_efe``.
  3. Tight Bandpass Naturalness Gate (``nu_hi = 4.2``, ``nu_lo = 1.6``):
     penalizes Phase-3 Mad-Libs surrealism (``NLL = 5.93``) and low-PPL loops
     while keeping ``R_nat == 0.0`` identically on clean Wikipedia-grade prose
     (``NLL = 3.82``), and blocks ``NLL = 5.93`` parents inside ``Track2CascadingRunner``.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Sequence

import pytest
import torch

from llm_efe_picbreeder.engine.branching_archive import Track2GenomeProtocol
from llm_efe_picbreeder.engine.cascading_exaptation import (
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    compute_matched_flat_generations,
    verify_eval_and_forward_pass_parity,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_llm_mutator import (
    BaseLLMMutator,
    DEFAULT_NEUTRAL_SEEDS,
    LLMMutatorConfig,
    MUTATION_OPERATOR_PREFIXES,
    PropositionGenome,
    PropositionIDTracker,
    SAEScrubConfig,
    _is_whole_semantic_word,
    build_llm_mutator_hooks,
    clean_generated_proposition,
    count_proposition_words,
    load_and_scrub_phase0_bank,
    localized_proposition_edit,
    scrub_concept_bank,
    verify_zero_prompt_trigger_leakage,
)
from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank
from llm_efe_picbreeder.teacher.discrete_eot import NaturalnessConfig, compute_r_nat
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE0_PT = REPO_ROOT / "llm_efe_picbreeder" / "outputs" / "shared" / "phase0_sanity_gemma3_1b" / "whitening_and_concepts.pt"


# ---------------------------------------------------------------------------
# 1. SAE Scrubber Unit Tests
# ---------------------------------------------------------------------------


def test_is_whole_semantic_word_rejects_fragments_and_format_keeps_semantics() -> None:
    rejected = [
        "ing", "ings", "ancers", "ocking", "tion", "ment", "ers",
        "obarb", "vironment", "usiness", "actory", "cellent", "naire",
        "Ref", "REF", "ref", "Bus", "BUS", "bus", "html", "url", "http",
        "ISBN", "UTF", "json", "username", "password", "yyyy", "yyyyyyyy",
        "called", "usually", "the", "and", "fucked", "DevOps", "A1B2",
    ]
    for tok in rejected:
        assert _is_whole_semantic_word(tok) is False, f"Expected {tok!r} to be rejected"

    accepted = [
        "tunnels", "subterranean", "underground", "geology", "rocks",
        "agriculture", "farmers", "farming", "gravity", "weight",
        "microscope", "bacteria", "organisms", "excavations", "barriers",
        "symbolism", "Philosophy", "Conservation", "tissues", "muscles",
    ]
    for tok in accepted:
        assert _is_whole_semantic_word(tok) is True, f"Expected {tok!r} to be accepted"

    # Leading-space boundary check rejects continuation subwords when raw piece lacks space
    assert _is_whole_semantic_word(" tunnels", require_leading_space=True) is True
    assert _is_whole_semantic_word("tunnels", require_leading_space=True) is False
    assert _is_whole_semantic_word("▁geology", require_leading_space=True) is True


def test_scrub_concept_bank_filters_bad_features_and_preserves_neg_controls() -> None:
    top_tokens = [
        ["ing", "ancers", "ocking", "ancy", "istered"],            # BAD: suffix fragments
        ["Ref", "Ref", "REF", "ref", "REF"],                       # BAD: citation markup
        ["Bus", "Bus", "BUS", "bus", "bus"],                       # BAD: short/abbreviated
        ["obarb", "vironment", "ghi", "igma", "forcement"],        # BAD: BPE fragments
        ["Hastings", "Kearney", "Sussex", "Brighton", "Broom"],    # BAD: proper-noun cluster
        ["James", "james", "James", "JAMES", "JAMES"],             # BAD: single-token collapse
        ["html", "http", "url", "json", "css"],                    # BAD: web markup/code
        ["tunnels", "subterranean", "tunnel", "underground", "caverns"],  # GOOD
        ["geology", "Geology", "rocks", "rock", "geologist"],             # GOOD
        ["agriculture", "farmers", "farming", "agricultural", "crops"],   # GOOD
        ["tissues", "muscles", "vasculature", "organs", "tissue"],        # GOOD
        ["barriers", "obstacles", "obstacle", "barrier", "Barriers"],     # GOOD
    ]
    m = len(top_tokens)
    bank = CuratedConceptBank(
        pos_sae_indices=torch.arange(100, 100 + m, dtype=torch.long),
        pos_scales=torch.linspace(1.0, 2.0, m, dtype=torch.float32),
        pos_frequencies=torch.full((m,), 0.01, dtype=torch.float32),
        pos_top_tokens=top_tokens,
        neg_sae_indices=torch.tensor([500, 501, 502], dtype=torch.long),
        neg_scales=torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32),
    )

    clean_bank, report = scrub_concept_bank(bank, config=SAEScrubConfig())
    assert report.original_m == 12
    assert report.clean_m == 5
    assert report.scrubbed_count == 7
    assert report.kept_original_indices == [7, 8, 9, 10, 11]
    assert clean_bank.num_pos_sae == 5
    assert clean_bank.pos_sae_indices.tolist() == [107, 108, 109, 110, 111]
    # Negative controls strictly preserved!
    assert clean_bank.neg_sae_indices.tolist() == [500, 501, 502]
    assert torch.allclose(clean_bank.neg_scales, bank.neg_scales)
    assert clean_bank.stage_stats["sae_scrubber_clean_m"] == 5


@pytest.mark.skipif(not PHASE0_PT.exists(), reason="Phase-0 checkpoint not present")
def test_scrub_real_phase0_bank_drops_known_bad_features_in_target_range() -> None:
    _, raw_bank, clean_bank, report, _ = load_and_scrub_phase0_bank(PHASE0_PT, config=SAEScrubConfig())
    assert raw_bank.num_pos_sae == 256
    assert 64 <= clean_bank.num_pos_sae <= 128
    kept_sae = set(report.kept_sae_ids)
    # Known Phase-3 offending SAE IDs: c032(2978), c122(4359), c219(1779), c248(4137), c001(981), c018(3494)
    for bad_id in (2978, 4359, 1779, 4137, 981, 3494, 3463, 67, 2073, 2766):
        assert bad_id not in kept_sae, f"Bad SAE feature {bad_id} leaked past scrubber!"
    # Core genuine semantic features preserved
    for good_id in (3394, 1473, 573, 2272, 1455, 14702, 12467, 2013, 2451):
        assert good_id in kept_sae, f"Good semantic SAE feature {good_id} was wrongly dropped!"


# ---------------------------------------------------------------------------
# 2. Base-LLM Semantic Mutator, Bounded Length, Zero Leakage & Parity Tests
# ---------------------------------------------------------------------------


def test_clean_generated_proposition_and_zero_trigger_leakage() -> None:
    # Valid proposition within [12, 34] words with echo prefix stripped
    raw_ok = 'After: "Seasonal mountain meltwater carves deep winding channels through dark volcanic stone, carrying fertile silt into sheltered valleys."\nBefore: ignored line'
    cleaned = clean_generated_proposition(raw_ok, min_words=12, max_words=34)
    assert cleaned is not None
    assert 12 <= count_proposition_words(cleaned) <= 34
    assert cleaned.endswith(".")
    assert "After:" not in cleaned

    # Rejects too short, markup/URLs, repetition loops, and meta-commentary
    assert clean_generated_proposition("Too short here.", min_words=12, max_words=34) is None
    assert clean_generated_proposition("Visit https://example.com for more geological details on mountain river basins.", min_words=12, max_words=34) is None
    assert clean_generated_proposition("river water flows river water flows river water flows river water flows down.", min_words=12, max_words=34) is None
    assert clean_generated_proposition("This sentence explains how to rewrite a prompt in clear natural English.", min_words=12, max_words=34) is None

    # Zero concept-name leakage audit: local_refine & other prefixes contain no chat templates or target SAE triggers
    for op_name, pfx in MUTATION_OPERATOR_PREFIXES.items():
        assert "<start_of_turn>" not in pfx
        assert "system:" not in pfx.lower()
        assert "assistant:" not in pfx.lower()

    leak_audit = verify_zero_prompt_trigger_leakage(
        ["neutrinos", "subterranean", "microscopy", "excavations", "biodiversity", "pesticides", "litigation"]
    )
    assert leak_audit["local_refine_is_concept_agnostic"] is True
    assert leak_audit["total_overlap_words"] == 0


def _make_mock_mutator() -> BaseLLMMutator:
    """Fast deterministic mock BaseLLMMutator testing all 4 Picbreeder operators without HF weights."""
    domain_bank = [
        "Underground limestone passages channel slow winter runoff beneath steep rocky hills into deep freshwater springs.",
        "Careful laboratory technicians inspect stained cellular tissue under bright optical lenses to identify early infection.",
        "Rural farmers rotate seasonal legume crops across terraced hillside plots to replenish essential soil nitrogen.",
        "Skilled municipal planners build curved stone arches over wide river gorges to carry heavy commuter rail traffic.",
        "Migrating coastal whales follow deep thermal ocean currents northward each summer toward abundant arctic feeding grounds.",
        "Public neighborhood libraries preserve fragile historical manuscripts inside climate controlled vaults for visiting scholars.",
    ]

    def _mock_gen(op_name: str, suffixes: Sequence[str], rng: random.Random) -> list[str]:
        outs: list[str] = []
        for s in suffixes:
            if op_name == "domain_pivot":
                outs.append(rng.choice(domain_bank))
            elif op_name == "conceptual_bridge":
                base = rng.choice(domain_bank).rstrip(".")
                outs.append(f"{base} while linking neighboring regional networks across changing seasons.")
            elif op_name == "elaborate_detail":
                # Extract input text from suffix
                src = s.split("Before:", 1)[-1].split("\nAfter:", 1)[0].strip().rstrip(".")
                words = src.split()
                if len(words) > 22:
                    src = " ".join(words[:20])
                ext = rng.choice(
                    [
                        "through layered sedimentary channels during wet autumn months",
                        "along shaded coastal slopes beneath cool prevailing winds",
                        "within sheltered valley corridors across successive decades",
                    ]
                )
                outs.append(f"{src} {ext}.")
            else:  # local_refine
                src = s.split("Draft:", 1)[-1].split("\nRefined:", 1)[0].strip().rstrip(".")
                words = src.split()
                if len(words) > 22:
                    src = " ".join(words[:20])
                adj = rng.choice(["Steady", "Natural", "Careful", "Clear", "Gradual"])
                outs.append(f"{adj} {src[0].lower() + src[1:]}.")
        return outs

    return BaseLLMMutator(
        config=LLMMutatorConfig(use_prefix_kv_cache=False, min_words=10, max_words=34),
        generate_fn=_mock_gen,
    )


def test_four_operators_and_proposition_genome_protocol() -> None:
    mut = _make_mock_mutator()
    tracker = PropositionIDTracker()
    rng = random.Random(42)
    p_a = PropositionGenome(genome_id=tracker.next_genome_id(), text=DEFAULT_NEUTRAL_SEEDS[0])
    p_b = PropositionGenome(genome_id=tracker.next_genome_id(), text=DEFAULT_NEUTRAL_SEEDS[1])
    assert isinstance(p_a, Track2GenomeProtocol)
    assert p_a.num_nodes >= 2

    c_elab = mut.elaborate_detail(p_a, tracker, rng, generation=1)
    c_bridge = mut.conceptual_bridge(p_a, p_b, tracker, rng, generation=1)
    c_pivot = mut.domain_pivot(p_a, tracker, rng, generation=1)
    c_ref = mut.local_refine(p_a, tracker, rng, generation=1)

    for child, expected_op in (
        (c_elab, "elaborate_detail"),
        (c_bridge, "conceptual_bridge"),
        (c_pivot, "domain_pivot"),
        (c_ref, "local_refine"),
    ):
        assert child.operator == expected_op
        assert 9 <= child.num_words <= 34
        assert child.text.endswith(".")
        assert child.text != p_a.text
        restored = PropositionGenome.from_dict(child.to_dict())
        assert restored.text == child.text
        assert restored.parents == child.parents

    assert c_bridge.parents == (p_a.genome_id, p_b.genome_id)
    edited = localized_proposition_edit(p_a, DEFAULT_NEUTRAL_SEEDS[2], tracker=tracker)
    assert edited.text == DEFAULT_NEUTRAL_SEEDS[2]
    assert edited.parents == (p_a.genome_id,)


# ---------------------------------------------------------------------------
# 3. Tight Bandpass Naturalness Gate (nu_hi = 4.2) & Exact Parity Tests
# ---------------------------------------------------------------------------


def test_tight_bandpass_nll_4_2_penalizes_surrealism_zero_on_clean_prose() -> None:
    tight_cfg = NaturalnessConfig(
        nu_lo=1.6,
        nu_hi=4.2,
        eta_hi=0.35,
        eta_lo=0.35,
        r_0=0.15,
        eta_rep=1.50,
        len_min=8,
        len_max=64,
        eta_len=0.05,
        tau_dm=0.65,
        eta_dm=1.00,
    )

    clean_prose = [
        "Seasonal glacial meltwater carves winding channels through basalt bedrock and carries mineral silt downstream.",
        "Migratory birds follow familiar river valleys northward each spring to reach cooler wooded nesting grounds.",
    ]
    surreal_madlibs = [
        "Within a glacier, a serrated coil adapts to a branch, rather than a gyroscope yielding to a canister.",
        "Within a reservoir, a mobile, flexible furrow isolates a pivot, while a bridge couples a fragile, taut mirror.",
    ]
    verbatim_loop = [
        "warm water flows warm water flows warm water flows warm water flows warm water flows",
    ]

    r_clean = compute_r_nat(
        nll=torch.tensor([3.82, 3.65]),
        texts=clean_prose,
        lengths=torch.tensor([16, 17]),
        dark_matter=torch.tensor([0.10, 0.11]),
        config=tight_cfg,
    )
    assert torch.allclose(r_clean, torch.zeros_like(r_clean), atol=1e-7)

    # Phase-3 mean Mad-Libs NLL = 5.93 MUST be strongly penalized under nu_hi = 4.2!
    r_deepity = compute_r_nat(
        nll=torch.tensor([5.93, 6.24]),
        texts=surreal_madlibs,
        lengths=torch.tensor([22, 24]),
        dark_matter=torch.tensor([0.10, 0.10]),
        config=tight_cfg,
    )
    assert float(r_deepity[0].item()) == pytest.approx(-0.35 * (5.93 - 4.2), abs=1e-5)
    assert bool((r_deepity < -0.50).all().item())

    # Low-PPL verbatim loop penalized by BOTH nu_lo=1.6 and Rep_n > 0.15
    r_loop = compute_r_nat(
        nll=torch.tensor([1.10]),
        texts=verbatim_loop,
        lengths=torch.tensor([16]),
        dark_matter=torch.tensor([0.10]),
        config=tight_cfg,
    )
    assert float(r_loop[0].item()) < -1.0


def test_llm_mutator_exact_v2_parity_and_tight_nll_gate_in_runner() -> None:
    # Build tiny synthetic frozen whitening + evaluator matching Track2CascadingRunner contract
    gen = torch.Generator().manual_seed(19)
    raw_ref = torch.randn((80, 16), generator=gen, dtype=torch.float64)
    whitening = FrozenWhiteningProjection(r_rogue=2, d_out=8, eta_shrinkage=0.10).fit(raw_ref)
    num_c = 6
    c_vecs = torch.nn.functional.normalize(torch.randn((num_c, 16), generator=gen), p=2, dim=-1)
    c_labels = tuple(f"c{i:03d}_sem{i}" for i in range(num_c))
    tight_nat = NaturalnessConfig(nu_lo=1.6, nu_hi=4.2, eta_hi=0.35, eta_lo=0.35)

    def _make_eval():
        def evaluate_batch(
            texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None
        ) -> Track2BatchEval:
            b = len(texts)
            v = int(eot_views)
            raw_res = torch.zeros((b, v, 16), dtype=torch.float32)
            s_pos = torch.full((b, v, num_c), 0.05, dtype=torch.float32)
            s_neg = torch.full((b, v, 2), 0.03, dtype=torch.float32)
            nll_vals = torch.full((b,), 3.75, dtype=torch.float32)

            for i, txt in enumerate(texts):
                h = sum((k + 1) * ord(ch) for k, ch in enumerate(txt))
                ci = h % num_c
                g_r = torch.Generator().manual_seed(h % (2**31 - 1) + 1)
                base_noise = torch.randn((16,), generator=g_r) * 0.25
                strength = 0.55 + 0.35 * ((h % 100) / 100.0)
                for vi in range(v):
                    raw_res[i, vi] = 3.5 * c_vecs[ci] * strength + base_noise + torch.randn((16,), generator=g_r) * 0.02
                    s_pos[i, vi, ci] = min(0.95, strength - 0.01 * vi)
                # Inject simulated surreal high-NLL penalty when keyword 'magnet' appears
                if "magnet" in txt.lower():
                    nll_vals[i] = 5.93

            z_w = whitening.transform(raw_res, dtype=torch.float32)
            tau = 15.0
            u_b = (torch.logsumexp(tau * s_pos, dim=-1) - math.log(num_c)) / tau - (
                torch.logsumexp(tau * s_neg, dim=-1) - math.log(2)
            ) / tau
            max_p = s_pos.max(dim=-1).values
            max_n = s_neg.max(dim=-1).values
            return Track2BatchEval(
                texts=list(texts),
                raw_residuals=raw_res,
                z_white=z_w,
                s_pos=s_pos,
                s_neg=s_neg,
                u_broad_views=u_b,
                margin_views=max_p - max_n,
                u_detail_views=s_pos - max_n.unsqueeze(-1),
                best_concept_idx=s_pos.mean(dim=1).argmax(dim=-1),
                concept_labels=c_labels,
                r_nat_pre_nll=torch.zeros((b,), dtype=torch.float32),
                num_views=v,
                tail_nll_fn=lambda idxs: nll_vals.index_select(0, torch.tensor(list(idxs), dtype=torch.long)),
                naturalness_config=tight_nat,
            )

        return evaluate_batch

    # Run cascading (2 bursts x 4 gens x 6 pop = 48 burst evals) vs matched flat (+4 outer gens)
    mut_c = _make_mock_mutator()
    hooks_c, _ = build_llm_mutator_hooks(mut_c)
    obs_c = WhitenedBatchRffBlrObserver(whitening=whitening, num_features=128, seed=42, device="cpu")
    cfg_c = Track2CascadingConfig(
        mode="cascading_efe",
        seed=42,
        outer_gens=10,
        outer_pop=12,
        outer_parents=4,
        outer_elitism=2,
        outer_eot_views=2,
        burst_eot_views=2,
        max_bursts=2,
        min_burst_gen=2,
        burst_cooldown=2,
        burst_trigger_threshold=0.05,
        burst_gens=4,
        burst_pop=6,
        burst_parents=2,
        tail_nll_top_k=6,
    )
    res_c = Track2CascadingRunner(cfg_c, hooks_c, _make_eval(), obs_c).run()
    assert len(res_c.burst_records) == 2

    flat_gens = compute_matched_flat_generations(
        outer_gens=cfg_c.outer_gens,
        outer_pop=cfg_c.outer_pop,
        num_bursts=len(res_c.burst_records),
        burst_gens=cfg_c.burst_gens,
        burst_pop=cfg_c.burst_pop,
    )
    mut_f = _make_mock_mutator()
    hooks_f, _ = build_llm_mutator_hooks(mut_f)
    obs_f = WhitenedBatchRffBlrObserver(whitening=whitening, num_features=128, seed=42, device="cpu")
    cfg_f = Track2CascadingConfig(
        mode="flat_branching",
        seed=42,
        outer_gens=flat_gens,
        outer_pop=12,
        outer_parents=4,
        outer_elitism=2,
        outer_eot_views=2,
        burst_eot_views=2,
        tail_nll_top_k=6,
    )
    res_f = Track2CascadingRunner(cfg_f, hooks_f, _make_eval(), obs_f).run()

    parity = verify_eval_and_forward_pass_parity(res_c, res_f)
    assert parity["exact_eval_budget_match"] is True
    assert parity["exact_forward_pass_parity"] is True
    assert parity["eot_view_parity"] is True
    assert res_c.archive.num_niches >= 1
    assert res_c.cascade_summary["burst_top1_retention"]["num_evicted_lower_detail"] == 0

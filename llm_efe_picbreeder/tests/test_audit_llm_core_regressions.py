"""Dedicated non-tautological regression tests for ALL verified LLM Core & Substrate audit findings.

Covers:
  - Packaging: VL-01 (`pyproject.toml` pythonpath & transformers pin)
  - Critical:  LC-01 (ContinualEditRetentionBenchmark non-tautological drift + unified NLL)
               LC-02 (ufr_suite exact 0.0 forgetting at 0 steps for imperfect dense twins)
  - High Core: LC-03 & LC-13 (burst Tail-NLL verification, blocked elitism/macro masking,
                              branch_counts min-reset, to_dict, dual-niche target margin)
               LC-04 (ista_sparse_code_check dead-activation rejection & batch invariance)
               LC-05 (NaiveZScoreSaeScorer dead-feature -inf masking)
               LC-06 (GPTNeoXForCausalLM / Pythia support with exact FP32 parity)
               LC-07 (curate_concept_bank degeneracy_examples={} & empty s_pos guard)
               LC-08 (OnlineWhitenedRffObserver rank-deficient guard & CPU index_select)
               LC-09 (run_continual_lora_sft resid_pre layer attachment & _prefix_cache invalidation)
               LC-10 & LC-11 (observer score caching -> 1 judge batch/gen; return_dark_matter=False
                              default & padding-masked SAE encode/decode)
               LC-18, LC-19, LC-23 (n<=16 MC fallback + NaN guard, dynamic .device, log-space vendi)
  - Substrates: LS-01 (ProgramAST & ConceptDAG arity + role uniqueness on toggle/crossover/validate)
                LS-02 (IF_GT & MACRO_CALL role-based binding + required-slot disable guard)
                LS-03 (compute_ast_mdl_stats non-double-counted edges & transitive nested macros)
                LS-04 (_train_multioutput_parity_model polish rollback on regression)
                LS-06 (SharedEditResult field semantics in incompat_entangled & compat_seq3)
                LS-07 (Track2BAlphaEoTEvaluator custom wrappers_v2, use_cache=False, cache keys)
                LS-08 (BaseLLMMutator KV fallback, left-pad RoPE position_ids, list eos_token_id,
                       abbreviation-safe stop, unified retry validation)
  - Scripts:    LG-16 (disjoint positive-to-null probe selection in Phases 3B, 5B, 6)
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
)

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind

from llm_efe_picbreeder.diagnostics.compositional_ufr import (
    ConceptEditSpec,
    ContinualEditRetentionBenchmark,
    _find_lora_target_blocks,
    ista_sparse_code_check,
)
from llm_efe_picbreeder.diagnostics.diversity_metrics import (
    exact_sign_flip_pvalue,
    vendi_score,
)
from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
    ReLUDAG,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    _finetune_single_condition,
    paired_seed_stats,
)
from llm_efe_picbreeder.engine.cascading_exaptation import (
    FrozenTeacherEoTAdapter,
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2SubstrateHooks,
)
from llm_efe_picbreeder.observer.baselines import (
    LlmAsJudgeObserver,
    NaiveZScoreSaeScorer,
    OnlineWhitenedRffObserver,
    _fit_online_whitening_params,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAME_TO_ID,
    TeacherConceptDataset,
    Track1FieldScorer,
)
from llm_efe_picbreeder.substrates.track2_concept_dag.concept_dag import (
    ConceptDAG,
    ConceptEdge,
    ConceptInnovationTracker,
    ConceptNode,
    ConceptNodeKind,
    crossover as crossover_concept_dag,
    create_initial_dag,
    mutate_split_edge as mutate_split_edge_dag,
    mutate_toggle_or_prune as mutate_toggle_or_prune_dag,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track2_concept_dag.lexicon import AtomicLexicon
from llm_efe_picbreeder.substrates.track2_llm_mutator.llm_mutator import (
    BaseLLMMutator,
    LLMMutatorConfig,
    PropositionGenome,
    PropositionIDTracker,
    _ends_with_complete_sentence,
    verify_zero_prompt_trigger_leakage,
)
from llm_efe_picbreeder.substrates.track2b_dsl.alpha_eot import (
    Track2BAlphaEoTEvaluator,
)
from llm_efe_picbreeder.substrates.track2b_dsl.executor import execute_program_ast
from llm_efe_picbreeder.substrates.track2b_dsl.program_ast import (
    ASTMacroArgSlot,
    ASTMacroLibrary,
    ASTStitchMacro,
    OUTPUT_NODE_ID,
    ProgramAST,
    ProgramEdge,
    ProgramInnovationTracker,
    ProgramNode,
    ProgramOp,
    compute_ast_mdl_stats,
    create_initial_program_ast,
    crossover_program_ast,
    extract_ast_macros,
    mutate_split_edge as mutate_split_edge_ast,
    mutate_toggle_or_prune as mutate_toggle_or_prune_ast,
    rewrite_ast_with_macros,
    validate_program_ast,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import (
    _run_compat_seq3_edit,
    _run_incompat_entangled_edit,
    _train_multioutput_parity_model,
)
from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    CurationConfig,
    curate_concept_bank,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


PKG_ROOT = Path(__file__).resolve().parents[1]


class _TinyTokenizer:
    """Minimal deterministic whitespace tokenizer for fast CPU unit tests."""

    def __init__(self, vocab_size: int = 64, *, eos_token_id: int | list[int] = 1) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id = 0
        self.eos_token_id = eos_token_id
        self.pad_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.padding_side = "right"
        self._w2i: dict[str, int] = {
            "<bos>": 0,
            "<eos>": 1,
            "<pad>": 2,
            ".": 3,
            "!": 4,
            "?": 5,
            "\n": 6,
            "dr.": 7,
        }
        self._i2w: dict[int, str] = {v: k for k, v in self._w2i.items()}
        self._next = 8

    def _tok_id(self, w: str) -> int:
        low = w.lower()
        if low not in self._w2i:
            tid = 8 + (sum(ord(ch) for ch in low) % max(1, self.vocab_size - 8))
            self._w2i[low] = tid
            self._i2w[tid] = low
        return self._w2i[low]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        if text in self._w2i:
            return [self._w2i[text]]
        parts = text.strip().split()
        return [self._tok_id(p) for p in parts]

    def decode(self, ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            id_list = [int(x) for x in ids.detach().cpu().tolist()]
        else:
            id_list = [int(x) for x in ids]
        specials = {self.bos_token_id, self.pad_token_id}
        if isinstance(self.eos_token_id, list):
            specials.update(self.eos_token_id)
        elif self.eos_token_id is not None:
            specials.add(int(self.eos_token_id))
        words = []
        for tid in id_list:
            if skip_special_tokens and tid in specials:
                continue
            words.append(self._i2w.get(tid, f"w{tid}"))
        return " ".join(words)

    def __call__(
        self,
        texts: Sequence[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int = 128,
    ) -> dict[str, torch.Tensor]:
        seq_texts = [texts] if isinstance(texts, str) else list(texts)
        enc_rows = [self.encode(t, add_special_tokens=add_special_tokens)[:max_length] or [self.pad_token_id] for t in seq_texts]
        max_s = max(len(r) for r in enc_rows)
        bs = len(enc_rows)
        inp = torch.full((bs, max_s), self.pad_token_id, dtype=torch.long)
        att = torch.zeros((bs, max_s), dtype=torch.long)
        for i, row in enumerate(enc_rows):
            n = len(row)
            if self.padding_side == "left":
                inp[i, max_s - n :] = torch.tensor(row, dtype=torch.long)
                att[i, max_s - n :] = 1
            else:
                inp[i, :n] = torch.tensor(row, dtype=torch.long)
                att[i, :n] = 1
        return {"input_ids": inp, "attention_mask": att}


def _make_tiny_gpt2_teacher(
    *,
    d_model: int = 32,
    d_sae: int = 64,
    n_layer: int = 4,
    hook_layer: int = 2,
    hook_site: str = "resid_post",
    vocab_size: int = 64,
    seed: int = 11,
) -> LLMTeacherSAEEncoder:
    torch.manual_seed(seed)
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=128,
        n_embd=d_model,
        n_layer=n_layer,
        n_head=4,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    model = GPT2LMHeadModel(cfg).eval()
    tok = _TinyTokenizer(vocab_size=vocab_size)
    w_dec = torch.nn.functional.normalize(torch.randn(d_sae, d_model), p=2, dim=-1)
    sae = PureTorchSAE(
        W_enc=w_dec.T.clone(),
        b_enc=torch.full((d_sae,), -0.02),
        b_dec=torch.zeros(d_model),
        W_dec=w_dec,
        kind="relu",
        apply_b_dec_to_input=False,
    )
    return LLMTeacherSAEEncoder(
        model=model,
        tokenizer=tok,
        sae=sae,
        hook_layer=hook_layer,
        hook_site=hook_site,  # type: ignore[arg-type]
        dtype=torch.float32,
    )


# ---------------------------------------------------------------------------
# VL-01: Packaging & pytest pythonpath
# ---------------------------------------------------------------------------


def test_vl01_pyproject_pythonpath_and_transformers_pin() -> None:
    pyproject_text = (PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'pythonpath = ["src", "../src"]' in pyproject_text
    assert "transformers>=4.56,!=4.57.2" in pyproject_text


# ---------------------------------------------------------------------------
# LC-01: Non-tautological ContinualEditRetentionBenchmark & Unified NLL
# ---------------------------------------------------------------------------


@dataclass
class _SharedTagGenome:
    tag: str
    shared_state: dict[str, str] | None = None

    def clone(self) -> "_SharedTagGenome":
        # Preserve reference to shared_state to model shared macro library edits
        return _SharedTagGenome(tag=self.tag, shared_state=self.shared_state)


def test_lc01_continual_edit_non_tautological_drift_and_unified_nll() -> None:
    bench = ContinualEditRetentionBenchmark()

    # Deterministic scorer where every text produces a distinct 4-concept vector
    score_map = {
        "base0": torch.tensor([0.2, 0.4, 0.3, 0.1]),
        "edit0": torch.tensor([0.9, 0.2, 0.6, 0.1]),  # changes c0 (+0.7) AND c1 (-0.2), c2 (+0.3)!
        "base1": torch.tensor([0.1, 0.3, 0.2, 0.5]),
        "edit1": torch.tensor([0.05, 0.85, 0.2, 0.1]),  # drops c0 (-0.05) and c3 (-0.4)!
        "other2": torch.tensor([0.1, 0.1, 0.8, 0.1]),
        "other2_shifted": torch.tensor([0.1, 0.1, 0.55, 0.1]),
    }
    nll_map = {
        "base0": 2.0,
        "edit0": 6.0,  # +4.0 jump on edited artifact!
        "base1": 2.0,
        "edit1": 4.0,  # +2.0 jump on edited artifact!
        "other2": 2.0,
        "other2_shifted": 2.0,
        "ho0": 3.0,
        "ho1": 5.0,  # corpus mean = 4.0
    }

    def _score_fn(texts: Sequence[str]) -> torch.Tensor:
        return torch.stack([score_map[t] for t in texts], dim=0)

    def _nll_fn(texts: Sequence[str]) -> torch.Tensor:
        return torch.tensor([nll_map[t] for t in texts], dtype=torch.float32)

    specs = [
        ConceptEditSpec(0, 0, "c0", ["edit0"]),
        ConceptEditSpec(1, 1, "c1", ["edit1"]),
    ]

    # 1. Isolated per-concept dict: MUST STILL report real off-diagonal drift (> 0) and UNDILUTED NLL!
    archive = {0: _SharedTagGenome("base0"), 1: _SharedTagGenome("base1"), 2: _SharedTagGenome("other2")}
    res = bench.run_track2_concept_dag(
        specs,
        archive,
        realize_fn=lambda gs: [g.tag for g in gs],
        apply_localized_edit_fn=lambda g, s, rng: _SharedTagGenome(s.target_texts[0]),
        score_texts_fn=_score_fn,
        compute_nll_fn=_nll_fn,
        held_out_texts=["ho0", "ho1"],
        nll_protocol="unified_mean",
    )
    # Step 0 off-diagonal drift on edited artifact: |0.2-0.4|=0.2, |0.6-0.3|=0.3, |0.1-0.1|=0.0 -> mean 0.5/3
    assert res.steps[0].delta_unrel_mean == pytest.approx(0.5 / 3.0, abs=1e-6)
    assert res.steps[0].delta_unrel_max == pytest.approx(0.3, abs=1e-6)
    assert res.mean_delta_unrel > 0.10
    # Unified NLL (NOT diluted by 1/K=1/3!): 0.5*(2.0 + 4.0)=3.0 before -> 0.5*(6.0 + 4.0)=5.0 after (+2.0 drift)
    assert res.steps[0].held_out_nll_before == pytest.approx(3.0, abs=1e-6)
    assert res.steps[0].held_out_nll_after == pytest.approx(5.0, abs=1e-6)
    assert res.steps[0].held_out_nll_drift == pytest.approx(2.0, abs=1e-6)
    assert res.steps[0].extra["edited_artifact_nll_after"] == pytest.approx(6.0, abs=1e-6)
    assert res.steps[0].extra["corpus_held_out_nll_after"] == pytest.approx(4.0, abs=1e-6)

    # 2. Shared mutable macro state: cross-niche interference on concept 2 MUST also be detected!
    shared_macro = {"c2_text": "other2"}
    archive_shared = {
        0: _SharedTagGenome("base0", shared_macro),
        1: _SharedTagGenome("base1", shared_macro),
        2: _SharedTagGenome("other2", shared_macro),
    }

    def _edit_shared_macro(g: _SharedTagGenome, s: ConceptEditSpec, rng: random.Random) -> _SharedTagGenome:
        if s.target_concept_idx == 0 and g.shared_state is not None:
            g.shared_state["c2_text"] = "other2_shifted"
        return _SharedTagGenome(s.target_texts[0], g.shared_state)

    def _realize_shared(gs: Sequence[_SharedTagGenome]) -> list[str]:
        out = []
        for g in gs:
            if g.tag == "other2" and g.shared_state is not None:
                out.append(g.shared_state["c2_text"])
            else:
                out.append(g.tag)
        return out

    res_shared = bench.run_track2_concept_dag(
        specs[:1],
        archive_shared,
        realize_fn=_realize_shared,
        apply_localized_edit_fn=_edit_shared_macro,
        score_texts_fn=_score_fn,
    )
    assert res_shared.steps[0].extra["library_other_niche_drift_mean"] > 0.05

    # 3. Single shared multi-concept substrate mode (non-dict): exact parity with Direct/GCG!
    res_single = bench.run_track2_concept_dag(
        specs,
        _SharedTagGenome("base0"),
        realize_fn=lambda gs: [g.tag for g in gs],
        apply_localized_edit_fn=lambda g, s, rng: _SharedTagGenome(s.target_texts[0]),
        score_texts_fn=_score_fn,
        compute_nll_fn=_nll_fn,
        held_out_texts=["ho0", "ho1"],
    )
    # Step 1 transitions edit0 -> edit1, dropping prev-edited c0 from 0.9 -> 0.05 (forgetting = 0.85!)
    assert res_single.steps[1].prev_edited_forgetting_mean == pytest.approx(0.85, abs=1e-6)


# ---------------------------------------------------------------------------
# LC-02: Exact 0.0 forgetting at 0 gradient steps for imperfect dense twins
# ---------------------------------------------------------------------------


def test_lc02_imperfect_dense_twin_zero_forgetting_at_zero_steps() -> None:
    torch.manual_seed(7)
    n_pts, d_in, d_epi, m_concepts = 64, 4, 8, 4
    coords = torch.randn(n_pts, d_in)
    concept_fields = torch.rand(n_pts, m_concepts)
    basis = torch.randn(n_pts, d_epi)
    dataset = TeacherConceptDataset(
        teacher_name="synthetic_lc02",
        model_id="synthetic",
        sae_id="synthetic_sae",
        corpus_source="synthetic_lc02",
        coords=coords,
        concept_fields=concept_fields,
        neg_fields=torch.zeros(n_pts, 1),
        concept_labels=[f"c{i}" for i in range(m_concepts)],
        concept_sae_indices=torch.arange(m_concepts, dtype=torch.long),
        func_basis=basis,
        split_indices=(
            torch.arange(0, n_pts // 2, dtype=torch.long),
            torch.arange(n_pts // 2, n_pts, dtype=torch.long),
        ),
    )
    scorer = Track1FieldScorer(dataset, device="cpu")

    # Build a dense ReLU twin whose init_pred differs substantially from evolved base_field f0_dev!
    twin = ReLUDAG([d_in, 8, 1], output_mode="sigmoid", seed=42, device="cpu")
    with torch.no_grad():
        init_pred = twin(coords)[:, 0]
        # Deliberately shift f0_dev away from twin's init_pred by 0.25 (simulating twin distillation error!)
        evolved_f0 = (init_pred + 0.25).clamp(0.05, 0.95)
        mask = (coords[:, 0] > 0.0).float()
        target_field = (evolved_f0 - 0.1).clamp(0.05, 0.95)

    res = _finetune_single_condition(
        twin,
        coords,
        evolved_f0,
        mask,
        target_field,
        dataset=dataset,
        scorer=scorer,
        target_concept_idx=0,
        model_kind="dense_relu_twin",
        optimizer_kind="adam",
        edit_kind="compat_concept",
        steps=0,
        lr=5e-3,
    )
    # At 0 gradient steps, forgetting and teacher/SAE drift MUST be exact 0.0!
    assert res.held_out_mse == pytest.approx(0.0, abs=1e-12)
    assert res.held_out_psnr == pytest.approx(100.0, abs=1e-6)
    assert res.teacher_cosine_drift == pytest.approx(0.0, abs=1e-6)
    assert res.unrelated_sae_drift == pytest.approx(0.0, abs=1e-6)
    # While the separate diagnostic field still records the distillation gap vs evolved_f0!
    assert res.held_out_mse_vs_evolved > 1e-2


# ---------------------------------------------------------------------------
# LC-03 & LC-13: Burst Tail-NLL verification, elitism/macro masking, branch_counts & to_dict
# ---------------------------------------------------------------------------


@dataclass
class _StubGenome:
    genome_id: int
    tag: str
    parents: tuple[int, ...] = ()
    generation: int = 0

    def clone(self) -> "_StubGenome":
        return _StubGenome(self.genome_id, self.tag, self.parents, self.generation)


def test_lc03_and_lc13_burst_tail_nll_gate_and_branch_reset_and_to_dict() -> None:
    cfg = Track2CascadingConfig(
        mode="cascading_efe",
        seed=42,
        outer_gens=3,
        outer_pop=6,
        outer_parents=2,
        outer_elitism=1,
        outer_eot_views=2,
        burst_eot_views=2,
        max_bursts=1,
        min_burst_gen=0,
        burst_cooldown=0,
        burst_trigger_threshold=0.05,
        burst_gens=2,
        burst_pop=6,
        burst_parents=2,
        burst_elitism=2,
        tail_nll_top_k=1,  # Deliberately tiny Top-K=1 so high-detail gibberish starts outside Top-K!
        tail_nll_gate_enabled=True,
        reset_niche_branch_count_on_burst=True,
    )
    assert "reset_niche_branch_count_on_burst" in cfg.to_dict()
    assert cfg.to_dict()["reset_niche_branch_count_on_burst"] is True

    # Fit frozen whitening
    gen = torch.Generator().manual_seed(9)
    w_proj = FrozenWhiteningProjection(r_rogue=1, d_out=6, eta_shrinkage=0.1).fit(
        torch.randn((40, 12), generator=gen, dtype=torch.float64)
    )
    obs = WhitenedBatchRffBlrObserver(whitening=w_proj, num_features=32, seed=42)

    gid = [1]
    macro_received: list[list[str]] = []

    def _init_pop(n: int, rng: random.Random) -> list[_StubGenome]:
        out = []
        for i in range(n):
            out.append(_StubGenome(gid[0], f"good_{i}"))
            gid[0] += 1
        return out

    def _reproduce(parents, scores, pop_size, rng, generation, elitism=1, branch_parents=None, injected_genomes=None):
        out = [g.clone() for g in (injected_genomes or [])[:pop_size]]
        while len(out) < pop_size:
            out.append(_StubGenome(gid[0], f"good_child_{len(out)}", parents=(parents[0].genome_id,), generation=generation))
            gid[0] += 1
        return out

    def _mutate_burst(src, pop_size, rng, generation, burst_id):
        # Put a gibberish candidate ("gibberish_trap") with HUGE u_detail and LOW epi (so outside Top-1 prelim rank)
        out = [
            _StubGenome(gid[0], "low_detail_high_epi", parents=(src.genome_id,), generation=generation),
            _StubGenome(gid[0] + 1, "gibberish_trap", parents=(src.genome_id,), generation=generation),
        ]
        gid[0] += 2
        while len(out) < pop_size:
            out.append(_StubGenome(gid[0], f"clean_burst_{len(out)}", parents=(src.genome_id,), generation=generation))
            gid[0] += 1
        return out

    def _extract_macros(elites: Sequence[_StubGenome], burst_id: int) -> dict[str, Any]:
        macro_received.append([g.tag for g in elites])
        return {"extracted": len(elites)}

    def _eval_batch(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
        b = len(texts)
        raw_res = torch.zeros((b, eot_views, 12), dtype=torch.float32)
        s_pos = torch.full((b, eot_views, 3), 0.10, dtype=torch.float32)
        s_neg = torch.full((b, eot_views, 1), 0.05, dtype=torch.float32)
        for i, t in enumerate(texts):
            if t == "gibberish_trap":
                # Zero residual (low epistemic novelty) so it falls outside prelim Top-1,
                # yet highest detail (0.98) on target concept!
                raw_res[i] = 0.0
                s_pos[i, :, 0] = 0.98
            elif t == "low_detail_high_epi":
                raw_res[i] = 5.0 * torch.eye(12)[i % 12]
                s_pos[i, :, 0] = 0.25
            elif t.startswith("clean_burst_"):
                raw_res[i] = 0.2 * torch.eye(12)[(i + 3) % 12]
                # Make concept 1 slightly beat target concept 0 to ALSO test shifted dual-niche target_margin!
                s_pos[i, :, 0] = 0.55
                s_pos[i, :, 1] = 0.80
            else:
                raw_res[i] = torch.eye(12)[i % 12]
                s_pos[i, :, 0] = 0.40
        z_w = w_proj.transform(raw_res, dtype=torch.float32)
        max_pos = s_pos.max(dim=-1).values
        max_neg = s_neg.max(dim=-1).values
        margin = max_pos - max_neg
        u_detail = s_pos - max_neg.unsqueeze(-1)
        best_c = s_pos.mean(dim=1).argmax(dim=-1)

        def _tail_nll(indices: Sequence[int]) -> torch.Tensor:
            vals = [20.0 if texts[idx] == "gibberish_trap" else 3.0 for idx in indices]
            return torch.tensor(vals, dtype=torch.float32)

        return Track2BatchEval(
            texts=list(texts),
            raw_residuals=raw_res,
            z_white=z_w,
            s_pos=s_pos,
            s_neg=s_neg,
            u_broad_views=margin.clone(),
            margin_views=margin,
            u_detail_views=u_detail,
            best_concept_idx=best_c,
            concept_labels=("c0", "c1", "c2"),
            r_nat_pre_nll=torch.zeros((b,), dtype=torch.float32),
            num_views=eot_views,
            tail_nll_fn=_tail_nll,
            naturalness_config=NaturalnessConfig(nu_lo=1.0, nu_hi=7.0, eta_hi=1.0),
        )

    hooks = Track2SubstrateHooks(
        init_population=_init_pop,
        reproduce=_reproduce,
        realize_batch=lambda gs: [g.tag for g in gs],
        mutate_burst=_mutate_burst,
        extract_macros=_extract_macros,
    )
    runner = Track2CascadingRunner(cfg, hooks, _eval_batch, obs)
    # Seed branch_counts for other niches so min(branch_counts) == 5 (NOT 0!)
    runner.archive.branch_counts["c1"] = 5
    runner.archive.branch_counts["c2"] = 7
    runner.archive.branch_counts["c0"] = 9

    res = runner.run()
    assert len(res.burst_records) == 1
    # LC-03: gibberish_trap MUST NOT win the burst, enter archive, or reach extract_macros!
    assert res.burst_records[0].refined_text != "gibberish_trap"
    for bucket in res.archive.niches.values():
        assert all(e.text != "gibberish_trap" for e in bucket)
    assert macro_received and all("gibberish_trap" not in batch for batch in macro_received)

    # LC-13: branch_counts["c0"] resets to min(branch_counts) == 5 (NOT 0!)
    assert res.archive.branch_counts["c0"] >= 5
    # LC-13: shifted burst elite inserted into c0 carries c0's target_margin (~0.50), NOT c1's margin (~0.75)!
    c0_shifted = [e for e in res.archive.niches.get("c0", []) if e.text.startswith("clean_burst_")]
    assert c0_shifted
    assert c0_shifted[0].margin_eot == pytest.approx(0.50, abs=1e-4)


# ---------------------------------------------------------------------------
# LC-04: ISTA dead activation rejection & batch-composition invariance
# ---------------------------------------------------------------------------


def test_lc04_ista_rejects_dead_activations_and_is_batch_invariant() -> None:
    torch.manual_seed(17)
    d_model, d_sae = 16, 32
    w_dec = torch.nn.functional.normalize(torch.randn(d_sae, d_model), p=2, dim=-1)
    sae = PureTorchSAE(
        W_enc=w_dec.T.clone(),
        b_enc=torch.full((d_sae,), -0.5),
        b_dec=torch.zeros(d_model),
        W_dec=w_dec,
        kind="relu",
        apply_b_dec_to_input=False,
    )

    # 1. Dead all-zero SAE activations MUST NOT be verified!
    dead_h = torch.zeros((2, d_model), dtype=torch.float32)
    dead_res = ista_sparse_code_check(dead_h, sae, n_steps=5, lr=0.2)
    assert not bool(dead_res.is_verified_concept.any().item())
    assert not bool(dead_res.top1_concept_preserved.any().item())
    assert torch.allclose(dead_res.target_retention_ratio, torch.zeros(2))

    # 2. Batch-composition invariance: sample 0 alone == sample 0 alongside huge-scale sample 1!
    h0 = 3.0 * w_dec[0:1]
    h_huge = 200.0 * w_dec[1:2]
    res_single = ista_sparse_code_check(h0, sae, n_steps=5, lr=0.2)
    res_batched = ista_sparse_code_check(torch.cat([h0, h_huge], dim=0), sae, n_steps=5, lr=0.2)
    assert torch.allclose(res_single.a_ista[0], res_batched.a_ista[0], atol=1e-5)
    assert float(res_single.target_retention_ratio[0].item()) == pytest.approx(
        float(res_batched.target_retention_ratio[0].item()), abs=1e-5
    )


# ---------------------------------------------------------------------------
# LC-05: NaiveZScoreSaeScorer dead-feature -inf masking
# ---------------------------------------------------------------------------


def test_lc05_naive_zscore_masks_dead_features() -> None:
    d_sae = 1000
    n_active = 10
    ref = torch.zeros((100, d_sae), dtype=torch.float64)
    torch.manual_seed(3)
    ref[:, :n_active] = torch.rand(100, n_active, dtype=torch.float64) + 1.0  # active with mu > 0, sigma > 0
    scorer = NaiveZScoreSaeScorer(tau=15.0).fit(ref)

    # All-zero test input -> all active z-scores are strictly negative, while 990 dead features have z=0.0
    zeros_2d = torch.zeros((2, d_sae), dtype=torch.float64)
    out2 = scorer.score(zeros_2d)
    assert float(out2["u_broad"].max().item()) < 0.0
    assert float(out2["margin"].max().item()) < 0.0
    assert all(int(i) < n_active for i in out2["best_concept_idx"].tolist())

    zeros_3d = torch.zeros((2, 2, d_sae), dtype=torch.float64)
    out3 = scorer.score(zeros_3d)
    assert all(int(i) < n_active for i in out3["best_concept_idx_eot"].tolist())


# ---------------------------------------------------------------------------
# LC-06: GPTNeoXForCausalLM (Pythia) support with exact FP32 parity
# ---------------------------------------------------------------------------


def test_lc06_gpt_neox_encoder_fp32_parity() -> None:
    torch.manual_seed(23)
    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        rotary_pct=0.5,
        max_position_embeddings=128,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    model = GPTNeoXForCausalLM(cfg).eval()
    tok = _TinyTokenizer(vocab_size=64)
    texts = ["bright crystal wave forms", "steady iron bridge holds fast"]

    for site in ("resid_post", "resid_pre"):
        enc = LLMTeacherSAEEncoder(
            model=model,
            tokenizer=tok,
            sae=None,
            hook_layer=2,
            hook_site=site,  # type: ignore[arg-type]
            dtype=torch.float32,
        )
        pkv = enc.precompute_prefix_kv("Analyze this concept:")
        eb = enc.encode_batch(texts, prefix_kv=pkv, return_hidden_at_hook=True)
        tail_nll = enc.compute_tail_nll(eb)
        ref = enc.compute_full_reference(texts, prefix_text="Analyze this concept:")

        assert torch.allclose(eb.pooled_residual, ref["pooled_residual"], atol=1e-5)
        assert torch.allclose(tail_nll, ref["nll"], atol=1e-5)


# ---------------------------------------------------------------------------
# LC-07: curate_concept_bank(degeneracy_examples={}) & empty s_pos guard
# ---------------------------------------------------------------------------


def test_lc07_curator_empty_degeneracy_dict_and_empty_s_pos() -> None:
    teacher = _make_tiny_gpt2_teacher(d_model=16, d_sae=32, seed=41)
    ref_texts = [f"alpha beta gamma delta topic{i % 5} token{i % 7}" for i in range(48)]
    enc_ref = teacher.encode_batch(ref_texts, max_length=24)
    white = FrozenWhiteningProjection(r_rogue=1, d_out=6, eta_shrinkage=0.1).fit(enc_ref.pooled_residual)

    # Empty dict degeneracy_examples={} MUST NOT crash with IndexError!
    bank = curate_concept_bank(
        teacher,
        white,
        ref_texts,
        degeneracy_examples={},
        config=CurationConfig(target_m=8, target_neg_sae=4, f_min=0.01, f_max=0.50, max_length=24),
    )
    assert isinstance(bank, CuratedConceptBank)

    # Empty positive bank MUST NOT crash score_calibrated with RuntimeError on max(dim=-1)!
    empty_bank = CuratedConceptBank(
        pos_sae_indices=torch.empty((0,), dtype=torch.long),
        pos_scales=torch.empty((0,), dtype=torch.float32),
        pos_frequencies=torch.empty((0,), dtype=torch.float32),
        pos_top_tokens=[],
        neg_sae_indices=torch.empty((0,), dtype=torch.long),
        neg_scales=torch.empty((0,), dtype=torch.float32),
    )
    cal = empty_bank.score_calibrated(torch.zeros((3, 0), dtype=torch.float32))
    assert torch.isfinite(cal["u_broad"]).all()
    assert torch.isfinite(cal["margin"]).all()


# ---------------------------------------------------------------------------
# LC-08: OnlineWhitenedRffObserver rank-deficient guard & CPU index_select
# ---------------------------------------------------------------------------


def test_lc08_online_whitening_rank_deficient_guard_and_index_select() -> None:
    gen = torch.Generator().manual_seed(19)
    d_in, d_out, r_rogue = 32, 16, 2
    init_corpus = torch.randn((80, d_in), generator=gen, dtype=torch.float64)
    white = FrozenWhiteningProjection(r_rogue=r_rogue, d_out=d_out, eta_shrinkage=0.1).fit(init_corpus)

    # Without initial_corpus_residuals, a rank-deficient archive (n=6 < r_rogue+d_out+1=19) MUST NOT refit!
    obs = OnlineWhitenedRffObserver(
        white,
        initial_corpus_residuals=None,
        refit_every=1,
        num_features=64,
        seed=42,
    )
    small_batch = torch.randn((6, d_in), generator=gen, dtype=torch.float64)
    stats = obs.update(small_batch, selected_indices=torch.tensor([0, 1, 2, 3, 4, 5]), generation=1)
    assert stats["online_did_refit"] == 0.0
    assert obs.num_refits == 0

    # Even direct _fit_online_whitening_params on a rank-deficient matrix MUST stay bounded (no 3.16e5 blowup!)
    _, w_low, eps_low = _fit_online_whitening_params(
        small_batch, r_rogue=r_rogue, d_out=d_out, eta_shrinkage=0.1
    )
    assert eps_low >= 1e-4
    assert float(w_low.abs().max().item()) < 200.0


# ---------------------------------------------------------------------------
# LC-09: run_continual_lora_sft resid_pre attachment & _prefix_cache invalidation
# ---------------------------------------------------------------------------


def test_lc09_lora_resid_pre_layer_selection_and_prefix_cache_invalidation() -> None:
    teacher_pre = _make_tiny_gpt2_teacher(
        d_model=24, d_sae=32, n_layer=4, hook_layer=2, hook_site="resid_pre", seed=29
    )
    # For resid_pre at hook_layer=2, max_layers=1 MUST target block 1 (NOT block 2!)
    blks = _find_lora_target_blocks(
        teacher_pre.model,
        hook_layer=teacher_pre.hook_layer,
        hook_site=teacher_pre.hook_site,
        end_layer=teacher_pre.num_prefix_layers,
        max_layers=1,
    )
    assert len(blks) == 1
    assert blks[0] is teacher_pre.model.transformer.h[1]

    # Populate prefix cache before LoRA-SFT and confirm it gets invalidated!
    teacher_pre.precompute_prefix_kv("Context:")
    assert len(teacher_pre._prefix_cache) == 1

    bench = ContinualEditRetentionBenchmark()
    c_idx = torch.arange(4, dtype=torch.long)

    def _score(enc: LLMTeacherSAEEncoder, txts: Sequence[str]) -> torch.Tensor:
        # Prefix cache must be empty right after LoRA weight updates!
        assert len(enc._prefix_cache) == 0
        out = enc.encode_batch(txts, concept_idx=c_idx, max_length=24)
        assert out.sae_pooled is not None
        return torch.tanh(out.sae_pooled)

    specs = [ConceptEditSpec(0, 0, "c0", ["bright crystal wave forms", "clear crystal field grows"])]
    res = bench.run_continual_lora_sft(
        specs,
        {0: "bright crystal wave", 1: "steady iron bridge"},
        ["silent ocean current"],
        teacher=teacher_pre,
        score_sae_fn=_score,
        lora_rank=2,
        steps_per_edit=3,
        max_lora_layers=1,
    )
    assert len(res.steps) == 1
    assert len(teacher_pre._prefix_cache) == 0


# ---------------------------------------------------------------------------
# LC-10 & LC-11: Observer score caching & dark-matter / padding optimization
# ---------------------------------------------------------------------------


def test_lc10_and_lc11_judge_single_pass_per_gen_and_dark_matter_padding_parity() -> None:
    teacher = _make_tiny_gpt2_teacher(d_model=16, d_sae=32, seed=53)
    gen = torch.Generator().manual_seed(53)
    w_proj = FrozenWhiteningProjection(r_rogue=1, d_out=6, eta_shrinkage=0.1).fit(
        torch.randn((40, 16), generator=gen, dtype=torch.float64)
    )
    judge = LlmAsJudgeObserver(teacher=teacher, whitening=w_proj, max_history_items=4)

    gid = [1]

    def _init(n: int, rng: random.Random) -> list[_StubGenome]:
        res = []
        for i in range(n):
            res.append(_StubGenome(gid[0], f"crystal wave {i}"))
            gid[0] += 1
        return res

    def _rep(parents, scores, pop_size, rng, generation, **kw):
        out = []
        for i in range(pop_size):
            out.append(_StubGenome(gid[0], f"crystal wave gen{generation} idx{i}", parents=(parents[0].genome_id,)))
            gid[0] += 1
        return out

    def _eval(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
        b = len(texts)
        raw = torch.randn((b, eot_views, 16), generator=gen)
        s_pos = torch.rand((b, eot_views, 4), generator=gen)
        s_neg = torch.zeros((b, eot_views, 1))
        m = s_pos.max(dim=-1).values
        return Track2BatchEval(
            texts=list(texts),
            raw_residuals=raw,
            z_white=w_proj.transform(raw, dtype=torch.float32),
            s_pos=s_pos,
            s_neg=s_neg,
            u_broad_views=m,
            margin_views=m,
            u_detail_views=s_pos,
            best_concept_idx=s_pos.mean(dim=1).argmax(dim=-1),
            concept_labels=("c0", "c1", "c2", "c3"),
            r_nat_pre_nll=torch.zeros((b,)),
            num_views=eot_views,
            tail_nll_fn=lambda idxs: torch.full((len(idxs),), 3.0),
        )

    cfg = Track2CascadingConfig(mode="flat_branching", outer_gens=4, outer_pop=6, outer_parents=2, tail_nll_top_k=3)
    hooks = Track2SubstrateHooks(_init, _rep, lambda gs: [g.tag for g in gs], lambda s, n, r, **kw: _init(n, r))
    Track2CascadingRunner(cfg, hooks, _eval, judge).run()
    # LC-10: EXACTLY 1 judge forward pass per generation (4 total, NOT 12)!
    assert judge.total_judge_batches == 4

    # LC-11: encode_views defaults return_dark_matter=False, and padding-masked dark_matter matches unpadded!
    eot = MultiWrapperDiscreteEoT(teacher, wrappers=("Context:", "Note:"))
    mv_default = eot.encode_views(["crystal wave", "steady iron bridge holds fast over river"], concept_idx=torch.arange(4))
    assert mv_default.dark_matter is None

    eb_single = teacher.encode_batch(["crystal wave"], return_dark_matter=True)
    eb_padded = teacher.encode_batch(
        ["crystal wave", "steady iron bridge holds fast over river delta canyon"],
        return_dark_matter=True,
    )
    assert eb_single.dark_matter is not None and eb_padded.dark_matter is not None
    assert float(eb_single.dark_matter[0].item()) == pytest.approx(float(eb_padded.dark_matter[0].item()), abs=1e-5)
    assert torch.allclose(eb_single.sae_pooled[0], eb_padded.sae_pooled[0], atol=1e-5)

    # FrozenTeacherEoTAdapter defaults return_dark_matter=False
    bank = CuratedConceptBank(
        pos_sae_indices=torch.tensor([0, 1, 2, 3]),
        pos_scales=torch.ones(4),
        pos_frequencies=torch.full((4,), 0.05),
        pos_top_tokens=[["a"], ["b"], ["c"], ["d"]],
        neg_sae_indices=torch.tensor([4]),
        neg_scales=torch.ones(1),
    )
    adapter = FrozenTeacherEoTAdapter(eot, bank, w_proj)
    assert adapter.return_dark_matter is False


# ---------------------------------------------------------------------------
# LC-18, LC-19, LC-23: Sign-flip MC cap + NaN guard, dynamic .device, log-space vendi
# ---------------------------------------------------------------------------


def test_lc18_lc19_lc23_stats_guards_dynamic_device_and_vendi() -> None:
    # LC-18: n=24 > 16 uses fast MC fallback (does NOT hang!)
    a_big = [float(i) + 2.0 for i in range(24)]
    b_big = [float(i) for i in range(24)]
    st = paired_seed_stats(a_big, b_big, n_bootstrap=200, n_mc_perms=500, seed=7)
    assert 0.0 < st.p_two_sided <= 0.05
    p2, p1 = exact_sign_flip_pvalue([2.0] * 24, n_mc_perms=500, seed=7)
    assert 0.0 < p2 <= 0.05 and 0.0 < p1 <= 0.05

    # LC-18: NaN inputs MUST return NaN (NEVER p=0.0!)
    st_nan = paired_seed_stats([1.0, float("nan"), 2.0], [0.5, 0.5, 0.5])
    assert math.isnan(st_nan.p_two_sided) and math.isnan(st_nan.p_one_sided)
    p2_nan, p1_nan = exact_sign_flip_pvalue([1.0, float("nan"), 2.0])
    assert math.isnan(p2_nan) and math.isnan(p1_nan)

    # 0.0 / 0.0 ratio -> 1.0 (not +inf)
    st_zero = paired_seed_stats([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], n_bootstrap=50)
    assert st_zero.ratio_a_over_b == pytest.approx(1.0)

    # LC-23: Large finite q in vendi_score does not underflow to ZeroDivisionError
    ortho = torch.eye(8, dtype=torch.float64)
    vs = vendi_score(ortho, q=500.0, kernel="cosine")
    assert math.isfinite(vs) and vs == pytest.approx(8.0, rel=1e-4)

    # LC-19: .device is a dynamic property (not a stale stored attribute)
    assert isinstance(LayerizedDAG.device, property)
    assert isinstance(DifferentiableDAG.device, property)
    assert isinstance(ReLUDAG.device, property)


# ---------------------------------------------------------------------------
# LS-01, LS-02, LS-03: ProgramAST & ConceptDAG arity/role/binding/MDL fixes
# ---------------------------------------------------------------------------


def test_ls01_ls02_ls03_ast_dag_invariants_role_binding_and_mdl() -> None:
    # LS-01 (ProgramAST): splitting ADD(x, 2) and toggling MUST NOT re-enable shadowed edge
    ast = ProgramAST(
        genome_id=1,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT),
            1: ProgramNode(1, ProgramOp.INPUT_X),
            2: ProgramNode(2, ProgramOp.CONST, 2.0),
            3: ProgramNode(3, ProgramOp.ADD),
        },
        edges={
            0: ProgramEdge(1, 3, "arg0", 0, 1.0, True),
            1: ProgramEdge(2, 3, "arg1", 1, 1.0, True),
            2: ProgramEdge(3, OUTPUT_NODE_ID, "out", 2, 1.0, True),
        },
    )
    validate_program_ast(ast)
    tracker = ProgramInnovationTracker(initial_node_id=10)
    rng = random.Random(5)
    assert mutate_split_edge_ast(ast, rng, tracker, preserve_phenotype=True)
    validate_program_ast(ast)
    # Repeated toggle attempts must preserve strict arity & role uniqueness
    for _ in range(20):
        mutate_toggle_or_prune_ast(ast, rng)
        validate_program_ast(ast)

    # Manually re-enabling a split edge duplicating role MUST fail validate_program_ast!
    bad = ast.clone()
    for e in bad.edges.values():
        e.enabled = True
    with pytest.raises(AssertionError):
        validate_program_ast(bad)

    # Crossover across 30 random split/mutated pairs must ALWAYS satisfy validate_program_ast!
    t2 = ProgramInnovationTracker()
    rng2 = random.Random(12)
    p1 = create_initial_program_ast(t2, rng2)
    p2 = p1.clone(new_genome_id=t2.next_genome_id())
    mutate_split_edge_ast(p1, rng2, t2)
    mutate_split_edge_ast(p2, rng2, t2)
    for _ in range(30):
        ch = crossover_program_ast(p1, p2, rng2, t2)
        validate_program_ast(ch)

    # LS-01 (ConceptDAG): splitting and toggling/crossing must preserve role uniqueness!
    lex = AtomicLexicon.default()
    dt = ConceptInnovationTracker()
    drng = random.Random(14)
    dag = create_initial_dag(lex, dt, drng)
    assert mutate_split_edge_dag(dag, drng, dt, lex)
    validate_dag_invariants(dag)
    bad_dag = dag.clone()
    for e in bad_dag.edges.values():
        e.enabled = True
    with pytest.raises(AssertionError):
        validate_dag_invariants(bad_dag)
    for _ in range(20):
        mutate_toggle_or_prune_dag(dag, drng)
        validate_dag_invariants(dag)
    dag2 = dag.clone(new_genome_id=dt.next_genome_id())
    mutate_split_edge_dag(dag2, drng, dt, lex)
    for _ in range(20):
        c_dag = crossover_concept_dag(dag, dag2, drng, dt)
        validate_dag_invariants(c_dag)

    # LS-02: IF_GT binds strictly by role name (disabling 'cond' does NOT shift 'then' -> 'cond'!)
    if_ast = ProgramAST(
        genome_id=2,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT),
            1: ProgramNode(1, ProgramOp.INPUT_X),
            2: ProgramNode(2, ProgramOp.CONST, 5.0),
            3: ProgramNode(3, ProgramOp.CONST, -5.0),
            4: ProgramNode(4, ProgramOp.IF_GT),
        },
        edges={
            0: ProgramEdge(1, 4, "cond", 0, 1.0, False),  # cond disabled -> 0.0 -> takes else (-5.0)!
            1: ProgramEdge(2, 4, "then", 1, 1.0, True),
            2: ProgramEdge(3, 4, "else", 2, 1.0, True),
            3: ProgramEdge(4, OUTPUT_NODE_ID, "out", 3, 1.0, True),
        },
    )
    ex_if = execute_program_ast(if_ast, delta_s=0)
    assert np.allclose(ex_if.seq_16, -5.0)

    # LS-02: MACRO_CALL binds strictly by arg_i role (disabling arg_0 gives 0 - 3 = -3, NOT +3!)
    sub_macro = ASTStitchMacro(
        macro_id="m0",
        canonical_hash="sub_macro_test",
        root_local_id=0,
        template_nodes={0: ProgramNode(0, ProgramOp.SUB)},
        template_edges=[
            ProgramEdge(-1, 0, "arg0", 0, 1.0, True),
            ProgramEdge(-2, 0, "arg1", 1, 1.0, True),
        ],
        arg_slots=(ASTMacroArgSlot(-1, "arg0"), ASTMacroArgSlot(-2, "arg1")),
    )
    mlib = ASTMacroLibrary([sub_macro])
    mac_ast = ProgramAST(
        genome_id=3,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT),
            1: ProgramNode(1, ProgramOp.CONST, 10.0),
            2: ProgramNode(2, ProgramOp.CONST, 3.0),
            3: ProgramNode(3, ProgramOp.MACRO_CALL, 1.0, "m0"),
        },
        edges={
            0: ProgramEdge(1, 3, "arg_0", 0, 1.0, False),  # disabled arg_0 -> 0.0
            1: ProgramEdge(2, 3, "arg_1", 1, 1.0, True),   # arg_1 = 3.0 -> 0 - 3 = -3.0!
            2: ProgramEdge(3, OUTPUT_NODE_ID, "out", 2, 1.0, True),
        },
    )
    ex_mac = execute_program_ast(mac_ast, macro_library=mlib, delta_s=0)
    assert np.allclose(ex_mac.seq_16, -3.0)

    # LS-02: mutate_toggle_or_prune must NOT disable required MACRO_CALL / IF_GT slots
    mac_ast_enabled = mac_ast.clone()
    mac_ast_enabled.edges[0].enabled = True
    for _ in range(10):
        mutate_toggle_or_prune_ast(mac_ast_enabled, random.Random(3), min_active_nodes=1)
        assert mac_ast_enabled.edges[0].enabled and mac_ast_enabled.edges[1].enabled

    # LS-03: compute_ast_mdl_stats does NOT double-count macro argument edges!
    a1 = ProgramAST(
        genome_id=10,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT),
            1: ProgramNode(1, ProgramOp.INPUT_X),
            2: ProgramNode(2, ProgramOp.CONST, 2.0),
            3: ProgramNode(3, ProgramOp.ADD),
        },
        edges={
            0: ProgramEdge(1, 3, "arg0", 0, 1.0, True),
            1: ProgramEdge(2, 3, "arg1", 1, 1.0, True),
            2: ProgramEdge(3, OUTPUT_NODE_ID, "out", 2, 1.0, True),
        },
    )
    a2 = ProgramAST(
        genome_id=11,
        nodes={
            OUTPUT_NODE_ID: ProgramNode(OUTPUT_NODE_ID, ProgramOp.OUTPUT),
            1: ProgramNode(1, ProgramOp.INPUT_Y),
            2: ProgramNode(2, ProgramOp.CONST, 2.0),
            3: ProgramNode(3, ProgramOp.ADD),
        },
        edges={
            0: ProgramEdge(1, 3, "arg0", 0, 1.0, True),
            1: ProgramEdge(2, 3, "arg1", 1, 1.0, True),
            2: ProgramEdge(3, OUTPUT_NODE_ID, "out", 2, 1.0, True),
        },
    )
    raw_before = compute_ast_mdl_stats([a1, a2], ASTMacroLibrary())
    lib_ext, added = extract_ast_macros([a1, a2], min_support=2, min_nodes=2, max_args=1)
    assert added
    rw = [rewrite_ast_with_macros(a, lib_ext) for a in (a1, a2)]
    raw_after = compute_ast_mdl_stats(rw, lib_ext)
    # Expanding rewritten ASTs MUST yield exact same raw_mdl_bits_total (zero phantom arg edges!)
    assert raw_after["raw_mdl_bits_total"] == pytest.approx(raw_before["raw_mdl_bits_total"], abs=1e-6)
    assert raw_after["raw_total_nodes"] == pytest.approx(raw_before["raw_total_nodes"], abs=1e-6)

    # LS-03 nested macros: transitive collection + recursive internal edge count
    inner_m = ASTStitchMacro(
        macro_id="m0",
        canonical_hash="inner_h",
        root_local_id=0,
        template_nodes={0: ProgramNode(0, ProgramOp.ADD), 1: ProgramNode(1, ProgramOp.CONST, 2.0)},
        template_edges=[ProgramEdge(-1, 0, "arg0", 0, 1.0, True), ProgramEdge(1, 0, "arg1", 1, 1.0, True)],
        arg_slots=(ASTMacroArgSlot(-1, "arg0"),),
    )
    outer_m = ASTStitchMacro(
        macro_id="m1",
        canonical_hash="outer_h",
        root_local_id=0,
        template_nodes={0: ProgramNode(0, ProgramOp.SIN), 1: ProgramNode(1, ProgramOp.MACRO_CALL, 1.0, "m0")},
        template_edges=[ProgramEdge(-1, 1, "arg_0", 0, 1.0, True), ProgramEdge(1, 0, "arg0", 1, 1.0, True)],
        arg_slots=(ASTMacroArgSlot(-1, "arg_0"),),
    )
    nested_lib = ASTMacroLibrary([inner_m, outer_m])
    assert nested_lib.expanded_internal_edge_count("m1") == 2  # 1 internal in m1 + 1 internal in m0
    assert nested_lib.collect_transitive_macro_ids("m1") == {"m1", "m0"}


# ---------------------------------------------------------------------------
# LS-04 & LS-06: Track-3 polish rollback & SharedEditResult field semantics
# ---------------------------------------------------------------------------


def test_ls04_and_ls06_track3_polish_rollback_and_field_semantics() -> None:
    # LS-04: Verify _train_multioutput_parity_model returns weights consistent with reported stats
    torch.manual_seed(31)
    x = torch.randn(32, 4)
    y = torch.sigmoid(x[:, :2])

    class _TinyLinear(nn.Module):
        def __init__(self, s: int) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(s)
            self.lin = nn.Linear(4, 2)
            with torch.no_grad():
                self.lin.weight.copy_(torch.randn(2, 4, generator=g) * 0.1)
                self.lin.bias.zero_()

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.lin(inp))

    model, info = _train_multioutput_parity_model(
        lambda s: _TinyLinear(s),
        x,
        y,
        steps=20,
        polish_steps=15,
        lr=0.5,  # aggressive lr so polish can easily oscillate
        max_restarts=1,
        seed=42,
    )
    # Returned model's actual per_concept_r2 mean/min MUST match reported mean_concept_r2 / min_concept_r2!
    assert float(np.mean(info["per_concept_r2"])) == pytest.approx(info["mean_concept_r2"], abs=1e-5)
    assert float(np.min(info["per_concept_r2"])) == pytest.approx(info["min_concept_r2"], abs=1e-5)

    # LS-06: Block-diagonal 8-output model -> editing channels 0..3 MUST give 0.0 other_channels_forgetting_mse
    # and strictly > 0 same_channel_outside_mse!
    class _BlockDiag8(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(8))
            self.b = nn.Parameter(torch.zeros(8))

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(inp * self.w.unsqueeze(0) + self.b.unsqueeze(0))

    torch.manual_seed(7)
    x_tr = torch.randn(64, 8)
    x_va = torch.randn(32, 8)
    m_ent = (x_tr[:, 0] * x_tr[:, 1] > 0.0).float()
    q_orth = torch.eye(4)
    tgt_mix = torch.full((64, 4), 0.9)

    bd_model = _BlockDiag8()
    res_inc = _run_incompat_entangled_edit(
        bd_model,
        list(bd_model.parameters()),
        x_tr,
        x_va,
        edit4_slots=[0, 1, 2, 3],
        orth_mix_q=q_orth,
        mask_ent=m_ent,
        target_mix_4=tgt_mix,
        model_kind="block_diag",
        optimizer_kind="adam",
        steps=25,
        lr=0.05,
    )
    assert res_inc.other_channels_forgetting_mse == pytest.approx(0.0, abs=1e-12)
    assert res_inc.other_channels_val_forgetting_mse == pytest.approx(0.0, abs=1e-12)
    assert res_inc.same_channel_outside_mse > 1e-4

    # LS-06 compat_seq3: other_channels_val_forgetting_mse != discarded; cumulative_untouched5_val_mse present
    bd2 = _BlockDiag8()
    masks3 = [(x_tr[:, c] > 0.0).float() for c in range(3)]
    tgts3 = [torch.full((64,), 0.85) for _ in range(3)]
    res_seq = _run_compat_seq3_edit(
        bd2,
        list(bd2.parameters()),
        x_tr,
        x_va,
        [0, 1, 2],
        masks3,
        tgts3,
        model_kind="block_diag",
        optimizer_kind="adam",
        steps_per_edit=10,
        lr=0.05,
    )
    assert "cumulative_untouched5_val_mse" in res_seq.to_dict()
    assert res_seq.other_channels_val_forgetting_mse == pytest.approx(0.0, abs=1e-12)
    assert res_seq.cumulative_untouched5_val_mse == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# LS-07: Track2BAlphaEoTEvaluator custom wrappers_v2, use_cache=False, cache keys
# ---------------------------------------------------------------------------


def test_ls07_alpha_eot_custom_wrappers_cache_isolation_and_dark_matter_key() -> None:
    teacher = _make_tiny_gpt2_teacher(d_model=24, d_sae=32, seed=67)
    ref_texts = [f"alpha beta gamma delta topic{i % 4}" for i in range(32)]
    enc_ref = teacher.encode_batch(ref_texts, max_length=24)
    white = FrozenWhiteningProjection(r_rogue=1, d_out=6, eta_shrinkage=0.1).fit(enc_ref.pooled_residual)
    bank = CuratedConceptBank(
        pos_sae_indices=torch.tensor([0, 1, 2, 3]),
        pos_scales=torch.ones(4),
        pos_frequencies=torch.full((4,), 0.05),
        pos_top_tokens=[["a"], ["b"], ["c"], ["d"]],
        neg_sae_indices=torch.tensor([4]),
        neg_scales=torch.ones(1),
    )

    custom_v2 = ("Custom V2 Alpha:", "Custom V2 Beta:")
    custom_v5 = ("V5 One:", "V5 Two:", "V5 Three:", "V5 Four:", "V5 Five:")
    ev = Track2BAlphaEoTEvaluator(
        encoder=teacher,
        concept_bank=bank,
        whitening=white,
        wrappers_v2=custom_v2,
        wrappers_v5=custom_v5,
    )
    # 1. prefix_caches_v2 MUST be built from custom_v2 (NOT sliced from prefix_caches_v5!)
    assert tuple(c.prefix_text for c in ev.prefix_caches_v2) == custom_v2
    assert tuple(c.prefix_text for c in ev.prefix_caches_v5) == custom_v5

    # 2. Cache key MUST separate compute_dark_matter=False vs True, and use_cache=False MUST NOT wipe cache!
    t = ProgramInnovationTracker()
    ast = create_initial_program_ast(t, random.Random(7))
    out_no_dm = ev.evaluate_asts([ast], num_views=2, compute_dark_matter=False, use_cache=True)
    assert len(ev._eval_cache) == 1
    assert float(out_no_dm["dark_matter"][0].item()) == pytest.approx(0.0)

    out_with_dm = ev.evaluate_asts([ast], num_views=2, compute_dark_matter=True, use_cache=True)
    assert len(ev._eval_cache) == 2
    assert float(out_with_dm["dark_matter"][0].item()) > 0.0

    # Calling with use_cache=False MUST leave existing 2 cache entries completely untouched!
    _ = ev.evaluate_asts([ast], num_views=2, compute_dark_matter=False, use_cache=False)
    assert len(ev._eval_cache) == 2


# ---------------------------------------------------------------------------
# LS-08: BaseLLMMutator KV fallback, left-pad RoPE, list eos_token_id, abbrev stop & retry
# ---------------------------------------------------------------------------


def test_ls08_llm_mutator_prefix_kv_fallback_abbrev_and_retry() -> None:
    # 1. Abbreviation-safe sentence ending detection
    assert not _ends_with_complete_sentence("In the valley Dr.", min_words=3)
    assert not _ends_with_complete_sentence("The report from the U.S.", min_words=3)
    assert not _ends_with_complete_sentence("The value reached 3.", min_words=3)
    assert _ends_with_complete_sentence("The crystalline lattice vibrates cleanly beneath deep pressure.", min_words=5)

    # 2. verify_zero_prompt_trigger_leakage reports False when trigger overlaps local_refine!
    leak = verify_zero_prompt_trigger_leakage(["rewrite", "statement"])
    assert leak["local_refine_is_concept_agnostic"] is False
    clean_leak = verify_zero_prompt_trigger_leakage(["quantum", "neutrino"])
    assert clean_leak["local_refine_is_concept_agnostic"] is True

    # 3. Real tiny GPT-2 _generate_with_prefix_kv with left-padding AND list eos_token_id
    torch.manual_seed(71)
    cfg_m = GPT2Config(vocab_size=64, n_positions=128, n_embd=24, n_layer=2, n_head=4)
    model = GPT2LMHeadModel(cfg_m).eval()
    tok = _TinyTokenizer(vocab_size=64, eos_token_id=[1, 6])
    tok.padding_side = "left"

    mut = BaseLLMMutator(
        model=model,
        tokenizer=tok,
        config=LLMMutatorConfig(max_new_tokens=6, use_prefix_kv_cache=True),
    )
    assert "local_refine" in mut._prefix_kv_caches
    outs = mut._generate_with_prefix_kv(
        op_name="local_refine",
        suffixes=["short", "much longer suffix with several words"],
        temperature=0.8,
        top_p=0.9,
        seed=42,
    )
    assert len(outs) == 2

    # 4. Broken prefix cache falls back cleanly to model.generate via try/except!
    mut._prefix_kv_caches["local_refine"] = (object(), 3)  # triggers AttributeError on deepcopy/repeat
    outs_fb = mut._generate_batch_for_op("local_refine", ["short text"], random.Random(42))
    assert len(outs_fb) == 1

    # 5. Retry path rejects parent copy, keeps elaboration_depth on fallback, & bridges pb depth!
    calls = [0]

    def _mock_gen(op_name: str, suffixes: Sequence[str], rng: random.Random) -> list[str]:
        calls[0] += 1
        if op_name == "elaborate_detail":
            # Both primary and retry echo parent verbatim -> MUST trigger fallback & NOT increment depth!
            return ["Crystalline ridges channel steady acoustic waves through dense granite chambers." for _ in suffixes]
        # conceptual_bridge: primary fails (too short), retry succeeds -> MUST compute max(pa, pb) + 1!
        if calls[0] % 2 == 1:
            return ["short" for _ in suffixes]
        return [
            "Volcanic currents weave through ancient limestone caverns beneath quiet alpine lakes."
            for _ in suffixes
        ]

    mut_mock = BaseLLMMutator(
        generate_fn=_mock_gen,
        config=LLMMutatorConfig(max_retries=1, min_words=10, soft_min_words=8, max_words=30),
    )
    tr = PropositionIDTracker()
    pa = PropositionGenome(
        genome_id=tr.next_genome_id(),
        text="Crystalline ridges channel steady acoustic waves through dense granite chambers.",
        elaboration_depth=2,
    )
    pb = PropositionGenome(
        genome_id=tr.next_genome_id(),
        text="Quiet alpine lakes collect glacial meltwater inside carved basalt basins.",
        elaboration_depth=4,
    )
    res_el = mut_mock.apply_batch_mutations([("elaborate_detail", pa, None)], tr, random.Random(1), generation=1)
    assert mut_mock.total_fallbacks == 1
    assert res_el[0].elaboration_depth == 2  # NOT incremented to 3 on fallback!

    calls[0] = 0
    res_br = mut_mock.apply_batch_mutations([("conceptual_bridge", pa, pb)], tr, random.Random(1), generation=1)
    assert res_br[0].elaboration_depth == 5  # max(2, 4) + 1 = 5 on retry too!


# ---------------------------------------------------------------------------
# LG-16: Positive-to-null probe leakage eliminated in Phase 3B, 5B, 6 scripts
# ---------------------------------------------------------------------------


def test_lg16_phase_scripts_exclude_all_positive_probe_ids() -> None:
    p3b = (PKG_ROOT / "scripts" / "run_phase3b_deepity_cure.py").read_text(encoding="utf-8")
    p5b = (PKG_ROOT / "scripts" / "run_phase5b_tier2_and_horizon.py").read_text(encoding="utf-8")
    p6 = (PKG_ROOT / "scripts" / "run_phase6_track2b_dsl.py").read_text(encoding="utf-8")

    assert "used_pos_indices.update(pos_ids[:3])" not in p3b
    assert "used_pos_indices.update(pos_ids)" in p3b
    assert "used_pos_indices.update(pos_ids[:3])" not in p5b
    assert "used_pos_indices.update(pos_ids)" in p5b
    assert "auditor.fit_probes(concept_ref_texts, ref_texts)" not in p6
    assert "auditor.fit_probes(concept_ref_texts, null_ref_texts)" in p6
    assert "whitening=ext_white" in p6

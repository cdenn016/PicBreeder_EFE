"""Audit findings left open until 2026-12-25 (Paper 2 code). Tiny models, CPU."""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import pytest
import torch
import yaml
from transformers import Gemma3ForCausalLM, Gemma3TextConfig, GPT2Config, GPT2LMHeadModel

from llm_efe_picbreeder.diagnostics.layerize_dag import DifferentiableDAG
from llm_efe_picbreeder.engine.cascading_exaptation import Track2CascadingConfig
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver
from llm_efe_picbreeder.substrates.track2_llm_mutator import LLMMutatorConfig, UnifiedBatchLLMMutator
from llm_efe_picbreeder.teacher.llm_sae_encoder import (
    LLMTeacherSAEEncoder,
    _clone_cache_for_batch,
    _pool_packed,
    encoder_options,
    trimmed_top_q_pool,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(2)
PKG_ROOT = Path(__file__).resolve().parents[1]


class _Tokenizer:
    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0
    padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(c) % 40) for c in text]


def _encoder(**kwargs: object) -> LLMTeacherSAEEncoder:
    torch.manual_seed(3)
    model = Gemma3ForCausalLM(Gemma3TextConfig(
        vocab_size=64, hidden_size=8, intermediate_size=16, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=4, sliding_window=32, bos_token_id=2, eos_token_id=1, pad_token_id=0,
    )).eval()
    sae = PureTorchSAE(W_enc=torch.randn(8, 12), b_enc=torch.zeros(12), b_dec=torch.zeros(8),
                       threshold=torch.zeros(12), W_dec=torch.randn(12, 8), apply_b_dec_to_input=False)
    return LLMTeacherSAEEncoder(model, _Tokenizer(), sae, hook_layer=2, hook_site="resid_post", dtype=torch.float32, **kwargs)


TEXTS = ["abcdefgh", "xy", "a longer candidate text here", "mid length", "z"]


def test_packed_pooling_is_the_dense_pooling() -> None:
    torch.manual_seed(0)
    mask = torch.tensor([[False, True, True, True, True, True], [False] * 6, [False, True, False, False, False, False]])
    packed = torch.rand(int(mask.sum()), 4)
    dense = torch.zeros(3, 6, 4)
    dense[mask] = packed
    assert torch.equal(_pool_packed(packed, mask.sum(dim=1).tolist(), 0.4), trimmed_top_q_pool(dense, mask, q=0.4))


def test_partial_cache_clone_gives_the_same_states_and_leaves_the_prefix_alone() -> None:
    enc = _encoder()
    pkv = enc.precompute_prefix_kv("frame:")
    got = enc.encode_batch(TEXTS, prefix_kv=pkv, return_hidden_at_hook=True, return_token_acts=True)
    ref = enc.compute_full_reference(TEXTS, prefix_text="frame:")
    assert torch.allclose(got.hidden_at_hook[got.content_mask], ref["hidden_at_hook_suffix"][got.content_mask], atol=1e-5)
    assert torch.allclose(enc.compute_tail_nll(got), ref["nll"], atol=1e-5)
    assert all(layer.keys.shape[0] == 1 for layer in pkv.past_key_values.layers)
    part = _clone_cache_for_batch(pkv.past_key_values, 3, range(2))
    assert [layer.keys.shape[0] for layer in part.layers] == [3, 3, 1, 1]
    assert torch.equal(got.token_acts, enc.sae.encode(got.hidden_at_hook[got.content_mask]))
    skipped = enc.encode_batch(TEXTS, prefix_kv=pkv, return_hidden_at_hook=True, run_sae=False)
    assert skipped.sae_pooled is None and torch.equal(skipped.hidden_at_hook, got.hidden_at_hook)


def test_length_groups_return_the_texts_in_order() -> None:
    plain, grouped = _encoder(), _encoder(length_group_size=2)
    for enc in (plain, grouped):
        enc.prefix = enc.precompute_prefix_kv("frame:")
    a = plain.encode_batch(TEXTS, prefix_kv=plain.prefix, return_hidden_at_hook=True, return_dark_matter=True)
    b = grouped.encode_batch(TEXTS, prefix_kv=grouped.prefix, return_hidden_at_hook=True, return_dark_matter=True)
    assert torch.equal(a.content_lengths, b.content_lengths) and torch.equal(a.content_mask, b.content_mask)
    assert torch.allclose(a.sae_pooled, b.sae_pooled, atol=1e-5) and torch.allclose(a.dark_matter, b.dark_matter, atol=1e-5)
    assert torch.allclose(plain.compute_tail_nll(a), grouped.compute_tail_nll(b), atol=1e-5)
    whole, tokens = (enc.encode_batch(TEXTS, prefix_kv=enc.prefix, return_token_acts=True) for enc in (plain, grouped))
    assert tokens.token_acts is not None and torch.equal(whole.sae_pooled, tokens.sae_pooled)
    assert encoder_options({}) == {}
    assert encoder_options({"length_group_size": 8, "float32_buffers": True}) == {"length_group_size": 8, "cast_buffers": False}


def test_float32_buffers_keep_the_rotary_frequencies() -> None:
    def build(cast: bool) -> torch.Tensor:
        torch.manual_seed(3)
        model = Gemma3ForCausalLM(Gemma3TextConfig(
            vocab_size=64, hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=4, bos_token_id=2, eos_token_id=1, pad_token_id=0,
        ))
        enc = LLMTeacherSAEEncoder(model, _Tokenizer(), None, hook_layer=1, dtype=torch.bfloat16, cast_buffers=cast)
        assert all(p.dtype == torch.bfloat16 for p in enc.model.parameters())
        return next(b for n, b in enc.model.named_buffers() if n.endswith("inv_freq"))

    assert build(True).dtype == torch.bfloat16 and build(False).dtype == torch.float32


def test_elite_once_is_recorded_only_when_set() -> None:
    assert "burst_elite_once" not in Track2CascadingConfig().to_dict()
    assert Track2CascadingConfig(burst_elite_once=True).to_dict()["burst_elite_once"] is True


def test_rendered_trace_degeneracy_is_an_option() -> None:
    import numpy as np

    from llm_efe_picbreeder.substrates.track2b_dsl.alpha_eot import ExecValidityConfig, compute_r_exec
    from llm_efe_picbreeder.substrates.track2b_dsl.executor import ExecutionResult

    seq = tuple([3, 7] * 8)  # every second value alone is shown
    grid = np.zeros((8, 8))
    grid[1::2] = 4.0  # every second row alone is shown
    ex = ExecutionResult.__new__(ExecutionResult)
    for name, value in dict(seq_quant=seq, grid_8x8=grid, has_nonfinite=False, is_constant=False, has_input_dependence=True,
                            seq_entropy_bits=1.0, grid_entropy_bits=1.0, seq_unique=3, grid_unique=3).items():
        object.__setattr__(ex, name, value)
    assert compute_r_exec([ex]).item() == 0.0
    assert compute_r_exec([ex], config=ExecValidityConfig(check_rendered_trace=True)).item() == -3.0


def test_edge_weights_once_per_pass_give_the_same_values_and_gradients() -> None:
    from efe_picbreeder.cppn.genome import InnovationTracker

    from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import TRACK1_ACTIVATION_FNS
    from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import create_initial_shared_router_genome

    genome = create_initial_shared_router_genome(
        num_inputs=3, num_outputs=2, tracker=InnovationTracker(initial_node_id=9), rng=random.Random(1),
        init_hidden_nodes=3, init_edges_per_hidden=2,
    )
    dag = DifferentiableDAG(genome, output_mode="sigmoid")
    x = torch.randn(7, 3, generator=torch.Generator().manual_seed(0))
    out = dag(x)
    out.pow(2).sum().backward()

    values = {nid: x[:, i] for i, nid in enumerate(dag.input_ids)}
    weights, biases = dag.weights.detach().clone().requires_grad_(), dag.biases.detach().clone().requires_grad_()
    for group in dag._depth_groups:
        for nid in group:
            acc = biases[dag._nid_to_bias_idx[nid]].expand(7)
            for src, e_idx in dag._incoming[nid]:
                acc = acc + weights[e_idx] * values[src]
            values[nid] = TRACK1_ACTIVATION_FNS[dag._node_act_id[nid]](acc)
    ref = torch.sigmoid(torch.stack([values[o] for o in dag.output_ids], dim=-1))
    ref.pow(2).sum().backward()
    assert torch.equal(out, ref)
    assert torch.equal(dag.weights.grad, weights.grad) and torch.equal(dag.biases.grad, biases.grad)


def test_observer_projects_the_same_candidates_once() -> None:
    torch.manual_seed(0)
    whitening = FrozenWhiteningProjection(r_rogue=1, d_out=4, eta_shrinkage=0.1).fit(torch.randn(64, 12))
    calls: list[int] = []
    fresh = WhitenedBatchRffBlrObserver(whitening, num_features=16)
    reused = WhitenedBatchRffBlrObserver(whitening, num_features=16)
    x = torch.randn(6, 2, 12)
    project = reused.project
    reused.project = lambda raw: (calls.append(1), project(raw))[1]  # type: ignore[method-assign]
    first = reused.select_batch_parents(x, 3)
    reused.update(x, selected_indices=first.selected_indices)
    assert len(calls) == 1
    fresh.update(x, selected_indices=first.selected_indices)
    assert torch.equal(fresh.precision, reused.precision)
    x[0] += 1.0  # changed in place: projected anew
    reused.update(x, selected_indices=[0])
    assert len(calls) == 2


def test_unified_mutator_runs_with_two_end_tokens() -> None:
    class Tok:
        eos_token_id = [1, 3]
        pad_token_id = 0

        def __call__(self, texts: list[str], add_special_tokens: bool = True, **_: object) -> dict[str, torch.Tensor]:
            rows = [[5 + (ord(c) % 20) for c in t[-6:]] for t in texts]
            width = max(map(len, rows))
            return {
                "input_ids": torch.tensor([[0] * (width - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows]),
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [{".": 4, "!": 6, "?": 7, "\n": 8}.get(text[-1], 9)]

        def decode(self, ids: list[int], **_: object) -> str:
            return " ".join(str(i) for i in ids)

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=32, n_embd=8, n_layer=1, n_head=2, n_positions=256)).eval()
    cfg = LLMMutatorConfig(max_new_tokens=16, unified_sentence_stop=True)
    mutator = UnifiedBatchLLMMutator(model=model, tokenizer=Tok(), config=cfg)
    out = mutator._generate_unified_batch(["local_refine", "domain_pivot"], ["abc:", "de:"], temperature=1.0, top_p=0.9, seed=1)
    assert len(out) == 2 and all("1" != part and "3" != part for text in out for part in text.split()[:-1])


def test_ablation_changes_one_key_and_the_folder() -> None:
    sys.path.insert(0, str(PKG_ROOT / "scripts"))
    import run_phase7_shared_bridge as phase7

    base = yaml.safe_load((PKG_ROOT / "configs" / "phase7_shared_bridge.yaml").read_text(encoding="utf-8"))
    for name, (section, key, value) in phase7.ABLATIONS.items():
        cfg = copy.deepcopy(base)
        phase7.apply_ablation(cfg, name)
        assert cfg[section][key] == value and cfg["experiment"]["output_dir"].endswith(f"_ablate_{name}")


def test_ten_seed_engine_corrections_load() -> None:
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "phase6_track2b_dsl_10seed.yaml").read_text(encoding="utf-8"))
    from llm_efe_picbreeder.substrates.track2b_dsl.alpha_eot import ExecValidityConfig

    assert ExecValidityConfig(**cfg["exec_validity"]).check_rendered_trace
    assert cfg["evolution"]["burst_elite_once"] is True and cfg["teacher"]["max_length"] == 512


def test_crossover_prunes_an_incomplete_macro_call_and_returns() -> None:
    """A size limit below the parents' size leaves a macro call without its argument; the call is dropped."""
    from llm_efe_picbreeder.substrates import track2_concept_dag as CD

    lex = CD.AtomicLexicon.default()
    crossed = 0
    for seed in range(5):
        rng, tracker, lib = random.Random(seed), CD.ConceptInnovationTracker(), CD.MacroLibrary()
        pop = [CD.create_initial_dag(lex, tracker, rng) for _ in range(12)]
        CD.extract_stitch_macros(pop, macro_library=lib, max_new_macros=3)
        cfg = CD.ConceptDAGConfig(insert_macro_rate=0.9)
        for dag in pop:
            for _ in range(4):
                CD.mutate_dag(dag, rng, tracker, lex, macro_library=lib, config=cfg)
            if not any(n.kind == CD.ConceptNodeKind.MACRO_CALL for n in dag.nodes.values()):
                continue
            for limit in range(len(dag.nodes) - 3, len(dag.nodes)):
                child = CD.crossover(dag, dag.clone(new_genome_id=tracker.next_genome_id()), rng, tracker, max_nodes=limit)
                for nid, node in child.nodes.items():
                    if node.kind == CD.ConceptNodeKind.MACRO_CALL:
                        want = {e.role for e in dag.incoming_edges(nid, enabled_only=True) if e.role.startswith("arg_")}
                        assert want <= {e.role for e in child.incoming_edges(nid, enabled_only=True)}
                crossed += 1
    assert crossed > 10

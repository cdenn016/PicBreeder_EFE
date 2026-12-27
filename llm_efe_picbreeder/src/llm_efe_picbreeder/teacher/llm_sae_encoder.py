"""Frozen LLM + PureTorchSAE teacher encoder with early-exit truncation, KV-cache EoT,
and Tail-Continuation Top-K exact bandpass NLL.

Key architectural guarantees:
1. Early-exit layer truncation runs ONLY blocks ``0 .. num_prefix_layers - 1`` during
   full-population encoding (skipping tail blocks and the large ``lm_head``).
   - ``hook_site="resid_pre"`` at layer ``L`` -> runs blocks ``0 .. L-1``
     (matches ``jbloom/GPT2-Small-SAEs-Reformatted`` ``blocks.8.hook_resid_pre``).
   - ``hook_site="resid_post"`` at layer ``L`` -> runs blocks ``0 .. L``
     (matches ``Gemma Scope 1/2`` and ``chanind`` Matryoshka ``resid_post``).
2. Tail layers (``num_prefix_layers .. L-1`` + final norm + ``lm_head``) remain
   callable separately via ``compute_tail_nll()`` on the already-computed
   ``hidden_at_hook`` of any subset of the batch, giving bit-exact full-depth NLL
   with zero redundant prefix recomputation. The search engine passes the top-K
   candidates and every other text that could enter the archive, which with the
   template grammar is nearly the whole population.
3. Precomputed wrapper prefix KV caches (``precompute_prefix_kv``) are stored
   immutably and cloned per batch so repeated generations never mutate the cache.
4. Strict BOS + wrapper + padding masking ensures pooling and SAE encoding operate
   exclusively on the artifact content span ``I_art(o)``.
5. Per-token SAE encoding followed by Trimmed Top-q-Fraction Span Pooling (Eq. M3)
   avoids Trap 1B (JumpReLU non-commutativity) and Trap 1C (max-pool length bias vs.
   mean-pool keyword dilution).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE

HookSite = Literal["resid_pre", "resid_post"]


def _clone_cache_for_batch(cache: DynamicCache, batch_size: int, layers: range | None = None) -> DynamicCache:
    """Return a fresh batch-repeated clone of ``cache`` without mutating the original.

    With ``layers`` only those layers are copied; the others are the original objects, so the caller must not run them.
    """
    if layers is None or not hasattr(cache, "layers"):
        cloned = copy.deepcopy(cache)
        if batch_size > 1:
            cloned.batch_repeat_interleave(batch_size)
        return cloned
    cloned = copy.copy(cache)
    cloned.layers = list(cache.layers)
    for i in layers:
        if i >= len(cloned.layers):
            break
        layer = copy.deepcopy(cache.layers[i])
        if batch_size > 1:
            layer.batch_repeat_interleave(batch_size)
        cloned.layers[i] = layer
    return cloned


@dataclass
class PrefixKVCache:
    """Immutable precomputed KV cache and boundary logit for a neutral EoT wrapper prefix."""

    prefix_text: str
    prefix_ids: torch.Tensor  # (1, P) int64 on encoder device
    prefix_len: int
    past_key_values: DynamicCache  # full-depth DynamicCache (B=1, seq_len=P)
    prefix_last_logit: torch.Tensor  # (1, vocab_size) float32 on encoder device


@dataclass
class TeacherEncodedBatch:
    """Outputs of truncated frozen LLM + PureTorchSAE encoding for a batch of texts."""

    texts: list[str]
    pooled_residual: torch.Tensor  # (B, d_model) float32
    sae_pooled: torch.Tensor | None  # (B, M or d_sae) float32
    content_lengths: torch.Tensor  # (B,) int64
    dark_matter: torch.Tensor | None  # (B,) float32
    suffix_input_ids: torch.Tensor  # (B, S_suffix) int64
    suffix_attention_mask: torch.Tensor  # (B, S_suffix) int64
    content_mask: torch.Tensor  # (B, S_suffix) bool (True strictly on artifact content tokens)
    hidden_at_hook: torch.Tensor | None = None  # (B, S_suffix, d_model) model dtype
    prefix_kv: PrefixKVCache | None = None
    token_acts: torch.Tensor | None = None  # (N_valid, M) SAE activations of the content tokens, on request


def _pool_span(item_acts: torch.Tensor, q: float) -> torch.Tensor:
    """Mean of the ``max(1, ceil(q L))`` largest values per column of ``item_acts`` ``(L, M)``."""
    length = int(item_acts.shape[0])
    m_q = max(1, min(length, int(math.ceil(q * length))))
    if m_q == length:
        return item_acts.mean(dim=0)
    return torch.topk(item_acts, k=m_q, dim=0).values.mean(dim=0)


def _pool_packed(acts_valid: torch.Tensor, lengths: Sequence[int], q: float) -> torch.Tensor:
    """:func:`trimmed_top_q_pool` on activations ``(N_valid, M)`` packed row after row, without the dense array."""
    if not (0.0 < q <= 1.0):
        raise ValueError(f"q must lie in (0, 1], got {q}")
    out = torch.zeros((len(lengths), int(acts_valid.shape[-1])), device=acts_valid.device, dtype=torch.float32)
    for i, span in enumerate(acts_valid.split(list(lengths))):
        if span.shape[0]:
            out[i] = _pool_span(span.float(), q)
    return out


def encoder_options(teacher_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Optional ``LLMTeacherSAEEncoder`` arguments of a ``teacher`` config block; absent keys repeat the stored runs.

    ``length_group_size`` encodes the texts in groups of similar length, which cuts padding and changes rounding.
    ``float32_buffers`` casts the model parameters alone, so that buffers such as the rotary frequencies keep float32.
    """
    out: dict[str, Any] = {}
    if teacher_cfg.get("length_group_size"):
        out["length_group_size"] = int(teacher_cfg["length_group_size"])
    if teacher_cfg.get("float32_buffers"):
        out["cast_buffers"] = False
    return out


@torch.no_grad()
def trimmed_top_q_pool(
    per_token_acts: torch.Tensor,
    content_mask: torch.Tensor,
    q: float = 0.20,
) -> torch.Tensor:
    """Trimmed Top-q-Fraction Span Pooling (Eq. M3) over variable-length content spans.

    Args:
        per_token_acts: ``(B, S, M)`` non-negative per-token SAE activations.
        content_mask: ``(B, S)`` boolean mask marking valid artifact content tokens.
        q: Fraction ``q in (0, 1]`` of top active tokens averaged per feature
           (``m_q = max(1, ceil(q * L))``).

    Returns:
        ``(B, M)`` float32 pooled activations.
    """
    if not (0.0 < q <= 1.0):
        raise ValueError(f"q must lie in (0, 1], got {q}")
    acts = per_token_acts.float()
    b_size, seq_len, feat_dim = acts.shape
    mask = content_mask.to(device=acts.device, dtype=torch.bool)
    out = torch.zeros((b_size, feat_dim), device=acts.device, dtype=torch.float32)

    for i in range(b_size):
        valid_pos = torch.nonzero(mask[i], as_tuple=False).reshape(-1)
        length = int(valid_pos.numel())
        if length == 0:
            continue
        out[i] = _pool_span(acts[i].index_select(0, valid_pos), q)
    return out


class LLMTeacherSAEEncoder:
    """Frozen CausalLM + PureTorchSAE encoder with early-exit truncation & tail NLL."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        sae: PureTorchSAE | None = None,
        *,
        hook_layer: int | None = None,
        hook_site: HookSite | None = None,
        prepend_bos: bool = True,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        length_group_size: int | None = None,
        cast_buffers: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self.length_group_size = length_group_size
        if cast_buffers:
            self.model = model.to(device=self.device, dtype=self.dtype)
        else:
            self.model = model.to(device=self.device)
            for p in self.model.parameters():
                if p.is_floating_point():
                    p.data = p.data.to(self.dtype)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                added = self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
                if added > 0 and hasattr(self.model, "resize_token_embeddings"):
                    self.model.resize_token_embeddings(len(self.tokenizer))
        self.tokenizer.padding_side = "right"

        self.prepend_bos = bool(prepend_bos)
        self.bos_token_id: int | None = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.eos_token_id
        )

        # Detect architecture family cleanly (GPT-2 vs. Gemma2/Gemma3/Llama/Qwen vs. GPT-NeoX/Pythia)
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            self._arch = "gpt2"
            self._backbone = self.model.transformer
            self._layers = self.model.transformer.h
            self._final_norm = self.model.transformer.ln_f
            self._lm_head = self.model.lm_head
        elif hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            self._arch = "llama_gemma"
            self._backbone = self.model.model
            self._layers = self.model.model.layers
            self._final_norm = self.model.model.norm
            self._lm_head = self.model.lm_head
        elif hasattr(self.model, "gpt_neox") and hasattr(self.model.gpt_neox, "layers"):
            self._arch = "gpt_neox"
            self._backbone = self.model.gpt_neox
            self._layers = self.model.gpt_neox.layers
            self._final_norm = self.model.gpt_neox.final_layer_norm
            self._lm_head = self.model.embed_out
        else:
            raise ValueError(
                f"Unsupported CausalLM architecture {type(self.model).__name__}; "
                "expected .transformer.h (GPT-2), .model.layers (Gemma/Llama/Qwen), "
                "or .gpt_neox.layers (GPT-NeoX/Pythia)."
            )

        self.num_layers = len(self._layers)
        self.d_model = int(
            getattr(
                self.model.config,
                "hidden_size",
                getattr(self.model.config, "n_embd", 0),
            )
        )
        if self.d_model <= 0:
            raise ValueError("Could not determine model hidden dimension from config.")

        # Resolve hook layer and hook site
        if hook_layer is None:
            if sae is not None and sae.metadata is not None:
                hook_layer = sae.metadata.hook_layer
            else:
                hook_layer = int(round(0.65 * self.num_layers))
        if hook_site is None:
            if sae is not None and sae.metadata is not None:
                if sae.metadata.hook_site in ("resid_pre", "resid_post"):
                    hook_site = sae.metadata.hook_site  # type: ignore[assignment]
                else:
                    raise ValueError(
                        f"LLMTeacherSAEEncoder does not support SAE hook_site={sae.metadata.hook_site!r}; "
                        "expected 'resid_pre' or 'resid_post'."
                    )
            else:
                hook_site = "resid_post"

        self.hook_layer = int(hook_layer)
        self.hook_site: HookSite = hook_site
        if not (0 <= self.hook_layer < self.num_layers):
            raise ValueError(f"hook_layer={self.hook_layer} out of range [0, {self.num_layers - 1}].")

        # Number of blocks executed BEFORE the hook point:
        #   resid_pre at layer L  -> blocks 0 .. L-1   (count = L)
        #   resid_post at layer L -> blocks 0 .. L     (count = L + 1)
        self.num_prefix_layers = self.hook_layer if self.hook_site == "resid_pre" else self.hook_layer + 1

        self.sae: PureTorchSAE | None = None
        if sae is not None:
            if sae.d_model != self.d_model:
                raise ValueError(
                    f"SAE d_model ({sae.d_model}) != LLM d_model ({self.d_model})."
                )
            # nn.Module.to() converts in place; copy first so the caller's SAE keeps its dtype and device. The weights are
            # buffers and not parameters.
            needs_cast = any(
                t.is_floating_point() and (t.dtype != self.dtype or t.device != self.device)
                for t in (*sae.parameters(), *sae.buffers())
            )
            self.sae = (copy.deepcopy(sae) if needs_cast else sae).to(device=self.device, dtype=self.dtype)
            self.sae.eval()

        self._prefix_cache: dict[str, PrefixKVCache] = {}
        # Token positions that compute_tail_nll projects onto the vocabulary at once; None projects all of them together,
        # as in the stored runs. A few hundred keep the memory of a large batch small.
        self.tail_nll_block_rows: int | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        sae: PureTorchSAE | None = None,
        *,
        hook_layer: int | None = None,
        hook_site: HookSite | None = None,
        prepend_bos: bool = True,
        device: str | torch.device = "cpu",
        cpu_bf16: bool = True,
        dtype: torch.dtype | None = None,
        local_files_only: bool = False,
        num_threads: int | None = None,
        length_group_size: int | None = None,
        cast_buffers: bool = True,
    ) -> "LLMTeacherSAEEncoder":
        """Load frozen HuggingFace CausalLM + tokenizer on CPU (Zen 5 BF16 default)."""
        if num_threads is not None:
            torch.set_num_threads(int(num_threads))
        resolved_dtype = dtype if dtype is not None else (torch.bfloat16 if cpu_bf16 else torch.float32)

        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=local_files_only
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=resolved_dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            sae=sae,
            hook_layer=hook_layer,
            hook_site=hook_site,
            prepend_bos=prepend_bos,
            device=device,
            dtype=resolved_dtype,
            length_group_size=length_group_size,
            cast_buffers=cast_buffers,
        )

    def _tokenize_prefix(self, prefix_text: str) -> list[int]:
        clean = prefix_text.rstrip()
        ids = self.tokenizer.encode(clean, add_special_tokens=False) if clean else []
        if self.prepend_bos and self.bos_token_id is not None:
            return [int(self.bos_token_id)] + [int(t) for t in ids]
        return [int(t) for t in ids]

    def _tokenize_contents(
        self,
        texts: Sequence[str],
        *,
        has_prefix: bool,
        max_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize candidate content texts cleanly without BPE boundary distortion.

        Returns ``(suffix_input_ids, suffix_attention_mask, content_mask, content_lengths)``.
        When ``has_prefix=False``, prepends BOS (if enabled) and marks BOS as
        ``content_mask=False`` (strict Trap 1A BOS exclusion).
        When ``has_prefix=True``, prepends a leading space to non-empty content so
        BPE merges cleanly after the wrapper colon/punctuation, and every non-pad
        token in the suffix belongs strictly to ``I_art(o)``.
        """
        pad_id = int(self.tokenizer.pad_token_id)
        seq_ids: list[list[int]] = []
        seq_content_masks: list[list[bool]] = []
        lengths: list[int] = []

        for raw in texts:
            text_str = str(raw)
            if has_prefix:
                formatted = (" " + text_str.lstrip()) if text_str.strip() else text_str
                c_ids = [int(t) for t in self.tokenizer.encode(formatted, add_special_tokens=False)]
                c_ids = c_ids[:max_length]
                if not c_ids:
                    seq_ids.append([pad_id])
                    seq_content_masks.append([False])
                    lengths.append(0)
                else:
                    seq_ids.append(c_ids)
                    seq_content_masks.append([True] * len(c_ids))
                    lengths.append(len(c_ids))
            else:
                c_ids = [int(t) for t in self.tokenizer.encode(text_str, add_special_tokens=False)]
                budget = max(1, max_length - (1 if (self.prepend_bos and self.bos_token_id is not None) else 0))
                c_ids = c_ids[:budget]
                is_empty = len(c_ids) == 0
                if is_empty:
                    c_ids_eff = [pad_id]
                    cm_eff = [False]
                else:
                    c_ids_eff = c_ids
                    cm_eff = [True] * len(c_ids)
                if self.prepend_bos and self.bos_token_id is not None:
                    ids_full = [int(self.bos_token_id)] + c_ids_eff
                    mask_full = [False] + cm_eff
                else:
                    ids_full = c_ids_eff
                    mask_full = cm_eff
                seq_ids.append(ids_full)
                seq_content_masks.append(mask_full)
                lengths.append(0 if is_empty else len(c_ids))

        max_s = max(len(s) for s in seq_ids)
        b_size = len(seq_ids)
        input_ids = torch.full((b_size, max_s), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((b_size, max_s), dtype=torch.long, device=self.device)
        content_mask = torch.zeros((b_size, max_s), dtype=torch.bool, device=self.device)

        for i, (ids_i, cm_i) in enumerate(zip(seq_ids, seq_content_masks)):
            n_i = len(ids_i)
            input_ids[i, :n_i] = torch.tensor(ids_i, dtype=torch.long, device=self.device)
            attn_mask[i, :n_i] = 1
            content_mask[i, :n_i] = torch.tensor(cm_i, dtype=torch.bool, device=self.device)

        lengths_t = torch.tensor(lengths, dtype=torch.long, device=self.device)
        return input_ids, attn_mask, content_mask, lengths_t

    @torch.inference_mode()
    def precompute_prefix_kv(self, prefix_text: str) -> PrefixKVCache:
        """Compute and cache full-depth prefix KV cache + boundary logit once for ``prefix_text``."""
        key = prefix_text.rstrip()
        if key in self._prefix_cache:
            return self._prefix_cache[key]

        p_ids_list = self._tokenize_prefix(key)
        if not p_ids_list:
            raise ValueError("Wrapper prefix must produce at least 1 token (including BOS).")
        prefix_ids = torch.tensor([p_ids_list], dtype=torch.long, device=self.device)
        out = self.model(input_ids=prefix_ids, use_cache=True)
        last_logit = out.logits[:, -1, :].detach().float().clone()  # (1, V)

        cache = PrefixKVCache(
            prefix_text=key,
            prefix_ids=prefix_ids,
            prefix_len=int(prefix_ids.shape[1]),
            past_key_values=out.past_key_values,
            prefix_last_logit=last_logit,
        )
        self._prefix_cache[key] = cache
        return cache

    def _prepare_inputs_and_masks(
        self,
        *,
        hidden_states: torch.Tensor,
        attention_mask_2d: torch.Tensor,
        past_key_values: DynamicCache | None,
        past_seen_tokens: int,
    ) -> dict[str, Any]:
        """Prepare causal mask(s), cache_position, position_ids, and rotary embeddings."""
        seq_len = int(hidden_states.shape[1])
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + seq_len,
            device=hidden_states.device,
            dtype=torch.long,
        )
        position_ids = cache_position.unsqueeze(0)

        if self._arch == "gpt2":
            causal_mask = create_causal_mask(
                config=self.model.config,
                input_embeds=hidden_states,
                attention_mask=attention_mask_2d,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            return {
                "cache_position": cache_position,
                "position_ids": position_ids,
                "causal_mask": causal_mask,
            }

        if self._arch == "gpt_neox":
            causal_mask = create_causal_mask(
                config=self.model.config,
                input_embeds=hidden_states,
                attention_mask=attention_mask_2d,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            pos_emb = (
                self._backbone.rotary_emb(hidden_states, position_ids)
                if hasattr(self._backbone, "rotary_emb")
                else None
            )
            return {
                "cache_position": cache_position,
                "position_ids": position_ids,
                "causal_mask": causal_mask,
                "position_embeddings_global": pos_emb,
            }

        # Llama / Gemma2 / Gemma3 family
        mask_kwargs = {
            "config": self.model.config,
            "input_embeds": hidden_states,
            "attention_mask": attention_mask_2d,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        full_mask = create_causal_mask(**mask_kwargs)
        has_sliding = hasattr(self._backbone, "rotary_emb_local") or getattr(
            self.model.config, "sliding_window", None
        ) is not None
        if has_sliding:
            sliding_mask = create_sliding_window_causal_mask(**mask_kwargs)
            causal_mask_mapping = {
                "full_attention": full_mask,
                "sliding_attention": sliding_mask,
            }
        else:
            causal_mask_mapping = {"full_attention": full_mask}

        pos_emb_global = (
            self._backbone.rotary_emb(hidden_states, position_ids)
            if hasattr(self._backbone, "rotary_emb")
            else None
        )
        pos_emb_local = (
            self._backbone.rotary_emb_local(hidden_states, position_ids)
            if hasattr(self._backbone, "rotary_emb_local")
            else None
        )
        return {
            "cache_position": cache_position,
            "position_ids": position_ids,
            "causal_mask_mapping": causal_mask_mapping,
            "position_embeddings_global": pos_emb_global,
            "position_embeddings_local": pos_emb_local,
        }

    def _embed_tokens(self, input_ids: torch.Tensor, past_seen_tokens: int) -> torch.Tensor:
        if self._arch == "gpt2":
            inputs_embeds = self._backbone.wte(input_ids)
            pos_ids = torch.arange(
                past_seen_tokens,
                past_seen_tokens + int(input_ids.shape[1]),
                device=input_ids.device,
                dtype=torch.long,
            ).unsqueeze(0)
            pos_embeds = self._backbone.wpe(pos_ids)
            return self._backbone.drop(inputs_embeds + pos_embeds)

        if self._arch == "gpt_neox":
            embeds = self._backbone.embed_in(input_ids)
            return self._backbone.emb_dropout(embeds)

        # Gemma2/3 scale embeddings inside embed_tokens (Gemma3TextScaledWordEmbedding)
        # or via hidden_size**0.5 inside Gemma2Model.forward; handle both faithfully.
        embeds = self._backbone.embed_tokens(input_ids)
        if type(self._backbone).__name__ == "Gemma2Model":
            normalizer = torch.tensor(self.d_model**0.5, dtype=embeds.dtype, device=embeds.device)
            embeds = embeds * normalizer
        return embeds

    def _run_layer_range(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
        end_layer: int,
        *,
        attention_mask_2d: torch.Tensor,
        past_key_values: DynamicCache | None,
        past_seen_tokens: int,
    ) -> torch.Tensor:
        """Run transformer layers ``[start_layer, end_layer)`` cleanly across architectures."""
        if start_layer >= end_layer:
            return hidden_states

        ctx = self._prepare_inputs_and_masks(
            hidden_states=hidden_states,
            attention_mask_2d=attention_mask_2d,
            past_key_values=past_key_values,
            past_seen_tokens=past_seen_tokens,
        )
        use_cache = past_key_values is not None

        if self._arch == "gpt2":
            h = hidden_states
            for idx in range(start_layer, end_layer):
                layer = self._layers[idx]
                out = layer(
                    h,
                    past_key_values=past_key_values,
                    cache_position=ctx["cache_position"],
                    attention_mask=ctx["causal_mask"],
                    use_cache=use_cache,
                )
                h = out[0] if isinstance(out, tuple) else out
            return h

        if self._arch == "gpt_neox":
            h = hidden_states
            pos_emb = ctx["position_embeddings_global"]
            for idx in range(start_layer, end_layer):
                layer = self._layers[idx]
                out = layer(
                    h,
                    attention_mask=ctx["causal_mask"],
                    position_ids=ctx["position_ids"],
                    layer_past=past_key_values,
                    use_cache=use_cache,
                    cache_position=ctx["cache_position"],
                    position_embeddings=pos_emb,
                )
                h = out[0] if isinstance(out, tuple) else out
            return h

        # Gemma3 / Gemma2 / Llama family
        h = hidden_states
        pos_global = ctx["position_embeddings_global"]
        pos_local = ctx["position_embeddings_local"]
        mask_map = ctx["causal_mask_mapping"]

        for idx in range(start_layer, end_layer):
            layer = self._layers[idx]
            attn_type = getattr(layer, "attention_type", "full_attention")
            layer_mask = mask_map.get(attn_type, mask_map["full_attention"])

            if pos_local is not None:
                out = layer(
                    h,
                    position_embeddings_global=pos_global,
                    position_embeddings_local=pos_local,
                    attention_mask=layer_mask,
                    position_ids=ctx["position_ids"],
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=ctx["cache_position"],
                )
            else:
                out = layer(
                    h,
                    attention_mask=layer_mask,
                    position_ids=ctx["position_ids"],
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    cache_position=ctx["cache_position"],
                    position_embeddings=pos_global,
                )
            h = out[0] if isinstance(out, tuple) else out
        return h

    def _project_logits(self, final_hidden: torch.Tensor) -> torch.Tensor:
        normed = self._final_norm(final_hidden)
        logits = self._lm_head(normed)
        softcap = getattr(self.model.config, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) > 0.0:
            logits = logits / float(softcap)
            logits = torch.tanh(logits)
            logits = logits * float(softcap)
        return logits

    def _token_losses(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy of ``targets`` ``(N,)`` under the logits of ``hidden`` ``(N, d_model)``, in blocks of rows."""
        rows = self.tail_nll_block_rows or max(1, int(hidden.shape[0]))
        blocks = zip(hidden.split(rows), targets.split(rows))
        return torch.cat([F.cross_entropy(self._project_logits(h).float(), t, reduction="none") for h, t in blocks])

    @torch.inference_mode()
    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        prefix_kv: PrefixKVCache | None = None,
        concept_idx: torch.Tensor | None = None,
        top_q: float = 0.20,
        max_length: int = 128,
        return_hidden_at_hook: bool = False,
        return_dark_matter: bool = False,
        run_sae: bool = True,
        return_token_acts: bool = False,
    ) -> TeacherEncodedBatch:
        """Encode ``texts`` via early-exit truncated LLM + PureTorchSAE.

        Only runs blocks ``0 .. num_prefix_layers - 1``; skips all tail blocks and
        ``lm_head``! Set ``return_hidden_at_hook=True`` to pass selected Top-K
        candidates into ``compute_tail_nll()`` without recomputing early layers.
        """
        text_list = [str(t) for t in texts]
        if not text_list:
            raise ValueError("texts must be non-empty.")

        group = self.length_group_size
        if group and len(text_list) > group and not return_token_acts:  # token activations need one batch
            return self._encode_in_length_groups(
                text_list, group, prefix_kv=prefix_kv, concept_idx=concept_idx, top_q=top_q, max_length=max_length,
                return_hidden_at_hook=return_hidden_at_hook, return_dark_matter=return_dark_matter, run_sae=run_sae,
                return_token_acts=return_token_acts,
            )

        has_prefix = prefix_kv is not None
        suffix_ids, suffix_attn, content_mask, content_lengths = self._tokenize_contents(
            text_list, has_prefix=has_prefix, max_length=max_length
        )
        b_size = int(suffix_ids.shape[0])

        if prefix_kv is not None:
            past_seen = prefix_kv.prefix_len
            pkv_work = _clone_cache_for_batch(prefix_kv.past_key_values, b_size, range(self.num_prefix_layers))
            prefix_ones = torch.ones((b_size, past_seen), dtype=suffix_attn.dtype, device=self.device)
            full_attn_mask = torch.cat([prefix_ones, suffix_attn], dim=1)
        else:
            past_seen = 0
            pkv_work = None
            full_attn_mask = suffix_attn

        hidden = self._embed_tokens(suffix_ids, past_seen_tokens=past_seen)
        hidden_at_hook = self._run_layer_range(
            hidden,
            0,
            self.num_prefix_layers,
            attention_mask_2d=full_attn_mask,
            past_key_values=pkv_work,
            past_seen_tokens=past_seen,
        )

        # Mean-pool content residual h^(l)(o) strictly over content_mask (excludes BOS & prefix)
        mask_f = content_mask.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        pooled_residual = (hidden_at_hook.float() * mask_f).sum(dim=1) / denom  # (B, d_model)

        sae_pooled: torch.Tensor | None = None
        dark_matter: torch.Tensor | None = None
        token_acts: torch.Tensor | None = None
        if self.sae is not None and run_sae:
            b_sz, s_len = int(content_mask.shape[0]), int(content_mask.shape[1])
            valid_mask = content_mask.to(device=hidden_at_hook.device, dtype=torch.bool)
            has_valid = bool(valid_mask.any().item())
            if has_valid:
                # Mask out padding/BOS tokens BEFORE SAE encode/decode to eliminate wasted compute!
                h_valid = hidden_at_hook[valid_mask]  # (N_valid, d_model)
                if concept_idx is not None:
                    acts_valid = self.sae.encode_concepts(h_valid, concept_idx)
                else:
                    acts_valid = self.sae.encode(h_valid, concept_idx=None)
                sae_pooled = _pool_packed(acts_valid, valid_mask.sum(dim=1).tolist(), top_q)
                if return_token_acts:
                    token_acts = acts_valid.detach().cpu()
            else:
                m_dim = int(len(concept_idx)) if concept_idx is not None else self.sae.d_sae
                sae_pooled = torch.zeros((b_sz, m_dim), device=hidden_at_hook.device, dtype=torch.float32)

            if return_dark_matter:
                dark_matter = torch.zeros(
                    (b_sz,), device=hidden_at_hook.device, dtype=torch.float32
                )
                if has_valid:
                    if concept_idx is None and self.sae.W_dec is not None:
                        # Reuse already-computed full-dictionary acts_valid instead of double-encoding
                        h_proc_valid = self.sae.preprocess_input(h_valid)
                        h_hat_valid = self.sae.decode(acts_valid)
                        err_norm = torch.linalg.vector_norm((h_proc_valid - h_hat_valid).float(), dim=-1)
                        ref_norm = torch.linalg.vector_norm(h_proc_valid.float(), dim=-1).clamp_min(1e-8)
                        dm_valid = err_norm / ref_norm
                    else:
                        dm_valid = self.sae.dark_matter_ratio(h_valid)
                    row_ids = torch.nonzero(valid_mask, as_tuple=False)[:, 0].to(dm_valid.device)
                    dm_sum = torch.zeros((b_sz,), device=dm_valid.device, dtype=torch.float32)
                    dm_cnt = torch.zeros((b_sz,), device=dm_valid.device, dtype=torch.float32)
                    dm_sum.index_add_(0, row_ids, dm_valid.float())
                    dm_cnt.index_add_(0, row_ids, torch.ones_like(dm_valid, dtype=torch.float32))
                    dark_matter = dm_sum / dm_cnt.clamp_min(1.0)

        return TeacherEncodedBatch(
            texts=text_list,
            pooled_residual=pooled_residual.detach().cpu(),
            sae_pooled=sae_pooled.detach().cpu() if sae_pooled is not None else None,
            content_lengths=content_lengths.detach().cpu(),
            dark_matter=dark_matter.detach().cpu() if dark_matter is not None else None,
            suffix_input_ids=suffix_ids.detach().cpu(),
            suffix_attention_mask=suffix_attn.detach().cpu(),
            content_mask=content_mask.detach().cpu(),
            hidden_at_hook=hidden_at_hook.detach() if return_hidden_at_hook else None,
            prefix_kv=prefix_kv,
            token_acts=token_acts,
        )

    def _encode_in_length_groups(self, texts: list[str], group: int, **kwargs: Any) -> TeacherEncodedBatch:
        """``encode_batch`` on groups of ``group`` texts sorted by length, put back in the order given and padded."""
        kwargs.pop("return_token_acts")
        lengths = [len(self.tokenizer.encode(t, add_special_tokens=False)) for t in texts]
        order = sorted(range(len(texts)), key=lambda i: (lengths[i], i))
        parts = [self.encode_batch([texts[i] for i in order[s : s + group]], **kwargs) for s in range(0, len(order), group)]
        back = torch.argsort(torch.tensor(order))
        width = max(int(p.suffix_input_ids.shape[1]) for p in parts)

        def _join(name: str, fill: float = 0) -> torch.Tensor | None:
            values = [getattr(p, name) for p in parts]
            if values[0] is None:
                return None
            if name in ("suffix_input_ids", "suffix_attention_mask", "content_mask", "hidden_at_hook"):
                values = [F.pad(v, (0, 0) * (v.dim() - 2) + (0, width - v.shape[1]), value=fill) for v in values]
            joined = torch.cat(values, dim=0)
            return joined.index_select(0, back.to(joined.device))

        pad_id = int(self.tokenizer.pad_token_id)
        return TeacherEncodedBatch(
            texts=texts,
            pooled_residual=_join("pooled_residual"),
            sae_pooled=_join("sae_pooled"),
            content_lengths=_join("content_lengths"),
            dark_matter=_join("dark_matter"),
            suffix_input_ids=_join("suffix_input_ids", pad_id),
            suffix_attention_mask=_join("suffix_attention_mask"),
            content_mask=_join("content_mask", False),
            hidden_at_hook=_join("hidden_at_hook"),
            prefix_kv=kwargs["prefix_kv"],
        )

    @torch.inference_mode()
    def compute_tail_nll(
        self,
        encoded: TeacherEncodedBatch,
        indices: Sequence[int] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact full-depth per-token content NLL via Tail-Continuation.

        Feeds the already-computed ``encoded.hidden_at_hook`` (for all or Top-K
        ``indices``) ONLY through tail blocks ``num_prefix_layers .. L-1``, final
        norm, and ``lm_head`` — zero redundant ``0 .. num_prefix_layers - 1`` compute!
        """
        if encoded.hidden_at_hook is None:
            raise ValueError(
                "compute_tail_nll requires encode_batch(..., return_hidden_at_hook=True)."
            )

        if indices is not None:
            idx_cpu = (
                indices.detach().to(device="cpu", dtype=torch.long)
                if isinstance(indices, torch.Tensor)
                else torch.as_tensor(list(indices), dtype=torch.long, device="cpu")
            )
            h_hook = encoded.hidden_at_hook.index_select(0, idx_cpu.to(encoded.hidden_at_hook.device))
            suf_ids = encoded.suffix_input_ids.index_select(0, idx_cpu).to(self.device)
            suf_attn = encoded.suffix_attention_mask.index_select(0, idx_cpu).to(self.device)
            c_mask = encoded.content_mask.index_select(0, idx_cpu).to(self.device)
        else:
            h_hook = encoded.hidden_at_hook
            suf_ids = encoded.suffix_input_ids.to(self.device)
            suf_attn = encoded.suffix_attention_mask.to(self.device)
            c_mask = encoded.content_mask.to(self.device)

        h_hook = h_hook.to(device=self.device, dtype=self.dtype)
        k_cand, seq_len, _ = h_hook.shape

        if encoded.prefix_kv is not None:
            past_seen = encoded.prefix_kv.prefix_len
            pkv_work = _clone_cache_for_batch(
                encoded.prefix_kv.past_key_values, k_cand, range(self.num_prefix_layers, self.num_layers)
            )
            prefix_ones = torch.ones((k_cand, past_seen), dtype=suf_attn.dtype, device=self.device)
            full_attn = torch.cat([prefix_ones, suf_attn], dim=1)
        else:
            past_seen = 0
            pkv_work = None
            full_attn = suf_attn

        tail_hidden = self._run_layer_range(
            h_hook,
            self.num_prefix_layers,
            self.num_layers,
            attention_mask_2d=full_attn,
            past_key_values=pkv_work,
            past_seen_tokens=past_seen,
        )

        # Project lm_head ONLY on valid predicted positions (skips all padding tokens!)
        nll = torch.zeros((k_cand,), dtype=torch.float32, device=self.device)
        if encoded.prefix_kv is not None:
            # Position 0 of suffix is predicted by cached prefix_last_logit (zero lm_head cost!)
            first_logit = encoded.prefix_kv.prefix_last_logit.to(device=self.device, dtype=torch.float32)  # (1, V)
            first_logp = F.log_softmax(first_logit, dim=-1).squeeze(0)  # (V,)
            tok0_loss = -first_logp.index_select(0, suf_ids[:, 0])  # (K,)
            m0 = c_mask[:, 0].float()
            loss_sum = tok0_loss * m0
            tok_cnt = m0.clone()

            if seq_len > 1:
                sub_mask = c_mask[:, 1:]  # (K, S-1)
                if bool(sub_mask.any().item()):
                    # hidden position t predicts target token t+1
                    src_h = tail_hidden[:, :-1, :][sub_mask]  # (N_valid, d_model)
                    src_tgt = suf_ids[:, 1:][sub_mask]  # (N_valid,)
                    src_loss = self._token_losses(src_h, src_tgt)  # (N_valid,)
                    row_ids = torch.nonzero(sub_mask, as_tuple=False)[:, 0]
                    loss_sum.index_add_(0, row_ids, src_loss)
                    tok_cnt.index_add_(0, row_ids, torch.ones_like(src_loss))

            nll = loss_sum / tok_cnt.clamp_min(1.0)
            return nll.detach().cpu()

        # Unwrapped sequence: tail_hidden[:, :-1] predicts suf_ids[:, 1:]
        if seq_len < 2:
            return nll.detach().cpu()
        sub_mask = c_mask[:, 1:]
        if not bool(sub_mask.any().item()):
            return nll.detach().cpu()
        src_h = tail_hidden[:, :-1, :][sub_mask]
        src_tgt = suf_ids[:, 1:][sub_mask]
        src_loss = self._token_losses(src_h, src_tgt)
        row_ids = torch.nonzero(sub_mask, as_tuple=False)[:, 0]
        loss_sum = torch.zeros((k_cand,), dtype=torch.float32, device=self.device)
        tok_cnt = torch.zeros((k_cand,), dtype=torch.float32, device=self.device)
        loss_sum.index_add_(0, row_ids, src_loss)
        tok_cnt.index_add_(0, row_ids, torch.ones_like(src_loss))
        nll = loss_sum / tok_cnt.clamp_min(1.0)
        return nll.detach().cpu()

    @torch.inference_mode()
    def compute_full_reference(
        self,
        texts: Sequence[str],
        *,
        prefix_text: str | None = None,
        max_length: int = 128,
    ) -> dict[str, torch.Tensor]:
        """Run unmodified full-depth ``self.model(...)`` for exact KV-cache & Tail-NLL parity tests."""
        text_list = [str(t) for t in texts]
        has_prefix = prefix_text is not None
        suf_ids, suf_attn, c_mask, _ = self._tokenize_contents(
            text_list, has_prefix=has_prefix, max_length=max_length
        )
        b_size = int(suf_ids.shape[0])

        if prefix_text is not None:
            p_ids = torch.tensor(
                [self._tokenize_prefix(prefix_text)], dtype=torch.long, device=self.device
            ).expand(b_size, -1)
            p_len = int(p_ids.shape[1])
            full_ids = torch.cat([p_ids, suf_ids], dim=1)
            full_attn = torch.cat(
                [torch.ones((b_size, p_len), dtype=suf_attn.dtype, device=self.device), suf_attn],
                dim=1,
            )
            full_cmask = torch.cat(
                [torch.zeros((b_size, p_len), dtype=torch.bool, device=self.device), c_mask],
                dim=1,
            )
        else:
            p_len = 0
            full_ids = suf_ids
            full_attn = suf_attn
            full_cmask = c_mask

        out = self.model(
            input_ids=full_ids,
            attention_mask=full_attn,
            output_hidden_states=True,
            use_cache=False,
        )
        # hidden_states[0] is embeddings, hidden_states[k] is output after k blocks (input to block k)
        hook_full = out.hidden_states[self.num_prefix_layers]
        hook_suffix = hook_full[:, p_len:, :]

        mask_f = c_mask.unsqueeze(-1).float()
        pooled = (hook_suffix.float() * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

        logits = out.logits.float()
        pred_logits = logits[:, :-1, :]
        targets = full_ids[:, 1:]
        target_mask = full_cmask[:, 1:]
        vocab_size = int(pred_logits.shape[-1])
        tok_loss = F.cross_entropy(
            pred_logits.reshape(-1, vocab_size),
            targets.reshape(-1),
            reduction="none",
        ).reshape(b_size, -1)
        t_mask_f = target_mask.float()
        nll = (tok_loss * t_mask_f).sum(dim=1) / t_mask_f.sum(dim=1).clamp_min(1.0)

        return {
            "hidden_at_hook_suffix": hook_suffix.detach().cpu(),
            "pooled_residual": pooled.detach().cpu(),
            "nll": nll.detach().cpu(),
        }

    @torch.inference_mode()
    def logit_lens_top_tokens(
        self,
        decoder_vectors: torch.Tensor,
        top_k: int = 10,
        batch_size: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project SAE decoder vectors ``[K, d_model]`` through final norm + ``lm_head`` (Arad 2025).

        Returns ``(top_token_ids [K, top_k], top_logits [K, top_k])`` on CPU.
        """
        vecs = decoder_vectors.to(device=self.device, dtype=self.dtype)
        n = int(vecs.shape[0])
        ids_out: list[torch.Tensor] = []
        vals_out: list[torch.Tensor] = []

        for start in range(0, n, batch_size):
            chunk = vecs[start : start + batch_size]
            logits = self._project_logits(chunk).float()
            vals, ids = torch.topk(logits, k=top_k, dim=-1)
            ids_out.append(ids.cpu())
            vals_out.append(vals.cpu())

        return torch.cat(ids_out, dim=0), torch.cat(vals_out, dim=0)

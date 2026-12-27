"""Cached-Prefix Frozen Transformer Tail Runner for Paper 3 UFR Adapter Grafting.

Provides a unified, bit-exact cached-prefix tail execution and live KV-cache
generation engine across:
  - ``google/gemma-3-1b-pt`` (``L17 -> L18..L25``, dual global+local RoPE,
    per-layer ``sliding_attention`` / ``full_attention`` masks, deeper ``L22``)
  - ``google/gemma-2-2b`` (``L20 -> L21..L25``, sliding/full masks, embedding
    ``sqrt(d_model)`` normalizer, ``final_logit_softcapping=30.0``, deeper ``L24``)
  - ``openai-community/gpt2`` (``L8 -> L9..L11`` or ``L8..L11``, learned pos emb,
    full causal mask, deeper ``L10``)

Non-negotiable systems invariants (``00_MASTER_PLAN.md`` Trap 5 & ``04_`` §1.3):
  1. Prefix activations ``H^(l)``, reference logits/probabilities, and masks are
     STRICTLY cached under ``torch.no_grad()`` (NEVER ``torch.inference_mode()``!)
     so live end-to-end autograd through frozen tail layers never raises
     ``RuntimeError: Inference tensors cannot be saved for backward``.
  2. Strict BOS exclusion: ``content_mask`` / ``graft_mask`` marks BOS and padding
     tokens as ``False`` identically across both right-padded cached-prefix batches
     and left-padded KV-cache autoregressive generation.
  3. Exact last-``k`` ``lm_head`` slicing (both contiguous trailing slice and
     valid-end gather) skips redundant full-vocab projections for ``4.1x-6.5x``
     CPU speedup while preserving ``0.000e+00`` FP32 parity against full forward.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

HookSite = Literal["resid_pre", "resid_post"]


_NON_BATCH_TAIL_CTX_KEYS: frozenset[str] = frozenset(
    {
        "cache_position",
        "position_ids",
        "position_embeddings_global",
        "position_embeddings_local",
    }
)


def _slice_nested_batch(obj: Any, idx: torch.Tensor, batch_size: int) -> Any:
    """Slice batch-axis tensors along dim 0 while explicitly exempting 1D/sequence-axis keys."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        # Only slice tensors with ndim >= 2 whose leading dimension is the batch axis
        # (1D tensors such as cache_position [S] are sequence-indexed and must NEVER be batch-sliced!).
        if obj.ndim >= 2 and int(obj.shape[0]) == batch_size:
            return obj.index_select(0, idx.to(obj.device))
        return obj
    if isinstance(obj, tuple):
        return tuple(_slice_nested_batch(x, idx, batch_size) for x in obj)
    if isinstance(obj, list):
        return [_slice_nested_batch(x, idx, batch_size) for x in obj]
    if isinstance(obj, dict):
        return {
            k: (v if k in _NON_BATCH_TAIL_CTX_KEYS else _slice_nested_batch(v, idx, batch_size))
            for k, v in obj.items()
        }
    return obj


@dataclass
class CachedPrefixBatch:
    """Prefix cache built strictly under ``torch.no_grad()`` (autograd-safe!)."""

    input_ids: torch.Tensor  # (B, S) int64
    attention_mask: torch.Tensor  # (B, S) int64
    content_mask: torch.Tensor  # (B, S) bool (strictly False at BOS and pad!)
    hidden_at_hook: torch.Tensor  # (B, S, d_model) model dtype, normal tensor (no inference_mode)
    h_norm: torch.Tensor  # (B, S, 1) float32 frozen ||h_t^(l)||_2 independent of theta_g
    seq_lengths: torch.Tensor  # (B,) int64 number of non-pad tokens per row
    tail_ctx: dict[str, Any] = field(default_factory=dict)
    base_logits: torch.Tensor | None = None  # (B, K_or_S, V) float32
    base_log_probs: torch.Tensor | None = None  # (B, K_or_S, V) float32
    _base_probs: torch.Tensor | None = field(default=None, repr=False)
    base_deeper_hidden: torch.Tensor | None = None  # (B, S, d_model) model dtype
    base_last_k: int | None = None
    base_gather_valid_last_k: bool = False
    valid_last_k_indices: torch.Tensor | None = None  # (B, k) int64
    valid_last_k_mask: torch.Tensor | None = None  # (B, k) bool
    texts: list[str] | None = None

    @property
    def base_probs(self) -> torch.Tensor | None:
        """Return stored ``base_probs`` if cached, else compute lazily from ``base_log_probs`` (LG-19)."""
        if self._base_probs is not None:
            return self._base_probs
        if self.base_log_probs is not None:
            with torch.no_grad():
                return self.base_log_probs.detach().exp()
        return None

    @base_probs.setter
    def base_probs(self, value: torch.Tensor | None) -> None:
        self._base_probs = value

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def graft_mask(self) -> torch.Tensor:
        """Alias for ``content_mask`` (non-BOS, non-pad positions eligible for grafting)."""
        return self.content_mask

    def slice_batch(self, indices: Sequence[int] | torch.Tensor) -> "CachedPrefixBatch":
        """Return a sliced sub-batch preserving normal (non-inference) tensors."""
        idx = (
            indices.to(dtype=torch.long)
            if isinstance(indices, torch.Tensor)
            else torch.tensor(list(indices), dtype=torch.long)
        )
        b = self.batch_size
        dev = self.input_ids.device
        idx_dev = idx.to(dev)
        sliced_texts = [self.texts[int(i)] for i in idx.tolist()] if self.texts is not None else None
        return CachedPrefixBatch(
            input_ids=self.input_ids.index_select(0, idx_dev),
            attention_mask=self.attention_mask.index_select(0, idx_dev),
            content_mask=self.content_mask.index_select(0, idx_dev),
            hidden_at_hook=self.hidden_at_hook.index_select(0, idx_dev),
            h_norm=self.h_norm.index_select(0, idx_dev),
            seq_lengths=self.seq_lengths.index_select(0, idx_dev),
            tail_ctx=_slice_nested_batch(self.tail_ctx, idx_dev, b),
            base_logits=self.base_logits.index_select(0, idx_dev) if self.base_logits is not None else None,
            base_log_probs=(
                self.base_log_probs.index_select(0, idx_dev) if self.base_log_probs is not None else None
            ),
            _base_probs=self._base_probs.index_select(0, idx_dev) if self._base_probs is not None else None,
            base_deeper_hidden=(
                self.base_deeper_hidden.index_select(0, idx_dev)
                if self.base_deeper_hidden is not None
                else None
            ),
            base_last_k=self.base_last_k,
            base_gather_valid_last_k=self.base_gather_valid_last_k,
            valid_last_k_indices=(
                self.valid_last_k_indices.index_select(0, idx_dev)
                if self.valid_last_k_indices is not None
                else None
            ),
            valid_last_k_mask=(
                self.valid_last_k_mask.index_select(0, idx_dev)
                if self.valid_last_k_mask is not None
                else None
            ),
            texts=sliced_texts,
        )


@dataclass
class TailForwardOutput:
    """Outputs of ``CachedTailRunner.forward_tail``."""

    logits: torch.Tensor  # (B, k_or_S, V) model dtype or float32
    deeper_hidden: torch.Tensor | None = None  # (B, S, d_model) at return_layer_idx
    final_hidden: torch.Tensor | None = None  # (B, S, d_model) pre-norm after final block
    sliced_positions: torch.Tensor | None = None  # (B, k) int64 if gather_valid_last_k
    sliced_mask: torch.Tensor | None = None  # (B, k) bool if gather_valid_last_k


# Report line of a run with ``exact=True``. ``run_p3_phase0_sanity.py`` has no such option.
EXACT_MODEL_NOTE = (
    "- Language model: the released one (`experiment.exact_model`: attention soft cap where the model has one, rotary frequencies in float32). "
    "The Phase 0 artifacts it uses (whitening, atoms, `rho_cal`) were made with the loader of the registered runs, which has neither."
)


class CachedTailRunner:
    """Unified cached-prefix frozen tail runner for Gemma-3, Gemma-2, and GPT-2.

    All base model parameters are frozen (``requires_grad_(False)``), while
    gradients flow cleanly through frozen tail blocks into grafted layer-``l``
    residual perturbations ``H_grafted = H^(l) + Delta h^(l)`` (or tail LoRA
    wrappers attached to ``self._layers[num_prefix_layers:]``).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        hook_layer: int | None = None,
        hook_site: HookSite = "resid_post",
        deeper_layer: int | None = None,
        prepend_bos: bool = True,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        keep_rotary_dtype: bool = False,
    ) -> None:
        """Freeze ``model`` and convert it to ``dtype``.

        The conversion also reaches the inverse frequencies of the rotary embeddings, which Transformers keeps in float32
        in a bfloat16 model; the rotation angles are then off by up to about 0.06 rad at token offset 40 (registered).
        ``keep_rotary_dtype`` leaves them as they were loaded.
        """
        self.device = torch.device(device)
        if dtype is None:
            first_param = next(model.parameters(), None)
            self.dtype = first_param.dtype if first_param is not None else torch.float32
        else:
            self.dtype = dtype

        rotary = {n: b for n, b in model.named_buffers() if n.endswith("inv_freq")} if keep_rotary_dtype else {}
        self.model = model.to(device=self.device, dtype=self.dtype)
        for name, freq in rotary.items():
            owner, _, attr = name.rpartition(".")
            setattr(self.model.get_submodule(owner), attr, freq.to(device=self.device))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        self.prepend_bos = bool(prepend_bos)
        self.bos_token_id: int | None = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.eos_token_id
        )

        # Architecture detection (matches LLMTeacherSAEEncoder exactly)
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            self._arch = "gpt2"
            self._backbone = self.model.transformer
            self._layers = self.model.transformer.h
            self._final_norm = self.model.transformer.ln_f
        elif hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            self._arch = "llama_gemma"
            self._backbone = self.model.model
            self._layers = self.model.model.layers
            self._final_norm = self.model.model.norm
        else:
            raise ValueError(
                f"Unsupported CausalLM architecture {type(self.model).__name__}; "
                "expected .transformer.h (GPT-2) or .model.layers (Gemma/Llama)."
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

        self.vocab_size = int(
            getattr(self.model.config, "vocab_size", int(self.model.lm_head.weight.shape[0]))
        )
        self.model_type = str(getattr(self.model.config, "model_type", type(self.model).__name__)).lower()
        self.final_logit_softcapping: float | None = getattr(
            self.model.config, "final_logit_softcapping", None
        )

        # Default hook layers matching Paper 3 locked specs
        if hook_layer is None:
            if "gemma3" in self.model_type and self.num_layers == 26:
                hook_layer = 17
            elif "gemma2" in self.model_type and self.num_layers == 26:
                hook_layer = 20
            elif self._arch == "gpt2" and self.num_layers == 12:
                hook_layer = 8
            else:
                hook_layer = max(0, min(self.num_layers - 2, int(round(0.65 * self.num_layers))))

        self.hook_layer = int(hook_layer)
        self.hook_site: HookSite = hook_site
        if self.hook_site not in ("resid_pre", "resid_post"):
            raise ValueError(f"hook_site must be 'resid_pre' or 'resid_post', got {hook_site!r}.")
        if not (0 <= self.hook_layer < self.num_layers):
            raise ValueError(f"hook_layer={self.hook_layer} out of range [0, {self.num_layers - 1}].")

        # Blocks [0 .. num_prefix_layers - 1] form the cached prefix;
        # Blocks [num_prefix_layers .. num_layers - 1] form the live tail.
        self.num_prefix_layers = self.hook_layer if self.hook_site == "resid_pre" else self.hook_layer + 1
        self.num_tail_layers = self.num_layers - self.num_prefix_layers

        if deeper_layer is None:
            if "gemma3" in self.model_type and self.num_layers == 26 and self.hook_layer == 17:
                deeper_layer = 22
            elif "gemma2" in self.model_type and self.num_layers == 26 and self.hook_layer == 20:
                deeper_layer = 24
            elif self._arch == "gpt2" and self.num_layers == 12 and self.hook_layer == 8:
                deeper_layer = 10
            else:
                deeper_layer = min(
                    self.num_layers - 1,
                    self.num_prefix_layers + max(0, (self.num_layers - 1 - self.num_prefix_layers) // 2),
                )
        self.deeper_layer = int(deeper_layer)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        hook_layer: int | None = None,
        hook_site: HookSite = "resid_post",
        deeper_layer: int | None = None,
        prepend_bos: bool = True,
        device: str | torch.device = "cpu",
        cpu_bf16: bool = True,
        dtype: torch.dtype | None = None,
        local_files_only: bool = True,
        num_threads: int | None = None,
        exact: bool = False,
        attn_implementation: str | None = None,
        keep_rotary_dtype: bool | None = None,
    ) -> "CachedTailRunner":
        """Load a locally cached frozen HuggingFace CausalLM into ``CachedTailRunner``.

        The stored runs use SDPA attention, which leaves out the soft cap that Gemma-2 places on its attention logits
        (``attn_logit_softcapping``), and convert the rotary frequencies to the model's dtype. ``exact=True`` computes the
        released model: eager attention where the configuration has that cap, and rotary frequencies in float32.
        ``attn_implementation`` and ``keep_rotary_dtype`` set the two parts one by one.
        """
        if num_threads is not None:
            torch.set_num_threads(int(num_threads))
        resolved_dtype = dtype if dtype is not None else (torch.bfloat16 if cpu_bf16 else torch.float32)

        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=local_files_only
        )
        if attn_implementation is None:
            capped = exact and getattr(AutoConfig.from_pretrained(model_name_or_path, local_files_only=local_files_only), "attn_logit_softcapping", None)
            attn_implementation = "eager" if capped else "sdpa"
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            dtype=resolved_dtype,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            hook_layer=hook_layer,
            hook_site=hook_site,
            deeper_layer=deeper_layer,
            prepend_bos=prepend_bos,
            device=device,
            dtype=resolved_dtype,
            keep_rotary_dtype=exact if keep_rotary_dtype is None else bool(keep_rotary_dtype),
        )

    @property
    def tail_layers(self) -> list[nn.Module]:
        """Return list of tail transformer blocks ``[num_prefix_layers .. L-1]``."""
        return [self._layers[i] for i in range(self.num_prefix_layers, self.num_layers)]

    # -----------------------------------------------------------------------
    # Tokenization (Right-Padded for Prefix Cache; Left-Padded for Generation)
    # -----------------------------------------------------------------------

    def tokenize_prompts(
        self,
        texts: Sequence[str],
        *,
        max_length: int = 64,
        padding_side: Literal["right", "left"] = "right",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize ``texts`` returning ``(input_ids, attention_mask, content_mask)``.

        Strictly enforces BOS exclusion: when ``self.prepend_bos`` is True and
        ``bos_token_id`` exists, BOS is prepended and its mask entry in
        ``content_mask`` is strictly ``False`` (Math Trap T1).
        """
        pad_id = int(self.tokenizer.pad_token_id)
        use_bos = bool(self.prepend_bos and self.bos_token_id is not None)
        budget = max(1, int(max_length) - (1 if use_bos else 0))

        seq_ids: list[list[int]] = []
        seq_cmask: list[list[bool]] = []
        for raw in texts:
            c_ids = [int(t) for t in self.tokenizer.encode(str(raw), add_special_tokens=False)][:budget]
            if not c_ids:
                c_ids = [pad_id]
            if use_bos:
                assert self.bos_token_id is not None
                seq_ids.append([int(self.bos_token_id)] + c_ids)
                seq_cmask.append([False] + [True] * len(c_ids))
            else:
                seq_ids.append(c_ids)
                seq_cmask.append([True] * len(c_ids))

        max_s = max(len(s) for s in seq_ids)
        b_size = len(seq_ids)
        input_ids = torch.full((b_size, max_s), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((b_size, max_s), dtype=torch.long, device=self.device)
        content_mask = torch.zeros((b_size, max_s), dtype=torch.bool, device=self.device)

        for i, (ids_i, cm_i) in enumerate(zip(seq_ids, seq_cmask)):
            n_i = len(ids_i)
            if padding_side == "right":
                input_ids[i, :n_i] = torch.tensor(ids_i, dtype=torch.long, device=self.device)
                attn_mask[i, :n_i] = 1
                content_mask[i, :n_i] = torch.tensor(cm_i, dtype=torch.bool, device=self.device)
            else:
                off = max_s - n_i
                input_ids[i, off:] = torch.tensor(ids_i, dtype=torch.long, device=self.device)
                attn_mask[i, off:] = 1
                content_mask[i, off:] = torch.tensor(cm_i, dtype=torch.bool, device=self.device)

        return input_ids, attn_mask, content_mask

    def tokenize_prompt_and_continuation(
        self,
        prompts: Sequence[str],
        continuations: Sequence[str],
        *,
        max_length: int = 64,
        max_target_tokens: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokenize ``(prompt, continuation)`` pairs for exact last-``k`` target scoring.

        Returns:
            ``(input_ids, attention_mask, content_mask, target_pred_positions, target_valid_mask)``
            where ``target_pred_positions`` ``(B, k)`` holds the logit positions ``t``
            whose next token is ``input_ids[b, t + 1]`` belonging to ``continuation``.
        """
        if len(prompts) != len(continuations):
            raise ValueError(
                f"prompts ({len(prompts)}) and continuations ({len(continuations)}) must match."
            )
        pad_id = int(self.tokenizer.pad_token_id)
        use_bos = bool(self.prepend_bos and self.bos_token_id is not None)
        k = max(1, int(max_target_tokens))

        seq_ids: list[list[int]] = []
        seq_cmask: list[list[bool]] = []
        pred_pos_rows: list[list[int]] = []
        pred_valid_rows: list[list[bool]] = []

        for prm, cont in zip(prompts, continuations):
            p_ids = [int(t) for t in self.tokenizer.encode(str(prm).rstrip(), add_special_tokens=False)]
            c_str = str(cont)
            if c_str and not c_str[0].isspace():
                c_str = " " + c_str
            c_ids = [int(t) for t in self.tokenizer.encode(c_str, add_special_tokens=False)][:k]
            if not c_ids:
                c_ids = [int(self.tokenizer.eos_token_id or pad_id)]

            max_p = max(1, int(max_length) - len(c_ids) - (1 if use_bos else 0))
            p_ids = p_ids[:max_p]
            if not p_ids:
                p_ids = [pad_id]

            if use_bos:
                assert self.bos_token_id is not None
                full = [int(self.bos_token_id)] + p_ids + c_ids
                cm = [False] + [True] * (len(p_ids) + len(c_ids))
                p_end = 1 + len(p_ids)
            else:
                full = p_ids + c_ids
                cm = [True] * (len(p_ids) + len(c_ids))
                p_end = len(p_ids)

            # Position p_end - 1 predicts c_ids[0], ..., position p_end + len(c_ids) - 2 predicts c_ids[-1]
            p_pos = [p_end - 1 + j for j in range(len(c_ids))]
            p_val = [True] * len(c_ids)
            while len(p_pos) < k:
                p_pos.append(p_pos[-1])
                p_val.append(False)

            seq_ids.append(full)
            seq_cmask.append(cm)
            pred_pos_rows.append(p_pos)
            pred_valid_rows.append(p_val)

        max_s = max(len(s) for s in seq_ids)
        b_size = len(seq_ids)
        input_ids = torch.full((b_size, max_s), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((b_size, max_s), dtype=torch.long, device=self.device)
        content_mask = torch.zeros((b_size, max_s), dtype=torch.bool, device=self.device)
        for i, (ids_i, cm_i) in enumerate(zip(seq_ids, seq_cmask)):
            n_i = len(ids_i)
            input_ids[i, :n_i] = torch.tensor(ids_i, dtype=torch.long, device=self.device)
            attn_mask[i, :n_i] = 1
            content_mask[i, :n_i] = torch.tensor(cm_i, dtype=torch.bool, device=self.device)

        pred_positions = torch.tensor(pred_pos_rows, dtype=torch.long, device=self.device)
        pred_valid = torch.tensor(pred_valid_rows, dtype=torch.bool, device=self.device)
        return input_ids, attn_mask, content_mask, pred_positions, pred_valid

    # -----------------------------------------------------------------------
    # Internal Backbone Helpers (Gemma-3 Dual RoPE, Gemma-2 Softcap, GPT-2)
    # -----------------------------------------------------------------------

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._arch == "gpt2":
            inputs_embeds = self._backbone.wte(input_ids)
            pos_ids = torch.arange(
                0, int(input_ids.shape[1]), device=input_ids.device, dtype=torch.long
            ).unsqueeze(0)
            pos_embeds = self._backbone.wpe(pos_ids)
            return self._backbone.drop(inputs_embeds + pos_embeds)

        embeds = self._backbone.embed_tokens(input_ids)
        if type(self._backbone).__name__ == "Gemma2Model":
            normalizer = torch.tensor(self.d_model**0.5, dtype=embeds.dtype, device=embeds.device)
            embeds = embeds * normalizer
        return embeds

    @torch.no_grad()
    def _build_layer_ctx(
        self,
        hidden_states: torch.Tensor,
        attention_mask_2d: torch.Tensor,
    ) -> dict[str, Any]:
        """Build cached causal/sliding masks and RoPE embeddings strictly under ``no_grad()``."""
        seq_len = int(hidden_states.shape[1])
        cache_position = torch.arange(0, seq_len, device=hidden_states.device, dtype=torch.long)
        position_ids = cache_position.unsqueeze(0)

        if self._arch == "gpt2":
            causal_mask = create_causal_mask(
                config=self.model.config,
                input_embeds=hidden_states,
                attention_mask=attention_mask_2d,
                cache_position=cache_position,
                past_key_values=None,
                position_ids=position_ids,
            )
            return {
                "cache_position": cache_position,
                "position_ids": position_ids,
                "causal_mask": causal_mask,
            }

        mask_kwargs = {
            "config": self.model.config,
            "input_embeds": hidden_states,
            "attention_mask": attention_mask_2d,
            "cache_position": cache_position,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        full_mask = create_causal_mask(**mask_kwargs)
        has_sliding = hasattr(self._backbone, "rotary_emb_local") or (
            getattr(self.model.config, "sliding_window", None) is not None
        )
        if has_sliding:
            sliding_mask = create_sliding_window_causal_mask(**mask_kwargs)
            causal_mask_mapping = {
                "full_attention": full_mask,
                "sliding_attention": sliding_mask,
            }
        else:
            causal_mask_mapping = {"full_attention": full_mask}

        pos_global = (
            self._backbone.rotary_emb(hidden_states, position_ids)
            if hasattr(self._backbone, "rotary_emb")
            else None
        )
        pos_local = (
            self._backbone.rotary_emb_local(hidden_states, position_ids)
            if hasattr(self._backbone, "rotary_emb_local")
            else None
        )
        return {
            "cache_position": cache_position,
            "position_ids": position_ids,
            "causal_mask_mapping": causal_mask_mapping,
            "position_embeddings_global": pos_global,
            "position_embeddings_local": pos_local,
        }

    def _run_layers(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
        end_layer: int,
        ctx: dict[str, Any],
        *,
        return_layer_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run blocks ``[start_layer, end_layer)`` (supports live autograd!)."""
        captured: torch.Tensor | None = None
        h = hidden_states
        if return_layer_idx is not None and return_layer_idx == self.hook_layer and start_layer == self.num_prefix_layers:
            captured = h

        if self._arch == "gpt2":
            for idx in range(start_layer, end_layer):
                layer = self._layers[idx]
                out = layer(
                    h,
                    past_key_values=None,
                    cache_position=ctx["cache_position"],
                    attention_mask=ctx["causal_mask"],
                    use_cache=False,
                )
                h = out[0] if isinstance(out, tuple) else out
                if return_layer_idx is not None and idx == return_layer_idx:
                    captured = h
            return h, captured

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
                    past_key_values=None,
                    use_cache=False,
                    cache_position=ctx["cache_position"],
                )
            else:
                out = layer(
                    h,
                    attention_mask=layer_mask,
                    position_ids=ctx["position_ids"],
                    past_key_values=None,
                    use_cache=False,
                    cache_position=ctx["cache_position"],
                    position_embeddings=pos_global,
                )
            h = out[0] if isinstance(out, tuple) else out
            if return_layer_idx is not None and idx == return_layer_idx:
                captured = h
        return h, captured

    def _fp32_head_params(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Lazily cached FP32 copies of ``lm_head`` weight/bias (G10; ~V*d*4 bytes, allocated only on first use)."""
        cache = getattr(self, "_fp32_head_cache", None)
        w_src = self.model.lm_head.weight
        if cache is None or cache[2] is not w_src or cache[0].device != w_src.device:
            b_src = self.model.lm_head.bias
            cache = (
                w_src.detach().float().contiguous(),
                b_src.detach().float().contiguous() if b_src is not None else None,
                w_src,
            )
            self._fp32_head_cache = cache
        return cache[0], cache[1]

    def project_logits(self, hidden: torch.Tensor, *, fp32_head: bool = False) -> torch.Tensor:
        """Apply final RMSNorm/LayerNorm + ``lm_head`` + optional Gemma-2 logit softcapping.

        ``fp32_head=True`` (add-only, default False): run the final norm on an FP32 input and the ``lm_head`` matmul
        + softcap in FP32, so KL values at the 1e-4 scale are not floored by BF16 logit rounding (audit G10).
        """
        if fp32_head:
            with torch.amp.autocast(device_type=hidden.device.type, enabled=False):  # autocast would cast back to BF16
                h32 = hidden.float()
                try:
                    normed = self._final_norm(h32)
                except RuntimeError:  # norm params in a different dtype (e.g. LayerNorm): fall back to model-dtype norm
                    normed = self._final_norm(hidden)
                normed = normed.float()
                w32, b32 = self._fp32_head_params()
                logits = F.linear(normed, w32, b32)
                softcap = self.final_logit_softcapping
                if softcap is not None and float(softcap) > 0.0:
                    sc = float(softcap)
                    logits = torch.tanh(logits / sc) * sc
                return logits
        normed = self._final_norm(hidden)
        logits = self.model.lm_head(normed)
        softcap = self.final_logit_softcapping
        if softcap is not None and float(softcap) > 0.0:
            sc = float(softcap)
            logits = torch.tanh(logits / sc) * sc
        return logits

    # -----------------------------------------------------------------------
    # (a) Prefix Caching under STRICT torch.no_grad() (NEVER inference_mode!)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def cache_prefix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        content_mask: torch.Tensor | None = None,
        compute_base_tail: bool = True,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        return_deeper_layer_idx: int | None = None,
        store_base_logits: bool = True,
        store_base_probs: bool = False,
        texts: Sequence[str] | None = None,
        fp32_head: bool = False,
    ) -> CachedPrefixBatch:
        """Cache layer-``l`` hidden states ``H^(l)``, masks, and optional base logits under ``no_grad()``.

        IMPORTANT: Strictly uses ``torch.no_grad()`` (never ``inference_mode()``) and
        ``.detach().clone()`` on inputs so all cached tensors are standard autograd-safe
        PyTorch tensors usable as leaves/inputs in downstream tail backpropagation.
        """
        ids = input_ids.detach().to(device=self.device, dtype=torch.long).clone()
        if ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids [B, S], got shape {tuple(ids.shape)}.")
        b_size, seq_len = int(ids.shape[0]), int(ids.shape[1])

        if attention_mask is None:
            attn = torch.ones((b_size, seq_len), dtype=torch.long, device=self.device)
        else:
            attn = attention_mask.detach().to(device=self.device, dtype=torch.long).clone()

        if content_mask is None:
            cmask = attn.bool().clone()
            # Exclude BOS (position 0 of every non-empty sequence) when prepend_bos is active
            if self.prepend_bos and seq_len > 0:
                # For right-padded sequences, BOS is at col 0; for left-padded, first non-pad token
                first_valid = attn.argmax(dim=1)
                cmask[torch.arange(b_size, device=self.device), first_valid] = False
        else:
            cmask = (content_mask.detach().to(device=self.device, dtype=torch.bool) & attn.bool()).clone()

        seq_lengths = attn.sum(dim=1).to(dtype=torch.long)

        embeds = self._embed_tokens(ids)
        ctx = self._build_layer_ctx(embeds, attn)
        h_hook, _ = self._run_layers(embeds, 0, self.num_prefix_layers, ctx)
        h_hook = h_hook.detach().clone()
        h_norm = torch.linalg.vector_norm(h_hook.float(), dim=-1, keepdim=True).detach().clone()

        batch = CachedPrefixBatch(
            input_ids=ids,
            attention_mask=attn,
            content_mask=cmask,
            hidden_at_hook=h_hook,
            h_norm=h_norm,
            seq_lengths=seq_lengths,
            tail_ctx=ctx,
            texts=[str(t) for t in texts] if texts is not None else None,
        )

        if compute_base_tail:
            deeper_idx = (
                self.deeper_layer if return_deeper_layer_idx is None else int(return_deeper_layer_idx)
            )
            tail_out = self.forward_tail(
                h_hook,
                batch,
                last_k=last_k,
                gather_valid_last_k=gather_valid_last_k,
                return_layer_idx=deeper_idx,
                fp32_head=fp32_head,
            )
            logits_f32 = tail_out.logits.detach().float().clone()
            log_p = F.log_softmax(logits_f32, dim=-1)
            batch.base_log_probs = log_p
            batch.base_logits = logits_f32 if store_base_logits else None
            batch._base_probs = log_p.exp() if store_base_probs else None
            batch.base_deeper_hidden = (
                tail_out.deeper_hidden.detach().clone() if tail_out.deeper_hidden is not None else None
            )
            batch.base_last_k = last_k
            batch.base_gather_valid_last_k = bool(gather_valid_last_k)
            batch.valid_last_k_indices = tail_out.sliced_positions
            batch.valid_last_k_mask = tail_out.sliced_mask

        return batch

    @torch.no_grad()
    def cache_prefix_texts(
        self,
        texts: Sequence[str],
        *,
        max_length: int = 64,
        compute_base_tail: bool = True,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        return_deeper_layer_idx: int | None = None,
        store_base_logits: bool = True,
        store_base_probs: bool = False,
        fp32_head: bool = False,
    ) -> CachedPrefixBatch:
        """Tokenize ``texts`` and cache prefix activations + optional base tail outputs."""
        ids, attn, cmask = self.tokenize_prompts(texts, max_length=max_length, padding_side="right")
        return self.cache_prefix(
            ids,
            attn,
            content_mask=cmask,
            compute_base_tail=compute_base_tail,
            last_k=last_k,
            gather_valid_last_k=gather_valid_last_k,
            return_deeper_layer_idx=return_deeper_layer_idx,
            store_base_logits=store_base_logits,
            store_base_probs=store_base_probs,
            texts=texts,
            fp32_head=fp32_head,
        )

    # -----------------------------------------------------------------------
    # (b) Cached-Prefix Tail Forward (Exact Last-k Slicing & Autograd Ready!)
    # -----------------------------------------------------------------------

    def _compute_valid_last_k_indices(
        self,
        cached_prefix: CachedPrefixBatch,
        last_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-row indices of the last ``k`` non-pad positions ``(B, k)`` + valid mask."""
        b_size = cached_prefix.batch_size
        k = max(1, int(last_k))
        lens = cached_prefix.seq_lengths.to(self.device)  # (B,)
        offsets = torch.arange(-k, 0, device=self.device, dtype=torch.long).unsqueeze(0)  # (1, k)
        raw_pos = lens.unsqueeze(1) + offsets  # (B, k)
        valid_mask = raw_pos >= 0
        clamped_pos = raw_pos.clamp(min=0, max=max(0, cached_prefix.seq_len - 1))
        return clamped_pos, valid_mask

    def forward_tail(
        self,
        h_grafted: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        position_indices: torch.Tensor | None = None,
        return_layer_idx: int | None = None,
        return_final_hidden: bool = False,
        fp32_head: bool = False,
    ) -> TailForwardOutput:
        """Run frozen tail blocks ``[num_prefix_layers .. L-1]`` + norm + (sliced) ``lm_head``.

        Supports full autograd backpropagation into ``h_grafted`` (and any tail LoRA
        adapters attached to ``self.tail_layers``).

        Slicing options (mutually exclusive precedence: ``position_indices`` > ``last_k``):
          - ``position_indices`` ``(B, k)``: gathers exact target positions before ``lm_head``.
          - ``last_k=k, gather_valid_last_k=False``: contiguous ``tail_hidden[:, -k:, :]``
            matching ``full_logits[:, -k:, :]`` bit-for-bit (`0.000e+00` FP32).
          - ``last_k=k, gather_valid_last_k=True``: gathers the last ``k`` valid non-pad
            positions per sequence before ``lm_head``.
          - ``last_k=None``: full sequence ``lm_head``.
        """
        h_in = h_grafted.to(device=self.device, dtype=self.dtype)
        b_size, seq_len, d_in = h_in.shape
        if d_in != self.d_model:
            raise ValueError(f"Expected hidden dim {self.d_model}, got {d_in}.")
        if b_size != cached_prefix.batch_size or seq_len != cached_prefix.seq_len:
            raise ValueError(
                f"Shape mismatch: h_grafted {(b_size, seq_len)} vs cached_prefix "
                f"{(cached_prefix.batch_size, cached_prefix.seq_len)}."
            )

        if return_layer_idx is not None:
            r_idx = self.num_layers - 1 if int(return_layer_idx) == -1 else int(return_layer_idx)
            if not (self.hook_layer <= r_idx < self.num_layers):
                raise ValueError(
                    f"return_layer_idx={return_layer_idx} must lie in [{self.hook_layer}, {self.num_layers - 1}] or -1."
                )
        else:
            r_idx = None

        tail_hidden, deeper_h = self._run_layers(
            h_in,
            self.num_prefix_layers,
            self.num_layers,
            cached_prefix.tail_ctx,
            return_layer_idx=r_idx,
        )

        sliced_pos: torch.Tensor | None = None
        sliced_mask: torch.Tensor | None = None
        if position_indices is not None:
            pos = position_indices.to(device=self.device, dtype=torch.long)
            if pos.ndim != 2 or int(pos.shape[0]) != b_size:
                raise ValueError(f"position_indices must have shape ({b_size}, k), got {tuple(pos.shape)}.")
            gather_idx = pos.unsqueeze(-1).expand(-1, -1, self.d_model)
            h_for_head = torch.gather(tail_hidden, dim=1, index=gather_idx)
            sliced_pos = pos
        elif last_k is not None:
            k = min(int(last_k), seq_len)
            if k <= 0:
                raise ValueError(f"last_k must be >= 1, got {last_k}.")
            if gather_valid_last_k:
                sliced_pos, sliced_mask = self._compute_valid_last_k_indices(cached_prefix, k)
                gather_idx = sliced_pos.unsqueeze(-1).expand(-1, -1, self.d_model)
                h_for_head = torch.gather(tail_hidden, dim=1, index=gather_idx)
            else:
                h_for_head = tail_hidden[:, -k:, :]
        else:
            h_for_head = tail_hidden

        logits = self.project_logits(h_for_head, fp32_head=bool(fp32_head))
        return TailForwardOutput(
            logits=logits,
            deeper_hidden=deeper_h,
            final_hidden=tail_hidden if return_final_hidden else None,
            sliced_positions=sliced_pos,
            sliced_mask=sliced_mask,
        )

    # -----------------------------------------------------------------------
    # (c) Live KV-Cache Generation with Forward Hook at Layer l
    # -----------------------------------------------------------------------

    def _invoke_graft_fn(
        self,
        graft_fn: Callable[..., torch.Tensor],
        h: torch.Tensor,
        content_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Invoke ``graft_fn(h, content_mask)`` (or 1-arg ``graft_fn(h)``) cleanly."""
        try:
            sig = inspect.signature(graft_fn)
            n_pos = sum(
                1
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            )
            has_var = any(
                p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in sig.parameters.values()
            )
            if n_pos >= 2 or has_var:
                return graft_fn(h, content_mask)
            return graft_fn(h)
        except (TypeError, ValueError):
            return graft_fn(h, content_mask)

    @torch.no_grad()
    def generate_grafted(
        self,
        prompts: Sequence[str],
        graft_fn: Callable[..., torch.Tensor] | None = None,
        *,
        max_new_tokens: int = 48,
        max_prompt_length: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        use_cache: bool = True,
        return_token_ids: bool = False,
    ) -> list[str] | tuple[list[str], torch.Tensor, torch.Tensor]:
        """Generate continuations using a live forward hook at ``hook_layer`` + KV-cache.

        Handles left-padded batched prompts properly so BOS and left-pad positions
        remain strictly ungrafted during prefill while every newly decoded token
        (``seq_len == 1`` under KV-cache, or ``pos >= prompt_len`` without cache)
        passes cleanly through ``graft_fn``.
        """
        prompt_list = [str(p) for p in prompts]
        if not prompt_list:
            return ([], torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.long)) if return_token_ids else []

        input_ids, attn_mask, prefill_cmask = self.tokenize_prompts(
            prompt_list, max_length=max_prompt_length, padding_side="left"
        )
        b_size, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])

        handle = None
        if graft_fn is not None:
            target_layer = self._layers[self.hook_layer]

            prefill_done = False

            def _apply(h_tensor: torch.Tensor) -> torch.Tensor:
                nonlocal prefill_done
                cur_s = int(h_tensor.shape[1])
                is_prefill = (not prefill_done) and (cur_s == prompt_len)
                if is_prefill:
                    prefill_done = True
                    cm = prefill_cmask.to(device=h_tensor.device)
                elif cur_s == 1:
                    # Single-token KV-cache decode step: strictly non-BOS generated token (even when prompt_len == 1!)
                    prefill_done = True
                    cm = torch.ones((int(h_tensor.shape[0]), 1), dtype=torch.bool, device=h_tensor.device)
                elif cur_s > prompt_len:
                    # Non-cached full-sequence decode step (for parity test vs use_cache=True!)
                    prefill_done = True
                    extra = torch.ones(
                        (int(h_tensor.shape[0]), cur_s - prompt_len),
                        dtype=torch.bool,
                        device=h_tensor.device,
                    )
                    cm = torch.cat([prefill_cmask.to(device=h_tensor.device), extra], dim=1)
                else:
                    cm = torch.ones(h_tensor.shape[:2], dtype=torch.bool, device=h_tensor.device)
                    if self.prepend_bos and cur_s > 0:
                        cm[:, 0] = False
                h_new = self._invoke_graft_fn(graft_fn, h_tensor, cm)
                return h_new.to(device=h_tensor.device, dtype=h_tensor.dtype)

            if self.hook_site == "resid_post":
                def _post_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        return (_apply(output[0]),) + output[1:]
                    return _apply(output)

                handle = target_layer.register_forward_hook(_post_hook)
            else:
                def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                    return (_apply(inp[0]),) + inp[1:]

                handle = target_layer.register_forward_pre_hook(_pre_hook)

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "use_cache": bool(use_cache),
            "pad_token_id": int(self.tokenizer.pad_token_id),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        try:
            full_out = self.model.generate(**gen_kwargs)
        finally:
            if handle is not None:
                handle.remove()

        new_ids = full_out[:, prompt_len:]
        completions = [
            self.tokenizer.decode(new_ids[i].tolist(), skip_special_tokens=True)
            for i in range(b_size)
        ]
        if return_token_ids:
            return completions, new_ids.detach().cpu(), full_out.detach().cpu()
        return completions

    # -----------------------------------------------------------------------
    # Reference Full-Model Forward Hook (For Exact FP32 Parity & Autograd Checks)
    # -----------------------------------------------------------------------

    def forward_full_with_hook(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        delta_h: torch.Tensor | None = None,
        graft_fn: Callable[..., torch.Tensor] | None = None,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run full unmodified ``self.model(...)`` with a live forward hook at ``hook_layer``.

        Supports both inference and live autograd into ``delta_h`` / ``graft_fn`` so
        ``CachedTailRunner.forward_tail`` can be verified to ``0.000e+00`` FP32 parity.
        """
        ids = input_ids.to(device=self.device, dtype=torch.long)
        attn = (
            attention_mask.to(device=self.device, dtype=torch.long)
            if attention_mask is not None
            else torch.ones_like(ids)
        )
        if content_mask is None:
            cmask = attn.bool().clone()
            if self.prepend_bos and int(ids.shape[1]) > 0:
                first_valid = attn.argmax(dim=1)
                cmask[torch.arange(int(ids.shape[0]), device=self.device), first_valid] = False
        else:
            cmask = content_mask.to(device=self.device, dtype=torch.bool)

        handle = None
        if delta_h is not None or graft_fn is not None:
            target_layer = self._layers[self.hook_layer]

            def _apply_ref(h_tensor: torch.Tensor) -> torch.Tensor:
                out_h = h_tensor
                if graft_fn is not None:
                    out_h = self._invoke_graft_fn(graft_fn, out_h, cmask)
                if delta_h is not None:
                    dh = delta_h.to(device=out_h.device, dtype=out_h.dtype)
                    out_h = out_h + dh * cmask.unsqueeze(-1).to(out_h.dtype)
                return out_h

            if self.hook_site == "resid_post":
                def _post_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        return (_apply_ref(output[0]),) + output[1:]
                    return _apply_ref(output)

                handle = target_layer.register_forward_hook(_post_hook)
            else:
                def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                    return (_apply_ref(inp[0]),) + inp[1:]

                handle = target_layer.register_forward_pre_hook(_pre_hook)

        try:
            out = self.model(input_ids=ids, attention_mask=attn, use_cache=False)
            return out.logits
        finally:
            if handle is not None:
                handle.remove()

    # -----------------------------------------------------------------------
    # Convenience Two-Layer Residual Extraction (For Whitening & Atom Curation)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def extract_two_layer_residuals(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        max_length: int = 64,
        deeper_layer: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Extract BOS-excluded pooled residuals at ``hook_layer`` & ``deeper_layer`` under ``no_grad()``."""
        d_idx = self.deeper_layer if deeper_layer is None else int(deeper_layer)
        if not (self.hook_layer <= d_idx < self.num_layers):
            raise ValueError(
                f"deeper_layer={d_idx} must lie in [{self.hook_layer}, {self.num_layers - 1}]."
            )
        h_hook_pooled: list[torch.Tensor] = []
        h_deeper_pooled: list[torch.Tensor] = []
        h_hook_norms: list[torch.Tensor] = []

        text_list = [str(t) for t in texts]
        if not text_list:
            return {
                "hook_pooled": torch.empty((0, self.d_model), dtype=torch.float32),
                "deeper_pooled": torch.empty((0, self.d_model), dtype=torch.float32),
                "content_token_norms": torch.empty((0,), dtype=torch.float32),
            }
        for start in range(0, len(text_list), int(batch_size)):
            chunk = text_list[start : start + int(batch_size)]
            cache = self.cache_prefix_texts(
                chunk,
                max_length=max_length,
                compute_base_tail=False,
            )
            _, deeper_h = self._run_layers(
                cache.hidden_at_hook,
                self.num_prefix_layers,
                d_idx + 1,
                cache.tail_ctx,
                return_layer_idx=d_idx,
            )
            assert deeper_h is not None
            mask_f = cache.content_mask.unsqueeze(-1).float()
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            p_hook = (cache.hidden_at_hook.float() * mask_f).sum(dim=1) / denom
            p_deep = (deeper_h.float() * mask_f).sum(dim=1) / denom
            h_hook_pooled.append(p_hook.detach().cpu())
            h_deeper_pooled.append(p_deep.detach().cpu())

            valid_norms = cache.h_norm.squeeze(-1)[cache.content_mask].detach().cpu()
            h_hook_norms.append(valid_norms)

        return {
            "hook_pooled": torch.cat(h_hook_pooled, dim=0),
            "deeper_pooled": torch.cat(h_deeper_pooled, dim=0),
            "content_token_norms": torch.cat(h_hook_norms, dim=0) if h_hook_norms else torch.empty(0),
        }


__all__ = [
    "CachedPrefixBatch",
    "CachedTailRunner",
    "HookSite",
    "TailForwardOutput",
]

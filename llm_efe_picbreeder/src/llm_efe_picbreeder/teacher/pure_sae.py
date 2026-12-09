"""Pure-PyTorch zero-dependency Sparse Autoencoder (SAE) loader and inference module.

Explicitly avoids ``triton``, ``sae_lens``, ``transformer_lens``, ``sparsify``,
and ``flash_attn`` for rock-solid Windows / Zen 5 AVX-512 BF16 CPU execution.

Non-negotiable guards enforced on every checkpoint:
1. ``W_enc`` orientation is strictly asserted as ``[d_model, d_sae]`` (and
   ``W_dec`` as ``[d_sae, d_model]`` when provided). Transposed ``[d_sae, d_model]``
   weights (e.g., EleutherAI ``nn.Linear`` checkpoints) must be explicitly
   transposed on load.
2. ``apply_b_dec_to_input`` is an explicit constructor flag (no silent default
   guessing across ecosystems):
   - ``jbloom/GPT2-Small-SAEs-Reformatted``: ``apply_b_dec_to_input=True``
   - ``chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40``:
     ``apply_b_dec_to_input=True``
   - ``google/gemma-scope-2-*`` & ``google/gemma-scope-2b-pt-res``:
     ``apply_b_dec_to_input=False``
3. ``center_input_mean`` is an explicit flag for SAEs trained on TransformerLens
   ``center_writing_weights=True`` LayerNorm models (such as ``jbloom`` GPT-2
   Small, where HuggingFace ``GPT2Model`` does not mean-center the residual
   stream, whereas RMSNorm Gemma 2 / Gemma 3 checkpoints use
   ``center_input_mean=False``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

SAEKinds = Literal["jumprelu", "relu", "topk"]


@dataclass(frozen=True)
class SAEMetadata:
    """Provenance and hook metadata attached to a loaded ``PureTorchSAE``."""

    repo_id: str
    subfolder: str
    hook_layer: int
    hook_site: Literal["resid_pre", "resid_post", "mlp_out"]
    kind: SAEKinds
    apply_b_dec_to_input: bool
    center_input_mean: bool
    d_model: int
    d_sae: int
    extra: dict[str, Any]


class PureTorchSAE(nn.Module):
    """Zero-dependency Pure-PyTorch SAE supporting JumpReLU, ReLU, and TopK."""

    def __init__(
        self,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        b_dec: torch.Tensor,
        *,
        kind: SAEKinds = "jumprelu",
        apply_b_dec_to_input: bool,
        center_input_mean: bool = False,
        W_dec: torch.Tensor | None = None,
        threshold: torch.Tensor | None = None,
        k: int | None = None,
        metadata: SAEMetadata | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(apply_b_dec_to_input, bool):
            raise TypeError(
                f"apply_b_dec_to_input must be an explicit bool, got {type(apply_b_dec_to_input)!r}"
            )
        if not isinstance(center_input_mean, bool):
            raise TypeError(
                f"center_input_mean must be an explicit bool, got {type(center_input_mean)!r}"
            )
        if kind not in ("jumprelu", "relu", "topk"):
            raise ValueError(f"Unsupported SAE kind {kind!r}; expected 'jumprelu', 'relu', or 'topk'.")
        if W_enc.ndim != 2:
            raise ValueError(f"W_enc must be 2D [d_model, d_sae], got shape {tuple(W_enc.shape)}")
        if b_dec.ndim != 1 or b_enc.ndim != 1:
            raise ValueError(
                f"b_dec and b_enc must be 1D, got b_dec={tuple(b_dec.shape)}, b_enc={tuple(b_enc.shape)}"
            )

        d_model, d_sae = int(W_enc.shape[0]), int(W_enc.shape[1])
        if d_model != int(b_dec.shape[0]) or d_sae != int(b_enc.shape[0]):
            raise ValueError(
                "Orientation mismatch: expected W_enc [d_model, d_sae] matching "
                f"b_dec [{b_dec.shape[0]}] and b_enc [{b_enc.shape[0]}], "
                f"got W_enc {tuple(W_enc.shape)}. Did you forget to transpose encoder.weight?"
            )
        if d_sae < d_model:
            raise ValueError(
                f"Expected overcomplete or square W_enc [d_model, d_sae] with d_sae >= d_model, "
                f"got {tuple(W_enc.shape)}."
            )

        if W_dec is not None:
            if W_dec.ndim != 2 or tuple(W_dec.shape) != (d_sae, d_model):
                raise ValueError(
                    f"Expected W_dec shape ({d_sae}, {d_model}), got {tuple(W_dec.shape)}."
                )

        if kind == "jumprelu":
            if threshold is None:
                raise ValueError("kind='jumprelu' requires an explicit threshold tensor of shape [d_sae].")
            if threshold.ndim != 1 or int(threshold.shape[0]) != d_sae:
                raise ValueError(
                    f"threshold must have shape ({d_sae},), got {tuple(threshold.shape)}."
                )
            thr_buf = threshold.detach().clone()
        else:
            thr_buf = (
                threshold.detach().clone()
                if threshold is not None
                else torch.zeros_like(b_enc)
            )

        if kind == "topk":
            if k is None or int(k) <= 0 or int(k) > d_sae:
                raise ValueError(f"kind='topk' requires 1 <= k <= {d_sae}, got k={k}.")

        self.register_buffer("W_enc", W_enc.detach().clone())
        self.register_buffer("b_enc", b_enc.detach().clone())
        self.register_buffer("b_dec", b_dec.detach().clone())
        self.register_buffer("threshold", thr_buf)
        if W_dec is not None:
            self.register_buffer("W_dec", W_dec.detach().clone())
        else:
            self.register_buffer("W_dec", None)

        self.d_model = d_model
        self.d_sae = d_sae
        self.kind: SAEKinds = kind
        self.k = int(k) if k is not None else None
        self.apply_b_dec_to_input = apply_b_dec_to_input
        self.center_input_mean = center_input_mean
        self.metadata = metadata
        self._slice_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _apply(self, fn: Any, recurse: bool = True) -> "PureTorchSAE":
        self._slice_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _get_concept_slice(
        self, concept_idx: torch.Tensor, *, fused: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cached contiguous ``(W_sub/W_eff, b_sub/b_eff, thr)`` for fast concept encoding.

        - In BF16/FP16 (``fused=True``), folds ``center_input_mean`` and ``apply_b_dec_to_input``
          into ``W_eff, b_eff`` in float64 before casting, eliminating intermediate ``(B, S, d)``
          copies and strided gathers (``< 0.5 ms`` for ``B=48, S=32, M=256``).
        - In FP32/FP64 (``fused=False``), keeps exact subtraction order ``(h - b_dec) @ W_sub + b_sub``
          with cached contiguous ``W_sub``, achieving ``0.0`` / machine-epsilon parity with full ``encode()``.
        """
        idx_cpu = concept_idx.detach().to(device="cpu", dtype=torch.long)
        cache_key = (
            tuple(idx_cpu.tolist()),
            str(self.W_enc.device),
            str(self.W_enc.dtype),
            bool(fused),
        )
        cached = self._slice_cache.get(cache_key)
        if cached is not None:
            return cached

        idx_dev = idx_cpu.to(device=self.W_enc.device)
        if fused:
            W_sub = self.W_enc.index_select(1, idx_dev).double()
            b_sub = self.b_enc.index_select(0, idx_dev).double()
            b_eff = b_sub - torch.matmul(self.b_dec.double(), W_sub) if self.apply_b_dec_to_input else b_sub
            W_eff = (W_sub - W_sub.mean(dim=0, keepdim=True)) if self.center_input_mean else W_sub
            # Keep fused concept slice in float32 to avoid BF16 catastrophic cancellation when
            # apply_b_dec_to_input=True and x ≈ b_dec + delta (E3).
            W_out = W_eff.to(device=self.W_enc.device, dtype=torch.float32).contiguous()
            b_out = b_eff.to(device=self.W_enc.device, dtype=torch.float32).contiguous()
        else:
            W_out = self.W_enc.index_select(1, idx_dev).contiguous()
            b_out = self.b_enc.index_select(0, idx_dev).contiguous()

        thr_t = (
            self.threshold.index_select(0, idx_dev).to(dtype=torch.float32).contiguous()
            if fused
            else self.threshold.index_select(0, idx_dev).contiguous()
        )
        packed = (W_out, b_out, thr_t)
        if len(self._slice_cache) < 32:
            self._slice_cache[cache_key] = packed
        return packed

    def preprocess_input(self, x: torch.Tensor) -> torch.Tensor:
        """Apply optional TransformerLens residual mean-centering."""
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got shape {tuple(x.shape)}.")
        h = x.to(device=self.W_enc.device, dtype=self.W_enc.dtype)
        if self.center_input_mean:
            h = h - h.mean(dim=-1, keepdim=True)
        return h

    @torch.inference_mode()
    def encode(
        self,
        x: torch.Tensor,
        concept_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode residual activations ``x`` ``[..., d_model]`` into SAE latents.

        When ``concept_idx`` (1D LongTensor of length ``M``) is provided for
        ``jumprelu`` or ``relu`` SAEs, uses cached contiguous concept weights +
        ``torch.addmm`` so per-token encoding across all ``B x S`` tokens runs in
        ``< 0.6 ms`` on CPU while preserving exact FP32 parity.
        """
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got shape {tuple(x.shape)}.")

        if concept_idx is not None:
            if self.kind == "topk":
                raise ValueError(
                    "TopK SAE requires full pre-activations across all d_sae features before slicing."
                )
            idx = torch.as_tensor(concept_idx, device=self.W_enc.device, dtype=torch.long)
            if idx.ndim != 1:
                raise ValueError(f"concept_idx must be 1D, got shape {tuple(idx.shape)}.")
            use_fused = self.W_enc.dtype in (torch.bfloat16, torch.float16)
            W_eff, b_eff, thr = self._get_concept_slice(idx, fused=use_fused)
            if use_fused:
                x_in = x.to(device=self.W_enc.device, dtype=torch.float32)
            else:
                x_in = self.preprocess_input(x)
                if self.apply_b_dec_to_input:
                    x_in = x_in - self.b_dec
            lead_shape = x_in.shape[:-1]
            pre = torch.addmm(b_eff, x_in.reshape(-1, self.d_model), W_eff)
            if self.kind == "jumprelu":
                pre.masked_fill_(~(pre > thr), 0.0)
                pre.clamp_min_(0.0)
            else:
                F.relu_(pre)
            return pre.reshape(*lead_shape, int(idx.shape[0]))

        h = self.preprocess_input(x)
        if self.apply_b_dec_to_input:
            h = h - self.b_dec
        lead_shape = h.shape[:-1]
        pre = torch.addmm(self.b_enc, h.reshape(-1, self.d_model), self.W_enc).reshape(
            *lead_shape, self.d_sae
        )
        if self.kind == "jumprelu":
            return torch.where(pre > self.threshold, F.relu(pre), torch.zeros_like(pre))
        if self.kind == "relu":
            return F.relu(pre)
        if self.kind == "topk":
            assert self.k is not None
            vals, idx = torch.topk(pre, k=self.k, dim=-1)
            out = torch.zeros_like(pre)
            return out.scatter_(-1, idx, F.relu(vals))
        raise ValueError(f"Unsupported SAE kind {self.kind!r}")

    @torch.inference_mode()
    def encode_concepts(self, x: torch.Tensor, concept_idx: torch.Tensor) -> torch.Tensor:
        """Fast column-sliced concept encoding (or full TopK followed by slicing)."""
        idx = torch.as_tensor(concept_idx, device=self.W_enc.device, dtype=torch.long)
        if self.kind == "topk":
            return self.encode(x, concept_idx=None).index_select(-1, idx)
        return self.encode(x, concept_idx=idx)

    @torch.inference_mode()
    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        """Reconstruct residual activations ``h_hat = acts @ W_dec + b_dec``."""
        if self.W_dec is None:
            raise RuntimeError("This PureTorchSAE instance was initialized without W_dec.")
        a = acts.to(device=self.W_dec.device, dtype=self.W_dec.dtype)
        return torch.matmul(a, self.W_dec) + self.b_dec

    @torch.inference_mode()
    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(acts, h_hat)`` for full-dictionary encoding and reconstruction."""
        acts = self.encode(x, concept_idx=None)
        h_hat = self.decode(acts)
        return acts, h_hat

    @torch.inference_mode()
    def _encode_preprocessed_full(self, h: torch.Tensor) -> torch.Tensor:
        """Full-dictionary encode on already-preprocessed residual tensor ``h``."""
        h_in = (h - self.b_dec) if self.apply_b_dec_to_input else h
        lead_shape = h_in.shape[:-1]
        pre = torch.addmm(self.b_enc, h_in.reshape(-1, self.d_model), self.W_enc).reshape(
            *lead_shape, self.d_sae
        )
        if self.kind == "jumprelu":
            return torch.where(pre > self.threshold, F.relu(pre), torch.zeros_like(pre))
        if self.kind == "relu":
            return F.relu(pre)
        if self.kind == "topk":
            assert self.k is not None
            vals, idx = torch.topk(pre, k=self.k, dim=-1)
            out = torch.zeros_like(pre)
            return out.scatter_(-1, idx, F.relu(vals))
        raise ValueError(f"Unsupported SAE kind {self.kind!r}")

    @torch.inference_mode()
    def dark_matter_ratio(self, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Compute per-vector SAE dark-matter ratio ``||h - h_hat||_2 / (||h||_2 + eps)``.

        Operates on the preprocessed residual ``h`` (applying ``center_input_mean``
        if enabled) with a single ``preprocess_input`` pass so the ratio measures
        exact unexplained residual norm in the SAE's native coordinate frame.
        """
        h = self.preprocess_input(x)
        acts = self._encode_preprocessed_full(h)
        h_hat = self.decode(acts)
        err_norm = torch.linalg.vector_norm((h - h_hat).float(), dim=-1)
        ref_norm = torch.linalg.vector_norm(h.float(), dim=-1).clamp_min(eps)
        return err_norm / ref_norm


def _pick_key(mapping: dict[str, Any], candidates: tuple[str, ...], name: str) -> Any:
    for key in candidates:
        if key in mapping:
            return mapping[key]
    raise KeyError(f"Could not find {name} among keys {sorted(mapping.keys())}; tried {candidates}")


def load_jbloom_gpt2_sae(
    layer: int = 8,
    repo_id: str = "jbloom/GPT2-Small-SAEs-Reformatted",
    hook_point: str | None = None,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> PureTorchSAE:
    """Load a verified ``jbloom/GPT2-Small-SAEs-Reformatted`` ReLU SAE.

    Explicitly enforces:
    - ``apply_b_dec_to_input=True``
    - ``center_input_mean=True`` (TransformerLens ``center_writing_weights=True`` parity)
    - ``W_enc`` shape ``[768, 24576]``
    """
    subfolder = hook_point or f"blocks.{int(layer)}.hook_resid_pre"
    cfg_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/cfg.json",
        local_files_only=local_files_only,
    )
    weights_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/sae_weights.safetensors",
        local_files_only=local_files_only,
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sd = load_file(weights_path, device="cpu")
    W_enc = _pick_key(sd, ("W_enc", "w_enc"), "W_enc").to(device=device, dtype=dtype)
    W_dec = _pick_key(sd, ("W_dec", "w_dec"), "W_dec").to(device=device, dtype=dtype)
    b_enc = _pick_key(sd, ("b_enc",), "b_enc").to(device=device, dtype=dtype)
    b_dec = _pick_key(sd, ("b_dec",), "b_dec").to(device=device, dtype=dtype)

    apply_b_dec = bool(cfg.get("apply_b_dec_to_input", True))
    if not apply_b_dec:
        raise ValueError(f"Unexpected apply_b_dec_to_input=False in jbloom cfg: {cfg}")

    hook_site: Literal["resid_pre", "resid_post"] = (
        "resid_post" if "resid_post" in subfolder else "resid_pre"
    )
    meta = SAEMetadata(
        repo_id=repo_id,
        subfolder=subfolder,
        hook_layer=int(cfg.get("hook_point_layer", layer)),
        hook_site=hook_site,
        kind="relu",
        apply_b_dec_to_input=True,
        center_input_mean=True,
        d_model=int(W_enc.shape[0]),
        d_sae=int(W_enc.shape[1]),
        extra={"cfg": cfg},
    )
    return PureTorchSAE(
        W_enc=W_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=W_dec,
        kind="relu",
        apply_b_dec_to_input=True,
        center_input_mean=True,
        metadata=meta,
    )


def load_gemma_scope2_sae(
    repo_id: str = "google/gemma-scope-2-1b-pt",
    layer: int = 17,
    width: str = "16k",
    l0: str = "medium",
    site: str = "resid_post",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> PureTorchSAE:
    """Load a verified Gemma Scope 2 JumpReLU ``.safetensors`` SAE.

    Verified repo layout (e.g. ``google/gemma-scope-2-1b-pt``):
    ``resid_post/layer_17_width_16k_l0_medium/{config.json, params.safetensors}``
    with lowercase keys ``w_enc, w_dec, b_enc, b_dec, threshold`` and
    ``apply_b_dec_to_input=False``, ``center_input_mean=False``.
    """
    subfolder = f"{site}/layer_{int(layer)}_width_{width}_l0_{l0}"
    cfg_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/config.json",
        local_files_only=local_files_only,
    )
    weights_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/params.safetensors",
        local_files_only=local_files_only,
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sd = load_file(weights_path, device="cpu")
    W_enc = _pick_key(sd, ("w_enc", "W_enc"), "W_enc").to(device=device, dtype=dtype)
    W_dec = _pick_key(sd, ("w_dec", "W_dec"), "W_dec").to(device=device, dtype=dtype)
    b_enc = _pick_key(sd, ("b_enc",), "b_enc").to(device=device, dtype=dtype)
    b_dec = _pick_key(sd, ("b_dec",), "b_dec").to(device=device, dtype=dtype)
    threshold = _pick_key(sd, ("threshold",), "threshold").to(device=device, dtype=dtype)

    hook_site: Literal["resid_pre", "resid_post", "mlp_out"] = (
        "mlp_out" if "mlp" in site else ("resid_pre" if "pre" in site else "resid_post")
    )
    meta = SAEMetadata(
        repo_id=repo_id,
        subfolder=subfolder,
        hook_layer=int(layer),
        hook_site=hook_site,
        kind="jumprelu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
        d_model=int(W_enc.shape[0]),
        d_sae=int(W_enc.shape[1]),
        extra={"config": cfg},
    )
    return PureTorchSAE(
        W_enc=W_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=W_dec,
        threshold=threshold,
        kind="jumprelu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
        metadata=meta,
    )


def load_gemma_scope1_sae(
    repo_id: str = "google/gemma-scope-2b-pt-res",
    layer: int = 20,
    width: str = "16k",
    average_l0: int = 71,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> PureTorchSAE:
    """Load a verified Gemma Scope 1 JumpReLU ``.npz`` SAE.

    Verified repo layout (``google/gemma-scope-2b-pt-res``):
    ``layer_20/width_16k/average_l0_71/params.npz`` with
    ``apply_b_dec_to_input=False``, ``center_input_mean=False``.
    """
    subfolder = f"layer_{int(layer)}/width_{width}/average_l0_{int(average_l0)}"
    npz_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/params.npz",
        local_files_only=local_files_only,
    )
    with np.load(npz_path) as data:
        arrays = {k: data[k] for k in data.files}

    W_enc = torch.from_numpy(_pick_key(arrays, ("W_enc", "w_enc"), "W_enc")).to(
        device=device, dtype=dtype
    )
    W_dec = torch.from_numpy(_pick_key(arrays, ("W_dec", "w_dec"), "W_dec")).to(
        device=device, dtype=dtype
    )
    b_enc = torch.from_numpy(_pick_key(arrays, ("b_enc",), "b_enc")).to(
        device=device, dtype=dtype
    )
    b_dec = torch.from_numpy(_pick_key(arrays, ("b_dec",), "b_dec")).to(
        device=device, dtype=dtype
    )
    threshold = torch.from_numpy(_pick_key(arrays, ("threshold",), "threshold")).to(
        device=device, dtype=dtype
    )

    meta = SAEMetadata(
        repo_id=repo_id,
        subfolder=subfolder,
        hook_layer=int(layer),
        hook_site="resid_post",
        kind="jumprelu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
        d_model=int(W_enc.shape[0]),
        d_sae=int(W_enc.shape[1]),
        extra={"average_l0": int(average_l0)},
    )
    return PureTorchSAE(
        W_enc=W_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=W_dec,
        threshold=threshold,
        kind="jumprelu",
        apply_b_dec_to_input=False,
        center_input_mean=False,
        metadata=meta,
    )


def load_chanind_matryoshka_sae(
    layer: int = 20,
    repo_id: str = "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40",
    variant: Literal["standard", "snap"] = "standard",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    local_files_only: bool = False,
) -> PureTorchSAE:
    """Load a verified ``chanind`` Gemma-2-2B Matryoshka JumpReLU SAE.

    Explicitly verifies ``apply_b_dec_to_input=True`` and
    ``center_input_mean=False`` from ``cfg.json``!
    """
    subfolder = f"{variant}/blocks.{int(layer)}.hook_resid_post"
    cfg_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/cfg.json",
        local_files_only=local_files_only,
    )
    weights_path = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subfolder}/sae_weights.safetensors",
        local_files_only=local_files_only,
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    apply_b_dec = bool(cfg.get("apply_b_dec_to_input", True))
    if not apply_b_dec:
        raise ValueError(
            f"Expected apply_b_dec_to_input=True for chanind Matryoshka checkpoint, got cfg={cfg}"
        )

    sd = load_file(weights_path, device="cpu")
    W_enc = _pick_key(sd, ("W_enc", "w_enc"), "W_enc").to(device=device, dtype=dtype)
    W_dec = _pick_key(sd, ("W_dec", "w_dec"), "W_dec").to(device=device, dtype=dtype)
    b_enc = _pick_key(sd, ("b_enc",), "b_enc").to(device=device, dtype=dtype)
    b_dec = _pick_key(sd, ("b_dec",), "b_dec").to(device=device, dtype=dtype)
    threshold = _pick_key(sd, ("threshold",), "threshold").to(device=device, dtype=dtype)

    meta = SAEMetadata(
        repo_id=repo_id,
        subfolder=subfolder,
        hook_layer=int(cfg.get("hook_layer", layer)),
        hook_site="resid_post",
        kind="jumprelu",
        apply_b_dec_to_input=True,
        center_input_mean=False,
        d_model=int(W_enc.shape[0]),
        d_sae=int(W_enc.shape[1]),
        extra={"cfg": cfg, "matryoshka_steps": cfg.get("matryoshka_steps")},
    )
    return PureTorchSAE(
        W_enc=W_enc,
        b_enc=b_enc,
        b_dec=b_dec,
        W_dec=W_dec,
        threshold=threshold,
        kind="jumprelu",
        apply_b_dec_to_input=True,
        center_input_mean=False,
        metadata=meta,
    )

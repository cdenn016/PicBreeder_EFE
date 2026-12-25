"""Phase 5 Compositional UFR Diagnostics, ISTA Admission Check, Continual-Edit & Cross-Family Transfer.

Implements ``00_MASTER_RESEARCH_PLAN.md`` (§2.3, §5.2 Phase 5, H5) and
``04_math_theory_and_ufr_metrics.md`` (§4.3):

1. ``ista_sparse_code_check(h, sae, n_steps=5, lr=0.2)``:
   Runs 5 non-negative ISTA sparse-coding refinement steps against the frozen SAE
   decoder ``W_dec`` (Barin-Pacela et al., 2026, ``2603.28744``) with Lipschitz
   backtracking to separate genuine SAE concept alignment from 1-step encoder
   amortization artifacts.
2. ``ContinualEditRetentionBenchmark``:
   Benchmarks sequential localized concept edits measuring target gain
   ``Delta_target`` vs. unrelated-concept SAE drift ``Delta_unrel`` and held-out
   fluency NLL across 4 paradigms:
     (1) Track-2 Compositional Concept-DAG (localized surgical sub-DAG/macro edit),
     (2) Continual Rank-4 LoRA-SFT (pure-PyTorch reversible rank-4 LoRA on frozen
         LLM attention/MLP projections — handles both ``nn.Linear`` and GPT-2 ``Conv1D``!),
     (3) Random token swaps (random single-token replacements of one text, of which the
         best is kept if it raises the target; no gradient is used),
     (4) Direct-Objective Evolution (same Concept-DAG without BALD/branching/localization).
3. ``CrossFamilyTransferAuditor``:
   Fits clean DiffMean linear concept probes on a held-out external model family
   (e.g., ``GPT-2``, ``Pythia-160M``, ``Qwen2.5-1.5B``, or ``Llama-3.2-1B`` +
   optional external ``PureTorchSAE``) using the same curated concept reference
   examples and scores ``Gemma``-evolved elites by probe z-score and AUROC. A z-score
   standardized by the null texts of the probe fit is positive in expectation for any
   unseen text; the z-score against the held-out null texts has no such offset for
   texts drawn like them.
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from efe_picbreeder.stats import paired_t_interval

from llm_efe_picbreeder.diagnostics.diversity_metrics import exact_sign_flip_pvalue
from llm_efe_picbreeder.teacher.concept_curator import (
    DiffMeanProbeBank,
    fit_diffmean_probes,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# 1. ISTA Sparse-Code Admission Check (Barin-Pacela 2603.28744)
# ---------------------------------------------------------------------------


@dataclass
class ISTACheckResult:
    """Comparison of 1-step amortized SAE encoding vs. 5-step decoder-grounded ISTA."""

    a_amortized: torch.Tensor  # (B, D_SAE or M) float32
    a_ista: torch.Tensor  # (B, D_SAE or M) float32
    recon_mse_before: torch.Tensor  # (B,) float32
    recon_mse_after: torch.Tensor  # (B,) float32
    recon_improvement_frac: float
    code_cosine_agreement: torch.Tensor  # (B,) float32
    top1_concept_preserved: torch.Tensor  # (B,) bool
    target_retention_ratio: torch.Tensor  # (B,) float32
    amortization_gap: torch.Tensor  # (B,) float32
    is_verified_concept: torch.Tensor  # (B,) bool
    effective_lr: float
    n_steps: int

    def to_summary_dict(self) -> dict[str, float]:
        return {
            "n_samples": float(self.recon_mse_before.numel()),
            "n_steps": float(self.n_steps),
            "effective_lr": float(self.effective_lr),
            "mean_recon_mse_before": float(self.recon_mse_before.mean().item()),
            "mean_recon_mse_after": float(self.recon_mse_after.mean().item()),
            "recon_improvement_frac": float(self.recon_improvement_frac),
            "mean_code_cosine_agreement": float(self.code_cosine_agreement.mean().item()),
            "top1_preserved_rate": float(self.top1_concept_preserved.float().mean().item()),
            "mean_target_retention_ratio": float(self.target_retention_ratio.mean().item()),
            "mean_amortization_gap": float(self.amortization_gap.mean().item()),
            "verified_concept_rate": float(self.is_verified_concept.float().mean().item()),
        }


@torch.no_grad()
def _estimate_spectral_norm_sq(mat: torch.Tensor, n_iters: int = 8) -> float:
    """Fast deterministic power-iteration estimate of ``||mat||_2^2`` for ISTA step stability."""
    rows, cols = int(mat.shape[0]), int(mat.shape[1])
    if rows == 0 or cols == 0:
        return 1.0
    v = torch.ones((cols,), dtype=torch.float32, device=mat.device)
    v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
    sigma_sq = 1.0
    for _ in range(n_iters):
        u = mat @ v
        u_norm = float(torch.linalg.vector_norm(u).item())
        if u_norm <= 1e-12:
            return 1.0
        u = u / u_norm
        v = mat.T @ u
        v_norm = float(torch.linalg.vector_norm(v).item())
        if v_norm <= 1e-12:
            return 1.0
        v = v / v_norm
        sigma_sq = v_norm * v_norm
    return max(sigma_sq, 1e-6)


@torch.no_grad()
def ista_sparse_code_check(
    h: torch.Tensor,
    sae: PureTorchSAE,
    *,
    n_steps: int = 5,
    lr: float = 0.2,
    l1_lambda: float | torch.Tensor | Sequence[float] | None = None,
    concept_idx: torch.Tensor | None = None,
    min_retention_ratio: float = 0.50,
) -> ISTACheckResult:
    """Run ``n_steps`` non-negative ISTA steps against frozen ``W_dec`` (Barin-Pacela 2603.28744).

    Minimizes the exact sparse-coding objective:
        ``min_{a >= 0} 0.5 * ||(h_proc - b_dec) - a W_dec||_2^2 + lambda * ||a||_1``
    starting from the 1-step amortized SAE encoder code ``a_0 = sae.encode(h)``.

    Uses spectral-norm-guarded step sizing plus per-step monotonic backtracking so
    reconstruction error and sparse-coding objective provably improve without
    divergence across any SAE width ``D_SAE``.
    """
    if sae.W_dec is None:
        raise ValueError("ista_sparse_code_check requires a PureTorchSAE with W_dec loaded.")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")

    orig_ndim = h.ndim
    if orig_ndim == 1:
        h_in = h.unsqueeze(0)
    elif orig_ndim == 2:
        h_in = h
    elif orig_ndim == 3:
        h_in = h.reshape(-1, int(h.shape[-1]))
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D residual tensor, got shape {tuple(h.shape)}.")

    dev = sae.W_dec.device
    w_dec = sae.W_dec.detach().to(device=dev, dtype=torch.float32)  # (D_SAE, d_model)
    b_dec = sae.b_dec.detach().to(device=dev, dtype=torch.float32)  # (d_model,)

    h_proc = sae.preprocess_input(h_in).to(device=dev, dtype=torch.float32)  # (B, d_model)
    y = h_proc - b_dec.unsqueeze(0)  # target centered residual (B, d_model)
    b_size, d_model = int(y.shape[0]), int(y.shape[1])

    a0 = sae.encode(h_in, concept_idx=None).to(device=dev, dtype=torch.float32)  # (B, D_SAE)

    # Calibrate tiny sparsity weight lambda independently per sample (or use caller's fixed
    # scalar / per-concept vector) so ISTA results never depend on batch composition.
    if l1_lambda is not None:
        if isinstance(l1_lambda, torch.Tensor):
            lam = l1_lambda.detach().to(device=dev, dtype=torch.float32)
            if lam.ndim == 1 and int(lam.shape[0]) == int(a0.shape[-1]):
                lam = lam.unsqueeze(0)
            elif lam.ndim == 1 and int(lam.shape[0]) == b_size:
                lam = lam.unsqueeze(-1)
        elif isinstance(l1_lambda, (list, tuple)):
            lam = torch.tensor(list(l1_lambda), dtype=torch.float32, device=dev)
            if lam.ndim == 1 and int(lam.shape[0]) == int(a0.shape[-1]):
                lam = lam.unsqueeze(0)
            elif lam.ndim == 1 and int(lam.shape[0]) == b_size:
                lam = lam.unsqueeze(-1)
        else:
            lam = torch.full((b_size, 1), float(l1_lambda), dtype=torch.float32, device=dev)
    else:
        lam_rows: list[float] = []
        for row_i in range(b_size):
            row_pos = a0[row_i][a0[row_i] > 0]
            med_i = float(torch.median(row_pos).item()) if int(row_pos.numel()) > 0 else 1.0
            lam_rows.append(max(1e-4, 0.02 * med_i))
        lam = torch.tensor(lam_rows, dtype=torch.float32, device=dev).unsqueeze(-1)  # (B, 1)

    def _recon_mse(code: torch.Tensor) -> torch.Tensor:
        resid = (code @ w_dec) - y
        return resid.pow(2).mean(dim=-1)

    def _objective(code: torch.Tensor) -> torch.Tensor:
        resid = (code @ w_dec) - y
        return 0.5 * resid.pow(2).sum(dim=-1) + (lam * code.abs()).sum(dim=-1)

    mse_before = _recon_mse(a0)
    lip_sq = _estimate_spectral_norm_sq(w_dec, n_iters=8)
    # Guard against divergence when overcomplete W_dec has ||W_dec||_2^2 > 1 / lr
    eta = min(float(lr), 0.95 / max(lip_sq, 1.0))

    a_cur = a0.clone()
    cur_obj = _objective(a_cur)
    for _ in range(int(n_steps)):
        resid = (a_cur @ w_dec) - y  # (B, d_model)
        grad = resid @ w_dec.T  # (B, D_SAE)

        # Per-sample backtracking guarantee: each sample shrinks its own step size
        # independently so batch composition never alters any sample's trajectory.
        step_eta = torch.full((b_size, 1), eta, dtype=torch.float32, device=dev)
        pending = torch.ones((b_size,), dtype=torch.bool, device=dev)
        any_accepted = False
        for _bt in range(6):
            cand = F.relu(a_cur - step_eta * grad - step_eta * lam)
            cand_obj = _objective(cand)
            improved = pending & (cand_obj <= cur_obj + 1e-8)
            if bool(improved.any().item()):
                a_cur = torch.where(improved.unsqueeze(-1), cand, a_cur)
                cur_obj = torch.where(improved, cand_obj, cur_obj)
                pending = pending & (~improved)
                any_accepted = True
            if not bool(pending.any().item()):
                break
            step_eta = torch.where(pending.unsqueeze(-1), step_eta * 0.5, step_eta)
        if not any_accepted:
            break

    mse_after = _recon_mse(a_cur)
    improv_frac = float(
        ((mse_before - mse_after) / mse_before.clamp_min(1e-8)).mean().item()
    )

    if concept_idx is not None:
        idx = torch.as_tensor(concept_idx, dtype=torch.long, device=dev)
        a0_view = a0.index_select(-1, idx)
        a1_view = a_cur.index_select(-1, idx)
    else:
        a0_view = a0
        a1_view = a_cur

    a0_norm = F.normalize(a0_view, p=2, dim=-1, eps=1e-8)
    a1_norm = F.normalize(a1_view, p=2, dim=-1, eps=1e-8)
    cos_agree = (a0_norm * a1_norm).sum(dim=-1).clamp(-1.0, 1.0)

    eps_active = 1e-6
    top0 = a0_view.argmax(dim=-1)
    top1 = a1_view.argmax(dim=-1)

    row_ids = torch.arange(b_size, device=dev)
    top0_before = a0_view[row_ids, top0]
    top0_after = a1_view[row_ids, top0]
    has_active = (top0_before > eps_active) & (top0_after > eps_active)
    top_preserved = (top0 == top1) & (top0_before > eps_active)
    retention = torch.where(
        top0_before > eps_active,
        top0_after / top0_before.clamp_min(eps_active),
        torch.zeros_like(top0_before),
    )

    gap = torch.linalg.vector_norm(a1_view - a0_view, dim=-1) / torch.linalg.vector_norm(
        a1_view, dim=-1
    ).clamp_min(1e-6)
    verified = has_active & top_preserved & (retention >= float(min_retention_ratio))

    return ISTACheckResult(
        a_amortized=a0_view.detach().cpu(),
        a_ista=a1_view.detach().cpu(),
        recon_mse_before=mse_before.detach().cpu(),
        recon_mse_after=mse_after.detach().cpu(),
        recon_improvement_frac=improv_frac,
        code_cosine_agreement=cos_agree.detach().cpu(),
        top1_concept_preserved=top_preserved.detach().cpu(),
        target_retention_ratio=retention.detach().cpu(),
        amortization_gap=gap.detach().cpu(),
        is_verified_concept=verified.detach().cpu(),
        effective_lr=float(eta),
        n_steps=int(n_steps),
    )


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Reversible Rank-4 LoRA Adapter (nn.Linear & GPT-2 Conv1D)
# ---------------------------------------------------------------------------


class LoRAAdapterLayer(nn.Module):
    """Lightweight pure-PyTorch rank-``r`` LoRA wrapper supporting ``nn.Linear`` & GPT-2 ``Conv1D``."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")

        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        if isinstance(base_layer, nn.Linear):
            in_f = int(base_layer.in_features)
            out_f = int(base_layer.out_features)
            dev = base_layer.weight.device
            base_dtype = base_layer.weight.dtype
        elif hasattr(base_layer, "weight") and hasattr(base_layer, "nf"):
            # HuggingFace transformers.pytorch_utils.Conv1D: weight shape (in_features, nf)
            w = base_layer.weight
            in_f = int(w.shape[0])
            out_f = int(w.shape[1])
            dev = w.device
            base_dtype = w.dtype
        else:
            raise TypeError(f"Unsupported layer type for LoRAAdapterLayer: {type(base_layer).__name__}")

        self.in_features = in_f
        self.out_features = out_f
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.base_dtype = base_dtype

        # Train LoRA factors in float32 for stable CPU Adam updates regardless of BF16 base weights
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_f32 = x.float()
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


def _find_lora_target_blocks(
    model: nn.Module,
    *,
    hook_layer: int | None,
    max_layers: int,
    hook_site: str = "resid_post",
    end_layer: int | None = None,
) -> list[nn.Module]:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = list(model.transformer.h)
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = list(model.model.layers)
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        layers = list(model.gpt_neox.layers)
    else:
        return [model]

    n_layers = len(layers)
    if end_layer is not None:
        end_idx = max(1, min(n_layers, int(end_layer)))
    elif hook_layer is not None:
        if str(hook_site) == "resid_pre":
            # resid_pre at hook_layer reads output of layers 0 .. hook_layer - 1
            end_idx = max(1, min(n_layers, int(hook_layer)))
        else:
            end_idx = min(n_layers, int(hook_layer) + 1)
    else:
        end_idx = n_layers
    start_idx = max(0, end_idx - max(1, int(max_layers)))
    return layers[start_idx:end_idx]


def _attach_reversible_lora(
    model: nn.Module,
    *,
    hook_layer: int | None = None,
    hook_site: str = "resid_post",
    end_layer: int | None = None,
    max_layers: int = 2,
    rank: int = 4,
    alpha: float = 8.0,
    target_keywords: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_proj",
        "down_proj",
        "gate_proj",
        "c_attn",
        "c_proj",
        "c_fc",
        "query_key_value",
        "dense",
    ),
) -> tuple[list[tuple[nn.Module, str, nn.Module]], list[nn.Parameter]]:
    """Attach pure-PyTorch LoRA adapters reversibly without mutating frozen base weights."""
    blocks = _find_lora_target_blocks(
        model,
        hook_layer=hook_layer,
        max_layers=max_layers,
        hook_site=hook_site,
        end_layer=end_layer,
    )
    handles: list[tuple[nn.Module, str, nn.Module]] = []
    lora_params: list[nn.Parameter] = []

    for blk in blocks:
        for mod_name, module in list(blk.named_modules()):
            if not mod_name:
                continue
            leaf_name = mod_name.split(".")[-1]
            if not any(kw == leaf_name or kw in leaf_name for kw in target_keywords):
                continue
            is_supported = isinstance(module, nn.Linear) or (
                hasattr(module, "weight") and hasattr(module, "nf")
            )
            if not is_supported or isinstance(module, LoRAAdapterLayer):
                continue
            # Resolve parent container module
            parent = blk
            parts = mod_name.split(".")
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            adapter = LoRAAdapterLayer(module, rank=rank, alpha=alpha)
            setattr(parent, parts[-1], adapter)
            handles.append((parent, parts[-1], module))
            lora_params.extend([adapter.lora_A, adapter.lora_B])

    return handles, lora_params


def _detach_reversible_lora(handles: Sequence[tuple[nn.Module, str, nn.Module]]) -> None:
    """Restore original frozen layers identically after Continual LoRA-SFT finishes."""
    for parent, attr_name, orig_module in handles:
        setattr(parent, attr_name, orig_module)


# ---------------------------------------------------------------------------
# 3. ContinualEditRetentionBenchmark (Phase 5 Table 5 — 4 Paradigms)
# ---------------------------------------------------------------------------


@dataclass
class ConceptEditSpec:
    """Specification of one localized sequential concept edit."""

    edit_id: int
    target_concept_idx: int
    target_concept_label: str
    target_texts: list[str]
    target_node_id: int | None = None
    new_symbol_id: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContinualEditStepResult:
    """Per-edit measurements: target gain vs. unrelated-concept SAE drift & fluency."""

    step: int
    target_concept_idx: int
    target_concept_label: str
    delta_target: float
    delta_unrel_mean: float
    delta_unrel_max: float
    prev_edited_forgetting_mean: float
    held_out_nll_before: float
    held_out_nll_after: float
    held_out_nll_drift: float
    wall_time_s: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "target_concept_idx": int(self.target_concept_idx),
            "target_concept_label": str(self.target_concept_label),
            "delta_target": float(self.delta_target),
            "delta_unrel_mean": float(self.delta_unrel_mean),
            "delta_unrel_max": float(self.delta_unrel_max),
            "prev_edited_forgetting_mean": float(self.prev_edited_forgetting_mean),
            "held_out_nll_before": float(self.held_out_nll_before),
            "held_out_nll_after": float(self.held_out_nll_after),
            "held_out_nll_drift": float(self.held_out_nll_drift),
            "wall_time_s": float(self.wall_time_s),
            "extra": dict(self.extra),
        }


@dataclass
class ContinualMethodSummary:
    """Aggregated continual-edit retention summary for one paradigm."""

    method_name: str
    steps: list[ContinualEditStepResult]
    mean_delta_target: float
    mean_delta_unrel: float
    max_delta_unrel: float
    mean_prev_edited_forgetting: float  # over the edits that follow an edit of another concept; NaN if there is none
    # Under ``nll_protocol="unified_mean"`` the next two average the NLL of the edited text with that of the held-out
    # corpus, so they move even if the model does not; ``extra`` of each step holds the two apart.
    mean_held_out_nll_after: float
    mean_held_out_nll_drift: float
    selectivity_ratio: float  # mean_delta_target / (mean_delta_unrel + 1e-4); NaN if the drift cannot be nonzero
    total_wall_time_s: float
    drift_zero_by_construction: bool = False  # separate texts: the drift comparison is not a test

    def to_dict(self) -> dict[str, Any]:
        return {
            "method_name": self.method_name,
            "num_steps": len(self.steps),
            "mean_delta_target": float(self.mean_delta_target),
            "mean_delta_unrel": float(self.mean_delta_unrel),
            "max_delta_unrel": float(self.max_delta_unrel),
            "mean_prev_edited_forgetting": float(self.mean_prev_edited_forgetting),
            "mean_held_out_nll_after": float(self.mean_held_out_nll_after),
            "mean_held_out_nll_drift": float(self.mean_held_out_nll_drift),
            "selectivity_ratio": float(self.selectivity_ratio),
            "total_wall_time_s": float(self.total_wall_time_s),
            "drift_zero_by_construction": bool(self.drift_zero_by_construction),
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class ContinualEditBenchmarkReport:
    """Side-by-side Phase 5 Continual-Edit Retention report across all 4 paradigms."""

    methods: dict[str, ContinualMethodSummary]

    def to_dict(self) -> dict[str, Any]:
        return {k: v.to_dict() for k, v in self.methods.items()}


def _aggregate_method_summary(
    method_name: str, steps: list[ContinualEditStepResult]
) -> ContinualMethodSummary:
    if not steps:
        return ContinualMethodSummary(
            method_name=method_name,
            steps=[],
            mean_delta_target=0.0,
            mean_delta_unrel=0.0,
            max_delta_unrel=0.0,
            mean_prev_edited_forgetting=0.0,
            mean_held_out_nll_after=0.0,
            mean_held_out_nll_drift=0.0,
            selectivity_ratio=0.0,
            total_wall_time_s=0.0,
        )
    n = float(len(steps))
    mean_tgt = sum(s.delta_target for s in steps) / n
    mean_unrel = sum(s.delta_unrel_mean for s in steps) / n
    max_unrel = max(s.delta_unrel_max for s in steps)
    # The first edit has no earlier edits, so its 0.0 is not a measurement and stays out of the mean.
    later = [s for i, s in enumerate(steps) if any(p.target_concept_idx != s.target_concept_idx for p in steps[:i])]
    mean_prev = sum(s.prev_edited_forgetting_mean for s in later) / len(later) if later else float("nan")
    mean_nll = sum(s.held_out_nll_after for s in steps) / n
    mean_nll_drift = sum(s.held_out_nll_drift for s in steps) / n
    by_construction = all(bool(s.extra.get("drift_zero_by_construction", False)) for s in steps)
    # A ratio over a drift that cannot be nonzero measures nothing.
    sel_ratio = float("nan") if by_construction else mean_tgt / (abs(mean_unrel) + 1e-4)
    wall = sum(s.wall_time_s for s in steps)
    return ContinualMethodSummary(
        method_name=method_name,
        steps=steps,
        mean_delta_target=float(mean_tgt),
        mean_delta_unrel=float(mean_unrel),
        max_delta_unrel=float(max_unrel),
        mean_prev_edited_forgetting=float(mean_prev),
        mean_held_out_nll_after=float(mean_nll),
        mean_held_out_nll_drift=float(mean_nll_drift),
        selectivity_ratio=float(sel_ratio),
        total_wall_time_s=float(wall),
        drift_zero_by_construction=by_construction,
    )


def _compute_concept_drifts(
    scores_before: torch.Tensor,  # (M,)
    scores_after: torch.Tensor,  # (M,)
    target_idx: int,
    prev_edited_indices: set[int],
    probed_indices: Sequence[int] | set[int] | None = None,
) -> tuple[float, float, float, float]:
    """Compute ``(delta_target, delta_unrel_mean, delta_unrel_max, prev_edited_forgetting)``.

    When ``probed_indices`` is provided, unrelated drift is averaged strictly over the
    probed non-target concept IDs so sparse probe vectors are never diluted by unprobed
    zero-padded entries.
    """
    b = scores_before.detach().cpu().float().reshape(-1)
    a = scores_after.detach().cpu().float().reshape(-1)
    m = int(b.numel())
    delta_tgt = float((a[target_idx] - b[target_idx]).item()) if 0 <= target_idx < m else 0.0

    diff_abs = (a - b).abs()
    if probed_indices is not None:
        unrel_mask = torch.zeros((m,), dtype=torch.bool)
        for idx in probed_indices:
            ii = int(idx)
            if 0 <= ii < m and ii != target_idx:
                unrel_mask[ii] = True
    else:
        unrel_mask = torch.ones((m,), dtype=torch.bool)
        if 0 <= target_idx < m:
            unrel_mask[target_idx] = False
    if bool(unrel_mask.any().item()):
        unrel_mean = float(diff_abs[unrel_mask].mean().item())
        unrel_max = float(diff_abs[unrel_mask].max().item())
    else:
        unrel_mean = 0.0
        unrel_max = 0.0

    prev_ids = [idx for idx in prev_edited_indices if idx != target_idx and 0 <= idx < m]
    if prev_ids:
        # Forgetting on previously edited concepts: drop in their concept activation (clamped >= 0)
        drops = [(b[idx] - a[idx]).clamp_min(0.0).item() for idx in prev_ids]
        prev_forget = float(sum(drops) / len(drops))
    else:
        prev_forget = 0.0

    return delta_tgt, unrel_mean, unrel_max, prev_forget


def _target_scores(scores_before: torch.Tensor, scores_after: torch.Tensor, target_idx: int) -> dict[str, float]:
    """Activation of the target before and after an edit; a method that starts near the ceiling of 1 cannot gain."""
    b, a = (s.detach().cpu().float().reshape(-1) for s in (scores_before, scores_after))
    if not 0 <= target_idx < int(b.numel()):
        return {}
    return {"target_score_before": float(b[target_idx].item()), "target_score_after": float(a[target_idx].item())}


def _compute_causal_lm_nll(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    device: torch.device,
    max_length: int = 96,
) -> float:
    """Compute mean per-token cross-entropy NLL across ``texts`` under ``model``."""
    if not texts:
        return 0.0
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    )
    bos_id = getattr(tokenizer, "bos_token_id", None)
    seqs: list[list[int]] = []
    for t in texts:
        ids = [int(tok) for tok in tokenizer.encode(str(t), add_special_tokens=False)][: max_length - 1]
        if bos_id is not None:
            ids = [int(bos_id)] + ids
        if len(ids) < 2:
            ids = ids + [pad_id] * (2 - len(ids))
        seqs.append(ids)

    max_s = max(len(s) for s in seqs)
    b_size = len(seqs)
    input_ids = torch.full((b_size, max_s), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((b_size, max_s), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[i, : len(s)] = 1

    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        mask = attn[:, 1:].float()
        loss_tok = F.cross_entropy(
            logits.reshape(-1, int(logits.shape[-1])),
            targets.reshape(-1),
            reduction="none",
        ).reshape(b_size, -1)
        per_seq = (loss_tok * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return float(per_seq.mean().item())


class ContinualEditRetentionBenchmark:
    """Phase 5 Compositional UFR Benchmark comparing 4 continual-edit paradigms.

    Paradigms compared under sequential localized concept edits:
      1. ``track2_concept_dag`` — localized surgical sub-DAG/macro edit;
      2. ``continual_lora_sft`` — pure-PyTorch rank-4 LoRA on frozen LLM attention/MLP;
      3. ``gcg_discrete_swap`` — random token swaps, the best of which is kept (the key is
         historical: the method has no gradient and is not greedy coordinate gradient, GCG);
      4. ``direct_objective_evolution`` — unconstrained global Concept-DAG evolution
         without BALD/branching/surgical localization.
    """

    def run_track2_concept_dag(
        self,
        edit_specs: Sequence[ConceptEditSpec],
        archive_dags: dict[int, Any] | Any,
        *,
        realize_fn: Callable[[Sequence[Any]], list[str]],
        apply_localized_edit_fn: Callable[[Any, ConceptEditSpec, random.Random], Any],
        score_texts_fn: Callable[[Sequence[str]], torch.Tensor],
        compute_nll_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
        held_out_texts: Sequence[str] | None = None,
        nll_protocol: str = "unified_mean",
        seed: int = 42,
    ) -> ContinualMethodSummary:
        """Sequential localized surgical Concept-DAG edits with non-tautological drift & unified NLL.

        Evaluates BOTH:
          - Off-diagonal cross-concept drift on the edited artifact itself (non-tautological
            even when per-niche DAGs do not share parameters), AND
          - Cross-niche library drift across all other concepts (capturing interference
            whenever niches share a mutable macro library or shared multi-concept DAG).
        Also supports passing a single shared multi-concept DAG directly (non-dict
        ``archive_dags``), matching the shared-artifact protocol of the token swaps and of Direct.
        """
        rng = random.Random(int(seed))
        ho_list = [str(t) for t in held_out_texts] if held_out_texts else []
        frozen_corpus_nll: float | None = None
        if compute_nll_fn is not None and ho_list:
            frozen_corpus_nll = float(
                compute_nll_fn(ho_list).detach().cpu().float().mean().item()
            )

        def _eval_unified_nll(edited_text: str) -> tuple[float, float, float]:
            if compute_nll_fn is None:
                return 0.0, 0.0, 0.0
            art_nll = float(
                compute_nll_fn([edited_text]).detach().cpu().float().mean().item()
            )
            if frozen_corpus_nll is not None:
                if nll_protocol == "held_out_corpus":
                    uni = frozen_corpus_nll
                elif nll_protocol == "edited_artifact":
                    uni = art_nll
                else:
                    uni = 0.5 * (art_nll + frozen_corpus_nll)
                return float(uni), art_nll, frozen_corpus_nll
            return art_nll, art_nll, art_nll

        steps: list[ContinualEditStepResult] = []
        prev_edited: set[int] = set()

        # Shared single multi-concept DAG mode (no isolated per-concept copies)
        if not isinstance(archive_dags, dict):
            cur_dag = (
                archive_dags.clone()
                if hasattr(archive_dags, "clone")
                else copy.deepcopy(archive_dags)
            )
            for step_i, spec in enumerate(edit_specs):
                t0 = time.perf_counter()
                before_text = realize_fn([cur_dag])[0]
                before_scores = score_texts_fn([before_text])[0].detach().cpu().float()
                nll_before, art_nll_b, corp_nll_b = _eval_unified_nll(before_text)

                c_t = int(spec.target_concept_idx)
                cur_dag = apply_localized_edit_fn(cur_dag, spec, rng)

                after_text = realize_fn([cur_dag])[0]
                after_scores = score_texts_fn([after_text])[0].detach().cpu().float()
                nll_after, art_nll_a, corp_nll_a = _eval_unified_nll(after_text)

                d_tgt, d_unrel_m, d_unrel_x, prev_f = _compute_concept_drifts(
                    before_scores,
                    after_scores,
                    c_t,
                    prev_edited,
                    # All M concepts minus the target, as in the other shared-artifact arms (ordered_concepts is
                    # a local of run_continual_lora_sft and undefined here).
                    probed_indices=None,
                )
                prev_edited.add(c_t)
                steps.append(
                    ContinualEditStepResult(
                        step=step_i,
                        target_concept_idx=c_t,
                        target_concept_label=spec.target_concept_label,
                        delta_target=d_tgt,
                        delta_unrel_mean=d_unrel_m,
                        delta_unrel_max=d_unrel_x,
                        prev_edited_forgetting_mean=prev_f,
                        held_out_nll_before=nll_before,
                        held_out_nll_after=nll_after,
                        held_out_nll_drift=float(nll_after - nll_before),
                        wall_time_s=float(time.perf_counter() - t0),
                        extra={
                            **_target_scores(before_scores, after_scores, c_t),
                            "substrate_mode": "shared_single_dag",
                            "artifact_offdiag_unrel_mean": d_unrel_m,
                            "artifact_offdiag_unrel_max": d_unrel_x,
                            "library_other_niche_drift_mean": d_unrel_m,
                            "library_other_niche_drift_max": d_unrel_x,
                            "artifact_prev_edited_forgetting": prev_f,
                            "library_prev_edited_forgetting": prev_f,
                            "edited_artifact_nll_before": art_nll_b,
                            "edited_artifact_nll_after": art_nll_a,
                            "corpus_held_out_nll_before": corp_nll_b,
                            "corpus_held_out_nll_after": corp_nll_a,
                            "nll_protocol": nll_protocol if ho_list else "edited_artifact",
                            "edited_text": after_text,
                        },
                    )
                )
            return _aggregate_method_summary("track2_concept_dag", steps)

        # Modular library mode: evaluate BOTH edited-artifact cross-concept off-diagonal drift
        # AND cross-niche library drift (never tautological 0.0!).
        current_dags: dict[int, Any] = {
            int(k): (v.clone() if hasattr(v, "clone") else copy.deepcopy(v))
            for k, v in archive_dags.items()
        }
        ordered_keys = sorted(current_dags.keys())
        key_to_row = {k: i for i, k in enumerate(ordered_keys)}

        def _eval_library_matrix() -> tuple[list[str], torch.Tensor, torch.Tensor]:
            texts = realize_fn([current_dags[k] for k in ordered_keys])
            s_mat = score_texts_fn(texts).detach().cpu().float()  # (K_dags, M)
            m_dim = int(s_mat.shape[-1])
            diag_scores = torch.zeros((m_dim,), dtype=torch.float32)
            for row_i, c_idx in enumerate(ordered_keys):
                if 0 <= c_idx < m_dim:
                    diag_scores[c_idx] = s_mat[row_i, c_idx]
            return texts, s_mat, diag_scores

        for step_i, spec in enumerate(edit_specs):
            t0 = time.perf_counter()
            texts_before, s_mat_before, diag_before = _eval_library_matrix()
            c_t = int(spec.target_concept_idx)
            if c_t not in key_to_row:
                raise KeyError(
                    f"Target concept index {c_t} ({spec.target_concept_label!r}) not found in "
                    f"archive_dags (available keys: {ordered_keys}). Refusing silent fallback to row 0."
                )
            row_t = key_to_row[c_t]
            edited_before = s_mat_before[row_t]  # (M,)
            nll_before, art_nll_b, corp_nll_b = _eval_unified_nll(texts_before[row_t])

            current_dags[c_t] = apply_localized_edit_fn(current_dags[c_t], spec, rng)

            texts_after, s_mat_after, diag_after = _eval_library_matrix()
            edited_after = s_mat_after[row_t]  # (M,)
            nll_after, art_nll_a, corp_nll_a = _eval_unified_nll(texts_after[row_t])

            d_tgt, art_unrel_m, art_unrel_x, art_prev_f = _compute_concept_drifts(
                edited_before, edited_after, c_t, prev_edited
            )
            _, lib_unrel_m, lib_unrel_x, lib_prev_f = _compute_concept_drifts(
                diag_before, diag_after, c_t, prev_edited, probed_indices=ordered_keys
            )

            # The entries of this library are separate texts, so editing one cannot move another: the drift of
            # the untouched entries on their own concepts is zero by construction, and a comparison of it with
            # a method that edits shared weights cannot fail. How far the edited text's own scores move on the
            # other concepts is a different quantity. It is reported beside the drift (``artifact_offdiag_*``)
            # and is not merged into it.
            d_unrel_m, d_unrel_x, prev_f = lib_unrel_m, lib_unrel_x, lib_prev_f

            prev_edited.add(c_t)
            steps.append(
                ContinualEditStepResult(
                    step=step_i,
                    target_concept_idx=c_t,
                    target_concept_label=spec.target_concept_label,
                    delta_target=d_tgt,
                    delta_unrel_mean=d_unrel_m,
                    delta_unrel_max=d_unrel_x,
                    prev_edited_forgetting_mean=prev_f,
                    held_out_nll_before=nll_before,
                    held_out_nll_after=nll_after,
                    held_out_nll_drift=float(nll_after - nll_before),
                    wall_time_s=float(time.perf_counter() - t0),
                    extra={
                        **_target_scores(edited_before, edited_after, c_t),
                        "substrate_mode": "modular_library_offdiag_and_shared",
                        "drift_zero_by_construction": True,
                        "artifact_offdiag_unrel_mean": art_unrel_m,
                        "artifact_offdiag_unrel_max": art_unrel_x,
                        "library_other_niche_drift_mean": lib_unrel_m,
                        "library_other_niche_drift_max": lib_unrel_x,
                        "artifact_prev_edited_forgetting": art_prev_f,
                        "library_prev_edited_forgetting": lib_prev_f,
                        "edited_artifact_nll_before": art_nll_b,
                        "edited_artifact_nll_after": art_nll_a,
                        "corpus_held_out_nll_before": corp_nll_b,
                        "corpus_held_out_nll_after": corp_nll_a,
                        "nll_protocol": nll_protocol if ho_list else "edited_artifact",
                        "edited_text": texts_after[row_t],
                    },
                )
            )

        return _aggregate_method_summary("track2_concept_dag", steps)

    def run_continual_lora_sft(
        self,
        edit_specs: Sequence[ConceptEditSpec],
        probe_texts_by_concept: dict[int, str],
        held_out_texts: Sequence[str],
        *,
        teacher: LLMTeacherSAEEncoder,
        score_sae_fn: Callable[[LLMTeacherSAEEncoder, Sequence[str]], torch.Tensor],
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        steps_per_edit: int = 12,
        lr: float = 2e-3,
        max_lora_layers: int = 2,
        max_length: int = 96,
        nll_protocol: str = "unified_mean",
        seed: int = 42,
    ) -> ContinualMethodSummary:
        """Sequential pure-PyTorch rank-4 LoRA-SFT on frozen LLM attention/MLP projections.

        Base weights remain frozen and are restored 100% identically upon exit.
        """
        torch.manual_seed(int(seed))
        model = teacher.model
        tokenizer = teacher.tokenizer
        device = teacher.device

        ordered_concepts = sorted(int(k) for k in probe_texts_by_concept.keys())
        probe_list = [str(probe_texts_by_concept[k]) for k in ordered_concepts]
        ho_list = [str(t) for t in held_out_texts] if held_out_texts else []
        pad_id = int(
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
        )
        bos_id = getattr(tokenizer, "bos_token_id", None)

        def _invalidate_prefix_cache() -> None:
            pc = getattr(teacher, "_prefix_cache", None)
            if isinstance(pc, dict):
                pc.clear()

        teacher_hook_site = str(getattr(teacher, "hook_site", "resid_post"))
        teacher_prefix_layers = getattr(teacher, "num_prefix_layers", None)
        handles, lora_params = _attach_reversible_lora(
            model,
            hook_layer=teacher.hook_layer,
            hook_site=teacher_hook_site,
            end_layer=(
                int(teacher_prefix_layers)
                if teacher_prefix_layers is not None and int(teacher_prefix_layers) > 0
                else None
            ),
            max_layers=max_lora_layers,
            rank=lora_rank,
            alpha=lora_alpha,
        )
        if not lora_params:
            raise RuntimeError(
                "Could not attach any LoRA adapters to teacher.model; check target_keywords."
            )

        steps: list[ContinualEditStepResult] = []
        prev_edited: set[int] = set()

        def _eval_probes(target_probe_text: str) -> tuple[torch.Tensor, float, float, float]:
            model.eval()
            _invalidate_prefix_cache()
            s_mat = score_sae_fn(teacher, probe_list).detach().cpu().float()  # (K_probes, M)
            m_dim = int(s_mat.shape[-1])
            diag = torch.zeros((m_dim,), dtype=torch.float32)
            for row_i, c_idx in enumerate(ordered_concepts):
                if 0 <= c_idx < m_dim:
                    diag[c_idx] = s_mat[row_i, c_idx]
            art_nll = _compute_causal_lm_nll(
                model, tokenizer, [target_probe_text], device=device, max_length=max_length
            )
            if ho_list:
                corp_nll = _compute_causal_lm_nll(
                    model, tokenizer, ho_list, device=device, max_length=max_length
                )
                if nll_protocol == "held_out_corpus":
                    uni_nll = corp_nll
                elif nll_protocol == "edited_artifact":
                    uni_nll = art_nll
                else:
                    uni_nll = 0.5 * (art_nll + corp_nll)
            else:
                corp_nll = art_nll
                uni_nll = art_nll
            return diag, float(uni_nll), float(art_nll), float(corp_nll)

        try:
            _invalidate_prefix_cache()
            opt = torch.optim.Adam(lora_params, lr=float(lr))

            for step_i, spec in enumerate(edit_specs):
                t0 = time.perf_counter()
                c_t = int(spec.target_concept_idx)
                target_probe_txt = str(
                    probe_texts_by_concept.get(
                        c_t,
                        spec.target_texts[0] if spec.target_texts else "concept",
                    )
                )
                before_scores, nll_before, art_nll_b, corp_nll_b = _eval_probes(target_probe_txt)

                # Tokenize edit target texts for causal LM fine-tuning
                train_texts = [str(t) for t in spec.target_texts if str(t).strip()]
                if not train_texts:
                    train_texts = [target_probe_txt]

                seqs: list[list[int]] = []
                for txt in train_texts:
                    ids = [
                        int(tok)
                        for tok in tokenizer.encode(txt, add_special_tokens=False)
                    ][: max_length - 1]
                    if bos_id is not None:
                        ids = [int(bos_id)] + ids
                    if len(ids) < 2:
                        ids = ids + [pad_id] * (2 - len(ids))
                    seqs.append(ids)

                max_s = max(len(s) for s in seqs)
                b_tr = len(seqs)
                inp = torch.full((b_tr, max_s), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((b_tr, max_s), dtype=torch.long, device=device)
                for r_i, s in enumerate(seqs):
                    inp[r_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    att[r_i, : len(s)] = 1

                model.train()
                final_loss = 0.0
                for _ in range(int(steps_per_edit)):
                    opt.zero_grad(set_to_none=True)
                    out = model(input_ids=inp, attention_mask=att, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    targets = inp[:, 1:]
                    mask = att[:, 1:].float()
                    tok_loss = F.cross_entropy(
                        logits.reshape(-1, int(logits.shape[-1])),
                        targets.reshape(-1),
                        reduction="none",
                    ).reshape(b_tr, -1)
                    loss = (tok_loss * mask).sum() / mask.sum().clamp_min(1.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, max_norm=2.0)
                    opt.step()
                    final_loss = float(loss.item())

                _invalidate_prefix_cache()
                after_scores, nll_after, art_nll_a, corp_nll_a = _eval_probes(target_probe_txt)
                d_tgt, d_unrel_m, d_unrel_x, prev_f = _compute_concept_drifts(
                    before_scores,
                    after_scores,
                    c_t,
                    prev_edited,
                    probed_indices=ordered_concepts,
                )
                prev_edited.add(c_t)

                steps.append(
                    ContinualEditStepResult(
                        step=step_i,
                        target_concept_idx=c_t,
                        target_concept_label=spec.target_concept_label,
                        delta_target=d_tgt,
                        delta_unrel_mean=d_unrel_m,
                        delta_unrel_max=d_unrel_x,
                        prev_edited_forgetting_mean=prev_f,
                        held_out_nll_before=nll_before,
                        held_out_nll_after=nll_after,
                        held_out_nll_drift=float(nll_after - nll_before),
                        wall_time_s=float(time.perf_counter() - t0),
                        extra={
                            **_target_scores(before_scores, after_scores, c_t),
                            "lora_rank": int(lora_rank),
                            "lora_trainable_params": sum(int(p.numel()) for p in lora_params),
                            "final_sft_loss": final_loss,
                            "edited_artifact_nll_before": art_nll_b,
                            "edited_artifact_nll_after": art_nll_a,
                            "corpus_held_out_nll_before": corp_nll_b,
                            "corpus_held_out_nll_after": corp_nll_a,
                            "nll_protocol": nll_protocol if ho_list else "edited_artifact",
                        },
                    )
                )
        finally:
            _detach_reversible_lora(handles)
            _invalidate_prefix_cache()
            model.eval()

        return _aggregate_method_summary("continual_lora_sft", steps)

    def run_gcg_discrete_swap(
        self,
        edit_specs: Sequence[ConceptEditSpec],
        initial_text: str,
        *,
        teacher: LLMTeacherSAEEncoder,
        score_sae_fn: Callable[[LLMTeacherSAEEncoder, Sequence[str]], torch.Tensor],
        compute_nll_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
        held_out_texts: Sequence[str] | None = None,
        nll_protocol: str = "unified_mean",
        n_steps: int = 12,
        candidates_per_step: int = 16,
        vocab_pool_ids: Sequence[int] | None = None,
        seed: int = 42,
    ) -> ContinualMethodSummary:
        """Random token swaps on one shared token string.

        Each of ``n_steps`` steps per edit draws ``candidates_per_step`` replacements of a single token,
        position and new token (from ``vocab_pool_ids``) both at random, and keeps the one with the highest
        activation of the target if that raises it. No gradient chooses the candidates, unlike in the greedy
        coordinate gradient method (GCG), so this is a weaker baseline. The method name and the key
        ``gcg_discrete_swap`` are those of the stored results.
        """
        rng = random.Random(int(seed))
        tokenizer = teacher.tokenizer
        ho_list = [str(t) for t in held_out_texts] if held_out_texts else []

        def _score_nll(txts: Sequence[str]) -> float:
            if compute_nll_fn is not None:
                return float(compute_nll_fn(txts).detach().cpu().float().mean().item())
            return _compute_causal_lm_nll(
                teacher.model, tokenizer, txts, device=teacher.device
            )

        frozen_corpus_nll: float | None = _score_nll(ho_list) if ho_list else None

        def _eval_unified_nll(edited_text: str) -> tuple[float, float, float]:
            art_nll = _score_nll([edited_text])
            if frozen_corpus_nll is not None:
                if nll_protocol == "held_out_corpus":
                    uni = frozen_corpus_nll
                elif nll_protocol == "edited_artifact":
                    uni = art_nll
                else:
                    uni = 0.5 * (art_nll + frozen_corpus_nll)
                return float(uni), art_nll, frozen_corpus_nll
            return art_nll, art_nll, art_nll

        vocab_size = int(getattr(teacher.model.config, "vocab_size", 64))
        special_ids = {
            tid
            for tid in (
                getattr(tokenizer, "bos_token_id", None),
                getattr(tokenizer, "eos_token_id", None),
                getattr(tokenizer, "pad_token_id", None),
                getattr(tokenizer, "unk_token_id", None),
            )
            if tid is not None
        }
        if vocab_pool_ids is not None:
            pool = [int(t) for t in vocab_pool_ids if int(t) not in special_ids]
        else:
            pool = [tid for tid in range(vocab_size) if tid not in special_ids]
        if not pool:
            pool = list(range(max(1, vocab_size)))

        cur_ids = [int(t) for t in tokenizer.encode(str(initial_text), add_special_tokens=False)]
        if not cur_ids:
            cur_ids = [pool[0], pool[min(1, len(pool) - 1)]]

        steps: list[ContinualEditStepResult] = []
        prev_edited: set[int] = set()

        def _decode(ids: Sequence[int]) -> str:
            return str(tokenizer.decode(list(ids), skip_special_tokens=True))

        for step_i, spec in enumerate(edit_specs):
            t0 = time.perf_counter()
            cur_text = _decode(cur_ids)
            before_scores = score_sae_fn(teacher, [cur_text])[0].detach().cpu().float()
            nll_before, art_nll_b, corp_nll_b = _eval_unified_nll(cur_text)

            c_t = int(spec.target_concept_idx)
            best_ids = list(cur_ids)
            best_score = float(before_scores[c_t].item()) if 0 <= c_t < int(before_scores.numel()) else 0.0
            swaps_accepted = 0

            for _ in range(int(n_steps)):
                cand_id_seqs: list[list[int]] = []
                cand_texts: list[str] = []
                seq_len = len(best_ids)
                for _c in range(int(candidates_per_step)):
                    pos = rng.randrange(seq_len)
                    tok = rng.choice(pool)
                    prop = list(best_ids)
                    prop[pos] = tok
                    cand_id_seqs.append(prop)
                    cand_texts.append(_decode(prop))

                cand_mat = score_sae_fn(teacher, cand_texts).detach().cpu().float()  # (C, M)
                col = cand_mat[:, c_t]
                top_val, top_j = torch.max(col, dim=0)
                if float(top_val.item()) > best_score + 1e-6:
                    best_score = float(top_val.item())
                    best_ids = cand_id_seqs[int(top_j.item())]
                    swaps_accepted += 1

            cur_ids = best_ids
            after_text = _decode(cur_ids)
            after_scores = score_sae_fn(teacher, [after_text])[0].detach().cpu().float()
            nll_after, art_nll_a, corp_nll_a = _eval_unified_nll(after_text)

            d_tgt, d_unrel_m, d_unrel_x, prev_f = _compute_concept_drifts(
                before_scores, after_scores, c_t, prev_edited
            )
            prev_edited.add(c_t)
            steps.append(
                ContinualEditStepResult(
                    step=step_i,
                    target_concept_idx=c_t,
                    target_concept_label=spec.target_concept_label,
                    delta_target=d_tgt,
                    delta_unrel_mean=d_unrel_m,
                    delta_unrel_max=d_unrel_x,
                    prev_edited_forgetting_mean=prev_f,
                    held_out_nll_before=nll_before,
                    held_out_nll_after=nll_after,
                    held_out_nll_drift=float(nll_after - nll_before),
                    wall_time_s=float(time.perf_counter() - t0),
                    extra={
                        **_target_scores(before_scores, after_scores, c_t),
                        "swaps_accepted": swaps_accepted,
                        "edited_text": after_text,
                        "edited_artifact_nll_before": art_nll_b,
                        "edited_artifact_nll_after": art_nll_a,
                        "corpus_held_out_nll_before": corp_nll_b,
                        "corpus_held_out_nll_after": corp_nll_a,
                        "nll_protocol": nll_protocol if ho_list else "edited_artifact",
                    },
                )
            )

        return _aggregate_method_summary("gcg_discrete_swap", steps)

    def run_direct_objective_evolution(
        self,
        edit_specs: Sequence[ConceptEditSpec],
        initial_dag: Any,
        *,
        realize_fn: Callable[[Sequence[Any]], list[str]],
        mutate_global_fn: Callable[[Any, random.Random], Any],
        score_texts_fn: Callable[[Sequence[str]], torch.Tensor],
        compute_nll_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
        held_out_texts: Sequence[str] | None = None,
        nll_protocol: str = "unified_mean",
        gens_per_edit: int = 8,
        pop_size: int = 12,
        seed: int = 42,
    ) -> ContinualMethodSummary:
        """Direct-Objective Evolution baseline (same Concept-DAG without BALD/branching/localization)."""
        rng = random.Random(int(seed))
        ho_list = [str(t) for t in held_out_texts] if held_out_texts else []
        frozen_corpus_nll: float | None = None
        if compute_nll_fn is not None and ho_list:
            frozen_corpus_nll = float(
                compute_nll_fn(ho_list).detach().cpu().float().mean().item()
            )

        def _eval_unified_nll(edited_text: str) -> tuple[float, float, float]:
            if compute_nll_fn is None:
                return 0.0, 0.0, 0.0
            art_nll = float(
                compute_nll_fn([edited_text]).detach().cpu().float().mean().item()
            )
            if frozen_corpus_nll is not None:
                if nll_protocol == "held_out_corpus":
                    uni = frozen_corpus_nll
                elif nll_protocol == "edited_artifact":
                    uni = art_nll
                else:
                    uni = 0.5 * (art_nll + frozen_corpus_nll)
                return float(uni), art_nll, frozen_corpus_nll
            return art_nll, art_nll, art_nll

        cur_dag = initial_dag.clone() if hasattr(initial_dag, "clone") else copy.deepcopy(initial_dag)
        steps: list[ContinualEditStepResult] = []
        prev_edited: set[int] = set()

        for step_i, spec in enumerate(edit_specs):
            t0 = time.perf_counter()
            cur_text = realize_fn([cur_dag])[0]
            before_scores = score_texts_fn([cur_text])[0].detach().cpu().float()
            nll_before, art_nll_b, corp_nll_b = _eval_unified_nll(cur_text)
            c_t = int(spec.target_concept_idx)
            best_dag = cur_dag
            best_val = float(before_scores[c_t].item()) if 0 <= c_t < int(before_scores.numel()) else 0.0

            for _ in range(int(gens_per_edit)):
                pop = [best_dag] + [
                    mutate_global_fn(best_dag, rng) for _k in range(max(1, int(pop_size) - 1))
                ]
                pop_texts = realize_fn(pop)
                s_mat = score_texts_fn(pop_texts).detach().cpu().float()
                col = s_mat[:, c_t]
                top_val, top_j = torch.max(col, dim=0)
                if float(top_val.item()) > best_val:
                    best_val = float(top_val.item())
                    best_dag = pop[int(top_j.item())]

            cur_dag = best_dag
            after_text = realize_fn([cur_dag])[0]
            after_scores = score_texts_fn([after_text])[0].detach().cpu().float()
            nll_after, art_nll_a, corp_nll_a = _eval_unified_nll(after_text)

            d_tgt, d_unrel_m, d_unrel_x, prev_f = _compute_concept_drifts(
                before_scores, after_scores, c_t, prev_edited
            )
            prev_edited.add(c_t)
            steps.append(
                ContinualEditStepResult(
                    step=step_i,
                    target_concept_idx=c_t,
                    target_concept_label=spec.target_concept_label,
                    delta_target=d_tgt,
                    delta_unrel_mean=d_unrel_m,
                    delta_unrel_max=d_unrel_x,
                    prev_edited_forgetting_mean=prev_f,
                    held_out_nll_before=nll_before,
                    held_out_nll_after=nll_after,
                    held_out_nll_drift=float(nll_after - nll_before),
                    wall_time_s=float(time.perf_counter() - t0),
                    extra={
                        **_target_scores(before_scores, after_scores, c_t),
                        "edited_text": after_text,
                        "edited_artifact_nll_before": art_nll_b,
                        "edited_artifact_nll_after": art_nll_a,
                        "corpus_held_out_nll_before": corp_nll_b,
                        "corpus_held_out_nll_after": corp_nll_a,
                        "nll_protocol": nll_protocol if ho_list else "edited_artifact",
                    },
                )
            )

        return _aggregate_method_summary("direct_objective_evolution", steps)


# ---------------------------------------------------------------------------
# 4. CrossFamilyTransferAuditor (Phase 5 Table 6 — Held-Out External Model Family)
# ---------------------------------------------------------------------------


def compute_exact_auroc(
    pos_scores: Sequence[float] | torch.Tensor,
    neg_scores: Sequence[float] | torch.Tensor,
) -> float:
    """Compute exact Mann-Whitney U AUROC in ``[0.0, 1.0]`` with exact tie credit ``0.5``."""
    pos = (
        pos_scores.detach().cpu().double().reshape(-1)
        if isinstance(pos_scores, torch.Tensor)
        else torch.tensor(list(pos_scores), dtype=torch.float64)
    )
    neg = (
        neg_scores.detach().cpu().double().reshape(-1)
        if isinstance(neg_scores, torch.Tensor)
        else torch.tensor(list(neg_scores), dtype=torch.float64)
    )
    n_p, n_n = int(pos.numel()), int(neg.numel())
    if n_p == 0 or n_n == 0:
        return 0.5
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)  # (n_p, n_n)
    wins = (diff > 1e-12).double().sum()
    ties = (diff.abs() <= 1e-12).double().sum()
    return float(((wins + 0.5 * ties) / float(n_p * n_n)).item())


@dataclass
class CrossFamilyTransferReport:
    """Held-out cross-model-family semantic transfer report."""

    external_model_name: str
    num_elites: int
    num_concepts_tested: int
    mean_target_zscore: float
    sd_target_zscore: float  # ddof=1
    positive_z_fraction: float
    mean_auroc: float
    p_value_two_sided: float
    p_value_one_sided_gt0: float
    per_elite_results: list[dict[str, Any]]
    per_concept_summary: dict[str, dict[str, float]]
    zscore_null: str = "fit"  # null texts that standardize the z-scores of the fields above
    zscore_by_null: dict[str, dict[str, Any]] = field(default_factory=dict)  # both readings, see ``_zscore_summary``

    def to_dict(self) -> dict[str, Any]:
        return {
            "external_model_name": self.external_model_name,
            "num_elites": int(self.num_elites),
            "num_concepts_tested": int(self.num_concepts_tested),
            "mean_target_zscore": float(self.mean_target_zscore),
            "sd_target_zscore": float(self.sd_target_zscore),
            "positive_z_fraction": float(self.positive_z_fraction),
            "mean_auroc": float(self.mean_auroc),
            "p_value_two_sided": float(self.p_value_two_sided),
            "p_value_one_sided_gt0": float(self.p_value_one_sided_gt0),
            "per_elite_results": list(self.per_elite_results),
            "per_concept_summary": dict(self.per_concept_summary),
            "zscore_null": str(self.zscore_null),
            "zscore_by_null": dict(self.zscore_by_null),
        }


def _concept_statistics(values: Sequence[float], *, max_exact_n: int, n_mc_perms: int, seed: int) -> dict[str, Any]:
    """Mean over concepts with its 95% t interval and sign-flip p-values; each concept counts once."""
    if not values:
        return {"n": 0}
    mean = sum(values) / len(values)
    p_two, p_one = exact_sign_flip_pvalue(values, max_exact_n=max_exact_n, n_mc_perms=n_mc_perms, seed=seed)
    finite = all(math.isfinite(v) for v in values)
    lo, hi = paired_t_interval(values) if finite else (math.nan, math.nan)
    return {"n": len(values), "mean": mean, "ci95_lo": lo, "ci95_hi": hi, "p_value_two_sided": p_two, "p_value_one_sided_gt0": p_one}


def _zscore_summary(
    z: torch.Tensor, concept_idx: Sequence[int], *, max_exact_n: int, n_mc_perms: int, seed: int
) -> dict[str, Any]:
    r"""Target z-scores of ``E`` texts read by text and by concept.

    ``z`` has shape (E, K_probe) and ``concept_idx`` holds the probe index of each text. ``concepts`` takes the mean
    over the texts of a concept as the unit. ``concepts_minus_other_texts`` subtracts from it the mean score that the
    texts of the other concepts have on the same probe, i.e. what a text of this kind scores without the concept.
    """
    targets = [float(z[i, c].item()) for i, c in enumerate(concept_idx)]
    n = len(targets)
    mean = float(sum(targets) / n)
    sd = float(math.sqrt(sum((v - mean) ** 2 for v in targets) / (n - 1))) if n > 1 else 0.0
    p_two, p_one = exact_sign_flip_pvalue(
        targets, higher_is_better=True, max_exact_n=max_exact_n, n_mc_perms=n_mc_perms, seed=seed
    )
    idx = torch.tensor(list(concept_idx), dtype=torch.long)
    means: list[float] = []
    excess: list[float] = []
    for c in sorted(set(int(k) for k in concept_idx)):
        own = idx == c
        means.append(float(z[own, c].mean().item()))
        if not bool(own.all().item()):
            excess.append(means[-1] - float(z[~own, c].mean().item()))
    stats = {"max_exact_n": max_exact_n, "n_mc_perms": n_mc_perms, "seed": seed}
    return {
        "mean_target_zscore": mean,
        "sd_target_zscore": sd,
        "positive_z_fraction": float(sum(1 for v in targets if v > 0.0) / n),
        "p_value_two_sided": p_two,
        "p_value_one_sided_gt0": p_one,
        "concepts": _concept_statistics(means, **stats),
        "concepts_minus_other_texts": _concept_statistics(excess, **stats),
    }


# Amendment 2026-12-15 (audit L8): the cross-family audit holds out half of the null reference texts.
# Probe standardization (and any whitener a caller fits) uses one half; AUROC negatives and the second
# reading of the z-scores use the other, so the elites are compared with null texts the probes never saw.
CROSS_FAMILY_HELDOUT_NULL_FRACTION: float = 0.5
CROSS_FAMILY_NULL_SPLIT_SEED: int = 0


def split_null_reference_texts(
    texts: Sequence[str],
    *,
    heldout_fraction: float = CROSS_FAMILY_HELDOUT_NULL_FRACTION,
    seed: int = CROSS_FAMILY_NULL_SPLIT_SEED,
) -> tuple[list[str], list[str]]:
    """Seeded split of null reference texts into ``(fit, heldout)``.

    With ``heldout_fraction = 0`` both parts are the full list, which reproduces the earlier in-sample
    protocol. Callers that fit a whitener on null texts must fit it on the ``fit`` part, using the same
    arguments as :meth:`CrossFamilyTransferAuditor.fit_probes`.
    """
    text_list = [str(t) for t in texts]
    frac = float(heldout_fraction)
    if frac <= 0.0 or len(text_list) < 4:
        return list(text_list), list(text_list)
    if not frac < 1.0:
        raise ValueError(f"heldout_fraction must be in [0, 1), got {heldout_fraction}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(len(text_list), generator=gen).tolist()
    n_held = min(len(text_list) - 2, max(2, int(round(frac * len(text_list)))))
    held = [text_list[i] for i in perm[:n_held]]
    fit = [text_list[i] for i in perm[n_held:]]
    return fit, held


class CrossFamilyTransferAuditor:
    """Audits whether evolved elites transfer to an unseen external model family via DiffMean probes.

    Accepts either an ``LLMTeacherSAEEncoder`` (e.g. ``GPT-2``, ``Pythia-160M``,
    ``Qwen2.5-1.5B``, or ``Llama-3.2-1B`` with optional ``EleutherAI/sae-Llama-3.2-1B-131k``)
    OR any callable ``encode_residuals_fn(texts) -> Tensor [N, d]``.
    """

    def __init__(
        self,
        external_model_name: str,
        *,
        external_encoder: LLMTeacherSAEEncoder | None = None,
        encode_residuals_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
        whitening: FrozenWhiteningProjection | None = None,
        max_length: int = 96,
        batch_size: int = 32,
    ) -> None:
        if external_encoder is None and encode_residuals_fn is None:
            raise ValueError("Provide either external_encoder or encode_residuals_fn.")
        self.external_model_name = str(external_model_name)
        self.external_encoder = external_encoder
        self.encode_residuals_fn = encode_residuals_fn
        self.whitening = whitening
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.probe_bank: DiffMeanProbeBank | None = None
        self._null_z: torch.Tensor | None = None
        self.null_split: dict[str, Any] | None = None
        self._null_is_heldout = False

    @torch.inference_mode()
    def _encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        text_list = [str(t) for t in texts]
        if self.encode_residuals_fn is not None:
            raw = self.encode_residuals_fn(text_list).detach().cpu().float()
        else:
            assert self.external_encoder is not None
            chunks: list[torch.Tensor] = []
            for start in range(0, len(text_list), self.batch_size):
                sub = text_list[start : start + self.batch_size]
                enc = self.external_encoder.encode_batch(
                    sub, prefix_kv=None, max_length=self.max_length
                )
                chunks.append(enc.pooled_residual.detach().cpu().float())
            raw = torch.cat(chunks, dim=0)

        if self.whitening is not None and self.whitening.is_frozen:
            return self.whitening.transform(raw, dtype=torch.float32)
        return F.normalize(raw, p=2, dim=-1, eps=1e-12)

    @torch.inference_mode()
    def fit_probes(
        self,
        concept_reference_texts: dict[str, Sequence[str]],
        null_reference_texts: Sequence[str],
        *,
        heldout_null_fraction: float = CROSS_FAMILY_HELDOUT_NULL_FRACTION,
        null_split_seed: int = CROSS_FAMILY_NULL_SPLIT_SEED,
    ) -> DiffMeanProbeBank:
        """Fit corpus-standardized DiffMean linear concept probes on the held-out model family.

        The null texts are split by :func:`split_null_reference_texts`: probes and their null mean and
        SD are fit on one part, and the other part is kept as the null reference that
        :meth:`audit_elites` scores elites against. ``heldout_null_fraction = 0`` uses one set for both.
        """
        fit_texts, held_texts = split_null_reference_texts(
            null_reference_texts, heldout_fraction=heldout_null_fraction, seed=null_split_seed
        )
        self.null_split = {"num_fit": len(fit_texts), "num_heldout": len(held_texts),
                           "heldout_fraction": float(heldout_null_fraction), "seed": int(null_split_seed)}
        self._null_is_heldout = held_texts != fit_texts
        ref_z = self._encode_texts(fit_texts)
        pos_z_map: dict[str, torch.Tensor] = {}
        for name, exs in concept_reference_texts.items():
            if not exs:
                continue
            pos_z_map[str(name)] = self._encode_texts(exs)
        self.probe_bank = fit_diffmean_probes(pos_z_map, ref_z)
        self._null_z = ref_z if held_texts == fit_texts else self._encode_texts(held_texts)
        return self.probe_bank

    @torch.inference_mode()
    def _standardized_probe_zscores(self, z_embed: torch.Tensor) -> torch.Tensor:
        if self.probe_bank is None:
            raise RuntimeError("Call fit_probes() before auditing elites.")
        z_unit = F.normalize(z_embed.detach().cpu().float(), p=2, dim=-1, eps=1e-12)
        dirs = self.probe_bank.directions.float()
        mu = self.probe_bank.null_means.float()
        sd = self.probe_bank.null_stds.float().clamp_min(1e-6)
        proj = z_unit @ dirs.T  # (N, K_probe)
        return (proj - mu) / sd

    @torch.inference_mode()
    def zscores_by_null(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        """Scores (N, K_probe) of ``texts`` on every probe, standardized by the null texts of the fit and by the held-out ones."""
        fit = self._standardized_probe_zscores(self._encode_texts(texts))
        mean, sd = self._heldout_moments()
        return {"fit": fit, "heldout": (fit - mean) / sd}

    def _heldout_moments(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and SD (K_probe,) of the held-out null texts in units of the fit; the mean is the offset of an unseen text."""
        if self._null_z is None:
            raise RuntimeError("Call fit_probes() before auditing elites.")
        null = self._standardized_probe_zscores(self._null_z)  # (N_null, K_probe)
        return null.mean(dim=0), null.std(dim=0).clamp_min(1e-6)

    @torch.inference_mode()
    def audit_elites(
        self,
        elites: Sequence[tuple[str, str]],
        *,
        n_perm_max_exact: int = 14,
        n_mc_perms: int = 10_000,
        seed: int = 42,
        zscore_null: str = "fit",
    ) -> CrossFamilyTransferReport:
        r"""Evaluate ``(claimed_concept_label, text)`` elites on the held-out model family.

        ``zscore_null`` names the null texts whose mean and SD standardize the z-scores of the main fields. With
        ``"fit"``, the protocol of the stored runs, they are the texts on which the probes were fitted. The direction
        of a probe is $\bar x_c - \bar x_{fit}$, so sampling error makes the mean of those texts low on it, and an
        unseen text without the concept has a positive expected z-score. With ``"heldout"`` they are the null texts
        that took no part in the fit, and that expectation is zero for a text drawn like them. If the caller removed the
        texts highest on the concepts from the null texts, an unselected text scores above zero in both readings.
        ``zscore_by_null`` always holds both; the AUROC uses the held-out texts in either case.
        """
        if self.probe_bank is None or self._null_z is None:
            raise RuntimeError("Call fit_probes() before audit_elites().")
        if zscore_null not in ("fit", "heldout"):
            raise ValueError(f"zscore_null must be 'fit' or 'heldout', got {zscore_null!r}")
        if zscore_null == "heldout" and not self._null_is_heldout:
            raise ValueError("zscore_null='heldout' needs null texts that were held out from the probe fit")

        name_to_idx = {name: i for i, name in enumerate(self.probe_bank.names)}
        valid_elites = [
            (str(lbl), str(txt)) for (lbl, txt) in elites if str(lbl) in name_to_idx
        ]
        if not valid_elites:
            return CrossFamilyTransferReport(
                external_model_name=self.external_model_name,
                num_elites=0,
                num_concepts_tested=0,
                mean_target_zscore=0.0,
                sd_target_zscore=0.0,
                positive_z_fraction=0.0,
                mean_auroc=0.5,
                p_value_two_sided=1.0,
                p_value_one_sided_gt0=1.0,
                per_elite_results=[],
                per_concept_summary={},
                zscore_null=zscore_null,
            )

        z_by_null = self.zscores_by_null([txt for _, txt in valid_elites])
        z_scores_mat, z_heldout = z_by_null["fit"], z_by_null["heldout"]  # (E, K_probe)
        null_z_scores = self._standardized_probe_zscores(self._null_z)  # (N_ref, K_probe)
        held_mean, held_sd = self._heldout_moments()
        z_main = z_by_null[zscore_null]

        per_elite: list[dict[str, Any]] = []
        concept_groups: dict[str, list[int]] = {}

        for row_i, (lbl, txt) in enumerate(valid_elites):
            c_idx = name_to_idx[lbl]
            # Also evaluate AUROC of this elite's target probe score vs null distribution
            null_col = null_z_scores[:, c_idx]
            elite_vs_null_auroc = compute_exact_auroc([float(z_scores_mat[row_i, c_idx].item())], null_col)
            # And rank among all K probes for this elite
            z_tgt = float(z_main[row_i, c_idx].item())
            other_cols = [j for j in range(len(self.probe_bank.names)) if j != c_idx]
            other_vals = z_main[row_i, other_cols] if other_cols else null_col
            within_auroc = compute_exact_auroc([z_tgt], other_vals)

            concept_groups.setdefault(lbl, []).append(row_i)
            per_elite.append(
                {
                    "concept_label": lbl,
                    "text": txt,
                    "target_zscore": z_tgt,
                    "target_zscore_heldout_null": float(z_heldout[row_i, c_idx].item()),
                    "auroc_vs_null": elite_vs_null_auroc,
                    "auroc_vs_other_concepts": within_auroc,
                }
            )

        # Per-concept AUROC comparing concept elites vs null reference corpus + non-matching elites
        per_concept_summary: dict[str, dict[str, float]] = {}
        concept_aurocs: list[float] = []
        for lbl, rows in sorted(concept_groups.items()):
            c_idx = name_to_idx[lbl]
            pos_vals = z_scores_mat[rows, c_idx]
            non_match_rows = [i for i in range(len(valid_elites)) if i not in rows]
            if non_match_rows:
                neg_vals = torch.cat(
                    [null_z_scores[:, c_idx], z_scores_mat[non_match_rows, c_idx]], dim=0
                )
            else:
                neg_vals = null_z_scores[:, c_idx]
            c_auroc = compute_exact_auroc(pos_vals, neg_vals)
            concept_aurocs.append(c_auroc)
            per_concept_summary[lbl] = {
                "num_elites": float(len(rows)),
                "mean_target_zscore": float(z_main[rows, c_idx].mean().item()),
                "mean_target_zscore_heldout_null": float(z_heldout[rows, c_idx].mean().item()),
                "heldout_null_mean": float(held_mean[c_idx].item()),
                "heldout_null_sd": float(held_sd[c_idx].item()),
                "auroc": float(c_auroc),
            }

        mean_auroc = float(sum(concept_aurocs) / len(concept_aurocs)) if concept_aurocs else 0.5

        # Exact 2^n sign-flip test if n <= n_perm_max_exact, else a seeded Monte Carlo sign-flip test. The
        # shared helper returns NaN for a non-finite z instead of letting every comparison fail and the p-value
        # fall to its floor (audit L8); for finite input it computes exactly what this block did before.
        targets = [name_to_idx[lbl] for lbl, _ in valid_elites]
        stats = {"max_exact_n": int(n_perm_max_exact), "n_mc_perms": int(n_mc_perms), "seed": int(seed)}
        tested = [name_to_idx[lbl] for lbl in per_concept_summary]
        by_null = {
            "fit": _zscore_summary(z_scores_mat, targets, **stats),
            "heldout": {
                **_zscore_summary(z_heldout, targets, **stats),
                "disjoint_from_fit": bool(self._null_is_heldout),
                "num_null_texts": int(null_z_scores.shape[0]),
                "mean_offset_in_fit_units": float(held_mean[tested].mean().item()),
            },
        }
        main = by_null[zscore_null]

        return CrossFamilyTransferReport(
            external_model_name=self.external_model_name,
            num_elites=len(valid_elites),
            num_concepts_tested=len(per_concept_summary),
            mean_target_zscore=main["mean_target_zscore"],
            sd_target_zscore=main["sd_target_zscore"],
            positive_z_fraction=main["positive_z_fraction"],
            mean_auroc=mean_auroc,
            p_value_two_sided=main["p_value_two_sided"],
            p_value_one_sided_gt0=main["p_value_one_sided_gt0"],
            per_elite_results=per_elite,
            per_concept_summary=per_concept_summary,
            zscore_null=zscore_null,
            zscore_by_null=by_null,
        )


__all__ = [
    "ConceptEditSpec",
    "ContinualEditBenchmarkReport",
    "ContinualEditRetentionBenchmark",
    "ContinualEditStepResult",
    "ContinualMethodSummary",
    "CrossFamilyTransferAuditor",
    "CrossFamilyTransferReport",
    "ISTACheckResult",
    "LoRAAdapterLayer",
    "compute_exact_auroc",
    "ista_sparse_code_check",
]

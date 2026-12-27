"""Fair Parameter- & Compute-Matched SOTA & Mechanistic Baselines for Paper 3.

Implements all 6 head-to-head baseline families from ``00_MASTER_PLAN.md`` &
``04_systems_and_benchmark_design.md`` §3.2 B.3 with strict fairness guards:

  1. ``StaticSteeringBaseline``: Unconditional ``CAA`` (DiffMean) & ``SAE Clamping``
     (naive & Arad-2025 output-score verified).
  2. ``ConditionalCASTBaseline``: ``CAST`` cosine-gated conditional activation
     steering (Lee et al., 2025) + ``FairSteer`` linear-probe gate variant driving
     the exact same output-score SAE basis.
  3. ``LoReFTAdapter``: Exact ``Phi(h) = h + R^T (W h + b - R h)`` (Wu et al.,
     NeurIPS 2024) at exact layer ``l`` with differentiable orthonormal rows
     ``R R^T = I_r`` (rank-1 & rank-4, exact param count ``r * (2d + 1)``), zero-init
     identity, and matched off-topic KL regularization helper.
  4. ``ContinualTailLoRA`` & ``ContinualOLoRA``: Reversible pure-PyTorch rank-4
     ``LoRAAdapterLayer`` on tail ``q_proj``/``v_proj`` (or GPT-2 ``c_attn``) with
     ``T_0`` warm-start subspace recording, exact ``O-LoRA`` orthogonality penalty
     ``lambda_orth * sum_{m < t} ||A_m A_t^T||_F^2``, and matched off-topic KL reg.
  5. ``DenseMLPResidualAdapter``: Matched-width (``~1,216``) AND ``LoReFT``-matched
     (``~9,220``) dense MLPs wrapped inside the EXACT SAME ``SAESpanResidualGraft``
     (identical ``C^1`` ``phi_deadzone``, smooth radial cap, curated SAE span ``D``,
     and ``L_dorm`` — ZERO deadzone confound!).
  6. ``RandomSparseMaskControl``: Exact matched active-parameter count & layerwise
     edge density to ``Sparse-DAG UFR`` with static random binary masks, sharing
     identical ``phi_deadzone + tilde_Pi_{R_t} + D + L_dorm``.
  7. ``UnconstrainedSoftPromptControl`` & ``SphericalLockControl`` (for ``P3-H1``!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_efe_picbreeder.diagnostics.compositional_ufr import LoRAAdapterLayer
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting.sae_span_graft import (
    CapMode,
    SAESpanResidualGraft,
    SmoothDeadzoneCap,
)
from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import TRACK1_ACTIVATION_FNS
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


# ---------------------------------------------------------------------------
# Shared Off-Topic KL Regularization Helper (For LoReFT / LoRA / O-LoRA)
# ---------------------------------------------------------------------------


def compute_off_topic_kl_reg(
    base_log_probs: torch.Tensor,  # (B, ..., V) detached log p_base
    adapter_logits: torch.Tensor,  # (B, ..., V) differentiable logits
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact forward ``KL(p_base || p_adapter)`` regularization on ``D_off^train``."""
    b_lp = base_log_probs.detach().to(device=adapter_logits.device, dtype=torch.float32)
    a_lp = F.log_softmax(adapter_logits.float(), dim=-1)
    b_p = b_lp.exp()
    kl_tok = (b_p * (b_lp - a_lp)).sum(dim=-1).clamp_min(0.0)
    if mask is not None:
        m = mask.to(device=kl_tok.device, dtype=torch.float32)
        return (kl_tok * m).sum() / m.sum().clamp_min(1.0)
    return kl_tok.mean()


# ---------------------------------------------------------------------------
# 1. Static Steering Baseline (CAA & Static SAE Clamping)
# ---------------------------------------------------------------------------


class StaticSteeringBaseline(nn.Module):
    """Unconditional additive steering ``Delta h_t = rho * ||h_t||_2 * v_hat`` (CAA / SAE)."""

    def __init__(
        self,
        directions: torch.Tensor,  # (K, d_model) unit-norm vectors
        *,
        rho: float = 0.15,
        cap_mode: CapMode = "smooth",
        active_weights: torch.Tensor | None = None,
        method_name: str = "static_sae",
    ) -> None:
        super().__init__()
        if directions.ndim == 1:
            dirs = directions.unsqueeze(0)
        elif directions.ndim == 2:
            dirs = directions
        else:
            raise ValueError(f"Expected 1D or 2D directions, got shape {tuple(directions.shape)}.")
        dirs_unit = F.normalize(dirs.detach().float(), p=2, dim=-1, eps=1e-12)
        self.register_buffer("directions", dirs_unit)  # (K, d_model)
        self.num_skills = int(dirs_unit.shape[0])
        self.d_model = int(dirs_unit.shape[1])
        self.method_name = str(method_name)
        self.cap = SmoothDeadzoneCap(tau_gate=0.0, delta_dz=0.0, rho=rho, cap_mode=cap_mode)

        if active_weights is None:
            w = torch.zeros((self.num_skills,), dtype=torch.float32)
            w[0] = 1.0
        else:
            w = torch.as_tensor(active_weights, dtype=torch.float32).reshape(self.num_skills)
        self.register_buffer("active_weights", w.detach().clone())

    @torch.no_grad()
    def set_active_skill(self, skill_idx: int | None = None, *, weights: Sequence[float] | None = None) -> None:
        """Select a single skill or custom linear blend of steering directions."""
        if weights is not None:
            w = torch.tensor(list(weights), dtype=torch.float32, device=self.active_weights.device)
            if w.numel() != self.num_skills:
                raise ValueError(f"Expected {self.num_skills} weights, got {w.numel()}.")
            self.active_weights.copy_(w)
            return
        self.active_weights.zero_()
        if skill_idx is not None:
            self.active_weights[int(skill_idx)] = 1.0
        else:
            self.active_weights.fill_(1.0 / math.sqrt(float(self.num_skills)))

    @classmethod
    @torch.no_grad()
    def fit_caa_directions(
        cls,
        pos_residuals_by_skill: Sequence[torch.Tensor],
        ref_residuals: torch.Tensor,
        *,
        rho: float = 0.15,
        cap_mode: CapMode = "smooth",
    ) -> "StaticSteeringBaseline":
        """Compute normalized Contrastive Activation Addition (CAA / DiffMean) directions."""
        ref_mean = ref_residuals.detach().cpu().float().mean(dim=0)
        dirs: list[torch.Tensor] = []
        for h_pos in pos_residuals_by_skill:
            diff = h_pos.detach().cpu().float().mean(dim=0) - ref_mean
            dirs.append(F.normalize(diff, p=2, dim=0, eps=1e-12))
        return cls(torch.stack(dirs, dim=0), rho=rho, cap_mode=cap_mode, method_name="static_caa")

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        skill_idx: int | None = None,
        h_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device

        if skill_idx is not None:
            v_dir = self.directions[int(skill_idx)].to(device=orig_dev, dtype=torch.float32)
        else:
            v_raw = torch.matmul(
                self.active_weights.to(device=orig_dev, dtype=torch.float32),
                self.directions.to(device=orig_dev, dtype=torch.float32),
            )
            v_dir = F.normalize(v_raw, p=2, dim=0, eps=1e-12) if float(v_raw.norm().item()) > 1e-12 else v_raw

        hn = (
            torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
            if h_norm is None
            else h_norm.detach().float().to(orig_dev)
        )
        # Scale by rho directly (when cap_mode='hard' or 'unbounded' hits exact rho * ||h||_2;
        # under 'smooth' use exact pre-cap magnitude or direct rho scaling capped at rho)
        v_tilde = (self.cap.rho * v_dir).view(*([1] * (h_at_hook.ndim - 1)), self.d_model).expand_as(h_at_hook)
        if self.cap.cap_mode == "smooth":
            # Static steering applies exact magnitude rho * ||h||_2 along v_dir directly
            dh = hn * v_tilde
        else:
            dh = self.cap.apply_radial_cap(
                v_tilde,
                hn,
                h_base=h_at_hook.detach().float() if self.cap.cap_mode == "spherical_lock" else None,
            )

        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=dh.dtype).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)


# ---------------------------------------------------------------------------
# 2. Conditional Activation Steering (CAST — Lee et al., 2025) & FairSteer Probe
# ---------------------------------------------------------------------------


class ConditionalCASTBaseline(nn.Module):
    """Cosine-gated Conditional Activation Steering (CAST) & FairSteer linear-probe gate.

    Drives the EXACT SAME curated SAE decoder basis ``D`` with ``O(K)`` linear
    condition vectors ``c_k`` and calibrated thresholds ``tau_k``.
    """

    def __init__(
        self,
        atom_basis: torch.Tensor,  # (K, d_model) unit-norm steering vectors
        condition_vectors: torch.Tensor,  # (K, d_cond) unit-norm condition vectors
        thresholds: torch.Tensor,  # (K,) firing thresholds
        *,
        whitening: FrozenWhiteningProjection | None = None,
        gamma_tilde: float = 0.15,
        rho: float = 0.15,
        gate_mode: Literal["step", "relu_excess", "logistic"] = "relu_excess",
        logistic_scale: float = 10.0,
    ) -> None:
        super().__init__()
        basis_u = F.normalize(atom_basis.detach().float(), p=2, dim=-1, eps=1e-12)
        cond_u = F.normalize(condition_vectors.detach().float(), p=2, dim=-1, eps=1e-12)
        self.register_buffer("atom_basis", basis_u)
        self.register_buffer("condition_vectors", cond_u)
        self.register_buffer("thresholds", thresholds.detach().float().reshape(-1))
        self.num_skills = int(basis_u.shape[0])
        self.d_model = int(basis_u.shape[1])
        self.d_cond = int(cond_u.shape[1])
        self.gamma_tilde = float(gamma_tilde)
        self.gate_mode = gate_mode
        self.logistic_scale = float(logistic_scale)
        self.cap = SmoothDeadzoneCap(tau_gate=0.0, delta_dz=0.0, rho=rho, cap_mode="smooth")

        if whitening is not None:
            if not whitening.is_frozen:
                raise RuntimeError("CAST whitening must be strictly frozen.")
            self.register_buffer("mu_ref", whitening.mu_ref.float())
            self.register_buffer("w_white", whitening.W_white.float())
            self.eps_norm = float(whitening._eps_norm)
            self.use_whitening = True
        else:
            self.register_buffer("mu_ref", None)
            self.register_buffer("w_white", None)
            self.eps_norm = 1e-8
            self.use_whitening = False

    @classmethod
    @torch.no_grad()
    def fit_conditions(
        cls,
        atom_basis: torch.Tensor,
        pos_residuals_by_skill: Sequence[torch.Tensor],
        off_topic_residuals: torch.Tensor,
        *,
        whitening: FrozenWhiteningProjection | None = None,
        off_quantile: float = 0.90,
        gamma_tilde: float = 0.15,
        rho: float = 0.15,
        gate_mode: Literal["step", "relu_excess", "logistic"] = "relu_excess",
    ) -> "ConditionalCASTBaseline":
        """Fit per-skill cosine condition vectors & off-topic quantile thresholds."""
        def _proj(h: torch.Tensor) -> torch.Tensor:
            if whitening is not None:
                return whitening.transform(h.detach().cpu().float(), dtype=torch.float32)
            return F.normalize(h.detach().cpu().float(), p=2, dim=-1, eps=1e-12)

        z_off = _proj(off_topic_residuals)  # (N_off, d_cond)
        off_mean = z_off.mean(dim=0)

        conds: list[torch.Tensor] = []
        taus: list[float] = []
        for h_pos in pos_residuals_by_skill:
            z_pos = _proj(h_pos)
            diff = z_pos.mean(dim=0) - off_mean
            c_vec = F.normalize(diff, p=2, dim=0, eps=1e-12)
            off_sim = z_off @ c_vec
            pos_sim = z_pos @ c_vec
            # Calibrate threshold at off-topic quantile, bounded below positive median
            q_off = float(torch.quantile(off_sim, float(off_quantile)).item())
            med_pos = float(torch.median(pos_sim).item())
            tau = min(q_off, 0.5 * (float(off_sim.mean().item()) + med_pos)) if q_off >= med_pos else q_off
            conds.append(c_vec)
            taus.append(tau)

        return cls(
            atom_basis=atom_basis,
            condition_vectors=torch.stack(conds, dim=0),
            thresholds=torch.tensor(taus, dtype=torch.float32),
            whitening=whitening,
            gamma_tilde=gamma_tilde,
            rho=rho,
            gate_mode=gate_mode,
        )

    @torch.no_grad()
    def _encode_condition_space(self, h: torch.Tensor) -> torch.Tensor:
        h_f = h.detach().float()
        if self.use_whitening and self.mu_ref is not None and self.w_white is not None:
            centered = h_f - self.mu_ref.to(h_f.device)
            w = torch.matmul(centered, self.w_white.to(h_f.device).T)
            return w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + self.eps_norm)
        return F.normalize(h_f, p=2, dim=-1, eps=1e-12)

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        h_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device

        z = self._encode_condition_space(h_at_hook)  # (..., d_cond)
        sims = torch.matmul(z, self.condition_vectors.to(orig_dev).T)  # (..., K)
        taus = self.thresholds.to(orig_dev)

        if self.gate_mode == "step":
            gates = (sims > taus).float()
        elif self.gate_mode == "logistic":
            gates = torch.sigmoid(self.logistic_scale * (sims - taus))
        else:
            # Soft conditional firing proportional to excess similarity over threshold
            gates = F.relu(sims - taus) / (1.0 - taus).clamp_min(0.1)

        v_tilde = torch.matmul(gates * self.gamma_tilde, self.atom_basis.to(orig_dev))
        hn = (
            torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
            if h_norm is None
            else h_norm.detach().float().to(orig_dev)
        )
        dh = self.cap.apply_radial_cap(v_tilde, hn)
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=dh.dtype).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)


# ---------------------------------------------------------------------------
# 3. LoReFT Adapter (Wu et al., NeurIPS 2024 — Rank-1 & Rank-4 @ Layer l)
# ---------------------------------------------------------------------------


def _orthonormal_rows_qr(mat: torch.Tensor) -> torch.Tensor:
    """Differentiable row-orthonormalization via reduced QR: returns ``R`` with ``R R^T = I_r``."""
    # mat: (r, d) with r <= d
    q, r_tri = torch.linalg.qr(mat.T, mode="reduced")  # q: (d, r)
    # Deterministic sign convention on diagonal of R_tri for smooth gradients
    diag = torch.diagonal(r_tri)
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * signs.unsqueeze(0)
    return q.T  # (r, d)


class LoReFTAdapter(nn.Module):
    """Exact Low-Rank Linear Subspace Representation Finetuning (Wu et al., NeurIPS 2024).

    Implements ``Phi(h) = h + R^T (W h + b - R h)`` at exact graft layer ``l``,
    where ``R in R^{r x d_model}`` has exact orthonormal rows (``R R^T = I_r``),
    exact parameter count ``r * (2 * d_model + 1)`` (``9,220`` at ``r=4, d=1152``;
    ``2,305`` at ``r=1, d=1152``), and identity initialization (``W = R_0, b = 0``).
    """

    def __init__(
        self,
        d_model: int,
        *,
        rank: int = 4,
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if rank < 1 or rank > d_model:
            raise ValueError(f"rank must lie in [1, {d_model}], got {rank}.")
        self.d_model = int(d_model)
        self.rank = int(rank)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        raw_r = torch.randn((self.rank, self.d_model), generator=gen, dtype=torch.float32)
        r_init = _orthonormal_rows_qr(raw_r)

        self.R_raw = nn.Parameter(r_init.clone())  # (r, d_model)
        # Initialize W = R_init and b = 0 so Phi(h) == h identically at step 0!
        self.W = nn.Parameter(r_init.clone())  # (r, d_model)
        self.b = nn.Parameter(torch.zeros((self.rank,), dtype=torch.float32))  # (r,)
        self.to(device)

    def get_orthonormal_R(self) -> torch.Tensor:
        """Return exact row-orthonormal subspace basis ``R in R^{r x d_model}``."""
        return _orthonormal_rows_qr(self.R_raw)

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device

        h_f = h_at_hook.to(device=self.W.device, dtype=torch.float32)
        R = self.get_orthonormal_R()  # (r, d_model), R @ R.T == I_r
        # Phi(h) = h + R^T (W h + b - R h)
        proj_diff = F.linear(h_f, self.W, self.b) - F.linear(h_f, R)  # (..., r)
        dh = torch.matmul(proj_diff, R)  # (..., d_model)

        if content_mask is not None:
            dh = dh * content_mask.to(device=dh.device, dtype=dh.dtype).unsqueeze(-1)

        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    def num_trainable_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def effective_delta_matrix(self) -> torch.Tensor:
        """Return effective residual linear map ``R^T (W - R) in R^{d_model x d_model}`` for SVD audit."""
        R = self.get_orthonormal_R().detach().cpu().float()
        W = self.W.detach().cpu().float()
        return R.T @ (W - R)


# ---------------------------------------------------------------------------
# 4. Continual Tail LoRA & O-LoRA (Reusing Reversible LoRAAdapterLayer)
# ---------------------------------------------------------------------------


class OLoRAAdapterLayer(LoRAAdapterLayer):
    """Cumulative O-LoRA wrapper preserving frozen prior task deltas ``sum_{m < t} scaling * (B_m @ A_m)``."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        rank: int = 4,
        alpha: float = 8.0,
    ) -> None:
        super().__init__(base_layer, rank=rank, alpha=alpha)
        dev = self.lora_A.device
        self.register_buffer(
            "frozen_delta",
            torch.zeros((self.out_features, self.in_features), dtype=torch.float32, device=dev),
        )
        self._has_frozen_delta: bool = False

    @torch.no_grad()
    def commit_current_branch(self, *, generator: torch.Generator | None = None) -> torch.Tensor:
        """Accumulate active ``scaling * (B @ A)`` into ``frozen_delta``, return ``A`` snapshot, & reinit ``(A, B)``."""
        a_snap = self.lora_A.detach().clone()
        delta_t = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        if bool((delta_t != 0.0).any().item()):
            self.frozen_delta.add_(delta_t.to(device=self.frozen_delta.device, dtype=torch.float32))
            self._has_frozen_delta = True
        # Reinitialize fresh branch (Kaiming uniform A, zero B) for the next task so
        # orthogonality_loss() constrains the NEW A_t without erasing prior frozen tasks!
        bound = 1.0 / math.sqrt(max(1, int(self.in_features)))
        a_new = torch.empty(self.lora_A.shape, dtype=torch.float32, device="cpu").uniform_(
            -bound, bound, generator=generator
        )
        self.lora_A.copy_(a_new.to(device=self.lora_A.device, dtype=self.lora_A.dtype))
        self.lora_B.zero_()
        return a_snap

    @torch.no_grad()
    def total_delta_matrix(self) -> torch.Tensor:
        """Return combined ``(out_features, in_features)`` float32 delta ``frozen_delta + scaling * (B @ A)``."""
        active = (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
        return self.frozen_delta.detach().float() + active.to(device=self.frozen_delta.device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_f32 = x.float()
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        if self._has_frozen_delta:
            delta = delta + F.linear(x_f32, self.frozen_delta.to(device=x_f32.device, dtype=torch.float32))
        return base_out + delta.to(dtype=base_out.dtype)


class ContinualTailLoRA:
    """Reversible pure-PyTorch Rank-``r`` LoRA on frozen tail layers (``q_proj``/``v_proj``).

    Reuses ``LoRAAdapterLayer`` without modifying a single frozen base weight.
    Supports ``attach()`` / ``detach()`` (and context-manager protocol) so base
    model weights are guaranteed 100% restored on exit.
    """

    def __init__(
        self,
        runner: CachedTailRunner,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        target_keywords: Sequence[str] = ("q_proj", "v_proj", "c_attn"),
        seed: int = 42,
    ) -> None:
        self.runner = runner
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.target_keywords = tuple(target_keywords)
        self.seed = int(seed)

        self._handles: list[tuple[nn.Module, str, nn.Module]] = []
        self._adapters: list[tuple[str, LoRAAdapterLayer]] = []
        self._attached: bool = False

    @property
    def is_attached(self) -> bool:
        return self._attached

    @property
    def adapters(self) -> list[tuple[str, LoRAAdapterLayer]]:
        return list(self._adapters)

    def parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for _, ad in self._adapters:
            params.extend([ad.lora_A, ad.lora_B])
        return params

    def _make_adapter(self, module: nn.Module) -> LoRAAdapterLayer:
        return LoRAAdapterLayer(module, rank=self.rank, alpha=self.alpha)

    def _estimate_target_parameters(self) -> int:
        total = 0
        for blk in self.runner.tail_layers:
            for mod_name, module in blk.named_modules():
                if not mod_name:
                    continue
                leaf = mod_name.split(".")[-1]
                if not any(kw == leaf for kw in self.target_keywords):
                    continue
                if isinstance(module, LoRAAdapterLayer):
                    total += int(module.lora_A.numel() + module.lora_B.numel())
                elif isinstance(module, nn.Linear):
                    total += self.rank * (int(module.in_features) + int(module.out_features))
                elif hasattr(module, "weight") and hasattr(module, "nf"):
                    total += self.rank * (int(module.weight.shape[0]) + int(module.weight.shape[1]))
        return int(total)

    def num_trainable_parameters(self) -> int:
        if self._attached:
            return sum(int(p.numel()) for p in self.parameters())
        return self._estimate_target_parameters()

    def attach(self) -> "ContinualTailLoRA":
        """Attach reversible ``LoRAAdapterLayer`` modules to all tail layers (exception-safe, local RNG)."""
        if self._attached:
            return self
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        self._handles.clear()
        self._adapters.clear()

        try:
            for rel_i, blk in enumerate(self.runner.tail_layers):
                layer_idx = self.runner.num_prefix_layers + rel_i
                for mod_name, module in list(blk.named_modules()):
                    if not mod_name:
                        continue
                    leaf = mod_name.split(".")[-1]
                    if not any(kw == leaf for kw in self.target_keywords):
                        continue
                    is_supported = isinstance(module, nn.Linear) or (
                        hasattr(module, "weight") and hasattr(module, "nf")
                    )
                    if not is_supported or isinstance(module, LoRAAdapterLayer):
                        continue
                    parent = blk
                    parts = mod_name.split(".")
                    for p_name in parts[:-1]:
                        parent = getattr(parent, p_name)
                    with torch.random.fork_rng(devices=[]):
                        adapter = self._make_adapter(module)
                    # Deterministic local-generator Kaiming init (never mutates global torch RNG!)
                    with torch.no_grad():
                        bound = 1.0 / math.sqrt(max(1, int(adapter.in_features)))
                        a_init = torch.empty(adapter.lora_A.shape, dtype=torch.float32, device="cpu").uniform_(
                            -bound, bound, generator=gen
                        )
                        adapter.lora_A.copy_(a_init.to(device=adapter.lora_A.device, dtype=adapter.lora_A.dtype))
                        adapter.lora_B.zero_()
                    setattr(parent, parts[-1], adapter)
                    self._handles.append((parent, parts[-1], module))
                    self._adapters.append((f"L{layer_idx}.{mod_name}", adapter))

            if not self._adapters:
                raise RuntimeError(
                    f"ContinualTailLoRA matched 0 modules in tail layers with target_keywords={self.target_keywords}."
                )
        except Exception:
            for parent, attr_name, orig_mod in self._handles:
                setattr(parent, attr_name, orig_mod)
            self._handles.clear()
            self._adapters.clear()
            self._attached = False
            raise

        self._attached = True
        return self

    def detach(self) -> None:
        """Restore all original frozen base layers identically."""
        if not self._attached:
            return
        for parent, attr_name, orig_mod in self._handles:
            setattr(parent, attr_name, orig_mod)
        self._handles.clear()
        self._adapters.clear()
        self._attached = False

    def __enter__(self) -> "ContinualTailLoRA":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    @torch.no_grad()
    def get_adapted_weight_pairs(self) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
        """Return ``(name, W_base_2d, W_adapted_2d)`` for Shuttleworth-2024 intruder-dim SVD audits."""
        pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        for name, ad in self._adapters:
            base_w = ad.base_layer.weight.detach().cpu().float()
            if isinstance(ad, OLoRAAdapterLayer):
                raw_delta = ad.total_delta_matrix().detach().cpu().float()
            else:
                raw_delta = (ad.lora_B.detach().cpu().float() @ ad.lora_A.detach().cpu().float()) * ad.scaling
            # GPT-2 Conv1D stores (in_f, out_f); nn.Linear stores (out_f, in_f)
            delta = raw_delta if isinstance(ad.base_layer, nn.Linear) else raw_delta.T
            pairs.append((name, base_w, base_w + delta))
        return pairs


class ContinualOLoRA(ContinualTailLoRA):
    """True Cumulative Orthogonal Subspace Learning LoRA (``O-LoRA``, Wang et al., EMNLP 2023).

    On each ``record_task_subspace()`` call after task ``t``:
      1. Accumulates the completed task's weight delta ``scaling * (B_t @ A_t)`` into each
         ``OLoRAAdapterLayer``'s persistent frozen delta buffer so prior tasks are permanently
         retained during all subsequent forward passes;
      2. Snapshots the completed ``A_t`` into the frozen previous-task orthogonality bank;
      3. Reinitializes a fresh trainable branch ``(A_{t+1}, B_{t+1})`` (Kaiming ``A``, zero ``B``)
         so ``L_orth = lambda_orth * sum_{layer} sum_{m < t} ||A_m A_t^T||_F^2`` pushes the NEW
         task's subspace orthogonal to prior subspaces WITHOUT erasing prior tasks!
    """

    def __init__(
        self,
        runner: CachedTailRunner,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        lambda_orth: float = 0.5,
        target_keywords: Sequence[str] = ("q_proj", "v_proj", "c_attn"),
        seed: int = 42,
    ) -> None:
        super().__init__(
            runner,
            rank=rank,
            alpha=alpha,
            target_keywords=target_keywords,
            seed=seed,
        )
        self.lambda_orth = float(lambda_orth)
        self.prev_subspaces: dict[str, list[torch.Tensor]] = {}

    def _make_adapter(self, module: nn.Module) -> LoRAAdapterLayer:
        return OLoRAAdapterLayer(module, rank=self.rank, alpha=self.alpha)

    @property
    def num_recorded_tasks(self) -> int:
        if not self.prev_subspaces:
            return 0
        return len(next(iter(self.prev_subspaces.values())))

    @torch.no_grad()
    def record_task_subspace(self) -> int:
        """Freeze & accumulate completed ``scaling * (B @ A)``, record ``A``, & allocate fresh ``(A, B)``."""
        if not self._attached:
            raise RuntimeError("ContinualOLoRA must be attached before record_task_subspace().")
        next_task_idx = self.num_recorded_tasks + 1
        gen = torch.Generator(device="cpu").manual_seed(int(self.seed) + 10007 * next_task_idx)
        for name, ad in self._adapters:
            assert isinstance(ad, OLoRAAdapterLayer)
            a_snap = ad.commit_current_branch(generator=gen)
            self.prev_subspaces.setdefault(name, []).append(a_snap)
        return self.num_recorded_tasks

    def orthogonality_loss(self, *, lambda_orth: float | None = None) -> torch.Tensor:
        """Compute exact ``lambda_orth * sum_{layer, m < t} ||A_m A_t^T||_F^2``."""
        lam = self.lambda_orth if lambda_orth is None else float(lambda_orth)
        dev = self.runner.device
        total = torch.zeros((), dtype=torch.float32, device=dev)
        if lam <= 0.0 or not self.prev_subspaces:
            return total

        for name, ad in self._adapters:
            prev_list = self.prev_subspaces.get(name, ())
            if not prev_list:
                continue
            a_cur = ad.lora_A  # (r, in_f) float32
            for a_prev in prev_list:
                prod = torch.matmul(a_prev.to(device=a_cur.device, dtype=a_cur.dtype), a_cur.T)
                total = total + (prod * prod).sum()
        return lam * total

    def detach(self) -> None:
        self.prev_subspaces.clear()
        super().detach()


# ---------------------------------------------------------------------------
# 5. Dense MLP Residual Adapter (Matched-Width ~1,216 & LoReFT-Matched ~9,220)
#    Sharing IDENTICAL C^1 phi_deadzone + Smooth Cap + SAE Span D + L_dorm!
# ---------------------------------------------------------------------------


class _DenseRouterMLP(nn.Module):
    """Dense smooth tanh MLP mapping ``u_t (r) -> f_out (K)``."""

    def __init__(
        self,
        layer_widths: Sequence[int],
        *,
        seed: int = 42,
        output_init_scale: float = 0.05,
    ) -> None:
        super().__init__()
        widths = [int(w) for w in layer_widths]
        if len(widths) < 2:
            raise ValueError(f"layer_widths must have length >= 2, got {widths}.")
        self.layer_widths = widths
        self.num_inputs = widths[0]
        self.num_outputs = widths[-1]
        self.layers = nn.ModuleList(
            [nn.Linear(widths[i], widths[i + 1], bias=True) for i in range(len(widths) - 1)]
        )
        self.num_layers = len(self.layers)
        self.reinitialize(seed=seed, output_init_scale=output_init_scale)

    @torch.no_grad()
    def reinitialize(self, *, seed: int = 42, output_init_scale: float = 0.05) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, nn.Linear)
            fan_in = int(layer.weight.shape[1])
            std = (
                float(output_init_scale) / math.sqrt(max(1, fan_in))
                if idx == self.num_layers - 1
                else 1.0 / math.sqrt(max(1, fan_in))
            )
            w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
            layer.weight.copy_(w)
            layer.bias.zero_()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = coords.float().to(self.layers[0].bias.device)  # no-op on the CPU
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = torch.tanh(h)
        return h

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


def _widths_for_target_params(
    input_dim: int,
    output_dim: int,
    target_params: int,
) -> list[int]:
    """Compute a clean 2-hidden-layer width spec ``[r, h1, h2, K]`` matching ``target_params``."""
    r, k = int(input_dim), int(output_dim)
    best_w = [r, 32, 16, k]
    best_err = abs((r * 32 + 32 + 32 * 16 + 16 + 16 * k + k) - target_params)
    for h1 in range(8, 257, 2):
        # Set h2 near h1/2 to match standard bottleneck-free MLP proportions
        for ratio in (0.5, 0.75, 1.0):
            h2 = max(8, int(round(h1 * ratio)))
            n_p = r * h1 + h1 + h1 * h2 + h2 + h2 * k + k
            err = abs(n_p - target_params)
            if err < best_err:
                best_err = err
                best_w = [r, h1, h2, k]
    return best_w


class DenseMLPResidualAdapter(SAESpanResidualGraft):
    """Dense MLP residual adapter sharing IDENTICAL ``phi_deadzone + tilde_Pi + D + L_dorm``.

    Supports ``capacity="matched_ufr"`` (~1,216 params), ``capacity="matched_loreft"``
    (~9,220 params), or explicit ``layer_widths`` matching a ``LayerizedDAG``.
    """

    def __init__(
        self,
        atom_basis: torch.Tensor,
        whitening: FrozenWhiteningProjection,
        *,
        capacity: Literal["matched_ufr", "matched_loreft", "custom"] = "matched_ufr",
        layer_widths: Sequence[int] | None = None,
        gamma_tilde: torch.Tensor | float = 0.15,
        tau_gate: float = 0.15,
        delta_dz: float = 0.05,
        rho: float = 0.15,
        cap_mode: CapMode = "smooth",
        leaky_ste_eps: float = 0.0,
        seed: int = 42,
    ) -> None:
        r = int(whitening.d_out)
        k = int(atom_basis.shape[0])
        if layer_widths is not None:
            widths = [int(w) for w in layer_widths]
        elif capacity == "matched_loreft":
            widths = _widths_for_target_params(r, k, 9220)
        else:
            widths = _widths_for_target_params(r, k, 1216)

        router = _DenseRouterMLP(widths, seed=seed)
        super().__init__(
            router=router,
            atom_basis=atom_basis,
            whitening=whitening,
            gamma_tilde=gamma_tilde,
            tau_gate=tau_gate,
            delta_dz=delta_dz,
            rho=rho,
            cap_mode=cap_mode,
            leaky_ste_eps=leaky_ste_eps,
        )
        self.capacity = capacity
        self.layer_widths = list(widths)


# ---------------------------------------------------------------------------
# 6. Random Sparse-Mask Control (Matched Active Params + Same Deadzone/Cap/Span)
# ---------------------------------------------------------------------------


class _MaskedLinear(nn.Module):
    """Linear layer with a fixed static binary sparsity mask ``M`` (exact zero off-mask).

    ``carrier_weight`` optionally adds fixed, untrained weights for units that only pass a value on; those
    units have an empty mask row and no bias.
    """

    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor, *, carrier_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        if tuple(mask.shape) != (out_features, in_features):
            raise ValueError(f"Mask shape {tuple(mask.shape)} != ({out_features}, {in_features}).")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.float32))
        self.register_buffer("mask", mask.detach().float().clone())
        fixed = torch.zeros_like(self.mask) if carrier_weight is None else carrier_weight.detach().float().clone()
        self.register_buffer("carrier_weight", fixed)  # (out, in)
        self.register_buffer("bias_mask", (fixed.abs().sum(dim=1) == 0.0).float())  # (out,): zero for carriers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self.mask + self.carrier_weight, self.bias * self.bias_mask)

    @property
    def num_active_weights(self) -> int:
        return int((self.mask > 0.5).sum().item())

    @property
    def num_active_biases(self) -> int:
        return int((self.bias_mask > 0.5).sum().item())


def _live_units(support: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Per layer (inputs first), which units have a directed path to an output; ``support[l]`` is (w_out, w_in) bool."""
    live = [torch.ones((int(support[-1].shape[0]),), dtype=torch.bool)]
    for mask in reversed(list(support)):
        live.insert(0, mask[live[0]].any(dim=0))
    return live


def _output_units(support: Sequence[torch.Tensor], evolved: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Per layer, which units compute or carry an output: the last layer, and every unit its carriers copy from.

    ``support[l]`` is (w_out, w_in) bool; ``evolved[l]`` (w_out,) is False on the units that only carry a value on.
    """
    units = [torch.ones((int(support[-1].shape[0]),), dtype=torch.bool)]
    for mask, ev in zip(reversed(support[1:]), reversed(evolved[1:])):
        units.insert(0, mask[units[0] & ~ev].any(dim=0))
    return units


def _parameter_counts(support: Sequence[torch.Tensor], trained: Sequence[torch.Tensor]) -> dict[str, int]:
    """Trainable parameters (incoming edges plus one bias per trained unit), in all and on units an output reads.

    ``support[l]`` (w_out, w_in) holds every edge into layer ``l + 1``, ``trained[l]`` (w_out,) its trained units.
    Parameters of a unit without a path to an output never receive a gradient, so only the live count is capacity.
    """
    live = _live_units(support)[1:]
    per_unit = [mask.sum(dim=1) + 1 for mask in support]
    return {
        "nominal_params": int(sum(int(n[t].sum().item()) for n, t in zip(per_unit, trained))),
        "live_params": int(sum(int(n[t & lv].sum().item()) for n, t, lv in zip(per_unit, trained, live))),
    }


def _router_parameter_counts(layers: Sequence[_MaskedLinear]) -> dict[str, int]:
    return _parameter_counts(
        [(layer.mask > 0.5) | (layer.carrier_weight != 0.0) for layer in layers], [layer.bias_mask > 0.5 for layer in layers]
    )


def _swap_edge_sources(mask: torch.Tensor, rows: torch.Tensor, gen: torch.Generator, *, sweeps: int = 20) -> None:
    """Randomize ``mask`` (w_out, w_in) in place by double-edge swaps among the edges into ``rows``.

    A swap exchanges the sources of two edges and is refused when it would double an edge, so every unit keeps its
    number of incoming edges and every source its number of consumers among ``rows``.
    """
    edges = [(r, c) for r, c in torch.nonzero(mask > 0.5).tolist() if bool(rows[r])]
    present = set(edges)
    for i, j in torch.randint(0, max(1, len(edges)), (int(sweeps) * len(edges), 2), generator=gen).tolist():
        (r1, c1), (r2, c2) = edges[i], edges[j]
        if (r1, c2) in present or (r2, c1) in present:
            continue
        present.difference_update((edges[i], edges[j]))
        edges[i], edges[j] = (r1, c2), (r2, c1)
        present.update((edges[i], edges[j]))
    mask[rows] = 0.0
    for r, c in edges:
        mask[r, c] = 1.0


class _RandomSparseRouter(nn.Module):
    """Randomly wired sparse MLP matching layer widths & exact active edge counts."""

    def __init__(
        self,
        layer_widths: Sequence[int],
        active_edges_per_layer: Sequence[int],
        *,
        seed: int = 42,
        output_init_scale: float = 0.05,
    ) -> None:
        super().__init__()
        widths = [int(w) for w in layer_widths]
        n_layers = len(widths) - 1
        if len(active_edges_per_layer) != n_layers:
            raise ValueError(
                f"Expected {n_layers} edge counts matching layer_widths={widths}, "
                f"got {len(active_edges_per_layer)}."
            )
        self.layer_widths = widths
        self.num_layers = n_layers
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        layers = nn.ModuleList()

        for l_idx in range(n_layers):
            w_in, w_out = widths[l_idx], widths[l_idx + 1]
            total = w_in * w_out
            k_act = max(w_out, min(total, int(active_edges_per_layer[l_idx])))
            mask = torch.zeros((w_out, w_in), dtype=torch.float32)
            # Guarantee every output neuron has >= 1 random active incoming edge
            for row in range(w_out):
                col = int(torch.randint(0, w_in, (1,), generator=gen).item())
                mask[row, col] = 1.0
            remaining = k_act - int(mask.sum().item())
            if remaining > 0:
                zero_pos = torch.nonzero(mask.reshape(-1) < 0.5, as_tuple=False).reshape(-1)
                perm = zero_pos[torch.randperm(int(zero_pos.numel()), generator=gen)[:remaining]]
                mask.reshape(-1)[perm] = 1.0

            ml = _MaskedLinear(w_in, w_out, mask)
            with torch.no_grad():
                fan_in_eff = max(1.0, float(k_act) / float(max(1, w_out)))
                std = (
                    float(output_init_scale) / math.sqrt(fan_in_eff)
                    if l_idx == n_layers - 1
                    else 1.0 / math.sqrt(fan_in_eff)
                )
                w_init = torch.randn((w_out, w_in), generator=gen, dtype=torch.float32) * std
                ml.weight.copy_(w_init * mask)
                ml.bias.zero_()
            layers.append(ml)

        self.layers = layers

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = coords.float().to(self.layers[0].bias.device)  # no-op on the CPU
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = torch.tanh(h)
        return h

    def num_active_parameters(self) -> int:
        total = 0
        for layer in self.layers:
            assert isinstance(layer, _MaskedLinear)
            total += layer.num_active_weights + layer.num_active_biases
        return total

    def parameter_counts(self) -> dict[str, int]:
        return _router_parameter_counts(self.layers)


class _RewiredGraphRouter(nn.Module):
    r"""The reference graph with the sources of its evolved edges permuted at random within each layer.

    An evolved unit keeps its layer, activation and number of incoming edges; units that only carry a value to
    the next layer keep their one fixed weight and are not trained. The sources are exchanged among the edges
    into units that reach an output, so every source keeps its number of such consumers. The same units therefore
    reach an output as in the evolved graph, and the control has as many trainable parameters, nominal and live.
    Drawing every source independently would keep only the nominal count: units would lose their last consumer.
    Edges into units that reach no output stay as they are. ``rewired_edge_frac`` is the share of the live evolved
    edges that the reference does not have; it is small when a layer offers few exchanges.
    ``output_init_scale`` shrinks the initial weights of every evolved output unit, also of those that end before the
    last layer and are carried to it, so that all outputs start close to zero.
    """

    def __init__(self, reference: LayerizedDAG, *, seed: int = 42, output_init_scale: float = 0.05) -> None:
        super().__init__()
        self.layer_widths = [int(w) for w in reference.layer_widths]
        self.num_layers = len(self.layer_widths) - 1
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        layers = nn.ModuleList()
        supports = [m.detach().cpu().bool() for m in reference.support_masks]
        evolved_units = [m.detach().cpu().bool() for m in reference.is_novel_mask]
        live = _live_units(supports)[1:]
        outputs = _output_units(supports, evolved_units)
        n_live_edges, n_new_edges = 0, 0
        for idx in range(self.num_layers):
            support = supports[idx]  # (w_out, w_in)
            evolved = evolved_units[idx]  # (w_out,)
            w_out, w_in = int(support.shape[0]), int(support.shape[1])
            mask = torch.zeros((w_out, w_in), dtype=torch.float32)
            carrier = torch.zeros((w_out, w_in), dtype=torch.float32)
            std = torch.ones((w_out, 1), dtype=torch.float32)
            for row in range(w_out):
                fan_in = int(support[row].sum().item())
                if bool(evolved[row]):
                    mask[row, support[row]] = 1.0
                    std[row] = (float(output_init_scale) if bool(outputs[idx][row]) else 1.0) / math.sqrt(max(1, fan_in))
                else:
                    carrier[row, support[row]] = 1.0
            rows = evolved & live[idx]
            _swap_edge_sources(mask, rows, gen)
            n_live_edges += int(mask[rows].sum().item())
            n_new_edges += int(((mask > 0.5) & ~support)[rows].sum().item())
            layer = _MaskedLinear(w_in, w_out, mask, carrier_weight=carrier)
            with torch.no_grad():
                layer.weight.copy_(torch.randn((w_out, w_in), generator=gen, dtype=torch.float32) * std * mask)
            layers.append(layer)
            self.register_buffer(f"act_ids_{idx}", reference.layer_act_ids[idx].detach().cpu().long().clone())
        self.layers = layers
        self.rewired_edge_frac = float(n_new_edges / max(1, n_live_edges))

    def _activate(self, idx: int, pre: torch.Tensor) -> torch.Tensor:
        ids = getattr(self, f"act_ids_{idx}")
        groups = [(int(a), (ids == a).nonzero(as_tuple=True)[0]) for a in torch.unique(ids).tolist()]
        parts = [TRACK1_ACTIVATION_FNS[a](pre.index_select(1, cols)) for a, cols in groups]
        order = torch.argsort(torch.cat([cols for _, cols in groups]))
        return torch.cat(parts, dim=1).index_select(1, order)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = coords.float().to(self.layers[0].bias.device)  # no-op on the CPU
        for idx, layer in enumerate(self.layers):
            h = self._activate(idx, layer(h))
        return h

    def num_active_parameters(self) -> int:
        return sum(layer.num_active_weights + layer.num_active_biases for layer in self.layers)

    def parameter_counts(self) -> dict[str, int]:
        return _router_parameter_counts(self.layers)


class RandomSparseMaskControl(SAESpanResidualGraft):
    """Random sparse control for the evolved graft, sharing its deadzone, projection, atoms and dormancy loss.

    ``match="trainable"`` (default, needs ``reference_layerized``) permutes the sources of the evolved edges and
    keeps everything else, so the control has as many trainable parameters as the evolved graph, and as many of
    them reach an output (``parameter_counts``).
    ``match="edges"`` is the arm of the registered runs: a tanh network with as many nonzero entries per layer as
    the layered graph, in which the graph's identity carriers count as edges, so that it has about twice the
    trainable parameters of the graph it controls for (review of 2026-12-21, P3-E-10).
    """

    def __init__(
        self,
        atom_basis: torch.Tensor,
        whitening: FrozenWhiteningProjection,
        *,
        reference_layerized: LayerizedDAG | None = None,
        layer_widths: Sequence[int] | None = None,
        active_edges_per_layer: Sequence[int] | None = None,
        gamma_tilde: torch.Tensor | float = 0.15,
        tau_gate: float = 0.15,
        delta_dz: float = 0.05,
        rho: float = 0.15,
        cap_mode: CapMode = "smooth",
        leaky_ste_eps: float = 0.0,
        seed: int = 42,
        match: Literal["trainable", "edges"] = "trainable",
    ) -> None:
        if match not in ("trainable", "edges"):
            raise ValueError(f"match must be 'trainable' or 'edges', got {match!r}.")
        router: _RewiredGraphRouter | _RandomSparseRouter
        if reference_layerized is not None and match == "trainable":
            router = _RewiredGraphRouter(reference_layerized, seed=seed)
            widths = list(router.layer_widths)
            edges = [layer.num_active_weights for layer in router.layers]
        elif reference_layerized is not None:
            widths = list(reference_layerized.layer_widths)
            edges = [int(m.sum().item()) for m in reference_layerized.support_masks]
            router = _RandomSparseRouter(widths, edges, seed=seed)
        elif layer_widths is not None and active_edges_per_layer is not None:
            widths = [int(w) for w in layer_widths]
            edges = [int(e) for e in active_edges_per_layer]
            router = _RandomSparseRouter(widths, edges, seed=seed)
        else:
            r = int(whitening.d_out)
            k = int(atom_basis.shape[0])
            widths = [r, 24, 16, k]
            edges = [96, 128, 48]
            router = _RandomSparseRouter(widths, edges, seed=seed)

        super().__init__(
            router=router,
            atom_basis=atom_basis,
            whitening=whitening,
            gamma_tilde=gamma_tilde,
            tau_gate=tau_gate,
            delta_dz=delta_dz,
            rho=rho,
            cap_mode=cap_mode,
            leaky_ste_eps=leaky_ste_eps,
        )
        self.layer_widths = list(widths)
        self.active_edges_per_layer = list(edges)
        self.match = match
        self.reference_parameter_counts = (
            None
            if reference_layerized is None
            else _parameter_counts(
                [m.detach().cpu().bool() for m in reference_layerized.support_masks],
                [m.detach().cpu().bool() for m in reference_layerized.is_novel_mask],
            )
        )

    def num_active_parameters(self) -> int:
        """Nominal count: every trained edge and bias, also those of units without a path to an output."""
        assert isinstance(self.router, (_RandomSparseRouter, _RewiredGraphRouter))
        return self.router.num_active_parameters()

    def num_trainable_parameters(self) -> int:
        """The same count: the masked entries of the dense weight tensors are never trained."""
        return self.num_active_parameters()

    def parameter_counts(self) -> dict[str, Any]:
        """Nominal and live trainable parameters of the control and, when known, of the evolved graph it controls for."""
        assert isinstance(self.router, (_RandomSparseRouter, _RewiredGraphRouter))
        out: dict[str, Any] = {"match": self.match, **self.router.parameter_counts()}
        if self.reference_parameter_counts is not None:
            out.update({f"evolved_{k}": v for k, v in self.reference_parameter_counts.items()})
        if isinstance(self.router, _RewiredGraphRouter):
            out["rewired_edge_frac"] = self.router.rewired_edge_frac
        return out


# ---------------------------------------------------------------------------
# 7. P3-H1 Safety Controls: Unconstrained Soft-Prompt & Spherical Norm-Lock
# ---------------------------------------------------------------------------


class UnconstrainedSoftPromptControl(nn.Module):
    """Unconstrained continuous residual perturbation control (``P3-H1`` negative control).

    Directly adds an unconstrained learnable perturbation ``Delta h_t in R^{d_model}``
    (either a learned residual vector bank or unconstrained MLP projection) with NO
    SAE-span constraint, NO deadzone, and NO relative norm cap.
    """

    def __init__(
        self,
        d_model: int,
        *,
        whitening: FrozenWhiteningProjection | None = None,
        hidden_dim: int = 32,
        init_scale: float = 0.01,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.init_scale = float(init_scale)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        if whitening is not None:
            if not whitening.is_frozen:
                raise RuntimeError("Whitening must be frozen.")
            self.register_buffer("mu_ref", whitening.mu_ref.float())
            self.register_buffer("w_white", whitening.W_white.float())
            self.eps_norm = float(whitening._eps_norm)
            r = int(whitening.d_out)
            self.fc1 = nn.Linear(r, int(hidden_dim))
            self.fc2 = nn.Linear(int(hidden_dim), self.d_model)
            with torch.no_grad():
                self.fc1.weight.copy_(torch.randn(self.fc1.weight.shape, generator=gen) / math.sqrt(r))
                self.fc1.bias.zero_()
                self.fc2.weight.copy_(
                    torch.randn(self.fc2.weight.shape, generator=gen) * (init_scale / math.sqrt(hidden_dim))
                )
                self.fc2.bias.zero_()
            self.mode = "unconstrained_mlp"
            self.soft_vec = None
        else:
            self.register_buffer("mu_ref", None)
            self.register_buffer("w_white", None)
            self.eps_norm = 1e-8
            self.fc1 = None
            self.fc2 = None
            self.soft_vec = nn.Parameter(
                torch.randn((self.d_model,), generator=gen, dtype=torch.float32) * init_scale
            )
            self.mode = "soft_vector"

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device

        if self.mode == "unconstrained_mlp" and self.fc1 is not None and self.fc2 is not None:
            with torch.no_grad():
                h_f = h_at_hook.detach().to(device=self.mu_ref.device, dtype=torch.float32)
                c = h_f - self.mu_ref
                w = torch.matmul(c, self.w_white.T)
                u = w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + self.eps_norm)
            dh = self.fc2(torch.tanh(self.fc1(u)))
        else:
            assert self.soft_vec is not None
            dh = self.soft_vec.view(*([1] * (h_at_hook.ndim - 1)), self.d_model).expand_as(h_at_hook)

        if content_mask is not None:
            dh = dh * content_mask.to(device=dh.device, dtype=dh.dtype).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    def num_trainable_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)


class SphericalLockControl(SAESpanResidualGraft):
    """Rigid spherical norm-lock ablation ``||h'_t||_2 == ||h_t||_2`` (Aparin & Gaintseva 2026)."""

    def __init__(
        self,
        router: nn.Module,
        atom_basis: torch.Tensor,
        whitening: FrozenWhiteningProjection,
        *,
        gamma_tilde: torch.Tensor | float = 0.15,
        tau_gate: float = 0.15,
        delta_dz: float = 0.05,
        rho: float = 0.15,
        leaky_ste_eps: float = 0.0,
    ) -> None:
        super().__init__(
            router=router,
            atom_basis=atom_basis,
            whitening=whitening,
            gamma_tilde=gamma_tilde,
            tau_gate=tau_gate,
            delta_dz=delta_dz,
            rho=rho,
            cap_mode="spherical_lock",
            leaky_ste_eps=leaky_ste_eps,
        )


__all__ = [
    "ConditionalCASTBaseline",
    "ContinualOLoRA",
    "ContinualTailLoRA",
    "DenseMLPResidualAdapter",
    "LoReFTAdapter",
    "OLoRAAdapterLayer",
    "RandomSparseMaskControl",
    "SphericalLockControl",
    "StaticSteeringBaseline",
    "UnconstrainedSoftPromptControl",
    "compute_off_topic_kl_reg",
]

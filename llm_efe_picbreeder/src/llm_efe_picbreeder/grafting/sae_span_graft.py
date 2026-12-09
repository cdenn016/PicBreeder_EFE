"""On-Manifold SAE-Span Residual Graft Law (Theorems 1, 2 & 4).

Implements the exact locked mathematical law from ``00_MASTER_PLAN.md`` §2 and
``03_math_grafting_theory.md`` §§1–2, 4:

  1. Frozen whitened input coordinates ``u_t = P_white^(l)(h_t^(l)) in S^{r-1}``
     (``r = 16``, BOS excluded, strictly frozen w.r.t. ``theta_g``).
  2. Single shared-weight sparse NEAT DAG ``f_g: R^16 -> R^K`` (``K = 8``,
     reusing ``shared_concept_router`` + lossless ``LayerizedDAG`` port
     ``max|Delta| <= 1e-5`` and support-preserved ``DifferentiableDAG``).
  3. Locked ``C^1``-smooth odd bipolar deadzone gate:
         phi_deadzone(u) = sign(u) * max(0, |u| - tau_gate)^2 / (max(0, |u| - tau_gate) + delta_dz)
     (``tau_gate = 0.15, delta_dz = 0.05``) with optional backward-only leaky STE
     (``leaky_ste_eps = 0.05``, bitwise exact ``0.0`` forward in deadzone,
     non-zero backward gradient for cold-start editing — curing Trap T3!).
  4. Dimensionless scale-invariant scaling ``gamma_k(h_t) = ||h_t^(l)||_2 * gamma_tilde_k``
     (frozen prefix scalar independent of ``theta_g``, portable across the ``128x``
     residual-norm divergence between ``GPT-2``, ``Gemma-2-2B``, and ``Gemma-3-1B``).
  5. Locked ``C^infty`` smooth radial cap ``tilde_Pi_{R_t}(v_t) = ||h_t||_2 * tilde_Pi_rho(v_tilde_t)``
     via masked-before-``sqrt`` safe-norm evaluation (``sq > 1e-24``, exact
     ``tanh(r/rho)/r -> 1/rho`` limit at ``r = 0``, exact linear Jacobian ``I`` at
     ``v_tilde = 0``, zero autograd ``NaN``s — curing Trap T2!).
  6. Exact off-topic dormancy hinge ``L_dorm`` on ``D_off^train`` (Trap T4 cure!)
     and exact pre-cap ``arctanh`` inversion ``alpha_pre = R_t * arctanh(alpha / R_t)``
     for exact on-trigger parity against static steering.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.cppn.genome import Genome, InnovationTracker, NodeKind

from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
)
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_NAMES,
    Track1CircuitEvaluator,
    validate_dag_invariants,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge.shared_concept_router import (
    create_initial_shared_router_genome,
)
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

CapMode = Literal["smooth", "hard", "unbounded", "spherical_lock"]


# ---------------------------------------------------------------------------
# 1. Locked C^1 Smooth Odd Deadzone & Exact Inverse
# ---------------------------------------------------------------------------


def smooth_odd_deadzone(
    u: torch.Tensor,
    *,
    tau_gate: float = 0.15,
    delta_dz: float = 0.05,
    leaky_ste_eps: float = 0.0,
) -> torch.Tensor:
    """Locked ``C^1``-smooth odd bipolar deadzone (Eq. M1 / 1.2) + optional backward-only STE.

    Forward:
      ``phi(u) = sign(u) * s^2 / (s + delta_dz)`` where ``s = max(0, |u| - tau_gate)``.
      Identically ``0.0`` (and derivative ``0.0``) for all ``|u| <= tau_gate``.

    Backward-only leaky STE (``leaky_ste_eps > 0``, Trap T3 cold-start cure):
      Forward remains bitwise exact ``0.0`` inside ``[-tau_gate, tau_gate]``, while
      backward receives ``leaky_ste_eps`` slope so a dormant channel can awaken.
    """
    tau = float(tau_gate)
    delta = float(delta_dz)
    if tau < 0.0:
        raise ValueError(f"tau_gate must be >= 0, got {tau}.")
    if delta < 0.0:
        raise ValueError(f"delta_dz must be >= 0, got {delta}.")

    abs_u = u.abs()
    s = F.relu(abs_u - tau)
    sign_u = torch.sign(u)

    if delta > 0.0:
        y_exact = sign_u * ((s * s) / (s + delta))
    else:
        # Soft-thresholding limit delta_dz -> 0^+
        y_exact = sign_u * s

    eps_ste = float(leaky_ste_eps)
    if eps_ste > 0.0:
        in_dz = abs_u <= tau
        # Forward: eps_ste * (u - u.detach()) == 0.0 bitwise exact; Backward: d/du == eps_ste!
        ste_zero = eps_ste * (u - u.detach())
        return torch.where(in_dz, ste_zero, y_exact)
    return y_exact


def invert_smooth_odd_deadzone(
    target_phi: torch.Tensor | float,
    *,
    tau_gate: float = 0.15,
    delta_dz: float = 0.05,
) -> torch.Tensor:
    """Exact analytical inverse of ``phi_deadzone`` (Eq. 2.6b proof).

    Solves ``s^2 / (s + delta_dz) = |target_phi|`` via the exact positive quadratic root
    ``s* = 0.5 * (a + sqrt(a^2 + 4 * a * delta_dz))`` and returns ``sign(target) * (tau + s*)``
    (or exact ``0.0`` when ``target_phi == 0``).
    """
    t = torch.as_tensor(target_phi, dtype=torch.float64)
    a = t.abs()
    s_star = 0.5 * (a + torch.sqrt(a * a + 4.0 * a * float(delta_dz)))
    u_mag = torch.where(a > 0.0, float(tau_gate) + s_star, torch.zeros_like(a))
    return torch.sign(t) * u_mag


# ---------------------------------------------------------------------------
# 2. Locked C^infty Smooth Radial Cap (NaN-Free Safe Norm) & Pre-Cap Inversion
# ---------------------------------------------------------------------------


def invert_cap_amplitude(
    alpha: torch.Tensor | float,
    r_cap: torch.Tensor | float,
    *,
    cap_mode: CapMode = "smooth",
) -> torch.Tensor:
    """Exact pre-cap amplitude ``alpha_pre`` yielding post-cap magnitude ``alpha`` (Eq. 2.6b).

    - Under ``cap_mode="smooth"`` (strictly ``|alpha| < r_cap``):
        ``alpha_pre = r_cap * arctanh(alpha / r_cap)``
    - Under ``cap_mode="hard"`` (``|alpha| <= r_cap``):
        ``alpha_pre = alpha``
    - Under ``cap_mode="unbounded"``:
        ``alpha_pre = alpha``
    """
    a = torch.as_tensor(alpha, dtype=torch.float64)
    r = torch.as_tensor(r_cap, dtype=torch.float64)
    if cap_mode == "smooth":
        if bool((a.abs() >= r).any().item()):
            raise ValueError(
                "Smooth radial cap inversion requires strictly |alpha| < R_t = rho * ||h||_2."
            )
        return r * torch.atanh(a / r)
    if cap_mode == "hard":
        if bool((a.abs() > r + 1e-12).any().item()):
            raise ValueError("Hard radial cap inversion requires |alpha| <= R_t.")
        return a
    return a


def compute_exact_on_trigger_preactivation(
    alpha: torch.Tensor | float,
    gamma_h: torch.Tensor | float,
    r_cap: torch.Tensor | float,
    *,
    tau_gate: float = 0.15,
    delta_dz: float = 0.05,
    cap_mode: CapMode = "smooth",
) -> torch.Tensor:
    """Compute exact ``f_{g,k}`` achieving post-cap steering ``alpha * d_k`` identically (Eq. 2.6b)."""
    alpha_pre = invert_cap_amplitude(alpha, r_cap, cap_mode=cap_mode)
    target_phi = alpha_pre / torch.as_tensor(gamma_h, dtype=torch.float64)
    return invert_smooth_odd_deadzone(target_phi, tau_gate=tau_gate, delta_dz=delta_dz)


class SmoothDeadzoneCap(nn.Module):
    """Combined ``C^1`` odd deadzone + ``C^infty`` ``NaN``-free smooth radial cap module."""

    def __init__(
        self,
        *,
        tau_gate: float = 0.15,
        delta_dz: float = 0.05,
        rho: float = 0.15,
        cap_mode: CapMode = "smooth",
        leaky_ste_eps: float = 0.0,
    ) -> None:
        super().__init__()
        if tau_gate < 0.0:
            raise ValueError(f"tau_gate must be >= 0, got {tau_gate}.")
        if delta_dz < 0.0:
            raise ValueError(f"delta_dz must be >= 0, got {delta_dz}.")
        if cap_mode != "unbounded" and rho <= 0.0:
            raise ValueError(f"rho must be > 0 for cap_mode={cap_mode!r}, got {rho}.")
        if cap_mode not in ("smooth", "hard", "unbounded", "spherical_lock"):
            raise ValueError(f"Unsupported cap_mode {cap_mode!r}.")

        self.tau_gate = float(tau_gate)
        self.delta_dz = float(delta_dz)
        self.rho = float(rho)
        self.cap_mode: CapMode = cap_mode
        self.leaky_ste_eps = float(leaky_ste_eps)

    def apply_deadzone(
        self,
        u: torch.Tensor,
        *,
        leaky_ste_eps: float | None = None,
    ) -> torch.Tensor:
        eps = self.leaky_ste_eps if leaky_ste_eps is None else float(leaky_ste_eps)
        return smooth_odd_deadzone(
            u,
            tau_gate=self.tau_gate,
            delta_dz=self.delta_dz,
            leaky_ste_eps=eps,
        )

    def apply_radial_cap(
        self,
        v_tilde: torch.Tensor,
        h_norm: torch.Tensor,
        *,
        h_base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply scale-invariant radial cap to dimensionless ``v_tilde`` (masked-before-sqrt guard!).

        Computes:
          ``dh = ||h||_2 * fac(||v_tilde||_2) * v_tilde``
        where for ``cap_mode="smooth"``:
          ``fac(r) = rho * tanh(r / rho) / r`` for ``r > 1e-4 * rho``,
          ``fac(r) = 1 - r^2 / (3 * rho^2)`` for ``1e-12 < r <= 1e-4 * rho``,
          ``fac(r) = 1`` for ``r <= 1e-12`` (``sq <= 1e-24``).

        Guarantees:
          - Exact ``0.0`` output when ``v_tilde == 0``;
          - Exact linear Jacobian ``I`` at ``v_tilde == 0`` (scaled by ``h_norm``);
          - Zero ``NaN``s in forward or backward anywhere!
        """
        hn = h_norm.detach().to(device=v_tilde.device, dtype=v_tilde.dtype)
        if self.cap_mode == "unbounded":
            return hn * v_tilde

        rho = float(self.rho)
        sq = (v_tilde * v_tilde).sum(dim=-1, keepdim=True)
        active = sq > 1e-24

        if self.cap_mode == "hard":
            r_safe = torch.sqrt(torch.where(active, sq, torch.ones_like(sq)))
            fac = torch.where(active, torch.clamp(rho / r_safe, max=1.0), torch.ones_like(r_safe))
            return hn * fac * v_tilde

        # Smooth radial cap (also used as inner step before spherical norm lock)
        small_thresh_sq = (1e-4 * rho) ** 2
        far = sq > small_thresh_sq
        r_safe = torch.sqrt(torch.where(far, sq, torch.ones_like(sq)))
        fac_far = (rho * torch.tanh(r_safe / rho)) / r_safe
        fac_near = 1.0 - sq / (3.0 * rho * rho)
        fac = torch.where(far, fac_far, torch.where(active, fac_near, torch.ones_like(sq)))
        dh = hn * fac * v_tilde

        if self.cap_mode == "spherical_lock":
            if h_base is None:
                raise ValueError("cap_mode='spherical_lock' requires h_base to preserve ||h'||_2 == ||h||_2.")
            hb = h_base.detach().to(device=v_tilde.device, dtype=v_tilde.dtype)
            h_raw = hb + dh
            raw_sq = (h_raw * h_raw).sum(dim=-1, keepdim=True)
            raw_ok = raw_sq > 1e-24
            raw_norm = torch.sqrt(torch.where(raw_ok, raw_sq, torch.ones_like(raw_sq)))
            h_locked = torch.where(raw_ok, h_raw * (hn / raw_norm), hb)
            return h_locked - hb

        return dh


# ---------------------------------------------------------------------------
# 3. Off-Topic Dormancy Hinge (Trap T4 Cure, Eq. M9 / 4.3)
# ---------------------------------------------------------------------------


def compute_dormancy_hinge(
    f_out: torch.Tensor,
    content_mask: torch.Tensor | None = None,
    *,
    tau_margin: float = 0.10,
) -> torch.Tensor:
    """Zero-bias off-topic dormancy hinge ``L_dorm`` on ``D_off^train`` (Eq. 4.3).

    Penalizes ``ReLU(|f_{g,k}(u_t)| - tau_margin)^2`` strictly over non-BOS valid
    tokens. Whenever ``max_{t,k} |f_{g,k}(u_t)| <= tau_margin < tau_gate``, both
    ``L_dorm`` and ``grad L_dorm`` are identically ``0.0`` (zero bias on untouched
    channels while eliminating edited-channel bias-creep!).
    """
    margin = float(tau_margin)
    if margin < 0.0:
        raise ValueError(f"tau_margin must be >= 0, got {margin}.")
    excess = F.relu(f_out.abs() - margin).pow(2)  # (..., K)
    per_tok = excess.sum(dim=-1)  # (...,)
    if content_mask is not None:
        m = content_mask.to(device=per_tok.device, dtype=per_tok.dtype)
        # Mean over valid tokens per sample, then mean over batch (sequence-length invariant)
        if per_tok.ndim == 2:
            denom = m.sum(dim=1).clamp_min(1.0)
            return ((per_tok * m).sum(dim=1) / denom).mean()
        return (per_tok * m).sum() / m.sum().clamp_min(1.0)
    return per_tok.mean()


# ---------------------------------------------------------------------------
# 4. Single Shared-Weight SAE-Span Residual Graft Module (SAESpanResidualGraft)
# ---------------------------------------------------------------------------


@dataclass
class GraftForwardDetails:
    """Structured diagnostic outputs from ``SAESpanResidualGraft.forward``."""

    h_grafted: torch.Tensor  # (B, S, d_model)
    delta_h: torch.Tensor  # (B, S, d_model)
    f_out: torch.Tensor  # (B, S, K) pre-deadzone router outputs
    gated: torch.Tensor  # (B, S, K) post-deadzone bipolar activations
    is_dormant_per_sample: torch.Tensor  # (B,) bool (True iff max|f_out| <= tau_gate on content tokens)
    active_token_frac: float


class SAESpanResidualGraft(nn.Module):
    """Single shared-weight modular residual graft inside a curated SAE decoder span.

    Supports any router module mapping ``(N, r) -> (N, K)`` — including:
      - ``DifferentiableDAG`` (support-preserved ``Sparse-DAG UFR``),
      - ``LayerizedDAG`` (lossless dense ``UFR+X`` or behavioral-parity ``Dense SGD Twin``),
      - ``DenseMLP`` / ``RandomSparseMask`` controls (guaranteeing ZERO deadzone confound!).
    """

    def __init__(
        self,
        router: nn.Module,
        atom_basis: torch.Tensor,  # (K, d_model) unit-norm SAE decoder atoms
        whitening: FrozenWhiteningProjection | None = None,
        *,
        mu_ref: torch.Tensor | None = None,
        w_white: torch.Tensor | None = None,
        eps_norm: float = 1e-8,
        p_in: torch.Tensor | None = None,
        gamma_tilde: torch.Tensor | float = 0.15,
        tau_gate: float = 0.15,
        delta_dz: float = 0.05,
        rho: float = 0.15,
        cap_mode: CapMode = "smooth",
        leaky_ste_eps: float = 0.0,
    ) -> None:
        super().__init__()
        if atom_basis.ndim != 2:
            raise ValueError(f"atom_basis must be 2D [K, d_model], got shape {tuple(atom_basis.shape)}.")
        k_atoms, d_model = int(atom_basis.shape[0]), int(atom_basis.shape[1])

        # Enforce exact unit-norm columns / rows for atom basis D
        basis_unit = F.normalize(atom_basis.detach().float(), p=2, dim=-1, eps=1e-12)
        self.register_buffer("atom_basis", basis_unit)  # (K, d_model)
        self.num_atoms = k_atoms
        self.d_model = d_model

        if isinstance(gamma_tilde, (int, float)):
            g_vec = torch.full((k_atoms,), float(gamma_tilde), dtype=torch.float32)
        else:
            g_vec = torch.as_tensor(gamma_tilde, dtype=torch.float32).reshape(k_atoms)
        self.register_buffer("gamma_tilde", g_vec.detach().clone())

        # Strictly frozen layer-l whitening buffers (zero autograd dependence on theta_g)
        if whitening is not None:
            if not whitening.is_frozen:
                raise RuntimeError("FrozenWhiteningProjection must be frozen before attaching to graft.")
            mu_t = whitening.mu_ref.float()
            w_t = whitening.W_white.float()
            eps_n = float(whitening._eps_norm)
        elif mu_ref is not None and w_white is not None:
            mu_t = mu_ref.detach().float().clone()
            w_t = w_white.detach().float().clone()
            eps_n = float(eps_norm)
        else:
            raise ValueError("Provide either a frozen `whitening` or explicit (`mu_ref`, `w_white`).")

        if int(mu_t.shape[0]) != d_model or int(w_t.shape[1]) != d_model:
            raise ValueError(
                f"Whitening dim mismatch vs atom_basis d_model={d_model}: "
                f"mu_ref={tuple(mu_t.shape)}, w_white={tuple(w_t.shape)}."
            )
        self.register_buffer("mu_ref", mu_t)
        self.register_buffer("w_white", w_t)  # (d_white, d_model)
        self.eps_norm = eps_n

        if p_in is not None:
            p_t = p_in.detach().float().clone()
            if p_t.ndim != 2 or int(p_t.shape[1]) != int(w_t.shape[0]):
                raise ValueError(
                    f"p_in must have shape [r, {int(w_t.shape[0])}], got {tuple(p_t.shape)}."
                )
            self.register_buffer("p_in", p_t)
            self.input_dim = int(p_t.shape[0])
        else:
            self.register_buffer("p_in", None)
            self.input_dim = int(w_t.shape[0])

        self.router = router
        self.cap = SmoothDeadzoneCap(
            tau_gate=tau_gate,
            delta_dz=delta_dz,
            rho=rho,
            cap_mode=cap_mode,
            leaky_ste_eps=leaky_ste_eps,
        )

    @property
    def tau_gate(self) -> float:
        return self.cap.tau_gate

    @property
    def delta_dz(self) -> float:
        return self.cap.delta_dz

    @property
    def rho(self) -> float:
        return self.cap.rho

    @property
    def cap_mode(self) -> CapMode:
        return self.cap.cap_mode

    @torch.no_grad()
    def extract_coords(self, h_at_hook: torch.Tensor) -> torch.Tensor:
        """Compute strictly frozen whitened input coordinates ``u_t in S^{r-1}`` under ``no_grad()``."""
        h_f32 = h_at_hook.detach().to(device=self.mu_ref.device, dtype=torch.float32)
        centered = h_f32 - self.mu_ref
        whitened = torch.matmul(centered, self.w_white.T)
        norms = torch.linalg.vector_norm(whitened, dim=-1, keepdim=True)
        z = whitened / (norms + self.eps_norm)
        if self.p_in is not None:
            z = torch.matmul(z, self.p_in.T)
        return z

    def compute_router_outputs(
        self,
        h_at_hook: torch.Tensor,
        *,
        u_coords: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate ``f_g(u_t)`` returning shape ``(*lead_dims, K)`` in float32."""
        u = self.extract_coords(h_at_hook) if u_coords is None else u_coords.detach().float()
        lead = u.shape[:-1]
        u_flat = u.reshape(-1, self.input_dim)
        f_flat = self.router(u_flat)
        return f_flat.reshape(*lead, self.num_atoms)

    def forward_detailed(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        u_coords: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        leaky_ste_eps: float | None = None,
    ) -> GraftForwardDetails:
        """Apply the full SAE-span residual graft law with strict BOS/pad exclusion."""
        orig_dtype = h_at_hook.dtype
        orig_device = h_at_hook.device

        f_out = self.compute_router_outputs(h_at_hook, u_coords=u_coords)  # (..., K) float32
        gated = self.cap.apply_deadzone(f_out, leaky_ste_eps=leaky_ste_eps)  # (..., K) float32

        # Dimensionless pre-cap vector v_tilde in S_D = span(D)
        coeffs = gated * self.gamma_tilde.to(device=gated.device, dtype=gated.dtype)  # (..., K)
        v_tilde = torch.matmul(coeffs, self.atom_basis.to(device=gated.device, dtype=gated.dtype))

        if h_norm is None:
            hn = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
        else:
            hn = h_norm.detach().float()
        hn = hn.to(device=v_tilde.device, dtype=v_tilde.dtype)

        dh = self.cap.apply_radial_cap(
            v_tilde,
            hn,
            h_base=h_at_hook.detach().to(device=v_tilde.device, dtype=v_tilde.dtype)
            if self.cap_mode == "spherical_lock"
            else None,
        )

        # Strict BOS & padding exclusion (Math Trap T1)
        if content_mask is not None:
            cm = content_mask.to(device=dh.device, dtype=torch.bool)
            dh = dh * cm.unsqueeze(-1).to(dh.dtype)
            if f_out.ndim == 3:
                # Per-sample dormancy check across valid content tokens
                masked_abs = f_out.detach().abs() * cm.unsqueeze(-1).float()
                max_abs_per_sample = masked_abs.amax(dim=(1, 2))
                is_dormant = max_abs_per_sample <= self.tau_gate
                tok_active = (masked_abs.amax(dim=-1) > self.tau_gate) & cm
                active_frac = float(tok_active.float().sum().item() / max(1.0, float(cm.float().sum().item())))
            else:
                max_abs = f_out.detach().abs().amax(dim=-1)
                is_dormant = (~cm) | (max_abs <= self.tau_gate)
                active_frac = float(
                    ((max_abs > self.tau_gate) & cm).float().sum().item()
                    / max(1.0, float(cm.float().sum().item()))
                )
        else:
            if f_out.ndim == 3:
                is_dormant = f_out.detach().abs().amax(dim=(1, 2)) <= self.tau_gate
                active_frac = float((f_out.detach().abs().amax(dim=-1) > self.tau_gate).float().mean().item())
            else:
                is_dormant = f_out.detach().abs().amax(dim=-1) <= self.tau_gate
                active_frac = float((~is_dormant).float().mean().item())

        dh_cast = dh.to(device=orig_device, dtype=orig_dtype)
        h_grafted = h_at_hook + dh_cast
        return GraftForwardDetails(
            h_grafted=h_grafted,
            delta_h=dh_cast,
            f_out=f_out,
            gated=gated,
            is_dormant_per_sample=is_dormant,
            active_token_frac=active_frac,
        )

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        u_coords: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        leaky_ste_eps: float | None = None,
    ) -> torch.Tensor:
        """Return ``h_grafted = h_at_hook + delta_h`` (usable directly as ``graft_fn``!)."""
        return self.forward_detailed(
            h_at_hook,
            content_mask=content_mask,
            u_coords=u_coords,
            h_norm=h_norm,
            leaky_ste_eps=leaky_ste_eps,
        ).h_grafted

    def num_trainable_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 5. NEAT Multi-Output Graft Genome Helpers & Lossless LayerizedDAG Port
# ---------------------------------------------------------------------------


def create_initial_graft_genome(
    num_inputs: int = 16,
    num_outputs: int = 8,
    tracker: InnovationTracker | None = None,
    rng: random.Random | None = None,
    *,
    activations: Sequence[str] = TRACK1_ACTIVATION_NAMES,
    init_hidden_nodes: int = 4,
    init_edges_per_hidden: int = 2,
    init_weight_std: float = 0.25,
    init_bias_std: float = 0.05,
) -> Genome:
    """Create a minimal sparse multi-output NEAT graft genome (identity bipolar outputs).

    Reuses ``create_initial_shared_router_genome`` and centers output biases near ``0.0``
    so initial grafts start near the deadzone rather than pinned at ``-1.2`` (sigmoid bias).
    """
    r = rng if rng is not None else random.Random(42)
    tr = tracker if tracker is not None else InnovationTracker(
        initial_node_id=int(num_inputs) + int(num_outputs) + max(1, int(init_hidden_nodes))
    )
    genome = create_initial_shared_router_genome(
        num_inputs=int(num_inputs),
        num_outputs=int(num_outputs),
        tracker=tr,
        rng=r,
        activations=activations,
        init_hidden_nodes=int(init_hidden_nodes),
        init_edges_per_hidden=int(init_edges_per_hidden),
        init_weight_std=float(init_weight_std),
        init_bias_std=float(init_bias_std),
    )
    for oid in genome.output_ids():
        genome.nodes[oid].bias = r.gauss(0.0, float(init_bias_std))
    validate_dag_invariants(genome)
    return genome


def port_graft_genome_to_layerized(
    genome: Genome,
    coords: torch.Tensor,
    *,
    atol: float = 1e-5,
    device: str | torch.device = "cpu",
) -> tuple[LayerizedDAG, DifferentiableDAG, float, float]:
    """Losslessly port a multi-output graft ``Genome`` to ``LayerizedDAG`` & ``DifferentiableDAG``.

    Verifies BOTH ports against ``Track1CircuitEvaluator(..., output_mode="identity")``
    with strict tolerance ``<= atol`` (default ``1e-5``).
    """
    num_in = len(genome.input_ids())
    num_out = len(genome.output_ids())
    evaluator = Track1CircuitEvaluator(
        num_inputs=num_in,
        num_outputs=num_out,
        output_mode="identity",
        device=device,
    )
    x = coords.detach().to(device=device, dtype=torch.float32)

    lay = LayerizedDAG(
        genome,
        num_inputs=num_in,
        num_outputs=num_out,
        output_mode="identity",
        device=device,
    )
    max_lay_diff = lay.verify_equivalence(genome, evaluator, x, atol=atol, strict=True)

    diff_dag = DifferentiableDAG(genome, output_mode="identity", device=device)
    with torch.no_grad():
        ref = evaluator.evaluate_batch([genome], x)[0].detach().cpu()
        got_d = diff_dag(x).detach().cpu()
        max_diff_dag = float((ref - got_d).abs().max().item())
        if max_diff_dag > atol:
            raise AssertionError(
                f"DifferentiableDAG lossless port failed: max|Delta| = {max_diff_dag:.3e} > {atol:.3e}"
            )

    return lay, diff_dag, float(max_lay_diff), float(max_diff_dag)


@torch.no_grad()
def measure_layerized_off_support_awakening(
    weights_before: Sequence[torch.Tensor],
    weights_after: Sequence[torch.Tensor],
    support_masks: Sequence[torch.Tensor],
    *,
    edited_channel: int = 0,
    lr: float | None = None,
    awaken_threshold: float | None = None,
) -> dict[str, float]:
    """Measure Theorem 4 Step-1 row-``j`` & Step-2 upstream off-support awakening on ``LayerizedDAG``.

    When ``awaken_threshold`` is omitted and ``lr`` is given, uses ``0.1 * lr`` to
    separate full-step Adam awakening (``~1.0 * lr`` / ``~0.7441 * lr``) from
    quadratically suppressed Vanilla SGD updates (``O(lr^2 ||G||^2)``).
    """
    if awaken_threshold is None:
        thresh = 0.1 * float(lr) if lr is not None else 1e-6
    else:
        thresh = float(awaken_threshold)

    num_layers = len(weights_before)
    assert len(weights_after) == num_layers and len(support_masks) == num_layers

    # Final layer row-j off-support awakening (Step 1)
    w_last_b = weights_before[-1].detach().cpu().float()
    w_last_a = weights_after[-1].detach().cpu().float()
    m_last = support_masks[-1].detach().cpu().bool()
    off_row_j = ~m_last[edited_channel]
    delta_row_j = (w_last_a[edited_channel] - w_last_b[edited_channel]).abs()

    if bool(off_row_j.any().item()):
        row_j_deltas = delta_row_j[off_row_j]
        row_j_awaken_frac = float((row_j_deltas > thresh).float().mean().item())
        row_j_mean_delta = float(row_j_deltas.mean().item())
        row_j_max_delta = float(row_j_deltas.max().item())
        row_j_count = int(off_row_j.sum().item())
    else:
        row_j_awaken_frac = 0.0
        row_j_mean_delta = 0.0
        row_j_max_delta = 0.0
        row_j_count = 0

    # Untouched output rows k != j drift
    other_rows = [r for r in range(int(w_last_b.shape[0])) if r != edited_channel]
    if other_rows:
        other_row_max = float((w_last_a[other_rows] - w_last_b[other_rows]).abs().max().item())
    else:
        other_row_max = 0.0

    # Upstream layers (< last) off-support & overall awakening (Step 2 cascade)
    up_deltas: list[torch.Tensor] = []
    up_all_deltas: list[torch.Tensor] = []
    for l_idx in range(max(0, num_layers - 1)):
        db = (weights_after[l_idx].detach().cpu().float() - weights_before[l_idx].detach().cpu().float()).abs()
        off_m = ~support_masks[l_idx].detach().cpu().bool()
        if bool(off_m.any().item()):
            up_deltas.append(db[off_m])
        up_all_deltas.append(db.reshape(-1))

    if up_deltas:
        u_cat = torch.cat(up_deltas, dim=0)
        upstream_off_awaken_frac = float((u_cat > thresh).float().mean().item())
        upstream_off_mean_delta = float(u_cat.mean().item())
        upstream_off_max_delta = float(u_cat.max().item())
    else:
        upstream_off_awaken_frac = 0.0
        upstream_off_mean_delta = 0.0
        upstream_off_max_delta = 0.0

    return {
        "threshold": float(thresh),
        "row_j_off_count": float(row_j_count),
        "row_j_off_awaken_frac": row_j_awaken_frac,
        "row_j_off_mean_delta": row_j_mean_delta,
        "row_j_off_max_delta": row_j_max_delta,
        "other_rows_max_delta": other_row_max,
        "upstream_off_awaken_frac": upstream_off_awaken_frac,
        "upstream_off_mean_delta": upstream_off_mean_delta,
        "upstream_off_max_delta": upstream_off_max_delta,
    }


__all__ = [
    "CapMode",
    "GraftForwardDetails",
    "SAESpanResidualGraft",
    "SmoothDeadzoneCap",
    "compute_dormancy_hinge",
    "compute_exact_on_trigger_preactivation",
    "create_initial_graft_genome",
    "invert_cap_amplitude",
    "invert_smooth_odd_deadzone",
    "measure_layerized_off_support_awakening",
    "port_graft_genome_to_layerized",
    "smooth_odd_deadzone",
]

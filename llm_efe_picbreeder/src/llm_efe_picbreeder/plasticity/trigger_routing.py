"""Trigger/Key Routing Families (Theorem 3) & Exponential Token-Decay Gating (Theorem 2).

Implements the exact mathematical routing and temporal gating primitives for Paper 4:

  1. ``LayerBackgroundStats`` & ``fit_layer_background_stats``:
       Fits off-topic unit-residual mean ``mu_off``, shrinkage inverse covariance
       ``Sigma_{bg,lambda}^{-1}`` and symmetric whitening factor
       ``Sigma_{bg,lambda}^{-1/2}``, held-out calibration buffer ``h_cal_raw``,
       and SAE off-topic statistics strictly on ``D_off^dorm`` (zero test leakage!).

  2. Four Trigger/Key Routing Families (Theorem 3):
       - ``GraceCosineBallGate``: Hard epsilon-ball cosine key in raw unit-residual
         space supporting both ``tight`` (train-quantile) and ``loose`` (off-topic)
         threshold regimes and exact bitwise ``0.0`` dormancy outside all balls.
       - ``SoftSAEDifferentialGate``: Pure SAE differential concept key with smooth
         deadzone gate ``tanh(beta * ReLU((s - tau) / scale))``.
       - ``ShrinkageLDAGate``: Pure Shrinkage-LDA residual key with optional ``T0``
         base-domain protection anchors (Seed-42 diagnostic anchor & C2 ablation).
       - ``HybridSAEKeyGate`` (the registered primary router): Exact unit-norm fusion
         ``phi_hyb(h) = [sqrt(1-omega) phi_LDA(h), sqrt(omega) phi_SAE(h)]`` with
         competitive ``T0`` base-domain anchors, optional logarithmic ``N``-task
         union-bound scaling (Eq. 3.2), and bitwise ``0.0`` dormancy outside the
         active trigger cone (Eq. 3.5).

  3. Target-Window Exponential Token-Decay Gate (Theorem 2 Part 3):
       - ``TokenDecayGate``: ``alpha(s) = exp(-lambda * max(0, s - s0))`` (default
         ``s0 = 3, lambda = 0.5``) plus ``constant`` and ``hard_cutoff`` modes.
       - Guarantees exact bitwise ``1.0`` scaling for ``s in {0, ..., s0}``
         (exact ``0.00e+00`` 4-token target parity at ``s0 = 3``) while suppressing
         late autoregressive rollout drift exponentially on tokens 5..48.
       - ``AutoregressiveDecayContext`` synchronizes step offsets ``s`` cleanly
         across KV-cached prefill (``s = 0``) and single-token decode steps
         (``s = 1, 2, ...``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE

DecayMode = Literal["constant", "exponential", "hard_cutoff"]
GraceThresholdMode = Literal["tight", "loose"]


def unit_norm_h(h: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Safely L2-normalize hidden states ``h`` along the last dimension in float32."""
    hf = h.detach().float()
    return hf / (torch.linalg.vector_norm(hf, dim=-1, keepdim=True) + float(eps))


# ---------------------------------------------------------------------------
# 1. Layer Background Statistics (Fitted Strictly on off_dorm, Zero Leak)
# ---------------------------------------------------------------------------


@dataclass
class LayerBackgroundStats:
    """Frozen layer-``l`` off-topic background statistics fitted strictly on ``off_dorm``."""

    layer_idx: int
    d_model: int
    mu_off: torch.Tensor  # (d_model,) mean of unit-normalized off-topic hidden states
    inv_cov: torch.Tensor  # (d_model, d_model) shrinkage inverse covariance Sigma^{-1}
    inv_cov_sqrt: torch.Tensor  # (d_model, d_model) symmetric whitening Sigma^{-1/2}
    x_cal: torch.Tensor  # (N_cal, d_model) unit-normalized held-out half of off_dorm
    h_cal_raw: torch.Tensor  # (N_cal, d_model) raw held-out half of off_dorm (for SAE key cal)
    off_sae_mean: torch.Tensor | None = None  # (d_sae,)
    off_sae_std: torch.Tensor | None = None  # (d_sae,)
    off_sae_fire_rate: torch.Tensor | None = None  # (d_sae,)
    shrinkage: float = 1.0
    white_low_rank: tuple[float, torch.Tensor, torch.Tensor] | None = None  # (a, V (d, r), delta (r,))

    def whiten_unit(self, h: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Compute exact Theorem 3 ``phi_LDA(h) = normalize(Sigma^{-1/2}(h_hat - mu_off))``."""
        dev = h.device
        xn = unit_norm_h(h) - self.mu_off.to(dev)
        if self.white_low_rank is not None:
            a, v, delta = self.white_low_rank
            w = _low_rank_whiten(xn, a, v.to(dev), delta.to(dev))
        else:
            w = torch.matmul(xn, self.inv_cov_sqrt.to(dev).T)
        return w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + float(eps))


def _low_rank_whiten(x: torch.Tensor, a: float, v: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    r"""$x (a I + V \mathrm{diag}(\delta) V^\top)$, the whitening factor without the $d \times d$ matrix."""
    return x * a + torch.matmul(torch.matmul(x, v) * delta, v.T)


@torch.no_grad()
def fit_layer_background_stats(
    layer_idx: int,
    h_off_dorm: torch.Tensor,
    content_mask: torch.Tensor | None = None,
    *,
    sae: PureTorchSAE | None = None,
    shrinkage: float = 1.0,
    max_cal_tokens: int = 512,
    sae_batch_size: int = 256,
    whitening: str = "dense",
) -> LayerBackgroundStats:
    """Fit Shrinkage-LDA inverse covariance, whitening factor, & SAE stats on ``off_dorm``.

    Splits ``h_off_dorm`` along dim 0 into two disjoint halves:
      - First half estimates ``mu_off``, regularized covariance ``Sigma_{bg,lambda}``,
        ``Sigma^{-1}``, and ``Sigma^{-1/2}`` via ``float64`` eigendecomposition.
      - Second half forms the strictly disjoint held-out calibration buffer
        (``x_cal``, ``h_cal_raw``) used to calibrate trigger thresholds ``tau_i``
        without self-overfitting bias.
    """
    h_cpu = h_off_dorm.detach().cpu().float()
    if h_cpu.ndim == 3:
        n_rows = int(h_cpu.shape[0])
        half = max(1, n_rows // 2)
        if content_mask is not None:
            cm = content_mask.detach().cpu().bool()
            h_cov_raw = h_cpu[:half][cm[:half]]
            h_cal_raw = h_cpu[half:][cm[half:]]
        else:
            h_cov_raw = h_cpu[:half].reshape(-1, int(h_cpu.shape[-1]))
            h_cal_raw = h_cpu[half:].reshape(-1, int(h_cpu.shape[-1]))
    elif h_cpu.ndim == 2:
        if content_mask is not None:
            cm = content_mask.detach().cpu().bool().reshape(-1)
            if int(cm.shape[0]) == int(h_cpu.shape[0]):
                h_cpu = h_cpu[cm]
        n_tok = int(h_cpu.shape[0])
        if n_tok == 0:
            raise ValueError("h_off_dorm contains 0 valid tokens after applying content_mask.")
        half = max(1, n_tok // 2)
        h_cov_raw = h_cpu[:half]
        h_cal_raw = h_cpu[half:] if n_tok > 1 else h_cpu[:1]
    else:
        raise ValueError(f"Expected 2D or 3D h_off_dorm, got shape {tuple(h_cpu.shape)}.")

    if int(h_cov_raw.shape[0]) == 0:
        raise ValueError("h_off_dorm first half contains 0 valid tokens for background fitting.")
    if int(h_cal_raw.shape[0]) == 0:
        h_cal_raw = h_cov_raw
    if int(h_cal_raw.shape[0]) > int(max_cal_tokens):
        idx_cal = torch.linspace(0, int(h_cal_raw.shape[0]) - 1, steps=int(max_cal_tokens)).long()
        h_cal_raw = h_cal_raw.index_select(0, idx_cal)

    x_cov = unit_norm_h(h_cov_raw)
    x_cal = unit_norm_h(h_cal_raw)

    d_model = int(x_cov.shape[-1])
    mu_off = x_cov.mean(dim=0)
    xc = (x_cov - mu_off).double()
    denom = max(1, int(xc.shape[0]) - 1)
    if whitening not in ("dense", "low_rank"):
        raise ValueError(f"whitening must be 'dense' or 'low_rank', got {whitening!r}.")
    low_rank: tuple[float, torch.Tensor, torch.Tensor] | None = None
    if whitening == "low_rank" and 2 * int(xc.shape[0]) < d_model:
        # The covariance has rank <= N < d/2: an SVD of the data gives its eigenpairs; the rest is the ridge c I.
        _, sing, vh = torch.linalg.svd(xc / math.sqrt(float(denom)), full_matrices=False)
        ridge = max(1e-6, float(shrinkage) * max(float((sing * sing).sum().item()) / d_model, 1e-6))
        lam = (sing * sing + ridge).clamp_min(1e-8)
        v = vh.T
        inv_cov = (torch.eye(d_model, dtype=torch.float64) / ridge + (v * (1.0 / lam - 1.0 / ridge)) @ v.T).float()
        low_rank = (ridge**-0.5, v.float(), (torch.rsqrt(lam) - ridge**-0.5).float())
        inv_cov_sqrt = torch.zeros((0, d_model), dtype=torch.float32)
    else:
        cov = (xc.T @ xc) / float(denom)
        tr_mean = float(cov.trace().item()) / float(max(1, d_model))
        reg_scale = max(1e-6, float(shrinkage) * max(tr_mean, 1e-6))
        cov_reg = cov + reg_scale * torch.eye(d_model, dtype=torch.float64)
        # Symmetrize before eigh for numerical exactness
        cov_reg = 0.5 * (cov_reg + cov_reg.T)
        eigvals, eigvecs = torch.linalg.eigh(cov_reg)
        eigvals = eigvals.clamp_min(1e-8)
        inv_cov = ((eigvecs * (1.0 / eigvals).unsqueeze(0)) @ eigvecs.T).float()
        inv_cov_sqrt = ((eigvecs * torch.rsqrt(eigvals).unsqueeze(0)) @ eigvecs.T).float()

    off_mean: torch.Tensor | None = None
    off_std: torch.Tensor | None = None
    off_fr: torch.Tensor | None = None
    if sae is not None:
        # LG-06: Compute off-topic SAE stats strictly on h_cov_raw (first half only) so
        # held-out h_cal_raw remains 100% disjoint from BOTH LDA whitening and SAE key selection!
        n_fit = int(h_cov_raw.shape[0])
        sum_a = torch.zeros((sae.d_sae,), dtype=torch.float64)
        sum_sq = torch.zeros((sae.d_sae,), dtype=torch.float64)
        sum_nz = torch.zeros((sae.d_sae,), dtype=torch.float64)
        bs = max(1, int(sae_batch_size))
        for start in range(0, n_fit, bs):
            chunk = h_cov_raw[start : start + bs]
            a_chunk = sae.encode(chunk).float().cpu().double()
            sum_a += a_chunk.sum(dim=0)
            sum_sq += (a_chunk * a_chunk).sum(dim=0)
            sum_nz += (a_chunk > 0.0).double().sum(dim=0)
        inv_n = 1.0 / float(max(1, n_fit))
        mean_d = sum_a * inv_n
        var_d = (sum_sq * inv_n - mean_d * mean_d).clamp_min(0.0)
        off_mean = mean_d.float()
        off_std = torch.sqrt(var_d).float()
        off_fr = (sum_nz * inv_n).float()

    return LayerBackgroundStats(
        layer_idx=int(layer_idx),
        d_model=d_model,
        mu_off=mu_off.detach().clone(),
        inv_cov=inv_cov.detach().clone(),
        inv_cov_sqrt=inv_cov_sqrt.detach().clone(),
        x_cal=x_cal.detach().clone(),
        h_cal_raw=h_cal_raw.detach().clone(),
        off_sae_mean=off_mean,
        off_sae_std=off_std,
        off_sae_fire_rate=off_fr,
        shrinkage=float(shrinkage),
        white_low_rank=low_rank,
    )


# ---------------------------------------------------------------------------
# 2. Target-Window Exponential Token-Decay Gate (Theorem 2 Part 3)
# ---------------------------------------------------------------------------


class TokenDecayGate(nn.Module):
    """Exact target-window temporal gating schedule ``alpha(s)`` (Theorem 2 Part 3).

    For generation token offset ``s = max(0, t - t_prompt)``:
      - ``mode="constant"``: ``alpha(s) = 1.0`` for all ``s >= 0``.
      - ``mode="exponential"``: ``alpha(s) = 1.0`` for ``s <= s0`` (bitwise exact!),
        ``alpha(s) = exp(-decay_lambda * (s - s0))`` for ``s > s0``.
      - ``mode="hard_cutoff"``: ``alpha(s) = 1.0`` for ``s <= s0``, ``0.0`` for ``s > s0``.

    Default ``s0 = 3, decay_lambda = 0.5`` preserves all 4 supervised target-window
    prediction tokens (``s in {0, 1, 2, 3}``) with exact ``0.00e+00`` logit difference
    while exponentially suppressing post-target autoregressive rollout drift.
    """

    def __init__(
        self,
        *,
        mode: DecayMode = "exponential",
        s0: int = 3,
        decay_lambda: float = 0.5,
        min_alpha_cutoff: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in ("constant", "exponential", "hard_cutoff"):
            raise ValueError(f"Unsupported decay mode {mode!r}.")
        if int(s0) < 0:
            raise ValueError(f"s0 must be >= 0, got {s0}.")
        if float(decay_lambda) < 0.0:
            raise ValueError(f"decay_lambda must be >= 0, got {decay_lambda}.")
        self.mode: DecayMode = mode
        self.s0 = int(s0)
        self.decay_lambda = float(decay_lambda)
        self.min_alpha_cutoff = float(min_alpha_cutoff)

    def scale_scalar(self, step_offset: int) -> float:
        """Return exact scalar gain ``alpha(s)`` for integer generation offset ``s >= 0``."""
        s = max(0, int(step_offset))
        if self.mode == "constant" or s <= self.s0:
            return 1.0
        if self.mode == "hard_cutoff":
            return 0.0
        val = float(math.exp(-self.decay_lambda * float(s - self.s0)))
        if self.min_alpha_cutoff > 0.0 and val < self.min_alpha_cutoff:
            return 0.0
        return val

    def scale_for_offsets(self, offsets: torch.Tensor) -> torch.Tensor:
        """Compute exact float32 tensor ``alpha(s)`` matching ``offsets`` shape."""
        off = offsets.to(dtype=torch.float32)
        if self.mode == "constant":
            return torch.ones_like(off)
        excess = F.relu(off - float(self.s0))
        if self.mode == "hard_cutoff":
            return torch.where(off <= float(self.s0), torch.ones_like(off), torch.zeros_like(off))
        # Exact bitwise 1.0 wherever offset <= s0
        alpha = torch.where(
            off <= float(self.s0),
            torch.ones_like(off),
            torch.exp(-self.decay_lambda * excess),
        )
        if self.min_alpha_cutoff > 0.0:
            alpha = torch.where(alpha < self.min_alpha_cutoff, torch.zeros_like(alpha), alpha)
        return alpha

    def compute_sequence_scales(
        self,
        seq_len: int,
        prompt_last_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ``(B, S, 1)`` temporal gains given each row's last prompt index ``t_prompt``.

        Every token at position ``t <= t_prompt + s0`` gets exact ``1.0``, and tokens
        at ``t > t_prompt + s0`` decay with offset ``s = t - t_prompt``.
        """
        dev = prompt_last_positions.device
        pos = torch.arange(int(seq_len), device=dev, dtype=torch.float32).unsqueeze(0)  # (1, S)
        t_prompt = prompt_last_positions.to(dtype=torch.float32).unsqueeze(1)  # (B, 1)
        offsets = (pos - t_prompt).clamp_min(0.0)  # (B, S)
        return self.scale_for_offsets(offsets).unsqueeze(-1)  # (B, S, 1)

    def apply(
        self,
        delta_h: torch.Tensor,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
    ) -> torch.Tensor:
        """Scale ``delta_h`` by ``alpha(s)``; guarantees bitwise identity when ``alpha == 1.0``."""
        if self.mode == "constant":
            return delta_h
        if step_offset is not None:
            sc = self.scale_scalar(step_offset)
            if sc == 1.0:
                return delta_h
            if sc == 0.0:
                return torch.zeros_like(delta_h)
            return delta_h * sc
        if token_offsets is not None:
            alpha = self.scale_for_offsets(token_offsets).to(device=delta_h.device, dtype=delta_h.dtype)
            if alpha.ndim == delta_h.ndim - 1:
                alpha = alpha.unsqueeze(-1)
            return delta_h * alpha
        if prompt_last_positions is not None:
            if delta_h.ndim != 3:
                raise ValueError(f"Expected 3D delta_h [B, S, d], got {tuple(delta_h.shape)}.")
            alpha = self.compute_sequence_scales(int(delta_h.shape[1]), prompt_last_positions).to(
                device=delta_h.device, dtype=delta_h.dtype
            )
            return delta_h * alpha
        return delta_h


class AutoregressiveDecayContext:
    """Tracks KV-cached autoregressive decode offset ``s`` cleanly across prefill & decode.

    Protocol during ``model.generate(..., use_cache=True)``:
      - Call ``reset(prompt_len)`` before generation.
      - On the prefill call (``cur_seq_len == prompt_len``), every prompt token gets
        ``s = 0`` (so ``alpha(0) = 1.0``, predicting target token 1 identically!).
      - On the ``k``-th single-token KV decode call (``cur_seq_len == 1``, ``k = 1, 2, ...``),
        offset is ``s = k`` (so ``k = 1, 2, 3`` predict target tokens 2, 3, 4 at ``alpha = 1.0``
        when ``s0 = 3``, and ``k >= 4`` decay as ``exp(-lambda * (k - s0))``!).
      - For non-cached full-sequence decoding (``cur_seq_len > prompt_len``), constructs
        per-position offsets ``[0, ..., 0, 1, 2, ..., cur_seq_len - prompt_len]`` matching
        KV-cached decoding bit-for-bit!
    """

    def __init__(self, decay_gate: TokenDecayGate | None = None) -> None:
        self.decay_gate = decay_gate
        self.prompt_len: int = 0
        self._decode_step: int = 0
        self._prefill_seen: bool = False

    def reset(self, prompt_len: int) -> None:
        self.prompt_len = int(prompt_len)
        self._decode_step = 0
        self._prefill_seen = False

    def advance_for_seq_len(self, cur_seq_len: int) -> int:
        """Advance decode counter cleanly once per token pass regardless of dormancy or ``prompt_len == 1``."""
        cur_s = int(cur_seq_len)
        is_prefill = (not self._prefill_seen) and (cur_s == self.prompt_len)
        if is_prefill:
            self._prefill_seen = True
            self._decode_step = 0
            return 0
        if cur_s == 1:
            self._prefill_seen = True
            self._decode_step += 1
            return self._decode_step
        self._prefill_seen = True
        return max(0, cur_s - self.prompt_len)

    def step_and_scale(self, delta_h: torch.Tensor, *, advance: bool = True) -> torch.Tensor:
        """Apply synchronized temporal decay to ``delta_h`` ``(B, cur_s, d)``."""
        cur_s = int(delta_h.shape[1])
        if self.decay_gate is None or self.decay_gate.mode == "constant":
            if advance:
                self.advance_for_seq_len(cur_s)
            return delta_h
        if advance:
            step_s = self.advance_for_seq_len(cur_s)
        else:
            if self._prefill_seen and self._decode_step == 0 and cur_s == self.prompt_len:
                step_s = 0
            elif cur_s == 1:
                step_s = max(1, self._decode_step)
            elif cur_s > self.prompt_len:
                step_s = cur_s - self.prompt_len
            else:
                step_s = 0

        if step_s == 0:
            return delta_h
        if cur_s == 1:
            return self.decay_gate.apply(delta_h, step_offset=step_s)
        if cur_s > self.prompt_len:
            b_size = int(delta_h.shape[0])
            t_last = torch.full((b_size,), self.prompt_len - 1, dtype=torch.long, device=delta_h.device)
            return self.decay_gate.apply(delta_h, prompt_last_positions=t_last)
        return delta_h


# ---------------------------------------------------------------------------
# 3. Unified Routing Output & Shared Base Class
# ---------------------------------------------------------------------------


@dataclass
class RoutingOutput:
    """Unified output returned by every Theorem 3 trigger/key router."""

    gate_weights: torch.Tensor  # (..., N) float32 in [0, 1], bitwise 0.0 when dormant
    active_mask: torch.Tensor  # (...,) bool
    best_task_idx: torch.Tensor  # (...,) int64 (-1 when dormant)
    best_task_gate: torch.Tensor  # (..., 1) float32 (bitwise 0.0 when dormant)
    raw_scores: torch.Tensor  # (..., N) float32
    excess_z: torch.Tensor  # (..., N) float32


def _union_bound_z_bump(num_tasks: int, alpha_fp: float) -> float:
    """Theorem 3 Eq. (3.2) logarithmic union-bound z-threshold ``sqrt(2 * ln(N / alpha))``."""
    n = max(1, int(num_tasks))
    a = max(1e-9, min(0.999999, float(alpha_fp)))
    return float(math.sqrt(2.0 * math.log(float(n) / a)))


# Keys of the ``routing`` block that change how keys are fitted or applied; an absent key is the registered rule.
ROUTING_RULE_DEFAULTS: dict[str, Any] = {
    "grace_loose_rule": "registered",  # "off_topic": the loose threshold depends on off-topic tokens alone
    "key_scale_floor": "registered",  # "off_std": divide by at least the off-topic deviation of the key's score
    "off_hi_quantile": None,  # e.g. 0.995: this quantile of the off-topic scores in place of their maximum
    "union_bound_on_anchors": False,  # the union bound also raises the thresholds of the T0 anchors
    "grace_gate_center": False,  # GraceCosineBallGate removes the off-topic mean, as GRACEAdapter does
}


def apply_routing_rules(gate: Any, rcfg: Mapping[str, Any]) -> Any:
    """Set the optional rules of the ``routing`` block on a gate (or ``GRACEAdapter``) before its first key."""
    for name, default in ROUTING_RULE_DEFAULTS.items():
        setattr(gate, name, rcfg.get(name, default))
    if gate.grace_loose_rule not in ("registered", "off_topic"):
        raise ValueError(f"routing.grace_loose_rule must be 'registered' or 'off_topic', got {gate.grace_loose_rule!r}.")
    if gate.key_scale_floor not in ("registered", "off_std"):
        raise ValueError(f"routing.key_scale_floor must be 'registered' or 'off_std', got {gate.key_scale_floor!r}.")
    if gate.off_hi_quantile is not None and not 0.0 < float(gate.off_hi_quantile) <= 1.0:
        raise ValueError(f"routing.off_hi_quantile must lie in (0, 1], got {gate.off_hi_quantile!r}.")
    return gate


class BaseTriggerGate(nn.Module):
    """Abstract base class for Paper 4 dormant trigger routers."""

    router_family: str = "base"

    grace_loose_rule: str = ROUTING_RULE_DEFAULTS["grace_loose_rule"]
    key_scale_floor: str = ROUTING_RULE_DEFAULTS["key_scale_floor"]
    off_hi_quantile: float | None = ROUTING_RULE_DEFAULTS["off_hi_quantile"]
    union_bound_on_anchors: bool = ROUTING_RULE_DEFAULTS["union_bound_on_anchors"]
    grace_gate_center: bool = ROUTING_RULE_DEFAULTS["grace_gate_center"]

    def _register_whitening(self, bg: LayerBackgroundStats) -> None:
        self._white_a: float | None = None
        if bg.white_low_rank is not None:
            a, v, delta = bg.white_low_rank
            self._white_a = a
            self.register_buffer("white_v", v.detach().clone())
            self.register_buffer("white_delta", delta.detach().clone())

    def _apply_whitening(self, xn: torch.Tensor) -> torch.Tensor:
        dev = xn.device
        if self._white_a is None:
            return torch.matmul(xn, self.inv_cov_sqrt.to(dev).T)
        return _low_rank_whiten(xn, self._white_a, self.white_v.to(dev), self.white_delta.to(dev))

    def _off_high(self, s_cal: torch.Tensor) -> float:
        q = self.off_hi_quantile
        return float(s_cal.max().item()) if q is None else float(torch.quantile(s_cal, float(q)).item())

    def _key_scale(self, pos_med: float, tau: float, off_std: float) -> float:
        floor = off_std if self.key_scale_floor == "off_std" else 1e-3
        return max(floor, pos_med - tau)

    def _anchor_taus(self, device: torch.device) -> torch.Tensor:
        """Thresholds of the T0 anchors, raised by the union bound only where ``union_bound_on_anchors`` asks."""
        base = self.t0_taus.to(device)
        if not (self.union_bound_on_anchors and self.use_union_bound and self.num_tasks > 0):
            return base
        z_b = _union_bound_z_bump(self.num_tasks, self.alpha_fp)
        ub = [m + sd * z_b for m, sd in self._anchor_off]
        return torch.maximum(base, torch.tensor(ub, dtype=torch.float32, device=device))

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self._anchor_off: list[tuple[float, float]] = []  # off-topic mean and deviation of each anchor's score
        self.d_model = int(d_model)

    @property
    def num_tasks(self) -> int:
        raise NotImplementedError

    def route(
        self,
        h_at_hook: torch.Tensor,
        *,
        top1_only: bool = True,
    ) -> RoutingOutput:
        raise NotImplementedError

    def forward(
        self,
        h_at_hook: torch.Tensor,
        *,
        top1_only: bool = True,
    ) -> RoutingOutput:
        return self.route(h_at_hook, top1_only=top1_only)

    def num_key_parameters(self) -> int:
        return sum(int(b.numel()) for b in self.buffers() if b.is_floating_point())


# ---------------------------------------------------------------------------
# 4. Router Family 1: GraceCosineBallGate (Hard Epsilon-Ball Raw Residual Key)
# ---------------------------------------------------------------------------


class GraceCosineBallGate(BaseTriggerGate):
    """Hard cosine/Euclidean epsilon-ball trigger gate (``GRACE``, Hartvigsen et al., 2023).

    Operates strictly on normalized raw residual activations ``phi_res(h) = h / ||h||_2``.
    Supports BOTH ``tight`` and ``loose`` thresholds stored simultaneously so Suite C2 can audit
    both extremes of Theorem 3 on identical learned values without retraining! They are set as in
    ``GRACEAdapter``, except that conflicting keys do not shrink each other's radius.
    """

    router_family: str = "grace_cosine_ball"

    def __init__(
        self,
        d_model: int,
        *,
        threshold_mode: GraceThresholdMode = "tight",
        tight_train_quantile: float = 0.15,
        loose_off_std_margin: float = 0.60,
        use_union_bound: bool = False,
        alpha_fp: float = 0.01,
    ) -> None:
        super().__init__(d_model)
        if threshold_mode not in ("tight", "loose"):
            raise ValueError(f"threshold_mode must be 'tight' or 'loose', got {threshold_mode!r}.")
        self.threshold_mode: GraceThresholdMode = threshold_mode
        self.tight_train_quantile = float(tight_train_quantile)
        self.loose_off_std_margin = float(loose_off_std_margin)
        self.use_union_bound = bool(use_union_bound)
        self.alpha_fp = float(alpha_fp)

        self.register_buffer("task_keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("taus_tight", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("taus_loose", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("off_means", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("off_stds", torch.zeros((0,), dtype=torch.float32))

    @property
    def num_tasks(self) -> int:
        return int(self.task_keys.shape[0])

    def set_threshold_mode(self, mode: GraceThresholdMode) -> None:
        if mode not in ("tight", "loose"):
            raise ValueError(f"threshold_mode must be 'tight' or 'loose', got {mode!r}.")
        self.threshold_mode = mode

    @torch.no_grad()
    def register_task(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        explicit_eps_tight: float | None = None,
        explicit_eps_loose: float | None = None,
    ) -> dict[str, float]:
        """Fit a raw unit-residual centroid key and tight/loose epsilon-ball radii."""
        x_pos = unit_norm_h(h_pos.reshape(-1, self.d_model)).cpu()
        x_cal = bg.x_cal.cpu().float()
        if self.grace_gate_center:
            self._center = bg.mu_off.detach().cpu().float()
            x_pos, x_cal = self._key_space(x_pos), self._key_space(x_cal)
        key = F.normalize(x_pos.mean(dim=0), p=2, dim=0, eps=1e-12)
        s_pos = x_pos @ key
        s_cal = x_cal @ key

        off_mean = float(s_cal.mean().item())
        off_std = max(1e-5, float(s_cal.std(unbiased=False).item()))
        off_max = float(s_cal.max().item())
        off_q99 = float(torch.quantile(s_cal, 0.99).item())
        off_q95 = float(torch.quantile(s_cal, 0.95).item())
        pos_med = float(s_pos.median().item())
        q_pos = float(torch.quantile(s_pos, self.tight_train_quantile).item())
        tau_max_valid = 1.0 - 1e-5

        if explicit_eps_loose is not None:
            tau_loose = min(tau_max_valid, float(1.0 - 0.5 * (float(explicit_eps_loose) ** 2)))
        else:
            raw_loose = float(off_max + self.loose_off_std_margin * off_std)
            if self.grace_loose_rule == "off_topic" or raw_loose <= q_pos:
                tau_loose = raw_loose
            elif off_max < q_pos:
                tau_loose = 0.5 * (off_max + q_pos)
            elif off_q99 < q_pos:
                tau_loose = 0.5 * (off_q99 + q_pos)
            else:
                tau_loose = min(max(off_q95, q_pos), pos_med - 1e-4)
            tau_loose = min(tau_loose, tau_max_valid)

        if explicit_eps_tight is not None:
            tau_tight = min(tau_max_valid, float(1.0 - 0.5 * (float(explicit_eps_tight) ** 2)))
        else:
            tau_tight = min(tau_max_valid, max(tau_loose, q_pos))

        dev = self.task_keys.device
        self.task_keys = torch.cat([self.task_keys, key.view(1, -1).to(dev)], dim=0)
        self.taus_tight = torch.cat([self.taus_tight, torch.tensor([tau_tight], dtype=torch.float32, device=dev)], dim=0)
        self.taus_loose = torch.cat([self.taus_loose, torch.tensor([tau_loose], dtype=torch.float32, device=dev)], dim=0)
        self.off_means = torch.cat([self.off_means, torch.tensor([off_mean], dtype=torch.float32, device=dev)], dim=0)
        self.off_stds = torch.cat([self.off_stds, torch.tensor([off_std], dtype=torch.float32, device=dev)], dim=0)

        eps_tight = float(math.sqrt(max(0.0, 2.0 * (1.0 - tau_tight))))
        eps_loose = float(math.sqrt(max(0.0, 2.0 * (1.0 - tau_loose))))
        return {
            "tau_tight": tau_tight,
            "tau_loose": tau_loose,
            "eps_tight": eps_tight,
            "eps_loose": eps_loose,
            "pos_med": pos_med,
            "pos_mean_cos": float(s_pos.mean().item()),
            "off_max_cos": off_max,
        }

    def _key_space(self, x_unit: torch.Tensor) -> torch.Tensor:
        """Unit residuals without the off-topic mean, renormalized (``grace_gate_center``)."""
        return F.normalize(x_unit - self._center.to(x_unit.device), p=2, dim=-1, eps=1e-12)

    def _active_taus(self, device: torch.device) -> torch.Tensor:
        base = (self.taus_tight if self.threshold_mode == "tight" else self.taus_loose).to(device)
        if self.use_union_bound and self.num_tasks > 0:
            z_b = _union_bound_z_bump(self.num_tasks, self.alpha_fp)
            ub = self.off_means.to(device) + self.off_stds.to(device) * z_b
            return torch.maximum(base, ub).clamp(max=1.0 - 1e-5)
        return base.clamp(max=1.0 - 1e-5)

    @torch.no_grad()
    def route(
        self,
        h_at_hook: torch.Tensor,
        *,
        top1_only: bool = True,
    ) -> RoutingOutput:
        dev = h_at_hook.device
        lead = h_at_hook.shape[:-1]
        n = self.num_tasks
        if n == 0:
            return RoutingOutput(
                gate_weights=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                active_mask=torch.zeros(lead, dtype=torch.bool, device=dev),
                best_task_idx=torch.full(lead, -1, dtype=torch.long, device=dev),
                best_task_gate=torch.zeros((*lead, 1), dtype=torch.float32, device=dev),
                raw_scores=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                excess_z=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
            )

        xh = unit_norm_h(h_at_hook)
        if self.grace_gate_center:
            xh = self._key_space(xh)
        scores = torch.matmul(xh, self.task_keys.to(dev).T)  # (..., N)
        taus = self._active_taus(dev)
        excess = scores - taus  # (..., N)
        in_ball = scores >= taus
        active = in_ball.any(dim=-1)
        # Faithful GRACE routing: among active balls (scores >= taus), pick NEAREST key argmax(scores)!
        masked_scores = torch.where(in_ball, scores, torch.full_like(scores, -float("inf")))
        best_idx = masked_scores.argmax(dim=-1)

        if top1_only:
            one_hot = F.one_hot(best_idx, num_classes=n).to(dtype=torch.float32)
            gates = torch.where(active.unsqueeze(-1), one_hot, torch.zeros_like(one_hot))
            best_gate = torch.where(
                active,
                torch.ones(lead, dtype=torch.float32, device=dev),
                torch.zeros(lead, dtype=torch.float32, device=dev),
            ).unsqueeze(-1)
        else:
            gates = in_ball.float()
            best_gate = gates.max(dim=-1, keepdim=True).values

        final_idx = torch.where(active, best_idx, torch.full_like(best_idx, -1))
        return RoutingOutput(
            gate_weights=gates,
            active_mask=active,
            best_task_idx=final_idx,
            best_task_gate=best_gate,
            raw_scores=scores,
            excess_z=excess,
        )

    def num_key_parameters(self) -> int:
        return int(self.task_keys.numel() + self.taus_tight.numel())


# ---------------------------------------------------------------------------
# 5. Router Family 2: ShrinkageLDAGate (Whitened Residual Key + T0 Anchors)
# ---------------------------------------------------------------------------


class ShrinkageLDAGate(BaseTriggerGate):
    """Dormant Shrinkage-LDA residual trigger gate with competitive ``T0`` anchors.

    Supports both ``metric="whitened_cosine"`` (exact Theorem 3 ``phi_LDA(h)``) and
    ``metric="fisher_dot"`` (exact Seed-42 diagnostic ``(x_hat - mu_off) @ inv_cov @ diff``).
    """

    router_family: str = "shrinkage_lda"

    def __init__(
        self,
        bg: LayerBackgroundStats,
        *,
        metric: Literal["whitened_cosine", "fisher_dot"] = "whitened_cosine",
        std_margin: float = 0.60,
        pos_blend: float = 0.25,
        beta_soft: float = 2.0,
        t0_anchor_gamma: float = 0.85,
        use_union_bound: bool = False,
        alpha_fp: float = 0.01,
    ) -> None:
        super().__init__(bg.d_model)
        if metric not in ("whitened_cosine", "fisher_dot"):
            raise ValueError(f"Unsupported metric {metric!r}.")
        self.metric = metric
        self.std_margin = float(std_margin)
        self.pos_blend = float(pos_blend)
        self.beta_soft = float(beta_soft)
        self.t0_anchor_gamma = float(t0_anchor_gamma)
        self.use_union_bound = bool(use_union_bound)
        self.alpha_fp = float(alpha_fp)

        self.register_buffer("mu_off", bg.mu_off.detach().clone())
        self.register_buffer("inv_cov_sqrt", bg.inv_cov_sqrt.detach().clone())
        self._register_whitening(bg)

        self.register_buffer("task_keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("task_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_scales", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_off_means", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_off_stds", torch.zeros((0,), dtype=torch.float32))

        self.register_buffer("t0_keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("t0_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("t0_scales", torch.zeros((0,), dtype=torch.float32))

    @property
    def num_tasks(self) -> int:
        return int(self.task_keys.shape[0])

    @torch.no_grad()
    def _feature_map(self, h: torch.Tensor) -> torch.Tensor:
        dev = h.device
        xn = unit_norm_h(h) - self.mu_off.to(dev)
        if self.metric == "whitened_cosine":
            w = self._apply_whitening(xn)
            return w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + 1e-8)
        return xn

    @torch.no_grad()
    def _fit_single_key(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> tuple[torch.Tensor, float, float, float, float, float]:
        sm = self.std_margin if std_margin is None else float(std_margin)
        pb = self.pos_blend if pos_blend is None else float(pos_blend)

        x_pos_raw = h_pos.detach().cpu().float().reshape(-1, self.d_model)
        if self.metric == "whitened_cosine":
            phi_pos = bg.whiten_unit(x_pos_raw)
            phi_cal = bg.whiten_unit(bg.h_cal_raw.cpu().float())
            key = F.normalize(phi_pos.mean(dim=0), p=2, dim=0, eps=1e-12)
            s_pos = phi_pos @ key
            s_cal = phi_cal @ key
        else:
            x_pos = unit_norm_h(x_pos_raw)
            diff = x_pos.mean(dim=0) - bg.mu_off.cpu()
            key = F.normalize(bg.inv_cov.cpu() @ diff, p=2, dim=0, eps=1e-12)
            s_pos = (x_pos - bg.mu_off.cpu()) @ key
            s_cal = (bg.x_cal.cpu() - bg.mu_off.cpu()) @ key

        off_mean = float(s_cal.mean().item())
        off_std = max(1e-5, float(s_cal.std(unbiased=False).item()))
        off_hi = self._off_high(s_cal) + sm * off_std
        pos_q10 = float(torch.quantile(s_pos, 0.10).item())
        pos_med = float(s_pos.median().item())
        tau = max(off_hi, (1.0 - pb) * off_hi + pb * pos_q10)
        scale = self._key_scale(pos_med, tau, off_std)
        return key, float(tau), float(scale), pos_med, off_mean, off_std

    @torch.no_grad()
    def register_t0_anchor(
        self,
        h_t0: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, float]:
        key, tau, scale, pos_med, off_m, off_s = self._fit_single_key(
            h_t0, bg, std_margin=std_margin, pos_blend=pos_blend
        )
        self._anchor_off.append((off_m, off_s))
        dev = self.t0_keys.device
        self.t0_keys = torch.cat([self.t0_keys, key.view(1, -1).to(dev)], dim=0)
        self.t0_taus = torch.cat([self.t0_taus, torch.tensor([tau], dtype=torch.float32, device=dev)], dim=0)
        self.t0_scales = torch.cat([self.t0_scales, torch.tensor([scale], dtype=torch.float32, device=dev)], dim=0)
        return {"tau": tau, "scale": scale, "pos_med": pos_med, "off_mean": off_m, "off_std": off_s}

    @torch.no_grad()
    def register_task(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, float]:
        key, tau, scale, pos_med, off_m, off_s = self._fit_single_key(
            h_pos, bg, std_margin=std_margin, pos_blend=pos_blend
        )
        dev = self.task_keys.device
        self.task_keys = torch.cat([self.task_keys, key.view(1, -1).to(dev)], dim=0)
        self.task_taus = torch.cat([self.task_taus, torch.tensor([tau], dtype=torch.float32, device=dev)], dim=0)
        self.task_scales = torch.cat([self.task_scales, torch.tensor([scale], dtype=torch.float32, device=dev)], dim=0)
        self.task_off_means = torch.cat(
            [self.task_off_means, torch.tensor([off_m], dtype=torch.float32, device=dev)], dim=0
        )
        self.task_off_stds = torch.cat(
            [self.task_off_stds, torch.tensor([off_s], dtype=torch.float32, device=dev)], dim=0
        )
        return {"tau": tau, "scale": scale, "pos_med": pos_med, "off_mean": off_m, "off_std": off_s}

    def _effective_taus(self, device: torch.device) -> torch.Tensor:
        base = self.task_taus.to(device)
        if self.use_union_bound and self.num_tasks > 0:
            z_b = _union_bound_z_bump(self.num_tasks, self.alpha_fp)
            ub = self.task_off_means.to(device) + self.task_off_stds.to(device) * z_b
            return torch.maximum(base, ub)
        return base

    @torch.no_grad()
    def route(
        self,
        h_at_hook: torch.Tensor,
        *,
        top1_only: bool = True,
    ) -> RoutingOutput:
        dev = h_at_hook.device
        lead = h_at_hook.shape[:-1]
        n = self.num_tasks
        if n == 0:
            return RoutingOutput(
                gate_weights=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                active_mask=torch.zeros(lead, dtype=torch.bool, device=dev),
                best_task_idx=torch.full(lead, -1, dtype=torch.long, device=dev),
                best_task_gate=torch.zeros((*lead, 1), dtype=torch.float32, device=dev),
                raw_scores=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                excess_z=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
            )

        phi = self._feature_map(h_at_hook)  # (..., d)
        scores = torch.matmul(phi, self.task_keys.to(dev).T)  # (..., N)
        taus = self._effective_taus(dev)
        scales = self.task_scales.to(dev)
        z_tasks = (scores - taus) / scales

        best_z, best_idx = z_tasks.max(dim=-1)
        if int(self.t0_keys.shape[0]) > 0 and self.t0_anchor_gamma > 0.0:
            s_t0 = torch.matmul(phi, self.t0_keys.to(dev).T)
            z_t0 = (s_t0 - self._anchor_taus(dev)) / self.t0_scales.to(dev)
            best_t0 = z_t0.max(dim=-1).values
            active = (best_z > 0.0) & (best_z > self.t0_anchor_gamma * best_t0)
        else:
            active = best_z > 0.0

        soft_all = torch.tanh(F.relu(z_tasks) * self.beta_soft)
        if top1_only:
            best_gate_raw = torch.tanh(F.relu(best_z) * self.beta_soft)
            best_gate = torch.where(active, best_gate_raw, torch.zeros_like(best_gate_raw)).unsqueeze(-1)
            one_hot = F.one_hot(best_idx, num_classes=n).to(dtype=torch.float32)
            gates = one_hot * best_gate
        else:
            gates = torch.where(active.unsqueeze(-1), soft_all, torch.zeros_like(soft_all))
            best_gate = gates.max(dim=-1, keepdim=True).values

        final_idx = torch.where(active, best_idx, torch.full_like(best_idx, -1))
        return RoutingOutput(
            gate_weights=gates,
            active_mask=active,
            best_task_idx=final_idx,
            best_task_gate=best_gate,
            raw_scores=scores,
            excess_z=z_tasks,
        )

    def num_key_parameters(self) -> int:
        return int(self.task_keys.numel() + self.task_taus.numel() + self.task_scales.numel())


# ---------------------------------------------------------------------------
# 6. Router Family 3: SoftSAEDifferentialGate (Pure SAE Differential Key)
# ---------------------------------------------------------------------------


def _select_task_sae_key_atoms(
    a_pos: torch.Tensor,
    bg: LayerBackgroundStats,
    *,
    key_atoms: int = 64,
    lambda_bg: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Select top-``key_atoms`` differential SAE features & unit differential centroid."""
    d_sae = int(a_pos.shape[-1])
    k = min(int(key_atoms), d_sae)
    pos_mean = a_pos.mean(dim=0)
    if bg.off_sae_mean is not None and bg.off_sae_std is not None and bg.off_sae_fire_rate is not None:
        diff = (pos_mean - bg.off_sae_mean.cpu()) / (bg.off_sae_std.cpu() + 1.0) - float(
            lambda_bg
        ) * bg.off_sae_fire_rate.cpu()
    else:
        diff = pos_mean
    top_vals, top_idx = torch.topk(diff, k=k)
    # Positive differential weighting over recruited key atoms
    w_diff = F.relu(top_vals).clamp_min(0.1)
    weighted_pos = a_pos.index_select(-1, top_idx) * w_diff.unsqueeze(0)
    norms_pos = torch.linalg.vector_norm(weighted_pos, dim=-1, keepdim=True)
    # Median norm acts as soft damping floor so zero-firing off-topic tokens map to ~0
    c0 = max(1e-3, 0.25 * float(norms_pos.median().item()))
    phi_pos = weighted_pos / (norms_pos + c0)
    mu_key = F.normalize(phi_pos.mean(dim=0), p=2, dim=0, eps=1e-12)
    return top_idx.detach().clone(), w_diff.detach().clone(), mu_key.detach().clone(), float(c0)


class SoftSAEDifferentialGate(BaseTriggerGate):
    """Pure SAE differential concept trigger gate (Theorem 3 ``SAE-soft`` family).

    Encodes only the deduplicated union of registered differential key atoms via
    ``PureTorchSAE.encode_concepts(...)`` for sub-millisecond CPU inference while
    preserving exact continual invariance (adding task ``j`` never shifts task ``i``'s
    score or threshold!).
    """

    router_family: str = "soft_sae_differential"

    def __init__(
        self,
        sae: PureTorchSAE,
        *,
        key_atoms_per_task: int = 64,
        lambda_bg: float = 2.0,
        std_margin: float = 0.60,
        pos_blend: float = 0.25,
        beta_soft: float = 2.0,
        t0_anchor_gamma: float = 0.0,
        use_union_bound: bool = False,
        alpha_fp: float = 0.01,
    ) -> None:
        super().__init__(sae.d_model)
        # Keep non-parameter reference to frozen SAE encoder
        self._sae_ref: list[PureTorchSAE] = [sae]
        self.key_atoms_per_task = min(int(key_atoms_per_task), int(sae.d_sae))
        self.lambda_bg = float(lambda_bg)
        self.std_margin = float(std_margin)
        self.pos_blend = float(pos_blend)
        self.beta_soft = float(beta_soft)
        self.t0_anchor_gamma = float(t0_anchor_gamma)
        self.use_union_bound = bool(use_union_bound)
        self.alpha_fp = float(alpha_fp)

        k = self.key_atoms_per_task
        self.register_buffer("task_atom_idx", torch.zeros((0, k), dtype=torch.long))
        self.register_buffer("task_w_diff", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("task_mu_sae", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("task_c0", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_scales", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_off_means", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_off_stds", torch.zeros((0,), dtype=torch.float32))

        # Optional T0 anchors in SAE concept space
        self.register_buffer("t0_atom_idx", torch.zeros((0, k), dtype=torch.long))
        self.register_buffer("t0_w_diff", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("t0_mu_sae", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("t0_c0", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("t0_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("t0_scales", torch.zeros((0,), dtype=torch.float32))

        self._union_idx: torch.Tensor | None = None
        self._task_local_map: torch.Tensor | None = None
        self._t0_local_map: torch.Tensor | None = None

    @property
    def sae(self) -> PureTorchSAE:
        return self._sae_ref[0]

    @property
    def num_tasks(self) -> int:
        return int(self.task_atom_idx.shape[0])

    def _rebuild_union_cache(self) -> None:
        parts: list[torch.Tensor] = []
        if int(self.task_atom_idx.shape[0]) > 0:
            parts.append(self.task_atom_idx.reshape(-1).cpu())
        if int(self.t0_atom_idx.shape[0]) > 0:
            parts.append(self.t0_atom_idx.reshape(-1).cpu())
        if not parts:
            self._union_idx = None
            self._task_local_map = None
            self._t0_local_map = None
            return
        union = torch.unique(torch.cat(parts, dim=0), sorted=True)
        self._union_idx = union
        if int(self.task_atom_idx.shape[0]) > 0:
            self._task_local_map = torch.searchsorted(union, self.task_atom_idx.cpu())
        else:
            self._task_local_map = None
        if int(self.t0_atom_idx.shape[0]) > 0:
            self._t0_local_map = torch.searchsorted(union, self.t0_atom_idx.cpu())
        else:
            self._t0_local_map = None

    @torch.no_grad()
    def _score_bank(
        self,
        a_union: torch.Tensor,  # (N_tok, U)
        local_map: torch.Tensor,  # (M, k)
        w_diff: torch.Tensor,  # (M, k)
        mu_sae: torch.Tensor,  # (M, k)
        c0: torch.Tensor,  # (M,)
    ) -> torch.Tensor:
        dev = a_union.device
        m_cnt, k = local_map.shape
        gathered = a_union[:, local_map.to(dev).reshape(-1)].reshape(int(a_union.shape[0]), m_cnt, k)
        weighted = gathered * w_diff.to(dev).unsqueeze(0)  # (N_tok, M, k)
        norms = torch.linalg.vector_norm(weighted, dim=-1, keepdim=True)  # (N_tok, M, 1)
        phi = weighted / (norms + c0.to(dev).view(1, m_cnt, 1))
        return (phi * mu_sae.to(dev).unsqueeze(0)).sum(dim=-1)  # (N_tok, M)

    @torch.no_grad()
    def _fit_sae_key(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float, float, float, float, float]:
        sm = self.std_margin if std_margin is None else float(std_margin)
        pb = self.pos_blend if pos_blend is None else float(pos_blend)

        h_flat = h_pos.detach().cpu().float().reshape(-1, self.d_model)
        a_chunks = [
            self.sae.encode(h_flat[st : st + 256]).float().cpu() for st in range(0, int(h_flat.shape[0]), 256)
        ]
        a_pos = torch.cat(a_chunks, dim=0) if a_chunks else torch.zeros((0, self.sae.d_sae), dtype=torch.float32)
        top_idx, w_diff, mu_key, c0 = _select_task_sae_key_atoms(
            a_pos, bg, key_atoms=self.key_atoms_per_task, lambda_bg=self.lambda_bg
        )
        # Score pos and cal on exact recruited support
        w_pos = a_pos.index_select(-1, top_idx) * w_diff.unsqueeze(0)
        s_pos = (w_pos / (torch.linalg.vector_norm(w_pos, dim=-1, keepdim=True) + c0)) @ mu_key

        a_cal_sub = self.sae.encode_concepts(bg.h_cal_raw.cpu().float(), top_idx).float().cpu()
        w_cal = a_cal_sub * w_diff.unsqueeze(0)
        s_cal = (w_cal / (torch.linalg.vector_norm(w_cal, dim=-1, keepdim=True) + c0)) @ mu_key

        off_mean = float(s_cal.mean().item())
        off_std = max(1e-5, float(s_cal.std(unbiased=False).item()))
        off_hi = self._off_high(s_cal) + sm * off_std
        pos_q10 = float(torch.quantile(s_pos, 0.10).item())
        pos_med = float(s_pos.median().item())
        tau = max(off_hi, (1.0 - pb) * off_hi + pb * pos_q10)
        scale = self._key_scale(pos_med, tau, off_std)
        return top_idx, w_diff, mu_key, float(c0), float(tau), float(scale), pos_med, off_mean, off_std

    @torch.no_grad()
    def register_t0_anchor(
        self,
        h_t0: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, float]:
        top_idx, w_diff, mu_key, c0, tau, scale, pos_med, off_m, off_s = self._fit_sae_key(
            h_t0, bg, std_margin=std_margin, pos_blend=pos_blend
        )
        self._anchor_off.append((off_m, off_s))
        dev = self.t0_w_diff.device
        self.t0_atom_idx = torch.cat([self.t0_atom_idx, top_idx.view(1, -1).to(dev)], dim=0)
        self.t0_w_diff = torch.cat([self.t0_w_diff, w_diff.view(1, -1).to(dev)], dim=0)
        self.t0_mu_sae = torch.cat([self.t0_mu_sae, mu_key.view(1, -1).to(dev)], dim=0)
        self.t0_c0 = torch.cat([self.t0_c0, torch.tensor([c0], dtype=torch.float32, device=dev)], dim=0)
        self.t0_taus = torch.cat([self.t0_taus, torch.tensor([tau], dtype=torch.float32, device=dev)], dim=0)
        self.t0_scales = torch.cat([self.t0_scales, torch.tensor([scale], dtype=torch.float32, device=dev)], dim=0)
        self._rebuild_union_cache()
        return {"tau": tau, "scale": scale, "pos_med": pos_med, "c0": c0, "off_mean": off_m, "off_std": off_s}

    @torch.no_grad()
    def register_task(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, float]:
        top_idx, w_diff, mu_key, c0, tau, scale, pos_med, off_m, off_s = self._fit_sae_key(
            h_pos, bg, std_margin=std_margin, pos_blend=pos_blend
        )
        dev = self.task_w_diff.device
        self.task_atom_idx = torch.cat([self.task_atom_idx, top_idx.view(1, -1).to(dev)], dim=0)
        self.task_w_diff = torch.cat([self.task_w_diff, w_diff.view(1, -1).to(dev)], dim=0)
        self.task_mu_sae = torch.cat([self.task_mu_sae, mu_key.view(1, -1).to(dev)], dim=0)
        self.task_c0 = torch.cat([self.task_c0, torch.tensor([c0], dtype=torch.float32, device=dev)], dim=0)
        self.task_taus = torch.cat([self.task_taus, torch.tensor([tau], dtype=torch.float32, device=dev)], dim=0)
        self.task_scales = torch.cat([self.task_scales, torch.tensor([scale], dtype=torch.float32, device=dev)], dim=0)
        self.task_off_means = torch.cat(
            [self.task_off_means, torch.tensor([off_m], dtype=torch.float32, device=dev)], dim=0
        )
        self.task_off_stds = torch.cat(
            [self.task_off_stds, torch.tensor([off_s], dtype=torch.float32, device=dev)], dim=0
        )
        self._rebuild_union_cache()
        return {"tau": tau, "scale": scale, "pos_med": pos_med, "c0": c0, "off_mean": off_m, "off_std": off_s}

    def _effective_taus(self, device: torch.device) -> torch.Tensor:
        base = self.task_taus.to(device)
        if self.use_union_bound and self.num_tasks > 0:
            z_b = _union_bound_z_bump(self.num_tasks, self.alpha_fp)
            ub = self.task_off_means.to(device) + self.task_off_stds.to(device) * z_b
            return torch.maximum(base, ub)
        return base

    @torch.no_grad()
    def score_sae_components(self, h_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(task_sae_scores, t0_sae_scores_or_None)`` for flat ``(N_tok, d)``."""
        dev = h_flat.device
        if self._union_idx is None:
            self._rebuild_union_cache()
        assert self._union_idx is not None
        a_union = self.sae.encode_concepts(h_flat.float(), self._union_idx).float().to(dev)
        task_s = (
            self._score_bank(a_union, self._task_local_map, self.task_w_diff, self.task_mu_sae, self.task_c0)
            if self._task_local_map is not None
            else torch.zeros((int(h_flat.shape[0]), 0), dtype=torch.float32, device=dev)
        )
        t0_s = (
            self._score_bank(a_union, self._t0_local_map, self.t0_w_diff, self.t0_mu_sae, self.t0_c0)
            if self._t0_local_map is not None
            else None
        )
        return task_s, t0_s

    @torch.no_grad()
    def route(
        self,
        h_at_hook: torch.Tensor,
        *,
        top1_only: bool = True,
    ) -> RoutingOutput:
        dev = h_at_hook.device
        lead = h_at_hook.shape[:-1]
        n = self.num_tasks
        if n == 0:
            return RoutingOutput(
                gate_weights=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                active_mask=torch.zeros(lead, dtype=torch.bool, device=dev),
                best_task_idx=torch.full(lead, -1, dtype=torch.long, device=dev),
                best_task_gate=torch.zeros((*lead, 1), dtype=torch.float32, device=dev),
                raw_scores=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                excess_z=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
            )

        h_flat = h_at_hook.detach().reshape(-1, self.d_model)
        scores_flat, t0_flat = self.score_sae_components(h_flat)
        scores = scores_flat.reshape(*lead, n)
        taus = self._effective_taus(dev)
        scales = self.task_scales.to(dev)
        z_tasks = (scores - taus) / scales

        best_z, best_idx = z_tasks.max(dim=-1)
        if t0_flat is not None and self.t0_anchor_gamma > 0.0:
            z_t0 = (t0_flat.reshape(*lead, -1) - self._anchor_taus(dev)) / self.t0_scales.to(dev)
            best_t0 = z_t0.max(dim=-1).values
            active = (best_z > 0.0) & (best_z > self.t0_anchor_gamma * best_t0)
        else:
            active = best_z > 0.0

        soft_all = torch.tanh(F.relu(z_tasks) * self.beta_soft)
        if top1_only:
            best_gate_raw = torch.tanh(F.relu(best_z) * self.beta_soft)
            best_gate = torch.where(active, best_gate_raw, torch.zeros_like(best_gate_raw)).unsqueeze(-1)
            one_hot = F.one_hot(best_idx, num_classes=n).to(dtype=torch.float32)
            gates = one_hot * best_gate
        else:
            gates = torch.where(active.unsqueeze(-1), soft_all, torch.zeros_like(soft_all))
            best_gate = gates.max(dim=-1, keepdim=True).values

        final_idx = torch.where(active, best_idx, torch.full_like(best_idx, -1))
        return RoutingOutput(
            gate_weights=gates,
            active_mask=active,
            best_task_idx=final_idx,
            best_task_gate=best_gate,
            raw_scores=scores,
            excess_z=z_tasks,
        )

    def num_key_parameters(self) -> int:
        return int(
            self.task_w_diff.numel()
            + self.task_mu_sae.numel()
            + self.task_taus.numel()
            + self.task_scales.numel()
            + self.task_c0.numel()
        )


# ---------------------------------------------------------------------------
# 7. Router Family 4: HybridSAEKeyGate (the registered primary router)
# ---------------------------------------------------------------------------


class HybridSAEKeyGate(BaseTriggerGate):
    """Hybrid Shrinkage-LDA Residual + Differential SAE Concept Key with ``T0`` Anchors.

    The registered primary router. In the stored runs of Suite C2 the LDA key alone, on the same trained values, has
    the lower near-miss KL and the higher paraphrase recall on both models. Its feature map is
      ``phi_hyb(h) = [sqrt(1 - omega) * phi_LDA(h), sqrt(omega) * phi_SAE(h)]``
    whose exact inner product with the hybrid task prototype
      ``mu_i = [sqrt(1 - omega) * mu_i^{LDA}, sqrt(omega) * mu_i^{SAE}]``
    is:
      ``s_i(h) = (1 - omega) * <mu_i^{LDA}, phi_LDA(h)> + omega * <mu_i^{SAE}, phi_SAE,i(h)>``.

    Design:
      - Differential SAE component (``omega``), meant to carry over to paraphrases;
      - Shrinkage-LDA residual whitening (``1 - omega``) with competitive ``T0`` base-domain protection anchors, meant
        to tell conflicting pairs and near-misses apart;
      - Exact bitwise ``0.0`` dormant output outside the active trigger cone (``KL_off == 0.0``);
      - Optional logarithmic ``N``-task union-bound threshold scaling (Eq. 3.2).
    """

    router_family: str = "hybrid_sae_lda"

    def __init__(
        self,
        bg: LayerBackgroundStats,
        sae: PureTorchSAE,
        *,
        sae_weight: float = 0.35,
        key_atoms_per_task: int = 64,
        lambda_bg: float = 2.0,
        std_margin: float = 0.60,
        pos_blend: float = 0.25,
        beta_soft: float = 2.0,
        t0_anchor_gamma: float = 0.85,
        use_union_bound: bool = False,
        alpha_fp: float = 0.01,
    ) -> None:
        super().__init__(bg.d_model)
        if not (0.0 <= float(sae_weight) <= 1.0):
            raise ValueError(f"sae_weight omega must lie in [0, 1], got {sae_weight}.")
        self.sae_weight = float(sae_weight)
        self.key_atoms_per_task = min(int(key_atoms_per_task), int(sae.d_sae))
        self.lambda_bg = float(lambda_bg)
        self.std_margin = float(std_margin)
        self.pos_blend = float(pos_blend)
        self.beta_soft = float(beta_soft)
        self.t0_anchor_gamma = float(t0_anchor_gamma)
        self.use_union_bound = bool(use_union_bound)
        self.alpha_fp = float(alpha_fp)
        self._sae_ref: list[PureTorchSAE] = [sae]

        self.register_buffer("mu_off", bg.mu_off.detach().clone())
        self.register_buffer("inv_cov_sqrt", bg.inv_cov_sqrt.detach().clone())
        self._register_whitening(bg)

        k = self.key_atoms_per_task
        # Task hybrid prototypes
        self.register_buffer("task_lda_keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("task_atom_idx", torch.zeros((0, k), dtype=torch.long))
        self.register_buffer("task_w_diff", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("task_mu_sae", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("task_c0", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_scales", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_off_means", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("task_off_stds", torch.zeros((0,), dtype=torch.float32))

        # Competitive T0 base-domain protection anchors
        self.register_buffer("t0_lda_keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("t0_atom_idx", torch.zeros((0, k), dtype=torch.long))
        self.register_buffer("t0_w_diff", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("t0_mu_sae", torch.zeros((0, k), dtype=torch.float32))
        self.register_buffer("t0_c0", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("t0_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("t0_scales", torch.zeros((0,), dtype=torch.float32))

        self._union_idx: torch.Tensor | None = None
        self._task_local_map: torch.Tensor | None = None
        self._t0_local_map: torch.Tensor | None = None

    @property
    def sae(self) -> PureTorchSAE:
        return self._sae_ref[0]

    @property
    def num_tasks(self) -> int:
        return int(self.task_lda_keys.shape[0])

    def _rebuild_union_cache(self) -> None:
        parts: list[torch.Tensor] = []
        if int(self.task_atom_idx.shape[0]) > 0:
            parts.append(self.task_atom_idx.reshape(-1).cpu())
        if int(self.t0_atom_idx.shape[0]) > 0:
            parts.append(self.t0_atom_idx.reshape(-1).cpu())
        if not parts:
            self._union_idx = None
            self._task_local_map = None
            self._t0_local_map = None
            return
        union = torch.unique(torch.cat(parts, dim=0), sorted=True)
        self._union_idx = union
        self._task_local_map = (
            torch.searchsorted(union, self.task_atom_idx.cpu()) if int(self.task_atom_idx.shape[0]) > 0 else None
        )
        self._t0_local_map = (
            torch.searchsorted(union, self.t0_atom_idx.cpu()) if int(self.t0_atom_idx.shape[0]) > 0 else None
        )

    @torch.no_grad()
    def _whiten_unit(self, h: torch.Tensor) -> torch.Tensor:
        dev = h.device
        xn = unit_norm_h(h) - self.mu_off.to(dev)
        w = self._apply_whitening(xn)
        return w / (torch.linalg.vector_norm(w, dim=-1, keepdim=True) + 1e-8)

    @torch.no_grad()
    def _score_sae_bank(
        self,
        a_union: torch.Tensor,
        local_map: torch.Tensor,
        w_diff: torch.Tensor,
        mu_sae: torch.Tensor,
        c0: torch.Tensor,
    ) -> torch.Tensor:
        dev = a_union.device
        m_cnt, k = local_map.shape
        gathered = a_union[:, local_map.to(dev).reshape(-1)].reshape(int(a_union.shape[0]), m_cnt, k)
        weighted = gathered * w_diff.to(dev).unsqueeze(0)
        norms = torch.linalg.vector_norm(weighted, dim=-1, keepdim=True)
        phi = weighted / (norms + c0.to(dev).view(1, m_cnt, 1))
        return (phi * mu_sae.to(dev).unsqueeze(0)).sum(dim=-1)

    @torch.no_grad()
    def _fit_hybrid_key(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, Any]:
        sm = self.std_margin if std_margin is None else float(std_margin)
        pb = self.pos_blend if pos_blend is None else float(pos_blend)
        om = self.sae_weight

        h_pos_flat = h_pos.detach().cpu().float().reshape(-1, self.d_model)
        h_cal_flat = bg.h_cal_raw.cpu().float()

        # 1. Whitened Shrinkage-LDA residual key
        phi_pos_lda = bg.whiten_unit(h_pos_flat)
        phi_cal_lda = bg.whiten_unit(h_cal_flat)
        lda_key = F.normalize(phi_pos_lda.mean(dim=0), p=2, dim=0, eps=1e-12)
        s_pos_lda = phi_pos_lda @ lda_key
        s_cal_lda = phi_cal_lda @ lda_key

        # 2. Differential SAE concept key (chunked to avoid multi-GB spikes on 32k SAEs)
        a_chunks = [
            self.sae.encode(h_pos_flat[st : st + 256]).float().cpu() for st in range(0, int(h_pos_flat.shape[0]), 256)
        ]
        a_pos = torch.cat(a_chunks, dim=0) if a_chunks else torch.zeros((0, self.sae.d_sae), dtype=torch.float32)
        top_idx, w_diff, mu_sae, c0 = _select_task_sae_key_atoms(
            a_pos, bg, key_atoms=self.key_atoms_per_task, lambda_bg=self.lambda_bg
        )
        w_pos = a_pos.index_select(-1, top_idx) * w_diff.unsqueeze(0)
        s_pos_sae = (w_pos / (torch.linalg.vector_norm(w_pos, dim=-1, keepdim=True) + c0)) @ mu_sae

        a_cal_sub = self.sae.encode_concepts(h_cal_flat, top_idx).float().cpu()
        w_cal = a_cal_sub * w_diff.unsqueeze(0)
        s_cal_sae = (w_cal / (torch.linalg.vector_norm(w_cal, dim=-1, keepdim=True) + c0)) @ mu_sae

        # 3. Exact hybrid unit-sphere inner product (1 - omega) * s_lda + omega * s_sae
        s_pos = (1.0 - om) * s_pos_lda + om * s_pos_sae
        s_cal = (1.0 - om) * s_cal_lda + om * s_cal_sae

        off_mean = float(s_cal.mean().item())
        off_std = max(1e-5, float(s_cal.std(unbiased=False).item()))
        off_hi = self._off_high(s_cal) + sm * off_std
        pos_q10 = float(torch.quantile(s_pos, 0.10).item())
        pos_med = float(s_pos.median().item())
        tau = max(off_hi, (1.0 - pb) * off_hi + pb * pos_q10)
        scale = self._key_scale(pos_med, tau, off_std)
        return {
            "lda_key": lda_key,
            "top_idx": top_idx,
            "w_diff": w_diff,
            "mu_sae": mu_sae,
            "c0": float(c0),
            "tau": float(tau),
            "scale": float(scale),
            "off_mean": off_mean,
            "off_std": off_std,
            "pos_med": pos_med,
            "off_max": float(s_cal.max().item()),
        }

    @torch.no_grad()
    def register_t0_anchor(
        self,
        h_t0: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, float]:
        """Register a base-domain ``T0`` protection anchor (routes matching prompts to dormant!)."""
        info = self._fit_hybrid_key(h_t0, bg, std_margin=std_margin, pos_blend=pos_blend)
        self._anchor_off.append((info["off_mean"], info["off_std"]))
        dev = self.t0_lda_keys.device
        self.t0_lda_keys = torch.cat([self.t0_lda_keys, info["lda_key"].view(1, -1).to(dev)], dim=0)
        self.t0_atom_idx = torch.cat([self.t0_atom_idx, info["top_idx"].view(1, -1).to(dev)], dim=0)
        self.t0_w_diff = torch.cat([self.t0_w_diff, info["w_diff"].view(1, -1).to(dev)], dim=0)
        self.t0_mu_sae = torch.cat([self.t0_mu_sae, info["mu_sae"].view(1, -1).to(dev)], dim=0)
        self.t0_c0 = torch.cat([self.t0_c0, torch.tensor([info["c0"]], dtype=torch.float32, device=dev)], dim=0)
        self.t0_taus = torch.cat([self.t0_taus, torch.tensor([info["tau"]], dtype=torch.float32, device=dev)], dim=0)
        self.t0_scales = torch.cat(
            [self.t0_scales, torch.tensor([info["scale"]], dtype=torch.float32, device=dev)], dim=0
        )
        self._rebuild_union_cache()
        return {
            "tau": info["tau"],
            "scale": info["scale"],
            "pos_med": info["pos_med"],
            "off_max": info["off_max"],
        }

    @torch.no_grad()
    def register_task(
        self,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        std_margin: float | None = None,
        pos_blend: float | None = None,
    ) -> dict[str, float]:
        """Register a new continual task trigger key strictly from ``T_i.train`` + ``off_dorm``."""
        info = self._fit_hybrid_key(h_pos, bg, std_margin=std_margin, pos_blend=pos_blend)
        dev = self.task_lda_keys.device
        self.task_lda_keys = torch.cat([self.task_lda_keys, info["lda_key"].view(1, -1).to(dev)], dim=0)
        self.task_atom_idx = torch.cat([self.task_atom_idx, info["top_idx"].view(1, -1).to(dev)], dim=0)
        self.task_w_diff = torch.cat([self.task_w_diff, info["w_diff"].view(1, -1).to(dev)], dim=0)
        self.task_mu_sae = torch.cat([self.task_mu_sae, info["mu_sae"].view(1, -1).to(dev)], dim=0)
        self.task_c0 = torch.cat([self.task_c0, torch.tensor([info["c0"]], dtype=torch.float32, device=dev)], dim=0)
        self.task_taus = torch.cat([self.task_taus, torch.tensor([info["tau"]], dtype=torch.float32, device=dev)], dim=0)
        self.task_scales = torch.cat(
            [self.task_scales, torch.tensor([info["scale"]], dtype=torch.float32, device=dev)], dim=0
        )
        self.task_off_means = torch.cat(
            [self.task_off_means, torch.tensor([info["off_mean"]], dtype=torch.float32, device=dev)], dim=0
        )
        self.task_off_stds = torch.cat(
            [self.task_off_stds, torch.tensor([info["off_std"]], dtype=torch.float32, device=dev)], dim=0
        )
        self._rebuild_union_cache()
        return {
            "tau": info["tau"],
            "scale": info["scale"],
            "pos_med": info["pos_med"],
            "off_max": info["off_max"],
            "off_mean": info["off_mean"],
            "off_std": info["off_std"],
        }

    def _effective_taus(self, device: torch.device) -> torch.Tensor:
        base = self.task_taus.to(device)
        if self.use_union_bound and self.num_tasks > 0:
            z_b = _union_bound_z_bump(self.num_tasks, self.alpha_fp)
            ub = self.task_off_means.to(device) + self.task_off_stds.to(device) * z_b
            return torch.maximum(base, ub)
        return base

    @torch.no_grad()
    def score_single_task(self, h_at_hook: torch.Tensor, task_slot: int) -> torch.Tensor:
        """Fast score & standardized excess ``z_k`` for one active task slot during training."""
        dev = h_at_hook.device
        slot = int(task_slot)
        lead = h_at_hook.shape[:-1]
        h_flat = h_at_hook.detach().reshape(-1, self.d_model)
        phi_lda = self._whiten_unit(h_flat)
        s_lda = torch.matmul(phi_lda, self.task_lda_keys[slot].to(dev))  # (N_tok,)

        om = self.sae_weight
        if om > 0.0:
            a_sub = self.sae.encode_concepts(h_flat.float(), self.task_atom_idx[slot].cpu()).float().to(dev)
            w_sub = a_sub * self.task_w_diff[slot].to(dev).unsqueeze(0)
            phi_sae = w_sub / (torch.linalg.vector_norm(w_sub, dim=-1, keepdim=True) + self.task_c0[slot].to(dev))
            s_sae = torch.matmul(phi_sae, self.task_mu_sae[slot].to(dev))
            s_tot = (1.0 - om) * s_lda + om * s_sae
        else:
            s_tot = s_lda

        taus = self._effective_taus(dev)
        z_k = (s_tot - taus[slot]) / self.task_scales[slot].to(dev)
        return z_k.reshape(*lead)

    @torch.no_grad()
    def route(
        self,
        h_at_hook: torch.Tensor,
        *,
        top1_only: bool = True,
    ) -> RoutingOutput:
        dev = h_at_hook.device
        lead = h_at_hook.shape[:-1]
        n = self.num_tasks
        if n == 0:
            return RoutingOutput(
                gate_weights=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                active_mask=torch.zeros(lead, dtype=torch.bool, device=dev),
                best_task_idx=torch.full(lead, -1, dtype=torch.long, device=dev),
                best_task_gate=torch.zeros((*lead, 1), dtype=torch.float32, device=dev),
                raw_scores=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
                excess_z=torch.zeros((*lead, 0), dtype=torch.float32, device=dev),
            )

        h_flat = h_at_hook.detach().reshape(-1, self.d_model)
        phi_lda = self._whiten_unit(h_flat)
        s_lda = torch.matmul(phi_lda, self.task_lda_keys.to(dev).T)  # (N_tok, N)

        om = self.sae_weight
        if om > 0.0:
            if self._union_idx is None:
                self._rebuild_union_cache()
            assert self._union_idx is not None and self._task_local_map is not None
            a_union = self.sae.encode_concepts(h_flat.float(), self._union_idx).float().to(dev)
            s_sae = self._score_sae_bank(
                a_union, self._task_local_map, self.task_w_diff, self.task_mu_sae, self.task_c0
            )
            scores_flat = (1.0 - om) * s_lda + om * s_sae
        else:
            a_union = None
            scores_flat = s_lda

        scores = scores_flat.reshape(*lead, n)
        taus = self._effective_taus(dev)
        scales = self.task_scales.to(dev)
        z_tasks = (scores - taus) / scales

        best_z, best_idx = z_tasks.max(dim=-1)
        if int(self.t0_lda_keys.shape[0]) > 0 and self.t0_anchor_gamma > 0.0:
            s_t0_lda = torch.matmul(phi_lda, self.t0_lda_keys.to(dev).T)
            if om > 0.0 and a_union is not None and self._t0_local_map is not None:
                s_t0_sae = self._score_sae_bank(
                    a_union, self._t0_local_map, self.t0_w_diff, self.t0_mu_sae, self.t0_c0
                )
                s_t0_flat = (1.0 - om) * s_t0_lda + om * s_t0_sae
            else:
                s_t0_flat = s_t0_lda
            z_t0 = (s_t0_flat.reshape(*lead, -1) - self._anchor_taus(dev)) / self.t0_scales.to(dev)
            best_t0 = z_t0.max(dim=-1).values
            active = (best_z > 0.0) & (best_z > self.t0_anchor_gamma * best_t0)
        else:
            active = best_z > 0.0

        soft_all = torch.tanh(F.relu(z_tasks) * self.beta_soft)
        if top1_only:
            best_gate_raw = torch.tanh(F.relu(best_z) * self.beta_soft)
            best_gate = torch.where(active, best_gate_raw, torch.zeros_like(best_gate_raw)).unsqueeze(-1)
            one_hot = F.one_hot(best_idx, num_classes=n).to(dtype=torch.float32)
            gates = one_hot * best_gate
        else:
            gates = torch.where(active.unsqueeze(-1), soft_all, torch.zeros_like(soft_all))
            best_gate = gates.max(dim=-1, keepdim=True).values

        final_idx = torch.where(active, best_idx, torch.full_like(best_idx, -1))
        return RoutingOutput(
            gate_weights=gates,
            active_mask=active,
            best_task_idx=final_idx,
            best_task_gate=best_gate,
            raw_scores=scores,
            excess_z=z_tasks,
        )

    def num_key_parameters(self) -> int:
        return int(
            self.task_lda_keys.numel()
            + self.task_w_diff.numel()
            + self.task_mu_sae.numel()
            + self.task_taus.numel()
            + self.task_scales.numel()
            + self.task_c0.numel()
        )


# ---------------------------------------------------------------------------
# Fixed Gate: One Task Slot Held Open (equal-gain comparison, docs/hypotheses_2026-12-21_protocols.md no. 3)
# ---------------------------------------------------------------------------


class HeldOpenSlotGate(BaseTriggerGate):
    r"""Gate $g_k(h) = 1$ for one task slot $k$ on every token and $0$ for every other slot.

    It takes the router out of a comparison of write spaces: put into a trained graft, the edit of task $k$ acts
    on every token at full gate. The graft's own forward still applies the radial cap and the content mask, so
    BOS and padding stay unedited.
    """

    router_family: str = "held_open_slot"

    def __init__(self, d_model: int, task_slot: int, num_tasks: int) -> None:
        super().__init__(d_model)
        if not (0 <= int(task_slot) < int(num_tasks)):
            raise ValueError(f"task_slot={task_slot} must lie in [0, {int(num_tasks) - 1}].")
        self.task_slot = int(task_slot)
        self._num_tasks = int(num_tasks)

    @property
    def num_tasks(self) -> int:
        return self._num_tasks

    @torch.no_grad()
    def route(self, h_at_hook: torch.Tensor, *, top1_only: bool = True) -> RoutingOutput:
        lead, dev = h_at_hook.shape[:-1], h_at_hook.device
        gates = torch.zeros((*lead, self._num_tasks), dtype=torch.float32, device=dev)  # (..., N)
        gates[..., self.task_slot] = 1.0
        return RoutingOutput(
            gate_weights=gates,
            active_mask=torch.ones(lead, dtype=torch.bool, device=dev),
            best_task_idx=torch.full(lead, self.task_slot, dtype=torch.long, device=dev),
            best_task_gate=torch.ones((*lead, 1), dtype=torch.float32, device=dev),
            raw_scores=gates,
            excess_z=gates,
        )


__all__ = [
    "AutoregressiveDecayContext",
    "BaseTriggerGate",
    "DecayMode",
    "GraceCosineBallGate",
    "GraceThresholdMode",
    "HeldOpenSlotGate",
    "HybridSAEKeyGate",
    "LayerBackgroundStats",
    "RoutingOutput",
    "ShrinkageLDAGate",
    "SoftSAEDifferentialGate",
    "TokenDecayGate",
    "fit_layer_background_stats",
    "unit_norm_h",
]

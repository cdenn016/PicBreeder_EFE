r"""Shared Paper 3 Suite B protocol for the Gemma-2 and Gemma-3 runners (stage 2 decisions 9 to 12, 2026-12-09).

Both ``scripts/run_p3_suite_b_gemma2.py`` and ``scripts/run_p3_suite_b_gemma3.py`` import every protocol
choice from this module, so that the two models run one Suite B protocol and differ only in the
model-specific (category i) items: hook layer and tail depth, the Gemma-2 logit softcap (and its check
during training), and the SAE geometry. The decisions implemented here are recorded in
``docs/stage2-decisions_2026-12-09.md``:

* decision 9: Suite B1 60 steps and Suite B2 50 steps per task (code defaults, overridable from YAML);
* decision 10: a 2 x 2 Suite B1 ablation of the dormancy margin (fixed ``tau_margin`` or the per-channel
  zero-gradient margin) and the cold-start straight-through estimator (global or selective), with a
  pre-specified headline cell that Suite B2 uses: the per-channel margin capped below ``tau_gate`` with the
  selective STE (confirmed by the author from Theorem 4). An explicit ``"undecided"`` value makes every
  verdict that depends on the headline refuse;
* decision 11: one evaluation-guard threshold set (the former Gemma-2 set) and trigger counts;
* decision 12a: P3-H4 from per-seed forgetting-KL ratios counted against the registered 4/5 bars, with a
  paired test on log ratios; the ratios to Sparse-DAG are read at a matched target CE drop from the curves
  that Suite B1 logs during training (both on held-out prompts and from the evaluation model), and without a match
  there is no verdict;
* decision 12b: P3-H5 on the Adam Sparse-DAG arm only, with the registered thresholds;
* the stage 2 baseline tuning procedure for the Suite B2 trained baselines (three-point learning-rate grid
  selected on each task's ``val`` split with ``ValidationEarlyStopper``).

The per-channel dormancy margin follows Theorem 4, Eq. (4.3) of the Paper 3 theory, which requires
$\max_{D_{\mathrm{off}}} |f^{(0)}_k| < \tau_{\mathrm{margin}} < \tau_{\mathrm{gate}}$. The margin is therefore
clamped below $\tau_{\mathrm{gate}}$ and the channels whose initial off-topic activation leaves no room for
it are counted (condition C1 violations), never dropped.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
import argparse
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.stats import paired_comparison
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting.benchmark_suites import compute_kl_divergence
from llm_efe_picbreeder.grafting.sae_span_graft import (
    SAESpanResidualGraft,
    compute_dormancy_hinge,
    measure_layerized_off_support_awakening,
)
from llm_efe_picbreeder.grafting.stage2_controls import NO_ADAPTER_ARM, ValidationEarlyStopper
from llm_efe_picbreeder.grafting.tail_runner import EXACT_MODEL_NOTE

# v3: every ratio of P3-H4 is read at a matched target CE drop, from fitted curves and with a noise-based minimum.
PROTOCOL_VERSION = "p3_suite_b_protocol/2026-12-24-v3"  # v2: matched-CE-drop scoring, LoRA T0 start selected on val, live-parameter-matched random sparse control

# ---------------------------------------------------------------------------
# 1. Protocol constants (decision 9 and shared category ii choices)
# ---------------------------------------------------------------------------

B1_STEPS_DEFAULT = 60
B2_STEPS_PER_TASK_DEFAULT = 50
TAU_MARGIN_DEFAULT = 0.10
LEAKY_STE_EPS_DEFAULT = 0.05
PER_CHANNEL_MARGIN_OFFSET = 0.01  # tau_k = max_off_0 + 0.01 (Theorem 4, Eq. 4.3 construction)
TAU_GATE_HEADROOM = 0.01  # tau_k <= tau_gate - 0.01, so tau_margin < tau_gate holds strictly
GRAD_CLIP_DEFAULT = 2.0
AWAKENING_UNCLIPPED_STEPS = 2  # steps 0 and 1 are left unclipped only while awakening is measured
CE_PROBE_SIZE = 16  # fixed training-slice probe for the CE drop (row B12)
MIN_SUITE_A_CKPT_VERSION = 2  # Suite A checkpoints written after the G9 pad fix (row B19)

LR_GRID_MULTS: tuple[float, ...] = (1.0 / 3.0, 1.0, 3.0)
B2_LR_GRID_ARMS: tuple[str, ...] = (
    "loreft_r1",
    "loreft_r4",
    "continual_lora_qv",
    "continual_olora_qv",
    "dense_mlp_1216",
    "dense_mlp_9220",
)

# Each of these settings names the registered variant, so the stored runs stay reproducible from a config.
# Dtype of the model that computes the reported Suite B1 metrics; training stays on the BF16 runner. BF16 evaluation
# adds a rounding floor of the size of the B1 forgetting KLs, so "float32" is the pure path ("bfloat16": registered).
B1_EVAL_DTYPES: dict[str, torch.dtype] = {"float32": torch.float32, "bfloat16": torch.bfloat16}
B1_EVAL_DTYPE_DEFAULT = "float32"
# Forgetting KL and target CE drop (held-out prompts, one evaluation) are logged every N updates of the B1 runs P3-H4
# compares (0: registered, no curves).
B1_CURVE_EVERY_DEFAULT = 1
# Random sparse control: "trainable" has the evolved graph's trainable and live parameters, "edges" is the registered arm.
RANDOM_SPARSE_MATCHES: tuple[str, ...] = ("trainable", "edges")
RANDOM_SPARSE_MATCH_DEFAULT = "trainable"
# T0 warm start of LoRA and O-LoRA: step (and learning rate) selected on Suite A's val split, or the registered fixed
# budget, which overfits to a held-out lift near -1 nat.
T0_SELECT_VAL = "val"
T0_SELECT_FIXED = "fixed_budget"
T0_LORA_SELECTIONS: tuple[str, ...] = (T0_SELECT_VAL, T0_SELECT_FIXED)
# The four settings above at the values of the registered runs; the defaults are the corrected values.
REGISTERED_SETTINGS: dict[str, Any] = {
    "b1_eval_dtype": "bfloat16", "b1_curve_every": 0, "random_sparse_match": "edges", "t0_lora_selection": T0_SELECT_FIXED,
}
CORRECTED_SETTINGS: dict[str, Any] = {
    "b1_eval_dtype": B1_EVAL_DTYPE_DEFAULT, "b1_curve_every": B1_CURVE_EVERY_DEFAULT,
    "random_sparse_match": RANDOM_SPARSE_MATCH_DEFAULT, "t0_lora_selection": T0_SELECT_VAL,
}

# ---------------------------------------------------------------------------
# 2. Dormancy cells (decision 10)
# ---------------------------------------------------------------------------

MARGIN_FIXED = "fixed"
MARGIN_PER_CHANNEL = "per_channel"
STE_GLOBAL = "global"
STE_SELECTIVE = "selective"
DORMANCY_MARGIN_MODES: tuple[str, ...] = (MARGIN_FIXED, MARGIN_PER_CHANNEL)
STE_MODES: tuple[str, ...] = (STE_GLOBAL, STE_SELECTIVE)
HEADLINE_UNDECIDED = "undecided"


class HeadlineUndecidedError(RuntimeError):
    """Raised when a step needs the headline dormancy cell and the config still says ``"undecided"``."""


@dataclass(frozen=True)
class DormancyCell:
    """One cell of the Suite B1 dormancy ablation: margin mode x cold-start STE mode."""

    margin: str
    ste: str

    def __post_init__(self) -> None:
        if self.margin not in DORMANCY_MARGIN_MODES:
            raise ValueError(f"margin must be one of {DORMANCY_MARGIN_MODES}, got {self.margin!r}")
        if self.ste not in STE_MODES:
            raise ValueError(f"ste must be one of {STE_MODES}, got {self.ste!r}")

    @property
    def name(self) -> str:
        return f"margin_{self.margin}__ste_{self.ste}"


B1_DORMANCY_CELLS: tuple[DormancyCell, ...] = tuple(
    DormancyCell(m, s) for m in DORMANCY_MARGIN_MODES for s in STE_MODES
)
B1_DORMANCY_CELL_NAMES: tuple[str, ...] = tuple(c.name for c in B1_DORMANCY_CELLS)
# Headline confirmed by the author on 2026-12-09 from Theorem 4 (Eq. 4.3): per-channel margin capped below
# tau_gate with the selective leaky STE. Suite B2 runs this cell; Suite B1 still runs and reports all four.
HEADLINE_DORMANCY_CELL_DEFAULT = DormancyCell(MARGIN_PER_CHANNEL, STE_SELECTIVE).name


def parse_dormancy_cell(name: str) -> DormancyCell:
    """Inverse of ``DormancyCell.name``; raises ``ValueError`` on anything else (including ``"undecided"``)."""
    for c in B1_DORMANCY_CELLS:
        if c.name == str(name):
            return c
    raise ValueError(f"unknown dormancy cell {name!r}; valid: {B1_DORMANCY_CELL_NAMES} (or {HEADLINE_UNDECIDED!r} for the headline)")


def resolve_headline_cell(value: Any) -> str:
    """Validate a ``headline_dormancy_cell`` value: a cell name, or the explicit placeholder ``"undecided"``.

    ``None`` means the default headline (``HEADLINE_DORMANCY_CELL_DEFAULT``); any other string that is not
    a cell name raises ``ValueError``. An explicit ``"undecided"`` makes every headline-dependent verdict refuse.
    """
    v = HEADLINE_DORMANCY_CELL_DEFAULT if value is None else str(value).strip()
    if v == HEADLINE_UNDECIDED:
        return v
    return parse_dormancy_cell(v).name


def require_headline_cell(value: Any, *, purpose: str) -> DormancyCell:
    """Return the headline cell or raise ``HeadlineUndecidedError`` naming the step that needed it."""
    v = resolve_headline_cell(value)
    if v == HEADLINE_UNDECIDED:
        raise HeadlineUndecidedError(
            f"{purpose} needs the headline dormancy cell, but suite_b1.headline_dormancy_cell is "
            f"{HEADLINE_UNDECIDED!r}. Fix it from the theory (03_math_grafting_theory.md, Theorem 4) to one of "
            f"{B1_DORMANCY_CELL_NAMES} before running, or pass --headline-dormancy-cell."
        )
    return parse_dormancy_cell(v)


def read_protocol_config(cfg: Mapping[str, Any] | None) -> dict[str, Any]:
    """Read the Suite B protocol keys from a P3 YAML dict, falling back to the decision defaults.

    Keys read (all optional): ``suite_b1.steps``, ``suite_b1.dormancy_cells``,
    ``suite_b1.headline_dormancy_cell``, ``suite_b1.eval_dtype``, ``suite_b1.curve_every``,
    ``suite_b1.random_sparse_match``, ``suite_b2.steps_per_task``, ``suite_b2.lr_grid``,
    ``suite_b2.lr_grid_mults``, ``suite_b2.lr_grid_arms``, ``suite_b2.t0_lora_selection``, ``suite_b2.arms``,
    ``suite_b2.keep_arms_from``, ``graft.tau_margin``, ``graft.leaky_ste_eps_coldstart``.
    """
    cfg = cfg or {}
    sb1 = cfg.get("suite_b1", {}) or {}
    sb2 = cfg.get("suite_b2", {}) or {}
    gr = cfg.get("graft", {}) or {}
    cells_raw = sb1.get("dormancy_cells")
    cells = list(B1_DORMANCY_CELL_NAMES) if cells_raw is None else [parse_dormancy_cell(c).name for c in cells_raw]
    if not cells:
        raise ValueError("suite_b1.dormancy_cells must name at least one cell")
    return {
        "b1_steps": int(sb1.get("steps", B1_STEPS_DEFAULT)),
        "b2_steps_per_task": int(sb2.get("steps_per_task", B2_STEPS_PER_TASK_DEFAULT)),
        "b1_dormancy_cells": cells,
        "headline_dormancy_cell": resolve_headline_cell(sb1.get("headline_dormancy_cell")),
        "b2_lr_grid": bool(sb2.get("lr_grid", True)),
        "b2_lr_grid_mults": [float(m) for m in sb2.get("lr_grid_mults", LR_GRID_MULTS)],
        "b2_lr_grid_arms": [str(a) for a in sb2.get("lr_grid_arms", B2_LR_GRID_ARMS)],
        "b1_eval_dtype": str(sb1.get("eval_dtype", B1_EVAL_DTYPE_DEFAULT)),
        "b1_curve_every": int(sb1.get("curve_every", B1_CURVE_EVERY_DEFAULT)),
        "random_sparse_match": str(sb1.get("random_sparse_match", RANDOM_SPARSE_MATCH_DEFAULT)),
        "t0_lora_selection": str(sb2.get("t0_lora_selection", T0_SELECT_VAL)),
        "b2_arms": [str(a) for a in sb2["arms"]] if sb2.get("arms") else None,
        "b2_keep_arms_from": str(sb2["keep_arms_from"]) if sb2.get("keep_arms_from") else None,
        "tau_margin": float(gr.get("tau_margin", TAU_MARGIN_DEFAULT)),
        "leaky_ste_eps": float(gr.get("leaky_ste_eps_coldstart", LEAKY_STE_EPS_DEFAULT)),
    }


# ---------------------------------------------------------------------------
# 3. Dormancy margin (Theorem 4, Eq. 4.3)
# ---------------------------------------------------------------------------


@dataclass
class DormancyMargin:
    r"""Margin used by the off-topic dormancy hinge $\mathcal{L}_{\mathrm{dorm}}$ for one task.

    ``tau_margin_vec`` has shape ``(K,)``. ``n_c1_violations`` counts channels whose initial off-topic
    activation violates condition C1 of Theorem 4 ($\max_{D_{\mathrm{off}}} |f^{(0)}_k| < \tau_k < \tau_{\mathrm{gate}}$):
    for the per-channel margin, channels with $\max|f^{(0)}_k| + 0.01 > \tau_{\mathrm{gate}} - 0.01$ (the clamp
    binds, so $\tau_k$ is not above the initial activation by the intended offset); for the fixed margin,
    channels with $\max|f^{(0)}_k| \ge \tau_{\mathrm{margin}}$.
    """

    mode: str
    tau_margin_vec: torch.Tensor  # (K,)
    max_off_0: torch.Tensor  # (K,)
    tau_margin: float
    tau_gate: float
    n_c1_violations: int
    c1_violation_channels: list[int]
    n_hinge_active_at_init: int

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "tau_margin": float(self.tau_margin),
            "tau_gate": float(self.tau_gate),
            "tau_margin_per_channel": [float(x) for x in self.tau_margin_vec.tolist()],
            "max_off_abs_f0_per_channel": [float(x) for x in self.max_off_0.tolist()],
            "n_c1_violations": int(self.n_c1_violations),
            "c1_violation_channels": list(self.c1_violation_channels),
            "n_hinge_active_at_init": int(self.n_hinge_active_at_init),
        }


@torch.no_grad()
def compute_dormancy_margin(
    f_off_0: torch.Tensor,
    content_mask: torch.Tensor,
    *,
    mode: str,
    tau_margin: float,
    tau_gate: float,
) -> DormancyMargin:
    r"""Margin for the dormancy hinge from the initial router outputs on $D_{\mathrm{off}}^{\mathrm{train}}$.

    ``f_off_0``: ``(B, S, K)`` router outputs at $\theta^{(0)}$; ``content_mask``: ``(B, S)``.

    * ``"fixed"``: $\tau_k = \tau_{\mathrm{margin}}$ for every channel.
    * ``"per_channel"``: $\tau_k = \mathrm{clamp}(\max_{t}|f^{(0)}_{k}(u_t)| + 0.01,
      \min=\tau_{\mathrm{margin}}, \max=\tau_{\mathrm{gate}} - 0.01)$. Where the upper clamp does not bind,
      $\mathcal{L}_{\mathrm{dorm}}(\theta^{(0)}) = 0$ and $\nabla\mathcal{L}_{\mathrm{dorm}}(\theta^{(0)}) = 0$.
    """
    if mode not in DORMANCY_MARGIN_MODES:
        raise ValueError(f"mode must be one of {DORMANCY_MARGIN_MODES}, got {mode!r}")
    tm, tg = float(tau_margin), float(tau_gate)
    cap = tg - TAU_GATE_HEADROOM
    if not (0.0 <= tm <= cap):
        raise ValueError(f"need 0 <= tau_margin <= tau_gate - {TAU_GATE_HEADROOM}, got tau_margin={tm}, tau_gate={tg}")
    cm = content_mask.to(device=f_off_0.device).unsqueeze(-1).float()  # (B, S, 1)
    max_off_0 = (f_off_0.detach().float().abs() * cm).amax(dim=(0, 1))  # (K,)
    if mode == MARGIN_FIXED:
        tau_vec = torch.full_like(max_off_0, tm)
        viol = max_off_0 >= tm
    else:
        tau_vec = torch.clamp(max_off_0 + PER_CHANNEL_MARGIN_OFFSET, min=tm, max=cap)
        viol = (max_off_0 + PER_CHANNEL_MARGIN_OFFSET) > cap
    active = max_off_0 > tau_vec
    return DormancyMargin(
        mode=mode,
        tau_margin_vec=tau_vec.detach(),
        max_off_0=max_off_0.detach(),
        tau_margin=tm,
        tau_gate=tg,
        n_c1_violations=int(viol.sum().item()),
        c1_violation_channels=[int(i) for i in torch.nonzero(viol, as_tuple=False).reshape(-1).tolist()],
        n_hinge_active_at_init=int(active.sum().item()),
    )


def dormancy_hinge_loss(f_off: torch.Tensor, content_mask: torch.Tensor, margin: DormancyMargin) -> torch.Tensor:
    r"""$\mathcal{L}_{\mathrm{dorm}} = \mathbb{E}_b\big[\frac{1}{|T_b|}\sum_{t\in T_b}\sum_k \mathrm{ReLU}(|f_k(u_t)| - \tau_k)^2\big]$.

    The fixed margin goes through ``compute_dormancy_hinge``; the per-channel margin uses the same
    normalization (mean over content tokens per sample, then over the batch) with ``tau_k`` per channel.
    ``f_off``: ``(B, S, K)``; ``content_mask``: ``(B, S)``.
    """
    if margin.mode == MARGIN_FIXED:
        return compute_dormancy_hinge(f_off, content_mask, tau_margin=float(margin.tau_margin))
    tau = margin.tau_margin_vec.to(device=f_off.device, dtype=f_off.dtype).view(*([1] * (f_off.ndim - 1)), -1)
    per_tok = F.relu(f_off.abs() - tau).pow(2).sum(dim=-1)  # (B, S)
    m = content_mask.to(device=per_tok.device, dtype=per_tok.dtype)
    return ((per_tok * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)).mean()


# ---------------------------------------------------------------------------
# 4. Cold-start straight-through estimator (global or selective)
# ---------------------------------------------------------------------------


@torch.no_grad()
def detect_coldstart_channels(
    f_train: torch.Tensor,
    content_mask: torch.Tensor,
    primary_skills: Sequence[int],
    tau_gate: float,
) -> list[int]:
    """Primary-skill channels dormant on the training pack: ``max |f_k| <= tau_gate`` over content tokens."""
    f_cm = f_train[content_mask.to(device=f_train.device, dtype=torch.bool)]  # (N_content, K)
    k = int(f_train.shape[-1])
    out: list[int] = []
    for ch in primary_skills:
        c = int(ch)
        if 0 <= c < k and (f_cm.numel() == 0 or float(f_cm[:, c].abs().max().item()) <= float(tau_gate) + 1e-4):
            out.append(c)
    return out


def ste_channel_mask(mode: str, num_channels: int, coldstart_channels: Sequence[int]) -> torch.Tensor:
    """``(K,)`` bool mask of channels that receive the backward-only leaky STE."""
    if mode == STE_GLOBAL:
        return torch.ones((int(num_channels),), dtype=torch.bool)
    if mode == STE_SELECTIVE:
        m = torch.zeros((int(num_channels),), dtype=torch.bool)
        for c in coldstart_channels:
            if 0 <= int(c) < int(num_channels):
                m[int(c)] = True
        return m
    raise ValueError(f"ste mode must be one of {STE_MODES}, got {mode!r}")


def forward_graft_with_ste(
    graft: SAESpanResidualGraft,
    h_at_hook: torch.Tensor,
    content_mask: torch.Tensor,
    *,
    u_coords: torch.Tensor | None,
    h_norm: torch.Tensor | None,
    ste_mask: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    r"""Graft forward with the exact $C^1$ deadzone and a backward-only leaky STE on ``ste_mask`` channels.

    Forward is bitwise identical to ``graft(h, cm)``: inside the deadzone $|f_k| \le \tau_{\mathrm{gate}}$ the
    gated value is $\epsilon (f_k - \mathrm{sg}(f_k)) = 0$, whose derivative is $\epsilon$ on masked channels and
    $0$ elsewhere. Outside the deadzone the exact deadzone map is used on every channel.
    """
    if ste_mask is None or float(eps) <= 0.0 or not bool(ste_mask.any().item()):
        return graft(h_at_hook, content_mask, u_coords=u_coords, h_norm=h_norm)
    orig_dtype, orig_device = h_at_hook.dtype, h_at_hook.device
    f_out = graft.compute_router_outputs(h_at_hook, u_coords=u_coords)  # (B, S, K) float32
    gated_exact = graft.cap.apply_deadzone(f_out, leaky_ste_eps=0.0)  # (B, S, K)
    in_dz = f_out.abs() <= float(graft.tau_gate)
    mask = in_dz & ste_mask.to(device=f_out.device).view(*([1] * (f_out.ndim - 1)), -1)
    gated = torch.where(mask, float(eps) * (f_out - f_out.detach()), gated_exact)
    coeffs = gated * graft.gamma_tilde.to(device=gated.device, dtype=gated.dtype)  # (B, S, K)
    v_tilde = torch.matmul(coeffs, graft.atom_basis.to(device=gated.device, dtype=gated.dtype))  # (B, S, d)
    hn = (
        torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
        if h_norm is None
        else h_norm.detach().float()
    ).to(device=v_tilde.device, dtype=v_tilde.dtype)
    h_base = (
        h_at_hook.detach().to(device=v_tilde.device, dtype=v_tilde.dtype) if graft.cap_mode == "spherical_lock" else None
    )
    dh = graft.cap.apply_radial_cap(v_tilde, hn, h_base=h_base)
    dh = dh * content_mask.to(device=dh.device, dtype=dh.dtype).unsqueeze(-1)
    return h_at_hook + dh.to(device=orig_device, dtype=orig_dtype)


# ---------------------------------------------------------------------------
# 5. Training-step guards (rows B9, B11)
# ---------------------------------------------------------------------------

# Decision 11: ONE threshold set for both models (the former Gemma-2 set). ``softcap_slack`` and
# ``train_softcap_slack`` only apply where the model defines a logit softcap (Gemma-2).
GUARD_THRESHOLDS: dict[str, float] = {
    "row_max_abs_lift": 1.5,
    "row_max_kl": 0.35,
    "row_max_kl_consensus": 0.12,
    "outer_pair_forget_kl": 0.05,
    "outer_pair_abs_mean_lift": 1.0,
    "outer_wiki_kl": 0.035,
    "outer_wiki_ppl_hi": 1.15,
    "outer_wiki_ppl_lo": 0.85,
    "softcap_slack": 0.25,
    "train_softcap_slack": 0.5,
}


def train_logits_skip_reason(logits: torch.Tensor, *, softcap: float | None) -> str | None:
    """Reason to skip a training step from its logits: non-finite, or (softcapped models) above the cap."""
    lg = logits.detach()
    if not bool(torch.isfinite(lg).all().item()):
        return "nonfinite_logits"
    if softcap is not None and float(softcap) > 0.0:
        if float(lg.abs().max().item()) > float(softcap) + GUARD_THRESHOLDS["train_softcap_slack"]:
            return "softcap_exceeded"
    return None


def clip_max_norm_for_step(step: int, grad_clip: float | None, *, tracking_awakening: bool) -> float:
    """Clip norm for ``step``: ``inf`` (no clip) when disabled, or on steps 0 and 1 while awakening is measured."""
    if grad_clip is None or float(grad_clip) <= 0.0:
        return float("inf")
    if tracking_awakening and int(step) < AWAKENING_UNCLIPPED_STEPS:
        return float("inf")
    return float(grad_clip)


class SkipCounter:
    """Counts skipped training steps by reason (skips are reported, never silent)."""

    def __init__(self) -> None:
        self.n = 0
        self.reasons: dict[str, int] = {}

    def add(self, reason: str) -> None:
        self.n += 1
        self.reasons[reason] = int(self.reasons.get(reason, 0)) + 1

    def as_dict(self) -> dict[str, Any]:
        return {"skipped_steps": int(self.n), "skipped_reasons": dict(self.reasons)}


def guarded_optimizer_step(
    loss: torch.Tensor,
    params: Sequence[nn.Parameter],
    opt: torch.optim.Optimizer,
    skips: SkipCounter,
    *,
    step: int,
    grad_clip: float | None,
    tracking_awakening: bool = False,
) -> bool:
    """Backward, clip and step, skipping (and counting) a non-finite loss or gradient norm. Returns ``True`` if applied."""
    if not bool(torch.isfinite(loss.detach()).all().item()):
        skips.add("nonfinite_loss")
        opt.zero_grad(set_to_none=True)
        return False
    loss.backward()
    plist = [p for p in params if p.grad is not None]
    max_norm = clip_max_norm_for_step(step, grad_clip, tracking_awakening=tracking_awakening)
    gnorm = torch.nn.utils.clip_grad_norm_(plist, max_norm=max_norm) if plist else torch.zeros(())
    if not bool(torch.isfinite(gnorm).all().item()):
        skips.add("nonfinite_grad_norm")
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


# ---------------------------------------------------------------------------
# 6. Shared SAE-span training loop (decision 10, rows B7 to B12)
# ---------------------------------------------------------------------------


def _pick(pack: Mapping[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in pack and pack[k] is not None:
            return pack[k]
    raise KeyError(f"pack has none of {keys}")


def pack_view(pack: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the two scripts' pack key families (``pred_pos``/``pp``, ``target_ids``/``tgt``, ...)."""
    out: dict[str, Any] = {"cache": pack["cache"]}
    for name, keys in (
        ("pp", ("pred_pos", "pp")),
        ("pv", ("pred_valid", "pv")),
        ("tgt", ("target_ids", "tgt")),
        ("u", ("u_coords", "u")),
    ):
        try:
            out[name] = _pick(pack, *keys)
        except KeyError:
            out[name] = None
    return out


def _masked_ce(lg: torch.Tensor, tgt: torch.Tensor, pv: torch.Tensor) -> torch.Tensor:
    """Mean token CE over valid targets. ``lg``: ``(B, k, V)``; ``tgt``, ``pv``: ``(B, k)``."""
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").reshape_as(tgt)
    m = pv.to(device=ce.device).float()
    return (ce * m).sum() / m.sum().clamp_min(1.0)


def _awakening_record(
    graft: SAESpanResidualGraft,
    w0: list[torch.Tensor],
    edited_channel: int,
    lr: float | None,
    applied: bool,
) -> dict[str, Any]:
    """Step-1/2 off-support awakening of a ``LayerizedDAG`` router (edited row, every row, upstream layers)."""
    router = graft.router
    w_now = [lyr.weight.detach().clone() for lyr in router.layers]
    aw = dict(measure_layerized_off_support_awakening(w0, w_now, router.support_masks, edited_channel=int(edited_channel), lr=lr))
    w_last_d = (w_now[-1].detach().cpu().float() - w0[-1].detach().cpu().float()).abs()
    off_all = ~router.support_masks[-1].detach().cpu().bool()
    if bool(off_all.any().item()):
        d = w_last_d[off_all]
        aw["all_rows_off_awaken_frac"] = float((d > aw["threshold"]).float().mean().item())
        aw["all_rows_off_mean_delta"] = float(d.mean().item())
    else:
        aw["all_rows_off_awaken_frac"] = 0.0
        aw["all_rows_off_mean_delta"] = 0.0
    per_row = [
        float(measure_layerized_off_support_awakening(w0, w_now, router.support_masks, edited_channel=ch, lr=lr)["row_j_off_awaken_frac"])
        for ch in range(int(graft.num_atoms))
    ]
    aw["max_row_off_awaken_frac"] = float(max(per_row)) if per_row else 0.0
    aw["mean_all_rows_off_awaken_frac"] = float(sum(per_row) / len(per_row)) if per_row else 0.0
    aw["per_row_off_awaken_frac"] = per_row
    aw["step_applied"] = bool(applied)
    return aw


def _probe_ce(graft: SAESpanResidualGraft, runner: Any, view: Mapping[str, Any], idx: torch.Tensor) -> float:
    cache = view["cache"]
    sub = cache.slice_batch(idx)
    u = view["u"].index_select(0, idx) if view["u"] is not None else None
    with torch.no_grad():
        h = graft(sub.hidden_at_hook, sub.content_mask, u_coords=u, h_norm=sub.h_norm)
        lg = runner.forward_tail(h, sub, position_indices=view["pp"].index_select(0, idx)).logits.float()
        return float(_masked_ce(lg, view["tgt"].index_select(0, idx), view["pv"].index_select(0, idx)).item())


def train_sae_span_graft(
    graft: SAESpanResidualGraft,
    runner: Any,
    opt: torch.optim.Optimizer,
    train_pack: Mapping[str, Any],
    off_dorm_pack: Mapping[str, Any],
    *,
    cell: DormancyCell,
    primary_skills: Sequence[int],
    steps: int,
    batch_size: int = 16,
    lambda_dorm: float = 1.0,
    tau_margin: float = TAU_MARGIN_DEFAULT,
    leaky_ste_eps: float = LEAKY_STE_EPS_DEFAULT,
    seed: int = 42,
    grad_clip: float | None = GRAD_CLIP_DEFAULT,
    track_awakening_channel: int | None = None,
    lr_for_awaken: float | None = None,
    stopper: ValidationEarlyStopper | None = None,
    n_probe: int = CE_PROBE_SIZE,
    curve_fn: Callable[[], tuple[float, float, float, list[float]]] | None = None,
    curve_every: int = B1_CURVE_EVERY_DEFAULT,
) -> dict[str, Any]:
    r"""Live frozen-tail training of an SAE-span graft: $\mathcal{L} = \mathrm{CE} + \lambda_{\mathrm{dorm}}\mathcal{L}_{\mathrm{dorm}}$.

    One loop for both models and every arm; ``cell`` selects the dormancy margin and the cold-start STE.
    Shared choices: a step is skipped (and counted) on non-finite logits, a logit above the softcap (models
    with a softcap), a non-finite loss or a non-finite gradient norm; gradients are clipped to ``grad_clip``
    except on steps 0 and 1 while awakening is measured; the CE drop is measured on a fixed probe of the
    first ``n_probe`` training items before and after training. Leaky STE is backward-only and is off at
    evaluation (``graft.cap.leaky_ste_eps`` is left at 0).

    ``curve_fn`` evaluates the current parameters and returns the untouched-skill forgetting KL against T0, the NLL of
    the held-out target prompts, the lift that is left on the untouched skills and the NLL of every target prompt, all
    from the evaluation that computes the reported metrics. When given, it is called once before training, every ``curve_every`` updates and after the
    last one, and the KL, the drop of the NLL below its starting value and the lift are logged (``B1_CURVE_KEYS``).
    The lift tells a graft that keeps the untouched skills from one that switches itself off, whose KL stays as small
    as its own first effect, and the values per prompt give the standard error of a drop. Logging leaves the training run
    unchanged.
    """
    t0 = time.perf_counter()
    tv = pack_view(train_pack)
    ov = pack_view(off_dorm_pack)
    cache, off_cache = tv["cache"], ov["cache"]
    n_tr = int(cache.batch_size)
    softcap = getattr(runner, "final_logit_softcapping", None)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    graft.cap.leaky_ste_eps = 0.0

    with torch.no_grad():
        f_tr0 = graft.compute_router_outputs(cache.hidden_at_hook, u_coords=tv["u"])  # (B, S, K)
        cold = detect_coldstart_channels(f_tr0, cache.content_mask, primary_skills, graft.tau_gate)
        f_off0 = graft.compute_router_outputs(off_cache.hidden_at_hook, u_coords=ov["u"])  # (B_off, S, K)
        margin = compute_dormancy_margin(f_off0, off_cache.content_mask, mode=cell.margin, tau_margin=tau_margin, tau_gate=graft.tau_gate)
        init_dorm = float(dormancy_hinge_loss(f_off0, off_cache.content_mask, margin).item())
    ste_mask = ste_channel_mask(cell.ste, int(graft.num_atoms), cold)

    probe_idx = torch.arange(0, min(int(n_probe), n_tr), dtype=torch.long, device=tv["pp"].device)
    init_ce = _probe_ce(graft, runner, tv, probe_idx)

    tracking = track_awakening_channel is not None and isinstance(graft.router, LayerizedDAG)
    w0 = [lyr.weight.detach().clone() for lyr in graft.router.layers] if tracking else []
    params = [p for p in graft.parameters() if p.requires_grad]
    skips = SkipCounter()
    step_aw: dict[str, dict[str, Any]] = {}
    ce_curve: list[float] = []
    last_dorm = init_dorm
    n_updates = 0
    curve: dict[str, list[Any]] = {}
    start_nll = 0.0
    if curve_fn is not None:
        start_kl, start_nll, start_lift, start_prompts = curve_fn()
        curve = {"curve_steps": [0], "ce_drop_curve": [0.0], "forget_kl_curve": [float(start_kl)], "untouched_lift_curve": [float(start_lift)],
                 "target_nll_per_prompt_curve": [list(start_prompts)]}

    def _log_curve_point(step: int) -> None:
        kl, nll, lift, prompts = curve_fn()
        curve["curve_steps"].append(int(step))
        curve["ce_drop_curve"].append(float(start_nll - nll))
        curve["forget_kl_curve"].append(float(kl))
        curve["untouched_lift_curve"].append(float(lift))
        curve["target_nll_per_prompt_curve"].append(list(prompts))

    if stopper is not None:
        stopper.start()

    for st in range(int(steps)):
        idx = torch.randperm(n_tr, generator=gen)[: min(int(batch_size), n_tr)].to(tv["pp"].device)
        sub = cache.slice_batch(idx)
        opt.zero_grad(set_to_none=True)
        u_sub = tv["u"].index_select(0, idx) if tv["u"] is not None else None
        h_g = forward_graft_with_ste(
            graft, sub.hidden_at_hook, sub.content_mask, u_coords=u_sub, h_norm=sub.h_norm, ste_mask=ste_mask, eps=leaky_ste_eps
        )
        lg = runner.forward_tail(h_g, sub, position_indices=tv["pp"].index_select(0, idx)).logits.float()
        applied = False
        bad = train_logits_skip_reason(lg, softcap=softcap)
        if bad is not None:
            skips.add(bad)
            opt.zero_grad(set_to_none=True)
        else:
            loss_ce = _masked_ce(lg, tv["tgt"].index_select(0, idx), tv["pv"].index_select(0, idx))
            f_off = graft.compute_router_outputs(off_cache.hidden_at_hook, u_coords=ov["u"])
            l_dorm = dormancy_hinge_loss(f_off, off_cache.content_mask, margin)
            loss = loss_ce + float(lambda_dorm) * l_dorm
            applied = guarded_optimizer_step(
                loss, params, opt, skips, step=st, grad_clip=grad_clip, tracking_awakening=tracking
            )
            if applied:
                ce_curve.append(float(loss_ce.item()))
                last_dorm = float(l_dorm.item())
        if tracking and st < AWAKENING_UNCLIPPED_STEPS:
            step_aw[f"step{st + 1}"] = _awakening_record(graft, w0, int(track_awakening_channel), lr_for_awaken, applied)
        if applied:
            n_updates += 1
            if curve and n_updates % max(1, int(curve_every)) == 0:
                _log_curve_point(n_updates)
            if stopper is not None and stopper.after_update(n_updates):
                break
    if curve and curve["curve_steps"][-1] != n_updates:
        _log_curve_point(n_updates)

    val_info = stopper.finish(n_updates) if stopper is not None else None
    graft.cap.leaky_ste_eps = 0.0
    final_ce = _probe_ce(graft, runner, tv, probe_idx)
    out: dict[str, Any] = {
        "dormancy_cell": cell.name,
        "dormancy_margin": margin.summary(),
        "init_dorm_loss": init_dorm,
        "train_dorm_end": last_dorm,
        "coldstart_channels": list(cold),
        "coldstart_ste_used": bool(float(leaky_ste_eps) > 0.0 and bool(ste_mask.any().item())),
        "ste_mode": cell.ste,
        "ste_channels": [int(i) for i in torch.nonzero(ste_mask, as_tuple=False).reshape(-1).tolist()],
        "init_ce": init_ce,
        "final_ce": final_ce,
        "ce_drop": float(init_ce - final_ce),
        "probe_ce_drop": float(init_ce - final_ce),
        "train_ce_start": float(ce_curve[0]) if ce_curve else 0.0,
        "train_ce_end": float(ce_curve[-1]) if ce_curve else 0.0,
        "train_ce_drop": float(ce_curve[0] - ce_curve[-1]) if ce_curve else 0.0,
        "train_ce_curve": ce_curve,
        "n_updates": int(n_updates),
        "step1_awakening": step_aw.get("step1", {}),
        "step2_awakening": step_aw.get("step2", {}),
        "awakening": step_aw,
        **curve,
        **skips.as_dict(),
        "wall_time_s": float(time.perf_counter() - t0),
    }
    if val_info is not None:
        out["val_selection"] = val_info
        out["val_selected_step"] = int(val_info["selected_step"])
        out["val_early_stop"] = {**val_info, "chosen_step": int(val_info["selected_step"])}
    else:
        out["val_early_stop"] = {"enabled": False, "chosen_step": int(n_updates)}
    return out


# ---------------------------------------------------------------------------
# 7. Evaluation guard (decision 11, rows B14 and B15)
# ---------------------------------------------------------------------------


def forward_changed_rows(
    forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    h_new: torch.Tensor,
    h_old: torch.Tensor,
    base_logits: torch.Tensor,
) -> torch.Tensor:
    r"""Logits of a batch whose edit acts on the hidden states only: a row with ``h_new == h_old`` has the base logits.

    ``forward(h_new[rows], rows)`` runs the tail on the other rows. ``base_logits`` (B, k, V) must come from the same
    head path and dtype. Invalid when the tail weights are edited (LoRA). The rows that are run form a smaller batch, so
    their float32 sums can differ in the last bit from those of the full batch.
    """
    rows = torch.nonzero((h_new != h_old).flatten(1).any(dim=1), as_tuple=False).reshape(-1)
    out = base_logits.detach().float().clone()
    if rows.numel():
        out[rows.to(out.device)] = forward(h_new[rows], rows).detach().float().to(out.device)
    return out


def guard_row_reason(
    logits: torch.Tensor,
    *,
    softcap: float | None,
    ref_logits: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
    pred_valid: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    force_consensus: bool = False,
) -> str:
    r"""Arm-independent anomaly rule for one evaluation pass; ``""`` when the pass looks clean.

    ``logits``: ``(B, k, V)``. With targets: max per-row $|$lift$|$ above ``row_max_abs_lift`` or max per-row
    $\mathrm{KL}(p_{\mathrm{ref}} \| p)$ above ``row_max_kl`` (``row_max_kl_consensus`` under forced consensus).
    Without targets: max per-row KL over ``valid_mask`` above ``row_max_kl``.
    """
    th = GUARD_THRESHOLDS
    lg = logits.detach().float()
    if not bool(torch.isfinite(lg).all().item()):
        return "nonfinite"
    if softcap is not None and float(softcap) > 0.0:
        mx = float(lg.abs().max().item())
        if mx > float(softcap) + th["softcap_slack"]:
            return f"softcap_exceeded({mx:.2f})"
    if ref_logits is None:
        return ""
    if target_ids is not None and pred_valid is not None:
        g_lp = F.log_softmax(lg, dim=-1)  # (B, k, V)
        b_lp = F.log_softmax(ref_logits.detach().to(g_lp.device).float(), dim=-1)  # (B, k, V)
        tgt = target_ids.to(g_lp.device).long()
        mv = pred_valid.to(g_lp.device).float()  # (B, k)
        b_tok = torch.gather(b_lp, -1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, k)
        g_tok = torch.gather(g_lp, -1, tgt.unsqueeze(-1)).squeeze(-1)  # (B, k)
        lifts = ((g_tok - b_tok) * mv).sum(dim=1) / mv.sum(dim=1).clamp_min(1.0)  # (B,)
        mx_l = float(lifts.abs().max().item())
        if not math.isfinite(mx_l) or mx_l > th["row_max_abs_lift"]:
            return f"outlier_lift({mx_l:.3f}>{th['row_max_abs_lift']})"
        kl_max = float(compute_kl_divergence(ref_logits, lg, pred_valid, log_probs=(b_lp, g_lp))["max_kl"])
        lim = th["row_max_kl_consensus"] if force_consensus else th["row_max_kl"]
        if not math.isfinite(kl_max) or kl_max > lim:
            return f"outlier_pair_kl({kl_max:.3f}>{lim})"
        return ""
    kl_max = float(compute_kl_divergence(ref_logits, lg, valid_mask)["max_kl"])
    if not math.isfinite(kl_max) or kl_max > th["row_max_kl"]:
        return f"outlier_kl({kl_max:.3f}>{th['row_max_kl']})"
    return ""


def outer_pair_reason(forget_kl: float | None, mean_lift: float) -> str:
    """Outer re-measure rule for a paired evaluation (forgetting KL and mean lift); ``""`` when clean."""
    fkl = 0.0 if forget_kl is None else float(forget_kl)
    lift = float(mean_lift)
    if not (math.isfinite(fkl) and math.isfinite(lift)):
        return "outer_pair_nonfinite"
    if fkl > GUARD_THRESHOLDS["outer_pair_forget_kl"] or abs(lift) > GUARD_THRESHOLDS["outer_pair_abs_mean_lift"]:
        return f"outer_pair_anomaly(fkl={fkl:.4f},lift={lift:+.4f})"
    return ""


def outer_wiki_reason(wiki_kl: float, ppl_ratio: float) -> str:
    """Outer re-measure rule for held-out WikiText KL and PPL ratio; ``""`` when clean."""
    wk, pr = float(wiki_kl), float(ppl_ratio)
    if not (math.isfinite(wk) and math.isfinite(pr)):
        return "outer_wiki_nonfinite"
    th = GUARD_THRESHOLDS
    if wk > th["outer_wiki_kl"] or pr > th["outer_wiki_ppl_hi"] or pr < th["outer_wiki_ppl_lo"]:
        return f"outer_wiki_anomaly(kl={wk:.4f},ppl={pr:.4f}x)"
    return ""


@dataclass
class GuardTriggerCounts:
    """Guard trigger counts in one schema for both models (reported in every summary)."""

    row_triggers: int = 0
    outer_pair_triggers: int = 0
    outer_wiki_triggers: int = 0
    fp32_anomalies_accepted: int = 0
    remeasures: int = 0
    remeasure_mismatches: int = 0
    reasons: dict[str, int] = field(default_factory=dict)

    def add(self, kind: str, reason: str) -> None:
        setattr(self, kind, int(getattr(self, kind)) + 1)
        key = reason.split("(", 1)[0]
        self.reasons[key] = int(self.reasons.get(key, 0)) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_triggers": int(self.row_triggers),
            "outer_pair_triggers": int(self.outer_pair_triggers),
            "outer_wiki_triggers": int(self.outer_wiki_triggers),
            "fp32_anomalies_accepted": int(self.fp32_anomalies_accepted),
            "remeasures": int(self.remeasures),
            "remeasure_mismatches": int(self.remeasure_mismatches),
            "reasons": dict(self.reasons),
        }

    def merge_dict(self, d: Mapping[str, Any] | None) -> None:
        for k in ("row_triggers", "outer_pair_triggers", "outer_wiki_triggers", "fp32_anomalies_accepted", "remeasures", "remeasure_mismatches"):
            setattr(self, k, int(getattr(self, k)) + int((d or {}).get(k, 0)))
        for k, v in ((d or {}).get("reasons", {}) or {}).items():
            self.reasons[k] = int(self.reasons.get(k, 0)) + int(v)


def guard_policy(fp32_head: bool) -> dict[str, Any]:
    """Description of the guard behavior recorded in summaries (identical for both models)."""
    return {
        "thresholds": dict(GUARD_THRESHOLDS),
        "fp32_lm_head": bool(fp32_head),
        "behavior": (
            "FP32 final norm and lm_head is the only pass; row and outer anomalies are counted and the value is accepted"
            if fp32_head
            else "BF16 head: a triggered row gets a second pass and an FP32-head fallback when the passes disagree; "
            "a triggered outer rule re-measures once with forced consensus"
        ),
        "protocol_version": PROTOCOL_VERSION,
    }


# ---------------------------------------------------------------------------
# 8. Baseline learning-rate grid (stage 2 tuning procedure)
# ---------------------------------------------------------------------------


def lr_grid(base_lr: float, mults: Sequence[float] = LR_GRID_MULTS) -> list[float]:
    """Learning rates ``base_lr * m`` for the grid multipliers (default x1/3, x1, x3)."""
    return [float(base_lr) * float(m) for m in mults]


# Learning rates that a ``lr_mult`` sweep point scales (the two scripts name the LoReFT rate differently).
SWEPT_LR_KEYS: tuple[str, ...] = ("lr_adam", "lr_sgd", "lr_loreft", "lr_loreft_r1", "lr_loreft_r4", "lr_lora")


def val_selection_score(record: Mapping[str, Any]) -> float:
    """Best ``val`` score of a ``ValidationEarlyStopper`` record; only a missing score ranks last (0.0 is a score)."""
    best = record.get("best_val_score")
    return -math.inf if best is None else float(best)


def lr_grid_record(enabled: bool, mults: Sequence[float], arms: Sequence[str]) -> dict[str, Any]:
    """The grid settings stored with a Suite B2 run."""
    return {"enabled": bool(enabled), "mults": [float(m) for m in mults], "arms": list(arms)}


def run_lr_grid(
    params: Iterable[nn.Parameter],
    base_lr: float,
    train_fn: Callable[[float], tuple[dict[str, Any], float]],
    *,
    mults: Sequence[float] = LR_GRID_MULTS,
    buffers: Iterable[torch.Tensor] = (),
) -> dict[str, Any]:
    r"""Train one task once per grid learning rate from the same start and keep the best ``val`` score.

    ``train_fn(lr)`` trains from the current parameters (it should use a ``ValidationEarlyStopper`` on the
    task's ``val`` split, which restores the best step within the per-task budget) and returns
    ``(train_info, val_score)`` with ``val_score`` higher is better. Every candidate starts from the same
    parameters; the winner's parameters are restored at the end. Ties go to the multiplier closest to 1
    (in $|\log m|$). Returns the winner's ``train_info`` with an ``lr_grid`` record.
    """
    tensors = [p for p in params] + [b for b in buffers]
    start = [t.detach().clone() for t in tensors]
    mult_list = [float(m) for m in mults]
    if not mult_list:
        raise ValueError("lr grid needs at least one multiplier")
    results: list[dict[str, Any]] = []
    for m in mult_list:
        with torch.no_grad():
            for t, s in zip(tensors, start):
                t.copy_(s)
        info, score = train_fn(float(base_lr) * m)
        sc = float(score) if score is not None and math.isfinite(float(score)) else -math.inf
        results.append({"mult": m, "lr": float(base_lr) * m, "val_score": sc, "info": info, "end": [t.detach().clone() for t in tensors]})
    order = sorted(range(len(results)), key=lambda i: (-results[i]["val_score"], abs(math.log(results[i]["mult"]))))
    win = results[order[0]]
    with torch.no_grad():
        for t, s in zip(tensors, win["end"]):
            t.copy_(s)
    info_out = dict(win["info"])
    info_out["lr_grid"] = {
        "base_lr": float(base_lr),
        "mults": mult_list,
        "candidates": [{"mult": r["mult"], "lr": r["lr"], "val_score": (r["val_score"] if math.isfinite(r["val_score"]) else None)} for r in results],
        "selected_mult": float(win["mult"]),
        "selected_lr": float(win["lr"]),
        "selection_split": "val",
    }
    return info_out


def sweep_point_kwargs(main_kwargs: Mapping[str, Any], knob: str, value: float) -> dict[str, Any]:
    """Arguments of one Suite B2 sweep point: those of the main run with only the swept knob multiplied by ``value``.

    Every other choice (learning-rate grid, validation selection, LoRA T0 start) stays that of the main run, which is
    the 1.0 point of the sweep. ``lr_lora_t0`` is no swept rate: the T0 start belongs to the stream, not to the knob.
    """
    out = {**main_kwargs, "do_generate": False}
    if knob == "rho_mult":
        out["rho_mult"] = float(value)
    elif knob == "steps_mult":
        out["steps_per_task"] = max(1, int(round(int(main_kwargs["steps_per_task"]) * float(value))))
    elif knob == "lr_mult":
        out.update({k: float(v) * float(value) for k, v in main_kwargs.items() if k in SWEPT_LR_KEYS})
    else:
        raise ValueError(f"unknown sweep knob {knob!r}")
    return out


# ---------------------------------------------------------------------------
# 9. Canonical record schema (rows B25, B27)
# ---------------------------------------------------------------------------


def b1_cell_key(regime: str, optimizer: str, arch: str) -> str:
    return f"{regime}__{optimizer}__{arch}"


CANONICAL_B2_FIELDS: tuple[str, ...] = (
    "cur_top1_t1_t6",
    "cur_lift_t1_t6",
    "bwt_top1_incl_t0",
    "bwt_lift_incl_t0",
    "forget_kl_incl_t0",
    "wiki_kl_t6",
    "max_wiki_ppl_ratio_t1_t6",
    "min_integrity_delta_t1_t6",
    "integrity_delta_t6",
    "orth_leak_bf16_realized_t6",
    "orth_leak_fp32_design_t6",
)


def canonical_b2_arm_summary(
    *,
    cur_top1_t1_t6: float,
    cur_lift_t1_t6: float,
    bwt_top1_incl_t0: float,
    bwt_lift_incl_t0: float,
    forget_kl_incl_t0: float,
    wiki_kl_per_step: Sequence[float],
    wiki_ppl_per_step: Sequence[float],
    integrity_delta_per_step: Sequence[float],
    orth_leak_bf16_realized_t6: float | None,
    orth_leak_fp32_design_t6: float | None,
) -> dict[str, Any]:
    """One B2 arm summary in the shared schema. Per-step lists have 7 entries (``T_0`` to ``T_6``)."""
    if len(wiki_kl_per_step) != 7 or len(wiki_ppl_per_step) != 7 or len(integrity_delta_per_step) != 7:
        raise ValueError("per-step lists must cover T_0..T_6 (7 entries)")
    return {
        "cur_top1_t1_t6": float(cur_top1_t1_t6),
        "cur_lift_t1_t6": float(cur_lift_t1_t6),
        "bwt_top1_incl_t0": float(bwt_top1_incl_t0),
        "bwt_lift_incl_t0": float(bwt_lift_incl_t0),
        "forget_kl_incl_t0": float(forget_kl_incl_t0),
        "wiki_kl_t6": float(wiki_kl_per_step[6]),
        "max_wiki_ppl_ratio_t1_t6": float(max(float(x) for x in wiki_ppl_per_step[1:])),
        "min_integrity_delta_t1_t6": float(min(float(x) for x in integrity_delta_per_step[1:])),
        "integrity_delta_t6": float(integrity_delta_per_step[6]),
        "orth_leak_bf16_realized_t6": None if orth_leak_bf16_realized_t6 is None else float(orth_leak_bf16_realized_t6),
        "orth_leak_fp32_design_t6": None if orth_leak_fp32_design_t6 is None else float(orth_leak_fp32_design_t6),
    }


def _fingerprint_settings(fp: Mapping[str, Any] | None) -> dict[str, Any]:
    """Settings stored in a run fingerprint, for the layouts of both scripts."""
    comps = dict((fp or {}).get("components") or {})
    return {**comps, **dict((fp or {}).get("hyperparams") or comps.get("hyperparams") or {})}


def same_settings_other_code(stored: Mapping[str, Any] | None, current: Mapping[str, Any]) -> bool:
    """Whether two run fingerprints name the same settings and inputs and differ at most in the git commit or state."""
    a, b = (json.loads(json.dumps({k: v for k, v in _fingerprint_settings(fp).items() if k not in ("git", "hyperparams")}, default=str)) for fp in (stored, current))
    return bool(a) and a == b


def settings_of_seed_files(b1_fingerprints: Sequence[Mapping[str, Any] | None], b2_fingerprints: Sequence[Mapping[str, Any] | None]) -> dict[str, Any]:
    """The settings of ``REGISTERED_SETTINGS`` and ``exact_model`` under which the summarized seed files were made.

    Read from the run fingerprints, because a run can be summarized with another config than it ran with. The settings of
    Suite B1 come from the B1 files, the start of LoRA from the B2 files. A file without a key was written before the
    setting existed and ran at the registered value.
    """

    def value(fingerprints: Sequence[Mapping[str, Any] | None], key: str, registered: Any) -> Any:
        found: list[Any] = []
        for fp in fingerprints:
            s = _fingerprint_settings(fp)
            found.append({**s, **dict(s.get("protocol_b") or {})}.get(key, registered) if s else "not recorded")
        distinct = list(dict.fromkeys(found))
        return distinct[0] if len(distinct) == 1 else "differs between seeds: " + ", ".join(map(str, distinct))

    out = {k: value(b2_fingerprints if k == "t0_lora_selection" else b1_fingerprints, k, v) for k, v in REGISTERED_SETTINGS.items()}
    return {**out, "exact_model": value([*b1_fingerprints, *b2_fingerprints], "exact_model", False)}


# Settings of a stage 2 flag that change how an arm is trained or on which off-topic texts it is scored; absent when unset.
B2_KEEP_FLAG_KEYS: tuple[str, ...] = (
    "stage2_val_stop", "stage2_dataset_seed_follows_run_seed", "use_val_early_stop", "val_every", "val_early_stop_cadence", "exact_model",
)


def load_kept_b2_run(
    path: Path,
    *,
    current_fingerprint: Mapping[str, Any],
    same_keys: Sequence[str],
    dormancy_cell: str,
    lr_grid_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Read the stored seed file whose Suite B2 arms a partial rerun keeps, and check that its settings are the same.

    The arms of one table must share their T0 start and protocol, so a difference in ``same_keys`` (Suite A checkpoint,
    step counts, learning rates, ...), in a flag of ``B2_KEEP_FLAG_KEYS``, in the dormancy cell or in the learning-rate
    grid raises ``ValueError``.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    old = _fingerprint_settings(payload.get("run_fingerprint") or payload.get("fingerprint"))
    now = _fingerprint_settings(current_fingerprint)
    differ = [k for k in same_keys if old.get(k) != now.get(k)]
    differ += [k for k in B2_KEEP_FLAG_KEYS if (old.get(k) or None) != (now.get(k) or None)]
    stored_b2 = payload["suite_b2"]
    differ += [k for k, v in (("b2_dormancy_cell", dormancy_cell), ("lr_grid", dict(lr_grid_record))) if stored_b2.get(k) != v]
    if differ:
        raise ValueError(f"the Suite B2 arms stored in {Path(path).name} ran with other settings than this run: {differ}")
    return payload


def keep_stored_b2_arms(
    new_arms: Mapping[str, Any], stored_payload: Mapping[str, Any], *, order: Sequence[str], source: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Complete a Suite B2 rerun of some arms with the stored arms of the same seed (``load_kept_b2_run``).

    Returns the arms in ``order`` and a record of what was rerun, what was kept and from which run.
    """
    fp = stored_payload.get("run_fingerprint") or stored_payload.get("fingerprint") or {}
    stored = stored_payload["suite_b2"]["arms"]
    arms = {a: (new_arms[a] if a in new_arms else stored[a]) for a in order if a in new_arms or a in stored}
    return arms, {
        "rerun": [a for a in arms if a in new_arms],
        "kept": [a for a in arms if a not in new_arms],
        "source": str(source),
        "source_script_version": _fingerprint_settings(fp).get("script_version"),
        "source_fingerprint_sha256": fp.get("sha256"),
    }


def unedited_model_differences(stored: Mapping[str, Any], now: Mapping[str, Any]) -> list[str]:
    """Scores of the unedited model (accuracies per test set, Integrity-32) that differ between a stored run and this one.

    Arms of two runs can be compared in one table only if the unedited model scores the same in both.
    """
    return [k for k in now if k in stored and stored[k] != now[k]]


def kept_generations(kept: Sequence[str], stored: Mapping[str, Mapping[str, Any]], new_base: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], bool]:
    """Stored generations of the kept arms, and whether the unedited model of the rerun wrote the same texts as theirs.

    If it did not, each kept arm carries the texts of its own run's unedited model (``own_base``), against which the
    generation audit compares it.
    """
    keys = ("on_completions", "off_completions")
    base = stored.get("base") or {}
    same = all(base.get(k) == new_base.get(k) for k in keys)
    own = {} if same else {"own_base": {k: base.get(k) for k in keys}}
    return {a: {**stored[a], **own} for a in kept if a in stored}, same


def b2_val_heads(seed_runs: Sequence[Mapping[str, Any]], arm: str, *, step_key: str) -> list[str]:
    """Output heads of the validation scores on which the runs of a Suite B2 arm were selected; empty without a selection.

    Read from the arm records (``val_head`` in the summary or the measurement status), so that an arm kept from a stored
    run shows the head of that run. Script versions up to v3 wrote no ``val_head`` and used the BF16 head; ``step_key``
    names the mean selected step in their summary (negative or ``None`` without a selection).
    """
    heads: set[str] = set()
    for run in seed_runs:
        rec = run["suite_b2"]["arms"][arm]
        fields = {**rec["summary"], **(rec.get("measurement_status") or {})}
        step = fields.get(step_key)
        if "val_head" in fields or (step is not None and float(step) >= 0.0):
            heads.add(str(fields.get("val_head", "bfloat16")))
    return sorted(heads)


def val_head_sentence(heads_by_arm: Mapping[str, Sequence[str]]) -> str:
    """Report sentence that names the output head behind the validation scores of every tuned arm ('' without one)."""
    by_head: dict[str, list[str]] = {}
    for arm, heads in heads_by_arm.items():
        for head in heads:
            by_head.setdefault(head, []).append(f"`{arm}`")
    if not by_head:
        return ""
    parts = [f"with a `{head}` output head for {', '.join(arms)}" for head, arms in sorted(by_head.items())]
    return f"The validation data on which learning rate and step were selected were scored {' and '.join(parts)}."


def check_suite_a_ckpt_version(ck: Mapping[str, Any], seed: int, *, allow_legacy: bool, suite_a_script: str) -> dict[str, Any]:
    """Refuse a Suite A checkpoint without ``suite_a_ckpt_version >= 2`` unless ``allow_legacy`` (row B19)."""
    ver = int(ck.get("suite_a_ckpt_version", 0) or 0)
    fp = (ck.get("fingerprint") or {}).get("sha256") if isinstance(ck.get("fingerprint"), Mapping) else None
    if ver < MIN_SUITE_A_CKPT_VERSION:
        msg = (
            f"Suite A checkpoint seed_{int(seed)}.pt has suite_a_ckpt_version={ver} < required {MIN_SUITE_A_CKPT_VERSION}. "
            f"Re-run {suite_a_script} so it writes a current checkpoint, or pass --allow-legacy-suite-a-ckpt to warm-start from it anyway."
        )
        if not allow_legacy:
            raise RuntimeError(msg)
        print(f"  [WARN] {msg} -- continuing because --allow-legacy-suite-a-ckpt was given", flush=True)
    return {"suite_a_ckpt_version": ver, "suite_a_ckpt_fingerprint_sha256": fp, "legacy_allowed": bool(ver < MIN_SUITE_A_CKPT_VERSION)}


def check_suite_a_loader(ckpt_dir: Path, seeds: Iterable[int], *, exact_model: bool) -> None:
    """Refuse Suite A checkpoints made with the other setting of ``experiment.exact_model`` than this run.

    The grafts, gates and steering gains of a checkpoint were fitted to the model that Suite A loaded. A checkpoint that
    does not exist is reported where it is read.
    """
    paths = [Path(ckpt_dir) / f"seed_{int(s)}.pt" for s in dict.fromkeys(seeds)]
    other = []
    for path in filter(Path.exists, paths):
        settings = _fingerprint_settings(torch.load(path, map_location="cpu", weights_only=False).get("fingerprint"))
        if bool((settings.get("protocol") or {}).get("exact_model", False)) != bool(exact_model):
            other.append(path.name)
    if other:
        raise ValueError(
            f"the Suite A checkpoints {', '.join(other)} were made with experiment.exact_model: {str(not exact_model).lower()}, this run has {str(bool(exact_model)).lower()}; "
            "run Suite A with the same setting and name its folder in experiment.suite_a_checkpoints_dir"
        )


# ---------------------------------------------------------------------------
# 10. P3-H4 scoring (decision 12a)
# ---------------------------------------------------------------------------

H4_THRESHOLDS: dict[str, float] = {
    "port_atol": 1.0e-5,
    "go_ratio_vs_dense": 5.0,
    "go_step1_awaken": 0.90,
    "go_adam_over_sgd": 3.0,
    "go_incompat_over_compat": 3.0,
    "kill_ratio_vs_dense_ufr": 2.0,
    "kill_adam_over_sgd": 1.5,
    # Not in the registered plan: the floor below which Sparse-DAG "stays low" on the incompatible control.
    # 2.0 is the value the Gemma-2 script used; the author should confirm it.
    "kill_incompat_floor": 2.0,
    "win_fraction": 0.8,
    "kill_win_fraction_h5": 0.6,
}
_EPS_KL = 1.0e-12

H4_ARCHS: tuple[str, ...] = ("sparse_dag_ufr", "dense_ufr_x", "random_sparse_mask", "dense_mlp_1216")
# The registered P3-H4 row compares forgetting "at matched target CE drop". Each ratio divides the first run by the second
# (edit, optimizer, architecture).
_SPARSE_RUN = ("compatible", "adam", "sparse_dag_ufr")
H4_MATCHED_PAIRS: dict[str, tuple[tuple[str, str, str], tuple[str, str, str]]] = {
    "dense_ufr_x": (("compatible", "adam", "dense_ufr_x"), _SPARSE_RUN),
    "dense_mlp_1216": (("compatible", "adam", "dense_mlp_1216"), _SPARSE_RUN),
    "random_sparse_mask": (("compatible", "adam", "random_sparse_mask"), _SPARSE_RUN),
    "adam_over_sgd": (("compatible", "adam", "dense_ufr_x"), ("compatible", "sgd", "dense_ufr_x")),
    "incompat_over_compat": (("incompatible", "adam", "sparse_dag_ufr"), _SPARSE_RUN),
}
H4_MATCHED_KILLS: tuple[str, ...] = (
    "sparse_fails_2x_vs_dense_ufr_adam", "sparse_fails_to_beat_random_sparse_mask", "adam_fails_1_5x_sgd_dense_ufr", "sparse_stays_low_on_incompat",
)
# Both runs of a ratio are read at this share of the smaller fitted CE drop, which must be at least this many times the
# scatter of the logged drops about their fit. Chosen on toy curves with known ratios before any curve was logged.
MATCHED_GAIN_SHARE = 0.75
MATCHED_GAIN_MIN_SNR = 5.0
MATCHED_GAIN_MIN_POINTS = 11  # a few noisy readings are often monotone by chance and then leave no scatter
# Descriptive marks, set on 2026-12-24 before the reruns with curves and with the rewired control; no verdict reads them.
# A graft that keeps less of its lift on the untouched skills has mostly switched itself off, and its forgetting KL is
# then the size of its own first effect. A control that fits the evolved graph worse starts with a smaller effect.
RETAINED_LIFT_SHARE = 0.5
# KL in nats that bfloat16 rounding alone gives an edit of the residual stream, whatever its size: the plateau of the
# static arms of Suite A at small strength. A ratio with a smaller denominator is no measurement.
BF16_KL_FLOOR: dict[str, float] = {"gemma2_2b": 4.0e-4, "gemma3_1b": 6.3e-4}
CONTROL_FIT_R2_MIN = 0.8


# Per-step curves that a Suite B1 record keeps.
B1_CURVE_KEYS: tuple[str, ...] = ("curve_steps", "forget_kl_curve", "ce_drop_curve", "untouched_lift_curve", "target_nll_per_prompt_curve")


def per_prompt_nll(logits: torch.Tensor, target_ids: torch.Tensor, valid: torch.Tensor) -> list[float]:
    """Mean NLL of the target tokens of every prompt; ``logits`` is ``(B, k, V)``, the other two are ``(B, k)``."""
    lp = F.log_softmax(logits.detach().float(), dim=-1).gather(-1, target_ids.to(logits.device).long().unsqueeze(-1)).squeeze(-1)  # (B, k)
    m = valid.to(logits.device).float()
    return [float(v) for v in -(lp * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)]


def h4_needs_curve(regime: str, optimizer: str, arch: str) -> bool:
    """Whether a ratio of P3-H4 (``H4_MATCHED_PAIRS``) reads the per-step curves of this Suite B1 run."""
    return any((regime, optimizer, arch) in pair for pair in H4_MATCHED_PAIRS.values())


def repo_rel_posix(path: Path, root: Path) -> str:
    """Path for logs and records: relative to the checkout ``root``; elsewhere its last three parts without the place on disk."""
    p, r = path.resolve(), root.resolve()
    return p.relative_to(r).as_posix() if p.is_relative_to(r) else "/".join(("...", *p.parts[-3:]))


def refuse_to_replace(paths: Iterable[Path], overwrite: bool) -> None:
    """Stop before stored seed files are computed again and written over, unless the caller asked for that."""
    held = sorted({str(p) for p in paths if p.exists()})
    if held and not overwrite:
        raise SystemExit("stored files would be replaced:\n  " + "\n  ".join(held) + "\nchoose another output folder, or pass --overwrite-stored")


def seeds_needed(n: int, fraction: float) -> int:
    """Smallest seed count meeting ``fraction`` of ``n`` (4 of 5 at 0.8, 3 of 5 at 0.6)."""
    return max(1, int(math.ceil(float(fraction) * int(n) - 1e-9)))


def h4_seed_inputs(cells: Mapping[str, Mapping[str, Any]], *, port_max_diff: float) -> dict[str, Any]:
    """Per-seed H4 inputs from one dormancy cell's records keyed ``regime__optimizer__arch``.

    Each record must carry ``untouched_forgetting_kl`` and ``probe_ce_drop`` (the drop on training prompts at the end,
    descriptive); the Adam and SGD ``dense_ufr_x`` records must carry ``step1_awakening`` with
    ``row_j_off_awaken_frac``. The records of ``H4_MATCHED_PAIRS`` need ``forget_kl_curve`` and ``ce_drop_curve`` for a
    verdict; runs before protocol v2 have none, and runs of v2 only those of the compatible Adam edits.
    """
    out: dict[str, Any] = {"port_max_diff": float(port_max_diff), "fkl": {}, "ce_drop": {}, "curves": {}, "t0_kl_to_base": {}, "untouched_lift": {}}
    for k, rec in cells.items():
        ends = [rec.get(g2, rec.get(g3)) for g2, g3 in (("untouched_lift_t0", "untouched_pre_lift"), ("untouched_lift_after", "untouched_post_lift"))]
        out["untouched_lift"][k] = None if None in ends else [float(v) for v in ends]  # before and after the edit
        out["t0_kl_to_base"][k] = rec.get("untouched_t0_kl_to_base")  # absent before protocol v3
        out["fkl"][k] = float(rec["untouched_forgetting_kl"])
        out["ce_drop"][k] = float(rec.get("probe_ce_drop", rec.get("ce_drop", math.nan)))
        if rec.get("forget_kl_curve") is not None and rec.get("ce_drop_curve") is not None:
            out["curves"][k] = {
                name: [math.nan if v is None else float(v) for v in rec[f"{name}_curve"]]
                for name in ("forget_kl", "ce_drop", "untouched_lift") if rec.get(f"{name}_curve") is not None
            }
            if rec.get("target_nll_per_prompt_curve") is not None:
                out["curves"][k]["target_nll_per_prompt"] = [[float(v) for v in row] for row in rec["target_nll_per_prompt_curve"]]
    for opt in ("adam", "sgd"):
        aw = (cells.get(b1_cell_key("compatible", opt, "dense_ufr_x"), {}) or {}).get("step1_awakening", {}) or {}
        out[f"step1_row_j_awaken_{opt}"] = float(aw.get("row_j_off_awaken_frac", math.nan))
        out[f"step1_all_rows_awaken_{opt}"] = float(aw.get("all_rows_off_awaken_frac", math.nan))
    return out


def _ratio(num: float, den: float) -> float:
    """Ratio with the denominator kept above ``_EPS_KL``; NaN, which meets no bar, when either value is not finite."""
    a, b = float(num), float(den)
    return a / max(_EPS_KL, b) if math.isfinite(a) and math.isfinite(b) else math.nan


def _log_paired(num: Sequence[float], den: Sequence[float]) -> dict[str, Any]:
    """Paired test on $\\log$ forgetting KL: ``a = log(num)``, ``b = log(den)``, higher ``a`` is the predicted direction.

    A seed on which either value is not finite is left out and counted in ``n_not_finite``.
    """
    pairs = [(float(x), float(y)) for x, y in zip(num, den) if math.isfinite(float(x)) and math.isfinite(float(y))]
    a, b = ([math.log(max(_EPS_KL, v)) for v in col] for col in (zip(*pairs) if pairs else ((), ())))
    if not pairs:
        return {"n": 0, "n_not_finite": len(num)}
    res = dict(paired_comparison(a, b, higher_is_better=True))
    res["n_not_finite"] = len(num) - len(pairs)
    res["statistic"] = "log(numerator forgetting KL) - log(Sparse-DAG or denominator forgetting KL)"
    return res


def _isotonic(values: Sequence[float]) -> list[float]:
    """Least-squares nondecreasing fit of a sequence (pool adjacent violators)."""
    blocks: list[list[float]] = []  # [mean, length]
    for v in values:
        blocks.append([float(v), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m, n = blocks.pop()
            blocks[-1] = [(blocks[-1][0] * blocks[-1][1] + m * n) / (blocks[-1][1] + n), blocks[-1][1] + n]
    return [m for m, n in blocks for _ in range(int(n))]


def _gain_curve(seed_inputs: Mapping[str, Any], key: str) -> dict[str, Any]:
    r"""One run at its logged steps: target CE drop and its fit, $\sqrt{\mathrm{KL}}$ and lift on untouched skills.

    The drop comes from 16 held-out prompts and fluctuates from step to step, whereas the KL is almost free of noise.
    The drop is therefore replaced by its isotonic fit in the step.
    """
    cv = seed_inputs["curves"][key]
    lifts = cv.get("untouched_lift") or [math.nan] * len(cv["ce_drop"])
    pts = [(c, math.sqrt(f), u) for c, f, u in zip(cv["ce_drop"], cv["forget_kl"], lifts) if math.isfinite(c) and f >= 0.0]
    return {"drop": [c for c, _, _ in pts], "gain": _isotonic([c for c, _, _ in pts]), "root_kl": [r for _, r, _ in pts], "lift": [u for _, _, u in pts]}


def _scatter(run: Mapping[str, Any], up_to: float) -> float:
    """Root mean square of the logged drops about their fit, over the steps at which the fit is at most ``up_to``."""
    left = [(c - g) ** 2 for c, g in zip(run["drop"], run["gain"]) if g <= up_to]
    return math.sqrt(sum(left) / len(left)) if left else math.nan


def _final_drop_over_prompts(seed_inputs: Mapping[str, Any], key: str) -> list[float] | None:
    """Mean and standard error over the held-out prompts of the CE drop at the last logged step; ``None`` if not logged."""
    prompts = seed_inputs["curves"][key].get("target_nll_per_prompt")
    if not prompts or len(prompts[0]) < 2:
        return None
    d = [a - b for a, b in zip(prompts[0], prompts[-1])]
    mean = sum(d) / len(d)
    return [mean, math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))]


def _read_at_gain(run: Mapping[str, Any], gain: float) -> tuple[float, float]:
    r"""Forgetting KL, and share of the starting lift kept, where the fitted drop first reaches ``gain``.

    Both are interpolated between the two logged steps around it, the KL linearly in its square root: for a small edit
    $\delta$ the KL grows like $\delta^2$ and the CE drop like $\delta$, so a chord in the KL itself would overstate it.
    """
    i = next(j for j, g in enumerate(run["gain"]) if g >= gain)
    if i == 0:
        return math.nan, math.nan
    g0, g1 = run["gain"][i - 1], run["gain"][i]
    w = (gain - g0) / (g1 - g0)
    root = run["root_kl"][i - 1] + w * (run["root_kl"][i] - run["root_kl"][i - 1])
    lift = run["lift"][i - 1] + w * (run["lift"][i] - run["lift"][i - 1])
    return root**2, (lift / run["lift"][0] if run["lift"][0] > 0.0 else math.nan)


def _matched_ce(per_seed: Sequence[Mapping[str, Any]], key_num: str, key_den: str) -> dict[str, Any]:
    r"""Forgetting KL of one run over that of another per seed, both at one target CE drop.

    With $\hat c_a, \hat c_b$ the fitted drops at the end of the two runs, both are read at
    $d = \mathrm{MATCHED\_GAIN\_SHARE} \cdot \min(\hat c_a, \hat c_b)$. A seed has no ratio (``None``) unless both runs have
    ``MATCHED_GAIN_MIN_POINTS`` logged points and $d$ is positive and at least ``MATCHED_GAIN_MIN_SNR`` times the larger
    scatter of the two runs, taken where their fits are at most $2d$, since what a run does far above $d$ does not enter
    its reading: an edit that did not measurably move its target forgets little by construction. Reading at the largest
    single drop of the weaker run instead would take that run at its luckiest step and make the other forget more. The
    scatter measures noise from step to step; a slow drift of the drop is taken for learning, so the standard error of
    the final drop over the prompts is reported beside it.
    """
    if any(key not in s.get("curves", {}) for s in per_seed for key in (key_num, key_den)):
        return {"possible": False, "reason": "per-step forgetting-KL and CE-drop curves were not logged; CE drops are reported beside the ratios"}
    out: dict[str, list[Any]] = {k: [] for k in ("ratio_at_matched_ce_drop_per_seed", "matched_ce_drop_per_seed", "fitted_ce_drops_per_seed", "scatter_per_seed", "untouched_lift_kept_per_seed", "final_drop_and_se_over_prompts_per_seed")}
    for s in per_seed:
        runs = [_gain_curve(s, key) for key in (key_num, key_den)]
        reach = [r["gain"][-1] if r["gain"] else math.nan for r in runs]
        d = MATCHED_GAIN_SHARE * min(reach) if all(math.isfinite(v) for v in reach) else math.nan
        scatter = max(_scatter(r, 2.0 * d) for r in runs) if d > 0.0 else math.nan
        enough = all(len(r["gain"]) >= MATCHED_GAIN_MIN_POINTS for r in runs)
        readable = enough and math.isfinite(scatter) and d >= MATCHED_GAIN_MIN_SNR * scatter
        read = [_read_at_gain(r, d) for r in runs] if readable else [(math.nan, math.nan)] * 2
        ratio = _ratio(read[0][0], read[1][0]) if all(math.isfinite(kl) for kl, _ in read) else None
        out["ratio_at_matched_ce_drop_per_seed"].append(ratio)
        out["matched_ce_drop_per_seed"].append(d if ratio is not None else None)
        out["fitted_ce_drops_per_seed"].append([v if math.isfinite(v) else None for v in reach])
        out["scatter_per_seed"].append(scatter if math.isfinite(scatter) else None)
        out["final_drop_and_se_over_prompts_per_seed"].append([_final_drop_over_prompts(s, key) for key in (key_num, key_den)])
        out["untouched_lift_kept_per_seed"].append([kept if math.isfinite(kept) else None for _, kept in read])
    return {"possible": True, **out}


def lift_kept(ends: Sequence[float] | None) -> float | None:
    """Share of the lift on the untouched skills that is left after an edit; ``None`` when there was none to keep."""
    return float(ends[1]) / float(ends[0]) if ends and float(ends[0]) > 0.0 else None


def _meets_bar(passes: int, unmatched: int, need: int) -> bool | None:
    """Whether at least ``need`` seeds pass; ``None`` when the seeds without a matched ratio could decide it."""
    if passes >= need:
        return True
    return False if passes + unmatched < need else None


def score_h4_cell(per_seed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Registered P3-H4 checks and kill rules on one dormancy cell; no verdict string (see ``score_p3_h4``).

    Every ratio of ``H4_MATCHED_PAIRS`` uses forgetting at a matched target CE drop (``matched_counts``); a check or
    kill is ``None`` when seeds without a matched ratio could decide it. ``counts``, ``kills_at_end_of_training`` and the
    ratios under ``per_seed`` compare the ends of training, whatever was learned until then, and are descriptive.
    """
    n = len(per_seed)
    if n == 0:
        raise ValueError("no seeds")
    need = seeds_needed(n, H4_THRESHOLDS["win_fraction"])
    th = H4_THRESHOLDS
    k = b1_cell_key
    sp, du, dm, rs = (k("compatible", "adam", a) for a in ("sparse_dag_ufr", "dense_ufr_x", "dense_mlp_1216", "random_sparse_mask"))
    du_sgd = k("compatible", "sgd", "dense_ufr_x")
    sp_inc = k("incompatible", "adam", "sparse_dag_ufr")

    def col(key: str) -> list[float]:
        return [float(s["fkl"][key]) for s in per_seed]

    r_du = [_ratio(a, b) for a, b in zip(col(du), col(sp))]
    r_dm = [_ratio(a, b) for a, b in zip(col(dm), col(sp))]
    sp_beats_rs = [b < a for a, b in zip(col(rs), col(sp))]
    r_adam_sgd = [_ratio(a, b) for a, b in zip(col(du), col(du_sgd))]
    r_incompat = [_ratio(a, b) for a, b in zip(col(sp_inc), col(sp))]
    aw = [float(s["step1_row_j_awaken_adam"]) for s in per_seed]
    ports = [float(s["port_max_diff"]) for s in per_seed]

    def cnt(xs: Sequence[bool]) -> int:
        return int(sum(1 for x in xs if x))

    counts = {
        "port_ok": cnt([p <= th["port_atol"] for p in ports]),
        "ratio_vs_dense_ufr_ge_5": cnt([r >= th["go_ratio_vs_dense"] for r in r_du]),
        "ratio_vs_dense_mlp_ge_5": cnt([r >= th["go_ratio_vs_dense"] for r in r_dm]),
        "beats_random_sparse": cnt(sp_beats_rs),
        "step1_awaken_ge_90pct": cnt([math.isfinite(a) and a >= th["go_step1_awaken"] for a in aw]),
        "adam_over_sgd_ge_3": cnt([r >= th["go_adam_over_sgd"] for r in r_adam_sgd]),
        "incompat_over_compat_ge_3": cnt([r >= th["go_incompat_over_compat"] for r in r_incompat]),
        "ratio_vs_dense_ufr_ge_2": cnt([r >= th["kill_ratio_vs_dense_ufr"] for r in r_du]),
        "adam_over_sgd_ge_1_5": cnt([r >= th["kill_adam_over_sgd"] for r in r_adam_sgd]),
        "incompat_over_compat_ge_floor": cnt([r >= th["kill_incompat_floor"] for r in r_incompat]),
    }

    matched = {name: _matched_ce(per_seed, k(*num), k(*den)) for name, (num, den) in H4_MATCHED_PAIRS.items()}
    m_ratio = {a: (m["ratio_at_matched_ce_drop_per_seed"] if m["possible"] else [None] * n) for a, m in matched.items()}
    unmatched = {a: cnt([r is None for r in rs_a]) for a, rs_a in m_ratio.items()}

    def m_cnt(arch: str, ok: Callable[[float], bool]) -> int:
        return cnt([r is not None and ok(r) for r in m_ratio[arch]])

    matched_counts = {
        "ratio_vs_dense_ufr_ge_5": m_cnt("dense_ufr_x", lambda r: r >= th["go_ratio_vs_dense"]),
        "ratio_vs_dense_mlp_ge_5": m_cnt("dense_mlp_1216", lambda r: r >= th["go_ratio_vs_dense"]),
        "beats_random_sparse": m_cnt("random_sparse_mask", lambda r: r > 1.0),
        "ratio_vs_dense_ufr_ge_2": m_cnt("dense_ufr_x", lambda r: r >= th["kill_ratio_vs_dense_ufr"]),
        "adam_over_sgd_ge_3": m_cnt("adam_over_sgd", lambda r: r >= th["go_adam_over_sgd"]),
        "adam_over_sgd_ge_1_5": m_cnt("adam_over_sgd", lambda r: r >= th["kill_adam_over_sgd"]),
        "incompat_over_compat_ge_3": m_cnt("incompat_over_compat", lambda r: r >= th["go_incompat_over_compat"]),
        "incompat_over_compat_ge_floor": m_cnt("incompat_over_compat", lambda r: r >= th["kill_incompat_floor"]),
    }

    def missed(count: str, pair: str) -> bool | None:
        met = _meets_bar(matched_counts[count], unmatched[pair], need)
        return None if met is None else not met

    beats_2x = _meets_bar(matched_counts["ratio_vs_dense_ufr_ge_2"], unmatched["dense_ufr_x"], need)
    beats_rs = _meets_bar(matched_counts["beats_random_sparse"], unmatched["random_sparse_mask"], need)
    checks: dict[str, bool | None] = {
        "lossless_port_le_1e5_all_seeds": counts["port_ok"] == n,
        "sparse_5x_below_dense_ufr_adam": _meets_bar(matched_counts["ratio_vs_dense_ufr_ge_5"], unmatched["dense_ufr_x"], need),
        "sparse_5x_below_dense_mlp_adam": _meets_bar(matched_counts["ratio_vs_dense_mlp_ge_5"], unmatched["dense_mlp_1216"], need),
        "sparse_beats_random_sparse_mask": beats_rs,
        "adam_step1_awakens_ge_90pct_dense_ufr": counts["step1_awaken_ge_90pct"] >= need,
        "adam_forgets_3x_sgd_dense_ufr": _meets_bar(matched_counts["adam_over_sgd_ge_3"], unmatched["adam_over_sgd"], need),
        "incompat_raises_sparse_forgetting_3x": _meets_bar(matched_counts["incompat_over_compat_ge_3"], unmatched["incompat_over_compat"], need),
    }
    kills: dict[str, bool | None] = {
        "sparse_fails_2x_vs_dense_ufr_adam": None if beats_2x is None else not beats_2x,
        "sparse_fails_to_beat_random_sparse_mask": None if beats_rs is None else not beats_rs,
        "adam_fails_1_5x_sgd_dense_ufr": missed("adam_over_sgd_ge_1_5", "adam_over_sgd"),
        "sparse_stays_low_on_incompat": missed("incompat_over_compat_ge_floor", "incompat_over_compat"),
    }
    lift_of = {key: [(s.get("untouched_lift") or {}).get(key) for s in per_seed] for key in dict.fromkeys(k(*run) for pair in H4_MATCHED_PAIRS.values() for run in pair)}
    # Seeds on which both runs of a ratio still act on the untouched skills at the end of training (None: lift not stored).
    both_kept = {
        name: None if any(None in lift_of[k(*run)] for run in pair)
        else [all((lift_kept(lift_of[k(*run)][i]) or 0.0) >= RETAINED_LIFT_SHARE for run in pair) for i in range(n)]
        for name, pair in H4_MATCHED_PAIRS.items()
    }
    kills_at_end = {
        "sparse_fails_2x_vs_dense_ufr_adam": counts["ratio_vs_dense_ufr_ge_2"] < need,
        "sparse_fails_to_beat_random_sparse_mask": counts["beats_random_sparse"] < need,
        "adam_fails_1_5x_sgd_dense_ufr": counts["adam_over_sgd_ge_1_5"] < need,
        "sparse_stays_low_on_incompat": counts["incompat_over_compat_ge_floor"] < need,
    }
    return {
        "n_seeds": n,
        "seeds_needed": need,
        "counts": counts,
        "matched_counts": matched_counts,
        "unmatched_seeds": unmatched,
        "checks": checks,
        "kills": kills,
        "kills_at_end_of_training": kills_at_end,
        "all_go": all(v is True for v in checks.values()),
        "any_kill": any(v is True for v in kills.values()),
        "per_seed": {
            "port_max_diff": ports,
            "ratio_dense_ufr_over_sparse_adam": r_du,
            "ratio_dense_mlp_1216_over_sparse_adam": r_dm,
            "sparse_below_random_sparse_adam": sp_beats_rs,
            "ratio_dense_ufr_adam_over_sgd": r_adam_sgd,
            "ratio_sparse_incompat_over_compat_adam": r_incompat,
            "step1_row_j_awaken_dense_ufr_adam": aw,
            "step1_all_rows_awaken_dense_ufr_adam": [float(s["step1_all_rows_awaken_adam"]) for s in per_seed],
            "untouched_t0_kl_to_base": {key: [s.get("t0_kl_to_base", {}).get(key) for s in per_seed] for key in (sp, du, dm, rs)},
            "untouched_forgetting_kl": {key: col(key) for key in lift_of},
            "untouched_lift_before_after": lift_of,
            "both_runs_keep_lift": both_kept,
            "ce_drop": {key: [float(s["ce_drop"].get(key, math.nan)) for s in per_seed] for key in (sp, du, dm, rs, du_sgd, sp_inc)},
        },
        "paired_log_ratio_tests": {
            "dense_ufr_over_sparse_adam": _log_paired(col(du), col(sp)),
            "dense_mlp_1216_over_sparse_adam": _log_paired(col(dm), col(sp)),
            "random_sparse_over_sparse_adam": _log_paired(col(rs), col(sp)),
            "dense_ufr_adam_over_sgd": _log_paired(col(du), col(du_sgd)),
            "sparse_incompat_over_compat_adam": _log_paired(col(sp_inc), col(sp)),
        },
        "matched_ce_drop": {
            "dense_ufr_over_sparse_adam": matched["dense_ufr_x"],
            "dense_mlp_1216_over_sparse_adam": matched["dense_mlp_1216"],
            "random_sparse_over_sparse_adam": matched["random_sparse_mask"],
            "dense_ufr_adam_over_sgd": matched["adam_over_sgd"],
            "sparse_incompat_over_compat_adam": matched["incompat_over_compat"],
        },
        "thresholds": dict(H4_THRESHOLDS),
    }


VERDICT_GO = "GO"
VERDICT_PARTIAL = "PARTIAL"
VERDICT_NOGO = "NO-GO (REFUTED)"
VERDICT_REFUSED = "NO VERDICT (headline_dormancy_cell undecided)"
VERDICT_NOT_MATCHED = "NO VERDICT (forgetting not comparable at a matched target CE drop)"


def score_p3_h4(per_seed_by_cell: Mapping[str, Sequence[Mapping[str, Any]]], *, headline_cell: Any) -> dict[str, Any]:
    """P3-H4 over all dormancy cells; the verdict comes from the pre-specified headline cell only.

    NO-GO when any registered kill rule fires; otherwise GO when every registered check holds; PARTIAL otherwise.
    With the headline ``"undecided"`` the function scores every cell's checks but refuses a verdict. While no kill rule
    fires it also refuses when the comparisons at matched target CE drop are missing: no logged curves, or no measurable
    drop on seeds that could decide them. A NO-GO names the comparisons that stayed open in ``not_matched``.
    """
    head = resolve_headline_cell(headline_cell)
    cells = {name: score_h4_cell(ps) for name, ps in per_seed_by_cell.items()}
    out: dict[str, Any] = {"headline_dormancy_cell": head, "cells": cells, "protocol_version": PROTOCOL_VERSION}
    if head == HEADLINE_UNDECIDED:
        out.update(
            {
                "verdict": VERDICT_REFUSED,
                "verdict_refused": True,
                "reason": "suite_b1.headline_dormancy_cell is 'undecided'; the author fixes it from Theorem 4 before results are read. "
                "Per-cell checks are reported for description only.",
            }
        )
        return out
    if head not in cells:
        raise ValueError(f"headline cell {head!r} was not run; cells present: {sorted(cells)}")
    hc = cells[head]
    matched_kills = [hc["kills"][name] for name in H4_MATCHED_KILLS]
    go_open = None in hc["checks"].values() and False not in hc["checks"].values() and not hc["any_kill"]
    out.update({"checks": hc["checks"], "kills": hc["kills"], "not_matched": [n for n, v in zip(H4_MATCHED_KILLS, matched_kills) if v is None]})
    if not hc["any_kill"] and (None in matched_kills or go_open):
        missing = next((m["reason"] for m in hc["matched_ce_drop"].values() if not m["possible"]), None)
        out.update(
            {
                "verdict": VERDICT_NOT_MATCHED,
                "verdict_refused": True,
                "reason": missing or f"no measurable target CE drop on seeds that could decide the bar (unmatched seeds {hc['unmatched_seeds']})",
            }
        )
        return out
    verdict = VERDICT_NOGO if hc["any_kill"] else (VERDICT_GO if hc["all_go"] else VERDICT_PARTIAL)
    out.update({"verdict": verdict, "verdict_refused": False})
    return out


# ---------------------------------------------------------------------------
# 11. P3-H5 scoring (decision 12b)
# ---------------------------------------------------------------------------

H5_PRIMARY_ARM = "ufr_efe_graft_adam"
H5_DESCRIPTIVE_ARMS: tuple[str, ...] = ("ufr_efe_graft_sgd",)
H5_COMPARATORS: tuple[str, ...] = ("continual_lora_qv", "continual_olora_qv", "loreft_r4", "loreft_r1", "dense_mlp_1216")
H5_ACC_REFS: tuple[str, ...] = ("loreft_r4", "loreft_r1", "continual_olora_qv")
H5_KILL_DOMINATORS: tuple[str, ...] = ("loreft_r4", "loreft_r1", "continual_olora_qv")
# Dominators whose stage 2 sweep points are used. ``loreft_r1`` is not in the B2 sweep baselines of either script,
# so it is always compared at its trained point (audit P3-8); adding it here requires sweeping it too.
H5_SWEPT_DOMINATORS: tuple[str, ...] = ("loreft_r4", "continual_olora_qv")
H5_THRESHOLDS: dict[str, float] = {
    "go_acc_ratio": 0.90,
    "kill_acc_ratio": 0.80,
    "go_max_wiki_ppl": 1.05,
    "kill_wiki_ppl": 1.10,
    "me_ppl_collapse": 1.0e3,
    "integrity_tolerance": 1.0e-6,
    "win_fraction": 0.8,
    "kill_win_fraction": 0.6,
}
H5_FIELDS: tuple[str, ...] = ("cur_top1_t1_t6", "cur_lift_t1_t6", "bwt_top1_incl_t0", "wiki_kl_t6", "max_wiki_ppl_ratio_t1_t6", "min_integrity_delta_t1_t6")


def _arm_cols(arms: Mapping[str, Sequence[Mapping[str, Any]]], arm: str) -> dict[str, list[float]]:
    return {f: [float(s[f]) for s in arms[arm]] for f in H5_FIELDS}


def _point_dominates(pt: Mapping[str, Any], *, lift: float, bwt: float, kl: float) -> bool | None:
    """Whether one achieved sweep point dominates (lift, BWT, KL) jointly; ``None`` when a coordinate is not finite."""
    try:
        p_lift, p_bwt, p_kl = float(pt["lift"]), -float(pt["neg_bwt_top1"]), float(pt["collateral_kl"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (p_lift, p_bwt, p_kl)):
        return None
    return bool(p_lift >= lift and p_bwt >= bwt and p_kl <= kl)


def _matched_dominance(
    sp: Mapping[str, list[float]],
    cmp: Mapping[str, list[float]],
    *,
    sp_lifts: Sequence[float],
    cmp_points_by_seed: Sequence[Sequence[Mapping[str, Any]]] | None,
) -> dict[str, Any]:
    r"""Seeds where the comparator matches or beats Sparse-DAG on current-task lift, BWT and WikiText KL.

    With sweep points (keys ``lift``, ``neg_bwt_top1``, ``collateral_kl``), seed $i$ is dominated when ONE achieved
    operating point $p$ of the comparator satisfies all three conditions at once,
    $\ell_p \ge \ell_{\mathrm{sp},i}$, $\mathrm{BWT}_p \ge \mathrm{BWT}_{\mathrm{sp},i}$ and
    $\mathrm{KL}_p \le \mathrm{KL}_{\mathrm{sp},i}$. Interpolating BWT and KL on two separate one-dimensional
    frontiers could pair coordinates from different runs into a point no run achieves (audit P3-8). A seed with no
    finite sweep point falls back to the trained point and is counted in ``n_trained_point_fallback``.

    Without sweep points (``mode == "trained_point"``) the comparator's trained point must satisfy the same three
    conditions: an adapter that learned less than Sparse-DAG does not dominate it.
    """
    n = len(sp["bwt_top1_incl_t0"])
    dom: list[bool] = []
    dominating: list[list[dict[str, Any]]] = []
    fallback = 0
    for i in range(n):
        s_bwt, s_kl = sp["bwt_top1_incl_t0"][i], sp["wiki_kl_t6"][i]
        if cmp_points_by_seed is not None:
            verdicts = [(pt, _point_dominates(pt, lift=float(sp_lifts[i]), bwt=s_bwt, kl=s_kl)) for pt in cmp_points_by_seed[i]]
            finite = [(pt, v) for pt, v in verdicts if v is not None]
            if finite:
                hits = [pt for pt, v in finite if v]
                dom.append(bool(hits))
                dominating.append([{k: pt.get(k) for k in ("knob", "value", "lift", "neg_bwt_top1", "collateral_kl")} for pt in hits])
                continue
            fallback += 1
        c_lift, c_bwt, c_kl = (float(cmp[f][i]) for f in ("cur_lift_t1_t6", "bwt_top1_incl_t0", "wiki_kl_t6"))
        dom.append(bool(c_lift >= float(sp_lifts[i]) and c_bwt >= s_bwt and c_kl <= s_kl))
        dominating.append([])
    return {
        "dominated_seeds": dom,
        "n_dominated": int(sum(dom)),
        "mode": "matched_current_task_lift" if cmp_points_by_seed is not None else "trained_point",
        "method": (
            "joint dominance at one achieved sweep point with lift >= the Sparse-DAG trained lift"
            if cmp_points_by_seed is not None
            else "trained-point comparison: lift >= the Sparse-DAG trained lift, BWT and T6 WikiText KL no worse"
        ),
        "dominating_points": dominating if cmp_points_by_seed is not None else None,
        "n_trained_point_fallback": int(fallback if cmp_points_by_seed is not None else n),
    }


def score_p3_h5(
    arms_per_seed: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    me_ppl_max_per_seed: Sequence[float] | None,
    b2_dormancy_cell: Any,
    pareto_points_by_arm: Mapping[str, Sequence[Sequence[Mapping[str, Any]]]] | None = None,
    acc_basis: str = "raw",
) -> dict[str, Any]:
    """P3-H5 on the pre-specified Adam Sparse-DAG arm with the registered thresholds; SGD reported without a verdict.

    ``arms_per_seed[arm]`` is a list (one entry per seed, same seed order for every arm) of canonical B2
    summaries (``canonical_b2_arm_summary``). ``me_ppl_max_per_seed`` is the largest ME-PPL over the audited
    generations of the primary arm per seed (or one overall value). ``pareto_points_by_arm[arm]`` (stage 2
    sweep) is a per-seed list of sweep points, used to compare at matched current-task lift.

    The registered criterion divides raw top-1 accuracies, so an arm that leaves the model as it is can meet it. Beside
    it, ``gain_ratio_per_seed`` and ``mean_gain_ratio`` divide the gains above the unedited model (``None`` without a
    ``no_adapter`` arm or when the reference gains nothing), and a seed whose mean lift over the unedited model on
    T1..T6 is not positive never counts as confirmation.

    ``acc_basis``: ``"raw"`` (registered) holds the 90%/80% bars against the raw accuracies;
    ``"gain_above_unedited"`` holds them against the gains above the ``no_adapter`` arm (a reference that gains nothing
    leaves no bar to fail).
    """
    if acc_basis not in ("raw", "gain_above_unedited"):
        raise ValueError(f"h5_acc_basis must be 'raw' or 'gain_above_unedited', got {acc_basis!r}")
    if acc_basis != "raw" and NO_ADAPTER_ARM not in arms_per_seed:
        raise ValueError("h5_acc_basis 'gain_above_unedited' needs the no_adapter arm")
    if resolve_headline_cell(b2_dormancy_cell) == HEADLINE_UNDECIDED:
        return {"verdict": VERDICT_REFUSED, "verdict_refused": True, "reason": "Suite B2 has no headline dormancy cell"}
    if H5_PRIMARY_ARM not in arms_per_seed:
        raise ValueError(f"missing primary arm {H5_PRIMARY_ARM}")
    th = H5_THRESHOLDS
    sp = _arm_cols(arms_per_seed, H5_PRIMARY_ARM)
    n = len(sp["cur_top1_t1_t6"])
    need = seeds_needed(n, th["win_fraction"])
    need_kill = seeds_needed(n, th["kill_win_fraction"])
    comps = [c for c in H5_COMPARATORS if c in arms_per_seed]
    missing = [c for c in H5_COMPARATORS if c not in arms_per_seed]
    refs = [c for c in H5_ACC_REFS if c in arms_per_seed]
    cols = {c: _arm_cols(arms_per_seed, c) for c in set(comps) | set(refs)}

    acc_ratio = {r: [sp["cur_top1_t1_t6"][i] / max(1e-12, cols[r]["cur_top1_t1_t6"][i]) for i in range(n)] for r in refs}
    floor = [float(s["cur_top1_t1_t6"]) for s in arms_per_seed[NO_ADAPTER_ARM]] if NO_ADAPTER_ARM in arms_per_seed else None

    def _gain_ratio(num: float, ref: float, base: float) -> float | None:
        return (num - base) / (ref - base) if ref > base else None

    gain_ratio = {
        r: [None if floor is None else _gain_ratio(sp["cur_top1_t1_t6"][i], cols[r]["cur_top1_t1_t6"][i], floor[i]) for i in range(n)]
        for r in refs
    }
    seed_gains = [sp["cur_lift_t1_t6"][i] > 0.0 for i in range(n)]
    seed_ok: list[bool] = []
    per_comp: dict[str, Any] = {}
    for c in comps:
        bwt_w = [sp["bwt_top1_incl_t0"][i] > cols[c]["bwt_top1_incl_t0"][i] for i in range(n)]
        kl_w = [sp["wiki_kl_t6"][i] < cols[c]["wiki_kl_t6"][i] for i in range(n)]
        ppl_w = [sp["max_wiki_ppl_ratio_t1_t6"][i] < cols[c]["max_wiki_ppl_ratio_t1_t6"][i] for i in range(n)]
        per_comp[c] = {
            "bwt_wins": int(sum(bwt_w)),
            "wiki_kl_wins": int(sum(kl_w)),
            "max_wiki_ppl_wins": int(sum(ppl_w)),
            "per_seed_all_three": [a and b and d for a, b, d in zip(bwt_w, kl_w, ppl_w)],
            "paired_bwt": paired_comparison(sp["bwt_top1_incl_t0"], cols[c]["bwt_top1_incl_t0"], higher_is_better=True),
            "paired_wiki_kl": paired_comparison(sp["wiki_kl_t6"], cols[c]["wiki_kl_t6"], higher_is_better=False),
        }
    bar = acc_ratio if acc_basis == "raw" else {r: [math.inf if g is None else g for g in v] for r, v in gain_ratio.items()}
    for i in range(n):
        ok = all(bar[r][i] >= th["go_acc_ratio"] for r in refs)
        ok = ok and all(per_comp[c]["per_seed_all_three"][i] for c in comps)
        ok = ok and sp["max_wiki_ppl_ratio_t1_t6"][i] <= th["go_max_wiki_ppl"]
        seed_ok.append(bool(ok and seed_gains[i]))

    me_vals = [float(x) for x in (me_ppl_max_per_seed or [])]
    me_ok = bool(me_vals) and all(math.isfinite(v) and v < th["me_ppl_collapse"] for v in me_vals)
    integ_ok = all(v >= -th["integrity_tolerance"] for v in sp["min_integrity_delta_t1_t6"])
    checks = {
        "per_seed_conjunction_ge_need": int(sum(seed_ok)) >= need,
        "all_comparators_present": not missing,
        "zero_me_ppl_collapse": me_ok,
        "zero_integrity_drop_all_steps": bool(integ_ok),
    }

    sp_lifts = sp["cur_lift_t1_t6"]
    dominance = {
        c: _matched_dominance(
            sp,
            cols[c],
            sp_lifts=sp_lifts,
            cmp_points_by_seed=((pareto_points_by_arm or {}).get(c) if c in H5_SWEPT_DOMINATORS else None),
        )
        for c in H5_KILL_DOMINATORS
        if c in cols
    }
    mean_acc_ratio = {
        r: float(np.mean(sp["cur_top1_t1_t6"])) / max(1e-12, float(np.mean(cols[r]["cur_top1_t1_t6"]))) for r in refs
    }
    mean_gain_ratio = {
        r: None if floor is None else _gain_ratio(*(float(np.mean(x)) for x in (sp["cur_top1_t1_t6"], cols[r]["cur_top1_t1_t6"], floor)))
        for r in refs
    }
    mean_max_ppl = float(np.mean(sp["max_wiki_ppl_ratio_t1_t6"]))
    kills = {
        "loreft_or_olora_dominates_ge_kill_bar": any(d["n_dominated"] >= need_kill for d in dominance.values()),
        "acc_below_80pct_of_loreft_or_olora": any(
            v is not None and v < th["kill_acc_ratio"] for v in (mean_acc_ratio if acc_basis == "raw" else mean_gain_ratio).values()
        ),
        "wiki_ppl_collapse_gt_10pct": mean_max_ppl > th["kill_wiki_ppl"],
    }
    all_go = bool(all(checks.values()))
    any_kill = bool(any(kills.values()))
    verdict = VERDICT_NOGO if any_kill else (VERDICT_GO if all_go else VERDICT_PARTIAL)  # a kill rule overrides GO

    descriptive: dict[str, Any] = {}
    for arm in H5_DESCRIPTIVE_ARMS:
        if arm in arms_per_seed:
            d = _arm_cols(arms_per_seed, arm)
            descriptive[arm] = {
                "verdict": "DESCRIPTIVE (no verdict; P3-H5 is scored on the Adam arm only)",
                "acc_ratio_per_seed": {r: [d["cur_top1_t1_t6"][i] / max(1e-12, cols[r]["cur_top1_t1_t6"][i]) for i in range(n)] for r in refs},
                "per_seed": d,
            }
    return {
        "verdict": verdict,
        "verdict_refused": False,
        "acc_basis": acc_basis,
        "primary_arm": H5_PRIMARY_ARM,
        "b2_dormancy_cell": resolve_headline_cell(b2_dormancy_cell),
        "n_seeds": n,
        "seeds_needed": need,
        "seeds_needed_kill": need_kill,
        "checks": checks,
        "kills": kills,
        "per_seed_conjunction": seed_ok,
        "acc_ratio_per_seed": acc_ratio,
        "mean_acc_ratio": mean_acc_ratio,
        "gain_ratio_per_seed": gain_ratio,
        "mean_gain_ratio": mean_gain_ratio,
        "seed_gains_over_unedited": seed_gains,
        "mean_of_max_wiki_ppl": mean_max_ppl,
        "per_comparator": per_comp,
        "dominance": dominance,
        "missing_comparators": missing,
        "me_ppl_max_per_seed": me_vals,
        "primary_per_seed": sp,
        "descriptive_arms": descriptive,
        "thresholds": dict(th),
        "interpretation": {
            "go_conjunction": "per seed: >= 90% of every present LoReFT and O-LoRA current-task top-1, and strictly higher BWT, "
            "strictly lower T6 WikiText KL and strictly lower max WikiText PPL ratio than every comparator, and max PPL ratio <= 1.05 over T1..T6; "
            "a seed without a positive current-task lift over the unedited model never counts",
            "integrity": "zero drop at every step T1..T6 (tolerance 1e-6)",
            "acc_kill": "ratio of seed means (the registered kill gives no seed count)",
            "ppl_kill": "mean over seeds of the per-seed max PPL ratio over T1..T6 (no seed count registered)",
            "matched_accuracy": "dominance kill: for swept dominators (H5_SWEPT_DOMINATORS) with sweep points, one achieved point must "
            "reach at least the Sparse-DAG trained lift and match or beat its BWT and T6 WikiText KL jointly; every other "
            "dominator (loreft_r1, or no sweep) is compared at its trained point under the same three conditions",
        },
        "protocol_version": PROTOCOL_VERSION,
    }


# ---------------------------------------------------------------------------
# 12. Scoring from per-seed payloads (one schema for both scripts)
# ---------------------------------------------------------------------------


def score_h4_from_payloads(b1_payloads: Sequence[Mapping[str, Any]], *, headline_cell: Any) -> dict[str, Any]:
    """P3-H4 from per-seed ``suite_b1`` payloads carrying ``dormancy_cells[cell]["cells"]`` and ``port_max_diff``.

    A payload written before the unified protocol (no ``dormancy_cells``) yields a refused verdict.
    """
    if not b1_payloads or any("dormancy_cells" not in p for p in b1_payloads):
        return {
            "verdict": "NO VERDICT (Suite B1 payload predates the unified protocol)",
            "verdict_refused": True,
            "reason": "re-run Suite B1 with the current script",
            "protocol_version": PROTOCOL_VERSION,
        }
    names = [n for n in b1_payloads[0]["dormancy_cells"] if all(n in p["dormancy_cells"] for p in b1_payloads)]
    per_cell = {
        n: [h4_seed_inputs(p["dormancy_cells"][n]["cells"], port_max_diff=float(p["port_max_diff"])) for p in b1_payloads]
        for n in names
    }
    out = score_p3_h4(per_cell, headline_cell=headline_cell)
    out["n_c1_violations_by_cell"] = {
        n: [int(p["dormancy_cells"][n].get("n_c1_violations_total", 0)) for p in b1_payloads] for n in names
    }
    out["random_sparse_control"] = [dict(p.get("random_sparse_distill") or {}) for p in b1_payloads]
    return out


def pareto_points_per_seed(
    pareto_by_arm: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]] | None, seeds: Sequence[Any]
) -> dict[str, list[list[Mapping[str, Any]]]] | None:
    """Reshape ``{arm: {str(seed): [points]}}`` (stage 2 aggregate) into ``{arm: [points per seed in order]}``."""
    if not pareto_by_arm:
        return None
    out: dict[str, list[list[Mapping[str, Any]]]] = {}
    for arm, by_seed in pareto_by_arm.items():
        if all(str(s) in by_seed for s in seeds) and all(
            all("neg_bwt_top1" in pt for pt in by_seed[str(s)]) for s in seeds
        ):
            out[arm] = [list(by_seed[str(s)]) for s in seeds]
    return out or None


def score_h5_from_payloads(
    b2_payloads: Sequence[Mapping[str, Any]],
    *,
    me_ppl_max_per_seed: Sequence[float] | None,
    pareto_by_arm: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]] | None = None,
    seeds: Sequence[Any] | None = None,
    acc_basis: str = "raw",
) -> dict[str, Any]:
    """P3-H5 from per-seed ``suite_b2`` payloads carrying ``b2_dormancy_cell`` and ``arms[arm]["canonical"]``."""
    if not b2_payloads or any("b2_dormancy_cell" not in p for p in b2_payloads):
        return {
            "verdict": "NO VERDICT (Suite B2 payload predates the unified protocol)",
            "verdict_refused": True,
            "reason": "re-run Suite B2 with the current script",
            "protocol_version": PROTOCOL_VERSION,
        }
    cells = {str(p["b2_dormancy_cell"]) for p in b2_payloads}
    if len(cells) != 1:
        raise ValueError(f"Suite B2 seeds ran different dormancy cells: {sorted(cells)}")
    arms = [a for a in b2_payloads[0]["arms"] if all("canonical" in (p["arms"].get(a) or {}) for p in b2_payloads)]
    arms_per_seed = {a: [p["arms"][a]["canonical"] for p in b2_payloads] for a in arms}
    pts = pareto_points_per_seed(pareto_by_arm, seeds) if seeds is not None else None
    out = score_p3_h5(
        arms_per_seed, me_ppl_max_per_seed=me_ppl_max_per_seed, b2_dormancy_cell=cells.pop(), pareto_points_by_arm=pts, acc_basis=acc_basis
    )
    out["kept_arms"] = [dict(p["kept_arms"]) for p in b2_payloads if p.get("kept_arms")]
    return out


# ---------------------------------------------------------------------------
# 12b. Random sparse-mask T0 distillation data (audit P3-15)
# ---------------------------------------------------------------------------

T0_DISTILL_TOKENS_PER_SKILL = 192
T0_DISTILL_OFF_TOKENS = 512


def stratified_t0_distill_coords(
    u_on: torch.Tensor,
    mask_on: torch.Tensor,
    skill_on: torch.Tensor | Sequence[int],
    u_off: torch.Tensor,
    mask_off: torch.Tensor,
    *,
    seed: int,
    num_skills: int,
    tokens_per_skill: int = T0_DISTILL_TOKENS_PER_SKILL,
    off_tokens: int = T0_DISTILL_OFF_TOKENS,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Distillation inputs for the random sparse-mask control: an equal token slice per skill plus an ``off_dorm`` slice.

    ``u_on`` (B_on, S_on, R) and ``mask_on`` (B_on, S_on) are the on-topic T0 rows and their content masks,
    ``skill_on`` (B_on,) the skill index of each row; ``u_off`` (B_off, S_off, R) and ``mask_off`` the
    off-topic dormancy rows. A prefix of the concatenated skill-major tokens covered only the first skills
    (Gemma-2) or crowded out every off-topic token (Gemma-3), so each skill and the off-topic pool get their
    own budget, drawn with a ``seed``-dependent permutation. Both scripts call this one rule. A stratum with
    fewer tokens than its budget contributes all of them; the counts are returned for logging.

    Returns ``(u_distill, info)``: ``u_distill`` has shape (N, R) with
    N = sum over skills of min(available, tokens_per_skill) + min(available_off, off_tokens).
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    skills_row = torch.as_tensor(skill_on, dtype=torch.long, device=u_on.device).reshape(-1)
    if skills_row.numel() != int(u_on.shape[0]):
        raise ValueError(f"skill_on has {skills_row.numel()} entries for {int(u_on.shape[0])} on-topic rows")
    m_on = mask_on.bool()
    tok_on = u_on[m_on]  # (T_on, R)
    tok_skill = skills_row.unsqueeze(1).expand_as(m_on)[m_on]  # (T_on,)
    parts: list[torch.Tensor] = []
    per_skill: dict[str, int] = {}
    per_skill_available: dict[str, int] = {}
    for k in range(int(num_skills)):
        pool = tok_on[tok_skill == k]
        take = min(int(pool.shape[0]), int(tokens_per_skill))
        per_skill_available[str(k)] = int(pool.shape[0])
        per_skill[str(k)] = int(take)
        if take > 0:
            parts.append(pool[torch.randperm(int(pool.shape[0]), generator=gen)[:take].to(pool.device)])
    tok_off = u_off[mask_off.bool()]  # (T_off, R)
    take_off = min(int(tok_off.shape[0]), int(off_tokens))
    if take_off > 0:
        parts.append(tok_off[torch.randperm(int(tok_off.shape[0]), generator=gen)[:take_off].to(tok_off.device)])
    if not parts:
        raise ValueError("no content tokens available for the T0 distillation data")
    u_distill = torch.cat(parts, dim=0)
    info = {
        "rule": "stratified_per_skill_plus_off_dorm",
        "seed": int(seed),
        "tokens_per_skill_budget": int(tokens_per_skill),
        "off_tokens_budget": int(off_tokens),
        "per_skill_tokens": per_skill,
        "per_skill_available": per_skill_available,
        "off_dorm_tokens": int(take_off),
        "off_dorm_available": int(tok_off.shape[0]),
        "n_tokens": int(u_distill.shape[0]),
    }
    return u_distill, info


def distill_info_log_line(info: Mapping[str, Any]) -> str:
    """One log line with the per-skill and off-topic token counts of ``stratified_t0_distill_coords``."""
    sk = ", ".join(f"S{int(k) + 1}={v}/{info['per_skill_available'][k]}" for k, v in info["per_skill_tokens"].items())
    return (
        f"RandSparse T0 distill data (seed {info['seed']}): {info['n_tokens']} tokens | per skill used/available: {sk} | "
        f"off_dorm {info['off_dorm_tokens']}/{info['off_dorm_available']}"
    )


# ---------------------------------------------------------------------------
# 13. Protocol record
# ---------------------------------------------------------------------------


def protocol_record(
    *,
    b1_steps: int,
    b2_steps_per_task: int,
    b1_dormancy_cells: Sequence[str],
    headline_dormancy_cell: str,
    tau_margin: float,
    leaky_ste_eps: float,
    fp32_head: bool,
    lr_grid_enabled: bool,
    lr_grid_mults: Sequence[float],
    lr_grid_arms: Sequence[str],
    b1_eval_dtype: str = B1_EVAL_DTYPE_DEFAULT,
    b1_curve_every: int = B1_CURVE_EVERY_DEFAULT,
    random_sparse_match: str = RANDOM_SPARSE_MATCH_DEFAULT,
    t0_lora_selection: str = T0_SELECT_VAL,
) -> dict[str, Any]:
    """Settings that define the shared Suite B protocol, stored in summaries and run fingerprints."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "b1_steps": int(b1_steps),
        "b2_steps_per_task": int(b2_steps_per_task),
        "b1_dormancy_cells": list(b1_dormancy_cells),
        "headline_dormancy_cell": resolve_headline_cell(headline_dormancy_cell),
        "tau_margin": float(tau_margin),
        "per_channel_margin": f"clamp(max_off_0 + {PER_CHANNEL_MARGIN_OFFSET}, min=tau_margin, max=tau_gate - {TAU_GATE_HEADROOM})",
        "leaky_ste_eps": float(leaky_ste_eps),
        "grad_clip": GRAD_CLIP_DEFAULT,
        "clip_schedule": "steps 0 and 1 unclipped only while awakening is measured",
        "nonfinite_step_rule": "skip and count on non-finite logits, softcap excess (softcapped models), non-finite loss or gradient norm",
        "ce_drop": f"fixed {CE_PROBE_SIZE}-prompt training-slice probe before and after training",
        "matched_ce_drop": "held-out target prompts at every logged update, in the evaluation of the forgetting KL; isotonic fit in the "
        f"step, read at {MATCHED_GAIN_SHARE} of the smaller final drop, which must be at least {MATCHED_GAIN_MIN_SNR} times the scatter about the fit",
        "guard": guard_policy(fp32_head),
        "b2_lr_grid": {"enabled": bool(lr_grid_enabled), "mults": [float(m) for m in lr_grid_mults], "arms": list(lr_grid_arms), "selection": "ValidationEarlyStopper on each task's val split"},
        "orth_leak_headline": "realized BF16 (h + dh) - h; FP32 design recomputation reported beside it",
        "intruder_coverage": "every adapted layer at every step",
        "min_suite_a_ckpt_version": MIN_SUITE_A_CKPT_VERSION,
        "b1_eval_dtype": str(b1_eval_dtype),
        "b1_curve_every": int(b1_curve_every),
        "random_sparse_match": str(random_sparse_match),
        "t0_lora_selection": str(t0_lora_selection),
    }


def matched_counts_text(h4: Mapping[str, Any]) -> str:
    """The counts that decide the P3-H4 verdict, for the summary row of a report; empty without a scored headline cell."""
    cell = (h4.get("cells") or {}).get(h4.get("headline_dormancy_cell"))
    if not cell:
        return ""
    names = (
        ("ratio_vs_dense_ufr_ge_5", "dense_ufr_x", ">=5x vs Dense UFR+X"), ("ratio_vs_dense_mlp_ge_5", "dense_mlp_1216", ">=5x vs Dense MLP"),
        ("beats_random_sparse", "random_sparse_mask", "beats Random Sparse"), ("adam_over_sgd_ge_3", "adam_over_sgd", "Adam/SGD >=3x"),
        ("incompat_over_compat_ge_3", "incompat_over_compat", "Incompat/Compat >=3x"),
    )
    n, open_seeds = cell["n_seeds"], cell["unmatched_seeds"]
    return " At a matched CE drop, which the verdict reads: " + ", ".join(
        f"{label} `{cell['matched_counts'][count]}/{n}`" + (f" ({open_seeds[pair]} unmatched)" if open_seeds[pair] else "") for count, pair, label in names
    ) + "."


def settings_line(settings: Mapping[str, Any]) -> str:
    """Report line that says whether a run used the registered settings, the corrected ones or some of each."""
    now = {k: settings.get(k) for k in REGISTERED_SETTINGS}
    name = "not recorded" if "not recorded" in now.values() else "registered" if now == REGISTERED_SETTINGS else "corrected" if now == CORRECTED_SETTINGS else "mixed (some registered, some corrected)"
    return f"- Settings: {name}. " + ", ".join(f"`{k} = {v}` (registered `{REGISTERED_SETTINGS[k]}`)" for k, v in now.items()) + "."


def constant_answer_summary(floor_per_task: Sequence[float], unedited_top1: float, top1_by_arm: Mapping[str, float]) -> dict[str, Any]:
    r"""Current-task top-1 of every arm against an answer that ignores the prompt.

    ``floor_per_task`` is ``constant_answer_floor`` on the test splits of $T_1$ to $T_6$, the other values are means over
    these tasks. An arm that learned only the shared opening of a task's answers scores the constant answer, so the gain
    that shows something about the prompts is the one above the better of the two floors.
    """
    floor = sum(floor_per_task) / len(floor_per_task)
    better = max(floor, float(unedited_top1))
    return {
        "per_task": [float(v) for v in floor_per_task], "mean": float(floor), "unedited": float(unedited_top1),
        "gain_above_unedited": {a: float(v) - float(unedited_top1) for a, v in top1_by_arm.items()},
        "gain_above_both_floors": {a: float(v) - better for a, v in top1_by_arm.items()},
    }


def constant_answer_lines(summary: Mapping[str, Any] | None) -> list[str]:
    """Report lines for ``constant_answer_summary``; empty without one."""
    if not summary:
        return []
    return [
        "",
        f"Constant answer: the most frequent training token at each scored position, whatever the prompt, scores a mean top-1 of `{summary['mean']:.3f}` on `T1..T6` ("
        + ", ".join(f"`{v:.3f}`" for v in summary["per_task"]) + f"), the unedited model `{summary['unedited']:.3f}`. "
        "Top-1 of each arm above the unedited model, and above the better of the two: "
        + "; ".join(f"`{a}` `{g:+.3f}`, `{summary['gain_above_both_floors'][a]:+.3f}`" for a, g in summary["gain_above_unedited"].items()) + ".",
    ]


def _lift_lines(cell: Mapping[str, Any], control: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the grafts of one cell still do on the untouched skills after the edit, and how the random sparse control started."""
    ps = cell["per_seed"]
    lift_of = {key: v for key, v in (ps.get("untouched_lift_before_after") or {}).items() if None not in v}
    if not lift_of:
        return []
    share = lambda e: "n/a" if lift_kept(e) is None else f"{lift_kept(e):.0%}"  # noqa: E731
    out = [
        "", "Lift on the untouched skills before and after the edit (headline cell, end of training). Forgetting KL compares a graft with its own start, so a graft that switches itself off scores only the size of its first effect.", "",
        "| Run | Lift before -> after, per seed | Share kept | Forgetting KL |", "| :--- | :--- | :--- | :--- |",
    ]
    for key, ends in lift_of.items():
        out.append(
            f"| `{key}` | {', '.join(f'{b:+.4f} -> {a:+.4f}' for b, a in ends)} | {', '.join(share(e) for e in ends)} | "
            f"{', '.join(f'{v:.2e}' for v in ps['untouched_forgetting_kl'][key])} |"
        )
    kept = {name: v for name, v in ps["both_runs_keep_lift"].items() if v is not None}
    names = {
        "dense_ufr_x": "dense_ufr_over_sparse_adam", "dense_mlp_1216": "dense_mlp_1216_over_sparse_adam", "random_sparse_mask": "random_sparse_over_sparse_adam",
        "adam_over_sgd": "dense_ufr_adam_over_sgd", "incompat_over_compat": "sparse_incompat_over_compat_adam",
    }
    out += [
        "",
        f"Seeds on which both runs of a ratio keep at least {RETAINED_LIFT_SHARE:.0%} of their lift: "
        + ", ".join(f"`{names[name]}` {sum(v)}/{len(v)}" for name, v in kept.items())
        + ". On the other seeds the ratio at the end of training is not defined as a comparison of retention (descriptive; the registered verdict does not use this mark).",
    ]
    sp, rs = (b1_cell_key("compatible", "adam", a) for a in ("sparse_dag_ufr", "random_sparse_mask"))
    if sp in lift_of and rs in lift_of:
        r2 = [c.get("distill_r2") for c in control] if len(control) == len(lift_of[rs]) else []
        poor = [i + 1 for i, v in enumerate(r2) if v is not None and v < CONTROL_FIT_R2_MIN]
        out += [
            "",
            "Random sparse control before the edit: lift on the untouched skills "
            + ", ".join(f"{c[0]:+.4f} (evolved {e[0]:+.4f})" for c, e in zip(lift_of[rs], lift_of[sp]))
            + (
                f"; R2 of its fit below {CONTROL_FIT_R2_MIN:g} on seed number {', '.join(map(str, poor))} of {len(r2)}, where a low forgetting KL of the control says little (descriptive)."
                if poor else "."
            ),
        ]
    return out


def protocol_report_lines(
    h4: Mapping[str, Any], h5: Mapping[str, Any], guard_triggers: Mapping[str, Any] | None, settings: Mapping[str, Any] | None = None
) -> list[str]:
    """Markdown section shared by both reports: per-cell P3-H4 checks, the verdicts, and guard trigger counts.

    ``settings`` are those of the seed files (``settings_of_seed_files``).
    """
    lines = ["", "## Shared Suite B protocol: dormancy cells, verdicts and guard triggers", ""]
    lines.append(f"- Protocol: `{PROTOCOL_VERSION}`; headline dormancy cell `{h4.get('headline_dormancy_cell', 'n/a')}`.")
    if settings:
        lines.append(settings_line(settings))
        if exact := settings.get("exact_model"):
            lines.append(EXACT_MODEL_NOTE if exact is True else f"- `experiment.exact_model`: {exact}.")
    lines.append(f"- P3-H4 verdict: `{h4.get('verdict')}`. P3-H5 verdict (Adam Sparse-DAG arm, pre-specified): `{h5.get('verdict')}`.")
    if h4.get("verdict_refused") and h4.get("reason"):
        lines.append(f"- P3-H4 has no verdict: {h4['reason']}.")
    elif h4.get("not_matched"):
        lines.append(f"- Comparisons of P3-H4 without a matched value on seeds that could decide them, left open by the verdict: {', '.join(h4['not_matched'])}.")
    rsc = [r for r in h4.get("random_sparse_control") or [] if "live_params" in r]
    if rsc:
        lines.append(
            "- Random sparse control, trainable parameters nominal (live: on units with a path to an output) against the evolved graph, per seed: "
            + "; ".join(
                f"`{r['nominal_params']} ({r['live_params']})` vs `{r.get('evolved_nominal_params', 'n/m')} ({r.get('evolved_live_params', 'n/m')})`"
                for r in rsc
            )
            + f"; `match = {rsc[0].get('match')}`."
            + (" R2 of its fit to the evolved graph at the start: " + ", ".join(f"`{r['distill_r2']:.2f}`" for r in rsc) + "." if all("distill_r2" in r for r in rsc) else "")
            + (
                " Share of its live edges that the evolved graph does not have: " + ", ".join(f"`{r['rewired_edge_frac']:.2f}`" for r in rsc)
                + " (sources are exchanged within a layer, which leaves the other edges as they were evolved)."
                if all("rewired_edge_frac" in r for r in rsc) else ""
            )
        )
    if h5.get("mean_gain_ratio"):
        lines.append(
            "- Current-task top-1 of the graft as a share of each reference, raw (registered criterion) and as gain above the unedited model: "
            + "; ".join(
                f"`{r}` `{h5['mean_acc_ratio'][r]:.3f}` and " + ("`not defined`" if g is None else f"`{g:.3f}`") for r, g in h5["mean_gain_ratio"].items()
            )
            + f". Seeds with a positive lift over the unedited model: `{sum(h5['seed_gains_over_unedited'])}/{h5['n_seeds']}`."
            + (" In this run the 90%/80% bars are held against the gains above the unedited model (`suite_b2.h5_acc_basis`)." if h5.get("acc_basis") == "gain_above_unedited" else "")
        )
    lines += dict.fromkeys(  # one line, not one per seed
        f"- Suite B2 arms kept from `{r['source']}` (`{r['source_script_version']}`): {', '.join(r['kept'])}; rerun: {', '.join(r['rerun'])}."
        for r in h5.get("kept_arms") or []
    )
    differ = sorted({k for r in h5.get("kept_arms") or [] for k in r.get("unedited_model_differs") or []})
    if differ:
        lines.append(f"- The unedited model did not score the same in the run of the kept arms and in this one ({', '.join(differ)}), so differences between a kept and a rerun arm contain that offset.")
    if any(r.get("same_unedited_texts") is False for r in h5.get("kept_arms") or []):
        lines.append("- The unedited model did not write the same texts in the two runs; the generations of each arm are compared with those of its own run.")
    cells = h4.get("cells", {}) or {}
    if cells:
        lines += [
            "",
            "| Dormancy cell | Port ok | >=5x vs Dense UFR+X (matched CE drop) | >=5x vs Dense MLP (matched) | beats Random Sparse (matched) | Step-1 awaken >=90% | Adam/SGD >=3x (matched) | Incompat >=3x (matched) | C1 violations (per seed) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        c1 = h4.get("n_c1_violations_by_cell", {}) or {}
        for name, c in cells.items():
            k = c["counts"]
            n = c["n_seeds"]
            mk, un = c["matched_counts"], c["unmatched_seeds"]
            m_du, m_dm, m_rs, m_as, m_ic = (
                f"{mk[key]}/{n}" + (f" ({un[arch]} unmatched)" if un[arch] else "")
                for key, arch in (
                    ("ratio_vs_dense_ufr_ge_5", "dense_ufr_x"),
                    ("ratio_vs_dense_mlp_ge_5", "dense_mlp_1216"),
                    ("beats_random_sparse", "random_sparse_mask"),
                    ("adam_over_sgd_ge_3", "adam_over_sgd"),
                    ("incompat_over_compat_ge_3", "incompat_over_compat"),
                )
            )
            lines.append(
                f"| `{name}` | {k['port_ok']}/{n} | {m_du} | {m_dm} | "
                f"{m_rs} | {k['step1_awaken_ge_90pct']}/{n} | {m_as} | "
                f"{m_ic} | {c1.get(name, 'n/a')} |"
            )
        lines.append("")
        lines.append("Counts are seeds meeting each registered threshold; GO needs every column at the 4/5 bar (port 5/5). Only the headline cell carries the verdict.")
        lines.append(
            f"Matched columns compare forgetting at one target CE drop, {MATCHED_GAIN_SHARE:g} times the smaller of the two final drops after an isotonic fit; drop and forgetting come from "
            f"one evaluation on held-out prompts. A seed is unmatched when that drop is not positive or lies below {MATCHED_GAIN_MIN_SNR:g} times the scatter of the logged drops, or when fewer than {MATCHED_GAIN_MIN_POINTS} points were logged."
        )
        head = cells.get(str(h4.get("headline_dormancy_cell")))
        if head is not None:
            fired = [name for name, v in head["kills_at_end_of_training"].items() if v]
            lines.append("")
            lines.append(f"At the end of training, whatever the edits had learned by then, these kill rules would fire: {', '.join(fired) if fired else 'none'} (descriptive).")
            lines.append(f"The limit of {H4_THRESHOLDS['kill_incompat_floor']:g} behind `sparse_stays_low_on_incompat` is a choice of the scripts; the registered plan names no number for it.")
            shown = {name: m for name, m in head["matched_ce_drop"].items() if m["possible"]}
            if shown:
                show = lambda v, f: "n/a" if v is None or not math.isfinite(v) else format(v, f)  # noqa: E731
                lines += ["", "| Ratio (headline cell), per seed | Matched ratio | Matched CE drop | Final CE drops, fitted | Final CE drops, mean and standard error over prompts | Scatter | Untouched lift kept there |", "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
                for name, m in shown.items():
                    pairs = lambda key, f: ", ".join("/".join(show(v, f) for v in p) for p in m[key])  # noqa: E731, B023
                    ones = lambda key, f: ", ".join(show(v, f) for v in m[key])  # noqa: E731, B023
                    lines.append(
                        f"| `{name}` | {ones('ratio_at_matched_ce_drop_per_seed', '.2f')} | {ones('matched_ce_drop_per_seed', '.4f')} | {pairs('fitted_ce_drops_per_seed', '+.4f')} | "
                        f"{', '.join('/'.join('n/a' if v is None else f'{v[0]:+.4f}±{v[1]:.4f}' for v in p) for p in m['final_drop_and_se_over_prompts_per_seed'])} | "
                        f"{ones('scatter_per_seed', '.4f')} | {pairs('untouched_lift_kept_per_seed', '.0%')} |"
                    )
            off = {key.split("__")[-1]: v for key, v in head["per_seed"]["untouched_t0_kl_to_base"].items() if None not in v}
            if off:
                lines.append("")
                lines.append(
                    "Forgetting KL that a graft would score by switching itself off (KL between the starting graft and the unedited model on the untouched prompts), per seed: "
                    + "; ".join(f"`{a}` " + ", ".join(f"{x:.2e}" for x in v) for a, v in off.items()) + "."
                )
            lines += _lift_lines(head, h4.get("random_sparse_control") or [])
    if guard_triggers:
        lines.append("")
        lines.append(
            "- Guard triggers (one threshold set for both models): "
            + ", ".join(f"`{k}={v}`" for k, v in guard_triggers.items() if k != "reasons")
            + f"; reasons `{dict(guard_triggers.get('reasons', {}) or {})}`."
        )
    return lines


def add_protocol_args(parser: argparse.ArgumentParser) -> None:
    """Shared Suite B protocol flags, identical in the Gemma-2 and Gemma-3 scripts."""
    parser.add_argument("--b1-dormancy-cells", type=str, nargs="+", default=None, choices=list(B1_DORMANCY_CELL_NAMES), help="Decision 10: Suite B1 dormancy cells (YAML suite_b1.dormancy_cells, default all four)")
    parser.add_argument("--headline-dormancy-cell", type=str, default=None, help=f"Decision 10: cell Suite B2 runs and P3-H4 is scored on (YAML suite_b1.headline_dormancy_cell, default {HEADLINE_DORMANCY_CELL_DEFAULT})")
    parser.add_argument("--b2-lr-grid", dest="b2_lr_grid", action="store_true", default=None, help="Baseline tuning: x1/3, x1, x3 lr grid on val for the Suite B2 trained baselines (default on)")
    parser.add_argument("--no-b2-lr-grid", dest="b2_lr_grid", action="store_false")
    parser.add_argument("--b1-eval-dtype", type=str, choices=sorted(B1_EVAL_DTYPES), default=None, help="Suite B1 evaluation model dtype (YAML suite_b1.eval_dtype, default float32; bfloat16 reproduces the registered BF16 evaluation)")
    parser.add_argument("--b1-curve-every", type=int, default=None, help="Log forgetting KL and target CE drop (held-out prompts, evaluation model) every N updates of the B1 runs that P3-H4 compares (YAML suite_b1.curve_every, default 1; 0 logs none, as registered, and leaves P3-H4 without a verdict)")
    parser.add_argument("--random-sparse-match", type=str, choices=RANDOM_SPARSE_MATCHES, default=None, help="Random sparse control: 'trainable' (default) has the evolved graph's trainable and live parameters, 'edges' is the registered arm (YAML suite_b1.random_sparse_match)")
    parser.add_argument("--t0-lora-selection", type=str, choices=T0_LORA_SELECTIONS, default=None, help="LoRA/O-LoRA T0 warm start: step and learning rate selected on Suite A's val split (default) or the registered fixed budget (YAML suite_b2.t0_lora_selection)")


def resolve_protocol_args(args: argparse.Namespace, cfg: Mapping[str, Any] | None, *, leaky_ste_eps: float, fp32_head: bool) -> None:
    """CLI, then YAML, then the decision defaults; sets ``args.protocol_b`` (the same record in both scripts).

    Sets ``b1_steps``, ``b2_steps_per_task`` (when unset), ``b1_dormancy_cells``, ``headline_dormancy_cell``,
    ``b2_lr_grid``, ``b2_lr_grid_mults``, ``b2_lr_grid_arms``, ``b1_eval_dtype``, ``b1_curve_every``,
    ``random_sparse_match``, ``t0_lora_selection``, ``b2_arms`` and ``b2_keep_arms_from``. Reads ``args.tau_margin``.
    """
    pc = read_protocol_config(cfg)
    if getattr(args, "b1_steps", None) is None:
        args.b1_steps = int(pc["b1_steps"])
    if getattr(args, "b2_steps_per_task", None) is None:
        b2_cli = getattr(args, "b2_steps", None)
        args.b2_steps_per_task = int(b2_cli) if b2_cli is not None else int(pc["b2_steps_per_task"])
    args.b1_dormancy_cells = list(args.b1_dormancy_cells) if args.b1_dormancy_cells else list(pc["b1_dormancy_cells"])
    args.headline_dormancy_cell = resolve_headline_cell(
        args.headline_dormancy_cell if args.headline_dormancy_cell is not None else pc["headline_dormancy_cell"]
    )
    if args.b2_lr_grid is None:
        args.b2_lr_grid = bool(pc["b2_lr_grid"])
    args.b2_lr_grid_mults = list(pc["b2_lr_grid_mults"])
    args.b2_lr_grid_arms = list(pc["b2_lr_grid_arms"])
    for name, allowed, yaml_key in (
        ("b1_eval_dtype", tuple(sorted(B1_EVAL_DTYPES)), "suite_b1.eval_dtype"),
        ("random_sparse_match", RANDOM_SPARSE_MATCHES, "suite_b1.random_sparse_match"),
        ("t0_lora_selection", T0_LORA_SELECTIONS, "suite_b2.t0_lora_selection"),
    ):
        if getattr(args, name, None) is None:
            setattr(args, name, pc[name])
        if getattr(args, name) not in allowed:
            raise ValueError(f"{yaml_key} must be one of {allowed}, got {getattr(args, name)!r}")
    if getattr(args, "b1_curve_every", None) is None:
        args.b1_curve_every = int(pc["b1_curve_every"])
    args.b2_arms, args.b2_keep_arms_from = pc["b2_arms"], pc["b2_keep_arms_from"]
    if (args.b2_arms is None) != (args.b2_keep_arms_from is None):
        raise ValueError("suite_b2.arms (arms to rerun) and suite_b2.keep_arms_from (runs folder of the other arms) must be given together")
    args.protocol_b = protocol_record(
        b1_steps=int(args.b1_steps),
        b2_steps_per_task=int(args.b2_steps_per_task),
        b1_dormancy_cells=args.b1_dormancy_cells,
        headline_dormancy_cell=args.headline_dormancy_cell,
        tau_margin=float(args.tau_margin),
        leaky_ste_eps=float(leaky_ste_eps),
        fp32_head=bool(fp32_head),
        lr_grid_enabled=bool(args.b2_lr_grid),
        lr_grid_mults=args.b2_lr_grid_mults,
        lr_grid_arms=args.b2_lr_grid_arms,
        b1_eval_dtype=args.b1_eval_dtype,
        b1_curve_every=args.b1_curve_every,
        random_sparse_match=args.random_sparse_match,
        t0_lora_selection=args.t0_lora_selection,
    )

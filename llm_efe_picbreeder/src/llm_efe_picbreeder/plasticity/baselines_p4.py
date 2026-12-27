"""Apples-to-Apples Continual Model Editing Baselines for Paper 4 (Suites C1 & C2).

Implements faithful, frozen-backbone layer-inserted continual editing competitors
matching ``01_lit_continual_editing_dark_matter.md`` and ``02_math_and_benchmark_plan.md``:

  1. ``GRACEAdapter`` (Hartvigsen et al., NeurIPS 2023):
       Layer-inserted lifelong Key-Value codebook at ``hook_layer`` with cosine/Euclidean
       epsilon-ball deferral, dynamic key addition with conflict radius shrinkage,
       unconstrained learned residual values ``v_m in R^d``, exact bitwise ``0.0``
       deferral outside every ball, and zero-retrain ``tight`` vs. ``loose`` radius
       inspection (directly verifying Theorem 3's paraphrase vs. near-miss trade-off!).

  2. ``WISEAdapter`` (Wang et al., NeurIPS 2024):
       Dual-memory layer-inserted Side-FFN residual branch alongside 100% frozen Main
       Memory, using randomly masked sparse parameter shards merged across sequential
       edits (linear or TIES-style sign-resolved merge) and an activation-magnitude /
       cosine memory router deciding Main vs. Side execution per token.

  3. ``ContinualPEFTController`` & factories:
       Clean uniform wrappers reusing Paper 3's ``LoReFTAdapter``, ``ContinualOLoRA``,
       and ``ContinualTailLoRA`` from ``llm_efe_picbreeder.grafting.baselines_graft``
       (strictly read-only!) seamlessly across 6-task (C1) and 12-task (C2) streams.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_efe_picbreeder.grafting.baselines_graft import (
    ContinualOLoRA,
    ContinualTailLoRA,
    LoReFTAdapter,
    compute_off_topic_kl_reg,
)
from llm_efe_picbreeder.grafting.sae_span_graft import SmoothDeadzoneCap
from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
from llm_efe_picbreeder.plasticity.trigger_routing import (
    AutoregressiveDecayContext,
    GraceThresholdMode,
    LayerBackgroundStats,
    TokenDecayGate,
    unit_norm_h,
)


# ---------------------------------------------------------------------------
# 1. GRACEAdapter (Hartvigsen et al., NeurIPS 2023)
# ---------------------------------------------------------------------------


class GRACEAdapter(nn.Module):
    """Lifelong Key-Value Codebook Adapter with Epsilon-Ball Deferral (``GRACE``).

    Faithful frozen-backbone residual-stream implementation:
      - Stores activation keys ``k_m in S^{d-1}`` of the unit residuals, from which the off-topic
        mean is subtracted if ``center_by_bg_mean`` (supporting 1 or multiple sub-keys per task
        via deterministic spherical k-means),
      - Learns unconstrained per-entry residual value perturbations ``v_m in R^d``
        (dimensionless relative to ``||h||_2`` and smoothly capped by ``rho_cap`` so
        it transfers cleanly across the ``46.5x`` Gemma-3 / Gemma-2 norm span!),
      - Exposes two thresholds ``tau`` on the cosine similarity to a key (balls of radius
        ``sqrt(2 (1 - tau))``) on identical learned values so Suite C2 measures both sides of
        Theorem 3 cleanly. ``threshold_mode="loose"`` lies ``loose_off_std_margin`` standard deviations
        above the largest off-topic similarity, provided the ``tight_train_quantile`` of the training
        similarities lies above that. If not, it depends on both groups: it is the midpoint between
        that quantile and the largest off-topic similarity, or else its 99% quantile, or, where the
        groups overlap still more, the larger of the training quantile and the 95% off-topic quantile,
        held below the training median. ``"tight"`` is the larger of the loose threshold and the
        training quantile,
      - With ``shrink_on_conflict``, a tight ball that contains the key of another task shrinks to
        ``0.95 * ||k_new - k_old||_2``, just short of that key (GRACE halves the distance). Balls may
        still overlap; a token inside several goes to the nearest key. Loose balls do not shrink,
      - Guarantees exact bitwise ``0.0`` deferral outside every epsilon-ball!
    """

    grace_loose_rule: str = "registered"  # see trigger_routing.ROUTING_RULE_DEFAULTS

    def __init__(
        self,
        d_model: int,
        *,
        layer_idx: int = 17,
        rho_cap: float = 1.0,
        threshold_mode: GraceThresholdMode = "tight",
        tight_train_quantile: float = 0.15,
        loose_off_std_margin: float = 0.60,
        shrink_on_conflict: bool = True,
        center_by_bg_mean: bool = True,
        token_decay: TokenDecayGate | None = None,
    ) -> None:
        super().__init__()
        if threshold_mode not in ("tight", "loose"):
            raise ValueError(f"threshold_mode must be 'tight' or 'loose', got {threshold_mode!r}.")
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.rho_cap = float(rho_cap)
        self.threshold_mode: GraceThresholdMode = threshold_mode
        self.tight_train_quantile = float(tight_train_quantile)
        self.loose_off_std_margin = float(loose_off_std_margin)
        self.shrink_on_conflict = bool(shrink_on_conflict)
        self.center_by_bg_mean = bool(center_by_bg_mean)
        self.token_decay = token_decay
        self._ar_decay_ctx: AutoregressiveDecayContext | None = None
        self.cap = SmoothDeadzoneCap(tau_gate=0.0, delta_dz=0.0, rho=float(rho_cap), cap_mode="smooth")

        self.register_buffer("mu_off", torch.zeros((self.d_model,), dtype=torch.float32))
        self._has_mu_off: bool = False
        self.register_buffer("keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("taus_tight", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("taus_loose", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("entry_task_ids", torch.zeros((0,), dtype=torch.long))
        # Each codebook entry stores an unconstrained learned residual value vector v_m in R^d
        self.values = nn.ParameterList()

    def _encode_key_space(self, h: torch.Tensor) -> torch.Tensor:
        """Map residuals to unit-sphere key space (removing constant rogue mean offset when enabled)."""
        x = unit_norm_h(h)
        if self.center_by_bg_mean and self._has_mu_off:
            return F.normalize(x - self.mu_off.to(device=x.device, dtype=torch.float32), p=2, dim=-1, eps=1e-12)
        return x

    @property
    def num_entries(self) -> int:
        return int(self.keys.shape[0])

    def set_threshold_mode(self, mode: GraceThresholdMode) -> None:
        if mode not in ("tight", "loose"):
            raise ValueError(f"threshold_mode must be 'tight' or 'loose', got {mode!r}.")
        self.threshold_mode = mode

    def set_token_decay(self, decay_gate: TokenDecayGate | None) -> None:
        self.token_decay = decay_gate

    def set_autoregressive_context(self, ctx: AutoregressiveDecayContext | None) -> None:
        self._ar_decay_ctx = ctx

    @staticmethod
    @torch.no_grad()
    def _spherical_kmeans(x_unit: torch.Tensor, k: int, *, seed: int = 42, iters: int = 8) -> torch.Tensor:
        """Deterministic spherical k-means returning ``(k, d)`` unit centroids."""
        n = int(x_unit.shape[0])
        if k <= 1 or n <= 1:
            return F.normalize(x_unit.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-12)
        k_eff = min(int(k), n)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        init_idx = torch.randperm(n, generator=gen)[:k_eff]
        centers = x_unit.index_select(0, init_idx).clone()
        for _ in range(int(iters)):
            assign = (x_unit @ centers.T).argmax(dim=-1)
            for c_i in range(k_eff):
                mask = assign == c_i
                if bool(mask.any().item()):
                    centers[c_i] = F.normalize(x_unit[mask].mean(dim=0), p=2, dim=0, eps=1e-12)
        return F.normalize(centers, p=2, dim=-1, eps=1e-12)

    def add_task_entries(
        self,
        task_id: int,
        h_pos: torch.Tensor,
        bg: LayerBackgroundStats,
        *,
        num_subkeys: int = 1,
        seed: int = 42,
    ) -> list[int]:
        """Freeze prior codebook values, dynamically add key(s), & apply GRACE radius shrinkage."""
        for p in self.values:
            p.requires_grad_(False)

        if self.center_by_bg_mean and not self._has_mu_off:
            self.mu_off.copy_(bg.mu_off.detach().float().to(self.mu_off.device))
            self._has_mu_off = True

        x_pos = self._encode_key_space(h_pos.reshape(-1, self.d_model)).cpu()
        if self.center_by_bg_mean and self._has_mu_off:
            x_cal = F.normalize(bg.x_cal.cpu().float() - self.mu_off.cpu().float(), p=2, dim=-1, eps=1e-12)
        else:
            x_cal = bg.x_cal.cpu().float()
        centers = self._spherical_kmeans(x_pos, int(num_subkeys), seed=seed)
        assign = (x_pos @ centers.T).argmax(dim=-1)

        new_entry_indices: list[int] = []
        dev = self.keys.device
        tau_max_valid = 1.0 - 1e-5

        with torch.no_grad():
            for c_i in range(int(centers.shape[0])):
                k_vec = centers[c_i]
                sub_mask = assign == c_i
                x_sub = x_pos[sub_mask] if bool(sub_mask.any().item()) else x_pos

                s_pos = x_sub @ k_vec
                s_cal = x_cal @ k_vec
                off_std = max(1e-5, float(s_cal.std(unbiased=False).item()))
                off_max = float(s_cal.max().item())
                off_q99 = float(torch.quantile(s_cal, 0.99).item())
                off_q95 = float(torch.quantile(s_cal, 0.95).item())
                pos_med = float(s_pos.median().item())
                q_pos = float(torch.quantile(s_pos, self.tight_train_quantile).item())

                raw_loose = off_max + self.loose_off_std_margin * off_std
                # Clamp tau strictly <= 1.0 - 1e-5 (never dead tau > 1.0!) and preserve positive support
                # when margin*off_std overshoots the task cluster.
                if self.grace_loose_rule == "off_topic" or raw_loose <= q_pos:
                    tau_loose = raw_loose
                elif off_max < q_pos:
                    tau_loose = 0.5 * (off_max + q_pos)
                elif off_q99 < q_pos:
                    tau_loose = 0.5 * (off_q99 + q_pos)
                else:
                    tau_loose = min(max(off_q95, q_pos), pos_med - 1e-4)
                tau_loose = min(tau_loose, tau_max_valid)
                tau_tight = min(tau_max_valid, max(tau_loose, q_pos))

                # GRACE conflict radius shrinkage against prior keys from OTHER tasks:
                # Shrink whenever a new key falls inside a prior ball (or vice versa) OR keys
                # are identical (d_p <= 1e-6), while letting argmax(sims) split Voronoi boundaries.
                if self.shrink_on_conflict and int(self.keys.shape[0]) > 0:
                    prev_keys = self.keys.cpu()
                    prev_tids = self.entry_task_ids.cpu()
                    other_mask = prev_tids != int(task_id)
                    if bool(other_mask.any().item()):
                        sims_prev = prev_keys @ k_vec
                        dists = torch.sqrt((2.0 * (1.0 - sims_prev).clamp_min(0.0)).clamp_min(0.0))
                        eps_new = math.sqrt(max(0.0, 2.0 * (1.0 - tau_tight)))
                        for idx_p in torch.nonzero(other_mask, as_tuple=False).reshape(-1).tolist():
                            d_p = float(dists[idx_p].item())
                            eps_p = math.sqrt(max(0.0, 2.0 * (1.0 - float(self.taus_tight[idx_p].item()))))
                            if d_p <= 1e-6:
                                # Identical/coincident keys from distinct tasks: tighten both cleanly
                                self.taus_tight[idx_p] = max(float(self.taus_tight[idx_p].item()), tau_max_valid)
                                tau_tight = max(tau_tight, tau_max_valid)
                                eps_new = math.sqrt(max(0.0, 2.0 * (1.0 - tau_tight)))
                            elif d_p < max(eps_new, eps_p):
                                # Exclude conflicting center from offending ball(s) without collapsing support
                                rad_lim = 0.95 * d_p
                                tau_min = min(tau_max_valid, float(1.0 - 0.5 * (rad_lim ** 2)))
                                if d_p < eps_p and tau_min > float(self.taus_tight[idx_p].item()):
                                    self.taus_tight[idx_p] = tau_min
                                if d_p < eps_new and tau_min > tau_tight:
                                    tau_tight = tau_min
                                    eps_new = math.sqrt(max(0.0, 2.0 * (1.0 - tau_tight)))

                entry_idx = int(self.keys.shape[0])
                self.keys = torch.cat([self.keys, k_vec.view(1, -1).to(dev)], dim=0)
                self.taus_tight = torch.cat(
                    [self.taus_tight, torch.tensor([tau_tight], dtype=torch.float32, device=dev)], dim=0
                )
                self.taus_loose = torch.cat(
                    [self.taus_loose, torch.tensor([tau_loose], dtype=torch.float32, device=dev)], dim=0
                )
                self.entry_task_ids = torch.cat(
                    [self.entry_task_ids, torch.tensor([int(task_id)], dtype=torch.long, device=dev)], dim=0
                )
                # Zero-init unconstrained residual value vector v_m in R^d
                v_param = nn.Parameter(torch.zeros((self.d_model,), dtype=torch.float32, device=dev))
                self.values.append(v_param)
                new_entry_indices.append(entry_idx)

        return new_entry_indices

    def active_trainable_parameters(self, entry_indices: Sequence[int]) -> list[nn.Parameter]:
        return [self.values[int(i)] for i in entry_indices]

    def forward_active_entries_train(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None,
        entry_indices: Sequence[int],
    ) -> torch.Tensor:
        """Differentiable forward assigning each training token to its nearest active sub-key."""
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        e_idx = [int(i) for i in entry_indices]
        if not e_idx:
            return h_at_hook

        xh = self._encode_key_space(h_at_hook)
        hn = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
        if len(e_idx) == 1:
            v_tilde = self.values[e_idx[0]].to(orig_dev).view(*([1] * (h_at_hook.ndim - 1)), self.d_model).expand_as(xh)
        else:
            sub_k = self.keys[e_idx].to(orig_dev)  # (K_sub, d)
            sub_v = torch.stack([self.values[i].to(orig_dev) for i in e_idx], dim=0)  # (K_sub, d)
            nearest = torch.matmul(xh, sub_k.T).argmax(dim=-1)  # (...)
            v_tilde = sub_v[nearest]

        dh = self.cap.apply_radial_cap(v_tilde, hn)
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=torch.float32).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    @torch.no_grad()
    def route_entries(self, h_at_hook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(active_mask [...], best_entry_idx [...], best_task_id [...])``."""
        dev = h_at_hook.device
        lead = h_at_hook.shape[:-1]
        if self.num_entries == 0:
            return (
                torch.zeros(lead, dtype=torch.bool, device=dev),
                torch.full(lead, -1, dtype=torch.long, device=dev),
                torch.full(lead, -1, dtype=torch.long, device=dev),
            )
        xh = self._encode_key_space(h_at_hook)
        sims = torch.matmul(xh, self.keys.to(dev).T)  # (..., M)
        taus = (self.taus_tight if self.threshold_mode == "tight" else self.taus_loose).to(dev)
        in_ball = sims >= taus
        active = in_ball.any(dim=-1)
        # Faithful GRACE (Hartvigsen et al., NeurIPS 2023): route to NEAREST active key (argmax sims)!
        masked_sims = torch.where(in_ball, sims, torch.full_like(sims, -float("inf")))
        best_entry = masked_sims.argmax(dim=-1)
        entry_out = torch.where(active, best_entry, torch.full_like(best_entry, -1))
        tids = self.entry_task_ids.to(dev)[best_entry]
        tid_out = torch.where(active, tids, torch.full_like(tids, -1))
        return active, entry_out, tid_out

    def forward_delta(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
        advance_ar_context: bool = True,
    ) -> torch.Tensor:
        """Compute hard epsilon-ball residual delta (exact bitwise ``0.0`` when deferred!)."""
        if self._ar_decay_ctx is not None and advance_ar_context and h_at_hook.ndim >= 2:
            self._ar_decay_ctx.advance_for_seq_len(int(h_at_hook.shape[1]))

        if self.num_entries == 0:
            return torch.zeros_like(h_at_hook, dtype=torch.float32)

        orig_dev = h_at_hook.device
        active, best_entry, _ = self.route_entries(h_at_hook)
        if not bool(active.any().item()):
            return torch.zeros_like(h_at_hook, dtype=torch.float32)

        lead = h_at_hook.shape[:-1]
        hn_flat = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True).reshape(-1, 1)
        active_flat = active.reshape(-1)
        entry_flat = best_entry.reshape(-1)
        val_mat = torch.stack([v.to(orig_dev) for v in self.values], dim=0)  # (M, d)

        dh_flat = torch.zeros((int(active_flat.numel()), self.d_model), dtype=torch.float32, device=orig_dev)
        pos_idx = torch.nonzero(active_flat, as_tuple=False).reshape(-1)
        v_sel = val_mat.index_select(0, entry_flat.index_select(0, pos_idx))
        hn_sel = hn_flat.index_select(0, pos_idx)
        dh_sel = self.cap.apply_radial_cap(v_sel, hn_sel)
        dh_flat.index_copy_(0, pos_idx, dh_sel)

        dh = dh_flat.reshape(*lead, self.d_model)
        if self._ar_decay_ctx is not None:
            dh = self._ar_decay_ctx.step_and_scale(dh, advance=False)
        elif self.token_decay is not None:
            dh = self.token_decay.apply(
                dh,
                token_offsets=token_offsets,
                prompt_last_positions=prompt_last_positions,
                step_offset=step_offset,
            )

        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=torch.float32).unsqueeze(-1)
        return dh

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
    ) -> torch.Tensor:
        dh = self.forward_delta(
            h_at_hook,
            content_mask=content_mask,
            token_offsets=token_offsets,
            prompt_last_positions=prompt_last_positions,
            step_offset=step_offset,
        )
        return h_at_hook + dh.to(device=h_at_hook.device, dtype=h_at_hook.dtype)

    def num_active_parameters(self) -> int:
        val_p = sum(int(p.numel()) for p in self.values)
        key_p = int(self.keys.numel() + self.taus_tight.numel())
        return int(val_p + key_p)


# ---------------------------------------------------------------------------
# 2. WISEAdapter (Wang et al., NeurIPS 2024 — Dual-Memory Side-FFN + Shards)
# ---------------------------------------------------------------------------


class WISEAdapter(nn.Module):
    """Dual-Memory Side-FFN Continual Adapter with Sparse Shard Merging (``WISE``).

    Faithful frozen-backbone implementation of Wang et al. (NeurIPS 2024):
      - **Main Memory (100% frozen):** Base transformer residual stream passes untouched
        whenever the activation router defers to Main Memory (exact bitwise ``0.0`` delta!).
      - **Side Memory (parametric FFN residual path):** Two-layer bottleneck FFN
        ``W_down @ silu(W_up @ x_norm)`` (dimension ``d_side``), scaled by ``||h||_2``
        and smoothly capped at ``rho_cap``.
      - **Sparse Parameter Sharding & Merging:** Each sequential task ``T_t`` trains
        an active random sparse shard mask (density ``shard_density``, default ``0.25``)
        over Side Memory delta parameters, then merges the shard into consolidated
        Side Memory via linear or TIES-style sign-majority merging!
      - **Activation-Magnitude + Prototype Router:** Routes token ``h`` to Side Memory
        iff the activation indicator ``alpha_act(h) = ||Side(h)||_2 + w_cos * cos_max(h)``
        exceeds threshold ``tau_wise`` calibrated strictly on ``off_dorm`` vs. ``T_t.train``!

    Two parts of the training are settings of the runs. ``forward_train_shard`` edits every content token (the
    registered runs) or, given ``shard_router``, only the tokens that the router would send to Side Memory and the
    task's own prediction tokens. ``routing_loss`` keeps the edited task above the router's threshold; without it,
    as in the registered runs, nothing holds the off-topic activations down, and the threshold, which lies above
    the largest of them, can rise past the activations of the edited task.
    """

    def __init__(
        self,
        d_model: int,
        mu_off: torch.Tensor,
        *,
        layer_idx: int = 17,
        d_side: int = 64,
        shard_density: float = 0.25,
        rho_cap: float = 1.0,
        merge_mode: Literal["ties", "linear"] = "ties",
        router_off_std_margin: float = 0.80,
        router_cos_weight: float = 0.50,
        token_decay: TokenDecayGate | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not (0.0 < float(shard_density) <= 1.0):
            raise ValueError(f"shard_density must lie in (0, 1], got {shard_density}.")
        if merge_mode not in ("ties", "linear"):
            raise ValueError(f"merge_mode must be 'ties' or 'linear', got {merge_mode!r}.")

        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.d_side = int(d_side)
        self.shard_density = float(shard_density)
        self.rho_cap = float(rho_cap)
        self.merge_mode: Literal["ties", "linear"] = merge_mode
        self.router_off_std_margin = float(router_off_std_margin)
        self.router_cos_weight = float(router_cos_weight)
        self.token_decay = token_decay
        self._ar_decay_ctx: AutoregressiveDecayContext | None = None
        self.cap = SmoothDeadzoneCap(tau_gate=0.0, delta_dz=0.0, rho=float(rho_cap), cap_mode="smooth")

        self.register_buffer("mu_off", mu_off.detach().float().clone())

        # Consolidated merged Side Memory weights (initialized so Side(h) == 0 at step 0!)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        w_up_init = torch.randn((self.d_side, self.d_model), generator=gen, dtype=torch.float32) * (
            0.25 / math.sqrt(float(self.d_model))
        )
        self.register_buffer("W_up_base", w_up_init.clone())
        self.register_buffer("W_up_merged", w_up_init.clone())
        self.register_buffer("b_up_merged", torch.zeros((self.d_side,), dtype=torch.float32))
        self.register_buffer("W_down_merged", torch.zeros((self.d_model, self.d_side), dtype=torch.float32))

        # Active trainable shard delta + binary random shard masks (including sparse mask_b_up!)
        self.delta_W_up = nn.Parameter(torch.zeros((self.d_side, self.d_model), dtype=torch.float32))
        self.delta_b_up = nn.Parameter(torch.zeros((self.d_side,), dtype=torch.float32))
        self.delta_W_down = nn.Parameter(torch.zeros((self.d_model, self.d_side), dtype=torch.float32))
        self.register_buffer("mask_up", torch.ones((self.d_side, self.d_model), dtype=torch.float32))
        self.register_buffer("mask_b_up", torch.ones((self.d_side,), dtype=torch.float32))
        self.register_buffer("mask_down", torch.ones((self.d_model, self.d_side), dtype=torch.float32))

        # Historical sparse shard deltas (all relative to common frozen origin (W_up_base, 0, 0)!)
        self._shard_deltas_up: list[torch.Tensor] = []
        self._shard_deltas_b: list[torch.Tensor] = []
        self._shard_deltas_down: list[torch.Tensor] = []

        # Activation + cosine memory router state
        self.register_buffer("router_protos", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("tau_wise", torch.tensor(1e6, dtype=torch.float32))
        self._has_merged: bool = False

    def set_token_decay(self, decay_gate: TokenDecayGate | None) -> None:
        self.token_decay = decay_gate

    def set_autoregressive_context(self, ctx: AutoregressiveDecayContext | None) -> None:
        self._ar_decay_ctx = ctx

    def start_task_shard(self, *, seed: int = 42) -> None:
        """Sample fresh random sparse shard masks (including ``mask_b_up``) & zero shard deltas."""
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 31 * len(self._shard_deltas_down))
        with torch.no_grad():
            m_up = (torch.rand((self.d_side, self.d_model), generator=gen) < self.shard_density).float()
            m_b = (torch.rand((self.d_side,), generator=gen) < self.shard_density).float()
            m_down = (torch.rand((self.d_model, self.d_side), generator=gen) < self.shard_density).float()
            if float(m_b.sum().item()) == 0.0:
                m_b[int(torch.randint(0, self.d_side, (1,), generator=gen).item())] = 1.0
            # Ensure every hidden unit has at least one active input & output weight
            for r in range(self.d_side):
                if float(m_up[r].sum().item()) == 0.0:
                    m_up[r, int(torch.randint(0, self.d_model, (1,), generator=gen).item())] = 1.0
                if float(m_down[:, r].sum().item()) == 0.0:
                    m_down[int(torch.randint(0, self.d_model, (1,), generator=gen).item()), r] = 1.0
            self.mask_up.copy_(m_up.to(self.mask_up.device))
            self.mask_b_up.copy_(m_b.to(self.mask_b_up.device))
            self.mask_down.copy_(m_down.to(self.mask_down.device))
            self.delta_W_up.zero_()
            self.delta_b_up.zero_()
            self.delta_W_down.zero_()

    def _side_ffn_raw(
        self,
        xn: torch.Tensor,
        w_up: torch.Tensor,
        b_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        h_mid = F.silu(F.linear(xn, w_up, b_up))
        return F.linear(h_mid, w_down)

    def _active_deltas(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Masked parameter changes ``(W_up, b_up, W_down)`` of the shard in training."""
        dev = self.delta_W_up.device
        return (
            self.delta_W_up * self.mask_up.to(dev),
            self.delta_b_up * self.mask_b_up.to(dev),
            self.delta_W_down * self.mask_down.to(dev),
        )

    def _task_prototype(self, h_task_pos: torch.Tensor) -> torch.Tensor:
        """Unit mean direction ``(1, d)`` of a task's centered prediction tokens."""
        xn_pos = unit_norm_h(h_task_pos.reshape(-1, self.d_model)).cpu() - self.mu_off.cpu()
        return F.normalize(xn_pos.mean(dim=0), p=2, dim=0, eps=1e-12).view(1, -1)

    def shard_router(self, h_task_pos: torch.Tensor, bg: LayerBackgroundStats) -> tuple[torch.Tensor, torch.Tensor]:
        """What the router will use right after the merge: prototypes with this task's ``(N + 1, d)``, calibration tokens."""
        dev = self.delta_W_up.device
        protos = torch.cat([self.router_protos.to(dev), self._task_prototype(h_task_pos).to(dev)], dim=0)
        return protos, unit_norm_h(bg.h_cal_raw.to(dev)) - self.mu_off.to(dev)

    def _side_weights_after_merge(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Side Memory as ``commit_and_merge_shard`` would leave it now, differentiable in the active shard."""
        d_up, d_b, d_down = self._active_deltas()

        def _merge(finished: Sequence[torch.Tensor], active: torch.Tensor) -> torch.Tensor:
            return self._merge_deltas([*(d.to(active.device) for d in finished), active], self.merge_mode)

        return (
            self.W_up_base.to(d_up.device) + _merge(self._shard_deltas_up, d_up),
            _merge(self._shard_deltas_b, d_b),
            _merge(self._shard_deltas_down, d_down),
        )

    def routing_loss(self, h_on: torch.Tensor, h_off: torch.Tensor, margin: float) -> torch.Tensor:
        r"""Margin loss that keeps a task's prediction tokens ``h_on`` ``(N, d)`` above the router's threshold.

        $\mathcal{L} = \langle [\tau(h_{\mathrm{off}}) + \gamma - \mathrm{ind}(h_{\mathrm{on}})]_+ \rangle$ over the tokens that violate
        the margin $\gamma$ (in units of ``rho_cap``), with the indicator and the threshold $\tau$, the largest off-topic
        indicator plus ``router_off_std_margin`` standard deviations, that the router will have after the merge.
        WISE (Wang et al., NeurIPS 2024) puts margins on the off-topic activation, the on-topic one and their
        difference; what the router here needs is this one difference, taken at the largest off-topic token.
        """
        dev = self.delta_W_up.device
        weights = self._side_weights_after_merge()
        protos = torch.cat([self.router_protos.to(dev), self._task_prototype(h_on).to(dev)], dim=0)

        def _ind(h: torch.Tensor) -> torch.Tensor:
            xn = unit_norm_h(h.reshape(-1, self.d_model).to(dev)) - self.mu_off.to(dev)
            return self._indicator(xn, self._side_ffn_raw(xn, *weights), protos)

        ind_off = _ind(h_off)
        tau = ind_off.max() + self.router_off_std_margin * ind_off.detach().std(unbiased=False)
        gap = F.relu(tau + float(margin) * self.rho_cap - _ind(h_on))  # (N,)
        return gap.sum() / (gap > 0.0).sum().clamp_min(1)

    def forward_train_shard(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        router: tuple[torch.Tensor, torch.Tensor] | None = None,
        held_open: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable forward through sparse Side Memory shard from common frozen origin ``(W_up_base, 0, 0)``.

        Without ``router`` every content token is edited. With it (see ``shard_router``) only those are that the
        router would send to Side Memory if the shard were merged now, and those of the mask ``held_open`` ``(B, S)``.
        The task's own prediction tokens must be held open: the indicator depends on the weights in training, and
        a token that the untrained shard does not route would otherwise never give a gradient that could change
        this. The edit itself is that of the shard alone, as in the published method, so on routed tokens it equals
        the evaluated edit for the first shard only; from the second on the merge changes it.
        """
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        param_dev = self.delta_W_up.device
        h_p = h_at_hook.to(device=param_dev)
        xn = unit_norm_h(h_p) - self.mu_off.to(param_dev)
        # Wang et al. (NeurIPS 2024): every task's sparse shard trains from the SAME frozen base origin!
        d_up, d_b, d_down = self._active_deltas()
        v_tilde = self._side_ffn_raw(xn, self.W_up_base.to(param_dev) + d_up, d_b, d_down)
        hn = torch.linalg.vector_norm(h_p.detach().float(), dim=-1, keepdim=True)
        dh = self.cap.apply_radial_cap(v_tilde, hn)
        if router is not None:
            protos, xn_cal = router
            with torch.no_grad():
                merged = self._side_weights_after_merge()
                tau = self._off_topic_threshold(self._indicator(xn_cal, self._side_ffn_raw(xn_cal, *merged), protos))
                active = self._indicator(xn, self._side_ffn_raw(xn, *merged), protos) > tau
                if held_open is not None:
                    active = active | held_open.to(param_dev)
            dh = torch.where(active.unsqueeze(-1), dh, torch.zeros_like(dh))
        if content_mask is not None:
            dh = dh * content_mask.to(device=param_dev, dtype=torch.float32).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    @staticmethod
    def _merge_deltas(deltas: Sequence[torch.Tensor], mode: Literal["ties", "linear"]) -> torch.Tensor:
        if len(deltas) == 1:
            return deltas[0].clone()
        stacked = torch.stack(list(deltas), dim=0)  # (T, ...)
        if mode == "linear":
            # Disjoint-aware average: average only over shards that touched each entry!
            nz = (stacked.abs() > 1e-12).float()
            denom = nz.sum(dim=0).clamp_min(1.0)
            return stacked.sum(dim=0) / denom
        # TIES-style sign-resolved merge across overlapping shard entries
        total_sum = stacked.sum(dim=0)
        elected_sign = torch.sign(total_sum)
        agree = ((torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked.abs() > 1e-12)).float()
        denom = agree.sum(dim=0).clamp_min(1.0)
        return (stacked * agree).sum(dim=0) / denom

    def _indicator(self, xn: torch.Tensor, v_tilde: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
        """Activation indicator ``||Side(h)|| + w_cos * cos_max(h)`` of centered unit residuals ``xn``."""
        act_mag = torch.linalg.vector_norm(v_tilde, dim=-1)  # (...) dimensionless ||Delta_side||/||h||
        if int(protos.shape[0]) == 0 or self.router_cos_weight <= 0.0:
            return act_mag
        x_u = F.normalize(xn, p=2, dim=-1, eps=1e-12)
        cos_max = torch.matmul(x_u, protos.to(xn.device).T).max(dim=-1).values
        return act_mag + self.router_cos_weight * cos_max

    def _off_topic_threshold(self, ind_off: torch.Tensor) -> float:
        off_std = max(1e-5, float(ind_off.std(unbiased=False).item()))
        return float(ind_off.max().item()) + self.router_off_std_margin * off_std

    @torch.no_grad()
    def _router_indicator(self, h_at_hook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(indicator [...], v_tilde [..., d])`` for Main vs. Side routing."""
        dev = h_at_hook.device
        xn = unit_norm_h(h_at_hook) - self.mu_off.to(dev)
        v_tilde = self._side_ffn_raw(
            xn,
            self.W_up_merged.to(dev),
            self.b_up_merged.to(dev),
            self.W_down_merged.to(dev),
        )
        return self._indicator(xn, v_tilde, self.router_protos), v_tilde

    @torch.no_grad()
    def commit_and_merge_shard(
        self,
        h_task_pos: torch.Tensor,
        bg: LayerBackgroundStats,
    ) -> dict[str, float]:
        """Commit active sparse shard, merge into consolidated Side Memory, & calibrate router."""
        d_up, d_b, d_down = (d.cpu().clone() for d in self._active_deltas())
        self._shard_deltas_up.append(d_up)
        self._shard_deltas_b.append(d_b)
        self._shard_deltas_down.append(d_down)

        dev = self.W_up_merged.device
        merged_up = self._merge_deltas(self._shard_deltas_up, self.merge_mode).to(dev)
        merged_b = self._merge_deltas(self._shard_deltas_b, self.merge_mode).to(dev)
        merged_down = self._merge_deltas(self._shard_deltas_down, self.merge_mode).to(dev)

        self.W_up_merged.copy_(self.W_up_base + merged_up)
        self.b_up_merged.copy_(merged_b)
        self.W_down_merged.copy_(merged_down)
        self._has_merged = True

        # Add normalized centered task prototype to WISE router bank
        self.router_protos = torch.cat([self.router_protos, self._task_prototype(h_task_pos).to(dev)], dim=0)

        # Calibrate activation-indicator threshold strictly on held-out off_dorm calibration half
        ind_off, _ = self._router_indicator(bg.h_cal_raw.to(dev))
        ind_pos, _ = self._router_indicator(h_task_pos.reshape(-1, self.d_model).to(dev))
        tau_new = self._off_topic_threshold(ind_off)
        self.tau_wise.fill_(tau_new)

        return {
            "num_shards": float(len(self._shard_deltas_down)),
            "tau_wise": float(tau_new),
            "off_ind_max": float(ind_off.max().item()),
            "pos_ind_median": float(ind_pos.median().item()),
            "pos_route_recall": float((ind_pos > tau_new).float().mean().item()),
        }

    def forward_delta(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
        advance_ar_context: bool = True,
    ) -> torch.Tensor:
        """Route tokens to Main Memory (exact ``0.0``) vs. consolidated Side Memory."""
        if self._ar_decay_ctx is not None and advance_ar_context and h_at_hook.ndim >= 2:
            self._ar_decay_ctx.advance_for_seq_len(int(h_at_hook.shape[1]))

        if not self._has_merged:
            return torch.zeros_like(h_at_hook, dtype=torch.float32)

        orig_dev = h_at_hook.device
        ind, v_tilde = self._router_indicator(h_at_hook)
        active = ind > self.tau_wise.to(orig_dev)
        if not bool(active.any().item()):
            return torch.zeros_like(h_at_hook, dtype=torch.float32)

        hn = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
        dh = self.cap.apply_radial_cap(v_tilde, hn)
        dh = torch.where(active.unsqueeze(-1), dh, torch.zeros_like(dh))
        if self._ar_decay_ctx is not None:
            dh = self._ar_decay_ctx.step_and_scale(dh, advance=False)
        elif self.token_decay is not None:
            dh = self.token_decay.apply(
                dh,
                token_offsets=token_offsets,
                prompt_last_positions=prompt_last_positions,
                step_offset=step_offset,
            )
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=torch.float32).unsqueeze(-1)
        return dh

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
    ) -> torch.Tensor:
        dh = self.forward_delta(
            h_at_hook,
            content_mask=content_mask,
            token_offsets=token_offsets,
            prompt_last_positions=prompt_last_positions,
            step_offset=step_offset,
        )
        return h_at_hook + dh.to(device=h_at_hook.device, dtype=h_at_hook.dtype)

    def num_active_parameters(self) -> int:
        side_p = int(self.W_up_merged.numel() + self.b_up_merged.numel() + self.W_down_merged.numel())
        router_p = int(self.router_protos.numel() + 1)
        return int(side_p + router_p)


# ---------------------------------------------------------------------------
# 3. Seamless Paper 3 PEFT Wrappers (LoReFT-r4, O-LoRA-qv, LoRA-qv across C1/C2)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2b. Router-Gated Per-Task PEFT Baselines (stage-2 control: routing shared, write space varied)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _router_train_gate(
    router: nn.Module, h_at_hook: torch.Tensor, slot: int, *, min_train_gate: float = 0.25
) -> torch.Tensor:
    """Training-time gate for task ``slot``, identical to ``DynamicModularSAEGraft.forward_active_task_train``.

    Returns ``(B, S, 1)`` float32.
    """
    if hasattr(router, "score_single_task"):
        z_k = router.score_single_task(h_at_hook, int(slot))  # type: ignore[operator]
        beta = float(getattr(router, "beta_soft", 2.0))
        return torch.tanh(F.relu(z_k) * beta).clamp(min=float(min_train_gate)).unsqueeze(-1)
    rout = router.route(h_at_hook, top1_only=False)  # type: ignore[operator]
    if rout.gate_weights.shape[-1] > int(slot):
        return rout.gate_weights[..., int(slot)].clamp(min=float(min_train_gate)).unsqueeze(-1)
    return torch.ones(h_at_hook.shape[:-1] + (1,), dtype=torch.float32, device=h_at_hook.device)


@torch.no_grad()
def _router_top1(router: nn.Module, h_at_hook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Routed top-1 task index and gate per token: ``idx (B, S)`` int64 (-1 dormant), ``gate (B, S)`` float32."""
    rout = router.route(h_at_hook, top1_only=True)  # type: ignore[operator]
    active = rout.active_mask  # (B, S)
    idx = torch.where(active, rout.best_task_idx, torch.full_like(rout.best_task_idx, -1))
    gate = rout.best_task_gate.reshape(active.shape).float() * active.float()  # (B, S)
    return idx, gate


def _loreft_delta(mod: LoReFTAdapter, h_f: torch.Tensor) -> torch.Tensor:
    r"""LoReFT edit $R^\top (W h + b - R h)$ computed in float32 without a round trip through ``h``'s dtype."""
    r_mat = mod.get_orthonormal_R()  # (r, d)
    proj_diff = F.linear(h_f, mod.W, mod.b) - F.linear(h_f, r_mat)  # (..., r)
    return torch.matmul(proj_diff, r_mat)  # (..., d)


def _relative_loreft_delta(mod: LoReFTAdapter, h_f: torch.Tensor, h_norm: torch.Tensor) -> torch.Tensor:
    r"""LoReFT edit divided by $\|h\|$, the dimensionless form that ``SmoothDeadzoneCap.apply_radial_cap`` takes.

    The cap multiplies its argument by $\|h\|$. With the raw edit, any change larger than the cap radius
    in residual units (norms run into the hundreds or thousands) would come out at the full radius.
    """
    return _loreft_delta(mod, h_f) / h_norm.clamp_min(1e-6)


class RoutedPerTaskLoReFTGraft(nn.Module):
    r"""Per-task LoReFT modules at the hook layer, frozen after their task and gated by a trigger router.

    For a token routed to task $k$ with gate $g_k$, the edit is $\tilde\Pi_R(g_k R_k^\top(W_k h + b_k - R_k h))$
    with the same smooth radial cap $\tilde\Pi_R$ (radius ``rho_cap * ||h||``) as ``DynamicModularSAEGraft``, so
    that an edit much smaller than the radius passes unchanged;
    dormant tokens are bitwise unedited. Training uses the same gate rule and loss as the SAE-span arm
    (``train_modular_single_task``), so this arm differs from it only in write space.
    """

    def __init__(
        self,
        router: nn.Module,
        *,
        layer_idx: int = 17,
        rank: int = 4,
        rho_cap: float = 1.0,
        token_decay: TokenDecayGate | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.d_model = int(router.d_model)  # type: ignore[arg-type]
        self.rank = int(rank)
        self.rho_cap = float(rho_cap)
        self.router = router
        self.token_decay = token_decay
        self.cap = SmoothDeadzoneCap(tau_gate=0.0, delta_dz=0.0, rho=float(rho_cap), cap_mode="smooth")
        self.modules_list = nn.ModuleList()
        self._ar_decay_ctx: AutoregressiveDecayContext | None = None

    @property
    def num_tasks(self) -> int:
        return len(self.modules_list)

    def set_token_decay(self, decay_gate: TokenDecayGate | None) -> None:
        self.token_decay = decay_gate

    def set_autoregressive_context(self, ctx: AutoregressiveDecayContext | None) -> None:
        self._ar_decay_ctx = ctx

    def add_task_module(self, *, seed: int = 42) -> LoReFTAdapter:
        """Freeze every prior task's LoReFT module and append an identity-initialized one."""
        for m in self.modules_list:
            for p in m.parameters():
                p.requires_grad_(False)
        dev = next(self.router.buffers(), torch.zeros(())).device
        mod = LoReFTAdapter(self.d_model, rank=self.rank, seed=int(seed), device=dev)
        self.modules_list.append(mod)
        return mod

    def forward_active_task_train(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None,
        task_slot: int,
        *,
        min_train_gate: float = 0.25,
    ) -> torch.Tensor:
        orig_dtype, orig_dev = h_at_hook.dtype, h_at_hook.device
        mod: LoReFTAdapter = self.modules_list[int(task_slot)]  # type: ignore[assignment]
        gate = _router_train_gate(self.router, h_at_hook, int(task_slot), min_train_gate=min_train_gate)  # (B, S, 1)
        h_f = h_at_hook.float()
        hn = torch.linalg.vector_norm(h_f.detach(), dim=-1, keepdim=True)  # (B, S, 1)
        dh = self.cap.apply_radial_cap(gate * _relative_loreft_delta(mod, h_f, hn), hn)  # (B, S, d)
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=torch.float32).unsqueeze(-1)
        return h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)

    def forward_delta(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
        advance_ar_context: bool = True,
    ) -> torch.Tensor:
        if self._ar_decay_ctx is not None and advance_ar_context and h_at_hook.ndim >= 2:
            self._ar_decay_ctx.advance_for_seq_len(int(h_at_hook.shape[1]))
        if len(self.modules_list) == 0 or int(self.router.num_tasks) == 0:  # type: ignore[arg-type]
            return torch.zeros_like(h_at_hook, dtype=torch.float32)
        idx, gate = _router_top1(self.router, h_at_hook)  # (B, S), (B, S)
        h_f = h_at_hook.float()
        hn = torch.linalg.vector_norm(h_f.detach(), dim=-1, keepdim=True)  # (B, S, 1)
        dh = torch.zeros_like(h_f)
        for t_idx in torch.unique(idx).tolist():
            if not 0 <= t_idx < len(self.modules_list):
                continue
            mod = self.modules_list[t_idx]
            sel = idx == t_idx  # (B, S)
            g = (gate * sel.float()).unsqueeze(-1)  # (B, S, 1)
            dh = dh + self.cap.apply_radial_cap(g * _relative_loreft_delta(mod, h_f, hn), hn) * sel.float().unsqueeze(-1)  # type: ignore[arg-type]
        if self._ar_decay_ctx is not None:
            dh = self._ar_decay_ctx.step_and_scale(dh, advance=False)
        elif self.token_decay is not None:
            dh = self.token_decay.apply(
                dh, token_offsets=token_offsets, prompt_last_positions=prompt_last_positions, step_offset=step_offset
            )
        if content_mask is not None:
            dh = dh * content_mask.to(device=h_at_hook.device, dtype=torch.float32).unsqueeze(-1)
        return dh

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        token_offsets: torch.Tensor | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        step_offset: int | None = None,
    ) -> torch.Tensor:
        dh = self.forward_delta(
            h_at_hook,
            content_mask,
            token_offsets=token_offsets,
            prompt_last_positions=prompt_last_positions,
            step_offset=step_offset,
        )
        return h_at_hook + dh.to(device=h_at_hook.device, dtype=h_at_hook.dtype)

    def num_active_parameters(self) -> int:
        val_p = sum(int(p.numel()) for p in self.modules_list.parameters())
        return int(val_p + self.router.num_key_parameters())  # type: ignore[operator]


class _LoRATaskParams(nn.Module):
    """One task's LoRA factors for every adapted tail projection: ``A[j]`` ``(r, in_j)``, ``B[j]`` ``(out_j, r)``."""

    def __init__(self, shapes: Sequence[tuple[int, int]], *, rank: int, seed: int, device: torch.device) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        a_list, b_list = [], []
        for in_f, out_f in shapes:
            bound = 1.0 / math.sqrt(max(1, int(in_f)))
            a = torch.empty((int(rank), int(in_f)), dtype=torch.float32).uniform_(-bound, bound, generator=gen)
            a_list.append(nn.Parameter(a.to(device)))
            b_list.append(nn.Parameter(torch.zeros((int(out_f), int(rank)), dtype=torch.float32, device=device)))
        self.A = nn.ParameterList(a_list)
        self.B = nn.ParameterList(b_list)


class _RoutedLoRALinear(nn.Module):
    """Tail ``nn.Linear`` wrapper adding the routed task's LoRA delta per token."""

    def __init__(self, base_layer: nn.Linear, owner: "RoutedPerTaskTailLoRA", slot: int) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self._owner = [owner]  # plain list: no module cycle
        self.slot = int(slot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        owner = self._owner[0]
        ctx = owner._ctx
        if ctx is None or len(owner.modules_list) == 0:
            return base_out
        idx, gate = ctx  # (B, S), (B, S)
        if tuple(idx.shape) != tuple(x.shape[:-1]):
            raise RuntimeError(
                f"routed LoRA context shape {tuple(idx.shape)} does not match projection input {tuple(x.shape[:-1])}; "
                "the hook-layer module must run before every tail forward."
            )
        x_f = x.float()
        delta = torch.zeros(base_out.shape, dtype=torch.float32, device=base_out.device)
        for k, task in enumerate(owner.modules_list):
            sel = idx == k
            if not bool(sel.any().item()):
                continue
            w = (gate * sel.float()).unsqueeze(-1).to(device=x_f.device)  # (B, S, 1)
            lo = F.linear(F.linear(x_f, task.A[self.slot]), task.B[self.slot]) * owner.scaling  # type: ignore[index]
            delta = delta + w * lo
        return base_out + delta.to(dtype=base_out.dtype)


class RoutedPerTaskTailLoRA(nn.Module):
    r"""Per-task tail ``q_proj``/``v_proj`` LoRA, frozen after its task and gated per token by a trigger router.

    The module is called at the hook layer like a graft: it routes the hook residual (top-1, same router
    as the SAE-span arm), stores ``(task_idx, gate)`` per token, and returns ``h`` unchanged; the wrapped tail
    projections then add $g_k \tfrac{\alpha}{r} B_k A_k x$ for the routed task $k$ only. Dormant tokens get
    no LoRA delta, so the routing advantage is shared with the hybrid arm and only the write space differs.
    No radial cap applies (the edit lives in attention projections, not the residual stream).
    Use as a context manager (``attach``/``detach``) so base weights are restored.
    """

    def __init__(
        self,
        router: nn.Module,
        runner: CachedTailRunner,
        *,
        layer_idx: int = 17,
        rank: int = 4,
        alpha: float = 8.0,
        target_keywords: Sequence[str] = ("q_proj", "v_proj"),
    ) -> None:
        super().__init__()
        self.router = router
        self.layer_idx = int(layer_idx)
        self.d_model = int(router.d_model)  # type: ignore[arg-type]
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, int(rank)))
        self.target_keywords = tuple(target_keywords)
        self.modules_list = nn.ModuleList()
        self.token_decay: TokenDecayGate | None = None
        self._runner = [runner]
        self._handles: list[tuple[nn.Module, str, nn.Module]] = []
        self._shapes: list[tuple[int, int]] = []
        self._ctx: tuple[torch.Tensor, torch.Tensor] | None = None
        self._attached = False

    @property
    def num_tasks(self) -> int:
        return len(self.modules_list)

    def attach(self) -> "RoutedPerTaskTailLoRA":
        if self._attached:
            return self
        runner = self._runner[0]
        self._handles.clear()
        self._shapes.clear()
        for blk in runner.tail_layers:
            for mod_name, module in list(blk.named_modules()):
                if not mod_name or mod_name.split(".")[-1] not in self.target_keywords:
                    continue
                if not isinstance(module, nn.Linear):
                    continue
                parent = blk
                parts = mod_name.split(".")
                for p_name in parts[:-1]:
                    parent = getattr(parent, p_name)
                wrapper = _RoutedLoRALinear(module, self, len(self._shapes))
                setattr(parent, parts[-1], wrapper)
                self._handles.append((parent, parts[-1], module))
                self._shapes.append((int(module.in_features), int(module.out_features)))
        if not self._handles:
            raise RuntimeError(f"RoutedPerTaskTailLoRA matched 0 nn.Linear modules for {self.target_keywords}.")
        self._attached = True
        return self

    def detach(self) -> None:
        if not self._attached:
            return
        for parent, attr_name, orig_mod in self._handles:
            setattr(parent, attr_name, orig_mod)
        self._handles.clear()
        self._ctx = None
        self._attached = False

    def __enter__(self) -> "RoutedPerTaskTailLoRA":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    def add_task_module(self, *, seed: int = 42) -> _LoRATaskParams:
        if not self._attached:
            raise RuntimeError("attach() the routed LoRA before adding task modules.")
        for m in self.modules_list:
            for p in m.parameters():
                p.requires_grad_(False)
        dev = self._handles[0][2].weight.device  # type: ignore[union-attr]
        mod = _LoRATaskParams(self._shapes, rank=self.rank, seed=int(seed), device=dev)
        self.modules_list.append(mod)
        return mod

    def forward_active_task_train(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None,
        task_slot: int,
        *,
        min_train_gate: float = 0.25,
    ) -> torch.Tensor:
        gate = _router_train_gate(self.router, h_at_hook, int(task_slot), min_train_gate=min_train_gate)[..., 0]  # (B, S)
        if content_mask is not None:
            gate = gate * content_mask.to(device=gate.device, dtype=torch.float32)
        idx = torch.full(gate.shape, int(task_slot), dtype=torch.long, device=gate.device)
        self._ctx = (idx, gate)
        return h_at_hook

    def forward(self, h_at_hook: torch.Tensor, content_mask: torch.Tensor | None = None, **_: Any) -> torch.Tensor:
        if len(self.modules_list) == 0 or int(self.router.num_tasks) == 0:  # type: ignore[arg-type]
            self._ctx = None
            return h_at_hook
        idx, gate = _router_top1(self.router, h_at_hook)
        if content_mask is not None:
            cm = content_mask.to(device=gate.device)
            gate = gate * cm.float()
            idx = torch.where(cm.bool(), idx, torch.full_like(idx, -1))
        self._ctx = (idx, gate)
        return h_at_hook

    def num_active_parameters(self) -> int:
        val_p = sum(int(p.numel()) for p in self.modules_list.parameters())
        return int(val_p + self.router.num_key_parameters())  # type: ignore[operator]


PEFTKind = Literal["loreft_r4", "loreft_r1", "olora_qv", "lora_qv"]


class ContinualPEFTController:
    """Unified lifecycle wrapper over Paper 3's ``LoReFTAdapter``, ``ContinualOLoRA``, ``ContinualTailLoRA``.

    Reuses ``llm_efe_picbreeder.grafting.baselines_graft`` strictly read-only across
    both 6-task (Suite C1) and 12-task (Suite C2) continual streams while guaranteeing
    100% frozen base-weight restoration on ``detach()`` / context exit.
    """

    def __init__(
        self,
        kind: PEFTKind,
        runner: CachedTailRunner,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        lambda_orth: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.kind: PEFTKind = kind
        self.runner = runner
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lambda_orth = float(lambda_orth)
        self.seed = int(seed)

        self.loreft: LoReFTAdapter | None = None
        self.lora: ContinualTailLoRA | None = None
        self.olora: ContinualOLoRA | None = None

        if kind in ("loreft_r4", "loreft_r1"):
            r_eff = 1 if kind == "loreft_r1" else int(rank)
            self.loreft = LoReFTAdapter(runner.d_model, rank=r_eff, seed=seed, device=runner.device)
        elif kind == "olora_qv":
            self.olora = ContinualOLoRA(
                runner,
                rank=self.rank,
                alpha=self.alpha,
                lambda_orth=self.lambda_orth,
                seed=seed,
            )
            self.lora = self.olora
        elif kind == "lora_qv":
            self.lora = ContinualTailLoRA(
                runner,
                rank=self.rank,
                alpha=self.alpha,
                seed=seed,
            )
        else:
            raise ValueError(f"Unsupported PEFTKind {kind!r}.")

    def attach(self) -> "ContinualPEFTController":
        if self.lora is not None:
            self.lora.attach()
        return self

    def detach(self) -> None:
        if self.lora is not None:
            self.lora.detach()

    def __enter__(self) -> "ContinualPEFTController":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()

    def parameters(self) -> list[nn.Parameter]:
        if self.loreft is not None:
            return list(self.loreft.parameters())
        assert self.lora is not None
        return self.lora.parameters()

    def num_active_parameters(self) -> int:
        if self.loreft is not None:
            return self.loreft.num_trainable_parameters()
        assert self.lora is not None
        return self.lora.num_trainable_parameters()

    def apply_hook_residual(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.loreft is not None:
            return self.loreft(h_at_hook, content_mask)
        return h_at_hook

    def extra_regularization_loss(self) -> torch.Tensor:
        if self.olora is not None:
            return self.olora.orthogonality_loss()
        return torch.zeros((), dtype=torch.float32, device=self.runner.device)

    def on_task_complete(self) -> int:
        """Record completed task subspace for ``O-LoRA`` (no-op for ``LoRA`` / ``LoReFT``)."""
        if self.olora is not None:
            return self.olora.record_task_subspace()
        return 0


def build_p4_loreft(runner: CachedTailRunner, *, rank: int = 4, seed: int = 42) -> ContinualPEFTController:
    kind: PEFTKind = "loreft_r1" if int(rank) == 1 else "loreft_r4"
    return ContinualPEFTController(kind, runner, rank=int(rank), seed=seed)


def build_p4_olora(
    runner: CachedTailRunner,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    lambda_orth: float = 0.5,
    seed: int = 42,
) -> ContinualPEFTController:
    return ContinualPEFTController(
        "olora_qv", runner, rank=int(rank), alpha=float(alpha), lambda_orth=float(lambda_orth), seed=seed
    )


def build_p4_lora(
    runner: CachedTailRunner,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    seed: int = 42,
) -> ContinualPEFTController:
    return ContinualPEFTController("lora_qv", runner, rank=int(rank), alpha=float(alpha), seed=seed)


__all__ = [
    "ContinualPEFTController",
    "GRACEAdapter",
    "PEFTKind",
    "RoutedPerTaskLoReFTGraft",
    "RoutedPerTaskTailLoRA",
    "WISEAdapter",
    "build_p4_lora",
    "build_p4_loreft",
    "build_p4_olora",
    "compute_off_topic_kl_reg",
]

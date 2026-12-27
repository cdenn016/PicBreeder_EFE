"""Trigger-Gated Free-Residual Key-Value Grafts (Lever 3b) & Multi-Layer Ensemble.

Implements the exact confound-free free-residual write control (``KVFreeResidualGraft``,
rank ``r=1`` and ``r=4``) sharing the **exact same** ``BaseTriggerGate`` (including
``HybridSAEKeyGate``), ``SmoothDeadzoneCap``, and ``TokenDecayGate`` as
``DynamicModularSAEGraft`` so Paper 4's ``2 x 2`` Write Space x Temporal Gating
factorial isolates SAE dark matter cleanly with zero routing or radius confounds.

Also provides ``MultiLayerGraftEnsemble`` for simultaneous multi-layer grafting
(e.g., ``L13 + L17 + L22`` on ``google/gemma-3-1b-pt``) with synchronized
piecewise tail execution and KV-cached autoregressive generation with token decay.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_efe_picbreeder.grafting.sae_span_graft import SmoothDeadzoneCap
from llm_efe_picbreeder.grafting.tail_runner import CachedPrefixBatch, CachedTailRunner
from llm_efe_picbreeder.plasticity.trigger_routing import (
    AutoregressiveDecayContext,
    BaseTriggerGate,
    TokenDecayGate,
    unit_norm_h,
)


class FreeResidualTaskValueModule(nn.Module):
    """Single task's low-rank residual read -> unconstrained ``R^d`` write block.

    Exact parameter count per task: ``r * (2 * d_model + 1)`` (e.g. ``r=1`` -> ``2,305``
    at ``d=1152``; ``r=4`` -> ``9,220`` at ``d=1152``), with zero-initialized ``W_val``
    so step-0 perturbation is bitwise ``0.0``.
    """

    def __init__(
        self,
        d_model: int,
        *,
        rank: int = 4,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if int(rank) < 1:
            raise ValueError(f"rank must be >= 1, got {rank}.")
        self.d_model = int(d_model)
        self.rank = int(rank)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        v_init = torch.randn((self.rank, self.d_model), generator=gen, dtype=torch.float32) * (
            0.05 / math.sqrt(float(self.d_model))
        )
        self.V = nn.Parameter(v_init)
        self.b = nn.Parameter(torch.zeros((self.rank,), dtype=torch.float32))
        # Zero-init unconstrained write basis -> exact identity at step 0!
        self.W_val = nn.Parameter(torch.zeros((self.rank, self.d_model), dtype=torch.float32))

    def compute_v_tilde(self, x_centered: torch.Tensor) -> torch.Tensor:
        z = F.linear(x_centered, self.V, self.b)  # (..., r)
        return torch.matmul(z, self.W_val)  # (..., d_model)

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


class KVFreeResidualGraft(nn.Module):
    """Trigger-gated free-residual Key-Value graft (Lever 3b, rank ``r=1`` or ``r=4``).

    Shares the EXACT SAME ``BaseTriggerGate`` (e.g. ``HybridSAEKeyGate``),
    ``SmoothDeadzoneCap`` (masked-before-``sqrt`` safe norm ``sq > 1e-24``), and
    optional ``TokenDecayGate`` (default ``s0=3, lambda=0.5``) as ``DynamicModularSAEGraft``
    so ``2 x 2`` Write Space x Temporal Gating experiments have zero confounds.
    """

    def __init__(
        self,
        router: BaseTriggerGate,
        mu_off: torch.Tensor,
        *,
        layer_idx: int = 17,
        rank: int = 4,
        rho_cap: float = 1.0,
        token_decay: TokenDecayGate | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.d_model = int(router.d_model)
        self.rank = int(rank)
        self.rho_cap = float(rho_cap)
        self.router = router
        self.token_decay = token_decay
        self.cap = SmoothDeadzoneCap(tau_gate=0.0, delta_dz=0.0, rho=float(rho_cap), cap_mode="smooth")
        self.register_buffer("mu_off", mu_off.detach().float().clone())
        self.modules_list = nn.ModuleList()
        self._ar_decay_ctx: AutoregressiveDecayContext | None = None

    @property
    def num_tasks(self) -> int:
        return len(self.modules_list)

    def set_token_decay(self, decay_gate: TokenDecayGate | None) -> None:
        self.token_decay = decay_gate

    def set_autoregressive_context(self, ctx: AutoregressiveDecayContext | None) -> None:
        self._ar_decay_ctx = ctx

    def with_router(self, new_router: BaseTriggerGate) -> "KVFreeResidualGraft":
        """Zero-retrain shallow view swapping the router while sharing exact trained value weights."""
        if int(new_router.d_model) != self.d_model:
            raise ValueError(f"new_router.d_model={new_router.d_model} != self.d_model={self.d_model}.")
        view = KVFreeResidualGraft(
            router=new_router,
            mu_off=self.mu_off,
            layer_idx=self.layer_idx,
            rank=self.rank,
            rho_cap=self.rho_cap,
            token_decay=self.token_decay,
        )
        view.modules_list = self.modules_list
        return view

    def with_token_decay(self, decay_gate: TokenDecayGate | None) -> "KVFreeResidualGraft":
        """Zero-retrain shallow view swapping temporal decay on identical trained weights."""
        view = KVFreeResidualGraft(
            router=self.router,
            mu_off=self.mu_off,
            layer_idx=self.layer_idx,
            rank=self.rank,
            rho_cap=self.rho_cap,
            token_decay=decay_gate,
        )
        view.modules_list = self.modules_list
        return view

    def add_task_module(self, *, seed: int = 42) -> FreeResidualTaskValueModule:
        """Freeze all prior task value modules and append a zero-init rank-``r`` residual module."""
        for m in self.modules_list:
            for p in m.parameters():
                p.requires_grad_(False)
        mod = FreeResidualTaskValueModule(self.d_model, rank=self.rank, seed=seed)
        mod.to(self.mu_off.device)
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
        """Fast differentiable forward during training of active module ``task_slot``."""
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        slot = int(task_slot)
        mod: FreeResidualTaskValueModule = self.modules_list[slot]  # type: ignore[assignment]
        xn = unit_norm_h(h_at_hook) - self.mu_off.to(orig_dev)

        with torch.no_grad():
            if hasattr(self.router, "score_single_task"):
                z_k = self.router.score_single_task(h_at_hook, slot)  # type: ignore[operator]
                beta = float(getattr(self.router, "beta_soft", 2.0))
                gate = torch.tanh(F.relu(z_k) * beta).clamp(min=float(min_train_gate)).unsqueeze(-1)
            else:
                rout = self.router.route(h_at_hook, top1_only=False)
                if rout.gate_weights.shape[-1] > slot:
                    gate = rout.gate_weights[..., slot].clamp(min=float(min_train_gate)).unsqueeze(-1)
                else:
                    gate = torch.ones(h_at_hook.shape[:-1] + (1,), dtype=torch.float32, device=orig_dev)

        v_tilde = gate * mod.compute_v_tilde(xn)
        hn = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
        dh = self.cap.apply_radial_cap(v_tilde, hn)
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
        routing: Any = None,
    ) -> torch.Tensor:
        """Compute continual residual perturbation ``delta_h`` (exact bitwise ``0.0`` when dormant!).

        ``routing`` is the output of ``self.router`` on these states, for a caller that has it already."""
        if self._ar_decay_ctx is not None and advance_ar_context and h_at_hook.ndim >= 2:
            self._ar_decay_ctx.advance_for_seq_len(int(h_at_hook.shape[1]))

        n_tasks = len(self.modules_list)
        if n_tasks == 0 or self.router.num_tasks == 0:
            return torch.zeros_like(h_at_hook, dtype=torch.float32)

        orig_dev = h_at_hook.device
        rout = self.router.route(h_at_hook, top1_only=True) if routing is None else routing
        active = rout.active_mask
        if not bool(active.any().item()):
            return torch.zeros_like(h_at_hook, dtype=torch.float32)

        xn = unit_norm_h(h_at_hook) - self.mu_off.to(orig_dev)
        lead_shape = xn.shape[:-1]
        xn_flat = xn.reshape(-1, self.d_model)
        hn_flat = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True).reshape(-1, 1)
        active_flat = active.reshape(-1)
        best_idx_flat = rout.best_task_idx.reshape(-1)
        best_gate_flat = rout.best_task_gate.reshape(-1, 1)

        dh_flat = torch.zeros_like(xn_flat)
        for t_idx in torch.unique(best_idx_flat[active_flat]).tolist():  # ascending, one host transfer
            if t_idx >= n_tasks:
                continue
            mod = self.modules_list[t_idx]
            assert isinstance(mod, FreeResidualTaskValueModule)
            pos_idx = torch.nonzero(active_flat & (best_idx_flat == t_idx), as_tuple=False).reshape(-1)
            x_sel = xn_flat.index_select(0, pos_idx)
            hn_sel = hn_flat.index_select(0, pos_idx)
            g_sel = best_gate_flat.index_select(0, pos_idx)
            v_sel = g_sel * mod.compute_v_tilde(x_sel)
            dh_sel = self.cap.apply_radial_cap(v_sel, hn_sel)
            dh_flat.index_copy_(0, pos_idx, dh_sel)

        dh = dh_flat.reshape(*lead_shape, self.d_model)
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
        val_p = sum(m.num_parameters() for m in self.modules_list)  # type: ignore[union-attr]
        return int(val_p + self.router.num_key_parameters())


def match_edit_norm(dh_free: torch.Tensor, dh_ref: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    r"""Rescale each free-residual edit to the norm of the reference edit at the same token.

    Returns $\Delta h_{\mathrm{nm}} = \Delta h_{\mathrm{free}} \, \lVert \Delta h_{\mathrm{ref}} \rVert /
    \sqrt{\lVert \Delta h_{\mathrm{free}} \rVert^2 + \epsilon^2}$ per token, so the direction is the free
    module's and the magnitude is the reference (SAE-span) arm's. Tokens where either edit is zero stay zero.
    Shapes: ``dh_free``, ``dh_ref`` ``(..., d_model)`` float32; output ``(..., d_model)``.
    """
    n_free = torch.sqrt((dh_free * dh_free).sum(dim=-1, keepdim=True) + float(eps) ** 2)  # (..., 1)
    n_ref = torch.linalg.vector_norm(dh_ref.detach().float(), dim=-1, keepdim=True)  # (..., 1)
    return dh_free * (n_ref / n_free)


class NormMatchedFreeResidualGraft(KVFreeResidualGraft):
    r"""Free-residual control whose per-token edit norm equals the SAE-span arm's edit norm.

    The write direction comes from a trainable rank-``r`` free-residual module (as in
    ``KVFreeResidualGraft``); the magnitude at every token is copied from the frozen task module of a
    trained reference ``DynamicModularSAEGraft`` evaluated with THIS graft's router and gate, via
    ``match_edit_norm``. Because the router here is constructed and registered identically to the
    reference arm's router, the reference magnitude at step ``t`` equals the SAE-span arm's own edit
    norm at step ``t`` (prior SAE modules are frozen after their task). This separates span containment
    from edit magnitude. Gradients flow only through the free direction; the reference is ``no_grad``.
    """

    def __init__(
        self,
        router: BaseTriggerGate,
        mu_off: torch.Tensor,
        reference: nn.Module,
        *,
        layer_idx: int = 17,
        rank: int = 4,
        rho_cap: float = 1.0,
        token_decay: TokenDecayGate | None = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__(router, mu_off, layer_idx=layer_idx, rank=rank, rho_cap=rho_cap, token_decay=token_decay)
        if not hasattr(reference, "modules_list") or not hasattr(reference, "with_router"):
            raise TypeError("reference must be a trained DynamicModularSAEGraft (needs modules_list and with_router).")
        if int(getattr(reference, "d_model", -1)) != self.d_model:
            raise ValueError("reference graft d_model does not match the router d_model.")
        # Plain list so the reference is neither a registered submodule nor counted as a parameter.
        self._reference: list[nn.Module] = [reference]
        self.norm_eps = float(norm_eps)

    @property
    def reference(self) -> nn.Module:
        return self._reference[0]

    def _reference_view(self) -> nn.Module:
        view = self.reference.with_router(self.router)  # type: ignore[operator]
        view.set_token_decay(None)  # type: ignore[operator]
        view.set_autoregressive_context(None)  # type: ignore[operator]
        return view

    def _clone_view(self, router: BaseTriggerGate, decay_gate: TokenDecayGate | None) -> "NormMatchedFreeResidualGraft":
        view = NormMatchedFreeResidualGraft(
            router,
            self.mu_off,
            self.reference,
            layer_idx=self.layer_idx,
            rank=self.rank,
            rho_cap=self.rho_cap,
            token_decay=decay_gate,
            norm_eps=self.norm_eps,
        )
        view.modules_list = self.modules_list
        return view

    def with_router(self, new_router: BaseTriggerGate) -> "NormMatchedFreeResidualGraft":  # type: ignore[override]
        if int(new_router.d_model) != self.d_model:
            raise ValueError(f"new_router.d_model={new_router.d_model} != self.d_model={self.d_model}.")
        return self._clone_view(new_router, self.token_decay)

    def with_token_decay(self, decay_gate: TokenDecayGate | None) -> "NormMatchedFreeResidualGraft":  # type: ignore[override]
        return self._clone_view(self.router, decay_gate)

    def forward_active_task_train(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None,
        task_slot: int,
        *,
        min_train_gate: float = 0.25,
    ) -> torch.Tensor:
        """Differentiable training forward of module ``task_slot`` with the reference module's edit norm."""
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        slot = int(task_slot)
        mod: FreeResidualTaskValueModule = self.modules_list[slot]  # type: ignore[assignment]
        ref = self.reference
        if slot >= len(ref.modules_list):  # type: ignore[arg-type]
            raise RuntimeError(f"reference graft has no trained module for task slot {slot}.")
        ref_mod = ref.modules_list[slot]  # type: ignore[index]
        xn = unit_norm_h(h_at_hook) - self.mu_off.to(orig_dev)  # (B, S, d)
        hn = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)  # (B, S, 1)

        with torch.no_grad():
            if hasattr(self.router, "score_single_task"):
                z_k = self.router.score_single_task(h_at_hook, slot)  # type: ignore[operator]
                beta = float(getattr(self.router, "beta_soft", 2.0))
                gate = torch.tanh(F.relu(z_k) * beta).clamp(min=float(min_train_gate)).unsqueeze(-1)
            else:
                rout = self.router.route(h_at_hook, top1_only=False)
                if rout.gate_weights.shape[-1] > slot:
                    gate = rout.gate_weights[..., slot].clamp(min=float(min_train_gate)).unsqueeze(-1)
                else:
                    gate = torch.ones(h_at_hook.shape[:-1] + (1,), dtype=torch.float32, device=orig_dev)
            xn_ref = unit_norm_h(h_at_hook) - ref.mu_off.to(orig_dev)  # type: ignore[union-attr]
            dh_ref = ref.cap.apply_radial_cap(gate * ref_mod.compute_v_tilde(xn_ref), hn)  # type: ignore[union-attr]

        dh_free = self.cap.apply_radial_cap(gate * mod.compute_v_tilde(xn), hn)  # (B, S, d)
        dh = match_edit_norm(dh_free, dh_ref, eps=self.norm_eps)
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
        """Routed edit with the free direction and the reference (SAE-span) per-token norm."""
        if self._ar_decay_ctx is not None and advance_ar_context and h_at_hook.ndim >= 2:
            self._ar_decay_ctx.advance_for_seq_len(int(h_at_hook.shape[1]))
        saved_decay, saved_ctx = self.token_decay, self._ar_decay_ctx
        self.token_decay, self._ar_decay_ctx = None, None
        ref = self._reference_view()
        # The reference has the same router: route once for both.
        rout = None
        if self.modules_list and ref.modules_list and ref.router is self.router and self.router.num_tasks > 0:
            rout = self.router.route(h_at_hook, top1_only=True)
        try:
            dh_free = super().forward_delta(h_at_hook, None, advance_ar_context=False, routing=rout)  # (B, S, d)
        finally:
            self.token_decay, self._ar_decay_ctx = saved_decay, saved_ctx
        with torch.no_grad():
            shared = {} if rout is None else {"routing": rout}
            dh_ref = ref.forward_delta(h_at_hook, None, advance_ar_context=False, **shared)  # type: ignore[operator]
        dh = match_edit_norm(dh_free, dh_ref.to(device=dh_free.device, dtype=torch.float32), eps=self.norm_eps)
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
            dh = dh * content_mask.to(device=h_at_hook.device, dtype=torch.float32).unsqueeze(-1)
        return dh


# ---------------------------------------------------------------------------
# Multi-Layer Graft Ensemble (e.g. L13 + L17 + L22 on Gemma-3-1B)
# ---------------------------------------------------------------------------


class MultiLayerGraftEnsemble(nn.Module):
    """Coordinates simultaneous grafts across sorted residual-post layer sites."""

    def __init__(self, grafts_by_layer: dict[int, nn.Module]) -> None:
        super().__init__()
        if not grafts_by_layer:
            raise ValueError("grafts_by_layer must be non-empty.")
        self.layer_indices: tuple[int, ...] = tuple(sorted(int(k) for k in grafts_by_layer.keys()))
        self.grafts = nn.ModuleDict({str(k): grafts_by_layer[k] for k in self.layer_indices})

    def get_layer(self, layer_idx: int) -> nn.Module:
        return self.grafts[str(int(layer_idx))]

    def as_layer_dict(self) -> dict[int, nn.Module]:
        return {k: self.grafts[str(k)] for k in self.layer_indices}

    def set_token_decay(self, decay_gate: TokenDecayGate | None) -> None:
        for k in self.layer_indices:
            mod = self.grafts[str(k)]
            if hasattr(mod, "set_token_decay"):
                mod.set_token_decay(decay_gate)  # type: ignore[operator]

    def forward_piecewise_tail(
        self,
        runner: CachedTailRunner,
        h_start: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        task_slot_train: int | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        on_site: Callable[[int, torch.Tensor], None] | None = None,
        stop_at_last_site: bool = False,
    ) -> torch.Tensor:
        """Run piecewise frozen tail from ``min(layer_indices)`` to final layer (autograd-safe!).

        ``on_site(layer, h)`` receives the state that enters each site before the edit of that site.
        ``stop_at_last_site`` returns the state behind the last site without the layers that follow it.
        """
        cm = cached_prefix.content_mask
        h = h_start.to(device=runner.device, dtype=runner.dtype)
        sites = self.layer_indices
        if sites[0] < 0 or sites[-1] >= runner.num_layers:
            raise ValueError(f"Ensemble layer_indices={sites} out of range [0, {runner.num_layers - 1}].")
        is_pre = runner.hook_site == "resid_pre"

        for i_s, l_idx in enumerate(sites):
            mod = self.grafts[str(l_idx)]
            if on_site is not None:
                on_site(l_idx, h)
            if task_slot_train is not None and hasattr(mod, "forward_active_task_train"):
                h = mod.forward_active_task_train(h, cm, int(task_slot_train))  # type: ignore[operator]
            elif prompt_last_positions is not None and hasattr(mod, "forward_delta"):
                dh = mod.forward_delta(h, cm, prompt_last_positions=prompt_last_positions)  # type: ignore[operator]
                h = h + dh.to(device=h.device, dtype=h.dtype)
            elif prompt_last_positions is not None and getattr(mod, "token_decay", None) is not None:
                dh = (mod(h, cm) - h).float()
                dh = mod.token_decay.apply(dh, prompt_last_positions=prompt_last_positions)  # type: ignore[union-attr]
                h = h + dh.to(device=h.device, dtype=h.dtype)
            else:
                h = mod(h, cm)
            if stop_at_last_site and i_s + 1 == len(sites):
                return h
            next_start = l_idx if is_pre else l_idx + 1
            next_end = (
                (sites[i_s + 1] if is_pre else sites[i_s + 1] + 1)
                if (i_s + 1 < len(sites))
                else runner.num_layers
            )
            if next_start < next_end:
                h, _ = runner._run_layers(h, next_start, next_end, cached_prefix.tail_ctx)
        return h

    def _resolve_decay_gate(self, explicit_gate: TokenDecayGate | None) -> TokenDecayGate | None:
        if explicit_gate is not None:
            return explicit_gate
        for k in self.layer_indices:
            g = getattr(self.grafts[str(k)], "token_decay", None)
            if g is not None:
                return g
        return None

    def num_active_parameters(self) -> int:
        total = 0
        for k in self.layer_indices:
            mod = self.grafts[str(k)]
            if hasattr(mod, "num_active_parameters"):
                total += int(mod.num_active_parameters())  # type: ignore[operator]
            else:
                total += sum(int(p.numel()) for p in mod.parameters())
        return total

    @torch.no_grad()
    def generate_grafted(
        self,
        runner: CachedTailRunner,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 48,
        max_prompt_length: int = 64,
        decay_gate: TokenDecayGate | None = None,
    ) -> list[str]:
        """KV-cached greedy generation with synchronized multi-layer forward hooks & decay."""
        prompt_list = [str(p) for p in prompts]
        if not prompt_list:
            return []
        input_ids, attn_mask, prefill_cmask = runner.tokenize_prompts(
            prompt_list, max_length=max_prompt_length, padding_side="left"
        )
        b_size, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])

        eff_decay = self._resolve_decay_gate(decay_gate)
        ar_ctx = AutoregressiveDecayContext(eff_decay) if eff_decay is not None else None
        if ar_ctx is not None:
            ar_ctx.reset(prompt_len)

        handles: list[Any] = []
        first_layer = self.layer_indices[0]
        is_pre = runner.hook_site == "resid_pre"

        def _make_hook(l_idx: int, g_mod: nn.Module) -> Callable[..., Any]:
            prefill_done = False

            def _apply_h(h_tensor: torch.Tensor) -> torch.Tensor:
                nonlocal prefill_done
                cur_s = int(h_tensor.shape[1])
                is_prefill = (not prefill_done) and (cur_s == prompt_len)
                if is_prefill:
                    prefill_done = True
                    cm = prefill_cmask.to(device=h_tensor.device)
                elif cur_s == 1:
                    prefill_done = True
                    cm = torch.ones((int(h_tensor.shape[0]), 1), dtype=torch.bool, device=h_tensor.device)
                elif cur_s > prompt_len:
                    prefill_done = True
                    extra = torch.ones(
                        (int(h_tensor.shape[0]), cur_s - prompt_len), dtype=torch.bool, device=h_tensor.device
                    )
                    cm = torch.cat([prefill_cmask.to(device=h_tensor.device), extra], dim=1)
                else:
                    cm = torch.ones(h_tensor.shape[:2], dtype=torch.bool, device=h_tensor.device)
                    if runner.prepend_bos and cur_s > 0:
                        cm[:, 0] = False

                if ar_ctx is not None:
                    # Advance decode counter exactly once per token at earliest hooked layer, even if dormant!
                    if l_idx == first_layer:
                        ar_ctx.advance_for_seq_len(cur_s)
                    if hasattr(g_mod, "set_autoregressive_context") and hasattr(g_mod, "forward_delta"):
                        dh = g_mod.forward_delta(
                            h_tensor, cm, advance_ar_context=False
                        )  # type: ignore[operator]
                    else:
                        dh = (g_mod(h_tensor, cm) - h_tensor).float()
                        dh = ar_ctx.step_and_scale(dh, advance=False)
                    return h_tensor + dh.to(device=h_tensor.device, dtype=h_tensor.dtype)
                return g_mod(h_tensor, cm).to(device=h_tensor.device, dtype=h_tensor.dtype)

            if is_pre:
                def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                    return (_apply_h(inp[0]),) + inp[1:]

                return _pre_hook

            def _post_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                h_tensor = output[0] if isinstance(output, tuple) else output
                h_new = _apply_h(h_tensor)
                if isinstance(output, tuple):
                    return (h_new,) + output[1:]
                return h_new

            return _post_hook

        try:
            for l_idx in self.layer_indices:
                g_mod = self.grafts[str(l_idx)]
                if ar_ctx is not None and hasattr(g_mod, "set_autoregressive_context"):
                    g_mod.set_autoregressive_context(ar_ctx)  # type: ignore[operator]
                hk = _make_hook(l_idx, g_mod)
                if is_pre:
                    handles.append(runner._layers[l_idx].register_forward_pre_hook(hk))
                else:
                    handles.append(runner._layers[l_idx].register_forward_hook(hk))
            full_out = runner.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
                pad_token_id=int(runner.tokenizer.pad_token_id),
            )
        finally:
            for h in handles:
                h.remove()
            for l_idx in self.layer_indices:
                g_mod = self.grafts[str(l_idx)]
                if hasattr(g_mod, "set_autoregressive_context"):
                    g_mod.set_autoregressive_context(None)  # type: ignore[operator]

        new_ids = full_out[:, prompt_len:]
        return [runner.tokenizer.decode(new_ids[i].tolist(), skip_special_tokens=True) for i in range(b_size)]


__all__ = [
    "FreeResidualTaskValueModule",
    "KVFreeResidualGraft",
    "MultiLayerGraftEnsemble",
    "NormMatchedFreeResidualGraft",
    "match_edit_norm",
]

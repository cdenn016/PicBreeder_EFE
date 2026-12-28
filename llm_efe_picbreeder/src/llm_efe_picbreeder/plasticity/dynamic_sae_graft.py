"""Task-Adaptive Dynamic SAE-Atom Modular Grafting (Lever 2a/3a) & Shared-Bank UFR (Suite C3).

Implements Paper 4 Theorems 1 and 4 on top of frozen pretrained LLM residual streams:

  1. ``load_cached_sae``:
       Unified zero-download loader for all three cached SAE families with strict
       ``apply_b_dec_to_input`` & ``center_input_mean`` invariant assertions:
         - ``gemma_scope2`` (Gemma-3-1B L13/L17/L22 16k): ``apply_b_dec=False``
         - ``chanind_matryoshka`` (Gemma-2-2B L20 32k): ``apply_b_dec=True``
         - ``gemma_scope1`` (Gemma-2-2B L20 16k L0=38 / L0=71): ``apply_b_dec=False``

  2. ``recruit_differential_sae_atoms`` & ``recruit_nested_sae_atoms``:
       Task-adaptive differential atom recruitment (Theorem 1 Part 3) for
       ``m in {8, 16, 64, 256}`` with background fire-rate penalty ``-lambda_bg * r_off``,
       logging intra-block minimum singular value ``sigma_min`` for Theorem 1 Part 4.

  3. ``DynamicModularSAEGraft``:
       Modular per-task trigger-gated SAE-span graft pairing any Theorem 3 router
       (``HybridSAEKeyGate``, ``SoftSAEDifferentialGate``, ``ShrinkageLDAGate``,
       ``GraceCosineBallGate``) with Paper 3's ``SmoothDeadzoneCap`` (masked-before-``sqrt``
       safe norm ``sq > 1e-24``), strict BOS/pad exclusion, bitwise ``0.0`` dormancy,
       and optional Theorem 2 ``TokenDecayGate`` / ``AutoregressiveDecayContext``.
       Supports zero-retrain ``with_router(...)`` and ``with_token_decay(...)`` views!

  4. Suite C3 Unfrozen Shared-Bank High-Plasticity Architectures (Theorem 4):
       - ``SharedBankUFR`` (block-structured sparse-DAG mask + optional exact-edge-matched
         ``bridge_frac`` inter-block bridge swap, e.g. ``5%`` bridge control!)
       - ``SharedBankRandomSparse`` (exact matched layerwise active edge counts!)
       - ``SharedBankDense`` (full dense connectivity)
       - ``make_shared_bank_optimizer`` supporting both ``Adam`` and matched ``Momentum-SGD``
       - Mechanistic Theorem 4 audits: ``compute_shared_bank_conduit_stats`` and
         ``compute_shared_bank_w2_grad_overlap``.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_efe_picbreeder.grafting.sae_span_graft import SmoothDeadzoneCap
from llm_efe_picbreeder.plasticity.trigger_routing import (
    AutoregressiveDecayContext,
    BaseTriggerGate,
    LayerBackgroundStats,
    TokenDecayGate,
    unit_norm_h,
)
from llm_efe_picbreeder.teacher.pure_sae import (
    PureTorchSAE,
    load_chanind_matryoshka_sae,
    load_gemma_scope1_sae,
    load_gemma_scope2_sae,
)

SAELoaderKind = Literal["gemma_scope2", "chanind_matryoshka", "gemma_scope1"]
SharedTopology = Literal["ufr", "randsparse", "dense"]


# ---------------------------------------------------------------------------
# 1. Unified Zero-Download Cached SAE Loader (Strict apply_b_dec Guards!)
# ---------------------------------------------------------------------------


def load_cached_sae(
    sae_loader: SAELoaderKind,
    *,
    layer: int,
    repo_id: str | None = None,
    width: str = "16k",
    l0: str = "medium",
    average_l0: int = 38,
    variant: Literal["standard", "snap"] = "standard",
    site: str = "resid_post",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    local_files_only: bool = True,
) -> PureTorchSAE:
    """Load any Paper 4 cached SAE dictionary and strictly verify ``apply_b_dec``."""
    if sae_loader == "gemma_scope2":
        sae = load_gemma_scope2_sae(
            repo_id=repo_id or "google/gemma-scope-2-1b-pt",
            layer=int(layer),
            width=str(width),
            l0=str(l0),
            site=str(site),
            dtype=dtype,
            device=device,
            local_files_only=bool(local_files_only),
        )
        if sae.apply_b_dec_to_input or sae.center_input_mean:
            raise AssertionError("Gemma Scope 2 SAE MUST have apply_b_dec_to_input=False, center_input_mean=False.")
        return sae

    if sae_loader == "chanind_matryoshka":
        sae = load_chanind_matryoshka_sae(
            layer=int(layer),
            repo_id=repo_id or "chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40",
            variant=variant,
            dtype=dtype,
            device=device,
            local_files_only=bool(local_files_only),
        )
        if (not sae.apply_b_dec_to_input) or sae.center_input_mean:
            raise AssertionError(
                "chanind 32k Matryoshka SAE MUST have apply_b_dec_to_input=True, center_input_mean=False."
            )
        return sae

    if sae_loader == "gemma_scope1":
        sae = load_gemma_scope1_sae(
            repo_id=repo_id or "google/gemma-scope-2b-pt-res",
            layer=int(layer),
            width=str(width),
            average_l0=int(average_l0),
            dtype=dtype,
            device=device,
            local_files_only=bool(local_files_only),
        )
        if sae.apply_b_dec_to_input or sae.center_input_mean:
            raise AssertionError("Gemma Scope 1 SAE MUST have apply_b_dec_to_input=False, center_input_mean=False.")
        return sae

    raise ValueError(
        f"Unsupported sae_loader {sae_loader!r}; expected 'gemma_scope2', 'chanind_matryoshka', or 'gemma_scope1'."
    )


# ---------------------------------------------------------------------------
# 2. Task-Adaptive Differential SAE Atom Recruitment (Theorem 1 Parts 3 & 4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def recruit_differential_sae_atoms(
    bg: LayerBackgroundStats,
    sae: PureTorchSAE,
    h_task_valid: torch.Tensor,
    *,
    top_m: int,
    lambda_bg: float = 2.0,
    sae_batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Recruit top-``m`` differential SAE decoder atoms strictly from ``T_i.train`` vs ``off_dorm``.

    Ranks atoms by Theorem 1 Eq. (1.4)'s differential score:
      ``s_i(a) = (a_bar_{T_i} - a_bar_off) / (sigma_{off,a} + 1) - lambda_bg * r_{off,a}``.

    Returns:
      ``(top_idx [m], unit_atoms [m, d_model], stats_dict)``.
    """
    if sae.W_dec is None:
        raise RuntimeError("PureTorchSAE must include W_dec for differential atom recruitment.")
    if bg.off_sae_mean is None or bg.off_sae_std is None or bg.off_sae_fire_rate is None:
        raise RuntimeError(
            "LayerBackgroundStats must be fitted with sae!=None before recruiting differential SAE atoms."
        )

    h_flat = h_task_valid.detach().cpu().float().reshape(-1, sae.d_model)
    n_tok = int(h_flat.shape[0])
    if n_tok == 0:
        raise ValueError("h_task_valid must contain at least 1 valid token.")

    sum_a = torch.zeros((sae.d_sae,), dtype=torch.float64)
    sum_nz = torch.zeros((sae.d_sae,), dtype=torch.float64)
    bs = max(1, int(sae_batch_size))
    for start in range(0, n_tok, bs):
        a_chunk = sae.encode(h_flat[start : start + bs]).float().cpu().double()
        sum_a += a_chunk.sum(dim=0)
        sum_nz += (a_chunk > 0.0).double().sum(dim=0)
    inv_n = 1.0 / float(n_tok)
    task_mean = (sum_a * inv_n).float()
    task_fr = (sum_nz * inv_n).float()

    diff_score = (task_mean - bg.off_sae_mean.cpu()) / (bg.off_sae_std.cpu() + 1.0) - float(
        lambda_bg
    ) * bg.off_sae_fire_rate.cpu()
    k = min(int(top_m), int(sae.d_sae))
    top_vals, top_idx = torch.topk(diff_score, k=k)
    atoms = F.normalize(sae.W_dec.detach().cpu().float().index_select(0, top_idx), p=2, dim=-1, eps=1e-12)

    # Conditioning metric sigma_min of recruited block D_{T_i} (Theorem 1 Part 4)
    svals = torch.linalg.svdvals(atoms)
    sigma_min = float(svals[-1].item()) if int(svals.numel()) > 0 else 0.0
    sigma_max = float(svals[0].item()) if int(svals.numel()) > 0 else 0.0

    stats = {
        "m": float(k),
        "mean_diff_score": float(top_vals.mean().item()),
        "mean_task_fire_rate": float(task_fr.index_select(0, top_idx).mean().item()),
        "mean_off_fire_rate": float(bg.off_sae_fire_rate.cpu().index_select(0, top_idx).mean().item()),
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
    }
    return top_idx.detach().clone(), atoms.detach().clone(), stats


@torch.no_grad()
def recruit_nested_sae_atoms(
    bg: LayerBackgroundStats,
    sae: PureTorchSAE,
    h_task_valid: torch.Tensor,
    *,
    m_values: Sequence[int] = (8, 16, 64, 256),
    lambda_bg: float = 2.0,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, dict[str, float]]]:
    """Recruit strictly nested top-``m`` differential SAE blocks in a single SAE pass."""
    m_sorted = sorted(set(int(m) for m in m_values))
    max_m = max(m_sorted)
    top_idx_max, atoms_max, stats_max = recruit_differential_sae_atoms(
        bg, sae, h_task_valid, top_m=max_m, lambda_bg=lambda_bg
    )
    idx_by_m: dict[int, torch.Tensor] = {}
    atoms_by_m: dict[int, torch.Tensor] = {}
    stats_by_m: dict[int, dict[str, float]] = {}
    for m in m_sorted:
        k = min(m, int(top_idx_max.shape[0]))
        idx_m = top_idx_max[:k].clone()
        at_m = atoms_max[:k].clone()
        sv = torch.linalg.svdvals(at_m)
        idx_by_m[m] = idx_m
        atoms_by_m[m] = at_m
        stats_by_m[m] = {
            "m": float(k),
            "sigma_min": float(sv[-1].item()) if int(sv.numel()) > 0 else 0.0,
            "sigma_max": float(sv[0].item()) if int(sv.numel()) > 0 else 0.0,
            "mean_off_fire_rate": float(bg.off_sae_fire_rate.cpu().index_select(0, idx_m).mean().item())
            if bg.off_sae_fire_rate is not None
            else 0.0,
            "max_m_mean_diff_score": float(stats_max["mean_diff_score"]),
        }
    return idx_by_m, atoms_by_m, stats_by_m


@torch.no_grad()
def recruit_attributed_sae_atoms(
    bg: LayerBackgroundStats,
    sae: PureTorchSAE,
    grad_h: torch.Tensor,  # (n_tok, d_model): dL/dh of the task loss at the unedited model, content tokens
    *,
    top_m: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    r"""Top-``m`` SAE decoder atoms by the gradient of the task loss (experiment E1).

    With unit decoder directions $\hat d_j$ and the gradient $g_t = \partial L / \partial h_t$ of the task's training
    loss at the unedited model,

    $$ s_j = \frac{1}{\sigma_{\mathrm{off},j} + 1} \, \frac{1}{n} \sum_{t=1}^{n} \lvert \langle g_t, \hat d_j \rangle \rvert , $$

    where $t$ runs over the content tokens of the training prompts, the tokens on which the edit writes, and
    $\sigma_{\mathrm{off},j}$ is the standard deviation of latent $j$ on off-topic text. The sum of absolute values is
    the first-order change of the loss that a token-dependent coefficient of bounded size on $\hat d_j$ can reach.
    It follows the gradient attribution of SAE-Locked LoRA (arXiv:2612.31107, Eq. 1) with the $\sigma + 1$
    denominator of ``recruit_differential_sae_atoms``.

    Returns:
      ``(top_idx [m], unit_atoms [m, d_model], stats_dict)``.
    """
    if sae.W_dec is None:
        raise RuntimeError("PureTorchSAE must include W_dec for atom recruitment.")
    if bg.off_sae_std is None or bg.off_sae_fire_rate is None:
        raise RuntimeError("LayerBackgroundStats must be fitted with sae!=None before recruiting SAE atoms.")
    g = grad_h.detach().cpu().float().reshape(-1, sae.d_model)  # (n_tok, d)
    if int(g.shape[0]) == 0:
        raise ValueError("grad_h must contain at least 1 token.")
    decoder = F.normalize(sae.W_dec.detach().cpu().float(), p=2, dim=-1, eps=1e-12)  # (d_sae, d)
    score = (g @ decoder.T).abs().mean(dim=0) / (bg.off_sae_std.cpu().float() + 1.0)  # (d_sae,)
    k = min(int(top_m), int(sae.d_sae))
    top_vals, top_idx = torch.topk(score, k=k)
    atoms = decoder.index_select(0, top_idx)  # (m, d)
    svals = torch.linalg.svdvals(atoms)
    stats = {
        "m": float(k),
        "mean_score": float(top_vals.mean().item()),
        "mean_off_fire_rate": float(bg.off_sae_fire_rate.cpu().index_select(0, top_idx).mean().item()),
        "sigma_min": float(svals[-1].item()),
        "sigma_max": float(svals[0].item()),
    }
    return top_idx.detach().clone(), atoms.detach().clone(), stats


@torch.no_grad()
def random_orthonormal_atom_basis(m: int, d_model: int, *, seed: int) -> torch.Tensor:
    r"""Random-subspace control basis: ``m`` orthonormal rows spanning a Haar-random subspace of ``R^d``.

    Draws $G \in \mathbb{R}^{d \times m}$ with i.i.d. $\mathcal{N}(0, 1)$ entries from a fixed-seed
    generator and returns $Q^\top$ from the reduced QR factorization $G = QR$ (sign-fixed so
    $\operatorname{diag}(R) > 0$), so $Q^\top Q = I_m$ and $\operatorname{col}(Q)$ is uniformly distributed
    on the Grassmannian $\mathrm{Gr}(m, d)$. Used by the ``dyn_randsub_m{m}`` arms, which keep the dynamic
    SAE graft's parameterization, rank, router and cap but replace the SAE decoder atoms with this basis.
    Returns a float32 tensor of shape ``(m, d_model)``.
    """
    m_i, d_i = int(m), int(d_model)
    if not (1 <= m_i <= d_i):
        raise ValueError(f"random subspace rank m={m_i} must lie in [1, d_model={d_i}].")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    g = torch.randn((d_i, m_i), generator=gen, dtype=torch.float64)  # (d, m)
    q, r_tri = torch.linalg.qr(g, mode="reduced")  # q: (d, m)
    signs = torch.where(torch.diagonal(r_tri) >= 0, 1.0, -1.0).to(q.dtype)
    return (q * signs.unsqueeze(0)).T.contiguous().float()  # (m, d)


# ---------------------------------------------------------------------------
# 3. Modular Trigger-Gated SAE-Span Graft (Lever 2a / 3a)
# ---------------------------------------------------------------------------


class SAESpanTaskValueModule(nn.Module):
    """Single task's low-rank residual read -> SAE decoder-span write block.

    Writes strictly inside ``span(atom_basis)`` with zero-initialized ``U`` so
    step-0 perturbation is bitwise ``0.0`` and orthogonal leak outside ``span(D_m)``
    is ``0.0`` identically.
    """

    def __init__(
        self,
        d_model: int,
        atom_basis: torch.Tensor,  # (m, d_model)
        *,
        read_rank: int = 4,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if atom_basis.ndim != 2 or int(atom_basis.shape[1]) != int(d_model):
            raise ValueError(
                f"Expected atom_basis [m, {d_model}], got shape {tuple(atom_basis.shape)}."
            )
        self.d_model = int(d_model)
        self.read_rank = int(read_rank)
        self.num_atoms = int(atom_basis.shape[0])

        atoms_unit = F.normalize(atom_basis.detach().float(), p=2, dim=-1, eps=1e-12)
        self.register_buffer("atom_basis", atoms_unit)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        v_init = torch.randn((self.read_rank, self.d_model), generator=gen, dtype=torch.float32) * (
            0.05 / math.sqrt(float(self.d_model))
        )
        self.V = nn.Parameter(v_init)
        self.b = nn.Parameter(torch.zeros((self.read_rank,), dtype=torch.float32))
        # Zero-init U -> exact identity at initialization!
        self.U = nn.Parameter(torch.zeros((self.read_rank, self.num_atoms), dtype=torch.float32))

    def compute_v_tilde(self, x_centered: torch.Tensor) -> torch.Tensor:
        z = F.linear(x_centered, self.V, self.b)  # (..., r)
        coeffs = torch.matmul(z, self.U)  # (..., m)
        return torch.matmul(coeffs, self.atom_basis.to(device=coeffs.device, dtype=coeffs.dtype))

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


class DynamicModularSAEGraft(nn.Module):
    """Per-task modular dormant SAE-span residual graft (Lever 2a / Suite C1 & C2).

    Combines:
      - Any Theorem 3 trigger router (``HybridSAEKeyGate``, ``SoftSAEDifferentialGate``,
        ``ShrinkageLDAGate``, or ``GraceCosineBallGate``),
      - Per-task ``SAESpanTaskValueModule`` blocks (prior tasks frozen on append),
      - Paper 3's ``C^infty`` smooth radial cap ``tilde_Pi_{R_t}`` via masked-before-``sqrt``
        safe norm (``sq > 1e-24``, NaN-free everywhere!),
      - Optional Theorem 2 ``TokenDecayGate`` (e.g., ``s0=3, lambda=0.5``) and
        ``AutoregressiveDecayContext`` for 100% confound-free ``2 x 2`` fluency audits.
    """

    def __init__(
        self,
        router: BaseTriggerGate,
        mu_off: torch.Tensor,
        *,
        layer_idx: int = 17,
        read_rank: int = 4,
        rho_cap: float = 1.0,
        token_decay: TokenDecayGate | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.d_model = int(router.d_model)
        self.read_rank = int(read_rank)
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

    def with_router(self, new_router: BaseTriggerGate) -> "DynamicModularSAEGraft":
        """Create a zero-retrain shallow view sharing exact trained value modules with ``new_router``."""
        if int(new_router.d_model) != self.d_model:
            raise ValueError(f"new_router.d_model={new_router.d_model} != self.d_model={self.d_model}.")
        view = DynamicModularSAEGraft(
            router=new_router,
            mu_off=self.mu_off,
            layer_idx=self.layer_idx,
            read_rank=self.read_rank,
            rho_cap=self.rho_cap,
            token_decay=self.token_decay,
        )
        view.modules_list = self.modules_list
        return view

    def with_token_decay(self, decay_gate: TokenDecayGate | None) -> "DynamicModularSAEGraft":
        """Create a zero-retrain shallow view sharing exact router & weights with a new ``TokenDecayGate``."""
        view = DynamicModularSAEGraft(
            router=self.router,
            mu_off=self.mu_off,
            layer_idx=self.layer_idx,
            read_rank=self.read_rank,
            rho_cap=self.rho_cap,
            token_decay=decay_gate,
        )
        view.modules_list = self.modules_list
        return view

    def add_task_module(
        self,
        atom_basis: torch.Tensor,
        *,
        seed: int = 42,
    ) -> SAESpanTaskValueModule:
        """Freeze all prior task value modules and append a zero-init SAE-span module."""
        for m in self.modules_list:
            for p in m.parameters():
                p.requires_grad_(False)
        mod = SAESpanTaskValueModule(
            self.d_model,
            atom_basis,
            read_rank=self.read_rank,
            seed=seed,
        )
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
        mod: SAESpanTaskValueModule = self.modules_list[slot]  # type: ignore[assignment]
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
            assert isinstance(mod, SAESpanTaskValueModule)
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


# ---------------------------------------------------------------------------
# 4. Suite C3 Unfrozen Shared-Bank High-Plasticity Architectures (Theorem 4)
# ---------------------------------------------------------------------------


def _build_shared_bank_masks(
    topology: SharedTopology,
    *,
    n_tasks: int,
    in_per_task: int,
    hid_per_task: int,
    atoms_per_task: int,
    bridge_frac: float = 0.0,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct exact binary masks ``M1 [T*h, T*d_in]`` and ``M2 [T*m, T*h]``.

    Guarantees:
      - ``topology="ufr"`` with ``bridge_frac=0.0``: strict block-diagonal ``I_T x 1``,
        exact active edge counts ``|M1| = T*h*d_in``, ``|M2| = T*m*h``.
      - ``topology="ufr"`` with ``bridge_frac > 0`` (e.g., ``0.05``): swaps exact
        ``round(bridge_frac * |M|)`` in-block edges to off-block inter-module bridge
        edges while preserving **identical** layerwise edge counts ``|M1|, |M2|`` and
        >= 1 active edge per row!
      - ``topology="randsparse"``: uniform random placement with **identical**
        layerwise active edge counts ``|M1|, |M2|`` and >= 1 active edge per row.
      - ``topology="dense"``: all ones.
    """
    d_in = int(n_tasks) * int(in_per_task)
    d_hid = int(n_tasks) * int(hid_per_task)
    d_out = int(n_tasks) * int(atoms_per_task)
    m1 = torch.zeros((d_hid, d_in), dtype=torch.float32)
    m2 = torch.zeros((d_out, d_hid), dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)

    if topology == "dense":
        m1.fill_(1.0)
        m2.fill_(1.0)
        return m1, m2

    if topology == "ufr":
        for t in range(int(n_tasks)):
            m1[t * hid_per_task : (t + 1) * hid_per_task, t * in_per_task : (t + 1) * in_per_task] = 1.0
            m2[t * atoms_per_task : (t + 1) * atoms_per_task, t * hid_per_task : (t + 1) * hid_per_task] = 1.0

        bf = float(bridge_frac)
        if bf > 0.0:
            if not (0.0 <= bf < 1.0):
                raise ValueError(f"bridge_frac must lie in [0, 1), got {bf}.")
            for mat in (m1, m2):
                n_active = int(mat.sum().item())
                n_swap = int(round(bf * float(n_active)))
                if n_swap <= 0:
                    continue
                # Candidates for removal: active positions from rows with > 1 active edge
                # Preserve at least one active edge per row
                removable: list[tuple[int, int]] = []
                off_block: list[tuple[int, int]] = []
                n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
                for r in range(n_rows):
                    ones_c = torch.nonzero(mat[r] > 0.5, as_tuple=False).reshape(-1).tolist()
                    zeros_c = torch.nonzero(mat[r] < 0.5, as_tuple=False).reshape(-1).tolist()
                    # Keep the first in-block edge protected so every row has >= 1 edge
                    for c in ones_c[1:]:
                        removable.append((r, int(c)))
                    for c in zeros_c:
                        off_block.append((r, int(c)))
                k_swap = min(n_swap, len(removable), len(off_block))
                rem_perm = torch.randperm(len(removable), generator=gen)[:k_swap].tolist()
                add_perm = torch.randperm(len(off_block), generator=gen)[:k_swap].tolist()
                for idx_r in rem_perm:
                    rr, cc = removable[idx_r]
                    mat[rr, cc] = 0.0
                for idx_a in add_perm:
                    rr, cc = off_block[idx_a]
                    mat[rr, cc] = 1.0
        return m1, m2

    if topology == "randsparse":
        k1 = int(n_tasks) * int(hid_per_task) * int(in_per_task)
        k2 = int(n_tasks) * int(atoms_per_task) * int(hid_per_task)
        for mat, k_target in ((m1, k1), (m2, k2)):
            n_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
            for r in range(n_rows):
                col = int(torch.randint(0, n_cols, (1,), generator=gen).item())
                mat[r, col] = 1.0
            rem = k_target - int(mat.sum().item())
            if rem > 0:
                zeros = torch.nonzero(mat.reshape(-1) < 0.5, as_tuple=False).reshape(-1)
                perm = zeros[torch.randperm(int(zeros.numel()), generator=gen)[:rem]]
                mat.reshape(-1)[perm] = 1.0
        return m1, m2

    raise ValueError(f"Unknown shared-bank topology {topology!r}.")


class SharedBankPlasticityRouter(nn.Module):
    """Unfrozen shared 2-layer continual adapter ``[T*d_in -> T*h -> T*m]`` (Suite C3 / Theorem 4).

    ALL active weights remain 100% UNFROZEN across ``T_1 -> ... -> T_T`` with zero
    trigger-freeze advantage! Compares block-structured UFR (and optional ``5%``
    bridge swap), exact edge-matched Random Sparse-Mask, and Dense MLP on identical
    non-exclusive gated inputs, expanded ``T * m`` SAE decoder bank, ``C^1`` odd
    deadzone, smooth radial cap ``rho_cap``, and ``L_dorm``.
    """

    def __init__(
        self,
        bg: LayerBackgroundStats,
        *,
        topology: SharedTopology = "ufr",
        n_tasks: int = 6,
        in_per_task: int = 16,
        hid_per_task: int = 8,
        atoms_per_task: int = 64,
        bridge_frac: float = 0.0,
        rho_cap: float = 1.0,
        tau_gate: float = 0.15,
        delta_dz: float = 0.05,
        input_scale: float = 6.0,
        t0_anchor_gamma: float = 0.85,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.topology: SharedTopology = topology
        self.n_tasks = int(n_tasks)
        self.in_per_task = int(in_per_task)
        self.hid_per_task = int(hid_per_task)
        self.atoms_per_task = int(atoms_per_task)
        self.bridge_frac = float(bridge_frac)
        self.d_model = int(bg.d_model)
        self.d_in = self.n_tasks * self.in_per_task
        self.d_hid = self.n_tasks * self.hid_per_task
        self.d_out = self.n_tasks * self.atoms_per_task
        self.input_scale = float(input_scale)
        self.t0_anchor_gamma = float(t0_anchor_gamma)

        self.register_buffer("mu_off", bg.mu_off.detach().float().clone())
        self.register_buffer("slot_populated", torch.zeros((self.n_tasks,), dtype=torch.bool))
        self.register_buffer("slot_keys", torch.zeros((self.n_tasks, self.d_model), dtype=torch.float32))
        self.register_buffer("slot_taus", torch.ones((self.n_tasks,), dtype=torch.float32) * 1e6)
        self.register_buffer("slot_scales", torch.ones((self.n_tasks,), dtype=torch.float32))
        self.register_buffer(
            "slot_read_bases", torch.zeros((self.n_tasks, self.in_per_task, self.d_model), dtype=torch.float32)
        )
        self.register_buffer("atom_bank", torch.zeros((self.d_out, self.d_model), dtype=torch.float32))

        self.register_buffer("t0_keys", torch.zeros((0, self.d_model), dtype=torch.float32))
        self.register_buffer("t0_taus", torch.zeros((0,), dtype=torch.float32))
        self.register_buffer("t0_scales", torch.zeros((0,), dtype=torch.float32))

        m1, m2 = _build_shared_bank_masks(
            topology,
            n_tasks=self.n_tasks,
            in_per_task=self.in_per_task,
            hid_per_task=self.hid_per_task,
            atoms_per_task=self.atoms_per_task,
            bridge_frac=self.bridge_frac,
            seed=seed,
        )
        self.register_buffer("mask1", m1)
        self.register_buffer("mask2", m2)

        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 173)
        fan1 = float(m1.sum().item()) / float(max(1, self.d_hid))
        fan2 = float(m2.sum().item()) / float(max(1, self.d_out))
        w1 = torch.randn((self.d_hid, self.d_in), generator=gen, dtype=torch.float32) * (
            1.0 / math.sqrt(max(1.0, fan1))
        )
        w2 = torch.randn((self.d_out, self.d_hid), generator=gen, dtype=torch.float32) * (
            0.05 / math.sqrt(max(1.0, fan2))
        )
        self.W1 = nn.Parameter(w1 * m1)
        self.W2 = nn.Parameter(w2 * m2)

        # Locked Paper 3/4 2/3 dimensionless gain ratio
        self.gamma_tilde = float(rho_cap) / 1.5
        self.cap = SmoothDeadzoneCap(
            tau_gate=float(tau_gate),
            delta_dz=float(delta_dz),
            rho=float(rho_cap),
            cap_mode="smooth",
            leaky_ste_eps=0.0,
        )

    @torch.no_grad()
    def register_t0_keys(self, key_specs: Sequence[tuple[torch.Tensor, float, float]]) -> None:
        if not key_specs:
            return
        dev = self.mu_off.device
        self.t0_keys = torch.stack([x[0].detach().float() for x in key_specs], dim=0).to(dev)
        self.t0_taus = torch.tensor([float(x[1]) for x in key_specs], dtype=torch.float32, device=dev)
        self.t0_scales = torch.tensor([float(x[2]) for x in key_specs], dtype=torch.float32, device=dev)

    @torch.no_grad()
    def populate_task_slot(
        self,
        slot_idx: int,
        k_vec: torch.Tensor,
        tau: float,
        scale: float,
        task_train_h: torch.Tensor,
        atoms: torch.Tensor,
    ) -> None:
        """Populate task slot ``slot_idx`` strictly from ``T_i.train`` (zero future leak!)."""
        s = int(slot_idx)
        if not (0 <= s < self.n_tasks):
            raise ValueError(f"slot_idx={s} out of range [0, {self.n_tasks - 1}].")
        self.slot_populated[s] = True
        self.slot_keys[s].copy_(k_vec.detach().float().to(self.slot_keys.device))
        self.slot_taus[s] = float(tau)
        self.slot_scales[s] = float(scale)

        xn = unit_norm_h(task_train_h.reshape(-1, self.d_model)).cpu() - self.mu_off.cpu()
        mean_dir = F.normalize(xn.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-12)
        xn_res = xn - (xn @ mean_dir.T) @ mean_dir
        _, _, vh = torch.linalg.svd(xn_res, full_matrices=False)
        need_extra = self.in_per_task - 1
        if int(vh.shape[0]) >= need_extra:
            extra = vh[:need_extra]
        else:
            pad = torch.zeros((need_extra - int(vh.shape[0]), self.d_model), dtype=torch.float32)
            extra = torch.cat([vh, pad], dim=0)
        basis = F.normalize(torch.cat([mean_dir, extra], dim=0), p=2, dim=-1, eps=1e-12)
        self.slot_read_bases[s].copy_(basis.to(self.slot_read_bases.device))

        a_unit = F.normalize(atoms.detach().float(), p=2, dim=-1, eps=1e-12)
        self.atom_bank[s * self.atoms_per_task : (s + 1) * self.atoms_per_task].copy_(
            a_unit.to(self.atom_bank.device)
        )

    @torch.no_grad()
    def encode_inputs(self, h_at_hook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute non-exclusive slot-gated ``(x_in [..., T*d_in], any_gate [..., 1])``."""
        dev = h_at_hook.device
        xn = unit_norm_h(h_at_hook) - self.mu_off.to(dev)
        lead = xn.shape[:-1]
        xn_flat = xn.reshape(-1, self.d_model)

        pop = self.slot_populated.to(dev)
        if not bool(pop.any().item()):
            return (
                torch.zeros((*lead, self.d_in), dtype=torch.float32, device=dev),
                torch.zeros((*lead, 1), dtype=torch.float32, device=dev),
            )

        z_all = (
            torch.matmul(xn_flat, self.slot_keys.to(dev).T) - self.slot_taus.to(dev)
        ) / self.slot_scales.to(dev)
        z_all = torch.where(pop.unsqueeze(0), z_all, torch.full_like(z_all, -1e4))

        if int(self.t0_keys.shape[0]) > 0 and self.t0_anchor_gamma > 0.0:
            z_t0 = (
                torch.matmul(xn_flat, self.t0_keys.to(dev).T) - self.t0_taus.to(dev)
            ) / self.t0_scales.to(dev)
            best_t0 = z_t0.max(dim=-1, keepdim=True).values
            t0_dom = best_t0 * self.t0_anchor_gamma > z_all.max(dim=-1, keepdim=True).values
            z_all = torch.where(t0_dom, torch.full_like(z_all, -1e4), z_all)

        g_slots = torch.tanh(F.relu(z_all) * 2.0)  # (N, T) non-exclusive
        any_gate = g_slots.max(dim=-1, keepdim=True).values  # (N, 1), bitwise 0.0 off-topic!

        proj = torch.einsum("nd,tid->nti", xn_flat, self.slot_read_bases.to(dev)) * self.input_scale
        x_gated = proj * g_slots.unsqueeze(-1)
        return x_gated.reshape(*lead, self.d_in), any_gate.reshape(*lead, 1)

    def compute_router_outputs(self, x_in: torch.Tensor) -> torch.Tensor:
        param_dev = self.W1.device
        x_p = x_in.to(device=param_dev, dtype=torch.float32)
        h1 = torch.tanh(F.linear(x_p, self.W1 * self.mask1.to(param_dev)))
        return F.linear(h1, self.W2 * self.mask2.to(param_dev)).to(device=x_in.device)

    def forward_detailed(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        leaky_ste_eps: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_dtype = h_at_hook.dtype
        orig_dev = h_at_hook.device
        x_in, any_gate = self.encode_inputs(h_at_hook)
        f_out = self.compute_router_outputs(x_in)
        gated = self.cap.apply_deadzone(f_out, leaky_ste_eps=leaky_ste_eps)
        coeffs = gated * self.gamma_tilde * any_gate
        v_tilde = torch.matmul(coeffs, self.atom_bank.to(orig_dev))
        hn = torch.linalg.vector_norm(h_at_hook.detach().float(), dim=-1, keepdim=True)
        dh = self.cap.apply_radial_cap(v_tilde, hn)
        if content_mask is not None:
            dh = dh * content_mask.to(device=orig_dev, dtype=torch.float32).unsqueeze(-1)
        h_out = h_at_hook + dh.to(device=orig_dev, dtype=orig_dtype)
        return h_out, dh, f_out

    def forward(
        self,
        h_at_hook: torch.Tensor,
        content_mask: torch.Tensor | None = None,
        *,
        leaky_ste_eps: float | None = None,
    ) -> torch.Tensor:
        h_out, _, _ = self.forward_detailed(h_at_hook, content_mask=content_mask, leaky_ste_eps=leaky_ste_eps)
        return h_out

    def layerwise_active_edges(self) -> tuple[int, int]:
        return (
            int((self.mask1 > 0.5).sum().item()),
            int((self.mask2 > 0.5).sum().item()),
        )

    def num_active_parameters(self) -> int:
        e1, e2 = self.layerwise_active_edges()
        return int(e1 + e2)


class SharedBankUFR(SharedBankPlasticityRouter):
    """Block-structured Sparse-DAG UFR shared bank (optional exact-edge ``bridge_frac`` control)."""

    def __init__(
        self,
        bg: LayerBackgroundStats,
        *,
        bridge_frac: float = 0.0,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("topology", None)
        super().__init__(bg, topology="ufr", bridge_frac=bridge_frac, **kwargs)


class SharedBankRandomSparse(SharedBankPlasticityRouter):
    """Exact edge-count-matched uniform Random Sparse-Mask shared bank control."""

    def __init__(self, bg: LayerBackgroundStats, **kwargs: Any) -> None:
        kwargs.pop("topology", None)
        kwargs.pop("bridge_frac", None)
        super().__init__(bg, topology="randsparse", bridge_frac=0.0, **kwargs)


class SharedBankDense(SharedBankPlasticityRouter):
    """Full dense shared bank control."""

    def __init__(self, bg: LayerBackgroundStats, **kwargs: Any) -> None:
        kwargs.pop("topology", None)
        kwargs.pop("bridge_frac", None)
        super().__init__(bg, topology="dense", bridge_frac=0.0, **kwargs)


def make_shared_bank_optimizer(
    model: SharedBankPlasticityRouter,
    *,
    optimizer_kind: Literal["adam", "sgd"] = "adam",
    lr: float = 0.015,
    momentum: float = 0.9,
    weight_decay: float = 0.0,
) -> torch.optim.Optimizer:
    """Create matched ``Adam`` or ``Momentum-SGD`` optimizer for Suite C3 (Theorem 4)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer_kind == "adam":
        return torch.optim.Adam(params, lr=float(lr), weight_decay=float(weight_decay))
    if optimizer_kind == "sgd":
        return torch.optim.SGD(
            params,
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
        )
    raise ValueError(f"Unsupported optimizer_kind {optimizer_kind!r}; expected 'adam' or 'sgd'.")


@torch.no_grad()
def compute_shared_bank_conduit_stats(model: SharedBankPlasticityRouter) -> dict[str, float]:
    """Measure Theorem 4 Eqs. (4.2)-(4.3) structural percolation & cross-task conduit fraction."""
    m1 = (model.mask1.detach().cpu() > 0.5)  # (T*h, T*d_in)
    m2 = (model.mask2.detach().cpu() > 0.5)  # (T*m, T*h)
    t_cnt = model.n_tasks
    d_in = model.in_per_task
    m_out = model.atoms_per_task
    d_hid = model.d_hid

    # Per hidden unit u: which task input blocks I_i feed u, and which output blocks O_j u feeds
    in_from_task = torch.zeros((t_cnt, d_hid), dtype=torch.bool)
    out_to_task = torch.zeros((t_cnt, d_hid), dtype=torch.bool)
    for t in range(t_cnt):
        in_from_task[t] = m1[:, t * d_in : (t + 1) * d_in].any(dim=1)
        out_to_task[t] = m2[t * m_out : (t + 1) * m_out, :].any(dim=0)

    q_in_emp = float(in_from_task.float().mean().item())
    q_out_emp = float(out_to_task.float().mean().item())

    # Cross-task two-hop conduits (i != j): u receives from I_i AND writes to O_j
    conduit_fracs: list[float] = []
    for i in range(t_cnt):
        for j in range(t_cnt):
            if i == j:
                continue
            cond_ij = in_from_task[i] & out_to_task[j]
            conduit_fracs.append(float(cond_ij.float().mean().item()))

    p = 1.0 / float(max(1, t_cnt))
    q_in_th = float(1.0 - (1.0 - p) ** d_in)
    q_out_th = float(1.0 - (1.0 - p) ** m_out)
    conduit_th = float(q_in_th * q_out_th)

    # Off-block bridge edge fraction
    block1 = torch.zeros_like(m1)
    block2 = torch.zeros_like(m2)
    h_t = model.hid_per_task
    for t in range(t_cnt):
        block1[t * h_t : (t + 1) * h_t, t * d_in : (t + 1) * d_in] = True
        block2[t * m_out : (t + 1) * m_out, t * h_t : (t + 1) * h_t] = True
    off1 = int((m1 & (~block1)).sum().item())
    off2 = int((m2 & (~block2)).sum().item())
    tot = max(1, int(m1.sum().item() + m2.sum().item()))

    return {
        "active_edges_w1": float(int(m1.sum().item())),
        "active_edges_w2": float(int(m2.sum().item())),
        "total_active_edges": float(int(m1.sum().item() + m2.sum().item())),
        "empirical_bridge_frac": float((off1 + off2) / float(tot)),
        "empirical_q_in": q_in_emp,
        "empirical_q_out": q_out_emp,
        "empirical_cross_conduit_frac": float(sum(conduit_fracs) / max(1, len(conduit_fracs))),
        "theory_randsparse_q_in": q_in_th,
        "theory_randsparse_q_out": q_out_th,
        "theory_randsparse_conduit_frac": conduit_th,
    }


@torch.no_grad()
def compute_shared_bank_w2_grad_overlap(
    grad_w2_by_task: Sequence[torch.Tensor],
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute pairwise active ``W2`` gradient support overlap & cosine across tasks (Theorem 4)."""
    n = len(grad_w2_by_task)
    if n < 2:
        return {"mean_w2_support_overlap": 0.0, "mean_w2_grad_abs_cosine": 0.0}

    supports = [(g.detach().cpu().float().abs() > float(eps)) for g in grad_w2_by_task]
    flat_g = [g.detach().cpu().float().reshape(-1) for g in grad_w2_by_task]
    ov_list: list[float] = []
    cos_list: list[float] = []
    for i in range(n):
        ni = float(flat_g[i].norm().item())
        si_cnt = float(supports[i].sum().item())
        for j in range(i + 1, n):
            nj = float(flat_g[j].norm().item())
            sj_cnt = float(supports[j].sum().item())
            inter = float((supports[i] & supports[j]).sum().item())
            denom = max(1.0, min(si_cnt, sj_cnt))
            ov_list.append(inter / denom)
            if ni > eps and nj > eps:
                cos_list.append(abs(float(torch.dot(flat_g[i], flat_g[j]).item())) / (ni * nj))
            else:
                cos_list.append(0.0)
    return {
        "mean_w2_support_overlap": float(sum(ov_list) / max(1, len(ov_list))),
        "mean_w2_grad_abs_cosine": float(sum(cos_list) / max(1, len(cos_list))),
    }


__all__ = [
    "DynamicModularSAEGraft",
    "SAELoaderKind",
    "SAESpanTaskValueModule",
    "SharedBankDense",
    "SharedBankPlasticityRouter",
    "SharedBankRandomSparse",
    "SharedBankUFR",
    "SharedTopology",
    "compute_shared_bank_conduit_stats",
    "compute_shared_bank_w2_grad_overlap",
    "load_cached_sae",
    "make_shared_bank_optimizer",
    "random_orthonormal_atom_basis",
    "recruit_differential_sae_atoms",
    "recruit_nested_sae_atoms",
]

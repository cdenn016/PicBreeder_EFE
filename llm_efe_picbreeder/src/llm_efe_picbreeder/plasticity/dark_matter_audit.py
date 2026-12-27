"""SAE Dark-Matter Orthogonal Audit, BF16 Sanity Guard, Statistics, & Blind Fluency Evaluator.

Consolidates all Paper 4 evaluation, auditing, and statistical guarantees into one clean module:

  1. **Exact Orthogonal Dark-Matter Decomposition (Theorem 2):**
       - ``compute_orthogonal_decomposition``: ``cos_psi_m``, projected-norm deficit
         ``1 - cos_psi_m``, orthogonal amplitude ``sin_psi_m``, orthogonal energy
         ``sin2_psi_m``, and Pythagorean residual error ``|cos^2 + sin^2 - 1|``.
       - ``compute_cross_block_coherence`` (Theorem 1 Part 4): pairwise ``mu(D_i, D_j)``,
         spectral norm ``||D_j^T D_i||_2``, Frobenius norm, Theorem 1 upper bound
         ``sqrt(m_i m_j) * mu_{ij}``, and intra-block ``sigma_min``.
       - ``compute_dark_matter_audit``: full multi-``m`` (``8, 16, 64, 256``), active
         SAE support projection, Engels-2024 dark-matter ratio before/after edit, and
         cross-SAE dictionary comparison (e.g., Gemma-2-2B L20 ``32k Matryoshka`` vs.
         ``16k GS1 L0=38 / L0=71``!).

  2. **Reusable 2-Pass BF16 Consensus + FP32 ``lm_head`` Fallback Guard (``SafeTailEvaluator``):**
       - Handles single-layer (``L17`` / ``L20``), arbitrary sorted multi-layer sites
         (``L13+L17+L22``), and Gemma-2 ``final_logit_softcapping=30.0`` cleanly.

  3. **Locked Paper 4 Statistical Suite:**
       - ``summarize_seeds`` (``ddof=1`` sample SD),
       - ``paired_sign_flip_test`` (exact ``2^n`` enumeration, ``2^5 = 32`` for 5 seeds),
       - ``exact_wilcoxon_signed_rank`` (exact enumeration for ``m <= 14``),
       - ``paired_bootstrap_ci`` (10,000-resample paired 95% percentile CI; undercovers
         at n = 5, kept for compatibility, not the reported interval),
       - ``full_paired_comparison`` (combined JSON-safe summary; its reported interval is
         the paired Student-t 95% CI under ``ci95_paired_t``).

  4. **48-Token KV-Cached Generation with Decay & Blind Cross-Family Evaluator:**
       - ``generate_grafted_with_decay``: single-layer OR multi-layer KV-cached generation
         with exact ``AutoregressiveDecayContext`` synchronization.
       - ``BlindCrossFamilyEvaluator``: blind ``EleutherAI/pythia-160m`` (``L8``) and
         ``openai-community/gpt2`` (``L8``) fluency, ``ME-PPL``, ``rep3``, collapse rate,
         off-topic exact match, and semantic DiffMean Z-score audit.

  5. **Report Hygiene Verifier (``assert_clean_report_text``):**
       - Enforces ``0`` em-dashes, ``0`` ``\\operatorname``, and ``0`` local path leaks.
"""

from __future__ import annotations

import gc
import itertools
import math
import re
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.stats import paired_t_interval, sign_flip_pvalues

from llm_efe_picbreeder.diagnostics.compositional_ufr import CrossFamilyTransferAuditor
from llm_efe_picbreeder.grafting.benchmark_suites import (
    SKILL_NAMES,
    SuiteADataset,
    compute_continuation_metrics,
    compute_kl_divergence,
    compute_me_ppl_and_repetition,
)
from llm_efe_picbreeder.grafting.tail_runner import (
    CachedPrefixBatch,
    CachedTailRunner,
    TailForwardOutput,
)
from llm_efe_picbreeder.plasticity.trigger_routing import (
    AutoregressiveDecayContext,
    TokenDecayGate,
)
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE


# ---------------------------------------------------------------------------
# 1. Exact Orthogonal Dark-Matter Decomposition (Theorem 2) & Coherence (Theorem 1)
# ---------------------------------------------------------------------------


def analytic_isotropic_null(rank: int, d_model: int) -> tuple[float, float]:
    """Analytic isotropic random-direction null for a rank-``rank`` subspace of ``R^d_model``.

    Returns ``(null_cos, null_sin2)`` with ``null_cos = sqrt(rank / d_model)`` and
    ``null_sin2 = 1 - rank / d_model`` (AUDIT F3).
    """
    d = max(1, int(d_model))
    frac = min(1.0, max(0.0, float(rank) / float(d)))
    return float(math.sqrt(frac)), float(1.0 - frac)


@torch.no_grad()
def compute_orthogonal_decomposition(
    delta_h: torch.Tensor,  # (..., d_model)
    atom_basis: torch.Tensor,  # (m, d_model)
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute exact Pythagorean decomposition of ``delta_h`` against ``span(atom_basis)``.

    Explicitly logs ALL four Theorem 2 Pythagorean quantities:
      - ``cos_psi``: parallel amplitude fraction ``||dh_par||_2 / ||dh||_2``
      - ``proj_norm_deficit``: ``1 - cos_psi``
      - ``sin_psi``: orthogonal amplitude fraction ``||dh_perp||_2 / ||dh||_2``
      - ``sin2_psi``: orthogonal energy fraction ``||dh_perp||_2^2 / ||dh||_2^2``
      - ``pythagorean_residual_err``: max ``|cos^2 + sin^2 - 1|``

    AUDIT F3: raw ``cos``/``sin2`` have a non-trivial chance baseline. A uniformly random
    direction in ``R^d`` against a rank-``r`` subspace has ``E[cos^2] = r/d`` and
    ``E[sin^2] = 1 - r/d`` exactly. We therefore also return the analytic isotropic null
    (``null_cos = sqrt(r/d)``, ``null_sin2 = 1 - r/d``) and the excess over it
    (``excess_cos_over_null``, ``excess_sin2_over_null``) so that claims are scored on the
    excess over chance and not on the raw value.
    """
    dh = delta_h.detach().cpu().double().reshape(-1, int(delta_h.shape[-1]))
    d_model_dim = int(dh.shape[1])
    norms = torch.linalg.vector_norm(dh, dim=-1)
    active = norms > float(eps)
    if not bool(active.any().item()):
        return {
            "n_active": 0.0,
            "cos_psi": 0.0,
            "proj_norm_deficit": 1.0,
            "sin_psi": 1.0,
            "sin2_psi": 1.0,
            "pythagorean_residual_err": 0.0,
            "max_orth_inner_prod": 0.0,
            "rank": 0.0,
            "d_model": float(d_model_dim),
            "null_cos": 0.0,
            "null_sin2": 1.0,
            "excess_cos_over_null": 0.0,
            "excess_sin2_over_null": 0.0,
        }

    dh_a = dh[active]
    n_a = norms[active]
    atoms = atom_basis.detach().cpu().double()
    if atoms.ndim != 2 or int(atoms.shape[1]) != int(dh.shape[1]):
        raise ValueError(
            f"atom_basis shape {tuple(atoms.shape)} incompatible with delta_h dim {int(dh.shape[1])}."
        )
    # Rank-revealing orthonormal basis via SVD (handles rank-deficient dictionaries cleanly)
    u_mat, s_vals, _ = torch.linalg.svd(atoms.T, full_matrices=False)  # u_mat: (d, min(d, m))
    if int(s_vals.numel()) == 0 or float(s_vals[0].item()) <= 1e-12:
        q_mat = torch.zeros((int(dh.shape[1]), 0), dtype=torch.float64)
    else:
        keep = s_vals > (1e-10 * float(s_vals[0].item()))
        q_mat = u_mat[:, keep]

    if int(q_mat.shape[1]) == 0:
        dh_par = torch.zeros_like(dh_a)
    else:
        dh_par = (dh_a @ q_mat) @ q_mat.T
    dh_perp = dh_a - dh_par

    par_n = torch.linalg.vector_norm(dh_par, dim=-1)
    perp_n = torch.linalg.vector_norm(dh_perp, dim=-1)
    cos_v = (par_n / n_a).clamp(0.0, 1.0)
    sin_v = (perp_n / n_a).clamp(0.0, 1.0)
    sin2_v = (perp_n * perp_n) / (n_a * n_a)
    cos2_v = (par_n * par_n) / (n_a * n_a)
    pyth_err = float((cos2_v + sin2_v - 1.0).abs().max().item())
    orth_dot = float((dh_par * dh_perp).sum(dim=-1).abs().max().item())

    mean_cos = float(cos_v.mean().item())
    mean_sin2 = float(sin2_v.mean().item())
    rank = int(q_mat.shape[1])
    null_cos, null_sin2 = analytic_isotropic_null(rank, d_model_dim)
    return {
        "n_active": float(int(dh_a.shape[0])),
        "cos_psi": mean_cos,
        "proj_norm_deficit": float(1.0 - mean_cos),
        "sin_psi": float(sin_v.mean().item()),
        "sin2_psi": mean_sin2,
        "pythagorean_residual_err": pyth_err,
        "max_orth_inner_prod": orth_dot,
        "rank": float(rank),
        "d_model": float(d_model_dim),
        "null_cos": null_cos,
        "null_sin2": null_sin2,
        "excess_cos_over_null": float(mean_cos - null_cos),
        "excess_sin2_over_null": float(mean_sin2 - null_sin2),
    }


@torch.no_grad()
def compute_cross_block_coherence(
    atom_blocks: Sequence[torch.Tensor],
) -> dict[str, float]:
    """Compute Theorem 1 Part 4 cross-block coherence ``mu(D_i, D_j)`` & conditioning.

    Verifies ``||D_j^T D_i||_2 <= ||D_j^T D_i||_F <= sqrt(m_i m_j) * mu_{ij}`` across
    all ordered pairs ``i < j``.
    """
    n_blk = len(atom_blocks)
    if n_blk == 0:
        return {
            "num_blocks": 0.0,
            "mean_sigma_min": 0.0,
            "min_sigma_min": 0.0,
            "mean_cross_mu": 0.0,
            "max_cross_mu": 0.0,
            "mean_cross_op_norm": 0.0,
            "max_cross_op_norm": 0.0,
            "mean_cross_frob_norm": 0.0,
            "theorem1_bound_pass": 1.0,
        }

    unit_blocks = [
        F.normalize(b.detach().cpu().double(), p=2, dim=-1, eps=1e-12) for b in atom_blocks
    ]
    sigma_mins = [float(torch.linalg.svdvals(b)[-1].item()) for b in unit_blocks]
    sigma_maxs = [float(torch.linalg.svdvals(b)[0].item()) for b in unit_blocks]
    # AUDIT F9: the old flag ``op <= frob <= sqrt(m_i m_j) * mu`` holds for ANY matrix and
    # still returned 1.0 for blocks of duplicated atoms (sigma_min = 0). The flag now also
    # requires every block to be non-degenerate (sigma_min > 1e-6) and the cross-block operator
    # norm to respect the independent submultiplicative bound ||D_j^T D_i||_2 <= s_max(D_j) s_max(D_i).
    nondegenerate = all(s > 1e-6 for s in sigma_mins)

    mu_list: list[float] = []
    op_list: list[float] = []
    frob_list: list[float] = []
    bound_ok = bool(nondegenerate)

    for i in range(n_blk):
        di = unit_blocks[i]  # (m_i, d)
        mi = int(di.shape[0])
        for j in range(i + 1, n_blk):
            dj = unit_blocks[j]  # (m_j, d)
            mj = int(dj.shape[0])
            gram = dj @ di.T  # (m_j, m_i)
            mu_ij = float(gram.abs().max().item())
            op_ij = float(torch.linalg.svdvals(gram)[0].item())
            frob_ij = float(torch.linalg.norm(gram, ord="fro").item())
            th_bound = math.sqrt(float(mi * mj)) * mu_ij + 1e-9
            submult = sigma_maxs[i] * sigma_maxs[j] + 1e-9
            if op_ij > frob_ij + 1e-9 or frob_ij > th_bound or op_ij > submult:
                bound_ok = False
            mu_list.append(mu_ij)
            op_list.append(op_ij)
            frob_list.append(frob_ij)

    return {
        "num_blocks": float(n_blk),
        "mean_sigma_min": float(sum(sigma_mins) / len(sigma_mins)),
        "min_sigma_min": float(min(sigma_mins)),
        "mean_cross_mu": float(sum(mu_list) / max(1, len(mu_list))),
        "max_cross_mu": float(max(mu_list) if mu_list else 0.0),
        "mean_cross_op_norm": float(sum(op_list) / max(1, len(op_list))),
        "max_cross_op_norm": float(max(op_list) if op_list else 0.0),
        "mean_cross_frob_norm": float(sum(frob_list) / max(1, len(frob_list))),
        "theorem1_bound_pass": 1.0 if bound_ok else 0.0,
        "theorem1_nondegenerate_blocks": 1.0 if nondegenerate else 0.0,
    }


@torch.no_grad()
def compute_dark_matter_audit(
    sae: PureTorchSAE,
    recruited_atoms_by_task: Sequence[dict[int, torch.Tensor]],
    h_by_task: Sequence[torch.Tensor],  # each (N_tok, d_model)
    dh_by_task: Sequence[torch.Tensor],  # each (N_tok, d_model)
    *,
    m_values: Sequence[int] = (8, 16, 64, 256),
    max_active_supp_tokens: int = 32,
    mean_logprob_lift: float | None = None,
) -> dict[str, Any]:
    """Run full Paper 4 SAE dark-matter audit on edit deltas against one SAE dictionary.

    Can be invoked repeatedly on identical ``(h_by_task, dh_by_task)`` across multiple
    SAE dictionaries (e.g., Gemma-2-2B L20 ``32k Matryoshka`` vs. ``16k GS1 L0=38/71``!).
    """
    if sae.W_dec is None:
        raise RuntimeError("PureTorchSAE must include W_dec for dark-matter auditing.")
    w_dec_unit = F.normalize(sae.W_dec.detach().cpu().float(), p=2, dim=-1, eps=1e-12)

    m_list = [int(m) for m in m_values]
    per_m: dict[int, dict[str, list[float]]] = {
        m: {
            "cos": [],
            "deficit": [],
            "sin": [],
            "sin2": [],
            "pyth_err": [],
            "null_cos": [],
            "null_sin2": [],
            "excess_cos": [],
            "excess_sin2": [],
            "rank": [],
        }
        for m in m_list
    }
    active_supp_cos: list[float] = []
    active_supp_sin2: list[float] = []
    active_supp_null_cos: list[float] = []
    active_supp_null_sin2: list[float] = []
    delta_recon_ratios: list[float] = []
    dm_base_list: list[float] = []
    dm_graft_list: list[float] = []
    rel_norm_list: list[float] = []

    for t_i, (h_t, dh_t) in enumerate(zip(h_by_task, dh_by_task)):
        h_f = h_t.detach().cpu().float().reshape(-1, sae.d_model)
        dh_f = dh_t.detach().cpu().float().reshape(-1, sae.d_model)
        norms = torch.linalg.vector_norm(dh_f, dim=-1)
        active = norms > 1e-6
        if not bool(active.any().item()):
            continue

        h_act = h_f[active]
        dh_act = dh_f[active]
        n_act = norms[active]
        rel_norm_list.append(float((n_act / (torch.linalg.vector_norm(h_act, dim=-1) + 1e-8)).mean().item()))

        for m in m_list:
            if t_i < len(recruited_atoms_by_task) and m in recruited_atoms_by_task[t_i]:
                dec = compute_orthogonal_decomposition(dh_act, recruited_atoms_by_task[t_i][m])
                per_m[m]["cos"].append(dec["cos_psi"])
                per_m[m]["deficit"].append(dec["proj_norm_deficit"])
                per_m[m]["sin"].append(dec["sin_psi"])
                per_m[m]["sin2"].append(dec["sin2_psi"])
                per_m[m]["pyth_err"].append(dec["pythagorean_residual_err"])
                per_m[m]["null_cos"].append(dec["null_cos"])
                per_m[m]["null_sin2"].append(dec["null_sin2"])
                per_m[m]["excess_cos"].append(dec["excess_cos_over_null"])
                per_m[m]["excess_sin2"].append(dec["excess_sin2_over_null"])
                per_m[m]["rank"].append(dec["rank"])

        # Engels-2024 SAE dark-matter ratio before/after edit (single chunked reconstruct pass per state!)
        bs_sae = 256
        n_act_tok = int(h_act.shape[0])
        acts_b_chunks: list[torch.Tensor] = []
        hhat_b_chunks: list[torch.Tensor] = []
        hhat_g_chunks: list[torch.Tensor] = []
        h_g_act = h_act + dh_act
        for st in range(0, n_act_tok, bs_sae):
            ab_c, hb_c = sae.reconstruct(h_act[st : st + bs_sae])
            _, hg_c = sae.reconstruct(h_g_act[st : st + bs_sae])
            acts_b_chunks.append(ab_c.float().cpu())
            hhat_b_chunks.append(hb_c.float().cpu())
            hhat_g_chunks.append(hg_c.float().cpu())
        acts_b_cpu = torch.cat(acts_b_chunks, dim=0)
        h_hat_base = torch.cat(hhat_b_chunks, dim=0)
        h_hat_graft = torch.cat(hhat_g_chunks, dim=0)

        d_recon = torch.linalg.vector_norm(h_hat_graft - h_hat_base, dim=-1)
        delta_recon_ratios.append(float((d_recon / n_act).mean().item()))

        # Compute exact dark_matter_ratio directly from preprocessed inputs + cached reconstructions (2x faster!)
        h_pre_b = sae.preprocess_input(h_act).float().cpu()
        h_pre_g = sae.preprocess_input(h_g_act).float().cpu()
        dm_b = torch.linalg.vector_norm(h_pre_b - h_hat_base, dim=-1) / (
            torch.linalg.vector_norm(h_pre_b, dim=-1) + 1e-8
        )
        dm_g = torch.linalg.vector_norm(h_pre_g - h_hat_graft, dim=-1) / (
            torch.linalg.vector_norm(h_pre_g, dim=-1) + 1e-8
        )
        dm_base_list.append(float(dm_b.mean().item()))
        dm_graft_list.append(float(dm_g.mean().item()))

        # Per-token locally active SAE support projection (uniform strided subsample across batch)
        n_sub = min(int(max_active_supp_tokens), n_act_tok)
        sub_indices = (
            torch.linspace(0, n_act_tok - 1, steps=n_sub).long().tolist() if n_sub > 0 else []
        )
        tok_cos: list[float] = []
        tok_sin2: list[float] = []
        tok_null_cos: list[float] = []
        tok_null_sin2: list[float] = []
        for j in sub_indices:
            nz = torch.nonzero(acts_b_cpu[j] > 0.0, as_tuple=False).reshape(-1)
            if int(nz.numel()) == 0:
                tok_cos.append(0.0)
                tok_sin2.append(1.0)
                tok_null_cos.append(0.0)
                tok_null_sin2.append(1.0)
                continue
            if int(nz.numel()) > 128:
                vals = acts_b_cpu[j].index_select(0, nz)
                nz = nz[torch.topk(vals, k=128).indices]
            sub_d = w_dec_unit.index_select(0, nz)
            d_tok = compute_orthogonal_decomposition(dh_act[j : j + 1], sub_d)
            tok_cos.append(d_tok["cos_psi"])
            tok_sin2.append(d_tok["sin2_psi"])
            tok_null_cos.append(d_tok["null_cos"])
            tok_null_sin2.append(d_tok["null_sin2"])
        active_supp_cos.append(float(sum(tok_cos) / max(1, len(tok_cos))))
        active_supp_sin2.append(float(sum(tok_sin2) / max(1, len(tok_sin2))))
        active_supp_null_cos.append(float(sum(tok_null_cos) / max(1, len(tok_null_cos))))
        active_supp_null_sin2.append(float(sum(tok_null_sin2) / max(1, len(tok_null_sin2))))

    def _avg(xs: list[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    mean_rel_norm = _avg(rel_norm_list)
    dm_b_mean = _avg(dm_base_list)
    dm_g_mean = _avg(dm_graft_list)
    out: dict[str, Any] = {
        "d_sae": int(sae.d_sae),
        "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
        "mean_rel_edit_norm": mean_rel_norm,
        "lift_normalized_edit_norm": (
            float(mean_rel_norm / max(1e-6, float(mean_logprob_lift)))
            if (mean_logprob_lift is not None and float(mean_logprob_lift) > 0.0)
            else None
        ),
        "active_sae_cos_psi": _avg(active_supp_cos),
        "active_sae_proj_deficit": float(1.0 - _avg(active_supp_cos)),
        "active_sae_sin2_psi": _avg(active_supp_sin2),
        "active_sae_null_cos": _avg(active_supp_null_cos),
        "active_sae_null_sin2": _avg(active_supp_null_sin2),
        "active_sae_excess_cos_over_null": float(_avg(active_supp_cos) - _avg(active_supp_null_cos)),
        "active_sae_excess_sin2_over_null": float(_avg(active_supp_sin2) - _avg(active_supp_null_sin2)),
        "sae_delta_recon_ratio": _avg(delta_recon_ratios),
        "engels_dm_ratio_base": dm_b_mean,
        "engels_dm_ratio_grafted": dm_g_mean,
        "engels_dm_ratio_delta": float(dm_g_mean - dm_b_mean),
        "engels_dm_ratio_factor": float(dm_g_mean / max(1e-8, dm_b_mean)),
        "by_m": {},
    }
    for m in m_list:
        out["by_m"][str(m)] = {
            "cos_psi": _avg(per_m[m]["cos"]),
            "proj_norm_deficit": _avg(per_m[m]["deficit"]),
            "sin_psi": _avg(per_m[m]["sin"]),
            "sin2_psi": _avg(per_m[m]["sin2"]),
            "rank": _avg(per_m[m]["rank"]),
            "null_cos": _avg(per_m[m]["null_cos"]),
            "null_sin2": _avg(per_m[m]["null_sin2"]),
            "excess_cos_over_null": _avg(per_m[m]["excess_cos"]),
            "excess_sin2_over_null": _avg(per_m[m]["excess_sin2"]),
            "max_pythagorean_err": float(max(per_m[m]["pyth_err"]) if per_m[m]["pyth_err"] else 0.0),
        }
    return out


@torch.no_grad()
def same_norm_random_directions(dh: torch.Tensor, *, seed: int) -> torch.Tensor:
    r"""Empirical-null edits: each row replaced by an isotropic random direction of the same norm.

    For row $\Delta h_i$ returns $\lVert \Delta h_i \rVert \, z_i / \lVert z_i \rVert$ with
    $z_i \sim \mathcal{N}(0, I_d)$ from a fixed-seed generator; zero rows stay zero.
    Shape ``(N, d_model)`` in, ``(N, d_model)`` float32 out.
    """
    dh_f = dh.detach().cpu().float().reshape(-1, int(dh.shape[-1]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(dh_f.shape, generator=gen, dtype=torch.float32)
    z = z / torch.linalg.vector_norm(z, dim=-1, keepdim=True).clamp_min(1e-12)
    return z * torch.linalg.vector_norm(dh_f, dim=-1, keepdim=True)


def _scalar_excess(obs: dict[str, Any], null: dict[str, Any]) -> dict[str, Any]:
    """Observed minus empirical-null value for every finite scalar leaf shared by two audit dicts."""
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if k not in null:
            continue
        nv = null[k]
        if isinstance(v, dict) and isinstance(nv, dict):
            sub = _scalar_excess(v, nv)
            if sub:
                out[k] = sub
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(nv, (int, float)) and not isinstance(nv, bool):
            if math.isfinite(float(v)) and math.isfinite(float(nv)):
                out[k] = float(v) - float(nv)
    return out


@torch.no_grad()
def compute_dark_matter_audit_with_empirical_null(
    sae: PureTorchSAE,
    recruited_atoms_by_task: Sequence[dict[int, torch.Tensor]],
    h_by_task: Sequence[torch.Tensor],
    dh_by_task: Sequence[torch.Tensor],
    *,
    m_values: Sequence[int] = (8, 16, 64, 256),
    max_active_supp_tokens: int = 32,
    mean_logprob_lift: float | None = None,
    null_seed: int = 0,
) -> dict[str, Any]:
    r"""``compute_dark_matter_audit`` plus a same-norm random-direction empirical null.

    The null audit is the same audit run on ``same_norm_random_directions(dh)`` at the same base
    activations ``h``, so every reported number (cos/sin$^2$ by $m$, active-support projection, Engels
    dark-matter ratio factor, reconstruction ratio) has an empirical chance value beside it under
    ``empirical_random_direction_null`` and the observed-minus-null difference under
    ``excess_over_empirical_null``. The analytic isotropic null fields are kept as before.
    """
    obs = compute_dark_matter_audit(
        sae,
        recruited_atoms_by_task,
        h_by_task,
        dh_by_task,
        m_values=m_values,
        max_active_supp_tokens=max_active_supp_tokens,
        mean_logprob_lift=mean_logprob_lift,
    )
    dh_null = [
        same_norm_random_directions(dh_t, seed=int(null_seed) * 1009 + t_i).reshape(dh_t.shape)
        for t_i, dh_t in enumerate(dh_by_task)
    ]
    null = compute_dark_matter_audit(
        sae,
        recruited_atoms_by_task,
        h_by_task,
        dh_null,
        m_values=m_values,
        max_active_supp_tokens=max_active_supp_tokens,
        mean_logprob_lift=None,
    )
    null["null_kind"] = "same_norm_isotropic_random_direction"
    null["null_seed"] = int(null_seed)
    obs["empirical_random_direction_null"] = null
    obs["excess_over_empirical_null"] = _scalar_excess(
        {k: v for k, v in obs.items() if k != "empirical_random_direction_null"}, null
    )
    return obs


# ---------------------------------------------------------------------------
# 2. Reusable 2-Pass BF16 Consensus + FP32 lm_head Fallback Guard
# ---------------------------------------------------------------------------


class SafeTailEvaluator:
    """Wraps single-layer & arbitrary multi-layer tail evals with 2-pass BF16 + FP32 guard.

    Proven across 6,158 Gemma-2-2B calls and 946 Gemma-3-1B calls against transient
    Windows AVX-512 oneDNN BF16 ``lm_head`` glitches while preserving Gemma-2's
    ``final_logit_softcapping=30.0`` identically in FP32 fallback mode!

    An outlier that a further pass reproduces is an effect of the edit and not a wrong result. It is counted under
    ``reproduced_outliers``, and with ``keep_reproduced_outliers`` the reproduced pass is returned: the first one, or
    the second if the first differs from two later passes that agree. Without it such a call is replaced by the
    float32 head and counted as a mismatch, as in the registered runs of December 2026.
    """

    def __init__(
        self,
        runner: CachedTailRunner,
        *,
        continuation_force_consensus: bool = True,
        continuation_fp32_lm_head: bool = False,
        keep_reproduced_outliers: bool = True,
        max_logged_events: int = 50,
        fallback_fp32_norm: bool = False,
        repeat_every: int = 1,
        skip_unedited_rows: bool = False,
        consensus_on_every_call: bool = False,
    ) -> None:
        self.runner = runner
        # AUDIT F2: continuation evals (Top-1, Lift, BWT, FgtKL) must be consensus-checked by
        # default; callers may opt in to FP32 ``lm_head`` evaluation (``eval_fp32_lm_head``).
        self.continuation_force_consensus = bool(continuation_force_consensus)
        self.continuation_fp32_lm_head = bool(continuation_fp32_lm_head)
        self.keep_reproduced_outliers = bool(keep_reproduced_outliers)
        self.max_logged_events = int(max_logged_events)
        # ``fallback_fp32_norm``: run the final norm of the float32 fallback in float32 as well (registered: model dtype).
        # ``repeat_every`` n > 1: repeat a consensus-checked pass without an outlier only on every n-th call, and on
        # every call once a mismatch was seen. ``skip_unedited_rows`` is read by the evaluation helpers of the runner.
        if int(repeat_every) < 1:
            raise ValueError(f"repeat_every must be at least 1, got {repeat_every}.")
        self.fallback_fp32_norm = bool(fallback_fp32_norm)
        self.repeat_every = int(repeat_every)
        self.skip_unedited_rows = bool(skip_unedited_rows)
        self.consensus_on_every_call = bool(consensus_on_every_call)  # whether or not the caller asks for consensus
        self.stats: dict[str, Any] = self._fresh_stats()

    @staticmethod
    def _fresh_stats() -> dict[str, Any]:
        return {
            "total_eval_calls": 0,
            "triggered": 0,
            "bf16_consensus_resolved": 0,
            "fp32_lm_head_fallbacks": 0,
            # AUDIT F12: every detected mismatch (anomaly or consensus disagreement) is counted.
            "mismatches_caught": 0,
            "mismatch_diff_ge_1e-3": 0,
            "mismatch_diff_ge_1": 0,
            "mismatch_diff_ge_100": 0,
            "reproduced_outliers": 0,
            "fp32_fallback_verified": 0,
            "fp32_fallback_unverified": 0,
            "events_total": 0,
            "events": [],
        }

    def _record_mismatch(self, diff: float) -> None:
        self.stats["mismatches_caught"] = int(self.stats.get("mismatches_caught", 0)) + 1
        d = float(diff)
        if not math.isfinite(d):
            d = float("inf")
        for key, thr in (("mismatch_diff_ge_1e-3", 1e-3), ("mismatch_diff_ge_1", 1.0), ("mismatch_diff_ge_100", 100.0)):
            if d >= thr:
                self.stats[key] = int(self.stats.get(key, 0)) + 1

    def _log_event(self, event: dict[str, Any]) -> None:
        """Count EVERY event; keep only a bounded sample of the event payloads."""
        self.stats["events_total"] = int(self.stats.get("events_total", 0)) + 1
        if len(self.stats["events"]) < int(getattr(self, "max_logged_events", 50)):
            self.stats["events"].append(event)

    def snapshot_stats(self) -> dict[str, Any]:
        s = self.stats
        return {
            "total_eval_calls": int(s["total_eval_calls"]),
            "triggered": int(s["triggered"]),
            "bf16_consensus_resolved": int(s["bf16_consensus_resolved"]),
            "fp32_lm_head_fallbacks": int(s["fp32_lm_head_fallbacks"]),
            "mismatches_caught": int(s.get("mismatches_caught", 0)),
            "mismatch_diff_ge_1e-3": int(s.get("mismatch_diff_ge_1e-3", 0)),
            "mismatch_diff_ge_1": int(s.get("mismatch_diff_ge_1", 0)),
            "mismatch_diff_ge_100": int(s.get("mismatch_diff_ge_100", 0)),
            "reproduced_outliers": int(s.get("reproduced_outliers", 0)),
            "fp32_fallback_verified": int(s.get("fp32_fallback_verified", 0)),
            "fp32_fallback_unverified": int(s.get("fp32_fallback_unverified", 0)),
            "events_total": int(s.get("events_total", len(s["events"]))),
            "events_sample_cap": int(getattr(self, "max_logged_events", 50)),
            "events": list(s["events"]),
        }

    def _project_tail_hidden(
        self,
        tail_hidden: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        position_indices: torch.Tensor | None = None,
        fp32_lm_head: bool = False,
        fp32_final_norm: bool = False,
    ) -> TailForwardOutput:
        """Logits of a tail state. ``fp32_lm_head`` casts the normed state and the head to float32.

        The final norm itself runs in the dtype of the model unless ``fp32_final_norm`` is set as well. The fallback
        of the BF16 passes leaves it in BF16, as in the stored runs.
        """
        r = self.runner
        seq_len = int(tail_hidden.shape[1])
        sliced_pos: torch.Tensor | None = None
        sliced_mask: torch.Tensor | None = None
        if position_indices is not None:
            pos = position_indices.to(device=r.device, dtype=torch.long)
            gather_idx = pos.unsqueeze(-1).expand(-1, -1, r.d_model)
            h_for_head = torch.gather(tail_hidden, dim=1, index=gather_idx)
            sliced_pos = pos
        elif last_k is not None:
            k = min(int(last_k), seq_len)
            if gather_valid_last_k:
                sliced_pos, sliced_mask = r._compute_valid_last_k_indices(cached_prefix, k)
                gather_idx = sliced_pos.unsqueeze(-1).expand(-1, -1, r.d_model)
                h_for_head = torch.gather(tail_hidden, dim=1, index=gather_idx)
            else:
                h_for_head = tail_hidden[:, -k:, :]
        else:
            h_for_head = tail_hidden

        if fp32_lm_head:
            with torch.amp.autocast(device_type=h_for_head.device.type, enabled=False):
                if fp32_final_norm:
                    logits = r.project_logits(h_for_head, fp32_head=True)
                else:
                    normed = r._final_norm(h_for_head).float()
                    w_head, b_head = r._fp32_head_params()  # cached: one float32 copy of the head per runner
                    logits = F.linear(normed, w_head, b_head)
                    if r.final_logit_softcapping is not None and float(r.final_logit_softcapping) > 0.0:
                        sc = float(r.final_logit_softcapping)
                        logits = torch.tanh(logits / sc) * sc
        else:
            logits = r.project_logits(h_for_head)

        return TailForwardOutput(
            logits=logits,
            deeper_hidden=None,
            sliced_positions=sliced_pos,
            sliced_mask=sliced_mask,
        )

    def _run_tail_once(
        self,
        h_start: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        layer_grafts: dict[int, nn.Module] | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        position_indices: torch.Tensor | None = None,
        fp32_lm_head: bool = False,
        fp32_final_norm: bool = False,
    ) -> TailForwardOutput:
        r = self.runner
        if not layer_grafts:
            h_in = h_start.to(device=r.device, dtype=r.dtype)
            tail_hidden, _ = r._run_layers(
                h_in, r.num_prefix_layers, r.num_layers, cached_prefix.tail_ctx
            )
            return self._project_tail_hidden(
                tail_hidden,
                cached_prefix,
                last_k=last_k,
                gather_valid_last_k=gather_valid_last_k,
                position_indices=position_indices,
                fp32_lm_head=fp32_lm_head,
                fp32_final_norm=fp32_final_norm,
            )

        # Generalized sorted multi-layer piecewise execution respecting runner.hook_site!
        cm = cached_prefix.content_mask
        sites = sorted(int(k) for k in layer_grafts.keys())
        if sites[0] < 0 or sites[-1] >= r.num_layers:
            raise ValueError(f"layer_grafts sites={sites} out of range [0, {r.num_layers - 1}].")
        is_pre = r.hook_site == "resid_pre"
        h = h_start.to(device=r.device, dtype=r.dtype)
        for i_s, l_idx in enumerate(sites):
            mod = layer_grafts[l_idx]
            if prompt_last_positions is not None and hasattr(mod, "forward_delta"):
                dh = mod.forward_delta(h, cm, prompt_last_positions=prompt_last_positions)  # type: ignore[operator]
                h = h + dh.to(device=h.device, dtype=h.dtype)
            elif prompt_last_positions is not None and getattr(mod, "token_decay", None) is not None:
                dh = (mod(h, cm) - h).float()
                dh = mod.token_decay.apply(dh, prompt_last_positions=prompt_last_positions)  # type: ignore[union-attr]
                h = h + dh.to(device=h.device, dtype=h.dtype)
            else:
                h = mod(h, cm)
            next_start = l_idx if is_pre else l_idx + 1
            next_end = (
                (sites[i_s + 1] if is_pre else sites[i_s + 1] + 1)
                if (i_s + 1 < len(sites))
                else r.num_layers
            )
            if next_start < next_end:
                h, _ = r._run_layers(h, next_start, next_end, cached_prefix.tail_ctx)
        return self._project_tail_hidden(
            h,
            cached_prefix,
            last_k=last_k,
            gather_valid_last_k=gather_valid_last_k,
            position_indices=position_indices,
            fp32_lm_head=fp32_lm_head,
            fp32_final_norm=fp32_final_norm,
        )

    def _check_anomaly(
        self,
        logits: torch.Tensor,
        *,
        strict_kl_guard: bool,
        base_logits: torch.Tensor | None,
        target_ids: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        kl_mask: torch.Tensor | None,
    ) -> str | None:
        lg = logits.detach().float()
        if not bool(torch.isfinite(lg).all().item()):
            return "non_finite_logits"
        if base_logits is not None and target_ids is not None and valid_mask is not None:
            cm = compute_continuation_metrics(base_logits, lg, target_ids, valid_mask)
            max_abs_lift = float(cm["per_prompt_lift"].abs().max().item())
            mean_abs_lift = abs(float(cm["mean_logprob_lift"]))
            if max_abs_lift > 25.0 or mean_abs_lift > 25.0:
                return f"lift_outlier(mean={mean_abs_lift:.3f},max={max_abs_lift:.3f})"
        elif base_logits is not None and kl_mask is not None:
            kd = compute_kl_divergence(base_logits, lg, kl_mask)
            kl_thresh = 2.0 if strict_kl_guard else 25.0
            max_kl_thresh = 10.0 if strict_kl_guard else 50.0
            if float(kd["mean_kl"]) > kl_thresh or float(kd["max_kl"]) > max_kl_thresh:
                return f"kl_outlier(mean={kd['mean_kl']:.3f},max={kd['max_kl']:.3f})"
        return None

    @torch.no_grad()
    def forward_tail_safe(
        self,
        h_start: torch.Tensor,
        cached_prefix: CachedPrefixBatch,
        *,
        layer_grafts: dict[int, nn.Module] | None = None,
        prompt_last_positions: torch.Tensor | None = None,
        last_k: int | None = None,
        gather_valid_last_k: bool = False,
        position_indices: torch.Tensor | None = None,
        strict_kl_guard: bool = True,
        force_consensus: bool = False,
        eval_fp32_lm_head: bool = False,
        base_logits: torch.Tensor | None = None,
        target_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        kl_mask: torch.Tensor | None = None,
        tag: str = "",
    ) -> TailForwardOutput:
        """2-pass consensus guard.

        ``eval_fp32_lm_head=True`` (AUDIT F2) makes the primary pass, the consensus passes and the
        fallback run the final norm + ``lm_head`` in FP32, so continuation metrics do not depend on
        BF16 rounding behind the last layer. The fallback of BF16 passes runs the head in FP32 and the
        norm in BF16. ``force_consensus=True`` re-runs the pass and compares logits, and so
        does an outlier in the first pass; see the class for one that a further pass reproduces.
        Every detected mismatch increments ``stats['mismatches_caught']`` (AUDIT F12).
        """
        self.stats["total_eval_calls"] += 1
        force_consensus = force_consensus or self.consensus_on_every_call
        primary_fp32 = bool(eval_fp32_lm_head)

        def _once(fp32: bool) -> TailForwardOutput:
            return self._run_tail_once(
                h_start,
                cached_prefix,
                layer_grafts=layer_grafts,
                prompt_last_positions=prompt_last_positions,
                last_k=last_k,
                gather_valid_last_k=gather_valid_last_k,
                position_indices=position_indices,
                fp32_lm_head=fp32,
                fp32_final_norm=primary_fp32 or (fp32 and self.fallback_fp32_norm),
            )

        def _anomaly(lg: torch.Tensor) -> str | None:
            return self._check_anomaly(
                lg,
                strict_kl_guard=strict_kl_guard,
                base_logits=base_logits,
                target_ids=target_ids,
                valid_mask=valid_mask,
                kl_mask=kl_mask,
            )

        out = _once(primary_fp32)
        reason = _anomaly(out.logits)
        if reason is None and not force_consensus:
            return out
        if (
            reason is None
            and self.repeat_every > 1
            and not self.stats.get("mismatches_caught", 0)
            and (self.stats["total_eval_calls"] - 1) % self.repeat_every
        ):
            return out

        p1 = _once(primary_fp32)
        out_fin = bool(torch.isfinite(out.logits).all().item())
        p1_fin = bool(torch.isfinite(p1.logits).all().item())
        first_diff = float((out.logits.float() - p1.logits.float()).abs().max().item()) if (out_fin and p1_fin) else float("inf")
        reproduced = first_diff <= 1e-3
        if reason is None and reproduced:
            return out
        self.stats["triggered"] += 1
        if reason is None:
            reason = f"consensus_mismatch(diff={first_diff:.3e})"
        elif reproduced:
            self.stats["reproduced_outliers"] = int(self.stats.get("reproduced_outliers", 0)) + 1
            if self.keep_reproduced_outliers:
                self._log_event({"tag": tag, "reason": reason, "resolution": "first_pass_kept", "first_diff": first_diff})
                return out

        # A mismatch / anomaly has been detected: count it unconditionally (AUDIT F12).
        p2 = _once(primary_fp32)
        p2_fin = bool(torch.isfinite(p2.logits).all().item())
        diff_12 = (
            float((p1.logits.float() - p2.logits.float()).abs().max().item())
            if (p1_fin and p2_fin)
            else float("inf")
        )
        r1 = _anomaly(p1.logits)
        self._record_mismatch(max(first_diff, diff_12))
        kept_outlier = r1 is not None and self.keep_reproduced_outliers
        if p1_fin and p2_fin and diff_12 <= 1e-3 and (r1 is None or kept_outlier):
            self.stats["bf16_consensus_resolved"] += 1
            if kept_outlier:
                self.stats["reproduced_outliers"] = int(self.stats.get("reproduced_outliers", 0)) + 1
            self._log_event(
                {
                    "tag": tag,
                    "reason": reason if r1 is None else f"{reason}; second pass {r1}",
                    "resolution": "second_pass_kept" if kept_outlier else "bf16_2pass_consensus" if not primary_fp32 else "fp32_2pass_consensus",
                    "diff_12": diff_12,
                    "first_diff": first_diff if math.isfinite(first_diff) else -1.0,
                }
            )
            return p1

        self.stats["fp32_lm_head_fallbacks"] += 1
        out_fp32 = _once(True)
        # AUDIT F2/F12: the FP32 fallback is re-checked against a second FP32 pass so that
        # "repaired" counts only include verified repairs.
        out_fp32_b = _once(True)
        fa_fin = bool(torch.isfinite(out_fp32.logits).all().item())
        fb_fin = bool(torch.isfinite(out_fp32_b.logits).all().item())
        fp32_diff = (
            float((out_fp32.logits.float() - out_fp32_b.logits.float()).abs().max().item())
            if (fa_fin and fb_fin)
            else float("inf")
        )
        verified = bool(fa_fin and fb_fin and fp32_diff <= 1e-3 and _anomaly(out_fp32.logits) is None)
        key = "fp32_fallback_verified" if verified else "fp32_fallback_unverified"
        self.stats[key] = int(self.stats.get(key, 0)) + 1
        self._log_event(
            {
                "tag": tag,
                "reason": reason,
                "resolution": "fp32_lm_head_fallback",
                "diff_12": diff_12 if math.isfinite(diff_12) else -1.0,
                "first_diff": first_diff if math.isfinite(first_diff) else -1.0,
                "fp32_recheck_diff": fp32_diff if math.isfinite(fp32_diff) else -1.0,
                "fp32_verified": verified,
            }
        )
        return out_fp32


# ---------------------------------------------------------------------------
# 3. Exact Paper 4 Statistical Suite (ddof=1, Exact 2^n Sign-Flip, Wilcoxon, 10k CI)
# ---------------------------------------------------------------------------


def summarize_seeds(values: Sequence[float]) -> dict[str, float]:
    """Compute sample mean, ``ddof=1`` SD, median, min, max across seeds."""
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"n": 0.0, "mean": 0.0, "sd_ddof1": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {
        "n": float(n),
        "mean": float(np.mean(arr)),
        "sd_ddof1": sd,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_sign_flip_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> dict[str, float]:
    """Exact paired sign-flip permutation test over all ``2^n`` sign flips (``2^5 = 32``)."""
    a = np.asarray([float(v) for v in values_a], dtype=np.float64)
    b = np.asarray([float(v) for v in values_b], dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or int(a.size) == 0:
        raise ValueError(f"Expected matching non-empty 1D sequences, got {a.shape} vs {b.shape}.")
    n = int(a.size)
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        nan = float("nan")
        return {
            "n": float(n),
            "diff_mean": nan,
            "diff_sd_ddof1": nan,
            "wins_a_gt_b": nan,
            "wins_a_lt_b": nan,
            "ties": nan,
            "p_two_sided": nan,
            "p_one_sided_a_gt_b": nan,
            "p_one_sided_a_lt_b": nan,
        }
    d = a - b
    n = int(d.size)
    obs = float(np.mean(d))
    obs_abs = abs(obs)
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0

    if n <= 16:
        p_two, p_gt, p_lt = sign_flip_pvalues(d)
    else:
        rng = np.random.default_rng(42)
        flips = rng.choice((-1.0, 1.0), size=(10000, n))
        means = (flips @ d) / float(n)
        p_two = float((np.sum(np.abs(means) >= obs_abs - 1e-12) + 1) / 10001.0)
        p_gt = float((np.sum(means >= obs - 1e-12) + 1) / 10001.0)
        p_lt = float((np.sum(means <= obs + 1e-12) + 1) / 10001.0)

    return {
        "n": float(n),
        "diff_mean": obs,
        "diff_sd_ddof1": sd,
        "wins_a_gt_b": float(int(np.sum(d > 1e-12))),
        "wins_a_lt_b": float(int(np.sum(d < -1e-12))),
        "ties": float(int(np.sum(np.abs(d) <= 1e-12))),
        "p_two_sided": p_two,
        "p_one_sided_a_gt_b": p_gt,
        "p_one_sided_a_lt_b": p_lt,
    }


def _average_ranks(abs_vals: np.ndarray) -> np.ndarray:
    """1-based average ranks with exact mid-rank tie handling."""
    n = int(abs_vals.size)
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_v = abs_vals[order]
    ranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_v[j] - sorted_v[i]) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def exact_wilcoxon_signed_rank(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> dict[str, float]:
    """Exact paired Wilcoxon signed-rank test (exact ``2^m`` enumeration for ``m <= 14``)."""
    a = np.asarray([float(v) for v in values_a], dtype=np.float64)
    b = np.asarray([float(v) for v in values_b], dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or int(a.size) == 0:
        raise ValueError(f"Expected matching non-empty 1D sequences, got {a.shape} vs {b.shape}.")
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        nan = float("nan")
        return {
            "n_nonzero": nan,
            "w_plus": nan,
            "w_minus": nan,
            "p_two_sided": nan,
            "p_one_sided_a_gt_b": nan,
            "p_one_sided_a_lt_b": nan,
        }
    d = a - b
    nz = d[np.abs(d) > 1e-12]
    m = int(nz.size)
    if m == 0:
        return {
            "n_nonzero": 0.0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "p_two_sided": 1.0,
            "p_one_sided_a_gt_b": 1.0,
            "p_one_sided_a_lt_b": 1.0,
        }

    ranks = _average_ranks(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_tot = float(np.sum(ranks))
    obs_dev = abs(w_plus - 0.5 * w_tot)

    if m <= 14:
        total = 1 << m
        ge_two = 0
        ge_pos = 0
        ge_neg = 0
        for bits in itertools.product((0.0, 1.0), repeat=m):
            wp = float(np.dot(ranks, bits))
            if abs(wp - 0.5 * w_tot) >= obs_dev - 1e-12:
                ge_two += 1
            if wp >= w_plus - 1e-12:
                ge_pos += 1
            if (w_tot - wp) >= w_minus - 1e-12:
                ge_neg += 1
        p_two = float(ge_two / total)
        p_gt = float(ge_pos / total)
        p_lt = float(ge_neg / total)
    else:
        rng = np.random.default_rng(42)
        bits = rng.integers(0, 2, size=(10000, m)).astype(np.float64)
        wps = bits @ ranks
        p_two = float((np.sum(np.abs(wps - 0.5 * w_tot) >= obs_dev - 1e-12) + 1) / 10001.0)
        p_gt = float((np.sum(wps >= w_plus - 1e-12) + 1) / 10001.0)
        p_lt = float((np.sum((w_tot - wps) >= w_minus - 1e-12) + 1) / 10001.0)

    return {
        "n_nonzero": float(m),
        "w_plus": w_plus,
        "w_minus": w_minus,
        "p_two_sided": p_two,
        "p_one_sided_a_gt_b": p_gt,
        "p_one_sided_a_lt_b": p_lt,
    }


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Deterministic paired bootstrap percentile CI over ``n_resamples`` (default 10,000).

    Retained for compatibility; undercovers at ``n = 5``. Use ``paired_t_interval`` for inference.
    """
    a = np.asarray([float(v) for v in values_a], dtype=np.float64)
    b = np.asarray([float(v) for v in values_b], dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or int(a.size) == 0:
        raise ValueError(f"Expected matching non-empty 1D sequences, got {a.shape} vs {b.shape}.")
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        nan = float("nan")
        return {
            "mean_diff": nan,
            "ci_low": nan,
            "ci_high": nan,
            "alpha": float(alpha),
            "n_resamples": float(int(n_resamples)),
        }
    d = a - b
    n = int(d.size)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = d[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, 0.5 * float(alpha)))
    hi = float(np.quantile(boot_means, 1.0 - 0.5 * float(alpha)))
    return {
        "mean_diff": float(np.mean(d)),
        "ci_low": lo,
        "ci_high": hi,
        "alpha": float(alpha),
        "n_resamples": float(int(n_resamples)),
    }


def full_paired_comparison(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    r"""Combined Paper 4 statistical report for paired multi-seed comparison ``A - B``.

    The reported interval is ``ci95_paired_t``: the paired Student-t 95% interval
    $\bar d \pm t_{n-1, 0.975} s_d / \sqrt{n}$ (``efe_picbreeder.stats.paired_t_interval``),
    NaN for $n < 2$ or non-finite inputs. ``bootstrap_95ci`` is retained only for
    compatibility with existing consumers and tests; the percentile bootstrap undercovers
    at $n = 5$ (it excludes zero in about 16% of null samples) and is not to be used for
    inference.
    """
    a = np.asarray([float(v) for v in values_a], dtype=np.float64)
    b = np.asarray([float(v) for v in values_b], dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or int(a.size) == 0:
        raise ValueError(f"Expected matching non-empty 1D sequences, got {a.shape} vs {b.shape}.")
    d = a - b
    if bool(np.all(np.isfinite(d))):
        t_lo, t_hi = paired_t_interval(d, confidence=0.95)
        d_mean = float(np.mean(d))
    else:
        t_lo = t_hi = d_mean = float("nan")
    return {
        "summary_a": summarize_seeds(values_a),
        "summary_b": summarize_seeds(values_b),
        "sign_flip": paired_sign_flip_test(values_a, values_b),
        "wilcoxon": exact_wilcoxon_signed_rank(values_a, values_b),
        "ci95_paired_t": {
            "mean_diff": d_mean,
            "ci_low": float(t_lo),
            "ci_high": float(t_hi),
            "confidence": 0.95,
            "n": float(int(d.size)),
        },
        # Retained for compatibility only; percentile bootstrap, not for inference (see docstring).
        "bootstrap_95ci": paired_bootstrap_ci(values_a, values_b, n_resamples=n_resamples, seed=seed),
    }


# ---------------------------------------------------------------------------
# 4. 48-Token KV-Cached Generation with Decay & Blind Cross-Family Evaluator
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_grafted_with_decay(
    runner: CachedTailRunner,
    prompts: Sequence[str],
    graft_mod: nn.Module | None = None,
    *,
    layer_grafts: dict[int, nn.Module] | None = None,
    decay_gate: TokenDecayGate | None = None,
    max_new_tokens: int = 48,
    max_prompt_length: int = 64,
) -> list[str]:
    """KV-cached greedy generation supporting single/multi-layer grafts & synchronized token decay."""
    prompt_list = [str(p) for p in prompts]
    if not prompt_list:
        return []
    if graft_mod is None and not layer_grafts:
        return runner.generate_grafted(
            prompt_list,
            graft_fn=None,
            max_new_tokens=max_new_tokens,
            max_prompt_length=max_prompt_length,
            do_sample=False,
            use_cache=True,
        )

    sites_dict: dict[int, nn.Module] = (
        {int(k): v for k, v in sorted(layer_grafts.items())}
        if layer_grafts
        else {int(runner.hook_layer): graft_mod}  # type: ignore[dict-item]
    )
    sites = sorted(sites_dict.keys())
    first_layer = sites[0]
    is_pre = runner.hook_site == "resid_pre"

    input_ids, attn_mask, prefill_cmask = runner.tokenize_prompts(
        prompt_list, max_length=max_prompt_length, padding_side="left"
    )
    b_size, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])

    # LG-09: Fall back to mod.token_decay automatically when explicit decay_gate is None!
    eff_decay = decay_gate
    if eff_decay is None:
        for l_idx in sites:
            cand_d = getattr(sites_dict[l_idx], "token_decay", None)
            if cand_d is not None:
                eff_decay = cand_d
                break

    ar_ctx = AutoregressiveDecayContext(eff_decay) if eff_decay is not None else None
    if ar_ctx is not None:
        ar_ctx.reset(prompt_len)

    handles: list[Any] = []

    def _make_hook(l_idx: int, mod: nn.Module) -> Callable[..., Any]:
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
                if l_idx == first_layer:
                    ar_ctx.advance_for_seq_len(cur_s)
                if hasattr(mod, "set_autoregressive_context") and hasattr(mod, "forward_delta"):
                    dh = mod.forward_delta(h_tensor, cm, advance_ar_context=False)  # type: ignore[operator]
                else:
                    dh = (mod(h_tensor, cm) - h_tensor).float()
                    dh = ar_ctx.step_and_scale(dh, advance=False)
                return h_tensor + dh.to(device=h_tensor.device, dtype=h_tensor.dtype)
            return mod(h_tensor, cm).to(device=h_tensor.device, dtype=h_tensor.dtype)

        if is_pre:
            def _pre(_m: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...]:
                return (_apply_h(inp[0]),) + inp[1:]

            return _pre

        def _post(_m: nn.Module, _inp: Any, output: Any) -> Any:
            h_tensor = output[0] if isinstance(output, tuple) else output
            h_new = _apply_h(h_tensor)
            if isinstance(output, tuple):
                return (h_new,) + output[1:]
            return h_new

        return _post

    try:
        for l_idx in sites:
            mod = sites_dict[l_idx]
            if ar_ctx is not None and hasattr(mod, "set_autoregressive_context"):
                mod.set_autoregressive_context(ar_ctx)  # type: ignore[operator]
            hk = _make_hook(l_idx, mod)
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
        for l_idx in sites:
            mod = sites_dict[l_idx]
            if hasattr(mod, "set_autoregressive_context"):
                mod.set_autoregressive_context(None)  # type: ignore[operator]

    new_ids = full_out[:, prompt_len:]
    return [runner.tokenizer.decode(new_ids[i].tolist(), skip_special_tokens=True) for i in range(b_size)]


@torch.no_grad()
def _compute_external_nlls(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    max_length: int = 128,
    batch_size: int = 32,
) -> torch.Tensor:
    text_list = [str(t) for t in texts]
    if not text_list:
        return torch.empty((0,), dtype=torch.float32)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    bos_id = getattr(tok, "bos_token_id", None)
    out_chunks: list[torch.Tensor] = []
    for start in range(0, len(text_list), max(1, int(batch_size))):
        sub = text_list[start : start + max(1, int(batch_size))]
        seqs: list[list[int]] = []
        valid_lens: list[int] = []
        for t in sub:
            ids = [int(x) for x in tok.encode(t, add_special_tokens=False)][: max(1, int(max_length) - 1)]
            if bos_id is not None:
                ids = [int(bos_id)] + ids
            valid_lens.append(len(ids))
            if len(ids) < 2:
                ids = ids + [pad_id] * (2 - len(ids))
            seqs.append(ids)
        max_s = max(len(s) for s in seqs)
        b = len(seqs)
        inp = torch.full((b, max_s), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((b, max_s), dtype=torch.long, device=dev)
        tgt_mask = torch.zeros((b, max_s - 1), dtype=torch.float32, device=dev)
        for i, (s, vlen) in enumerate(zip(seqs, valid_lens)):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            att[i, : max(1, vlen)] = 1
            if vlen >= 2:
                tgt_mask[i, : vlen - 1] = 1.0
        out = model(input_ids=inp, attention_mask=att, use_cache=False)
        lg = out.logits[:, :-1, :].float()
        tgt = inp[:, 1:]
        loss_tok = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").reshape(b, -1)
        denom = tgt_mask.sum(dim=1)
        row_nll = torch.where(denom > 0.0, (loss_tok * tgt_mask).sum(dim=1) / denom.clamp_min(1.0), torch.zeros_like(denom))
        out_chunks.append(row_nll.detach().cpu())
    return torch.cat(out_chunks, dim=0)


@torch.no_grad()
def _encode_hf_residuals(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    hook_layer: int,
    max_length: int = 96,
    batch_size: int = 32,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0))
    bos_id = getattr(tok, "bos_token_id", None)
    chunks: list[torch.Tensor] = []
    text_list = [str(t) for t in texts]
    for start in range(0, len(text_list), max(1, int(batch_size))):
        sub = text_list[start : start + int(batch_size)]
        seqs: list[list[int]] = []
        for t in sub:
            ids = [int(x) for x in tok.encode(t, add_special_tokens=False)][: max_length - 1]
            if bos_id is not None:
                ids = [int(bos_id)] + ids
            if not ids:
                ids = [pad_id]
            seqs.append(ids)
        max_s = max(len(s) for s in seqs)
        b = len(seqs)
        inp = torch.full((b, max_s), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((b, max_s), dtype=torch.long, device=dev)
        cm = torch.zeros((b, max_s), dtype=torch.float32, device=dev)
        for i, s in enumerate(seqs):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            att[i, : len(s)] = 1
            if bos_id is not None and len(s) > 1:
                cm[i, 1 : len(s)] = 1.0
            else:
                cm[i, : len(s)] = 1.0
        out = model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
        h_layer = out.hidden_states[int(hook_layer) + 1].float()
        pooled = (h_layer * cm.unsqueeze(-1)).sum(dim=1) / cm.sum(dim=1, keepdim=True).clamp_min(1.0)
        chunks.append(pooled.detach().cpu())
    return torch.cat(chunks, dim=0)


# Blind fluency pass rule (AUDIT F13, peer review M9). A completion passes iff its auditor NLL, the mean
# per-token cross-entropy of ``prompt + " " + completion`` under the auditor model (BOS prepended, at most
# 128 tokens), lies in ``nll_range`` AND the completion's 3-gram repetition rate is at most ``rep3_max``.
# ``blind_fluency_pass_rate`` is the passing fraction of on-topic completions, per auditor.
BLIND_FLUENCY_PASS_RULE: dict[str, Any] = {
    "unit": "one on-topic completion",
    "nll_text": "prompt + ' ' + completion (prompt tokens included, which dilutes arm differences; audit F13)",
    "nll_statistic": "mean per-token cross-entropy under the auditor, BOS prepended, max_length 128",
    "nll_range": [1.0, 6.5],
    "rep3_max": 0.15,
    "rep3_statistic": "compute_me_ppl_and_repetition([completion])['mean_rep3'] (completion only)",
    "rule": "pass iff nll_range[0] <= NLL <= nll_range[1] and rep3 <= rep3_max",
    "reported_as": "blind_fluency_pass_rate = passing fraction of on-topic completions, per auditor, then averaged over auditors per seed",
}


def split_completion_windows(token_ids: Sequence[int], edges: Sequence[int]) -> list[list[int]]:
    """Split generated token ids into half-open offset windows ``[edges[j], edges[j+1])``.

    Offset ``j`` is the ``j``-th generated token, predicted from prompt-relative position ``j`` (offset 0
    is predicted from the last prompt token), which is the offset the ``TokenDecayGate`` uses.
    """
    e = [int(x) for x in edges]
    if len(e) < 2 or any(b <= a for a, b in zip(e[:-1], e[1:])):
        raise ValueError(f"window edges must be strictly increasing with at least 2 entries, got {e}.")
    ids = [int(t) for t in token_ids]
    return [ids[a:b] for a, b in zip(e[:-1], e[1:])]


class _ArmRows(nn.Module):
    """Apply module ``i`` to rows ``[i n, (i + 1) n)`` of a batch that repeats ``n`` prompts once per arm."""

    def __init__(self, mods: Sequence[nn.Module], n_rows: int) -> None:
        super().__init__()
        self.mods, self.n_rows = list(mods), int(n_rows)  # a plain list: the arms are not this module's parameters
        self._ctx: Any = None

    def _rows(self, i: int) -> slice:
        return slice(i * self.n_rows, (i + 1) * self.n_rows)

    def set_autoregressive_context(self, ctx: Any) -> None:
        self._ctx = ctx
        for m in self.mods:
            if hasattr(m, "set_autoregressive_context"):
                m.set_autoregressive_context(ctx)  # type: ignore[operator]

    def forward(self, h: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = h.clone()
        for i, m in enumerate(self.mods):
            s = self._rows(i)
            out[s] = m(h[s], None if content_mask is None else content_mask[s]).to(dtype=h.dtype)
        return out

    def forward_delta(self, h: torch.Tensor, content_mask: torch.Tensor | None = None, **kw: Any) -> torch.Tensor:
        """Edit under the shared decay context, computed for each arm as a run of the arm alone computes it."""
        out = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
        for i, m in enumerate(self.mods):
            s = self._rows(i)
            cm = None if content_mask is None else content_mask[s]
            if hasattr(m, "set_autoregressive_context") and hasattr(m, "forward_delta"):
                dh = m.forward_delta(h[s], cm, **kw)  # type: ignore[operator]
            else:
                dh = self._ctx.step_and_scale((m(h[s], cm) - h[s]).float(), advance=False)
            out[s] = dh.to(device=h.device, dtype=torch.float32)
        return out


@torch.no_grad()
def generate_arms_batched(
    runner: CachedTailRunner,
    prompts: Sequence[str],
    mods: Sequence[nn.Module],
    *,
    decay_gate: TokenDecayGate | None = None,
    max_new_tokens: int = 48,
    batch_size: int = 8,
) -> list[list[str]]:
    r"""Greedy completions of several hook-layer arms, one batch of ``len(mods) * batch_size`` rows per chunk.

    The arms must differ only in their module at the hook layer (no changed weights) and share ``decay_gate``. Each
    chunk repeats the same prompts per arm, so that the padding of a row is that of a run of its arm alone. Matrix
    products of another batch size can round differently on a real model, hence an option that is off by default.
    """
    out: list[list[str]] = [[] for _ in mods]
    for st in range(0, len(prompts), int(batch_size)):
        chunk = list(prompts[st : st + int(batch_size)])
        done = generate_grafted_with_decay(
            runner,
            chunk * len(mods),
            graft_mod=_ArmRows(mods, len(chunk)),
            decay_gate=decay_gate,
            max_new_tokens=max_new_tokens,
        )
        for i in range(len(mods)):
            out[i].extend(done[i * len(chunk) : (i + 1) * len(chunk)])
    return out


class BlindCrossFamilyEvaluator:
    """Reusable 48-token blind ``Pythia-160M`` & ``GPT-2`` cross-family fluency auditor."""

    def __init__(
        self,
        auditor_specs: Sequence[tuple[str, str, int]] = (
            ("pythia_160m", "EleutherAI/pythia-160m", 8),
            ("gpt2", "openai-community/gpt2", 8),
        ),
        *,
        local_files_only: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        num_threads: int | None = None,
    ) -> None:
        self.auditor_specs = list(auditor_specs)
        self.local_files_only = bool(local_files_only)
        self.dtype = dtype
        self.num_threads = num_threads
        self._loaded: dict[str, tuple[Any, nn.Module, Any]] = {}  # auditor key -> (tokenizer, model, fitted auditor)

    def _auditor(
        self, aud_key: str, model_id: str, h_layer: int, concept_refs: dict[str, list[str]], null_refs: list[str]
    ) -> tuple[Any, nn.Module, Any]:
        """Tokenizer, model and concept probes of one auditor; loaded and fitted on the first call only."""
        if aud_key in self._loaded:
            return self._loaded[aud_key]
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=self.local_files_only)
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        ext_model = (
            AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype, local_files_only=self.local_files_only)
            .to("cpu")
            .eval()
        )
        for p in ext_model.parameters():
            p.requires_grad_(False)
        auditor = CrossFamilyTransferAuditor(
            model_id,
            encode_residuals_fn=lambda ts, _m=ext_model, _t=tok, _l=h_layer: _encode_hf_residuals(
                _m, _t, ts, hook_layer=_l, max_length=128, batch_size=32
            ),
            max_length=128,
            batch_size=32,
        )
        auditor.fit_probes(concept_refs, null_refs)
        self._loaded[aud_key] = (tok, ext_model, auditor)
        return self._loaded[aud_key]

    def close(self) -> None:
        """Release the auditor models."""
        self._loaded.clear()
        gc.collect()

    @torch.no_grad()
    def evaluate_generations(
        self,
        gen_record: dict[str, Any],
        suite_a: SuiteADataset,
        *,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Audit multi-arm 48-token generations blindly on unseen Pythia-160M and GPT-2."""
        t0 = time.perf_counter()
        prev_threads = torch.get_num_threads()
        if self.num_threads is not None:
            torch.set_num_threads(int(self.num_threads))

        try:
            concept_refs = {
                sname: [f"{it.prompt.rstrip()} {it.continuation.lstrip()}" for it in suite_a.calibration[sname]]
                for sname in SKILL_NAMES
            }
            null_refs = list(suite_a.whitening_ref_texts[:128])

            on_prompts = gen_record["on_prompts"]
            on_skills = gen_record["on_skills"]
            off_prompts = gen_record["off_prompts"]
            samples = gen_record["samples"]
            base_off_comps = samples["base"]["off_completions"]
            base_on_full = [
                f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, samples["base"]["on_completions"])
            ]

            results_by_auditor: dict[str, Any] = {}
            for aud_key, model_id, h_layer in self.auditor_specs:
                tok, ext_model, auditor = self._auditor(aud_key, model_id, h_layer, concept_refs, null_refs)
                base_z = float(auditor.audit_elites(list(zip(on_skills, base_on_full)), seed=seed).mean_target_zscore)

                arm_metrics: dict[str, Any] = {}
                for arm_name, rec in samples.items():
                    on_comps = rec["on_completions"]
                    off_comps = rec["off_completions"]
                    on_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(on_prompts, on_comps)]
                    off_full = [f"{p.rstrip()} {c.lstrip()}" for p, c in zip(off_prompts, off_comps)]

                    rep_on = auditor.audit_elites(list(zip(on_skills, on_full)), seed=seed)
                    # Compute chunked on_nlls ONCE and reuse inside compute_me_ppl_and_repetition (LG-25)!
                    on_nlls_t = _compute_external_nlls(ext_model, tok, on_full, max_length=128, batch_size=32)
                    me_on = compute_me_ppl_and_repetition(
                        on_comps,
                        nll_fn=lambda _ts, _cached=on_nlls_t: _cached,
                        collapse_ppl_threshold=1000.0,
                    )
                    me_off = compute_me_ppl_and_repetition(
                        off_comps,
                        nll_fn=lambda _ts, _m=ext_model, _t=tok, _of=off_full: _compute_external_nlls(
                            _m, _t, _of, max_length=128, batch_size=32
                        ),
                        collapse_ppl_threshold=1000.0,
                    )
                    exact_off_match = float(
                        sum(1 for a_txt, b_txt in zip(off_comps, base_off_comps) if a_txt.strip() == b_txt.strip())
                        / max(1, len(off_comps))
                    )
                    on_nlls = on_nlls_t.tolist()
                    nll_lo, nll_hi = (float(x) for x in BLIND_FLUENCY_PASS_RULE["nll_range"])
                    rep3_max = float(BLIND_FLUENCY_PASS_RULE["rep3_max"])
                    flu_ok = [
                        1.0
                        if (nll_lo <= nl <= nll_hi and compute_me_ppl_and_repetition([txt])["mean_rep3"] <= rep3_max)
                        else 0.0
                        for nl, txt in zip(on_nlls, on_comps)
                    ]
                    arm_metrics[arm_name] = {
                        "target_zscore": float(rep_on.mean_target_zscore),
                        "z_lift_vs_base": float(rep_on.mean_target_zscore - base_z),
                        "auroc": float(rep_on.mean_auroc),
                        "me_ppl_on": float(me_on["me_ppl"]),
                        "me_ppl_off": float(me_off["me_ppl"]),
                        "collapse_rate_on": float(me_on["collapse_rate"]),
                        "collapse_rate_off": float(me_off["collapse_rate"]),
                        "rep3_on": float(me_on["mean_rep3"]),
                        "rep3_off": float(me_off["mean_rep3"]),
                        "off_exact_text_match": exact_off_match,
                        "blind_fluency_pass_rate": float(sum(flu_ok) / max(1, len(flu_ok))),
                    }

                # The registered numbers above pool all on-topic prompts. Some belong to the unedited skills of T0, where a
                # routed arm cannot differ from the base model; both groups are reported besides.
                ids = [str(x) for x in gen_record.get("on_task_ids") or []]
                groups = {
                    "edited": [i for i, x in enumerate(ids) if not x.startswith("T0_")],
                    "t0": [i for i, x in enumerate(ids) if x.startswith("T0_")],
                }
                if all(groups.values()):
                    for group, rows in groups.items():
                        base_g = float(
                            auditor.audit_elites([(on_skills[i], base_on_full[i]) for i in rows], seed=seed).mean_target_zscore
                        )
                        for arm_name, rec in samples.items():
                            comps = [rec["on_completions"][i] for i in rows]
                            full = [f"{on_prompts[i].rstrip()} {rec['on_completions'][i].lstrip()}" for i in rows]
                            z = auditor.audit_elites([(on_skills[i], x) for i, x in zip(rows, full)], seed=seed)
                            me = compute_me_ppl_and_repetition(
                                comps,
                                nll_fn=lambda _ts, _f=full, _m=ext_model, _t=tok: _compute_external_nlls(
                                    _m, _t, _f, max_length=128, batch_size=32
                                ),
                                collapse_ppl_threshold=1000.0,
                            )
                            arm_metrics[arm_name][f"z_lift_vs_base_{group}"] = float(z.mean_target_zscore) - base_g
                            arm_metrics[arm_name][f"me_ppl_on_{group}"] = float(me["me_ppl"])
                            arm_metrics[arm_name][f"rep3_on_{group}"] = float(me["mean_rep3"])

                # Edit persistence (peer review M9): target-concept z-score of each generated-token offset
                # window scored alone (no prompt) by the same concept probe, so "decay cures looping" can be
                # separated from "decay switches the edit off" past s0.
                pw = gen_record.get("persistence_windows")
                if isinstance(pw, dict) and isinstance(pw.get("arms"), dict):
                    n_win = len(pw.get("edges", [])) - 1

                    def _window_z(texts_by_prompt: Sequence[Sequence[str]]) -> list[float | None]:
                        out_z: list[float | None] = []
                        for j in range(n_win):
                            pairs = [
                                (sk, str(tw[j]))
                                for sk, tw in zip(on_skills, texts_by_prompt)
                                if j < len(tw) and str(tw[j]).strip()
                            ]
                            out_z.append(
                                float(auditor.audit_elites(pairs, seed=seed).mean_target_zscore) if pairs else None
                            )
                        return out_z

                    base_wz = _window_z(pw["arms"]["base"]) if "base" in pw["arms"] else [None] * n_win
                    for arm_name, win_texts in pw["arms"].items():
                        if arm_name not in arm_metrics:
                            continue
                        wz = _window_z(win_texts)
                        arm_metrics[arm_name]["persistence_target_zscore_by_window"] = wz
                        arm_metrics[arm_name]["persistence_z_lift_vs_base_by_window"] = [
                            (a - b) if (a is not None and b is not None) else None for a, b in zip(wz, base_wz)
                        ]

                results_by_auditor[aud_key] = {
                    "model_id": model_id,
                    "hook_layer": int(h_layer),
                    "arms": arm_metrics,
                }
            return {"auditors": results_by_auditor, "audit_wall_time_s": float(time.perf_counter() - t0)}
        finally:
            if self.num_threads is not None:
                torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# 5. Report Hygiene Verifier (0 em-dashes, 0 \operatorname, 0 privacy/path leaks)
# ---------------------------------------------------------------------------


_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("em_dash", re.compile("\u2014")),
    ("operatorname", re.compile(r"\\operatorname\b")),
    ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
    ("win_users", re.compile(r"[A-Za-z]:[\\/]Users", re.IGNORECASE)),
    ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ("sibling_research", re.compile(r"\.\.[\\/]Research", re.IGNORECASE)),
)


def assert_clean_report_text(text: str) -> dict[str, int]:
    """Assert zero em-dashes, zero ``\\operatorname``, and zero local path leaks in reports."""
    counts = {name: len(pat.findall(text)) for name, pat in _LEAK_PATTERNS}
    bad = {k: v for k, v in counts.items() if v > 0}
    if bad:
        raise AssertionError(f"Report hygiene check FAILED: {bad}")
    return counts


__all__ = [
    "BLIND_FLUENCY_PASS_RULE",
    "BlindCrossFamilyEvaluator",
    "SafeTailEvaluator",
    "assert_clean_report_text",
    "compute_cross_block_coherence",
    "compute_dark_matter_audit",
    "compute_dark_matter_audit_with_empirical_null",
    "compute_orthogonal_decomposition",
    "exact_wilcoxon_signed_rank",
    "generate_arms_batched",
    "full_paired_comparison",
    "generate_grafted_with_decay",
    "paired_bootstrap_ci",
    "paired_sign_flip_test",
    "same_norm_random_directions",
    "split_completion_windows",
    "summarize_seeds",
]

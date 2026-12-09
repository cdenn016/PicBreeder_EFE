"""Scale-invariant Boltzmann parent selection via Gumbel-top-M sampling without replacement."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from efe_picbreeder.config import SelectionConfig


@dataclass
class SelectionResult:
    """Output of parent selection for one evolutionary generation."""

    parent_indices: list[int]
    probabilities: torch.Tensor  # (N,) Boltzmann selection probabilities
    z_scores: torch.Tensor       # (N,) within-generation standardized scores
    beta_used: float
    n_eff: float                 # effective parent count exp(H(p_t))


def _effective_count(probs: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective sample size N_eff = exp(H(p)) = exp(-sum_{p_i > 0} p_i log p_i)."""
    p = probs[probs > eps]
    if p.numel() == 0:
        return 1.0
    entropy = -(p * torch.log(p)).sum().item()
    return math.exp(entropy)


def _solve_adaptive_beta(
    z_scores: torch.Tensor,
    target_n_eff: float,
    lo: float = 0.0,
    hi: float = 20.0,
    iters: int = 32,
    max_hi: float = 1e3,
) -> float:
    """1D bisection for inverse temperature beta_t such that exp(H(softmax(beta_t * z))) ~= target_n_eff."""
    n = z_scores.numel()
    target = max(1.0, min(float(n), float(target_n_eff)))
    if target >= n - 1e-6:
        return 0.0
    if not torch.isfinite(z_scores).all() or float(z_scores.std(unbiased=False).item()) <= 1e-12:
        return 0.0

    # Expand upper bracket up to max_hi when clustered scores need beta > hi to hit target_n_eff
    z_max = z_scores.max()
    num_max_ties = int((z_scores >= z_max - 1e-12).sum().item())
    if float(num_max_ties) <= target + 1e-6:
        while hi < max_hi:
            probs_hi = torch.softmax(hi * z_scores, dim=0)
            if _effective_count(probs_hi) <= target:
                break
            lo = hi
            hi = min(hi * 2.0, max_hi)

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        probs = torch.softmax(mid * z_scores, dim=0)
        n_eff = _effective_count(probs)
        if n_eff > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def boltzmann_select(
    scores: torch.Tensor,
    cfg: SelectionConfig,
    generator: torch.Generator | None = None,
) -> SelectionResult:
    """Select M parent indices without replacement via scale-invariant Boltzmann Gumbel-top-M.

    Standardizes raw scores within the generation to prevent decay into uniform random drift
    as posterior covariance Sigma_t contracts:
        s_tilde_i = (I_i - mu_I) / (sigma_I + eps)
        p_t(i)    = exp(beta * s_tilde_i) / sum_j exp(beta * s_tilde_j)
    and samples M distinct indices via Gumbel-top-M:
        S_t = argtop-M_i (beta * s_tilde_i + g_i),  g_i ~ Gumbel(0, 1).
    """
    scores_1d = scores.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    n = scores_1d.numel()
    m = min(cfg.num_parents, n)
    if m <= 0:
        raise ValueError("num_parents and population size must be positive.")

    if cfg.mode == "uniform":
        z_scores = torch.zeros(n, dtype=torch.float64)
        logits = torch.zeros(n, dtype=torch.float64)
        beta_used = 0.0
    elif cfg.mode == "boltzmann":
        finite_mask = torch.isfinite(scores_1d)
        n_finite = int(finite_mask.sum().item())
        if n_finite == 0:
            z_scores = torch.zeros(n, dtype=torch.float64)
            beta_used = 0.0
            logits = torch.zeros(n, dtype=torch.float64)
        elif n_finite == n:
            mean = scores_1d.mean()
            std = scores_1d.std(unbiased=False)
            z_scores = (scores_1d - mean) / (std + cfg.eps)
            if cfg.adaptive_beta:
                beta_used = _solve_adaptive_beta(z_scores, target_n_eff=float(m))
            else:
                beta_used = float(cfg.beta)
            logits = beta_used * z_scores
        else:
            # VC-06 / VC-12 / D3: Compute z-scores & adaptive beta strictly over finite scores,
            # map non-finite entries to exact -inf logits (zero selection probability), and
            # cap m = min(num_parents, n_finite) so topk NEVER returns non-finite candidates.
            m = min(cfg.num_parents, n_finite)
            finite_vals = scores_1d[finite_mask]
            mean = finite_vals.mean()
            std = finite_vals.std(unbiased=False)
            z_finite = (finite_vals - mean) / (std + cfg.eps)
            z_scores = torch.full((n,), float("-inf"), dtype=torch.float64)
            z_scores[finite_mask] = z_finite
            if cfg.adaptive_beta:
                beta_used = _solve_adaptive_beta(z_finite, target_n_eff=float(m))
            else:
                beta_used = float(cfg.beta)
            logits = torch.full((n,), float("-inf"), dtype=torch.float64)
            logits[finite_mask] = beta_used * z_finite
    else:
        raise ValueError(f"Unknown selection mode '{cfg.mode}'. Expected 'boltzmann' or 'uniform'.")

    probs = torch.softmax(logits, dim=0)
    n_eff = _effective_count(probs)

    # Gumbel-top-M sampling without replacement
    u = torch.rand(n, dtype=torch.float64, generator=generator).clamp(min=1e-12, max=1.0 - 1e-12)
    gumbel = -torch.log(-torch.log(u))
    perturbed = logits + gumbel
    top_indices = torch.topk(perturbed, k=m, largest=True).indices.tolist()

    return SelectionResult(
        parent_indices=top_indices,
        probabilities=probs.to(torch.float32),
        z_scores=z_scores.to(torch.float32),
        beta_used=beta_used,
        n_eff=n_eff,
    )

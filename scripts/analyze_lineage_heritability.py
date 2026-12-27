r"""Parent-to-child statistics from the logged runs of ``scripts/run_lineage_logging.py``.

Four measurements decide whether a generative model of the offspring can carry an expected free
energy for parent selection. A pair is a child of generation $g \ge 1$ that is not an elitism clone,
together with its first parent in generation $g - 1$; a single-parent pair has no second parent.
With $z$ the DINOv2 embedding, $\delta = z_{\text{child}} - z_{\text{parent}}$ and $d = 384$:

1. Offspring spread. $\sigma_m^2 = \mathbb{E}\|\delta\|^2 / d$, the quantiles of $\|\delta\|$, the share of
   neutral mutations (displacement within the encoder's reproducibility noise, measured on elitism
   clones, which are exact copies of a parent), the participation ratio
   $(\sum_k \lambda_k)^2 / \sum_k \lambda_k^2$ of the displacement second moment, and whether the spread
   is a property of the parent: the one-way intraclass correlation of $\ln\|\delta\|^2$ among siblings
   after centering within generation, with a within-generation permutation p-value.
2. Heritability of shift sensitivity, $\ln$ ``jitter_var`` floored at ``SHIFT_FLOOR``.
3. Heritability of the CLIP objectness utility ``u_broad``.
   Both are the correlation and regression slope of the child's value on the parent's after each is
   centered within generation, so that a trend shared by a whole population does not count.
   $\ln$ of the node count is reported as a reference trait that is inherited by construction.
4. Calibration of the predictive distribution of $\delta$, prequentially: the pairs of generation $g$
   are scored by a model fitted to generations before $g$. The models are
   ``iso``     $\mathcal{N}(0, \sigma_t^2 I_d)$, the transition model with no drift;
   ``blr``     $\mathcal{N}(M_t\psi, \sigma_t^2 (1 + \psi^\top(\kappa I + \Psi^\top\Psi)^{-1}\psi) I_d)$ with
               $M_t^\top = (\kappa I + \Psi^\top\Psi)^{-1}\Psi^\top\Delta$, the linear-Gaussian model with a
               drift field on the selector's random features $\psi$ and rows of $W$ drawn from
               $\mathcal{N}(0, (\sigma^2/\kappa) I_p)$;
   ``aniso``   $\mathcal{N}(0, C_t)$ with $C_t$ the running second moment shrunk toward $\sigma_t^2 I$;
   ``mix``     a scale mixture $\frac{1}{K}\sum_k \mathcal{N}(0, \tau_k^2 C_t)$ with $\tau_k^2$ the
               quantiles of past normalized squared norms.
   Reported: mean log predictive density per dimension and the coverage of the central 50% and 90%
   regions of the squared-norm statistic, using the Wilson-Hilferty approximation
   $\chi^2_d \approx d\,(1 - \tfrac{2}{9d} + Z\sqrt{2/(9d)})^3$.

A fifth block, ``reference``, was added after the four measurements were seen and is descriptive: it
gives the scales against which the spread is read (:func:`reference_scales`).

Statistics are computed per seed and summarized over seeds (mean, sample SD, exact sign-flip test
against zero where a sign is meaningful).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "8")

import numpy as np
import torch  # all linear algebra below is torch; numpy is used elementwise only (one OpenMP runtime)

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout, not the installed one

from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.provenance import build_provenance, write_provenance
from efe_picbreeder.stats import paired_comparison, sample_sd

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS: list[int] = [42, 137, 256, 512, 1024, 2027, 3141, 4243, 5501, 6067]
KAPPAS: tuple[float, ...] = (1.0, 10.0, 100.0)
START_GEN = 5
NUM_SCALES = 33
# Shift variances are floored at the reproducibility noise of the encoder before the logarithm: exact
# copies (the elitism clones) embed at a mean squared distance of 1.2e-5 from their originals over the
# ten runs, which is 3.0e-6 in the units of ``jitter_var`` (two views). Without the floor the 0.3% of
# individuals whose two views coincide enter as outliers 21 log units below the rest.
SHIFT_FLOOR = 3.0e-6


def build_pairs(log: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Child-parent index table of one run: every non-clone child of generations 1 to G - 1.

    Returns ``gen``, ``child`` (index within generation ``gen``), ``p1`` and ``p2`` (indices within
    generation ``gen - 1``; ``p2`` is -1 without crossover), all of shape ``(K,)``, and
    ``clone_child``, ``clone_parent``, ``clone_gen`` for the elitism clones.
    """
    genome_id, p1_id, p2_id, is_clone = log["genome_id"], log["parent1_id"], log["parent2_id"], log["is_clone"]
    num_gens, pop = genome_id.shape
    gen, child, p1, p2 = [], [], [], []
    c_gen, c_child, c_parent = [], [], []
    for g in range(1, num_gens):
        index = {int(i): j for j, i in enumerate(genome_id[g - 1].tolist())}
        for j in range(pop):
            a = index.get(int(p1_id[g, j]))
            if a is None:
                raise ValueError(f"generation {g}, individual {j}: parent {int(p1_id[g, j])} is not in generation {g - 1}")
            if bool(is_clone[g, j]):
                c_gen.append(g), c_child.append(j), c_parent.append(a)
                continue
            b = index.get(int(p2_id[g, j]), -1) if int(p2_id[g, j]) >= 0 else -1
            gen.append(g), child.append(j), p1.append(a), p2.append(b)
    as_long = lambda x: torch.tensor(x, dtype=torch.long)
    return {"gen": as_long(gen), "child": as_long(child), "p1": as_long(p1), "p2": as_long(p2),
            "clone_gen": as_long(c_gen), "clone_child": as_long(c_child), "clone_parent": as_long(c_parent)}


def _center_by(values: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """``values`` minus the mean of its group, shape ``(K,)``."""
    uniq, inv = torch.unique(groups, return_inverse=True)
    sums = torch.zeros(uniq.numel(), dtype=values.dtype).index_add_(0, inv, values)
    counts = torch.zeros(uniq.numel(), dtype=values.dtype).index_add_(0, inv, torch.ones_like(values))
    return values - (sums / counts)[inv]


def _ranks(x: torch.Tensor) -> torch.Tensor:
    """Average ranks (ties share the mean rank), shape ``(K,)``."""
    order = torch.argsort(x, stable=True)
    ranks = torch.empty_like(x, dtype=torch.float64)
    ranks[order] = torch.arange(1, x.numel() + 1, dtype=torch.float64)
    uniq, inv, counts = torch.unique(x, return_inverse=True, return_counts=True)
    sums = torch.zeros(uniq.numel(), dtype=torch.float64).index_add_(0, inv, ranks)
    return (sums / counts.double())[inv]


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    da, db = a - a.mean(), b - b.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    return float((da * db).sum() / denom) if denom > 0.0 else math.nan


def within_generation_stats(child: torch.Tensor, parent: torch.Tensor, gen: torch.Tensor) -> dict[str, float]:
    r"""Correlation and slope of child on parent after centering both within generation.

    The slope is $\sum \tilde c\,\tilde p / \sum \tilde p^2$ with $\tilde{\ }$ the centered values.
    """
    c, p = _center_by(child.double(), gen), _center_by(parent.double(), gen)
    spp = float((p * p).sum())
    return {
        "pearson": _pearson(c, p),
        "spearman": _pearson(_ranks(c), _ranks(p)),
        "slope": float((c * p).sum() / spp) if spp > 0.0 else math.nan,
        "num_pairs": float(c.numel()),
    }


def icc_oneway(values: torch.Tensor, groups: torch.Tensor) -> float:
    r"""One-way random-effects intraclass correlation for unbalanced groups.

    $\mathrm{ICC} = (MS_B - MS_W) / (MS_B + (k_0 - 1) MS_W)$ with
    $k_0 = (n - \sum_a n_a^2 / n) / (A - 1)$ for $A$ groups of sizes $n_a$.
    """
    v = values.double()
    uniq, inv, counts = torch.unique(groups, return_inverse=True, return_counts=True)
    a, n = int(uniq.numel()), int(v.numel())
    if a < 2 or n <= a:
        return math.nan
    cnt = counts.double()
    means = torch.zeros(a, dtype=torch.float64).index_add_(0, inv, v) / cnt
    ss_b = float((cnt * (means - v.mean()) ** 2).sum())
    ss_w = float(((v - means[inv]) ** 2).sum())
    ms_b, ms_w = ss_b / (a - 1), ss_w / (n - a)
    k0 = (n - float((cnt * cnt).sum()) / n) / (a - 1)
    denom = ms_b + (k0 - 1.0) * ms_w
    return float((ms_b - ms_w) / denom) if denom > 0.0 else math.nan


def sibling_icc(values: torch.Tensor, parent_key: torch.Tensor, gen: torch.Tensor, num_perm: int = 200, seed: int = 0) -> dict[str, float]:
    """ICC of ``values`` among siblings after centering within generation, with a permutation p-value.

    The permutation shuffles the centered values among the children of a generation, which keeps the
    family sizes and removes any tie between a child's value and its parent.
    """
    y = _center_by(values.double(), gen)
    observed = icc_oneway(y, parent_key)
    rng = torch.Generator().manual_seed(int(seed))
    exceed = 0
    order = torch.argsort(gen, stable=True)
    bounds = torch.unique_consecutive(gen[order], return_counts=True)[1].tolist()
    for _ in range(int(num_perm)):
        perm = torch.empty_like(order)
        start = 0
        for size in bounds:
            block = order[start:start + size]
            perm[start:start + size] = block[torch.randperm(size, generator=rng)]
            start += size
        shuffled = torch.empty_like(y)
        shuffled[order] = y[perm]
        exceed += int(icc_oneway(shuffled, parent_key) >= observed)
    return {"icc": observed, "p_perm": float((1 + exceed) / (num_perm + 1)), "num_children": float(y.numel()),
            "num_families": float(torch.unique(parent_key).numel())}


def _chi2_cdf_wh(x: torch.Tensor, dof: int) -> torch.Tensor:
    r"""Wilson-Hilferty approximation of the $\chi^2_{\mathrm{dof}}$ distribution function."""
    c = 2.0 / (9.0 * dof)
    zed = ((x.clamp_min(1e-300) / dof) ** (1.0 / 3.0) - (1.0 - c)) / math.sqrt(c)
    return 0.5 * (1.0 + torch.erf(zed / math.sqrt(2.0)))


def prequential_calibration(
    delta: torch.Tensor,
    gen: torch.Tensor,
    features: torch.Tensor | None = None,
    *,
    kappas: Sequence[float] = KAPPAS,
    start_gen: int = START_GEN,
    num_scales: int = NUM_SCALES,
) -> dict[str, Any]:
    """Prequential log density and coverage of the four predictive models for displacements.

    ``delta`` has shape ``(K, d)``, ``gen`` shape ``(K,)`` and ``features`` shape ``(K, p)`` (the
    selector's random features of the parent; ``None`` skips the drift model).
    """
    delta = delta.double()
    k_all, d = delta.shape
    gens = sorted(int(g) for g in torch.unique(gen).tolist())
    n_seen, sum_sq = 0, 0.0
    second = torch.zeros((d, d), dtype=torch.float64)  # running sum of delta delta^T
    past_scale: list[torch.Tensor] = []
    blr: dict[float, dict[str, torch.Tensor]] = {}
    if features is not None:
        features = features.double()
        p = features.shape[1]
        blr = {float(k): {"prec": float(k) * torch.eye(p, dtype=torch.float64), "rhs": torch.zeros((p, d), dtype=torch.float64)}
               for k in kappas}
    logp: dict[str, list[torch.Tensor]] = {"iso": [], "aniso": [], "mix": [], **{f"blr_kappa{int(k)}": [] for k in blr}}
    pit: dict[str, list[torch.Tensor]] = {"iso": [], "aniso": [], "mix": []}
    log2pi = math.log(2.0 * math.pi)

    for g in gens:
        rows = (gen == g).nonzero(as_tuple=True)[0]
        dg = delta[rows]  # (m, d)
        sq = (dg * dg).sum(dim=1)  # (m,)
        if g >= start_gen and n_seen >= d:
            sigma2 = sum_sq / (n_seen * d)
            # iso
            logp["iso"].append(-0.5 * (d * (log2pi + math.log(sigma2)) + sq / sigma2) / d)
            pit["iso"].append(_chi2_cdf_wh(sq / sigma2, d))
            # aniso: C = (S + d sigma2 I) / (n + d), eigendecomposed
            cov = (second + d * sigma2 * torch.eye(d, dtype=torch.float64)) / (n_seen + d)
            evals, evecs = torch.linalg.eigh(cov)
            evals = evals.clamp_min(1e-12)
            maha = ((dg @ evecs) ** 2 / evals).sum(dim=1)  # (m,)
            logdet = float(torch.log(evals).sum())
            logp["aniso"].append(-0.5 * (d * log2pi + logdet + maha) / d)
            pit["aniso"].append(_chi2_cdf_wh(maha, d))
            # mix: tau_k^2 are quantiles of past maha / d
            hist = torch.cat(past_scale) if past_scale else torch.ones(1, dtype=torch.float64)
            qs = torch.linspace(0.5 / num_scales, 1.0 - 0.5 / num_scales, num_scales, dtype=torch.float64)
            tau2 = torch.quantile(hist, qs).clamp_min(1e-6)  # (K,)
            comp = -0.5 * (d * log2pi + logdet + d * torch.log(tau2)[None, :] + maha[:, None] / tau2[None, :])  # (m, K)
            logp["mix"].append((torch.logsumexp(comp, dim=1) - math.log(num_scales)) / d)
            pit["mix"].append(_chi2_cdf_wh(maha[:, None] / tau2[None, :], d).mean(dim=1))
            past_scale.append(maha / d)
            # blr: delta = W psi + xi, rows of W ~ N(0, (sigma2 / kappa) I), xi ~ N(0, sigma2 I)
            for kappa, state in blr.items():
                psi = features[rows]  # (m, p)
                chol = torch.linalg.cholesky(state["prec"])
                sol = torch.cholesky_solve(psi.T, chol)  # (p, m)
                lev = (psi.T * sol).sum(dim=0)  # (m,) psi^T Prec^{-1} psi
                mean = psi @ torch.cholesky_solve(state["rhs"], chol)  # (m, d), ridge estimate of the drift
                var = sigma2 * (1.0 + lev)  # (m,)
                res = ((dg - mean) ** 2).sum(dim=1)
                logp[f"blr_kappa{int(kappa)}"].append(-0.5 * (d * (log2pi + torch.log(var)) + res / var) / d)
        elif n_seen >= d:
            sigma2 = sum_sq / (n_seen * d)
            cov = (second + d * sigma2 * torch.eye(d, dtype=torch.float64)) / (n_seen + d)
            evals, evecs = torch.linalg.eigh(cov)
            past_scale.append((((dg @ evecs) ** 2 / evals.clamp_min(1e-12)).sum(dim=1)) / d)
        # update with this generation's pairs
        n_seen += int(rows.numel())
        sum_sq += float(sq.sum())
        second += dg.T @ dg
        if blr:
            psi = features[rows]
            for state in blr.values():
                state["prec"] += psi.T @ psi
                state["rhs"] += psi.T @ dg

    out: dict[str, Any] = {"num_scored": float(sum(int(x.numel()) for x in logp["iso"])), "num_pairs": float(k_all)}
    for name, parts in logp.items():
        out[f"logp_per_dim_{name}"] = float(torch.cat(parts).mean()) if parts else math.nan
    for name, parts in pit.items():
        if parts:
            u = torch.cat(parts)
            out[f"coverage50_{name}"] = float(((u >= 0.25) & (u <= 0.75)).double().mean())
            out[f"coverage90_{name}"] = float(((u >= 0.05) & (u <= 0.95)).double().mean())
    return out


def reference_scales(log: dict[str, Any], pairs: dict[str, torch.Tensor]) -> dict[str, float]:
    r"""Reference scales for the offspring spread of single-parent children (descriptive).

    Added after the four measurements were seen. Embeddings are unit vectors, so
    $\|\delta\|^2 = 2(1 - \cos)$. Reported: the mean squared distance of a child to its parent, to
    the other selected individuals of the parent's generation (the alternatives a parent-selection
    policy chooses among) and to every other individual of that generation; the share of children
    whose nearest selected individual is the parent, with the mean rank of the parent among the
    selected; the regression of the child embedding on the parent embedding after centering each
    within generation, $h = \sum\langle\tilde c, \tilde p\rangle / \sum\|\tilde p\|^2$, with the
    matching correlation; the coefficient of variation of $\|\delta\|^2$, which is $\sqrt{2/d}$ for an
    isotropic Gaussian; and $\sigma_m^2$ in thirds of the run.
    """
    z = log["embeddings"].double()  # (G, N, d)
    selected = log["selected"].bool()  # (G, N)
    d = z.shape[-1]
    single = pairs["p2"] < 0
    gen, child, p1 = pairs["gen"][single], pairs["child"][single], pairs["p1"][single]
    to_parent, to_selected, to_generation, ranks, pair_gen = [], [], [], [], []
    num_unselected_parents = 0
    cov_cp, var_p, var_c = 0.0, 0.0, 0.0
    for g in sorted(int(x) for x in torch.unique(gen).tolist()):
        rows = (gen == g).nonzero(as_tuple=True)[0]
        z_c, z_prev = z[g, child[rows]], z[g - 1]  # (m, d), (N, d)
        dist = (z_c[:, None, :] - z_prev[None, :, :]).pow(2).sum(dim=-1)  # (m, N)
        own = dist.gather(1, p1[rows][:, None]).squeeze(1)  # (m,)
        sel = selected[g - 1]  # (N,)
        ok = sel[p1[rows]]  # (m,) parent is among the selected
        num_unselected_parents += int((~ok).sum())
        to_parent.append(own)
        pair_gen.append(torch.full_like(own, float(g)))
        to_generation.append((dist.sum(dim=1) - own) / (dist.shape[1] - 1))
        num_sel = int(sel.sum())
        if bool(ok.any()) and num_sel > 1:
            d_sel = dist[ok][:, sel]  # (m_ok, M)
            to_selected.append((d_sel.sum(dim=1) - own[ok]) / (num_sel - 1))
            ranks.append(1.0 + (d_sel < own[ok][:, None]).double().sum(dim=1))
        c_t, p_t = z_c - z_c.mean(dim=0), z_prev[p1[rows]] - z_prev[p1[rows]].mean(dim=0)  # (m, d) each
        cov_cp += float((c_t * p_t).sum())
        var_p += float((p_t * p_t).sum())
        var_c += float((c_t * c_t).sum())
    own_all, gen_all = torch.cat(to_parent), torch.cat(pair_gen)
    rank_all = torch.cat(ranks) if ranks else torch.full((1,), math.nan, dtype=torch.float64)
    g_max = float(gen_all.max())
    thirds = [(gen_all <= g_max / 3.0), (gen_all > g_max / 3.0) & (gen_all <= 2.0 * g_max / 3.0), (gen_all > 2.0 * g_max / 3.0)]
    out = {
        "mean_sq_dist_to_parent": float(own_all.mean()),
        "mean_cosine_to_parent": float(1.0 - 0.5 * own_all.mean()),
        "mean_sq_dist_to_other_selected": float(torch.cat(to_selected).mean()) if to_selected else math.nan,
        "mean_sq_dist_to_other_in_generation": float(torch.cat(to_generation).mean()),
        "parent_is_nearest_selected_share": float((rank_all == 1.0).double().mean()),
        "parent_mean_rank_among_selected": float(rank_all.mean()),
        "num_unselected_parents": float(num_unselected_parents),
        "embedding_regression_slope": cov_cp / var_p if var_p > 0.0 else math.nan,
        "embedding_correlation": cov_cp / math.sqrt(var_p * var_c) if var_p > 0.0 and var_c > 0.0 else math.nan,
        "sq_norm_cv": float(own_all.std() / own_all.mean()) if own_all.numel() > 1 else math.nan,
    }
    for name, mask in zip(("first", "middle", "last"), thirds):
        out[f"sigma_m2_per_dim_{name}_third"] = float(own_all[mask].mean() / d) if bool(mask.any()) else math.nan
    return out


def analyze_run(log: dict[str, Any], rff: RffBlrObserver, *, num_perm: int = 200) -> dict[str, Any]:
    """All four measurements for one logged run."""
    pairs = build_pairs(log)
    z = log["embeddings"].double()  # (G, N, d)
    d = z.shape[-1]
    gen, child, p1, p2 = pairs["gen"], pairs["child"], pairs["p1"], pairs["p2"]
    single = p2 < 0
    z_child, z_p1 = z[gen, child], z[gen - 1, p1]  # (K, d)
    delta = z_child - z_p1
    sq = (delta * delta).sum(dim=1)

    out: dict[str, Any] = {"num_children": float(gen.numel()), "num_single_parent": float(single.sum()),
                           "num_crossover": float((~single).sum()), "num_clones": float(pairs["clone_gen"].numel())}

    # Encoder reproducibility noise from exact copies.
    cg, cc, cp = pairs["clone_gen"], pairs["clone_child"], pairs["clone_parent"]
    clone_dist = (z[cg, cc] - z[cg - 1, cp]).norm(dim=1) if cg.numel() else torch.zeros(1, dtype=torch.float64)
    floor = float(torch.quantile(clone_dist, 0.99))
    out["clone_distance_median"] = float(clone_dist.median())
    out["clone_distance_q99"] = floor

    # 1. spread
    s_sq, s_gen = sq[single], gen[single]
    norm = s_sq.sqrt()
    neutral = norm <= floor
    quant = torch.quantile(norm, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64))
    jv = log["jitter_var"].double()
    sigma_m2 = float(s_sq.mean() / d)
    sigma_a2 = float(2.0 * jv[torch.isfinite(jv)].mean() / d)
    second = delta[single].T @ delta[single]
    lam = torch.linalg.eigvalsh(second).clamp_min(0.0)
    cross = ~single
    mid = z_child[cross] - 0.5 * (z_p1[cross] + z[gen[cross] - 1, p2[cross]])
    out["spread"] = {
        "sigma_m2_per_dim": sigma_m2,
        "mean_sq_norm": float(s_sq.mean()),
        "norm_q05": float(quant[0]), "norm_q25": float(quant[1]), "norm_median": float(quant[2]),
        "norm_q75": float(quant[3]), "norm_q95": float(quant[4]),
        "neutral_share": float(neutral.double().mean()),
        "share_of_energy_in_top_decile": float(torch.sort(s_sq, descending=True).values[: max(1, s_sq.numel() // 10)].sum() / s_sq.sum()),
        "participation_ratio": float(lam.sum() ** 2 / (lam * lam).sum()),
        "sigma_a2_per_dim": sigma_a2,
        "ratio_V_sigma_m2_over_sigma_a2": float(2.0 * sigma_m2 / sigma_a2) if sigma_a2 > 0 else math.nan,
        "crossover_mean_sq_norm_to_first_parent": float(sq[cross].mean()) if cross.any() else math.nan,
        "crossover_mean_sq_norm_to_midparent": float((mid * mid).sum(dim=1).mean()) if cross.any() else math.nan,
    }
    log_sq = torch.log(s_sq.clamp_min(floor * floor if floor > 0 else 1e-12))
    parent_key = (s_gen - 1) * 100_000 + p1[single]
    out["spread"]["sibling_icc_log_sq_norm"] = sibling_icc(log_sq, parent_key, s_gen, num_perm=num_perm, seed=int(log["seed"]))
    out["spread"]["sibling_icc_neutral_flag"] = sibling_icc(neutral.double(), parent_key, s_gen, num_perm=num_perm, seed=int(log["seed"]) + 1)
    # is the parent-level spread predictable from what the selector already has?
    par_uniq, par_inv, par_cnt = torch.unique(parent_key, return_inverse=True, return_counts=True)
    par_mean = torch.zeros(par_uniq.numel(), dtype=torch.float64).index_add_(0, par_inv, log_sq) / par_cnt.double()
    first = torch.zeros(par_uniq.numel(), dtype=torch.long).scatter_(0, par_inv, torch.arange(par_inv.numel()))
    pg, pi = s_gen[first] - 1, p1[single][first]
    predictors = {"parent_epistemic": log["epistemic"].double()[pg, pi], "parent_log_jitter_var": torch.log(jv[pg, pi].clamp_min(SHIFT_FLOOR)),
                  "parent_num_nodes": log["num_nodes"].double()[pg, pi]}
    out["spread"]["family_mean_log_sq_norm_vs"] = {
        name: within_generation_stats(par_mean, value, pg)["spearman"] for name, value in predictors.items()
    }

    # 2 and 3. heritability, single-parent children and all children with the midparent
    traits: dict[str, torch.Tensor] = {"log_jitter_var": torch.log(jv.clamp_min(SHIFT_FLOOR)), "log_num_nodes": torch.log(log["num_nodes"].double())}
    if "u_broad" in log:
        traits["u_broad"] = log["u_broad"].double()
        traits["objectness_margin"] = log["objectness_margin"].double()
    out["heritability"] = {}
    for name, t in traits.items():
        c_val, p_val = t[gen, child], t[gen - 1, p1]
        midparent = torch.where(single, p_val, 0.5 * (p_val + t[gen - 1, p2.clamp_min(0)]))
        out["heritability"][name] = {
            "single_parent": within_generation_stats(c_val[single], p_val[single], gen[single]),
            "all_children_midparent": within_generation_stats(c_val, midparent, gen),
            "single_parent_non_neutral": within_generation_stats(c_val[single][~neutral], p_val[single][~neutral], gen[single][~neutral]),
        }

    # 4. calibration on non-neutral single-parent pairs
    keep = single.clone()
    keep[single] = ~neutral
    feats = rff.features(z_p1[keep].float()).double().cpu()
    out["calibration"] = prequential_calibration(delta[keep], gen[keep], feats)
    if "selected" in log:
        out["reference"] = reference_scales(log, pairs)
    return out


def _across(values: Sequence[float], test_sign: bool) -> dict[str, Any]:
    v = [float(x) for x in values if math.isfinite(float(x))]
    block: dict[str, Any] = {"mean": float(np.mean(v)) if v else math.nan, "sd": sample_sd(v) if len(v) > 1 else math.nan,
                             "min": float(np.min(v)) if v else math.nan, "max": float(np.max(v)) if v else math.nan, "n": len(v)}
    if test_sign and len(v) > 1:
        t = paired_comparison(v, [0.0] * len(v), higher_is_better=True)
        block.update(p_two_sided=float(t["p_two_sided"]), positive=int(t["a_wins"]), ci_low=float(t["ci_low"]), ci_high=float(t["ci_high"]))
    return block


def _flatten(prefix: str, node: Any, out: dict[str, float]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), value, out)
    elif isinstance(node, (int, float)):
        out[prefix] = float(node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--log-dir", type=str, default="outputs/paper1/lineage_logging_10seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--num-perm", type=int, default=200)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))
    log_dir = Path(args.log_dir) if Path(args.log_dir).is_absolute() else REPO_ROOT / args.log_dir

    rff = RffBlrObserver(embed_dim=384, num_features=1024, lengthscales=(0.4, 0.8, 1.4), seed=0, device="cpu")
    per_seed: dict[str, Any] = {}
    for seed in args.seeds:
        path = log_dir / "runs" / f"rff_blr_logged_seed{seed}" / "lineage_log.pt"
        if not path.exists():
            print(f"missing {path}")
            continue
        log = torch.load(path, map_location="cpu", weights_only=True)
        per_seed[str(seed)] = analyze_run(log, rff, num_perm=int(args.num_perm))
        cal = per_seed[str(seed)]["calibration"]
        print(f"seed {seed}: sigma_m2/dim {per_seed[str(seed)]['spread']['sigma_m2_per_dim']:.3e}, "
              f"logp/dim iso {cal['logp_per_dim_iso']:.3f} mix {cal['logp_per_dim_mix']:.3f}", flush=True)

    flat: dict[str, list[float]] = {}
    for record in per_seed.values():
        one: dict[str, float] = {}
        _flatten("", record, one)
        for key, value in one.items():
            flat.setdefault(key, []).append(value)
    signed = ("pearson", "spearman", "slope", "icc", "family_mean_log_sq_norm_vs")
    summary = {key: _across(values, any(tag in key for tag in signed)) for key, values in sorted(flat.items())}
    # differences of calibration scores against the stated isotropic model
    base = flat.get("calibration.logp_per_dim_iso", [])
    for key in [k for k in flat if k.startswith("calibration.logp_per_dim_") and not k.endswith("_iso")]:
        if len(flat[key]) == len(base) and base:
            summary[f"{key}.minus_iso"] = _across([a - b for a, b in zip(flat[key], base)], True)

    out_path = log_dir / "heritability_analysis.json"
    out_path.write_text(json.dumps({"seeds": list(per_seed), "summary": summary, "per_seed": per_seed}, indent=2), encoding="utf-8")
    write_provenance(out_path, build_provenance({"kappas": KAPPAS, "start_gen": START_GEN, "num_scales": NUM_SCALES,
                                                 "num_perm": int(args.num_perm)}, repo_root=REPO_ROOT))

    def _line(key: str) -> str:
        b = summary[key]
        tail = f", positive on {b['positive']}/{b['n']}, p={b['p_two_sided']:.4f}" if "p_two_sided" in b else ""
        return f"  {key}: {b['mean']:.4g} +/- {b['sd']:.3g} [{b['min']:.4g}, {b['max']:.4g}]{tail}"

    for prefix in ("num_", "clone_", "spread.", "heritability.", "calibration.", "reference."):
        print(f"\n{prefix}")
        for key in summary:
            if key.startswith(prefix) and not key.endswith("num_pairs") and "p_perm" not in key:
                print(_line(key))
    for key in summary:
        if "p_perm" in key:
            print(f"  {key}: per-seed permutation p max {summary[key]['max']:.4f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

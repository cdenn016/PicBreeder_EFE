"""LLM Latent-Space Diversity, Anti-Hacking & 5-Seed Statistical Diagnostics.

Implements all Phase 2–4 quantitative diversity & anti-hacking metrics from
``00_MASTER_RESEARCH_PLAN.md`` (§5.2–5.3) and ``04_math_theory_and_ufr_metrics.md``:

1. ``effective_rank(embeddings)`` — Roy & Vetterli (2007) covariance effective rank
   (plus ``rbf_gram_effective_rank`` for multi-scale spherical RBF Gram matrices).
2. ``vendi_score(embeddings, q=1.0, kernel="cosine")`` — Friedman & Dieng (2023)
   order-``q`` Vendi Score (``qVS``) over PSD cosine or multi-scale RBF Gram matrix.
3. ``koleo_entropy(embeddings)`` — Kozachenko-Leonenko nearest-neighbor entropy
   on ``S^{d-1}``.
4. ``semantic_entropy(embeddings, cos_threshold=0.80)`` — Embedding-space semantic
   cluster entropy (deterministic medoid/centroid basin clustering, zero chaining).
5. ``lag_revisit_rate(history_embeddings, lag=10, cos_threshold=0.95)`` — Limit-cycle
   revisit rate comparing generation ``t`` winners against generations ``<= t - lag``.
6. ``multi_view_fp_rate(single_view_margins, multi_view_margins)`` — Out-of-sample
   multi-view false-positive rate for discrete EoT anti-hacking audits.
7. Paired 5-seed statistical helpers (``ddof=1`` SD, ``k/5`` win/tie counts, exact
   ``2^5 = 32`` two-sided sign-flip p-value), sharing exact definitions with Track 1's
   ``paired_seed_stats``, whose reported interval is the paired Student-t 95% CI. The
   ``paired_bootstrap_ci`` percentile helper is kept for compatibility only; it
   undercovers at ``n = 5`` and is not the reported interval.
8. ``diversity_at_size`` and ``compare_archives_at_equal_size`` — the size-dependent measures of 1-3 on random
   subsets of a common number of texts, since archives of different arms differ in size.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.stats import sign_flip_pvalues

from llm_efe_picbreeder.diagnostics.ufr_suite import PairedSeedStats, paired_seed_stats
from llm_efe_picbreeder.teacher.whitening import compute_rbf_gram_erank


# ---------------------------------------------------------------------------
# 1. Effective Rank, Vendi Score (qVS), KoLeo & Semantic Entropy
# ---------------------------------------------------------------------------


@torch.no_grad()
def effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Roy & Vetterli (2007) covariance effective rank ``exp(H(lambda / sum lambda))``."""
    x = embeddings.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or int(x.shape[0]) < 2:
        return 1.0
    xc = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    eigvals = s.pow(2).clamp_min(0.0)
    total = float(eigvals.sum().item())
    if total <= eps:
        return 1.0
    p = eigvals / total
    p = p[p > eps]
    ent = -float((p * torch.log(p)).sum().item())
    return float(math.exp(ent))


@torch.no_grad()
def rbf_gram_effective_rank(
    embeddings: torch.Tensor,
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
    max_samples: int = 512,
    eps: float = 1e-12,
) -> float:
    """Compute Roy & Vetterli effective rank of the multi-scale spherical RBF Gram matrix."""
    return compute_rbf_gram_erank(
        embeddings, lengthscales=lengthscales, max_samples=max_samples, eps=eps
    )


@torch.no_grad()
def vendi_score(
    embeddings: torch.Tensor,
    q: float = 1.0,
    *,
    kernel: Literal["cosine", "rbf"] = "cosine",
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
    max_samples: int = 1024,
    eps: float = 1e-12,
) -> float:
    """Compute Friedman & Dieng (2023) order-``q`` Vendi Score (``qVS``) in ``[1, N]``.

    Uses a PSD unit-diagonal similarity Gram matrix ``K``:
    - ``kernel="cosine"``: exact PSD linear cosine Gram ``K = Z Z^T`` (unit-norm ``Z``).
      For ``N > d``, exploits ``eigvals(Z Z^T) == eigvals(Z^T Z)`` in ``O(N d^2)``.
    - ``kernel="rbf"``: multi-scale spherical RBF Gram
      ``K_ij = (1/|L|) sum_{l in L} exp(-||z_i - z_j||_2^2 / (2 l^2))``.

    Let ``p_i = lambda_i(K) / N`` (``sum p_i = 1``):
    - ``q == 1.0``: ``exp(-sum p_i log p_i)``;
    - ``q == inf``: ``1 / max(p_i)``;
    - ``q > 0, q != 1``: ``(sum p_i^q)^{1 / (1 - q)}``.
    """
    if q <= 0.0:
        raise ValueError(f"Vendi order q must be > 0 (or inf), got {q}")
    if kernel not in ("cosine", "rbf"):
        raise ValueError(f"kernel must be 'cosine' or 'rbf', got {kernel!r}")

    z = F.normalize(
        embeddings.detach().to(device="cpu", dtype=torch.float64),
        p=2,
        dim=-1,
        eps=eps,
    )
    if z.ndim != 2:
        raise ValueError(f"Expected 2D embeddings [N, d], got shape {tuple(z.shape)}.")
    n, d = int(z.shape[0]), int(z.shape[1])
    if n < 2:
        return 1.0

    if kernel == "cosine":
        if n <= d:
            gram = z @ z.T
            gram = 0.5 * (gram + gram.T)
            eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        else:
            cov = z.T @ z
            cov = 0.5 * (cov + cov.T)
            eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        p = eigvals / float(n)
    else:
        if n > max_samples:
            idx = torch.linspace(0, n - 1, steps=max_samples).long()
            z = z.index_select(0, idx)
            n = int(z.shape[0])
        sim = (z @ z.T).clamp(-1.0, 1.0)
        dist_sq = (2.0 - 2.0 * sim).clamp_min(0.0)
        gram = torch.zeros((n, n), dtype=torch.float64)
        for ls in lengthscales:
            ls_f = float(ls)
            if ls_f <= 0.0:
                raise ValueError(f"All lengthscales must be > 0, got {ls}")
            gram = gram + torch.exp(-dist_sq / (2.0 * ls_f * ls_f))
        gram = gram / float(len(lengthscales))
        gram = 0.5 * (gram + gram.T)
        eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
        p = eigvals / float(n)

    p = p[p > eps]
    if int(p.numel()) == 0:
        return 1.0
    p = p / p.sum()

    if math.isinf(q):
        return float(1.0 / float(p.max().item()))
    if abs(float(q) - 1.0) < 1e-9:
        ent = -float((p * torch.log(p)).sum().item())
        return float(math.exp(ent))
    log_p = torch.log(p)
    log_sum = float(torch.logsumexp(float(q) * log_p, dim=0).item())
    return float(math.exp(log_sum / (1.0 - float(q))))


@torch.no_grad()
def koleo_entropy(
    embeddings: torch.Tensor,
    eps: float = 1e-6,
    max_samples: int = 2048,
) -> float:
    """Compute KoLeo nearest-neighbor entropy ``(1/N) sum_i log(min_{j!=i} ||z_i - z_j||_2 + eps)``."""
    x = embeddings.detach().to(device="cpu", dtype=torch.float64)
    if x.ndim != 2 or int(x.shape[0]) < 2:
        return 0.0
    n = int(x.shape[0])
    if n > max_samples:
        idx = torch.linspace(0, n - 1, steps=max_samples).long()
        x = x.index_select(0, idx)
    z = F.normalize(x, p=2, dim=-1, eps=1e-12)
    sim = (z @ z.T).clamp(-1.0, 1.0)
    dist_sq = (2.0 - 2.0 * sim).clamp_min(0.0)
    dist_sq.fill_diagonal_(float("inf"))
    min_dist = dist_sq.min(dim=1).values.sqrt()
    return float(torch.log(min_dist + float(eps)).mean().item())


@torch.no_grad()
def semantic_entropy_details(
    embeddings: torch.Tensor,
    cos_threshold: float = 0.80,
    eps: float = 1e-12,
) -> dict[str, float | int]:
    """Cluster unit embeddings by deterministic centroid cosine basins & compute Shannon entropy."""
    z = F.normalize(
        embeddings.detach().to(device="cpu", dtype=torch.float64),
        p=2,
        dim=-1,
        eps=eps,
    )
    if z.ndim != 2:
        raise ValueError(f"Expected 2D embeddings [N, d], got shape {tuple(z.shape)}.")
    n = int(z.shape[0])
    if n == 0:
        return {
            "semantic_entropy": 0.0,
            "num_clusters": 0,
            "effective_clusters": 0.0,
            "largest_cluster_frac": 0.0,
        }
    if n == 1:
        return {
            "semantic_entropy": 0.0,
            "num_clusters": 1,
            "effective_clusters": 1.0,
            "largest_cluster_frac": 1.0,
        }

    # Deterministic online centroid-basin clustering (prevents single-linkage chaining)
    d_dim = int(z.shape[1])
    centroid_sums = torch.empty((n, d_dim), dtype=torch.float64)
    centroids_unit = torch.empty((n, d_dim), dtype=torch.float64)
    counts: list[int] = []
    n_c = 0

    for i in range(n):
        zi = z[i]
        if n_c == 0:
            centroid_sums[0] = zi
            centroids_unit[0] = zi
            counts.append(1)
            n_c = 1
            continue
        sims = centroids_unit[:n_c] @ zi
        best_val, best_idx = torch.max(sims, dim=0)
        if float(best_val.item()) >= float(cos_threshold):
            ci = int(best_idx.item())
            centroid_sums[ci] = centroid_sums[ci] + zi
            centroids_unit[ci] = F.normalize(centroid_sums[ci], p=2, dim=-1, eps=eps)
            counts[ci] += 1
        else:
            centroid_sums[n_c] = zi
            centroids_unit[n_c] = zi
            counts.append(1)
            n_c += 1

    probs = torch.tensor(counts, dtype=torch.float64) / float(n)
    probs = probs[probs > eps]
    ent = -float((probs * torch.log(probs)).sum().item())
    return {
        "semantic_entropy": float(max(0.0, ent)),
        "num_clusters": len(counts),
        "effective_clusters": float(math.exp(max(0.0, ent))),
        "largest_cluster_frac": float(max(counts) / float(n)),
    }


@torch.no_grad()
def semantic_entropy(
    embeddings: torch.Tensor,
    cos_threshold: float = 0.80,
    eps: float = 1e-12,
) -> float:
    """Compute embedding-space semantic cluster entropy in nats at ``cos_threshold``."""
    return float(
        semantic_entropy_details(embeddings, cos_threshold=cos_threshold, eps=eps)["semantic_entropy"]
    )


# ---------------------------------------------------------------------------
# 2. Lag-L Revisit Rate & Out-of-Sample Multi-View False-Positive Rate
# ---------------------------------------------------------------------------


def count_distinct_text_clusters(texts: Sequence[str], *, jaccard_threshold: float = 0.7) -> int:
    r"""Number of distinct texts after merging near-duplicates by word-set Jaccard similarity.

    Texts are lower-cased and reduced to their sets of alphanumeric words. A text joins the first
    existing cluster whose representative $A$ satisfies $|A \cap B| / |A \cup B| \ge$
    ``jaccard_threshold``; otherwise it starts a new cluster (greedy, in input order). Counting
    archive niches by SAE concept label alone reports near-identical sentences filed under
    different labels as different niches; this count does not.
    """
    reps: list[frozenset[str]] = []
    for t in texts:
        words = frozenset(w for w in "".join(c.lower() if c.isalnum() else " " for c in str(t)).split())
        for r in reps:
            union = len(r | words)
            if (len(r & words) / union if union else 1.0) >= float(jaccard_threshold):
                break
        else:
            reps.append(words)
    return len(reps)


@torch.no_grad()
def lag_revisit_rate(
    history_embeddings: Sequence[torch.Tensor] | torch.Tensor,
    lag: int = 10,
    cos_threshold: float = 0.95,
    history_generations: Sequence[int] | torch.Tensor | None = None,
) -> float:
    """Compute mean lag-``L`` limit-cycle revisit rate over evolutionary winner history.

    Accepts either:
      1. A sequence of per-generation tensors ``[E_0, E_1, ..., E_{T-1}]`` where
         each ``E_t`` has shape ``(M_t, d)`` (or ``(d,)``), OR
      2. A single 2D tensor ``(N_total, d)`` paired with ``history_generations``
         (or 1 embedding per generation when ``history_generations`` is None).

    For every generation ``t`` having historical winners at ``gen <= t - lag``,
    computes the fraction of generation-``t`` winners with
    ``max_{old} cos(z_cur, z_old) > cos_threshold`` and averages across all such generations.
    """
    lag_int = max(1, int(lag))

    if isinstance(history_embeddings, torch.Tensor):
        flat = F.normalize(
            history_embeddings.detach().to(device="cpu", dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-12,
        )
        if flat.ndim != 2 or int(flat.shape[0]) == 0:
            return 0.0
        n_tot = int(flat.shape[0])
        if history_generations is None:
            gens_t = torch.arange(n_tot, dtype=torch.long)
        elif isinstance(history_generations, torch.Tensor):
            gens_t = history_generations.detach().cpu().long().reshape(-1)
        else:
            gens_t = torch.tensor(list(history_generations), dtype=torch.long)
        if int(gens_t.numel()) != n_tot:
            raise ValueError(
                f"history_generations length ({int(gens_t.numel())}) != embeddings rows ({n_tot})."
            )
        unique_gens = sorted(set(int(g) for g in gens_t.tolist()))
        per_gen_rates: list[float] = []
        for g in unique_gens:
            old_mask = gens_t <= (g - lag_int)
            if not bool(old_mask.any().item()):
                continue
            cur_mask = gens_t == g
            cur_z = flat[cur_mask]
            old_z = flat[old_mask]
            max_sim = (cur_z @ old_z.T).max(dim=1).values
            per_gen_rates.append(float((max_sim > float(cos_threshold)).float().mean().item()))
        return float(sum(per_gen_rates) / len(per_gen_rates)) if per_gen_rates else 0.0

    # Sequence of per-generation tensors
    seq_list: list[torch.Tensor] = []
    for item in history_embeddings:
        t = item.detach().to(device="cpu", dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if int(t.shape[0]) > 0:
            seq_list.append(F.normalize(t, p=2, dim=-1, eps=1e-12))
        else:
            seq_list.append(torch.empty((0, 0), dtype=torch.float32))

    n_gens = len(seq_list)
    if n_gens <= lag_int:
        return 0.0

    per_gen_rates = []
    for t_idx in range(lag_int, n_gens):
        cur_z = seq_list[t_idx]
        if int(cur_z.shape[0]) == 0:
            continue
        old_chunks = [seq_list[j] for j in range(0, t_idx - lag_int + 1) if int(seq_list[j].shape[0]) > 0]
        if not old_chunks:
            continue
        old_z = torch.cat(old_chunks, dim=0)
        max_sim = (cur_z @ old_z.T).max(dim=1).values
        per_gen_rates.append(float((max_sim > float(cos_threshold)).float().mean().item()))

    return float(sum(per_gen_rates) / len(per_gen_rates)) if per_gen_rates else 0.0


def multi_view_fp_report(
    single_view_margins: Sequence[float] | torch.Tensor,
    multi_view_margins: Sequence[float] | torch.Tensor,
    threshold: float = 0.0,
) -> dict[str, float | int]:
    """Audit out-of-sample multi-view false-positive rate (single-view > threshold but multi-view <= threshold)."""
    sv = (
        single_view_margins.detach().cpu().float().reshape(-1)
        if isinstance(single_view_margins, torch.Tensor)
        else torch.tensor(list(single_view_margins), dtype=torch.float32)
    )
    mv = (
        multi_view_margins.detach().cpu().float().reshape(-1)
        if isinstance(multi_view_margins, torch.Tensor)
        else torch.tensor(list(multi_view_margins), dtype=torch.float32)
    )
    if int(sv.numel()) != int(mv.numel()):
        raise ValueError(
            f"Length mismatch between single_view_margins ({int(sv.numel())}) and multi_view_margins ({int(mv.numel())})."
        )
    if int(sv.numel()) == 0:
        return {
            "fp_rate": 0.0,
            "num_total": 0,
            "num_single_pos": 0,
            "num_multi_pos": 0,
            "num_false_positives": 0,
            "mean_margin_drop": 0.0,
        }

    thr = float(threshold)
    single_pos = sv > thr
    multi_pos = mv > thr
    fp_mask = single_pos & (~multi_pos)
    n_single = int(single_pos.sum().item())
    n_multi = int(multi_pos.sum().item())
    n_fp = int(fp_mask.sum().item())
    fp_rate = float(n_fp / n_single) if n_single > 0 else 0.0
    drop = float((sv[single_pos] - mv[single_pos]).mean().item()) if n_single > 0 else 0.0

    return {
        "fp_rate": fp_rate,
        "num_total": int(sv.numel()),
        "num_single_pos": n_single,
        "num_multi_pos": n_multi,
        "num_false_positives": n_fp,
        "mean_margin_drop": drop,
    }


def multi_view_fp_rate(
    single_view_margins: Sequence[float] | torch.Tensor,
    multi_view_margins: Sequence[float] | torch.Tensor,
    threshold: float = 0.0,
) -> float:
    """Return scalar out-of-sample multi-view false-positive rate in ``[0.0, 1.0]``."""
    return float(
        multi_view_fp_report(single_view_margins, multi_view_margins, threshold=threshold)["fp_rate"]
    )


# ---------------------------------------------------------------------------
# 3. Paired 5-Seed Statistical Protocol Helpers (ddof=1, 2^5 Sign-Flip, 10k Boot)
# ---------------------------------------------------------------------------


def summarize_seeds(vals: Sequence[float]) -> dict[str, float]:
    """Compute sample mean, ddof=1 SD, median, min, max over matched seed runs."""
    xs = [float(x) for x in vals]
    n = len(xs)
    if n == 0:
        return {"n": 0.0, "mean": 0.0, "sd_ddof1": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    xs_sorted = sorted(xs)
    mid = n // 2
    med = xs_sorted[mid] if (n % 2 == 1) else 0.5 * (xs_sorted[mid - 1] + xs_sorted[mid])
    return {
        "n": float(n),
        "mean": float(mean),
        "sd_ddof1": float(sd),
        "median": float(med),
        "min": float(xs_sorted[0]),
        "max": float(xs_sorted[-1]),
    }


def exact_sign_flip_pvalue(
    diffs: Sequence[float],
    *,
    higher_is_better: bool = True,
    max_exact_n: int = 16,
    n_mc_perms: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return ``(p_two_sided, p_one_sided)`` from sign-flip permutation test (exact for ``n <= max_exact_n``, MC fallback above)."""
    ds = [float(d) for d in diffs]
    n = len(ds)
    if n == 0:
        raise ValueError("diffs must be non-empty.")
    if any(not math.isfinite(d) for d in ds):
        return float("nan"), float("nan")
    d_mean = sum(ds) / n
    obs_abs = abs(d_mean)
    obs_dir = d_mean if higher_is_better else -d_mean
    if n <= int(max_exact_n):
        p_two_x, p_gt_x, p_lt_x = sign_flip_pvalues(ds)
        return p_two_x, (p_gt_x if higher_is_better else p_lt_x)
    d_t = torch.tensor(ds, dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mc_n = max(1, int(n_mc_perms))
    signs_mc = torch.randint(0, 2, (mc_n, n), generator=gen).double() * 2.0 - 1.0
    perm_means = (signs_mc * d_t.unsqueeze(0)).mean(dim=1)
    perm_dirs = perm_means if higher_is_better else -perm_means
    p_two = float(((perm_means.abs() >= obs_abs - 1e-15).sum().item() + 1) / (mc_n + 1))
    p_one = float(((perm_dirs >= obs_dir - 1e-15).sum().item() + 1) / (mc_n + 1))
    return p_two, p_one


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_bootstrap: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute ``(1 - alpha)`` paired bootstrap percentile confidence interval on ``mean(diffs)``.

    Retained for compatibility. At ``n = 5`` the percentile bootstrap excludes zero in
    about 16% of null samples; use ``efe_picbreeder.stats.paired_t_interval`` for inference.
    """
    ds = [float(d) for d in diffs]
    n = len(ds)
    if n == 0:
        raise ValueError("diffs must be non-empty.")
    d_t = torch.tensor(ds, dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    idx = torch.randint(0, n, (int(n_bootstrap), n), generator=gen)
    boot_means = d_t[idx].mean(dim=1)
    lo = float(torch.quantile(boot_means, float(alpha) / 2.0).item())
    hi = float(torch.quantile(boot_means, 1.0 - float(alpha) / 2.0).item())
    return lo, hi


@torch.no_grad()
def compute_diversity_suite(
    embeddings: torch.Tensor,
    *,
    history_embeddings: Sequence[torch.Tensor] | torch.Tensor | None = None,
    lag: int = 10,
    cos_threshold_revisit: float = 0.95,
    cos_threshold_semantic: float = 0.80,
    vendi_q: float = 1.0,
    vendi_kernel: Literal["cosine", "rbf"] = "cosine",
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
) -> dict[str, float]:
    """One-call diversity & anti-loop telemetry bundle for Phase 2–4 tables."""
    sem = semantic_entropy_details(embeddings, cos_threshold=cos_threshold_semantic)
    out = {
        "cov_erank": effective_rank(embeddings),
        "rbf_gram_erank": rbf_gram_effective_rank(embeddings, lengthscales=lengthscales),
        "vendi_score": vendi_score(
            embeddings, q=vendi_q, kernel=vendi_kernel, lengthscales=lengthscales
        ),
        "koleo_entropy": koleo_entropy(embeddings),
        "semantic_entropy": float(sem["semantic_entropy"]),
        "semantic_clusters": float(sem["num_clusters"]),
    }
    if history_embeddings is not None:
        out["lag_revisit_rate"] = lag_revisit_rate(
            history_embeddings, lag=lag, cos_threshold=cos_threshold_revisit
        )
    return out


SIZE_DEPENDENT_METRICS: dict[str, str] = {
    "cov_erank": "Covariance eRank",
    "rbf_gram_erank": "RBF Gram eRank",
    "vendi_score": "Vendi (q=1)",
    "koleo_entropy": "KoLeo",
}


@torch.no_grad()
def diversity_at_size(
    embeddings: torch.Tensor,
    n_common: int,
    *,
    draws: int = 100,
    seed: int = 0,
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
) -> dict[str, dict[str, float]]:
    """Effective ranks, Vendi score and KoLeo of ``n_common`` rows drawn at random without replacement.

    Every metric gets the mean and the standard deviation over ``draws`` subsets (``value_at_n_common``,
    ``sd_over_draws``), the value over all rows (``value_as_stored``) and both sizes (``n``, ``n_common``). If
    ``n_common`` is the number of rows, there is one subset, which is the whole archive.
    """
    n = int(embeddings.shape[0])
    if not 2 <= int(n_common) <= n:
        raise ValueError(f"n_common must lie in [2, {n}], got {n_common}")

    def measure(z: torch.Tensor) -> dict[str, float]:
        return {
            "cov_erank": effective_rank(z),
            "rbf_gram_erank": rbf_gram_effective_rank(z, lengthscales=lengthscales),
            "vendi_score": vendi_score(z),
            "koleo_entropy": koleo_entropy(z),
        }

    stored = measure(embeddings)
    gen = torch.Generator().manual_seed(int(seed))
    subsets = [stored] if int(n_common) == n else [measure(embeddings[torch.randperm(n, generator=gen)[: int(n_common)]]) for _ in range(int(draws))]
    out: dict[str, dict[str, float]] = {}
    for name in SIZE_DEPENDENT_METRICS:
        s = summarize_seeds([x[name] for x in subsets])
        out[name] = {"value_at_n_common": s["mean"], "sd_over_draws": s["sd_ddof1"], "value_as_stored": stored[name], "n": n, "n_common": int(n_common)}
    return out


def compare_archives_at_equal_size(
    archives: dict[str, dict[int, torch.Tensor]],
    reference: str,
    *,
    draws: int = 100,
    lengthscales: Sequence[float] = (0.4, 0.8, 1.4),
) -> dict[str, Any] | None:
    """Every arm's archive of a seed reduced at random to the size of the smallest archive of that seed.

    ``archives[arm][seed]`` holds the vectors ``(N, d)`` of the archived texts. Seeds without vectors for every arm
    are left out; ``None`` is returned if the reference is missing, is the only arm, or no seed is left.
    ``reference_higher`` counts the seeds on which the reference arm has the higher value. The comparison is a
    description beside the registered measures, which are taken over the archives as they are.
    """
    if reference not in archives or len(archives) < 2:
        return None
    seeds = sorted(set.intersection(*({s for s, z in by_seed.items() if int(z.shape[0]) >= 2} for by_seed in archives.values())))
    if not seeds:
        return None
    n_common = {s: min(int(by_seed[s].shape[0]) for by_seed in archives.values()) for s in seeds}
    values = {
        arm: {s: diversity_at_size(by_seed[s], n_common[s], draws=draws, seed=s, lengthscales=lengthscales) for s in seeds}
        for arm, by_seed in archives.items()
    }
    arms: dict[str, Any] = {}
    for arm, by_seed in values.items():
        arms[arm] = {"n": summarize_seeds([int(archives[arm][s].shape[0]) for s in seeds])}
        for name in SIZE_DEPENDENT_METRICS:
            at_n = [by_seed[s][name]["value_at_n_common"] for s in seeds]
            ahead = sum(values[reference][s][name]["value_at_n_common"] > v for s, v in zip(seeds, at_n))
            arms[arm][name] = {**summarize_seeds(at_n), "per_seed": {str(s): v for s, v in zip(seeds, at_n)}}
            if arm != reference:
                arms[arm][name]["reference_higher"] = f"{ahead}/{len(seeds)}"
    return {"reference": reference, "draws": int(draws), "n_common": {str(s): n for s, n in n_common.items()}, "arms": arms}


def equal_size_markdown(comparison: dict[str, Any] | None, labels: dict[str, str]) -> list[str]:
    """Report lines for the result of ``compare_archives_at_equal_size``."""
    if comparison is None:
        return ["*Not computed: the vectors of the archived texts were not stored for every arm.*"]
    ref = labels.get(comparison["reference"], comparison["reference"])
    lines = [
        f"Descriptive, not a gate: the measures grow or shrink with the number of texts, so every archive of a seed is reduced to the size of the "
        f"smallest one (`{comparison['n_common']}`), as the mean over `{comparison['draws']}` random subsets. In brackets: seeds on which {ref} is higher.",
        "",
        "| Arm | Texts | " + " | ".join(SIZE_DEPENDENT_METRICS.values()) + " |",
        "| :--- | :---: |" + " :---: |" * len(SIZE_DEPENDENT_METRICS),
    ]
    for arm, row in comparison["arms"].items():
        cells = [f"`{row['n']['mean']:.1f} ± {row['n']['sd_ddof1']:.1f}`"]
        for name in SIZE_DEPENDENT_METRICS:
            wins = f" ({row[name]['reference_higher']})" if "reference_higher" in row[name] else ""
            cells.append(f"`{row[name]['mean']:.3f} ± {row[name]['sd_ddof1']:.3f}`{wins}")
        lines.append(f"| {labels.get(arm, arm)} | " + " | ".join(cells) + " |")
    return lines


__all__ = [
    "PairedSeedStats",
    "SIZE_DEPENDENT_METRICS",
    "compare_archives_at_equal_size",
    "compute_diversity_suite",
    "diversity_at_size",
    "effective_rank",
    "equal_size_markdown",
    "exact_sign_flip_pvalue",
    "koleo_entropy",
    "lag_revisit_rate",
    "multi_view_fp_rate",
    "multi_view_fp_report",
    "paired_bootstrap_ci",
    "paired_seed_stats",
    "rbf_gram_effective_rank",
    "semantic_entropy",
    "semantic_entropy_details",
    "summarize_seeds",
    "vendi_score",
]

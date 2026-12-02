"""Quantitative telemetry and diversity metrics for EFE-Picbreeder.

All embedding-space metrics operate on L2-normalized perceptual embeddings
``Z in R^{N x d}`` on the unit sphere ``S^{d-1}`` (typically frozen DINOv2-S/14,
``d = 384``):

1. **Mean Pairwise Cosine Distance**:
       D_cos(Z) = (1 / (N (N - 1))) * sum_{i != j} (1 - z_i^T z_j)
                = 1 - (||sum_i z_i||_2^2 - N) / (N (N - 1)).

2. **KoLeo Nearest-Neighbor Entropy** (Kozachenko-Leonenko):
       H_KoLeo(Z) = (1 / N) * sum_{i=1}^{N} log(min_{j != i} ||z_i - z_j||_2 + eps).
   Higher values indicate greater nearest-neighbor spacing (higher coverage/dispersion).

3. **Effective Rank** (Roy & Vetterli, 2007) of archive covariance ``Cov(Z)``:
       p_k = lambda_k / sum_j lambda_j,
       erank(Z) = exp(-sum_k p_k log(p_k + eps)) in [1, min(N - 1, d)].

4. **Limit-Cycle / Revisit Rate**:
   Fraction of generation-t selected winners whose maximum cosine similarity to
   historical archive winners from at least ``min_gen_gap`` (default 20) generations
   earlier exceeds ``cos_threshold`` (default 0.95).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F


@torch.no_grad()
def mean_pairwise_cosine_distance(embeddings: torch.Tensor) -> float:
    """Compute exact mean pairwise cosine distance in O(N d) time."""
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0
    z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
    sum_vec = z.sum(dim=0)
    sum_all_dots = float(sum_vec.dot(sum_vec).item())
    # sum_{i != j} z_i^T z_j = ||sum_i z_i||_2^2 - sum_i ||z_i||_2^2
    mean_cos_sim = (sum_all_dots - n) / (n * (n - 1))
    return float(max(0.0, 1.0 - mean_cos_sim))


@torch.no_grad()
def koleo_entropy(
    embeddings: torch.Tensor,
    eps: float = 1e-6,
    max_samples: int = 2048,
) -> float:
    """Compute KoLeo nearest-neighbor entropy ``(1/N) sum_i log(min_{j!=i} ||z_i - z_j||_2 + eps)``.

    Higher values mean better dispersion / coverage on ``S^{d-1}``.
    """
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0
    z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
    if n > max_samples:
        # Deterministic strided subsample preserving early-to-late coverage
        idx = torch.linspace(0, n - 1, steps=max_samples, device=z.device).long()
        z = z.index_select(0, idx)
        n = max_samples

    # Pairwise Euclidean distance via cosine similarity: ||z_i - z_j||^2 = 2 - 2 z_i^T z_j
    sim = z @ z.T
    dist_sq = (2.0 - 2.0 * sim).clamp(min=0.0)
    dist_sq.fill_diagonal_(float("inf"))
    min_dist = dist_sq.min(dim=1).values.sqrt()
    return float(torch.log(min_dist + eps).mean().item())


@torch.no_grad()
def effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective rank ``exp(H(lambda / sum lambda))`` of archive covariance."""
    n = int(embeddings.shape[0])
    if n < 2:
        return 1.0
    z = embeddings.float()
    z_centered = z - z.mean(dim=0, keepdim=True)
    # Singular values s_k of centered Z satisfy eigenvalues of Cov(Z) = s_k^2 / (N - 1)
    s = torch.linalg.svdvals(z_centered)
    eigvals = s.pow(2)
    total = float(eigvals.sum().item())
    if total <= eps:
        return 1.0
    p = eigvals / total
    p = p[p > eps]
    spectral_entropy = -float((p * torch.log(p)).sum().item())
    return float(math.exp(spectral_entropy))


@torch.no_grad()
def revisit_rate(
    current_embeddings: torch.Tensor,
    archive_embeddings: torch.Tensor | None,
    archive_gens: Sequence[int] | torch.Tensor | None,
    current_gen: int,
    min_gen_gap: int = 20,
    cos_threshold: float = 0.95,
) -> float:
    """Fraction of current winners with cosine similarity > ``cos_threshold`` to old archive entries."""
    if (
        archive_embeddings is None
        or archive_gens is None
        or int(current_embeddings.shape[0]) == 0
        or int(archive_embeddings.shape[0]) == 0
    ):
        return 0.0

    if isinstance(archive_gens, torch.Tensor):
        gens_t = archive_gens.to(device=archive_embeddings.device)
    else:
        gens_t = torch.tensor(list(archive_gens), device=archive_embeddings.device, dtype=torch.long)

    old_mask = gens_t <= (current_gen - min_gen_gap)
    if not bool(old_mask.any().item()):
        return 0.0

    old_z = F.normalize(archive_embeddings[old_mask].float(), p=2, dim=-1, eps=1e-12)
    cur_z = F.normalize(current_embeddings.to(device=old_z.device).float(), p=2, dim=-1, eps=1e-12)

    max_sim = (cur_z @ old_z.T).max(dim=1).values
    return float((max_sim > cos_threshold).float().mean().item())


@torch.no_grad()
def effective_parent_count(probs: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective parent count ``N_eff = exp(-sum_i p_i log p_i)``."""
    p = probs.float().clamp(min=0.0)
    total = p.sum()
    if float(total.item()) <= eps:
        return 0.0
    p = p / total
    mask = p > eps
    entropy = -float((p[mask] * torch.log(p[mask])).sum().item())
    return float(math.exp(entropy))


def compute_cppn_complexity(genomes: Sequence[Any], num_activations: int = 7) -> dict[str, Any]:
    """Compute population-level CPPN structural complexity statistics.

    Works with any Genome object exposing ``nodes`` (dict or list of NodeGene with
    ``activation_id``) and ``connections`` (dict or list of ConnGene with ``enabled``),
    plus optional ``topological_depth()`` method.
    """
    if not genomes:
        return {
            "mean_nodes": 0.0,
            "max_nodes": 0,
            "mean_conns": 0.0,
            "max_conns": 0,
            "mean_depth": 0.0,
            "max_depth": 0,
            "activation_hist": {i: 0 for i in range(num_activations)},
        }

    node_counts: list[int] = []
    conn_counts: list[int] = []
    depths: list[int] = []
    act_hist: dict[int, int] = {i: 0 for i in range(num_activations)}

    for g in genomes:
        nodes = g.nodes.values() if isinstance(g.nodes, dict) else g.nodes
        nodes_list = list(nodes)
        node_counts.append(len(nodes_list))
        for n in nodes_list:
            aid = int(getattr(n, "activation_id", -1))
            if aid in act_hist:
                act_hist[aid] += 1

        raw_conns = getattr(g, "connections", getattr(g, "conns", ()))
        conns = raw_conns.values() if isinstance(raw_conns, dict) else raw_conns
        enabled_conns = [c for c in conns if getattr(c, "enabled", True)]
        conn_counts.append(len(enabled_conns))

        if hasattr(g, "topological_depth") and callable(g.topological_depth):
            depths.append(int(g.topological_depth()))
        elif hasattr(g, "topological_depths") and callable(g.topological_depths):
            dmap = g.topological_depths()
            depths.append(max(dmap.values()) if dmap else 0)
        elif hasattr(g, "compute_depths") and callable(g.compute_depths):
            dmap = g.compute_depths()
            depths.append(max(dmap.values()) if dmap else 0)
        else:
            depths.append(0)

    n_pop = len(genomes)
    return {
        "mean_nodes": sum(node_counts) / n_pop,
        "max_nodes": max(node_counts),
        "mean_conns": sum(conn_counts) / n_pop,
        "max_conns": max(conn_counts),
        "mean_depth": sum(depths) / n_pop,
        "max_depth": max(depths),
        "activation_hist": act_hist,
    }

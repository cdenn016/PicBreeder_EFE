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
import numbers
import threading
from typing import Any, Sequence

import torch
import torch.nn.functional as F

_EIGVALSH_THREAD_LOCK = threading.Lock()


@torch.no_grad()
def _cpu_eigvalsh_fast(sym_matrix: torch.Tensor) -> torch.Tensor:
    """Compute eigenvalues of a small symmetric CPU matrix without OpenMP contention.

    On multi-core CPUs (notably Windows/MKL), multi-threaded ``dsyevd`` on small
    ``<= 1024 x 1024`` matrices suffers severe OpenMP barrier contention (~7x slower
    than single-threaded). Temporarily running with 1 thread under a lock avoids
    contention while preserving exact ``float64`` accuracy.
    """
    if sym_matrix.device.type == "cpu" and sym_matrix.shape[0] <= 1024:
        with _EIGVALSH_THREAD_LOCK:
            prev_threads = torch.get_num_threads()
            if prev_threads > 1:
                torch.set_num_threads(1)
                try:
                    return torch.linalg.eigvalsh(sym_matrix)
                finally:
                    torch.set_num_threads(prev_threads)
    return torch.linalg.eigvalsh(sym_matrix)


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


def _koleo_from_unit(z: torch.Tensor, eps: float) -> float:
    r"""Mean $\log(\min_{j \ne i} \lVert z_i - z_j \rVert_2 + \epsilon)$ over unit rows of ``z``, in float64.

    Uses $\lVert z_i - z_j \rVert^2 = 2 - 2 z_i^\top z_j$ with a float64 Gram matrix (one matrix
    multiply, fast enough to run every generation). In float32 this cancellation turns exact duplicates
    into distances of about $3.5 \times 10^{-4}$; in float64 the rounding floor of $d^2$ is a few ulp of 2,
    so squared distances below $64\,\epsilon_{\text{f64}} \approx 1.4 \times 10^{-14}$
    (distances below about $1.2 \times 10^{-7}$, far under ``eps``) are set to 0 as duplicates.
    """
    # Renormalize in float64: rows normalized in float32 have norms off by ~1e-7, which alone would
    # put an exact duplicate ~1.7e-4 away from its copy.
    z = F.normalize(z.to(torch.float64), p=2, dim=-1, eps=1e-12)
    d_sq = (2.0 - 2.0 * (z @ z.T)).clamp(min=0.0)  # (n, n)
    d_sq = torch.where(d_sq <= 64.0 * torch.finfo(torch.float64).eps, torch.zeros_like(d_sq), d_sq)
    d_sq.fill_diagonal_(float("inf"))
    min_dist = d_sq.min(dim=1).values.sqrt()
    return float(torch.log(min_dist + eps).mean().item())


@torch.no_grad()
def koleo_entropy(
    embeddings: torch.Tensor,
    eps: float = 1e-6,
    max_samples: int = 2048,
) -> float:
    """Compute KoLeo nearest-neighbor entropy ``(1/N) sum_i log(min_{j!=i} ||z_i - z_j||_2 + eps)``.

    Higher values mean better dispersion / coverage on ``S^{d-1}``. More than ``max_samples`` rows are
    cut to that many evenly spaced ones, which separates some exact copies from their originals: with
    copies in the archive the value lies above that of all rows (``max_samples=N``).
    """
    n = int(embeddings.shape[0])
    if n < 2:
        return 0.0
    if n > max_samples:
        # Deterministic strided subsample preserving early-to-late coverage
        idx = torch.linspace(0, n - 1, steps=max_samples, device=embeddings.device).long()
        sub = embeddings.index_select(0, idx)
    else:
        sub = embeddings
    z = F.normalize(sub.double(), p=2, dim=-1, eps=1e-12)
    return _koleo_from_unit(z, eps)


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
    max_gen_gap: int | None = None,
) -> float:
    """Fraction of current winners with cosine similarity > ``cos_threshold`` to old archive entries.

    An entry is old if it is at least ``min_gen_gap`` generations older and, with ``max_gen_gap``, at
    most that many. Without the upper limit the rate grows with the archive.
    """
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
    if max_gen_gap is not None:
        old_mask = old_mask & (gens_t >= current_gen - max_gen_gap)
    if not bool(old_mask.any().item()):
        return 0.0

    old_z = F.normalize(archive_embeddings[old_mask].float(), p=2, dim=-1, eps=1e-12)
    cur_z = F.normalize(current_embeddings.to(device=old_z.device).float(), p=2, dim=-1, eps=1e-12)

    max_sim = (cur_z @ old_z.T).max(dim=1).values
    return float((max_sim > cos_threshold).float().mean().item())


@torch.no_grad()
def late_revisit_rate_single_space(
    embeddings: torch.Tensor,
    gens: Sequence[int] | torch.Tensor,
    *,
    start_gen: int = 20,
    min_gen_gap: int = 20,
    cos_threshold: float = 0.95,
    max_gen_gap: int | None = None,
) -> float:
    """Mean per-generation revisit rate of a winner archive measured in ONE embedding space.

    For every generation ``g >= start_gen`` that has winners, this is the fraction of that
    generation's winners whose cosine similarity to some winner from generation ``<= g - min_gen_gap``
    exceeds ``cos_threshold`` (see :func:`revisit_rate`); the result is the mean over those generations.
    Regimes whose observers use different encoders must be compared with this function on embeddings
    from a common encoder, not with each runner's native revisit rate.

    Args:
        embeddings: ``(N, d)`` winner embeddings from the common encoder, in archive order.
        gens: length-``N`` generation index of each winner.
        max_gen_gap: Compare a winner only with those at most this many generations older, so that runs of
            different length can be compared; ``None`` compares with all older ones.
    """
    gens_t = gens if isinstance(gens, torch.Tensor) else torch.tensor(list(gens), dtype=torch.long)
    gens_t = gens_t.to(dtype=torch.long, device=embeddings.device)
    if int(embeddings.shape[0]) != int(gens_t.shape[0]):
        raise ValueError(f"embeddings and gens disagree: {int(embeddings.shape[0])} vs {int(gens_t.shape[0])}")
    if int(gens_t.numel()) == 0:
        return 0.0
    rates: list[float] = []
    for g in sorted({int(v) for v in gens_t.tolist() if int(v) >= int(start_gen)}):
        cur = embeddings[gens_t == g]  # (M_g, d)
        rates.append(
            revisit_rate(cur, embeddings, gens_t, current_gen=g, min_gen_gap=min_gen_gap, cos_threshold=cos_threshold, max_gen_gap=max_gen_gap)
        )
    return float(sum(rates) / len(rates)) if rates else 0.0


@torch.no_grad()
def repeated_rows(embeddings: torch.Tensor) -> torch.Tensor:
    """Mask of the rows that equal an earlier row in every entry, shape ``(N,)``."""
    n = int(embeddings.shape[0])
    order = torch.arange(n)
    if n == 0:
        return torch.zeros(0, dtype=torch.bool)
    _, group = torch.unique(embeddings, dim=0, return_inverse=True)
    first = torch.full((int(group.max().item()) + 1,), n).scatter_reduce(0, group.cpu(), order, "amin")
    return first[group.cpu()] != order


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


class IncrementalArchiveStats:
    """Pre-allocated doubling CPU archive buffer with running float64 sufficient statistics.

    Eliminates O(G^2) per-generation ``torch.cat`` copies and full ``(N, d)`` SVD calls:
      - Maintains a contiguous float32 CPU buffer that doubles in capacity on overflow
        and exposes a zero-copy view ``archive_tensor() -> self._buf[:self._n]``.
      - Maintains exact ``float64`` running centered scatter ``M2 = Z_c^T Z_c`` via
        Chan's parallel batch covariance update (zero catastrophic cancellation,
        ``O(M d^2)`` per generation) alongside ``sum_vec`` (``S1``) and ``sum_outer``
        (``S2 = Z^T Z``).
      - Computes ``effective_rank()`` via symmetric ``eigvalsh`` matching
        ``effective_rank(Z)`` to ``< 1e-4`` independent of archive size ``N``.
      - Computes ``mean_pairwise_cosine_distance()`` in ``O(d)`` time and
        ``koleo_entropy()`` / ``revisit_rate()`` directly on pre-normalized slices
        without copying the full archive.
    """

    def __init__(self, dim: int, initial_capacity: int = 256, incremental_koleo: bool = False) -> None:
        if int(dim) < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim: int = int(dim)
        cap = max(1, int(initial_capacity))

        self._buf: torch.Tensor = torch.empty((cap, self.dim), dtype=torch.float32)
        self._norm_buf: torch.Tensor = torch.empty((cap, self.dim), dtype=torch.float32)
        self._gens_buf: torch.Tensor = torch.empty((cap,), dtype=torch.int64)
        self._n: int = 0
        self.incremental_koleo = bool(incremental_koleo)
        self._min_sq: torch.Tensor = torch.empty(0, dtype=torch.float64)  # nearest squared distance per row
        self._has_gens: bool = False
        self._gens_monotonic: bool = True

        # Exact float64 sufficient statistics
        self._mean: torch.Tensor = torch.zeros(self.dim, dtype=torch.float64)
        self._m2: torch.Tensor = torch.zeros((self.dim, self.dim), dtype=torch.float64)
        self._sum_vec: torch.Tensor = torch.zeros(self.dim, dtype=torch.float64)
        self._sum_norm_vec: torch.Tensor = torch.zeros(self.dim, dtype=torch.float64)

    @property
    def n(self) -> int:
        return self._n

    def __len__(self) -> int:
        return self._n

    @property
    def capacity(self) -> int:
        return int(self._buf.shape[0])

    @property
    def sum_vec(self) -> torch.Tensor:
        """Running float64 sum ``S1 = sum_i z_i`` of shape ``(dim,)``."""
        return self._sum_vec

    @property
    def sum_outer(self) -> torch.Tensor:
        """Exact float64 uncentered Gram ``S2 = Z^T Z`` of shape ``(dim, dim)``."""
        if self._n == 0:
            return torch.zeros((self.dim, self.dim), dtype=torch.float64)
        return self._m2 + float(self._n) * torch.outer(self._mean, self._mean)

    def _ensure_capacity(self, required: int) -> None:
        cap = int(self._buf.shape[0])
        if required <= cap:
            return
        new_cap = cap
        while new_cap < required:
            new_cap *= 2
        new_buf = torch.empty((new_cap, self.dim), dtype=torch.float32)
        new_norm = torch.empty((new_cap, self.dim), dtype=torch.float32)
        new_gens = torch.empty((new_cap,), dtype=torch.int64)
        if self._n > 0:
            new_buf[: self._n].copy_(self._buf[: self._n])
            new_norm[: self._n].copy_(self._norm_buf[: self._n])
            new_gens[: self._n].copy_(self._gens_buf[: self._n])
        self._buf = new_buf
        self._norm_buf = new_norm
        self._gens_buf = new_gens

    @torch.no_grad()
    def append(
        self,
        embeddings: torch.Tensor,
        gen: int | Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Append a batch of ``(M, dim)`` (or single ``(dim,)``) embeddings."""
        x = embeddings.detach().to(device="cpu", dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if x.ndim != 2 or int(x.shape[1]) != self.dim:
            raise ValueError(
                f"Expected embeddings of shape (M, {self.dim}), got {tuple(x.shape)}."
            )
        m = int(x.shape[0])
        if m == 0:
            return

        self._ensure_capacity(self._n + m)
        start = self._n
        end = start + m

        self._buf[start:end].copy_(x)
        x_norm = F.normalize(x, p=2, dim=-1, eps=1e-12)
        self._norm_buf[start:end].copy_(x_norm)

        if gen is not None:
            if not self._has_gens and start > 0:
                self._gens_buf[:start].fill_(0)
                self._gens_monotonic = False
            self._has_gens = True
            if isinstance(gen, numbers.Integral) and not isinstance(gen, bool):
                g_int = int(gen)
                self._gens_buf[start:end].fill_(g_int)
                if start > 0 and g_int < int(self._gens_buf[start - 1].item()):
                    self._gens_monotonic = False
            else:
                g_t = (
                    gen.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
                    if isinstance(gen, torch.Tensor)
                    else torch.tensor(list(gen), dtype=torch.int64)
                )
                if int(g_t.numel()) != m:
                    raise ValueError(f"Expected {m} generation indices, got {int(g_t.numel())}.")
                self._gens_buf[start:end].copy_(g_t)
                if start > 0 and int(g_t[0].item()) < int(self._gens_buf[start - 1].item()):
                    self._gens_monotonic = False
                if m > 1 and not bool((g_t[1:] >= g_t[:-1]).all().item()):
                    self._gens_monotonic = False
        elif self._has_gens:
            # B9: Never leave _gens_buf slots uninitialized when gen=None follows tracked gens.
            self._gens_buf[start:end].fill_(0)
            self._gens_monotonic = False

        # Chan's parallel batch covariance update in float64 (zero cancellation drift)
        x64 = x.double()
        batch_sum = x64.sum(dim=0)
        batch_mean = batch_sum / float(m)
        xc = x64 - batch_mean
        m2_b = xc.T @ xc

        if self._n == 0:
            self._mean = batch_mean
            self._m2 = m2_b
        else:
            n_a = float(self._n)
            n_b = float(m)
            n_new = n_a + n_b
            delta = batch_mean - self._mean
            self._mean = self._mean + delta * (n_b / n_new)
            self._m2 = self._m2 + m2_b + torch.outer(delta, delta) * (n_a * n_b / n_new)

        self._sum_vec = self._sum_vec + batch_sum
        self._sum_norm_vec = self._sum_norm_vec + x_norm.double().sum(dim=0)
        self._n = end

    def archive_tensor(self) -> torch.Tensor:
        """Return a zero-copy ``(n, dim)`` float32 CPU view of archived embeddings."""
        return self._buf[: self._n]

    def normalized_tensor(self) -> torch.Tensor:
        """Return a zero-copy ``(n, dim)`` float32 CPU view of L2-normalized embeddings."""
        return self._norm_buf[: self._n]

    def gens_tensor(self) -> torch.Tensor:
        """Return a zero-copy ``(n,)`` int64 CPU view of archived generation indices."""
        return self._gens_buf[: self._n]

    def gens_list(self) -> list[int]:
        """Return archived generation indices as a Python list."""
        if not self._has_gens or self._n == 0:
            return []
        return self._gens_buf[: self._n].tolist()

    def reset(self) -> None:
        """Clear all archived entries and reset sufficient statistics (retaining capacity)."""
        self._n = 0
        self._min_sq = torch.empty(0, dtype=torch.float64)
        self._has_gens = False
        self._gens_monotonic = True
        self._mean.zero_()
        self._m2.zero_()
        self._sum_vec.zero_()
        self._sum_norm_vec.zero_()

    @torch.no_grad()
    def load_from_tensor(
        self,
        embeddings: torch.Tensor,
        gens: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Reset and bulk-load archived embeddings (e.g. when resuming from checkpoint)."""
        self.reset()
        if embeddings is not None and int(embeddings.shape[0]) > 0:
            self.append(embeddings, gen=gens)

    @torch.no_grad()
    def effective_rank(self, eps: float = 1e-12) -> float:
        """Compute exact archive covariance effective rank in O(min(N, d)^3) time."""
        if self._n < 2:
            return 1.0
        if self._n < self.dim:
            zc = self._buf[: self._n].double() - self._mean
            gram = zc @ zc.T
        else:
            gram = 0.5 * (self._m2 + self._m2.T)
        eigvals = _cpu_eigvalsh_fast(gram).clamp(min=0.0)
        total = float(eigvals.sum().item())
        if total <= eps:
            return 1.0
        p = eigvals / total
        p = p[p > eps]
        spectral_entropy = -float((p * torch.log(p)).sum().item())
        return float(math.exp(spectral_entropy))

    @torch.no_grad()
    def mean_pairwise_cosine_distance(self) -> float:
        """Compute exact mean pairwise cosine distance in O(d) time."""
        if self._n < 2:
            return 0.0
        sum_all_dots = float(self._sum_norm_vec.dot(self._sum_norm_vec).item())
        mean_cos_sim = (sum_all_dots - self._n) / (self._n * (self._n - 1))
        return float(max(0.0, 1.0 - mean_cos_sim))

    @torch.no_grad()
    def koleo_entropy(self, eps: float = 1e-6, max_samples: int = 2048) -> float:
        """Compute KoLeo nearest-neighbor entropy without copying the full buffer."""
        if self._n < 2:
            return 0.0
        if self._n > max_samples:
            idx = torch.linspace(0, self._n - 1, steps=max_samples).long()
            z = self._norm_buf.index_select(0, idx)
        else:
            z = self._norm_buf[: self._n]
        if self.incremental_koleo and self._n <= max_samples:
            return float(torch.log(self._nearest_sq().sqrt() + eps).mean().item())
        return _koleo_from_unit(z.double(), eps)

    def _nearest_sq(self) -> torch.Tensor:
        r"""$\min_{j \ne i} \lVert z_i - z_j \rVert^2$ of every row, computing only the distances to rows added since."""
        done = int(self._min_sq.numel())
        if done < self._n:
            z = F.normalize(self._norm_buf[: self._n].double(), p=2, dim=-1, eps=1e-12)
            d_sq = (2.0 - 2.0 * (z[done:] @ z.T)).clamp(min=0.0)  # (new, n)
            d_sq = torch.where(d_sq <= 64.0 * torch.finfo(torch.float64).eps, torch.zeros_like(d_sq), d_sq)
            d_sq[torch.arange(self._n - done), torch.arange(done, self._n)] = float("inf")
            old = torch.minimum(self._min_sq, d_sq[:, :done].min(dim=0).values) if done else self._min_sq
            self._min_sq = torch.cat([old, d_sq.min(dim=1).values])
        return self._min_sq

    @torch.no_grad()
    def revisit_rate(
        self,
        current_embeddings: torch.Tensor,
        current_gen: int,
        min_gen_gap: int = 20,
        cos_threshold: float = 0.95,
    ) -> float:
        """Compute revisit rate against archived entries with ``gen <= current_gen - min_gen_gap``."""
        if self._n == 0 or not self._has_gens or int(current_embeddings.shape[0]) == 0:
            return 0.0
        cutoff_gen = int(current_gen) - int(min_gen_gap)
        gens_view = self._gens_buf[: self._n]
        if self._gens_monotonic:
            cutoff = int(torch.searchsorted(gens_view, cutoff_gen, right=True).item())
            if cutoff <= 0:
                return 0.0
            old_z = self._norm_buf[:cutoff]
        else:
            old_mask = gens_view <= cutoff_gen
            if not bool(old_mask.any().item()):
                return 0.0
            old_z = self._norm_buf[: self._n][old_mask]
        cur_z = F.normalize(
            current_embeddings.detach().to(device="cpu", dtype=torch.float32),
            p=2,
            dim=-1,
            eps=1e-12,
        )
        max_sim = (cur_z @ old_z.T).max(dim=1).values
        return float((max_sim > cos_threshold).float().mean().item())

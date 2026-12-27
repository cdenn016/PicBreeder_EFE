"""Weight-space disentanglement diagnostics for EFE-Picbreeder (Phase 6).

Tests Kenneth Stanley's Picbreeder hypothesis under automated EFE/BALD evolution:
whether sweeping a *single* connection weight ``w_e -> w_e + delta`` smoothly
articulates a coherent, low-jitter, factorized semantic axis in frozen DINOv2
embedding space—compared to an SGD-reconstructed twin with the exact same DAG
topology and activations fitted to the exact same image via pixel MSE.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.cppn.activations import NUM_ACTIVATIONS, get_activation_fns
from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.twin_parity import compute_image_r2
from efe_picbreeder.encoder.base import BaseEncoder


def get_sorted_enabled_connections(genome: Genome) -> list[ConnGene]:
    """Return enabled connections deterministically sorted by ``innovation_id``."""
    return sorted(genome.enabled_connections(), key=lambda c: c.innovation_id)


def create_matched_random_genome(
    template_genome: Genome,
    seed: int = 42,
    weight_std: float = 1.0,
    bias_std: float = 0.5,
    new_genome_id: int | None = None,
) -> Genome:
    """Create a freshly randomized CPPN with the exact same DAG topology and activations."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    clone = template_genome.clone(
        new_genome_id=template_genome.genome_id if new_genome_id is None else new_genome_id,
        parent_ids=(),
    )
    for nid in sorted(clone.nodes.keys()):
        node = clone.nodes[nid]
        if node.kind != NodeKind.INPUT:
            node.bias = float(torch.randn((), generator=gen).item() * bias_std)
    for innov_id in sorted(clone.connections.keys()):
        conn = clone.connections[innov_id]
        if conn.enabled:
            conn.weight = float(torch.randn((), generator=gen).item() * weight_std)
    return clone


@torch.no_grad()
def sweep_single_weight(
    genome: Genome,
    conn_idx: int,
    deltas: Sequence[float] | torch.Tensor,
    renderer: CPPNRenderer,
    render_size: int | None = None,
) -> torch.Tensor:
    """Sweep one enabled connection weight ``w_e -> w_e + delta`` in one batched render.

    Args:
        genome: Source CPPN genome (not mutated).
        conn_idx: Index into ``get_sorted_enabled_connections(genome)``.
        deltas: 1D sequence/tensor of weight offsets (e.g. 21 steps in ``[-2.0, +2.0]``).
        renderer: ``CPPNRenderer`` instance.
        render_size: Optional spatial render resolution (defaults to ``renderer.cfg.render_size``).

    Returns:
        Rendered sweep frames of shape ``(len(deltas), 3, H, W)`` in ``[0, 1]``.
    """
    enabled = get_sorted_enabled_connections(genome)
    num_enabled = len(enabled)
    if conn_idx < 0 or conn_idx >= num_enabled:
        raise IndexError(
            f"conn_idx={conn_idx} out of range for genome with {num_enabled} enabled connections."
        )

    if isinstance(deltas, torch.Tensor):
        delta_t = deltas.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    else:
        delta_t = torch.tensor([float(d) for d in deltas], dtype=torch.float32)
    num_steps = int(delta_t.numel())
    if num_steps == 0:
        raise ValueError("deltas must be non-empty.")

    base_weights = torch.tensor([float(c.weight) for c in enabled], dtype=torch.float32)
    weights_batch = base_weights.unsqueeze(0).repeat(num_steps, 1)  # (S, E)
    weights_batch[:, conn_idx] = base_weights[conn_idx] + delta_t

    return renderer.render_weight_batch(genome, weights_batch, render_size=render_size)


@dataclass
class WeightSweepMetrics:
    """Per-connection quantitative disentanglement metrics along a 1D weight sweep."""

    conn_idx: int
    innovation_id: int
    in_id: int
    out_id: int
    base_weight: float
    semantic_range: float
    path_length: float
    path_straightness: float
    mid_sweep_jitter: float
    pixel_range: float
    tangent_vec: torch.Tensor = field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "conn_idx": self.conn_idx,
            "innovation_id": self.innovation_id,
            "in_id": self.in_id,
            "out_id": self.out_id,
            "base_weight": self.base_weight,
            "semantic_range": self.semantic_range,
            "path_length": self.path_length,
            "path_straightness": self.path_straightness,
            "mid_sweep_jitter": self.mid_sweep_jitter,
            "pixel_range": self.pixel_range,
        }


@dataclass
class GenomeWeightSpaceReport:
    """Genome-level weight-space disentanglement report across top-k active weights."""

    num_enabled_conns: int
    num_active_conns: int
    top_k: int
    mean_semantic_range: float
    mean_path_straightness: float
    mean_mid_sweep_jitter: float
    base_jitter: float
    axis_effective_rank: float
    num_valid_axes: int
    axis_effective_rank_norm: float
    mean_off_diag_cosine: float
    cosine_matrix: list[list[float]]
    per_weight: list[WeightSweepMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_enabled_conns": self.num_enabled_conns,
            "num_active_conns": self.num_active_conns,
            "top_k": self.top_k,
            "mean_semantic_range": self.mean_semantic_range,
            "mean_path_straightness": self.mean_path_straightness,
            "mean_mid_sweep_jitter": self.mean_mid_sweep_jitter,
            "base_jitter": self.base_jitter,
            "axis_effective_rank": self.axis_effective_rank,
            "num_valid_axes": self.num_valid_axes,
            "axis_effective_rank_norm": self.axis_effective_rank_norm,
            "mean_off_diag_cosine": self.mean_off_diag_cosine,
            "cosine_matrix": self.cosine_matrix,
            "per_weight": [w.to_dict() for w in self.per_weight],
        }


@torch.no_grad()
def compute_sweep_metrics(
    embeddings: torch.Tensor,
    jitter_var: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute Semantic Range, Path Straightness, Mid-Sweep Jitter, and unit tangent vector.

    Args:
        embeddings: ``(S, d)`` sweep embeddings from ``delta = -Delta`` to ``+Delta``.
        jitter_var: Optional ``(S,)`` spatial-jitter aleatoric variance along the sweep.
        eps: Numerical stability epsilon.

    Returns:
        Dict with keys ``semantic_range``, ``path_length``, ``path_straightness``,
        ``mid_sweep_jitter``, and ``tangent_vec`` (shape ``(d,)``).
    """
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError(f"Expected embeddings of shape (S >= 2, d), got {tuple(embeddings.shape)}.")

    z = embeddings.detach().float().cpu()
    chord = z[-1] - z[0]
    semantic_range = float(torch.linalg.norm(chord, ord=2).item())

    step_diffs = z[1:] - z[:-1]
    step_norms = torch.linalg.norm(step_diffs, ord=2, dim=-1)
    path_length = float(step_norms.sum().item())

    if path_length > eps:
        path_straightness = float(min(1.0, max(0.0, semantic_range / path_length)))
    else:
        path_straightness = 0.0

    if semantic_range > eps:
        tangent_vec = chord / semantic_range
    else:
        tangent_vec = torch.zeros_like(chord)

    mid_sweep_jitter = float(jitter_var.detach().float().mean().item()) if jitter_var is not None else 0.0

    return {
        "semantic_range": semantic_range,
        "path_length": path_length,
        "path_straightness": path_straightness,
        "mid_sweep_jitter": mid_sweep_jitter,
        "tangent_vec": tangent_vec,
    }


@torch.no_grad()
def compute_axis_disentanglement(
    tangent_vecs: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute effective rank and mean off-diagonal ``|cos(v_i, v_j)|`` of unit tangent axes.

    Uses the uncentered Gram matrix ``G = V V^T`` of unit tangent vectors ``V in R^{K x d}``
    so mutually orthogonal axes achieve ``axis_effective_rank == K`` and collinear axes
    achieve ``axis_effective_rank == 1.0``.

    Args:
        tangent_vecs: ``(K, d)`` tensor of semantic tangent vectors.
        eps: Numerical stability epsilon.

    Returns:
        Dict with ``axis_effective_rank``, ``num_valid_axes`` (tangents longer than ``eps``, the number that the
        normalized rank is divided by), ``axis_effective_rank_norm``,
        ``mean_off_diag_cosine``, and ``cosine_matrix``. The mean cosine and the normalized rank
        describe pairs of axes and are NaN when fewer than two tangents are longer than ``eps``.
    """
    if tangent_vecs.ndim != 2:
        raise ValueError(f"Expected 2D tensor (K, d), got {tuple(tangent_vecs.shape)}.")

    v = tangent_vecs.detach().float().cpu()
    norms = torch.linalg.norm(v, ord=2, dim=-1)
    valid_mask = norms > eps
    v_valid = v[valid_mask]
    k = int(v_valid.shape[0])

    if k == 0:
        return {
            "axis_effective_rank": 0.0,
            "num_valid_axes": 0,
            "axis_effective_rank_norm": math.nan,
            "mean_off_diag_cosine": math.nan,
            "cosine_matrix": [],
        }

    v_unit = v_valid / norms[valid_mask].unsqueeze(-1)
    cos_abs = (v_unit @ v_unit.T).abs().clamp(0.0, 1.0)

    if k == 1:
        return {
            "axis_effective_rank": 1.0,
            "num_valid_axes": 1,
            "axis_effective_rank_norm": math.nan,
            "mean_off_diag_cosine": math.nan,
            "cosine_matrix": [[1.0]],
        }

    # Uncentered SVD: squared singular values equal eigenvalues of Gram matrix V V^T
    s = torch.linalg.svdvals(v_unit)
    eigvals = s.pow(2)
    total = float(eigvals.sum().item())
    if total <= eps:
        erank = 1.0
    else:
        p = eigvals / total
        p = p[p > eps]
        entropy = -float((p * torch.log(p)).sum().item())
        erank = float(math.exp(entropy))

    off_diag_sum = float(cos_abs.sum().item() - torch.diag(cos_abs).sum().item())
    mean_off_diag = off_diag_sum / float(k * (k - 1))

    return {
        "axis_effective_rank": erank,
        "num_valid_axes": k,
        "axis_effective_rank_norm": erank / float(k),
        "mean_off_diag_cosine": float(mean_off_diag),
        "cosine_matrix": [[float(x) for x in row] for row in cos_abs.tolist()],
    }


@torch.no_grad()
def analyze_genome_weight_space(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    deltas: Sequence[float] | torch.Tensor | None = None,
    top_k: int = 8,
    render_size: int | None = None,
    jitter_views: int = 2,
    jitter_max_shift_px: float = 1.0,
    active_eps: float = 1e-4,
    screen_batch_size: int = 64,
) -> GenomeWeightSpaceReport:
    """Run full Phase 6 weight-space disentanglement analysis on a single CPPN genome.

    1. Screens all enabled connections via endpoints ``(w_e - Delta, w_e + Delta)`` in DINOv2 space
       to rank every connection by exact Semantic Range ``||z(+Delta) - z(-Delta)||_2``.
    2. Performs full ``len(deltas)``-step sweeps with spatial-jitter aleatoric variance on the
       top-``k`` active connections.
    3. Computes Path Straightness, Mid-Sweep Structural Stability (jitter), Axis Effective Rank,
       and Mean Off-Diagonal Cosine Overlap.
    """
    if deltas is None:
        delta_t = torch.linspace(-2.0, 2.0, steps=21, dtype=torch.float32)
    elif isinstance(deltas, torch.Tensor):
        delta_t = deltas.detach().float().cpu()
    else:
        delta_t = torch.tensor(list(deltas), dtype=torch.float32)

    if delta_t.ndim != 1 or delta_t.shape[0] < 2:
        raise ValueError("deltas must be a 1D sequence of at least 2 offsets.")

    enabled = get_sorted_enabled_connections(genome)
    num_enabled = len(enabled)
    if num_enabled == 0:
        raise ValueError(f"Genome {genome.genome_id} has no enabled connections.")

    base_weights = torch.tensor([float(c.weight) for c in enabled], dtype=torch.float32)

    # Base image + jitter (reused across all sweeps for any delta == 0.0 slot)
    base_img = renderer.render_weight_batch(genome, base_weights.unsqueeze(0), render_size=render_size)
    base_enc = encoder.encode_with_jitter(
        base_img,
        num_views=jitter_views,
        max_shift_px=jitter_max_shift_px,
    )
    base_emb_cpu = base_enc.embeddings.detach().float().cpu()[0]
    base_jit_cpu = (
        base_enc.jitter_var.detach().float().cpu()[0]
        if base_enc.jitter_var is not None
        else None
    )
    base_jitter = float(base_jit_cpu.item()) if base_jit_cpu is not None else 0.0
    base_img_cpu = base_img[0].detach().cpu()

    # 1. Endpoint screen over all enabled connections (0 genome clones, 1 topo sort per chunk)
    d_low = float(delta_t[0].item())
    d_high = float(delta_t[-1].item())
    endpoint_weights = base_weights.unsqueeze(0).repeat(2 * num_enabled, 1)
    conn_ar = torch.arange(num_enabled, dtype=torch.long)
    endpoint_weights[2 * conn_ar, conn_ar] = base_weights + d_low
    endpoint_weights[2 * conn_ar + 1, conn_ar] = base_weights + d_high

    endpoint_embs: list[torch.Tensor] = []
    for start in range(0, 2 * num_enabled, screen_batch_size):
        w_chunk = endpoint_weights[start : start + screen_batch_size]
        imgs = renderer.render_weight_batch(genome, w_chunk, render_size=render_size)
        z = encoder.encode(imgs).detach().float().cpu()
        endpoint_embs.append(z)
    z_end = torch.cat(endpoint_embs, dim=0).view(num_enabled, 2, -1)
    screen_ranges = torch.linalg.norm(z_end[:, 1, :] - z_end[:, 0, :], ord=2, dim=-1)

    ranked_indices = torch.argsort(screen_ranges, descending=True).tolist()
    active_indices = [idx for idx in ranked_indices if float(screen_ranges[idx].item()) > active_eps]
    num_active = len(active_indices)
    selected_indices = active_indices[:top_k] if active_indices else ranked_indices[: min(top_k, num_enabled)]

    # 2. Full sweep + spatial jitter on top-k active connections (reuse base_enc for delta == 0.0)
    num_steps = int(delta_t.shape[0])
    zero_mask = delta_t == 0.0
    has_zero = bool(zero_mask.any().item())
    zero_idx = zero_mask.nonzero(as_tuple=True)[0]
    nonzero_idx = (~zero_mask).nonzero(as_tuple=True)[0]
    nz_deltas = delta_t[nonzero_idx]
    num_nonzero = int(nonzero_idx.numel())
    idx_to_nz_pos = {int(orig_i): pos for pos, orig_i in enumerate(nonzero_idx.tolist())}

    num_sel = len(selected_indices)
    first_frames: list[torch.Tensor] = [base_img_cpu] * num_sel
    last_frames: list[torch.Tensor] = [base_img_cpu] * num_sel

    if num_nonzero > 0 and num_sel > 0:
        # Build all (num_sel * num_nonzero, num_enabled) weight rows with 0 genome clones
        all_w_rows = base_weights.unsqueeze(0).repeat(num_sel * num_nonzero, 1)
        for k_pos, conn_idx in enumerate(selected_indices):
            row_start = k_pos * num_nonzero
            all_w_rows[row_start : row_start + num_nonzero, conn_idx] = (
                base_weights[conn_idx] + nz_deltas
            )

        # Track which global row indices are needed for endpoint pixel_range
        first_pos_in_nz = idx_to_nz_pos.get(0, -1)
        last_pos_in_nz = idx_to_nz_pos.get(num_steps - 1, -1)

        nz_emb_parts: list[torch.Tensor] = []
        nz_jit_parts: list[torch.Tensor] = []
        has_jit = False
        total_rows = num_sel * num_nonzero
        for start in range(0, total_rows, screen_batch_size):
            end = min(total_rows, start + screen_batch_size)
            imgs = renderer.render_weight_batch(
                genome,
                all_w_rows[start:end],
                render_size=render_size,
            )
            encoded = encoder.encode_with_jitter(
                imgs,
                num_views=jitter_views,
                max_shift_px=jitter_max_shift_px,
            )
            nz_emb_parts.append(encoded.embeddings.detach().float().cpu())
            if encoded.jitter_var is not None:
                has_jit = True
                nz_jit_parts.append(encoded.jitter_var.detach().float().cpu())

            # Extract only first/last endpoint frames falling inside this chunk
            for k_pos in range(num_sel):
                base_off = k_pos * num_nonzero
                if first_pos_in_nz >= 0:
                    g_row = base_off + first_pos_in_nz
                    if start <= g_row < end:
                        first_frames[k_pos] = imgs[g_row - start].detach().cpu()
                if last_pos_in_nz >= 0:
                    g_row = base_off + last_pos_in_nz
                    if start <= g_row < end:
                        last_frames[k_pos] = imgs[g_row - start].detach().cpu()

        nz_embs_all = torch.cat(nz_emb_parts, dim=0)
        nz_jits_all = torch.cat(nz_jit_parts, dim=0) if has_jit else None
    else:
        nz_embs_all = None
        nz_jits_all = None

    embed_dim = int(base_emb_cpu.shape[-1])
    per_weight: list[WeightSweepMetrics] = []
    for k_pos, conn_idx in enumerate(selected_indices):
        conn = enabled[conn_idx]
        if has_zero:
            embs = torch.empty((num_steps, embed_dim), dtype=torch.float32)
            embs[zero_idx] = base_emb_cpu
            if num_nonzero > 0:
                assert nz_embs_all is not None
                embs[nonzero_idx] = nz_embs_all[k_pos * num_nonzero : (k_pos + 1) * num_nonzero]
            if base_jit_cpu is not None or nz_jits_all is not None:
                jits: torch.Tensor | None = torch.empty((num_steps,), dtype=torch.float32)
                assert base_jit_cpu is not None
                jits[zero_idx] = base_jit_cpu
                if num_nonzero > 0:
                    assert nz_jits_all is not None
                    jits[nonzero_idx] = nz_jits_all[k_pos * num_nonzero : (k_pos + 1) * num_nonzero]
            else:
                jits = None
        else:
            assert nz_embs_all is not None
            embs = nz_embs_all[k_pos * num_steps : (k_pos + 1) * num_steps]
            jits = (
                nz_jits_all[k_pos * num_steps : (k_pos + 1) * num_steps]
                if nz_jits_all is not None
                else None
            )

        m = compute_sweep_metrics(embs, jits)
        pixel_range = float((last_frames[k_pos] - first_frames[k_pos]).abs().mean().item())
        per_weight.append(
            WeightSweepMetrics(
                conn_idx=conn_idx,
                innovation_id=conn.innovation_id,
                in_id=conn.in_id,
                out_id=conn.out_id,
                base_weight=float(conn.weight),
                semantic_range=m["semantic_range"],
                path_length=m["path_length"],
                path_straightness=m["path_straightness"],
                mid_sweep_jitter=m["mid_sweep_jitter"],
                pixel_range=pixel_range,
                tangent_vec=m["tangent_vec"],
            )
        )

    # Sort descending by semantic_range
    per_weight.sort(key=lambda w: w.semantic_range, reverse=True)

    # 3. Axis disentanglement across top-k active tangent vectors
    tangents = torch.stack([w.tangent_vec for w in per_weight], dim=0)
    axis = compute_axis_disentanglement(tangents)

    k_actual = len(per_weight)
    mean_range = sum(w.semantic_range for w in per_weight) / max(1, k_actual)
    mean_straight = sum(w.path_straightness for w in per_weight) / max(1, k_actual)
    mean_jitter = sum(w.mid_sweep_jitter for w in per_weight) / max(1, k_actual)

    return GenomeWeightSpaceReport(
        num_enabled_conns=num_enabled,
        num_active_conns=num_active,
        top_k=k_actual,
        mean_semantic_range=mean_range,
        mean_path_straightness=mean_straight,
        mean_mid_sweep_jitter=mean_jitter,
        base_jitter=base_jitter,
        axis_effective_rank=axis["axis_effective_rank"],
        num_valid_axes=axis["num_valid_axes"],
        axis_effective_rank_norm=axis["axis_effective_rank_norm"],
        mean_off_diag_cosine=axis["mean_off_diag_cosine"],
        cosine_matrix=axis["cosine_matrix"],
        per_weight=per_weight,
    )


class DifferentiableCPPN(nn.Module):
    """Differentiable PyTorch mirror of a fixed-topology NEAT CPPN genome.

    Matches ``CPPNRenderer.render_batch`` numerically (including RGB and HSV color mapping)
    while exposing enabled connection weights and non-input node biases as trainable
    ``nn.Parameter``s for SGD reconstruction experiments.

    With ``depth_blocks`` only the nodes of one depth are computed at each step, one weight block per depth.
    The function is the same, but sums are taken in another order, so trained parameters differ from those of
    the default, which the stored runs used.
    """

    def __init__(
        self,
        genome: Genome,
        renderer: CPPNRenderer,
        depth_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.renderer = renderer
        self.device = renderer.device
        self._act_fns = get_activation_fns(renderer.cfg.activation_preset)

        depths = genome.topological_depths()
        inputs = genome.input_ids()
        others = [nid for nid in sorted(genome.nodes.keys()) if genome.nodes[nid].kind != NodeKind.INPUT]
        self.ordered_ids: list[int] = inputs + others
        self.id_to_slot: dict[int, int] = {nid: slot for slot, nid in enumerate(self.ordered_ids)}
        self.num_nodes: int = len(self.ordered_ids)
        self.num_inputs: int = len(inputs)
        self.num_outputs: int = renderer.cfg.num_outputs
        self.l_max: int = max(depths.values(), default=0)

        # Non-input node metadata
        self.non_input_ids: list[int] = others
        non_input_slots = [self.id_to_slot[nid] for nid in others]
        init_biases = [float(genome.nodes[nid].bias) for nid in others]
        self.register_buffer("non_input_slots", torch.tensor(non_input_slots, dtype=torch.long))
        self.node_biases = nn.Parameter(torch.tensor(init_biases, dtype=torch.float32))

        # Per-node activation IDs and topological layer masks
        act_id = torch.zeros(self.num_nodes, dtype=torch.long)
        layer_mask = torch.zeros((max(self.l_max, 1), self.num_nodes), dtype=torch.bool)
        for nid, slot in self.id_to_slot.items():
            act_id[slot] = genome.nodes[nid].activation_id
            d = depths[nid]
            if d >= 1:
                layer_mask[d - 1, slot] = True
        self.register_buffer("act_id", act_id)
        self.register_buffer("layer_mask", layer_mask)

        # Enabled connection metadata
        self.enabled_conns: list[ConnGene] = get_sorted_enabled_connections(genome)
        src_slots = [self.id_to_slot[c.in_id] for c in self.enabled_conns]
        dst_slots = [self.id_to_slot[c.out_id] for c in self.enabled_conns]
        init_weights = [float(c.weight) for c in self.enabled_conns]
        self.register_buffer("src_slots", torch.tensor(src_slots, dtype=torch.long))
        self.register_buffer("dst_slots", torch.tensor(dst_slots, dtype=torch.long))
        self.edge_weights = nn.Parameter(torch.tensor(init_weights, dtype=torch.float32))

        # Output node slots
        out_slots = [self.id_to_slot[oid] for oid in genome.output_ids()]
        self.register_buffer("out_slots", torch.tensor(out_slots, dtype=torch.long))

        self.depth_blocks = bool(depth_blocks)
        if self.depth_blocks:
            self._plan_blocks(genome, depths, inputs, others)

        self.to(self.device)

    def _plan_blocks(self, genome: Genome, depths: dict[int, int], inputs: list[int], others: list[int]) -> None:
        """Column order inputs, unfed nodes (always zero), then depth by depth with equal activations adjacent."""
        unfed = [n for n in others if depths[n] == 0]
        layers = [
            sorted((n for n in others if depths[n] == d), key=lambda n: (genome.nodes[n].activation_id, n))
            for d in range(1, self.l_max + 1)
        ]
        col = {nid: i for i, nid in enumerate(inputs + unfed + [n for layer in layers for n in layer])}
        bias_index = {nid: i for i, nid in enumerate(others)}
        self._num_unfed = len(unfed)
        # per depth: (edge ids, source columns, destination positions, bias ids, [(activation, first, end)], width)
        self._plans: list[tuple[list[int], list[int], list[int], list[int], list[tuple[int, int, int]], int]] = []
        for nodes_d in layers:
            local = {nid: j for j, nid in enumerate(nodes_d)}
            edges = [k for k, c in enumerate(self.enabled_conns) if c.out_id in local]
            groups: list[tuple[int, int, int]] = []
            for j, nid in enumerate(nodes_d):
                a = int(genome.nodes[nid].activation_id)
                if groups and groups[-1][0] == a:
                    groups[-1] = (a, groups[-1][1], j + 1)
                else:
                    groups.append((a, j, j + 1))
            self._plans.append((
                edges,
                [col[self.enabled_conns[k].in_id] for k in edges],
                [local[self.enabled_conns[k].out_id] for k in edges],
                [bias_index[n] for n in nodes_d],
                groups,
                len(nodes_d),
            ))
        self._out_cols = [col[o] for o in genome.output_ids()]

    def _forward_blocks(self, grid: torch.Tensor) -> torch.Tensor:
        """Raw outputs ``(P, num_outputs)`` from one weight block per depth."""
        state = torch.cat([grid, grid.new_zeros((grid.shape[0], self._num_unfed))], dim=1)  # (P, n_in + n_unfed)
        for edges, src, dst, biases, groups, width in self._plans:
            block = state.new_zeros((state.shape[1], width)).index_put(
                (torch.tensor(src, device=self.device), torch.tensor(dst, device=self.device)),
                self.edge_weights[edges],
                accumulate=True,
            )  # (n_<d, n_d)
            pre = state @ block + self.node_biases[biases]  # (P, n_d)
            state = torch.cat([state, *(self._act_fns[a](pre[:, s:t]) for a, s, t in groups)], dim=1)
        return state[:, self._out_cols]

    @torch.no_grad()
    def randomize_parameters(
        self,
        seed: int = 42,
        weight_std: float = 1.0,
        bias_std: float = 0.5,
    ) -> None:
        """Freshly randomize all trainable connection weights and node biases."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w = torch.randn(self.edge_weights.shape, generator=gen, dtype=torch.float32) * weight_std
        b = torch.randn(self.node_biases.shape, generator=gen, dtype=torch.float32) * bias_std
        self.edge_weights.copy_(w.to(self.device))
        self.node_biases.copy_(b.to(self.device))

    def forward(self, render_size: int | None = None) -> torch.Tensor:
        """Render the differentiable CPPN to an RGB image of shape ``(1, 3, H, W)`` in ``[0, 1]``."""
        size = self.renderer.cfg.render_size if render_size is None else render_size
        grid = self.renderer._get_grid(size)  # (P, 4)
        num_pixels = size * size
        if self.depth_blocks:
            raw = self._forward_blocks(grid).transpose(0, 1).reshape(1, self.num_outputs, size, size)
            return self.renderer._map_color(raw)

        # Build dense weight matrix and bias vector differentiably
        W = torch.zeros((self.num_nodes, self.num_nodes), dtype=torch.float32, device=self.device)
        if self.edge_weights.numel() > 0:
            W.index_put_((self.src_slots, self.dst_slots), self.edge_weights, accumulate=True)

        bias = torch.zeros((1, self.num_nodes), dtype=torch.float32, device=self.device)
        if self.node_biases.numel() > 0:
            bias[0, self.non_input_slots] = self.node_biases

        # Initial state: input coordinates at slots 0..num_inputs-1
        pad = torch.zeros((num_pixels, self.num_nodes - self.num_inputs), dtype=torch.float32, device=self.device)
        state = torch.cat([grid, pad], dim=1)  # (P, N)

        for depth_idx in range(self.l_max):
            pre = state @ W + bias  # (P, N)
            active = self.layer_mask[depth_idx]  # (N,)
            next_state = state
            for a in range(NUM_ACTIVATIONS):
                mask = active & (self.act_id == a)
                if mask.any():
                    next_state = torch.where(mask.unsqueeze(0), self._act_fns[a](pre), next_state)
            state = next_state

        raw_out = state.index_select(dim=1, index=self.out_slots)  # (P, 3)
        raw_out = raw_out.transpose(0, 1).reshape(1, self.num_outputs, size, size)
        return self.renderer._map_color(raw_out)

    @torch.no_grad()
    def to_genome(self, template_genome: Genome, new_genome_id: int | None = None) -> Genome:
        """Export current parameters into a cloned ``Genome`` with identical topology."""
        g = template_genome.clone(
            new_genome_id=template_genome.genome_id if new_genome_id is None else new_genome_id,
            parent_ids=(),
        )
        biases_cpu = self.node_biases.detach().cpu().tolist()
        for nid, val in zip(self.non_input_ids, biases_cpu):
            g.nodes[nid].bias = float(val)

        weights_cpu = self.edge_weights.detach().cpu().tolist()
        for conn, val in zip(self.enabled_conns, weights_cpu):
            g.connections[conn.innovation_id].weight = float(val)
        return g


def compute_psnr(img_a: torch.Tensor, img_b: torch.Tensor, eps: float = 1e-10) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two ``[0, 1]`` image tensors."""
    mse = float(F.mse_loss(img_a.detach().float(), img_b.detach().float()).item())
    return float(10.0 * math.log10(1.0 / max(mse, eps)))


def train_sgd_twin(
    target_genome: Genome,
    renderer: CPPNRenderer,
    steps: int = 1500,
    lr: float = 0.02,
    render_size: int | None = None,
    seed: int = 42,
    target_psnr: float = 40.0,
    max_restarts: int = 3,
    weight_init_std: float = 1.0,
    bias_init_std: float = 0.5,
    depth_blocks: bool = False,
) -> tuple[Genome, dict[str, Any]]:
    """Fit a freshly-initialized exact-topology CPPN twin via Adam pixel MSE.

    Reconstructs the exact target image rendered from ``target_genome`` using only
    pixel-level MSE loss and fresh random weights/biases—testing whether SGD induces
    a fractured weight space compared to automated EFE/BALD evolution.

    Args:
        target_genome: Evolved genome whose topology, activations, and image are matched.
        renderer: ``CPPNRenderer`` matching the genome's color mode.
        steps: Adam optimization steps per restart (default 1500).
        lr: Initial Adam learning rate (default 0.02, cosine annealed to ``0.05 * lr``).
        render_size: Optional training resolution (defaults to ``renderer.cfg.render_size``).
        seed: Base random seed for fresh parameter initialization.
        target_psnr: Early-stop restart threshold in dB (default 40.0 dB).
        max_restarts: Maximum independent random restarts if ``target_psnr`` is not met.
        weight_init_std: Initial weight std for fresh randomization.
        bias_init_std: Initial bias std for fresh randomization.
        depth_blocks: Use the faster forward pass of :class:`DifferentiableCPPN`; the stored runs did not.

    Returns:
        ``(twin_genome, info_dict)`` where ``info_dict`` reports verified ``psnr``, ``r2``
        (pixel $R^2$ on the same reconstruction, for the twin-fit record in
        :mod:`efe_picbreeder.diagnostics.twin_parity`), ``mse``, ``steps``, ``restarts_used``,
        and ``loss_history``.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    with torch.no_grad():
        target_img = renderer.render_batch([target_genome], render_size=size).detach()

    best_psnr = -float("inf")
    best_r2 = -float("inf")
    best_mse = float("inf")
    best_genome: Genome | None = None
    best_history: list[float] = []
    restarts_used = 0

    for restart in range(max(1, max_restarts)):
        restarts_used = restart + 1
        model = DifferentiableCPPN(target_genome, renderer, depth_blocks=depth_blocks)
        model.randomize_parameters(
            seed=seed + restart * 997,
            weight_std=weight_init_std,
            bias_std=bias_init_std,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, steps), eta_min=lr * 0.05
        )

        run_best_loss = float("inf")
        run_best_state: tuple[torch.Tensor, torch.Tensor] | None = None
        history: list[float] = []

        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            pred = model(render_size=size)
            loss = F.mse_loss(pred, target_img)
            loss_val = float(loss.item())

            if loss_val < run_best_loss:
                run_best_loss = loss_val
                run_best_state = (
                    model.edge_weights.detach().clone(),
                    model.node_biases.detach().clone(),
                )

            if step % max(1, steps // 30) == 0 or step == steps - 1:
                history.append(loss_val)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()

        if run_best_state is not None:
            with torch.no_grad():
                model.edge_weights.copy_(run_best_state[0])
                model.node_biases.copy_(run_best_state[1])

        candidate = model.to_genome(target_genome)
        with torch.no_grad():
            recon_img = renderer.render_batch([candidate], render_size=size)
            mse = float(F.mse_loss(recon_img, target_img).item())
            psnr = compute_psnr(recon_img, target_img)
            r2 = compute_image_r2(recon_img, target_img)

        if psnr > best_psnr:
            best_psnr = psnr
            best_r2 = r2
            best_mse = mse
            best_genome = candidate
            best_history = history

        if best_psnr >= target_psnr:
            break

    assert best_genome is not None
    return best_genome, {
        "psnr": best_psnr,
        "r2": float(best_r2),
        "mse": best_mse,
        "steps": steps,
        "restarts_used": restarts_used,
        "loss_history": best_history,
    }


def neutral_growth_genome(source: Genome, rng: random.Random, genome_id: int = 0) -> Genome:
    r"""A network grown in random order from the parts of ``source`` by NEAT's two structural mutations.

    The growth starts from the outputs in use, each linked to one input drawn at random. An output that ``source``
    feeds only through links of weight zero from inputs (hue and saturation of a grayscale network) is not in use and
    keeps those links. With $N$ hidden nodes, $L$ outputs in use and $E$ links into nodes other than unused outputs,
    $N$ node mutations and $E - L - N$ link mutations follow in random order. A node mutation splits a link drawn at
    random, $u \to v$ becoming $u \to n \to v$, which adds one link; a link mutation joins a pair drawn at random from
    those that keep the graph free of cycles and have no link yet. As in ``cppn/neat.py``, a pair whose link was split
    counts as linked, and outputs feed nothing. A link mutation that finds no such pair, which happens in very small
    graphs, waits for the next node. Every hidden node hence lies on a path from an input to an output.

    Hidden activations and biases and all weights are those of ``source``, assigned at random; an output keeps its
    activation and its bias.

    Raises:
        ValueError: if ``source`` has too few links for a growth, or if the last links find no room.
    """
    inputs, outputs, hidden = source.input_ids(), source.output_ids(), source.hidden_ids()
    conns = get_sorted_enabled_connections(source)
    input_set = set(inputs)
    fixed: list[tuple[int, int, float]] = []
    live: list[int] = []
    for o in outputs:
        into = [c for c in conns if c.out_id == o]
        if into and all(c.weight == 0.0 and c.in_id in input_set for c in into):
            fixed.extend((c.in_id, o, 0.0) for c in into)
        else:
            live.append(o)
    unused = set(outputs) - set(live)
    weights = [float(c.weight) for c in conns if c.out_id not in unused]
    num_links = len(weights) - len(live) - len(hidden)
    if num_links < 0:
        raise ValueError(f"{len(weights)} links are too few to grow {len(hidden)} hidden nodes and {len(live)} outputs")

    links = [(rng.choice(inputs), o) for o in live]
    taken = set(links)  # pairs that have or had a link
    grown: list[int] = []

    def _free_pairs() -> list[tuple[int, int]]:
        successors: dict[int, list[int]] = {}
        for u, v in links:
            successors.setdefault(u, []).append(v)
        pairs = []
        for v in grown + live:
            below, stack = {v}, [v]
            while stack:
                for nxt in successors.get(stack.pop(), ()):
                    if nxt not in below:
                        below.add(nxt)
                        stack.append(nxt)
            pairs.extend((u, v) for u in inputs + grown if u not in below and (u, v) not in taken)
        return pairs

    steps = ["node"] * len(hidden) + ["link"] * num_links
    rng.shuffle(steps)
    new_nodes = iter(hidden)
    waiting = 0
    for step in steps:
        if step == "node":
            u, v = links.pop(rng.randrange(len(links)))
            n = next(new_nodes)
            grown.append(n)
            links += [(u, n), (n, v)]
            taken |= {(u, n), (n, v)}
        else:
            waiting += 1
        while waiting and (pairs := _free_pairs()):
            links.append(rng.choice(pairs))
            taken.add(links[-1])
            waiting -= 1
    if waiting:
        raise ValueError(f"no room for {waiting} of {num_links} links on {len(hidden)} hidden nodes")

    activations = [source.nodes[h].activation_id for h in hidden]
    biases = [float(source.nodes[h].bias) for h in hidden]
    for part in (activations, biases, weights):
        rng.shuffle(part)
    nodes = {n: source.nodes[n].clone() for n in inputs + outputs}
    for h, act, bias in zip(hidden, activations, biases):
        nodes[h] = NodeGene(id=h, kind=NodeKind.HIDDEN, activation_id=act, bias=bias)
    wired = [(u, v, w) for (u, v), w in zip(links, weights)] + fixed
    connections = {i: ConnGene(in_id=u, out_id=v, weight=w, enabled=True, innovation_id=i) for i, (u, v, w) in enumerate(wired)}
    return Genome(genome_id=int(genome_id), nodes=nodes, connections=connections)

"""Phase 7A UFR & Catastrophic Forgetting Diagnostics for EFE-Picbreeder.

Implements three gold-standard Unified Factored Representation (UFR) probes from
Kumar, Clune, Lehman & Stanley (2025, arXiv:2505.11581v2) and Lehman & Stanley
(2026, arXiv:2611.11020v1):

  1. **Probe 1 — Basis-Agnostic Random-Direction Weight Sweeps (App. F):**
     Sweeps ``R`` random unit directions in the enabled-weight vector space
     (matched to single-weight perturbation radius ``delta in [-2, +2]``) and
     measures DINOv2 Path Straightness, Mid-Sweep Spatial Jitter, and Identity
     Retention ``min_delta cos(z(delta), z(0))``.
  2. **Probe 2 — Hidden-Layer Bilateral Symmetry Energy:**
     Computes variance-normalized bilateral symmetry energy across all hidden
     CPPN nodes ``L_sym`` vs. output-image symmetry, distinguishing internal
     structural symmetry from output-only symmetry.
  3. **Probe 3 — Masked Cyclic Fine-Tuning Catastrophic Forgetting Test:**
     Fine-tunes a CPPN with Adam on a mild target edit inside a spatial mask
     ``M`` ONLY (leaving ``~M`` completely unsupervised) and measures Held-Out
     Pixel MSE on ``~M``, Full-Image DINOv2 Cosine Drift, and In-Mask Adaptation
     Loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from efe_picbreeder.cppn.activations import NUM_ACTIVATIONS, get_activation_fns
from efe_picbreeder.cppn.genome import Genome, NodeKind
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.weight_space import (
    DifferentiableCPPN,
    compute_sweep_metrics,
    get_sorted_enabled_connections,
)
from efe_picbreeder.encoder.base import BaseEncoder


# ---------------------------------------------------------------------------
# Probe 1: Basis-Agnostic Random-Direction Weight Sweeps (Kumar et al. 2025)
# ---------------------------------------------------------------------------


@dataclass
class RandomDirectionSweepMetrics:
    """Per-direction metrics for one random unit-vector weight sweep."""

    direction_idx: int
    semantic_range: float
    path_length: float
    path_straightness: float
    mid_sweep_jitter: float
    min_identity_retention: float
    mean_identity_retention: float
    pixel_range: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction_idx": self.direction_idx,
            "semantic_range": self.semantic_range,
            "path_length": self.path_length,
            "path_straightness": self.path_straightness,
            "mid_sweep_jitter": self.mid_sweep_jitter,
            "min_identity_retention": self.min_identity_retention,
            "mean_identity_retention": self.mean_identity_retention,
            "pixel_range": self.pixel_range,
        }


@dataclass
class RandomDirectionReport:
    """Aggregated basis-agnostic random-direction sweep report."""

    num_directions: int
    num_enabled_conns: int
    delta_min: float
    delta_max: float
    num_steps: int
    mean_semantic_range: float
    std_semantic_range: float
    mean_path_straightness: float
    std_path_straightness: float
    mean_mid_sweep_jitter: float
    std_mid_sweep_jitter: float
    mean_min_identity_retention: float
    std_min_identity_retention: float
    mean_avg_identity_retention: float
    per_direction: list[RandomDirectionSweepMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_directions": self.num_directions,
            "num_enabled_conns": self.num_enabled_conns,
            "delta_min": self.delta_min,
            "delta_max": self.delta_max,
            "num_steps": self.num_steps,
            "mean_semantic_range": self.mean_semantic_range,
            "std_semantic_range": self.std_semantic_range,
            "mean_path_straightness": self.mean_path_straightness,
            "std_path_straightness": self.std_path_straightness,
            "mean_mid_sweep_jitter": self.mean_mid_sweep_jitter,
            "std_mid_sweep_jitter": self.std_mid_sweep_jitter,
            "mean_min_identity_retention": self.mean_min_identity_retention,
            "std_min_identity_retention": self.std_min_identity_retention,
            "mean_avg_identity_retention": self.mean_avg_identity_retention,
            "per_direction": [d.to_dict() for d in self.per_direction],
        }


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    m = sum(vals) / n
    if n == 1:
        return float(m), 0.0
    # B6: Sample standard deviation (ddof=1) consistent with layerize._mean_std
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return float(m), float(math.sqrt(max(var, 0.0)))


@torch.no_grad()
def sweep_weight_direction(
    genome: Genome,
    direction: torch.Tensor,
    deltas: Sequence[float] | torch.Tensor,
    renderer: CPPNRenderer,
    render_size: int | None = None,
) -> torch.Tensor:
    """Sweep all enabled weights along a direction ``w(delta) = w_0 + delta * u``.

    Args:
        genome: Source CPPN genome (not mutated).
        direction: 1D vector of length ``len(enabled_connections)``. Normalized
            internally to unit L2 norm if not already unit length.
        deltas: 1D sequence/tensor of perturbation radii (e.g. 17 steps in ``[-2, +2]``).
        renderer: ``CPPNRenderer`` instance.
        render_size: Optional render resolution.

    Returns:
        Rendered sweep frames of shape ``(len(deltas), 3, H, W)`` in ``[0, 1]``.
    """
    enabled = get_sorted_enabled_connections(genome)
    if not enabled:
        raise ValueError(f"Genome {genome.genome_id} has no enabled connections.")

    u = direction.detach().float().cpu().reshape(-1)
    if u.numel() != len(enabled):
        raise ValueError(
            f"direction length {u.numel()} does not match {len(enabled)} enabled connections."
        )
    norm = float(torch.linalg.norm(u, ord=2).item())
    if norm <= 1e-12:
        raise ValueError("direction must have non-zero L2 norm.")
    u = u / norm

    if isinstance(deltas, torch.Tensor):
        delta_t = deltas.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
    else:
        delta_t = torch.tensor([float(d) for d in deltas], dtype=torch.float32)
    if int(delta_t.numel()) == 0:
        raise ValueError("deltas must be non-empty.")

    base_weights = torch.tensor([float(c.weight) for c in enabled], dtype=torch.float32)
    weights_batch = base_weights.unsqueeze(0) + delta_t.unsqueeze(1) * u.unsqueeze(0)  # (S, E)
    return renderer.render_weight_batch(genome, weights_batch, render_size=render_size)


@torch.no_grad()
def run_random_direction_sweeps(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    num_directions: int = 12,
    deltas: Sequence[float] | torch.Tensor | None = None,
    render_size: int | None = None,
    jitter_views: int = 2,
    jitter_max_shift_px: float = 1.0,
    seed: int = 42,
) -> RandomDirectionReport:
    """Probe 1: Basis-agnostic random-direction weight sweeps (Kumar et al. 2025 App. F).

    Samples ``num_directions`` random unit vectors ``u_r`` in the enabled-weight
    vector space and sweeps ``w(delta) = w_0 + delta * u_r`` over ``deltas``
    (default 17 steps in ``[-2.0, +2.0]``, matching the L2 radius of single-weight
    sweeps). Evaluates DINOv2 Path Straightness, Mid-Sweep Spatial Jitter, and
    Identity Retention ``min_delta cos(z(delta), z(0))``.
    """
    if num_directions < 1:
        raise ValueError("num_directions must be >= 1.")

    if deltas is None:
        delta_t = torch.linspace(-2.0, 2.0, steps=17, dtype=torch.float32)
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

    # Base embedding z(0) for Identity Retention
    base_img = renderer.render_batch([genome], render_size=render_size)
    z0 = F.normalize(encoder.encode(base_img).detach().float().cpu(), p=2, dim=-1)[0]  # (d,)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_dirs = torch.randn((num_directions, num_enabled), generator=gen, dtype=torch.float32)
    norms = torch.linalg.norm(raw_dirs, ord=2, dim=-1, keepdim=True).clamp_min(1e-12)
    unit_dirs = raw_dirs / norms

    per_direction: list[RandomDirectionSweepMetrics] = []
    for r in range(num_directions):
        frames = sweep_weight_direction(
            genome=genome,
            direction=unit_dirs[r],
            deltas=delta_t,
            renderer=renderer,
            render_size=render_size,
        )
        encoded = encoder.encode_with_jitter(
            frames,
            num_views=jitter_views,
            max_shift_px=jitter_max_shift_px,
        )
        m = compute_sweep_metrics(encoded.embeddings, encoded.jitter_var)

        z_unit = F.normalize(encoded.embeddings.detach().float().cpu(), p=2, dim=-1)
        cos_to_base = (z_unit @ z0).clamp(-1.0, 1.0)
        min_id_ret = float(cos_to_base.min().item())
        mean_id_ret = float(cos_to_base.mean().item())
        pixel_range = float((frames[-1] - frames[0]).abs().mean().item())

        per_direction.append(
            RandomDirectionSweepMetrics(
                direction_idx=r,
                semantic_range=m["semantic_range"],
                path_length=m["path_length"],
                path_straightness=m["path_straightness"],
                mid_sweep_jitter=m["mid_sweep_jitter"],
                min_identity_retention=min_id_ret,
                mean_identity_retention=mean_id_ret,
                pixel_range=pixel_range,
            )
        )

    m_range, s_range = _mean_std([d.semantic_range for d in per_direction])
    m_str, s_str = _mean_std([d.path_straightness for d in per_direction])
    m_jit, s_jit = _mean_std([d.mid_sweep_jitter for d in per_direction])
    m_min_id, s_min_id = _mean_std([d.min_identity_retention for d in per_direction])
    m_avg_id, _ = _mean_std([d.mean_identity_retention for d in per_direction])

    return RandomDirectionReport(
        num_directions=num_directions,
        num_enabled_conns=num_enabled,
        delta_min=float(delta_t[0].item()),
        delta_max=float(delta_t[-1].item()),
        num_steps=int(delta_t.shape[0]),
        mean_semantic_range=m_range,
        std_semantic_range=s_range,
        mean_path_straightness=m_str,
        std_path_straightness=s_str,
        mean_mid_sweep_jitter=m_jit,
        std_mid_sweep_jitter=s_jit,
        mean_min_identity_retention=m_min_id,
        std_min_identity_retention=s_min_id,
        mean_avg_identity_retention=m_avg_id,
        per_direction=per_direction,
    )


# ---------------------------------------------------------------------------
# Probe 2: Hidden-Layer Bilateral Symmetry Energy
# ---------------------------------------------------------------------------


@dataclass
class SymmetryEnergyReport:
    """Bilateral symmetry energy for hidden nodes vs. output image."""

    num_hidden_nodes: int
    num_active_hidden_nodes: int
    hidden_sym_energy: float
    active_hidden_sym_energy: float
    hidden_sym_energy_std: float
    output_sym_energy: float
    output_raw_sym_mse: float
    internal_to_output_ratio: float
    per_hidden_node: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_hidden_nodes": self.num_hidden_nodes,
            "num_active_hidden_nodes": self.num_active_hidden_nodes,
            "hidden_sym_energy": self.hidden_sym_energy,
            "active_hidden_sym_energy": self.active_hidden_sym_energy,
            "hidden_sym_energy_std": self.hidden_sym_energy_std,
            "output_sym_energy": self.output_sym_energy,
            "output_raw_sym_mse": self.output_raw_sym_mse,
            "internal_to_output_ratio": self.internal_to_output_ratio,
            "per_hidden_node": {str(k): v for k, v in self.per_hidden_node.items()},
        }


@torch.no_grad()
def extract_hidden_and_output_maps(
    genome: Genome,
    renderer: CPPNRenderer,
    render_size: int | None = None,
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Evaluate a CPPN and return every hidden node's 2D spatial map plus output RGB.

    Returns:
        ``(hidden_maps, rgb_image)`` where ``hidden_maps`` maps ``node_id -> (H, W)``
        activation tensors and ``rgb_image`` has shape ``(3, H, W)`` in ``[0, 1]``.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    device = renderer.device
    depths = genome.topological_depths()

    inputs = genome.input_ids()
    others = [nid for nid in sorted(genome.nodes.keys()) if genome.nodes[nid].kind != NodeKind.INPUT]
    ordered_ids = inputs + others
    id_to_slot = {nid: slot for slot, nid in enumerate(ordered_ids)}
    n_nodes = len(ordered_ids)
    l_max = max(depths.values(), default=0)

    W = torch.zeros((n_nodes, n_nodes), dtype=torch.float32, device=device)
    bias = torch.zeros((1, n_nodes), dtype=torch.float32, device=device)
    act_id = torch.zeros(n_nodes, dtype=torch.int64, device=device)
    layer_mask = torch.zeros((max(l_max, 1), n_nodes), dtype=torch.bool, device=device)

    for nid, slot in id_to_slot.items():
        node = genome.nodes[nid]
        bias[0, slot] = node.bias
        act_id[slot] = node.activation_id
        d = depths[nid]
        if d >= 1:
            layer_mask[d - 1, slot] = True

    for conn in genome.connections.values():
        if conn.enabled and conn.in_id in id_to_slot and conn.out_id in id_to_slot:
            W[id_to_slot[conn.in_id], id_to_slot[conn.out_id]] += conn.weight

    act_fns = get_activation_fns(renderer.cfg.activation_preset)
    grid = renderer._get_grid(size)  # (H*W, 4)
    state = torch.zeros((size * size, n_nodes), dtype=torch.float32, device=device)
    state[:, : len(inputs)] = grid

    for depth_idx in range(l_max):
        pre = state @ W + bias
        active = layer_mask[depth_idx]
        for a in range(NUM_ACTIVATIONS):
            mask = active & (act_id == a)
            if mask.any():
                state = torch.where(mask.unsqueeze(0), act_fns[a](pre), state)

    hidden_maps: dict[int, torch.Tensor] = {}
    for nid in sorted(genome.nodes.keys()):
        if genome.nodes[nid].kind == NodeKind.HIDDEN:
            slot = id_to_slot[nid]
            hidden_maps[nid] = state[:, slot].reshape(size, size).detach().cpu()

    out_slots = torch.tensor([id_to_slot[oid] for oid in genome.output_ids()], dtype=torch.long, device=device)
    raw_out = state.index_select(dim=1, index=out_slots).transpose(0, 1).reshape(1, renderer.cfg.num_outputs, size, size)
    rgb = renderer._map_color(raw_out).squeeze(0).detach().cpu()
    return hidden_maps, rgb


@torch.no_grad()
def compute_bilateral_symmetry_energy(
    genome: Genome,
    renderer: CPPNRenderer,
    render_size: int | None = None,
    eps: float = 1e-6,
    active_var_eps: float = 1e-6,
) -> SymmetryEnergyReport:
    """Probe 2: Hidden-layer vs. output-image bilateral symmetry energy.

    Computes for each hidden node ``h``:
        ``E_sym(h) = mean_{x,y} (h(x, y) - h(-x, y))^2 / (Var(h) + eps)``
    and averages across all hidden nodes ``H`` (plus active hidden nodes with
    ``Var(h) > active_var_eps``). Compares against the same variance-normalized
    bilateral symmetry energy on the rendered 3-channel RGB output image.
    Lower values indicate stronger left-right bilateral symmetry (0 = exact
    bilateral symmetry; ~2.0 = uncorrelated/random; ~4.0 = pure antisymmetry).
    """
    hidden_maps, rgb = extract_hidden_and_output_maps(genome, renderer, render_size=render_size)

    per_hidden: dict[int, float] = {}
    all_vals: list[float] = []
    active_vals: list[float] = []

    for nid, hmap in hidden_maps.items():
        h_flip = torch.flip(hmap, dims=[-1])  # (x, y) -> (-x, y)
        var_h = float(hmap.var(unbiased=False).item())
        mse_sym = float((hmap - h_flip).pow(2).mean().item())
        e_sym = mse_sym / (var_h + eps)
        per_hidden[nid] = float(e_sym)
        all_vals.append(float(e_sym))
        if var_h > active_var_eps:
            active_vals.append(float(e_sym))

    if len(all_vals) == 0:
        hidden_mean, hidden_std = float("nan"), float("nan")
    else:
        hidden_mean, hidden_std = _mean_std(all_vals)
    if len(active_vals) == 0:
        active_mean = float("nan")
    else:
        active_mean, _ = _mean_std(active_vals)

    # Output image bilateral symmetry, pooled over channels so that a constant (saturated)
    # channel does not count as perfectly symmetric: sum_c MSE_c / (sum_c Var_c + eps).
    rgb_flip = torch.flip(rgb, dims=[-1])
    raw_out_mse = float((rgb - rgb_flip).pow(2).mean().item())
    mse_c = (rgb - rgb_flip).pow(2).flatten(1).mean(dim=1)  # (C,)
    var_c = rgb.flatten(1).var(dim=1, unbiased=False)  # (C,)
    max_out_var = float(var_c.max().item()) if var_c.numel() else 0.0
    out_sym = float(mse_c.sum().item()) / (float(var_c.sum().item()) + eps)

    # B4: Use active_mean (so dead/constant hidden nodes do not bias energy toward 0)
    # and return NaN when no active hidden nodes exist or output variance is below active_var_eps.
    if len(active_vals) == 0 or max_out_var <= active_var_eps:
        ratio = float("nan")
    else:
        ratio = active_mean / (out_sym + eps)

    return SymmetryEnergyReport(
        num_hidden_nodes=len(all_vals),
        num_active_hidden_nodes=len(active_vals),
        hidden_sym_energy=hidden_mean,
        active_hidden_sym_energy=active_mean,
        hidden_sym_energy_std=hidden_std,
        output_sym_energy=float(out_sym),
        output_raw_sym_mse=raw_out_mse,
        internal_to_output_ratio=float(ratio),
        per_hidden_node=per_hidden,
    )


# ---------------------------------------------------------------------------
# Probe 3: Masked Cyclic Fine-Tuning Catastrophic Forgetting Test
# ---------------------------------------------------------------------------


@dataclass
class MaskedForgettingReport:
    """Results of masked fine-tuning catastrophic forgetting probe (Lehman & Stanley 2026)."""

    mask_type: str
    edit_type: str
    steps: int
    lr: float
    in_mask_mse_initial: float
    in_mask_mse_final: float
    in_mask_adaptation_ratio: float
    held_out_mse: float
    held_out_psnr: float
    dinov2_cosine_drift: float
    dinov2_cosine_similarity: float
    loss_history: list[float]
    # Error inside and outside the mask before training and after every step (``steps + 1`` values each).
    in_mask_mse_path: list[float]
    held_out_mse_path: list[float]
    # Encoder drift of the picture that keeps the starting pixels inside the mask, i.e. without the edit itself.
    held_out_cosine_drift: float
    finetuned_genome: Genome | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_type": self.mask_type,
            "edit_type": self.edit_type,
            "steps": self.steps,
            "lr": self.lr,
            "in_mask_mse_initial": self.in_mask_mse_initial,
            "in_mask_mse_final": self.in_mask_mse_final,
            "in_mask_adaptation_ratio": self.in_mask_adaptation_ratio,
            "held_out_mse": self.held_out_mse,
            "held_out_psnr": self.held_out_psnr,
            "dinov2_cosine_drift": self.dinov2_cosine_drift,
            "dinov2_cosine_similarity": self.dinov2_cosine_similarity,
            "loss_history": self.loss_history,
            "in_mask_mse_path": self.in_mask_mse_path,
            "held_out_mse_path": self.held_out_mse_path,
            "held_out_cosine_drift": self.held_out_cosine_drift,
        }


def make_spatial_mask(
    render_size: int,
    mask_type: str = "right_half",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create a binary spatial mask ``M`` of shape ``(1, 1, H, W)`` in ``{0.0, 1.0}``.

    Supported ``mask_type`` values:
      - ``"right_half"``: ``x > 0`` (right 50% of canvas).
      - ``"left_half"``: ``x < 0`` (left 50% of canvas).
      - ``"central_quadrant"``: ``|x| <= 0.5`` and ``|y| <= 0.5`` (central 25%).
    """
    coords = torch.linspace(-1.0, 1.0, steps=render_size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    if mask_type == "right_half":
        m = (xx > 0.0).float()
    elif mask_type == "left_half":
        m = (xx < 0.0).float()
    elif mask_type == "central_quadrant":
        m = ((xx.abs() <= 0.5) & (yy.abs() <= 0.5)).float()
    else:
        raise ValueError(
            f"Unknown mask_type '{mask_type}'. Expected 'right_half', 'left_half', or 'central_quadrant'."
        )
    return m.unsqueeze(0).unsqueeze(0)


def make_masked_target_edit(
    base_img: torch.Tensor,
    mask: torch.Tensor,
    edit_type: str = "warm_shift",
) -> torch.Tensor:
    """Create a mild target edit image inside ``mask`` while leaving ``~mask`` equal to ``base_img``.

    Args:
        base_img: ``(1, 3, H, W)`` base image in ``[0, 1]``.
        mask: ``(1, 1, H, W)`` binary mask in ``{0, 1}``.
        edit_type: ``"warm_shift"`` (mild brightness + warm tint shift) or
            ``"contrast_mod"`` (mild horizontal contrast + luminance modulation).

    Returns:
        Target image of shape ``(1, 3, H, W)`` in ``[0, 1]``.
    """
    if edit_type == "warm_shift":
        shift = torch.tensor([0.16, 0.06, -0.06], dtype=base_img.dtype, device=base_img.device).view(1, 3, 1, 1)
        edited = (0.85 * base_img + 0.06 + shift).clamp(0.0, 1.0)
    elif edit_type == "contrast_mod":
        h, w = base_img.shape[-2], base_img.shape[-1]
        x = torch.linspace(-1.0, 1.0, steps=w, dtype=base_img.dtype, device=base_img.device).view(1, 1, 1, w)
        mod = 0.12 * torch.sin(math.pi * x)
        edited = ((base_img - 0.5) * 1.25 + 0.5 + mod).clamp(0.0, 1.0)
    else:
        raise ValueError(f"Unknown edit_type '{edit_type}'. Expected 'warm_shift' or 'contrast_mod'.")

    return mask * edited + (1.0 - mask) * base_img


def run_masked_finetuning_forgetting(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    mask_type: str = "right_half",
    edit_type: str = "warm_shift",
    steps: int = 150,
    lr: float = 5e-3,
    render_size: int | None = None,
    grad_clip_norm: float = 5.0,
) -> MaskedForgettingReport:
    """Probe 3: Masked fine-tuning catastrophic forgetting test (Lehman & Stanley 2026).

    Fine-tunes ``genome`` using Adam (``lr``, ``steps``) with pixel MSE computed
    STRICTLY inside spatial mask ``M`` toward a mild target edit. The unmasked
    region ``~M`` receives ZERO gradient supervision. Afterwards, measures:
      - **Held-out Pixel MSE on ``~M``** (catastrophic forgetting on unsupervised region)
      - **Full-image DINOv2 Cosine Drift** ``1 - cos(z_after, z_before)``, which contains the requested edit
      - **Held-out DINOv2 Cosine Drift**, the same with the starting pixels put back inside ``M``
      - **In-mask Adaptation Loss** (final MSE inside ``M``)

    Networks learn at different speeds, so the report also holds both errors at every step.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    device = renderer.device

    mask = make_spatial_mask(size, mask_type=mask_type, device=device)  # (1, 1, H, W)
    inv_mask = 1.0 - mask
    mask_denom = float(mask.sum().item()) * 3.0
    inv_mask_denom = float(inv_mask.sum().item()) * 3.0
    if mask_denom <= 0.0 or inv_mask_denom <= 0.0:
        raise ValueError(f"Mask '{mask_type}' must have non-empty interior and exterior.")

    model = DifferentiableCPPN(genome, renderer)
    with torch.no_grad():
        base_img = renderer.render_batch([genome], render_size=size).detach()
        target_img = make_masked_target_edit(base_img, mask, edit_type=edit_type).detach()
        z_before = F.normalize(encoder.encode(base_img).detach().float().cpu(), p=2, dim=-1)[0]
        in_mask_mse_initial = float((((base_img - target_img) ** 2) * mask).sum().item() / mask_denom)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history: list[float] = []
    in_mask_path: list[float] = []
    held_out_path: list[float] = []

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred = model(render_size=size)
        # Loss is computed STRICTLY inside spatial mask M
        loss = (((pred - target_img) ** 2) * mask).sum() / mask_denom
        loss_val = float(loss.item())
        in_mask_path.append(loss_val)
        held_out_path.append(float((((pred.detach() - base_img) ** 2) * inv_mask).sum().item() / inv_mask_denom))
        if step % max(1, steps // 15) == 0 or step == steps - 1:
            loss_history.append(loss_val)
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

    finetuned_genome = model.to_genome(genome)
    with torch.no_grad():
        after_img = renderer.render_batch([finetuned_genome], render_size=size).detach()
        in_mask_mse_final = float((((after_img - target_img) ** 2) * mask).sum().item() / mask_denom)
        held_out_mse = float((((after_img - base_img) ** 2) * inv_mask).sum().item() / inv_mask_denom)
        held_out_psnr = float(10.0 * math.log10(1.0 / max(held_out_mse, 1e-10)))

        z_after = F.normalize(encoder.encode(after_img).detach().float().cpu(), p=2, dim=-1)[0]
        cos_sim = float(torch.dot(z_before, z_after).clamp(-1.0, 1.0).item())
        cos_drift = float(1.0 - cos_sim)
        held_out_img = mask * base_img + inv_mask * after_img  # (1, 3, H, W)
        z_held_out = F.normalize(encoder.encode(held_out_img).detach().float().cpu(), p=2, dim=-1)[0]
        held_out_drift = float(1.0 - torch.dot(z_before, z_held_out).clamp(-1.0, 1.0).item())
    in_mask_path.append(in_mask_mse_final)
    held_out_path.append(held_out_mse)

    adapt_ratio = in_mask_mse_final / max(in_mask_mse_initial, 1e-12)

    return MaskedForgettingReport(
        mask_type=mask_type,
        edit_type=edit_type,
        steps=steps,
        lr=lr,
        in_mask_mse_initial=in_mask_mse_initial,
        in_mask_mse_final=in_mask_mse_final,
        in_mask_adaptation_ratio=float(adapt_ratio),
        held_out_mse=held_out_mse,
        held_out_psnr=held_out_psnr,
        dinov2_cosine_drift=cos_drift,
        dinov2_cosine_similarity=cos_sim,
        loss_history=loss_history,
        in_mask_mse_path=in_mask_path,
        held_out_mse_path=held_out_path,
        held_out_cosine_drift=held_out_drift,
        finetuned_genome=finetuned_genome,
    )

"""Batched topological-layer PyTorch CPPN evaluator (CPU/CUDA) with RGB and HSV output modes."""

from __future__ import annotations

import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.activations import NUM_ACTIVATIONS, get_activation_fns
from efe_picbreeder.cppn.genome import Genome, NodeKind


def make_coordinate_grid(
    render_size: int,
    device: torch.device,
    radial_scale: float = 1.0,
) -> torch.Tensor:
    """Create normalized 4-channel spatial coordinate grid (x, y, d, b) of shape (H*W, 4).

    - x in [-1, 1] (horizontal)
    - y in [-1, 1] (vertical)
    - d = radial_scale * sqrt(x^2 + y^2) (radial distance; radial_scale=1.4 matches
      Kumar et al. 2025 Appendix A.2)
    - b = 1.0 (constant bias)
    """
    coords = torch.linspace(-1.0, 1.0, steps=render_size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    dd = torch.sqrt(xx * xx + yy * yy)
    if radial_scale != 1.0:
        dd = dd * float(radial_scale)
    bb = torch.ones_like(xx)
    grid = torch.stack([xx, yy, dd, bb], dim=-1)  # (H, W, 4)
    return grid.reshape(render_size * render_size, 4)


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """Vectorized HSV -> RGB conversion for tensor of shape (B, 3, H, W) in [0, 1]."""
    h = hsv[:, 0:1, :, :] % 1.0
    s = hsv[:, 1:2, :, :].clamp(0.0, 1.0)
    v = hsv[:, 2:3, :, :].clamp(0.0, 1.0)

    h6 = h * 6.0
    i = torch.floor(h6).to(torch.int64) % 6
    f = h6 - torch.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


class CPPNRenderer:
    """Batched topological-layer PyTorch CPPN evaluator (ARCHITECTURE.md Section 2.4).

    Compiles a batch of heterogeneous NEAT genomes into padded tensors:
        W          : (B, N_max, N_max) enabled connection weights
        bias       : (B, 1, N_max)     per-node biases
        act_id     : (B, N_max)        per-node activation IDs in 0..6
        layer_mask : (L_max, B, N_max) boolean mask of nodes active at topological depth l
    and evaluates layer-by-layer with a single `torch.bmm(state, W) + bias` and direct
    in-place `state = torch.where(...)` updates over the 7 activation primitives.
    """

    def __init__(self, cfg: CPPNConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        # Validate activation_preset eagerly so misconfigured presets fail fast
        get_activation_fns(cfg.activation_preset)
        self._grid_cache: dict[tuple[int, float], torch.Tensor] = {}

    def _get_grid(self, render_size: int) -> torch.Tensor:
        scale = float(self.cfg.radial_scale)
        key = (render_size, scale)
        if key not in self._grid_cache:
            self._grid_cache[key] = make_coordinate_grid(
                render_size,
                self.device,
                radial_scale=scale,
            )
        return self._grid_cache[key]

    @torch.no_grad()
    def render_batch(
        self,
        genomes: list[Genome],
        render_size: int | None = None,
    ) -> torch.Tensor:
        """Render a batch of CPPN genomes into RGB images of shape (B, 3, H, W) in [0, 1]."""
        if not genomes:
            raise ValueError("genomes list must be non-empty.")

        size = self.cfg.render_size if render_size is None else render_size
        batch_size = len(genomes)
        num_pixels = size * size

        # 1. Compile topology metadata on CPU
        depths_list = [g.topological_depths() for g in genomes]
        n_max = max(len(g.nodes) for g in genomes)
        l_max = max(max(d.values(), default=0) for d in depths_list)

        W = torch.zeros((batch_size, n_max, n_max), dtype=torch.float32)
        bias = torch.zeros((batch_size, 1, n_max), dtype=torch.float32)
        act_id = torch.zeros((batch_size, n_max), dtype=torch.int64)
        layer_mask = torch.zeros((max(l_max, 1), batch_size, n_max), dtype=torch.bool)
        out_indices = torch.zeros((batch_size, self.cfg.num_outputs), dtype=torch.int64)

        for b_idx, (genome, depths) in enumerate(zip(genomes, depths_list)):
            # Place input nodes deterministically at slots 0..num_inputs-1
            inputs = genome.input_ids()
            others = [nid for nid in sorted(genome.nodes.keys()) if genome.nodes[nid].kind != NodeKind.INPUT]
            ordered_ids = inputs + others
            id_to_slot = {nid: slot for slot, nid in enumerate(ordered_ids)}

            for nid, slot in id_to_slot.items():
                node = genome.nodes[nid]
                bias[b_idx, 0, slot] = node.bias
                act_id[b_idx, slot] = node.activation_id
                d = depths[nid]
                if d >= 1:
                    layer_mask[d - 1, b_idx, slot] = True

            for conn in genome.connections.values():
                if conn.enabled and conn.in_id in id_to_slot and conn.out_id in id_to_slot:
                    W[b_idx, id_to_slot[conn.in_id], id_to_slot[conn.out_id]] += conn.weight

            outputs = genome.output_ids()
            for o_i, oid in enumerate(outputs):
                out_indices[b_idx, o_i] = id_to_slot[oid]

        # Move compiled batch tensors to target device
        W = W.to(self.device)
        bias = bias.to(self.device)
        act_id = act_id.to(self.device)
        layer_mask = layer_mask.to(self.device)
        out_indices = out_indices.to(self.device)

        # 2. Vectorized topological-layer forward pass
        act_fns = get_activation_fns(self.cfg.activation_preset)
        grid = self._get_grid(size)  # (P, 4)
        state = torch.zeros((batch_size, num_pixels, n_max), dtype=torch.float32, device=self.device)
        state[:, :, : self.cfg.num_inputs] = grid.unsqueeze(0)

        for depth_idx in range(l_max):
            # DAG invariant: pre-activations for depth (depth_idx+1) depend only on <= depth_idx
            pre = torch.bmm(state, W) + bias  # (B, P, N_max)
            active = layer_mask[depth_idx]  # (B, N_max)
            for a in range(NUM_ACTIVATIONS):
                mask = active & (act_id == a)
                if mask.any():
                    activated = torch.nan_to_num(
                        act_fns[a](pre), nan=0.0, posinf=1e6, neginf=-1e6
                    )
                    state = torch.where(mask.unsqueeze(1), activated, state)

        # 3. Gather output channels -> (B, 3, H, W) in [0, 1]
        gather_idx = out_indices.unsqueeze(1).expand(batch_size, num_pixels, self.cfg.num_outputs)
        raw_out = torch.gather(state, dim=2, index=gather_idx)  # (B, P, 3)
        raw_out = raw_out.transpose(1, 2).reshape(batch_size, self.cfg.num_outputs, size, size)

        return self._map_color(raw_out)

    def _map_color(self, raw_out: torch.Tensor) -> torch.Tensor:
        if self.cfg.color_mode not in ("rgb", "hsv", "picbreeder_hsv"):
            raise ValueError(
                f"Unknown color_mode '{self.cfg.color_mode}'. "
                "Expected 'rgb', 'hsv', or 'picbreeder_hsv'."
            )
        safe_raw = torch.nan_to_num(raw_out, nan=0.0, posinf=1e6, neginf=-1e6)
        if self.cfg.color_mode == "rgb":
            out = torch.sigmoid(safe_raw)
        elif self.cfg.color_mode == "hsv":
            h = safe_raw[:, 0:1, :, :] % 1.0
            s = torch.sigmoid(safe_raw[:, 1:2, :, :])
            v = torch.sigmoid(safe_raw[:, 2:3, :, :])
            out = hsv_to_rgb(torch.cat([h, s, v], dim=1))
        else:  # "picbreeder_hsv"
            h = safe_raw[:, 0:1, :, :] % 1.0
            s = safe_raw[:, 1:2, :, :].clamp(0.0, 1.0)
            v = safe_raw[:, 2:3, :, :].abs().clamp(0.0, 1.0)
            out = hsv_to_rgb(torch.cat([h, s, v], dim=1))
        return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

    @torch.no_grad()
    def render_single_reference(
        self,
        genome: Genome,
        render_size: int | None = None,
    ) -> torch.Tensor:
        """Unbatched node-by-node topological reference evaluator for unit testing."""
        act_fns = get_activation_fns(self.cfg.activation_preset)
        size = self.cfg.render_size if render_size is None else render_size
        grid = self._get_grid(size)  # (P, 4)
        depths = genome.topological_depths()
        values: dict[int, torch.Tensor] = {}

        for idx, nid in enumerate(genome.input_ids()):
            values[nid] = grid[:, idx]

        incoming: dict[int, list[tuple[int, float]]] = {nid: [] for nid in genome.nodes}
        for c in genome.connections.values():
            if c.enabled and c.in_id in genome.nodes and c.out_id in genome.nodes:
                incoming[c.out_id].append((c.in_id, c.weight))

        max_d = max(depths.values(), default=0)
        for d in range(1, max_d + 1):
            for nid, ndepth in depths.items():
                if ndepth != d:
                    continue
                node = genome.nodes[nid]
                acc = torch.full((size * size,), node.bias, dtype=torch.float32, device=self.device)
                for src, w in incoming[nid]:
                    acc = acc + w * values[src]
                values[nid] = torch.nan_to_num(
                    act_fns[node.activation_id](acc), nan=0.0, posinf=1e6, neginf=-1e6
                )

        outs = torch.stack([values[oid] for oid in genome.output_ids()], dim=0)  # (3, P)
        raw_out = outs.reshape(1, self.cfg.num_outputs, size, size)
        return self._map_color(raw_out).squeeze(0)  # (3, H, W)

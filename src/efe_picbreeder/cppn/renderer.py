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

    Compiles a batch of heterogeneous NEAT genomes into depth-ordered ``(B, N_max, P)``
    state tensors with CPU-precomputed per-depth active genome/slot/activation plans so
    there are zero GPU->CPU synchronization stalls, minimal intermediate memory, and
    batched GEMMs ``torch.bmm(W_sub, state_sub)`` run strictly over active genomes and
    active destination nodes at each topological depth.
    """

    def __init__(self, cfg: CPPNConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        # Validate activation_preset eagerly so misconfigured presets fail fast
        get_activation_fns(cfg.activation_preset)
        self._grid_cache: dict[tuple[int, float], torch.Tensor] = {}
        self._grid_t_cache: dict[tuple[int, float], torch.Tensor] = {}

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

    def _get_grid_t(self, render_size: int) -> torch.Tensor:
        scale = float(self.cfg.radial_scale)
        key = (render_size, scale)
        if key not in self._grid_t_cache:
            self._grid_t_cache[key] = self._get_grid(render_size).transpose(0, 1).contiguous()
        return self._grid_t_cache[key]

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
        num_inputs = self.cfg.num_inputs
        num_outputs = self.cfg.num_outputs

        # 1. Compile depth-ordered topology metadata on CPU (zero GPU->CPU syncs during forward)
        depths_list = [g.topological_depths() for g in genomes]
        n_max = max(max(len(g.nodes) for g in genomes), num_inputs)
        l_max = max(max(d.values(), default=0) for d in depths_list)

        # Per-depth structures collected across the batch
        # depth_nodes[d][b_idx] = (slot_start, [(slot, act_id, bias), ...])
        depth_nodes: list[dict[int, tuple[int, list[tuple[int, int, float]]]]] = [
            {} for _ in range(l_max)
        ]
        # depth_edges[d][b_idx] = [(dst_local_j, src_slot, weight), ...]
        depth_edges: list[dict[int, list[tuple[int, int, float]]]] = [
            {} for _ in range(l_max)
        ]
        out_flat_indices_list: list[int] = []

        for b_idx, (genome, depths) in enumerate(zip(genomes, depths_list)):
            inputs = genome.input_ids()
            id_to_slot: dict[int, int] = {nid: slot for slot, nid in enumerate(inputs)}

            by_depth: dict[int, list[int]] = {}
            for nid in sorted(genome.nodes.keys()):
                node = genome.nodes[nid]
                if node.kind != NodeKind.INPUT:
                    d = depths[nid]
                    if d >= 1:
                        by_depth.setdefault(d, []).append(nid)

            next_slot = len(inputs)
            slot_starts: dict[int, int] = {}
            for d in sorted(by_depth.keys()):
                slot_starts[d] = next_slot
                nids_d = by_depth[d]
                node_entries: list[tuple[int, int, float]] = []
                for nid in nids_d:
                    node = genome.nodes[nid]
                    id_to_slot[nid] = next_slot
                    node_entries.append((next_slot, node.activation_id, node.bias))
                    next_slot += 1
                depth_nodes[d - 1][b_idx] = (slot_starts[d], node_entries)

            for conn in genome.connections.values():
                if conn.enabled and conn.in_id in id_to_slot and conn.out_id in id_to_slot:
                    dst_d = depths[conn.out_id]
                    if dst_d >= 1:
                        dst_local = id_to_slot[conn.out_id] - slot_starts[dst_d]
                        depth_edges[dst_d - 1].setdefault(b_idx, []).append(
                            (dst_local, id_to_slot[conn.in_id], conn.weight)
                        )

            base_offset = b_idx * n_max
            for oid in genome.output_ids():
                out_flat_indices_list.append(base_offset + id_to_slot[oid])

        # Pack per-depth float (W_sub, bias_sub) and int64 index buffers for minimal H2D transfers
        float_chunks: list[torch.Tensor] = []
        float_offset = 0
        int_values: list[int] = []

        def _alloc_int_slice(vals: list[int]) -> tuple[int, int]:
            start = len(int_values)
            int_values.extend(vals)
            return start, len(int_values)

        # Reserve output indices first
        out_idx_slice = _alloc_int_slice(out_flat_indices_list)

        # Each plan entry:
        # (b_act, all_active, active_bs_slice, k_max, src_max, w_slice, bias_slice, act_groups)
        # where act_groups = [(act_id, src_idx_slice, dst_idx_slice, is_full_contiguous)]
        depth_plans: list[
            tuple[
                int,
                bool,
                tuple[int, int] | None,
                int,
                int,
                tuple[int, int] | None,
                tuple[int, int],
                list[tuple[int, tuple[int, int] | None, tuple[int, int], bool]],
            ]
        ] = []

        for d_idx in range(l_max):
            nodes_d = depth_nodes[d_idx]
            if not nodes_d:
                continue
            edges_d = depth_edges[d_idx]
            active_bs = sorted(nodes_d.keys())
            b_act = len(active_bs)
            all_active = b_act == batch_size
            active_bs_slice = None if all_active else _alloc_int_slice(active_bs)

            k_max = max(len(nodes_d[b][1]) for b in active_bs)
            max_src_slot = -1
            for b in active_bs:
                for _, src_slot, _ in edges_d.get(b, ()):
                    if src_slot > max_src_slot:
                        max_src_slot = src_slot
            src_max = max_src_slot + 1

            w_sub = (
                torch.zeros((b_act, k_max, src_max), dtype=torch.float32)
                if src_max > 0
                else None
            )
            bias_sub = torch.zeros((b_act, k_max, 1), dtype=torch.float32)
            act_src: list[list[int]] = [[] for _ in range(NUM_ACTIVATIONS)]
            act_dst: list[list[int]] = [[] for _ in range(NUM_ACTIVATIONS)]

            for i, b in enumerate(active_bs):
                _, node_entries = nodes_d[b]
                pre_row_base = i * k_max
                state_row_base = b * n_max
                for j, (dst_slot, aid, b_val) in enumerate(node_entries):
                    bias_sub[i, j, 0] = b_val
                    act_src[aid].append(pre_row_base + j)
                    act_dst[aid].append(state_row_base + dst_slot)
                if w_sub is not None:
                    for dst_local, src_slot, weight in edges_d.get(b, ()):
                        w_sub[i, dst_local, src_slot] += weight

            if w_sub is not None:
                w_numel = w_sub.numel()
                w_slice: tuple[int, int] | None = (float_offset, float_offset + w_numel)
                float_chunks.append(w_sub.reshape(-1))
                float_offset += w_numel
            else:
                w_slice = None

            b_numel = bias_sub.numel()
            bias_slice = (float_offset, float_offset + b_numel)
            float_chunks.append(bias_sub.reshape(-1))
            float_offset += b_numel

            total_pre_rows = b_act * k_max
            act_groups: list[tuple[int, tuple[int, int] | None, tuple[int, int], bool]] = []
            for a in range(NUM_ACTIVATIONS):
                if act_src[a]:
                    # Fast path when all rows of pre share one activation with no padding
                    is_full = (
                        len(act_src[a]) == total_pre_rows
                        and act_src[a][0] == 0
                        and act_src[a][-1] == total_pre_rows - 1
                    )
                    src_s = None if is_full else _alloc_int_slice(act_src[a])
                    dst_s = _alloc_int_slice(act_dst[a])
                    act_groups.append((a, src_s, dst_s, is_full))

            depth_plans.append(
                (b_act, all_active, active_bs_slice, k_max, src_max, w_slice, bias_slice, act_groups)
            )

        # Single batched transfer of float weights/biases and int64 indices to target device
        float_buf = (
            torch.cat(float_chunks, dim=0).to(self.device)
            if float_chunks
            else torch.empty(0, dtype=torch.float32, device=self.device)
        )
        int_buf = torch.tensor(int_values, dtype=torch.int64, device=self.device)

        # 2. Vectorized topological-layer forward pass in (B, N_max, P) layout
        act_fns = get_activation_fns(self.cfg.activation_preset)
        grid_t = self._get_grid_t(size)  # (4, P)
        state = torch.zeros((batch_size, n_max, num_pixels), dtype=torch.float32, device=self.device)
        state[:, :num_inputs, :] = grid_t[:num_inputs].unsqueeze(0)
        state_flat = state.view(batch_size * n_max, num_pixels)

        for b_act, all_active, active_bs_slice, k_max, src_max, w_slice, bias_slice, act_groups in depth_plans:
            bias_sub = float_buf[bias_slice[0] : bias_slice[1]].view(b_act, k_max, 1)
            if src_max > 0 and w_slice is not None:
                w_sub = float_buf[w_slice[0] : w_slice[1]].view(b_act, k_max, src_max)
                if all_active:
                    state_in = state[:, :src_max, :]
                else:
                    assert active_bs_slice is not None
                    active_bs_t = int_buf[active_bs_slice[0] : active_bs_slice[1]]
                    state_in = state[:, :src_max, :].index_select(0, active_bs_t)
                pre = torch.bmm(w_sub, state_in)
                pre.add_(bias_sub)
                pre_flat = pre.view(b_act * k_max, num_pixels)
            else:
                pre_flat = bias_sub.expand(b_act, k_max, num_pixels).reshape(b_act * k_max, num_pixels)

            for a, src_s, dst_s, is_full in act_groups:
                vals = pre_flat if is_full else pre_flat.index_select(0, int_buf[src_s[0] : src_s[1]])
                activated = torch.nan_to_num(
                    act_fns[a](vals), nan=0.0, posinf=1e6, neginf=-1e6
                )
                state_flat.index_copy_(0, int_buf[dst_s[0] : dst_s[1]], activated)

        # 3. Gather output channels -> (B, 3, H, W) in [0, 1]
        out_flat_idx = int_buf[out_idx_slice[0] : out_idx_slice[1]]
        raw_out = state_flat.index_select(0, out_flat_idx).view(batch_size, num_outputs, size, size)
        return self._map_color(raw_out)

    @torch.no_grad()
    def render_weight_batch(
        self,
        genome: Genome,
        weights_batch: torch.Tensor,
        render_size: int | None = None,
    ) -> torch.Tensor:
        """Render ``S`` weight variants of a single genome topology in one batched pass.

        Compiles the genome DAG topology once (zero ``genome.clone()``, single topological
        sort) and evaluates all ``S`` weight configurations simultaneously.

        Args:
            genome: Source CPPN genome (not mutated).
            weights_batch: ``(S, E)`` float tensor of weight vectors aligned to
                ``sorted(genome.enabled_connections(), key=lambda c: c.innovation_id)``.
            render_size: Optional spatial render resolution (defaults to
                ``self.cfg.render_size``).

        Returns:
            Rendered RGB images of shape ``(S, 3, H, W)`` in ``[0, 1]``.
        """
        if not isinstance(weights_batch, torch.Tensor) or weights_batch.ndim != 2:
            raise ValueError(
                f"weights_batch must be a 2D tensor of shape (S, E), got {type(weights_batch).__name__}"
                + (f" with shape {tuple(weights_batch.shape)}" if isinstance(weights_batch, torch.Tensor) else "")
            )
        batch_size = int(weights_batch.shape[0])
        if batch_size <= 0:
            raise ValueError("weights_batch must have at least 1 row (S >= 1).")

        enabled = sorted(genome.enabled_connections(), key=lambda c: c.innovation_id)
        num_enabled = len(enabled)
        if int(weights_batch.shape[1]) != num_enabled:
            raise ValueError(
                f"weights_batch has {int(weights_batch.shape[1])} columns, expected {num_enabled} "
                "matching sorted(genome.enabled_connections(), key=lambda c: c.innovation_id)."
            )

        size = self.cfg.render_size if render_size is None else render_size
        num_pixels = size * size
        num_inputs = self.cfg.num_inputs
        num_outputs = self.cfg.num_outputs

        # 1. Compile single shared genome topology ONCE
        depths = genome.topological_depths()
        inputs = genome.input_ids()
        id_to_slot: dict[int, int] = {nid: slot for slot, nid in enumerate(inputs)}

        by_depth: dict[int, list[int]] = {}
        for nid in sorted(genome.nodes.keys()):
            node = genome.nodes[nid]
            if node.kind != NodeKind.INPUT:
                d = depths[nid]
                if d >= 1:
                    by_depth.setdefault(d, []).append(nid)

        l_max = max(by_depth.keys(), default=0)
        next_slot = len(inputs)
        depth_slot_ranges: dict[int, tuple[int, int]] = {}
        depth_biases: dict[int, list[float]] = {}
        depth_act_groups: dict[int, list[tuple[int, list[int]]]] = {}

        for d in sorted(by_depth.keys()):
            nids_d = by_depth[d]
            slot_start = next_slot
            biases_d: list[float] = []
            act_locals: list[list[int]] = [[] for _ in range(NUM_ACTIVATIONS)]
            for local_j, nid in enumerate(nids_d):
                node = genome.nodes[nid]
                id_to_slot[nid] = next_slot
                biases_d.append(node.bias)
                act_locals[node.activation_id].append(local_j)
                next_slot += 1
            depth_slot_ranges[d] = (slot_start, next_slot)
            depth_biases[d] = biases_d
            depth_act_groups[d] = [(a, js) for a, js in enumerate(act_locals) if js]

        n_nodes = max(next_slot, num_inputs)

        # Group enabled edge indices by destination depth
        depth_edge_specs: dict[int, list[tuple[int, int, int]]] = {}
        for e_idx, conn in enumerate(enabled):
            if conn.in_id in id_to_slot and conn.out_id in id_to_slot:
                dst_d = depths[conn.out_id]
                if dst_d >= 1:
                    dst_local = id_to_slot[conn.out_id] - depth_slot_ranges[dst_d][0]
                    src_slot = id_to_slot[conn.in_id]
                    depth_edge_specs.setdefault(dst_d, []).append((e_idx, dst_local, src_slot))

        # Pack constant biases and index lists into single host->device transfers
        bias_values: list[float] = []
        int_values: list[int] = []

        def _alloc_int_slice(vals: list[int]) -> tuple[int, int]:
            start = len(int_values)
            int_values.extend(vals)
            return start, len(int_values)

        out_idx_slice = _alloc_int_slice([id_to_slot[oid] for oid in genome.output_ids()])

        # Per-depth execution plan:
        # (slot_start, slot_end, bias_slice, src_max, edge_e_slice, flat_dest_slice, act_plan)
        # where act_plan = [(act_id, local_js_or_slice, global_slice_or_none, mode)]
        # mode: 0 = full slice (len==1 group), 1 = single local index j, 2 = multi index_select/copy
        depth_plans: list[
            tuple[
                int,
                int,
                tuple[int, int],
                int,
                tuple[int, int] | None,
                tuple[int, int] | None,
                list[tuple[int, int | tuple[int, int], tuple[int, int] | None, int]],
            ]
        ] = []

        for d in range(1, l_max + 1):
            if d not in depth_slot_ranges:
                continue
            slot_start, slot_end = depth_slot_ranges[d]
            b_start = len(bias_values)
            bias_values.extend(depth_biases[d])
            bias_slice = (b_start, len(bias_values))

            edges_d = depth_edge_specs.get(d)
            if edges_d:
                src_max = max(src_slot for _, _, src_slot in edges_d) + 1
                edge_e_slice: tuple[int, int] | None = _alloc_int_slice(
                    [e_idx for e_idx, _, _ in edges_d]
                )
                flat_dest_slice: tuple[int, int] | None = _alloc_int_slice(
                    [dst_local * src_max + src_slot for _, dst_local, src_slot in edges_d]
                )
            else:
                src_max = 0
                edge_e_slice = None
                flat_dest_slice = None

            act_groups = depth_act_groups[d]
            act_plan: list[tuple[int, int | tuple[int, int], tuple[int, int] | None, int]] = []
            if len(act_groups) == 1:
                act_plan.append((act_groups[0][0], 0, None, 0))
            else:
                for a, local_js in act_groups:
                    if len(local_js) == 1:
                        act_plan.append((a, local_js[0], None, 1))
                    else:
                        loc_s = _alloc_int_slice(local_js)
                        glob_s = _alloc_int_slice([slot_start + j for j in local_js])
                        act_plan.append((a, loc_s, glob_s, 2))

            depth_plans.append(
                (slot_start, slot_end, bias_slice, src_max, edge_e_slice, flat_dest_slice, act_plan)
            )

        bias_buf = torch.tensor(bias_values, dtype=torch.float32, device=self.device)
        int_buf = torch.tensor(int_values, dtype=torch.int64, device=self.device)
        w_batch = weights_batch.to(device=self.device, dtype=torch.float32)
        act_fns = get_activation_fns(self.cfg.activation_preset)
        grid_t = self._get_grid_t(size)  # (4, P)

        state = torch.zeros((batch_size, n_nodes, num_pixels), dtype=torch.float32, device=self.device)
        state[:, :num_inputs, :] = grid_t[:num_inputs].unsqueeze(0)

        for slot_start, slot_end, bias_slice, src_max, edge_e_slice, flat_dest_slice, act_plan in depth_plans:
            k_d = slot_end - slot_start
            bias_d = bias_buf[bias_slice[0] : bias_slice[1]].view(1, k_d, 1)

            if src_max > 0 and edge_e_slice is not None and flat_dest_slice is not None:
                edge_e_idx = int_buf[edge_e_slice[0] : edge_e_slice[1]]
                flat_dest_idx = int_buf[flat_dest_slice[0] : flat_dest_slice[1]]
                w_d_flat = torch.zeros(
                    (batch_size, k_d * src_max), dtype=torch.float32, device=self.device
                )
                # Additive accumulation preserves exact duplicate-edge semantics
                w_d_flat.index_add_(1, flat_dest_idx, w_batch.index_select(1, edge_e_idx))
                w_d = w_d_flat.view(batch_size, k_d, src_max)
                pre = torch.bmm(w_d, state[:, :src_max, :])
                pre.add_(bias_d)
            else:
                pre = bias_d.expand(batch_size, k_d, num_pixels)

            for a, loc_info, glob_s, mode in act_plan:
                if mode == 0:
                    state[:, slot_start:slot_end, :] = torch.nan_to_num(
                        act_fns[a](pre), nan=0.0, posinf=1e6, neginf=-1e6
                    )
                elif mode == 1:
                    assert isinstance(loc_info, int)
                    gs = slot_start + loc_info
                    state[:, gs : gs + 1, :] = torch.nan_to_num(
                        act_fns[a](pre[:, loc_info : loc_info + 1, :]),
                        nan=0.0,
                        posinf=1e6,
                        neginf=-1e6,
                    )
                else:
                    assert isinstance(loc_info, tuple) and glob_s is not None
                    local_t = int_buf[loc_info[0] : loc_info[1]]
                    global_t = int_buf[glob_s[0] : glob_s[1]]
                    act_vals = torch.nan_to_num(
                        act_fns[a](pre.index_select(1, local_t)),
                        nan=0.0,
                        posinf=1e6,
                        neginf=-1e6,
                    )
                    state.index_copy_(1, global_t, act_vals)

        out_slots_t = int_buf[out_idx_slice[0] : out_idx_slice[1]]
        raw_out = state.index_select(1, out_slots_t).view(batch_size, num_outputs, size, size)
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

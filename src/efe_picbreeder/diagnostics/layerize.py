"""Phase 8 Kumar et al. (2025) Exact Protocol Alignment Diagnostics.

Implements lossless NEAT-to-dense-MLP layerization and exact UFR vs. FER controls
matching Kumar, Clune, Lehman & Stanley (2025, arXiv:2505.11581v2) Appendices B,
C, E, and F, plus dense-capacity masked fine-tuning forgetting (Lehman & Stanley
2026, arXiv:2611.11020v1):

  1. ``LayerizedCPPN`` (Appendix B, Fig. 11): Losslessly ports any feedforward
     NEAT ``Genome`` into a computationally identical dense sequential MLP with
     explicit identity pass-through neurons for skip connections and early
     outputs, tracking structural ``is_novel_mask`` per layer.
  2. ``train_layerized_sgd_twin`` (Appendix C): Re-initializes every dense weight
     matrix of the layerized MLP with LeCun normal (sigma = 1 / sqrt(fan_in)) and
     zero biases, training full-batch Adam MSE to high PSNR (> 38-42 dB).
  3. ``ReLUCPPN`` & ``train_relu_sgd_twin`` (Appendix E, Figs. 21-23): Standard
     ReLU-only dense MLP matched to the layerized depth and width, trained with
     full-batch Adam MSE to high PSNR (> 38-40 dB).
  4. ``run_layer_column_sweeps`` (Appendix F, Fig. 25): Basis-agnostic random
     weight-matrix column sweeps ``W_l[:, j] -> W_l[:, j] + delta * u`` along
     random unit vectors ``u in R^{out_dim}``, measuring DINOv2 Path Straightness,
     Mid-Sweep Spatial Jitter, Min Identity Retention, and Bilateral Symmetry
     Preservation.
  5. ``extract_layer_maps_and_pca`` (Figs. 5, 14, 15, 24): Extracts 2D hidden
     activation maps across all layers, computes layer-wise PCA projections,
     evaluates hidden-layer bilateral symmetry energy (raw neurons & PCA basis),
     and counts genuinely novel latent feature maps via ``|rho| > 0.98``
     correlation deduplication.
  6. ``run_layerized_masked_forgetting`` (Lehman & Stanley 2026 on matched dense
     MLP capacity): Fine-tunes any dense sequential CPPN strictly inside spatial
     mask ``M`` and measures In-Mask Adaptation MSE, Held-Out Forgetting MSE on
     ``~M``, and Full-Image DINOv2 Cosine Drift.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.cppn.activations import (
    ACTIVATION_NAME_TO_ID,
    get_activation_fns,
)
from efe_picbreeder.cppn.genome import Genome, NodeKind
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.ufr_tests import (
    make_masked_target_edit,
    make_spatial_mask,
)
from efe_picbreeder.diagnostics.twin_parity import compute_image_r2
from efe_picbreeder.diagnostics.weight_space import (
    compute_psnr,
    compute_sweep_metrics,
)
from efe_picbreeder.encoder.base import BaseEncoder


def _finite_mean(vals: Sequence[float]) -> float:
    """Return arithmetic mean of finite values, or ``nan`` when no finite values exist (VE-09)."""
    fin = [float(v) for v in vals if math.isfinite(v)]
    if not fin:
        return float("nan")
    return float(sum(fin) / len(fin))


def _mean_std(vals: Sequence[float], empty_val: float = 0.0) -> tuple[float, float]:
    fin = [float(v) for v in vals if math.isfinite(v)]
    n = len(fin)
    if n == 0:
        return float(empty_val), float(empty_val)
    m = sum(fin) / n
    if n > 1:
        var = sum((v - m) ** 2 for v in fin) / (n - 1)
    else:
        var = 0.0
    return float(m), float(math.sqrt(max(var, 0.0)))


def _map_bilateral_symmetry_energy(hmap: torch.Tensor, eps: float = 1e-6) -> float:
    """Variance-normalized bilateral symmetry energy E_sym for a 2D map ``(H, W)``."""
    h_flip = torch.flip(hmap, dims=[-1])
    var_h = float(hmap.var(unbiased=False).item())
    mse_sym = float((hmap - h_flip).pow(2).mean().item())
    return float(mse_sym / (var_h + eps))


def _rgb_bilateral_symmetry_energy(
    rgb: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[float, float]:
    r"""Return ``(sym_energy, raw_sym_mse)`` for an RGB image ``(3, H, W)``.

    The energy pools the channels,
    $E_{\text{sym}} = \sum_c \mathrm{MSE}(x_c, \tilde{x}_c) / (\sum_c \mathrm{Var}(x_c) + \epsilon)$,
    with $\tilde{x}$ the left-right mirror image. An unweighted mean of per-channel energies would
    score a constant (saturated) channel as perfectly symmetric and pull the image toward 0.
    """
    rgb_flip = torch.flip(rgb, dims=[-1])
    raw_mse = float((rgb - rgb_flip).pow(2).mean().item())
    mse_c = (rgb - rgb_flip).pow(2).flatten(1).mean(dim=1)  # (C,)
    var_c = rgb.flatten(1).var(dim=1, unbiased=False)  # (C,)
    return float(mse_c.sum().item() / (float(var_c.sum().item()) + eps)), raw_mse


# ---------------------------------------------------------------------------
# 1. Lossless NEAT-to-Dense-MLP Layerization (Kumar et al. 2025 Appendix B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerNeuronSpec:
    """Metadata describing one neuron slot in a layerized dense MLP."""

    neat_node_id: int
    is_novel: bool
    activation_id: int
    is_output: bool = False


class LayerizedCPPN(nn.Module):
    """Lossless dense sequential MLP equivalent of any feedforward NEAT ``Genome``.

    Ports a sparse NEAT DAG into ``L`` sequential dense layers
    ``h_l = sigma_l(W_l @ h_{l-1} + b_l)`` with per-neuron heterogeneous
    activations and explicit ``identity`` pass-through neurons for every skip
    connection (and every output node whose topological depth is ``< L``).

    Attributes:
        layers: ``nn.ModuleList`` of ``L`` dense ``nn.Linear(w_{l-1}, w_l)`` modules.
        layer_widths: ``[w_0, w_1, ..., w_L]`` where ``w_0 = num_inputs`` and
            ``w_L = num_outputs``.
        num_layers: Number of sequential linear layers ``L``.
        is_novel_mask: List of ``L`` boolean tensors of shape ``(w_l,)`` marking
            true NEAT nodes (``True``) vs. identity pass-throughs (``False``),
            matching Kumar et al. (2025) Fig. 11 green borders.
        layer_act_ids: List of ``L`` int64 tensors of shape ``(w_l,)`` giving
            per-neuron activation IDs for layers ``1 .. L``.
        layer_specs: Per-layer ``LayerNeuronSpec`` tuples for layers ``0 .. L``.
    """

    def __init__(
        self,
        genome: Genome | None,
        renderer: CPPNRenderer,
        *,
        _layer_widths: list[int] | None = None,
        _layer_act_ids: list[torch.Tensor] | None = None,
        _is_novel_mask: list[torch.Tensor] | None = None,
        _layer_specs: list[list[LayerNeuronSpec]] | None = None,
    ) -> None:
        super().__init__()
        self.renderer = renderer
        self.device = renderer.device
        self.activation_preset: str = getattr(renderer.cfg, "activation_preset", "default")
        self._act_fns = get_activation_fns(self.activation_preset)
        self.num_inputs: int = renderer.cfg.num_inputs
        self.num_outputs: int = renderer.cfg.num_outputs

        if genome is not None:
            (
                layer_widths,
                layers,
                layer_act_ids,
                is_novel_mask,
                layer_specs,
            ) = self._compile_from_genome(genome)
            self.layer_widths: list[int] = layer_widths
            self.layers: nn.ModuleList = layers
            self._layer_act_ids_list: list[torch.Tensor] = layer_act_ids
            self._is_novel_mask_list: list[torch.Tensor] = is_novel_mask
            self.layer_specs: list[list[LayerNeuronSpec]] = layer_specs
        else:
            if (
                _layer_widths is None
                or _layer_act_ids is None
                or _is_novel_mask is None
                or _layer_specs is None
            ):
                raise ValueError("Internal spec arguments must all be provided when genome is None.")
            self.layer_widths = list(_layer_widths)
            self.layers = nn.ModuleList(
                [
                    nn.Linear(self.layer_widths[i], self.layer_widths[i + 1], bias=True)
                    for i in range(len(self.layer_widths) - 1)
                ]
            )
            self._layer_act_ids_list = [t.clone() for t in _layer_act_ids]
            self._is_novel_mask_list = [t.clone() for t in _is_novel_mask]
            self.layer_specs = copy.deepcopy(_layer_specs)

        self.num_layers: int = len(self.layers)

        # Register per-layer activation groups, novel masks, and non-output masks as buffers
        self._layer_act_groups: list[list[tuple[int, str]]] = []
        self._layer_inv_perm_names: list[str | None] = []
        for idx in range(self.num_layers):
            aids = self._layer_act_ids_list[idx].to(dtype=torch.long)
            nov = self._is_novel_mask_list[idx].to(dtype=torch.bool)
            # VE-03: Track which slots in layer (idx + 1) belong to non-output nodes
            non_out = torch.tensor(
                [not spec.is_output for spec in self.layer_specs[idx + 1]],
                dtype=torch.bool,
            )
            self.register_buffer(f"_act_ids_{idx}", aids)
            self.register_buffer(f"_is_novel_{idx}", nov)
            self.register_buffer(f"_is_non_output_{idx}", non_out)

            unique_acts = sorted(set(aids.tolist()))
            if len(unique_acts) == 1:
                self._layer_act_groups.append([(unique_acts[0], "")])
                self._layer_inv_perm_names.append(None)
            else:
                groups: list[tuple[int, str]] = []
                all_idx: list[torch.Tensor] = []
                for g_i, a in enumerate(unique_acts):
                    idx_t = (aids == a).nonzero(as_tuple=True)[0].to(dtype=torch.long)
                    buf_name = f"_act_grp_{idx}_{g_i}"
                    self.register_buffer(buf_name, idx_t)
                    groups.append((a, buf_name))
                    all_idx.append(idx_t)
                perm = torch.cat(all_idx, dim=0)
                inv_perm = torch.argsort(perm).to(dtype=torch.long)
                inv_name = f"_act_inv_{idx}"
                self.register_buffer(inv_name, inv_perm)
                self._layer_act_groups.append(groups)
                self._layer_inv_perm_names.append(inv_name)

        self.to(self.device)

    @property
    def is_novel_mask(self) -> list[torch.Tensor]:
        """Per-layer boolean novel-neuron masks for layers ``1 .. L``."""
        return [getattr(self, f"_is_novel_{idx}") for idx in range(self.num_layers)]

    @property
    def hidden_is_non_output_masks(self) -> list[torch.Tensor]:
        """Per-layer boolean masks for hidden layers ``1 .. L-1`` excluding early outputs (VE-03)."""
        return [getattr(self, f"_is_non_output_{idx}") for idx in range(max(0, self.num_layers - 1))]

    @property
    def hidden_is_novel_masks(self) -> list[torch.Tensor]:
        """Per-layer boolean novel-neuron masks for hidden layers ``1 .. L-1`` (excluding early outputs)."""
        return [
            getattr(self, f"_is_novel_{idx}") & getattr(self, f"_is_non_output_{idx}")
            for idx in range(max(0, self.num_layers - 1))
        ]

    @property
    def layer_act_ids(self) -> list[torch.Tensor]:
        """Per-layer activation ID tensors for layers ``1 .. L``."""
        return [getattr(self, f"_act_ids_{idx}") for idx in range(self.num_layers)]

    def _compile_from_genome(
        self,
        genome: Genome,
    ) -> tuple[
        list[int],
        nn.ModuleList,
        list[torch.Tensor],
        list[torch.Tensor],
        list[list[LayerNeuronSpec]],
    ]:
        depths = genome.topological_depths()
        input_ids = genome.input_ids()
        output_ids = genome.output_ids()
        out_set = set(output_ids)
        identity_id = ACTIVATION_NAME_TO_ID["identity"]

        if len(input_ids) != self.num_inputs:
            raise ValueError(
                f"Genome has {len(input_ids)} inputs, expected {self.num_inputs}."
            )
        if len(output_ids) != self.num_outputs:
            raise ValueError(
                f"Genome has {len(output_ids)} outputs, expected {self.num_outputs}."
            )

        # Total depth L is the maximum depth among all output nodes (at least 1).
        # Any hidden node with depth >= L cannot have a directed path to any output.
        L = max((depths[oid] for oid in output_ids), default=1)
        L = max(1, int(L))

        included: set[int] = (
            set(input_ids)
            | out_set
            | {nid for nid in genome.hidden_ids() if depths[nid] < L}
        )

        in_edges: dict[int, list[tuple[int, float]]] = {nid: [] for nid in included}
        out_edges: dict[int, list[int]] = {nid: [] for nid in included}
        for conn in genome.enabled_connections():
            if conn.in_id in included and conn.out_id in included:
                in_edges[conn.out_id].append((conn.in_id, float(conn.weight)))
                out_edges[conn.in_id].append(conn.out_id)

        # Latest consumer depth d_max for every included node
        d_max: dict[int, int] = {}
        for nid in included:
            consumer_depths = [depths[v] for v in out_edges[nid]]
            d_max[nid] = max(consumer_depths, default=depths[nid])

        # Build Markovian neuron roster for every layer 0 .. L
        layer_specs: list[list[LayerNeuronSpec]] = []

        # Layer 0: coordinate inputs (x, y, d, b) in canonical sorted input_ids order
        layer_specs.append(
            [
                LayerNeuronSpec(neat_node_id=nid, is_novel=True, activation_id=identity_id)
                for nid in input_ids
            ]
        )

        # Hidden layers 1 .. L-1: real NEAT nodes born at depth l, followed by
        # identity pass-throughs for nodes born at depth < l still needed at > l
        # (including early outputs carried to layer L, explicitly tagged is_output=True).
        for l_idx in range(1, L):
            specs_l: list[LayerNeuronSpec] = []
            # Real NEAT nodes at depth l_idx (hidden nodes + any early output nodes)
            for nid in sorted(included):
                if depths[nid] == l_idx:
                    specs_l.append(
                        LayerNeuronSpec(
                            neat_node_id=nid,
                            is_novel=True,
                            activation_id=genome.nodes[nid].activation_id,
                            is_output=(nid in out_set),
                        )
                    )
            # Identity pass-throughs for skip connections and early outputs
            for nid in sorted(included):
                if depths[nid] < l_idx:
                    if (nid in out_set) or (l_idx < d_max[nid]):
                        specs_l.append(
                            LayerNeuronSpec(
                                neat_node_id=nid,
                                is_novel=False,
                                activation_id=identity_id,
                                is_output=(nid in out_set),
                            )
                        )
            layer_specs.append(specs_l)

        # Layer L (output layer): strictly the num_outputs output nodes in output_ids order
        final_specs: list[LayerNeuronSpec] = []
        for oid in output_ids:
            if depths[oid] == L:
                final_specs.append(
                    LayerNeuronSpec(
                        neat_node_id=oid,
                        is_novel=True,
                        activation_id=genome.nodes[oid].activation_id,
                        is_output=True,
                    )
                )
            else:
                # Output was already computed at depth < L; carry cleanly via identity
                final_specs.append(
                    LayerNeuronSpec(
                        neat_node_id=oid,
                        is_novel=False,
                        activation_id=identity_id,
                        is_output=True,
                    )
                )
        layer_specs.append(final_specs)

        layer_widths = [len(specs) for specs in layer_specs]
        layers = nn.ModuleList(
            [
                nn.Linear(layer_widths[i], layer_widths[i + 1], bias=True)
                for i in range(L)
            ]
        )
        layer_act_ids: list[torch.Tensor] = []
        is_novel_mask: list[torch.Tensor] = []

        with torch.no_grad():
            for l_idx in range(1, L + 1):
                prev_slot = {
                    spec.neat_node_id: slot
                    for slot, spec in enumerate(layer_specs[l_idx - 1])
                }
                w_out = layer_widths[l_idx]
                w_in = layer_widths[l_idx - 1]
                W = torch.zeros((w_out, w_in), dtype=torch.float32)
                b = torch.zeros((w_out,), dtype=torch.float32)
                aids: list[int] = []
                novs: list[bool] = []

                for j, spec in enumerate(layer_specs[l_idx]):
                    aids.append(spec.activation_id)
                    novs.append(spec.is_novel)
                    if spec.is_novel:
                        b[j] = float(genome.nodes[spec.neat_node_id].bias)
                        for src_id, wt in in_edges[spec.neat_node_id]:
                            if src_id not in prev_slot:
                                raise RuntimeError(
                                    f"Layerization error: node {src_id} missing in layer {l_idx - 1} "
                                    f"for consumer {spec.neat_node_id} at layer {l_idx}."
                                )
                            W[j, prev_slot[src_id]] += wt
                    else:
                        if spec.neat_node_id not in prev_slot:
                            raise RuntimeError(
                                f"Layerization error: pass-through source {spec.neat_node_id} "
                                f"missing in layer {l_idx - 1}."
                            )
                        W[j, prev_slot[spec.neat_node_id]] = 1.0
                        b[j] = 0.0

                layers[l_idx - 1].weight.copy_(W)
                layers[l_idx - 1].bias.copy_(b)
                layer_act_ids.append(torch.tensor(aids, dtype=torch.long))
                is_novel_mask.append(torch.tensor(novs, dtype=torch.bool))

        return layer_widths, layers, layer_act_ids, is_novel_mask, layer_specs

    def _apply_layer_activation(self, layer_idx: int, pre: torch.Tensor) -> torch.Tensor:
        groups = self._layer_act_groups[layer_idx]
        if len(groups) == 1:
            return self._act_fns[groups[0][0]](pre)
        parts = [
            self._act_fns[a](pre.index_select(1, getattr(self, buf_name)))
            for a, buf_name in groups
        ]
        inv_name = self._layer_inv_perm_names[layer_idx]
        assert inv_name is not None
        return torch.cat(parts, dim=1).index_select(1, getattr(self, inv_name))

    def _apply_layer_activation_inplace(self, layer_idx: int, pre: torch.Tensor) -> torch.Tensor:
        """No-grad in-place activation scatter skipping identity pass-through slots."""
        groups = self._layer_act_groups[layer_idx]
        if len(groups) == 1:
            aid = groups[0][0]
            if aid == ACTIVATION_NAME_TO_ID["identity"]:
                return pre
            return self._act_fns[aid](pre)
        id_aid = ACTIVATION_NAME_TO_ID["identity"]
        for a, buf_name in groups:
            if a == id_aid:
                continue
            idx = getattr(self, buf_name)
            pre.index_copy_(1, idx, self._act_fns[a](pre.index_select(1, idx)))
        return pre

    def forward_with_activations(
        self,
        render_size: int | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run forward pass returning ``(hidden_layer_maps, raw_out_map, rgb)``.

        Returns:
            - ``hidden_layer_maps``: list of ``L - 1`` tensors of shape ``(w_l, H, W)``
              for hidden layers ``l = 1 .. L - 1``.
            - ``raw_out_map``: tensor of shape ``(3, H, W)`` before color mapping.
            - ``rgb``: tensor of shape ``(1, 3, H, W)`` in ``[0, 1]``.
        """
        size = self.renderer.cfg.render_size if render_size is None else render_size
        h = self.renderer._get_grid(size)[:, : self.num_inputs]  # (H*W, num_inputs)

        hidden_maps: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            pre = layer(h)
            h = self._apply_layer_activation(idx, pre)
            if idx < self.num_layers - 1:
                hidden_maps.append(h.transpose(0, 1).reshape(h.shape[1], size, size))

        raw_out = h.transpose(0, 1).reshape(1, self.num_outputs, size, size)
        rgb = self.renderer._map_color(raw_out)
        return hidden_maps, raw_out.squeeze(0), rgb

    def forward(self, render_size: int | None = None) -> torch.Tensor:
        """Render the layerized dense MLP to an RGB image ``(1, 3, H, W)`` in ``[0, 1]``."""
        size = self.renderer.cfg.render_size if render_size is None else render_size
        h = self.renderer._get_grid(size)[:, : self.num_inputs]
        for idx, layer in enumerate(self.layers):
            h = self._apply_layer_activation(idx, layer(h))
        raw_out = h.transpose(0, 1).reshape(1, self.num_outputs, size, size)
        return self.renderer._map_color(raw_out)

    @torch.no_grad()
    def reinitialize_lecun(self, seed: int = 42) -> None:
        """Re-initialize every dense weight matrix with LeCun normal ``N(0, 1/sqrt(fan_in))`` and zero biases.

        After re-initialization every hidden unit is an ordinary trained unit: none is an identity
        pass-through or an early-output carrier any longer. The structural and non-output masks
        inherited from the evolved oracle are therefore reset to all ``True`` for the hidden layers, so
        that ``extract_layer_maps_and_pca`` audits every unit of a dense twin and not only the positions
        that happen to be structural in the evolved graph.
        """
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for layer in self.layers:
            assert isinstance(layer, nn.Linear)
            fan_in = int(layer.weight.shape[1])
            std = 1.0 / math.sqrt(max(1, fan_in))
            w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
            layer.weight.copy_(w.to(self.device))
            layer.bias.zero_()
        self.mark_all_hidden_units_trained()

    @torch.no_grad()
    def mark_all_hidden_units_trained(self) -> None:
        """Set the structural and non-output masks of every hidden layer to all ``True``.

        For a dense twin trained from a fresh initialization, no hidden unit is an identity
        pass-through or an early-output carrier, so the whole hidden layer is audited. Call this
        after ``load_state_dict`` of a twin saved before this reset existed: its stored buffers
        still hold the evolved oracle's masks.
        """
        for idx in range(max(0, self.num_layers - 1)):
            for name in (f"_is_novel_{idx}", f"_is_non_output_{idx}"):
                buf = getattr(self, name)
                buf.copy_(torch.ones_like(buf))

    def clone_model(self) -> LayerizedCPPN:
        """Return an independent deep copy of this ``LayerizedCPPN`` with identical weights."""
        cloned = LayerizedCPPN(
            genome=None,
            renderer=self.renderer,
            _layer_widths=self.layer_widths,
            _layer_act_ids=[t.detach().cpu() for t in self.layer_act_ids],
            _is_novel_mask=[t.detach().cpu() for t in self.is_novel_mask],
            _layer_specs=self.layer_specs,
        )
        with torch.no_grad():
            for dst, src in zip(cloned.layers, self.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        return cloned

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    @torch.no_grad()
    def verify_equivalence(
        self,
        genome: Genome,
        render_size: int | None = None,
        atol: float = 1e-5,
        strict: bool = True,
    ) -> float:
        """Verify numerical equivalence against ``CPPNRenderer.render_batch([genome])``."""
        ref = self.renderer.render_batch([genome], render_size=render_size)
        got = self.forward(render_size=render_size)
        max_diff = float((ref - got).abs().max().item())
        if strict and max_diff >= atol:
            raise AssertionError(
                f"LayerizedCPPN equivalence check failed: max_abs_diff={max_diff:.3e} >= {atol:.3e}"
            )
        return max_diff


@torch.no_grad()
def float32_render_sensitivity(
    genome: Genome,
    renderer: CPPNRenderer,
    render_size: int | None = None,
    num_draws: int = 3,
    rel_eps: float = 6e-8,
    seed: int = 0,
) -> float:
    r"""Float32 roundoff scale of ``renderer``'s output for ``genome``.

    Multiplies every connection weight and every non-input node bias by $(1 + \epsilon \xi)$ with
    $\xi \sim \mathcal{N}(0, 1)$ and
    $\epsilon$ about one float32 ulp ($2^{-24} \approx 6 \times 10^{-8}$), re-renders, and returns
    $\max_{\text{draws}} \lVert \hat{y}(w(1 + \epsilon \xi)) - \hat{y}(w) \rVert_\infty$. Two float32
    evaluations of the same network that differ only in summation order cannot be expected to agree
    more closely than this, so it is the reference against which a layerization gap is judged.
    """
    ref = renderer.render_batch([genome], render_size=render_size)
    gen = torch.Generator().manual_seed(int(seed))
    worst = 0.0
    for _ in range(max(1, int(num_draws))):
        gp = genome.clone()
        for c in gp.connections.values():
            c.weight = float(c.weight) * (1.0 + float(rel_eps) * float(torch.randn((), generator=gen)))
        for node in gp.nodes.values():
            if getattr(node, "kind", None) != NodeKind.INPUT:
                node.bias = float(node.bias) * (1.0 + float(rel_eps) * float(torch.randn((), generator=gen)))
        out = renderer.render_batch([gp], render_size=render_size)
        worst = max(worst, float((out - ref).abs().max().item()))
    return worst


# ---------------------------------------------------------------------------
# 2. Standard ReLU-Only Dense MLP Control (Kumar et al. 2025 Appendix E)
# ---------------------------------------------------------------------------


class ReLUCPPN(nn.Module):
    """Standard ReLU-only dense MLP matched to a layerized CPPN's depth and widths.

    Applies ``F.relu`` to all hidden layers ``1 .. L-1`` and a linear output layer
    ``L`` passed through ``renderer._map_color``, matching Kumar et al. (2025)
    Appendix E (Figs. 21-23).
    """

    def __init__(
        self,
        layer_widths: Sequence[int],
        renderer: CPPNRenderer,
        init_mode: str = "kaiming",
        seed: int = 42,
    ) -> None:
        super().__init__()
        widths = [int(w) for w in layer_widths]
        if len(widths) < 2:
            raise ValueError(f"layer_widths must have length >= 2, got {widths}.")
        if widths[0] != renderer.cfg.num_inputs or widths[-1] != renderer.cfg.num_outputs:
            raise ValueError(
                f"Expected widths[0]={renderer.cfg.num_inputs} and widths[-1]={renderer.cfg.num_outputs}, "
                f"got {widths}."
            )

        self.renderer = renderer
        self.device = renderer.device
        self.layer_widths: list[int] = widths
        self.num_inputs: int = renderer.cfg.num_inputs
        self.num_outputs: int = renderer.cfg.num_outputs
        self.layers: nn.ModuleList = nn.ModuleList(
            [nn.Linear(widths[i], widths[i + 1], bias=True) for i in range(len(widths) - 1)]
        )
        self.num_layers: int = len(self.layers)

        for idx, w in enumerate(widths[1:]):
            self.register_buffer(f"_is_novel_{idx}", torch.ones(w, dtype=torch.bool))

        self.to(self.device)
        self.reinitialize(seed=seed, init_mode=init_mode)

    @property
    def is_novel_mask(self) -> list[torch.Tensor]:
        return [getattr(self, f"_is_novel_{idx}") for idx in range(self.num_layers)]

    @property
    def hidden_is_novel_masks(self) -> list[torch.Tensor]:
        return [getattr(self, f"_is_novel_{idx}") for idx in range(max(0, self.num_layers - 1))]

    @torch.no_grad()
    def reinitialize(
        self,
        seed: int = 42,
        init_mode: str = "kaiming",
        hidden_bias_init: float = 0.0,
    ) -> None:
        """Re-initialize weights using Kaiming normal (``sqrt(2/fan_in)``) or LeCun normal (``1/sqrt(fan_in)``)."""
        if init_mode not in ("kaiming", "lecun"):
            raise ValueError(f"Unknown init_mode '{init_mode}'. Expected 'kaiming' or 'lecun'.")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, nn.Linear)
            fan_in = int(layer.weight.shape[1])
            is_hidden = idx < self.num_layers - 1
            if init_mode == "kaiming" and is_hidden:
                std = math.sqrt(2.0 / max(1, fan_in))
            else:
                std = 1.0 / math.sqrt(max(1, fan_in))
            w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
            layer.weight.copy_(w.to(self.device))
            if is_hidden and hidden_bias_init != 0.0:
                layer.bias.fill_(hidden_bias_init)
            else:
                layer.bias.zero_()

    def forward_with_activations(
        self,
        render_size: int | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Run forward pass returning ``(hidden_layer_maps, raw_out_map, rgb)``."""
        size = self.renderer.cfg.render_size if render_size is None else render_size
        h = self.renderer._get_grid(size)[:, : self.num_inputs]
        hidden_maps: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = F.relu(h)
                hidden_maps.append(h.transpose(0, 1).reshape(h.shape[1], size, size))
        raw_out = h.transpose(0, 1).reshape(1, self.num_outputs, size, size)
        rgb = self.renderer._map_color(raw_out)
        return hidden_maps, raw_out.squeeze(0), rgb

    def forward(self, render_size: int | None = None) -> torch.Tensor:
        """Render the ReLU MLP to an RGB image ``(1, 3, H, W)`` in ``[0, 1]``."""
        size = self.renderer.cfg.render_size if render_size is None else render_size
        h = self.renderer._get_grid(size)[:, : self.num_inputs]
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = F.relu(h)
        raw_out = h.transpose(0, 1).reshape(1, self.num_outputs, size, size)
        return self.renderer._map_color(raw_out)

    def clone_model(self) -> ReLUCPPN:
        """Return an independent deep copy of this ``ReLUCPPN`` with identical weights."""
        cloned = ReLUCPPN(
            layer_widths=self.layer_widths,
            renderer=self.renderer,
            init_mode="kaiming",
            seed=0,
        )
        with torch.no_grad():
            for dst, src in zip(cloned.layers, self.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        return cloned

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. High-PSNR Dense SGD Twin & ReLU Control Training (Kumar App. C & E)
# ---------------------------------------------------------------------------


def _snapshot_parameters_on_device(
    params: list[nn.Parameter],
    buf: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Copy trainable parameters in-place on their resident device (no GPU->CPU sync or static buffer copies)."""
    if buf is None:
        return [p.detach().clone() for p in params]
    with torch.no_grad():
        for dst, src in zip(buf, params):
            dst.copy_(src.detach())
    return buf


def _restore_parameters_on_device(
    params: list[nn.Parameter],
    snapshot: list[torch.Tensor],
) -> None:
    """Restore trainable parameters in-place from an on-device parameter snapshot."""
    with torch.no_grad():
        for dst, src in zip(params, snapshot):
            dst.copy_(src)


EARLY_STOP_R2: float = 0.995


def early_stop_mse_threshold(target: torch.Tensor, early_stop_psnr: float, early_stop_mse: float, early_stop_r2: float = EARLY_STOP_R2) -> float:
    r"""Pixel error at which twin training may stop: $\min\big((1-R^2_{\text{stop}})\,\mathrm{Var}(y),\ \max(\epsilon, 10^{-P/10})\big)$."""
    absolute = max(float(early_stop_mse), 10.0 ** (-float(early_stop_psnr) / 10.0))
    relative = (1.0 - float(early_stop_r2)) * float(target.double().var(unbiased=False).item())
    return min(relative, absolute) if relative > 0.0 else absolute


def _train_dense_cppn_fullbatch(
    make_fresh_model: Any,
    target_img: torch.Tensor,
    render_size: int,
    steps: int,
    lr: float,
    seed: int,
    target_psnr: float,
    early_stop_psnr: float,
    early_stop_mse: float,
    max_restarts: int,
    grad_clip_norm: float,
    eta_min_ratio: float = 0.02,
    polish_steps: int = 0,
    early_stop_r2: float = EARLY_STOP_R2,
) -> tuple[nn.Module, dict[str, Any]]:
    r"""Shared full-batch Adam + cosine decay trainer with early stopping, restarts, and optional warm polish.

    Training stops early only when the pixel error meets both bars: the absolute one,
    $\max(\text{early\_stop\_mse}, 10^{-\text{early\_stop\_psnr}/10})$, and the relative one,
    $(1-\text{early\_stop\_r2})\,\mathrm{Var}(\text{target})$. The absolute bar alone stops too soon on a picture of
    low variance: 42 dB is $R^2 = 0.99$ at a variance of 0.0063 and less below it.

    The info dict reports ``psnr`` and pixel ``r2`` of the returned model, both computed from the same
    reconstruction, for the twin-fit record in :mod:`efe_picbreeder.diagnostics.twin_parity`.
    """
    best_psnr = -float("inf")
    best_r2 = -float("inf")
    best_mse = float("inf")
    best_model: nn.Module | None = None
    best_history: list[float] = []
    best_steps_run = 0
    restarts_used = 0
    mse_stop_thresh = early_stop_mse_threshold(target_img, early_stop_psnr, early_stop_mse, early_stop_r2)

    def _run_opt_phase(
        model: nn.Module,
        phase_steps: int,
        phase_lr: float,
        phase_eta_ratio: float,
    ) -> tuple[float, float, float, list[float], int]:
        params = list(model.parameters())
        optimizer = torch.optim.Adam(params, lr=phase_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, phase_steps),
            eta_min=phase_lr * phase_eta_ratio,
        )
        run_best_loss = float("inf")
        run_best_params: list[torch.Tensor] | None = None
        history: list[float] = []
        steps_run = 0
        log_interval = max(1, phase_steps // 30)

        for step in range(phase_steps):
            steps_run = step + 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(render_size=render_size)
            loss = F.mse_loss(pred, target_img)
            loss_val = float(loss.item())

            if loss_val < run_best_loss:
                run_best_loss = loss_val
                run_best_params = _snapshot_parameters_on_device(params, run_best_params)

            if step % log_interval == 0 or step == phase_steps - 1 or loss_val <= mse_stop_thresh:
                history.append(loss_val)

            if loss_val <= mse_stop_thresh:
                break

            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip_norm)
            optimizer.step()
            scheduler.step()

        if run_best_params is not None:
            _restore_parameters_on_device(params, run_best_params)

        with torch.no_grad():
            recon = model(render_size=render_size)
            mse = float(F.mse_loss(recon, target_img).item())
            psnr = compute_psnr(recon, target_img)
            r2 = compute_image_r2(recon, target_img)
        return psnr, r2, mse, history, steps_run

    for restart in range(max(1, max_restarts)):
        restarts_used = restart + 1
        model: nn.Module = make_fresh_model(seed + restart * 997)
        psnr, r2, mse, history, steps_run = _run_opt_phase(model, steps, lr, eta_min_ratio)

        if psnr > best_psnr:
            best_psnr = psnr
            best_r2 = r2
            best_mse = mse
            best_model = model
            best_history = history
            best_steps_run = steps_run

        if best_psnr >= target_psnr:
            break

    # Optional warm continuation polish on the best model if still below target_psnr
    if best_model is not None and polish_steps > 0 and best_psnr < target_psnr:
        p_psnr, p_r2, p_mse, p_hist, p_steps = _run_opt_phase(
            best_model,
            phase_steps=polish_steps,
            phase_lr=lr * 0.65,
            phase_eta_ratio=0.01,
        )
        best_steps_run += p_steps
        best_history = best_history + p_hist
        if p_psnr > best_psnr:
            best_psnr = p_psnr
            best_r2 = p_r2
            best_mse = p_mse

    assert best_model is not None
    return best_model, {
        "psnr": float(best_psnr),
        "r2": float(best_r2),
        "mse": float(best_mse),
        "steps_max": int(steps),
        "steps_run": int(best_steps_run),
        "restarts_used": int(restarts_used),
        "lr": float(lr),
        "loss_history": best_history,
        "num_parameters": sum(int(p.numel()) for p in best_model.parameters()),
    }


def train_layerized_sgd_twin(
    genome: Genome,
    renderer: CPPNRenderer,
    steps: int = 6000,
    lr: float = 3e-3,
    render_size: int | None = None,
    seed: int = 42,
    target_psnr: float = 38.0,
    early_stop_psnr: float = 42.0,
    early_stop_mse: float = 6e-5,
    max_restarts: int = 3,
    grad_clip_norm: float = 5.0,
    polish_steps: int = 0,
    early_stop_r2: float = EARLY_STOP_R2,
) -> tuple[LayerizedCPPN, dict[str, Any]]:
    """Train a LeCun-initialized dense ``LayerizedCPPN`` SGD twin (Kumar App. C).

    Clones the exact ``LayerizedCPPN`` dense MLP architecture of ``genome``,
    re-initializes every dense weight matrix ``W_l`` with LeCun normal
    (``sigma = 1 / sqrt(fan_in)``) and zero biases, and trains full-batch pixel
    MSE with Adam + cosine decay until the early-stop bars on PSNR or MSE and on $R^2$ are met, or ``steps``.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    template = LayerizedCPPN(genome, renderer)
    with torch.no_grad():
        target_img = renderer.render_batch([genome], render_size=size).detach()

    def _make_fresh(run_seed: int) -> LayerizedCPPN:
        m = template.clone_model()
        m.reinitialize_lecun(seed=run_seed)
        return m

    model, info = _train_dense_cppn_fullbatch(
        make_fresh_model=_make_fresh,
        target_img=target_img,
        render_size=size,
        steps=steps,
        lr=lr,
        seed=seed,
        target_psnr=target_psnr,
        early_stop_psnr=early_stop_psnr,
        early_stop_mse=early_stop_mse,
        max_restarts=max_restarts,
        grad_clip_norm=grad_clip_norm,
        polish_steps=polish_steps,
        early_stop_r2=early_stop_r2,
    )
    assert isinstance(model, LayerizedCPPN)
    info["layer_widths"] = list(model.layer_widths)
    info["init"] = "lecun_normal"
    return model, info


def train_relu_sgd_twin(
    genome: Genome,
    renderer: CPPNRenderer,
    layer_widths: Sequence[int] | None = None,
    steps: int = 6000,
    lr: float = 3e-3,
    render_size: int | None = None,
    seed: int = 42,
    target_psnr: float = 38.0,
    early_stop_psnr: float = 42.0,
    early_stop_mse: float = 6e-5,
    max_restarts: int = 3,
    init_mode: str = "kaiming",
    hidden_bias_init: float = 0.01,
    grad_clip_norm: float = 5.0,
    polish_steps: int = 0,
    early_stop_r2: float = EARLY_STOP_R2,
) -> tuple[ReLUCPPN, dict[str, Any]]:
    """Train a matched-depth, matched-width ReLU-only dense MLP control (Kumar App. E).

    Uses ``F.relu`` on all hidden layers and a linear output layer passed through
    ``renderer._map_color``. Automatically resamples initial weights before
    optimization if a narrow deep ReLU initialization is dead-at-init.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    if layer_widths is None:
        widths = LayerizedCPPN(genome, renderer).layer_widths
    else:
        widths = [int(w) for w in layer_widths]

    with torch.no_grad():
        target_img = renderer.render_batch([genome], render_size=size).detach()

    def _make_fresh(run_seed: int) -> ReLUCPPN:
        m = ReLUCPPN(layer_widths=widths, renderer=renderer, init_mode=init_mode, seed=run_seed)
        # Ensure deep narrow ReLU networks do not start dead (zero spatial variance)
        for attempt in range(12):
            m.reinitialize(
                seed=run_seed + attempt * 37,
                init_mode=init_mode,
                hidden_bias_init=hidden_bias_init,
            )
            with torch.no_grad():
                h_maps, raw_out, _ = m.forward_with_activations(render_size=min(size, 32))
                last_h = h_maps[-1] if h_maps else raw_out
                if float(last_h.std().item()) > 1e-4 and float(raw_out.std().item()) > 1e-4:
                    break
        return m

    model, info = _train_dense_cppn_fullbatch(
        make_fresh_model=_make_fresh,
        target_img=target_img,
        render_size=size,
        steps=steps,
        lr=lr,
        seed=seed,
        target_psnr=target_psnr,
        early_stop_psnr=early_stop_psnr,
        early_stop_mse=early_stop_mse,
        max_restarts=max_restarts,
        grad_clip_norm=grad_clip_norm,
        polish_steps=polish_steps,
        early_stop_r2=early_stop_r2,
    )
    assert isinstance(model, ReLUCPPN)
    info["layer_widths"] = list(model.layer_widths)
    info["init"] = f"{init_mode}_normal"
    return model, info


# ---------------------------------------------------------------------------
# 4. Basis-Agnostic Layer-Wise Random-Column Sweeps (Kumar App. F, Fig. 25)
# ---------------------------------------------------------------------------


@dataclass
class LayerColumnSweepMetrics:
    """Quantitative metrics for one random-column weight sweep in a dense layer.

    ``path_straightness`` is NaN for a sweep that moves no pixel (``is_active`` false): it has no path.
    """

    sweep_idx: int
    layer_idx: int
    col_idx: int
    out_dim: int
    semantic_range: float
    path_length: float
    path_straightness: float
    mid_sweep_jitter: float
    min_identity_retention: float
    mean_identity_retention: float
    base_sym_energy: float
    mean_sweep_sym_energy: float
    max_sweep_sym_energy: float
    sym_degradation: float
    sym_preservation: float
    mean_sweep_bilat_corr: float
    pixel_range: float
    is_active: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "sweep_idx": self.sweep_idx,
            "layer_idx": self.layer_idx,
            "col_idx": self.col_idx,
            "out_dim": self.out_dim,
            "semantic_range": self.semantic_range,
            "path_length": self.path_length,
            "path_straightness": self.path_straightness,
            "mid_sweep_jitter": self.mid_sweep_jitter,
            "min_identity_retention": self.min_identity_retention,
            "mean_identity_retention": self.mean_identity_retention,
            "base_sym_energy": self.base_sym_energy,
            "mean_sweep_sym_energy": self.mean_sweep_sym_energy,
            "max_sweep_sym_energy": self.max_sweep_sym_energy,
            "sym_degradation": self.sym_degradation,
            "sym_preservation": self.sym_preservation,
            "mean_sweep_bilat_corr": self.mean_sweep_bilat_corr,
            "pixel_range": self.pixel_range,
            "is_active": self.is_active,
        }


@dataclass
class LayerColumnSweepReport:
    """Aggregated basis-agnostic layer-wise random-column sweep report (Kumar App. F).

    ``mean_*`` and ``std_*`` run over all sweeps, as in every stored run. An inactive sweep enters them with
    full identity retention and with the straightness that the encoder's rounding gives it, zero if its frames
    are bit-identical. ``active_mean_*`` run over the ``num_active_sweeps`` sweeps that move the picture.
    """

    num_sweeps: int
    num_active_sweeps: int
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
    base_sym_energy: float
    mean_sweep_sym_energy: float
    std_sweep_sym_energy: float
    mean_sym_degradation: float
    mean_sym_preservation: float
    std_sym_preservation: float
    mean_sweep_bilat_corr: float
    active_mean_path_straightness: float
    active_mean_mid_sweep_jitter: float
    active_mean_min_identity_retention: float
    active_mean_sym_preservation: float
    active_mean_sweep_sym_energy: float
    per_sweep: list[LayerColumnSweepMetrics]
    sampled_specs: list[tuple[int, int, torch.Tensor]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_sweeps": self.num_sweeps,
            "num_active_sweeps": self.num_active_sweeps,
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
            "base_sym_energy": self.base_sym_energy,
            "mean_sweep_sym_energy": self.mean_sweep_sym_energy,
            "std_sweep_sym_energy": self.std_sweep_sym_energy,
            "mean_sym_degradation": self.mean_sym_degradation,
            "mean_sym_preservation": self.mean_sym_preservation,
            "std_sym_preservation": self.std_sym_preservation,
            "mean_sweep_bilat_corr": self.mean_sweep_bilat_corr,
            "active_mean_path_straightness": self.active_mean_path_straightness,
            "active_mean_mid_sweep_jitter": self.active_mean_mid_sweep_jitter,
            "active_mean_min_identity_retention": self.active_mean_min_identity_retention,
            "active_mean_sym_preservation": self.active_mean_sym_preservation,
            "active_mean_sweep_sym_energy": self.active_mean_sweep_sym_energy,
            "per_sweep": [s.to_dict() for s in self.per_sweep],
        }


def sample_layer_column_specs(
    layer_widths: Sequence[int],
    num_sweeps: int = 16,
    seed: int = 42,
) -> list[tuple[int, int, torch.Tensor]]:
    """Deterministically sample ``num_sweeps`` ``(layer_idx, col_idx, unit_vec_u)`` tuples.

    Because Layerized EFE, Layerized SGD, and ReLU MLP share identical
    ``layer_widths``, calling this with the same ``seed`` produces the exact same
    paired perturbations across all three models.
    """
    if num_sweeps < 1:
        raise ValueError("num_sweeps must be >= 1.")
    num_layers = len(layer_widths) - 1
    if num_layers < 1:
        raise ValueError("layer_widths must have at least 2 entries.")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_cols = sum(int(layer_widths[l]) for l in range(num_layers))
    chosen: set[tuple[int, int]] = set()
    specs: list[tuple[int, int, torch.Tensor]] = []

    while len(specs) < num_sweeps:
        layer_idx = int(torch.randint(0, num_layers, (1,), generator=gen).item())
        in_dim = int(layer_widths[layer_idx])
        out_dim = int(layer_widths[layer_idx + 1])
        col_idx = int(torch.randint(0, in_dim, (1,), generator=gen).item())
        key = (layer_idx, col_idx)
        if len(chosen) < total_cols and key in chosen:
            continue
        chosen.add(key)
        raw_u = torch.randn((out_dim,), generator=gen, dtype=torch.float32)
        norm_u = float(torch.linalg.norm(raw_u, ord=2).item())
        if norm_u <= 1e-12:
            raw_u = torch.zeros((out_dim,), dtype=torch.float32)
            raw_u[0] = 1.0
            norm_u = 1.0
        u = raw_u / norm_u
        specs.append((layer_idx, col_idx, u))

    return specs


@torch.no_grad()
def sweep_layer_column(
    model: LayerizedCPPN | ReLUCPPN,
    layer_idx: int,
    col_idx: int,
    direction: torch.Tensor,
    deltas: Sequence[float] | torch.Tensor,
    render_size: int | None = None,
    max_chunk_elements: int = 8_388_608,
) -> torch.Tensor:
    """Sweep column ``W_l[:, col_idx]`` along unit vector ``u in R^{out_dim}`` (non-mutating).

    Computes prefix layers ``0 .. layer_idx - 1`` ONCE (``B = 1``), then applies
    the perturbed column weights ``W_l[:, col_idx] + delta * u`` across all
    ``S = len(deltas)`` steps in a single batched pass through suffix layers
    ``layer_idx .. L - 1`` (chunked when ``S * P * max_width`` exceeds
    ``max_chunk_elements`` to keep peak memory bounded).

    Returns:
        Rendered sweep frames of shape ``(len(deltas), 3, H, W)`` in ``[0, 1]``.
    """
    num_layers = len(model.layers)
    if layer_idx < 0 or layer_idx >= num_layers:
        raise IndexError(f"layer_idx={layer_idx} out of range for {num_layers} layers.")
    is_layerized = isinstance(model, LayerizedCPPN)
    if not is_layerized and not isinstance(model, ReLUCPPN):
        raise TypeError(
            f"Unsupported model type {type(model).__name__}; expected LayerizedCPPN or ReLUCPPN."
        )

    layer = model.layers[layer_idx]
    assert isinstance(layer, nn.Linear)
    out_dim, in_dim = int(layer.weight.shape[0]), int(layer.weight.shape[1])
    if col_idx < 0 or col_idx >= in_dim:
        raise IndexError(f"col_idx={col_idx} out of range for layer {layer_idx} with in_dim={in_dim}.")

    u = direction.detach().float().reshape(-1)
    if u.numel() != out_dim:
        raise ValueError(f"direction length {u.numel()} does not match out_dim={out_dim}.")
    norm = float(torch.linalg.norm(u, ord=2).item())
    if norm <= 1e-12:
        raise ValueError("direction must have non-zero L2 norm.")
    dev = layer.weight.device
    dtype = layer.weight.dtype
    u = (u / norm).to(device=dev, dtype=dtype)

    if isinstance(deltas, torch.Tensor):
        delta_t = deltas.detach().reshape(-1).to(device=dev, dtype=dtype)
    else:
        delta_list = [float(d) for d in deltas]
        delta_t = torch.tensor(delta_list, device=dev, dtype=dtype)
    num_steps = int(delta_t.numel())
    if num_steps == 0:
        raise ValueError("deltas must be non-empty.")

    size = model.renderer.cfg.render_size if render_size is None else int(render_size)
    num_pixels = size * size

    # 1. Prefix pass ONCE (B = 1) through layers 0 .. layer_idx - 1
    h = model.renderer._get_grid(size)[:, : model.num_inputs]
    if h.device != dev or h.dtype != dtype:
        h = h.to(device=dev, dtype=dtype)
    for idx in range(layer_idx):
        pre_p = model.layers[idx](h)
        if is_layerized:
            h = model._apply_layer_activation_inplace(idx, pre_p)
        else:
            h = F.relu(pre_p)

    # 2. Batched perturbed pass through layers layer_idx .. L - 1 (chunked for bounded memory)
    max_suffix_width = max(int(model.layer_widths[i + 1]) for i in range(layer_idx, num_layers))
    elems_per_step = max(1, num_pixels * max_suffix_width)
    chunk_size = max(1, min(num_steps, int(max_chunk_elements) // elems_per_step))

    base_w = layer.weight.detach()  # (out_dim, in_dim)
    # VE-22: Rank-1 update F.linear(h, W, b) + delta * (h[:, col] @ u^T) avoids C full GEMMs
    base_pre = F.linear(h, base_w, layer.bias.detach())  # (P, out_dim)
    h_col_u = h[:, col_idx : col_idx + 1] * u.unsqueeze(0)  # (P, out_dim)

    frame_chunks: list[torch.Tensor] = []
    for start in range(0, num_steps, chunk_size):
        d_chunk = delta_t[start : start + chunk_size]  # (C,)
        c = int(d_chunk.numel())

        pre = base_pre.unsqueeze(0) + d_chunk.view(c, 1, 1) * h_col_u.unsqueeze(0)  # (C, P, out_dim)
        h_s = pre.reshape(c * num_pixels, out_dim)

        if is_layerized:
            h_s = model._apply_layer_activation_inplace(layer_idx, h_s)
        elif layer_idx < num_layers - 1:
            h_s = F.relu(h_s)

        for idx in range(layer_idx + 1, num_layers):
            h_s = model.layers[idx](h_s)
            if is_layerized:
                h_s = model._apply_layer_activation_inplace(idx, h_s)
            elif idx < num_layers - 1:
                h_s = F.relu(h_s)

        raw_out = (
            h_s.reshape(c, num_pixels, model.num_outputs)
            .transpose(1, 2)
            .reshape(c, model.num_outputs, size, size)
        )
        frame_chunks.append(model.renderer._map_color(raw_out).detach().cpu())

    if len(frame_chunks) == 1:
        return frame_chunks[0]
    return torch.cat(frame_chunks, dim=0)


def sweep_activity(
    frames: torch.Tensor,
    base_img: torch.Tensor,
    active_pixel_eps: float = 1e-5,
) -> tuple[float, bool]:
    """Mean pixel change between the end frames of a sweep, and whether any frame moves the picture.

    ``frames`` is ``(S, 3, H, W)`` and ``base_img`` the unswept picture ``(3, H, W)``. A sweep is inactive when
    its end frames differ, and every frame differs from the unswept picture, by at most ``active_pixel_eps`` in
    the mean. This holds for a column that carries an output fixed at zero or a unit without influence.
    """
    pixel_range = float((frames[-1] - frames[0]).abs().mean().item())
    # Also detect non-monotonic pixel excursions relative to base frame
    max_pix_diff = float((frames - base_img.unsqueeze(0)).abs().mean(dim=(1, 2, 3)).max().item())
    return pixel_range, bool(max(pixel_range, max_pix_diff) > active_pixel_eps)


@torch.no_grad()
def run_layer_column_sweeps(
    model: LayerizedCPPN | ReLUCPPN,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    num_sweeps: int = 16,
    deltas: Sequence[float] | torch.Tensor | None = None,
    render_size: int | None = None,
    jitter_views: int = 2,
    jitter_max_shift_px: float = 1.0,
    seed: int = 42,
    specs: list[tuple[int, int, torch.Tensor]] | None = None,
    active_pixel_eps: float = 1e-5,
) -> LayerColumnSweepReport:
    """Basis-agnostic layer-wise random-column sweeps (Kumar et al. 2025 App. F, Fig. 25).

    Selects ``R = num_sweeps`` random ``(layer_idx, col_idx)`` pairs from the dense
    weight matrices ``W_l`` and sweeps each column along a random unit vector
    ``u in R^{out_dim}``. Evaluates DINOv2 Path Straightness, Mid-Sweep Spatial
    Jitter, Min Identity Retention, and Bilateral Symmetry Preservation.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    if deltas is None:
        delta_t = torch.linspace(-1.5, 1.5, steps=17, dtype=torch.float32)
    elif isinstance(deltas, torch.Tensor):
        delta_t = deltas.detach().float().cpu()
    else:
        delta_t = torch.tensor(list(deltas), dtype=torch.float32)

    if delta_t.ndim != 1 or delta_t.shape[0] < 2:
        raise ValueError("deltas must be a 1D sequence of at least 2 offsets.")

    sampled = (
        specs
        if specs is not None
        else sample_layer_column_specs(model.layer_widths, num_sweeps=num_sweeps, seed=seed)
    )

    base_img = model(render_size=size).detach()  # (1, 3, H, W)
    base_img_cpu = base_img[0].cpu()
    base_sym_energy, _ = _rgb_bilateral_symmetry_energy(base_img_cpu)

    # Reuse base_img encoding & jitter_var for every delta == 0.0 slot across all sweeps
    zero_mask = delta_t == 0.0
    has_zero = bool(zero_mask.any().item())
    nonzero_idx = (~zero_mask).nonzero(as_tuple=True)[0]
    zero_idx = zero_mask.nonzero(as_tuple=True)[0]
    num_steps = int(delta_t.shape[0])

    if has_zero:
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
        z0 = F.normalize(base_emb_cpu.unsqueeze(0), p=2, dim=-1)[0]
    else:
        base_emb_cpu = None
        base_jit_cpu = None
        z0 = F.normalize(encoder.encode(base_img).detach().float().cpu(), p=2, dim=-1)[0]

    # Render all sweeps via prefix-cached batched column sweeps and batch encoder calls
    all_frames: list[torch.Tensor] = [
        sweep_layer_column(
            model=model,
            layer_idx=layer_idx,
            col_idx=col_idx,
            direction=u,
            deltas=delta_t,
            render_size=size,
        )
        for layer_idx, col_idx, u in sampled
    ]

    num_nonzero = int(nonzero_idx.numel())
    if num_nonzero > 0:
        nz_frames_all = torch.cat([fr.index_select(0, nonzero_idx) for fr in all_frames], dim=0)
        enc_chunk_size = 64
        nz_emb_parts: list[torch.Tensor] = []
        nz_jit_parts: list[torch.Tensor] = []
        has_jit = False
        for start in range(0, int(nz_frames_all.shape[0]), enc_chunk_size):
            batch_enc = encoder.encode_with_jitter(
                nz_frames_all[start : start + enc_chunk_size],
                num_views=jitter_views,
                max_shift_px=jitter_max_shift_px,
            )
            nz_emb_parts.append(batch_enc.embeddings.detach().float().cpu())
            if batch_enc.jitter_var is not None:
                has_jit = True
                nz_jit_parts.append(batch_enc.jitter_var.detach().float().cpu())
        nz_embs_all = torch.cat(nz_emb_parts, dim=0)
        nz_jits_all = torch.cat(nz_jit_parts, dim=0) if has_jit else None
    else:
        nz_embs_all = None
        nz_jits_all = None

    per_sweep: list[LayerColumnSweepMetrics] = []
    raw_straightness: list[float] = []  # with the ratios of inactive sweeps, for the mean over all sweeps
    for s_idx, ((layer_idx, col_idx, u), frames) in enumerate(zip(sampled, all_frames)):
        if has_zero:
            assert base_emb_cpu is not None
            embed_dim = int(base_emb_cpu.shape[-1])
            embs = torch.empty((num_steps, embed_dim), dtype=torch.float32)
            embs[zero_idx] = base_emb_cpu
            if num_nonzero > 0:
                assert nz_embs_all is not None
                embs[nonzero_idx] = nz_embs_all[s_idx * num_nonzero : (s_idx + 1) * num_nonzero]
            if base_jit_cpu is not None or nz_jits_all is not None:
                jits: torch.Tensor | None = torch.empty((num_steps,), dtype=torch.float32)
                assert base_jit_cpu is not None
                jits[zero_idx] = base_jit_cpu
                if num_nonzero > 0:
                    assert nz_jits_all is not None
                    jits[nonzero_idx] = nz_jits_all[s_idx * num_nonzero : (s_idx + 1) * num_nonzero]
            else:
                jits = None
        else:
            assert nz_embs_all is not None
            embs = nz_embs_all[s_idx * num_steps : (s_idx + 1) * num_steps]
            jits = (
                nz_jits_all[s_idx * num_steps : (s_idx + 1) * num_steps]
                if nz_jits_all is not None
                else None
            )

        m = compute_sweep_metrics(embs, jits)

        z_unit = F.normalize(embs, p=2, dim=-1)
        cos_to_base = (z_unit @ z0).clamp(-1.0, 1.0)
        min_id_ret = float(cos_to_base.min().item())
        mean_id_ret = float(cos_to_base.mean().item())
        pixel_range, is_active = sweep_activity(frames, base_img_cpu, active_pixel_eps)
        raw_straightness.append(m["path_straightness"])

        frame_syms = [
            base_sym_energy if bool(zero_mask[k].item()) else _rgb_bilateral_symmetry_energy(frames[k])[0]
            for k in range(frames.shape[0])
        ]
        mean_sym = sum(frame_syms) / len(frame_syms)
        max_sym = max(frame_syms)
        sym_degs = [max(0.0, es - base_sym_energy) for es in frame_syms]
        mean_sym_deg = sum(sym_degs) / len(sym_degs)
        sym_pres = float(math.exp(-mean_sym_deg))
        mean_bilat_corr = sum(max(-1.0, min(1.0, 1.0 - 0.5 * es)) for es in frame_syms) / len(frame_syms)

        per_sweep.append(
            LayerColumnSweepMetrics(
                sweep_idx=s_idx,
                layer_idx=int(layer_idx),
                col_idx=int(col_idx),
                out_dim=int(u.numel()),
                semantic_range=m["semantic_range"],
                path_length=m["path_length"],
                # The steps of an inactive sweep are rounding errors of the encoder, and so is their ratio.
                path_straightness=m["path_straightness"] if is_active else float("nan"),
                mid_sweep_jitter=m["mid_sweep_jitter"],
                min_identity_retention=min_id_ret,
                mean_identity_retention=mean_id_ret,
                base_sym_energy=float(base_sym_energy),
                mean_sweep_sym_energy=float(mean_sym),
                max_sweep_sym_energy=float(max_sym),
                sym_degradation=float(mean_sym_deg),
                sym_preservation=sym_pres,
                mean_sweep_bilat_corr=float(mean_bilat_corr),
                pixel_range=pixel_range,
                is_active=is_active,
            )
        )

    m_range, s_range = _mean_std([x.semantic_range for x in per_sweep])
    m_str, s_str = _mean_std(raw_straightness)
    m_jit, s_jit = _mean_std([x.mid_sweep_jitter for x in per_sweep])
    m_min_id, s_min_id = _mean_std([x.min_identity_retention for x in per_sweep])
    m_avg_id, _ = _mean_std([x.mean_identity_retention for x in per_sweep])
    m_sym, s_sym = _mean_std([x.mean_sweep_sym_energy for x in per_sweep])
    m_sdeg, _ = _mean_std([x.sym_degradation for x in per_sweep])
    m_spres, s_spres = _mean_std([x.sym_preservation for x in per_sweep])
    m_bcorr, _ = _mean_std([x.mean_sweep_bilat_corr for x in per_sweep])
    active_sweeps = [x for x in per_sweep if x.is_active]
    n_active = len(active_sweeps)
    act_str, _ = _mean_std([x.path_straightness for x in active_sweeps], empty_val=float("nan"))
    act_jit, _ = _mean_std([x.mid_sweep_jitter for x in active_sweeps], empty_val=float("nan"))
    act_id, _ = _mean_std([x.min_identity_retention for x in active_sweeps], empty_val=float("nan"))
    act_spres, _ = _mean_std([x.sym_preservation for x in active_sweeps], empty_val=float("nan"))
    act_sym, _ = _mean_std([x.mean_sweep_sym_energy for x in active_sweeps], empty_val=float("nan"))

    return LayerColumnSweepReport(
        num_sweeps=len(per_sweep),
        num_active_sweeps=n_active,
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
        base_sym_energy=float(base_sym_energy),
        mean_sweep_sym_energy=m_sym,
        std_sweep_sym_energy=s_sym,
        mean_sym_degradation=m_sdeg,
        mean_sym_preservation=m_spres,
        std_sym_preservation=s_spres,
        mean_sweep_bilat_corr=m_bcorr,
        active_mean_path_straightness=act_str,
        active_mean_mid_sweep_jitter=act_jit,
        active_mean_min_identity_retention=act_id,
        active_mean_sym_preservation=act_spres,
        active_mean_sweep_sym_energy=act_sym,
        per_sweep=per_sweep,
        sampled_specs=sampled,
    )


# ---------------------------------------------------------------------------
# 5. Hidden Activation Maps, Layer-Wise PCA & Novel Map Counting (Kumar Figs 5, 24)
# ---------------------------------------------------------------------------


@dataclass
class LayerMapsAndPCAReport:
    """Layer-wise activation maps, PCA projections, bilateral symmetry, and novel map counts."""

    layer_widths: list[int]
    num_hidden_layers: int
    total_hidden_neurons: int
    num_active_hidden_neurons: int
    num_structural_novel: int
    num_novel_maps: int
    novel_map_fraction: float
    num_novel_pca_maps: int
    corr_threshold: float
    raw_hidden_sym_energy: float
    raw_active_hidden_sym_energy: float
    raw_novel_hidden_sym_energy: float
    pca_active_hidden_sym_energy: float
    pca_weighted_hidden_sym_energy: float
    output_sym_energy: float
    output_raw_sym_mse: float
    per_layer_raw_sym: list[float]
    per_layer_pca_sym: list[float]
    per_layer_novel_counts: list[int]
    per_layer_explained_var_ratio: list[list[float]]
    # Heavy 2D tensors kept off JSON serialization
    input_maps: torch.Tensor = field(repr=False)
    raw_layer_maps: list[torch.Tensor] = field(repr=False)
    pca_layer_maps: list[torch.Tensor] = field(repr=False)
    structural_novel_masks: list[torch.Tensor] = field(repr=False)
    empirical_novel_masks: list[torch.Tensor] = field(repr=False)
    output_raw_maps: torch.Tensor = field(repr=False)
    rgb_image: torch.Tensor = field(repr=False)
    all_slot_total_hidden_neurons: int = 0
    all_slot_raw_hidden_sym_energy: float = float("nan")
    # Novel maps per live (non-constant) audited unit. Dead units are constant and never novel, so a
    # fraction over all units falls as a network gains dead width; this one compares across widths.
    # Both parts count the units with variance above ``active_var_eps``; NaN when there is none.
    novel_map_fraction_active: float = float("nan")
    num_novel_live_maps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_widths": self.layer_widths,
            "num_hidden_layers": self.num_hidden_layers,
            "total_hidden_neurons": self.total_hidden_neurons,
            "all_slot_total_hidden_neurons": self.all_slot_total_hidden_neurons,
            "num_active_hidden_neurons": self.num_active_hidden_neurons,
            "num_structural_novel": self.num_structural_novel,
            "num_novel_maps": self.num_novel_maps,
            "novel_map_fraction": self.novel_map_fraction,
            "novel_map_fraction_active": self.novel_map_fraction_active,
            "num_novel_live_maps": self.num_novel_live_maps,
            "num_novel_pca_maps": self.num_novel_pca_maps,
            "corr_threshold": self.corr_threshold,
            "raw_hidden_sym_energy": self.raw_hidden_sym_energy,
            "all_slot_raw_hidden_sym_energy": self.all_slot_raw_hidden_sym_energy,
            "raw_active_hidden_sym_energy": self.raw_active_hidden_sym_energy,
            "raw_novel_hidden_sym_energy": self.raw_novel_hidden_sym_energy,
            "pca_active_hidden_sym_energy": self.pca_active_hidden_sym_energy,
            "pca_weighted_hidden_sym_energy": self.pca_weighted_hidden_sym_energy,
            "output_sym_energy": self.output_sym_energy,
            "output_raw_sym_mse": self.output_raw_sym_mse,
            "per_layer_raw_sym": self.per_layer_raw_sym,
            "per_layer_pca_sym": self.per_layer_pca_sym,
            "per_layer_novel_counts": self.per_layer_novel_counts,
            "per_layer_explained_var_ratio": self.per_layer_explained_var_ratio,
        }


def _deduplicate_novel_maps(
    layer_maps: list[torch.Tensor],
    seed_input_maps: torch.Tensor,
    corr_threshold: float = 0.98,
    const_std_eps: float = 1e-4,
) -> tuple[int, list[torch.Tensor], list[int]]:
    """Count genuinely novel non-constant hidden maps across layers (``|rho| <= corr_threshold``).

    Seeds the seen-map bank with non-constant coordinate inputs ``(x, y, d)`` so
    identity pass-through copies of inputs or earlier hidden neurons are excluded,
    matching Kumar et al. (2025) Fig. 5a / Fig. 11 green borders.
    """
    max_k = int(seed_input_maps.shape[0]) + sum(int(lmap.shape[0]) for lmap in layer_maps)
    if seed_input_maps.shape[0] > 0:
        num_pixels = int(seed_input_maps[0].numel())
        buf_device = seed_input_maps.device
    else:
        num_pixels = 0
        buf_device = torch.device("cpu")
        for lmap in layer_maps:
            if lmap.shape[0] > 0:
                num_pixels = int(lmap[0].numel())
                buf_device = lmap.device
                break

    seen_buf = torch.empty((max_k, num_pixels), dtype=torch.float32, device=buf_device)
    num_seen = 0

    def _normalize_vec(m: torch.Tensor) -> torch.Tensor | None:
        v = m.reshape(-1).float()
        std = float(v.std(unbiased=False).item())
        if std <= const_std_eps:
            return None
        vc = v - v.mean()
        nrm = float(torch.linalg.norm(vc, ord=2).item())
        if nrm <= 1e-12:
            return None
        return vc / nrm

    for idx in range(seed_input_maps.shape[0]):
        nv = _normalize_vec(seed_input_maps[idx])
        if nv is not None:
            seen_buf[num_seen].copy_(nv)
            num_seen += 1

    novel_masks: list[torch.Tensor] = []
    per_layer_counts: list[int] = []
    total_novel = 0

    for lmap in layer_maps:
        w_l = int(lmap.shape[0])
        mask_l = torch.zeros(w_l, dtype=torch.bool)
        count_l = 0
        for j in range(w_l):
            nv = _normalize_vec(lmap[j])
            if nv is None:
                continue
            if num_seen > 0:
                max_abs_rho = float((seen_buf[:num_seen] @ nv).abs().max().item())
            else:
                max_abs_rho = 0.0
            if max_abs_rho <= corr_threshold:
                mask_l[j] = True
                seen_buf[num_seen].copy_(nv)
                num_seen += 1
                count_l += 1
                total_novel += 1
        novel_masks.append(mask_l)
        per_layer_counts.append(count_l)

    return total_novel, novel_masks, per_layer_counts


@torch.no_grad()
def extract_layer_maps_and_pca(
    model: LayerizedCPPN | ReLUCPPN,
    renderer: CPPNRenderer,
    render_size: int | None = None,
    corr_threshold: float = 0.98,
    const_std_eps: float = 1e-4,
    active_var_eps: float = 1e-6,
    eps: float = 1e-6,
) -> LayerMapsAndPCAReport:
    """Extract all hidden activation maps, layer-wise PCA, symmetry energy, and novel-map counts.

    Implements Kumar et al. (2025) Figs. 5, 14, 15, and Appendix F Fig. 24:
      - Projects each hidden layer's pixel-by-neuron matrix ``X in R^{P x w_l}``
        onto its orthonormal principal components ordered by descending explained
        variance.
      - Computes variance-normalized bilateral symmetry energy ``L_sym`` on both
        raw hidden neurons and PCA-transformed basis maps.
      - Counts genuinely novel non-constant latent feature maps across layers by
        deduplicating maps with ``|rho| > corr_threshold`` (default ``0.98``).
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    grid = renderer._get_grid(size)[:, : renderer.cfg.num_inputs].detach().float().cpu()
    input_maps = grid.transpose(0, 1).reshape(renderer.cfg.num_inputs, size, size)

    raw_hidden_dev, raw_out_dev, rgb_dev = model.forward_with_activations(render_size=size)
    raw_hidden_all = [m.detach().float().cpu() for m in raw_hidden_dev]

    # VE-03: Exclude early output nodes (and their pass-throughs) from hidden-layer diagnostics
    non_out_masks: list[torch.Tensor] | None = (
        [m.detach().cpu() for m in model.hidden_is_non_output_masks]
        if hasattr(model, "hidden_is_non_output_masks")
        else None
    )
    if non_out_masks is not None:
        raw_layer_maps = [m[mask] for m, mask in zip(raw_hidden_all, non_out_masks)]
        struct_masks = [
            m.detach().cpu()[mask].clone()
            for m, mask in zip(model.hidden_is_novel_masks, non_out_masks)
        ]
    else:
        raw_layer_maps = raw_hidden_all
        struct_masks = [m.detach().cpu().clone() for m in model.hidden_is_novel_masks]

    output_raw_maps = raw_out_dev.detach().float().cpu()
    rgb_image = rgb_dev.squeeze(0).detach().float().cpu()

    # B1: Restrict hidden symmetry, PCA, and denominator cleanly to genuine structural
    # hidden nodes (is_novel=True, excluding identity pass-through rows is_novel=False
    # as well as early output slots), while also preserving all_slot_* aggregates.
    struct_layer_maps = [lmap[smask] for lmap, smask in zip(raw_layer_maps, struct_masks)]
    all_slot_raw_syms: list[float] = []
    for lmap in raw_layer_maps:
        for j in range(int(lmap.shape[0])):
            all_slot_raw_syms.append(_map_bilateral_symmetry_energy(lmap[j], eps=eps))
    all_slot_total_hidden = sum(int(m.shape[0]) for m in raw_layer_maps)

    # Layer-wise PCA (Kumar App. F, Fig. 24) over genuine structural hidden nodes
    pca_layer_maps: list[torch.Tensor] = []
    per_layer_evr: list[list[float]] = []
    per_layer_raw_sym: list[float] = []
    per_layer_pca_sym: list[float] = []

    raw_all_syms: list[float] = []
    raw_active_syms: list[float] = []
    live_layer_maps: list[torch.Tensor] = []
    pca_active_syms: list[float] = []
    pca_layer_weighted_syms: list[float] = []

    num_pixels = size * size
    for lmap in struct_layer_maps:
        w_l = int(lmap.shape[0])
        if w_l == 0:
            per_layer_raw_sym.append(float("nan"))
            pca_layer_maps.append(torch.empty((0, size, size), dtype=torch.float32))
            per_layer_evr.append([])
            per_layer_pca_sym.append(float("nan"))
            continue

        # Raw neuron bilateral symmetry
        l_raw_syms: list[float] = []
        live_mask = torch.zeros(w_l, dtype=torch.bool)
        for j in range(w_l):
            hmap = lmap[j]
            var_h = float(hmap.var(unbiased=False).item())
            es = _map_bilateral_symmetry_energy(hmap, eps=eps)
            raw_all_syms.append(es)
            l_raw_syms.append(es)
            if var_h > active_var_eps:
                raw_active_syms.append(es)
                live_mask[j] = True
        live_layer_maps.append(lmap[live_mask])
        per_layer_raw_sym.append(_finite_mean(l_raw_syms))

        # Orthonormal PCA on centered (P, w_l) activations (VE-09: handle w_l > num_pixels)
        X = lmap.reshape(w_l, num_pixels).transpose(0, 1).double()  # (P, w_l)
        Xc = X - X.mean(dim=0, keepdim=True)
        U, S, _Vh = torch.linalg.svd(Xc, full_matrices=False)
        k_pc = int(S.shape[0])  # min(P, w_l)
        Z = (U * S.unsqueeze(0)).float()  # (P, k_pc)

        # Sign canonicalization for deterministic visualization
        if Z.numel() > 0:
            max_idx = Z.abs().argmax(dim=0)
            signs = torch.sign(Z[max_idx, torch.arange(Z.shape[1])])
            signs = torch.where(signs == 0.0, torch.ones_like(signs), signs)
            Z = Z * signs.unsqueeze(0)

        pca_maps_l = Z.transpose(0, 1).reshape(k_pc, size, size)
        pca_layer_maps.append(pca_maps_l)

        ev = (S.pow(2) / float(num_pixels)).float()
        ev_sum = float(ev.sum().item())
        if ev_sum > 1e-12:
            evr = (ev / ev_sum).tolist()
        else:
            evr = [0.0] * k_pc
        per_layer_evr.append([float(v) for v in evr])

        # PCA-basis bilateral symmetry (active components & variance-weighted)
        l_pca_active: list[float] = []
        l_weighted_num = 0.0
        l_weighted_den = 0.0
        for j in range(k_pc):
            pmap = pca_maps_l[j]
            var_p = float(pmap.var(unbiased=False).item())
            es_p = _map_bilateral_symmetry_energy(pmap, eps=eps)
            if var_p > active_var_eps:
                pca_active_syms.append(es_p)
                l_pca_active.append(es_p)
                l_weighted_num += var_p * es_p
                l_weighted_den += var_p
        per_layer_pca_sym.append(_finite_mean(l_pca_active))
        if l_weighted_den > 0.0:
            pca_layer_weighted_syms.append(l_weighted_num / l_weighted_den)

    # Novel latent feature maps via |rho| > corr_threshold clustering (structural nodes only)
    num_novel_maps, struct_emp_novel_masks, per_layer_novel_counts = _deduplicate_novel_maps(
        layer_maps=struct_layer_maps,
        seed_input_maps=input_maps,
        corr_threshold=corr_threshold,
        const_std_eps=const_std_eps,
    )
    # The live-unit fraction needs one liveness rule: ``const_std_eps`` also admits units whose variance lies
    # below ``active_var_eps``, which its denominator leaves out, so its numerator is counted among live units.
    num_novel_live_maps, _, _ = _deduplicate_novel_maps(
        layer_maps=live_layer_maps,
        seed_input_maps=input_maps,
        corr_threshold=corr_threshold,
        const_std_eps=const_std_eps,
    )
    # Scatter empirical novel masks back to raw_layer_maps shape for alignment with structural_novel_masks
    emp_novel_masks: list[torch.Tensor] = []
    for smask, s_nmask in zip(struct_masks, struct_emp_novel_masks):
        full_mask = torch.zeros_like(smask, dtype=torch.bool)
        if int(smask.sum().item()) > 0:
            full_mask[smask] = s_nmask
        emp_novel_masks.append(full_mask)

    num_novel_pca_maps, _, _ = _deduplicate_novel_maps(
        layer_maps=pca_layer_maps,
        seed_input_maps=input_maps,
        corr_threshold=corr_threshold,
        const_std_eps=const_std_eps,
    )

    raw_novel_syms: list[float] = []
    for lmap, nmask in zip(struct_layer_maps, struct_emp_novel_masks):
        for j in range(int(lmap.shape[0])):
            if bool(nmask[j].item()):
                raw_novel_syms.append(_map_bilateral_symmetry_energy(lmap[j], eps=eps))

    num_structural_novel = sum(int(m.sum().item()) for m in struct_masks)
    total_hidden = num_structural_novel
    out_sym, out_raw_mse = _rgb_bilateral_symmetry_energy(rgb_image, eps=eps)

    return LayerMapsAndPCAReport(
        layer_widths=list(model.layer_widths),
        num_hidden_layers=len(raw_layer_maps),
        total_hidden_neurons=total_hidden,
        num_active_hidden_neurons=len(raw_active_syms),
        num_structural_novel=num_structural_novel,
        num_novel_maps=num_novel_maps,
        novel_map_fraction=float(num_novel_maps / max(1, total_hidden)),
        novel_map_fraction_active=float(num_novel_live_maps / len(raw_active_syms)) if raw_active_syms else float("nan"),
        num_novel_live_maps=num_novel_live_maps,
        num_novel_pca_maps=num_novel_pca_maps,
        corr_threshold=float(corr_threshold),
        raw_hidden_sym_energy=_finite_mean(raw_all_syms),
        raw_active_hidden_sym_energy=_finite_mean(raw_active_syms),
        raw_novel_hidden_sym_energy=_finite_mean(raw_novel_syms),
        pca_active_hidden_sym_energy=_finite_mean(pca_active_syms),
        pca_weighted_hidden_sym_energy=_finite_mean(pca_layer_weighted_syms),
        output_sym_energy=out_sym,
        output_raw_sym_mse=out_raw_mse,
        per_layer_raw_sym=per_layer_raw_sym,
        per_layer_pca_sym=per_layer_pca_sym,
        per_layer_novel_counts=per_layer_novel_counts,
        per_layer_explained_var_ratio=per_layer_evr,
        input_maps=input_maps,
        raw_layer_maps=raw_layer_maps,
        pca_layer_maps=pca_layer_maps,
        structural_novel_masks=struct_masks,
        empirical_novel_masks=emp_novel_masks,
        output_raw_maps=output_raw_maps,
        rgb_image=rgb_image,
        all_slot_total_hidden_neurons=all_slot_total_hidden,
        all_slot_raw_hidden_sym_energy=_finite_mean(all_slot_raw_syms),
    )


# ---------------------------------------------------------------------------
# 6. Dense-Capacity Masked Fine-Tuning Catastrophic Forgetting Test
# ---------------------------------------------------------------------------


@dataclass
class LayerizedMaskedForgettingReport:
    """Results of masked fine-tuning forgetting on identical dense-MLP capacity."""

    mask_type: str
    edit_type: str
    steps: int
    lr: float
    num_parameters: int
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
    finetuned_model: LayerizedCPPN | ReLUCPPN | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mask_type": self.mask_type,
            "edit_type": self.edit_type,
            "steps": self.steps,
            "lr": self.lr,
            "num_parameters": self.num_parameters,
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


def run_layerized_masked_forgetting(
    model: LayerizedCPPN | ReLUCPPN,
    renderer: CPPNRenderer,
    encoder: BaseEncoder,
    mask_type: str = "right_half",
    edit_type: str = "warm_shift",
    steps: int = 150,
    lr: float = 3e-3,
    render_size: int | None = None,
    grad_clip_norm: float = 5.0,
) -> LayerizedMaskedForgettingReport:
    """Fine-tune a dense MLP CPPN strictly inside ``mask`` and measure forgetting on ``~mask``.

    Works identically across ``LayerizedCPPN`` (EFE Oracle), ``LayerizedCPPN``
    (SGD Twin), and ``ReLUCPPN`` (SGD Control) — all sharing identical dense MLP
    capacity (``W_l, b_l``). Does NOT mutate the input ``model``.

    Networks learn at different speeds, so after a fixed number of steps they keep different shares of the edit. The
    report therefore holds both errors at every step, from which forgetting can be read at an equal share.
    """
    size = renderer.cfg.render_size if render_size is None else render_size
    device = renderer.device

    mask = make_spatial_mask(size, mask_type=mask_type, device=device)  # (1, 1, H, W)
    inv_mask = 1.0 - mask
    mask_denom = float(mask.sum().item()) * 3.0
    inv_mask_denom = float(inv_mask.sum().item()) * 3.0
    if mask_denom <= 0.0 or inv_mask_denom <= 0.0:
        raise ValueError(f"Mask '{mask_type}' must have non-empty interior and exterior.")

    work_model = model.clone_model()
    with torch.no_grad():
        base_img = work_model(render_size=size).detach()
        target_img = make_masked_target_edit(base_img, mask, edit_type=edit_type).detach()
        z_before = F.normalize(encoder.encode(base_img).detach().float().cpu(), p=2, dim=-1)[0]
        in_mask_mse_initial = float((((base_img - target_img) ** 2) * mask).sum().item() / mask_denom)

    optimizer = torch.optim.Adam(work_model.parameters(), lr=lr)
    loss_history: list[float] = []
    in_mask_path: list[float] = []
    held_out_path: list[float] = []

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        pred = work_model(render_size=size)
        loss = (((pred - target_img) ** 2) * mask).sum() / mask_denom
        loss_val = float(loss.item())
        in_mask_path.append(loss_val)
        held_out_path.append(float((((pred.detach() - base_img) ** 2) * inv_mask).sum().item() / inv_mask_denom))
        if step % max(1, steps // 15) == 0 or step == steps - 1:
            loss_history.append(loss_val)
        loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(work_model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

    with torch.no_grad():
        after_img = work_model(render_size=size).detach()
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

    return LayerizedMaskedForgettingReport(
        mask_type=mask_type,
        edit_type=edit_type,
        steps=steps,
        lr=lr,
        num_parameters=work_model.num_parameters(),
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
        finetuned_model=work_model,
    )

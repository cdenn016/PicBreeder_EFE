"""Lossless NEAT-to-Dense-MLP Layerization (LayerizedDAG) & Behavioral-Parity Twins.

Lifts ``efe_picbreeder.diagnostics.layerize`` cleanly to arbitrary Track-1 input
coordinate tensors ``X in R^{N x r} -> Y in R^{N x d_out}`` and all 8 Track-1
activations (``gaussian, sin, cos, tanh, sigmoid, abs, identity, relu``):

1. ``LayerizedDAG``: Lossless dense sequential MLP port of any feedforward NEAT
   ``Genome`` with explicit ``identity`` pass-through slots, tracking structural
   ``is_novel_mask`` and exact sparse ``support_masks`` (vs. exact-zero off-support
   complement ``Omega_bar``). Verifies ``max|M(X) - f_g(X)| <= 1e-5``.
2. ``DifferentiableDAG``: Support-exact differentiable PyTorch wrapper over ONLY
   the evolved NEAT genome's enabled connection weights and biases (zero off-support
   weights for literal Sparse-DAG continual-edit fine-tuning!).
3. ``ReLUDAG``: Matched-depth, matched-width ReLU-only dense MLP control.
4. ``train_dense_sgd_twin`` & ``train_relu_sgd_twin``: Full-batch Adam + cosine
   decay + multi-restart + warm-polish trainers driving behavioral parity
   (``R^2 > 0.99`` & ``PSNR >= 38 dB``) on ``X -> F_g(X)``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from efe_picbreeder.cppn.genome import Genome, NodeKind

from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_FNS,
    TRACK1_ACTIVATION_NAME_TO_ID,
    Track1CircuitEvaluator,
)


def compute_field_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> float:
    """Compute PSNR (dB) on ``[0, 1]`` functional response fields."""
    mse = float(F.mse_loss(pred.float(), target.float()).item())
    return float(10.0 * math.log10(1.0 / max(mse, eps)))


def compute_field_r2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute coefficient of determination ``R^2 = 1 - SS_res / SS_tot``."""
    p = pred.detach().float().reshape(-1)
    t = target.detach().float().reshape(-1)
    ss_res = float((t - p).pow(2).sum().item())
    ss_tot = float((t - t.mean()).pow(2).sum().item())
    if ss_tot <= eps:
        return 1.0 if ss_res <= eps else 0.0
    return float(1.0 - ss_res / ss_tot)


def _map_output(
    raw: torch.Tensor,
    output_mode: Literal["sigmoid", "identity", "tanh"],
) -> torch.Tensor:
    safe = torch.nan_to_num(raw, nan=0.0, posinf=50.0, neginf=-50.0)
    if output_mode == "sigmoid":
        return torch.sigmoid(safe)
    if output_mode == "tanh":
        return torch.tanh(safe)
    return safe


# ---------------------------------------------------------------------------
# 1. Lossless LayerizedDAG (Kumar et al. 2025 Appendix B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerNeuronSpec:
    """Metadata describing one neuron slot in a ``LayerizedDAG``."""

    neat_node_id: int
    is_novel: bool
    activation_id: int


class LayerizedDAG(nn.Module):
    """Lossless dense sequential MLP port of any feedforward Track-1 NEAT ``Genome``."""

    def __init__(
        self,
        genome: Genome | None,
        *,
        num_inputs: int = 6,
        num_outputs: int = 1,
        output_mode: Literal["sigmoid", "identity", "tanh"] = "sigmoid",
        device: str | torch.device = "cpu",
        _layer_widths: list[int] | None = None,
        _layer_act_ids: list[torch.Tensor] | None = None,
        _is_novel_mask: list[torch.Tensor] | None = None,
        _support_masks: list[torch.Tensor] | None = None,
        _layer_specs: list[list[LayerNeuronSpec]] | None = None,
    ) -> None:
        super().__init__()
        self.num_inputs = int(num_inputs)
        self.num_outputs = int(num_outputs)
        self.output_mode: Literal["sigmoid", "identity", "tanh"] = output_mode
        init_device = torch.device(device)

        if genome is not None:
            (
                layer_widths,
                layers,
                layer_act_ids,
                is_novel_mask,
                support_masks,
                layer_specs,
            ) = self._compile_from_genome(genome)
            self.layer_widths = layer_widths
            self.layers = layers
            self._act_ids_init = layer_act_ids
            self._novel_init = is_novel_mask
            self._supp_init = support_masks
            self.layer_specs = layer_specs
        else:
            if (
                _layer_widths is None
                or _layer_act_ids is None
                or _is_novel_mask is None
                or _support_masks is None
                or _layer_specs is None
            ):
                raise ValueError("All internal spec arguments required when genome is None.")
            self.layer_widths = list(_layer_widths)
            self.layers = nn.ModuleList(
                [
                    nn.Linear(self.layer_widths[i], self.layer_widths[i + 1], bias=True)
                    for i in range(len(self.layer_widths) - 1)
                ]
            )
            self._act_ids_init = [t.clone() for t in _layer_act_ids]
            self._novel_init = [t.clone() for t in _is_novel_mask]
            self._supp_init = [t.clone() for t in _support_masks]
            self.layer_specs = copy.deepcopy(_layer_specs)

        self.num_layers = len(self.layers)
        self._layer_act_groups: list[list[tuple[int, str]]] = []
        self._layer_inv_perm_names: list[str | None] = []

        for idx in range(self.num_layers):
            aids = self._act_ids_init[idx].to(dtype=torch.long)
            nov = self._novel_init[idx].to(dtype=torch.bool)
            supp = self._supp_init[idx].to(dtype=torch.bool)
            self.register_buffer(f"_act_ids_{idx}", aids)
            self.register_buffer(f"_is_novel_{idx}", nov)
            self.register_buffer(f"_support_{idx}", supp)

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

        self.to(init_device)

    @property
    def device(self) -> torch.device:
        if len(self.layers) > 0:
            return self.layers[0].weight.device
        return torch.device("cpu")

    @property
    def is_novel_mask(self) -> list[torch.Tensor]:
        return [getattr(self, f"_is_novel_{idx}") for idx in range(self.num_layers)]

    @property
    def hidden_is_novel_masks(self) -> list[torch.Tensor]:
        return [getattr(self, f"_is_novel_{idx}") for idx in range(max(0, self.num_layers - 1))]

    @property
    def layer_act_ids(self) -> list[torch.Tensor]:
        return [getattr(self, f"_act_ids_{idx}") for idx in range(self.num_layers)]

    @property
    def support_masks(self) -> list[torch.Tensor]:
        """Exact boolean weight-support masks ``Omega_l`` (True on active NEAT/pass-through edges)."""
        return [getattr(self, f"_support_{idx}") for idx in range(self.num_layers)]

    @property
    def off_support_fraction(self) -> float:
        total = sum(int(m.numel()) for m in self.support_masks)
        off = sum(int((~m).sum().item()) for m in self.support_masks)
        return float(off / max(1, total))

    def _compile_from_genome(
        self,
        genome: Genome,
    ) -> tuple[
        list[int],
        nn.ModuleList,
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[list[LayerNeuronSpec]],
    ]:
        depths = genome.topological_depths()
        input_ids = genome.input_ids()
        output_ids = genome.output_ids()
        out_set = set(output_ids)
        identity_id = TRACK1_ACTIVATION_NAME_TO_ID["identity"]

        if len(input_ids) != self.num_inputs:
            raise ValueError(f"Genome has {len(input_ids)} inputs, expected {self.num_inputs}.")
        if len(output_ids) != self.num_outputs:
            raise ValueError(f"Genome has {len(output_ids)} outputs, expected {self.num_outputs}.")

        L = max(1, max((depths[oid] for oid in output_ids), default=1))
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

        d_max: dict[int, int] = {
            nid: max((depths[v] for v in out_edges[nid]), default=depths[nid])
            for nid in included
        }

        layer_specs: list[list[LayerNeuronSpec]] = [
            [
                LayerNeuronSpec(neat_node_id=nid, is_novel=True, activation_id=identity_id)
                for nid in input_ids
            ]
        ]

        for l_idx in range(1, L):
            specs_l: list[LayerNeuronSpec] = []
            for nid in sorted(included):
                if depths[nid] == l_idx:
                    specs_l.append(
                        LayerNeuronSpec(
                            neat_node_id=nid,
                            is_novel=True,
                            activation_id=int(genome.nodes[nid].activation_id),
                        )
                    )
            for nid in sorted(included):
                if depths[nid] < l_idx:
                    if (nid in out_set) or (l_idx < d_max[nid]):
                        specs_l.append(
                            LayerNeuronSpec(
                                neat_node_id=nid,
                                is_novel=False,
                                activation_id=identity_id,
                            )
                        )
            layer_specs.append(specs_l)

        final_specs: list[LayerNeuronSpec] = []
        for oid in output_ids:
            if depths[oid] == L:
                final_specs.append(
                    LayerNeuronSpec(
                        neat_node_id=oid,
                        is_novel=True,
                        activation_id=int(genome.nodes[oid].activation_id),
                    )
                )
            else:
                final_specs.append(
                    LayerNeuronSpec(
                        neat_node_id=oid,
                        is_novel=False,
                        activation_id=identity_id,
                    )
                )
        layer_specs.append(final_specs)

        layer_widths = [len(s) for s in layer_specs]
        layers = nn.ModuleList(
            [nn.Linear(layer_widths[i], layer_widths[i + 1], bias=True) for i in range(L)]
        )
        layer_act_ids: list[torch.Tensor] = []
        is_novel_mask: list[torch.Tensor] = []
        support_masks: list[torch.Tensor] = []

        with torch.no_grad():
            for l_idx in range(1, L + 1):
                prev_slot = {
                    spec.neat_node_id: slot for slot, spec in enumerate(layer_specs[l_idx - 1])
                }
                w_out = layer_widths[l_idx]
                w_in = layer_widths[l_idx - 1]
                W = torch.zeros((w_out, w_in), dtype=torch.float32)
                b = torch.zeros((w_out,), dtype=torch.float32)
                supp = torch.zeros((w_out, w_in), dtype=torch.bool)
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
                                    f"Layerization error: missing {src_id} in layer {l_idx - 1}."
                                )
                            col = prev_slot[src_id]
                            W[j, col] += wt
                            supp[j, col] = True
                    else:
                        if spec.neat_node_id not in prev_slot:
                            raise RuntimeError(
                                f"Layerization error: pass-through {spec.neat_node_id} missing."
                            )
                        col = prev_slot[spec.neat_node_id]
                        W[j, col] = 1.0
                        b[j] = 0.0
                        supp[j, col] = True

                layers[l_idx - 1].weight.copy_(W)
                layers[l_idx - 1].bias.copy_(b)
                layer_act_ids.append(torch.tensor(aids, dtype=torch.long))
                is_novel_mask.append(torch.tensor(novs, dtype=torch.bool))
                support_masks.append(supp)

        return layer_widths, layers, layer_act_ids, is_novel_mask, support_masks, layer_specs

    def _apply_layer_activation(self, layer_idx: int, pre: torch.Tensor) -> torch.Tensor:
        groups = self._layer_act_groups[layer_idx]
        if len(groups) == 1:
            return TRACK1_ACTIVATION_FNS[groups[0][0]](pre)
        parts = [
            TRACK1_ACTIVATION_FNS[a](pre.index_select(1, getattr(self, buf_name)))
            for a, buf_name in groups
        ]
        inv_name = self._layer_inv_perm_names[layer_idx]
        assert inv_name is not None
        return torch.cat(parts, dim=1).index_select(1, getattr(self, inv_name))

    def forward_with_activations(
        self,
        coords: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Forward pass returning ``(hidden_layers [list of (N, w_l)], raw_out (N, d_out), mapped_out)``."""
        h = coords.to(device=self.device, dtype=torch.float32)
        hidden_layers: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            h = self._apply_layer_activation(idx, layer(h))
            if idx < self.num_layers - 1:
                hidden_layers.append(h)
        mapped = _map_output(h, self.output_mode)
        return hidden_layers, h, mapped

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = coords.to(device=self.device, dtype=torch.float32)
        for idx, layer in enumerate(self.layers):
            h = self._apply_layer_activation(idx, layer(h))
        return _map_output(h, self.output_mode)

    @torch.no_grad()
    def reinitialize_lecun(self, seed: int = 42) -> None:
        """Re-initialize all dense weight matrices with LeCun normal ``N(0, 1/sqrt(fan_in))`` & zero bias."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for layer in self.layers:
            assert isinstance(layer, nn.Linear)
            fan_in = int(layer.weight.shape[1])
            std = 1.0 / math.sqrt(max(1, fan_in))
            w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
            layer.weight.copy_(w.to(self.device))
            layer.bias.zero_()

    def clone_model(self) -> "LayerizedDAG":
        cloned = LayerizedDAG(
            genome=None,
            num_inputs=self.num_inputs,
            num_outputs=self.num_outputs,
            output_mode=self.output_mode,
            device=self.device,
            _layer_widths=self.layer_widths,
            _layer_act_ids=[t.detach().cpu() for t in self.layer_act_ids],
            _is_novel_mask=[t.detach().cpu() for t in self.is_novel_mask],
            _support_masks=[t.detach().cpu() for t in self.support_masks],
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
        evaluator: Track1CircuitEvaluator,
        coords: torch.Tensor,
        atol: float = 1e-5,
        strict: bool = True,
    ) -> float:
        """Verify exact lossless equivalence ``max|LayerizedDAG(X) - f_g(X)| <= atol``."""
        ref = evaluator.evaluate_batch([genome], coords)[0].detach().cpu()
        got = self.forward(coords).detach().cpu()
        max_diff = float((ref - got).abs().max().item())
        if strict and max_diff > atol:
            raise AssertionError(
                f"LayerizedDAG lossless port failed: max|Delta| = {max_diff:.3e} > {atol:.3e}"
            )
        return max_diff


# ---------------------------------------------------------------------------
# 2. Exact Support-Preserved DifferentiableDAG (Sparse-DAG Fine-Tuning!)
# ---------------------------------------------------------------------------


class DifferentiableDAG(nn.Module):
    """Differentiable PyTorch wrapper over ONLY the evolved NEAT genome's enabled support.

    Zero off-support weights exist in this parameterization: gradient updates stay
    strictly confined to the evolved DAG's active edges and non-input node biases.
    """

    def __init__(
        self,
        genome: Genome,
        *,
        output_mode: Literal["sigmoid", "identity", "tanh"] = "sigmoid",
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        init_device = torch.device(device)
        self.output_mode: Literal["sigmoid", "identity", "tanh"] = output_mode
        self.input_ids = genome.input_ids()
        self.output_ids = genome.output_ids()
        self.depths = genome.topological_depths()
        self.max_depth = max(self.depths.values(), default=0)

        self.enabled_conns = sorted(genome.enabled_connections(), key=lambda c: c.innovation_id)
        self.non_input_ids = sorted(
            nid for nid, n in genome.nodes.items() if n.kind != NodeKind.INPUT
        )
        self._node_act_id = {nid: int(genome.nodes[nid].activation_id) for nid in self.non_input_ids}
        self._nid_to_bias_idx = {nid: i for i, nid in enumerate(self.non_input_ids)}
        self._incoming: dict[int, list[tuple[int, int]]] = {nid: [] for nid in self.non_input_ids}
        for e_idx, c in enumerate(self.enabled_conns):
            if c.out_id in self._incoming:
                self._incoming[c.out_id].append((c.in_id, e_idx))

        self._depth_groups: list[list[int]] = []
        for d in range(1, self.max_depth + 1):
            nids_d = [nid for nid in self.non_input_ids if self.depths[nid] == d]
            if nids_d:
                self._depth_groups.append(nids_d)

        self.weights = nn.Parameter(
            torch.tensor([float(c.weight) for c in self.enabled_conns], dtype=torch.float32, device=init_device)
        )
        self.biases = nn.Parameter(
            torch.tensor(
                [float(genome.nodes[nid].bias) for nid in self.non_input_ids],
                dtype=torch.float32,
                device=init_device,
            )
        )

    @property
    def device(self) -> torch.device:
        if self.weights.numel() > 0:
            return self.weights.device
        return self.biases.device

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = coords.to(device=self.device, dtype=torch.float32)
        n_pts = int(x.shape[0])
        values: dict[int, torch.Tensor] = {
            nid: x[:, i] for i, nid in enumerate(self.input_ids)
        }
        # One unbind per pass: indexing edge by edge makes every backward step allocate a full-length gradient.
        weights, biases = self.weights.unbind(0), self.biases.unbind(0)
        for nids_d in self._depth_groups:
            for nid in nids_d:
                acc = biases[self._nid_to_bias_idx[nid]].expand(n_pts)
                for src_id, e_idx in self._incoming[nid]:
                    acc = acc + weights[e_idx] * values[src_id]
                values[nid] = TRACK1_ACTIVATION_FNS[self._node_act_id[nid]](acc)
        raw = torch.stack([values[oid] for oid in self.output_ids], dim=-1)
        return _map_output(raw, self.output_mode)

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


# ---------------------------------------------------------------------------
# 3. Matched-Width/Depth Dense ReLU Control (ReLUDAG)
# ---------------------------------------------------------------------------


class ReLUDAG(nn.Module):
    """Standard homogeneous ReLU MLP matched to a ``LayerizedDAG``'s depth & layer widths."""

    def __init__(
        self,
        layer_widths: Sequence[int],
        *,
        output_mode: Literal["sigmoid", "identity", "tanh"] = "sigmoid",
        init_mode: Literal["kaiming", "lecun"] = "kaiming",
        seed: int = 42,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        widths = [int(w) for w in layer_widths]
        if len(widths) < 2:
            raise ValueError(f"layer_widths must have length >= 2, got {widths}.")
        self.layer_widths = widths
        self.num_inputs = widths[0]
        self.num_outputs = widths[-1]
        self.output_mode: Literal["sigmoid", "identity", "tanh"] = output_mode
        init_device = torch.device(device)

        self.layers = nn.ModuleList(
            [nn.Linear(widths[i], widths[i + 1], bias=True) for i in range(len(widths) - 1)]
        )
        self.num_layers = len(self.layers)
        for idx, w in enumerate(widths[1:]):
            self.register_buffer(f"_is_novel_{idx}", torch.ones(w, dtype=torch.bool))
        self.to(init_device)
        self.reinitialize(seed=seed, init_mode=init_mode)

    @property
    def device(self) -> torch.device:
        if len(self.layers) > 0:
            return self.layers[0].weight.device
        return torch.device("cpu")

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
        init_mode: Literal["kaiming", "lecun"] = "kaiming",
        hidden_bias_init: float = 0.01,
    ) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for idx, layer in enumerate(self.layers):
            assert isinstance(layer, nn.Linear)
            fan_in = int(layer.weight.shape[1])
            is_hidden = idx < self.num_layers - 1
            std = (
                math.sqrt(2.0 / max(1, fan_in))
                if (init_mode == "kaiming" and is_hidden)
                else 1.0 / math.sqrt(max(1, fan_in))
            )
            w = torch.randn(layer.weight.shape, generator=gen, dtype=torch.float32) * std
            layer.weight.copy_(w.to(self.device))
            if is_hidden and hidden_bias_init != 0.0:
                layer.bias.fill_(hidden_bias_init)
            else:
                layer.bias.zero_()

    def forward_with_activations(
        self,
        coords: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        h = coords.to(device=self.device, dtype=torch.float32)
        hidden_layers: list[torch.Tensor] = []
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = F.relu(h)
                hidden_layers.append(h)
        mapped = _map_output(h, self.output_mode)
        return hidden_layers, h, mapped

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = coords.to(device=self.device, dtype=torch.float32)
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < self.num_layers - 1:
                h = F.relu(h)
        return _map_output(h, self.output_mode)

    def clone_model(self) -> "ReLUDAG":
        cloned = ReLUDAG(
            self.layer_widths,
            output_mode=self.output_mode,
            seed=0,
            device=self.device,
        )
        with torch.no_grad():
            for dst, src in zip(cloned.layers, self.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        return cloned

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


# ---------------------------------------------------------------------------
# 4. Behavioral-Parity Dense SGD Twin & ReLU Twin Trainers (R^2 > 0.99 / >=38 dB)
# ---------------------------------------------------------------------------


def _snapshot_params(params: list[nn.Parameter], buf: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
    if buf is None:
        return [p.detach().clone() for p in params]
    with torch.no_grad():
        for dst, src in zip(buf, params):
            dst.copy_(src.detach())
    return buf


def _restore_params(params: list[nn.Parameter], snap: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for dst, src in zip(params, snap):
            dst.copy_(src)


def _train_dense_dag_fullbatch(
    make_fresh_model: Any,
    coords: torch.Tensor,
    target: torch.Tensor,
    *,
    steps: int = 3000,
    lr: float = 1.2e-2,
    seed: int = 42,
    target_psnr: float = 38.5,
    target_r2: float = 0.992,
    early_stop_psnr: float = 43.0,
    early_stop_r2: float = 0.999,
    max_restarts: int = 4,
    grad_clip_norm: float = 5.0,
    polish_steps: int = 1500,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train dense twin with full-batch Adam + cosine decay + multi-restart + warm polish."""
    # Clone defensively so inference-mode tensors from offline extraction work cleanly with autograd
    x_dev = coords.detach().float().clone()
    y_dev = target.detach().float().clone()
    best_score = -float("inf")
    best_psnr = -float("inf")
    best_r2 = -float("inf")
    best_mse = float("inf")
    best_model: nn.Module | None = None
    best_steps_run = 0
    restarts_used = 0
    y_var = float(y_dev.var(unbiased=False).item())
    mse_stop_r2 = (1.0 - early_stop_r2) * max(y_var, 1e-8)
    mse_stop_psnr = 10.0 ** (-early_stop_psnr / 10.0)
    mse_stop_thresh = min(mse_stop_r2, mse_stop_psnr)

    def _run_phase(model: nn.Module, p_steps: int, p_lr: float) -> tuple[float, float, float, int]:
        params = list(model.parameters())
        opt = torch.optim.Adam(params, lr=p_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, p_steps), eta_min=p_lr * 0.02
        )
        run_best_loss = float("inf")
        run_best_snap: list[torch.Tensor] | None = None
        ran = 0
        for step in range(p_steps):
            ran = step + 1
            opt.zero_grad(set_to_none=True)
            pred = model(x_dev)
            loss = F.mse_loss(pred, y_dev)
            lv = float(loss.item())
            if lv < run_best_loss:
                run_best_loss = lv
                run_best_snap = _snapshot_params(params, run_best_snap)
            if lv <= mse_stop_thresh:
                break
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip_norm)
            opt.step()
            sched.step()
        if run_best_snap is not None:
            _restore_params(params, run_best_snap)
        with torch.no_grad():
            pred_f = model(x_dev)
            mse = float(F.mse_loss(pred_f, y_dev).item())
            psnr = compute_field_psnr(pred_f, y_dev)
            r2 = compute_field_r2(pred_f, y_dev)
        return psnr, r2, mse, ran

    for r in range(max(1, max_restarts)):
        restarts_used = r + 1
        model = make_fresh_model(seed + r * 997)
        psnr, r2, mse, ran = _run_phase(model, steps, lr)
        score = psnr + 10.0 * r2
        if score > best_score:
            best_score = score
            best_psnr = psnr
            best_r2 = r2
            best_mse = mse
            best_model = model
            best_steps_run = ran
        if best_psnr >= target_psnr and best_r2 >= target_r2:
            break

    if best_model is not None and polish_steps > 0 and (best_psnr < target_psnr or best_r2 < target_r2):
        p_psnr, p_r2, p_mse, p_ran = _run_phase(best_model, polish_steps, lr * 0.5)
        best_steps_run += p_ran
        if p_psnr > best_psnr:
            best_psnr, best_r2, best_mse = p_psnr, p_r2, p_mse

    assert best_model is not None
    return best_model, {
        "psnr": float(best_psnr),
        "r2": float(best_r2),
        "mse": float(best_mse),
        # Both criteria must hold, matching the AND used by the restart/polish stop tests.
        "parity_reached": bool(best_r2 >= 0.99 and best_psnr >= 38.0),
        "steps_run": int(best_steps_run),
        "restarts_used": int(restarts_used),
        "num_parameters": sum(int(p.numel()) for p in best_model.parameters()),
    }


def train_dense_sgd_twin(
    genome: Genome,
    evaluator: Track1CircuitEvaluator,
    coords: torch.Tensor,
    *,
    steps: int = 3000,
    lr: float = 1.2e-2,
    seed: int = 42,
    target_psnr: float = 38.5,
    target_r2: float = 0.992,
    max_restarts: int = 4,
    polish_steps: int = 1500,
) -> tuple[LayerizedDAG, dict[str, Any]]:
    """Train a behavioral-parity LeCun-initialized dense ``LayerizedDAG`` SGD twin."""
    template = LayerizedDAG(
        genome,
        num_inputs=evaluator.num_inputs,
        num_outputs=evaluator.num_outputs,
        output_mode=evaluator.output_mode,
        device=evaluator.device,
    )
    with torch.no_grad():
        target = evaluator.evaluate_batch([genome], coords)[0].detach()

    def _make_fresh(run_seed: int) -> LayerizedDAG:
        m = template.clone_model()
        m.reinitialize_lecun(seed=run_seed)
        return m

    model, info = _train_dense_dag_fullbatch(
        _make_fresh,
        coords.to(evaluator.device),
        target.to(evaluator.device),
        steps=steps,
        lr=lr,
        seed=seed,
        target_psnr=target_psnr,
        target_r2=target_r2,
        max_restarts=max_restarts,
        polish_steps=polish_steps,
    )
    assert isinstance(model, LayerizedDAG)
    info["layer_widths"] = list(model.layer_widths)
    info["init"] = "lecun_normal"
    return model, info


def train_relu_sgd_twin(
    genome: Genome,
    evaluator: Track1CircuitEvaluator,
    coords: torch.Tensor,
    *,
    layer_widths: Sequence[int] | None = None,
    steps: int = 3000,
    lr: float = 1.2e-2,
    seed: int = 42,
    target_psnr: float = 38.5,
    target_r2: float = 0.992,
    max_restarts: int = 4,
    polish_steps: int = 1500,
) -> tuple[ReLUDAG, dict[str, Any]]:
    """Train a behavioral-parity matched-depth/width dense ``ReLUDAG`` control twin."""
    if layer_widths is None:
        widths = LayerizedDAG(
            genome,
            num_inputs=evaluator.num_inputs,
            num_outputs=evaluator.num_outputs,
            output_mode=evaluator.output_mode,
            device=evaluator.device,
        ).layer_widths
    else:
        widths = [int(w) for w in layer_widths]

    # Ensure at least moderate hidden width if genome had 0 hidden layers (edge guard)
    with torch.no_grad():
        target = evaluator.evaluate_batch([genome], coords)[0].detach()
    x_dev = coords.to(evaluator.device)

    def _make_fresh(run_seed: int) -> ReLUDAG:
        m = ReLUDAG(
            widths,
            output_mode=evaluator.output_mode,
            init_mode="kaiming",
            seed=run_seed,
            device=evaluator.device,
        )
        # Guard against dead ReLU initialization on narrow/deep topologies
        x_probe = x_dev[: min(256, int(x_dev.shape[0]))]
        for attempt in range(12):
            m.reinitialize(seed=run_seed + attempt * 37, init_mode="kaiming", hidden_bias_init=0.05)
            with torch.no_grad():
                hs, raw_o, _ = m.forward_with_activations(x_probe)
                last_h = hs[-1] if hs else raw_o
                if float(last_h.std().item()) > 1e-4 and float(raw_o.std().item()) > 1e-4:
                    break
        return m

    model, info = _train_dense_dag_fullbatch(
        _make_fresh,
        x_dev,
        target.to(evaluator.device),
        steps=steps,
        lr=lr,
        seed=seed,
        target_psnr=target_psnr,
        target_r2=target_r2,
        max_restarts=max_restarts,
        polish_steps=polish_steps,
    )
    assert isinstance(model, ReLUDAG)
    info["layer_widths"] = list(model.layer_widths)
    info["init"] = "kaiming_normal"
    return model, info

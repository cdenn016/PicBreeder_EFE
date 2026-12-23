"""Regression tests for the code defects found in the review of 2026-12-21 (tiny models, CPU)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from llm_efe_picbreeder.diagnostics.compositional_ufr import ContinualEditStepResult, _aggregate_method_summary
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting.baselines_graft import _parameter_counts, _RandomSparseRouter, _RewiredGraphRouter
from llm_efe_picbreeder.plasticity.p4_runner_core import TriggerGatedRadiusOnlyK8
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import TRACK1_ACTIVATION_NAME_TO_ID


def _step(drift: float, **extra: object) -> ContinualEditStepResult:
    return ContinualEditStepResult(
        step=0, target_concept_idx=0, target_concept_label="c", delta_target=0.5, delta_unrel_mean=drift, delta_unrel_max=drift,
        prev_edited_forgetting_mean=0.0, held_out_nll_before=1.0, held_out_nll_after=1.0, held_out_nll_drift=0.0, wall_time_s=0.0, extra=dict(extra),
    )


def test_selectivity_is_undefined_when_the_drift_cannot_be_nonzero() -> None:
    library = _aggregate_method_summary("library", [_step(0.0, drift_zero_by_construction=True)] * 2)
    shared = _aggregate_method_summary("lora", [_step(0.05)] * 2)
    assert library.drift_zero_by_construction and math.isnan(library.selectivity_ratio)
    assert not shared.drift_zero_by_construction and shared.selectivity_ratio == pytest.approx(0.5 / 0.0501)


def _reference() -> LayerizedDAG:
    """Four inputs; one evolved tanh unit and two carriers in the hidden layer; two outputs."""
    support = [torch.tensor([[1, 1, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]]).bool(), torch.tensor([[1, 1, 0], [0, 1, 1]]).bool()]
    novel = [torch.tensor([True, False, False]), torch.tensor([True, True])]
    tanh, identity = TRACK1_ACTIVATION_NAME_TO_ID["tanh"], TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    acts = [torch.tensor([tanh, identity, identity]), torch.tensor([identity, identity])]
    return LayerizedDAG(None, num_inputs=4, num_outputs=2, output_mode="identity", _layer_widths=[4, 3, 2], _layer_act_ids=acts, _is_novel_mask=novel, _support_masks=support, _layer_specs=[[], [], []])


def test_rewired_control_matches_trainable_parameters_and_keeps_carriers() -> None:
    ref = _reference()
    router = _RewiredGraphRouter(ref, seed=3)
    assert router.num_active_parameters() == (3 + 1) + (2 + 2 + 2)  # evolved edges plus one bias per evolved unit
    x = torch.randn(5, 4)
    hidden = router._activate(0, router.layers[0](x))
    assert torch.allclose(hidden[:, 1], x[:, 2]) and torch.allclose(hidden[:, 2], x[:, 0])  # carriers pass their value on
    before = [layer.weight.detach().clone() for layer in router.layers]
    opt = torch.optim.SGD(router.parameters(), lr=0.1)
    router(x).pow(2).sum().backward()
    opt.step()
    for old, layer in zip(before, router.layers):
        moved = layer.weight.detach() != old
        assert not bool((moved & (layer.mask < 0.5)).any())  # nothing outside the mask is trained
    assert int(router.layers[0].mask[0].sum()) == 3 and int(router.layers[0].mask[1:].sum()) == 0


def test_registered_edge_matched_router_has_more_trainable_parameters() -> None:
    ref = _reference()
    legacy = _RandomSparseRouter(ref.layer_widths, [int(m.sum()) for m in ref.support_masks], seed=3)
    assert legacy.num_active_parameters() > _RewiredGraphRouter(ref, seed=3).num_active_parameters()


def _deep_reference(seed: int, widths: tuple[int, ...] = (4, 6, 6, 6, 6, 3)) -> LayerizedDAG:
    """Sparse graph of single-digit widths in which nearly every unit is read; each hidden layer ends in a carrier of unit 0."""
    gen = torch.Generator().manual_seed(seed)
    tanh = TRACK1_ACTIVATION_NAME_TO_ID["tanh"]
    support, novel = [], []
    for w_in, w_out in zip(widths, widths[1:]):
        mask = torch.zeros(w_out, w_in, dtype=torch.bool)
        for row in range(w_out):
            mask[row, 1 if len(support) == 2 and row == 2 else row % w_in] = True  # unit 2 of the second hidden layer loses its reader
            if w_out == widths[-1]:
                mask[row, row + w_out] = True
            elif float(torch.rand(1, generator=gen)) < 0.3:
                mask[row, int(torch.randint(0, w_in, (1,), generator=gen))] = True
        evolved = torch.ones(w_out, dtype=torch.bool)
        if w_out != widths[-1]:
            evolved[-1] = False
            mask[-1] = False
            mask[-1, 0] = True
        support.append(mask)
        novel.append(evolved)
    acts = [torch.full((w,), tanh) for w in widths[1:]]
    return LayerizedDAG(None, num_inputs=widths[0], num_outputs=widths[-1], output_mode="identity", _layer_widths=list(widths), _layer_act_ids=acts, _is_novel_mask=novel, _support_masks=support, _layer_specs=[[] for _ in widths])


def _independently_redrawn_counts(ref: LayerizedDAG, seed: int) -> dict[str, int]:
    """The construction this replaced: every evolved unit draws its sources without regard to other units."""
    gen = torch.Generator().manual_seed(seed)
    support = []
    for mask, evolved in zip(ref.support_masks, ref.is_novel_mask):
        new = mask.clone()
        for row in torch.nonzero(evolved).reshape(-1).tolist():
            new[row] = False
            new[row, torch.randperm(mask.shape[1], generator=gen)[: int(mask[row].sum())]] = True
        support.append(new)
    return _parameter_counts(support, ref.is_novel_mask)


def test_rewired_control_has_as_many_live_parameters_as_the_evolved_graph() -> None:
    old_live, ref_live, rewired = 0, 0, []
    for seed in range(8):
        ref = _deep_reference(seed)
        want = _parameter_counts(ref.support_masks, ref.is_novel_mask)
        router = _RewiredGraphRouter(ref, seed=seed)
        assert router.parameter_counts() == want  # nominal and live
        for layer, support, evolved in zip(router.layers, ref.support_masks, ref.is_novel_mask):
            edges = (layer.mask > 0.5) | (layer.carrier_weight != 0.0)
            assert torch.equal(edges.sum(1), support.sum(1)) and torch.equal(edges.sum(0), support.sum(0))
            assert torch.equal(layer.carrier_weight != 0.0, support & ~evolved[:, None])
        # the count agrees with autograd: exactly the live parameters receive a gradient
        router(torch.randn(64, ref.num_inputs)).pow(2).sum().backward()
        moved = sum(int((p.grad != 0.0).sum()) for p in router.parameters())
        assert moved == want["live_params"]
        old_live += _independently_redrawn_counts(ref, seed)["live_params"]
        ref_live += want["live_params"]
        rewired.append(router.rewired_edge_frac)
    assert old_live < 0.9 * ref_live  # drawing each source independently leaves units without a consumer
    assert max(rewired) > 0.3 and min(rewired) >= 0.0


class _Cap:
    rho, cap_mode = 0.1, "smooth"


class _Graft(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cap = _Cap()
        self.register_buffer("gamma_tilde", torch.full((8,), 0.025))


@pytest.mark.parametrize(("scale_gain", "expected"), [(True, 1.0 / 1.5), (False, 0.025)])
def test_radius_only_control_scales_its_gain(scale_gain: bool, expected: float) -> None:
    graft = _Graft()
    TriggerGatedRadiusOnlyK8(graft, nn.Identity(), rho_cap=1.0, scale_gain=scale_gain)
    assert graft.cap.rho == 1.0
    assert torch.allclose(graft.gamma_tilde, torch.full((8,), expected))

"""Regression tests for audit findings D1, D2 and D6 (docs/audit-verification_2026-12-15.md).

D1: a dense twin re-initialized from the evolved oracle must be audited on every hidden unit,
not only on the positions that are structural in the evolved graph.
D2: the novel-map fraction over live units excludes constant (dead) units from its denominator.
D6: KoLeo spacing is computed without the float32 ``2 - 2 cos`` cancellation, so exact duplicates
sit at ``log(eps)``.
"""

from __future__ import annotations

import math

import torch

from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, extract_layer_maps_and_pca
from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats, koleo_entropy
from test_layerize import _make_complex_neat_genome


def test_d1_reinitialized_twin_audits_every_hidden_unit() -> None:
    renderer, genome = _make_complex_neat_genome()
    oracle = LayerizedCPPN(genome, renderer)
    oracle_rep = extract_layer_maps_and_pca(oracle, renderer, render_size=32)
    twin = oracle.clone_model()
    twin.reinitialize_lecun(seed=1)
    assert all(bool(m.all()) for m in twin.hidden_is_novel_masks)
    twin_rep = extract_layer_maps_and_pca(twin, renderer, render_size=32)
    all_hidden = sum(twin.layer_widths[1:-1])
    assert twin_rep.total_hidden_neurons == all_hidden
    # The oracle itself keeps its structural scope (pass-through copies are not audited).
    assert oracle_rep.total_hidden_neurons <= all_hidden
    # Cloning without re-initialization keeps the oracle's masks.
    assert extract_layer_maps_and_pca(oracle.clone_model(), renderer, render_size=32).total_hidden_neurons == (
        oracle_rep.total_hidden_neurons
    )


def test_d2_live_unit_fraction_uses_active_denominator() -> None:
    renderer, genome = _make_complex_neat_genome()
    rep = extract_layer_maps_and_pca(LayerizedCPPN(genome, renderer), renderer, render_size=32)
    assert rep.num_active_hidden_neurons <= rep.total_hidden_neurons
    expected = rep.num_novel_maps / max(1, rep.num_active_hidden_neurons)
    assert math.isclose(rep.novel_map_fraction_active, expected)
    assert rep.to_dict()["novel_map_fraction_active"] == rep.novel_map_fraction_active


def _reference_koleo(z: torch.Tensor, eps: float) -> float:
    zd = torch.nn.functional.normalize(z.double(), dim=-1)
    d = torch.cdist(zd, zd, compute_mode="donot_use_mm_for_euclid_dist")
    d.fill_diagonal_(float("inf"))
    return float(torch.log(d.min(dim=1).values + eps).mean())


def test_d6_koleo_places_exact_duplicates_at_log_eps() -> None:
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(64, 384), dim=-1)
    z = torch.cat([z, z[:8]], dim=0)  # 8 exact duplicates: 16 rows with nearest distance 0
    eps = 1e-6
    value = koleo_entropy(z, eps=eps)
    assert math.isclose(value, _reference_koleo(z, eps), rel_tol=1e-9, abs_tol=1e-9)
    # Under the old float32 cancellation the duplicated rows sat near log(3.5e-4) instead of log(eps).
    float32_like = (value * 72 - 16 * math.log(eps) + 16 * math.log(3.5e-4)) / 72
    assert value < float32_like - 0.5


def test_d6_incremental_archive_koleo_matches_batch_koleo() -> None:
    torch.manual_seed(1)
    z = torch.nn.functional.normalize(torch.randn(50, 32), dim=-1)
    z = torch.cat([z, z[:5]], dim=0)
    stats = IncrementalArchiveStats(dim=32)
    stats.append(z)
    assert math.isclose(stats.koleo_entropy(), koleo_entropy(z), rel_tol=1e-6, abs_tol=1e-6)


def test_d1_cached_twin_reloaded_with_stale_masks_is_reset() -> None:
    renderer, genome = _make_complex_neat_genome()
    oracle = LayerizedCPPN(genome, renderer)
    stale_state = oracle.clone_model().state_dict()  # a twin saved before the reset: oracle masks
    twin = oracle.clone_model()
    twin.load_state_dict(stale_state)
    twin.mark_all_hidden_units_trained()
    rep = extract_layer_maps_and_pca(twin, renderer, render_size=32)
    assert rep.total_hidden_neurons == sum(twin.layer_widths[1:-1])


def test_d5_constant_channel_does_not_count_as_symmetric() -> None:
    from efe_picbreeder.diagnostics.layerize import _rgb_bilateral_symmetry_energy

    x = torch.linspace(-1.0, 1.0, 16).repeat(16, 1)  # (H, W), antisymmetric left-right
    red = 0.5 + 0.5 * x
    rgb_one = torch.stack([red, torch.zeros_like(red), torch.zeros_like(red)])  # G, B constant
    rgb_three = torch.stack([red, red, red])
    e_one, _ = _rgb_bilateral_symmetry_energy(rgb_one)
    e_three, _ = _rgb_bilateral_symmetry_energy(rgb_three)
    # Constant channels must not dilute the energy toward 0 (the old channel mean gave e_three / 3).
    assert math.isclose(e_one, e_three, rel_tol=1e-5)
    assert e_one > 3.0

"""Wave 3 performance optimization numerical-equivalence and regression tests.

Verifies:
1. Optimized ``CPPNRenderer.render_batch`` matches ``render_single_reference``
   (``< 1e-5``) across all color modes, ``default`` & ``picbreeder`` presets,
   and explicit parallel duplicate edges.
2. ``CPPNRenderer.render_weight_batch`` and sweep helpers (``sweep_single_weight``,
   ``sweep_weight_direction``, ``analyze_genome_weight_space``) match naive
   ``genome.clone()`` + ``render_batch`` references (``< 1e-5``) with zero
   ``Genome.clone()`` calls.
3. Prefix-cached batched ``sweep_layer_column`` (full and chunked) matches
   naive sequential layer-by-layer sweeps (``< 1e-5``) on both ``LayerizedCPPN``
   and ``ReLUCPPN``, plus ``_deduplicate_novel_maps`` pre-allocated buffer parity.
4. ``IncrementalArchiveStats`` matches batch ``effective_rank`` (``< 1e-3``),
   ``mean_pairwise_cosine_distance``, ``koleo_entropy``, and ``revisit_rate``
   across incremental batches and multiple doubling resizes.
5. ``ExplorerState`` caches hybrid generation base64 PNGs across ``star``,
   ``lambda``, and ``clear_prefs`` calls (zero redundant PIL encodes) and
   invalidates cleanly on ``evolve`` and ``reset`` (plus zero clones in Tab 1).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest
import torch

from efe_picbreeder.app.server import ExplorerState
from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    create_initial_genome,
)
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import (
    LayerizedCPPN,
    ReLUCPPN,
    _deduplicate_novel_maps,
    run_layer_column_sweeps,
    sweep_layer_column,
)
from efe_picbreeder.diagnostics.metrics import (
    IncrementalArchiveStats,
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
    revisit_rate,
)
from efe_picbreeder.diagnostics.ufr_tests import sweep_weight_direction
from efe_picbreeder.diagnostics.weight_space import (
    analyze_genome_weight_space,
    get_sorted_enabled_connections,
    sweep_single_weight,
)
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.encoder.pixel import PixelEncoder


def _make_mutated_genome(
    color_mode: str = "hsv",
    activation_preset: str = "default",
    seed: int = 42,
    mutations: int = 8,
    add_duplicate_edge: bool = False,
) -> tuple[CPPNRenderer, Genome]:
    cfg = CPPNConfig(
        render_size=32,
        init_hidden_nodes=3,
        color_mode=color_mode,
        activation_preset=activation_preset,
        radial_scale=1.4 if activation_preset == "picbreeder" else 1.0,
    )
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(seed)
    genome = create_initial_genome(cfg, tracker, rng)
    neat_cfg = NEATConfig(add_node_rate=0.75, add_conn_rate=0.85)
    for _ in range(mutations):
        mutate_genome(genome, neat_cfg, cfg, tracker, rng)

    if add_duplicate_edge:
        enabled = get_sorted_enabled_connections(genome)
        assert enabled, "Expected at least one enabled connection."
        first = enabled[0]
        dup_innov = max(genome.connections.keys()) + 100
        genome.connections[dup_innov] = ConnGene(
            in_id=first.in_id,
            out_id=first.out_id,
            weight=-0.47,
            enabled=True,
            innovation_id=dup_innov,
        )
    return renderer, genome


# ---------------------------------------------------------------------------
# 1. Optimized CPPNRenderer.render_batch == render_single_reference (< 1e-5)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("color_mode", ["rgb", "hsv", "picbreeder_hsv"])
@pytest.mark.parametrize("preset", ["default", "picbreeder"])
def test_render_batch_matches_single_reference_presets_and_duplicate_edges(
    color_mode: str,
    preset: str,
) -> None:
    cfg = CPPNConfig(
        render_size=32,
        init_hidden_nodes=3,
        color_mode=color_mode,
        activation_preset=preset,
        radial_scale=1.4 if preset == "picbreeder" else 1.0,
    )
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(42)
    neat_cfg = NEATConfig(add_node_rate=0.5, add_conn_rate=0.6)

    # Heterogeneous batch: varying depths (0..5), disabled edges, and parallel duplicate edges
    genomes: list[Genome] = []
    for idx in range(8):
        g = create_initial_genome(cfg, tracker, rng)
        for _ in range(idx % 4):
            mutate_genome(g, neat_cfg, cfg, tracker, rng)
        if idx == 0:
            # All-disabled genome (depth 0 / bias-only outputs)
            for c in g.connections.values():
                c.enabled = False
        elif idx % 2 == 1:
            enabled = get_sorted_enabled_connections(g)
            if enabled:
                c0 = enabled[0]
                dup_id = max(g.connections.keys()) + 50
                g.connections[dup_id] = ConnGene(
                    in_id=c0.in_id,
                    out_id=c0.out_id,
                    weight=0.63,
                    enabled=True,
                    innovation_id=dup_id,
                )
        genomes.append(g)

    # Exercise preset-divergent activations explicitly on one genome
    for hid, act_name in zip(genomes[-1].hidden_ids(), ("gaussian", "sin", "cos", "sigmoid")):
        genomes[-1].nodes[hid].activation_id = ACTIVATION_NAME_TO_ID[act_name]

    batched = renderer.render_batch(genomes, render_size=32)
    ref = torch.stack(
        [renderer.render_single_reference(g, render_size=32) for g in genomes],
        dim=0,
    )

    assert batched.shape == (len(genomes), 3, 32, 32)
    max_diff = float((batched - ref).abs().max().item())
    assert max_diff < 1e-5, f"render_batch vs render_single_reference diff={max_diff:.3e}"


# ---------------------------------------------------------------------------
# 2. CPPNRenderer.render_weight_batch == naive clone reference (< 1e-5)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("color_mode", ["rgb", "hsv", "picbreeder_hsv"])
@pytest.mark.parametrize("preset", ["default", "picbreeder"])
def test_render_weight_batch_and_sweeps_match_naive_clone_reference(
    color_mode: str,
    preset: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renderer, genome = _make_mutated_genome(
        color_mode=color_mode,
        activation_preset=preset,
        seed=37,
        mutations=7,
        add_duplicate_edge=True,
    )
    enabled = get_sorted_enabled_connections(genome)
    orig_weights = [c.weight for c in enabled]
    deltas = torch.linspace(-2.0, 2.0, steps=11)

    # Naive clone reference for single-weight sweep on conn 0 (which has a duplicate parallel edge!)
    target_innov = enabled[0].innovation_id
    naive_single_genomes: list[Genome] = []
    for d in deltas.tolist():
        gc = genome.clone()
        gc.connections[target_innov].weight = orig_weights[0] + d
        naive_single_genomes.append(gc)
    ref_single = renderer.render_batch(naive_single_genomes, render_size=32)

    # Naive clone reference for random direction sweep
    gen = torch.Generator(device="cpu").manual_seed(77)
    raw_dir = torch.randn((len(enabled),), generator=gen, dtype=torch.float32)
    unit_dir = raw_dir / float(torch.linalg.norm(raw_dir, ord=2).item())
    naive_dir_genomes: list[Genome] = []
    for d in deltas.tolist():
        gc = genome.clone()
        for c, w0, ui in zip(enabled, orig_weights, unit_dir.tolist()):
            gc.connections[c.innovation_id].weight = w0 + d * ui
        naive_dir_genomes.append(gc)
    ref_dir = renderer.render_batch(naive_dir_genomes, render_size=32)

    # Verify ZERO Genome.clone() calls during render_weight_batch & sweep helpers
    clone_calls = 0
    orig_clone = Genome.clone

    def _counting_clone(self: Genome, *args: Any, **kwargs: Any) -> Genome:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    monkeypatch.setattr(Genome, "clone", _counting_clone)

    base_w = torch.tensor(orig_weights, dtype=torch.float32)
    w_batch = base_w.unsqueeze(0).repeat(len(deltas), 1)
    w_batch[:, 0] = base_w[0] + deltas
    got_rwb = renderer.render_weight_batch(genome, w_batch, render_size=32)
    got_single = sweep_single_weight(genome, conn_idx=0, deltas=deltas, renderer=renderer, render_size=32)
    got_dir = sweep_weight_direction(genome, raw_dir, deltas, renderer, render_size=32)

    assert clone_calls == 0, f"Expected 0 Genome.clone() calls, saw {clone_calls}"
    assert float((got_rwb - ref_single).abs().max().item()) < 1e-5
    assert float((got_single - ref_single).abs().max().item()) < 1e-5
    assert float((got_dir - ref_dir).abs().max().item()) < 1e-5
    assert [c.weight for c in get_sorted_enabled_connections(genome)] == orig_weights


def test_render_weight_batch_zero_enabled_edges_and_analyze_weight_space_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renderer, genome = _make_mutated_genome(color_mode="rgb", seed=51, mutations=5)

    # Zero-enabled-edge genome support (E == 0)
    empty_g = genome.clone()
    for c in empty_g.connections.values():
        c.enabled = False
    ref_empty = renderer.render_batch([empty_g, empty_g], render_size=24)
    got_empty = renderer.render_weight_batch(empty_g, torch.empty((2, 0), dtype=torch.float32), render_size=24)
    assert float((ref_empty - got_empty).abs().max().item()) < 1e-5

    # Verify analyze_genome_weight_space performs 0 clones and reuses delta=0.0 encoding
    class _CountingPixelEncoder(BaseEncoder):
        def __init__(self) -> None:
            self._inner = PixelEncoder(target_size=16, device="cpu")
            self.dim = self._inner.dim
            self.device = self._inner.device
            self.jitter_images_encoded = 0

        @torch.no_grad()
        def encode(self, images: torch.Tensor) -> torch.Tensor:
            return self._inner.encode(images)

        @torch.no_grad()
        def encode_with_jitter(
            self,
            images: torch.Tensor,
            num_views: int = 2,
            max_shift_px: float = 1.0,
        ) -> EncodedBatch:
            self.jitter_images_encoded += int(images.shape[0])
            return self._inner.encode_with_jitter(images, num_views=num_views, max_shift_px=max_shift_px)

    clone_calls = 0
    orig_clone = Genome.clone

    def _counting_clone(self: Genome, *args: Any, **kwargs: Any) -> Genome:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    monkeypatch.setattr(Genome, "clone", _counting_clone)

    enc = _CountingPixelEncoder()
    deltas = torch.linspace(-2.0, 2.0, steps=9)  # contains delta == 0.0 at index 4
    report = analyze_genome_weight_space(
        genome=genome,
        renderer=renderer,
        encoder=enc,
        deltas=deltas,
        top_k=4,
        render_size=24,
        jitter_views=2,
    )

    assert clone_calls == 0, f"analyze_genome_weight_space called Genome.clone() {clone_calls} times"
    # Base image (1) + top_k * (len(deltas) - 1) non-zero frames (delta==0 reused!)
    expected_jitter_imgs = 1 + report.top_k * (len(deltas) - 1)
    assert enc.jitter_images_encoded == expected_jitter_imgs


# ---------------------------------------------------------------------------
# 3. Prefix-cached sweep_layer_column == naive sequential sweep (< 1e-5)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _naive_sweep_layer_column(
    model: LayerizedCPPN | ReLUCPPN,
    layer_idx: int,
    col_idx: int,
    direction: torch.Tensor,
    deltas: torch.Tensor,
    render_size: int,
) -> torch.Tensor:
    layer = model.layers[layer_idx]
    assert isinstance(layer, torch.nn.Linear)
    u = direction.detach().float().reshape(-1)
    norm = float(torch.linalg.norm(u, ord=2).item())
    u = (u / norm).to(device=layer.weight.device, dtype=layer.weight.dtype)
    orig_col = layer.weight[:, col_idx].detach().clone()
    frames: list[torch.Tensor] = []
    try:
        for d in deltas.tolist():
            layer.weight[:, col_idx].copy_(orig_col + d * u)
            frames.append(model(render_size=render_size)[0].detach().cpu())
    finally:
        layer.weight[:, col_idx].copy_(orig_col)
    return torch.stack(frames, dim=0)


@pytest.mark.parametrize("color_mode", ["rgb", "hsv", "picbreeder_hsv"])
@pytest.mark.parametrize("preset", ["default", "picbreeder"])
def test_prefix_cached_sweep_layer_column_matches_naive_both_models(
    color_mode: str,
    preset: str,
) -> None:
    renderer, genome = _make_mutated_genome(
        color_mode=color_mode,
        activation_preset=preset,
        seed=61,
        mutations=9,
    )
    layerized = LayerizedCPPN(genome, renderer)
    relu = ReLUCPPN(layerized.layer_widths, renderer, seed=61)
    num_layers = layerized.num_layers
    assert num_layers >= 2

    deltas = torch.linspace(-1.5, 1.5, steps=11)
    test_layers = sorted({0, num_layers // 2, num_layers - 1})
    gen = torch.Generator(device="cpu").manual_seed(123)

    for model in (layerized, relu):
        orig_params = [p.detach().clone() for p in model.parameters()]
        for li in test_layers:
            in_dim = model.layer_widths[li]
            out_dim = model.layer_widths[li + 1]
            col_idx = min(1, in_dim - 1)
            u = torch.randn((out_dim,), generator=gen, dtype=torch.float32)

            ref = _naive_sweep_layer_column(model, li, col_idx, u, deltas, render_size=32)
            got_full = sweep_layer_column(model, li, col_idx, u, deltas, render_size=32)
            # Force multi-chunk execution to validate chunking boundary logic
            got_chunked = sweep_layer_column(
                model,
                li,
                col_idx,
                u,
                deltas,
                render_size=32,
                max_chunk_elements=25_000,
            )

            diff_full = float((ref - got_full).abs().max().item())
            diff_chunked = float((ref - got_chunked).abs().max().item())
            assert diff_full < 1e-5, (
                f"{type(model).__name__} ({color_mode}/{preset}) layer {li}: diff={diff_full:.3e}"
            )
            assert diff_chunked < 1e-5, (
                f"{type(model).__name__} chunked ({color_mode}/{preset}) layer {li}: diff={diff_chunked:.3e}"
            )

        # Model parameters strictly non-mutated
        for p_orig, p_now in zip(orig_params, model.parameters()):
            assert torch.equal(p_orig, p_now.detach())


def test_deduplicate_novel_maps_preallocated_matches_reference_and_sweep_zero_reuse() -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)
    seed_inputs = torch.randn((4, 16, 16), generator=gen)
    seed_inputs[3].fill_(1.0)  # constant bias channel

    # Mix of novel maps, near-duplicates of inputs/earlier layers, and constant maps
    l1 = torch.stack(
        [
            seed_inputs[0] * 2.5 + 0.3,  # duplicate of input 0 (|rho| == 1)
            torch.randn((16, 16), generator=gen),  # novel #1
            torch.full((16, 16), 0.42),  # constant
            torch.randn((16, 16), generator=gen),  # novel #2
        ],
        dim=0,
    )
    l2 = torch.stack(
        [
            -l1[1] * 0.7 + 1.1,  # anti-correlated duplicate of l1[1] (|rho| == 1)
            torch.randn((16, 16), generator=gen),  # novel #3
        ],
        dim=0,
    )

    total_novel, masks, per_layer = _deduplicate_novel_maps(
        [l1, l2],
        seed_input_maps=seed_inputs,
        corr_threshold=0.98,
    )
    assert total_novel == 3
    assert per_layer == [2, 1]
    assert masks[0].tolist() == [False, True, False, True]
    assert masks[1].tolist() == [False, True]

    # Verify run_layer_column_sweeps reuses base_enc for delta == 0.0 across all sweeps
    renderer, genome = _make_mutated_genome(color_mode="hsv", seed=73, mutations=5)
    model = LayerizedCPPN(genome, renderer)

    class _CountingEncoder(BaseEncoder):
        def __init__(self) -> None:
            self._inner = PixelEncoder(target_size=16, device="cpu")
            self.dim = self._inner.dim
            self.device = self._inner.device
            self.jitter_images_encoded = 0

        @torch.no_grad()
        def encode(self, images: torch.Tensor) -> torch.Tensor:
            return self._inner.encode(images)

        @torch.no_grad()
        def encode_with_jitter(
            self,
            images: torch.Tensor,
            num_views: int = 2,
            max_shift_px: float = 1.0,
        ) -> EncodedBatch:
            self.jitter_images_encoded += int(images.shape[0])
            return self._inner.encode_with_jitter(images, num_views=num_views, max_shift_px=max_shift_px)

    enc = _CountingEncoder()
    deltas = torch.linspace(-1.5, 1.5, steps=9)
    rep = run_layer_column_sweeps(model, renderer, enc, num_sweeps=5, deltas=deltas, render_size=24, seed=42)
    assert rep.num_sweeps == 5
    # 1 base image + 5 * 8 non-zero delta frames (5 delta==0 frames skipped!)
    assert enc.jitter_images_encoded == 1 + 5 * (len(deltas) - 1)


# ---------------------------------------------------------------------------
# 4. IncrementalArchiveStats.effective_rank == effective_rank(Z) (< 1e-3)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [32, 128, 384])
def test_incremental_archive_stats_matches_batch_across_resizes(dim: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(1000 + dim)
    stats = IncrementalArchiveStats(dim=dim, initial_capacity=8)
    assert stats.capacity == 8

    # Construct non-trivial low-rank + isotropic embeddings spanning N < d, N ~ d, and N > d
    basis = torch.randn((dim, min(24, dim)), generator=gen, dtype=torch.float32)
    chunks: list[torch.Tensor] = []
    gens_all: list[int] = []
    batch_sizes = [1, 3, 5, 7, 12, 16, 24, 32, 48, 64, 96, 128, 160]

    for g_idx, m in enumerate(batch_sizes):
        coeffs = torch.randn((m, basis.shape[1]), generator=gen, dtype=torch.float32)
        noise = 0.15 * torch.randn((m, dim), generator=gen, dtype=torch.float32)
        z_batch = torch.nn.functional.normalize(coeffs @ basis.T + noise, p=2, dim=-1)
        chunks.append(z_batch)
        gens_all.extend([g_idx * 4] * m)
        stats.append(z_batch, gen=g_idx * 4)

        z_all = torch.cat(chunks, dim=0)
        assert len(stats) == z_all.shape[0]
        assert stats.archive_tensor().data_ptr() == stats._buf.data_ptr()

        # Check effective_rank parity across N < d, N == d, and N > d (and every resize boundary)
        got_er = stats.effective_rank()
        ref_er = effective_rank(z_all)
        assert abs(got_er - ref_er) < 1e-3, (
            f"dim={dim} N={len(stats)}: IncrementalArchiveStats erank={got_er:.6f} vs ref={ref_er:.6f}"
        )

    # Confirm multiple doubling resizes actually occurred (8 -> 16 -> ... -> >= sum(batch_sizes))
    total_n = sum(batch_sizes)
    assert len(stats) == total_n
    assert stats.capacity >= total_n
    assert stats.capacity > 8

    z_full = torch.cat(chunks, dim=0)
    assert abs(stats.mean_pairwise_cosine_distance() - mean_pairwise_cosine_distance(z_full)) < 1e-5
    assert abs(stats.koleo_entropy() - koleo_entropy(z_full)) < 1e-5

    # Revisit rate exact parity
    cur_z = torch.cat([z_full[:4], torch.randn((4, dim), generator=gen)], dim=0)
    cur_gen = gens_all[-1] + 5
    got_rev = stats.revisit_rate(cur_z, current_gen=cur_gen, min_gen_gap=20, cos_threshold=0.95)
    ref_rev = revisit_rate(cur_z, z_full, gens_all, current_gen=cur_gen, min_gen_gap=20, cos_threshold=0.95)
    assert abs(got_rev - ref_rev) < 1e-6

    # load_from_tensor round-trip parity
    stats_reloaded = IncrementalArchiveStats(dim=dim, initial_capacity=4)
    stats_reloaded.load_from_tensor(z_full, gens=gens_all)
    assert abs(stats_reloaded.effective_rank() - effective_rank(z_full)) < 1e-3
    assert abs(stats_reloaded.mean_pairwise_cosine_distance() - stats.mean_pairwise_cosine_distance()) < 1e-6
    assert abs(
        stats_reloaded.revisit_rate(cur_z, current_gen=cur_gen, min_gen_gap=20, cos_threshold=0.95)
        - ref_rev
    ) < 1e-6


# ---------------------------------------------------------------------------
# 5. ExplorerState hybrid PNG cache hit & invalidation + Tab 1 zero-clone check
# ---------------------------------------------------------------------------
def test_explorer_hybrid_png_cache_hits_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pop_size = 6
    state = ExplorerState(
        project_root=tmp_path,
        encoder_backend="pixel",
        device="cpu",
        hybrid_pop_size=pop_size,
        hybrid_render_size=32,
        hybrid_seed=77,
    )

    render_calls = 0
    orig_render = state.session.render_candidate_png

    def _counting_render(index: int, size: int | None = None) -> bytes:
        nonlocal render_calls
        render_calls += 1
        return orig_render(index, size=size)

    monkeypatch.setattr(state.session, "render_candidate_png", _counting_render)

    # First fetch encodes all pop_size candidates once
    s0 = state.get_hybrid_state()
    assert render_calls == pop_size
    assert s0["generation"] == 0
    b64_gen0 = [c["image_b64"] for c in s0["candidates"]]
    assert all(b.startswith("data:image/png;base64,") for b in b64_gen0)

    # Repeated state fetches, star toggles, lambda slider drags, and clear_prefs: 0 re-encodes!
    s_repeat = state.get_hybrid_state()
    s_star1 = state.hybrid_toggle_star(0)
    s_star2 = state.hybrid_toggle_star(2)
    s_lam1 = state.hybrid_set_lambda(1.75)
    s_lam2 = state.hybrid_set_lambda(0.25)
    s_clear = state.hybrid_clear_prefs()

    assert render_calls == pop_size, f"Expected 0 PNG re-encodes on star/lambda/clear, got {render_calls - pop_size}"
    for resp in (s_repeat, s_star1, s_star2, s_lam1, s_lam2, s_clear):
        assert [c["image_b64"] for c in resp["candidates"]] == b64_gen0
        assert set(resp.keys()) == set(s0.keys())

    # Evolve invalidates cache & re-encodes exactly once for generation 1
    s1 = state.hybrid_evolve(starred_indices=[0], lambda_prag=1.5)
    assert s1["generation"] == 1
    assert render_calls == 2 * pop_size
    b64_gen1 = [c["image_b64"] for c in s1["candidates"]]

    # Subsequent star & lambda on generation 1 hit the gen-1 cache (0 re-encodes)
    s1_star = state.hybrid_toggle_star(1)
    s1_lam = state.hybrid_set_lambda(2.5)
    assert render_calls == 2 * pop_size
    assert [c["image_b64"] for c in s1_star["candidates"]] == b64_gen1
    assert [c["image_b64"] for c in s1_lam["candidates"]] == b64_gen1

    # Reset invalidates cache (even when resetting gen 0 -> gen 0 with identical seed!)
    s_reset1 = state.hybrid_reset(seed=99)
    assert s_reset1["generation"] == 0
    assert render_calls == 3 * pop_size
    b64_r1 = [c["image_b64"] for c in s_reset1["candidates"]]

    s_reset2 = state.hybrid_reset(seed=99)
    assert s_reset2["generation"] == 0
    assert render_calls == 4 * pop_size
    assert [c["image_b64"] for c in s_reset2["candidates"]] == b64_r1

    # Verify Tab 1 checkpoint sensitivity screen & live render perform 0 Genome.clone() calls
    ckpt_dir = tmp_path / "outputs" / "paper1" / "hero_run" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _, sample_genome = _make_mutated_genome(color_mode="hsv", seed=19, mutations=6)
    torch.save(
        {
            "generation": 199,
            "population": [sample_genome],
            "config": {"cppn": {"render_size": 64, "color_mode": "hsv"}},
        },
        ckpt_dir / "gen_0199.pt",
    )

    clone_calls = 0
    orig_clone = Genome.clone

    def _counting_clone(self: Genome, *args: Any, **kwargs: Any) -> Genome:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    monkeypatch.setattr(Genome, "clone", _counting_clone)

    info = state.get_checkpoint_info("hero_run/checkpoints/gen_0199.pt", genome_idx=0, top_k=6)
    assert len(info["top_weights"]) >= 1
    png = state.render_weight_png("hero_run/checkpoints/gen_0199.pt", deltas={0: 1.25}, genome_idx=0, size=64)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert clone_calls == 0, f"Expected 0 Genome.clone() calls in Tab 1 explorer, saw {clone_calls}"

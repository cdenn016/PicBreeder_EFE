"""Non-tautological regression tests for all Visual Package audit fixes.

Covers:
  - CRITICAL: VC-01, VC-02
  - HIGH Core & NaN Hardening: VC-04, VC-05, VC-06 (+ Seam 1 / VC-12), VC-07, VC-08, VC-09
  - HIGH Engine & Diagnostics: VE-01, VE-02, VE-03, VE-04, VE-05 / VC-10 (Seam 2), VE-09
  - HIGH App, Checkpoints, Security & Scripts: VA-01, VA-02, VA-05, VA-06, VA-07, VA-08, VA-09
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pickle
import random
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.app.hybrid_efe import HybridEfeSession
from efe_picbreeder.app.server import (
    ExplorerState,
    _is_valid_population_checkpoint,
    create_server,
)
from efe_picbreeder.config import (
    CPPNConfig,
    EncoderConfig,
    NEATConfig,
    SelectionConfig,
    load_config,
)
from efe_picbreeder.cppn import (
    CPPNRenderer,
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
    Speciator,
    boltzmann_select,
    create_initial_genome,
    crossover,
    reproduce_population,
)
from efe_picbreeder.diagnostics.layerize import (
    LayerizedCPPN,
    extract_layer_maps_and_pca,
)
from efe_picbreeder.diagnostics.logger import RunLogger, safe_load_checkpoint
from efe_picbreeder.diagnostics.semantic_emergence import (
    summarize_ufr_audits,
    zscore_1d as diag_zscore_1d,
)
from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.encoder.pixel import PixelEncoder
from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive
from efe_picbreeder.engine.cascading_exaptation import (
    CascadeLineageTracker,
    CascadingConfig,
    CascadingExaptationRunner,
)
from efe_picbreeder.engine.exaptation import (
    DetailAwareEoTCritic,
    ExaptationBurstConfig,
    ExaptationBurstRunner,
)
from efe_picbreeder.engine.runner import build_encoder, build_observer
from efe_picbreeder.observer.baselines import PixelSurprisalObserver
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.rnd_ensemble import RndEnsembleObserver
from efe_picbreeder.observer.semantic_efe import (
    compute_eot_pragmatic_utility,
    zscore_1d as obs_zscore_1d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    mod_name = f"_audit_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# VC-01: PixelEncoder + PixelSurprisalObserver non-collapse & noise ordering
# ---------------------------------------------------------------------------


def test_vc01_pixel_surprisal_no_collapse_and_noise_ordering() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "baseline_a_pixel_surprisal.yaml")
    assert cfg.encoder.pixel_normalize is False
    assert cfg.observer.pixel_surprisal_static is False

    enc = build_encoder(cfg, torch.device("cpu"))
    assert isinstance(enc, PixelEncoder)
    assert enc.normalize is False

    gen = torch.Generator().manual_seed(123)
    black = torch.zeros(1, 3, 32, 32)
    gray50 = torch.full((1, 3, 32, 32), 0.5)
    white = torch.ones(1, 3, 32, 32)
    yy = torch.linspace(0.0, 1.0, 32).view(1, 1, 32, 1).expand(1, 3, 32, 32)
    iid_noise = torch.rand(1, 3, 32, 32, generator=gen)

    imgs = torch.cat([black, gray50, white, yy, iid_noise], dim=0)
    batch = enc.encode_with_jitter(imgs, num_views=1)

    # Distinct solid grayscales MUST NOT collapse onto the same vector
    assert not torch.allclose(batch.embeddings[1], batch.embeddings[2])
    assert not torch.allclose(batch.embeddings[0], batch.embeddings[2])

    # Static and online modes both give IID noise >> ramp > flat solids (== 0)
    for static_flag in (True, False):
        obs = PixelSurprisalObserver(
            embed_dim=enc.dim,
            static=static_flag,
            update_steps=10,
            lr=1e-2,
            seed=42,
            device="cpu",
        )
        out = obs.score(batch)
        s = out.score.tolist()
        assert abs(s[0]) < 1e-6 and abs(s[1]) < 1e-6 and abs(s[2]) < 1e-6
        assert s[4] > s[3] > s[2], f"Expected noise > ramp > white, got {s}"
        assert s[4] > 0.05

    # Online observer (default config) lowers surprisal on seen structured stimulus
    obs_online = build_observer(cfg, enc.dim, torch.device("cpu"))
    assert isinstance(obs_online, PixelSurprisalObserver)
    assert obs_online.static is False
    # Structured checkerboard-like pattern
    xx = torch.linspace(-1.0, 1.0, 32).view(1, 1, 1, 32)
    y_grid = torch.linspace(-1.0, 1.0, 32).view(1, 1, 32, 1)
    structured = (0.5 + 0.5 * torch.sin(6.0 * xx) * torch.cos(6.0 * y_grid)).expand(1, 3, 32, 32).clone()
    struct_batch = enc.encode_with_jitter(structured, num_views=1)
    before = float(obs_online.score(struct_batch).score[0].item())
    for g in range(5):
        obs_online.update(struct_batch, [0], generation=g)
    after = float(obs_online.score(struct_batch).score[0].item())
    assert after < before * 0.5
    # IID noise still far exceeds solid white after online updates
    after_all = obs_online.score(batch).score.tolist()
    assert after_all[4] > after_all[2] + 0.04


# ---------------------------------------------------------------------------
# VC-02: RndEnsembleObserver d=384 unit-sphere scaling, smooth log_var, no double-count
# ---------------------------------------------------------------------------


def test_vc02_rnd_ensemble_unit_sphere_scale_and_logvar_gradients() -> None:
    torch.manual_seed(0)
    obs = RndEnsembleObserver(
        embed_dim=384,
        hidden_dim=256,
        out_dim=64,
        ensemble_size=3,
        sigma_min_sq=0.01,
        sigma_max_sq=10.0,
        alpha_jit=2.0,
        lr=2e-3,
        update_steps=6,
        batch_size=16,
        use_replay=False,
        seed=42,
        device="cpu",
    )
    z = F.normalize(torch.randn(24, 384), p=2, dim=-1)
    views = F.normalize(z.unsqueeze(1) + 0.05 * torch.randn(24, 2, 384), p=2, dim=-1)
    jit = ((views - views.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=1)
    batch = EncodedBatch(embeddings=z, view_embeddings=views, jitter_var=jit)

    # Target MLP output variance on d=384 unit sphere must be O(1), not collapsed (~0.0013)
    with torch.no_grad():
        y_t = obs.target_net(z)
    assert float(y_t.var(dim=0).mean().item()) > 0.1

    # Epistemic & aleatoric uncertainties must be on compatible scales
    sc0 = obs.score(batch)
    assert float(sc0.epistemic.mean().item()) / max(float(sc0.aleatoric.mean().item()), 1e-8) > 0.25

    # Run several updates and confirm log_var head STILL receives nonzero gradients (no hard-clamp death)
    for g in range(5):
        obs.update(batch, list(range(12)), generation=g)

    member = obs.members[0]
    member.zero_grad(set_to_none=True)
    with torch.no_grad():
        target_y = obs.target_net(z)
    pred_mu, pred_log_var = member(z)
    pred_var = torch.exp(pred_log_var)
    loss = (0.5 * (pred_log_var + (target_y - pred_mu) ** 2 / pred_var)).mean()
    loss.backward()
    out_bias_grad = member.net[-1].bias.grad
    assert out_bias_grad is not None
    log_var_bias_grad = out_bias_grad[obs.out_dim :]
    assert float(log_var_bias_grad.abs().min().item()) > 1e-4

    # No jitter double-counting: when alpha_jit > 0, update() uses base embeddings only
    obs_a = RndEnsembleObserver(embed_dim=32, hidden_dim=32, out_dim=8, ensemble_size=2, alpha_jit=2.0, update_steps=3, use_replay=False, seed=7)
    obs_b = RndEnsembleObserver(embed_dim=32, hidden_dim=32, out_dim=8, ensemble_size=2, alpha_jit=2.0, update_steps=3, use_replay=False, seed=7)
    z32 = F.normalize(torch.randn(8, 32), p=2, dim=-1)
    views_1 = F.normalize(z32.unsqueeze(1) + 0.01 * torch.randn(8, 2, 32), p=2, dim=-1)
    views_2 = F.normalize(z32.unsqueeze(1) + 0.50 * torch.randn(8, 2, 32), p=2, dim=-1)
    obs_a.update(EncodedBatch(embeddings=z32, view_embeddings=views_1), [0, 1, 2, 3], generation=0)
    obs_b.update(EncodedBatch(embeddings=z32, view_embeddings=views_2), [0, 1, 2, 3], generation=0)
    for pa, pb in zip(obs_a.members[0].parameters(), obs_b.members[0].parameters()):
        assert torch.allclose(pa, pb, atol=1e-6)


# ---------------------------------------------------------------------------
# VC-04 & VC-05: NaN / Inf hardening in RffBlrObserver & RndEnsembleObserver
# ---------------------------------------------------------------------------


def test_vc04_rff_blr_nan_trap_guard() -> None:
    obs = RffBlrObserver(embed_dim=16, num_features=64, alpha_jit=2.0, seed=42)
    z = F.normalize(torch.randn(4, 16), p=2, dim=-1)
    z[0, 3] = float("nan")
    z[1, 5] = float("inf")
    jit = torch.tensor([0.0, 0.0, float("nan"), 0.01])
    batch = EncodedBatch(embeddings=z, jitter_var=jit)

    out = obs.score(batch)
    assert out.score[0].item() == float("-inf")
    assert out.score[1].item() == float("-inf")
    assert out.score[2].item() == float("-inf")  # NaN jitter_var also rejected safely
    assert out.epistemic[0].item() == 0.0
    assert out.epistemic[1].item() == 0.0
    assert out.epistemic[2].item() == 0.0
    assert math.isfinite(out.score[3].item())

    # Selection must never choose NaN/Inf candidates
    sel_cfg = SelectionConfig(num_parents=1, beta=1.0, adaptive_beta=False)
    res = boltzmann_select(out.score, sel_cfg, generator=torch.Generator().manual_seed(0))
    assert float(res.probabilities[0].item()) == 0.0
    assert float(res.probabilities[1].item()) == 0.0
    assert float(res.probabilities[2].item()) == 0.0
    assert res.parent_indices == [3]

    # Update with non-finite rows must keep precision & covariance finite
    obs.update(batch, [0, 1, 2, 3], generation=0)
    assert torch.isfinite(obs.precision).all()
    assert torch.isfinite(obs.covariance).all()


def test_vc05_rnd_ensemble_nan_hardening() -> None:
    obs = RndEnsembleObserver(
        embed_dim=16,
        hidden_dim=32,
        out_dim=8,
        ensemble_size=2,
        update_steps=3,
        batch_size=4,
        use_replay=True,
        seed=42,
    )
    z = F.normalize(torch.randn(4, 16), p=2, dim=-1)
    z[0, 0] = float("nan")
    z[1, 0] = float("-inf")
    batch = EncodedBatch(embeddings=z, jitter_var=torch.tensor([0.0, 0.0, 0.01, 0.02]))

    out = obs.score(batch)
    assert out.score[0].item() == float("-inf")
    assert out.score[1].item() == float("-inf")
    assert out.epistemic[0].item() == 0.0
    assert math.isfinite(out.score[2].item()) and math.isfinite(out.score[3].item())

    # Update with partial-NaN and all-NaN batches must never poison weights or replay
    obs.update(batch, [0, 1, 2, 3], generation=0)
    all_nan = EncodedBatch(embeddings=torch.full((2, 16), float("nan")))
    obs.update(all_nan, [0, 1], generation=1)
    for m in obs.members:
        for p in m.parameters():
            assert torch.isfinite(p).all()
    assert len(obs.replay) == 2  # only the 2 finite rows added
    assert torch.isfinite(obs.replay._embeddings[: len(obs.replay)]).all()


# ---------------------------------------------------------------------------
# VC-06 + Seam 1 + VC-12: zscore_1d & Boltzmann selection NaN safety
# ---------------------------------------------------------------------------


def test_vc06_zscore_dedup_float64_and_selection_nan_safety() -> None:
    assert diag_zscore_1d is obs_zscore_1d

    x64 = torch.tensor([1.0, 2.0, 3.0, float("nan"), float("inf")], dtype=torch.float64)
    z64 = obs_zscore_1d(x64)
    assert z64.dtype == torch.float64
    assert torch.isfinite(z64[:3]).all()
    assert abs(float(z64[1].item())) < 1e-12
    assert float(z64[2].item()) > 1.0 and float(z64[0].item()) < -1.0
    assert z64[3].item() == float("-inf")
    assert z64[4].item() == float("-inf")

    # Small beta=0.1 must still assign exact 0 probability to NaN/Inf candidates
    scores = torch.tensor([float("nan"), 0.5, 0.6, float("-inf")])
    sel_cfg = SelectionConfig(num_parents=2, beta=0.1, adaptive_beta=False)
    for s in range(25):
        sel = boltzmann_select(scores, sel_cfg, generator=torch.Generator().manual_seed(s))
        assert float(sel.probabilities[0].item()) == 0.0
        assert float(sel.probabilities[3].item()) == 0.0
        assert 0 not in sel.parent_indices
        assert 3 not in sel.parent_indices


# ---------------------------------------------------------------------------
# VC-07, VC-08, VC-09: NEAT crossover, species sharing, config cleanup
# ---------------------------------------------------------------------------


def test_vc07_neat_crossover_node_genes_ties_and_caps() -> None:
    cfg = CPPNConfig(init_hidden_nodes=0)
    tracker = InnovationTracker()
    base = create_initial_genome(cfg, tracker, rng=random.Random(1))

    # Add a shared hidden node (id=10) with different activation & bias in p1 vs p2
    p1 = base.clone(new_genome_id=10)
    p2 = base.clone(new_genome_id=20)
    p1.nodes[10] = NodeGene(10, NodeKind.HIDDEN, activation_id=0, bias=-1.5)
    p2.nodes[10] = NodeGene(10, NodeKind.HIDDEN, activation_id=1, bias=+1.5)
    c_in = tracker.get_conn_innovation(0, 10)
    c_out = tracker.get_conn_innovation(10, 4)
    p1.connections[c_in] = ConnGene(in_id=0, out_id=10, weight=1.0, enabled=True, innovation_id=c_in)
    p1.connections[c_out] = ConnGene(in_id=10, out_id=4, weight=1.0, enabled=True, innovation_id=c_out)
    p2.connections[c_in] = ConnGene(in_id=0, out_id=10, weight=0.5, enabled=True, innovation_id=c_in)
    p2.connections[c_out] = ConnGene(in_id=10, out_id=4, weight=0.5, enabled=True, innovation_id=c_out)

    # Add distinct disjoint hidden nodes & edges to exceed max_nodes/max_conns on ties
    for k in range(5):
        nid1 = 20 + k
        p1.nodes[nid1] = NodeGene(nid1, NodeKind.HIDDEN, activation_id=0, bias=0.1)
        inn1 = tracker.get_conn_innovation(0, nid1)
        p1.connections[inn1] = ConnGene(in_id=0, out_id=nid1, weight=0.4, enabled=True, innovation_id=inn1)
        nid2 = 40 + k
        p2.nodes[nid2] = NodeGene(nid2, NodeKind.HIDDEN, activation_id=1, bias=-0.1)
        inn2 = tracker.get_conn_innovation(1, nid2)
        p2.connections[inn2] = ConnGene(in_id=1, out_id=nid2, weight=-0.4, enabled=True, innovation_id=inn2)

    seen_acts = set()
    seen_p1_disjoint = False
    seen_p2_disjoint = False
    max_nodes = 10
    max_conns = len(base.connections) + 4
    for s in range(40):
        child = crossover(
            p1,
            p2,
            score1=1.0,
            score2=1.0,
            tracker=tracker,
            rng=random.Random(s),
            max_nodes=max_nodes,
            max_conns=max_conns,
        )
        assert child.num_nodes <= max_nodes
        assert len(child.connections) <= max_conns
        if 10 in child.nodes:
            seen_acts.add(child.nodes[10].activation_id)
        if any(20 <= nid < 25 for nid in child.nodes):
            seen_p1_disjoint = True
        if any(40 <= nid < 45 for nid in child.nodes):
            seen_p2_disjoint = True

    assert seen_acts == {0, 1}, f"Matching node activation_id not crossed over: {seen_acts}"
    assert seen_p1_disjoint and seen_p2_disjoint, "Tie-breaking was asymmetric!"


def test_vc08_species_sharing_and_vc09_config_sigma0_sq(tmp_path: Path) -> None:
    cppn_cfg = CPPNConfig(init_hidden_nodes=0)
    tracker = InnovationTracker()
    rng = random.Random(0)
    pop = []
    for i in range(11):
        g = create_initial_genome(cppn_cfg, tracker, rng=rng)
        g.genome_id = i
        g.species_id = 0 if i < 10 else 1
        pop.append(g)
    scores = [1.0] * 11
    parents = list(range(11))

    def _rare_species_fraction(use_sharing: bool) -> float:
        neat_cfg = NEATConfig(
            elitism=0,
            crossover_rate=0.0,
            add_node_rate=0.0,
            add_conn_rate=0.0,
            toggle_conn_rate=0.0,
            activation_mutate_rate=0.0,
            use_species_sharing=use_sharing,
        )
        rare = 0
        total = 0
        for trial in range(30):
            kids = reproduce_population(
                population=pop,
                scores=scores,
                parent_indices=parents,
                pop_size=40,
                neat_cfg=neat_cfg,
                cppn_cfg=cppn_cfg,
                tracker=tracker,
                rng=random.Random(1000 + trial),
            )
            rare += sum(1 for k in kids if 10 in k.parent_ids)
            total += len(kids)
        return rare / total

    frac_no_share = _rare_species_fraction(False)
    frac_shared = _rare_species_fraction(True)
    # Without sharing: ~1/11 (~0.09); with sharing across 2 equal species: ~0.50
    assert frac_no_share < 0.16
    assert frac_shared > 0.35

    # VC-09: EncoderConfig has no sigma0_sq; all 12 configs load cleanly; legacy conflict raises ValueError
    assert not hasattr(EncoderConfig(), "sigma0_sq")
    yamls = sorted((REPO_ROOT / "configs").glob("*.yaml"))
    assert len(yamls) >= 12
    for y in yamls:
        cfg = load_config(y)
        assert cfg.observer.sigma0_sq > 0.0

    legacy_ok = tmp_path / "legacy_ok.yaml"
    legacy_ok.write_text("encoder:\n  sigma0_sq: 0.08\n", encoding="utf-8")
    assert load_config(legacy_ok).observer.sigma0_sq == pytest.approx(0.08)

    legacy_conflict = tmp_path / "legacy_conflict.yaml"
    legacy_conflict.write_text("encoder:\n  sigma0_sq: 0.08\nobserver:\n  sigma0_sq: 0.05\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting sigma0_sq"):
        load_config(legacy_conflict)


# ---------------------------------------------------------------------------
# VE-01, VE-02, VE-03, VE-04, VE-05, VE-09: Engine & Diagnostics
# ---------------------------------------------------------------------------


def test_ve01_coincident_branch_burst_preserves_branch_offspring() -> None:
    cppn_cfg = CPPNConfig(init_hidden_nodes=0)
    tracker = InnovationTracker()
    rng = random.Random(12)
    pop = [create_initial_genome(cppn_cfg, tracker, rng=rng) for _ in range(12)]
    for i, g in enumerate(pop):
        g.genome_id = 100 + i
    branch_tail_ids = [g.genome_id for g in pop[-4:]]
    refined = create_initial_genome(cppn_cfg, tracker, rng=rng)
    refined.genome_id = 999

    dummy = CascadingExaptationRunner.__new__(CascadingExaptationRunner)
    dummy.casc_cfg = CascadingConfig(
        burst_inject_exact=True,
        burst_inject_children=3,
        burst_inject_crossovers=0,
    )
    dummy.cfg = load_config(REPO_ROOT / "configs" / "semantic_branching_efe.yaml")
    dummy.cfg.neat.elitism = 2
    dummy.tracker = tracker
    dummy.rng = random.Random(42)
    dummy.archive = MultiNicheBranchingArchive()
    dummy.lineage = CascadeLineageTracker()
    dummy.lineage.register_initial(pop, generation=0)
    dummy.lineage.register_burst_elite(
        elite_genome=refined,
        source_genome_id=100,
        target_concept="eye",
        burst_id=1,
        generation=5,
    )

    out_pop = dummy._inject_burst_elite_into_population(
        next_pop=pop,
        rebased_elite=refined,
        current_population=pop,
        winner_idx=[0, 1],
        scores_list=[1.0] * len(pop),
        protected_tail=4,
    )
    assert dummy._last_injected_pop_count == 4
    # Tail 4 branch_offspring MUST survive untouched!
    assert [g.genome_id for g in out_pop[-4:]] == branch_tail_ids
    # Elites [0:2] MUST survive untouched!
    assert [g.genome_id for g in out_pop[:2]] == [100, 101]
    # Burst elite MUST be present in core slots [2:8]!
    core_ids = {g.genome_id for g in out_pop[2:8]}
    assert refined.genome_id in core_ids


def test_ve02_elitism_clone_preserves_burst_tag_and_no_phantom_count() -> None:
    tracker = CascadeLineageTracker()
    cppn_cfg = CPPNConfig(init_hidden_nodes=0)
    innov = InnovationTracker()
    parent_g = create_initial_genome(cppn_cfg, innov, rng=random.Random(1))
    parent_g.genome_id = 50
    tracker.register_burst_elite(
        elite_genome=parent_g,
        source_genome_id=10,
        target_concept="eye",
        burst_id=1,
        generation=20,
    )
    # Zero-mutation NEAT elitism clone keeps _is_elitism_clone=True
    kids = reproduce_population(
        population=[parent_g],
        scores=[1.0],
        parent_indices=[0],
        pop_size=2,
        neat_cfg=NEATConfig(elitism=1, crossover_rate=0.0),
        cppn_cfg=cppn_cfg,
        tracker=innov,
        rng=random.Random(2),
    )
    assert getattr(kids[0], "_is_elitism_clone", False) is True
    assert getattr(kids[1], "_is_elitism_clone", False) is False

    tracker.register_offspring(kids, generation=21)
    rec_elite = tracker.get(kids[0].genome_id)
    assert rec_elite is not None
    assert rec_elite.is_burst_refined is True
    assert rec_elite.burst_id == 1
    assert rec_elite.cascade_source_concept == "eye"

    rec_mut = tracker.get(kids[1].genome_id)
    assert rec_mut is not None
    assert rec_mut.is_burst_refined is False
    assert rec_mut.cascade_source_concept is None
    assert "eye" in rec_mut.ancestry_burst_tags


def test_ve03_early_output_excluded_and_ve09_wide_pca_and_nan_empty() -> None:
    cppn_cfg = CPPNConfig(render_size=16, color_mode="hsv", init_hidden_nodes=0)
    renderer = CPPNRenderer(cppn_cfg, device="cpu")
    tracker = InnovationTracker()

    # Build a genome with output node 4 at depth 1, and a 2-hidden-node chain into output 5 & 6 (depth 3)
    g = create_initial_genome(cppn_cfg, tracker, rng=random.Random(7))
    # Keep only 0->4 directly (depth 1), remove other edges into 4
    g.connections = {
        k: c for k, c in g.connections.items() if c.out_id != 4 or c.in_id == 0
    }
    g.nodes[10] = NodeGene(10, NodeKind.HIDDEN, activation_id=0, bias=0.1)
    g.nodes[11] = NodeGene(11, NodeKind.HIDDEN, activation_id=1, bias=-0.1)
    for u, v, w in [(0, 10, 1.2), (1, 10, -0.7), (10, 11, 1.1), (11, 5, 0.9), (11, 6, -0.8)]:
        inn = tracker.get_conn_innovation(u, v)
        g.connections[inn] = ConnGene(in_id=u, out_id=v, weight=w, enabled=True, innovation_id=inn)

    layerized = LayerizedCPPN(g, renderer)
    # Lossless forward equivalence preserved
    rgb_orig = renderer.render_batch([g], render_size=16)[0]
    rgb_lay = layerized.forward(render_size=16)[0]
    assert float((rgb_orig - rgb_lay).abs().max().item()) < 1e-5

    # Early output 4 & its pass-throughs MUST be excluded from hidden-layer audits
    rep = extract_layer_maps_and_pca(layerized, renderer, render_size=16)
    assert rep.num_structural_novel == 2  # exactly the 2 hidden nodes (10, 11)
    # B1: total_hidden_neurons counts only genuine structural hidden nodes (2), while
    # all_slot_total_hidden_neurons excludes early output 4 & its pass-through (12 - 2 == 10).
    assert rep.total_hidden_neurons == 2
    assert rep.all_slot_total_hidden_neurons == sum(layerized.layer_widths[1:-1]) - 2

    # VE-09: Wide hidden layer (w_l > size**2) must not crash PCA
    g_wide = create_initial_genome(cppn_cfg, tracker, rng=random.Random(8))
    for k in range(12):
        nid = 50 + k
        g_wide.nodes[nid] = NodeGene(nid, NodeKind.HIDDEN, activation_id=k % 3, bias=0.05 * k)
        c1 = tracker.get_conn_innovation(0, nid)
        c2 = tracker.get_conn_innovation(nid, 4)
        g_wide.connections[c1] = ConnGene(in_id=0, out_id=nid, weight=0.3 + 0.02 * k, enabled=True, innovation_id=c1)
        g_wide.connections[c2] = ConnGene(in_id=nid, out_id=4, weight=0.2, enabled=True, innovation_id=c2)
    lay_wide = LayerizedCPPN(g_wide, renderer)
    rep_wide = extract_layer_maps_and_pca(lay_wide, renderer, render_size=3)  # P=9 < w_l=12
    assert rep_wide.total_hidden_neurons >= 12
    assert len(rep_wide.per_layer_explained_var_ratio[0]) == 9

    # VE-09: L=1 (0 hidden nodes) returns NaN for hidden sym energy & summarize_ufr_audits excludes NaN
    g_shallow = create_initial_genome(cppn_cfg, tracker, rng=random.Random(9))
    lay_shallow = LayerizedCPPN(g_shallow, renderer)
    rep_shallow = extract_layer_maps_and_pca(lay_shallow, renderer, render_size=16)
    assert math.isnan(rep_shallow.raw_active_hidden_sym_energy)
    assert math.isnan(rep_shallow.pca_active_hidden_sym_energy)

    from types import SimpleNamespace

    _base_ufr = {
        "num_nodes": 7.0,
        "num_hidden_nodes": 0.0,
        "num_enabled_conns": 12.0,
        "max_depth": 1.0,
        "total_hidden_neurons": 0.0,
        "dense_num_parameters": 15.0,
        "num_structural_novel": 0.0,
        "num_novel_maps": 0.0,
        "novel_map_fraction": 0.0,
        "raw_active_hidden_sym_energy": float("nan"),
        "pca_active_hidden_sym_energy": float("nan"),
        "pca_weighted_hidden_sym_energy": float("nan"),
        "output_sym_energy": 0.5,
        "col_sweep_straightness": 0.9,
        "col_sweep_active_straightness": 0.9,
        "col_sweep_mid_jitter": 0.01,
        "col_sweep_active_mid_jitter": 0.01,
        "col_sweep_min_id_retention": 0.8,
        "col_sweep_sym_energy": 0.4,
    }
    summary = summarize_ufr_audits(
        [
            SimpleNamespace(**_base_ufr),
            SimpleNamespace(**{**_base_ufr, "raw_active_hidden_sym_energy": 0.4, "num_nodes": 10.0}),
            SimpleNamespace(**{**_base_ufr, "raw_active_hidden_sym_energy": 0.6, "num_nodes": 12.0}),
        ]
    )
    assert summary["raw_active_hidden_sym_energy"]["mean"] == pytest.approx(0.5)
    assert summary["raw_active_hidden_sym_energy"]["std"] == pytest.approx(math.sqrt(0.02))


def test_ve04_exaptation_encoder_clip_model_mismatch_raises() -> None:
    class _MismatchEncoder:
        dino_dim = 24
        clip_dim = 16
        clip_model_name = "openai/clip-vit-base-patch16"

    class _NoDimEncoder:
        clip_model_name = "openai/clip-vit-base-patch32"

    critic = DetailAwareEoTCritic(
        target_concept="eye",
        pos_text_embeds=F.normalize(torch.randn(4, 16), p=2, dim=-1),
        neg_text_embeds=F.normalize(torch.randn(4, 16), p=2, dim=-1),
    )
    cfg = ExaptationBurstConfig(
        target_concept="eye",
        clip_model_name="openai/clip-vit-base-patch32",
        device="cpu",
    )
    with pytest.raises(ValueError, match="clip_model_name"):
        ExaptationBurstRunner(cfg, encoder=_MismatchEncoder(), critic=critic)
    with pytest.raises(ValueError, match="dino_dim"):
        ExaptationBurstRunner(cfg, encoder=_NoDimEncoder(), critic=critic)


def test_ve05_eot_margin_view_consistency_no_jensen_bias() -> None:
    # 5D orthogonal space: dim 0=obj0, dim 1=obj1, dim 2=abs0, dim 3=abs1, dim 4=residual to keep unit norm
    obj_embeds = torch.zeros(2, 5)
    obj_embeds[0, 0] = 1.0
    obj_embeds[1, 1] = 1.0
    abs_embeds = torch.zeros(2, 5)
    abs_embeds[0, 2] = 1.0
    abs_embeds[1, 3] = 1.0

    # View-flipping object illusion: each unit-norm view matches a DIFFERENT object with 0.4, other is 0.0
    clip_views = torch.zeros(1, 2, 5)
    clip_views[0, 0, 0] = 0.4
    clip_views[0, 0, 4] = math.sqrt(1.0 - 0.4**2)
    clip_views[0, 1, 1] = 0.4
    clip_views[0, 1, 4] = math.sqrt(1.0 - 0.4**2)
    out = compute_eot_pragmatic_utility(clip_views, obj_embeds, abs_embeds)
    # Canonical view-consistent margin: max_c mean_v = 0.2 (NOT Jensen-inflated mean_v max_c = 0.4)
    assert float(out["eot_margin"][0].item()) == pytest.approx(0.2, abs=1e-6)
    best_idx = int(out["best_obj_idx"][0].item())
    assert float(out["concept_eot_margins"][0, best_idx].item()) == pytest.approx(
        float(out["eot_margin"][0].item()), abs=1e-6
    )

    # View-flipping abstract control: view 0 matches abs 0 (0.4), view 1 matches abs 1 (0.4), obj 0 = 0.3 on both views
    clip_views_abs = torch.zeros(1, 2, 5)
    clip_views_abs[0, 0, 0] = 0.3
    clip_views_abs[0, 0, 2] = 0.4
    clip_views_abs[0, 0, 4] = math.sqrt(1.0 - 0.3**2 - 0.4**2)
    clip_views_abs[0, 1, 0] = 0.3
    clip_views_abs[0, 1, 3] = 0.4
    clip_views_abs[0, 1, 4] = math.sqrt(1.0 - 0.3**2 - 0.4**2)
    out2 = compute_eot_pragmatic_utility(clip_views_abs, obj_embeds, abs_embeds)
    # Outer eot_margin and per-concept concept_eot_margins use the EXACT same abstract baseline (0.4)
    assert float(out2["eot_margin"][0].item()) == pytest.approx(-0.1, abs=1e-6)
    assert float(out2["concept_eot_margins"][0, 0].item()) == pytest.approx(-0.1, abs=1e-6)


# ---------------------------------------------------------------------------
# VA-01, VA-02, VA-07, VA-08: App security, safe checkpoints, Speciator
# ---------------------------------------------------------------------------


class _EvilPayload:
    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_va01_va02_va08_security_and_checkpoint_validation(tmp_path: Path) -> None:
    # VA-08: Ancestor path named 'models' must NOT hide valid checkpoints under outputs_dir
    project_root = tmp_path / "models" / "repo"
    outputs_dir = project_root / "outputs"
    run_dir = outputs_dir / "hero_run"
    logger = RunLogger(run_dir)
    cfg = load_config(REPO_ROOT / "configs" / "rff_dinov2_hsv.yaml")
    tracker = InnovationTracker()
    pop = [create_initial_genome(cfg.cppn, tracker, rng=random.Random(i)) for i in range(3)]
    ckpt_path = logger.save_checkpoint(
        generation=0,
        payload={
            "generation": 0,
            "population": pop,
            "observer_state": {},
            "tracker_state": tracker.state_dict(),
            "config": cfg.to_dict(),
        },
    )
    assert _is_valid_population_checkpoint(ckpt_path, outputs_dir) is True

    # Non-population checkpoint inside outputs/models/ MUST be rejected by both validator & resolver
    bad_dir = outputs_dir / "models"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_pt = bad_dir / "twin.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(2)}}, bad_pt)
    assert _is_valid_population_checkpoint(bad_pt, outputs_dir) is False

    state = ExplorerState(project_root=project_root, encoder_backend="pixel", device="cpu")
    with pytest.raises(PermissionError, match="non-population checkpoint"):
        state._resolve_checkpoint_path("models/twin.pt")

    # VA-01: Plain-dict checkpoint loads via safe_load_checkpoint(weights_only=True) -> live Genomes
    loaded = safe_load_checkpoint(ckpt_path, map_location="cpu")
    assert len(loaded["population"]) == 3
    assert all(isinstance(g, Genome) for g in loaded["population"])

    # VA-01: Malicious pickle payload with __reduce__ MUST be blocked
    evil_pt = tmp_path / "evil.pt"
    with evil_pt.open("wb") as f:
        pickle.dump({"population": [_EvilPayload()]}, f)
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        safe_load_checkpoint(evil_pt, map_location="cpu")

    # VA-02: HTTP server enforces Content-Type: application/json (415) and same-origin (403)
    server = create_server(
        host="127.0.0.1",
        port=0,
        project_root=project_root,
        encoder_backend="pixel",
        device="cpu",
        hybrid_pop_size=6,
        hybrid_render_size=16,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        # Wrong Content-Type -> 415
        req_ct = urllib.request.Request(
            f"{base_url}/api/hybrid/clear_prefs",
            data=b"{}",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_ct:
            urllib.request.urlopen(req_ct, timeout=5)
        assert exc_ct.value.code == 415

        # Cross-origin Origin header -> 403
        req_csrf = urllib.request.Request(
            f"{base_url}/api/hybrid/clear_prefs",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_csrf:
            urllib.request.urlopen(req_csrf, timeout=5)
        assert exc_csrf.value.code == 403

        # Same-origin + application/json -> 200
        req_ok = urllib.request.Request(
            f"{base_url}/api/hybrid/clear_prefs",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Origin": base_url,
            },
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp:
            assert resp.status == 200
    finally:
        server.shutdown()
        server.server_close()


def test_va07_hybrid_efe_speciates_every_generation() -> None:
    session = HybridEfeSession(
        pop_size=8,
        num_parents=4,
        render_size=16,
        color_mode="hsv",
        encoder_backend="pixel",
        seed=42,
        device="cpu",
    )
    session.ensure_initialized()
    assert isinstance(session.speciator, Speciator)
    assert all(g.species_id >= 0 for g in session.population)

    session.step()
    assert session.generation == 1
    assert all(g.species_id >= 0 for g in session.population)


# ---------------------------------------------------------------------------
# VA-05, VA-06, VA-09: Scripts config honoring, fingerprinting, matched horizons & ddof=1
# ---------------------------------------------------------------------------


def test_va05_va06_va09_script_config_fingerprint_and_stats(tmp_path: Path) -> None:
    mod_p10 = _load_script_module("run_phase10_ablation.py")
    mod_ufr = _load_script_module("run_ufr_forgetting.py")
    mod_kumar = _load_script_module("run_kumar_alignment.py")
    mod_sem = _load_script_module("run_semantic_emergence.py")
    mod_casc = _load_script_module("run_cascading_exaptation.py")

    # VA-09: _build_run_config honors loaded YAML config (e.g. ViT-B/16)
    vitb16_cfg = load_config(REPO_ROOT / "configs" / "semantic_branching_vitb16.yaml")
    built = mod_p10._build_run_config(vitb16_cfg, generations=None, seed=7, device="cpu")
    assert built.encoder.model_name == "facebook/dinov2-small+openai/clip-vit-base-patch16"
    assert built.evolution.generations == 1000
    assert built.observer.lambda_prag == pytest.approx(1.5)
    assert mod_p10._parse_dual_backbone_models(built.encoder.model_name) == (
        "facebook/dinov2-small",
        "openai/clip-vit-base-patch16",
    )

    # VA-05: _is_run_complete requires BOTH checkpoint on disk AND matching fingerprint
    run_dir = tmp_path / "run_fp_test"
    run_dir.mkdir(parents=True)
    fp1 = mod_p10._compute_run_config_fingerprint(built, mod_p10.REGIMES[0])
    (run_dir / "summary.json").write_text(
        json.dumps({"generations": 10, "final_metrics": {"gen": 9}, "config_fingerprint": fp1}),
        encoding="utf-8",
    )
    assert mod_p10._is_run_complete(run_dir, 10, expected_fingerprint=fp1) is False  # no checkpoint yet
    (run_dir / "checkpoints").mkdir()
    (run_dir / "checkpoints" / "gen_0009.pt").write_bytes(b"stub")
    assert mod_p10._is_run_complete(run_dir, 10, expected_fingerprint=fp1) is True
    assert mod_p10._is_run_complete(run_dir, 10, expected_fingerprint="different_fp") is False

    # VA-05: semantic emergence & cascading fingerprints respond to hyperparameter changes
    sem_args_a = argparse.Namespace(
        pop_size=48, num_parents=12, generations=100, render_size=112,
        jitter_views=1, lambda_prag=1.0, tau=20.0, top_k_ufr=5, ufr_sweeps=16,
    )
    sem_args_b = argparse.Namespace(**{**vars(sem_args_a), "lambda_prag": 2.0})
    assert mod_sem._compute_run_fingerprint(sem_args_a, 42, "broad_semantic_efe") != (
        mod_sem._compute_run_fingerprint(sem_args_b, 42, "broad_semantic_efe")
    )
    casc_args_a = argparse.Namespace(
        outer_gens=250, pop_size=48, num_parents=12, max_bursts=6, burst_gens=40,
        burst_pop=24, burst_parents=6, burst_threshold=0.022, min_burst_gen=20,
        burst_cooldown=20, archive_rank_by="u_detail_eot", archive_dedup_cos=0.995,
    )
    casc_args_b = argparse.Namespace(**{**vars(casc_args_a), "burst_gens": 20})
    assert mod_casc._compute_seed_fingerprint(casc_args_a, 42) != (
        mod_casc._compute_seed_fingerprint(casc_args_b, 42)
    )

    # VA-06: Matched 150-gen horizon across all 3 seeds & unbiased ddof=1 sample SD
    assert set(ckpt for _, ckpt in mod_kumar.HERO_CHECKPOINTS.values()) == {"gen_0149.pt"}
    assert mod_ufr.ensure_evolved_run(42, tmp_path, None, torch.device("cpu"))[1] == "gen_0149.pt"
    assert mod_ufr.mean_std([1.0, 2.0, 3.0])["std"] == pytest.approx(1.0)
    assert mod_kumar.mean_std([1.0, 2.0, 3.0])["std"] == pytest.approx(1.0)
    assert mod_casc._summarize_array([1.0, 2.0, 3.0], [42, 137, 256])["std"] == pytest.approx(1.0)

    # VA-09: generate_seed42_showcase_figure handles stale missing genome_id without KeyError
    sc_out = tmp_path / "p10_showcase_test"
    eval_results: dict[tuple[str, int], dict[str, Any]] = {}
    empty_archive = MultiNicheBranchingArchive()
    for reg in mod_p10.REGIMES:
        rdir = sc_out / reg.key / "seed_42"
        (rdir / "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "generation": 0,
                "config": {"cppn": {"render_size": 16, "color_mode": "hsv"}},
                "archive": empty_archive.state_dict(),
                "population": [],
            },
            rdir / "checkpoints" / "gen_0000.pt",
        )
        eval_results[(reg.key, 42)] = {
            "top8_diverse_elites": [
                {
                    "genome_id": 99999,
                    "uniform_concept_label": "ghost",
                    "uniform_eot_margin": 0.1,
                    "u_detail_eot": 0.05,
                    "generation": 0,
                    "num_nodes": 7,
                    "num_conns": 12,
                }
            ],
            "metrics": {
                "uniform_eot_num_niches": 0,
                "final_dino_erank": 1.0,
                "mean_late_revisit_rate": 0.0,
                "top8_unique_visual_clusters": 0,
            },
        }
    png_path = mod_p10.generate_seed42_showcase_figure(
        output_dir=sc_out,
        eval_results=eval_results,
        save_path=sc_out / "showcase.png",
        seed=42,
        tile_size=32,
        top_k=2,
        device="cpu",
    )
    assert png_path.exists() and png_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Round-2 Visual Package Audit Regressions (D1-D3, B1-B4, B6, B9, B11, C4, C5, H2-H5)
# ---------------------------------------------------------------------------


def test_r2_d1_species_sharing_does_not_hijack_archived_parent_share() -> None:
    """D1: Injected archive parents (species_id < 0) must get ~n_branch/(n_winners+n_branch)."""
    from efe_picbreeder.config import CPPNConfig, NEATConfig
    from efe_picbreeder.cppn.neat import reproduce_population

    cppn_cfg = CPPNConfig(render_size=16, init_hidden_nodes=2)
    neat_cfg = NEATConfig(use_species_sharing=True, elitism=0, crossover_rate=0.0)

    for num_species in (1, 2, 6):
        archived_hits = 0
        total_draws = 0
        for seed in range(25):
            rng = random.Random(1000 + seed)
            tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
            pop: list[Genome] = []
            for i in range(64):
                g = create_initial_genome(cppn_cfg, tracker, rng)
                g.species_id = i % num_species
                pop.append(g)
            scores = [float(i) for i in range(64)]
            winners = list(range(8))

            # Append 3 archived parents with negative pseudo-species IDs (exact D1 setup)
            archived_gids: set[int] = set()
            breeding_pop = list(pop)
            breeding_scores = list(scores)
            breeding_parents = list(winners)
            for idx_b in range(3):
                ag = create_initial_genome(cppn_cfg, tracker, rng)
                ag.species_id = -(idx_b + 1)
                archived_gids.add(ag.genome_id)
                breeding_parents.append(len(breeding_pop))
                breeding_pop.append(ag)
                breeding_scores.append(100.0 + idx_b)

            children = reproduce_population(
                population=breeding_pop,
                scores=breeding_scores,
                parent_indices=breeding_parents,
                pop_size=48,
                neat_cfg=neat_cfg,
                cppn_cfg=cppn_cfg,
                tracker=tracker,
                rng=rng,
                elite_pool_indices=winners,
                reset_tracker=False,
            )
            for ch in children:
                total_draws += 1
                if ch.parent_ids and ch.parent_ids[0] in archived_gids:
                    archived_hits += 1

        share = archived_hits / float(total_draws)
        expected = 3.0 / 11.0  # ~0.2727
        assert abs(share - expected) < 0.05, (
            f"D1 regression for {num_species} species: archived share={share:.3f}, "
            f"expected ~{expected:.3f} (pre-fix was 0.81-0.96)"
        )


def test_r2_b1_layerize_excludes_passthrough_nodes_from_symmetry_and_denominator() -> None:
    """B1: 3-node symmetric hidden chain + x->output skip must give E_sym == 0.0 & total_hidden == 3."""
    from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
    from efe_picbreeder.cppn.genome import ConnGene, NodeGene, NodeKind
    from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, extract_layer_maps_and_pca

    cfg = CPPNConfig(render_size=32, color_mode="rgb")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))

    # 3 structural hidden nodes fed strictly by bilaterally symmetric (y, d) across 3 layers,
    # plus an antisymmetric x -> output skip connection that creates x pass-through slots.
    nodes = {
        0: NodeGene(0, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # x (antisym)
        1: NodeGene(1, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # y (sym)
        2: NodeGene(2, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # d (sym)
        3: NodeGene(3, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),  # b (sym)
        4: NodeGene(4, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        5: NodeGene(5, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        6: NodeGene(6, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        7: NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["sin"], 0.0),
        8: NodeGene(8, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["cos"], 0.0),
        9: NodeGene(9, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["tanh"], 0.0),
    }
    conns = {
        1: ConnGene(in_id=1, out_id=7, weight=2.0, enabled=True, innovation_id=1),  # y -> h7
        2: ConnGene(in_id=7, out_id=8, weight=1.5, enabled=True, innovation_id=2),  # h7 -> h8
        3: ConnGene(in_id=2, out_id=8, weight=1.0, enabled=True, innovation_id=3),  # d -> h8
        4: ConnGene(in_id=8, out_id=9, weight=1.5, enabled=True, innovation_id=4),  # h8 -> h9
        5: ConnGene(in_id=9, out_id=4, weight=1.0, enabled=True, innovation_id=5),  # h9 -> R
        6: ConnGene(in_id=0, out_id=5, weight=1.0, enabled=True, innovation_id=6),  # x -> G (skip!)
        7: ConnGene(in_id=2, out_id=6, weight=1.0, enabled=True, innovation_id=7),  # d -> B
    }
    genome = Genome(genome_id=1, nodes=nodes, connections=conns)
    model = LayerizedCPPN(genome, renderer)
    rep = extract_layer_maps_and_pca(model, renderer, render_size=32)

    assert rep.total_hidden_neurons == 3
    assert rep.num_structural_novel == 3
    assert rep.all_slot_total_hidden_neurons > 3  # pass-throughs existed in all-slot view
    assert rep.raw_hidden_sym_energy == pytest.approx(0.0, abs=1e-6)
    assert rep.raw_active_hidden_sym_energy == pytest.approx(0.0, abs=1e-6)
    assert rep.pca_active_hidden_sym_energy == pytest.approx(0.0, abs=1e-6)
    assert rep.novel_map_fraction == pytest.approx(rep.num_novel_maps / 3.0, abs=1e-9)


def test_r2_b2_logger_torn_jsonl_repair_and_continue(tmp_path: Path) -> None:
    """B2: Torn final line without newline must be repaired by truncate_from_gen, and load_metrics continues."""
    run_dir = tmp_path / "torn_run"
    logger = RunLogger(run_dir)
    for g in range(3):
        logger.log_generation({"gen": g, "val": float(g)})
    # Simulate crash leaving torn partial line with NO trailing newline
    with logger.metrics_path.open("a", encoding="utf-8") as f:
        f.write('{"gen": 3, "val": ')

    with pytest.warns(RuntimeWarning):
        logger.truncate_from_gen(3)

    # Now append gen 3 cleanly and verify it is readable
    logger.log_generation({"gen": 3, "val": 3.0})
    loaded = logger.load_metrics()
    assert [r["gen"] for r in loaded] == [0, 1, 2, 3]

    # Also verify load_metrics continues past a corrupted middle line
    logger.metrics_path.write_text(
        '{"gen": 0}\n{CORRUPT_JSON\n{"gen": 1}\n',
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning):
        recs = logger.load_metrics()
    assert [r["gen"] for r in recs] == [0, 1]


def test_r2_c4_branching_runner_refuses_stale_fingerprint_resume(tmp_path: Path) -> None:
    """C4: Mismatched config_fingerprint on resume must NOT load stale checkpoint."""
    from efe_picbreeder.engine.branching_archive import BranchingEvolutionRunner
    from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
    from efe_picbreeder.observer.semantic_efe import EoTSemanticEfeObserver

    class _DummyMultiEncoder(BaseEncoder):
        def __init__(self) -> None:
            self.dino_dim = 8
            self.clip_dim = 8

        @property
        def dim(self) -> int:
            return 16

        def encode(self, images: torch.Tensor) -> torch.Tensor:
            b = images.shape[0]
            return torch.nn.functional.normalize(torch.ones((b, 16), dtype=torch.float32), dim=-1)

    cfg = load_config(REPO_ROOT / "configs" / "rff_dinov2_hsv.yaml")
    cfg.evolution.generations = 2
    cfg.evolution.pop_size = 4
    cfg.selection.num_parents = 2
    cfg.cppn.render_size = 16
    cfg.observer.preseed_trivial = False

    run_dir = tmp_path / "c4_run"
    (run_dir / "checkpoints").mkdir(parents=True)
    # Write a stale checkpoint at gen 1 with old_fp
    tracker = InnovationTracker(initial_node_id=7)
    pop = [create_initial_genome(cfg.cppn, tracker, random.Random(i)) for i in range(4)]
    enc = _DummyMultiEncoder()
    obs = EoTSemanticEfeObserver(
        object_text_embeds=torch.nn.functional.normalize(torch.randn(4, 8), dim=-1),
        abstract_text_embeds=torch.nn.functional.normalize(torch.randn(2, 8), dim=-1),
        concept_labels=["a", "b", "c", "d"],
        abstract_labels=["x", "y"],
        dino_dim=8,
        clip_dim=8,
        num_features=16,
        seed=0,
        device="cpu",
    )
    torch.save(
        {
            "generation": 1,
            "population": [g.to_dict() for g in pop],
            "tracker": tracker.state_dict(),
            "observer": obs.state_dict(),
            "archive": MultiNicheBranchingArchive().state_dict(),
            "config_fingerprint": "old_fp_111",
        },
        run_dir / "checkpoints" / "gen_0001.pt",
    )
    (run_dir / "summary.json").write_text(
        json.dumps({"generations": 2, "config_fingerprint": "old_fp_111"}),
        encoding="utf-8",
    )

    runner = BranchingEvolutionRunner(
        cfg=cfg,
        output_dir=run_dir,
        encoder=enc,
        observer=obs,
        resume=True,
        config_fingerprint="new_fp_222",
    )
    assert runner._start_gen == 0


def test_r2_c5_all_five_sign_flip_implementations_return_nan_on_nan() -> None:
    """C5: NaN diffs must return NaN p-values (never 0.0) across all 5 visual scripts."""
    import numpy as np

    diffs = np.array([0.1, -0.2, float("nan"), 0.3, 0.05], dtype=np.float64)
    a = [1.1, 0.8, float("nan"), 1.3, 1.05]
    b = [1.0, 1.0, 1.0, 1.0, 1.0]

    mod_p10 = _load_script_module("run_phase10_ablation.py")
    assert math.isnan(mod_p10._exact_paired_sign_flip_pvalue(diffs))

    mod_abl = _load_script_module("run_ablations.py")
    res_abl = mod_abl._exact_paired_sign_flip_pvalues(diffs)
    assert math.isnan(res_abl["two_sided"])
    assert res_abl["n_valid"] == 4

    mod_casc = _load_script_module("run_cascading_exaptation.py")
    assert math.isnan(mod_casc._exact_sign_flip_p_value(diffs))

    mod_rev = _load_script_module("run_wave_c_p1_reverify.py")
    res_rev = mod_rev._exact_sign_flip_p(a, b)
    assert math.isnan(res_rev["p_two"])
    assert res_rev["n_valid"] == 4

    mod_sem = _load_script_module("run_semantic_emergence.py")
    res_sem = mod_sem.compute_paired_stats(a, b, [1, 2, 3, 4, 5], higher_is_better=True)
    assert math.isnan(res_sem["perm_p_two_sided"])
    assert res_sem["n_valid"] == 4


def test_r2_d2_frontier_pool_uses_stationary_score_not_stale_raw_bald() -> None:
    """D2: Late-gen stepping stones with high stationary frontier_score displace gen-0 entries."""
    cppn_cfg = CPPNConfig(render_size=16)
    tracker = InnovationTracker(initial_node_id=7)
    rng = random.Random(7)
    archive = MultiNicheBranchingArchive(max_frontier_size=4)

    for i in range(4):
        g = create_initial_genome(cppn_cfg, tracker, rng)
        archive.insert(
            genome=g,
            concept_label="cat",
            eot_margin=-0.1,
            u_eot=0.1,
            bald_score=1.0,
            generation=0,
            frontier_score=0.5 + 0.1 * i,
        )

    late_g = create_initial_genome(cppn_cfg, tracker, rng)
    res = archive.insert(
        genome=late_g,
        concept_label="dog",
        eot_margin=-0.1,
        u_eot=0.1,
        bald_score=0.05,  # decayed raw BALD
        generation=50,
        frontier_score=2.5,  # strong within-generation z-score
    )
    assert res["frontier_added"] is True
    assert archive.frontier_pool[0].genome.genome_id == late_g.genome_id
    assert archive.frontier_pool[0].generation == 50


def test_r2_d3_boltzmann_select_caps_m_at_n_finite() -> None:
    """D3: When n_finite < num_parents, boltzmann_select must return only finite candidates."""
    from efe_picbreeder.config import SelectionConfig
    from efe_picbreeder.cppn.selection import boltzmann_select

    scores = torch.tensor([float("nan")] * 5 + [1.0, 2.0, float("inf")], dtype=torch.float32)
    cfg = SelectionConfig(mode="boltzmann", num_parents=4, adaptive_beta=True)
    for seed in range(50):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        res = boltzmann_select(scores, cfg, generator=gen)
        assert len(res.parent_indices) == 2
        assert set(res.parent_indices) == {5, 6}
        for idx in res.parent_indices:
            assert float(res.probabilities[idx].item()) > 0.0


def test_r2_b3_phylogeny_helpers_iterative_at_depth_1500() -> None:
    """B3: Deep 1500-gen lineage chains must not raise RecursionError."""
    from efe_picbreeder.diagnostics.gallery import (
        GenomeRecord,
        _compute_tree_y_layout,
        trace_best_phylogenetic_chain,
    )

    dummy_g = create_initial_genome(CPPNConfig(render_size=16), InnovationTracker(7), random.Random(0))
    records: list[GenomeRecord] = []
    for g in range(1500):
        records.append(
            GenomeRecord(
                genome=dummy_g,
                gen=g,
                genome_id=g + 1,
                parent_ids=(g,) if g > 0 else (),
                species_id=0,
                bald_score=0.5,
                epistemic=0.1,
                aleatoric=0.05,
                num_nodes=10,
                num_conns=15,
            )
        )
    sampled_chain, full_chain = trace_best_phylogenetic_chain(records)
    assert len(full_chain) == 1500
    assert len(sampled_chain) == 10
    assert full_chain[0].gen == 0 and full_chain[-1].gen == 1499

    by_id = {r.genome_id: r for r in records}
    pos, _tree, _dag = _compute_tree_y_layout(by_id)
    assert len(pos) == 1500


def test_r2_b4_b6_b9_b11_diagnostics_fixes() -> None:
    """B4, B6, B9, B11: ddof=1, NaN ratio guard, IncrementalArchiveStats gen handling, true median."""
    import numpy as np
    from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
    from efe_picbreeder.cppn.genome import NodeGene, NodeKind
    from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats
    from efe_picbreeder.diagnostics.semantic_emergence import SemanticScoreBatch
    from efe_picbreeder.diagnostics.ufr_tests import _mean_std, compute_bilateral_symmetry_energy

    # B6: ddof=1
    m, s = _mean_std([1.0, 2.0, 3.0])
    assert m == pytest.approx(2.0)
    assert s == pytest.approx(1.0)

    # B4: constant hidden + constant output -> NaN ratio (not hidden_mean / 1e-6)
    cfg = CPPNConfig(render_size=16, color_mode="rgb")
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    nodes = {
        0: NodeGene(0, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        1: NodeGene(1, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        2: NodeGene(2, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        3: NodeGene(3, NodeKind.INPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        4: NodeGene(4, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        5: NodeGene(5, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        6: NodeGene(6, NodeKind.OUTPUT, ACTIVATION_NAME_TO_ID["identity"], 0.0),
        7: NodeGene(7, NodeKind.HIDDEN, ACTIVATION_NAME_TO_ID["identity"], 0.0),
    }
    genome = Genome(genome_id=1, nodes=nodes, connections={})
    sym_rep = compute_bilateral_symmetry_energy(genome, renderer, render_size=16)
    assert math.isnan(sym_rep.internal_to_output_ratio)

    # B9: IncrementalArchiveStats handles np.int64 and gen=None after tracked gen
    stats = IncrementalArchiveStats(dim=4, initial_capacity=4)
    stats.append(torch.randn(2, 4), gen=np.int64(30))
    stats.append(torch.randn(2, 4), gen=None)
    assert stats.gens_list() == [30, 30, 0, 0]
    assert stats._gens_monotonic is False

    # B11: SemanticScoreBatch.summarize() uses true median (quantile 0.5)
    sem = SemanticScoreBatch(
        clip_embeddings=torch.zeros((4, 4)),
        obj_sims=torch.zeros((4, 2)),
        abs_sims=torch.zeros((4, 2)),
        max_obj_sim=torch.zeros(4),
        best_obj_idx=torch.zeros(4, dtype=torch.long),
        max_abs_sim=torch.zeros(4),
        best_abs_idx=torch.zeros(4, dtype=torch.long),
        objectness_margin=torch.tensor([0.1, 0.2, 0.3, 0.4]),
        u_broad=torch.zeros(4),
        skull_sim=torch.zeros(4),
        best_obj_prompts=["a"] * 4,
        best_obj_short_labels=["a"] * 4,
        best_abs_prompts=["b"] * 4,
    )
    assert sem.summarize()["median_margin"] == pytest.approx(0.25)


def test_r2_h2_h3_h4_h5_observer_encoder_and_hybrid_fixes() -> None:
    """H2, H3, H4, H5: PixelEncoder normalize for RFF-BLR, 0*-inf guard, int index, bool mask."""
    from efe_picbreeder.app.hybrid_efe import compute_hybrid_scores
    from efe_picbreeder.engine.runner import build_encoder

    # H2: HybridEfeSession & runner RFF-BLR use normalize=True; PixelSurprisal keeps normalize=False
    sess = HybridEfeSession(pop_size=4, num_parents=2, render_size=16, encoder_backend="pixel", device="cpu")
    sess.ensure_initialized()
    assert getattr(sess.encoder, "normalize", False) is True

    cfg_rff = load_config(REPO_ROOT / "configs" / "baseline_a_pixel_surprisal.yaml")
    cfg_rff.observer.kind = "rff_blr"
    enc_rff = build_encoder(cfg_rff, torch.device("cpu"))
    assert getattr(enc_rff, "normalize", False) is True

    cfg_surp = load_config(REPO_ROOT / "configs" / "baseline_a_pixel_surprisal.yaml")
    enc_surp = build_encoder(cfg_surp, torch.device("cpu"))
    assert getattr(enc_surp, "normalize", True) is False

    # H3: 0.0 * -inf must not yield NaN, and telemetry must serialize with allow_nan=False
    bald_raw = torch.tensor([1.0, 2.0, float("-inf")], dtype=torch.float32)
    embs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [float("nan"), 0.0]], dtype=torch.float32)
    prefs = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    bd = compute_hybrid_scores(bald_raw, embs, prefs, lambda_prag=0.0)
    assert not torch.isnan(bd.hybrid_score).any()
    assert math.isinf(float(bd.hybrid_score[2].item())) and float(bd.hybrid_score[2].item()) < 0.0
    serialized = json.dumps(sess.get_state_summary(), allow_nan=False)
    assert "candidates" in serialized

    # H4: update(batch_of_10, 3) updates on 1 candidate (index 3), NOT all 10
    z = torch.nn.functional.normalize(torch.randn(10, 8), dim=-1)
    batch10 = EncodedBatch(embeddings=z)
    obs_int = RffBlrObserver(embed_dim=8, num_features=32, seed=5)
    obs_list = RffBlrObserver(embed_dim=8, num_features=32, seed=5)
    obs_int.update(batch10, 3)
    obs_list.update(batch10, [3])
    assert obs_int.num_observations == 1
    assert torch.allclose(obs_int.score(batch10).score, obs_list.score(batch10).score, atol=1e-12)

    # H5: EncodedBatch.select handles 1D bool mask properly
    z4 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    b4 = EncodedBatch(embeddings=z4, jitter_var=torch.tensor([0.1, 0.2, 0.3, 0.4]))
    mask = torch.tensor([False, True, False, True], dtype=torch.bool)
    sub = b4.select(mask)
    assert len(sub) == 2
    assert torch.allclose(sub.embeddings, z4[[1, 3]])
    assert sub.jitter_var is not None and torch.allclose(sub.jitter_var, torch.tensor([0.2, 0.4]))

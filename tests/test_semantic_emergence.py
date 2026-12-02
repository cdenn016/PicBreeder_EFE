"""Unit tests for Phase 9 Semantic Emergence & Goal-Free vs. Fixed-Goal Observers."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.config import (
    CPPNConfig,
    DiagnosticsConfig,
    EncoderConfig,
    EvolutionConfig,
    ExperimentConfig,
    NEATConfig,
    ObserverConfig,
    SelectionConfig,
)
from efe_picbreeder.cppn.genome import InnovationTracker, create_initial_genome
from efe_picbreeder.cppn.neat import mutate_genome
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.semantic_emergence import (
    ABSTRACT_PROMPTS,
    ABSTRACT_SHORT_LABELS,
    OBJECT_PROMPTS,
    OBJECT_SHORT_LABELS,
    SKULL_PROMPT,
    BroadSemanticEfeObserver,
    FixedGoalClipObserver,
    SemanticScoreBatch,
    audit_genome_kumar_ufr,
    compute_broad_pragmatic_utility,
    summarize_ufr_audits,
    zscore_1d,
)
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.encoder.multi import MultiBackboneEncoder
from efe_picbreeder.encoder.pixel import PixelEncoder
from efe_picbreeder.engine.runner import EvolutionRunner


class _TinyDeterministicEncoder(BaseEncoder):
    """Lightweight deterministic encoder for fast unit tests (no HuggingFace weights)."""

    def __init__(self, dim: int = 16, seed: int = 0) -> None:
        self.dim = int(dim)
        self.device = torch.device("cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self._proj = torch.randn((3 * 8 * 8, self.dim), generator=gen, dtype=torch.float32)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        small = F.interpolate(images.float(), size=(8, 8), mode="bilinear", align_corners=False)
        flat = small.reshape(images.shape[0], -1)
        return F.normalize(flat @ self._proj, p=2, dim=-1, eps=1e-12)


def test_prompt_bank_invariants() -> None:
    assert len(OBJECT_PROMPTS) == 24
    assert len(OBJECT_SHORT_LABELS) == 24
    assert len(ABSTRACT_PROMPTS) == 6
    assert len(ABSTRACT_SHORT_LABELS) == 6
    assert SKULL_PROMPT in OBJECT_PROMPTS
    assert len(set(OBJECT_PROMPTS)) == 24
    assert len(set(ABSTRACT_PROMPTS)) == 6


def test_compute_broad_pragmatic_utility_math_and_high_tau_limit() -> None:
    # Construct orthonormal synthetic prototypes in R^16
    eye = torch.eye(16, dtype=torch.float32)
    t_obj = eye[:6]   # 6 object prototypes
    t_abs = eye[6:10] # 4 abstract prototypes

    # Candidate 0 matches object 0; Candidate 1 matches abstract 0; Candidate 2 is orthogonal
    z = torch.stack([t_obj[0] * 3.0, t_abs[0] * 0.5, eye[12]], dim=0)
    out = compute_broad_pragmatic_utility(z, t_obj, t_abs, tau=20.0)

    # Candidate 0: max_obj=1.0, max_abs=0.0 -> margin=+1.0, u_broad > 0
    assert math.isclose(float(out["objectness_margin"][0].item()), 1.0, abs_tol=1e-5)
    assert int(out["best_obj_idx"][0].item()) == 0
    assert float(out["u_broad"][0].item()) > 0.7

    # Candidate 1: max_obj=0.0, max_abs=1.0 -> margin=-1.0, u_broad < 0
    assert math.isclose(float(out["objectness_margin"][1].item()), -1.0, abs_tol=1e-5)
    assert int(out["best_abs_idx"][1].item()) == 0
    assert float(out["u_broad"][1].item()) < -0.7

    # Candidate 2: all cosines 0 -> margin=0, u_broad=0 exactly (log(1/K * K) - log(1/A * A) = 0)
    assert math.isclose(float(out["objectness_margin"][2].item()), 0.0, abs_tol=1e-6)
    assert math.isclose(float(out["u_broad"][2].item()), 0.0, abs_tol=1e-6)

    # High-tau convergence: u_broad -> objectness_margin as tau -> infinity
    out_hi = compute_broad_pragmatic_utility(z, t_obj, t_abs, tau=500.0)
    assert torch.allclose(out_hi["u_broad"], out_hi["objectness_margin"], atol=1e-2)


def test_broad_semantic_efe_observer_decomposition_repulsion_and_jitter() -> None:
    dino_dim, clip_dim = 16, 12
    eye_c = torch.eye(clip_dim, dtype=torch.float32)
    t_obj = eye_c[:4]
    t_abs = eye_c[4:7]

    obs_zero = BroadSemanticEfeObserver(
        object_text_embeds=t_obj,
        abstract_text_embeds=t_abs,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        lambda_prag=0.0,
        tau=20.0,
        num_features=64,
        seed=7,
    )
    obs_full = BroadSemanticEfeObserver(
        object_text_embeds=t_obj,
        abstract_text_embeds=t_abs,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        lambda_prag=1.0,
        tau=20.0,
        num_features=64,
        seed=7,
    )

    gen = torch.Generator(device="cpu").manual_seed(123)
    z_dino = F.normalize(torch.randn((8, dino_dim), generator=gen), p=2, dim=-1)
    # Candidate 0 strongly matches object 0; candidate 1 matches abstract 0
    z_clip = F.normalize(torch.randn((8, clip_dim), generator=gen), p=2, dim=-1)
    z_clip[0] = t_obj[0]
    z_clip[1] = t_abs[0]
    inv_s2 = 1.0 / math.sqrt(2.0)
    z_cat = torch.cat([z_dino * inv_s2, z_clip * inv_s2], dim=-1)

    # Add synthetic jitter views where candidate 2 has huge spatial jitter
    views = z_cat.unsqueeze(1).repeat(1, 2, 1)
    noise_dino = F.normalize(torch.randn((dino_dim,), generator=gen), p=2, dim=-1)
    views[2, 1, :dino_dim] = noise_dino * inv_s2
    batch = EncodedBatch(embeddings=z_cat, jitter_var=None, view_embeddings=views)

    s_zero = obs_zero.score(batch)
    s_full = obs_full.score(batch)

    # Exact decomposition check: with lambda_prag=0, score == zscore(raw_bald)
    dino_sub = EncodedBatch(
        embeddings=z_dino,
        jitter_var=((F.normalize(views[:, :, :dino_dim], p=2, dim=-1) - F.normalize(views[:, :, :dino_dim], p=2, dim=-1).mean(dim=1, keepdim=True)).pow(2).sum(dim=-1).mean(dim=1)),
    )
    raw_bald = obs_zero.rff_observer.score(dino_sub).score
    assert torch.allclose(s_zero.score, zscore_1d(raw_bald), atol=1e-5)

    # High jitter candidate 2 has strictly larger aleatoric variance than candidate 0
    assert float(s_full.aleatoric[2].item()) > float(s_full.aleatoric[0].item()) + 0.1

    # Pragmatic prior lifts object-aligned candidate 0 above abstract-aligned candidate 1
    assert float(s_full.score[0].item()) > float(s_full.score[1].item())

    # Observing candidate 0 shrinks its epistemic variance monotonically (BALD repulsion!)
    epi_before = float(s_full.epistemic[0].item())
    obs_full.update(batch, selected_indices=[0], generation=0)
    s_after = obs_full.score(batch)
    epi_after = float(s_after.epistemic[0].item())
    assert epi_after < epi_before * 0.6

    # State dict roundtrip
    sd = obs_full.state_dict()
    obs_copy = BroadSemanticEfeObserver(
        object_text_embeds=t_obj,
        abstract_text_embeds=t_abs,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        lambda_prag=1.0,
        tau=20.0,
        num_features=64,
        seed=99,
    )
    obs_copy.load_state_dict(sd)
    s_copy = obs_copy.score(batch)
    assert torch.allclose(s_after.score, s_copy.score, atol=1e-6)


def test_fixed_goal_clip_observer_exact_cosine_and_statelessness() -> None:
    target = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0]), p=2, dim=0)
    obs = FixedGoalClipObserver(target_text_embed=target, target_label=SKULL_PROMPT)

    z = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    batch = EncodedBatch(embeddings=z, jitter_var=torch.tensor([0.01, 0.05, 0.2]))
    s1 = obs.score(batch)
    assert torch.allclose(s1.score, torch.tensor([1.0, 0.0, -1.0]), atol=1e-6)
    assert torch.allclose(s1.epistemic, torch.zeros(3), atol=1e-6)

    stats = obs.update(batch, selected_indices=[0, 1], generation=0)
    assert stats["fixed_goal_updates"] == 1.0
    assert math.isclose(stats["winner_goal_sim_max"], 1.0, abs_tol=1e-5)

    # Stateless: scores are unchanged after update
    s2 = obs.score(batch)
    assert torch.allclose(s1.score, s2.score, atol=1e-6)

    # State dict roundtrip
    obs2 = FixedGoalClipObserver(target_text_embed=torch.tensor([0.0, 1.0, 0.0, 0.0]))
    obs2.load_state_dict(obs.state_dict())
    assert torch.allclose(obs2.score(batch).score, s1.score, atol=1e-6)


def test_semantic_score_batch_summarize() -> None:
    batch = SemanticScoreBatch(
        clip_embeddings=F.normalize(torch.randn(4, 8), p=2, dim=-1),
        obj_sims=torch.zeros(4, 3),
        abs_sims=torch.zeros(4, 2),
        max_obj_sim=torch.tensor([0.30, 0.28, 0.25, 0.22]),
        best_obj_idx=torch.tensor([0, 1, 0, 2]),
        max_abs_sim=torch.tensor([0.24, 0.27, 0.28, 0.26]),
        best_abs_idx=torch.tensor([0, 0, 1, 1]),
        objectness_margin=torch.tensor([0.06, 0.01, -0.03, -0.04]),
        u_broad=torch.tensor([0.04, 0.005, -0.02, -0.03]),
        skull_sim=torch.tensor([0.30, 0.15, 0.25, 0.10]),
        best_obj_prompts=["a drawing of a skull", "a butterfly", "a drawing of a skull", "an apple"],
        best_obj_short_labels=["skull", "butterfly", "skull", "apple"],
        best_abs_prompts=["abstract colorful stripes"] * 4,
    )
    s = batch.summarize()
    assert s["count"] == 4
    assert math.isclose(s["positive_margin_frac"], 0.5, abs_tol=1e-6)
    assert s["distinct_concepts_all"] == 3
    assert s["distinct_concepts_positive"] == 2
    assert math.isclose(s["max_skull_sim"], 0.30, abs_tol=1e-6)


def test_audit_genome_kumar_ufr_and_summary() -> None:
    cfg = CPPNConfig(render_size=32, color_mode="hsv", init_hidden_nodes=3)
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(42)
    neat_cfg = NEATConfig(add_node_rate=0.7, add_conn_rate=0.8)

    genomes = []
    for _ in range(2):
        g = create_initial_genome(cfg, tracker, rng)
        for _ in range(8):
            mutate_genome(g, neat_cfg, cfg, tracker, rng)
        genomes.append(g)

    enc = PixelEncoder(target_size=16, device=torch.device("cpu"))
    audits = [
        audit_genome_kumar_ufr(
            genome=g,
            renderer=renderer,
            dinov2_encoder=enc,
            render_size=32,
            num_sweeps=4,
            sweep_steps=5,
            delta_max=1.0,
            jitter_views=1,
            seed=42,
        )
        for g in genomes
    ]
    for aud in audits:
        assert aud.layerize_max_abs_diff < 1e-4
        assert 0.0 <= aud.col_sweep_straightness <= 1.0
        assert aud.col_sweep_mid_jitter >= 0.0
        assert math.isfinite(aud.pca_active_hidden_sym_energy)
        d = aud.to_dict()
        assert "num_novel_maps" in d and "col_sweep_straightness" in d

    summary = summarize_ufr_audits(audits)
    assert "num_novel_maps" in summary
    assert summary["num_nodes"]["mean"] >= 7.0


def test_evolution_runner_smoke_with_broad_and_fixed_goal_observers(tmp_path: Path) -> None:
    dino_enc = _TinyDeterministicEncoder(dim=16, seed=1)
    clip_enc = _TinyDeterministicEncoder(dim=12, seed=2)
    multi_enc = MultiBackboneEncoder(
        device="cpu",
        dinov2_encoder=dino_enc,
        clip_encoder=clip_enc,
    )
    eye_c = torch.eye(12, dtype=torch.float32)

    # Regime 2 smoke test
    cfg2 = ExperimentConfig(
        evolution=EvolutionConfig(pop_size=8, generations=3, seed=42, device="cpu"),
        cppn=CPPNConfig(render_size=24, color_mode="hsv"),
        selection=SelectionConfig(mode="boltzmann", num_parents=4, beta=2.0),
        encoder=EncoderConfig(jitter_views=1, jitter_max_shift_px=1.0, alpha_jit=2.0),
        observer=ObserverConfig(preseed_trivial=False),
        diagnostics=DiagnosticsConfig(output_dir=str(tmp_path), exp_name="broad_smoke", grid_interval=10, checkpoint_interval=10),
    )
    obs2 = BroadSemanticEfeObserver(
        object_text_embeds=eye_c[:6],
        abstract_text_embeds=eye_c[6:9],
        dino_dim=16,
        clip_dim=12,
        lambda_prag=1.0,
        tau=20.0,
        num_features=32,
        seed=42,
    )
    runner2 = EvolutionRunner(cfg2, encoder=multi_enc, observer=obs2, run_dir=tmp_path / "r2")
    res2 = runner2.run(verbose=False)
    assert res2["generations"] == 3
    assert obs2.rff_observer.num_updates == 3

    # Regime 3 smoke test
    cfg3 = ExperimentConfig(
        evolution=EvolutionConfig(pop_size=8, generations=3, seed=42, device="cpu"),
        cppn=CPPNConfig(render_size=24, color_mode="hsv"),
        selection=SelectionConfig(mode="boltzmann", num_parents=4, beta=2.0),
        encoder=EncoderConfig(jitter_views=1, jitter_max_shift_px=1.0, alpha_jit=2.0),
        observer=ObserverConfig(preseed_trivial=False),
        diagnostics=DiagnosticsConfig(output_dir=str(tmp_path), exp_name="goal_smoke", grid_interval=10, checkpoint_interval=10),
    )
    obs3 = FixedGoalClipObserver(target_text_embed=eye_c[0], target_label=SKULL_PROMPT)
    runner3 = EvolutionRunner(cfg3, encoder=clip_enc, observer=obs3, run_dir=tmp_path / "r3")
    res3 = runner3.run(verbose=False)
    assert res3["generations"] == 3
    assert obs3.num_updates == 3

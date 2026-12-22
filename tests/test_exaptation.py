"""Unit tests for Phase 11 Two-Timescale Active Inference (Exaptation Bursts)."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import ConnGene, InnovationTracker, NodeGene, NodeKind, create_initial_genome
from efe_picbreeder.encoder.base import BaseEncoder
from efe_picbreeder.engine.exaptation import (
    ANTI_SILHOUETTE_NEGATIVE_PROMPTS,
    DETAIL_POSITIVE_TEMPLATES,
    DetailAwareEoTCritic,
    ExaptationBurstConfig,
    ExaptationBurstRunner,
    build_detail_positive_prompts,
    load_niche_stepping_stone,
    sync_tracker_to_genome,
)


class MockDualBackboneEncoder(BaseEncoder):
    """Fast deterministic dual-backbone encoder (DINOv2 + CLIP mock) for unit tests."""

    def __init__(self, dino_dim: int = 32, clip_dim: int = 24, seed: int = 7) -> None:
        self.dino_dim = dino_dim
        self.clip_dim = clip_dim
        self.dim = dino_dim + clip_dim
        self.device = torch.device("cpu")
        gen = torch.Generator().manual_seed(seed)
        # 8x8x3 = 192 pooled features -> (dino_dim, clip_dim)
        self._proj_dino = torch.randn(192, dino_dim, generator=gen)
        self._proj_clip = torch.randn(192, clip_dim, generator=gen)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(images.float(), (8, 8)).reshape(images.shape[0], -1)
        z_dino = F.normalize(pooled @ self._proj_dino, p=2, dim=-1, eps=1e-12)
        z_clip = F.normalize(pooled @ self._proj_clip, p=2, dim=-1, eps=1e-12)
        return torch.cat((z_dino, z_clip), dim=-1)


def _make_synthetic_critic(clip_dim: int = 24, gamma_amb: float = 50.0) -> DetailAwareEoTCritic:
    """Build a deterministic synthetic critic with orthogonal positive and negative prototypes."""
    # Positive prototypes clustered near basis vector e_0; negatives near e_1..e_8
    pos = torch.zeros(4, clip_dim)
    for i in range(4):
        pos[i, 0] = 1.0
        pos[i, 10 + i] = 0.15
    pos = F.normalize(pos, p=2, dim=-1)

    neg = torch.zeros(len(ANTI_SILHOUETTE_NEGATIVE_PROMPTS), clip_dim)
    for j in range(len(ANTI_SILHOUETTE_NEGATIVE_PROMPTS)):
        neg[j, 1 + j] = 1.0
    neg = F.normalize(neg, p=2, dim=-1)

    return DetailAwareEoTCritic(
        target_concept="butterfly",
        pos_text_embeds=pos,
        neg_text_embeds=neg,
        gamma_amb=gamma_amb,
        brightness_reg_weight=0.15,
        min_brightness=0.08,
        min_contrast=0.05,
    )


def test_prompt_bank_anti_silhouette_contrast_and_eot_penalty() -> None:
    """Verify prompt bank contents, anti-silhouette contrast, EoT variance penalty, and brightness floor."""
    prompts = build_detail_positive_prompts("butterfly")
    assert len(prompts) == len(DETAIL_POSITIVE_TEMPLATES) == 4
    assert "clear, detailed illustration of a butterfly" in prompts[0]
    assert "recognizable colorful drawing of a butterfly" in prompts[1]
    assert "crisp graphic of a butterfly with clear recognizable parts" in prompts[2]
    assert prompts[3] == "a butterfly"
    assert "a plain dark minimalist silhouette" in ANTI_SILHOUETTE_NEGATIVE_PROMPTS
    assert "a dim blurry outline on black" in ANTI_SILHOUETTE_NEGATIVE_PROMPTS

    critic = _make_synthetic_critic(clip_dim=24, gamma_amb=50.0)

    # Candidate 0: consistent detailed butterfly across both views
    z_good = F.normalize(critic.pos_text_embeds.mean(dim=0), p=2, dim=-1)
    # Candidate 1: dark silhouette (aligned with negative 0)
    z_sil = critic.neg_text_embeds[0]
    # Candidate 2: dim blurry outline on black (aligned with negative 1)
    z_dim = critic.neg_text_embeds[1]
    # Candidate 3: phase-fragile (view 0 good, view 1 silhouette) -> penalized by gamma_amb * u_var
    views = torch.stack(
        [
            torch.stack([z_good, z_good], dim=0),
            torch.stack([z_sil, z_sil], dim=0),
            torch.stack([z_dim, z_dim], dim=0),
            torch.stack([z_good, z_sil], dim=0),
        ],
        dim=0,
    )  # (4, 2, 24)

    # Normal colorful image vs pitch-black image vs flat mid-gray image
    img_good = torch.linspace(0.1, 0.9, 16 * 16).view(1, 1, 16, 16).expand(1, 3, 16, 16).clone()
    img_black = torch.full((1, 3, 16, 16), 0.01)
    img_flat = torch.full((1, 3, 16, 16), 0.50)
    images = torch.cat([img_good, img_black, img_flat, img_good], dim=0)

    out = critic.score_clip_views(views, images=images)

    # Anti-silhouette & anti-dim-outline contrast
    assert out.raw_detail_margin[0].item() > 0.5
    assert out.raw_detail_margin[1].item() < -0.5
    assert out.raw_detail_margin[2].item() < -0.5
    assert out.u_detail_eot[0].item() > out.u_detail_eot[1].item()
    assert out.u_detail_eot[0].item() > out.u_detail_eot[2].item()

    # EoT ambiguity penalty penalizes view-inconsistent candidate 3
    assert out.u_var[0].item() < 1e-10
    assert out.u_var[3].item() > 0.1
    assert out.u_detail_eot[3].item() < out.raw_detail_margin[3].item() - 5.0

    # Gentle visibility floor regularizer: zero on normal image, negative on pitch-black & flat blank
    assert out.visibility_reg[0].item() == pytest.approx(0.0, abs=1e-7)
    assert out.visibility_reg[1].item() < 0.0
    assert out.visibility_reg[2].item() < 0.0


def test_elitism_monotonicity_on_raw_u_detail_eot() -> None:
    """Verify top-2 raw u_detail_eot elitism preserves monotonic non-decreasing best u_detail_eot."""
    encoder = MockDualBackboneEncoder(dino_dim=32, clip_dim=24, seed=11)
    critic = _make_synthetic_critic(clip_dim=24, gamma_amb=50.0)

    cfg = ExaptationBurstConfig(
        target_concept="butterfly",
        pop_size=12,
        num_parents=4,
        elitism=2,
        generations=6,
        render_size=32,
        jitter_views=1,
        lambda_prag=3.0,
        lambda_epi=0.8,  # Strong clade BALD to verify raw elitism never loses detail gains
        snapshot_gens=(0, 3, 5),
        rff_dim=128,
        seed=123,
    )

    rng = random.Random(99)
    cppn_cfg = cfg.to_cppn_config()
    tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
    stepping_stone = create_initial_genome(cppn_cfg, tracker, rng)

    runner = ExaptationBurstRunner(config=cfg, encoder=encoder, critic=critic)
    result = runner.run(stepping_stone=stepping_stone)

    assert len(result.history) == 6
    best_curve = [rec.best_u_detail_eot for rec in result.history]
    for g in range(len(best_curve) - 1):
        assert best_curve[g + 1] >= best_curve[g] - 1e-5, (
            f"Elitism violated at gen {g}->{g + 1}: {best_curve[g]:.6f} -> {best_curve[g + 1]:.6f}"
        )
    assert result.final_snapshot.u_detail_eot >= result.before_snapshot.u_detail_eot - 1e-5


def test_fast_3gen_smoke_stepping_stone_and_from_scratch() -> None:
    """Fast 3-gen smoke test for both stepping-stone exaptation and Gen-0 from-scratch control."""
    encoder = MockDualBackboneEncoder(dino_dim=32, clip_dim=24, seed=21)
    critic = _make_synthetic_critic(clip_dim=24, gamma_amb=50.0)

    # Build a synthetic high-ID stepping stone mimicking a Gen-1999 archive elite
    rng = random.Random(7)
    cppn_cfg = CPPNConfig(render_size=32, color_mode="hsv")
    base_tracker = InnovationTracker(initial_node_id=7)
    stone = create_initial_genome(cppn_cfg, base_tracker, rng)
    # Bump genome_id, node ID, and innovation ID to test sync_tracker_to_genome safety
    stone.genome_id = 85000
    high_node = NodeGene(id=450, kind=NodeKind.HIDDEN, activation_id=0, bias=0.1)
    stone.nodes[450] = high_node
    stone.connections[9200] = ConnGene(in_id=0, out_id=450, weight=0.7, enabled=True, innovation_id=9200)
    stone.connections[9201] = ConnGene(in_id=450, out_id=4, weight=-0.4, enabled=True, innovation_id=9201)

    synced = sync_tracker_to_genome(stone)
    assert synced.next_genome_id() > 85000
    assert synced.get_conn_innovation(1, 450) > 9201

    cfg = ExaptationBurstConfig(
        target_concept="skull",
        source_concept="human face",
        pop_size=10,
        num_parents=4,
        elitism=2,
        generations=3,
        render_size=32,
        jitter_views=1,
        snapshot_gens=(0, 1, 2),
        rff_dim=128,
        seed=42,
    )
    runner = ExaptationBurstRunner(config=cfg, encoder=encoder, critic=critic)

    # 1. Stepping-stone exaptation smoke test
    res_exapt = runner.run(stepping_stone=stone, run_name="human_face_to_skull")
    assert res_exapt.is_from_scratch is False
    assert res_exapt.source_concept == "human face"
    assert res_exapt.target_concept == "skull"
    assert set(res_exapt.snapshots.keys()) == {0, 1, 2}
    assert res_exapt.before_snapshot.genome.genome_id == stone.genome_id
    assert len(res_exapt.history) == 3
    summary = res_exapt.to_summary_dict()
    assert summary["run_name"] == "human_face_to_skull"
    assert "before" in summary and "final" in summary

    # 2. Gen-0 From-Scratch control smoke test
    res_scratch = runner.run(stepping_stone=None)
    assert res_scratch.is_from_scratch is True
    assert res_scratch.source_concept == "from_scratch"
    assert res_scratch.run_name == "from_scratch_skull"
    assert set(res_scratch.snapshots.keys()) == {0, 1, 2}
    assert len(res_scratch.history) == 3
    assert res_scratch.final_snapshot.u_detail_eot >= res_scratch.before_snapshot.u_detail_eot - 1e-5


def test_load_niche_stepping_stone_from_phase10_checkpoint() -> None:
    """Verify loading a real Phase 10D Gen-1999 stepping stone if checkpoint is present."""
    ckpt_path = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "paper1"
        / "phase10_branching_vitb16_2000"
        / "checkpoints"
        / "gen_1999.pt"
    )
    if not ckpt_path.exists():
        pytest.skip("Phase 10D gen_1999.pt checkpoint not present")
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    # Which concepts the archive holds depends on the run on disk, so the name is taken from it.
    niches = safe_load_checkpoint(ckpt_path)["archive"]["niches"]
    concept = sorted(c for c, bucket in niches.items() if bucket)[0]
    genome, meta = load_niche_stepping_stone(ckpt_path, concept, rank=0)
    assert meta["concept_label"] == concept
    with pytest.raises(KeyError, match="not found in archive"):
        load_niche_stepping_stone(ckpt_path, "no such concept", rank=0)
    assert len(genome.nodes) >= 7
    assert len(genome.enabled_connections()) >= 1

"""Unit and integration tests for Phase 10: EoT-Hardened Semantic EFE & Multi-Niche Branching Archive."""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from efe_picbreeder.config import CPPNConfig, load_config
from efe_picbreeder.cppn import InnovationTracker, create_initial_genome
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.engine.branching_archive import (
    BranchingEvolutionRunner,
    MultiNicheBranchingArchive,
)
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticEfeObserver,
    compute_broad_log_odds,
    compute_eot_pragmatic_utility,
    zscore_1d,
)


def _make_orthogonal_prototypes(
    num_obj: int = 64,
    num_abs: int = 10,
    dim: int = 128,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic unit-norm synthetic CLIP prototypes with orthogonal subspaces."""
    gen = torch.Generator().manual_seed(seed)
    total = num_obj + num_abs
    assert dim >= total
    q, _ = torch.linalg.qr(torch.randn((dim, total), generator=gen))
    protos = F.normalize(q.T, p=2, dim=-1)
    return protos[:num_obj].contiguous(), protos[num_obj:].contiguous()


class _SyntheticDualEncoder(BaseEncoder):
    """Fast deterministic mock DINOv2+CLIP encoder for smoke testing."""

    def __init__(
        self,
        dino_dim: int = 32,
        clip_dim: int = 128,
        obj_protos: torch.Tensor | None = None,
        seed: int = 7,
    ) -> None:
        self.dino_dim = dino_dim
        self.clip_dim = clip_dim
        self.dim = dino_dim + clip_dim
        self.device = torch.device("cpu")
        self.obj_protos = obj_protos
        gen = torch.Generator().manual_seed(seed)
        self._proj_dino = torch.randn((48, dino_dim), generator=gen)
        self._proj_clip = torch.randn((48, clip_dim), generator=gen)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(images.float(), (4, 4)).reshape(images.shape[0], 48)
        z_dino = F.normalize(pooled @ self._proj_dino + 1e-3, p=2, dim=-1)
        z_clip = F.normalize(pooled @ self._proj_clip + 1e-3, p=2, dim=-1)
        if self.obj_protos is not None and images.shape[0] > 0:
            # Steer half the batch slightly toward distinct object prototypes to trigger niche creation
            for i in range(images.shape[0]):
                if i % 2 == 0:
                    proto = self.obj_protos[i % self.obj_protos.shape[0]]
                    z_clip[i] = F.normalize(0.75 * proto + 0.25 * z_clip[i], p=2, dim=-1)
        inv_s2 = 1.0 / math.sqrt(2.0)
        return F.normalize(torch.cat((z_dino * inv_s2, z_clip * inv_s2), dim=-1), p=2, dim=-1)


def test_vocabulary_counts_and_symmetry_controls() -> None:
    """Verify 64 concrete concepts, 10 abstract controls, and explicit mandala/kaleidoscope controls."""
    assert len(CONCRETE_CONCEPT_PROMPTS_64) == 64
    assert len(CONCRETE_CONCEPT_LABELS_64) == 64
    assert len(set(CONCRETE_CONCEPT_PROMPTS_64)) == 64
    assert len(set(CONCRETE_CONCEPT_LABELS_64)) == 64

    assert len(ABSTRACT_CONTROL_PROMPTS_10) == 10
    assert len(ABSTRACT_CONTROL_LABELS_10) == 10
    assert "a symmetric geometric mandala" in ABSTRACT_CONTROL_PROMPTS_10
    assert "a colorful kaleidoscope pattern" in ABSTRACT_CONTROL_PROMPTS_10


def test_64_vs_10_log_odds_math() -> None:
    """Exact log-sum-exp math for 64 concrete vs. 10 abstract prototypes."""
    obj_protos, abs_protos = _make_orthogonal_prototypes(64, 10, dim=128, seed=11)
    tau = 20.0

    # Candidate 0 = exact concrete concept #1 (butterfly), Candidate 1 = exact abstract control #6 (mandala)
    z = torch.stack([obj_protos[1], abs_protos[6]], dim=0)
    out = compute_broad_log_odds(z, obj_protos, abs_protos, tau=tau)

    # Exact analytical values for orthonormal basis:
    # For Candidate 0: cos=1 on 1 of 64 objects, 0 on 63 objects, 0 on all 10 abstracts
    expected_lse_obj_0 = (math.log(math.exp(tau) + 63.0) - math.log(64.0)) / tau
    expected_lse_abs_0 = 0.0
    expected_u_0 = expected_lse_obj_0 - expected_lse_abs_0

    # For Candidate 1: cos=0 on all 64 objects, 1 on 1 of 10 abstracts, 0 on 9 abstracts
    expected_lse_obj_1 = 0.0
    expected_lse_abs_1 = (math.log(math.exp(tau) + 9.0) - math.log(10.0)) / tau
    expected_u_1 = expected_lse_obj_1 - expected_lse_abs_1

    assert abs(float(out["u_broad"][0].item()) - expected_u_0) < 1e-5
    assert abs(float(out["u_broad"][1].item()) - expected_u_1) < 1e-5
    assert float(out["margin"][0].item()) > 0.99
    assert float(out["margin"][1].item()) < -0.99
    assert int(out["best_obj_idx"][0].item()) == 1
    assert int(out["best_abs_idx"][1].item()) == 6


def test_eot_ambiguity_penalty_penalizes_phase_fragile_perturbations() -> None:
    """Two candidates with identical mean u_broad across views: the phase-fragile one
    (high variance across jitter views) must receive a strictly lower u_EoT and combined score.
    """
    obj_protos, abs_protos = _make_orthogonal_prototypes(64, 10, dim=128, seed=21)
    tau = 20.0
    gamma_amb = 50.0

    # Build two 2-view CLIP candidates:
    # Stable candidate: both views equally aligned with object #0 (zero across-view variance)
    # Fragile candidate: view 0 strongly aligned with object #0, view 1 collapses to abstract #6
    # Choose mixing so u_mean(stable) == u_mean(fragile) approximately, or verify directly via u_mean - gamma*u_var
    v_obj = obj_protos[0]
    v_abs = abs_protos[6]
    v_mid = F.normalize(0.5 * v_obj + 0.5 * v_abs, p=2, dim=-1)

    stable_views = torch.stack([v_mid, v_mid], dim=0)     # (2, D) -> var == 0
    fragile_views = torch.stack([v_obj, v_abs], dim=0)    # (2, D) -> huge var

    # Also test a sharper case where fragile has higher view-0 u_broad but loses after EoT+ambiguity penalty
    clip_views = torch.stack([stable_views, fragile_views], dim=0)  # (2, 2, D)
    eot = compute_eot_pragmatic_utility(
        clip_view_embeds=clip_views,
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        tau=tau,
        gamma_amb=gamma_amb,
    )

    assert float(eot["u_var"][0].item()) < 1e-10
    assert float(eot["u_var"][1].item()) > 0.01
    # Ambiguity penalty strictly reduces u_eot relative to u_mean for the fragile candidate
    assert float(eot["u_eot"][1].item()) < float(eot["u_mean"][1].item()) - 0.5
    assert float(eot["u_eot"][0].item()) > float(eot["u_eot"][1].item())

    # Verify full EoTSemanticEfeObserver scores stable > fragile when DINOv2 embeddings are identical
    dino_dim = 16
    dino_vec = F.normalize(torch.ones((1, dino_dim)), p=2, dim=-1).expand(2, 2, dino_dim)
    inv_s2 = 1.0 / math.sqrt(2.0)
    view_embs = F.normalize(torch.cat((dino_vec * inv_s2, clip_views * inv_s2), dim=-1), p=2, dim=-1)
    batch = EncodedBatch(
        embeddings=view_embs[:, 0, :],
        jitter_var=torch.zeros(2),
        view_embeddings=view_embs,
    )
    obs = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=dino_dim,
        clip_dim=128,
        lambda_prag=1.0,
        tau=tau,
        gamma_amb=gamma_amb,
        num_features=64,
        seed=0,
    )
    details = obs.score_detailed(batch)
    assert float(details.u_eot[0].item()) > float(details.u_eot[1].item())
    assert float(details.scores.score[0].item()) > float(details.scores.score[1].item())


def test_multi_niche_branching_archive_insertion_and_fair_branching() -> None:
    """Verify per-concept niche capping, frontier fallback, and under-explored branching priority."""
    cppn_cfg = CPPNConfig(render_size=32, color_mode="hsv")
    tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
    rng = random.Random(123)

    archive = MultiNicheBranchingArchive(
        margin_threshold=0.0,
        elites_per_niche=2,
        max_frontier_size=4,
    )

    # Insert 3 genomes into "butterfly" niche (should cap at 2 highest margins)
    g1 = create_initial_genome(cppn_cfg, tracker, rng)
    g2 = create_initial_genome(cppn_cfg, tracker, rng)
    g3 = create_initial_genome(cppn_cfg, tracker, rng)
    r1 = archive.insert(g1, "butterfly", eot_margin=0.01, u_eot=0.01, bald_score=0.5, generation=1)
    r2 = archive.insert(g2, "butterfly", eot_margin=0.04, u_eot=0.03, bald_score=0.6, generation=2)
    r3 = archive.insert(g3, "butterfly", eot_margin=0.02, u_eot=0.02, bald_score=0.7, generation=3)
    assert r1["new_concept"] and r1["niche_added"]
    assert not r2["new_concept"] and r2["niche_added"]
    assert not r3["new_concept"] and r3["niche_added"]
    assert len(archive.niches["butterfly"]) == 2
    assert [e.genome.genome_id for e in archive.niches["butterfly"]] == [g2.genome_id, g3.genome_id]

    # Insert negative-margin genome: should NOT create a concept niche, SHOULD enter frontier pool
    g_neg = create_initial_genome(cppn_cfg, tracker, rng)
    r_neg = archive.insert(g_neg, "skull", eot_margin=-0.02, u_eot=-0.01, bald_score=1.2, generation=4)
    assert not r_neg["niche_added"]
    assert "skull" not in archive.niches
    assert r_neg["frontier_added"]
    assert archive.frontier_pool[0].genome.genome_id == g_neg.genome_id

    # Branch once when only "butterfly" niche exists -> butterfly branch_count becomes 1
    b1 = archive.sample_branch_parents(k=1, rng=rng, prefer_underexplored=True)
    assert len(b1) == 1
    assert b1[0].concept_label == "butterfly"
    assert archive.branch_counts["butterfly"] == 1

    # Now discover a second concept "flower" (branch_count=0)
    g_fl = create_initial_genome(cppn_cfg, tracker, rng)
    archive.insert(g_fl, "flower", eot_margin=0.015, u_eot=0.01, bald_score=0.4, generation=5)
    assert archive.num_niches == 2

    # Next k=1 branch MUST prioritize under-explored "flower" over already-branched "butterfly"
    b2 = archive.sample_branch_parents(k=1, rng=rng, prefer_underexplored=True)
    assert len(b2) == 1
    assert b2[0].concept_label == "flower"
    assert archive.branch_counts["flower"] == 1

    # Diverse elites returns 1 top elite per concept niche first
    elites = archive.get_top_diverse_elites(max_items=2)
    assert {e.concept_label for e in elites} == {"butterfly", "flower"}


def test_branching_evolution_runner_3gen_smoke_and_resume(tmp_path: Path) -> None:
    """Fast 3-generation end-to-end smoke test (including branching, showcase, checkpoint & resume)."""
    cfg = load_config("configs/semantic_branching_efe.yaml")
    cfg.evolution.generations = 3
    cfg.evolution.pop_size = 8
    cfg.evolution.seed = 7
    cfg.evolution.device = "cpu"
    cfg.cppn.render_size = 24
    cfg.selection.num_parents = 4
    cfg.encoder.jitter_views = 1
    cfg.diagnostics.grid_interval = 2
    cfg.diagnostics.checkpoint_interval = 2
    cfg.observer.rff_dim = 64

    obj_protos, abs_protos = _make_orthogonal_prototypes(64, 10, dim=128, seed=5)
    enc = _SyntheticDualEncoder(dino_dim=32, clip_dim=128, obj_protos=obj_protos)
    obs = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        concept_labels=CONCRETE_CONCEPT_LABELS_64,
        abstract_labels=ABSTRACT_CONTROL_LABELS_10,
        dino_dim=32,
        clip_dim=128,
        lambda_prag=1.0,
        tau=20.0,
        gamma_amb=50.0,
        num_features=64,
        seed=7,
    )

    out_dir = tmp_path / "smoke_branching"
    runner = BranchingEvolutionRunner(
        cfg=cfg,
        output_dir=out_dir,
        branch_interval=1,
        branch_inject_count=2,
        encoder=enc,
        observer=obs,
    )
    summary = runner.run(verbose=False, render_showcase=True, showcase_tile_size=32, showcase_max_items=4)

    assert summary["generations"] == 3
    assert summary["num_concrete_concepts"] == 64
    assert summary["num_abstract_controls"] == 10
    assert summary["archive_summary"]["num_niches"] >= 1
    assert summary["archive_summary"]["total_branches"] >= 1
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "branching_showcase_32.png").exists()

    # Test --resume for 2 more generations (total 5)
    cfg.evolution.generations = 5
    runner2 = BranchingEvolutionRunner(
        cfg=cfg,
        output_dir=out_dir,
        branch_interval=1,
        branch_inject_count=2,
        encoder=enc,
        observer=obs,
        resume=True,
    )
    assert runner2._start_gen == 3
    summary2 = runner2.run(verbose=False, render_showcase=True, showcase_tile_size=32, showcase_max_items=4)
    assert summary2["generations"] == 5
    assert summary2["final_metrics"]["gen"] == 4


def test_lambda_epi_zero_pure_pragmatic_mode() -> None:
    """When lambda_epi=0.0, selection score must equal lambda_prag * zscore(u_eot) with zero BALD influence."""
    obj_protos, abs_protos = _make_orthogonal_prototypes(64, 10, dim=128, seed=31)
    dino_dim = 16
    clip_dim = 128
    inv_s2 = 1.0 / math.sqrt(2.0)

    # Three distinct DINOv2 embeddings; repeat candidate 1 in posterior so its BALD is much lower
    gen = torch.Generator().manual_seed(99)
    dino_vecs = F.normalize(torch.randn((3, dino_dim), generator=gen), p=2, dim=-1)
    clip_vecs = torch.stack(
        [
            abs_protos[0],                                                  # low u_eot
            obj_protos[0],                                                  # high u_eot
            F.normalize(0.5 * obj_protos[1] + 0.5 * abs_protos[1], dim=-1), # medium u_eot
        ],
        dim=0,
    )
    joint = F.normalize(torch.cat((dino_vecs * inv_s2, clip_vecs * inv_s2), dim=-1), p=2, dim=-1)
    views = joint.unsqueeze(1).repeat(1, 2, 1)
    batch = EncodedBatch(embeddings=joint, jitter_var=torch.zeros(3), view_embeddings=views)

    obs_no_bald = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        lambda_epi=0.0,
        lambda_prag=1.0,
        use_eot=True,
        gamma_amb=50.0,
        num_features=64,
        seed=13,
    )
    # Heavily condition RFF posterior on candidate 1 so candidate 1 has strictly lower BALD than candidate 0
    for g in range(5):
        obs_no_bald.update(batch, selected_indices=[1], generation=g)

    details = obs_no_bald.score_detailed(batch)
    assert float(details.raw_bald[0].item()) > float(details.raw_bald[1].item())
    expected_score = zscore_1d(details.u_eot)
    assert torch.allclose(details.scores.score, expected_score, atol=1e-6)
    # Candidate 1 (highest u_eot, lowest BALD) MUST win strictly when lambda_epi=0.0
    assert int(details.scores.score.argmax().item()) == 1

    # Verify state_dict round-trip and legacy default compatibility
    state = obs_no_bald.state_dict()
    assert state["lambda_epi"] == 0.0
    assert state["use_eot"] is True

    obs_restored = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        num_features=64,
        seed=13,
    )
    obs_restored.load_state_dict(state)
    assert obs_restored.lambda_epi == 0.0
    assert obs_restored.use_eot is True

    legacy_state = {k: v for k, v in state.items() if k not in ("lambda_epi", "use_eot")}
    obs_restored.load_state_dict(legacy_state)
    assert obs_restored.lambda_epi == 1.0
    assert obs_restored.use_eot is True


def test_use_eot_false_single_view_mode() -> None:
    """When use_eot=False, pragmatic utility evaluates only unperturbed view 0 with gamma_amb=0.0."""
    obj_protos, abs_protos = _make_orthogonal_prototypes(64, 10, dim=128, seed=41)
    dino_dim = 16
    clip_dim = 128
    inv_s2 = 1.0 / math.sqrt(2.0)

    # Candidate 0: phase-fragile (view 0 = pure object #0, view 1 = pure abstract #6)
    # Candidate 1: stable moderate object (both views = 0.75 * object #0 + 0.25 * abstract #6)
    v_obj = obj_protos[0]
    v_abs = abs_protos[6]
    v_stable = F.normalize(0.75 * v_obj + 0.25 * v_abs, p=2, dim=-1)

    clip_views = torch.stack(
        [
            torch.stack([v_obj, v_abs], dim=0),
            torch.stack([v_stable, v_stable], dim=0),
        ],
        dim=0,
    )  # (2, 2, 128)
    dino_views = F.normalize(torch.ones((1, dino_dim)), p=2, dim=-1).expand(2, 2, dino_dim)
    view_embs = F.normalize(
        torch.cat((dino_views * inv_s2, clip_views * inv_s2), dim=-1), p=2, dim=-1
    )
    batch = EncodedBatch(
        embeddings=view_embs[:, 0, :],
        jitter_var=torch.zeros(2),
        view_embeddings=view_embs,
    )

    obs_eot = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        lambda_epi=1.0,
        lambda_prag=1.0,
        use_eot=True,
        gamma_amb=50.0,
        num_features=64,
        seed=5,
    )
    obs_no_eot = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=dino_dim,
        clip_dim=clip_dim,
        lambda_epi=1.0,
        lambda_prag=1.0,
        use_eot=False,
        gamma_amb=50.0,  # Ignored when use_eot=False (enforces gamma_amb=0.0 & view 0 only)
        num_features=64,
        seed=5,
    )

    det_eot = obs_eot.score_detailed(batch)
    det_no_eot = obs_no_eot.score_detailed(batch)

    # With EoT enabled, stable candidate 1 beats phase-fragile candidate 0
    assert float(det_eot.u_var[0].item()) > 0.01
    assert float(det_eot.u_eot[1].item()) > float(det_eot.u_eot[0].item())
    assert float(det_eot.scores.score[1].item()) > float(det_eot.scores.score[0].item())

    # With use_eot=False, variance is identically zero and view-0-only u_broad lets fragile candidate 0 win
    assert torch.allclose(det_no_eot.u_var, torch.zeros_like(det_no_eot.u_var), atol=1e-12)
    single_ref = compute_broad_log_odds(clip_views[:, 0, :], obj_protos, abs_protos, tau=20.0)
    assert torch.allclose(det_no_eot.u_eot, single_ref["u_broad"], atol=1e-6)
    assert torch.allclose(det_no_eot.eot_margin, single_ref["margin"], atol=1e-6)
    assert float(det_no_eot.u_eot[0].item()) > float(det_no_eot.u_eot[1].item())
    assert float(det_no_eot.scores.score[0].item()) > float(det_no_eot.scores.score[1].item())


def test_default_observer_toggles_are_backwards_compatible() -> None:
    """Default observer toggles must preserve lambda_epi=1.0 and use_eot=True identically."""
    obj_protos, abs_protos = _make_orthogonal_prototypes(64, 10, dim=128, seed=51)
    obs_default = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=16,
        clip_dim=128,
        num_features=64,
        seed=17,
    )
    obs_explicit = EoTSemanticEfeObserver(
        object_text_embeds=obj_protos,
        abstract_text_embeds=abs_protos,
        dino_dim=16,
        clip_dim=128,
        lambda_epi=1.0,
        use_eot=True,
        num_features=64,
        seed=17,
    )
    assert obs_default.lambda_epi == 1.0
    assert obs_default.use_eot is True

    gen = torch.Generator().manual_seed(77)
    views = F.normalize(torch.randn((4, 2, 144), generator=gen), p=2, dim=-1)
    batch = EncodedBatch(embeddings=views[:, 0, :], view_embeddings=views)
    d1 = obs_default.score_detailed(batch)
    d2 = obs_explicit.score_detailed(batch)
    assert torch.allclose(d1.scores.score, d2.scores.score, atol=1e-7)
    assert torch.allclose(d1.u_eot, d2.u_eot, atol=1e-7)


def test_archive_detail_ranking_and_clone_deduplication() -> None:
    """Symmetric u_detail_eot archive ranking prevents silhouettes/clones from demoting detailed elites."""
    cppn_cfg = CPPNConfig(render_size=24, color_mode="hsv")
    tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
    rng = random.Random(777)

    archive = MultiNicheBranchingArchive(
        margin_threshold=0.0,
        elites_per_niche=3,
        max_frontier_size=8,
        rank_by="u_detail_eot",
        dedup_cos_threshold=0.995,
    )

    # Distinct unit CLIP embeddings for distinct phenotypes
    gen = torch.Generator().manual_seed(101)
    q, _ = torch.linalg.qr(torch.randn((16, 6), generator=gen))
    embs = F.normalize(q.T, p=2, dim=-1)

    g_detail = create_initial_genome(cppn_cfg, tracker, rng)
    g_sil1 = create_initial_genome(cppn_cfg, tracker, rng)
    g_sil1_clone = g_sil1.clone(new_genome_id=tracker.next_genome_id(), parent_ids=(g_sil1.genome_id,))
    g_sil2 = create_initial_genome(cppn_cfg, tracker, rng)
    g_sil3 = create_initial_genome(cppn_cfg, tracker, rng)
    g_better_detail = create_initial_genome(cppn_cfg, tracker, rng)

    # Insert high-detail elite with moderate broad margin
    r_det = archive.insert(
        g_detail, "eye", eot_margin=0.025, u_eot=0.010, bald_score=0.5,
        generation=10, clip_embedding=embs[0], u_detail_eot=0.042,
    )
    assert r_det["niche_added"] and r_det["new_concept"]

    # Insert three higher-broad-margin silhouettes with lower u_detail_eot
    archive.insert(
        g_sil1, "eye", eot_margin=0.048, u_eot=0.020, bald_score=0.6,
        generation=15, clip_embedding=embs[1], u_detail_eot=-0.002,
    )
    # Pixel-identical elitism clone of g_sil1 (cos=1.0) with +0.0002 jitter fluctuation must NOT flood slot 3
    r_clone = archive.insert(
        g_sil1_clone, "eye", eot_margin=0.049, u_eot=0.021, bald_score=0.6,
        generation=16, clip_embedding=embs[1].clone(), u_detail_eot=-0.0018,
    )
    assert not r_clone["niche_added"]
    assert len(archive.niches["eye"]) == 2

    archive.insert(
        g_sil2, "eye", eot_margin=0.046, u_eot=0.019, bald_score=0.5,
        generation=17, clip_embedding=embs[2], u_detail_eot=0.012,
    )
    archive.insert(
        g_sil3, "eye", eot_margin=0.045, u_eot=0.018, bald_score=0.5,
        generation=18, clip_embedding=embs[3], u_detail_eot=0.005,
    )

    # High-detail elite MUST remain #1 (bucket[0]), never evicted or demoted by silhouettes!
    bucket = archive.niches["eye"]
    assert len(bucket) == 3
    assert bucket[0].genome.genome_id == g_detail.genome_id
    assert [e.genome.genome_id for e in bucket] == [
        g_detail.genome_id, g_sil2.genome_id, g_sil3.genome_id,
    ]

    # A genuinely higher-detail candidate overtakes #1 cleanly even with lower broad margin
    r_better = archive.insert(
        g_better_detail, "eye", eot_margin=0.018, u_eot=0.008, bald_score=0.4,
        generation=25, clip_embedding=embs[4], u_detail_eot=0.055,
    )
    assert r_better["niche_added"]
    assert archive.niches["eye"][0].genome.genome_id == g_better_detail.genome_id
    assert archive.niches["eye"][1].genome.genome_id == g_detail.genome_id

    # Second niche with lower u_detail_eot but higher broad margin sorts AFTER "eye" in get_top_diverse_elites
    g_other = create_initial_genome(cppn_cfg, tracker, rng)
    archive.insert(
        g_other, "moon", eot_margin=0.090, u_eot=0.040, bald_score=0.5,
        generation=20, clip_embedding=embs[5], u_detail_eot=0.010,
    )
    top_div = archive.get_top_diverse_elites(max_items=2)
    assert [e.concept_label for e in top_div] == ["eye", "moon"]

    # Round-trip state_dict and legacy checkpoint compatibility
    state = archive.state_dict()
    restored = MultiNicheBranchingArchive()
    restored.load_state_dict(state)
    assert restored.rank_by == "u_detail_eot"
    assert restored.dedup_cos_threshold == 0.995
    assert restored.niches["eye"][0].u_detail_eot == 0.055

    legacy_state = {k: v for k, v in state.items() if k not in ("rank_by", "dedup_cos_threshold")}
    legacy_restored = MultiNicheBranchingArchive()
    legacy_restored.load_state_dict(legacy_state)
    assert legacy_restored.rank_by == "eot_margin"
    assert legacy_restored.dedup_cos_threshold is None


def test_multi_concept_detail_scorer_matches_critic_exact() -> None:
    """Vectorized MultiConceptDetailScorer must match DetailAwareEoTCritic to float32 machine epsilon."""
    from efe_picbreeder.engine.exaptation import DetailAwareEoTCritic, MultiConceptDetailScorer

    gen = torch.Generator().manual_seed(314)
    clip_dim = 32
    concepts = ("eye", "sword", "heart", "violin")
    neg_shared = F.normalize(torch.randn((8, clip_dim), generator=gen), p=2, dim=-1)

    critics: dict[str, DetailAwareEoTCritic] = {}
    pos_means = []
    for c in concepts:
        pos = F.normalize(torch.randn((4, clip_dim), generator=gen), p=2, dim=-1)
        critics[c] = DetailAwareEoTCritic(
            target_concept=c,
            pos_text_embeds=pos,
            neg_text_embeds=neg_shared,
            gamma_amb=50.0,
            brightness_reg_weight=0.15,
            min_brightness=0.08,
            min_contrast=0.05,
        )
        pos_means.append(pos.mean(dim=0))

    scorer_2d = MultiConceptDetailScorer(
        concept_labels=concepts,
        pos_mean_embeds=torch.stack(pos_means, dim=0),
        neg_text_embeds=neg_shared,
        gamma_amb=50.0,
        brightness_reg_weight=0.15,
        min_brightness=0.08,
        min_contrast=0.05,
    )
    scorer_factory = MultiConceptDetailScorer.from_critic_factory(
        concept_labels=concepts,
        critic_factory=lambda c: critics[c],
    )

    clip_views = F.normalize(torch.randn((4, 2, clip_dim), generator=gen), p=2, dim=-1)
    # Include both normal and dark/flat images to test visibility regularizer parity too
    images = torch.rand((4, 3, 24, 24), generator=gen)
    images[1] *= 0.03  # dark/flat image

    vec_2d = scorer_2d.score_selected_concepts(clip_views, concepts, images=images)
    vec_fac = scorer_factory.score_selected_concepts(clip_views, concepts, images=images)
    ref = torch.tensor(
        [
            float(critics[c].score_clip_views(clip_views[i : i + 1], images=images[i : i + 1]).u_detail_eot[0].item())
            for i, c in enumerate(concepts)
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(vec_2d, ref, atol=1e-6)
    assert torch.allclose(vec_fac, ref, atol=1e-6)

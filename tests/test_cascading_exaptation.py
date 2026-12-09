"""Unit tests for Phase 12C Closed-Loop Cascading Exaptation."""

from __future__ import annotations

import json
import random
import zlib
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
from efe_picbreeder.cppn import (
    CPPNRenderer,
    ConnGene,
    InnovationTracker,
    NodeGene,
    NodeKind,
    create_initial_genome,
    crossover,
    mutate_genome,
)
from efe_picbreeder.encoder.base import BaseEncoder
from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive
from efe_picbreeder.engine.cascading_exaptation import (
    CascadeLineageTracker,
    CascadingConfig,
    CascadingExaptationRunner,
    rebase_burst_genome_to_outer_tracker,
)
from efe_picbreeder.engine.exaptation import (
    ANTI_SILHOUETTE_NEGATIVE_PROMPTS,
    DetailAwareEoTCritic,
)
from efe_picbreeder.observer.semantic_efe import EoTSemanticEfeObserver


class MockDualBackboneEncoder(BaseEncoder):
    """Fast deterministic dual-backbone (DINOv2 + CLIP) mock encoder for unit tests."""

    def __init__(self, dino_dim: int = 24, clip_dim: int = 16, seed: int = 19) -> None:
        self.dino_dim = dino_dim
        self.clip_dim = clip_dim
        self.dim = dino_dim + clip_dim
        self.device = torch.device("cpu")
        self.clip_model_name = "mock-clip"
        self.dinov2_model_name = "mock-dino"
        gen = torch.Generator().manual_seed(seed)
        self._proj_dino = torch.randn(192, dino_dim, generator=gen)
        self._proj_clip = torch.randn(192, clip_dim, generator=gen)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(images.float(), (8, 8)).reshape(images.shape[0], -1)
        z_dino = F.normalize(pooled @ self._proj_dino, p=2, dim=-1, eps=1e-12)
        raw_clip = pooled @ self._proj_clip
        # Give coordinate 0 a positive bias so positive-hemisphere object prototypes beat abstract controls
        raw_clip[:, 0] = raw_clip[:, 0].abs() + 1.5
        z_clip = F.normalize(raw_clip, p=2, dim=-1, eps=1e-12)
        return torch.cat((z_dino, z_clip), dim=-1)


def _make_mock_observer(dino_dim: int = 24, clip_dim: int = 16, seed: int = 7) -> EoTSemanticEfeObserver:
    """Create a deterministic mock EoTSemanticEfeObserver where concrete objects beat abstracts easily."""
    gen = torch.Generator().manual_seed(seed)
    labels = ("eye", "apple", "butterfly", "frog", "guitar", "skull", "mask", "mushroom")
    # Put object prototypes in the +e0 hemisphere and abstract controls in the -e0 hemisphere
    raw_obj = torch.randn(len(labels), clip_dim, generator=gen)
    raw_obj[:, 0] = raw_obj[:, 0].abs() + 1.5
    obj_embeds = F.normalize(raw_obj, p=2, dim=-1)

    raw_abs = torch.randn(4, clip_dim, generator=gen)
    raw_abs[:, 0] = -raw_abs[:, 0].abs() - 1.5
    abs_embeds = F.normalize(raw_abs, p=2, dim=-1)
    return EoTSemanticEfeObserver(
        object_text_embeds=obj_embeds,
        abstract_text_embeds=abs_embeds,
        concept_labels=labels,
        abstract_labels=("stripes", "gradient", "noise", "blank"),
        dino_dim=dino_dim,
        lambda_prag=1.0,
        tau=20.0,
        gamma_amb=50.0,
        num_features=64,
        lengthscales=(0.5, 1.0),
        seed=seed,
        device="cpu",
    )


def _make_mock_critic_factory(clip_dim: int = 16) -> callable:
    def _factory(concept: str) -> DetailAwareEoTCritic:
        seed = zlib.crc32(concept.encode("utf-8")) % 10000
        gen = torch.Generator().manual_seed(seed)
        base = F.normalize(torch.randn(1, clip_dim, generator=gen), p=2, dim=-1)
        pos = F.normalize(base.repeat(4, 1) + 0.05 * torch.randn(4, clip_dim, generator=gen), p=2, dim=-1)
        neg = F.normalize(
            -base.repeat(len(ANTI_SILHOUETTE_NEGATIVE_PROMPTS), 1)
            + 0.2 * torch.randn(len(ANTI_SILHOUETTE_NEGATIVE_PROMPTS), clip_dim, generator=gen),
            p=2,
            dim=-1,
        )
        return DetailAwareEoTCritic(
            target_concept=concept,
            pos_text_embeds=pos,
            neg_text_embeds=neg,
            gamma_amb=50.0,
            brightness_reg_weight=0.15,
        )

    return _factory


def _make_fast_exp_config(generations: int = 5, pop_size: int = 12, seed: int = 42) -> ExperimentConfig:
    return ExperimentConfig(
        evolution=EvolutionConfig(pop_size=pop_size, generations=generations, seed=seed, device="cpu"),
        cppn=CPPNConfig(render_size=24, color_mode="hsv", init_hidden_nodes=2),
        neat=NEATConfig(elitism=2),
        selection=SelectionConfig(mode="boltzmann", num_parents=4, beta=2.0, adaptive_beta=False),
        encoder=EncoderConfig(
            backend="dinov2_clip",
            model_name="mock",
            cpu_bf16=False,
            jitter_views=1,
            jitter_max_shift_px=1.0,
        ),
        observer=ObserverConfig(
            kind="eot_semantic_efe",
            rff_dim=64,
            rff_lengthscales=(0.5, 1.0),
            preseed_trivial=True,
        ),
        diagnostics=DiagnosticsConfig(grid_interval=0, checkpoint_interval=0),
    )


def test_rebase_burst_genome_collision_free_and_pixel_identical() -> None:
    """Rebasing a burst genome preserves source IDs, avoids outer collisions, and renders identically."""
    rng = random.Random(42)
    cppn_cfg = CPPNConfig(render_size=24, color_mode="hsv", init_hidden_nodes=2)
    outer_tracker = InnovationTracker(initial_node_id=cppn_cfg.num_inputs + cppn_cfg.num_outputs)
    stone = create_initial_genome(cppn_cfg, outer_tracker, rng)

    # Simulate outer evolution advancing tracker counters far past stone
    outer_tracker.load_state_dict(
        {
            "next_innovation": 500,
            "next_node_id": 100,
            "next_genome_id": 250,
        }
    )

    # Simulate a burst adding a new node ID 20 and new connections 200, 201 (which would collide with outer < 500!)
    burst_elite = stone.clone()
    burst_elite.genome_id = stone.genome_id + 5
    burst_elite.nodes[20] = NodeGene(id=20, kind=NodeKind.HIDDEN, activation_id=0, bias=0.25)
    burst_elite.connections[200] = ConnGene(in_id=0, out_id=20, weight=0.9, enabled=True, innovation_id=200)
    burst_elite.connections[201] = ConnGene(in_id=20, out_id=4, weight=-0.7, enabled=True, innovation_id=201)

    rebased = rebase_burst_genome_to_outer_tracker(burst_elite, stone, outer_tracker)

    # Source IDs preserved
    for nid in stone.nodes:
        assert nid in rebased.nodes
    for innov in stone.connections:
        assert innov in rebased.connections

    # Burst-new IDs strictly beyond outer_tracker's previous counters
    new_nodes = set(rebased.nodes.keys()) - set(stone.nodes.keys())
    new_innovs = set(rebased.connections.keys()) - set(stone.connections.keys())
    assert len(new_nodes) == 1
    assert next(iter(new_nodes)) >= 100
    assert len(new_innovs) == 2
    assert all(i >= 500 for i in new_innovs)
    assert rebased.genome_id == 250
    assert rebased.parent_ids == (stone.genome_id,)

    # Rendered pixels must be bit-for-bit identical
    renderer = CPPNRenderer(cppn_cfg, device="cpu")
    imgs = renderer.render_batch([burst_elite, rebased], render_size=24)
    max_diff = float((imgs[0] - imgs[1]).abs().max().item())
    assert max_diff < 1e-6


def test_ancestry_cascade_propagation_through_mutation_and_crossover() -> None:
    """Verify ancestry_burst_tags propagate across cloning, mutation, crossover, and multi-hop bursts."""
    rng = random.Random(123)
    cppn_cfg = CPPNConfig(render_size=24, color_mode="hsv", init_hidden_nodes=2)
    neat_cfg = NEATConfig()
    tracker = InnovationTracker(initial_node_id=7)

    g0 = create_initial_genome(cppn_cfg, tracker, rng)
    g1 = create_initial_genome(cppn_cfg, tracker, rng)
    lineage = CascadeLineageTracker()
    lineage.register_initial([g0, g1], generation=0)
    assert lineage.get_burst_tags(g0.genome_id) == frozenset()

    # Burst #1 on "eye" from g0
    burst_eye = g0.clone(new_genome_id=tracker.next_genome_id(), parent_ids=(g0.genome_id,))
    lineage.register_burst_elite(
        elite_genome=burst_eye,
        source_genome_id=g0.genome_id,
        target_concept="eye",
        burst_id=1,
        generation=10,
    )
    assert getattr(burst_eye, "is_burst_refined") is True
    assert getattr(burst_eye, "cascade_source_concept") == "eye"
    assert lineage.get_burst_tags(burst_eye.genome_id) == frozenset({"eye"})

    # Mutated child inherits "eye" tag (is_burst_refined=False since it's a descendant)
    child_eye = burst_eye.clone(new_genome_id=tracker.next_genome_id(), parent_ids=(burst_eye.genome_id,))
    mutate_genome(child_eye, neat_cfg, cppn_cfg, tracker, rng)
    lineage.register_offspring([child_eye], generation=11)
    assert getattr(child_eye, "is_burst_refined") is False
    assert lineage.get_burst_tags(child_eye.genome_id) == frozenset({"eye"})

    # Burst #2 on "apple" triggered from child_eye -> captures multi-hop burst-to-burst chain eye -> apple!
    burst_apple = child_eye.clone(new_genome_id=tracker.next_genome_id(), parent_ids=(child_eye.genome_id,))
    lineage.register_burst_elite(
        elite_genome=burst_apple,
        source_genome_id=child_eye.genome_id,
        target_concept="apple",
        burst_id=2,
        generation=30,
    )
    assert lineage.get_burst_tags(burst_apple.genome_id) == frozenset({"eye", "apple"})
    assert len(lineage.burst_to_burst_chains) == 1
    assert lineage.burst_to_burst_chains[0]["source_burst_concept"] == "eye"
    assert lineage.burst_to_burst_chains[0]["target_burst_concept"] == "apple"

    # Crossover between burst_apple and unrelated g1 inherits union {"eye", "apple"}
    hybrid = crossover(burst_apple, g1, score1=2.0, score2=1.0, tracker=tracker, rng=rng)
    lineage.register_offspring([hybrid], generation=31)
    assert lineage.get_burst_tags(hybrid.genome_id) == frozenset({"eye", "apple"})

    # Archive analysis counts cross-concept cascades accurately
    archive = MultiNicheBranchingArchive(margin_threshold=0.0, elites_per_niche=3)
    archive.insert(burst_eye, "eye", eot_margin=0.04, u_eot=0.01, bald_score=1.0, generation=10)
    archive.insert(child_eye, "frog", eot_margin=0.03, u_eot=0.01, bald_score=1.0, generation=15)
    archive.insert(hybrid, "pumpkin", eot_margin=0.035, u_eot=0.01, bald_score=1.0, generation=32)
    archive.insert(g1, "moon", eot_margin=0.02, u_eot=0.005, bald_score=1.0, generation=5)

    lineage.record_niche_insertion(child_eye, "frog", eot_margin=0.03, generation=15)
    lineage.record_niche_insertion(hybrid, "pumpkin", eot_margin=0.035, generation=32)

    analysis = lineage.analyze_archive_cascades(archive, burst_concepts=["eye", "apple"])
    # "frog" (from eye) and "pumpkin" (from eye, apple) are cross-concept top elites; "eye" is same-concept; "moon" is unbursted
    assert analysis["num_final_top_cross_concept_niches"] == 2
    assert set(analysis["final_top_cross_concept_niches"].keys()) == {"frog", "pumpkin"}
    assert analysis["by_burst_source"]["eye"]["num_final_top_cross"] == 2
    assert analysis["by_burst_source"]["apple"]["num_final_top_cross"] == 1
    assert analysis["num_burst_to_burst_chains"] == 1


def test_automatic_trigger_warmup_cooldown_cap_and_first_time_guard(tmp_path: Path) -> None:
    """Verify automatic burst trigger obeys warmup, threshold, cooldown, first-time-per-niche, and cap."""
    encoder = MockDualBackboneEncoder()
    observer = _make_mock_observer()
    exp_cfg = _make_fast_exp_config(generations=6, pop_size=8, seed=11)
    casc_cfg = CascadingConfig(
        burst_threshold=0.020,
        burst_trigger_metric="u_eot",
        max_bursts=2,
        min_burst_gen=2,
        burst_cooldown=3,
        burst_generations=2,
        burst_pop_size=6,
        burst_num_parents=2,
        burst_elitism=1,
        burst_preseed_trivial=False,
    )
    runner = CascadingExaptationRunner(
        cfg=exp_cfg,
        output_dir=tmp_path / "trig_test",
        cascading_cfg=casc_cfg,
        encoder=encoder,
        observer=observer,
        critic_factory=_make_mock_critic_factory(),
    )

    # Seed archive with 3 concepts: "eye" (u_eot=0.99), "apple" (u_eot=0.95), "frog" (u_eot=0.015 < thresh)
    g_eye, g_apple, g_frog = runner.population[0], runner.population[1], runner.population[2]
    runner.archive.insert(g_eye, "eye", eot_margin=0.99, u_eot=0.99, bald_score=1.0, generation=1)
    runner.archive.insert(g_apple, "apple", eot_margin=0.95, u_eot=0.95, bald_score=1.0, generation=1)
    runner.archive.insert(g_frog, "frog", eot_margin=0.02, u_eot=0.015, bald_score=1.0, generation=1)

    # Gen 1 < min_burst_gen (2) -> blocked
    assert runner._select_burst_candidate(gen=1) is None

    # Gen 2 >= min_burst_gen -> selects highest crossing concept "eye"
    cand = runner._select_burst_candidate(gen=2)
    assert cand is not None
    assert cand[0] == "eye"
    assert cand[2] == pytest.approx(0.99)

    # Run burst #1 at gen 2
    ev1, elite1, _ = runner._run_and_integrate_burst(2, cand[0], cand[1], cand[2], verbose=False)
    assert ev1.burst_id == 1
    assert ev1.target_concept == "eye"
    assert getattr(elite1, "is_burst_refined") is True
    assert getattr(elite1, "cascade_source_concept") == "eye"

    # Gen 3 & 4 blocked by cooldown (3 gens -> next ready at gen 5)
    assert runner._select_burst_candidate(gen=3) is None
    assert runner._select_burst_candidate(gen=4) is None

    # Gen 5 -> "eye" is already bursted (first-time guard), "frog" < 0.020, so selects "apple"!
    cand2 = runner._select_burst_candidate(gen=5)
    assert cand2 is not None
    assert cand2[0] == "apple"

    ev2, _, _ = runner._run_and_integrate_burst(5, cand2[0], cand2[1], cand2[2], verbose=False)
    assert ev2.burst_id == 2
    assert ev2.target_concept == "apple"

    # Even after cooldown with a brand-new high-u_eot niche, cap max_bursts=2 blocks burst #3
    g_mask = runner.population[3]
    runner.archive.insert(g_mask, "mask", eot_margin=0.06, u_eot=0.050, bald_score=1.0, generation=8)
    assert runner._select_burst_candidate(gen=10) is None


def test_feedback_injection_into_archive_and_breeding_pool(tmp_path: Path) -> None:
    """Verify burst elite is injected into BOTH global archive and next outer generation population."""
    encoder = MockDualBackboneEncoder()
    observer = _make_mock_observer()
    exp_cfg = _make_fast_exp_config(generations=4, pop_size=12, seed=55)
    casc_cfg = CascadingConfig(
        burst_threshold=-1.0,  # guarantee trigger as soon as any niche exists
        burst_trigger_metric="eot_margin",
        max_bursts=1,
        min_burst_gen=0,
        burst_cooldown=1,
        burst_generations=2,
        burst_pop_size=6,
        burst_num_parents=2,
        burst_elitism=1,
        burst_inject_exact=True,
        burst_inject_children=3,
        burst_inject_crossovers=1,
        burst_preseed_trivial=False,
    )
    runner = CascadingExaptationRunner(
        cfg=exp_cfg,
        output_dir=tmp_path / "feedback_test",
        cascading_cfg=casc_cfg,
        encoder=encoder,
        observer=observer,
        critic_factory=_make_mock_critic_factory(),
    )

    # Seed one niche and trigger burst manually at gen 0
    stone = runner.population[0]
    runner.archive.insert(stone, "eye", eot_margin=0.05, u_eot=0.02, bald_score=1.0, generation=0)
    cand = runner._select_burst_candidate(gen=0)
    assert cand is not None
    ev, rebased_elite, _ = runner._run_and_integrate_burst(0, cand[0], cand[1], cand[2], verbose=False)

    # Inject into next_population and register offspring
    base_next = [g.clone(new_genome_id=runner.tracker.next_genome_id(), parent_ids=(g.genome_id,)) for g in runner.population]
    injected_pop = runner._inject_burst_elite_into_population(
        next_pop=base_next,
        rebased_elite=rebased_elite,
        current_population=runner.population,
        winner_idx=[0, 1, 2, 3],
        scores_list=[float(i) for i in range(len(runner.population))],
    )
    runner.lineage.register_offspring(injected_pop, generation=1)

    # Check exact elite + children + crossover (1 + 3 + 1 = 5) all carry "eye" burst tag
    assert len(injected_pop) == exp_cfg.evolution.pop_size
    tagged = [g for g in injected_pop if "eye" in runner.lineage.get_burst_tags(g.genome_id)]
    exact = [g for g in injected_pop if g.genome_id == rebased_elite.genome_id]
    assert len(exact) == 1
    assert getattr(exact[0], "is_burst_refined") is True
    assert getattr(exact[0], "cascade_source_concept") == "eye"
    assert len(tagged) == 5
    # Verify outer elitism slots at index 0..1 were NOT overwritten
    assert injected_pop[0].genome_id == base_next[0].genome_id
    assert injected_pop[1].genome_id == base_next[1].genome_id
    assert ev.burst_evals == 12


def test_fast_5gen_mock_smoke_end_to_end(tmp_path: Path) -> None:
    """Fast 5-gen end-to-end mock smoke test verifying bursts, eval accounting, and summary.json."""
    encoder = MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=31)
    observer = _make_mock_observer(dino_dim=24, clip_dim=16, seed=31)
    exp_cfg = _make_fast_exp_config(generations=5, pop_size=10, seed=42)
    casc_cfg = CascadingConfig(
        burst_threshold=0.001,  # low threshold so bursts trigger during 5-gen mock run
        burst_trigger_metric="eot_margin",
        max_bursts=2,
        min_burst_gen=1,
        burst_cooldown=2,
        burst_generations=3,
        burst_pop_size=6,
        burst_num_parents=2,
        burst_elitism=1,
        burst_inject_exact=True,
        burst_inject_children=2,
        burst_inject_crossovers=1,
        burst_preseed_trivial=False,
    )

    out_dir = tmp_path / "smoke_5gen"
    runner = CascadingExaptationRunner(
        cfg=exp_cfg,
        output_dir=out_dir,
        cascading_cfg=casc_cfg,
        encoder=encoder,
        observer=observer,
        critic_factory=_make_mock_critic_factory(clip_dim=16),
    )

    summary = runner.run(verbose=False, render_showcase=False)

    # Exact evaluation budget accounting
    n_bursts = summary["eval_budget"]["num_bursts_triggered"]
    assert n_bursts >= 1
    assert n_bursts <= 2
    assert summary["eval_budget"]["outer_evals"] == 5 * 10
    assert summary["eval_budget"]["burst_evals"] == n_bursts * 3 * 6
    assert summary["eval_budget"]["total_evals"] == 50 + n_bursts * 18

    # Burst events & cascade analysis persisted in summary.json
    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(loaded["burst_events"]) == n_bursts
    assert "cascade_analysis" in loaded
    assert "num_final_top_cross_concept_niches" in loaded["cascade_analysis"]
    assert loaded["archive_summary"]["num_niches"] >= 1
    # Verify burst descendants actually persisted into later outer generations
    metrics = runner.logger.load_metrics()
    assert len(metrics) == 5
    assert any(m["pop_burst_descendant_frac"] > 0.0 for m in metrics)


def test_burst_elite_retained_as_top1_against_higher_broad_margin_silhouettes(tmp_path: Path) -> None:
    """Regression test (Seed 137 bug): a high-u_detail_eot burst elite must NOT be demoted or
    evicted by lower-detail outer silhouettes with higher broad eot_margin, while a genuinely
    higher-detail descendant CAN supersede it cleanly.
    """
    from efe_picbreeder.engine.exaptation import MultiConceptDetailScorer

    encoder = MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=41)
    observer = _make_mock_observer(dino_dim=24, clip_dim=16, seed=41)
    critic_factory = _make_mock_critic_factory(clip_dim=16)
    detail_scorer = MultiConceptDetailScorer.from_critic_factory(
        concept_labels=observer.concept_labels,
        critic_factory=critic_factory,
    )
    exp_cfg = _make_fast_exp_config(generations=4, pop_size=8, seed=137)
    casc_cfg = CascadingConfig(
        burst_threshold=0.020,
        burst_trigger_metric="eot_margin",
        max_bursts=1,
        min_burst_gen=0,
        burst_cooldown=1,
        burst_generations=3,
        burst_pop_size=6,
        burst_num_parents=2,
        burst_elitism=1,
        burst_preseed_trivial=False,
    )

    runner = CascadingExaptationRunner(
        cfg=exp_cfg,
        output_dir=tmp_path / "retention_regression",
        cascading_cfg=casc_cfg,
        encoder=encoder,
        observer=observer,
        critic_factory=critic_factory,
        detail_scorer=detail_scorer,
        archive_rank_by="u_detail_eot",
        archive_dedup_cos_threshold=0.995,
    )

    gen = torch.Generator().manual_seed(909)
    q, _ = torch.linalg.qr(torch.randn((16, 6), generator=gen))
    embs = F.normalize(q.T, p=2, dim=-1)

    # Seed stepping stone and simulate a burst-refined elite with higher u_detail_eot (+0.042)
    # but lower broad eot_margin (+0.024) than subsequent outer silhouettes (+0.048..+0.045)
    stone = runner.population[0]
    runner.archive.insert(
        stone, "eye", eot_margin=0.026, u_eot=0.010, bald_score=1.0,
        generation=10, clip_embedding=embs[0], u_detail_eot=0.005,
    )
    burst_elite = stone.clone(new_genome_id=runner.tracker.next_genome_id(), parent_ids=(stone.genome_id,))
    runner.lineage.register_burst_elite(burst_elite, stone.genome_id, "eye", burst_id=1, generation=20)
    ins_b = runner.archive.insert(
        burst_elite, "eye", eot_margin=0.024, u_eot=0.009, bald_score=1.0,
        generation=20, clip_embedding=embs[1], u_detail_eot=0.042,
    )
    assert ins_b["niche_added"]
    assert runner.archive.niches["eye"][0].genome.genome_id == burst_elite.genome_id

    # Bombard the same niche with 3 higher-broad-margin, low-detail silhouettes + an elitism clone
    for idx_s, (bm, ud) in enumerate(((0.048, -0.002), (0.046, 0.008), (0.045, 0.015))):
        sil = runner.population[idx_s + 1]
        runner.archive.insert(
            sil, "eye", eot_margin=bm, u_eot=0.020, bald_score=0.9,
            generation=40 + idx_s, clip_embedding=embs[2 + idx_s], u_detail_eot=ud,
        )
    sil_clone = runner.population[1].clone(
        new_genome_id=runner.tracker.next_genome_id(),
        parent_ids=(runner.population[1].genome_id,),
    )
    runner.archive.insert(
        sil_clone, "eye", eot_margin=0.049, u_eot=0.021, bald_score=0.9,
        generation=45, clip_embedding=embs[2].clone(), u_detail_eot=-0.0019,
    )

    # Burst elite MUST remain #1 in "eye" (not rejected, not evicted, not demoted!)
    assert runner.archive.niches["eye"][0].genome.genome_id == burst_elite.genome_id
    assert runner.archive.niches["eye"][0].u_detail_eot == pytest.approx(0.042)

    # Trigger check across full bucket: even if bucket[0] has eot_margin < threshold (0.015 < 0.022),
    # a niche with another archived elite >= threshold still triggers and forks from bucket[0]
    runner.archive.insert(
        runner.population[4], "apple", eot_margin=0.028, u_eot=0.010, bald_score=0.8,
        generation=50, clip_embedding=embs[0], u_detail_eot=0.001,
    )
    runner.archive.insert(
        runner.population[5], "apple", eot_margin=0.015, u_eot=0.006, bald_score=0.8,
        generation=51, clip_embedding=embs[5], u_detail_eot=0.030,
    )
    runner.bursted_concepts.add("eye")
    cand = runner._select_burst_candidate(gen=60)
    assert cand is not None
    assert cand[0] == "apple"
    assert cand[1].genome.genome_id == runner.population[5].genome_id  # highest u_detail_eot stepping stone
    assert cand[2] == pytest.approx(0.028)


def test_symmetric_archive_ranking_between_flat_and_cascading(tmp_path: Path) -> None:
    """Verify BranchingEvolutionRunner (flat) and CascadingExaptationRunner use 100% identical,
    symmetric archive ranking & deduplication rules with zero asymmetric privilege, and preserve
    exact eval-budget parity and post-fix outer cross-concept cascade accounting.
    """
    from efe_picbreeder.engine.branching_archive import BranchingEvolutionRunner
    from efe_picbreeder.engine.exaptation import MultiConceptDetailScorer

    critic_factory = _make_mock_critic_factory(clip_dim=16)

    # 1. Exact symmetry check: with max_bursts=0 and identical seed/encoder/observer/detail_scorer,
    #    flat_branching and cascading_efe must build identical u_detail_eot-ranked archives.
    enc_flat = MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=73)
    obs_flat = _make_mock_observer(dino_dim=24, clip_dim=16, seed=73)
    ds_flat = MultiConceptDetailScorer.from_critic_factory(obs_flat.concept_labels, critic_factory)

    enc_casc = MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=73)
    obs_casc = _make_mock_observer(dino_dim=24, clip_dim=16, seed=73)
    ds_casc = MultiConceptDetailScorer.from_critic_factory(obs_casc.concept_labels, critic_factory)

    cfg_flat = _make_fast_exp_config(generations=4, pop_size=10, seed=99)
    cfg_casc = _make_fast_exp_config(generations=4, pop_size=10, seed=99)

    flat_runner = BranchingEvolutionRunner(
        cfg=cfg_flat,
        output_dir=tmp_path / "sym_flat",
        encoder=enc_flat,
        observer=obs_flat,
        detail_scorer=ds_flat,
        archive_rank_by="u_detail_eot",
        archive_dedup_cos_threshold=0.995,
    )
    casc_zero = CascadingExaptationRunner(
        cfg=cfg_casc,
        output_dir=tmp_path / "sym_casc_0b",
        cascading_cfg=CascadingConfig(max_bursts=0, burst_preseed_trivial=False),
        encoder=enc_casc,
        observer=obs_casc,
        critic_factory=critic_factory,
        detail_scorer=ds_casc,
        archive_rank_by="u_detail_eot",
        archive_dedup_cos_threshold=0.995,
    )

    assert flat_runner.archive.rank_by == casc_zero.archive.rank_by == "u_detail_eot"
    assert flat_runner.archive.dedup_cos_threshold == casc_zero.archive.dedup_cos_threshold == 0.995
    assert flat_runner.archive.margin_threshold == casc_zero.archive.margin_threshold

    flat_runner.run(verbose=False, render_showcase=False)
    casc_zero.run(verbose=False, render_showcase=False)

    assert set(flat_runner.archive.niches.keys()) == set(casc_zero.archive.niches.keys())
    assert len(flat_runner.archive.niches) >= 1
    for c in flat_runner.archive.niches:
        f_b = flat_runner.archive.niches[c]
        c_b = casc_zero.archive.niches[c]
        assert [e.genome.genome_id for e in f_b] == [e.genome.genome_id for e in c_b]
        for fe, ce in zip(f_b, c_b):
            assert fe.u_detail_eot is not None and ce.u_detail_eot is not None
            assert fe.u_detail_eot == pytest.approx(ce.u_detail_eot, abs=1e-6)
        # Verify monotonic descending u_detail_eot order inside every niche of BOTH arms
        for i in range(len(f_b) - 1):
            assert f_b[i].u_detail_eot >= f_b[i + 1].u_detail_eot

    # 2. Exact matched-budget parity + post-fix outer cascade accounting with bursts enabled
    enc_c1 = MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=81)
    obs_c1 = _make_mock_observer(dino_dim=24, clip_dim=16, seed=81)
    ds_c1 = MultiConceptDetailScorer.from_critic_factory(obs_c1.concept_labels, critic_factory)
    casc_1 = CascadingExaptationRunner(
        cfg=_make_fast_exp_config(generations=5, pop_size=12, seed=42),
        output_dir=tmp_path / "sym_casc_1b",
        cascading_cfg=CascadingConfig(
            burst_threshold=0.001,
            max_bursts=1,
            min_burst_gen=1,
            burst_cooldown=2,
            burst_generations=2,
            burst_pop_size=6,
            burst_num_parents=2,
            burst_elitism=1,
            burst_preseed_trivial=False,
        ),
        encoder=enc_c1,
        observer=obs_c1,
        critic_factory=critic_factory,
        detail_scorer=ds_c1,
        archive_rank_by="u_detail_eot",
        archive_dedup_cos_threshold=0.995,
    )
    s_casc = casc_1.run(verbose=False, render_showcase=False)
    # 5*12 = 60 outer + 1*2*6 = 12 burst = 72 total evals == 6 flat gens * 12 pop
    assert s_casc["eval_budget"]["num_bursts_triggered"] == 1
    assert s_casc["eval_budget"]["outer_evals"] == 60
    assert s_casc["eval_budget"]["burst_evals"] == 12
    assert s_casc["eval_budget"]["total_evals"] == 72

    enc_f1 = MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=81)
    obs_f1 = _make_mock_observer(dino_dim=24, clip_dim=16, seed=81)
    ds_f1 = MultiConceptDetailScorer.from_critic_factory(obs_f1.concept_labels, critic_factory)
    flat_matched = BranchingEvolutionRunner(
        cfg=_make_fast_exp_config(generations=6, pop_size=12, seed=42),
        output_dir=tmp_path / "sym_flat_matched",
        encoder=enc_f1,
        observer=obs_f1,
        detail_scorer=ds_f1,
        archive_rank_by="u_detail_eot",
        archive_dedup_cos_threshold=0.995,
    )
    s_flat = flat_matched.run(verbose=False, render_showcase=False)
    assert s_flat["generations"] * s_flat["pop_size"] == s_casc["eval_budget"]["total_evals"] == 72
    assert "num_all_time_outer_cross_concept_niches" in s_casc["cascade_analysis"]
    assert s_casc["archive_summary"]["rank_by"] == "u_detail_eot"
    assert s_flat["archive_summary"]["rank_by"] == "u_detail_eot"

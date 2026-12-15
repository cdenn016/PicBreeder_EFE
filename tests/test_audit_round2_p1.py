"""Regression tests for the second round of Paper 1 audit fixes (docs/audit-verification_2026-12-15.md)."""

from __future__ import annotations

import random

import numpy as np

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.genome import InnovationTracker, create_initial_genome
from efe_picbreeder.diagnostics.selector_ufr import UFR_METRIC_HIGHER_IS_BETTER, UFR_METRICS
from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive
from efe_picbreeder.stats import sign_flip_pvalues


def test_d3_every_ufr_metric_has_a_direction() -> None:
    assert set(UFR_METRIC_HIGHER_IS_BETTER) == set(UFR_METRICS)
    assert UFR_METRIC_HIGHER_IS_BETTER["novel_map_fraction"] is False
    assert UFR_METRIC_HIGHER_IS_BETTER["dense_forget_held_out_mse"] is False
    assert UFR_METRIC_HIGHER_IS_BETTER["col_sweep_straightness"] is True


def test_m1_sign_flip_is_scale_invariant() -> None:
    d = np.array([1.0, 1.0, 1.0, 1.0, 0.4])
    for scale in (1.0, 1e-12, 1e-13, 1e6):
        assert sign_flip_pvalues(d * scale) == sign_flip_pvalues(d)
    assert sign_flip_pvalues(np.full(10, 1e-13))[0] == 2.0 / 1024.0
    assert sign_flip_pvalues(np.zeros(3))[0] == 1.0


def test_e6_insert_can_skip_the_frontier_pool() -> None:
    cfg = CPPNConfig(render_size=16)
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    rng = random.Random(0)
    arch = MultiNicheBranchingArchive(margin_threshold=0.0, max_frontier_size=4)
    g1 = create_initial_genome(cfg, tracker, rng)
    g2 = create_initial_genome(cfg, tracker, rng)
    out1 = arch.insert(g1, "eye", eot_margin=-1.0, u_eot=0.0, bald_score=0.3, generation=0, include_in_frontier=False)
    assert not out1["frontier_added"] and not arch.frontier_pool
    out2 = arch.insert(g2, "eye", eot_margin=-1.0, u_eot=0.0, bald_score=0.3, generation=0)
    assert out2["frontier_added"] and len(arch.frontier_pool) == 1

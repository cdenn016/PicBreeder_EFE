"""Regression tests for the Paper 2 audit fixes (docs/audit-verification_2026-12-15.md)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from llm_efe_picbreeder.diagnostics.stage2_controls import interference_at_adaptation, pareto_lower_frontier
from llm_efe_picbreeder.substrates.track3_shared_bridge import shared_concept_router as scr
from llm_efe_picbreeder.teacher.concept_curator import concept_consistent_margin


def test_l2_origin_survives_a_zero_interference_point() -> None:
    fr = pareto_lower_frontier([(0.8, 0.0)], include_origin=True)
    assert fr == [(0.0, 0.0), (0.8, 0.0)]
    assert interference_at_adaptation([(0.8, 0.0)], 0.4, include_origin=True) == 0.0


def test_l5_margin_uses_one_concept_across_views() -> None:
    # Two views, three concepts: each view's best concept differs.
    s_pos = torch.tensor([[[0.9, 0.1, 0.0], [0.1, 0.9, 0.0]]])  # (B=1, V=2, M=3)
    max_neg = torch.tensor([[0.2, 0.2]])
    margin_flip = s_pos.max(dim=-1).values - max_neg  # what score_calibrated returns
    best = s_pos.mean(dim=1).argmax(dim=-1)  # concept 0 (tie broken by argmax)
    m = concept_consistent_margin(margin_flip, s_pos, best)
    expected = s_pos[0, :, int(best)] - max_neg[0]
    assert torch.allclose(m[0], expected)
    assert float(m.min()) < float(margin_flip.min())


def test_u1_views_of_an_exact_predictor_agree() -> None:
    ds = scr.make_synthetic_bridge_dataset(seed=0)
    s0, s1 = ds.split_indices[0], ds.split_indices[1]

    def views(p_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = []
        for s in (s0, s1):
            p = p_all[s] - p_all[s].mean(dim=0, keepdim=True)
            proj = ds.func_proj[s] / float(len(s))
            z = torch.zeros(ds.func_proj.shape[1])
            for k in range(p_all.shape[1]):
                z = z + torch.roll(p[:, k] @ proj, shifts=(k * 3) % z.numel())
            out.append(F.normalize(z, dim=0))
        return out[0], out[1]

    z0, z1 = views(ds.y_train)
    assert float(z0 @ z1) > 0.7


def test_u2_functional_modularity_uses_all_rows_by_default() -> None:
    ds = scr.make_synthetic_bridge_dataset(seed=0)
    twin = scr.SharedDenseMLPTwin([ds.x_train.shape[1], 6, ds.y_train.shape[1]], seed=0)
    n = int(ds.x_train.shape[0])
    full = scr.compute_functional_jacobian_modularity(twin, ds.x_train)
    assert all(math.isfinite(v) for v in full)
    assert full == scr.compute_functional_jacobian_modularity(twin, ds.x_train, max_samples=n)
    subset = scr.compute_functional_jacobian_modularity(twin, ds.x_train, max_samples=8)
    assert n > 8 and max(abs(a - b) for a, b in zip(full, subset)) > 1e-6


def test_l8_null_split_is_disjoint_seeded_and_used_by_the_auditor() -> None:
    from llm_efe_picbreeder.diagnostics.compositional_ufr import (
        CrossFamilyTransferAuditor,
        split_null_reference_texts,
    )

    texts = [f"null text {i}" for i in range(40)]
    fit, held = split_null_reference_texts(texts)
    assert set(fit).isdisjoint(held) and len(fit) + len(held) == 40 and len(held) == 20
    assert split_null_reference_texts(texts) == (fit, held)
    same_fit, same_held = split_null_reference_texts(texts, heldout_fraction=0.0)
    assert same_fit == same_held == texts

    def enc(batch):  # deterministic fake residuals keyed by text
        rows = []
        for t in batch:
            g = torch.Generator().manual_seed(abs(hash(t)) % (2**31))
            rows.append(torch.randn(16, generator=g))
        return torch.stack(rows)

    aud = CrossFamilyTransferAuditor("fake", encode_residuals_fn=enc)
    concepts = {"a": [f"concept a {i}" for i in range(6)], "b": [f"concept b {i}" for i in range(6)]}
    aud.fit_probes(concepts, texts)
    assert aud.null_split["num_fit"] == 20 and aud.null_split["num_heldout"] == 20
    assert torch.allclose(aud._null_z, aud._encode_texts(held))
    rep = aud.audit_elites([("a", "concept a 0"), ("b", "concept b 1")])
    assert rep.num_elites == 2


def test_p3_12_pooled_arm_is_evolved_and_evaluated() -> None:
    from llm_efe_picbreeder.grafting import p3_suite_a_protocol as p

    assert p.NO_EOT_POOLED_ARM in p.EVOLVED_ARMS and p.NO_EOT_POOLED_ARM in p.ALL_EVAL_ARMS
    assert p.NO_EOT_POOLED_ARM not in p.TRAIN_EVO0_ONLY_ARMS
    assert p.NO_EOT_POOLED_ARM in p.SHORT_LABELS and p.NO_EOT_POOLED_ARM in p.ARM_COLORS

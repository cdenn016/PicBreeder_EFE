"""Stage 2 Paper 1 controls: exact-kernel observer, rank fidelity, jitter-matched k-NN, held-out views,
held-out critic, matched-injection flat arm, selector-ablated UFR, budget-matched exaptation, seeds.

All tests use tiny dimensions, the pixel encoder or stubs, and no model downloads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.config import (
    CPPNConfig,
    DiagnosticsConfig,
    EncoderConfig,
    EvolutionConfig,
    ExperimentConfig,
    ObserverConfig,
    SelectionConfig,
    load_config,
)
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker, create_initial_genome
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.encoder.base import (
    EncodedBatch,
    _jitter_offsets,
    encode_views_at_offsets,
    heldout_jitter_offsets,
)
from efe_picbreeder.engine.runner import EvolutionRunner, build_observer
from efe_picbreeder.observer import (
    ExactGpObserver,
    JitterMatchedKnnObserver,
    KnnNoveltyObserver,
    RffBlrObserver,
)
from efe_picbreeder.observer.exact_gp import multiscale_rbf_kernel

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = REPO_ROOT / "scripts" / name
    mod_name = f"_stage2_test_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _unit(n: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, d, generator=g, dtype=torch.float64), dim=-1)


# ---------------------------------------------------------------------------
# Control 2: exact-kernel GP observer
# ---------------------------------------------------------------------------


def _dense_gp_epi(z_tr, r_tr, z_q, ls, lam):
    """Closed-form GP posterior variance with prior k/lambda and noise diag(r)."""
    k_nn = multiscale_rbf_kernel(z_tr, z_tr, ls) / lam
    a = k_nn + torch.diag(r_tr)
    k_qn = multiscale_rbf_kernel(z_q, z_tr, ls) / lam
    k_qq = torch.diagonal(multiscale_rbf_kernel(z_q, z_q, ls)) / lam
    return k_qq - torch.einsum("qn,nm,qm->q", k_qn, torch.linalg.inv(a), k_qn)


def test_exact_gp_matches_dense_closed_form_gp_with_heteroscedastic_noise() -> None:
    ls, lam, s0, aj = (0.5, 1.2), 1.7, 0.05, 2.0
    obs = ExactGpObserver(embed_dim=3, lengthscales=ls, prior_precision=lam, sigma0_sq=s0, alpha_jit=aj)
    z1, z2, zq = _unit(4, 3, 1), _unit(3, 3, 2), _unit(6, 3, 3)
    jv1 = torch.tensor([0.0, 0.1, 0.02, 0.3], dtype=torch.float64)
    jv2 = torch.tensor([0.05, 0.0, 0.2], dtype=torch.float64)
    obs.update(EncodedBatch(embeddings=z1, jitter_var=jv1), None, generation=0)
    obs.update(EncodedBatch(embeddings=z2, jitter_var=jv2), None, generation=1)

    z_tr = torch.cat([z1, z2])
    r_tr = s0 + aj * torch.cat([jv1, jv2])
    expected = _dense_gp_epi(z_tr, r_tr, zq, ls, lam)
    got = obs.epistemic_variance(zq)
    assert torch.allclose(got, expected, atol=1e-10, rtol=0)

    jq = torch.full((6,), 0.04, dtype=torch.float64)
    sc = obs.score(EncodedBatch(embeddings=zq, jitter_var=jq))
    alea = s0 + aj * jq
    assert torch.allclose(sc.score, 0.5 * torch.log1p(expected / alea), atol=1e-10)
    assert torch.allclose(sc.aleatoric, alea)

    # Incremental Cholesky equals a single batch update
    one = ExactGpObserver(embed_dim=3, lengthscales=ls, prior_precision=lam, sigma0_sq=s0, alpha_jit=aj)
    one.update(EncodedBatch(embeddings=z_tr, jitter_var=torch.cat([jv1, jv2])), None, generation=0)
    assert torch.allclose(one.epistemic_variance(zq), got, atol=1e-10)

    # Round trip
    clone = ExactGpObserver(embed_dim=3)
    clone.load_state_dict(obs.state_dict())
    assert torch.allclose(clone.epistemic_variance(zq), got, atol=0.0)


def test_exact_gp_prior_variance_and_nonfinite_candidates() -> None:
    obs = ExactGpObserver(embed_dim=2, prior_precision=2.0)
    z = torch.tensor([[1.0, 0.0], [float("nan"), 0.0]], dtype=torch.float64)
    sc = obs.score(EncodedBatch(embeddings=z, jitter_var=None))
    assert sc.epistemic[0].item() == pytest.approx(0.5)
    assert sc.score[1].item() == float("-inf")
    obs.update(EncodedBatch(embeddings=z, jitter_var=None), None, generation=0)
    assert obs.num_observations == 1  # non-finite winner is not assimilated


def test_rff_blr_approaches_exact_gp_when_features_dominate() -> None:
    ls = (0.6, 1.2)
    z_tr, z_q = _unit(10, 3, 4), _unit(8, 3, 5)
    batch = EncodedBatch(embeddings=z_tr, jitter_var=None)
    rff = RffBlrObserver(embed_dim=3, num_features=2048, lengthscales=ls, sigma0_sq=0.05, alpha_jit=0.0, seed=0)
    ex = ExactGpObserver(embed_dim=3, lengthscales=ls, sigma0_sq=0.05, alpha_jit=0.0)
    rff.update(batch, None, generation=0)
    ex.update(batch, None, generation=0)
    e_rff = rff.score(EncodedBatch(embeddings=z_q, jitter_var=None)).epistemic
    e_ex = ex.epistemic_variance(z_q)
    assert float((e_rff - e_ex).abs().max()) < 0.1


# ---------------------------------------------------------------------------
# Control 2: rank fidelity probe in the runner
# ---------------------------------------------------------------------------


def test_jitter_share_and_spearman_helpers() -> None:
    from efe_picbreeder.diagnostics.rank_fidelity import jitter_variance_share, spearman_finite

    assert math.isnan(jitter_variance_share(np.full(4, 0.2), np.array([0.05, 0.1, 0.2, 0.3])))  # Var(s) = 0
    # Score entirely driven by the aleatoric term: s = J + const -> share 1
    alea = np.array([0.05, 0.2, 0.1, 0.4])
    s_j = -0.5 * np.log(alea) + 3.0
    assert jitter_variance_share(s_j, alea) == pytest.approx(1.0)
    assert spearman_finite([1, 2, 3, 4], [10, 20, 30, 45]) == pytest.approx(1.0)
    assert math.isnan(spearman_finite([1, 2], [1, 2]))


def test_constant_aleatoric_gives_zero_jitter_share() -> None:
    from efe_picbreeder.diagnostics.rank_fidelity import jitter_variance_share

    # J constant => Cov(s, J) = 0
    alea = np.full(5, 0.05)
    s = np.array([0.3, 0.1, 0.5, 0.2, 0.4])
    share = jitter_variance_share(s, alea)
    assert share == pytest.approx(0.0, abs=1e-12)


def _tiny_cfg(kind: str = "rff_blr", gens: int = 4, seed: int = 3) -> ExperimentConfig:
    return ExperimentConfig(
        evolution=EvolutionConfig(pop_size=8, generations=gens, seed=seed, device="cpu"),
        cppn=CPPNConfig(render_size=16, init_hidden_nodes=2),
        selection=SelectionConfig(num_parents=2),
        encoder=EncoderConfig(backend="pixel", pixel_downsample_size=8, alpha_jit=2.0, jitter_views=2,
                              jitter_max_shift_px=1.0, cpu_bf16=False, use_amp_bf16=False),
        observer=ObserverConfig(kind=kind, rff_dim=64, rff_lengthscales=[0.6, 1.2], knn_k=3),
        diagnostics=DiagnosticsConfig(grid_interval=0, checkpoint_interval=0),
    )


def test_runner_rank_fidelity_probe_logs_and_leaves_trajectory_unchanged(tmp_path: Path) -> None:
    enc = PixelEncoder(target_size=8, normalize=True)
    base = EvolutionRunner(_tiny_cfg(), encoder=enc, run_dir=tmp_path / "base")
    base.run(verbose=False)
    probed = EvolutionRunner(_tiny_cfg(), encoder=enc, run_dir=tmp_path / "probe", rank_fidelity_interval=2)
    assert probed.rank_fidelity_probe is not None
    assert probed.rank_fidelity_probe.rff is probed.observer  # reuses the run's RFF observer
    probed.run(verbose=False)

    m_base = base.logger.load_metrics()
    m_probe = probed.logger.load_metrics()
    assert [r["bald_mean"] for r in m_base] == [r["bald_mean"] for r in m_probe]
    logged = [r["gen"] for r in m_probe if "rankfid_spearman_bald" in r]
    assert logged == [0, 2, 3]
    assert all(-1.0 <= r["rankfid_spearman_bald"] <= 1.0 for r in m_probe if "rankfid_spearman_bald" in r
               and math.isfinite(r["rankfid_spearman_bald"]))
    assert probed.rank_fidelity_probe.exact.num_observations == probed.observer.num_observations


def test_build_observer_new_kinds_and_new_configs_load() -> None:
    cfg = _tiny_cfg(kind="exact_gp")
    assert isinstance(build_observer(cfg, embed_dim=12, device=torch.device("cpu")), ExactGpObserver)
    cfg = _tiny_cfg(kind="knn_novelty_jitter")
    obs = build_observer(cfg, embed_dim=12, device=torch.device("cpu"))
    assert isinstance(obs, JitterMatchedKnnObserver)
    assert obs.alpha_jit == pytest.approx(2.0) and obs.sigma0_sq == pytest.approx(0.05)
    assert load_config(REPO_ROOT / "configs" / "exact_gp_dinov2.yaml").observer.kind == "exact_gp"
    knn_j = load_config(REPO_ROOT / "configs" / "baseline_b_asal_knn_jitter.yaml")
    knn = load_config(REPO_ROOT / "configs" / "baseline_b_asal_knn.yaml")
    rff = load_config(REPO_ROOT / "configs" / "default_rff_dinov2.yaml")
    assert knn_j.observer.kind == "knn_novelty_jitter"
    assert (knn_j.encoder.alpha_jit, knn_j.encoder.jitter_views, knn_j.encoder.jitter_max_shift_px) == (
        rff.encoder.alpha_jit, rff.encoder.jitter_views, rff.encoder.jitter_max_shift_px)
    assert knn_j.observer.sigma0_sq == rff.observer.sigma0_sq
    assert knn.observer.kind == "knn_novelty"  # existing baseline unchanged
    uni = load_config(REPO_ROOT / "configs" / "uniform_random_dinov2.yaml")
    assert uni.selection.mode == "uniform" and uni.observer.kind == "random"


# ---------------------------------------------------------------------------
# Control 3: jitter-matched k-NN
# ---------------------------------------------------------------------------


def test_jitter_matched_knn_divides_novelty_by_efe_aleatoric_term() -> None:
    z = _unit(6, 4, 7).float()
    jv = torch.tensor([0.0, 0.5, 0.1, float("nan"), 0.2, 0.0])
    batch = EncodedBatch(embeddings=z, jitter_var=jv)
    plain = KnnNoveltyObserver(k=2)
    matched = JitterMatchedKnnObserver(k=2, sigma0_sq=0.05, alpha_jit=2.0)
    for o in (plain, matched):
        o.update(EncodedBatch(embeddings=_unit(5, 4, 8).float(), jitter_var=None), None, generation=0)
    n = plain.score(batch).score.double()
    s = matched.score(batch)
    alea = 0.05 + 2.0 * torch.nan_to_num(jv.double(), nan=1.0)
    assert torch.allclose(s.score.double(), n / alea, atol=1e-6)
    assert torch.allclose(s.aleatoric.double(), alea, atol=1e-7)
    # Without jitter views the ranking equals plain k-NN
    nb = EncodedBatch(embeddings=z, jitter_var=None)
    assert torch.equal(torch.argsort(matched.score(nb).score), torch.argsort(plain.score(nb).score))


def test_run_ablations_stage2_regimes_are_opt_in() -> None:
    mod = _load_script("run_ablations.py")
    default_names = [r[0] for r in mod.REGIMES]
    extra = [r[0] for r in mod.EXTRA_REGIMES]
    assert "baseline_b_asal_knn_jitter" in extra and "full_exact_gp" in extra
    assert not set(extra) & set(default_names)
    assert len(default_names) == 5
    comps = {c[0]: (c[1], c[2]) for c in mod.PAIRED_COMPARISONS}
    assert comps["full_rff_blr_vs_baseline_b_jitter"] == ("full_rff_blr", "baseline_b_asal_knn_jitter")
    for _, cfg_rel, _ in mod.EXTRA_REGIMES:
        load_config(REPO_ROOT / cfg_rel)


# ---------------------------------------------------------------------------
# Control 5: held-out EoT views
# ---------------------------------------------------------------------------


def test_heldout_offsets_are_deterministic_and_disjoint_from_admission() -> None:
    a = heldout_jitter_offsets(4, 1.0, 7771)
    b = heldout_jitter_offsets(4, 1.0, 7771)
    c = heldout_jitter_offsets(4, 1.0, 7772)
    assert a == b and a != c and len(a) == 4
    canonical = _jitter_offsets(9, 1.0)
    for dx, dy in a:
        assert abs(dx) <= 1.0 and abs(dy) <= 1.0
        assert all(math.hypot(dx - ex, dy - ey) >= 0.1 for ex, ey in canonical)
    admission = _jitter_offsets(2, 1.0)
    assert (0.0, 0.0) in admission and not set(a) & set(admission)


def test_encode_views_at_offsets_shapes_and_dispersion() -> None:
    enc = PixelEncoder(target_size=8, normalize=True)
    imgs = torch.rand(3, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    offs = heldout_jitter_offsets(3, 1.0, 1)
    out = encode_views_at_offsets(enc, imgs, offs)
    assert out.view_embeddings.shape == (3, 3, enc.dim)
    assert torch.equal(out.embeddings, out.view_embeddings[:, 0])
    flat = torch.full((2, 3, 16, 16), 0.5)
    assert torch.allclose(encode_views_at_offsets(enc, flat, offs).jitter_var, torch.zeros(2), atol=1e-10)


def test_phase10_heldout_metrics_are_registered_and_eval_runs_on_stubs() -> None:
    mod = _load_script("run_phase10_ablation.py")
    for k in ("heldout_view_pos_elite_frac", "heldout_view_false_positive_rate", "insample_2v_survival_frac"):
        assert k in mod.METRIC_HIGHER_IS_BETTER
    assert "in-sample" in mod.METRIC_SCOPE_NOTES["uniform_eot_positive_elite_frac"]
    clip_stub = PixelEncoder(target_size=8, normalize=True)
    enc = SimpleNamespace(clip=clip_stub)
    obj = F.normalize(torch.randn(64, clip_stub.dim, generator=torch.Generator().manual_seed(1)), dim=-1)
    abs_ = F.normalize(torch.randn(10, clip_stub.dim, generator=torch.Generator().manual_seed(2)), dim=-1)
    cfg = CPPNConfig(render_size=16)
    rng = random.Random(0)
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    genomes = [create_initial_genome(cfg, tracker, rng) for _ in range(3)]
    out = mod._heldout_view_clip_eot_eval(genomes, CPPNRenderer(cfg, device="cpu"), enc, obj, abs_, heldout_jitter_offsets(2, 1.0, 5))
    assert len(out["eot_margin"]) == 3 and all(math.isfinite(v) for v in out["eot_margin"])
    assert all(lbl in mod.CONCRETE_CONCEPT_LABELS_64 for lbl in out["best_concept_labels"])


# ---------------------------------------------------------------------------
# Control 4: held-out critic and matched-injection flat arm
# ---------------------------------------------------------------------------


class _HashText:
    """Deterministic stub text encoder: one fixed random unit vector per prompt."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: list[str] = []

    def __call__(self, prompts):
        rows = []
        for p in prompts:
            self.calls.append(p)
            g = torch.Generator().manual_seed(abs(hash(p)) % (2**31))
            rows.append(F.normalize(torch.randn(self.dim, generator=g), dim=-1))
        return torch.stack(rows)


def test_heldout_critic_margin_matches_manual_and_uses_disjoint_prompts() -> None:
    from efe_picbreeder.diagnostics.heldout_critic import (
        HELDOUT_NEGATIVE_PROMPTS,
        HELDOUT_POSITIVE_TEMPLATES,
        HeldOutDetailCritic,
    )
    from efe_picbreeder.engine.exaptation import ANTI_SILHOUETTE_NEGATIVE_PROMPTS, DETAIL_POSITIVE_TEMPLATES

    assert not set(HELDOUT_POSITIVE_TEMPLATES) & set(DETAIL_POSITIVE_TEMPLATES)
    assert not set(HELDOUT_NEGATIVE_PROMPTS) & set(ANTI_SILHOUETTE_NEGATIVE_PROMPTS)
    enc = PixelEncoder(target_size=8, normalize=True)
    text = _HashText(enc.dim)
    offs = heldout_jitter_offsets(2, 1.0, 3)
    critic = HeldOutDetailCritic(enc, text, model_name="stub", view_offsets=offs)
    imgs = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(4))
    out = critic.score_images(imgs, ["eye", "apple"])
    z = F.normalize(encode_views_at_offsets(enc, imgs, offs).view_embeddings.float(), dim=-1)
    neg = F.normalize(text(list(HELDOUT_NEGATIVE_PROMPTS)), dim=-1)
    pos = F.normalize(text([t.format(concept="apple") for t in HELDOUT_POSITIVE_TEMPLATES]), dim=-1)
    m = (z[1] @ pos.T).mean(-1) - (z[1] @ neg.T).amax(-1)
    assert out["heldout_margin"][1].item() == pytest.approx(m.mean().item(), abs=1e-5)
    assert out["heldout_margin_min"][1].item() == pytest.approx(m.min().item(), abs=1e-5)


def test_evaluate_archive_heldout_on_stub_archive() -> None:
    from efe_picbreeder.diagnostics.heldout_critic import HeldOutDetailCritic, evaluate_archive_heldout
    from efe_picbreeder.engine.branching_archive import NicheEntry

    cfg = CPPNConfig(render_size=16)
    rng = random.Random(1)
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    niches = {
        c: [NicheEntry(genome=create_initial_genome(cfg, tracker, rng), concept_label=c, eot_margin=0.1,
                       u_eot=0.1, bald_score=0.0, generation=0)]
        for c in ("eye", "apple", "frog")
    }
    archive = SimpleNamespace(niches=niches)
    enc = PixelEncoder(target_size=8, normalize=True)
    critic = HeldOutDetailCritic(enc, _HashText(enc.dim), model_name="stub", view_offsets=heldout_jitter_offsets(2, 1.0, 9))
    res = evaluate_archive_heldout(
        archive, CPPNRenderer(cfg, device="cpu"), critic, treatment_ranking={"top8_by_detail": [{"concept_label": "frog"}]},
        render_size=16,
    )
    assert res["num_niches"] == 3
    frog = next(d for d in res["per_niche"] if d["concept_label"] == "frog")
    assert res["top8_by_detail_mean_heldout_margin"] == pytest.approx(frog["heldout_margin"])
    assert res["archive_max_heldout_margin"] >= res["archive_mean_heldout_margin"]


def test_matched_injection_flat_runner_injects_on_schedule_without_evals(tmp_path: Path) -> None:
    import test_cascading_exaptation as tce

    from efe_picbreeder.engine.cascading_exaptation import CascadingConfig
    from efe_picbreeder.engine.matched_injection import MatchedInjectionFlatRunner

    exp_cfg = tce._make_fast_exp_config(generations=6, pop_size=10, seed=42)
    casc_cfg = CascadingConfig(
        burst_threshold=10.0,  # irrelevant: the schedule decides
        max_bursts=2,
        min_burst_gen=0,
        burst_cooldown=0,
        burst_inject_exact=True,
        burst_inject_children=2,
        burst_inject_crossovers=1,
        burst_preseed_trivial=False,
    )
    runner = MatchedInjectionFlatRunner(
        cfg=exp_cfg,
        output_dir=tmp_path / "inj",
        cascading_cfg=casc_cfg,
        encoder=tce.MockDualBackboneEncoder(dino_dim=24, clip_dim=16, seed=31),
        observer=tce._make_mock_observer(dino_dim=24, clip_dim=16, seed=31),
        critic_factory=tce._make_mock_critic_factory(clip_dim=16),
        injection_schedule=[1, 3],
    )
    summary = runner.run(verbose=False, render_showcase=False)
    assert summary["eval_budget"]["burst_evals"] == 0
    assert summary["eval_budget"]["total_evals"] == 6 * 10
    gens = [e["outer_gen"] for e in summary["burst_events"]]
    assert set(gens) <= {1, 3} and len(gens) >= 1
    assert all(e["injected_pop_count"] == 4 for e in summary["burst_events"])
    assert all(e["u_detail_eot_gain"] == 0.0 for e in summary["burst_events"])


def test_cascading_fingerprint_unchanged_without_stage2_flags_and_aggregation() -> None:
    mod = _load_script("run_cascading_exaptation.py")
    base = dict(outer_gens=250, pop_size=48, num_parents=12, max_bursts=6, burst_gens=40, burst_pop=24,
                burst_parents=6, burst_threshold=0.022, min_burst_gen=20, burst_cooldown=20,
                archive_rank_by="u_detail_eot", archive_dedup_cos=0.995)
    legacy = mod._compute_seed_fingerprint(argparse.Namespace(**base), 42)
    off = mod._compute_seed_fingerprint(
        argparse.Namespace(**base, flat_matched_injection=False, heldout_critic_model=None,
                           heldout_critic_views=4, heldout_critic_view_seed=8819), 42)
    on = mod._compute_seed_fingerprint(
        argparse.Namespace(**base, flat_matched_injection=True, heldout_critic_model=None,
                           heldout_critic_views=4, heldout_critic_view_seed=8819), 42)
    assert legacy == off != on

    rng = np.random.default_rng(0)
    seeds = [1, 2, 3, 4, 5]

    def _ue() -> dict:
        return {k: float(rng.normal()) for k in mod.STAGE2_HEAD_KEYS}

    def _ho() -> dict:
        return {k: float(rng.normal()) for k in mod.HELDOUT_HEAD_KEYS}

    summaries = {
        s: {
            "uniform_eval": {"cascading_efe": _ue(), "flat_branching": _ue()},
            "stage2_controls": {
                "flat_matched_injection": {"head": _ue()},
                "heldout_critic": {"cascading_efe": _ho(), "flat_branching": _ho(), "flat_matched_injection": _ho()},
            },
        }
        for s in seeds
    }
    agg = mod.aggregate_stage2_controls(seeds, summaries)
    comps = agg["comparisons"]
    assert "cascading_efe_vs_flat_matched_injection__archive_metrics" in comps
    assert "cascading_efe_vs_flat_branching__heldout_critic" in comps
    entry = comps["cascading_efe_vs_flat_matched_injection__archive_metrics"]["top8_by_detail_mean_u_detail_eot"]
    assert entry["n"] == 5 and "p_holm" in entry and entry["ci_method"] == "paired_t"


# ---------------------------------------------------------------------------
# Control 1: selector-ablated UFR
# ---------------------------------------------------------------------------


def _random_genomes(n: int, seed: int, hidden: int) -> list:
    cfg = CPPNConfig(render_size=16, init_hidden_nodes=hidden)
    rng = random.Random(seed)
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    return [create_initial_genome(cfg, tracker, rng) for _ in range(n)]


def test_match_genomes_by_size_targets_common_size_and_dedups() -> None:
    from efe_picbreeder.diagnostics.selector_ufr import match_genomes_by_size

    small = _random_genomes(3, 1, hidden=1)
    big = _random_genomes(3, 2, hidden=4)
    mid = _random_genomes(3, 3, hidden=2)
    clone = mid[0].clone(new_genome_id=999)
    pools = {
        "a": [(g, 1.0) for g in small + mid],
        "b": [(g, 0.5) for g in big + [mid[0], clone]],
    }
    sel, rep = match_genomes_by_size(pools, 2, target_hidden=2)
    assert [len(g.hidden_ids()) for g in sel["a"]] == [2, 2]
    assert len(sel["b"]) == 2 and len(sel["b"][0].hidden_ids()) == 2
    assert rep["arms"]["b"]["eligible_distinct"] == 4  # clone removed
    assert rep["arms"]["b"]["max_abs_deviation_from_target"] == 2.0


def test_twin_spread_and_seed_level_aggregation() -> None:
    from efe_picbreeder.diagnostics.selector_ufr import UFR_METRICS, aggregate_selector_ufr, twin_spread_summary

    t = twin_spread_summary(5.0, [3.0, 4.0, 5.0])
    assert t["twin_mean"] == pytest.approx(4.0) and t["twin_sd"] == pytest.approx(1.0)
    assert t["diff"] == pytest.approx(1.0) and t["abs_diff_over_twin_sd"] == pytest.approx(1.0)

    rng = np.random.default_rng(3)
    seeds = [1, 2, 3, 4, 5]

    def _rec(seed: int, shift: float) -> dict:
        spread = {m: twin_spread_summary(shift + rng.normal(), list(rng.normal(size=3))) for m in UFR_METRICS}
        # Twins at parity (R^2 >= 0.99, PSNR >= 38 dB) so no genome is excluded here.
        twins = [
            {"twin_index": k, "dense_twin_r2": 0.999, "dense_twin_psnr": 45.0,
             "sparse_twin_r2": 0.999, "sparse_twin_psnr": 45.0}
            for k in range(3)
        ]
        return {"seed": seed, "audit": {"twin_spread": spread, "twins": twins}}

    recs = {
        "efe_rff_blr": [_rec(s, 1.0) for s in seeds for _ in range(2)],
        "uniform_random": [_rec(s, 0.0) for s in seeds for _ in range(2)],
        "knn_novelty": [_rec(s, 0.0) for s in seeds for _ in range(2)],
    }
    agg = aggregate_selector_ufr(recs, seeds)
    ev = agg["per_arm"]["efe_rff_blr"]["num_novel_maps"]["evolved_vs_twin"]
    assert ev["n"] == 5  # seeds, not genomes, are the unit
    between = agg["reference_vs_arm"]["num_novel_maps"]
    assert set(between) == {"uniform_random", "knn_novelty"}
    assert "p_holm" in between["knn_novelty"]["evolved"]
    assert "p_holm" in between["knn_novelty"]["effect_vs_twin"]


def test_audit_genome_against_twins_tiny(tmp_path: Path) -> None:
    from efe_picbreeder.diagnostics.selector_ufr import audit_genome_against_twins, canonicalize_for_renderer

    torch.manual_seed(0)
    g = _random_genomes(1, 5, hidden=2)[0]
    renderer = CPPNRenderer(CPPNConfig(render_size=16), device="cpu")
    enc = PixelEncoder(target_size=8, normalize=True)
    out = audit_genome_against_twins(
        g, renderer, enc, num_twins=2, twin_seed_base=11, render_size=16, num_sweeps=2, sweep_steps=3,
        forget_steps=2, dense_twin_steps=3, dense_twin_max_restarts=1, sparse_twin_steps=3, sparse_twin_max_restarts=1,
        twin_dir=tmp_path / "twins",
    )
    assert len(out["twins"]) == 2
    assert out["twins"][0]["twin_seed"] != out["twins"][1]["twin_seed"]
    sp = out["twin_spread"]["dense_forget_held_out_mse"]
    assert sp["num_twins"] == 2 and math.isfinite(sp["twin_sd"])
    assert "sparse_forget_held_out_mse" in out["twin_spread"]
    # The sparse probe reports the drift outside the mask and both errors before the first step and after every step.
    for run in (out["evolved"], *out["twins"]):
        assert 0.0 <= run["sparse_forget_held_out_dinov2_drift"] <= 2.0
        inside, outside = run["sparse_forget_in_mask_mse_path"], run["sparse_forget_held_out_mse_path"]
        assert len(inside) == len(outside) == 3 and outside[0] == 0.0
        assert inside[0] == pytest.approx(run["sparse_forget_in_mask_mse_initial"]) and outside[-1] == run["sparse_forget_held_out_mse"]
    # The stored sparse twin draws the picture whose fit the audit states.
    target = renderer.render_batch([canonicalize_for_renderer(g)], render_size=16)
    for k, twin in enumerate(out["twins"]):
        assert (tmp_path / "twins" / f"dense_twin_{k}.pt").exists()
        stored = Genome.from_dict(json.loads((tmp_path / "twins" / f"sparse_twin_{k}.json").read_text(encoding="utf-8")))
        error = float(((renderer.render_batch([stored], render_size=16) - target) ** 2).mean())
        assert 1.0 - error / float(target.var(unbiased=False)) == pytest.approx(twin["sparse_twin_r2"], abs=1e-3)


def test_selector_ablated_script_end_to_end_tiny_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script("run_selector_ablated_ufr.py")
    argv = [
        "--arms", "efe_rff_blr", "uniform_random", "knn_novelty",
        "--seeds", "1", "--generations", "3", "--pop-size", "8", "--num-parents", "2", "--render-size", "16",
        "--rff-dim", "64", "--winner-window", "2", "--genomes-per-seed", "1", "--num-twins", "2",
        "--twin-steps", "2", "--twin-max-restarts", "1", "--sparse-twin-steps", "2", "--num-sweeps", "2",
        "--forget-steps", "2", "--output-dir", str(tmp_path / "out"), "--rank-fidelity-interval", "2",
    ]
    args = mod.build_parser().parse_args(argv)
    enc = PixelEncoder(target_size=8, normalize=True)
    encoders = {"dinov2": enc, "pixel": enc}
    summary = mod.run_selector_ablated_ufr(args, evolution_encoders=encoders, audit_encoder=enc)
    assert summary["arms"] == ["efe_rff_blr", "uniform_random", "knn_novelty"]
    assert (tmp_path / "out" / "summary.json.provenance.json").exists()
    for arm in summary["arms"]:
        assert len(summary["records"][arm]) == 1
        assert {p.name for p in (tmp_path / "out" / "audits" / f"{arm}_seed1_g0").iterdir()} == {"dense_twin_0.pt", "dense_twin_1.pt", "sparse_twin_0.json", "sparse_twin_1.json"}
    assert "efe_rff_blr" in summary["statistics"]["per_arm"]
    # Same NEAT/CPPN settings in every arm
    base = load_config(REPO_ROOT / "configs" / "default_rff_dinov2.yaml")
    for arm in mod.SELECTOR_ARMS:
        cfg = mod.build_arm_config(arm, base, seed=1, generations=3, pop_size=8, num_parents=2, render_size=16,
                                   update_steps=1, device="cpu")
        assert cfg.neat == base.neat and cfg.selection.beta == base.selection.beta
    assert mod.build_arm_config(mod.SELECTOR_ARM_BY_NAME["uniform_random"], base, seed=1, generations=3,
                                pop_size=8, num_parents=2, render_size=16, update_steps=1,
                                device="cpu").selection.mode == "uniform"

    def _boom(*a, **k):
        raise AssertionError("resume should not re-evolve or re-audit")

    monkeypatch.setattr(mod, "evolve_arm", _boom)
    monkeypatch.setattr(mod, "audit_genome_against_twins", _boom)
    args2 = mod.build_parser().parse_args(argv + ["--resume"])
    again = mod.run_selector_ablated_ufr(args2, evolution_encoders=encoders, audit_encoder=enc)
    assert json.dumps(again["statistics"], sort_keys=True, default=str) == json.dumps(
        summary["statistics"], sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# Control 6: budget-matched exaptation controls
# ---------------------------------------------------------------------------


def test_budget_matched_generations_cover_upstream_plus_burst() -> None:
    mod = _load_script("run_exaptation_bursts.py")
    up = mod.upstream_evals_for_stone(stone_generation=99, upstream_pop_size=48)
    assert up == 4800
    g = mod.budget_matched_control_generations(up, burst_generations=120, pop_size=32)
    assert g == 120 + 150
    g2 = mod.budget_matched_control_generations(4801, 120, 32)
    assert g2 * 32 >= 4801 + 120 * 32 and g2 * 32 - (4801 + 120 * 32) < 32
    with pytest.raises(ValueError):
        mod.upstream_evals_for_stone(-1, 48)


# ---------------------------------------------------------------------------
# Control 7: seed presets
# ---------------------------------------------------------------------------


def test_seed_presets_and_resolution() -> None:
    from efe_picbreeder.seeds import load_seed_presets, resolve_seeds

    p = load_seed_presets()
    assert p["dev5"] == [42, 137, 256, 512, 1024]
    assert len(p["fresh10"]) == 10 and not set(p["fresh10"]) & set(p["dev5"])
    assert len(p["dev5_plus_fresh5"]) == 10
    default = [42, 137, 256, 512, 1024]
    assert resolve_seeds(default, None, default) == default
    assert resolve_seeds(default, "fresh10", default) == p["fresh10"]
    assert resolve_seeds(None, None, default) == default
    with pytest.raises(ValueError):
        resolve_seeds([1, 2], "fresh10", default)
    with pytest.raises(ValueError):
        resolve_seeds(None, "nope", default)

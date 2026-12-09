"""Pytest suite for Phase 3 sanity invariants, encoder jitter, diagnostics, and runner."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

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
from efe_picbreeder.diagnostics import (
    effective_parent_count,
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
    revisit_rate,
)
from efe_picbreeder.encoder import DINOv2Encoder
from efe_picbreeder.engine import EvolutionRunner
from efe_picbreeder.observer import RffBlrObserver, RndEnsembleObserver

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_sanity_module():
    script_path = REPO_ROOT / "scripts" / "run_sanity_checks.py"
    spec = importlib.util.spec_from_file_location("run_sanity_checks", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def dinov2_encoder() -> DINOv2Encoder:
    return DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu")


@pytest.fixture(scope="module")
def sanity_mod():
    return _load_sanity_module()


def test_all_yaml_configs_load() -> None:
    cfg_dir = REPO_ROOT / "configs"
    yaml_files = sorted(cfg_dir.glob("*.yaml"))
    assert len(yaml_files) >= 12
    for yaml_path in yaml_files:
        cfg = load_config(yaml_path)
        assert isinstance(cfg, ExperimentConfig)
        assert cfg.evolution.pop_size > 0


def test_run_logger_truncate_from_gen(tmp_path: Path) -> None:
    from efe_picbreeder.diagnostics.logger import RunLogger

    logger = RunLogger(tmp_path / "run_trunc")
    for gen in range(6):
        logger.log_generation({"gen": gen, "bald_mean": float(gen) * 0.1})

    removed = logger.truncate_from_gen(4)
    assert removed == 2
    remaining = logger.load_metrics()
    assert [r["gen"] for r in remaining] == [0, 1, 2, 3]

    # Idempotent when nothing to remove
    assert logger.truncate_from_gen(4) == 0
    assert [r["gen"] for r in logger.load_metrics()] == [0, 1, 2, 3]


def test_diagnostics_metrics_invariants() -> None:
    # Identical embeddings -> zero cosine distance, effective rank ~ 1
    same = torch.ones((10, 16))
    same = same / same.norm(dim=-1, keepdim=True)
    assert mean_pairwise_cosine_distance(same) < 1e-6
    assert effective_rank(same) == pytest.approx(1.0, abs=1e-4)

    # Orthonormal basis -> cosine distance = 1.0, effective rank = d
    eye = torch.eye(16)
    assert mean_pairwise_cosine_distance(eye) == pytest.approx(1.0, abs=1e-5)
    assert effective_rank(eye) == pytest.approx(15.0, abs=0.5)
    assert koleo_entropy(eye) > koleo_entropy(same)

    # Revisit rate detects old exact matches (>20 gens ago) and ignores recent ones
    arch = torch.cat([eye[:4], eye[4:8]], dim=0)
    arch_gens = [0, 0, 0, 0, 25, 25, 25, 25]
    # Current matches gen 0 (gap 30 >= 20) -> revisit = 1.0
    assert revisit_rate(eye[:2], arch, arch_gens, current_gen=30, min_gen_gap=20, cos_threshold=0.95) == 1.0
    # Current matches gen 25 (gap 5 < 20) -> revisit = 0.0
    assert revisit_rate(eye[4:6], arch, arch_gens, current_gen=30, min_gen_gap=20, cos_threshold=0.95) == 0.0

    # Effective parent count for uniform distribution over 8 items is 8.0
    probs = torch.full((8,), 1.0 / 8.0)
    assert effective_parent_count(probs) == pytest.approx(8.0, abs=1e-4)


def test_evolution_runner_end_to_end_smoke(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        evolution=EvolutionConfig(pop_size=12, generations=3, seed=0, device="cpu"),
        cppn=CPPNConfig(render_size=32, color_mode="rgb", init_hidden_nodes=2),
        selection=SelectionConfig(mode="boltzmann", num_parents=4, beta=2.0),
        encoder=EncoderConfig(
            backend="pixel",
            pixel_downsample_size=16,
            alpha_jit=1.0,
            jitter_views=2,
            jitter_max_shift_px=1.0,
        ),
        observer=ObserverConfig(kind="rff_blr", rff_dim=128, preseed_trivial=True),
        diagnostics=DiagnosticsConfig(
            output_dir=str(tmp_path),
            exp_name="smoke_rff",
            grid_interval=2,
            checkpoint_interval=2,
        ),
    )
    runner = EvolutionRunner(cfg, run_dir=tmp_path / "smoke_run")
    res = runner.run(verbose=False)

    run_dir = Path(res["run_dir"])
    assert (run_dir / "config.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "lineage.json").exists()
    assert (run_dir / "grids" / "gen_0000.png").exists()
    assert (run_dir / "grids" / "gen_0002.png").exists()
    assert (run_dir / "plots" / "summary.png").exists()
    assert (run_dir / "plots" / "lineage.png").exists()
    assert (run_dir / "checkpoints" / "gen_0002.pt").exists()

    metrics = runner.logger.load_metrics()
    assert len(metrics) == 3
    assert metrics[-1]["archive_size"] == 12


@pytest.mark.slow
def test_dinov2_sanity_check_1_white_noise_trap(
    dinov2_encoder: DINOv2Encoder,
    sanity_mod,
) -> None:
    probe = sanity_mod.build_white_noise_trap_probe(render_size=112, seed=42, device="cpu")

    rff = RffBlrObserver(
        embed_dim=dinov2_encoder.dim,
        num_features=1024,
        lengthscales=(0.4, 0.8, 1.4),
        prior_precision=1.0,
        sigma0_sq=0.05,
        alpha_jit=2.0,
        seed=0,
        device="cpu",
    )
    res_rff = sanity_mod.run_white_noise_trap_check("rff_blr", rff, dinov2_encoder, probe)
    assert res_rff["passed"], f"RFF-BLR failed Check 1: {res_rff}"

    rnd = RndEnsembleObserver(
        embed_dim=dinov2_encoder.dim,
        hidden_dim=256,
        out_dim=64,
        ensemble_size=5,
        alpha_prior=1.0,
        beta_nll=0.5,
        lambda_anc=1e-3,
        sigma_min_sq=1e-2,
        sigma_max_sq=10.0,
        alpha_jit=2.0,
        lr=2e-3,
        update_steps=20,
        batch_size=32,
        use_replay=True,
        seed=0,
        device="cpu",
    )
    res_rnd = sanity_mod.run_white_noise_trap_check("rnd_ensemble", rnd, dinov2_encoder, probe)
    assert res_rnd["passed"], f"RND Ensemble failed Check 1: {res_rnd}"


@pytest.mark.slow
def test_dinov2_sanity_check_2_decay_repulsion(
    dinov2_encoder: DINOv2Encoder,
    sanity_mod,
) -> None:
    imgs_a = sanity_mod.generate_structured_cppn_images(count=16, render_size=112, seed=201, device="cpu")
    imgs_b = sanity_mod.generate_structured_cppn_images(count=16, render_size=112, seed=301, device="cpu")
    batch_a = dinov2_encoder.encode_with_jitter(imgs_a, num_views=2, max_shift_px=1.0)
    batch_b = dinov2_encoder.encode_with_jitter(imgs_b, num_views=2, max_shift_px=1.0)

    rff = RffBlrObserver(
        embed_dim=dinov2_encoder.dim,
        num_features=1024,
        lengthscales=(0.4, 0.8, 1.4),
        prior_precision=1.0,
        sigma0_sq=0.05,
        alpha_jit=2.0,
        seed=0,
        device="cpu",
    )
    res_rff = sanity_mod.run_decay_repulsion_check("rff_blr", rff, batch_a, batch_b)
    assert res_rff["passed"], f"RFF-BLR failed Check 2: {res_rff}"

    rnd = RndEnsembleObserver(
        embed_dim=dinov2_encoder.dim,
        hidden_dim=256,
        out_dim=64,
        ensemble_size=5,
        alpha_prior=1.0,
        beta_nll=0.5,
        lambda_anc=1e-3,
        sigma_min_sq=1e-2,
        sigma_max_sq=10.0,
        alpha_jit=2.0,
        lr=2e-3,
        update_steps=20,
        batch_size=32,
        use_replay=True,
        seed=0,
        device="cpu",
    )
    res_rnd = sanity_mod.run_decay_repulsion_check("rnd_ensemble", rnd, batch_a, batch_b)
    assert res_rnd["passed"], f"RND Ensemble failed Check 2: {res_rnd}"

"""Wave C: Paper 1 targeted post-audit re-verification (Before-Fix vs. After-Fix).

The stages ``posteval``, ``kumar`` and ``report`` no longer run: they read the results from before the corrections, and
the re-runs of December 2026 replaced those.

Stages (each writes under ``outputs/paper1/wave_c_p1_reverify/``):
  calib       VC-01 5-stimulus sanity check, VC-02 d=384 unit-sphere calibration
              and DINOv2 Check 1/2 sanity checks, and VE-01 protected_tail test.
  ablations   VC-01 / VC-02: 5-seed x 200-gen matched-budget Table-1 re-run of
              fixed Baseline A (pixel surprisal) and fixed Option B (RND + replay).
  posteval    Uniform DINOv2 Vendi score, effective rank, KoLeo, pairwise cosine
              diversity, and image sharpness across Pre-Fix, Post-Fix, and RFF-BLR.
  cascading   VE-01 / VE-02 / VE-05: 5-seed Table-6-protocol cascading vs. flat
              re-run on the fixed engine.
  kumar       VE-03 / VE-09 / VA-06: matched 150-gen (gen_0149.pt) 3-seed layerized
              Kumar alignment + sparse-DAG UFR vs. FER forgetting (ddof=1).
  report      Aggregate all blocks into summary.json, summary.csv, WAVE_C_P1_REPORT.md.

All statistics use sample SD (ddof=1) across seeds and exact paired sign-flip p-values.
All saved paths are repo-relative POSIX strings.
"""

from __future__ import annotations

import argparse
import os
import sys


def _early_threads(argv: list[str], default: int = 6) -> int:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


_NT = _early_threads(sys.argv[1:])
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = str(_NT)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import csv  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(_NT)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from efe_picbreeder.stats import sign_flip_pvalues  # noqa: E402

OUT_DIR = REPO_ROOT / "outputs" / "paper1" / "wave_c_p1_reverify"
SEEDS5 = [42, 137, 256, 512, 1024]
SEEDS3 = [42, 137, 256]


def _rel(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _python_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _mean_sd_ddof1(vals: list[float]) -> dict[str, float]:
    arr = np.array([float(v) for v in vals if math.isfinite(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    return {"mean": mean, "std": std, "n": n}


def _exact_sign_flip_p(a: list[float], b: list[float]) -> dict[str, Any]:
    av = np.array(a, dtype=np.float64)
    bv = np.array(b, dtype=np.float64)
    diffs = av - bv
    n = int(diffs.size)
    n_valid = int(np.isfinite(diffs).sum())
    if n == 0:
        return {
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "wins_gt": 0,
            "wins_lt": 0,
            "ties": 0,
            "p_two": 1.0,
            "n_valid": 0,
        }
    if n_valid < n:
        # C5: Non-finite paired diffs must return NaN p-value, never 0.0.
        return {
            "mean_diff": float("nan"),
            "std_diff": float("nan"),
            "wins_gt": int(np.sum(diffs[np.isfinite(diffs)] > 1e-15)),
            "wins_lt": int(np.sum(diffs[np.isfinite(diffs)] < -1e-15)),
            "ties": int(np.sum(np.abs(diffs[np.isfinite(diffs)]) <= 1e-15)),
            "p_two": float("nan"),
            "n_valid": n_valid,
        }
    t_obs = float(np.mean(diffs))
    if np.all(np.abs(diffs) <= 1e-15):
        p_two = 1.0
    else:
        p_two = sign_flip_pvalues(diffs)[0]
    return {
        "mean_diff": t_obs,
        "std_diff": float(np.std(diffs, ddof=1)) if n > 1 else 0.0,
        "wins_gt": int(np.sum(diffs > 1e-15)),
        "wins_lt": int(np.sum(diffs < -1e-15)),
        "ties": int(np.sum(np.abs(diffs) <= 1e-15)),
        "p_two": p_two,
        "n_valid": n_valid,
    }


@torch.no_grad()
def _vendi_score_cosine(embeddings: torch.Tensor) -> float:
    """Vendi score exp(-sum_i lambda_i log lambda_i) on normalized cosine Gram K/N."""
    z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-12)
    n = int(z.shape[0])
    if n < 2:
        return 1.0
    k_mat = (z @ z.T) / float(n)
    eigvals = torch.linalg.eigvalsh(k_mat).clamp_min(0.0)
    pos = eigvals[eigvals > 1e-12]
    if pos.numel() == 0:
        return 1.0
    p = pos / pos.sum()
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


@torch.no_grad()
def _image_sharpness_laplacian_var(images: torch.Tensor) -> float:
    """Mean Laplacian variance (standard focus/sharpness metric) over (B, 3, H, W) images in [0, 1]."""
    gray = (0.2989 * images[:, 0] + 0.5870 * images[:, 1] + 0.1140 * images[:, 2]).unsqueeze(1).float()
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=torch.float32,
        device=gray.device,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(gray, kernel, padding=0)
    per_img_var = lap.flatten(1).var(dim=1, unbiased=False)
    return float(per_img_var.mean().item())


# ---------------------------------------------------------------------------
# Stage: calib (VC-01 5-stimulus, VC-02 d=384 calibration + Check 1/2, VE-01 tail)
# ---------------------------------------------------------------------------


def stage_calib(args: argparse.Namespace) -> None:
    from efe_picbreeder.encoder.base import EncodedBatch
    from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
    from efe_picbreeder.encoder.pixel import PixelEncoder
    from efe_picbreeder.observer.baselines import PixelSurprisalObserver
    from efe_picbreeder.observer.rnd_ensemble import RndEnsembleObserver
    from run_sanity_checks import run_all_sanity_checks

    t0 = time.perf_counter()
    print("[wave-c calib] Running VC-01, VC-02, and VE-01 verification probes...", flush=True)

    # 1. VC-01: 5-stimulus sanity check
    h, w = 112, 112
    g_noise = torch.Generator().manual_seed(42)
    black = torch.zeros(1, 3, h, w)
    white = torch.ones(1, 3, h, w)
    gray50 = torch.full((1, 3, h, w), 0.5)
    iid_noise = torch.rand((1, 3, h, w), generator=g_noise)
    ramp_x = torch.linspace(0.0, 1.0, w).view(1, 1, 1, w).expand(1, 3, h, w).clone()
    stim_names = ["black", "white", "gray50", "iid_noise", "ramp"]
    stims = torch.cat([black, white, gray50, iid_noise, ramp_x], dim=0)

    enc_fixed = PixelEncoder(target_size=32, device="cpu", normalize=False)
    z_fixed = enc_fixed.encode(stims)
    white_eq_gray50_fixed = bool(torch.equal(z_fixed[1], z_fixed[2]))
    obs_online = PixelSurprisalObserver(embed_dim=enc_fixed.dim, bottleneck_dim=32, static=False, lr=1e-3, update_steps=5, seed=42)
    obs_static = PixelSurprisalObserver(embed_dim=enc_fixed.dim, bottleneck_dim=32, static=True, seed=42)
    sc_online_step0 = obs_online.score(EncodedBatch(embeddings=z_fixed)).score.tolist()
    sc_static = obs_static.score(EncodedBatch(embeddings=z_fixed)).score.tolist()

    # After 1 online update on the 5 stimuli
    obs_online.update(EncodedBatch(embeddings=z_fixed), generation=0)
    sc_online_step1 = obs_online.score(EncodedBatch(embeddings=z_fixed)).score.tolist()

    vc01 = {
        "pre_fix_audit_reference": {
            "white_eq_gray50": True,
            "scores": {
                "black": 0.0,
                "white": 0.000328014,
                "gray50": 0.000328014,
                "iid_noise": 0.000326600,
                "ramp": 0.000328845,
            },
            "noise_gt_white": False,
            "noise_gt_gray50": False,
        },
        "post_fix": {
            "normalize": enc_fixed.normalize,
            "white_eq_gray50": white_eq_gray50_fixed,
            "white_gray50_l2_diff": float((z_fixed[1] - z_fixed[2]).norm().item()),
            "scores_online_step0": dict(zip(stim_names, [float(x) for x in sc_online_step0])),
            "scores_online_step1": dict(zip(stim_names, [float(x) for x in sc_online_step1])),
            "scores_static_spatial": dict(zip(stim_names, [float(x) for x in sc_static])),
            "noise_gt_white_step0": bool(sc_online_step0[3] > sc_online_step0[1]),
            "noise_gt_gray50_step0": bool(sc_online_step0[3] > sc_online_step0[2]),
            "noise_gt_ramp_step0": bool(sc_online_step0[3] > sc_online_step0[4]),
            "non_collapse_pass": bool((not white_eq_gray50_fixed) and (sc_online_step0[3] > sc_online_step0[1]) and (sc_online_step0[3] > sc_online_step0[2])),
        },
    }
    print(f"  [VC-01] white==gray50: {white_eq_gray50_fixed} | step0 scores: {vc01['post_fix']['scores_online_step0']}", flush=True)

    # 2. VC-02: d=384 unit-sphere calibration check
    g_sph = torch.Generator().manual_seed(42)
    z_unit = F.normalize(torch.randn((64, 384), generator=g_sph), p=2, dim=-1)
    obs_rnd = RndEnsembleObserver(
        embed_dim=384,
        hidden_dim=256,
        out_dim=64,
        ensemble_size=5,
        alpha_prior=1.0,
        beta_nll=0.5,
        lambda_anc=1e-3,
        sigma_min_sq=0.01,
        sigma_max_sq=10.0,
        sigma0_sq=0.05,
        alpha_jit=2.0,
        lr=1e-3,
        update_steps=5,
        batch_size=32,
        use_replay=False,
        seed=42,
        device="cpu",
    )
    with torch.no_grad():
        y_target = obs_rnd.target_net(z_unit)
        y_target_per_dim_var = float(y_target.var(dim=0, unbiased=False).mean().item())

    # Score before update with typical jv=0.05 (matching audit probe) and jv=0.003 (typical evolved)
    jv_005 = torch.full((64,), 0.05)
    jv_0003 = torch.full((64,), 0.003)
    sc_pre_u = obs_rnd.score(EncodedBatch(embeddings=z_unit, jitter_var=jv_005))
    epi_0 = float(sc_pre_u.epistemic.mean().item())
    alea_0 = float(sc_pre_u.aleatoric.mean().item())

    # Run 5 update steps (1 update call with update_steps=5)
    obs_rnd.update(EncodedBatch(embeddings=z_unit), generation=0)

    # Inspect raw_log_var and bounded log_var after 5 update steps
    pinned_hard_zero_grad = 0
    near_floor_count = 0
    total_entries = 0
    with torch.no_grad():
        for m in obs_rnd.members:
            out = m.net(z_unit)
            _, raw_lv = out.split(m.out_dim, dim=-1)
            sig = torch.sigmoid(raw_lv)
            # With smooth sigmoid parameterization, zero-gradient hard-clamp floor is identically 0%
            # Check numerical saturation (sigmoid < 1e-6 or > 1 - 1e-6)
            pinned_hard_zero_grad += int(((sig <= 1e-6) | (sig >= 1.0 - 1e-6)).sum().item())
            near_floor_count += int((sig < 0.01).sum().item())
            total_entries += int(raw_lv.numel())

    sc_post_005 = obs_rnd.score(EncodedBatch(embeddings=z_unit, jitter_var=jv_005))
    sc_post_0003 = obs_rnd.score(EncodedBatch(embeddings=z_unit, jitter_var=jv_0003))
    epi_post_005 = float(sc_post_005.epistemic.mean().item())
    alea_post_005 = float(sc_post_005.aleatoric.mean().item())
    epi_post_0003 = float(sc_post_0003.epistemic.mean().item())
    alea_post_0003 = float(sc_post_0003.aleatoric.mean().item())

    # Also run Paper 1 Appendix A Check 1 & Check 2 on frozen DINOv2-S/14 for fixed RndEnsembleObserver
    print("  [VC-02] Running frozen DINOv2-S/14 Check 1 & Check 2 sanity checks on fixed RndEnsembleObserver...", flush=True)
    sanity_all = run_all_sanity_checks(device="cpu", render_size=112, seed=0, save_dir=None)
    chk1 = sanity_all["observers"]["rnd_ensemble"]["white_noise_trap"]
    chk2 = sanity_all["observers"]["rnd_ensemble"]["decay_repulsion"]
    chk1_m = chk1["metrics"]
    chk2_m = chk2["metrics"]

    vc02 = {
        "pre_fix_audit_reference": {
            "y_target_per_dim_var": 0.001292,
            "pinned_dead_raw_log_var_pct": 41.4,
            "epi_mean_jv005": 0.001059,
            "alea_mean_jv005": 0.150003,
            "alea_over_epi_ratio_jv005": 141.6,
            "paper1_table_sanity": {
                "struct_over_noise": 114.38,
                "struct_over_blank": 4.42,
                "alias_over_struct_alea": 23.09,
                "top8_struct": 8,
                "decay_pct": 95.4,
                "novel_b_over_a": 22.06,
                "retention_a20_over_a0_pct": 11.7,
            },
        },
        "post_fix": {
            "y_target_per_dim_var": y_target_per_dim_var,
            "pinned_dead_raw_log_var_pct": 100.0 * pinned_hard_zero_grad / max(1, total_entries),
            "near_floor_sigmoid_lt_001_pct": 100.0 * near_floor_count / max(1, total_entries),
            "step0_epi_mean_jv005": epi_0,
            "step0_alea_mean_jv005": alea_0,
            "step0_alea_over_epi_jv005": alea_0 / max(epi_0, 1e-12),
            "step5_epi_mean_jv005": epi_post_005,
            "step5_alea_mean_jv005": alea_post_005,
            "step5_alea_over_epi_jv005": alea_post_005 / max(epi_post_005, 1e-12),
            "step5_epi_mean_jv0003": epi_post_0003,
            "step5_alea_mean_jv0003": alea_post_0003,
            "step5_alea_over_epi_jv0003": alea_post_0003 / max(epi_post_0003, 1e-12),
            "dinov2_check1": {
                "struct_over_noise": float(chk1_m.get("ratio_struct_vs_noise", float("nan"))),
                "struct_over_blank": float(chk1_m.get("ratio_struct_vs_blank", float("nan"))),
                "alias_over_struct_alea": float(chk1_m.get("ratio_alea_alias_vs_struct", float("nan"))),
                "top8_struct": int(chk1_m.get("top8_structured_count", 0)),
                "passed": bool(chk1.get("passed", False)),
            },
            "dinov2_check2": {
                "decay_pct": float(chk2_m.get("decay_fraction_t0_to_t10", 0.0) * 100.0),
                "novel_b_over_a": float(chk2_m.get("repulsion_ratio_b10_over_a10", float("nan"))),
                "retention_a20_over_a0_pct": float(chk2_m.get("forgetting_ratio_a20_over_a0", 0.0) * 100.0),
                "passed": bool(chk2.get("passed", False)),
                "raw_metrics": chk2_m,
            },
        },
    }
    print(
        f"  [VC-02] y_var={y_target_per_dim_var:.4f} | pinned={vc02['post_fix']['pinned_dead_raw_log_var_pct']:.2f}% | "
        f"step0 alea/epi={vc02['post_fix']['step0_alea_over_epi_jv005']:.2f}x | "
        f"step5 alea/epi(jv=0.05)={vc02['post_fix']['step5_alea_over_epi_jv005']:.2f}x",
        flush=True,
    )

    # 3. VE-01: deterministic branch_offspring_survival verification
    from efe_picbreeder.config import CPPNConfig, ExperimentConfig
    from efe_picbreeder.cppn.genome import create_initial_genome
    from efe_picbreeder.cppn.neat import InnovationTracker
    from efe_picbreeder.engine.cascading_exaptation import (
        CascadeLineageTracker,
        CascadingConfig,
        CascadingExaptationRunner,
    )

    # Lightweight mock runner instance to invoke _inject_burst_elite_into_population directly
    mock = object.__new__(CascadingExaptationRunner)
    mock.cfg = ExperimentConfig()
    mock.cfg.evolution.pop_size = 48
    mock.cfg.neat.elitism = 2
    mock.casc_cfg = CascadingConfig()
    mock.tracker = InnovationTracker()
    mock.rng = __import__("random").Random(42)
    mock.lineage = CascadeLineageTracker()

    cppn_cfg = CPPNConfig()
    pop = [create_initial_genome(cppn_cfg, mock.tracker, mock.rng) for _ in range(48)]
    branch_tail_ids = {g.genome_id for g in pop[-8:]}
    elite_head_ids = {g.genome_id for g in pop[:2]}
    rebased = create_initial_genome(cppn_cfg, mock.tracker, mock.rng)
    mock.lineage.register_burst_elite(
        elite_genome=rebased, source_genome_id=pop[0].genome_id, target_concept="eye", burst_id=1, generation=20
    )
    scores_list = [float(i) for i in range(48)]
    winner_idx = list(range(12))

    # Fixed call: protected_tail=8
    pop_fixed = mock._inject_burst_elite_into_population(
        next_pop=list(pop), rebased_elite=rebased, current_population=pop,
        winner_idx=winner_idx, scores_list=scores_list, protected_tail=8,
    )
    fixed_branch_survived = sum(1 for g in pop_fixed if g.genome_id in branch_tail_ids)
    fixed_elite_survived = sum(1 for g in pop_fixed if g.genome_id in elite_head_ids)

    # Pre-fix behavior (protected_tail=0)
    pop_legacy = mock._inject_burst_elite_into_population(
        next_pop=list(pop), rebased_elite=rebased, current_population=pop,
        winner_idx=winner_idx, scores_list=scores_list, protected_tail=0,
    )
    legacy_branch_survived = sum(1 for g in pop_legacy if g.genome_id in branch_tail_ids)

    ve01_probe = {
        "pop_size": 48,
        "elitism": 2,
        "branch_offspring_count": 8,
        "burst_inject_count": 8,
        "pre_fix_branch_offspring_survival_rate": legacy_branch_survived / 8.0,
        "post_fix_branch_offspring_survival_rate": fixed_branch_survived / 8.0,
        "post_fix_elitism_survival_rate": fixed_elite_survived / 2.0,
    }
    print(
        f"  [VE-01] branch_offspring survival: pre-fix={legacy_branch_survived}/8 ({legacy_branch_survived/8:.0%}) -> "
        f"post-fix={fixed_branch_survived}/8 ({fixed_branch_survived/8:.0%})",
        flush=True,
    )

    out_path = OUT_DIR / "calib.json"
    out_path.write_text(
        json.dumps({"vc01": vc01, "vc02": vc02, "ve01_probe": ve01_probe, "wall_s": time.perf_counter() - t0}, indent=2),
        encoding="utf-8",
    )
    print(f"[wave-c calib] Saved {_rel(out_path)} in {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage: ablations (VC-01 Baseline A + VC-02 Option B, 5 seeds x 200 gens)
# ---------------------------------------------------------------------------


def stage_ablations(args: argparse.Namespace) -> None:
    out = OUT_DIR / "ablations"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_ablations.py"),
        "--seeds", *[str(s) for s in SEEDS5],
        "--pop-size", "48",
        "--num-parents", "12",
        "--generations", "200",
        "--render-size", "112",
        "--update-steps", "10",
        "--output-dir", _rel(out),
        "--num-threads", str(_NT),
        "--regimes", "baseline_a_pixel_surprisal", "full_ensemble_replay",
        "--resume",
    ]
    print("[wave-c ablations] launching 5-seed x 200-gen Table-1 re-run (Baseline A + Option B)", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=_python_env(), check=True)
    (out / "stage_wall.json").write_text(
        json.dumps({"wall_s": time.perf_counter() - t0, "num_threads": _NT}, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Stage: posteval (Uniform Vendi, KoLeo, Diversity, Sharpness on final pops)
# ---------------------------------------------------------------------------


def stage_posteval(args: argparse.Namespace) -> None:
    from efe_picbreeder.config import CPPNConfig
    from efe_picbreeder.cppn import CPPNRenderer
    from efe_picbreeder.diagnostics import effective_rank, koleo_entropy, mean_pairwise_cosine_distance
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.encoder import DINOv2Encoder

    t0 = time.perf_counter()
    print("[wave-c posteval] Computing uniform Vendi / eRank / KoLeo / diversity / sharpness...", flush=True)
    dino = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)
    renderer = CPPNRenderer(CPPNConfig(render_size=112, color_mode="rgb"), device=torch.device("cpu"))

    sources = {
        "baseline_a_prefix": REPO_ROOT / "outputs" / "paper1" / "ablations_5seed" / "runs" / "baseline_a_pixel_surprisal_seed{seed}",
        "baseline_a_postfix": OUT_DIR / "ablations" / "runs" / "baseline_a_pixel_surprisal_seed{seed}",
        "option_b_prefix": REPO_ROOT / "outputs" / "paper1" / "ablations_5seed" / "runs" / "full_ensemble_replay_seed{seed}",
        "option_b_postfix": OUT_DIR / "ablations" / "runs" / "full_ensemble_replay_seed{seed}",
        "rff_blr_ref": REPO_ROOT / "outputs" / "paper1" / "ablations_5seed" / "runs" / "full_rff_blr_seed{seed}",
    }

    per_arm: dict[str, dict[str, Any]] = {}
    for arm, tmpl in sources.items():
        rows = []
        for s in SEEDS5:
            ckpt_p = Path(str(tmpl).format(seed=s)) / "checkpoints" / "gen_0199.pt"
            ckpt = safe_load_checkpoint(ckpt_p, map_location="cpu")
            pop = ckpt["population"]
            imgs = renderer.render_batch(pop)
            z = F.normalize(dino.encode(imgs).float().cpu(), p=2, dim=-1, eps=1e-12)
            rows.append({
                "seed": s,
                "dinov2_vendi": _vendi_score_cosine(z),
                "dinov2_erank": float(effective_rank(z)),
                "dinov2_koleo": float(koleo_entropy(z)),
                "dinov2_cos_dist": float(mean_pairwise_cosine_distance(z)),
                "sharpness_lap_var": _image_sharpness_laplacian_var(imgs),
            })
        agg = {
            k: _mean_sd_ddof1([r[k] for r in rows])
            for k in ("dinov2_vendi", "dinov2_erank", "dinov2_koleo", "dinov2_cos_dist", "sharpness_lap_var")
        }
        per_arm[arm] = {"per_seed": rows, "agg": agg}
        print(
            f"  [{arm:18s}] Vendi={agg['dinov2_vendi']['mean']:.2f}+/-{agg['dinov2_vendi']['std']:.2f} | "
            f"eRank={agg['dinov2_erank']['mean']:.2f}+/-{agg['dinov2_erank']['std']:.2f} | "
            f"KoLeo={agg['dinov2_koleo']['mean']:.3f}+/-{agg['dinov2_koleo']['std']:.3f} | "
            f"Sharp={agg['sharpness_lap_var']['mean']:.5f}",
            flush=True,
        )

    paired = {}
    for name, a_k, b_k in (
        ("baseline_a_post_vs_pre", "baseline_a_postfix", "baseline_a_prefix"),
        ("baseline_a_post_vs_rff", "baseline_a_postfix", "rff_blr_ref"),
        ("option_b_post_vs_pre", "option_b_postfix", "option_b_prefix"),
        ("option_b_post_vs_rff", "option_b_postfix", "rff_blr_ref"),
    ):
        paired[name] = {
            k: _exact_sign_flip_p(
                [r[k] for r in per_arm[a_k]["per_seed"]],
                [r[k] for r in per_arm[b_k]["per_seed"]],
            )
            for k in ("dinov2_vendi", "dinov2_erank", "dinov2_koleo", "dinov2_cos_dist", "sharpness_lap_var")
        }

    out_path = OUT_DIR / "posteval.json"
    out_path.write_text(
        json.dumps({"arms": per_arm, "paired": paired, "wall_s": time.perf_counter() - t0}, indent=2),
        encoding="utf-8",
    )
    print(f"[wave-c posteval] Saved {_rel(out_path)} in {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage: cascading (VE-01 / VE-02 / VE-05)
# ---------------------------------------------------------------------------


def stage_cascading(args: argparse.Namespace) -> None:
    out = OUT_DIR / "cascading"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_cascading_exaptation.py"),
        "--output-dir", _rel(out),
        "--seeds", *[str(s) for s in SEEDS5],
        "--outer-gens", "250",
        "--pop-size", "48",
        "--num-parents", "12",
        "--max-bursts", "6",
        "--burst-gens", "40",
        "--burst-pop", "24",
        "--burst-parents", "6",
        "--burst-threshold", "0.022",
        "--min-burst-gen", "20",
        "--burst-cooldown", "20",
        "--archive-rank-by", "u_detail_eot",
        "--archive-dedup-cos", "0.995",
        "--num-threads", str(_NT),
        "--resume",
    ]
    print("[wave-c cascading] launching Table-6 protocol run (fixed engine)", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=_python_env(), check=True)
    (out / "stage_wall.json").write_text(
        json.dumps({"wall_s": time.perf_counter() - t0, "num_threads": _NT}, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Stage: kumar (VE-03 / VE-09 / VA-06: matched gen_0149.pt 3-seed UFR & Kumar)
# ---------------------------------------------------------------------------


def stage_kumar(args: argparse.Namespace) -> None:
    from efe_picbreeder.config import CPPNConfig
    from efe_picbreeder.cppn.renderer import CPPNRenderer
    from efe_picbreeder.diagnostics.layerize import (
        LayerizedCPPN,
        ReLUCPPN,
        extract_layer_maps_and_pca,
        run_layer_column_sweeps,
        run_layerized_masked_forgetting,
        sample_layer_column_specs,
        train_layerized_sgd_twin,
        train_relu_sgd_twin,
    )
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.diagnostics.ufr_tests import run_masked_finetuning_forgetting
    from efe_picbreeder.diagnostics.weight_space import compute_psnr
    from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
    from run_kumar_alignment import (
        EARLY_STOP_MSE,
        EARLY_STOP_PSNR,
        EDIT_TYPE,
        FORGET_LR,
        FORGET_STEPS,
        HERO_CHECKPOINTS,
        MASK_TYPE,
        MAX_RESTARTS,
        NUM_COLUMN_SWEEPS,
        POLISH_STEPS,
        RENDER_SIZE,
        SWEEP_DELTA_MAX,
        SWEEP_STEPS,
        TARGET_PSNR,
        TRAIN_LR,
        TRAIN_STEPS,
        load_hero_checkpoint,
    )
    from run_ufr_forgetting import fit_high_psnr_sgd_twin

    t0 = time.perf_counter()
    k_dir = OUT_DIR / "kumar"
    m_dir = k_dir / "models"
    m_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    print("[wave-c kumar] Evaluating matched 150-gen (gen_0149.pt) across Seeds {42, 137, 256}...", flush=True)
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls", cpu_bf16=True)
    sweep_deltas = torch.linspace(-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, steps=SWEEP_STEPS)

    existing_models_dir = REPO_ROOT / "outputs" / "paper1" / "kumar_alignment" / "models"
    per_seed: dict[str, Any] = {}

    for sd in SEEDS3:
        genome, renderer, meta = load_hero_checkpoint(sd, device)
        oracle = LayerizedCPPN(genome, renderer)
        max_diff = float(oracle.verify_equivalence(genome, render_size=RENDER_SIZE, atol=1e-5, strict=True))
        meta["layer_widths"] = list(oracle.layer_widths)
        meta["num_dense_layers"] = oracle.num_layers
        meta["num_dense_parameters"] = oracle.num_parameters()
        meta["layerization_max_abs_diff"] = max_diff
        print(
            f"  [Seed {sd}] gen={meta['generation']} id={meta['genome_id']} "
            f"N={meta['num_nodes']} E={meta['num_enabled_conns']} D={meta['max_depth']} "
            f"widths={oracle.layer_widths} params={oracle.num_parameters()}",
            flush=True,
        )

        with torch.no_grad():
            target_img = renderer.render_batch([genome], render_size=RENDER_SIZE)

        # Load or train Layerized SGD Twin and ReLU MLP
        def _get_dense(kind: str) -> tuple[Any, dict[str, Any]]:
            local_p = m_dir / f"seed_{sd}_{kind}.pt"
            cached_p = existing_models_dir / f"seed_{sd}_{kind}.pt"
            for p in (local_p, cached_p):
                if p.exists():
                    payload = torch.load(p, map_location="cpu", weights_only=False)
                    if list(payload.get("layer_widths", [])) == list(oracle.layer_widths):
                        mdl = oracle.clone_model() if kind == "layerized_sgd" else ReLUCPPN(oracle.layer_widths, renderer)
                        incomp = mdl.load_state_dict(payload["state_dict"], strict=False)
                        if incomp.unexpected_keys or any(not k.startswith("_is_non_output_") for k in incomp.missing_keys):
                            raise RuntimeError(f"Unexpected state_dict mismatch for {p}: {incomp}")
                        with torch.no_grad():
                            psnr_v = float(compute_psnr(mdl(RENDER_SIZE), target_img))
                        if psnr_v >= 30.0:
                            info = dict(payload["info"])
                            info["psnr"] = psnr_v
                            info["source"] = _rel(p)
                            print(f"    [{kind}] reused {_rel(p)} (PSNR={psnr_v:.2f} dB)", flush=True)
                            return mdl, info
            t_tr = time.perf_counter()
            if kind == "layerized_sgd":
                mdl, info = train_layerized_sgd_twin(
                    genome=genome, renderer=renderer, steps=TRAIN_STEPS, lr=TRAIN_LR,
                    render_size=RENDER_SIZE, seed=sd, target_psnr=TARGET_PSNR,
                    early_stop_psnr=EARLY_STOP_PSNR, early_stop_mse=EARLY_STOP_MSE,
                    max_restarts=MAX_RESTARTS, polish_steps=POLISH_STEPS,
                )
            else:
                mdl, info = train_relu_sgd_twin(
                    genome=genome, renderer=renderer, layer_widths=oracle.layer_widths,
                    steps=TRAIN_STEPS, lr=TRAIN_LR, render_size=RENDER_SIZE, seed=sd,
                    target_psnr=TARGET_PSNR, early_stop_psnr=EARLY_STOP_PSNR,
                    early_stop_mse=EARLY_STOP_MSE, max_restarts=MAX_RESTARTS,
                    polish_steps=POLISH_STEPS,
                )
            info["train_wall_s"] = float(time.perf_counter() - t_tr)
            info["source"] = _rel(local_p)
            torch.save(
                {
                    "seed": sd, "kind": kind, "layer_widths": list(mdl.layer_widths),
                    "state_dict": {k: v.detach().cpu() for k, v in mdl.state_dict().items()},
                    "info": info,
                },
                local_p,
            )
            print(f"    [{kind}] trained fresh -> PSNR={info['psnr']:.2f} dB ({info['train_wall_s']:.1f}s)", flush=True)
            return mdl, info

        sgd_model, sgd_info = _get_dense("layerized_sgd")
        relu_model, relu_info = _get_dense("relu_mlp")

        paired_specs = sample_layer_column_specs(oracle.layer_widths, num_sweeps=NUM_COLUMN_SWEEPS, seed=1000 + sd)

        seed_entry: dict[str, Any] = {"meta": meta}
        for cond_key, mdl, t_info in (
            ("layerized_efe", oracle, {"psnr": None, "mse": 0.0, "max_abs_diff": max_diff}),
            ("layerized_sgd", sgd_model, sgd_info),
            ("relu_mlp", relu_model, relu_info),
        ):
            maps_rep = extract_layer_maps_and_pca(mdl, renderer, render_size=RENDER_SIZE, corr_threshold=0.98)
            col_rep = run_layer_column_sweeps(
                model=mdl, renderer=renderer, encoder=encoder, num_sweeps=NUM_COLUMN_SWEEPS,
                deltas=sweep_deltas, render_size=RENDER_SIZE, seed=1000 + sd, specs=paired_specs,
            )
            fg_rep = run_layerized_masked_forgetting(
                model=mdl, renderer=renderer, encoder=encoder, mask_type=MASK_TYPE,
                edit_type=EDIT_TYPE, steps=FORGET_STEPS, lr=FORGET_LR, render_size=RENDER_SIZE,
            )
            pc1_vals = [float(evr[0]) * 100.0 for evr in maps_rep.per_layer_explained_var_ratio if evr]
            pc1_mean_pct = float(np.nanmean(pc1_vals)) if pc1_vals else float("nan")
            maps_dict = maps_rep.to_dict()
            maps_dict["pca_pc1_mean_pct"] = pc1_mean_pct

            seed_entry[cond_key] = {
                "train_info": dict(t_info),
                "maps_pca": maps_dict,
                "column_sweeps": col_rep.to_dict(),
                "masked_forgetting": fg_rep.to_dict(),
            }
            print(
                f"    [{cond_key:13s}] struct_nov={maps_rep.num_structural_novel} "
                f"emp_nov={maps_rep.num_novel_maps}/{maps_rep.total_hidden_neurons} "
                f"PCA_sym={maps_rep.pca_active_hidden_sym_energy:.3f} PC1={pc1_mean_pct:.1f}% "
                f"fg_mse={fg_rep.held_out_mse:.5f}",
                flush=True,
            )

        # Sparse-DAG UFR vs FER forgetting on the exact same matched gen_0149.pt genome
        # Seeds 137 & 256 were already evaluated at gen_0149.pt in outputs/paper1/ufr_forgetting/summary.json;
        # Seed 42 is fitted & evaluated fresh at gen_0149.pt (replacing pre-fix gen_0199.pt).
        ufr_cached_p = REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting" / "summary.json"
        ufr_cached = json.loads(ufr_cached_p.read_text(encoding="utf-8")) if ufr_cached_p.exists() else {}
        cached_sd = ufr_cached.get("per_seed", {}).get(str(sd))
        if (
            cached_sd is not None
            and int(cached_sd.get("meta", {}).get("generation", -1)) == int(meta["generation"])
            and int(cached_sd.get("meta", {}).get("genome_id", -1)) == int(meta["genome_id"])
        ):
            seed_entry["sparse_dag"] = {
                "sgd_twin_psnr": float(cached_sd["sgd_twin_psnr"]),
                "efe_forgetting": dict(cached_sd["efe_hero"]["probe3_forgetting"]),
                "sgd_forgetting": dict(cached_sd["sgd_twin"]["probe3_forgetting"]),
                "source": _rel(ufr_cached_p),
            }
            print(
                f"    [sparse_dag   ] reused matched gen_0149.pt from ufr_forgetting | "
                f"twin_PSNR={cached_sd['sgd_twin_psnr']:.2f} dB | "
                f"EFE_fg_mse={cached_sd['efe_hero']['probe3_forgetting']['held_out_mse']:.5f} vs "
                f"SGD_fg_mse={cached_sd['sgd_twin']['probe3_forgetting']['held_out_mse']:.5f}",
                flush=True,
            )
        else:
            sgd_sparse, sgd_sparse_info = fit_high_psnr_sgd_twin(
                genome=genome, renderer=renderer, seed=sd, render_size=RENDER_SIZE, target_psnr=30.0
            )
            sp_efe_fg = run_masked_finetuning_forgetting(
                genome=genome, renderer=renderer, encoder=encoder,
                mask_type=MASK_TYPE, edit_type=EDIT_TYPE, steps=FORGET_STEPS, lr=FORGET_LR, render_size=RENDER_SIZE,
            )
            sp_sgd_fg = run_masked_finetuning_forgetting(
                genome=sgd_sparse, renderer=renderer, encoder=encoder,
                mask_type=MASK_TYPE, edit_type=EDIT_TYPE, steps=FORGET_STEPS, lr=FORGET_LR, render_size=RENDER_SIZE,
            )
            seed_entry["sparse_dag"] = {
                "sgd_twin_psnr": float(sgd_sparse_info["psnr"]),
                "efe_forgetting": sp_efe_fg.to_dict(),
                "sgd_forgetting": sp_sgd_fg.to_dict(),
                "source": "fresh_gen_0149",
            }
            print(
                f"    [sparse_dag   ] twin_PSNR={sgd_sparse_info['psnr']:.2f} dB | "
                f"EFE_fg_mse={sp_efe_fg.held_out_mse:.5f} vs SGD_fg_mse={sp_sgd_fg.held_out_mse:.5f}",
                flush=True,
            )
        per_seed[str(sd)] = seed_entry

    # Aggregate 3-seed ddof=1 statistics
    def _agg(ck: str) -> dict[str, Any]:
        out = {
            "num_structural_novel": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["num_structural_novel"] for s in SEEDS3]),
            "total_hidden_neurons": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["total_hidden_neurons"] for s in SEEDS3]),
            "num_novel_maps": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["num_novel_maps"] for s in SEEDS3]),
            "novel_map_fraction": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["novel_map_fraction"] for s in SEEDS3]),
            "raw_active_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["raw_active_hidden_sym_energy"] for s in SEEDS3]),
            "pca_active_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["pca_active_hidden_sym_energy"] for s in SEEDS3]),
            "output_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["output_sym_energy"] for s in SEEDS3]),
            "pca_pc1_mean_pct": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["pca_pc1_mean_pct"] for s in SEEDS3]),
            "col_num_active_sweeps": _mean_sd_ddof1([per_seed[str(s)][ck]["column_sweeps"]["num_active_sweeps"] for s in SEEDS3]),
            "col_path_straightness": _mean_sd_ddof1([per_seed[str(s)][ck]["column_sweeps"]["mean_path_straightness"] for s in SEEDS3]),
            "col_mid_sweep_jitter": _mean_sd_ddof1([per_seed[str(s)][ck]["column_sweeps"]["mean_mid_sweep_jitter"] for s in SEEDS3]),
            "col_min_identity_retention": _mean_sd_ddof1([per_seed[str(s)][ck]["column_sweeps"]["mean_min_identity_retention"] for s in SEEDS3]),
            "col_sym_preservation": _mean_sd_ddof1([per_seed[str(s)][ck]["column_sweeps"]["mean_sym_preservation"] for s in SEEDS3]),
            "col_sweep_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["column_sweeps"]["mean_sweep_sym_energy"] for s in SEEDS3]),
            "forget_held_out_mse": _mean_sd_ddof1([per_seed[str(s)][ck]["masked_forgetting"]["held_out_mse"] for s in SEEDS3]),
            "forget_dinov2_cosine_drift": _mean_sd_ddof1([per_seed[str(s)][ck]["masked_forgetting"]["dinov2_cosine_drift"] for s in SEEDS3]),
            "forget_in_mask_mse_final": _mean_sd_ddof1([per_seed[str(s)][ck]["masked_forgetting"]["in_mask_mse_final"] for s in SEEDS3]),
        }
        if ck != "layerized_efe":
            out["psnr"] = _mean_sd_ddof1([per_seed[str(s)][ck]["train_info"]["psnr"] for s in SEEDS3])
        return out

    agg_dense = {ck: _agg(ck) for ck in ("layerized_efe", "layerized_sgd", "relu_mlp")}
    agg_sparse = {
        "sgd_twin_psnr": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["sgd_twin_psnr"] for s in SEEDS3]),
        "efe_held_out_mse": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["efe_forgetting"]["held_out_mse"] for s in SEEDS3]),
        "sgd_held_out_mse": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["sgd_forgetting"]["held_out_mse"] for s in SEEDS3]),
        "efe_dinov2_drift": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["efe_forgetting"]["dinov2_cosine_drift"] for s in SEEDS3]),
        "sgd_dinov2_drift": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["sgd_forgetting"]["dinov2_cosine_drift"] for s in SEEDS3]),
        "efe_in_mask_mse_final": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["efe_forgetting"]["in_mask_mse_final"] for s in SEEDS3]),
        "sgd_in_mask_mse_final": _mean_sd_ddof1([per_seed[str(s)]["sparse_dag"]["sgd_forgetting"]["in_mask_mse_final"] for s in SEEDS3]),
        "ufr_over_fer_mse_ratio": float(
            np.mean([per_seed[str(s)]["sparse_dag"]["efe_forgetting"]["held_out_mse"] for s in SEEDS3])
            / max(np.mean([per_seed[str(s)]["sparse_dag"]["sgd_forgetting"]["held_out_mse"] for s in SEEDS3]), 1e-12)
        ),
    }
    agg_dense["ufr_over_fer_dense_mse_ratio"] = float(
        agg_dense["layerized_efe"]["forget_held_out_mse"]["mean"]
        / max(agg_dense["layerized_sgd"]["forget_held_out_mse"]["mean"], 1e-12)
    )

    out_path = k_dir / "summary.json"
    out_path.write_text(
        json.dumps(
            {
                "matched_generation": 149,
                "seeds": SEEDS3,
                "ddof": 1,
                "aggregate_dense": agg_dense,
                "aggregate_sparse": agg_sparse,
                "per_seed": per_seed,
                "wall_s": time.perf_counter() - t0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[wave-c kumar] Saved {_rel(out_path)} in {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage: report (Unified summary.json, summary.csv, WAVE_C_P1_REPORT.md)
# ---------------------------------------------------------------------------


def _fmt_pm(mean: float, sd: float, dec: int = 2) -> str:
    if not (math.isfinite(mean) and math.isfinite(sd)):
        return "nan"
    return f"{mean:.{dec}f} +/- {sd:.{dec}f}"


def stage_report(args: argparse.Namespace) -> None:
    print("[wave-c report] Aggregating Before-Fix vs. After-Fix report...", flush=True)
    calib = json.loads((OUT_DIR / "calib.json").read_text(encoding="utf-8"))
    posteval = json.loads((OUT_DIR / "posteval.json").read_text(encoding="utf-8"))
    abl_pre = json.loads((REPO_ROOT / "outputs" / "paper1" / "ablations_5seed" / "summary.json").read_text(encoding="utf-8"))
    abl_post = json.loads((OUT_DIR / "ablations" / "summary.json").read_text(encoding="utf-8"))
    casc_pre = json.loads((REPO_ROOT / "outputs" / "paper1" / "phase12_cascading_5seed" / "summary.json").read_text(encoding="utf-8"))
    casc_post = json.loads((OUT_DIR / "cascading" / "summary.json").read_text(encoding="utf-8"))
    kumar_pre = json.loads((REPO_ROOT / "outputs" / "paper1" / "kumar_alignment" / "summary.json").read_text(encoding="utf-8"))
    ufr_pre = json.loads((REPO_ROOT / "outputs" / "paper1" / "ufr_forgetting" / "summary.json").read_text(encoding="utf-8"))
    kumar_post = json.loads((OUT_DIR / "kumar" / "summary.json").read_text(encoding="utf-8"))

    # Helper to compute paired p-value between two ablation summary dicts on a metric key
    def _abl_pair(d_a: dict, reg_a: str, d_b: dict, reg_b: str, k: str) -> dict[str, Any]:
        va = [float(d_a["aggregated"][reg_a][f"{k}_per_seed"][str(s)]) for s in SEEDS5]
        vb = [float(d_b["aggregated"][reg_b][f"{k}_per_seed"][str(s)]) for s in SEEDS5]
        return _exact_sign_flip_p(va, vb)

    csv_rows: list[dict[str, Any]] = []

    def _add_row(block: str, metric: str, pre_m: float, pre_s: float, post_m: float, post_s: float, ref_m: float | None = None, ref_s: float | None = None, p_val: float | None = None, note: str = "") -> None:
        delta = post_m - pre_m if (math.isfinite(post_m) and math.isfinite(pre_m)) else float("nan")
        csv_rows.append({
            "block": block,
            "metric": metric,
            "pre_fix_mean": pre_m,
            "pre_fix_sd_ddof1": pre_s,
            "post_fix_mean": post_m,
            "post_fix_sd_ddof1": post_s,
            "delta_post_minus_pre": delta,
            "ref_mean": ref_m if ref_m is not None else "",
            "ref_sd_ddof1": ref_s if ref_s is not None else "",
            "paired_p_two_sided": p_val if p_val is not None else "",
            "note": note,
        })

    # Block 1 & 2 table rows
    abl_metrics = [
        ("dinov2_effective_rank", "Final DINOv2 eRank", 2),
        ("uniform_archive_dinov2_effective_rank", "Archive DINOv2 eRank", 2),
        ("uniform_archive_dinov2_koleo_entropy", "Archive DINOv2 KoLeo", 3),
        ("dinov2_pairwise_cos_dist", "Final DINOv2 Diversity (CosDist)", 4),
        ("clip_effective_rank", "Final CLIP eRank", 2),
        ("final_mean_hidden_nodes", "Final Hidden Nodes", 2),
        ("final_mean_conns", "Final Enabled Conns", 2),
        ("mean_revisit_rate_lag10", "Native Revisit Rate (lag10)", 4),
        ("uniform_dinov2_mean_revisit_rate_lag10", "Uniform DINOv2 Revisit (lag10)", 4),
        ("final_mean_jitter_var", "Final 2-View Jitter Var", 5),
    ]
    for block_id, reg_key, posteval_pre_k, posteval_post_k in (
        ("VC-01_BaselineA", "baseline_a_pixel_surprisal", "baseline_a_prefix", "baseline_a_postfix"),
        ("VC-02_OptionB", "full_ensemble_replay", "option_b_prefix", "option_b_postfix"),
    ):
        for mk, label, _ in abl_metrics:
            pm = abl_pre["aggregated"][reg_key][f"{mk}_mean"]
            ps = abl_pre["aggregated"][reg_key][f"{mk}_std"]
            am = abl_post["aggregated"][reg_key][f"{mk}_mean"]
            as_ = abl_post["aggregated"][reg_key][f"{mk}_std"]
            rm = abl_pre["aggregated"]["full_rff_blr"][f"{mk}_mean"]
            rs = abl_pre["aggregated"]["full_rff_blr"][f"{mk}_std"]
            pv = _abl_pair(abl_post, reg_key, abl_pre, reg_key, mk)["p_two"]
            _add_row(block_id, label, pm, ps, am, as_, rm, rs, pv, "5-seed Table 1 matched budget")
        for pk, plabel in (("dinov2_vendi", "Final DINOv2 Vendi Score"), ("sharpness_lap_var", "Final Image Sharpness (LapVar)")):
            pm = posteval["arms"][posteval_pre_k]["agg"][pk]["mean"]
            ps = posteval["arms"][posteval_pre_k]["agg"][pk]["std"]
            am = posteval["arms"][posteval_post_k]["agg"][pk]["mean"]
            as_ = posteval["arms"][posteval_post_k]["agg"][pk]["std"]
            rm = posteval["arms"]["rff_blr_ref"]["agg"][pk]["mean"]
            rs = posteval["arms"]["rff_blr_ref"]["agg"][pk]["std"]
            pair_key = "baseline_a_post_vs_pre" if block_id.startswith("VC-01") else "option_b_post_vs_pre"
            pv = posteval["paired"][pair_key][pk]["p_two"]
            _add_row(block_id, plabel, pm, ps, am, as_, rm, rs, pv, "Uniform posteval on gen_0199.pt")

    # Block 3: Cascading Exaptation
    casc_metrics_paired = [
        ("num_niches_2v_positive", "Occupied 2v-Positive Niches", 2),
        ("num_niches_raw", "Total Raw Niches", 2),
        ("archive_max_u_detail_eot", "Archive Max u_detail_eot", 4),
        ("top8_by_detail_mean_u_detail_eot", "Top-8 Mean u_detail_eot", 4),
        ("top16_by_detail_mean_u_detail_eot", "Top-16 Mean u_detail_eot", 4),
        ("archive_mean_eot_margin", "Archive Mean Broad EoT Margin", 4),
        ("archive_max_eot_margin", "Archive Max Broad EoT Margin", 4),
    ]
    for mk, label, _ in casc_metrics_paired:
        pre_c = casc_pre["paired_stats"][mk]["cascading_efe"]
        post_c = casc_post["paired_stats"][mk]["cascading_efe"]
        post_f = casc_post["paired_stats"][mk]["flat_branching"]
        va = [float(casc_post["per_seed"][str(s)]["head_to_head"]["cascading_efe"][mk]) for s in SEEDS5]
        vb = [float(casc_pre["per_seed"][str(s)]["head_to_head"]["cascading_efe"][mk]) for s in SEEDS5]
        pv = _exact_sign_flip_p(va, vb)["p_two"]
        _add_row(
            "VE-01_02_05_Cascading", label,
            pre_c["mean"], pre_c["std_sample"],
            post_c["mean"], post_c["std_sample"],
            post_f["mean"], post_f["std_sample"],
            pv, f"Post Casc vs Flat p={casc_post['paired_stats'][mk]['sign_flip_p_value']:.4f}",
        )

    for mk, label in (
        ("outer_cross_concept_cascades", "Outer Cross-Concept Cascades (Niches)"),
        ("final_top_outer_cross_concept_cascades", "Final #1 Outer Cascades"),
        ("outer_cross_concept_event_total", "Outer Descendant Count (Event Total)"),
        ("burst_to_burst_chains", "Burst-to-Burst Cascade Chains"),
        ("in_burst_concept_shifts", "In-Burst Concept Shifts"),
    ):
        pre_s = casc_pre["cascade_only_stats"][mk]
        post_s = casc_post["cascade_only_stats"][mk]
        va = [float(casc_post["per_seed"][str(s)]["cascade_accounting"][mk]) for s in SEEDS5]
        vb = [float(casc_pre["per_seed"][str(s)]["cascade_accounting"][mk]) for s in SEEDS5]
        pv = _exact_sign_flip_p(va, vb)["p_two"]
        _add_row("VE-01_02_05_Cascading", label, pre_s["mean"], pre_s["std_sample"], post_s["mean"], post_s["std_sample"], None, None, pv, "Cascade-only metric")

    # Block 4: Kumar & UFR (recompute pre-fix with ddof=1 from raw per-seed so SD comparison is honest!)
    def _kpre_ddof1(ck: str, section: str, key: str) -> dict[str, float]:
        return _mean_sd_ddof1([kumar_pre["per_seed"][str(s)][ck][section][key] for s in SEEDS3])

    def _kpre_pc1_ddof1(ck: str) -> dict[str, float]:
        vals = []
        for s in SEEDS3:
            evrs = kumar_pre["per_seed"][str(s)][ck]["maps_pca"]["per_layer_explained_var_ratio"]
            pc1s = [float(e[0]) * 100.0 for e in evrs if e]
            vals.append(float(np.nanmean(pc1s)) if pc1s else float("nan"))
        return _mean_sd_ddof1(vals)

    for ck_label, ck in (("EFE", "layerized_efe"), ("SGD", "layerized_sgd"), ("ReLU", "relu_mlp")):
        for sec, mk, lbl in (
            ("maps_pca", "num_structural_novel", f"{ck_label} Structural Novel"),
            ("maps_pca", "num_novel_maps", f"{ck_label} Empirical Novel Maps"),
            ("maps_pca", "novel_map_fraction", f"{ck_label} Novel Map Fraction"),
            ("maps_pca", "raw_active_hidden_sym_energy", f"{ck_label} Raw Active Sym Energy"),
            ("maps_pca", "pca_active_hidden_sym_energy", f"{ck_label} PCA Active Sym Energy"),
            ("column_sweeps", "mean_path_straightness", f"{ck_label} Col-Sweep Straightness"),
            ("column_sweeps", "mean_mid_sweep_jitter", f"{ck_label} Col-Sweep Jitter"),
            ("masked_forgetting", "held_out_mse", f"{ck_label} Dense Forget Held-Out MSE"),
            ("masked_forgetting", "dinov2_cosine_drift", f"{ck_label} Dense Forget DINOv2 Drift"),
        ):
            pre_st = _kpre_ddof1(ck, sec, mk)
            post_key_map = {
                "mean_path_straightness": "col_path_straightness",
                "mean_mid_sweep_jitter": "col_mid_sweep_jitter",
                "held_out_mse": "forget_held_out_mse",
                "dinov2_cosine_drift": "forget_dinov2_cosine_drift",
            }
            post_st = kumar_post["aggregate_dense"][ck][post_key_map.get(mk, mk)]
            _add_row("VE-03_09_VA-06_Kumar", lbl, pre_st["mean"], pre_st["std"], post_st["mean"], post_st["std"], None, None, None, "Pre: S42=G199/S137,256=G149; Post: all G149 + is_output excl")
        pre_pc1 = _kpre_pc1_ddof1(ck)
        post_pc1 = kumar_post["aggregate_dense"][ck]["pca_pc1_mean_pct"]
        _add_row("VE-03_09_VA-06_Kumar", f"{ck_label} PCA PC1%", pre_pc1["mean"], pre_pc1["std"], post_pc1["mean"], post_pc1["std"], None, None, None, "Mean layer PC1 explained var %")

    # Sparse-DAG UFR vs FER forgetting (recompute pre-fix ddof=1 from raw per-seed)
    sp_pre_efe = _mean_sd_ddof1([ufr_pre["per_seed"][str(s)]["efe_hero"]["probe3_forgetting"]["held_out_mse"] for s in SEEDS3])
    sp_pre_sgd = _mean_sd_ddof1([ufr_pre["per_seed"][str(s)]["sgd_twin"]["probe3_forgetting"]["held_out_mse"] for s in SEEDS3])
    sp_post_efe = kumar_post["aggregate_sparse"]["efe_held_out_mse"]
    sp_post_sgd = kumar_post["aggregate_sparse"]["sgd_held_out_mse"]
    _add_row("VE-03_09_VA-06_UFR_Sparse", "Sparse-DAG EFE Forget Held-Out MSE", sp_pre_efe["mean"], sp_pre_efe["std"], sp_post_efe["mean"], sp_post_efe["std"], None, None, None, "Pre: S42=G199; Post: all G149")
    _add_row("VE-03_09_VA-06_UFR_Sparse", "Sparse-DAG SGD Forget Held-Out MSE", sp_pre_sgd["mean"], sp_pre_sgd["std"], sp_post_sgd["mean"], sp_post_sgd["std"], None, None, None, "Pre: S42=G199; Post: all G149")

    # Save CSV
    csv_path = OUT_DIR / "summary.csv"
    fieldnames = [
        "block", "metric", "pre_fix_mean", "pre_fix_sd_ddof1",
        "post_fix_mean", "post_fix_sd_ddof1", "delta_post_minus_pre",
        "ref_mean", "ref_sd_ddof1", "paired_p_two_sided", "note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Save unified JSON
    unified = {
        "experiment": "wave_c_paper1_post_audit_reverification",
        "ddof": 1,
        "seeds_5": SEEDS5,
        "seeds_3": SEEDS3,
        "calib": calib,
        "posteval": posteval,
        "ablations_post_fix_summary_path": _rel(OUT_DIR / "ablations" / "summary.json"),
        "cascading_post_fix_summary_path": _rel(OUT_DIR / "cascading" / "summary.json"),
        "kumar_post_fix_summary_path": _rel(OUT_DIR / "kumar" / "summary.json"),
        "cascading_burst_retention": {
            "pre_fix": casc_pre["burst_retention_aggregate"],
            "post_fix": casc_post["burst_retention_aggregate"],
        },
        "rows": csv_rows,
    }
    json_path = OUT_DIR / "summary.json"
    json_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")

    # Write WAVE_C_P1_REPORT.md (0 em-dashes, 0 \operatorname, 0 local paths)
    lines: list[str] = []
    lines.append("# Wave C: Paper 1 Targeted Post-Audit Re-Verification Report")
    lines.append("")
    lines.append("All multi-seed standard deviations use sample SD (`ddof=1`). All paired p-values are exact two-sided `2^n` sign-flip permutation p-values across matched seeds (`n=5` minimum `p=0.0625`).")
    lines.append("")

    # Block 1
    lines.append("## 1. VC-01: Fixed Baseline A (`PixelSurprisalObserver` + `PixelEncoder`)")
    lines.append("")
    lines.append("### 1.1 Five-Stimulus Sanity Check")
    lines.append("")
    lines.append("| Stimulus / Check | Pre-Fix (Audit) | Post-Fix (Online Step 0) | Post-Fix (Static Spatial) |")
    lines.append("|---|---:|---:|---:|")
    pre_s5 = calib["vc01"]["pre_fix_audit_reference"]["scores"]
    post_s5 = calib["vc01"]["post_fix"]["scores_online_step0"]
    post_st = calib["vc01"]["post_fix"]["scores_static_spatial"]
    lines.append(f"| `white == gray50` collapse | `True` (BUG) | `{calib['vc01']['post_fix']['white_eq_gray50']}` (L2 diff `{calib['vc01']['post_fix']['white_gray50_l2_diff']:.2f}`) | `{calib['vc01']['post_fix']['white_eq_gray50']}` |")
    for st in ("black", "white", "gray50", "iid_noise", "ramp"):
        lines.append(f"| `{st}` score | `{pre_s5[st]:.9f}` | `{post_s5[st]:.9f}` | `{post_st[st]:.9f}` |")
    lines.append(f"| `score(iid_noise) > score(white/gray)` | `False` (BUG) | `{calib['vc01']['post_fix']['noise_gt_white_step0'] and calib['vc01']['post_fix']['noise_gt_gray50_step0']}` | `{post_st['iid_noise'] > post_st['white']}` |")
    lines.append("")

    lines.append("### 1.2 Five-Seed Evolutionary Baseline A vs. Pre-Fix & EFE RFF-BLR (Table 1 Budget: 200 Gens, N=48, M=12)")
    lines.append("")
    lines.append("| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix Baseline A | Post-Fix Baseline A | EFE RFF-BLR (Ref) | Paired p (Post vs Pre) |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in csv_rows:
        if r["block"] == "VC-01_BaselineA":
            dec = 4 if "Revisit" in r["metric"] or "Diversity" in r["metric"] or "Sharpness" in r["metric"] or "Jitter" in r["metric"] else (3 if "KoLeo" in r["metric"] else 2)
            lines.append(
                f"| {r['metric']} | {_fmt_pm(r['pre_fix_mean'], r['pre_fix_sd_ddof1'], dec)} | "
                f"{_fmt_pm(r['post_fix_mean'], r['post_fix_sd_ddof1'], dec)} | "
                f"{_fmt_pm(r['ref_mean'], r['ref_sd_ddof1'], dec)} | {r['paired_p_two_sided']:.4f} |"
            )
    lines.append("")

    # Block 2
    lines.append("## 2. VC-02: Fixed Option B (`RndEnsembleObserver`)")
    lines.append("")
    lines.append("### 2.1 d=384 Unit-Sphere Calibration & DINOv2 Sanity Checks")
    lines.append("")
    v2_pre = calib["vc02"]["pre_fix_audit_reference"]
    v2_post = calib["vc02"]["post_fix"]
    lines.append("| Calibration Metric | Pre-Fix (Audit / Table A1) | Post-Fix (75e4bb3) |")
    lines.append("|---|---:|---:|")
    lines.append(f"| `y_target` per-dim variance (d=384 unit sphere) | `{v2_pre['y_target_per_dim_var']:.6f}` | `{v2_post['y_target_per_dim_var']:.6f}` |")
    lines.append(f"| Pinned dead `raw_log_var` after 5 steps | `{v2_pre['pinned_dead_raw_log_var_pct']:.1f}%` | `{v2_post['pinned_dead_raw_log_var_pct']:.2f}%` |")
    lines.append(f"| `alea / epi` ratio at `jv=0.05, alpha_jit=2.0` (step 0 / step 5) | `{v2_pre['alea_over_epi_ratio_jv005']:.1f}x` | `{v2_post['step0_alea_over_epi_jv005']:.2f}x` / `{v2_post['step5_alea_over_epi_jv005']:.2f}x` |")
    lines.append(f"| `alea / epi` ratio at `jv=0.003, alpha_jit=2.0` (step 5) | n/a | `{v2_post['step5_alea_over_epi_jv0003']:.2f}x` |")
    lines.append(f"| DINOv2 Check 1: Struct/Noise BALD ratio | `{v2_pre['paper1_table_sanity']['struct_over_noise']:.2f}x` | `{v2_post['dinov2_check1']['struct_over_noise']:.2f}x` (pass={v2_post['dinov2_check1']['passed']}) |")
    lines.append(f"| DINOv2 Check 1: Struct/Blank BALD ratio | `{v2_pre['paper1_table_sanity']['struct_over_blank']:.2f}x` | `{v2_post['dinov2_check1']['struct_over_blank']:.2f}x` |")
    lines.append(f"| DINOv2 Check 1: Alias/Struct Aleatoric ratio | `{v2_pre['paper1_table_sanity']['alias_over_struct_alea']:.2f}x` | `{v2_post['dinov2_check1']['alias_over_struct_alea']:.2f}x` (Top-8={v2_post['dinov2_check1']['top8_struct']}/8) |")
    c2_raw = v2_post["dinov2_check2"].get("raw_metrics", {})
    c2_dec = float(c2_raw.get("decay_fraction_t0_to_t10", v2_post["dinov2_check2"]["decay_pct"] / 100.0)) * 100.0
    c2_rep = float(c2_raw.get("repulsion_ratio_b10_over_a10", v2_post["dinov2_check2"]["novel_b_over_a"]))
    c2_fgt = float(c2_raw.get("forgetting_ratio_a20_over_a0", v2_post["dinov2_check2"]["retention_a20_over_a0_pct"] / 100.0)) * 100.0
    lines.append(f"| DINOv2 Check 2: Decay A(0->10) / B(10)/A(10) / A(20)/A(0) | `{v2_pre['paper1_table_sanity']['decay_pct']:.1f}%` / `{v2_pre['paper1_table_sanity']['novel_b_over_a']:.2f}x` / `{v2_pre['paper1_table_sanity']['retention_a20_over_a0_pct']:.1f}%` | `{c2_dec:.1f}%` / `{c2_rep:.2f}x` / `{c2_fgt:.1f}%` (pass={v2_post['dinov2_check2']['passed']}) |")
    lines.append("")

    lines.append("### 2.2 Five-Seed Evolutionary Option B (RND + Replay) vs. Pre-Fix & EFE RFF-BLR (Table 1 Budget)")
    lines.append("")
    lines.append("| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix Option B | Post-Fix Option B | EFE RFF-BLR (Ref) | Paired p (Post vs Pre) |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in csv_rows:
        if r["block"] == "VC-02_OptionB":
            dec = 4 if "Revisit" in r["metric"] or "Diversity" in r["metric"] or "Sharpness" in r["metric"] or "Jitter" in r["metric"] else (3 if "KoLeo" in r["metric"] else 2)
            lines.append(
                f"| {r['metric']} | {_fmt_pm(r['pre_fix_mean'], r['pre_fix_sd_ddof1'], dec)} | "
                f"{_fmt_pm(r['post_fix_mean'], r['post_fix_sd_ddof1'], dec)} | "
                f"{_fmt_pm(r['ref_mean'], r['ref_sd_ddof1'], dec)} | {r['paired_p_two_sided']:.4f} |"
            )
    lines.append("")

    # Block 3
    lines.append("## 3. VE-01 + VE-02 + VE-05: Fixed Cascading Exaptation (Table 6 Protocol, 5 Seeds)")
    lines.append("")
    ve01 = calib["ve01_probe"]
    br_pre = casc_pre["burst_retention_aggregate"]
    br_post = casc_post["burst_retention_aggregate"]
    lines.append(
        f"- **VE-01 `branch_offspring` survival on coincident branch+burst generation:** "
        f"Pre-Fix `{ve01['pre_fix_branch_offspring_survival_rate']*100:.0f}%` (`0/8`) -> "
        f"Post-Fix `{ve01['post_fix_branch_offspring_survival_rate']*100:.0f}%` (`8/8`, elitism survival `{ve01['post_fix_elitism_survival_rate']*100:.0f}%`)."
    )
    lines.append(
        f"- **Burst #1 Effective Retention (`k/N`):** "
        f"Pre-Fix `{br_pre['top1_effective_retained']}/{br_pre['total_bursts']}` (`{br_pre['top1_effective_retention_rate']*100:.1f}%`) -> "
        f"Post-Fix `{br_post['top1_effective_retained']}/{br_post['total_bursts']}` (`{br_post['top1_effective_retention_rate']*100:.1f}%`)."
    )
    lines.append("")
    lines.append("| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix Cascading | Post-Fix Cascading | Post-Fix Flat (Ref) | Paired p (Post vs Pre) | Note |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for r in csv_rows:
        if r["block"] == "VE-01_02_05_Cascading":
            dec = 4 if ("Margin" in r["metric"] or "u_detail" in r["metric"]) else 2
            ref_str = _fmt_pm(r["ref_mean"], r["ref_sd_ddof1"], dec) if r["ref_mean"] != "" else "n/a"
            lines.append(
                f"| {r['metric']} | {_fmt_pm(r['pre_fix_mean'], r['pre_fix_sd_ddof1'], dec)} | "
                f"{_fmt_pm(r['post_fix_mean'], r['post_fix_sd_ddof1'], dec)} | "
                f"{ref_str} | {r['paired_p_two_sided']:.4f} | {r['note']} |"
            )
    lines.append("")

    # Block 4
    lines.append("## 4. VE-03 + VE-09 + VA-06: Matched-Horizon (`gen_0149.pt`) Fixed `LayerizedCPPN` UFR & Kumar Alignment")
    lines.append("")
    lines.append("Pre-Fix Paper 1 Table 2 mixed Seed 42 `gen_0199.pt` with Seeds 137 & 256 `gen_0149.pt`, used `ddof=0` SD, and included early output nodes (`is_output=True`) in hidden layers. Below, Pre-Fix SDs are recomputed with `ddof=1` for an apples-to-apples dispersion comparison alongside Post-Fix matched `gen_0149.pt` across all 3 seeds `{42, 137, 256}` with `is_output=True` excluded and `nanmean`.")
    lines.append("")
    lines.append("| Metric (3-Seed Mean +/- SD, ddof=1) | Pre-Fix (Mixed G199/G149, raw hidden) | Post-Fix (Matched G149, `is_output` excl.) |")
    lines.append("|---|---:|---:|")
    for r in csv_rows:
        if r["block"].startswith("VE-03_09_VA-06"):
            dec = 4 if ("MSE" in r["metric"] or "Jitter" in r["metric"] or "Drift" in r["metric"]) else (3 if ("Sym" in r["metric"] or "Straight" in r["metric"] or "Fraction" in r["metric"]) else 2)
            lines.append(
                f"| {r['metric']} | {_fmt_pm(r['pre_fix_mean'], r['pre_fix_sd_ddof1'], dec)} | "
                f"{_fmt_pm(r['post_fix_mean'], r['post_fix_sd_ddof1'], dec)} |"
            )
    pre_dense_ratio = _kpre_ddof1("layerized_efe", "masked_forgetting", "held_out_mse")["mean"] / max(_kpre_ddof1("layerized_sgd", "masked_forgetting", "held_out_mse")["mean"], 1e-12)
    post_dense_ratio = kumar_post["aggregate_dense"]["ufr_over_fer_dense_mse_ratio"]
    pre_sparse_ratio = sp_pre_efe["mean"] / max(sp_pre_sgd["mean"], 1e-12)
    post_sparse_ratio = kumar_post["aggregate_sparse"]["ufr_over_fer_mse_ratio"]
    lines.append(f"| Dense UFR/FER Held-Out MSE Ratio (EFE/SGD) | `{pre_dense_ratio:.3f}x` | `{post_dense_ratio:.3f}x` |")
    lines.append(f"| Sparse-DAG UFR/FER Held-Out MSE Ratio (EFE/SGD) | `{pre_sparse_ratio:.3f}x` | `{post_sparse_ratio:.3f}x` |")
    lines.append("")

    report_path = OUT_DIR / "WAVE_C_P1_REPORT.md"
    report_text = "\n".join(lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    # Hygiene audit on all 3 deliverables (built dynamically to keep script leak-free)
    banned = ["\u2014", "\\operator" + "name", "C:\\Us" + "ers", "C:\\ana" + "conda", "fi" + "le:///"]
    cur_user = os.environ.get("USERNAME", "").strip()
    if cur_user:
        banned.append(cur_user)
    leaks = []
    for p in (json_path, csv_path, report_path):
        txt = p.read_text(encoding="utf-8")
        for b in banned:
            if b in txt:
                leaks.append((_rel(p), b))
    if leaks:
        raise RuntimeError(f"Hygiene leak detected: {leaks}")
    print(f"[wave-c report] Wrote {_rel(json_path)}, {_rel(csv_path)}, {_rel(report_path)} (0 hygiene leaks)", flush=True)


STAGES = {
    "calib": stage_calib,
    "ablations": stage_ablations,
    "posteval": stage_posteval,
    "cascading": stage_cascading,
    "kumar": stage_kumar,
    "report": stage_report,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=sorted(STAGES.keys()) + ["all"])
    ap.add_argument("--num-threads", type=int, default=6)
    args = ap.parse_args()
    if args.stage in ("posteval", "kumar", "report", "all"):
        raise SystemExit(
            f"Stage {args.stage} cannot be repeated: the results from before the corrections, which it reads as the "
            "'pre-fix' values, have been replaced by later runs."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()

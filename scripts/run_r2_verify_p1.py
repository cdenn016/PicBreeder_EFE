"""Round-2 Step 2 Verification: Paper 1 Clean Matched-Code, Matched-LR,
Structural-Only B1, and Real-DINOv2 H1 Audit.

Stages (each writes under ``outputs/paper1/r2_verify_p1/``):
  block1   C2: Fresh matched-code 5-seed visual EFE RFF-BLR (200 gens, N=48,
           M=12, RGB 112x112) on HEAD dcc2d0f, with apples-to-apples comparison
           against Wave C post-fix Baseline A and Option B.
  block2   C3 + B1: Fresh matched-LR (FORGET_LR=3e-3) and matched-horizon
           (gen_0149.pt) 3-seed Dense UFR+X and Sparse-DAG UFR forgetting with
           ZERO pre-fix cached twins, strict PSNR parity, and full structural-only
           B1 layerize.py metrics alongside all_slot_* aggregates.
  block3   H1: Real 2,400-winner DINOv2 CPPN novel-vs-seen epistemic variance
           audit comparing RffBlrObserver (p=1024) against the Exact Kernel GP
           at N in {200, 600, 1000, 1600, 2400}.
  report   Aggregate all 3 blocks into summary.json, summary.csv, and
           R2_VERIFY_P1_REPORT.md with automated hygiene checks.

All statistics use sample SD (ddof=1), exact two-sided 2^n paired sign-flip
p-values (NaN-safe), and repo-relative POSIX paths.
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
os.environ["USE_TF"] = "0"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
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

OUT_DIR = REPO_ROOT / "outputs" / "paper1" / "r2_verify_p1"
SEEDS5 = [42, 137, 256, 512, 1024]
SEEDS3 = [42, 137, 256]

# Strict matched forgetting protocol for Block 2 (C3)
BLOCK2_FORGET_LR = 3e-3
BLOCK2_FORGET_STEPS = 150
BLOCK2_MASK_TYPE = "right_half"
BLOCK2_EDIT_TYPE = "warm_shift"
BLOCK2_RENDER_SIZE = 112
BLOCK2_MIN_SPARSE_PSNR = 30.0
BLOCK2_TARGET_SPARSE_PSNR = 35.0
BLOCK2_MIN_DENSE_PSNR = 30.0
BLOCK2_TARGET_DENSE_PSNR = 38.0
BLOCK2_EARLY_STOP_DENSE_PSNR = 42.0


def _rel(p: Path) -> str:
    return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def _python_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["USE_TF"] = "0"
    env["OMP_NUM_THREADS"] = str(_NT)
    env["MKL_NUM_THREADS"] = str(_NT)
    env["OPENBLAS_NUM_THREADS"] = str(_NT)
    env["NUMEXPR_NUM_THREADS"] = str(_NT)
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
# Block 1 (C2): Fresh Matched-Code 5-Seed Visual EFE RFF-BLR
# ---------------------------------------------------------------------------


def stage_block1(args: argparse.Namespace) -> None:
    from efe_picbreeder.config import CPPNConfig
    from efe_picbreeder.cppn import CPPNRenderer
    from efe_picbreeder.diagnostics import (
        effective_rank,
        koleo_entropy,
        mean_pairwise_cosine_distance,
    )
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.encoder import DINOv2Encoder

    t0 = time.perf_counter()
    abl_out = OUT_DIR / "ablations"
    abl_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_ablations.py"),
        "--seeds", *[str(s) for s in SEEDS5],
        "--pop-size", "48",
        "--num-parents", "12",
        "--generations", "200",
        "--render-size", "112",
        "--update-steps", "10",
        "--output-dir", _rel(abl_out),
        "--num-threads", str(_NT),
        "--regimes", "full_rff_blr",
        "--resume",
    ]
    print("[r2-p1 block1] Running fresh matched-code 5-seed full_rff_blr (200 gens, N=48, M=12, 112x112)...", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=_python_env(), check=True)

    # Compute uniform final-population Vendi / eRank / KoLeo / CosDist / Sharpness on fresh RFF-BLR
    print("[r2-p1 block1] Computing final-population Vendi / eRank / KoLeo / CosDist / Sharpness...", flush=True)
    dino = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", cpu_bf16=True)
    renderer = CPPNRenderer(CPPNConfig(render_size=112, color_mode="rgb"), device=torch.device("cpu"))

    rff_posteval_rows = []
    for s in SEEDS5:
        ckpt_p = abl_out / "runs" / f"full_rff_blr_seed{s}" / "checkpoints" / "gen_0199.pt"
        ckpt = safe_load_checkpoint(ckpt_p, map_location="cpu")
        pop = ckpt["population"]
        imgs = renderer.render_batch(pop)
        z = F.normalize(dino.encode(imgs).float().cpu(), p=2, dim=-1, eps=1e-12)
        rff_posteval_rows.append({
            "seed": s,
            "dinov2_vendi": _vendi_score_cosine(z),
            "dinov2_erank": float(effective_rank(z)),
            "dinov2_koleo": float(koleo_entropy(z)),
            "dinov2_cos_dist": float(mean_pairwise_cosine_distance(z)),
            "sharpness_lap_var": _image_sharpness_laplacian_var(imgs),
        })

    rff_posteval_agg = {
        k: _mean_sd_ddof1([r[k] for r in rff_posteval_rows])
        for k in ("dinov2_vendi", "dinov2_erank", "dinov2_koleo", "dinov2_cos_dist", "sharpness_lap_var")
    }

    # Load Wave C matched-code Baseline A and Option B plus pre-fix RFF-BLR reference
    rff_fresh_abl = json.loads((abl_out / "summary.json").read_text(encoding="utf-8"))
    wc_abl = json.loads((REPO_ROOT / "outputs" / "paper1" / "wave_c_p1_reverify" / "ablations" / "summary.json").read_text(encoding="utf-8"))
    wc_posteval = json.loads((REPO_ROOT / "outputs" / "paper1" / "wave_c_p1_reverify" / "posteval.json").read_text(encoding="utf-8"))
    pre_abl = json.loads((REPO_ROOT / "outputs" / "paper1" / "ablations_5seed" / "summary.json").read_text(encoding="utf-8"))

    # Build unified per-seed table across arms
    abl_metric_keys = [
        "uniform_archive_dinov2_effective_rank",
        "uniform_archive_dinov2_koleo_entropy",
        "dinov2_effective_rank",
        "dinov2_koleo_entropy",
        "dinov2_pairwise_cos_dist",
        "clip_effective_rank",
        "mean_revisit_rate_lag10",
        "uniform_dinov2_mean_revisit_rate_lag10",
        "final_mean_jitter_var",
        "final_mean_hidden_nodes",
        "final_mean_conns",
        "wall_time_s",
    ]

    def _extract_arm(abl_dict: dict, reg_key: str, posteval_rows: list[dict]) -> dict[str, Any]:
        reg = abl_dict["aggregated"][reg_key]
        metrics: dict[str, Any] = {}
        for k in abl_metric_keys:
            vals = [float(reg[f"{k}_per_seed"][str(s)]) for s in SEEDS5]
            metrics[k] = {
                **_mean_sd_ddof1(vals),
                "per_seed": {str(s): v for s, v in zip(SEEDS5, vals)},
            }
        vendi_vals = [float(r["dinov2_vendi"]) for r in posteval_rows]
        sharp_vals = [float(r["sharpness_lap_var"]) for r in posteval_rows]
        metrics["dinov2_vendi"] = {
            **_mean_sd_ddof1(vendi_vals),
            "per_seed": {str(s): v for s, v in zip(SEEDS5, vendi_vals)},
        }
        metrics["sharpness_lap_var"] = {
            **_mean_sd_ddof1(sharp_vals),
            "per_seed": {str(s): v for s, v in zip(SEEDS5, sharp_vals)},
        }
        return metrics

    arms = {
        "rff_blr_fresh_matched": _extract_arm(rff_fresh_abl, "full_rff_blr", rff_posteval_rows),
        "baseline_a_matched": _extract_arm(wc_abl, "baseline_a_pixel_surprisal", wc_posteval["arms"]["baseline_a_postfix"]["per_seed"]),
        "option_b_matched": _extract_arm(wc_abl, "full_ensemble_replay", wc_posteval["arms"]["option_b_postfix"]["per_seed"]),
        "rff_blr_prefix_ref": _extract_arm(pre_abl, "full_rff_blr", wc_posteval["arms"]["rff_blr_ref"]["per_seed"]),
    }

    all_metrics = abl_metric_keys + ["dinov2_vendi", "sharpness_lap_var"]
    paired: dict[str, dict[str, Any]] = {}
    for cmp_name, a_k, b_k in (
        ("rff_fresh_vs_baseline_a", "rff_blr_fresh_matched", "baseline_a_matched"),
        ("rff_fresh_vs_option_b", "rff_blr_fresh_matched", "option_b_matched"),
        ("rff_fresh_vs_rff_prefix", "rff_blr_fresh_matched", "rff_blr_prefix_ref"),
        ("option_b_vs_baseline_a", "option_b_matched", "baseline_a_matched"),
    ):
        paired[cmp_name] = {}
        for m in all_metrics:
            va = [arms[a_k][m]["per_seed"][str(s)] for s in SEEDS5]
            vb = [arms[b_k][m]["per_seed"][str(s)] for s in SEEDS5]
            paired[cmp_name][m] = _exact_sign_flip_p(va, vb)

    out_payload = {
        "block": "block1_c2_matched_code_rff_blr",
        "seeds": SEEDS5,
        "ddof": 1,
        "budget": {
            "generations": 200,
            "pop_size": 48,
            "num_parents": 12,
            "render_size": 112,
            "color_mode": "rgb",
        },
        "rff_posteval": {"per_seed": rff_posteval_rows, "agg": rff_posteval_agg},
        "arms": arms,
        "paired": paired,
        "wall_s": float(time.perf_counter() - t0),
    }
    out_path = OUT_DIR / "block1_c2.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[r2-p1 block1] Saved {_rel(out_path)} in {out_payload['wall_s']:.1f}s | "
        f"RFF fresh Archive eRank={arms['rff_blr_fresh_matched']['uniform_archive_dinov2_effective_rank']['mean']:.2f}, "
        f"Vendi={arms['rff_blr_fresh_matched']['dinov2_vendi']['mean']:.2f}, "
        f"KoLeo={arms['rff_blr_fresh_matched']['uniform_archive_dinov2_koleo_entropy']['mean']:.3f}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Block 2 (C3 + B1): Fresh Matched-LR & Matched-Horizon 3-Seed UFR + B1
# ---------------------------------------------------------------------------


def _fit_strict_sparse_sgd_twin(
    genome: Any,
    renderer: Any,
    seed: int,
    render_size: int = BLOCK2_RENDER_SIZE,
    min_psnr: float = BLOCK2_MIN_SPARSE_PSNR,
    target_psnr: float = BLOCK2_TARGET_SPARSE_PSNR,
) -> tuple[Any, dict[str, Any]]:
    """Train a fresh sparse-DAG SGD twin enforcing strict PSNR >= min_psnr.

    Uses fast coarse-to-fine multi-restart search at 56x56 (4x faster per step)
    followed by 112x112 Adam + L-BFGS polish on top candidates.
    """
    from efe_picbreeder.diagnostics.weight_space import (
        DifferentiableCPPN,
        compute_psnr,
        train_sgd_twin,
    )

    coarse_size = max(32, render_size // 2)
    with torch.no_grad():
        target_img_full = renderer.render_batch([genome], render_size=render_size).detach()

    def _polish_full(init_genome: Any, adam_steps: int = 2000, lr: float = 5e-3, use_lbfgs: bool = True) -> tuple[Any, float, float]:
        model = DifferentiableCPPN(init_genome, renderer)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, adam_steps), eta_min=1e-4)
        best_loss = float("inf")
        best_state = (model.edge_weights.detach().clone(), model.node_biases.detach().clone())
        for _ in range(adam_steps):
            opt.zero_grad(set_to_none=True)
            pred = model(render_size=render_size)
            loss = F.mse_loss(pred, target_img_full)
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_state = (model.edge_weights.detach().clone(), model.node_biases.detach().clone())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            sched.step()
        with torch.no_grad():
            model.edge_weights.copy_(best_state[0])
            model.node_biases.copy_(best_state[1])

        if use_lbfgs:
            lbfgs = torch.optim.LBFGS(
                model.parameters(),
                lr=0.5,
                max_iter=200,
                history_size=20,
                line_search_fn="strong_wolfe",
            )

            def _closure() -> torch.Tensor:
                lbfgs.zero_grad(set_to_none=True)
                p = model(render_size=render_size)
                l = F.mse_loss(p, target_img_full)
                l.backward()
                return l

            try:
                lbfgs.step(_closure)
            except Exception:
                pass

        with torch.no_grad():
            pred_lbfgs = model(render_size=render_size)
            loss_lbfgs = float(F.mse_loss(pred_lbfgs, target_img_full).item())
            if not math.isfinite(loss_lbfgs) or loss_lbfgs > best_loss:
                model.edge_weights.copy_(best_state[0])
                model.node_biases.copy_(best_state[1])
            cand = model.to_genome(init_genome)
            recon = renderer.render_batch([cand], render_size=render_size)
            mse_f = float(F.mse_loss(recon, target_img_full).item())
            psnr_f = float(compute_psnr(recon, target_img_full))
        return cand, psnr_f, mse_f

    t_all = time.perf_counter()
    best_twin = None
    best_info: dict[str, Any] = {"psnr": -float("inf"), "mse": float("inf")}

    # Stage 1: Try fast 112x112 (2 restarts) first — easy seeds like Seed 42/256 pass immediately
    twin0, info0 = train_sgd_twin(
        target_genome=genome,
        renderer=renderer,
        steps=1500,
        lr=0.02,
        render_size=render_size,
        seed=seed,
        target_psnr=target_psnr,
        max_restarts=2,
        weight_init_std=1.0,
        bias_init_std=0.5,
    )
    best_twin, best_info = twin0, dict(info0)
    print(f"    [sparse_dag_sgd s={seed} fast112] PSNR={best_info['psnr']:.2f} dB", flush=True)

    # Stage 2: Coarse-to-fine search at 56x56 + full-res Adam/L-BFGS polish if below target_psnr
    coarse_configs = [
        (0.025, 1.0, 0.5, 1009),
        (0.02, 0.6, 0.3, 2017),
        (0.03, 1.5, 0.5, 3023),
        (0.015, 0.4, 0.2, 4027),
        (0.02, 1.2, 0.6, 5039),
        (0.015, 0.8, 0.4, 6043),
    ]
    for idx, (lr_c, w_std, b_std, s_off) in enumerate(coarse_configs):
        if best_info["psnr"] >= target_psnr:
            break
        c_twin, c_info = train_sgd_twin(
            target_genome=genome,
            renderer=renderer,
            steps=2500,
            lr=lr_c,
            render_size=coarse_size,
            seed=seed + s_off,
            target_psnr=target_psnr + 2.0,
            max_restarts=4,
            weight_init_std=w_std,
            bias_init_std=b_std,
        )
        pol_twin, pol_psnr, pol_mse = _polish_full(c_twin, adam_steps=1800, lr=5e-3, use_lbfgs=True)
        print(
            f"    [sparse_dag_sgd s={seed} c2f={idx}] coarse={c_info['psnr']:.2f} dB -> full={pol_psnr:.2f} dB (best={max(pol_psnr, best_info['psnr']):.2f} dB)",
            flush=True,
        )
        if pol_psnr > best_info["psnr"]:
            best_twin = pol_twin
            best_info = {"psnr": pol_psnr, "mse": pol_mse, "c2f_idx": idx}
        if best_info["psnr"] >= min_psnr and idx >= 1:
            break

    # Final polish on best_twin if still < min_psnr
    if best_twin is not None and best_info["psnr"] < min_psnr:
        pol_twin, pol_psnr, pol_mse = _polish_full(best_twin, adam_steps=3000, lr=2e-3, use_lbfgs=True)
        if pol_psnr > best_info["psnr"]:
            best_twin = pol_twin
            best_info["psnr"] = pol_psnr
            best_info["mse"] = pol_mse
        print(f"    [sparse_dag_sgd s={seed} final_polish] PSNR={best_info['psnr']:.2f} dB", flush=True)

    best_info["train_wall_s"] = float(time.perf_counter() - t_all)
    best_info["passed_min_psnr"] = bool(best_info["psnr"] >= min_psnr)
    if best_info["psnr"] < min_psnr:
        raise RuntimeError(
            f"Sparse-DAG SGD twin for seed {seed} failed strict PSNR parity: "
            f"{best_info['psnr']:.2f} dB < {min_psnr:.2f} dB"
        )
    return best_twin, best_info


def stage_block2(args: argparse.Namespace) -> None:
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
    from efe_picbreeder.diagnostics.ufr_tests import run_masked_finetuning_forgetting
    from efe_picbreeder.encoder.dinov2 import DINOv2Encoder
    from run_kumar_alignment import (
        EARLY_STOP_MSE,
        NUM_COLUMN_SWEEPS,
        POLISH_STEPS,
        SWEEP_DELTA_MAX,
        SWEEP_STEPS,
        TRAIN_LR,
        TRAIN_STEPS,
        load_hero_checkpoint,
    )

    t0 = time.perf_counter()
    k_dir = OUT_DIR / "kumar"
    m_dir = k_dir / "models"
    m_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    print(
        f"[r2-p1 block2] Fresh matched-LR (lr={BLOCK2_FORGET_LR}) & matched-horizon (gen_0149.pt) "
        "3-seed Dense + Sparse-DAG UFR + B1 structural-only audit...",
        flush=True,
    )
    encoder = DINOv2Encoder(model_name="facebook/dinov2-small", device=device, pooling="cls", cpu_bf16=True)
    sweep_deltas = torch.linspace(-SWEEP_DELTA_MAX, SWEEP_DELTA_MAX, steps=SWEEP_STEPS)

    per_seed: dict[str, Any] = {}

    for sd in SEEDS3:
        genome, renderer, meta = load_hero_checkpoint(sd, device)
        oracle = LayerizedCPPN(genome, renderer)
        max_diff = float(oracle.verify_equivalence(genome, render_size=BLOCK2_RENDER_SIZE, atol=1e-5, strict=True))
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

        # Train FRESH Dense Layerized SGD twin (ZERO pre-fix cached twins; only reuse own fresh R2 file if present)
        sgd_local_p = m_dir / f"seed_{sd}_layerized_sgd.pt"
        if sgd_local_p.exists():
            payload = torch.load(sgd_local_p, map_location="cpu", weights_only=False)
            sgd_model = oracle.clone_model()
            sgd_model.load_state_dict(payload["state_dict"], strict=True)
            sgd_model.mark_all_hidden_units_trained()  # audit D1: cached twins carry the oracle masks
            sgd_info = dict(payload["info"])
            print(f"    [layerized_sgd] reused own fresh R2 model -> PSNR={sgd_info['psnr']:.2f} dB", flush=True)
        else:
            t_tr = time.perf_counter()
            sgd_model, sgd_info = train_layerized_sgd_twin(
                genome=genome,
                renderer=renderer,
                steps=TRAIN_STEPS,
                lr=TRAIN_LR,
                render_size=BLOCK2_RENDER_SIZE,
                seed=sd,
                target_psnr=BLOCK2_TARGET_DENSE_PSNR,
                early_stop_psnr=BLOCK2_EARLY_STOP_DENSE_PSNR,
                early_stop_mse=EARLY_STOP_MSE,
                max_restarts=4,
                polish_steps=POLISH_STEPS,
            )
            if float(sgd_info["psnr"]) < 36.0:
                print(
                    f"    [layerized_sgd] PSNR={sgd_info['psnr']:.2f} dB < 36 dB; trying lower-LR extended refinement...",
                    flush=True,
                )
                sgd_model2, sgd_info2 = train_layerized_sgd_twin(
                    genome=genome,
                    renderer=renderer,
                    steps=8000,
                    lr=1.5e-3,
                    render_size=BLOCK2_RENDER_SIZE,
                    seed=sd + 1009,
                    target_psnr=BLOCK2_TARGET_DENSE_PSNR,
                    early_stop_psnr=BLOCK2_EARLY_STOP_DENSE_PSNR,
                    early_stop_mse=EARLY_STOP_MSE,
                    max_restarts=2,
                    polish_steps=POLISH_STEPS,
                )
                if float(sgd_info2["psnr"]) > float(sgd_info["psnr"]):
                    sgd_model, sgd_info = sgd_model2, sgd_info2
            sgd_info["train_wall_s"] = float(time.perf_counter() - t_tr)
            sgd_info["source"] = "fresh_r2_verify_p1"
            if float(sgd_info["psnr"]) < BLOCK2_MIN_DENSE_PSNR:
                raise RuntimeError(f"Dense SGD twin seed {sd} below min PSNR: {sgd_info['psnr']:.2f} dB")
            torch.save(
                {
                    "seed": sd,
                    "kind": "layerized_sgd",
                    "layer_widths": list(sgd_model.layer_widths),
                    "state_dict": {k: v.detach().cpu() for k, v in sgd_model.state_dict().items()},
                    "info": sgd_info,
                },
                sgd_local_p,
            )
            print(f"    [layerized_sgd] FRESH PSNR={sgd_info['psnr']:.2f} dB ({sgd_info['train_wall_s']:.1f}s)", flush=True)

        # Train FRESH Dense ReLU MLP twin (ZERO pre-fix cached twins; only reuse own fresh R2 file if present)
        relu_local_p = m_dir / f"seed_{sd}_relu_mlp.pt"
        if relu_local_p.exists():
            payload = torch.load(relu_local_p, map_location="cpu", weights_only=False)
            relu_model = ReLUCPPN(oracle.layer_widths, renderer)
            relu_model.load_state_dict(payload["state_dict"], strict=True)
            relu_info = dict(payload["info"])
            print(f"    [relu_mlp     ] reused own fresh R2 model -> PSNR={relu_info['psnr']:.2f} dB", flush=True)
        else:
            t_tr = time.perf_counter()
            relu_model, relu_info = train_relu_sgd_twin(
                genome=genome,
                renderer=renderer,
                layer_widths=oracle.layer_widths,
                steps=TRAIN_STEPS,
                lr=TRAIN_LR,
                render_size=BLOCK2_RENDER_SIZE,
                seed=sd,
                target_psnr=BLOCK2_TARGET_DENSE_PSNR,
                early_stop_psnr=BLOCK2_EARLY_STOP_DENSE_PSNR,
                early_stop_mse=EARLY_STOP_MSE,
                max_restarts=4,
                polish_steps=POLISH_STEPS,
            )
            if float(relu_info["psnr"]) < 36.0:
                print(
                    f"    [relu_mlp     ] PSNR={relu_info['psnr']:.2f} dB < 36 dB; trying lower-LR extended refinement...",
                    flush=True,
                )
                relu_model2, relu_info2 = train_relu_sgd_twin(
                    genome=genome,
                    renderer=renderer,
                    layer_widths=oracle.layer_widths,
                    steps=8000,
                    lr=1.5e-3,
                    render_size=BLOCK2_RENDER_SIZE,
                    seed=sd + 1009,
                    target_psnr=BLOCK2_TARGET_DENSE_PSNR,
                    early_stop_psnr=BLOCK2_EARLY_STOP_DENSE_PSNR,
                    early_stop_mse=EARLY_STOP_MSE,
                    max_restarts=2,
                    polish_steps=POLISH_STEPS,
                )
                if float(relu_info2["psnr"]) > float(relu_info["psnr"]):
                    relu_model, relu_info = relu_model2, relu_info2
            relu_info["train_wall_s"] = float(time.perf_counter() - t_tr)
            relu_info["source"] = "fresh_r2_verify_p1"
            if float(relu_info["psnr"]) < BLOCK2_MIN_DENSE_PSNR:
                raise RuntimeError(f"ReLU MLP twin seed {sd} below min PSNR: {relu_info['psnr']:.2f} dB")
            torch.save(
                {
                    "seed": sd,
                    "kind": "relu_mlp",
                    "layer_widths": list(relu_model.layer_widths),
                    "state_dict": {k: v.detach().cpu() for k, v in relu_model.state_dict().items()},
                    "info": relu_info,
                },
                relu_local_p,
            )
            print(f"    [relu_mlp     ] FRESH PSNR={relu_info['psnr']:.2f} dB ({relu_info['train_wall_s']:.1f}s)", flush=True)

        paired_specs = sample_layer_column_specs(oracle.layer_widths, num_sweeps=NUM_COLUMN_SWEEPS, seed=1000 + sd)

        seed_entry: dict[str, Any] = {"meta": meta}
        for cond_key, mdl, t_info in (
            ("layerized_efe", oracle, {"psnr": None, "mse": 0.0, "max_abs_diff": max_diff}),
            ("layerized_sgd", sgd_model, sgd_info),
            ("relu_mlp", relu_model, relu_info),
        ):
            maps_rep = extract_layer_maps_and_pca(mdl, renderer, render_size=BLOCK2_RENDER_SIZE, corr_threshold=0.98)
            col_rep = run_layer_column_sweeps(
                model=mdl,
                renderer=renderer,
                encoder=encoder,
                num_sweeps=NUM_COLUMN_SWEEPS,
                deltas=sweep_deltas,
                render_size=BLOCK2_RENDER_SIZE,
                seed=1000 + sd,
                specs=paired_specs,
            )
            fg_rep = run_layerized_masked_forgetting(
                model=mdl,
                renderer=renderer,
                encoder=encoder,
                mask_type=BLOCK2_MASK_TYPE,
                edit_type=BLOCK2_EDIT_TYPE,
                steps=BLOCK2_FORGET_STEPS,
                lr=BLOCK2_FORGET_LR,
                render_size=BLOCK2_RENDER_SIZE,
            )
            pc1_vals = [float(evr[0]) * 100.0 for evr in maps_rep.per_layer_explained_var_ratio if evr]
            pc1_mean_pct = float(np.nanmean(pc1_vals)) if pc1_vals else float("nan")
            maps_dict = maps_rep.to_dict()
            maps_dict["pca_pc1_mean_pct"] = pc1_mean_pct

            seed_entry[cond_key] = {
                "train_info": {k: v for k, v in t_info.items() if k != "loss_history"},
                "maps_pca": maps_dict,
                "column_sweeps": col_rep.to_dict(),
                "masked_forgetting": fg_rep.to_dict(),
            }
            print(
                f"    [{cond_key:13s}] struct_nov={maps_rep.num_structural_novel} "
                f"emp_nov={maps_rep.num_novel_maps}/{maps_rep.total_hidden_neurons} "
                f"(all_slot={maps_rep.all_slot_total_hidden_neurons}) "
                f"raw_sym={maps_rep.raw_hidden_sym_energy:.3f} (all_slot={maps_rep.all_slot_raw_hidden_sym_energy:.3f}) "
                f"pca_sym={maps_rep.pca_active_hidden_sym_energy:.3f} "
                f"col_jit={col_rep.mean_mid_sweep_jitter:.5f} fg_mse={fg_rep.held_out_mse:.5f}",
                flush=True,
            )

        # Train FRESH Sparse-DAG SGD twin enforcing strict PSNR parity, and run BOTH at FORGET_LR=3e-3
        sp_local_p = m_dir / f"seed_{sd}_sparse_dag_sgd.pt"
        if sp_local_p.exists():
            sp_pay = torch.load(sp_local_p, map_location="cpu", weights_only=False)
            sgd_sparse = sp_pay["genome"]
            sgd_sparse_info = dict(sp_pay["info"])
            print(f"    [sparse_dag_sgd] reused own fresh R2 model -> PSNR={sgd_sparse_info['psnr']:.2f} dB", flush=True)
        else:
            sgd_sparse, sgd_sparse_info = _fit_strict_sparse_sgd_twin(
                genome=genome,
                renderer=renderer,
                seed=sd,
                render_size=BLOCK2_RENDER_SIZE,
                min_psnr=BLOCK2_MIN_SPARSE_PSNR,
                target_psnr=BLOCK2_TARGET_SPARSE_PSNR,
            )
            torch.save({"seed": sd, "genome": sgd_sparse, "info": sgd_sparse_info}, sp_local_p)
        sp_efe_fg = run_masked_finetuning_forgetting(
            genome=genome,
            renderer=renderer,
            encoder=encoder,
            mask_type=BLOCK2_MASK_TYPE,
            edit_type=BLOCK2_EDIT_TYPE,
            steps=BLOCK2_FORGET_STEPS,
            lr=BLOCK2_FORGET_LR,
            render_size=BLOCK2_RENDER_SIZE,
        )
        sp_sgd_fg = run_masked_finetuning_forgetting(
            genome=sgd_sparse,
            renderer=renderer,
            encoder=encoder,
            mask_type=BLOCK2_MASK_TYPE,
            edit_type=BLOCK2_EDIT_TYPE,
            steps=BLOCK2_FORGET_STEPS,
            lr=BLOCK2_FORGET_LR,
            render_size=BLOCK2_RENDER_SIZE,
        )
        seed_entry["sparse_dag"] = {
            "forget_lr": BLOCK2_FORGET_LR,
            "forget_steps": BLOCK2_FORGET_STEPS,
            "sgd_twin_psnr": float(sgd_sparse_info["psnr"]),
            "sgd_twin_mse": float(sgd_sparse_info["mse"]),
            "sgd_twin_train_wall_s": float(sgd_sparse_info["train_wall_s"]),
            "efe_forgetting": sp_efe_fg.to_dict(),
            "sgd_forgetting": sp_sgd_fg.to_dict(),
            "source": "fresh_r2_verify_p1_lr3e-3",
        }
        print(
            f"    [sparse_dag   ] FRESH twin_PSNR={sgd_sparse_info['psnr']:.2f} dB (lr={BLOCK2_FORGET_LR}) | "
            f"EFE_fg_mse={sp_efe_fg.held_out_mse:.5f} (drift={sp_efe_fg.dinov2_cosine_drift:.4f}) vs "
            f"SGD_fg_mse={sp_sgd_fg.held_out_mse:.5f} (drift={sp_sgd_fg.dinov2_cosine_drift:.4f})",
            flush=True,
        )
        per_seed[str(sd)] = seed_entry

    # Aggregate 3-seed ddof=1 statistics (full B1 structural-only + all_slot + column sweeps + forgetting)
    def _agg_dense(ck: str) -> dict[str, Any]:
        out = {
            "total_hidden_neurons": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["total_hidden_neurons"] for s in SEEDS3]),
            "all_slot_total_hidden_neurons": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["all_slot_total_hidden_neurons"] for s in SEEDS3]),
            "num_structural_novel": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["num_structural_novel"] for s in SEEDS3]),
            "num_novel_maps": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["num_novel_maps"] for s in SEEDS3]),
            "novel_map_fraction": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["novel_map_fraction"] for s in SEEDS3]),
            "raw_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["raw_hidden_sym_energy"] for s in SEEDS3]),
            "all_slot_raw_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["all_slot_raw_hidden_sym_energy"] for s in SEEDS3]),
            "raw_active_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["raw_active_hidden_sym_energy"] for s in SEEDS3]),
            "raw_novel_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["raw_novel_hidden_sym_energy"] for s in SEEDS3]),
            "pca_active_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["pca_active_hidden_sym_energy"] for s in SEEDS3]),
            "pca_weighted_hidden_sym_energy": _mean_sd_ddof1([per_seed[str(s)][ck]["maps_pca"]["pca_weighted_hidden_sym_energy"] for s in SEEDS3]),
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

    agg_dense = {ck: _agg_dense(ck) for ck in ("layerized_efe", "layerized_sgd", "relu_mlp")}
    agg_dense["ufr_over_fer_dense_mse_ratio"] = float(
        agg_dense["layerized_efe"]["forget_held_out_mse"]["mean"]
        / max(agg_dense["layerized_sgd"]["forget_held_out_mse"]["mean"], 1e-12)
    )
    agg_dense["ufr_over_relu_dense_mse_ratio"] = float(
        agg_dense["layerized_efe"]["forget_held_out_mse"]["mean"]
        / max(agg_dense["relu_mlp"]["forget_held_out_mse"]["mean"], 1e-12)
    )

    agg_sparse = {
        "forget_lr": BLOCK2_FORGET_LR,
        "forget_steps": BLOCK2_FORGET_STEPS,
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

    # Exact 2^3 paired sign-flip p-values (EFE vs SGD, EFE vs ReLU)
    paired_b2 = {
        "dense_efe_vs_sgd_forget_mse": _exact_sign_flip_p(
            [per_seed[str(s)]["layerized_efe"]["masked_forgetting"]["held_out_mse"] for s in SEEDS3],
            [per_seed[str(s)]["layerized_sgd"]["masked_forgetting"]["held_out_mse"] for s in SEEDS3],
        ),
        "dense_efe_vs_relu_forget_mse": _exact_sign_flip_p(
            [per_seed[str(s)]["layerized_efe"]["masked_forgetting"]["held_out_mse"] for s in SEEDS3],
            [per_seed[str(s)]["relu_mlp"]["masked_forgetting"]["held_out_mse"] for s in SEEDS3],
        ),
        "sparse_efe_vs_sgd_forget_mse": _exact_sign_flip_p(
            [per_seed[str(s)]["sparse_dag"]["efe_forgetting"]["held_out_mse"] for s in SEEDS3],
            [per_seed[str(s)]["sparse_dag"]["sgd_forgetting"]["held_out_mse"] for s in SEEDS3],
        ),
        "dense_efe_vs_sgd_raw_hidden_sym": _exact_sign_flip_p(
            [per_seed[str(s)]["layerized_efe"]["maps_pca"]["raw_hidden_sym_energy"] for s in SEEDS3],
            [per_seed[str(s)]["layerized_sgd"]["maps_pca"]["raw_hidden_sym_energy"] for s in SEEDS3],
        ),
        "dense_efe_vs_sgd_pca_sym": _exact_sign_flip_p(
            [per_seed[str(s)]["layerized_efe"]["maps_pca"]["pca_active_hidden_sym_energy"] for s in SEEDS3],
            [per_seed[str(s)]["layerized_sgd"]["maps_pca"]["pca_active_hidden_sym_energy"] for s in SEEDS3],
        ),
        "dense_efe_vs_sgd_col_jitter": _exact_sign_flip_p(
            [per_seed[str(s)]["layerized_efe"]["column_sweeps"]["mean_mid_sweep_jitter"] for s in SEEDS3],
            [per_seed[str(s)]["layerized_sgd"]["column_sweeps"]["mean_mid_sweep_jitter"] for s in SEEDS3],
        ),
    }

    out_payload = {
        "block": "block2_c3_b1_matched_lr_structural_only",
        "matched_generation": 149,
        "seeds": SEEDS3,
        "ddof": 1,
        "forget_lr": BLOCK2_FORGET_LR,
        "forget_steps": BLOCK2_FORGET_STEPS,
        "mask_type": BLOCK2_MASK_TYPE,
        "edit_type": BLOCK2_EDIT_TYPE,
        "aggregate_dense": agg_dense,
        "aggregate_sparse": agg_sparse,
        "paired": paired_b2,
        "per_seed": per_seed,
        "wall_s": float(time.perf_counter() - t0),
    }
    out_path = OUT_DIR / "block2_c3_b1.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"[r2-p1 block2] Saved {_rel(out_path)} in {out_payload['wall_s']:.1f}s | "
        f"Dense UFR/FER MSE ratio={agg_dense['ufr_over_fer_dense_mse_ratio']:.2f}x | "
        f"Sparse UFR/FER MSE ratio={agg_sparse['ufr_over_fer_mse_ratio']:.2f}x",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Block 3 (H1): Real DINOv2 CPPN Novel-vs-Seen Epistemic Variance Audit
# ---------------------------------------------------------------------------


def _multiscale_rbf_kernel(
    x: torch.Tensor,
    y: torch.Tensor,
    lengthscales: tuple[float, ...] = (0.4, 0.8, 1.4),
) -> torch.Tensor:
    """Exact multi-scale RBF kernel k(x, y) = (1/|L|) sum_l exp(-||x-y||^2 / (2 l^2))."""
    x64 = x.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)
    sq_dist = torch.cdist(x64, y64, p=2.0).pow(2)
    k = torch.zeros_like(sq_dist)
    for ls in lengthscales:
        k = k + torch.exp(-sq_dist / (2.0 * ls * ls))
    return k / float(len(lengthscales))


@torch.no_grad()
def _exact_gp_epistemic_var(
    z_train: torch.Tensor,
    z_query: torch.Tensor,
    lengthscales: tuple[float, ...] = (0.4, 0.8, 1.4),
    prior_precision: float = 1.0,
    sigma0_sq: float = 0.05,
) -> torch.Tensor:
    """Exact GP posterior epistemic variance matching RffBlrObserver prior & noise."""
    n = int(z_train.shape[0])
    k_nn = _multiscale_rbf_kernel(z_train, z_train, lengthscales)
    k_nn = 0.5 * (k_nn + k_nn.T)
    eye_n = torch.eye(n, dtype=torch.float64, device=k_nn.device)
    a_mat = k_nn + (prior_precision * sigma0_sq) * eye_n
    chol = torch.linalg.cholesky(a_mat)
    k_qn = _multiscale_rbf_kernel(z_query, z_train, lengthscales)  # (Q, N)
    # Solve L V = K_{QN}^T => V^T V = K_{QN} (K_{NN} + lambda*sigma0^2 I)^{-1} K_{NQ}
    v_mat = torch.linalg.solve_triangular(chol, k_qn.T, upper=False)  # (N, Q)
    k_qq_diag = torch.ones((z_query.shape[0],), dtype=torch.float64, device=k_nn.device)
    epi = (k_qq_diag - v_mat.pow(2).sum(dim=0)) / float(prior_precision)
    return epi.clamp_min(0.0)


def stage_block3(args: argparse.Namespace) -> None:
    from efe_picbreeder.diagnostics import effective_rank
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint
    from efe_picbreeder.encoder.base import EncodedBatch
    from efe_picbreeder.observer.rff_blr import RffBlrObserver

    t0 = time.perf_counter()
    print("[r2-p1 block3] Running H1 real DINOv2 CPPN epistemic variance audit (RFF-BLR p=1024 vs Exact GP)...", flush=True)

    abl_runs = (REPO_ROOT / args.ablation_runs_dir) if getattr(args, "ablation_runs_dir", None) else (OUT_DIR / "ablations" / "runs")
    s42_ckpt_p = abl_runs / "full_rff_blr_seed42" / "checkpoints" / "gen_0199.pt"
    if not s42_ckpt_p.exists():
        raise FileNotFoundError(f"Block 1 Seed 42 checkpoint missing: {_rel(s42_ckpt_p)}. Run block1 first.")

    ckpt42 = safe_load_checkpoint(s42_ckpt_p, map_location="cpu")
    z_arch = F.normalize(ckpt42["archive_embeddings"].float(), p=2, dim=-1, eps=1e-12)
    n_total = int(z_arch.shape[0])
    embed_dim = int(z_arch.shape[1])
    print(f"  Loaded Seed 42 archive_embeddings: shape={tuple(z_arch.shape)}", flush=True)
    if n_total < 2400:
        raise RuntimeError(f"Expected >= 2400 real archive embeddings, got {n_total}")
    z_arch = z_arch[:2400]

    # Collect held-out real evolved DINOv2 CPPN embeddings from the other 4 seeds (137, 256, 512, 1024)
    held_out_list = []
    for s in [137, 256, 512, 1024]:
        p = abl_runs / f"full_rff_blr_seed{s}" / "checkpoints" / "gen_0199.pt"
        ck = safe_load_checkpoint(p, map_location="cpu")
        held_out_list.append(F.normalize(ck["archive_embeddings"].float(), p=2, dim=-1, eps=1e-12))
    z_pool = torch.cat(held_out_list, dim=0)  # (9600, 384)
    print(f"  Loaded held-out pool from seeds [137, 256, 512, 1024]: shape={tuple(z_pool.shape)}", flush=True)

    # Fixed genuinely novel set: 64 held-out real embeddings with lowest max-cosine to full Z_arch[:2400]
    cos_pool_all = z_pool @ z_arch.T  # (9600, 2400)
    max_cos_pool_2400 = cos_pool_all.max(dim=1).values
    q_count = 64
    novel_idx = torch.topk(max_cos_pool_2400, k=q_count, largest=False).indices
    z_novel = z_pool[novel_idx]

    lengthscales = (0.4, 0.8, 1.4)
    prior_precision = 1.0
    sigma0_sq = 0.05
    n_grid = [200, 600, 1000, 1600, 2400]

    # Initialize RffBlrObserver sequentially matching real 12-winner/gen updates
    obs = RffBlrObserver(
        embed_dim=embed_dim,
        num_features=1024,
        lengthscales=lengthscales,
        prior_precision=prior_precision,
        sigma0_sq=sigma0_sq,
        alpha_jit=0.0,
        cholesky_refresh_interval=50,
        seed=42,
        device="cpu",
    )

    # Also run a second RFF seed (seed=137) and third (seed=256) to report RFF Monte Carlo stability
    obs_multi = [
        obs,
        RffBlrObserver(
            embed_dim=embed_dim, num_features=1024, lengthscales=lengthscales,
            prior_precision=prior_precision, sigma0_sq=sigma0_sq, alpha_jit=0.0,
            cholesky_refresh_interval=50, seed=137, device="cpu",
        ),
        RffBlrObserver(
            embed_dim=embed_dim, num_features=1024, lengthscales=lengthscales,
            prior_precision=prior_precision, sigma0_sq=sigma0_sq, alpha_jit=0.0,
            cholesky_refresh_interval=50, seed=256, device="cpu",
        ),
    ]

    checkpoints_out: list[dict[str, Any]] = []
    fed = 0
    step_batch = 12
    for n_target in n_grid:
        while fed < n_target:
            nxt = min(fed + step_batch, n_target)
            eb = EncodedBatch(embeddings=z_arch[fed:nxt], jitter_var=None)
            for o in obs_multi:
                o.update(eb, generation=fed // step_batch)
            fed = nxt

        z_sub = z_arch[:n_target]
        erank_n = float(effective_rank(z_sub))

        # Seen queries: 64 evenly spaced from Z_arch[:N]
        seen_idx = torch.linspace(0, n_target - 1, steps=q_count).round().long()
        z_seen = z_sub[seen_idx]

        # Near queries (cos ~ 0.97): 64 real held-out embeddings whose max_cos to Z_arch[:N] is closest to 0.97
        max_cos_pool_n = cos_pool_all[:, :n_target].max(dim=1).values
        near_dist_to_target = (max_cos_pool_n - 0.97).abs()
        near_idx = torch.topk(near_dist_to_target, k=q_count, largest=False).indices
        z_near = z_pool[near_idx]

        novel_max_cos_n = float((z_novel @ z_sub.T).max(dim=1).values.mean().item())
        near_max_cos_n = float((z_near @ z_sub.T).max(dim=1).values.mean().item())
        seen_max_cos_n = float((z_seen @ z_sub.T).max(dim=1).values.mean().item())

        # Exact Kernel GP epistemic variances
        gp_novel = _exact_gp_epistemic_var(z_sub, z_novel, lengthscales, prior_precision, sigma0_sq)
        gp_near = _exact_gp_epistemic_var(z_sub, z_near, lengthscales, prior_precision, sigma0_sq)
        gp_seen = _exact_gp_epistemic_var(z_sub, z_seen, lengthscales, prior_precision, sigma0_sq)

        # Primary RffBlrObserver (seed=42) epistemic variances
        rff_novel = obs.score(EncodedBatch(embeddings=z_novel, jitter_var=None)).epistemic.double()
        rff_near = obs.score(EncodedBatch(embeddings=z_near, jitter_var=None)).epistemic.double()
        rff_seen = obs.score(EncodedBatch(embeddings=z_seen, jitter_var=None)).epistemic.double()

        # 3-seed RFF-BLR mean for Monte Carlo stability check
        rff3_novel_means = [float(o.score(EncodedBatch(embeddings=z_novel, jitter_var=None)).epistemic.double().mean().item()) for o in obs_multi]
        rff3_seen_means = [float(o.score(EncodedBatch(embeddings=z_seen, jitter_var=None)).epistemic.double().mean().item()) for o in obs_multi]
        rff3_ratios = [nv / max(sv, 1e-12) for nv, sv in zip(rff3_novel_means, rff3_seen_means)]

        gp_nov_m = float(gp_novel.mean().item())
        gp_near_m = float(gp_near.mean().item())
        gp_seen_m = float(gp_seen.mean().item())
        gp_ratio = gp_nov_m / max(gp_seen_m, 1e-12)
        gp_near_ratio = gp_near_m / max(gp_seen_m, 1e-12)

        rff_nov_m = float(rff_novel.mean().item())
        rff_near_m = float(rff_near.mean().item())
        rff_seen_m = float(rff_seen.mean().item())
        rff_ratio = rff_nov_m / max(rff_seen_m, 1e-12)
        rff_near_ratio = rff_near_m / max(rff_seen_m, 1e-12)

        # Also compute trace(Sigma_t) / p as a direct measure of remaining RFF capacity
        rff_trace_cov_frac = float(torch.trace(obs.covariance).item() / float(obs.num_features))

        row = {
            "N": n_target,
            "real_dinov2_erank": erank_n,
            "query_mean_max_cos": {
                "novel": novel_max_cos_n,
                "near": near_max_cos_n,
                "seen": seen_max_cos_n,
            },
            "rff_blr_p1024": {
                "novel_epi_var_mean": rff_nov_m,
                "novel_epi_var_sd": float(rff_novel.std(unbiased=True).item()),
                "near_epi_var_mean": rff_near_m,
                "near_epi_var_sd": float(rff_near.std(unbiased=True).item()),
                "seen_epi_var_mean": rff_seen_m,
                "seen_epi_var_sd": float(rff_seen.std(unbiased=True).item()),
                "novel_to_seen_ratio": rff_ratio,
                "near_to_seen_ratio": rff_near_ratio,
                "trace_cov_over_p": rff_trace_cov_frac,
                "novel_to_seen_ratio_3rff_seeds": _mean_sd_ddof1(rff3_ratios),
            },
            "exact_kernel_gp": {
                "novel_epi_var_mean": gp_nov_m,
                "novel_epi_var_sd": float(gp_novel.std(unbiased=True).item()),
                "near_epi_var_mean": gp_near_m,
                "near_epi_var_sd": float(gp_near.std(unbiased=True).item()),
                "seen_epi_var_mean": gp_seen_m,
                "seen_epi_var_sd": float(gp_seen.std(unbiased=True).item()),
                "novel_to_seen_ratio": gp_ratio,
                "near_to_seen_ratio": gp_near_ratio,
            },
            "compression_vs_exact_gp": {
                "novel_var_rff_over_gp": rff_nov_m / max(gp_nov_m, 1e-12),
                "near_var_rff_over_gp": rff_near_m / max(gp_near_m, 1e-12),
                "seen_var_rff_over_gp": rff_seen_m / max(gp_seen_m, 1e-12),
                "novel_to_seen_ratio_rff_over_gp": rff_ratio / max(gp_ratio, 1e-12),
            },
        }
        checkpoints_out.append(row)
        print(
            f"  [N={n_target:4d}] eRank={erank_n:5.2f} | "
            f"RFF(nov={rff_nov_m:.4f}, near={rff_near_m:.4f}, seen={rff_seen_m:.4f}, nov/seen={rff_ratio:.2f}x) | "
            f"GP(nov={gp_nov_m:.4f}, near={gp_near_m:.4f}, seen={gp_seen_m:.4f}, nov/seen={gp_ratio:.2f}x) | "
            f"RFF/GP nov={rff_nov_m/max(gp_nov_m,1e-12):.3f}",
            flush=True,
        )

    out_payload = {
        "block": "block3_h1_real_dinov2_epistemic_audit",
        "source_archive": _rel(s42_ckpt_p),
        "n_total_embeddings": n_total,
        "embed_dim": embed_dim,
        "rff_dim": 1024,
        "lengthscales": list(lengthscales),
        "prior_precision": prior_precision,
        "sigma0_sq": sigma0_sq,
        "query_set_size": q_count,
        "checkpoints": checkpoints_out,
        "wall_s": float(time.perf_counter() - t0),
    }
    out_path = OUT_DIR / "block3_h1.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"[r2-p1 block3] Saved {_rel(out_path)} in {out_payload['wall_s']:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Report Aggregation & Automated Hygiene Check
# ---------------------------------------------------------------------------


def _fmt_pm(mean: float, sd: float, dec: int = 2) -> str:
    if not (math.isfinite(mean) and math.isfinite(sd)):
        return "nan"
    return f"{mean:.{dec}f} +/- {sd:.{dec}f}"


def _sanitize_empty_layer_nans(obj: Any, parent_key: str = "") -> Any:
    """Convert the NaN values that mean "not defined" to JSON null.

    These are the symmetry energies of a layer without units (``per_layer_*_sym``) and the path
    straightness of a sweep that moves no pixel (``is_active`` false).
    """
    if isinstance(obj, float):
        if not math.isfinite(obj) and parent_key in ("per_layer_raw_sym", "per_layer_pca_sym"):
            return None
        return obj
    if isinstance(obj, dict):
        out = {k: _sanitize_empty_layer_nans(v, k) for k, v in obj.items()}
        if obj.get("is_active") is False and isinstance(obj.get("path_straightness"), float) and math.isnan(obj["path_straightness"]):
            out["path_straightness"] = None
        return out
    if isinstance(obj, list):
        return [_sanitize_empty_layer_nans(v, parent_key) for v in obj]
    return obj


def _check_no_nans(obj: Any, path: str = "root") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_no_nans(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_no_nans(v, f"{path}[{i}]"))
    return bad


def _check_text_hygiene(text: str) -> dict[str, int]:
    return {
        "em_dash_count": text.count("\u2014"),
        "operatorname_count": text.count("\\operatorname"),
        "abs_windows_path_count": len(re.findall(r"[A-Za-z]:\\Users\\", text)),
        "abs_posix_user_path_count": len(re.findall(r"/Users/|/home/", text)),
    }


def stage_report(args: argparse.Namespace) -> None:
    print("[r2-p1 report] Aggregating Blocks 1, 2, and 3 into summary.json, summary.csv, R2_VERIFY_P1_REPORT.md...", flush=True)
    b1 = json.loads((OUT_DIR / "block1_c2.json").read_text(encoding="utf-8"))
    b2 = json.loads((OUT_DIR / "block2_c3_b1.json").read_text(encoding="utf-8"))
    b3 = json.loads((OUT_DIR / "block3_h1.json").read_text(encoding="utf-8"))

    csv_rows: list[dict[str, Any]] = []

    def _add_csv(block: str, group: str, metric: str, mean: Any, sd: Any, extra: str = "") -> None:
        csv_rows.append({
            "block": block,
            "group": group,
            "metric": metric,
            "mean": mean,
            "sd_ddof1": sd,
            "extra": extra,
        })

    # Populate Block 1 CSV rows
    b1_table_metrics = [
        ("uniform_archive_dinov2_effective_rank", "Archive DINOv2 eRank", 2),
        ("uniform_archive_dinov2_koleo_entropy", "Archive DINOv2 KoLeo", 3),
        ("dinov2_vendi", "Final DINOv2 Vendi", 2),
        ("dinov2_effective_rank", "Final DINOv2 eRank", 2),
        ("dinov2_koleo_entropy", "Final DINOv2 KoLeo", 3),
        ("dinov2_pairwise_cos_dist", "Final DINOv2 CosDist", 4),
        ("mean_revisit_rate_lag10", "Native Revisit (lag10)", 4),
        ("uniform_dinov2_mean_revisit_rate_lag10", "Uniform DINOv2 Revisit (lag10)", 4),
        ("final_mean_jitter_var", "Final 2-View Jitter Var", 5),
        ("final_mean_hidden_nodes", "Final Hidden Nodes", 2),
        ("final_mean_conns", "Final Enabled Conns", 2),
        ("wall_time_s", "Wall Time (s)", 1),
    ]
    for arm_key in ("rff_blr_fresh_matched", "option_b_matched", "baseline_a_matched", "rff_blr_prefix_ref"):
        for mk, mlabel, _dec in b1_table_metrics:
            d = b1["arms"][arm_key][mk]
            _add_csv("Block1_C2", arm_key, mlabel, d["mean"], d["std"], f"n={d['n']}")

    # Populate Block 2 CSV rows
    b2_dense_metrics = [
        ("total_hidden_neurons", "Structural Hidden Neurons (B1)", 2),
        ("all_slot_total_hidden_neurons", "All-Slot Hidden Neurons", 2),
        ("num_structural_novel", "Structural Novel Neurons", 2),
        ("num_novel_maps", "Empirical Novel Maps", 2),
        ("novel_map_fraction", "Novel Map Fraction", 3),
        ("raw_hidden_sym_energy", "Raw Hidden Sym Energy (B1)", 3),
        ("all_slot_raw_hidden_sym_energy", "All-Slot Raw Hidden Sym Energy", 3),
        ("raw_active_hidden_sym_energy", "Raw Active Hidden Sym Energy (B1)", 3),
        ("pca_active_hidden_sym_energy", "PCA Hidden Sym Energy (B1)", 3),
        ("pca_pc1_mean_pct", "PCA PC1 Variance (%)", 1),
        ("col_mid_sweep_jitter", "Col Sweep Jitter", 5),
        ("col_path_straightness", "Col Path Straightness", 3),
        ("forget_held_out_mse", "Dense Held-Out Forgetting MSE (lr=3e-3)", 5),
        ("forget_dinov2_cosine_drift", "Dense DINOv2 Cosine Drift (lr=3e-3)", 4),
        ("forget_in_mask_mse_final", "Dense In-Mask Final MSE (lr=3e-3)", 5),
    ]
    for ck in ("layerized_efe", "layerized_sgd", "relu_mlp"):
        for mk, mlabel, _dec in b2_dense_metrics:
            d = b2["aggregate_dense"][ck][mk]
            _add_csv("Block2_C3_B1_Dense", ck, mlabel, d["mean"], d["std"], f"n={d['n']}")
        if ck != "layerized_efe":
            d = b2["aggregate_dense"][ck]["psnr"]
            _add_csv("Block2_C3_B1_Dense", ck, "Twin PSNR (dB)", d["mean"], d["std"], f"n={d['n']}")

    sp = b2["aggregate_sparse"]
    for mk, mlabel in (
        ("sgd_twin_psnr", "Sparse SGD Twin PSNR (dB)"),
        ("efe_held_out_mse", "Sparse EFE Held-Out MSE (lr=3e-3)"),
        ("sgd_held_out_mse", "Sparse SGD Held-Out MSE (lr=3e-3)"),
        ("efe_dinov2_drift", "Sparse EFE DINOv2 Drift (lr=3e-3)"),
        ("sgd_dinov2_drift", "Sparse SGD DINOv2 Drift (lr=3e-3)"),
        ("efe_in_mask_mse_final", "Sparse EFE In-Mask MSE (lr=3e-3)"),
        ("sgd_in_mask_mse_final", "Sparse SGD In-Mask MSE (lr=3e-3)"),
    ):
        _add_csv("Block2_C3_Sparse", "sparse_dag", mlabel, sp[mk]["mean"], sp[mk]["std"], f"n={sp[mk]['n']}")

    # Populate Block 3 CSV rows
    for row in b3["checkpoints"]:
        n_v = row["N"]
        _add_csv("Block3_H1", f"N={n_v}", "Real DINOv2 eRank", row["real_dinov2_erank"], 0.0, "")
        _add_csv("Block3_H1", f"N={n_v}", "RFF-BLR Novel EpiVar", row["rff_blr_p1024"]["novel_epi_var_mean"], row["rff_blr_p1024"]["novel_epi_var_sd"], f"ratio={row['rff_blr_p1024']['novel_to_seen_ratio']:.3f}")
        _add_csv("Block3_H1", f"N={n_v}", "RFF-BLR Near EpiVar", row["rff_blr_p1024"]["near_epi_var_mean"], row["rff_blr_p1024"]["near_epi_var_sd"], f"cos={row['query_mean_max_cos']['near']:.4f}")
        _add_csv("Block3_H1", f"N={n_v}", "RFF-BLR Seen EpiVar", row["rff_blr_p1024"]["seen_epi_var_mean"], row["rff_blr_p1024"]["seen_epi_var_sd"], "")
        _add_csv("Block3_H1", f"N={n_v}", "Exact GP Novel EpiVar", row["exact_kernel_gp"]["novel_epi_var_mean"], row["exact_kernel_gp"]["novel_epi_var_sd"], f"ratio={row['exact_kernel_gp']['novel_to_seen_ratio']:.3f}")
        _add_csv("Block3_H1", f"N={n_v}", "Exact GP Near EpiVar", row["exact_kernel_gp"]["near_epi_var_mean"], row["exact_kernel_gp"]["near_epi_var_sd"], f"cos={row['query_mean_max_cos']['near']:.4f}")
        _add_csv("Block3_H1", f"N={n_v}", "Exact GP Seen EpiVar", row["exact_kernel_gp"]["seen_epi_var_mean"], row["exact_kernel_gp"]["seen_epi_var_sd"], "")

    # Build Markdown report (strictly 0 em-dashes, 0 \operatorname, 0 local paths)
    lines: list[str] = [
        "# Round-2 Step 2 Verification Report (Paper 1: C2, C3, B1, H1)",
        "",
        "All statistics use unbiased sample SD (`ddof=1`) across seeds and exact two-sided `2^n` paired sign-flip p-values.",
        "",
        "## Block 1 (C2): Fresh Matched-Code 5-Seed Visual EFE RFF-BLR",
        "",
        "Matched 200-gen, N=48, M=12, RGB 112x112 runs on HEAD `dcc2d0f` compared against Wave C post-fix Baseline A and Option B (same `EvolutionRunner`).",
        "",
        "| Metric | EFE RFF-BLR (Fresh Matched) | Option B (Post-Fix) | Baseline A (Post-Fix) | RFF vs OptB p | RFF vs BaseA p | RFF Fresh vs Pre-Fix p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mk, mlabel, dec in b1_table_metrics:
        r_f = b1["arms"]["rff_blr_fresh_matched"][mk]
        o_b = b1["arms"]["option_b_matched"][mk]
        b_a = b1["arms"]["baseline_a_matched"][mk]
        p_ob = b1["paired"]["rff_fresh_vs_option_b"][mk]["p_two"]
        p_ba = b1["paired"]["rff_fresh_vs_baseline_a"][mk]["p_two"]
        p_pre = b1["paired"]["rff_fresh_vs_rff_prefix"][mk]["p_two"]
        lines.append(
            f"| {mlabel} | {_fmt_pm(r_f['mean'], r_f['std'], dec)} | "
            f"{_fmt_pm(o_b['mean'], o_b['std'], dec)} | {_fmt_pm(b_a['mean'], b_a['std'], dec)} | "
            f"{p_ob:.4f} | {p_ba:.4f} | {p_pre:.4f} |"
        )

    lines.extend([
        "",
        "## Block 2 (C3 + B1): Fresh Matched-LR (3e-3) & Matched-Horizon (gen_0149.pt) UFR+X + Structural-Only B1",
        "",
        "Zero pre-fix cached twins. Both Dense UFR+X and Sparse-DAG UFR forgetting were executed at identical `FORGET_LR = 3e-3` (`150` Adam steps, `right_half` `warm_shift`).",
        "",
        "### Dense Layerized UFR+X and Structural-Only B1 Metrics (3 Seeds: 42, 137, 256)",
        "",
        "| Metric | Layerized EFE | Layerized Dense SGD | Dense ReLU MLP |",
        "| --- | --- | --- | --- |",
    ])
    lines.append(
        f"| Twin PSNR (dB) | exact (max_diff < 1e-5) | "
        f"{_fmt_pm(b2['aggregate_dense']['layerized_sgd']['psnr']['mean'], b2['aggregate_dense']['layerized_sgd']['psnr']['std'], 2)} | "
        f"{_fmt_pm(b2['aggregate_dense']['relu_mlp']['psnr']['mean'], b2['aggregate_dense']['relu_mlp']['psnr']['std'], 2)} |"
    )
    for mk, mlabel, dec in b2_dense_metrics:
        e_d = b2["aggregate_dense"]["layerized_efe"][mk]
        s_d = b2["aggregate_dense"]["layerized_sgd"][mk]
        r_d = b2["aggregate_dense"]["relu_mlp"][mk]
        lines.append(
            f"| {mlabel} | {_fmt_pm(e_d['mean'], e_d['std'], dec)} | "
            f"{_fmt_pm(s_d['mean'], s_d['std'], dec)} | {_fmt_pm(r_d['mean'], r_d['std'], dec)} |"
        )

    lines.extend([
        "",
        f"Dense UFR/FER Held-Out MSE ratio (EFE / Dense SGD): `{b2['aggregate_dense']['ufr_over_fer_dense_mse_ratio']:.2f}x` "
        f"(paired p={b2['paired']['dense_efe_vs_sgd_forget_mse']['p_two']:.4f}); "
        f"EFE / ReLU MLP: `{b2['aggregate_dense']['ufr_over_relu_dense_mse_ratio']:.2f}x` "
        f"(paired p={b2['paired']['dense_efe_vs_relu_forget_mse']['p_two']:.4f}).",
        "",
        "### Sparse-DAG UFR Forgetting at Matched LR = 3e-3 (3 Seeds: 42, 137, 256)",
        "",
        "| Seed | Sparse SGD Twin PSNR (dB) | EFE Held-Out MSE | SGD Held-Out MSE | EFE DINOv2 Drift | SGD DINOv2 Drift | EFE In-Mask MSE | SGD In-Mask MSE |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for s in SEEDS3:
        sd_sp = b2["per_seed"][str(s)]["sparse_dag"]
        lines.append(
            f"| {s} | {sd_sp['sgd_twin_psnr']:.2f} | "
            f"{sd_sp['efe_forgetting']['held_out_mse']:.5f} | {sd_sp['sgd_forgetting']['held_out_mse']:.5f} | "
            f"{sd_sp['efe_forgetting']['dinov2_cosine_drift']:.4f} | {sd_sp['sgd_forgetting']['dinov2_cosine_drift']:.4f} | "
            f"{sd_sp['efe_forgetting']['in_mask_mse_final']:.5f} | {sd_sp['sgd_forgetting']['in_mask_mse_final']:.5f} |"
        )
    lines.append(
        f"| Mean +/- SD | {_fmt_pm(sp['sgd_twin_psnr']['mean'], sp['sgd_twin_psnr']['std'], 2)} | "
        f"{_fmt_pm(sp['efe_held_out_mse']['mean'], sp['efe_held_out_mse']['std'], 5)} | "
        f"{_fmt_pm(sp['sgd_held_out_mse']['mean'], sp['sgd_held_out_mse']['std'], 5)} | "
        f"{_fmt_pm(sp['efe_dinov2_drift']['mean'], sp['efe_dinov2_drift']['std'], 4)} | "
        f"{_fmt_pm(sp['sgd_dinov2_drift']['mean'], sp['sgd_dinov2_drift']['std'], 4)} | "
        f"{_fmt_pm(sp['efe_in_mask_mse_final']['mean'], sp['efe_in_mask_mse_final']['std'], 5)} | "
        f"{_fmt_pm(sp['sgd_in_mask_mse_final']['mean'], sp['sgd_in_mask_mse_final']['std'], 5)} |"
    )
    lines.extend([
        "",
        f"Sparse-DAG UFR/FER Held-Out MSE ratio (EFE / Sparse SGD at lr=3e-3): `{sp['ufr_over_fer_mse_ratio']:.2f}x` "
        f"(paired p={b2['paired']['sparse_efe_vs_sgd_forget_mse']['p_two']:.4f}).",
        "",
        "## Block 3 (H1): Real DINOv2 CPPN Novel-vs-Seen Epistemic Variance Audit",
        "",
        "Real 2,400-winner DINOv2 CPPN embedding sequence (Block 1 Seed 42) with held-out novel and near (cos ~ 0.97) real CPPN embeddings from Seeds 137, 256, 512, 1024.",
        "",
        "| N | Real eRank | Novel cos | Near cos | RFF Novel Var | RFF Near Var | RFF Seen Var | RFF Nov/Seen | GP Novel Var | GP Near Var | GP Seen Var | GP Nov/Seen | RFF/GP Nov |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for row in b3["checkpoints"]:
        rf = row["rff_blr_p1024"]
        gp = row["exact_kernel_gp"]
        cp = row["compression_vs_exact_gp"]
        mc = row["query_mean_max_cos"]
        lines.append(
            f"| {row['N']} | {row['real_dinov2_erank']:.2f} | {mc['novel']:.3f} | {mc['near']:.3f} | "
            f"{rf['novel_epi_var_mean']:.4f} | {rf['near_epi_var_mean']:.4f} | {rf['seen_epi_var_mean']:.4f} | {rf['novel_to_seen_ratio']:.2f}x | "
            f"{gp['novel_epi_var_mean']:.4f} | {gp['near_epi_var_mean']:.4f} | {gp['seen_epi_var_mean']:.4f} | {gp['novel_to_seen_ratio']:.2f}x | "
            f"{cp['novel_var_rff_over_gp']:.3f} |"
        )

    md_text = "\n".join(lines) + "\n"

    summary_payload = _sanitize_empty_layer_nans({
        "experiment": "round2_step2_paper1_verification",
        "ddof": 1,
        "block1_c2": b1,
        "block2_c3_b1": b2,
        "block3_h1": b3,
    })
    nan_paths = _check_no_nans(summary_payload)
    json_text = json.dumps(summary_payload, indent=2, allow_nan=False)
    hygiene = {
        "nan_count": len(nan_paths),
        "nan_paths": nan_paths,
        "json_hygiene": _check_text_hygiene(json_text),
        "md_hygiene": _check_text_hygiene(md_text),
    }
    summary_payload["hygiene"] = hygiene
    json_text = json.dumps(summary_payload, indent=2, allow_nan=False)

    (OUT_DIR / "summary.json").write_text(json_text, encoding="utf-8")
    with (OUT_DIR / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["block", "group", "metric", "mean", "sd_ddof1", "extra"])
        writer.writeheader()
        writer.writerows(csv_rows)
    (OUT_DIR / "R2_VERIFY_P1_REPORT.md").write_text(md_text, encoding="utf-8")

    print(
        f"[r2-p1 report] Saved summary.json, summary.csv, R2_VERIFY_P1_REPORT.md | "
        f"hygiene: nans={hygiene['nan_count']}, md={hygiene['md_hygiene']}, json={hygiene['json_hygiene']}",
        flush=True,
    )
    if hygiene["nan_count"] > 0:
        raise RuntimeError(f"Hygiene check failed: NaNs detected at {nan_paths[:10]}")
    for label, h in (("md", hygiene["md_hygiene"]), ("json", hygiene["json_hygiene"])):
        if any(v > 0 for v in h.values()):
            raise RuntimeError(f"Hygiene check failed ({label}): {h}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-2 Step 2 Paper 1 verification.")
    parser.add_argument(
        "--stage",
        choices=("all", "block1", "block2", "block3", "report"),
        default="all",
    )
    parser.add_argument("--num-threads", type=int, default=6)
    parser.add_argument(
        "--ablation-runs-dir",
        type=str,
        default=None,
        help="Block 3 only: repo-relative runs folder of a Table 1 ablation (e.g. outputs/paper1/ablations_5seed/runs) "
        "instead of block 1's outputs/paper1/r2_verify_p1/ablations/runs.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Repo-relative output folder (default outputs/paper1/r2_verify_p1).")
    args = parser.parse_args()

    global OUT_DIR
    if args.output_dir:
        OUT_DIR = REPO_ROOT / args.output_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "block1"):
        stage_block1(args)
    if args.stage in ("all", "block2"):
        stage_block2(args)
    if args.stage in ("all", "block3"):
        stage_block3(args)
    if args.stage in ("all", "report"):
        stage_report(args)


if __name__ == "__main__":
    main()

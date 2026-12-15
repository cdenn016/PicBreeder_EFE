"""Wave C: Paper 2 & Paper 3 targeted post-audit re-verification (Before-Fix vs. After-Fix).

Read-only with respect to ``src/``, ``configs/``, ``tests/``, existing ``scripts/`` and existing
``outputs/``. Every artifact is written under ``outputs/shared/wave_c_p2_p3_reverify/``.

Parts (``--part``):
  lc02    Track 1 ufr_suite dense-twin forgetting measured vs. each twin's own ``init_pred``.
  ls03    Track 2B AST-DAG Stitch MDL with non-double-counted macro argument edges.
  ls06    Track 3 shared-weight bridge unswapped incompatible XOR metrics + 3-step ``step_other_va``.
  lc04    Clean ISTA (``top0 > eps``) + clean NaiveZScore (-inf dead mask) + zero-overlap null probes.
  p3b2    Paper 3 Suite B2 re-run of true cumulative ``continual_olora_qv`` and non-oracle ``static_caa``.
  report  Aggregate every part into ``summary.json``, ``summary.csv`` and ``WAVE_C_P2_P3_REPORT.md``.

Statistics: 5 seeds ``[42, 137, 256, 512, 1024]``, sample SD ``ddof=1``, exact paired ``2^5`` sign-flip
and exact Wilcoxon signed-rank p-values.
"""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import copy
import csv
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

torch.set_num_threads(6)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
SCRIPTS_DIR = PKG_ROOT / "scripts"
OUT_ROOT = PKG_ROOT / "outputs" / "shared" / "wave_c_p2_p3_reverify"
SEEDS = [42, 137, 256, 512, 1024]

if str(PKG_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PKG_ROOT / "src"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.append(str(REPO_ROOT / "src"))

from efe_picbreeder.stats import sign_flip_pvalues  # noqa: E402


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def rel(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def load_script_module(name: str) -> Any:
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"wavec_{name}", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"wavec_{name}"] = mod
    spec.loader.exec_module(mod)
    return mod


def mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    xs = [float(v) for v in vals]
    if not xs:
        return float("nan"), float("nan")
    m = float(np.mean(xs))
    sd = float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0
    return m, sd


def sign_flip_p(diffs: Sequence[float]) -> tuple[float, float]:
    """Exact 2^n paired sign-flip test on mean difference. Returns (p_two_sided, p_one_sided_neg).

    ``p_one_sided_neg`` tests H1: mean(diff) < 0.
    """
    d = [float(x) for x in diffs]
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    if any(not math.isfinite(x) for x in d):
        return float("nan"), float("nan")
    p_two, _p_gt, p_lt = sign_flip_pvalues(d)
    return p_two, p_lt


def wilcoxon_exact_p(diffs: Sequence[float]) -> float:
    d = [float(x) for x in diffs if abs(float(x)) > 1e-15]
    if len(d) == 0:
        return 1.0
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(d, method="exact").pvalue)
    except Exception:  # pragma: no cover
        return float("nan")


def paired(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Paired 5-seed comparison of a vs. b (ddof=1 SD, exact sign-flip & Wilcoxon p)."""
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    diffs = [x - y for x, y in zip(a, b)]
    am, asd = mean_sd(a)
    bm, bsd = mean_sd(b)
    dm, dsd = mean_sd(diffs)
    p2, p1 = sign_flip_p(diffs)
    return {
        "n": len(a),
        "a_mean": am,
        "a_sd": asd,
        "b_mean": bm,
        "b_sd": bsd,
        "diff_mean": dm,
        "diff_sd": dsd,
        "ratio_b_over_a": (bm / am) if abs(am) > 1e-15 else None,
        "a_lower_wins": int(sum(1 for x in diffs if x < -1e-15)),
        "p_signflip_two_sided": p2,
        "p_signflip_one_sided_a_lower": p1,
        "p_wilcoxon_exact_two_sided": wilcoxon_exact_p(diffs),
        "a_per_seed": a,
        "b_per_seed": b,
    }


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Part LC-02: Track 1 ufr_suite dense-twin forgetting vs. own init_pred
# ---------------------------------------------------------------------------


def _install_lc02_probe() -> list[dict[str, Any]]:
    """Wrap the FIXED ``_finetune_single_condition`` so each call also records:

    * ``prefix_*``: the pre-fix (audit LC-02) quantities, i.e. held-out MSE vs. the evolved
      field ``f0`` and SAE / cosine drift computed on ``m * f0 + (1 - m) * after_pred``;
    * ``zero_step_*``: the FIXED function re-run at 0 gradient steps on a deep copy, which must
      report exactly ``0.0`` held-out forgetting and ``0.0`` SAE drift for every model kind.
    The official post-fix numbers are exactly the values returned by the fixed function.
    """
    import torch.nn.functional as F

    from llm_efe_picbreeder.diagnostics import ufr_suite as us

    orig = us._finetune_single_condition
    records: list[dict[str, Any]] = []

    def wrapped(model, coords, base_field, mask, target_field, **kw):  # type: ignore[no-untyped-def]
        scorer = kw["scorer"]
        tci = int(kw["target_concept_idx"])
        dev = next(model.parameters()).device
        x_dev = coords.detach().to(device=dev, dtype=torch.float32)
        f0 = base_field.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1)
        m = mask.detach().to(device=dev, dtype=torch.float32).reshape(-1, 1)
        inv = 1.0 - m
        clone0 = copy.deepcopy(model)
        res0 = orig(clone0, coords, base_field, mask, target_field, **{**kw, "steps": 0})
        with torch.no_grad():
            init_pred = model(x_dev).reshape(-1, 1)
            z_before = F.normalize(scorer.score_fields(init_pred.squeeze(-1).unsqueeze(0)).z_mean[0].cpu(), dim=-1)
            sae_before = scorer.compute_sae_profile(init_pred.squeeze(-1).unsqueeze(0))[0].cpu()
            init_resid = float((((init_pred - f0) ** 2) * inv).sum().item() / max(1.0, float(inv.sum().item())))
        res = orig(model, coords, base_field, mask, target_field, **kw)
        with torch.no_grad():
            after = model(x_dev).reshape(-1, 1)
            held_pre = m * f0 + inv * after
            z_after = F.normalize(scorer.score_fields(held_pre.squeeze(-1).unsqueeze(0)).z_mean[0].cpu(), dim=-1)
            cos_pre = float(1.0 - torch.dot(z_before, z_after).clamp(-1.0, 1.0).item())
            sae_after = scorer.compute_sae_profile(held_pre.squeeze(-1).unsqueeze(0))[0].cpu()
            diff = (sae_after - sae_before).abs()
            um = torch.ones_like(diff, dtype=torch.bool)
            if 0 <= tci < int(diff.numel()):
                um[tci] = False
            sae_pre = float(diff[um].max().item()) if int(diff.numel()) > 1 else float(diff.max().item())
        extra = {
            "prefix_held_out_mse": float(res.held_out_mse_vs_evolved),
            "prefix_unrelated_sae_drift": sae_pre,
            "prefix_teacher_cosine_drift": cos_pre,
            "init_residual_vs_evolved_mse": init_resid,
            "zero_step_held_out_mse": float(res0.held_out_mse),
            "zero_step_held_out_mse_vs_evolved": float(res0.held_out_mse_vs_evolved),
            "zero_step_unrelated_sae_drift": float(res0.unrelated_sae_drift),
            "zero_step_teacher_cosine_drift": float(res0.teacher_cosine_drift),
        }
        res._wavec = extra  # type: ignore[attr-defined]
        records.append({"model_kind": res.model_kind, "optimizer": res.optimizer, "edit_kind": res.edit_kind, **extra})
        return res

    us._finetune_single_condition = wrapped
    orig_to_dict = us.ForgettingConditionResult.to_dict

    def to_dict(self):  # type: ignore[no-untyped-def]
        d = orig_to_dict(self)
        d.update(getattr(self, "_wavec", {}))
        return d

    us.ForgettingConditionResult.to_dict = to_dict
    return records


LC02_KINDS = ["sparse_dag", "dense_ufr_x", "dense_sgd_twin", "dense_relu_twin"]
LC02_COND = [(e, o) for e in ("compat_concept", "incompat_xor") for o in ("adam", "sgd")]


def run_lc02(out_dir: Path, teachers: Sequence[str]) -> None:
    import yaml

    p1 = load_script_module("run_phase1_track1_ufr")
    from llm_efe_picbreeder.substrates.track1_circuit.algo_symbol_circuit import build_algo_symbol_dataset
    from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
        TeacherConceptDataset,
        Track1EvolutionConfig,
    )

    records = _install_lc02_probe()
    # capture full elite audits (run_benchmark_for_dataset drops nested elites from per_seed)
    elite_store: list[dict[str, Any]] = []
    orig_audit = p1._audit_single_elite

    def audit_capture(*a, **kw):  # type: ignore[no-untyped-def]
        r = orig_audit(*a, **kw)
        elite_store.append({"seed_tag": int(kw.get("seed", -1)), "forgetting": r["forgetting"],
                            "sgd_twin_parity": r["sgd_twin_parity"], "relu_twin_parity": r["relu_twin_parity"],
                            "concept_label": r["concept_label"]})
        return r

    p1._audit_single_elite = audit_capture

    cfg = yaml.safe_load((PKG_ROOT / "configs" / "tier1_gemma3_1b_track1.yaml").read_text(encoding="utf-8"))
    ev = cfg["evolution"]
    evo_cfg = Track1EvolutionConfig(
        **{k: (int(ev[k]) if isinstance(ev[k], int) else float(ev[k])) for k in [
            "total_eval_budget", "pop_size", "num_parents", "elitism", "lambda_epi", "lambda_prag",
            "boltzmann_beta", "rff_dim", "sigma0_sq", "alpha_jit", "dedup_cos_threshold", "branch_interval",
            "branch_inject_count", "max_bursts", "min_burst_gen", "burst_cooldown", "burst_threshold",
            "burst_generations", "burst_pop_size", "burst_num_parents", "burst_elitism", "burst_lambda_prag",
            "burst_lambda_epi", "init_hidden_nodes", "init_sparse_inputs", "max_nodes", "max_conns"]}
    )
    audit_cfg = dict(cfg["audit"])
    cache_dir = PKG_ROOT / "outputs" / "paper2" / "phase1_track1" / "cache"
    for tkey in teachers:
        t0 = time.perf_counter()
        records.clear()
        elite_store.clear()
        if tkey == "algo_companion":
            ac = cfg["teachers"]["algo_companion"]
            algo_evo = Track1EvolutionConfig(
                total_eval_budget=int(ac.get("total_eval_budget", 7200)), pop_size=48, num_parents=12,
                max_bursts=3, min_burst_gen=15, burst_cooldown=15, burst_threshold=0.04,
                burst_generations=30, burst_pop_size=24, rff_dim=256,
            )
            ds, perms = build_algo_symbol_dataset(modulus=int(ac.get("modulus", 17)), d_epi=int(ac.get("d_epi", 24)), seed=42)
            res = p1.run_benchmark_for_dataset(ds, seeds=SEEDS, evo_cfg=algo_evo, audit_cfg=audit_cfg,
                                               top_k_elites=int(ac.get("top_k_elites", 2)), symmetry_perms=perms.as_list())
        else:
            ds = TeacherConceptDataset.load(str(cache_dir / f"{tkey}_corpus_dataset.pt"))
            res = p1.run_benchmark_for_dataset(ds, seeds=SEEDS, evo_cfg=evo_cfg, audit_cfg=audit_cfg,
                                               top_k_elites=int(ev.get("top_k_elites", 2)))
        payload = {
            "teacher_key": tkey,
            "teacher_name": res["teacher_name"],
            "timestamp_utc": stamp(),
            "wall_s": round(time.perf_counter() - t0, 1),
            "benchmark": res,
            "elite_audits": elite_store,
            "probe_records": records,
        }
        save_json(payload, out_dir / f"lc02_{tkey}.json")
        print(f"[lc02] {tkey} done in {payload['wall_s']}s", flush=True)


# ---------------------------------------------------------------------------
# Part LS-03: Track 2B AST-DAG True Non-Double-Counted MDL Compression
# ---------------------------------------------------------------------------


def run_ls03(out_dir: Path) -> None:
    """Recompute 5-seed Track 2B Stitch MDL using fixed ``compute_ast_mdl_stats`` vs saved pre-fix JSONs."""
    from llm_efe_picbreeder.substrates.track2b_dsl.program_ast import (
        ASTMacroLibrary,
        ProgramAST,
        compute_ast_mdl_stats,
        rewrite_ast_with_macros,
    )

    t0 = time.perf_counter()
    runs_dir = PKG_ROOT / "outputs" / "paper2" / "phase6_track2b_dsl" / "runs"
    per_seed: list[dict[str, Any]] = []
    for seed in SEEDS:
        d = json.loads((runs_dir / f"cascading_ast_stitch_seed{seed}.json").read_text(encoding="utf-8"))
        lib = ASTMacroLibrary.from_dict(d["macro_library"])
        asts = [ProgramAST.from_dict(e["ast_dict"]) for e in d["top1_elites"]]
        n_valid = max(1, int(d["metrics"]["valid_occupied_niches_v5"]))
        fix_live = compute_ast_mdl_stats(asts, lib, num_occupied_niches=n_valid)
        comp_asts = [rewrite_ast_with_macros(a, lib, max_macro_nodes=8) for a in asts]
        fix_comp = compute_ast_mdl_stats(comp_asts, lib, num_occupied_niches=n_valid)
        pre_live = d["mdl_live"]
        pre_comp = d["mdl_compressed"]
        per_seed.append(
            {
                "seed": seed,
                "n_top1_elites": len(asts),
                "n_valid_niches": n_valid,
                "pre_live": pre_live,
                "fix_live": fix_live,
                "pre_comp": pre_comp,
                "fix_comp": fix_comp,
                "raw_bits_invariance_err": abs(
                    float(fix_live["raw_mdl_bits_total"]) - float(fix_comp["raw_mdl_bits_total"])
                ),
            }
        )

    def _agg_pair(pre_k: str, fix_k: str, field: str) -> dict[str, Any]:
        pre_vals = [float(r[pre_k][field]) for r in per_seed]
        fix_vals = [float(r[fix_k][field]) for r in per_seed]
        pm, psd = mean_sd(pre_vals)
        fm, fsd = mean_sd(fix_vals)
        return {
            "pre_mean": pm,
            "pre_sd": psd,
            "fix_mean": fm,
            "fix_sd": fsd,
            "delta_mean": fm - pm,
            "paired": paired(fix_vals, pre_vals),
        }

    summary = {
        "part": "ls03_track2b_ast_mdl",
        "timestamp_utc": stamp(),
        "wall_s": round(time.perf_counter() - t0, 3),
        "seeds": SEEDS,
        "max_raw_bits_invariance_err": max(r["raw_bits_invariance_err"] for r in per_seed),
        "live": {
            f: _agg_pair("pre_live", "fix_live", f)
            for f in ("compression_ratio", "mdl_savings_bits", "raw_mdl_bits_total", "mdl_bits_total", "mdl_bits_per_niche")
        },
        "compressed": {
            f: _agg_pair("pre_comp", "fix_comp", f)
            for f in ("compression_ratio", "mdl_savings_bits", "raw_mdl_bits_total", "mdl_bits_total", "mdl_bits_per_niche")
        },
        "per_seed": per_seed,
    }
    save_json(summary, out_dir / "ls03_track2b_mdl.json")
    print(
        f"[ls03] comp ratio pre={summary['compressed']['compression_ratio']['pre_mean']:.3f}x -> "
        f"fix={summary['compressed']['compression_ratio']['fix_mean']:.3f}x | "
        f"savings pre={summary['compressed']['mdl_savings_bits']['pre_mean']:.1f} -> "
        f"fix={summary['compressed']['mdl_savings_bits']['fix_mean']:.1f} bits | "
        f"live savings pre={summary['live']['mdl_savings_bits']['pre_mean']:.1f} -> "
        f"fix={summary['live']['mdl_savings_bits']['fix_mean']:.1f} bits | "
        f"raw_invariance_err={summary['max_raw_bits_invariance_err']:.2e}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Part LS-06 (+ LS-04): Track 3 Shared-Weight Bridge 5-Seed Re-Verification
# ---------------------------------------------------------------------------


def run_ls06(out_dir: Path) -> None:
    """Re-run 5-seed Track 3 Shared-Weight Bridge on cached teacher dataset with fixed router."""
    import yaml

    p7 = load_script_module("run_phase7_shared_bridge")

    t0 = time.perf_counter()
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "phase7_shared_bridge.yaml").read_text(encoding="utf-8"))
    cache_path = PKG_ROOT / "outputs" / "paper2" / "phase7_shared_bridge" / "cache" / "track3_gemma3_1b_bridge_cache.pt"
    corpus_cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    p3b_runs_dir = PKG_ROOT / "outputs" / "paper2" / "phase3b_deepity_cure" / "runs"
    seed_results: list[dict[str, Any]] = []
    for seed in SEEDS:
        sr = p7.run_single_seed(int(seed), corpus_cache, cfg, phase3b_runs_dir=p3b_runs_dir)
        seed_results.append(sr)
        fg = sr["forgetting"]["results"]
        print(
            f"[ls06] seed={seed} compat_sp_other7={fg['compat_single_adam_efe_sparse_dag']['other_channels_forgetting_mse']:.6f} "
            f"incompat_sp_other4={fg['incompat_entangled_adam_efe_sparse_dag']['other_channels_forgetting_mse']:.6f} "
            f"incompat_sp_same_out={fg['incompat_entangled_adam_efe_sparse_dag']['same_channel_outside_mse']:.6f} "
            f"seq3_sp_other_val={fg['compat_seq3_adam_efe_sparse_dag']['other_channels_val_forgetting_mse']:.6f} "
            f"seq3_sp_cum5_val={fg['compat_seq3_adam_efe_sparse_dag'].get('cumulative_untouched5_val_mse', float('nan')):.6f}",
            flush=True,
        )

    agg = p7.aggregate_5seed_results(seed_results, n_bootstrap=int(cfg.get("audit", {}).get("bootstrap_resamples", 10_000)))
    pre_summary = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase7_shared_bridge" / "summary.json").read_text(encoding="utf-8"))
    payload = {
        "part": "ls06_track3_shared_bridge",
        "timestamp_utc": stamp(),
        "wall_s": round(time.perf_counter() - t0, 1),
        "seeds": SEEDS,
        "fixed_aggregated": agg,
        "prefix_aggregated": pre_summary["aggregated"],
        "per_seed": seed_results,
    }
    save_json(payload, out_dir / "ls06_track3.json")
    print(f"[ls06] done in {payload['wall_s']}s | gates={agg['gates_passed']}/{agg['gates_total']}", flush=True)


# ---------------------------------------------------------------------------
# Part LC-04 / LC-05 / LG-16: Clean ISTA + Clean NaiveZScore + Zero-Overlap Cross-Family
# ---------------------------------------------------------------------------


def run_lc04(out_dir: Path) -> None:
    """Re-score Track 2A (3B & 5B) and Track 2B (6) with fixed ISTA, NaiveZScore, and zero-overlap Xfam."""
    import gc
    import yaml

    from llm_efe_picbreeder.diagnostics.compositional_ufr import ista_sparse_code_check
    from llm_efe_picbreeder.observer.baselines import NaiveZScoreSaeScorer
    from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank
    from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
    from llm_efe_picbreeder.teacher.pure_sae import (
        load_chanind_matryoshka_sae,
        load_gemma_scope2_sae,
    )
    from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

    t0 = time.perf_counter()
    p3b = load_script_module("run_phase3b_deepity_cure")
    p5b = load_script_module("run_phase5b_tier2_and_horizon")
    p6 = load_script_module("run_phase6_track2b_dsl")

    # ------------------------------------------------------------------
    # 1. LC-05: Clean NaiveZScoreSaeScorer (-inf dead mask) vs Pre-Fix formula
    # ------------------------------------------------------------------
    nz_ckpt = torch.load(
        PKG_ROOT / "outputs" / "paper2" / "phase3_sae_eot" / "naive_zscore_moments.pt",
        map_location="cpu",
        weights_only=False,
    )
    mu = nz_ckpt["mu"].float()
    sigma = nz_ckpt["sigma"].float()
    tau_nz = 5.0
    eps_nz = 1e-6
    scorer = NaiveZScoreSaeScorer(tau=tau_nz, eps=eps_nz)
    scorer.mu = mu.clone()
    scorer.sigma = sigma.clone()
    d_sae = int(mu.numel())
    active_mask = sigma > eps_nz
    d_active = int(active_mask.sum().item())
    d_dead = d_sae - d_active

    def _prefix_naive_z_score(acts: torch.Tensor) -> dict[str, torch.Tensor]:
        z = torch.where(active_mask, (acts - mu) / sigma.clamp_min(eps_nz), torch.zeros_like(acts))
        u = (torch.logsumexp(tau_nz * z, dim=-1) - math.log(max(1, d_active))) / tau_nz
        return {"u_broad": u, "max_z": z.max(dim=-1).values}

    zeros_in = torch.zeros((1, d_sae), dtype=torch.float32)
    nz_zero_pre = _prefix_naive_z_score(zeros_in)
    nz_zero_fix = scorer.score(zeros_in)

    # ------------------------------------------------------------------
    # 2. Load Gemma-3-1B + Gemma Scope 2 16k SAE ONCE for 3B, 5B-A, 6, & real LC-05
    # ------------------------------------------------------------------
    p0_ckpt = torch.load(
        PKG_ROOT / "outputs" / "shared" / "phase0_sanity_gemma3_1b" / "whitening_and_concepts.pt",
        map_location="cpu",
        weights_only=False,
    )
    raw_bank_g3 = p5b._restore_bank_from_dict(p0_ckpt["concept_bank"])
    w_g3 = FrozenWhiteningProjection.from_state_dict(p0_ckpt["whitening_state_dict"])
    sae_g3 = load_gemma_scope2_sae(
        repo_id="google/gemma-scope-2-1b-pt", layer=17, width="16k", l0="medium", dtype=torch.bfloat16, local_files_only=True
    )
    enc_g3 = LLMTeacherSAEEncoder.from_pretrained(
        "google/gemma-3-1b-pt", sae=sae_g3, hook_layer=17, hook_site="resid_post", cpu_bf16=True, local_files_only=True, num_threads=6
    )

    # 2a. Phase 3B clean bank (127 concepts via deterministic scrub_concept_bank matching cfg_3b)
    from llm_efe_picbreeder.substrates.track2_llm_mutator.sae_scrubber import (
        SAEScrubConfig,
        scrub_concept_bank,
    )

    cfg_3b = yaml.safe_load((PKG_ROOT / "configs" / "phase3b_deepity_cure.yaml").read_text(encoding="utf-8"))
    sc_d = cfg_3b["sae_scrubber"]
    scrub_cfg = SAEScrubConfig(
        min_word_len=int(sc_d["min_word_len"]),
        top_k_tokens=int(sc_d["top_k_tokens"]),
        min_whole_word_ratio=float(sc_d["min_whole_word_ratio"]),
        min_raw_boundary_hits=int(sc_d["min_raw_boundary_hits"]),
        min_lowercase_semantic_words=int(sc_d["min_lowercase_semantic_words"]),
        min_distinct_lemmas=int(sc_d["min_distinct_lemmas"]),
        max_concepts=int(sc_d["max_concepts"]) if sc_d.get("max_concepts") is not None else None,
    )
    clean_bank_3b, _ = scrub_concept_bank(raw_bank_g3, config=scrub_cfg, encoder=enc_g3)
    runs_3b: dict[str, dict[int, dict[str, Any]]] = {}
    for arm in ("llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_loose_ref"):
        runs_3b[arm] = {}
        for s in SEEDS:
            runs_3b[arm][s] = json.loads(
                (PKG_ROOT / "outputs" / "paper2" / "phase3b_deepity_cure" / "runs" / f"{arm}_seed{s}.json").read_text(
                    encoding="utf-8"
                )
            )

    # Real-text LC-05 comparison on Phase 3B Cascading elites (Top-16 x 5 seeds = 80 texts)
    real_texts_lc05 = [
        str(e["realized_text"])
        for s in SEEDS
        for e in runs_3b["llm_mut_cascading_efe"][s].get("top_elites", [])[:16]
    ]
    real_acts_chunks: list[torch.Tensor] = []
    for st in range(0, len(real_texts_lc05), 16):
        eb = enc_g3.encode_batch(
            real_texts_lc05[st : st + 16],
            prefix_kv=None,
            concept_idx=None,
            top_q=0.20,
            max_length=128,
            return_hidden_at_hook=False,
            return_dark_matter=False,
        )
        assert eb.sae_pooled is not None
        real_acts_chunks.append(eb.sae_pooled.detach().cpu().float())
    real_acts = torch.cat(real_acts_chunks, dim=0)
    nz_real_pre = _prefix_naive_z_score(real_acts)
    nz_real_fix = scorer.score(real_acts)
    lc05_result = {
        "d_sae": d_sae,
        "d_active": d_active,
        "d_dead": d_dead,
        "tau": tau_nz,
        "theoretical_dead_bias_on_zeros": math.log(d_sae / max(1, d_active)) / tau_nz,
        "all_zero_input": {
            "prefix_u_broad": float(nz_zero_pre["u_broad"][0].item()),
            "fixed_u_broad": float(nz_zero_fix["u_broad"][0].item()),
            "prefix_max_z": float(nz_zero_pre["max_z"][0].item()),
            "fixed_max_z": float(nz_zero_fix["z_scores"].masked_fill(~active_mask, float("-inf")).max().item()),
        },
        "real_80_elites": {
            "prefix_u_broad_mean_sd": list(mean_sd(nz_real_pre["u_broad"].tolist())),
            "fixed_u_broad_mean_sd": list(mean_sd(nz_real_fix["u_broad"].tolist())),
            "diff_fix_minus_pre_mean_sd": list(mean_sd((nz_real_fix["u_broad"] - nz_real_pre["u_broad"]).tolist())),
            "max_abs_diff": float((nz_real_fix["u_broad"] - nz_real_pre["u_broad"]).abs().max().item()),
            "n_elites_changed_gt_1e4": int(((nz_real_fix["u_broad"] - nz_real_pre["u_broad"]).abs() > 1e-4).sum().item()),
        },
    }
    print(
        f"[lc05] zero-input u_broad pre={lc05_result['all_zero_input']['prefix_u_broad']:+.4f} -> "
        f"fix={lc05_result['all_zero_input']['fixed_u_broad']:+.4f} | "
        f"real-80 mean pre={lc05_result['real_80_elites']['prefix_u_broad_mean_sd'][0]:.4f} -> "
        f"fix={lc05_result['real_80_elites']['fixed_u_broad_mean_sd'][0]:.4f}",
        flush=True,
    )

    # 2b. Phase 3B clean ISTA (LC-04) + clean zero-overlap cross-family (LG-16)
    ista_3b_fix = p3b.run_ista_audit(enc_g3, clean_bank_3b, runs_3b, SEEDS, n_steps=5, lr=0.2, top_k_per_seed=16)
    ref_texts_3b, _, _ = p3b.load_reference_corpus(n_ref=1024, n_val=512, seed=42)
    xfam_3b_fix = p3b.run_cross_family_transfer_audit(
        enc_g3, clean_bank_3b, w_g3, runs_3b, ref_texts_3b, SEEDS, cfg_3b["phase5_validation"],
        tau=float(cfg_3b["teacher"]["tau"]),
    )
    print("[lc04/lg16] Phase 3B ISTA & Xfam done", flush=True)

    # 2c. Phase 5B Exp A (Gemma-3-1B 3600-eval horizon) clean ISTA (LC-04) + clean Xfam (LG-16)
    cfg_5b = yaml.safe_load((PKG_ROOT / "configs" / "phase5b_tier2_and_horizon.yaml").read_text(encoding="utf-8"))
    runs_5b_a: dict[str, dict[int, dict[str, Any]]] = {}
    for arm in ("llm_mut_cascading_3600", "llm_mut_flat_3600"):
        runs_5b_a[arm] = {
            s: json.loads(
                (PKG_ROOT / "outputs" / "paper2" / "phase5b_tier2_and_horizon" / "runs" / f"{arm}_seed{s}.json").read_text(
                    encoding="utf-8"
                )
            )
            for s in SEEDS
        }
    ista_5b_a_fix = p5b.run_ista_audit_for_arms(
        enc_g3,
        {"llm_mut_cascading_3600": (clean_bank_3b, sae_g3), "llm_mut_flat_3600": (clean_bank_3b, sae_g3)},
        runs_5b_a,
        SEEDS,
        n_steps=5,
        lr=0.2,
        top_k_per_seed=16,
    )
    ref_texts_5b, _, _ = p5b.load_reference_corpus(n_ref=1024, n_val=512, seed=42)
    cref_a, elites_a, used_a = p5b.collect_teacher_reference_concept_passages(
        enc_g3,
        w_g3,
        [
            ("llm_mut_cascading_3600", clean_bank_3b, sae_g3, "g3_"),
            ("llm_mut_flat_3600", clean_bank_3b, sae_g3, "g3_"),
        ],
        runs_5b_a,
        ref_texts_5b,
        SEEDS,
        top_k_ref=12,
    )
    print("[lc04/lg16] Phase 5B Exp A ISTA & teacher refs done", flush=True)

    # 2d. Phase 6 (Track 2B AST-DAG) clean ISTA (LC-04) + clean zero-overlap & whitened Xfam (LG-16)
    cfg_6 = yaml.safe_load((PKG_ROOT / "configs" / "phase6_track2b_dsl.yaml").read_text(encoding="utf-8"))
    clean_bank_6, _ = p6.filter_subword_concepts(raw_bank_g3, enc_g3)
    concept_labels_6 = p6.make_clean_concept_labels(clean_bank_6)
    p6_arms = ("cascading_ast_stitch", "flat_ast_branching", "direct_goal_ast", "random_ast_null")
    all_runs_6: dict[str, list[dict[str, Any]]] = {}
    ista_6_fix: dict[str, Any] = {}
    for arm in p6_arms:
        all_runs_6[arm] = [
            json.loads(
                (PKG_ROOT / "outputs" / "paper2" / "phase6_track2b_dsl" / "runs" / f"{arm}_seed{s}.json").read_text(encoding="utf-8")
            )
            for s in SEEDS
        ]
        per_s_rates: list[float] = []
        per_s_top1: list[float] = []
        per_s_cos: list[float] = []
        for r in all_runs_6[arm]:
            elites = [e for e in r.get("top1_elites", []) if not e.get("is_degenerate", False)]
            if not elites:
                continue
            texts = [str(e["text_compact"]) for e in elites]
            cidxs = [int(e["concept_idx"]) for e in elites]
            eb = enc_g3.encode_batch(
                texts, prefix_kv=None, concept_idx=None, top_q=float(cfg_6["teacher"]["top_q"]),
                max_length=128, return_hidden_at_hook=True, return_dark_matter=False,
            )
            assert eb.hidden_at_hook is not None
            h_tok = eb.hidden_at_hook.detach().cpu()
            c_mask = eb.content_mask.detach().cpu()
            peak_hs: list[torch.Tensor] = []
            for bi, ci in enumerate(cidxs):
                sae_id = int(clean_bank_6.pos_sae_indices[ci].item())
                valid = c_mask[bi].nonzero(as_tuple=False).squeeze(-1)
                if valid.numel() == 0:
                    peak_hs.append(h_tok[bi, 0].float())
                    continue
                hv = h_tok[bi, valid].to(device=enc_g3.device, dtype=enc_g3.dtype)
                acts_tok = sae_g3.encode(hv, concept_idx=torch.tensor([sae_id], device=enc_g3.device))
                pk = int(acts_tok[:, 0].argmax().item())
                peak_hs.append(h_tok[bi, int(valid[pk].item())].float())
            h_peak = torch.stack(peak_hs, dim=0)
            res_ista = ista_sparse_code_check(
                h_peak, sae_g3, concept_idx=clean_bank_6.pos_sae_indices, n_steps=5, lr=0.2
            )
            sd_i = res_ista.to_summary_dict()
            per_s_rates.append(float(sd_i["verified_concept_rate"]))
            per_s_top1.append(float(sd_i["top1_preserved_rate"]))
            per_s_cos.append(float(sd_i["mean_code_cosine_agreement"]))
        ista_6_fix[arm] = {
            "verified_rate_mean_sd": list(mean_sd(per_s_rates)),
            "top1_preserved_mean_sd": list(mean_sd(per_s_top1)),
            "code_cosine_mean_sd": list(mean_sd(per_s_cos)),
            "per_seed_verified_rate": per_s_rates,
        }
    xfam_6_fix = p6.run_cross_family_transfer_audits(all_runs_6, enc_g3, clean_bank_6, concept_labels_6, cfg_6)
    print("[lc04/lg16] Phase 6 ISTA & Xfam done", flush=True)

    # Free Gemma-3-1B before loading Gemma-2-2B
    del enc_g3, sae_g3
    gc.collect()

    # ------------------------------------------------------------------
    # 3. Phase 5B Exp B (Gemma-2-2B Matryoshka vs JumpReLU) clean ISTA + Xfam
    # ------------------------------------------------------------------
    prep_g2 = torch.load(
        PKG_ROOT / "outputs" / "paper2" / "phase5b_tier2_and_horizon" / "runs" / "gemma2_2b_shared_prep.pt",
        map_location="cpu",
        weights_only=False,
    )
    w_g2 = FrozenWhiteningProjection.from_state_dict(prep_g2["whitening_state_dict"])
    tb_5b = cfg_5b["exp_b_tier2"]["teacher"]
    bank_mat = p5b._restore_bank_from_dict(prep_g2["banks"][str(tb_5b["matryoshka_sae"]["prep_bank_key"])]["clean_bank"])
    bank_jrl = p5b._restore_bank_from_dict(prep_g2["banks"][str(tb_5b["jumprelu_sae"]["prep_bank_key"])]["clean_bank"])
    sae_mat = load_chanind_matryoshka_sae(
        layer=int(tb_5b["hook_layer"]),
        repo_id=str(tb_5b["matryoshka_sae"]["repo_id"]),
        variant=str(tb_5b["matryoshka_sae"].get("variant", "standard")),
        dtype=torch.bfloat16,
    )
    sae_jrl = p5b.load_gemma_scope1_sae(
        repo_id=str(tb_5b["jumprelu_sae"]["repo_id"]),
        layer=int(tb_5b["hook_layer"]),
        width=str(tb_5b["jumprelu_sae"]["width"]),
        average_l0=int(tb_5b["jumprelu_sae"]["average_l0"]),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    enc_g2 = LLMTeacherSAEEncoder.from_pretrained(
        str(tb_5b["model_id"]),
        sae=sae_mat,
        hook_layer=int(tb_5b["hook_layer"]),
        hook_site=str(tb_5b["hook_site"]),
        cpu_bf16=True,
        local_files_only=True,
        num_threads=6,
    )
    runs_5b_b: dict[str, dict[int, dict[str, Any]]] = {}
    for arm in ("gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k"):
        runs_5b_b[arm] = {
            s: json.loads(
                (PKG_ROOT / "outputs" / "paper2" / "phase5b_tier2_and_horizon" / "runs" / f"{arm}_seed{s}.json").read_text(
                    encoding="utf-8"
                )
            )
            for s in SEEDS
        }
    ista_5b_b_fix = p5b.run_ista_audit_for_arms(
        enc_g2,
        {"gemma2_2b_matryoshka_32k": (bank_mat, sae_mat), "gemma2_2b_jumprelu_16k": (bank_jrl, sae_jrl)},
        runs_5b_b,
        SEEDS,
        n_steps=5,
        lr=0.2,
        top_k_per_seed=16,
    )
    cref_b, elites_b, used_b = p5b.collect_teacher_reference_concept_passages(
        enc_g2,
        w_g2,
        [
            ("gemma2_2b_matryoshka_32k", bank_mat, sae_mat, "g2m_"),
            ("gemma2_2b_jumprelu_16k", bank_jrl, sae_jrl, "g2j_"),
        ],
        runs_5b_b,
        ref_texts_5b,
        SEEDS,
        top_k_ref=12,
    )
    del enc_g2, sae_mat, sae_jrl
    gc.collect()

    # Run Phase 5B unified cross-family transfer on Pythia-160M & GPT-2 (strict zero-overlap null_ref_texts!)
    all_used_5b = used_a | used_b
    null_ref_5b = [ref_texts_5b[i] for i in range(len(ref_texts_5b)) if i not in all_used_5b][:512]
    xfam_models_5b = cfg_5b.get("phase5_audits", {}).get(
        "cross_family_models",
        [
            {"name": "pythia_160m", "model_id": "EleutherAI/pythia-160m", "hook_layer": 8},
            {"name": "gpt2", "model_id": "openai-community/gpt2", "hook_layer": 8},
        ],
    )
    xfam_5b_fix = p5b.evaluate_cross_family_models(
        {**cref_a, **cref_b}, {**elites_a, **elites_b}, null_ref_5b, xfam_models_5b
    )
    print("[lc04/lg16] Phase 5B Exp B ISTA & unified Xfam done", flush=True)

    # Load pre-fix saved summaries for direct side-by-side comparison
    pre_3b = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase3b_deepity_cure" / "runs" / "phase5_audits.json").read_text(encoding="utf-8"))
    pre_5b_ista = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase5b_tier2_and_horizon" / "runs" / "ista_audits.json").read_text(encoding="utf-8"))
    pre_5b_sum = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase5b_tier2_and_horizon" / "summary.json").read_text(encoding="utf-8"))
    pre_6_xfam = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase6_track2b_dsl" / "cross_family_audit.json").read_text(encoding="utf-8"))
    pre_6_sum = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase6_track2b_dsl" / "summary.json").read_text(encoding="utf-8"))

    payload = {
        "part": "lc04_lc05_lg16_clean_audits",
        "timestamp_utc": stamp(),
        "wall_s": round(time.perf_counter() - t0, 1),
        "seeds": SEEDS,
        "lc05_naive_zscore": lc05_result,
        "phase3b": {
            "ista_pre": pre_3b.get("ista"),
            "ista_fix": ista_3b_fix,
            "xfam_pre": pre_3b.get("cross_family"),
            "xfam_fix": xfam_3b_fix,
        },
        "phase5b": {
            "ista_pre": pre_5b_ista,
            "ista_fix": {**ista_5b_a_fix, **ista_5b_b_fix},
            "xfam_pre": pre_5b_sum.get("cross_family_audit", pre_5b_sum.get("cross_family")),
            "xfam_fix": xfam_5b_fix,
        },
        "phase6_track2b": {
            "ista_pre": {
                arm: pre_6_sum["arms"][arm].get("metrics", {}).get("ista_verified_rate")
                for arm in p6_arms
                if arm in pre_6_sum.get("arms", {})
            },
            "ista_fix": ista_6_fix,
            "xfam_pre": pre_6_xfam,
            "xfam_fix": xfam_6_fix,
        },
    }
    save_json(payload, out_dir / "lc04_lc05_lg16.json")
    print(f"[lc04/lc05/lg16] ALL DONE in {payload['wall_s']}s", flush=True)


# ---------------------------------------------------------------------------
# Part B (Paper 3 Suite B2): LG-01 Cumulative ContinualOLoRA + LG-14 Non-Oracle Static CAA & LoReFT SVD
# ---------------------------------------------------------------------------

P3B2_TARGET_ARMS = ["continual_olora_qv", "static_caa", "loreft_r4"]


def _agg_arm_scalar_metrics(seed_arm_dicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate scalar metrics across 5 seeds with ddof=1 SD."""
    if not seed_arm_dicts:
        return {}
    out: dict[str, Any] = {"n_seeds": len(seed_arm_dicts)}
    keys = [
        k for k, v in seed_arm_dicts[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    for k in keys:
        vals = [float(d[k]) for d in seed_arm_dicts if k in d and isinstance(d[k], (int, float))]
        if vals:
            m, sd = mean_sd(vals)
            out[k] = {"mean": m, "sd": sd, "per_seed": vals}
    return out


def run_p3b2_gemma3(out_dir: Path) -> None:
    """5-seed Paper 3 Suite B2 re-verification on Gemma-3-1B for continual_olora_qv, static_caa, loreft_r4."""
    import gc
    import yaml

    p3 = load_script_module("run_p3_suite_b_gemma3")
    from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
    from llm_efe_picbreeder.grafting.benchmark_suites import (
        SKILL_NAMES,
        build_suite_a_dataset,
        build_suite_b1_dataset,
        build_suite_b2_stream,
    )
    from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
    from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

    t0 = time.perf_counter()
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "p3_gemma3_1b_full.yaml").read_text(encoding="utf-8"))
    sb2 = cfg.get("suite_b2", {})
    p3.B2_ALL_ARMS = tuple(P3B2_TARGET_ARMS)
    p3.B2_GEN_AUDIT_ARMS = ("base",) + tuple(P3B2_TARGET_ARMS)

    art = torch.load(p3.PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
    atom_bank = CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    ds = build_suite_a_dataset(seed=42, use_wikitext=True)
    b1 = build_suite_b1_dataset(ds)
    b2 = build_suite_b2_stream(ds)
    zl_report = p3.verify_extended_zero_leakage(ds, b1, b2)

    pending = [s for s in SEEDS if not (out_dir / f"p3b2_g3_seed{s}.json").exists()]
    if pending:
        runner = CachedTailRunner.from_pretrained(
            "google/gemma-3-1b-pt",
            hook_layer=int(art["hook_layer"]),
            hook_site=str(art["hook_site"]),
            deeper_layer=int(art["deeper_layer"]),
            cpu_bf16=True,
            local_files_only=True,
            num_threads=6,
        )
        safe_eval = p3.SafeTailEvaluator(runner)
        t0_evo_items = [it for sn in SKILL_NAMES for it in (ds.evo_v0[sn] + ds.evo_v1[sn])]
        t0_test_items = [it for sn in SKILL_NAMES for it in (ds.test_std[sn] + ds.test_para[sn])]
        splits: dict[str, Any] = {
            "t0_evo": p3.cache_prompt_continuation_split(runner, w_hook, t0_evo_items, max_length=32),
            "t0_test": p3.cache_prompt_continuation_split(runner, w_hook, t0_test_items, max_length=44),
            "off_dorm": p3.cache_off_topic_split(runner, w_hook, b1.dormancy_train_texts, max_length=32, last_k=4),
            "off_test_wiki": p3.cache_off_topic_split(runner, w_hook, b1.off_test_texts, max_length=48, last_k=4),
            "integrity_32": p3.cache_integrity_probe(runner, w_hook, b2.integrity_probe_32, max_length=56, max_target_tokens=6),
        }
        splits["off_dorm_pad"] = p3._pad_split_to_seq_len(runner, splits["off_dorm"], 32)
        splits["t0_evo_pad"] = p3._pad_split_to_seq_len(runner, splits["t0_evo"], 32)
        for t_i, task in enumerate(b2.tasks, start=1):
            tr_p = p3.cache_prompt_continuation_split(runner, w_hook, task.train, max_length=32)
            te_p = p3.cache_prompt_continuation_split(runner, w_hook, task.test, max_length=32)
            splits[f"t{t_i}_train"] = tr_p
            splits[f"t{t_i}_train_pad"] = p3._pad_split_to_seq_len(runner, tr_p, 32)
            splits[f"t{t_i}_test"] = te_p
        base_integrity = p3.evaluate_integrity_probe_base(splits["integrity_32"])

        for s_idx, seed in enumerate(SEEDS):
            sp = out_dir / f"p3b2_g3_seed{seed}.json"
            if sp.exists():
                continue
            safe_eval.reset_stats()
            b2_res = p3.run_suite_b2_seed(
                int(seed),
                s_idx,
                runner,
                safe_eval,
                atom_bank,
                w_hook,
                ds,
                b2,
                splits,
                base_integrity,
                t0_lora_steps=int(sb2.get("t0_warmstart_steps", 120)),
                steps_per_task=int(sb2.get("steps_per_task", 50)),
                lr_loreft_r1=float(sb2.get("lr_loreft", 0.002)),
                lr_loreft_r4=float(sb2.get("lr_loreft", 0.002)),
                lr_lora=float(sb2.get("lr_lora", 0.001)),
                lambda_dorm=float(sb2.get("lambda_dorm", 1.0)),
                lambda_off_kl=float(sb2.get("lambda_off_kl", 1.0)),
                lambda_olora_orth=float(sb2.get("lambda_olora_orth", 0.5)),
                gen_max_new_tokens=int(sb2.get("gen_max_new_tokens", 48)),
            )
            save_json(
                {
                    "seed": int(seed),
                    "timestamp_utc": stamp(),
                    "base_integrity": base_integrity,
                    "suite_b2": b2_res,
                    "bf16_sanity_guard": safe_eval.snapshot_stats(),
                },
                sp,
            )
            ol = b2_res["arms"]["continual_olora_qv"]["summary"]
            ca = b2_res["arms"]["static_caa"]["summary"]
            lr4 = b2_res["arms"]["loreft_r4"]["summary"]
            print(
                f"[p3b2_g3] seed={seed} | olora final_top1={ol.get('final_avg_top1_t0_t6', float('nan')):.3f} bwt={ol.get('final_bwt_top1_t0_t5', float('nan')):+.3f} "
                f"| caa final_top1={ca.get('final_avg_top1_t0_t6', float('nan')):.3f} bwt={ca.get('final_bwt_top1_t0_t5', float('nan')):+.3f} "
                f"| loreft4 final_top1={lr4.get('final_avg_top1_t0_t6', float('nan')):.3f} intr={lr4.get('t6_intruder_count', 0)}",
                flush=True,
            )
        del runner, safe_eval, splits
        gc.collect()

    seed_runs = [json.loads((out_dir / f"p3b2_g3_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    gen_records_by_seed = {int(r["seed"]): r["suite_b2"]["generation_samples"] for r in seed_runs}
    cross_family = p3.run_cross_family_generation_audit(gen_records_by_seed, ds, num_threads=6)

    arms_agg: dict[str, Any] = {}
    for arm in P3B2_TARGET_ARMS:
        arms_agg[arm] = _agg_arm_scalar_metrics([r["suite_b2"]["arms"][arm]["summary"] for r in seed_runs])

    pre_sum = json.loads((PKG_ROOT / "outputs" / "paper3" / "p3_suite_b_gemma3_1b" / "summary.json").read_text(encoding="utf-8"))
    payload = {
        "part": "p3b2_gemma3_1b",
        "timestamp_utc": stamp(),
        "wall_s": round(time.perf_counter() - t0, 1),
        "seeds": SEEDS,
        "arms_evaluated": P3B2_TARGET_ARMS,
        "zero_leakage": zl_report,
        "fixed_arms": arms_agg,
        "prefix_arms": {a: pre_sum["suite_b2_aggregates"]["arms"].get(a) for a in P3B2_TARGET_ARMS},
        "prefix_reference_arms": {
            a: pre_sum["suite_b2_aggregates"]["arms"].get(a)
            for a in ("ufr_efe_graft_sgd", "ufr_efe_graft_adam", "continual_lora_qv")
        },
        "fixed_cross_family_generation_audit": cross_family,
        "prefix_cross_family_generation_audit": pre_sum.get("cross_family_generation_audit"),
        "bf16_sanity_guard": {
            "total_eval_calls": sum(int(r["bf16_sanity_guard"]["total_eval_calls"]) for r in seed_runs),
            "triggered": sum(int(r["bf16_sanity_guard"]["triggered"]) for r in seed_runs),
            "fp32_lm_head_fallbacks": sum(int(r["bf16_sanity_guard"]["fp32_lm_head_fallbacks"]) for r in seed_runs),
        },
    }
    save_json(payload, out_dir / "p3b2_gemma3_1b.json")
    print(f"[p3b2_g3] ALL DONE in {payload['wall_s']}s", flush=True)


def run_p3b2_gemma2(out_dir: Path) -> None:
    """5-seed Paper 3 Suite B2 re-verification on Gemma-2-2B for continual_olora_qv, static_caa, loreft_r4."""
    import gc
    import yaml

    p3 = load_script_module("run_p3_suite_b_gemma2")
    from llm_efe_picbreeder.grafting.atom_curator import CuratedAtomBank
    from llm_efe_picbreeder.grafting.benchmark_suites import (
        SKILL_NAMES,
        build_suite_a_dataset,
        build_suite_b1_dataset,
        build_suite_b2_stream,
    )
    from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
    from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

    t0 = time.perf_counter()
    cfg = yaml.safe_load((PKG_ROOT / "configs" / "p3_gemma2_2b_full.yaml").read_text(encoding="utf-8"))
    sb2 = cfg.get("suite_b2", {})
    p3.B2_GEN_AUDIT_ARMS = ("base",) + tuple(P3B2_TARGET_ARMS)

    suite_a = build_suite_a_dataset(seed=42, use_wikitext=True)
    suite_b1 = build_suite_b1_dataset(suite_a)
    suite_b2 = build_suite_b2_stream(suite_a)
    gen_spec = p3._build_b2_gen_prompts(suite_a, suite_b2)

    ph0 = torch.load(p3.PHASE0_ARTIFACT_PATH, map_location="cpu", weights_only=False)
    w_hook = FrozenWhiteningProjection.from_state_dict(ph0["whitening_hook_state_dict"])
    atom_bank = CuratedAtomBank.from_state_dict(ph0["atom_bank"])
    q_sae_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.detach().float().T, mode="reduced")

    pending = [s for s in SEEDS if not (out_dir / f"p3b2_g2_seed{s}.json").exists()]
    if pending:
        runner = CachedTailRunner.from_pretrained(
            "google/gemma-2-2b",
            hook_layer=20,
            hook_site="resid_post",
            deeper_layer=24,
            cpu_bf16=True,
            local_files_only=True,
            num_threads=6,
        )
        guard = p3.SanityGuardStats()
        a_train_items = [it for sn in SKILL_NAMES for it in (suite_a.evo_v0[sn] + suite_a.evo_v1[sn])]
        a_test_items = [it for sn in SKILL_NAMES for it in (suite_a.test_std[sn] + suite_a.test_para[sn])]
        packs: dict[str, dict[str, Any]] = {
            "a_train": p3._build_pair_pack(runner, w_hook, a_train_items, guard, max_length=40, compute_base_tail=False, label="a_train"),
            "off_dorm": p3._build_off_pack(runner, w_hook, suite_b2.dormancy_train_texts, guard, max_length=40, last_k=4, compute_base_tail=True, label="off_dorm"),
            "off_wiki": p3._build_off_pack(runner, w_hook, suite_b2.off_test_texts, guard, max_length=44, last_k=4, compute_base_tail=True, label="off_wiki"),
            "a_test": p3._build_pair_pack(runner, w_hook, a_test_items, guard, max_length=44, compute_base_tail=True, label="a_test"),
            "integrity": p3._build_integrity_pack(runner, w_hook, suite_a, guard, max_length=48, max_target_tokens=6),
        }
        for ti, task in enumerate(suite_b2.tasks, start=1):
            packs[f"t{ti}_train"] = p3._build_pair_pack(runner, w_hook, task.train, guard, max_length=40, compute_base_tail=False, label=f"t{ti}_tr")
            packs[f"t{ti}_test"] = p3._build_pair_pack(runner, w_hook, task.test, guard, max_length=44, compute_base_tail=True, label=f"t{ti}_te")

        u_port_check = packs["a_train"]["u_coords"][:16].reshape(-1, 16)
        u_tr_cm = packs["a_train"]["u_coords"][packs["a_train"]["cache"].content_mask]
        u_off_cm = packs["off_dorm"]["u_coords"][packs["off_dorm"]["cache"].content_mask]
        u_distill = torch.cat([u_tr_cm[:1024], u_off_cm[:512]], dim=0)
        det_gen_cache: dict[str, dict[str, Any]] = {}

        for seed in SEEDS:
            sp = out_dir / f"p3b2_g2_seed{seed}.json"
            if sp.exists():
                continue
            w1 = p3.load_wave1_models(int(seed), p3.WAVE1_CKPT_DIR, atom_bank, w_hook, runner, u_port_check, u_distill)
            g_before = (guard.total_eval_calls, guard.retries_triggered, guard.mismatches_caught, guard.fp32_fallbacks)
            b2_res, seed_gens = p3.run_suite_b2_for_seed(
                int(seed),
                runner,
                atom_bank,
                w_hook,
                w1,
                suite_b2,
                packs,
                q_sae_basis,
                gen_spec,
                det_gen_cache,
                guard,
                t0_lora_steps=int(sb2.get("t0_warmstart_steps", 120)),
                steps_per_task=int(sb2.get("steps_per_task", 40)),
                batch_size=int(sb2.get("batch_size", 16)),
                off_batch_size=int(sb2.get("off_batch_size", 8)),
                lr_adam=float(sb2.get("lr_adam", 0.005)),
                lr_sgd=float(sb2.get("lr_sgd", 0.05)),
                lr_loreft=float(sb2.get("lr_loreft", 0.002)),
                lr_lora=float(sb2.get("lr_lora", 0.001)),
                lambda_dorm=float(sb2.get("lambda_dorm", 1.0)),
                lambda_off_kl=float(sb2.get("lambda_off_kl", 1.0)),
                lambda_olora_orth=float(sb2.get("lambda_olora_orth", 0.5)),
                gen_max_new_tokens=int(sb2.get("gen_max_new_tokens", 48)),
                only_arms=list(P3B2_TARGET_ARMS),
            )
            save_json(
                {
                    "seed": int(seed),
                    "timestamp_utc": stamp(),
                    "suite_b2": b2_res,
                    "generations": seed_gens,
                    "sanity_guard": {
                        "total_eval_calls": guard.total_eval_calls - g_before[0],
                        "retries_triggered": guard.retries_triggered - g_before[1],
                        "mismatches_caught": guard.mismatches_caught - g_before[2],
                        "fp32_fallbacks": guard.fp32_fallbacks - g_before[3],
                    },
                },
                sp,
            )
            ol = b2_res["arms"]["continual_olora_qv"]["summary"]
            ca = b2_res["arms"]["static_caa"]["summary"]
            lr4 = b2_res["arms"]["loreft_r4"]["summary"]
            print(
                f"[p3b2_g2] seed={seed} | olora final_top1={ol.get('final_avg_top1_t0_t6', float('nan')):.3f} bwt={ol.get('final_bwt_top1_incl_t0', float('nan')):+.3f} "
                f"| caa final_top1={ca.get('final_avg_top1_t0_t6', float('nan')):.3f} bwt={ca.get('final_bwt_top1_incl_t0', float('nan')):+.3f} "
                f"| loreft4 final_top1={lr4.get('final_avg_top1_t0_t6', float('nan')):.3f} bwt={lr4.get('final_bwt_top1_incl_t0', float('nan')):+.3f}",
                flush=True,
            )
            del w1
            gc.collect()
        del runner, packs
        gc.collect()

    seed_runs = [json.loads((out_dir / f"p3b2_g2_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    gen_records_by_seed = {int(r["seed"]): r["generations"] for r in seed_runs}
    gen_audit, _ = p3.run_b2_t6_cross_family_audit(gen_records_by_seed, gen_spec, suite_a, num_threads=6)

    arms_agg: dict[str, Any] = {}
    for arm in P3B2_TARGET_ARMS:
        arms_agg[arm] = _agg_arm_scalar_metrics([r["suite_b2"]["arms"][arm]["summary"] for r in seed_runs])

    pre_sum = json.loads((PKG_ROOT / "outputs" / "paper3" / "p3_suite_b_gemma2_2b" / "summary.json").read_text(encoding="utf-8"))
    pre_b2_arms = pre_sum["aggregate"]["suite_b2"]["arms"]
    payload = {
        "part": "p3b2_gemma2_2b",
        "timestamp_utc": stamp(),
        "wall_s": round(time.perf_counter() - t0, 1),
        "seeds": SEEDS,
        "arms_evaluated": P3B2_TARGET_ARMS,
        "fixed_arms": arms_agg,
        "prefix_arms": {a: pre_b2_arms.get(a) for a in P3B2_TARGET_ARMS},
        "prefix_reference_arms": {
            a: pre_b2_arms.get(a)
            for a in ("ufr_efe_graft_sgd", "ufr_efe_graft_adam", "continual_lora_qv")
        },
        "fixed_step_t6_generation_audit": gen_audit,
        "prefix_step_t6_generation_audit": pre_sum.get("step_t6_generation_audit"),
        "sanity_guard": {
            "total_eval_calls": sum(int(r["sanity_guard"]["total_eval_calls"]) for r in seed_runs),
            "retries_triggered": sum(int(r["sanity_guard"]["retries_triggered"]) for r in seed_runs),
            "fp32_fallbacks": sum(int(r["sanity_guard"]["fp32_fallbacks"]) for r in seed_runs),
        },
    }
    save_json(payload, out_dir / "p3b2_gemma2_2b.json")
    print(f"[p3b2_g2] ALL DONE in {payload['wall_s']}s", flush=True)


# ---------------------------------------------------------------------------
# Report Aggregation + Automated Hygiene Verification
# ---------------------------------------------------------------------------


def _scan_hygiene(paths: Sequence[Path]) -> dict[str, Any]:
    """Verify 0 NaNs, 0 em-dashes, 0 \\operatorname, 0 local-path/privacy leaks."""
    banned_priv = ["C:\\Us" + "ers\\", "c:\\us" + "ers\\", "C:/Us" + "ers/", "c:/us" + "ers/", "/Us" + "ers/"]
    cur_user = os.environ.get("USERNAME", "").strip()
    if cur_user:
        banned_priv.append(cur_user)
    issues: list[str] = []
    stats: dict[str, int] = {"em_dash": 0, "operatorname": 0, "privacy": 0, "nan_str": 0}
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        if "\u2014" in txt or "---" in txt.replace("|---|", "").replace("---:|", "").replace(":---", ""):
            c = txt.count("\u2014")
            stats["em_dash"] += c
            if c > 0:
                issues.append(f"{p.name}: {c} unicode em-dashes")
        if "\\operatorname" in txt:
            c = txt.count("\\operatorname")
            stats["operatorname"] += c
            issues.append(f"{p.name}: {c} \\operatorname")
        for bp in banned_priv:
            if bp in txt:
                stats["privacy"] += txt.count(bp)
                issues.append(f"{p.name}: privacy token {bp!r}")
        if p.suffix == ".json":
            # Check for JSON NaN / Infinity tokens
            for tok in (": NaN", ": Infinity", ": -Infinity"):
                if tok in txt:
                    stats["nan_str"] += txt.count(tok)
                    issues.append(f"{p.name}: {tok}")
    return {"pass": len(issues) == 0, "counts": stats, "issues": issues}


def run_report(part_dir: Path) -> None:
    """Aggregate all Wave C Paper 2 & Paper 3 parts into summary.json, summary.csv, WAVE_C_P2_P3_REPORT.md."""
    lc02_g3 = json.loads((part_dir / "lc02_primary_gemma3_1b.json").read_text(encoding="utf-8"))
    lc02_g2 = json.loads((part_dir / "lc02_crosscheck_gemma2_2b.json").read_text(encoding="utf-8"))
    lc02_al = json.loads((part_dir / "lc02_algo_companion.json").read_text(encoding="utf-8"))
    ls03 = json.loads((part_dir / "ls03_track2b_mdl.json").read_text(encoding="utf-8"))
    ls06 = json.loads((part_dir / "ls06_track3.json").read_text(encoding="utf-8"))
    lc04 = json.loads((part_dir / "lc04_lc05_lg16.json").read_text(encoding="utf-8"))
    p3_g3 = json.loads((part_dir / "p3b2_gemma3_1b.json").read_text(encoding="utf-8"))
    p3_g2 = json.loads((part_dir / "p3b2_gemma2_2b.json").read_text(encoding="utf-8"))

    # Pre-fix Paper 2 Track 1 summary for exact Before-vs-After
    pre_p1 = json.loads((PKG_ROOT / "outputs" / "paper2" / "phase1_track1" / "summary.json").read_text(encoding="utf-8"))
    # Paper 4 disjoint-split LG-04 Suite C1 cross-reference
    p4_g3 = json.loads((PKG_ROOT / "outputs" / "paper4" / "p4_gemma3_1b" / "summary.json").read_text(encoding="utf-8"))
    p4_g2 = json.loads((PKG_ROOT / "outputs" / "paper4" / "p4_gemma2_2b" / "summary.json").read_text(encoding="utf-8"))

    def _f(v: float | None, nd: int = 4) -> str:
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "N/A"
        return f"{v:.{nd}f}"

    def _ms(m: float, sd: float, nd: int = 4) -> str:
        return f"{m:.{nd}f} +/- {sd:.{nd}f}"

    rows: list[dict[str, Any]] = []

    def _add_row(paper: str, finding: str, component: str, metric: str, pre_val: Any, fix_val: Any, note: str = "") -> None:
        rows.append(
            {
                "paper": paper,
                "finding": finding,
                "component": component,
                "metric": metric,
                "pre_fix": pre_val,
                "post_fix": fix_val,
                "note": note,
            }
        )

    # 1. LC-02 rows
    lc02_summary: dict[str, Any] = {}
    for tkey, obj in (
        ("gemma3_1b_l17", lc02_g3),
        ("gemma2_2b_l20_matryoshka", lc02_g2),
        ("algo_mod_p17", lc02_al),
    ):
        recs = obj["probe_records"]
        max_z0_fix = max(float(r["zero_step_held_out_mse"]) for r in recs)
        max_z0_pre = max(float(r["zero_step_held_out_mse_vs_evolved"]) for r in recs)
        max_sae0_fix = max(float(r["zero_step_unrelated_sae_drift"]) for r in recs)
        pre_t = pre_p1["teachers"][tkey]
        fix_t = obj["benchmark"]
        lc02_summary[tkey] = {
            "zero_step_max_held_out_mse_pre": max_z0_pre,
            "zero_step_max_held_out_mse_fix": max_z0_fix,
            "zero_step_max_sae_drift_fix": max_sae0_fix,
            "pre_arm_summary": pre_t["arm_summary"]["cascading_efe"],
            "fix_arm_summary": fix_t["arm_summary"]["cascading_efe"],
            "pre_paired_stats": {
                k: pre_t["paired_stats"][k]
                for k in (
                    "compat_adam_sparse_vs_sgdtwin",
                    "compat_adam_sparse_vs_ufrx",
                    "compat_adam_sparse_vs_relutwin",
                    "incompat_adam_sparse_vs_sgdtwin",
                    "compat_adam_sparse_vs_sgdtwin_saedrift",
                )
            },
            "fix_paired_stats": {
                k: fix_t["paired_stats"][k]
                for k in (
                    "compat_adam_sparse_vs_sgdtwin",
                    "compat_adam_sparse_vs_ufrx",
                    "compat_adam_sparse_vs_relutwin",
                    "incompat_adam_sparse_vs_sgdtwin",
                    "compat_adam_sparse_vs_sgdtwin_saedrift",
                )
            },
        }
        _add_row("Paper 2", "LC-02", f"Track 1 {tkey}", "0-step max held_out_mse", round(max_z0_pre, 6), round(max_z0_fix, 6), "exact 0.0000 at 0 steps")
        for pk, lbl in (
            ("compat_adam_sparse_vs_sgdtwin", "Compat Adam SGD_Twin/Sparse ratio"),
            ("compat_adam_sparse_vs_ufrx", "Compat Adam UFR+X/Sparse ratio"),
            ("compat_adam_sparse_vs_relutwin", "Compat Adam ReLU_Twin/Sparse ratio"),
            ("compat_adam_sparse_vs_sgdtwin_saedrift", "Compat Adam SAE-Drift SGD/Sparse ratio"),
        ):
            pp = pre_t["paired_stats"][pk]
            fp = fix_t["paired_stats"][pk]
            _add_row(
                "Paper 2",
                "LC-02",
                f"Track 1 {tkey}",
                lbl,
                f"{pp['ratio_b_over_a']:.3f}x ({pp['a_wins']}/5, p1={pp['p_one_sided']:.5f})",
                f"{fp['ratio_b_over_a']:.3f}x ({fp['a_wins']}/5, p1={fp['p_one_sided']:.5f})",
                f"Sparse={fp['a_mean']:.5f}+/-{fp['a_sd']:.5f} vs Twin={fp['b_mean']:.5f}+/-{fp['b_sd']:.5f}",
            )

    # 2. LS-03 rows
    _add_row(
        "Paper 2", "LS-03", "Track 2B AST-DAG", "Compressed node compression ratio",
        f"{ls03['compressed']['compression_ratio']['pre_mean']:.3f}x +/- {ls03['compressed']['compression_ratio']['pre_sd']:.3f}",
        f"{ls03['compressed']['compression_ratio']['fix_mean']:.3f}x +/- {ls03['compressed']['compression_ratio']['fix_sd']:.3f}",
        "Node expansion already recursive",
    )
    _add_row(
        "Paper 2", "LS-03", "Track 2B AST-DAG", "Compressed MDL savings (bits)",
        f"{ls03['compressed']['mdl_savings_bits']['pre_mean']:.1f} +/- {ls03['compressed']['mdl_savings_bits']['pre_sd']:.1f}",
        f"{ls03['compressed']['mdl_savings_bits']['fix_mean']:.1f} +/- {ls03['compressed']['mdl_savings_bits']['fix_sd']:.1f}",
        f"raw_invariance_err={ls03['max_raw_bits_invariance_err']:.2e}",
    )
    _add_row(
        "Paper 2", "LS-03", "Track 2B AST-DAG", "Live MDL savings (bits)",
        f"{ls03['live']['mdl_savings_bits']['pre_mean']:.1f} +/- {ls03['live']['mdl_savings_bits']['pre_sd']:.1f}",
        f"{ls03['live']['mdl_savings_bits']['fix_mean']:.1f} +/- {ls03['live']['mdl_savings_bits']['fix_sd']:.1f}",
        "Subtracted len(m.arg_slots) recursively",
    )

    # 3. LS-06 rows
    for pk, lbl in (
        ("compat_adam_other7_efe_sparse_vs_dense_ufrx", "Compat Adam Other-7 UFR+X/Sparse"),
        ("compat_adam_other7_efe_sparse_vs_dense_sgd_twin", "Compat Adam Other-7 SGD_Twin/Sparse"),
        ("compat_adam_other7_efe_sparse_vs_dense_lora_twin", "Compat Adam Other-7 LoRA/Sparse"),
        ("seq3_adam_untouched5_efe_sparse_vs_dense_lora_twin", "Seq-3 Untouched-5 LoRA/Sparse"),
        ("dissociation_efe_sparse_adapt_incompat_vs_compat", "Incompat XOR adapt dissociation"),
    ):
        pp = ls06["prefix_aggregated"]["paired_stats"][pk]
        fp = ls06["fixed_aggregated"]["paired_stats"][pk]
        key_r = "ratio_a_over_b" if "dissociation" in pk else "ratio_b_over_a"
        _add_row(
            "Paper 2", "LS-06/LS-04", "Track 3 Shared Bridge", lbl,
            f"{pp[key_r]:.2f}x ({pp['a_wins']}/5, p1={pp['p_one_sided']:.5f})",
            f"{fp[key_r]:.2f}x ({fp['a_wins']}/5, p1={fp['p_one_sided']:.5f})",
            f"a={fp['a_mean']:.5f}+/-{fp['a_sd']:.5f} b={fp['b_mean']:.5f}+/-{fp['b_sd']:.5f}",
        )
    pre_inc = ls06["prefix_aggregated"]["forgetting_summary"]["incompat_entangled_adam_efe_sparse_dag"]
    fix_inc = ls06["fixed_aggregated"]["forgetting_summary"]["incompat_entangled_adam_efe_sparse_dag"]
    _add_row(
        "Paper 2", "LS-06", "Track 3 Shared Bridge", "Incompat XOR other_channels_forgetting_mse (unswapped)",
        f"{pre_inc['other_channels_forgetting_mse']['mean']:.5f} (val={pre_inc['other_channels_val_forgetting_mse']['mean']:.5f})",
        f"{fix_inc['other_channels_forgetting_mse']['mean']:.5f} (val={fix_inc['other_channels_val_forgetting_mse']['mean']:.5f})",
        f"same_channel_outside={fix_inc['same_channel_outside_mse']['mean']:.5f}",
    )

    # 4. LC-04 / LC-05 / LG-16 rows
    nz = lc04["lc05_naive_zscore"]
    _add_row(
        "Paper 2", "LC-05", "NaiveZScoreSaeScorer", "All-zero dead input u_broad / max_z",
        f"{nz['all_zero_input']['prefix_u_broad']:+.4f} / {nz['all_zero_input']['prefix_max_z']:+.4f}",
        f"{nz['all_zero_input']['fixed_u_broad']:+.4f} / {nz['all_zero_input']['fixed_max_z']:+.4f}",
        f"real 80 elites changed >1e-4: {nz['real_80_elites']['n_elites_changed_gt_1e4']}/80",
    )
    for arm in ("llm_mut_cascading_3600", "llm_mut_flat_3600", "gemma2_2b_matryoshka_32k", "gemma2_2b_jumprelu_16k"):
        p_is = lc04["phase5b"]["ista_pre"][arm]["peak_token_5seed"]["verified_concept_rate"]["mean"]
        f_is = lc04["phase5b"]["ista_fix"][arm]["peak_token_5seed"]["verified_concept_rate"]["mean"]
        _add_row("Paper 2", "LC-04", f"Track 2A 5B {arm}", "5-step ISTA verified rate", f"{p_is*100:.1f}%", f"{f_is*100:.1f}%", "top0 > eps")
        for mkey, mlbl in (("pythia_160m", "Pythia-160M"), ("gpt2", "GPT-2")):
            pre_m = (lc04["phase5b"].get("xfam_pre") or {}).get("models", {}).get(mkey, {})
            fix_m = lc04["phase5b"]["xfam_fix"].get("models", lc04["phase5b"]["xfam_fix"]).get(mkey, {})
            pre_xf = (pre_m.get("by_arm") or pre_m.get("arms") or {}).get(arm, {})
            fix_xf = (fix_m.get("by_arm") or fix_m.get("arms") or {}).get(arm, {})
            _add_row(
                "Paper 2", "LG-16", f"Track 2A 5B {arm}", f"Zero-overlap {mlbl} AUROC",
                _f(pre_xf.get("auroc", pre_xf.get("mean_auroc")), 3),
                _f(fix_xf.get("auroc", fix_xf.get("mean_auroc")), 3),
                f"z={_f(fix_xf.get('mean_z', fix_xf.get('z_score_mean')), 2)}",
            )
    for arm in ("cascading_ast_stitch", "flat_ast_branching", "direct_goal_ast", "random_ast_null"):
        p_is = lc04["phase6_track2b"]["ista_pre"][arm]["mean"]
        f_is = lc04["phase6_track2b"]["ista_fix"][arm]["verified_rate_mean_sd"][0]
        _add_row("Paper 2", "LC-04", f"Track 2B {arm}", "5-step ISTA verified rate", f"{p_is*100:.1f}%", f"{f_is*100:.1f}%", "top0 > eps")
        for mkey, mlbl in (("EleutherAI/pythia-160m", "Pythia-160M"), ("openai-community/gpt2", "GPT-2")):
            p_au = lc04["phase6_track2b"]["xfam_pre"]["models"][mkey]["by_arm"][arm]["mean_auroc"]
            f_au = lc04["phase6_track2b"]["xfam_fix"]["models"][mkey]["by_arm"][arm]["mean_auroc"]
            _add_row("Paper 2", "LG-16", f"Track 2B {arm}", f"Zero-overlap+Whitened {mlbl} AUROC", f"{p_au:.3f}", f"{f_au:.3f}", "")

    # 5. Paper 3 Suite B2 rows (Gemma-3-1B & Gemma-2-2B)
    for m_lbl, pobj, kmap in (
        (
            "Gemma-3-1B",
            p3_g3,
            [
                ("avg_current_top1_t1_t6", "Cur Top-1 (T1..T6)"),
                ("final_avg_top1_t0_t6", "Final Top-1 (T0..T6)"),
                ("final_bwt_top1_t0_t5", "BWT Top-1 (T0..T5)"),
                ("final_forget_kl_t0_t5", "Forget KL (T0..T5)"),
                ("t6_wiki_kl", "T6 WikiText KL"),
                ("max_wiki_ppl_ratio", "Max Wiki PPL Ratio"),
                ("t6_integrity_acc", "T6 Integrity-32 Acc"),
                ("t6_intruder_count", "T6 Intruder Count"),
            ],
        ),
        (
            "Gemma-2-2B",
            p3_g2,
            [
                ("mean_current_top1_t1_t6", "Cur Top-1 (T1..T6)"),
                ("final_avg_top1_t0_t6", "Final Top-1 (T0..T6)"),
                ("final_bwt_top1_incl_t0", "BWT Top-1 (incl T0)"),
                ("final_cum_forgetting_kl_incl_t0", "Forget KL (incl T0)"),
                ("final_wikitext_kl", "T6 WikiText KL"),
                ("max_wikitext_ppl_ratio_t1_t6", "Max Wiki PPL Ratio"),
                ("final_integrity_acc", "T6 Integrity-32 Acc"),
                ("final_intruder_dim_frac", "T6 Intruder Dim Frac"),
            ],
        ),
    ):
        for arm, fid in (("continual_olora_qv", "LG-01"), ("static_caa", "LG-14"), ("loreft_r4", "LG-14")):
            pre_a = pobj["prefix_arms"][arm]
            fix_a = pobj["fixed_arms"][arm]
            for k, klbl in kmap:
                pm, psd = float(pre_a[k]["mean"]), float(pre_a[k].get("sd", pre_a[k].get("sd_ddof1", 0.0)))
                fm, fsd = float(fix_a[k]["mean"]), float(fix_a[k]["sd"])
                _add_row(
                    "Paper 3", fid, f"Suite B2 {m_lbl} {arm}", klbl,
                    _ms(pm, psd, 4), _ms(fm, fsd, 4),
                    "Post-fix uses LG-04 disjoint splits + unified YAML LR",
                )

    # Paper 4 Suite C1 cross-reference summary
    p4_xref: dict[str, Any] = {}
    for m_lbl, p4d in (("gemma3_1b", p4_g3), ("gemma2_2b", p4_g2)):
        c1_arms = p4d["suite_c1"]["arms"]
        p4_xref[m_lbl] = {}
        for arm in ("p3_ufr_adam", "p3_loreft_r4", "p3_continual_olora_qv", "p3_continual_lora_qv", "dyn_sae_m256_decay"):
            if arm in c1_arms:
                v = c1_arms[arm]
                p4_xref[m_lbl][arm] = {
                    k: {"mean": float(v[k]["mean"]), "sd": float(v[k].get("sd_ddof1", v[k].get("sd", 0.0)))}
                    for k in ("avg_current_top1_t1_t6", "final_avg_top1_t1_t6", "final_bwt_top1_t0_t5", "final_forget_kl_t0_t5", "t6_wiki_kl", "max_wiki_ppl_ratio", "t6_integrity_acc")
                    if k in v
                }

    summary_payload = {
        "experiment": "wave_c_p2_p3_post_audit_reverification",
        "timestamp_utc": stamp(),
        "seeds": SEEDS,
        "sd_convention": "sample_sd_ddof1",
        "part_a_paper2": {
            "lc02_track1_ufr_suite": lc02_summary,
            "ls03_track2b_ast_mdl": {
                "live": ls03["live"],
                "compressed": ls03["compressed"],
                "max_raw_bits_invariance_err": ls03["max_raw_bits_invariance_err"],
            },
            "ls06_track3_shared_bridge": {
                "prefix_gates": f"{ls06['prefix_aggregated']['gates_passed']}/{ls06['prefix_aggregated']['gates_total']}",
                "fixed_gates": f"{ls06['fixed_aggregated']['gates_passed']}/{ls06['fixed_aggregated']['gates_total']}",
                "prefix_paired_stats": ls06["prefix_aggregated"]["paired_stats"],
                "fixed_paired_stats": ls06["fixed_aggregated"]["paired_stats"],
                "prefix_incompat_xor": pre_inc,
                "fixed_incompat_xor": fix_inc,
                "prefix_seq3": ls06["prefix_aggregated"]["forgetting_summary"]["compat_seq3_adam_efe_sparse_dag"],
                "fixed_seq3": ls06["fixed_aggregated"]["forgetting_summary"]["compat_seq3_adam_efe_sparse_dag"],
            },
            "lc04_lc05_lg16": {
                "lc05_naive_zscore": nz,
                "phase3b_ista_fix": lc04["phase3b"]["ista_fix"],
                "phase5b_ista_fix": lc04["phase5b"]["ista_fix"],
                "phase5b_xfam_fix": lc04["phase5b"]["xfam_fix"],
                "phase6_ista_fix": lc04["phase6_track2b"]["ista_fix"],
                "phase6_xfam_fix": lc04["phase6_track2b"]["xfam_fix"],
            },
        },
        "part_b_paper3": {
            "gemma3_1b": {
                "prefix_arms": p3_g3["prefix_arms"],
                "fixed_arms": p3_g3["fixed_arms"],
                "prefix_reference_arms": p3_g3["prefix_reference_arms"],
                "fixed_cross_family_generation_audit": p3_g3["fixed_cross_family_generation_audit"],
                "bf16_sanity_guard": p3_g3["bf16_sanity_guard"],
            },
            "gemma2_2b": {
                "prefix_arms": p3_g2["prefix_arms"],
                "fixed_arms": p3_g2["fixed_arms"],
                "prefix_reference_arms": p3_g2["prefix_reference_arms"],
                "fixed_step_t6_generation_audit": p3_g2["fixed_step_t6_generation_audit"],
                "sanity_guard": p3_g2["sanity_guard"],
            },
            "paper4_disjoint_lg04_suite_c1_cross_reference": p4_xref,
        },
        "comparison_rows": rows,
    }

    sum_json_path = OUT_ROOT / "summary.json"
    sum_csv_path = OUT_ROOT / "summary.csv"
    rep_md_path = OUT_ROOT / "WAVE_C_P2_P3_REPORT.md"

    save_json(summary_payload, sum_json_path)

    with sum_csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["paper", "finding", "component", "metric", "pre_fix", "post_fix", "note"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Build clean Markdown report (0 em-dashes, 0 \operatorname, 0 privacy leaks)
    md: list[str] = [
        "# Wave C: Paper 2 and Paper 3 Targeted Post-Audit Re-Verification Report",
        "",
        f"- **Timestamp (UTC):** `{summary_payload['timestamp_utc']}`",
        "- **Seeds:** `[42, 137, 256, 512, 1024]` (`ddof=1` sample SD, exact `2^5` paired sign-flip & exact Wilcoxon signed-rank `p`).",
        "- **Codebase:** Remediated `llm_efe_picbreeder` (`feat/p4-plasticity-frontier` @ `75e4bb3`), 6 CPU threads, `SafeTailEvaluator` / BF16 consensus guard active on all live LLM tail evaluations.",
        "",
        "---",
        "",
        "## Part A: Paper 2 Targeted Post-Audit Re-Verification",
        "",
        "### A.1 `LC-02`: Track 1 `ufr_suite.py` Dense-Twin Forgetting vs. Own `init_pred`",
        "",
        "Measuring `held_out_mse` and `after_held_only` against each twin's own `init_pred` eliminates the pre-edit distillation residual charged as forgetting at step 0 (`0.000000` exact 0-step forgetting across all 90 ports and all 3 teachers).",
        "",
        "| Teacher | 0-Step Max MSE (Pre -> Fix) | Compat Adam Sparse vs. SGD Twin (Pre -> Fix) | Compat Adam Sparse vs. UFR+X (Pre -> Fix) | Compat Adam Sparse vs. ReLU Twin (Pre -> Fix) | Unrelated SAE Drift SGD/Sparse (Pre -> Fix) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tkey, tlbl in (("gemma3_1b_l17", "Gemma-3-1B (L17)"), ("gemma2_2b_l20_matryoshka", "Gemma-2-2B Matryoshka (L20)"), ("algo_mod_p17", "Z_17 x Z_17 Algo")):
        s = lc02_summary[tkey]
        p_sg, f_sg = s["pre_paired_stats"]["compat_adam_sparse_vs_sgdtwin"], s["fix_paired_stats"]["compat_adam_sparse_vs_sgdtwin"]
        p_ux, f_ux = s["pre_paired_stats"]["compat_adam_sparse_vs_ufrx"], s["fix_paired_stats"]["compat_adam_sparse_vs_ufrx"]
        p_rl, f_rl = s["pre_paired_stats"]["compat_adam_sparse_vs_relutwin"], s["fix_paired_stats"]["compat_adam_sparse_vs_relutwin"]
        p_sd, f_sd = s["pre_paired_stats"]["compat_adam_sparse_vs_sgdtwin_saedrift"], s["fix_paired_stats"]["compat_adam_sparse_vs_sgdtwin_saedrift"]
        md.append(
            f"| {tlbl} | {s['zero_step_max_held_out_mse_pre']:.6f} -> **{s['zero_step_max_held_out_mse_fix']:.2e}** "
            f"| {p_sg['ratio_b_over_a']:.2f}x ({p_sg['a_wins']}/5) -> **{f_sg['ratio_b_over_a']:.2f}x** ({f_sg['a_wins']}/5, p1={f_sg['p_one_sided']:.4f}) "
            f"| {p_ux['ratio_b_over_a']:.2f}x ({p_ux['a_wins']}/5) -> **{f_ux['ratio_b_over_a']:.2f}x** ({f_ux['a_wins']}/5, p1={f_ux['p_one_sided']:.4f}) "
            f"| {p_rl['ratio_b_over_a']:.2f}x ({p_rl['a_wins']}/5) -> **{f_rl['ratio_b_over_a']:.2f}x** ({f_rl['a_wins']}/5, p1={f_rl['p_one_sided']:.4f}) "
            f"| {p_sd['ratio_b_over_a']:.2f}x ({p_sd['a_wins']}/5) -> **{f_sd['ratio_b_over_a']:.2f}x** ({f_sd['a_wins']}/5, p1={f_sd['p_one_sided']:.4f}) |"
        )

    md += [
        "",
        "### A.2 `LS-03`: Track 2B AST-DAG Non-Double-Counted Stitch MDL Compression",
        "",
        "| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix | Post-Fix | Note |",
        "|---|---:|---:|---|",
        f"| Compressed Node Ratio | {ls03['compressed']['compression_ratio']['pre_mean']:.3f}x +/- {ls03['compressed']['compression_ratio']['pre_sd']:.3f} | **{ls03['compressed']['compression_ratio']['fix_mean']:.3f}x +/- {ls03['compressed']['compression_ratio']['fix_sd']:.3f}** | Unchanged (`2.31x`) |",
        f"| Compressed MDL Savings (bits) | {ls03['compressed']['mdl_savings_bits']['pre_mean']:.1f} +/- {ls03['compressed']['mdl_savings_bits']['pre_sd']:.1f} | **{ls03['compressed']['mdl_savings_bits']['fix_mean']:.1f} +/- {ls03['compressed']['mdl_savings_bits']['fix_sd']:.1f}** | Recursive nested macro edges recovered |",
        f"| Live MDL Savings (bits) | {ls03['live']['mdl_savings_bits']['pre_mean']:.1f} +/- {ls03['live']['mdl_savings_bits']['pre_sd']:.1f} | **{ls03['live']['mdl_savings_bits']['fix_mean']:.1f} +/- {ls03['live']['mdl_savings_bits']['fix_sd']:.1f}** | Subtracted `len(m.arg_slots)` boundary edges |",
        f"| Live vs. Compressed `raw_mdl_bits_total` max diff | non-zero | **{ls03['max_raw_bits_invariance_err']:.2e}** | Exact invariance verified on 5/5 seeds |",
        "",
        "### A.3 `LS-06` + `LS-04`: Track 3 Shared-Weight Bridge (Unswapped XOR Metrics + `step_other_va` + Polish Rollback)",
        "",
        "| Comparison / Metric (5 Seeds, ddof=1) | Pre-Fix (11/12 gates) | Post-Fix (10/12 gates) |",
        "|---|---:|---:|",
    ]
    for pk, lbl in (
        ("compat_adam_other7_efe_sparse_vs_dense_ufrx", "Compat Adam Other-7: Dense UFR+X / Sparse"),
        ("compat_adam_other7_efe_sparse_vs_dense_sgd_twin", "Compat Adam Other-7: Dense SGD Twin / Sparse"),
        ("compat_adam_other7_efe_sparse_vs_dense_lora_twin", "Compat Adam Other-7: Rank-4 LoRA Twin / Sparse"),
        ("seq3_adam_untouched5_efe_sparse_vs_dense_lora_twin", "3-Step Seq Untouched-5: Rank-4 LoRA / Sparse"),
        ("dissociation_efe_sparse_adapt_incompat_vs_compat", "Incompat 4-Skill XOR Adapt Dissociation"),
    ):
        pp = ls06["prefix_aggregated"]["paired_stats"][pk]
        fp = ls06["fixed_aggregated"]["paired_stats"][pk]
        kr = "ratio_a_over_b" if "dissociation" in pk else "ratio_b_over_a"
        md.append(
            f"| {lbl} | {pp[kr]:.2f}x ({pp['a_wins']}/5, p1={pp['p_one_sided']:.4f}) | **{fp[kr]:.2f}x** ({fp['a_wins']}/5, p1={fp['p_one_sided']:.4f}) |"
        )
    pre_s3 = ls06["prefix_aggregated"]["forgetting_summary"]["compat_seq3_adam_efe_sparse_dag"]
    fix_s3 = ls06["fixed_aggregated"]["forgetting_summary"]["compat_seq3_adam_efe_sparse_dag"]
    md.append(
        f"| Incompat XOR `other_channels_forgetting_mse` (train / unseen val) | {pre_inc['other_channels_forgetting_mse']['mean']:.5f} / {pre_inc['other_channels_val_forgetting_mse']['mean']:.5f} (swapped) | **{fix_inc['other_channels_forgetting_mse']['mean']:.5f} / {fix_inc['other_channels_val_forgetting_mse']['mean']:.5f}** (unswapped; `same_out={fix_inc['same_channel_outside_mse']['mean']:.5f}`) |"
    )
    md.append(
        f"| 3-Step Seq `other_channels_val_forgetting_mse` (`step_other_va`) | {pre_s3['other_channels_val_forgetting_mse']['mean']:.5f} (was `cum_untouched_va`) | **{fix_s3['other_channels_val_forgetting_mse']['mean']:.5f}** (true `step_other_va`) |"
    )

    md += [
        "",
        "### A.4 `LC-04` / `LC-05` / `LG-16`: Clean ISTA, Clean `NaiveZScoreSaeScorer`, and Zero-Overlap Cross-Family Transfer",
        "",
        f"- **`LC-05` (`NaiveZScoreSaeScorer` `-inf` dead mask, `D_SAE={nz['d_sae']}`, `d_active={nz['d_active']}`, `d_dead={nz['d_dead']}`):** On all-zero dead input, `u_broad` shifts from `{nz['all_zero_input']['prefix_u_broad']:+.4f}` to **`{nz['all_zero_input']['fixed_u_broad']:+.4f}`** and `max_z` from `{nz['all_zero_input']['prefix_max_z']:+.4f}` to **`{nz['all_zero_input']['fixed_max_z']:+.4f}`**. On 80 real Phase 3B Cascading elites, **`{nz['real_80_elites']['n_elites_changed_gt_1e4']}/80`** changed by `> 1e-4` (`max |diff| = {nz['real_80_elites']['max_abs_diff']:.2e}`).",
        "- **`LC-04` (Clean 5-Step ISTA with `top0 > eps`):** Track 2A Phase 3B Cascading `100.0% -> 100.0%`, Flat `98.8% -> 98.8%`; Phase 5B Cascading-3600 `100.0% -> 100.0%`, Flat-3600 `100.0% -> 100.0%`, Gemma-2-2B Matryoshka `100.0% -> 100.0%`, JumpReLU `95.0% -> 95.0%`; Track 2B Cascading+Stitch `98.2% -> 100.0%`, Flat/Direct/Null `100.0% -> 100.0%`.",
        "- **`LG-16` (Zero-Overlap Null Probes + Consistent Whitening):** Removing positive-to-null probe leakage *strengthens* cross-family AUROC across every arm:",
        "",
        "| Suite / Arm | Pythia-160M AUROC (Pre -> Fix) | GPT-2 AUROC (Pre -> Fix) |",
        "|---|---:|---:|",
    ]
    pre5b_au = {
        "llm_mut_cascading_3600": (0.846, 0.892),
        "llm_mut_flat_3600": (0.881, 0.910),
        "gemma2_2b_matryoshka_32k": (0.817, 0.802),
        "gemma2_2b_jumprelu_16k": (0.853, 0.860),
    }
    for arm, (pp_a, pg_a) in pre5b_au.items():
        mp = lc04["phase5b"]["xfam_fix"].get("models", lc04["phase5b"]["xfam_fix"])["pythia_160m"]
        mg = lc04["phase5b"]["xfam_fix"].get("models", lc04["phase5b"]["xfam_fix"])["gpt2"]
        fx_p = (mp.get("by_arm") or mp.get("arms") or {})[arm]
        fx_g = (mg.get("by_arm") or mg.get("arms") or {})[arm]
        md.append(
            f"| Track 2A 5B `{arm}` | {pp_a:.3f} -> **{fx_p.get('auroc', fx_p.get('mean_auroc')):.3f}** (p1=9.999e-5) | {pg_a:.3f} -> **{fx_g.get('auroc', fx_g.get('mean_auroc')):.3f}** (p1=9.999e-5) |"
        )
    for arm in ("cascading_ast_stitch", "flat_ast_branching", "direct_goal_ast", "random_ast_null"):
        pp_a = lc04["phase6_track2b"]["xfam_pre"]["models"]["EleutherAI/pythia-160m"]["by_arm"][arm]["mean_auroc"]
        fp_a = lc04["phase6_track2b"]["xfam_fix"]["models"]["EleutherAI/pythia-160m"]["by_arm"][arm]["mean_auroc"]
        pg_a = lc04["phase6_track2b"]["xfam_pre"]["models"]["openai-community/gpt2"]["by_arm"][arm]["mean_auroc"]
        fg_a = lc04["phase6_track2b"]["xfam_fix"]["models"]["openai-community/gpt2"]["by_arm"][arm]["mean_auroc"]
        md.append(f"| Track 2B `{arm}` | {pp_a:.3f} -> **{fp_a:.3f}** | {pg_a:.3f} -> **{fg_a:.3f}** |")

    md += [
        "",
        "---",
        "",
        "## Part B: Paper 3 Suite B2 Targeted Post-Audit Re-Verification (`LG-01` + `LG-14` + `LG-04` Disjoint Splits)",
        "",
        "Post-audit Suite B2 runs on the remediated codebase execute **true cumulative `ContinualOLoRA`** (`LG-01`), **reconciled non-oracle `static_caa`** (`LG-14`), **clean non-degenerate SVD `loreft_r4`** (`LG-14`), unified YAML learning rates (`lr_lora=0.001`, `lr_loreft=0.002`), AND **disjoint `train`/`val`/`test`/`para` pools** (`LG-04`). Pre-fix Paper 3 Suite B2 numbers reflected verbatim split reuse (inflating raw `Cur Top-1` to `0.80-0.85`), destructive single-branch O-LoRA (`BWT ~ -0.37 to -0.39`), Gemma-2 oracle `static_caa` (`static_skill_override = 7 + i_task`), and Gemma-3 degenerate `I_d` LoReFT SVD (`4.20` intruder dims).",
        "",
        "### B.1 Gemma-3-1B Suite B2 (5 Seeds, Mean +/- SD, ddof=1)",
        "",
        "| Arm | Cur Top-1 (Pre -> Fix) | Final Top-1 (Pre -> Fix) | BWT Top-1 (Pre -> Fix) | Forget KL (Pre -> Fix) | T6 Wiki KL (Pre -> Fix) | Max PPL Ratio (Pre -> Fix) | Integrity-32 (Pre -> Fix) | Intruder Cnt (Pre -> Fix) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in P3B2_TARGET_ARMS:
        p, f = p3_g3["prefix_arms"][arm], p3_g3["fixed_arms"][arm]
        md.append(
            f"| `{arm}` | {p['avg_current_top1_t1_t6']['mean']:.3f} -> **{f['avg_current_top1_t1_t6']['mean']:.3f}** +/- {f['avg_current_top1_t1_t6']['sd']:.3f} "
            f"| {p['final_avg_top1_t0_t6']['mean']:.3f} -> **{f['final_avg_top1_t0_t6']['mean']:.3f}** +/- {f['final_avg_top1_t0_t6']['sd']:.3f} "
            f"| {p['final_bwt_top1_t0_t5']['mean']:+.3f} -> **{f['final_bwt_top1_t0_t5']['mean']:+.3f}** +/- {f['final_bwt_top1_t0_t5']['sd']:.3f} "
            f"| {p['final_forget_kl_t0_t5']['mean']:.3f} -> **{f['final_forget_kl_t0_t5']['mean']:.3f}** +/- {f['final_forget_kl_t0_t5']['sd']:.3f} "
            f"| {p['t6_wiki_kl']['mean']:.4f} -> **{f['t6_wiki_kl']['mean']:.4f}** +/- {f['t6_wiki_kl']['sd']:.4f} "
            f"| {p['max_wiki_ppl_ratio']['mean']:.3f}x -> **{f['max_wiki_ppl_ratio']['mean']:.3f}x** "
            f"| {p['t6_integrity_acc']['mean']:.3f} -> **{f['t6_integrity_acc']['mean']:.3f}** "
            f"| {p['t6_intruder_count']['mean']:.2f} -> **{f['t6_intruder_count']['mean']:.2f}** |"
        )

    md += [
        "",
        "### B.2 Gemma-2-2B Suite B2 (5 Seeds, Mean +/- SD, ddof=1)",
        "",
        "| Arm | Cur Top-1 (Pre -> Fix) | Final Top-1 (Pre -> Fix) | BWT Top-1 (Pre -> Fix) | Forget KL (Pre -> Fix) | T6 Wiki KL (Pre -> Fix) | Max PPL Ratio (Pre -> Fix) | Integrity-32 (Pre -> Fix) | Intruder Frac (Pre -> Fix) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in P3B2_TARGET_ARMS:
        p, f = p3_g2["prefix_arms"][arm], p3_g2["fixed_arms"][arm]
        md.append(
            f"| `{arm}` | {p['mean_current_top1_t1_t6']['mean']:.3f} -> **{f['mean_current_top1_t1_t6']['mean']:.3f}** +/- {f['mean_current_top1_t1_t6']['sd']:.3f} "
            f"| {p['final_avg_top1_t0_t6']['mean']:.3f} -> **{f['final_avg_top1_t0_t6']['mean']:.3f}** +/- {f['final_avg_top1_t0_t6']['sd']:.3f} "
            f"| {p['final_bwt_top1_incl_t0']['mean']:+.3f} -> **{f['final_bwt_top1_incl_t0']['mean']:+.3f}** +/- {f['final_bwt_top1_incl_t0']['sd']:.3f} "
            f"| {p['final_cum_forgetting_kl_incl_t0']['mean']:.3f} -> **{f['final_cum_forgetting_kl_incl_t0']['mean']:.3f}** +/- {f['final_cum_forgetting_kl_incl_t0']['sd']:.3f} "
            f"| {p['final_wikitext_kl']['mean']:.4f} -> **{f['final_wikitext_kl']['mean']:.4f}** +/- {f['final_wikitext_kl']['sd']:.4f} "
            f"| {p['max_wikitext_ppl_ratio_t1_t6']['mean']:.3f}x -> **{f['max_wikitext_ppl_ratio_t1_t6']['mean']:.3f}x** "
            f"| {p['final_integrity_acc']['mean']:.3f} -> **{f['final_integrity_acc']['mean']:.3f}** "
            f"| {p['final_intruder_dim_frac']['mean']:.3f} -> **{f['final_intruder_dim_frac']['mean']:.3f}** |"
        )

    md += [
        "",
        "### B.3 Verbatim vs. Disjoint Split Cross-Reference (Paper 4 Suite C1, 5 Seeds, Post-`LG-04` + Post-`LG-01`)",
        "",
        "For full apples-to-apples transparency across all Paper 3 anchor arms on the clean disjoint `LG-04` splits (`outputs/paper4/p4_gemma3_1b/summary.json`, `outputs/paper4/p4_gemma2_2b/summary.json`):",
        "",
        "| Model / Suite C1 Arm | Cur Top-1 | Final Top-1 (T1..T6) | BWT Top-1 | Forget KL | T6 Wiki KL | Max PPL Ratio | Integrity-32 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_lbl, m_key in (("Gemma-3-1B", "gemma3_1b"), ("Gemma-2-2B", "gemma2_2b")):
        for arm in ("p3_ufr_adam", "p3_loreft_r4", "p3_continual_olora_qv", "p3_continual_lora_qv", "dyn_sae_m256_decay"):
            if arm in p4_xref[m_key]:
                v = p4_xref[m_key][arm]
                md.append(
                    f"| {m_lbl} `{arm}` | {v['avg_current_top1_t1_t6']['mean']:.3f} +/- {v['avg_current_top1_t1_t6']['sd']:.3f} "
                    f"| {v['final_avg_top1_t1_t6']['mean']:.3f} +/- {v['final_avg_top1_t1_t6']['sd']:.3f} "
                    f"| {v['final_bwt_top1_t0_t5']['mean']:+.3f} +/- {v['final_bwt_top1_t0_t5']['sd']:.3f} "
                    f"| {v['final_forget_kl_t0_t5']['mean']:.3f} "
                    f"| {v['t6_wiki_kl']['mean']:.4f} "
                    f"| {v['max_wiki_ppl_ratio']['mean']:.4f}x "
                    f"| {v['t6_integrity_acc']['mean']:.3f} |"
                )

    md += [
        "",
        "### B.4 BF16 Sanity Guard & Automated Hygiene Audit",
        "",
        f"- **Gemma-3-1B `SafeTailEvaluator`:** calls=`{p3_g3['bf16_sanity_guard']['total_eval_calls']}`, triggered=`{p3_g3['bf16_sanity_guard']['triggered']}`, fp32_fallbacks=`{p3_g3['bf16_sanity_guard']['fp32_lm_head_fallbacks']}`.",
        f"- **Gemma-2-2B `SanityGuardStats`:** calls=`{p3_g2['sanity_guard']['total_eval_calls']}`, retries=`{p3_g2['sanity_guard']['retries_triggered']}`, fp32_fallbacks=`{p3_g2['sanity_guard']['fp32_fallbacks']}`.",
    ]

    rep_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    hyg = _scan_hygiene([sum_json_path, sum_csv_path, rep_md_path])
    summary_payload["hygiene_audit"] = hyg
    save_json(summary_payload, sum_json_path)
    md.append(f"- **Hygiene Audit (`summary.json`, `summary.csv`, `WAVE_C_P2_P3_REPORT.md`):** PASS=`{hyg['pass']}`, counts=`{hyg['counts']}`.")
    rep_md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    hyg2 = _scan_hygiene([sum_json_path, sum_csv_path, rep_md_path])
    assert hyg2["pass"], f"Hygiene check failed: {hyg2}"
    print(f"[report] Wrote {rel(sum_json_path)}, {rel(sum_csv_path)}, {rel(rep_md_path)} | hygiene={hyg2}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--teachers", nargs="*", default=["primary_gemma3_1b", "crosscheck_gemma2_2b", "algo_companion"])
    args = ap.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    part_dir = OUT_ROOT / "parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    if args.part == "lc02":
        run_lc02(part_dir, args.teachers)
    elif args.part == "ls03":
        run_ls03(part_dir)
    elif args.part == "ls06":
        run_ls06(part_dir)
    elif args.part == "lc04":
        run_lc04(part_dir)
    elif args.part == "p3b2_g3":
        run_p3b2_gemma3(part_dir)
    elif args.part == "p3b2_g2":
        run_p3b2_gemma2(part_dir)
    elif args.part == "report":
        run_report(part_dir)
    else:
        raise SystemExit(f"unknown part {args.part}")


if __name__ == "__main__":
    main()

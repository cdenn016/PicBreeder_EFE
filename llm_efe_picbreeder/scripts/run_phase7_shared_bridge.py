"""Phase 7 (Track 3): Shared-Weight Modular UFR Neural Bridge — Multi-Seed Runner & Report.

Closes the architectural bridge between Track 1 (weight-space ``UFR+X`` on NEAT)
and Track 2A (autonomously evolved coherent English concepts in frozen
``Gemma-3-1B L17 + Gemma Scope 2`` space):

1. Encodes all autonomously evolved Track-2A coherent propositions + clean
   WikiText-2 train + strictly held-out unseen WikiText-2 val+test passages ONCE
   via frozen ``Gemma-3-1B (L17)`` + ``Gemma Scope 2 (16k)`` + Phase-0 whitening
   (cached under ``outputs/paper2/phase7_shared_bridge/cache/``).
2. For each of 5 matched seeds ``[42, 137, 256, 512, 1024]`` (resumable via
   ``--resume`` per-seed checkpoints under ``outputs/paper2/phase7_shared_bridge/runs/``):
   - Extracts the seed's top ``C_bridge = 8`` autonomously discovered Track-2A
     concepts and train-fitted frozen ZCA-whitened inputs ``X in R^{N x 8}``.
   - Evolves ONE unified 8-output shared-weight NEAT DAG under BOTH arms at exact
     matched evaluation budget:
       * Arm 1 (``efe_modular_router``): Active Inference BALD + Incremental
         Concept Recruitment + mandatory ``ddof=0`` Split-Corpus EoT + Connection
         Parsimony.
       * Arm 2 (``direct_multitask_neat``): Fixed-goal joint multi-concept MSE
         from Gen 0 (``lambda_epi = 0``, ``lambda_conn = 0``).
   - Verifies exact lossless multi-output ``LayerizedDAG`` ports (``max|Delta| <= 1e-5``)
     and trains 3 behavioral-parity dense shared-weight twins (Twin A
     ``dense_ufr_plus_x``, Twin B ``dense_sgd_twin``, Twin C ``dense_lora_twin``).
   - Audits Novel Internal Maps (``|rho| <= 0.98``), Structural ``Q_reach`` &
     Functional ``Q_func`` Modularity, Held-Out WikiText ``R^2``, and the full
     5-model x 2-optimizer x 3-protocol true shared-weight ``UFR+X`` continual-edit
     forgetting double-dissociation (incl. Rank-4 LoRA & Prop. 6 Step-1/Step-2
     off-support awakening).
3. Computes exact statistics over the ``n`` seeds (``ddof=1`` SD, raw-float ratios, paired ``k/n``
   wins, exact ``2^n`` sign-flip p-values, paired-t 95% intervals),
   generates ``phase7_shared_bridge.png``, ``summary.json``, ``summary.csv``,
   ``PHASE7_SHARED_BRIDGE_REPORT.md``, and runs an automated zero-leak audit.
"""

from __future__ import annotations

import os

# CRITICAL: Enforce 6-thread Zen 5 CCD pinning & suppress TF overhead BEFORE torch/transformers
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.provenance import build_provenance
from llm_efe_picbreeder.diagnostics.h4_gates import null_pass_rate, required_wins
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.diagnostics.stage2_controls import (
    PARITY_PSNR_MIN_DB,
    PARITY_R2_MIN,
    build_control_comparison_block,
    common_adaptation_level,
    matched_adaptation_comparison,
    port_parity_record,
    render_control_comparison_markdown,
    render_matched_adaptation_markdown,
    summarize_port_parity,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import paired_seed_stats
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    Track1CircuitEvaluator,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import (
    LEARNED_R2_MIN,
    Track3EvolutionConfig,
    analyze_router_modularity_and_maps,
    build_behavioral_parity_twins,
    build_seed_bridge_dataset,
    compute_per_concept_r2,
    extract_or_load_track3_corpus_cache,
    outputs_without_input_path,
    run_shared_bridge_adaptation_sweep,
    run_shared_bridge_forgetting_suite,
    run_shared_router_evolution,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PKG_ROOT / "configs" / "phase7_shared_bridge.yaml"


# ---------------------------------------------------------------------------
# Path Hygiene, Atomic I/O & Zero-Leak Guard
# ---------------------------------------------------------------------------


def to_repo_rel_posix(path: Path) -> str:
    """Path relative to this checkout; for a folder outside it, the last three parts only."""
    full = path.resolve()
    root = REPO_ROOT.resolve()
    return full.relative_to(root).as_posix() if full.is_relative_to(root) else "/".join(full.parts[-3:])


def _json_sanitize(obj: Any) -> Any:
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(payload), f, indent=2)
    os.replace(tmp, path)


def check_zero_leaks(paths: Sequence[Path]) -> dict[str, Any]:
    home_user = Path.home().name
    patterns: list[tuple[str, re.Pattern[str]]] = [
        ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
        ("win_users_bs", re.compile(r"[A-Za-z]:\\Users", re.IGNORECASE)),
        ("win_users_fs", re.compile(r"[A-Za-z]:/Users", re.IGNORECASE)),
        ("win_anaconda", re.compile(r"[A-Za-z]:[\\/]anaconda", re.IGNORECASE)),
    ]
    if home_user and len(home_user) >= 3:
        patterns.append(("home_user", re.compile(re.escape(home_user), re.IGNORECASE)))

    hits: list[dict[str, str]] = []
    scanned = 0
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        if p.suffix.lower() not in (".json", ".csv", ".md", ".yaml", ".yml", ".txt", ".py"):
            continue
        scanned += 1
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in patterns:
            if pat.search(text):
                hits.append({"file": to_repo_rel_posix(p), "pattern": label})
    return {
        "scanned_files": scanned,
        "leak_count": len(hits),
        "hits": hits,
        "passed": len(hits) == 0,
    }


def _sample_mean_sd(vals: Sequence[float]) -> tuple[float, float]:
    xs = [float(v) for v in vals]
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    m = sum(xs) / n
    if n == 1:
        return float(m), 0.0
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return float(m), float(math.sqrt(max(0.0, var)))


# ---------------------------------------------------------------------------
# Per-Seed Benchmark Execution
# ---------------------------------------------------------------------------


def run_single_seed(
    seed: int,
    corpus_cache: dict[str, Any],
    cfg: dict[str, Any],
    *,
    phase3b_runs_dir: Path,
    stored_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 7 Track-3 shared-weight bridge audit for one seed.

    With ``stored_run``, the record of an earlier run of this seed, both evolved routers are taken from it and
    only what follows the evolution is done again.
    """
    t0 = time.perf_counter()
    t_cfg = cfg["teacher"]
    e_cfg = cfg["evolution"]
    a_cfg = cfg["audit"]

    ds = build_seed_bridge_dataset(
        corpus_cache,
        phase3b_runs_dir=phase3b_runs_dir,
        seed=int(seed),
        num_concepts=int(t_cfg.get("num_concepts", 8)),
        d_epi=int(t_cfg.get("d_epi", 32)),
        zca_eps=float(t_cfg.get("zca_eps", 1e-4)),
        input_basis=str(t_cfg.get("input_basis", "target_encoder")),
    )

    evo_cfg = Track3EvolutionConfig(
        pop_size=int(e_cfg.get("pop_size", 64)),
        num_generations=int(e_cfg.get("num_generations", 320)),
        num_parents=int(e_cfg.get("num_parents", 14)),
        elitism=int(e_cfg.get("elitism", 3)),
        init_hidden_nodes=int(e_cfg.get("init_hidden_nodes", 4)),
        init_edges_per_hidden=int(e_cfg.get("init_edges_per_hidden", 2)),
        max_nodes=int(e_cfg.get("max_nodes", 40)),
        max_conns=int(e_cfg.get("max_conns", 84)),
        weight_mutate_rate=float(e_cfg.get("weight_mutate_rate", 0.28)),
        weight_mutate_power=float(e_cfg.get("weight_mutate_power", 0.35)),
        bias_mutate_rate=float(e_cfg.get("bias_mutate_rate", 0.25)),
        bias_mutate_power=float(e_cfg.get("bias_mutate_power", 0.28)),
        activation_mutate_rate=float(e_cfg.get("activation_mutate_rate", 0.14)),
        add_conn_rate=float(e_cfg.get("add_conn_rate", 0.24)),
        add_node_rate=float(e_cfg.get("add_node_rate", 0.16)),
        toggle_conn_rate=float(e_cfg.get("toggle_conn_rate", 0.08)),
        crossover_rate=float(e_cfg.get("crossover_rate", 0.45)),
        localized_node_mut_prob=float(e_cfg.get("localized_node_mut_prob", 0.50)),
        prune_weak_rate=float(e_cfg.get("prune_weak_rate", 0.12)),
        lambda_epi_start=float(e_cfg.get("lambda_epi_start", 0.35)),
        lambda_epi_end=float(e_cfg.get("lambda_epi_end", 0.05)),
        lambda_conn=float(e_cfg.get("lambda_conn", 0.0045)),
        min_floor_weight=float(e_cfg.get("min_floor_weight", 0.25)),
        recruit_interval=int(e_cfg.get("recruit_interval", 26)),
        boltzmann_beta=float(e_cfg.get("boltzmann_beta", 3.0)),
        rff_dim=int(e_cfg.get("rff_dim", 256)),
        sigma0_sq=float(e_cfg.get("sigma0_sq", 0.05)),
        alpha_jit=float(e_cfg.get("alpha_jit", 1.5)),
        outputs_reach_inputs=bool(e_cfg.get("outputs_reach_inputs", False)),
        curriculum=bool(e_cfg.get("curriculum", True)),
        floor_term=bool(e_cfg.get("floor_term", True)),
        split_halves=bool(e_cfg.get("split_halves", True)),
        sampled_parents=bool(e_cfg.get("sampled_parents", True)),
        device="cpu",
    )

    if stored_run is None:
        print(
            f"[seed={seed}] Evolving Arm 1 (efe_modular_router) & Arm 2 (direct_multitask_neat) "
            f"({evo_cfg.pop_size}x{evo_cfg.num_generations}={evo_cfg.pop_size * evo_cfg.num_generations} evals/arm)...",
            flush=True,
        )
        res_efe = run_shared_router_evolution(ds, arm="efe_modular_router", cfg=evo_cfg, seed=seed)
        res_dir = run_shared_router_evolution(ds, arm="direct_multitask_neat", cfg=evo_cfg, seed=seed)
        efe_genome, dir_genome = res_efe.best_genome, res_dir.best_genome
        evolution = {"efe_modular_router": res_efe.to_summary_dict(), "direct_multitask_neat": res_dir.to_summary_dict()}
        print(
            f"  [seed={seed}] EFE: tr_R2={res_efe.train_r2_mean:.3f} val_R2={res_efe.val_r2_mean:.3f} "
            f"nodes={efe_genome.num_nodes} conns={efe_genome.num_enabled_conns} ({res_efe.wall_time_s:.1f}s) | "
            f"Direct: tr_R2={res_dir.train_r2_mean:.3f} val_R2={res_dir.val_r2_mean:.3f} "
            f"nodes={dir_genome.num_nodes} conns={dir_genome.num_enabled_conns} ({res_dir.wall_time_s:.1f}s)",
            flush=True,
        )
    else:
        if int(stored_run["seed"]) != int(seed):
            raise ValueError(f"stored run of seed {stored_run['seed']} given for seed {seed}")
        efe_genome, dir_genome = (Genome.from_dict(stored_run["genomes"][a]) for a in ("efe_modular_router", "direct_multitask_neat"))
        evolution = stored_run["evolution"]
        print(f"[seed={seed}] Both evolved routers taken from the stored run.", flush=True)

    # Lossless multi-output LayerizedDAG port of Direct NEAT as well
    atol = float(a_cfg.get("layerize_atol", 1e-5))
    ev = Track1CircuitEvaluator(num_inputs=ds.num_inputs, num_outputs=ds.num_concepts, output_mode="sigmoid")
    x_all = torch.cat([ds.x_train, ds.x_val], dim=0)
    lay_dir = LayerizedDAG(
        dir_genome,
        num_inputs=ds.num_inputs,
        num_outputs=ds.num_concepts,
        output_mode="sigmoid",
        device="cpu",
    )
    dir_port_max_diff = lay_dir.verify_equivalence(dir_genome, ev, x_all, atol=atol, strict=True)

    # Lossless port of EFE + train Behavioral-Parity Twins A, B, C
    t_tw = time.perf_counter()
    twins = build_behavioral_parity_twins(
        efe_genome,
        ds,
        atol=atol,
        twin_steps=int(a_cfg.get("twin_steps", 2000)),
        twin_polish_steps=int(a_cfg.get("twin_polish_steps", 1000)),
        twin_lr=float(a_cfg.get("twin_lr", 1.2e-2)),
        max_restarts=int(a_cfg.get("twin_max_restarts", 3)),
        lora_min_hidden_width=int(a_cfg.get("lora_min_hidden_width", 16)),
        seed=seed,
        device="cpu",
        count_all_twin_units=bool(a_cfg.get("count_all_twin_units", False)),
    )
    tw_time = time.perf_counter() - t_tw

    lay_efe = twins["layerized_evolved"]
    sgd_twin = twins["dense_sgd_twin"]
    lora_twin = twins["dense_lora_twin"]

    # Held-out real WikiText R^2 across ALL 5 shared-weight architectures
    def _eval_real_r2(model: Any) -> dict[str, Any]:
        with torch.no_grad():
            p_tr = model(ds.x_train)
            p_va = model(ds.x_val)
            r2_tr = compute_per_concept_r2(p_tr, ds.y_train)
            r2_va = compute_per_concept_r2(p_va, ds.y_val)
            return {
                "train_r2_mean": float(r2_tr.mean().item()),
                "val_r2_mean": float(r2_va.mean().item()),
                "val_r2_per_concept": [float(v) for v in r2_va.tolist()],
                "train_mse": float(F.mse_loss(p_tr, ds.y_train).item()),
                "val_mse": float(F.mse_loss(p_va, ds.y_val).item()),
            }

    real_generalization = {
        "efe_modular_router": _eval_real_r2(lay_efe),
        "direct_multitask_neat": _eval_real_r2(lay_dir),
        "dense_ufr_plus_x": _eval_real_r2(twins["dense_ufr_plus_x"]),
        "dense_sgd_twin": _eval_real_r2(sgd_twin),
        "dense_lora_twin": _eval_real_r2(lora_twin),
    }

    # Structural & Functional Modularity + Novel Internal Maps (|rho| <= 0.98). Configurations without the
    # key count the output nodes in hidden layers of the layered form as hidden units, as the stored runs do.
    count_output_nodes = bool(a_cfg.get("count_output_nodes_as_hidden", True))
    mod_efe = analyze_router_modularity_and_maps(
        "efe_modular_router", lay_efe, ds.x_train, genome=efe_genome, count_output_nodes=count_output_nodes
    )
    mod_dir = analyze_router_modularity_and_maps(
        "direct_multitask_neat", lay_dir, ds.x_train, genome=dir_genome, count_output_nodes=count_output_nodes
    )
    mod_sgd = analyze_router_modularity_and_maps(
        "dense_sgd_twin", sgd_twin, ds.x_train, genome=None, count_output_nodes=count_output_nodes
    )
    mod_lora = analyze_router_modularity_and_maps(
        "dense_lora_twin", lora_twin, ds.x_train, genome=None, count_output_nodes=count_output_nodes
    )

    # Configurations without this key choose the edited concepts as registered, without checking that
    # the evolved routers have learned them.
    r2_min_cfg = a_cfg.get("edit_learned_r2_min")
    edit_learned_r2_min = None if r2_min_cfg is None else float(r2_min_cfg)
    # Without this key the XOR edit takes channels 0 to 3, learned or not.
    xor_on_learned = bool(a_cfg.get("xor_edit_on_learned_channels", False))

    # Full 5-model x 2-optimizer x 3-protocol TRUE shared-weight UFR+X forgetting suite
    t_fg = time.perf_counter()
    forgetting = run_shared_bridge_forgetting_suite(
        efe_genome,
        dir_genome,
        lay_efe,
        sgd_twin,
        lora_twin,
        ds,
        steps_single=int(a_cfg.get("forgetting_steps_single", 120)),
        steps_seq3=int(a_cfg.get("forgetting_steps_seq3", 100)),
        lr_adam=float(a_cfg.get("forgetting_lr_adam", 5e-3)),
        lr_sgd=float(a_cfg.get("forgetting_lr_sgd", 8e-2)),
        lr_lora_adam=float(a_cfg.get("forgetting_lr_lora_adam", 8e-3)),
        lora_rank=int(a_cfg.get("lora_rank", 4)),
        lora_alpha=float(a_cfg.get("lora_alpha", 8.0)),
        seed=seed,
        edit_learned_r2_min=edit_learned_r2_min,
        xor_on_learned_channels=xor_on_learned,
    )
    fg_time = time.perf_counter() - t_fg

    # Stage 2 control 1: parity record of this seed's port (one EFE port, twins B and C).
    par_cfg = dict(a_cfg.get("parity_exclusion", {}) or {})
    port_parity = port_parity_record(
        {"sgd": twins["sgd_twin_parity"], "lora": twins["lora_twin_parity"]},
        r2_key=str(par_cfg.get("r2_key", "mean_concept_r2")),
        psnr_key="psnr",
        r2_min=float(par_cfg.get("r2_min", PARITY_R2_MIN)),
        psnr_min=float(par_cfg.get("psnr_min", PARITY_PSNR_MIN_DB)),
        required_twins=list(par_cfg.get("required_twins", ["sgd", "lora"])),
    )

    # Stage 2 control 2: learning-rate x step-count sweep for matched-adaptation forgetting (opt-in).
    ma_cfg = dict(a_cfg.get("matched_adaptation", {}) or {})
    adaptation_sweep: dict[str, Any] | None = None
    if bool(ma_cfg.get("enabled", False)):
        adaptation_sweep = run_shared_bridge_adaptation_sweep(
            efe_genome,
            dir_genome,
            lay_efe,
            sgd_twin,
            lora_twin,
            ds,
            lrs_adam=[float(x) for x in ma_cfg["lrs_adam"]],
            lrs_sgd=[float(x) for x in ma_cfg["lrs_sgd"]],
            step_grid=[int(x) for x in ma_cfg["steps"]],
            lora_rank=int(a_cfg.get("lora_rank", 4)),
            lora_alpha=float(a_cfg.get("lora_alpha", 8.0)),
            seed=seed,
            edit_learned_r2_min=edit_learned_r2_min,
            xor_on_learned_channels=xor_on_learned,
            edits=ma_cfg.get("edits"),  # without the key the single edit under both optimizers
        )

    fg_r = forgetting["results"]
    print(
        f"  [seed={seed}] Ports max|d|={max(twins['max_port_diff'], dir_port_max_diff):.2e} | "
        f"Parity R2: SGD={twins['sgd_twin_parity']['mean_concept_r2']:.4f} LoRA={twins['lora_twin_parity']['mean_concept_r2']:.4f} ({tw_time:.1f}s) | "
        f"Q_reach: EFE={mod_efe.q_reach:.3f} (spec1-2={mod_efe.specialized_1_2_frac:.2f}) vs Dir={mod_dir.q_reach:.3f} | "
        f"Compat-Adam Other-7 MSE: Sp={fg_r['compat_single_adam_efe_sparse_dag']['other_channels_forgetting_mse']:.6f}, "
        f"UFRX={fg_r['compat_single_adam_dense_ufr_plus_x']['other_channels_forgetting_mse']:.6f}, "
        f"SGDTw={fg_r['compat_single_adam_dense_sgd_twin']['other_channels_forgetting_mse']:.6f}, "
        f"LoRA={fg_r['compat_single_adam_dense_lora_twin']['other_channels_forgetting_mse']:.6f}, "
        f"Dir={fg_r['compat_single_adam_direct_neat_sparse']['other_channels_forgetting_mse']:.6f} ({fg_time:.1f}s)",
        flush=True,
    )

    return {
        "seed": int(seed),
        "teacher_name": ds.teacher_name,
        "corpus_source": ds.corpus_source,
        "n_train": ds.n_train,
        "n_val": ds.n_val,
        "n_evolved_track2a": int(ds.is_evolved_train.sum().item()),
        "concepts": [c.to_dict() for c in ds.concepts],
        "evolution": evolution,
        "genomes": {
            "efe_modular_router": efe_genome.to_dict(),
            "direct_multitask_neat": dir_genome.to_dict(),
        },
        "ports_and_parity": {
            "efe_layerize_max_diff": float(twins["max_port_diff"]),
            "efe_diff_dag_max_diff": float(twins["diff_dag_max_diff"]),
            "direct_layerize_max_diff": float(dir_port_max_diff),
            "sgd_twin_parity": twins["sgd_twin_parity"],
            "lora_twin_parity": twins["lora_twin_parity"],
            "port_parity": port_parity,
        },
        "real_generalization": real_generalization,
        "modularity_and_maps": {
            "efe_modular_router": mod_efe.to_dict(),
            "direct_multitask_neat": mod_dir.to_dict(),
            "dense_sgd_twin": mod_sgd.to_dict(),
            "dense_lora_twin": mod_lora.to_dict(),
        },
        "functional_modularity_units": {
            "count_output_nodes_as_hidden": count_output_nodes,
            "count_all_twin_units": bool(a_cfg.get("count_all_twin_units", False)),
        },
        "forgetting": forgetting,
        "adaptation_sweep": adaptation_sweep,
        "wall_time_s": float(time.perf_counter() - t0),
    }


TRACK3_REFERENCE = "efe_modular_router"
TRACK3_CONTROLS: tuple[str, ...] = ("direct_multitask_neat", "dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin")
# Label of each arm in the forgetting suite and sweep.
TRACK3_FG_MODEL: dict[str, str] = {
    "efe_modular_router": "efe_sparse_dag",
    "direct_multitask_neat": "direct_neat_sparse",
    "dense_ufr_plus_x": "dense_ufr_plus_x",
    "dense_sgd_twin": "dense_sgd_twin",
    "dense_lora_twin": "dense_lora_twin",
}


def learned_channel_parity(run: dict[str, Any], par_cfg: dict[str, Any]) -> dict[str, Any]:
    r"""Twin parity of one seed with $R^2$ averaged over the channels that the router has learned.

    The registered rule averages $R^2$ over all eight outputs. An output that the router never learned hardly varies,
    so that a small absolute error of the twin on it gives a low $R^2$ and can exclude a twin that is close
    everywhere else. The PSNR threshold and the twins required are those of the registered rule.
    """
    thr = float(run["forgetting"].get("learned_r2_min", LEARNED_R2_MIN))
    learned = [c for c, v in enumerate(run["evolution"][TRACK3_REFERENCE]["train_r2_per_concept"]) if float(v) > thr]
    twins: dict[str, dict[str, Any]] = {}
    for name in ("sgd", "lora"):
        rec = run["ports_and_parity"][f"{name}_twin_parity"]
        r2s = [float(rec["per_concept_r2"][c]) for c in learned]
        twins[name] = {"r2": sum(r2s) / len(r2s) if r2s else float("nan"), "psnr": rec["psnr"]}
    return port_parity_record(
        twins,
        r2_min=float(par_cfg.get("r2_min", PARITY_R2_MIN)),
        psnr_min=float(par_cfg.get("psnr_min", PARITY_PSNR_MIN_DB)),
        required_twins=list(par_cfg.get("required_twins", ["sgd", "lora"])),
    )


SWEEP_INTERFERENCE: tuple[str, ...] = (
    "interference",
    "interference_val",
    "interference_learned",
    "interference_learned_val",
    "interference_prev_edited",
)


def track3_matched_adaptation(seed_runs: Sequence[dict[str, Any]], seeds: Sequence[int], ma_cfg: dict[str, Any]) -> dict[str, Any]:
    """Interference at equal adaptation from the sweeps of ``seed_runs``, per edit, optimizer and set of channels.

    ``comparison`` interpolates linearly, ``comparison_power`` in the logarithms of both quantities; see
    :func:`interference_at_adaptation`. A seed without a value for a set of channels, or whose sweep was
    written before that set was recorded, is dropped from its comparisons.
    """
    include_origin = bool(ma_cfg.get("include_origin", True))
    inv = {v: k for k, v in TRACK3_FG_MODEL.items()}
    out: dict[str, Any] = {"include_origin": include_origin, "conditions": {}}
    for interf_key in SWEEP_INTERFERENCE:
        curves: dict[str, dict[str, dict[int, list[list[tuple[float, float]]]]]] = {}
        for r in seed_runs:
            per_cond: dict[str, dict[str, list[tuple[float, float]]]] = {}
            for p in (r.get("adaptation_sweep") or {}).get("points", []):
                if p.get(interf_key) is not None and p.get("adaptation") is not None:
                    per_cond.setdefault(f"{p['edit']}_{p['optimizer']}", {}).setdefault(inv[p["model_kind"]], []).append(
                        (float(p["adaptation"]), float(p[interf_key]))
                    )
            for cond, by_arm in per_cond.items():
                for arm, pts in by_arm.items():
                    curves.setdefault(cond, {}).setdefault(arm, {}).setdefault(int(r["seed"]), []).append(pts)
        for cond, cset in curves.items():
            if TRACK3_REFERENCE not in cset:
                continue
            levels = [float(x) for x in ma_cfg.get("levels", [0.25, 0.5, 0.75])]
            common = common_adaptation_level(cset, fraction=float(ma_cfg.get("common_level_fraction", 0.9)))
            if math.isfinite(common) and common > 0.0:
                levels.append(common)
            readings = {
                name: matched_adaptation_comparison(
                    cset,
                    reference=TRACK3_REFERENCE,
                    controls=[c for c in TRACK3_CONTROLS if c in cset],
                    levels=levels,
                    seeds=seeds,
                    include_origin=include_origin,
                    rule=rule,
                )
                for name, rule in (("comparison", "linear"), ("comparison_power", "power"))
            }
            out["conditions"][f"{cond}:{interf_key}"] = {
                "common_level": common,
                **readings,
                "curves": {arm: {str(s): c for s, c in by_s.items()} for arm, by_s in cset.items()},
            }
    return out


def build_stage2_track3(seed_runs: list[dict[str, Any]], audit_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    r"""Stage 2 controls for Track 3: EFE against Direct NEAT and every twin on every metric.

    Each seed has one EFE port. When a required twin of that port misses parity (both
    $R^2 \ge 0.99$ and PSNR $\ge 38$ dB by default), the seed's novel-map and forgetting values
    are set to NaN for every arm, so the seed is dropped from those paired tests and listed. If the seeds
    that pass with $R^2$ over the learned channels only (:func:`learned_channel_parity`) are others, the
    filtered comparisons are repeated on them as a second reading.
    """
    a_cfg = dict(audit_cfg or {})
    par_cfg = dict(a_cfg.get("parity_exclusion", {}) or {})
    seeds = [int(r["seed"]) for r in seed_runs]
    ports: list[dict[str, Any]] = []
    port_ok: list[bool] = []
    for r in seed_runs:
        rec = r["ports_and_parity"].get("port_parity")
        if rec is None:  # checkpoint written before stage 2: rebuild from the stored twin parity
            rec = port_parity_record(
                {"sgd": r["ports_and_parity"]["sgd_twin_parity"], "lora": r["ports_and_parity"]["lora_twin_parity"]},
                r2_key=str(par_cfg.get("r2_key", "mean_concept_r2")),
                r2_min=float(par_cfg.get("r2_min", PARITY_R2_MIN)),
                psnr_min=float(par_cfg.get("psnr_min", PARITY_PSNR_MIN_DB)),
                required_twins=list(par_cfg.get("required_twins", ["sgd", "lora"])),
            )
        ports.append({"seed": int(r["seed"]), **rec, "learned_channels": learned_channel_parity(r, par_cfg)})
        port_ok.append(bool(rec["port_ok"]))
    port_ok_learned = [bool(p["learned_channels"]["port_ok"]) for p in ports]

    nan = float("nan")
    hib: dict[str, bool] = {}
    filtered: dict[str, bool] = {}

    def _metric_values(admitted: Sequence[bool]) -> dict[str, dict[str, list[float]]]:
        values: dict[str, dict[str, list[float]]] = {}

        def _add(metric: str, higher: bool, par_f: bool, getter: Any, arms: Sequence[str]) -> None:
            hib[metric] = higher
            filtered[metric] = par_f
            values[metric] = {
                arm: [
                    (nan if (par_f and not ok) else float(getter(r, arm)))
                    for r, ok in zip(seed_runs, admitted)
                ]
                for arm in arms
            }

        mod_arms = ("efe_modular_router", "direct_multitask_neat", "dense_sgd_twin", "dense_lora_twin")
        _add("novel_map_fraction", False, True, lambda r, a: r["modularity_and_maps"][a]["novel_map_fraction"], mod_arms)
        for key, higher in (("q_reach", True), ("q_func", True), ("specialized_1_2_frac", True), ("func_concept_specificity", True)):
            _add(key, higher, False, lambda r, a, k=key: r["modularity_and_maps"][a][k], mod_arms)
        all_arms = (TRACK3_REFERENCE, *TRACK3_CONTROLS)
        _add("val_r2_mean", True, False, lambda r, a: r["real_generalization"][a]["val_r2_mean"], all_arms)
        for proto in ("compat_single", "compat_seq3", "incompat_entangled"):
            for opt in ("adam", "sgd"):
                base = f"{proto}_{opt}"
                fields = [("other_channels_forgetting_mse", False), ("other_channels_val_forgetting_mse", False), ("target_adapt_ratio", False)]
                if proto == "compat_seq3":
                    fields += [("cumulative_untouched5_mse", False), ("prev_edited_forgetting_mse", False)]
                for fld, higher in fields:
                    _add(
                        f"{base}_{fld}",
                        higher,
                        True,
                        lambda r, a, b=base, f=fld: r["forgetting"]["results"][f"{b}_{TRACK3_FG_MODEL[a]}"][f],
                        all_arms,
                    )
        return values

    metric_values = _metric_values(port_ok)

    def _block(values: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
        return build_control_comparison_block(
            values, hib, reference=TRACK3_REFERENCE, controls=list(TRACK3_CONTROLS), seeds=seeds, parity_filtered=filtered
        )

    second = None
    if port_ok_learned != port_ok:
        second = _block({m: v for m, v in _metric_values(port_ok_learned).items() if filtered[m]})

    out: dict[str, Any] = {
        "parity_criterion": {
            "r2_key": str(par_cfg.get("r2_key", "mean_concept_r2")),
            "r2_min": float(par_cfg.get("r2_min", PARITY_R2_MIN)),
            "psnr_min_db": float(par_cfg.get("psnr_min", PARITY_PSNR_MIN_DB)),
            "required_twins": list(par_cfg.get("required_twins", ["sgd", "lora"])),
            "applies_to": sorted(m for m, f in filtered.items() if f),
        },
        "port_parity": ports,
        "port_parity_summary": summarize_port_parity(ports),
        "seed_metric_values": metric_values,
        "efe_vs_controls": _block(metric_values),
        "efe_vs_controls_parity_over_learned_channels": second,
        "matched_adaptation": None,
    }

    admitted = [r for r, ok in zip(seed_runs, port_ok) if ok and r.get("adaptation_sweep")]
    if any(r.get("adaptation_sweep") for r in seed_runs):
        out["matched_adaptation"] = track3_matched_adaptation(admitted, seeds, dict(a_cfg.get("matched_adaptation", {}) or {}))
    return out


def render_stage2_track3_markdown(s2: dict[str, Any]) -> list[str]:
    """Report section for :func:`build_stage2_track3`."""
    pc = s2["parity_criterion"]
    pps = s2["port_parity_summary"]
    lines = [
        "",
        "## Stage 2 Controls: EFE Against Every Control Arm, Twin Parity per Port, Matched Adaptation",
        "",
        f"Twin parity criterion: `{pc['r2_key']}` ≥ `{pc['r2_min']}` and PSNR ≥ `{pc['psnr_min_db']}` dB for twins `{pc['required_twins']}`. "
        f"Ports `{pps['num_ports']}`, included `{pps['num_ports_included']}`, excluded `{pps['num_ports_excluded']}` "
        "from novel-map and forgetting comparisons.",
        "",
        "| Seed | Twin R² / PSNR (per twin) | Included | R² over the learned channels | Would be included |",
        "| :---: | :--- | :---: | :--- | :---: |",
    ]
    for port in s2["port_parity"]:
        tw_s = "; ".join(f"{n}: {t['r2']:.4f} / {t['psnr']:.1f} dB" for n, t in port["twins"].items())
        lc = port["learned_channels"]
        lc_s = "; ".join(f"{n}: {t['r2']:.4f}" for n, t in lc["twins"].items())
        lines.append(f"| `{port['seed']}` | {tw_s} | `{port['port_ok']}` | {lc_s} | `{lc['port_ok']}` |")
    lines += [
        "",
        "The last two columns average R² over the channels that the router has learned. The output of a channel it never learned hardly varies, "
        "so that a small error of the twin there lowers R² much. This reading was added after stored runs had been seen; the registered rule decides which seeds enter.",
        "",
    ]
    lines.extend(render_control_comparison_markdown(s2["efe_vs_controls"], title="EFE modular router against Direct Multi-Task NEAT and every twin"))
    if s2.get("efe_vs_controls_parity_over_learned_channels"):
        lines.extend(
            render_control_comparison_markdown(
                s2["efe_vs_controls_parity_over_learned_channels"], title="Second reading: the same comparisons on the seeds that pass over the learned channels"
            )
        )
    ma = s2.get("matched_adaptation")
    if ma:
        for cond, cd in ma["conditions"].items():
            for key, name in (("comparison", "linear"), ("comparison_power", "power-law")):
                if key in cd:
                    lines.extend(
                        render_matched_adaptation_markdown(
                            cd[key], title=f"`{cond}`: interference at matched target adaptation, {name} reading (common level `{cd['common_level']:.4g}`)"
                        )
                    )
    else:
        lines.append("Matched-adaptation sweep not run (`audit.matched_adaptation.enabled` false and `--matched-adaptation` not given).")
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Statistical Aggregation over Seeds, Verdict, CSV, Figure & Report
# ---------------------------------------------------------------------------


def summarize_learned_channels(seed_runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Number of concept channels each evolved router has learned, per seed and in total.

    Reads the stored train ``R^2`` per concept, so runs written before the learned channels were
    recorded are covered too; the threshold is the run's own, or ``LEARNED_R2_MIN`` without one.
    """
    out: dict[str, Any] = {}
    for arm in ("efe_modular_router", "direct_multitask_neat"):
        counts: list[int] = []
        totals: list[int] = []
        for r in seed_runs:
            r2s = r["evolution"][arm]["train_r2_per_concept"]
            thr = float(r["forgetting"].get("learned_r2_min", LEARNED_R2_MIN))
            counts.append(sum(1 for v in r2s if float(v) > thr))
            totals.append(len(r2s))
        out[arm] = {"learned_per_seed": counts, "learned_total": sum(counts), "channels_total": sum(totals)}
    return out


def constant_outputs_per_seed(seed_runs: Sequence[dict[str, Any]]) -> dict[str, list[list[int]]]:
    """Channels of each evolved router that no enabled path joins to an input, per seed, from the stored genomes."""
    out: dict[str, list[list[int]]] = {}
    for arm in ("efe_modular_router", "direct_multitask_neat"):
        out[arm] = []
        for r in seed_runs:
            stored = r.get("genomes", {}).get(arm)
            if stored is None:
                continue
            g = Genome.from_dict(stored)
            order = {oid: c for c, oid in enumerate(g.output_ids())}
            out[arm].append([order[oid] for oid in outputs_without_input_path(g)])
    return out


# Off-support weights of dense_ufr_plus_x at the first two steps of the single edit: report label, share
# moved by more than half the step size, share with a nonzero gradient.
PROP6_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Step 1, row `c1` of `W^(L)`", "step1_wL_row_awaken_frac", "step1_wL_row_grad_support_frac"),
    ("Step 1, all layers", "step1_active_grad_awaken_frac", "step1_active_grad_support_frac"),
    ("Step 2, upstream weights without gradient at step 1", "step2_cascade_awaken_frac", "step2_cascade_grad_support_frac"),
)

GATE_NOTES: dict[str, str] = {
    "prop6_adam_vs_sgd_awakening_confirmed": "holds by construction for nonzero clipped gradients up to one half",
}


# Per gate that counts seeds: its paired statistics, and the metric and control of the parity-filtered comparison.
GATE_COMPARISONS: dict[str, tuple[tuple[str, str | None, str | None], ...]] = {
    "novel_maps_leaner_vs_sgd_twin": (("novel_maps_efe_vs_sgd_twin", "novel_map_fraction", "dense_sgd_twin"),),
    "higher_modularity_q_reach_vs_direct_neat": (("q_reach_efe_vs_direct_neat", "q_reach", "direct_multitask_neat"),),
    "compat_adam_beats_dense_ufrx": (
        ("compat_adam_other7_efe_sparse_vs_dense_ufrx", "compat_single_adam_other_channels_forgetting_mse", "dense_ufr_plus_x"),),
    "compat_adam_beats_dense_sgd_twin": (
        ("compat_adam_other7_efe_sparse_vs_dense_sgd_twin", "compat_single_adam_other_channels_forgetting_mse", "dense_sgd_twin"),),
    "compat_adam_beats_dense_lora_twin": (
        ("compat_adam_other7_efe_sparse_vs_dense_lora_twin", "compat_single_adam_other_channels_forgetting_mse", "dense_lora_twin"),),
    "compat_adam_beats_direct_neat": (
        ("compat_adam_other7_efe_sparse_vs_direct_neat", "compat_single_adam_other_channels_forgetting_mse", "direct_multitask_neat"),),
    "seq3_beats_dense_and_lora": (
        ("seq3_adam_untouched5_efe_sparse_vs_dense_sgd_twin", "compat_seq3_adam_cumulative_untouched5_mse", "dense_sgd_twin"),
        ("seq3_adam_untouched5_efe_sparse_vs_dense_lora_twin", "compat_seq3_adam_cumulative_untouched5_mse", "dense_lora_twin"),),
    "incompat_double_dissociation_confirmed": (
        ("dissociation_efe_sparse_adapt_incompat_vs_compat", None, None),
        ("dissociation_efe_sparse_forget_incompat_vs_compat", None, None),),
}


def gate_evidence_lines(agg: dict[str, Any]) -> list[str]:
    """Table of what stands behind each gate that counts seeds; the gates themselves are unchanged.

    Every gate reads all seeds and asks only for a number of wins. The table adds the means, the sign-flip p,
    the same comparison on the seeds whose twins pass the parity rule, and the share of the edit error that
    each network has left after the fixed number of steps.
    """
    n = int(agg["n_seeds"])
    k = required_wins(n)
    s2 = agg.get("stage2_controls") or {}
    metrics = (s2.get("efe_vs_controls") or {}).get("metrics", {})
    lines = [
        "",
        f"A gate that counts seeds passes at `{k}/{n}` wins. Without any difference between two networks this happens in "
        f"`{100 * null_pass_rate(n):.1f}%` of comparisons, so the number of gates passed is not a measure of evidence. The forgetting gates compare "
        "networks after a fixed number of steps, at which they have learned different shares of the edit; a network that changes less also forgets less.",
        "",
        "| Gate | Result | Router vs control, all seeds | Wins | p two-sided | On seeds that pass parity | Wins | p two-sided | Edit error left, router / control |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for gate, comparisons in GATE_COMPARISONS.items():
        for paired_name, metric, control in comparisons:
            st = agg["paired_stats"][paired_name]
            f = metrics.get(metric, {}).get("vs", {}).get(control) if metric else None
            left = "—"
            if metric is not None and metric.startswith("compat_"):
                edit = "_".join(metric.split("_")[:3])
                arms = [agg["forgetting_summary"][f"{edit}_{TRACK3_FG_MODEL[a]}"]["target_adapt_ratio"]["mean"] for a in (TRACK3_REFERENCE, control)]
                left = f"`{arms[0]:.3f}` / `{arms[1]:.3f}`"
            cells = ["—", "—", "—"]
            if f and f.get("status") == "ok" and s2["efe_vs_controls"]["metrics"][metric]["parity_filtered"]:
                cells = [f"`{f['mean_a']:.4g}` / `{f['mean_b']:.4g}`", f"`{f['a_wins']}/{f['n']}`", f"`{f['p_two_sided']:.4f}`"]
            label = f"`{gate}`" + (f" ({paired_name.rsplit('_vs_', 1)[-1]})" if gate == "seq3_beats_dense_and_lora" else "")
            if gate == "incompat_double_dissociation_confirmed":
                label += f" (router only, XOR edit / single edit: {'edit error left' if 'adapt' in paired_name else 'change of the channels not edited'})"
            lines.append(
                f"| {label} | **{'PASS' if agg['gates'][gate] else 'FAIL'}** | `{st['a_mean']:.4g}` / `{st['b_mean']:.4g}` | `{st['a_wins']}/{st['n']}` "
                f"| `{st['p_two_sided']:.4f}` | {cells[0]} | {cells[1]} | {cells[2]} | {left} |"
            )
    lines.append("")
    return lines


def aggregate_5seed_results(
    seed_runs: list[dict[str, Any]],
    *,
    gate_rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute ddof=1 stats, ratios, k/n wins, exact 2^n sign-flip p and paired-t 95% intervals over the n seeds.

    ``gate_rules`` (``audit.gate_rules``; absent in the registered rule): ``incompat_uses_outside_mask`` also asks
    the double dissociation for more drift outside the edit mask on the edited outputs, and ``prop6_counts: false``
    leaves out the Proposition 6 gate, which compares shares moved by more than half the step size and so reads the
    optimizer's step size. The gradient support is the same for Adam and SGD and cannot replace it.
    """
    rules = dict(gate_rules or {})
    unknown = set(rules) - {"incompat_uses_outside_mask", "prop6_counts"}
    if unknown:
        raise ValueError(f"unknown audit.gate_rules keys: {sorted(unknown)}")
    outside_rule = bool(rules.get("incompat_uses_outside_mask", False))
    seeds = [int(r["seed"]) for r in seed_runs]
    n = len(seed_runs)

    def _collect(fn: Any) -> list[float]:
        return [float(fn(r)) for r in seed_runs]

    def _desc(vals: Sequence[float]) -> dict[str, float]:
        m, sd = _sample_mean_sd(vals)
        return {
            "n": float(len(vals)),
            "mean": m,
            "sd_ddof1": sd,
            "min": float(min(vals)),
            "max": float(max(vals)),
        }

    # Port & parity summaries
    all_port_diffs = _collect(lambda r: r["ports_and_parity"]["efe_layerize_max_diff"]) + _collect(
        lambda r: r["ports_and_parity"]["direct_layerize_max_diff"]
    )
    sgd_par_r2 = _collect(lambda r: r["ports_and_parity"]["sgd_twin_parity"]["mean_concept_r2"])
    sgd_par_min = _collect(lambda r: r["ports_and_parity"]["sgd_twin_parity"]["min_concept_r2"])
    lora_par_r2 = _collect(lambda r: r["ports_and_parity"]["lora_twin_parity"]["mean_concept_r2"])
    lora_par_min = _collect(lambda r: r["ports_and_parity"]["lora_twin_parity"]["min_concept_r2"])

    # Modularity, Novel Maps, Generalization per model
    mod_models = ("efe_modular_router", "direct_multitask_neat", "dense_sgd_twin", "dense_lora_twin")
    mod_summary: dict[str, dict[str, Any]] = {}
    for mk in mod_models:
        mod_summary[mk] = {
            "novel_map_fraction": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["novel_map_fraction"])),
            "q_reach": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["q_reach"])),
            "q_reach_norm": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["q_reach_norm"])),
            "specialized_1_2_frac": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["specialized_1_2_frac"])),
            "single_concept_frac": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["single_concept_frac"])),
            "mean_concepts_per_hidden": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["mean_concepts_per_hidden"])),
            "active_edge_density": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["active_edge_density"])),
            "enabled_conns": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["enabled_conns"])),
            "q_func": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["q_func"])),
            "q_func_norm": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["q_func_norm"])),
            "func_concept_specificity": _desc(_collect(lambda r, k=mk: r["modularity_and_maps"][k]["func_concept_specificity"])),
            "train_r2_mean": _desc(_collect(lambda r, k=mk: r["real_generalization"][k]["train_r2_mean"])),
            "val_r2_mean": _desc(_collect(lambda r, k=mk: r["real_generalization"][k]["val_r2_mean"])),
        }

    # Forgetting summary across ALL 5 models x 2 optimizers x 3 protocols
    fg_models = (
        "efe_sparse_dag",
        "dense_ufr_plus_x",
        "dense_sgd_twin",
        "dense_lora_twin",
        "direct_neat_sparse",
    )
    fg_summary: dict[str, dict[str, Any]] = {}
    for proto in ("compat_single", "compat_seq3", "incompat_entangled"):
        for opt in ("adam", "sgd"):
            for mk in fg_models:
                key = f"{proto}_{opt}_{mk}"
                fg_summary[key] = {
                    "target_adapt_ratio": _desc(_collect(lambda r, k=key: r["forgetting"]["results"][k]["target_adapt_ratio"])),
                    "other_channels_forgetting_mse": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["other_channels_forgetting_mse"])
                    ),
                    "other_channels_val_forgetting_mse": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["other_channels_val_forgetting_mse"])
                    ),
                    "same_channel_outside_mse": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["same_channel_outside_mse"])
                    ),
                    "prev_edited_forgetting_mse": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["prev_edited_forgetting_mse"])
                    ),
                    "cumulative_untouched5_mse": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["cumulative_untouched5_mse"])
                    ),
                    "step1_wL_row_awaken_frac": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["step1_wL_row_awaken_frac"])
                    ),
                    "step1_active_grad_awaken_frac": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["step1_active_grad_awaken_frac"])
                    ),
                    "step2_cascade_awaken_frac": _desc(
                        _collect(lambda r, k=key: r["forgetting"]["results"][k]["step2_cascade_awaken_frac"])
                    ),
                }
                # Gradient support and means over learned channels: absent in older runs; the latter are
                # undefined in a seed without any learned channel.
                for fld in (
                    *(f for _, _, f in PROP6_ROWS),
                    "other_learned_forgetting_mse",
                    "other_learned_val_forgetting_mse",
                    "cumulative_untouched_learned_mse",
                ):
                    known = [r["forgetting"]["results"][key].get(fld) for r in seed_runs]
                    known = [float(v) for v in known if v is not None]
                    if known:
                        fg_summary[key][fld] = _desc(known)

    # Exact paired comparisons (2^n sign-flip + paired-t 95% interval)
    paired_specs: list[tuple[str, list[float], list[float], bool]] = [
        (
            "novel_maps_efe_vs_sgd_twin",
            _collect(lambda r: r["modularity_and_maps"]["efe_modular_router"]["novel_map_fraction"]),
            _collect(lambda r: r["modularity_and_maps"]["dense_sgd_twin"]["novel_map_fraction"]),
            False,
        ),
        (
            "q_reach_efe_vs_direct_neat",
            _collect(lambda r: r["modularity_and_maps"]["efe_modular_router"]["q_reach"]),
            _collect(lambda r: r["modularity_and_maps"]["direct_multitask_neat"]["q_reach"]),
            True,
        ),
        (
            "spec12_efe_vs_direct_neat",
            _collect(lambda r: r["modularity_and_maps"]["efe_modular_router"]["specialized_1_2_frac"]),
            _collect(lambda r: r["modularity_and_maps"]["direct_multitask_neat"]["specialized_1_2_frac"]),
            True,
        ),
        (
            "q_func_efe_vs_sgd_twin",
            _collect(lambda r: r["modularity_and_maps"]["efe_modular_router"]["q_func"]),
            _collect(lambda r: r["modularity_and_maps"]["dense_sgd_twin"]["q_func"]),
            True,
        ),
        (
            "val_r2_efe_vs_direct_neat",
            _collect(lambda r: r["real_generalization"]["efe_modular_router"]["val_r2_mean"]),
            _collect(lambda r: r["real_generalization"]["direct_multitask_neat"]["val_r2_mean"]),
            True,
        ),
        (
            "compat_adam_other7_efe_sparse_vs_dense_ufrx",
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_dense_ufr_plus_x"]["other_channels_forgetting_mse"]),
            False,
        ),
        (
            "compat_adam_other7_efe_sparse_vs_dense_sgd_twin",
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_dense_sgd_twin"]["other_channels_forgetting_mse"]),
            False,
        ),
        (
            "compat_adam_other7_efe_sparse_vs_dense_lora_twin",
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_dense_lora_twin"]["other_channels_forgetting_mse"]),
            False,
        ),
        (
            "compat_adam_other7_efe_sparse_vs_direct_neat",
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_direct_neat_sparse"]["other_channels_forgetting_mse"]),
            False,
        ),
        (
            "compat_ufrx_other7_sgd_vs_adam",
            _collect(lambda r: r["forgetting"]["results"]["compat_single_sgd_dense_ufr_plus_x"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_dense_ufr_plus_x"]["other_channels_forgetting_mse"]),
            False,
        ),
        (
            "compat_sgd_other7_efe_sparse_vs_dense_sgd_twin",
            _collect(lambda r: r["forgetting"]["results"]["compat_single_sgd_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_sgd_dense_sgd_twin"]["other_channels_forgetting_mse"]),
            False,
        ),
        (
            "seq3_adam_untouched5_efe_sparse_vs_dense_sgd_twin",
            _collect(lambda r: r["forgetting"]["results"]["compat_seq3_adam_efe_sparse_dag"]["cumulative_untouched5_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_seq3_adam_dense_sgd_twin"]["cumulative_untouched5_mse"]),
            False,
        ),
        (
            "seq3_adam_untouched5_efe_sparse_vs_dense_lora_twin",
            _collect(lambda r: r["forgetting"]["results"]["compat_seq3_adam_efe_sparse_dag"]["cumulative_untouched5_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_seq3_adam_dense_lora_twin"]["cumulative_untouched5_mse"]),
            False,
        ),
        (
            "seq3_adam_prev_edit_efe_sparse_vs_dense_lora_twin",
            _collect(lambda r: r["forgetting"]["results"]["compat_seq3_adam_efe_sparse_dag"]["prev_edited_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_seq3_adam_dense_lora_twin"]["prev_edited_forgetting_mse"]),
            False,
        ),
        (
            "dissociation_efe_sparse_adapt_incompat_vs_compat",
            _collect(lambda r: r["forgetting"]["results"]["incompat_entangled_adam_efe_sparse_dag"]["target_adapt_ratio"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["target_adapt_ratio"]),
            True,  # Higher adapt_ratio on incompat => sparse modular router cannot fit entangled XOR!
        ),
        (
            "dissociation_efe_sparse_forget_incompat_vs_compat",
            _collect(lambda r: r["forgetting"]["results"]["incompat_entangled_adam_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["other_channels_forgetting_mse"]),
            True,  # Higher forgetting on incompat XOR vs compat localized!
        ),
    ]

    if outside_rule:
        paired_specs.append(
            (
                "dissociation_efe_sparse_outside_incompat_vs_compat",
                _collect(lambda r: r["forgetting"]["results"]["incompat_entangled_adam_efe_sparse_dag"]["same_channel_outside_mse"]),
                _collect(lambda r: r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"]["same_channel_outside_mse"]),
                True,
            )
        )

    # The same drift over learned channels only, on the seeds where it is defined.
    for proto, fld, tag in (
        ("compat_single_adam", "other_learned_forgetting_mse", "compat_adam_other_learned"),
        ("compat_seq3_adam", "cumulative_untouched_learned_mse", "seq3_adam_untouched_learned"),
    ):
        for ctrl in fg_models[1:]:
            both = [
                (r["forgetting"]["results"][f"{proto}_efe_sparse_dag"].get(fld), r["forgetting"]["results"][f"{proto}_{ctrl}"].get(fld))
                for r in seed_runs
            ]
            both = [(float(a), float(b)) for a, b in both if a is not None and b is not None]
            if both:
                paired_specs.append((f"{tag}_efe_sparse_vs_{ctrl}", [a for a, _ in both], [b for _, b in both], False))

    paired: dict[str, dict[str, Any]] = {}
    for name, va, vb, hib in paired_specs:
        paired[name] = paired_seed_stats(va, vb, higher_is_better=hib).to_dict()

    # Honest programmatic Go/No-Go gate evaluation (ZERO fudging!)
    min_wins_strong = required_wins(n)  # ceil(0.8 n): 4 of 5, 8 of 10
    gates = {
        "lossless_ports_all_le_1e5": bool(max(all_port_diffs) <= 1e-5),
        "twin_parity_r2_ge_095": bool(
            _sample_mean_sd(sgd_par_r2)[0] >= 0.95 and _sample_mean_sd(lora_par_r2)[0] >= 0.95
        ),
        "positive_heldout_wikitext_r2": bool(mod_summary["efe_modular_router"]["val_r2_mean"]["mean"] > 0.20),
        "novel_maps_leaner_vs_sgd_twin": bool(paired["novel_maps_efe_vs_sgd_twin"]["a_wins"] >= min_wins_strong),
        "higher_modularity_q_reach_vs_direct_neat": bool(
            paired["q_reach_efe_vs_direct_neat"]["a_wins"] >= min_wins_strong
        ),
        "compat_adam_beats_dense_ufrx": bool(
            paired["compat_adam_other7_efe_sparse_vs_dense_ufrx"]["a_wins"] >= min_wins_strong
        ),
        "compat_adam_beats_dense_sgd_twin": bool(
            paired["compat_adam_other7_efe_sparse_vs_dense_sgd_twin"]["a_wins"] >= min_wins_strong
        ),
        "compat_adam_beats_dense_lora_twin": bool(
            paired["compat_adam_other7_efe_sparse_vs_dense_lora_twin"]["a_wins"] >= min_wins_strong
        ),
        "compat_adam_beats_direct_neat": bool(
            paired["compat_adam_other7_efe_sparse_vs_direct_neat"]["a_wins"] >= min_wins_strong
        ),
        "prop6_adam_vs_sgd_awakening_confirmed": bool(
            fg_summary["compat_single_adam_dense_ufr_plus_x"]["step1_wL_row_awaken_frac"]["mean"] >= 0.85
            and fg_summary["compat_single_sgd_dense_ufr_plus_x"]["step1_wL_row_awaken_frac"]["mean"] <= 0.10
        ),
        "seq3_beats_dense_and_lora": bool(
            paired["seq3_adam_untouched5_efe_sparse_vs_dense_sgd_twin"]["a_wins"] >= min_wins_strong
            and paired["seq3_adam_untouched5_efe_sparse_vs_dense_lora_twin"]["a_wins"] >= min_wins_strong
        ),
        "incompat_double_dissociation_confirmed": bool(
            paired["dissociation_efe_sparse_adapt_incompat_vs_compat"]["a_wins"] >= min_wins_strong
            and paired["dissociation_efe_sparse_forget_incompat_vs_compat"]["a_wins"] >= min_wins_strong
        ),
    }

    if outside_rule:
        gates["incompat_double_dissociation_confirmed"] = bool(
            gates["incompat_double_dissociation_confirmed"]
            and paired["dissociation_efe_sparse_outside_incompat_vs_compat"]["a_wins"] >= min_wins_strong
        )
    if not bool(rules.get("prop6_counts", True)):
        del gates["prop6_adam_vs_sgd_awakening_confirmed"]

    core_passed = sum(1 for v in gates.values() if v)
    total_gates = len(gates)
    critical_bridge_ok = (
        gates["lossless_ports_all_le_1e5"]
        and gates["twin_parity_r2_ge_095"]
        and gates["compat_adam_beats_dense_ufrx"]
        and gates["compat_adam_beats_dense_sgd_twin"]
        and gates["compat_adam_beats_dense_lora_twin"]
        and gates.get("prop6_adam_vs_sgd_awakening_confirmed", True)
        and gates["incompat_double_dissociation_confirmed"]
    )
    if core_passed == total_gates:
        verdict = f"GO (ALL {total_gates}/{total_gates} SHARED-WEIGHT BRIDGE GATES PASSED)"
    elif critical_bridge_ok and core_passed >= total_gates - 2:
        verdict = f"CONDITIONAL GO ({core_passed}/{total_gates} GATES PASSED; NUANCES DOCUMENTED)"
    else:
        verdict = f"NO-GO / PARTIAL ({core_passed}/{total_gates} GATES PASSED — SEE HONEST FAILURES)"

    return {
        "n_seeds": n,
        "seeds": seeds,
        "ports_and_parity_summary": {
            "num_ports_verified": len(all_port_diffs),
            "max_port_diff_overall": float(max(all_port_diffs)),
            "sgd_twin_mean_r2": _desc(sgd_par_r2),
            "sgd_twin_min_concept_r2": _desc(sgd_par_min),
            "lora_twin_mean_r2": _desc(lora_par_r2),
            "lora_twin_min_concept_r2": _desc(lora_par_min),
        },
        "learned_channels": summarize_learned_channels(seed_runs),
        "constant_outputs": constant_outputs_per_seed(seed_runs),
        "modularity_and_generalization": mod_summary,
        "forgetting_summary": fg_summary,
        "paired_stats": paired,
        "gates": gates,
        "gates_passed": core_passed,
        "gates_total": total_gates,
        "verdict": verdict,
    }


def write_summary_csv(path: Path, agg: dict[str, Any]) -> None:
    """Write flat machine-readable CSV of all metrics over seeds & paired comparisons."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for mk, metrics in agg["modularity_and_generalization"].items():
        for m_name, d in metrics.items():
            rows.append(
                {
                    "section": "modularity_and_generalization",
                    "group": mk,
                    "metric": m_name,
                    "mean": d["mean"],
                    "sd_ddof1": d["sd_ddof1"],
                    "min": d["min"],
                    "max": d["max"],
                    "wins": "",
                    "p_two": "",
                    "ci95_lo": "",
                    "ci95_hi": "",
                }
            )
    for key, metrics in agg["forgetting_summary"].items():
        for m_name, d in metrics.items():
            rows.append(
                {
                    "section": "forgetting",
                    "group": key,
                    "metric": m_name,
                    "mean": d["mean"],
                    "sd_ddof1": d["sd_ddof1"],
                    "min": d["min"],
                    "max": d["max"],
                    "wins": "",
                    "p_two": "",
                    "ci95_lo": "",
                    "ci95_hi": "",
                }
            )
    for pname, ps in agg["paired_stats"].items():
        rows.append(
            {
                "section": "paired_stats",
                "group": pname,
                "metric": "diff_a_minus_b",
                "mean": ps["diff_mean"],
                "sd_ddof1": ps["diff_sd"],
                "min": "",
                "max": "",
                "wins": f"{ps['a_wins']}/{ps['n']}",
                "p_two": ps["p_two_sided"],
                "ci95_lo": ps["ci95_diff_lo"],
                "ci95_hi": ps["ci95_diff_hi"],
            }
        )

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["section", "group", "metric", "mean", "sd_ddof1", "min", "max", "wins", "p_two", "ci95_lo", "ci95_hi"],
        )
        writer.writeheader()
        writer.writerows(rows)


def generate_publication_figure(fig_path: Path, agg: dict[str, Any]) -> None:
    """Render clean 2x3 publication figure summarizing Phase 7 Track-3 Shared-Weight Bridge."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 10.0), dpi=220)
    ms = agg["modularity_and_generalization"]
    fg = agg["forgetting_summary"]

    c_efe = "#059669"
    c_ufrx = "#0ea5e9"
    c_sgd = "#dc2626"

    def _asym_yerr(means: Sequence[float], sds: Sequence[float]) -> np.ndarray:
        m_arr = np.asarray(means, dtype=float)
        s_arr = np.asarray(sds, dtype=float)
        return np.vstack([np.minimum(np.maximum(m_arr, 0.0), s_arr), s_arr])

    def _label_bars(ax: Any, bars: Any, sds: Sequence[float], pad: float, *, sci: bool = False, fontsize: float = 7.2, rotation: float = 0.0, bold: bool = False) -> None:
        for bar, sd in zip(bars, sds):
            h = float(bar.get_height())
            y_top = max(h, 0.0) + float(sd) + pad
            if sci:
                txt = "0.00" if h <= 1e-12 else (f"{h:.1e}" if h < 1e-3 else f"{h:.4f}")
            else:
                txt = f"{h:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_top,
                txt,
                ha="center",
                va="bottom",
                fontsize=fontsize,
                rotation=rotation,
                fontweight="bold" if bold else "normal",
            )

    # --- Panel A: Structural & Functional Modularity ---
    ax = axes[0, 0]
    m_keys = ["efe_modular_router", "direct_multitask_neat", "dense_sgd_twin", "dense_lora_twin"]
    m_labels = ["EFE\nRouter", "Direct\nNEAT", "Dense\nSGD Twin", "Dense\nLoRA Twin"]
    x_pos = np.arange(len(m_keys))
    w = 0.26
    q_r = [ms[k]["q_reach_norm"]["mean"] for k in m_keys]
    q_r_sd = [ms[k]["q_reach_norm"]["sd_ddof1"] for k in m_keys]
    sp12 = [ms[k]["specialized_1_2_frac"]["mean"] for k in m_keys]
    sp12_sd = [ms[k]["specialized_1_2_frac"]["sd_ddof1"] for k in m_keys]
    q_f = [ms[k]["q_func_norm"]["mean"] for k in m_keys]
    q_f_sd = [ms[k]["q_func_norm"]["sd_ddof1"] for k in m_keys]

    b1 = ax.bar(x_pos - w, q_r, w, yerr=_asym_yerr(q_r, q_r_sd), capsize=3, color="#059669", label="Struct. Q_reach (norm)")
    b2 = ax.bar(x_pos, sp12, w, yerr=_asym_yerr(sp12, sp12_sd), capsize=3, color="#0ea5e9", label="Specialized 1-2 Frac")
    b3 = ax.bar(x_pos + w, q_f, w, yerr=_asym_yerr(q_f, q_f_sd), capsize=3, color="#6366f1", label="Func. Q_func (norm)")
    for bars, sds in ((b1, q_r_sd), (b2, sp12_sd), (b3, q_f_sd)):
        for bar, sd in zip(bars, sds):
            h = float(bar.get_height())
            if h >= 0.03:
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + sd + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0.0, 1.30)
    ax.set_ylabel("Modularity / Specialization [0, 1]")
    ax.set_title("A. Shared-Weight Sub-Circuit Modularity")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel B: Novel Internal Maps & Active Edge Density ---
    ax = axes[0, 1]
    nov = [ms[k]["novel_map_fraction"]["mean"] for k in m_keys]
    nov_sd = [ms[k]["novel_map_fraction"]["sd_ddof1"] for k in m_keys]
    dens = [ms[k]["active_edge_density"]["mean"] for k in m_keys]
    dens_sd = [ms[k]["active_edge_density"]["sd_ddof1"] for k in m_keys]
    w2 = 0.34
    bn = ax.bar(x_pos - w2 / 2, nov, w2, yerr=_asym_yerr(nov, nov_sd), capsize=3, color="#0f766e", label="Novel Maps Frac (↓ leaner)")
    bd = ax.bar(x_pos + w2 / 2, dens, w2, yerr=_asym_yerr(dens, dens_sd), capsize=3, color="#94a3b8", label="Active Edge Density")
    _label_bars(ax, bn, nov_sd, 0.025, fontsize=7.4)
    _label_bars(ax, bd, dens_sd, 0.025, fontsize=7.4)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Fraction of Hidden / Weight Support")
    ax.set_title("B. Representation Parsimony & Edge Sparsity")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Held-Out Unseen WikiText Validation R^2 ---
    ax = axes[0, 2]
    val_r2 = [ms[k]["val_r2_mean"]["mean"] for k in m_keys]
    val_sd = [ms[k]["val_r2_mean"]["sd_ddof1"] for k in m_keys]
    tr_r2 = [ms[k]["train_r2_mean"]["mean"] for k in m_keys]
    tr_sd = [ms[k]["train_r2_mean"]["sd_ddof1"] for k in m_keys]
    bt = ax.bar(x_pos - w2 / 2, tr_r2, w2, yerr=_asym_yerr(tr_r2, tr_sd), capsize=3, color="#3b82f6", label="Train R² (Track-2A + Wiki)")
    bv = ax.bar(x_pos + w2 / 2, val_r2, w2, yerr=_asym_yerr(val_r2, val_sd), capsize=3, color="#10b981", label="Held-Out Unseen WikiText R²")
    _label_bars(ax, bt, tr_sd, 0.018, fontsize=7.4)
    _label_bars(ax, bv, val_sd, 0.018, fontsize=7.4)
    par_sgd = agg["ports_and_parity_summary"]["sgd_twin_mean_r2"]["mean"]
    par_lora = agg["ports_and_parity_summary"]["lora_twin_mean_r2"]["mean"]
    ax.text(
        0.5,
        0.92,
        f"Twin-to-EFE Parity R²: SGD={par_sgd:.3f}, LoRA={par_lora:.3f}",
        transform=ax.transAxes,
        ha="center",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(m_labels)
    ax.set_ylim(0.0, 0.84)
    ax.set_ylabel("Mean 8-Concept R²")
    ax.set_title("C. Generalization to Unseen WikiText Passages")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel D: Compat Single-Step Forgetting MSE (Other 7 Concepts, Adam vs SGD) ---
    ax = axes[1, 0]
    f_keys = ["efe_sparse_dag", "dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin", "direct_neat_sparse"]
    f_labels = ["EFE\nSparse", "Dense\nUFR+X", "Dense\nSGD Twin", "Rank-4\nLoRA Twin", "Direct\nNEAT"]
    fx = np.arange(len(f_keys))
    adam_m = [fg[f"compat_single_adam_{k}"]["other_channels_forgetting_mse"]["mean"] for k in f_keys]
    adam_s = [fg[f"compat_single_adam_{k}"]["other_channels_forgetting_mse"]["sd_ddof1"] for k in f_keys]
    sgd_m = [fg[f"compat_single_sgd_{k}"]["other_channels_forgetting_mse"]["mean"] for k in f_keys]
    sgd_s = [fg[f"compat_single_sgd_{k}"]["other_channels_forgetting_mse"]["sd_ddof1"] for k in f_keys]

    ba = ax.bar(fx - w2 / 2, adam_m, w2, yerr=_asym_yerr(adam_m, adam_s), capsize=3, color="#dc2626", alpha=0.88, label="Adam (lr=5e-3)")
    bs = ax.bar(fx + w2 / 2, sgd_m, w2, yerr=_asym_yerr(sgd_m, sgd_s), capsize=3, color="#0284c7", alpha=0.88, label="Vanilla SGD (lr=8e-2)")
    top_d = max([m + s for m, s in zip(adam_m, adam_s)] + [m + s for m, s in zip(sgd_m, sgd_s)] + [1e-5])
    ymax_d = top_d * 1.24
    _label_bars(ax, ba, adam_s, ymax_d * 0.018, sci=True, fontsize=6.6, rotation=18)
    _label_bars(ax, bs, sgd_s, ymax_d * 0.018, sci=True, fontsize=6.6, rotation=18)
    ax.set_xticks(fx)
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0.0, ymax_d)
    ax.set_ylabel("Other-7 Concept Forgetting MSE (↓)")
    ax.set_title("D. Single-Step Shared-Weight Forgetting (Other 7)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel E: Sequential 3-Step Continual Edit (Adam) ---
    ax = axes[1, 1]
    u5_m = [fg[f"compat_seq3_adam_{k}"]["cumulative_untouched5_mse"]["mean"] for k in f_keys]
    u5_s = [fg[f"compat_seq3_adam_{k}"]["cumulative_untouched5_mse"]["sd_ddof1"] for k in f_keys]
    pe_m = [fg[f"compat_seq3_adam_{k}"]["prev_edited_forgetting_mse"]["mean"] for k in f_keys]
    pe_s = [fg[f"compat_seq3_adam_{k}"]["prev_edited_forgetting_mse"]["sd_ddof1"] for k in f_keys]
    bu5 = ax.bar(fx - w2 / 2, u5_m, w2, yerr=_asym_yerr(u5_m, u5_s), capsize=3, color="#7c3aed", alpha=0.88, label="Cum. Untouched-5 MSE")
    bpe = ax.bar(fx + w2 / 2, pe_m, w2, yerr=_asym_yerr(pe_m, pe_s), capsize=3, color="#ea580c", alpha=0.88, label="Prev-Edited Forgetting MSE")
    top_e = max([m + s for m, s in zip(u5_m, u5_s)] + [m + s for m, s in zip(pe_m, pe_s)] + [1e-5])
    ymax_e = top_e * 1.24
    _label_bars(ax, bu5, u5_s, ymax_e * 0.018, sci=True, fontsize=6.6, rotation=18)
    _label_bars(ax, bpe, pe_s, ymax_e * 0.018, sci=True, fontsize=6.6, rotation=18)
    ax.set_xticks(fx)
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0.0, ymax_e)
    ax.set_ylabel("Sequential 3-Step Forgetting MSE (↓)")
    ax.set_title("E. Sequential 3-Step Continual Edit (Adam)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel F: Double-Dissociation (Compat vs Incompat XOR) + Prop. 6 Awakening ---
    ax = axes[1, 2]
    dd_labels = ["EFE Sparse\nCompat", "EFE Sparse\nIncompat XOR", "SGD Twin\nIncompat XOR", "Prop.6 Awk\nAdam (W^L)", "Prop.6 Awk\nSGD (W^L)"]
    dd_vals = [
        fg["compat_single_adam_efe_sparse_dag"]["target_adapt_ratio"]["mean"],
        fg["incompat_entangled_adam_efe_sparse_dag"]["target_adapt_ratio"]["mean"],
        fg["incompat_entangled_adam_dense_sgd_twin"]["target_adapt_ratio"]["mean"],
        fg["compat_single_adam_dense_ufr_plus_x"]["step1_wL_row_awaken_frac"]["mean"],
        fg["compat_single_sgd_dense_ufr_plus_x"]["step1_wL_row_awaken_frac"]["mean"],
    ]
    dd_sds = [
        fg["compat_single_adam_efe_sparse_dag"]["target_adapt_ratio"]["sd_ddof1"],
        fg["incompat_entangled_adam_efe_sparse_dag"]["target_adapt_ratio"]["sd_ddof1"],
        fg["incompat_entangled_adam_dense_sgd_twin"]["target_adapt_ratio"]["sd_ddof1"],
        fg["compat_single_adam_dense_ufr_plus_x"]["step1_wL_row_awaken_frac"]["sd_ddof1"],
        fg["compat_single_sgd_dense_ufr_plus_x"]["step1_wL_row_awaken_frac"]["sd_ddof1"],
    ]
    dd_cols = [c_efe, "#b91c1c", c_sgd, c_ufrx, "#64748b"]
    dx = np.arange(len(dd_labels))
    bdd = ax.bar(dx, dd_vals, 0.54, yerr=_asym_yerr(dd_vals, dd_sds), capsize=3, color=dd_cols, alpha=0.9)
    ax.axvline(2.5, color="#475569", linestyle="--", linewidth=1.0, alpha=0.7)
    _label_bars(ax, bdd, dd_sds, 0.028, fontsize=8.0, bold=True)
    ax.set_xticks(dx)
    ax.set_xticklabels(dd_labels, fontsize=7.6)
    ax.set_ylim(0.0, 1.20)
    ax.set_ylabel("Adapt Ratio (L) / Off-Support Awaken Frac (R)")
    ax.set_title("F. XOR Double-Dissociation & Prop. 6 Awakening")
    ax.text(0.99, 0.98, "Awakening = moved by more than half the step size:\nit reads the optimizer's step, not gradient support.",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="#475569")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Phase 7 (Track 3): Shared-Weight Modular UFR Neural Bridge on Frozen Gemma-3-1B + Gemma Scope 2\n"
        f"n={agg['n_seeds']} Matched Seeds (ddof=1 SD)  |  Verdict: {agg['verdict']}",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)


def write_markdown_report(
    report_path: Path,
    agg: dict[str, Any],
    seed_runs: list[dict[str, Any]],
    *,
    total_wall_time_s: float,
    extraction_wall_time_s: float,
    leak_report: dict[str, Any],
    out_dir: Path,
) -> None:
    """Write brutally honest, numbers-linked Phase 7 Track-3 Markdown report."""
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pp = agg["ports_and_parity_summary"]
    ms = agg["modularity_and_generalization"]
    fg = agg["forgetting_summary"]
    ps = agg["paired_stats"]
    gates = agg["gates"]

    def _fmt(d: dict[str, float], dec: int = 4) -> str:
        return f"`{d['mean']:.{dec}f} ± {d['sd_ddof1']:.{dec}f}`"

    def _fmt_sci(d: dict[str, float]) -> str:
        if d["mean"] < 1e-4 and d["mean"] > 0:
            return f"`{d['mean']:.2e} ± {d['sd_ddof1']:.2e}`"
        return f"`{d['mean']:.5f} ± {d['sd_ddof1']:.5f}`"

    lines: list[str] = [
        "# Phase 7 (Track 3) Report: Shared-Weight Modular UFR Neural Concept Router Bridge",
        "",
        f"**Timestamp (UTC):** `{now_utc}`  ",
        f"**Seeds:** `{agg['seeds']}` (`n={agg['n_seeds']}`, `ddof=1` sample SD, exact `2^{agg['n_seeds']}={1 << agg['n_seeds']}` sign-flip p-values, paired-t 95% intervals)  ",
        f"**Frozen Teacher:** `google/gemma-3-1b-pt` (`L17 resid_post`) + `google/gemma-scope-2-1b-pt` (`16k JumpReLU`, `apply_b_dec=False`) + Phase-0 Frozen Whitening + Train-Fitted ZCA (`r=8 -> C=8`)  ",
        f"**Corpus:** Autonomously evolved Track-2A coherent propositions (`outputs/paper2/phase3b_deepity_cure/runs/`) + clean WikiText-2 `train` (`N_train={seed_runs[0]['n_train']}`) & strictly held-out unseen WikiText-2 `val+test` (`N_val={seed_runs[0]['n_val']}`)  ",
        f"**Total Wall Time:** `{total_wall_time_s:.1f} s` (cached teacher extraction: `{extraction_wall_time_s:.1f} s`)  ",
        f"**Zero-Leak Audit:** `{'PASSED' if leak_report['passed'] else 'FAILED'}` (`{leak_report['leak_count']}` hits across `{leak_report['scanned_files']}` scanned files)  ",
        f"**Overall Brutally Honest Verdict:** **`{agg['verdict']}`**",
        "",
        "---",
        "",
        "## 1. Lossless Multi-Output Porting & Behavioral-Parity Dense Shared-Weight Twins",
        "",
        "Every single evolved `8`-output shared-weight NEAT DAG (`efe_modular_router` and `direct_multitask_neat`) is ported losslessly into a SINGLE unified `LayerizedDAG` (`nn.Module` mapping `R^8 -> (0, 1)^8` in one forward pass — ZERO per-concept separate models or string-dict tricks).",
        "",
        f"- **Multi-Output Lossless Ports Verified:** `{pp['num_ports_verified']}/{pp['num_ports_verified']}` lossless (`max|Δ| = {pp['max_port_diff_overall']:.2e} <= 1.00e-05`)",
        f"- **Twin A (`dense_ufr_plus_x`):** Exact lossless `LayerizedDAG` clone (`R² = 1.0000`, full dense weight tensors freed)",
        f"- **Twin B (`dense_sgd_twin`):** Matched widths & activations trained from scratch to behavioral parity: mean 8-concept `R² = {pp['sgd_twin_mean_r2']['mean']:.4f} ± {pp['sgd_twin_mean_r2']['sd_ddof1']:.4f}` (min-concept `R² = {pp['sgd_twin_min_concept_r2']['mean']:.4f}`)",
        f"- **Twin C (`dense_lora_twin`):** Matched-depth dense MLP trained to parity: mean 8-concept `R² = {pp['lora_twin_mean_r2']['mean']:.4f} ± {pp['lora_twin_mean_r2']['sd_ddof1']:.4f}` (min-concept `R² = {pp['lora_twin_min_concept_r2']['mean']:.4f}`), adapted via Rank-4 `LoRAAdapterLayer` (`lora_init_max_diff == 0.0`)",
        "",
        "---",
        "",
        "## 2. Structural & Functional Modularity, Novel Internal Maps & Unseen WikiText Generalization",
        "",
        "| Shared-Weight Model | Novel Maps (`|ρ|<=0.98`, ↓) | Struct. `Q_reach` (Raw / Norm, ↑) | Specialized `1–2` Concept Nodes (↑) | Mean Concepts / Hidden (↓) | Active Edge Density (↓) | Func. Jacobian `Q_func` (Norm, ↑) | Train `R²` (`X→Y`) | Held-Out Unseen WikiText `R²` (↑) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    model_display = [
        ("efe_modular_router", "**EFE Modular Router (Arm 1)**"),
        ("direct_multitask_neat", "Direct Multi-Task NEAT (Arm 2)"),
        ("dense_sgd_twin", "Dense SGD Twin (Twin B)"),
        ("dense_lora_twin", "Dense LoRA Twin (Twin C)"),
    ]
    for mk, label in model_display:
        m = ms[mk]
        lines.append(
            f"| {label} | {_fmt(m['novel_map_fraction'], 3)} | "
            f"`{m['q_reach']['mean']:.3f} / {m['q_reach_norm']['mean']:.3f}` | "
            f"{_fmt(m['specialized_1_2_frac'], 3)} | "
            f"{_fmt(m['mean_concepts_per_hidden'], 2)} | "
            f"{_fmt(m['active_edge_density'], 3)} | "
            f"`{m['q_func']['mean']:.3f} ({m['q_func_norm']['mean']:.3f})` | "
            f"{_fmt(m['train_r2_mean'], 3)} | {_fmt(m['val_r2_mean'], 3)} |"
        )

    units = seed_runs[0].get("functional_modularity_units", {})  # absent in older runs, which had neither option
    lines.extend(
        [
            "",
            "The functional modularity counts hidden units that compute a value of their own, not the relay units of the layered form. "
            f"Output nodes that lie in a hidden layer of the layered form are {'counted' if units.get('count_output_nodes_as_hidden', True) else 'left out'}; "
            "the dense SGD twin is counted "
            + ("over all of its hidden units" if units.get("count_all_twin_units", False) else "at the positions of the units counted in the EFE router")
            + ", the LoRA twin over all of its hidden units.",
        ]
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. TRUE Shared-Weight `UFR+X` Continual-Edit Forgetting Double-Dissociation",
            "",
            "All edits modify ONE shared neural network (`R^8 -> (0, 1)^8`) on localized Track-2A concept channel(s) with ZERO replay on unrelated channels.",
            "",
            "### 3A. Single-Step Localized Concept Edit (`compat_single` on $c_1$, Measuring Drift on the OTHER 7 Unrelated Concepts)",
            "",
            "| Shared-Weight Architecture | Adam: Target Adapt Ratio (↓) | **Adam: Other-7 Forgetting MSE (↓)** | Adam: Unseen WikiText Other-7 MSE (↓) | **Vanilla SGD: Other-7 Forgetting MSE (↓)** | SGD: Target Adapt Ratio (↓) | Prop. 6 Step-1 `W^(L)` Row-`c1` Awaken (Adam / SGD) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    fg_display = [
        ("efe_sparse_dag", "**EFE Sparse-DAG**"),
        ("dense_ufr_plus_x", "Dense `UFR+X` (Twin A)"),
        ("dense_sgd_twin", "Dense SGD Twin (Twin B)"),
        ("dense_lora_twin", "Rank-4 LoRA Twin (Twin C)"),
        ("direct_neat_sparse", "Direct Multi-Task NEAT"),
    ]
    for mk, label in fg_display:
        fa = fg[f"compat_single_adam_{mk}"]
        fs = fg[f"compat_single_sgd_{mk}"]
        p6 = (
            f"`{100.0 * fa['step1_wL_row_awaken_frac']['mean']:.1f}%` / `{100.0 * fs['step1_wL_row_awaken_frac']['mean']:.1f}%`"
            if mk == "dense_ufr_plus_x"
            else "—"
        )
        lines.append(
            f"| {label} | {_fmt(fa['target_adapt_ratio'], 3)} | **{_fmt_sci(fa['other_channels_forgetting_mse'])}** | "
            f"{_fmt_sci(fa['other_channels_val_forgetting_mse'])} | **{_fmt_sci(fs['other_channels_forgetting_mse'])}** | "
            f"{_fmt(fs['target_adapt_ratio'], 3)} | {p6} |"
        )

    def _pct_adam_sgd(field: str) -> str:
        pair = [fg[f"compat_single_{opt}_dense_ufr_plus_x"].get(field) for opt in ("adam", "sgd")]
        return " / ".join(f"`{100.0 * d['mean']:.1f}%`" for d in pair) if all(pair) else "—"

    lines.extend(
        [
            "",
            "**Proposition 6: off-support weights of `dense_ufr_plus_x` during the single edit.** At step 1 the share moved by more than "
            "half the step size `η` is taken over the off-support weights with a nonzero gradient, and the share with a nonzero gradient over all "
            "off-support weights; at step 2 both are taken over the weights named in the row.",
            "",
            "| Off-support weights | Moved by more than `η/2` (Adam / SGD) | Nonzero gradient (Adam / SGD) |",
            "| :--- | :---: | :---: |",
            *[f"| {label} | {_pct_adam_sgd(moved)} | {_pct_adam_sgd(support)} |" for label, moved, support in PROP6_ROWS],
            "",
            "Adam's first step is close to `η` for every nonzero gradient, and an SGD step exceeds `η/2` only where the clipped gradient exceeds one half. "
            "The first column therefore differs between the optimizers by construction as long as no clipped gradient exceeds one half; the second does not depend on the step rule.",
        ]
    )

    lc = agg["learned_channels"]
    lc_efe, lc_dir = lc["efe_modular_router"], lc["direct_multitask_neat"]
    lines.append(
        f"\n- **Learned channels (train `R²` above the threshold):** EFE router `{lc_efe['learned_total']}/{lc_efe['channels_total']}` "
        f"(per seed `{lc_efe['learned_per_seed']}`), Direct NEAT `{lc_dir['learned_total']}/{lc_dir['channels_total']}` "
        f"(per seed `{lc_dir['learned_per_seed']}`). A channel that was never learned has a near-constant output, so it "
        "lowers the means over all other channels in the table above."
    )
    constant = {a: sum(len(c) for c in per_seed) for a, per_seed in agg.get("constant_outputs", {}).items()}
    if any(constant.values()):
        lines.append(
            f"- **Outputs that no path joins to an input:** EFE router `{constant['efe_modular_router']}` (channels per seed "
            f"`{agg['constant_outputs']['efe_modular_router']}`), Direct NEAT `{constant['direct_multitask_neat']}`. Such an output is constant and cannot drift in the evolved network."
        )
    lrows = [
        (label, fg[f"compat_single_adam_{mk}"].get("other_learned_forgetting_mse"), fg[f"compat_seq3_adam_{mk}"].get("cumulative_untouched_learned_mse"))
        for mk, label in fg_display
    ]
    if any(a is not None for _, a, _ in lrows):
        lines.extend(
            [
                "",
                "Drift over the channels that both evolved routers have learned:",
                "",
                "| Shared-Weight Architecture | Single edit, Adam: other learned channels, MSE (↓) | Seq-3, Adam: untouched learned channels, MSE (↓) |",
                "| :--- | :---: | :---: |",
                *[
                    f"| {label} | {_fmt_sci(a) + ' (n=' + str(int(a['n'])) + ')' if a else '—'} | {_fmt_sci(b) + ' (n=' + str(int(b['n'])) + ')' if b else '—'} |"
                    for label, a, b in lrows
                ],
            ]
        )

    lines.extend(
        [
            "",
            "### 3B. Sequential 3-Step Continual Concept Edits (`compat_seq3`: $c_1 \\to c_2 \\to c_3$) & Incompatible Entangled 4-Concept XOR Control (`incompat_entangled`)",
            "",
            "| Shared-Weight Architecture | Seq-3 Adam: Step Other-7 MSE (↓) | **Seq-3 Adam: Prev-Edited Forgetting MSE (↓)** | **Seq-3 Adam: Cum. Untouched-5 MSE (↓)** | Seq-3 Adam: Adapt Ratio (↓) | Incompat XOR Adam: Adapt Ratio | Incompat XOR Adam: Untouched-4 MSE | Incompat XOR Adam: Outside-Mask MSE of the 4 Edited Outputs |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mk, label in fg_display:
        s3 = fg[f"compat_seq3_adam_{mk}"]
        inc = fg[f"incompat_entangled_adam_{mk}"]
        lines.append(
            f"| {label} | {_fmt_sci(s3['other_channels_forgetting_mse'])} | "
            f"**{_fmt_sci(s3['prev_edited_forgetting_mse'])}** | "
            f"**{_fmt_sci(s3['cumulative_untouched5_mse'])}** | "
            f"{_fmt(s3['target_adapt_ratio'], 3)} | "
            f"{_fmt(inc['target_adapt_ratio'], 3)} | "
            f"{_fmt_sci(inc['other_channels_forgetting_mse'])} | "
            f"{_fmt_sci(inc['same_channel_outside_mse'])} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## 4. Exact {agg['n_seeds']}-Seed Paired Statistical Tests (`2^{agg['n_seeds']} = {1 << agg['n_seeds']}` Sign-Flip & Paired-t 95% Intervals)",
            "",
            "| Paired Comparison (`A` vs `B`) | `A` Mean ± SD | `B` Mean ± SD | Ratio (`B/A` or `A/B`) | Wins (`A`) | Exact `p_two` / `p_one` | Paired-t 95% CI (`A - B`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pname, d in ps.items():
        r_str = (
            f"`{d['ratio_b_over_a']:.2f}x`"
            if (d["ratio_b_over_a"] is not None and abs(d["a_mean"]) > 1e-12 and d["b_mean"] > d["a_mean"])
            else (f"`{d['ratio_a_over_b']:.2f}x`" if d["ratio_a_over_b"] is not None else "`inf`")
        )
        lines.append(
            f"| `{pname}` | `{d['a_mean']:.5f} ± {d['a_sd']:.5f}` | `{d['b_mean']:.5f} ± {d['b_sd']:.5f}` | "
            f"{r_str} | `{d['a_wins']}/{d['n']}` | `{d['p_two_sided']:.4f}` / `{d['p_one_sided']:.4f}` | "
            f"`[{d['ci95_diff_lo']:.5f}, {d['ci95_diff_hi']:.5f}]` |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Per-Seed Autonomously Discovered Track-2A Concepts (`C_bridge = 8`)",
            "",
            "| Seed | Top-8 Autonomously Discovered Track-2A Concepts | Single-Edit Target | Seq-3 Targets | EFE Held-Out Wiki `R²` | EFE `Q_reach` / `Spec1-2` |",
            "| :---: | :--- | :--- | :--- | :---: | :---: |",
        ]
    )
    for r in seed_runs:
        c_list = ", ".join(c["concept_label"] for c in r["concepts"])
        c1_lbl = r["forgetting"]["single_edit_concept"]
        s3_lbl = ", ".join(r["forgetting"]["seq3_concepts"])
        vr2 = r["real_generalization"]["efe_modular_router"]["val_r2_mean"]
        qr = r["modularity_and_maps"]["efe_modular_router"]["q_reach"]
        sp12 = r["modularity_and_maps"]["efe_modular_router"]["specialized_1_2_frac"]
        lines.append(f"| `{r['seed']}` | {c_list} | `{c1_lbl}` | `{s3_lbl}` | `{vr2:.3f}` | `{qr:.3f}` / `{sp12:.2f}` |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Brutally Honest Go / No-Go Audit & Scientific Caveats",
            "",
            f"- **Verdict:** **`{agg['verdict']}`** (`{agg['gates_passed']}/{agg['gates_total']}` gates passed; the forgetting gates at fixed steps, not at equal learning)",
            "- **Gate-by-Gate Breakdown:**",
        ]
    )
    for gname, gok in gates.items():
        note = f" ({GATE_NOTES[gname]})" if gname in GATE_NOTES else ""
        lines.append(f"  - `{gname}`: **{'PASS' if gok else 'FAIL'}**{note}")
    lines.extend(gate_evidence_lines(agg))

    def _r2(arm: str) -> str:
        d = ms[arm]["val_r2_mean"]
        return f"{d['mean']:.3f}"

    adapt = {m: fg[f"compat_single_adam_{m}"]["target_adapt_ratio"]["mean"] for m in ("efe_sparse_dag", "dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin")}
    lines.extend(
        [
            "",
            "### Honest Scientific Interpretation & Caveats",
            "- **True Shared-Weight Bridge (Zero Separate-String Trickery):** Unlike Track 2A's Phase 5B library of separate proposition strings (which achieved `0.0000` drift by string isolation), Track 3 trains ONE unified `LayerizedDAG` / `DifferentiableDAG` weight network (`R^8 -> (0, 1)^8`) on 8 autonomously discovered Gemma-3-1B concepts; the number each router has learned is given in Section 3A. Every cross-concept forgetting measurement directly tests weight-space interference inside the same network.",
            "- **Input Subspace Transparency:** Frozen `Gemma-3-1B L17` mean-pooled residuals (`d=1152`) are linearly projected onto the 8 frozen Gemma Scope 2 encoder directions and ZCA-whitened strictly on the training corpus (`Cov(X_train) = I_8`) to obtain compact isotropic inputs `X in R^{N x 8}` without exposing token-level JumpReLU thresholds, biases, or top-q span pooling. All networks receive the same `X -> Y` dataset.",
            f"- **What Is Matched:** The dense port computes the function of the EFE router, and the SGD and LoRA twins are trained to reproduce it (mean `R² = {pp['sgd_twin_mean_r2']['mean']:.4f}` and `{pp['lora_twin_mean_r2']['mean']:.4f}`). "
            f"Direct NEAT is a router of its own (held-out `R²` `{_r2('direct_multitask_neat')}` against `{_r2('efe_modular_router')}`) and is not matched to it. Nor have the networks learned the same share of an edit: after the single Adam edit "
            f"the EFE router has `{adapt['efe_sparse_dag']:.3f}` of the edit error left, the dense port `{adapt['dense_ufr_plus_x']:.3f}`, the SGD twin `{adapt['dense_sgd_twin']:.3f}` and the LoRA twin `{adapt['dense_lora_twin']:.3f}`. "
            "A difference in forgetting at these steps can therefore come from the unequal learning and is not attributed to evolution.",
            "- **Modularity-vs-Accuracy Pareto Tradeoff (Candid Observation):** Comparing Arm 1 (`efe_modular_router`, with incremental concept recruitment + BALD + connection-cost parsimony) vs. Arm 2 (`direct_multitask_neat`, unconstrained joint MSE from Gen 0) directly measures the Clune-Mouret-Lipson modularity-accuracy Pareto frontier: "
            f"`efe_modular_router` achieves held-out unseen WikiText `R² = {ms['efe_modular_router']['val_r2_mean']['mean']:.3f}` (vs. `direct_multitask_neat` `{ms['direct_multitask_neat']['val_r2_mean']['mean']:.3f}`) with `{ms['efe_modular_router']['enabled_conns']['mean']:.1f}` vs `{ms['direct_multitask_neat']['enabled_conns']['mean']:.1f}` edges, structural `Q_reach = {ms['efe_modular_router']['q_reach']['mean']:.3f}` vs `{ms['direct_multitask_neat']['q_reach']['mean']:.3f}` (`{ps['q_reach_efe_vs_direct_neat']['a_wins']}/{agg['n_seeds']}` wins), and single-step Adam Other-7 forgetting `{fg['compat_single_adam_efe_sparse_dag']['other_channels_forgetting_mse']['mean']:.2e}` vs `{fg['compat_single_adam_direct_neat_sparse']['other_channels_forgetting_mse']['mean']:.2e}` (`{ps['compat_adam_other7_efe_sparse_vs_direct_neat']['a_wins']}/{agg['n_seeds']}` wins).",
            "- **Honest Limitations:** Evolution operates in an `8`-dim whitened concept bottleneck rather than directly over the full `1,152`-dim transformer residual stream, and held-out unseen WikiText `R²` reflects the genuine information gap between passage-mean residuals and token-level JumpReLU top-q SAE activations.",
            "",
            "### Artifacts Generated (Repo-Relative POSIX Paths)",
            f"- Summary JSON: `{to_repo_rel_posix(out_dir / 'summary.json')}`",
            f"- Summary CSV: `{to_repo_rel_posix(out_dir / 'summary.csv')}`",
            f"- Publication Figure: `{to_repo_rel_posix(out_dir / 'figures' / 'phase7_shared_bridge.png')}`",
            f"- Report: `{to_repo_rel_posix(report_path)}`",
        ]
    )
    if agg.get("stage2_controls"):
        lines.extend(render_stage2_track3_markdown(agg["stage2_controls"]))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


ABLATIONS: dict[str, tuple[str, str, Any]] = {
    "curriculum": ("evolution", "curriculum", False),
    "floor_term": ("evolution", "floor_term", False),
    "split_halves": ("evolution", "split_halves", False),
    "sampled_parents": ("evolution", "sampled_parents", False),
    "connection_cost": ("evolution", "lambda_conn", 0.0),
    "residual_pca_inputs": ("teacher", "input_basis", "residual_pca"),
}


def apply_ablation(cfg: dict[str, Any], name: str) -> None:
    """Set the one key of ablation ``name`` and give the run its own output folder."""
    section, key, value = ABLATIONS[name]
    cfg[section][key] = value
    cfg["experiment"]["output_dir"] = f"{cfg['experiment']['output_dir']}_ablate_{name}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 7 (Track 3) Shared-Weight Modular UFR Neural Bridge.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config.")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Override seed list (e.g. --seeds 42).")
    parser.add_argument("--resume", action="store_true", help="Resume from existing per-seed checkpoints.")
    parser.add_argument("--force-reextract", action="store_true", help="Re-encode frozen Gemma-3-1B corpus cache.")
    parser.add_argument("--rebuild-report-only", action="store_true", help="Skip evolution; re-aggregate saved runs.")
    parser.add_argument(
        "--matched-adaptation",
        action="store_true",
        help="Run the learning-rate x step-count forgetting sweep (sets audit.matched_adaptation.enabled).",
    )
    parser.add_argument(
        "--ablate", choices=sorted(ABLATIONS), default=None,
        help="Remove one component of Arm 1 (or take PCA inputs); results go to <output_dir>_ablate_<name>.",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    exp_cfg = cfg["experiment"]
    t_cfg = cfg["teacher"]
    a_cfg = cfg["audit"]
    stored_output_dir = str(exp_cfg["output_dir"])
    if args.ablate:
        apply_ablation(cfg, args.ablate)
    if args.matched_adaptation:
        a_cfg.setdefault("matched_adaptation", {})["enabled"] = True
    ma_chk = a_cfg.get("matched_adaptation", {}) or {}
    if bool(ma_chk.get("enabled", False)):
        missing_ma = [k for k in ("lrs_adam", "lrs_sgd", "steps") if not ma_chk.get(k)]
        if missing_ma:
            raise ValueError(f"audit.matched_adaptation is enabled but {missing_ma} are not set in {cfg_path}")

    num_threads = int(exp_cfg.get("num_threads", 6))
    num_interop = int(exp_cfg.get("num_interop_threads", 1))
    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(num_interop)
    except RuntimeError:
        pass

    out_dir = REPO_ROOT / str(exp_cfg["output_dir"])
    runs_dir = out_dir / "runs"
    cache_dir = REPO_ROOT / stored_output_dir / "cache"  # the corpus encodings do not depend on an ablation
    fig_dir = out_dir / "figures"
    for d in (out_dir, runs_dir, cache_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (args.seeds if args.seeds else exp_cfg["seeds"])]
    # The shared bridge corpus is built from the Phase 3b runs of the YAML seeds; a --seeds override
    # may select a subset of them but cannot add a seed with no evolved texts or no 3b run file.
    yaml_seeds = {int(s) for s in exp_cfg["seeds"]}
    extra = [s for s in seeds if s not in yaml_seeds]
    if extra:
        raise ValueError(f"--seeds {extra} are not in experiment.seeds {sorted(yaml_seeds)} of the YAML")
    phase0_pt = REPO_ROOT / str(t_cfg["phase0_pt"])
    phase3b_runs_dir = REPO_ROOT / str(t_cfg["phase3b_runs_dir"])
    cache_path = cache_dir / "track3_gemma3_1b_bridge_cache.pt"

    t_start = time.perf_counter()
    extraction_wall = 0.0
    corpus_cache: dict[str, Any] | None = None

    if not args.rebuild_report_only:
        print(f"[Phase 7 Track 3] Loading/extracting frozen Gemma-3-1B + Gemma Scope 2 cache ({num_threads} CPU threads)...", flush=True)
        corpus_cache = extract_or_load_track3_corpus_cache(
            cache_path=cache_path,
            phase0_pt_path=phase0_pt,
            phase3b_runs_dir=phase3b_runs_dir,
            model_id=str(t_cfg["model_id"]),
            sae_repo_id=str(t_cfg["sae_repo_id"]),
            hook_layer=int(t_cfg["hook_layer"]),
            hook_site=str(t_cfg["hook_site"]),  # type: ignore[arg-type]
            sae_width=str(t_cfg["width"]),
            sae_l0=str(t_cfg["l0"]),
            n_wiki_train=int(t_cfg["n_wiki_train"]),
            n_wiki_val=int(t_cfg["n_wiki_val"]),
            max_length=int(t_cfg["max_length"]),
            batch_size=int(t_cfg["batch_size"]),
            top_q=float(t_cfg["top_q"]),
            num_threads=num_threads,
            cpu_bf16=bool(exp_cfg.get("cpu_bf16", True)),
            local_files_only=bool(t_cfg.get("local_files_only", True)),
            seeds=exp_cfg["seeds"],
            force_reextract=bool(args.force_reextract),
        )
        extraction_wall = float(corpus_cache.get("extraction_wall_time_s", 0.0))
        print(
            f"[Phase 7 Track 3] Cache ready: {corpus_cache['n_evolved_track2a']} Track-2A evolved + "
            f"{corpus_cache['n_wiki_train']} Wiki train + {corpus_cache['n_wiki_val']} held-out Wiki val "
            f"(extraction={extraction_wall:.1f}s).",
            flush=True,
        )
        gc.collect()

    def _p7_run_fp(seed_val: int) -> str:
        raw = json.dumps({"seed": int(seed_val), "cfg": cfg}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    seed_runs: list[dict[str, Any]] = []
    for s in seeds:
        ckpt = runs_dir / f"seed{s}.json"
        if (args.resume or args.rebuild_report_only) and ckpt.exists():
            with open(ckpt, "r", encoding="utf-8") as f:
                loaded_s = json.load(f)
            if args.rebuild_report_only or loaded_s.get("config_fingerprint") == _p7_run_fp(int(s)):
                print(f"[seed={s}] Loading cached checkpoint {to_repo_rel_posix(ckpt)}", flush=True)
                seed_runs.append(loaded_s)
                continue
            print(f"[seed={s}] Checkpoint fingerprint mismatch for {to_repo_rel_posix(ckpt)}; re-running.", flush=True)
        if args.rebuild_report_only:
            raise FileNotFoundError(f"Missing checkpoint for --rebuild-report-only: {ckpt}")
        assert corpus_cache is not None
        res = run_single_seed(s, corpus_cache, cfg, phase3b_runs_dir=phase3b_runs_dir)
        res["config_fingerprint"] = _p7_run_fp(int(s))
        atomic_write_json(ckpt, res)
        seed_runs.append(res)
        gc.collect()

    if args.rebuild_report_only and cache_path.exists():
        cached_meta = torch.load(cache_path, map_location="cpu", weights_only=False)
        extraction_wall = float(cached_meta.get("extraction_wall_time_s", 0.0))

    cum_seed_wall = float(sum(float(r.get("wall_time_s", 0.0)) for r in seed_runs))
    total_wall = cum_seed_wall if (args.rebuild_report_only or args.resume) else float(time.perf_counter() - t_start)
    agg = aggregate_5seed_results(seed_runs, gate_rules=a_cfg.get("gate_rules"))
    agg["stage2_controls"] = build_stage2_track3(seed_runs, a_cfg)

    summary_payload = {
        "experiment": exp_cfg["name"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": to_repo_rel_posix(cfg_path),
        "total_wall_time_s": total_wall,
        "extraction_wall_time_s": extraction_wall,
        "provenance": build_provenance({"cfg": cfg, "seeds": seeds}, repo_root=REPO_ROOT),
        "aggregated": agg,
        "per_seed_overview": [
            {
                "seed": r["seed"],
                "concepts": [c["concept_label"] for c in r["concepts"]],
                "wall_time_s": r["wall_time_s"],
                "efe_val_r2": r["real_generalization"]["efe_modular_router"]["val_r2_mean"],
                "direct_val_r2": r["real_generalization"]["direct_multitask_neat"]["val_r2_mean"],
                "efe_q_reach": r["modularity_and_maps"]["efe_modular_router"]["q_reach"],
                "direct_q_reach": r["modularity_and_maps"]["direct_multitask_neat"]["q_reach"],
                "compat_adam_other7_efe_sparse": r["forgetting"]["results"]["compat_single_adam_efe_sparse_dag"][
                    "other_channels_forgetting_mse"
                ],
                "compat_adam_other7_dense_ufrx": r["forgetting"]["results"]["compat_single_adam_dense_ufr_plus_x"][
                    "other_channels_forgetting_mse"
                ],
                "compat_adam_other7_dense_sgd": r["forgetting"]["results"]["compat_single_adam_dense_sgd_twin"][
                    "other_channels_forgetting_mse"
                ],
                "compat_adam_other7_dense_lora": r["forgetting"]["results"]["compat_single_adam_dense_lora_twin"][
                    "other_channels_forgetting_mse"
                ],
                "compat_adam_other7_direct_neat": r["forgetting"]["results"]["compat_single_adam_direct_neat_sparse"][
                    "other_channels_forgetting_mse"
                ],
            }
            for r in seed_runs
        ],
    }

    summary_json_path = out_dir / "summary.json"
    summary_csv_path = out_dir / "summary.csv"
    fig_path = fig_dir / "phase7_shared_bridge.png"
    report_path = out_dir / "PHASE7_SHARED_BRIDGE_REPORT.md"

    atomic_write_json(summary_json_path, summary_payload)
    write_summary_csv(summary_csv_path, agg)
    generate_publication_figure(fig_path, agg)

    # Scan ALL owned files for zero leaks before writing final report & updating summary.json
    owned_files = [
        PKG_ROOT / "src" / "llm_efe_picbreeder" / "substrates" / "track3_shared_bridge" / "__init__.py",
        PKG_ROOT / "src" / "llm_efe_picbreeder" / "substrates" / "track3_shared_bridge" / "shared_concept_router.py",
        PKG_ROOT / "configs" / "phase7_shared_bridge.yaml",
        PKG_ROOT / "scripts" / "run_phase7_shared_bridge.py",
        PKG_ROOT / "tests" / "test_track3_shared_bridge.py",
        summary_json_path,
        summary_csv_path,
        *[runs_dir / f"seed{s}.json" for s in seeds],
    ]
    leak_pre = check_zero_leaks(owned_files)
    write_markdown_report(
        report_path,
        agg,
        seed_runs,
        total_wall_time_s=total_wall,
        extraction_wall_time_s=extraction_wall,
        leak_report=leak_pre,
        out_dir=out_dir,
    )
    leak_final = check_zero_leaks(owned_files + [report_path])
    summary_payload["zero_leak_audit"] = leak_final
    atomic_write_json(summary_json_path, summary_payload)

    print(f"\n[Phase 7 Track 3 DONE] Verdict: {agg['verdict']}", flush=True)
    print(f"  Wall Time: {total_wall:.1f}s | Zero-Leak: {leak_final['passed']} ({leak_final['leak_count']} hits / {leak_final['scanned_files']} files)", flush=True)
    print(f"  Report: {to_repo_rel_posix(report_path)}", flush=True)


if __name__ == "__main__":
    main()
